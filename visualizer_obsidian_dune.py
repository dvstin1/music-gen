#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright 2026 Dustin Massop
"""3D low-poly scorpion journey visualizer & MP4 exporter for Obsidian Dune (116 BPM IDM)."""
# pylint: disable=too-many-lines,no-member

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import numpy as np

from audio_io import load_audio_stereo_and_mono
from config import (
    SAMPLE_RATE,
    format_timestamp,
    track_map_path,
    track_master_ogg,
    track_output_dir,
    track_stem_ogg,
)

# Native 3D software canvas & preview/export resolutions
NATIVE_W: int = 480
NATIVE_H: int = 360
PREVIEW_W: int = 960
PREVIEW_H: int = 720
EXPORT_W: int = 1280
EXPORT_H: int = 960
FPS: int = 30

# Continuous multi-biome journey landmarks along world +Z axis
JOURNEY_Z_MAX: float = 96.0
ROCK_RIDGE_Z: float = 28.5
MOUND_CLIMB_Z: float = 46.0
SAND_HOLLOW_Z: float = 61.5
BARK_SHELTER_Z: float = 71.5
STREAM_BOULDER_Z: float = 86.0
STREAM_CENTER_X: float = 2.6

BEHAVIOR_STATES: tuple[str, ...] = (
    "walk",
    "alert_pause",
    "climb",
    "dig",
    "hide_under_bark",
)


# ---------------------------------------------------------------------------
# Multi-Rate (1x/2x) Audio Feature Extraction & Stem Readers
# ---------------------------------------------------------------------------


@dataclass
class ObsidianDuneAudioData:  # pylint: disable=too-many-instance-attributes
    """Precomputed 30 FPS 1x/2x beat phases and stem-aware RMS/flux envelopes."""

    duration_sec: float
    total_frames: int
    fps: int
    bpm: float
    beat_1x: np.ndarray        # (F,) continuous 1x beat phase
    beat_2x: np.ndarray        # (F,) continuous 2x double-time phase
    bar_float: np.ndarray      # (F,) continuous 1-based bar position [1..113]
    bass_rms: np.ndarray       # (F,) [0..1] didgeridoo_sub / bass RMS (1x heavy sway)
    kalimba_rms: np.ndarray    # (F,) [0..1] kalimba_motif envelope
    kalimba_flux: np.ndarray   # (F,) [0..1] kalimba pluck transient spikes
    drums_rms: np.ndarray      # (F,) [0..1] IDM drum activity
    drums_flux: np.ndarray     # (F,) [0..1] 2x micro-ratchet & snare/rim transients
    perc_rms: np.ndarray       # (F,) [0..1] mineral xylophone & shaker envelope
    clouds_rms: np.ndarray     # (F,) [0..1] granular clouds shimmer envelope
    high_flux: np.ndarray      # (F,) [0..1] 2x high-band transient flux
    total_bars: int = 112
    loaded_stems: tuple[str, ...] = ()


def _compute_stem_envelopes(  # pylint: disable=too-many-locals
    mono: np.ndarray | None,
    total_frames: int,
    hop: int,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Compute normalized (rms, positive_flux) envelopes at video frame rate."""
    if mono is None or mono.shape[0] == 0:
        return None
    raw = np.zeros(total_frames, dtype=np.float32)
    flux = np.zeros(total_frames, dtype=np.float32)
    n_samples = mono.shape[0]
    prev = 0.0
    for f in range(total_frames):
        s0 = f * hop
        s1 = min(n_samples, s0 + hop)
        if s1 > s0:
            seg = mono[s0:s1]
            val = float(np.sqrt(np.mean(seg * seg)))
            raw[f] = val
            flux[f] = max(0.0, val - prev * 0.72)
            prev = val
    p_rms = float(np.percentile(raw, 97.0)) if raw.size else 1.0
    p_flux = float(np.percentile(flux, 98.0)) if flux.size else 1.0
    norm_rms = np.clip(raw / max(1e-6, p_rms), 0.0, 1.0).astype(np.float32)
    norm_flux = np.clip(flux / max(1e-6, p_flux), 0.0, 1.0).astype(np.float32)
    return norm_rms, norm_flux


def extract_obsidian_dune_audio_data(  # pylint: disable=too-many-arguments,too-many-locals,too-many-statements
    master_mono: np.ndarray,
    sr: int,
    amap: dict,
    *,
    fps: int = FPS,
    bass_mono: np.ndarray | None = None,
    kalimba_mono: np.ndarray | None = None,
    drums_mono: np.ndarray | None = None,
    perc_mono: np.ndarray | None = None,
    clouds_mono: np.ndarray | None = None,
) -> ObsidianDuneAudioData:
    """Compute deterministic 1x/2x envelopes from master.ogg and available stems."""
    v_fps = max(1, int(fps))
    duration_sec = master_mono.shape[0] / float(max(1, sr))
    total_frames = max(1, int(round(duration_sec * float(v_fps))))
    hop = max(1, int(round(sr / float(v_fps))))
    bpm = float(amap.get("bpm", 116.0))
    total_bars = int(amap.get("total_bars", len(amap.get("bars", [])) or 112))

    t_arr = np.arange(total_frames, dtype=np.float32) / float(v_fps)
    beat_1x = (t_arr * (bpm / 60.0)).astype(np.float32)
    beat_2x = (beat_1x * 2.0).astype(np.float32)
    bar_float = (1.0 + beat_1x * 0.25).astype(np.float32)

    raw_lo = np.zeros(total_frames, dtype=np.float32)
    raw_mid = np.zeros(total_frames, dtype=np.float32)
    raw_hi = np.zeros(total_frames, dtype=np.float32)
    raw_hflux = np.zeros(total_frames, dtype=np.float32)

    prev_hi = 0.0
    for f in range(total_frames):
        s0 = f * hop
        s1 = min(master_mono.shape[0], s0 + hop)
        seg = master_mono[s0:s1]
        if seg.size < 8:
            continue
        spec = np.abs(np.fft.rfft(seg))
        freqs = np.fft.rfftfreq(seg.size, d=1.0 / float(sr))
        lo_m = freqs < 145.0
        mid_m = (freqs >= 240.0) & (freqs < 2000.0)
        hi_m = freqs >= 2000.0
        raw_lo[f] = float(np.mean(spec[lo_m])) if np.any(lo_m) else 0.0
        raw_mid[f] = float(np.mean(spec[mid_m])) if np.any(mid_m) else 0.0
        hi_v = float(np.mean(spec[hi_m])) if np.any(hi_m) else 0.0
        raw_hi[f] = hi_v
        raw_hflux[f] = max(0.0, hi_v - prev_hi * 0.68)
        prev_hi = hi_v

    def _norm(arr: np.ndarray, pct: float = 97.5) -> np.ndarray:
        pv = float(np.percentile(arr, pct)) if arr.size else 1.0
        return np.clip(arr / max(1e-6, pv), 0.0, 1.0).astype(np.float32)

    loaded: list[str] = []

    bass_env = _compute_stem_envelopes(bass_mono, total_frames, hop)
    if bass_env is not None:
        loaded.append("bass")
        bass_raw = bass_env[0]
    else:
        bass_raw = _norm(raw_lo, 96.5)

    kal_env = _compute_stem_envelopes(kalimba_mono, total_frames, hop)
    if kal_env is not None:
        loaded.append("kalimba_motif")
        kalimba_rms, kalimba_flux = kal_env
    else:
        kalimba_rms = _norm(raw_mid, 97.0)
        kalimba_flux = _norm(np.maximum(0.0, np.diff(kalimba_rms, prepend=kalimba_rms[0])), 98.0)

    drm_env = _compute_stem_envelopes(drums_mono, total_frames, hop)
    if drm_env is not None:
        loaded.append("drums_idm")
        drums_rms, drums_flux = drm_env
    else:
        drums_rms = _norm(raw_lo * 0.5 + raw_hi * 0.5, 97.0)
        drums_flux = _norm(raw_hflux, 98.0)

    prc_env = _compute_stem_envelopes(perc_mono, total_frames, hop)
    if prc_env is not None:
        loaded.append("perc_mineral")
        perc_rms = prc_env[0]
    else:
        perc_rms = _norm(raw_hi, 97.0)

    cld_env = _compute_stem_envelopes(clouds_mono, total_frames, hop)
    if cld_env is not None:
        loaded.append("granular_clouds")
        clouds_rms = cld_env[0]
    else:
        clouds_rms = _norm(raw_mid * 0.6 + raw_hi * 0.4, 97.0)

    k_smooth = np.ones(6, dtype=np.float32) / 6.0
    bass_rms = np.convolve(bass_raw, k_smooth, mode="same").astype(np.float32)
    high_flux = _norm(raw_hflux, 98.0)

    return ObsidianDuneAudioData(
        duration_sec=duration_sec,
        total_frames=total_frames,
        fps=v_fps,
        bpm=bpm,
        beat_1x=beat_1x,
        beat_2x=beat_2x,
        bar_float=bar_float,
        bass_rms=bass_rms,
        kalimba_rms=kalimba_rms,
        kalimba_flux=kalimba_flux,
        drums_rms=drums_rms,
        drums_flux=drums_flux,
        perc_rms=perc_rms,
        clouds_rms=clouds_rms,
        high_flux=high_flux,
        total_bars=total_bars,
        loaded_stems=tuple(loaded),
    )


# ---------------------------------------------------------------------------
# Continuous Multi-Biome Terrain & Obstacle Surface Function
# ---------------------------------------------------------------------------


def _smoothstep(edge0: float, edge1: float, x: float) -> float:
    if edge1 <= edge0:
        return 1.0 if x >= edge1 else 0.0
    t = max(0.0, min(1.0, (x - edge0) / (edge1 - edge0)))
    return t * t * (3.0 - 2.0 * t)


def terrain_height(x: float, z: float) -> float:  # pylint: disable=too-many-locals
    """Analytical continuous multi-biome elevation (dunes -> rocks -> mounds -> hollow -> bank)."""
    # 1) Rolling wind-sculpted desert dunes (strongest in z = 0..42)
    dune_weight = 1.0 - 0.68 * _smoothstep(34.0, 74.0, z)
    base = (
        0.42 * math.sin(z * 0.14 + x * 0.18)
        + 0.24 * math.cos(z * 0.27 - x * 0.24)
        + 0.14 * math.sin(x * 0.45 + 0.8)
    ) * dune_weight

    # Gentle lateral banks framing the scorpion's corridor around x ~ 0
    corridor_bowl = 0.045 * (x * x) * (1.0 - 0.72 * _smoothstep(74.0, 94.0, z))

    # 2) Rocky outcrop ridge climbable obstacle around ROCK_RIDGE_Z (Bars 26-33)
    d_rock = ((x - 0.0) / 1.85) ** 2 + ((z - ROCK_RIDGE_Z) / 3.4) ** 2
    rock_ridge = 1.08 * math.exp(-d_rock)

    # 3) Fallen wood & lower termite mound flank climbable ridge around MOUND_CLIMB_Z (Bars 40-47)
    d_mound = ((x - 0.15) / 2.05) ** 2 + ((z - MOUND_CLIMB_Z) / 3.6) ** 2
    mound_ridge = 1.24 * math.exp(-d_mound)

    # 4) Sand hollow basin around SAND_HOLLOW_Z (Bars 57-72) for digging scene
    d_hollow = ((x - 0.0) / 2.6) ** 2 + ((z - SAND_HOLLOW_Z) / 3.2) ** 2
    sand_hollow = -0.36 * math.exp(-d_hollow)

    # 5) Flat leaf-litter clearing under the curved fallen bark slab (Bars 73-92)
    bark_flat = _smoothstep(65.0, 69.5, z) * (1.0 - _smoothstep(74.5, 79.0, z))
    y_val = (
        (base + corridor_bowl) * (1.0 - 0.75 * bark_flat)
        + rock_ridge
        + mound_ridge
        + sand_hollow
    )

    # 6) Stream-bank climbable smooth boulder at STREAM_BOULDER_Z (Bars 101-104)
    d_sb = ((x + 0.15) / 1.45) ** 2 + ((z - STREAM_BOULDER_Z) / 2.2) ** 2
    y_val += 0.74 * math.exp(-d_sb)

    # 7) Shallow stream channel carving down along right side (x ~ +2.6) in Bars 93-112
    stream_w = _smoothstep(77.0, 84.0, z)
    if stream_w > 1e-4:
        sx_dist = (x - STREAM_CENTER_X) / 2.1
        y_val -= 0.72 * stream_w * math.exp(-(sx_dist * sx_dist))

    return float(y_val)


def terrain_slope_pitch_roll(x: float, z: float, yaw: float) -> tuple[float, float]:
    """Compute local surface pitch (climb angle) and roll along heading yaw."""
    eps = 0.22
    fx, fz = math.sin(yaw), math.cos(yaw)
    rx, rz = math.cos(yaw), -math.sin(yaw)
    h_fwd = terrain_height(x + fx * eps, z + fz * eps)
    h_back = terrain_height(x - fx * eps, z - fz * eps)
    h_right = terrain_height(x + rx * eps, z + rz * eps)
    h_left = terrain_height(x - rx * eps, z - rz * eps)
    pitch = math.atan2(h_fwd - h_back, 2.0 * eps)
    roll = math.atan2(h_left - h_right, 2.0 * eps)
    return float(np.clip(pitch, -0.58, 0.58)), float(np.clip(roll, -0.40, 0.40))


def biome_weights_at(z: float) -> tuple[float, float, float, float]:
    """Return normalized (dune, rocky_mound, forest_bark, stream_bank) biome blend weights."""
    w_dune = 1.0 - _smoothstep(18.0, 38.0, z)
    w_rock = _smoothstep(14.0, 30.0, z) * (1.0 - _smoothstep(56.0, 68.0, z))
    w_bark = _smoothstep(62.0, 70.0, z) * (1.0 - _smoothstep(78.0, 86.0, z))
    w_stream = _smoothstep(78.0, 88.0, z)
    total = max(1e-4, w_dune + w_rock + w_bark + w_stream)
    return (w_dune / total, w_rock / total, w_bark / total, w_stream / total)


# ---------------------------------------------------------------------------
# Section-Driven Scorpion Choreography & Particle Simulation
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ScorpionFrameState:  # pylint: disable=too-many-instance-attributes
    """Complete articulated scorpion pose & behavior snapshot for a single frame."""

    behavior: str           # "walk", "alert_pause", "climb", "dig", "hide_under_bark"
    section_name: str
    x: float
    y: float
    z: float
    yaw: float
    pitch: float
    roll: float
    gait_phase: float       # Alternating tripod walk cycle phase (radians)
    dig_phase: float        # Rapid digging front-leg stroke phase
    pincer_open: float      # [0..1] pincer claw aperture
    pincer_sweep: float     # [-1..1] defensive/exploratory pincer sweep
    tail_lift: float        # [0..1] tail elevation (high in alert_pause, low under bark)
    tail_sway: float        # [-1..1] lateral stinger sway driven by didgeridoo & kalimba
    hide_crouch: float      # [0..1] body crouch tuck beneath fallen bark slab
    speed: float            # Forward ground velocity (units/sec)


@dataclass
class ScorpionJourneySim:
    """Deterministic per-frame scorpion choreography and wind/dig particle simulation."""

    states: list[ScorpionFrameState]
    # Wind-blown sand streaks: (x, y, z, length, shade)
    wind_frames: list[list[tuple[float, float, float, float, float]]]
    # Digging soil/sand kickup particles: (x, y, z, radius, shade)
    dig_frames: list[list[tuple[float, float, float, float, float]]]
    behaviors_seen: tuple[str, ...]


def _section_name_for_bar(bar_f: float) -> str:
    if bar_f < 17.0:
        return "Wind & Bore"
    if bar_f < 37.0:
        return "First Footsteps"
    if bar_f < 57.0:
        return "Ridge & Mound"
    if bar_f < 73.0:
        return "Sand Hollow"
    if bar_f < 93.0:
        return "Under The Bark — Breakdown"
    return "Stream Bank Convergence"


def _scheduled_target_z_and_behavior(bar_f: float) -> tuple[float, str]:
    """Map 1-based continuous bar_f [1..113] cleanly to (world_z, behavior_state).

    Covers all 6 sections and all 5 scorpion behaviors:
    - Bars 1-11.5: walk across dunes -> Bars 11.5-14.5: alert_pause -> Bars 14.5-17: walk
    - Bars 17-22: walk -> Bars 22-25: alert_pause -> Bars 25-33: climb rocky outcrop -> walk
    - Bars 37-40: walk -> Bars 40-48: climb termite mound/log -> Bars 48-52: alert_pause -> walk
    - Bars 57-59.5: walk into hollow -> Bars 59.5-70: dig sand hollow -> walk to bark
    - Bars 73-75.5: walk into leaf litter -> Bars 75.5-89.5: hide_under_bark -> walk out
    - Bars 93-100: walk along stream bank -> Bars 100-105: climb boulder -> Bars 105-113: pause
    """
    # Piecewise linear waypoints: (bar, z, behavior_on_segment_starting_at_bar)
    waypoints: tuple[tuple[float, float, str], ...] = (
        (1.0, 2.0, "walk"),
        (11.5, 11.5, "alert_pause"),
        (14.5, 11.5, "walk"),
        (22.0, 21.5, "alert_pause"),
        (25.0, 21.5, "climb"),
        (33.5, 33.5, "walk"),
        (40.0, 41.0, "climb"),
        (48.5, 51.0, "alert_pause"),
        (51.5, 51.0, "walk"),
        (59.5, SAND_HOLLOW_Z, "dig"),
        (70.0, SAND_HOLLOW_Z + 0.4, "walk"),
        (75.5, BARK_SHELTER_Z, "hide_under_bark"),
        (89.5, BARK_SHELTER_Z + 0.25, "walk"),
        (100.0, STREAM_BOULDER_Z - 2.6, "climb"),
        (105.5, STREAM_BOULDER_Z + 3.2, "alert_pause"),
        (113.5, STREAM_BOULDER_Z + 3.4, "alert_pause"),
    )

    if bar_f <= waypoints[0][0]:
        return waypoints[0][1], waypoints[0][2]

    for idx in range(len(waypoints) - 1):
        b0, z0, beh = waypoints[idx]
        b1, z1, _ = waypoints[idx + 1]
        if b0 <= bar_f < b1:
            u = (bar_f - b0) / max(1e-4, b1 - b0)
            # Smooth ease-in/out on pauses and starts
            is_hold = beh in ("alert_pause", "dig", "hide_under_bark")
            u_s = 0.5 * (1.0 - math.cos(math.pi * u)) if is_hold else u
            return z0 + (z1 - z0) * u_s, beh

    return waypoints[-1][1], waypoints[-1][2]


def simulate_scorpion_journey(  # pylint: disable=too-many-locals,too-many-branches,too-many-statements
    audio: ObsidianDuneAudioData,
) -> ScorpionJourneySim:
    """Deterministically simulate scorpion gait, climbing, digging, bark hiding & sand particles."""
    rng = np.random.default_rng(11699)
    n_frames = audio.total_frames
    dt = 1.0 / float(max(1, audio.fps))

    states: list[ScorpionFrameState] = []
    wind_frames: list[list[tuple[float, float, float, float, float]]] = []
    dig_frames: list[list[tuple[float, float, float, float, float]]] = []
    seen: set[str] = set()

    # Wind sand streaks in local camera-relative corridor: [dx, y, dz, vx, len, shade]
    wind_streaks: list[list[float]] = []
    for _ in range(38):
        wind_streaks.append(
            [
                float(rng.uniform(-9.0, 9.0)),
                float(rng.uniform(0.15, 3.8)),
                float(rng.uniform(-6.0, 14.0)),
                float(rng.uniform(3.4, 6.8)),
                float(rng.uniform(0.42, 1.05)),
                float(rng.uniform(0.45, 0.95)),
            ]
        )

    # Digging sand/soil bursts: [x, y, z, vx, vy, vz, age, max_age, rad]
    dig_parts: list[list[float]] = []
    dig_acc = 0.0

    gait_phase = 0.0
    dig_phase = 0.0
    prev_z = 2.0
    prev_x = 0.0
    cur_crouch = 0.0
    cur_tail_lift = 0.52

    for f in range(n_frames):
        t = f * dt
        bar_f = float(audio.bar_float[f])
        b1 = float(audio.beat_1x[f])
        b2 = float(audio.beat_2x[f])
        bass_r = float(audio.bass_rms[f])
        kal_r = float(audio.kalimba_rms[f])
        kal_f = float(audio.kalimba_flux[f])
        drm_f = float(audio.drums_flux[f])
        hi_f = float(audio.high_flux[f])

        sec_name = _section_name_for_bar(bar_f)
        z_pos, behavior = _scheduled_target_z_and_behavior(bar_f)
        seen.add(behavior)

        # Gentle naturalistic winding lateral wander along the corridor (centered under bark)
        bark_lock = _smoothstep(68.0, 71.0, z_pos) * (1.0 - _smoothstep(73.5, 76.5, z_pos))
        stream_edge = _smoothstep(80.0, 91.0, z_pos) * 0.65
        x_pos = (0.48 * math.sin(z_pos * 0.17) + stream_edge) * (1.0 - 0.92 * bark_lock)

        dz = z_pos - prev_z
        dx = x_pos - prev_x
        speed = math.hypot(dx, dz) / max(1e-4, dt)
        if speed > 0.08:
            yaw = math.atan2(dx, dz)
        else:
            # Subtle alert head/body orientation scan during pauses & under bark
            yaw = 0.22 * math.sin(t * 0.9) if behavior == "alert_pause" else (
                0.14 * math.sin(t * 0.55) if behavior == "hide_under_bark" else 0.0
            )

        prev_z = z_pos
        prev_x = x_pos

        y_ground = terrain_height(x_pos, z_pos)
        slope_pitch, slope_roll = terrain_slope_pitch_roll(x_pos, z_pos, yaw)

        # Behavior-specific posture & audio-reactive articulation (1x structural + 2x accents)
        target_crouch = (
            1.0 if behavior == "hide_under_bark" else (0.35 if behavior == "dig" else 0.0)
        )
        cur_crouch += (target_crouch - cur_crouch) * 0.14

        if behavior == "alert_pause":
            target_tail = 0.88 + 0.10 * bass_r + 0.06 * kal_f
        elif behavior == "hide_under_bark":
            target_tail = 0.16 + 0.06 * bass_r
        elif behavior == "dig":
            target_tail = 0.64 + 0.10 * math.sin(2.0 * math.pi * b1)
        elif behavior == "climb":
            target_tail = 0.58 + 0.12 * bass_r
        else:
            target_tail = 0.52 + 0.14 * bass_r
        cur_tail_lift += (target_tail - cur_tail_lift) * 0.14

        # Advance tripod walk cycle proportionally to distance covered (+ subtle 1x pulse)
        if behavior in ("walk", "climb"):
            gait_phase += speed * dt * 6.8 + 0.05 * bass_r
        elif behavior == "dig":
            dig_phase += dt * (11.5 + 8.0 * hi_f + 6.0 * drm_f)
            gait_phase += dt * 1.4
        else:
            gait_phase += dt * 0.4

        # Pitch tilts cleanly on climbs, noses down slightly during digging
        if behavior == "dig":
            pitch = slope_pitch - 0.24 - 0.07 * math.sin(dig_phase)
        elif behavior == "hide_under_bark":
            pitch = slope_pitch * 0.35
        else:
            pitch = slope_pitch

        # Pincers open/close to kalimba & 2x transients; sweep wide during alert pause
        pincer_open = float(
            np.clip(
                0.22
                + 0.42 * kal_r
                + 0.38 * kal_f
                + 0.18 * drm_f
                + (0.28 if behavior == "alert_pause" else 0.0)
                + (0.20 * abs(math.sin(dig_phase)) if behavior == "dig" else 0.0),
                0.08,
                1.0,
            )
        )
        if behavior == "alert_pause":
            pincer_sweep = 0.65 * math.sin(t * 2.4 + 0.4 * b1)
        elif behavior == "hide_under_bark":
            pincer_sweep = 0.22 * math.sin(t * 1.2) + 0.12 * kal_f
        elif behavior == "dig":
            pincer_sweep = 0.42 * math.sin(dig_phase)
        else:
            pincer_sweep = 0.16 * math.sin(gait_phase * 0.5)

        # 5-segment curved tail sways to 1x didgeridoo_sub and 2x kalimba_motif
        tail_sway = float(
            np.clip(
                (0.32 + 0.36 * bass_r) * math.sin(2.0 * math.pi * b1 * 0.25)
                + (0.16 + 0.24 * kal_r) * math.sin(2.0 * math.pi * b2 * 0.5)
                + 0.14 * kal_f * math.cos(t * 7.0),
                -1.0,
                1.0,
            )
        )

        # Sink slightly into shelter shadow when crouching under bark or digging hollow
        y_body = y_ground + 0.28 * (1.0 - 0.52 * cur_crouch) + 0.025 * math.sin(gait_phase * 2.0)

        states.append(
            ScorpionFrameState(
                behavior=behavior,
                section_name=sec_name,
                x=float(x_pos),
                y=float(y_body),
                z=float(z_pos),
                yaw=float(yaw),
                pitch=float(pitch),
                roll=float(slope_roll),
                gait_phase=float(gait_phase),
                dig_phase=float(dig_phase),
                pincer_open=pincer_open,
                pincer_sweep=float(pincer_sweep),
                tail_lift=float(np.clip(cur_tail_lift, 0.10, 1.0)),
                tail_sway=tail_sway,
                hide_crouch=float(cur_crouch),
                speed=float(speed),
            )
        )

        # Update wind-blown sand streaks anchored around scorpion's corridor
        w_dune, w_rock, _, w_stream = biome_weights_at(z_pos)
        wind_mult = 1.0 + 0.55 * w_dune + 0.25 * w_rock - 0.35 * w_stream + 0.45 * hi_f
        w_snap: list[tuple[float, float, float, float, float]] = []
        for ws in wind_streaks:
            ws[0] += ws[3] * wind_mult * dt
            if ws[0] > 9.5:
                ws[0] = -9.5
                ws[1] = float(rng.uniform(0.12, 3.6))
                ws[2] = float(rng.uniform(-5.5, 14.0))
            wx = x_pos + ws[0]
            wz = z_pos + ws[2]
            wy = terrain_height(wx, wz) + ws[1]
            w_snap.append((wx, wy, wz, ws[4] * (0.8 + 0.35 * wind_mult), ws[5]))
        wind_frames.append(w_snap)

        # Spawn digging sand/soil kickup particles during Sand Hollow digging
        if behavior == "dig":
            dig_acc += (18.0 + 24.0 * hi_f + 16.0 * drm_f) * dt
            while dig_acc >= 1.0:
                dig_acc -= 1.0
                side = -1.0 if float(rng.random()) < 0.5 else 1.0
                dig_parts.append(
                    [
                        x_pos + side * float(rng.uniform(0.18, 0.44)),
                        y_ground + 0.06,
                        z_pos + float(rng.uniform(0.12, 0.48)),
                        side * float(rng.uniform(0.55, 1.55)),
                        float(rng.uniform(0.85, 1.85)),
                        float(rng.uniform(-1.10, -0.25)),
                        0.0,
                        float(rng.uniform(0.45, 0.95)),
                        float(rng.uniform(0.028, 0.062)),
                    ]
                )

        next_dig: list[list[float]] = []
        d_snap: list[tuple[float, float, float, float, float]] = []
        for dp in dig_parts:
            dp[6] += dt
            if dp[6] >= dp[7]:
                continue
            dp[0] += dp[3] * dt
            dp[1] += dp[4] * dt
            dp[2] += dp[5] * dt
            dp[4] -= 3.8 * dt  # gravity arc
            life = dp[6] / dp[7]
            next_dig.append(dp)
            d_snap.append((dp[0], dp[1], dp[2], dp[8] * (1.0 - 0.35 * life), 1.0 - life))
        dig_parts = next_dig[-48:]
        dig_frames.append(d_snap[-48:])

    return ScorpionJourneySim(
        states=states,
        wind_frames=wind_frames,
        dig_frames=dig_frames,
        behaviors_seen=tuple(sorted(seen)),
    )


# ---------------------------------------------------------------------------
# Low-Poly 3D Mesh Builder
# ---------------------------------------------------------------------------


def _rot_x(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=np.float32)


def _rot_y(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float32)


def _rot_z(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)


class LowPolyMesh:
    """Packed NumPy 3D mesh container for fast flat-shaded software rendering."""

    def __init__(self) -> None:
        self.verts: list[tuple[float, float, float]] = []
        self.faces: list[tuple[int, int, int]] = []
        self.colors: list[tuple[int, int, int]] = []
        self.emissive: list[bool] = []
        self.rim: list[float] = []
        self.bias: list[float] = []

    def add_v(self, x: float, y: float, z: float) -> int:
        """Append a 3D vertex and return its index."""
        idx = len(self.verts)
        self.verts.append((float(x), float(y), float(z)))
        return idx

    def add_tri(  # pylint: disable=too-many-arguments
        self,
        a: int,
        b: int,
        c: int,
        color: tuple[int, int, int],
        *,
        emissive: bool = False,
        rim: float = 0.25,
        bias: float = 0.0,
    ) -> None:
        """Append a flat-shaded triangle face."""
        self.faces.append((a, b, c))
        self.colors.append(color)
        self.emissive.append(emissive)
        self.rim.append(float(rim))
        self.bias.append(float(bias))

    def add_quad(  # pylint: disable=too-many-arguments,too-many-positional-arguments
        self,
        a: int,
        b: int,
        c: int,
        d: int,
        color: tuple[int, int, int],
        *,
        emissive: bool = False,
        rim: float = 0.25,
        bias: float = 0.0,
    ) -> None:
        """Append a quad split into two triangles."""
        self.add_tri(a, b, c, color, emissive=emissive, rim=rim, bias=bias)
        self.add_tri(a, c, d, color, emissive=emissive, rim=rim, bias=bias)

    def add_box(  # pylint: disable=too-many-arguments,too-many-locals
        self,
        center: tuple[float, float, float],
        size: tuple[float, float, float],
        color: tuple[int, int, int],
        *,
        rot: np.ndarray | None = None,
        emissive: bool = False,
        rim: float = 0.35,
        bias: float = 0.0,
    ) -> None:
        """Append an oriented low-poly 3D box."""
        hx, hy, hz = size[0] * 0.5, size[1] * 0.5, size[2] * 0.5
        local = np.array(
            [
                [-hx, -hy, -hz],
                [hx, -hy, -hz],
                [hx, hy, -hz],
                [-hx, hy, -hz],
                [-hx, -hy, hz],
                [hx, -hy, hz],
                [hx, hy, hz],
                [-hx, hy, hz],
            ],
            dtype=np.float32,
        )
        if rot is not None:
            local = local @ rot.T
        world = local + np.array(center, dtype=np.float32)
        base = len(self.verts)
        for row in world:
            self.verts.append((float(row[0]), float(row[1]), float(row[2])))
        for q0, q1, q2, q3 in (
            (0, 1, 2, 3),
            (5, 4, 7, 6),
            (4, 0, 3, 7),
            (1, 5, 6, 2),
            (3, 2, 6, 7),
            (4, 5, 1, 0),
        ):
            self.add_quad(
                base + q0, base + q1, base + q2, base + q3,
                color, emissive=emissive, rim=rim, bias=bias,
            )

    def add_limb(  # pylint: disable=too-many-arguments,too-many-positional-arguments,too-many-locals
        self,
        p0: np.ndarray,
        p1: np.ndarray,
        r0: float,
        r1: float,
        color: tuple[int, int, int],
        *,
        rim: float = 0.45,
        bias: float = -0.02,
    ) -> None:
        """Append a tapered 4-sided chitin limb segment between 3D points p0 and p1."""
        vec = p1 - p0
        length = float(np.linalg.norm(vec))
        if length < 1e-4:
            return
        fwd = vec / length
        ref = np.array([0.0, 1.0, 0.0], dtype=np.float32)
        if abs(float(np.dot(fwd, ref))) > 0.92:
            ref = np.array([1.0, 0.0, 0.0], dtype=np.float32)
        right = np.cross(fwd, ref)
        right /= max(1e-5, float(np.linalg.norm(right)))
        up = np.cross(right, fwd)

        dirs = (right, up, -right, -up)
        ring0 = [self.add_v(*(p0 + d * r0)) for d in dirs]
        ring1 = [self.add_v(*(p1 + d * r1)) for d in dirs]
        for i in range(4):
            j = (i + 1) % 4
            self.add_quad(ring0[i], ring0[j], ring1[j], ring1[i], color, rim=rim, bias=bias)

    def add_spire(  # pylint: disable=too-many-arguments,too-many-positional-arguments,too-many-locals
        self,
        base_pos: tuple[float, float, float],
        height: float,
        radius_base: float,
        radius_top: float,
        sides: int,
        color: tuple[int, int, int],
        *,
        lean_x: float = 0.0,
        lean_z: float = 0.0,
        rim: float = 0.25,
    ) -> None:
        """Append a tapered fluted clay spire (used for sculpted termite mounds)."""
        bx, by, bz = base_pos
        s = max(5, int(sides))
        tiers = 4
        rings: list[list[int]] = []
        for t_i in range(tiers + 1):
            u = t_i / float(tiers)
            y = by + u * height
            r_mid = radius_base * ((1.0 - u) ** 0.78) + radius_top * u
            cx = bx + lean_x * u * u
            cz = bz + lean_z * u * u
            ring = []
            for k in range(s):
                ang = 2.0 * math.pi * k / float(s) + 0.14 * t_i
                flute = 1.0 + 0.14 * math.sin(ang * 3.0 + t_i * 0.7)
                rx_v = cx + math.cos(ang) * r_mid * flute
                rz_v = cz + math.sin(ang) * r_mid * flute
                ring.append(self.add_v(rx_v, y, rz_v))
            rings.append(ring)

        for t_i in range(tiers):
            r_lo = rings[t_i]
            r_hi = rings[t_i + 1]
            shade = 0.88 + 0.14 * (t_i / float(tiers))
            col = (
                int(min(255, color[0] * shade)),
                int(min(255, color[1] * shade)),
                int(min(255, color[2] * shade)),
            )
            for k in range(s):
                kn = (k + 1) % s
                self.add_quad(r_lo[k], r_lo[kn], r_hi[kn], r_hi[k], col, rim=rim)

        tip = self.add_v(bx + lean_x, by + height + radius_top * 0.7, bz + lean_z)
        top_ring = rings[-1]
        for k in range(s):
            self.add_tri(top_ring[k], top_ring[(k + 1) % s], tip, color, rim=rim)

    def add_octahedron(  # pylint: disable=too-many-arguments,too-many-locals
        self,
        center: tuple[float, float, float],
        radius: float,
        color: tuple[int, int, int],
        *,
        scale_y: float = 1.0,
        emissive: bool = False,
        rim: float = 0.25,
        bias: float = 0.0,
    ) -> None:
        """Append an 8-face low-poly octahedron."""
        cx, cy, cz = center
        r = float(radius)
        ry = r * float(scale_y)
        top = self.add_v(cx, cy + ry, cz)
        bot = self.add_v(cx, cy - ry, cz)
        ring = [
            self.add_v(cx + r, cy, cz),
            self.add_v(cx, cy, cz + r),
            self.add_v(cx - r, cy, cz),
            self.add_v(cx, cy, cz - r),
        ]
        for i in range(4):
            j = (i + 1) % 4
            self.add_tri(ring[i], ring[j], top, color, emissive=emissive, rim=rim, bias=bias)
            self.add_tri(ring[j], ring[i], bot, color, emissive=emissive, rim=rim, bias=bias)

    def transform(self, rot: np.ndarray, offset: np.ndarray) -> None:
        """Apply rigid rotation + translation to all vertices in-place."""
        if not self.verts:
            return
        v_arr = np.array(self.verts, dtype=np.float32) @ rot.T + offset.astype(np.float32)
        self.verts = [(float(r[0]), float(r[1]), float(r[2])) for r in v_arr]

    def extend_from(self, other: "LowPolyMesh") -> None:
        """Merge another LowPolyMesh into this mesh."""
        base = len(self.verts)
        self.verts.extend(other.verts)
        self.faces.extend((a + base, b + base, c + base) for a, b, c in other.faces)
        self.colors.extend(other.colors)
        self.emissive.extend(other.emissive)
        self.rim.extend(other.rim)
        self.bias.extend(other.bias)

    def compile(self) -> dict[str, np.ndarray]:
        """Pack mesh lists into contiguous NumPy arrays for projection."""
        if not self.faces:
            return {
                "verts": np.zeros((0, 3), dtype=np.float32),
                "faces": np.zeros((0, 3), dtype=np.int32),
                "colors": np.zeros((0, 3), dtype=np.float32),
                "emissive": np.zeros((0,), dtype=bool),
                "rim": np.zeros((0,), dtype=np.float32),
                "bias": np.zeros((0,), dtype=np.float32),
            }
        return {
            "verts": np.array(self.verts, dtype=np.float32),
            "faces": np.array(self.faces, dtype=np.int32),
            "colors": np.array(self.colors, dtype=np.float32),
            "emissive": np.array(self.emissive, dtype=bool),
            "rim": np.array(self.rim, dtype=np.float32),
            "bias": np.array(self.bias, dtype=np.float32),
        }


# ---------------------------------------------------------------------------
# Articulated Low-Poly Scorpion Rig (Segmented Body, 6 Tripod Legs, Pincers, 5-Seg Tail)
# ---------------------------------------------------------------------------


def build_scorpion_mesh(  # pylint: disable=too-many-locals,too-many-statements
    state: ScorpionFrameState,
) -> LowPolyMesh:
    """Build articulated low-poly obsidian scorpion rig transformed to world pose."""
    mesh = LowPolyMesh()

    # Obsidian-bronze chitin palette
    chitin_dark = (34, 32, 38)
    chitin_mid = (52, 46, 52)
    chitin_plate = (66, 56, 54)
    chitin_leg = (58, 48, 44)
    pincer_col = (76, 58, 48)
    stinger_col = (146, 86, 44)
    eye_col = (212, 148, 52)

    # 1) Prosoma (head carapace) + twin glinting amber eyes + chelicerae
    mesh.add_box((0.0, 0.04, 0.36), (0.44, 0.16, 0.38), chitin_mid, rim=0.68, bias=-0.04)
    mesh.add_box((0.0, 0.11, 0.34), (0.32, 0.06, 0.28), chitin_plate, rim=0.72, bias=-0.05)
    for side in (-1.0, 1.0):
        # Glinting median/lateral eyes peeking out even under bark shadow
        mesh.add_octahedron(
            (side * 0.11, 0.11, 0.52), 0.032, eye_col, emissive=True, rim=0.0, bias=-0.07
        )
        # Small front chelicerae mouthparts
        mesh.add_box(
            (side * 0.07, -0.01, 0.58), (0.06, 0.05, 0.10), chitin_dark, rim=0.4, bias=-0.04
        )

    # 2) Segmented mesosoma (5 overlapping armored dorsal body plates)
    plate_specs = (
        (0.14, 0.48, 0.17, 0.16, chitin_plate),
        (-0.02, 0.50, 0.18, 0.17, chitin_mid),
        (-0.18, 0.46, 0.17, 0.17, chitin_plate),
        (-0.34, 0.40, 0.15, 0.16, chitin_mid),
        (-0.49, 0.31, 0.13, 0.15, chitin_dark),
    )
    for pz, pw, ph, pl, pcol in plate_specs:
        mesh.add_box((0.0, 0.05, pz), (pw, ph, pl), pcol, rim=0.65, bias=-0.03)

    # 3) Articulated Opening/Closing Pincers (Pedipalps)
    for side in (-1.0, 1.0):
        sweep = state.pincer_sweep * (0.28 if side > 0 else -0.22)
        dig_sin = math.sin(state.dig_phase + (0.0 if side < 0 else math.pi))
        dig_dip = -0.14 * max(0.0, dig_sin) if state.behavior == "dig" else 0.0
        shoulder = np.array([side * 0.22, 0.03, 0.46], dtype=np.float32)
        elbow = np.array(
            [side * (0.44 + 0.08 * sweep), 0.06 + dig_dip * 0.4, 0.72 + 0.06 * sweep],
            dtype=np.float32,
        )
        wrist = np.array(
            [side * (0.34 + 0.10 * sweep), 0.05 + dig_dip, 1.02 + 0.05 * sweep],
            dtype=np.float32,
        )
        mesh.add_limb(shoulder, elbow, 0.055, 0.050, chitin_leg, rim=0.55)
        mesh.add_limb(elbow, wrist, 0.052, 0.068, pincer_col, rim=0.65)
        # Claw palm bulb
        mesh.add_octahedron(
            (float(wrist[0]), float(wrist[1]), float(wrist[2])),
            0.095,
            pincer_col,
            scale_y=0.72,
            rim=0.70,
            bias=-0.04,
        )

        # Articulated outer + inner movable pincer jaws opening/closing to kalimba & 2x transients
        ap = 0.06 + 0.14 * state.pincer_open
        outer_tip = wrist + np.array([side * (0.05 + ap * 0.55), 0.01, 0.28], dtype=np.float32)
        inner_tip = wrist + np.array([-side * (0.05 + ap * 0.95), -0.01, 0.26], dtype=np.float32)
        mesh.add_limb(wrist, outer_tip, 0.046, 0.016, pincer_col, rim=0.72)
        mesh.add_limb(wrist, inner_tip, 0.038, 0.014, chitin_plate, rim=0.70)

    # 4) 6 Articulated Walking Legs (3 left + 3 right) with Alternating Tripod Gait
    # Tripod A: (Left 0, Right 1, Left 2) | Tripod B: (Right 0, Left 1, Right 2)
    leg_z_anchors = (0.28, 0.02, -0.24)
    leg_reach_x = (0.62, 0.70, 0.64)
    leg_z_bias = (0.18, -0.02, -0.22)
    crouch_y = -0.26 * (1.0 - 0.45 * state.hide_crouch)

    for leg_idx in range(3):
        for side_idx, side in enumerate((-1.0, 1.0)):
            tripod_offset = 0.0 if ((leg_idx + side_idx) % 2 == 0) else math.pi
            ph = state.gait_phase + tripod_offset

            if state.behavior == "dig" and leg_idx == 0:
                # Rapid front-leg digging strokes kicking sand back
                d_ph = state.dig_phase + (0.0 if side < 0 else math.pi)
                swing_z = 0.22 * math.cos(d_ph)
                lift_y = max(0.0, math.sin(d_ph)) * 0.16
            elif state.behavior in ("walk", "climb"):
                swing_z = 0.17 * math.sin(ph)
                lift_y = max(0.0, math.cos(ph)) * 0.12
            else:
                swing_z = 0.02 * math.sin(ph)
                lift_y = 0.0

            hip = np.array([side * 0.21, 0.01, leg_z_anchors[leg_idx]], dtype=np.float32)
            # Climb slope pushes front legs slightly higher / rear legs braced
            climb_adj = state.pitch * (0.14 if leg_idx == 0 else (-0.12 if leg_idx == 2 else 0.0))
            knee = np.array(
                [
                    side * (leg_reach_x[leg_idx] * 0.66),
                    0.18 * (1.0 - 0.55 * state.hide_crouch) + lift_y * 0.75 + climb_adj,
                    leg_z_anchors[leg_idx] + leg_z_bias[leg_idx] * 0.55 + swing_z * 0.6,
                ],
                dtype=np.float32,
            )
            foot = np.array(
                [
                    side * leg_reach_x[leg_idx],
                    crouch_y + lift_y + climb_adj * 0.5,
                    leg_z_anchors[leg_idx] + leg_z_bias[leg_idx] + swing_z,
                ],
                dtype=np.float32,
            )
            mesh.add_limb(hip, knee, 0.042, 0.032, chitin_leg, rim=0.50)
            mesh.add_limb(knee, foot, 0.030, 0.015, chitin_dark, rim=0.45)

    # 5) 5-Segment Curved Stinger Tail (Metasoma + Telson) swaying to didgeridoo & kalimba
    tail_base = np.array([0.0, 0.06, -0.56], dtype=np.float32)
    lift = state.tail_lift
    sway = state.tail_sway

    # Segment pitches curl backward, upward, then arc forward over the carapace
    seg_lengths = (0.24, 0.24, 0.23, 0.22, 0.21)
    seg_radii = ((0.088, 0.076), (0.074, 0.064), (0.062, 0.054), (0.052, 0.044), (0.044, 0.036))
    # Angles in YZ plane measured from -Z axis upward toward +Y and curling over to +Z
    base_angles = (
        0.24 + 0.36 * lift,
        0.72 + 0.62 * lift,
        1.28 + 0.78 * lift,
        1.88 + 0.86 * lift,
        2.44 + 0.84 * lift,
    )
    prev_pt = tail_base
    for s_i in range(5):
        ang = base_angles[s_i]
        seg_len = seg_lengths[s_i]
        lat = sway * (0.045 * (s_i + 1))
        step = np.array(
            [lat, math.sin(ang) * seg_len, -math.cos(ang) * seg_len],
            dtype=np.float32,
        )
        next_pt = prev_pt + step
        col = chitin_plate if s_i % 2 == 0 else chitin_mid
        mesh.add_limb(prev_pt, next_pt, seg_radii[s_i][0], seg_radii[s_i][1], col, rim=0.68)
        prev_pt = next_pt

    # Bulbous venom vesicle (telson) + curved amber-obsidian stinger barb
    mesh.add_octahedron(
        (float(prev_pt[0]), float(prev_pt[1]), float(prev_pt[2])),
        0.064,
        stinger_col,
        scale_y=0.9,
        rim=0.78,
        bias=-0.05,
    )
    barb_tip = prev_pt + np.array([sway * 0.06, -0.05 + 0.04 * lift, 0.16], dtype=np.float32)
    mesh.add_limb(prev_pt, barb_tip, 0.026, 0.008, stinger_col, rim=0.80, bias=-0.06)

    # Transform rig from local scorpion frame to world pose (pitch climbs, yaw turns, roll banks)
    rot_world = _rot_y(state.yaw) @ _rot_x(-state.pitch) @ _rot_z(state.roll)
    mesh.transform(rot_world, np.array([state.x, state.y, state.z], dtype=np.float32))
    return mesh


# ---------------------------------------------------------------------------
# Multi-Biome Static Props & Sliding Terrain Corridor Builder
# ---------------------------------------------------------------------------


def build_environment_props() -> list[tuple[float, LowPolyMesh]]:  # pylint: disable=too-many-locals,too-many-statements
    """Pre-build deterministic multi-biome world props tagged by their Z coordinate for culling."""
    rng = np.random.default_rng(11622)
    props: list[tuple[float, LowPolyMesh]] = []

    # 1) Rocky Outcrops along dunes & Rocky Ridge (z = 6..58)
    rock_specs = (
        (-2.3, 11.8, 0.95, 0.72),
        (2.7, 15.4, 1.15, 0.85),
        (-1.8, 22.2, 1.05, 0.82),
        (1.9, 25.0, 1.25, 0.95),
        (-2.4, 29.2, 1.45, 1.10),
        (2.4, 32.5, 1.20, 0.88),
        (-2.8, 38.5, 1.35, 0.92),
        (2.9, 54.0, 1.10, 0.78),
        (-2.5, 60.5, 0.95, 0.65),
        (2.2, 63.0, 0.88, 0.60),
    )
    for rx, rz, rad, sy in rock_specs:
        m = LowPolyMesh()
        ry = terrain_height(rx, rz) + rad * sy * 0.25
        m.add_octahedron((rx, ry, rz), rad, (86, 74, 68), scale_y=sy, rim=0.35)
        m.add_octahedron(
            (rx + rad * 0.45, ry - rad * 0.12, rz - rad * 0.25),
            rad * 0.58,
            (72, 62, 58),
            scale_y=sy * 0.85,
            rim=0.30,
        )
        props.append((rz, m))

    # 2) Sculpted Termite Mounds (fluted red-ochre clay spires, z = 34..58)
    mound_specs = (
        (-3.2, 36.5, 2.75, 0.92, 0.14, 0.18),
        (3.4, 42.0, 3.35, 1.08, -0.22, 0.10),
        (-2.8, 48.2, 2.95, 0.98, 0.16, -0.14),
        (3.1, 52.8, 2.30, 0.82, -0.14, 0.12),
    )
    for mx, mz, mh, mrad, lx, lz in mound_specs:
        m = LowPolyMesh()
        my = terrain_height(mx, mz) - 0.18
        m.add_spire((mx, my, mz), mh, mrad, 0.14, 7, (142, 92, 62), lean_x=lx, lean_z=lz, rim=0.32)
        m.add_spire(
            (mx + mrad * 0.52, my, mz - mrad * 0.35),
            mh * 0.64,
            mrad * 0.58,
            0.10,
            6,
            (126, 80, 54),
            lean_x=-lx * 0.6,
            lean_z=lz * 0.5,
            rim=0.28,
        )
        props.append((mz, m))

    # 3) Fallen Weathered Log across climb zone (MOUND_CLIMB_Z - 1.5)
    log_m = LowPolyMesh()
    ly = terrain_height(0.0, MOUND_CLIMB_Z - 1.2) + 0.14
    log_m.add_box(
        (0.0, ly, MOUND_CLIMB_Z - 1.2),
        (3.4, 0.36, 0.44),
        (92, 70, 52),
        rot=_rot_y(0.24) @ _rot_z(0.05),
        rim=0.35,
    )
    props.append((MOUND_CLIMB_Z - 1.2, log_m))

    # 4) Hero Curved Fallen Tree Bark Shelter (BARK_SHELTER_Z = 71.5, Bars 73-92 breakdown)
    # Arches cleanly over the scorpion so pincers & eyes peek out from cool shadow underneath!
    bark_m = LowPolyMesh()
    by0 = terrain_height(0.0, BARK_SHELTER_Z)
    arch_segs = 8
    arch_w = 1.38
    arch_h = 0.82
    bark_len = 2.65
    for i in range(arch_segs):
        a0 = math.pi * (i / float(arch_segs))
        a1 = math.pi * ((i + 1) / float(arch_segs))
        am = 0.5 * (a0 + a1)
        cx = math.cos(am) * arch_w
        cy = by0 + math.sin(am) * arch_h + 0.08
        seg_w = math.hypot(
            (math.cos(a1) - math.cos(a0)) * arch_w,
            (math.sin(a1) - math.sin(a0)) * arch_h,
        )
        rot_arch = _rot_z(am - math.pi * 0.5)
        col = (82, 58, 42) if i % 2 == 0 else (68, 48, 36)
        bark_m.add_box(
            (cx, cy, BARK_SHELTER_Z),
            (seg_w * 1.06, 0.14, bark_len),
            col,
            rot=rot_arch,
            rim=0.34,
        )
    # Scattered secondary fallen bark slabs around the forest clearing
    for bx, bz, bw, bl, byaw in (
        (-2.6, 68.4, 0.95, 1.75, 0.42),
        (2.4, 73.8, 0.88, 1.55, -0.58),
        (-2.2, 76.6, 0.82, 1.40, 0.25),
    ):
        by_s = terrain_height(bx, bz) + 0.14
        bark_m.add_box((bx, by_s, bz), (bw, 0.12, bl), (76, 54, 40), rot=_rot_y(byaw), rim=0.30)
    props.append((BARK_SHELTER_Z, bark_m))

    # 5) Leaf Litter Clusters around Fallen Bark & Forest-to-Stream Transition (z = 64..84)
    leaf_colors = ((124, 84, 44), (108, 68, 38), (138, 102, 52), (88, 72, 42))
    for _ in range(54):
        lx = float(rng.uniform(-4.4, 4.4))
        lz = float(rng.uniform(64.0, 84.5))
        ly_l = terrain_height(lx, lz) + 0.03
        lm = LowPolyMesh()
        col = leaf_colors[int(rng.integers(0, len(leaf_colors)))]
        rad = float(rng.uniform(0.16, 0.34))
        ang = float(rng.uniform(0.0, 6.28))
        v0 = lm.add_v(lx + math.cos(ang) * rad, ly_l + 0.02, lz + math.sin(ang) * rad)
        v1 = lm.add_v(
            lx + math.cos(ang + 2.1) * rad * 0.72, ly_l, lz + math.sin(ang + 2.1) * rad * 0.72
        )
        v2 = lm.add_v(
            lx + math.cos(ang + 4.2) * rad * 0.72,
            ly_l + 0.01,
            lz + math.sin(ang + 4.2) * rad * 0.72,
        )
        lm.add_tri(v0, v1, v2, col, rim=0.22, bias=-0.01)
        props.append((lz, lm))

    # 6) Stream Bank Smooth Wet Pebbles & Damp Bank Stones (z = 78..98)
    pebble_colors = ((94, 96, 102), (76, 82, 88), (110, 104, 96), (62, 68, 76))
    for _ in range(42):
        px = float(rng.uniform(-1.6, 5.4))
        pz = float(rng.uniform(78.5, 97.5))
        py_p = terrain_height(px, pz) + 0.05
        pm = LowPolyMesh()
        col = pebble_colors[int(rng.integers(0, len(pebble_colors)))]
        rad = float(rng.uniform(0.14, 0.38))
        pm.add_octahedron((px, py_p, pz), rad, col, scale_y=0.52, rim=0.48)
        props.append((pz, pm))

    return props


def build_local_terrain_and_stream(  # pylint: disable=too-many-locals
    center_z: float,
    t_sec: float,
    clouds_rms: float,
) -> LowPolyMesh:
    """Build a crisp sliding low-poly terrain & shallow stream mesh around center_z."""
    mesh = LowPolyMesh()
    z_min = max(-4.0, math.floor(center_z - 7.0))
    z_max = min(JOURNEY_Z_MAX + 16.0, math.ceil(center_z + 22.0))
    dz = 1.65
    dx = 1.55
    xs = [(-9.3 + i * dx) for i in range(13)]
    n_z = max(2, int(round((z_max - z_min) / dz)) + 1)
    zs = [z_min + j * dz for j in range(n_z)]

    grid_idx: list[list[int]] = []
    for zv in zs:
        row: list[int] = []
        for xv in xs:
            row.append(mesh.add_v(xv, terrain_height(xv, zv), zv))
        grid_idx.append(row)

    # Biome ground palettes: warm obsidian-ochre sand -> dry clay/stone -> forest humus -> damp soil
    c_dune = np.array([154.0, 118.0, 82.0], dtype=np.float32)
    c_rock = np.array([128.0, 96.0, 74.0], dtype=np.float32)
    c_bark = np.array([86.0, 70.0, 56.0], dtype=np.float32)
    c_soil = np.array([64.0, 62.0, 58.0], dtype=np.float32)

    for j in range(n_z - 1):
        z_mid = 0.5 * (zs[j] + zs[j + 1])
        wd, wr, wb, ws = biome_weights_at(z_mid)
        base_col = wd * c_dune + wr * c_rock + wb * c_bark + ws * c_soil
        for i in range(len(xs) - 1):
            x_mid = 0.5 * (xs[i] + xs[i + 1])
            # Darken damp soil right beside the shallow stream bank
            damp = ws * math.exp(-(((x_mid - STREAM_CENTER_X) / 3.4) ** 2))
            checker = 0.94 if ((i + j) % 2 == 0) else 1.04
            col_f = base_col * (1.0 - 0.34 * damp) * checker
            col = (
                int(np.clip(col_f[0], 18, 220)),
                int(np.clip(col_f[1], 18, 220)),
                int(np.clip(col_f[2], 18, 220)),
            )
            a = grid_idx[j][i]
            b = grid_idx[j][i + 1]
            c = grid_idx[j + 1][i + 1]
            d = grid_idx[j + 1][i]
            mesh.add_quad(a, b, c, d, col, rim=0.14, bias=0.08)

    # Shallow stream water sheet (z >= 78) with subtle audio-reactive specular shimmer
    if z_max >= 78.0:
        w_z0 = max(78.0, z_min)
        w_z1 = z_max
        w_steps = max(2, int(round((w_z1 - w_z0) / 1.8)))
        w_xs = (STREAM_CENTER_X - 2.1, STREAM_CENTER_X, STREAM_CENTER_X + 2.3)
        w_rows: list[list[int]] = []
        for k in range(w_steps + 1):
            zv = w_z0 + (w_z1 - w_z0) * (k / float(w_steps))
            row_w = []
            for xv in w_xs:
                rip = 0.028 * math.sin(zv * 1.4 - t_sec * 3.2 + xv * 0.9)
                row_w.append(mesh.add_v(xv, -0.34 + rip, zv))
            w_rows.append(row_w)
        shimmer = int(20 * clouds_rms)
        for k in range(w_steps):
            for c_i in range(2):
                col = (
                    (54 + shimmer, 84 + shimmer, 102 + shimmer)
                    if (k + c_i) % 2 == 0
                    else (46 + shimmer, 74 + shimmer, 92 + shimmer)
                )
                mesh.add_quad(
                    w_rows[k][c_i],
                    w_rows[k][c_i + 1],
                    w_rows[k + 1][c_i + 1],
                    w_rows[k + 1][c_i],
                    col,
                    emissive=False,
                    rim=0.62,
                    bias=-0.02,
                )

    return mesh


# ---------------------------------------------------------------------------
# 3D Obsidian Dune Scorpion Renderer
# ---------------------------------------------------------------------------


class ObsidianDuneRenderer:  # pylint: disable=too-many-instance-attributes,too-few-public-methods
    """Flat-shaded 3D scorpion journey renderer across dunes, mounds, bark shelter & stream."""

    def __init__(  # pylint: disable=too-many-arguments
        self,
        pygame_mod,
        audio: ObsidianDuneAudioData,
        sim: ScorpionJourneySim,
        *,
        width: int = NATIVE_W,
        height: int = NATIVE_H,
    ) -> None:
        self.pg = pygame_mod
        self.audio = audio
        self.sim = sim
        self.width = max(160, int(width))
        self.height = max(120, int(height))
        self.canvas = pygame_mod.Surface((self.width, self.height))
        self.props = build_environment_props()
        self.last_behavior: str = "walk"

    def _draw_sky_and_haze(self, z_pos: float, bass_r: float) -> None:  # pylint: disable=too-many-locals
        """Render atmospheric desert-to-dusk sky gradient & dusty horizon haze."""
        wd, wr, wb, ws = biome_weights_at(z_pos)
        # Neutral hypnotic desert twilight palette shifting subtly across biomes
        top = (
            wd * np.array([34.0, 38.0, 50.0])
            + wr * np.array([38.0, 36.0, 48.0])
            + wb * np.array([22.0, 26.0, 34.0])
            + ws * np.array([24.0, 34.0, 48.0])
        )
        mid = (
            wd * np.array([86.0, 74.0, 68.0])
            + wr * np.array([94.0, 72.0, 62.0])
            + wb * np.array([48.0, 46.0, 46.0])
            + ws * np.array([58.0, 68.0, 76.0])
        )
        hor = (
            wd * np.array([154.0, 124.0, 94.0])
            + wr * np.array([146.0, 108.0, 82.0])
            + wb * np.array([76.0, 68.0, 58.0])
            + ws * np.array([96.0, 104.0, 102.0])
        ) * (0.94 + 0.10 * bass_r)

        step = 4
        h_max = int(self.height * 0.62)
        for y in range(0, self.height, step):
            u = min(1.0, y / float(max(1, h_max)))
            if u < 0.55:
                k = u / 0.55
                col = top * (1.0 - k) + mid * k
            else:
                k = (u - 0.55) / 0.45
                col = mid * (1.0 - k) + hor * k
            rgb = (
                int(np.clip(col[0], 0, 235)),
                int(np.clip(col[1], 0, 235)),
                int(np.clip(col[2], 0, 235)),
            )
            self.pg.draw.rect(self.canvas, rgb, (0, y, self.width, step))

    def _camera_for_state(
        self, state: ScorpionFrameState, f: int
    ) -> tuple[np.ndarray, np.ndarray]:
        """Compute smooth tracking camera framing walk, climb, dig & hide-under-bark cleanly."""
        t = f / float(max(1, self.audio.fps))
        if state.behavior == "hide_under_bark":
            # Low front-3/4 angle peering into the curved bark arch to see pincers & glinting eyes
            cam_pos = np.array(
                [
                    state.x + 0.58 + 0.20 * math.sin(t * 0.45),
                    state.y + 0.36,
                    state.z + 2.55,
                ],
                dtype=np.float32,
            )
            target = np.array([state.x, state.y + 0.14, state.z + 0.12], dtype=np.float32)
        elif state.behavior == "dig":
            # Intimate low side-3/4 framing front legs, pincers & flying sand particles
            cam_pos = np.array(
                [
                    state.x + 1.95 * math.cos(t * 0.25),
                    state.y + 0.92,
                    state.z + 1.65,
                ],
                dtype=np.float32,
            )
            target = np.array([state.x, state.y + 0.16, state.z + 0.22], dtype=np.float32)
        elif state.behavior == "alert_pause":
            # Poised front-3/4 silhouette showcasing raised stinger tail & sweeping pincers
            cam_pos = np.array(
                [
                    state.x - 1.85,
                    state.y + 0.95,
                    state.z + 2.15,
                ],
                dtype=np.float32,
            )
            target = np.array([state.x, state.y + 0.30, state.z + 0.05], dtype=np.float32)
        else:
            # Smooth cinematic side-3/4 tracking across dunes, climbs, mounds & stream bank
            orb_x = -2.35 + 0.55 * math.sin(t * 0.18)
            orb_y = 1.48 + (0.28 if state.behavior == "climb" else 0.0)
            orb_z = -2.55 if state.behavior == "walk" else -2.15
            cam_pos = np.array(
                [state.x + orb_x, state.y + orb_y, state.z + orb_z],
                dtype=np.float32,
            )
            target = np.array([state.x + 0.25, state.y + 0.28, state.z + 0.85], dtype=np.float32)

        fwd = target - cam_pos
        fwd /= max(1e-5, float(np.linalg.norm(fwd)))
        up_w = np.array([0.0, 1.0, 0.0], dtype=np.float32)
        right = np.cross(fwd, up_w)
        r_norm = float(np.linalg.norm(right))
        right = right / r_norm if r_norm > 1e-5 else np.array([1.0, 0.0, 0.0], dtype=np.float32)
        up = np.cross(right, fwd)
        rot = np.stack((right, up, fwd), axis=0).astype(np.float32)
        return cam_pos, rot

    def render_frame(self, frame_idx: int):  # pylint: disable=too-many-locals,too-many-statements
        """Render a single native 3D frame onto self.canvas and return the Surface."""
        f = max(0, min(self.audio.total_frames - 1, int(frame_idx)))
        t_sec = f / float(max(1, self.audio.fps))
        state = self.sim.states[f]
        bass_r = float(self.audio.bass_rms[f])
        clouds_r = float(self.audio.clouds_rms[f])
        self.last_behavior = state.behavior

        self._draw_sky_and_haze(state.z, bass_r)
        cam_pos, cam_rot = self._camera_for_state(state, f)

        # Assemble local terrain, culled biome props, articulated scorpion, and particles
        scene = build_local_terrain_and_stream(state.z, t_sec, clouds_r)
        for prop_z, prop_mesh in self.props:
            if -8.5 <= (prop_z - state.z) <= 23.0:
                scene.extend_from(prop_mesh)
        scene.extend_from(build_scorpion_mesh(state))

        # Wind-blown sand streaks & digging soil particles
        for wx, wy, wz, wlen, wshade in self.sim.wind_frames[f]:
            sv = int(140 + 55 * wshade)
            v0 = scene.add_v(wx - wlen * 0.5, wy, wz)
            v1 = scene.add_v(wx + wlen * 0.5, wy + 0.025, wz)
            v2 = scene.add_v(wx, wy + 0.055, wz + 0.04)
            scene.add_tri(
                v0, v1, v2, (sv, int(sv * 0.85), int(sv * 0.65)), emissive=True, bias=-0.04
            )

        for dx_p, dy_p, dz_p, drad, dshade in self.sim.dig_frames[f]:
            sv = int(115 + 65 * dshade)
            scene.add_octahedron(
                (dx_p, dy_p, dz_p),
                drad,
                (sv, int(sv * 0.78), int(sv * 0.56)),
                emissive=False,
                rim=0.2,
                bias=-0.05,
            )

        data = scene.compile()
        verts = data["verts"]
        faces = data["faces"]
        if faces.shape[0] == 0:
            return self.canvas

        colors = data["colors"]
        emissive = data["emissive"]
        rim_w = data["rim"]
        bias = data["bias"]

        cam_v = (verts - cam_pos) @ cam_rot.T
        tri_v = cam_v[faces]

        valid = tri_v[:, :, 2].min(axis=1) > 0.22
        w_tri = verts[faces]
        normals = np.cross(w_tri[:, 1] - w_tri[:, 0], w_tri[:, 2] - w_tri[:, 0])
        n_len = np.linalg.norm(normals, axis=1, keepdims=True)
        valid &= n_len[:, 0] > 1e-6

        tri_v = tri_v[valid]
        w_tri = w_tri[valid]
        normals = normals[valid] / n_len[valid]
        colors = colors[valid]
        emissive = emissive[valid]
        rim_w = rim_w[valid]
        bias = bias[valid]

        focal = float(self.width) * 0.90
        zs = tri_v[:, :, 2]
        sx = np.round((tri_v[:, :, 0] / zs) * focal + (self.width * 0.5))
        sy = np.round(-(tri_v[:, :, 1] / zs) * focal + (self.height * 0.5))

        in_view = (
            (sx.max(axis=1) >= -24)
            & (sx.min(axis=1) <= self.width + 24)
            & (sy.max(axis=1) >= -24)
            & (sy.min(axis=1) <= self.height + 24)
        )
        tri_v = tri_v[in_view]
        w_tri = w_tri[in_view]
        normals = normals[in_view]
        colors = colors[in_view]
        emissive = emissive[in_view]
        rim_w = rim_w[in_view]
        bias = bias[in_view]
        sx = sx[in_view].astype(np.int32)
        sy = sy[in_view].astype(np.int32)

        # Low desert sun directional key light + cool twilight fill + rim sheen
        sun_dir = np.array([0.52, 0.68, -0.51], dtype=np.float32)
        sun_dir /= float(np.linalg.norm(sun_dir))
        n_sun = np.abs(normals @ sun_dir)
        key_rgb = (0.34 + 0.62 * n_sun)[:, np.newaxis] * np.array(
            [1.06, 0.95, 0.84], dtype=np.float32
        )

        # Subtle cool twilight sky bounce
        sky_fill = (0.14 + 0.14 * np.clip(normals[:, 1], 0.0, 1.0))[:, np.newaxis] * np.array(
            [0.62, 0.74, 0.92], dtype=np.float32
        )

        # Grazing chitin/pebble specular rim highlight
        tri_center = w_tri.mean(axis=1)
        view_dir = cam_pos - tri_center
        view_dir /= np.maximum(1e-4, np.linalg.norm(view_dir, axis=1, keepdims=True))
        grazing = np.clip(1.0 - np.abs(np.sum(normals * view_dir, axis=1)), 0.0, 1.0)
        rim_rgb = (rim_w * (grazing ** 1.65) * 0.42)[:, np.newaxis] * np.array(
            [1.15, 0.96, 0.74], dtype=np.float32
        )

        # Cool shadow darkening under the curved bark shelter during breakdown
        bark_shadow = 1.0 - 0.34 * state.hide_crouch
        total_light = (key_rgb + sky_fill + rim_rgb) * np.float32(bark_shadow)
        lit = np.where(emissive[:, np.newaxis], colors, colors * total_light)

        # Dusty horizon haze depth fog
        depths = tri_v[:, :, 2].mean(axis=1)
        wd, wr, wb, ws = biome_weights_at(state.z)
        fog_col = (
            wd * np.array([138.0, 112.0, 86.0], dtype=np.float32)
            + wr * np.array([128.0, 96.0, 74.0], dtype=np.float32)
            + wb * np.array([64.0, 58.0, 52.0], dtype=np.float32)
            + ws * np.array([82.0, 90.0, 92.0], dtype=np.float32)
        )
        fog_f = np.clip((depths - 7.5) / 16.5, 0.0, 0.62)[:, np.newaxis]
        fog_f = np.where(emissive[:, np.newaxis], fog_f * 0.30, fog_f)
        final_rgb = np.clip(lit * (1.0 - fog_f) + fog_col * fog_f, 0.0, 238.0).astype(np.uint8)

        order = np.argsort(-(depths + bias))
        draw_poly = self.pg.draw.polygon
        canvas = self.canvas
        for idx in order:
            c = final_rgb[idx]
            pts = (
                (int(sx[idx, 0]), int(sy[idx, 0])),
                (int(sx[idx, 1]), int(sy[idx, 1])),
                (int(sx[idx, 2]), int(sy[idx, 2])),
            )
            draw_poly(canvas, (int(c[0]), int(c[1]), int(c[2])), pts)

        return canvas


# ---------------------------------------------------------------------------
# Pipeline Loaders & Dual Entrypoints (960x720 Preview + 1280x960 MP4 Export)
# ---------------------------------------------------------------------------


def _load_optional_stem_mono(track_name: str, layer_name: str) -> np.ndarray | None:
    stem_path = track_stem_ogg(track_name, layer_name)
    if not stem_path.exists():
        return None
    _, mono, _ = load_audio_stereo_and_mono(stem_path, sample_rate=SAMPLE_RATE)
    return mono


def _load_obsidian_dune_pipeline(  # pylint: disable=too-many-locals
    pygame_mod,
    track_name: str = "obsidian_dune",
) -> tuple[ObsidianDuneRenderer, np.ndarray, int, Path]:
    """Load master.ogg, arrangement_map.json, and available stems, then pre-simulate journey."""
    audio_path = track_master_ogg(track_name)
    map_path = track_map_path(track_name)
    if not audio_path.exists() or not map_path.exists():
        raise FileNotFoundError(
            f"Missing {audio_path} or {map_path}; render first with: "
            f"python3 main.py --track {track_name} --stems"
        )
    with map_path.open(encoding="utf-8") as fh:
        amap = json.load(fh)
    stereo, master_mono, sr = load_audio_stereo_and_mono(audio_path, sample_rate=SAMPLE_RATE)

    bass_mono = _load_optional_stem_mono(track_name, "bass")
    if bass_mono is None:
        bass_mono = _load_optional_stem_mono(track_name, "didgeridoo_sub")
    kalimba_mono = _load_optional_stem_mono(track_name, "kalimba_motif")
    drums_mono = _load_optional_stem_mono(track_name, "drums_idm")
    perc_mono = _load_optional_stem_mono(track_name, "perc_mineral")
    clouds_mono = _load_optional_stem_mono(track_name, "granular_clouds")

    audio_data = extract_obsidian_dune_audio_data(
        master_mono,
        sr,
        amap,
        fps=FPS,
        bass_mono=bass_mono,
        kalimba_mono=kalimba_mono,
        drums_mono=drums_mono,
        perc_mono=perc_mono,
        clouds_mono=clouds_mono,
    )
    sim = simulate_scorpion_journey(audio_data)
    renderer = ObsidianDuneRenderer(pygame_mod, audio_data, sim)
    return renderer, stereo, sr, audio_path


def run_visualizer(track_name: str = "obsidian_dune") -> int:  # pylint: disable=too-many-locals
    """Launch 960x720 live preview synced to output/<track>/master.ogg."""
    import pygame  # pylint: disable=import-outside-toplevel

    from player import Deck  # pylint: disable=import-outside-toplevel

    try:
        pygame.mixer.pre_init(SAMPLE_RATE, -16, 2, 1024)
        pygame.init()
        renderer, stereo, sr, _ = _load_obsidian_dune_pipeline(pygame, track_name)
    except FileNotFoundError as exc:
        print(exc)
        return 1

    screen = pygame.display.set_mode((PREVIEW_W, PREVIEW_H))
    pygame.display.set_caption(
        f"Obsidian Dune — 3D Scorpion Journey ({NATIVE_W}x{NATIVE_H} -> {PREVIEW_W}x{PREVIEW_H})"
    )
    clock = pygame.time.Clock()
    deck = Deck(pygame, stereo, sample_rate=sr)
    deck.play()

    running = True
    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key in (pygame.K_ESCAPE, pygame.K_q):
                    running = False
                elif event.key == pygame.K_SPACE:
                    deck.toggle()
                elif event.key == pygame.K_LEFT:
                    cur_s = deck.current_sample() / float(sr)
                    deck.seek_seconds(max(0.0, cur_s - 5.0))
                elif event.key == pygame.K_RIGHT:
                    cur_s = deck.current_sample() / float(sr)
                    deck.seek_seconds(min(renderer.audio.duration_sec - 0.1, cur_s + 5.0))

        cur_sample = deck.current_sample()
        if deck.playing and cur_sample >= deck.total:
            deck.pause()
            deck.pos = 0
        frame_idx = min(renderer.audio.total_frames - 1, int((cur_sample / float(sr)) * FPS))

        canvas = renderer.render_frame(frame_idx)
        pygame.transform.scale(canvas, (PREVIEW_W, PREVIEW_H), screen)
        pygame.display.flip()
        clock.tick(FPS)

    deck.pause()
    pygame.quit()
    return 0


def export_video(  # pylint: disable=too-many-locals
    track_name: str = "obsidian_dune",
    output_path: Path | None = None,
    max_duration: float | None = None,
) -> int:
    """Deterministically render 1280x960 @ 30 FPS frames and pipe into ffmpeg MP4."""
    if shutil.which("ffmpeg") is None:
        print("Error: ffmpeg is not installed or not found on PATH.")
        return 1

    if "DISPLAY" not in os.environ and "SDL_VIDEODRIVER" not in os.environ:
        os.environ["SDL_VIDEODRIVER"] = "dummy"
    os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

    import pygame  # pylint: disable=import-outside-toplevel

    pygame.init()
    try:
        renderer, _, _, audio_path = _load_obsidian_dune_pipeline(pygame, track_name)
    except FileNotFoundError as exc:
        print(exc)
        pygame.quit()
        return 1

    out_dir = track_output_dir(track_name)
    out_dir.mkdir(parents=True, exist_ok=True)
    mp4_path = output_path if output_path is not None else (out_dir / f"{track_name}.mp4")

    total_frames = renderer.audio.total_frames
    if max_duration is not None and max_duration > 0.0:
        total_frames = min(total_frames, max(1, int(round(max_duration * FPS))))

    cmd = [
        "ffmpeg",
        "-y",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-vcodec",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{EXPORT_W}x{EXPORT_H}",
        "-r",
        str(FPS),
        "-i",
        "-",
        "-i",
        str(audio_path),
        "-c:v",
        "libx264",
        "-preset",
        "medium",
        "-crf",
        "16",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-b:a",
        "320k",
        "-shortest",
        "-movflags",
        "+faststart",
        str(mp4_path),
    ]

    print(
        f"Exporting {mp4_path} ({EXPORT_W}x{EXPORT_H} @ {FPS} FPS, "
        f"{total_frames} frames / {format_timestamp(total_frames / float(FPS))})..."
    )
    scaled_surf = pygame.Surface((EXPORT_W, EXPORT_H))
    t_start = time.monotonic()

    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
        assert proc.stdin is not None
        try:
            for frame_idx in range(total_frames):
                canvas = renderer.render_frame(frame_idx)
                pygame.transform.scale(canvas, (EXPORT_W, EXPORT_H), scaled_surf)
                proc.stdin.write(pygame.image.tobytes(scaled_surf, "RGB"))

                if frame_idx % 30 == 0 or frame_idx == total_frames - 1:
                    done = frame_idx + 1
                    pct = 100.0 * done / float(total_frames)
                    elapsed = max(0.001, time.monotonic() - t_start)
                    fps_rate = done / elapsed
                    eta = (total_frames - done) / max(0.1, fps_rate)
                    bar_w = 28
                    filled = int(bar_w * done / float(total_frames))
                    prog_bar = "#" * filled + "-" * (bar_w - filled)
                    sys.stdout.write(
                        f"\r  [{prog_bar}] {pct:5.1f}%  {done:4d}/{total_frames}  "
                        f"{fps_rate:5.1f} fps  ETA {int(eta):3d}s "
                    )
                    sys.stdout.flush()
        finally:
            proc.stdin.close()
        ret = proc.wait()

    print()
    pygame.quit()
    if ret != 0:
        print(f"ffmpeg failed with exit code {ret}")
        return ret

    size_mb = mp4_path.stat().st_size / (1024.0 * 1024.0)
    elapsed_total = time.monotonic() - t_start
    print(f"Wrote video: {mp4_path} ({size_mb:.1f} MB) in {elapsed_total:.1f}s")
    return 0


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="3D articulated scorpion journey visualizer & MP4 exporter for Obsidian Dune."
    )
    parser.add_argument(
        "--track", default="obsidian_dune", help="Track name (default: obsidian_dune)"
    )
    parser.add_argument(
        "--export-video",
        "--render-video",
        dest="export_video",
        action="store_true",
        help="Export 1280x960 30 FPS MP4 via ffmpeg instead of live preview.",
    )
    parser.add_argument(
        "--duration",
        type=float,
        default=None,
        help="Optional duration cap in seconds for quick export tests.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint when running visualizer_obsidian_dune.py directly."""
    args = _parse_args(argv)
    if args.export_video:
        return export_video(track_name=args.track, max_duration=args.duration)
    return run_visualizer(track_name=args.track)


if __name__ == "__main__":
    sys.exit(main())
