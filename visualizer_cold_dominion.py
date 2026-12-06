#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-SA-4.0
# Copyright 2026 Dustin Massop
"""3D buried low-poly skull visualizer & MP4 exporter for Cold Dominion (138 BPM Dark Phonk)."""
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

# Photosensitivity-safe camera cut policy (strict >= 2.4s cooldown, zero white flashes)
MIN_CUT_COOLDOWN_SEC: float = 2.4
CUT_DURATION_MIN_SEC: float = 0.35
CUT_DURATION_MAX_SEC: float = 0.70
CUT_RETURN_BLEND_SEC: float = 0.18

ALT_ANGLE_NAMES: tuple[str, ...] = (
    "wide_castle_gate",
    "front_teeth_macro",
    "cheekbone_three_quarter",
)

# Scene spatial anchors (Y-up, camera in +Z looking toward -Z castle entrance)
SKULL_ANCHOR: np.ndarray = np.array([-0.44, 0.14, 0.42], dtype=np.float32)
SKULL_BURIAL_EULER: tuple[float, float, float] = (0.14, 0.24, -0.22)  # (pitch_x, yaw_y, roll_z)
CASTLE_ARCH_CENTER_X: float = 0.45
CASTLE_WALL_Z: float = -5.65
TORCH_LEFT_POS: np.ndarray = np.array([CASTLE_ARCH_CENTER_X - 1.92, 2.02, CASTLE_WALL_Z + 0.56], dtype=np.float32)
TORCH_RIGHT_POS: np.ndarray = np.array([CASTLE_ARCH_CENTER_X + 1.92, 2.02, CASTLE_WALL_Z + 0.56], dtype=np.float32)
COURTYARD_FIRE_POS: np.ndarray = np.array([CASTLE_ARCH_CENTER_X, 0.35, CASTLE_WALL_Z - 4.35], dtype=np.float32)


# ---------------------------------------------------------------------------
# Multi-Rate (1x/2x) Audio Feature Extraction & Stem Readers
# ---------------------------------------------------------------------------


@dataclass
class ColdDominionAudioData:  # pylint: disable=too-many-instance-attributes
    """Precomputed 30 FPS 1x/2x beat phases and stem-aware RMS/flux envelopes."""

    duration_sec: float
    total_frames: int
    fps: int
    bpm: float
    beat_1x: np.ndarray        # (F,) continuous 1x beat phase
    beat_2x: np.ndarray        # (F,) continuous 2x double-time phase
    bar_float: np.ndarray      # (F,) continuous 0-based bar position
    bass_rms: np.ndarray       # (F,) [0..1] 1x bass-stem RMS (stem_bass.ogg)
    bass_pulse: np.ndarray     # (F,) [0..1] punchy 1x bass impact envelope
    drums_rms: np.ndarray      # (F,) [0..1] surgical drum energy (stem_drums_surgical.ogg)
    drums_flux: np.ndarray     # (F,) [0..1] snare/kick onset spike detector
    gate_rms: np.ndarray       # (F,) [0..1] gated_resin_pad rapid-fire burst envelope
    gate_flux: np.ndarray      # (F,) [0..1] rapid gate chop transient spikes
    high_flux: np.ndarray      # (F,) [0..1] 2x high-band transient flux
    total_bars: int = 156
    loaded_stems: tuple[str, ...] = ()


def _compute_stem_envelopes(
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


def extract_cold_dominion_audio_data(  # pylint: disable=too-many-arguments,too-many-locals
    master_mono: np.ndarray,
    sr: int,
    amap: dict,
    *,
    fps: int = FPS,
    bass_mono: np.ndarray | None = None,
    pad_mono: np.ndarray | None = None,
    drums_mono: np.ndarray | None = None,
) -> ColdDominionAudioData:
    """Compute deterministic 1x/2x audio envelopes from master.ogg and optional stems."""
    v_fps = max(1, int(fps))
    duration_sec = master_mono.shape[0] / float(max(1, sr))
    total_frames = max(1, int(round(duration_sec * float(v_fps))))
    hop = max(1, int(round(sr / float(v_fps))))
    bpm = float(amap.get("bpm", 138.0))
    total_bars = int(amap.get("total_bars", len(amap.get("bars", [])) or 156))

    t_arr = np.arange(total_frames, dtype=np.float32) / float(v_fps)
    beat_1x = (t_arr * (bpm / 60.0)).astype(np.float32)
    beat_2x = (beat_1x * 2.0).astype(np.float32)
    bar_float = (beat_1x * 0.25).astype(np.float32)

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
        lo_m = freqs < 140.0
        mid_m = (freqs >= 300.0) & (freqs < 2400.0)
        hi_m = freqs >= 2200.0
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

    drums_env = _compute_stem_envelopes(drums_mono, total_frames, hop)
    if drums_env is not None:
        loaded.append("drums_surgical")
        drums_rms, drums_flux = drums_env
    else:
        drums_rms = _norm(raw_lo * 0.6 + raw_hi * 0.4, 97.0)
        drums_flux = _norm(raw_hflux, 98.0)

    pad_env = _compute_stem_envelopes(pad_mono, total_frames, hop)
    if pad_env is not None:
        loaded.append("gated_resin_pad")
        gate_rms, gate_flux = pad_env
    else:
        gate_rms = _norm(raw_mid, 97.0)
        gate_flux = _norm(np.maximum(0.0, np.diff(gate_rms, prepend=gate_rms[0])), 98.0)

    k_smooth = np.ones(6, dtype=np.float32) / 6.0
    k_pulse = np.array([0.20, 0.50, 0.30], dtype=np.float32)
    bass_rms = np.convolve(bass_raw, k_smooth, mode="same").astype(np.float32)
    bass_pulse = np.convolve(bass_raw, k_pulse, mode="same").astype(np.float32)
    high_flux = _norm(raw_hflux, 98.0)

    return ColdDominionAudioData(
        duration_sec=duration_sec,
        total_frames=total_frames,
        fps=v_fps,
        bpm=bpm,
        beat_1x=beat_1x,
        beat_2x=beat_2x,
        bar_float=bar_float,
        bass_rms=bass_rms,
        bass_pulse=bass_pulse,
        drums_rms=drums_rms,
        drums_flux=drums_flux,
        gate_rms=gate_rms,
        gate_flux=gate_flux,
        high_flux=high_flux,
        total_bars=total_bars,
        loaded_stems=tuple(loaded),
    )


# ---------------------------------------------------------------------------
# Photosensitivity-Safe Camera Cut Scheduler (Strict >= 2.4s Cooldown)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CameraCutEvent:
    """Scheduled brief snap to an alternate close-up skull camera angle."""

    start_frame: int
    end_frame: int
    start_sec: float
    end_sec: float
    angle_name: str
    trigger_strength: float


def plan_camera_cuts(
    audio: ColdDominionAudioData,
    *,
    min_cooldown_sec: float = MIN_CUT_COOLDOWN_SEC,
    peak_threshold: float = 0.56,
) -> list[CameraCutEvent]:
    """Deterministically plan brief alternate-angle snaps with strict >= 2.4s cooldown.

    Cuts trigger only on prominent snare/gate peaks, hold for 0.35s-0.70s, and are
    guaranteed to remain separated by at least ``min_cooldown_sec`` (default 2.4s)
    so the edit pace stays brooding, intentional, and comfortable.
    """
    cooldown = max(MIN_CUT_COOLDOWN_SEC, float(min_cooldown_sec))
    fps = float(max(1, audio.fps))
    n = audio.total_frames
    if n < int(fps * 1.5):
        return []

    score = np.clip(
        0.55 * audio.drums_flux + 0.30 * audio.gate_flux + 0.15 * audio.bass_pulse,
        0.0,
        1.0,
    )

    cuts: list[CameraCutEvent] = []
    # Allow first cut after 2.4s of slow orbital opening
    last_cut_sec = -cooldown
    angle_idx = 0

    for f in range(int(round(1.6 * fps)), n - int(round(0.9 * fps))):
        t_sec = f / fps
        if (t_sec - last_cut_sec) < cooldown:
            continue
        val = float(score[f])
        if val < float(peak_threshold):
            continue
        # Local peak check across +/-2 frames
        lo = max(0, f - 2)
        hi = min(n, f + 3)
        if val < float(np.max(score[lo:hi])) - 1e-6:
            continue

        # Duration scales cleanly within [0.35s, 0.70s]
        strength_u = float(np.clip((val - peak_threshold) / max(0.1, 1.0 - peak_threshold), 0.0, 1.0))
        dur_sec = CUT_DURATION_MIN_SEC + (CUT_DURATION_MAX_SEC - CUT_DURATION_MIN_SEC) * (
            0.35 + 0.65 * strength_u
        )
        end_f = min(n - 1, f + max(2, int(round(dur_sec * fps))))
        cuts.append(
            CameraCutEvent(
                start_frame=f,
                end_frame=end_f,
                start_sec=t_sec,
                end_sec=end_f / fps,
                angle_name=ALT_ANGLE_NAMES[angle_idx % len(ALT_ANGLE_NAMES)],
                trigger_strength=val,
            )
        )
        last_cut_sec = t_sec
        angle_idx += 1

    return cuts


# ---------------------------------------------------------------------------
# Pre-Simulated Ash Flakes & Sub-Bass-Reactive Embers (Deterministic 30 FPS)
# ---------------------------------------------------------------------------


@dataclass
class AshEmberSimulation:
    """Deterministic per-frame floating grey ash flakes, embers, smoke & VHS glitch intensity."""

    # ash: (x, y, z, radius, shade_grey)
    # embers: (x, y, z, radius, glow_intensity)
    # smoke: (x, y, z, radius, shade_grey)
    ash_frames: list[list[tuple[float, float, float, float, float]]]
    ember_frames: list[list[tuple[float, float, float, float, float]]]
    glitch_intensity: np.ndarray  # (F,) [0..1] dark VHS tear/tracking/pixelation drive
    ember_bed_glow: np.ndarray    # (F,) [0..1] sub-bass-driven ember underglow
    smoke_frames: list[list[tuple[float, float, float, float, float]]]
    torch_flicker: np.ndarray     # (F, 3) [0.65..1.20] left torch, right torch, courtyard fire


def simulate_ash_and_embers(audio: ColdDominionAudioData) -> AshEmberSimulation:
    """Deterministically simulate drifting ash, torch/courtyard embers, smoke & VHS glitch curve."""
    rng = np.random.default_rng(13866)
    n_frames = audio.total_frames
    dt = 1.0 / float(max(1, audio.fps))

    glitch_intensity = np.zeros(n_frames, dtype=np.float32)
    ember_bed_glow = np.zeros(n_frames, dtype=np.float32)
    torch_flicker = np.zeros((n_frames, 3), dtype=np.float32)
    ash_frames: list[list[tuple[float, float, float, float, float]]] = []
    ember_frames: list[list[tuple[float, float, float, float, float]]] = []
    smoke_frames: list[list[tuple[float, float, float, float, float]]] = []

    # Active ash flakes: [x, y, z, vx, vy, vz, age, max_age, rad, phase]
    ashes: list[list[float]] = []
    # Active rising embers: [x, y, z, vx, vy, vz, age, max_age, rad, phase]
    embers: list[list[float]] = []
    # Active courtyard smoke puffs: [x, y, z, vx, vy, vz, age, max_age, rad, phase]
    smokes: list[list[float]] = []

    sx0, sy0, sz0 = float(SKULL_ANCHOR[0]), float(SKULL_ANCHOR[1]), float(SKULL_ANCHOR[2])
    cx0, cy0, cz0 = (
        float(COURTYARD_FIRE_POS[0]),
        float(COURTYARD_FIRE_POS[1]),
        float(COURTYARD_FIRE_POS[2]),
    )
    torch_origins = (
        (float(TORCH_LEFT_POS[0]), float(TORCH_LEFT_POS[1]) + 0.30, float(TORCH_LEFT_POS[2])),
        (float(TORCH_RIGHT_POS[0]), float(TORCH_RIGHT_POS[1]) + 0.30, float(TORCH_RIGHT_POS[2])),
    )

    # Pre-seed ambient ash flakes & courtyard smoke so frame 0 already has atmosphere
    for _ in range(28):
        ashes.append(
            [
                float(rng.uniform(-2.6, 2.8)),
                float(rng.uniform(-0.2, 2.2)),
                float(rng.uniform(-4.5, 2.0)),
                float(rng.uniform(-0.18, 0.24)),
                float(rng.uniform(0.08, 0.28)),
                float(rng.uniform(-0.12, 0.14)),
                float(rng.uniform(0.0, 2.5)),
                float(rng.uniform(3.2, 5.5)),
                float(rng.uniform(0.018, 0.038)),
                float(rng.uniform(0.0, 6.28)),
            ]
        )

    for _ in range(14):
        smokes.append(
            [
                cx0 + float(rng.uniform(-1.1, 1.1)),
                cy0 + float(rng.uniform(0.6, 3.6)),
                cz0 + float(rng.uniform(-0.7, 0.7)),
                float(rng.uniform(-0.12, 0.22)),
                float(rng.uniform(0.35, 0.65)),
                float(rng.uniform(-0.10, 0.10)),
                float(rng.uniform(0.0, 3.5)),
                float(rng.uniform(4.2, 6.8)),
                float(rng.uniform(0.24, 0.44)),
                float(rng.uniform(0.0, 6.28)),
            ]
        )

    ash_acc = 0.0
    emb_acc = 0.0
    torch_emb_acc = 0.0
    smoke_acc = 0.0
    cur_bed = 0.20

    for f in range(n_frames):
        t = f * dt
        b1 = float(audio.beat_1x[f])
        b2 = float(audio.beat_2x[f])
        bass_r = float(audio.bass_rms[f])
        bass_p = float(audio.bass_pulse[f])
        gate_r = float(audio.gate_rms[f])
        gate_f = float(audio.gate_flux[f])
        hi_f = float(audio.high_flux[f])

        # 1x sub-bass drives deep faint red/orange ember bed glow (never bright white)
        beat_pulse = max(0.0, math.cos(2.0 * math.pi * b1)) ** 2
        target_bed = 0.18 + 0.56 * bass_r + 0.18 * bass_p + 0.08 * beat_pulse
        alpha = 0.26 if target_bed > cur_bed else 0.12
        cur_bed = cur_bed + (target_bed - cur_bed) * alpha
        ember_bed_glow[f] = float(np.clip(cur_bed, 0.12, 0.92))

        # Organic multi-rate flicker for left wall torch, right wall torch & courtyard fire
        flick_base = 0.84 + 0.14 * bass_r + 0.10 * hi_f
        fl_l = flick_base + 0.11 * math.sin(t * 7.3 + 0.4) + 0.06 * math.sin(t * 15.7)
        fl_r = flick_base + 0.11 * math.sin(t * 6.8 + 2.1) + 0.06 * math.cos(t * 14.3)
        fl_c = (
            0.82
            + 0.18 * cur_bed
            + 0.10 * math.sin(t * 4.9 + 1.3)
            + 0.05 * math.sin(2.0 * math.pi * b2)
        )
        torch_flicker[f, 0] = float(np.clip(fl_l, 0.65, 1.22))
        torch_flicker[f, 1] = float(np.clip(fl_r, 0.65, 1.22))
        torch_flicker[f, 2] = float(np.clip(fl_c, 0.65, 1.22))

        # Rapid-fire gated_resin_pad bursts + heavy bass impacts drive dark VHS glitch intensity
        gate_drive = max(0.0, gate_r * 0.72 + gate_f * 0.95 - 0.34)
        bass_drive = max(0.0, bass_p * 0.85 - 0.52)
        raw_g = gate_drive * 1.15 + bass_drive * 0.75 + 0.12 * hi_f * math.sin(2.0 * math.pi * b2) ** 2
        glitch_intensity[f] = float(np.clip(raw_g, 0.0, 1.0))

        # Spawn grey ash flakes (2x transient modulated)
        ash_acc += (5.5 + 8.5 * hi_f + 4.5 * gate_r) * dt
        while ash_acc >= 1.0:
            ash_acc -= 1.0
            ashes.append(
                [
                    sx0 + float(rng.uniform(-2.2, 2.8)),
                    float(rng.uniform(-0.32, 0.45)),
                    sz0 + float(rng.uniform(-4.8, 1.5)),
                    float(rng.uniform(-0.20, 0.26)),
                    float(rng.uniform(0.10, 0.34)),
                    float(rng.uniform(-0.14, 0.14)),
                    0.0,
                    float(rng.uniform(3.2, 5.4)),
                    float(rng.uniform(0.016, 0.036)),
                    float(rng.uniform(0.0, 6.28)),
                ]
            )

        # Spawn faint rising red/orange embers around foreground skull mound on sub-bass hits
        emb_acc += (1.6 + 6.0 * bass_p + 2.5 * hi_f) * dt
        while emb_acc >= 1.0:
            emb_acc -= 1.0
            ang = float(rng.uniform(0.0, 2.0 * math.pi))
            dist = float(rng.uniform(0.35, 1.35))
            embers.append(
                [
                    sx0 + math.cos(ang) * dist,
                    sy0 + float(rng.uniform(-0.32, -0.05)),
                    sz0 + math.sin(ang) * dist,
                    float(rng.uniform(-0.16, 0.20)),
                    float(rng.uniform(0.35, 0.82) * (0.7 + 0.5 * cur_bed)),
                    float(rng.uniform(-0.14, 0.14)),
                    0.0,
                    float(rng.uniform(1.4, 2.6)),
                    float(rng.uniform(0.016, 0.028)),
                    float(rng.uniform(0.0, 6.28)),
                ]
            )

        # Spawn rising embers from twin wall torches & distant burning courtyard
        torch_emb_acc += (5.5 + 6.5 * hi_f + 4.0 * bass_p) * dt
        while torch_emb_acc >= 1.0:
            torch_emb_acc -= 1.0
            pick = int(rng.integers(0, 3))
            if pick < 2:
                ox, oy, oz = torch_origins[pick]
                embers.append(
                    [
                        ox + float(rng.uniform(-0.09, 0.09)),
                        oy + float(rng.uniform(-0.04, 0.14)),
                        oz + float(rng.uniform(-0.08, 0.08)),
                        float(rng.uniform(-0.18, 0.26)),
                        float(rng.uniform(0.65, 1.25)),
                        float(rng.uniform(-0.12, 0.16)),
                        0.0,
                        float(rng.uniform(1.2, 2.4)),
                        float(rng.uniform(0.024, 0.044)),
                        float(rng.uniform(0.0, 6.28)),
                    ]
                )
            else:
                embers.append(
                    [
                        cx0 + float(rng.uniform(-1.35, 1.35)),
                        cy0 + float(rng.uniform(0.20, 0.95)),
                        cz0 + float(rng.uniform(-0.85, 0.85)),
                        float(rng.uniform(-0.22, 0.30)),
                        float(rng.uniform(0.75, 1.45)),
                        float(rng.uniform(-0.16, 0.16)),
                        0.0,
                        float(rng.uniform(1.8, 3.2)),
                        float(rng.uniform(0.036, 0.068)),
                        float(rng.uniform(0.0, 6.28)),
                    ]
                )

        # Spawn slow-drifting dark courtyard smoke plumes behind the archway
        smoke_acc += (2.4 + 2.0 * bass_r) * dt
        while smoke_acc >= 1.0:
            smoke_acc -= 1.0
            smokes.append(
                [
                    cx0 + float(rng.uniform(-1.05, 1.05)),
                    cy0 + float(rng.uniform(0.45, 0.90)),
                    cz0 + float(rng.uniform(-0.65, 0.55)),
                    float(rng.uniform(-0.10, 0.24)),
                    float(rng.uniform(0.38, 0.68)),
                    float(rng.uniform(-0.08, 0.10)),
                    0.0,
                    float(rng.uniform(4.2, 6.4)),
                    float(rng.uniform(0.22, 0.42)),
                    float(rng.uniform(0.0, 6.28)),
                ]
            )

        next_ash: list[list[float]] = []
        a_snap: list[tuple[float, float, float, float, float]] = []
        for p in ashes:
            p[6] += dt
            if p[6] >= p[7]:
                continue
            life = p[6] / p[7]
            p[0] += (p[3] + 0.14 * math.sin(p[6] * 1.9 + p[9])) * dt
            p[1] += p[4] * dt
            p[2] += (p[5] + 0.10 * math.cos(p[6] * 1.5 + p[9])) * dt
            fade = math.sin(math.pi * life)
            next_ash.append(p)
            a_snap.append((p[0], p[1], p[2], p[8], float(np.clip(fade, 0.15, 0.95))))
        ashes = next_ash[-42:]
        ash_frames.append(a_snap[-42:])

        next_emb: list[list[float]] = []
        e_snap: list[tuple[float, float, float, float, float]] = []
        for e in embers:
            e[6] += dt
            if e[6] >= e[7]:
                continue
            life = e[6] / e[7]
            e[0] += (e[3] + 0.22 * math.sin(e[6] * 4.5 + e[9])) * dt
            e[1] += e[4] * (1.0 - 0.30 * life) * dt
            e[2] += e[5] * dt
            glow = max(0.0, (1.0 - life * life) * (0.55 + 0.45 * cur_bed))
            next_emb.append(e)
            e_snap.append((e[0], e[1], e[2], e[8] * (1.0 - 0.32 * life), glow))
        embers = next_emb[-44:]
        ember_frames.append(e_snap[-44:])

        next_smoke: list[list[float]] = []
        s_snap: list[tuple[float, float, float, float, float]] = []
        for s in smokes:
            s[6] += dt
            if s[6] >= s[7]:
                continue
            life = s[6] / s[7]
            s[0] += (s[3] + 0.18 * math.sin(s[6] * 1.2 + s[9])) * dt
            s[1] += s[4] * dt
            s[2] += s[5] * dt
            rad = s[8] * (0.78 + 0.75 * life)
            shade = float(np.clip(math.sin(math.pi * life), 0.12, 0.90))
            next_smoke.append(s)
            s_snap.append((s[0], s[1], s[2], rad, shade))
        smokes = next_smoke[-18:]
        smoke_frames.append(s_snap[-18:])

    return AshEmberSimulation(
        ash_frames=ash_frames,
        ember_frames=ember_frames,
        glitch_intensity=glitch_intensity,
        ember_bed_glow=ember_bed_glow,
        smoke_frames=smoke_frames,
        torch_flicker=torch_flicker,
    )


# ---------------------------------------------------------------------------
# Low-Poly 3D Geometry Builder: Faceted Buried Human Skull + Dirt/Ash Mound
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


class StaticMesh:
    """Packed NumPy 3D mesh for fast flat-shaded software rendering."""

    def __init__(self) -> None:
        self.verts: list[tuple[float, float, float]] = []
        self.faces: list[tuple[int, int, int]] = []
        self.colors: list[tuple[int, int, int]] = []
        self.emissive: list[bool] = []
        self.rim: list[float] = []
        self.ember_react: list[float] = []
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
        rim: float = 0.0,
        ember_react: float = 0.0,
        bias: float = 0.0,
    ) -> None:
        """Append a flat-shaded triangle face."""
        self.faces.append((a, b, c))
        self.colors.append(color)
        self.emissive.append(emissive)
        self.rim.append(float(rim))
        self.ember_react.append(float(ember_react))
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
        rim: float = 0.0,
        ember_react: float = 0.0,
        bias: float = 0.0,
    ) -> None:
        """Append a quad split into two triangles."""
        self.add_tri(a, b, c, color, emissive=emissive, rim=rim, ember_react=ember_react, bias=bias)
        self.add_tri(a, c, d, color, emissive=emissive, rim=rim, ember_react=ember_react, bias=bias)

    def add_box(  # pylint: disable=too-many-arguments,too-many-locals
        self,
        center: tuple[float, float, float],
        size: tuple[float, float, float],
        color: tuple[int, int, int],
        *,
        rot: np.ndarray | None = None,
        emissive: bool = False,
        rim: float = 0.7,
        ember_react: float = 0.0,
        bias: float = 0.0,
    ) -> None:
        """Append an oriented 3D box centered at ``center``."""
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
                base + q0,
                base + q1,
                base + q2,
                base + q3,
                color,
                emissive=emissive,
                rim=rim,
                ember_react=ember_react,
                bias=bias,
            )

    def add_octahedron(  # pylint: disable=too-many-arguments,too-many-locals
        self,
        center: tuple[float, float, float],
        radius: float,
        color: tuple[int, int, int],
        *,
        emissive: bool = False,
        rim: float = 0.2,
        ember_react: float = 0.0,
        bias: float = 0.0,
    ) -> None:
        """Append an 8-face low-poly octahedron."""
        cx, cy, cz = center
        r = float(radius)
        top = self.add_v(cx, cy + r, cz)
        bot = self.add_v(cx, cy - r, cz)
        ring = [
            self.add_v(cx + r, cy, cz),
            self.add_v(cx, cy, cz + r),
            self.add_v(cx - r, cy, cz),
            self.add_v(cx, cy, cz - r),
        ]
        for i in range(4):
            j = (i + 1) % 4
            self.add_tri(
                ring[i], ring[j], top, color, emissive=emissive, rim=rim,
                ember_react=ember_react, bias=bias,
            )
            self.add_tri(
                ring[j], ring[i], bot, color, emissive=emissive, rim=rim,
                ember_react=ember_react, bias=bias,
            )

    def add_cone(  # pylint: disable=too-many-arguments
        self,
        base_center: tuple[float, float, float],
        tip_pos: tuple[float, float, float],
        radius: float,
        sides: int,
        color: tuple[int, int, int],
        *,
        emissive: bool = False,
        rim: float = 0.0,
        ember_react: float = 0.0,
        bias: float = 0.0,
    ) -> None:
        """Append a faceted low-poly cone (ideal for flickering torch & courtyard flames)."""
        bx, by, bz = base_center
        ring = []
        for i in range(max(3, int(sides))):
            ang = 2.0 * math.pi * i / float(max(3, int(sides)))
            ring.append(self.add_v(bx + math.cos(ang) * radius, by, bz + math.sin(ang) * radius))
        tip = self.add_v(tip_pos[0], tip_pos[1], tip_pos[2])
        n_ring = len(ring)
        for i, v_i in enumerate(ring):
            v_j = ring[(i + 1) % n_ring]
            self.add_tri(
                v_i, v_j, tip, color, emissive=emissive, rim=rim,
                ember_react=ember_react, bias=bias,
            )

    def transform(self, rot: np.ndarray, offset: tuple[float, float, float]) -> None:
        """Transform all currently stored vertices in-place by rotation + translation."""
        if not self.verts:
            return
        v_arr = np.array(self.verts, dtype=np.float32)
        v_arr = v_arr @ rot.T + np.array(offset, dtype=np.float32)
        self.verts = [(float(r[0]), float(r[1]), float(r[2])) for r in v_arr]

    def extend_from(self, other: "StaticMesh") -> None:
        """Merge another StaticMesh into this mesh."""
        base = len(self.verts)
        self.verts.extend(other.verts)
        self.faces.extend((a + base, b + base, c + base) for a, b, c in other.faces)
        self.colors.extend(other.colors)
        self.emissive.extend(other.emissive)
        self.rim.extend(other.rim)
        self.ember_react.extend(other.ember_react)
        self.bias.extend(other.bias)

    def compile(self) -> dict[str, np.ndarray]:
        """Pack lists into contiguous NumPy arrays for vectorized projection."""
        return {
            "verts": np.array(self.verts, dtype=np.float32),
            "faces": np.array(self.faces, dtype=np.int32),
            "colors": np.array(self.colors, dtype=np.float32),
            "emissive": np.array(self.emissive, dtype=bool),
            "rim": np.array(self.rim, dtype=np.float32),
            "ember_react": np.array(self.ember_react, dtype=np.float32),
            "bias": np.array(self.bias, dtype=np.float32),
        }


def _lerp_rgb(
    c0: tuple[int, int, int],
    c1: tuple[int, int, int],
    t: float,
) -> tuple[int, int, int]:
    """Linearly interpolate two RGB tuples with clamped weight t in [0, 1]."""
    w = float(np.clip(t, 0.0, 1.0))
    return (
        int(round(c0[0] * (1.0 - w) + c1[0] * w)),
        int(round(c0[1] * (1.0 - w) + c1[1] * w)),
        int(round(c0[2] * (1.0 - w) + c1[2] * w)),
    )


def skull_forward_direction() -> np.ndarray:
    """Return unit world-space forward direction (+Z local) of the partially buried skull."""
    rx, ry, rz = SKULL_BURIAL_EULER
    rot = (_rot_y(ry) @ _rot_x(rx) @ _rot_z(rz)).astype(np.float32)
    fwd = rot @ np.array([0.0, 0.0, 1.0], dtype=np.float32)
    return (fwd / max(1e-6, float(np.linalg.norm(fwd)))).astype(np.float32)


def _orbit_recess_depth(theta: float, u_lat: float) -> tuple[float, float]:
    """Return (carve_depth, rim_proximity) for deeply carved rounded-trapezoidal eye sockets."""
    abs_t = abs(theta)
    dt = abs_t - 0.365
    du = u_lat - 0.560
    # Slight brooding medial slant under a flat horizontal supraorbital bar
    ang = -0.14
    ca, sa = math.cos(ang), math.sin(ang)
    rx = dt * ca - du * sa
    ry = dt * sa + du * ca

    width_taper = 1.0 - 0.16 * max(-1.0, min(1.0, ry / 0.070))
    ax = 0.146 * width_taper
    ay = 0.068
    dist = ((abs(rx) / ax) ** 2.9 + (abs(ry) / ay) ** 2.9) ** (1.0 / 2.9)
    if dist < 1.0:
        wall = 1.0 - dist ** 2.6
        return 0.27 * wall, 1.0 - dist
    if dist < 1.38:
        rim_u = 1.0 - (dist - 1.0) / 0.38
        return 0.0, -rim_u
    return 0.0, 0.0


def _nasal_recess_depth(theta: float, u_lat: float) -> tuple[float, float]:
    """Return (carve_depth, rim_proximity) for the crisp triangular piriform nasal cavity."""
    abs_t = abs(theta)
    v = (u_lat - 0.618) / 0.142
    if not (0.612 <= u_lat <= 0.768 and 0.0 <= v <= 1.0):
        return 0.0, 0.0

    # Clean triangular piriform opening widening cleanly to twin lower lobes
    lobe_profile = (0.14 + 0.90 * (v ** 0.85)) * (1.0 - 0.22 * max(0.0, (v - 0.84) / 0.16) ** 2)
    half_w = 0.128 * lobe_profile
    spine_lift = 0.18 * math.exp(-((abs_t / 0.036) ** 2)) * max(0.0, (v - 0.76) / 0.24)
    if v > 1.0 - spine_lift:
        return 0.0, -0.6

    if half_w > 1e-4:
        ratio = abs_t / half_w
        if ratio < 1.0:
            depth = (
                0.24
                * (1.0 - ratio ** 2.3)
                * math.sin(math.pi * max(0.06, min(0.94, v))) ** 0.45
            )
            return depth, 1.0 - ratio
        if ratio < 1.38:
            return 0.0, -(1.0 - (ratio - 1.0) / 0.38)
    return 0.0, 0.0


def _add_zygomatic_arch(mesh: StaticMesh, side: float) -> None:
    """Sculpt a prominent, cleanly separated cheekbone & zygomatic arch sweeping to the temple."""
    bone_hi = (158, 166, 173)
    bone_mid = (122, 130, 138)
    bone_lo = (68, 74, 82)

    # Pronounced malar cheekbone corner bowing cleanly across the pinched temporal fossa
    pts = [
        (side * 0.35, 0.13, 0.36, 0.044, 0.028),
        (side * 0.47, 0.12, 0.25, 0.036, 0.022),
        (side * 0.51, 0.11, 0.09, 0.028, 0.018),
        (side * 0.49, 0.13, -0.07, 0.024, 0.016),
        (side * 0.44, 0.15, -0.22, 0.026, 0.017),
        (side * 0.36, 0.17, -0.32, 0.030, 0.019),
    ]
    rings: list[list[int]] = []
    for px, py, pz, hy, hx in pts:
        rings.append(
            [
                mesh.add_v(px, py + hy, pz),
                mesh.add_v(px + side * hx, py, pz),
                mesh.add_v(px, py - hy * 0.82, pz),
                mesh.add_v(px - side * hx * 0.85, py, pz),
            ]
        )

    for i in range(len(rings) - 1):
        r0, r1 = rings[i], rings[i + 1]
        face_cols = (bone_hi, bone_mid, bone_lo, bone_lo)
        for k in range(4):
            kn = (k + 1) % 4
            if side > 0.0:
                mesh.add_quad(r0[k], r0[kn], r1[kn], r1[k], face_cols[k], rim=1.12)
            else:
                mesh.add_quad(r0[kn], r0[k], r1[k], r1[kn], face_cols[k], rim=1.12)

    if side > 0.0:
        mesh.add_quad(rings[0][3], rings[0][2], rings[0][1], rings[0][0], bone_lo, rim=0.2)
        mesh.add_quad(rings[-1][0], rings[-1][1], rings[-1][2], rings[-1][3], bone_lo, rim=0.2)
    else:
        mesh.add_quad(rings[0][0], rings[0][1], rings[0][2], rings[0][3], bone_lo, rim=0.2)
        mesh.add_quad(rings[-1][3], rings[-1][2], rings[-1][1], rings[-1][0], bone_lo, rim=0.2)


def _add_sculpted_tooth(  # pylint: disable=too-many-arguments,too-many-locals
    mesh: StaticMesh,
    angle: float,
    arch_rx: float,
    arch_rz: float,
    arch_z0: float,
    y_gum: float,
    width: float,
    height: float,
    depth: float,
    *,
    tilt_x: float = 0.0,
    tilt_z: float = 0.0,
    is_canine: bool = False,
    shade_shift: int = 0,
) -> None:
    """Sculpt a tidy, slightly weathered low-poly tapered upper tooth prism on the U-arch maxilla."""
    root_col = (84, 90, 96)
    crown_col = (
        max(115, min(188, 160 + shade_shift)),
        max(120, min(192, 166 + shade_shift)),
        max(124, min(196, 171 + shade_shift)),
    )
    side_col = (
        max(78, min(168, 122 + shade_shift)),
        max(82, min(172, 128 + shade_shift)),
        max(86, min(176, 134 + shade_shift)),
    )

    hw_top = width * 0.44
    hw_mid = width * 0.48
    hw_bot = width * (0.20 if is_canine else 0.41)
    hd_top = depth * 0.46
    hd_mid = depth * 0.50
    hd_bot = depth * (0.18 if is_canine else 0.25)

    y0 = 0.044
    y1 = -height * 0.36
    y2 = -height

    local_rings = (
        (
            (-hw_top, y0, hd_top * 0.8),
            (hw_top, y0, hd_top * 0.8),
            (hw_top * 0.82, y0, -hd_top),
            (-hw_top * 0.82, y0, -hd_top),
        ),
        (
            (-hw_mid, y1, hd_mid),
            (hw_mid, y1, hd_mid),
            (hw_mid * 0.76, y1, -hd_mid * 0.85),
            (-hw_mid * 0.76, y1, -hd_mid * 0.85),
        ),
        (
            (-hw_bot, y2, hd_bot),
            (hw_bot, y2, hd_bot),
            (hw_bot * 0.72, y2 + 0.008, -hd_bot),
            (-hw_bot * 0.72, y2 + 0.008, -hd_bot),
        ),
    )

    rot = (_rot_y(angle) @ _rot_x(tilt_x) @ _rot_z(tilt_z)).astype(np.float32)
    cx = math.sin(angle) * arch_rx
    cz = arch_z0 + math.cos(angle) * arch_rz
    center = np.array([cx, y_gum, cz], dtype=np.float32)

    ring_ids: list[list[int]] = []
    for ring in local_rings:
        pts = np.array(ring, dtype=np.float32) @ rot.T + center
        ring_ids.append([mesh.add_v(float(p[0]), float(p[1]), float(p[2])) for p in pts])

    for k in range(4):
        kn = (k + 1) % 4
        col_top = _lerp_rgb(root_col, crown_col, 0.72 if k == 0 else 0.35)
        mesh.add_quad(
            ring_ids[0][k], ring_ids[0][kn], ring_ids[1][kn], ring_ids[1][k], col_top, rim=0.92
        )
        col_bot = crown_col if k == 0 else side_col
        mesh.add_quad(
            ring_ids[1][k], ring_ids[1][kn], ring_ids[2][kn], ring_ids[2][k], col_bot, rim=1.08
        )

    mesh.add_quad(
        ring_ids[2][0], ring_ids[2][1], ring_ids[2][2], ring_ids[2][3], side_col, rim=0.82
    )
    mesh.add_quad(
        ring_ids[0][3], ring_ids[0][2], ring_ids[0][1], ring_ids[0][0], root_col, rim=0.20
    )


def build_faceted_skull_mesh() -> StaticMesh:  # pylint: disable=too-many-locals
    """Sculpt a unified, watertight, anatomically refined low-poly human skull.

    Local space: skull faces +Z, +Y up, +X screen-right when viewed from +Z.
    Features a flattened horizontal supraorbital brow bar (no central triangular beak),
    naturally rounded human occiput, deep carved rounded-trapezoidal eye sockets with
    crisp beveled rims, clean piriform nasal cavity, sculpted cheekbones & zygomatic arches
    over deeply pinched temples, and a tidy U-curved maxilla with 10 weathered upper teeth.
    """
    mesh = StaticMesh()

    bone_hi = (158, 166, 173)    # #9ea6ad exposed aged bone facets
    bone_mid = (130, 138, 145)   # mid cranial & facial planes
    bone_lo = (108, 115, 122)    # #6c737a weathered slopes & crevices
    bone_rim = (84, 92, 100)     # crisp beveled orbital & nasal rims
    bone_dark = (43, 48, 54)     # #2b3036 deep recesses & dirt-contact underside
    orbit_void = (9, 11, 14)     # #090b0e deep hollow eye socket interior
    nasal_void = (8, 9, 12)      # #08090c deep piriform nasal cavity interior

    front_half = np.linspace(0.0, 1.18, 14, dtype=np.float64)
    rear_half = np.linspace(1.18, math.pi, 9, dtype=np.float64)[1:]
    pos_thetas = np.concatenate((front_half, rear_half))
    neg_thetas = -pos_thetas[1:-1][::-1]
    thetas = np.concatenate((neg_thetas, pos_thetas))  # 42 symmetric columns in (-pi, pi]
    n_lon = int(thetas.shape[0])

    u_rings = (
        0.07, 0.14, 0.22, 0.30, 0.37,
        0.42, 0.46, 0.495, 0.53, 0.565,
        0.60, 0.635, 0.67, 0.705, 0.74,
        0.78, 0.82, 0.86, 0.90, 0.94, 0.98,
    )
    n_lat = len(u_rings)

    ring_ids: list[list[int]] = []
    v_meta: list[tuple[float, float, float, float, float, float]] = []

    def _add_sculpted_v(  # pylint: disable=too-many-arguments,too-many-positional-arguments
        x: float,
        y: float,
        z: float,
        orb_d: float,
        nas_d: float,
        rim_p: float,
        ao_w: float,
        ridge_b: float,
    ) -> int:
        v_meta.append((orb_d, nas_d, rim_p, ao_w, y, ridge_b))
        return mesh.add_v(x, y, z)

    for u in u_rings:
        row: list[int] = []
        phi = math.pi * (0.50 - 0.93 * u)
        cp = max(0.04, math.cos(phi))
        sp = math.sin(phi)

        # Natural human cranial proportions (z ~ 1.24x width): rx=0.58, rz=0.72, ry=0.58
        rx_base = 0.58
        rz_base = 0.72
        ry_base = 0.58

        for theta in thetas:
            st = math.sin(float(theta))
            ct = math.cos(float(theta))
            abs_t = abs(float(theta))
            front_w = max(0.0, ct) ** 1.35
            rear_w = max(0.0, -ct) ** 1.3

            x = rx_base * cp * st
            y = 0.40 + ry_base * sp
            z = -0.09 + rz_base * cp * ct

            ao_val = 0.0
            ridge_boost = 0.0

            # 1) Rounded human cranium & natural full occiput (no pointy rear cone!)
            if u < 0.36:
                dome_taper = 1.0 - 0.04 * ((1.0 - u / 0.36) ** 2) * (1.0 - abs(st))
                x *= dome_taper
            if ct < -0.25 and 0.18 <= u <= 0.74:
                # Full smooth occipital curve rounding out the back of the head naturally
                occ_round = math.sin(math.pi * (u - 0.18) / 0.56) ** 0.85
                occ_rear = ((-ct - 0.25) / 0.75) ** 0.9
                z -= 0.085 * occ_round * occ_rear
                y += 0.035 * occ_round * occ_rear

            # 2) Deep inward temporal fossa pinch behind outer brow (separates zygomatic arch!)
            if 0.62 <= abs_t <= 1.54 and 0.34 <= u <= 0.76:
                t_u = math.sin(math.pi * (u - 0.34) / 0.42)
                t_a = math.sin(math.pi * (abs_t - 0.62) / 0.92)
                pinch = 0.22 * t_u * t_a
                x *= 1.0 - pinch
                ao_val += 0.50 * t_u * t_a

            # 3) Flattened horizontal supraorbital brow bar across both orbits (NO central beak!)
            if abs_t < 0.88 and 0.34 <= u <= 0.56:
                # Flatten the central forehead curvature so brow runs straight horizontally
                flat_center = math.exp(-((abs_t / 0.34) ** 2)) * math.sin(
                    math.pi * (u - 0.34) / 0.22
                )
                z -= 0.068 * flat_center

            brow_center_u = 0.468
            if abs_t < 0.84 and abs(u - brow_center_u) < 0.085:
                brow_u = math.exp(-((u - brow_center_u) / 0.036) ** 2)
                # Peaks directly over left & right orbits (|theta| ~ 0.36), slightly recessed at glabella
                orbit_arch = 0.58 + 0.52 * math.exp(-(((abs_t - 0.37) / 0.24) ** 2))
                brow_a = math.cos(0.5 * math.pi * min(1.0, abs_t / 0.84)) ** 0.65
                z += 0.082 * orbit_arch * brow_u * brow_a
                ridge_boost = max(ridge_boost, 0.88 * brow_u * brow_a)

            # 4) Gently flatten upper facial plane below brow so sockets & nose sit in crisp relief
            if ct > 0.45 and 0.49 <= u <= 0.78:
                flat_w = ((ct - 0.45) / 0.55) * math.sin(math.pi * (u - 0.49) / 0.29)
                z -= 0.052 * flat_w

            # 5) Prominent flared cheekbones & crisp lateral orbital pillar (strong 3/4 relief)
            if 0.44 <= abs_t <= 1.00 and 0.58 <= u <= 0.75:
                ck_u = math.exp(-((u - 0.665) / 0.054) ** 2)
                ck_a = math.exp(-((abs_t - 0.66) / 0.16) ** 2)
                x += math.copysign(0.118 * ck_u * ck_a, st)
                z += 0.082 * ck_u * ck_a
                ridge_boost = max(ridge_boost, 0.92 * ck_u * ck_a)
            if 0.50 <= abs_t <= 0.68 and 0.47 <= u <= 0.66:
                pil_u = math.sin(math.pi * (u - 0.47) / 0.19)
                pil_a = math.exp(-((abs_t - 0.56) / 0.07) ** 2)
                z += 0.052 * pil_u * pil_a
                x += math.copysign(0.032 * pil_u * pil_a, st)
                ridge_boost = max(ridge_boost, 0.82 * pil_u * pil_a)

            # 6) Lower skull taper: rounded occipital base at rear, clean U-curved maxilla in front
            if u > 0.67:
                low_w = min(1.0, (u - 0.67) / 0.23)
                smooth_low = low_w * low_w * (3.0 - 2.0 * low_w)

                base_pinch = 1.0 - 0.54 * smooth_low * (0.42 + 0.58 * rear_w)
                x *= base_pinch
                y += 0.21 * smooth_low * rear_w
                z += 0.18 * smooth_low * rear_w

                if abs_t < 1.12:
                    max_u = min(1.0, (u - 0.69) / 0.20)
                    arch_ang = min(1.0, abs_t / 1.02) * (math.pi * 0.54)
                    u_x = math.copysign(0.305 * math.sin(arch_ang), st)
                    u_z = 0.30 + 0.295 * math.cos(arch_ang)
                    u_y = 0.025 - 0.195 * max_u

                    blend_front = front_w * (smooth_low ** 0.85)
                    x = x * (1.0 - blend_front) + u_x * blend_front
                    z = z * (1.0 - blend_front) + u_z * blend_front
                    y = y * (1.0 - 0.72 * blend_front) + u_y * (0.72 * blend_front)

                # Deep sub-malar hollow directly beneath cheekbones so cheek never reads as a slab
                if 0.42 <= abs_t <= 1.24:
                    sub_ck = math.sin(math.pi * (abs_t - 0.42) / 0.82) * smooth_low
                    x *= 1.0 - 0.30 * sub_ck
                    z -= 0.042 * sub_ck * front_w
                    ao_val += 0.56 * sub_ck

            # 7) Narrow protruding nasal bridge separating the two eye sockets
            if abs_t < 0.15 and 0.48 <= u <= 0.62:
                nb_u = math.sin(math.pi * (u - 0.48) / 0.14)
                nb_a = (1.0 - abs_t / 0.15) ** 1.25
                z += 0.068 * nb_u * nb_a
                ridge_boost = max(ridge_boost, 0.92 * nb_u * nb_a)

            # 8) Carve deep eye sockets with crisp beveled orbital rims
            orb_d, orb_rim = _orbit_recess_depth(float(theta), u)
            if orb_d > 0.0:
                z -= orb_d
                x += math.copysign(-0.020 * orb_d, st)
                ao_val = max(ao_val, 0.96)
            elif orb_rim < 0.0:
                z += 0.032 * (-orb_rim)
                ridge_boost = max(ridge_boost, 0.72 * (-orb_rim))

            # 9) Carve crisp triangular piriform nasal cavity
            nas_d, nas_rim = _nasal_recess_depth(float(theta), u)
            if nas_d > 0.0:
                z -= nas_d
                ao_val = max(ao_val, 0.98)
            elif nas_rim < 0.0:
                z += 0.018 * (-nas_rim)
                ridge_boost = max(ridge_boost, 0.55 * (-nas_rim))

            if u >= 0.93:
                cap_w = (u - 0.93) / 0.05
                x *= 1.0 - 0.44 * cap_w
                z = z * (1.0 - 0.36 * cap_w) + 0.09 * cap_w
                y += 0.035 * cap_w
                ao_val = max(ao_val, 0.74 + 0.24 * cap_w)

            row.append(
                _add_sculpted_v(
                    x, y, z, orb_d, nas_d, min(orb_rim, nas_rim), ao_val, ridge_boost
                )
            )
        ring_ids.append(row)

    top_v = _add_sculpted_v(0.0, 0.985, -0.10, 0.0, 0.0, 0.0, 0.0, 0.4)
    bot_v = _add_sculpted_v(0.0, -0.08, 0.13, 0.0, 0.0, 0.0, 0.95, 0.0)

    def _face_color_and_props(
        v_ids: tuple[int, ...],
        seed_idx: int,
    ) -> tuple[tuple[int, int, int], bool, float]:
        metas = [v_meta[vi] for vi in v_ids]
        n_orb = sum(1 for m in metas if m[0] > 0.015)
        n_nas = sum(1 for m in metas if m[1] > 0.012)
        max_orb = max(m[0] for m in metas)
        max_nas = max(m[1] for m in metas)
        avg_ao = sum(m[3] for m in metas) / float(len(metas))
        avg_y = sum(m[4] for m in metas) / float(len(metas))
        avg_ridge = sum(m[5] for m in metas) / float(len(metas))

        if n_orb >= 2 or max_orb > 0.11:
            return orbit_void, True, 0.03
        if n_nas >= 2 or max_nas > 0.10:
            return nasal_void, True, 0.02
        if n_orb == 1 or n_nas == 1:
            return bone_rim, False, 0.72

        dirt_dark = float(np.clip((-0.05 - avg_y) / 0.22, 0.0, 0.78))
        shade_t = float(
            np.clip(avg_ao * 0.60 + dirt_dark * 0.65 - avg_ridge * 0.36, 0.0, 1.0)
        )

        if shade_t < 0.45:
            col = _lerp_rgb(bone_hi, bone_mid, shade_t / 0.45)
        elif shade_t < 0.78:
            col = _lerp_rgb(bone_mid, bone_lo, (shade_t - 0.45) / 0.33)
        else:
            col = _lerp_rgb(bone_lo, bone_dark, (shade_t - 0.78) / 0.22)

        grain = ((seed_idx * 37) % 13) - 6
        col = (
            max(34, min(182, col[0] + grain)),
            max(38, min(188, col[1] + grain)),
            max(42, min(194, col[2] + grain)),
        )
        rim_weight = max(0.35, 1.08 - 0.50 * shade_t)
        return col, False, rim_weight

    for j in range(n_lon):
        jn = (j + 1) % n_lon
        col, is_em, rim_w = _face_color_and_props((ring_ids[0][j], ring_ids[0][jn], top_v), j)
        mesh.add_tri(ring_ids[0][j], ring_ids[0][jn], top_v, col, emissive=is_em, rim=rim_w)

    for i in range(n_lat - 1):
        for j in range(n_lon):
            jn = (j + 1) % n_lon
            v00 = ring_ids[i][j]
            v01 = ring_ids[i][jn]
            v10 = ring_ids[i + 1][j]
            v11 = ring_ids[i + 1][jn]
            c_a, em_a, r_a = _face_color_and_props((v00, v01, v11), i * 97 + j * 13)
            c_b, em_b, r_b = _face_color_and_props((v00, v11, v10), i * 97 + j * 13 + 5)
            mesh.add_tri(v00, v01, v11, c_a, emissive=em_a, rim=r_a)
            mesh.add_tri(v00, v11, v10, c_b, emissive=em_b, rim=r_b)

    last_ring = ring_ids[-1]
    for j in range(n_lon):
        jn = (j + 1) % n_lon
        mesh.add_tri(last_ring[jn], last_ring[j], bot_v, bone_dark, rim=0.12)

    # Subtle recessed bony nasal septum inside the piriform aperture
    sep_t = mesh.add_v(0.0, 0.11, 0.48)
    sep_b = mesh.add_v(0.0, -0.02, 0.49)
    sep_in_t = mesh.add_v(0.0, 0.10, 0.38)
    sep_in_b = mesh.add_v(0.0, -0.02, 0.39)
    mesh.add_quad(sep_t, sep_b, sep_in_b, sep_in_t, bone_dark, rim=0.12)

    _add_zygomatic_arch(mesh, -1.0)
    _add_zygomatic_arch(mesh, +1.0)

    # 10 tidy, slightly weathered low-poly upper tooth prisms seated cleanly into U-curved maxilla
    tooth_specs = (
        (-1.04, 0.048, 0.072, 0.044, 0.03, -0.03, False, -14),  # Left molar
        (-0.80, 0.050, 0.084, 0.046, 0.04, -0.03, False, -9),   # Left premolar
        (-0.56, 0.050, 0.108, 0.048, 0.05, -0.02, True, 4),     # Left canine
        (-0.33, 0.048, 0.094, 0.045, 0.06, -0.01, False, -4),   # Left lateral incisor
        (-0.11, 0.056, 0.102, 0.047, 0.07, 0.01, False, 8),     # Left central incisor
        (0.11, 0.056, 0.099, 0.047, 0.07, -0.02, False, 3),     # Right central incisor
        (0.33, 0.048, 0.091, 0.045, 0.06, 0.02, False, -6),     # Right lateral incisor
        (0.56, 0.050, 0.112, 0.048, 0.05, 0.03, True, 6),       # Right canine
        (0.80, 0.050, 0.080, 0.046, 0.04, 0.03, False, -11),    # Right premolar
        (1.04, 0.048, 0.070, 0.044, 0.03, 0.02, False, -15),    # Right molar
    )
    for ang, tw, th, td, tx, tz, canine, sh in tooth_specs:
        _add_sculpted_tooth(
            mesh,
            angle=ang,
            arch_rx=0.252,
            arch_rz=0.238,
            arch_z0=0.318,
            y_gum=-0.145,
            width=tw,
            height=th,
            depth=td,
            tilt_x=tx,
            tilt_z=tz,
            is_canine=canine,
            shade_shift=sh,
        )

    rx, ry, rz = SKULL_BURIAL_EULER
    burial_rot = (_rot_y(ry) @ _rot_x(rx) @ _rot_z(rz)).astype(np.float32)
    mesh.transform(
        burial_rot,
        (float(SKULL_ANCHOR[0]), float(SKULL_ANCHOR[1]), float(SKULL_ANCHOR[2])),
    )
    return mesh


def build_dirt_mound_and_embers() -> StaticMesh:  # pylint: disable=too-many-locals
    """Build foreground dirt/ash/rubble mound around the skull + dark approach ground to castle."""
    mesh = StaticMesh()
    rng = np.random.default_rng(13801)
    sx0, sz0 = float(SKULL_ANCHOR[0]), float(SKULL_ANCHOR[2])

    dirt_palette = ((28, 25, 27), (35, 31, 33), (42, 37, 38), (24, 22, 25))
    ash_palette = ((64, 66, 72), (78, 80, 86))
    road_palette = ((38, 39, 44), (46, 47, 52), (32, 33, 38))
    rubble_palette = ((58, 60, 66), (48, 50, 56), (70, 72, 78))

    # 1) Broad night-time approach road & courtyard ground plane (z = +4.2 back to -13.0)
    gx_vals = np.linspace(-9.2, 10.2, 15)
    gz_vals = np.linspace(4.2, -13.0, 15)
    g_grid: list[list[int]] = []
    for rz, gz in enumerate(gz_vals):
        row_v: list[int] = []
        for rx, gx in enumerate(gx_vals):
            dist_skull = math.hypot(gx - sx0, gz - sz0)
            undul = float(rng.uniform(-0.04, 0.04)) if dist_skull > 1.8 else 0.0
            # Slight downward depression right under mound so mound sits cleanly above ground
            gy = -0.47 + undul - (0.04 if dist_skull < 2.1 else 0.0)
            row_v.append(mesh.add_v(float(gx), gy, float(gz)))
        g_grid.append(row_v)

    for rz in range(len(gz_vals) - 1):
        for rx in range(len(gx_vals) - 1):
            mx = 0.5 * (float(gx_vals[rx]) + float(gx_vals[rx + 1]))
            mz = 0.5 * (float(gz_vals[rz]) + float(gz_vals[rz + 1]))
            on_road = abs(mx - CASTLE_ARCH_CENTER_X) < 1.65 and mz < 2.5
            col = (
                road_palette[(rx + rz) % len(road_palette)]
                if on_road
                else dirt_palette[(rx * 3 + rz) % len(dirt_palette)]
            )
            mesh.add_quad(
                g_grid[rz][rx],
                g_grid[rz][rx + 1],
                g_grid[rz + 1][rx + 1],
                g_grid[rz + 1][rx],
                col,
                rim=0.08 if on_road else 0.04,
                bias=0.62,
            )

    # 2) Radial faceted dirt/ash mound centered directly beneath SKULL_ANCHOR
    n_rings = 6
    n_seg = 22
    radii = (0.32, 0.72, 1.18, 1.78, 2.50, 3.35)
    rings: list[list[int]] = []

    for r_idx, rad in enumerate(radii):
        row: list[int] = []
        for s_idx in range(n_seg):
            ang = 2.0 * math.pi * s_idx / float(n_seg)
            jitter_r = rad * float(rng.uniform(0.92, 1.08))
            x = sx0 + math.cos(ang) * jitter_r
            z = sz0 + math.sin(ang) * jitter_r
            # Mound rises softly beneath the skull base and tapers down to approach road (-0.45)
            mound_h = 0.43 * math.exp(-(rad * rad) / 2.15) - 0.45
            bury_bias = 0.12 * max(0.0, math.cos(ang - 1.15)) * math.exp(-rad * 0.62)
            rough = float(rng.uniform(-0.05, 0.06)) * (1.0 if r_idx < 4 else 0.4)
            y = mound_h + bury_bias + rough
            row.append(mesh.add_v(x, y, z))
        rings.append(row)

    center_v = mesh.add_v(sx0, -0.01, sz0)
    for s_idx in range(n_seg):
        sn = (s_idx + 1) % n_seg
        col = dirt_palette[s_idx % len(dirt_palette)]
        mesh.add_tri(center_v, rings[0][s_idx], rings[0][sn], col, rim=0.22, bias=0.20)

    for r_idx in range(n_rings - 1):
        for s_idx in range(n_seg):
            sn = (s_idx + 1) % n_seg
            is_ash_patch = (r_idx in (1, 2)) and ((s_idx + r_idx) % 4 == 0)
            col = (
                ash_palette[(s_idx + r_idx) % len(ash_palette)]
                if is_ash_patch
                else dirt_palette[(r_idx * 3 + s_idx) % len(dirt_palette)]
            )
            mesh.add_quad(
                rings[r_idx][s_idx],
                rings[r_idx][sn],
                rings[r_idx + 1][sn],
                rings[r_idx + 1][s_idx],
                col,
                rim=0.24 if r_idx < 3 else 0.09,
                bias=0.18 + 0.04 * r_idx,
            )

    # 3) Scattered stone rubble chunks & dark ash clods around mound and castle approach
    for i in range(28):
        ang = float(rng.uniform(0.0, 2.0 * math.pi))
        dist = float(rng.uniform(0.62, 2.45))
        cx = sx0 + math.cos(ang) * dist
        cz = sz0 + math.sin(ang) * dist
        cy = -0.24 - 0.08 * min(dist, 2.2) + float(rng.uniform(-0.02, 0.06))
        rad = float(rng.uniform(0.055, 0.14))
        col = rubble_palette[i % len(rubble_palette)] if i % 3 == 0 else dirt_palette[i % len(dirt_palette)]
        mesh.add_octahedron((cx, cy, cz), rad, col, rim=0.35, bias=0.10)

    # Larger fallen ashlar stone rubble flanking the road between foreground mound & castle wall
    road_rubble = (
        (-2.25, -0.34, -2.30, (0.48, 0.26, 0.36), 0.35),
        (-1.75, -0.36, -3.55, (0.42, 0.22, 0.32), -0.42),
        (2.45, -0.33, -2.55, (0.56, 0.28, 0.40), 0.28),
        (2.15, -0.36, -3.90, (0.44, 0.24, 0.34), -0.55),
        (-2.95, -0.31, -4.40, (0.62, 0.32, 0.44), 0.18),
        (3.25, -0.32, -4.35, (0.58, 0.30, 0.42), -0.25),
        (1.05, -0.38, -0.65, (0.28, 0.16, 0.24), 0.62),
        (-1.55, -0.35, 0.92, (0.30, 0.18, 0.25), -0.38),
    )
    for idx, (rx, ry, rz, sz, yaw) in enumerate(road_rubble):
        mesh.add_box(
            (rx, ry, rz),
            sz,
            rubble_palette[idx % len(rubble_palette)],
            rot=_rot_y(yaw),
            rim=0.28,
            bias=0.14,
        )

    # 4) 18 faint red/orange smoldering ember coals nestled in the ash crevices around the skull
    for i in range(18):
        ang = float(rng.uniform(-0.4, 2.0 * math.pi - 0.4))
        dist = float(rng.uniform(0.54, 1.62))
        ex = sx0 + math.cos(ang) * dist
        ez = sz0 + math.sin(ang) * dist
        ey = -0.18 - 0.08 * min(dist, 1.5) + float(rng.uniform(-0.01, 0.04))
        rad = float(rng.uniform(0.025, 0.048))
        col = (195, 58, 18) if i % 2 == 0 else (162, 34, 14)
        mesh.add_octahedron((ex, ey, ez), rad, col, emissive=True, ember_react=1.0, bias=-0.04)

    return mesh


def _add_wall_torch_sconce(mesh: StaticMesh, tip_pos: np.ndarray, wall_face_z: float) -> None:
    """Add wrought-iron wall bracket, handle, fire-basket & glowing coal core at ``tip_pos``."""
    tx, ty, tz = float(tip_pos[0]), float(tip_pos[1]), float(tip_pos[2])
    iron_dark = (26, 28, 33)
    iron_edge = (46, 50, 58)
    ember_core = (212, 82, 22)

    # Wall backplate bolted onto stone buttress pier
    mesh.add_box((tx, ty - 0.22, wall_face_z + 0.03), (0.20, 0.46, 0.06), iron_dark, rim=0.22, bias=-0.04)
    # Angled iron strut arm reaching forward from wall plate to torch shaft
    arm_z = 0.5 * (wall_face_z + tz)
    arm_len = max(0.14, tz - wall_face_z)
    mesh.add_box(
        (tx, ty - 0.22, arm_z),
        (0.07, 0.07, arm_len),
        iron_edge,
        rot=_rot_x(-0.32),
        rim=0.28,
        bias=-0.05,
    )
    # Tapered torch shaft & brazier basket
    mesh.add_box((tx, ty - 0.24, tz), (0.08, 0.54, 0.08), iron_dark, rot=_rot_x(0.10), rim=0.25, bias=-0.05)
    mesh.add_box((tx, ty + 0.02, tz), (0.24, 0.14, 0.24), iron_edge, rim=0.35, bias=-0.06)
    mesh.add_box((tx, ty + 0.10, tz), (0.28, 0.05, 0.28), iron_dark, rim=0.30, bias=-0.06)
    # Glowing coal core nestled inside the wrought-iron basket
    mesh.add_octahedron((tx, ty + 0.13, tz), 0.105, ember_core, emissive=True, ember_react=0.45, bias=-0.07)


def _add_archway_and_voussoirs(  # pylint: disable=too-many-locals
    mesh: StaticMesh,
    arch_cx: float,
    wall_z: float,
    arch_hw: float,
    spring_y: float,
    rng: np.random.Generator,
) -> None:
    """Build recessed stone barrel-vault tunnel and 13 trapezoidal voussoir wedge stones + keystone."""
    tunnel_depth = 1.35
    z_front = wall_z
    z_back = wall_z - tunnel_depth
    n_v = 13
    r_in = arch_hw
    r_out = arch_hw + 0.44
    stone_light = (84, 86, 92)
    stone_mid = (66, 68, 75)
    stone_dark = (50, 52, 58)
    vault_col = (44, 44, 50)

    # Inner vertical archway jambs (left & right stone walls inside the gateway passage)
    for side in (-1.0, 1.0):
        jx = arch_cx + side * r_in
        a = mesh.add_v(jx, -0.48, z_front)
        b = mesh.add_v(jx, spring_y, z_front)
        c = mesh.add_v(jx, spring_y, z_back)
        d = mesh.add_v(jx, -0.48, z_back)
        mesh.add_quad(a, b, c, d, vault_col, rim=0.14, bias=0.05)
        # Decorative ashlar jamb quoins flanking the opening face
        for q_idx in range(6):
            qy0 = -0.46 + q_idx * ((spring_y + 0.46) / 6.0)
            qy1 = qy0 + ((spring_y + 0.46) / 6.0) - 0.03
            qw = 0.42 if q_idx % 2 == 0 else 0.30
            qx_c = jx + side * (qw * 0.5 + 0.02)
            col = stone_light if q_idx % 2 == 0 else stone_mid
            mesh.add_box(
                (qx_c, 0.5 * (qy0 + qy1), z_front + 0.09),
                (qw, qy1 - qy0, 0.18),
                col,
                rim=0.22,
                bias=0.01,
            )

    # Curved stone barrel-vault ceiling + 13 proud beveled voussoir wedge stones
    for i in range(n_v):
        t0 = math.pi * (i / float(n_v))
        t1 = math.pi * ((i + 1) / float(n_v))
        is_keystone = i == n_v // 2
        ro = r_out + (0.16 if is_keystone else float(rng.uniform(-0.02, 0.03)))
        zf = z_front + (0.24 if is_keystone else 0.17)

        # Barrel-vault soffit quad spanning from z_front to z_back
        ix0, iy0 = arch_cx - math.cos(t0) * r_in, spring_y + math.sin(t0) * r_in
        ix1, iy1 = arch_cx - math.cos(t1) * r_in, spring_y + math.sin(t1) * r_in
        sv0 = mesh.add_v(ix0, iy0, z_front + 0.02)
        sv1 = mesh.add_v(ix1, iy1, z_front + 0.02)
        sv2 = mesh.add_v(ix1, iy1, z_back)
        sv3 = mesh.add_v(ix0, iy0, z_back)
        mesh.add_quad(sv0, sv1, sv2, sv3, vault_col, rim=0.12, bias=0.04)

        # Voussoir trapezoidal front wedge stone + inner intrados lip
        ox0, oy0 = arch_cx - math.cos(t0) * ro, spring_y + math.sin(t0) * ro
        ox1, oy1 = arch_cx - math.cos(t1) * ro, spring_y + math.sin(t1) * ro
        v0 = mesh.add_v(ix0, iy0, zf)
        v1 = mesh.add_v(ix1, iy1, zf)
        v2 = mesh.add_v(ox1, oy1, zf)
        v3 = mesh.add_v(ox0, oy0, zf)
        v_col = stone_light if is_keystone else (stone_mid if i % 2 == 0 else stone_dark)
        mesh.add_quad(v0, v1, v2, v3, v_col, rim=0.28 if is_keystone else 0.22, bias=-0.02)

        # Recessed intrados step thickness between voussoir front and barrel-vault entrance
        b0 = mesh.add_v(ix0, iy0, z_front)
        b1 = mesh.add_v(ix1, iy1, z_front)
        mesh.add_quad(b0, b1, v1, v0, stone_dark, rim=0.16, bias=-0.01)


def build_castle_gate_environment() -> StaticMesh:  # pylint: disable=too-many-locals
    """Build ruined night-time castle wall with staggered ashlar bricks, archway, torches & rubble."""
    mesh = StaticMesh()
    rng = np.random.default_rng(13842)

    arch_cx = CASTLE_ARCH_CENTER_X
    wall_z = CASTLE_WALL_Z
    arch_hw = 1.48
    spring_y = 1.78
    wall_x_min = -7.8
    wall_x_max = 8.7
    wall_y_bot = -0.48
    wall_y_top = 4.66

    mortar_col = (24, 25, 30)
    brick_palette = (
        (60, 62, 68),
        (52, 54, 60),
        (70, 72, 78),
        (46, 48, 54),
        (66, 67, 72),
        (56, 58, 65),
    )

    # 1) Dark mortar backing sheets (left wall, right wall, and upper spandrel wall above archway)
    z_mort = wall_z - 0.05
    # Left wall mortar backing
    lx_in = arch_cx - arch_hw
    mesh.add_quad(
        mesh.add_v(wall_x_min, wall_y_bot, z_mort),
        mesh.add_v(lx_in, wall_y_bot, z_mort),
        mesh.add_v(lx_in, wall_y_top, z_mort),
        mesh.add_v(wall_x_min, wall_y_top, z_mort),
        mortar_col,
        rim=0.05,
        bias=0.18,
    )
    # Right wall mortar backing
    rx_in = arch_cx + arch_hw
    mesh.add_quad(
        mesh.add_v(rx_in, wall_y_bot, z_mort),
        mesh.add_v(wall_x_max, wall_y_bot, z_mort),
        mesh.add_v(wall_x_max, wall_y_top, z_mort),
        mesh.add_v(rx_in, wall_y_top, z_mort),
        mortar_col,
        rim=0.05,
        bias=0.18,
    )
    # Upper spandrel mortar backing tracing around the semicircular arch top (keeps arch open!)
    n_sp = 12
    for i in range(n_sp):
        t0 = math.pi * (i / float(n_sp))
        t1 = math.pi * ((i + 1) / float(n_sp))
        ax0, ay0 = arch_cx - math.cos(t0) * arch_hw, spring_y + math.sin(t0) * arch_hw
        ax1, ay1 = arch_cx - math.cos(t1) * arch_hw, spring_y + math.sin(t1) * arch_hw
        mesh.add_quad(
            mesh.add_v(ax0, ay0, z_mort),
            mesh.add_v(ax1, ay1, z_mort),
            mesh.add_v(ax1, wall_y_top, z_mort),
            mesh.add_v(ax0, wall_y_top, z_mort),
            mortar_col,
            rim=0.05,
            bias=0.18,
        )

    # 2) Procedural staggered ashlar stone-brick courses across the entire curtain wall
    n_rows = 12
    row_h = (wall_y_top - wall_y_bot) / float(n_rows)
    brick_w = 0.92
    gap_x = 0.045
    gap_y = 0.040

    for row_idx in range(n_rows):
        y0 = wall_y_bot + row_idx * row_h + gap_y * 0.5
        y1 = wall_y_bot + (row_idx + 1) * row_h - gap_y * 0.5
        y_mid = 0.5 * (y0 + y1)
        stagger = (0.5 * brick_w) if (row_idx % 2 == 1) else 0.0
        x_cur = wall_x_min - stagger

        while x_cur < wall_x_max:
            bx0 = max(wall_x_min, x_cur + gap_x * 0.5)
            bx1 = min(wall_x_max, x_cur + brick_w - gap_x * 0.5)
            x_cur += brick_w
            if bx1 - bx0 < 0.14:
                continue

            # Clip/skip bricks intersecting the open stone archway
            if y_mid < spring_y + arch_hw + 0.06:
                if y_mid <= spring_y:
                    open_hw = arch_hw + 0.04
                else:
                    dy_a = max(0.0, y_mid - spring_y)
                    open_hw = math.sqrt(max(0.0, (arch_hw + 0.12) ** 2 - dy_a * dy_a))
                open_l = arch_cx - open_hw
                open_r = arch_cx + open_hw
                if bx0 < open_r and bx1 > open_l:
                    # Keep exterior side portion if brick extends well past the opening
                    if bx0 < open_l - 0.18:
                        bx1 = open_l
                    elif bx1 > open_r + 0.18:
                        bx0 = open_r
                    else:
                        continue

            relief = float(rng.uniform(0.015, 0.085))
            bz = wall_z + relief
            base_c = brick_palette[int(rng.integers(0, len(brick_palette)))]
            # Subtle soot darkening near archway top & ground dampness at bottom courses
            damp = 0.84 if row_idx < 2 else (0.92 if row_idx > 9 else 1.0)
            b_col = (
                int(np.clip(base_c[0] * damp + int(rng.integers(-5, 6)), 24, 118)),
                int(np.clip(base_c[1] * damp + int(rng.integers(-5, 6)), 25, 120)),
                int(np.clip(base_c[2] * damp + int(rng.integers(-5, 6)), 28, 126)),
            )
            v0 = mesh.add_v(bx0, y0, bz)
            v1 = mesh.add_v(bx1, y0, bz)
            v2 = mesh.add_v(bx1, y1, bz)
            v3 = mesh.add_v(bx0, y1, bz)
            mesh.add_quad(v0, v1, v2, v3, b_col, rim=0.14, bias=0.06)

    # 3) Parapet stringcourse ledge & battlements / crenellations along the top of the castle wall
    mesh.add_box(
        (0.5 * (wall_x_min + wall_x_max), wall_y_top + 0.04, wall_z + 0.10),
        (wall_x_max - wall_x_min, 0.16, 0.42),
        (72, 74, 80),
        rim=0.22,
        bias=0.02,
    )
    merlon_x = wall_x_min + 0.45
    m_idx = 0
    while merlon_x < wall_x_max - 0.35:
        # Leave space where flanking gatehouse turret piers rise higher
        if abs(merlon_x - (arch_cx - 2.02)) > 0.65 and abs(merlon_x - (arch_cx + 2.02)) > 0.65:
            # Slight ruined weathering (one chipped merlon on far flank)
            m_h = 0.34 if m_idx == 2 else float(rng.uniform(0.54, 0.64))
            m_col = brick_palette[m_idx % len(brick_palette)]
            mesh.add_box(
                (merlon_x, wall_y_top + 0.12 + 0.5 * m_h, wall_z + 0.04),
                (0.76, m_h, 0.48),
                m_col,
                rim=0.22,
                bias=0.03,
            )
        merlon_x += 1.38
        m_idx += 1

    # 4) Twin gatehouse flanking stone buttress piers (holding the wall torches)
    pier_z_front = wall_z + 0.42
    for side in (-1.0, 1.0):
        px = arch_cx + side * 1.98
        # Solid masonry pier core rising slightly above curtain wall into a ruined turret cap
        mesh.add_box(
            (px, 2.38, wall_z + 0.06),
            (0.92, 5.72, 0.72),
            (54, 56, 62),
            rim=0.18,
            bias=0.05,
        )
        # Stacked proud stone courses on the front face of each pier so torchlight catches blocks
        for p_row in range(11):
            py = -0.22 + p_row * 0.48
            pc = brick_palette[(p_row + (0 if side < 0 else 2)) % len(brick_palette)]
            mesh.add_box(
                (px, py, pier_z_front),
                (0.86, 0.42, 0.08),
                pc,
                rim=0.20,
                bias=0.01,
            )
        # Turret cap coping & twin crenellation teeth on top of each pier
        mesh.add_box((px, 5.28, wall_z + 0.12), (1.06, 0.18, 0.86), (72, 74, 80), rim=0.24, bias=0.0)
        for tooth in (-0.30, 0.30):
            mesh.add_box(
                (px + tooth, 5.56, wall_z + 0.12),
                (0.32, 0.38, 0.58),
                (62, 64, 70),
                rim=0.22,
                bias=0.0,
            )

    # 5) Recessed stone archway tunnel + 13 proud voussoirs & keystone
    _add_archway_and_voussoirs(mesh, arch_cx, wall_z, arch_hw, spring_y, rng)

    # 6) Twin wrought-iron wall torch sconces mounted on the left & right archway piers
    _add_wall_torch_sconce(mesh, TORCH_LEFT_POS, pier_z_front)
    _add_wall_torch_sconce(mesh, TORCH_RIGHT_POS, pier_z_front)

    # 7) Ruined courtyard masonry silhouettes & smoldering fire bed visible through the archway
    cy_sil = (22, 21, 26)
    cy_mid = (34, 30, 34)
    fx, fy, fz = (
        float(COURTYARD_FIRE_POS[0]),
        float(COURTYARD_FIRE_POS[1]),
        float(COURTYARD_FIRE_POS[2]),
    )

    # Dark silhouetted rubble piles & jagged broken wall fragments flanking the courtyard fire
    courtyard_ruins = (
        # Left foreground courtyard rubble heap + broken jagged wall
        (arch_cx - 1.38, 0.12, wall_z - 2.95, (1.15, 1.20, 0.85), 0.24, cy_sil),
        (arch_cx - 0.82, -0.02, wall_z - 3.65, (0.98, 0.94, 0.78), -0.36, cy_mid),
        # Right foreground courtyard collapsed pillar & rubble pile
        (arch_cx + 1.32, 0.20, wall_z - 3.15, (1.10, 1.38, 0.82), -0.28, cy_sil),
        (arch_cx + 0.78, -0.04, wall_z - 3.80, (0.94, 0.88, 0.72), 0.42, cy_mid),
        # Silhouetted foreground rubble mound directly in front of the fire base (grounds flames)
        (fx - 0.44, -0.08, fz + 0.92, (0.86, 0.82, 0.62), 0.46, cy_sil),
        (fx + 0.48, -0.06, fz + 0.86, (0.88, 0.86, 0.60), -0.42, cy_sil),
        (fx + 0.02, -0.22, fz + 1.05, (0.92, 0.56, 0.56), 0.18, cy_sil),
        # Jagged ruined inner keep wall behind the fire (silhouetted against night sky)
        (arch_cx - 1.05, 1.35, wall_z - 6.25, (1.85, 3.65, 0.65), 0.10, cy_sil),
        (arch_cx + 1.15, 1.05, wall_z - 6.40, (1.65, 3.05, 0.65), -0.08, cy_sil),
        (arch_cx + 0.05, 0.65, wall_z - 6.55, (1.45, 2.20, 0.60), 0.04, cy_sil),
    )
    for rx, ry, rz, sz, yaw, col in courtyard_ruins:
        mesh.add_box((rx, ry, rz), sz, col, rot=_rot_y(yaw), rim=0.20, bias=0.08)

    # Charred fallen timber beams & glowing ember rubble bed at COURTYARD_FIRE_POS
    mesh.add_box(
        (fx - 0.18, fy - 0.42, fz + 0.10),
        (1.45, 0.16, 0.18),
        (30, 22, 20),
        rot=_rot_y(0.38) @ _rot_z(0.18),
        rim=0.15,
        bias=0.02,
    )
    mesh.add_box(
        (fx + 0.24, fy - 0.38, fz - 0.08),
        (1.30, 0.15, 0.17),
        (28, 20, 18),
        rot=_rot_y(-0.46) @ _rot_z(-0.22),
        rim=0.15,
        bias=0.02,
    )
    for i in range(14):
        ex = fx + float(rng.uniform(-1.05, 1.05))
        ez = fz + float(rng.uniform(-0.55, 0.65))
        ey = fy - 0.56 + float(rng.uniform(0.0, 0.24))
        rad = float(rng.uniform(0.10, 0.22))
        col = (212, 74, 18) if i % 2 == 0 else (188, 44, 14)
        mesh.add_octahedron((ex, ey, ez), rad, col, emissive=True, ember_react=0.72, bias=-0.02)

    return mesh


# ---------------------------------------------------------------------------
# Dark VHS / Digital Signal Degradation Post-FX (Zero Bright/White Flashes)
# ---------------------------------------------------------------------------


def apply_vhs_glitch_postfx(  # pylint: disable=too-many-locals
    frame_rgb: np.ndarray,
    glitch_level: float,
    frame_idx: int,
    *,
    bass_pulse: float = 0.0,
) -> np.ndarray:
    """Apply dark VHS/digital degradation: scanline tearing, RGB offset, tracking bars & pixel drop.

    Strictly photosensitivity-safe: never inserts bright/white full-screen flashes.
    ``frame_rgb`` has shape ``(W, H, 3)`` (Pygame surfarray layout) or ``(H, W, 3)``.
    """
    g = float(np.clip(glitch_level, 0.0, 1.0))
    arr = frame_rgb.astype(np.int16, copy=True)
    # Pygame surfarray.pixels3d / array3d uses shape (W, H, 3); work in (H, W, 3)
    transposed = arr.shape[0] > arr.shape[1]
    img = np.transpose(arr, (1, 0, 2)) if transposed else arr
    h, w, _ = img.shape

    rng = np.random.default_rng(138000 + int(frame_idx) * 97)

    # 1) Brief pixelation / resolution drop on intense gated_resin_pad rapid-fire bursts
    if g > 0.62:
        block = 4 if g > 0.82 else 3
        sh = max(1, h // block)
        sw = max(1, w // block)
        small = img[: sh * block : block, : sw * block : block, :]
        pix = np.repeat(np.repeat(small, block, axis=0), block, axis=1)
        img[: pix.shape[0], : pix.shape[1], :] = pix

    # 2) Horizontal scanline screen tearing (row-slice horizontal displacement)
    if g > 0.16 or bass_pulse > 0.58:
        tear_strength = max(g, bass_pulse * 0.65)
        n_slices = int(2 + round(tear_strength * 7.0))
        max_shift = max(2, int(round(tear_strength * w * 0.045)))
        for _ in range(n_slices):
            y0 = int(rng.integers(0, max(1, h - 8)))
            sh = int(rng.integers(2, max(4, int(5 + tear_strength * 14))))
            y1 = min(h, y0 + sh)
            shift = int(rng.integers(-max_shift, max_shift + 1))
            if shift != 0:
                img[y0:y1] = np.roll(img[y0:y1], shift, axis=1)

    # 3) Subtle RGB channel offset (cool cyan/red chromatic separation, low-key)
    rgb_shift = int(round(1.0 + g * 3.5 + bass_pulse * 1.5)) if (g > 0.12 or bass_pulse > 0.45) else 1
    if rgb_shift > 0:
        shifted = img.copy()
        shifted[:, :, 0] = np.roll(img[:, :, 0], rgb_shift, axis=1)
        shifted[:, :, 2] = np.roll(img[:, :, 2], -rgb_shift, axis=1)
        blend = 0.45 if g > 0.25 else 0.24
        img = (img * (1.0 - blend) + shifted * blend).astype(np.int16)

    # 4) Dark horizontal tracking-noise bars (strictly dark slate/charcoal — zero bright flashes)
    if g > 0.22:
        n_bars = 1 if g < 0.55 else 2
        for _ in range(n_bars):
            by0 = int(rng.integers(0, max(1, h - 10)))
            bh = int(rng.integers(3, max(5, int(4 + g * 10))))
            by1 = min(h, by0 + bh)
            noise = rng.integers(-18, 22, size=(by1 - by0, w, 1), dtype=np.int16)
            # Darken tracking band slightly and add subtle gritty tape static
            img[by0:by1] = (img[by0:by1] * 7) // 10 + noise + np.array([6, 10, 14], dtype=np.int16)

    # 5) Subtle dark CRT scanlines every 2nd row for brooding VHS texture
    img[1::2] = (img[1::2] * 91) // 100

    # Photosensitivity ceiling clamp: keep overall palette dark/moody (never bright white flash)
    out = np.clip(img, 0, 224).astype(np.uint8)
    if transposed:
        return np.transpose(out, (1, 0, 2))
    return out


# ---------------------------------------------------------------------------
# 3D Buried Skull Renderer
# ---------------------------------------------------------------------------


class ColdDominionRenderer:  # pylint: disable=too-many-instance-attributes
    """Low-key 3D buried skull & night castle gate renderer with safe angle snaps & VHS FX."""

    def __init__(
        self,
        pygame_mod,
        audio: ColdDominionAudioData,
        sim: AshEmberSimulation,
        cuts: list[CameraCutEvent] | None = None,
        *,
        width: int = NATIVE_W,
        height: int = NATIVE_H,
    ) -> None:
        self.pg = pygame_mod
        self.audio = audio
        self.sim = sim
        self.cuts = cuts if cuts is not None else plan_camera_cuts(audio)
        self.width = max(160, int(width))
        self.height = max(120, int(height))
        self.canvas = pygame_mod.Surface((self.width, self.height))

        # Precompile static ground/mound + ruined castle gate + sculpted skull meshes once
        combined = build_dirt_mound_and_embers()
        combined.extend_from(build_castle_gate_environment())
        combined.extend_from(build_faceted_skull_mesh())
        self.static_data = combined.compile()

        # Pre-render moody night sky backdrop with faint stars & deep courtyard horizon glow
        self.backdrop = self._build_backdrop()
        self.last_angle_name: str = "orbit"
        self.last_glitch_level: float = 0.0

    def _build_backdrop(self):
        surf = self.pg.Surface((self.width, self.height))
        top_c = np.array([4.0, 6.0, 14.0], dtype=np.float32)
        mid_c = np.array([10.0, 14.0, 24.0], dtype=np.float32)
        bot_c = np.array([18.0, 12.0, 16.0], dtype=np.float32)
        step = 3
        for y in range(0, self.height, step):
            u = y / float(max(1, self.height - 1))
            if u < 0.56:
                k = u / 0.56
                col = top_c * (1.0 - k) + mid_c * k
            else:
                k = (u - 0.56) / 0.44
                col = mid_c * (1.0 - k) + bot_c * k
            self.pg.draw.rect(
                surf, (int(col[0]), int(col[1]), int(col[2])), (0, y, self.width, step)
            )

        # Subtle dim pinprick night stars in upper sky (strictly low-key)
        rng = np.random.default_rng(13899)
        for _ in range(44):
            sx = int(rng.integers(0, self.width))
            sy = int(rng.integers(0, max(1, int(self.height * 0.46))))
            br = int(rng.integers(38, 92))
            self.pg.draw.rect(surf, (br - 8, br - 2, br + 12), (sx, sy, 1, 1))

        # Subtle localized smoldering amber-crimson glow behind the castle courtyard horizon
        gx = int(self.width * 0.54)
        gy = int(self.height * 0.54)
        for r_idx, rad in enumerate((110, 78, 48)):
            glow_surf = self.pg.Surface((rad * 2, rad * 2), self.pg.SRCALPHA)
            alpha = 18 + r_idx * 10
            self.pg.draw.circle(glow_surf, (132, 38, 12, alpha), (rad, rad), rad)
            surf.blit(glow_surf, (gx - rad, gy - rad))
        return surf

    def _base_orbital_camera(self, f: int) -> tuple[np.ndarray, np.ndarray, float]:
        """Slow creeping front-3/4 orbital pan framing foreground skull & torch-lit castle gate."""
        t = f / float(max(1, self.audio.fps))
        u_song = f / float(max(1, self.audio.total_frames - 1))
        bass_r = float(self.audio.bass_rms[f])

        # Stay strictly in front-3/4 arc of the skull (-14 deg to +24 deg around +Z)
        azim = 0.08 + 0.33 * math.sin(t * 0.13)
        push_in = 0.18 * math.sin(math.pi * u_song) + 0.07 * math.sin(t * 0.25)
        dist = 2.46 - push_in - 0.04 * bass_r

        cam_x = float(SKULL_ANCHOR[0]) + math.sin(azim) * dist + 0.16
        cam_z = float(SKULL_ANCHOR[2]) + math.cos(azim) * dist
        cam_y = float(SKULL_ANCHOR[1]) + 0.50 + 0.10 * math.sin(t * 0.18)

        cam_pos = np.array([cam_x, cam_y, cam_z], dtype=np.float32)
        # Aim slightly right/up of the skull so skull sits lower-left-center & castle gate towers behind
        target = np.array([-0.14, 0.52, -0.45], dtype=np.float32)
        return cam_pos, target, 0.0

    def _alt_angle_camera(self, angle_name: str, t: float) -> tuple[np.ndarray, np.ndarray, float]:
        """Return front/3/4/wide alternate camera preset (pos, target, roll_rad); never rear."""
        if angle_name == "wide_castle_gate":
            # Pulled-back wide establishing cut (~2.0x orbital distance) showing skull + full gate
            pos = np.array([0.18 + 0.06 * math.sin(t * 0.8), 1.30, 5.02], dtype=np.float32)
            tgt = np.array([0.12, 1.32, -2.55], dtype=np.float32)
            return pos, tgt, 0.02
        if angle_name == "front_teeth_macro":
            # Tight low front close-up across ash, 10-tooth maxilla, nasal cavity & eye sockets
            pos = SKULL_ANCHOR + np.array(
                [0.24 + 0.04 * math.sin(t * 1.4), 0.10, 1.80], dtype=np.float32
            )
            tgt = SKULL_ANCHOR + np.array([0.00, 0.14, 0.15], dtype=np.float32)
            return pos, tgt, 0.06
        # cheekbone_three_quarter: front-3/4 cheekbone, brow & eye-socket profile framing castle gate
        pos = SKULL_ANCHOR + np.array(
            [-0.86, 0.38 + 0.04 * math.cos(t * 1.2), 1.78], dtype=np.float32
        )
        tgt = SKULL_ANCHOR + np.array([0.16, 0.24, -0.25], dtype=np.float32)
        return pos, tgt, -0.05

    def camera_for_frame(self, f: int) -> tuple[np.ndarray, np.ndarray, str]:
        """Compute camera (pos, rot_matrix, angle_name) with smooth return after brief snaps."""
        t = f / float(max(1, self.audio.fps))
        base_pos, base_tgt, base_roll = self._base_orbital_camera(f)
        ret_frames = max(2, int(round(CUT_RETURN_BLEND_SEC * float(self.audio.fps))))

        pos, tgt, roll = base_pos, base_tgt, base_roll
        angle_name = "orbit"

        for cut in self.cuts:
            if cut.start_frame <= f <= cut.end_frame:
                pos, tgt, roll = self._alt_angle_camera(cut.angle_name, t)
                angle_name = cut.angle_name
                break
            if cut.end_frame < f <= cut.end_frame + ret_frames:
                w = (f - cut.end_frame) / float(ret_frames)
                smooth_w = 0.5 * (1.0 - math.cos(math.pi * w))
                a_pos, a_tgt, a_roll = self._alt_angle_camera(cut.angle_name, t)
                pos = a_pos * (1.0 - smooth_w) + base_pos * smooth_w
                tgt = a_tgt * (1.0 - smooth_w) + base_tgt * smooth_w
                roll = a_roll * (1.0 - smooth_w) + base_roll * smooth_w
                angle_name = f"return_{cut.angle_name}"
                break

        fwd = tgt - pos
        fwd /= max(1e-5, float(np.linalg.norm(fwd)))
        up_w = np.array([0.0, 1.0, 0.0], dtype=np.float32)
        right = np.cross(fwd, up_w)
        r_norm = float(np.linalg.norm(right))
        if r_norm < 1e-5:
            right = np.array([1.0, 0.0, 0.0], dtype=np.float32)
        else:
            right /= r_norm
        up = np.cross(right, fwd)

        if abs(roll) > 1e-4:
            cr, sr_v = math.cos(roll), math.sin(roll)
            r_new = right * cr + up * sr_v
            u_new = -right * sr_v + up * cr
            right, up = r_new, u_new

        rot = np.stack((right, up, fwd), axis=0).astype(np.float32)
        return pos.astype(np.float32), rot, angle_name

    def _build_particle_mesh(self, f: int) -> dict[str, np.ndarray] | None:
        """Build dynamic ash, embers, courtyard smoke & animated low-poly torch/courtyard flames."""
        t = f / float(max(1, self.audio.fps))
        ashes = self.sim.ash_frames[f]
        embers = self.sim.ember_frames[f]
        smokes = self.sim.smoke_frames[f]
        fl_l, fl_r, fl_c = (
            float(self.sim.torch_flicker[f, 0]),
            float(self.sim.torch_flicker[f, 1]),
            float(self.sim.torch_flicker[f, 2]),
        )
        hi_f = float(self.audio.high_flux[f])

        dyn = StaticMesh()

        # 1) Twin wall torch low-poly flame cones (outer orange-red + inner amber-gold core)
        for idx, (t_pos, fl) in enumerate(((TORCH_LEFT_POS, fl_l), (TORCH_RIGHT_POS, fl_r))):
            tx, ty, tz = float(t_pos[0]), float(t_pos[1]) + 0.12, float(t_pos[2])
            sway_x = (0.045 + 0.03 * hi_f) * math.sin(t * 9.2 + idx * 2.4)
            sway_z = 0.03 * math.cos(t * 7.8 + idx * 1.7)
            dyn.add_cone(
                (tx, ty, tz),
                (tx + sway_x, ty + 0.52 * fl, tz + sway_z),
                0.14 * (0.90 + 0.12 * fl),
                6,
                (212, 84, 20),
                emissive=True,
                bias=-0.09,
            )
            dyn.add_cone(
                (tx, ty + 0.02, tz + 0.01),
                (tx + sway_x * 0.6, ty + 0.02 + 0.31 * fl, tz + 0.01 + sway_z * 0.6),
                0.075 * (0.90 + 0.10 * fl),
                5,
                (222, 152, 38),
                emissive=True,
                bias=-0.10,
            )

        # 2) Burning courtyard fire tongues visible behind silhouetted rubble through the archway
        fx, fy, fz = (
            float(COURTYARD_FIRE_POS[0]),
            float(COURTYARD_FIRE_POS[1]) - 0.56,
            float(COURTYARD_FIRE_POS[2]),
        )
        courtyard_tongues = (
            (-0.52, 0.05, 0.46, 1.68, 0.0),
            (0.06, -0.10, 0.62, 2.15, 1.8),
            (0.60, 0.08, 0.44, 1.56, 3.6),
        )
        for dx, dz, rad, h_base, ph in courtyard_tongues:
            sway = 0.16 * math.sin(t * 5.6 + ph)
            sway_z = 0.06 * math.cos(t * 4.7 + ph)
            dyn.add_cone(
                (fx + dx, fy, fz + dz),
                (fx + dx + sway, fy + h_base * fl_c, fz + dz + sway_z),
                rad * (0.92 + 0.10 * fl_c),
                6,
                (206, 66, 16),
                emissive=True,
                bias=-0.04,
            )
            dyn.add_cone(
                (fx + dx, fy + 0.05, fz + dz + 0.04),
                (fx + dx + sway * 0.6, fy + 0.05 + h_base * 0.64 * fl_c, fz + dz + 0.07),
                rad * 0.54,
                5,
                (220, 128, 28),
                emissive=True,
                bias=-0.06,
            )

        # 3) Rising dark smoke plumes drifting upward inside the burning courtyard
        for sx, sy, sz, rad, shade in smokes:
            sv = int(26 + 22 * shade)
            dyn.add_octahedron((sx, sy, sz), rad, (sv + 4, sv, sv + 2), emissive=False, rim=0.10, bias=0.06)

        # 4) Drifting grey ash flakes & rising red/orange embers
        for ax, ay, az, rad, shade in ashes:
            g_val = int(74 + 78 * shade)
            dyn.add_octahedron((ax, ay, az), rad, (g_val, g_val + 4, g_val + 8), emissive=True, bias=-0.06)
        for ex, ey, ez, rad, glow in embers:
            col = (int(214 * glow), int(78 * glow), int(18 * glow))
            dyn.add_octahedron((ex, ey, ez), rad, col, emissive=True, bias=-0.08)

        return dyn.compile()

    def render_frame(self, frame_idx: int):  # pylint: disable=too-many-locals
        """Render frame_idx onto the native Pygame Surface with multi-light night shading & VHS FX."""
        f = max(0, min(self.audio.total_frames - 1, int(frame_idx)))
        bed_glow = float(self.sim.ember_bed_glow[f])
        glitch_lvl = float(self.sim.glitch_intensity[f])
        bass_p = float(self.audio.bass_pulse[f])
        fl_l, fl_r, fl_c = (
            float(self.sim.torch_flicker[f, 0]),
            float(self.sim.torch_flicker[f, 1]),
            float(self.sim.torch_flicker[f, 2]),
        )

        self.canvas.blit(self.backdrop, (0, 0))
        cam_pos, cam_rot, angle_name = self.camera_for_frame(f)
        self.last_angle_name = angle_name
        self.last_glitch_level = glitch_lvl

        # Combine static skull/mound/castle mesh with dynamic torch flames, smoke, ash & embers
        st = self.static_data
        dyn = self._build_particle_mesh(f)
        if dyn is not None:
            v_off = st["verts"].shape[0]
            verts = np.vstack((st["verts"], dyn["verts"]))
            faces = np.vstack((st["faces"], dyn["faces"] + v_off))
            colors = np.vstack((st["colors"], dyn["colors"]))
            emissive = np.concatenate((st["emissive"], dyn["emissive"]))
            rim_w = np.concatenate((st["rim"], dyn["rim"]))
            ember_react = np.concatenate((st["ember_react"], dyn["ember_react"]))
            bias = np.concatenate((st["bias"], dyn["bias"]))
        else:
            verts = st["verts"]
            faces = st["faces"]
            colors = st["colors"]
            emissive = st["emissive"]
            rim_w = st["rim"]
            ember_react = st["ember_react"]
            bias = st["bias"]

        cam_v = (verts - cam_pos) @ cam_rot.T
        tri_v = cam_v[faces]

        valid = tri_v[:, :, 2].min(axis=1) > 0.18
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
        ember_react = ember_react[valid]
        bias = bias[valid]

        focal = float(self.width) * 0.92
        zs = tri_v[:, :, 2]
        sx = np.round((tri_v[:, :, 0] / zs) * focal + (self.width * 0.5))
        sy = np.round(-(tri_v[:, :, 1] / zs) * focal + (self.height * 0.5))

        in_view = (
            (sx.max(axis=1) >= -16)
            & (sx.min(axis=1) <= self.width + 16)
            & (sy.max(axis=1) >= -16)
            & (sy.min(axis=1) <= self.height + 16)
        )
        tri_v = tri_v[in_view]
        w_tri = w_tri[in_view]
        normals = normals[in_view]
        colors = colors[in_view]
        emissive = emissive[in_view]
        rim_w = rim_w[in_view]
        ember_react = ember_react[in_view]
        bias = bias[in_view]
        sx = sx[in_view].astype(np.int32)
        sy = sy[in_view].astype(np.int32)

        # Moody night-time multi-light shading:
        # 1) Cold upper-left moonlight key light
        key_dir = np.array([-0.48, 0.76, 0.44], dtype=np.float32)
        key_dir /= float(np.linalg.norm(key_dir))
        n_key = np.abs(normals @ key_dir)
        key_rgb = (0.16 + 0.46 * n_key)[:, np.newaxis] * np.array(
            [0.60, 0.72, 0.90], dtype=np.float32
        )

        # 2) Crisp cyan/slate moonlight rim light wrapping silhouette edges of skull & masonry
        tri_center = w_tri.mean(axis=1)
        view_dir = cam_pos - tri_center
        view_dir /= np.maximum(1e-4, np.linalg.norm(view_dir, axis=1, keepdims=True))
        grazing = np.clip(1.0 - np.abs(np.sum(normals * view_dir, axis=1)), 0.0, 1.0)
        rim_dir = np.array([0.74, 0.44, -0.50], dtype=np.float32)
        rim_dir /= float(np.linalg.norm(rim_dir))
        rim_align = 0.45 + 0.55 * np.abs(normals @ rim_dir)
        cyan_rim = (rim_w * (grazing ** 1.55) * rim_align * 0.76)[:, np.newaxis] * np.array(
            [0.32, 0.84, 1.02], dtype=np.float32
        )

        # 3) Foreground sub-bass-reactive ember underglow beneath the skull mound
        ember_pos = SKULL_ANCHOR + np.array([0.14, -0.26, 0.14], dtype=np.float32)
        to_emb = ember_pos - tri_center
        dist2_e = np.sum(to_emb * to_emb, axis=1)
        emb_atten = (0.34 * bed_glow) / (1.0 + 0.72 * dist2_e)
        emb_rgb = emb_atten[:, np.newaxis] * np.array([1.25, 0.34, 0.08], dtype=np.float32)

        # 4) Twin flickering wall torch warm point lights illuminating masonry, voussoirs & skull rim
        torch_col = np.array([1.45, 0.62, 0.16], dtype=np.float32)
        tl_pos = TORCH_LEFT_POS + np.array([0.0, 0.28, 0.14], dtype=np.float32)
        tr_pos = TORCH_RIGHT_POS + np.array([0.0, 0.28, 0.14], dtype=np.float32)
        d2_l = np.sum((tl_pos - tri_center) ** 2, axis=1)
        d2_r = np.sum((tr_pos - tri_center) ** 2, axis=1)
        torch_atten = (1.36 * fl_l) / (1.0 + 0.42 * d2_l) + (1.36 * fl_r) / (1.0 + 0.42 * d2_r)
        torch_rgb = torch_atten[:, np.newaxis] * torch_col

        # 5) Distant burning courtyard fire glow lighting the inner arch barrel-vault & rubble edges
        cf_pos = COURTYARD_FIRE_POS + np.array([0.0, 0.75, 0.40], dtype=np.float32)
        d2_c = np.sum((cf_pos - tri_center) ** 2, axis=1)
        cf_atten = (1.85 * fl_c) / (1.0 + 0.22 * d2_c)
        cf_rgb = cf_atten[:, np.newaxis] * np.array([1.38, 0.44, 0.10], dtype=np.float32)

        total_light = key_rgb + cyan_rim + emb_rgb + torch_rgb + cf_rgb
        emissive_scaled = colors * (
            0.52 + 0.65 * bed_glow * ember_react + 0.92 * (1.0 - ember_react)
        )[:, np.newaxis]
        lit = np.where(emissive[:, np.newaxis], emissive_scaled, colors * total_light)

        # Nocturnal atmospheric mist preserving castle masonry & distant courtyard glow
        depths = tri_v[:, :, 2].mean(axis=1)
        fog_col = np.array([11.0, 14.0, 22.0], dtype=np.float32)
        fog_f = np.clip((depths - 6.0) / 14.5, 0.0, 0.56)[:, np.newaxis]
        fog_f = np.where(emissive[:, np.newaxis], fog_f * 0.22, fog_f)
        final_rgb = np.clip(lit * (1.0 - fog_f) + fog_col * fog_f, 0.0, 224.0).astype(np.uint8)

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

        # Apply dark VHS/digital signal degradation (scanline tear, RGB offset, tracking noise)
        px = self.pg.surfarray.array3d(canvas)
        glitched = apply_vhs_glitch_postfx(px, glitch_lvl, f, bass_pulse=bass_p)
        self.pg.surfarray.blit_array(canvas, glitched)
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


def _load_cold_dominion_pipeline(
    pygame_mod,
    track_name: str = "cold_dominion",
) -> tuple[ColdDominionRenderer, np.ndarray, int, Path]:
    """Load master.ogg, optional stems (bass, gated_resin_pad, drums_surgical) & pre-simulate."""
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
    pad_mono = _load_optional_stem_mono(track_name, "gated_resin_pad")
    drums_mono = _load_optional_stem_mono(track_name, "drums_surgical")

    audio_data = extract_cold_dominion_audio_data(
        master_mono,
        sr,
        amap,
        fps=FPS,
        bass_mono=bass_mono,
        pad_mono=pad_mono,
        drums_mono=drums_mono,
    )
    sim = simulate_ash_and_embers(audio_data)
    cuts = plan_camera_cuts(audio_data)
    renderer = ColdDominionRenderer(pygame_mod, audio_data, sim, cuts)
    return renderer, stereo, sr, audio_path


def run_visualizer(track_name: str = "cold_dominion") -> int:
    """Launch 960x720 live preview synced to output/<track>/master.ogg."""
    import pygame  # pylint: disable=import-outside-toplevel

    from player import Deck  # pylint: disable=import-outside-toplevel

    try:
        pygame.mixer.pre_init(SAMPLE_RATE, -16, 2, 1024)
        pygame.init()
        renderer, stereo, sr, _ = _load_cold_dominion_pipeline(pygame, track_name)
    except FileNotFoundError as exc:
        print(exc)
        return 1

    screen = pygame.display.set_mode((PREVIEW_W, PREVIEW_H))
    pygame.display.set_caption(
        f"Cold Dominion — 3D Buried Skull Visualizer ({NATIVE_W}x{NATIVE_H} -> {PREVIEW_W}x{PREVIEW_H})"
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


def export_video(
    track_name: str = "cold_dominion",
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
        renderer, _, _, audio_path = _load_cold_dominion_pipeline(pygame, track_name)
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
        description="3D buried low-poly skull visualizer & MP4 exporter for Cold Dominion."
    )
    parser.add_argument(
        "--track", default="cold_dominion", help="Track name (default: cold_dominion)"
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
    """CLI entrypoint when running visualizer_cold_dominion.py directly."""
    args = _parse_args(argv)
    if args.export_video:
        return export_video(track_name=args.track, max_duration=args.duration)
    return run_visualizer(track_name=args.track)


if __name__ == "__main__":
    sys.exit(main())
