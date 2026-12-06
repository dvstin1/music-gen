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
    "low_jaw_ash",
    "eye_socket_macro",
    "overhead_tilt",
)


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
    """Deterministic per-frame floating grey ash flakes, embers & VHS glitch intensity."""

    # ash: (x, y, z, radius, shade_grey)
    # embers: (x, y, z, radius, glow_intensity)
    ash_frames: list[list[tuple[float, float, float, float, float]]]
    ember_frames: list[list[tuple[float, float, float, float, float]]]
    glitch_intensity: np.ndarray  # (F,) [0..1] dark VHS tear/tracking/pixelation drive
    ember_bed_glow: np.ndarray    # (F,) [0..1] sub-bass-driven ember underglow


def simulate_ash_and_embers(audio: ColdDominionAudioData) -> AshEmberSimulation:
    """Deterministically simulate drifting grey ash flakes, faint embers & VHS glitch curve."""
    rng = np.random.default_rng(13866)
    n_frames = audio.total_frames
    dt = 1.0 / float(max(1, audio.fps))

    glitch_intensity = np.zeros(n_frames, dtype=np.float32)
    ember_bed_glow = np.zeros(n_frames, dtype=np.float32)
    ash_frames: list[list[tuple[float, float, float, float, float]]] = []
    ember_frames: list[list[tuple[float, float, float, float, float]]] = []

    # Active ash flakes: [x, y, z, vx, vy, vz, age, max_age, rad, phase]
    ashes: list[list[float]] = []
    # Active rising embers: [x, y, z, vx, vy, vz, age, max_age, rad, phase]
    embers: list[list[float]] = []

    # Pre-seed ambient ash flakes so frame 0 already has atmosphere
    for _ in range(28):
        ashes.append(
            [
                float(rng.uniform(-2.2, 2.2)),
                float(rng.uniform(-0.3, 1.8)),
                float(rng.uniform(-1.6, 1.6)),
                float(rng.uniform(-0.18, 0.24)),
                float(rng.uniform(0.08, 0.28)),
                float(rng.uniform(-0.12, 0.14)),
                float(rng.uniform(0.0, 2.5)),
                float(rng.uniform(3.2, 5.5)),
                float(rng.uniform(0.018, 0.038)),
                float(rng.uniform(0.0, 6.28)),
            ]
        )

    ash_acc = 0.0
    emb_acc = 0.0
    cur_bed = 0.20

    for f in range(n_frames):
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
                    float(rng.uniform(-2.1, 2.1)),
                    float(rng.uniform(-0.32, 0.35)),
                    float(rng.uniform(-1.4, 1.5)),
                    float(rng.uniform(-0.22, 0.28)),
                    float(rng.uniform(0.10, 0.34)),
                    float(rng.uniform(-0.14, 0.14)),
                    0.0,
                    float(rng.uniform(3.2, 5.4)),
                    float(rng.uniform(0.016, 0.036)),
                    float(rng.uniform(0.0, 6.28)),
                ]
            )

        # Spawn faint rising red/orange embers on sub-bass hits & 2x flux
        emb_acc += (1.6 + 6.5 * bass_p + 3.0 * hi_f) * dt
        while emb_acc >= 1.0:
            emb_acc -= 1.0
            ang = float(rng.uniform(0.0, 2.0 * math.pi))
            dist = float(rng.uniform(0.35, 1.45))
            embers.append(
                [
                    math.cos(ang) * dist,
                    float(rng.uniform(-0.22, 0.06)),
                    math.sin(ang) * dist,
                    float(rng.uniform(-0.16, 0.20)),
                    float(rng.uniform(0.35, 0.82) * (0.7 + 0.5 * cur_bed)),
                    float(rng.uniform(-0.14, 0.14)),
                    0.0,
                    float(rng.uniform(1.4, 2.8)),
                    float(rng.uniform(0.016, 0.028)),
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
            glow = max(0.0, (1.0 - life * life) * (0.45 + 0.55 * cur_bed))
            next_emb.append(e)
            e_snap.append((e[0], e[1], e[2], e[8] * (1.0 - 0.35 * life), glow))
        embers = next_emb[-24:]
        ember_frames.append(e_snap[-24:])

    return AshEmberSimulation(
        ash_frames=ash_frames,
        ember_frames=ember_frames,
        glitch_intensity=glitch_intensity,
        ember_bed_glow=ember_bed_glow,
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


def build_faceted_skull_mesh() -> StaticMesh:  # pylint: disable=too-many-locals
    """Sculpt a brooding, anatomically faceted low-poly human skull in local coordinates.

    Local space: skull faces +Z, +Y up, +X screen-right when viewed from +Z.
    Includes cranium dome, brow ridge, hollow eye sockets, nasal cavity, cheekbones,
    maxilla, and 8 individual faceted upper teeth.
    """
    mesh = StaticMesh()
    bone_hi = (176, 174, 170)
    bone_mid = (152, 150, 148)
    bone_lo = (128, 126, 126)
    tooth_col = (188, 184, 172)
    cavity_dark = (14, 16, 20)
    cavity_deep = (8, 10, 14)

    # 1) Cranium faceted dome (latitude/longitude rings with anatomical sculpting)
    lat_steps = 9
    lon_steps = 16
    ring_ids: list[list[int]] = []

    for i in range(lat_steps):
        # phi from top (+0.5*pi) down to base (-0.34*pi)
        phi = math.pi * (0.48 - 0.82 * (i / float(lat_steps - 1)))
        cp = math.cos(phi)
        sp = math.sin(phi)
        row: list[int] = []
        for j in range(lon_steps):
            theta = (2.0 * math.pi * j) / float(lon_steps)
            st = math.sin(theta)  # X
            ct = math.cos(theta)  # Z (+1 = front face)

            # Base cranial ellipsoid (slightly elongated front-to-back, narrower at temples)
            rx = 0.68
            ry = 0.66
            rz = 0.82

            x = rx * cp * st
            y = 0.42 + ry * sp
            z = -0.10 + rz * cp * ct

            # Temporal hollowing on the sides just behind brow
            if -0.15 < ct < 0.65 and -0.05 < y < 0.65:
                x *= 0.90

            # Flatten & slightly indent front face region below brow so sockets & maxilla sit cleanly
            if ct > 0.55 and y < 0.45:
                z -= 0.14 * (ct - 0.55)

            # Pronounced brow ridge overhanging eye sockets
            if ct > 0.62 and 0.34 <= y <= 0.56:
                brow_bump = math.exp(-((y - 0.44) / 0.10) ** 2) * (0.11 + 0.04 * abs(st))
                z += brow_bump

            # Slight occipital bulge at back of cranium
            if ct < -0.45 and 0.15 <= y <= 0.55:
                z -= 0.08 * (-ct - 0.45)

            row.append(mesh.add_v(x, y, z))
        ring_ids.append(row)

    # Top cranium cap vertex
    top_v = mesh.add_v(0.0, 1.09, -0.12)
    for j in range(lon_steps):
        jn = (j + 1) % lon_steps
        col = bone_hi if j % 2 == 0 else bone_mid
        mesh.add_tri(ring_ids[0][j], ring_ids[0][jn], top_v, col, rim=0.95)

    for i in range(lat_steps - 1):
        for j in range(lon_steps):
            jn = (j + 1) % lon_steps
            v00 = ring_ids[i][j]
            v01 = ring_ids[i][jn]
            v10 = ring_ids[i + 1][j]
            v11 = ring_ids[i + 1][jn]
            shade = bone_hi if i <= 2 else (bone_mid if i <= 5 else bone_lo)
            if (i + j) % 3 == 0:
                shade = (max(60, shade[0] - 8), max(60, shade[1] - 7), max(60, shade[2] - 5))
            mesh.add_quad(v00, v01, v11, v10, shade, rim=0.92)

    # 2) Sculpted Brow Ridge (supraorbital bar + glabella)
    mesh.add_box((0.0, 0.46, 0.63), (0.86, 0.13, 0.22), bone_hi, rim=1.05)
    mesh.add_box((-0.26, 0.48, 0.67), (0.34, 0.11, 0.18), bone_hi, rot=_rot_z(0.14), rim=1.10)
    mesh.add_box((0.26, 0.48, 0.67), (0.34, 0.11, 0.18), bone_hi, rot=_rot_z(-0.14), rim=1.10)

    # 3) Deep Hollow Eye Sockets (left & right recessed dark orbits + bone rims)
    for side in (-1.0, 1.0):
        cx = side * 0.255
        cy = 0.27
        cz = 0.58
        # Outer octagonal bone orbital rim & deep dark recessed socket interior
        rim_pts: list[int] = []
        inner_pts: list[int] = []
        n_orb = 8
        for k in range(n_orb):
            ang = 2.0 * math.pi * k / float(n_orb) + 0.22
            ox = cx + math.cos(ang) * 0.165
            oy = cy + math.sin(ang) * 0.135
            oz = cz + 0.06 * math.cos(ang) - 0.04 * abs(ox - cx)
            rim_pts.append(mesh.add_v(ox, oy, oz))
            inner_pts.append(
                mesh.add_v(cx + math.cos(ang) * 0.11, cy + math.sin(ang) * 0.09, cz - 0.19)
            )
        back_center = mesh.add_v(cx * 0.85, cy - 0.01, cz - 0.26)
        for k in range(n_orb):
            kn = (k + 1) % n_orb
            # Inner socket walls (dark recessed shadow)
            mesh.add_quad(
                rim_pts[k], rim_pts[kn], inner_pts[kn], inner_pts[k], cavity_dark, rim=0.05, bias=-0.04
            )
            mesh.add_tri(
                inner_pts[k], inner_pts[kn], back_center, cavity_deep, emissive=True, bias=-0.05
            )

    # 4) Nasal Bridge & Recessed Triangular Nasal Cavity (piriform aperture)
    mesh.add_box((0.0, 0.30, 0.67), (0.12, 0.22, 0.18), bone_hi, rot=_rot_x(-0.22), rim=1.05)
    nasal_top = mesh.add_v(0.0, 0.23, 0.69)
    nasal_l = mesh.add_v(-0.105, 0.01, 0.67)
    nasal_r = mesh.add_v(0.105, 0.01, 0.67)
    nasal_bot = mesh.add_v(0.0, -0.02, 0.66)
    nasal_in_t = mesh.add_v(0.0, 0.20, 0.48)
    nasal_in_l = mesh.add_v(-0.07, 0.02, 0.46)
    nasal_in_r = mesh.add_v(0.07, 0.02, 0.46)
    mesh.add_tri(nasal_top, nasal_r, nasal_in_r, cavity_dark, bias=-0.03)
    mesh.add_tri(nasal_top, nasal_in_r, nasal_in_t, cavity_dark, bias=-0.03)
    mesh.add_tri(nasal_top, nasal_in_t, nasal_in_l, cavity_dark, bias=-0.03)
    mesh.add_tri(nasal_top, nasal_in_l, nasal_l, cavity_dark, bias=-0.03)
    mesh.add_tri(nasal_in_t, nasal_in_r, nasal_in_l, cavity_deep, emissive=True, bias=-0.04)
    mesh.add_tri(nasal_l, nasal_in_l, nasal_bot, cavity_dark, bias=-0.03)
    mesh.add_tri(nasal_r, nasal_bot, nasal_in_r, cavity_dark, bias=-0.03)
    # Thin bone septum ridge inside nasal cavity
    mesh.add_box((0.0, 0.08, 0.59), (0.022, 0.16, 0.12), bone_lo, rim=0.2)

    # 5) Prominent Cheekbones (zygomatic malar prominence & sweeping zygomatic arches)
    for side in (-1.0, 1.0):
        mesh.add_box(
            (side * 0.42, 0.11, 0.49),
            (0.24, 0.18, 0.28),
            bone_hi,
            rot=_rot_y(side * 0.42) @ _rot_z(side * -0.18),
            rim=1.15,
        )
        # Sweeping zygomatic arch connecting cheekbone back to temporal bone
        mesh.add_box(
            (side * 0.56, 0.09, 0.18),
            (0.10, 0.11, 0.44),
            bone_mid,
            rot=_rot_y(side * -0.14),
            rim=1.00,
        )

    # 6) Maxilla (upper jaw) + 8 Individual Faceted Upper Teeth
    mesh.add_box((0.0, -0.08, 0.56), (0.56, 0.18, 0.34), bone_mid, rim=0.95)
    mesh.add_box((0.0, -0.17, 0.59), (0.50, 0.11, 0.28), bone_lo, rim=0.85)
    # Dark interior behind teeth (mouth cavity shadow)
    mesh.add_box((0.0, -0.26, 0.46), (0.42, 0.16, 0.22), cavity_deep, emissive=True, bias=-0.02)

    # 8 curved alveolar upper teeth (incisors, canines, premolars)
    tooth_angles = (-0.72, -0.50, -0.28, -0.09, 0.09, 0.28, 0.50, 0.72)
    for idx, ang in enumerate(tooth_angles):
        tx = math.sin(ang) * 0.27
        tz = 0.44 + math.cos(ang) * 0.27
        # Canines slightly longer/sharper, incisors flat
        is_canine = idx in (1, 6)
        th = 0.135 if is_canine else (0.125 if idx in (3, 4) else 0.115)
        tw = 0.056 if idx in (3, 4) else 0.048
        t_col = tooth_col if idx % 2 == 0 else (172, 168, 158)
        mesh.add_box(
            (tx, -0.245, tz),
            (tw, th, 0.052),
            t_col,
            rot=_rot_y(ang),
            rim=1.05,
            bias=-0.02,
        )

    # Slight brooding tilt & partial burial into the dark dirt mound
    burial_rot = (_rot_y(0.28) @ _rot_x(0.18) @ _rot_z(-0.32)).astype(np.float32)
    mesh.transform(burial_rot, (0.04, 0.24, -0.02))
    return mesh


def build_dirt_mound_and_embers() -> StaticMesh:  # pylint: disable=too-many-locals
    """Build the dark irregular dirt/ash mound burying the skull + faint sub-bass ember bed."""
    mesh = StaticMesh()
    rng = np.random.default_rng(13801)

    # Radial faceted terrain mound centered under/around the partially buried skull
    n_rings = 7
    n_seg = 22
    radii = (0.35, 0.78, 1.25, 1.85, 2.65, 3.80, 5.40)
    rings: list[list[int]] = []

    for r_idx, rad in enumerate(radii):
        row: list[int] = []
        for s_idx in range(n_seg):
            ang = 2.0 * math.pi * s_idx / float(n_seg)
            jitter_r = rad * float(rng.uniform(0.92, 1.08))
            x = math.cos(ang) * jitter_r
            z = math.sin(ang) * jitter_r
            # Mound rises around the skull base, higher on lower-right to bury the right maxilla/jaw
            mound_h = 0.24 * math.exp(-(rad * rad) / 2.2) - 0.34
            bury_bias = 0.16 * max(0.0, math.cos(ang - 0.55)) * math.exp(-rad * 0.55)
            rough = float(rng.uniform(-0.07, 0.08)) * (1.0 if r_idx < 5 else 0.5)
            y = mound_h + bury_bias + rough
            row.append(mesh.add_v(x, y, z))
        rings.append(row)

    center_v = mesh.add_v(0.0, -0.04, 0.0)
    dirt_palette = ((28, 25, 26), (34, 30, 31), (42, 37, 36), (24, 22, 24))
    ash_palette = ((64, 66, 70), (78, 80, 84))

    for s_idx in range(n_seg):
        sn = (s_idx + 1) % n_seg
        col = dirt_palette[s_idx % len(dirt_palette)]
        mesh.add_tri(center_v, rings[0][s_idx], rings[0][sn], col, rim=0.22, bias=0.18)

    for r_idx in range(n_rings - 1):
        for s_idx in range(n_seg):
            sn = (s_idx + 1) % n_seg
            is_ash_patch = (r_idx in (1, 2)) and ((s_idx + r_idx) % 5 == 0)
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
                rim=0.25 if r_idx < 3 else 0.10,
                bias=0.15 + 0.04 * r_idx,
            )

    # Scattered dark dirt clods / ash stones & faint sub-bass-reactive ember coals in crevices
    for i in range(24):
        ang = float(rng.uniform(0.0, 2.0 * math.pi))
        dist = float(rng.uniform(0.58, 2.25))
        cx = math.cos(ang) * dist
        cz = math.sin(ang) * dist
        cy = -0.14 - 0.08 * dist + float(rng.uniform(-0.02, 0.06))
        rad = float(rng.uniform(0.05, 0.13))
        col = ash_palette[i % 2] if i % 4 == 0 else dirt_palette[i % len(dirt_palette)]
        mesh.add_octahedron((cx, cy, cz), rad, col, rim=0.35, bias=0.12)

    # 18 faint red/orange smoldering ember coals nestled in the ash crevices around the skull
    for i in range(18):
        ang = float(rng.uniform(-0.4, 2.0 * math.pi - 0.4))
        dist = float(rng.uniform(0.55, 1.75))
        ex = math.cos(ang) * dist
        ez = math.sin(ang) * dist
        ey = -0.10 - 0.06 * dist + float(rng.uniform(-0.01, 0.04))
        rad = float(rng.uniform(0.026, 0.052))
        col = (195, 58, 18) if i % 2 == 0 else (162, 34, 14)
        mesh.add_octahedron((ex, ey, ez), rad, col, emissive=True, ember_react=1.0, bias=-0.04)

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
    """Low-key 3D buried skull renderer with creeping orbit, safe angle snaps & VHS glitch FX."""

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

        # Precompile static skull + dirt mound + ember bed meshes once
        combined = build_dirt_mound_and_embers()
        combined.extend_from(build_faceted_skull_mesh())
        self.static_data = combined.compile()

        # Pre-render moody obsidian/slate sky backdrop surface
        self.backdrop = self._build_backdrop()
        self.last_angle_name: str = "orbit"
        self.last_glitch_level: float = 0.0

    def _build_backdrop(self):
        surf = self.pg.Surface((self.width, self.height))
        top_c = np.array([5.0, 8.0, 13.0], dtype=np.float32)
        mid_c = np.array([11.0, 17.0, 24.0], dtype=np.float32)
        bot_c = np.array([15.0, 14.0, 18.0], dtype=np.float32)
        step = 3
        for y in range(0, self.height, step):
            u = y / float(max(1, self.height - 1))
            if u < 0.62:
                k = u / 0.62
                col = top_c * (1.0 - k) + mid_c * k
            else:
                k = (u - 0.62) / 0.38
                col = mid_c * (1.0 - k) + bot_c * k
            self.pg.draw.rect(
                surf, (int(col[0]), int(col[1]), int(col[2])), (0, y, self.width, step)
            )
        return surf

    def _base_orbital_camera(self, f: int) -> tuple[np.ndarray, np.ndarray, float]:
        """Slow creeping orbital pan and subtle push-in around the partially buried skull."""
        t = f / float(max(1, self.audio.fps))
        u_song = f / float(max(1, self.audio.total_frames - 1))
        bass_r = float(self.audio.bass_rms[f])

        # Slow creeping orbital sweep (+/-38 deg) with subtle push-in across sections
        azim = 0.14 + 0.62 * math.sin(t * 0.14)
        push_in = 0.22 * math.sin(math.pi * u_song) + 0.08 * math.sin(t * 0.27)
        dist = 2.48 - push_in - 0.04 * bass_r
        cam_x = math.sin(azim) * dist
        cam_z = math.cos(azim) * dist
        cam_y = 0.62 + 0.12 * math.sin(t * 0.19)

        cam_pos = np.array([cam_x, cam_y, cam_z], dtype=np.float32)
        target = np.array([0.02, 0.24, 0.08], dtype=np.float32)
        return cam_pos, target, 0.0

    def _alt_angle_camera(self, angle_name: str, t: float) -> tuple[np.ndarray, np.ndarray, float]:
        """Return close-up alternate camera preset (pos, target, roll_rad)."""
        if angle_name == "low_jaw_ash":
            # Low ground-level macro looking up past ash & exposed upper teeth
            pos = np.array([0.52 + 0.05 * math.sin(t * 1.4), 0.06, 1.72], dtype=np.float32)
            tgt = np.array([0.02, 0.30, 0.24], dtype=np.float32)
            return pos, tgt, 0.09
        if angle_name == "eye_socket_macro":
            # Tight brooding macro profile across hollow eye socket & cheekbone
            pos = np.array([-1.28, 0.50 + 0.04 * math.cos(t * 1.2), 1.32], dtype=np.float32)
            tgt = np.array([-0.08, 0.42, 0.36], dtype=np.float32)
            return pos, tgt, -0.07
        # overhead_tilt: brooding canted overhead shot looking down onto weathered cranium
        pos = np.array([0.38, 1.92, 1.18], dtype=np.float32)
        tgt = np.array([0.04, 0.26, 0.12], dtype=np.float32)
        return pos, tgt, 0.18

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
        """Build dynamic ash flakes and rising embers for frame f."""
        ashes = self.sim.ash_frames[f]
        embers = self.sim.ember_frames[f]
        if not ashes and not embers:
            return None
        dyn = StaticMesh()
        for ax, ay, az, rad, shade in ashes:
            g_val = int(74 + 78 * shade)
            dyn.add_octahedron((ax, ay, az), rad, (g_val, g_val + 4, g_val + 8), emissive=True, bias=-0.06)
        for ex, ey, ez, rad, glow in embers:
            col = (int(210 * glow), int(68 * glow), int(18 * glow))
            dyn.add_octahedron((ex, ey, ez), rad, col, emissive=True, bias=-0.08)
        return dyn.compile()

    def render_frame(self, frame_idx: int):  # pylint: disable=too-many-locals
        """Render frame_idx onto the native Pygame Surface with dark VHS post-FX."""
        f = max(0, min(self.audio.total_frames - 1, int(frame_idx)))
        bed_glow = float(self.sim.ember_bed_glow[f])
        glitch_lvl = float(self.sim.glitch_intensity[f])
        bass_p = float(self.audio.bass_pulse[f])

        self.canvas.blit(self.backdrop, (0, 0))
        cam_pos, cam_rot, angle_name = self.camera_for_frame(f)
        self.last_angle_name = angle_name
        self.last_glitch_level = glitch_lvl

        # Combine static skull/mound mesh with dynamic ash & embers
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

        # Moody low-key lighting:
        # 1) Cold upper-left slate key light
        key_dir = np.array([-0.55, 0.72, 0.42], dtype=np.float32)
        key_dir /= float(np.linalg.norm(key_dir))
        n_key = np.abs(normals @ key_dir)
        key_rgb = (0.14 + 0.52 * n_key)[:, np.newaxis] * np.array(
            [0.64, 0.74, 0.88], dtype=np.float32
        )

        # 2) Crisp cyan/slate rim light wrapping silhouette edges of the skull & teeth
        tri_center = w_tri.mean(axis=1)
        view_dir = cam_pos - tri_center
        view_dir /= np.maximum(1e-4, np.linalg.norm(view_dir, axis=1, keepdims=True))
        grazing = np.clip(1.0 - np.abs(np.sum(normals * view_dir, axis=1)), 0.0, 1.0)
        rim_dir = np.array([0.74, 0.44, -0.50], dtype=np.float32)
        rim_dir /= float(np.linalg.norm(rim_dir))
        rim_align = 0.45 + 0.55 * np.abs(normals @ rim_dir)
        cyan_rim = (rim_w * (grazing ** 1.55) * rim_align * 0.82)[:, np.newaxis] * np.array(
            [0.34, 0.86, 1.05], dtype=np.float32
        )

        # 3) Faint sub-bass-reactive red/orange ember underglow from the dirt mound
        ember_pos = np.array([0.10, -0.18, 0.45], dtype=np.float32)
        to_emb = ember_pos - tri_center
        dist2 = np.sum(to_emb * to_emb, axis=1)
        emb_atten = (0.36 * bed_glow) / (1.0 + 0.65 * dist2)
        emb_rgb = emb_atten[:, np.newaxis] * np.array([1.25, 0.32, 0.08], dtype=np.float32)

        emissive_scaled = colors * (0.45 + 0.75 * bed_glow * ember_react + (1.0 - ember_react))[:, np.newaxis]
        lit = np.where(emissive[:, np.newaxis], emissive_scaled, colors * (key_rgb + cyan_rim + emb_rgb))

        # Cold atmospheric fog blending distant dirt perimeter into obsidian darkness
        depths = tri_v[:, :, 2].mean(axis=1)
        fog_col = np.array([10.0, 14.0, 20.0], dtype=np.float32)
        fog_f = np.clip((depths - 2.6) / 4.2, 0.0, 0.82)[:, np.newaxis]
        fog_f = np.where(emissive[:, np.newaxis], fog_f * 0.35, fog_f)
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
