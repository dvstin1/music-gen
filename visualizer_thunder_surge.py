#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright 2026 Dustin Massop
"""3D/2.5D evening thunderstorm visualizer & MP4 exporter for the Thunder Surge suite.

Renders a high-altitude evening thunderstorm sweeping over a wind-lashed grass field and distant
treeline, periodically cutting (with >= 2.6s minimum shot holds) to a moody close-up of a dark
rain-lashed puddle reflecting storm clouds and lightning glints.

Supports Normal (`1.0x`), Slowed (`0.85x`), and Ultra Slowed (`0.72x`) variants by reading
``varispeed_ratio`` from ``arrangement_map.json`` (or inferring from track name) to scale rain
velocity, puddle ripple expansion, and lightning propagation/decay cleanly.
"""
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

# Native 2.5D/3D software canvas & preview/export resolutions
NATIVE_W: int = 480
NATIVE_H: int = 360
PREVIEW_W: int = 960
PREVIEW_H: int = 720
PREVIEW_FPS: int = 60
EXPORT_W: int = 1280
EXPORT_H: int = 960
FPS: int = 30

TRACK_ID: str = "thunder_surge"
MIN_PUDDLE_HOLD_SEC: float = 2.6
MIN_LIGHTNING_COOLDOWN_SEC: float = 1.15
MAX_FLASH_INTENSITY: float = 0.72  # Photosensitivity-safe cap

# High-visibility dual-layer rain palette (crisp rim highlight + translucent ice-blue core)
RAIN_CORE_RGB: tuple[int, int, int] = (200, 220, 240)  # #c8dcf0
RAIN_RIM_RGB: tuple[int, int, int] = (234, 244, 255)   # #eaf4ff

# 4x4 ordered Bayer dithering matrix normalized to [-0.5, 0.5]
_BAYER_4X4: np.ndarray = (
    np.array(
        [
            [0, 8, 2, 10],
            [12, 4, 14, 6],
            [3, 11, 1, 9],
            [15, 7, 13, 5],
        ],
        dtype=np.float32,
    )
    / 16.0
    - 0.5
)


# ---------------------------------------------------------------------------
# Varispeed Physics Scaling & Camera Cut Schedule
# ---------------------------------------------------------------------------


def resolve_varispeed_ratio(
    track_name: str,
    arrangement_map: dict | None = None,
) -> float:
    """Resolve varispeed ratio from arrangement_map.json or infer from track_name."""
    if arrangement_map:
        for key in ("varispeed_ratio", "speed_ratio"):
            if key in arrangement_map and arrangement_map[key] is not None:
                val = float(arrangement_map[key])
                if 0.25 <= val <= 2.0:
                    return val
    name_l = str(track_name).strip().lower()
    if "ultra_slowed" in name_l or "ultra_slow" in name_l:
        return 0.72
    if "slowed" in name_l or "slow" in name_l:
        return 0.85
    return 1.0


def compute_storm_physics_scales(varispeed_ratio: float) -> tuple[float, float, float]:
    """Return ``(rain_rate_scale, puddle_rate_scale, lightning_rate_scale)``.

    - Raindrop fall speed & puddle ripple expansion scale proportionally (`1.0`, `0.85`, `0.72`).
    - Lightning propagation & illumination fade scale slightly slower (`1.0`, `~0.88`, `~0.78`).
    """
    r = float(np.clip(varispeed_ratio, 0.40, 1.50))
    rain_scale = r
    puddle_scale = r
    lightning_scale = float(np.clip(0.22 + 0.78 * r, 0.45, 1.25))
    return rain_scale, puddle_scale, lightning_scale


@dataclass(frozen=True)
class ShotWindow:
    """Camera shot window spanning [start_sec, end_sec] in 'vista' or 'puddle' mode."""

    mode: str  # "vista" or "puddle"
    start_sec: float
    end_sec: float
    seed: int = 0


def build_camera_schedule(
    duration_sec: float,
    varispeed_ratio: float = 1.0,
) -> tuple[ShotWindow, ...]:
    """Build deterministic vista/puddle shot schedule with >= 2.6s minimum puddle holds."""
    dur = max(1.0, float(duration_sec))
    # Anchor puddle cutaways at musical transitions / tension pockets, stretched by 1/varispeed
    inv_v = 1.0 / max(0.5, float(varispeed_ratio))
    raw_puddles = (
        (13.5 * inv_v, 3.2 * inv_v, 101),
        (33.5 * inv_v, 3.8 * inv_v, 202),
        (51.5 * inv_v, 4.2 * inv_v, 303),  # Eye of the Squall half-time rain close-up
        (71.5 * inv_v, 3.4 * inv_v, 404),
    )
    windows: list[ShotWindow] = []
    cursor = 0.0
    for p_start, p_dur, p_seed in raw_puddles:
        hold = max(MIN_PUDDLE_HOLD_SEC, p_dur)
        if p_start >= dur - MIN_PUDDLE_HOLD_SEC - 1.5:
            break
        s0 = max(cursor + 3.0, p_start)
        s1 = min(dur - 1.2, s0 + hold)
        if (s1 - s0) < MIN_PUDDLE_HOLD_SEC:
            continue
        if s0 > cursor:
            windows.append(ShotWindow("vista", cursor, s0, seed=p_seed - 1))
        windows.append(ShotWindow("puddle", s0, s1, seed=p_seed))
        cursor = s1
    if cursor < dur:
        windows.append(ShotWindow("vista", cursor, dur, seed=999))
    return tuple(windows)


def shot_at_time(schedule: tuple[ShotWindow, ...], t_sec: float) -> ShotWindow:
    """Return the active ShotWindow for timestamp t_sec."""
    for win in schedule:
        if win.start_sec <= t_sec < win.end_sec:
            return win
    return schedule[-1]


# ---------------------------------------------------------------------------
# Multi-Rate (1x/2x) Audio Feature Extraction & Stem Readers
# ---------------------------------------------------------------------------


@dataclass
class ThunderAudioData:  # pylint: disable=too-many-instance-attributes
    """Precomputed frame-rate 1x/2x beat phases, stem envelopes & varispeed physics scales."""

    track_name: str
    duration_sec: float
    total_frames: int
    fps: int
    bpm: float
    varispeed_ratio: float
    rain_rate_scale: float
    puddle_rate_scale: float
    lightning_rate_scale: float
    beat_1x: np.ndarray        # (F,) continuous 1x beat phase
    beat_2x: np.ndarray        # (F,) continuous 2x double-time phase
    bar_float: np.ndarray      # (F,) continuous 0-based bar position
    bass_rms: np.ndarray       # (F,) [0..1] 1x bass-stem RMS (stem_bass.ogg)
    drums_rms: np.ndarray      # (F,) [0..1] drum energy (stem_drums_agro.ogg)
    drums_flux: np.ndarray     # (F,) [0..1] snare/drop transient spikes
    cowbell_rms: np.ndarray    # (F,) [0..1] cowbell/lead energy (stem_cowbell_lead.ogg)
    choir_rms: np.ndarray      # (F,) [0..1] dark choir/pad energy (stem_dark_choir_synth.ogg)
    high_flux: np.ndarray      # (F,) [0..1] 2x high-band transient flux
    rain_wave: np.ndarray      # (F,) [0.35..1.0] smooth wave-varying heavy rain intensity
    shots: tuple[ShotWindow, ...] = ()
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
            flux[f] = max(0.0, val - prev * 0.68)
            prev = val
    p_rms = float(np.percentile(raw, 96.5)) if raw.size else 1.0
    p_flux = float(np.percentile(flux, 98.0)) if flux.size else 1.0
    norm_rms = np.clip(raw / max(1e-6, p_rms), 0.0, 1.0).astype(np.float32)
    norm_flux = np.clip(flux / max(1e-6, p_flux), 0.0, 1.0).astype(np.float32)
    return norm_rms, norm_flux


def _smooth_env(arr: np.ndarray, alpha: float = 0.12) -> np.ndarray:
    """Fast 1-pole causal smoothing filter."""
    out = np.empty_like(arr)
    cur = float(arr[0]) if arr.size else 0.0
    a = float(np.clip(alpha, 0.01, 1.0))
    for i in range(arr.size):
        cur = cur + a * (float(arr[i]) - cur)
        out[i] = cur
    return out


def extract_thunder_audio_data(  # pylint: disable=too-many-arguments,too-many-locals
    master_mono: np.ndarray,
    sr: int,
    arrangement_map: dict | None = None,
    *,
    track_name: str = TRACK_ID,
    fps: int = FPS,
    bass_mono: np.ndarray | None = None,
    drums_mono: np.ndarray | None = None,
    cowbell_mono: np.ndarray | None = None,
    choir_mono: np.ndarray | None = None,
) -> ThunderAudioData:
    """Extract multi-rate 1x/2x beat phases, stem envelopes, rain waves & shot schedule."""
    n_samples = int(master_mono.shape[0])
    duration_sec = max(0.1, n_samples / float(sr))
    total_frames = max(1, int(round(duration_sec * float(fps))))
    hop = max(1, int(round(sr / float(fps))))

    varispeed_ratio = resolve_varispeed_ratio(track_name, arrangement_map)
    rain_scale, puddle_scale, lightning_scale = compute_storm_physics_scales(varispeed_ratio)
    bpm = (
        float(arrangement_map.get("bpm", 144.0 * varispeed_ratio))
        if arrangement_map
        else (144.0 * varispeed_ratio)
    )

    t_axis = np.arange(total_frames, dtype=np.float32) / float(fps)
    beat_1x = (t_axis * (bpm / 60.0)).astype(np.float32)
    beat_2x = (beat_1x * 2.0).astype(np.float32)
    bar_float = (beat_1x / 4.0).astype(np.float32)

    # Master fallback low/high band split via simple difference / moving-average energy
    m_rms_res = _compute_stem_envelopes(master_mono, total_frames, hop)
    m_rms, m_flux = m_rms_res if m_rms_res is not None else (
        np.zeros(total_frames, dtype=np.float32),
        np.zeros(total_frames, dtype=np.float32),
    )
    # High-band transient proxy via first-difference energy on master
    hi_diff = np.empty_like(master_mono)
    hi_diff[0] = 0.0
    hi_diff[1:] = master_mono[1:] - master_mono[:-1]
    hi_res = _compute_stem_envelopes(hi_diff, total_frames, hop)
    high_flux = hi_res[1] if hi_res is not None else m_flux

    loaded: list[str] = []
    b_res = _compute_stem_envelopes(bass_mono, total_frames, hop)
    if b_res is not None:
        bass_rms = b_res[0]
        loaded.append("bass")
    else:
        bass_rms = _smooth_env(m_rms, alpha=0.22)

    d_res = _compute_stem_envelopes(drums_mono, total_frames, hop)
    if d_res is not None:
        drums_rms, drums_flux = d_res
        loaded.append("drums_agro")
    else:
        drums_rms, drums_flux = m_rms, m_flux

    c_res = _compute_stem_envelopes(cowbell_mono, total_frames, hop)
    if c_res is not None:
        cowbell_rms = c_res[0]
        loaded.append("cowbell_lead")
    else:
        cowbell_rms = m_rms * np.float32(0.8)

    ch_res = _compute_stem_envelopes(choir_mono, total_frames, hop)
    if ch_res is not None:
        choir_rms = ch_res[0]
        loaded.append("dark_choir_synth")
    else:
        choir_rms = _smooth_env(m_rms, alpha=0.08)

    # Wave-varying heavy rain intensity (slow storm-front squalls + stem energy surges)
    squall_lfo = 0.5 + 0.5 * np.sin(
        2.0 * np.pi * t_axis * (0.085 * varispeed_ratio) + 0.4 * np.sin(t_axis * 0.21)
    )
    energy_smooth = _smooth_env(
        0.48 * bass_rms + 0.32 * drums_rms + 0.20 * choir_rms,
        alpha=0.06,
    )
    rain_wave = np.clip(0.38 + 0.34 * squall_lfo + 0.32 * energy_smooth, 0.35, 1.0).astype(
        np.float32
    )

    shots = build_camera_schedule(duration_sec, varispeed_ratio=varispeed_ratio)
    return ThunderAudioData(
        track_name=track_name,
        duration_sec=duration_sec,
        total_frames=total_frames,
        fps=fps,
        bpm=bpm,
        varispeed_ratio=varispeed_ratio,
        rain_rate_scale=rain_scale,
        puddle_rate_scale=puddle_scale,
        lightning_rate_scale=lightning_scale,
        beat_1x=beat_1x,
        beat_2x=beat_2x,
        bar_float=bar_float,
        bass_rms=bass_rms,
        drums_rms=drums_rms,
        drums_flux=drums_flux,
        cowbell_rms=cowbell_rms,
        choir_rms=choir_rms,
        high_flux=high_flux,
        rain_wave=rain_wave,
        shots=shots,
        loaded_stems=tuple(loaded),
    )


# ---------------------------------------------------------------------------
# Procedural Storm Simulation: Multi-Branch Lightning, Rain & Puddle Ripples
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LightningStrike:
    """Single procedural forked lightning discharge with cloud-illumination center."""

    start_sec: float
    duration_sec: float
    origin_x: float      # normalized [0.10..0.90]
    origin_y: float      # normalized [0.06..0.28]
    is_ground: bool      # True = cloud-to-ground, False = cloud-to-cloud sheet arc
    peak_intensity: float
    segments: tuple[tuple[float, float, float, float, int, float], ...]
    # Segment tuple: (x0, y0, x1, y1, depth_level, reveal_t_norm)


def _generate_forked_bolt(  # pylint: disable=too-many-arguments,too-many-locals
    rng: np.random.Generator,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    *,
    is_ground: bool,
) -> tuple[tuple[float, float, float, float, int, float], ...]:
    """Procedurally generate jagged multi-branch lightning segments in normalized [0..1] coords."""
    segs: list[tuple[float, float, float, float, int, float]] = []

    def _subdivide_chain(  # pylint: disable=too-many-arguments,too-many-positional-arguments
        ax: float,
        ay: float,
        bx: float,
        by: float,
        steps: int,
        jitter: float,
        depth: int,
        t_start: float,
        t_end: float,
    ) -> list[tuple[float, float]]:
        pts: list[tuple[float, float]] = [(ax, ay)]
        dx = bx - ax
        dy = by - ay
        length = max(1e-4, math.hypot(dx, dy))
        nx, ny = -dy / length, dx / length
        for i in range(1, steps):
            u = i / float(steps)
            envelope = math.sin(math.pi * u)
            disp = float(rng.uniform(-jitter, jitter)) * envelope
            px = ax + dx * u + nx * disp
            py = ay + dy * u + ny * disp
            pts.append((px, py))
        pts.append((bx, by))
        for i in range(len(pts) - 1):
            u0 = i / float(max(1, len(pts) - 1))
            reveal = t_start + (t_end - t_start) * u0
            segs.append((pts[i][0], pts[i][1], pts[i + 1][0], pts[i + 1][1], depth, reveal))
        return pts

    main_pts = _subdivide_chain(
        x0, y0, x1, y1, steps=11 if is_ground else 9, jitter=0.055, depth=0, t_start=0.0, t_end=0.32
    )
    # 2 to 4 primary forks branching off main trunk
    n_branches = int(rng.integers(2, 5))
    max_b = min(n_branches, len(main_pts) - 4)
    branch_indices = rng.choice(
        np.arange(2, len(main_pts) - 2), size=max_b, replace=False
    )
    for b_idx in sorted(int(v) for v in branch_indices):
        bx0, by0 = main_pts[b_idx]
        side = -1.0 if float(rng.random()) < 0.5 else 1.0
        b_dx = side * float(rng.uniform(0.06, 0.16))
        b_dy = float(rng.uniform(0.08, 0.20)) if is_ground else float(rng.uniform(-0.04, 0.09))
        t_b0 = 0.08 + 0.24 * (b_idx / float(len(main_pts)))
        sub_pts = _subdivide_chain(
            bx0,
            by0,
            float(np.clip(bx0 + b_dx, 0.02, 0.98)),
            float(np.clip(by0 + b_dy, 0.04, 0.62)),
            steps=6,
            jitter=0.028,
            depth=1,
            t_start=t_b0,
            t_end=min(0.55, t_b0 + 0.22),
        )
        # Fine level-2 twig fork
        if len(sub_pts) >= 4:
            tx0, ty0 = sub_pts[2]
            t_dx = side * float(rng.uniform(0.02, 0.07))
            t_dy = float(rng.uniform(0.03, 0.09))
            _subdivide_chain(
                tx0,
                ty0,
                float(np.clip(tx0 + t_dx, 0.02, 0.98)),
                float(np.clip(ty0 + t_dy, 0.04, 0.64)),
                steps=4,
                jitter=0.014,
                depth=2,
                t_start=t_b0 + 0.08,
                t_end=min(0.65, t_b0 + 0.26),
            )
    return tuple(segs)


def simulate_lightning_strikes(  # pylint: disable=too-many-locals
    audio: ThunderAudioData, seed: int = 9101
) -> tuple[LightningStrike, ...]:
    """Precompute audio-triggered lightning strikes with varispeed-scaled propagation/decay."""
    rng = np.random.default_rng(seed)
    strikes: list[LightningStrike] = []
    # Base strike duration stretches inversely with lightning_rate_scale (~0.88x / ~0.78x)
    inv_l = 1.0 / max(0.45, audio.lightning_rate_scale)
    cooldown = MIN_LIGHTNING_COOLDOWN_SEC * max(1.0, inv_l * 0.95)
    last_t = -10.0

    # Combine drums_flux + high_flux + bass surges to locate dramatic hits
    trigger_score = (
        0.55 * audio.drums_flux + 0.28 * audio.high_flux + 0.17 * audio.bass_rms
    )
    thresh = max(0.38, float(np.percentile(trigger_score, 91.0))) if trigger_score.size else 0.5

    for f in range(audio.total_frames):
        t = f / float(audio.fps)
        if (t - last_t) < cooldown:
            continue
        score = float(trigger_score[f])
        # Guarantee occasional dramatic strikes even in quieter half-time tension
        periodic_push = (t - last_t) > (5.2 * inv_l) and score > (thresh * 0.55)
        if score >= thresh or periodic_push:
            is_ground = float(rng.random()) < (0.64 if audio.bass_rms[f] > 0.35 else 0.42)
            ox = float(rng.uniform(0.14, 0.86))
            oy = float(rng.uniform(0.08, 0.26))
            if is_ground:
                ex = float(np.clip(ox + rng.uniform(-0.14, 0.14), 0.08, 0.92))
                ey = 0.56  # Horizon treeline impact
            else:
                dir_x = float(rng.choice([-1.0, 1.0]))
                ex = float(np.clip(ox + dir_x * rng.uniform(0.18, 0.34), 0.06, 0.94))
                ey = float(np.clip(oy + rng.uniform(-0.04, 0.12), 0.08, 0.38))

            base_dur = float(rng.uniform(0.28, 0.44))
            dur = base_dur * inv_l
            peak = float(np.clip(0.48 + 0.24 * score, 0.46, MAX_FLASH_INTENSITY))
            segs = _generate_forked_bolt(rng, ox, oy, ex, ey, is_ground=is_ground)
            strikes.append(
                LightningStrike(
                    start_sec=t,
                    duration_sec=dur,
                    origin_x=ox,
                    origin_y=oy,
                    is_ground=is_ground,
                    peak_intensity=peak,
                    segments=segs,
                )
            )
            last_t = t

    return tuple(strikes)


def lightning_envelope_at(strike: LightningStrike, t_sec: float) -> tuple[float, float]:
    """Return ``(reveal_progress, flash_intensity)`` at timestamp t_sec for a strike."""
    dt = t_sec - strike.start_sec
    if dt < 0.0 or dt > strike.duration_sec:
        return 0.0, 0.0
    u = dt / max(1e-4, strike.duration_sec)
    # Fast leader propagation -> return stroke -> restrike -> smooth cloud glow fade
    reveal = min(1.0, u / 0.28)
    if u < 0.14:
        env = u / 0.14
    elif u < 0.42:
        env = 1.0 - 0.52 * ((u - 0.14) / 0.28)
    elif u < 0.56:
        # Restrike flicker pulse
        env = 0.48 + 0.34 * math.sin(math.pi * ((u - 0.42) / 0.14))
    else:
        env = 0.48 * ((1.0 - (u - 0.56) / 0.44) ** 1.7)
    return reveal, float(np.clip(env * strike.peak_intensity, 0.0, MAX_FLASH_INTENSITY))


# ---------------------------------------------------------------------------
# Precomputed Evening Sky & Layered Volumetric-Style Storm Clouds
# ---------------------------------------------------------------------------


def _build_bayer_evening_sky(w: int, h: int) -> np.ndarray:
    """Build 4x4 Bayer-dithered twilight indigo / bruised-violet / slate evening sky (H, W, 3)."""
    y_norm = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, np.newaxis]
    # Vertical gradient stops: zenith deep indigo -> mid bruised violet -> slate twilight horizon
    c_top = np.array([15.0, 19.0, 36.0], dtype=np.float32)     # #0f1324
    c_mid = np.array([34.0, 30.0, 52.0], dtype=np.float32)     # #221e34 bruised violet
    c_hor = np.array([58.0, 62.0, 76.0], dtype=np.float32)     # #3a3e4c slate twilight
    c_rim = np.array([96.0, 82.0, 74.0], dtype=np.float32)     # faint warm horizon glow

    sky = np.zeros((h, w, 3), dtype=np.float32)
    upper = np.clip(y_norm / 0.52, 0.0, 1.0)
    lower = np.clip((y_norm - 0.52) / 0.48, 0.0, 1.0)
    col_u = c_top * (1.0 - upper) + c_mid * upper
    col_l = c_mid * (1.0 - lower) + c_hor * lower
    grad = np.where(y_norm <= 0.52, col_u, col_l)
    # Faint warm twilight sliver right near horizon (y around 0.50..0.58)
    hor_band = np.exp(-(((y_norm - 0.55) / 0.075) ** 2))
    grad = grad * (1.0 - 0.28 * hor_band) + c_rim * (0.28 * hor_band)
    sky[:] = grad[:, np.newaxis, :]

    # Tile 4x4 Bayer matrix for authentic atmospheric dithering without banding
    bayer_tiled = np.tile(_BAYER_4X4, ((h + 3) // 4, (w + 3) // 4))[:h, :w]
    sky += bayer_tiled[:, :, np.newaxis] * 6.5
    return np.clip(sky, 0.0, 255.0).astype(np.uint8)


@dataclass(frozen=True)
class CloudPuff:  # pylint: disable=too-many-instance-attributes
    """Single sculpted cumulonimbus puff belonging to anvil, mid-deck, or ragged scud layer."""

    layer: int        # 0 = anvil top, 1 = dark mid-deck, 2 = low ragged scud/mammatus base
    base_x: float     # wrap coordinate [0..1.4]
    base_y: float     # vertical screen ratio [0.05..0.50]
    rx: float         # horizontal radius px
    ry: float         # vertical radius px
    speed: float      # horizontal wind drift rate (normalized screens / sec)
    base_rgb: tuple[int, int, int]
    rim_rgb: tuple[int, int, int]
    belly_rgb: tuple[int, int, int]


def _build_cloud_deck(seed: int = 9201) -> tuple[CloudPuff, ...]:
    """Generate multi-layered cumulonimbus storm clouds (anvil, dark mid-deck, low ragged base)."""
    rng = np.random.default_rng(seed)
    puffs: list[CloudPuff] = []

    # Layer 0: Towering distant anvil tops with cold steel-blue / warm twilight upper rim
    for i in range(18):
        bx = (i / 18.0) * 1.45 + float(rng.uniform(-0.04, 0.04))
        by = float(rng.uniform(0.06, 0.22))
        puffs.append(
            CloudPuff(
                layer=0,
                base_x=bx,
                base_y=by,
                rx=float(rng.uniform(52.0, 96.0)),
                ry=float(rng.uniform(22.0, 42.0)),
                speed=float(rng.uniform(0.008, 0.015)),
                base_rgb=(42, 49, 64),
                rim_rgb=(102, 114, 138) if i % 3 != 0 else (118, 102, 98),
                belly_rgb=(28, 33, 44),
            )
        )

    # Layer 1: Dark turbulent mid-deck cumulonimbus banks
    for i in range(28):
        bx = (i / 28.0) * 1.45 + float(rng.uniform(-0.03, 0.03))
        by = float(rng.uniform(0.16, 0.36))
        puffs.append(
            CloudPuff(
                layer=1,
                base_x=bx,
                base_y=by,
                rx=float(rng.uniform(44.0, 84.0)),
                ry=float(rng.uniform(18.0, 34.0)),
                speed=float(rng.uniform(0.018, 0.030)),
                base_rgb=(34, 40, 50),
                rim_rgb=(76, 89, 112),
                belly_rgb=(24, 28, 36),
            )
        )

    # Layer 2: Low ragged scud / mammatus underside racing across the field
    for i in range(24):
        bx = (i / 24.0) * 1.45 + float(rng.uniform(-0.03, 0.03))
        by = float(rng.uniform(0.30, 0.47))
        puffs.append(
            CloudPuff(
                layer=2,
                base_x=bx,
                base_y=by,
                rx=float(rng.uniform(34.0, 68.0)),
                ry=float(rng.uniform(11.0, 22.0)),
                speed=float(rng.uniform(0.034, 0.052)),
                base_rgb=(26, 30, 39),
                rim_rgb=(54, 62, 78),
                belly_rgb=(20, 24, 32),
            )
        )

    return tuple(puffs)


# ---------------------------------------------------------------------------
# Organic Irregular Multi-Lobed Low-Poly Puddle Geometry & Containment
# ---------------------------------------------------------------------------


def point_in_polygon(
    px: float,
    py: float,
    poly: list[tuple[int, int]] | list[tuple[float, float]],
) -> bool:
    """Ray-casting point-in-polygon containment test for an arbitrary shoreline polygon."""
    n = len(poly)
    if n < 3:
        return False
    inside = False
    x1, y1 = float(poly[-1][0]), float(poly[-1][1])
    for x2_raw, y2_raw in poly:
        x2, y2 = float(x2_raw), float(y2_raw)
        if (y1 > py) != (y2 > py):
            x_int = x1 + (py - y1) * (x2 - x1) / (y2 - y1)
            if px < x_int:
                inside = not inside
        x1, y1 = x2, y2
    return inside


def build_irregular_puddle_polygons(  # pylint: disable=too-many-arguments,too-many-locals
    center_x: float,
    center_y: float,
    rx: float,
    ry: float,
    *,
    num_verts: int = 32,
    seed: int = 9401,
) -> dict[str, list[tuple[int, int]]]:
    """Generate deterministic multi-lobed low-poly puddle shoreline & layered bank polygons.

    Uses multi-harmonic radial modulation:
      r(theta) = r0 * [1 + a1*sin(2*theta+phi1) + a2*cos(3*theta+phi2)
                         + a3*sin(5*theta+phi3) + a4*cos(7*theta+phi4)]
    with asymmetric kidney/peninsula skew so the shoreline forms organic coves and jutting
    mud/grass tongues rather than a uniform ellipse.

    Returns dict with keys ``"mud_bank"`` (1.08x-1.14x perturbed), ``"water"`` (1.00x),
    ``"meniscus"`` (0.93x shallow edge), and ``"deep_core"`` (0.83x interior basin).
    """
    n = max(24, min(36, int(num_verts)))
    rng = np.random.default_rng(seed)

    # Multi-harmonic amplitudes & deterministic phase offsets for a natural irregular outline
    a1, a2, a3, a4 = 0.19, 0.14, 0.085, 0.052
    phi1 = float(rng.uniform(0.3, 1.4))
    phi2 = float(rng.uniform(1.1, 2.7))
    phi3 = float(rng.uniform(0.4, 2.9))
    phi4 = float(rng.uniform(0.2, 2.4))

    mud_bank: list[tuple[int, int]] = []
    water: list[tuple[int, int]] = []
    meniscus: list[tuple[int, int]] = []
    deep_core: list[tuple[int, int]] = []

    for i in range(n):
        theta = (i / float(n)) * math.tau
        mod = (
            1.0
            + a1 * math.sin(2.0 * theta + phi1)
            + a2 * math.cos(3.0 * theta + phi2)
            + a3 * math.sin(5.0 * theta + phi3)
            + a4 * math.cos(7.0 * theta + phi4)
        )
        # Asymmetric kidney pinch (cove indentation near upper-right / lower-left)
        pinch = 1.0 - 0.18 * math.exp(-(((theta - 1.15) / 0.42) ** 2))
        peninsula = 1.0 - 0.16 * math.exp(-(((theta - 4.45) / 0.36) ** 2))
        r_mult = float(np.clip(mod * pinch * peninsula, 0.52, 1.32))

        ct = math.cos(theta)
        st = math.sin(theta)
        # Asymmetric aspect skew: wider left lobe, slightly tapered right tail
        skew_x = 1.08 if ct < 0.0 else 0.94
        skew_y = 0.94 if st < 0.0 else 1.06
        dx = ct * rx * r_mult * skew_x
        dy = st * ry * r_mult * skew_y

        # Outer wet-mud bank at 1.08x..1.14x with slight organic vertex perturbation
        mud_scale = float(rng.uniform(1.08, 1.14))
        mud_jit_x = float(rng.uniform(-3.0, 3.0))
        mud_jit_y = float(rng.uniform(-2.0, 2.0))
        mud_bank.append(
            (int(round(center_x + dx * mud_scale + mud_jit_x)),
             int(round(center_y + dy * mud_scale + mud_jit_y)))
        )
        water.append((int(round(center_x + dx)), int(round(center_y + dy))))
        meniscus.append(
            (int(round(center_x + dx * 0.93)), int(round(center_y + dy * 0.93)))
        )
        deep_core.append(
            (int(round(center_x + dx * 0.83)), int(round(center_y + dy * 0.83)))
        )

    return {
        "mud_bank": mud_bank,
        "water": water,
        "meniscus": meniscus,
        "deep_core": deep_core,
    }


# ---------------------------------------------------------------------------
# Main Renderer: High-Altitude Vista & Rain-Lashed Puddle Cutaway
# ---------------------------------------------------------------------------


class ThunderSurgeRenderer:  # pylint: disable=too-many-instance-attributes,too-few-public-methods
    """Flat-shaded 3D/2.5D evening thunderstorm renderer for live preview and MP4 export."""

    def __init__(  # pylint: disable=too-many-locals
        self,
        pygame_mod,
        audio: ThunderAudioData,
        *,
        seed: int = 9301,
    ) -> None:
        self.pg = pygame_mod
        self.audio = audio
        self.w = NATIVE_W
        self.h = NATIVE_H
        self.canvas = pygame_mod.Surface((self.w, self.h))
        self.alpha_layer = pygame_mod.Surface((self.w, self.h), pygame_mod.SRCALPHA)
        self.puddle_fx_layer = pygame_mod.Surface((self.w, self.h), pygame_mod.SRCALPHA)
        self.puddle_mask = pygame_mod.Surface((self.w, self.h), pygame_mod.SRCALPHA)

        self.strikes = simulate_lightning_strikes(audio, seed=seed)
        self.sky_rgb = _build_bayer_evening_sky(self.w, self.h)
        self.clouds = _build_cloud_deck(seed=seed + 10)
        self.last_shot_mode: str = "vista"
        self.last_flash_intensity: float = 0.0
        self.puddle_base_polys = build_irregular_puddle_polygons(
            center_x=self.w * 0.50,
            center_y=self.h * 0.59,
            rx=self.w * 0.37,
            ry=self.h * 0.29,
            num_verts=32,
            seed=seed + 99,
        )

        rng = np.random.default_rng(seed + 20)

        # Distant treeline silhouette along horizon (46 trees: conifers + wind-bent oaks)
        self.trees = []
        for i in range(46):
            tx = -0.25 + (i / 45.0) * 1.50 + float(rng.uniform(-0.012, 0.012))
            height = float(rng.uniform(16.0, 38.0))
            width = float(rng.uniform(10.0, 24.0))
            is_pine = float(rng.random()) < 0.62
            phase = float(rng.uniform(0.0, math.tau))
            self.trees.append((tx, height, width, is_pine, phase))

        # Perspective 3D grass field blades (420 blades sorted far -> near)
        n_blades = 420
        z_vals = np.sort(rng.uniform(2.0, 22.0, size=n_blades))[::-1]
        self.grass_z = z_vals.astype(np.float32)
        self.grass_x = rng.uniform(-16.0, 16.0, size=n_blades).astype(np.float32)
        self.grass_h = rng.uniform(0.65, 1.55, size=n_blades).astype(np.float32)
        self.grass_lean = rng.uniform(0.18, 0.55, size=n_blades).astype(np.float32)
        self.grass_phase = rng.uniform(0.0, math.tau, size=n_blades).astype(np.float32)
        self.grass_shade = rng.uniform(0.76, 1.18, size=n_blades).astype(np.float32)

        # Rain particle pool across 3 depth layers (340 streaks)
        n_rain = 340
        self.rain_x0 = rng.uniform(-0.20, 1.25, size=n_rain).astype(np.float32)
        self.rain_y0 = rng.uniform(0.0, 1.0, size=n_rain).astype(np.float32)
        self.rain_depth = rng.choice([0, 1, 2], size=n_rain, p=[0.35, 0.40, 0.25]).astype(np.int32)
        self.rain_speed = np.where(
            self.rain_depth == 0,
            rng.uniform(0.95, 1.30, size=n_rain),
            np.where(
                self.rain_depth == 1,
                rng.uniform(1.45, 1.95, size=n_rain),
                rng.uniform(2.15, 2.75, size=n_rain),
            ),
        ).astype(np.float32)
        self.rain_len = np.where(
            self.rain_depth == 0,
            rng.uniform(10.0, 16.0, size=n_rain),
            np.where(
                self.rain_depth == 1,
                rng.uniform(18.0, 28.0, size=n_rain),
                rng.uniform(30.0, 44.0, size=n_rain),
            ),
        ).astype(np.float32)

        # Puddle close-up ripple & splash drop seeds (42 persistent cyclic impact rings)
        n_ripples = 42
        self.rip_x = rng.uniform(0.16, 0.84, size=n_ripples).astype(np.float32)
        self.rip_y = rng.uniform(0.32, 0.84, size=n_ripples).astype(np.float32)
        self.rip_phase = rng.uniform(0.0, 1.0, size=n_ripples).astype(np.float32)
        self.rip_rate = rng.uniform(0.65, 1.35, size=n_ripples).astype(np.float32)
        self.rip_max_r = rng.uniform(22.0, 56.0, size=n_ripples).astype(np.float32)

        # Mud/grass bank tufts framing the outer shoreline (strictly outside water polygon)
        self.puddle_tufts = []
        water_poly_ref = self.puddle_base_polys["water"]
        for _ in range(96):
            gx = float(rng.uniform(0.02, 0.98))
            gy = float(rng.uniform(0.04, 0.96))
            if point_in_polygon(gx * self.w, gy * self.h, water_poly_ref):
                continue
            self.puddle_tufts.append(
                (
                    gx,
                    gy,
                    float(rng.uniform(14.0, 32.0)),
                    float(rng.uniform(-0.35, 0.35)),
                )
            )

    def _active_lightning(
        self, t_sec: float
    ) -> tuple[list[tuple[LightningStrike, float, float]], float, float, float]:
        """Return active strikes, combined flash intensity, and strongest strike (ox, oy)."""
        active: list[tuple[LightningStrike, float, float]] = []
        max_flash = 0.0
        best_ox, best_oy = 0.5, 0.20
        for st in self.strikes:
            if st.start_sec <= t_sec <= (st.start_sec + st.duration_sec):
                rev, fl = lightning_envelope_at(st, t_sec)
                if fl > 0.01:
                    active.append((st, rev, fl))
                    if fl > max_flash:
                        max_flash = fl
                        best_ox, best_oy = st.origin_x, st.origin_y
        return active, min(MAX_FLASH_INTENSITY, max_flash), best_ox, best_oy

    def _draw_sky_and_clouds(  # pylint: disable=too-many-arguments,too-many-positional-arguments,too-many-locals
        self,
        t_sec: float,
        pan_x: float,
        zoom: float,
        flash: float,
        flash_ox: float,
        flash_oy: float,
        wind_surge: float,
    ) -> None:
        """Render Bayer-dithered evening sky and 3-layer volumetric-style storm clouds."""
        pg = self.pg
        # Blit precomputed Bayer sky with brief subtle cool lightning sky wash
        if flash > 0.015:
            sky_arr = np.clip(
                self.sky_rgb.astype(np.float32)
                + np.array([38.0, 52.0, 82.0], dtype=np.float32) * (flash * 0.65),
                0.0,
                255.0,
            ).astype(np.uint8)
            pg.surfarray.blit_array(self.canvas, np.transpose(sky_arr, (1, 0, 2)))
        else:
            pg.surfarray.blit_array(self.canvas, np.transpose(self.sky_rgb, (1, 0, 2)))

        # Cloud drift uses rain_rate_scale so clouds also move smoothly slower in slowed modes
        drift_t = t_sec * (0.70 + 0.30 * self.audio.rain_rate_scale) * (1.0 + 0.16 * wind_surge)
        fx_px = flash_ox * self.w
        fy_px = flash_oy * self.h

        for puff in self.clouds:
            # Wrap smoothly across [-0.22..1.22] with camera pan parallax by layer depth
            parallax = 0.28 if puff.layer == 0 else (0.50 if puff.layer == 1 else 0.78)
            raw_x = (puff.base_x + drift_t * puff.speed - pan_x * parallax) % 1.44 - 0.22
            cx = raw_x * self.w
            cy = puff.base_y * self.h * (0.96 + 0.04 * zoom)
            rx = puff.rx * (0.94 + 0.08 * zoom)
            ry = puff.ry * (0.94 + 0.08 * zoom)

            # Subsurface volumetric internal illumination radiating outward from strike origin
            dist = math.hypot(
                (cx - fx_px) / max(1.0, self.w * 0.36),
                (cy - fy_px) / max(1.0, self.h * 0.28),
            )
            subsurface = flash * math.exp(-dist * dist * 1.45)

            def _lit(rgb: tuple[int, int, int], boost: float) -> tuple[int, int, int]:
                r = min(245, int(rgb[0] + boost * 135.0))
                g = min(248, int(rgb[1] + boost * 158.0))
                b = min(255, int(rgb[2] + boost * 208.0))
                return (r, g, b)

            # 1) Upper twilight/electric rim lobe (shifted upward)
            rim_col = _lit(puff.rim_rgb, subsurface * 1.15)
            pg.draw.ellipse(
                self.canvas,
                rim_col,
                pg.Rect(int(cx - rx * 0.92), int(cy - ry * 1.10), int(rx * 1.84), int(ry * 1.45)),
            )
            # 2) Main turbulent cumulonimbus body
            body_col = _lit(puff.base_rgb, subsurface * 0.92)
            pg.draw.ellipse(
                self.canvas,
                body_col,
                pg.Rect(int(cx - rx), int(cy - ry * 0.85), int(rx * 2.0), int(ry * 1.72)),
            )
            # 3) Dark charcoal/slate cloud belly underside (lit dramatically from within on strikes)
            belly_col = _lit(puff.belly_rgb, subsurface * 0.72)
            pg.draw.ellipse(
                self.canvas,
                belly_col,
                pg.Rect(int(cx - rx * 0.94), int(cy - ry * 0.15), int(rx * 1.88), int(ry * 1.18)),
            )

    def _draw_lightning_bolts(  # pylint: disable=too-many-locals
        self,
        active_strikes: list[tuple[LightningStrike, float, float]],
        pan_x: float,
    ) -> None:
        """Render multi-branch jagged lightning bolts with outer atmospheric halo & bright core."""
        if not active_strikes:
            return
        pg = self.pg
        self.alpha_layer.fill((0, 0, 0, 0))
        shift_px = -pan_x * 0.38 * self.w

        for strike, reveal, fl in active_strikes:
            # Soft cloud-scatter glow around discharge origin
            ox_px = int(strike.origin_x * self.w + shift_px)
            oy_px = int(strike.origin_y * self.h)
            glow_r = int(52 + 78 * fl)
            pg.draw.circle(
                self.alpha_layer,
                (157, 184, 232, int(min(130, 145 * fl))),
                (ox_px, oy_px),
                glow_r,
            )
            pg.draw.circle(
                self.alpha_layer,
                (220, 232, 255, int(min(155, 175 * fl))),
                (ox_px, oy_px),
                max(10, glow_r // 2),
            )

            for x0, y0, x1, y1, depth, rev_t in strike.segments:
                if reveal < rev_t:
                    continue
                p0 = (int(x0 * self.w + shift_px), int(y0 * self.h))
                p1 = (int(x1 * self.w + shift_px), int(y1 * self.h))
                w_halo = 7 if depth == 0 else (4 if depth == 1 else 2)
                w_core = 3 if depth == 0 else (2 if depth == 1 else 1)
                a_halo = int(min(180, (190 if depth == 0 else 125) * fl))
                a_core = int(min(255, (255 if depth == 0 else 210) * (0.45 + 0.75 * fl)))
                pg.draw.line(self.alpha_layer, (148, 186, 248, a_halo), p0, p1, w_halo)
                pg.draw.line(self.alpha_layer, (232, 244, 255, a_core), p0, p1, w_core)

        self.canvas.blit(self.alpha_layer, (0, 0))

    def _draw_treeline_and_grass_field(  # pylint: disable=too-many-arguments,too-many-positional-arguments,too-many-locals,too-many-statements
        self,
        t_sec: float,
        pan_x: float,
        zoom: float,
        flash: float,
        wind_1x: float,
        gust_2x: float,
    ) -> None:
        """Render rolling horizon ridge, wind-whipped treeline & 3D perspective grass field."""
        pg = self.pg
        horizon_y = int(self.h * (0.56 - 0.015 * (zoom - 1.0)))

        # 1) Ground plain base gradient from shadowed horizon sage-charcoal to rich dark wet meadow
        ground_h = self.h - horizon_y
        for strip in range(0, ground_h, 4):
            u = strip / float(max(1, ground_h))
            r = int(14 + 14 * u + flash * 26 * (1.0 - 0.4 * u))
            g = int(20 + 22 * u + flash * 34 * (1.0 - 0.4 * u))
            b = int(20 + 18 * u + flash * 46 * (1.0 - 0.4 * u))
            pg.draw.rect(
                self.canvas,
                (min(255, r), min(255, g), min(255, b)),
                pg.Rect(0, horizon_y + strip, self.w, 5),
            )

        # 2) Distant silhouette treeline along horizon swaying & whipping in heavy wind
        tree_dark = (11, 16, 18)
        tree_rim = (
            min(255, int(36 + flash * 120)),
            min(255, int(48 + flash * 145)),
            min(255, int(62 + flash * 175)),
        )
        wind_t = t_sec * (1.85 * self.audio.rain_rate_scale)
        for tx, th, tw, is_pine, ph in self.trees:
            sx = int((tx - pan_x * 0.72) * self.w)
            if sx < -40 or sx > self.w + 40:
                continue
            ridge_dy = int(4.0 * math.sin(tx * 7.5))
            base_y = horizon_y + ridge_dy + 2
            sway = (
                (4.5 + 7.0 * wind_1x) * math.sin(wind_t + ph)
                + (2.5 + 3.5 * gust_2x) * math.sin(wind_t * 2.3 + ph * 1.7)
                + 4.5 * (0.5 + wind_1x)
            )
            h_sc = th * zoom
            w_sc = tw * zoom
            if is_pine:
                tip = (int(sx + sway), int(base_y - h_sc))
                left = (int(sx - w_sc * 0.48), base_y)
                right = (int(sx + w_sc * 0.48), base_y)
                pg.draw.polygon(self.canvas, tree_dark, [tip, left, right])
                if flash > 0.08:
                    pg.draw.line(self.canvas, tree_rim, tip, left, 1)
            else:
                trunk_top = (int(sx + sway * 0.65), int(base_y - h_sc * 0.55))
                trunk_w = max(2, int(w_sc * 0.14))
                pg.draw.line(self.canvas, tree_dark, (sx, base_y), trunk_top, trunk_w)
                canopy_r = int(w_sc * 0.46)
                cx = int(sx + sway)
                cy = int(base_y - h_sc * 0.72)
                pg.draw.circle(self.canvas, tree_dark, (cx, cy), canopy_r)
                pg.draw.circle(
                    self.canvas, tree_dark, (cx - canopy_r // 2, cy + 3), int(canopy_r * 0.72)
                )
                pg.draw.circle(
                    self.canvas, tree_dark, (cx + canopy_r // 2, cy + 4), int(canopy_r * 0.68)
                )
                if flash > 0.08:
                    pg.draw.arc(
                        self.canvas,
                        tree_rim,
                        pg.Rect(cx - canopy_r, cy - canopy_r, canopy_r * 2, canopy_r * 2),
                        0.4,
                        2.5,
                        1,
                    )

        # 3) Perspective 3D wind-blown grass field (multi-segment curved blades)
        focal = 290.0 * zoom
        cam_x = pan_x * 6.5
        cam_y = 2.45
        wave_speed = t_sec * (3.1 * self.audio.rain_rate_scale)

        for i in range(self.grass_z.size):
            z = float(self.grass_z[i])
            wx = float(self.grass_x[i]) - cam_x
            inv_z = focal / z
            bx = int(self.w * 0.5 + wx * inv_z)
            if bx < -28 or bx > self.w + 28:
                continue
            by = int(horizon_y + (cam_y * inv_z) * 0.56)
            if by < horizon_y - 2 or by > self.h + 24:
                continue

            # Traveling gust wave sweeping across field + 2x transient ripple flutter
            gust_wave = math.sin(wx * 0.42 + z * 0.25 - wave_speed + float(self.grass_phase[i]))
            fine_ripple = math.sin(wx * 1.15 - wave_speed * 2.1 + float(self.grass_phase[i]) * 2.0)
            bend = (
                float(self.grass_lean[i])
                + (0.35 + 0.55 * wind_1x) * (0.55 + 0.45 * gust_wave)
                + (0.14 + 0.24 * gust_2x) * fine_ripple
            )
            blade_px = float(self.grass_h[i]) * inv_z * 0.34
            mid_x = int(bx + bend * blade_px * 0.48)
            mid_y = int(by - blade_px * 0.54)
            tip_x = int(bx + bend * blade_px * 1.18)
            tip_y = int(by - blade_px * (0.86 - min(0.32, abs(bend) * 0.14)))

            depth_fade = float(np.clip(1.0 - (z - 2.0) / 22.0, 0.22, 1.0))
            sh = float(self.grass_shade[i]) * depth_fade
            spec = flash * (0.55 + 0.45 * max(0.0, gust_wave))
            col_base = (
                min(255, int(18 * sh + 48 * spec)),
                min(255, int(38 * sh + 72 * spec)),
                min(255, int(24 * sh + 86 * spec)),
            )
            col_tip = (
                min(255, int(30 * sh + 92 * spec)),
                min(255, int(62 * sh + 124 * spec)),
                min(255, int(38 * sh + 148 * spec)),
            )
            thick = 2 if z < 6.5 else 1
            pg.draw.line(self.canvas, col_base, (bx, by), (mid_x, mid_y), thick)
            pg.draw.line(self.canvas, col_tip, (mid_x, mid_y), (tip_x, tip_y), 1)

    def _draw_high_contrast_rain(  # pylint: disable=too-many-arguments,too-many-locals
        self,
        t_sec: float,
        rain_wave: float,
        wind_1x: float,
        flash: float,
        *,
        steep_angle: bool = False,
    ) -> None:
        """Render wave-varying wind-driven rain with dual-layer high-contrast outline."""
        pg = self.pg
        self.alpha_layer.fill((0, 0, 0, 0))
        active_count = int(self.rain_x0.size * float(np.clip(rain_wave, 0.35, 1.0)))
        # Proportional varispeed rain velocity scaling (1.0x / 0.85x / 0.72x)
        v_scale = self.audio.rain_rate_scale
        slant_ratio = 0.18 if steep_angle else (0.34 + 0.24 * wind_1x)

        rim_alpha_base = int(min(225, 128 + 68 * rain_wave + 48 * flash))
        core_alpha_base = int(min(248, 172 + 56 * rain_wave + 36 * flash))

        for i in range(active_count):
            depth = int(self.rain_depth[i])
            vy = float(self.rain_speed[i]) * v_scale
            vx = vy * slant_ratio
            y_norm = (float(self.rain_y0[i]) + t_sec * vy) % 1.18 - 0.09
            x_norm = (float(self.rain_x0[i]) + t_sec * vx) % 1.30 - 0.15

            x1 = int(x_norm * self.w)
            y1 = int(y_norm * self.h)
            streak_len = (
                float(self.rain_len[i])
                * (0.78 + 0.34 * rain_wave)
                * (0.65 + 0.35 * v_scale)
            )
            dx = int(streak_len * slant_ratio)
            dy = int(streak_len)
            x0 = x1 - dx
            y0 = y1 - dy

            depth_alpha = 0.62 if depth == 0 else (0.84 if depth == 1 else 1.0)
            a_rim = int(min(235, rim_alpha_base * depth_alpha))
            a_core = int(min(255, core_alpha_base * depth_alpha))

            # Dual-layer high-visibility stroke:
            # 1) Bright pale rim outline (#eaf4ff) offset by +1 px so streaks pop off dark clouds
            rim_col = (RAIN_RIM_RGB[0], RAIN_RIM_RGB[1], RAIN_RIM_RGB[2], a_rim)
            core_col = (RAIN_CORE_RGB[0], RAIN_CORE_RGB[1], RAIN_CORE_RGB[2], a_core)
            if depth == 2:
                pg.draw.line(self.alpha_layer, rim_col, (x0 - 1, y0), (x1 - 1, y1), 1)
                pg.draw.line(self.alpha_layer, rim_col, (x0 + 1, y0), (x1 + 1, y1), 1)
                pg.draw.line(self.alpha_layer, core_col, (x0, y0), (x1, y1), 2)
            else:
                pg.draw.line(self.alpha_layer, rim_col, (x0 + 1, y0), (x1 + 1, y1), 1)
                pg.draw.line(self.alpha_layer, core_col, (x0, y0), (x1, y1), 1)

        self.canvas.blit(self.alpha_layer, (0, 0))

    def _render_puddle_cutaway(  # pylint: disable=too-many-arguments,too-many-positional-arguments,too-many-locals,too-many-statements
        self,
        t_sec: float,
        shot: ShotWindow,
        rain_wave: float,
        wind_1x: float,
        gust_2x: float,
        flash: float,
    ) -> None:
        """Render moody close-up cutaway looking down at an irregular low-poly rain puddle."""
        pg = self.pg
        # 1) Dark rain-soaked mud & wet earth backdrop
        mud_r = int(17 + flash * 22)
        mud_g = int(19 + flash * 26)
        mud_b = int(20 + flash * 34)
        self.canvas.fill((mud_r, mud_g, mud_b))

        # Subtle slow downward camera drift during the puddle cutaway
        local_t = t_sec - shot.start_sec
        drift_x = int(math.sin(local_t * 0.45 + shot.seed) * 10.0)
        drift_y = int(math.cos(local_t * 0.35 + shot.seed) * 6.0)

        def _shift(poly: list[tuple[int, int]]) -> list[tuple[int, int]]:
            return [(px + drift_x, py + drift_y) for px, py in poly]

        mud_poly = _shift(self.puddle_base_polys["mud_bank"])
        water_poly = _shift(self.puddle_base_polys["water"])
        meniscus_poly = _shift(self.puddle_base_polys["meniscus"])
        core_poly = _shift(self.puddle_base_polys["deep_core"])

        # 2) Layered organic low-poly shoreline:
        #    (a) Outer wet-mud/grass bank polygon with triangulated directional facet bevels
        rim_mud = (28 + int(flash * 26), 30 + int(flash * 30), 31 + int(flash * 40))
        pg.draw.polygon(self.canvas, rim_mud, mud_poly)
        n_v = len(water_poly)
        for idx in range(n_v):
            nxt = (idx + 1) % n_v
            quad = [mud_poly[idx], mud_poly[nxt], water_poly[nxt], water_poly[idx]]
            # Subtle low-poly directional facet shading along rim slope
            shade = 0.82 + 0.34 * math.sin((idx / float(n_v)) * math.tau + 0.8)
            f_col = (
                min(255, int((25 + flash * 28) * shade)),
                min(255, int((28 + flash * 32) * shade)),
                min(255, int((30 + flash * 42) * shade)),
            )
            pg.draw.polygon(self.canvas, f_col, quad)

        #    (b) Shallow shoreline water edge (wet soil visible slightly beneath water)
        shallow_col = (
            min(255, int(23 + flash * 40)),
            min(255, int(27 + flash * 50)),
            min(255, int(33 + flash * 74)),
        )
        pg.draw.polygon(self.canvas, shallow_col, water_poly)

        #    (c) Inner meniscus band (0.93x scale) transitioning into dark cloud-reflecting core
        meniscus_col = (
            min(255, int(20 + flash * 52)),
            min(255, int(25 + flash * 66)),
            min(255, int(36 + flash * 96)),
        )
        pg.draw.polygon(self.canvas, meniscus_col, meniscus_poly)

        core_col = (
            min(255, int(17 + flash * 62)),
            min(255, int(23 + flash * 78)),
            min(255, int(36 + flash * 114)),
        )
        pg.draw.polygon(self.canvas, core_col, core_poly)
        # Subtle bright wet shoreline lip highlight
        lip_col = (
            min(255, int(56 + flash * 96)),
            min(255, int(68 + flash * 112)),
            min(255, int(86 + flash * 138)),
        )
        pg.draw.polygon(self.canvas, lip_col, water_poly, 1)

        # 3) Clipped reflections & concentric ripples (masked strictly to water_poly!)
        self.puddle_fx_layer.fill((0, 0, 0, 0))
        self.puddle_mask.fill((0, 0, 0, 0))
        pg.draw.polygon(self.puddle_mask, (255, 255, 255, 255), water_poly)

        # Mirrored storm-cloud reflection bands shimmering inside the irregular puddle
        cloud_refl_shift = t_sec * 16.0 * self.audio.puddle_rate_scale
        for k in range(7):
            rx = int(110 + ((k * 73 + cloud_refl_shift) % 270) + drift_x * 0.5)
            ry = int(130 + (k % 4) * 44 + drift_y * 0.5)
            rw = 86 + (k % 3) * 28
            rh = 22 + (k % 2) * 12
            refl_col = (
                min(255, int(44 + flash * 120)),
                min(255, int(52 + flash * 138)),
                min(255, int(72 + flash * 168)),
                int(min(185, 68 + 85 * flash)),
            )
            pg.draw.ellipse(
                self.puddle_fx_layer, refl_col, pg.Rect(rx - rw // 2, ry - rh // 2, rw, rh)
            )

        # Expanding concentric ripple rings strictly clipped to water_poly
        p_scale = self.audio.puddle_rate_scale
        rip_frac = float(np.clip(0.55 + 0.45 * rain_wave + 0.15 * gust_2x, 0.5, 1.0))
        n_active_rip = int(self.rip_x.size * rip_frac)
        splash_impacts: list[tuple[int, int, float]] = []

        for i in range(n_active_rip):
            age = (float(self.rip_phase[i]) + t_sec * float(self.rip_rate[i]) * p_scale) % 1.0
            cx = int(self.rip_x[i] * self.w + drift_x * 0.7)
            cy = int(self.rip_y[i] * self.h + drift_y * 0.7)
            if not point_in_polygon(cx, cy, water_poly):
                continue

            max_r = float(self.rip_max_r[i]) * (0.80 + 0.35 * rain_wave)
            rad_x = max(3, int(age * max_r))
            rad_y = max(2, int(rad_x * 0.42))
            fade = (1.0 - age) ** 1.45
            a_ring = int(min(240, (175 + 65 * flash) * fade))
            if a_ring > 8:
                ring_col = (
                    min(255, int(186 + 65 * flash)),
                    min(255, int(208 + 45 * flash)),
                    min(255, int(236 + 19 * flash)),
                    a_ring,
                )
                pg.draw.ellipse(
                    self.puddle_fx_layer,
                    ring_col,
                    pg.Rect(cx - rad_x, cy - rad_y, rad_x * 2, rad_y * 2),
                    1,
                )
                if rad_x > 10:
                    r2x = int(rad_x * 0.62)
                    r2y = max(2, int(r2x * 0.42))
                    pg.draw.ellipse(
                        self.puddle_fx_layer,
                        (212, 228, 248, int(a_ring * 0.65)),
                        pg.Rect(cx - r2x, cy - r2y, r2x * 2, r2y * 2),
                        1,
                    )
            if age < 0.18:
                splash_impacts.append((cx, cy, age / 0.18))

        # Apply pixel-exact irregular shoreline mask to all reflections & ripple rings
        self.puddle_fx_layer.blit(self.puddle_mask, (0, 0), special_flags=pg.BLEND_RGBA_MULT)
        self.canvas.blit(self.puddle_fx_layer, (0, 0))

        # Draw crisp vertical splash crowns leaping upward from water impacts
        self.alpha_layer.fill((0, 0, 0, 0))
        for cx, cy, crown_u in splash_impacts:
            crown_h = int(math.sin(math.pi * crown_u) * (10.0 + 7.0 * rain_wave))
            crown_a = int(225 * (1.0 - crown_u))
            c_col = (RAIN_RIM_RGB[0], RAIN_RIM_RGB[1], RAIN_RIM_RGB[2], crown_a)
            for ang_s in (-1.0, -0.4, 0.4, 1.0):
                sx = cx + int(ang_s * (3.0 + 8.0 * crown_u))
                sy = cy - int(crown_h * (1.0 - 0.25 * abs(ang_s)))
                pg.draw.line(self.alpha_layer, c_col, (cx, cy), (sx, sy), 1)
        self.canvas.blit(self.alpha_layer, (0, 0))

        # 4) Wet bent grass tufts around the outer mud perimeter (never inside water)
        sway_base = math.sin(t_sec * 2.6 * p_scale) * (6.0 + 8.0 * wind_1x)
        for gx, gy, gh, g_ang in self.puddle_tufts:
            bx = int(gx * self.w + drift_x * 0.85)
            by = int(gy * self.h + drift_y * 0.85)
            if point_in_polygon(bx, by, water_poly):
                continue
            tx = int(bx + g_ang * gh + sway_base * 0.55)
            ty = int(by + gh * 0.55)
            g_col = (
                min(255, int(16 + flash * 34)),
                min(255, int(34 + flash * 50)),
                min(255, int(22 + flash * 62)),
            )
            pg.draw.line(self.canvas, g_col, (bx, by), (tx, ty), 2)

        # 5) Steep bright-outlined heavy rain streaks plunging into the puddle
        self._draw_high_contrast_rain(t_sec, rain_wave, wind_1x, flash, steep_angle=True)

    def render_frame(self, frame_idx: int):
        """Render one deterministic 480x360 frame for frame_idx."""
        fi = max(0, min(self.audio.total_frames - 1, int(frame_idx)))
        t_sec = fi / float(self.audio.fps)
        shot = shot_at_time(self.audio.shots, t_sec)
        self.last_shot_mode = shot.mode

        # Multi-rate 1x (heavy structural wind/cloud mass) & 2x (rapid gust ripples/flicker)
        wind_1x = float(
            np.clip(
                0.55 * self.audio.bass_rms[fi]
                + 0.25 * self.audio.choir_rms[fi]
                + 0.20 * (0.5 + 0.5 * math.sin(self.audio.beat_1x[fi] * math.pi * 0.5)),
                0.0,
                1.0,
            )
        )
        gust_2x = float(
            np.clip(
                0.60 * self.audio.high_flux[fi]
                + 0.25 * self.audio.drums_flux[fi]
                + 0.15 * (0.5 + 0.5 * math.sin(self.audio.beat_2x[fi] * math.pi)),
                0.0,
                1.0,
            )
        )
        rain_wave = float(self.audio.rain_wave[fi])

        active_strikes, flash, flash_ox, flash_oy = self._active_lightning(t_sec)
        self.last_flash_intensity = flash

        if shot.mode == "puddle":
            self._render_puddle_cutaway(t_sec, shot, rain_wave, wind_1x, gust_2x, flash)
            return self.canvas

        # Slow cinematic camera pan & gentle zoom across the high-altitude vista
        pan_x = 0.16 * math.sin(t_sec * 0.055 * self.audio.varispeed_ratio)
        zoom = 1.04 + 0.08 * math.sin(t_sec * 0.042 * self.audio.varispeed_ratio + 0.6)

        self._draw_sky_and_clouds(t_sec, pan_x, zoom, flash, flash_ox, flash_oy, wind_1x)
        self._draw_lightning_bolts(active_strikes, pan_x)
        self._draw_treeline_and_grass_field(t_sec, pan_x, zoom, flash, wind_1x, gust_2x)
        self._draw_high_contrast_rain(t_sec, rain_wave, wind_1x, flash, steep_angle=False)
        return self.canvas


# ---------------------------------------------------------------------------
# Audio Pipeline Loader, Live Preview & Headless MP4 Export
# ---------------------------------------------------------------------------


def _load_optional_stem_mono(track_name: str, stem_name: str) -> np.ndarray | None:
    p = track_stem_ogg(track_name, stem_name)
    if not p.exists():
        return None
    _, mono, _ = load_audio_stereo_and_mono(p, sample_rate=SAMPLE_RATE)
    return mono


def _load_pipeline(pygame_mod, track_name: str, fps: int):
    audio_path = track_master_ogg(track_name)
    if not audio_path.exists():
        raise FileNotFoundError(
            f"Missing master audio {audio_path}. "
            f"Run `python3 main.py --track {track_name} --render --stems` first."
        )
    stereo, mono, sr = load_audio_stereo_and_mono(audio_path, sample_rate=SAMPLE_RATE)
    map_path = track_map_path(track_name)
    arr_map = json.loads(map_path.read_text(encoding="utf-8")) if map_path.exists() else None

    lead_m = _load_optional_stem_mono(track_name, "lead_melody")
    cb_m = _load_optional_stem_mono(track_name, "cowbell_lead")
    if lead_m is not None and cb_m is not None:
        n_min = min(lead_m.shape[0], cb_m.shape[0])
        merged_lead = (lead_m[:n_min] + cb_m[:n_min]).astype(np.float32)
    else:
        merged_lead = lead_m if lead_m is not None else cb_m

    audio = extract_thunder_audio_data(
        mono,
        sr,
        arr_map,
        track_name=track_name,
        fps=fps,
        bass_mono=_load_optional_stem_mono(track_name, "bass"),
        drums_mono=_load_optional_stem_mono(track_name, "drums_agro"),
        cowbell_mono=merged_lead,
        choir_mono=_load_optional_stem_mono(track_name, "dark_choir_synth"),
    )
    return ThunderSurgeRenderer(pygame_mod, audio), stereo, sr, audio_path


def run_visualizer(track_name: str = TRACK_ID) -> int:  # pylint: disable=too-many-locals
    """Launch the 960x720 (60 FPS) live thunderstorm preview synced to master.ogg."""
    import pygame  # pylint: disable=import-outside-toplevel

    from player import Deck  # pylint: disable=import-outside-toplevel

    try:
        pygame.mixer.pre_init(SAMPLE_RATE, -16, 2, 1024)
        pygame.init()
        renderer, stereo, sr, _ = _load_pipeline(pygame, track_name, fps=PREVIEW_FPS)
    except FileNotFoundError as exc:
        print(exc)
        return 1

    screen = pygame.display.set_mode((PREVIEW_W, PREVIEW_H))
    pygame.display.set_caption(f"Thunder Surge — Evening Thunderstorm ({track_name})")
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
                    deck.seek_seconds(max(0.0, deck.current_sample() / float(sr) - 5.0))
                elif event.key == pygame.K_RIGHT:
                    deck.seek_seconds(
                        min(
                            renderer.audio.duration_sec - 0.1,
                            deck.current_sample() / float(sr) + 5.0,
                        )
                    )
        cur = deck.current_sample()
        if deck.playing and cur >= deck.total:
            deck.pause()
            deck.pos = 0
        idx = min(renderer.audio.total_frames - 1, int((cur / float(sr)) * PREVIEW_FPS))
        pygame.transform.scale(renderer.render_frame(idx), (PREVIEW_W, PREVIEW_H), screen)
        pygame.display.flip()
        clock.tick(PREVIEW_FPS)
    deck.pause()
    pygame.quit()
    return 0


def export_video(  # pylint: disable=too-many-locals
    track_name: str = TRACK_ID,
    output_path: Path | None = None,
    max_duration: float | None = None,
) -> int:
    """Deterministically render 1280x960 @ 30 FPS frames and pipe them into an ffmpeg MP4."""
    if shutil.which("ffmpeg") is None:
        print("Error: ffmpeg is not installed or not found on PATH.")
        return 1
    if "DISPLAY" not in os.environ and "SDL_VIDEODRIVER" not in os.environ:
        os.environ["SDL_VIDEODRIVER"] = "dummy"
    os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
    import pygame  # pylint: disable=import-outside-toplevel

    pygame.init()
    try:
        renderer, _, _, audio_path = _load_pipeline(pygame, track_name, fps=FPS)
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
        "ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-vcodec", "rawvideo",
        "-pix_fmt", "rgb24", "-s", f"{EXPORT_W}x{EXPORT_H}", "-r", str(FPS), "-i", "-",
        "-i", str(audio_path), "-c:v", "libx264", "-preset", "medium", "-crf", "16",
        "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "320k", "-shortest",
        "-movflags", "+faststart", str(mp4_path),
    ]
    print(
        f"Exporting {mp4_path} ({EXPORT_W}x{EXPORT_H} @ {FPS} FPS, {total_frames} frames / "
        f"{format_timestamp(total_frames / float(FPS))})..."
    )
    scaled = pygame.Surface((EXPORT_W, EXPORT_H))
    t_start = time.monotonic()
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
        assert proc.stdin is not None
        try:
            for fi in range(total_frames):
                pygame.transform.scale(renderer.render_frame(fi), (EXPORT_W, EXPORT_H), scaled)
                proc.stdin.write(pygame.image.tobytes(scaled, "RGB"))
                if fi % 30 == 0 or fi == total_frames - 1:
                    done = fi + 1
                    rate = done / max(0.001, time.monotonic() - t_start)
                    eta = (total_frames - done) / max(0.1, rate)
                    filled = int(28 * done / float(total_frames))
                    pct = 100.0 * done / total_frames
                    sys.stdout.write(
                        f"\r  [{'#' * filled}{'-' * (28 - filled)}] {pct:5.1f}%  "
                        f"{done:5d}/{total_frames}  {rate:5.1f} fps  ETA {int(eta):4d}s "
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
    print(
        f"Wrote video: {mp4_path} ({mp4_path.stat().st_size / 1048576.0:.1f} MB) "
        f"in {time.monotonic() - t_start:.1f}s"
    )
    return 0


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="3D/2.5D evening thunderstorm visualizer & MP4 exporter for Thunder Surge."
    )
    parser.add_argument("--track", default=TRACK_ID, help=f"Track name (default: {TRACK_ID})")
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
    """CLI entrypoint when running visualizer_thunder_surge.py directly."""
    args = _parse_args(argv)
    if args.export_video:
        return export_video(track_name=args.track, max_duration=args.duration)
    return run_visualizer(track_name=args.track)


if __name__ == "__main__":
    sys.exit(main())
