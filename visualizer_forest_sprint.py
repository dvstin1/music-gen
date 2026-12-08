#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright 2026 Dustin Massop
"""2D Parallax Forest Pixel-Art Visualizer & MP4 Exporter for Forest Sprint.

Renders crisp native 320x240 procedural pixel art (zero external assets) upscaled with
nearest-neighbor scaling to 960x720 (3x) for live preview and 1280x960 (4x) @ 30 FPS for
deterministic headless MP4 export muxed directly against master.ogg via ffmpeg.
"""
# pylint: disable=too-many-lines,too-many-locals,too-many-statements,too-many-branches,too-many-arguments,too-many-positional-arguments,too-many-instance-attributes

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

# Native 16-bit pixel-art canvas & integer nearest-neighbor upscale resolutions
NATIVE_W: int = 320
NATIVE_H: int = 240
PREVIEW_W: int = 960   # 3x exact integer nearest-neighbor
PREVIEW_H: int = 720
PREVIEW_FPS: int = 60
EXPORT_W: int = 1280   # 4x exact integer nearest-neighbor
EXPORT_H: int = 960
EXPORT_FPS: int = 30

# Exact 7-layer parallax speed multipliers
PARALLAX_CLOUD_SPEED: float = 0.12
PARALLAX_MOUNTAIN_SPEED: float = 0.06
PARALLAX_FAR_FOREST_SPEED: float = 0.22
PARALLAX_MID_FOREST_SPEED: float = PARALLAX_FAR_FOREST_SPEED  # backward-compatible alias
PARALLAX_MID_FAR_TREE_SPEED: float = 0.45
PARALLAX_FORE_TREE_SPEED: float = 0.85
PARALLAX_PATH_SPEED: float = 1.00
PARALLAX_NEAR_TREE_SPEED: float = 1.35

# Wide-spaced tile widths & descriptors for mid-far lone trees and near-camera framing trees
MID_FAR_TILE_W: int = 680     # 3 lone trees (220-235 px spacing, strictly within 190-260 px)
NEAR_TREE_TILE_W: int = 600   # 2 framing trees (292-308 px spacing, strictly within 260-340 px)

# Sparse mid-far lone tree specs: (x_pos, trunk_w, crown_top_y, crown_rad, kind)
MID_FAR_LONE_TREES: tuple[tuple[int, int, int, int, str], ...] = (
    (70, 7, 98, 20, "deciduous"),
    (290, 6, 112, 17, "pine"),
    (515, 8, 103, 22, "deciduous"),
)

# Near-camera framing tree specs: (x_pos, trunk_w) anchored at bottom edge (y = 240)
NEAR_CAMERA_TREES: tuple[tuple[int, int], ...] = (
    (84, 24),
    (392, 28),
)

# Per-layer depth-scaled pixel bird dimensions: (width, height) in native 320x240 space
BIRD_MID_FAR_SIZE: tuple[int, int] = (3, 2)
BIRD_TRAILSIDE_SIZE: tuple[int, int] = (5, 3)
BIRD_NEAR_SIZE: tuple[int, int] = (7, 4)

# Character & ground baseline in native 320x240 coordinates
CHARACTER_W: int = 16
CHARACTER_H: int = 24
CHARACTER_X: int = 84
NUM_CHAR_FRAMES: int = 6
STRIDE_CYCLE_PX: float = 28.0  # horizontal ground scroll pixels per full 6-frame stride cycle
PATH_TOP_Y: int = 192
PATH_GROUND_Y: int = 207

# Breakdown bars (1-based inclusive) for relaxed 3-stage stroll & sunlit clearing palette
BREAKDOWN_START_BAR: int = 33
BREAKDOWN_END_BAR: int = 56

# Falling canopy leaf density & pool cap (80% reduced: 0.20x spawn rate, max 5 active leaves)
LEAF_SPAWN_SCALE: float = 0.20
MAX_ACTIVE_LEAVES: int = 5


# ---------------------------------------------------------------------------
# Section Palettes (Smooth Crossfades Across 6 Stages)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ForestPalette:
    """Crisp 16-bit pixel-art palette per track stage."""

    sky_top: tuple[int, int, int]
    sky_mid: tuple[int, int, int]
    sky_horizon: tuple[int, int, int]
    sun_core: tuple[int, int, int]
    sun_glow: tuple[int, int, int]
    cloud_hi: tuple[int, int, int]
    cloud_sh: tuple[int, int, int]
    mtn_far: tuple[int, int, int]
    mtn_hi: tuple[int, int, int]
    mid_tree_dark: tuple[int, int, int]
    mid_tree_hi: tuple[int, int, int]
    canopy_tint: tuple[int, int, int]


STAGE_PALETTES: tuple[ForestPalette, ...] = (
    # Stage 1: Trailhead Sprint (fresh morning emerald & crisp azure sky)
    ForestPalette(
        sky_top=(46, 114, 206),
        sky_mid=(92, 174, 236),
        sky_horizon=(188, 232, 244),
        sun_core=(255, 248, 196),
        sun_glow=(255, 224, 138),
        cloud_hi=(246, 250, 255),
        cloud_sh=(182, 208, 232),
        mtn_far=(74, 116, 152),
        mtn_hi=(128, 168, 198),
        mid_tree_dark=(30, 86, 62),
        mid_tree_hi=(52, 132, 82),
        canopy_tint=(255, 255, 255),
    ),
    # Stage 2: Canopy Counterpoint (vibrant sunlit midday forest)
    ForestPalette(
        sky_top=(38, 128, 218),
        sky_mid=(84, 188, 242),
        sky_horizon=(196, 240, 224),
        sun_core=(255, 252, 206),
        sun_glow=(255, 230, 144),
        cloud_hi=(250, 252, 255),
        cloud_sh=(178, 212, 230),
        mtn_far=(64, 118, 142),
        mtn_hi=(116, 174, 188),
        mid_tree_dark=(26, 94, 58),
        mid_tree_hi=(58, 148, 84),
        canopy_tint=(255, 255, 248),
    ),
    # Stage 3A: Breakdown — Minimal Playful Core (warm golden-amber sunlit glade)
    ForestPalette(
        sky_top=(68, 132, 196),
        sky_mid=(146, 198, 216),
        sky_horizon=(248, 232, 174),
        sun_core=(255, 252, 218),
        sun_glow=(255, 214, 122),
        cloud_hi=(255, 246, 224),
        cloud_sh=(214, 196, 174),
        mtn_far=(88, 112, 138),
        mtn_hi=(158, 172, 182),
        mid_tree_dark=(42, 92, 54),
        mid_tree_hi=(96, 154, 76),
        canopy_tint=(255, 244, 218),
    ),
    # Stage 3B: Breakdown — Counterpoint & Bass Lift (warm glowing sunlit canopy)
    ForestPalette(
        sky_top=(58, 126, 204),
        sky_mid=(124, 192, 228),
        sky_horizon=(236, 236, 196),
        sun_core=(255, 250, 210),
        sun_glow=(255, 216, 126),
        cloud_hi=(252, 248, 236),
        cloud_sh=(198, 202, 204),
        mtn_far=(78, 110, 144),
        mtn_hi=(146, 170, 190),
        mid_tree_dark=(36, 90, 56),
        mid_tree_hi=(78, 150, 82),
        canopy_tint=(255, 248, 232),
    ),
    # Stage 3C: Breakdown — Rising Build & Drum Roll (bright heroic high-contrast afternoon)
    ForestPalette(
        sky_top=(42, 118, 214),
        sky_mid=(98, 182, 244),
        sky_horizon=(218, 238, 232),
        sun_core=(255, 248, 194),
        sun_glow=(255, 216, 128),
        cloud_hi=(250, 252, 255),
        cloud_sh=(176, 206, 232),
        mtn_far=(70, 108, 148),
        mtn_hi=(132, 168, 198),
        mid_tree_dark=(28, 88, 60),
        mid_tree_hi=(60, 146, 86),
        canopy_tint=(255, 255, 250),
    ),
    # Stage 4: Summit Overdrive & Cadence (triumphant golden-hour ridge glow)
    ForestPalette(
        sky_top=(54, 88, 172),
        sky_mid=(146, 144, 204),
        sky_horizon=(252, 206, 142),
        sun_core=(255, 248, 198),
        sun_glow=(255, 186, 104),
        cloud_hi=(255, 234, 204),
        cloud_sh=(196, 154, 164),
        mtn_far=(76, 82, 132),
        mtn_hi=(158, 134, 154),
        mid_tree_dark=(34, 72, 56),
        mid_tree_hi=(86, 134, 74),
        canopy_tint=(255, 236, 210),
    ),
)


def _lerp_rgb(
    col_a: tuple[int, int, int],
    col_b: tuple[int, int, int],
    frac: float,
) -> tuple[int, int, int]:
    """Interpolate two RGB colors cleanly."""
    k = max(0.0, min(1.0, float(frac)))
    return (
        int(round(col_a[0] * (1.0 - k) + col_b[0] * k)),
        int(round(col_a[1] * (1.0 - k) + col_b[1] * k)),
        int(round(col_a[2] * (1.0 - k) + col_b[2] * k)),
    )


def _blend_palette(pal_a: ForestPalette, pal_b: ForestPalette, frac: float) -> ForestPalette:
    """Smoothly blend two ForestPalette instances."""
    return ForestPalette(
        sky_top=_lerp_rgb(pal_a.sky_top, pal_b.sky_top, frac),
        sky_mid=_lerp_rgb(pal_a.sky_mid, pal_b.sky_mid, frac),
        sky_horizon=_lerp_rgb(pal_a.sky_horizon, pal_b.sky_horizon, frac),
        sun_core=_lerp_rgb(pal_a.sun_core, pal_b.sun_core, frac),
        sun_glow=_lerp_rgb(pal_a.sun_glow, pal_b.sun_glow, frac),
        cloud_hi=_lerp_rgb(pal_a.cloud_hi, pal_b.cloud_hi, frac),
        cloud_sh=_lerp_rgb(pal_a.cloud_sh, pal_b.cloud_sh, frac),
        mtn_far=_lerp_rgb(pal_a.mtn_far, pal_b.mtn_far, frac),
        mtn_hi=_lerp_rgb(pal_a.mtn_hi, pal_b.mtn_hi, frac),
        mid_tree_dark=_lerp_rgb(pal_a.mid_tree_dark, pal_b.mid_tree_dark, frac),
        mid_tree_hi=_lerp_rgb(pal_a.mid_tree_hi, pal_b.mid_tree_hi, frac),
        canopy_tint=_lerp_rgb(pal_a.canopy_tint, pal_b.canopy_tint, frac),
    )


# ---------------------------------------------------------------------------
# Multi-Rate (1x/2x) Audio Feature Extraction & Stem Reader
# ---------------------------------------------------------------------------


@dataclass
class ForestAudioData:  # pylint: disable=too-many-instance-attributes
    """Precomputed multi-rate (1x/2x) audio envelopes & timeline metadata for Forest Sprint."""

    duration_sec: float
    fps: int
    total_frames: int
    bpm: float
    title_display: str
    subtitle_display: str
    loaded_stems: tuple[str, ...]
    bass_rms: np.ndarray            # 1x bass / triangle weight [0..1]
    drums_transient: np.ndarray     # snare/drum startle transient spikes [0..1]
    lead_transient: np.ndarray      # lead_pulse melodic accent spikes [0..1]
    arp_air: np.ndarray             # chip_arp_sparkle / high-band air energy [0..1]
    beat_phase_1x: np.ndarray       # 1x beat cycle phase [0..1)
    beat_phase_2x: np.ndarray       # 2x double-time phase [0..1)
    breakdown_mask: np.ndarray      # smooth [0..1] weight (1.0 inside Bars 33-56 breakdown)
    section_a: np.ndarray           # primary stage index (0..5)
    section_b: np.ndarray           # neighbor stage index for smooth boundary blend
    section_blend: np.ndarray       # crossfade weight [0..1]


def _smooth_env(arr: np.ndarray, attack: float = 0.60, release: float = 0.16) -> np.ndarray:
    """Fast-attack, smooth-release exponential envelope follower."""
    out = np.empty(arr.shape[0], dtype=np.float32)
    cur = 0.0
    a_up = float(np.clip(attack, 0.05, 1.0))
    a_dn = float(np.clip(release, 0.01, 1.0))
    for i, val in enumerate(arr):
        v = float(val)
        cur = cur + (v - cur) * (a_up if v > cur else a_dn)
        out[i] = cur
    return out


def _norm_pct(arr: np.ndarray, pct: float = 98.0) -> np.ndarray:
    """Robust percentile normalization to [0, 1]."""
    if arr.size == 0:
        return arr.astype(np.float32)
    ref = float(np.percentile(arr, pct))
    if ref < 1e-6:
        ref = float(np.max(arr))
    if ref < 1e-6:
        return np.zeros_like(arr, dtype=np.float32)
    return np.clip(arr / ref, 0.0, 1.0).astype(np.float32)


def _stem_rms_and_flux(
    mono: np.ndarray,
    total_frames: int,
    hop: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute per-frame RMS and positive onset flux from a mono stem."""
    rms = np.zeros(total_frames, dtype=np.float32)
    flux = np.zeros(total_frames, dtype=np.float32)
    n = mono.shape[0]
    prev = 0.0
    for f_idx in range(total_frames):
        s0 = f_idx * hop
        s1 = min(n, s0 + hop)
        if s1 > s0:
            seg = mono[s0:s1]
            val = float(np.sqrt(np.mean(seg * seg)))
            rms[f_idx] = val
            flux[f_idx] = max(0.0, val - prev * 0.82)
            prev = val
    return _norm_pct(rms, 98.0), _norm_pct(flux, 98.5)


def _build_section_and_breakdown_curves(
    amap: dict,
    total_frames: int,
    fps: int,
    bpm: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build smooth per-frame stage palette indices and Bars 33-56 breakdown weight."""
    sec_a = np.zeros(total_frames, dtype=np.int32)
    sec_b = np.zeros(total_frames, dtype=np.int32)
    blend = np.zeros(total_frames, dtype=np.float32)
    bd_mask = np.zeros(total_frames, dtype=np.float32)

    sections = amap.get("sections", [])
    n_pals = len(STAGE_PALETTES)
    bounds: list[tuple[int, int, int]] = []
    if sections:
        for idx, sec in enumerate(sections):
            f0 = max(0, int(round(float(sec.get("start_sec", 0.0)) * fps)))
            f1 = min(
                total_frames,
                int(round(float(sec.get("end_sec", total_frames / float(fps))) * fps)),
            )
            p_i = idx % n_pals
            sec_a[f0:f1] = p_i
            sec_b[f0:f1] = p_i
            bounds.append((f0, f1, p_i))

        xf_half = max(4, int(round(1.0 * fps)))
        for b_i in range(1, len(bounds)):
            f_mid = bounds[b_i][0]
            s0 = max(0, f_mid - xf_half)
            s1 = min(total_frames, f_mid + xf_half)
            if s1 > s0:
                u = np.linspace(0.0, 1.0, s1 - s0, dtype=np.float32)
                sec_a[s0:s1] = bounds[b_i - 1][2]
                sec_b[s0:s1] = bounds[b_i][2]
                blend[s0:s1] = (0.5 * (1.0 - np.cos(np.pi * u))).astype(np.float32)

    # Locate Bars 33-56 3-stage breakdown window accurately from arrangement_map or BPM math
    bars_meta = amap.get("bars", [])
    if len(bars_meta) >= BREAKDOWN_END_BAR:
        bd_s0 = float(bars_meta[BREAKDOWN_START_BAR - 1].get("start_sec", 0.0))
        bd_s1 = float(bars_meta[BREAKDOWN_END_BAR - 1].get("end_sec", 0.0))
    else:
        sec_per_bar = (60.0 / max(40.0, bpm)) * 4.0
        bd_s0 = (BREAKDOWN_START_BAR - 1) * sec_per_bar
        bd_s1 = BREAKDOWN_END_BAR * sec_per_bar

    times = np.arange(total_frames, dtype=np.float32) / float(max(1, fps))
    ramp_s = 0.65
    enter = np.clip((times - (bd_s0 - 0.15)) / ramp_s, 0.0, 1.0)
    exit_w = np.clip(((bd_s1 + 0.10) - times) / (ramp_s * 0.65), 0.0, 1.0)
    raw_bd = np.minimum(enter, exit_w)
    bd_mask = (raw_bd * raw_bd * (3.0 - 2.0 * raw_bd)).astype(np.float32)
    return sec_a, sec_b, blend, bd_mask


def extract_forest_audio_data(  # pylint: disable=too-many-arguments,too-many-locals
    mono: np.ndarray,
    sr: int,
    amap: dict,
    fps: int = EXPORT_FPS,
    *,
    bass_mono: np.ndarray | None = None,
    lead_mono: np.ndarray | None = None,
    arp_mono: np.ndarray | None = None,
    drums_mono: np.ndarray | None = None,
) -> ForestAudioData:
    """Precompute multi-rate (1x/2x) audio features from master.ogg + optional stems."""
    n_samples = mono.shape[0]
    duration_sec = n_samples / float(max(1, sr))
    total_frames = max(1, int(round(duration_sec * fps)))
    hop = max(1, int(round(sr / float(fps))))

    win_n = min(2048, max(256, 1 << int(math.ceil(math.log2(max(256, hop * 2))))))
    half_w = win_n // 2
    window = np.hanning(win_n).astype(np.float32)
    freqs = np.fft.rfftfreq(win_n, d=1.0 / float(sr))

    m_bass = (freqs >= 35.0) & (freqs < 210.0)
    m_snare = (freqs >= 750.0) & (freqs < 4500.0)
    m_lead = (freqs >= 520.0) & (freqs < 3200.0)
    m_air = (freqs >= 3000.0) & (freqs <= min(16000.0, sr * 0.48))

    padded = np.pad(mono.astype(np.float32), (half_w, half_w))
    raw_bass = np.zeros(total_frames, dtype=np.float32)
    raw_snare_flux = np.zeros(total_frames, dtype=np.float32)
    raw_lead_flux = np.zeros(total_frames, dtype=np.float32)
    raw_air = np.zeros(total_frames, dtype=np.float32)
    prev_spec = np.zeros(freqs.shape[0], dtype=np.float32)

    for f_idx in range(total_frames):
        center = f_idx * hop
        seg = padded[center : center + win_n]
        if seg.shape[0] < win_n:
            seg = np.pad(seg, (0, win_n - seg.shape[0]))
        spec = np.abs(np.fft.rfft(seg * window)).astype(np.float32)

        raw_bass[f_idx] = float(np.sqrt(np.mean(spec[m_bass] ** 2))) if np.any(m_bass) else 0.0
        raw_air[f_idx] = float(np.sqrt(np.mean(spec[m_air] ** 2))) if np.any(m_air) else 0.0
        diff = np.maximum(0.0, spec - prev_spec * np.float32(0.80))
        raw_snare_flux[f_idx] = float(np.mean(diff[m_snare])) if np.any(m_snare) else 0.0
        raw_lead_flux[f_idx] = float(np.mean(diff[m_lead])) if np.any(m_lead) else 0.0
        prev_spec = spec

    bass_n = _norm_pct(raw_bass, 98.0)
    snare_n = _norm_pct(raw_snare_flux, 98.5)
    lead_n = _norm_pct(raw_lead_flux, 98.5)
    air_n = _norm_pct(raw_air, 98.0)

    loaded: list[str] = []
    if bass_mono is not None and bass_mono.size > 0:
        b_rms, _ = _stem_rms_and_flux(bass_mono, total_frames, hop)
        bass_n = np.clip(0.30 * bass_n + 0.70 * b_rms, 0.0, 1.0)
        loaded.append("bass")
    if drums_mono is not None and drums_mono.size > 0:
        _, d_flux = _stem_rms_and_flux(drums_mono, total_frames, hop)
        snare_n = np.clip(0.25 * snare_n + 0.75 * d_flux, 0.0, 1.0)
        loaded.append("drums_chip")
    if lead_mono is not None and lead_mono.size > 0:
        _, l_flux = _stem_rms_and_flux(lead_mono, total_frames, hop)
        lead_n = np.clip(0.30 * lead_n + 0.70 * l_flux, 0.0, 1.0)
        loaded.append("lead_pulse")
    if arp_mono is not None and arp_mono.size > 0:
        a_rms, _ = _stem_rms_and_flux(arp_mono, total_frames, hop)
        air_n = np.clip(0.30 * air_n + 0.70 * a_rms, 0.0, 1.0)
        loaded.append("chip_arp_sparkle")

    fps_scale = 30.0 / float(max(15, fps))
    bass_env = _smooth_env(bass_n, attack=0.62, release=0.18 * fps_scale)
    drums_env = _smooth_env(snare_n, attack=0.88, release=0.28 * fps_scale)
    lead_env = _smooth_env(lead_n, attack=0.82, release=0.25 * fps_scale)
    arp_env = _smooth_env(air_n, attack=0.55, release=0.18 * fps_scale)

    bpm = float(amap.get("bpm", 148.0))
    t_frames = np.arange(total_frames, dtype=np.float64) / float(max(1, fps))
    beats = t_frames * (bpm / 60.0)
    phase_1x = np.mod(beats, 1.0).astype(np.float32)
    phase_2x = np.mod(beats * 2.0, 1.0).astype(np.float32)

    sec_a, sec_b, sec_blend, bd_mask = _build_section_and_breakdown_curves(
        amap, total_frames, fps, bpm
    )

    return ForestAudioData(
        duration_sec=duration_sec,
        fps=fps,
        total_frames=total_frames,
        bpm=bpm,
        title_display="FOREST SPRINT",
        subtitle_display=f"{int(round(bpm))} BPM  •  D MAJOR / MIXOLYDIAN",
        loaded_stems=tuple(loaded),
        bass_rms=bass_env,
        drums_transient=drums_env,
        lead_transient=lead_env,
        arp_air=arp_env,
        beat_phase_1x=phase_1x,
        beat_phase_2x=phase_2x,
        breakdown_mask=bd_mask,
        section_a=sec_a,
        section_b=sec_b,
        section_blend=sec_blend,
    )


def _load_optional_forest_stems(track_name: str) -> dict[str, np.ndarray]:
    """Load optional stem_bass, stem_lead_pulse, stem_chip_arp_sparkle & stem_drums_chip."""
    stems: dict[str, np.ndarray] = {}
    candidates = {
        "bass": ("bass", "triangle_bass"),
        "lead_pulse": ("lead_pulse",),
        "chip_arp_sparkle": ("chip_arp_sparkle",),
        "drums_chip": ("drums_chip",),
    }
    for key, names in candidates.items():
        for stem_name in names:
            p = track_stem_ogg(track_name, stem_name)
            if p.exists():
                try:
                    _, mono, _ = load_audio_stereo_and_mono(p, sample_rate=SAMPLE_RATE)
                    stems[key] = mono
                    break
                except (OSError, RuntimeError):
                    pass
    return stems


# ---------------------------------------------------------------------------
# Pre-Simulated Deterministic World Scroll, Startled Birds & Falling Leaves
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PixelBirdInstance:
    """Active startled pixel bird rendered at frame f on a specific parallax depth layer."""

    x: float
    y: float
    wing_frame: int     # 0=wings up, 1=wings down
    facing_right: bool
    palette_id: int     # 0=robin, 1=bluebird, 2=goldfinch (or atmospheric silhouettes for mid_far)
    layer: str = "trailside"  # "mid_far" (3x2), "trailside" (5x3), or "near" (7x4)


@dataclass(frozen=True)
class PixelLeafInstance:
    """Active fluttering canopy pixel leaf rendered at frame f."""

    x: float
    y: float
    flip_frame: int     # 0 or 1 flutter tilt
    color_id: int       # 0=emerald, 1=lime, 2=sunlit_gold, 3=amber


@dataclass
class ForestSimCache:
    """Deterministic pre-simulated scroll distance, 6-frame stride phase, layered birds & leaves."""

    scroll_x: np.ndarray                     # cumulative world pixels scrolled (F,)
    stride_phase: np.ndarray                 # 6-frame walk/run cycle phase in [0, 6) (F,)
    mid_far_birds_by_frame: list[list[PixelBirdInstance]]
    trailside_birds_by_frame: list[list[PixelBirdInstance]]
    near_birds_by_frame: list[list[PixelBirdInstance]]
    birds_by_frame: list[list[PixelBirdInstance]]
    leaves_by_frame: list[list[PixelLeafInstance]]
    total_mid_far_birds_spawned: int
    total_trailside_birds_spawned: int
    total_near_birds_spawned: int
    total_birds_spawned: int
    total_leaves_spawned: int


def _simulate_bird_layer(  # pylint: disable=too-many-arguments,too-many-locals
    scroll_x: np.ndarray,
    trigger_curve: np.ndarray,
    breakdown_mask: np.ndarray,
    *,
    layer: str,
    parallax_speed: float,
    fps: float,
    rng: np.random.Generator,
    min_gap_sec: float,
    thresh_sprint: float,
    thresh_break: float,
    y_range: tuple[float, float],
    vx_range: tuple[float, float],
    arc_range: tuple[float, float],
    flight_sec_range: tuple[float, float],
    flap_sec: float,
    anchor_tile_w: int | None = None,
    anchor_xs: tuple[int, ...] = (),
    anchor_ys: tuple[float, ...] = (),
    upward_drift: float = 22.0,
) -> tuple[list[list[PixelBirdInstance]], int]:
    """Simulate an independent depth-scaled bird spawner locked to a tree layer's scroll speed."""
    n_f = scroll_x.shape[0]
    dt = 1.0 / max(1.0, fps)
    out: list[list[PixelBirdInstance]] = [[] for _ in range(n_f)]
    cooldown = 0
    min_gap_f = max(4, int(round(min_gap_sec * fps)))
    flap_step = max(2, int(round(fps * flap_sec)))
    spawned = 0

    for f in range(n_f):
        if cooldown > 0:
            cooldown -= 1
            continue
        bd = float(breakdown_mask[f])
        trig = float(trigger_curve[f])
        thresh = thresh_sprint if bd < 0.5 else thresh_break
        if trig < thresh:
            continue

        flock_n = 2 if (trig > thresh + 0.20 and bd < 0.5) else 1
        # Find visible tree crown anchors on screen for this layer so birds launch from real crowns
        visible_anchors: list[tuple[float, float]] = []
        if anchor_tile_w and anchor_xs:
            layer_shift = float(scroll_x[f]) * parallax_speed
            for idx, ax in enumerate(anchor_xs):
                sx = (float(ax) - layer_shift) % float(anchor_tile_w)
                if 24.0 <= sx <= NATIVE_W - 18.0:
                    ay = float(anchor_ys[idx]) if idx < len(anchor_ys) else float(rng.uniform(*y_range))
                    visible_anchors.append((sx, ay))

        for k in range(flock_n):
            spawned += 1
            if visible_anchors:
                ax, ay = visible_anchors[int(rng.integers(0, len(visible_anchors)))]
                start_x = ax + float(rng.uniform(-10.0, 12.0))
                start_y = ay + float(rng.uniform(0.0, 10.0))
            else:
                start_x = float(rng.uniform(96.0, NATIVE_W - 22.0))
                start_y = float(rng.uniform(*y_range))
            go_right = bool(rng.random() < 0.70)
            vx = float(rng.uniform(*vx_range)) * (1.0 if go_right else -1.0)
            arc_h = float(rng.uniform(*arc_range))
            flight_sec = float(rng.uniform(*flight_sec_range))
            dur_f = max(10, int(round(flight_sec * fps)))
            pal_id = int(rng.integers(0, 3))
            flap_off = int(rng.integers(0, 6)) + k * 2
            scroll_f0 = float(scroll_x[f])

            for df in range(dur_f):
                fi = f + df
                if fi >= n_f:
                    break
                t_rel = df * dt
                u = df / float(dur_f)
                # Couple horizontal flight to this tree layer's exact parallax scroll delta
                layer_dx = (float(scroll_x[fi]) - scroll_f0) * parallax_speed
                bx = start_x + vx * t_rel - layer_dx * 0.35
                by = (
                    start_y
                    - arc_h * math.sin(min(math.pi * 0.88, u * math.pi * 0.92))
                    - upward_drift * u
                )
                if -14.0 <= bx <= NATIVE_W + 14.0 and -10.0 <= by <= NATIVE_H:
                    wing_f = 0 if ((df + flap_off) // flap_step) % 2 == 0 else 1
                    out[fi].append(
                        PixelBirdInstance(
                            x=bx,
                            y=by,
                            wing_frame=wing_f,
                            facing_right=go_right,
                            palette_id=pal_id,
                            layer=layer,
                        )
                    )
        cooldown = min_gap_f

    return out, spawned


def simulate_forest_world(  # pylint: disable=too-many-locals
    audio: ForestAudioData,
    seed: int = 7901,
    max_leaves: int = MAX_ACTIVE_LEAVES,
) -> ForestSimCache:
    """Deterministically simulate parallax scroll, 6-frame stride, 3-layer birds & leaves."""
    n_f = audio.total_frames
    fps = float(max(1, audio.fps))
    dt = 1.0 / fps
    rng = np.random.default_rng(int(seed))

    scroll_x = np.zeros(n_f, dtype=np.float32)
    stride_phase = np.zeros(n_f, dtype=np.float32)

    cur_scroll = 0.0
    for f in range(n_f):
        bd = float(audio.breakdown_mask[f])
        bass_boost = float(audio.bass_rms[f]) * 8.0 * (1.0 - bd)
        speed_px_s = (64.0 + bass_boost) * (1.0 - bd) + 24.0 * bd
        cur_scroll += speed_px_s * dt
        scroll_x[f] = cur_scroll

        # Lock 6-frame walk/run cycle directly to horizontal ground scroll speed (zero foot skate)
        stride_phase[f] = (cur_scroll / STRIDE_CYCLE_PX) * float(NUM_CHAR_FRAMES) % float(
            NUM_CHAR_FRAMES
        )

    # 1) Independent per-layer depth-scaled startled bird flocks (0.45x, 0.85x, 1.35x)
    # 1a) Mid-Far Layer Birds (0.45x scroll, 3x2 px silhouettes launching from lone tree crowns)
    mid_far_trig = np.maximum(audio.lead_transient * 0.96, audio.drums_transient * 0.85)
    mid_far_birds, mid_far_n = _simulate_bird_layer(
        scroll_x,
        mid_far_trig,
        audio.breakdown_mask,
        layer="mid_far",
        parallax_speed=PARALLAX_MID_FAR_TREE_SPEED,
        fps=fps,
        rng=rng,
        min_gap_sec=0.68,
        thresh_sprint=0.58,
        thresh_break=0.66,
        y_range=(98.0, 118.0),
        vx_range=(28.0, 46.0),
        arc_range=(24.0, 44.0),
        flight_sec_range=(1.90, 2.85),
        flap_sec=0.10,
        anchor_tile_w=MID_FAR_TILE_W,
        anchor_xs=tuple(t[0] for t in MID_FAR_LONE_TREES),
        anchor_ys=tuple(float(t[2]) for t in MID_FAR_LONE_TREES),
        upward_drift=18.0,
    )

    # 1b) Trailside Layer Birds (0.85x scroll, 5x3 px animated birds from trailside canopies)
    trailside_trig = np.maximum(audio.drums_transient, audio.lead_transient * 0.92)
    trailside_birds, trailside_n = _simulate_bird_layer(
        scroll_x,
        trailside_trig,
        audio.breakdown_mask,
        layer="trailside",
        parallax_speed=PARALLAX_FORE_TREE_SPEED,
        fps=fps,
        rng=rng,
        min_gap_sec=0.38,
        thresh_sprint=0.56,
        thresh_break=0.68,
        y_range=(54.0, 88.0),
        vx_range=(46.0, 74.0),
        arc_range=(28.0, 52.0),
        flight_sec_range=(1.60, 2.40),
        flap_sec=0.08,
        anchor_tile_w=NATIVE_W,
        anchor_xs=(35, 119, 204, 285),
        anchor_ys=(56.0, 62.0, 52.0, 60.0),
        upward_drift=20.0,
    )

    # 1c) Near-Camera Layer Birds (1.35x scroll, 7x4 px detailed birds on strong snare/arp hits)
    arp_flux = np.maximum(0.0, np.diff(audio.arp_air, prepend=audio.arp_air[:1])) * 4.0
    near_trig = np.clip(
        np.maximum(audio.drums_transient * 0.88 + audio.arp_air * 0.22, arp_flux),
        0.0,
        1.0,
    )
    near_birds, near_n = _simulate_bird_layer(
        scroll_x,
        near_trig,
        audio.breakdown_mask,
        layer="near",
        parallax_speed=PARALLAX_NEAR_TREE_SPEED,
        fps=fps,
        rng=rng,
        min_gap_sec=0.88,
        thresh_sprint=0.72,
        thresh_break=0.80,
        y_range=(16.0, 38.0),
        vx_range=(68.0, 108.0),
        arc_range=(14.0, 28.0),
        flight_sec_range=(1.15, 1.80),
        flap_sec=0.07,
        anchor_tile_w=NEAR_TREE_TILE_W,
        anchor_xs=tuple(t[0] + t[1] // 2 for t in NEAR_CAMERA_TREES),
        anchor_ys=(22.0, 20.0),
        upward_drift=10.0,
    )

    birds_by_frame = [
        mid_far_birds[i] + trailside_birds[i] + near_birds[i] for i in range(n_f)
    ]
    birds_spawned = mid_far_n + trailside_n + near_n

    # 2) Audio-reactive falling leaves: occasional stray canopy leaves (80% reduced density & cap)
    leaves_by_frame: list[list[PixelLeafInstance]] = [[] for _ in range(n_f)]
    leaf_accum = 0.0
    leaves_spawned = 0
    leaf_cap = max(1, int(max_leaves))

    for f in range(n_f):
        air_e = float(audio.arp_air[f])
        bd = float(audio.breakdown_mask[f])
        # Scale down leaf spawn probability by 80% (0.20x) and enforce active pool cap
        spawn_rate_per_sec = (1.6 + 6.8 * air_e + 2.2 * bd) * LEAF_SPAWN_SCALE
        leaf_accum += spawn_rate_per_sec * dt
        while leaf_accum >= 1.0:
            leaf_accum -= 1.0
            if len(leaves_by_frame[f]) >= leaf_cap:
                continue
            leaves_spawned += 1
            lx0 = float(rng.uniform(10.0, NATIVE_W + 46.0))
            ly0 = float(rng.uniform(10.0, 44.0))
            vy = float(rng.uniform(22.0, 38.0)) * (0.78 if bd > 0.5 else 1.0)
            drift_vx = float(rng.uniform(-24.0, -10.0))
            sway_amp = float(rng.uniform(6.0, 14.0))
            sway_hz = float(rng.uniform(1.6, 2.8))
            phase0 = float(rng.uniform(0.0, 2.0 * math.pi))
            col_id = int(rng.integers(0, 4))
            life_f = max(24, int(round(float(rng.uniform(3.2, 5.2)) * fps)))

            for df in range(life_f):
                fi = f + df
                if fi >= n_f:
                    break
                t_rel = df * dt
                ly = ly0 + vy * t_rel + 2.5 * math.sin(2.0 * math.pi * sway_hz * t_rel + phase0)
                if ly > PATH_GROUND_Y + 10.0:
                    break
                lx = lx0 + drift_vx * t_rel + sway_amp * math.sin(2.0 * math.pi * sway_hz * t_rel + phase0)
                if -8.0 <= lx <= NATIVE_W + 8.0 and len(leaves_by_frame[fi]) < leaf_cap:
                    flip_f = 0 if math.cos(2.0 * math.pi * sway_hz * t_rel + phase0) >= 0.0 else 1
                    leaves_by_frame[fi].append(
                        PixelLeafInstance(x=lx, y=ly, flip_frame=flip_f, color_id=col_id)
                    )

    return ForestSimCache(
        scroll_x=scroll_x,
        stride_phase=stride_phase,
        mid_far_birds_by_frame=mid_far_birds,
        trailside_birds_by_frame=trailside_birds,
        near_birds_by_frame=near_birds,
        birds_by_frame=birds_by_frame,
        leaves_by_frame=leaves_by_frame,
        total_mid_far_birds_spawned=mid_far_n,
        total_trailside_birds_spawned=trailside_n,
        total_near_birds_spawned=near_n,
        total_birds_spawned=birds_spawned,
        total_leaves_spawned=leaves_spawned,
    )


# ---------------------------------------------------------------------------
# Procedural Pixel-Art Sprite & Parallax Tile Builders (Zero External Assets)
# ---------------------------------------------------------------------------

# 6-frame articulated 16x24 side-profile walk/run cycle (zero external assets)
# Sequence: Contact R -> Passing R -> Push-Off R -> Contact L -> Passing L -> Push-Off L
@dataclass(frozen=True)
class CharacterPose:
    """Articulated pixel-art side-profile biomechanical pose for one walk/run frame."""

    name: str
    head_rise: int              # -1 on passing frames (natural vertical passing crest), 0 otherwise
    shoulder_dx: int            # -1..+1 counter-rotation shoulder shift
    front_hand_dx: int          # -3..+3 foreground arm swing from shoulder pivot
    front_hand_dy: int          # vertical hand offset from shoulder
    rear_hand_dx: int           # -3..+3 rear arm swing (opposing foreground arm)
    rear_hand_dy: int
    front_knee: tuple[int, int]
    front_foot: tuple[int, int]
    rear_knee: tuple[int, int]
    rear_foot: tuple[int, int]
    scarf_wave: int             # 0..2 fluttering scarf tail height


CHARACTER_CYCLE_POSES: tuple[CharacterPose, ...] = (
    # 0: Contact R (right foot reaching forward onto path, left leg back, foreground arm back)
    CharacterPose(
        name="contact_r",
        head_rise=0,
        shoulder_dx=-1,
        front_hand_dx=-3,
        front_hand_dy=3,
        rear_hand_dx=3,
        rear_hand_dy=2,
        front_knee=(9, 18),
        front_foot=(11, 22),
        rear_knee=(6, 18),
        rear_foot=(3, 21),
        scarf_wave=1,
    ),
    # 1: Passing R (right leg planted straight down, left leg bent/lifted at knee, +1px head rise)
    CharacterPose(
        name="passing_r",
        head_rise=-1,
        shoulder_dx=0,
        front_hand_dx=0,
        front_hand_dy=4,
        rear_hand_dx=1,
        rear_hand_dy=4,
        front_knee=(7, 18),
        front_foot=(7, 22),
        rear_knee=(9, 17),
        rear_foot=(6, 20),
        scarf_wave=0,
    ),
    # 2: Push-Off R (right leg pushing off behind w/ bent trailing knee, left knee driving forward)
    CharacterPose(
        name="push_off_r",
        head_rise=0,
        shoulder_dx=1,
        front_hand_dx=2,
        front_hand_dy=3,
        rear_hand_dx=-2,
        rear_hand_dy=3,
        front_knee=(6, 18),
        front_foot=(4, 21),
        rear_knee=(10, 17),
        rear_foot=(10, 20),
        scarf_wave=2,
    ),
    # 3: Contact L (left foot reaching forward onto path, right leg back, foreground arm forward)
    CharacterPose(
        name="contact_l",
        head_rise=0,
        shoulder_dx=1,
        front_hand_dx=3,
        front_hand_dy=2,
        rear_hand_dx=-3,
        rear_hand_dy=3,
        front_knee=(6, 18),
        front_foot=(3, 21),
        rear_knee=(9, 18),
        rear_foot=(11, 22),
        scarf_wave=1,
    ),
    # 4: Passing L (left leg planted straight down, right leg bent/lifted at knee, +1px head rise)
    CharacterPose(
        name="passing_l",
        head_rise=-1,
        shoulder_dx=0,
        front_hand_dx=0,
        front_hand_dy=4,
        rear_hand_dx=-1,
        rear_hand_dy=4,
        front_knee=(9, 17),
        front_foot=(6, 20),
        rear_knee=(7, 18),
        rear_foot=(7, 22),
        scarf_wave=0,
    ),
    # 5: Push-Off L (left leg pushing off behind w/ bent trailing knee, right knee driving forward)
    CharacterPose(
        name="push_off_l",
        head_rise=0,
        shoulder_dx=-1,
        front_hand_dx=-2,
        front_hand_dy=3,
        rear_hand_dx=2,
        rear_hand_dy=3,
        front_knee=(10, 17),
        front_foot=(10, 20),
        rear_knee=(6, 18),
        rear_foot=(4, 21),
        scarf_wave=2,
    ),
)

_CHAR_OUTLINE: tuple[int, int, int, int] = (20, 24, 30, 255)
_CHAR_HAIR_DARK: tuple[int, int, int, int] = (104, 56, 30, 255)
_CHAR_HAIR_HI: tuple[int, int, int, int] = (156, 92, 50, 255)
_CHAR_SKIN: tuple[int, int, int, int] = (248, 206, 168, 255)
_CHAR_SKIN_SH: tuple[int, int, int, int] = (206, 158, 122, 255)
_CHAR_EYE: tuple[int, int, int, int] = (20, 24, 34, 255)
_CHAR_SCARF: tuple[int, int, int, int] = (232, 68, 72, 255)
_CHAR_SCARF_HI: tuple[int, int, int, int] = (252, 118, 108, 255)
_CHAR_TUNIC: tuple[int, int, int, int] = (68, 198, 96, 255)
_CHAR_TUNIC_SH: tuple[int, int, int, int] = (40, 140, 68, 255)
_CHAR_SLEEVE_FG: tuple[int, int, int, int] = (96, 224, 120, 255)
_CHAR_SLEEVE_BG: tuple[int, int, int, int] = (30, 104, 54, 255)
_CHAR_BELT_Y: tuple[int, int, int, int] = (248, 212, 74, 255)
_CHAR_PACK: tuple[int, int, int, int] = (112, 68, 38, 255)
_CHAR_BOOT_FG: tuple[int, int, int, int] = (128, 78, 44, 255)
_CHAR_BOOT_BG: tuple[int, int, int, int] = (74, 44, 26, 255)
_CHAR_PANTS_FG: tuple[int, int, int, int] = (58, 84, 138, 255)
_CHAR_PANTS_BG: tuple[int, int, int, int] = (34, 50, 88, 255)


def _set_px(surf, x: int, y: int, rgba: tuple[int, int, int, int]) -> None:
    """Safely plot one crisp pixel inside a 16x24 sprite surface."""
    if 0 <= x < surf.get_width() and 0 <= y < surf.get_height():
        surf.set_at((x, y), rgba)


def _draw_pixel_segment(
    surf,
    x0: int,
    y0: int,
    x1: int,
    y1: int,
    rgba: tuple[int, int, int, int],
    thick_x: int = 1,
) -> None:
    """Bresenham integer pixel segment with optional 2px horizontal limb thickness."""
    steps = max(1, abs(x1 - x0), abs(y1 - y0))
    for i in range(steps + 1):
        u = i / float(steps)
        px = int(round(x0 + (x1 - x0) * u))
        py = int(round(y0 + (y1 - y0) * u))
        for dx in range(thick_x):
            _set_px(surf, px + dx, py, rgba)


def _draw_pixel_leg(
    surf,
    hip: tuple[int, int],
    knee: tuple[int, int],
    foot: tuple[int, int],
    pants_col: tuple[int, int, int, int],
    boot_col: tuple[int, int, int, int],
) -> None:
    """Render an articulated 2-segment pixel leg (hip -> knee -> ankle + forward-toed boot)."""
    _draw_pixel_segment(surf, hip[0], hip[1], knee[0], knee[1], pants_col, thick_x=2)
    _draw_pixel_segment(surf, knee[0], knee[1], foot[0], foot[1] - 1, pants_col, thick_x=2)
    # Crisp 3x2 boot with slight forward toe
    for bx in (foot[0], foot[0] + 1, foot[0] + 2):
        _set_px(surf, bx, foot[1], boot_col)
    for bx in (foot[0], foot[0] + 1):
        _set_px(surf, bx, foot[1] - 1, boot_col)


def _render_articulated_character_frame(
    pygame_mod,
    pose: CharacterPose,
    *,
    posture: str = "sprint",
):
    """Render one crisp 16x24 side-profile walk/run frame with moving shoulders & arms."""
    surf = pygame_mod.Surface((CHARACTER_W, CHARACTER_H), pygame_mod.SRCALPHA)
    is_sprint = posture == "sprint"
    lean = 1 if is_sprint else 0
    arm_scale = 1.0 if is_sprint else 0.68

    # Hip pivot stays anchored; passing frames raise head & shoulders by 1 px cleanly
    hip_x = 7
    hip_y = 14
    rise = pose.head_rise

    torso_x = hip_x + lean + (pose.shoulder_dx if is_sprint else 0)
    shoulder_x = hip_x + lean + pose.shoulder_dx
    shoulder_y = 9 + rise
    head_x = 5 + lean + (1 if pose.shoulder_dx > 0 and is_sprint else 0)
    head_y = 2 + rise

    fg_arm_dx = int(round(pose.front_hand_dx * arm_scale))
    bg_arm_dx = int(round(pose.rear_hand_dx * arm_scale))

    # 1) Rear arm (opposing foreground swing, drawn behind torso in shaded sleeve)
    bg_hx = shoulder_x + 1 + bg_arm_dx
    bg_hy = shoulder_y + pose.rear_hand_dy
    _draw_pixel_segment(surf, shoulder_x + 1, shoulder_y + 1, bg_hx, bg_hy, _CHAR_SLEEVE_BG, thick_x=1)
    _set_px(surf, bg_hx, bg_hy, _CHAR_SKIN_SH)

    # 2) Rear leg (darker navy pants & shaded boot for unmistakable front/back depth)
    _draw_pixel_leg(surf, (hip_x, hip_y), pose.rear_knee, pose.rear_foot, _CHAR_PANTS_BG, _CHAR_BOOT_BG)

    # 3) Adventurer backpack & fluttering red scarf behind shoulders
    pack_x = max(2, torso_x - 3)
    for py in range(10 + rise, 14 + rise):
        _set_px(surf, pack_x, py, _CHAR_PACK)
        _set_px(surf, pack_x + 1, py, _CHAR_PACK)

    scarf_len = 4 if is_sprint else 3
    scarf_y = 8 + rise
    for sx in range(scarf_len):
        sy_off = (pose.scarf_wave // 2) if (is_sprint and sx >= 2) else (1 if sx >= 2 else 0)
        _set_px(
            surf,
            max(1, torso_x - 1 - sx),
            scarf_y + sy_off,
            _CHAR_SCARF_HI if sx == 0 else _CHAR_SCARF,
        )

    # 4) Front leg (brighter pants & leather boot with knee articulation)
    _draw_pixel_leg(surf, (hip_x, hip_y), pose.front_knee, pose.front_foot, _CHAR_PANTS_FG, _CHAR_BOOT_FG)

    # 5) Torso & moving shoulders (subtle forward lean in sprint vs upright in stroll)
    for ty in range(9 + rise, 14 + rise):
        row_lean = lean if (ty < 12 + rise) else 0
        tx0 = 5 + row_lean
        tx1 = 9 + row_lean
        for tx in range(tx0, tx1 + 1):
            col = _CHAR_TUNIC if tx >= tx0 + 2 else _CHAR_TUNIC_SH
            _set_px(surf, tx, ty, col)
    # Red scarf collar & gold belt buckle
    for sx in range(5 + lean, 10 + lean):
        _set_px(surf, sx, 8 + rise, _CHAR_SCARF)
    for bx in range(5, 10):
        _set_px(surf, bx, 13 + rise, _CHAR_PACK)
    _set_px(surf, 8 + lean, 13 + rise, _CHAR_BELT_Y)

    # 6) Side-profile head (warm hair, brow, eye looking forward down the trail)
    for hy in range(head_y, head_y + 6):
        for hx in range(head_x, head_x + 5):
            if hy <= head_y + 1 or (hx <= head_x + 1 and hy <= head_y + 4):
                _set_px(surf, hx, hy, _CHAR_HAIR_HI if hy == head_y else _CHAR_HAIR_DARK)
            else:
                _set_px(surf, hx, hy, _CHAR_SKIN)
    _set_px(surf, head_x + 4, head_y + 3, _CHAR_EYE)
    _set_px(surf, head_x + 5, head_y + 3, _CHAR_SKIN)  # crisp side-profile nose pixel

    # 7) Shaded foreground arm/sleeve & hand swinging naturally from moving shoulder pivot
    fg_elbow_x = shoulder_x + (fg_arm_dx // 2)
    fg_elbow_y = shoulder_y + max(2, pose.front_hand_dy - 1)
    fg_hx = shoulder_x + fg_arm_dx
    fg_hy = shoulder_y + pose.front_hand_dy
    _draw_pixel_segment(surf, shoulder_x, shoulder_y, fg_elbow_x, fg_elbow_y, _CHAR_SLEEVE_FG, thick_x=2)
    _draw_pixel_segment(surf, fg_elbow_x, fg_elbow_y, fg_hx, fg_hy, _CHAR_TUNIC_SH, thick_x=1)
    _set_px(surf, fg_hx, fg_hy, _CHAR_SKIN)
    _set_px(surf, fg_hx + (1 if fg_arm_dx >= 0 else 0), fg_hy, _CHAR_SKIN)

    # 8) Crisp 1px dark silhouette outline around filled pixels for 16-bit clarity
    outlined = pygame_mod.Surface((CHARACTER_W, CHARACTER_H), pygame_mod.SRCALPHA)
    for y in range(CHARACTER_H):
        for x in range(CHARACTER_W):
            if surf.get_at((x, y)).a > 0:
                continue
            for nx, ny in ((x - 1, y), (x + 1, y), (x, y - 1), (x, y + 1)):
                if 0 <= nx < CHARACTER_W and 0 <= ny < CHARACTER_H and surf.get_at((nx, ny)).a > 0:
                    outlined.set_at((x, y), _CHAR_OUTLINE)
                    break
    outlined.blit(surf, (0, 0))
    return outlined

# Per-layer depth-scaled 2-frame pixel bird sprites (wings up / wings down)
# 1) Mid-Far Layer (0.45x): smaller 3x2 px silhouette birds behind trailside trees
_BIRD_MID_FAR_ASCII: tuple[tuple[str, ...], ...] = (
    (
        "W.W",
        ".B.",
    ),
    (
        ".B.",
        "W.W",
    ),
)

_BIRD_MID_FAR_PALETTES: tuple[dict[str, tuple[int, int, int]], ...] = (
    {"B": (52, 74, 86), "W": (38, 56, 70)},
    {"B": (62, 84, 96), "W": (46, 66, 80)},
    {"B": (74, 86, 82), "W": (54, 68, 66)},
)

# 2) Trailside Layer (0.85x): crisp 5x3 px animated birds bursting from trailside canopies
_BIRD_TRAILSIDE_ASCII: tuple[tuple[str, ...], ...] = (
    (
        ".W...",
        "TBBHY",
        "..B..",
    ),
    (
        ".....",
        "TBBHY",
        ".WB..",
    ),
)

# 3) Near-Camera Layer (1.35x): larger 7x4 px detailed 2-frame flapping foreground birds
_BIRD_NEAR_ASCII: tuple[tuple[str, ...], ...] = (
    (
        "..WW...",
        ".TBBHH.",
        "TTBBEHY",
        "..BBB..",
    ),
    (
        ".......",
        ".TBBHH.",
        "TTBBEHY",
        ".WWBB..",
    ),
)

_BIRD_PALETTES: tuple[dict[str, tuple[int, int, int]], ...] = (
    # 0: Robin redbreast
    {
        "B": (124, 82, 58),
        "H": (228, 86, 62),
        "W": (88, 56, 40),
        "T": (74, 48, 36),
        "E": (16, 18, 22),
        "Y": (250, 212, 74),
    },
    # 1: Forest bluebird
    {
        "B": (66, 146, 232),
        "H": (96, 182, 248),
        "W": (42, 98, 178),
        "T": (38, 84, 152),
        "E": (16, 18, 22),
        "Y": (252, 214, 88),
    },
    # 2: Sunlit goldfinch
    {
        "B": (244, 206, 62),
        "H": (255, 228, 96),
        "W": (48, 46, 52),
        "T": (42, 42, 48),
        "E": (16, 18, 22),
        "Y": (242, 134, 54),
    },
)

_BIRD_NEAR_PALETTES: tuple[dict[str, tuple[int, int, int]], ...] = (
    # 0: Rich foreground robin
    {
        "B": (108, 66, 44),
        "H": (236, 78, 54),
        "W": (72, 42, 28),
        "T": (58, 36, 24),
        "E": (12, 14, 18),
        "Y": (255, 218, 84),
    },
    # 1: Rich foreground bluebird
    {
        "B": (52, 132, 224),
        "H": (88, 178, 252),
        "W": (32, 82, 162),
        "T": (28, 68, 138),
        "E": (12, 14, 18),
        "Y": (255, 220, 92),
    },
    # 2: Rich foreground goldfinch
    {
        "B": (248, 202, 48),
        "H": (255, 234, 102),
        "W": (36, 34, 42),
        "T": (32, 32, 38),
        "E": (12, 14, 18),
        "Y": (246, 126, 44),
    },
)

# 2-frame 5x4 fluttering pixel leaf sprites
_LEAF_FRAMES_ASCII: tuple[tuple[str, ...], ...] = (
    (
        "..LL.",
        ".LLHL",
        "SLL..",
        ".....",
    ),
    (
        ".LL..",
        "LLHL.",
        "..LLS",
        ".....",
    ),
)

_LEAF_PALETTES: tuple[dict[str, tuple[int, int, int]], ...] = (
    {"L": (54, 178, 76), "H": (118, 224, 108), "S": (34, 118, 48)},
    {"L": (92, 206, 78), "H": (166, 240, 122), "S": (54, 144, 46)},
    {"L": (238, 198, 62), "H": (255, 234, 118), "S": (176, 134, 34)},
    {"L": (234, 134, 52), "H": (252, 182, 96), "S": (164, 78, 28)},
)


def _render_ascii_sprite(
    pygame_mod,
    rows: tuple[str, ...],
    palette: dict[str, tuple[int, int, int]],
):
    """Build a crisp per-pixel SRCALPHA pygame.Surface from ASCII pixel art."""
    h = len(rows)
    w = len(rows[0]) if h > 0 else 1
    surf = pygame_mod.Surface((w, h), pygame_mod.SRCALPHA)
    for y, line in enumerate(rows):
        for x, ch in enumerate(line):
            col = palette.get(ch)
            if col is not None:
                surf.set_at((x, y), (*col, 255))
    return surf


def build_character_sprites(pygame_mod, *, posture: str = "sprint") -> tuple[object, ...]:
    """Build the 6 procedural 16x24 articulated walk/run frames ('sprint' or 'stroll')."""
    return tuple(
        _render_articulated_character_frame(pygame_mod, pose, posture=posture)
        for pose in CHARACTER_CYCLE_POSES
    )


def build_bird_sprites(
    pygame_mod,
    *,
    layer: str = "trailside",
) -> list[tuple[tuple[object, object], tuple[object, object]]]:
    """Build 2-frame depth-scaled pixel bird sprites for 'mid_far' (3x2), 'trailside' (5x3), or 'near' (7x4)."""
    if layer == "mid_far":
        frames_ascii = _BIRD_MID_FAR_ASCII
        palettes = _BIRD_MID_FAR_PALETTES
    elif layer == "near":
        frames_ascii = _BIRD_NEAR_ASCII
        palettes = _BIRD_NEAR_PALETTES
    else:
        frames_ascii = _BIRD_TRAILSIDE_ASCII
        palettes = _BIRD_PALETTES

    out: list[tuple[tuple[object, object], tuple[object, object]]] = []
    for pal in palettes:
        r0 = _render_ascii_sprite(pygame_mod, frames_ascii[0], pal)
        r1 = _render_ascii_sprite(pygame_mod, frames_ascii[1], pal)
        l0 = pygame_mod.transform.flip(r0, True, False)
        l1 = pygame_mod.transform.flip(r1, True, False)
        out.append(((r0, r1), (l0, l1)))
    return out


def build_layered_bird_sprites(
    pygame_mod,
) -> dict[str, list[tuple[tuple[object, object], tuple[object, object]]]]:
    """Build all 3 depth-scaled bird sprite banks ('mid_far' 3x2, 'trailside' 5x3, 'near' 7x4)."""
    return {
        "mid_far": build_bird_sprites(pygame_mod, layer="mid_far"),
        "trailside": build_bird_sprites(pygame_mod, layer="trailside"),
        "near": build_bird_sprites(pygame_mod, layer="near"),
    }


def build_leaf_sprites(pygame_mod) -> list[tuple[object, object]]:
    """Build 2-frame fluttering pixel leaf sprites across 4 foliage tints."""
    return [
        (
            _render_ascii_sprite(pygame_mod, _LEAF_FRAMES_ASCII[0], pal),
            _render_ascii_sprite(pygame_mod, _LEAF_FRAMES_ASCII[1], pal),
        )
        for pal in _LEAF_PALETTES
    ]


def _build_foreground_trees_tile(pygame_mod, tile_w: int = 320):
    """Build seamless Layer 5 (0.85x) trailside trees (canopy tops y=48..72) grounded behind path."""
    surf = pygame_mod.Surface((tile_w, NATIVE_H), pygame_mod.SRCALPHA)
    rng = np.random.default_rng(7911)

    trunk_dark = (58, 38, 26, 255)
    trunk_mid = (92, 60, 38, 255)
    trunk_hi = (122, 82, 52, 255)
    leaf_sh = (22, 74, 42, 255)
    leaf_mid = (42, 128, 62, 255)
    leaf_hi = (88, 182, 86, 255)
    leaf_sun = (154, 224, 114, 255)

    # 4 trailside trees immediately behind the path with crown tops in y = 48..72
    # Tuple: (trunk_x, trunk_w, crown_top_y, crown_rad)
    trunk_specs = (
        (26, 17, 52, 24),
        (112, 14, 66, 21),
        (194, 19, 48, 26),
        (278, 15, 62, 22),
    )
    for tx, tw, top_y, rad in trunk_specs:
        crown_cy = top_y + rad
        # Trunk rises from grounded path verge up into leafy crown
        for y in range(crown_cy + 4, PATH_TOP_Y + 6):
            flare = max(0, (y - (PATH_TOP_Y - 18)) // 6)
            x0 = tx - flare
            w_cur = tw + flare * 2
            pygame_mod.draw.line(surf, trunk_dark, (x0, y), (x0 + w_cur - 1, y))
            if w_cur > 4:
                pygame_mod.draw.line(surf, trunk_mid, (x0 + 2, y), (x0 + w_cur - 3, y))
            if w_cur > 8:
                pygame_mod.draw.line(surf, trunk_hi, (x0 + 3, y), (x0 + 5, y))
            if (y + tx) % 7 == 0 and w_cur > 6:
                surf.set_at((min(tile_w - 1, x0 + w_cur // 2), y), trunk_dark)

        # Diagonal upper boughs reaching into each tree's rounded leafy crown
        cx_tr = tx + tw // 2
        pygame_mod.draw.line(surf, trunk_dark, (cx_tr, crown_cy + 16), (cx_tr - 15, crown_cy), 4)
        pygame_mod.draw.line(surf, trunk_mid, (cx_tr, crown_cy + 16), (cx_tr - 14, crown_cy), 2)
        pygame_mod.draw.line(surf, trunk_dark, (cx_tr, crown_cy + 14), (cx_tr + 16, crown_cy - 2), 4)
        pygame_mod.draw.line(surf, trunk_mid, (cx_tr, crown_cy + 14), (cx_tr + 15, crown_cy - 2), 2)

        # Small pixel fern & red-cap forest mushroom at trunk base
        fx = (tx + tw + 6) % tile_w
        for dx in range(-4, 5):
            fh = max(1, 5 - abs(dx))
            pygame_mod.draw.line(
                surf,
                leaf_hi if dx % 2 == 0 else leaf_mid,
                ((fx + dx) % tile_w, PATH_TOP_Y + 2),
                ((fx + dx) % tile_w, PATH_TOP_Y + 2 - fh),
            )
        mx = (tx - 6) % tile_w
        pygame_mod.draw.rect(surf, (238, 228, 206, 255), (mx, PATH_TOP_Y - 1, 2, 3))
        pygame_mod.draw.rect(surf, (224, 62, 58, 255), ((mx - 1) % tile_w, PATH_TOP_Y - 3, 4, 2))

        # Sculpted pixel canopy lobes keeping tops strictly in y = 48..72 (clear beneath near-camera boughs)
        sub_lobes = (
            (cx_tr, crown_cy, rad),
            (cx_tr - rad + 5, crown_cy + 7, max(12, rad - 6)),
            (cx_tr + rad - 5, crown_cy + 6, max(12, rad - 5)),
        )
        for lx, ly, lrad in sub_lobes:
            for wrap_dx in (-tile_w, 0, tile_w):
                px = lx + wrap_dx
                if px + lrad < 0 or px - lrad >= tile_w:
                    continue
                pygame_mod.draw.circle(surf, leaf_sh, (px, ly + 4), lrad)
                pygame_mod.draw.circle(surf, leaf_mid, (px, ly + 1), max(4, lrad - 3))
                pygame_mod.draw.circle(surf, leaf_hi, (px - 2, ly - 3), max(3, lrad - 7))
                for _ in range(7):
                    sx = px + int(rng.integers(-lrad + 4, lrad - 3))
                    sy = ly + int(rng.integers(-lrad // 2, lrad // 2))
                    if 0 <= sx < tile_w and top_y <= sy < crown_cy + lrad:
                        surf.set_at((sx, sy), leaf_sun)

    return surf


def _build_near_camera_trees_tile(pygame_mod, tile_w: int = NEAR_TREE_TILE_W):
    """Build seamless Layer 7 (1.35x) near-camera framing trees anchored at y=240 with canopy y=0..38."""
    surf = pygame_mod.Surface((tile_w, NATIVE_H), pygame_mod.SRCALPHA)
    rng = np.random.default_rng(7951)

    bark_deep = (20, 13, 10, 255)
    bark_dark = (38, 24, 17, 255)
    bark_mid = (56, 36, 24, 255)
    bark_rim = (76, 50, 32, 255)
    fol_deep = (10, 34, 20, 255)
    fol_dark = (20, 60, 34, 255)
    fol_mid = (36, 94, 48, 255)
    fol_hi = (66, 134, 68, 255)

    for tx, tw in NEAR_CAMERA_TREES:
        # Thick rich foreground trunk running cleanly from top canopy down to bottom frame edge (y=240)
        for y in range(18, NATIVE_H):
            flare = max(0, (y - (NATIVE_H - 34)) // 5)
            x0 = tx - flare
            w_cur = tw + flare * 2
            pygame_mod.draw.line(surf, bark_deep, (x0, y), (x0 + w_cur - 1, y))
            if w_cur > 6:
                pygame_mod.draw.line(surf, bark_dark, (x0 + 3, y), (x0 + w_cur - 4, y))
            if w_cur > 12:
                pygame_mod.draw.line(surf, bark_mid, (x0 + 5, y), (x0 + w_cur // 2 + 1, y))
                pygame_mod.draw.line(surf, bark_rim, (x0 + 5, y), (x0 + 7, y))
            # Coarse vertical bark grooves for foreground texture
            if (y + tx) % 6 == 0 and w_cur > 10:
                surf.set_at((min(tile_w - 1, x0 + w_cur // 2 + 2), y), bark_deep)
                surf.set_at((min(tile_w - 1, x0 + w_cur // 3), y), bark_deep)

        # High thick framing boughs strictly inside y = 0..38 (leaving y = 42..165 unobstructed!)
        cx_tr = tx + tw // 2
        pygame_mod.draw.line(surf, bark_deep, (cx_tr, 32), (cx_tr - 52, 8), 7)
        pygame_mod.draw.line(surf, bark_dark, (cx_tr, 32), (cx_tr - 51, 8), 3)
        pygame_mod.draw.line(surf, bark_deep, (cx_tr, 30), (cx_tr + 56, 6), 7)
        pygame_mod.draw.line(surf, bark_dark, (cx_tr, 30), (cx_tr + 55, 6), 3)

        # Grounded foreground fern silhouette tufts hugging bottom edge next to trunk base (y=224..240)
        for side_dx in (-12, tw + 10):
            fx = (tx + side_dx) % tile_w
            for dx in range(-7, 8):
                fh = max(2, 11 - abs(dx))
                pygame_mod.draw.line(
                    surf,
                    fol_dark if dx % 2 == 0 else fol_deep,
                    ((fx + dx) % tile_w, NATIVE_H - 1),
                    ((fx + dx) % tile_w, NATIVE_H - 1 - fh),
                )

        # High overhanging foreground canopy clusters strictly capped so bottom stays <= y = 38
        bough_clusters = (
            (cx_tr - 58, 6, 22),
            (cx_tr - 26, 8, 25),
            (cx_tr + 2, 6, 28),
            (cx_tr + 32, 8, 24),
            (cx_tr + 64, 5, 21),
        )
        for bx, by, rad in bough_clusters:
            for wrap_dx in (-tile_w, 0, tile_w):
                px = bx + wrap_dx
                if px + rad < 0 or px - rad >= tile_w:
                    continue
                # Clamp cluster extent strictly to y <= 38 so viewing band y = 42..165 stays open
                r_eff = min(rad, max(6, 38 - by))
                pygame_mod.draw.circle(surf, fol_deep, (px, by + 2), r_eff)
                pygame_mod.draw.circle(surf, fol_dark, (px, by), max(4, r_eff - 3))
                pygame_mod.draw.circle(surf, fol_mid, (px - 2, max(0, by - 3)), max(3, r_eff - 7))
                for _ in range(6):
                    sx = px + int(rng.integers(-r_eff + 3, max(-r_eff + 4, r_eff - 2)))
                    sy = max(0, by + int(rng.integers(-r_eff // 2, max(1, r_eff // 2))))
                    if 0 <= sx < tile_w and 0 <= sy <= 36:
                        surf.set_at((sx, sy), fol_hi)

    # Guarantee hard unobstructed viewing band clearance away from trunks (y = 39..165)
    sorted_trunks = sorted(NEAR_CAMERA_TREES, key=lambda item: item[0])
    cur_x = 0
    for tx, tw in sorted_trunks:
        if tx > cur_x:
            surf.fill((0, 0, 0, 0), pygame_mod.Rect(cur_x, 39, tx - cur_x, 127))
        cur_x = max(cur_x, tx + tw)
    if cur_x < tile_w:
        surf.fill((0, 0, 0, 0), pygame_mod.Rect(cur_x, 39, tile_w - cur_x, 127))

    return surf


def compute_path_edge_contours(tile_w: int = NATIVE_W) -> tuple[np.ndarray, np.ndarray]:
    """Compute seamless periodic organic top and bottom dirt-edge Y contours (+/-2..3 px)."""
    xs = np.arange(tile_w, dtype=np.float64)
    theta = 2.0 * np.pi * xs / float(max(1, tile_w))
    # Multi-harmonic integer-frequency waves guarantee zero seam when wrapping modulo tile_w
    top_wave = (
        1.55 * np.sin(theta * 2.0 + 0.55)
        + 0.95 * np.sin(theta * 5.0 + 1.85)
        + 0.55 * np.cos(theta * 11.0 + 0.30)
        + 0.35 * np.sin(theta * 19.0 + 2.40)
    )
    bot_wave = (
        1.60 * np.sin(theta * 3.0 + 2.15)
        + 0.95 * np.cos(theta * 7.0 + 0.75)
        + 0.50 * np.sin(theta * 13.0 + 1.35)
        + 0.35 * np.cos(theta * 23.0 + 0.60)
    )
    top_dirt_y = np.clip(np.round(10.0 + top_wave), 7, 13).astype(np.int32)
    bot_dirt_y = np.clip(np.round(36.0 + bot_wave), 33, 39).astype(np.int32)
    return top_dirt_y, bot_dirt_y


def _build_forest_path_tile(pygame_mod, tile_w: int = 320):
    """Build seamless Layer 6 (1.00x) dirt/cobble path with organic grass-to-dirt edges."""
    path_h = NATIVE_H - PATH_TOP_Y + 6
    surf = pygame_mod.Surface((tile_w, path_h), pygame_mod.SRCALPHA)
    rng = np.random.default_rng(7927)

    grass_sun = (128, 218, 96, 255)
    grass_hi = (98, 198, 84, 255)
    grass_mid = (52, 144, 62, 255)
    grass_dark = (30, 92, 46, 255)
    moss_blend = (76, 128, 60, 255)
    soil_edge = (114, 92, 54, 255)
    dirt_hi = (196, 152, 102, 255)
    dirt_mid = (162, 118, 76, 255)
    dirt_sh = (122, 84, 52, 255)
    dirt_overhang_sh = (94, 64, 40, 255)
    cobble_hi = (176, 174, 168, 255)
    cobble_mid = (134, 132, 130, 255)
    cobble_sh = (88, 86, 90, 255)

    def _put_px(px: int, py: int, rgba: tuple[int, int, int, int]) -> None:
        if 0 <= py < path_h:
            surf.set_at((px % tile_w, py), rgba)

    top_dirt_y, bot_dirt_y = compute_path_edge_contours(tile_w)
    xs = np.arange(tile_w, dtype=np.float64)
    theta = 2.0 * np.pi * xs / float(max(1, tile_w))
    verge_top_y = np.clip(
        np.round(3.0 + 0.85 * np.sin(theta * 4.0 + 0.9) + 0.45 * np.cos(theta * 11.0 + 1.7)),
        2,
        4,
    ).astype(np.int32)

    # 1) Column-by-column undulating meadow verge, dirt trail & foreground grass bank
    for x in range(tile_w):
        vt = int(verge_top_y[x])
        ty = int(top_dirt_y[x])
        by = int(bot_dirt_y[x])

        # Upper grassy verge with sunlit top crest and shaded overhang lip
        for y in range(vt, ty):
            if y < vt + 2:
                col = grass_hi
            elif y == ty - 1:
                col = grass_dark
            else:
                col = grass_mid
            surf.set_at((x, y), col)

        # Warm dirt trail body with soft earth shading underneath both overhanging grass edges
        for y in range(ty, by):
            if y == ty:
                col = dirt_overhang_sh
            elif y == ty + 1:
                col = dirt_sh
            elif y <= ty + 5:
                col = dirt_hi
            elif y == by - 1:
                col = dirt_overhang_sh
            elif y >= by - 3:
                col = dirt_sh
            else:
                col = dirt_mid
            surf.set_at((x, y), col)

        # Lower foreground meadow bank curving organically along the bottom verge
        for y in range(by, path_h):
            if y == by:
                col = grass_hi
            elif y <= by + 3:
                col = grass_mid
            else:
                col = grass_dark
            surf.set_at((x, y), col)

    # 2) Inlaid pixel cobblestones safely inside the undulating dirt corridor (seamless wrap)
    safe_top = int(np.max(top_dirt_y)) + 2
    safe_bot = int(np.min(bot_dirt_y)) - 2
    for cx in range(6, tile_w, 16):
        cw = int(rng.integers(7, 12))
        ch = int(rng.integers(4, 6))
        max_cy = max(safe_top, safe_bot - ch)
        cy = int(rng.integers(safe_top, max_cy + 1))
        for dx in range(cw):
            px = (cx + dx) % tile_w
            for dy in range(ch):
                _put_px(px, cy + dy + 1, cobble_sh)
            for dy in range(ch - 1):
                _put_px(px, cy + dy, cobble_mid)
            if 1 <= dx <= cw - 2:
                _put_px(px, cy, cobble_hi)

    # 3) Fine dirt pebbles & trail grain strictly inside the organic dirt band
    for _ in range(170):
        px = int(rng.integers(0, tile_w))
        y_lo = int(top_dirt_y[px]) + 2
        y_hi = int(bot_dirt_y[px]) - 2
        if y_hi > y_lo:
            py = int(rng.integers(y_lo, y_hi))
            surf.set_at((px, py), dirt_sh if rng.random() < 0.55 else dirt_hi)

    # 4) Upper verge upward grass tufts & tiny wildflowers
    x_cur = 1
    while x_cur < tile_w:
        vt = int(verge_top_y[x_cur])
        tuft_h = int(rng.integers(1, 4))
        for dy in range(tuft_h):
            _put_px(x_cur, vt - 1 - dy, grass_sun if dy == tuft_h - 1 else grass_hi)
        if x_cur % 26 < 4:
            fl_col = (255, 228, 92, 255) if (x_cur // 26) % 2 == 0 else (246, 138, 178, 255)
            _put_px(x_cur + 1, max(0, vt - 2), fl_col)
        x_cur += int(rng.integers(3, 6))

    # 5) Uneven overhanging grass tufts encroaching downward onto the top dirt edge + earth shadow
    x_cur = 2
    while x_cur < tile_w:
        ty = int(top_dirt_y[x_cur])
        overhang = int(rng.integers(1, 4))
        blade_w = int(rng.integers(1, 3))
        lean_dx = int(rng.choice((-1, 0, 0, 1)))
        for bx in range(blade_w):
            for dy in range(overhang):
                px = x_cur + bx + (lean_dx if dy == overhang - 1 else 0)
                col = grass_hi if (dy == 0 and bx == 0) else grass_mid
                _put_px(px, ty + dy, col)
            # Soft earth shadow pixel tucked directly underneath the overhanging grass tip
            tip_x = x_cur + bx + lean_dx
            _put_px(tip_x, ty + overhang, dirt_overhang_sh)
            if overhang >= 2:
                _put_px(tip_x, ty + overhang + 1, dirt_sh)
        x_cur += int(rng.integers(3, 8))

    # 6) Uneven foreground grass blades & tufts encroaching upward across the bottom dirt edge
    x_cur = 1
    while x_cur < tile_w:
        by = int(bot_dirt_y[x_cur])
        blade_h = int(rng.integers(2, 6))
        lean_dx = int(rng.choice((-1, 0, 0, 1)))
        # Soft shaded earth tuck right beside the grass clump base
        _put_px(x_cur - 1, by - 1, dirt_overhang_sh)
        for dy in range(blade_h):
            shift = lean_dx if dy >= blade_h - 2 else 0
            if dy == blade_h - 1:
                col = grass_sun
            elif dy >= blade_h - 2:
                col = grass_hi
            else:
                col = grass_mid
            _put_px(x_cur + shift, by - 1 - dy, col)
        # Companion shorter tuft blade for lush organic clusters
        if rng.random() < 0.55:
            comp_h = max(1, blade_h - int(rng.integers(1, 3)))
            for dy in range(comp_h):
                _put_px(x_cur + 1, by - 1 - dy, grass_hi if dy == comp_h - 1 else grass_mid)
        x_cur += int(rng.integers(3, 7))

    # 7) Scattered dirt/moss transition pixels along both top & bottom verges
    for _ in range(135):
        px = int(rng.integers(0, tile_w))
        ty = int(top_dirt_y[px])
        off = int(rng.integers(-2, 3))
        py = ty + off
        if off < 0:
            # Tiny specks of soil/moss peeking through upper grass edge
            _put_px(px, py, moss_blend if rng.random() < 0.62 else soil_edge)
        else:
            # Mossy loam & clover specks transitioning into the soil margin
            r_val = float(rng.random())
            if r_val < 0.42:
                _put_px(px, py, moss_blend)
            elif r_val < 0.76:
                _put_px(px, py, soil_edge)
            else:
                _put_px(px, py, dirt_overhang_sh)

    for _ in range(145):
        px = int(rng.integers(0, tile_w))
        by = int(bot_dirt_y[px])
        off = int(rng.integers(-2, 3))
        py = by + off
        if off >= 0:
            # Scattered soil/moss flecks breaking up the foreground grass lip
            _put_px(px, py, moss_blend if rng.random() < 0.65 else soil_edge)
        else:
            r_val = float(rng.random())
            if r_val < 0.40:
                _put_px(px, py, moss_blend)
            elif r_val < 0.74:
                _put_px(px, py, soil_edge)
            else:
                _put_px(px, py, dirt_sh)

    return surf


# ---------------------------------------------------------------------------
# Native 320x240 Parallax Forest Pixel-Art Renderer
# ---------------------------------------------------------------------------


class ForestSprintRenderer:  # pylint: disable=too-many-instance-attributes
    """Procedural 320x240 7-layer parallax forest pixel-art renderer w/ nearest-neighbor upscale."""

    def __init__(
        self,
        pygame_mod,
        audio: ForestAudioData,
        sim: ForestSimCache,
        out_width: int = PREVIEW_W,
        out_height: int = PREVIEW_H,
    ) -> None:
        self.pg = pygame_mod
        self.audio = audio
        self.sim = sim
        self.out_w = int(out_width)
        self.out_h = int(out_height)

        # Native 320x240 pixel canvas + output surface (integer nearest-neighbor scaled)
        self.canvas = pygame_mod.Surface((NATIVE_W, NATIVE_H))
        self.output_surf = pygame_mod.Surface((self.out_w, self.out_h))

        # Procedural sprites & static tree/path parallax tiles
        self.char_frames_sprint = build_character_sprites(pygame_mod, posture="sprint")
        self.char_frames_stroll = build_character_sprites(pygame_mod, posture="stroll")
        self.char_frames = self.char_frames_sprint
        self.bird_sprites_by_layer = build_layered_bird_sprites(pygame_mod)
        self.bird_sprites = self.bird_sprites_by_layer["trailside"]
        self.leaf_sprites = build_leaf_sprites(pygame_mod)
        self.fore_trees_tile = _build_foreground_trees_tile(pygame_mod, tile_w=NATIVE_W)
        self.near_trees_tile = _build_near_camera_trees_tile(pygame_mod, tile_w=NEAR_TREE_TILE_W)
        self.path_tile = _build_forest_path_tile(pygame_mod, tile_w=NATIVE_W)

        # Deterministic mountain silhouette profile (Layer 2, 0.06x, seamless 320px wrap)
        xs = np.arange(NATIVE_W, dtype=np.float64)
        mtn_wave = (
            18.0 * np.sin(2.0 * np.pi * xs / NATIVE_W * 2.0 + 0.4)
            + 12.0 * np.sin(2.0 * np.pi * xs / NATIVE_W * 5.0 + 1.6)
            + 6.0 * np.cos(2.0 * np.pi * xs / NATIVE_W * 9.0 + 0.2)
        )
        # Quantize to crisp 2-pixel stair-stepped ridges
        self.mtn_heights = (132.0 - np.round(mtn_wave / 2.0) * 2.0).astype(np.int32)

        # Far horizon pine/deciduous forest treeline descriptors (Layer 3, 0.22x, seamless 320px wrap)
        rng = np.random.default_rng(7933)
        self.mid_trees: list[tuple[int, int, int, str]] = []
        for idx in range(18):
            tx = int(round(idx * (NATIVE_W / 18.0) + float(rng.uniform(-4.0, 4.0)))) % NATIVE_W
            th = int(rng.integers(42, 74))
            tw = int(rng.integers(18, 30))
            kind = "pine" if (idx % 3 != 1) else "deciduous"
            self.mid_trees.append((tx, tw, th, kind))

        # Pixel cloud specs (Layer 1, 0.12x): (x0, y, w, h)
        self.clouds: tuple[tuple[int, int, int, int], ...] = (
            (22, 28, 44, 14),
            (108, 44, 34, 11),
            (188, 24, 52, 15),
            (268, 40, 38, 12),
        )

        # Crisp pixel bitmap font fallback for brief intro/outro title card
        self.title_font = pygame_mod.font.SysFont("monospace", 16, bold=True)
        self.sub_font = pygame_mod.font.SysFont("monospace", 9, bold=True)

    def _palette_at(self, frame_idx: int) -> ForestPalette:
        """Return smoothly blended stage palette for frame_idx."""
        p_a = STAGE_PALETTES[int(self.audio.section_a[frame_idx])]
        p_b = STAGE_PALETTES[int(self.audio.section_b[frame_idx])]
        w = float(self.audio.section_blend[frame_idx])
        if w <= 1e-4:
            return p_a
        return _blend_palette(p_a, p_b, w)

    def _draw_sky_and_clouds(
        self,
        pal: ForestPalette,
        scroll: float,
        bass: float,
        bd: float,
    ) -> None:
        """Layer 1 (0.12x): crisp banded pixel sky, pulsing sun & drifting pixel clouds."""
        # Banded retro sky gradient (4-pixel horizontal bands with crisp pixel dithering)
        horizon_y = 166
        band_h = 4
        for y in range(0, horizon_y, band_h):
            u = y / float(horizon_y)
            if u < 0.55:
                col = _lerp_rgb(pal.sky_top, pal.sky_mid, u / 0.55)
            else:
                col = _lerp_rgb(pal.sky_mid, pal.sky_horizon, (u - 0.55) / 0.45)
            self.pg.draw.rect(self.canvas, col, (0, y, NATIVE_W, band_h))
        self.pg.draw.rect(self.canvas, pal.sky_horizon, (0, horizon_y, NATIVE_W, NATIVE_H - horizon_y))

        # Pixel sun with 1x bass-synced subtle warm halo
        sun_x = 248
        sun_y = 48 + int(round(bd * 8.0))
        sun_r = 12 + int(round(bass * 2.0 + bd * 2.0))
        self.pg.draw.circle(self.canvas, pal.sun_glow, (sun_x, sun_y), sun_r + 5)
        self.pg.draw.circle(self.canvas, pal.sun_core, (sun_x, sun_y), sun_r)

        # Golden sunlit clearing diagonal light shafts during Bars 33-56 breakdown
        if bd > 0.08:
            beam_surf = self.pg.Surface((NATIVE_W, NATIVE_H), self.pg.SRCALPHA)
            alpha = int(round(min(68.0, 56.0 * bd)))
            beam_col = (255, 244, 186, alpha)
            for bx in (56, 142, 224):
                pts = ((bx, 0), (bx + 28, 0), (bx - 22, PATH_TOP_Y + 8), (bx - 48, PATH_TOP_Y + 8))
                self.pg.draw.polygon(beam_surf, beam_col, pts)
            self.canvas.blit(beam_surf, (0, 0))

        # Layer 1 drifting pixel clouds at 0.12x parallax speed
        cloud_shift = int(round(scroll * PARALLAX_CLOUD_SPEED))
        for cx0, cy, cw, ch in self.clouds:
            cx = (cx0 - cloud_shift) % (NATIVE_W + 64) - 48
            # Bottom shaded cloud pixels
            self.pg.draw.rect(self.canvas, pal.cloud_sh, (cx + 2, cy + ch // 2, cw - 4, ch // 2 + 2))
            # Crisp stepped cloud puffs
            self.pg.draw.rect(self.canvas, pal.cloud_hi, (cx, cy + 4, cw, ch - 4))
            self.pg.draw.rect(self.canvas, pal.cloud_hi, (cx + 6, cy, cw // 2, ch - 2))
            self.pg.draw.rect(self.canvas, pal.cloud_hi, (cx + cw // 2 - 2, cy + 2, cw // 3 + 4, ch - 3))

    def _draw_mountains(self, pal: ForestPalette, scroll: float) -> None:
        """Layer 2 (0.06x): distant layered pixel-art mountain range."""
        shift = int(round(scroll * PARALLAX_MOUNTAIN_SPEED)) % NATIVE_W
        base_y = PATH_TOP_Y
        for x in range(0, NATIVE_W, 2):
            h_y = int(self.mtn_heights[(x + shift) % NATIVE_W])
            self.pg.draw.rect(self.canvas, pal.mtn_far, (x, h_y, 2, base_y - h_y))
            # Sunlit eastern ridge highlight on right-facing slopes
            next_y = int(self.mtn_heights[(x + shift + 2) % NATIVE_W])
            if next_y > h_y:
                self.pg.draw.rect(self.canvas, pal.mtn_hi, (x, h_y, 2, min(10, base_y - h_y)))

    def _draw_midground_forest(self, pal: ForestPalette, scroll: float, sway_px: int) -> None:
        """Layer 3 (0.22x): far horizon continuous pine & deciduous treeline silhouette."""
        shift = int(round(scroll * PARALLAX_FAR_FOREST_SPEED)) % NATIVE_W
        base_y = PATH_TOP_Y + 4
        # Solid lower forest wall behind trunks
        self.pg.draw.rect(self.canvas, pal.mid_tree_dark, (0, base_y - 34, NATIVE_W, 38))

        for tx0, tw, th, kind in self.mid_trees:
            tx = (tx0 - shift) % NATIVE_W
            for wrap_dx in (-NATIVE_W, 0, NATIVE_W):
                cx = tx + wrap_dx
                if cx + tw < 0 or cx - tw >= NATIVE_W:
                    continue
                top_y = base_y - th
                if kind == "pine":
                    # Stepped 3-tier pixel evergreen silhouette
                    for tier in range(3):
                        ty0 = top_y + tier * (th // 4)
                        tier_w = (tw // 2) + tier * 5
                        tier_h = th // 3 + 6
                        pts = (
                            (cx + sway_px, ty0),
                            (cx - tier_w, ty0 + tier_h),
                            (cx + tier_w, ty0 + tier_h),
                        )
                        self.pg.draw.polygon(self.canvas, pal.mid_tree_dark, pts)
                        hi_pts = (
                            (cx + sway_px, ty0),
                            (cx + 1, ty0 + tier_h),
                            (cx + tier_w - 2, ty0 + tier_h),
                        )
                        self.pg.draw.polygon(self.canvas, pal.mid_tree_hi, hi_pts)
                else:
                    # Rounded pixel deciduous crown + silhouette trunk
                    rad = tw // 2 + 2
                    self.pg.draw.rect(self.canvas, pal.mid_tree_dark, (cx - 2, top_y + rad, 5, th - rad))
                    self.pg.draw.circle(self.canvas, pal.mid_tree_dark, (cx + sway_px, top_y + rad), rad)
                    self.pg.draw.circle(
                        self.canvas, pal.mid_tree_hi, (cx + sway_px + 2, top_y + rad - 2), max(4, rad - 3)
                    )

    def _draw_mid_far_lone_trees(self, pal: ForestPalette, scroll: float, sway_px: int) -> None:
        """Layer 4 (0.45x): sparse widely spaced mid-far lone trees (crown tops y=95..115)."""
        shift = int(round(scroll * PARALLAX_MID_FAR_TREE_SPEED)) % MID_FAR_TILE_W
        base_y = PATH_TOP_Y + 2
        # Desaturated atmospheric mid-green/blue-tinted shading blended lightly toward horizon haze
        trunk_sh = _lerp_rgb((56, 62, 60), pal.sky_horizon, 0.14)
        trunk_hi = _lerp_rgb((78, 86, 78), pal.sky_horizon, 0.14)
        fol_sh = _lerp_rgb((30, 82, 74), pal.mtn_far, 0.22)
        fol_mid = _lerp_rgb((50, 114, 92), pal.sky_horizon, 0.14)
        fol_hi = _lerp_rgb((82, 148, 114), pal.sky_horizon, 0.16)

        for tx0, tw, crown_top_y, rad, kind in MID_FAR_LONE_TREES:
            tx = (tx0 - shift) % MID_FAR_TILE_W
            for wrap_dx in (-MID_FAR_TILE_W, 0, MID_FAR_TILE_W):
                cx = tx + wrap_dx
                if cx + rad + 12 < 0 or cx - rad - 12 >= NATIVE_W:
                    continue
                if kind == "pine":
                    # Atmospheric slender lone pine/cedar landmark
                    trunk_top = crown_top_y + rad * 2
                    self.pg.draw.rect(
                        self.canvas, trunk_sh, (cx - tw // 2, trunk_top, tw, base_y - trunk_top)
                    )
                    self.pg.draw.rect(
                        self.canvas, trunk_hi, (cx - tw // 2 + 1, trunk_top, max(1, tw // 3), base_y - trunk_top)
                    )
                    tier_span = max(14, (base_y - 26 - crown_top_y) // 3)
                    for tier in range(3):
                        ty0 = crown_top_y + tier * (tier_span - 3)
                        half_w = rad // 2 + 4 + tier * 5
                        th_t = tier_span + 6
                        pts = (
                            (cx + sway_px, ty0),
                            (cx - half_w, ty0 + th_t),
                            (cx + half_w, ty0 + th_t),
                        )
                        self.pg.draw.polygon(self.canvas, fol_sh, pts)
                        hi_pts = (
                            (cx + sway_px, ty0),
                            (cx + 1, ty0 + th_t),
                            (cx + half_w - 2, ty0 + th_t),
                        )
                        self.pg.draw.polygon(self.canvas, fol_mid, hi_pts)
                        rim_pts = (
                            (cx + sway_px, ty0),
                            (cx + half_w // 2, ty0 + th_t - 2),
                            (cx + half_w - 2, ty0 + th_t),
                        )
                        self.pg.draw.polygon(self.canvas, fol_hi, rim_pts)
                else:
                    # Atmospheric lone deciduous clearing tree
                    crown_cy = crown_top_y + rad
                    self.pg.draw.rect(
                        self.canvas, trunk_sh, (cx - tw // 2, crown_cy + 4, tw, base_y - (crown_cy + 4))
                    )
                    self.pg.draw.rect(
                        self.canvas,
                        trunk_hi,
                        (cx - tw // 2 + 1, crown_cy + 4, max(2, tw // 3), base_y - (crown_cy + 4)),
                    )
                    # Subtle mid-distance forked boughs
                    self.pg.draw.line(self.canvas, trunk_sh, (cx, crown_cy + 12), (cx - 10, crown_cy + 1), 2)
                    self.pg.draw.line(self.canvas, trunk_sh, (cx, crown_cy + 10), (cx + 11, crown_cy), 2)
                    # Softly layered atmospheric crown lobes
                    for lx, ly, lrad in (
                        (cx - rad // 2, crown_cy + 5, max(9, rad - 6)),
                        (cx + rad // 2, crown_cy + 4, max(9, rad - 5)),
                        (cx, crown_cy, rad),
                    ):
                        self.pg.draw.circle(self.canvas, fol_sh, (lx + sway_px, ly + 3), lrad)
                        self.pg.draw.circle(self.canvas, fol_mid, (lx + sway_px, ly), max(4, lrad - 3))
                        self.pg.draw.circle(
                            self.canvas, fol_hi, (lx + sway_px + 2, ly - 3), max(3, lrad - 7)
                        )

    def _blit_scrolling_tile(self, tile, scroll_px: float, y_pos: int) -> None:
        """Blit a seamless 320px tile wrapped horizontally at integer pixel scroll_px."""
        w = tile.get_width()
        ox = int(round(scroll_px)) % w
        self.canvas.blit(tile, (-ox, y_pos))
        if ox > 0:
            self.canvas.blit(tile, (w - ox, y_pos))

    def _draw_character(self, frame_idx: int) -> None:
        """Draw the 6-frame 16x24 articulated walk/run character grounded cleanly on the path."""
        stride_idx = int(math.floor(float(self.sim.stride_phase[frame_idx]))) % NUM_CHAR_FRAMES
        bd = float(self.audio.breakdown_mask[frame_idx])
        frames = self.char_frames_stroll if bd >= 0.5 else self.char_frames_sprint

        # Grounded baseline (no artificial whole-sprite vertical bounce; passing rise is baked in)
        cx = CHARACTER_X
        cy = PATH_GROUND_Y - CHARACTER_H

        # Crisp pixel ground shadow adapting subtly between extended stride & passing stance
        is_passing = stride_idx in (1, 4)
        sh_w = 10 if is_passing else 13
        self.pg.draw.ellipse(
            self.canvas,
            (62, 46, 32),
            (cx + (CHARACTER_W - sh_w) // 2, PATH_GROUND_Y - 2, sh_w, 4),
        )
        self.canvas.blit(frames[stride_idx], (cx, cy))

    def _draw_bird_layer(self, frame_idx: int, layer: str) -> None:
        """Draw depth-scaled startled 2-frame pixel birds belonging to one tree parallax layer."""
        if layer == "mid_far":
            birds = self.sim.mid_far_birds_by_frame[frame_idx]
        elif layer == "near":
            birds = self.sim.near_birds_by_frame[frame_idx]
        else:
            birds = self.sim.trailside_birds_by_frame[frame_idx]

        bank = self.bird_sprites_by_layer[layer]
        for bird in birds:
            pair = bank[bird.palette_id % len(bank)]
            sprites = pair[0] if bird.facing_right else pair[1]
            spr = sprites[bird.wing_frame % 2]
            self.canvas.blit(spr, (int(round(bird.x)), int(round(bird.y))))

    def _draw_leaves(self, frame_idx: int) -> None:
        """Draw sparse audio-reactive fluttering canopy leaves (80% reduced density)."""
        for leaf in self.sim.leaves_by_frame[frame_idx]:
            pair = self.leaf_sprites[leaf.color_id % len(self.leaf_sprites)]
            spr = pair[leaf.flip_frame % 2]
            self.canvas.blit(spr, (int(round(leaf.x)), int(round(leaf.y))))

    def _draw_birds_and_leaves(self, frame_idx: int) -> None:
        """Draw all bird layers and falling leaves (helper retained for compatibility)."""
        self._draw_bird_layer(frame_idx, "mid_far")
        self._draw_bird_layer(frame_idx, "trailside")
        self._draw_leaves(frame_idx)
        self._draw_bird_layer(frame_idx, "near")

    def _draw_title_overlay(self, t_sec: float) -> None:
        """Draw brief pixel-crisp intro (0-4.5s) & outro title card fading cleanly out."""
        dur = max(1.0, self.audio.duration_sec)
        alpha = 0.0
        if t_sec < 4.5:
            fade_in = min(1.0, t_sec / 0.6)
            fade_out = min(1.0, max(0.0, (4.5 - t_sec) / 0.9))
            alpha = fade_in * fade_out
        elif dur - t_sec < 4.5:
            rem = max(0.0, dur - t_sec)
            fade_in = min(1.0, max(0.0, (4.5 - rem) / 0.9))
            fade_out = min(1.0, rem / 0.8)
            alpha = fade_in * fade_out

        if alpha <= 0.02:
            return

        a_int = int(round(255.0 * alpha))
        title_s = self.title_font.render(self.audio.title_display, False, (255, 250, 214))
        shadow_s = self.title_font.render(self.audio.title_display, False, (20, 34, 28))
        sub_s = self.sub_font.render(self.audio.subtitle_display, False, (226, 246, 234))

        for surf in (title_s, shadow_s, sub_s):
            surf.set_alpha(a_int)

        tx = (NATIVE_W - title_s.get_width()) // 2
        ty = 64
        self.canvas.blit(shadow_s, (tx + 1, ty + 1))
        self.canvas.blit(title_s, (tx, ty))
        sx = (NATIVE_W - sub_s.get_width()) // 2
        self.canvas.blit(sub_s, (sx, ty + 20))

    def render_native_frame(self, frame_idx: int):
        """Render frame_idx onto the crisp native 320x240 pixel-art Surface."""
        f = max(0, min(self.audio.total_frames - 1, int(frame_idx)))
        t_sec = f / float(max(1, self.audio.fps))
        scroll = float(self.sim.scroll_x[f])
        bass = float(self.audio.bass_rms[f])
        bd = float(self.audio.breakdown_mask[f])
        beat_1x = float(self.audio.beat_phase_1x[f])
        pal = self._palette_at(f)

        # Gentle 1x beat-synced breeze sway for forest layers
        sway_px = int(round(math.sin(beat_1x * 2.0 * math.pi) * (1.0 + 0.8 * bass)))

        # Layer 1 (0.12x): Sky + sun + pixel clouds
        self._draw_sky_and_clouds(pal, scroll, bass, bd)
        # Layer 2 (0.06x): Distant mountain range
        self._draw_mountains(pal, scroll)
        # Layer 3 (0.22x): Far horizon continuous treeline silhouette
        self._draw_midground_forest(pal, scroll, sway_px)
        # Layer 4 (0.45x): Sparse mid-far lone trees + 3x2 px silhouette birds behind trailside trees
        self._draw_mid_far_lone_trees(pal, scroll, sway_px)
        self._draw_bird_layer(f, "mid_far")
        # Layer 5 (0.85x): Main trailside trees (tops y=48..72) + 5x3 px birds + sparse falling leaves
        self._blit_scrolling_tile(self.fore_trees_tile, scroll * PARALLAX_FORE_TREE_SPEED, 0)
        self._draw_bird_layer(f, "trailside")
        self._draw_leaves(f)
        # Layer 6 (1.00x): Scrolling dirt/cobble forest path + 6-frame articulated walker
        self._blit_scrolling_tile(self.path_tile, scroll * PARALLAX_PATH_SPEED, PATH_TOP_Y - 2)
        self._draw_character(f)
        # Layer 7 (1.35x): Near-camera framing trees (drawn in front of path & walker) + 7x4 px birds
        self._blit_scrolling_tile(self.near_trees_tile, scroll * PARALLAX_NEAR_TREE_SPEED, 0)
        self._draw_bird_layer(f, "near")
        # Clean brief intro/outro title overlay
        self._draw_title_overlay(t_sec)
        return self.canvas

    def render_frame(self, frame_idx: int):
        """Render frame_idx at 320x240 and nearest-neighbor upscale to (out_w, out_h)."""
        native = self.render_native_frame(frame_idx)
        if self.out_w == NATIVE_W and self.out_h == NATIVE_H:
            return native
        self.pg.transform.scale(native, (self.out_w, self.out_h), self.output_surf)
        return self.output_surf


# ---------------------------------------------------------------------------
# Pipeline Loader, Live Preview (--visualize) & Offline MP4 Export (--export-video)
# ---------------------------------------------------------------------------


def _load_forest_pipeline(
    pygame_mod,
    track_name: str = "forest_sprint",
    out_width: int = PREVIEW_W,
    out_height: int = PREVIEW_H,
    fps: int = PREVIEW_FPS,
) -> tuple[ForestSprintRenderer, np.ndarray, int, Path]:
    """Load master.ogg, optional stems, arrangement_map.json & initialize pixel-art renderer."""
    audio_path = track_master_ogg(track_name)
    map_path = track_map_path(track_name)
    if not audio_path.exists() or not map_path.exists():
        raise FileNotFoundError(
            f"Missing {audio_path} or {map_path}; render first with: "
            f"python3 main.py --track {track_name} --render --stems"
        )
    with map_path.open(encoding="utf-8") as fh:
        amap = json.load(fh)

    stereo, mono, sr = load_audio_stereo_and_mono(audio_path, sample_rate=SAMPLE_RATE)
    stems = _load_optional_forest_stems(track_name)
    adata = extract_forest_audio_data(
        mono,
        sr,
        amap,
        fps=fps,
        bass_mono=stems.get("bass"),
        lead_mono=stems.get("lead_pulse"),
        arp_mono=stems.get("chip_arp_sparkle"),
        drums_mono=stems.get("drums_chip"),
    )
    sim = simulate_forest_world(adata)
    renderer = ForestSprintRenderer(
        pygame_mod, adata, sim, out_width=out_width, out_height=out_height
    )
    return renderer, stereo, sr, audio_path


def run_visualizer(track_name: str = "forest_sprint") -> int:
    """Launch 960x720 (3x nearest-neighbor from 320x240) live pixel-art forest preview."""
    # pylint: disable=import-outside-toplevel,no-member
    import pygame

    from player import Deck

    try:
        pygame.mixer.pre_init(SAMPLE_RATE, -16, 2, 1024)
        pygame.init()
        renderer, stereo, sr, _ = _load_forest_pipeline(
            pygame,
            track_name=track_name,
            out_width=PREVIEW_W,
            out_height=PREVIEW_H,
            fps=PREVIEW_FPS,
        )
    except FileNotFoundError as exc:
        print(exc)
        return 1

    screen = pygame.display.set_mode((PREVIEW_W, PREVIEW_H))
    pygame.display.set_caption("Forest Sprint — 2D Parallax Pixel-Art Visualizer")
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
        frame_idx = min(
            renderer.audio.total_frames - 1,
            int((cur_sample / float(sr)) * PREVIEW_FPS),
        )

        frame_surf = renderer.render_frame(frame_idx)
        screen.blit(frame_surf, (0, 0))
        pygame.display.flip()
        clock.tick(PREVIEW_FPS)

    deck.pause()
    pygame.quit()
    return 0


def export_video(
    track_name: str = "forest_sprint",
    output_path: Path | None = None,
    max_duration: float | None = None,
) -> int:
    """Deterministically render 1280x960 (4x from 320x240) @ 30 FPS MP4 via ffmpeg."""
    if shutil.which("ffmpeg") is None:
        print("Error: ffmpeg is not installed or not found on PATH.")
        return 1

    if "DISPLAY" not in os.environ and "SDL_VIDEODRIVER" not in os.environ:
        os.environ["SDL_VIDEODRIVER"] = "dummy"
    os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

    # pylint: disable=import-outside-toplevel,no-member
    import pygame

    pygame.init()
    try:
        renderer, _, _, audio_path = _load_forest_pipeline(
            pygame,
            track_name=track_name,
            out_width=EXPORT_W,
            out_height=EXPORT_H,
            fps=EXPORT_FPS,
        )
    except FileNotFoundError as exc:
        print(exc)
        pygame.quit()
        return 1

    out_dir = track_output_dir(track_name)
    out_dir.mkdir(parents=True, exist_ok=True)
    mp4_path = output_path if output_path is not None else (out_dir / f"{track_name}.mp4")

    total_frames = renderer.audio.total_frames
    if max_duration is not None and max_duration > 0.0:
        total_frames = min(total_frames, max(1, int(round(max_duration * EXPORT_FPS))))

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
        str(EXPORT_FPS),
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
        f"Exporting {mp4_path} ({NATIVE_W}x{NATIVE_H} -> {EXPORT_W}x{EXPORT_H} @ {EXPORT_FPS} FPS, "
        f"{total_frames} frames / {format_timestamp(total_frames / float(EXPORT_FPS))})..."
    )
    t_start = time.monotonic()

    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
        assert proc.stdin is not None
        try:
            for frame_idx in range(total_frames):
                surf = renderer.render_frame(frame_idx)
                proc.stdin.write(pygame.image.tobytes(surf, "RGB"))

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
        description="2D Parallax Forest Pixel-Art Visualizer & MP4 Exporter for Forest Sprint."
    )
    parser.add_argument(
        "--track",
        default="forest_sprint",
        help="Track name to visualize or export (default: forest_sprint)",
    )
    parser.add_argument(
        "--export-video",
        action="store_true",
        help="Export 1280x960 @ 30 FPS MP4 via ffmpeg instead of live preview.",
    )
    parser.add_argument(
        "--duration",
        type=float,
        default=None,
        help="Optional duration cap in seconds for quick export tests.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint when running visualizer_forest_sprint.py directly."""
    args = _parse_args(argv)
    if args.export_video:
        return export_video(track_name=args.track, max_duration=args.duration)
    return run_visualizer(track_name=args.track)


if __name__ == "__main__":
    sys.exit(main())
