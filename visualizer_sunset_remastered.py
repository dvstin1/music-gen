#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-SA-4.0
# Copyright 2026 Dustin Massop
"""High-detail offline-friendly 3D Pacific Northwest coastal sunset visualizer.

Dedicated visualizer for ``sunset_remastered`` (130 BPM, 160 bars, 04:55).
Features a locked-off tripod camera framing a Pacific Northwest rocky cove at
golden hour / twilight:
  - Low setting sun just above the horizon with ordered 4x4 Bayer dithering
    eliminating sky/water gradient banding.
  - Multi-layered slow-drifting wispy clouds catching fiery orange/pink
    under-lighting and twilight shadow tops, subtly shifting tint across
    ``arrangement_map.json`` sections.
  - Pre-compiled static 3D coastal geometry (right-side rocky headland topped
    with dense jagged PNW evergreens, distant left tree-covered sea stacks,
    weathered foreground driftwood logs/branches, coastal boulders, and beach
    scrub tufts) baked once at initialization so memory stays flat across long
    renders.
  - Vectorized NumPy high-density 3D ocean & wet-sand swash mesh (41,600+
    triangles in export mode) driven by layered Gerstner swells, white-capped
    crests, translucent receding swash sheets, and 16-band FFT spectrum-locked
    capillary ripples shimmering along the golden sun reflection path.
"""
# pylint: disable=too-many-lines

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
from typing import Any

import numpy as np

from audio_io import load_audio_stereo_and_mono
from config import (
    SAMPLE_RATE,
    format_timestamp,
    track_map_path,
    track_master_ogg,
    track_output_dir,
)

# ---------------------------------------------------------------------------
# Display, Quality Presets & Locked-Off Tripod Camera Constants
# ---------------------------------------------------------------------------

DEFAULT_TRACK_NAME: str = "sunset_remastered"
PREVIEW_W: int = 960
PREVIEW_H: int = 720
PREVIEW_FPS: int = 30
EXPORT_W: int = 1280
EXPORT_H: int = 960
EXPORT_FPS: int = 30
DEFAULT_BPM: float = 130.0
DEFAULT_TOTAL_BARS: int = 160

N_SPECTRUM_BANDS: int = 16
FFT_WINDOW_SIZE: int = 2048

# Optional stems from output/sunset_remastered/ (graceful fallback to master.ogg)
STEM_FILES: dict[str, tuple[str, ...]] = {
    "bass": ("stem_bass.ogg", "stem_sub_bass.ogg"),
    "kick_snare": ("stem_kick_snare.ogg",),
    "perc_hats": ("stem_perc_hats.ogg",),
    "cowbell_lead": ("stem_cowbell_lead.ogg",),
    "counter_atmo": ("stem_counter_atmo.ogg",),
}

# Strictly locked-off tripod camera (zero movement or shake across every frame)
CAMERA_POS: np.ndarray = np.array([0.0, 4.35, 0.0], dtype=np.float32)
CAMERA_TARGET: np.ndarray = np.array([0.0, 2.30, 60.0], dtype=np.float32)
CAMERA_UP: np.ndarray = np.array([0.0, 1.0, 0.0], dtype=np.float32)
CAMERA_FOCAL_RATIO: float = 0.90  # focal = 0.90 * height

# Setting sun world direction (slightly left-of-center, just above ocean horizon)
SUN_AZIMUTH_X: float = -0.105
SUN_BASE_ELEV: float = 0.041
SUN_END_ELEV: float = 0.029

# Depth boundary (meters) separating far/mid ocean behind right headland vs near surf in front
HEADLAND_OCEAN_SPLIT_Z: float = 36.5


@dataclass(frozen=True)
class QualityPreset:  # pylint: disable=too-many-instance-attributes
    """Mesh density and static-bake supersampling profile for preview vs export."""

    name: str
    ocean_rows: int
    ocean_cols: int
    headland_u: int
    headland_v: int
    tree_count: int
    tree_tiers: int
    seastack_detail: int
    boulder_subdiv: int
    driftwood_segs: int
    scrub_count: int
    static_supersample: int

    @property
    def ocean_triangle_count(self) -> int:
        """Exact triangle count of the structured ocean & wet-sand swash mesh."""
        return 2 * (self.ocean_rows - 1) * (self.ocean_cols - 1)


QUALITY_PRESETS: dict[str, QualityPreset] = {
    "preview": QualityPreset(
        name="preview",
        ocean_rows=71,
        ocean_cols=81,  # 11,200 ocean/swash triangles
        headland_u=32,
        headland_v=18,
        tree_count=38,
        tree_tiers=5,
        seastack_detail=12,
        boulder_subdiv=1,
        driftwood_segs=10,
        scrub_count=20,
        static_supersample=1,
    ),
    "export": QualityPreset(
        name="export",
        ocean_rows=131,
        ocean_cols=161,  # 41,600 ocean/swash triangles (15x-25x retro detail overall)
        headland_u=56,
        headland_v=30,
        tree_count=62,
        tree_tiers=7,
        seastack_detail=18,
        boulder_subdiv=2,
        driftwood_segs=16,
        scrub_count=34,
        static_supersample=2,
    ),
    "ultra": QualityPreset(
        name="ultra",
        ocean_rows=161,
        ocean_cols=201,  # 64,000 ocean/swash triangles
        headland_u=68,
        headland_v=36,
        tree_count=76,
        tree_tiers=8,
        seastack_detail=22,
        boulder_subdiv=2,
        driftwood_segs=20,
        scrub_count=42,
        static_supersample=2,
    ),
}


def get_quality_preset(quality: str) -> QualityPreset:
    """Resolve a quality preset name ('preview', 'export', 'ultra')."""
    key = quality.strip().lower()
    if key not in QUALITY_PRESETS:
        valid = ", ".join(sorted(QUALITY_PRESETS))
        raise ValueError(f"Unknown quality preset {quality!r}. Choose from: {valid}")
    return QUALITY_PRESETS[key]


def build_fixed_camera_basis() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return constant orthonormal (right, up, forward) basis for the locked tripod camera."""
    fwd = CAMERA_TARGET - CAMERA_POS
    fwd = (fwd / np.linalg.norm(fwd)).astype(np.float32)
    right = np.cross(CAMERA_UP, fwd).astype(np.float32)
    right = (right / np.linalg.norm(right)).astype(np.float32)
    up = np.cross(fwd, right).astype(np.float32)
    up = (up / np.linalg.norm(up)).astype(np.float32)
    return right, up, fwd


def build_fixed_camera_matrix() -> np.ndarray:
    """Return constant 3x3 world-to-camera rotation matrix [right; up; forward]."""
    right, up, fwd = build_fixed_camera_basis()
    return np.vstack((right, up, fwd)).astype(np.float32)


# ---------------------------------------------------------------------------
# Sunset Section Atmospheric Palettes (Smooth Crossfade Across Song Sections)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SunsetPalette:  # pylint: disable=too-many-instance-attributes
    """Warm golden-hour -> fiery sunset -> dusty-pink -> deep twilight palette."""

    zenith_rgb: tuple[float, float, float]
    upper_sky_rgb: tuple[float, float, float]
    mid_sky_rgb: tuple[float, float, float]
    horizon_rgb: tuple[float, float, float]
    sun_core_rgb: tuple[float, float, float]
    sun_glow_rgb: tuple[float, float, float]
    cloud_lit_rgb: tuple[float, float, float]
    cloud_shadow_rgb: tuple[float, float, float]
    water_deep_rgb: tuple[float, float, float]
    sand_wet_rgb: tuple[float, float, float]
    foam_rgb: tuple[float, float, float]
    rim_tint_rgb: tuple[float, float, float]


# 7 curated atmospheric moods aligned with sunset_remastered's 7 sections
SECTION_PALETTES: tuple[SunsetPalette, ...] = (
    # 0: Sunset Radio Intro — golden-apricot horizon, dusty rose mid-sky, twilight indigo zenith
    SunsetPalette(
        zenith_rgb=(20.0, 26.0, 62.0),
        upper_sky_rgb=(66.0, 50.0, 96.0),
        mid_sky_rgb=(194.0, 102.0, 104.0),
        horizon_rgb=(252.0, 178.0, 92.0),
        sun_core_rgb=(255.0, 246.0, 210.0),
        sun_glow_rgb=(255.0, 168.0, 74.0),
        cloud_lit_rgb=(254.0, 152.0, 96.0),
        cloud_shadow_rgb=(58.0, 44.0, 78.0),
        water_deep_rgb=(22.0, 32.0, 54.0),
        sand_wet_rgb=(36.0, 28.0, 34.0),
        foam_rgb=(246.0, 214.0, 184.0),
        rim_tint_rgb=(255.0, 164.0, 86.0),
    ),
    # 1: Groove Lock — deepening amber-orange horizon, vibrant tangerine clouds
    SunsetPalette(
        zenith_rgb=(18.0, 22.0, 58.0),
        upper_sky_rgb=(74.0, 46.0, 98.0),
        mid_sky_rgb=(210.0, 98.0, 94.0),
        horizon_rgb=(255.0, 164.0, 76.0),
        sun_core_rgb=(255.0, 244.0, 200.0),
        sun_glow_rgb=(255.0, 148.0, 62.0),
        cloud_lit_rgb=(255.0, 138.0, 82.0),
        cloud_shadow_rgb=(54.0, 38.0, 74.0),
        water_deep_rgb=(20.0, 28.0, 50.0),
        sand_wet_rgb=(34.0, 26.0, 32.0),
        foam_rgb=(248.0, 206.0, 174.0),
        rim_tint_rgb=(255.0, 150.0, 76.0),
    ),
    # 2: Drift Drop 1 — fiery molten gold & burnt orange sunset blaze
    SunsetPalette(
        zenith_rgb=(16.0, 18.0, 52.0),
        upper_sky_rgb=(82.0, 42.0, 94.0),
        mid_sky_rgb=(222.0, 92.0, 90.0),
        horizon_rgb=(255.0, 152.0, 64.0),
        sun_core_rgb=(255.0, 240.0, 192.0),
        sun_glow_rgb=(255.0, 136.0, 52.0),
        cloud_lit_rgb=(255.0, 126.0, 76.0),
        cloud_shadow_rgb=(50.0, 34.0, 70.0),
        water_deep_rgb=(19.0, 25.0, 46.0),
        sand_wet_rgb=(32.0, 24.0, 30.0),
        foam_rgb=(250.0, 202.0, 166.0),
        rim_tint_rgb=(255.0, 138.0, 66.0),
    ),
    # 3: Golden Hour Breakdown — luminous honey-gold & dusty pink alpenglow
    SunsetPalette(
        zenith_rgb=(24.0, 24.0, 64.0),
        upper_sky_rgb=(92.0, 56.0, 110.0),
        mid_sky_rgb=(220.0, 118.0, 126.0),
        horizon_rgb=(255.0, 186.0, 102.0),
        sun_core_rgb=(255.0, 248.0, 214.0),
        sun_glow_rgb=(255.0, 170.0, 88.0),
        cloud_lit_rgb=(255.0, 164.0, 122.0),
        cloud_shadow_rgb=(66.0, 48.0, 88.0),
        water_deep_rgb=(24.0, 30.0, 54.0),
        sand_wet_rgb=(38.0, 29.0, 36.0),
        foam_rgb=(250.0, 218.0, 194.0),
        rim_tint_rgb=(255.0, 174.0, 102.0),
    ),
    # 4: Brazilian Switch-Up — coral-tangerine glow & twilight plum sky
    SunsetPalette(
        zenith_rgb=(17.0, 18.0, 54.0),
        upper_sky_rgb=(84.0, 44.0, 102.0),
        mid_sky_rgb=(224.0, 100.0, 106.0),
        horizon_rgb=(255.0, 158.0, 72.0),
        sun_core_rgb=(255.0, 242.0, 198.0),
        sun_glow_rgb=(255.0, 144.0, 60.0),
        cloud_lit_rgb=(255.0, 134.0, 88.0),
        cloud_shadow_rgb=(52.0, 36.0, 76.0),
        water_deep_rgb=(20.0, 26.0, 48.0),
        sand_wet_rgb=(33.0, 24.0, 32.0),
        foam_rgb=(248.0, 206.0, 176.0),
        rim_tint_rgb=(255.0, 146.0, 74.0),
    ),
    # 5: Sunset Overdrive Climax — peak dramatic fiery crimson-gold & deep violet dusk
    SunsetPalette(
        zenith_rgb=(13.0, 15.0, 48.0),
        upper_sky_rgb=(86.0, 38.0, 96.0),
        mid_sky_rgb=(232.0, 88.0, 94.0),
        horizon_rgb=(255.0, 148.0, 58.0),
        sun_core_rgb=(255.0, 238.0, 186.0),
        sun_glow_rgb=(255.0, 128.0, 48.0),
        cloud_lit_rgb=(255.0, 122.0, 78.0),
        cloud_shadow_rgb=(46.0, 30.0, 68.0),
        water_deep_rgb=(17.0, 22.0, 44.0),
        sand_wet_rgb=(30.0, 22.0, 29.0),
        foam_rgb=(252.0, 198.0, 162.0),
        rim_tint_rgb=(255.0, 134.0, 60.0),
    ),
    # 6: Afterglow Outro — ember-orange horizon fading into serene mauve & coastal twilight
    SunsetPalette(
        zenith_rgb=(11.0, 14.0, 40.0),
        upper_sky_rgb=(54.0, 34.0, 80.0),
        mid_sky_rgb=(166.0, 78.0, 96.0),
        horizon_rgb=(236.0, 128.0, 68.0),
        sun_core_rgb=(255.0, 224.0, 164.0),
        sun_glow_rgb=(242.0, 118.0, 56.0),
        cloud_lit_rgb=(232.0, 114.0, 88.0),
        cloud_shadow_rgb=(38.0, 28.0, 60.0),
        water_deep_rgb=(14.0, 20.0, 40.0),
        sand_wet_rgb=(24.0, 20.0, 28.0),
        foam_rgb=(228.0, 186.0, 166.0),
        rim_tint_rgb=(236.0, 122.0, 66.0),
    ),
)


def _lerp_rgb3(
    col_a: tuple[float, float, float],
    col_b: tuple[float, float, float],
    frac: float,
) -> np.ndarray:
    """Linearly interpolate two float RGB triples into a float32 array."""
    k = max(0.0, min(1.0, float(frac)))
    inv = 1.0 - k
    return np.array(
        [
            col_a[0] * inv + col_b[0] * k,
            col_a[1] * inv + col_b[1] * k,
            col_a[2] * inv + col_b[2] * k,
        ],
        dtype=np.float32,
    )


def blend_sunset_palette(pal_a: SunsetPalette, pal_b: SunsetPalette, frac: float) -> dict[str, Any]:
    """Smoothly blend two SunsetPalettes into float32 RGB vectors."""
    return {
        "zenith": _lerp_rgb3(pal_a.zenith_rgb, pal_b.zenith_rgb, frac),
        "upper_sky": _lerp_rgb3(pal_a.upper_sky_rgb, pal_b.upper_sky_rgb, frac),
        "mid_sky": _lerp_rgb3(pal_a.mid_sky_rgb, pal_b.mid_sky_rgb, frac),
        "horizon": _lerp_rgb3(pal_a.horizon_rgb, pal_b.horizon_rgb, frac),
        "sun_core": _lerp_rgb3(pal_a.sun_core_rgb, pal_b.sun_core_rgb, frac),
        "sun_glow": _lerp_rgb3(pal_a.sun_glow_rgb, pal_b.sun_glow_rgb, frac),
        "cloud_lit": _lerp_rgb3(pal_a.cloud_lit_rgb, pal_b.cloud_lit_rgb, frac),
        "cloud_shadow": _lerp_rgb3(pal_a.cloud_shadow_rgb, pal_b.cloud_shadow_rgb, frac),
        "water_deep": _lerp_rgb3(pal_a.water_deep_rgb, pal_b.water_deep_rgb, frac),
        "sand_wet": _lerp_rgb3(pal_a.sand_wet_rgb, pal_b.sand_wet_rgb, frac),
        "foam": _lerp_rgb3(pal_a.foam_rgb, pal_b.foam_rgb, frac),
        "rim_tint": _lerp_rgb3(pal_a.rim_tint_rgb, pal_b.rim_tint_rgb, frac),
    }


# ---------------------------------------------------------------------------
# Multi-Band FFT Spectrum & Optional Stem Audio Feature Extraction
# ---------------------------------------------------------------------------


@dataclass
class SunsetAudioData:  # pylint: disable=too-many-instance-attributes
    """Precomputed per-frame FFT spectrum bands, stem envelopes & section curves."""

    duration_sec: float
    fps: int
    total_frames: int
    bpm: float
    total_bars: int
    title_display: str
    spectrum_bands: np.ndarray  # (F, 16) float32 [0..1] log-spaced FFT 40 Hz..14 kHz
    band_centers_hz: np.ndarray  # (16,) float32 center frequencies
    bass_surge: np.ndarray  # (F,) float32 [0..1] serene low-end swell envelope
    mid_energy: np.ndarray  # (F,) float32 [0..1] cowbell / mid reflection shimmer
    high_shimmer: np.ndarray  # (F,) float32 [0..1] hi-hat / upper capillary sparkle
    transient_flux: np.ndarray  # (F,) float32 [0..1] broadband musical glint flux
    atmo_warmth: np.ndarray  # (F,) float32 [0..1] pad/atmo horizon warmth
    beat_1x: np.ndarray  # (F,) float32 continuous 1x beat phase
    beat_2x: np.ndarray  # (F,) float32 continuous 2x double-time phase
    bar_float: np.ndarray  # (F,) float32 continuous 1-based bar position
    section_a: np.ndarray  # (F,) int32 primary section index
    section_b: np.ndarray  # (F,) int32 target section index for crossfade
    section_blend: np.ndarray  # (F,) float32 [0..1] cosine crossfade weight
    loaded_stems: tuple[str, ...]


def _smooth_env_1d(arr: np.ndarray, attack: float, release: float) -> np.ndarray:
    """Fast-attack, liquid-release 1-pole envelope follower."""
    out = np.empty_like(arr, dtype=np.float32)
    cur = 0.0
    a_up = float(np.clip(attack, 0.02, 1.0))
    a_dn = float(np.clip(release, 0.01, 1.0))
    for i, val in enumerate(arr):
        v = float(val)
        cur += (v - cur) * (a_up if v > cur else a_dn)
        out[i] = cur
    return out


def _norm_pct(arr: np.ndarray, pct: float = 98.0) -> np.ndarray:
    """Normalize non-negative signal cleanly into [0, 1] using an upper percentile."""
    if arr.size == 0:
        return arr.astype(np.float32)
    ref = float(np.percentile(arr, pct))
    if ref < 1e-6:
        ref = float(np.max(arr))
    if ref < 1e-6:
        return np.zeros_like(arr, dtype=np.float32)
    return np.clip(arr / ref, 0.0, 1.0).astype(np.float32)


def _stem_rms_frames(
    mono: np.ndarray | None,
    total_frames: int,
    sr: int,
    fps: int,
) -> np.ndarray | None:
    """Compute percentile-normalized per-frame RMS from an optional mono stem."""
    if mono is None or mono.shape[0] == 0:
        return None
    hop = max(1, int(round(sr / float(fps))))
    n_samples = mono.shape[0]
    raw = np.zeros(total_frames, dtype=np.float32)
    for f in range(total_frames):
        s0 = f * hop
        s1 = min(n_samples, s0 + hop)
        if s1 > s0:
            seg = mono[s0:s1]
            raw[f] = float(np.sqrt(np.mean(seg * seg)))
    return _norm_pct(raw, pct=97.5)


def _build_section_curves(  # pylint: disable=too-many-locals
    amap: dict,
    total_frames: int,
    fps: int,
    n_palettes: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute smooth cosine-crossfaded section indices from arrangement_map.json."""
    sec_a = np.zeros(total_frames, dtype=np.int32)
    sec_b = np.zeros(total_frames, dtype=np.int32)
    blend = np.zeros(total_frames, dtype=np.float32)

    sections = amap.get("sections", [])
    if not sections:
        return sec_a, sec_b, blend

    starts = [float(s.get("start_sec", 0.0)) for s in sections]
    n_sec = len(sections)
    xfade_sec = 4.5  # Slow, natural atmospheric crossfade between sections

    for f in range(total_frames):
        t = f / float(fps)
        idx = 0
        for s_i in range(n_sec):
            if t >= starts[s_i]:
                idx = s_i
        p_cur = idx % n_palettes
        sec_a[f] = p_cur
        sec_b[f] = p_cur
        blend[f] = 0.0

        if idx + 1 < n_sec:
            t_next = starts[idx + 1]
            dt_next = t_next - t
            if 0.0 <= dt_next < xfade_sec:
                u = 1.0 - (dt_next / xfade_sec)
                sec_b[f] = (idx + 1) % n_palettes
                blend[f] = float(0.5 * (1.0 - math.cos(math.pi * u)))

    return sec_a, sec_b, blend


def extract_sunset_audio_data(  # pylint: disable=too-many-arguments,too-many-positional-arguments,too-many-locals,too-many-statements,too-many-branches
    master_mono: np.ndarray,
    sr: int,
    amap: dict,
    fps: int = EXPORT_FPS,
    stem_monos: dict[str, np.ndarray] | None = None,
    stem_rms_envelopes: dict[str, np.ndarray] | None = None,
) -> SunsetAudioData:
    """Extract deterministic per-frame 16-band FFT spectrum & stem envelopes."""
    duration_sec = max(0.05, master_mono.shape[0] / float(sr))
    total_frames = max(1, int(round(duration_sec * fps)))
    bpm = float(amap.get("bpm", DEFAULT_BPM))
    total_bars = int(amap.get("total_bars", DEFAULT_TOTAL_BARS))
    title_display = str(amap.get("title", "Sunset Remastered"))

    t_arr = np.arange(total_frames, dtype=np.float32) / float(fps)
    beat_1x = (t_arr * (bpm / 60.0)).astype(np.float32)
    beat_2x = (beat_1x * 2.0).astype(np.float32)
    spb = float(amap.get("samples_per_bar", int(sr * 60.0 / bpm) * 4))
    bar_sec = max(0.1, spb / float(sr))
    bar_float = (1.0 + t_arr / bar_sec).astype(np.float32)

    # Log-spaced 16-band FFT bins from 40 Hz to min(14000 Hz, 0.48 * sr)
    n_fft = min(FFT_WINDOW_SIZE, max(64, int(2 ** math.floor(math.log2(max(64, sr // 10))))))
    if sr >= 22050:
        n_fft = FFT_WINDOW_SIZE
    hann = np.hanning(n_fft).astype(np.float32)
    hann_norm = max(1e-6, float(hann.sum()) * 0.5)
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / float(sr))

    f_lo = min(40.0, float(sr) * 0.05)
    f_hi = min(14000.0, float(sr) * 0.47)
    edges = np.geomspace(max(1.0, f_lo), max(f_lo * 2.0, f_hi), N_SPECTRUM_BANDS + 1)
    centers = np.sqrt(edges[:-1] * edges[1:]).astype(np.float32)

    band_slices: list[tuple[int, int]] = []
    max_bin = len(freqs) - 1
    bin_hz = float(sr) / float(n_fft)
    for b in range(N_SPECTRUM_BANDS):
        lo = int(np.searchsorted(freqs, edges[b], side="left"))
        hi = int(np.searchsorted(freqs, edges[b + 1], side="right"))
        if hi <= lo:
            nearest = int(round(float(centers[b]) / max(1e-6, bin_hz)))
            lo = max(0, min(max_bin, nearest))
            hi = lo + 1
        lo = max(0, min(max_bin, lo))
        hi = max(lo + 1, min(len(freqs), hi))
        band_slices.append((lo, hi))

    raw_bands = np.zeros((total_frames, N_SPECTRUM_BANDS), dtype=np.float32)
    raw_flux = np.zeros(total_frames, dtype=np.float32)
    n_samples = master_mono.shape[0]
    hop_f = float(sr) / float(fps)
    prev_spec = np.zeros(N_SPECTRUM_BANDS, dtype=np.float32)

    for f in range(total_frames):
        center = int(round(f * hop_f))
        start = center - n_fft // 2
        end = start + n_fft
        if start >= 0 and end <= n_samples:
            seg = master_mono[start:end]
        else:
            seg = np.zeros(n_fft, dtype=np.float32)
            src0 = max(0, start)
            src1 = min(n_samples, end)
            if src1 > src0:
                dst0 = src0 - start
                seg[dst0 : dst0 + (src1 - src0)] = master_mono[src0:src1]

        mag = np.abs(np.fft.rfft(seg * hann)) / hann_norm
        for b, (lo, hi) in enumerate(band_slices):
            sl = mag[lo:hi]
            # Perceptual log-compression keeps both gentle pads and bright cowbell hits expressive
            rms_b = float(np.sqrt(np.mean(sl * sl)))
            db_b = 20.0 * math.log10(max(rms_b, 1e-6))
            raw_bands[f, b] = float(np.clip((db_b + 66.0) / 58.0, 0.0, 1.0))

        diff = np.maximum(0.0, raw_bands[f] - prev_spec * 0.78)
        raw_flux[f] = float(np.mean(diff))
        prev_spec = raw_bands[f].copy()

    # Smooth each spectrum band with liquid attack/release so water ripples dance smoothly
    spectrum_bands = np.zeros_like(raw_bands)
    for b in range(N_SPECTRUM_BANDS):
        band_norm = _norm_pct(raw_bands[:, b], pct=98.5)
        # Lower bands glide slightly slower; upper bands shimmer briskly
        rel = 0.16 + 0.18 * (b / float(max(1, N_SPECTRUM_BANDS - 1)))
        atk = 0.58 + 0.24 * (b / float(max(1, N_SPECTRUM_BANDS - 1)))
        spectrum_bands[:, b] = _smooth_env_1d(band_norm, attack=atk, release=rel)

    # Combine master FFT bands with optional per-stem RMS enrichment
    loaded_stems: list[str] = []
    stems = stem_monos or {}
    pre_rms = stem_rms_envelopes or {}

    def _get_stem_rms(key: str) -> np.ndarray | None:
        if key in pre_rms:
            arr = pre_rms[key]
            if arr.shape[0] == total_frames:
                return arr
        if key in stems:
            return _stem_rms_frames(stems[key], total_frames, sr, fps)
        return None

    raw_bass = np.mean(spectrum_bands[:, 0:4], axis=1).astype(np.float32)
    raw_mid = np.mean(spectrum_bands[:, 4:10], axis=1).astype(np.float32)
    raw_high = np.mean(spectrum_bands[:, 10:16], axis=1).astype(np.float32)
    raw_atmo = np.mean(spectrum_bands[:, 5:12], axis=1).astype(np.float32)

    st = _get_stem_rms("bass")
    if st is not None:
        raw_bass = (0.65 * st + 0.35 * raw_bass).astype(np.float32)
        loaded_stems.append("bass")
    st = _get_stem_rms("cowbell_lead")
    if st is not None:
        raw_mid = (0.60 * st + 0.40 * raw_mid).astype(np.float32)
        loaded_stems.append("cowbell_lead")
    st = _get_stem_rms("perc_hats")
    if st is not None:
        raw_high = (0.60 * st + 0.40 * raw_high).astype(np.float32)
        loaded_stems.append("perc_hats")
    st = _get_stem_rms("kick_snare")
    if st is not None:
        raw_flux = np.maximum(raw_flux, st * 0.85).astype(np.float32)
        loaded_stems.append("kick_snare")
    st = _get_stem_rms("counter_atmo")
    if st is not None:
        raw_atmo = (0.70 * st + 0.30 * raw_atmo).astype(np.float32)
        loaded_stems.append("counter_atmo")

    # Serene heavy smoothing on bass_surge so waves never jerk unnaturally
    bass_surge = _smooth_env_1d(_norm_pct(raw_bass, 97.0), attack=0.14, release=0.06)
    mid_energy = _smooth_env_1d(_norm_pct(raw_mid, 98.0), attack=0.45, release=0.16)
    high_shimmer = _smooth_env_1d(_norm_pct(raw_high, 98.0), attack=0.62, release=0.22)
    transient_flux = _smooth_env_1d(_norm_pct(raw_flux, 98.5), attack=0.72, release=0.24)
    atmo_warmth = _smooth_env_1d(_norm_pct(raw_atmo, 97.0), attack=0.12, release=0.05)

    sec_a, sec_b, sec_blend = _build_section_curves(
        amap, total_frames, fps, len(SECTION_PALETTES)
    )

    return SunsetAudioData(
        duration_sec=duration_sec,
        fps=fps,
        total_frames=total_frames,
        bpm=bpm,
        total_bars=total_bars,
        title_display=title_display,
        spectrum_bands=spectrum_bands,
        band_centers_hz=centers,
        bass_surge=bass_surge,
        mid_energy=mid_energy,
        high_shimmer=high_shimmer,
        transient_flux=transient_flux,
        atmo_warmth=atmo_warmth,
        beat_1x=beat_1x,
        beat_2x=beat_2x,
        bar_float=bar_float,
        section_a=sec_a,
        section_b=sec_b,
        section_blend=sec_blend,
        loaded_stems=tuple(loaded_stems),
    )


# ---------------------------------------------------------------------------
# Procedural Noise, Ordered Dithering & Cloud Texture Precomputation
# ---------------------------------------------------------------------------


def build_bayer_dither_map(height: int, width: int, strength: float = 0.88) -> np.ndarray:
    """Build a tiled 4x4 ordered Bayer dithering matrix in [-strength, +strength]."""
    bayer4 = (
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
        - 0.46875
    ) * (2.0 * float(strength))
    reps_y = (height + 3) // 4
    reps_x = (width + 3) // 4
    return np.tile(bayer4, (reps_y, reps_x))[:height, :width].astype(np.float32)


def _periodic_value_noise_2d(  # pylint: disable=too-many-locals
    h_out: int,
    w_out: int,
    grid_y: int,
    grid_x: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Generate smooth horizontally tileable 2D value noise via bicubic-like smoothstep."""
    base = rng.random((grid_y + 1, grid_x), dtype=np.float32)
    ys = np.linspace(0.0, float(grid_y), h_out, endpoint=False, dtype=np.float32)
    xs = np.linspace(0.0, float(grid_x), w_out, endpoint=False, dtype=np.float32)

    y0 = np.floor(ys).astype(np.int32)
    x0 = np.floor(xs).astype(np.int32)
    y1 = np.minimum(grid_y, y0 + 1)
    x1 = (x0 + 1) % grid_x

    fy = ys - y0
    fx = xs - x0
    sy = (fy * fy * (3.0 - 2.0 * fy))[:, None]
    sx = (fx * fx * (3.0 - 2.0 * fx))[None, :]

    v00 = base[y0[:, None], x0[None, :]]
    v10 = base[y0[:, None], x1[None, :]]
    v01 = base[y1[:, None], x0[None, :]]
    v11 = base[y1[:, None], x1[None, :]]

    top = v00 * (1.0 - sx) + v10 * sx
    bot = v01 * (1.0 - sx) + v11 * sx
    return (top * (1.0 - sy) + bot * sy).astype(np.float32)


def build_wispy_cloud_layers(  # pylint: disable=too-many-locals
    sky_h: int,
    width: int,
    seed: int = 13042,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Precompute 3 horizontally tileable anisotropic wispy cloud density maps.

    Returns ``(density, underlit_mask, vertical_shade)`` each with shape
    ``(3, sky_h, 2 * width)`` in ``float32`` (pre-doubled horizontally for zero-copy
    O(1) smooth scrolling without ``np.roll`` allocations).
    """
    rng = np.random.default_rng(seed)
    h_small = max(48, sky_h // 2)
    w_small = max(160, width // 2)

    layer_specs = (
        # (grid_y, grid_x, y_center, y_spread, threshold, power)
        (11, 4, 0.27, 0.23, 0.42, 1.32),  # High cirrus wisps
        (16, 5, 0.54, 0.22, 0.40, 1.24),  # Mid feathered cloud banks
        (20, 6, 0.78, 0.14, 0.44, 1.28),  # Low horizon sunset ribbons
    )

    dens_all = np.zeros((3, sky_h, width * 2), dtype=np.float32)
    lit_all = np.zeros((3, sky_h, width * 2), dtype=np.float32)
    shd_all = np.zeros((3, sky_h, width * 2), dtype=np.float32)

    y_norm_s = np.linspace(0.0, 1.0, h_small, dtype=np.float32)[:, None]
    y_idx = np.linspace(0.0, h_small - 1.001, sky_h, dtype=np.float32)
    x_idx = np.linspace(0.0, w_small - 1.001, width, dtype=np.float32)
    yi0 = np.floor(y_idx).astype(np.int32)
    xi0 = np.floor(x_idx).astype(np.int32)
    yi1 = np.minimum(h_small - 1, yi0 + 1)
    xi1 = (xi0 + 1) % w_small
    wy = (y_idx - yi0)[:, None]
    wx = (x_idx - xi0)[None, :]

    def _upsample(img: np.ndarray) -> np.ndarray:
        a = img[yi0[:, None], xi0[None, :]]
        b = img[yi0[:, None], xi1[None, :]]
        c = img[yi1[:, None], xi0[None, :]]
        d = img[yi1[:, None], xi1[None, :]]
        return ((a * (1.0 - wx) + b * wx) * (1.0 - wy) + (c * (1.0 - wx) + d * wx) * wy).astype(
            np.float32
        )

    for li, (gy, gx, y_c, y_sp, thresh, pw) in enumerate(layer_specs):
        # Anisotropic 4-octave fBm stretched horizontally for feathered coastal streaks
        n1 = _periodic_value_noise_2d(h_small, w_small, gy, gx, rng)
        n2 = _periodic_value_noise_2d(h_small, w_small, gy * 2, gx * 2, rng)
        n3 = _periodic_value_noise_2d(h_small, w_small, gy * 4, gx * 3, rng)
        n4 = _periodic_value_noise_2d(h_small, w_small, gy * 7, gx * 5, rng)

        warp = ((n2 - 0.5) * 20.0).astype(np.int32)
        col_idx = (np.arange(w_small, dtype=np.int32)[None, :] + warp) % w_small
        row_idx = np.arange(h_small, dtype=np.int32)[:, None]
        n1_w = n1[row_idx, col_idx]
        n3_w = n3[row_idx, col_idx]

        fbm = 0.46 * n1_w + 0.28 * n2 + 0.17 * n3_w + 0.09 * n4
        band_env = np.exp(-0.5 * ((y_norm_s - y_c) / y_sp) ** 2).astype(np.float32)
        horizon_taper = np.clip((0.95 - y_norm_s) / 0.13, 0.0, 1.0).astype(np.float32)
        zenith_taper = np.clip((y_norm_s - 0.02) / 0.14, 0.0, 1.0).astype(np.float32)

        raw_d = np.clip((fbm * (0.48 + 0.66 * band_env) - thresh) / (1.0 - thresh), 0.0, 1.0)
        dens_s = (np.power(raw_d, pw) * band_env * horizon_taper * zenith_taper).astype(np.float32)

        # Bottom bellies catch fiery sunset under-lighting; upper ridges fall into twilight
        grad_y = np.zeros_like(dens_s)
        grad_y[1:-1] = dens_s[2:] - dens_s[:-2]
        underlit_s = np.clip(0.56 - grad_y * 4.4 + (y_norm_s - 0.25) * 0.48, 0.06, 1.0).astype(
            np.float32
        )
        shade_s = np.clip(0.46 + grad_y * 4.0 - (y_norm_s - 0.35) * 0.38, 0.05, 1.0).astype(
            np.float32
        )

        d_up = _upsample(dens_s)
        l_up = _upsample(underlit_s)
        s_up = _upsample(shade_s)
        dens_all[li, :, :width] = d_up
        dens_all[li, :, width:] = d_up
        lit_all[li, :, :width] = l_up
        lit_all[li, :, width:] = l_up
        shd_all[li, :, :width] = s_up
        shd_all[li, :, width:] = s_up

    return dens_all, lit_all, shd_all


# ---------------------------------------------------------------------------
# Static 3D Coastal Geometry Builder (Compiled Once At Initialization)
# ---------------------------------------------------------------------------


@dataclass
class StaticMeshLayer:
    """Compact contiguous 3D triangle mesh for one depth layer of static coastal geometry."""

    name: str
    verts: np.ndarray  # (V, 3) float32
    faces: np.ndarray  # (F, 3) int32
    normals: np.ndarray  # (F, 3) float32
    base_rgb: np.ndarray  # (F, 3) float32
    rim_weight: np.ndarray  # (F,) float32 [0..1] sun-rim reactivity


@dataclass
class StaticCoastalScene:
    """All static 3D Pacific Northwest coastal meshes compiled once at startup."""

    far_seastacks: StaticMeshLayer  # Distant left/center-left tree-covered sea stacks
    right_headland: StaticMeshLayer  # Right rocky headland + dense jagged PNW evergreens
    foreground_beach: StaticMeshLayer  # Driftwood logs/branches, boulders & coastal scrub

    @property
    def total_triangles(self) -> int:
        """Total compiled static triangle count across all 3 layers."""
        return (
            int(self.far_seastacks.faces.shape[0])
            + int(self.right_headland.faces.shape[0])
            + int(self.foreground_beach.faces.shape[0])
        )

    @property
    def total_vertices(self) -> int:
        """Total compiled static vertex count across all 3 layers."""
        return (
            int(self.far_seastacks.verts.shape[0])
            + int(self.right_headland.verts.shape[0])
            + int(self.foreground_beach.verts.shape[0])
        )


class _MeshBuilder:
    """Lightweight accumulator that compiles primitives into contiguous float32/int32 arrays."""

    def __init__(self) -> None:
        self._verts: list[np.ndarray] = []
        self._faces: list[np.ndarray] = []
        self._colors: list[np.ndarray] = []
        self._rims: list[np.ndarray] = []
        self._v_count: int = 0

    def add_mesh(
        self,
        verts: np.ndarray,
        faces: np.ndarray,
        rgb: tuple[float, float, float] | np.ndarray,
        rim: float = 0.35,
    ) -> None:
        """Append a triangle submesh with uniform or per-face RGB and sun-rim weight."""
        v_arr = np.asarray(verts, dtype=np.float32)
        f_arr = np.asarray(faces, dtype=np.int32) + self._v_count
        n_f = f_arr.shape[0]
        if n_f == 0 or v_arr.shape[0] == 0:
            return
        if isinstance(rgb, np.ndarray) and rgb.ndim == 2:
            c_arr = rgb.astype(np.float32)
        else:
            c_arr = np.broadcast_to(np.asarray(rgb, dtype=np.float32), (n_f, 3)).copy()
        r_arr = np.full(n_f, float(rim), dtype=np.float32)

        self._verts.append(v_arr)
        self._faces.append(f_arr)
        self._colors.append(c_arr)
        self._rims.append(r_arr)
        self._v_count += v_arr.shape[0]

    def compile(self, name: str) -> StaticMeshLayer:
        """Finalize into contiguous NumPy arrays with precomputed face normals."""
        if not self._faces:
            return StaticMeshLayer(
                name=name,
                verts=np.zeros((0, 3), dtype=np.float32),
                faces=np.zeros((0, 3), dtype=np.int32),
                normals=np.zeros((0, 3), dtype=np.float32),
                base_rgb=np.zeros((0, 3), dtype=np.float32),
                rim_weight=np.zeros((0,), dtype=np.float32),
            )
        verts = np.vstack(self._verts).astype(np.float32)
        faces = np.vstack(self._faces).astype(np.int32)
        base_rgb = np.vstack(self._colors).astype(np.float32)
        rim_weight = np.concatenate(self._rims).astype(np.float32)

        v0 = verts[faces[:, 0]]
        v1 = verts[faces[:, 1]]
        v2 = verts[faces[:, 2]]
        cross = np.cross(v1 - v0, v2 - v0)
        lens = np.linalg.norm(cross, axis=1, keepdims=True)
        normals = (cross / np.maximum(lens, 1e-6)).astype(np.float32)
        return StaticMeshLayer(
            name=name,
            verts=verts,
            faces=faces,
            normals=normals,
            base_rgb=base_rgb,
            rim_weight=rim_weight,
        )


def _beach_height_at(x: float, z: float) -> float:
    """Analytical elevation of the wide Pacific Northwest sandy cove shoreline."""
    # Cove curves slightly seaward toward the right headland while staying wide in center-left
    shore_z = 19.5 + 0.28 * max(0.0, x) + 0.08 * max(0.0, -x)
    if z >= shore_z:
        return -0.055 * (z - shore_z)
    u = shore_z - z
    return 0.032 * u + 0.0006 * u * u


def _headland_coast_x(z: float) -> float:
    """Seaward cliff-base X coordinate of the right-side rocky headland at depth z."""
    z_c = max(12.0, min(170.0, z))
    return (
        10.5
        + 0.25 * (z_c - 18.0)
        - 13.8 * math.exp(-0.5 * ((z_c - 92.0) / 34.0) ** 2)
        + 22.0 * max(0.0, (z_c - 126.0) / 40.0) ** 1.5
    )


def _headland_elevation(x: float, z: float) -> float:
    """Sculpted dark basalt headland elevation solidly rooted into the right cove shoreline."""
    z_c = max(12.0, min(170.0, z))
    coast_x = _headland_coast_x(z_c)
    inland = x - coast_x
    if inland <= -4.0:
        return -2.4

    t_rise = max(0.0, min(1.0, (inland + 4.0) / 28.0))
    cliff = (t_rise**0.76) * 23.0 + max(0.0, inland - 20.0) * 0.22
    crag = (
        2.4 * math.sin(x * 0.13 + z * 0.07) * math.cos(z * 0.11 - x * 0.05)
        + 1.2 * math.sin(x * 0.31 - z * 0.23)
        + 0.60 * math.cos(x * 0.57 + z * 0.41)
    )
    # Smoothly descends to a low rocky shoreline shoulder at near z < 26 and tapers at sea tip
    near_taper = min(1.0, max(0.18, (z_c - 12.0) / 26.0))
    far_taper = math.exp(-0.5 * (max(0.0, z_c - 95.0) / 48.0) ** 2)
    z_env = near_taper * far_taper
    h = (cliff + crag * t_rise) * z_env - 0.65
    if inland < 0.0:
        h = min(h, -0.25 + inland * 0.55)
    return h


def _add_pnw_evergreen(  # pylint: disable=too-many-arguments,too-many-positional-arguments,too-many-locals
    builder: _MeshBuilder,
    base_pos: tuple[float, float, float],
    height: float,
    radius: float,
    tiers: int,
    rng: np.random.Generator,
    rgb: tuple[float, float, float],
    rim: float = 0.24,
) -> None:
    """Add a jagged Pacific Northwest spruce/pine 3D silhouette (trunk + asymmetric whorls)."""
    bx, by, bz = base_pos
    lean_x = float(rng.uniform(-0.08, 0.06)) * height
    lean_z = float(rng.uniform(-0.05, 0.05)) * height

    # Slender dark trunk
    trunk_h = height * 0.34
    trunk_r = max(0.14, radius * 0.11)
    n_tr = 5
    angles = np.linspace(0.0, 2.0 * math.pi, n_tr, endpoint=False)
    v_tr = np.zeros((n_tr * 2, 3), dtype=np.float32)
    for i, a in enumerate(angles):
        v_tr[i] = [bx + math.cos(a) * trunk_r, by - 0.4, bz + math.sin(a) * trunk_r]
        v_tr[n_tr + i] = [
            bx + lean_x * 0.3 + math.cos(a) * trunk_r * 0.65,
            by + trunk_h,
            bz + lean_z * 0.3 + math.sin(a) * trunk_r * 0.65,
        ]
    f_tr = []
    for i in range(n_tr):
        j = (i + 1) % n_tr
        f_tr.append((i, j, n_tr + j))
        f_tr.append((i, n_tr + j, n_tr + i))
    builder.add_mesh(v_tr, np.array(f_tr, dtype=np.int32), rgb=(12.0, 12.0, 18.0), rim=0.08)

    # Stacked jagged conifer bough tiers tapering into a sharp spire
    n_spokes = 7 if tiers >= 6 else 5
    for t_i in range(tiers):
        u0 = t_i / float(tiers)
        u1 = (t_i + 1.22) / float(tiers)
        y_bot = by + height * (0.14 + 0.76 * u0)
        y_top = by + height * min(1.02, 0.20 + 0.82 * u1)
        tier_r = radius * ((1.0 - 0.78 * u0) ** 0.92) * float(rng.uniform(0.86, 1.16))
        cx = bx + lean_x * u0
        cz = bz + lean_z * u0
        tx = bx + lean_x * min(1.0, u1)
        tz = bz + lean_z * min(1.0, u1)

        # Alternating long branch tips & indented inner notches for authentic jagged silhouette
        n_ring = n_spokes * 2
        ring_v = np.zeros((n_ring + 1, 3), dtype=np.float32)
        ring_v[0] = [tx, y_top, tz]
        phase = float(rng.uniform(0.0, 2.0 * math.pi))
        for k in range(n_ring):
            ang = phase + (2.0 * math.pi * k) / float(n_ring)
            is_tip = (k % 2) == 0
            r_mult = float(rng.uniform(0.92, 1.24)) if is_tip else float(rng.uniform(0.42, 0.62))
            r_k = tier_r * r_mult
            droop = -tier_r * (0.28 if is_tip else 0.06) + float(rng.uniform(-0.18, 0.14))
            ring_v[k + 1] = [cx + math.cos(ang) * r_k, y_bot + droop, cz + math.sin(ang) * r_k]

        faces = []
        for k in range(n_ring):
            kn = (k + 1) % n_ring
            faces.append((0, 1 + kn, 1 + k))
        shade_var = float(rng.uniform(0.86, 1.12))
        col = (rgb[0] * shade_var, rgb[1] * shade_var, rgb[2] * shade_var)
        builder.add_mesh(ring_v, np.array(faces, dtype=np.int32), rgb=col, rim=rim)


def _add_rock_boulder(  # pylint: disable=too-many-arguments,too-many-positional-arguments,too-many-locals
    builder: _MeshBuilder,
    center: tuple[float, float, float],
    radii: tuple[float, float, float],
    subdiv: int,
    rng: np.random.Generator,
    rgb: tuple[float, float, float],
    rim: float = 0.55,
    flatten_bottom: bool = True,
) -> None:
    """Add an organic displaced icosphere coastal boulder / rock crag."""
    phi = (1.0 + math.sqrt(5.0)) * 0.5
    raw_v = np.array(
        [
            [-1, phi, 0],
            [1, phi, 0],
            [-1, -phi, 0],
            [1, -phi, 0],
            [0, -1, phi],
            [0, 1, phi],
            [0, -1, -phi],
            [0, 1, -phi],
            [phi, 0, -1],
            [phi, 0, 1],
            [-phi, 0, -1],
            [-phi, 0, 1],
        ],
        dtype=np.float32,
    )
    raw_v /= np.linalg.norm(raw_v, axis=1, keepdims=True)
    faces = np.array(
        [
            [0, 11, 5],
            [0, 5, 1],
            [0, 1, 7],
            [0, 7, 10],
            [0, 10, 11],
            [1, 5, 9],
            [5, 11, 4],
            [11, 10, 2],
            [10, 7, 6],
            [7, 1, 8],
            [3, 9, 4],
            [3, 4, 2],
            [3, 2, 6],
            [3, 6, 8],
            [3, 8, 9],
            [4, 9, 5],
            [2, 4, 11],
            [6, 2, 10],
            [8, 6, 7],
            [9, 8, 1],
        ],
        dtype=np.int32,
    )
    verts = raw_v

    def _subdiv_mid(
        v_buf: list[np.ndarray],
        cache: dict[tuple[int, int], int],
        i1: int,
        i2: int,
    ) -> int:
        key = (i1, i2) if i1 < i2 else (i2, i1)
        idx = cache.get(key)
        if idx is None:
            m = 0.5 * (v_buf[i1] + v_buf[i2])
            m = m / max(1e-6, float(np.linalg.norm(m)))
            idx = len(v_buf)
            v_buf.append(m.astype(np.float32))
            cache[key] = idx
        return idx

    for _ in range(max(0, subdiv)):
        midpoint_cache: dict[tuple[int, int], int] = {}
        v_list = list(verts)
        new_faces: list[tuple[int, int, int]] = []
        for a, b, c in faces:
            ab = _subdiv_mid(v_list, midpoint_cache, int(a), int(b))
            bc = _subdiv_mid(v_list, midpoint_cache, int(b), int(c))
            ca = _subdiv_mid(v_list, midpoint_cache, int(c), int(a))
            new_faces.extend([(a, ab, ca), (b, bc, ab), (c, ca, bc), (ab, bc, ca)])
        verts = np.asarray(v_list, dtype=np.float32)
        faces = np.asarray(new_faces, dtype=np.int32)

    # Deterministic multi-frequency angular rock displacement
    p1 = rng.uniform(0.0, 6.28, size=3).astype(np.float32)
    p2 = rng.uniform(0.0, 6.28, size=3).astype(np.float32)
    disp = (
        1.0
        + 0.22 * np.sin(verts[:, 0] * 3.1 + p1[0]) * np.cos(verts[:, 2] * 2.9 + p1[2])
        + 0.14 * np.cos(verts[:, 1] * 4.4 + p2[1]) * np.sin(verts[:, 0] * 3.7 + p2[0])
        + 0.08 * np.sin((verts[:, 0] + verts[:, 1] + verts[:, 2]) * 6.2 + p2[2])
    ).astype(np.float32)

    rx, ry, rz = radii
    cx, cy, cz = center
    out_v = verts * disp[:, None]
    if flatten_bottom:
        out_v[:, 1] = np.where(
            out_v[:, 1] < -0.25, -0.25 + (out_v[:, 1] + 0.25) * 0.28, out_v[:, 1]
        )
    out_v[:, 0] = out_v[:, 0] * rx + cx
    out_v[:, 1] = out_v[:, 1] * ry + cy
    out_v[:, 2] = out_v[:, 2] * rz + cz

    # Darken lower wet rock skirt subtly
    face_y = out_v[faces].mean(axis=1)[:, 1]
    y_norm = np.clip((face_y - (cy - ry * 0.3)) / max(0.2, ry * 1.3), 0.0, 1.0)
    col_arr = np.outer(0.68 + 0.36 * y_norm, np.asarray(rgb, dtype=np.float32)).astype(np.float32)
    builder.add_mesh(out_v, faces, rgb=col_arr, rim=rim)


def _add_driftwood_branch(  # pylint: disable=too-many-arguments,too-many-positional-arguments,too-many-locals
    builder: _MeshBuilder,
    p0: np.ndarray,
    p1: np.ndarray,
    r0: float,
    r1: float,
    bend_vec: np.ndarray,
    segs: int,
    ring_sides: int,
    rng: np.random.Generator,
    rgb: tuple[float, float, float],
) -> None:
    """Add a curved, tapered, bark-ridged weathered driftwood trunk or branch."""
    ts = np.linspace(0.0, 1.0, segs + 1, dtype=np.float32)
    # Smooth quadratic Bezier spine + organic gnarl wobble
    mid = 0.5 * (p0 + p1) + bend_vec
    spine = (
        ((1.0 - ts) ** 2)[:, None] * p0[None, :]
        + (2.0 * (1.0 - ts) * ts)[:, None] * mid[None, :]
        + (ts**2)[:, None] * p1[None, :]
    )
    gnarl_ph = float(rng.uniform(0.0, 6.28))
    spine[:, 1] += np.sin(ts * math.pi * 2.4 + gnarl_ph) * (r0 * 0.16)

    tangents = np.gradient(spine, axis=0)
    tangents /= np.maximum(np.linalg.norm(tangents, axis=1, keepdims=True), 1e-6)

    up_ref = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    verts = np.zeros(((segs + 1) * ring_sides + 2, 3), dtype=np.float32)
    angles = np.linspace(0.0, 2.0 * math.pi, ring_sides, endpoint=False, dtype=np.float32)
    ridge_ph = float(rng.uniform(0.0, 6.28))

    for i in range(segs + 1):
        t_v = float(ts[i])
        tan = tangents[i]
        side = np.cross(up_ref, tan)
        sn = float(np.linalg.norm(side))
        if sn < 1e-4:
            side = np.array([1.0, 0.0, 0.0], dtype=np.float32)
        else:
            side = (side / sn).astype(np.float32)
        bi = np.cross(tan, side).astype(np.float32)

        rad_base = r0 * (1.0 - t_v) + r1 * t_v
        # Slight root flare at base
        if t_v < 0.18:
            rad_base *= 1.0 + 0.35 * ((0.18 - t_v) / 0.18) ** 2
        for k in range(ring_sides):
            ang = float(angles[k])
            bark = 1.0 + 0.12 * math.sin(ang * 3.0 + t_v * 5.0 + ridge_ph)
            rad = rad_base * bark
            verts[i * ring_sides + k] = (
                spine[i] + side * (math.cos(ang) * rad) + bi * (math.sin(ang) * rad)
            )

    cap0_idx = (segs + 1) * ring_sides
    cap1_idx = cap0_idx + 1
    verts[cap0_idx] = spine[0]
    verts[cap1_idx] = spine[-1]

    faces: list[tuple[int, int, int]] = []
    for i in range(segs):
        b0 = i * ring_sides
        b1 = (i + 1) * ring_sides
        for k in range(ring_sides):
            kn = (k + 1) % ring_sides
            faces.append((b0 + k, b0 + kn, b1 + kn))
            faces.append((b0 + k, b1 + kn, b1 + k))
    for k in range(ring_sides):
        kn = (k + 1) % ring_sides
        faces.append((cap0_idx, kn, k))
        faces.append((cap1_idx, segs * ring_sides + k, segs * ring_sides + kn))

    builder.add_mesh(verts, np.array(faces, dtype=np.int32), rgb=rgb, rim=0.68)


def _add_scrub_tuft(  # pylint: disable=too-many-locals
    builder: _MeshBuilder,
    base_pos: tuple[float, float, float],
    scale: float,
    rng: np.random.Generator,
) -> None:
    """Add a clustered Pacific beach grass / coastal scrub tuft of arched 3D ribbon blades."""
    bx, by, bz = base_pos
    n_blades = int(rng.integers(7, 12))
    rgb = (
        float(rng.uniform(20.0, 32.0)),
        float(rng.uniform(22.0, 34.0)),
        float(rng.uniform(18.0, 26.0)),
    )
    for _ in range(n_blades):
        ang = float(rng.uniform(0.0, 2.0 * math.pi))
        dx = math.cos(ang)
        dz = math.sin(ang)
        blade_h = scale * float(rng.uniform(0.55, 1.18))
        blade_w = scale * float(rng.uniform(0.045, 0.085))
        arch = scale * float(rng.uniform(0.28, 0.72))
        px = -dz * blade_w
        pz = dx * blade_w

        mx = bx + dx * arch * 0.42
        my = by + blade_h * 0.56
        mz = bz + dz * arch * 0.42
        v = np.array(
            [
                [bx - px, by - 0.05, bz - pz],
                [bx + px, by - 0.05, bz + pz],
                [mx - px * 0.6, my, mz - pz * 0.6],
                [mx + px * 0.6, my, mz + pz * 0.6],
                [bx + dx * arch, by + blade_h, bz + dz * arch],
            ],
            dtype=np.float32,
        )
        f = np.array([[0, 1, 3], [0, 3, 2], [2, 3, 4]], dtype=np.int32)
        builder.add_mesh(v, f, rgb=rgb, rim=0.52)


def _add_sea_stack(  # pylint: disable=too-many-arguments,too-many-positional-arguments,too-many-locals
    builder: _MeshBuilder,
    center_xz: tuple[float, float],
    width_x: float,
    depth_z: float,
    height: float,
    detail: int,
    n_conifers: int,
    rng: np.random.Generator,
    rock_rgb: tuple[float, float, float],
    tree_rgb: tuple[float, float, float],
) -> None:
    """Build a rugged distant PNW sea stack topped with tiny silhouetted conifers."""
    cx, cz = center_xz
    rings = max(6, detail // 2)
    cols = max(10, detail)
    verts = np.zeros(((rings + 1) * cols + 1, 3), dtype=np.float32)
    angles = np.linspace(0.0, 2.0 * math.pi, cols, endpoint=False, dtype=np.float32)
    ph = float(rng.uniform(0.0, 6.28))

    crest_pts: list[tuple[float, float, float]] = []
    for r_i in range(rings + 1):
        v = r_i / float(rings)
        # Craggy vertical cliff profile tapering sharply near summit
        taper = (1.0 - 0.52 * (v**1.4)) * (1.0 - 0.25 * max(0.0, (v - 0.72) / 0.28) ** 2)
        y_base = -1.8 + v * (height + 1.8)
        for c_i in range(cols):
            ang = float(angles[c_i])
            jagged = (
                1.0
                + 0.26 * math.sin(ang * 3.0 + ph + v * 2.2)
                + 0.14 * math.cos(ang * 5.0 - v * 4.0)
                + 0.08 * math.sin(ang * 7.0 + ph * 1.7)
            )
            px = cx + math.cos(ang) * width_x * 0.5 * taper * jagged
            pz = cz + math.sin(ang) * depth_z * 0.5 * taper * jagged
            py = y_base + (0.85 * math.sin(ang * 2.0 + ph) * v)
            verts[r_i * cols + c_i] = [px, py, pz]
            if r_i == rings and (c_i % 2 == 0):
                crest_pts.append((px, py, pz))

    top_idx = (rings + 1) * cols
    verts[top_idx] = [cx, height + 1.1, cz]

    faces: list[tuple[int, int, int]] = []
    for r_i in range(rings):
        b0 = r_i * cols
        b1 = (r_i + 1) * cols
        for c_i in range(cols):
            cn = (c_i + 1) % cols
            faces.append((b0 + c_i, b0 + cn, b1 + cn))
            faces.append((b0 + c_i, b1 + cn, b1 + c_i))
    for c_i in range(cols):
        cn = (c_i + 1) % cols
        faces.append((top_idx, rings * cols + c_i, rings * cols + cn))

    builder.add_mesh(verts, np.array(faces, dtype=np.int32), rgb=rock_rgb, rim=0.38)

    # Plant tiny crooked PNW conifers crowning the sea stack summit
    for t_i in range(n_conifers):
        u = (t_i + 0.5) / float(max(1, n_conifers))
        tx = cx + (u - 0.5) * width_x * 0.62 + float(rng.uniform(-0.8, 0.8))
        tz = cz + float(rng.uniform(-depth_z * 0.22, depth_z * 0.22))
        radial = abs(tx - cx) / max(1.0, width_x * 0.5)
        ty = height * (0.94 - 0.22 * radial * radial) + float(rng.uniform(-0.6, 0.5))
        th = height * float(rng.uniform(0.24, 0.44)) * (1.0 - 0.30 * radial)
        tr = th * float(rng.uniform(0.26, 0.36))
        _add_pnw_evergreen(
            builder,
            base_pos=(tx, ty, tz),
            height=th,
            radius=tr,
            tiers=4,
            rng=rng,
            rgb=tree_rgb,
            rim=0.18,
        )


def build_static_coastal_scene(  # pylint: disable=too-many-locals,too-many-branches,too-many-statements
    preset: QualityPreset, seed: int = 202605
) -> StaticCoastalScene:
    """Compile all static 3D Pacific Northwest coastal meshes once at initialization."""
    rng = np.random.default_rng(seed)

    # ------------------------------------------------------------------
    # Layer 0: Distant Left / Center-Left Tree-Covered Sea Stacks
    # ------------------------------------------------------------------
    far_b = _MeshBuilder()
    far_rock_col = (44.0, 34.0, 56.0)  # Atmospheric misty twilight basalt
    far_tree_col = (34.0, 28.0, 48.0)

    # Main iconic tree-crowned monolith (center-left horizon)
    _add_sea_stack(
        far_b,
        center_xz=(-56.0, 208.0),
        width_x=23.0,
        depth_z=17.0,
        height=23.5,
        detail=preset.seastack_detail,
        n_conifers=14 if preset.seastack_detail >= 16 else 9,
        rng=rng,
        rock_rgb=far_rock_col,
        tree_rgb=far_tree_col,
    )
    # Left twin rugged sea stack
    _add_sea_stack(
        far_b,
        center_xz=(-98.0, 218.0),
        width_x=17.0,
        depth_z=14.0,
        height=16.5,
        detail=max(10, preset.seastack_detail - 2),
        n_conifers=9 if preset.seastack_detail >= 16 else 6,
        rng=rng,
        rock_rgb=(48.0, 37.0, 60.0),
        tree_rgb=(36.0, 30.0, 52.0),
    )
    # Far-left craggy sea spire
    _add_sea_stack(
        far_b,
        center_xz=(-132.0, 232.0),
        width_x=12.0,
        depth_z=11.0,
        height=12.5,
        detail=max(10, preset.seastack_detail - 4),
        n_conifers=4,
        rng=rng,
        rock_rgb=(54.0, 40.0, 64.0),
        tree_rgb=(40.0, 32.0, 56.0),
    )
    # Low inner basalt skerry beside the golden sun corridor
    _add_sea_stack(
        far_b,
        center_xz=(-35.5, 194.0),
        width_x=9.5,
        depth_z=8.0,
        height=4.8,
        detail=max(8, preset.seastack_detail - 6),
        n_conifers=0,
        rng=rng,
        rock_rgb=(40.0, 31.0, 52.0),
        tree_rgb=far_tree_col,
    )
    far_layer = far_b.compile("far_seastacks")

    # ------------------------------------------------------------------
    # Layer 1: Right-Side Rocky Headland & Dense Jagged PNW Evergreens
    # ------------------------------------------------------------------
    head_b = _MeshBuilder()
    nu = preset.headland_u
    nv = preset.headland_v

    zs = np.linspace(12.0, 168.0, nv, dtype=np.float32)
    us = np.linspace(0.0, 1.0, nu, dtype=np.float32)
    h_verts = np.zeros((nv * nu, 3), dtype=np.float32)
    for j in range(nv):
        zv = float(zs[j])
        coast_x = _headland_coast_x(zv)
        max_x = max(coast_x + 92.0, 1.05 * zv + 34.0)
        for i in range(nu):
            xv = coast_x - 3.5 + float(us[i]) * (max_x - (coast_x - 3.5))
            yv = _headland_elevation(xv, zv)
            h_verts[j * nu + i] = [xv, yv, zv]

    h_faces: list[tuple[int, int, int]] = []
    h_cols: list[tuple[float, float, float]] = []
    for j in range(nv - 1):
        for i in range(nu - 1):
            a = j * nu + i
            b = a + 1
            c = (j + 1) * nu + i
            d = c + 1
            y_avg = 0.25 * (h_verts[a, 1] + h_verts[b, 1] + h_verts[c, 1] + h_verts[d, 1])
            z_avg = 0.25 * (h_verts[a, 2] + h_verts[b, 2] + h_verts[c, 2] + h_verts[d, 2])
            if y_avg < -2.1:
                continue
            mist = max(0.0, min(1.0, (z_avg - 24.0) / 145.0))
            rock_r = 15.0 + 18.0 * mist
            rock_g = 14.0 + 14.0 * mist
            rock_b = 23.0 + 24.0 * mist
            h_faces.append((a, c, d))
            h_faces.append((a, d, b))
            h_cols.append((rock_r, rock_g, rock_b))
            h_cols.append((rock_r * 0.94, rock_g * 0.94, rock_b * 0.96))

    # Solid vertical basalt cliff skirt grounding the near edge & right boundary into sea floor
    skirt_v_list: list[np.ndarray] = []
    skirt_f_list: list[tuple[int, int, int]] = []
    for i in range(nu):
        top_p = h_verts[i].copy()
        bot_p = np.array([top_p[0], -4.5, top_p[2]], dtype=np.float32)
        skirt_v_list.append(top_p)
        skirt_v_list.append(bot_p)
    for i in range(nu - 1):
        t0, b0 = 2 * i, 2 * i + 1
        t1, b1 = 2 * (i + 1), 2 * (i + 1) + 1
        skirt_f_list.append((t0, b0, b1))
        skirt_f_list.append((t0, b1, t1))

    head_b.add_mesh(
        h_verts,
        np.array(h_faces, dtype=np.int32),
        rgb=np.array(h_cols, dtype=np.float32),
        rim=0.48,
    )
    head_b.add_mesh(
        np.asarray(skirt_v_list, dtype=np.float32),
        np.asarray(skirt_f_list, dtype=np.int32),
        rgb=(14.0, 13.0, 21.0),
        rim=0.14,
    )

    # Shoreline wave-cut basalt boulders hugging the headland base
    for b_i in range(14):
        zb = 20.0 + b_i * 7.6 + float(rng.uniform(-1.8, 1.8))
        coast_x = _headland_coast_x(zb)
        xb = coast_x + float(rng.uniform(-2.4, 4.0))
        _add_rock_boulder(
            head_b,
            center=(xb, 0.35, zb),
            radii=(
                float(rng.uniform(2.4, 4.8)),
                float(rng.uniform(1.6, 3.6)),
                float(rng.uniform(2.2, 4.2)),
            ),
            subdiv=max(1, preset.boulder_subdiv - 1),
            rng=rng,
            rgb=(16.0, 15.0, 24.0),
            rim=0.50,
        )

    # Dense layered jagged PNW evergreens crowning the headland ridgeline, slopes & sea-point
    for t_i in range(preset.tree_count):
        u_z = (t_i + float(rng.uniform(0.10, 0.90))) / float(preset.tree_count)
        zt = 24.0 + u_z * 116.0
        coast_x = _headland_coast_x(zt)
        # 3 staggered depth bands inland from the cliff crest
        band = t_i % 3
        inland_offset = (4.2 + band * 10.8) + float(rng.uniform(0.0, 8.5))
        xt = coast_x + inland_offset
        yt = _headland_elevation(xt, zt)
        if yt < 1.2:
            xt += 7.0
            yt = _headland_elevation(xt, zt)
        if yt < 0.6:
            continue

        # Tall majestic evergreens on the upper mid-ridge, wind-sculpted shorter pines at sea tip
        ridge_scale = 1.05 - 0.38 * abs(u_z - 0.42)
        th = float(rng.uniform(8.0, 19.0)) * ridge_scale
        tr = th * float(rng.uniform(0.21, 0.30))
        mist = max(0.0, min(1.0, (zt - 24.0) / 145.0))
        tree_rgb = (10.0 + 16.0 * mist, 12.0 + 13.0 * mist, 19.0 + 22.0 * mist)
        _add_pnw_evergreen(
            head_b,
            base_pos=(xt, yt - 0.8, zt),
            height=th,
            radius=tr,
            tiers=preset.tree_tiers,
            rng=rng,
            rgb=tree_rgb,
            rim=0.25,
        )
    headland_layer = head_b.compile("right_headland")

    # ------------------------------------------------------------------
    # Layer 2: Foreground Weathered Driftwood, Coastal Boulders & Scrub
    # ------------------------------------------------------------------
    fg_b = _MeshBuilder()
    wood_rgb = (46.0, 39.0, 38.0)  # Sun-bleached coastal driftwood silhouette
    wood_alt = (38.0, 33.0, 34.0)
    ring_s = 8 if preset.driftwood_segs >= 14 else 6

    # 1) Hero weathered driftwood log + root knee + forked branches (lower-left foreground)
    log1_p0 = np.array([-8.2, _beach_height_at(-8.2, 8.6) + 0.16, 8.6], dtype=np.float32)
    log1_p1 = np.array([-2.35, _beach_height_at(-2.35, 10.9) + 0.08, 10.9], dtype=np.float32)
    _add_driftwood_branch(
        fg_b,
        log1_p0,
        log1_p1,
        r0=0.34,
        r1=0.14,
        bend_vec=np.array([0.1, 0.24, -0.45], dtype=np.float32),
        segs=preset.driftwood_segs,
        ring_sides=ring_s,
        rng=rng,
        rgb=wood_rgb,
    )
    # Forked upper branch reaching slightly skyward
    fork1_p0 = 0.56 * log1_p0 + 0.44 * log1_p1 + np.array([0.0, 0.12, -0.1], dtype=np.float32)
    fork1_p1 = fork1_p0 + np.array([1.25, 0.62, 0.55], dtype=np.float32)
    _add_driftwood_branch(
        fg_b,
        fork1_p0,
        fork1_p1,
        r0=0.12,
        r1=0.035,
        bend_vec=np.array([-0.15, 0.26, 0.1], dtype=np.float32),
        segs=max(8, preset.driftwood_segs - 4),
        ring_sides=ring_s,
        rng=rng,
        rgb=wood_alt,
    )
    # Gnarled root prongs on left end of hero log
    for root_off in (
        np.array([-0.95, 0.78, -0.35], dtype=np.float32),
        np.array([-0.65, 0.42, 0.78], dtype=np.float32),
        np.array([-1.15, 0.22, 0.25], dtype=np.float32),
    ):
        _add_driftwood_branch(
            fg_b,
            log1_p0 + np.array([0.35, 0.05, 0.05], dtype=np.float32),
            log1_p0 + root_off,
            r0=0.16,
            r1=0.04,
            bend_vec=np.array([0.0, 0.24, 0.0], dtype=np.float32),
            segs=8,
            ring_sides=6,
            rng=rng,
            rgb=wood_alt,
        )

    # 2) Secondary weathered driftwood timber (lower-right foreground beach)
    log2_p0 = np.array([3.3, _beach_height_at(3.3, 10.6) + 0.09, 10.6], dtype=np.float32)
    log2_p1 = np.array([8.4, _beach_height_at(8.4, 8.8) + 0.22, 8.8], dtype=np.float32)
    _add_driftwood_branch(
        fg_b,
        log2_p0,
        log2_p1,
        r0=0.13,
        r1=0.29,
        bend_vec=np.array([0.1, 0.18, 0.45], dtype=np.float32),
        segs=preset.driftwood_segs,
        ring_sides=ring_s,
        rng=rng,
        rgb=wood_rgb,
    )
    # Crossed sun-bleached driftwood limb on right shore
    log3_p0 = np.array([4.4, _beach_height_at(4.4, 12.8) + 0.08, 12.8], dtype=np.float32)
    log3_p1 = np.array([7.6, _beach_height_at(7.6, 11.4) + 0.26, 11.4], dtype=np.float32)
    _add_driftwood_branch(
        fg_b,
        log3_p0,
        log3_p1,
        r0=0.14,
        r1=0.05,
        bend_vec=np.array([-0.2, 0.22, -0.3], dtype=np.float32),
        segs=max(8, preset.driftwood_segs - 4),
        ring_sides=6,
        rng=rng,
        rgb=wood_alt,
    )

    # 3) Mid-left high-tide wrack driftwood branch
    log4_p0 = np.array([-10.2, _beach_height_at(-10.2, 16.4) + 0.10, 16.4], dtype=np.float32)
    log4_p1 = np.array([-6.0, _beach_height_at(-6.0, 15.2) + 0.07, 15.2], dtype=np.float32)
    _add_driftwood_branch(
        fg_b,
        log4_p0,
        log4_p1,
        r0=0.20,
        r1=0.08,
        bend_vec=np.array([0.0, 0.14, -0.35], dtype=np.float32),
        segs=10,
        ring_sides=6,
        rng=rng,
        rgb=wood_rgb,
    )

    # 4) Scattered coastal boulders & wet-sand cobbles (keeping center reflection lane clear!)
    boulder_specs = (
        # Right-side coastal boulder cluster transitioning into the headland
        (3.8, 9.2, 0.62, 0.38, 0.54),
        (5.1, 8.3, 0.85, 0.56, 0.72),
        (6.4, 9.8, 0.72, 0.46, 0.64),
        (4.6, 13.8, 0.95, 0.58, 0.80),
        (6.8, 14.9, 1.25, 0.78, 1.05),
        (8.9, 17.5, 1.55, 0.96, 1.32),
        (5.4, 18.2, 0.68, 0.42, 0.62),
        (3.1, 11.7, 0.34, 0.22, 0.32),
        (2.7, 8.6, 0.28, 0.17, 0.26),
        (7.9, 11.8, 0.88, 0.55, 0.74),
        # Left-side foreground boulders around driftwood
        (-4.8, 8.5, 0.64, 0.38, 0.56),
        (-6.2, 9.4, 0.82, 0.48, 0.70),
        (-3.6, 9.9, 0.36, 0.21, 0.34),
        (-7.4, 11.5, 0.92, 0.54, 0.82),
        (-5.5, 13.4, 0.52, 0.31, 0.46),
        (-8.8, 14.8, 1.10, 0.68, 0.95),
        (-2.9, 8.4, 0.24, 0.14, 0.22),
        (-4.2, 11.8, 0.30, 0.18, 0.28),
        # Small wet-sand cobbles near margins
        (-3.1, 14.2, 0.24, 0.14, 0.22),
        (3.4, 15.6, 0.28, 0.16, 0.25),
        (2.4, 10.1, 0.19, 0.11, 0.18),
        (-2.5, 11.4, 0.20, 0.12, 0.19),
    )
    for bx, bz, rx, ry, rz in boulder_specs:
        by = _beach_height_at(bx, bz) + ry * 0.26
        shade = float(rng.uniform(0.84, 1.16))
        _add_rock_boulder(
            fg_b,
            center=(bx, by, bz),
            radii=(rx, ry, rz),
            subdiv=preset.boulder_subdiv,
            rng=rng,
            rgb=(26.0 * shade, 23.0 * shade, 30.0 * shade),
            rim=0.58,
            flatten_bottom=True,
        )

    # 5) Coastal scrub & arched beach grass tufts along the lower-left & lower-right berm
    for s_i in range(preset.scrub_count):
        if s_i % 2 == 0:
            sx = float(rng.uniform(-8.6, -3.9))
            sz = float(rng.uniform(7.2, 11.2))
        else:
            sx = float(rng.uniform(3.9, 8.8))
            sz = float(rng.uniform(7.2, 11.6))
        sy = _beach_height_at(sx, sz)
        _add_scrub_tuft(fg_b, (sx, sy, sz), scale=float(rng.uniform(0.45, 0.92)), rng=rng)

    fg_layer = fg_b.compile("foreground_beach")

    return StaticCoastalScene(
        far_seastacks=far_layer,
        right_headland=headland_layer,
        foreground_beach=fg_layer,
    )


def _rasterize_static_layer_rgba(  # pylint: disable=too-many-arguments,too-many-positional-arguments,too-many-locals,too-many-statements
    pygame_mod: Any,
    layer: StaticMeshLayer,
    width: int,
    height: int,
    cam_rot: np.ndarray,
    sun_dir: np.ndarray,
    supersample: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Pre-bake a static 3D coastal layer once into (rgba_uint8, rim_float32) at (H, W).

    Uses 2x internal supersampling in export mode for crisp anti-aliased pine silhouettes
    and smooth boulder/driftwood edges, then discards temporary high-res surfaces immediately.
    """
    ss = max(1, int(supersample))
    rw = width * ss
    rh = height * ss
    focal = CAMERA_FOCAL_RATIO * float(rh)

    surf = pygame_mod.Surface((rw, rh), pygame_mod.SRCALPHA)
    surf.fill((0, 0, 0, 0))
    rim_surf = pygame_mod.Surface((rw, rh), pygame_mod.SRCALPHA)
    rim_surf.fill((0, 0, 0, 0))

    if layer.faces.shape[0] > 0:
        rel = layer.verts - CAMERA_POS[None, :]
        cam_v = rel @ cam_rot.T  # (V, 3)

        f_v = cam_v[layer.faces]  # (F, 3, 3)
        min_z = np.min(f_v[:, :, 2], axis=1)
        valid = min_z > 0.35

        if np.any(valid):
            f_idx = np.flatnonzero(valid)
            fv = f_v[f_idx]
            mean_z = np.mean(fv[:, :, 2], axis=1)
            order = np.argsort(-mean_z)  # Strict back-to-front painter sort
            f_sorted = f_idx[order]
            fv_s = fv[order]

            inv_z = focal / fv_s[:, :, 2]
            px = fv_s[:, :, 0] * inv_z + (rw * 0.5)
            py = -fv_s[:, :, 1] * inv_z + (rh * 0.5)

            # Fast viewport culling
            in_bounds = (
                (np.max(px, axis=1) >= -4.0)
                & (np.min(px, axis=1) <= rw + 4.0)
                & (np.max(py, axis=1) >= -4.0)
                & (np.min(py, axis=1) <= rh + 4.0)
            )
            f_vis = f_sorted[in_bounds]
            px_vis = np.round(px[in_bounds]).astype(np.int32)
            py_vis = np.round(py[in_bounds]).astype(np.int32)

            norms = layer.normals[f_vis]
            base_c = layer.base_rgb[f_vis]
            rim_w = layer.rim_weight[f_vis]

            # Subtle directional diffuse shading from the low setting sun + cool sky fill
            ndotl = np.maximum(0.0, norms @ sun_dir)
            sky_fill = np.clip(0.5 + 0.5 * norms[:, 1], 0.0, 1.0)
            lit_scale = (0.72 + 0.24 * sky_fill + 0.34 * ndotl)[:, None]
            cols = np.clip(base_c * lit_scale, 0.0, 255.0).astype(np.uint8)

            # Rim intensity stored in grayscale for fast per-frame warm tint modulation
            rim_strength = np.clip(
                (np.power(ndotl, 1.8) * 0.82 + np.maximum(0.0, norms[:, 1]) * 0.14) * rim_w * 255.0,
                0.0,
                255.0,
            ).astype(np.uint8)

            draw_poly = pygame_mod.draw.polygon
            for i in range(f_vis.shape[0]):
                tri = (
                    (int(px_vis[i, 0]), int(py_vis[i, 0])),
                    (int(px_vis[i, 1]), int(py_vis[i, 1])),
                    (int(px_vis[i, 2]), int(py_vis[i, 2])),
                )
                draw_poly(surf, (int(cols[i, 0]), int(cols[i, 1]), int(cols[i, 2]), 255), tri)
                rv = int(rim_strength[i])
                if rv > 6:
                    draw_poly(rim_surf, (rv, rv, rv, 255), tri)

    if ss > 1:
        surf = pygame_mod.transform.smoothscale(surf, (width, height))
        rim_surf = pygame_mod.transform.smoothscale(rim_surf, (width, height))

    # Extract (H, W, 4) uint8 RGBA and (H, W) float32 rim intensity cleanly
    rgb = np.transpose(pygame_mod.surfarray.array3d(surf), (1, 0, 2)).astype(np.uint8)
    alpha = np.transpose(pygame_mod.surfarray.array_alpha(surf), (1, 0)).astype(np.uint8)
    rgba = np.concatenate((rgb, alpha[:, :, None]), axis=2)

    rim_rgb = np.transpose(pygame_mod.surfarray.array3d(rim_surf), (1, 0, 2))
    rim_map = (rim_rgb[:, :, 0].astype(np.float32) / 255.0) * (alpha.astype(np.float32) / 255.0)
    return rgba, rim_map.astype(np.float32)


# ---------------------------------------------------------------------------
# High-Density 3D Ocean & Wet-Sand Swash Mesh (Vectorized NumPy)
# ---------------------------------------------------------------------------


class OceanSwashMesh:  # pylint: disable=too-many-instance-attributes
    """Vectorized 3D ocean + wet-sand swash mesh with Gerstner swells & FFT ripples.

    Maintains explicit 3D vertices ``(R, C, 3)``, triangle indices ``(T, 3)``
    (``>= 41,600`` triangles in export mode), normals ``(R, C, 3)``, foam, and
    swash thickness—all pre-allocated once at initialization for flat memory.
    """

    def __init__(  # pylint: disable=too-many-locals,too-many-statements
        self, preset: QualityPreset, width: int, height: int
    ) -> None:
        self.rows: int = preset.ocean_rows
        self.cols: int = preset.ocean_cols
        self.width: int = width
        self.height: int = height
        self.focal: float = CAMERA_FOCAL_RATIO * float(height)
        self.cam_rot: np.ndarray = build_fixed_camera_matrix()

        # Nonlinear depth distribution: dense near-shore surf/swash, smooth out to 680m horizon
        u_depth = np.linspace(0.0, 1.0, self.rows, dtype=np.float32)
        z_line = (680.0 * np.power(5.2 / 680.0, np.power(u_depth, 0.86))).astype(np.float32)
        # Ensure strictly descending (far -> near)
        self.base_z_line: np.ndarray = z_line
        self.split_row: int = int(np.searchsorted(-z_line, -HEADLAND_OCEAN_SPLIT_Z))
        self.split_row = max(1, min(self.rows - 2, self.split_row))

        # Horizontal frustum-fitted grid with 12% margin so Gerstner shifts never expose borders
        half_frustum = (float(width) * 0.5 / self.focal) * 1.12
        u_col = np.linspace(-1.0, 1.0, self.cols, dtype=np.float32)

        self.base_z: np.ndarray = np.broadcast_to(z_line[:, None], (self.rows, self.cols)).copy()
        self.base_x: np.ndarray = (z_line[:, None] * half_frustum * u_col[None, :]).astype(
            np.float32
        )

        # Precompute static sandy cove bathymetry & coastline curve
        shore_z = (
            19.5
            + 0.28 * np.maximum(0.0, self.base_x)
            + 0.08 * np.maximum(0.0, -self.base_x)
        ).astype(np.float32)
        self.shore_z: np.ndarray = shore_z
        dz_shore = shore_z - self.base_z
        self.beach_y: np.ndarray = np.where(
            self.base_z >= shore_z,
            -0.055 * (self.base_z - shore_z),
            0.032 * dz_shore + 0.0006 * dz_shore * dz_shore,
        ).astype(np.float32)

        # Explicit 3D triangle index buffer (2 * (R-1) * (C-1), 3)
        rr, cc = np.meshgrid(
            np.arange(self.rows - 1, dtype=np.int32),
            np.arange(self.cols - 1, dtype=np.int32),
            indexing="ij",
        )
        i00 = (rr * self.cols + cc).ravel()
        i01 = i00 + 1
        i10 = i00 + self.cols
        i11 = i10 + 1
        t1 = np.stack((i00, i10, i11), axis=1)
        t2 = np.stack((i00, i11, i01), axis=1)
        self.triangles: np.ndarray = np.vstack((t1, t2)).astype(np.int32)

        # Precompute 5 layered trochoidal/Gerstner ocean wave components:
        # (kx, kz, amplitude, phase_speed, steepness)
        self._gerstner_params: tuple[tuple[float, float, float, float, float], ...] = (
            (-0.016, 0.165, 0.36, 1.42, 0.44),  # Primary Pacific swell rolling shoreward
            (0.022, 0.255, 0.21, 1.78, 0.40),   # Secondary gently angled cross-swell
            (-0.036, 0.390, 0.11, 2.28, 0.34),  # Mid-period shore roller chop
            (0.048, 0.610, 0.052, 2.82, 0.28),  # Short wind-wave facet texture
            (-0.068, 0.920, 0.026, 3.35, 0.22), # Fine surface undulation
        )
        self._gerstner_dot: list[np.ndarray] = [
            (kx * self.base_x + kz * self.base_z).astype(np.float32)
            for kx, kz, _, _, _ in self._gerstner_params
        ]

        # Precompute 16-band FFT spectrum anisotropic horizontal capillary wavelets.
        # Irregular golden-angle azimuths & small |kx| << kz prevent artificial checkerboards
        # so the golden sun reflection fractures organically like real wind/music ripples!
        rng_rip = np.random.default_rng(13099)
        self._fft_phases: list[np.ndarray] = []
        self._fft_weights: list[np.ndarray] = []
        self._fft_kx: np.ndarray = np.zeros(N_SPECTRUM_BANDS, dtype=np.float32)
        self._fft_kz: np.ndarray = np.zeros(N_SPECTRUM_BANDS, dtype=np.float32)
        self._fft_speed: np.ndarray = np.zeros(N_SPECTRUM_BANDS, dtype=np.float32)

        sun_corridor_x = self.base_z * SUN_AZIMUTH_X
        corridor_env = np.exp(
            -0.5 * ((self.base_x - sun_corridor_x) / np.maximum(5.0, self.base_z * 0.30)) ** 2
        ).astype(np.float32)
        near_env = np.clip((105.0 - self.base_z) / 82.0, 0.20, 1.0).astype(np.float32)

        for b in range(N_SPECTRUM_BANDS):
            u_b = b / float(N_SPECTRUM_BANDS - 1)
            kz_b = float(0.55 + 4.1 * (u_b**1.28)) * float(rng_rip.uniform(0.88, 1.14))
            # Gently skewed horizontal wave crests (6:1 to 11:1 horizontal anisotropy)
            angle_skew = float(rng_rip.uniform(-0.18, 0.18))
            kx_b = float(kz_b * angle_skew)
            spd_b = float(1.3 + 4.4 * u_b) * float(rng_rip.uniform(0.90, 1.12))
            ph0 = float(rng_rip.uniform(0.0, 2.0 * math.pi))
            # Slight curved wavefront warp breaks up straight-line periodicity organically
            warp = 0.42 * np.sin(self.base_x * (0.14 + 0.05 * b) + ph0)
            self._fft_kx[b] = kx_b
            self._fft_kz[b] = kz_b
            self._fft_speed[b] = spd_b
            self._fft_phases.append(
                (kx_b * self.base_x + kz_b * self.base_z + warp + ph0).astype(np.float32)
            )
            z_center = 48.0 * ((1.0 - u_b) ** 1.35) + 7.2
            z_spread = 20.0 + 34.0 * (1.0 - u_b)
            band_zone = np.exp(-0.5 * ((self.base_z - z_center) / z_spread) ** 2).astype(
                np.float32
            )
            self._fft_weights.append(
                ((0.36 + 0.64 * corridor_env) * (0.45 * near_env + 0.55 * band_zone)).astype(
                    np.float32
                )
            )

        # Pre-allocated per-frame mesh state arrays (zero per-frame heap growth!)
        self.verts: np.ndarray = np.zeros((self.rows, self.cols, 3), dtype=np.float32)
        self.normals: np.ndarray = np.zeros((self.rows, self.cols, 3), dtype=np.float32)
        self.foam: np.ndarray = np.zeros((self.rows, self.cols), dtype=np.float32)
        self.swash_depth: np.ndarray = np.zeros((self.rows, self.cols), dtype=np.float32)
        self.screen_x: np.ndarray = np.zeros((self.rows, self.cols), dtype=np.float32)
        self.screen_y: np.ndarray = np.zeros((self.rows, self.cols), dtype=np.float32)
        self.vert_rgb: np.ndarray = np.zeros((self.rows, self.cols, 3), dtype=np.float32)

        # Pre-allocated screen-row resample buffers for vectorized strip rasterization
        self._row_sy: np.ndarray = np.zeros((self.rows, self.width), dtype=np.float32)
        self._row_rgb: np.ndarray = np.zeros((self.rows, self.width, 3), dtype=np.float32)
        self._screen_xs: np.ndarray = np.arange(self.width, dtype=np.float32)
        self._screen_ys: np.ndarray = np.arange(self.height, dtype=np.int32)

        # Diagnostic metrics for deterministic testing
        self.last_ripple_rms: float = 0.0
        self.last_wave_height_rms: float = 0.0

    @property
    def triangle_count(self) -> int:
        """Total triangle count of the ocean & wet-sand swash mesh."""
        return int(self.triangles.shape[0])

    @property
    def vertex_count(self) -> int:
        """Total vertex count of the ocean & wet-sand swash mesh."""
        return int(self.rows * self.cols)

    def update(  # pylint: disable=too-many-arguments,too-many-positional-arguments,too-many-locals,too-many-statements
        self,
        t_sec: float,
        spec_bands: np.ndarray,
        bass_surge: float,
        mid_energy: float,
        high_shimmer: float,
        transient_flux: float,
        palette: dict[str, np.ndarray],
        sun_dir: np.ndarray,
    ) -> None:
        """Update 3D Gerstner waves, receding swash, FFT ripples & sunset shading in-place."""
        # Depth attenuation: waves shoal and damp smoothly onto the wide sandy beach
        water_depth = np.maximum(0.0, -self.beach_y)
        swell_mask = np.clip(water_depth / 1.45, 0.0, 1.0).astype(np.float32)
        shoal_boost = (
            1.0 + 0.42 * np.exp(-0.5 * ((self.base_z - 34.0) / 11.0) ** 2)
        ).astype(np.float32)

        # Gentle serene bass swell lift (+/- 12% max so rolling waves remain natural & calm)
        bass_lift = float(1.0 + 0.14 * bass_surge)

        disp_x = np.zeros((self.rows, self.cols), dtype=np.float32)
        disp_y = np.zeros((self.rows, self.cols), dtype=np.float32)
        disp_z = np.zeros((self.rows, self.cols), dtype=np.float32)
        dnx = np.zeros((self.rows, self.cols), dtype=np.float32)
        dnz = np.zeros((self.rows, self.cols), dtype=np.float32)
        crest_accum = np.zeros((self.rows, self.cols), dtype=np.float32)

        # 1) Layered trochoidal / Gerstner rolling ocean swells
        for idx, (kx, kz, amp, spd, steep) in enumerate(self._gerstner_params):
            k_mag = math.hypot(kx, kz)
            inv_k = 1.0 / max(1e-5, k_mag)
            dir_x = kx * inv_k
            dir_z = kz * inv_k
            a_eff = amp * bass_lift
            phase = self._gerstner_dot[idx] + float(spd * t_sec)
            c_p = np.cos(phase)
            s_p = np.sin(phase)

            amp_grid = (a_eff * swell_mask * shoal_boost).astype(np.float32)
            disp_x -= steep * amp_grid * dir_x * c_p
            disp_z -= steep * amp_grid * dir_z * c_p
            disp_y += amp_grid * s_p

            # Analytical surface slopes from Gerstner wave train
            slope = amp_grid * k_mag * c_p
            dnx += dir_x * slope
            dnz += dir_z * slope
            # Wave crests pinch sharply where sin(phase) peaks
            if idx < 3:
                crest_accum += np.maximum(0.0, s_p - 0.55) * (amp * 3.8) * shoal_boost

        # 2) Periodic translucent swash sheets washing up & receding across the wide wet sand
        swash_phase = (
            float(0.58 * t_sec)
            + 0.048 * self.base_x
            + 0.38 * np.sin(self.base_x * 0.14 + float(0.24 * t_sec))
        )
        swash_wave = (0.5 + 0.5 * np.sin(swash_phase)).astype(np.float32)
        swash_wave2 = (0.5 + 0.5 * np.sin(swash_phase * 1.61 + 1.35)).astype(np.float32)
        swash_reach = (
            6.8 + 4.8 * swash_wave + 1.8 * swash_wave2 + 1.1 * float(bass_surge)
        ).astype(np.float32)
        swash_front_z = self.shore_z - swash_reach
        dist_into_swash = self.base_z - swash_front_z

        # Thin glassy water sheet gliding over the sloping beach
        in_swash = (self.base_z < self.shore_z) & (dist_into_swash > 0.0)
        swash_thick = np.where(
            in_swash,
            np.clip(dist_into_swash / np.maximum(2.0, swash_reach), 0.0, 1.0) * 0.10,
            0.0,
        ).astype(np.float32)
        self.swash_depth[:] = swash_thick

        # Residual wet-sand mirror zone glides smoothly down into the foreground cove!
        max_wet_z = self.shore_z - 14.2
        sand_wetness = np.clip((self.base_z - max_wet_z) / 11.5, 0.0, 1.0).astype(np.float32)
        wet_mirror = np.maximum(
            np.clip(swash_thick * 16.0, 0.0, 1.0),
            sand_wetness * 0.92,
        ).astype(np.float32)
        liquid_mask = np.maximum(
            np.clip(water_depth * 3.0, 0.0, 1.0),
            wet_mirror,
        ).astype(np.float32)

        # 3) 16-Band FFT Spectrum-Locked Capillary Ripples (driving golden reflection shimmer!)
        rip_y = np.zeros((self.rows, self.cols), dtype=np.float32)
        rip_nx = np.zeros((self.rows, self.cols), dtype=np.float32)
        rip_nz = np.zeros((self.rows, self.cols), dtype=np.float32)

        for b in range(N_SPECTRUM_BANDS):
            band_val = float(spec_bands[b]) if b < spec_bands.shape[0] else 0.0
            amp_b = 0.0022 + 0.022 * band_val
            if amp_b < 0.0024:
                continue
            ph_b = self._fft_phases[b] + float(self._fft_speed[b] * t_sec)
            w_b = self._fft_weights[b] * liquid_mask
            s_b = np.sin(ph_b)
            c_b = np.cos(ph_b)
            rip_y += (amp_b * 0.30) * w_b * s_b
            slope_scale = amp_b * (1.15 + 0.55 * float(b) / float(N_SPECTRUM_BANDS))
            rip_nx += (slope_scale * self._fft_kx[b]) * w_b * c_b
            rip_nz += (slope_scale * self._fft_kz[b]) * w_b * c_b

        self.last_ripple_rms = float(np.sqrt(np.mean(rip_nx * rip_nx + rip_nz * rip_nz)))
        self.last_wave_height_rms = float(np.sqrt(np.mean(disp_y * disp_y)))

        # Combine 3D displaced surface coordinates
        sea_y = disp_y + rip_y * 0.40
        surface_y = np.where(
            self.base_z < self.shore_z,
            self.beach_y + swash_thick + rip_y * wet_mirror * 0.24,
            sea_y,
        ).astype(np.float32)

        wx = self.base_x + disp_x
        wz = self.base_z + disp_z
        self.verts[:, :, 0] = wx
        self.verts[:, :, 1] = surface_y
        self.verts[:, :, 2] = wz

        # Combined surface normal (Gerstner swell slope + FFT spectrum capillary ripples)
        beach_slope_z = np.where(self.base_z < self.shore_z, -0.026, 0.0).astype(np.float32)
        nx_tot = -(dnx * swell_mask + rip_nx * (0.62 + 0.52 * mid_energy))
        nz_tot = -(dnz * swell_mask + rip_nz * (0.72 + 0.62 * high_shimmer)) + beach_slope_z
        ny_tot = np.ones((self.rows, self.cols), dtype=np.float32)
        inv_len = 1.0 / np.sqrt(nx_tot * nx_tot + ny_tot * ny_tot + nz_tot * nz_tot)
        nx_n = (nx_tot * inv_len).astype(np.float32)
        ny_n = (ny_tot * inv_len).astype(np.float32)
        nz_n = (nz_tot * inv_len).astype(np.float32)
        self.normals[:, :, 0] = nx_n
        self.normals[:, :, 1] = ny_n
        self.normals[:, :, 2] = nz_n

        # 4) White-capped wave crests offshore + lacy receding swash foam on wet beach
        foam_noise = (
            0.54
            + 0.26 * np.sin(wx * 0.44 + wz * 0.35 + float(0.85 * t_sec))
            + 0.20 * np.cos(wx * 1.18 - wz * 0.78 - float(1.25 * t_sec))
        ).astype(np.float32)
        crest_foam = np.clip((crest_accum - 0.26) * 1.95 * foam_noise, 0.0, 0.94) * swell_mask

        # Crisp lacy foam line along the advancing/receding swash tongue + secondary surf roller
        swash_edge = np.exp(-0.5 * ((dist_into_swash - 0.45) / 0.68) ** 2).astype(np.float32)
        swash_lace = (
            swash_edge
            * (0.55 + 0.45 * swash_wave)
            * np.clip(foam_noise * 1.35, 0.0, 1.0)
            * (self.base_z < self.shore_z + 2.5)
        )
        # Rolling offshore breaking wave lines moving shoreward
        roller1 = np.exp(-0.5 * ((self.base_z - (self.shore_z + 6.5)) / 3.8) ** 2).astype(
            np.float32
        )
        roller2 = np.exp(-0.5 * ((self.base_z - (self.shore_z + 22.0)) / 6.5) ** 2).astype(
            np.float32
        )
        wave_crest_sig = np.clip(
            np.sin(self._gerstner_dot[0] + float(1.42 * t_sec)) - 0.18, 0.0, 1.0
        )
        breaker_foam = (
            (roller1 * 0.92 + roller2 * 0.65)
            * np.power(wave_crest_sig, 0.75)
            * np.clip(foam_noise * 1.30, 0.0, 1.0)
        )
        # Subtle surf-foam collar where ocean swells lap against the right headland cliff base
        head_x = (
            10.5
            + 0.25 * np.maximum(0.0, self.base_z - 18.0)
            - 13.8 * np.exp(-0.5 * ((self.base_z - 92.0) / 34.0) ** 2)
        ).astype(np.float32)
        head_foam = (
            np.exp(-0.5 * ((self.base_x - head_x) / 3.8) ** 2)
            * ((self.base_z >= 22.0) & (self.base_z <= 120.0))
            * (0.38 + 0.48 * np.clip(np.sin(self.base_z * 0.28 + float(1.5 * t_sec)), 0.0, 1.0))
            * foam_noise
            * 0.72
        ).astype(np.float32)
        foam_tot = np.clip(
            crest_foam + swash_lace * 0.90 + breaker_foam + head_foam, 0.0, 0.96
        ).astype(np.float32)
        self.foam[:] = foam_tot

        # 5) Physically-inspired Sunset Reflection, Fresnel & Golden Mirror Path Shading
        vx = CAMERA_POS[0] - wx
        vy = CAMERA_POS[1] - surface_y
        vz = CAMERA_POS[2] - wz
        v_inv = 1.0 / np.maximum(1e-4, np.sqrt(vx * vx + vy * vy + vz * vz))
        vx *= v_inv
        vy *= v_inv
        vz *= v_inv

        ndotv = np.clip(nx_n * vx + ny_n * vy + nz_n * vz, 0.02, 1.0)
        fresnel = (0.06 + 0.94 * np.power(1.0 - ndotv, 3.8)).astype(np.float32)

        # Reflected view ray R = 2*(N·V)*N - V
        two_nv = 2.0 * ndotv
        rx = two_nv * nx_n - vx
        ry = np.clip(two_nv * ny_n - vy, 0.0, 1.0)
        rz = two_nv * nz_n - vz

        # Sample reflected sunset sky gradient along reflected elevation ry
        t_sky = np.clip(ry * 2.3, 0.0, 1.0)[:, :, None]
        t_hi = np.clip((ry - 0.16) * 2.1, 0.0, 1.0)[:, :, None]
        refl_sky = (
            palette["horizon"][None, None, :] * (1.0 - t_sky)
            + palette["mid_sky"][None, None, :] * t_sky
        )
        refl_sky = refl_sky * (1.0 - t_hi) + palette["upper_sky"][None, None, :] * t_hi

        # Subtle dark silhouette reflection of the right-side headland across the right cove water
        head_refl_mask = np.clip((wx - (10.5 + wz * 0.16)) / 22.0, 0.0, 1.0) * np.clip(
            (135.0 - wz) / 95.0, 0.0, 1.0
        )
        refl_sky *= (1.0 - 0.64 * head_refl_mask)[:, :, None]

        # Golden Sun Mirror Path: dual specular lobe driven by FFT-perturbed reflection ray!
        rdotl = np.clip(rx * sun_dir[0] + ry * sun_dir[1] + rz * sun_dir[2], 0.0, 1.0)
        spec_broad = np.power(rdotl, 16.0) * (0.64 + 0.28 * mid_energy)
        spec_glint = np.power(rdotl, 92.0) * (1.18 + 1.10 * high_shimmer + 0.55 * transient_flux)
        sparkle_pat = np.maximum(
            0.0, np.sin(wx * 2.1 + wz * 5.6 + float(3.8 * t_sec)) * np.cos(wx * 0.9 - wz * 3.1)
        )
        spec_spark = (
            np.power(rdotl, 200.0) * (0.85 + 1.35 * high_shimmer) * (0.35 + 0.65 * sparkle_pat)
        )

        sun_path_rgb = (
            palette["sun_glow"][None, None, :] * spec_broad[:, :, None]
            + palette["sun_core"][None, None, :] * (spec_glint + spec_spark)[:, :, None]
        )

        # Deep water subsurface body + shadowed wave fronts vs warm backlit crests
        wave_shadow = np.clip(0.84 + 0.42 * disp_y, 0.48, 1.24)
        body_col = palette["water_deep"][None, None, :] * wave_shadow[:, :, None]
        subsurf = np.maximum(0.0, disp_y) * np.power(np.clip(rdotl, 0.0, 1.0), 4.0) * 0.38
        body_col = body_col + palette["sun_glow"][None, None, :] * subsurf[:, :, None]

        water_col = body_col * (1.0 - fresnel[:, :, None]) + refl_sky * fresnel[:, :, None]
        water_col = water_col + sun_path_rgb * (0.44 + 0.56 * fresnel)[:, :, None]

        # Blend ocean seamlessly into glassy mirror-wet sand -> matte damp twilight beach sand
        dry_sand_rgb = palette["sand_wet"] * np.array([1.22, 1.14, 1.04], dtype=np.float32)
        sand_grain = (
            0.94 + 0.06 * np.sin(wx * 5.2 + wz * 3.9) * np.cos(wx * 2.7 - wz * 6.1)
        ).astype(np.float32)
        sand_base = (
            dry_sand_rgb[None, None, :] * (1.0 - wet_mirror[:, :, None])
            + palette["sand_wet"][None, None, :] * wet_mirror[:, :, None]
        ) * sand_grain[:, :, None]

        # Glassy wet sand mirror reflects sunset sky & FFT-rippled golden sun path into foreground!
        sand_refl_w = (wet_mirror * (0.42 + 0.52 * fresnel)).astype(np.float32)
        sand_col = (
            sand_base * (1.0 - sand_refl_w[:, :, None])
            + refl_sky * sand_refl_w[:, :, None]
            + sun_path_rgb * (wet_mirror * (0.62 + 0.38 * fresnel))[:, :, None]
        )

        sea_blend = np.clip((self.base_z - (self.shore_z - 1.5)) / 4.2, 0.0, 1.0).astype(np.float32)
        swash_sheen = np.clip(swash_thick * 11.0, 0.0, 0.62).astype(np.float32)
        surf_col = (
            sand_col * (1.0 - sea_blend[:, :, None])
            + water_col * sea_blend[:, :, None]
            + refl_sky * (swash_sheen * (1.0 - sea_blend) * 0.28)[:, :, None]
        )

        # Blend warm sunset-tinted wave crests & receding swash foam
        foam_rgb = palette["foam"][None, None, :] * (
            0.84 + 0.22 * np.clip(rdotl, 0.0, 1.0)
        )[:, :, None]
        surf_col = surf_col * (1.0 - foam_tot[:, :, None]) + foam_rgb * foam_tot[:, :, None]

        # Gentle horizon atmospheric haze blending far water smoothly into glowing sky
        haze = np.clip((wz - 190.0) / 470.0, 0.0, 0.72).astype(np.float32)
        surf_col = (
            surf_col * (1.0 - haze[:, :, None])
            + (palette["horizon"] * 0.88 + palette["mid_sky"] * 0.12)[None, None, :]
            * haze[:, :, None]
        )
        self.vert_rgb[:] = np.clip(surf_col, 0.0, 255.0)

        # 6) Project 3D displaced mesh vertices through fixed tripod camera
        rel_x = wx - CAMERA_POS[0]
        rel_y = surface_y - CAMERA_POS[1]
        rel_z = wz - CAMERA_POS[2]
        r_mat = self.cam_rot
        cx = rel_x * r_mat[0, 0] + rel_y * r_mat[0, 1] + rel_z * r_mat[0, 2]
        cy = rel_x * r_mat[1, 0] + rel_y * r_mat[1, 1] + rel_z * r_mat[1, 2]
        cz = np.maximum(0.4, rel_x * r_mat[2, 0] + rel_y * r_mat[2, 1] + rel_z * r_mat[2, 2])
        inv_cz = self.focal / cz
        self.screen_x[:] = cx * inv_cz + (self.width * 0.5)
        self.screen_y[:] = -cy * inv_cz + (self.height * 0.5)

        # Resample each projected 3D mesh row onto exact screen columns [0 .. W-1]
        xs = self._screen_xs
        for r in range(self.rows):
            sx_r = self.screen_x[r]
            sy_r = self.screen_y[r]
            rgb_r = self.vert_rgb[r]
            self._row_sy[r] = np.interp(xs, sx_r, sy_r)
            self._row_rgb[r, :, 0] = np.interp(xs, sx_r, rgb_r[:, 0])
            self._row_rgb[r, :, 1] = np.interp(xs, sx_r, rgb_r[:, 1])
            self._row_rgb[r, :, 2] = np.interp(xs, sx_r, rgb_r[:, 2])

    def rasterize_slice(  # pylint: disable=too-many-locals
        self, fb: np.ndarray, row_start: int, row_end: int
    ) -> None:
        """Back-to-front vectorized strip rasterizer with vertical Gouraud interpolation.

        Preserves authentic 3D wave-crest occlusion (closer crests hide troughs behind them)
        and smooth vertical/horizontal color transitions with zero triangle seam flicker.
        """
        r0 = max(0, int(row_start))
        r1 = min(self.rows - 1, int(row_end))
        h = self.height
        y_grid = self._screen_ys

        for r in range(r0, r1):
            sy_top = self._row_sy[r]
            sy_bot = self._row_sy[r + 1]
            # Guarantee at least 1px coverage when crest overlaps trough
            y0 = np.clip(np.floor(sy_top).astype(np.int32), 0, h - 1)
            y1 = np.clip(np.ceil(sy_bot).astype(np.int32), 0, h - 1)
            ymin = int(np.min(y0))
            ymax = int(np.max(y1))
            if ymax < ymin:
                continue

            yy = y_grid[ymin : ymax + 1, None]
            mask = (yy >= y0[None, :]) & (yy <= y1[None, :])
            if not np.any(mask):
                continue

            span = np.maximum(1.0, (sy_bot - sy_top))[None, :]
            t = np.clip((yy.astype(np.float32) - sy_top[None, :]) / span, 0.0, 1.0)
            c0 = self._row_rgb[r][None, :, :]
            c1 = self._row_rgb[r + 1][None, :, :]
            interp = c0 + (c1 - c0) * t[:, :, None]

            band = fb[ymin : ymax + 1]
            band[mask] = interp[mask]


# ---------------------------------------------------------------------------
# Main Pacific Northwest Coastal Sunset 3D Renderer
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _SparseStaticLayer:
    """Compact non-zero pixel cache of a pre-baked static layer for fast compositing."""

    ys: np.ndarray
    xs: np.ndarray
    rgb: np.ndarray  # (K, 3) float32
    alpha: np.ndarray  # (K, 1) float32
    rim: np.ndarray  # (K, 1) float32


def _pack_sparse_layer(rgba: np.ndarray, rim_map: np.ndarray) -> _SparseStaticLayer:
    """Pack only non-transparent pixels of a static RGBA layer into compact 1D arrays."""
    ys, xs = np.nonzero(rgba[:, :, 3] > 0)
    if ys.size == 0:
        empty_i = np.zeros((0,), dtype=np.int32)
        return _SparseStaticLayer(
            ys=empty_i,
            xs=empty_i,
            rgb=np.zeros((0, 3), dtype=np.float32),
            alpha=np.zeros((0, 1), dtype=np.float32),
            rim=np.zeros((0, 1), dtype=np.float32),
        )
    return _SparseStaticLayer(
        ys=ys.astype(np.int32),
        xs=xs.astype(np.int32),
        rgb=rgba[ys, xs, :3].astype(np.float32),
        alpha=(rgba[ys, xs, 3].astype(np.float32) / 255.0)[:, None],
        rim=rim_map[ys, xs].astype(np.float32)[:, None],
    )


class SunsetCoastalRenderer:  # pylint: disable=too-many-instance-attributes
    """High-detail locked-tripod 3D coastal sunset visualizer with flat memory profile."""

    def __init__(  # pylint: disable=too-many-arguments,too-many-positional-arguments,too-many-locals
        self,
        pygame_mod: Any,
        audio: SunsetAudioData,
        width: int = EXPORT_W,
        height: int = EXPORT_H,
        quality: str = "export",
    ) -> None:
        self.pg = pygame_mod
        self.audio = audio
        self.width = int(width)
        self.height = int(height)
        self.preset = get_quality_preset(quality)
        self.focal = CAMERA_FOCAL_RATIO * float(self.height)

        # Strictly fixed tripod camera (never modified across frames)
        self.camera_pos: np.ndarray = CAMERA_POS.copy()
        self.camera_target: np.ndarray = CAMERA_TARGET.copy()
        self.camera_rot: np.ndarray = build_fixed_camera_matrix()

        # Horizon line on screen computed analytically from fixed camera pitch
        horizon_cy = float(self.camera_rot[1, 2])
        horizon_cz = max(1e-4, float(self.camera_rot[2, 2]))
        self.horizon_y: int = int(
            round(-horizon_cy / horizon_cz * self.focal + self.height * 0.5)
        )
        self.sky_h: int = min(self.height, max(16, self.horizon_y + 24))

        # Precompute sky pixel coordinates & Bayer 4x4 ordered dithering matrix once
        self._bayer_dither: np.ndarray = build_bayer_dither_map(
            self.height, self.width, strength=0.88
        )
        self._sky_y_norm: np.ndarray = np.linspace(
            0.0, 1.0, self.sky_h, dtype=np.float32
        )[:, None]
        self._sky_x_grid: np.ndarray = np.arange(self.width, dtype=np.float32)[None, :]
        self._sky_y_grid: np.ndarray = np.arange(self.sky_h, dtype=np.float32)[:, None]

        # Subtle lens vignette precomputed once
        vx = (np.linspace(-1.0, 1.0, self.width, dtype=np.float32))[None, :]
        vy = (np.linspace(-1.0, 1.0, self.height, dtype=np.float32))[:, None]
        self._vignette: np.ndarray = np.clip(
            1.0 - 0.14 * (vx * vx * 0.85 + vy * vy), 0.78, 1.0
        ).astype(np.float32)[:, :, None]

        # Precompute 3 wispy multi-layered cloud textures once (pre-doubled for O(1) scroll)
        self._cloud_dens, self._cloud_lit, self._cloud_shd = build_wispy_cloud_layers(
            self.sky_h, self.width, seed=13042
        )

        # Compile ALL static 3D coastal geometry ONCE at initialization, then pack sparsely
        self.static_scene: StaticCoastalScene = build_static_coastal_scene(self.preset)
        base_sun = self.sun_direction_for_frame(0)
        ss = self.preset.static_supersample
        far_rgba, far_rim = _rasterize_static_layer_rgba(
            self.pg,
            self.static_scene.far_seastacks,
            self.width,
            self.height,
            self.camera_rot,
            base_sun,
            supersample=ss,
        )
        head_rgba, head_rim = _rasterize_static_layer_rgba(
            self.pg,
            self.static_scene.right_headland,
            self.width,
            self.height,
            self.camera_rot,
            base_sun,
            supersample=ss,
        )
        fg_rgba, fg_rim = _rasterize_static_layer_rgba(
            self.pg,
            self.static_scene.foreground_beach,
            self.width,
            self.height,
            self.camera_rot,
            base_sun,
            supersample=ss,
        )
        self._far_sparse = _pack_sparse_layer(far_rgba, far_rim)
        self._head_sparse = _pack_sparse_layer(head_rgba, head_rim)
        self._fg_sparse = _pack_sparse_layer(fg_rgba, fg_rim)

        # High-density vectorized 3D ocean & wet-sand swash mesh
        self.ocean: OceanSwashMesh = OceanSwashMesh(self.preset, self.width, self.height)

        # Pre-allocated reusable framebuffer & output Pygame Surface (flat memory!)
        self._fb: np.ndarray = np.zeros((self.height, self.width, 3), dtype=np.float32)
        self._fb_u8: np.ndarray = np.zeros((self.height, self.width, 3), dtype=np.uint8)
        self._surface = self.pg.Surface((self.width, self.height))

        # Per-frame diagnostic state
        self.last_spectrum: np.ndarray = np.zeros(N_SPECTRUM_BANDS, dtype=np.float32)
        self.last_ripple_rms: float = 0.0

    @property
    def total_triangles(self) -> int:
        """Combined static + dynamic 3D triangle count of the coastal scene."""
        return self.static_scene.total_triangles + self.ocean.triangle_count

    def camera_state_for_frame(self, frame_idx: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return strictly locked tripod (position, target, rotation_matrix) for any frame."""
        _ = frame_idx  # Intentionally invariant — locked-off tripod camera!
        return self.camera_pos, self.camera_target, self.camera_rot

    def sun_direction_for_frame(self, frame_idx: int) -> np.ndarray:
        """Return normalized world direction toward the low setting sun."""
        frac = float(frame_idx) / float(max(1, self.audio.total_frames - 1))
        elev = SUN_BASE_ELEV * (1.0 - frac) + SUN_END_ELEV * frac
        vec = np.array([SUN_AZIMUTH_X, elev, 1.0], dtype=np.float32)
        return (vec / float(np.linalg.norm(vec))).astype(np.float32)

    def _project_direction(self, world_dir: np.ndarray) -> tuple[float, float]:
        """Project an infinite sky direction vector onto screen (sx, sy)."""
        cam_d = self.camera_rot @ world_dir
        cz = max(1e-4, float(cam_d[2]))
        sx = (float(cam_d[0]) / cz) * self.focal + self.width * 0.5
        sy = -(float(cam_d[1]) / cz) * self.focal + self.height * 0.5
        return sx, sy

    def _render_sky_and_clouds(  # pylint: disable=too-many-locals
        self,
        t_sec: float,
        palette: dict[str, np.ndarray],
        sun_dir: np.ndarray,
        atmo_warmth: float,
    ) -> None:
        """Render twilight-to-gold sky gradient, low setting sun & slow-drifting wispy clouds."""
        sky_fb = self._fb[: self.sky_h]
        y_n = self._sky_y_norm  # (sky_h, 1) in [0..1] from top to horizon
        w = self.width

        # 4-stop smooth coastal sunset gradient: zenith -> upper_sky -> mid_sky -> horizon
        w0 = np.clip(y_n / 0.36, 0.0, 1.0)[:, :, None]
        w1 = np.clip((y_n - 0.36) / 0.34, 0.0, 1.0)[:, :, None]
        w2 = np.clip((y_n - 0.70) / 0.30, 0.0, 1.0)[:, :, None]

        grad = (
            palette["zenith"][None, None, :] * (1.0 - w0)
            + palette["upper_sky"][None, None, :] * w0
        )
        grad = grad * (1.0 - w1) + palette["mid_sky"][None, None, :] * w1
        grad = grad * (1.0 - w2) + palette["horizon"][None, None, :] * w2
        sky_fb[:] = grad

        # Low setting sun disc + warm fiery Mie atmospheric halo
        sun_sx, sun_sy = self._project_direction(sun_dir)
        dx = (self._sky_x_grid - sun_sx) / float(self.height)
        dy = (self._sky_y_grid - sun_sy) / float(self.height)
        dist = np.sqrt(dx * dx + dy * dy)

        # Rich fiery orange/amber atmospheric scatter without washing out the glowing sun disc
        glow_wide = np.exp(-dist * 4.2) * (0.34 + 0.07 * atmo_warmth)
        glow_inner = np.exp(-dist * 16.5) * 0.42
        horizon_scatter = np.exp(-np.abs(dy) * 15.0) * np.exp(-np.abs(dx) * 2.5) * 0.18
        sky_fb += palette["sun_glow"][None, None, :] * (glow_wide + horizon_scatter)[:, :, None]
        sky_fb += palette["sun_core"][None, None, :] * (glow_inner * 0.35)[:, :, None]

        # Crisp luminous setting sun disc sitting just above the ocean horizon
        sun_r = 0.0255
        disc_edge = np.clip((sun_r - dist) / 0.0036, 0.0, 1.0)
        limb = np.clip(1.0 - 0.20 * (dist / max(1e-4, sun_r)) ** 2, 0.72, 1.0)
        sun_hot = np.array([255.0, 253.0, 236.0], dtype=np.float32)
        disc_col = (
            sun_hot[None, None, :] * limb[:, :, None]
            + palette["sun_glow"][None, None, :] * (1.0 - limb)[:, :, None]
        )
        sky_fb[:] = sky_fb * (1.0 - disc_edge[:, :, None]) + disc_col * disc_edge[:, :, None]

        # 3 multi-layered feathered wispy cloud banks drifting very slowly (zero-copy slice!)
        drift_speeds = (0.0021, 0.0036, 0.0015)  # screen-widths per second
        opacities = (0.60, 0.74, 0.64)
        sun_prox = np.exp(-dist * 2.8).astype(np.float32)

        for li in range(3):
            shift_f = (t_sec * drift_speeds[li] * w) % float(w)
            s0 = int(math.floor(shift_f))
            # Scroll rightward smoothly via pre-doubled texture slice
            off0 = (w - s0) % w
            off1 = (off0 - 1) % w
            frac = float(shift_f - s0)

            dens = (
                self._cloud_dens[li, :, off0 : off0 + w] * (1.0 - frac)
                + self._cloud_dens[li, :, off1 : off1 + w] * frac
            )
            lit = (
                self._cloud_lit[li, :, off0 : off0 + w] * (1.0 - frac)
                + self._cloud_lit[li, :, off1 : off1 + w] * frac
            )
            shd = (
                self._cloud_shd[li, :, off0 : off0 + w] * (1.0 - frac)
                + self._cloud_shd[li, :, off1 : off1 + w] * frac
            )

            warm_w = np.clip(lit * (0.68 + 0.56 * sun_prox), 0.0, 1.0)
            cool_w = np.clip(shd * (1.0 - 0.36 * sun_prox), 0.0, 1.0)
            warm_f = (warm_w / np.maximum(1e-4, warm_w + cool_w))[:, :, None]

            cloud_col = (
                palette["cloud_shadow"][None, None, :] * (1.0 - warm_f)
                + palette["cloud_lit"][None, None, :] * warm_f
                + palette["sun_glow"][None, None, :] * (sun_prox * lit * 0.28)[:, :, None]
            )
            alpha = np.clip(dens * opacities[li], 0.0, 0.88)[:, :, None]
            sky_fb[:] = sky_fb * (1.0 - alpha) + cloud_col * alpha

    def _composite_static(
        self,
        sparse: _SparseStaticLayer,
        rim_tint: np.ndarray,
        rim_gain: float,
    ) -> None:
        """Alpha-blend only non-transparent pixels of a pre-baked static 3D layer."""
        if sparse.ys.size == 0:
            return
        dst = self._fb[sparse.ys, sparse.xs]
        lit = sparse.rgb + sparse.rim * (rim_tint[None, :] * float(rim_gain))
        self._fb[sparse.ys, sparse.xs] = dst * (1.0 - sparse.alpha) + lit * sparse.alpha

    def render_frame(self, frame_idx: int) -> Any:
        """Render a single deterministic frame and return the reusable Pygame Surface."""
        f = max(0, min(self.audio.total_frames - 1, int(frame_idx)))
        t_sec = f / float(self.audio.fps)

        spec = self.audio.spectrum_bands[f]
        bass_s = float(self.audio.bass_surge[f])
        mid_e = float(self.audio.mid_energy[f])
        high_s = float(self.audio.high_shimmer[f])
        flux = float(self.audio.transient_flux[f])
        atmo = float(self.audio.atmo_warmth[f])

        pal_a = SECTION_PALETTES[int(self.audio.section_a[f])]
        pal_b = SECTION_PALETTES[int(self.audio.section_b[f])]
        palette = blend_sunset_palette(pal_a, pal_b, float(self.audio.section_blend[f]))
        sun_dir = self.sun_direction_for_frame(f)

        # 1) Sky dome + setting sun + slow-drifting wispy clouds
        self._render_sky_and_clouds(t_sec, palette, sun_dir, atmo)

        # 2) Distant left/center-left tree-covered sea stacks (behind ocean waves)
        self._composite_static(self._far_sparse, palette["rim_tint"], rim_gain=0.22)

        # 3) Update high-density 3D ocean & wet-sand swash mesh (Gerstner + FFT ripples)
        self.ocean.update(
            t_sec=t_sec,
            spec_bands=spec,
            bass_surge=bass_s,
            mid_energy=mid_e,
            high_shimmer=high_s,
            transient_flux=flux,
            palette=palette,
            sun_dir=sun_dir,
        )
        self.last_spectrum[:] = spec
        self.last_ripple_rms = self.ocean.last_ripple_rms

        # 4) Depth-interleaved ocean + headland + foreground shoreline compositing:
        self.ocean.rasterize_slice(self._fb, 0, self.ocean.split_row)
        self._composite_static(
            self._head_sparse, palette["rim_tint"], rim_gain=0.30 + 0.06 * atmo
        )
        self.ocean.rasterize_slice(self._fb, self.ocean.split_row, self.ocean.rows - 1)
        self._composite_static(
            self._fg_sparse, palette["rim_tint"], rim_gain=0.34 + 0.08 * mid_e
        )

        # 5) Subtle lens vignette + ordered 4x4 Bayer dithering (zero color banding!)
        np.multiply(self._fb, self._vignette, out=self._fb)
        self._fb += self._bayer_dither[:, :, None]
        np.clip(self._fb, 0.0, 255.0, out=self._fb)
        np.copyto(self._fb_u8, self._fb, casting="unsafe")

        self.pg.surfarray.blit_array(self._surface, np.transpose(self._fb_u8, (1, 0, 2)))
        return self._surface


# ---------------------------------------------------------------------------
# Pipeline Loader, Interactive Live Preview & Offline High-Detail MP4 Export
# ---------------------------------------------------------------------------


def _load_sunset_pipeline(  # pylint: disable=too-many-arguments,too-many-positional-arguments,too-many-locals
    pygame_mod: Any,
    track_name: str,
    width: int,
    height: int,
    fps: int,
    quality: str,
    keep_stereo: bool = True,
) -> tuple[SunsetCoastalRenderer, np.ndarray | None, int, Path]:
    """Load master.ogg, arrangement_map.json, and streaming optional stems; build renderer."""
    audio_path = track_master_ogg(track_name)
    map_path = track_map_path(track_name)
    if not audio_path.exists() or not map_path.exists():
        raise FileNotFoundError(
            f"Missing rendered audio/map for '{track_name}'. "
            f"Run: python3 main.py --track {track_name} --render --stems"
        )

    stereo, mono, sr = load_audio_stereo_and_mono(audio_path, sample_rate=SAMPLE_RATE)
    if not keep_stereo:
        stereo = None
    with map_path.open("r", encoding="utf-8") as f:
        amap = json.load(f)

    # Stream each optional stem one at a time -> extract compact 1D RMS & release PCM immediately
    duration_sec = max(0.05, mono.shape[0] / float(sr))
    total_frames = max(1, int(round(duration_sec * fps)))
    out_dir = track_output_dir(track_name)
    stem_rms_envelopes: dict[str, np.ndarray] = {}
    for key, candidates in STEM_FILES.items():
        for fname in candidates:
            spath = out_dir / fname
            if spath.exists():
                _, smono, _ = load_audio_stereo_and_mono(spath, sample_rate=sr)
                rms = _stem_rms_frames(smono, total_frames, sr, fps)
                if rms is not None:
                    stem_rms_envelopes[key] = rms
                del smono
                break

    audio_data = extract_sunset_audio_data(
        mono, sr, amap, fps=fps, stem_rms_envelopes=stem_rms_envelopes
    )
    del mono
    renderer = SunsetCoastalRenderer(
        pygame_mod, audio_data, width=width, height=height, quality=quality
    )
    return renderer, stereo, sr, audio_path


def run_visualizer(  # pylint: disable=too-many-arguments,too-many-positional-arguments,too-many-locals
    track_name: str = DEFAULT_TRACK_NAME,
    width: int = PREVIEW_W,
    height: int = PREVIEW_H,
    fps: int = PREVIEW_FPS,
    quality: str = "preview",
) -> int:
    """Launch interactive live 3D coastal sunset preview synced to master.ogg."""
    # pylint: disable=import-outside-toplevel,no-member
    import pygame

    from player import Deck

    try:
        pygame.mixer.pre_init(SAMPLE_RATE, -16, 2, 1024)
        pygame.init()
        renderer, stereo, sr, _ = _load_sunset_pipeline(
            pygame, track_name, width=width, height=height, fps=fps, quality=quality
        )
    except FileNotFoundError as exc:
        print(exc)
        return 1

    screen = pygame.display.set_mode((width, height))
    pygame.display.set_caption(
        f"{renderer.audio.title_display} — 3D Coastal Sunset ({quality}, "
        f"{renderer.total_triangles:,} tris)"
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
        frame_idx = min(
            renderer.audio.total_frames - 1,
            int((cur_sample / float(sr)) * fps),
        )

        canvas = renderer.render_frame(frame_idx)
        screen.blit(canvas, (0, 0))
        pygame.display.flip()
        clock.tick(fps)

    deck.pause()
    pygame.quit()
    return 0


def export_video(  # pylint: disable=too-many-arguments,too-many-positional-arguments,too-many-locals
    track_name: str = DEFAULT_TRACK_NAME,
    output_path: Path | None = None,
    max_duration: float | None = None,
    width: int = EXPORT_W,
    height: int = EXPORT_H,
    fps: int = EXPORT_FPS,
    quality: str = "export",
) -> int:
    """Deterministically render high-detail MP4 frames and pipe into ffmpeg muxed with OGG."""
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
        renderer, _, _, audio_path = _load_sunset_pipeline(
            pygame,
            track_name,
            width=width,
            height=height,
            fps=fps,
            quality=quality,
            keep_stereo=False,
        )
    except FileNotFoundError as exc:
        print(exc)
        pygame.quit()
        return 1

    out_dir = track_output_dir(track_name)
    out_dir.mkdir(parents=True, exist_ok=True)
    mp4_path = Path(output_path) if output_path is not None else (out_dir / f"{track_name}.mp4")

    total_frames = renderer.audio.total_frames
    if max_duration is not None and max_duration > 0.0:
        total_frames = min(total_frames, max(1, int(round(max_duration * fps))))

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
        f"{width}x{height}",
        "-r",
        str(fps),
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
        f"Exporting {mp4_path} ({width}x{height} @ {fps} FPS, quality={quality}, "
        f"{renderer.total_triangles:,} tris [{renderer.ocean.triangle_count:,} ocean/swash], "
        f"{total_frames} frames / {format_timestamp(total_frames / float(fps))})..."
    )
    t_start = time.monotonic()

    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
        assert proc.stdin is not None
        try:
            for frame_idx in range(total_frames):
                canvas = renderer.render_frame(frame_idx)
                proc.stdin.write(pygame.image.tobytes(canvas, "RGB"))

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
        description="High-detail 3D Pacific Northwest coastal sunset visualizer & MP4 exporter."
    )
    parser.add_argument(
        "--track",
        default=DEFAULT_TRACK_NAME,
        help=f"Track name (default: {DEFAULT_TRACK_NAME})",
    )
    parser.add_argument(
        "--fps",
        type=int,
        default=None,
        help="Target frame rate (default: 30).",
    )
    parser.add_argument(
        "--width",
        type=int,
        default=None,
        help=f"Output width in pixels (default: {PREVIEW_W} preview / {EXPORT_W} export).",
    )
    parser.add_argument(
        "--height",
        type=int,
        default=None,
        help=f"Output height in pixels (default: {PREVIEW_H} preview / {EXPORT_H} export).",
    )
    parser.add_argument(
        "--quality",
        choices=("auto", "preview", "export", "ultra"),
        default="auto",
        help="Mesh & supersampling preset (default: auto -> preview for live, export for video).",
    )
    parser.add_argument(
        "--preview",
        action="store_true",
        help="Launch interactive live preview window (default when not exporting).",
    )
    parser.add_argument(
        "--export-video",
        "--render-video",
        dest="export_video",
        action="store_true",
        help="Export high-detail MP4 via ffmpeg instead of live preview.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional MP4 output path (implies video export unless --preview is set).",
    )
    parser.add_argument(
        "--duration",
        type=float,
        default=None,
        help="Optional duration cap in seconds for quick export smoke checks.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint when running visualizer_sunset_remastered.py directly."""
    args = _parse_args(argv)
    do_export = bool(args.export_video or (args.output is not None and not args.preview))
    if do_export:
        w = args.width if args.width is not None else EXPORT_W
        h = args.height if args.height is not None else EXPORT_H
        fps = args.fps if args.fps is not None else EXPORT_FPS
        qual = "export" if args.quality == "auto" else args.quality
        return export_video(
            track_name=args.track,
            output_path=args.output,
            max_duration=args.duration,
            width=w,
            height=h,
            fps=fps,
            quality=qual,
        )
    w = args.width if args.width is not None else PREVIEW_W
    h = args.height if args.height is not None else PREVIEW_H
    fps = args.fps if args.fps is not None else PREVIEW_FPS
    qual = "preview" if args.quality == "auto" else args.quality
    return run_visualizer(track_name=args.track, width=w, height=h, fps=fps, quality=qual)


__all__ = [
    "CAMERA_FOCAL_RATIO",
    "CAMERA_POS",
    "CAMERA_TARGET",
    "CAMERA_UP",
    "DEFAULT_TRACK_NAME",
    "EXPORT_FPS",
    "EXPORT_H",
    "EXPORT_W",
    "N_SPECTRUM_BANDS",
    "OceanSwashMesh",
    "PREVIEW_FPS",
    "PREVIEW_H",
    "PREVIEW_W",
    "QUALITY_PRESETS",
    "QualityPreset",
    "SECTION_PALETTES",
    "StaticCoastalScene",
    "StaticMeshLayer",
    "SunsetAudioData",
    "SunsetCoastalRenderer",
    "SunsetPalette",
    "blend_sunset_palette",
    "build_bayer_dither_map",
    "build_fixed_camera_basis",
    "build_fixed_camera_matrix",
    "build_static_coastal_scene",
    "build_wispy_cloud_layers",
    "export_video",
    "extract_sunset_audio_data",
    "get_quality_preset",
    "main",
    "run_visualizer",
]


if __name__ == "__main__":
    sys.exit(main())
