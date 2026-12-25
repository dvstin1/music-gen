#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright 2026 Dustin Massop
"""Isometric 3D Cobalt Atrium visualizer with 4x4 Bayer dithering & breakdown cutaways."""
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

# Native render, live preview, and MP4 export resolutions
NATIVE_W: int = 640
NATIVE_H: int = 480
PREVIEW_W: int = 960
PREVIEW_H: int = 720
EXPORT_W: int = 1280
EXPORT_H: int = 960
FPS: int = 30

# Canonical 4x4 ordered Bayer dithering threshold matrix normalized to [-0.5, +0.5]
BAYER_4X4: np.ndarray = (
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
)

# Default breakdown / guitar cutaway windows (1-based inclusive bars)
DEFAULT_BASS_DROPOUTS: tuple[tuple[int, int], ...] = ((45, 60), (97, 116), (149, 155))
DEFAULT_GUITAR_WINDOWS: tuple[tuple[int, int], ...] = ((53, 60), (105, 112), (145, 147))
DEFAULT_REED_WINDOWS: tuple[tuple[int, int], ...] = ((45, 52), (97, 104), (149, 153))

# Isometric architectural cobalt palettes: (bg_top, bg_bot, stone, cobalt_lit, accent_mote)
ATRIUM_PALETTES: dict[str, tuple[tuple[float, float, float], ...]] = {
    "drive": (
        (8.0, 16.0, 34.0),
        (14.0, 28.0, 56.0),
        (42.0, 56.0, 82.0),
        (46.0, 128.0, 236.0),
        (132.0, 224.0, 255.0),
    ),
    "surge": (
        (6.0, 14.0, 32.0),
        (16.0, 26.0, 58.0),
        (46.0, 54.0, 84.0),
        (62.0, 144.0, 252.0),
        (162.0, 232.0, 255.0),
    ),
    "reed": (
        (6.0, 14.0, 28.0),
        (12.0, 26.0, 44.0),
        (34.0, 52.0, 70.0),
        (58.0, 178.0, 198.0),
        (148.0, 238.0, 232.0),
    ),
    "string": (
        (10.0, 14.0, 26.0),
        (22.0, 24.0, 38.0),
        (52.0, 52.0, 68.0),
        (216.0, 156.0, 78.0),
        (246.0, 212.0, 138.0),
    ),
}


def build_bayer_dither_map(height: int, width: int, strength: float = 7.5) -> np.ndarray:
    """Build a zero-mean 4x4 ordered Bayer dithering offset map tiled to ``(height, width)``."""
    h = max(1, int(height))
    w = max(1, int(width))
    tiled = np.tile(BAYER_4X4, (h // 4 + 1, w // 4 + 1))[:h, :w]
    return (tiled * np.float32(strength)).astype(np.float32)


def apply_bayer_dither_rgb(
    rgb_u8: np.ndarray,
    bayer_map: np.ndarray,
    *,
    levels: int = 24,
) -> np.ndarray:
    """Apply ordered 4x4 Bayer quantization dithering to an ``(H, W, 3)`` RGB array."""
    step = 255.0 / float(max(4, int(levels) - 1))
    dithered = rgb_u8.astype(np.float32) + bayer_map[:, :, np.newaxis]
    quant = np.round(dithered / step) * step
    return np.clip(quant, 0.0, 255.0).astype(np.uint8)


# ---------------------------------------------------------------------------
# 1. Multi-Rate (1x/2x) Audio Feature Extraction & Cutaway State Mapping
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class AtriumSectionSpan:
    """Named section span parsed from arrangement_map.json."""

    index: int
    name: str
    start_bar: int
    end_bar: int
    start_sec: float
    end_sec: float
    mode: str = "dorian"


@dataclass
class CobaltAtriumAudioData:  # pylint: disable=too-many-instance-attributes
    """Precomputed 30 FPS multi-rate (1x/2x) audio & stem telemetry for Cobalt Atrium."""

    duration_sec: float
    total_frames: int
    fps: int
    bpm: float
    total_bars: int
    beat_1x: np.ndarray
    beat_2x: np.ndarray
    bar_float: np.ndarray
    bass_rms: np.ndarray          # (F,) 1x bass structural response (0.0 in breakdowns)
    drums_rms: np.ndarray         # (F,) 1x kick/industrial body drive
    drums_flux: np.ndarray        # (F,) 2x drum transient flux
    clarinet_rms: np.ndarray      # (F,) chalumeau clarinet envelope
    guitar_rms: np.ndarray        # (F,) close-miked guitar interlude envelope
    harp_rms: np.ndarray          # (F,) crystalline harp pluck envelope
    pads_rms: np.ndarray          # (F,) atrium pad swell envelope
    high_flux: np.ndarray         # (F,) 2x transient mote excitation
    sections: tuple[AtriumSectionSpan, ...] = ()
    bass_dropouts: tuple[tuple[int, int], ...] = DEFAULT_BASS_DROPOUTS
    guitar_windows: tuple[tuple[int, int], ...] = DEFAULT_GUITAR_WINDOWS
    reed_windows: tuple[tuple[int, int], ...] = DEFAULT_REED_WINDOWS
    loaded_stems: tuple[str, ...] = ()


def _smooth_ema(arr: np.ndarray, alpha: float) -> np.ndarray:
    """Exponential moving average for smooth architectural motion."""
    if arr.size == 0:
        return arr.astype(np.float32)
    out = np.empty_like(arr, dtype=np.float32)
    a = float(np.clip(alpha, 0.02, 1.0))
    cur = float(arr[0])
    out[0] = cur
    for i in range(1, arr.shape[0]):
        cur = a * float(arr[i]) + (1.0 - a) * cur
        out[i] = cur
    return out


def _stem_env(
    mono: np.ndarray | None,
    total_frames: int,
    hop: int,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Compute normalized (rms, positive_transient_flux) envelopes for an optional stem."""
    if mono is None or mono.shape[0] == 0:
        return None
    raw = np.zeros(total_frames, dtype=np.float32)
    flux = np.zeros(total_frames, dtype=np.float32)
    n_s = mono.shape[0]
    prev = 0.0
    for f_i in range(total_frames):
        s0 = f_i * hop
        s1 = min(n_s, s0 + hop)
        if s1 > s0:
            seg = mono[s0:s1]
            v = float(np.sqrt(np.mean(seg * seg)))
            raw[f_i] = v
            flux[f_i] = max(0.0, v - prev * 0.70)
            prev = v
    p_rms = float(np.percentile(raw, 97.0)) if raw.size else 1.0
    p_flux = float(np.percentile(flux, 98.0)) if flux.size else 1.0
    if p_rms < 1e-6:
        return np.zeros(total_frames, dtype=np.float32), np.zeros(total_frames, dtype=np.float32)
    return (
        np.clip(raw / p_rms, 0.0, 1.0).astype(np.float32),
        np.clip(flux / max(1e-6, p_flux), 0.0, 1.0).astype(np.float32),
    )


def _parse_sections(amap: dict, duration_sec: float) -> tuple[AtriumSectionSpan, ...]:
    raw_secs = amap.get("sections", [])
    if not raw_secs:
        return (
            AtriumSectionSpan(0, "Cobalt Atrium", 1, 155, 0.0, duration_sec, "dorian"),
        )
    spans: list[AtriumSectionSpan] = []
    for idx, sec in enumerate(raw_secs):
        spans.append(
            AtriumSectionSpan(
                index=idx,
                name=str(sec.get("name", f"Section {idx + 1}")),
                start_bar=int(sec.get("start_bar", 1)),
                end_bar=int(sec.get("end_bar", 155)),
                start_sec=float(sec.get("start_sec", 0.0)),
                end_sec=float(sec.get("end_sec", duration_sec)),
                mode=str(sec.get("mode", "dorian")),
            )
        )
    return tuple(spans)


def extract_cobalt_audio_data(  # pylint: disable=too-many-arguments,too-many-locals,too-many-statements,too-many-branches
    master_mono: np.ndarray,
    sr: int,
    amap: dict,
    *,
    fps: int = FPS,
    bass_mono: np.ndarray | None = None,
    drums_mono: np.ndarray | None = None,
    clarinet_mono: np.ndarray | None = None,
    guitar_mono: np.ndarray | None = None,
    harp_mono: np.ndarray | None = None,
    pads_mono: np.ndarray | None = None,
) -> CobaltAtriumAudioData:
    """Compute deterministic 1x/2x envelopes and breakdown cutaway schedules."""
    v_fps = max(1, int(fps))
    duration_sec = master_mono.shape[0] / float(max(1, sr))
    total_frames = max(1, int(round(duration_sec * float(v_fps))))
    hop = max(1, int(round(sr / float(v_fps))))
    bpm = float(amap.get("bpm", 124.0))
    total_bars = int(amap.get("total_bars", 155))

    t_arr = np.arange(total_frames, dtype=np.float32) / float(v_fps)
    beat_1x = (t_arr * (bpm / 60.0)).astype(np.float32)
    beat_2x = (beat_1x * 2.0).astype(np.float32)
    bar_float = (1.0 + beat_1x * 0.25).astype(np.float32)

    # Parse breakdown bass-dropout and guitar-interlude windows from arrangement map
    raw_bd = amap.get("bass_dropouts")
    bass_dropouts = (
        tuple((int(d["start_bar"]), int(d["end_bar"])) for d in raw_bd)
        if raw_bd
        else DEFAULT_BASS_DROPOUTS
    )
    raw_gi = amap.get("guitar_interludes")
    guitar_windows = (
        tuple((int(g["start_bar"]), int(g["end_bar"])) for g in raw_gi)
        if raw_gi
        else DEFAULT_GUITAR_WINDOWS
    )

    # Master spectral fallback bands (<140 Hz low, 140-2200 Hz mid, >2200 Hz high)
    win_n = 1024
    hann = np.hanning(win_n).astype(np.float32)
    freqs = np.fft.rfftfreq(win_n, d=1.0 / float(max(1, sr)))
    m_lo = freqs <= 140.0
    m_mid = (freqs > 140.0) & (freqs <= 2200.0)
    m_hi = freqs > 2200.0

    raw_lo = np.zeros(total_frames, dtype=np.float32)
    raw_mid = np.zeros(total_frames, dtype=np.float32)
    raw_hi = np.zeros(total_frames, dtype=np.float32)
    raw_hi_flux = np.zeros(total_frames, dtype=np.float32)
    prev_hi = 0.0
    n_samples = master_mono.shape[0]
    for f_i in range(total_frames):
        s0 = f_i * hop
        s1 = min(n_samples, s0 + win_n)
        seg = master_mono[s0:s1]
        if seg.shape[0] < win_n:
            seg = np.pad(seg, (0, win_n - seg.shape[0]))
        mag = np.abs(np.fft.rfft(seg * hann))
        raw_lo[f_i] = float(np.sqrt(np.mean(mag[m_lo] ** 2))) if np.any(m_lo) else 0.0
        raw_mid[f_i] = float(np.sqrt(np.mean(mag[m_mid] ** 2))) if np.any(m_mid) else 0.0
        hi_v = float(np.sqrt(np.mean(mag[m_hi] ** 2))) if np.any(m_hi) else 0.0
        raw_hi[f_i] = hi_v
        raw_hi_flux[f_i] = max(0.0, hi_v - prev_hi * 0.72)
        prev_hi = hi_v

    def _norm(arr: np.ndarray, pct: float = 97.0) -> np.ndarray:
        ref = float(np.percentile(arr, pct)) if arr.size else 1.0
        return np.clip(arr / max(1e-6, ref), 0.0, 1.0).astype(np.float32)

    loaded: list[str] = []
    e_bass = _stem_env(bass_mono, total_frames, hop)
    e_drums = _stem_env(drums_mono, total_frames, hop)
    e_clar = _stem_env(clarinet_mono, total_frames, hop)
    e_guit = _stem_env(guitar_mono, total_frames, hop)
    e_harp = _stem_env(harp_mono, total_frames, hop)
    e_pads = _stem_env(pads_mono, total_frames, hop)

    if e_bass is not None:
        loaded.append("bass")
        bass_rms = _smooth_ema(e_bass[0], alpha=0.20)
    else:
        bass_rms = _smooth_ema(_norm(raw_lo), alpha=0.20)

    # Quiet structural bass response cleanly during declared zero-bass breakdown windows
    for f_i in range(total_frames):
        b_cur = float(bar_float[f_i])
        if any(b0 <= b_cur < (b1 + 1.0) for b0, b1 in bass_dropouts):
            bass_rms[f_i] *= np.float32(0.08)

    if e_drums is not None:
        loaded.append("drums_ind")
        drums_rms = _smooth_ema(e_drums[0], alpha=0.24)
        drums_flux = _smooth_ema(e_drums[1], alpha=0.38)
    else:
        drums_rms = _smooth_ema(_norm(raw_lo) * 0.6 + _norm(raw_hi) * 0.4, alpha=0.24)
        drums_flux = _smooth_ema(_norm(raw_hi_flux, 98.0), alpha=0.38)

    if e_clar is not None:
        loaded.append("clarinet_lead")
        clarinet_rms = _smooth_ema(e_clar[0], alpha=0.20)
    else:
        clarinet_rms = _smooth_ema(_norm(raw_mid), alpha=0.20)

    if e_guit is not None:
        loaded.append("guitar_interlude")
        guitar_rms = _smooth_ema(e_guit[0], alpha=0.26)
    else:
        guitar_rms = np.zeros(total_frames, dtype=np.float32)
        mid_ref = max(1e-6, float(np.percentile(raw_mid, 95.0)))
        for f_i in range(total_frames):
            b_cur = float(bar_float[f_i])
            if any(b0 <= b_cur < (b1 + 1.0) for b0, b1 in guitar_windows):
                guitar_rms[f_i] = float(np.clip(raw_mid[f_i] / mid_ref, 0.0, 1.0))
        guitar_rms = _smooth_ema(guitar_rms, alpha=0.24)

    if e_harp is not None:
        loaded.append("harp_plucks")
        harp_rms = _smooth_ema(e_harp[0], alpha=0.22)
    else:
        harp_rms = _smooth_ema(_norm(raw_hi), alpha=0.22)

    if e_pads is not None:
        loaded.append("atrium_pads")
        pads_rms = _smooth_ema(e_pads[0], alpha=0.14)
    else:
        pads_rms = _smooth_ema(_norm(raw_mid), alpha=0.14)

    high_flux = _smooth_ema(
        np.maximum(drums_flux * 0.72, _norm(raw_hi_flux, 98.0) * 0.88), alpha=0.36
    )

    return CobaltAtriumAudioData(
        duration_sec=duration_sec,
        total_frames=total_frames,
        fps=v_fps,
        bpm=bpm,
        total_bars=total_bars,
        beat_1x=beat_1x,
        beat_2x=beat_2x,
        bar_float=bar_float,
        bass_rms=bass_rms,
        drums_rms=drums_rms,
        drums_flux=drums_flux,
        clarinet_rms=clarinet_rms,
        guitar_rms=guitar_rms,
        harp_rms=harp_rms,
        pads_rms=pads_rms,
        high_flux=high_flux,
        sections=_parse_sections(amap, duration_sec),
        bass_dropouts=bass_dropouts,
        guitar_windows=guitar_windows,
        reed_windows=DEFAULT_REED_WINDOWS,
        loaded_stems=tuple(loaded),
    )


# ---------------------------------------------------------------------------
# 2. Isometric 3D Cobalt Atrium Geometry Builder (Welded & Seated Meshes)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class MeshData:
    """Contiguous triangle mesh for fast vectorized isometric 3D rendering."""

    verts: np.ndarray     # (V, 3) float32
    faces: np.ndarray     # (F, 3) int32
    normals: np.ndarray   # (F, 3) float32
    rgb: np.ndarray       # (F, 3) float32 (0..255)
    emissive: np.ndarray  # (F,) bool


class _MeshBuilder:
    """Helper to accumulate welded 3D prisms, octagonal pillars & sloped ribs."""

    def __init__(self) -> None:
        self._verts: list[tuple[float, float, float]] = []
        self._faces: list[tuple[int, int, int]] = []
        self._rgb: list[tuple[float, float, float]] = []
        self._emissive: list[bool] = []

    def add_box(  # pylint: disable=too-many-arguments,too-many-positional-arguments,too-many-locals
        self,
        cx: float,
        cy: float,
        cz: float,
        sx: float,
        sy: float,
        sz: float,
        rgb: tuple[float, float, float],
        *,
        emissive: bool = False,
    ) -> None:
        """Add an axis-aligned 3D box centered at (cx, cy, cz) with full spans (sx, sy, sz)."""
        hx, hy, hz = sx * 0.5, sy * 0.5, sz * 0.5
        base = len(self._verts)
        corners = (
            (cx - hx, cy - hy, cz - hz),
            (cx + hx, cy - hy, cz - hz),
            (cx + hx, cy + hy, cz - hz),
            (cx - hx, cy + hy, cz - hz),
            (cx - hx, cy - hy, cz + hz),
            (cx + hx, cy - hy, cz + hz),
            (cx + hx, cy + hy, cz + hz),
            (cx - hx, cy + hy, cz + hz),
        )
        self._verts.extend(corners)
        quads = (
            (4, 5, 6, 7),  # +Z
            (1, 0, 3, 2),  # -Z
            (5, 1, 2, 6),  # +X
            (0, 4, 7, 3),  # -X
            (3, 7, 6, 2),  # +Y (top)
            (0, 1, 5, 4),  # -Y (bottom)
        )
        for a, b, c, d in quads:
            self._faces.append((base + a, base + b, base + c))
            self._faces.append((base + a, base + c, base + d))
            self._rgb.append(rgb)
            self._rgb.append(rgb)
            self._emissive.append(emissive)
            self._emissive.append(emissive)

    def add_prism_column(  # pylint: disable=too-many-arguments,too-many-positional-arguments,too-many-locals
        self,
        cx: float,
        y_bot: float,
        y_top: float,
        cz: float,
        r_bot: float,
        r_top: float,
        sides: int,
        rgb: tuple[float, float, float],
        *,
        emissive: bool = False,
    ) -> None:
        """Add a welded multi-sided architectural column with shared ring vertices."""
        s_n = max(4, int(sides))
        base = len(self._verts)
        for ring_y, rad in ((y_bot, r_bot), (y_top, r_top)):
            for k in range(s_n):
                ang = (2.0 * math.pi * k) / float(s_n) + math.pi / float(s_n)
                self._verts.append((cx + math.cos(ang) * rad, ring_y, cz + math.sin(ang) * rad))
        for k in range(s_n):
            kn = (k + 1) % s_n
            b0, b1 = base + k, base + kn
            t0, t1 = base + s_n + k, base + s_n + kn
            self._faces.append((b0, b1, t1))
            self._faces.append((b0, t1, t0))
            self._rgb.append(rgb)
            self._rgb.append(rgb)
            self._emissive.append(emissive)
            self._emissive.append(emissive)
        # Top cap
        top_c = len(self._verts)
        self._verts.append((cx, y_top, cz))
        for k in range(s_n):
            kn = (k + 1) % s_n
            self._faces.append((top_c, base + s_n + kn, base + s_n + k))
            self._rgb.append(rgb)
            self._emissive.append(emissive)

    def build(self) -> MeshData:
        """Compile accumulated geometry into contiguous float32/int32 arrays with face normals."""
        verts = np.asarray(self._verts, dtype=np.float32)
        faces = np.asarray(self._faces, dtype=np.int32)
        v0 = verts[faces[:, 0]]
        v1 = verts[faces[:, 1]]
        v2 = verts[faces[:, 2]]
        cross = np.cross(v1 - v0, v2 - v0)
        norms = np.linalg.norm(cross, axis=1, keepdims=True)
        normals = cross / np.maximum(1e-6, norms)
        return MeshData(
            verts=verts,
            faces=faces,
            normals=normals.astype(np.float32),
            rgb=np.asarray(self._rgb, dtype=np.float32),
            emissive=np.asarray(self._emissive, dtype=bool),
        )


def build_static_atrium_mesh() -> MeshData:
    """Construct the static isometric Cobalt Atrium architecture (seated below ground plane)."""
    mb = _MeshBuilder()
    eps = 0.05  # Seat columns/curbs below terrace plane to avoid light leaks

    # Outer industrial slate atrium deck & stepped sunken cobalt reflecting basin
    # Offset vertical planes cleanly (-0.28 base, -0.16 basin, 0.00 rim, 0.24 walk)
    mb.add_box(0.0, -0.34, 0.0, 9.6, 0.14, 9.6, (26.0, 36.0, 58.0))
    # Sunken luminous cobalt basin floor
    mb.add_box(0.0, -0.18, 0.0, 4.4, 0.06, 4.4, (24.0, 66.0, 134.0), emissive=True)

    # 4 stepped terrace curbs framing the sunken reflecting pool
    curb_col = (44.0, 58.0, 84.0)
    mb.add_box(0.0, -0.02, -3.2, 8.8, 0.36 + eps, 2.0, curb_col)
    mb.add_box(0.0, -0.02, 3.2, 8.8, 0.36 + eps, 2.0, curb_col)
    mb.add_box(-3.2, -0.02, 0.0, 2.0, 0.36 + eps, 4.4, curb_col)
    mb.add_box(3.2, -0.02, 0.0, 2.0, 0.36 + eps, 4.4, curb_col)

    # Recessed cobalt conduit light strips inlaid along the 4 terrace rims (offset +0.02 above curb)
    strip_col = (56.0, 148.0, 246.0)
    mb.add_box(0.0, 0.17, -2.26, 4.5, 0.03, 0.10, strip_col, emissive=True)
    mb.add_box(0.0, 0.17, 2.26, 4.5, 0.03, 0.10, strip_col, emissive=True)
    mb.add_box(-2.26, 0.17, 0.0, 0.10, 0.03, 4.5, strip_col, emissive=True)
    mb.add_box(2.26, 0.17, 0.0, 0.10, 0.03, 4.5, strip_col, emissive=True)

    # 8 tall octagonal cobalt atrium pillars seated cleanly below terrace floor (y = -0.10 .. 4.4)
    pillar_coords = (
        (-3.4, -3.4),
        (0.0, -3.6),
        (3.4, -3.4),
        (-3.6, 0.0),
        (3.6, 0.0),
        (-3.4, 3.4),
        (0.0, 3.6),
        (3.4, 3.4),
    )
    for px, pz in pillar_coords:
        # Ground-anchored plinth
        mb.add_box(px, 0.28, pz, 0.86, 0.62 + eps, 0.86, (36.0, 48.0, 72.0))
        # Main octagonal shaft
        mb.add_prism_column(px, 0.54, 4.35, pz, 0.34, 0.28, 8, (50.0, 66.0, 96.0))
        # Emissive vertical cobalt slit facing inward toward atrium center
        ix = -0.26 if px > 0.2 else (0.26 if px < -0.2 else 0.0)
        iz = -0.26 if pz > 0.2 else (0.26 if pz < -0.2 else 0.0)
        mb.add_box(px + ix, 2.35, pz + iz, 0.09, 2.95, 0.09, (74.0, 174.0, 255.0), emissive=True)

    # Overhead vaulted skylight truss girders connecting the outer columns
    beam_col = (38.0, 52.0, 78.0)
    mb.add_box(0.0, 4.42, -3.4, 7.6, 0.26, 0.34, beam_col)
    mb.add_box(0.0, 4.42, 3.4, 7.6, 0.26, 0.34, beam_col)
    mb.add_box(-3.4, 4.42, 0.0, 0.34, 0.26, 7.6, beam_col)
    mb.add_box(3.4, 4.42, 0.0, 0.34, 0.26, 7.6, beam_col)
    # Cross-atrium skylight louvre ribs
    for rz in (-1.7, 0.0, 1.7):
        mb.add_box(0.0, 4.52, rz, 6.8, 0.14, 0.18, (46.0, 64.0, 94.0))

    # Central sunken stone pedestal anchoring the kinetic resonator
    mb.add_prism_column(0.0, -0.22, 0.42, 0.0, 1.18, 0.96, 8, (42.0, 56.0, 82.0))
    return mb.build()


def build_kinetic_piston_mesh(piston_lift: float, ring_expand: float) -> MeshData:
    """Build the dynamic 1x bass/kick-reactive central cobalt monolith & floating girder ring."""
    mb = _MeshBuilder()
    lift = float(np.clip(piston_lift, 0.0, 1.4))
    rad_scale = 1.0 + 0.24 * float(np.clip(ring_expand, 0.0, 1.0))

    # Central octagonal cobalt resonator core rising out of the pedestal on 1x bass/kick hits
    y0 = 0.38
    y_top = 1.65 + lift * 0.85
    mb.add_prism_column(0.0, y0, y_top, 0.0, 0.62, 0.46, 8, (54.0, 98.0, 178.0))
    # Glowing cobalt crown cap
    mb.add_prism_column(
        0.0, y_top - 0.04, y_top + 0.18, 0.0, 0.50, 0.22, 8, (92.0, 206.0, 255.0), emissive=True
    )

    # 4 floating isometric kinetic piston brackets orbiting the central core
    ring_y = 1.18 + lift * 0.42
    r_off = 1.28 * rad_scale
    for bx, bz, sx, sz in (
        (0.0, -r_off, 1.05, 0.22),
        (0.0, r_off, 1.05, 0.22),
        (-r_off, 0.0, 0.22, 1.05),
        (r_off, 0.0, 0.22, 1.05),
    ):
        mb.add_box(bx, ring_y, bz, sx, 0.22, sz, (62.0, 118.0, 212.0))
        mb.add_box(
            bx, ring_y + 0.12, bz, sx * 0.82, 0.05, sz * 0.82, (118.0, 224.0, 255.0), emissive=True
        )

    return mb.build()


# ---------------------------------------------------------------------------
# 3. Isometric Cobalt Atrium Renderer (Bayer Dither, 1x/2x Motion & Cutaways)
# ---------------------------------------------------------------------------


class CobaltAtriumRenderer:  # pylint: disable=too-many-instance-attributes,too-few-public-methods
    """Isometric 3D Cobalt Atrium software renderer with Bayer dithering & silhouette cutaways."""

    def __init__(  # pylint: disable=too-many-arguments,too-many-locals
        self,
        pygame_mod,
        audio_data: CobaltAtriumAudioData,
        *,
        width: int = NATIVE_W,
        height: int = NATIVE_H,
        seed: int = 6401,
    ) -> None:
        self.pg = pygame_mod
        self.audio = audio_data
        self.width = int(width)
        self.height = int(height)
        self.canvas = self.pg.Surface((self.width, self.height))
        self.overlay_surf = self.pg.Surface((self.width, self.height), self.pg.SRCALPHA)

        self.pg.font.init()
        self.font_hud = self.pg.font.SysFont("dejavusansmono,monospace", 12)
        self.font_title = self.pg.font.SysFont("dejavusansmono,monospace", 14, bold=True)

        # Static welded architectural mesh & 4x4 Bayer dither map
        self.static_mesh = build_static_atrium_mesh()
        self.bayer_map = build_bayer_dither_map(self.height, self.width, strength=7.2)

        # Precompute normalized vertical gradient & diagonal skylight shaft mask for fast bg
        yy, xx = np.mgrid[0 : self.height, 0 : self.width].astype(np.float32)
        self._bg_grad_y = yy / float(max(1, self.height - 1))
        nx = xx / float(max(1, self.width - 1))
        ny = self._bg_grad_y
        # 3 angled vaulted skylight god-ray beams descending diagonally into the atrium
        beam1 = np.exp(-(((nx - 0.28 + ny * 0.16) * 8.5) ** 2))
        beam2 = np.exp(-(((nx - 0.52 + ny * 0.16) * 7.2) ** 2))
        beam3 = np.exp(-(((nx - 0.76 + ny * 0.16) * 8.5) ** 2))
        self._shaft_mask = np.clip((beam1 + beam2 * 1.15 + beam3) * (1.0 - ny * 0.45), 0.0, 1.0)

        # Deterministic 2x transient mote particle pool (64 floating cobalt motes)
        rng = np.random.default_rng(int(seed))
        self._num_motes = 64
        self._mote_x = rng.uniform(-3.6, 3.6, size=self._num_motes).astype(np.float32)
        self._mote_y = rng.uniform(0.1, 4.2, size=self._num_motes).astype(np.float32)
        self._mote_z = rng.uniform(-3.6, 3.6, size=self._num_motes).astype(np.float32)
        self._mote_speed = rng.uniform(0.18, 0.55, size=self._num_motes).astype(np.float32)
        self._mote_phase = rng.uniform(0.0, 2.0 * math.pi, size=self._num_motes).astype(np.float32)

        # Public telemetry for unit tests & diagnostics
        self.last_cutaway_mode: str = "none"
        self.last_cutaway_alpha: float = 0.0
        self.last_piston_lift: float = 0.0
        self.last_triangle_count: int = 0

    def cutaway_state_for_bar(self, bar_float: float) -> tuple[str, float]:
        """Return ``(mode, alpha)`` where mode is ``'reed'``, ``'string'``, or ``'none'``."""
        def _window_alpha(windows: tuple[tuple[int, int], ...]) -> float:
            best = 0.0
            for b0, b1 in windows:
                start_f = float(b0)
                end_f = float(b1) + 1.0
                if start_f <= bar_float <= end_f:
                    fade_in = min(1.0, (bar_float - start_f) / 0.65)
                    fade_out = min(1.0, (end_f - bar_float) / 0.65)
                    a = 0.5 * (1.0 - math.cos(math.pi * min(fade_in, fade_out)))
                    best = max(best, float(np.clip(a, 0.0, 1.0)))
            return best

        str_a = _window_alpha(self.audio.guitar_windows)
        if str_a > 0.02:
            return "string", str_a
        reed_a = _window_alpha(self.audio.reed_windows)
        if reed_a > 0.02:
            return "reed", reed_a
        return "none", 0.0

    def _section_at(self, t_sec: float) -> AtriumSectionSpan:
        for sec in self.audio.sections:
            if sec.start_sec <= t_sec <= sec.end_sec:
                return sec
        return self.audio.sections[-1]

    def _palette_for_state(
        self, sec: AtriumSectionSpan, cutaway_mode: str
    ) -> tuple[np.ndarray, ...]:
        if cutaway_mode == "string":
            key = "string"
        elif cutaway_mode == "reed":
            key = "reed"
        elif sec.mode == "phrygian":
            key = "surge"
        else:
            key = "drive"
        return tuple(np.array(c, dtype=np.float32) for c in ATRIUM_PALETTES[key])

    def _project_isometric(  # pylint: disable=too-many-locals
        self,
        verts: np.ndarray,
        yaw: float,
        pitch: float,
        zoom: float,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Project 3D atrium vertices (V, 3) through an isometric camera into screen coords."""
        cy, sy = math.cos(yaw), math.sin(yaw)
        cp, sp = math.cos(pitch), math.sin(pitch)

        x0 = verts[:, 0]
        y0 = verts[:, 1] - 1.55  # Center atrium mid-height in frame
        z0 = verts[:, 2]

        # Rotate around vertical Y axis (classic 45 deg isometric yaw + subtle slow orbit)
        xr = x0 * cy - z0 * sy
        zr = x0 * sy + z0 * cy
        # Tilt down by isometric elevation pitch around X axis
        yr = y0 * cp - zr * sp
        zd = y0 * sp + zr * cp

        # Weak perspective preserves true isometric architectural lines with gentle depth
        persp = 1.0 / np.clip(11.5 - zd * 0.24, 6.5, 16.0)
        scale = zoom * float(self.height) * 1.18
        sx = self.width * 0.5 + xr * persp * scale
        sy_scr = self.height * 0.56 - yr * persp * scale
        return sx, sy_scr, zd

    def _draw_mesh_isometric(  # pylint: disable=too-many-arguments,too-many-positional-arguments,too-many-locals
        self,
        surf,
        mesh: MeshData,
        yaw: float,
        pitch: float,
        zoom: float,
        light_dir: np.ndarray,
        emissive_boost: float,
        tint_col: np.ndarray,
    ) -> int:
        """Render lit, painter's-sorted 3D triangles onto ``surf``."""
        sx, sy, zd = self._project_isometric(mesh.verts, yaw, pitch, zoom)
        faces = mesh.faces
        z_mean = (zd[faces[:, 0]] + zd[faces[:, 1]] + zd[faces[:, 2]]) / 3.0

        # Screen-space signed area backface culling
        x0, y0 = sx[faces[:, 0]], sy[faces[:, 0]]
        x1, y1 = sx[faces[:, 1]], sy[faces[:, 1]]
        x2, y2 = sx[faces[:, 2]], sy[faces[:, 2]]
        area = (x1 - x0) * (y2 - y0) - (y1 - y0) * (x2 - x0)
        visible = area < 0.0

        # Rotate face normals by yaw to align with world directional light
        cy, sy_r = math.cos(yaw), math.sin(yaw)
        nx = mesh.normals[:, 0] * cy - mesh.normals[:, 2] * sy_r
        ny = mesh.normals[:, 1]
        nz = mesh.normals[:, 0] * sy_r + mesh.normals[:, 2] * cy
        ndotl = np.clip(nx * light_dir[0] + ny * light_dir[1] + nz * light_dir[2], 0.0, 1.0)
        shade = 0.34 + 0.66 * ndotl

        # Depth fog smoothly blends distant edges into cobalt atrium haze
        fog = np.clip((z_mean + 4.5) / 14.0, 0.0, 0.32)

        order = np.argsort(z_mean)  # Back-to-front painter's sort
        draw_poly = self.pg.draw.polygon
        drawn = 0
        for f_idx in order:
            if not visible[f_idx]:
                continue
            pts = (
                (int(x0[f_idx]), int(y0[f_idx])),
                (int(x1[f_idx]), int(y1[f_idx])),
                (int(x2[f_idx]), int(y2[f_idx])),
            )
            base_c = mesh.rgb[f_idx]
            if mesh.emissive[f_idx]:
                col = base_c * (0.72 + 0.45 * emissive_boost)
            else:
                col = base_c * shade[f_idx] * (1.0 - fog[f_idx]) + tint_col * (fog[f_idx] * 0.45)
            c_t = (
                int(np.clip(col[0], 0.0, 255.0)),
                int(np.clip(col[1], 0.0, 255.0)),
                int(np.clip(col[2], 0.0, 255.0)),
            )
            draw_poly(surf, c_t, pts)
            drawn += 1
        return drawn

    def _draw_2x_transient_motes(  # pylint: disable=too-many-arguments,too-many-positional-arguments,too-many-locals
        self,
        surf,
        t_sec: float,
        beat_2x: float,
        high_flux: float,
        harp_rms: float,
        yaw: float,
        pitch: float,
        zoom: float,
        mote_col: np.ndarray,
    ) -> None:
        """Draw floating 2x-reactive transient motes ascending through atrium skylight beams."""
        pulse_2x = 0.5 + 0.5 * math.sin(beat_2x * math.pi)
        my = np.mod(self._mote_y + t_sec * self._mote_speed + 0.12 * high_flux, 4.4)
        mx = self._mote_x + 0.14 * np.sin(t_sec * 0.75 + self._mote_phase)
        mz = self._mote_z + 0.14 * np.cos(t_sec * 0.68 + self._mote_phase)
        pts = np.column_stack((mx, my, mz)).astype(np.float32)
        sx, sy, _ = self._project_isometric(pts, yaw, pitch, zoom)

        bright = 0.45 + 0.35 * high_flux + 0.20 * harp_rms * pulse_2x
        col = tuple(int(np.clip(c * bright, 24, 255)) for c in mote_col)
        spark_col = tuple(int(np.clip(c * 1.15, 60, 255)) for c in mote_col)
        tick_idx = int(math.floor(beat_2x))

        for i in range(self._num_motes):
            px, py = int(sx[i]), int(sy[i])
            if not (6 <= px < self.width - 6 and 6 <= py < self.height - 6):
                continue
            is_accent = ((i + tick_idx) % 5 == 0) and (high_flux > 0.22 or harp_rms > 0.28)
            rad = 2 if is_accent else 1
            self.pg.draw.circle(surf, spark_col if is_accent else col, (px, py), rad)
            if is_accent:
                arm = int(round(3.0 + 4.0 * high_flux))
                self.pg.draw.line(surf, col, (px - arm, py), (px + arm, py), 1)
                self.pg.draw.line(surf, col, (px, py - arm), (px, py + arm), 1)

    def _draw_breakdown_cutaway(  # pylint: disable=too-many-arguments,too-many-positional-arguments,too-many-locals,too-many-statements
        self,
        surf,
        mode: str,
        alpha: float,
        t_sec: float,
        beat_2x: float,
        clarinet_rms: float,
        guitar_rms: float,
        high_flux: float,
    ) -> None:
        """Render backlit reed or string silhouette cutaway during breakdowns."""
        if mode == "none" or alpha <= 0.02:
            return

        ov = self.overlay_surf
        ov.fill((0, 0, 0, 0))
        a_u8 = int(np.clip(alpha * 228.0, 0.0, 232.0))
        cx = int(self.width * 0.77)
        cy = int(self.height * 0.48)
        pw, ph = int(self.width * 0.34), int(self.height * 0.62)
        panel = self.pg.Rect(cx - pw // 2, cy - ph // 2, pw, ph)

        if mode == "reed":
            # Backlit deep teal-cobalt silhouette chamber for chalumeau clarinet
            self.pg.draw.rect(ov, (8, 22, 38, int(a_u8 * 0.88)), panel, border_radius=8)
            self.pg.draw.rect(ov, (86, 224, 214, a_u8), panel, width=2, border_radius=8)

            # Concentric breath/reed standing-wave halos behind the clarinet silhouette
            for r_i in range(4):
                rad = int(26 + r_i * 22 + 12 * clarinet_rms * math.sin(t_sec * 4.5 + r_i))
                halo_val = (0.42 - r_i * 0.08) * a_u8 * (0.45 + 0.75 * clarinet_rms)
                halo_a = int(np.clip(halo_val, 0, 220))
                self.pg.draw.circle(ov, (76, 218, 212, halo_a), (cx, cy), max(8, rad), 2)

            # Sculpted chalumeau clarinet silhouette (mouthpiece, bore, tone rings, bell)
            sil_col = (10, 14, 24, a_u8)
            rim_col = (128, 242, 234, a_u8)
            top_y = panel.top + 28
            bot_y = panel.bottom - 34
            # Tapered mouthpiece + reed tip
            mp_pts = [
                (cx - 5, top_y),
                (cx + 4, top_y + 10),
                (cx + 7, top_y + 30),
                (cx - 7, top_y + 30),
            ]
            self.pg.draw.polygon(ov, sil_col, mp_pts)
            self.pg.draw.polygon(ov, rim_col, mp_pts, 1)
            # Cylindrical bore shaft
            bore = self.pg.Rect(cx - 8, top_y + 30, 16, (bot_y - top_y) - 64)
            self.pg.draw.rect(ov, sil_col, bore)
            self.pg.draw.rect(ov, rim_col, bore, 1)
            # Flared chalumeau bell
            bell_y0 = bot_y - 34
            bell_pts = [
                (cx - 8, bell_y0),
                (cx + 8, bell_y0),
                (cx + 22, bot_y),
                (cx - 22, bot_y),
            ]
            self.pg.draw.polygon(ov, sil_col, bell_pts)
            self.pg.draw.polygon(ov, rim_col, bell_pts, 1)
            # Illuminated silver keywork tone holes pulsing gently with reed energy
            for k in range(6):
                ky = top_y + 52 + k * 24
                kr = 4 if k % 2 == 0 else 3
                glow_c = (158, 250, 244, int(a_u8 * (0.55 + 0.45 * clarinet_rms)))
                self.pg.draw.circle(ov, glow_c, (cx, ky), kr, 1)
                self.pg.draw.line(ov, rim_col, (cx - 11, ky), (cx + 11, ky), 1)

            lbl = self.font_hud.render("CUTAWAY // CHALUMEAU REED", True, (152, 242, 236))
            ov.blit(lbl, (panel.left + 12, panel.bottom - 22))
        else:
            # Warm backlit close-miked acoustic guitar silhouette cutaway
            self.pg.draw.rect(ov, (24, 18, 16, int(a_u8 * 0.90)), panel, border_radius=8)
            self.pg.draw.rect(ov, (238, 178, 92, a_u8), panel, width=2, border_radius=8)

            # Warm backlit glow behind soundhole
            for r_i in range(3):
                rad = int(32 + r_i * 22 + 8 * guitar_rms)
                halo_val = (0.38 - r_i * 0.09) * a_u8 * (0.50 + 0.65 * guitar_rms)
                halo_a = int(np.clip(halo_val, 0, 210))
                self.pg.draw.circle(ov, (242, 182, 96, halo_a), (cx, cy + 28), max(8, rad))

            sil_col = (14, 12, 16, a_u8)
            rim_col = (246, 206, 134, a_u8)
            # Guitar neck & headstock extending to top of cutaway
            neck = self.pg.Rect(cx - 12, panel.top + 22, 24, 108)
            self.pg.draw.rect(ov, sil_col, neck)
            self.pg.draw.rect(ov, rim_col, neck, 1)
            # Upper & lower acoustic guitar body bouts
            self.pg.draw.ellipse(ov, sil_col, self.pg.Rect(cx - 46, cy - 28, 92, 74))
            self.pg.draw.ellipse(ov, sil_col, self.pg.Rect(cx - 60, cy + 16, 120, 96))
            self.pg.draw.ellipse(ov, rim_col, self.pg.Rect(cx - 46, cy - 28, 92, 74), 1)
            self.pg.draw.ellipse(ov, rim_col, self.pg.Rect(cx - 60, cy + 16, 120, 96), 1)
            # Soundhole ring
            self.pg.draw.circle(ov, (244, 196, 114, a_u8), (cx, cy + 26), 21, 2)
            # Fret wires along neck
            for f_k in range(6):
                fy = panel.top + 34 + f_k * 16
                self.pg.draw.line(ov, (198, 152, 92, a_u8), (cx - 11, fy), (cx + 11, fy), 1)

            # 6 wound guitar strings vibrating transversely with guitar_rms + finger-slide glint
            s_top = panel.top + 24
            s_bot = cy + 84
            slide_y = int(panel.top + 40 + 68 * (0.5 + 0.5 * math.sin(beat_2x * 0.75)))
            for s_i in range(6):
                sx_base = cx - 9 + int(round(s_i * 3.6))
                vib_amp = (1.2 + 5.2 * guitar_rms) * math.sin(t_sec * (24.0 + s_i * 5.0) + s_i)
                mid_x = sx_base + int(round(vib_amp))
                s_col = (252, 224, 162, a_u8) if s_i < 3 else (228, 186, 124, a_u8)
                self.pg.draw.lines(
                    ov,
                    s_col,
                    False,
                    [(sx_base, s_top), (mid_x, cy + 26), (sx_base, s_bot)],
                    1,
                )
            # Tactile wound-string finger-slide glint dot on fretboard
            if high_flux > 0.14 or guitar_rms > 0.16:
                glint_a = int(np.clip(a_u8 * (0.55 + 0.45 * high_flux), 0, 255))
                self.pg.draw.circle(ov, (255, 240, 196, glint_a), (cx - 2, slide_y), 4)

            lbl = self.font_hud.render("CUTAWAY // WOUND STRINGS", True, (248, 212, 138))
            ov.blit(lbl, (panel.left + 12, panel.bottom - 22))

        surf.blit(ov, (0, 0))

    def render_frame(self, frame_idx: int):  # pylint: disable=too-many-locals,too-many-statements
        """Render deterministic frame_idx onto the native 640x480 pygame Surface."""
        f_idx = int(np.clip(frame_idx, 0, max(0, self.audio.total_frames - 1)))
        t_sec = f_idx / float(max(1, self.audio.fps))

        beat_1x = float(self.audio.beat_1x[f_idx])
        beat_2x = float(self.audio.beat_2x[f_idx])
        bar_f = float(self.audio.bar_float[f_idx])
        bass_rms = float(self.audio.bass_rms[f_idx])
        drums_rms = float(self.audio.drums_rms[f_idx])
        clarinet_rms = float(self.audio.clarinet_rms[f_idx])
        guitar_rms = float(self.audio.guitar_rms[f_idx])
        harp_rms = float(self.audio.harp_rms[f_idx])
        pads_rms = float(self.audio.pads_rms[f_idx])
        high_flux = float(self.audio.high_flux[f_idx])

        sec = self._section_at(t_sec)
        cutaway_mode, cutaway_alpha = self.cutaway_state_for_bar(bar_f)
        bg_top, bg_bot, _stone, cobalt_lit, mote_col = self._palette_for_state(sec, cutaway_mode)

        # 1) Vaulted cobalt gradient + diagonal skylight shafts (with 4x4 Bayer dithering!)
        gy = self._bg_grad_y[:, :, np.newaxis]
        bg = (
            bg_top[np.newaxis, np.newaxis, :] * (1.0 - gy)
            + bg_bot[np.newaxis, np.newaxis, :] * gy
        )
        shaft_gain = 0.22 + 0.18 * pads_rms + 0.14 * bass_rms
        bg += cobalt_lit[np.newaxis, np.newaxis, :] * (
            self._shaft_mask[:, :, np.newaxis] * shaft_gain
        )
        bg_u8 = np.clip(bg, 0.0, 255.0).astype(np.uint8)
        bg_dithered = apply_bayer_dither_rgb(bg_u8, self.bayer_map, levels=24)
        self.pg.surfarray.blit_array(self.canvas, np.transpose(bg_dithered, (1, 0, 2)))

        # 2) Isometric 3D Cobalt Atrium architecture + 1x bass/kick structural piston
        # Classic ~45 deg isometric yaw with gentle architectural breathing orbit
        yaw = math.pi * 0.25 + 0.16 * math.sin(t_sec * 0.085)
        pitch = 0.56 + 0.03 * math.cos(t_sec * 0.07)
        # Quiet structural response cleanly during zero-bass breakdowns
        in_breakdown = any(b0 <= bar_f < (b1 + 1.0) for b0, b1 in self.audio.bass_dropouts)
        struct_drive = (0.06 * pads_rms) if in_breakdown else (0.68 * bass_rms + 0.32 * drums_rms)
        beat_pulse_1x = 0.5 + 0.5 * math.sin(beat_1x * math.pi)
        piston_lift = float(np.clip(struct_drive * (0.55 + 0.45 * beat_pulse_1x), 0.0, 1.15))
        zoom = 0.92 + (0.0 if in_breakdown else 0.032 * bass_rms)

        light_dir = np.array([0.42, 0.78, -0.46], dtype=np.float32)
        light_dir /= float(np.linalg.norm(light_dir))

        tri_static = self._draw_mesh_isometric(
            self.canvas,
            self.static_mesh,
            yaw,
            pitch,
            zoom,
            light_dir,
            emissive_boost=0.25 + 0.75 * struct_drive,
            tint_col=bg_bot,
        )
        kinetic_mesh = build_kinetic_piston_mesh(piston_lift=piston_lift, ring_expand=struct_drive)
        tri_dyn = self._draw_mesh_isometric(
            self.canvas,
            kinetic_mesh,
            yaw,
            pitch,
            zoom,
            light_dir,
            emissive_boost=0.35 + 0.90 * struct_drive,
            tint_col=cobalt_lit,
        )

        # 3) Floating 2x transient motes suspended in skylight shafts
        self._draw_2x_transient_motes(
            self.canvas,
            t_sec,
            beat_2x,
            high_flux,
            harp_rms,
            yaw,
            pitch,
            zoom,
            mote_col,
        )

        # 4) Apply crisp 4x4 ordered Bayer dithering pass across full 3D atrium scene
        raw_wh = self.pg.surfarray.array3d(self.canvas)  # (W, H, 3)
        dithered_hw = apply_bayer_dither_rgb(
            np.transpose(raw_wh, (1, 0, 2)), self.bayer_map * np.float32(0.55), levels=32
        )
        self.pg.surfarray.blit_array(self.canvas, np.transpose(dithered_hw, (1, 0, 2)))

        # 5) Breakdown reed / string silhouette cutaway & crisp architectural HUD
        self._draw_breakdown_cutaway(
            self.canvas,
            cutaway_mode,
            cutaway_alpha,
            t_sec,
            beat_2x,
            clarinet_rms,
            guitar_rms,
            high_flux,
        )

        bar_num = min(self.audio.total_bars, max(1, int(math.floor(bar_f))))
        title_s = self.font_title.render("COBALT ATRIUM // 124 BPM", True, (176, 224, 255))
        sec_s = self.font_hud.render(
            f"SEC {sec.index + 1}/8  {sec.name.upper()}", True, (124, 152, 188)
        )
        bass_tag = "BASS 0.0 (CHAMBER)" if in_breakdown else f"BASS {bass_rms:0.2f}"
        tele_s = self.font_hud.render(
            f"BAR {bar_num:03d}/{self.audio.total_bars:03d}  "
            f"T {format_timestamp(t_sec)}  {bass_tag}",
            True,
            (124, 152, 188),
        )
        self.canvas.blit(title_s, (16, 12))
        self.canvas.blit(sec_s, (16, 30))
        self.canvas.blit(tele_s, (16, self.height - 22))

        # Smooth intro fade-in (1.6s) and outro fade-out (3.2s)
        dur = max(1.0, self.audio.duration_sec)
        fade = 1.0
        if t_sec < 1.6:
            u = float(np.clip(t_sec / 1.6, 0.0, 1.0))
            fade *= 0.5 * (1.0 - math.cos(math.pi * u))
        if t_sec > dur - 3.2:
            u = float(np.clip((dur - t_sec) / 3.2, 0.0, 1.0))
            fade *= 0.5 * (1.0 - math.cos(math.pi * u))
        if fade < 0.999:
            arr = self.pg.surfarray.array3d(self.canvas).astype(np.float32) * np.float32(fade)
            self.pg.surfarray.blit_array(self.canvas, np.clip(arr, 0.0, 255.0).astype(np.uint8))

        self.last_cutaway_mode = cutaway_mode
        self.last_cutaway_alpha = cutaway_alpha
        self.last_piston_lift = piston_lift
        self.last_triangle_count = tri_static + tri_dyn
        return self.canvas


# ---------------------------------------------------------------------------
# 4. Audio Pipeline, Live Preview & Headless FFmpeg MP4 Exporter
# ---------------------------------------------------------------------------


class _PlaybackDeck:  # pylint: disable=too-many-instance-attributes
    """Minimal interactive audio playback wrapper for live preview mode."""

    def __init__(self, pygame_mod, stereo_int16: np.ndarray, sample_rate: int = SAMPLE_RATE):
        self.pg = pygame_mod
        self.stereo = np.ascontiguousarray(stereo_int16, dtype=np.int16)
        self.sr = int(sample_rate)
        self.total = int(self.stereo.shape[0])
        self.pos = 0
        self.playing = False
        self._start_t = 0.0
        self._sound = None
        self._channel = None

        try:
            self.pg.mixer.init(frequency=self.sr, size=-16, channels=2, buffer=1024)
            self._sound = self.pg.sndarray.make_sound(self.stereo)
        except Exception:  # pylint: disable=broad-exception-caught
            self._sound = None

    def play(self) -> None:
        """Start or resume playback."""
        if self.playing:
            return
        self.playing = True
        self._start_t = time.monotonic()
        if self._sound is not None:
            if self.pos > 0:
                sliced = np.ascontiguousarray(self.stereo[self.pos :])
                if sliced.shape[0] > 0:
                    self._channel = self.pg.sndarray.make_sound(sliced).play()
            else:
                self._channel = self._sound.play()

    def pause(self) -> None:
        """Pause playback at current sample."""
        if not self.playing:
            return
        self.pos = self.current_sample()
        self.playing = False
        if self._channel is not None:
            self._channel.stop()
            self._channel = None

    def toggle(self) -> None:
        """Toggle play/pause."""
        if self.playing:
            self.pause()
        else:
            self.play()

    def seek_seconds(self, sec: float) -> None:
        """Seek playback to timestamp in seconds."""
        was_playing = self.playing
        if was_playing:
            self.pause()
        self.pos = int(np.clip(round(sec * float(self.sr)), 0, max(0, self.total - 1)))
        if was_playing:
            self.play()

    def current_sample(self) -> int:
        """Return current playback sample index."""
        if not self.playing:
            return self.pos
        elapsed = max(0.0, time.monotonic() - self._start_t)
        return min(self.total, self.pos + int(round(elapsed * float(self.sr))))


def _load_optional_stem_mono(track_name: str, stem_name: str, sr: int) -> np.ndarray | None:
    path = track_stem_ogg(track_name, stem_name)
    if not path.exists():
        return None
    try:
        _, mono, _ = load_audio_stereo_and_mono(path, sample_rate=sr)
        return mono
    except Exception:  # pylint: disable=broad-exception-caught
        return None


def _load_atrium_pipeline(pygame_mod, track_name: str):
    """Load master.ogg, arrangement_map.json, optional stems & construct renderer."""
    audio_path = track_master_ogg(track_name)
    map_path = track_map_path(track_name)
    if not audio_path.exists():
        raise FileNotFoundError(
            f"Missing rendered audio: {audio_path}. "
            f"Run `python3 main.py --track {track_name} --render --stems` first."
        )
    amap: dict = {}
    if map_path.exists():
        with map_path.open("r", encoding="utf-8") as fh:
            amap = json.load(fh)

    stereo, mono, sr = load_audio_stereo_and_mono(audio_path, sample_rate=SAMPLE_RATE)
    bass_mono = _load_optional_stem_mono(track_name, "bass", sr)
    if bass_mono is None:
        bass_mono = _load_optional_stem_mono(track_name, "bass_synth", sr)

    audio_data = extract_cobalt_audio_data(
        mono,
        sr,
        amap,
        fps=FPS,
        bass_mono=bass_mono,
        drums_mono=_load_optional_stem_mono(track_name, "drums_ind", sr),
        clarinet_mono=_load_optional_stem_mono(track_name, "clarinet_lead", sr),
        guitar_mono=_load_optional_stem_mono(track_name, "guitar_interlude", sr),
        harp_mono=_load_optional_stem_mono(track_name, "harp_plucks", sr),
        pads_mono=_load_optional_stem_mono(track_name, "atrium_pads", sr),
    )
    renderer = CobaltAtriumRenderer(pygame_mod, audio_data, width=NATIVE_W, height=NATIVE_H)
    return renderer, stereo, sr, audio_path


def run_visualizer(track_name: str = "cobalt_atrium") -> int:
    """Launch the interactive 960x720 live Cobalt Atrium isometric 3D visualizer."""
    import pygame  # pylint: disable=import-outside-toplevel

    pygame.init()
    try:
        renderer, stereo, sr, _ = _load_atrium_pipeline(pygame, track_name)
    except FileNotFoundError as exc:
        print(exc)
        pygame.quit()
        return 1

    screen = pygame.display.set_mode((PREVIEW_W, PREVIEW_H))
    pygame.display.set_caption(
        f"Cobalt Atrium — Isometric 3D Industrial Visualizer ({PREVIEW_W}x{PREVIEW_H})"
    )
    clock = pygame.time.Clock()
    deck = _PlaybackDeck(pygame, stereo, sample_rate=sr)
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
    track_name: str = "cobalt_atrium",
    output_path: Path | None = None,
    max_duration: float | None = None,
) -> int:
    """Deterministically export 1280x960 @ 30 FPS H.264/AAC MP4 muxed with master.ogg."""
    if shutil.which("ffmpeg") is None:
        print("Error: ffmpeg is not installed or not found on PATH.")
        return 1

    if "DISPLAY" not in os.environ and "SDL_VIDEODRIVER" not in os.environ:
        os.environ["SDL_VIDEODRIVER"] = "dummy"
    os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

    import pygame  # pylint: disable=import-outside-toplevel

    pygame.init()
    try:
        renderer, _, _, audio_path = _load_atrium_pipeline(pygame, track_name)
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
        "17",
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
                # Crisp integer 2x scale preserves ordered 4x4 Bayer dithering aesthetic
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
        description="Isometric 3D Cobalt Atrium visualizer & 1280x960 MP4 exporter."
    )
    parser.add_argument(
        "--track", default="cobalt_atrium", help="Track name (default: cobalt_atrium)"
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
    """CLI entrypoint when running visualizer_cobalt_atrium.py directly."""
    args = _parse_args(argv)
    if args.export_video:
        return export_video(track_name=args.track, max_duration=args.duration)
    return run_visualizer(track_name=args.track)


if __name__ == "__main__":
    sys.exit(main())
