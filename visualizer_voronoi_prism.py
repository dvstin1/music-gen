#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright 2026 Dustin Massop
"""Low-flash 2D/3D-projected Voronoi cell-contour & glyph visualizer for Voronoi Prism."""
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
from groovebox import voronoi_time_warp

# Voronoi field lattice, software canvas, live preview, and MP4 export resolutions
LATTICE_W: int = 240
LATTICE_H: int = 180
NATIVE_W: int = 640
NATIVE_H: int = 480
PREVIEW_W: int = 960
PREVIEW_H: int = 720
EXPORT_W: int = 1280
EXPORT_H: int = 960
FPS: int = 30

# Strict low-flash luminance guardrails (out of 255)
MAX_FRAME_LUM_DELTA: float = 2.4
MAX_PIXEL_VAL: float = 224.0
NUM_VORONOI_SITES: int = 20

# Calm, low-glare architectural prism palettes per section (bg, cell_a, cell_b, ridge, accent)
SECTION_PALETTES: tuple[tuple[tuple[float, float, float], ...], ...] = (
    # 0: Intro: Cell Seed (deep slate-indigo + pale cyan)
    (
        (10.0, 14.0, 22.0),
        (18.0, 28.0, 42.0),
        (24.0, 40.0, 52.0),
        (96.0, 178.0, 196.0),
        (168.0, 206.0, 214.0),
    ),
    # 1: Dense IDM A: Tessellation (obsidian teal + warm ochre)
    (
        (10.0, 16.0, 20.0),
        (16.0, 34.0, 40.0),
        (28.0, 44.0, 48.0),
        (88.0, 184.0, 172.0),
        (204.0, 166.0, 96.0),
    ),
    # 2: Voronoi Fracture Bridge (slate aubergine + muted coral-glass)
    (
        (14.0, 12.0, 22.0),
        (28.0, 22.0, 42.0),
        (40.0, 30.0, 46.0),
        (176.0, 124.0, 152.0),
        (206.0, 148.0, 118.0),
    ),
    # 3: Peak Polyrhythm B: Prism Lattice (midnight prism-blue + jade/gold)
    (
        (10.0, 15.0, 24.0),
        (18.0, 34.0, 50.0),
        (26.0, 48.0, 56.0),
        (92.0, 196.0, 178.0),
        (212.0, 184.0, 108.0),
    ),
    # 4: Mutated Breakdown: Refracted Voices (abyssal smoke-violet + silver-mint)
    (
        (12.0, 13.0, 21.0),
        (24.0, 26.0, 42.0),
        (30.0, 38.0, 48.0),
        (132.0, 176.0, 196.0),
        (154.0, 204.0, 188.0),
    ),
    # 5: Final Prism Return & Clean Tail (deep slate-teal resolving calmly)
    (
        (9.0, 14.0, 20.0),
        (16.0, 30.0, 40.0),
        (22.0, 40.0, 48.0),
        (96.0, 180.0, 188.0),
        (184.0, 194.0, 158.0),
    ),
)


# ---------------------------------------------------------------------------
# 1. Multi-Rate (1x/2x) Audio Feature Extraction & Stem Readers
# ---------------------------------------------------------------------------


@dataclass
class VoronoiSectionSpan:
    """Named track section span for smooth palette & glyph context transitions."""

    index: int
    name: str
    start_sec: float
    end_sec: float
    knob_focus: str = ""


@dataclass
class VoronoiPrismAudioData:  # pylint: disable=too-many-instance-attributes
    """Precomputed 30 FPS 1x/2x audio envelopes and Voronoi warp phase tracks."""

    duration_sec: float
    total_frames: int
    fps: int
    bpm: float
    total_bars: int
    beat_1x: np.ndarray        # (F,) continuous 1x beat phase
    beat_2x: np.ndarray        # (F,) continuous 2x double-time phase
    bar_float: np.ndarray      # (F,) continuous 1-based bar index
    bass_rms: np.ndarray       # (F,) [0..1] smoothed 1x bass RMS
    drums_rms: np.ndarray      # (F,) [0..1] drums activity
    drums_flux: np.ndarray     # (F,) [0..1] 2x drum transient flux
    lead_rms: np.ndarray       # (F,) [0..1] lead envelope
    voices_rms: np.ndarray     # (F,) [0..1] mutated voices envelope
    fx_rms: np.ndarray         # (F,) [0..1] granular prism cloud envelope
    high_flux: np.ndarray      # (F,) [0..1] 2x high-band transient flux
    warp_phase: np.ndarray     # (F,) [0..1] deterministic Voronoi warp phase
    warp_edge: np.ndarray      # (F,) [0..1] deterministic Voronoi ridge proximity
    sections: tuple[VoronoiSectionSpan, ...] = ()
    loaded_stems: tuple[str, ...] = ()


def _smooth_ema(arr: np.ndarray, alpha: float) -> np.ndarray:
    """Forward exponential moving average for low-flash temporal stability."""
    if arr.size == 0:
        return arr.astype(np.float32)
    out = np.empty_like(arr, dtype=np.float32)
    a = float(np.clip(alpha, 0.01, 1.0))
    cur = float(arr[0])
    out[0] = cur
    for i in range(1, arr.shape[0]):
        cur = a * float(arr[i]) + (1.0 - a) * cur
        out[i] = cur
    return out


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
    for f_idx in range(total_frames):
        s0 = f_idx * hop
        s1 = min(n_samples, s0 + hop)
        if s1 > s0:
            seg = mono[s0:s1]
            val = float(np.sqrt(np.mean(seg * seg)))
            raw[f_idx] = val
            flux[f_idx] = max(0.0, val - prev * 0.74)
            prev = val
    p_rms = float(np.percentile(raw, 97.0)) if raw.size else 1.0
    p_flux = float(np.percentile(flux, 98.0)) if flux.size else 1.0
    norm_rms = np.clip(raw / max(1e-6, p_rms), 0.0, 1.0).astype(np.float32)
    norm_flux = np.clip(flux / max(1e-6, p_flux), 0.0, 1.0).astype(np.float32)
    return norm_rms, norm_flux


def _parse_sections(amap: dict, duration_sec: float) -> tuple[VoronoiSectionSpan, ...]:
    raw_secs = amap.get("sections", [])
    if not raw_secs:
        return (VoronoiSectionSpan(0, "Voronoi Prism", 0.0, duration_sec, "Voronoi Lattice"),)
    spans: list[VoronoiSectionSpan] = []
    for idx, sec in enumerate(raw_secs):
        spans.append(
            VoronoiSectionSpan(
                index=idx,
                name=str(sec.get("name", f"Section {idx + 1}")),
                start_sec=float(sec.get("start_sec", 0.0)),
                end_sec=float(sec.get("end_sec", duration_sec)),
                knob_focus=str(sec.get("knob_focus", "")),
            )
        )
    return tuple(spans)


def extract_voronoi_audio_data(  # pylint: disable=too-many-arguments,too-many-locals,too-many-statements
    master_mono: np.ndarray,
    sr: int,
    amap: dict,
    *,
    fps: int = FPS,
    drums_mono: np.ndarray | None = None,
    bass_mono: np.ndarray | None = None,
    lead_mono: np.ndarray | None = None,
    voices_mono: np.ndarray | None = None,
    fx_mono: np.ndarray | None = None,
) -> VoronoiPrismAudioData:
    """Compute deterministic 1x/2x envelopes and Voronoi warp trajectories from audio."""
    v_fps = max(1, int(fps))
    duration_sec = master_mono.shape[0] / float(max(1, sr))
    total_frames = max(1, int(round(duration_sec * float(v_fps))))
    hop = max(1, int(round(sr / float(v_fps))))
    bpm = float(amap.get("bpm", 152.0))
    total_bars = int(amap.get("total_bars", len(amap.get("bars", [])) or 114))
    spb = int(amap.get("samples_per_bar", 69628))

    t_arr = np.arange(total_frames, dtype=np.float32) / float(v_fps)
    beat_1x = (t_arr * (bpm / 60.0)).astype(np.float32)
    beat_2x = (beat_1x * 2.0).astype(np.float32)
    bar_float = (1.0 + beat_1x * 0.25).astype(np.float32)

    # Master spectral fallback bands (low < 150 Hz, mid 150-2400 Hz, high > 2400 Hz)
    raw_lo = np.zeros(total_frames, dtype=np.float32)
    raw_mid = np.zeros(total_frames, dtype=np.float32)
    raw_hi = np.zeros(total_frames, dtype=np.float32)
    raw_hi_flux = np.zeros(total_frames, dtype=np.float32)
    win_n = 1024
    hann = np.hanning(win_n).astype(np.float32)
    freqs = np.fft.rfftfreq(win_n, d=1.0 / float(max(1, sr)))
    m_lo = freqs <= 150.0
    m_mid = (freqs > 150.0) & (freqs <= 2400.0)
    m_hi = freqs > 2400.0

    prev_hi = 0.0
    n_samples = master_mono.shape[0]
    for f_idx in range(total_frames):
        s0 = f_idx * hop
        s1 = min(n_samples, s0 + win_n)
        seg = master_mono[s0:s1]
        if seg.shape[0] < win_n:
            seg = np.pad(seg, (0, win_n - seg.shape[0]))
        mag = np.abs(np.fft.rfft(seg * hann))
        raw_lo[f_idx] = float(np.sqrt(np.mean(mag[m_lo] ** 2))) if np.any(m_lo) else 0.0
        raw_mid[f_idx] = float(np.sqrt(np.mean(mag[m_mid] ** 2))) if np.any(m_mid) else 0.0
        hi_v = float(np.sqrt(np.mean(mag[m_hi] ** 2))) if np.any(m_hi) else 0.0
        raw_hi[f_idx] = hi_v
        raw_hi_flux[f_idx] = max(0.0, hi_v - prev_hi * 0.72)
        prev_hi = hi_v

    def _norm(arr: np.ndarray, pct: float = 97.0) -> np.ndarray:
        ref = float(np.percentile(arr, pct)) if arr.size else 1.0
        return np.clip(arr / max(1e-6, ref), 0.0, 1.0).astype(np.float32)

    loaded: list[str] = []
    e_drums = _compute_stem_envelopes(drums_mono, total_frames, hop)
    e_bass = _compute_stem_envelopes(bass_mono, total_frames, hop)
    e_lead = _compute_stem_envelopes(lead_mono, total_frames, hop)
    e_voices = _compute_stem_envelopes(voices_mono, total_frames, hop)
    e_fx = _compute_stem_envelopes(fx_mono, total_frames, hop)

    if e_bass is not None:
        loaded.append("bass")
        bass_rms = _smooth_ema(e_bass[0], alpha=0.18)
    else:
        bass_rms = _smooth_ema(_norm(raw_lo), alpha=0.18)

    if e_drums is not None:
        loaded.append("drums")
        drums_rms = _smooth_ema(e_drums[0], alpha=0.22)
        drums_flux = _smooth_ema(e_drums[1], alpha=0.36)
    else:
        drums_rms = _smooth_ema(_norm(raw_hi), alpha=0.22)
        drums_flux = _smooth_ema(_norm(raw_hi_flux, 98.0), alpha=0.36)

    if e_lead is not None:
        loaded.append("lead")
        lead_rms = _smooth_ema(e_lead[0], alpha=0.20)
    else:
        lead_rms = _smooth_ema(_norm(raw_mid), alpha=0.20)

    if e_voices is not None:
        loaded.append("voices")
        voices_rms = _smooth_ema(e_voices[0], alpha=0.16)
    else:
        voices_rms = _smooth_ema(_norm(raw_mid), alpha=0.14)

    if e_fx is not None:
        loaded.append("fx")
        fx_rms = _smooth_ema(e_fx[0], alpha=0.14)
    else:
        fx_rms = _smooth_ema(_norm(raw_hi), alpha=0.14)

    high_flux = _smooth_ema(
        np.maximum(drums_flux * 0.72, _norm(raw_hi_flux, 98.0) * 0.85), alpha=0.34
    )

    # Compute continuous Voronoi warp trajectory matching the track's seed/sites
    vw_meta = amap.get("voronoi_warp", {})
    vw_seed = int(vw_meta.get("seed", 9801))
    vw_sites = int(vw_meta.get("num_sites", 14))
    vw_blend = float(vw_meta.get("blend_groove", 0.32))
    bar_phase = np.mod(bar_float - 1.0, 1.0)
    y_phase = np.mod((bar_float - 1.0) * 0.08 + 0.17, 1.0)
    vw_out = voronoi_time_warp(
        bar_phase,
        num_sites=vw_sites,
        blend=vw_blend,
        dimensions=2,
        phase_y=y_phase,
        seed=vw_seed,
        samples_per_bar=spb,
        sample_rate=sr,
    )
    warp_phase = _smooth_ema(vw_out["warped_phase"], alpha=0.25)
    warp_edge = _smooth_ema(vw_out["edge_proximity"], alpha=0.22)

    return VoronoiPrismAudioData(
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
        lead_rms=lead_rms,
        voices_rms=voices_rms,
        fx_rms=fx_rms,
        high_flux=high_flux,
        warp_phase=warp_phase,
        warp_edge=warp_edge,
        sections=_parse_sections(amap, duration_sec),
        loaded_stems=tuple(loaded),
    )


# ---------------------------------------------------------------------------
# 2. Low-Flash 2D/3D-Projected Voronoi Cell-Contour & Glyph Renderer
# ---------------------------------------------------------------------------


class VoronoiPrismRenderer:  # pylint: disable=too-many-instance-attributes,too-few-public-methods
    """Deterministic low-flash Voronoi cell-contour, isometric plane & glyph renderer."""

    def __init__(  # pylint: disable=too-many-arguments,too-many-locals
        self,
        pygame_mod,
        audio_data: VoronoiPrismAudioData,
        *,
        width: int = NATIVE_W,
        height: int = NATIVE_H,
        seed: int = 9801,
    ) -> None:
        self.pg = pygame_mod
        self.audio = audio_data
        self.width = int(width)
        self.height = int(height)
        self.canvas = self.pg.Surface((self.width, self.height))
        self.lattice_surf = self.pg.Surface((LATTICE_W, LATTICE_H))

        # Monospace crisp glyph fonts
        self.pg.font.init()
        self.font_glyph = self.pg.font.SysFont("dejavusansmono,monospace", 11)
        self.font_hud = self.pg.font.SysFont("dejavusansmono,monospace", 12)
        self.font_title = self.pg.font.SysFont("dejavusansmono,monospace", 14, bold=True)

        # Precompute normalized 2D lattice coordinates centered on [-aspect, +aspect] x [-1, +1]
        aspect = float(LATTICE_W) / float(LATTICE_H)
        xs = np.linspace(-aspect, aspect, LATTICE_W, dtype=np.float32)
        ys = np.linspace(-1.0, 1.0, LATTICE_H, dtype=np.float32)
        self.grid_x, self.grid_y = np.meshgrid(xs, ys)  # (H, W)

        # Deterministic 3D base coordinates & slow orbital frequencies for Voronoi seed sites
        rng = np.random.default_rng(int(seed))
        self.site_base = np.empty((NUM_VORONOI_SITES, 3), dtype=np.float32)
        cols, rows = 5, 4
        idx = 0
        for r in range(rows):
            for c in range(cols):
                nx = ((c + float(rng.uniform(0.22, 0.78))) / float(cols)) * 2.0 - 1.0
                ny = ((r + float(rng.uniform(0.22, 0.78))) / float(rows)) * 2.0 - 1.0
                nz = float(rng.uniform(-0.18, 0.18))
                self.site_base[idx] = (nx * aspect * 0.92, ny * 0.88, nz)
                idx += 1

        self.site_freq = rng.uniform(0.08, 0.22, size=(NUM_VORONOI_SITES, 3)).astype(np.float32)
        self.site_phase = rng.uniform(0.0, 2.0 * math.pi, size=(NUM_VORONOI_SITES, 3)).astype(
            np.float32
        )
        self.site_amp = rng.uniform(0.06, 0.15, size=(NUM_VORONOI_SITES, 3)).astype(np.float32)
        self.site_tint = rng.uniform(0.0, 1.0, size=NUM_VORONOI_SITES).astype(np.float32)
        self.site_tags: tuple[str, ...] = tuple(f"V{i + 1:02d}" for i in range(NUM_VORONOI_SITES))

        # Temporal low-flash state
        self._prev_rgb: np.ndarray | None = None
        self._prev_lum: float | None = None
        self.last_mean_luminance: float = 0.0
        self.last_luminance_delta: float = 0.0

    def _blended_palette(self, t_sec: float) -> tuple[np.ndarray, ...]:  # pylint: disable=too-many-locals
        """Smoothly crossfade section palettes over 2.5s so there are zero hard color cuts."""
        secs = self.audio.sections
        cur_idx = 0
        next_idx = 0
        blend_u = 0.0
        for i, sec in enumerate(secs):
            if sec.start_sec <= t_sec <= sec.end_sec or i == len(secs) - 1:
                cur_idx = i
                rem = sec.end_sec - t_sec
                if i + 1 < len(secs) and rem < 2.5:
                    next_idx = i + 1
                    u = float(np.clip(1.0 - rem / 2.5, 0.0, 1.0))
                    blend_u = 0.5 * (1.0 - math.cos(math.pi * u))
                else:
                    next_idx = i
                break

        pal_a = SECTION_PALETTES[cur_idx % len(SECTION_PALETTES)]
        pal_b = SECTION_PALETTES[next_idx % len(SECTION_PALETTES)]
        out = []
        for ca, cb in zip(pal_a, pal_b):
            va = np.array(ca, dtype=np.float32)
            vb = np.array(cb, dtype=np.float32)
            out.append(va * (1.0 - blend_u) + vb * blend_u)
        return tuple(out)

    def _section_at(self, t_sec: float) -> VoronoiSectionSpan:
        for sec in self.audio.sections:
            if sec.start_sec <= t_sec <= sec.end_sec:
                return sec
        return self.audio.sections[-1]

    def _project_iso(  # pylint: disable=too-many-locals
        self,
        pts_3d: np.ndarray,
        yaw: float,
        pitch: float,
        scale: float,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Project 3D points (M, 3) into screen (sx, sy) and depth z via calm isometric tilt."""
        cy, sy = math.cos(yaw), math.sin(yaw)
        cp, sp = math.cos(pitch), math.sin(pitch)

        x0 = pts_3d[:, 0]
        y0 = pts_3d[:, 1]
        z0 = pts_3d[:, 2]

        # Rotate around Z (gentle orbital drift) then tilt by isometric pitch around X
        xr = x0 * cy - y0 * sy
        yr = x0 * sy + y0 * cy
        yt = yr * cp - z0 * sp
        zt = yr * sp + z0 * cp

        # Gentle orthographic/weak-perspective projection
        persp = 1.0 / np.clip(2.65 - zt * 0.24, 1.65, 3.60)
        sx = self.width * 0.5 + xr * persp * scale * self.height * 1.15
        sy_scr = self.height * 0.5 + yt * persp * scale * self.height * 1.15
        return sx, sy_scr, zt

    def _compute_sites_3d(
        self,
        t_sec: float,
        beat_1x: float,
        bass_rms: float,
        warp_phase: float,
    ) -> np.ndarray:
        """Compute smoothly breathing 3D Voronoi site coordinates."""
        # Slow organic orbital drift + gentle 1x beat/bass radial breathing
        osc = np.sin(t_sec * self.site_freq * 2.0 * math.pi + self.site_phase) * self.site_amp
        pts = self.site_base + osc
        # Subtle 1x bass dilation (bounded so cells never jump erratically)
        radial_scale = 1.0 + 0.055 * bass_rms * (0.5 + 0.5 * math.sin(beat_1x * math.pi))
        pts[:, 0] *= radial_scale
        pts[:, 1] *= radial_scale
        pts[:, 2] += 0.06 * bass_rms * np.sin(
            self.site_phase[:, 2] + beat_1x * 0.5 * math.pi + warp_phase * math.pi
        )
        return pts.astype(np.float32)

    def _render_voronoi_lattice(  # pylint: disable=too-many-arguments,too-many-positional-arguments,too-many-locals
        self,
        sites_2d: np.ndarray,
        palette: tuple[np.ndarray, ...],
        beat_1x: float,
        bass_rms: float,
        voices_rms: float,
        fx_rms: float,
        high_flux: float,
    ) -> np.ndarray:
        """Compute vectorized 2D Voronoi cell interiors, iso-contours & breathing ridges."""
        bg_c, cell_a, cell_b, ridge_c, accent_c = palette

        # Broadcast distances: (H, W, M)
        dx = self.grid_x[:, :, np.newaxis] - sites_2d[np.newaxis, np.newaxis, :, 0]
        dy = self.grid_y[:, :, np.newaxis] - sites_2d[np.newaxis, np.newaxis, :, 1]
        dist_sq = dx * dx + dy * dy

        # Fast partial partition for nearest (d1) and second-nearest (d2) site distances
        part_idx = np.argpartition(dist_sq, 1, axis=2)
        idx0 = part_idx[:, :, 0]
        idx1 = part_idx[:, :, 1]
        d1_sq = np.take_along_axis(dist_sq, idx0[:, :, np.newaxis], axis=2)[:, :, 0]
        d2_sq = np.take_along_axis(dist_sq, idx1[:, :, np.newaxis], axis=2)[:, :, 0]
        # Ensure exact ordering between the top 2 partitioned indices
        swap = d2_sq < d1_sq
        cid = np.where(swap, idx1, idx0)
        d1 = np.sqrt(np.maximum(1e-7, np.where(swap, d2_sq, d1_sq)))
        d2 = np.sqrt(np.maximum(1e-7, np.where(swap, d1_sq, d2_sq)))

        ridge_dist = np.maximum(0.0, d2 - d1)

        # 1x beat + bass RMS softly dilates ridge thickness (zero strobe)
        ridge_sharp = 42.0 - 11.0 * bass_rms
        ridge_glow = np.exp(-ridge_dist * ridge_sharp)
        core_line = np.exp(-ridge_dist * (ridge_sharp * 2.6))

        # Topographic architectural iso-contours inside each Voronoi cell
        iso_wave = 0.5 + 0.5 * np.cos(d1 * 52.0 - beat_1x * 1.15)
        iso_lines = np.power(iso_wave, 8.0) * np.exp(-d1 * 1.65) * (0.20 + 0.14 * fx_rms)

        # Calm per-cell elevation shading
        cell_t = self.site_tint[cid]
        cell_shade = np.clip(
            0.35 + 0.55 * cell_t + 0.14 * voices_rms * np.sin(cell_t * 6.28 + beat_1x * 0.35),
            0.0,
            1.0,
        )
        base_col = (
            cell_a[np.newaxis, np.newaxis, :] * (1.0 - cell_shade[:, :, np.newaxis])
            + cell_b[np.newaxis, np.newaxis, :] * cell_shade[:, :, np.newaxis]
        )

        # Radial vignette keeps outer borders calm and architectural
        rad_sq = self.grid_x * self.grid_x * 0.42 + self.grid_y * self.grid_y * 0.65
        vig = np.clip(1.0 - rad_sq * 0.48, 0.28, 1.0)[:, :, np.newaxis]

        rgb = bg_c[np.newaxis, np.newaxis, :] * (1.0 - vig) + base_col * vig
        rgb += ridge_c[np.newaxis, np.newaxis, :] * (
            ridge_glow[:, :, np.newaxis] * (0.48 + 0.16 * bass_rms)
        )
        rgb += accent_c[np.newaxis, np.newaxis, :] * (
            core_line[:, :, np.newaxis] * (0.28 + 0.16 * high_flux)
            + iso_lines[:, :, np.newaxis] * 0.45
        )
        return np.clip(rgb, 0.0, MAX_PIXEL_VAL).astype(np.uint8)

    def _draw_isometric_planes_and_glyphs(  # pylint: disable=too-many-arguments,too-many-positional-arguments,too-many-locals,too-many-statements
        self,
        surf,
        sites_3d: np.ndarray,
        palette: tuple[np.ndarray, ...],
        t_sec: float,
        beat_1x: float,
        beat_2x: float,
        bass_rms: float,
        drums_flux: float,
        high_flux: float,
        warp_phase: float,
        warp_edge: float,
    ) -> None:
        """Overlay 3D isometric depth planes, dual-mesh prism ribs, vertex ticks & ASCII glyphs."""
        pg = self.pg
        _, _, _, ridge_c, accent_c = palette
        col_grid = tuple(int(np.clip(c * 0.42, 16, 115)) for c in ridge_c)
        col_wire = tuple(int(np.clip(c * 0.72, 28, 175)) for c in ridge_c)
        col_tick = tuple(int(np.clip(c * (0.76 + 0.18 * high_flux), 40, 210)) for c in accent_c)
        col_text = tuple(int(np.clip(c * 0.86, 55, 212)) for c in accent_c)
        col_dim = (118, 132, 148)

        # Gentle 1x camera orbit & isometric tilt
        yaw = 0.22 * math.sin(t_sec * 0.11) + 0.04 * math.sin(beat_1x * 0.25 * math.pi)
        pitch = 0.62 + 0.05 * math.cos(t_sec * 0.09) + 0.025 * bass_rms
        cam_scale = 0.76 + 0.028 * bass_rms

        # 1) Recessed isometric floor lattice plane (z = -0.52)
        grid_vals = np.linspace(-1.15, 1.15, 9, dtype=np.float32)
        z_floor = -0.52
        for gv in grid_vals:
            line_a = np.array([[-1.15, gv, z_floor], [1.15, gv, z_floor]], dtype=np.float32)
            sx, sy, _ = self._project_iso(line_a, yaw, pitch, cam_scale)
            pg.draw.line(surf, col_grid, (int(sx[0]), int(sy[0])), (int(sx[1]), int(sy[1])), 1)

            line_b = np.array([[gv, -1.15, z_floor], [gv, 1.15, z_floor]], dtype=np.float32)
            sx2, sy2, _ = self._project_iso(line_b, yaw, pitch, cam_scale)
            pg.draw.line(surf, col_grid, (int(sx2[0]), int(sy2[0])), (int(sx2[1]), int(sy2[1])), 1)

        # 2) Elevated isometric prism plane & Delaunay-like neighbor chords
        sx_base, sy_base, _ = self._project_iso(sites_3d, yaw, pitch, cam_scale)
        elev_pts = sites_3d.copy()
        elev_pts[:, 2] += 0.14 + 0.10 * bass_rms + 0.06 * np.sin(
            self.site_phase[:, 0] + beat_1x * 0.5 * math.pi
        )
        sx_top, sy_top, _ = self._project_iso(elev_pts, yaw, pitch, cam_scale)

        # Draw restrained dual neighbor edges on the elevated plane
        for i in range(NUM_VORONOI_SITES):
            for j in range(i + 1, NUM_VORONOI_SITES):
                d_ij = float(np.linalg.norm(sites_3d[i, :2] - sites_3d[j, :2]))
                if d_ij < 0.74:
                    p1 = (int(sx_top[i]), int(sy_top[i]))
                    p2 = (int(sx_top[j]), int(sy_top[j]))
                    pg.draw.line(surf, col_wire, p1, p2, 1)

        # Vertical prism struts + 2x transient vertex ticks + sparse drifting ASCII markers
        tick_len = int(round(4.0 + 4.5 * high_flux))
        tick_phase = int(math.floor(beat_2x))
        for i in range(NUM_VORONOI_SITES):
            bx, by = int(sx_base[i]), int(sy_base[i])
            tx, ty = int(sx_top[i]), int(sy_top[i])
            if not (8 <= tx < self.width - 8 and 8 <= ty < self.height - 28):
                continue

            # Vertical prism strut from base site to elevated vertex
            pg.draw.line(surf, col_wire, (bx, by), (tx, ty), 1)
            pg.draw.circle(surf, col_tick, (tx, ty), 2)

            # Local 2x transient vertex ticks (crosshair or micro-diamond)
            if (i + tick_phase) % 3 == 0 or drums_flux > 0.42:
                pg.draw.line(surf, col_tick, (tx - tick_len, ty), (tx - 3, ty), 1)
                pg.draw.line(surf, col_tick, (tx + 3, ty), (tx + tick_len, ty), 1)
                pg.draw.line(surf, col_tick, (tx, ty - tick_len), (tx, ty - 3), 1)
                pg.draw.line(surf, col_tick, (tx, ty + 3), (tx, ty + tick_len), 1)

            # Sparse typographic ASCII/geometric index tags on half the sites
            if i % 2 == 0:
                glyph_idx = int((warp_phase * 99.0 + i * 7.0 + (tick_phase % 8)) % 99)
                marker = "+" if (i % 4 == 0) else "<>"
                label_str = f"{self.site_tags[i]} {marker} {glyph_idx:02d}"
                lbl_surf = self.font_glyph.render(label_str, True, col_text)
                surf.blit(lbl_surf, (tx + 6, ty - 11))

        # 3) Upper floating coordinate reticle plane (z = +0.50)
        z_top = 0.50
        rect_pts = np.array(
            [
                [-0.96, -0.78, z_top],
                [0.96, -0.78, z_top],
                [0.96, 0.78, z_top],
                [-0.96, 0.78, z_top],
            ],
            dtype=np.float32,
        )
        rx, ry, _ = self._project_iso(rect_pts, yaw * 0.75, pitch, cam_scale)
        for k in range(4):
            p_a = (int(rx[k]), int(ry[k]))
            p_b = (int(rx[(k + 1) % 4]), int(ry[(k + 1) % 4]))
            # Corner calipers instead of full heavy box
            mx_a = (int(p_a[0] * 0.82 + p_b[0] * 0.18), int(p_a[1] * 0.82 + p_b[1] * 0.18))
            mx_b = (int(p_a[0] * 0.18 + p_b[0] * 0.82), int(p_a[1] * 0.18 + p_b[1] * 0.82))
            pg.draw.line(surf, col_wire, p_a, mx_a, 1)
            pg.draw.line(surf, col_wire, mx_b, p_b, 1)

        # Subtle calm architectural HUD along top-left & bottom margin
        sec = self._section_at(t_sec)
        bar_num = min(self.audio.total_bars, max(1, int(math.floor(self.audio.bar_float[min(
            self.audio.total_frames - 1, max(0, int(round(t_sec * self.audio.fps)))
        )]))))
        title_s = self.font_title.render("VORONOI PRISM // 152 BPM", True, col_text)
        sec_s = self.font_hud.render(
            f"SEC {sec.index + 1}/6  {sec.name.upper()}", True, col_dim
        )
        tele_s = self.font_hud.render(
            f"BAR {bar_num:03d}/{self.audio.total_bars:03d}  "
            f"T {format_timestamp(t_sec)}  "
            f"PHI {warp_phase:0.2f}  EDGE {warp_edge:0.2f}",
            True,
            col_dim,
        )
        surf.blit(title_s, (16, 12))
        surf.blit(sec_s, (16, 30))
        surf.blit(tele_s, (16, self.height - 22))

    def _apply_low_flash_guard(self, rgb_u8: np.ndarray, t_sec: float) -> np.ndarray:
        """Enforce hard frame-to-frame luminance delta clamp and smooth intro/outro fades."""
        cur = rgb_u8.astype(np.float32)

        # Gentle intro fade-in (1.8s) and outro fade-out (3.2s)
        dur = max(1.0, self.audio.duration_sec)
        fade = 1.0
        if t_sec < 1.8:
            u = float(np.clip(t_sec / 1.8, 0.0, 1.0))
            fade *= 0.5 * (1.0 - math.cos(math.pi * u))
        if t_sec > dur - 3.2:
            u = float(np.clip((dur - t_sec) / 3.2, 0.0, 1.0))
            fade *= 0.5 * (1.0 - math.cos(math.pi * u))
        cur *= np.float32(fade)

        # Temporal persistence smoothing eliminates single-frame visual spikes
        if self._prev_rgb is not None:
            cur = cur * np.float32(0.76) + self._prev_rgb * np.float32(0.24)

        # Measure perceived luminance and clamp delta strictly within ±MAX_FRAME_LUM_DELTA
        cur_lum = float(
            np.mean(cur[:, :, 0] * 0.299 + cur[:, :, 1] * 0.587 + cur[:, :, 2] * 0.114)
        )
        if self._prev_lum is not None:
            delta = cur_lum - self._prev_lum
            if abs(delta) > MAX_FRAME_LUM_DELTA and cur_lum > 1e-4:
                target_lum = self._prev_lum + math.copysign(MAX_FRAME_LUM_DELTA, delta)
                scale = float(np.clip(target_lum / cur_lum, 0.72, 1.28))
                cur = np.clip(cur * np.float32(scale), 0.0, MAX_PIXEL_VAL)
                cur_lum = float(
                    np.mean(cur[:, :, 0] * 0.299 + cur[:, :, 1] * 0.587 + cur[:, :, 2] * 0.114)
                )
            self.last_luminance_delta = cur_lum - self._prev_lum
        else:
            self.last_luminance_delta = 0.0

        cur = np.clip(cur, 0.0, MAX_PIXEL_VAL)
        self._prev_rgb = cur.copy()
        self._prev_lum = cur_lum
        self.last_mean_luminance = cur_lum
        return cur.astype(np.uint8)

    def render_frame(self, frame_idx: int):  # pylint: disable=too-many-locals
        """Render deterministic frame_idx onto the native 640x480 pygame Surface."""
        f_idx = int(np.clip(frame_idx, 0, max(0, self.audio.total_frames - 1)))
        t_sec = f_idx / float(max(1, self.audio.fps))

        beat_1x = float(self.audio.beat_1x[f_idx])
        beat_2x = float(self.audio.beat_2x[f_idx])
        bass_rms = float(self.audio.bass_rms[f_idx])
        drums_flux = float(self.audio.drums_flux[f_idx])
        voices_rms = float(self.audio.voices_rms[f_idx])
        fx_rms = float(self.audio.fx_rms[f_idx])
        high_flux = float(self.audio.high_flux[f_idx])
        warp_phase = float(self.audio.warp_phase[f_idx])
        warp_edge = float(self.audio.warp_edge[f_idx])

        palette = self._blended_palette(t_sec)
        sites_3d = self._compute_sites_3d(t_sec, beat_1x, bass_rms, warp_phase)

        # Render vectorized Voronoi cell-contour lattice into 240x180 and scale smoothly
        lat_rgb = self._render_voronoi_lattice(
            sites_3d[:, :2], palette, beat_1x, bass_rms, voices_rms, fx_rms, high_flux
        )
        # pygame.surfarray.blit_array expects (W, H, 3)
        self.pg.surfarray.blit_array(self.lattice_surf, np.transpose(lat_rgb, (1, 0, 2)))
        self.pg.transform.smoothscale(self.lattice_surf, (self.width, self.height), self.canvas)

        # Draw crisp 3D isometric planes, prism struts, 2x vertex ticks & ASCII index glyphs
        self._draw_isometric_planes_and_glyphs(
            self.canvas,
            sites_3d,
            palette,
            t_sec,
            beat_1x,
            beat_2x,
            bass_rms,
            drums_flux,
            high_flux,
            warp_phase,
            warp_edge,
        )

        # Apply strict low-flash luminance guard across full frame
        raw_wh = self.pg.surfarray.array3d(self.canvas)  # (W, H, 3)
        guarded_hw = self._apply_low_flash_guard(np.transpose(raw_wh, (1, 0, 2)), t_sec)
        self.pg.surfarray.blit_array(self.canvas, np.transpose(guarded_hw, (1, 0, 2)))
        return self.canvas


# ---------------------------------------------------------------------------
# 3. Audio Pipeline, Live Preview Deck & Headless FFmpeg MP4 Exporter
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
        """Start or resume audio playback."""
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
        """Seek playback to sec."""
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


def _load_voronoi_pipeline(pygame_mod, track_name: str):
    """Load master.ogg, arrangement_map.json, optional stems, and build the renderer."""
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
    audio_data = extract_voronoi_audio_data(
        mono,
        sr,
        amap,
        fps=FPS,
        drums_mono=_load_optional_stem_mono(track_name, "drums", sr),
        bass_mono=_load_optional_stem_mono(track_name, "bass", sr),
        lead_mono=_load_optional_stem_mono(track_name, "lead", sr),
        voices_mono=_load_optional_stem_mono(track_name, "voices", sr),
        fx_mono=_load_optional_stem_mono(track_name, "fx", sr),
    )
    renderer = VoronoiPrismRenderer(pygame_mod, audio_data, width=NATIVE_W, height=NATIVE_H)
    return renderer, stereo, sr, audio_path


def run_visualizer(track_name: str = "voronoi_prism") -> int:
    """Launch the interactive 960x720 live Voronoi Prism visualizer synced to master.ogg."""
    import pygame  # pylint: disable=import-outside-toplevel

    pygame.init()
    try:
        renderer, stereo, sr, _ = _load_voronoi_pipeline(pygame, track_name)
    except FileNotFoundError as exc:
        print(exc)
        pygame.quit()
        return 1

    screen = pygame.display.set_mode((PREVIEW_W, PREVIEW_H))
    pygame.display.set_caption(
        f"Voronoi Prism — Low-Flash Cell-Contour & Glyph Field ({PREVIEW_W}x{PREVIEW_H})"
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
        pygame.transform.smoothscale(canvas, (PREVIEW_W, PREVIEW_H), screen)
        pygame.display.flip()
        clock.tick(FPS)

    deck.pause()
    pygame.quit()
    return 0


def export_video(  # pylint: disable=too-many-locals
    track_name: str = "voronoi_prism",
    output_path: Path | None = None,
    max_duration: float | None = None,
) -> int:
    """Deterministically render 1280x960 @ 30 FPS frames and pipe rgb24 into ffmpeg MP4."""
    if shutil.which("ffmpeg") is None:
        print("Error: ffmpeg is not installed or not found on PATH.")
        return 1

    if "DISPLAY" not in os.environ and "SDL_VIDEODRIVER" not in os.environ:
        os.environ["SDL_VIDEODRIVER"] = "dummy"
    os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

    import pygame  # pylint: disable=import-outside-toplevel

    pygame.init()
    try:
        renderer, _, _, audio_path = _load_voronoi_pipeline(pygame, track_name)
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
                pygame.transform.smoothscale(canvas, (EXPORT_W, EXPORT_H), scaled_surf)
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
        description="Low-flash 2D/3D-projected Voronoi Prism visualizer & MP4 exporter."
    )
    parser.add_argument(
        "--track", default="voronoi_prism", help="Track name (default: voronoi_prism)"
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
    """CLI entrypoint when running visualizer_voronoi_prism.py directly."""
    args = _parse_args(argv)
    if args.export_video:
        return export_video(track_name=args.track, max_duration=args.duration)
    return run_visualizer(track_name=args.track)


if __name__ == "__main__":
    sys.exit(main())
