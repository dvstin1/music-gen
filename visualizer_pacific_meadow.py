#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright 2026 Dustin Massop
"""3D low-poly Pacific Jumping Mouse visualizer & MP4 exporter for Pacific Meadow (112 BPM).

Pure Pygame + NumPy flat-shaded 3D software renderer (zero external assets) with 4x4 Bayer
sky/backdrop dithering, articulated Pacific Jumping Mouse (Zapus trinotatus), realistic
3-state locomotion (trot/scurry, alert freeze/sniff, single deliberate obstacle hops),
alternating walk-to-single-food foraging cutaways, underground moss-burrow sleep cutaway
(Bars 49-64), and an elevated pulled-back third-person Owl Shadow Escape sprint (Bars 65-84).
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
from tracks.pacific_meadow.song import FORAGING_CUTS as DEFAULT_FORAGING_CUTS
from visualizer_obsidian_dune import LowPolyMesh

NATIVE_W: int = 480
NATIVE_H: int = 360
PREVIEW_W: int = 960
PREVIEW_H: int = 720
PREVIEW_FPS: int = 60
EXPORT_W: int = 1280
EXPORT_H: int = 960
FPS: int = 30

TRACK_ID: str = "pacific_meadow"
MIN_CUTAWAY_HOLD_SEC: float = 2.6
MIN_FORAGING_WALK_SEC: float = 3.0

# Realistic locomotion speeds & obstacle hop timing
NORMAL_TRAVEL_SPEED: float = 1.05       # units/sec during foraging trot
ESCAPE_TRAVEL_SPEED: float = 4.00       # ~3.81x normal speed during Owl Shadow Escape
OBSTACLE_HOP_DURATION_SEC: float = 0.62  # single ballistic arc in [0.55, 0.75]s
MIN_LANDING_PAUSE_SEC: float = 0.95      # >= 0.8s settled landing pause after obstacle hop
ESCAPE_TILE_LEN: float = 16.0           # seamless repeating marsh/woodland sprint corridor

# Articulated Pacific Jumping Mouse (Zapus trinotatus) anatomical dimensions
HEAD_BODY_LEN: float = 0.72
TAIL_LEN: float = 1.08  # 1.5x head-body length
TAIL_SEGMENTS: int = 10

# Palette constants for Zapus trinotatus
COL_DORSAL: tuple[int, int, int] = (102, 92, 56)       # Olive-brown dorsal fur
COL_DORSAL_DARK: tuple[int, int, int] = (78, 70, 42)   # Deeper dorsal crown/stripe
COL_FLANK: tuple[int, int, int] = (214, 150, 62)       # Warm yellowish-orange lateral flank
COL_FLANK_SOFT: tuple[int, int, int] = (196, 134, 54)
COL_BELLY: tuple[int, int, int] = (234, 232, 224)      # Crisp white belly
COL_EAR_OUT: tuple[int, int, int] = (106, 94, 62)
COL_EAR_IN: tuple[int, int, int] = (186, 136, 122)
COL_NOSE: tuple[int, int, int] = (210, 144, 136)
COL_PAW: tuple[int, int, int] = (206, 162, 148)
COL_EYE: tuple[int, int, int] = (22, 20, 20)
COL_TAIL_TOP: tuple[int, int, int] = (92, 82, 52)      # Bi-colored tail dorsal
COL_TAIL_BOT: tuple[int, int, int] = (226, 222, 210)   # Bi-colored tail ventral

# 4x4 ordered Bayer dithering matrix normalized to [0, 1)
BAYER4: np.ndarray = (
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
)

# ---------------------------------------------------------------------------
# Math & Vector Helpers
# ---------------------------------------------------------------------------


def _smoothstep(e0: float, e1: float, x: float) -> float:
    if e1 <= e0:
        return 1.0 if x >= e1 else 0.0
    t = max(0.0, min(1.0, (x - e0) / (e1 - e0)))
    return t * t * (3.0 - 2.0 * t)


def _lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


def _shade(col: tuple[int, int, int], k: float) -> tuple[int, int, int]:
    return (
        int(max(0, min(235, col[0] * k))),
        int(max(0, min(235, col[1] * k))),
        int(max(0, min(235, col[2] * k))),
    )


def rot_x(a: float) -> np.ndarray:
    """3x3 rotation matrix around +X."""
    c, s = math.cos(a), math.sin(a)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=np.float32)


def rot_y(a: float) -> np.ndarray:
    """3x3 rotation matrix around +Y."""
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float32)


def rot_z(a: float) -> np.ndarray:
    """3x3 rotation matrix around +Z."""
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)


def _unit(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return (v / n).astype(np.float32) if n > 1e-8 else v.astype(np.float32)


def _unit_rows(arr: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    return arr / np.maximum(norms, 1e-8)


def _xf(p: np.ndarray, rot: np.ndarray | None, cen: np.ndarray) -> np.ndarray:
    q = np.asarray(p, dtype=np.float32)
    if rot is not None:
        q = rot @ q
    return q + cen


# ---------------------------------------------------------------------------
# Multi-Rate (1x/2x) Audio Feature Extraction & Stem Readers
# ---------------------------------------------------------------------------


@dataclass
class PacificMeadowAudioData:  # pylint: disable=too-many-instance-attributes
    """Precomputed 1x/2x beat phases, bar positions, and stem-aware RMS/flux envelopes."""

    duration_sec: float
    total_frames: int
    fps: int
    bpm: float
    total_bars: int
    beat_1x: np.ndarray          # (F,) continuous 1x beat phase
    beat_2x: np.ndarray          # (F,) continuous 2x double-time phase
    bar_float: np.ndarray        # (F,) continuous 1-based bar position [1..97]
    bass_rms: np.ndarray         # (F,) [0..1] stem_bass RMS (1x heavy sway/ripples/breath)
    drums_rms: np.ndarray        # (F,) [0..1] drums_groove activity
    perc_flux: np.ndarray        # (F,) [0..1] perc_air 2x transient spikes
    lead_rms: np.ndarray         # (F,) [0..1] synth_lead melodic envelope
    lead_flux: np.ndarray        # (F,) [0..1] synth_lead / arp_synth onsets
    pads_rms: np.ndarray         # (F,) [0..1] meadow_pads shimmer envelope
    high_flux: np.ndarray        # (F,) [0..1] combined 2x high-transient flux
    loaded_stems: tuple[str, ...] = ()
    foraging_cuts: tuple[tuple[int, int, str], ...] = ()
    hpf_build_bars: tuple[int, ...] = ()
    turnaround_bars: tuple[int, ...] = ()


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
            flux[f] = max(0.0, val - prev * 0.70)
            prev = val
    p_rms = float(np.percentile(raw, 97.0)) if raw.size else 1.0
    p_flux = float(np.percentile(flux, 98.0)) if flux.size else 1.0
    return (
        np.clip(raw / max(1e-6, p_rms), 0.0, 1.0).astype(np.float32),
        np.clip(flux / max(1e-6, p_flux), 0.0, 1.0).astype(np.float32),
    )


def _smooth_env(arr: np.ndarray, alpha: float = 0.24) -> np.ndarray:
    """One-pole causal smoother for natural organic motion."""
    out = np.empty_like(arr, dtype=np.float32)
    cur = 0.0
    a = float(alpha)
    for i, val in enumerate(arr):
        cur = cur + a * (float(val) - cur)
        out[i] = cur
    return out


def extract_pacific_meadow_audio_data(  # pylint: disable=too-many-arguments,too-many-locals,too-many-statements,too-many-branches
    master_mono: np.ndarray,
    sr: int,
    amap: dict,
    *,
    fps: int = FPS,
    bass_mono: np.ndarray | None = None,
    drums_mono: np.ndarray | None = None,
    perc_mono: np.ndarray | None = None,
    lead_mono: np.ndarray | None = None,
    arp_mono: np.ndarray | None = None,
    pads_mono: np.ndarray | None = None,
) -> PacificMeadowAudioData:
    """Compute deterministic 1x/2x envelopes from master.ogg and available stems."""
    v_fps = max(1, int(fps))
    duration_sec = master_mono.shape[0] / float(max(1, sr))
    total_frames = max(1, int(round(duration_sec * float(v_fps))))
    hop = max(1, int(round(sr / float(v_fps))))
    bpm = float(amap.get("bpm", 112.0))
    total_bars = int(amap.get("total_bars", len(amap.get("bars", [])) or 96))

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
        lo_m = freqs < 140.0
        mid_m = (freqs >= 240.0) & (freqs < 2400.0)
        hi_m = freqs >= 2400.0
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
        bass_rms = _smooth_env(bass_env[0], 0.22)
    else:
        bass_rms = _smooth_env(_norm(raw_lo, 96.5), 0.22)

    drm_env = _compute_stem_envelopes(drums_mono, total_frames, hop)
    if drm_env is not None:
        loaded.append("drums_groove")
        drums_rms = _smooth_env(drm_env[0], 0.28)
    else:
        drums_rms = _smooth_env(_norm(raw_lo * 0.5 + raw_hi * 0.5, 97.0), 0.28)

    prc_env = _compute_stem_envelopes(perc_mono, total_frames, hop)
    if prc_env is not None:
        loaded.append("perc_air")
        perc_flux = prc_env[1]
    else:
        perc_flux = _norm(raw_hflux, 98.0)

    lead_env = _compute_stem_envelopes(lead_mono, total_frames, hop)
    arp_env = _compute_stem_envelopes(arp_mono, total_frames, hop)
    if lead_env is not None:
        loaded.append("synth_lead")
        lead_rms, lead_flux = lead_env
    else:
        lead_rms = _norm(raw_mid, 97.0)
        lead_flux = _norm(np.maximum(0.0, np.diff(lead_rms, prepend=lead_rms[0])), 98.0)
    if arp_env is not None:
        loaded.append("arp_synth")
        lead_flux = np.clip(lead_flux * 0.65 + arp_env[1] * 0.55, 0.0, 1.0).astype(np.float32)

    pad_env = _compute_stem_envelopes(pads_mono, total_frames, hop)
    if pad_env is not None:
        loaded.append("meadow_pads")
        pads_rms = _smooth_env(pad_env[0], 0.14)
    else:
        pads_rms = _smooth_env(_norm(raw_mid * 0.6 + raw_lo * 0.4, 96.0), 0.14)

    high_flux = np.clip(perc_flux * 0.55 + lead_flux * 0.55, 0.0, 1.0).astype(np.float32)

    cuts_raw = amap.get("foraging_cuts")
    if cuts_raw:
        f_cuts = tuple(
            (int(c["start_bar"]), int(c["end_bar"]), str(c.get("food", "grass_seeds")))
            for c in cuts_raw
        )
    else:
        f_cuts = DEFAULT_FORAGING_CUTS

    hpf_bars_set: set[int] = set()
    for ka in amap.get("knob_automations", ()):
        param_str = (
            f"{ka.get('name', '')} {ka.get('range', '')} "
            f"{ka.get('param', '')} {ka.get('label', '')}"
        ).lower()
        if "hpf" in param_str:
            sb = int(ka.get("start_bar", 0))
            eb = int(ka.get("end_bar", sb))
            for b_i in range(sb, eb + 1):
                if b_i > 0:
                    hpf_bars_set.add(b_i)
    turn_bars = tuple(
        sorted(
            {
                int(t_ev["bar"])
                for t_ev in amap.get("turnarounds", ())
                if int(t_ev.get("bar", 0)) > 0
            }
        )
    )

    return PacificMeadowAudioData(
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
        perc_flux=perc_flux,
        lead_rms=lead_rms,
        lead_flux=lead_flux,
        pads_rms=pads_rms,
        high_flux=high_flux,
        loaded_stems=tuple(loaded),
        foraging_cuts=f_cuts,
        hpf_build_bars=tuple(sorted(hpf_bars_set)),
        turnaround_bars=turn_bars,
    )


def _load_optional_stem(track_name: str, layer: str) -> np.ndarray | None:
    path = track_stem_ogg(track_name, layer)
    if not path.exists():
        return None
    _, mono, _ = load_audio_stereo_and_mono(path, sample_rate=SAMPLE_RATE)
    return mono


# ---------------------------------------------------------------------------
# Camera Shot & Section Schedule (Strictly >= 2.6s Cutaway Holds)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ShotWindow:
    """Single camera / environment shot spanning [start_sec, end_sec]."""

    start_sec: float
    end_sec: float
    start_bar: int
    end_bar: int
    environment: str   # wet_meadow, foraging_macro, moss_burrow, owl_escape, twilight_woodland
    food_kind: str     # "none", "seed_stalks", "grass_seeds", "wild_berries", ...
    label: str


def build_shot_schedule(  # pylint: disable=too-many-locals
    bpm: float = 112.0,
    total_bars: int = 96,
    foraging_cuts: tuple[tuple[int, int, str], ...] = DEFAULT_FORAGING_CUTS,
) -> tuple[ShotWindow, ...]:
    """Build deterministic scene/cutaway timeline with alternating walk & single-food cuts.

    Guarantees >= 2.6s hold per cutaway (3.5s-5.0s target at 112 BPM) and enforces a
    >= 3.0s foraging walk/scurry transition between any two single-food close-ups so the
    camera never cuts directly from one food close-up to another.
    """
    bar_sec = 4.0 * 60.0 / max(1.0, float(bpm))
    min_cut_bars = max(2, int(math.ceil(max(MIN_CUTAWAY_HOLD_SEC, 3.5) / bar_sec)))
    min_walk_bars = max(2, int(math.ceil(MIN_FORAGING_WALK_SEC / bar_sec)))
    cut_map: dict[int, tuple[int, int, str]] = {}
    last_cut_end = -999
    for b0, b1, food in sorted(foraging_cuts, key=lambda item: item[0]):
        # Keep foraging cuts outside Moss Burrow Sleep (49-64) and Owl Shadow Escape (65-84)
        if 49 <= b0 <= 84:
            continue
        # Never allow consecutive food close-ups: enforce >= min_walk_bars walk gap
        if b0 <= last_cut_end + min_walk_bars:
            continue
        adj_b1 = min(48 if b0 <= 48 else total_bars, max(b1, b0 + min_cut_bars - 1))
        if (adj_b1 - b0 + 1) * bar_sec < MIN_CUTAWAY_HOLD_SEC:
            continue
        for b in range(b0, adj_b1 + 1):
            cut_map[b] = (b0, adj_b1, food)
        last_cut_end = adj_b1

    windows: list[ShotWindow] = []
    bar_num = 1
    while bar_num <= total_bars:
        if bar_num in cut_map:
            _, b1, food = cut_map[bar_num]
            env = "foraging_macro"
            label = f"foraging:{food}"
            end_b = min(total_bars, b1)
        elif 49 <= bar_num <= 64:
            env = "moss_burrow"
            food = "none"
            label = "moss_burrow_sleep"
            end_b = min(total_bars, 64)
        elif 65 <= bar_num <= 84:
            env = "owl_escape"
            food = "none"
            label = "owl_shadow_escape"
            end_b = min(total_bars, 84)
        elif bar_num <= 48:
            env = "wet_meadow"
            food = "none"
            label = "wet_meadow_stream"
            end_b = bar_num
            while end_b < min(total_bars, 48) and (end_b + 1) not in cut_map:
                end_b += 1
        else:
            env = "twilight_woodland"
            food = "none"
            label = "twilight_woodland"
            end_b = total_bars

        windows.append(
            ShotWindow(
                start_sec=(bar_num - 1) * bar_sec,
                end_sec=end_b * bar_sec,
                start_bar=bar_num,
                end_bar=end_b,
                environment=env,
                food_kind=food,
                label=label,
            )
        )
        bar_num = end_b + 1
    return tuple(windows)


def shot_for_bar(shots: tuple[ShotWindow, ...], bar_f: float) -> ShotWindow:
    """Resolve the active ShotWindow for 1-based continuous ``bar_f``."""
    b_int = max(1, int(math.floor(bar_f)))
    for w in shots:
        if w.start_bar <= b_int <= w.end_bar:
            return w
    return shots[-1]


# ---------------------------------------------------------------------------
# Low-Poly Mesh Primitives
# ---------------------------------------------------------------------------


def add_ellipsoid(  # pylint: disable=too-many-arguments,too-many-locals
    mesh: LowPolyMesh,
    center: tuple[float, float, float],
    radii: tuple[float, float, float],
    color: tuple[int, int, int],
    *,
    rot: np.ndarray | None = None,
    rings: int = 3,
    sides: int = 8,
    shade: float = 0.20,
    rim: float = 0.24,
    bias: float = 0.0,
    emissive: bool = False,
) -> None:
    """Append a flat-shaded low-poly ellipsoid."""
    cen = np.array(center, dtype=np.float32)
    rad = np.array(radii, dtype=np.float32)
    top = mesh.add_v(*(_xf(np.array([0.0, 1.0, 0.0]) * rad, rot, cen)))
    bot = mesh.add_v(*(_xf(np.array([0.0, -1.0, 0.0]) * rad, rot, cen)))
    ring_idx: list[list[int]] = []
    for j in range(rings):
        th = math.pi * (j + 1) / (rings + 1)
        ry, rr = math.cos(th), math.sin(th)
        row = []
        for k in range(sides):
            ph = 2.0 * math.pi * k / sides + 0.35 * j
            p = np.array([rr * math.cos(ph), ry, rr * math.sin(ph)]) * rad
            row.append(mesh.add_v(*(_xf(p, rot, cen))))
        ring_idx.append(row)
    for k in range(sides):
        kn = (k + 1) % sides
        mesh.add_tri(
            top, ring_idx[0][kn], ring_idx[0][k], _shade(color, 1.08),
            emissive=emissive, rim=rim, bias=bias,
        )
        for j in range(rings - 1):
            col = _shade(color, 1.04 - shade * (j + 1) / rings + (0.04 if k % 2 else -0.02))
            mesh.add_quad(
                ring_idx[j][k], ring_idx[j][kn], ring_idx[j + 1][kn], ring_idx[j + 1][k],
                col, emissive=emissive, rim=rim, bias=bias,
            )
        mesh.add_tri(
            bot, ring_idx[-1][k], ring_idx[-1][kn], _shade(color, 1.0 - shade),
            emissive=emissive, rim=rim, bias=bias,
        )


def add_tapered_prism(  # pylint: disable=too-many-arguments,too-many-positional-arguments,too-many-locals
    mesh: LowPolyMesh,
    p0: np.ndarray,
    p1: np.ndarray,
    r0: float,
    r1: float,
    color: tuple[int, int, int],
    *,
    sides: int = 5,
    color_bottom: tuple[int, int, int] | None = None,
    rim: float = 0.22,
    bias: float = 0.0,
) -> None:
    """Append a tapered low-poly tube segment between p0 and p1 (supports bi-coloring)."""
    axis = p1 - p0
    length = float(np.linalg.norm(axis))
    if length < 1e-6:
        return
    fwd = axis / length
    ref = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    if abs(float(np.dot(fwd, ref))) > 0.92:
        ref = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    right = _unit(np.cross(ref, fwd))
    up = _unit(np.cross(fwd, right))

    ring0: list[int] = []
    ring1: list[int] = []
    angles: list[float] = []
    for k in range(sides):
        ang = 2.0 * math.pi * k / sides
        angles.append(ang)
        d = right * math.cos(ang) + up * math.sin(ang)
        ring0.append(mesh.add_v(*(p0 + d * r0)))
        ring1.append(mesh.add_v(*(p1 + d * r1)))

    for k in range(sides):
        kn = (k + 1) % sides
        mid_ang = 0.5 * (angles[k] + angles[kn])
        is_ventral = math.sin(mid_ang) < -0.05
        col = color_bottom if (color_bottom is not None and is_ventral) else color
        mesh.add_quad(
            ring0[k], ring0[kn], ring1[kn], ring1[k],
            _shade(col, 1.04 if not is_ventral else 0.96),
            rim=rim, bias=bias,
        )


def add_leaf_blade(  # pylint: disable=too-many-arguments,too-many-positional-arguments,too-many-locals
    mesh: LowPolyMesh,
    base: np.ndarray,
    direction: np.ndarray,
    length: float,
    width: float,
    droop: float,
    color: tuple[int, int, int],
    *,
    segments: int = 3,
    rim: float = 0.25,
) -> None:
    """Append an arched multi-segment sedge/fern/skunk-cabbage blade."""
    fwd = _unit(direction)
    ref = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    if abs(float(np.dot(fwd, ref))) > 0.92:
        ref = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    side = _unit(np.cross(fwd, ref))

    prev_l = -1
    prev_r = -1
    for i in range(segments + 1):
        u = i / float(segments)
        w = width * math.sin(math.pi * (0.12 + 0.85 * u)) * (1.0 - 0.72 * u)
        pt = base + fwd * (length * u) + np.array([0.0, -droop * (u * u), 0.0], dtype=np.float32)
        if i == segments:
            tip = mesh.add_v(*pt)
            mesh.add_tri(prev_l, prev_r, tip, _shade(color, 1.12), rim=rim)
        else:
            vi_l = mesh.add_v(*(pt - side * w))
            vi_r = mesh.add_v(*(pt + side * w))
            if i > 0:
                mesh.add_quad(
                    prev_l, prev_r, vi_r, vi_l, _shade(color, 0.90 + 0.20 * u), rim=rim
                )
            prev_l, prev_r = vi_l, vi_r


# ---------------------------------------------------------------------------
# Realistic 3-State Locomotion + Owl Shadow Escape Simulation
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class MousePose:  # pylint: disable=too-many-instance-attributes
    """Complete articulated pose & locomotion state for Zapus trinotatus on a single frame."""

    pos: np.ndarray          # (3,) world position of pelvis/ground anchor
    yaw: float               # Heading angle (radians, 0 -> +Z)
    body_pitch: float        # Forward/upward pitch
    hop_height: float        # Vertical height above ground (strictly 0.0 during trot/freeze!)
    hop_phase: float         # [0..1] phase inside obstacle hop or escape bound stride
    crouch: float            # [0..1] hind-leg crouch anticipation right before obstacle hop
    trot_phase: float        # Continuous alternating scurry limb cycle (radians)
    body_sway: float         # Horizontal serpentine scurry body undulation
    upright: float           # [0..1] 0=low scurry/escape, 1=sitting upright foraging/alert
    sleep_curl: float        # [0..1] 1=curled asleep in underground moss burrow
    breath: float            # [-1..1] 1x bass-synced breathing expansion
    ear_twitch: float        # [-1..1] 2x transient-driven ear flick
    whisker_quiver: float    # [-1..1] 2x high-flux nose/whisker quiver
    nibble_phase: float      # Rapid forepaw/jaw nibbling cycle when foraging
    tail_sway: float         # [-1..1] trailing wave or aerial counterbalance
    gait_state: str          # trot, freeze, obstacle_hop, foraging, sleep, escape_sprint
    speed: float             # Instantaneous horizontal travel speed (units/sec)
    food_kind: str           # Held food type in macro foraging shots
    environment: str         # Active biome
    owl_pos: np.ndarray      # (3,) gliding owl position during owl_escape (else off-stage)
    owl_wing_phase: float    # Wingbeat angle for gliding owl silhouette
    beat_1x: float
    beat_2x: float
    bass_rms: float
    high_flux: float


# Exploration gait cycle (9.65s total):
#   ~67% trot (horizontal scurry, zero bounce)
#   ~24% alert freeze / settled landing pause (>= 0.8s after hop)
#   ~9%  single deliberate obstacle hop (0.18s crouch + 0.62s ballistic arc)
_EXPLORE_CYCLE_SEC: float = 9.65


def _eval_explore_gait(  # pylint: disable=too-many-return-statements
    t_local: float,
) -> tuple[str, float, float, float, float]:
    """Evaluate 3-state exploration gait at ``t_local`` seconds.

    Returns ``(gait_state, speed, hop_height, hop_phase, crouch)``.
    """
    u = t_local % _EXPLORE_CYCLE_SEC
    if u < 3.20:
        return "trot", NORMAL_TRAVEL_SPEED, 0.0, 0.0, 0.0
    if u < 4.55:
        return "freeze", 0.0, 0.0, 0.0, 0.0
    if u < 6.65:
        return "trot", NORMAL_TRAVEL_SPEED, 0.0, 0.0, 0.0
    if u < 6.83:
        # Brief hind-leg crouch anticipation before leaping over branch/stepping stone
        c_u = (u - 6.65) / 0.18
        return "obstacle_hop", 0.15, 0.0, 0.0, _smoothstep(0.0, 1.0, c_u)
    if u < 6.83 + OBSTACLE_HOP_DURATION_SEC:
        # Single ballistic parabolic arc (0.62s) over obstacle
        h_u = (u - 6.83) / OBSTACLE_HOP_DURATION_SEC
        arc = math.sin(math.pi * h_u)
        return "obstacle_hop", NORMAL_TRAVEL_SPEED * 1.45, 0.50 * arc, h_u, 0.0
    if u < 6.83 + OBSTACLE_HOP_DURATION_SEC + MIN_LANDING_PAUSE_SEC:
        # Clear >= 0.8s settled landing pause before moving again
        return "freeze", 0.0, 0.0, 0.0, 0.0
    return "trot", NORMAL_TRAVEL_SPEED, 0.0, 0.0, 0.0


def simulate_mouse_locomotion(  # pylint: disable=too-many-locals,too-many-statements,too-many-branches
    audio: PacificMeadowAudioData,
    shots: tuple[ShotWindow, ...],
) -> tuple[list[MousePose], list[tuple[float, float]]]:
    """Deterministically integrate mouse trajectory, 3-state gait, obstacles & owl escape.

    Returns ``(poses, obstacle_xz_list)`` where ``obstacle_xz_list`` holds the exact ground
    coordinates of fallen branches / stepping stones placed beneath each single obstacle hop.
    """
    n_frames = audio.total_frames
    dt = 1.0 / float(max(1, audio.fps))
    poses: list[MousePose] = []
    obstacles: list[tuple[float, float]] = []

    # Integrated world-space position for normal meadow exploration & escape sprint
    exp_x, exp_z = -0.35, 1.25
    exp_trot_phase = 0.0
    exp_time_acc = 0.0
    prev_was_hop = False

    esc_x, esc_z = 0.0, 2.0
    esc_stride_phase = 0.0
    esc_t_acc = 0.0

    for f in range(n_frames):
        bar_f = float(audio.bar_float[f])
        b1 = float(audio.beat_1x[f])
        b2 = float(audio.beat_2x[f])
        bass = float(audio.bass_rms[f])
        hi = float(audio.high_flux[f])
        shot = shot_for_bar(shots, bar_f)

        ear_tw = math.sin(2.0 * math.pi * b2) * (0.25 + 0.75 * hi)
        wh_q = math.sin(2.0 * math.pi * b2 * 1.5 + 0.7) * (0.30 + 0.70 * hi)
        breath = math.sin(2.0 * math.pi * b1 * 0.5) * (0.55 + 0.45 * bass)
        owl_off = np.array([0.0, 20.0, -40.0], dtype=np.float32)

        if shot.environment == "moss_burrow":
            wake = _smoothstep(62.8, 64.9, bar_f)
            curl = 1.0 - 0.65 * wake
            poses.append(
                MousePose(
                    pos=np.array([0.0, 0.08, 1.05], dtype=np.float32),
                    yaw=0.45 + 0.25 * wake,
                    body_pitch=0.0,
                    hop_height=0.0,
                    hop_phase=0.0,
                    crouch=0.0,
                    trot_phase=0.0,
                    body_sway=0.0,
                    upright=0.18 * wake,
                    sleep_curl=curl,
                    breath=breath,
                    ear_twitch=ear_tw * (0.15 + 0.85 * wake),
                    whisker_quiver=wh_q * (0.20 + 0.80 * wake),
                    nibble_phase=0.0,
                    tail_sway=0.15 * math.sin(b1 * math.pi),
                    gait_state="sleep",
                    speed=0.0,
                    food_kind="none",
                    environment="moss_burrow",
                    owl_pos=owl_off,
                    owl_wing_phase=0.0,
                    beat_1x=b1,
                    beat_2x=b2,
                    bass_rms=bass,
                    high_flux=hi,
                )
            )
            continue

        if shot.environment == "foraging_macro":
            poses.append(
                MousePose(
                    pos=np.array([0.0, 0.04, 2.25], dtype=np.float32),
                    yaw=2.72 + 0.14 * math.sin(b1 * 0.35),
                    body_pitch=0.0,
                    hop_height=0.0,
                    hop_phase=0.0,
                    crouch=0.0,
                    trot_phase=0.0,
                    body_sway=0.0,
                    upright=1.0,
                    sleep_curl=0.0,
                    breath=breath,
                    ear_twitch=ear_tw,
                    whisker_quiver=wh_q,
                    nibble_phase=2.0 * math.pi * b2,
                    tail_sway=math.sin(b1 * math.pi * 0.5) * (0.4 + 0.6 * bass),
                    gait_state="foraging",
                    speed=0.0,
                    food_kind=shot.food_kind,
                    environment="foraging_macro",
                    owl_pos=owl_off,
                    owl_wing_phase=0.0,
                    beat_1x=b1,
                    beat_2x=b2,
                    bass_rms=bass,
                    high_flux=hi,
                )
            )
            continue

        if shot.environment == "owl_escape":
            # High-speed low-arc bounding sprint (~3.8x normal travel speed)
            esc_t_acc += dt
            u_esc = _smoothstep(65.0, 66.2, bar_f)
            u_dive = _smoothstep(83.2, 85.0, bar_f)
            speed = ESCAPE_TRAVEL_SPEED * (0.55 + 0.45 * u_esc) * (1.0 - 0.55 * u_dive)

            # Evasive serpentine weave across wet meadow corridor
            vx = 0.85 * math.cos(esc_t_acc * 1.15)
            vz = max(0.8, math.sqrt(max(0.2, speed * speed - vx * vx)))
            esc_x = float(np.clip(esc_x + vx * dt, -1.35, 1.35))
            esc_z += vz * dt
            yaw = math.atan2(vx, vz)

            # Fast athletic low-arc bounding strides (low height <= 0.25, rapid cycle)
            esc_stride_phase += dt * 3.85
            stride_u = esc_stride_phase % 1.0
            low_arc = math.sin(math.pi * stride_u)
            hop_h = 0.24 * low_arc * (1.0 - 0.85 * u_dive)
            pitch = 0.22 * math.cos(math.pi * stride_u) - 0.14

            # Gliding dark owl high overhead while its sweeping shadow races behind/beside mouse
            owl_sweep_x = esc_x + 0.95 * math.sin(esc_t_acc * 0.68)
            owl_y = 3.85 + 0.45 * math.cos(esc_t_acc * 0.52) + 1.8 * u_dive
            owl_z = esc_z - 1.45 + 0.55 * math.sin(esc_t_acc * 0.50)
            owl_pos = np.array([owl_sweep_x, owl_y, owl_z], dtype=np.float32)

            poses.append(
                MousePose(
                    pos=np.array([esc_x, 0.04, esc_z], dtype=np.float32),
                    yaw=yaw,
                    body_pitch=pitch,
                    hop_height=hop_h,
                    hop_phase=stride_u,
                    crouch=0.0,
                    trot_phase=esc_stride_phase * 2.0 * math.pi,
                    body_sway=0.06 * math.sin(esc_stride_phase * 2.0 * math.pi),
                    upright=0.0,
                    sleep_curl=0.0,
                    breath=breath,
                    ear_twitch=ear_tw,
                    whisker_quiver=wh_q,
                    nibble_phase=0.0,
                    tail_sway=0.45 * math.sin(esc_stride_phase * math.pi * 2.0),
                    gait_state="escape_sprint",
                    speed=speed,
                    food_kind="none",
                    environment="owl_escape",
                    owl_pos=owl_pos,
                    owl_wing_phase=esc_t_acc * 3.2,
                    beat_1x=b1,
                    beat_2x=b2,
                    bass_rms=bass,
                    high_flux=hi,
                )
            )
            continue

        # Normal exploration in wet_meadow (Bars 1-48) & twilight_woodland (Bars 85-96)
        exp_time_acc += dt
        is_outro = shot.environment == "twilight_woodland"
        if is_outro and bar_f >= 91.0:
            gait, spd, hop_h, hop_p, crouch = "freeze", 0.0, 0.0, 0.0, 0.0
        else:
            gait, spd, hop_h, hop_p, crouch = _eval_explore_gait(exp_time_acc)
            if is_outro:
                # Gentler pace at twilight after diving into underbrush
                spd *= 0.72

        # Smooth natural looping meadow path (stays framed cleanly in view)
        path_ang = exp_time_acc * 0.24
        tx = 0.85 * math.sin(path_ang)
        tz = 2.65 + 0.75 * math.sin(path_ang * 0.7 + 0.5)
        dx, dz = tx - exp_x, tz - exp_z
        dist = math.hypot(dx, dz)
        if spd > 1e-4 and dist > 1e-4:
            step_d = min(dist, spd * dt)
            exp_x += (dx / dist) * step_d
            exp_z += (dz / dist) * step_d
        yaw = math.atan2(dx, dz) if dist > 1e-3 else 0.0

        # Record obstacle coordinate at the midpoint of each single obstacle hop
        if gait == "obstacle_hop" and hop_p > 0.05 and not prev_was_hop:
            obs_x = exp_x + math.sin(yaw) * 0.28
            obs_z = exp_z + math.cos(yaw) * 0.28
            far_enough = (
                not obstacles
                or math.hypot(obs_x - obstacles[-1][0], obs_z - obstacles[-1][1]) > 0.5
            )
            if far_enough:
                obstacles.append((obs_x, obs_z))
            prev_was_hop = True
        elif gait != "obstacle_hop":
            prev_was_hop = False

        if gait == "trot":
            exp_trot_phase += dt * 15.5 * (spd / max(0.2, NORMAL_TRAVEL_SPEED))
        body_sway = 0.14 * math.sin(exp_trot_phase) if gait == "trot" else 0.0
        upright_v = 0.62 if gait == "freeze" else 0.0
        pitch = 0.34 * math.cos(math.pi * hop_p) if hop_h > 0.01 else (-0.18 * crouch)

        poses.append(
            MousePose(
                pos=np.array([exp_x, 0.04, exp_z], dtype=np.float32),
                yaw=yaw,
                body_pitch=pitch,
                hop_height=hop_h,
                hop_phase=hop_p,
                crouch=crouch,
                trot_phase=exp_trot_phase,
                body_sway=body_sway,
                upright=upright_v,
                sleep_curl=0.0,
                breath=breath,
                ear_twitch=ear_tw,
                whisker_quiver=wh_q,
                nibble_phase=0.0,
                tail_sway=(
                    0.55 * math.sin(exp_trot_phase * 0.5)
                    if gait == "trot"
                    else 0.22 * math.sin(b1 * math.pi)
                ),
                gait_state=gait,
                speed=spd,
                food_kind="none",
                environment=shot.environment,
                owl_pos=owl_off,
                owl_wing_phase=0.0,
                beat_1x=b1,
                beat_2x=b2,
                bass_rms=bass,
                high_flux=hi,
            )
        )

    return poses, obstacles


# ---------------------------------------------------------------------------
# Articulated Pacific Jumping Mouse (Zapus trinotatus) Mesh Builder
# ---------------------------------------------------------------------------


def build_jumping_mouse_mesh(  # pylint: disable=too-many-locals,too-many-statements,too-many-branches
    pose: MousePose,
) -> LowPolyMesh:
    """Build articulated low-poly Pacific Jumping Mouse (Zapus trinotatus).

    Supports low horizontal trot/scurry, alert freeze, crouched obstacle-hop arcs,
    upright foraging with held food, curled burrow sleep, and stretched escape sprints.
    """
    mesh = LowPolyMesh()
    root_pos = pose.pos + np.array([0.0, pose.hop_height, 0.0], dtype=np.float32)
    root_rot = rot_y(pose.yaw + pose.body_sway * 0.35)

    curl = float(np.clip(pose.sleep_curl, 0.0, 1.0))
    up_amt = float(np.clip(pose.upright, 0.0, 1.0)) * (1.0 - curl)
    is_escape = pose.gait_state == "escape_sprint"
    is_trot = pose.gait_state == "trot"
    breath_scale = 1.0 + 0.065 * pose.breath * (0.4 + 0.6 * curl)

    # Torso posture: low & sleek in trot/escape, crouched before hop, upright in freeze/foraging
    torso_pitch = pose.body_pitch - 0.72 * up_amt + 0.25 * curl + (0.08 if is_escape else 0.0)
    torso_rot = root_rot @ rot_x(torso_pitch)
    base_y = _lerp(0.165, 0.29, up_amt) * (1.0 - 0.32 * curl) - 0.045 * pose.crouch
    torso_c = root_pos + np.array([0.0, max(0.11, base_y), 0.0], dtype=np.float32)

    def _to_world(local_p: np.ndarray, rot_m: np.ndarray = torso_rot) -> np.ndarray:
        return torso_c + (rot_m @ local_p.astype(np.float32))

    # 1) Tri-toned body: white belly + yellowish-orange lateral flanks + olive-brown dorsal
    stretch = 1.14 if is_escape else 1.0
    body_len = 0.27 * (1.0 - 0.16 * curl) * stretch
    body_w = 0.142 * breath_scale * (0.92 if is_escape else 1.0)
    body_h = 0.130 * breath_scale * (0.90 if is_escape else 1.0)

    add_ellipsoid(
        mesh,
        tuple(_to_world(np.array([0.0, -0.025, 0.02]))),
        (body_w * 0.92, body_h * 0.84, body_len * 0.95),
        COL_BELLY,
        rot=torso_rot, rings=3, sides=8, shade=0.14, rim=0.20,
    )
    for side_s in (-1.0, 1.0):
        flank_c = _to_world(np.array([side_s * body_w * 0.42, 0.012, 0.01]))
        add_ellipsoid(
            mesh, tuple(flank_c),
            (body_w * 0.66, body_h * 0.72, body_len * 0.96),
            COL_FLANK, rot=torso_rot, rings=3, sides=8, shade=0.18, rim=0.28, bias=0.01,
        )
    add_ellipsoid(
        mesh,
        tuple(_to_world(np.array([0.0, body_h * 0.42, -0.01]))),
        (body_w * 0.78, body_h * 0.68, body_len * 1.02),
        COL_DORSAL, rot=torso_rot, rings=3, sides=8, shade=0.22, rim=0.30, bias=0.02,
    )
    add_ellipsoid(
        mesh,
        tuple(_to_world(np.array([0.0, 0.01, -body_len * 0.62]))),
        (body_w * 0.88, body_h * 0.86, 0.16),
        COL_DORSAL_DARK, rot=torso_rot, rings=2, sides=8, shade=0.20, rim=0.26,
    )

    # 2) Head, tapered snout, rounded ears, eyes, twitching nose & whiskers
    scan_yaw = 0.24 * math.sin(pose.beat_1x * 0.8) if pose.gait_state == "freeze" else 0.0
    head_yaw = 0.82 * curl + 0.12 * math.sin(pose.nibble_phase * 0.5) * up_amt + scan_yaw
    head_pitch = 0.54 * up_amt + 0.32 * curl - 0.18 * pose.body_pitch
    head_rot = torso_rot @ rot_y(head_yaw) @ rot_x(head_pitch)
    head_local = np.array([0.09 * curl, 0.052 + 0.02 * up_amt, body_len * 0.92], dtype=np.float32)
    head_c = _to_world(head_local)

    add_ellipsoid(
        mesh, tuple(head_c), (0.095, 0.088, 0.115), COL_DORSAL,
        rot=head_rot, rings=3, sides=8, shade=0.18, rim=0.30, bias=0.03,
    )
    for side_s in (-1.0, 1.0):
        cheek_p = head_c + head_rot @ np.array([side_s * 0.052, -0.018, 0.038], dtype=np.float32)
        add_ellipsoid(
            mesh, tuple(cheek_p), (0.056, 0.052, 0.072), COL_FLANK_SOFT,
            rot=head_rot, rings=2, sides=6, bias=0.03,
        )
    snout_base = head_c + head_rot @ np.array([0.0, -0.012, 0.085], dtype=np.float32)
    snout_tip = head_c + head_rot @ np.array(
        [0.008 * pose.whisker_quiver, -0.024 + 0.010 * pose.whisker_quiver, 0.215],
        dtype=np.float32,
    )
    add_tapered_prism(
        mesh, snout_base, snout_tip, 0.068, 0.024, COL_FLANK_SOFT,
        sides=6, color_bottom=COL_BELLY, rim=0.25, bias=0.04,
    )
    add_ellipsoid(
        mesh, tuple(snout_tip), (0.024, 0.020, 0.024), COL_NOSE,
        rot=head_rot, rings=2, sides=6, bias=0.05,
    )

    eye_h = 0.024 * (1.0 - 0.72 * curl) + 0.005
    for side_s in (-1.0, 1.0):
        eye_p = head_c + head_rot @ np.array([side_s * 0.076, 0.026, 0.058], dtype=np.float32)
        add_ellipsoid(
            mesh, tuple(eye_p), (0.020, eye_h, 0.024), COL_EYE,
            rot=head_rot, rings=2, sides=6, rim=0.05, bias=0.06,
        )
        if curl < 0.65:
            glint_p = eye_p + head_rot @ np.array(
                [side_s * 0.009, 0.009, 0.015], dtype=np.float32
            )
            add_ellipsoid(
                mesh, tuple(glint_p), (0.006, 0.006, 0.006), (225, 228, 224),
                rot=head_rot, rings=1, sides=4, emissive=True, bias=0.08,
            )

    for side_s in (-1.0, 1.0):
        flick = (0.24 * pose.ear_twitch * side_s) * (1.0 - 0.85 * curl)
        ear_back = -0.35 if is_escape else (-0.22 - 0.4 * curl)
        ear_rot = head_rot @ rot_z(-side_s * (0.36 + 0.25 * curl) + flick) @ rot_x(ear_back)
        ear_p = head_c + head_rot @ np.array([side_s * 0.076, 0.078, -0.025], dtype=np.float32)
        add_ellipsoid(
            mesh, tuple(ear_p), (0.052, 0.064, 0.018), COL_EAR_OUT,
            rot=ear_rot, rings=2, sides=8, rim=0.35, bias=0.04,
        )
        ear_in = ear_p + ear_rot @ np.array([0.0, 0.0, 0.011], dtype=np.float32)
        add_ellipsoid(
            mesh, tuple(ear_in), (0.036, 0.046, 0.010), COL_EAR_IN,
            rot=ear_rot, rings=2, sides=6, rim=0.20, bias=0.05,
        )

    whisker_col = (212, 206, 194)
    for side_s in (-1.0, 1.0):
        for w_idx in range(3):
            w_base = head_c + head_rot @ np.array(
                [side_s * 0.032, -0.018 + (w_idx - 1) * 0.010, 0.165], dtype=np.float32
            )
            quiv = 0.032 * pose.whisker_quiver * (1.0 - 0.8 * curl)
            w_dir = np.array(
                [
                    side_s * (0.145 + 0.02 * w_idx),
                    (w_idx - 1) * 0.036 + quiv,
                    0.025 - 0.018 * w_idx,
                ],
                dtype=np.float32,
            )
            w_tip = w_base + head_rot @ w_dir
            add_tapered_prism(mesh, w_base, w_tip, 0.0045, 0.0020, whisker_col, sides=3, bias=0.06)

    # 3) Forepaws: alternating scurry in trot, forward reach in escape, holding food in foraging
    nibble_bob = 0.022 * math.sin(pose.nibble_phase) * up_amt
    for side_s in (-1.0, 1.0):
        sh_p = _to_world(np.array([side_s * 0.088, -0.042, body_len * 0.52]))
        if pose.gait_state == "foraging":
            elbow_p = _to_world(np.array([side_s * 0.095, -0.055, body_len * 0.82]))
            paw_p = head_c + head_rot @ np.array(
                [side_s * 0.034, -0.072 + nibble_bob, 0.185], dtype=np.float32
            )
        elif curl > 0.45:
            elbow_p = _to_world(np.array([side_s * 0.085, -0.09, body_len * 0.62]))
            paw_p = _to_world(np.array([side_s * 0.045, -0.10, body_len * 0.85]))
        elif is_trot:
            # Rapid alternating scurry strides touching mossy ground
            ph = pose.trot_phase + (0.0 if side_s > 0 else math.pi)
            stride_z = 0.095 * math.sin(ph)
            lift_y = max(0.0, math.cos(ph)) * 0.032
            elbow_p = _to_world(
                np.array([side_s * 0.088, -0.095 + lift_y * 0.5, body_len * 0.55])
            )
            paw_p = root_pos + root_rot @ np.array(
                [side_s * 0.080, 0.025 + lift_y, 0.21 + stride_z], dtype=np.float32
            )
        elif up_amt > 0.35:
            # Alert freeze paws tucked softly against white chest
            elbow_p = _to_world(np.array([side_s * 0.090, -0.062, body_len * 0.66]))
            paw_p = _to_world(np.array([side_s * 0.056, -0.085, body_len * 0.84]))
        else:
            # Obstacle hop or fast low-arc escape reach
            reach = 0.10 * math.sin(math.pi * pose.hop_phase)
            elbow_p = _to_world(np.array([side_s * 0.085, -0.10 + reach * 0.3, body_len * 0.60]))
            paw_p = _to_world(
                np.array([side_s * 0.072, -0.145 + reach * 0.4, body_len * 0.82 + reach])
            )
        add_tapered_prism(mesh, sh_p, elbow_p, 0.030, 0.021, COL_FLANK_SOFT, sides=5, bias=0.02)
        add_tapered_prism(mesh, elbow_p, paw_p, 0.021, 0.015, COL_PAW, sides=5, bias=0.03)
        add_ellipsoid(
            mesh, tuple(paw_p), (0.022, 0.015, 0.028), COL_PAW,
            rot=torso_rot, rings=1, sides=5, bias=0.04,
        )

    # 4) Elongated hind legs, ankles & long hind feet
    hop_ext = (
        math.sin(math.pi * float(np.clip(pose.hop_phase, 0.0, 1.0)))
        * (1.0 - up_amt)
        * (1.0 - curl)
    )
    for side_s in (-1.0, 1.0):
        hip_p = _to_world(np.array([side_s * 0.115, -0.02, -body_len * 0.46]))
        if curl > 0.5:
            knee_p = _to_world(np.array([side_s * 0.14, -0.07, -body_len * 0.15]))
            ankle_p = root_pos + root_rot @ np.array([side_s * 0.12, 0.04, -0.12], dtype=np.float32)
            toe_p = root_pos + root_rot @ np.array([side_s * 0.10, 0.03, 0.08], dtype=np.float32)
        elif is_trot:
            # Alternating scurry hind legs (anti-phase to forepaws)
            ph = pose.trot_phase + (math.pi if side_s > 0 else 0.0)
            sz = 0.105 * math.sin(ph)
            ly = max(0.0, math.cos(ph)) * 0.038
            knee_p = _to_world(
                np.array([side_s * 0.138, -0.070 + ly * 0.4, -body_len * 0.12 + sz * 0.4])
            )
            ankle_p = root_pos + root_rot @ np.array(
                [side_s * 0.128, 0.042 + ly, -0.22 + sz * 0.85], dtype=np.float32
            )
            toe_p = root_pos + root_rot @ np.array(
                [side_s * 0.122, 0.022 + ly * 0.7, 0.01 + sz], dtype=np.float32
            )
        else:
            # Coiled crouch, obstacle-hop thrust, escape full extension, or upright tripod base
            ext = hop_ext * (1.35 if is_escape else 1.0)
            knee_p = _to_world(
                np.array(
                    [
                        side_s * (0.145 + 0.02 * up_amt),
                        -0.080 - 0.035 * ext + 0.035 * pose.crouch,
                        -body_len * 0.14 - 0.12 * ext + 0.06 * pose.crouch,
                    ]
                )
            )
            ankle_y = 0.04 + 0.02 * ext
            ankle_z = -0.24 - 0.18 * ext + 0.08 * up_amt
            ankle_p = root_pos + root_rot @ np.array(
                [side_s * 0.135, ankle_y, ankle_z], dtype=np.float32
            )
            toe_y = 0.02 + 0.05 * ext
            toe_z = ankle_z + 0.25 * (1.0 - 0.22 * ext)
            toe_p = root_pos + root_rot @ np.array(
                [side_s * (0.125 + 0.02 * up_amt), toe_y, toe_z], dtype=np.float32
            )

        add_tapered_prism(mesh, hip_p, knee_p, 0.066, 0.040, COL_FLANK, sides=6, bias=0.02)
        add_tapered_prism(mesh, knee_p, ankle_p, 0.035, 0.020, COL_FLANK_SOFT, sides=5, bias=0.02)
        add_tapered_prism(mesh, ankle_p, toe_p, 0.022, 0.016, COL_PAW, sides=5, bias=0.03)
        add_ellipsoid(
            mesh, tuple(toe_p), (0.026, 0.014, 0.042), COL_PAW,
            rot=root_rot, rings=1, sides=5, bias=0.04,
        )

    # 5) Segmented extra-long bi-colored tail (~1.5x head-body length = TAIL_LEN)
    tail_base = _to_world(np.array([0.0, -0.01, -body_len * 0.96]))
    pts: list[np.ndarray] = [tail_base]
    seg_len = TAIL_LEN / float(TAIL_SEGMENTS)

    for s_idx in range(1, TAIL_SEGMENTS + 1):
        u = s_idx / float(TAIL_SEGMENTS)
        if curl > 0.35:
            ang = -math.pi * 0.65 + u * (math.pi * 1.72)
            rad_c = _lerp(0.24, 0.31, math.sin(math.pi * u)) * (0.92 + 0.08 * breath_scale)
            local_t = np.array(
                [
                    math.sin(ang) * rad_c,
                    0.045 + 0.025 * math.sin(u * math.pi),
                    math.cos(ang) * rad_c,
                ],
                dtype=np.float32,
            )
            curl_pt = root_pos + root_rot @ local_t
            open_pt = tail_base + root_rot @ np.array(
                [0.14 * math.sin(u * 2.6) * pose.tail_sway, -0.08 * u, -u * TAIL_LEN],
                dtype=np.float32,
            )
            pt = open_pt * (1.0 - curl) + curl_pt * curl
        elif is_escape:
            # Aerodynamic extended tail streaming behind during high-speed sprint
            wave_x = 0.14 * math.sin(u * 3.8 - pose.trot_phase * 0.45) * u
            arc_y = 0.12 * math.sin(u * math.pi) - 0.03 * u
            pt = tail_base + root_rot @ np.array(
                [wave_x, arc_y, -u * TAIL_LEN], dtype=np.float32
            )
            pt[1] = max(float(pose.pos[1]) + 0.04, float(pt[1]))
        elif is_trot:
            # Ground-skimming trailing tail wave with horizontal undulation
            wave_x = 0.22 * math.sin(u * 3.2 - pose.trot_phase * 0.35) * u
            pt = root_pos + root_rot @ np.array(
                [wave_x, 0.04 + 0.07 * (1.0 - u) ** 2, -0.26 - u * TAIL_LEN * 0.94],
                dtype=np.float32,
            )
        elif up_amt > 0.35:
            sway = (0.16 * pose.tail_sway + 0.06 * math.sin(pose.beat_2x * math.pi)) * (u * u)
            pt = root_pos + root_rot @ np.array(
                [
                    sway + 0.22 * math.sin(u * 1.9),
                    0.03 + 0.09 * (1.0 - u) ** 2,
                    -0.22 - u * (TAIL_LEN * 0.92),
                ],
                dtype=np.float32,
            )
        else:
            # Single deliberate obstacle-hop aerial counterbalance curve
            arc_y = 0.24 * math.sin(u * math.pi * 0.95) * (0.4 + 0.9 * hop_ext) - 0.06 * u
            sway_x = 0.20 * pose.tail_sway * u
            pt = tail_base + root_rot @ np.array(
                [sway_x, arc_y, -u * TAIL_LEN * 0.96], dtype=np.float32
            )
            pt[1] = max(float(pose.pos[1]) + 0.025, float(pt[1]))
        pts.append(pt)

    norm_pts: list[np.ndarray] = [pts[0]]
    for s_idx in range(1, len(pts)):
        step_v = pts[s_idx] - norm_pts[-1]
        d = float(np.linalg.norm(step_v))
        if d > 1e-6:
            norm_pts.append(norm_pts[-1] + (step_v / d) * seg_len)
        else:
            norm_pts.append(
                norm_pts[-1] + root_rot @ np.array([0.0, 0.0, -seg_len], dtype=np.float32)
            )

    for s_idx in range(TAIL_SEGMENTS):
        u0 = s_idx / float(TAIL_SEGMENTS)
        u1 = (s_idx + 1) / float(TAIL_SEGMENTS)
        r0 = _lerp(0.028, 0.007, u0)
        r1 = _lerp(0.028, 0.007, u1)
        add_tapered_prism(
            mesh, norm_pts[s_idx], norm_pts[s_idx + 1], r0, r1, COL_TAIL_TOP,
            sides=5, color_bottom=COL_TAIL_BOT, rim=0.22, bias=0.01,
        )

    # 6) Held food item during foraging close-up cutaways
    if pose.gait_state == "foraging" and pose.food_kind != "none":
        food_anchor = head_c + head_rot @ np.array(
            [0.0, -0.068 + nibble_bob, 0.215], dtype=np.float32
        )
        _add_held_food(mesh, food_anchor, head_rot, pose.food_kind, pose.beat_2x)

    return mesh


def _add_held_food(  # pylint: disable=too-many-locals
    mesh: LowPolyMesh,
    anchor: np.ndarray,
    head_rot: np.ndarray,
    food_kind: str,
    beat_2x: float,
) -> None:
    """Append the single food item held & nibbled by the upright jumping mouse."""
    wiggle = 0.08 * math.sin(beat_2x * math.pi)
    if food_kind in ("grass_seeds", "seed_stalks"):
        p_bot = anchor + head_rot @ np.array([-0.14, -0.26, 0.04], dtype=np.float32)
        p_mid = anchor + head_rot @ np.array([0.0, 0.0, 0.0], dtype=np.float32)
        p_top = anchor + head_rot @ np.array([0.16, 0.14 + wiggle, 0.03], dtype=np.float32)
        add_tapered_prism(mesh, p_bot, p_mid, 0.012, 0.009, (98, 146, 72), sides=4, bias=0.05)
        add_tapered_prism(mesh, p_mid, p_top, 0.009, 0.006, (166, 176, 86), sides=4, bias=0.05)
        for k in range(5):
            u = 0.2 + 0.18 * k
            sp = p_mid * (1.0 - u) + p_top * u
            add_ellipsoid(
                mesh, tuple(sp), (0.022, 0.014, 0.030), (218, 192, 96),
                rot=head_rot, rings=1, sides=5, bias=0.07,
            )
    elif food_kind in ("wild_berries", "bog_berries"):
        # One single ripe wild salmonberry (amber-orange drupelet cluster) on a short stem
        berry_col = (224, 118, 48) if food_kind == "wild_berries" else (88, 66, 152)
        stem_bot = anchor + head_rot @ np.array([0.02, -0.09, -0.01], dtype=np.float32)
        add_tapered_prism(mesh, stem_bot, anchor, 0.010, 0.008, (76, 122, 54), sides=4, bias=0.05)
        berry_drupelets = (
            (0.0, 0.010, 0.0),
            (0.024, 0.014, 0.010),
            (-0.024, 0.012, 0.010),
            (0.0, -0.016, 0.014),
            (0.0, 0.032, 0.006),
        )
        for dx, dy, dz in berry_drupelets:
            bp = anchor + head_rot @ np.array([dx, dy, dz], dtype=np.float32)
            add_ellipsoid(
                mesh, tuple(bp), (0.024, 0.022, 0.024), berry_col,
                rot=head_rot, rings=2, sides=6, rim=0.35, bias=0.07,
            )
        tw = anchor + head_rot @ np.array([0.04, 0.042, 0.0], dtype=np.float32)
        tw_dir = head_rot @ np.array([0.65, 0.45, 0.18], dtype=np.float32)
        add_leaf_blade(mesh, tw, tw_dir, 0.095, 0.036, 0.018, (74, 138, 64))
    elif food_kind == "woodland_fungi":
        # One single golden woodland mushroom cap
        stem_bot = anchor + head_rot @ np.array([0.0, -0.09, 0.0], dtype=np.float32)
        add_tapered_prism(mesh, stem_bot, anchor, 0.019, 0.025, (224, 210, 182), sides=5, bias=0.05)
        cap_c = anchor + head_rot @ np.array([0.0, 0.028, 0.0], dtype=np.float32)
        add_ellipsoid(
            mesh, tuple(cap_c), (0.074, 0.035, 0.074), (208, 134, 58),
            rot=head_rot, rings=2, sides=8, rim=0.32, bias=0.07,
        )
    elif food_kind == "log_beetle":
        # One single iridescent emerald-teal woodland beetle held in forepaws
        carapace_c = anchor + head_rot @ np.array(
            [0.0, 0.008 + wiggle * 0.35, 0.01], dtype=np.float32
        )
        add_ellipsoid(
            mesh, tuple(carapace_c), (0.042, 0.028, 0.062), (48, 152, 120),
            rot=head_rot, rings=2, sides=6, rim=0.48, bias=0.07,
        )
        head_b = carapace_c + head_rot @ np.array([0.0, 0.004, 0.058], dtype=np.float32)
        add_ellipsoid(
            mesh, tuple(head_b), (0.024, 0.020, 0.024), (36, 108, 92),
            rot=head_rot, rings=1, sides=5, rim=0.38, bias=0.07,
        )
    else:  # "tender_shoots" / fallback
        # One single crisp green bog shoot with unfurling tip
        p0 = anchor + head_rot @ np.array([-0.06, -0.15, 0.0], dtype=np.float32)
        p1 = anchor + head_rot @ np.array([0.05, 0.10 + wiggle * 0.5, 0.02], dtype=np.float32)
        add_tapered_prism(mesh, p0, p1, 0.017, 0.012, (112, 186, 78), sides=5, bias=0.05)
        add_ellipsoid(
            mesh, tuple(p1), (0.028, 0.028, 0.024), (144, 212, 96),
            rot=head_rot, rings=2, sides=6, rim=0.34, bias=0.07,
        )


def build_gliding_owl_and_shadow(  # pylint: disable=too-many-locals
    owl_pos: np.ndarray,
    wing_phase: float,
    ground_y: float = 0.06,
) -> LowPolyMesh:
    """Build dark gliding owl silhouette overhead + racing shadow on meadow ground."""
    mesh = LowPolyMesh()
    owl_col = (26, 28, 34)
    wing_col = (34, 36, 44)
    shad_col = (18, 34, 24)

    # Streamlined gliding owl torso & rounded head
    add_ellipsoid(mesh, tuple(owl_pos), (0.20, 0.15, 0.44), owl_col, rings=2, sides=6, rim=0.10)
    head_p = owl_pos + np.array([0.0, 0.04, 0.42], dtype=np.float32)
    add_ellipsoid(mesh, tuple(head_p), (0.16, 0.14, 0.16), owl_col, rings=2, sides=6, rim=0.12)

    # Broad outstretched wings with slow silent glide flap
    flap = 0.24 * math.sin(wing_phase)
    for side_s in (-1.0, 1.0):
        w_root = owl_pos + np.array([side_s * 0.14, 0.03, 0.16], dtype=np.float32)
        w_mid = owl_pos + np.array([side_s * 0.88, 0.10 + flap * 0.5, 0.04], dtype=np.float32)
        w_tip = owl_pos + np.array([side_s * 1.62, 0.02 + flap, -0.18], dtype=np.float32)
        w_trail = owl_pos + np.array([side_s * 0.72, 0.02 + flap * 0.4, -0.34], dtype=np.float32)
        w_back = owl_pos + np.array([side_s * 0.12, 0.0, -0.26], dtype=np.float32)
        v_r = mesh.add_v(*w_root)
        v_m = mesh.add_v(*w_mid)
        v_t = mesh.add_v(*w_tip)
        v_tr = mesh.add_v(*w_trail)
        v_b = mesh.add_v(*w_back)
        mesh.add_quad(v_r, v_m, v_tr, v_b, wing_col, rim=0.10)
        mesh.add_tri(v_m, v_t, v_tr, owl_col, rim=0.08)

    # Fanned tail
    t0 = mesh.add_v(*(owl_pos + np.array([0.0, 0.0, -0.34], dtype=np.float32)))
    t1 = mesh.add_v(*(owl_pos + np.array([-0.26, -0.02, -0.78], dtype=np.float32)))
    t2 = mesh.add_v(*(owl_pos + np.array([0.26, -0.02, -0.78], dtype=np.float32)))
    mesh.add_tri(t0, t1, t2, owl_col, rim=0.08)

    # Sweeping dark wing shadow racing along wet meadow ground directly beneath the owl
    sh_c = np.array([float(owl_pos[0]), ground_y, float(owl_pos[2]) + 0.35], dtype=np.float32)
    sc = mesh.add_v(*sh_c)
    s_l = mesh.add_v(*(sh_c + np.array([-1.45, 0.0, -0.18], dtype=np.float32)))
    s_f = mesh.add_v(*(sh_c + np.array([0.0, 0.0, 0.55], dtype=np.float32)))
    s_r = mesh.add_v(*(sh_c + np.array([1.45, 0.0, -0.18], dtype=np.float32)))
    s_b = mesh.add_v(*(sh_c + np.array([0.0, 0.0, -0.68], dtype=np.float32)))
    mesh.add_tri(sc, s_l, s_f, shad_col, emissive=True, bias=0.03)
    mesh.add_tri(sc, s_f, s_r, shad_col, emissive=True, bias=0.03)
    mesh.add_tri(sc, s_r, s_b, shad_col, emissive=True, bias=0.03)
    mesh.add_tri(sc, s_b, s_l, shad_col, emissive=True, bias=0.03)

    return mesh


# ---------------------------------------------------------------------------
# Living Environments (Meadow, Burrow, Seamless Scrolling Escape, Twilight)
# ---------------------------------------------------------------------------


@dataclass
class StaticSceneData:
    """Pre-compiled static world mesh + per-vertex sway weight for 1x beat foliage sway."""

    verts: np.ndarray       # (V, 3) float32
    faces: np.ndarray       # (F, 3) int32
    colors: np.ndarray      # (F, 3) uint8
    emissive: np.ndarray    # (F,) bool
    rim: np.ndarray         # (F,) float32
    bias: np.ndarray        # (F,) float32
    sway_w: np.ndarray      # (V,) float32 [0..1]


def _compile_static(
    mesh: LowPolyMesh, sway_y_floor: float = 0.25, sway_scale: float = 0.35
) -> StaticSceneData:
    d = mesh.compile()
    verts = d["verts"]
    if verts.shape[0] == 0:
        return StaticSceneData(
            verts, d["faces"], d["colors"], d["emissive"], d["rim"], d["bias"],
            np.zeros(0, dtype=np.float32),
        )
    sw = np.clip((verts[:, 1] - sway_y_floor) * sway_scale, 0.0, 1.0).astype(np.float32)
    return StaticSceneData(verts, d["faces"], d["colors"], d["emissive"], d["rim"], d["bias"], sw)


def sway_scene_verts(
    stat: StaticSceneData, beat_1x: float, bass_rms: float, *, z_offset: float = 0.0
) -> np.ndarray:
    """Apply cohesive 1x beat + bass RMS wind sway to elevated foliage & branches."""
    if stat.verts.shape[0] == 0:
        return stat.verts
    v = stat.verts.copy()
    if abs(z_offset) > 1e-6:
        v[:, 2] += np.float32(z_offset)
    amp = 0.055 + 0.095 * float(bass_rms)
    phase = 2.0 * math.pi * (beat_1x * 0.25)
    wave_x = np.sin(phase + v[:, 2] * 0.38 + v[:, 0] * 0.25) * amp * stat.sway_w
    wave_z = np.cos(phase * 0.75 + v[:, 0] * 0.32) * (amp * 0.45) * stat.sway_w
    v[:, 0] += wave_x.astype(np.float32)
    v[:, 2] += wave_z.astype(np.float32)
    return v


def _add_terrain_patch(  # pylint: disable=too-many-arguments,too-many-positional-arguments,too-many-locals
    mesh: LowPolyMesh,
    x_range: tuple[float, float],
    z_range: tuple[float, float],
    nx: int,
    nz: int,
    height_fn,
    color_fn,
) -> None:
    xs = np.linspace(x_range[0], x_range[1], nx)
    zs = np.linspace(z_range[0], z_range[1], nz)
    grid: list[list[int]] = []
    for z_v in zs:
        row = []
        for x_v in xs:
            y_v = float(height_fn(float(x_v), float(z_v)))
            row.append(mesh.add_v(float(x_v), y_v, float(z_v)))
        grid.append(row)
    for iz in range(nz - 1):
        for ix in range(nx - 1):
            xm = 0.5 * (float(xs[ix]) + float(xs[ix + 1]))
            zm = 0.5 * (float(zs[iz]) + float(zs[iz + 1]))
            col = color_fn(xm, zm, ix, iz)
            mesh.add_quad(
                grid[iz][ix], grid[iz][ix + 1], grid[iz + 1][ix + 1], grid[iz + 1][ix],
                col, rim=0.14,
            )


def _add_fern_rosette(
    mesh: LowPolyMesh,
    origin: np.ndarray,
    scale: float,
    color: tuple[int, int, int],
    seed: int,
) -> None:
    rng = np.random.default_rng(seed)
    for k in range(7):
        ang = 2.0 * math.pi * k / 7.0 + float(rng.uniform(-0.2, 0.2))
        elev = float(rng.uniform(0.32, 0.62))
        d = np.array([math.cos(ang), elev, math.sin(ang)], dtype=np.float32)
        add_leaf_blade(
            mesh, origin, d,
            length=scale * float(rng.uniform(0.75, 1.15)),
            width=scale * 0.16,
            droop=scale * 0.42,
            color=_shade(color, float(rng.uniform(0.88, 1.12))),
            segments=3,
        )


def _add_sedge_clump(
    mesh: LowPolyMesh,
    origin: np.ndarray,
    height: float,
    color: tuple[int, int, int],
    seed: int,
) -> None:
    rng = np.random.default_rng(seed)
    for _ in range(6):
        ang = float(rng.uniform(0.0, 2.0 * math.pi))
        lean = float(rng.uniform(0.18, 0.46))
        d = np.array([math.cos(ang) * lean, 1.0, math.sin(ang) * lean], dtype=np.float32)
        jit = np.array(
            [float(rng.uniform(-0.08, 0.08)), 0.0, float(rng.uniform(-0.08, 0.08))],
            dtype=np.float32,
        )
        add_leaf_blade(
            mesh, origin + jit, d,
            length=height * float(rng.uniform(0.75, 1.18)),
            width=0.055,
            droop=height * 0.30,
            color=_shade(color, float(rng.uniform(0.85, 1.14))),
            segments=3,
        )


def _add_skunk_cabbage(mesh: LowPolyMesh, origin: np.ndarray, scale: float, seed: int) -> None:
    """Pacific Northwest yellow-hooded skunk cabbage spathe + broad glossy leaves."""
    rng = np.random.default_rng(seed)
    for k in range(5):
        ang = 2.0 * math.pi * k / 5 + float(rng.uniform(-0.25, 0.25))
        d = np.array([math.cos(ang) * 0.68, 0.72, math.sin(ang) * 0.68], dtype=np.float32)
        add_leaf_blade(
            mesh, origin, d, length=scale * 0.85, width=scale * 0.34,
            droop=scale * 0.28, color=(52, 118, 52), segments=3,
        )
    hood_c = origin + np.array([0.0, scale * 0.36, 0.0], dtype=np.float32)
    add_ellipsoid(
        mesh, tuple(hood_c), (scale * 0.16, scale * 0.30, scale * 0.15), (218, 198, 58),
        rings=2, sides=6, rim=0.35, bias=0.02,
    )


def _add_woodland_tree(
    mesh: LowPolyMesh, base: np.ndarray, height: float, radius: float, seed: int
) -> None:
    rng = np.random.default_rng(seed)
    top_off = np.array(
        [float(rng.uniform(-0.18, 0.18)), height, float(rng.uniform(-0.18, 0.18))],
        dtype=np.float32,
    )
    top = base + top_off
    add_tapered_prism(mesh, base, top, radius, radius * 0.52, (74, 58, 44), sides=6)
    for b_i in range(3):
        u = 0.55 + 0.16 * b_i
        b_start = base * (1.0 - u) + top * u
        ang = float(rng.uniform(0.0, 2.0 * math.pi))
        b_vec = np.array([math.cos(ang) * 1.45, -0.22, math.sin(ang) * 1.45], dtype=np.float32)
        b_end = b_start + b_vec
        add_tapered_prism(mesh, b_start, b_end, radius * 0.32, radius * 0.10, (68, 76, 48), sides=5)
        add_ellipsoid(
            mesh, tuple(b_end), (0.62, 0.28, 0.58), (48, 86, 52), rings=2, sides=6, rim=0.20
        )


def build_wet_meadow_static(  # pylint: disable=too-many-locals
    obstacles: list[tuple[float, float]] | None = None,
) -> StaticSceneData:
    """Build Scene 1: Damp wet meadow, mossy stream bank, obstacle stones/branches & ferns."""
    mesh = LowPolyMesh()

    def _h(x: float, z: float) -> float:
        stream = -0.52 * math.exp(-(((x - 2.3) / 1.45) ** 2))
        undul = 0.08 * math.sin(x * 0.55 + z * 0.35) + 0.05 * math.cos(z * 0.45)
        return stream + undul

    def _c(x: float, _z: float, ix: int, iz: int) -> tuple[int, int, int]:
        if abs(x - 2.3) < 1.35:
            return (46, 62, 54)
        if abs(x - 2.3) < 2.2:
            return (64, 102, 56) if (ix + iz) % 2 == 0 else (56, 94, 48)
        return (74, 118, 58) if (ix + iz) % 2 == 0 else (66, 108, 52)

    _add_terrain_patch(mesh, (-7.5, 7.5), (-3.0, 14.0), 18, 18, _h, _c)

    # Real mossy branches & stepping stones positioned right under single obstacle hops
    for idx, (ox, oz) in enumerate((obstacles or ())[:8]):
        oy = _h(ox, oz)
        if idx % 2 == 0:
            p_a = np.array([ox - 0.36, oy + 0.09, oz - 0.08], dtype=np.float32)
            p_b = np.array([ox + 0.36, oy + 0.08, oz + 0.10], dtype=np.float32)
            add_tapered_prism(mesh, p_a, p_b, 0.085, 0.062, (84, 62, 42), sides=5)
        else:
            add_ellipsoid(
                mesh, (ox, oy + 0.09, oz), (0.24, 0.11, 0.20), (96, 104, 90), rings=2, sides=6
            )

    rng = np.random.default_rng(10201)
    for _ in range(14):
        rx = float(rng.uniform(0.85, 3.85))
        rz = float(rng.uniform(-0.5, 11.5))
        ry = _h(rx, rz)
        rad_r = (
            float(rng.uniform(0.18, 0.40)),
            float(rng.uniform(0.10, 0.20)),
            float(rng.uniform(0.18, 0.36)),
        )
        add_ellipsoid(
            mesh, (rx, ry + 0.08, rz), rad_r,
            (88, 96, 82) if rng.random() > 0.4 else (64, 98, 58), rings=2, sides=6,
        )

    for idx in range(18):
        sx = float(rng.uniform(-4.8, 5.2))
        sz = float(rng.uniform(0.5, 12.2))
        if -1.1 < sx < 1.1 and 0.0 < sz < 4.5:
            sx -= 1.8
        sy = _h(sx, sz)
        s_pos = np.array([sx, sy, sz], dtype=np.float32)
        if idx % 2 == 0:
            _add_sedge_clump(
                mesh, s_pos, float(rng.uniform(0.85, 1.45)), (66, 128, 58), 2100 + idx
            )
        else:
            _add_fern_rosette(
                mesh, s_pos, float(rng.uniform(0.65, 1.05)), (56, 116, 52), 2200 + idx
            )

    for idx, tx in enumerate((-5.8, -3.4, -1.2, 1.5, 4.4, 6.2)):
        tz = 12.0 + (idx % 2) * 1.4
        t_pos = np.array([tx, _h(tx, tz), tz], dtype=np.float32)
        _add_woodland_tree(mesh, t_pos, 4.8 + (idx % 3) * 0.7, 0.26, 2300 + idx)

    return _compile_static(mesh, sway_y_floor=0.22, sway_scale=0.38)


def build_burrow_static() -> StaticSceneData:  # pylint: disable=too-many-locals
    """Build Scene 3: Cozy underground dry-grass nest chamber cutaway beneath mossy roots."""
    mesh = LowPolyMesh()
    _add_terrain_patch(
        mesh, (-4.5, 4.5), (-1.5, 4.5), 10, 8,
        lambda x, _z: -0.02 + 0.06 * math.sin(x * 1.1) * (1.0 - _smoothstep(0.0, 1.6, abs(x))),
        lambda _x, _z, ix, iz: (62, 46, 34) if (ix + iz) % 2 == 0 else (54, 40, 30),
    )

    arch_segs = 14
    for i in range(arch_segs):
        a0 = math.pi * (i / float(arch_segs))
        a1 = math.pi * ((i + 1) / float(arch_segs))
        r_in, r_out = 1.55, 2.65
        v00 = mesh.add_v(math.cos(a0) * r_in, math.sin(a0) * 1.28, 0.15)
        v01 = mesh.add_v(math.cos(a1) * r_in, math.sin(a1) * 1.28, 0.15)
        v10 = mesh.add_v(math.cos(a0) * r_in, math.sin(a0) * 1.28, 2.20)
        v11 = mesh.add_v(math.cos(a1) * r_in, math.sin(a1) * 1.28, 2.20)
        arch_col = (74, 54, 38) if i % 2 == 0 else (66, 48, 34)
        mesh.add_quad(v00, v01, v11, v10, arch_col, rim=0.16)
        o0 = mesh.add_v(math.cos(a0) * r_out, math.sin(a0) * 1.85, 0.15)
        o1 = mesh.add_v(math.cos(a1) * r_out, math.sin(a1) * 1.85, 0.15)
        mesh.add_quad(v00, o0, o1, v01, (48, 36, 26), rim=0.06)

    b_c = mesh.add_v(0.0, 0.58, 2.15)
    ring_b = [
        mesh.add_v(
            math.cos(math.pi * k / 10) * 1.58,
            max(-0.05, math.sin(math.pi * k / 10) * 1.30),
            2.15,
        )
        for k in range(11)
    ]
    for k in range(10):
        wall_col = (62, 46, 32) if k % 2 == 0 else (56, 42, 28)
        mesh.add_tri(b_c, ring_b[k], ring_b[k + 1], wall_col, rim=0.12)

    for k in range(-4, 5):
        mx = k * 0.48
        my = 1.48 - 0.05 * (k * k)
        add_ellipsoid(mesh, (mx, my, 0.75), (0.45, 0.22, 0.62), (56, 102, 48), rings=2, sides=6)

    root_paths = (
        ((-1.4, 1.22, 0.4), (-0.7, 1.05, 0.8), (-0.1, 1.12, 1.25)),
        ((1.35, 1.18, 0.45), (0.65, 0.98, 0.88), (0.05, 1.06, 1.4)),
        ((-1.45, 0.75, 0.6), (-1.15, 0.42, 1.1), (-0.88, 0.12, 1.45)),
        ((1.42, 0.68, 0.65), (1.12, 0.35, 1.15), (0.85, 0.08, 1.5)),
    )
    for p0, p1, p2 in root_paths:
        a0 = np.array(p0, dtype=np.float32)
        a1 = np.array(p1, dtype=np.float32)
        a2 = np.array(p2, dtype=np.float32)
        add_tapered_prism(mesh, a0, a1, 0.10, 0.075, (86, 66, 44), sides=5)
        add_tapered_prism(mesh, a1, a2, 0.075, 0.042, (74, 62, 42), sides=5)

    nest_c = np.array([0.0, 0.04, 1.05], dtype=np.float32)
    add_ellipsoid(
        mesh, tuple(nest_c), (0.72, 0.14, 0.66), (178, 148, 86), rings=2, sides=10, rim=0.24
    )
    rng = np.random.default_rng(10491)
    for k in range(28):
        ang = 2.0 * math.pi * k / 28.0 + float(rng.uniform(-0.15, 0.15))
        p_s = nest_c + np.array(
            [math.cos(ang) * 0.56, 0.04, math.sin(ang) * 0.50], dtype=np.float32
        )
        p_e = nest_c + np.array(
            [math.cos(ang + 0.55) * 0.66, 0.16, math.sin(ang + 0.55) * 0.60], dtype=np.float32
        )
        add_tapered_prism(
            mesh, p_s, p_e, 0.020, 0.012,
            (194, 162, 92) if k % 2 == 0 else (164, 134, 76), sides=4, bias=0.01,
        )

    return _compile_static(mesh, sway_y_floor=0.90, sway_scale=0.14)


def build_escape_corridor_tile() -> StaticSceneData:  # pylint: disable=too-many-locals
    """Build a seamless tile (length ESCAPE_TILE_LEN along +Z) of rushing marsh/woodland props."""
    mesh = LowPolyMesh()

    def _h(x: float, z: float) -> float:
        stream = -0.34 * math.exp(-(((x - 2.6) / 1.45) ** 2))
        undul = 0.07 * math.sin(x * 0.55) * math.cos(2.0 * math.pi * z / ESCAPE_TILE_LEN)
        return stream + undul

    def _c(x: float, _z: float, ix: int, iz: int) -> tuple[int, int, int]:
        if abs(x - 2.6) < 1.30:
            return (40, 62, 58)
        return (58, 104, 50) if (ix + iz) % 2 == 0 else (50, 92, 46)

    _add_terrain_patch(mesh, (-7.2, 7.2), (0.0, ESCAPE_TILE_LEN), 14, 10, _h, _c)

    # Mossy nurse logs, skunk cabbage, foreground ferns & marsh reeds whipping past frame
    log_a = np.array([-3.4, 0.24, 3.8], dtype=np.float32)
    log_b = np.array([-1.5, 0.20, 6.2], dtype=np.float32)
    add_tapered_prism(mesh, log_a, log_b, 0.34, 0.24, (76, 56, 38), sides=6)

    log_c = np.array([1.7, 0.22, 10.6], dtype=np.float32)
    log_d = np.array([3.6, 0.20, 12.8], dtype=np.float32)
    add_tapered_prism(mesh, log_c, log_d, 0.30, 0.22, (74, 54, 38), sides=6)

    _add_skunk_cabbage(mesh, np.array([-2.2, 0.0, 9.2], dtype=np.float32), 0.78, 4101)
    _add_skunk_cabbage(mesh, np.array([2.2, -0.05, 4.4], dtype=np.float32), 0.72, 4102)

    rng = np.random.default_rng(11651)
    for idx in range(16):
        side = -1.0 if idx % 2 == 0 else 1.0
        fx = side * float(rng.uniform(1.65, 4.9))
        fz = float(rng.uniform(0.6, ESCAPE_TILE_LEN - 0.6))
        f_pos = np.array([fx, _h(fx, fz), fz], dtype=np.float32)
        if idx % 2 == 0:
            _add_fern_rosette(
                mesh, f_pos, float(rng.uniform(0.72, 1.15)), (52, 114, 48), 4200 + idx
            )
        else:
            _add_sedge_clump(
                mesh, f_pos, float(rng.uniform(0.95, 1.55)), (60, 122, 54), 4300 + idx
            )

    for idx, (tx, tz) in enumerate(((-5.2, 3.2), (5.0, 7.6), (-4.6, 12.4), (5.4, 14.2))):
        t_pos = np.array([tx, _h(tx, tz), tz], dtype=np.float32)
        _add_woodland_tree(mesh, t_pos, 5.2 + (idx % 2) * 0.9, 0.28, 4400 + idx)

    return _compile_static(mesh, sway_y_floor=0.22, sway_scale=0.38)


def build_twilight_woodland_static() -> StaticSceneData:  # pylint: disable=too-many-locals
    """Build Scene 5: Sheltered mossy woodland underbrush & bog pools for Twilight Nest Outro."""
    mesh = LowPolyMesh()

    def _h(x: float, z: float) -> float:
        pool = -0.44 * math.exp(-(((x - 2.3) / 1.75) ** 2 + ((z - 5.4) / 2.2) ** 2))
        return pool + 0.14 * math.sin(x * 0.45) * math.cos(z * 0.35)

    def _c(x: float, z: float, ix: int, iz: int) -> tuple[int, int, int]:
        if _h(x, z) < -0.18:
            return (38, 52, 46)
        return (52, 92, 46) if (ix + iz) % 2 == 0 else (46, 82, 42)

    _add_terrain_patch(mesh, (-7.5, 7.5), (-2.5, 14.5), 16, 16, _h, _c)

    log_a = np.array([-3.0, 0.24, 3.4], dtype=np.float32)
    log_b = np.array([2.0, 0.22, 5.0], dtype=np.float32)
    add_tapered_prism(mesh, log_a, log_b, 0.36, 0.28, (74, 56, 40), sides=7)
    for k in range(5):
        u = 0.15 + 0.17 * k
        lp = log_a * (1.0 - u) + log_b * u + np.array([0.0, 0.26, 0.0], dtype=np.float32)
        add_ellipsoid(mesh, tuple(lp), (0.34, 0.12, 0.26), (58, 110, 48), rings=2, sides=6)

    for idx, (sx, sz) in enumerate(((-2.4, 3.8), (1.8, 5.4), (3.1, 4.6))):
        sc_pos = np.array([sx, _h(sx, sz), sz], dtype=np.float32)
        _add_skunk_cabbage(mesh, sc_pos, 0.75, 5100 + idx)

    rng = np.random.default_rng(11851)
    for idx in range(16):
        fx = float(rng.uniform(-5.2, 5.2))
        fz = float(rng.uniform(0.8, 12.2))
        if -1.0 < fx < 1.1 and 0.4 < fz < 3.4:
            fx += 2.2
        f_pos = np.array([fx, _h(fx, fz), fz], dtype=np.float32)
        if idx % 2 == 0:
            _add_fern_rosette(mesh, f_pos, float(rng.uniform(0.7, 1.1)), (48, 104, 46), 5200 + idx)
        else:
            _add_sedge_clump(mesh, f_pos, float(rng.uniform(0.9, 1.4)), (56, 112, 50), 5300 + idx)

    tw_trees = ((-5.0, 6.2), (-3.4, 10.6), (0.2, 11.8), (3.6, 10.8), (5.2, 7.4))
    for idx, (tx, tz) in enumerate(tw_trees):
        t_pos = np.array([tx, _h(tx, tz), tz], dtype=np.float32)
        _add_woodland_tree(mesh, t_pos, 5.4 + (idx % 2) * 0.8, 0.30, 5400 + idx)

    return _compile_static(mesh, sway_y_floor=0.24, sway_scale=0.38)


# ---------------------------------------------------------------------------
# Dynamic 1x Water Ripples, 2x Grass/Seeds, Escape Spray & Spores
# ---------------------------------------------------------------------------


def build_dynamic_grass_and_seeds(  # pylint: disable=too-many-arguments,too-many-positional-arguments,too-many-locals,too-many-branches
    beat_1x: float,
    beat_2x: float,
    bass_rms: float,
    high_flux: float,
    environment: str,
    food_kind: str,
    *,
    anchor_z: float = 0.0,
) -> LowPolyMesh:
    """Build 2x-reactive grass blades, nodding seed heads & foraging macro food props."""
    mesh = LowPolyMesh()
    if environment == "moss_burrow":
        return mesh

    rng = np.random.default_rng(10901 if environment != "twilight_woodland" else 10902)
    count = 34 if environment == "foraging_macro" else 24
    sway_1x = 0.08 + 0.12 * bass_rms
    nod_2x = 0.05 + 0.14 * high_flux
    z_base = math.floor(anchor_z / 6.0) * 6.0 if environment == "owl_escape" else 0.0

    for idx in range(count):
        if environment == "foraging_macro":
            gx = float(rng.uniform(-1.6, 1.6))
            gz = float(rng.uniform(1.6, 4.4))
            if abs(gx) < 0.42 and 1.8 < gz < 2.8:
                gx = -0.65 if gx < 0 else 0.65
        elif environment == "owl_escape":
            side = -1.0 if idx % 2 == 0 else 1.0
            gx = side * float(rng.uniform(1.15, 3.6))
            gz = z_base + float(rng.uniform(-4.0, 12.0))
        else:
            gx = float(rng.uniform(-4.2, 4.2))
            gz = float(rng.uniform(0.5, 8.8))
            if abs(gx) < 0.85 and 1.2 < gz < 4.0:
                gx += 1.5
        h = float(rng.uniform(0.38, 0.82))
        ph = idx * 0.73
        dx = (
            math.sin(2.0 * math.pi * beat_1x * 0.5 + ph) * sway_1x
            + math.sin(2.0 * math.pi * beat_2x + ph * 1.7) * nod_2x
        )
        dz = math.cos(2.0 * math.pi * beat_1x * 0.5 + ph) * (sway_1x * 0.5)
        base = np.array([gx, 0.0, gz], dtype=np.float32)
        direction = np.array([dx, 1.0, dz], dtype=np.float32)
        col = (84, 146, 62) if idx % 2 == 0 else (104, 158, 68)
        add_leaf_blade(
            mesh, base, direction, length=h, width=0.042, droop=h * 0.24, color=col, segments=2
        )
        if idx % 3 == 0:
            tip = base + _unit(direction) * h + np.array([0.0, -h * 0.22, 0.0], dtype=np.float32)
            seed_col = (212, 188, 92)
            add_ellipsoid(
                mesh, tuple(tip), (0.028, 0.052, 0.026), seed_col, rings=1, sides=5, rim=0.35
            )

    if environment == "foraging_macro":
        # Subtle habitat depth cues framing the single held food item (no extra food clutter)
        if food_kind in ("wild_berries", "bog_berries"):
            # Stream-bank bramble leaves framing the edges while swaying on 2x beat
            for k, (lx, lz, ang) in enumerate(((-0.78, 2.65, 0.55), (0.76, 2.72, -0.55))):
                l_dir = np.array(
                    [ang + 0.14 * math.sin(beat_2x * math.pi + k), 0.72, -0.22], dtype=np.float32
                )
                add_leaf_blade(
                    mesh, np.array([lx, 0.12, lz], dtype=np.float32), l_dir,
                    length=0.52, width=0.11, droop=0.14, color=(64, 124, 58), segments=2,
                )
        elif food_kind == "woodland_fungi":
            # Moist mossy woodland root arch in background depth
            add_tapered_prism(
                mesh,
                np.array([-1.05, 0.02, 2.85], dtype=np.float32),
                np.array([0.95, 0.10, 3.10], dtype=np.float32),
                0.15, 0.12, (92, 68, 44), sides=6,
            )
            add_ellipsoid(
                mesh, (-0.52, 0.12, 2.90), (0.28, 0.08, 0.22), (76, 128, 56), rings=1, sides=6
            )
        elif food_kind == "tender_shoots":
            # Lush bog frond framing leaves behind the mouse
            for k, (bx, bz) in enumerate(((-0.74, 2.70), (0.72, 2.82))):
                b_dir = np.array(
                    [0.18 * math.sin(beat_1x * math.pi + k), 1.0, -0.10], dtype=np.float32
                )
                add_leaf_blade(
                    mesh, np.array([bx, 0.0, bz], dtype=np.float32), b_dir,
                    length=0.68, width=0.14, droop=0.18, color=(86, 152, 64), segments=2,
                )
        elif food_kind == "log_beetle":
            # Mossy nurse-log perch beneath & behind the foraging mouse
            add_tapered_prism(
                mesh,
                np.array([-1.15, -0.06, 2.38], dtype=np.float32),
                np.array([1.15, -0.04, 2.48], dtype=np.float32),
                0.17, 0.16, (98, 72, 46), sides=7,
            )
            add_ellipsoid(
                mesh, (0.48, 0.07, 2.44), (0.24, 0.06, 0.15), (78, 134, 58), rings=1, sides=6
            )

    return mesh


def build_water_ripples_mesh(  # pylint: disable=too-many-locals
    beat_1x: float,
    bass_rms: float,
    environment: str,
    *,
    anchor_z: float = 0.0,
) -> LowPolyMesh:
    """Build low-poly stream/bog water sheets with 1x beat concentric expanding ripples."""
    mesh = LowPolyMesh()
    if environment == "moss_burrow":
        return mesh

    water_y = -0.18
    if environment == "owl_escape":
        z0 = anchor_z - 8.0
        z1 = anchor_z + 24.0
        p0 = mesh.add_v(1.45, water_y, z0)
        p1 = mesh.add_v(3.85, water_y, z0)
        p2 = mesh.add_v(3.85, water_y, z1)
        p3 = mesh.add_v(1.45, water_y, z1)
        mesh.add_quad(p0, p1, p2, p3, (50, 108, 122), rim=0.40, bias=-0.02)
        base_z = math.floor(anchor_z / 6.0) * 6.0
        centers = ((2.55, base_z + 2.0), (2.65, base_z + 8.0), (2.45, base_z + 14.0))
    elif environment in ("wet_meadow", "foraging_macro"):
        p0 = mesh.add_v(1.15, water_y, -1.0)
        p1 = mesh.add_v(3.55, water_y, -1.0)
        p2 = mesh.add_v(3.55, water_y, 12.5)
        p3 = mesh.add_v(1.15, water_y, 12.5)
        mesh.add_quad(p0, p1, p2, p3, (56, 114, 126), rim=0.40, bias=-0.02)
        centers = ((2.25, 2.4), (2.45, 5.2), (2.10, 8.1))
    else:
        cx, cz, rx, rz = 2.3, 5.4, 1.75, 2.2
        c_idx = mesh.add_v(cx, water_y, cz)
        ring = [
            mesh.add_v(
                cx + rx * math.cos(2 * math.pi * k / 10),
                water_y,
                cz + rz * math.sin(2 * math.pi * k / 10),
            )
            for k in range(10)
        ]
        for k in range(10):
            mesh.add_tri(c_idx, ring[k], ring[(k + 1) % 10], (48, 96, 102), rim=0.38, bias=-0.02)
        centers = ((2.3, 5.4),)

    for idx, (cx, cz) in enumerate(centers):
        for ring_i in range(2):
            u = (beat_1x * 0.5 + idx * 0.31 + ring_i * 0.5) % 1.0
            r_in = 0.12 + u * (0.62 + 0.35 * bass_rms)
            r_out = r_in + 0.045
            fade = 1.0 - u
            col = _shade((168, 212, 222), 0.55 + 0.45 * fade)
            segs = 12
            v_in = [
                mesh.add_v(
                    cx + r_in * math.cos(2 * math.pi * k / segs),
                    water_y + 0.012,
                    cz + r_in * math.sin(2 * math.pi * k / segs),
                )
                for k in range(segs)
            ]
            v_out = [
                mesh.add_v(
                    cx + r_out * math.cos(2 * math.pi * k / segs),
                    water_y + 0.012,
                    cz + r_out * math.sin(2 * math.pi * k / segs),
                )
                for k in range(segs)
            ]
            for k in range(segs):
                kn = (k + 1) % segs
                mesh.add_quad(v_in[k], v_in[kn], v_out[kn], v_out[k], col, emissive=True, bias=0.04)

    return mesh


def build_spores_and_spray_mesh(  # pylint: disable=too-many-arguments,too-many-positional-arguments,too-many-locals
    t: float,
    high_flux: float,
    pads_rms: float,
    cam_right: np.ndarray,
    cam_up: np.ndarray,
    pose: MousePose,
) -> LowPolyMesh:
    """Build 2x-reactive floating spores/dew and rushing stream-spray droplets during escape."""
    mesh = LowPolyMesh()
    rng = np.random.default_rng(10991)
    env = pose.environment
    n_motes = 16 if env == "moss_burrow" else 26
    scale = (0.018 + 0.018 * high_flux) * (0.75 + 0.35 * pads_rms)

    for idx in range(n_motes):
        if env == "moss_burrow":
            mx = float(rng.uniform(-1.1, 1.1)) + 0.10 * math.sin(t * 0.5 + idx)
            my = float(rng.uniform(0.18, 1.08)) + 0.06 * math.cos(t * 0.7 + idx * 1.3)
            mz = float(rng.uniform(0.45, 1.85))
            col = (212, 186, 118)
        elif env == "owl_escape":
            # Kicked-up stream spray & meadow dew racing backward past the sprinting mouse
            u = (t * 2.2 + idx * 0.17) % 1.0
            mx = float(pose.pos[0]) + float(rng.uniform(-1.6, 2.2))
            my = 0.08 + 0.55 * math.sin(u * math.pi) + float(rng.uniform(0.0, 0.45))
            mz = float(pose.pos[2]) + 4.5 - u * 8.5
            col = (182, 224, 232) if idx % 2 == 0 else (206, 226, 178)
        else:
            mx = float(rng.uniform(-3.8, 3.8)) + 0.25 * math.sin(t * 0.45 + idx)
            my = float(rng.uniform(0.18, 2.20)) + 0.14 * math.sin(t * 0.9 + idx * 1.1)
            mz = float(rng.uniform(0.8, 9.5))
            col = (214, 226, 168) if idx % 3 else (178, 224, 228)
        c = np.array([mx, my, mz], dtype=np.float32)
        p0 = mesh.add_v(*(c - cam_right * scale))
        p1 = mesh.add_v(*(c + cam_up * scale))
        p2 = mesh.add_v(*(c + cam_right * scale))
        p3 = mesh.add_v(*(c - cam_up * scale))
        m_col = _shade(col, 0.72 + 0.28 * high_flux)
        mesh.add_quad(p0, p1, p2, p3, m_col, emissive=True, bias=0.08)

    return mesh


# ---------------------------------------------------------------------------
# 4x4 Bayer-Dithered Sky / Backdrop Generator (Zero Bright Flashes)
# ---------------------------------------------------------------------------


def sky_palette_for_bar(
    bar_f: float, environment: str
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return smooth (top, mid, horizon) RGB sky colors (luminance safely capped <= 228)."""
    if environment == "moss_burrow":
        return (
            np.array([28.0, 22.0, 18.0], dtype=np.float32),
            np.array([42.0, 32.0, 24.0], dtype=np.float32),
            np.array([58.0, 46.0, 32.0], dtype=np.float32),
        )
    if environment == "owl_escape":
        # Dramatic golden-slate dusk chase sky as owl shadow swoops overhead
        u = _smoothstep(65.0, 84.0, bar_f)
        top = np.array([_lerp(56, 38, u), _lerp(86, 54, u), _lerp(122, 88, u)], dtype=np.float32)
        mid = np.array(
            [_lerp(104, 76, u), _lerp(122, 82, u), _lerp(138, 106, u)], dtype=np.float32
        )
        hor = np.array(
            [_lerp(182, 152, u), _lerp(158, 118, u), _lerp(126, 98, u)], dtype=np.float32
        )
        return top, mid, hor
    if bar_f < 29.0:
        u = _smoothstep(1.0, 28.0, bar_f)
        top = np.array([_lerp(72, 92, u), _lerp(106, 146, u), _lerp(132, 174, u)], dtype=np.float32)
        mid = np.array(
            [_lerp(116, 146, u), _lerp(148, 182, u), _lerp(158, 186, u)], dtype=np.float32
        )
        hor = np.array(
            [_lerp(168, 198, u), _lerp(186, 208, u), _lerp(174, 186, u)], dtype=np.float32
        )
        return top, mid, hor
    if bar_f < 65.0:
        return (
            np.array([86.0, 142.0, 172.0], dtype=np.float32),
            np.array([138.0, 178.0, 182.0], dtype=np.float32),
            np.array([196.0, 206.0, 178.0], dtype=np.float32),
        )
    # Twilight Nest Outro (Bars 85..96)
    u = _smoothstep(85.0, 96.0, bar_f)
    top = np.array([_lerp(42, 26, u), _lerp(56, 36, u), _lerp(94, 68, u)], dtype=np.float32)
    mid = np.array([_lerp(74, 46, u), _lerp(82, 54, u), _lerp(110, 82, u)], dtype=np.float32)
    hor = np.array([_lerp(144, 108, u), _lerp(110, 82, u), _lerp(98, 78, u)], dtype=np.float32)
    return top, mid, hor


def build_dithered_sky(  # pylint: disable=too-many-locals
    width: int,
    height: int,
    bar_f: float,
    environment: str,
) -> np.ndarray:
    """Return a (W, H, 3) uint8 sky/backdrop array with 4x4 ordered Bayer dithering."""
    top, mid, hor = sky_palette_for_bar(bar_f, environment)
    ys = np.linspace(0.0, 1.0, height, dtype=np.float32)[:, None]
    u = np.clip(ys / 0.68, 0.0, 1.0)
    lo = np.clip(u / 0.52, 0.0, 1.0)
    hi = np.clip((u - 0.52) / 0.48, 0.0, 1.0)
    col = np.where(
        u < 0.52,
        top[None, :] * (1.0 - lo) + mid[None, :] * lo,
        mid[None, :] * (1.0 - hi) + hor[None, :] * hi,
    )
    img = np.repeat(col[:, None, :], width, axis=1)

    if environment != "moss_burrow":
        yy, xx = np.mgrid[0:height, 0:width]
        sx, sy = width * 0.72, height * 0.24
        glow = np.exp(-(((xx - sx) ** 2 + (yy - sy) ** 2) / (2.0 * (width * 0.18) ** 2)))
        twilight = 1.0 - 0.55 * _smoothstep(84.0, 96.0, bar_f)
        img = img + glow[:, :, None] * np.array([28.0, 24.0, 16.0]) * twilight

    step = 10.0
    th = np.tile(BAYER4, (height // 4 + 1, width // 4 + 1))[:height, :width]
    quant = np.floor(img / step + th[:, :, None]) * step
    arr = np.clip(quant, 0, 228).astype(np.uint8)
    return np.ascontiguousarray(arr.transpose(1, 0, 2))


# ---------------------------------------------------------------------------
# Per-Frame Renderer with Velocity-Matched Escape Tracking Camera
# ---------------------------------------------------------------------------


class PacificMeadowRenderer:  # pylint: disable=too-many-instance-attributes,too-few-public-methods
    """Flat-shaded low-poly 3D software renderer for Pacific Meadow."""

    def __init__(
        self,
        pygame_mod,
        audio: PacificMeadowAudioData,
        *,
        width: int = NATIVE_W,
        height: int = NATIVE_H,
    ) -> None:
        self.pg = pygame_mod
        self.audio = audio
        self.width = max(160, int(width))
        self.height = max(120, int(height))
        self.canvas = pygame_mod.Surface((self.width, self.height))

        self.shots = build_shot_schedule(audio.bpm, audio.total_bars, audio.foraging_cuts)
        self.poses, self.obstacles = simulate_mouse_locomotion(audio, self.shots)
        self.meadow_static = build_wet_meadow_static(self.obstacles)
        self.burrow_static = build_burrow_static()
        self.escape_tile = build_escape_corridor_tile()
        self.twilight_static = build_twilight_woodland_static()
        self.sky_cache: dict[tuple[str, int], np.ndarray] = {}

        self.last_environment: str = "wet_meadow"
        self.last_gait_state: str = "trot"
        self.last_food_kind: str = "none"
        self.last_camera_pos: np.ndarray = np.zeros(3, dtype=np.float32)
        self.last_tri_count: int = 0

    def _sky(self, bar_f: float, environment: str) -> np.ndarray:
        key = (environment, int(round(bar_f * 2.0)))
        if key not in self.sky_cache:
            if len(self.sky_cache) > 64:
                self.sky_cache.clear()
            self.sky_cache[key] = build_dithered_sky(self.width, self.height, bar_f, environment)
        return self.sky_cache[key]

    @staticmethod
    def compute_camera(
        pose: MousePose, t: float, drums_rms: float
    ) -> tuple[np.ndarray, np.ndarray]:
        """Compute camera basis; uses active velocity-matched chase tracking in owl_escape."""
        if pose.environment == "moss_burrow":
            cam = np.array([0.16 * math.sin(t * 0.14), 0.72, -1.08], dtype=np.float32)
            tgt = np.array([0.0, 0.34, 1.05], dtype=np.float32)
        elif pose.environment == "foraging_macro":
            cam = np.array([0.42 + 0.16 * math.sin(t * 0.22), 0.48, 1.02], dtype=np.float32)
            tgt = np.array([0.0, 0.36, 2.25], dtype=np.float32)
        elif pose.environment == "owl_escape":
            # Elevated, pulled-back third-person chase camera framing bounding mouse + owl shadow
            shake_amp = 0.018 + 0.032 * drums_rms
            shake_y = shake_amp * math.sin(t * 23.0)
            shake_x = shake_amp * 0.65 * math.cos(t * 19.0)
            cam = np.array(
                [
                    float(pose.pos[0]) - 2.45 + shake_x,
                    2.38 + shake_y,
                    float(pose.pos[2]) - 4.40,
                ],
                dtype=np.float32,
            )
            tgt = np.array(
                [
                    float(pose.pos[0]) * 0.72 + 0.25,
                    0.24 + 0.08 * pose.hop_height,
                    float(pose.pos[2]) + 2.35,
                ],
                dtype=np.float32,
            )
        elif pose.environment == "twilight_woodland":
            cam = np.array([-0.55 + 0.35 * math.sin(t * 0.10), 1.34, -0.42], dtype=np.float32)
            tgt = np.array(
                [float(pose.pos[0]) * 0.45, 0.44, float(pose.pos[2]) + 0.45], dtype=np.float32
            )
        else:
            cam = np.array([-0.72 + 0.36 * math.sin(t * 0.12), 1.24, -0.35], dtype=np.float32)
            tgt = np.array(
                [float(pose.pos[0]) * 0.55 + 0.30, 0.40, float(pose.pos[2]) + 0.35],
                dtype=np.float32,
            )

        fwd = _unit(tgt - cam)
        up_w = np.array([0.0, 1.0, 0.0], dtype=np.float32)
        right = _unit(np.cross(up_w, fwd).astype(np.float32))
        up = np.cross(fwd, right).astype(np.float32)
        return cam, np.stack((right, up, fwd), axis=0).astype(np.float32)

    @staticmethod
    def _lighting(
        bar_f: float, environment: str
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        if environment == "moss_burrow":
            light_dir = _unit(np.array([0.22, 0.85, -0.48], dtype=np.float32))
            key = np.array([0.72, 0.62, 0.46], dtype=np.float32)
            amb = np.array([0.36, 0.30, 0.22], dtype=np.float32)
            fog = np.array([44.0, 34.0, 26.0], dtype=np.float32)
            return light_dir, key, amb, fog

        twilight = _smoothstep(84.0, 96.0, bar_f)
        chase_dim = 0.20 if environment == "owl_escape" else 0.0
        light_dir = _unit(np.array([0.45, 0.78 - 0.22 * twilight, 0.42], dtype=np.float32))
        key = np.array(
            [
                _lerp(0.68, 0.52, twilight) - chase_dim * 0.2,
                _lerp(0.68, 0.44, twilight) - chase_dim * 0.3,
                _lerp(0.58, 0.52, twilight),
            ],
            dtype=np.float32,
        )
        amb = np.array(
            [_lerp(0.42, 0.28, twilight), _lerp(0.46, 0.30, twilight), _lerp(0.44, 0.38, twilight)],
            dtype=np.float32,
        )
        _, _, hor = sky_palette_for_bar(bar_f, environment)
        return light_dir, key, amb, hor

    def render_frame(self, frame_idx: int):  # pylint: disable=too-many-locals,too-many-statements
        """Render one native-resolution frame onto ``self.canvas`` and return the Surface."""
        a = self.audio
        f = max(0, min(a.total_frames - 1, int(frame_idx)))
        t = f / float(a.fps)
        bar_f = float(a.bar_float[f])
        b1 = float(a.beat_1x[f])
        b2 = float(a.beat_2x[f])
        bass = float(a.bass_rms[f])
        drums = float(a.drums_rms[f])
        hi = float(a.high_flux[f])
        pads = float(a.pads_rms[f])

        bar_int = max(1, int(math.floor(bar_f)))
        if bar_int in a.hpf_build_bars:
            sweep_u = bar_f - math.floor(bar_f)
            bass = min(1.0, bass * (1.0 + 0.40 * sweep_u) + 0.16)
        if bar_int in a.turnaround_bars:
            hi = min(1.0, hi * 1.25 + 0.16)

        pose = self.poses[f]
        self.last_environment = pose.environment
        self.last_gait_state = pose.gait_state
        self.last_food_kind = pose.food_kind

        cam, rot = self.compute_camera(pose, t, drums)
        self.last_camera_pos = cam.copy()
        self.pg.surfarray.blit_array(self.canvas, self._sky(bar_f, pose.environment))

        parts_v: list[np.ndarray] = []
        parts_f: list[np.ndarray] = []
        parts_c: list[np.ndarray] = []
        parts_e: list[np.ndarray] = []
        parts_r: list[np.ndarray] = []
        parts_b: list[np.ndarray] = []
        offset = 0

        def push(  # pylint: disable=too-many-arguments,too-many-positional-arguments
            v, fc, col, em=None, rm=None, bi=None
        ) -> None:
            nonlocal offset
            nf = fc.shape[0]
            if nf == 0:
                return
            parts_v.append(v)
            parts_f.append(fc + offset)
            parts_c.append(col)
            parts_e.append(em if em is not None else np.zeros(nf, dtype=bool))
            parts_r.append(rm if rm is not None else np.full(nf, 0.22, dtype=np.float32))
            parts_b.append(bi if bi is not None else np.zeros(nf, dtype=np.float32))
            offset += v.shape[0]

        def push_mesh(mesh: LowPolyMesh) -> None:
            d = mesh.compile()
            if d["faces"].shape[0] > 0:
                push(d["verts"], d["faces"], d["colors"], d["emissive"], d["rim"], d["bias"])

        if pose.environment == "owl_escape":
            # Render 3 seamless scrolling corridor tiles straddling the sprinting mouse
            base_tile = int(math.floor(float(pose.pos[2]) / ESCAPE_TILE_LEN))
            for t_i in (base_tile - 1, base_tile, base_tile + 1):
                z_off = float(t_i) * ESCAPE_TILE_LEN
                push(
                    sway_scene_verts(self.escape_tile, b1, bass, z_offset=z_off),
                    self.escape_tile.faces,
                    self.escape_tile.colors,
                    self.escape_tile.emissive,
                    self.escape_tile.rim,
                    self.escape_tile.bias,
                )
            push_mesh(build_gliding_owl_and_shadow(pose.owl_pos, pose.owl_wing_phase))
        elif pose.environment == "moss_burrow":
            push(
                sway_scene_verts(self.burrow_static, b1, bass),
                self.burrow_static.faces,
                self.burrow_static.colors,
                self.burrow_static.emissive,
                self.burrow_static.rim,
                self.burrow_static.bias,
            )
        elif pose.environment == "twilight_woodland":
            push(
                sway_scene_verts(self.twilight_static, b1, bass),
                self.twilight_static.faces,
                self.twilight_static.colors,
                self.twilight_static.emissive,
                self.twilight_static.rim,
                self.twilight_static.bias,
            )
        else:
            push(
                sway_scene_verts(self.meadow_static, b1, bass),
                self.meadow_static.faces,
                self.meadow_static.colors,
                self.meadow_static.emissive,
                self.meadow_static.rim,
                self.meadow_static.bias,
            )

        az = float(pose.pos[2])
        push_mesh(build_water_ripples_mesh(b1, bass, pose.environment, anchor_z=az))
        push_mesh(
            build_dynamic_grass_and_seeds(
                b1, b2, bass, hi, pose.environment, pose.food_kind, anchor_z=az
            )
        )
        push_mesh(build_jumping_mouse_mesh(pose))
        push_mesh(build_spores_and_spray_mesh(t, hi, pads, rot[0], rot[1], pose))

        if not parts_v:
            self.last_tri_count = 0
            return self.canvas

        verts = np.concatenate(parts_v)
        faces = np.concatenate(parts_f)
        colors = np.concatenate(parts_c).astype(np.float32)
        emissive = np.concatenate(parts_e)
        rim_w = np.concatenate(parts_r)
        bias = np.concatenate(parts_b)

        cam_v = (verts - cam) @ rot.T
        tri_v = cam_v[faces]
        valid = tri_v[:, :, 2].min(axis=1) > 0.22
        w_tri = verts[faces]
        normals = np.cross(w_tri[:, 1] - w_tri[:, 0], w_tri[:, 2] - w_tri[:, 0])
        n_len = np.linalg.norm(normals, axis=1, keepdims=True)
        valid &= n_len[:, 0] > 1e-8

        focal = float(self.width) * 0.92
        zs = np.maximum(tri_v[:, :, 2], 0.22)
        sx = np.round((tri_v[:, :, 0] / zs) * focal + self.width * 0.5)
        sy = np.round(-(tri_v[:, :, 1] / zs) * focal + self.height * 0.5)
        valid &= (sx.max(axis=1) >= -24) & (sx.min(axis=1) <= self.width + 24)
        valid &= (sy.max(axis=1) >= -24) & (sy.min(axis=1) <= self.height + 24)
        span = np.maximum(sx.max(axis=1) - sx.min(axis=1), sy.max(axis=1) - sy.min(axis=1))
        valid &= span >= 0.5

        tri_v, w_tri, colors = tri_v[valid], w_tri[valid], colors[valid]
        normals = normals[valid] / n_len[valid]
        emissive, rim_w, bias = emissive[valid], rim_w[valid], bias[valid]
        sx, sy = sx[valid].astype(np.int32), sy[valid].astype(np.int32)
        self.last_tri_count = int(tri_v.shape[0])

        light_dir, key_rgb, amb_rgb, fog_col = self._lighting(bar_f, pose.environment)
        n_dot = np.abs(normals @ light_dir)
        light = amb_rgb[None, :] + n_dot[:, None] * key_rgb[None, :]
        centers = w_tri.mean(axis=1)
        view = _unit_rows(cam - centers)
        fresnel = np.power(1.0 - np.abs(np.sum(normals * view, axis=1)), 2.0)
        rim_col = np.array([[0.82, 0.92, 0.80]], dtype=np.float32)
        light += (fresnel * rim_w * (0.28 + 0.14 * pads))[:, None] * rim_col

        shaded = np.where(emissive[:, None], colors, colors * light)
        depths = tri_v[:, :, 2].mean(axis=1)
        fog_dist = 16.5 if pose.environment != "moss_burrow" else 9.0
        fog_f = np.clip((depths - 3.2) / fog_dist, 0.0, 0.72)
        final_rgb = shaded * (1.0 - fog_f[:, None]) + fog_col[None, :] * fog_f[:, None]
        final_u8 = np.clip(final_rgb, 0, 232).astype(np.uint8)

        order = np.argsort(-(depths - bias))
        draw_poly = self.pg.draw.polygon
        surf = self.canvas
        for idx in order:
            pts = (
                (int(sx[idx, 0]), int(sy[idx, 0])),
                (int(sx[idx, 1]), int(sy[idx, 1])),
                (int(sx[idx, 2]), int(sy[idx, 2])),
            )
            c_t = (int(final_u8[idx, 0]), int(final_u8[idx, 1]), int(final_u8[idx, 2]))
            draw_poly(surf, c_t, pts)

        return surf


# ---------------------------------------------------------------------------
# Audio Loader + Interactive Preview (60 FPS) & Headless MP4 Exporter (30 FPS)
# ---------------------------------------------------------------------------


def _load_track_audio_and_map(
    track_name: str, *, fps: int
) -> tuple[np.ndarray, PacificMeadowAudioData, dict]:
    master_path = track_master_ogg(track_name)
    map_path = track_map_path(track_name)
    if not master_path.exists() or not map_path.exists():
        raise FileNotFoundError(
            f"Missing rendered audio/map for {track_name!r}: "
            f"run `python3 main.py --track {track_name} --stems` first."
        )
    with map_path.open("r", encoding="utf-8") as fh:
        amap = json.load(fh)
    stereo_i16, master_mono, sr = load_audio_stereo_and_mono(master_path, sample_rate=SAMPLE_RATE)
    audio = extract_pacific_meadow_audio_data(
        master_mono,
        sr,
        amap,
        fps=fps,
        bass_mono=_load_optional_stem(track_name, "bass"),
        drums_mono=_load_optional_stem(track_name, "drums_groove"),
        perc_mono=_load_optional_stem(track_name, "perc_air"),
        lead_mono=_load_optional_stem(track_name, "synth_lead"),
        arp_mono=_load_optional_stem(track_name, "arp_synth"),
        pads_mono=_load_optional_stem(track_name, "meadow_pads"),
    )
    return stereo_i16, audio, amap


def run_visualizer(track_name: str = TRACK_ID) -> int:  # pylint: disable=too-many-locals
    """Launch 960x720 @ 60 FPS live interactive 3D preview synced to master.ogg."""
    import pygame  # pylint: disable=import-outside-toplevel

    stereo_i16, audio, _ = _load_track_audio_and_map(track_name, fps=PREVIEW_FPS)
    pygame.mixer.pre_init(SAMPLE_RATE, -16, 2, 1024)
    pygame.init()
    screen = pygame.display.set_mode((PREVIEW_W, PREVIEW_H))
    pygame.display.set_caption(f"Pacific Meadow 3D — {track_name}")
    clock = pygame.time.Clock()
    renderer = PacificMeadowRenderer(pygame, audio, width=NATIVE_W, height=NATIVE_H)

    sound = pygame.sndarray.make_sound(stereo_i16)
    sound.play()
    t0 = time.perf_counter()
    paused = False
    pause_offset = 0.0
    running = True

    while running:
        for ev in pygame.event.get():
            if ev.type == pygame.QUIT:
                running = False
            elif ev.type == pygame.KEYDOWN:
                if ev.key in (pygame.K_ESCAPE, pygame.K_q):
                    running = False
                elif ev.key == pygame.K_SPACE:
                    if not paused:
                        pause_offset = time.perf_counter() - t0
                        pygame.mixer.pause()
                        paused = True
                    else:
                        t0 = time.perf_counter() - pause_offset
                        pygame.mixer.unpause()
                        paused = False

        elapsed = pause_offset if paused else (time.perf_counter() - t0)
        if elapsed >= audio.duration_sec:
            sound.stop()
            sound.play()
            t0 = time.perf_counter()
            elapsed = 0.0

        f_idx = min(audio.total_frames - 1, int(elapsed * audio.fps))
        surf = renderer.render_frame(f_idx)
        pygame.transform.smoothscale(surf, (PREVIEW_W, PREVIEW_H), screen)
        pygame.display.flip()
        clock.tick(PREVIEW_FPS)

    pygame.quit()
    return 0


def export_video(  # pylint: disable=too-many-locals
    track_name: str = TRACK_ID,
    output_path: Path | str | None = None,
    max_duration: float | None = None,
) -> int:
    """Deterministically export 1280x960 @ 30 FPS H.264/AAC MP4 muxed directly with master.ogg."""
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
    import pygame  # pylint: disable=import-outside-toplevel

    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        print("Error: ffmpeg not found in PATH.")
        return 1

    _, audio, _ = _load_track_audio_and_map(track_name, fps=FPS)
    master_path = track_master_ogg(track_name)
    out_file = (
        Path(output_path)
        if output_path is not None
        else track_output_dir(track_name) / f"{track_name}.mp4"
    )
    out_file.parent.mkdir(parents=True, exist_ok=True)

    total_frames = audio.total_frames
    if max_duration is not None:
        total_frames = min(total_frames, max(1, int(round(float(max_duration) * FPS))))

    pygame.init()
    renderer = PacificMeadowRenderer(pygame, audio, width=NATIVE_W, height=NATIVE_H)
    scaled_surf = pygame.Surface((EXPORT_W, EXPORT_H))

    cmd = [
        ffmpeg_bin,
        "-y",
        "-f", "rawvideo",
        "-vcodec", "rawvideo",
        "-pix_fmt", "rgb24",
        "-s", f"{EXPORT_W}x{EXPORT_H}",
        "-r", str(FPS),
        "-i", "-",
        "-i", str(master_path),
        "-map", "0:v:0",
        "-map", "1:a:0",
        "-c:v", "libx264",
        "-crf", "16",
        "-preset", "medium",
        "-pix_fmt", "yuv420p",
        "-c:a", "aac",
        "-b:a", "320k",
        "-shortest",
        str(out_file),
    ]
    print(
        f"Exporting {out_file} ({EXPORT_W}x{EXPORT_H} @ {FPS} FPS, "
        f"{total_frames} frames / {format_timestamp(total_frames / float(FPS))})..."
    )
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
        assert proc.stdin is not None
        for f_idx in range(total_frames):
            native_s = renderer.render_frame(f_idx)
            pygame.transform.smoothscale(native_s, (EXPORT_W, EXPORT_H), scaled_surf)
            proc.stdin.write(pygame.image.tobytes(scaled_surf, "RGB"))
            if (f_idx + 1) % (FPS * 10) == 0 or f_idx + 1 == total_frames:
                print(
                    f"  Frame {f_idx + 1}/{total_frames} "
                    f"({renderer.last_environment} / {renderer.last_gait_state})"
                )
        proc.stdin.close()
        ret = proc.wait()

    pygame.quit()
    if ret == 0:
        print(f"Wrote MP4 video: {out_file}")
    return int(ret)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Pacific Meadow 3D Jumping Mouse Visualizer")
    parser.add_argument("--track", default=TRACK_ID, help="Track name (default: pacific_meadow)")
    parser.add_argument("--export-video", action="store_true", help="Export 1280x960 @ 30 FPS MP4")
    parser.add_argument("--output", default=None, help="Optional custom output MP4 path")
    parser.add_argument(
        "--duration",
        "--max-duration",
        dest="duration",
        type=float,
        default=None,
        help="Optional max export seconds",
    )
    return parser.parse_args()


def main() -> int:
    """Standalone CLI entrypoint."""
    args = _parse_args()
    if args.export_video:
        return export_video(args.track, output_path=args.output, max_duration=args.duration)
    return run_visualizer(args.track)


if __name__ == "__main__":
    sys.exit(main())
