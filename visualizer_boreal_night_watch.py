#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright 2026 Dustin Massop
"""3D low-poly Great Grey Owl night-watch visualizer & MP4 exporter for Boreal Night Watch.

Scene A is a dense boreal conifer forest where the owl roosts on a snag branch; Scene B is a
moonlit sub-alpine meadow (Bars 49-64 breakdown plus brief drop-in cuts) where the owl glides,
hovers, listens and drops softly toward scurrying voles.  Heavy structural motion follows `1x`
beat phase + bass/pad envelopes; fast accents follow `2x` double-time phase + lead/high flux.
"""
# pylint: disable=too-many-lines,no-member

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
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
from visualizer_obsidian_dune import LowPolyMesh

NATIVE_W: int = 480
NATIVE_H: int = 360
PREVIEW_W: int = 960
PREVIEW_H: int = 720
PREVIEW_FPS: int = 60
EXPORT_W: int = 1280
EXPORT_H: int = 960
FPS: int = 30

TRACK_ID: str = "boreal_night_watch"
ROOST_YAW: float = 3.0  # owl faces the camera, turned slightly toward screen-right
HEAD_YAW_OPTIONS: tuple[float, ...] = (-1.92, -0.96, 0.0, 0.96, 1.92)  # +/-110 deg, +/-55 deg
HEAD_YAW_WEIGHTS: tuple[float, ...] = (0.18, 0.12, 0.40, 0.12, 0.18)

DEFAULT_MEADOW_CUTS: tuple[tuple[int, int, str], ...] = (
    (21, 22, "drop_in"),
    (45, 46, "drop_in"),
    (49, 64, "breakdown_hunt"),
    (77, 78, "drop_in"),
)
DEFAULT_SECTION_STARTS: tuple[int, ...] = (1, 13, 29, 49, 65, 81)
BAT_WINDOWS: tuple[tuple[float, float], ...] = (
    (5.0, 7.5), (33.0, 35.5), (53.0, 55.0), (69.0, 71.5), (85.0, 87.0),
)

# ---------------------------------------------------------------------------
# Small math helpers
# ---------------------------------------------------------------------------


def _smoothstep(e0: float, e1: float, x: float) -> float:
    if e1 <= e0:
        return 1.0 if x >= e1 else 0.0
    t = max(0.0, min(1.0, (x - e0) / (e1 - e0)))
    return t * t * (3.0 - 2.0 * t)


def _lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


def rot_x(a: float) -> np.ndarray:
    """Rotation matrix about +X."""
    c, s = math.cos(a), math.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]], dtype=np.float32)


def rot_y(a: float) -> np.ndarray:
    """Rotation matrix about +Y (forward (0,0,1) -> (sin a, 0, cos a))."""
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], dtype=np.float32)


def rot_z(a: float) -> np.ndarray:
    """Rotation matrix about +Z."""
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=np.float32)


def _unit(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-8 else v


def _shade(col: tuple[int, int, int], k: float) -> tuple[int, int, int]:
    return (
        int(max(0, min(255, col[0] * k))),
        int(max(0, min(255, col[1] * k))),
        int(max(0, min(255, col[2] * k))),
    )


# ---------------------------------------------------------------------------
# Mesh helpers (built on obsidian_dune's LowPolyMesh container)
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
    shade: float = 0.22,
    rim: float = 0.30,
    bias: float = 0.0,
) -> None:
    """Append a flat-shaded low-poly ellipsoid (pole-to-pole ring tessellation)."""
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
            ph = 2.0 * math.pi * k / sides + 0.4 * j
            p = np.array([rr * math.cos(ph), ry, rr * math.sin(ph)]) * rad
            row.append(mesh.add_v(*(_xf(p, rot, cen))))
        ring_idx.append(row)
    for k in range(sides):
        kn = (k + 1) % sides
        mesh.add_tri(top, ring_idx[0][kn], ring_idx[0][k], _shade(color, 1.0 + 0.10),
                     rim=rim, bias=bias)
        for j in range(rings - 1):
            col = _shade(color, 1.06 - shade * (j + 1) / rings + (0.05 if k % 2 else -0.03))
            mesh.add_quad(ring_idx[j][k], ring_idx[j][kn], ring_idx[j + 1][kn],
                          ring_idx[j + 1][k], col, rim=rim, bias=bias)
        mesh.add_tri(bot, ring_idx[-1][k], ring_idx[-1][kn], _shade(color, 1.0 - shade),
                     rim=rim, bias=bias)


def _xf(p: np.ndarray, rot: np.ndarray | None, cen: np.ndarray) -> np.ndarray:
    q = np.asarray(p, dtype=np.float32)
    if rot is not None:
        q = rot @ q
    return q + cen


def add_disc(  # pylint: disable=too-many-arguments,too-many-locals
    mesh: LowPolyMesh,
    center: np.ndarray,
    radius_x: float,
    radius_y: float,
    color: tuple[int, int, int],
    *,
    sides: int = 10,
    bias: float = 0.0,
    emissive: bool = False,
    rim: float = 0.1,
) -> None:
    """Append a vertical (XY-plane) triangle-fan disc facing +Z."""
    c = mesh.add_v(*center)
    ring = [
        mesh.add_v(
            center[0] + radius_x * math.cos(2 * math.pi * k / sides),
            center[1] + radius_y * math.sin(2 * math.pi * k / sides),
            center[2],
        )
        for k in range(sides)
    ]
    for k in range(sides):
        mesh.add_tri(
            c, ring[k], ring[(k + 1) % sides], color,
            emissive=emissive, rim=rim, bias=bias,
        )


def add_feather(  # pylint: disable=too-many-arguments,too-many-positional-arguments,too-many-locals
    mesh: LowPolyMesh,
    base: np.ndarray,
    direction: np.ndarray,
    normal_hint: np.ndarray,
    length: float,
    width: float,
    color: tuple[int, int, int],
    *,
    bias: float = 0.0,
) -> None:
    """Append a tapered 3-triangle feather blade starting at ``base``."""
    d = _unit(np.asarray(direction, dtype=np.float32))
    perp = np.cross(d, normal_hint)
    if float(np.linalg.norm(perp)) < 1e-5:
        perp = np.cross(d, np.array([0.0, 0.0, 1.0], dtype=np.float32))
    perp = _unit(perp.astype(np.float32))
    hw = width * 0.5
    b0 = mesh.add_v(*(base - perp * hw))
    b1 = mesh.add_v(*(base + perp * hw))
    m_pt = base + d * length * 0.68
    m0 = mesh.add_v(*(m_pt - perp * hw * 0.95))
    m1 = mesh.add_v(*(m_pt + perp * hw * 0.95))
    tip = mesh.add_v(*(base + d * length))
    mesh.add_tri(b0, b1, m1, color, rim=0.25, bias=bias)
    mesh.add_tri(b0, m1, m0, _shade(color, 0.94), rim=0.25, bias=bias)
    mesh.add_tri(m0, m1, tip, _shade(color, 1.10), rim=0.30, bias=bias)


def add_cone(  # pylint: disable=too-many-arguments,too-many-positional-arguments,too-many-locals
    mesh: LowPolyMesh,
    base: tuple[float, float, float],
    height: float,
    radius: float,
    sides: int,
    color: tuple[int, int, int],
    *,
    droop: float = 0.0,
    twist: float = 0.0,
) -> None:
    """Append a faceted cone (conifer bough tier); ``droop`` lowers the rim edge."""
    bx, by, bz = base
    apex = mesh.add_v(bx, by + height, bz)
    ring = [
        mesh.add_v(
            bx + radius * math.cos(2 * math.pi * k / sides + twist),
            by - droop * (0.5 + 0.5 * math.sin(k * 2.1)),
            bz + radius * math.sin(2 * math.pi * k / sides + twist),
        )
        for k in range(sides)
    ]
    for k in range(sides):
        col = _shade(color, 0.86 + 0.20 * (k % 3) / 2.0)
        mesh.add_tri(ring[k], ring[(k + 1) % sides], apex, col, rim=0.18)


# ---------------------------------------------------------------------------
# Audio features (multi-rate 1x / 2x)
# ---------------------------------------------------------------------------


@dataclass
class BorealAudioData:  # pylint: disable=too-many-instance-attributes
    """Precomputed per-frame beat phases and stem-aware envelopes."""

    duration_sec: float
    total_frames: int
    fps: int
    bpm: float
    beat_1x: np.ndarray
    beat_2x: np.ndarray
    bar_float: np.ndarray
    bass_rms: np.ndarray
    drums_rms: np.ndarray
    drums_flux: np.ndarray
    lead_rms: np.ndarray
    lead_flux: np.ndarray
    rhodes_rms: np.ndarray
    high_flux: np.ndarray
    total_bars: int = 92
    loaded_stems: tuple[str, ...] = ()
    cuts: tuple[tuple[int, int, str], ...] = DEFAULT_MEADOW_CUTS
    section_starts: tuple[int, ...] = DEFAULT_SECTION_STARTS


def _frame_matrix(mono: np.ndarray, total_frames: int, hop: int) -> np.ndarray:
    need = total_frames * hop
    pad = np.zeros(need, dtype=np.float32)
    n = min(need, mono.shape[0])
    pad[:n] = mono[:n]
    return pad.reshape(total_frames, hop)


def _norm(arr: np.ndarray, pct: float = 97.0) -> np.ndarray:
    pv = float(np.percentile(arr, pct)) if arr.size else 1.0
    return np.clip(arr / max(1e-6, pv), 0.0, 1.0).astype(np.float32)


def _stem_envelopes(
    mono: np.ndarray | None, total_frames: int, hop: int
) -> tuple[np.ndarray, np.ndarray] | None:
    """Return normalized ``(rms, positive_flux)`` for a stem, or None if unavailable."""
    if mono is None or mono.shape[0] == 0:
        return None
    mat = _frame_matrix(mono, total_frames, hop)
    raw = np.sqrt(np.mean(mat * mat, axis=1)).astype(np.float32)
    prev = np.concatenate(([0.0], raw[:-1])).astype(np.float32)
    flux = np.maximum(0.0, raw - prev * 0.72)
    return _norm(raw, 97.0), _norm(flux, 98.0)


def extract_boreal_audio_data(  # pylint: disable=too-many-arguments,too-many-locals
    master_mono: np.ndarray,
    sr: int,
    amap: dict,
    *,
    fps: int = FPS,
    bass_mono: np.ndarray | None = None,
    drums_mono: np.ndarray | None = None,
    lead_mono: np.ndarray | None = None,
    rhodes_mono: np.ndarray | None = None,
) -> BorealAudioData:
    """Compute deterministic 1x/2x beat phases and envelopes from master + available stems."""
    v_fps = max(1, int(fps))
    duration = master_mono.shape[0] / float(max(1, sr))
    total_frames = max(1, int(round(duration * v_fps)))
    hop = max(1, int(round(sr / float(v_fps))))
    spb = float(amap.get("samples_per_beat", sr * 60.0 / float(amap.get("bpm", 82.0))))
    t_arr = np.arange(total_frames, dtype=np.float64) / float(v_fps)
    beat_1x = (t_arr * sr / spb).astype(np.float32)
    bpb = float(amap.get("beats_per_bar", 4))
    bar_float = (1.0 + beat_1x / bpb).astype(np.float32)

    mat = _frame_matrix(master_mono, total_frames, hop)
    spec = np.abs(np.fft.rfft(mat, axis=1))
    freqs = np.fft.rfftfreq(hop, d=1.0 / float(sr))
    lo = spec[:, freqs < 145.0].mean(axis=1) if np.any(freqs < 145.0) else np.zeros(total_frames)
    mid = spec[:, (freqs >= 240.0) & (freqs < 2000.0)].mean(axis=1)
    hi = spec[:, freqs >= 2400.0].mean(axis=1)
    hi_prev = np.concatenate(([0.0], hi[:-1]))
    high_flux = _norm(np.maximum(0.0, hi - hi_prev * 0.68), 98.0)

    loaded: list[str] = []

    def pick(name: str, stem: np.ndarray | None, fb_rms: np.ndarray):
        env = _stem_envelopes(stem, total_frames, hop)
        if env is None:
            fb_flux = _norm(np.maximum(0.0, np.diff(fb_rms, prepend=fb_rms[0])), 98.0)
            return fb_rms.astype(np.float32), fb_flux
        loaded.append(name)
        return env

    bass_rms, _ = pick("bass", bass_mono, _norm(lo, 96.5))
    drums_rms, drums_flux = pick("drums_lofi", drums_mono, _norm(hi, 97.0))
    lead_rms, lead_flux = pick("wistful_lead", lead_mono, _norm(mid, 97.0))
    rhodes_rms, _ = pick("rhodes_chords", rhodes_mono, _norm(mid, 97.0))
    bass_rms = np.convolve(bass_rms, np.ones(6, dtype=np.float32) / 6.0, mode="same").astype(
        np.float32
    )

    cuts_raw = amap.get("meadow_cuts")
    if cuts_raw:
        cuts = tuple((int(c["start_bar"]), int(c["end_bar"]), str(c["kind"])) for c in cuts_raw)
    else:
        cuts = DEFAULT_MEADOW_CUTS
    sec_starts = (
        tuple(int(s["start_bar"]) for s in amap.get("sections", [])) or DEFAULT_SECTION_STARTS
    )
    return BorealAudioData(
        duration_sec=duration,
        total_frames=total_frames,
        fps=v_fps,
        bpm=float(amap.get("bpm", 82.0)),
        beat_1x=beat_1x,
        beat_2x=(beat_1x * 2.0).astype(np.float32),
        bar_float=bar_float,
        bass_rms=bass_rms,
        drums_rms=drums_rms,
        drums_flux=drums_flux,
        lead_rms=lead_rms,
        lead_flux=lead_flux,
        rhodes_rms=rhodes_rms,
        high_flux=high_flux,
        total_bars=int(amap.get("total_bars", 92)),
        loaded_stems=tuple(loaded),
        cuts=cuts,
        section_starts=sec_starts,
    )


# ---------------------------------------------------------------------------
# Owl choreography simulation (deterministic, precomputed per frame)
# ---------------------------------------------------------------------------


@dataclass
class OwlState:  # pylint: disable=too-many-instance-attributes
    """Per-frame owl pose + scene selection."""

    scene: str = "forest"
    pose: str = "roost"
    pos: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float32))
    body_yaw: float = ROOST_YAW
    body_pitch: float = 0.0
    body_roll: float = 0.0
    head_yaw: float = 0.0
    head_pitch: float = 0.0
    head_roll: float = 0.0
    bob: float = 0.0
    breath: float = 0.0
    blink: float = 0.0
    wing_fold: float = 1.0
    wing_flap: float = 0.0
    wing_lift_l: float = 0.0
    wing_lift_r: float = 0.0
    tail_spread: float = 0.2
    tail_pitch: float = 0.0
    grip: float = 1.0
    preen: float = 0.0
    preen_side: int = 1
    shake: float = 0.0
    arrival: float = 0.0
    meadow_b: float = 0.0
    meadow_kind: str = ""
    fade: float = 1.0


@dataclass
class OwlSim:
    """Precomputed owl states per frame plus preen windows and scene cut frames."""

    states: list[OwlState]
    preen_windows: list[tuple[float, float, int]]
    cut_frames: list[int]


ROOST_POS = np.array([0.0, 1.285, -0.02], dtype=np.float32)


def _meadow_pose(kind: str, b: float, beat_1x: float) -> dict:  # pylint: disable=too-many-locals,too-many-statements,too-many-branches
    """Meadow flight script. ``b`` = bars since the cut began."""
    flap_slow = math.sin(2 * math.pi * beat_1x * 0.5)  # one wingbeat per two beats (slow-motion)
    d: dict = {"pose": "glide", "fold": 0.0, "pitch": 0.0, "roll": 0.0, "head_roll": 0.0,
               "head_pitch": 0.0, "grip": 0.0, "tail_pitch": 0.1, "tail_spread": 0.7,
               "flap": 0.55 * flap_slow + 0.25}
    if kind == "drop_in":
        u = _smoothstep(0.0, 2.0, b)
        d["pos"] = (_lerp(5.2, -4.6, u), 1.12 + 0.07 * math.sin(b * 2.6), _lerp(4.2, 3.6, u))
        d["yaw"] = _lerp(4.32, 4.0, u)
        d["roll"] = 0.14 * math.sin(b * 2.0)
        d["head_roll"] = 0.30 * _smoothstep(0.7, 1.1, b) * (1 - _smoothstep(1.3, 1.7, b))
        d["head_pitch"] = -0.20 * _smoothstep(0.7, 1.1, b) * (1 - _smoothstep(1.3, 1.7, b))
        return d
    if b < 5.0:  # A: silent glide in over the grass
        u = _smoothstep(0.0, 5.0, b)
        d["pos"] = (_lerp(6.0, -0.4, u), 1.15 + 0.07 * math.sin(b * 1.7), _lerp(4.6, 3.7, u))
        d["yaw"] = _lerp(4.32, 3.9, u)
        d["roll"] = 0.12 * math.sin(b * 1.3)
    elif b < 9.0:  # B: arc and turn to face the field
        u = _smoothstep(5.0, 9.0, b)
        d["pos"] = (_lerp(-0.4, -2.0, u), 1.12 - 0.08 * u, 3.7)
        d["yaw"] = _lerp(3.9, 3.0, u)
        d["flap"] = (0.50 - 0.12 * u) * flap_slow + 0.22
        d["pitch"] = 0.30 * u
    elif b < 12.5:  # C: hover and listen, facial disc tilted
        u = _smoothstep(9.0, 10.0, b)
        d["pose"] = "hover"
        d["pos"] = (-2.0, 1.02 + 0.05 * math.sin(b * 2.2), 3.7)
        d["yaw"] = 3.0
        d["pitch"] = 0.34
        d["flap"] = 0.34 * flap_slow + 0.30
        d["head_roll"] = 0.50 * math.sin(b * 1.1) * u
        d["head_pitch"] = -0.38 * u
        d["tail_pitch"] = 0.55
        d["tail_spread"] = 0.9
    elif b < 14.5:  # D: drop softly toward the rodent
        u = _smoothstep(12.5, 14.5, b)
        d["pose"] = "dive"
        d["pos"] = (_lerp(-2.0, -2.6, u), _lerp(1.0, 0.25, u), _lerp(3.7, 3.1, u))
        d["yaw"] = _lerp(3.0, 3.7, u)
        d["pitch"] = _lerp(0.34, -0.45, u)
        d["flap"] = _lerp(0.4, 0.95, u)
        d["fold"] = 0.08
        d["head_pitch"] = -0.40
        d["tail_pitch"] = _lerp(0.55, 0.0, u)
    elif b < 15.3:  # E: settle into the tall grass
        u = _smoothstep(14.5, 15.3, b)
        d["pose"] = "pounce"
        d["pos"] = (-2.6, _lerp(0.25, 0.17, u), 3.1)
        d["yaw"] = 3.7
        d["pitch"] = _lerp(-0.45, -0.1, u)
        d["flap"] = _lerp(0.95, 0.55, u)
        d["fold"] = _lerp(0.08, 0.45, u)
        d["head_pitch"] = -0.35
    else:  # F: lift off and depart toward the forest
        u = _smoothstep(15.3, 16.0, b)
        d["pose"] = "depart"
        d["pos"] = (_lerp(-2.6, -4.6, u), _lerp(0.17, 1.1, u), _lerp(3.1, 3.5, u))
        d["yaw"] = _lerp(3.7, 5.03, u)
        d["flap"] = 0.7 * math.sin(2 * math.pi * beat_1x * 0.75) + 0.4
        d["pitch"] = 0.2 * u
    return d


def _cut_for_bar(
    bar_pos: float, cuts: tuple[tuple[int, int, str], ...]
) -> tuple[int, int, str] | None:
    for c in cuts:
        if c[0] <= bar_pos < c[1] + 1:
            return c
    return None


def simulate_owl(audio: BorealAudioData) -> OwlSim:  # pylint: disable=too-many-locals,too-many-statements,too-many-branches
    """Precompute roosting, head-snap, preen, shake, meadow flight and landing for every frame."""
    nf, fps = audio.total_frames, audio.fps
    rng = np.random.default_rng(8204)
    n_beats = int(audio.beat_1x[-1]) + 4

    # Head-yaw schedule: change targets only on beat boundaries (1x subdivision snap-and-hold)
    targets = np.zeros(n_beats + 1, dtype=np.float32)
    weights = np.array(HEAD_YAW_WEIGHTS, dtype=np.float64)
    weights /= weights.sum()
    cur = 0.0
    for k in range(n_beats + 1):
        bar_pos = 1.0 + k / 4.0
        sec_i = (
            max(i for i, s in enumerate(audio.section_starts) if s <= bar_pos)
            if bar_pos >= 1 else 0
        )
        p_move = (0.18, 0.28, 0.40, 0.34, 0.46, 0.20)[min(sec_i, 5)]
        if k % 2 == 0 and rng.random() < p_move:
            cur = float(rng.choice(HEAD_YAW_OPTIONS, p=weights))
        targets[k] = cur

    # Preen windows on 2-bar_pos lead phrases (+ periodic fallback), forest scene only
    windows: list[tuple[float, float, int]] = []
    last_end = -99.0
    side = 1
    phrase_beats = 8
    for ph in range(1, n_beats // phrase_beats):
        s_beat = ph * phrase_beats
        bar_pos = 1.0 + s_beat / 4.0
        if (
            bar_pos < 6.0
            or _cut_for_bar(bar_pos, audio.cuts)
            or _cut_for_bar(bar_pos + 1.7, audio.cuts)
        ):
            continue
        f0 = int(s_beat * audio.fps * 60.0 / audio.bpm)
        f1 = min(nf, f0 + int(4 * audio.fps * 60.0 / audio.bpm))
        if f0 >= nf:
            break
        flux = float(audio.lead_flux[f0:f1].max()) if f1 > f0 else 0.0
        due = flux > 0.55 or (ph % 3 == 2)
        if due and s_beat - last_end >= 14:
            windows.append((float(s_beat), 6.0, side))
            side = -side
            last_end = s_beat + 6.0

    # Blink schedule (seconds): start times + durations
    blink_times: list[float] = []
    t_b = 1.6
    while t_b < audio.duration_sec:
        blink_times.append(t_b)
        t_b += 3.2 + 2.4 * float(rng.random())
    blink_arr = np.array(blink_times, dtype=np.float64)

    cut_frames: list[int] = []
    for s_bar, _, _ in audio.cuts:
        cut_frames.append(int(round((s_bar - 1) * 4 * 60.0 / audio.bpm * fps)))
    boundaries = cut_frames + [
        int(round(c[1] * 4 * 60.0 / audio.bpm * fps)) for c in audio.cuts
    ]
    states: list[OwlState] = []
    shake_starts = [
        int(round((b - 1) * 4 * 60.0 / audio.bpm * fps)) for b in audio.section_starts if b > 1
    ]
    prev_scene = "forest"
    scene_change_frame = -10_000
    arrival_dur = 2.4
    for f in range(nf):
        t = f / float(fps)
        b1 = float(audio.beat_1x[f])
        b2 = float(audio.beat_2x[f])
        bar_pos = float(audio.bar_float[f])
        bass = float(audio.bass_rms[f])
        cut = _cut_for_bar(bar_pos, audio.cuts)
        st = OwlState()
        st.breath = (0.5 + 0.5 * math.sin(2 * math.pi * b1 / 4.0)) * (0.55 + 0.45 * bass)
        st.bob = 0.011 * math.sin(2 * math.pi * b1 + 0.6) * (0.4 + 0.6 * float(audio.drums_rms[f]))
        scene = "meadow" if cut else "forest"
        if scene != prev_scene:
            scene_change_frame = f
            prev_scene = scene
        # 1x head snap-and-hold
        k = int(b1)
        frac = b1 - k
        prev_t = float(targets[max(0, k - 1)])
        cur_t = float(targets[min(len(targets) - 1, k)])
        head_yaw = prev_t + (cur_t - prev_t) * _smoothstep(0.0, 0.30, frac)
        head_roll = 0.05 * math.sin(math.pi * b1)
        head_pitch = 0.025 * math.sin(2 * math.pi * b1 + 1.1)
        # Blink (squinty/sleepy during Dusk Perch)
        sleepy = 0.30 if bar_pos < 13 else 0.0
        bl = 0.0
        if blink_arr.size:
            j = int(np.searchsorted(blink_arr, t, side="right")) - 1
            if j >= 0:
                dt_b = t - blink_arr[j]
                dur_b = 0.34 if bar_pos < 13 else 0.20
                if dt_b < dur_b:
                    bl = math.sin(math.pi * dt_b / dur_b)
        st.blink = max(sleepy, bl)

        if scene == "meadow" and cut is not None:
            b_off = bar_pos - cut[0]
            pm = _meadow_pose(cut[2], b_off, b1)
            st.scene = "meadow"
            st.pose = pm["pose"]
            st.pos = np.array(pm["pos"], dtype=np.float32)
            st.body_yaw = pm["yaw"]
            st.body_pitch = pm["pitch"]
            st.body_roll = pm["roll"]
            st.wing_fold = pm["fold"]
            st.wing_flap = pm["flap"]
            st.grip = pm["grip"]
            st.tail_pitch = pm["tail_pitch"]
            st.tail_spread = pm["tail_spread"]
            st.head_yaw = 0.35 * (head_yaw / 1.92) if pm["pose"] in ("hover", "dive") else 0.0
            st.head_roll = pm["head_roll"]
            st.head_pitch = pm["head_pitch"]
            st.meadow_b = b_off
            st.meadow_kind = cut[2]
            st.blink = 0.0 if pm["pose"] in ("hover", "dive", "glide") else st.blink
        else:
            st.scene = "forest"
            st.pose = "roost"
            st.pos = ROOST_POS.copy()
            st.head_yaw, st.head_roll, st.head_pitch = head_yaw, head_roll, head_pitch
            if abs(head_yaw) > 0.5:
                st.pose = "head_turn"
            # Preening on 2x lead/pluck phrases
            for w_s, w_d, w_side in windows:
                if w_s <= b1 < w_s + w_d:
                    e = (
                        _smoothstep(w_s, w_s + 0.7, b1)
                        * (1.0 - _smoothstep(w_s + w_d - 0.7, w_s + w_d, b1))
                    )
                    nib = math.sin(2 * math.pi * b2) * (0.6 + 0.4 * float(audio.lead_flux[f]))
                    st.preen, st.preen_side = e, w_side
                    st.head_yaw = _lerp(head_yaw, w_side * 1.95, e)
                    st.head_pitch = _lerp(head_pitch, -0.78 + 0.13 * nib, e)
                    st.head_roll = _lerp(head_roll, -w_side * 0.22, e)
                    if e > 0.3:
                        st.pose = "preen"
                    if w_side > 0:
                        st.wing_lift_l = 0.16 * e
                    else:
                        st.wing_lift_r = 0.16 * e
                    break
            # Landing back on the branch after a meadow cut
            since = (f - scene_change_frame) / float(fps)
            if scene_change_frame >= 0 and since < arrival_dur and f > 5:
                a = 1.0 - _smoothstep(0.0, arrival_dur, since)
                a_ease = a * a
                st.arrival = a
                st.pose = "land"
                st.pos = ROOST_POS + np.array(
                    [-1.6 * a, 0.75 * a_ease + 0.12 * math.sin(a * 3.1), -0.1 * a],
                    dtype=np.float32,
                )
                st.body_yaw = _lerp(ROOST_YAW, 2.13, a)
                st.body_pitch = -0.25 * a
                st.wing_fold = 1.0 - min(1.0, a * 1.4)
                st.wing_flap = (0.7 * math.sin(2 * math.pi * 2.3 * since) + 0.35) * a
                st.grip = 1.0 - a
                st.tail_spread = _lerp(0.2, 0.9, a)
                st.tail_pitch = 0.5 * a
                st.head_yaw = head_yaw * (1.0 - a)
            # Shake-out of ruffled feathers on section transitions and after landing
            shake = 0.0
            for s_f in shake_starts:
                if (
                    0 <= f - s_f < 2.2 * fps
                    and not _cut_for_bar(audio.section_starts[0], audio.cuts)
                ):
                    shake = max(shake, math.exp(-(f - s_f) / (0.7 * fps)))
            since_land = (f - scene_change_frame) / float(fps) - arrival_dur
            if scene_change_frame > 0 and 0 <= since_land < 2.0:
                shake = max(shake, math.exp(-since_land / 0.7))
            st.shake = shake
        # Gentle dip-through-dusk around scene cuts (calm, no flashes)
        fade = 1.0
        for cf in boundaries:
            d_f = f - cf
            if 0 <= d_f < 9:
                fade = min(fade, 0.45 + 0.55 * d_f / 9.0)
            elif -4 <= d_f < 0:
                fade = min(fade, 1.0 - 0.45 * (d_f + 4) / 4.0)
        st.fade = fade
        states.append(st)
    return OwlSim(states=states, preen_windows=windows, cut_frames=cut_frames)


# ---------------------------------------------------------------------------
# Articulated Great Grey Owl rig
# ---------------------------------------------------------------------------

OWL_BODY = (118, 110, 100)
OWL_CHEST = (150, 140, 126)
OWL_CHEST_LT = (168, 160, 144)
OWL_WING_DK = (86, 78, 72)
OWL_WING_MD = (112, 104, 94)
OWL_WING_LT = (138, 128, 114)
DISC_COLORS = ((160, 150, 136), (116, 108, 98), (170, 160, 146), (96, 88, 80))


def _wing_feathers(  # pylint: disable=too-many-arguments,too-many-positional-arguments,too-many-locals
    mesh: LowPolyMesh, sgn: float, fold: float, flap: float, lift: float, shake: float
) -> None:
    """Fan of primaries/secondaries + covert layers; ``fold`` 0 = spread, 1 = tucked."""
    fold = float(np.clip(fold - lift, 0.0, 1.0))
    shoulder = np.array([0.17 * sgn, 0.50, 0.02], dtype=np.float32)
    rz = rot_z(flap * sgn)
    n_f = 8
    for i in range(n_f):
        u = i / (n_f - 1)
        psi = -0.55 + 0.95 * u
        spread_dir = np.array([sgn * math.cos(psi), 0.0, math.sin(psi)], dtype=np.float32)
        spread_dir = rz @ spread_dir
        fold_dir = _unit(
            np.array([sgn * (0.05 + 0.03 * u), -0.14 - 0.04 * u, -1.0], dtype=np.float32)
        )
        dirv = _unit(spread_dir * (1.0 - fold) + fold_dir * fold)
        base_open = shoulder + rz @ np.array(
            [sgn * (0.06 + 0.16 * u), 0.0, -0.03 * u], dtype=np.float32
        )
        base_fold = shoulder + np.array(
            [sgn * 0.035, -0.04 * u - 0.03, -0.11 * u], dtype=np.float32
        )
        base = base_open * (1.0 - fold) + base_fold * fold
        nrm = _unit(np.array([0.0, 1.0, 0.0], dtype=np.float32) * (1.0 - fold)
                    + np.array([sgn, 0.2, 0.0], dtype=np.float32) * fold)
        length = 0.30 + 0.12 * u + 0.02 * math.sin(shake * 9.0 + i)
        col = OWL_WING_DK if i % 2 == 0 else OWL_WING_MD
        add_feather(mesh, base, dirv, nrm, length, 0.095, col, bias=0.01 * i)
    # Covert layers (overlapping lighter scales near the shoulder)
    for j in range(5):
        u = j / 4.0
        cov_open = shoulder + rz @ np.array([sgn * (0.04 + 0.12 * u), 0.02, 0.0], dtype=np.float32)
        cov_fold = shoulder + np.array(
            [sgn * 0.045, -0.02 - 0.06 * u, -0.04 - 0.07 * u], dtype=np.float32
        )
        base = cov_open * (1.0 - fold) + cov_fold * fold
        d_open = rz @ np.array([sgn * 0.9, 0.0, -0.4 + 0.5 * u], dtype=np.float32)
        d_fold = np.array([sgn * 0.04, -0.2, -1.0], dtype=np.float32)
        dirv = _unit(d_open * (1.0 - fold) + d_fold * fold)
        nrm = np.array([sgn * fold, 1.0 - fold + 0.2, 0.0], dtype=np.float32)
        add_feather(
            mesh, base + np.array([0, 0.012, 0], dtype=np.float32), dirv, nrm,
            0.17 + 0.03 * u, 0.12, OWL_WING_LT if j % 2 == 0 else OWL_CHEST,
            bias=-0.05 - 0.01 * j,
        )


def build_owl_mesh(state: OwlState, t_sec: float) -> LowPolyMesh:  # pylint: disable=too-many-locals,too-many-statements
    """Build the articulated low-poly Great Grey Owl in world pose for ``state``."""
    m = LowPolyMesh()
    breath = 1.0 + 0.045 * state.breath
    puff = 1.0 + 0.10 * state.shake * abs(math.sin(t_sec * 24.0))
    # --- body + layered chest plumage ---
    body = LowPolyMesh()
    add_ellipsoid(body, (0.0, 0.30, 0.0), (0.255 * breath * puff, 0.28, 0.230 * breath * puff),
                  OWL_BODY, rings=3, sides=8)
    for i, (cy, rx, col) in enumerate(((0.43, 0.15, OWL_CHEST_LT), (0.32, 0.17, OWL_CHEST),
                                       (0.22, 0.15, OWL_CHEST_LT))):
        add_ellipsoid(body, (0.0, cy, 0.105 * breath), (rx * breath, 0.075, 0.095), col,
                      rings=2, sides=6, bias=-0.03 * (i + 1), rim=0.35)
    for sx in (-0.08, -0.04, 0.0, 0.04, 0.08):  # soft dark chest streaks
        a = body.add_v(sx, 0.47, 0.20 * breath)
        b_ = body.add_v(sx + 0.014, 0.47, 0.20 * breath)
        c = body.add_v(sx + 0.007, 0.37 - abs(sx) * 0.6, 0.215 * breath)
        body.add_tri(a, b_, c, (104, 94, 84), bias=-0.08)
    # --- legs / feet ---
    for sgn in (-1.0, 1.0):
        add_ellipsoid(body, (0.07 * sgn, 0.10, 0.02), (0.055, 0.10, 0.055), (176, 160, 128),
                      rings=2, sides=6, rim=0.2)
        for tx in (-1.0, 0.0, 1.0):
            p0 = np.array([0.07 * sgn, 0.025, 0.05], dtype=np.float32)
            tuck = 1.0 - state.grip
            p1 = p0 + np.array([0.02 * tx, -0.012, 0.075], dtype=np.float32)
            p1_tuck = p0 + np.array([0.012 * tx, 0.05, 0.05], dtype=np.float32)
            p1 = p1 * (1.0 - tuck) + p1_tuck * tuck
            body.add_limb(p0, p1, 0.012, 0.007, (196, 182, 138), rim=0.3, bias=-0.02)
    # --- wings ---
    flap = state.wing_flap
    _wing_feathers(body, 1.0, state.wing_fold, flap, state.wing_lift_l, state.shake)
    _wing_feathers(body, -1.0, state.wing_fold, flap, state.wing_lift_r, state.shake)
    # --- tail fan ---
    spread = state.tail_spread
    for i in range(5):
        phi = (i - 2) * 0.17 * (0.45 + spread)
        d = np.array(
            [math.sin(phi), -0.30 - 0.5 * state.tail_pitch, -math.cos(phi)], dtype=np.float32
        )
        add_feather(body, np.array([0.0, 0.16, -0.17], dtype=np.float32), d,
                    np.array([0.0, 1.0, 0.0], dtype=np.float32), 0.34, 0.085,
                    (82, 74, 68) if i % 2 == 0 else (112, 102, 92), bias=0.02 * i)

    # --- head on articulated neck ---
    neck = np.array([0.0, 0.575 + state.bob, 0.05], dtype=np.float32)
    head = LowPolyMesh()
    add_ellipsoid(head, (0.0, 0.12, 0.0), (0.16, 0.15, 0.115), OWL_BODY, rings=2, sides=8, rim=0.2)
    add_ellipsoid(head, (0.0, -0.02, -0.01), (0.17, 0.07, 0.12), (92, 84, 76), rings=2, sides=8)
    radii = (0.178, 0.146, 0.108, 0.070)
    zs = (0.119, 0.125, 0.131, 0.137)
    for r, z, col, bi in zip(radii, zs, DISC_COLORS, (0.0, -0.05, -0.10, -0.15)):
        add_disc(
            head, np.array([0.0, 0.12, z], dtype=np.float32), r, r * 0.97, col, sides=10, bias=bi
        )
    for sx in (-1.0, 1.0):
        ec = np.array([0.062 * sx, 0.135, 0.141], dtype=np.float32)
        open_f = 1.0 - 0.92 * float(state.blink)
        add_disc(head, ec, 0.027, 0.027 * max(0.08, open_f), (242, 204, 62), sides=8, bias=-0.2)
        add_disc(
            head, ec + np.array([0, 0, 0.002], dtype=np.float32),
            0.012, 0.012 * max(0.08, open_f), (20, 18, 16), sides=6, bias=-0.25,
        )
        lid_h = 0.054 * float(state.blink)
        if lid_h > 0.004:  # eyelid slides down over the eye
            y_top = 0.135 + 0.028
            v = [
                head.add_v(ec[0] - 0.03, y_top, 0.1445),
                head.add_v(ec[0] + 0.03, y_top, 0.1445),
                head.add_v(ec[0] + 0.03, y_top - lid_h, 0.1445),
                head.add_v(ec[0] - 0.03, y_top - lid_h, 0.1445),
            ]
            head.add_quad(v[0], v[1], v[2], v[3], (112, 104, 94), bias=-0.3)
        add_disc(head, np.array([0.055 * sx, 0.19, 0.133], dtype=np.float32), 0.05, 0.012,
                 (70, 62, 56), sides=6, bias=-0.12)  # dark brow arc
    bk = [head.add_v(-0.012, 0.100, 0.142), head.add_v(0.012, 0.100, 0.142),
          head.add_v(0.012, 0.082, 0.144), head.add_v(-0.012, 0.082, 0.144)]
    tip = head.add_v(0.0, 0.060, 0.178)
    for i in range(4):
        head.add_tri(bk[i], bk[(i + 1) % 4], tip, (204, 188, 122), bias=-0.3, rim=0.4)
    for sx in (-1.0, 1.0):  # white bow-tie
        a = head.add_v(0.03 * sx, 0.055, 0.139)
        b_ = head.add_v(0.0, 0.07, 0.140)
        c = head.add_v(0.0, 0.025, 0.139)
        head.add_tri(a, b_, c, (226, 222, 214), bias=-0.2)
    head_rot = rot_y(state.head_yaw) @ rot_x(-state.head_pitch) @ rot_z(state.head_roll)
    head.transform(head_rot, neck)
    body.extend_from(head)
    # ruffled-feather collar around the neck base
    add_ellipsoid(body, (0.0, 0.57, 0.04), (0.19 * puff, 0.06, 0.15 * puff), OWL_CHEST_LT,
                  rings=1, sides=8, bias=-0.04)

    # --- world transform (body yaw / pitch / roll + position) ---
    shake_roll = 0.09 * state.shake * math.sin(t_sec * 34.0)
    rot_body = (
        rot_y(state.body_yaw) @ rot_x(-state.body_pitch) @ rot_z(state.body_roll + shake_roll)
    )
    body.transform(rot_body, state.pos.astype(np.float32))
    m.extend_from(body)
    return m


# ---------------------------------------------------------------------------
# Environment: static meshes (conifers, ridges, logs, branch, meadow) + dynamic arrays
# ---------------------------------------------------------------------------


@dataclass
class StaticMesh:  # pylint: disable=too-many-instance-attributes
    """Compiled static geometry with per-vertex wind-sway weights."""

    verts: np.ndarray
    faces: np.ndarray
    colors: np.ndarray
    emissive: np.ndarray
    rim: np.ndarray
    bias: np.ndarray
    sway_w: np.ndarray
    sway_ph: np.ndarray


class StaticBuilder:
    """Accumulates LowPolyMesh pieces with sway weights into one StaticMesh."""

    def __init__(self) -> None:
        self.mesh = LowPolyMesh()
        self.w: list[float] = []
        self.ph: list[float] = []

    def add(  # pylint: disable=too-many-arguments,too-many-positional-arguments
        self, piece: LowPolyMesh, base_y: float = 0.0, height: float = 1.0,
        flex: float = 0.0, phase: float = 0.0,
    ) -> None:
        """Merge ``piece``; vertex sway weight rises with height above ``base_y``."""
        for v in piece.verts:
            w = flex * min(1.0, max(0.0, (v[1] - base_y) / max(0.1, height))) ** 1.5
            self.w.append(w)
            self.ph.append(phase)
        self.mesh.extend_from(piece)

    def build(self) -> StaticMesh:
        """Compile accumulated meshes and wind-sway weights into a StaticMesh."""
        d = self.mesh.compile()
        return StaticMesh(
            d["verts"], d["faces"], d["colors"], d["emissive"], d["rim"], d["bias"],
            np.array(self.w, dtype=np.float32), np.array(self.ph, dtype=np.float32),
        )


def build_conifer(  # pylint: disable=too-many-arguments,too-many-positional-arguments,too-many-locals
    x: float, z: float, height: float, kind: int, rng: np.random.Generator,
    detail: int, fat: float = 0.30,
) -> LowPolyMesh:
    """Tiered spruce/fir/pine with mossy or snowy boughs and a trunk."""
    m = LowPolyMesh()
    trunk_col = (58, 44, 36)
    r_trunk = 0.06 + 0.012 * height * 0.2
    m.add_limb(np.array([x, 0.0, z], dtype=np.float32),
               np.array([x, height * 0.82, z], dtype=np.float32), r_trunk, r_trunk * 0.35,
               trunk_col, rim=0.1)
    tiers = {2: 3, 1: 4, 0: 6}[detail]
    sides = {2: 5, 1: 6, 0: 7}[detail]
    greens = ((28, 60, 52), (34, 70, 56), (40, 72, 50), (26, 52, 56))
    base_col = greens[kind % 4]
    for k in range(tiers):
        u = k / max(1, tiers - 1)
        y0 = height * (0.16 + 0.60 * u)
        rad = height * (fat - 0.72 * fat * u) * (0.9 + 0.2 * float(rng.random()))
        col = _shade(base_col, 0.85 + 0.35 * u)
        if kind == 3 and u > 0.35:  # mossy / lichen-dusted bough
            col = (60, 82, 58)
        add_cone(m, (x, y0, z), height * 0.30 / max(1, tiers - 2) + 0.45 * rad, rad, sides, col,
                 droop=rad * 0.28, twist=float(rng.random()) * 3.0)
        if kind == 1 and u > 0.25:  # snowy cap
            add_cone(m, (x, y0 + 0.12 * rad, z), height * 0.22 / max(1, tiers - 2), rad * 0.70,
                     sides, (170, 186, 198), droop=0.0, twist=0.4)
    return m


def build_forest_static() -> StaticMesh:  # pylint: disable=too-many-locals,too-many-statements,too-many-branches
    """Scene A: conifer forest, ridges, floor, mossy logs and the snag roost branch."""
    rng = np.random.default_rng(7101)
    sb = StaticBuilder()
    # Layered mountain ridges on the twilit horizon
    for li, (zr, hgt, col) in enumerate(((120.0, 28.0, (70, 82, 112)), (92.0, 20.0, (58, 70, 96)),
                                          (66.0, 14.0, (46, 58, 80)))):
        ridge = LowPolyMesh()
        xs = np.linspace(-110.0, 110.0, 22)
        tops, bots = [], []
        for i, xv in enumerate(xs):
            wave = 0.55 + 0.45 * math.sin(i * 0.9 + li * 2.0) * math.cos(i * 0.37 + li)
            hv = hgt * wave + 4.0 * float(rng.random())
            tops.append(ridge.add_v(xv, hv + 4.0, zr))
            bots.append(ridge.add_v(xv, -4.0, zr))
        for i in range(len(xs) - 1):
            c_r = _shade(col, 0.9 + 0.2 * ((i % 3) / 2))
            ridge.add_quad(bots[i], bots[i + 1], tops[i + 1], tops[i], c_r)
        sb.add(ridge)
    # Forest floor
    floor = LowPolyMesh()
    gx = np.linspace(-26.0, 26.0, 22)
    gz = np.linspace(-3.0, 48.0, 18)
    idx = [
        [floor.add_v(xv, 0.12 * math.sin(xv * 0.7 + zv * 0.4) - 0.02, zv) for xv in gx]
        for zv in gz
    ]
    for j in range(len(gz) - 1):
        for i in range(len(gx) - 1):
            col = (34, 48, 40) if (i + j) % 2 else (40, 56, 44)
            if (i * 7 + j * 3) % 13 == 0:
                col = (96, 112, 124)  # snow patch
            floor.add_quad(
                idx[j][i], idx[j][i + 1], idx[j + 1][i + 1], idx[j + 1][i], col, rim=0.05
            )
    sb.add(floor)
    # Fallen mossy logs
    for lx, lz, ang in ((-2.6, 4.4, 0.35), (2.9, 6.8, -0.5), (-0.6, 9.5, 0.1)):
        log = LowPolyMesh()
        p0 = np.array([lx - 1.3 * math.cos(ang), 0.22, lz - 1.3 * math.sin(ang)], dtype=np.float32)
        p1 = np.array([lx + 1.3 * math.cos(ang), 0.30, lz + 1.3 * math.sin(ang)], dtype=np.float32)
        log.add_limb(p0, p1, 0.24, 0.20, (62, 48, 38), rim=0.1)
        lift = np.array([0, 0.1, 0], dtype=np.float32)
        log.add_limb(p0 + lift, p1 + lift, 0.17, 0.15, (70, 98, 62), rim=0.12, bias=-0.02)
        sb.add(log)
    # Dense multi-depth conifers
    placements: list[tuple[float, float, float, int, int, float, float]] = []
    for _ in range(16):  # near frame trees (clear view corridor behind the owl)
        side = -1.0 if rng.random() < 0.5 else 1.0
        placements.append((
            side * (3.4 + 5.0 * float(rng.random())), 4.5 + 6.0 * float(rng.random()),
            8.0 + 4.0 * float(rng.random()), int(rng.integers(0, 4)), 0, 0.30, 0.17,
        ))
    for _ in range(34):  # mid forest
        tx = float(rng.uniform(-17, 17))
        tx = tx + (2.6 if tx >= 0 else -2.6) if abs(tx) < 2.6 else tx
        placements.append((tx, 9.0 + 12.0 * float(rng.random()),
                           8.0 + 5.0 * float(rng.random()), int(rng.integers(0, 4)), 1, 0.22, 0.22))
    for _ in range(46):  # far silhouettes
        tx = float(rng.uniform(-32, 32))
        tx = tx + (1.6 if tx >= 0 else -1.6) if abs(tx) < 1.6 else tx
        placements.append((tx, 22.0 + 24.0 * float(rng.random()),
                           9.0 + 6.0 * float(rng.random()), int(rng.integers(0, 4)), 2, 0.15, 0.26))
    for (tx, tz, th, kind, det, flex, fat) in placements:
        piece = build_conifer(tx, tz, th, kind, rng, det, fat)
        sb.add(piece, 0.0, th, flex, float(rng.random()) * 6.28)
    # Foreground weathered snag branch with twigs and a broken stub
    br = LowPolyMesh()
    pts = [
        (-4.2, 1.34, 0.1), (-2.0, 1.27, -0.03), (0.0, 1.24, -0.02),
        (1.8, 1.20, 0.0), (3.6, 1.30, 0.12),
    ]
    rads = [0.085, 0.065, 0.055, 0.045, 0.030]
    for i in range(len(pts) - 1):
        br.add_limb(np.array(pts[i], dtype=np.float32), np.array(pts[i + 1], dtype=np.float32),
                    rads[i], rads[i + 1], (92, 80, 68) if i % 2 else (104, 92, 78), rim=0.2)
    for (px, py, pz, dx, dy, dz, r) in ((-1.4, 1.27, -0.03, -0.4, 0.5, 0.1, 0.022),
                                         (1.1, 1.22, 0.0, 0.5, 0.45, 0.12, 0.020),
                                         (2.4, 1.24, 0.03, 0.3, -0.35, 0.1, 0.016),
                                         (-3.0, 1.3, 0.05, -0.3, 0.6, -0.05, 0.02)):
        br.add_limb(
            np.array([px, py, pz], dtype=np.float32),
            np.array([px + dx, py + dy, pz + dz], dtype=np.float32),
            r, r * 0.3, (86, 74, 62),
        )
    sb.add(br)
    return sb.build()


def build_meadow_static() -> StaticMesh:  # pylint: disable=too-many-locals
    """Scene B: sub-alpine meadow ground, conifer borders, ridges, burrow mounds and rocks."""
    rng = np.random.default_rng(7202)
    sb = StaticBuilder()
    for li, (zr, hgt, col) in enumerate(((120.0, 34.0, (78, 90, 122)), (90.0, 24.0, (62, 74, 102)),
                                          (62.0, 16.0, (48, 60, 84)))):
        ridge = LowPolyMesh()
        xs = np.linspace(-110.0, 110.0, 22)
        tops, bots = [], []
        for i, xv in enumerate(xs):
            wave = 0.55 + 0.45 * math.sin(i * 0.8 + li * 1.4 + 1.0) * math.cos(i * 0.31)
            hv = hgt * wave + 3.0 * float(rng.random())
            tops.append(ridge.add_v(xv, hv + 3.0, zr))
            bots.append(ridge.add_v(xv, -4.0, zr))
        for i in range(len(xs) - 1):
            c_r = _shade(col, 0.92 + 0.16 * ((i % 3) / 2))
            ridge.add_quad(bots[i], bots[i + 1], tops[i + 1], tops[i], c_r)
        sb.add(ridge)
    ground = LowPolyMesh()
    gx = np.linspace(-30.0, 30.0, 14)
    gz = np.linspace(-3.0, 40.0, 11)
    idx = [
        [ground.add_v(xv, 0.18 * math.sin(xv * 0.45) * math.cos(zv * 0.35), zv) for xv in gx]
        for zv in gz
    ]
    for j in range(len(gz) - 1):
        for i in range(len(gx) - 1):
            col = (36, 62, 56) if (i + j) % 2 else (42, 70, 60)
            ground.add_quad(
                idx[j][i], idx[j][i + 1], idx[j + 1][i + 1], idx[j + 1][i], col, rim=0.05
            )
    sb.add(ground)
    for (bx, bz) in ((-3.6, 2.2), (-1.2, 3.4), (2.4, 4.2), (4.6, 2.8)):  # burrow mounds
        mound = LowPolyMesh()
        mound.add_octahedron((bx, 0.02, bz), 0.28, (52, 44, 38), scale_y=0.45, rim=0.1)
        mound.add_octahedron((bx, 0.0, bz - 0.14), 0.09, (10, 8, 8), scale_y=0.4, bias=-0.1)
        sb.add(mound)
    for _ in range(14):
        rk = LowPolyMesh()
        rk_pos = (float(rng.uniform(-8, 8)), 0.05, float(rng.uniform(5, 12)))
        rk.add_octahedron(
            rk_pos, 0.2 + 0.2 * float(rng.random()), (74, 78, 88), scale_y=0.6, rim=0.2
        )
        sb.add(rk)
    for side in (-1.0, 1.0):  # conifer borders
        for _ in range(26):
            tx = side * float(rng.uniform(7.0, 24.0))
            tz = float(rng.uniform(3.0, 36.0))
            th = 8.0 + 5.0 * float(rng.random())
            piece = build_conifer(tx, tz, th, int(rng.integers(0, 4)), rng, 1 if tz < 14 else 2)
            sb.add(piece, 0.0, th, 0.2, float(rng.random()) * 6.28)
    for _ in range(26):  # back treeline
        tx = float(rng.uniform(-30, 30))
        th = 9.0 + 5.0 * float(rng.random())
        tz_b = 30.0 + 8.0 * float(rng.random())
        piece = build_conifer(tx, tz_b, th, int(rng.integers(0, 4)), rng, 2)
        sb.add(piece, 0.0, th, 0.15, float(rng.random()) * 6.28)
    return sb.build()


@dataclass
class GrassField:
    """Precomputed blade bases for the swaying meadow."""

    base: np.ndarray
    height: np.ndarray
    phase: np.ndarray
    color: np.ndarray


def build_grass_field(n: int = 760) -> GrassField:
    """Scatter tall-grass blades with a clear nested density toward the camera."""
    rng = np.random.default_rng(7303)
    xs = rng.uniform(-8.5, 8.5, n)
    zs = 0.6 + 13.0 * rng.random(n) ** 1.4
    ys = 0.18 * np.sin(xs * 0.45) * np.cos(zs * 0.35)
    base = np.stack((xs, ys, zs), axis=1).astype(np.float32)
    height = (0.38 + 0.50 * rng.random(n) * (1.0 + 0.2 * zs / 13.0)).astype(np.float32)
    phase = (rng.random(n) * 6.28).astype(np.float32)
    tint = rng.random(n)
    color = np.stack((34 + 26 * tint, 66 + 42 * tint, 56 + 22 * tint), axis=1).astype(np.float32)
    return GrassField(base, height, phase, color)


def sway_static(mesh: StaticMesh, beat_1x: float, bass: float) -> np.ndarray:
    """Return vertices displaced by 1x slow LFO wind plus a bass swell."""
    v = mesh.verts.copy()
    w = mesh.sway_w
    if not np.any(w > 0):
        return v
    lfo = np.sin(2 * math.pi * beat_1x / 8.0 + mesh.sway_ph + v[:, 2] * 0.12)
    swell = 1.0 + 0.7 * bass
    v[:, 0] += w * 0.22 * lfo * swell
    v[:, 2] += w * 0.08 * np.sin(2 * math.pi * beat_1x / 6.0 + mesh.sway_ph * 1.3)
    return v


def grass_arrays(field_: GrassField, beat_1x: float, bass: float) -> tuple[np.ndarray, ...]:
    """Vectorized swaying grass triangles: verts (3N,3), faces, colors."""
    n = field_.base.shape[0]
    wind = np.sin(2 * math.pi * beat_1x / 8.0 + field_.base[:, 0] * 0.55 + field_.base[:, 2] * 0.30)
    wind2 = np.sin(2 * math.pi * beat_1x / 3.0 + field_.phase)
    lean = (0.10 + 0.22 * (0.6 + 0.8 * bass)) * wind + 0.04 * wind2
    tip = field_.base + np.stack(
        (lean * field_.height, field_.height, 0.05 * wind * field_.height), axis=1
    )
    w = 0.028
    a = field_.base + np.array([-w, 0.0, 0.0], dtype=np.float32)
    b = field_.base + np.array([w, 0.0, 0.0], dtype=np.float32)
    verts = np.concatenate((a, b, tip), axis=0).astype(np.float32)
    faces = np.stack(
        (np.arange(n), np.arange(n) + n, np.arange(n) + 2 * n), axis=1
    ).astype(np.int32)
    return verts, faces, field_.color


# ---------------------------------------------------------------------------
# Dynamic props: voles, lichen, fireflies, bats, distant deer
# ---------------------------------------------------------------------------

VOLE_PATHS: tuple[tuple[tuple[float, float], ...], ...] = (
    ((-3.6, 2.2), (-2.6, 2.7), (-1.6, 2.5), (-1.2, 3.4), (-0.4, 3.1)),
    ((2.4, 4.2), (1.5, 4.8), (0.6, 4.4), (1.2, 3.6)),
    ((4.6, 2.8), (3.8, 3.5), (3.0, 3.1), (3.5, 2.4)),
)
HUNT_VOLE_PATH: tuple[tuple[float, float], ...] = (
    (-1.2, 3.4), (-1.9, 3.3), (-2.7, 3.0), (-3.3, 2.6), (-3.6, 2.2),
)


def _path_point(path: tuple[tuple[float, float], ...], s: float) -> tuple[float, float, float]:
    """Point and heading yaw along a polyline at arc-parameter ``s`` (ping-pong)."""
    pts = np.array(path, dtype=np.float64)
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    total = float(seg.sum())
    s_m = s % (2.0 * total)
    fwd = 1.0
    if s_m > total:
        s_m = 2.0 * total - s_m
        fwd = -1.0
    acc = 0.0
    for i, ln in enumerate(seg):
        if s_m <= acc + ln or i == len(seg) - 1:
            u = (s_m - acc) / max(1e-6, ln)
            p = pts[i] + (pts[i + 1] - pts[i]) * min(1.0, u)
            d = (pts[i + 1] - pts[i]) * fwd
            return float(p[0]), float(p[1]), math.atan2(d[0], d[1])
        acc += ln
    return float(pts[-1][0]), float(pts[-1][1]), 0.0


def build_vole(x: float, z: float, yaw: float, scurry: float) -> LowPolyMesh:
    """Tiny low-poly vole/field mouse (body, head, ears, tail), stylized ~1.8x for readability."""
    m = LowPolyMesh()
    rot = rot_y(yaw) * np.float32(1.8)
    cen = np.array([x, 0.0, z], dtype=np.float32)
    fur = (142, 112, 80)
    add_ellipsoid(
        m, (0.0, 0.065, 0.0), (0.055, 0.050, 0.095), fur, rot=rot, rings=2, sides=6, rim=0.2
    )
    add_ellipsoid(
        m, (0.0, 0.07, 0.095), (0.038, 0.036, 0.048), (158, 126, 92), rot=rot, rings=1, sides=6
    )
    for sx in (-1.0, 1.0):
        add_ellipsoid(
            m, (0.03 * sx, 0.11, 0.095), (0.016, 0.02, 0.006),
            (150, 110, 100), rot=rot, rings=1, sides=5,
        )
    tail = np.array([0.0, 0.05, -0.095], dtype=np.float32)
    tail_tip = np.array([0.02 * math.sin(scurry * 6.3), 0.07, -0.19], dtype=np.float32)
    m.add_limb(rot @ tail + cen, rot @ tail_tip + cen, 0.008, 0.003, (150, 120, 110), rim=0.1)
    nose = tuple((rot @ np.array([0.0, 0.068, 0.145], dtype=np.float32) + cen).tolist())
    m.add_octahedron(nose, 0.008, (20, 16, 16), rim=0.0)
    return m


def vole_meshes(audio: BorealAudioData, f: int, st: OwlState) -> LowPolyMesh:  # pylint: disable=too-many-locals
    """All voles: 2x-quantized darts between tufts/burrows plus the scripted hunt vole."""
    out = LowPolyMesh()
    b2 = float(audio.beat_2x[f])
    for i, path in enumerate(VOLE_PATHS):
        k = b2 * 0.5 + i * 3.7
        step = math.floor(k)
        dart = _smoothstep(0.0, 0.45, k - step)
        s = (step + dart) * 0.55
        x, z, yaw = _path_point(path, s)
        out.extend_from(build_vole(x, z, yaw, dart))
    # Scripted hunt vole: waits, then darts burrow-ward on 2x steps (reaches burrow before owl)
    if st.meadow_kind == "breakdown_hunt":
        start_b = 9.5
        end_b = 14.6
        n_steps = int(round((end_b - start_b) * 4 * 2))
        bars_pos = st.meadow_b
        p = (bars_pos - start_b) / (end_b - start_b)
        if p < 0.0:
            x, z, yaw = HUNT_VOLE_PATH[0][0], HUNT_VOLE_PATH[0][1], 3.0
            out.extend_from(build_vole(x, z, yaw, 0.0))
        elif p < 1.0:
            q = p * n_steps
            step = math.floor(q)
            s_norm = (step + _smoothstep(0.0, 0.5, q - step)) / n_steps
            total = sum(math.hypot(HUNT_VOLE_PATH[j + 1][0] - HUNT_VOLE_PATH[j][0],
                                   HUNT_VOLE_PATH[j + 1][1] - HUNT_VOLE_PATH[j][1])
                        for j in range(len(HUNT_VOLE_PATH) - 1))
            x, z, yaw = _path_point(HUNT_VOLE_PATH, s_norm * total * 0.999)
            out.extend_from(build_vole(x, z, yaw, q - step))
    return out


def lichen_arrays(t_phase: float, bass: float) -> LowPolyMesh:
    """Hanging lichen/moss strands swaying under the roost branch."""
    m = LowPolyMesh()
    for i, x0 in enumerate((-1.9, -1.2, -0.7, 0.9, 1.5, 2.2)):
        prev = np.array([x0, 1.24, -0.02], dtype=np.float32)
        for seg in range(3):
            amp = (0.025 + 0.025 * seg) * (0.8 + 0.6 * bass)
            sway = amp * math.sin(t_phase + i * 1.3 + seg * 0.6)
            nxt = prev + np.array([sway, -0.07, 0.01], dtype=np.float32)
            m.add_limb(prev, nxt, 0.014 - 0.003 * seg, 0.011 - 0.003 * seg,
                       (96, 128, 92) if seg % 2 == 0 else (118, 146, 104), rim=0.1)
            prev = nxt
    return m


def mote_arrays(  # pylint: disable=too-many-locals
    t: float, hi: float, cam_right: np.ndarray, cam_up: np.ndarray, scene: str
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Firefly/pollen billboards: verts (3N,3), faces (N,3), colors (N,3)."""
    n = 34
    rng = np.random.default_rng(7404)
    y_base = rng.uniform(0.5, 2.6, n) if scene == "forest" else rng.uniform(0.2, 1.8, n)
    base = np.stack((rng.uniform(-3.4, 3.4, n), y_base, rng.uniform(0.6, 7.0, n)), axis=1)
    ph = rng.random((n, 3)) * 6.28
    sp = 0.25 + 0.5 * rng.random((n, 3))
    pos = base + np.stack((
        0.45 * np.sin(t * sp[:, 0] + ph[:, 0]),
        0.30 * np.sin(t * sp[:, 1] + ph[:, 1]),
        0.45 * np.sin(t * sp[:, 2] + ph[:, 2]),
    ), axis=1)
    tw = 0.45 + 0.55 * np.abs(np.sin(t * (1.4 + 2.0 * rng.random(n)) + ph[:, 0])) * (0.8 + 0.2 * hi)
    s = 0.012 + 0.008 * rng.random(n)
    r = cam_right[None, :] * s[:, None]
    u = cam_up[None, :] * s[:, None]
    v0 = pos - r - u * 0.6
    v1 = pos + r - u * 0.6
    v2 = pos + u * 1.2
    verts = np.concatenate((v0, v1, v2), axis=0).astype(np.float32)
    faces = np.stack(
        (np.arange(n), np.arange(n) + n, np.arange(n) + 2 * n), axis=1
    ).astype(np.int32)
    warm = np.stack((255 * tw, 214 * tw, 120 * tw), axis=1).astype(np.float32)
    return verts, faces, warm


def bat_mesh(bar_pos: float, beat_2x: float) -> LowPolyMesh:
    """Occasional distant bat silhouettes fluttering across the night sky."""
    m = LowPolyMesh()
    for w0, w1 in BAT_WINDOWS:
        if not w0 <= bar_pos < w1:
            continue
        u = (bar_pos - w0) / (w1 - w0)
        for j in range(2):
            x = _lerp(-16.0, 16.0, u) + 2.2 * j
            y = 9.5 + 1.8 * math.sin(u * 7.0 + j * 2.0) + 1.3 * j
            fl = 0.7 * math.sin(2 * math.pi * beat_2x * 1.5 + j)
            c = (14, 14, 24)
            a = m.add_v(x, y, 30.0)
            for sgn in (-1.0, 1.0):
                w_tip = m.add_v(x + sgn * 0.65, y + 0.35 + fl * 0.3, 30.0)
                w_back = m.add_v(x + sgn * 0.30, y - 0.22, 30.0)
                m.add_tri(a, w_tip, w_back, c, emissive=True)
    return m


def deer_mesh(u: float) -> LowPolyMesh:
    """Distant deer silhouette walking slowly along the far meadow edge."""
    m = LowPolyMesh()
    x = _lerp(10.0, -4.0, u)
    z = 26.0
    c = (22, 28, 38)
    m.add_box((x, 1.05, z), (1.5, 0.55, 0.5), c, emissive=False, rim=0.0)
    m.add_box((x - 0.85, 1.55, z), (0.25, 0.8, 0.28), c, rim=0.0)
    m.add_box((x - 1.05, 1.95, z), (0.42, 0.28, 0.26), c, rim=0.0)
    for lx, ph in ((-0.55, 0.0), (-0.35, 1.6), (0.45, 3.1), (0.65, 4.6)):
        sw = 0.18 * math.sin(u * 60.0 + ph)
        m.add_limb(
            np.array([x + lx, 0.8, z], dtype=np.float32),
            np.array([x + lx + sw, 0.0, z], dtype=np.float32),
            0.05, 0.03, c, rim=0.0,
        )
    return m


# ---------------------------------------------------------------------------
# Sky (4x4 Bayer-dithered gradient), lighting palettes & renderer
# ---------------------------------------------------------------------------

BAYER4 = (
    np.array([[0, 8, 2, 10], [12, 4, 14, 6], [3, 11, 1, 9], [15, 7, 13, 5]], dtype=np.float32) + 0.5
) / 16.0
SKY_KEYS = (
    # (top, mid, horizon) for dusk, night, pre-dawn
    ((40.0, 46.0, 90.0), (122.0, 88.0, 106.0), (212.0, 150.0, 114.0)),
    ((10.0, 14.0, 34.0), (24.0, 34.0, 64.0), (54.0, 68.0, 100.0)),
    ((26.0, 34.0, 68.0), (88.0, 80.0, 112.0), (180.0, 130.0, 122.0)),
)


def night_phase(bar_pos: float) -> float:
    """0 = dusk, 1 = deep night, 2 = pre-dawn, as a function of the (1-based) bar_pos."""
    keys = ((1.0, 0.0), (14.0, 0.55), (29.0, 1.0), (80.0, 1.0), (92.5, 2.0))
    if bar_pos <= keys[0][0]:
        return keys[0][1]
    for (b0, v0), (b1, v1) in zip(keys, keys[1:]):
        if bar_pos <= b1:
            return _lerp(v0, v1, (bar_pos - b0) / (b1 - b0))
    return keys[-1][1]


def sky_palette(phase: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Interpolate the (top, mid, horizon) RGB triplet for ``phase`` in [0, 2]."""
    p = float(np.clip(phase, 0.0, 2.0))
    i = min(1, int(p))
    k = p - i
    return tuple(  # type: ignore[return-value]
        np.array(SKY_KEYS[i][j]) * (1 - k) + np.array(SKY_KEYS[i + 1][j]) * k for j in range(3)
    )


def build_sky_array(  # pylint: disable=too-many-locals
    width: int, height: int, phase: float, scene: str
) -> np.ndarray:
    """Return a (W, H, 3) uint8 sky: gradient + moon glow, ordered-dithered with a 4x4 Bayer."""
    top, mid, hor = sky_palette(phase)
    ys = np.linspace(0.0, 1.0, height)[:, None]
    u = np.clip(ys / 0.62, 0.0, 1.0)
    low = np.clip(u / 0.55, 0.0, 1.0)
    high = np.clip((u - 0.55) / 0.45, 0.0, 1.0)
    col = np.where(u < 0.55, top[None, :] * (1 - low) + mid[None, :] * low,
                   mid[None, :] * (1 - high) + hor[None, :] * high)
    img = np.repeat(col[:, None, :], width, axis=1)  # (H, W, 3)
    mx = width * (0.60 if scene == "forest" else 0.74)
    my = height * 0.16
    yy, xx = np.mgrid[0:height, 0:width]
    glow = np.exp(-(((xx - mx) ** 2 + (yy - my) ** 2) / (2.0 * (width * 0.11) ** 2)))
    moon_scale = 0.45 + 0.35 * min(1.0, phase)
    img = img + glow[:, :, None] * np.array([46.0, 52.0, 62.0]) * moon_scale
    step = 11.0
    th = np.tile(BAYER4, (height // 4 + 1, width // 4 + 1))[:height, :width]
    q = np.floor(img / step + th[:, :, None]) * step
    arr = np.clip(q, 0, 235).astype(np.uint8)
    return np.ascontiguousarray(arr.transpose(1, 0, 2))


class BorealRenderer:  # pylint: disable=too-many-instance-attributes,too-few-public-methods
    """Flat-shaded software 3D renderer for forest roost + meadow hunting scenes."""

    def __init__(  # pylint: disable=too-many-arguments
        self, pygame_mod, audio: BorealAudioData, sim: OwlSim, *,
        width: int = NATIVE_W, height: int = NATIVE_H,
    ) -> None:
        self.pg = pygame_mod
        self.audio = audio
        self.sim = sim
        self.width = max(160, int(width))
        self.height = max(120, int(height))
        self.canvas = pygame_mod.Surface((self.width, self.height))
        self.forest = build_forest_static()
        self.meadow = build_meadow_static()
        self.grass = build_grass_field()
        self.sky_cache: dict[tuple[str, int], np.ndarray] = {}
        rng = np.random.default_rng(7505)
        self.stars = np.stack((
            rng.uniform(0, self.width, 70),
            rng.uniform(0, self.height * 0.5, 70),
            rng.random(70),
        ), axis=1)
        self.last_pose: str = "roost"
        self.last_scene: str = "forest"
        self.last_tri_count: int = 0

    # -- sky ---------------------------------------------------------------
    def _sky(self, scene: str, phase: float):
        key = (scene, int(round(phase * 12)))
        if key not in self.sky_cache:
            if len(self.sky_cache) > 64:
                self.sky_cache.clear()
            self.sky_cache[key] = build_sky_array(self.width, self.height, key[1] / 12.0, scene)
        return self.sky_cache[key]

    def _draw_sky(self, scene: str, phase: float, f: int) -> None:  # pylint: disable=too-many-locals
        self.pg.surfarray.blit_array(self.canvas, self._sky(scene, phase))
        draw = self.pg.draw
        hi = float(self.audio.high_flux[f])
        night_k = (
            min(1.0, max(0.25, phase))
            if phase <= 1.0
            else max(0.25, 1.0 - (phase - 1.0) * 0.9)
        )
        t = f / float(self.audio.fps)
        for sx, sy, br in self.stars:
            tw = 0.55 + 0.45 * math.sin(t * (0.8 + br * 1.5) + br * 9.0)
            v = int((90 + 120 * br) * night_k * tw * (0.85 + 0.15 * hi))
            if v > 44:
                self.canvas.set_at((int(sx), int(sy)), (v, v, min(255, v + 18)))
        mx = int(self.width * (0.60 if scene == "forest" else 0.74))
        my = int(self.height * 0.16)
        r = 15 if scene == "forest" else 19
        draw.circle(self.canvas, (206, 208, 196), (mx, my), r)
        draw.circle(self.canvas, (176, 180, 176), (mx - 4, my - 3), max(3, r // 4))
        draw.circle(self.canvas, (184, 188, 182), (mx + 5, my + 4), max(2, r // 5))

    # -- camera ------------------------------------------------------------
    def _camera(self, st: OwlState, f: int) -> tuple[np.ndarray, np.ndarray]:
        t = f / float(self.audio.fps)
        if st.scene == "forest":
            push = 0.22 * st.preen
            cam = np.array(
                [0.12 + 0.18 * math.sin(t * 0.08), 1.62 + 0.04 * math.sin(t * 0.11), -2.25 + push],
                dtype=np.float32,
            )
            tgt = np.array([0.0 + 0.1 * st.preen_side * st.preen, 1.85, 0.0], dtype=np.float32)
        else:
            ox = float(st.pos[0])
            cam = np.array([0.45 * ox, 0.78 + 0.05 * math.sin(t * 0.2), -0.6], dtype=np.float32)
            tgt = np.array(
                [cam[0] + (ox - cam[0]) * 0.75, 0.80 + (float(st.pos[1]) - 0.8) * 0.45, 3.6],
                dtype=np.float32,
            )
        fwd = _unit(tgt - cam)
        up_w = np.array([0.0, 1.0, 0.0], dtype=np.float32)
        right = _unit(np.cross(up_w, fwd).astype(np.float32))
        up = np.cross(fwd, right).astype(np.float32)
        return cam, np.stack((right, up, fwd), axis=0).astype(np.float32)

    # -- lighting ----------------------------------------------------------
    @staticmethod
    def _lighting(phase: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        dusk = max(0.0, 1.0 - phase) + max(0.0, phase - 1.0) * 0.8
        key = np.array(
            [0.52 + 0.14 * dusk, 0.58, 0.72 - 0.20 * dusk], dtype=np.float32
        )
        amb = np.array(
            [0.34 + 0.12 * dusk, 0.37 + 0.02 * dusk, 0.46 - 0.04 * dusk], dtype=np.float32
        )
        warm = np.array([1.0, 0.80, 0.58], dtype=np.float32) * (0.10 + 0.10 * dusk)
        _, _, hor = sky_palette(phase)
        return key, amb, warm, (hor * 0.55 + 20.0).astype(np.float32)

    def render_frame(self, frame_idx: int):  # pylint: disable=too-many-locals,too-many-statements
        """Render one native-resolution frame onto ``self.canvas`` and return the Surface."""
        a = self.audio
        f = max(0, min(a.total_frames - 1, int(frame_idx)))
        st = self.sim.states[f]
        t = f / float(a.fps)
        b1 = float(a.beat_1x[f])
        bass = float(a.bass_rms[f])
        hi = float(a.high_flux[f])
        bar_pos = float(a.bar_float[f])
        phase = night_phase(bar_pos)
        self.last_pose, self.last_scene = st.pose, st.scene
        self._draw_sky(st.scene, phase, f)
        cam, rot = self._camera(st, f)

        parts_v: list[np.ndarray] = []
        parts_f: list[np.ndarray] = []
        parts_c: list[np.ndarray] = []
        parts_e: list[np.ndarray] = []
        parts_r: list[np.ndarray] = []
        parts_b: list[np.ndarray] = []
        offset = 0

        def push(  # pylint: disable=too-many-arguments,too-many-positional-arguments
            v, fc, col, em=None, rm=None, bi=None
        ):
            nonlocal offset
            nfaces = fc.shape[0]
            parts_v.append(v)
            parts_f.append(fc + offset)
            parts_c.append(col)
            parts_e.append(em if em is not None else np.zeros(nfaces, dtype=bool))
            parts_r.append(rm if rm is not None else np.full(nfaces, 0.2, dtype=np.float32))
            parts_b.append(bi if bi is not None else np.zeros(nfaces, dtype=np.float32))
            offset += v.shape[0]

        stat = self.forest if st.scene == "forest" else self.meadow
        push(
            sway_static(stat, b1, bass), stat.faces, stat.colors,
            stat.emissive, stat.rim, stat.bias,
        )

        def push_mesh(mesh: LowPolyMesh) -> None:
            d = mesh.compile()
            if d["faces"].shape[0]:
                push(d["verts"], d["faces"], d["colors"], d["emissive"], d["rim"], d["bias"])

        push_mesh(build_owl_mesh(st, t))
        if st.scene == "forest":
            push_mesh(lichen_arrays(2 * math.pi * b1 / 8.0, bass))
        else:
            gv, gf, gc = grass_arrays(self.grass, b1, bass)
            push(gv, gf, gc, bi=np.full(gf.shape[0], 0.05, dtype=np.float32))
            push_mesh(vole_meshes(a, f, st))
            push_mesh(deer_mesh(((bar_pos - 49.0) % 16.0) / 16.0))
        push_mesh(bat_mesh(bar_pos, float(a.beat_2x[f])))
        mv, mf, mc = mote_arrays(t, hi, rot[0], rot[1], st.scene)
        push(mv, mf, mc, em=np.ones(mf.shape[0], dtype=bool))

        verts = np.concatenate(parts_v)
        faces = np.concatenate(parts_f)
        colors = np.concatenate(parts_c).astype(np.float32)
        emissive = np.concatenate(parts_e)
        rim_w = np.concatenate(parts_r)
        bias = np.concatenate(parts_b)

        cam_v = (verts - cam) @ rot.T
        tri_v = cam_v[faces]
        valid = tri_v[:, :, 2].min(axis=1) > 0.25
        w_tri = verts[faces]
        normals = np.cross(w_tri[:, 1] - w_tri[:, 0], w_tri[:, 2] - w_tri[:, 0])
        n_len = np.linalg.norm(normals, axis=1, keepdims=True)
        valid &= n_len[:, 0] > 1e-8
        focal = float(self.width) * 0.90
        zs = np.maximum(tri_v[:, :, 2], 0.25)
        sx = np.round((tri_v[:, :, 0] / zs) * focal + self.width * 0.5)
        sy = np.round(-(tri_v[:, :, 1] / zs) * focal + self.height * 0.5)
        valid &= (sx.max(axis=1) >= -20) & (sx.min(axis=1) <= self.width + 20)
        valid &= (sy.max(axis=1) >= -20) & (sy.min(axis=1) <= self.height + 20)
        # Skip sub-pixel far triangles
        span = np.maximum(sx.max(axis=1) - sx.min(axis=1), sy.max(axis=1) - sy.min(axis=1))
        valid &= span >= 0.5

        tri_v, w_tri, colors = tri_v[valid], w_tri[valid], colors[valid]
        normals = normals[valid] / n_len[valid]
        emissive, rim_w, bias = emissive[valid], rim_w[valid], bias[valid]
        sx, sy = sx[valid].astype(np.int32), sy[valid].astype(np.int32)
        self.last_tri_count = int(tri_v.shape[0])

        key_rgb, amb, warm, fog_col = self._lighting(phase)
        moon_dir = _unit(np.array([-0.42, 0.74, -0.52], dtype=np.float32))
        n_key = np.abs(normals @ moon_dir)
        light = amb[None, :] + n_key[:, None] * key_rgb[None, :]
        light += warm[None, :] * np.clip(-normals[:, 1:2] * 0.5 + 0.5, 0.0, 1.0)
        centers = w_tri.mean(axis=1)
        view = _unit_rows(cam - centers)
        graze = np.clip(1.0 - np.abs(np.sum(normals * view, axis=1)), 0.0, 1.0)
        rim_tint = np.array([0.8, 0.9, 1.1], dtype=np.float32)
        light += (rim_w * graze ** 1.8 * 0.34)[:, None] * rim_tint
        lit = np.where(emissive[:, None], colors, colors * light)
        depths = tri_v[:, :, 2].mean(axis=1)
        fog_f = np.clip((depths - 5.0) / 40.0, 0.0, 0.88)[:, None]
        fog_f = np.where(emissive[:, None], fog_f * 0.25, fog_f)
        final = np.clip(lit * (1.0 - fog_f) + fog_col[None, :] * fog_f, 0.0, 240.0).astype(np.uint8)

        order = np.argsort(-(depths + bias))
        draw_poly = self.pg.draw.polygon
        canvas = self.canvas
        for i in order:
            c = final[i]
            draw_poly(canvas, (int(c[0]), int(c[1]), int(c[2])),
                      ((int(sx[i, 0]), int(sy[i, 0])), (int(sx[i, 1]), int(sy[i, 1])),
                       (int(sx[i, 2]), int(sy[i, 2]))))
        if st.fade < 0.999:
            v = int(255 * max(0.0, min(1.0, st.fade)))
            canvas.fill((v, v, v), special_flags=self.pg.BLEND_RGB_MULT)
        return canvas


def _unit_rows(v: np.ndarray) -> np.ndarray:
    return v / np.maximum(1e-4, np.linalg.norm(v, axis=1, keepdims=True))


# ---------------------------------------------------------------------------
# Pipeline loaders & dual entrypoints (960x720 @ 60 FPS preview, 1280x960 @ 30 FPS MP4)
# ---------------------------------------------------------------------------


def _load_optional_stem_mono(track_name: str, layer: str) -> np.ndarray | None:
    path = track_stem_ogg(track_name, layer)
    if not path.exists():
        return None
    _, mono, _ = load_audio_stereo_and_mono(path, sample_rate=SAMPLE_RATE)
    return mono


def _load_pipeline(pygame_mod, track_name: str = TRACK_ID, fps: int = FPS):
    """Load master/map/stems, extract features and pre-simulate the owl choreography."""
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
    audio = extract_boreal_audio_data(
        master_mono, sr, amap, fps=fps,
        bass_mono=_load_optional_stem_mono(track_name, "bass"),
        drums_mono=_load_optional_stem_mono(track_name, "drums_lofi"),
        lead_mono=_load_optional_stem_mono(track_name, "wistful_lead"),
        rhodes_mono=_load_optional_stem_mono(track_name, "rhodes_chords"),
    )
    sim = simulate_owl(audio)
    return BorealRenderer(pygame_mod, audio, sim), stereo, sr, audio_path


def run_visualizer(track_name: str = TRACK_ID) -> int:  # pylint: disable=too-many-locals
    """Launch the 960x720 (60 FPS) live preview synced to output/<track>/master.ogg."""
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
    pygame.display.set_caption("Boreal Night Watch — Great Grey Owl Vigil")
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
                    deck.seek_seconds(min(renderer.audio.duration_sec - 0.1,
                                          deck.current_sample() / float(sr) + 5.0))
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
    print(f"Exporting {mp4_path} ({EXPORT_W}x{EXPORT_H} @ {FPS} FPS, {total_frames} frames / "
          f"{format_timestamp(total_frames / float(FPS))})...")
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
    print(f"Wrote video: {mp4_path} ({mp4_path.stat().st_size / 1048576.0:.1f} MB) "
          f"in {time.monotonic() - t_start:.1f}s")
    return 0


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="3D Great Grey Owl visualizer & MP4 exporter for Boreal Night Watch."
    )
    parser.add_argument("--track", default=TRACK_ID, help=f"Track name (default: {TRACK_ID})")
    parser.add_argument(
        "--export-video", "--render-video", dest="export_video", action="store_true",
        help="Export 1280x960 30 FPS MP4 via ffmpeg instead of live preview.",
    )
    parser.add_argument("--duration", type=float, default=None,
                        help="Optional duration cap in seconds for quick export tests.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint when running visualizer_boreal_night_watch.py directly."""
    args = _parse_args(argv)
    if args.export_video:
        return export_video(track_name=args.track, max_duration=args.duration)
    return run_visualizer(track_name=args.track)


if __name__ == "__main__":
    sys.exit(main())
