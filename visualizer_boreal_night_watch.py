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

# Fixed celestial moon direction (world-space unit vector, translation-invariant)
MOON_WORLD_DIR: np.ndarray = np.array([0.28, 0.34, 0.897], dtype=np.float32)
MOON_WORLD_DIR /= float(np.linalg.norm(MOON_WORLD_DIR))

# Meadow-edge weathered pine snag / fencepost perch & stray vole target patch
MEADOW_PERCH_POS: np.ndarray = np.array([3.2, 2.05, 4.6], dtype=np.float32)
STRAY_VOLE_TARGET: tuple[float, float] = (-1.55, 2.45)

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
    """Per-frame owl pose + scene selection.

    Pitch convention: positive ``body_pitch`` / ``head_pitch`` tilts nose-down (+Z forward);
    negative tilts nose-up / back-leaning (e.g. landing airbrake flare).
    """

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
    flight_blend: float = 0.0
    landing_flare: float = 0.0
    preen: float = 0.0
    preen_side: int = 1
    shake: float = 0.0
    arrival: float = 0.0
    meadow_b: float = 0.0
    meadow_kind: str = ""
    meadow_shot: str = "perch_watch"
    fade: float = 1.0


@dataclass
class OwlSim:
    """Precomputed owl states per frame plus preen windows and scene cut frames."""

    states: list[OwlState]
    preen_windows: list[tuple[float, float, int]]
    cut_frames: list[int]


ROOST_POS = np.array([0.0, 1.285, -0.02], dtype=np.float32)


def _meadow_pose(  # pylint: disable=too-many-locals,too-many-statements,too-many-branches
    kind: str, b: float, beat_1x: float, cut_start_bar: int, bass: float
) -> dict:
    """4-shot perch-and-pounce meadow hunting script. ``b`` = bars since the cut began."""
    perch = tuple(float(v) for v in MEADOW_PERCH_POS)
    flap_cruise = math.sin(2 * math.pi * beat_1x * 0.5)
    flap_brake = math.sin(2 * math.pi * beat_1x * 1.1)  # 2.2x faster braking wingstrokes
    d: dict = {
        "pose": "perch_watch",
        "shot": "perch_watch",
        "pos": perch,
        "yaw": 4.05,  # facing out over the meadow toward (-X, -Z)
        "pitch": 0.06,
        "roll": 0.0,
        "head_yaw": 0.28 * math.sin(2 * math.pi * beat_1x / 8.0),
        "head_pitch": 0.24,
        "head_roll": 0.16 * math.sin(2 * math.pi * beat_1x / 4.0) * (0.6 + 0.4 * bass),
        "fold": 1.0,
        "flap": 0.0,
        "grip": 1.0,
        "flight_blend": 0.0,
        "landing_flare": 0.0,
        "tail_pitch": 0.0,
        "tail_spread": 0.22,
    }
    if kind == "drop_in":
        # Brief drop-in cuts: Bars 45-46 foreshadow the voles; Bars 21-22 & 77-78 perch watch
        if cut_start_bar == 45:
            d["pose"] = "grass_voles"
            d["shot"] = "grass_voles"
        return d

    if b < 5.0:
        # Shot 1 (Bars 49-53): Meadow-edge perch watch on weathered pine snag / fencepost
        d["pose"] = "perch_watch"
        d["shot"] = "perch_watch"
        d["head_yaw"] = 0.36 * math.sin(b * 0.85)
        d["head_roll"] = 0.22 * math.sin(2 * math.pi * beat_1x / 4.0) * (0.55 + 0.45 * bass)
        d["head_pitch"] = 0.26 + 0.05 * math.sin(b * 1.2)
    elif b < 9.0:
        # Shot 2 (Bars 54-57): Ground-level meadow grass & voles foraging / straying into open
        d["pose"] = "grass_voles"
        d["shot"] = "grass_voles"
        d["head_yaw"] = 0.12
        d["head_pitch"] = 0.34
    elif b < 12.0:
        # Shot 3 (Bars 58-60): Tight close-up — head-lock snap, crouch, and launch into stoop
        d["shot"] = "head_lock_launch"
        if b < 10.2:
            snap = _smoothstep(9.0, 9.25, b)
            d["pose"] = "head_lock"
            d["head_yaw"] = _lerp(0.28, -0.18, snap)
            d["head_pitch"] = _lerp(0.22, 0.42, snap)
            d["head_roll"] = 0.14 * snap
        elif b < 10.85:
            u = _smoothstep(10.2, 10.85, b)
            d["pose"] = "crouch"
            d["pos"] = (perch[0] - 0.10 * u, perch[1] - 0.10 * u, perch[2] - 0.06 * u)
            d["pitch"] = _lerp(0.06, 0.48, u)
            d["head_yaw"] = -0.18
            d["head_pitch"] = _lerp(0.42, -0.34, u)
            d["fold"] = _lerp(1.0, 0.55, u)
            d["flap"] = 0.25 * u
            d["flight_blend"] = 0.25 * u
        else:
            u = _smoothstep(10.85, 12.0, b)
            d["pose"] = "launch"
            d["pos"] = (
                _lerp(perch[0] - 0.10, 1.45, u),
                _lerp(perch[1] - 0.10, 1.38, u * u),
                _lerp(perch[2] - 0.06, 3.85, u),
            )
            d["yaw"] = 4.18
            d["pitch"] = _lerp(0.48, 0.68, u)  # +39 deg nose-down shallow stoop
            d["head_yaw"] = -0.05 * (1.0 - u)
            d["head_pitch"] = -0.52  # -30 deg counter-pitch keeps eyes locked forward
            d["fold"] = _lerp(0.55, 0.0, min(1.0, u * 1.8))
            d["flap"] = 0.85 * math.sin(u * math.pi * 2.4) + 0.15
            d["grip"] = max(0.0, 1.0 - u * 3.0)
            d["flight_blend"] = _lerp(0.25, 1.0, min(1.0, u * 1.6))
            d["tail_spread"] = _lerp(0.22, 0.58, u)
    else:
        # Shot 4 (Bars 61-64): Low swoop over grass tips -> strike flare -> clean cut before impact
        d["shot"] = "low_swoop"
        if b < 15.0:
            u = _smoothstep(12.0, 15.0, b)
            d["pose"] = "swoop"
            d["pos"] = (
                _lerp(2.15, -0.85, u),
                _lerp(1.22, 0.52, u) + 0.04 * math.sin(b * 2.1),
                _lerp(3.75, 2.68, u),
            )
            d["yaw"] = _lerp(4.22, 4.30, u)
            d["pitch"] = _lerp(0.68, 0.60, u)  # +34..+39 deg streamlined nose-down stoop
            d["roll"] = 0.10 * math.sin(b * 1.4)
            d["head_yaw"] = 0.0
            d["head_pitch"] = -0.52  # -30 deg counter-pitch: eyes locked forward on vole
            d["fold"] = 0.0
            d["flap"] = 0.42 * flap_cruise + 0.14
            d["grip"] = 0.0
            d["flight_blend"] = 1.0
            d["landing_flare"] = 0.0
            d["tail_spread"] = 0.55
            d["tail_pitch"] = 0.05
        else:
            # Final bar before Bar 65 cut: flare wings & extend talons into grass before impact
            u = _smoothstep(15.0, 16.0, b)
            d["pose"] = "strike_flare"
            d["pos"] = (
                _lerp(-0.85, -1.32, u * (2.0 - u)),
                _lerp(0.52, 0.34, u),
                _lerp(2.68, 2.50, u * (2.0 - u)),
            )
            d["yaw"] = 4.32
            d["pitch"] = _lerp(0.60, -0.52, u)  # -30 deg back-leaning airbrake flare
            d["head_yaw"] = 0.0
            d["head_pitch"] = _lerp(-0.52, 0.44, u)
            d["fold"] = 0.0
            d["flap"] = 0.92 * flap_brake + 0.22
            d["grip"] = 0.0
            d["flight_blend"] = 1.0
            d["landing_flare"] = u
            d["tail_spread"] = _lerp(0.55, 1.60, u)  # 1.6x airbrake tail fan
            d["tail_pitch"] = _lerp(0.05, 0.55, u)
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
            pm = _meadow_pose(cut[2], b_off, b1, cut[0], bass)
            st.scene = "meadow"
            st.pose = pm["pose"]
            st.meadow_shot = pm["shot"]
            st.pos = np.array(pm["pos"], dtype=np.float32)
            st.body_yaw = pm["yaw"]
            st.body_pitch = pm["pitch"]
            st.body_roll = pm["roll"]
            st.wing_fold = pm["fold"]
            st.wing_flap = pm["flap"]
            st.grip = pm["grip"]
            st.flight_blend = pm["flight_blend"]
            st.landing_flare = pm["landing_flare"]
            st.tail_pitch = pm["tail_pitch"]
            st.tail_spread = pm["tail_spread"]
            st.head_yaw = pm["head_yaw"]
            st.head_roll = pm["head_roll"]
            st.head_pitch = pm["head_pitch"]
            st.meadow_b = b_off
            st.meadow_kind = cut[2]
            if pm["pose"] in ("head_lock", "crouch", "launch", "swoop", "strike_flare"):
                st.blink = 0.0
        else:
            st.scene = "forest"
            st.pose = "roost"
            st.pos = ROOST_POS.copy()
            st.head_yaw, st.head_roll, st.head_pitch = head_yaw, head_roll, -head_pitch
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
                    st.head_pitch = _lerp(-head_pitch, 0.78 - 0.13 * nib, e)
                    st.head_roll = _lerp(head_roll, -w_side * 0.22, e)
                    if e > 0.3:
                        st.pose = "preen"
                    if w_side > 0:
                        st.wing_lift_l = 0.16 * e
                    else:
                        st.wing_lift_r = 0.16 * e
                    break
            # Return flight & explicit landing flare (final 0.95s before touchdown)
            since = (f - scene_change_frame) / float(fps)
            flare_start = arrival_dur - 0.95  # 1.45s approach glide, 0.95s braking flare
            if scene_change_frame >= 0 and since < arrival_dur and f > 5:
                rem = 1.0 - _smoothstep(0.0, arrival_dur, since)
                # Quadratic deceleration bleeds forward speed smoothly into touchdown
                dist_k = rem * rem
                st.arrival = rem
                st.pos = ROOST_POS + np.array(
                    [
                        -1.55 * dist_k,
                        0.62 * dist_k + 0.08 * math.sin(rem * math.pi),
                        -0.14 * dist_k,
                    ],
                    dtype=np.float32,
                )
                st.body_yaw = _lerp(ROOST_YAW, 2.25, dist_k)
                st.head_yaw = head_yaw * (1.0 - rem)
                if since < flare_start:
                    # Forward cruise approach: streamlined torso pitched nose-down (+36 deg)
                    st.pose = "approach"
                    st.flight_blend = 1.0
                    st.landing_flare = _smoothstep(flare_start - 0.25, flare_start, since) * 0.25
                    st.body_pitch = _lerp(0.64, 0.40, st.landing_flare * 4.0)
                    st.head_pitch = -0.52  # -30 deg counter-pitch keeps eyes level
                    st.wing_fold = 0.0
                    st.wing_flap = 0.48 * math.sin(2 * math.pi * b1 * 0.5) + 0.16
                    st.grip = 0.0
                    st.tail_spread = _lerp(0.55, 0.90, st.landing_flare * 4.0)
                    st.tail_pitch = 0.10
                else:
                    # Final 0.95s braking landing flare: back-leaning, 1.6x tail, 2.2x wingstrokes
                    fu = (since - flare_start) / max(0.01, arrival_dur - flare_start)
                    flare_env = _smoothstep(0.0, 0.14, fu) * (1.0 - _smoothstep(0.76, 1.0, fu))
                    settle = _smoothstep(0.74, 1.0, fu)
                    st.pose = "landing_flare"
                    st.flight_blend = 1.0 - settle
                    st.landing_flare = flare_env
                    st.body_pitch = _lerp(-0.58 * flare_env, 0.0, settle)  # -33 deg back-lean
                    st.head_pitch = 0.42 * flare_env
                    st.wing_fold = settle
                    brake_hz = 2.2 * (audio.bpm / 60.0)
                    st.wing_flap = (0.95 * math.sin(2 * math.pi * brake_hz * since) + 0.22) * (
                        1.0 - settle
                    )
                    st.grip = settle
                    st.tail_spread = _lerp(1.60, 0.20, settle)
                    st.tail_pitch = 0.58 * (1.0 - settle)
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
    mesh: LowPolyMesh,
    sgn: float,
    fold: float,
    flap: float,
    lift: float,
    shake: float,
    *,
    shoulder_pos: np.ndarray | None = None,
    flare: float = 0.0,
) -> None:
    """Fan of primaries/secondaries + covert layers; ``fold`` 0 = spread, 1 = tucked."""
    fold = float(np.clip(fold - lift, 0.0, 1.0))
    shoulder = (
        shoulder_pos
        if shoulder_pos is not None
        else np.array([0.17 * sgn, 0.50, 0.02], dtype=np.float32)
    )
    # Steeper forward-swept braking stroke plane during landing flare
    rz = rot_y(-0.34 * flare * sgn) @ rot_z(flap * sgn)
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


def _add_owl_legs(  # pylint: disable=too-many-locals
    body: LowPolyMesh, fb: float, lf: float, grip: float
) -> None:
    """Append feathered tarsi & talons: perched, cruise-tucked under tail, or 2.4x flare-splayed."""
    cruise = fb * (1.0 - lf)
    for sgn in (-1.0, 1.0):
        # Hip root -> ankle position interpolates smoothly across perched, cruise-tucked, and flare
        hip = np.array([0.07 * sgn * _lerp(1.0, 0.78, cruise), 0.16, 0.01], dtype=np.float32)
        ank_perch = np.array([0.07 * sgn, 0.025, 0.05], dtype=np.float32)
        ank_cruise = np.array([0.048 * sgn, 0.07, -0.15], dtype=np.float32)
        ank_flare = np.array([0.07 * 2.4 * sgn, -0.05, 0.22], dtype=np.float32)
        ank = ank_perch * (1.0 - fb) + ank_cruise * cruise + ank_flare * lf
        mid = 0.5 * (hip + ank)
        if lf > 0.05:
            # Visible angled tarsus limb reaching forward and wide apart
            body.add_limb(hip, ank, 0.038, 0.024, (176, 160, 128), rim=0.2, bias=-0.02)
        else:
            tarsus_r = (0.055 * _lerp(1.0, 0.65, cruise), 0.10 * _lerp(1.0, 0.75, cruise), 0.055)
            add_ellipsoid(
                body, (float(mid[0]), float(mid[1]), float(mid[2])),
                tarsus_r, (176, 160, 128), rings=2, sides=6, rim=0.2,
            )
        # Talons: gripped on perch, tucked back in cruise, or widely splayed open in landing flare
        for tx in (-1.0, 0.0, 1.0):
            toe_perch = ank + np.array([0.02 * tx, -0.012, 0.075], dtype=np.float32)
            toe_cruise = ank + np.array([0.008 * tx, 0.01, -0.055], dtype=np.float32)
            toe_flare = ank + np.array(
                [0.038 * tx + 0.015 * sgn, -0.032, 0.105], dtype=np.float32
            )
            p1 = (
                toe_perch * (1.0 - fb)
                + toe_cruise * cruise
                + toe_flare * lf
            )
            if fb < 0.05 and grip < 0.99:
                p1 = toe_perch * grip + (ank + np.array([0.012 * tx, 0.04, 0.05])) * (1.0 - grip)
            body.add_limb(ank, p1, 0.012, 0.006, (196, 182, 138), rim=0.3, bias=-0.02)


def build_owl_mesh(state: OwlState, t_sec: float) -> LowPolyMesh:  # pylint: disable=too-many-locals,too-many-statements
    """Build the articulated low-poly Great Grey Owl in world pose for ``state``."""
    m = LowPolyMesh()
    fb = float(np.clip(state.flight_blend, 0.0, 1.0))
    lf = float(np.clip(state.landing_flare, 0.0, 1.0))
    rx_s = _lerp(1.0, 0.68, fb)  # sleek 0.68x radial compression when airborne
    rz_s = _lerp(1.0, 0.68, fb)
    ry_s = _lerp(1.0, 1.22, fb)  # elongated 1.22x aerodynamic profile
    breath = 1.0 + 0.045 * state.breath * (1.0 - 0.7 * fb)
    puff = 1.0 + 0.10 * state.shake * abs(math.sin(t_sec * 24.0)) * (1.0 - fb)
    # --- body + layered chest plumage ---
    body = LowPolyMesh()
    add_ellipsoid(
        body, (0.0, 0.30 * ry_s, 0.0),
        (0.255 * breath * puff * rx_s, 0.28 * ry_s, 0.230 * breath * puff * rz_s),
        OWL_BODY, rings=3, sides=8,
    )
    for i, (cy, rx, col) in enumerate(((0.43, 0.15, OWL_CHEST_LT), (0.32, 0.17, OWL_CHEST),
                                       (0.22, 0.15, OWL_CHEST_LT))):
        add_ellipsoid(
            body, (0.0, cy * ry_s, 0.105 * breath * rz_s),
            (rx * breath * rx_s, 0.075 * ry_s, 0.095 * rz_s), col,
            rings=2, sides=6, bias=-0.03 * (i + 1), rim=0.35,
        )
    for sx in (-0.08, -0.04, 0.0, 0.04, 0.08):  # soft dark chest streaks
        sx_s = sx * rx_s
        a = body.add_v(sx_s, 0.47 * ry_s, 0.20 * breath * rz_s)
        b_ = body.add_v(sx_s + 0.014 * rx_s, 0.47 * ry_s, 0.20 * breath * rz_s)
        c = body.add_v(sx_s + 0.007 * rx_s, (0.37 - abs(sx) * 0.6) * ry_s, 0.215 * breath * rz_s)
        body.add_tri(a, b_, c, (104, 94, 84), bias=-0.08)
    # --- legs / feet ---
    _add_owl_legs(body, fb, lf, state.grip)
    # --- wings ---
    flap = state.wing_flap
    for sgn, lift_v in ((1.0, state.wing_lift_l), (-1.0, state.wing_lift_r)):
        sh_p = np.array([0.17 * rx_s * sgn, 0.50 * ry_s, 0.02 * rz_s], dtype=np.float32)
        _wing_feathers(
            body, sgn, state.wing_fold, flap, lift_v, state.shake, shoulder_pos=sh_p, flare=lf
        )
    # --- tail fan (7 feathers; fans wide 1.6x as airbrake during landing flare) ---
    spread = state.tail_spread
    tail_base = np.array([0.0, 0.14 * ry_s, -0.17 * rz_s], dtype=np.float32)
    for i in range(7):
        phi = (i - 3) * 0.145 * (0.42 + 0.62 * spread)
        d = np.array(
            [math.sin(phi), -0.30 - 0.48 * state.tail_pitch, -math.cos(phi)], dtype=np.float32
        )
        add_feather(
            body, tail_base, d, np.array([0.0, 1.0, 0.0], dtype=np.float32),
            0.35 + 0.04 * fb, 0.080,
            (82, 74, 68) if i % 2 == 0 else (112, 102, 92), bias=0.015 * i,
        )

    # --- head on articulated neck ---
    neck = np.array([0.0, 0.575 * ry_s + state.bob, 0.05 * rz_s], dtype=np.float32)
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
    head_rot = rot_y(state.head_yaw) @ rot_x(state.head_pitch) @ rot_z(state.head_roll)
    head.transform(head_rot, neck)
    body.extend_from(head)
    # ruffled-feather collar around the neck base (streamlines when airborne)
    collar_s = _lerp(1.0, 0.72, fb)
    add_ellipsoid(
        body, (0.0, 0.57 * ry_s, 0.04 * rz_s),
        (0.19 * puff * collar_s, 0.06, 0.15 * puff * collar_s), OWL_CHEST_LT,
        rings=1, sides=8, bias=-0.04,
    )

    # --- world transform (body yaw / pitch / roll + position) ---
    shake_roll = 0.09 * state.shake * math.sin(t_sec * 34.0)
    rot_body = (
        rot_y(state.body_yaw) @ rot_x(state.body_pitch) @ rot_z(state.body_roll + shake_roll)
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
    gx = np.linspace(-28.0, 28.0, 28)
    gz = np.concatenate((np.linspace(-1.0, 8.5, 18), np.linspace(10.5, 40.0, 8)))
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
        gy = meadow_ground_y(bx, bz)
        mound.add_octahedron((bx, gy + 0.02, bz), 0.28, (52, 44, 38), scale_y=0.45, rim=0.1)
        mound.add_octahedron((bx, gy, bz - 0.14), 0.09, (10, 8, 8), scale_y=0.4, bias=-0.1)
        sb.add(mound)
    # Meadow-edge weathered pine snag / fencepost perch for Shot 1 & Shot 3 still-hunting
    snag = LowPolyMesh()
    px, py, pz = float(MEADOW_PERCH_POS[0]), float(MEADOW_PERCH_POS[1]), float(MEADOW_PERCH_POS[2])
    snag_g = meadow_ground_y(px, pz)
    snag.add_limb(
        np.array([px, snag_g - 0.1, pz], dtype=np.float32),
        np.array([px, py + 0.03, pz], dtype=np.float32),
        0.13, 0.09, (84, 72, 62), rim=0.18,
    )
    # Weathered top cross-stub & side knot so the owl perches naturally
    snag.add_limb(
        np.array([px - 0.42, py - 0.04, pz - 0.10], dtype=np.float32),
        np.array([px + 0.36, py + 0.02, pz + 0.08], dtype=np.float32),
        0.055, 0.045, (96, 84, 72), rim=0.20,
    )
    snag.add_limb(
        np.array([px + 0.05, py - 0.65, pz], dtype=np.float32),
        np.array([px + 0.42, py - 0.35, pz + 0.14], dtype=np.float32),
        0.045, 0.020, (78, 66, 56), rim=0.15,
    )
    sb.add(snag)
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


def meadow_ground_y(x: float, z: float) -> float:
    """Analytical meadow terrain height matching ``build_meadow_static`` & ``build_grass_field``."""
    return 0.18 * math.sin(x * 0.45) * math.cos(z * 0.35)


# ---------------------------------------------------------------------------
# Dynamic props: voles, lichen, fireflies, bats, distant deer
# ---------------------------------------------------------------------------

VOLE_PATHS: tuple[tuple[tuple[float, float], ...], ...] = (
    ((-1.2, 3.4), (-1.45, 3.15), (-1.05, 3.05), (-1.25, 3.32)),
    ((-3.6, 2.2), (-3.1, 2.45), (-2.75, 2.25), (-3.25, 2.15)),
    ((2.4, 4.2), (1.75, 4.45), (1.25, 4.15), (1.85, 3.85)),
)
# Stray vole emerges from burrow (-1.2, 3.4), forages cautiously, then ventures into open grass
HUNT_VOLE_PATH: tuple[tuple[float, float], ...] = (
    (-1.20, 3.40), (-1.30, 3.12), (-1.42, 2.85), (-1.50, 2.62), STRAY_VOLE_TARGET,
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


def build_vole(x: float, z: float, yaw: float, scurry: float) -> LowPolyMesh:  # pylint: disable=too-many-locals
    """Complete low-poly vole mesh parented to one root transform (earth-brown/charcoal fur)."""
    v = LowPolyMesh()
    fur_mid = (74, 63, 55)   # #4a3f37 warm muted earth-brown
    fur_dk = (56, 48, 42)    # #38302a deep charcoal-brown
    fur_sh = (66, 56, 48)    # shoulder/snout midtone
    ear_col = (68, 56, 48)
    tail_col = (62, 52, 46)
    nose_col = (52, 42, 40)
    eye_col = (16, 14, 14)

    # 3-segment elongated ovoid torso (rump, mid-back, shoulders)
    add_ellipsoid(
        v, (0.0, 0.056, -0.052), (0.048, 0.044, 0.052), fur_dk, rings=2, sides=7, rim=0.14
    )
    add_ellipsoid(
        v, (0.0, 0.062, 0.004), (0.052, 0.048, 0.058), fur_mid, rings=2, sides=7, rim=0.16
    )
    add_ellipsoid(v, (0.0, 0.056, 0.058), (0.044, 0.042, 0.045), fur_sh, rings=2, sides=6, rim=0.14)

    # Tapered head & snout
    add_ellipsoid(
        v, (0.0, 0.060, 0.105), (0.036, 0.033, 0.040), fur_mid, rings=2, sides=6, rim=0.15
    )
    add_ellipsoid(v, (0.0, 0.052, 0.140), (0.023, 0.021, 0.028), fur_sh, rings=1, sides=6, rim=0.12)
    v.add_octahedron((0.0, 0.052, 0.168), 0.008, nose_col, rim=0.05)

    # Small rounded ears & dark bead eyes
    for sx in (-1.0, 1.0):
        add_ellipsoid(
            v, (0.027 * sx, 0.090, 0.092), (0.013, 0.016, 0.007), ear_col,
            rings=1, sides=5, rim=0.10,
        )
        v.add_octahedron((0.025 * sx, 0.068, 0.122), 0.007, eye_col, rim=0.0, bias=-0.03)

    # 4 short legs with subtle scurry stride
    stride = 0.016 * math.sin(scurry * 6.28)
    for sx in (-1.0, 1.0):
        for lz, ph in ((0.048, 1.0), (-0.042, -1.0)):
            p0 = np.array([0.032 * sx, 0.034, lz], dtype=np.float32)
            p1 = np.array([0.035 * sx, 0.003, lz + stride * ph * sx], dtype=np.float32)
            v.add_limb(p0, p1, 0.011, 0.007, fur_dk, rim=0.08)

    # Tapered 2-segment tail properly attached to rump
    t0 = np.array([0.0, 0.040, -0.096], dtype=np.float32)
    t1 = np.array([0.012 * math.sin(scurry * 6.3), 0.034, -0.152], dtype=np.float32)
    t2 = np.array([0.022 * math.sin(scurry * 6.3 + 0.6), 0.044, -0.205], dtype=np.float32)
    v.add_limb(t0, t1, 0.010, 0.006, tail_col, rim=0.08)
    v.add_limb(t1, t2, 0.006, 0.003, tail_col, rim=0.08)

    # Parent all parts cleanly to one world transform on the meadow ground surface
    scale_rot = rot_y(yaw) * np.float32(1.45)
    gy = meadow_ground_y(x, z)
    v.transform(scale_rot, np.array([x, gy, z], dtype=np.float32))
    return v


def vole_meshes(audio: BorealAudioData, f: int, st: OwlState) -> LowPolyMesh:  # pylint: disable=too-many-locals
    """All voles: 2x-quantized foraging near burrows plus the stray vole venturing into the open."""
    out = LowPolyMesh()
    b2 = float(audio.beat_2x[f])
    for i, path in enumerate(VOLE_PATHS):
        k = b2 * 0.5 + i * 3.7
        step = math.floor(k)
        dart = _smoothstep(0.0, 0.42, k - step)
        s = (step + dart) * 0.35
        x, z, yaw = _path_point(path, s)
        out.extend_from(build_vole(x, z, yaw, dart))
    # Stray target vole: emerges from burrow in Shot 2 (Bars 54-57), ventures into open patch,
    # freezes/startles as the owl swoops in Shot 4 (Bars 61-64)
    if st.meadow_kind == "breakdown_hunt" or st.meadow_shot == "grass_voles":
        total_len = sum(
            math.hypot(
                HUNT_VOLE_PATH[j + 1][0] - HUNT_VOLE_PATH[j][0],
                HUNT_VOLE_PATH[j + 1][1] - HUNT_VOLE_PATH[j][1],
            )
            for j in range(len(HUNT_VOLE_PATH) - 1)
        )
        if st.meadow_kind == "breakdown_hunt":
            # Progresses from burrow (b=5.0) out to open patch (b=9.0), then startled dart at b=14.5
            p = float(np.clip((st.meadow_b - 5.0) / 4.0, 0.0, 1.0))
            q = p * 16.0
            step = math.floor(q)
            s_norm = (step + _smoothstep(0.0, 0.48, q - step)) / 16.0
            x, z, yaw = _path_point(HUNT_VOLE_PATH, min(0.999, s_norm) * total_len)
            scurry = (
                (q - step)
                if p < 0.99
                else (0.5 * math.sin(b2 * 3.0) if st.meadow_b > 14.5 else 0.0)
            )
            if st.meadow_b > 14.5:
                # Startled turn away right before the owl's strike flare cut
                yaw += 1.2 * _smoothstep(14.5, 15.6, st.meadow_b)
        else:
            p = float(np.clip(st.meadow_b / 2.0, 0.0, 0.65))
            x, z, yaw = _path_point(HUNT_VOLE_PATH, p * total_len)
            scurry = b2 % 1.0
        out.extend_from(build_vole(x, z, yaw, scurry))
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


def project_sky_direction(
    world_dir: np.ndarray, cam_rot: np.ndarray, width: int, height: int
) -> tuple[float, float] | None:
    """Project an infinitely distant world-space unit direction using camera rotation ONLY.

    Completely ignores camera world translation so the moon and stars stay locked to the sky.
    """
    d_cam = cam_rot @ np.asarray(world_dir, dtype=np.float32)
    if float(d_cam[2]) <= 0.08:
        return None
    focal = float(width) * 0.90
    sx = (float(d_cam[0]) / float(d_cam[2])) * focal + width * 0.5
    sy = -(float(d_cam[1]) / float(d_cam[2])) * focal + height * 0.5
    return sx, sy


def build_sky_array(  # pylint: disable=too-many-locals
    width: int,
    height: int,
    phase: float,
    moon_xy: tuple[float, float] | None,
    horizon_shift: float = 0.0,
) -> np.ndarray:
    """Return a (W, H, 3) uint8 sky: gradient + sky-locked moon glow, 4x4 Bayer-dithered."""
    top, mid, hor = sky_palette(phase)
    ys = np.linspace(0.0, 1.0, height)[:, None] + float(horizon_shift)
    u = np.clip(ys / 0.62, 0.0, 1.0)
    low = np.clip(u / 0.55, 0.0, 1.0)
    high = np.clip((u - 0.55) / 0.45, 0.0, 1.0)
    col = np.where(u < 0.55, top[None, :] * (1 - low) + mid[None, :] * low,
                   mid[None, :] * (1 - high) + hor[None, :] * high)
    img = np.repeat(col[:, None, :], width, axis=1)  # (H, W, 3)
    if moon_xy is not None:
        mx, my = moon_xy
        yy, xx = np.mgrid[0:height, 0:width]
        glow = np.exp(-(((xx - mx) ** 2 + (yy - my) ** 2) / (2.0 * (width * 0.11) ** 2)))
        moon_scale = 0.45 + 0.35 * min(1.0, phase)
        img = img + glow[:, :, None] * np.array([46.0, 52.0, 62.0]) * moon_scale
    step = 11.0
    th = np.tile(BAYER4, (height // 4 + 1, width // 4 + 1))[:height, :width]
    q = np.floor(img / step + th[:, :, None]) * step
    arr = np.clip(q, 0, 235).astype(np.uint8)
    return np.ascontiguousarray(arr.transpose(1, 0, 2))


def _build_celestial_stars(count: int = 240, seed: int = 7505) -> tuple[np.ndarray, np.ndarray]:
    """Generate unit 3D direction vectors on the upper celestial dome + per-star brightness."""
    rng = np.random.default_rng(seed)
    az = rng.uniform(0.0, 2.0 * math.pi, count)
    el = rng.uniform(0.06, 1.15, count)
    dirs = np.stack(
        (np.cos(el) * np.sin(az), np.sin(el), np.cos(el) * np.cos(az)), axis=1
    ).astype(np.float32)
    br = rng.random(count).astype(np.float32)
    return dirs, br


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
        self.sky_cache: dict[tuple[int, int, int, int], np.ndarray] = {}
        self.star_dirs, self.star_br = _build_celestial_stars(240, seed=7505)
        self.last_pose: str = "roost"
        self.last_scene: str = "forest"
        self.last_moon_xy: tuple[float, float] | None = None
        self.last_tri_count: int = 0

    # -- sky (rotation-only, translation-invariant) -------------------------
    def _sky(
        self, phase: float, moon_xy: tuple[float, float] | None, horizon_shift: float
    ) -> np.ndarray:
        pb = int(round(phase * 12))
        hb = int(round(horizon_shift * 24))
        if moon_xy is None:
            mx_q, my_q = -9999, -9999
        else:
            mx_q = int(round(moon_xy[0] / 3.0))
            my_q = int(round(moon_xy[1] / 3.0))
        key = (pb, mx_q, my_q, hb)
        if key not in self.sky_cache:
            if len(self.sky_cache) > 96:
                self.sky_cache.clear()
            m_arg = None if moon_xy is None else (mx_q * 3.0, my_q * 3.0)
            self.sky_cache[key] = build_sky_array(
                self.width, self.height, pb / 12.0, m_arg, hb / 24.0
            )
        return self.sky_cache[key]

    def _draw_sky(  # pylint: disable=too-many-locals
        self, phase: float, cam_rot: np.ndarray, f: int
    ) -> None:
        """Draw sky gradient, stars, and moon using camera rotation ONLY (zero translation)."""
        moon_xy = project_sky_direction(MOON_WORLD_DIR, cam_rot, self.width, self.height)
        self.last_moon_xy = moon_xy
        # Shift gradient horizon slightly with camera pitch (cam_rot[2, 1] = forward.y)
        horizon_shift = -0.35 * float(cam_rot[2, 1])
        self.pg.surfarray.blit_array(self.canvas, self._sky(phase, moon_xy, horizon_shift))

        hi = float(self.audio.high_flux[f])
        night_k = (
            min(1.0, max(0.25, phase))
            if phase <= 1.0
            else max(0.25, 1.0 - (phase - 1.0) * 0.9)
        )
        t = f / float(self.audio.fps)
        # Project celestial-sphere stars with rotation only (no cam_pos)
        s_cam = self.star_dirs @ cam_rot.T
        vis = s_cam[:, 2] > 0.08
        if np.any(vis):
            focal = float(self.width) * 0.90
            sc = s_cam[vis]
            brs = self.star_br[vis]
            sxs = (sc[:, 0] / sc[:, 2]) * focal + self.width * 0.5
            sys_ = -(sc[:, 1] / sc[:, 2]) * focal + self.height * 0.5
            on_scr = (sxs >= 0) & (sxs < self.width) & (sys_ >= 0) & (sys_ < self.height * 0.72)
            for sx, sy, br in zip(sxs[on_scr], sys_[on_scr], brs[on_scr]):
                tw = 0.55 + 0.45 * math.sin(t * (0.8 + float(br) * 1.5) + float(br) * 9.0)
                v = int((90 + 120 * float(br)) * night_k * tw * (0.85 + 0.15 * hi))
                if v > 44:
                    self.canvas.set_at((int(sx), int(sy)), (v, v, min(255, v + 18)))

        if moon_xy is not None:
            mx, my = int(round(moon_xy[0])), int(round(moon_xy[1]))
            if -24 <= mx <= self.width + 24 and -24 <= my <= self.height + 24:
                draw = self.pg.draw
                r = 16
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
        elif st.meadow_shot == "perch_watch":
            # Shot 1: low-angle view up at owl silhouetted on weathered meadow-edge snag
            cam = np.array(
                [1.65 + 0.08 * math.sin(t * 0.25), 1.38, 1.55], dtype=np.float32
            )
            tgt = np.array(
                [float(MEADOW_PERCH_POS[0]) - 0.08, float(MEADOW_PERCH_POS[1]) + 0.34,
                 float(MEADOW_PERCH_POS[2])],
                dtype=np.float32,
            )
        elif st.meadow_shot == "grass_voles":
            # Shot 2: intimate ground-level view through tall swaying meadow grass & voles
            cam = np.array(
                [-1.62 + 0.06 * math.sin(t * 0.3), 0.34, 0.85], dtype=np.float32
            )
            tgt = np.array([-1.38, 0.20, 2.85], dtype=np.float32)
        elif st.meadow_shot == "head_lock_launch":
            # Shot 3: tight close-up of facial disc snapping onto stray vole & launching
            cam = np.array([2.05, 2.38, 2.65], dtype=np.float32)
            tgt = np.array(
                [float(st.pos[0]) - 0.10, float(st.pos[1]) + 0.36, float(st.pos[2])],
                dtype=np.float32,
            )
        else:
            # Shot 4 (low_swoop): tracking shot skimming low over grass tips toward stray vole
            u = float(np.clip((st.meadow_b - 12.0) / 4.0, 0.0, 1.0))
            cam = np.array([_lerp(0.60, -2.45, u), 0.68, 0.35], dtype=np.float32)
            tgt = np.array(
                [float(st.pos[0]) - 0.25, float(st.pos[1]) + 0.12, float(st.pos[2])],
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
        cam, rot = self._camera(st, f)
        self._draw_sky(phase, rot, f)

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
        moon_dir = MOON_WORLD_DIR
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
