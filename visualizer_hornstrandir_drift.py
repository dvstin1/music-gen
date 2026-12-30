#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright 2026 Dustin Massop
"""3D low-poly Arctic Fox in the Westfjords (Hornstrandir) visualizer & MP4 exporter.

Pure Pygame + NumPy flat-shaded 3D software renderer (zero external assets) for
Hornstrandir Drift (140 BPM / 120 bars Arctic Future Bass). Features:
  - Stylized Westfjords basalt sea cliffs, snowfields, black-sand shoreline, fjord water
    with drifting ice floes, basalt-and-snow den, and pale Arctic twilight aurora sky.
  - Articulated low-poly white Arctic fox (body, head, pointed ears, fluffy tail, 4 legs)
    with procedural ridge watch, coastal patrol, listening head-tilt, iconic snow-dive
    mousing pounce with powder bursts, sheltered den curl, and cliffside overlook trot.
  - Multi-rate (1x/2x) audio reactivity driven by master.ogg + stem_drums.ogg,
    stem_sub_bass.ogg, stem_supersaws.ogg, and stem_lead.ogg.
  - Smooth bar-aligned camera cuts & gentle pans across all 8 arrangement sections,
    ending with a smooth 4-bar fade to black.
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

NATIVE_W: int = 480
NATIVE_H: int = 360
PREVIEW_W: int = 960
PREVIEW_H: int = 720
PREVIEW_FPS: int = 60
EXPORT_W: int = 1280
EXPORT_H: int = 960
FPS: int = 30
TRACK_ID: str = "hornstrandir_drift"

# Arctic Westfjords palette
COL_BASALT_DARK = (32, 36, 44)
COL_BASALT_MID = (48, 54, 64)
COL_BASALT_LIGHT = (70, 78, 92)
COL_PEBBLE = (38, 42, 50)
COL_SNOW_PURE = (232, 240, 248)
COL_SNOW_SHADE = (182, 202, 224)
COL_SNOW_DEEP = (146, 174, 206)
COL_FJORD_DEEP = (26, 48, 72)
COL_FJORD_MID = (36, 68, 98)
COL_ICE_FLOE = (212, 232, 246)
COL_DEN_WARM = (68, 58, 62)

# Articulated Arctic Fox palette
COL_FOX_WHITE = (242, 245, 250)
COL_FOX_CREAM = (224, 230, 238)
COL_FOX_SHADE = (196, 208, 224)
COL_FOX_EAR_IN = (184, 176, 186)
COL_FOX_NOSE = (24, 26, 32)
COL_FOX_EYE = (18, 20, 26)
COL_FOX_PAW = (198, 206, 218)


# ---------------------------------------------------------------------------
# Lightweight Low-Poly 3D Mesh & Math Utilities
# ---------------------------------------------------------------------------


class Mesh3D:
    """Flat-shaded triangle mesh container with per-face color, emissive, rim & depth bias."""

    def __init__(self) -> None:
        self._verts: list[np.ndarray] = []
        self._faces: list[np.ndarray] = []
        self._colors: list[np.ndarray] = []
        self._emissive: list[np.ndarray] = []
        self._rim: list[np.ndarray] = []
        self._bias: list[np.ndarray] = []
        self._vcount: int = 0

    def add_triangles(  # pylint: disable=too-many-arguments,too-many-positional-arguments
        self,
        verts: np.ndarray,
        faces: np.ndarray,
        color: tuple[int, int, int] | np.ndarray,
        *,
        emissive: bool = False,
        rim: float = 0.25,
        bias: float = 0.0,
    ) -> None:
        """Append vertices and triangle indices to the mesh."""
        v = np.asarray(verts, dtype=np.float32)
        f = np.asarray(faces, dtype=np.int32) + self._vcount
        n_f = f.shape[0]
        if isinstance(color, np.ndarray) and color.ndim == 2:
            c = color.astype(np.float32)
        else:
            c = np.broadcast_to(np.asarray(color, dtype=np.float32), (n_f, 3)).copy()
        self._verts.append(v)
        self._faces.append(f)
        self._colors.append(c)
        self._emissive.append(np.full(n_f, bool(emissive), dtype=bool))
        self._rim.append(np.full(n_f, float(rim), dtype=np.float32))
        self._bias.append(np.full(n_f, float(bias), dtype=np.float32))
        self._vcount += v.shape[0]

    def finalize(
        self,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Concatenate all buffers into contiguous arrays."""
        if not self._verts:
            return (
                np.zeros((0, 3), dtype=np.float32),
                np.zeros((0, 3), dtype=np.int32),
                np.zeros((0, 3), dtype=np.float32),
                np.zeros((0,), dtype=bool),
                np.zeros((0,), dtype=np.float32),
                np.zeros((0,), dtype=np.float32),
            )
        return (
            np.concatenate(self._verts, axis=0),
            np.concatenate(self._faces, axis=0),
            np.concatenate(self._colors, axis=0),
            np.concatenate(self._emissive, axis=0),
            np.concatenate(self._rim, axis=0),
            np.concatenate(self._bias, axis=0),
        )


def _clamp(v: float, lo: float, hi: float) -> float:
    return lo if v < lo else (hi if v > hi else v)


def _lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


def _smoothstep(e0: float, e1: float, x: float) -> float:
    if e1 <= e0:
        return 1.0 if x >= e1 else 0.0
    t = _clamp((x - e0) / (e1 - e0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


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


def add_box(  # pylint: disable=too-many-arguments,too-many-positional-arguments
    mesh: Mesh3D,
    center: tuple[float, float, float] | np.ndarray,
    half_extents: tuple[float, float, float],
    color: tuple[int, int, int],
    *,
    rot: np.ndarray | None = None,
    emissive: bool = False,
    rim: float = 0.25,
    bias: float = 0.0,
) -> None:
    """Add an oriented low-poly box."""
    hx, hy, hz = half_extents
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
    verts = local + np.asarray(center, dtype=np.float32)
    faces = np.array(
        [
            [0, 2, 1],
            [0, 3, 2],
            [4, 5, 6],
            [4, 6, 7],
            [0, 1, 5],
            [0, 5, 4],
            [2, 3, 7],
            [2, 7, 6],
            [0, 4, 7],
            [0, 7, 3],
            [1, 2, 6],
            [1, 6, 5],
        ],
        dtype=np.int32,
    )
    mesh.add_triangles(verts, faces, color, emissive=emissive, rim=rim, bias=bias)


def add_tapered_limb(  # pylint: disable=too-many-arguments,too-many-positional-arguments,too-many-locals
    mesh: Mesh3D,
    p0: np.ndarray,
    p1: np.ndarray,
    r0: float,
    r1: float,
    color: tuple[int, int, int],
    *,
    sides: int = 5,
    rim: float = 0.28,
    bias: float = 0.0,
) -> None:
    """Add a closed tapered prism between p0 and p1 with welded vertex rings."""
    a = np.asarray(p0, dtype=np.float32)
    b = np.asarray(p1, dtype=np.float32)
    axis = b - a
    length = float(np.linalg.norm(axis))
    if length < 1e-6:
        return
    z_dir = axis / length
    ref = (
        np.array([0.0, 1.0, 0.0], dtype=np.float32)
        if abs(float(z_dir[1])) < 0.92
        else np.array([1.0, 0.0, 0.0], dtype=np.float32)
    )
    x_dir = _unit(np.cross(ref, z_dir))
    y_dir = _unit(np.cross(z_dir, x_dir))

    angles = np.linspace(0.0, 2.0 * math.pi, sides, endpoint=False)
    ring0 = np.array(
        [a + (x_dir * math.cos(th) + y_dir * math.sin(th)) * r0 for th in angles],
        dtype=np.float32,
    )
    ring1 = np.array(
        [b + (x_dir * math.cos(th) + y_dir * math.sin(th)) * r1 for th in angles],
        dtype=np.float32,
    )
    verts = np.vstack((ring0, ring1, a[None, :], b[None, :]))
    c0, c1 = 2 * sides, 2 * sides + 1
    faces: list[list[int]] = []
    for i in range(sides):
        j = (i + 1) % sides
        faces.append([i, j, sides + j])
        faces.append([i, sides + j, sides + i])
        faces.append([c0, j, i])
        faces.append([c1, sides + i, sides + j])
    mesh.add_triangles(verts, np.array(faces, dtype=np.int32), color, rim=rim, bias=bias)


def add_ellipsoid(  # pylint: disable=too-many-arguments,too-many-positional-arguments,too-many-locals
    mesh: Mesh3D,
    center: tuple[float, float, float] | np.ndarray,
    radii: tuple[float, float, float],
    color: tuple[int, int, int],
    *,
    rot: np.ndarray | None = None,
    rings: int = 2,
    sides: int = 6,
    emissive: bool = False,
    rim: float = 0.28,
    bias: float = 0.0,
) -> None:
    """Add a low-poly faceted ellipsoid."""
    rx, ry, rz = radii
    pts: list[list[float]] = [[0.0, ry, 0.0]]
    for r_idx in range(1, rings + 1):
        phi = math.pi * r_idx / float(rings + 1)
        sp, cp = math.sin(phi), math.cos(phi)
        for s_idx in range(sides):
            th = 2.0 * math.pi * s_idx / float(sides)
            pts.append([rx * sp * math.cos(th), ry * cp, rz * sp * math.sin(th)])
    pts.append([0.0, -ry, 0.0])

    verts = np.array(pts, dtype=np.float32)
    if rot is not None:
        verts = verts @ rot.T
    verts += np.asarray(center, dtype=np.float32)

    faces: list[list[int]] = []
    # Top cap
    for s_idx in range(sides):
        j = (s_idx + 1) % sides
        faces.append([0, 1 + j, 1 + s_idx])
    # Middle bands
    for r_idx in range(rings - 1):
        b0 = 1 + r_idx * sides
        b1 = b0 + sides
        for s_idx in range(sides):
            j = (s_idx + 1) % sides
            faces.append([b0 + s_idx, b0 + j, b1 + j])
            faces.append([b0 + s_idx, b1 + j, b1 + s_idx])
    # Bottom cap
    bot = len(pts) - 1
    last_row = 1 + (rings - 1) * sides
    for s_idx in range(sides):
        j = (s_idx + 1) % sides
        faces.append([bot, last_row + s_idx, last_row + j])

    mesh.add_triangles(
        verts, np.array(faces, dtype=np.int32), color, emissive=emissive, rim=rim, bias=bias
    )


# ---------------------------------------------------------------------------
# Audio Feature Extraction (Multi-Rate 1x / 2x + Per-Stem RMS)
# ---------------------------------------------------------------------------


@dataclass
class HornstrandirAudioData:  # pylint: disable=too-many-instance-attributes
    """Frame-aligned audio-reactive curves and arrangement metadata."""

    fps: int
    total_frames: int
    duration_sec: float
    bpm: float
    samples_per_bar: int
    total_bars: int
    beat_1x: np.ndarray
    beat_2x: np.ndarray
    bar_float: np.ndarray
    bass_rms: np.ndarray
    drums_rms: np.ndarray
    saws_rms: np.ndarray
    lead_rms: np.ndarray
    high_flux: np.ndarray


def _load_optional_stem(track_name: str, stem_name: str) -> np.ndarray | None:
    p = track_stem_ogg(track_name, stem_name)
    if not p.exists():
        return None
    _, mono, _ = load_audio_stereo_and_mono(p, sample_rate=SAMPLE_RATE)
    return mono


def _frame_rms(mono: np.ndarray | None, total_frames: int, hop: int) -> np.ndarray:
    if mono is None or mono.size == 0:
        return np.zeros(total_frames, dtype=np.float32)
    out = np.zeros(total_frames, dtype=np.float32)
    n_s = mono.size
    for i in range(total_frames):
        s0 = min(n_s - 1, i * hop)
        s1 = min(n_s, s0 + hop)
        seg = mono[s0:s1]
        if seg.size > 0:
            out[i] = float(np.sqrt(np.mean(seg * seg)))
    peak = float(np.max(out))
    if peak > 1e-6:
        out = np.clip(out / peak, 0.0, 1.0)
    return out


def extract_hornstrandir_audio_data(  # pylint: disable=too-many-arguments,too-many-positional-arguments,too-many-locals
    master_mono: np.ndarray,
    sample_rate: int,
    amap: dict,
    *,
    fps: int = FPS,
    drums_mono: np.ndarray | None = None,
    sub_mono: np.ndarray | None = None,
    saws_mono: np.ndarray | None = None,
    lead_mono: np.ndarray | None = None,
) -> HornstrandirAudioData:
    """Compute 1x/2x beat phases, per-stem RMS envelopes, and high-band transient flux."""
    bpm = float(amap.get("bpm", 140.0))
    total_bars = int(amap.get("total_bars", 120))
    spb = int(amap.get("samples_per_bar", 75600))
    dur_sec = float(amap.get("duration_seconds", master_mono.size / float(max(1, sample_rate))))
    total_frames = max(1, int(round(dur_sec * fps)))
    hop = max(1, int(round(sample_rate / float(fps))))

    t_frames = np.arange(total_frames, dtype=np.float32) / float(fps)
    bar_sec = (4.0 * 60.0) / bpm
    bar_float = (t_frames / bar_sec).astype(np.float32)
    beat_1x = (t_frames * (bpm / 60.0)).astype(np.float32)
    beat_2x = (beat_1x * 2.0).astype(np.float32)

    master_rms = _frame_rms(master_mono, total_frames, hop)
    bass_rms = (
        _frame_rms(sub_mono, total_frames, hop) if sub_mono is not None else master_rms * 0.7
    )
    drums_rms = (
        _frame_rms(drums_mono, total_frames, hop) if drums_mono is not None else master_rms * 0.6
    )
    saws_rms = (
        _frame_rms(saws_mono, total_frames, hop) if saws_mono is not None else master_rms * 0.8
    )
    lead_rms = (
        _frame_rms(lead_mono, total_frames, hop) if lead_mono is not None else master_rms * 0.5
    )

    # High-band transient flux from master spectral difference + drums/lead onset
    high_flux = np.zeros(total_frames, dtype=np.float32)
    n_s = master_mono.size
    prev_hi = 0.0
    for i in range(total_frames):
        s0 = min(max(0, n_s - 256), i * hop)
        seg = master_mono[s0 : min(n_s, s0 + 512)]
        if seg.size >= 64:
            spec = np.abs(np.fft.rfft(seg))
            hi = float(np.mean(spec[len(spec) // 4 :]))
            flux = max(0.0, hi - prev_hi * 0.72)
            prev_hi = hi
            high_flux[i] = flux
    pk = float(np.max(high_flux))
    if pk > 1e-6:
        high_flux = np.clip(high_flux / pk, 0.0, 1.0)
    high_flux = np.clip(0.55 * high_flux + 0.25 * drums_rms + 0.20 * lead_rms, 0.0, 1.0).astype(
        np.float32
    )

    return HornstrandirAudioData(
        fps=fps,
        total_frames=total_frames,
        duration_sec=dur_sec,
        bpm=bpm,
        samples_per_bar=spb,
        total_bars=total_bars,
        beat_1x=beat_1x,
        beat_2x=beat_2x,
        bar_float=bar_float,
        bass_rms=bass_rms,
        drums_rms=drums_rms,
        saws_rms=saws_rms,
        lead_rms=lead_rms,
        high_flux=high_flux,
    )


# ---------------------------------------------------------------------------
# Westfjords Terrain Heightfield & Scene Geometry
# ---------------------------------------------------------------------------


def terrain_height(x: float, z: float) -> float:
    """Deterministic Westfjords Hornstrandir heightfield.

    - x < -2.5: steep dark basalt sea cliffs rising to the west (+Y)
    - -2.5 <= x <= 2.5: snow-covered coastal bench and rocky black-sand shore
    - x > 2.8: slopes down beneath the slate-blue fjord water (y = 0.0)
    """
    # Gentle rolling snow drifts along the coast
    drift = 0.16 * math.sin(z * 0.22 + 0.4) + 0.10 * math.cos(x * 0.45 - z * 0.15)
    if x < -2.2:
        # Steep rising basalt cliff wall
        cliff_u = (-2.2 - x) / 6.0
        ridge = 0.55 * math.sin(z * 0.35) + 0.35 * math.cos(z * 0.72 + x * 0.5)
        return 0.65 + (cliff_u**1.35) * 8.2 + ridge * min(1.0, cliff_u)
    if x < 1.8:
        # Snowfield bench tapering toward the shoreline
        u = (x + 2.2) / 4.0  # 0 at cliff foot, 1 at pebble shore
        return _lerp(0.65, 0.12, _smoothstep(0.0, 1.0, u)) + drift * (1.0 - 0.5 * u)
    # Shoreline dropping into fjord
    u = _clamp((x - 1.8) / 2.6, 0.0, 1.0)
    return _lerp(0.12, -0.85, u)


def build_westfjords_static_mesh() -> Mesh3D:  # pylint: disable=too-many-locals,too-many-statements
    """Build low-poly Westfjords cliffs, snow slopes, black-sand shore & basalt den."""
    mesh = Mesh3D()
    rng = np.random.default_rng(14801)

    # 1) Terrain grid (x in [-11, 5], z in [-16, 22])
    nx, nz = 24, 30
    xs = np.linspace(-11.0, 5.0, nx)
    zs = np.linspace(-16.0, 22.0, nz)
    grid_v = np.zeros((nx, nz, 3), dtype=np.float32)
    for ix, xv in enumerate(xs):
        for iz, zv in enumerate(zs):
            grid_v[ix, iz] = (xv, terrain_height(float(xv), float(zv)), zv)

    verts = grid_v.reshape(-1, 3)
    faces: list[list[int]] = []
    colors: list[tuple[int, int, int]] = []
    for ix in range(nx - 1):
        for iz in range(nz - 1):
            v00 = ix * nz + iz
            v10 = (ix + 1) * nz + iz
            v01 = ix * nz + (iz + 1)
            v11 = (ix + 1) * nz + (iz + 1)
            ym = 0.25 * (verts[v00, 1] + verts[v10, 1] + verts[v01, 1] + verts[v11, 1])
            xm = 0.5 * (xs[ix] + xs[ix + 1])
            # Slope/elevation coloring: steep dark basalt vs snow slope vs pebble shore
            slope = abs(verts[v10, 1] - verts[v00, 1]) / max(1e-4, abs(xs[ix + 1] - xs[ix]))
            if xm > 1.35:
                col = COL_PEBBLE if ym > -0.15 else COL_BASALT_DARK
            elif slope > 0.72 and ym < 4.5:
                col = COL_BASALT_DARK if (ix + iz) % 2 == 0 else COL_BASALT_MID
            elif ym > 2.4:
                col = COL_SNOW_SHADE if slope > 0.55 else COL_SNOW_PURE
            else:
                col = COL_SNOW_PURE if (ix + iz) % 3 != 0 else COL_SNOW_SHADE
            faces.append([v00, v10, v11])
            faces.append([v00, v11, v01])
            colors.append(col)
            colors.append(col)
    mesh.add_triangles(
        verts, np.array(faces, dtype=np.int32), np.array(colors, dtype=np.float32), rim=0.14
    )

    # 2) Distant Westfjords headland sea cliffs across the fjord (x in [18, 28])
    for idx in range(7):
        hz = -14.0 + idx * 6.0
        hx = 21.5 + float(rng.uniform(-2.0, 2.5))
        hh = float(rng.uniform(4.2, 8.8))
        hw = float(rng.uniform(3.2, 5.2))
        add_box(
            mesh,
            (hx, hh * 0.42 - 0.5, hz),
            (hw * 0.55, hh * 0.5, hw * 0.72),
            COL_BASALT_MID if idx % 2 == 0 else COL_BASALT_DARK,
            rot=rot_y(float(rng.uniform(-0.25, 0.25))),
            rim=0.10,
        )
        # Snow cap on headland plateau
        add_box(
            mesh,
            (hx - 0.2, hh * 0.92 - 0.45, hz),
            (hw * 0.48, 0.35, hw * 0.65),
            COL_SNOW_SHADE,
            rim=0.12,
        )

    # 3) Basalt shoreline boulders seated slightly below terrain (y_ground - 0.12)
    for _ in range(18):
        rx = float(rng.uniform(0.6, 2.3))
        rz = float(rng.uniform(-12.0, 16.0))
        if -1.5 < rz < 3.5:
            continue  # Keep den/pounce area clean
        ry = terrain_height(rx, rz) - 0.12
        sz = float(rng.uniform(0.18, 0.42))
        add_ellipsoid(
            mesh,
            (rx, ry + sz * 0.45, rz),
            (sz * 1.15, sz * 0.68, sz * 0.95),
            COL_BASALT_DARK if rng.random() > 0.4 else COL_BASALT_MID,
            rot=rot_y(float(rng.uniform(0.0, math.pi))),
            rings=2,
            sides=5,
            rim=0.18,
        )

    # 4) Sheltered Basalt-and-Snow Fox Den (located at x=-2.4, z=1.5, facing +X/+Z)
    den_x, den_z = -2.4, 1.5
    den_y = terrain_height(den_x, den_z) - 0.18
    # Back & side basalt arch blocks enclosing a cozy sheltered alcove
    add_box(
        mesh, (den_x - 0.95, den_y + 0.65, den_z), (0.55, 0.85, 1.25), COL_BASALT_DARK, rim=0.12
    )
    add_box(
        mesh,
        (den_x - 0.15, den_y + 0.55, den_z - 1.05),
        (0.95, 0.72, 0.42),
        COL_BASALT_MID,
        rim=0.14,
    )
    add_box(
        mesh,
        (den_x - 0.15, den_y + 0.55, den_z + 1.05),
        (0.95, 0.72, 0.42),
        COL_BASALT_MID,
        rim=0.14,
    )
    # Snow-draped overhang lintel
    add_box(
        mesh,
        (den_x - 0.25, den_y + 1.28, den_z),
        (1.05, 0.28, 1.35),
        COL_SNOW_SHADE,
        rot=rot_z(-0.12),
        rim=0.22,
    )
    # Warm dry sheltered floor inside den (slightly above terrain to avoid z-fighting)
    add_box(
        mesh,
        (den_x - 0.15, den_y + 0.16, den_z),
        (0.85, 0.08, 0.92),
        COL_DEN_WARM,
        rim=0.05,
        bias=0.04,
    )

    return mesh


def build_fjord_water_and_floes(  # pylint: disable=too-many-locals
    t: float,
    beat_1x: float,
    bass_rms: float,
) -> Mesh3D:
    """Build dynamic slate-blue fjord water plane + bobbing ice floes (1x bass reactive)."""
    mesh = Mesh3D()
    swell = 0.06 + 0.10 * bass_rms
    tide_y = -0.04 + swell * math.sin(beat_1x * math.pi * 0.5)

    # Offset fjord water grid cleanly so it never z-fights with shore
    nx, nz = 10, 16
    xs = np.linspace(1.6, 22.0, nx)
    zs = np.linspace(-18.0, 24.0, nz)
    verts = np.zeros((nx, nz, 3), dtype=np.float32)
    for ix, xv in enumerate(xs):
        for iz, zv in enumerate(zs):
            wave = swell * math.sin(zv * 0.45 + t * 1.15) * math.cos(xv * 0.30 - t * 0.7)
            verts[ix, iz] = (xv, tide_y + wave, zv)
    v_flat = verts.reshape(-1, 3)
    faces: list[list[int]] = []
    cols: list[tuple[int, int, int]] = []
    for ix in range(nx - 1):
        for iz in range(nz - 1):
            v00 = ix * nz + iz
            v10 = (ix + 1) * nz + iz
            v01 = ix * nz + (iz + 1)
            v11 = (ix + 1) * nz + (iz + 1)
            col = COL_FJORD_MID if (ix + iz) % 2 == 0 else COL_FJORD_DEEP
            faces.append([v00, v10, v11])
            faces.append([v00, v11, v01])
            cols.append(col)
            cols.append(col)
    mesh.add_triangles(
        v_flat, np.array(faces, dtype=np.int32), np.array(cols, dtype=np.float32), rim=0.22
    )

    # Gentle drifting ice floes (offset vertically above water surface to avoid z-fighting)
    floe_specs = (
        (5.4, -7.5, 1.15, 0.85, 0.3),
        (7.8, -1.2, 1.45, 1.05, 1.1),
        (4.6, 4.8, 0.95, 0.72, 2.0),
        (9.2, 8.6, 1.65, 1.20, 2.9),
        (6.2, 13.5, 1.10, 0.88, 3.8),
        (12.5, 2.2, 1.80, 1.30, 4.5),
    )
    for fx, fz, rw, rl, ph in floe_specs:
        bob = tide_y + 0.08 + swell * 0.95 * math.sin(beat_1x * math.pi * 0.5 + ph)
        tilt = 0.04 * math.sin(t * 0.9 + ph)
        drift_z = fz + 0.35 * math.sin(t * 0.12 + ph)
        add_box(
            mesh,
            (fx, bob, drift_z),
            (rw, 0.07, rl),
            COL_ICE_FLOE,
            rot=rot_y(ph * 0.7) @ rot_x(tilt),
            rim=0.35,
            bias=0.06,
        )

    return mesh


# ---------------------------------------------------------------------------
# Articulated Low-Poly Arctic Fox Pose & Mesh Builder
# ---------------------------------------------------------------------------


@dataclass
class FoxPose:  # pylint: disable=too-many-instance-attributes
    """Procedural articulation state for the Arctic Fox."""

    pos: np.ndarray
    yaw: float
    body_pitch: float
    head_yaw: float
    head_pitch: float
    head_roll: float
    ear_twitch: float
    trot_phase: float
    trot_amp: float
    sit_amt: float
    curl_amt: float
    pounce_stretch: float
    tail_sway: float
    nose_plunge: float
    scene_id: str


def build_arctic_fox_mesh(  # pylint: disable=too-many-locals,too-many-branches,too-many-statements
    pose: FoxPose,
) -> Mesh3D:
    """Build articulated low-poly white Arctic Fox from FoxPose."""
    mesh = Mesh3D()
    curl = _clamp(pose.curl_amt, 0.0, 1.0)
    sit = _clamp(pose.sit_amt, 0.0, 1.0) * (1.0 - curl)

    root_pos = pose.pos.astype(np.float32)
    root_rot = rot_y(pose.yaw)

    # Torso height & pitch
    torso_y = _lerp(0.42, 0.22, curl) + 0.06 * sit - 0.14 * pose.nose_plunge
    torso_pitch = pose.body_pitch - 0.38 * sit + 0.15 * curl
    torso_rot = root_rot @ rot_x(torso_pitch)
    torso_c = root_pos + np.array([0.0, torso_y, 0.0], dtype=np.float32)

    def _w(local_p: tuple[float, float, float], rm: np.ndarray = torso_rot) -> np.ndarray:
        return torso_c + (rm @ np.array(local_p, dtype=np.float32))

    # 1) Fluffy winter-coat torso & chest ruff
    body_len = 0.44 * (1.0 - 0.18 * curl) * (1.0 + 0.12 * pose.pounce_stretch)
    add_ellipsoid(
        mesh, _w((0.0, 0.0, 0.0)), (0.17, 0.16, body_len), COL_FOX_WHITE,
        rot=torso_rot, rings=3, sides=7, rim=0.35, bias=0.02,
    )
    # Fluffy chest ruff
    add_ellipsoid(
        mesh, _w((0.0, 0.02, body_len * 0.62)), (0.16, 0.16, 0.19), COL_FOX_CREAM,
        rot=torso_rot, rings=2, sides=6, rim=0.32, bias=0.02,
    )
    # Hindquarters
    add_ellipsoid(
        mesh, _w((0.0, -0.02, -body_len * 0.60)), (0.16, 0.15, 0.20), COL_FOX_WHITE,
        rot=torso_rot, rings=2, sides=6, rim=0.30, bias=0.02,
    )

    # 2) Neck, head, tapered snout, pointed Arctic fox ears, eyes & dark nose
    head_rot = (
        torso_rot
        @ rot_y(pose.head_yaw + 0.95 * curl)
        @ rot_x(pose.head_pitch + 0.28 * curl)
        @ rot_z(pose.head_roll)
    )
    neck_base = _w((0.0, 0.08, body_len * 0.72))
    head_c = _w((0.08 * curl, 0.20 - 0.08 * curl, body_len * 0.96 - 0.06 * curl))
    add_tapered_limb(mesh, neck_base, head_c, 0.11, 0.095, COL_FOX_CREAM, sides=6, bias=0.03)
    add_ellipsoid(
        mesh, head_c, (0.125, 0.105, 0.135), COL_FOX_WHITE,
        rot=head_rot, rings=2, sides=7, rim=0.36, bias=0.04,
    )

    # Tapered fox snout + black nose
    snout_base = head_c + head_rot @ np.array([0.0, -0.02, 0.09], dtype=np.float32)
    snout_tip = head_c + head_rot @ np.array([0.0, -0.038, 0.26], dtype=np.float32)
    add_tapered_limb(mesh, snout_base, snout_tip, 0.068, 0.024, COL_FOX_WHITE, sides=5, bias=0.05)
    add_ellipsoid(
        mesh, snout_tip, (0.025, 0.020, 0.025), COL_FOX_NOSE,
        rot=head_rot, rings=1, sides=5, rim=0.08, bias=0.06,
    )

    # Dark eyes
    for side in (-1.0, 1.0):
        eye_p = head_c + head_rot @ np.array([side * 0.072, 0.028, 0.085], dtype=np.float32)
        add_ellipsoid(
            mesh, eye_p, (0.018, 0.018 * (1.0 - 0.65 * curl) + 0.005, 0.018), COL_FOX_EYE,
            rot=head_rot, rings=1, sides=5, rim=0.05, bias=0.06,
        )

    # Pointed triangular Arctic fox ears (reactive to 2x high-band flux)
    for side in (-1.0, 1.0):
        ear_base = head_c + head_rot @ np.array([side * 0.072, 0.082, -0.015], dtype=np.float32)
        tw = 0.22 * pose.ear_twitch * side * (1.0 - 0.8 * curl)
        ear_tip = head_c + head_rot @ (
            rot_z(tw) @ np.array([side * 0.105, 0.215, 0.015], dtype=np.float32)
        )
        add_tapered_limb(mesh, ear_base, ear_tip, 0.048, 0.008, COL_FOX_WHITE, sides=4, bias=0.05)
        in_base = head_c + head_rot @ np.array([side * 0.070, 0.088, 0.006], dtype=np.float32)
        in_tip = head_c + head_rot @ (
            rot_z(tw) @ np.array([side * 0.098, 0.185, 0.022], dtype=np.float32)
        )
        add_tapered_limb(mesh, in_base, in_tip, 0.028, 0.005, COL_FOX_EAR_IN, sides=3, bias=0.06)

    # 3) Four articulated legs (trot, sit, curl, or snow-dive reach)
    for side in (-1.0, 1.0):
        # Front leg
        sh = _w((side * 0.105, -0.08, body_len * 0.52))
        if curl > 0.4:
            paw = root_pos + root_rot @ np.array([side * 0.11, 0.06, 0.26], dtype=np.float32)
            knee = 0.5 * (sh + paw) + np.array([0.0, 0.02, 0.04], dtype=np.float32)
        elif pose.pounce_stretch > 0.15:
            # Extended forward dive paws
            paw = _w((side * 0.085, -0.18, body_len * 1.12))
            knee = _w((side * 0.095, -0.14, body_len * 0.82))
        else:
            ph = pose.trot_phase + (0.0 if side > 0 else math.pi)
            sz = 0.16 * pose.trot_amp * math.sin(ph)
            ly = max(0.0, math.cos(ph)) * 0.08 * pose.trot_amp
            paw = root_pos + root_rot @ np.array(
                [side * 0.105, 0.02 + ly, 0.24 + sz], dtype=np.float32
            )
            knee = 0.5 * (sh + paw) + root_rot @ np.array([0.0, 0.02, -0.03], dtype=np.float32)
        add_tapered_limb(mesh, sh, knee, 0.044, 0.032, COL_FOX_CREAM, sides=5, bias=0.02)
        add_tapered_limb(mesh, knee, paw, 0.030, 0.022, COL_FOX_PAW, sides=5, bias=0.03)

        # Hind leg
        hip = _w((side * 0.115, -0.07, -body_len * 0.56))
        if curl > 0.4 or sit > 0.4:
            paw_h = root_pos + root_rot @ np.array([side * 0.14, 0.04, -0.12], dtype=np.float32)
            hock = root_pos + root_rot @ np.array([side * 0.15, 0.12, -0.34], dtype=np.float32)
        elif pose.pounce_stretch > 0.15:
            # Hind legs kicked back in mousing leap
            hock = _w((side * 0.11, -0.14, -body_len * 0.95))
            paw_h = _w((side * 0.10, -0.18, -body_len * 1.28))
        else:
            ph = pose.trot_phase + (math.pi if side > 0 else 0.0)
            sz = 0.17 * pose.trot_amp * math.sin(ph)
            ly = max(0.0, math.cos(ph)) * 0.09 * pose.trot_amp
            paw_h = root_pos + root_rot @ np.array(
                [side * 0.115, 0.02 + ly, -0.26 + sz], dtype=np.float32
            )
            hock = 0.5 * (hip + paw_h) + root_rot @ np.array([0.0, 0.03, -0.06], dtype=np.float32)
        add_tapered_limb(mesh, hip, hock, 0.052, 0.034, COL_FOX_CREAM, sides=5, bias=0.02)
        add_tapered_limb(mesh, hock, paw_h, 0.032, 0.024, COL_FOX_PAW, sides=5, bias=0.03)

    # 4) Iconic bushy Arctic fox tail (5 welded tapered segments)
    tail_base = _w((0.0, 0.02, -body_len * 0.92))
    tail_pts = [tail_base]
    n_seg = 5
    for i in range(1, n_seg + 1):
        u = i / float(n_seg)
        if curl > 0.35:
            ang = -math.pi * 0.6 + u * (math.pi * 1.55)
            rad = 0.34
            pt = root_pos + root_rot @ np.array(
                [math.sin(ang) * rad, 0.12 + 0.04 * math.sin(u * math.pi), math.cos(ang) * rad],
                dtype=np.float32,
            )
        else:
            sway = 0.16 * math.sin(u * 2.5 + pose.tail_sway)
            lift = 0.12 * math.sin(u * math.pi * 0.85) + 0.38 * pose.nose_plunge * u
            pt = tail_base + torso_rot @ np.array([sway, lift, -0.58 * u], dtype=np.float32)
        tail_pts.append(pt)

    radii_t = (0.065, 0.098, 0.112, 0.095, 0.062, 0.022)
    for i in range(n_seg):
        col_t = COL_FOX_WHITE if i < n_seg - 1 else COL_FOX_SHADE
        add_tapered_limb(
            mesh,
            tail_pts[i],
            tail_pts[i + 1],
            radii_t[i],
            radii_t[i + 1],
            col_t,
            sides=6,
            bias=0.03,
        )

    return mesh


# ---------------------------------------------------------------------------
# 8-Scene Choreography & Smooth Bar-Aligned Camera Director
# ---------------------------------------------------------------------------


def scene_for_bar(bar_f: float) -> str:  # pylint: disable=too-many-return-statements
    """Map 0-based floating bar index to the 8 arrangement scenes."""
    if bar_f < 16.0:
        return "intro_cliffside"
    if bar_f < 32.0:
        return "verse_patrol"
    if bar_f < 40.0:
        return "predrop_hover"
    if bar_f < 56.0:
        return "drop_a_pounce"
    if bar_f < 72.0:
        return "breakdown_den"
    if bar_f < 80.0:
        return "build_emerging"
    if bar_f < 104.0:
        return "drop_b_fjord"
    return "outro_horizon"


def compute_fox_and_camera(  # pylint: disable=too-many-locals,too-many-branches,too-many-statements,too-many-return-statements
    bar_f: float,
    t: float,
    beat_1x: float,
    beat_2x: float,
    high_flux: float,
) -> tuple[FoxPose, np.ndarray, np.ndarray, float]:
    """Return (FoxPose, cam_pos, cam_target, powder_burst_intensity) for current frame.

    Camera cuts are strictly aligned to bar boundaries with smooth gentle pans (no shake).
    """
    scene = scene_for_bar(bar_f)
    ear_tw = math.sin(beat_2x * math.pi) * (0.25 + 0.75 * high_flux)
    tail_sw = beat_1x * 0.65
    powder_burst = 0.0

    # 1) Intro (bars 0..16): wide sweeping aerial pan over cliffs & fjord; fox stands on ridge
    if scene == "intro_cliffside":
        u = _clamp(bar_f / 16.0, 0.0, 1.0)
        fx, fz = -3.8, -1.0
        fy = terrain_height(fx, fz)
        pose = FoxPose(
            pos=np.array([fx, fy, fz], dtype=np.float32),
            yaw=math.pi * 0.45,
            body_pitch=0.0,
            head_yaw=0.18 * math.sin(t * 0.5),
            head_pitch=-0.06,
            head_roll=0.0,
            ear_twitch=ear_tw,
            trot_phase=0.0,
            trot_amp=0.0,
            sit_amt=0.0,
            curl_amt=0.0,
            pounce_stretch=0.0,
            tail_sway=tail_sw,
            nose_plunge=0.0,
            scene_id=scene,
        )
        cam_pos = np.array(
            [_lerp(8.5, 2.2, u), _lerp(6.8, 3.8, u), _lerp(-11.5, -5.2, u)], dtype=np.float32
        )
        cam_tgt = np.array([-2.2, fy + 0.35, -0.5], dtype=np.float32)
        return pose, cam_pos, cam_tgt, powder_burst

    # 2) Verse A (bars 16..32): low side-tracking shot along rocky coast, fox patrolling & sniffing
    if scene == "verse_patrol":
        u = _clamp((bar_f - 16.0) / 16.0, 0.0, 1.0)
        fx = 0.95 + 0.25 * math.sin(u * math.pi * 2.0)
        fz = _lerp(-8.0, 4.5, u)
        fy = terrain_height(fx, fz)
        # Periodic sniffing dips near shore
        sniff = max(0.0, math.sin(bar_f * math.pi * 0.5))
        pose = FoxPose(
            pos=np.array([fx, fy, fz], dtype=np.float32),
            yaw=0.08 * math.cos(u * math.pi * 2.0),
            body_pitch=0.10 * sniff,
            head_yaw=0.22 * math.sin(t * 1.1),
            head_pitch=0.38 * sniff,
            head_roll=0.0,
            ear_twitch=ear_tw,
            trot_phase=t * 7.2,
            trot_amp=0.85,
            sit_amt=0.0,
            curl_amt=0.0,
            pounce_stretch=0.0,
            tail_sway=tail_sw,
            nose_plunge=0.0,
            scene_id=scene,
        )
        cam_pos = np.array([fx + 3.4, fy + 1.05, fz - 1.2], dtype=np.float32)
        cam_tgt = np.array([fx, fy + 0.42, fz + 0.6], dtype=np.float32)
        return pose, cam_pos, cam_tgt, powder_burst

    # 3) Pre-Drop (bars 32..40): tighter close-up, fox freezes, ears perked, head tilting at snow
    if scene == "predrop_hover":
        u = _clamp((bar_f - 32.0) / 8.0, 0.0, 1.0)
        fx, fz = -0.5, 4.6
        fy = terrain_height(fx, fz)
        tilt = 0.42 * math.sin(u * math.pi * 1.8)
        crouch = _smoothstep(0.65, 1.0, u)
        pose = FoxPose(
            pos=np.array([fx, fy - 0.06 * crouch, fz], dtype=np.float32),
            yaw=-0.35,
            body_pitch=0.14 * crouch,
            head_yaw=0.10 * math.sin(t * 2.0),
            head_pitch=0.32 + 0.16 * crouch,
            head_roll=tilt,
            ear_twitch=ear_tw * 1.25,
            trot_phase=0.0,
            trot_amp=0.0,
            sit_amt=0.0,
            curl_amt=0.0,
            pounce_stretch=0.0,
            tail_sway=tail_sw * 0.4,
            nose_plunge=0.0,
            scene_id=scene,
        )
        cam_pos = np.array(
            [fx + _lerp(2.4, 1.65, u), fy + _lerp(0.95, 0.72, u), fz + _lerp(1.4, 1.05, u)],
            dtype=np.float32,
        )
        cam_tgt = np.array([fx, fy + 0.45, fz + 0.12], dtype=np.float32)
        return pose, cam_pos, cam_tgt, powder_burst

    # 4) Drop A (bars 40..56): iconic snow-dive mousing pounce + wide fjord horizon cuts
    if scene == "drop_a_pounce":
        # 4-bar cycles: bars 0..2 pounce arc + plunge + shake, bars 2..4 wide fjord horizon cut
        cyc = (bar_f - 40.0) % 4.0
        fx0, fz0 = -0.5, 4.6
        if cyc < 2.0:
            # 0..0.45: high ballistic arc; 0.45..1.35: nose plunge; 1.35..2.0: pop out
            if cyc < 0.45:
                lu = cyc / 0.45
                arc_y = 1.65 * math.sin(lu * math.pi)
                fx = fx0 - 0.85 * lu
                fz = fz0 + 0.65 * lu
                fy = terrain_height(fx, fz) + arc_y
                pitch = _lerp(-0.85, 1.18, lu)
                stretch = math.sin(lu * math.pi)
                plunge = 0.0
            elif cyc < 1.35:
                pu = (cyc - 0.45) / 0.90
                fx, fz = fx0 - 0.85, fz0 + 0.65
                fy = terrain_height(fx, fz)
                pitch = 1.15 * (1.0 - 0.25 * pu)
                stretch = 0.0
                plunge = 1.0 - 0.2 * pu
                if cyc < 0.95:
                    powder_burst = 1.0 - (cyc - 0.45) / 0.50
            else:
                ru = (cyc - 1.35) / 0.65
                fx, fz = fx0 - 0.85, fz0 + 0.65
                fy = terrain_height(fx, fz)
                pitch = _lerp(0.85, 0.0, _smoothstep(0.0, 1.0, ru))
                stretch = 0.0
                plunge = _lerp(0.8, 0.0, _smoothstep(0.0, 1.0, ru))

            pose = FoxPose(
                pos=np.array([fx, fy, fz], dtype=np.float32),
                yaw=-0.72,
                body_pitch=pitch,
                head_yaw=0.0,
                head_pitch=0.18 if plunge > 0.2 else 0.0,
                head_roll=0.0,
                ear_twitch=ear_tw,
                trot_phase=0.0,
                trot_amp=0.0,
                sit_amt=0.0,
                curl_amt=0.0,
                pounce_stretch=stretch,
                tail_sway=tail_sw * 1.4,
                nose_plunge=plunge,
                scene_id=scene,
            )
            cam_pos = np.array(
                [fx + 2.8, terrain_height(fx, fz) + 1.35, fz + 2.2], dtype=np.float32
            )
            cam_tgt = np.array([fx, terrain_height(fx, fz) + 0.55, fz], dtype=np.float32)
            return pose, cam_pos, cam_tgt, powder_burst

        # Wide fjord horizon cut (bars 2..4 of each 4-bar cycle)
        wu = (cyc - 2.0) / 2.0
        fx, fz = -1.2, 5.2
        fy = terrain_height(fx, fz)
        pose = FoxPose(
            pos=np.array([fx, fy, fz], dtype=np.float32),
            yaw=math.pi * 0.48,
            body_pitch=0.0,
            head_yaw=0.12 * math.sin(t * 1.2),
            head_pitch=-0.08,
            head_roll=0.0,
            ear_twitch=ear_tw,
            trot_phase=0.0,
            trot_amp=0.0,
            sit_amt=0.0,
            curl_amt=0.0,
            pounce_stretch=0.0,
            tail_sway=tail_sw,
            nose_plunge=0.0,
            scene_id=scene,
        )
        cam_pos = np.array([_lerp(-5.2, -4.4, wu), 3.4, _lerp(1.5, 3.2, wu)], dtype=np.float32)
        cam_tgt = np.array([6.5, 1.4, 4.5], dtype=np.float32)
        return pose, cam_pos, cam_tgt, powder_burst

    # 5) Breakdown (bars 56..72): intimate slow dolly, fox curling inside sheltered basalt-snow den
    if scene == "breakdown_den":
        u = _clamp((bar_f - 56.0) / 16.0, 0.0, 1.0)
        den_x, den_z = -2.4, 1.5
        den_y = terrain_height(den_x, den_z)
        curl = _smoothstep(0.08, 0.35, u)
        pose = FoxPose(
            pos=np.array([den_x - 0.1, den_y + 0.06, den_z], dtype=np.float32),
            yaw=math.pi * 0.55,
            body_pitch=0.0,
            head_yaw=0.0,
            head_pitch=0.0,
            head_roll=0.0,
            ear_twitch=ear_tw * 0.2,
            trot_phase=0.0,
            trot_amp=0.0,
            sit_amt=0.0,
            curl_amt=curl,
            pounce_stretch=0.0,
            tail_sway=0.0,
            nose_plunge=0.0,
            scene_id=scene,
        )
        cam_pos = np.array(
            [
                den_x + _lerp(2.7, 1.9, u),
                den_y + _lerp(0.82, 0.66, u),
                den_z + _lerp(1.15, 0.55, u),
            ],
            dtype=np.float32,
        )
        cam_tgt = np.array([den_x - 0.15, den_y + 0.32, den_z], dtype=np.float32)
        return pose, cam_pos, cam_tgt, powder_burst

    # 6) Build (bars 72..80): over-the-shoulder from inside den looking out at glowing horizon
    if scene == "build_emerging":
        u = _clamp((bar_f - 72.0) / 8.0, 0.0, 1.0)
        den_x, den_z = -2.4, 1.5
        fx = _lerp(den_x - 0.1, den_x + 1.55, _smoothstep(0.15, 1.0, u))
        fz = den_z + 0.25 * u
        fy = terrain_height(fx, fz)
        walk = _smoothstep(0.15, 0.35, u)
        pose = FoxPose(
            pos=np.array([fx, fy, fz], dtype=np.float32),
            yaw=math.pi * 0.46,
            body_pitch=0.0,
            head_yaw=0.14 * math.sin(u * math.pi),
            head_pitch=-0.08,
            head_roll=0.0,
            ear_twitch=ear_tw,
            trot_phase=t * 5.8,
            trot_amp=0.65 * walk,
            sit_amt=0.0,
            curl_amt=1.0 - _smoothstep(0.0, 0.25, u),
            pounce_stretch=0.0,
            tail_sway=tail_sw,
            nose_plunge=0.0,
            scene_id=scene,
        )
        cam_pos = np.array(
            [den_x - 0.65 + 0.55 * u, terrain_height(den_x, den_z) + 0.68, den_z - 0.32],
            dtype=np.float32,
        )
        cam_tgt = np.array([fx + 3.5, fy + 0.95, fz + 0.6], dtype=np.float32)
        return pose, cam_pos, cam_tgt, powder_burst

    # 7) Drop B (bars 80..104): alternating cuts — cliff trot, playful snow dive, panoramic vista
    if scene == "drop_b_fjord":
        rel_bar = bar_f - 80.0
        block = int(rel_bar // 4.0) % 3
        bu = (rel_bar % 4.0) / 4.0
        if block == 0:
            # Cliff overlook trot
            fx = -3.6
            fz = _lerp(-3.5, 3.5, bu)
            fy = terrain_height(fx, fz)
            pose = FoxPose(
                pos=np.array([fx, fy, fz], dtype=np.float32),
                yaw=0.06,
                body_pitch=0.0,
                head_yaw=0.20,
                head_pitch=-0.04,
                head_roll=0.0,
                ear_twitch=ear_tw,
                trot_phase=t * 8.2,
                trot_amp=1.0,
                sit_amt=0.0,
                curl_amt=0.0,
                pounce_stretch=0.0,
                tail_sway=tail_sw,
                nose_plunge=0.0,
                scene_id=scene,
            )
            cam_pos = np.array([fx + 3.8, fy + 1.1, fz - 1.8], dtype=np.float32)
            cam_tgt = np.array([fx, fy + 0.45, fz + 0.8], dtype=np.float32)
            return pose, cam_pos, cam_tgt, powder_burst

        if block == 1:
            # Playful snow-dive repeat
            cyc = rel_bar % 2.0
            fx0, fz0 = -0.2, 6.2
            if cyc < 0.45:
                lu = cyc / 0.45
                fx = fx0 - 0.8 * lu
                fz = fz0 + 0.5 * lu
                fy = terrain_height(fx, fz) + 1.75 * math.sin(lu * math.pi)
                pitch = _lerp(-0.9, 1.2, lu)
                stretch = math.sin(lu * math.pi)
                plunge = 0.0
            elif cyc < 1.35:
                fx, fz = fx0 - 0.8, fz0 + 0.5
                fy = terrain_height(fx, fz)
                pitch, stretch, plunge = 1.05, 0.0, 0.92
                if cyc < 0.95:
                    powder_burst = 1.0 - (cyc - 0.45) / 0.50
            else:
                ru = (cyc - 1.35) / 0.65
                fx, fz = fx0 - 0.8, fz0 + 0.5
                fy = terrain_height(fx, fz)
                pitch = _lerp(0.85, 0.0, ru)
                stretch, plunge = 0.0, _lerp(0.8, 0.0, ru)

            pose = FoxPose(
                pos=np.array([fx, fy, fz], dtype=np.float32),
                yaw=-0.62,
                body_pitch=pitch,
                head_yaw=0.0,
                head_pitch=0.12,
                head_roll=0.0,
                ear_twitch=ear_tw,
                trot_phase=0.0,
                trot_amp=0.0,
                sit_amt=0.0,
                curl_amt=0.0,
                pounce_stretch=stretch,
                tail_sway=tail_sw * 1.4,
                nose_plunge=plunge,
                scene_id=scene,
            )
            cam_pos = np.array(
                [fx + 3.0, terrain_height(fx, fz) + 1.45, fz - 2.3], dtype=np.float32
            )
            cam_tgt = np.array([fx, terrain_height(fx, fz) + 0.55, fz], dtype=np.float32)
            return pose, cam_pos, cam_tgt, powder_burst

        # Elevated panoramic Westfjords vista
        fx, fz = -3.4, 2.0
        fy = terrain_height(fx, fz)
        pose = FoxPose(
            pos=np.array([fx, fy, fz], dtype=np.float32),
            yaw=math.pi * 0.48,
            body_pitch=0.0,
            head_yaw=0.10 * math.sin(t),
            head_pitch=-0.06,
            head_roll=0.0,
            ear_twitch=ear_tw,
            trot_phase=0.0,
            trot_amp=0.0,
            sit_amt=0.0,
            curl_amt=0.0,
            pounce_stretch=0.0,
            tail_sway=tail_sw,
            nose_plunge=0.0,
            scene_id=scene,
        )
        cam_pos = np.array(
            [_lerp(5.5, 7.2, bu), _lerp(5.8, 6.6, bu), _lerp(-6.5, -2.5, bu)], dtype=np.float32
        )
        cam_tgt = np.array([-1.5, 1.8, 2.5], dtype=np.float32)
        return pose, cam_pos, cam_tgt, powder_burst

    # 8) Outro (bars 104..120): slow rising crane pull-back; fox sits watching calm sea horizon
    u = _clamp((bar_f - 104.0) / 16.0, 0.0, 1.0)
    fx, fz = -1.6, 2.2
    fy = terrain_height(fx, fz)
    pose = FoxPose(
        pos=np.array([fx, fy, fz], dtype=np.float32),
        yaw=math.pi * 0.50,
        body_pitch=0.0,
        head_yaw=0.08 * math.sin(t * 0.4),
        head_pitch=-0.06,
        head_roll=0.0,
        ear_twitch=ear_tw * 0.35,
        trot_phase=0.0,
        trot_amp=0.0,
        sit_amt=1.0,
        curl_amt=0.0,
        pounce_stretch=0.0,
        tail_sway=tail_sw * 0.35,
        nose_plunge=0.0,
        scene_id=scene,
    )
    cam_pos = np.array(
        [_lerp(-4.2, -7.8, u), _lerp(1.9, 6.4, u), _lerp(0.2, -5.8, u)], dtype=np.float32
    )
    cam_tgt = np.array([_lerp(1.8, 7.5, u), _lerp(0.9, 1.6, u), 2.5], dtype=np.float32)
    return pose, cam_pos, cam_tgt, powder_burst


# ---------------------------------------------------------------------------
# Software 3D Renderer (Arctic Twilight Sky, Aurora, Snow Flurry, Powder Burst)
# ---------------------------------------------------------------------------


class HornstrandirRenderer:  # pylint: disable=too-many-instance-attributes,too-few-public-methods
    """Flat-shaded 3D software renderer for Hornstrandir Drift."""

    def __init__(
        self,
        pygame_mod,
        audio: HornstrandirAudioData,
        *,
        width: int = NATIVE_W,
        height: int = NATIVE_H,
    ) -> None:
        self.pg = pygame_mod
        self.audio = audio
        self.width = int(width)
        self.height = int(height)
        self.canvas = pygame_mod.Surface((self.width, self.height))
        self.static_world = build_westfjords_static_mesh().finalize()
        self.last_scene: str = "intro_cliffside"
        self.last_tri_count: int = 0

        # Deterministic snow flurry particles & shore sea-spray glints
        rng = np.random.default_rng(14901)
        self.n_snow = 110
        self.snow_x = rng.uniform(0.0, float(self.width), self.n_snow).astype(np.float32)
        self.snow_y = rng.uniform(0.0, float(self.height), self.n_snow).astype(np.float32)
        self.snow_spd = rng.uniform(18.0, 56.0, self.n_snow).astype(np.float32)
        self.snow_sz = rng.choice([1, 1, 2], size=self.n_snow)

        # Deterministic pounce snow-powder burst vectors
        self.n_burst = 24
        ang = rng.uniform(0.0, 2.0 * math.pi, self.n_burst)
        rad = rng.uniform(0.25, 1.05, self.n_burst)
        self.burst_dir = np.column_stack(
            (np.cos(ang) * rad, rng.uniform(0.45, 1.45, self.n_burst), np.sin(ang) * rad)
        ).astype(np.float32)

    def _draw_sky_and_aurora(  # pylint: disable=too-many-locals
        self, t: float, bass_rms: float, saws_rms: float, scene: str
    ) -> None:
        """Render pale Arctic twilight / crisp dawn sky gradient + audio-reactive aurora ribbon."""
        w, h = self.width, self.height
        # Subtle sky tint pulse on supersaw chord hits
        glow = 0.25 * bass_rms + 0.75 * saws_rms
        top_c = np.array([22.0 + 10.0 * glow, 36.0 + 14.0 * glow, 64.0 + 18.0 * glow])
        mid_c = np.array([62.0 + 22.0 * glow, 88.0 + 26.0 * glow, 122.0 + 22.0 * glow])
        hor_c = np.array([154.0 + 34.0 * glow, 174.0 + 30.0 * glow, 196.0 + 20.0 * glow])
        if scene == "breakdown_den":
            top_c *= 0.78
            mid_c *= 0.80
            hor_c *= 0.82

        bands = 24
        band_h = max(1, (h // 2 + bands) // bands)
        for i in range(bands):
            u = i / float(max(1, bands - 1))
            col = top_c * (1.0 - 2.0 * u) + mid_c * (2.0 * u) if u < 0.5 else (
                mid_c * (2.0 - 2.0 * u) + hor_c * (2.0 * u - 1.0)
            )
            c_t = (
                int(_clamp(col[0], 0, 250)),
                int(_clamp(col[1], 0, 250)),
                int(_clamp(col[2], 0, 250)),
            )
            self.pg.draw.rect(self.canvas, c_t, (0, i * band_h, w, band_h + 1))
        # Lower horizon fill behind water
        self.pg.draw.rect(self.canvas, COL_FJORD_DEEP, (0, h // 2, w, h - h // 2))

        # Distant aurora / horizon glow ribbon driven by 1x bass + supersaw swells
        ribbon_alpha = _clamp(0.18 + 0.65 * glow, 0.0, 1.0)
        if ribbon_alpha > 0.08:
            pts: list[tuple[int, int]] = []
            for ix in range(0, w + 16, 16):
                nx = ix / float(w)
                ry = (
                    h * 0.24
                    + 18.0 * math.sin(nx * 5.2 + t * 0.35)
                    + 8.0 * math.cos(nx * 9.5 - t * 0.22)
                )
                pts.append((ix, int(ry)))
            c_aur = (
                int(_clamp(85 + 75 * ribbon_alpha, 0, 240)),
                int(_clamp(170 + 68 * ribbon_alpha, 0, 245)),
                int(_clamp(168 + 65 * ribbon_alpha, 0, 248)),
            )
            if len(pts) >= 2:
                self.pg.draw.lines(self.canvas, c_aur, False, pts, 3)

    def _draw_snow_flurry(  # pylint: disable=too-many-locals
        self, t: float, beat_2x: float, high_flux: float, saws_rms: float
    ) -> None:
        """Render wind-blown snow flurry & ice-crystal sparkle driven by 2x high-band flux."""
        w, h = self.width, self.height
        active_n = int(_clamp(42 + 68 * (0.4 * saws_rms + 0.6 * high_flux), 36, self.n_snow))
        wind_x = 42.0 + 36.0 * high_flux
        shimmer = 0.5 + 0.5 * math.sin(beat_2x * math.pi)
        for i in range(active_n):
            px = int((self.snow_x[i] + t * wind_x * (0.6 + 0.01 * self.snow_spd[i])) % w)
            py = int((self.snow_y[i] + t * self.snow_spd[i]) % h)
            bright = int(_clamp(198 + 52 * high_flux * shimmer, 180, 255))
            col = (bright, bright, min(255, bright + 6))
            sz = int(self.snow_sz[i])
            if sz <= 1:
                self.canvas.set_at((px, py), col)
            else:
                self.pg.draw.rect(self.canvas, col, (px, py, sz, sz))

    @staticmethod
    def _camera_basis(cam_pos: np.ndarray, cam_tgt: np.ndarray) -> np.ndarray:
        fwd = _unit(cam_tgt - cam_pos)
        world_up = np.array([0.0, 1.0, 0.0], dtype=np.float32)
        right = _unit(np.cross(fwd, world_up))
        up = _unit(np.cross(right, fwd))
        return np.vstack((right, up, fwd)).astype(np.float32)

    def render_frame(self, frame_idx: int):  # pylint: disable=too-many-locals,too-many-statements
        """Render a single deterministic frame at index frame_idx."""
        fi = max(0, min(self.audio.total_frames - 1, int(frame_idx)))
        t = fi / float(self.audio.fps)
        bar_f = float(self.audio.bar_float[fi])
        b1 = float(self.audio.beat_1x[fi])
        b2 = float(self.audio.beat_2x[fi])
        bass = float(self.audio.bass_rms[fi])
        saws = float(self.audio.saws_rms[fi])
        hi = float(self.audio.high_flux[fi])

        pose, cam_pos, cam_tgt, powder_burst = compute_fox_and_camera(bar_f, t, b1, b2, hi)
        self.last_scene = pose.scene_id

        self._draw_sky_and_aurora(t, bass, saws, pose.scene_id)

        # Assemble dynamic meshes: static Westfjords + fjord water/floes + Arctic fox + powder burst
        water_parts = build_fjord_water_and_floes(t, b1, bass).finalize()
        fox_parts = build_arctic_fox_mesh(pose).finalize()

        mesh_list = [self.static_world, water_parts, fox_parts]
        if powder_burst > 0.02:
            burst_mesh = Mesh3D()
            age = 1.0 - powder_burst
            for idx in range(self.n_burst):
                d = self.burst_dir[idx]
                p = pose.pos + np.array(
                    [d[0] * age * 1.4, max(0.02, d[1] * age - 0.85 * age * age), d[2] * age * 1.4],
                    dtype=np.float32,
                )
                sz = 0.055 * powder_burst + 0.015
                add_box(burst_mesh, p, (sz, sz, sz), COL_SNOW_PURE, emissive=True, bias=0.12)
            mesh_list.append(burst_mesh.finalize())

        parts_v, parts_f, parts_c, parts_e, parts_r, parts_b = [], [], [], [], [], []
        v_off = 0
        for mv, mf, mc, me, mr, mb in mesh_list:
            if mv.shape[0] == 0:
                continue
            parts_v.append(mv)
            parts_f.append(mf + v_off)
            parts_c.append(mc)
            parts_e.append(me)
            parts_r.append(mr)
            parts_b.append(mb)
            v_off += mv.shape[0]

        verts = np.concatenate(parts_v)
        faces = np.concatenate(parts_f)
        colors = np.concatenate(parts_c)
        emissive = np.concatenate(parts_e)
        rim_w = np.concatenate(parts_r)
        bias = np.concatenate(parts_b)

        rot = self._camera_basis(cam_pos, cam_tgt)
        cam_v = (verts - cam_pos) @ rot.T
        tri_v = cam_v[faces]
        valid = tri_v[:, :, 2].min(axis=1) > 0.20

        w_tri = verts[faces]
        normals = np.cross(w_tri[:, 1] - w_tri[:, 0], w_tri[:, 2] - w_tri[:, 0])
        n_len = np.linalg.norm(normals, axis=1, keepdims=True)
        valid &= n_len[:, 0] > 1e-8

        focal = float(self.width) * 0.90
        zs = np.maximum(tri_v[:, :, 2], 0.20)
        sx = np.round((tri_v[:, :, 0] / zs) * focal + self.width * 0.5)
        sy = np.round(-(tri_v[:, :, 1] / zs) * focal + self.height * 0.5)
        valid &= (sx.max(axis=1) >= -24) & (sx.min(axis=1) <= self.width + 24)
        valid &= (sy.max(axis=1) >= -24) & (sy.min(axis=1) <= self.height + 24)

        tri_v, w_tri, colors = tri_v[valid], w_tri[valid], colors[valid]
        normals = normals[valid] / n_len[valid]
        emissive, rim_w, bias = emissive[valid], rim_w[valid], bias[valid]
        sx, sy = sx[valid].astype(np.int32), sy[valid].astype(np.int32)
        self.last_tri_count = int(tri_v.shape[0])

        # Arctic dawn directional light + supersaw aurora rim glow
        light_dir = _unit(np.array([0.65, 0.58, -0.48], dtype=np.float32))
        key_rgb = np.array(
            [0.66 + 0.14 * saws, 0.72 + 0.12 * saws, 0.80 + 0.10 * saws], dtype=np.float32
        )
        amb_rgb = np.array([0.36, 0.42, 0.52], dtype=np.float32)
        if pose.scene_id == "breakdown_den":
            key_rgb *= 0.82
            amb_rgb = np.array([0.34, 0.36, 0.44], dtype=np.float32)

        n_dot = np.abs(normals @ light_dir)
        light = amb_rgb[None, :] + n_dot[:, None] * key_rgb[None, :]
        centers = w_tri.mean(axis=1)
        view = _unit_rows(cam_pos - centers)
        fresnel = np.power(1.0 - np.abs(np.sum(normals * view, axis=1)), 2.0)
        rim_col = np.array([[0.72, 0.90, 0.98]], dtype=np.float32)
        light += (fresnel * rim_w * (0.24 + 0.22 * saws))[:, None] * rim_col

        shaded = np.where(emissive[:, None], colors, colors * light)
        depths = tri_v[:, :, 2].mean(axis=1)
        fog_col = np.array(
            [118.0 + 24.0 * saws, 142.0 + 20.0 * saws, 168.0 + 16.0 * saws], dtype=np.float32
        )
        fog_f = np.clip((depths - 5.5) / 28.0, 0.0, 0.72)
        final_rgb = shaded * (1.0 - fog_f[:, None]) + fog_col[None, :] * fog_f[:, None]
        final_u8 = np.clip(final_rgb, 0, 248).astype(np.uint8)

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

        self._draw_snow_flurry(t, b2, hi, saws)

        # Smooth fade to black over final 4 bars (bars 116..120)
        if bar_f >= 116.0:
            fade_u = _clamp((bar_f - 116.0) / 4.0, 0.0, 1.0)
            alpha = int(round(255.0 * _smoothstep(0.0, 1.0, fade_u)))
            if alpha > 0:
                overlay = self.pg.Surface((self.width, self.height))
                overlay.fill((0, 0, 0))
                overlay.set_alpha(alpha)
                surf.blit(overlay, (0, 0))

        return surf


# ---------------------------------------------------------------------------
# Audio Loader, Interactive Preview (60 FPS) & Headless MP4 Exporter (30 FPS)
# ---------------------------------------------------------------------------


def _load_track_audio_and_map(
    track_name: str, *, fps: int
) -> tuple[np.ndarray, HornstrandirAudioData, dict]:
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
    audio = extract_hornstrandir_audio_data(
        master_mono,
        sr,
        amap,
        fps=fps,
        drums_mono=_load_optional_stem(track_name, "drums"),
        sub_mono=_load_optional_stem(track_name, "sub_bass"),
        saws_mono=_load_optional_stem(track_name, "supersaws"),
        lead_mono=_load_optional_stem(track_name, "lead"),
    )
    return stereo_i16, audio, amap


def run_visualizer(track_name: str = TRACK_ID) -> int:  # pylint: disable=too-many-locals
    """Launch 960x720 @ 60 FPS live interactive 3D preview synced to master.ogg."""
    import pygame  # pylint: disable=import-outside-toplevel

    stereo_i16, audio, _ = _load_track_audio_and_map(track_name, fps=PREVIEW_FPS)
    pygame.mixer.pre_init(SAMPLE_RATE, -16, 2, 1024)
    pygame.init()
    screen = pygame.display.set_mode((PREVIEW_W, PREVIEW_H))
    pygame.display.set_caption(f"Hornstrandir Drift 3D — {track_name}")
    clock = pygame.time.Clock()
    renderer = HornstrandirRenderer(pygame, audio, width=NATIVE_W, height=NATIVE_H)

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
    renderer = HornstrandirRenderer(pygame, audio, width=NATIVE_W, height=NATIVE_H)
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
        "-crf", "17",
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
            if (f_idx + 1) % (FPS * 15) == 0 or f_idx + 1 == total_frames:
                print(f"  Frame {f_idx + 1}/{total_frames} ({renderer.last_scene})")
        proc.stdin.close()
        ret = proc.wait()

    pygame.quit()
    if ret == 0:
        print(f"Wrote MP4 video: {out_file}")
    return int(ret)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Hornstrandir Drift 3D Arctic Fox Visualizer")
    parser.add_argument(
        "--track", default=TRACK_ID, help="Track name (default: hornstrandir_drift)"
    )
    parser.add_argument(
        "--export-video", action="store_true", help="Export 1280x960 @ 30 FPS MP4"
    )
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
