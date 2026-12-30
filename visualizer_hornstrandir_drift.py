#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright 2026 Dustin Massop
"""3D low-poly Arctic Fox in the Westfjords (Hornstrandir) visualizer & MP4 exporter.

Pure Pygame + NumPy flat-shaded 3D software renderer (zero external assets) for
Hornstrandir Drift (140 BPM / 120 bars Arctic Future Bass). Features:
  - Clean Arctic twilight sky gradient (#1f2e42 zenith -> #7a9ab8/#a6bdd1 horizon, zero
    clouds) with subtle foreground drifting snow specks.
  - 3 completely isolated environment zones so the den NEVER appears on the beach or
    tundra: Zone A (Coastal Shoreline), Zone B (Inland Tundra Plateau), Zone C (Hillside Den).
  - Foot-locked stance/swing Arctic fox gait (60% planted stance holding world-space paw
    coordinates on surface_height, 40% lifted swing arc) coupled to body height & slope
    pitch at realistic speeds (0.7 m/s patrol walk, 1.9 m/s light trot).
  - Deeply grounded distant mountain ridges (base_y = -24.0, horizon-blended #5e768f-#7b95af),
    recessed multi-rock Zone C den cavity with clear entrance framing, and deeply embedded
    shoreline boulders (-0.35 * radius) with water-seated drift-ice slabs.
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

# Strict camera clearance above zone terrain/rocks
MIN_CAM_CLEARANCE: float = 2.5

# Fox anatomical hip height & gait stance ratio
HIP_HEIGHT: float = 0.40
STANCE_RATIO: float = 0.60

# Isolated environment zone identifiers
ZONE_SHORELINE: str = "zone_a_shoreline"
ZONE_TUNDRA: str = "zone_b_tundra"
ZONE_DEN: str = "zone_c_den"
ALL_ZONES: tuple[str, ...] = (ZONE_SHORELINE, ZONE_TUNDRA, ZONE_DEN)

# Terrain grid bounds for exact bilinear height interpolation per zone
GRID_X_MIN: float = -14.0
GRID_X_MAX: float = 10.0
GRID_Z_MIN: float = -18.0
GRID_Z_MAX: float = 24.0
GRID_NX: int = 29
GRID_NZ: int = 37

# Natural sculpted Westfjords palette (no checkerboard, horizon-blended distant ridges)
COL_BASALT_DEEP = np.array([38.0, 48.0, 61.0], dtype=np.float32)      # #26303d
COL_BASALT_MID = np.array([56.0, 68.0, 82.0], dtype=np.float32)       # #384452
COL_PEBBLE_WET = np.array([36.0, 42.0, 50.0], dtype=np.float32)
COL_SNOW_CREST = np.array([216.0, 230.0, 242.0], dtype=np.float32)    # #d8e6f2
COL_SNOW_SHADOW = np.array([157.0, 180.0, 204.0], dtype=np.float32)   # #9db4cc
COL_RIDGE_NEAR = np.array([70.0, 92.0, 115.0], dtype=np.float32)      # #465c73 near midground
COL_RIDGE_MID = np.array([100.0, 127.0, 154.0], dtype=np.float32)     # #647f9a misty mid ridge
COL_RIDGE_FAR = np.array([134.0, 162.0, 190.0], dtype=np.float32)     # #86a2be pale far peaks
COL_LICHEN = np.array([112.0, 126.0, 108.0], dtype=np.float32)
COL_SEDGE_DRY = (138, 126, 94)
COL_TIDAL_ICE = (158, 192, 214)
COL_FOAM_STRIP = (214, 228, 240)
COL_FJORD_DEEP = (24, 46, 68)
COL_FJORD_MID = (34, 62, 90)
COL_ICE_TOP = (224, 238, 248)
COL_ICE_SKIRT = (82, 148, 186)
COL_DEN_CHARCOAL = (28, 34, 42)
COL_DEN_INTERIOR = (36, 44, 54)

# Articulated Arctic Fox palette
COL_FOX_WHITE = (240, 244, 249)
COL_FOX_CREAM = (222, 228, 236)
COL_FOX_SHADE = (192, 204, 220)
COL_FOX_EAR_IN = (182, 174, 184)
COL_FOX_NOSE = (24, 26, 32)
COL_FOX_EYE = (18, 20, 26)
COL_FOX_PAW = (196, 204, 216)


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
        rim: float = 0.22,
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


def ease_in_out_cubic(u: float) -> float:
    """Smooth cubic easing in [0, 1] for documentary camera pans and dollies."""
    t = _clamp(u, 0.0, 1.0)
    return 4.0 * t * t * t if t < 0.5 else 1.0 - ((-2.0 * t + 2.0) ** 3) / 2.0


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


def _icosahedron_unit() -> tuple[np.ndarray, np.ndarray]:
    """Return unit-radius 12-vertex, 20-face outward-oriented icosahedron."""
    phi = (1.0 + math.sqrt(5.0)) * 0.5
    v = np.array(
        [
            [-1, phi, 0], [1, phi, 0], [-1, -phi, 0], [1, -phi, 0],
            [0, -1, phi], [0, 1, phi], [0, -1, -phi], [0, 1, -phi],
            [phi, 0, -1], [phi, 0, 1], [-phi, 0, -1], [-phi, 0, 1],
        ],
        dtype=np.float32,
    )
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    f = np.array(
        [
            [0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11],
            [1, 5, 9], [5, 11, 4], [11, 10, 2], [10, 7, 6], [7, 1, 8],
            [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9],
            [4, 9, 5], [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1],
        ],
        dtype=np.int32,
    )
    return v, f


_ICO_V, _ICO_F = _icosahedron_unit()


def add_rock_boulder(  # pylint: disable=too-many-arguments,too-many-positional-arguments,too-many-locals
    mesh: Mesh3D,
    center: tuple[float, float, float] | np.ndarray,
    radii: tuple[float, float, float],
    rng: np.random.Generator,
    *,
    snow_cap: bool = True,
    lichen: bool = False,
    rim: float = 0.20,
    bias: float = 0.0,
) -> None:
    """Add a deformed multi-faceted basalt boulder with snow caps on top faces only."""
    jitter = rng.uniform(0.78, 1.22, size=(_ICO_V.shape[0], 1)).astype(np.float32)
    rot = rot_y(float(rng.uniform(0.0, math.tau))) @ rot_x(float(rng.uniform(-0.18, 0.18)))
    verts = (_ICO_V * jitter * np.array(radii, dtype=np.float32)) @ rot.T
    verts += np.asarray(center, dtype=np.float32)

    tri = verts[_ICO_F]
    normals = _unit_rows(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]))

    cols = np.zeros((_ICO_F.shape[0], 3), dtype=np.float32)
    for i in range(_ICO_F.shape[0]):
        ny = float(normals[i, 1])
        lum = float(rng.uniform(0.94, 1.06))
        if snow_cap and ny > 0.62:
            cols[i] = COL_SNOW_CREST * lum
        elif lichen and ny > 0.35 and rng.random() < 0.28:
            cols[i] = COL_LICHEN * lum
        else:
            t_b = _clamp((ny + 0.4) * 0.7, 0.0, 1.0)
            cols[i] = (COL_BASALT_DEEP * (1.0 - t_b) + COL_BASALT_MID * t_b) * lum
    mesh.add_triangles(verts, _ICO_F, cols, rim=rim, bias=bias)


def add_box(  # pylint: disable=too-many-arguments,too-many-positional-arguments
    mesh: Mesh3D,
    center: tuple[float, float, float] | np.ndarray,
    half_extents: tuple[float, float, float],
    color: tuple[int, int, int] | np.ndarray,
    *,
    rot: np.ndarray | None = None,
    emissive: bool = False,
    rim: float = 0.22,
    bias: float = 0.0,
) -> None:
    """Add an oriented low-poly box with outward-facing normals."""
    hx, hy, hz = half_extents
    local = np.array(
        [
            [-hx, -hy, -hz], [hx, -hy, -hz], [hx, hy, -hz], [-hx, hy, -hz],
            [-hx, -hy, hz], [hx, -hy, hz], [hx, hy, hz], [-hx, hy, hz],
        ],
        dtype=np.float32,
    )
    if rot is not None:
        local = local @ rot.T
    verts = local + np.asarray(center, dtype=np.float32)
    faces = np.array(
        [
            [0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7],
            [0, 1, 5], [0, 5, 4], [2, 3, 7], [2, 7, 6],
            [0, 4, 7], [0, 7, 3], [1, 2, 6], [1, 6, 5],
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
    rim: float = 0.26,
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
    rim: float = 0.26,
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
    for s_idx in range(sides):
        j = (s_idx + 1) % sides
        faces.append([0, 1 + j, 1 + s_idx])
    for r_idx in range(rings - 1):
        b0 = 1 + r_idx * sides
        b1 = b0 + sides
        for s_idx in range(sides):
            j = (s_idx + 1) % sides
            faces.append([b0 + s_idx, b0 + j, b1 + j])
            faces.append([b0 + s_idx, b1 + j, b1 + s_idx])
    bot = len(pts) - 1
    last_row = 1 + (rings - 1) * sides
    for s_idx in range(sides):
        j = (s_idx + 1) % sides
        faces.append([bot, last_row + s_idx, last_row + j])

    mesh.add_triangles(
        verts, np.array(faces, dtype=np.int32), color, emissive=emissive, rim=rim, bias=bias
    )


# ---------------------------------------------------------------------------
# Three Isolated Environment Heightfields & Embedded Rock Tables
# ---------------------------------------------------------------------------


_GRID_XS: np.ndarray = np.linspace(GRID_X_MIN, GRID_X_MAX, GRID_NX, dtype=np.float32)
_GRID_ZS: np.ndarray = np.linspace(GRID_Z_MIN, GRID_Z_MAX, GRID_NZ, dtype=np.float32)


def _build_zone_height_grid(zone: str) -> np.ndarray:  # pylint: disable=too-many-locals
    """Build deterministic multi-octave perturbed height grid for each isolated zone."""
    seed_map = {ZONE_SHORELINE: 15101, ZONE_TUNDRA: 15201, ZONE_DEN: 15301}
    rng = np.random.default_rng(seed_map[zone])
    noise = rng.normal(0.0, 1.0, size=(GRID_NX, GRID_NZ)).astype(np.float32)
    smooth = np.pad(noise, 1, mode="edge")
    oct_low = (
        smooth[:-2, :-2] + smooth[:-2, 1:-1] + smooth[:-2, 2:]
        + smooth[1:-1, :-2] + smooth[1:-1, 1:-1] * 2.0 + smooth[1:-1, 2:]
        + smooth[2:, :-2] + smooth[2:, 1:-1] + smooth[2:, 2:]
    ) / 10.0

    grid = np.zeros((GRID_NX, GRID_NZ), dtype=np.float32)
    for ix, xv in enumerate(_GRID_XS):
        x = float(xv)
        for iz, zv in enumerate(_GRID_ZS):
            z = float(zv)
            n_lo = float(oct_low[ix, iz])
            n_hi = float(noise[ix, iz])
            if zone == ZONE_SHORELINE:
                if x < -2.2:
                    u = (-2.2 - x) / 6.5
                    base = 0.72 + (u**1.35) * 8.4 + 0.55 * math.sin(z * 0.30) + 0.30 * n_lo
                elif x < 2.2:
                    u = (x + 2.2) / 4.4
                    base = _lerp(0.72, 0.08, _smoothstep(0.0, 1.0, u)) + 0.11 * n_lo + 0.03 * n_hi
                else:
                    u = _clamp((x - 2.2) / 3.2, 0.0, 1.0)
                    base = _lerp(0.08, -1.10, u) + 0.05 * n_lo
            elif zone == ZONE_TUNDRA:
                sastrugi = (
                    0.26 * math.sin(x * 0.55 + z * 0.25)
                    + 0.14 * math.cos(x * 1.15 - z * 0.42)
                    + 0.10 * math.sin(z * 0.18)
                )
                ridge_west = max(0.0, (-4.0 - x) / 7.0) ** 1.3 * 3.8
                valley_drop = max(0.0, (x - 4.5) / 6.0) ** 1.2 * -2.2
                base = 1.65 + sastrugi + ridge_west + valley_drop + 0.16 * n_lo + 0.03 * n_hi
            else:
                dx, dz = x - (-2.0), z - 1.5
                mound = 1.45 * math.exp(-(dx * dx * 0.06 + dz * dz * 0.045))
                hill_back = max(0.0, (-4.5 - x) / 7.0) ** 1.25 * 4.2
                valley = max(0.0, (x - 3.0) / 7.0) * -1.8
                base = 1.20 + mound + hill_back + valley + 0.12 * n_lo + 0.03 * n_hi
            grid[ix, iz] = base
    return grid


ZONE_HEIGHT_GRIDS: dict[str, np.ndarray] = {
    z: _build_zone_height_grid(z) for z in ALL_ZONES
}

# Per-zone boulders (bx, bz, rx, ry, rz) positioned cleanly flanking patrol routes
# (no sharp isolated boulders sitting directly under patrol paths)
ZONE_BOULDERS: dict[str, tuple[tuple[float, float, float, float, float], ...]] = {
    ZONE_SHORELINE: (
        # Flanking boulders on the seaward & cliffward sides of the x ~ 0.45..0.65 patrol path
        (1.68, -9.2, 0.65, 0.40, 0.58),
        (-0.85, -6.0, 0.62, 0.38, 0.56),
        (1.62, -3.6, 0.58, 0.36, 0.54),
        (-0.95, 0.8, 0.64, 0.40, 0.58),
        (1.74, 3.8, 0.60, 0.36, 0.54),
        (-0.80, 6.8, 0.58, 0.34, 0.52),
        (1.66, 9.6, 0.62, 0.38, 0.56),
        (-1.10, -10.8, 0.70, 0.42, 0.64),
    ),
    ZONE_TUNDRA: (
        (-5.6, -2.2, 0.95, 0.56, 0.85),
        (-5.2, 5.4, 0.88, 0.50, 0.78),
        (2.6, -5.8, 0.72, 0.42, 0.68),
        (3.0, 6.6, 0.82, 0.48, 0.76),
        (-1.8, -8.8, 0.78, 0.44, 0.72),
    ),
    ZONE_DEN: (
        (2.1, -2.6, 0.64, 0.38, 0.58),
        (1.9, 5.4, 0.70, 0.42, 0.62),
        (-4.4, -3.6, 0.85, 0.55, 0.78),
        (-4.2, 6.2, 0.82, 0.52, 0.74),
    ),
}


def terrain_height(zone: str, x: float, z: float) -> float:  # pylint: disable=too-many-locals
    """Exact bilinear height interpolation on the specified zone's terrain grid."""
    grid = ZONE_HEIGHT_GRIDS[zone]
    cx = _clamp(x, GRID_X_MIN, GRID_X_MAX)
    cz = _clamp(z, GRID_Z_MIN, GRID_Z_MAX)
    fx = (cx - GRID_X_MIN) / (GRID_X_MAX - GRID_X_MIN) * (GRID_NX - 1)
    fz = (cz - GRID_Z_MIN) / (GRID_Z_MAX - GRID_Z_MIN) * (GRID_NZ - 1)
    ix = min(GRID_NX - 2, max(0, int(math.floor(fx))))
    iz = min(GRID_NZ - 2, max(0, int(math.floor(fz))))
    tx = fx - ix
    tz = fz - iz
    y00 = float(grid[ix, iz])
    y10 = float(grid[ix + 1, iz])
    y01 = float(grid[ix, iz + 1])
    y11 = float(grid[ix + 1, iz + 1])
    y0 = y00 + (y10 - y00) * tx
    y1 = y01 + (y11 - y01) * tx
    return y0 + (y1 - y0) * tz


def _boulder_center_y(zone: str, bx: float, bz: float, ry: float) -> float:
    """Embed boulders firmly into terrain (-0.35 * radius on shoreline, -0.25 * radius inland)."""
    embed = 0.35 * ry if zone == ZONE_SHORELINE else 0.25 * ry
    return terrain_height(zone, bx, bz) + (ry - embed) * 0.55


def surface_height(zone: str, x: float, z: float) -> float:
    """Return max(bilinear terrain_height, embedded boulder top) in the given zone."""
    best_y = terrain_height(zone, x, z)
    for bx, bz, rx, ry, rz in ZONE_BOULDERS.get(zone, ()):
        dx = (x - bx) / max(0.05, rx * 1.02)
        dz = (z - bz) / max(0.05, rz * 1.02)
        r2 = dx * dx + dz * dz
        if r2 < 1.0:
            rock_cy = _boulder_center_y(zone, bx, bz, ry)
            rock_top = rock_cy + ry * math.sqrt(max(0.0, 1.0 - r2))
            best_y = max(best_y, rock_top)
    return best_y


def enforce_camera_clearance(zone: str, cam_pos: np.ndarray) -> np.ndarray:
    """Enforce cam_y >= surface_height(zone, cam_x, cam_z) + MIN_CAM_CLEARANCE."""
    cx, cy, cz = float(cam_pos[0]), float(cam_pos[1]), float(cam_pos[2])
    max_ground = max(
        surface_height(zone, cx, cz),
        surface_height(zone, cx + 0.9, cz),
        surface_height(zone, cx - 0.9, cz),
        surface_height(zone, cx, cz + 0.9),
        surface_height(zone, cx, cz - 0.9),
    )
    safe_y = max(cy, max_ground + MIN_CAM_CLEARANCE)
    return np.array([cx, safe_y, cz], dtype=np.float32)


# ---------------------------------------------------------------------------
# Isolated Zone Environment Builders (Grounded Ridges, Refined Den, Embedded Rocks)
# ---------------------------------------------------------------------------


def _add_terrain_mesh(mesh: Mesh3D, zone: str, seed: int) -> None:  # pylint: disable=too-many-locals
    """Build vertex-perturbed terrain with smooth slope/height coloring + micro-jitter."""
    rng = np.random.default_rng(seed)
    grid = ZONE_HEIGHT_GRIDS[zone]
    verts = np.zeros((GRID_NX * GRID_NZ, 3), dtype=np.float32)
    for ix in range(GRID_NX):
        for iz in range(GRID_NZ):
            verts[ix * GRID_NZ + iz] = (
                float(_GRID_XS[ix]),
                float(grid[ix, iz]),
                float(_GRID_ZS[iz]),
            )

    faces: list[list[int]] = []
    for ix in range(GRID_NX - 1):
        for iz in range(GRID_NZ - 1):
            v00 = ix * GRID_NZ + iz
            v10 = (ix + 1) * GRID_NZ + iz
            v01 = ix * GRID_NZ + (iz + 1)
            v11 = (ix + 1) * GRID_NZ + (iz + 1)
            faces.append([v00, v01, v11])
            faces.append([v00, v11, v10])

    f_arr = np.array(faces, dtype=np.int32)
    tri = verts[f_arr]
    normals = _unit_rows(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]))
    centers = tri.mean(axis=1)
    y_min, y_max = float(grid.min()), float(grid.max())
    y_span = max(0.5, y_max - y_min)

    cols = np.zeros((f_arr.shape[0], 3), dtype=np.float32)
    for i in range(f_arr.shape[0]):
        ny = abs(float(normals[i, 1]))
        cx, cy = float(centers[i, 0]), float(centers[i, 1])
        h_u = _clamp((cy - y_min) / y_span, 0.0, 1.0)
        jitter = float(rng.uniform(0.95, 1.05))
        if zone == ZONE_SHORELINE and cx > 1.10 and cy < 0.34:
            dust = _smoothstep(1.9, 1.10, cx) * 0.45
            base = COL_PEBBLE_WET * (1.0 - dust) + COL_SNOW_SHADOW * dust
        elif ny < 0.65:
            rock_t = _clamp((ny - 0.25) / 0.40, 0.0, 1.0)
            base = COL_BASALT_DEEP * (1.0 - rock_t) + COL_BASALT_MID * rock_t
        else:
            crest = _clamp(0.35 + 0.55 * h_u + 0.20 * (ny - 0.65) / 0.35, 0.0, 1.0)
            base = COL_SNOW_SHADOW * (1.0 - crest) + COL_SNOW_CREST * crest
        cols[i] = np.clip(base * jitter, 0.0, 248.0)

    mesh.add_triangles(verts, f_arr, cols, rim=0.14)


def _add_distant_headlands(  # pylint: disable=too-many-locals
    mesh: Mesh3D, rng: np.random.Generator, x_dist: float
) -> None:
    """Add 3 deeply grounded layered mountain ridges (base_y = -24.0) with fog gradation."""
    n_pts = 18
    zs = np.linspace(-34.0, 40.0, n_pts)
    base_y = -24.0
    front_x = x_dist
    back_x = x_dist + 8.0

    layers = (
        (0.0, 2.0, 4.4, COL_RIDGE_NEAR),
        (5.5, 3.6, 6.4, COL_RIDGE_MID),
        (11.5, 5.2, 8.8, COL_RIDGE_FAR),
    )
    for layer_idx, (x_off, h_lo, h_hi, base_col) in enumerate(layers):
        ridge_v: list[list[float]] = []
        for iz, zv in enumerate(zs):
            peak_h = float(rng.uniform(h_lo, h_hi)) + 0.95 * math.sin(iz * 0.80 + layer_idx * 1.7)
            x_j = front_x + x_off + float(rng.uniform(-1.0, 1.0))
            ridge_v.append([x_j, base_y, float(zv)])
            ridge_v.append([x_j + 1.5, peak_h, float(zv)])
            ridge_v.append([back_x + x_off, base_y, float(zv)])
        verts = np.array(ridge_v, dtype=np.float32)
        faces: list[list[int]] = []
        cols: list[np.ndarray] = []
        for iz in range(n_pts - 1):
            b0 = iz * 3
            b1 = (iz + 1) * 3
            faces.append([b0, b0 + 1, b1 + 1])
            faces.append([b0, b1 + 1, b1])
            lum = float(rng.uniform(0.95, 1.05))
            cols.append(base_col * lum)
            cols.append((base_col * 0.88) * lum)
        mesh.add_triangles(
            verts, np.array(faces, dtype=np.int32), np.array(cols, dtype=np.float32), rim=0.05
        )


def build_zone_shoreline_mesh() -> Mesh3D:  # pylint: disable=too-many-locals
    """Build Zone A — Coastal Shoreline (embedded boulders, tide pools, sea stacks; NO den)."""
    mesh = Mesh3D()
    rng = np.random.default_rng(15401)
    _add_terrain_mesh(mesh, ZONE_SHORELINE, seed=15402)

    # Firmly embedded shoreline boulders (y_offset = -0.35 * radius)
    for bx, bz, rx, ry, rz in ZONE_BOULDERS[ZONE_SHORELINE]:
        by = _boulder_center_y(ZONE_SHORELINE, bx, bz, ry)
        add_rock_boulder(mesh, (bx, by, bz), (rx, ry, rz), rng, snow_cap=True, rim=0.20)

    # Frozen tidal pools along black-pebble beach
    for tx, tz, tr in ((1.32, -7.2, 0.72), (1.36, -1.2, 0.88), (1.30, 4.4, 0.74)):
        ty = terrain_height(ZONE_SHORELINE, tx, tz) + 0.03
        add_box(mesh, (tx, ty, tz), (tr * 0.72, 0.02, tr), COL_TIDAL_ICE, rim=0.28, bias=0.05)

    # Wet shoreline foam strips raised cleanly (+0.04) over wet sand only (never sharing water y)
    for fz in np.linspace(-12.0, 16.0, 12):
        fx = 2.22 + 0.14 * math.sin(float(fz) * 0.4)
        fy_foam = terrain_height(ZONE_SHORELINE, fx, float(fz)) + 0.04
        add_box(
            mesh, (fx, fy_foam, float(fz)), (0.20, 0.015, 1.05), COL_FOAM_STRIP,
            rot=rot_y(0.08 * math.cos(float(fz) * 0.3)), rim=0.18, bias=0.18,
        )

    # Offshore basalt sea stacks embedded cleanly below water
    for sx, sz, sh, sr in (
        (10.5, -8.5, 4.8, 1.4),
        (13.2, 5.5, 6.2, 1.7),
        (11.8, 14.5, 4.2, 1.3),
    ):
        add_rock_boulder(
            mesh, (sx, sh * 0.25 - 1.2, sz), (sr, sh * 0.62, sr * 0.9), rng, snow_cap=True
        )
    _add_distant_headlands(mesh, rng, x_dist=25.0)
    return mesh


def build_zone_tundra_mesh() -> Mesh3D:  # pylint: disable=too-many-locals
    """Build Zone B — Inland Tundra Plateau (sastrugi snowfields, outcrops, valley peaks)."""
    mesh = Mesh3D()
    rng = np.random.default_rng(15501)
    _add_terrain_mesh(mesh, ZONE_TUNDRA, seed=15502)

    for bx, bz, rx, ry, rz in ZONE_BOULDERS[ZONE_TUNDRA]:
        by = _boulder_center_y(ZONE_TUNDRA, bx, bz, ry)
        add_rock_boulder(
            mesh, (bx, by, bz), (rx, ry, rz), rng, snow_cap=True, lichen=True, rim=0.22
        )
        add_rock_boulder(
            mesh,
            (bx + rx * 0.72, by - ry * 0.18, bz + rz * 0.45),
            (rx * 0.55, ry * 0.52, rz * 0.55),
            rng,
            snow_cap=True,
            lichen=True,
            rim=0.20,
        )

    # Subtle foreground outcrops & dry Arctic sedge tufts around the Outro perch (-2.2, 2.0)
    for ox, oz, orx, ory, orz in (
        (-0.8, 0.2, 0.45, 0.28, 0.40),
        (-1.1, 4.1, 0.52, 0.32, 0.46),
        (-3.6, 3.4, 0.48, 0.30, 0.44),
    ):
        oy = _boulder_center_y(ZONE_TUNDRA, ox, oz, ory)
        add_rock_boulder(mesh, (ox, oy, oz), (orx, ory, orz), rng, snow_cap=True, lichen=True)

    for _ in range(14):
        gx = -2.2 + float(rng.uniform(-1.8, 2.6))
        gz = 2.0 + float(rng.uniform(-2.4, 2.4))
        if abs(gx - (-2.2)) < 0.65 and abs(gz - 2.0) < 0.65:
            continue
        gy = terrain_height(ZONE_TUNDRA, gx, gz) - 0.04
        for blade in range(3):
            b_ang = float(rng.uniform(-0.4, 0.4)) + blade * 0.45
            b_top = np.array(
                [
                    gx + 0.12 * math.cos(b_ang) + 0.06,
                    gy + float(rng.uniform(0.16, 0.30)),
                    gz + 0.12 * math.sin(b_ang),
                ],
                dtype=np.float32,
            )
            add_tapered_limb(
                mesh, np.array([gx, gy, gz], dtype=np.float32), b_top, 0.016, 0.004,
                COL_SEDGE_DRY, sides=3, rim=0.14,
            )

    _add_distant_headlands(mesh, rng, x_dist=23.5)
    return mesh


def build_zone_den_mesh() -> Mesh3D:  # pylint: disable=too-many-locals
    """Build Zone C — Elevated Hillside Den (recessed charcoal rock cavity, rim rocks, sedge)."""
    mesh = Mesh3D()
    rng = np.random.default_rng(15601)
    _add_terrain_mesh(mesh, ZONE_DEN, seed=15602)

    for bx, bz, rx, ry, rz in ZONE_BOULDERS[ZONE_DEN]:
        by = _boulder_center_y(ZONE_DEN, bx, bz, ry)
        add_rock_boulder(mesh, (bx, by, bz), (rx, ry, rz), rng, snow_cap=True, lichen=True)

    # Natural rocky den cluster at (-2.0, 1.5), opening facing +X with generous mouth clearance
    dx, dz = -2.0, 1.5
    dy = terrain_height(ZONE_DEN, dx, dz) - 0.12

    # Deep recessed dark-grey/charcoal rock cavity (angled rock tunnel, NOT a flat black rectangle)
    add_box(
        mesh, (dx - 1.12, dy + 0.50, dz), (0.35, 0.56, 0.92), COL_DEN_CHARCOAL,
        emissive=False, rim=0.02, bias=0.01,
    )
    add_box(
        mesh, (dx - 0.62, dy + 0.48, dz - 0.88), (0.62, 0.54, 0.18), COL_DEN_INTERIOR,
        rot=rot_y(0.18), rim=0.04, bias=0.02,
    )
    add_box(
        mesh, (dx - 0.62, dy + 0.48, dz + 0.88), (0.62, 0.54, 0.18), COL_DEN_INTERIOR,
        rot=rot_y(-0.18), rim=0.04, bias=0.02,
    )
    add_box(
        mesh, (dx - 0.55, dy + 0.98, dz), (0.68, 0.16, 0.96), COL_DEN_INTERIOR,
        rot=rot_z(-0.08), rim=0.04, bias=0.02,
    )

    # Overlapping irregular basalt rim rocks framing the recessed burrow mouth cleanly
    add_rock_boulder(mesh, (dx - 1.38, dy + 0.78, dz), (0.90, 0.98, 1.42), rng, snow_cap=True)
    add_rock_boulder(
        mesh, (dx - 0.30, dy + 0.52, dz - 1.34), (0.92, 0.74, 0.62), rng, snow_cap=True
    )
    add_rock_boulder(
        mesh, (dx - 0.30, dy + 0.52, dz + 1.34), (0.92, 0.74, 0.62), rng, snow_cap=True
    )
    add_rock_boulder(
        mesh, (dx - 0.18, dy + 1.30, dz - 0.42), (1.05, 0.42, 0.90), rng, snow_cap=True
    )
    add_rock_boulder(
        mesh, (dx - 0.15, dy + 1.28, dz + 0.45), (1.02, 0.40, 0.88), rng, snow_cap=True
    )
    # Smaller rim accent stones softening the arch shoulders
    add_rock_boulder(
        mesh, (dx + 0.25, dy + 0.30, dz - 1.18), (0.48, 0.36, 0.42), rng, snow_cap=True
    )
    add_rock_boulder(
        mesh, (dx + 0.25, dy + 0.30, dz + 1.18), (0.48, 0.36, 0.42), rng, snow_cap=True
    )

    # Sparse tufts of wind-blown dry Arctic grass / sedge near the den mound
    for _ in range(18):
        gx = dx + float(rng.uniform(0.8, 4.0))
        gz = dz + float(rng.uniform(-3.6, 3.6))
        gy = terrain_height(ZONE_DEN, gx, gz) - 0.04
        for blade in range(3):
            b_ang = float(rng.uniform(-0.4, 0.4)) + blade * 0.45
            b_top = np.array(
                [
                    gx + 0.14 * math.cos(b_ang) + 0.08,
                    gy + float(rng.uniform(0.18, 0.34)),
                    gz + 0.14 * math.sin(b_ang),
                ],
                dtype=np.float32,
            )
            add_tapered_limb(
                mesh, np.array([gx, gy, gz], dtype=np.float32), b_top, 0.018, 0.004,
                COL_SEDGE_DRY, sides=3, rim=0.15,
            )

    _add_distant_headlands(mesh, rng, x_dist=24.0)
    return mesh


def _water_height_at(x: float, z: float, t: float, beat_1x: float, bass_rms: float) -> float:
    # Subtle smooth tide/swell (±0.075 max) seated cleanly below dry beach elevation
    swell = 0.030 + 0.045 * bass_rms
    tide_y = -0.16 + swell * math.sin(beat_1x * math.pi * 0.5)
    return tide_y + swell * 0.65 * math.sin(z * 0.42 + t * 1.05) * math.cos(x * 0.28 - t * 0.65)


def build_fjord_water_and_floes(  # pylint: disable=too-many-locals
    t: float,
    beat_1x: float,
    bass_rms: float,
) -> Mesh3D:
    """Build Zone A water strictly outside dry beach footprint + elevated drift-ice slabs."""
    mesh = Mesh3D()
    nx, nz = 10, 16
    # Strictly outside dry black-pebble beach (starts at x=2.65 where seabed < -0.35)
    xs = np.linspace(2.65, 24.5, nx)
    zs = np.linspace(-18.0, 24.0, nz)
    verts = np.zeros((nx, nz, 3), dtype=np.float32)
    for ix, xv in enumerate(xs):
        for iz, zv in enumerate(zs):
            verts[ix, iz] = (
                float(xv),
                _water_height_at(float(xv), float(zv), t, beat_1x, bass_rms),
                float(zv),
            )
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
            faces.append([v00, v01, v11])
            faces.append([v00, v11, v10])
            cols.append(col)
            cols.append(col)
    # Small negative depth bias keeps water sorted cleanly behind solid terrain, ice & foam
    mesh.add_triangles(
        v_flat, np.array(faces, dtype=np.int32), np.array(cols, dtype=np.float32),
        rim=0.20, bias=-0.25,
    )

    floe_specs = (
        (5.4, -7.8, 1.25, 0.90, 0.3),
        (7.6, -1.6, 1.55, 1.12, 1.1),
        (4.8, 4.4, 1.05, 0.78, 2.0),
        (8.8, 8.8, 1.70, 1.24, 2.9),
        (6.4, 13.8, 1.18, 0.92, 3.8),
        (12.2, 1.8, 1.85, 1.35, 4.5),
    )
    for fx, fz, rw, rl, ph in floe_specs:
        drift_z = fz + 0.34 * math.sin(t * 0.14 + ph)
        wy = _water_height_at(fx, drift_z, t, beat_1x, bass_rms)
        tilt = 0.025 * math.sin(t * 0.85 + ph)
        rot = rot_y(ph * 0.7) @ rot_x(tilt)
        # Solid downward translucent-blue skirt (-0.25 below top slab)
        add_box(
            mesh, (fx, wy + 0.015, drift_z), (rw * 1.10, 0.125, rl * 1.10),
            COL_ICE_SKIRT, rot=rot, rim=0.22, bias=0.14,
        )
        # Top ice slab offset cleanly above water (water_y + 0.14) so it never z-fights
        add_box(
            mesh, (fx, wy + 0.14, drift_z), (rw, 0.055, rl),
            COL_ICE_TOP, rot=rot, rim=0.34, bias=0.26,
        )

    return mesh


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
# Foot-Locked Stance/Swing Gait & Articulated Arctic Fox Rig
# ---------------------------------------------------------------------------


@dataclass
class FoxPose:  # pylint: disable=too-many-instance-attributes
    """Procedural articulation state for the Arctic Fox with foot-locked gait parameters."""

    zone: str
    pos: np.ndarray
    yaw: float
    body_pitch: float
    head_yaw: float
    head_pitch: float
    head_roll: float
    ear_twitch: float
    gait_cycle: float          # Monotonic stride phase (cycles)
    gait_mode: str             # "stand" | "walk" | "trot"
    speed_mps: float           # Forward travel speed (m/s)
    stride_hz: float           # Strides per second
    sit_amt: float
    curl_amt: float
    duck_amt: float
    pounce_stretch: float
    tail_sway: float
    nose_plunge: float
    scene_id: str


def compute_foot_target(  # pylint: disable=too-many-arguments,too-many-positional-arguments,too-many-locals
    zone: str,
    root_pos: np.ndarray,
    yaw: float,
    local_rest_xz: tuple[float, float],
    leg_phase: float,
    *,
    speed_mps: float,
    stride_hz: float,
) -> tuple[np.ndarray, bool]:
    """Compute world-space paw target (x, y, z) and is_stance flag.

    - Stance phase (0.0 <= u < 0.60): paw stays planted in world space on surface_height
      while the fox's body translates forward past it.
    - Swing phase (0.60 <= u < 1.00): paw smoothly arcs forward to the next touchdown
      position with a 0.14-unit mid-swing lift.
    """
    root_rot = rot_y(yaw)
    rest_world = root_pos + root_rot @ np.array(
        [local_rest_xz[0], 0.0, local_rest_xz[1]], dtype=np.float32
    )
    if speed_mps < 0.05 or stride_hz < 0.05:
        gy = surface_height(zone, float(rest_world[0]), float(rest_world[2]))
        return np.array([rest_world[0], gy + 0.012, rest_world[2]], dtype=np.float32), True

    u = leg_phase % 1.0
    fwd = np.array([math.sin(yaw), 0.0, math.cos(yaw)], dtype=np.float32)
    # Slightly shorter step length cap so legs never snap to extreme angles
    stance_travel = min(0.38, speed_mps * (STANCE_RATIO / stride_hz))

    if u < STANCE_RATIO:
        # Stance: paw moves backward relative to body at exact -speed_mps => locked in world space!
        su = u / STANCE_RATIO  # 0 at touchdown -> 1 at lift-off
        rel_fwd = (0.5 - su) * stance_travel
        p_xz = rest_world + fwd * rel_fwd
        gy = surface_height(zone, float(p_xz[0]), float(p_xz[2]))
        return np.array([p_xz[0], gy + 0.012, p_xz[2]], dtype=np.float32), True

    # Swing: smooth cosine lift & cubic arc so legs glide without snapping
    sw = (u - STANCE_RATIO) / (1.0 - STANCE_RATIO)
    rel_fwd = _lerp(-0.5 * stance_travel, 0.5 * stance_travel, ease_in_out_cubic(sw))
    p_xz = rest_world + fwd * rel_fwd
    gy = surface_height(zone, float(p_xz[0]), float(p_xz[2]))
    lift = 0.11 * 0.5 * (1.0 - math.cos(sw * math.tau))
    return np.array([p_xz[0], gy + 0.012 + lift, p_xz[2]], dtype=np.float32), False


def build_arctic_fox_mesh(  # pylint: disable=too-many-locals,too-many-branches,too-many-statements
    pose: FoxPose,
) -> Mesh3D:
    """Build articulated white Arctic Fox with stance-locked feet & coupled body height."""
    mesh = Mesh3D()
    curl = _clamp(pose.curl_amt, 0.0, 1.0)
    duck = _clamp(pose.duck_amt, 0.0, 1.0) * (1.0 - curl) if pose.zone == ZONE_DEN else 0.0
    sit = _clamp(pose.sit_amt, 0.0, 1.0) * (1.0 - curl) * (1.0 - duck)
    is_moving = pose.gait_mode in ("walk", "trot") and pose.speed_mps >= 0.05

    root_pos = pose.pos.astype(np.float32)
    root_rot = rot_y(pose.yaw)

    # 1) Compute all 4 world-space foot targets with smoothly overlapped diagonal pairs
    if pose.gait_mode == "walk":
        # Smooth overlapped diagonal walk (FL+HR slightly offset from FR+HL, zero limp)
        leg_offsets = {"FL": 0.00, "HR": 0.08, "FR": 0.50, "HL": 0.58}
    else:
        # Effortless gliding diagonal trot
        leg_offsets = {"FL": 0.00, "HR": 0.04, "FR": 0.50, "HL": 0.54}

    foot_rest = {
        "FL": (0.105, 0.24),
        "FR": (-0.105, 0.24),
        "HL": (0.115, -0.26),
        "HR": (-0.115, -0.26),
    }
    feet: dict[str, np.ndarray] = {}
    for leg_id, rest_xz in foot_rest.items():
        ft, _ = compute_foot_target(
            pose.zone,
            root_pos,
            pose.yaw,
            rest_xz,
            pose.gait_cycle + leg_offsets[leg_id],
            speed_mps=pose.speed_mps if is_moving else 0.0,
            stride_hz=pose.stride_hz,
        )
        feet[leg_id] = ft

    # Smooth damped body_y anchored to terrain surface (NOT raw instantaneous lifted paws)
    center_gy = surface_height(pose.zone, float(root_pos[0]), float(root_pos[2]))
    is_airborne = pose.pounce_stretch > 0.15 or (float(root_pos[1]) > center_gy + 0.18)
    gait_bob = 0.022 * math.sin(pose.gait_cycle * math.tau * 2.0) if is_moving else 0.0
    if is_airborne:
        coupled_torso_y = float(root_pos[1]) + HIP_HEIGHT
    else:
        coupled_torso_y = (
            center_gy
            + _lerp(HIP_HEIGHT, 0.22, curl)
            + gait_bob
            - 0.12 * duck
            + 0.06 * sit
            - 0.14 * pose.nose_plunge
        )

    # Derive spine pitch smoothly from terrain slope tangent (never rocks with paw lift-offs)
    fwd_dx, fwd_dz = math.sin(pose.yaw) * 0.70, math.cos(pose.yaw) * 0.70
    h_ahead = surface_height(pose.zone, float(root_pos[0]) + fwd_dx, float(root_pos[2]) + fwd_dz)
    h_behind = surface_height(pose.zone, float(root_pos[0]) - fwd_dx, float(root_pos[2]) - fwd_dz)
    slope_pitch = (
        _clamp(-math.atan2(h_ahead - h_behind, 1.40) * 0.65, -0.28, 0.28)
        if not is_airborne
        else 0.0
    )
    forward_lean = (
        0.045 if pose.gait_mode == "trot" else (0.025 if pose.gait_mode == "walk" else 0.0)
    )
    torso_pitch = (
        pose.body_pitch + slope_pitch + forward_lean - 0.38 * sit + 0.14 * curl + 0.15 * duck
    )
    torso_rot = root_rot @ rot_x(torso_pitch)
    torso_c = np.array([root_pos[0], coupled_torso_y, root_pos[2]], dtype=np.float32)

    def _w(local_p: tuple[float, float, float], rm: np.ndarray = torso_rot) -> np.ndarray:
        return torso_c + (rm @ np.array(local_p, dtype=np.float32))

    # 2) Winter-coat torso (with gentle slow breathing heave when curled resting in den)
    breath = 1.0 + 0.042 * curl * math.sin(pose.tail_sway * 1.6)
    body_len = 0.44 * (1.0 - 0.18 * curl) * (1.0 + 0.12 * pose.pounce_stretch)
    add_ellipsoid(
        mesh, _w((0.0, 0.0, 0.0)), (0.17 * breath, 0.16 * breath, body_len), COL_FOX_WHITE,
        rot=torso_rot, rings=3, sides=7, rim=0.32, bias=0.02,
    )
    add_ellipsoid(
        mesh, _w((0.0, 0.02, body_len * 0.62)), (0.16, 0.16, 0.19), COL_FOX_CREAM,
        rot=torso_rot, rings=2, sides=6, rim=0.30, bias=0.02,
    )
    add_ellipsoid(
        mesh, _w((0.0, -0.02, -body_len * 0.60)), (0.16, 0.15, 0.20), COL_FOX_WHITE,
        rot=torso_rot, rings=2, sides=6, rim=0.28, bias=0.02,
    )

    # 3) Neck, head, tapered snout, pointed ears & eyes
    head_duck_offset = 0.14 * duck
    head_rot = (
        torso_rot
        @ rot_y(pose.head_yaw + 0.95 * curl)
        @ rot_x(pose.head_pitch + 0.28 * curl + 0.20 * duck)
        @ rot_z(pose.head_roll)
    )
    neck_base = _w((0.0, 0.08 - 0.05 * duck, body_len * 0.72))
    head_c = _w(
        (
            0.08 * curl,
            0.20 - 0.08 * curl - head_duck_offset,
            body_len * 0.96 + 0.05 * duck - 0.06 * curl,
        )
    )
    add_tapered_limb(mesh, neck_base, head_c, 0.11, 0.095, COL_FOX_CREAM, sides=6, bias=0.03)
    add_ellipsoid(
        mesh, head_c, (0.125, 0.105, 0.135), COL_FOX_WHITE,
        rot=head_rot, rings=2, sides=7, rim=0.34, bias=0.04,
    )

    snout_base = head_c + head_rot @ np.array([0.0, -0.02, 0.09], dtype=np.float32)
    snout_tip = head_c + head_rot @ np.array([0.0, -0.038, 0.26], dtype=np.float32)
    add_tapered_limb(mesh, snout_base, snout_tip, 0.068, 0.024, COL_FOX_WHITE, sides=5, bias=0.05)
    add_ellipsoid(
        mesh, snout_tip, (0.025, 0.020, 0.025), COL_FOX_NOSE,
        rot=head_rot, rings=1, sides=5, rim=0.08, bias=0.06,
    )

    for side in (-1.0, 1.0):
        eye_p = head_c + head_rot @ np.array([side * 0.072, 0.028, 0.085], dtype=np.float32)
        add_ellipsoid(
            mesh, eye_p, (0.018, 0.018 * (1.0 - 0.65 * curl) + 0.005, 0.018), COL_FOX_EYE,
            rot=head_rot, rings=1, sides=5, rim=0.05, bias=0.06,
        )

    for side in (-1.0, 1.0):
        ear_base = head_c + head_rot @ np.array([side * 0.072, 0.082, -0.015], dtype=np.float32)
        tw = 0.20 * pose.ear_twitch * side * (1.0 - 0.8 * curl)
        ear_y = 0.215 - 0.06 * duck
        ear_z = 0.015 - 0.05 * duck
        ear_tip = head_c + head_rot @ (
            rot_z(tw) @ np.array([side * 0.105, ear_y, ear_z], dtype=np.float32)
        )
        add_tapered_limb(mesh, ear_base, ear_tip, 0.048, 0.008, COL_FOX_WHITE, sides=4, bias=0.05)
        in_base = head_c + head_rot @ np.array([side * 0.070, 0.088, 0.006], dtype=np.float32)
        in_tip = head_c + head_rot @ (
            rot_z(tw) @ np.array([side * 0.098, ear_y - 0.025, ear_z + 0.008], dtype=np.float32)
        )
        add_tapered_limb(mesh, in_base, in_tip, 0.028, 0.005, COL_FOX_EAR_IN, sides=3, bias=0.06)

    # 4) Four 2-segment legs connecting shoulders/hips directly to foot-locked world paws
    for side, f_key, h_key in ((1.0, "FL", "HL"), (-1.0, "FR", "HR")):
        sh = _w((side * 0.105, -0.08, body_len * 0.52))
        if curl > 0.4:
            paw = root_pos + root_rot @ np.array([side * 0.11, 0.06, 0.26], dtype=np.float32)
            knee = 0.5 * (sh + paw) + np.array([0.0, 0.02, 0.04], dtype=np.float32)
        elif pose.pounce_stretch > 0.15:
            paw = _w((side * 0.085, -0.18, body_len * 1.12))
            knee = _w((side * 0.095, -0.14, body_len * 0.82))
        else:
            paw = feet[f_key]
            knee = 0.5 * (sh + paw) + root_rot @ np.array(
                [0.0, 0.02 - 0.03 * duck, -0.05 - 0.03 * duck], dtype=np.float32
            )
        add_tapered_limb(mesh, sh, knee, 0.044, 0.032, COL_FOX_CREAM, sides=5, bias=0.02)
        add_tapered_limb(mesh, knee, paw, 0.030, 0.022, COL_FOX_PAW, sides=5, bias=0.03)

        hip = _w((side * 0.115, -0.07, -body_len * 0.56))
        if curl > 0.4 or sit > 0.4:
            paw_h = root_pos + root_rot @ np.array([side * 0.14, 0.04, -0.12], dtype=np.float32)
            hock = root_pos + root_rot @ np.array([side * 0.15, 0.12, -0.34], dtype=np.float32)
        elif pose.pounce_stretch > 0.15:
            hock = _w((side * 0.11, -0.14, -body_len * 0.95))
            paw_h = _w((side * 0.10, -0.18, -body_len * 1.28))
        else:
            paw_h = feet[h_key]
            hock = 0.5 * (hip + paw_h) + root_rot @ np.array(
                [0.0, 0.03 - 0.03 * duck, -0.07 - 0.03 * duck], dtype=np.float32
            )
        add_tapered_limb(mesh, hip, hock, 0.052, 0.034, COL_FOX_CREAM, sides=5, bias=0.02)
        add_tapered_limb(mesh, hock, paw_h, 0.032, 0.024, COL_FOX_PAW, sides=5, bias=0.03)

    # 5) Bushy Arctic fox tail
    tail_base = _w((0.0, 0.02 - 0.04 * duck, -body_len * 0.92))
    tail_pts = [tail_base]
    n_seg = 5
    for i in range(1, n_seg + 1):
        u = i / float(n_seg)
        if curl > 0.35:
            ang = -math.pi * 0.6 + u * (math.pi * 1.55)
            rad = 0.32
            pt = root_pos + root_rot @ np.array(
                [math.sin(ang) * rad, 0.12 + 0.04 * math.sin(u * math.pi), math.cos(ang) * rad],
                dtype=np.float32,
            )
        else:
            sway = 0.15 * math.sin(u * 2.5 + pose.tail_sway)
            lift = (
                0.12 * math.sin(u * math.pi * 0.85) * (1.0 - 0.85 * duck)
                - 0.10 * duck * u
                + 0.38 * pose.nose_plunge * u
            )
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
# Documentary Shot Director (Natural Speeds, Clean Cuts, 3 Isolated Zones)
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


def zone_for_bar(bar_f: float) -> str:
    """Return the isolated 3D environment zone active at 0-based bar_f."""
    if bar_f < 16.0:
        return ZONE_TUNDRA
    if bar_f < 32.0:
        return ZONE_SHORELINE
    if bar_f < 56.0:
        return ZONE_TUNDRA
    if bar_f < 80.0:
        return ZONE_DEN
    if bar_f < 104.0:
        return ZONE_SHORELINE if 88.0 <= bar_f < 96.0 else ZONE_TUNDRA
    return ZONE_TUNDRA


def compute_fox_and_camera(  # pylint: disable=too-many-arguments,too-many-positional-arguments,too-many-locals,too-many-branches,too-many-statements,too-many-return-statements
    bar_f: float,
    t: float,
    beat_1x: float,
    beat_2x: float,
    high_flux: float,
    drums_rms: float = 0.0,
) -> tuple[FoxPose, np.ndarray, np.ndarray, float]:
    """Return (FoxPose, safe_cam_pos, cam_target, powder_burst) with natural pacing."""
    scene = scene_for_bar(bar_f)
    zone = zone_for_bar(bar_f)
    ear_tw = math.sin(beat_2x * math.pi) * (0.18 + 0.82 * high_flux)
    tail_sw = beat_1x * 0.50
    powder_burst = 0.0

    # 1) Intro (0-16, Zone B — Tundra): High establishing pan; fox stands on snowy crest (no rock)
    if scene == "intro_cliffside":
        u = ease_in_out_cubic(bar_f / 16.0)
        fx, fz = -3.0, -0.8
        fy = surface_height(zone, fx, fz)
        pose = FoxPose(
            zone=zone, pos=np.array([fx, fy, fz], dtype=np.float32), yaw=math.pi * 0.46,
            body_pitch=0.0, head_yaw=0.22 * math.sin(t * 0.4), head_pitch=-0.05, head_roll=0.0,
            ear_twitch=ear_tw, gait_cycle=0.0, gait_mode="stand", speed_mps=0.0, stride_hz=0.0,
            sit_amt=0.0, curl_amt=0.0, duck_amt=0.0, pounce_stretch=0.0, tail_sway=tail_sw,
            nose_plunge=0.0, scene_id=scene,
        )
        cam_pos = np.array(
            [_lerp(5.2, 1.0, u), _lerp(7.2, 5.0, u), _lerp(-10.0, -4.6, u)], dtype=np.float32
        )
        cam_tgt = np.array([-2.2, fy + 0.45, -0.6], dtype=np.float32)
        return pose, enforce_camera_clearance(zone, cam_pos), cam_tgt, powder_burst

    # 2) Verse A (16-32, Zone A — Shoreline): Calm patrol walk (~0.72 m/s, ~1.35 strides/s)
    if scene == "verse_patrol":
        # Route cleanly along open pebble/snow beach (x ~ 0.45..0.60) between flanking boulders
        walk_spd = 0.72
        stride_hz = 1.35
        bar_sec = (4.0 * 60.0) / 140.0
        if 22.0 <= bar_f < 24.0:
            pause_u = (bar_f - 22.0) / 2.0
            walk_time = 6.0 * bar_sec
            spd_now = 0.0
            gait_m = "stand"
            sniff = math.sin(pause_u * math.pi)
        elif bar_f < 22.0:
            walk_time = (bar_f - 16.0) * bar_sec
            spd_now = walk_spd
            gait_m = "walk"
            sniff = 0.0
        else:
            walk_time = (bar_f - 18.0) * bar_sec
            spd_now = walk_spd
            gait_m = "walk"
            sniff = 0.0

        fz = -8.6 + walk_time * walk_spd
        fx = 0.50 + 0.14 * math.sin(fz * 0.22)
        fy = surface_height(zone, fx, fz)
        yaw = math.atan2(0.14 * 0.22 * math.cos(fz * 0.22), 1.0)
        pose = FoxPose(
            zone=zone, pos=np.array([fx, fy, fz], dtype=np.float32), yaw=yaw,
            body_pitch=0.10 * sniff, head_yaw=0.22 * math.sin(t * 0.9), head_pitch=0.42 * sniff,
            head_roll=0.0, ear_twitch=ear_tw, gait_cycle=walk_time * stride_hz, gait_mode=gait_m,
            speed_mps=spd_now, stride_hz=stride_hz, sit_amt=0.0, curl_amt=0.0, duck_amt=0.0,
            pounce_stretch=0.0, tail_sway=tail_sw, nose_plunge=0.0, scene_id=scene,
        )
        cam_pos = np.array([fx + 4.4, fy + 2.6, fz - 1.5], dtype=np.float32)
        cam_tgt = np.array([fx - 0.1, fy + 0.42, fz + 0.5], dtype=np.float32)
        return pose, enforce_camera_clearance(zone, cam_pos), cam_tgt, powder_burst

    # 3) Pre-Drop (32-40, Zone B — Tundra): Stalk/listen freeze; near-zero speed, slow weight shift
    if scene == "predrop_hover":
        u = _clamp((bar_f - 32.0) / 8.0, 0.0, 1.0)
        fx, fz = -0.6, 2.2
        fy = surface_height(zone, fx, fz)
        tilt = 0.42 * math.sin(u * math.pi * 1.8)
        crouch = _smoothstep(0.62, 1.0, u)
        pose = FoxPose(
            zone=zone, pos=np.array([fx, fy - 0.04 * crouch, fz], dtype=np.float32), yaw=-0.35,
            body_pitch=0.12 * crouch, head_yaw=0.08 * math.sin(t * 1.5),
            head_pitch=0.34 + 0.14 * crouch, head_roll=tilt, ear_twitch=ear_tw * 1.3,
            gait_cycle=0.0, gait_mode="stand", speed_mps=0.0, stride_hz=0.0, sit_amt=0.0,
            curl_amt=0.0, duck_amt=0.0, pounce_stretch=0.0, tail_sway=tail_sw * 0.35,
            nose_plunge=0.0, scene_id=scene,
        )
        eu = ease_in_out_cubic(u)
        cam_pos = np.array(
            [fx + _lerp(3.2, 2.6, eu), fy + 2.6, fz + _lerp(2.0, 1.6, eu)], dtype=np.float32
        )
        cam_tgt = np.array([fx, fy + 0.44, fz + 0.08], dtype=np.float32)
        return pose, enforce_camera_clearance(zone, cam_pos), cam_tgt, powder_burst

    # 4) Drop A (40-56, Zone B — Tundra): Alternating side/wide cuts of parabolic snow-dive pounce
    if scene == "drop_a_pounce":
        cyc = (bar_f - 40.0) % 4.0
        cut_wide = (int((bar_f - 40.0) // 4.0) % 2) == 1
        fx0, fz0 = -0.6, 2.2
        if cyc < 0.45:
            lu = cyc / 0.45
            fx = fx0 - 0.90 * lu
            fz = fz0 + 0.65 * lu
            fy = surface_height(zone, fx, fz) + 1.80 * math.sin(lu * math.pi)
            pitch, stretch, plunge = _lerp(-0.88, 1.20, lu), math.sin(lu * math.pi), 0.0
        elif cyc < 1.65:
            pu = (cyc - 0.45) / 1.20
            fx, fz = fx0 - 0.90, fz0 + 0.65
            fy = surface_height(zone, fx, fz)
            pitch, stretch, plunge = 1.15 * (1.0 - 0.25 * pu), 0.0, 1.0 - 0.20 * pu
            if cyc < 1.10:
                puff = 1.0 - (cyc - 0.45) / 0.65
                powder_burst = _clamp(puff * (0.70 + 0.55 * drums_rms), 0.0, 1.2)
        else:
            ru = (cyc - 1.65) / 2.35
            fx, fz = fx0 - 0.90, fz0 + 0.65
            fy = surface_height(zone, fx, fz)
            pitch = _lerp(0.85, 0.0, _smoothstep(0.0, 0.45, ru))
            stretch, plunge = 0.0, _lerp(0.80, 0.0, _smoothstep(0.0, 0.45, ru))

        pose = FoxPose(
            zone=zone, pos=np.array([fx, fy, fz], dtype=np.float32), yaw=-0.68,
            body_pitch=pitch, head_yaw=0.0, head_pitch=0.16 if plunge > 0.2 else 0.0,
            head_roll=0.0, ear_twitch=ear_tw, gait_cycle=0.0, gait_mode="stand", speed_mps=0.0,
            stride_hz=0.0, sit_amt=0.0, curl_amt=0.0, duck_amt=0.0, pounce_stretch=stretch,
            tail_sway=tail_sw * 1.4, nose_plunge=plunge, scene_id=scene,
        )
        gy = surface_height(zone, fx, fz)
        if cut_wide:
            cam_pos = np.array([fx + 5.6, gy + 3.5, fz - 4.0], dtype=np.float32)
        else:
            cam_pos = np.array([fx + 3.4, gy + 2.7, fz + 2.6], dtype=np.float32)
        cam_tgt = np.array([fx, gy + 0.65, fz], dtype=np.float32)
        return pose, enforce_camera_clearance(zone, cam_pos), cam_tgt, powder_burst

    # 5) Breakdown (56-72, Zone C — Den): Natural 3.5-bar walk in, duck under lip, curled rest
    if scene == "breakdown_den":
        den_x, den_z = -2.0, 1.5
        bar_sec = (4.0 * 60.0) / 140.0
        rel_bar = bar_f - 56.0
        local_t = rel_bar * bar_sec
        walk_bars = 3.5  # 6.0s at ~0.68 m/s across 4.05 units (matches stride cycle 1:1)
        if rel_bar < walk_bars:
            t_walk = rel_bar / walk_bars
            fx = _lerp(den_x + 4.10, den_x + 0.05, t_walk)
            fz = den_z
            fy = surface_height(zone, fx, fz) + (0.02 if fx < den_x + 0.5 else 0.0)
            yaw = -math.pi * 0.50
            duck = _smoothstep(0.58, 0.92, t_walk) * 0.92
            curl, gait_m, spd_now = 0.0, "walk", 0.68
        elif rel_bar < walk_bars + 1.5:
            # Smoothly turn & settle curled up inside den mouth
            cu = (rel_bar - walk_bars) / 1.5
            fx, fz = den_x + 0.05, den_z
            fy = terrain_height(zone, fx, fz) + 0.02
            yaw = _lerp(-math.pi * 0.50, math.pi * 0.45, ease_in_out_cubic(cu))
            duck = 0.92 * (1.0 - _smoothstep(0.0, 0.45, cu))
            curl = _smoothstep(0.10, 1.0, cu)
            gait_m, spd_now = "stand", 0.0
        else:
            # Rest curled inside den for remainder of Breakdown (slow breathing heave via tail_sway)
            fx, fz = den_x + 0.05, den_z
            fy = terrain_height(zone, fx, fz) + 0.02
            yaw = math.pi * 0.45
            duck, curl, gait_m, spd_now = 0.0, 1.0, "stand", 0.0

        pose = FoxPose(
            zone=zone, pos=np.array([fx, fy, fz], dtype=np.float32), yaw=yaw,
            body_pitch=0.0, head_yaw=0.0, head_pitch=0.0, head_roll=0.0,
            ear_twitch=ear_tw * 0.15, gait_cycle=local_t * 1.40, gait_mode=gait_m,
            speed_mps=spd_now, stride_hz=1.40, sit_amt=0.0, curl_amt=curl, duck_amt=duck,
            pounce_stretch=0.0, tail_sway=t * 0.85, nose_plunge=0.0, scene_id=scene,
        )
        eu = ease_in_out_cubic(_clamp(rel_bar / 16.0, 0.0, 1.0))
        cam_pos = np.array(
            [
                den_x + _lerp(5.2, 3.8, eu),
                terrain_height(zone, den_x + 4.4, den_z + 1.8) + 2.6,
                den_z + _lerp(2.4, 1.4, eu),
            ],
            dtype=np.float32,
        )
        cam_tgt = np.array(
            [den_x + 0.25, terrain_height(zone, den_x, den_z) + 0.45, den_z], dtype=np.float32
        )
        return pose, enforce_camera_clearance(zone, cam_pos), cam_tgt, powder_burst

    # 6) Build (72-80, Zone C — Den): Uncurl, walk out naturally over 3.5 bars, pause at horizon
    if scene == "build_emerging":
        den_x, den_z = -2.0, 1.5
        bar_sec = (4.0 * 60.0) / 140.0
        rel_bar = bar_f - 72.0
        local_t = rel_bar * bar_sec
        if rel_bar < 1.0:
            # Lift head & uncurl inside den mouth
            uu = rel_bar / 1.0
            fx, fz = den_x + 0.05, den_z
            fy = terrain_height(zone, fx, fz) + 0.02
            curl = 1.0 - _smoothstep(0.0, 1.0, uu)
            duck = _smoothstep(0.35, 1.0, uu) * 0.85
            gait_m, spd_now, head_lift = "stand", 0.0, 0.0
        elif rel_bar < 4.5:
            # Natural 3.5-bar walk out under rock lip (0.68 m/s matching stride cycle)
            ew = (rel_bar - 1.0) / 3.5
            fx = _lerp(den_x + 0.05, den_x + 4.10, ew)
            fz = den_z
            fy = surface_height(zone, fx, fz) + (0.02 if fx < den_x + 0.5 else 0.0)
            curl = 0.0
            duck = 0.90 * (1.0 - _smoothstep(0.30, 0.60, ew))
            gait_m, spd_now, head_lift = "walk", 0.68, 0.0
        else:
            # Pause alert facing the pale horizon
            pu = _clamp((rel_bar - 4.5) / 3.5, 0.0, 1.0)
            fx, fz = den_x + 4.10, den_z
            fy = surface_height(zone, fx, fz)
            curl, duck, gait_m, spd_now = 0.0, 0.0, "stand", 0.0
            head_lift = -0.18 * _smoothstep(0.0, 0.5, pu)

        pose = FoxPose(
            zone=zone, pos=np.array([fx, fy, fz], dtype=np.float32), yaw=math.pi * 0.50,
            body_pitch=0.0, head_yaw=0.14 * math.sin(rel_bar * 0.4), head_pitch=head_lift,
            head_roll=0.0, ear_twitch=ear_tw, gait_cycle=local_t * 1.40, gait_mode=gait_m,
            speed_mps=spd_now, stride_hz=1.40, sit_amt=0.0, curl_amt=curl, duck_amt=duck,
            pounce_stretch=0.0, tail_sway=tail_sw * 0.5, nose_plunge=0.0, scene_id=scene,
        )
        cam_pos = np.array(
            [den_x + 5.0, terrain_height(zone, den_x + 5.0, den_z - 2.2) + 2.6, den_z - 2.2],
            dtype=np.float32,
        )
        cam_tgt = np.array([min(fx, den_x + 2.8), fy + 0.50, fz], dtype=np.float32)
        return pose, enforce_camera_clearance(zone, cam_pos), cam_tgt, powder_burst

    # 7) Drop B (80-104, Zones B -> A -> B): Light trot (~1.95 m/s, 2.2 strides/s) & snow-dive
    if scene == "drop_b_fjord":
        bar_sec = (4.0 * 60.0) / 140.0
        trot_spd = 1.95
        trot_hz = 2.20
        if bar_f < 88.0:
            # 80-88 (Zone B): High ridge silhouette light trot (~1.95 m/s)
            lt = (bar_f - 80.0) * bar_sec
            fz = -11.5 + lt * trot_spd
            fx = -3.4 + 0.20 * math.sin(fz * 0.25)
            fy = surface_height(zone, fx, fz)
            yaw = math.atan2(0.20 * 0.25 * math.cos(fz * 0.25), 1.0)
            pose = FoxPose(
                zone=zone, pos=np.array([fx, fy, fz], dtype=np.float32), yaw=yaw,
                body_pitch=0.0, head_yaw=0.14, head_pitch=-0.04, head_roll=0.0,
                ear_twitch=ear_tw, gait_cycle=lt * trot_hz, gait_mode="trot",
                speed_mps=trot_spd, stride_hz=trot_hz, sit_amt=0.0, curl_amt=0.0, duck_amt=0.0,
                pounce_stretch=0.0, tail_sway=tail_sw, nose_plunge=0.0, scene_id=scene,
            )
            cam_pos = np.array([fx + 5.2, fy + 2.9, fz - 2.4], dtype=np.float32)
            cam_tgt = np.array([fx, fy + 0.50, fz + 0.8], dtype=np.float32)
            return pose, enforce_camera_clearance(zone, cam_pos), cam_tgt, powder_burst

        if bar_f < 96.0:
            # 88-96 (Zone A): Crisp coastal ice-floe pan with fox trotting along open beach
            lt = (bar_f - 88.0) * bar_sec
            u = ease_in_out_cubic((bar_f - 88.0) / 8.0)
            fz = -11.0 + lt * trot_spd
            fx = 0.52 + 0.10 * math.sin(fz * 0.20)
            fy = surface_height(zone, fx, fz)
            yaw = math.atan2(0.10 * 0.20 * math.cos(fz * 0.20), 1.0)
            pose = FoxPose(
                zone=zone, pos=np.array([fx, fy, fz], dtype=np.float32), yaw=yaw,
                body_pitch=0.0, head_yaw=0.20, head_pitch=-0.06, head_roll=0.0,
                ear_twitch=ear_tw, gait_cycle=lt * trot_hz, gait_mode="trot",
                speed_mps=trot_spd, stride_hz=trot_hz, sit_amt=0.0, curl_amt=0.0, duck_amt=0.0,
                pounce_stretch=0.0, tail_sway=tail_sw, nose_plunge=0.0, scene_id=scene,
            )
            cam_pos = np.array(
                [_lerp(-0.4, 0.8, u), 3.6, _lerp(-8.0, 2.5, u)], dtype=np.float32
            )
            cam_tgt = np.array([5.4, 0.6, fz + 1.2], dtype=np.float32)
            return pose, enforce_camera_clearance(zone, cam_pos), cam_tgt, powder_burst

        # 96-104 (Zone B): Second snow-dive shot with snow burst particles
        cyc = (bar_f - 96.0) % 4.0
        fx0, fz0 = -0.4, 3.6
        if cyc < 0.45:
            lu = cyc / 0.45
            fx, fz = fx0 - 0.85 * lu, fz0 + 0.55 * lu
            fy = surface_height(zone, fx, fz) + 1.85 * math.sin(lu * math.pi)
            pitch, stretch, plunge = _lerp(-0.90, 1.20, lu), math.sin(lu * math.pi), 0.0
        elif cyc < 1.65:
            fx, fz = fx0 - 0.85, fz0 + 0.55
            fy = surface_height(zone, fx, fz)
            pitch, stretch, plunge = 1.08, 0.0, 0.92
            if cyc < 1.10:
                puff = 1.0 - (cyc - 0.45) / 0.65
                powder_burst = _clamp(puff * (0.72 + 0.55 * drums_rms), 0.0, 1.2)
        else:
            ru = (cyc - 1.65) / 2.35
            fx, fz = fx0 - 0.85, fz0 + 0.55
            fy = surface_height(zone, fx, fz)
            pitch = _lerp(0.85, 0.0, _smoothstep(0.0, 0.45, ru))
            stretch, plunge = 0.0, _lerp(0.80, 0.0, _smoothstep(0.0, 0.45, ru))

        pose = FoxPose(
            zone=zone, pos=np.array([fx, fy, fz], dtype=np.float32), yaw=-0.62,
            body_pitch=pitch, head_yaw=0.0, head_pitch=0.12, head_roll=0.0, ear_twitch=ear_tw,
            gait_cycle=0.0, gait_mode="stand", speed_mps=0.0, stride_hz=0.0, sit_amt=0.0,
            curl_amt=0.0, duck_amt=0.0, pounce_stretch=stretch, tail_sway=tail_sw * 1.4,
            nose_plunge=plunge, scene_id=scene,
        )
        gy = surface_height(zone, fx, fz)
        cam_pos = np.array([fx + 3.8, gy + 2.8, fz - 2.6], dtype=np.float32)
        cam_tgt = np.array([fx, gy + 0.60, fz], dtype=np.float32)
        return pose, enforce_camera_clearance(zone, cam_pos), cam_tgt, powder_burst

    # 8) Outro (104-120, Zone B — Tundra Overlook): Seated fox framed cleanly on lower-third
    u = ease_in_out_cubic((bar_f - 104.0) / 16.0)
    fx, fz = -2.2, 2.0
    fy = surface_height(zone, fx, fz)
    pose = FoxPose(
        zone=zone, pos=np.array([fx, fy, fz], dtype=np.float32), yaw=math.pi * 0.44,
        body_pitch=0.0, head_yaw=0.06 * math.sin(t * 0.35), head_pitch=-0.05, head_roll=0.0,
        ear_twitch=ear_tw * 0.25, gait_cycle=0.0, gait_mode="stand", speed_mps=0.0, stride_hz=0.0,
        sit_amt=1.0, curl_amt=0.0, duck_amt=0.0, pounce_stretch=0.0, tail_sway=tail_sw * 0.3,
        nose_plunge=0.0, scene_id=scene,
    )
    # Rule-of-thirds lower-third framing pulling smoothly back to reveal layered ridges
    cam_pos = np.array(
        [_lerp(-4.8, -6.8, u), _lerp(fy + 2.55, fy + 3.65, u), _lerp(0.5, -1.2, u)],
        dtype=np.float32,
    )
    cam_tgt = np.array(
        [fx + _lerp(1.6, 3.0, u), fy + _lerp(0.72, 1.05, u), fz + 0.3], dtype=np.float32
    )
    return pose, enforce_camera_clearance(zone, cam_pos), cam_tgt, powder_burst


# ---------------------------------------------------------------------------
# Software 3D Renderer (Clean Cloud-Free Arctic Sky, Directional Light, Snow)
# ---------------------------------------------------------------------------


class HornstrandirRenderer:  # pylint: disable=too-many-instance-attributes,too-few-public-methods
    """Flat-shaded 3D software renderer for Hornstrandir Drift across 3 isolated zones."""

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
        self.zone_meshes = {
            ZONE_SHORELINE: build_zone_shoreline_mesh().finalize(),
            ZONE_TUNDRA: build_zone_tundra_mesh().finalize(),
            ZONE_DEN: build_zone_den_mesh().finalize(),
        }
        self.last_scene: str = "intro_cliffside"
        self.last_zone: str = ZONE_TUNDRA
        self.last_tri_count: int = 0

        # Foreground drifting snow specks only (zero clouds)
        rng = np.random.default_rng(14901)
        self.n_snow = 95
        self.snow_x = rng.uniform(0.0, float(self.width), self.n_snow).astype(np.float32)
        self.snow_y = rng.uniform(0.0, float(self.height), self.n_snow).astype(np.float32)
        self.snow_spd = rng.uniform(16.0, 48.0, self.n_snow).astype(np.float32)
        self.snow_sz = rng.choice([1, 1, 2], size=self.n_snow)

        self.n_burst = 30
        ang = rng.uniform(0.0, 2.0 * math.pi, self.n_burst)
        rad = rng.uniform(0.28, 1.25, self.n_burst)
        self.burst_dir = np.column_stack(
            (np.cos(ang) * rad, rng.uniform(0.50, 1.65, self.n_burst), np.sin(ang) * rad)
        ).astype(np.float32)

    def _draw_clean_arctic_sky(  # pylint: disable=too-many-locals
        self, saws_rms: float, scene: str, bar_f: float = 0.0
    ) -> None:
        """Render clean cloud-free Arctic twilight sky (#1f2e42 -> #7a9ab8/#a6bdd1)."""
        w, h = self.width, self.height
        glow = 0.24 * saws_rms
        top_c = np.array([31.0, 46.0, 66.0])  # #1f2e42 deep slate-blue zenith
        if scene == "outro_horizon":
            # Subtle low-angle pale horizon glow breathing down across the final 4-bar fade
            outro_fade = 1.0 - _clamp((bar_f - 116.0) / 4.0, 0.0, 1.0)
            mid_c = np.array([76.0 + 8.0 * glow, 102.0 + 8.0 * glow, 130.0 + 8.0 * glow])
            hor_c = np.array(
                [
                    148.0 + 28.0 * outro_fade + 8.0 * glow,
                    166.0 + 20.0 * outro_fade + 8.0 * glow,
                    188.0 + 12.0 * outro_fade + 6.0 * glow,
                ]
            )
        elif scene == "breakdown_den":
            mid_c = np.array([76.0 + 8.0 * glow, 102.0 + 8.0 * glow, 130.0 + 8.0 * glow])
            hor_c = np.array([122.0 + 10.0 * glow, 154.0 + 10.0 * glow, 184.0 + 8.0 * glow])
        else:
            mid_c = np.array([86.0 + 10.0 * glow, 118.0 + 10.0 * glow, 148.0 + 10.0 * glow])
            hor_c = np.array([166.0 + 12.0 * glow, 189.0 + 10.0 * glow, 209.0 + 8.0 * glow])

        bands = 40
        band_h = max(1, (h // 2 + bands) // bands)
        for i in range(bands):
            u = i / float(max(1, bands - 1))
            col = (
                top_c * (1.0 - 2.0 * u) + mid_c * (2.0 * u)
                if u < 0.5
                else mid_c * (2.0 - 2.0 * u) + hor_c * (2.0 * u - 1.0)
            )
            c_t = (
                int(_clamp(col[0], 0, 245)),
                int(_clamp(col[1], 0, 245)),
                int(_clamp(col[2], 0, 245)),
            )
            self.pg.draw.rect(self.canvas, c_t, (0, i * band_h, w, band_h + 1))

        # Lower horizon fill matches icy horizon haze so no dark seam ever appears
        low_c = (
            int(_clamp(hor_c[0] * 0.72, 0, 220)),
            int(_clamp(hor_c[1] * 0.76, 0, 225)),
            int(_clamp(hor_c[2] * 0.80, 0, 230)),
        )
        self.pg.draw.rect(self.canvas, low_c, (0, h // 2, w, h - h // 2))

    def _draw_snow_flurry(  # pylint: disable=too-many-locals
        self, t: float, beat_2x: float, bass_rms: float, high_flux: float
    ) -> None:
        """Render subtle foreground drifting snow specks (bass gusts & 2x sparkle)."""
        w, h = self.width, self.height
        active_n = int(_clamp(34 + 60 * (0.45 * bass_rms + 0.55 * high_flux), 30, self.n_snow))
        wind_x = 30.0 + 42.0 * bass_rms + 22.0 * high_flux
        shimmer = 0.5 + 0.5 * math.sin(beat_2x * math.pi)
        for i in range(active_n):
            px = int((self.snow_x[i] + t * wind_x * (0.6 + 0.01 * self.snow_spd[i])) % w)
            py = int((self.snow_y[i] + t * self.snow_spd[i]) % h)
            bright = int(_clamp(202 + 48 * high_flux * shimmer, 184, 255))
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
        drums = float(self.audio.drums_rms[fi])
        saws = float(self.audio.saws_rms[fi])
        hi = float(self.audio.high_flux[fi])

        pose, cam_pos, cam_tgt, powder_burst = compute_fox_and_camera(
            bar_f, t, b1, b2, hi, drums_rms=drums
        )
        self.last_scene = pose.scene_id
        self.last_zone = pose.zone

        self._draw_clean_arctic_sky(saws, pose.scene_id, bar_f)

        mesh_list = [self.zone_meshes[pose.zone]]
        if pose.zone == ZONE_SHORELINE:
            mesh_list.append(build_fjord_water_and_floes(t, b1, bass).finalize())
        mesh_list.append(build_arctic_fox_mesh(pose).finalize())

        if powder_burst > 0.02:
            burst_mesh = Mesh3D()
            age = _clamp(1.0 - powder_burst * 0.85, 0.05, 1.0)
            for idx in range(self.n_burst):
                d = self.burst_dir[idx]
                p = pose.pos + np.array(
                    [d[0] * age * 1.5, max(0.04, d[1] * age - 0.80 * age * age), d[2] * age * 1.5],
                    dtype=np.float32,
                )
                sz = 0.062 * min(1.0, powder_burst) + 0.018
                add_box(burst_mesh, p, (sz, sz, sz), COL_ICE_TOP, emissive=True, bias=0.12)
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
        valid = tri_v[:, :, 2].min(axis=1) > 0.25

        w_tri = verts[faces]
        normals = np.cross(w_tri[:, 1] - w_tri[:, 0], w_tri[:, 2] - w_tri[:, 0])
        n_len = np.linalg.norm(normals, axis=1, keepdims=True)
        valid &= n_len[:, 0] > 1e-8

        focal = float(self.width) * 0.90
        zs = np.maximum(tri_v[:, :, 2], 0.25)
        sx = np.round((tri_v[:, :, 0] / zs) * focal + self.width * 0.5)
        sy = np.round(-(tri_v[:, :, 1] / zs) * focal + self.height * 0.5)
        valid &= (sx.max(axis=1) >= -24) & (sx.min(axis=1) <= self.width + 24)
        valid &= (sy.max(axis=1) >= -24) & (sy.min(axis=1) <= self.height + 24)

        tri_v, w_tri, colors = tri_v[valid], w_tri[valid], colors[valid]
        normals = normals[valid] / n_len[valid]
        emissive, rim_w, bias = emissive[valid], rim_w[valid], bias[valid]
        sx, sy = sx[valid].astype(np.int32), sy[valid].astype(np.int32)
        self.last_tri_count = int(tri_v.shape[0])

        # Directional Arctic sun key (#e8eef5) + cool blue sky fill (#6d8fb3)
        light_dir = _unit(np.array([0.74, 0.44, -0.50], dtype=np.float32))
        key_rgb = np.array(
            [0.74 + 0.08 * saws, 0.77 + 0.07 * saws, 0.80 + 0.06 * saws], dtype=np.float32
        )
        fill_rgb = np.array([0.28, 0.36, 0.48], dtype=np.float32)
        if pose.scene_id in ("breakdown_den", "outro_horizon"):
            key_rgb *= 0.84
            fill_rgb *= 0.88

        centers = w_tri.mean(axis=1)
        view = _unit_rows(cam_pos - centers)
        facing = np.where(np.sum(normals * view, axis=1, keepdims=True) < 0.0, -normals, normals)
        n_dot = np.clip(facing @ light_dir, 0.0, 1.0)
        sky_hemi = 0.5 + 0.5 * np.clip(facing[:, 1], -1.0, 1.0)
        light = (
            fill_rgb[None, :] * (0.65 + 0.35 * sky_hemi[:, None])
            + n_dot[:, None] * key_rgb[None, :]
        )

        fresnel = np.power(1.0 - np.clip(np.sum(facing * view, axis=1), 0.0, 1.0), 2.2)
        rim_col = np.array([[0.76, 0.86, 0.96]], dtype=np.float32)
        light += (fresnel * rim_w * (0.20 + 0.12 * saws))[:, None] * rim_col

        shaded = np.where(emissive[:, None], colors, colors * light)
        depths = tri_v[:, :, 2].mean(axis=1)
        fog_col = np.array(
            [146.0 + 10.0 * saws, 170.0 + 10.0 * saws, 194.0 + 8.0 * saws], dtype=np.float32
        )
        if pose.scene_id in ("breakdown_den", "outro_horizon"):
            fog_col *= 0.86
        fog_f = np.clip((depths - 7.5) / 28.0, 0.0, 0.74)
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

        self._draw_snow_flurry(t, b2, bass, hi)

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
                print(
                    f"  Frame {f_idx + 1}/{total_frames} "
                    f"({renderer.last_scene} / {renderer.last_zone})"
                )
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
