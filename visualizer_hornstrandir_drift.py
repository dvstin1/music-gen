#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright 2026 Dustin Massop
"""3D low-poly Arctic Fox in the Westfjords (Hornstrandir) visualizer & MP4 exporter.

Pure Pygame + NumPy flat-shaded 3D software renderer (zero external assets) for
Hornstrandir Drift (140 BPM / 120 bars Arctic Future Bass). Features:
  - Strict 6-bucket render layer pipeline (Sky -> Distant Headlands/Sea Stacks -> Water ->
    Drift-Ice Slabs -> Terrain/Boulders/Props -> Fox & Snow Particles) eliminating all
    water-vs-ice and water-vs-shoreline depth popping.
  - 3 completely isolated zones: Zone A (Coastal Shoreline), Zone B (Inland Tundra Plateau
    with >= 3.0-unit rock-free snow-dive landing zones), and Zone C (Hillside Den dressed
    with snow apron, basalt scree pebbles, leeward sedge clusters & rock-ledge shelves).
  - Upgraded anatomical Arctic fox rig: 8-ring lofted torso, multi-ring tapered muzzle with
    cheek/brow facets, 3-segment articulated limbs with joint overlaps, and 7-segment tail.
  - Low distant fjord peaks leaving the upper 45-55% of the Outro open to the clean Arctic
    twilight sky gradient (#1f2e42 zenith -> #7a9ab8/#a6bdd1 horizon, zero clouds).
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

# Explicit rock-free snow-dive takeoff & landing zones in Zone B (>= 3.0-unit rock clearance)
SNOW_DIVE_CLEARANCE_RADIUS: float = 3.0
SNOW_DIVE_ZONES: tuple[tuple[float, float], ...] = (
    (-0.6, 2.2),     # Drop A takeoff
    (-1.5, 2.85),    # Drop A landing
    (-0.4, 3.6),     # Drop B takeoff
    (-1.25, 4.15),   # Drop B landing
)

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

# Natural sculpted Westfjords palette
COL_BASALT_DEEP = np.array([38.0, 48.0, 61.0], dtype=np.float32)      # #26303d
COL_BASALT_MID = np.array([56.0, 68.0, 82.0], dtype=np.float32)       # #384452
COL_PEBBLE_WET = np.array([36.0, 42.0, 50.0], dtype=np.float32)
COL_SNOW_CREST = np.array([216.0, 230.0, 242.0], dtype=np.float32)    # #d8e6f2
COL_SNOW_SHADOW = np.array([157.0, 180.0, 204.0], dtype=np.float32)   # #9db4cc
COL_RIDGE_NEAR = np.array([65.0, 87.0, 110.0], dtype=np.float32)      # #41576e rich slate-blue
COL_RIDGE_MID = np.array([77.0, 101.0, 125.0], dtype=np.float32)      # #4d657d faceted shoulder
COL_RIDGE_FAR = np.array([108.0, 134.0, 158.0], dtype=np.float32)     # #6c869e misty far peaks
COL_LICHEN = np.array([112.0, 126.0, 108.0], dtype=np.float32)
COL_SEDGE_DRY = (138, 126, 94)
COL_TIDAL_ICE = (158, 192, 214)
COL_FOAM_STRIP = (196, 214, 230)
COL_FJORD_DEEP = (24, 46, 68)
COL_FJORD_MID = (34, 62, 90)
COL_ICE_TOP = (218, 234, 246)                                         # #daeaf6 beveled ice top
COL_ICE_SKIRT = (79, 118, 153)                                        # #4f7699 icy-blue skirt
COL_DEN_CHARCOAL = (28, 34, 42)
COL_DEN_INTERIOR = (36, 44, 54)

# Articulated Arctic Fox palette
COL_FOX_WHITE = (240, 244, 249)
COL_FOX_CREAM = (224, 230, 238)
COL_FOX_SHADE = (192, 204, 220)
COL_FOX_EAR_IN = (182, 174, 184)
COL_FOX_NOSE = (22, 24, 30)
COL_FOX_EYE = (16, 18, 24)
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
    sides: int = 6,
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
    rings: int = 3,
    sides: int = 8,
    emissive: bool = False,
    rim: float = 0.26,
    bias: float = 0.0,
) -> None:
    """Add a smooth faceted ellipsoid."""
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


def _spine_offset_and_yaw(
    z_local: float, bl: float, spine_bend: float
) -> tuple[float, float, float]:
    """Return (x_off, z_curved, yaw_rad) along a smooth signed circular C-curve spine."""
    clamped = _clamp(spine_bend, -1.0, 1.0)
    sign = 1.0 if clamped >= 0.0 else -1.0
    theta_max = 1.48 * abs(clamped)
    if theta_max < 1e-4 or bl < 1e-4:
        return 0.0, z_local, 0.0
    s = z_local / bl
    ang = s * (theta_max * 0.5)
    rad = (2.0 * bl) / theta_max
    # Keep torso center of mass anchored near local origin as the spine curves into a C-shape
    c_shift = 0.42 * rad * (1.0 - math.cos(theta_max * 0.5))
    x_c = sign * (rad * (1.0 - math.cos(ang)) - c_shift)
    z_c = rad * math.sin(ang)
    return x_c, z_c, sign * ang


def add_lofted_tube(  # pylint: disable=too-many-arguments,too-many-positional-arguments,too-many-locals
    mesh: Mesh3D,
    ring_specs: list[tuple[float, float, float, float]],
    origin: np.ndarray,
    rot: np.ndarray,
    ring_colors: list[tuple[int, int, int]],
    *,
    sides: int = 10,
    rim: float = 0.30,
    bias: float = 0.02,
    spine_bend: float = 0.0,
    spine_bl: float = 0.46,
) -> None:
    """Build a closed welded multi-ring anatomical loft along a straight or C-curved spine.

    Each entry in ring_specs is (z_local, y_center_local, rx, ry).
    """
    n_rings = len(ring_specs)
    angles = np.linspace(0.0, math.tau, sides, endpoint=False)
    pts: list[np.ndarray] = []
    for z_l, y_l, rx, ry in ring_specs:
        sx, sz, s_yaw = _spine_offset_and_yaw(z_l, spine_bl, spine_bend)
        r_ring = rot @ rot_y(s_yaw)
        ring_c = origin + (rot @ np.array([sx, y_l, sz], dtype=np.float32))
        for th in angles:
            p_l = np.array([rx * math.cos(th), ry * math.sin(th), 0.0], dtype=np.float32)
            pts.append(ring_c + (r_ring @ p_l))
    # Cap centers at back (ring 0) and front (ring -1)
    bx, bz, _ = _spine_offset_and_yaw(ring_specs[0][0] - 0.03, spine_bl, spine_bend)
    fx, fz, _ = _spine_offset_and_yaw(ring_specs[-1][0] + 0.03, spine_bl, spine_bend)
    back_c = origin + (rot @ np.array([bx, ring_specs[0][1], bz], dtype=np.float32))
    front_c = origin + (rot @ np.array([fx, ring_specs[-1][1], fz], dtype=np.float32))
    pts.append(back_c)
    pts.append(front_c)
    verts = np.array(pts, dtype=np.float32)
    c_back = n_rings * sides
    c_front = c_back + 1

    faces: list[list[int]] = []
    cols: list[tuple[int, int, int]] = []
    for r_idx in range(n_rings - 1):
        b0 = r_idx * sides
        b1 = b0 + sides
        col = ring_colors[min(r_idx, len(ring_colors) - 1)]
        for s_idx in range(sides):
            j = (s_idx + 1) % sides
            faces.append([b0 + s_idx, b0 + j, b1 + j])
            faces.append([b0 + s_idx, b1 + j, b1 + s_idx])
            cols.append(col)
            cols.append(col)
    for s_idx in range(sides):
        j = (s_idx + 1) % sides
        faces.append([c_back, j, s_idx])
        cols.append(ring_colors[0])
        last_b = (n_rings - 1) * sides
        faces.append([c_front, last_b + s_idx, last_b + j])
        cols.append(ring_colors[-1])

    mesh.add_triangles(
        verts, np.array(faces, dtype=np.int32), np.array(cols, dtype=np.float32), rim=rim, bias=bias
    )


# ---------------------------------------------------------------------------
# Three Isolated Environment Heightfields & Rock-Free Snow-Dive Tables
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


def is_clear_of_snow_dives(x: float, z: float, margin: float = SNOW_DIVE_CLEARANCE_RADIUS) -> bool:
    """Return True iff (x, z) is at least `margin` units away from every snow-dive zone."""
    return all(math.hypot(x - dx, z - dz) >= margin for dx, dz in SNOW_DIVE_ZONES)


def _nudge_boulders_away_from_dives(
    candidates: tuple[tuple[float, float, float, float, float], ...],
) -> tuple[tuple[float, float, float, float, float], ...]:
    """Enforce >= SNOW_DIVE_CLEARANCE_RADIUS around all snow-dive takeoff/landing zones."""
    safe: list[tuple[float, float, float, float, float]] = []
    for bx, bz, rx, ry, rz in candidates:
        x_cur, z_cur = bx, bz
        for _ in range(3):
            for dx, dz in SNOW_DIVE_ZONES:
                dist = math.hypot(x_cur - dx, z_cur - dz)
                min_d = SNOW_DIVE_CLEARANCE_RADIUS + max(rx, rz)
                if dist < min_d:
                    ang = math.atan2(z_cur - dz, x_cur - dx) if dist > 1e-4 else 0.0
                    x_cur = dx + math.cos(ang) * (min_d + 0.25)
                    z_cur = dz + math.sin(ang) * (min_d + 0.25)
        safe.append((x_cur, z_cur, rx, ry, rz))
    return tuple(safe)


ZONE_BOULDERS: dict[str, tuple[tuple[float, float, float, float, float], ...]] = {
    ZONE_SHORELINE: (
        (1.68, -9.2, 0.65, 0.40, 0.58),
        (-0.85, -6.0, 0.62, 0.38, 0.56),
        (1.62, -3.6, 0.58, 0.36, 0.54),
        (-0.95, 0.8, 0.64, 0.40, 0.58),
        (1.74, 3.8, 0.60, 0.36, 0.54),
        (-0.80, 6.8, 0.58, 0.34, 0.52),
        (1.66, 9.6, 0.62, 0.38, 0.56),
        (-1.10, -10.8, 0.70, 0.42, 0.64),
    ),
    ZONE_TUNDRA: _nudge_boulders_away_from_dives(
        (
            (-6.2, -2.4, 0.95, 0.56, 0.85),
            (-5.8, 6.8, 0.88, 0.50, 0.78),
            (3.4, -5.8, 0.72, 0.42, 0.68),
            (3.6, 7.6, 0.82, 0.48, 0.76),
            (-2.0, -9.0, 0.78, 0.44, 0.72),
            (2.4, -1.2, 0.52, 0.32, 0.46),
            (-5.2, 1.4, 0.56, 0.34, 0.50),
        )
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
# Strict Layer-Separated Environment Builders (Background vs Foreground)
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
            # In Zone A, omit deep underwater terrain quads beyond x=2.65 so water owns the fjord
            if zone == ZONE_SHORELINE and float(_GRID_XS[ix]) >= 2.65:
                continue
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


def add_polygonal_floe(  # pylint: disable=too-many-arguments,too-many-positional-arguments,too-many-locals
    mesh: Mesh3D,
    center: tuple[float, float, float] | np.ndarray,
    radius_x: float,
    radius_z: float,
    top_h: float,
    skirt_h: float,
    n_verts: int,
    rng: np.random.Generator,
    rot: np.ndarray | None = None,
    top_col: tuple[int, int, int] = COL_ICE_TOP,
    skirt_col: tuple[int, int, int] = COL_ICE_SKIRT,
    rim: float = 0.30,
    bias: float = 0.04,
) -> None:
    """Add an irregular 6-9 sided polygonal ice floe with beveled top and icy-blue side skirt."""
    c = np.asarray(center, dtype=np.float32)
    r_mat = rot if rot is not None else np.eye(3, dtype=np.float32)

    # Perturbed irregular polygon outline
    base_angles = np.linspace(0.0, math.tau, n_verts, endpoint=False)
    angles = base_angles + rng.uniform(-0.18, 0.18, size=n_verts)
    radii = rng.uniform(0.70, 1.22, size=n_verts)

    # 3 rings: inner beveled plateau, outer rim lip, submerged bottom skirt + top center vertex
    pts: list[np.ndarray] = []
    for i in range(n_verts):
        ux = math.cos(float(angles[i])) * radius_x * float(radii[i])
        uz = math.sin(float(angles[i])) * radius_z * float(radii[i])
        pts.append(c + (r_mat @ np.array([ux * 0.80, top_h, uz * 0.80], dtype=np.float32)))
    for i in range(n_verts):
        ux = math.cos(float(angles[i])) * radius_x * float(radii[i])
        uz = math.sin(float(angles[i])) * radius_z * float(radii[i])
        pts.append(c + (r_mat @ np.array([ux, top_h * 0.55, uz], dtype=np.float32)))
    for i in range(n_verts):
        ux = math.cos(float(angles[i])) * radius_x * float(radii[i]) * 1.06
        uz = math.sin(float(angles[i])) * radius_z * float(radii[i]) * 1.06
        pts.append(c + (r_mat @ np.array([ux, -skirt_h, uz], dtype=np.float32)))
    pts.append(c + (r_mat @ np.array([0.0, top_h + 0.015, 0.0], dtype=np.float32)))
    verts = np.array(pts, dtype=np.float32)

    c_idx = 3 * n_verts
    top_base = np.array(top_col, dtype=np.float32)
    bevel_base = top_base * 0.90 + np.array(skirt_col, dtype=np.float32) * 0.10
    skirt_base = np.array(skirt_col, dtype=np.float32)

    faces: list[list[int]] = []
    cols: list[np.ndarray] = []
    for i in range(n_verts):
        j = (i + 1) % n_verts
        in0, in1 = i, j
        out0, out1 = n_verts + i, n_verts + j
        bot0, bot1 = 2 * n_verts + i, 2 * n_verts + j
        lum = float(rng.uniform(0.95, 1.04))
        # Inner top fan
        faces.append([c_idx, in0, in1])
        cols.append(np.clip(top_base * lum, 0, 248))
        # Beveled rim slope
        faces.append([in0, out0, out1])
        faces.append([in0, out1, in1])
        cols.append(np.clip(bevel_base * lum, 0, 248))
        cols.append(np.clip(bevel_base * (lum * 0.96), 0, 248))
        # Submerged icy-blue side skirt
        faces.append([out0, bot0, bot1])
        faces.append([out0, bot1, out1])
        cols.append(np.clip(skirt_base * lum, 0, 248))
        cols.append(np.clip(skirt_base * (lum * 0.92), 0, 248))

    mesh.add_triangles(
        verts, np.array(faces, dtype=np.int32), np.array(cols, dtype=np.float32),
        rim=rim, bias=bias,
    )


def _add_distant_headlands(  # pylint: disable=too-many-locals
    mesh: Mesh3D, rng: np.random.Generator, x_dist: float
) -> None:
    """Add 2 staggered, undulating midground fjord ridges with clear dips, peaks & cliff facets."""
    n_pts = 32
    zs = np.linspace(-78.0, 72.0, n_pts)
    base_y = -24.0

    # Layer 0 (closer midground): lower undulating cool slate-blue ridge with saddles & cliff facets
    # Layer 1 (farther background): staggered higher peaks peeking cleanly through Layer 0's dips
    ridge_specs = (
        (4.0, 0.2, 2.3, 0.0, COL_RIDGE_NEAR, COL_RIDGE_MID, 0.92),
        (17.5, 1.5, 4.1, 2.15, COL_RIDGE_FAR, COL_RIDGE_FAR * 1.10, 0.78),
    )
    for layer_idx, (x_off, h_lo, h_hi, phase_off, col_cliff, col_shoulder, sh_ratio) in enumerate(
        ridge_specs
    ):
        ridge_v: list[list[float]] = []
        for iz, zv in enumerate(zs):
            # Multi-frequency fjord peaks & deep valley saddles
            u_z = float(zv) * 0.11 + phase_off
            wave = (
                0.50
                + 0.34 * math.sin(u_z)
                + 0.22 * math.cos(u_z * 2.15 + layer_idx * 1.4)
                + 0.10 * math.sin(u_z * 3.7 + iz * 0.3)
            )
            wave = _clamp(wave, 0.0, 1.15)
            peak_h = h_lo + (h_hi - h_lo) * wave + float(rng.uniform(-0.28, 0.32))
            if layer_idx == 0:
                # Carve deeper fjord saddles in the closer ridge so the far peaks peek through
                peak_h -= 1.05 * max(0.0, math.sin(u_z + 1.55)) ** 1.6
            shoulder_h = peak_h - float(rng.uniform(0.65, 1.35))
            x_front = x_dist + x_off + float(rng.uniform(-1.3, 1.3))
            x_shoulder = x_front + 2.4 * sh_ratio
            x_peak = x_front + 5.2
            ridge_v.append([x_front, base_y, float(zv)])
            ridge_v.append([x_shoulder, shoulder_h, float(zv)])
            ridge_v.append([x_peak, peak_h, float(zv)])

        verts = np.array(ridge_v, dtype=np.float32)
        faces: list[list[int]] = []
        cols: list[np.ndarray] = []
        for iz in range(n_pts - 1):
            b0 = iz * 3
            b1 = (iz + 1) * 3
            lum_c = float(rng.uniform(0.90, 1.08))
            lum_s = float(rng.uniform(0.93, 1.07))
            # Lower steeper cliff face (base -> shoulder)
            faces.append([b0, b0 + 1, b1 + 1])
            faces.append([b0, b1 + 1, b1])
            cols.append(col_cliff * lum_c)
            cols.append((col_cliff * 0.90) * lum_c)
            # Upper sloping shoulder & crest facet (shoulder -> peak)
            faces.append([b0 + 1, b0 + 2, b1 + 2])
            faces.append([b0 + 1, b1 + 2, b1 + 1])
            cols.append(col_shoulder * lum_s)
            cols.append((col_shoulder * 0.93) * lum_s)

        mesh.add_triangles(
            verts, np.array(faces, dtype=np.int32), np.array(cols, dtype=np.float32), rim=0.06
        )


def _add_sedge_cluster(  # pylint: disable=too-many-arguments,too-many-positional-arguments
    mesh: Mesh3D,
    zone: str,
    gx: float,
    gz: float,
    rng: np.random.Generator,
    blades: int = 4,
) -> None:
    """Add a wind-bent dry Arctic sedge tuft anchored below terrain height."""
    gy = terrain_height(zone, gx, gz) - 0.04
    for blade in range(blades):
        b_ang = float(rng.uniform(-0.45, 0.45)) + blade * 0.55
        lean = 0.08 + 0.05 * math.cos(b_ang)
        b_top = np.array(
            [
                gx + 0.13 * math.cos(b_ang) + lean,
                gy + float(rng.uniform(0.16, 0.32)),
                gz + 0.13 * math.sin(b_ang),
            ],
            dtype=np.float32,
        )
        add_tapered_limb(
            mesh, np.array([gx, gy, gz], dtype=np.float32), b_top, 0.017, 0.004,
            COL_SEDGE_DRY, sides=3, rim=0.14,
        )


def _add_shoreline_bay_headlands(  # pylint: disable=too-many-locals
    mesh: Mesh3D, rng: np.random.Generator
) -> None:
    """Build a continuous crescent/U-shaped Westfjords bay headland ring enclosing the ocean.

    Wraps from the south shore around the outer fjord to the north/right shore so no water
    mesh corner is ever exposed, with bases sunk well below water_y (-6.0) and varied low
    peaks preserving the open Arctic twilight sky above.
    """
    cx, cz = 3.5, 3.0
    # Seat cliff toe right at the waterline (-0.24) so cliffs meet the sea cleanly
    # without painting underwater rock polygons over the water plane in front of them
    base_y = -0.24
    # (rx, rz, h_lo, h_hi, phase_off, col_cliff, col_shoulder, n_pts)
    bay_rings = (
        (26.5, 24.5, 1.0, 3.6, 0.4, COL_RIDGE_NEAR, COL_RIDGE_MID, 44),
        (36.5, 34.5, 2.0, 5.0, 2.2, COL_RIDGE_FAR, COL_RIDGE_FAR * 1.08, 36),
    )
    for ring_idx, (rx, rz, h_lo, h_hi, ph, col_cliff, col_shoulder, n_pts) in enumerate(bay_rings):
        thetas = np.linspace(-0.58 * math.pi, 0.66 * math.pi, n_pts)
        ring_v: list[list[float]] = []
        for idx, th_f in enumerate(thetas):
            th = float(th_f)
            c_th, s_th = math.cos(th), math.sin(th)
            # Undulating Westfjords headland heights with natural dips & peaks
            wave = (
                0.50
                + 0.32 * math.sin(th * 4.2 + ph)
                + 0.22 * math.cos(th * 7.5 + ring_idx * 1.6)
                + 0.10 * math.sin(idx * 0.85)
            )
            wave = _clamp(wave, 0.08, 1.12)
            peak_h = h_lo + (h_hi - h_lo) * wave + float(rng.uniform(-0.25, 0.28))
            shoulder_h = max(0.25, peak_h - float(rng.uniform(0.65, 1.35)))
            r_jit = float(rng.uniform(-1.1, 1.1))
            # Inner waterline cliff toe -> mid shoulder -> outer crest
            x_toe = cx + (rx + r_jit) * c_th
            z_toe = cz + (rz + r_jit) * s_th
            x_sh = cx + (rx + r_jit + 2.2) * c_th
            z_sh = cz + (rz + r_jit + 2.2) * s_th
            x_pk = cx + (rx + r_jit + 4.8) * c_th
            z_pk = cz + (rz + r_jit + 4.8) * s_th
            ring_v.append([x_toe, base_y, z_toe])
            ring_v.append([x_sh, shoulder_h, z_sh])
            ring_v.append([x_pk, peak_h, z_pk])

        verts = np.array(ring_v, dtype=np.float32)
        faces: list[list[int]] = []
        cols: list[np.ndarray] = []
        for i in range(n_pts - 1):
            b0 = i * 3
            b1 = (i + 1) * 3
            lum_c = float(rng.uniform(0.90, 1.08))
            lum_s = float(rng.uniform(0.93, 1.07))
            # Lower cliff face plunging cleanly below water_y
            faces.append([b0, b0 + 1, b1 + 1])
            faces.append([b0, b1 + 1, b1])
            cols.append(col_cliff * lum_c)
            cols.append((col_cliff * 0.90) * lum_c)
            # Upper sloping headland shoulder
            faces.append([b0 + 1, b0 + 2, b1 + 2])
            faces.append([b0 + 1, b1 + 2, b1 + 1])
            cols.append(col_shoulder * lum_s)
            cols.append((col_shoulder * 0.93) * lum_s)

        mesh.add_triangles(
            verts, np.array(faces, dtype=np.int32), np.array(cols, dtype=np.float32), rim=0.06
        )


def build_zone_shoreline_layers() -> tuple[Mesh3D, Mesh3D]:  # pylint: disable=too-many-locals
    """Return (bay_headlands_and_stacks, fg_beach_cliffs_and_boulders) for strict layer sorting."""
    bg = Mesh3D()
    fg = Mesh3D()
    rng = np.random.default_rng(15401)

    # Wrapping crescent bay headlands + offshore sea stacks (drawn after water to hide far edge)
    _add_shoreline_bay_headlands(bg, rng)
    for sx, sz, sh, sr in (
        (11.5, -8.5, 4.4, 1.35),
        (14.0, 5.5, 5.4, 1.60),
        (12.6, 14.5, 3.8, 1.25),
    ):
        stack_m = Mesh3D()
        add_rock_boulder(
            stack_m, (sx, sh * 0.28 - 0.15, sz), (sr, sh * 0.56, sr * 0.9), rng, snow_cap=True
        )
        # Clamp sea-stack base at waterline (-0.22) so no submerged rock paints over water
        v_s, f_s, c_s, _, _, _ = stack_m.finalize()
        if v_s.shape[0] > 0:
            v_s = v_s.copy()
            v_s[:, 1] = np.maximum(v_s[:, 1], -0.22)
            bg.add_triangles(v_s, f_s, c_s, rim=0.18)

    # Layer 5 (Foreground): Beach/cliff terrain, embedded boulders & irregular tide pools
    _add_terrain_mesh(fg, ZONE_SHORELINE, seed=15402)
    for bx, bz, rx, ry, rz in ZONE_BOULDERS[ZONE_SHORELINE]:
        by = _boulder_center_y(ZONE_SHORELINE, bx, bz, ry)
        add_rock_boulder(fg, (bx, by, bz), (rx, ry, rz), rng, snow_cap=True, rim=0.20)

    # Irregular polygonal frozen tide pools (zero rectangular boxes)
    for tx, tz, tr, nv in (
        (1.32, -7.2, 0.70, 7),
        (1.36, -1.2, 0.84, 8),
        (1.30, 4.4, 0.72, 6),
    ):
        ty = terrain_height(ZONE_SHORELINE, tx, tz) + 0.025
        add_polygonal_floe(
            fg, (tx, ty, tz), tr * 0.78, tr * 0.95, top_h=0.02, skirt_h=0.03,
            n_verts=nv, rng=rng, rot=rot_y(float(rng.uniform(0.0, math.tau))),
            top_col=COL_TIDAL_ICE, skirt_col=(62, 82, 102), rim=0.24, bias=0.08,
        )

    # Subtle continuous jagged wet-rock / thin sea-foam contour hugging the curved waterline
    n_shore = 30
    sz_vals = np.linspace(-13.5, 17.5, n_shore)
    shore_v: list[list[float]] = []
    for sz_f in sz_vals:
        sz = float(sz_f)
        sx_in = 2.02 + 0.16 * math.sin(sz * 0.42) + float(rng.uniform(-0.08, 0.08))
        sx_out = sx_in + float(rng.uniform(0.24, 0.44))
        sy_in = terrain_height(ZONE_SHORELINE, sx_in, sz) + 0.025
        sy_out = terrain_height(ZONE_SHORELINE, sx_out, sz) + 0.015
        shore_v.append([sx_in, sy_in, sz])
        shore_v.append([sx_out, sy_out, sz])
    s_verts = np.array(shore_v, dtype=np.float32)
    s_faces: list[list[int]] = []
    s_cols: list[np.ndarray] = []
    wet_col = np.array([44.0, 54.0, 66.0], dtype=np.float32)
    foam_col = np.array(COL_FOAM_STRIP, dtype=np.float32) * 0.55 + wet_col * 0.45
    for i in range(n_shore - 1):
        b0 = i * 2
        b1 = (i + 1) * 2
        s_faces.append([b0, b0 + 1, b1 + 1])
        s_faces.append([b0, b1 + 1, b1])
        lum = float(rng.uniform(0.92, 1.08))
        s_cols.append(wet_col * lum)
        s_cols.append(foam_col * lum)
    fg.add_triangles(
        s_verts, np.array(s_faces, dtype=np.int32), np.array(s_cols, dtype=np.float32),
        rim=0.14, bias=0.06,
    )

    return bg, fg


def build_zone_tundra_layers() -> tuple[Mesh3D, Mesh3D]:  # pylint: disable=too-many-locals
    """Return (bg_distant_ridges, fg_tundra_snowfields_and_outcrops) with rock-free dive zones."""
    bg = Mesh3D()
    fg = Mesh3D()
    rng = np.random.default_rng(15501)

    _add_distant_headlands(bg, rng, x_dist=22.0)
    _add_terrain_mesh(fg, ZONE_TUNDRA, seed=15502)

    for bx, bz, rx, ry, rz in ZONE_BOULDERS[ZONE_TUNDRA]:
        by = _boulder_center_y(ZONE_TUNDRA, bx, bz, ry)
        add_rock_boulder(
            fg, (bx, by, bz), (rx, ry, rz), rng, snow_cap=True, lichen=True, rim=0.22
        )
        cx, cz = bx + rx * 0.72, bz + rz * 0.45
        if is_clear_of_snow_dives(cx, cz):
            add_rock_boulder(
                fg, (cx, by - ry * 0.18, cz), (rx * 0.55, ry * 0.52, rz * 0.55),
                rng, snow_cap=True, lichen=True, rim=0.20,
            )

    # Leeward dry sedge tufts near Outro perch (-2.2, 2.0) & outcrops (clear of dive zones)
    for gx, gz in (
        (-3.2, 2.8), (-3.5, 1.3), (-1.9, 0.6), (-3.9, 3.1),
        (-4.8, 1.1), (-5.0, 2.0), (2.2, -0.7), (2.7, -1.6),
    ):
        _add_sedge_cluster(fg, ZONE_TUNDRA, gx, gz, rng, blades=3)

    return bg, fg


def build_zone_den_layers() -> tuple[Mesh3D, Mesh3D]:  # pylint: disable=too-many-locals
    """Return (bg_distant_ridges, fg_dressed_den_mound) with snow apron, scree, sedge & ledges."""
    bg = Mesh3D()
    fg = Mesh3D()
    rng = np.random.default_rng(15601)

    _add_distant_headlands(bg, rng, x_dist=22.0)
    _add_terrain_mesh(fg, ZONE_DEN, seed=15602)

    for bx, bz, rx, ry, rz in ZONE_BOULDERS[ZONE_DEN]:
        by = _boulder_center_y(ZONE_DEN, bx, bz, ry)
        add_rock_boulder(fg, (bx, by, bz), (rx, ry, rz), rng, snow_cap=True, lichen=True)

    # Natural rocky den cluster at (-2.0, 1.5), opening facing +X
    dx, dz = -2.0, 1.5
    dy = terrain_height(ZONE_DEN, dx, dz) - 0.12

    # Deepened recessed dark-grey/charcoal rock cavity so sleeping fox tucks safely inside
    add_box(
        fg, (dx - 1.58, dy + 0.50, dz), (0.36, 0.58, 0.96), COL_DEN_CHARCOAL,
        emissive=False, rim=0.01, bias=0.01,
    )
    add_box(
        fg, (dx - 0.86, dy + 0.48, dz - 0.90), (0.86, 0.56, 0.18), COL_DEN_INTERIOR,
        rot=rot_y(0.14), rim=0.03, bias=0.02,
    )
    add_box(
        fg, (dx - 0.86, dy + 0.48, dz + 0.90), (0.86, 0.56, 0.18), COL_DEN_INTERIOR,
        rot=rot_y(-0.14), rim=0.03, bias=0.02,
    )
    add_box(
        fg, (dx - 0.78, dy + 0.98, dz), (0.92, 0.16, 1.00), COL_DEN_INTERIOR,
        rot=rot_z(-0.08), rim=0.03, bias=0.02,
    )

    # Overlapping irregular basalt rim boulders framing the burrow mouth
    rim_rocks = (
        (dx - 1.78, dy + 0.78, dz, 0.96, 1.00, 1.48),
        (dx - 0.36, dy + 0.52, dz - 1.34, 0.96, 0.74, 0.62),
        (dx - 0.36, dy + 0.52, dz + 1.34, 0.96, 0.74, 0.62),
        (dx - 0.24, dy + 1.30, dz - 0.42, 1.12, 0.42, 0.92),
        (dx - 0.20, dy + 1.28, dz + 0.45, 1.08, 0.40, 0.90),
        (dx + 0.25, dy + 0.30, dz - 1.18, 0.48, 0.36, 0.42),
        (dx + 0.25, dy + 0.30, dz + 1.18, 0.48, 0.36, 0.42),
    )
    for rx_c, ry_c, rz_c, rrx, rry, rrz in rim_rocks:
        add_rock_boulder(fg, (rx_c, ry_c, rz_c), (rrx, rry, rrz), rng, snow_cap=True)

    # Packed snow berm / apron framing the front lip and sides of the den
    for sx, sz, srx, sry, srz in (
        (dx + 0.42, dz - 1.38, 0.82, 0.26, 0.68),
        (dx + 0.42, dz + 1.38, 0.82, 0.26, 0.68),
        (dx + 0.68, dz - 0.95, 0.65, 0.18, 0.48),
        (dx + 0.68, dz + 0.95, 0.65, 0.18, 0.48),
    ):
        sy = terrain_height(ZONE_DEN, sx, sz) + sry * 0.25
        add_ellipsoid(
            fg, (sx, sy, sz), (srx, sry, srz), tuple(int(c) for c in COL_SNOW_CREST),
            rings=2, sides=7, rim=0.18, bias=0.03,
        )

    # Small basalt scree rocks & pebbles fanning out from the burrow threshold
    for _ in range(18):
        ang = float(rng.uniform(-0.95, 0.95))
        dist = float(rng.uniform(0.95, 2.85))
        px = dx + math.cos(ang) * dist
        pz = dz + math.sin(ang) * dist
        # Keep the center fox walking lane slightly clear of big stones
        if abs(pz - dz) < 0.42 and px < dx + 1.4:
            continue
        pr = float(rng.uniform(0.08, 0.20))
        py = terrain_height(ZONE_DEN, px, pz) + pr * 0.22
        add_rock_boulder(
            fg, (px, py, pz), (pr * 1.15, pr * 0.68, pr * 0.95), rng, snow_cap=False, rim=0.16
        )

    # Subtle rock-ledge stepping shelves along the hillside beside the den
    for lx, lz, lrx, lry, lrz in (
        (dx - 0.6, dz - 2.6, 1.15, 0.34, 0.72),
        (dx - 1.5, dz - 3.8, 1.30, 0.40, 0.85),
        (dx - 0.5, dz + 2.8, 1.10, 0.32, 0.74),
        (dx - 1.6, dz + 4.0, 1.25, 0.38, 0.82),
    ):
        ly = terrain_height(ZONE_DEN, lx, lz) + lry * 0.15
        add_rock_boulder(fg, (lx, ly, lz), (lrx, lry, lrz), rng, snow_cap=True, lichen=True)

    # Clusters of dry wind-bent Arctic sedge tucked near leeward edges of rocks
    sedge_anchors = (
        (dx + 0.78, dz - 1.25), (dx + 0.88, dz - 0.95), (dx + 0.80, dz + 1.25),
        (dx + 0.92, dz + 0.95), (dx + 0.35, dz - 2.15), (dx + 0.45, dz + 2.25),
        (dx + 1.55, dz - 1.85), (dx + 1.65, dz + 1.95), (2.45, -2.1), (2.25, 4.9),
    )
    for gx, gz in sedge_anchors:
        _add_sedge_cluster(fg, ZONE_DEN, gx, gz, rng, blades=4)

    return bg, fg


def _water_height_at(x: float, z: float, t: float, beat_1x: float, bass_rms: float) -> float:
    swell = 0.025 + 0.035 * bass_rms
    tide_y = -0.18 + swell * math.sin(beat_1x * math.pi * 0.5)
    return tide_y + swell * 0.55 * math.sin(z * 0.40 + t * 1.0) * math.cos(x * 0.25 - t * 0.6)


def build_fjord_water_mesh(  # pylint: disable=too-many-locals
    t: float, beat_1x: float, bass_rms: float
) -> Mesh3D:
    """Layer 3: Extended water plane hidden behind bay headlands with horizon-fog blend."""
    mesh = Mesh3D()
    nx, nz = 14, 20
    xs = np.linspace(2.65, 48.0, nx)
    zs = np.linspace(-42.0, 48.0, nz)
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
    cols: list[np.ndarray] = []
    c_mid = np.array(COL_FJORD_MID, dtype=np.float32)
    c_deep = np.array(COL_FJORD_DEEP, dtype=np.float32)
    c_mist = np.array([112.0, 138.0, 162.0], dtype=np.float32)  # #708aa2 horizon mist
    for ix in range(nx - 1):
        for iz in range(nz - 1):
            v00 = ix * nz + iz
            v10 = (ix + 1) * nz + iz
            v01 = ix * nz + (iz + 1)
            v11 = (ix + 1) * nz + (iz + 1)
            mx = 0.5 * (float(xs[ix]) + float(xs[ix + 1]))
            mz = 0.5 * (float(zs[iz]) + float(zs[iz + 1]))
            dist_r = math.hypot(max(0.0, mx - 4.0), mz * 0.42)
            mist_f = _clamp((dist_r - 13.0) / 24.0, 0.0, 0.88)
            base_c = c_mid if (ix + iz) % 2 == 0 else c_deep
            col = base_c * (1.0 - mist_f) + c_mist * mist_f
            faces.append([v00, v01, v11])
            faces.append([v00, v11, v10])
            cols.append(col)
            cols.append(col)
    mesh.add_triangles(
        v_flat, np.array(faces, dtype=np.int32), np.array(cols, dtype=np.float32), rim=0.18
    )
    return mesh


def build_drift_ice_mesh(  # pylint: disable=too-many-locals
    t: float, beat_1x: float, bass_rms: float
) -> Mesh3D:
    """Layer 4: Irregular polygonal drift-ice floes drawn strictly AFTER water."""
    mesh = Mesh3D()
    # (x, z, radius_x, radius_z, phase_rad, n_verts, seed)
    floe_specs = (
        (5.2, -8.1, 1.28, 0.96, 0.35, 7, 15701),
        (7.9, -1.4, 1.62, 1.18, 1.25, 8, 15702),
        (4.6, 4.7, 1.08, 0.82, 2.15, 6, 15703),
        (9.1, 8.5, 1.76, 1.28, 3.05, 9, 15704),
        (6.2, 14.1, 1.22, 0.94, 3.95, 7, 15705),
        (12.4, 1.6, 1.92, 1.38, 4.75, 8, 15706),
        (5.8, -4.4, 0.84, 0.68, 5.40, 6, 15707),
    )
    for fx, fz, rx, rz, ph, n_verts, seed in floe_specs:
        rng = np.random.default_rng(seed)
        drift_z = fz + 0.34 * math.sin(t * 0.14 + ph)
        wy = _water_height_at(fx, drift_z, t, beat_1x, bass_rms)
        tilt = 0.025 * math.sin(t * 0.85 + ph)
        rot = rot_y(ph * 1.15) @ rot_x(tilt)
        # Beveled pale-ice top (#cde0f0-#e2eef7) + darker icy-blue skirt (#4f7699) tucked in water
        top_c = (
            int(rng.integers(205, 227)),
            int(rng.integers(224, 239)),
            int(rng.integers(240, 248)),
        )
        add_polygonal_floe(
            mesh, (fx, wy + 0.05, drift_z), rx, rz, top_h=0.12, skirt_h=0.22,
            n_verts=n_verts, rng=rng, rot=rot, top_col=top_c, skirt_col=COL_ICE_SKIRT,
            rim=0.32, bias=0.08,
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
# Foot-Locked Gait & Higher-Detail Anatomical Arctic Fox Rig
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
    gait_cycle: float
    gait_mode: str
    speed_mps: float
    stride_hz: float
    sit_amt: float
    curl_amt: float
    duck_amt: float
    pounce_stretch: float
    tail_sway: float
    nose_plunge: float
    scene_id: str
    spine_curve: float = 0.0
    wake_head_lift: float = 0.0
    yaw_rate: float = 0.0


def compute_foot_target(  # pylint: disable=too-many-arguments,too-many-positional-arguments,too-many-locals
    zone: str,
    root_pos: np.ndarray,
    yaw: float,
    local_rest_xz: tuple[float, float],
    leg_phase: float,
    *,
    speed_mps: float,
    stride_hz: float,
    yaw_rate: float = 0.0,
) -> tuple[np.ndarray, bool]:
    """Compute world-space paw target (x, y, z) and is_stance flag.

    Supports both forward walking/trotting and tangential in-place pivot/side-stepping
    driven by angular velocity (`yaw_rate`).
    """
    root_rot = rot_y(yaw)
    rx, rz = local_rest_xz
    rest_world = root_pos + root_rot @ np.array([rx, 0.0, rz], dtype=np.float32)

    fwd = np.array([math.sin(yaw), 0.0, math.cos(yaw)], dtype=np.float32)
    # Tangential ground velocity of paw (rx, rz) under rotation around +Y: d/dt(rot_y @ [rx,0,rz])
    v_lin = fwd * speed_mps
    v_rot = yaw_rate * (root_rot @ np.array([rz, 0.0, -rx], dtype=np.float32))
    v_paw = v_lin + v_rot
    paw_spd = float(math.hypot(float(v_paw[0]), float(v_paw[2])))

    if paw_spd < 0.04 or stride_hz < 0.05:
        gy = surface_height(zone, float(rest_world[0]), float(rest_world[2]))
        return np.array([rest_world[0], gy + 0.012, rest_world[2]], dtype=np.float32), True

    step_dir = np.array(
        [float(v_paw[0]) / paw_spd, 0.0, float(v_paw[2]) / paw_spd], dtype=np.float32
    )
    rot_spd = float(math.hypot(float(v_rot[0]), float(v_rot[2])))
    pivot_ratio = _clamp(rot_spd / (paw_spd + 1e-4), 0.0, 1.0)

    u = leg_phase % 1.0
    max_travel = _lerp(0.38, 0.16, pivot_ratio)
    stance_travel = min(max_travel, paw_spd * (STANCE_RATIO / stride_hz))

    if u < STANCE_RATIO:
        su = u / STANCE_RATIO
        rel_step = (0.5 - su) * stance_travel
        p_xz = rest_world + step_dir * rel_step
        gy = surface_height(zone, float(p_xz[0]), float(p_xz[2]))
        return np.array([p_xz[0], gy + 0.012, p_xz[2]], dtype=np.float32), True

    sw = (u - STANCE_RATIO) / (1.0 - STANCE_RATIO)
    rel_step = _lerp(-0.5 * stance_travel, 0.5 * stance_travel, ease_in_out_cubic(sw))
    p_xz = rest_world + step_dir * rel_step
    gy = surface_height(zone, float(p_xz[0]), float(p_xz[2]))
    lift_amp = _lerp(0.11, 0.050, pivot_ratio)
    lift = lift_amp * 0.5 * (1.0 - math.cos(sw * math.tau))
    return np.array([p_xz[0], gy + 0.012 + lift, p_xz[2]], dtype=np.float32), False


def build_arctic_fox_mesh(  # pylint: disable=too-many-locals,too-many-branches,too-many-statements
    pose: FoxPose,
) -> Mesh3D:
    """Build higher-poly anatomical Arctic Fox (8-ring torso, 3-seg limbs, 7-seg bushy tail)."""
    mesh = Mesh3D()
    curl = _clamp(pose.curl_amt, 0.0, 1.0)
    curl_e = ease_in_out_cubic(curl)
    # Couple lateral turn bend directly to signed yaw_rate (peak ~45-55 deg C-curve at turn)
    turn_bend = _clamp(pose.yaw_rate * 0.48, -0.68, 0.68) * (1.0 - curl_e)
    base_curve = max(curl_e, _clamp(pose.spine_curve, 0.0, 1.0))
    spine_bend = max(base_curve, turn_bend) if turn_bend >= 0.0 else (
        turn_bend if base_curve < 0.05 else base_curve
    )
    wake_lift = _clamp(pose.wake_head_lift, 0.0, 1.0)
    head_tuck = curl_e * (1.0 - wake_lift)
    duck = _clamp(pose.duck_amt, 0.0, 1.0) * (1.0 - curl_e) if pose.zone == ZONE_DEN else 0.0
    sit = _clamp(pose.sit_amt, 0.0, 1.0) * (1.0 - curl_e) * (1.0 - duck)
    is_moving = (
        pose.gait_mode in ("walk", "trot")
        and (pose.speed_mps >= 0.05 or abs(pose.yaw_rate) >= 0.12)
    )

    root_pos = pose.pos.astype(np.float32)
    root_rot = rot_y(pose.yaw)

    if pose.gait_mode == "walk":
        leg_offsets = {"FL": 0.00, "HR": 0.08, "FR": 0.50, "HL": 0.58}
    else:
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
            pose.zone, root_pos, pose.yaw, rest_xz, pose.gait_cycle + leg_offsets[leg_id],
            speed_mps=pose.speed_mps if is_moving else 0.0,
            stride_hz=pose.stride_hz,
            yaw_rate=pose.yaw_rate if is_moving else 0.0,
        )
        feet[leg_id] = ft

    center_gy = surface_height(pose.zone, float(root_pos[0]), float(root_pos[2]))
    is_airborne = pose.pounce_stretch > 0.15 or (float(root_pos[1]) > center_gy + 0.18)
    gait_bob = 0.022 * math.sin(pose.gait_cycle * math.tau * 2.0) if is_moving else 0.0
    if is_airborne:
        coupled_torso_y = float(root_pos[1]) + HIP_HEIGHT
    else:
        # Smooth crouch_drop from standing/ducked height down to den floor belly clearance
        stand_h = HIP_HEIGHT - 0.12 * _clamp(pose.duck_amt, 0.0, 1.0)
        coupled_torso_y = (
            center_gy + _lerp(stand_h, 0.175, curl_e) + gait_bob * (1.0 - curl_e)
            + 0.06 * sit - 0.14 * pose.nose_plunge
        )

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
        pose.body_pitch + slope_pitch * (1.0 - curl_e) + forward_lean * (1.0 - curl_e)
        - 0.38 * sit + 0.10 * curl_e + 0.15 * duck
    )
    torso_rot = root_rot @ rot_x(torso_pitch)
    torso_c = np.array([root_pos[0], coupled_torso_y, root_pos[2]], dtype=np.float32)

    # 1) Sculpted 8-ring anatomical lofted torso bending continuously along spine_bend
    breath = 1.0 + 0.042 * curl_e * math.sin(pose.tail_sway * 1.6)
    bl = 0.46 * (1.0 - 0.10 * curl_e) * (1.0 + 0.12 * pose.pounce_stretch)

    def _w_spine(local_p: tuple[float, float, float]) -> np.ndarray:
        """Transform a torso-local point (x, y, z) through the continuous C-curved spine."""
        sx, sz, s_yaw = _spine_offset_and_yaw(local_p[2], bl, spine_bend)
        r_seg = torso_rot @ rot_y(s_yaw)
        seg_c = torso_c + (torso_rot @ np.array([sx, local_p[1], sz], dtype=np.float32))
        return seg_c + (r_seg @ np.array([local_p[0], 0.0, 0.0], dtype=np.float32))

    torso_rings = [
        (-bl * 0.96, -0.02, 0.085, 0.080),              # Tail root / rump
        (-bl * 0.68, -0.01, 0.155, 0.145),              # Rounded haunches / pelvis
        (-bl * 0.36, 0.00, 0.132, 0.126),               # Tapered waist
        (-bl * 0.05, 0.005, 0.152 * breath, 0.148 * breath),  # Mid ribcage
        (bl * 0.28, 0.01, 0.172 * breath, 0.165 * breath),    # Full chest
        (bl * 0.58, 0.02, 0.168, 0.162),                # Winter chest ruff
        (bl * 0.80, 0.04, 0.135, 0.130),                # Front shoulder taper
        (bl * 0.96, 0.06, 0.095, 0.092),                # Neck collar
    ]
    torso_cols = [
        COL_FOX_WHITE, COL_FOX_WHITE, COL_FOX_WHITE, COL_FOX_WHITE,
        COL_FOX_CREAM, COL_FOX_CREAM, COL_FOX_WHITE,
    ]
    add_lofted_tube(
        mesh, torso_rings, torso_c, torso_rot, torso_cols,
        sides=10, rim=0.32, spine_bend=spine_bend, spine_bl=bl,
    )

    # 2) Sculpted head anchored to curved front spine with turn lead (~18-24 deg) & head_tuck
    _, _, front_yaw = _spine_offset_and_yaw(bl * 0.96, bl, spine_bend)
    head_turn_lead = 0.42 * turn_bend
    head_duck_offset = 0.14 * duck
    head_rot = (
        torso_rot
        @ rot_y(
            front_yaw + head_turn_lead + pose.head_yaw
            + 0.82 * head_tuck - 0.30 * curl_e * wake_lift
        )
        @ rot_x(pose.head_pitch + 0.34 * head_tuck + 0.20 * duck - 0.12 * curl_e * wake_lift)
        @ rot_z(pose.head_roll)
    )
    neck_base = _w_spine((0.0, 0.08 - 0.05 * duck - 0.03 * head_tuck, bl * 0.78))
    head_c = _w_spine(
        (
            0.04 * head_tuck,
            0.20 - 0.12 * head_tuck - 0.04 * curl_e * wake_lift - head_duck_offset,
            bl * 1.02 + 0.05 * duck - 0.05 * head_tuck,
        )
    )
    add_tapered_limb(mesh, neck_base, head_c, 0.112, 0.096, COL_FOX_CREAM, sides=8, bias=0.03)
    # Cranium
    add_ellipsoid(
        mesh, head_c, (0.122, 0.106, 0.132), COL_FOX_WHITE,
        rot=head_rot, rings=4, sides=10, rim=0.34, bias=0.04,
    )
    # Fuller cheek / jaw ruff facets + subtle brow ridge
    for side in (-1.0, 1.0):
        cheek_p = head_c + head_rot @ np.array([side * 0.072, -0.025, 0.025], dtype=np.float32)
        add_ellipsoid(
            mesh, cheek_p, (0.068, 0.056, 0.072), COL_FOX_CREAM,
            rot=head_rot, rings=2, sides=6, rim=0.28, bias=0.04,
        )
    brow_p = head_c + head_rot @ np.array([0.0, 0.048, 0.078], dtype=np.float32)
    add_ellipsoid(
        mesh, brow_p, (0.082, 0.032, 0.048), COL_FOX_WHITE,
        rot=head_rot, rings=2, sides=6, rim=0.30, bias=0.04,
    )

    # Multi-ring tapered muzzle + smaller sculpted dark nose tip
    m0 = head_c + head_rot @ np.array([0.0, -0.015, 0.082], dtype=np.float32)
    m1 = head_c + head_rot @ np.array([0.0, -0.026, 0.165], dtype=np.float32)
    m2 = head_c + head_rot @ np.array([0.0, -0.036, 0.248], dtype=np.float32)
    add_tapered_limb(mesh, m0, m1, 0.068, 0.044, COL_FOX_WHITE, sides=8, bias=0.05)
    add_tapered_limb(mesh, m1, m2, 0.044, 0.020, COL_FOX_WHITE, sides=8, bias=0.05)
    add_ellipsoid(
        mesh, m2, (0.020, 0.016, 0.020), COL_FOX_NOSE,
        rot=head_rot, rings=2, sides=6, rim=0.08, bias=0.06,
    )

    # Dark eyes (close gently when head is tucked in sleep, open cleanly on wake)
    for side in (-1.0, 1.0):
        eye_p = head_c + head_rot @ np.array([side * 0.070, 0.028, 0.086], dtype=np.float32)
        add_ellipsoid(
            mesh, eye_p, (0.017, 0.017 * (1.0 - 0.65 * head_tuck) + 0.005, 0.017), COL_FOX_EYE,
            rot=head_rot, rings=2, sides=6, rim=0.05, bias=0.06,
        )

    # 3-faceted pointed ears with recessed inner-ear planes
    for side in (-1.0, 1.0):
        ear_base = head_c + head_rot @ np.array([side * 0.072, 0.082, -0.015], dtype=np.float32)
        tw = 0.20 * pose.ear_twitch * side * (1.0 - 0.8 * head_tuck)
        ear_y = 0.218 - 0.06 * duck
        ear_z = 0.014 - 0.05 * duck
        ear_mid = head_c + head_rot @ (
            rot_z(tw * 0.5) @ np.array([side * 0.092, ear_y * 0.68, ear_z * 0.5], dtype=np.float32)
        )
        ear_tip = head_c + head_rot @ (
            rot_z(tw) @ np.array([side * 0.105, ear_y, ear_z], dtype=np.float32)
        )
        add_tapered_limb(mesh, ear_base, ear_mid, 0.050, 0.032, COL_FOX_WHITE, sides=5, bias=0.05)
        add_tapered_limb(mesh, ear_mid, ear_tip, 0.032, 0.008, COL_FOX_WHITE, sides=5, bias=0.05)
        in_base = head_c + head_rot @ np.array([side * 0.070, 0.088, 0.008], dtype=np.float32)
        in_tip = head_c + head_rot @ (
            rot_z(tw) @ np.array([side * 0.098, ear_y - 0.025, ear_z + 0.010], dtype=np.float32)
        )
        add_tapered_limb(mesh, in_base, in_tip, 0.028, 0.005, COL_FOX_EAR_IN, sides=3, bias=0.06)

    # 3) Articulated 3-segment legs with continuous sequential folding (zero teleporting)
    leg_fold_windows = {
        "FL": (0.05, 0.78),
        "FR": (0.14, 0.86),
        "HL": (0.10, 0.82),
        "HR": (0.20, 0.92),
    }
    for side, f_key, h_key in ((1.0, "FL", "HL"), (-1.0, "FR", "HR")):
        # Front leg: shoulder -> elbow -> wrist -> paw
        sh = _w_spine((side * 0.108, -0.06, bl * 0.54))
        if pose.pounce_stretch > 0.15:
            elbow = _w_spine((side * 0.095, -0.14, bl * 0.80))
            wrist = _w_spine((side * 0.088, -0.17, bl * 1.04))
            paw = _w_spine((side * 0.085, -0.19, bl * 1.16))
        else:
            f_lo, f_hi = leg_fold_windows[f_key]
            f_fold = _smoothstep(f_lo, f_hi, curl)
            paw_st = feet[f_key]
            elbow_st = 0.52 * sh + 0.48 * paw_st + root_rot @ np.array(
                [0.0, 0.03 - 0.03 * duck, -0.05 - 0.03 * duck], dtype=np.float32
            )
            wrist_st = 0.22 * elbow_st + 0.78 * paw_st + root_rot @ np.array(
                [0.0, 0.02, -0.01], dtype=np.float32
            )
            paw_fd = _w_spine((side * 0.10, -0.13, bl * 0.62))
            paw_fd = np.array(
                [paw_fd[0], max(center_gy + 0.02, float(paw_fd[1])), paw_fd[2]], dtype=np.float32
            )
            elbow_fd = 0.50 * sh + 0.50 * paw_fd + np.array([0.0, 0.02, 0.0], dtype=np.float32)
            wrist_fd = 0.35 * elbow_fd + 0.65 * paw_fd
            paw = (1.0 - f_fold) * paw_st + f_fold * paw_fd
            elbow = (1.0 - f_fold) * elbow_st + f_fold * elbow_fd
            wrist = (1.0 - f_fold) * wrist_st + f_fold * wrist_fd
        add_tapered_limb(mesh, sh, elbow, 0.048, 0.035, COL_FOX_CREAM, sides=6, bias=0.02)
        add_ellipsoid(
            mesh, elbow, (0.034, 0.034, 0.034), COL_FOX_CREAM, rings=2, sides=6, bias=0.02
        )
        add_tapered_limb(mesh, elbow, wrist, 0.033, 0.024, COL_FOX_WHITE, sides=6, bias=0.03)
        add_tapered_limb(mesh, wrist, paw, 0.024, 0.022, COL_FOX_PAW, sides=6, bias=0.03)
        add_ellipsoid(
            mesh, paw, (0.028, 0.018, 0.036), COL_FOX_PAW,
            rot=root_rot, rings=2, sides=6, bias=0.03,
        )

        # Hind leg: hip/thigh -> knee/hock -> ankle -> paw
        hip = _w_spine((side * 0.118, -0.05, -bl * 0.56))
        if pose.pounce_stretch > 0.15:
            hock = _w_spine((side * 0.11, -0.14, -bl * 0.94))
            ankle = _w_spine((side * 0.10, -0.17, -bl * 1.18))
            paw_h = _w_spine((side * 0.10, -0.19, -bl * 1.30))
        else:
            h_lo, h_hi = leg_fold_windows[h_key]
            h_fold = max(_smoothstep(h_lo, h_hi, curl), sit)
            paw_hs = feet[h_key]
            hock_hs = 0.50 * hip + 0.50 * paw_hs + root_rot @ np.array(
                [0.0, 0.03 - 0.03 * duck, -0.07 - 0.03 * duck], dtype=np.float32
            )
            ankle_hs = 0.24 * hock_hs + 0.76 * paw_hs + root_rot @ np.array(
                [0.0, 0.02, -0.02], dtype=np.float32
            )
            paw_hf = _w_spine((side * 0.13, -0.13, -bl * 0.28))
            paw_hf = np.array(
                [paw_hf[0], max(center_gy + 0.02, float(paw_hf[1])), paw_hf[2]], dtype=np.float32
            )
            hock_hf = _w_spine((side * 0.14, -0.06, -bl * 0.74))
            ankle_hf = 0.35 * hock_hf + 0.65 * paw_hf
            paw_h = (1.0 - h_fold) * paw_hs + h_fold * paw_hf
            hock = (1.0 - h_fold) * hock_hs + h_fold * hock_hf
            ankle = (1.0 - h_fold) * ankle_hs + h_fold * ankle_hf
        add_tapered_limb(mesh, hip, hock, 0.056, 0.038, COL_FOX_CREAM, sides=6, bias=0.02)
        add_ellipsoid(mesh, hock, (0.036, 0.036, 0.036), COL_FOX_CREAM, rings=2, sides=6, bias=0.02)
        add_tapered_limb(mesh, hock, ankle, 0.036, 0.025, COL_FOX_WHITE, sides=6, bias=0.03)
        add_tapered_limb(mesh, ankle, paw_h, 0.025, 0.023, COL_FOX_PAW, sides=6, bias=0.03)
        add_ellipsoid(
            mesh, paw_h, (0.028, 0.018, 0.038), COL_FOX_PAW,
            rot=root_rot, rings=2, sides=6, bias=0.03,
        )

    # 4) Continuous 7-segment bushy tail sweeping smoothly from trailing to curled wrap
    tail_base = _w_spine((0.0, 0.02 - 0.04 * duck, -bl * 0.92))
    _, _, back_yaw = _spine_offset_and_yaw(-bl * 0.92, bl, spine_bend)
    tail_pts = [tail_base]
    n_seg = 7
    seg_len = 0.68 / float(n_seg)
    cur_pt = tail_base.copy()
    for i in range(1, n_seg + 1):
        u = i / float(n_seg)
        sway_ang = 0.30 * math.sin(u * 2.6 + pose.tail_sway) * (1.0 - curl_e)
        # Sweep smoothly around the turn arc (lagging behind hips) and into the sleep wrap
        turn_tail_sweep = 1.15 * turn_bend * (u ** 0.85)
        wrap_ang = (0.40 * spine_bend + 2.85 * curl_e) * (u ** 0.92) + turn_tail_sweep
        seg_yaw = back_yaw - wrap_ang + sway_ang
        dy_seg = (
            (
                0.032 * math.cos(u * math.pi) * (1.0 - 0.85 * duck)
                - 0.014 * duck
                + 0.055 * pose.nose_plunge
            )
            * (1.0 - curl_e)
            + (-0.012 * (1.0 - u) + 0.008 * math.sin(u * math.pi)) * curl_e
        )
        step_local = rot_y(seg_yaw) @ np.array([0.0, dy_seg, -seg_len], dtype=np.float32)
        cur_pt = cur_pt + (torso_rot @ step_local)
        if curl_e > 0.01:
            floor_y = center_gy + 0.065
            cur_pt = np.array(
                [cur_pt[0], max(floor_y, float(cur_pt[1])), cur_pt[2]], dtype=np.float32
            )
        tail_pts.append(cur_pt)

    radii_t = (0.068, 0.098, 0.120, 0.124, 0.110, 0.084, 0.052, 0.018)
    for i in range(n_seg):
        col_t = (
            COL_FOX_WHITE
            if i < n_seg - 2
            else (COL_FOX_SHADE if i == n_seg - 2 else COL_FOX_WHITE)
        )
        add_tapered_limb(
            mesh, tail_pts[i], tail_pts[i + 1], radii_t[i], radii_t[i + 1],
            col_t, sides=8, bias=0.03,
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

    # 1) Intro (0-16, Zone B — Tundra): High establishing pan; fox stands on snowy crest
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
        walk_spd = 0.72
        stride_hz = 1.35
        bar_sec = (4.0 * 60.0) / 140.0
        if 22.0 <= bar_f < 24.0:
            pause_u = (bar_f - 22.0) / 2.0
            walk_time = 6.0 * bar_sec
            spd_now, gait_m = 0.0, "stand"
            sniff = math.sin(pause_u * math.pi)
        elif bar_f < 22.0:
            walk_time = (bar_f - 16.0) * bar_sec
            spd_now, gait_m, sniff = walk_spd, "walk", 0.0
        else:
            walk_time = (bar_f - 18.0) * bar_sec
            spd_now, gait_m, sniff = walk_spd, "walk", 0.0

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

    # 3) Pre-Drop (32-40, Zone B — Tundra): Stalk/listen freeze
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

    # 4) Drop A (40-56, Zone B — Tundra): Rock-free snow-dive pounce + directional powder burst
    if scene == "drop_a_pounce":
        cyc = (bar_f - 40.0) % 4.0
        cut_wide = (int((bar_f - 40.0) // 4.0) % 2) == 1
        fx0, fz0 = SNOW_DIVE_ZONES[0]
        fx1, fz1 = SNOW_DIVE_ZONES[1]
        if cyc < 0.45:
            lu = cyc / 0.45
            fx, fz = _lerp(fx0, fx1, lu), _lerp(fz0, fz1, lu)
            fy = surface_height(zone, fx, fz) + 1.80 * math.sin(lu * math.pi)
            pitch, stretch, plunge = _lerp(-0.88, 1.20, lu), math.sin(lu * math.pi), 0.0
        elif cyc < 1.65:
            pu = (cyc - 0.45) / 1.20
            fx, fz = fx1, fz1
            fy = surface_height(zone, fx, fz)
            pitch, stretch, plunge = 1.15 * (1.0 - 0.25 * pu), 0.0, 1.0 - 0.20 * pu
            if cyc < 1.10:
                puff = 1.0 - (cyc - 0.45) / 0.65
                powder_burst = _clamp(puff * (0.75 + 0.55 * drums_rms), 0.0, 1.25)
        else:
            ru = (cyc - 1.65) / 2.35
            fx, fz = fx1, fz1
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

    # 5) Breakdown (56-72, Zone C — Den): 4-stage continuous approach -> circle turn -> curl -> rest
    if scene == "breakdown_den":
        den_x, den_z = -2.0, 1.5
        arc_cx, arc_cz, arc_r = den_x - 0.64, den_z - 0.14, 0.24
        arc_end_phi = 0.92 * math.pi
        sleep_x = arc_cx - arc_r * math.sin(arc_end_phi)
        sleep_z = arc_cz - arc_r * math.cos(arc_end_phi)
        bar_sec = (4.0 * 60.0) / 140.0
        rel_bar = bar_f - 56.0
        local_t = rel_bar * bar_sec
        if rel_bar < 2.8:
            # Stage 1: Approach & duck walk straight into sheltered cavity (anticipation at end)
            t_w = rel_bar / 2.8
            fx = _lerp(den_x + 3.80, arc_cx, t_w)
            fz = arc_cz - arc_r
            fy = surface_height(zone, fx, fz) + (0.02 if fx < den_x + 0.5 else 0.0)
            yaw = -math.pi * 0.50
            duck = _smoothstep(0.42, 0.86, t_w) * 0.88
            # Smooth lead-in anticipation right before the turn starts
            lead_in = _smoothstep(0.84, 1.0, t_w)
            curl, spine_c, gait_m = 0.0, 0.22 * lead_in, "walk"
            spd_now = _lerp(0.72, 0.20, lead_in)
            y_rate = 0.35 * lead_in
            s_hz = 1.40
        elif rel_bar < 4.6:
            # Stage 2: Tight pivot turn w/ strong lateral C-bend & tangential side-stepping paws
            ut = (rel_bar - 2.8) / 1.8
            turn_dur_s = 1.8 * bar_sec
            phi = ease_in_out_cubic(ut) * arc_end_phi
            fx = arc_cx - arc_r * math.sin(phi)
            fz = arc_cz - arc_r * math.cos(phi)
            fy = terrain_height(zone, fx, fz) + 0.02
            yaw = math.atan2(-math.cos(phi), math.sin(phi))
            duck = 0.88
            curl = 0.0
            # Analytical angular velocity of cubic ease-in-out turn (peaks ~1.40 rad/s at mid-turn)
            raw_yr = (arc_end_phi / turn_dur_s) * (6.0 * ut * (1.0 - ut))
            y_rate = max(raw_yr, 0.35 * (1.0 - _smoothstep(0.0, 0.25, ut)))
            # Smoothly hold C-curve from peak turn (~0.62) into Stage 3 handoff (0.48)
            spine_c = max(0.62 * _clamp(y_rate / 1.20, 0.0, 1.0), 0.48 * _smoothstep(0.30, 1.0, ut))
            gait_m = "walk"
            spd_now = 0.08 * (1.0 - _smoothstep(0.75, 1.0, ut))
            s_hz = 1.65
        elif rel_bar < 6.4:
            # Stage 3: Settle & curl down continuously (0.0 -> 1.0 over 1.8 bars)
            cu = (rel_bar - 4.6) / 1.8
            fx, fz = sleep_x, sleep_z
            fy = terrain_height(zone, fx, fz) + 0.02
            yaw = math.atan2(-math.cos(arc_end_phi), math.sin(arc_end_phi))
            curl = ease_in_out_cubic(cu)
            spine_c = _lerp(0.48, 1.0, curl)
            duck = 0.88 * (1.0 - curl)
            gait_m, spd_now, y_rate, s_hz = "stand", 0.0, 0.0, 1.40
        else:
            # Stage 4: Deep curled resting sleep w/ slow breathing heave
            fx, fz = sleep_x, sleep_z
            fy = terrain_height(zone, fx, fz) + 0.02
            yaw = math.atan2(-math.cos(arc_end_phi), math.sin(arc_end_phi))
            duck, curl, spine_c, gait_m = 0.0, 1.0, 1.0, "stand"
            spd_now, y_rate, s_hz = 0.0, 0.0, 1.40

        pose = FoxPose(
            zone=zone, pos=np.array([fx, fy, fz], dtype=np.float32), yaw=yaw,
            body_pitch=0.0, head_yaw=0.0, head_pitch=0.0, head_roll=0.0,
            ear_twitch=ear_tw * 0.15, gait_cycle=local_t * s_hz, gait_mode=gait_m,
            speed_mps=spd_now, stride_hz=s_hz, sit_amt=0.0, curl_amt=curl, duck_amt=duck,
            pounce_stretch=0.0, tail_sway=t * 0.85, nose_plunge=0.0, scene_id=scene,
            spine_curve=spine_c, wake_head_lift=0.0, yaw_rate=y_rate,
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

    # 6) Build (72-80, Zone C — Den): Wake head-lift -> smooth uncurl -> stepping pivot -> exit
    if scene == "build_emerging":
        den_x, den_z = -2.0, 1.5
        arc_cx, arc_cz, arc_r = den_x - 0.64, den_z - 0.14, 0.24
        arc_end_phi = 0.92 * math.pi
        sleep_x = arc_cx - arc_r * math.sin(arc_end_phi)
        sleep_z = arc_cz - arc_r * math.cos(arc_end_phi)
        sleep_yaw = math.atan2(-math.cos(arc_end_phi), math.sin(arc_end_phi))
        bar_sec = (4.0 * 60.0) / 140.0
        rel_bar = bar_f - 72.0
        local_t = rel_bar * bar_sec
        y_rate_ex = 0.0
        if rel_bar < 0.9:
            # Stage 1: Wake & smooth head lift while still curled
            wu = rel_bar / 0.9
            fx, fz = sleep_x, sleep_z
            fy = terrain_height(zone, fx, fz) + 0.02
            yaw = sleep_yaw
            curl, spine_c, duck = 1.0, 1.0, 0.0
            wake_hl = ease_in_out_cubic(wu)
            gait_m, spd_now = "stand", 0.0
            head_yaw = 0.16 * wake_hl
            head_lift = -0.10 * wake_hl
        elif rel_bar < 2.3:
            # Stage 2: Smooth uncurl & rise to ducked height (1.4 bars, head stays lifted)
            uu = (rel_bar - 0.9) / 1.4
            fx, fz = sleep_x, sleep_z
            fy = terrain_height(zone, fx, fz) + 0.02
            yaw = sleep_yaw
            curl = 1.0 - ease_in_out_cubic(uu)
            spine_c = curl
            duck = 0.88 * _smoothstep(0.10, 0.90, uu)
            wake_hl = 1.0
            gait_m, spd_now = "stand", 0.0
            head_yaw = _lerp(0.16, 0.08, uu)
            head_lift = _lerp(-0.10, 0.0, uu)
        elif rel_bar < 5.8:
            # Stage 3: Stepping pivot into mouth alignment + ducked exit walk under overhang
            ew = (rel_bar - 2.3) / 3.5
            fx = _lerp(sleep_x, den_x + 4.10, ew)
            fz = _lerp(sleep_z, den_z, _smoothstep(0.0, 0.35, ew))
            fy = surface_height(zone, fx, fz) + (0.02 if fx < den_x + 0.5 else 0.0)
            yaw = _lerp(sleep_yaw, math.pi * 0.50, _smoothstep(0.0, 0.28, ew))
            piv_u = _clamp(ew / 0.28, 0.0, 1.0)
            y_rate_ex = ((math.pi * 0.50 - sleep_yaw) / (0.28 * 3.5 * bar_sec)) * (
                6.0 * piv_u * (1.0 - piv_u)
            )
            curl, spine_c, wake_hl = 0.0, 0.0, 0.0
            duck = 0.88 * (1.0 - _smoothstep(0.32, 0.62, ew))
            gait_m, spd_now = "walk", 0.72
            head_yaw = 0.10 * math.sin(rel_bar * 0.4)
            head_lift = 0.0
        else:
            # Stage 4: Pause outside den looking toward twilight horizon
            pu = _clamp((rel_bar - 5.8) / 2.2, 0.0, 1.0)
            fx, fz = den_x + 4.10, den_z
            fy = surface_height(zone, fx, fz)
            yaw = math.pi * 0.50
            curl, spine_c, duck, wake_hl, y_rate_ex = 0.0, 0.0, 0.0, 0.0, 0.0
            gait_m, spd_now = "stand", 0.0
            head_yaw = 0.14 * math.sin(rel_bar * 0.4)
            head_lift = -0.18 * _smoothstep(0.0, 0.5, pu)

        pose = FoxPose(
            zone=zone, pos=np.array([fx, fy, fz], dtype=np.float32), yaw=yaw,
            body_pitch=0.0, head_yaw=head_yaw, head_pitch=head_lift,
            head_roll=0.0, ear_twitch=ear_tw, gait_cycle=local_t * 1.40, gait_mode=gait_m,
            speed_mps=spd_now, stride_hz=1.40, sit_amt=0.0, curl_amt=curl, duck_amt=duck,
            pounce_stretch=0.0, tail_sway=tail_sw * 0.5, nose_plunge=0.0, scene_id=scene,
            spine_curve=spine_c, wake_head_lift=wake_hl,
            yaw_rate=y_rate_ex if 2.3 <= rel_bar < 5.8 else 0.0,
        )
        cam_pos = np.array(
            [den_x + 5.0, terrain_height(zone, den_x + 5.0, den_z - 2.2) + 2.6, den_z - 2.2],
            dtype=np.float32,
        )
        cam_tgt = np.array([min(fx, den_x + 2.8), fy + 0.50, fz], dtype=np.float32)
        return pose, enforce_camera_clearance(zone, cam_pos), cam_tgt, powder_burst

    # 7) Drop B (80-104, Zones B -> A -> B): Light trot, coastal ice-floe pan, rock-free snow dive
    if scene == "drop_b_fjord":
        bar_sec = (4.0 * 60.0) / 140.0
        trot_spd, trot_hz = 1.95, 2.20
        if bar_f < 88.0:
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

        # 96-104 (Zone B): Second rock-free snow-dive shot
        cyc = (bar_f - 96.0) % 4.0
        fx0, fz0 = SNOW_DIVE_ZONES[2]
        fx1, fz1 = SNOW_DIVE_ZONES[3]
        if cyc < 0.45:
            lu = cyc / 0.45
            fx, fz = _lerp(fx0, fx1, lu), _lerp(fz0, fz1, lu)
            fy = surface_height(zone, fx, fz) + 1.85 * math.sin(lu * math.pi)
            pitch, stretch, plunge = _lerp(-0.90, 1.20, lu), math.sin(lu * math.pi), 0.0
        elif cyc < 1.65:
            fx, fz = fx1, fz1
            fy = surface_height(zone, fx, fz)
            pitch, stretch, plunge = 1.08, 0.0, 0.92
            if cyc < 1.10:
                puff = 1.0 - (cyc - 0.45) / 0.65
                powder_burst = _clamp(puff * (0.75 + 0.55 * drums_rms), 0.0, 1.25)
        else:
            ru = (cyc - 1.65) / 2.35
            fx, fz = fx1, fz1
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

    # 8) Outro (104-120, Zone B): Lower-third fox overlooking low fjord peaks & open twilight sky
    u = ease_in_out_cubic((bar_f - 104.0) / 16.0)
    fx, fz = 0.6, 1.8
    fy = surface_height(zone, fx, fz)
    pose = FoxPose(
        zone=zone, pos=np.array([fx, fy, fz], dtype=np.float32), yaw=math.pi * 0.44,
        body_pitch=0.0, head_yaw=0.06 * math.sin(t * 0.35), head_pitch=-0.05, head_roll=0.0,
        ear_twitch=ear_tw * 0.25, gait_cycle=0.0, gait_mode="stand", speed_mps=0.0, stride_hz=0.0,
        sit_amt=1.0, curl_amt=0.0, duck_amt=0.0, pounce_stretch=0.0, tail_sway=tail_sw * 0.3,
        nose_plunge=0.0, scene_id=scene,
    )
    # Position camera along the ridge contour (lower ground) with gentle horizon pitch so
    # distant fjord peaks sit ~40-48% up from bottom, upper 50%+ is open twilight sky, and
    # seated fox sits cleanly in the lower third
    cam_pos = np.array(
        [_lerp(-3.6, -5.0, u), _lerp(fy + 2.55, fy + 2.95, u), _lerp(4.4, 5.8, u)],
        dtype=np.float32,
    )
    cam_pos = enforce_camera_clearance(zone, cam_pos)
    cam_tgt = np.array(
        [
            fx + _lerp(4.5, 6.2, u),
            float(cam_pos[1]) - _lerp(1.25, 0.95, u),
            fz - _lerp(1.0, 1.6, u),
        ],
        dtype=np.float32,
    )
    return pose, cam_pos, cam_tgt, powder_burst


# ---------------------------------------------------------------------------
# Strict 6-Bucket Software 3D Renderer
# ---------------------------------------------------------------------------


class HornstrandirRenderer:  # pylint: disable=too-many-instance-attributes,too-few-public-methods
    """Flat-shaded 3D software renderer with strict 6-bucket layer ordering."""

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

        sh_bg, sh_fg = build_zone_shoreline_layers()
        tu_bg, tu_fg = build_zone_tundra_layers()
        dn_bg, dn_fg = build_zone_den_layers()
        self.zone_bg = {
            ZONE_SHORELINE: sh_bg.finalize(),
            ZONE_TUNDRA: tu_bg.finalize(),
            ZONE_DEN: dn_bg.finalize(),
        }
        self.zone_fg = {
            ZONE_SHORELINE: sh_fg.finalize(),
            ZONE_TUNDRA: tu_fg.finalize(),
            ZONE_DEN: dn_fg.finalize(),
        }
        self.last_scene: str = "intro_cliffside"
        self.last_zone: str = ZONE_TUNDRA
        self.last_tri_count: int = 0

        rng = np.random.default_rng(14901)
        self.n_snow = 95
        self.snow_x = rng.uniform(0.0, float(self.width), self.n_snow).astype(np.float32)
        self.snow_y = rng.uniform(0.0, float(self.height), self.n_snow).astype(np.float32)
        self.snow_spd = rng.uniform(16.0, 48.0, self.n_snow).astype(np.float32)
        self.snow_sz = rng.choice([1, 1, 2], size=self.n_snow)

        self.n_burst = 32
        ang = rng.uniform(0.0, 2.0 * math.pi, self.n_burst)
        rad = rng.uniform(0.25, 1.25, self.n_burst)
        self.burst_dir = np.column_stack(
            (np.cos(ang) * rad, rng.uniform(0.45, 1.60, self.n_burst), np.sin(ang) * rad)
        ).astype(np.float32)

    def _draw_clean_arctic_sky(  # pylint: disable=too-many-locals
        self, saws_rms: float, scene: str, bar_f: float = 0.0
    ) -> None:
        """Layer 1: Clean cloud-free Arctic twilight sky gradient."""
        w, h = self.width, self.height
        glow = 0.24 * saws_rms
        top_c = np.array([31.0, 46.0, 66.0])  # #1f2e42 deep slate-blue zenith
        if scene == "outro_horizon":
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

        low_c = (
            int(_clamp(hor_c[0] * 0.72, 0, 220)),
            int(_clamp(hor_c[1] * 0.76, 0, 225)),
            int(_clamp(hor_c[2] * 0.80, 0, 230)),
        )
        self.pg.draw.rect(self.canvas, low_c, (0, h // 2, w, h - h // 2))

    def _draw_snow_flurry(  # pylint: disable=too-many-locals
        self, t: float, beat_2x: float, bass_rms: float, high_flux: float
    ) -> None:
        """Render subtle foreground drifting snow specks."""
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

    def _render_bucket(  # pylint: disable=too-many-arguments,too-many-positional-arguments,too-many-locals,too-many-statements
        self,
        parts_list: list[tuple[np.ndarray, ...]],
        cam_pos: np.ndarray,
        rot: np.ndarray,
        light_dir: np.ndarray,
        key_rgb: np.ndarray,
        fill_rgb: np.ndarray,
        fog_col: np.ndarray,
        saws: float,
    ) -> int:
        """Project, shade, depth-sort, and rasterize one strict render layer bucket."""
        pv, pf, pc, pe, pr, pb = [], [], [], [], [], []
        v_off = 0
        for mv, mf, mc, me, mr, mb in parts_list:
            if mv.shape[0] == 0:
                continue
            pv.append(mv)
            pf.append(mf + v_off)
            pc.append(mc)
            pe.append(me)
            pr.append(mr)
            pb.append(mb)
            v_off += mv.shape[0]
        if not pv:
            return 0

        verts = np.concatenate(pv)
        faces = np.concatenate(pf)
        colors = np.concatenate(pc)
        emissive = np.concatenate(pe)
        rim_w = np.concatenate(pr)
        bias = np.concatenate(pb)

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

        if not np.any(valid):
            return 0

        tri_v, w_tri, colors = tri_v[valid], w_tri[valid], colors[valid]
        normals = normals[valid] / n_len[valid]
        emissive, rim_w, bias = emissive[valid], rim_w[valid], bias[valid]
        sx, sy = sx[valid].astype(np.int32), sy[valid].astype(np.int32)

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
        fog_f = np.clip((depths - 10.0) / 56.0, 0.0, 0.56)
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
        return int(tri_v.shape[0])

    def render_frame(self, frame_idx: int):  # pylint: disable=too-many-locals,too-many-statements
        """Render one frame across the 6 strict layer buckets."""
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

        rot = self._camera_basis(cam_pos, cam_tgt)
        light_dir = _unit(np.array([0.74, 0.44, -0.50], dtype=np.float32))
        key_rgb = np.array(
            [0.74 + 0.08 * saws, 0.77 + 0.07 * saws, 0.80 + 0.06 * saws], dtype=np.float32
        )
        fill_rgb = np.array([0.28, 0.36, 0.48], dtype=np.float32)
        fog_col = np.array(
            [146.0 + 10.0 * saws, 170.0 + 10.0 * saws, 194.0 + 8.0 * saws], dtype=np.float32
        )
        if pose.scene_id in ("breakdown_den", "outro_horizon"):
            key_rgb *= 0.84
            fill_rgb *= 0.88
            fog_col *= 0.86

        # Bucket 1: Clean Arctic twilight sky gradient
        self._draw_clean_arctic_sky(saws, pose.scene_id, bar_f)

        tri_total = 0
        if pose.zone == ZONE_SHORELINE:
            # Zone A strict layer order: Extended water -> Wrapping bay headlands -> Drift ice
            tri_total += self._render_bucket(
                [build_fjord_water_mesh(t, b1, bass).finalize()],
                cam_pos, rot, light_dir, key_rgb, fill_rgb, fog_col, saws,
            )
            tri_total += self._render_bucket(
                [self.zone_bg[pose.zone]], cam_pos, rot, light_dir, key_rgb, fill_rgb, fog_col, saws
            )
            tri_total += self._render_bucket(
                [build_drift_ice_mesh(t, b1, bass).finalize()],
                cam_pos, rot, light_dir, key_rgb, fill_rgb, fog_col, saws,
            )
        else:
            # Bucket 2 (Tundra / Den): Distant undulating mountain ridges
            tri_total += self._render_bucket(
                [self.zone_bg[pose.zone]], cam_pos, rot, light_dir, key_rgb, fill_rgb, fog_col, saws
            )
        # Bucket 5: Beach/cliff/tundra/den terrain, boulders & props cleanly above water
        tri_total += self._render_bucket(
            [self.zone_fg[pose.zone]], cam_pos, rot, light_dir, key_rgb, fill_rgb, fog_col, saws
        )
        # Bucket 6: Higher-poly Arctic Fox & snow-dive powder burst particles
        # Darken fox lighting naturally (0.58x key) when tucked inside the shaded den cavity
        fox_key = key_rgb
        fox_fill = fill_rgb
        if pose.zone == ZONE_DEN:
            recess = _clamp((-1.65 - float(pose.pos[0])) / 1.05, 0.0, 1.0)
            fox_key = key_rgb * _lerp(1.0, 0.58, recess)
            fox_fill = fill_rgb * _lerp(1.0, 0.66, recess)
        fox_bucket = [build_arctic_fox_mesh(pose).finalize()]
        if powder_burst > 0.02:
            burst_mesh = Mesh3D()
            age = _clamp(1.0 - powder_burst * 0.85, 0.05, 1.0)
            nose_impact = pose.pos + (
                rot_y(pose.yaw) @ np.array([0.0, 0.04, 0.36], dtype=np.float32)
            )
            for idx in range(self.n_burst):
                d = self.burst_dir[idx]
                p = nose_impact + np.array(
                    [
                        d[0] * age * 1.45,
                        max(0.03, d[1] * age - 0.80 * age * age),
                        d[2] * age * 1.45,
                    ],
                    dtype=np.float32,
                )
                sz = 0.062 * min(1.0, powder_burst) + 0.018
                add_box(burst_mesh, p, (sz, sz, sz), COL_ICE_TOP, emissive=True, bias=0.12)
            fox_bucket.append(burst_mesh.finalize())
        tri_total += self._render_bucket(
            fox_bucket, cam_pos, rot, light_dir, fox_key, fox_fill, fog_col, saws
        )
        self.last_tri_count = tri_total

        self._draw_snow_flurry(t, b2, bass, hi)

        # Smooth fade to black over final 4 bars (bars 116..120)
        if bar_f >= 116.0:
            fade_u = _clamp((bar_f - 116.0) / 4.0, 0.0, 1.0)
            alpha = int(round(255.0 * _smoothstep(0.0, 1.0, fade_u)))
            if alpha > 0:
                overlay = self.pg.Surface((self.width, self.height))
                overlay.fill((0, 0, 0))
                overlay.set_alpha(alpha)
                self.canvas.blit(overlay, (0, 0))

        return self.canvas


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
