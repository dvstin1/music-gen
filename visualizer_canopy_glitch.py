#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright 2026 Dustin Massop
"""High-detail offline 3D African rainforest visualizer for ``canopy_glitch``.

Pure Pygame + NumPy flat-shaded 3D software renderer reading ``master.ogg``,
``arrangement_map.json``, and available stems (``stem_bass.ogg``,
``stem_drums_dubstep_chip.ogg``, ``stem_retro_lead.ogg``,
``stem_chip_arp_sparkle.ogg``, ``stem_canopy_pad.ogg``).

Features:
  - Multi-tiered emergent mahogany/kapok trees with buttress roots, dense layered
    polygonal canopy crowns leaving sunlit sky shafts, and 4x4 Bayer-dithered humid sky.
  - Sweeping catenary liana vines swaying to 1x beat phase + stem_bass RMS.
  - Undulating mossy terrain with broad-leaf ferns, monstera/philodendron fronds,
    understory shrubs, mossy boulders, and fallen bark logs.
  - High-detail articulated African rock python (``build_python_mesh``) coiling and
    slithering along a sunlit horizontal mossy perch branch, driven by 1x bass wobble
    waves along its spine and 2x snare/lead jaw & forked-tongue flicks.
  - Articulated low-poly tropical birds (hornbills & turacos) gliding through open
    canopy corridors and perching on upper boughs, flapping faster on 2x lead/arp bursts.
  - Flocking glowing fireflies/beetles & fluttering forest butterflies pulsing with
    high-band transient flux.
  - Shared deterministic bounding volumes & ``verify_scene_clearances()`` guaranteeing
    zero trunk-camera collisions, unobstructed camera sightlines, python-above-terrain
    & non-clipping branch contact, and bird-to-trunk/vine clearance across the full song.
"""
# pylint: disable=too-many-lines,no-member,line-too-long,too-many-locals,too-many-branches,too-many-statements,too-many-arguments,too-many-positional-arguments,too-many-instance-attributes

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
# Constants, Quality Presets & Audio Stem Bindings
# ---------------------------------------------------------------------------

DEFAULT_TRACK_NAME: str = "canopy_glitch"
PREVIEW_W: int = 960
PREVIEW_H: int = 720
PREVIEW_FPS: int = 30
EXPORT_W: int = 1280
EXPORT_H: int = 960
EXPORT_FPS: int = 30
DEFAULT_BPM: float = 140.0
DEFAULT_TOTAL_BARS: int = 120
DEFAULT_DURATION_SEC: float = (120 * 75600) / float(SAMPLE_RATE)

STEM_FILES: dict[str, tuple[str, ...]] = {
    "bass": ("stem_bass.ogg", "stem_sub_bass.ogg"),
    "drums_dubstep_chip": ("stem_drums_dubstep_chip.ogg",),
    "retro_lead": ("stem_retro_lead.ogg",),
    "chip_arp_sparkle": ("stem_chip_arp_sparkle.ogg",),
    "canopy_pad": ("stem_canopy_pad.ogg",),
}


@dataclass(frozen=True)
class QualityPreset:  # pylint: disable=too-many-instance-attributes
    """Procedural 3D mesh density parameters targeting preview (~15k) vs export (35k-70k) tris."""

    name: str
    terrain_grid: int
    trunk_sides: int
    trunk_rings: int
    canopy_lat: int
    canopy_lon: int
    canopy_lobes: int
    branch_segs: int
    branch_sides: int
    fern_count: int
    fern_fronds: int
    fern_segs: int
    monstera_count: int
    shrub_count: int
    vine_segs: int
    vine_sides: int
    python_rings: int
    python_sides: int
    firefly_count: int
    butterfly_count: int


QUALITY_PRESETS: dict[str, QualityPreset] = {
    "preview": QualityPreset(
        name="preview",
        terrain_grid=28,
        trunk_sides=7,
        trunk_rings=4,
        canopy_lat=3,
        canopy_lon=6,
        canopy_lobes=3,
        branch_segs=20,
        branch_sides=8,
        fern_count=14,
        fern_fronds=6,
        fern_segs=3,
        monstera_count=8,
        shrub_count=10,
        vine_segs=10,
        vine_sides=4,
        python_rings=32,
        python_sides=8,
        firefly_count=16,
        butterfly_count=5,
    ),
    "export": QualityPreset(
        name="export",
        terrain_grid=64,
        trunk_sides=14,
        trunk_rings=8,
        canopy_lat=6,
        canopy_lon=12,
        canopy_lobes=6,
        branch_segs=42,
        branch_sides=14,
        fern_count=34,
        fern_fronds=9,
        fern_segs=5,
        monstera_count=20,
        shrub_count=22,
        vine_segs=20,
        vine_sides=6,
        python_rings=60,
        python_sides=14,
        firefly_count=28,
        butterfly_count=8,
    ),
    "ultra": QualityPreset(
        name="ultra",
        terrain_grid=72,
        trunk_sides=16,
        trunk_rings=9,
        canopy_lat=7,
        canopy_lon=14,
        canopy_lobes=7,
        branch_segs=48,
        branch_sides=16,
        fern_count=40,
        fern_fronds=10,
        fern_segs=6,
        monstera_count=24,
        shrub_count=26,
        vine_segs=24,
        vine_sides=6,
        python_rings=68,
        python_sides=16,
        firefly_count=34,
        butterfly_count=10,
    ),
}


def get_quality_preset(quality: str) -> QualityPreset:
    """Resolve a quality preset name ('preview', 'export', 'ultra')."""
    key = quality.strip().lower()
    if key not in QUALITY_PRESETS:
        valid = ", ".join(sorted(QUALITY_PRESETS))
        raise ValueError(f"Unknown quality preset {quality!r}. Choose from: {valid}")
    return QUALITY_PRESETS[key]


# ---------------------------------------------------------------------------
# Math Utilities & Pre-Compiled Vectorized 3D Mesh Representation
# ---------------------------------------------------------------------------


def _clamp(val: float, lo: float, hi: float) -> float:
    return lo if val < lo else (hi if val > hi else val)


def _smoothstep(edge0: float, edge1: float, x: float) -> float:
    if abs(edge1 - edge0) < 1e-9:
        return 1.0 if x >= edge1 else 0.0
    t = _clamp((x - edge0) / (edge1 - edge0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


def _unit(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return (v / n).astype(np.float32) if n > 1e-8 else np.array([0.0, 1.0, 0.0], dtype=np.float32)


def _rot_x(rad: float) -> np.ndarray:
    c, s = math.cos(rad), math.sin(rad)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=np.float32)


def _rot_y(rad: float) -> np.ndarray:
    c, s = math.cos(rad), math.sin(rad)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float32)


def _rot_z(rad: float) -> np.ndarray:
    c, s = math.cos(rad), math.sin(rad)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)


def build_bayer_dither_map(height: int, width: int) -> np.ndarray:
    """Build zero-mean 4x4 ordered Bayer dithering matrix tiled to (H, W) eliminating banding."""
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
    ) * 2.2
    tiled = np.tile(bayer4, (height // 4 + 1, width // 4 + 1))
    return tiled[:height, :width].astype(np.float32)


@dataclass(frozen=True)
class MeshData:  # pylint: disable=too-many-instance-attributes
    """Contiguous pre-compiled 3D triangle mesh arrays for fast NumPy transform & shading."""

    verts: np.ndarray  # (V, 3) float32
    faces: np.ndarray  # (F, 3) int32
    normals: np.ndarray  # (F, 3) float32
    rgb: np.ndarray  # (F, 3) float32 (0..255)
    emissive: np.ndarray  # (F,) bool
    double_sided: np.ndarray  # (F,) bool
    rim: np.ndarray  # (F,) float32
    bias: np.ndarray  # (F,) float32

    @property
    def tri_count(self) -> int:
        """Return total number of triangles in this mesh."""
        return int(self.faces.shape[0])


class MeshBuilder:  # pylint: disable=too-many-instance-attributes
    """Fast procedural 3D triangle mesh builder compiling directly to contiguous MeshData."""

    def __init__(self) -> None:
        self._verts: list[np.ndarray] = []
        self._faces: list[np.ndarray] = []
        self._rgb: list[np.ndarray] = []
        self._emissive: list[np.ndarray] = []
        self._double_sided: list[np.ndarray] = []
        self._rim: list[np.ndarray] = []
        self._bias: list[np.ndarray] = []
        self._v_count: int = 0

    def add_triangles(  # pylint: disable=too-many-arguments,too-many-positional-arguments
        self,
        verts: np.ndarray,
        faces: np.ndarray,
        rgb: np.ndarray | tuple[float, float, float],
        *,
        emissive: bool = False,
        double_sided: bool = False,
        rim: float = 0.25,
        bias: float = 0.0,
    ) -> None:
        """Append vertices and indexed triangles with per-face color and flags."""
        v = np.asarray(verts, dtype=np.float32)
        f = np.asarray(faces, dtype=np.int32)
        nf = f.shape[0]
        if nf == 0:
            return
        self._verts.append(v)
        self._faces.append(f + self._v_count)
        self._v_count += v.shape[0]

        rgb_arr = np.asarray(rgb, dtype=np.float32)
        if rgb_arr.ndim == 1:
            rgb_arr = np.broadcast_to(rgb_arr[None, :], (nf, 3)).copy()
        self._rgb.append(rgb_arr)
        self._emissive.append(np.full(nf, emissive, dtype=bool))
        self._double_sided.append(np.full(nf, double_sided, dtype=bool))
        self._rim.append(np.full(nf, rim, dtype=np.float32))
        self._bias.append(np.full(nf, bias, dtype=np.float32))

    def add_quads(  # pylint: disable=too-many-arguments,too-many-positional-arguments
        self,
        verts: np.ndarray,
        quads: np.ndarray,
        rgb: np.ndarray | tuple[float, float, float],
        *,
        emissive: bool = False,
        double_sided: bool = False,
        rim: float = 0.25,
        bias: float = 0.0,
    ) -> None:
        """Triangulate quads (Q, 4) into 2*Q triangles and append."""
        q = np.asarray(quads, dtype=np.int32)
        if q.shape[0] == 0:
            return
        t1 = q[:, [0, 1, 2]]
        t2 = q[:, [0, 2, 3]]
        faces = np.vstack((t1, t2))
        rgb_arr = np.asarray(rgb, dtype=np.float32)
        if rgb_arr.ndim == 2:
            rgb_arr = np.vstack((rgb_arr, rgb_arr))
        self.add_triangles(
            verts,
            faces,
            rgb_arr,
            emissive=emissive,
            double_sided=double_sided,
            rim=rim,
            bias=bias,
        )

    def add_tube(  # pylint: disable=too-many-arguments,too-many-positional-arguments,too-many-locals
        self,
        centers: np.ndarray,
        radii: np.ndarray,
        sides: int,
        rgb_fn_or_color: Any,
        *,
        cap_start: bool = False,
        cap_end: bool = False,
        double_sided: bool = False,
        emissive: bool = False,
        rim: float = 0.28,
        bias: float = 0.0,
        fluting: float = 0.0,
    ) -> None:
        """Build a smooth multi-ring tube along 3D centerline ``centers`` (R, 3)."""
        pts = np.asarray(centers, dtype=np.float32)
        rads = np.asarray(radii, dtype=np.float32)
        n_rings = pts.shape[0]
        if n_rings < 2 or sides < 3:
            return

        # Compute smooth parallel-transport frame along curve
        tangents = np.zeros_like(pts)
        tangents[0] = pts[1] - pts[0]
        tangents[-1] = pts[-1] - pts[-2]
        if n_rings > 2:
            tangents[1:-1] = pts[2:] - pts[:-2]
        t_norms = np.maximum(1e-6, np.linalg.norm(tangents, axis=1, keepdims=True))
        tangents = tangents / t_norms

        ref = np.array([0.0, 1.0, 0.0], dtype=np.float32)
        if abs(float(np.dot(tangents[0], ref))) > 0.92:
            ref = np.array([1.0, 0.0, 0.0], dtype=np.float32)
        n_vec = _unit(np.cross(tangents[0], ref))
        b_vec = _unit(np.cross(tangents[0], n_vec))

        angles = np.linspace(0.0, 2.0 * math.pi, sides, endpoint=False, dtype=np.float32)
        cos_a = np.cos(angles)
        sin_a = np.sin(angles)
        flute_mul = 1.0 + fluting * np.cos(angles * 5.0) if fluting > 0.0 else np.ones_like(angles)

        verts_list = np.empty((n_rings * sides, 3), dtype=np.float32)
        for i in range(n_rings):
            t_cur = tangents[i]
            if i > 0:
                n_proj = n_vec - float(np.dot(n_vec, t_cur)) * t_cur
                if float(np.linalg.norm(n_proj)) > 1e-5:
                    n_vec = _unit(n_proj)
                b_vec = _unit(np.cross(t_cur, n_vec))
            r_cur = float(rads[i]) * flute_mul
            ring = (
                pts[i][None, :]
                + (r_cur * cos_a)[:, None] * n_vec[None, :]
                + (r_cur * sin_a)[:, None] * b_vec[None, :]
            )
            verts_list[i * sides : (i + 1) * sides] = ring

        # Build ring quads -> triangles
        r_idx = np.arange(n_rings - 1, dtype=np.int32)[:, None]
        s_idx = np.arange(sides, dtype=np.int32)[None, :]
        s_next = (s_idx + 1) % sides
        i00 = (r_idx * sides + s_idx).ravel()
        i01 = (r_idx * sides + s_next).ravel()
        i10 = ((r_idx + 1) * sides + s_idx).ravel()
        i11 = ((r_idx + 1) * sides + s_next).ravel()
        quads = np.column_stack((i00, i10, i11, i01))

        if callable(rgb_fn_or_color):
            q_cols = np.empty((quads.shape[0], 3), dtype=np.float32)
            idx_q = 0
            for r_i in range(n_rings - 1):
                u_s = (r_i + 0.5) / float(max(1, n_rings - 1))
                for s_i in range(sides):
                    theta = float(angles[s_i])
                    q_cols[idx_q] = rgb_fn_or_color(u_s, theta, r_i, s_i)
                    idx_q += 1
            col_arg: Any = q_cols
        else:
            col_arg = rgb_fn_or_color

        self.add_quads(
            verts_list,
            quads,
            col_arg,
            emissive=emissive,
            double_sided=double_sided,
            rim=rim,
            bias=bias,
        )

        if cap_start or cap_end:
            if callable(rgb_fn_or_color):
                cap_col = rgb_fn_or_color(0.0, 0.0, 0, 0)
                end_col = rgb_fn_or_color(1.0, 0.0, n_rings - 1, 0)
            else:
                arr_c = np.asarray(rgb_fn_or_color, dtype=np.float32)
                cap_col = arr_c[0] if arr_c.ndim == 2 else arr_c
                end_col = arr_c[-1] if arr_c.ndim == 2 else arr_c
            if cap_start:
                v_cap = np.vstack((verts_list[:sides], pts[0][None, :]))
                f_cap = np.array(
                    [[sides, (s + 1) % sides, s] for s in range(sides)], dtype=np.int32
                )
                self.add_triangles(v_cap, f_cap, cap_col, emissive=emissive, rim=rim, bias=bias)
            if cap_end:
                v_cap = np.vstack((verts_list[(n_rings - 1) * sides :], pts[-1][None, :]))
                f_cap = np.array(
                    [[sides, s, (s + 1) % sides] for s in range(sides)], dtype=np.int32
                )
                self.add_triangles(v_cap, f_cap, end_col, emissive=emissive, rim=rim, bias=bias)

    def add_icosphere_lobe(  # pylint: disable=too-many-arguments,too-many-positional-arguments,too-many-locals
        self,
        center: tuple[float, float, float] | np.ndarray,
        radii: tuple[float, float, float],
        lat_segs: int,
        lon_segs: int,
        base_rgb: tuple[float, float, float],
        *,
        jitter: float = 0.14,
        seed: int = 101,
        emissive: bool = False,
        rim: float = 0.25,
        bias: float = 0.0,
    ) -> None:
        """Build a faceted organic ellipsoid/foliage cluster with deterministic vertex jitter."""
        rng = np.random.default_rng(seed)
        c = np.asarray(center, dtype=np.float32)
        rx, ry, rz = float(radii[0]), float(radii[1]), float(radii[2])
        lat = max(2, int(lat_segs))
        lon = max(4, int(lon_segs))

        verts: list[np.ndarray] = [np.array([0.0, ry, 0.0], dtype=np.float32)]
        for i in range(1, lat):
            phi = math.pi * (i / float(lat))
            sp, cp = math.sin(phi), math.cos(phi)
            for j in range(lon):
                th = 2.0 * math.pi * (j / float(lon))
                scale = 1.0 + float(rng.uniform(-jitter, jitter))
                verts.append(
                    np.array(
                        [rx * sp * math.cos(th) * scale, ry * cp * scale, rz * sp * math.sin(th) * scale],
                        dtype=np.float32,
                    )
                )
        verts.append(np.array([0.0, -ry, 0.0], dtype=np.float32))
        v_arr = np.asarray(verts, dtype=np.float32) + c[None, :]

        faces: list[list[int]] = []
        # Top cap
        for j in range(lon):
            faces.append([0, 1 + ((j + 1) % lon), 1 + j])
        # Middle rings
        for i in range(lat - 2):
            r0 = 1 + i * lon
            r1 = 1 + (i + 1) * lon
            for j in range(lon):
                jn = (j + 1) % lon
                faces.append([r0 + j, r0 + jn, r1 + jn])
                faces.append([r0 + j, r1 + jn, r1 + j])
        # Bottom cap
        bot = v_arr.shape[0] - 1
        last_r = 1 + (lat - 2) * lon
        for j in range(lon):
            faces.append([bot, last_r + j, last_r + ((j + 1) % lon)])

        f_arr = np.asarray(faces, dtype=np.int32)
        # Subtle dappled sunlight color variation across foliage facets
        b_col = np.asarray(base_rgb, dtype=np.float32)
        f_centers = v_arr[f_arr].mean(axis=1)
        top_bias = np.clip((f_centers[:, 1] - (c[1] - ry)) / max(0.2, 2.0 * ry), 0.0, 1.0)
        shade_var = (0.82 + 0.34 * top_bias + rng.uniform(-0.08, 0.08, f_arr.shape[0])).astype(np.float32)
        f_rgb = np.clip(b_col[None, :] * shade_var[:, None], 0.0, 232.0)
        self.add_triangles(v_arr, f_arr, f_rgb, emissive=emissive, rim=rim, bias=bias)

    def add_mesh(
        self,
        mesh: MeshData,
        pos: tuple[float, float, float] | np.ndarray = (0.0, 0.0, 0.0),
        rot: np.ndarray | None = None,
        scale: float = 1.0,
    ) -> None:
        """Append a pre-compiled MeshData with rigid transform."""
        if mesh.tri_count == 0:
            return
        v = mesh.verts * np.float32(scale)
        if rot is not None:
            v = v @ rot.T
        p = np.asarray(pos, dtype=np.float32)
        v = v + p[None, :]
        self._verts.append(v)
        self._faces.append(mesh.faces + self._v_count)
        self._v_count += v.shape[0]
        self._rgb.append(mesh.rgb)
        self._emissive.append(mesh.emissive)
        self._double_sided.append(mesh.double_sided)
        self._rim.append(mesh.rim)
        self._bias.append(mesh.bias)

    def compile(self) -> MeshData:
        """Compile appended primitives into contiguous MeshData with unit face normals."""
        if not self._faces:
            return MeshData(
                verts=np.zeros((0, 3), dtype=np.float32),
                faces=np.zeros((0, 3), dtype=np.int32),
                normals=np.zeros((0, 3), dtype=np.float32),
                rgb=np.zeros((0, 3), dtype=np.float32),
                emissive=np.zeros((0,), dtype=bool),
                double_sided=np.zeros((0,), dtype=bool),
                rim=np.zeros((0,), dtype=np.float32),
                bias=np.zeros((0,), dtype=np.float32),
            )
        verts = np.vstack(self._verts).astype(np.float32, copy=False)
        faces = np.vstack(self._faces).astype(np.int32, copy=False)
        rgb = np.vstack(self._rgb).astype(np.float32, copy=False)
        emissive = np.concatenate(self._emissive)
        double_sided = np.concatenate(self._double_sided)
        rim = np.concatenate(self._rim)
        bias = np.concatenate(self._bias)

        v0 = verts[faces[:, 0]]
        e1 = verts[faces[:, 1]] - v0
        e2 = verts[faces[:, 2]] - v0
        n_raw = np.cross(e1, e2)
        norms = np.maximum(1e-7, np.linalg.norm(n_raw, axis=1, keepdims=True))
        normals = (n_raw / norms).astype(np.float32)
        return MeshData(
            verts=verts,
            faces=faces,
            normals=normals,
            rgb=rgb,
            emissive=emissive,
            double_sided=double_sided,
            rim=rim,
            bias=bias,
        )


# ---------------------------------------------------------------------------
# Shared Deterministic Spatial Layout, Terrain & Bounding Volumes
# ---------------------------------------------------------------------------


def terrain_height(x: float | np.ndarray, z: float | np.ndarray) -> float | np.ndarray:
    """Analytical undulating mossy rainforest floor height at world (x, z)."""
    if isinstance(x, np.ndarray) or isinstance(z, np.ndarray):
        xa = np.asarray(x, dtype=np.float32)
        za = np.asarray(z, dtype=np.float32)
        r2 = xa * xa + za * za
        bowl = 0.26 * (1.0 - np.exp(-r2 / 64.0))
        undul = (
            0.16 * np.sin(xa * 0.26 + 0.4) * np.cos(za * 0.24 - 0.3)
            + 0.08 * np.sin((xa + za) * 0.42)
        )
        return (bowl + undul - 0.14).astype(np.float32)
    xf, zf = float(x), float(z)
    r2 = xf * xf + zf * zf
    bowl = 0.26 * (1.0 - math.exp(-r2 / 64.0))
    undul = (
        0.16 * math.sin(xf * 0.26 + 0.4) * math.cos(zf * 0.24 - 0.3)
        + 0.08 * math.sin((xf + zf) * 0.42)
    )
    return float(bowl + undul - 0.14)


@dataclass(frozen=True)
class TrunkVolume:
    """Deterministic bounding cylinder for an emergent mahogany/kapok trunk."""

    x: float
    z: float
    base_radius: float
    top_radius: float
    height: float
    species: str  # "mahogany" or "kapok"
    seed: int

    @property
    def collision_radius(self) -> float:
        """Conservative radial collision envelope including buttress flare."""
        return self.base_radius * 1.18


@dataclass(frozen=True)
class CanopySphere:
    """Bounding sphere for a layered upper canopy crown volume."""

    cx: float
    cy: float
    cz: float
    radius: float


@dataclass(frozen=True)
class VineCatenary:
    """Sweeping catenary liana vine connecting two upper canopy anchor points."""

    p0: tuple[float, float, float]
    p1: tuple[float, float, float]
    sag: float
    thickness: float
    sway_amp: float
    phase: float


@dataclass(frozen=True)
class BirdFlightSpec:
    """Deterministic closed 3D flight spline for a rainforest hornbill or turaco."""

    species: str  # "hornbill" or "turaco"
    center: tuple[float, float, float]
    rx: float
    rz: float
    y_amp: float
    speed_rad: float
    phase0: float
    direction: float  # +1.0 or -1.0
    scale: float


@dataclass(frozen=True)
class RainforestLayout:
    """Single source of truth for all trees, canopies, vines, birds & hero branch geometry."""

    trunks: tuple[TrunkVolume, ...]
    canopies: tuple[CanopySphere, ...]
    vines: tuple[VineCatenary, ...]
    flying_birds: tuple[BirdFlightSpec, ...]
    perched_birds: tuple[tuple[str, tuple[float, float, float], float, float], ...]


def hero_branch_center(u: float) -> np.ndarray:
    """Exact 3D centerline of the sunlit horizontal mossy perch branch for u in [0, 1]."""
    uu = _clamp(float(u), 0.0, 1.0)
    x = -7.6 + 15.2 * uu
    arch = math.sin(math.pi * uu)
    z = 2.65 - 1.35 * arch
    y = 0.22 + 1.82 * (arch**0.72)
    return np.array([x, y, z], dtype=np.float32)


def hero_branch_radius(u: float) -> float:
    """Exact radius of the hero mossy perch branch at u in [0, 1]."""
    uu = _clamp(float(u), 0.0, 1.0)
    arch = math.sin(math.pi * uu)
    return float(0.24 + 0.09 * (1.0 - arch))


def hero_branch_frame(u: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return orthonormal (tangent, up_normal, side_normal) frame along hero perch branch."""
    eps = 0.002
    p_a = hero_branch_center(max(0.0, u - eps))
    p_b = hero_branch_center(min(1.0, u + eps))
    tang = _unit(p_b - p_a)
    world_up = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    side = _unit(np.cross(tang, world_up))
    up_n = _unit(np.cross(side, tang))
    return tang, up_n, side


def build_rainforest_layout() -> RainforestLayout:
    """Build deterministic shared coordinates & bounding volumes with guaranteed clearances."""
    # Inner emergent ring (r >= 9.8m) leaves an open front viewing corridor (z < -2.2)
    # and an open central canopy sky-well so sunlight shafts illuminate the hero python!
    inner_specs = (
        (-9.8, 3.8, 0.78, 0.44, 15.4, "kapok", 301),
        (9.9, 4.1, 0.82, 0.46, 16.0, "mahogany", 302),
        (-8.6, 8.6, 0.74, 0.40, 14.8, "mahogany", 303),
        (8.8, 8.4, 0.76, 0.42, 15.2, "kapok", 304),
        (-3.6, 11.4, 0.84, 0.48, 16.4, "kapok", 305),
        (3.8, 11.6, 0.80, 0.45, 15.8, "mahogany", 306),
        (-10.8, -1.6, 0.72, 0.40, 14.6, "mahogany", 307),
        (10.8, -1.4, 0.74, 0.42, 14.9, "kapok", 308),
        (-9.6, -7.2, 0.68, 0.38, 14.2, "mahogany", 309),
        (9.7, -7.0, 0.70, 0.39, 14.5, "kapok", 310),
    )
    # Outer deep rainforest backdrop ring (r in [16m, 25m])
    outer_specs = (
        (-16.2, 9.8, 0.92, 0.52, 18.2, "kapok", 401),
        (-11.4, 15.6, 0.88, 0.50, 17.6, "mahogany", 402),
        (-4.8, 18.4, 0.95, 0.54, 19.0, "kapok", 403),
        (1.6, 19.2, 0.90, 0.50, 18.4, "mahogany", 404),
        (7.8, 17.6, 0.92, 0.52, 18.6, "kapok", 405),
        (14.6, 13.4, 0.88, 0.48, 17.8, "mahogany", 406),
        (17.8, 5.4, 0.86, 0.48, 17.4, "kapok", 407),
        (-17.8, 2.2, 0.86, 0.48, 17.2, "mahogany", 408),
        (-16.4, -5.8, 0.82, 0.46, 16.6, "kapok", 409),
        (16.6, -5.4, 0.84, 0.46, 16.8, "mahogany", 410),
    )

    trunks = tuple(
        TrunkVolume(x=s[0], z=s[1], base_radius=s[2], top_radius=s[3], height=s[4], species=s[5], seed=s[6])
        for s in (*inner_specs, *outer_specs)
    )

    # Multi-tiered canopy bounding spheres strictly high (cy >= 10.6m) leaving sunlight sky-well
    canopies: list[CanopySphere] = []
    for tr in trunks:
        base_y = float(terrain_height(tr.x, tr.z))
        crown_y = base_y + tr.height * 0.84
        canopies.append(CanopySphere(tr.x, crown_y, tr.z, radius=3.6))
        canopies.append(CanopySphere(tr.x * 0.92, crown_y + 1.8, tr.z * 0.92, radius=3.1))

    # Sweeping catenary liana vines hanging between high upper canopy anchors (staying high & flanking
    # so they frame the canopy richly without blocking the camera sightline or bird corridor!)
    vines: tuple[VineCatenary, ...] = (
        # Upper canopy arches (lowest point y >= 7.6m — safely above python & below upper boughs)
        VineCatenary((-9.2, 11.4, 4.0), (-3.8, 12.2, 10.8), sag=2.4, thickness=0.055, sway_amp=0.22, phase=0.2),
        VineCatenary((9.3, 11.8, 4.2), (3.8, 12.0, 11.0), sag=2.6, thickness=0.058, sway_amp=0.24, phase=1.1),
        VineCatenary((-3.4, 12.4, 11.0), (3.6, 12.2, 11.2), sag=2.5, thickness=0.052, sway_amp=0.20, phase=2.0),
        VineCatenary((-8.2, 10.6, 8.4), (-3.8, 11.2, 11.2), sag=2.1, thickness=0.048, sway_amp=0.18, phase=2.9),
        VineCatenary((8.4, 10.8, 8.2), (3.8, 11.4, 11.3), sag=2.2, thickness=0.050, sway_amp=0.19, phase=3.7),
        # Flank drapes along left/right inner clearing edges (|x| >= 8.2m)
        VineCatenary((-10.4, 10.4, -1.2), (-9.4, 11.2, 3.8), sag=3.2, thickness=0.056, sway_amp=0.26, phase=0.7),
        VineCatenary((10.4, 10.6, -1.0), (9.5, 11.4, 4.0), sag=3.1, thickness=0.054, sway_amp=0.25, phase=1.8),
        VineCatenary((-9.2, 10.2, 4.0), (-8.4, 10.8, 8.4), sag=2.9, thickness=0.050, sway_amp=0.23, phase=2.5),
        VineCatenary((9.4, 10.4, 4.2), (8.6, 11.0, 8.2), sag=3.0, thickness=0.052, sway_amp=0.24, phase=4.1),
        # Deep backdrop liana curtains (z >= 10.5m)
        VineCatenary((-11.0, 12.6, 15.0), (-4.8, 13.4, 17.8), sag=3.8, thickness=0.062, sway_amp=0.28, phase=0.5),
        VineCatenary((-4.6, 13.2, 18.0), (1.6, 12.8, 18.6), sag=3.6, thickness=0.060, sway_amp=0.26, phase=1.4),
        VineCatenary((1.8, 13.0, 18.6), (7.8, 13.2, 17.2), sag=3.7, thickness=0.060, sway_amp=0.27, phase=2.8),
        VineCatenary((8.0, 12.8, 17.0), (14.0, 12.4, 13.0), sag=3.5, thickness=0.058, sway_amp=0.25, phase=3.9),
        VineCatenary((-15.4, 12.2, 9.6), (-11.0, 12.8, 15.2), sag=3.4, thickness=0.056, sway_amp=0.24, phase=4.8),
        # High canopy cross-vines framing the upper sky-well (lowest point y >= 8.9m)
        VineCatenary((-9.6, 12.2, 3.8), (9.6, 12.5, 4.1), sag=2.6, thickness=0.048, sway_amp=0.22, phase=5.2),
        VineCatenary((-8.4, 12.0, 8.4), (8.6, 12.2, 8.2), sag=2.5, thickness=0.046, sway_amp=0.20, phase=0.9),
    )

    # Articulated tropical birds gliding through the open mid-canopy corridor (r <= 6.8m, y in [4.5, 6.8m])
    # Strictly inside the inner trunk ring (r >= 9.8m) and strictly below the overhead vine arches (y >= 7.6m)!
    flying_birds: tuple[BirdFlightSpec, ...] = (
        BirdFlightSpec("turaco", (0.0, 5.15, 3.2), rx=4.6, rz=2.6, y_amp=0.42, speed_rad=0.46, phase0=0.3, direction=1.0, scale=0.88),
        BirdFlightSpec("hornbill", (0.3, 5.85, 3.8), rx=5.4, rz=3.0, y_amp=0.48, speed_rad=0.38, phase0=2.2, direction=-1.0, scale=1.05),
        BirdFlightSpec("turaco", (-0.4, 4.75, 2.8), rx=3.9, rz=2.2, y_amp=0.36, speed_rad=0.52, phase0=4.1, direction=1.0, scale=0.82),
        BirdFlightSpec("hornbill", (0.2, 6.25, 4.0), rx=5.8, rz=3.2, y_amp=0.40, speed_rad=0.34, phase0=5.3, direction=1.0, scale=1.00),
        BirdFlightSpec("turaco", (0.0, 5.45, 3.5), rx=4.9, rz=2.7, y_amp=0.45, speed_rad=0.49, phase0=1.4, direction=-1.0, scale=0.85),
        BirdFlightSpec("hornbill", (-0.2, 4.95, 3.0), rx=4.2, rz=2.4, y_amp=0.32, speed_rad=0.42, phase0=3.5, direction=-1.0, scale=0.96),
    )

    # 2 perched rainforest birds on sturdy elevated upper flank boughs (y ~ 5.9..6.2m)
    perched_birds: tuple[tuple[str, tuple[float, float, float], float, float], ...] = (
        ("turaco", (-7.10, 5.95, 4.10), 0.78, 0.92),
        ("hornbill", (7.15, 6.20, 4.25), -0.85, 1.02),
    )

    return RainforestLayout(
        trunks=trunks,
        canopies=tuple(canopies),
        vines=vines,
        flying_birds=flying_birds,
        perched_birds=perched_birds,
    )


DEFAULT_LAYOUT: RainforestLayout = build_rainforest_layout()


def vine_point(vine: VineCatenary, u: float, sway_x: float = 0.0, sway_z: float = 0.0) -> np.ndarray:
    """Evaluate 3D point along a swaying catenary vine for u in [0, 1]."""
    uu = _clamp(float(u), 0.0, 1.0)
    p0 = np.asarray(vine.p0, dtype=np.float32)
    p1 = np.asarray(vine.p1, dtype=np.float32)
    base = p0 * (1.0 - uu) + p1 * uu
    arch = 4.0 * uu * (1.0 - uu)  # 0 at endpoints, 1 at midpoint
    base[1] -= np.float32(vine.sag * arch)
    base[0] += np.float32(sway_x * arch)
    base[2] += np.float32(sway_z * arch)
    return base


# ---------------------------------------------------------------------------
# Articulated African Rock Python Spine Kinematics & Mesh (`build_python_mesh`)
# ---------------------------------------------------------------------------


def python_body_radius(s: float) -> float:
    """Realistic anatomical radius profile of African rock python for s in [0=tail .. 1=neck]."""
    u = _clamp(float(s), 0.0, 1.0)
    if u < 0.16:
        # Fine tapering tail tip
        return float(0.022 + 0.095 * ((u / 0.16) ** 0.78))
    if u < 0.74:
        # Muscular midbody swelling gently around s=0.52
        k = (u - 0.16) / 0.58
        return float(0.117 + 0.036 * math.sin(math.pi * k))
    # Taper gently from shoulder into slender neck just behind sculpted head
    k = (u - 0.74) / 0.26
    return float(0.117 * (1.0 - 0.28 * _smoothstep(0.0, 1.0, k)))


def compute_python_spine(  # pylint: disable=too-many-locals
    num_rings: int,
    t_sec: float,
    beat_1x: float,
    bass_rms: float,
    bar_f: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute non-clipping 3D spine centers, radii & head forward dir on hero mossy branch.

    Every spine ring is positioned strictly on/above the hero perch branch outer surface
    (``dist >= branch_radius(u) + python_body_radius(s) + 0.012``) AND strictly above
    ``terrain_height(x, z) + python_body_radius(s) + 0.05`` so the python never clips
    through the branch or sinks into the forest floor.
    """
    n = max(12, int(num_rings))
    s_vals = np.linspace(0.0, 1.0, n, dtype=np.float32)
    centers = np.empty((n, 3), dtype=np.float32)
    radii = np.empty(n, dtype=np.float32)

    # Slow hypnotic back-and-forth slither along the sunlit central branch span [0.18..0.74]
    slither_shift = 0.060 * math.sin(t_sec * 0.24)
    u_tail = 0.20 + slither_shift
    u_head = 0.71 + slither_shift

    # 1x bass wobble wave traveling down the python's spine: sin(s * freq - phase)
    wobble_phase = beat_1x * math.pi * 0.50
    wobble_amp = 0.48 + 0.46 * _clamp(bass_rms, 0.0, 1.0)
    # Extra boss energy during Drop I (25-56) and Drop II (73-104)
    in_drop = (25.0 <= bar_f <= 56.0) or (73.0 <= bar_f <= 104.0)
    if in_drop:
        wobble_amp *= 1.16

    for i in range(n):
        s = float(s_vals[i])
        r_p = python_body_radius(s)
        radii[i] = r_p

        u = _lerp(u_tail, u_head, s)
        b_cen = hero_branch_center(u)
        b_rad = hero_branch_radius(u)
        _, up_n, side_n = hero_branch_frame(u)

        # Coiling & wobble wrap strictly in the upper dorsal hemisphere [-0.95, +0.95] rad
        coil_wave = math.sin(s * 11.2 - wobble_phase)
        phi = _clamp(coil_wave * wobble_amp, -0.95, 0.95)

        # Expressive undulating dorsal arch + proud alert neck lift at the anterior 22%
        dorsal_arch = 0.055 * (0.5 + 0.5 * math.cos(s * 11.2 - wobble_phase)) * _smoothstep(0.08, 0.30, s)
        neck_lift = _smoothstep(0.76, 1.0, s) * (0.38 + 0.10 * math.sin(beat_1x * math.pi * 0.5))
        radial_offset = b_rad + r_p + 0.016 + dorsal_arch + neck_lift

        pos = b_cen + radial_offset * (math.cos(phi) * up_n + math.sin(phi) * side_n)
        # Strict floor clearance guard (belt-and-suspenders)
        min_y = float(terrain_height(float(pos[0]), float(pos[2]))) + r_p + 0.08
        if float(pos[1]) < min_y:
            pos[1] = np.float32(min_y)
        centers[i] = pos

    # Sculpted head aims forward & slightly toward the viewer in the sunlit clearing
    head_dir = _unit(centers[-1] - centers[-2])
    turn_angle = -0.68 + 0.24 * math.sin(t_sec * 0.42 + 0.5)
    head_dir = _unit(_rot_y(turn_angle) @ head_dir)
    return centers, radii, head_dir


def build_python_mesh(  # pylint: disable=too-many-arguments,too-many-positional-arguments,too-many-locals
    preset: QualityPreset,
    t_sec: float,
    beat_1x: float,
    bass_rms: float,
    transient_2x: float,
    bar_f: float,
) -> tuple[MeshData, np.ndarray]:
    """Build articulated high-detail African rock python mesh & return (MeshData, head_pos)."""
    mb = MeshBuilder()
    centers, radii, head_dir = compute_python_spine(
        preset.python_rings, t_sec, beat_1x, bass_rms, bar_f
    )

        # Authentic African rock python (Python sebae) diamond/saddle dorsal pattern + cream belly
    # Vectorized per-quad color array (fast & exact)
    n_r = centers.shape[0] - 1
    n_s = preset.python_sides
    u_grid = np.repeat((np.arange(n_r, dtype=np.float32) + 0.5) / float(max(1, n_r)), n_s)
    th_grid = np.tile(np.linspace(0.0, 2.0 * math.pi, n_s, endpoint=False, dtype=np.float32), n_r)
    dorsal = np.cos(th_grid)
    diamond = np.sin(u_grid * 34.0) * np.cos(th_grid * 2.0)

    py_cols = np.empty((n_r * n_s, 3), dtype=np.float32)
    py_cols[:] = (104.0, 92.0, 52.0)  # Olive-bronze base dorsal scales
    piping = diamond > 0.14
    py_cols[piping] = (164.0, 134.0, 74.0)  # Pale gold-ochre saddle border
    saddle = diamond > 0.28
    py_cols[saddle] = (54.0, 38.0, 26.0)  # Deep mahogany-umber saddle patch
    belly = dorsal < -0.38
    py_cols[belly] = (196.0, 184.0, 146.0)  # Warm cream ventral scales

    mb.add_tube(
        centers,
        radii,
        sides=preset.python_sides,
        rgb_fn_or_color=py_cols,
        cap_start=True,
        cap_end=True,
        rim=0.34,
    )

    # Sculpted triangular python head, articulated lower jaw, obsidian eyes & forked crimson tongue
    head_base = centers[-1]
    world_up = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    h_fwd = head_dir
    h_right = _unit(np.cross(world_up, h_fwd))
    h_up = _unit(np.cross(h_fwd, h_right))
    h_rot = np.column_stack((h_right, h_up, h_fwd)).astype(np.float32)

    # Upper skull / snout (multi-ring sculpted tapered wedge)
    skull_local = np.array(
        [
            [0.0, 0.02, -0.02],
            [0.0, 0.04, 0.09],
            [0.0, 0.03, 0.22],
            [0.0, 0.01, 0.34],
        ],
        dtype=np.float32,
    )
    skull_w = (skull_local @ h_rot.T) + head_base[None, :]
    skull_r = np.array([0.098, 0.122, 0.084, 0.036], dtype=np.float32)

    def _head_col(u_s: float, theta: float, _r: int, _s: int) -> np.ndarray:
        if math.cos(theta) > 0.15 and 0.15 < u_s < 0.80:
            return np.array([62.0, 44.0, 28.0], dtype=np.float32)  # Dark spearhead crown marking
        return np.array([112.0, 98.0, 58.0], dtype=np.float32)

    mb.add_tube(skull_w, skull_r, sides=8, rgb_fn_or_color=_head_col, cap_start=True, cap_end=True, rim=0.38)

    # Articulated lower jaw flexing subtly on 2x snare/lead transients
    jaw_angle = 0.04 + 0.24 * _clamp(transient_2x, 0.0, 1.0)
    jaw_rot = h_rot @ _rot_x(jaw_angle)
    jaw_local = np.array(
        [
            [0.0, -0.025, 0.00],
            [0.0, -0.036, 0.14],
            [0.0, -0.026, 0.29],
        ],
        dtype=np.float32,
    )
    jaw_w = (jaw_local @ jaw_rot.T) + head_base[None, :]
    jaw_r = np.array([0.072, 0.064, 0.026], dtype=np.float32)
    mb.add_tube(
        jaw_w,
        jaw_r,
        sides=6,
        rgb_fn_or_color=(172.0, 158.0, 122.0),
        cap_start=True,
        cap_end=True,
        rim=0.28,
    )

    # Twin glinting amber-rimmed obsidian eyes
    for side_s in (-1.0, 1.0):
        eye_pos = head_base + h_rot @ np.array([side_s * 0.088, 0.064, 0.15], dtype=np.float32)
        mb.add_icosphere_lobe(
            eye_pos, (0.024, 0.024, 0.024), 3, 6, (218.0, 162.0, 48.0), jitter=0.0, emissive=True
        )
        pupil_pos = eye_pos + h_right * np.float32(side_s * 0.012) + h_fwd * np.float32(0.010)
        mb.add_icosphere_lobe(
            pupil_pos, (0.013, 0.016, 0.013), 2, 5, (18.0, 16.0, 18.0), jitter=0.0, emissive=False
        )

    # Flickering forked crimson tongue triggered by 2x snare/lead transients
    flick = _smoothstep(0.28, 0.72, transient_2x)
    if flick > 0.05:
        t_len = 0.08 + 0.17 * flick
        flick_y = 0.04 * math.sin(t_sec * 34.0)
        stem_pts = np.array(
            [
                [0.0, 0.0, 0.30],
                [0.0, flick_y * 0.5, 0.30 + t_len * 0.62],
            ],
            dtype=np.float32,
        )
        stem_w = (stem_pts @ h_rot.T) + head_base[None, :]
        mb.add_tube(
            stem_w,
            np.array([0.008, 0.006], dtype=np.float32),
            sides=4,
            rgb_fn_or_color=(214.0, 42.0, 56.0),
            emissive=True,
        )
        for fork_s in (-1.0, 1.0):
            fork_pts = np.array(
                [
                    [0.0, flick_y * 0.5, 0.30 + t_len * 0.60],
                    [fork_s * 0.036, flick_y, 0.30 + t_len],
                ],
                dtype=np.float32,
            )
            fork_w = (fork_pts @ h_rot.T) + head_base[None, :]
            mb.add_tube(
                fork_w,
                np.array([0.006, 0.003], dtype=np.float32),
                sides=4,
                rgb_fn_or_color=(226.0, 54.0, 68.0),
                emissive=True,
            )

    head_world = head_base + h_fwd * np.float32(0.16)
    return mb.compile(), head_world


# ---------------------------------------------------------------------------
# Articulated Tropical Birds (Hornbills & Turacos), Vines & Insects
# ---------------------------------------------------------------------------


def compute_bird_pose(
    spec: BirdFlightSpec, t_sec: float
) -> tuple[np.ndarray, np.ndarray, float]:
    """Compute world position, unit forward velocity & bank roll for a gliding bird."""
    ang = spec.phase0 + spec.direction * spec.speed_rad * t_sec
    x = spec.center[0] + spec.rx * math.cos(ang)
    z = spec.center[2] + spec.rz * math.sin(ang)
    y = spec.center[1] + spec.y_amp * math.sin(ang * 2.0 + spec.phase0)

    dx = -spec.direction * spec.speed_rad * spec.rx * math.sin(ang)
    dz = spec.direction * spec.speed_rad * spec.rz * math.cos(ang)
    dy = spec.direction * spec.speed_rad * 2.0 * spec.y_amp * math.cos(ang * 2.0 + spec.phase0)
    fwd = _unit(np.array([dx, dy, dz], dtype=np.float32))
    bank = -spec.direction * 0.28
    return np.array([x, y, z], dtype=np.float32), fwd, bank


def build_bird_mesh(  # pylint: disable=too-many-locals
    species: str,
    flap_angle: float,
    scale: float = 1.0,
) -> MeshData:
    """Build an articulated low-poly African hornbill or turaco with crest, beak, tail & wings."""
    mb = MeshBuilder()
    is_hornbill = species == "hornbill"

    body_col = (44.0, 46.0, 54.0) if is_hornbill else (34.0, 128.0, 96.0)
    belly_col = (212.0, 210.0, 198.0) if is_hornbill else (42.0, 152.0, 122.0)
    wing_col = (38.0, 42.0, 50.0) if is_hornbill else (208.0, 52.0, 68.0)  # Crimson turaco primaries
    beak_col = (224.0, 174.0, 46.0) if is_hornbill else (228.0, 144.0, 44.0)
    tail_col = (206.0, 204.0, 194.0) if is_hornbill else (30.0, 82.0, 126.0)

    # Streamlined torso + head
    body_pts = np.array(
        [[0.0, 0.0, -0.26], [0.0, 0.02, -0.06], [0.0, 0.03, 0.14], [0.0, 0.07, 0.28]],
        dtype=np.float32,
    )
    body_r = np.array([0.045, 0.115, 0.105, 0.068], dtype=np.float32)

    def _bcol(_u: float, th: float, _r: int, _s: int) -> np.ndarray:
        return np.array(belly_col if math.cos(th) < -0.2 else body_col, dtype=np.float32)

    mb.add_tube(body_pts, body_r, sides=6, rgb_fn_or_color=_bcol, cap_start=True, cap_end=True, rim=0.35)

    # Distinct curved hornbill casque+beak OR turaco royal crest+beak
    if is_hornbill:
        beak_pts = np.array(
            [[0.0, 0.08, 0.31], [0.0, 0.06, 0.48], [0.0, 0.01, 0.62]], dtype=np.float32
        )
        mb.add_tube(
            beak_pts,
            np.array([0.046, 0.036, 0.008], dtype=np.float32),
            sides=5,
            rgb_fn_or_color=beak_col,
            cap_end=True,
        )
        # Signature hornbill casque ridge atop bill
        casque_pts = np.array([[0.0, 0.125, 0.28], [0.0, 0.118, 0.45]], dtype=np.float32)
        mb.add_tube(
            casque_pts,
            np.array([0.032, 0.016], dtype=np.float32),
            sides=4,
            rgb_fn_or_color=(230.0, 192.0, 64.0),
            cap_end=True,
        )
    else:
        # Turaco short bill + upright emerald-gold feather crest
        beak_pts = np.array([[0.0, 0.065, 0.31], [0.0, 0.055, 0.43]], dtype=np.float32)
        mb.add_tube(beak_pts, np.array([0.028, 0.007], dtype=np.float32), sides=5, rgb_fn_or_color=beak_col, cap_end=True)
        crest_v = np.array(
            [[0.0, 0.11, 0.22], [0.0, 0.22, 0.26], [0.0, 0.19, 0.34], [0.0, 0.11, 0.32]],
            dtype=np.float32,
        )
        mb.add_quads(crest_v, np.array([[0, 1, 2, 3]], dtype=np.int32), (56.0, 178.0, 118.0), double_sided=True)

    # Fanned tail feathers
    tail_v = np.array(
        [
            [-0.04, 0.0, -0.24],
            [0.04, 0.0, -0.24],
            [0.16, 0.02, -0.62],
            [0.0, 0.03, -0.68],
            [-0.16, 0.02, -0.62],
        ],
        dtype=np.float32,
    )
    tail_f = np.array([[0, 1, 3], [1, 2, 3], [0, 3, 4]], dtype=np.int32)
    mb.add_triangles(tail_v, tail_f, tail_col, double_sided=True, rim=0.30)

    # Hinged 2-segment flapping wings (inner covert + outer primary feather sweep)
    for side_s in (-1.0, 1.0):
        inner_ang = side_s * flap_angle
        outer_ang = side_s * (flap_angle * 1.38)
        r_in = _rot_z(inner_ang)
        r_out = _rot_z(outer_ang)

        p_root_f = np.array([side_s * 0.08, 0.05, 0.11], dtype=np.float32)
        p_root_b = np.array([side_s * 0.08, 0.04, -0.10], dtype=np.float32)
        p_mid_f = p_root_f + r_in @ np.array([side_s * 0.34, 0.02, 0.04], dtype=np.float32)
        p_mid_b = p_root_b + r_in @ np.array([side_s * 0.34, 0.0, -0.04], dtype=np.float32)
        p_tip_f = p_mid_f + r_out @ np.array([side_s * 0.36, -0.02, -0.08], dtype=np.float32)
        p_tip_b = p_mid_b + r_out @ np.array([side_s * 0.28, -0.02, -0.12], dtype=np.float32)

        w_verts = np.stack((p_root_f, p_root_b, p_mid_b, p_mid_f, p_tip_b, p_tip_f), axis=0)
        mb.add_quads(w_verts, np.array([[0, 1, 2, 3]], dtype=np.int32), body_col, double_sided=True, rim=0.32)
        mb.add_quads(w_verts, np.array([[3, 2, 4, 5]], dtype=np.int32), wing_col, double_sided=True, rim=0.38)

    raw = mb.compile()
    if abs(scale - 1.0) > 1e-4:
        return MeshData(
            verts=raw.verts * np.float32(scale),
            faces=raw.faces,
            normals=raw.normals,
            rgb=raw.rgb,
            emissive=raw.emissive,
            double_sided=raw.double_sided,
            rim=raw.rim,
            bias=raw.bias,
        )
    return raw


def build_swaying_vines_mesh(
    layout: RainforestLayout,
    preset: QualityPreset,
    beat_1x: float,
    bass_rms: float,
) -> MeshData:
    """Build sweeping catenary liana vines swaying softly to 1x beat phase + bass RMS."""
    mb = MeshBuilder()
    n_pts = max(6, preset.vine_segs + 1)
    u_vals = np.linspace(0.0, 1.0, n_pts, dtype=np.float32)
    sway_scale = 0.45 + 0.85 * _clamp(bass_rms, 0.0, 1.0)

    for v_idx, vine in enumerate(layout.vines):
        sway_x = vine.sway_amp * sway_scale * math.sin(beat_1x * math.pi * 0.5 + vine.phase)
        sway_z = vine.sway_amp * 0.6 * sway_scale * math.cos(beat_1x * math.pi * 0.5 + vine.phase * 1.3)
        pts = np.stack([vine_point(vine, float(u), sway_x, sway_z) for u in u_vals], axis=0)
        rads = np.full(n_pts, vine.thickness, dtype=np.float32)
        col = (66.0, 88.0, 48.0) if (v_idx % 2 == 0) else (78.0, 72.0, 44.0)
        mb.add_tube(pts, rads, sides=preset.vine_sides, rgb_fn_or_color=col, rim=0.25)
    return mb.compile()


_FIREFLY_SEEDS_CACHE: dict[int, np.ndarray] = {}
_OCTA_VERTS: np.ndarray = np.array(
    [
        [0.0, 1.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0],
        [-1.0, 0.0, 0.0],
        [0.0, 0.0, -1.0],
        [0.0, -1.0, 0.0],
    ],
    dtype=np.float32,
)
_OCTA_FACES: np.ndarray = np.array(
    [
        [0, 2, 1],
        [0, 3, 2],
        [0, 4, 3],
        [0, 1, 4],
        [5, 1, 2],
        [5, 2, 3],
        [5, 3, 4],
        [5, 4, 1],
    ],
    dtype=np.int32,
)


def _get_firefly_bases(count: int) -> np.ndarray:
    """Cached deterministic base (x, y, z, phase) table for glowing fireflies/beetles."""
    if count not in _FIREFLY_SEEDS_CACHE:
        rng = np.random.default_rng(7701)
        arr = np.empty((count, 4), dtype=np.float32)
        arr[:, 0] = rng.uniform(-5.8, 5.8, count)
        arr[:, 1] = rng.uniform(0.85, 5.4, count)
        arr[:, 2] = rng.uniform(-1.6, 7.6, count)
        arr[:, 3] = rng.uniform(0.0, 2.0 * math.pi, count)
        _FIREFLY_SEEDS_CACHE[count] = arr
    return _FIREFLY_SEEDS_CACHE[count]


def build_insects_mesh(  # pylint: disable=too-many-locals
    preset: QualityPreset,
    t_sec: float,
    beat_2x: float,
    high_flux: float,
    sparkle_rms: float,
) -> MeshData:
    """Build glowing fireflies/beetles & fluttering forest butterflies in sunlit shafts."""
    mb = MeshBuilder()
    pulse = 0.55 + 0.75 * _clamp(high_flux * 0.7 + sparkle_rms * 0.5, 0.0, 1.0)
    p_cap = min(1.0, pulse)

    # 1) Glowing fireflies / iridescent canopy beetles (vectorized octahedra)
    bases = _get_firefly_bases(preset.firefly_count)
    ph = bases[:, 3]
    fx = bases[:, 0] + 0.65 * np.sin(t_sec * 0.65 + ph)
    fz = bases[:, 2] + 0.55 * np.cos(t_sec * 0.58 + ph * 1.2)
    ty = terrain_height(fx, fz)
    fy = np.maximum(ty + 0.35, bases[:, 1] + 0.35 * np.sin(t_sec * 1.1 + ph * 0.8))
    glow_beat = 0.55 + 0.45 * np.sin(beat_2x * math.pi + ph * 2.0)
    rads = (0.032 + 0.022 * glow_beat * pulse).astype(np.float32)

    for i in range(preset.firefly_count):
        v_o = _OCTA_VERTS * rads[i] + np.array([fx[i], fy[i], fz[i]], dtype=np.float32)[None, :]
        col = (
            (118.0 * pulse, 230.0 * p_cap, 132.0 * pulse)
            if (i % 3) == 0
            else (232.0 * p_cap, 214.0 * p_cap, 96.0 * pulse)
        )
        mb.add_triangles(v_o, _OCTA_FACES, col, emissive=True, bias=-0.15)

    # 2) Fluttering rainforest butterflies (hinged translucent-style blue morpho & amber swallowtails)
    for b_i in range(preset.butterfly_count):
        ang = t_sec * (0.45 + 0.07 * (b_i % 3)) + b_i * 1.25
        rx = 1.6 + 0.55 * (b_i % 4)
        rz = 1.4 + 0.45 * ((b_i + 1) % 3)
        bx = rx * math.cos(ang) + (1.8 if b_i % 2 == 0 else -1.8)
        bz = 0.4 + rz * math.sin(ang) + 0.8 * (b_i % 3)
        by = max(
            float(terrain_height(bx, bz)) + 0.65,
            1.45 + 0.45 * (b_i % 3) + 0.30 * math.sin(ang * 2.4),
        )
        # Forward direction along flutter loop
        dx = -rx * math.sin(ang)
        dz = rz * math.cos(ang)
        fwd = _unit(np.array([dx, 0.0, dz], dtype=np.float32))
        right = _unit(np.cross(np.array([0.0, 1.0, 0.0], dtype=np.float32), fwd))
        up = np.array([0.0, 1.0, 0.0], dtype=np.float32)
        rot_b = np.column_stack((right, up, fwd)).astype(np.float32)

        flap = (0.85 + 0.35 * high_flux) * math.sin(t_sec * (13.0 + 2.0 * b_i) + b_i)
        wing_col = (54.0, 184.0, 232.0) if (b_i % 2 == 0) else (228.0, 168.0, 58.0)
        for s_w in (-1.0, 1.0):
            wr = rot_b @ _rot_z(s_w * flap)
            wv = (
                np.array(
                    [
                        [0.0, 0.0, 0.04],
                        [0.0, 0.0, -0.05],
                        [s_w * 0.14, 0.01, -0.08],
                        [s_w * 0.16, 0.02, 0.08],
                    ],
                    dtype=np.float32,
                )
                @ wr.T
                + np.array([bx, by, bz], dtype=np.float32)[None, :]
            )
            mb.add_quads(
                wv,
                np.array([[0, 1, 2, 3]], dtype=np.int32),
                wing_col,
                double_sided=True,
                emissive=True,
                bias=-0.10,
            )

    return mb.compile()


# ---------------------------------------------------------------------------
# Pre-Compiled Static 3D Rainforest Environment (Terrain, Trees, Hero Branch, Flora)
# ---------------------------------------------------------------------------


def _add_fern_rosette(  # pylint: disable=too-many-locals
    mb: MeshBuilder,
    x: float,
    z: float,
    scale: float,
    preset: QualityPreset,
    seed: int,
) -> None:
    """Add a broad-leaf tropical fern rosette grounded cleanly on terrain_height(x, z)."""
    rng = np.random.default_rng(seed)
    base_y = float(terrain_height(x, z)) - 0.03
    n_fronds = preset.fern_fronds
    n_segs = preset.fern_segs

    for f_i in range(n_fronds):
        az = (2.0 * math.pi * f_i) / float(n_fronds) + float(rng.uniform(-0.22, 0.22))
        ca, sa = math.cos(az), math.sin(az)
        length = scale * float(rng.uniform(0.85, 1.25))
        arch_h = length * float(rng.uniform(0.32, 0.48))
        max_w = length * 0.24
        col_f = (
            float(rng.uniform(34.0, 58.0)),
            float(rng.uniform(106.0, 148.0)),
            float(rng.uniform(44.0, 68.0)),
        )

        # Build arched serrated frond ribbon
        verts: list[np.ndarray] = []
        quads: list[list[int]] = []
        for s_i in range(n_segs + 1):
            u = s_i / float(n_segs)
            r_d = length * u
            y_d = base_y + arch_h * math.sin(math.pi * (u**0.78))
            w_u = max_w * math.sin(math.pi * (u**0.85))
            # Left & right pinna edges
            lx = x + ca * r_d - sa * w_u
            lz = z + sa * r_d + ca * w_u
            rx = x + ca * r_d + sa * w_u
            rz = z + sa * r_d - ca * w_u
            verts.append(np.array([lx, y_d, lz], dtype=np.float32))
            verts.append(np.array([rx, y_d, rz], dtype=np.float32))
            if s_i > 0:
                idx = (s_i - 1) * 2
                quads.append([idx, idx + 1, idx + 3, idx + 2])
        mb.add_quads(
            np.asarray(verts, dtype=np.float32),
            np.asarray(quads, dtype=np.int32),
            col_f,
            double_sided=True,
            rim=0.22,
        )


def _add_monstera_clump(  # pylint: disable=too-many-locals
    mb: MeshBuilder,
    x: float,
    z: float,
    scale: float,
    seed: int,
) -> None:
    """Add broad-leaf split-leaf monstera/philodendron fronds grounded on terrain."""
    rng = np.random.default_rng(seed)
    base_y = float(terrain_height(x, z)) - 0.04
    for l_i in range(5):
        az = (2.0 * math.pi * l_i) / 5.0 + float(rng.uniform(-0.3, 0.3))
        ca, sa = math.cos(az), math.sin(az)
        stem_h = scale * float(rng.uniform(0.45, 0.78))
        stem_r = scale * float(rng.uniform(0.28, 0.52))
        tip = np.array([x + ca * stem_r, base_y + stem_h, z + sa * stem_r], dtype=np.float32)
        mb.add_tube(
            np.array([[x, base_y, z], tip], dtype=np.float32),
            np.array([0.028 * scale, 0.018 * scale], dtype=np.float32),
            sides=4,
            rgb_fn_or_color=(42.0, 96.0, 44.0),
        )
        # Heart-shaped split broad leaf blade
        blade_len = scale * float(rng.uniform(0.55, 0.82))
        blade_w = blade_len * 0.68
        fwd = np.array([ca, -0.22, sa], dtype=np.float32)
        side = np.array([-sa, 0.0, ca], dtype=np.float32)
        v_leaf = np.array(
            [
                tip,
                tip + fwd * (blade_len * 0.25) - side * (blade_w * 0.55),
                tip + fwd * (blade_len * 0.65) - side * (blade_w * 0.45),
                tip + fwd * blade_len,
                tip + fwd * (blade_len * 0.65) + side * (blade_w * 0.45),
                tip + fwd * (blade_len * 0.25) + side * (blade_w * 0.55),
            ],
            dtype=np.float32,
        )
        f_leaf = np.array([[0, 1, 2], [0, 2, 3], [0, 3, 4], [0, 4, 5]], dtype=np.int32)
        col_m = (
            float(rng.uniform(28.0, 48.0)),
            float(rng.uniform(98.0, 134.0)),
            float(rng.uniform(48.0, 70.0)),
        )
        mb.add_triangles(v_leaf, f_leaf, col_m, double_sided=True, rim=0.28)


def build_static_rainforest_scene(  # pylint: disable=too-many-locals,too-many-statements
    layout: RainforestLayout,
    preset: QualityPreset,
) -> MeshData:
    """Pre-compile static terrain, mahogany/kapok trees, canopies, hero branch & floor flora."""
    mb = MeshBuilder()

    # 1) Undulating mossy rainforest terrain grid ([-28..28] x [-22..32])
    g = preset.terrain_grid
    xs = np.linspace(-28.0, 28.0, g + 1, dtype=np.float32)
    zs = np.linspace(-22.0, 32.0, g + 1, dtype=np.float32)
    xg, zg = np.meshgrid(xs, zs, indexing="xy")
    yg = terrain_height(xg, zg)
    t_verts = np.stack((xg, yg, zg), axis=-1).reshape(-1, 3)

    stride = g + 1
    r_idx = np.arange(g, dtype=np.int32)[:, None]
    c_idx = np.arange(g, dtype=np.int32)[None, :]
    q00 = (r_idx * stride + c_idx).ravel()
    q01 = q00 + 1
    q10 = q00 + stride
    q11 = q10 + 1
    t_quads = np.column_stack((q00, q10, q11, q01))

    # Mossy mottled soil + sunlit emerald clearing center coloring
    q_cen = t_verts[t_quads].mean(axis=1)
    r_clear = np.sqrt(q_cen[:, 0] ** 2 + (q_cen[:, 2] - 1.5) ** 2)
    sunlit = np.exp(-(r_clear**2) / 38.0)
    mottle = 0.5 + 0.5 * np.sin(q_cen[:, 0] * 0.85) * np.cos(q_cen[:, 2] * 0.78)
    t_rgb = np.empty((t_quads.shape[0], 3), dtype=np.float32)
    t_rgb[:, 0] = 36.0 + 26.0 * sunlit + 14.0 * mottle
    t_rgb[:, 1] = 66.0 + 48.0 * sunlit + 22.0 * mottle
    t_rgb[:, 2] = 30.0 + 16.0 * sunlit + 8.0 * mottle
    mb.add_quads(t_verts, t_quads, t_rgb, rim=0.10, bias=0.25)

    # 2) Emergent Mahogany / Kapok Trees w/ Buttress Roots, Boughs & Multi-Tiered Canopy Crowns
    for tr in layout.trunks:
        rng = np.random.default_rng(tr.seed)
        base_y = float(terrain_height(tr.x, tr.z))
        n_r = preset.trunk_rings
        t_pts = np.empty((n_r, 3), dtype=np.float32)
        t_rads = np.empty(n_r, dtype=np.float32)
        lean_x = float(rng.uniform(-0.35, 0.35))
        lean_z = float(rng.uniform(-0.35, 0.35))
        for i in range(n_r):
            u = i / float(n_r - 1)
            t_pts[i] = [
                tr.x + lean_x * (u**1.4),
                base_y - 0.35 + (tr.height + 0.35) * u,
                tr.z + lean_z * (u**1.4),
            ]
            flare = 1.0 + 0.38 * ((1.0 - u) ** 3.2)
            t_rads[i] = _lerp(tr.base_radius, tr.top_radius, u) * flare

        bark_base = (82.0, 60.0, 44.0) if tr.species == "mahogany" else (94.0, 84.0, 68.0)

        def _bark_col(
            u_s: float, theta: float, _ri: int, _si: int, b0: tuple[float, float, float] = bark_base
        ) -> np.ndarray:
            moss = max(0.0, 1.0 - u_s * 2.2) * (0.5 + 0.5 * math.sin(theta * 3.0))
            return np.array(
                [
                    b0[0] * (1.0 - 0.35 * moss) + 40.0 * moss,
                    b0[1] * (1.0 - 0.15 * moss) + 92.0 * moss,
                    b0[2] * (1.0 - 0.35 * moss) + 38.0 * moss,
                ],
                dtype=np.float32,
            )

        mb.add_tube(
            t_pts,
            t_rads,
            sides=preset.trunk_sides,
            rgb_fn_or_color=_bark_col,
            fluting=0.07,
            rim=0.22,
        )

        # Sculpted Kapok / Mahogany buttress roots anchored into the forest floor
        n_but = 5 if tr.species == "kapok" else 4
        for b_i in range(n_but):
            az = (2.0 * math.pi * b_i) / float(n_but) + float(rng.uniform(-0.25, 0.25))
            ca, sa = math.cos(az), math.sin(az)
            b_reach = tr.base_radius * float(rng.uniform(2.1, 2.7))
            b_h = float(rng.uniform(2.1, 3.3))
            b_pts = np.array(
                [
                    [tr.x + ca * tr.base_radius * 0.55, base_y + b_h, tr.z + sa * tr.base_radius * 0.55],
                    [tr.x + ca * b_reach * 0.58, base_y + b_h * 0.36, tr.z + sa * b_reach * 0.58],
                    [tr.x + ca * b_reach, float(terrain_height(tr.x + ca * b_reach, tr.z + sa * b_reach)) - 0.28, tr.z + sa * b_reach],
                ],
                dtype=np.float32,
            )
            mb.add_tube(
                b_pts,
                np.array([tr.base_radius * 0.34, tr.base_radius * 0.28, tr.base_radius * 0.16], dtype=np.float32),
                sides=5,
                rgb_fn_or_color=bark_base,
                rim=0.18,
            )

        # Radiating upper boughs supporting multi-tiered polygonal canopy crowns
        crown_base_y = base_y + tr.height * 0.78
        for k_i in range(preset.canopy_lobes):
            az = (2.0 * math.pi * k_i) / float(preset.canopy_lobes) + float(rng.uniform(-0.3, 0.3))
            ca, sa = math.cos(az), math.sin(az)
            dist_l = float(rng.uniform(1.8, 3.4))
            lobe_y = crown_base_y + float(rng.uniform(0.4, 3.2))
            lx = tr.x + lean_x + ca * dist_l
            lz = tr.z + lean_z + sa * dist_l

            # Upper supporting bough
            bough_pts = np.array(
                [
                    [tr.x + lean_x * 0.85, crown_base_y - 0.7, tr.z + lean_z * 0.85],
                    [(tr.x + lx) * 0.5, (crown_base_y + lobe_y) * 0.5, (tr.z + lz) * 0.5],
                    [lx, lobe_y - 0.4, lz],
                ],
                dtype=np.float32,
            )
            mb.add_tube(
                bough_pts,
                np.array([tr.top_radius * 0.55, tr.top_radius * 0.38, tr.top_radius * 0.22], dtype=np.float32),
                sides=5,
                rgb_fn_or_color=bark_base,
                rim=0.18,
            )

            # Multi-tiered canopy crown foliage cluster
            c_col = (
                float(rng.uniform(26.0, 54.0)),
                float(rng.uniform(92.0, 142.0)),
                float(rng.uniform(36.0, 62.0)),
            )
            mb.add_icosphere_lobe(
                (lx, lobe_y, lz),
                (float(rng.uniform(2.3, 3.3)), float(rng.uniform(1.2, 1.8)), float(rng.uniform(2.3, 3.3))),
                preset.canopy_lat,
                preset.canopy_lon,
                c_col,
                jitter=0.18,
                seed=tr.seed * 17 + k_i,
                rim=0.32,
            )

    # 3) Sunlit Hero Horizontal Mossy Perch Branch spanning the clearing
    b_u = np.linspace(0.0, 1.0, preset.branch_segs + 1, dtype=np.float32)
    b_centers = np.stack([hero_branch_center(float(u)) for u in b_u], axis=0)
    b_radii = np.array([hero_branch_radius(float(u)) for u in b_u], dtype=np.float32)

    def _hero_branch_color(u_s: float, theta: float, _ri: int, _si: int) -> np.ndarray:
        # Lush velvety green moss growing along the top surface of the dark tropical bark
        top_moss = max(0.0, math.cos(theta)) * (0.65 + 0.35 * math.sin(u_s * 22.0))
        return np.array(
            [
                78.0 * (1.0 - 0.50 * top_moss) + 44.0 * top_moss,
                56.0 * (1.0 - 0.25 * top_moss) + 124.0 * top_moss,
                38.0 * (1.0 - 0.45 * top_moss) + 46.0 * top_moss,
            ],
            dtype=np.float32,
        )

    mb.add_tube(
        b_centers,
        b_radii,
        sides=preset.branch_sides,
        rgb_fn_or_color=_hero_branch_color,
        cap_start=True,
        cap_end=True,
        fluting=0.05,
        rim=0.30,
    )

    # Sturdy mossy end-stump anchors where the hero branch roots into left/right banks
    for end_u, end_seed in ((0.0, 501), (1.0, 502)):
        ep = hero_branch_center(end_u)
        gy = float(terrain_height(float(ep[0]), float(ep[2])))
        mb.add_icosphere_lobe(
            (float(ep[0]), gy + 0.18, float(ep[2])),
            (0.95, 0.55, 0.85),
            4,
            7,
            (62.0, 86.0, 44.0),
            jitter=0.16,
            seed=end_seed,
        )

    # 4) Understory Plants: Broad-Leaf Ferns, Monstera/Philodendron Fronds, Shrubs & Fallen Logs
    rng_f = np.random.default_rng(601)
    # Place ferns around clearing flanks, under branch ends, and midground (never blocking camera)
    for i in range(preset.fern_count):
        ang = (2.0 * math.pi * i) / float(preset.fern_count) + float(rng_f.uniform(-0.15, 0.15))
        dist = float(rng_f.uniform(4.2, 11.8))
        fx = dist * math.cos(ang)
        fz = 2.0 + dist * math.sin(ang)
        # Keep foreground camera zone clear of tall plants
        if fz < -2.6 and abs(fx) < 5.0:
            fz = 3.2 + abs(fz) * 0.7
        _add_fern_rosette(mb, fx, fz, scale=float(rng_f.uniform(0.85, 1.35)), preset=preset, seed=620 + i)

    for i in range(preset.monstera_count):
        ang = (2.0 * math.pi * i) / float(preset.monstera_count) + 0.35
        dist = float(rng_f.uniform(5.2, 12.6))
        mx = dist * math.cos(ang)
        mz = 2.4 + dist * math.sin(ang)
        if mz < -2.2 and abs(mx) < 5.5:
            mz = 4.2 + abs(mz) * 0.6
        _add_monstera_clump(mb, mx, mz, scale=float(rng_f.uniform(0.95, 1.45)), seed=740 + i)

    for i in range(preset.shrub_count):
        ang = (2.0 * math.pi * i) / float(preset.shrub_count) + 0.18
        dist = float(rng_f.uniform(6.4, 15.2))
        sx = dist * math.cos(ang)
        sz = 2.6 + dist * math.sin(ang)
        if sz < -1.8 and abs(sx) < 6.2:
            sz = 5.4 + abs(sz) * 0.5
        sy = float(terrain_height(sx, sz)) + 0.38
        mb.add_icosphere_lobe(
            (sx, sy, sz),
            (float(rng_f.uniform(0.85, 1.45)), float(rng_f.uniform(0.55, 0.92)), float(rng_f.uniform(0.85, 1.45))),
            3,
            7,
            (32.0, float(rng_f.uniform(96.0, 128.0)), 44.0),
            jitter=0.20,
            seed=820 + i,
        )

    # Fallen mossy bark logs & mossy floor boulders
    log_specs = (
        ((-4.6, 4.6), (-1.4, 5.8), 0.28),
        ((2.2, 5.4), (5.8, 4.4), 0.26),
        ((-5.2, -0.6), (-3.1, 0.2), 0.22),
        ((3.4, -0.8), (5.6, 0.1), 0.23),
    )
    for l_i, ((x0, z0), (x1, z1), r_log) in enumerate(log_specs):
        pts_l = np.array(
            [
                [x0, float(terrain_height(x0, z0)) + r_log * 0.62, z0],
                [(x0 + x1) * 0.5, float(terrain_height((x0 + x1) * 0.5, (z0 + z1) * 0.5)) + r_log * 0.66, (z0 + z1) * 0.5],
                [x1, float(terrain_height(x1, z1)) + r_log * 0.62, z1],
            ],
            dtype=np.float32,
        )
        mb.add_tube(
            pts_l,
            np.array([r_log, r_log * 0.96, r_log * 0.88], dtype=np.float32),
            sides=8,
            rgb_fn_or_color=(72.0, 56.0, 40.0) if l_i % 2 == 0 else (58.0, 74.0, 42.0),
            cap_start=True,
            cap_end=True,
            fluting=0.06,
        )

    for r_i in range(10):
        rx = float(rng_f.uniform(-6.8, 6.8))
        rz = float(rng_f.uniform(-1.2, 7.2))
        ry = float(terrain_height(rx, rz)) + 0.16
        mb.add_icosphere_lobe(
            (rx, ry, rz),
            (float(rng_f.uniform(0.32, 0.65)), float(rng_f.uniform(0.20, 0.38)), float(rng_f.uniform(0.32, 0.62))),
            3,
            6,
            (72.0, 82.0, 68.0),
            jitter=0.18,
            seed=920 + r_i,
        )

    # Low-profile sunlit clearing ground-cover fern tufts (y <= 0.45m, never obstructing sightlines)
    for g_i in range(max(6, preset.fern_count // 3)):
        gx = float(rng_f.uniform(-4.4, 4.4))
        gz = float(rng_f.uniform(-1.8, 2.2))
        _add_fern_rosette(mb, gx, gz, scale=float(rng_f.uniform(0.42, 0.68)), preset=preset, seed=980 + g_i)

    # 2 sturdy elevated flank perch boughs supporting the perched hornbill & turaco
    for p_i, (_, p_xyz, _, _) in enumerate(layout.perched_birds):
        side_s = -1.0 if p_xyz[0] < 0.0 else 1.0
        px, py, pz = p_xyz
        bough_p = np.array(
            [[side_s * 9.8, py + 0.35, pz - 0.25], [px * 1.08, py + 0.05, pz - 0.05], [px - side_s * 0.35, py - 0.14, pz + 0.10]],
            dtype=np.float32,
        )
        mb.add_tube(
            bough_p,
            np.array([0.22, 0.15, 0.10], dtype=np.float32),
            sides=6,
            rgb_fn_or_color=(76.0, 62.0, 44.0) if p_i == 0 else (84.0, 74.0, 56.0),
            cap_end=True,
        )

    return mb.compile()


# ---------------------------------------------------------------------------
# Camera Orbit, Lighting Moods & Mandatory 3D Collision / Clearance Verifier
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RainforestLighting:
    """Section-reactive humid rainforest atmosphere, sky palette & sunlight direction."""

    sky_top: np.ndarray
    sky_mid: np.ndarray
    sky_hor: np.ndarray
    fog_rgb: np.ndarray
    sun_dir: np.ndarray
    sun_color: np.ndarray
    ambient_color: np.ndarray
    rim_color: np.ndarray
    shaft_rgb: np.ndarray
    shaft_strength: float


def compute_rainforest_lighting(bar_f: float, bass_rms: float, lead_rms: float) -> RainforestLighting:
    """Compute smooth section-driven tropical rainforest lighting across all 120 bars."""
    # Moods across the 6 sections (strictly luminance-safe <= 232):
    # 1-16 Boot-Up: misty dawn emerald -> 17-24 Build: humid golden -> 25-56 Drop I: vivid jungle emerald
    # 57-72 Mist & Canopy: cool misty blue-teal -> 73-104 Drop II: golden-amber boss sunset -> 105-120 Twilight indigo
    keyframes = (
        (1.0, (24, 58, 64), (48, 102, 92), (112, 166, 134), (72, 118, 98), (1.00, 0.96, 0.78), (0.42, 0.56, 0.48), (0.48, 0.88, 0.66), (178, 224, 168), 0.34),
        (20.0, (32, 68, 58), (64, 122, 86), (144, 186, 124), (82, 128, 92), (1.06, 0.96, 0.72), (0.46, 0.58, 0.44), (0.68, 0.92, 0.52), (206, 226, 152), 0.42),
        (36.0, (26, 78, 68), (52, 132, 98), (132, 196, 140), (74, 132, 102), (1.08, 1.00, 0.76), (0.46, 0.62, 0.50), (0.56, 0.96, 0.70), (196, 230, 164), 0.48),
        (64.0, (22, 46, 72), (42, 86, 114), (104, 154, 174), (66, 108, 128), (0.86, 0.94, 1.04), (0.44, 0.54, 0.64), (0.52, 0.82, 0.98), (156, 212, 226), 0.36),
        (86.0, (46, 40, 74), (102, 74, 96), (192, 136, 98), (112, 88, 86), (1.14, 0.88, 0.62), (0.52, 0.46, 0.48), (0.98, 0.68, 0.44), (228, 186, 124), 0.52),
        (114.0, (16, 28, 52), (30, 52, 82), (72, 102, 126), (44, 68, 88), (0.76, 0.82, 0.96), (0.34, 0.42, 0.54), (0.44, 0.72, 0.92), (138, 186, 216), 0.24),
    )

    # Interpolate adjacent keyframes smoothly
    idx = 0
    while idx < len(keyframes) - 2 and bar_f > keyframes[idx + 1][0]:
        idx += 1
    k0 = keyframes[idx]
    k1 = keyframes[min(len(keyframes) - 1, idx + 1)]
    u = _smoothstep(k0[0], k1[0], bar_f)

    def _blend3(a: tuple[float, float, float], b: tuple[float, float, float]) -> np.ndarray:
        return np.array([_lerp(a[j], b[j], u) for j in range(3)], dtype=np.float32)

    sun_dir = _unit(np.array([0.36, 0.84, 0.41], dtype=np.float32))
    shaft_boost = 0.08 * _clamp(bass_rms, 0.0, 1.0) + 0.06 * _clamp(lead_rms, 0.0, 1.0)

    return RainforestLighting(
        sky_top=_blend3(k0[1], k1[1]),
        sky_mid=_blend3(k0[2], k1[2]),
        sky_hor=_blend3(k0[3], k1[3]),
        fog_rgb=_blend3(k0[4], k1[4]),
        sun_dir=sun_dir,
        sun_color=_blend3(k0[5], k1[5]),
        ambient_color=_blend3(k0[6], k1[6]),
        rim_color=_blend3(k0[7], k1[7]),
        shaft_rgb=_blend3(k0[8], k1[8]),
        shaft_strength=float(_lerp(k0[9], k1[9], u) + shaft_boost),
    )


def compute_camera_pose(
    t_sec: float,
    bar_f: float,
    bass_rms: float,
    python_head_pos: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute smooth collision-free camera (pos, target) along the sunlit clearing arc.

    Stays strictly inside the open front viewing amphitheater (``z in [-7.6, -4.4]``,
    ``x in [-4.5, +4.5]``, ``y in [2.1, 3.6]``), safely outside every emergent trunk
    cylinder (``r >= 9.8m``) with an unobstructed sightline to the hero perch branch
    and African rock python.
    """
    # Slow cinematic pan across the clearing front arc
    az = 0.54 * math.sin(t_sec * 0.11 + 0.25)

    # Pull back & lift slightly during Mist & Canopy Breakdown (Bars 57-72) to showcase canopy/birds
    breakdown_w = _smoothstep(55.5, 58.0, bar_f) * (1.0 - _smoothstep(71.5, 73.5, bar_f))
    drop_pull = 0.45 * _clamp(bass_rms, 0.0, 1.0) if (25.0 <= bar_f <= 56.0 or 73.0 <= bar_f <= 104.0) else 0.0

    radius = 7.45 + 1.15 * breakdown_w - drop_pull
    cam_x = radius * math.sin(az)
    cam_z = 1.35 - radius * math.cos(az)
    cam_y = 2.52 + 0.72 * breakdown_w + 0.24 * math.sin(t_sec * 0.17)

    # Ensure strictly above undulating mossy floor
    min_cam_y = float(terrain_height(cam_x, cam_z)) + 1.35
    cam_y = max(cam_y, min_cam_y)
    cam_pos = np.array([cam_x, cam_y, cam_z], dtype=np.float32)

    # Focus smoothly on the sunlit hero branch & python upper body/head
    branch_mid = hero_branch_center(0.54)
    if python_head_pos is not None:
        tgt = branch_mid * np.float32(0.62) + python_head_pos * np.float32(0.38)
    else:
        tgt = branch_mid.copy()
    tgt[1] = np.float32(float(tgt[1]) + 0.22 + 0.55 * breakdown_w)
    return cam_pos, tgt.astype(np.float32)


def _point_to_segment_distance_3d(p: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
    """Minimum Euclidean distance from 3D point p to segment [a, b]."""
    ab = b - a
    denom = float(np.dot(ab, ab))
    if denom < 1e-10:
        return float(np.linalg.norm(p - a))
    t = _clamp(float(np.dot(p - a, ab)) / denom, 0.0, 1.0)
    proj = a + np.float32(t) * ab
    return float(np.linalg.norm(p - proj))


def _segment_to_cylinder_xz_clearance(
    a: np.ndarray, b: np.ndarray, cx: float, cz: float, radius: float
) -> float:
    """Horizontal radial clearance from 3D segment [a, b] to infinite vertical cylinder (cx, cz, radius)."""
    ax, az = float(a[0]), float(a[2])
    bx, bz = float(b[0]), float(b[2])
    dx, dz = bx - ax, bz - az
    denom = dx * dx + dz * dz
    if denom < 1e-10:
        dist = math.hypot(ax - cx, az - cz)
    else:
        t = _clamp(((cx - ax) * dx + (cz - az) * dz) / denom, 0.0, 1.0)
        px = ax + t * dx
        pz = az + t * dz
        dist = math.hypot(px - cx, pz - cz)
    return dist - radius


@dataclass(frozen=True)
class ClearanceReport:
    """Full-timeline 3D collision & sightline verification summary."""

    samples_checked: int
    min_camera_trunk_clearance: float
    min_sightline_trunk_clearance: float
    min_sightline_canopy_clearance: float
    min_sightline_vine_clearance: float
    min_python_terrain_clearance: float
    min_python_branch_clearance: float
    min_bird_trunk_clearance: float
    min_bird_vine_clearance: float
    all_passed: bool


def verify_scene_clearances(  # pylint: disable=too-many-locals
    layout: RainforestLayout = DEFAULT_LAYOUT,
    duration_sec: float = DEFAULT_DURATION_SEC,
    bpm: float = DEFAULT_BPM,
    num_samples: int = 160,
) -> ClearanceReport:
    """Verify zero collisions/blocking across the full song timeline for camera, python & birds."""
    min_cam_trunk = float("inf")
    min_ray_trunk = float("inf")
    min_ray_canopy = float("inf")
    min_ray_vine = float("inf")
    min_py_terrain = float("inf")
    min_py_branch = float("inf")
    min_bird_trunk = float("inf")
    min_bird_vine = float("inf")

    # Pre-sample branch centerline points for fast python-to-branch surface check
    branch_u_grid = np.linspace(0.0, 1.0, 81, dtype=np.float32)
    branch_pts = np.stack([hero_branch_center(float(u)) for u in branch_u_grid], axis=0)
    branch_rads = np.array([hero_branch_radius(float(u)) for u in branch_u_grid], dtype=np.float32)

    vine_u_samples = (0.15, 0.32, 0.50, 0.68, 0.85)
    t_grid = np.linspace(0.0, max(1.0, duration_sec), max(16, num_samples), dtype=np.float32)

    for t_val in t_grid:
        t_sec = float(t_val)
        beat_1x = t_sec * (bpm / 60.0)
        bar_f = 1.0 + beat_1x * 0.25
        bass_rms = 0.72

        # 1) Python spine clearance against terrain & hero perch branch
        py_centers, py_radii, _ = compute_python_spine(32, t_sec, beat_1x, bass_rms, bar_f)
        for i in range(py_centers.shape[0]):
            pt = py_centers[i]
            rp = float(py_radii[i])
            ty = float(terrain_height(float(pt[0]), float(pt[2])))
            min_py_terrain = min(min_py_terrain, float(pt[1]) - (ty + rp))

            # Nearest branch centerline sample
            dists = np.linalg.norm(branch_pts - pt[None, :], axis=1)
            k = int(np.argmin(dists))
            min_py_branch = min(min_py_branch, float(dists[k]) - (float(branch_rads[k]) + rp))

        # 2) Camera position & sightline clearance against trunks, canopy spheres & vines
        cam_pos, cam_tgt = compute_camera_pose(t_sec, bar_f, bass_rms, py_centers[-1])
        for tr in layout.trunks:
            c_dist = math.hypot(float(cam_pos[0]) - tr.x, float(cam_pos[2]) - tr.z) - tr.collision_radius
            min_cam_trunk = min(min_cam_trunk, c_dist)
            r_dist = _segment_to_cylinder_xz_clearance(cam_pos, cam_tgt, tr.x, tr.z, tr.collision_radius)
            min_ray_trunk = min(min_ray_trunk, r_dist)

        for cap in layout.canopies:
            c_pt = np.array([cap.cx, cap.cy, cap.cz], dtype=np.float32)
            d_cap = _point_to_segment_distance_3d(c_pt, cam_pos, cam_tgt) - cap.radius
            min_ray_canopy = min(min_ray_canopy, d_cap)

        # Sample swaying vine mid-points for ray & bird clearance
        vine_pts_now: list[tuple[np.ndarray, float]] = []
        sway_scale = 0.45 + 0.85 * bass_rms
        for vine in layout.vines:
            sx = vine.sway_amp * sway_scale * math.sin(beat_1x * math.pi * 0.5 + vine.phase)
            sz = vine.sway_amp * 0.6 * sway_scale * math.cos(beat_1x * math.pi * 0.5 + vine.phase * 1.3)
            for vu in vine_u_samples:
                vp = vine_point(vine, vu, sx, sz)
                vine_pts_now.append((vp, vine.thickness))
                d_v = _point_to_segment_distance_3d(vp, cam_pos, cam_tgt) - vine.thickness
                min_ray_vine = min(min_ray_vine, d_v)

        # 3) Flying birds radial clearance against every trunk cylinder & hanging vine
        for b_spec in layout.flying_birds:
            b_pos, _, _ = compute_bird_pose(b_spec, t_sec)
            b_rad = 0.45 * b_spec.scale
            for tr in layout.trunks:
                d_bt = math.hypot(float(b_pos[0]) - tr.x, float(b_pos[2]) - tr.z) - (tr.collision_radius + b_rad)
                min_bird_trunk = min(min_bird_trunk, d_bt)
            for vp, vt in vine_pts_now:
                d_bv = float(np.linalg.norm(b_pos - vp)) - (vt + b_rad)
                min_bird_vine = min(min_bird_vine, d_bv)

    passed = (
        min_cam_trunk > 1.2
        and min_ray_trunk > 0.8
        and min_ray_canopy > 0.4
        and min_ray_vine > 0.3
        and min_py_terrain > 0.0
        and min_py_branch > -0.01
        and min_bird_trunk > 0.6
        and min_bird_vine > 0.2
    )
    return ClearanceReport(
        samples_checked=int(t_grid.shape[0]),
        min_camera_trunk_clearance=round(min_cam_trunk, 4),
        min_sightline_trunk_clearance=round(min_ray_trunk, 4),
        min_sightline_canopy_clearance=round(min_ray_canopy, 4),
        min_sightline_vine_clearance=round(min_ray_vine, 4),
        min_python_terrain_clearance=round(min_py_terrain, 4),
        min_python_branch_clearance=round(min_py_branch, 4),
        min_bird_trunk_clearance=round(min_bird_trunk, 4),
        min_bird_vine_clearance=round(min_bird_vine, 4),
        all_passed=passed,
    )


# ---------------------------------------------------------------------------
# Multi-Rate (1x/2x) Audio Feature Extraction & Stem Readers
# ---------------------------------------------------------------------------


@dataclass
class CanopyGlitchAudioData:  # pylint: disable=too-many-instance-attributes
    """Precomputed 1x/2x beat phases and stem-aware RMS/transient envelopes."""

    title_display: str
    duration_sec: float
    total_frames: int
    fps: int
    bpm: float
    total_bars: int
    beat_1x: np.ndarray
    beat_2x: np.ndarray
    bar_float: np.ndarray
    bass_rms: np.ndarray
    drums_rms: np.ndarray
    drums_flux: np.ndarray
    lead_rms: np.ndarray
    lead_flux: np.ndarray
    sparkle_rms: np.ndarray
    high_flux: np.ndarray
    loaded_stems: tuple[str, ...] = ()


def _stem_rms_and_flux(mono: np.ndarray, total_frames: int, sr: int, fps: int) -> tuple[np.ndarray, np.ndarray]:
    """Compute normalized per-frame (rms, positive_flux) from a mono stem."""
    hop = max(1, int(round(sr / float(max(1, fps)))))
    n_smp = mono.shape[0]
    raw = np.zeros(total_frames, dtype=np.float32)
    flux = np.zeros(total_frames, dtype=np.float32)
    prev = 0.0
    for f in range(total_frames):
        s0 = f * hop
        s1 = min(n_smp, s0 + hop)
        if s1 > s0:
            seg = mono[s0:s1]
            val = float(np.sqrt(np.mean(seg * seg)))
            raw[f] = val
            flux[f] = max(0.0, val - prev * 0.68)
            prev = val
    p_r = float(np.percentile(raw, 97.0)) if raw.size else 1.0
    p_f = float(np.percentile(flux, 98.0)) if flux.size else 1.0
    return (
        np.clip(raw / max(1e-6, p_r), 0.0, 1.0).astype(np.float32),
        np.clip(flux / max(1e-6, p_f), 0.0, 1.0).astype(np.float32),
    )


def _smooth_env(arr: np.ndarray, alpha: float = 0.25) -> np.ndarray:
    """One-pole causal smoother for natural organic reactivity."""
    out = np.empty_like(arr, dtype=np.float32)
    cur = 0.0
    a = float(alpha)
    for i, val in enumerate(arr):
        cur = cur + a * (float(val) - cur)
        out[i] = cur
    return out


def extract_canopy_audio_data(  # pylint: disable=too-many-locals
    master_mono: np.ndarray,
    sr: int,
    amap: dict,
    *,
    fps: int = EXPORT_FPS,
    stem_curves: dict[str, tuple[np.ndarray, np.ndarray]] | None = None,
) -> CanopyGlitchAudioData:
    """Compute deterministic 1x/2x envelopes from master.ogg and available stems."""
    v_fps = max(1, int(fps))
    duration_sec = max(0.05, master_mono.shape[0] / float(max(1, sr)))
    total_frames = max(1, int(round(duration_sec * float(v_fps))))
    hop = max(1, int(round(sr / float(v_fps))))
    bpm = float(amap.get("bpm", DEFAULT_BPM))
    total_bars = int(amap.get("total_bars", DEFAULT_TOTAL_BARS))
    title = str(amap.get("title", "Canopy Glitch"))

    t_arr = np.arange(total_frames, dtype=np.float32) / float(v_fps)
    beat_1x = (t_arr * (bpm / 60.0)).astype(np.float32)
    beat_2x = (beat_1x * 2.0).astype(np.float32)
    bar_float = (1.0 + beat_1x * 0.25).astype(np.float32)

    # Fallback spectral bands from master.ogg when stems aren't present
    n_fft = 1024
    win = np.hanning(n_fft).astype(np.float32)
    freqs = np.fft.rfftfreq(n_fft, 1.0 / float(sr))
    m_lo = (freqs >= 30.0) & (freqs <= 180.0)
    m_mid = (freqs > 250.0) & (freqs <= 2600.0)
    m_hi = (freqs > 2600.0) & (freqs <= 14000.0)

    lo_raw = np.zeros(total_frames, dtype=np.float32)
    mid_raw = np.zeros(total_frames, dtype=np.float32)
    hi_raw = np.zeros(total_frames, dtype=np.float32)
    n_smp = master_mono.shape[0]
    for f in range(total_frames):
        s0 = f * hop
        seg = master_mono[s0 : min(n_smp, s0 + n_fft)]
        if seg.shape[0] < n_fft:
            seg = np.pad(seg, (0, n_fft - seg.shape[0]))
        spec = np.abs(np.fft.rfft(seg * win))
        lo_raw[f] = float(np.sqrt(np.mean(spec[m_lo] ** 2)))
        mid_raw[f] = float(np.sqrt(np.mean(spec[m_mid] ** 2)))
        hi_raw[f] = float(np.sqrt(np.mean(spec[m_hi] ** 2)))

    def _norm(x: np.ndarray) -> np.ndarray:
        p = float(np.percentile(x, 97.0)) if x.size else 1.0
        return np.clip(x / max(1e-6, p), 0.0, 1.0).astype(np.float32)

    lo_n, mid_n, hi_n = _norm(lo_raw), _norm(mid_raw), _norm(hi_raw)
    hi_flux_fb = _norm(np.maximum(0.0, np.diff(hi_n, prepend=hi_n[0])))

    stems = stem_curves or {}
    loaded = tuple(sorted(stems.keys()))
    bass_rms = _smooth_env(stems["bass"][0] if "bass" in stems else lo_n, alpha=0.22)
    drums_rms = _smooth_env(stems["drums_dubstep_chip"][0] if "drums_dubstep_chip" in stems else lo_n, alpha=0.30)
    drums_flux = _smooth_env(stems["drums_dubstep_chip"][1] if "drums_dubstep_chip" in stems else hi_flux_fb, alpha=0.45)
    lead_rms = _smooth_env(stems["retro_lead"][0] if "retro_lead" in stems else mid_n, alpha=0.26)
    lead_flux = _smooth_env(stems["retro_lead"][1] if "retro_lead" in stems else hi_flux_fb, alpha=0.45)
    sparkle_rms = _smooth_env(stems["chip_arp_sparkle"][0] if "chip_arp_sparkle" in stems else hi_n, alpha=0.28)
    sparkle_flux = stems["chip_arp_sparkle"][1] if "chip_arp_sparkle" in stems else hi_flux_fb
    high_flux = _smooth_env(
        np.clip(0.45 * drums_flux + 0.35 * lead_flux + 0.45 * sparkle_flux, 0.0, 1.0),
        alpha=0.42,
    )

    return CanopyGlitchAudioData(
        title_display=title,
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
        lead_flux=lead_flux,
        sparkle_rms=sparkle_rms,
        high_flux=high_flux,
        loaded_stems=loaded,
    )


# ---------------------------------------------------------------------------
# High-Detail 3D Rainforest Renderer
# ---------------------------------------------------------------------------


class CanopyGlitchRenderer:  # pylint: disable=too-many-instance-attributes
    """Vectorized NumPy + Pygame flat-shaded 3D African rainforest software renderer."""

    def __init__(
        self,
        pygame_mod: Any,
        audio: CanopyGlitchAudioData,
        *,
        width: int = EXPORT_W,
        height: int = EXPORT_H,
        quality: str = "export",
        layout: RainforestLayout = DEFAULT_LAYOUT,
    ) -> None:
        self.pg = pygame_mod
        self.audio = audio
        self.width = int(width)
        self.height = int(height)
        self.preset = get_quality_preset(quality)
        self.layout = layout

        self._surface = self.pg.Surface((self.width, self.height))
        self._shaft_surf = self.pg.Surface((self.width, self.height), self.pg.SRCALPHA)
        # Render Bayer-dithered humid sky gradient at half-res and smoothscale cleanly (4x faster!)
        self._sky_w = max(64, self.width // 2)
        self._sky_h = max(48, self.height // 2)
        self._sky_surf = self.pg.Surface((self._sky_w, self._sky_h))
        self._bayer = build_bayer_dither_map(self._sky_h, self._sky_w)
        self._sky_y = np.linspace(0.0, 1.0, self._sky_h, dtype=np.float32)[:, None]
        self._sky_x = np.linspace(-1.0, 1.0, self._sky_w, dtype=np.float32)[None, :]
        self._sky_buf = np.empty((self._sky_h, self._sky_w, 3), dtype=np.float32)
        self._sky_u8 = np.empty((self._sky_h, self._sky_w, 3), dtype=np.uint8)

        # Pre-compile static rainforest environment ONCE for fast frame rendering
        self.static_mesh = build_static_rainforest_scene(self.layout, self.preset)
        self.last_triangle_count: int = self.static_mesh.tri_count
        self.last_bar: float = 1.0

    def _render_sky_backdrop(self, lighting: RainforestLighting, cam_rot: np.ndarray) -> None:
        """Render 4x4 Bayer-dithered humid canopy sky & misty atmospheric gradient."""
        pitch_y = float(cam_rot[2, 1])
        hor_v = _clamp(0.54 + pitch_y * 0.52, 0.22, 0.84)
        y = self._sky_y

        t_up = np.clip(y / max(0.05, hor_v), 0.0, 1.0)
        w1 = np.clip(t_up * 2.0, 0.0, 1.0)[:, :, None]
        w2 = np.clip((t_up - 0.5) * 2.0, 0.0, 1.0)[:, :, None]
        upper = lighting.sky_top[None, None, :] * (1.0 - w1) + lighting.sky_mid[None, None, :] * w1
        sky_col = upper * (1.0 - w2) + lighting.sky_hor[None, None, :] * w2

        below = np.clip((y - hor_v) / max(0.05, 1.0 - hor_v), 0.0, 1.0)[:, :, None]
        g_col = lighting.fog_rgb[None, None, :] * np.float32(0.52)
        grad = np.where(
            y[:, :, None] <= hor_v,
            sky_col,
            lighting.sky_hor[None, None, :] * (1.0 - below) + g_col * below,
        )
        self._sky_buf[:] = grad

        # Soft sunlit canopy sky-well glow
        sun_cam = lighting.sun_dir @ cam_rot.T
        if float(sun_cam[2]) > 0.05:
            sx = float(sun_cam[0] / max(0.25, float(sun_cam[2]))) * 0.72
            sy = 0.5 - float(sun_cam[1] / max(0.25, float(sun_cam[2]))) * 0.72
            dx = (self._sky_x - sx) * (self.width / float(self.height))
            dy = (self._sky_y - sy) * 2.0
            r2 = dx * dx + dy * dy
            halo = np.exp(-r2 * 4.5) * 0.34
            self._sky_buf += halo[:, :, None] * lighting.shaft_rgb[None, None, :]

        self._sky_buf += self._bayer[:, :, None]
        np.clip(self._sky_buf, 0.0, 232.0, out=self._sky_buf)
        np.copyto(self._sky_u8, self._sky_buf, casting="unsafe")
        self.pg.surfarray.blit_array(self._sky_surf, np.transpose(self._sky_u8, (1, 0, 2)))
        self.pg.transform.smoothscale(self._sky_surf, (self.width, self.height), self._surface)

    def _draw_light_shafts(self, lighting: RainforestLighting, t_sec: float, bass_rms: float) -> None:
        """Overlay soft vertically-fading dappled sunlight shafts pouring through canopy gaps."""
        alpha_total = _clamp(lighting.shaft_strength * (30.0 + 16.0 * bass_rms), 8.0, 40.0)
        if alpha_total <= 4.0:
            return
        self._shaft_surf.fill((0, 0, 0, 0))
        sr, sg, sb = int(lighting.shaft_rgb[0]), int(lighting.shaft_rgb[1]), int(lighting.shaft_rgb[2])
        w, h = self.width, self.height
        sway = math.sin(t_sec * 0.35) * (w * 0.015)

        # Layer 4 soft-fading depth slices per shaft so shafts dissolve smoothly into mist (no hard bottom cut!)
        layer_h_fracs = (0.42, 0.62, 0.80, 1.02)
        layer_alpha = max(2, int(round(alpha_total / float(len(layer_h_fracs)))))
        for idx, (top_frac, width_frac) in enumerate(((0.22, 0.09), (0.46, 0.12), (0.70, 0.08))):
            tx = w * top_frac + sway * (1.0 + 0.2 * idx)
            bw = w * width_frac
            slant = w * 0.18
            for hf in layer_h_fracs:
                by = int(h * hf)
                bx = tx + slant * hf
                pts = (
                    (int(tx - bw * 0.45), 0),
                    (int(tx + bw * 0.45), 0),
                    (int(bx + bw * (0.45 + 0.55 * hf)), by),
                    (int(bx - bw * (0.45 + 0.28 * hf)), by),
                )
                self.pg.draw.polygon(self._shaft_surf, (sr, sg, sb, layer_alpha), pts)
        self._surface.blit(self._shaft_surf, (0, 0))

    def build_dynamic_mesh(self, frame_idx: int) -> tuple[MeshData, np.ndarray]:  # pylint: disable=too-many-locals
        """Build per-frame animated vines, python, gliding/perched birds & insects."""
        f = max(0, min(self.audio.total_frames - 1, int(frame_idx)))
        t_sec = f / float(self.audio.fps)
        beat_1x = float(self.audio.beat_1x[f])
        beat_2x = float(self.audio.beat_2x[f])
        bar_f = float(self.audio.bar_float[f])
        bass_rms = float(self.audio.bass_rms[f])
        lead_rms = float(self.audio.lead_rms[f])
        sparkle_rms = float(self.audio.sparkle_rms[f])
        high_flux = float(self.audio.high_flux[f])
        transient_2x = float(
            _clamp(0.55 * float(self.audio.drums_flux[f]) + 0.55 * float(self.audio.lead_flux[f]), 0.0, 1.0)
        )

        dyn = MeshBuilder()

        # 1) Sweeping catenary liana vines swaying to 1x beat + bass RMS
        dyn.add_mesh(build_swaying_vines_mesh(self.layout, self.preset, beat_1x, bass_rms))

        # 2) High-detail articulated African rock python
        py_mesh, head_pos = build_python_mesh(
            self.preset, t_sec, beat_1x, bass_rms, transient_2x, bar_f
        )
        dyn.add_mesh(py_mesh)

        # 3) Articulated gliding tropical birds (flapping faster on 2x lead/arp bursts)
        burst_flap = 1.0 + 0.65 * _clamp(lead_rms * 0.6 + sparkle_rms * 0.6 + high_flux * 0.4, 0.0, 1.0)
        for b_i, b_spec in enumerate(self.layout.flying_birds):
            b_pos, b_fwd, bank = compute_bird_pose(b_spec, t_sec)
            world_up = np.array([0.0, 1.0, 0.0], dtype=np.float32)
            b_right = _unit(np.cross(world_up, b_fwd))
            b_up = _unit(np.cross(b_fwd, b_right))
            b_rot = np.column_stack((b_right, b_up, b_fwd)).astype(np.float32) @ _rot_z(bank)

            flap_phase = beat_2x * math.pi * (0.9 + 0.12 * (b_i % 3)) * burst_flap + b_i * 1.4
            flap_ang = 0.58 * math.sin(flap_phase)
            bird_m = build_bird_mesh(b_spec.species, flap_angle=flap_ang, scale=b_spec.scale)
            dyn.add_mesh(bird_m, pos=b_pos, rot=b_rot)

        # 4) Perched hornbill & turaco fluttering gently on 2x bursts
        for p_i, (sp_name, p_xyz, p_yaw, p_scale) in enumerate(self.layout.perched_birds):
            flutter = 0.08 + 0.34 * high_flux * abs(math.sin(beat_2x * math.pi + p_i))
            bob_y = 0.03 * math.sin(beat_1x * math.pi + p_i)
            p_rot = _rot_y(p_yaw + 0.14 * math.sin(t_sec * 0.9 + p_i))
            bird_m = build_bird_mesh(sp_name, flap_angle=-0.42 + flutter, scale=p_scale)
            dyn.add_mesh(bird_m, pos=(p_xyz[0], p_xyz[1] + bob_y, p_xyz[2]), rot=p_rot)

        # 5) Flocking glowing fireflies/beetles & fluttering forest butterflies
        dyn.add_mesh(build_insects_mesh(self.preset, t_sec, beat_2x, high_flux, sparkle_rms))

        return dyn.compile(), head_pos

    def render_frame(self, frame_idx: int) -> Any:  # pylint: disable=too-many-locals,too-many-statements
        """Render frame_idx to self._surface via vectorized NumPy transform, lighting & painter sort."""
        f = max(0, min(self.audio.total_frames - 1, int(frame_idx)))
        t_sec = f / float(self.audio.fps)
        bar_f = float(self.audio.bar_float[f])
        bass_rms = float(self.audio.bass_rms[f])
        lead_rms = float(self.audio.lead_rms[f])
        self.last_bar = bar_f

        dyn_mesh, head_pos = self.build_dynamic_mesh(f)
        self.last_triangle_count = self.static_mesh.tri_count + dyn_mesh.tri_count
        lighting = compute_rainforest_lighting(bar_f, bass_rms, lead_rms)
        cam_pos, cam_target = compute_camera_pose(t_sec, bar_f, bass_rms, head_pos)

        # Build orthonormal look-at camera basis
        fwd = _unit(cam_target - cam_pos)
        up_w = np.array([0.0, 1.0, 0.0], dtype=np.float32)
        right = _unit(np.cross(up_w, fwd))
        up = _unit(np.cross(fwd, right))
        cam_rot = np.stack((right, up, fwd), axis=0).astype(np.float32)

        # 1) 4x4 Bayer-dithered humid sky & mist gradient
        self._render_sky_backdrop(lighting, cam_rot)

        # 2) Concatenate pre-compiled static rainforest + dynamic animated rigs
        st = self.static_mesh
        v_off = st.verts.shape[0]
        if dyn_mesh.tri_count > 0:
            verts = np.vstack((st.verts, dyn_mesh.verts))
            faces = np.vstack((st.faces, dyn_mesh.faces + v_off))
            normals = np.vstack((st.normals, dyn_mesh.normals))
            rgb = np.vstack((st.rgb, dyn_mesh.rgb))
            emissive = np.concatenate((st.emissive, dyn_mesh.emissive))
            dbl = np.concatenate((st.double_sided, dyn_mesh.double_sided))
            rim_w = np.concatenate((st.rim, dyn_mesh.rim))
            bias_w = np.concatenate((st.bias, dyn_mesh.bias))
        else:
            verts, faces, normals, rgb = st.verts, st.faces, st.normals, st.rgb
            emissive, dbl, rim_w, bias_w = st.emissive, st.double_sided, st.rim, st.bias

        # 3) Transform to camera space + near-plane & world-space backface culling
        cam_v = (verts - cam_pos[None, :]) @ cam_rot.T
        tri_c = cam_v[faces]  # (F, 3, 3)
        valid = tri_c[:, :, 2].min(axis=1) > 0.35

        w_v0 = verts[faces[:, 0]]
        view_vec = cam_pos[None, :] - w_v0
        facing = np.sum(normals * view_vec, axis=1) > -0.02
        valid &= dbl | facing

        if np.any(valid):
            tri_c = tri_c[valid]
            w_tri = verts[faces[valid]]
            norms = normals[valid]
            cols = rgb[valid]
            emis = emissive[valid]
            rims = rim_w[valid]
            biases = bias_w[valid]

            focal = float(self.height) * 0.88
            zs = tri_c[:, :, 2]
            inv_z = focal / zs
            sx = tri_c[:, :, 0] * inv_z + (self.width * 0.5)
            sy = -tri_c[:, :, 1] * inv_z + (self.height * 0.5)

            in_view = (
                (sx.max(axis=1) >= -8.0)
                & (sx.min(axis=1) <= self.width + 8.0)
                & (sy.max(axis=1) >= -8.0)
                & (sy.min(axis=1) <= self.height + 8.0)
            )
            if np.any(in_view):
                tri_c = tri_c[in_view]
                w_tri = w_tri[in_view]
                norms = norms[in_view]
                cols = cols[in_view]
                emis = emis[in_view]
                rims = rims[in_view]
                biases = biases[in_view]
                sx_i = np.rint(sx[in_view]).astype(np.int32)
                sy_i = np.rint(sy[in_view]).astype(np.int32)

                # 4) Vectorized humid canopy shading: directional sun + hemisphere + fresnel rim
                centers = w_tri.mean(axis=1)
                ndotl = np.maximum(0.0, norms @ lighting.sun_dir)
                sky_hemi = np.clip(0.5 + 0.5 * norms[:, 1], 0.0, 1.0)
                light_acc = (
                    lighting.ambient_color[None, :] * (0.64 + 0.36 * sky_hemi)[:, None]
                    + lighting.sun_color[None, :] * (0.78 * ndotl)[:, None]
                )

                to_cam = cam_pos[None, :] - centers
                to_cam /= np.maximum(1e-5, np.linalg.norm(to_cam, axis=1, keepdims=True))
                fresnel = np.power(np.clip(1.0 - np.abs(np.sum(norms * to_cam, axis=1)), 0.0, 1.0), 2.1)
                light_acc += (fresnel * rims * 0.45)[:, None] * lighting.rim_color[None, :]

                lit = np.where(emis[:, None], cols, cols * light_acc)

                # Humid misty rainforest depth fog
                depths = tri_c[:, :, 2].mean(axis=1)
                fog_f = np.clip((depths - 12.0) / 30.0, 0.0, 0.64)[:, None]
                fog_f = np.where(emis[:, None], fog_f * 0.14, fog_f)
                final_rgb = np.clip(
                    lit * (1.0 - fog_f) + lighting.fog_rgb[None, :] * fog_f, 0.0, 235.0
                ).astype(np.uint8)

                # Back-to-front painter's sort (fast Python list zip avoiding per-tri NumPy scalar overhead)
                order = np.argsort(-(depths + biases))
                pts_ordered = np.stack((sx_i[order], sy_i[order]), axis=2).tolist()
                cols_ordered = final_rgb[order].tolist()
                draw_poly = self.pg.draw.polygon
                surf = self._surface
                for col_t, tri_pts in zip(cols_ordered, pts_ordered):
                    draw_poly(surf, col_t, tri_pts)

        # 5) Soft sunlit volumetric shafts filtering down through canopy sky-well
        self._draw_light_shafts(lighting, t_sec, bass_rms)
        return self._surface


# ---------------------------------------------------------------------------
# Pipeline Loader, Interactive Preview & Deterministic Offline MP4 Export
# ---------------------------------------------------------------------------


def _load_canopy_pipeline(  # pylint: disable=too-many-arguments,too-many-positional-arguments,too-many-locals
    pygame_mod: Any,
    track_name: str,
    width: int,
    height: int,
    fps: int,
    quality: str,
    keep_stereo: bool = True,
) -> tuple[CanopyGlitchRenderer, np.ndarray | None, int, Path]:
    """Load master.ogg, arrangement_map.json & available stems; construct 3D renderer."""
    audio_path = track_master_ogg(track_name)
    map_path = track_map_path(track_name)
    if not audio_path.exists() or not map_path.exists():
        raise FileNotFoundError(
            f"Missing rendered audio/map for '{track_name}'. "
            f"Run: python3 main.py --track {track_name} --stems"
        )

    stereo, mono, sr = load_audio_stereo_and_mono(audio_path, sample_rate=SAMPLE_RATE)
    if not keep_stereo:
        stereo = None
    with map_path.open("r", encoding="utf-8") as fh:
        amap = json.load(fh)

    dur_sec = max(0.05, mono.shape[0] / float(sr))
    total_frames = max(1, int(round(dur_sec * fps)))
    out_dir = track_output_dir(track_name)
    stem_curves: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for key, candidates in STEM_FILES.items():
        for fname in candidates:
            spath = out_dir / fname
            if spath.exists():
                _, smono, _ = load_audio_stereo_and_mono(spath, sample_rate=sr)
                stem_curves[key] = _stem_rms_and_flux(smono, total_frames, sr, fps)
                del smono
                break

    audio_data = extract_canopy_audio_data(mono, sr, amap, fps=fps, stem_curves=stem_curves)
    del mono
    renderer = CanopyGlitchRenderer(pygame_mod, audio_data, width=width, height=height, quality=quality)
    return renderer, stereo, sr, audio_path


def run_visualizer(  # pylint: disable=too-many-arguments,too-many-positional-arguments,too-many-locals
    track_name: str = DEFAULT_TRACK_NAME,
    width: int = PREVIEW_W,
    height: int = PREVIEW_H,
    fps: int = PREVIEW_FPS,
    quality: str = "preview",
) -> int:
    """Launch interactive live 3D Canopy Glitch rainforest preview synced to master.ogg."""
    # pylint: disable=import-outside-toplevel,no-member
    import pygame

    from player import Deck

    try:
        pygame.mixer.pre_init(SAMPLE_RATE, -16, 2, 1024)
        pygame.init()
        renderer, stereo, sr, _ = _load_canopy_pipeline(
            pygame, track_name, width=width, height=height, fps=fps, quality=quality
        )
    except FileNotFoundError as exc:
        print(exc)
        return 1

    screen = pygame.display.set_mode((width, height))
    pygame.display.set_caption(f"{renderer.audio.title_display} — 3D Rainforest ({quality})")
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
                    deck.seek_seconds(
                        min(renderer.audio.duration_sec - 0.1, deck.current_sample() / float(sr) + 5.0)
                    )

        cur_sample = deck.current_sample()
        if deck.playing and cur_sample >= deck.total:
            deck.pause()
            deck.pos = 0
        frame_idx = min(renderer.audio.total_frames - 1, int((cur_sample / float(sr)) * fps))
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
    """Deterministically render 1280x960 @ 30 FPS high-detail 3D MP4 muxed with master.ogg."""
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
        renderer, _, _, audio_path = _load_canopy_pipeline(
            pygame, track_name, width=width, height=height, fps=fps, quality=quality, keep_stereo=False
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
        f"stems={len(renderer.audio.loaded_stems)}, {total_frames} frames / "
        f"{format_timestamp(total_frames / float(fps))})..."
    )
    t_start = time.monotonic()

    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
        assert proc.stdin is not None
        try:
            for frame_idx in range(total_frames):
                canvas = renderer.render_frame(frame_idx)
                proc.stdin.write(pygame.image.tobytes(canvas, "RGB"))
                if frame_idx % 60 == 0 or frame_idx == total_frames - 1:
                    done = frame_idx + 1
                    pct = 100.0 * done / float(total_frames)
                    elapsed = max(0.001, time.monotonic() - t_start)
                    fps_rate = done / elapsed
                    eta = (total_frames - done) / max(0.1, fps_rate)
                    sys.stdout.write(
                        f"\r  [{pct:5.1f}%] {done:4d}/{total_frames}  {fps_rate:5.1f} fps  "
                        f"tris={renderer.last_triangle_count:,}  ETA {int(eta):3d}s "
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
    print(f"Wrote video: {mp4_path} ({size_mb:.1f} MB) in {time.monotonic() - t_start:.1f}s")
    return 0


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="High-detail offline 3D African rainforest visualizer for Canopy Glitch."
    )
    parser.add_argument("--track", default=DEFAULT_TRACK_NAME, help=f"Track name (default: {DEFAULT_TRACK_NAME})")
    parser.add_argument("--fps", type=int, default=None, help="Target FPS (default: 30).")
    parser.add_argument("--width", type=int, default=None, help="Output width.")
    parser.add_argument("--height", type=int, default=None, help="Output height.")
    parser.add_argument(
        "--quality",
        choices=("auto", "preview", "export", "ultra"),
        default="auto",
        help="Mesh detail preset (default: auto -> preview live, export video).",
    )
    parser.add_argument("--preview", action="store_true", help="Launch interactive preview window.")
    parser.add_argument(
        "--export-video",
        "--render-video",
        dest="export_video",
        action="store_true",
        help="Export deterministic high-detail MP4 via ffmpeg.",
    )
    parser.add_argument("--output", type=Path, default=None, help="Optional MP4 output path.")
    parser.add_argument("--duration", "--max-duration", dest="duration", type=float, default=None, help="Optional duration cap in seconds.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for visualizer_canopy_glitch.py."""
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
    "BirdFlightSpec",
    "CanopyGlitchAudioData",
    "CanopyGlitchRenderer",
    "CanopySphere",
    "ClearanceReport",
    "DEFAULT_BPM",
    "DEFAULT_DURATION_SEC",
    "DEFAULT_LAYOUT",
    "DEFAULT_TOTAL_BARS",
    "DEFAULT_TRACK_NAME",
    "EXPORT_FPS",
    "EXPORT_H",
    "EXPORT_W",
    "MeshBuilder",
    "MeshData",
    "PREVIEW_FPS",
    "PREVIEW_H",
    "PREVIEW_W",
    "QUALITY_PRESETS",
    "QualityPreset",
    "RainforestLayout",
    "RainforestLighting",
    "STEM_FILES",
    "TrunkVolume",
    "VineCatenary",
    "build_bayer_dither_map",
    "build_bird_mesh",
    "build_insects_mesh",
    "build_python_mesh",
    "build_rainforest_layout",
    "build_static_rainforest_scene",
    "build_swaying_vines_mesh",
    "compute_bird_pose",
    "compute_camera_pose",
    "compute_python_spine",
    "compute_rainforest_lighting",
    "export_video",
    "extract_canopy_audio_data",
    "get_quality_preset",
    "hero_branch_center",
    "hero_branch_frame",
    "hero_branch_radius",
    "main",
    "python_body_radius",
    "run_visualizer",
    "terrain_height",
    "verify_scene_clearances",
    "vine_point",
]


if __name__ == "__main__":
    sys.exit(main())
