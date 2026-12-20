#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright 2026 Dustin Massop
"""3D Nature-Portal Odyssey visualizer & MP4 exporter for ``meridian_odyssey`` (9:00).

Pure NumPy + Pygame flat-shaded 3D software renderer (480x360 native -> 960x720 live /
1280x960 @ 30 FPS H.264 MP4) with 4x4 ordered Bayer sky dithering, pre-compiled static
biome scenes, multi-rate (1x/2x) audio-reactive motion, and 7 seamless foreground-object
portal transitions traversing 8 nature biomes synced to ``arrangement_map.json``:

  1. Pacific Northwest Misty Forest -> Red Canyon Desert (cedar bark fissure -> slot arch)
  2. Red Canyon Desert -> Alpine Glacial Peak (quartz/obsidian facet -> ice cave)
  3. Alpine Glacial Peak -> Deep Kelp Ocean (meltwater crack -> turquoise kelp sunbeams)
  4. Deep Kelp Ocean -> Volcanic Basalt Coast (air bubble/vent -> basalt fumarole stacks)
  5. Volcanic Basalt Coast -> Bioluminescent Rainforest (glowing ember -> firefly ferns)
  6. Bioluminescent Rainforest -> Highland Savanna (golden raindrop -> sunrise grass)
  7. Highland Savanna -> Pacific Coast Return (horizon sun ring -> moonlit coastal meadow)
"""
# pylint: disable=too-many-lines,no-member,line-too-long,too-many-locals,too-many-branches,too-many-statements,too-many-arguments,too-many-positional-arguments,too-many-instance-attributes,too-many-return-statements,too-few-public-methods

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
# Constants, Resolutions & Biome Schedule
# ---------------------------------------------------------------------------

DEFAULT_TRACK_NAME: str = "meridian_odyssey"
NATIVE_W: int = 480
NATIVE_H: int = 360
PREVIEW_W: int = 960
PREVIEW_H: int = 720
PREVIEW_FPS: int = 30
EXPORT_W: int = 1280
EXPORT_H: int = 960
EXPORT_FPS: int = 30
DEFAULT_DURATION_SEC: float = 540.0

BIOME_NAMES: tuple[str, ...] = (
    "misty_forest",
    "red_canyon",
    "glacial_peak",
    "kelp_ocean",
    "volcanic_coast",
    "biolum_rainforest",
    "highland_savanna",
    "pacific_coast_return",
)

STEM_FILES: dict[str, tuple[str, ...]] = {
    "bass": ("stem_bass.ogg", "stem_sub_bass.ogg"),
    "drums": ("stem_drums_hybrid.ogg",),
    "keys": ("stem_keys_plucks.ogg",),
    "cello": ("stem_strings_cello.ogg",),
    "lead": ("stem_lead_hooks.ogg",),
    "pads": ("stem_choir_pads.ogg",),
}

# Portal transition window parameters (seconds around boundary center_sec)
PORTAL_ZOOM_IN_SEC: float = 2.6
PORTAL_WIPE_HALF_SEC: float = 0.55
PORTAL_EXIT_HOLD_SEC: float = 2.5


# ---------------------------------------------------------------------------
# Math Utilities, 4x4 Bayer Dithering & Pre-Compiled 3D Mesh Builder
# ---------------------------------------------------------------------------


def _clamp(val: float, lo: float, hi: float) -> float:
    return lo if val < lo else (hi if val > hi else val)


def _lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


def _smoothstep(edge0: float, edge1: float, x: float) -> float:
    if abs(edge1 - edge0) < 1e-9:
        return 1.0 if x >= edge1 else 0.0
    t = _clamp((x - edge0) / (edge1 - edge0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _unit(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return (v / n).astype(np.float32) if n > 1e-8 else np.array([0.0, 1.0, 0.0], dtype=np.float32)


def build_bayer_dither_map(height: int, width: int) -> np.ndarray:
    """Build zero-mean 4x4 ordered Bayer dithering matrix tiled to (H, W)."""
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
    ) * 2.4
    tiled = np.tile(bayer4, (height // 4 + 1, width // 4 + 1))
    return tiled[:height, :width].astype(np.float32)


@dataclass(frozen=True)
class MeshData:
    """Pre-compiled contiguous 3D triangle mesh for fast NumPy transform & shading."""

    verts: np.ndarray        # (V, 3) float32
    faces: np.ndarray        # (F, 3) int32
    normals: np.ndarray      # (F, 3) float32
    rgb: np.ndarray          # (F, 3) float32 (0..255)
    emissive: np.ndarray     # (F,) bool
    double_sided: np.ndarray # (F,) bool
    bias: np.ndarray         # (F,) float32

    @property
    def tri_count(self) -> int:
        """Return number of triangles in this mesh."""
        return int(self.faces.shape[0])


class MeshBuilder:
    """Fast procedural low-poly 3D mesh builder compiling to contiguous MeshData."""

    def __init__(self) -> None:
        self._verts: list[np.ndarray] = []
        self._faces: list[np.ndarray] = []
        self._rgb: list[np.ndarray] = []
        self._emissive: list[np.ndarray] = []
        self._double_sided: list[np.ndarray] = []
        self._bias: list[np.ndarray] = []
        self._v_count: int = 0

    def add_triangles(
        self,
        verts: np.ndarray,
        faces: np.ndarray,
        rgb: np.ndarray | tuple[float, float, float],
        *,
        emissive: bool = False,
        double_sided: bool = False,
        bias: float = 0.0,
    ) -> None:
        """Append vertices and triangle indices with per-face color/flags."""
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
        self._bias.append(np.full(nf, bias, dtype=np.float32))

    def add_quads(
        self,
        verts: np.ndarray,
        quads: np.ndarray,
        rgb: np.ndarray | tuple[float, float, float],
        *,
        emissive: bool = False,
        double_sided: bool = False,
        bias: float = 0.0,
    ) -> None:
        """Triangulate (Q, 4) quads into 2*Q triangles and append."""
        q = np.asarray(quads, dtype=np.int32)
        if q.shape[0] == 0:
            return
        faces = np.vstack((q[:, [0, 1, 2]], q[:, [0, 2, 3]]))
        rgb_arr = np.asarray(rgb, dtype=np.float32)
        if rgb_arr.ndim == 2:
            rgb_arr = np.vstack((rgb_arr, rgb_arr))
        self.add_triangles(verts, faces, rgb_arr, emissive=emissive, double_sided=double_sided, bias=bias)

    def add_box(
        self,
        center: tuple[float, float, float],
        size: tuple[float, float, float],
        rgb: tuple[float, float, float],
        *,
        yaw: float = 0.0,
        emissive: bool = False,
        bias: float = 0.0,
    ) -> None:
        """Append an oriented rectangular prism."""
        hx, hy, hz = size[0] * 0.5, size[1] * 0.5, size[2] * 0.5
        local = np.array(
            [
                [-hx, -hy, -hz], [hx, -hy, -hz], [hx, hy, -hz], [-hx, hy, -hz],
                [-hx, -hy, hz], [hx, -hy, hz], [hx, hy, hz], [-hx, hy, hz],
            ],
            dtype=np.float32,
        )
        if abs(yaw) > 1e-5:
            c, s = math.cos(yaw), math.sin(yaw)
            rot = np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float32)
            local = local @ rot.T
        verts = local + np.array(center, dtype=np.float32)[None, :]
        quads = np.array(
            [
                [0, 3, 2, 1], [4, 5, 6, 7],
                [0, 1, 5, 4], [2, 3, 7, 6],
                [1, 2, 6, 5], [0, 4, 7, 3],
            ],
            dtype=np.int32,
        )
        self.add_quads(verts, quads, rgb, emissive=emissive, bias=bias)

    def add_cylinder(
        self,
        p0: tuple[float, float, float],
        p1: tuple[float, float, float],
        r0: float,
        r1: float,
        sides: int,
        rgb: tuple[float, float, float],
        *,
        cap_top: bool = True,
        emissive: bool = False,
        double_sided: bool = False,
        bias: float = 0.0,
    ) -> None:
        """Append a tapered vertical/tilted prism cylinder from p0 to p1."""
        a = np.array(p0, dtype=np.float32)
        b = np.array(p1, dtype=np.float32)
        axis = b - a
        if float(np.linalg.norm(axis)) < 1e-5 or sides < 3:
            return
        t_vec = _unit(axis)
        ref = np.array([1.0, 0.0, 0.0], dtype=np.float32) if abs(float(t_vec[1])) > 0.9 else np.array([0.0, 1.0, 0.0], dtype=np.float32)
        u_vec = _unit(np.cross(t_vec, ref))
        v_vec = _unit(np.cross(t_vec, u_vec))
        ang = np.linspace(0.0, 2.0 * math.pi, sides, endpoint=False, dtype=np.float32)
        ca, sa = np.cos(ang), np.sin(ang)
        ring0 = a[None, :] + (r0 * ca)[:, None] * u_vec[None, :] + (r0 * sa)[:, None] * v_vec[None, :]
        ring1 = b[None, :] + (r1 * ca)[:, None] * u_vec[None, :] + (r1 * sa)[:, None] * v_vec[None, :]
        verts = np.vstack((ring0, ring1, b[None, :])) if cap_top else np.vstack((ring0, ring1))
        idx = np.arange(sides, dtype=np.int32)
        nxt = (idx + 1) % sides
        quads = np.stack((idx, nxt, sides + nxt, sides + idx), axis=1)
        self.add_quads(verts, quads, rgb, emissive=emissive, double_sided=double_sided, bias=bias)
        if cap_top and r1 > 1e-4:
            top_c = 2 * sides
            tris = np.stack((sides + idx, sides + nxt, np.full(sides, top_c, dtype=np.int32)), axis=1)
            self.add_triangles(verts, tris, rgb, emissive=emissive, double_sided=double_sided, bias=bias)

    def add_icosa_rock(
        self,
        center: tuple[float, float, float],
        scale: tuple[float, float, float],
        rgb: tuple[float, float, float],
        *,
        rng: np.random.Generator,
        jitter: float = 0.22,
        emissive: bool = False,
        bias: float = 0.0,
    ) -> None:
        """Append a faceted low-poly rock/boulder/crystal based on a jittered octahedron/icosahedron."""
        phi = (1.0 + math.sqrt(5.0)) * 0.5
        base_v = np.array(
            [
                [-1, phi, 0], [1, phi, 0], [-1, -phi, 0], [1, -phi, 0],
                [0, -1, phi], [0, 1, phi], [0, -1, -phi], [0, 1, -phi],
                [phi, 0, -1], [phi, 0, 1], [-phi, 0, -1], [-phi, 0, 1],
            ],
            dtype=np.float32,
        )
        base_v /= np.linalg.norm(base_v, axis=1, keepdims=True)
        if jitter > 0.0:
            base_v *= (1.0 + rng.uniform(-jitter, jitter, size=(12, 1))).astype(np.float32)
        verts = base_v * np.array(scale, dtype=np.float32)[None, :] + np.array(center, dtype=np.float32)[None, :]
        faces = np.array(
            [
                [0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11],
                [1, 5, 9], [5, 11, 4], [11, 10, 2], [10, 7, 6], [7, 1, 8],
                [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9],
                [4, 9, 5], [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1],
            ],
            dtype=np.int32,
        )
        cols = np.clip(
            np.array(rgb, dtype=np.float32)[None, :] + rng.uniform(-12.0, 12.0, size=(20, 3)).astype(np.float32),
            0.0,
            255.0,
        )
        self.add_triangles(verts, faces, cols, emissive=emissive, bias=bias)

    def add_terrain_grid(
        self,
        xs: np.ndarray,
        zs: np.ndarray,
        heights: np.ndarray,
        rgb_grid: np.ndarray,
        *,
        double_sided: bool = False,
        bias: float = 0.0,
    ) -> None:
        """Append a triangulated terrain heightfield (nx, nz)."""
        nx, nz = heights.shape
        gx, gz = np.meshgrid(xs, zs, indexing="ij")
        verts = np.stack((gx, heights, gz), axis=-1).reshape(-1, 3).astype(np.float32)
        ix = np.arange(nx - 1, dtype=np.int32)[:, None]
        iz = np.arange(nz - 1, dtype=np.int32)[None, :]
        i00 = (ix * nz + iz).ravel()
        i10 = ((ix + 1) * nz + iz).ravel()
        i11 = ((ix + 1) * nz + (iz + 1)).ravel()
        i01 = (ix * nz + (iz + 1)).ravel()
        quads = np.stack((i00, i01, i11, i10), axis=1)
        cols = rgb_grid[: nx - 1, : nz - 1].reshape(-1, 3).astype(np.float32)
        self.add_quads(verts, quads, cols, double_sided=double_sided, bias=bias)

    def add_organic_cone(
        self,
        p0: tuple[float, float, float],
        p1: tuple[float, float, float],
        r0: float,
        r1: float,
        sides: int,
        rgb: tuple[float, float, float],
        *,
        rng: np.random.Generator,
        radial_jitter: float = 0.18,
        droop: float = 0.0,
        color_jitter: float = 8.0,
        cap_top: bool = True,
        emissive: bool = False,
        double_sided: bool = False,
        bias: float = 0.0,
    ) -> None:
        """Append an asymmetric jittered/drooping frustum or foliage cone."""
        a = np.array(p0, dtype=np.float32)
        b = np.array(p1, dtype=np.float32)
        axis = b - a
        if float(np.linalg.norm(axis)) < 1e-5 or sides < 3:
            return
        t_vec = _unit(axis)
        ref = (
            np.array([1.0, 0.0, 0.0], dtype=np.float32)
            if abs(float(t_vec[1])) > 0.9
            else np.array([0.0, 1.0, 0.0], dtype=np.float32)
        )
        u_vec = _unit(np.cross(t_vec, ref))
        v_vec = _unit(np.cross(t_vec, u_vec))
        ang = np.linspace(0.0, 2.0 * math.pi, sides, endpoint=False, dtype=np.float32)
        ang += rng.uniform(-0.18, 0.18, size=sides).astype(np.float32)
        ca, sa = np.cos(ang), np.sin(ang)
        r0_m = r0 * (1.0 + rng.uniform(-radial_jitter, radial_jitter, size=sides)).astype(np.float32)
        r1_m = r1 * (1.0 + rng.uniform(-radial_jitter * 0.5, radial_jitter * 0.5, size=sides)).astype(np.float32)
        dy0 = rng.uniform(-abs(droop), abs(droop) * 0.45, size=sides).astype(np.float32) if abs(droop) > 1e-5 else np.zeros(sides, dtype=np.float32)
        ring0 = (
            a[None, :]
            + (r0_m * ca)[:, None] * u_vec[None, :]
            + (r0_m * sa)[:, None] * v_vec[None, :]
        )
        ring0[:, 1] += dy0
        ring1 = (
            b[None, :]
            + (r1_m * ca)[:, None] * u_vec[None, :]
            + (r1_m * sa)[:, None] * v_vec[None, :]
        )
        verts = np.vstack((ring0, ring1, b[None, :])) if cap_top else np.vstack((ring0, ring1))
        idx = np.arange(sides, dtype=np.int32)
        nxt = (idx + 1) % sides
        quads = np.stack((idx, nxt, sides + nxt, sides + idx), axis=1)
        base_col = np.array(rgb, dtype=np.float32)
        q_cols = np.clip(
            base_col[None, :] + rng.uniform(-color_jitter, color_jitter, size=(sides, 3)).astype(np.float32),
            0.0,
            255.0,
        )
        self.add_quads(verts, quads, q_cols, emissive=emissive, double_sided=double_sided, bias=bias)
        if cap_top and r1 > 1e-4:
            top_c = 2 * sides
            tris = np.stack((sides + idx, sides + nxt, np.full(sides, top_c, dtype=np.int32)), axis=1)
            self.add_triangles(verts, tris, q_cols, emissive=emissive, double_sided=double_sided, bias=bias)

    def add_polygon_prism(
        self,
        pts_xz: np.ndarray,
        y0: float,
        y1: float,
        side_rgb: tuple[float, float, float],
        top_rgb: tuple[float, float, float] | None = None,
        *,
        top_scale: float = 1.0,
        top_offset: tuple[float, float] = (0.0, 0.0),
        top_dy: np.ndarray | None = None,
        rng: np.random.Generator | None = None,
        color_jitter: float = 7.0,
        cap_top: bool = True,
        emissive: bool = False,
        double_sided: bool = False,
        bias: float = 0.0,
    ) -> None:
        """Append an extruded/tapered irregular XZ polygon prism with guaranteed outward normals."""
        pts = np.asarray(pts_xz, dtype=np.float32)
        n = pts.shape[0]
        if n < 3:
            return
        # Ensure clockwise in (X, Z) so right-handed cross products face outward and +Y upward
        x_p, z_p = pts[:, 0], pts[:, 1]
        signed_area = float(np.sum(x_p * np.roll(z_p, -1) - np.roll(x_p, -1) * z_p))
        if signed_area > 0.0:
            pts = pts[::-1].copy()
            if top_dy is not None:
                top_dy = np.asarray(top_dy, dtype=np.float32)[::-1].copy()

        cx = float(np.mean(pts[:, 0]))
        cz = float(np.mean(pts[:, 1]))
        top_xz = (pts - np.array([cx, cz], dtype=np.float32)[None, :]) * float(top_scale) + np.array(
            [cx + top_offset[0], cz + top_offset[1]], dtype=np.float32
        )[None, :]
        dy_arr = (
            np.asarray(top_dy, dtype=np.float32)
            if top_dy is not None and len(top_dy) == n
            else np.zeros(n, dtype=np.float32)
        )
        bot_v = np.stack((pts[:, 0], np.full(n, y0, dtype=np.float32), pts[:, 1]), axis=1)
        top_v = np.stack((top_xz[:, 0], np.full(n, y1, dtype=np.float32) + dy_arr, top_xz[:, 1]), axis=1)
        top_c = np.array([cx + top_offset[0], y1 + float(np.mean(dy_arr)), cz + top_offset[1]], dtype=np.float32)
        verts = np.vstack((bot_v, top_v, top_c[None, :])) if cap_top else np.vstack((bot_v, top_v))

        idx = np.arange(n, dtype=np.int32)
        nxt = (idx + 1) % n
        quads = np.stack((idx, nxt, n + nxt, n + idx), axis=1)
        s_base = np.array(side_rgb, dtype=np.float32)
        if rng is not None and color_jitter > 0.0:
            s_cols = np.clip(
                s_base[None, :] + rng.uniform(-color_jitter, color_jitter, size=(n, 3)).astype(np.float32),
                0.0,
                255.0,
            )
        else:
            s_cols = np.broadcast_to(s_base[None, :], (n, 3)).copy()
        self.add_quads(verts, quads, s_cols, emissive=emissive, double_sided=double_sided, bias=bias)

        if cap_top:
            c_idx = 2 * n
            tris = np.stack((n + idx, n + nxt, np.full(n, c_idx, dtype=np.int32)), axis=1)
            t_base = np.array(top_rgb if top_rgb is not None else side_rgb, dtype=np.float32)
            if rng is not None and color_jitter > 0.0:
                t_cols = np.clip(
                    t_base[None, :] + rng.uniform(-color_jitter * 0.6, color_jitter * 0.6, size=(n, 3)).astype(np.float32),
                    0.0,
                    255.0,
                )
            else:
                t_cols = np.broadcast_to(t_base[None, :], (n, 3)).copy()
            self.add_triangles(verts, tris, t_cols, emissive=emissive, double_sided=double_sided, bias=bias)

    def add_faceted_disc(
        self,
        center: tuple[float, float, float],
        rx: float,
        ry: float,
        sides: int,
        core_rgb: tuple[float, float, float],
        rim_rgb: tuple[float, float, float] | None = None,
        *,
        emissive: bool = True,
        bias: float = 0.0,
    ) -> None:
        """Append a smooth multi-sided vertical disc facing -Z (ideal for sun/moon)."""
        n = max(8, int(sides))
        ang = np.linspace(0.0, 2.0 * math.pi, n, endpoint=False, dtype=np.float32)
        cx, cy, cz = center
        inner_r = 0.72
        ring_in = np.stack(
            (cx + rx * inner_r * np.cos(ang), cy + ry * inner_r * np.sin(ang), np.full(n, cz, dtype=np.float32)),
            axis=1,
        )
        ring_out = np.stack(
            (cx + rx * np.cos(ang), cy + ry * np.sin(ang), np.full(n, cz, dtype=np.float32)),
            axis=1,
        )
        c_v = np.array([[cx, cy, cz]], dtype=np.float32)
        verts = np.vstack((c_v, ring_in, ring_out))
        idx = np.arange(n, dtype=np.int32)
        nxt = (idx + 1) % n
        # Facing -Z (toward camera): center -> ring[nxt] -> ring[idx]
        core_tris = np.stack((np.zeros(n, dtype=np.int32), 1 + nxt, 1 + idx), axis=1)
        self.add_triangles(verts, core_tris, core_rgb, emissive=emissive, double_sided=True, bias=bias)
        rim_col = rim_rgb if rim_rgb is not None else core_rgb
        rim_quads = np.stack((1 + idx, 1 + nxt, 1 + n + nxt, 1 + n + idx), axis=1)
        self.add_quads(verts, rim_quads, rim_col, emissive=emissive, double_sided=True, bias=bias)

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
                bias=np.zeros((0,), dtype=np.float32),
            )
        verts = np.vstack(self._verts)
        faces = np.vstack(self._faces)
        v0 = verts[faces[:, 0]]
        v1 = verts[faces[:, 1]]
        v2 = verts[faces[:, 2]]
        norms = np.cross(v1 - v0, v2 - v0)
        n_len = np.maximum(1e-7, np.linalg.norm(norms, axis=1, keepdims=True))
        norms = (norms / n_len).astype(np.float32)
        return MeshData(
            verts=verts,
            faces=faces,
            normals=norms,
            rgb=np.vstack(self._rgb),
            emissive=np.concatenate(self._emissive),
            double_sided=np.concatenate(self._double_sided),
            bias=np.concatenate(self._bias),
        )


# ---------------------------------------------------------------------------
# Multi-Rate (1x/2x) Audio Feature Extraction & Section Timeline
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class BiomeSectionSpan:
    """Time span and metadata for one biome/act from arrangement_map.json."""

    index: int
    name: str
    biome: str
    bpm: float
    start_sec: float
    end_sec: float


@dataclass
class MeridianAudioData:
    """Precomputed 30 FPS 1x/2x beat phases, stem RMS/flux curves & 8-biome spans."""

    duration_sec: float
    total_frames: int
    fps: int
    title_display: str
    sections: tuple[BiomeSectionSpan, ...]
    beat_1x: np.ndarray       # (F,) continuous 1x beat phase across tempo changes
    beat_2x: np.ndarray       # (F,) continuous 2x double-time phase
    bass_rms: np.ndarray      # (F,) [0..1] 1x bass structural weight
    drums_rms: np.ndarray     # (F,) [0..1] drum drive
    high_flux: np.ndarray     # (F,) [0..1] 2x high-band transient shimmer
    melody_rms: np.ndarray    # (F,) [0..1] keys/cello/lead energy
    pad_rms: np.ndarray       # (F,) [0..1] choir/supersaw atmosphere
    loaded_stems: tuple[str, ...] = ()


def _stem_rms_and_flux(mono: np.ndarray, total_frames: int, sr: int, fps: int) -> tuple[np.ndarray, np.ndarray]:
    """Compute normalized (rms, positive_flux) envelopes at video frame rate."""
    hop = max(1, int(round(sr / float(max(1, fps)))))
    n_samples = mono.shape[0]
    raw = np.zeros(total_frames, dtype=np.float32)
    flux = np.zeros(total_frames, dtype=np.float32)
    prev = 0.0
    for f in range(total_frames):
        s0 = f * hop
        s1 = min(n_samples, s0 + hop)
        if s1 > s0:
            seg = mono[s0:s1]
            v = float(np.sqrt(np.mean(seg * seg)))
            raw[f] = v
            flux[f] = max(0.0, v - prev * 0.72)
            prev = v
    p_rms = float(np.percentile(raw, 97.0)) if raw.size else 1.0
    p_flx = float(np.percentile(flux, 98.0)) if flux.size else 1.0
    return (
        np.clip(raw / max(1e-6, p_rms), 0.0, 1.0).astype(np.float32),
        np.clip(flux / max(1e-6, p_flx), 0.0, 1.0).astype(np.float32),
    )


def _default_sections(duration_sec: float) -> tuple[BiomeSectionSpan, ...]:
    """Fallback 8-biome spans if arrangement_map lacks sections."""
    marks = (0.0, 65.6, 135.5, 199.3, 265.8, 339.8, 410.9, 480.1, duration_sec)
    bpms = (96.0, 116.0, 128.0, 104.0, 140.0, 172.0, 112.0, 96.0)
    return tuple(
        BiomeSectionSpan(i, f"Act {i + 1}", BIOME_NAMES[i], bpms[i], marks[i], marks[i + 1])
        for i in range(8)
    )


def extract_meridian_audio_data(
    master_mono: np.ndarray,
    sr: int,
    amap: dict,
    *,
    fps: int = EXPORT_FPS,
    stem_curves: dict[str, tuple[np.ndarray, np.ndarray]] | None = None,
) -> MeridianAudioData:
    """Extract multi-rate 1x/2x beat phases, bass RMS, high-band flux & 8-biome spans."""
    v_fps = max(1, int(fps))
    duration_sec = max(0.1, master_mono.shape[0] / float(max(1, sr)))
    total_frames = max(1, int(round(duration_sec * float(v_fps))))
    hop = max(1, int(round(sr / float(v_fps))))

    raw_secs = amap.get("sections", [])
    if len(raw_secs) == 8:
        sections = tuple(
            BiomeSectionSpan(
                index=i,
                name=str(s.get("name", f"Act {i + 1}")),
                biome=str(s.get("biome", BIOME_NAMES[i])),
                bpm=float(s.get("bpm", 116.0)),
                start_sec=float(s.get("start_sec", 0.0)),
                end_sec=float(s.get("end_sec", duration_sec)),
            )
            for i, s in enumerate(raw_secs)
        )
    else:
        sections = _default_sections(duration_sec)

    # Integrate instantaneous BPM per frame so beat_1x & beat_2x stay continuous across tempo ramps
    bpm_frame = np.full(total_frames, 116.0, dtype=np.float64)
    for f in range(total_frames):
        t = f / float(v_fps)
        for sec in sections:
            if sec.start_sec <= t <= sec.end_sec or sec.index == len(sections) - 1:
                bpm_frame[f] = sec.bpm
                break
    beat_inc = (bpm_frame / 60.0) / float(v_fps)
    beat_1x = np.cumsum(beat_inc).astype(np.float32)
    beat_2x = (beat_1x * 2.0).astype(np.float32)

    # Fallback spectral bands from master_mono
    raw_lo = np.zeros(total_frames, dtype=np.float32)
    raw_mid = np.zeros(total_frames, dtype=np.float32)
    raw_hi = np.zeros(total_frames, dtype=np.float32)
    raw_hflux = np.zeros(total_frames, dtype=np.float32)
    prev_hi = 0.0
    for f in range(total_frames):
        s0 = f * hop
        s1 = min(master_mono.shape[0], s0 + hop)
        seg = master_mono[s0:s1]
        if seg.size < 16:
            continue
        spec = np.abs(np.fft.rfft(seg))
        freqs = np.fft.rfftfreq(seg.size, d=1.0 / float(sr))
        lo_m = freqs < 140.0
        mid_m = (freqs >= 240.0) & (freqs < 2400.0)
        hi_m = freqs >= 2400.0
        raw_lo[f] = float(np.mean(spec[lo_m])) if np.any(lo_m) else 0.0
        raw_mid[f] = float(np.mean(spec[mid_m])) if np.any(mid_m) else 0.0
        hv = float(np.mean(spec[hi_m])) if np.any(hi_m) else 0.0
        raw_hi[f] = hv
        raw_hflux[f] = max(0.0, hv - prev_hi * 0.72)
        prev_hi = hv

    def _norm(arr: np.ndarray, pct: float = 97.0) -> np.ndarray:
        p = float(np.percentile(arr, pct)) if arr.size else 1.0
        return np.clip(arr / max(1e-6, p), 0.0, 1.0).astype(np.float32)

    sc = stem_curves or {}
    bass_rms = sc["bass"][0] if "bass" in sc else _norm(raw_lo)
    drums_rms = sc["drums"][0] if "drums" in sc else _norm(raw_lo * 0.5 + raw_hi * 0.5)
    high_flux = sc["drums"][1] * 0.55 + _norm(raw_hflux, 98.0) * 0.45 if "drums" in sc else _norm(raw_hflux, 98.0)
    mel_parts = [sc[k][0] for k in ("keys", "cello", "lead") if k in sc]
    melody_rms = (
        np.clip(np.mean(mel_parts, axis=0), 0.0, 1.0).astype(np.float32)
        if mel_parts
        else _norm(raw_mid)
    )
    pad_rms = sc["pads"][0] if "pads" in sc else _norm(raw_mid * 0.7 + raw_lo * 0.3)

    return MeridianAudioData(
        duration_sec=duration_sec,
        total_frames=total_frames,
        fps=v_fps,
        title_display=str(amap.get("title", "Meridian Odyssey")),
        sections=sections,
        beat_1x=beat_1x,
        beat_2x=beat_2x,
        bass_rms=bass_rms,
        drums_rms=drums_rms,
        high_flux=np.clip(high_flux, 0.0, 1.0).astype(np.float32),
        melody_rms=melody_rms,
        pad_rms=pad_rms,
        loaded_stems=tuple(sorted(sc.keys())),
    )


# ---------------------------------------------------------------------------
# Pre-Compiled 8-Biome Static Scenes & Portal Anchors
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class BiomeScene:
    """Pre-compiled static 3D world + lighting palette + portal geometry anchors."""

    biome_id: str
    static_mesh: MeshData
    sky_top: tuple[float, float, float]
    sky_horizon: tuple[float, float, float]
    fog_rgb: tuple[float, float, float]
    sun_dir: np.ndarray
    sun_color: np.ndarray
    ambient_color: np.ndarray
    fog_start: float
    fog_span: float
    # Exit reveal camera (pulling back out from matching entry feature)
    exit_start_pos: np.ndarray
    exit_hold_pos: np.ndarray
    exit_look: np.ndarray
    # 3 slow orbiting/panning scenic angles for main biome duration
    cam_angles: tuple[tuple[np.ndarray, np.ndarray], ...]
    # Foreground portal target to zoom straight into at end of this biome
    portal_approach_pos: np.ndarray
    portal_target_pos: np.ndarray
    wipe_rgb: tuple[int, int, int]
    wipe_ring_rgb: tuple[int, int, int]
    wipe_style: str  # "fissure", "facet", "crack", "bubble", "ember", "droplet", "sun_ring", "none"


def _red_canyon_height(x: np.ndarray | float, z: np.ndarray | float) -> np.ndarray | float:
    """Analytical undulating sand dune & canyon floor height for Biome 1."""
    dune_phase = z * 0.42 + 0.65 * np.sin(x * 0.20) + 0.16 * x
    dune_ridge = 0.34 * np.sin(dune_phase) + 0.14 * np.sin(dune_phase * 2.0 - 0.6)
    valley_wall = 0.055 * np.maximum(0.0, np.abs(x) - 6.2) ** 1.48
    # Keep a gentle hollow/flattening near the central portal boulder so it seats cleanly
    boulder_pad = 0.18 * np.exp(-((x) ** 2 + (z - 7.0) ** 2) / 5.5)
    return dune_ridge + valley_wall + boulder_pad


def _glacial_height(x: np.ndarray | float, z: np.ndarray | float) -> np.ndarray | float:
    """Analytical snowfield height with carved depression beneath the meltwater crevasse."""
    base = 0.42 * np.sin(x * 0.24) * np.cos(z * 0.16) + 0.14 * np.maximum(0.0, z - 10.5)
    # Carve a clean sunken basin beneath the crevasse (x in [-3.4..3.4], z in [3.2..9.8])
    cx_off = 0.35 * np.sin((z - 6.5) * 0.65)
    dx = (x - cx_off) / 2.9
    dz = (z - 6.5) / 3.4
    basin = -1.25 * np.exp(-(dx * dx * 1.4 + dz * dz * 1.2))
    return base + basin


def _volcanic_height(x: np.ndarray | float, z: np.ndarray | float) -> np.ndarray | float:
    """Analytical volcanic basalt shore height with recessed shelf under the lava fissure."""
    base = 0.20 * np.sin(x * 0.38 + z * 0.30) - 0.34
    dx = x / 4.8
    dz = (z - 6.1) / 4.2
    recess = -0.36 * np.exp(-(dx * dx + dz * dz))
    return base + recess


def _rainforest_height(x: np.ndarray | float, z: np.ndarray | float) -> np.ndarray | float:
    """Analytical mossy nocturnal rainforest floor height for Biome 5."""
    return 0.38 * np.sin(x * 0.34) * np.cos(z * 0.28)


def _savanna_height(x: np.ndarray | float, z: np.ndarray | float) -> np.ndarray | float:
    """Analytical rolling golden highland steppe height for Biome 6."""
    return 0.52 * np.sin(x * 0.18) * np.cos(z * 0.16) + 0.08 * np.maximum(0.0, z - 14.0)


def _coast_return_height(x: np.ndarray | float, z: np.ndarray | float) -> np.ndarray | float:
    """Analytical Pacific coast bluff sloping down to moonlit ocean for Biome 7."""
    land_h = 0.44 * np.sin(x * 0.25) + 0.12 * np.maximum(0.0, 10.0 - z)
    sea_h = -0.45 + 0.06 * np.sin(x * 0.4 + z * 0.5)
    return np.where(z < 11.0, land_h, sea_h)


def _add_organic_pine(
    mb: MeshBuilder,
    rng: np.random.Generator,
    tx: float,
    base_y: float,
    tz: float,
    height: float,
    trunk_r: float,
    trunk_rgb: tuple[float, float, float],
    foliage_rgb: tuple[float, float, float],
    *,
    n_tiers: int = 4,
) -> None:
    """Append an organic conifer with gentle trunk lean/taper and asymmetric drooping tiers."""
    lean_x = float(rng.uniform(-0.45, 0.45))
    lean_z = float(rng.uniform(-0.35, 0.35))
    mid_y = base_y + height * 0.48
    mid_x = tx + lean_x * 0.42
    mid_z = tz + lean_z * 0.42
    top_x = tx + lean_x
    top_z = tz + lean_z

    # Gently tapered 2-segment leaning trunk with flared root base
    mb.add_cylinder(
        (tx, base_y - 0.35, tz),
        (mid_x, mid_y, mid_z),
        trunk_r * 1.28,
        trunk_r * 0.72,
        7,
        trunk_rgb,
        cap_top=False,
    )
    mb.add_cylinder(
        (mid_x, mid_y, mid_z),
        (top_x, base_y + height, top_z),
        trunk_r * 0.72,
        trunk_r * 0.22,
        7,
        trunk_rgb,
    )

    # Organic foliage tiers with varied vertical spacing, droop/skew & asymmetric widths
    y_cur = base_y + height * float(rng.uniform(0.26, 0.34))
    span_h = height * 0.70
    for tier in range(n_tiers):
        frac = tier / float(max(1, n_tiers - 1))
        step_h = (span_h / float(n_tiers)) * float(rng.uniform(0.84, 1.16))
        tier_h = step_h * float(rng.uniform(1.30, 1.62))
        y1 = min(base_y + height + 1.15, y_cur + tier_h)
        t_u0 = _clamp((y_cur - base_y) / max(0.5, height), 0.0, 1.0)
        t_u1 = _clamp((y1 - base_y) / max(0.5, height), 0.0, 1.0)
        # Asymmetric horizontal skew per tier
        sk_x = float(rng.uniform(-0.24, 0.24)) * (1.0 - 0.4 * frac)
        sk_z = float(rng.uniform(-0.22, 0.22)) * (1.0 - 0.4 * frac)
        p0 = (tx + lean_x * t_u0 + sk_x, y_cur, tz + lean_z * t_u0 + sk_z)
        p1 = (tx + lean_x * t_u1 + sk_x * 0.3, y1, tz + lean_z * t_u1 + sk_z * 0.3)
        base_rad = (2.85 - frac * 1.35) * (height / 13.0) * float(rng.uniform(0.88, 1.14))
        col = (
            _clamp(foliage_rgb[0] + tier * 5.0 + float(rng.uniform(-4.0, 4.0)), 8.0, 235.0),
            _clamp(foliage_rgb[1] + tier * 7.0 + float(rng.uniform(-5.0, 5.0)), 12.0, 235.0),
            _clamp(foliage_rgb[2] + tier * 4.0 + float(rng.uniform(-4.0, 4.0)), 10.0, 235.0),
        )
        mb.add_organic_cone(
            p0,
            p1,
            base_rad,
            0.16 if tier == n_tiers - 1 else 0.28,
            7,
            col,
            rng=rng,
            radial_jitter=0.22,
            droop=0.34 * (1.0 - 0.35 * frac),
            color_jitter=7.0,
        )
        y_cur += step_h


def _add_sandstone_mesa(
    mb: MeshBuilder,
    rng: np.random.Generator,
    cx: float,
    cz: float,
    rx: float,
    rz: float,
    height: float,
    yaw: float = 0.0,
    sides: int = 9,
) -> None:
    """Append an eroded multi-strata sandstone canyon mesa/butte with sloped cliff walls."""
    ang = np.linspace(0.0, 2.0 * math.pi, sides, endpoint=False, dtype=np.float32)
    ang += rng.uniform(-0.14, 0.14, size=sides).astype(np.float32)
    rad_j = rng.uniform(0.76, 1.18, size=sides).astype(np.float32)
    ca, sa = np.cos(yaw), math.sin(yaw)
    lx = rx * rad_j * np.cos(ang)
    lz = rz * rad_j * np.sin(ang)
    base_pts = np.stack((cx + lx * ca - lz * sa, cz + lx * sa + lz * ca), axis=1).astype(np.float32)

    # Stacked eroded strata: (y_frac0, y_frac1, scale0, scale1, side_rgb, top_rgb)
    strata = (
        (-0.08, 0.24, 1.18, 0.94, (158, 72, 44), (176, 86, 52)),   # Talus apron slope
        (0.23, 0.42, 0.94, 0.88, (132, 54, 38), (156, 68, 44)),    # Dark iron-oxide strata band
        (0.41, 0.66, 0.88, 0.80, (186, 88, 52), (202, 106, 62)),   # Warm terracotta cliff wall
        (0.65, 0.80, 0.80, 0.72, (214, 134, 80), (222, 146, 88)),  # Pale ochre sandstone band
        (0.79, 0.92, 0.72, 0.66, (164, 68, 42), (186, 88, 52)),    # Deep rust recessed band
        (0.91, 1.00, 0.67, 0.60, (206, 114, 68), (220, 140, 86)),  # Eroded flat mesa caprock
    )
    drift_x = float(rng.uniform(-0.45, 0.45))
    drift_z = float(rng.uniform(-0.45, 0.45))
    for i, (f0, f1, s0, s1, s_rgb, t_rgb) in enumerate(strata):
        y0 = height * f0
        y1 = height * f1
        # Slightly shift each stratum center for weathered cliff asymmetry
        pts_s = (base_pts - np.array([cx, cz], dtype=np.float32)[None, :]) * s0 + np.array(
            [cx + drift_x * f0, cz + drift_z * f0], dtype=np.float32
        )[None, :]
        # Mild eroded rim height modulation on caprock
        dy = rng.uniform(-0.22, 0.22, size=sides).astype(np.float32) if i == len(strata) - 1 else None
        mb.add_polygon_prism(
            pts_s,
            y0,
            y1,
            s_rgb,
            t_rgb,
            top_scale=s1 / max(0.05, s0),
            top_offset=(drift_x * (f1 - f0), drift_z * (f1 - f0)),
            top_dy=dy,
            rng=rng,
            color_jitter=8.0,
            cap_top=(i == len(strata) - 1 or s1 < s0 * 0.93),
        )


def _add_saguaro(
    mb: MeshBuilder,
    rng: np.random.Generator,
    x: float,
    ground_y: float,
    z: float,
    height: float,
    yaw: float = 0.0,
) -> None:
    """Append a low-poly desert saguaro cactus silhouette with upturned arms."""
    col = (
        float(54 + rng.uniform(-6, 6)),
        float(94 + rng.uniform(-8, 8)),
        float(54 + rng.uniform(-5, 5)),
    )
    r = 0.18 + height * 0.015
    mb.add_cylinder((x, ground_y - 0.15, z), (x, ground_y + height, z), r * 1.1, r * 0.85, 6, col)
    dx, dz = math.cos(yaw), math.sin(yaw)
    # Left arm
    arm1_y = ground_y + height * float(rng.uniform(0.38, 0.52))
    arm1_out = (x + dx * 0.62, arm1_y + 0.08, z + dz * 0.62)
    mb.add_cylinder((x, arm1_y, z), arm1_out, r * 0.72, r * 0.64, 5, col)
    mb.add_cylinder(arm1_out, (arm1_out[0], arm1_y + height * 0.38, arm1_out[2]), r * 0.66, r * 0.52, 5, col)
    # Right arm (slightly higher)
    if height > 2.1:
        arm2_y = ground_y + height * float(rng.uniform(0.50, 0.64))
        arm2_out = (x - dx * 0.56, arm2_y + 0.06, z - dz * 0.56)
        mb.add_cylinder((x, arm2_y, z), arm2_out, r * 0.68, r * 0.60, 5, col)
        mb.add_cylinder(arm2_out, (arm2_out[0], arm2_y + height * 0.30, arm2_out[2]), r * 0.62, r * 0.48, 5, col)


def _add_alpine_mountain(
    mb: MeshBuilder,
    rng: np.random.Generator,
    cx: float,
    cz: float,
    rx: float,
    rz: float,
    height: float,
    *,
    ridge_angle: float,
    peak_offset: tuple[float, float],
    snow_frac: float,
    sub_ridges: tuple[tuple[float, float, float, float], ...] = (),
) -> None:
    """Append a unique asymmetric jagged alpine mountain with irregular snowline & sub-ridges."""
    sides = 8
    ang = np.linspace(0.0, 2.0 * math.pi, sides, endpoint=False, dtype=np.float32)
    ang += rng.uniform(-0.16, 0.16, size=sides).astype(np.float32)
    # Elongate along ridge_angle for distinct rocky ridge profile
    rad_j = rng.uniform(0.72, 1.24, size=sides).astype(np.float32)
    ca, sa = math.cos(ridge_angle), math.sin(ridge_angle)
    lx = rx * rad_j * np.cos(ang)
    lz = rz * rad_j * np.sin(ang)
    base_xz = np.stack((cx + lx * ca - lz * sa, cz + lx * sa + lz * ca), axis=1).astype(np.float32)

    # Ensure clockwise in (X, Z) so cross products point outward
    x_p, z_p = base_xz[:, 0], base_xz[:, 1]
    if float(np.sum(x_p * np.roll(z_p, -1) - np.roll(x_p, -1) * z_p)) > 0.0:
        base_xz = base_xz[::-1].copy()

    px = cx + peak_offset[0]
    pz = cz + peak_offset[1]
    # Irregular per-vertex snowline height (dips in gullies, higher on steep faces)
    snow_f = np.clip(snow_frac + rng.uniform(-0.11, 0.10, size=sides), 0.32, 0.78).astype(np.float32)
    mid_xz = base_xz * (1.0 - snow_f[:, None]) + np.array([px, pz], dtype=np.float32)[None, :] * snow_f[:, None]
    mid_xz += rng.uniform(-0.45, 0.45, size=(sides, 2)).astype(np.float32)

    bot_v = np.stack((base_xz[:, 0], np.full(sides, -0.6, dtype=np.float32), base_xz[:, 1]), axis=1)
    mid_v = np.stack((mid_xz[:, 0], height * snow_f, mid_xz[:, 1]), axis=1)
    top_v = np.array([[px, height, pz]], dtype=np.float32)
    verts = np.vstack((bot_v, mid_v, top_v))

    idx = np.arange(sides, dtype=np.int32)
    nxt = (idx + 1) % sides
    # Lower granite rock faces with varied slate-blue & granite-grey tones
    rock_quads = np.stack((idx, nxt, sides + nxt, sides + idx), axis=1)
    rock_base = np.array([80.0 + float(rng.uniform(-10, 10)), 94.0 + float(rng.uniform(-8, 10)), 118.0 + float(rng.uniform(-8, 10))], dtype=np.float32)
    rock_cols = np.clip(rock_base[None, :] + rng.uniform(-14.0, 14.0, size=(sides, 3)).astype(np.float32), 45.0, 155.0)
    mb.add_quads(verts, rock_quads, rock_cols)

    # Upper jagged snow-cap pyramid converging to asymmetric summit
    snow_tris = np.stack((sides + idx, sides + nxt, np.full(sides, 2 * sides, dtype=np.int32)), axis=1)
    snow_cols = np.clip(
        np.array([216.0, 228.0, 240.0], dtype=np.float32)[None, :]
        + rng.uniform(-9.0, 9.0, size=(sides, 3)).astype(np.float32),
        190.0,
        246.0,
    )
    mb.add_triangles(verts, snow_tris, snow_cols)

    # Secondary jagged sub-ridges / shoulder spires welded onto the flanks
    for sdx, sdz, s_rad, s_h in sub_ridges:
        s_sides = 6
        s_ang = np.linspace(0.0, 2.0 * math.pi, s_sides, endpoint=False, dtype=np.float32) + rng.uniform(-0.2, 0.2, size=s_sides).astype(np.float32)
        s_rj = s_rad * rng.uniform(0.75, 1.25, size=s_sides).astype(np.float32)
        scx, scz = cx + sdx, cz + sdz
        s_base = np.stack((scx + s_rj * np.cos(s_ang), scz - s_rj * np.sin(s_ang)), axis=1).astype(np.float32)
        sf = np.clip(snow_frac + 0.08 + rng.uniform(-0.08, 0.08, size=s_sides), 0.42, 0.82).astype(np.float32)
        spx = scx + float(rng.uniform(-0.8, 0.8))
        spz = scz + float(rng.uniform(-0.6, 0.6))
        s_mid = s_base * (1.0 - sf[:, None]) + np.array([spx, spz], dtype=np.float32)[None, :] * sf[:, None]
        sv = np.vstack(
            (
                np.stack((s_base[:, 0], np.full(s_sides, -0.6, dtype=np.float32), s_base[:, 1]), axis=1),
                np.stack((s_mid[:, 0], s_h * sf, s_mid[:, 1]), axis=1),
                np.array([[spx, s_h, spz]], dtype=np.float32),
            )
        )
        si = np.arange(s_sides, dtype=np.int32)
        sn = (si + 1) % s_sides
        mb.add_quads(
            sv,
            np.stack((si, sn, s_sides + sn, s_sides + si), axis=1),
            np.clip(rock_base[None, :] + rng.uniform(-12, 12, size=(s_sides, 3)).astype(np.float32), 45.0, 155.0),
        )
        mb.add_triangles(
            sv,
            np.stack((s_sides + si, s_sides + sn, np.full(s_sides, 2 * s_sides, dtype=np.int32)), axis=1),
            np.clip(np.array([212.0, 226.0, 238.0], dtype=np.float32)[None, :] + rng.uniform(-8, 8, size=(s_sides, 3)).astype(np.float32), 188.0, 244.0),
        )


def _build_biome_misty_forest() -> BiomeScene:
    """Biome 0: Pacific Northwest Misty Forest w/ hero hollow cedar bark fissure."""
    mb = MeshBuilder()
    rng = np.random.default_rng(20101)

    # Undulating mossy forest floor
    xs = np.linspace(-22.0, 22.0, 18, dtype=np.float32)
    zs = np.linspace(-18.0, 26.0, 18, dtype=np.float32)
    gx, gz = np.meshgrid(xs, zs, indexing="ij")
    h = (0.45 * np.sin(gx * 0.28) * np.cos(gz * 0.24) - 0.15 * np.exp(-((gx) ** 2) / 20.0)).astype(np.float32)
    rgb_g = np.zeros((18, 18, 3), dtype=np.float32)
    rgb_g[:, :, 0] = 34.0 + 10.0 * np.sin(gx * 0.5)
    rgb_g[:, :, 1] = 62.0 + 14.0 * np.cos(gz * 0.4)
    rgb_g[:, :, 2] = 42.0 + 8.0 * np.sin((gx + gz) * 0.3)
    mb.add_terrain_grid(xs, zs, h, rgb_g)

    # Surrounding Pacific red cedar trunks + organically varied drooping evergreen tiers
    tree_coords = (
        (-8.5, 4.0), (-5.5, 9.5), (-11.0, 14.0), (-3.8, 16.5),
        (5.2, 5.5), (9.0, 10.0), (4.5, 14.5), (11.5, 16.0),
        (-7.5, -2.5), (7.2, -1.5), (-2.2, 20.0), (3.4, 21.5),
        (-13.5, 6.0), (13.2, 7.5),
    )
    for tx, tz in tree_coords:
        th = float(rng.uniform(11.2, 16.2))
        tr = float(rng.uniform(0.52, 0.88))
        n_t = 4 if th > 13.4 else 3
        _add_organic_pine(
            mb,
            rng,
            tx,
            -0.15,
            tz,
            th,
            tr,
            (76, 52, 38),
            (28, 68, 48),
            n_tiers=n_t,
        )

    # Hero foreground ancient cedar trunk at (0.0, y, 5.5) with deep vertical hollow bark fissure
    # Left & right split bark jambs framing a dark interior cavity at z=5.5
    mb.add_cylinder((-1.15, -0.4, 5.5), (-1.05, 12.0, 5.5), 1.08, 0.72, 7, (86, 56, 40))
    mb.add_cylinder((1.15, -0.4, 5.5), (1.05, 12.0, 5.5), 1.08, 0.72, 7, (82, 54, 38))
    # Subtle flared root spurs grounding the ancient cedar into the mossy floor
    mb.add_cylinder((-1.75, -0.35, 5.1), (-1.10, 1.35, 5.45), 0.58, 0.24, 5, (74, 50, 36))
    mb.add_cylinder((1.75, -0.35, 5.1), (1.10, 1.35, 5.45), 0.58, 0.24, 5, (72, 48, 34))
    # Arching upper bark lintel & dark hollow fissure backing
    mb.add_box((0.0, 6.8, 5.6), (2.4, 4.6, 1.4), (78, 52, 36))
    mb.add_box((0.0, 2.3, 6.1), (1.5, 4.8, 0.6), (18, 12, 10), emissive=True)

    # Mossy boulders & forest fern tufts
    for bx, bz, sc in ((-3.5, 3.0, 0.9), (3.6, 2.6, 0.75), (-2.6, 8.8, 1.1), (2.8, 9.5, 0.85)):
        mb.add_icosa_rock((bx, 0.15, bz), (sc * 1.2, sc * 0.65, sc), (54, 72, 58), rng=rng)

    return BiomeScene(
        biome_id="misty_forest",
        static_mesh=mb.compile(),
        sky_top=(46, 72, 88),
        sky_horizon=(148, 174, 178),
        fog_rgb=(132, 158, 162),
        sun_dir=_unit(np.array([-0.45, 0.72, 0.52], dtype=np.float32)),
        sun_color=np.array([0.92, 0.96, 0.90], dtype=np.float32),
        ambient_color=np.array([0.46, 0.56, 0.58], dtype=np.float32),
        fog_start=7.0,
        fog_span=24.0,
        exit_start_pos=np.array([0.0, 2.2, -8.0], dtype=np.float32),
        exit_hold_pos=np.array([0.0, 2.4, -3.5], dtype=np.float32),
        exit_look=np.array([0.0, 2.8, 6.0], dtype=np.float32),
        cam_angles=(
            (np.array([-4.5, 2.4, -2.5], dtype=np.float32), np.array([0.4, 2.8, 7.0], dtype=np.float32)),
            (np.array([4.8, 3.6, 0.0], dtype=np.float32), np.array([-0.6, 2.2, 8.0], dtype=np.float32)),
            (np.array([0.2, 1.9, -4.2], dtype=np.float32), np.array([0.0, 3.2, 6.0], dtype=np.float32)),
        ),
        portal_approach_pos=np.array([0.0, 2.2, 0.2], dtype=np.float32),
        portal_target_pos=np.array([0.0, 2.2, 5.7], dtype=np.float32),
        wipe_rgb=(26, 16, 12),
        wipe_ring_rgb=(112, 72, 46),
        wipe_style="fissure",
    )


def _build_biome_red_canyon() -> BiomeScene:
    """Biome 1: Red Canyon Desert w/ eroded sandstone mesas, sand dunes & seated obsidian portal."""
    mb = MeshBuilder()
    rng = np.random.default_rng(20202)

    # Undulating wind-sculpted terracotta sand dune floor (26x26 for crisp dune ridges)
    xs = np.linspace(-24.0, 24.0, 26, dtype=np.float32)
    zs = np.linspace(-18.0, 28.0, 26, dtype=np.float32)
    gx, gz = np.meshgrid(xs, zs, indexing="ij")
    h = _red_canyon_height(gx, gz).astype(np.float32)
    dune_crest = np.sin(gz * 0.42 + 0.65 * np.sin(gx * 0.20) + 0.16 * gx)
    rgb_g = np.zeros((26, 26, 3), dtype=np.float32)
    rgb_g[:, :, 0] = np.clip(188.0 + 24.0 * dune_crest + 10.0 * np.cos(gx * 0.25), 140.0, 230.0)
    rgb_g[:, :, 1] = np.clip(104.0 + 22.0 * dune_crest + 8.0 * np.sin(gz * 0.30), 72.0, 146.0)
    rgb_g[:, :, 2] = np.clip(64.0 + 12.0 * dune_crest + 6.0 * np.cos(gx * 0.35), 42.0, 92.0)
    mb.add_terrain_grid(xs, zs, h, rgb_g)

    # Eroded sandstone slot-canyon entry arch behind camera / framing exit at z=-3.5
    _add_sandstone_mesa(mb, rng, -4.4, -3.5, 2.2, 2.6, 9.2, yaw=0.18, sides=7)
    _add_sandstone_mesa(mb, rng, 4.4, -3.5, 2.2, 2.6, 9.4, yaw=-0.22, sides=7)
    arch_pts = np.array(
        [[-5.2, -5.2], [5.2, -5.0], [5.5, -2.0], [2.4, -1.6], [-2.6, -1.7], [-5.4, -2.2]],
        dtype=np.float32,
    )
    mb.add_polygon_prism(arch_pts, 7.2, 9.8, (186, 92, 56), (212, 122, 74), top_scale=0.86, rng=rng)

    # Eroded stratified red-rock canyon walls, stepped mesas & notched horizon buttes
    mesa_specs = (
        (-11.8, 5.8, 4.4, 5.6, 11.4, 0.22),
        (12.2, 7.2, 4.8, 6.2, 12.6, -0.18),
        (-13.6, 17.0, 5.6, 6.4, 14.2, 0.35),
        (13.2, 18.5, 5.8, 6.0, 13.4, -0.28),
        (-6.2, 24.8, 5.8, 3.8, 10.6, 0.12),
        (6.8, 25.4, 6.4, 4.2, 11.8, -0.15),
    )
    for mx, mz, mrx, mrz, mh, myaw in mesa_specs:
        _add_sandstone_mesa(mb, rng, mx, mz, mrx, mrz, mh, yaw=myaw, sides=9)

    # Weathered stratified sandstone rock outcrops flanking the canyon floor
    outcrops = (
        (-5.6, 4.2, 1.35, 1.05, 1.45, 0.4),
        (6.0, 5.0, 1.55, 1.10, 1.65, -0.35),
        (-6.8, 11.5, 1.90, 1.40, 2.35, 0.25),
        (6.5, 12.4, 1.75, 1.25, 2.10, -0.45),
        (-3.6, 15.8, 1.40, 1.15, 1.70, 0.6),
    )
    for ox, oz, orx, orz, oh, oyaw in outcrops:
        oy = float(_red_canyon_height(ox, oz))
        ang = np.linspace(0.0, 2.0 * math.pi, 7, endpoint=False, dtype=np.float32) + oyaw
        rj = rng.uniform(0.75, 1.22, size=7).astype(np.float32)
        opts = np.stack((ox + orx * rj * np.cos(ang), oz - orz * rj * np.sin(ang)), axis=1).astype(np.float32)
        mb.add_polygon_prism(opts, oy - 0.3, oy + oh * 0.55, (158, 70, 44), (186, 92, 54), top_scale=0.82, rng=rng)
        mb.add_polygon_prism(
            (opts - np.array([ox, oz], dtype=np.float32)[None, :]) * 0.80 + np.array([ox, oz], dtype=np.float32)[None, :],
            oy + oh * 0.52,
            oy + oh,
            (196, 106, 62),
            (214, 132, 82),
            top_scale=0.68,
            rng=rng,
        )

    # Sparse saguaro cactus silhouettes & low desert scrub tufts
    for sx, sz, sh, syaw in (
        (-5.8, 8.2, 2.85, 0.35),
        (6.4, 9.6, 3.15, -0.50),
        (-7.6, 14.5, 2.55, 0.72),
        (5.5, 15.6, 2.35, -0.25),
    ):
        _add_saguaro(mb, rng, sx, float(_red_canyon_height(sx, sz)), sz, sh, yaw=syaw)

    scrub_coords = (
        (-4.2, 5.8), (4.4, 6.4), (-3.8, 10.6), (4.6, 11.2),
        (-5.2, 13.0), (3.4, 14.2), (-2.6, 4.4), (2.9, 9.4),
    )
    for bx, bz in scrub_coords:
        by = float(_red_canyon_height(bx, bz))
        for twig in range(4):
            ta = twig * 1.55 + float(rng.uniform(-0.3, 0.3))
            tr = float(rng.uniform(0.32, 0.56))
            th = float(rng.uniform(0.35, 0.62))
            scol = (84, 96, 54) if twig % 2 == 0 else (126, 108, 62)
            mb.add_cylinder(
                (bx, by - 0.08, bz),
                (bx + math.cos(ta) * tr, by + th, bz + math.sin(ta) * tr),
                0.08,
                0.02,
                4,
                scol,
            )

    # Seat hero glistening faceted quartz/obsidian boulder naturally into drifted sand + debris pebbles
    b_ground = float(_red_canyon_height(0.0, 7.0))
    berm_ang = np.linspace(0.0, 2.0 * math.pi, 10, endpoint=False, dtype=np.float32)
    berm_r = 2.45 * rng.uniform(0.86, 1.14, size=10).astype(np.float32)
    berm_pts = np.stack((berm_r * np.cos(berm_ang), 7.0 - berm_r * 0.88 * np.sin(berm_ang)), axis=1).astype(np.float32)
    mb.add_polygon_prism(
        berm_pts,
        b_ground - 0.35,
        b_ground + 0.34,
        (182, 98, 58),
        (198, 114, 68),
        top_scale=0.68,
        rng=rng,
        color_jitter=6.0,
    )
    # Slightly buried obsidian boulder base (centered lower into sand berm) + glowing quartz crystals
    mb.add_icosa_rock((0.0, b_ground + 1.08, 7.0), (1.88, 1.48, 1.62), (42, 36, 58), rng=rng, jitter=0.16)
    mb.add_icosa_rock((0.25, b_ground + 1.72, 6.08), (0.62, 0.78, 0.50), (146, 198, 224), rng=rng, jitter=0.12, emissive=True)
    mb.add_icosa_rock((-0.45, b_ground + 1.44, 6.20), (0.50, 0.64, 0.45), (118, 168, 210), rng=rng, jitter=0.12)
    # Surrounding embedded obsidian & red-sandstone debris pebbles
    for p_i in range(11):
        pa = p_i * (2.0 * math.pi / 11.0) + float(rng.uniform(-0.22, 0.22))
        pr = float(rng.uniform(1.55, 2.75))
        px = math.cos(pa) * pr
        pz = 7.0 + math.sin(pa) * pr * 0.85
        py = float(_red_canyon_height(px, pz)) + 0.04
        psc = float(rng.uniform(0.16, 0.36))
        pcol = (54, 46, 68) if p_i % 3 == 0 else (154, 72, 46)
        mb.add_icosa_rock((px, py, pz), (psc * 1.25, psc * 0.58, psc), pcol, rng=rng, jitter=0.22)

    return BiomeScene(
        biome_id="red_canyon",
        static_mesh=mb.compile(),
        sky_top=(48, 86, 148),
        sky_horizon=(228, 152, 92),
        fog_rgb=(210, 134, 86),
        sun_dir=_unit(np.array([0.55, 0.68, 0.48], dtype=np.float32)),
        sun_color=np.array([1.05, 0.88, 0.68], dtype=np.float32),
        ambient_color=np.array([0.52, 0.40, 0.34], dtype=np.float32),
        fog_start=11.0,
        fog_span=28.0,
        exit_start_pos=np.array([0.0, 2.2, -5.2], dtype=np.float32),
        exit_hold_pos=np.array([0.0, 2.4, -0.5], dtype=np.float32),
        exit_look=np.array([0.0, 2.1, 9.0], dtype=np.float32),
        cam_angles=(
            (np.array([-5.2, 3.2, 0.5], dtype=np.float32), np.array([0.4, 2.0, 9.0], dtype=np.float32)),
            (np.array([5.5, 2.6, 1.5], dtype=np.float32), np.array([-0.4, 2.4, 8.5], dtype=np.float32)),
            (np.array([0.0, 4.4, -1.2], dtype=np.float32), np.array([0.0, 1.8, 7.5], dtype=np.float32)),
        ),
        portal_approach_pos=np.array([0.1, 1.8, 2.6], dtype=np.float32),
        portal_target_pos=np.array([0.05, 1.8, 6.6], dtype=np.float32),
        wipe_rgb=(22, 26, 46),
        wipe_ring_rgb=(138, 206, 232),
        wipe_style="facet",
    )


def _build_biome_glacial_peak() -> BiomeScene:
    """Biome 2: Alpine Glacial Peak w/ distinct jagged mountains & irregular meltwater crevasse."""
    mb = MeshBuilder()
    rng = np.random.default_rng(20303)

    # Crisp snowfield & glacier shelf with carved basin beneath the meltwater fissure (26x26)
    xs = np.linspace(-24.0, 24.0, 26, dtype=np.float32)
    zs = np.linspace(-16.0, 30.0, 26, dtype=np.float32)
    gx, gz = np.meshgrid(xs, zs, indexing="ij")
    h = _glacial_height(gx, gz).astype(np.float32)
    rgb_g = np.zeros((26, 26, 3), dtype=np.float32)
    rgb_g[:, :, 0] = 194.0 + 18.0 * np.cos(gx * 0.28)
    rgb_g[:, :, 1] = 212.0 + 14.0 * np.sin(gz * 0.28)
    rgb_g[:, :, 2] = 232.0
    mb.add_terrain_grid(xs, zs, h, rgb_g, bias=0.45)

    # Jagged crystalline ice cave exit arch at z=-3.2
    mb.add_organic_cone((-3.2, -0.5, -3.2), (-2.1, 6.4, -3.2), 2.0, 1.15, 6, (108, 178, 224), rng=rng, radial_jitter=0.18)
    mb.add_organic_cone((3.2, -0.5, -3.2), (2.1, 6.4, -3.2), 2.0, 1.15, 6, (102, 172, 220), rng=rng, radial_jitter=0.18)
    arch_ice = np.array(
        [[-3.9, -4.6], [3.8, -4.5], [4.1, -1.8], [1.2, -1.5], [-1.5, -1.7], [-3.8, -2.0]],
        dtype=np.float32,
    )
    mb.add_polygon_prism(arch_ice, 5.4, 7.6, (120, 192, 232), (212, 228, 240), top_scale=0.84, rng=rng)

    # De-duplicated asymmetric jagged alpine mountains with distinct heights, angles, snowlines & sub-ridges
    mountain_specs = (
        (-15.5, 17.5, 6.8, 5.4, 15.8, 0.35, (-1.6, 0.8), 0.56, ((4.2, -1.5, 3.6, 10.4),)),
        (-5.8, 23.5, 8.8, 6.6, 21.2, -0.28, (1.4, -1.1), 0.48, ((-4.8, -2.4, 4.4, 13.8), (4.6, -1.8, 4.0, 12.6))),
        (5.6, 21.0, 7.4, 5.8, 16.4, 0.52, (-1.2, 0.9), 0.62, ((4.4, -2.0, 3.8, 11.2),)),
        (15.2, 15.8, 6.2, 5.0, 13.2, -0.46, (1.5, -0.6), 0.66, ((-3.6, -1.6, 3.2, 8.8),)),
        (-11.2, 8.2, 4.6, 3.8, 9.6, 0.72, (-0.9, 0.5), 0.54, ((2.4, 1.4, 2.5, 6.4),)),
        (11.6, 9.0, 5.2, 4.2, 11.4, -0.62, (0.8, 0.7), 0.58, ((-2.6, 1.2, 2.6, 7.2),)),
        (0.4, 26.8, 6.6, 5.2, 14.4, 0.14, (-0.7, 0.4), 0.44, ()),
    )
    for mx, mz, mrx, mrz, mh, mang, moff, msnow, msubs in mountain_specs:
        _add_alpine_mountain(
            mb,
            rng,
            mx,
            mz,
            mrx,
            mrz,
            mh,
            ridge_angle=mang,
            peak_offset=moff,
            snow_frac=msnow,
            sub_ridges=msubs,
        )

    # Foreground irregular jagged glacial meltwater crevasse at (0, ~0.0, 6.5)
    # 1) Deep dark turquoise meltwater fissure (winding irregular shape sitting above sunken floor)
    water_outer = np.array(
        [
            [-0.42, 3.5], [0.58, 3.7], [0.92, 4.9], [0.68, 6.1],
            [1.10, 7.5], [0.62, 9.1], [-0.38, 9.3], [-0.88, 7.8],
            [-0.56, 6.4], [-0.96, 5.0],
        ],
        dtype=np.float32,
    )
    mb.add_polygon_prism(
        water_outer,
        -0.45,
        -0.02,
        (22, 84, 122),
        (24, 96, 136),
        emissive=True,
        bias=-0.10,
    )
    water_core = np.array(
        [
            [-0.20, 3.8], [0.34, 4.0], [0.58, 5.1], [0.40, 6.2],
            [0.72, 7.4], [0.32, 8.8], [-0.18, 8.9], [-0.52, 7.6],
            [-0.30, 6.4], [-0.62, 5.1],
        ],
        dtype=np.float32,
    )
    mb.add_polygon_prism(
        water_core,
        -0.30,
        0.05,
        (10, 34, 58),
        (8, 30, 54),
        emissive=True,
        bias=-0.22,
    )

    # 2) Asymmetric fractured glacial ice shelves framing left & right crevasse rims
    # Outer front/side vertices slope gently down into the snowfield; inner crevasse walls drop steeply!
    left_shelf_a = np.array(
        [
            [-4.4, 3.8], [-0.62, 3.6], [-1.06, 5.0], [-0.62, 6.3],
            [-1.08, 7.4], [-3.8, 7.1], [-4.8, 5.4],
        ],
        dtype=np.float32,
    )
    mb.add_polygon_prism(
        left_shelf_a,
        -0.55,
        0.74,
        (78, 148, 198),
        (152, 212, 238),
        top_scale=0.94,
        top_dy=np.array([-0.68, -0.32, 0.08, 0.20, 0.08, -0.45, -0.64], dtype=np.float32),
        rng=rng,
        bias=-0.32,
    )
    left_shelf_b = np.array(
        [
            [-4.1, 6.8], [-0.96, 7.2], [-0.52, 8.8], [-1.6, 9.6], [-3.9, 9.1],
        ],
        dtype=np.float32,
    )
    mb.add_polygon_prism(
        left_shelf_b,
        -0.55,
        0.62,
        (86, 158, 206),
        (164, 218, 240),
        top_scale=0.90,
        top_dy=np.array([-0.46, 0.14, 0.02, -0.42, -0.54], dtype=np.float32),
        rng=rng,
        bias=-0.30,
    )

    right_shelf_a = np.array(
        [
            [0.64, 3.7], [4.2, 4.1], [4.7, 5.9], [3.7, 7.2],
            [0.80, 6.9], [0.64, 5.7], [0.98, 4.8],
        ],
        dtype=np.float32,
    )
    mb.add_polygon_prism(
        right_shelf_a,
        -0.55,
        0.80,
        (72, 142, 194),
        (146, 208, 236),
        top_scale=0.94,
        top_dy=np.array([-0.34, -0.68, -0.66, -0.48, 0.16, 0.02, 0.14], dtype=np.float32),
        rng=rng,
        bias=-0.32,
    )
    right_shelf_b = np.array(
        [
            [0.86, 6.7], [3.9, 7.0], [4.4, 8.9], [1.9, 9.5], [0.64, 8.9], [1.14, 7.6],
        ],
        dtype=np.float32,
    )
    mb.add_polygon_prism(
        right_shelf_b,
        -0.55,
        0.68,
        (82, 154, 204),
        (160, 216, 238),
        top_scale=0.90,
        top_dy=np.array([0.12, -0.48, -0.58, -0.44, -0.10, 0.15], dtype=np.float32),
        rng=rng,
        bias=-0.30,
    )

    # 3) Uneven snowbank drifts spilling organically over the jagged ice rims
    snow_drifts = (
        (np.array([[-4.6, 4.2], [-2.2, 4.0], [-1.3, 5.4], [-2.6, 6.8], [-4.8, 6.1]], dtype=np.float32), 0.62, 1.04),
        (np.array([[2.1, 4.2], [4.6, 4.6], [4.5, 6.6], [1.8, 6.2], [1.3, 5.1]], dtype=np.float32), 0.66, 1.12),
        (np.array([[-3.8, 7.4], [-1.5, 7.6], [-1.1, 9.0], [-3.4, 9.3]], dtype=np.float32), 0.50, 0.88),
        (np.array([[1.7, 7.2], [4.1, 7.5], [3.8, 9.2], [1.3, 8.8]], dtype=np.float32), 0.54, 0.92),
    )
    for s_pts, sy0, sy1 in snow_drifts:
        mb.add_polygon_prism(
            s_pts,
            sy0,
            sy1,
            (204, 222, 236),
            (230, 238, 244),
            top_scale=0.62,
            rng=rng,
            color_jitter=5.0,
            bias=-0.38,
        )

    # 4) Scattered fractured ice shards & angled icicle fragments leading into the dark water crack
    ice_shards = (
        (-1.15, 0.72, 4.5, -0.55, 0.16, 4.65, 0.24),
        (-0.88, 0.84, 5.8, -0.34, 0.20, 5.95, 0.22),
        (-1.12, 0.76, 7.2, -0.50, 0.18, 7.35, 0.25),
        (1.08, 0.82, 4.4, 0.46, 0.18, 4.55, 0.22),
        (0.95, 0.78, 5.9, 0.36, 0.14, 6.10, 0.26),
        (1.18, 0.74, 7.5, 0.56, 0.18, 7.62, 0.24),
        (-2.2, 0.92, 4.8, -1.8, 1.55, 4.6, 0.30),
        (2.4, 0.96, 5.2, 2.0, 1.62, 5.0, 0.32),
        (-1.6, 0.65, 3.6, -1.1, 0.98, 3.9, 0.26),
        (1.5, 0.68, 3.7, 1.0, 1.04, 4.0, 0.24),
    )
    for x0, y0, z0, x1, y1, z1, sr in ice_shards:
        mb.add_cylinder(
            (x0, y0, z0),
            (x1, y1, z1),
            sr,
            0.03,
            5,
            (168, 224, 242),
            bias=-0.42,
        )
    # Small tumbled frost/ice chunks near foreground rim
    for ix, iz, isc in ((-2.8, 3.4, 0.42), (2.7, 3.3, 0.38), (-1.4, 2.8, 0.30), (1.6, 2.9, 0.34)):
        iy = float(_glacial_height(ix, iz)) + isc * 0.35
        mb.add_icosa_rock((ix, iy, iz), (isc * 1.2, isc * 0.7, isc), (144, 206, 234), rng=rng, jitter=0.26, bias=-0.35)

    return BiomeScene(
        biome_id="glacial_peak",
        static_mesh=mb.compile(),
        sky_top=(28, 62, 118),
        sky_horizon=(188, 216, 236),
        fog_rgb=(176, 206, 228),
        sun_dir=_unit(np.array([-0.5, 0.78, 0.38], dtype=np.float32)),
        sun_color=np.array([0.96, 1.00, 1.05], dtype=np.float32),
        ambient_color=np.array([0.54, 0.64, 0.74], dtype=np.float32),
        fog_start=12.0,
        fog_span=30.0,
        exit_start_pos=np.array([0.0, 2.3, -4.8], dtype=np.float32),
        exit_hold_pos=np.array([0.0, 2.6, 0.0], dtype=np.float32),
        exit_look=np.array([0.0, 4.2, 14.0], dtype=np.float32),
        cam_angles=(
            (np.array([-5.8, 3.8, 1.0], dtype=np.float32), np.array([0.5, 4.0, 14.0], dtype=np.float32)),
            (np.array([5.8, 4.4, 2.0], dtype=np.float32), np.array([-0.6, 3.6, 13.0], dtype=np.float32)),
            (np.array([0.0, 3.2, -0.5], dtype=np.float32), np.array([0.0, 2.2, 10.0], dtype=np.float32)),
        ),
        portal_approach_pos=np.array([0.0, 2.5, 3.2], dtype=np.float32),
        portal_target_pos=np.array([0.0, 0.22, 6.4], dtype=np.float32),
        wipe_rgb=(10, 34, 58),
        wipe_ring_rgb=(82, 204, 224),
        wipe_style="crack",
    )


def _build_biome_kelp_ocean() -> BiomeScene:
    """Biome 3: Deep Kelp Forest / Ocean w/ seabed, reef mounds & shimmering air-bubble vent."""
    mb = MeshBuilder()
    rng = np.random.default_rng(20404)

    # Rippled turquoise-lit ocean seabed
    xs = np.linspace(-22.0, 22.0, 18, dtype=np.float32)
    zs = np.linspace(-16.0, 26.0, 18, dtype=np.float32)
    gx, gz = np.meshgrid(xs, zs, indexing="ij")
    h = (0.35 * np.sin(gx * 0.42) * np.cos(gz * 0.35) - 0.6).astype(np.float32)
    rgb_g = np.zeros((18, 18, 3), dtype=np.float32)
    rgb_g[:, :, 0] = 28.0 + 10.0 * np.sin(gx * 0.5)
    rgb_g[:, :, 1] = 86.0 + 16.0 * np.cos(gz * 0.4)
    rgb_g[:, :, 2] = 98.0 + 14.0 * np.sin(gz * 0.3)
    mb.add_terrain_grid(xs, zs, h, rgb_g)

    # Coral & rocky reef outcrops
    for rx, rz, rs in ((-6.5, 4.5, 1.8), (6.8, 6.0, 2.1), (-8.5, 13.5, 2.4), (8.2, 14.0, 2.2), (-2.5, 16.0, 1.9), (3.0, 18.0, 2.0)):
        mb.add_icosa_rock((rx, 0.1, rz), (rs, rs * 0.65, rs * 0.9), (32, 82, 92), rng=rng)

    # Foreground hydrothermal reef vent / bubble emitter at (0.0, 0.4, 6.8)
    mb.add_cylinder((0.0, -0.6, 6.8), (0.0, 0.9, 6.8), 1.4, 0.65, 8, (36, 62, 74))
    mb.add_icosa_rock((0.0, 2.4, 6.8), (0.85, 0.85, 0.85), (128, 226, 232), rng=rng, jitter=0.04, emissive=True)

    return BiomeScene(
        biome_id="kelp_ocean",
        static_mesh=mb.compile(),
        sky_top=(12, 78, 108),
        sky_horizon=(24, 136, 152),
        fog_rgb=(18, 102, 122),
        sun_dir=_unit(np.array([0.12, 0.96, 0.25], dtype=np.float32)),
        sun_color=np.array([0.62, 1.02, 1.04], dtype=np.float32),
        ambient_color=np.array([0.28, 0.56, 0.64], dtype=np.float32),
        fog_start=6.5,
        fog_span=20.0,
        exit_start_pos=np.array([0.0, 5.2, -1.8], dtype=np.float32),
        exit_hold_pos=np.array([0.0, 3.0, -2.5], dtype=np.float32),
        exit_look=np.array([0.0, 2.6, 8.0], dtype=np.float32),
        cam_angles=(
            (np.array([-4.4, 2.8, -1.5], dtype=np.float32), np.array([0.4, 2.8, 8.5], dtype=np.float32)),
            (np.array([4.6, 3.6, 0.0], dtype=np.float32), np.array([-0.5, 2.4, 8.0], dtype=np.float32)),
            (np.array([0.0, 2.2, -3.0], dtype=np.float32), np.array([0.0, 3.4, 7.5], dtype=np.float32)),
        ),
        portal_approach_pos=np.array([0.0, 2.4, 2.2], dtype=np.float32),
        portal_target_pos=np.array([0.0, 2.4, 6.7], dtype=np.float32),
        wipe_rgb=(18, 88, 104),
        wipe_ring_rgb=(154, 236, 238),
        wipe_style="bubble",
    )


def _add_lava_ribbon(
    mb: MeshBuilder,
    centerline: tuple[tuple[float, float, float], ...],
    y0: float,
    y1: float,
    rgb: tuple[float, float, float],
    *,
    bias: float = 0.0,
) -> None:
    """Append a winding, variable-width organic molten lava ribbon from (x, z, half_w) nodes."""
    if len(centerline) < 2:
        return
    left_pts: list[tuple[float, float]] = []
    right_pts: list[tuple[float, float]] = []
    n = len(centerline)
    for i, (cx, cz, hw) in enumerate(centerline):
        if i == 0:
            tx = centerline[1][0] - cx
            tz = centerline[1][1] - cz
        elif i == n - 1:
            tx = cx - centerline[n - 2][0]
            tz = cz - centerline[n - 2][1]
        else:
            tx = centerline[i + 1][0] - centerline[i - 1][0]
            tz = centerline[i + 1][1] - centerline[i - 1][1]
        t_len = max(1e-5, math.hypot(tx, tz))
        nx, nz = -tz / t_len, tx / t_len
        left_pts.append((cx + nx * hw, cz + nz * hw))
        right_pts.append((cx - nx * hw, cz - nz * hw))

    # Build individual convex quads per segment so concave bends triangulate cleanly
    for i in range(n - 1):
        quad_xz = np.array(
            [left_pts[i], right_pts[i], right_pts[i + 1], left_pts[i + 1]],
            dtype=np.float32,
        )
        mb.add_polygon_prism(
            quad_xz,
            y0,
            y1,
            rgb,
            rgb,
            cap_top=True,
            emissive=True,
            bias=bias,
        )


def _add_rainforest_tree(
    mb: MeshBuilder,
    rng: np.random.Generator,
    tx: float,
    ground_y: float,
    tz: float,
    height: float,
    trunk_r: float,
) -> None:
    """Append an organic rainforest tree w/ flared buttress roots, leaning trunk & layered canopy."""
    lean_x = float(rng.uniform(-0.75, 0.75))
    lean_z = float(rng.uniform(-0.55, 0.55))
    bark_col = (34, 48, 46)
    bark_hi = (42, 56, 52)

    # Gently curving 2-segment tapered trunk
    mid_y = ground_y + height * 0.50
    mid_p = (tx + lean_x * 0.40, mid_y, tz + lean_z * 0.40)
    top_p = (tx + lean_x, ground_y + height, tz + lean_z)
    mb.add_cylinder((tx, ground_y - 0.35, tz), mid_p, trunk_r * 1.18, trunk_r * 0.68, 7, bark_col, cap_top=False)
    mb.add_cylinder(mid_p, top_p, trunk_r * 0.68, trunk_r * 0.30, 7, bark_hi)

    # 4-5 wide flaring buttress root fins anchoring trunk into mossy ground
    n_roots = 5
    root_yaw = float(rng.uniform(0.0, 2.0 * math.pi))
    for r_i in range(n_roots):
        ra = root_yaw + r_i * (2.0 * math.pi / n_roots) + float(rng.uniform(-0.22, 0.22))
        reach = trunk_r * float(rng.uniform(2.0, 2.85))
        r_h = float(rng.uniform(1.8, 2.9))
        ca, sa = math.cos(ra), math.sin(ra)
        pa, pb = -sa, ca
        w_base = trunk_r * 0.26
        verts = np.array(
            [
                [tx + ca * (trunk_r * 0.45) + pa * w_base, ground_y - 0.25, tz + sa * (trunk_r * 0.45) + pb * w_base],
                [tx + ca * (trunk_r * 0.45) - pa * w_base, ground_y - 0.25, tz + sa * (trunk_r * 0.45) - pb * w_base],
                [tx + ca * reach, ground_y - 0.22, tz + sa * reach],
                [tx + ca * (trunk_r * 0.55) + lean_x * 0.10, ground_y + r_h, tz + sa * (trunk_r * 0.55) + lean_z * 0.10],
            ],
            dtype=np.float32,
        )
        faces = np.array([[0, 2, 3], [2, 1, 3], [0, 1, 2]], dtype=np.int32)
        mb.add_triangles(verts, faces, bark_col, double_sided=True)

    # 3 forked upper boughs + layered asymmetric canopy clusters (no stiff umbrella cone!)
    bough_y = ground_y + height * 0.64
    bough_base = (tx + lean_x * 0.62, bough_y, tz + lean_z * 0.62)
    b_yaw = float(rng.uniform(0.0, 2.0 * math.pi))
    for b_i in range(3):
        ba = b_yaw + b_i * (2.0 * math.pi / 3.0) + float(rng.uniform(-0.35, 0.35))
        b_len = float(rng.uniform(2.2, 3.4))
        b_rise = float(rng.uniform(1.6, 2.8))
        tip = (
            bough_base[0] + math.cos(ba) * b_len,
            bough_base[1] + b_rise,
            bough_base[2] + math.sin(ba) * b_len,
        )
        mb.add_cylinder(bough_base, tip, trunk_r * 0.34, trunk_r * 0.14, 5, bark_col)
        # Flattened organic foliage dome/cluster at bough tip
        c_rx = float(rng.uniform(2.0, 3.1))
        c_ry = float(rng.uniform(0.95, 1.45))
        c_col = (
            float(16 + rng.uniform(-4, 8)),
            float(64 + rng.uniform(-8, 18)),
            float(58 + rng.uniform(-6, 14)),
        )
        mb.add_icosa_rock(
            (tip[0], tip[1] + 0.35, tip[2]),
            (c_rx, c_ry, c_rx * float(rng.uniform(0.82, 1.16))),
            c_col,
            rng=rng,
            jitter=0.22,
        )
    # Upper crown asymmetric canopy cluster capping the main trunk
    crown_r = float(rng.uniform(2.5, 3.5))
    mb.add_icosa_rock(
        (top_p[0] + float(rng.uniform(-0.4, 0.4)), top_p[1] - 0.3, top_p[2] + float(rng.uniform(-0.4, 0.4))),
        (crown_r, float(rng.uniform(1.1, 1.6)), crown_r * 0.92),
        (22, 78, 68),
        rng=rng,
        jitter=0.22,
    )


def _add_arched_fern_frond(
    mb: MeshBuilder,
    base_pos: tuple[float, float, float],
    tip_pos: tuple[float, float, float],
    arch_height: float,
    max_leaflet_len: float,
    *,
    n_segments: int = 9,
    stem_rgb: tuple[float, float, float] = (28, 114, 82),
    leaf_rgb: tuple[float, float, float] = (38, 148, 102),
    bias: float = 0.0,
) -> None:
    """Append an arched, segmented fern frond with curved spine and paired angled leaflets."""
    p0 = np.array(base_pos, dtype=np.float32)
    p2 = np.array(tip_pos, dtype=np.float32)
    # Quadratic Bezier control point arching gracefully above & slightly beyond midpoint
    p1 = (p0 + p2) * 0.5 + np.array([0.0, arch_height, 0.0], dtype=np.float32)

    pts: list[np.ndarray] = []
    for i in range(n_segments + 1):
        u = i / float(n_segments)
        pt = ((1.0 - u) ** 2) * p0 + 2.0 * (1.0 - u) * u * p1 + (u ** 2) * p2
        pts.append(pt.astype(np.float32))

    world_up = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    for i in range(n_segments):
        u0 = i / float(n_segments)
        u1 = (i + 1) / float(n_segments)
        a, b = pts[i], pts[i + 1]
        r0 = _lerp(0.11, 0.025, u0)
        r1 = _lerp(0.11, 0.025, u1)
        mb.add_cylinder(tuple(a), tuple(b), r0, r1, 5, stem_rgb, cap_top=(i == n_segments - 1), bias=bias)

        # Attach paired angled pinnae (leaflets) along segments 1..n_segments-1
        if i >= 1:
            um = 0.5 * (u0 + u1)
            env = math.sin(math.pi * _clamp(um, 0.08, 0.96)) ** 0.72
            l_len = max_leaflet_len * env
            l_wid = l_len * 0.34
            fwd = _unit(b - a)
            side = _unit(np.cross(fwd, world_up))
            if float(np.linalg.norm(side)) < 0.2:
                side = np.array([1.0, 0.0, 0.0], dtype=np.float32)
            up_l = _unit(np.cross(side, fwd))
            mid = 0.5 * (a + b)
            for sign in (-1.0, 1.0):
                # Angle leaflet slightly forward along frond & softly drooping outward
                l_dir = _unit(side * (0.84 * sign) + fwd * 0.44 - up_l * 0.22)
                tip = mid + l_dir * l_len
                base_a = mid - fwd * (l_wid * 0.42) + side * (0.04 * sign)
                base_b = mid + fwd * (l_wid * 0.58) + side * (0.04 * sign)
                mid_rib = mid + l_dir * (l_len * 0.48) + up_l * (l_len * 0.07)
                verts = np.vstack((base_a, base_b, mid_rib, tip)).astype(np.float32)
                faces = np.array([[0, 1, 2], [1, 3, 2], [0, 2, 3]], dtype=np.int32)
                l_col = (
                    _clamp(leaf_rgb[0] + um * 18.0, 0.0, 235.0),
                    _clamp(leaf_rgb[1] + um * 24.0, 0.0, 235.0),
                    _clamp(leaf_rgb[2] + um * 14.0, 0.0, 235.0),
                )
                mb.add_triangles(verts, faces, l_col, double_sided=True, bias=bias)


def _add_acacia_tree(
    mb: MeshBuilder,
    rng: np.random.Generator,
    ax: float,
    ground_y: float,
    az: float,
    height: float,
    scale: float = 1.0,
) -> None:
    """Append an authentic savanna acacia with slender forked branches & layered flat canopies."""
    bark_col = (68, 46, 30)
    lean_x = float(rng.uniform(-0.55, 0.55)) * scale
    lean_z = float(rng.uniform(-0.35, 0.35)) * scale
    fork_y = ground_y + height * 0.52
    fork_p = (ax + lean_x * 0.55, fork_y, az + lean_z * 0.55)
    # Slender slightly leaning lower trunk
    mb.add_cylinder(
        (ax, ground_y - 0.3, az),
        fork_p,
        0.24 * scale,
        0.15 * scale,
        6,
        bark_col,
    )

    # 3-4 slender spreading forked branches holding flat layered asymmetrical canopy pads
    n_branches = 4
    base_yaw = float(rng.uniform(0.0, 2.0 * math.pi))
    for b_i in range(n_branches):
        ang = base_yaw + b_i * (2.0 * math.pi / n_branches) + float(rng.uniform(-0.35, 0.35))
        spread = float(rng.uniform(1.3, 2.4)) * scale
        tip_y = ground_y + height * float(rng.uniform(0.86, 1.06))
        mid_b = (
            fork_p[0] + math.cos(ang) * spread * 0.52,
            _lerp(fork_y, tip_y, 0.58),
            fork_p[2] + math.sin(ang) * spread * 0.52,
        )
        tip_b = (
            fork_p[0] + math.cos(ang) * spread,
            tip_y,
            fork_p[2] + math.sin(ang) * spread,
        )
        mb.add_cylinder(fork_p, mid_b, 0.12 * scale, 0.08 * scale, 5, bark_col, cap_top=False)
        mb.add_cylinder(mid_b, tip_b, 0.08 * scale, 0.045 * scale, 5, bark_col)

        # Flat layered acacia canopy disc at branch crown
        c_sides = 8
        c_ang = np.linspace(0.0, 2.0 * math.pi, c_sides, endpoint=False, dtype=np.float32) + float(rng.uniform(-0.2, 0.2))
        c_rad = float(rng.uniform(1.55, 2.35)) * scale * rng.uniform(0.78, 1.22, size=c_sides).astype(np.float32)
        c_pts = np.stack((tip_b[0] + c_rad * np.cos(c_ang), tip_b[2] - c_rad * 0.84 * np.sin(c_ang)), axis=1).astype(np.float32)
        pad_h = float(rng.uniform(0.32, 0.52)) * scale
        shade = float(rng.uniform(-10.0, 12.0))
        mb.add_polygon_prism(
            c_pts,
            tip_b[1] - 0.10 * scale,
            tip_b[1] + pad_h,
            (_clamp(78 + shade, 45, 130), _clamp(70 + shade, 42, 120), _clamp(34 + shade * 0.5, 20, 65)),
            (_clamp(104 + shade, 55, 155), _clamp(92 + shade, 50, 140), _clamp(44 + shade * 0.5, 24, 75)),
            top_scale=0.80,
            rng=rng,
            color_jitter=6.0,
        )


def _build_biome_volcanic_coast() -> BiomeScene:
    """Biome 4: Volcanic Basalt Coast at dusk w/ branching organic lava fissure & portal ember."""
    mb = MeshBuilder()
    rng = np.random.default_rng(20505)

    # Dark volcanic sea & black basalt shore recessed cleanly beneath the lava fissure (26x26)
    xs = np.linspace(-24.0, 24.0, 26, dtype=np.float32)
    zs = np.linspace(-16.0, 28.0, 26, dtype=np.float32)
    gx, gz = np.meshgrid(xs, zs, indexing="ij")
    h = _volcanic_height(gx, gz).astype(np.float32)
    rgb_g = np.zeros((26, 26, 3), dtype=np.float32)
    rgb_g[:, :, 0] = 36.0 + 10.0 * np.sin(gz * 0.3)
    rgb_g[:, :, 1] = 28.0 + 7.0 * np.cos(gx * 0.3)
    rgb_g[:, :, 2] = 44.0 + 10.0 * np.sin(gx * 0.35)
    mb.add_terrain_grid(xs, zs, h, rgb_g, bias=0.45)

    # Hexagonal columnar black basalt sea stacks (clusters of 6-sided columns)
    stack_clusters = (
        (-7.5, 8.0, 9.0), (-4.2, 13.5, 11.5), (5.5, 9.0, 10.2),
        (9.0, 15.0, 12.5), (-11.0, 17.5, 13.0), (0.8, 18.5, 11.0),
    )
    for cx, cz, ch in stack_clusters:
        for dx, dz, h_mul in ((0.0, 0.0, 1.0), (-1.1, 0.6, 0.72), (1.1, 0.5, 0.66), (0.2, -1.0, 0.55)):
            mb.add_cylinder((cx + dx, -0.65, cz + dz), (cx + dx, ch * h_mul, cz + dz), 0.72, 0.68, 6, (34, 34, 42))

    # Branching, organic lava fissure / pooled magma stream with forked tributaries (no "7" shape!)
    # Outer deep-crimson cooling glow border -> bright fiery molten orange stream -> incandescent gold veins
    main_stream_outer = (
        (-1.15, 2.5, 0.56), (-0.55, 3.7, 0.88), (0.18, 4.9, 1.25),
        (-0.08, 6.2, 1.58), (0.45, 7.5, 1.18), (0.10, 8.7, 0.72), (-0.45, 9.8, 0.40),
    )
    main_stream_mid = (
        (-1.12, 2.6, 0.38), (-0.52, 3.7, 0.66), (0.16, 4.9, 0.96),
        (-0.06, 6.2, 1.22), (0.42, 7.5, 0.86), (0.08, 8.7, 0.48), (-0.42, 9.7, 0.24),
    )
    main_stream_core = (
        (-0.85, 3.1, 0.16), (-0.42, 3.9, 0.28), (0.12, 5.0, 0.46),
        (-0.04, 6.2, 0.56), (0.36, 7.4, 0.34), (0.06, 8.5, 0.18),
    )
    # Tributary A: forks left-forward across near basalt shelf
    trib_left_outer = ((-0.32, 4.6, 0.64), (-1.45, 4.2, 0.52), (-2.55, 3.7, 0.38), (-3.55, 3.2, 0.22))
    trib_left_mid = ((-0.32, 4.6, 0.42), (-1.45, 4.2, 0.34), (-2.55, 3.7, 0.22), (-3.45, 3.25, 0.12))
    # Tributary B: forks right-mid toward sea stacks
    trib_right_outer = ((0.35, 5.8, 0.72), (1.55, 5.5, 0.56), (2.68, 4.9, 0.40), (3.65, 4.5, 0.22))
    trib_right_mid = ((0.35, 5.8, 0.48), (1.55, 5.5, 0.36), (2.68, 4.9, 0.22), (3.55, 4.55, 0.12))
    # Tributary C: forks rear-left from main magma pool
    trib_rear_outer = ((-0.15, 6.6, 0.66), (-1.35, 7.3, 0.50), (-2.48, 8.1, 0.34), (-3.35, 8.8, 0.18))
    trib_rear_mid = ((-0.15, 6.6, 0.42), (-1.35, 7.3, 0.30), (-2.48, 8.1, 0.18), (-3.25, 8.75, 0.10))
    # Tributary D: short right-rear spur
    trib_spur_outer = ((0.40, 7.3, 0.52), (1.45, 7.8, 0.38), (2.35, 8.4, 0.22))
    trib_spur_mid = ((0.40, 7.3, 0.32), (1.45, 7.8, 0.22), (2.25, 8.35, 0.11))

    for ribbon in (main_stream_outer, trib_left_outer, trib_right_outer, trib_rear_outer, trib_spur_outer):
        _add_lava_ribbon(mb, ribbon, -0.46, -0.23, (168, 42, 18), bias=-0.08)
    for ribbon in (main_stream_mid, trib_left_mid, trib_right_mid, trib_rear_mid, trib_spur_mid):
        _add_lava_ribbon(mb, ribbon, -0.36, -0.18, (234, 96, 26), bias=-0.26)
    _add_lava_ribbon(mb, main_stream_core, -0.26, -0.12, (248, 178, 62), bias=-0.46)

    # Dark cooled basalt rim shelves & irregular floating basalt crust islands breaking up the lava pool
    crust_islands = (
        # Small dark cooled basalt crust islands sitting right inside the magma pool & branches
        (np.array([[-0.52, 5.35], [0.06, 5.25], [0.22, 5.72], [-0.34, 5.90], [-0.66, 5.64]], dtype=np.float32), -0.24, -0.05),
        (np.array([[0.20, 6.38], [0.74, 6.30], [0.84, 6.76], [0.36, 6.92], [0.08, 6.66]], dtype=np.float32), -0.24, -0.04),
        (np.array([[-0.88, 6.18], [-0.36, 6.08], [-0.26, 6.52], [-0.74, 6.68]], dtype=np.float32), -0.24, -0.06),
        (np.array([[-0.22, 3.85], [0.18, 3.82], [0.24, 4.22], [-0.26, 4.28]], dtype=np.float32), -0.24, -0.06),
        (np.array([[0.12, 7.62], [0.58, 7.56], [0.64, 7.98], [0.18, 8.05]], dtype=np.float32), -0.24, -0.05),
        # Irregular fractured dark basalt shore banks framing the fissure organically
        (np.array([[-4.4, 4.9], [-2.1, 4.7], [-1.3, 5.6], [-2.0, 6.8], [-4.5, 6.9]], dtype=np.float32), -0.58, 0.16),
        (np.array([[1.7, 6.1], [4.3, 5.8], [4.8, 7.4], [2.4, 7.6], [1.4, 6.8]], dtype=np.float32), -0.58, 0.18),
        (np.array([[1.2, 2.7], [3.8, 2.8], [3.5, 4.2], [1.4, 4.5], [0.6, 3.5]], dtype=np.float32), -0.58, 0.12),
        (np.array([[-3.8, 1.8], [-1.6, 2.1], [-1.9, 3.3], [-4.1, 2.9]], dtype=np.float32), -0.58, 0.14),
    )
    for c_pts, cy0, cy1 in crust_islands:
        mb.add_polygon_prism(
            c_pts,
            cy0,
            cy1,
            (32, 28, 34),
            (42, 36, 42),
            top_scale=0.88,
            rng=rng,
            color_jitter=5.0,
            bias=-0.62,
        )

    # Low broken hexagonal basalt shore steps flanking the magma banks
    for bx, bz, bh in ((-3.5, 5.8, 1.1), (-2.8, 6.2, 0.72), (3.4, 6.6, 1.25), (2.7, 7.0, 0.80), (-2.4, 8.9, 0.95)):
        mb.add_cylinder((bx, -0.55, bz), (bx, bh, bz), 0.56, 0.52, 6, (36, 34, 42), bias=-0.56)

    # Hero drifting glowing volcanic ember at (0.0, 2.6, 6.2) — luminous incandescent molten core
    mb.add_icosa_rock((0.0, 2.6, 6.2), (0.50, 0.52, 0.50), (246, 166, 62), rng=rng, jitter=0.14, emissive=True)
    mb.add_icosa_rock((0.18, 2.48, 6.02), (0.28, 0.24, 0.26), (226, 92, 30), rng=rng, jitter=0.18, emissive=True)
    mb.add_icosa_rock((-0.20, 2.70, 6.08), (0.22, 0.20, 0.22), (208, 68, 24), rng=rng, jitter=0.16, emissive=True)

    return BiomeScene(
        biome_id="volcanic_coast",
        static_mesh=mb.compile(),
        sky_top=(28, 22, 54),
        sky_horizon=(198, 86, 56),
        fog_rgb=(126, 58, 56),
        sun_dir=_unit(np.array([0.42, 0.32, 0.85], dtype=np.float32)),
        sun_color=np.array([1.10, 0.62, 0.42], dtype=np.float32),
        ambient_color=np.array([0.36, 0.28, 0.42], dtype=np.float32),
        fog_start=10.0,
        fog_span=26.0,
        exit_start_pos=np.array([0.0, 0.8, -2.5], dtype=np.float32),
        exit_hold_pos=np.array([0.0, 2.8, -2.0], dtype=np.float32),
        exit_look=np.array([0.0, 3.2, 10.0], dtype=np.float32),
        cam_angles=(
            (np.array([-5.2, 3.2, -0.5], dtype=np.float32), np.array([0.5, 3.0, 10.0], dtype=np.float32)),
            (np.array([5.4, 2.4, 0.5], dtype=np.float32), np.array([-0.5, 3.4, 11.0], dtype=np.float32)),
            (np.array([0.0, 4.2, -2.2], dtype=np.float32), np.array([0.0, 2.6, 8.5], dtype=np.float32)),
        ),
        portal_approach_pos=np.array([0.0, 2.6, 2.0], dtype=np.float32),
        portal_target_pos=np.array([0.0, 2.6, 6.1], dtype=np.float32),
        wipe_rgb=(176, 62, 22),
        wipe_ring_rgb=(244, 178, 68),
        wipe_style="ember",
    )


def _build_biome_biolum_rainforest() -> BiomeScene:
    """Biome 5: Bioluminescent Rainforest w/ buttress trees, arched fern frond & mushroom clusters."""
    mb = MeshBuilder()
    rng = np.random.default_rng(20606)

    # Dark mossy nocturnal rainforest floor
    xs = np.linspace(-22.0, 22.0, 20, dtype=np.float32)
    zs = np.linspace(-16.0, 26.0, 20, dtype=np.float32)
    gx, gz = np.meshgrid(xs, zs, indexing="ij")
    h = _rainforest_height(gx, gz).astype(np.float32)
    rgb_g = np.zeros((20, 20, 3), dtype=np.float32)
    rgb_g[:, :, 0] = 16.0 + 6.0 * np.sin(gx * 0.5)
    rgb_g[:, :, 1] = 46.0 + 12.0 * np.cos(gz * 0.4)
    rgb_g[:, :, 2] = 48.0 + 10.0 * np.sin(gz * 0.3)
    mb.add_terrain_grid(xs, zs, h, rgb_g)

    # Organic buttress-rooted rainforest trees with leaning trunks & multi-cluster layered canopies
    tree_specs = (
        (-7.6, 5.2, 12.4, 0.72),
        (7.9, 5.6, 13.0, 0.76),
        (-5.8, 13.2, 14.2, 0.80),
        (6.2, 14.2, 13.6, 0.74),
        (-11.2, 11.2, 14.8, 0.84),
        (11.0, 11.6, 13.8, 0.78),
        (-0.6, 18.8, 15.2, 0.86),
    )
    for tx, tz, th, tr in tree_specs:
        _add_rainforest_tree(mb, rng, tx, float(_rainforest_height(tx, tz)), tz, th, tr)

    # Varied bioluminescent mushroom clusters with distinct heights, tilted stems & dome caps
    cluster_centers = (
        (-3.7, 4.3, (62, 226, 208)),
        (3.8, 4.8, (152, 120, 238)),
        (-2.8, 9.2, (144, 118, 236)),
        (3.3, 10.2, (64, 228, 204)),
        (-5.1, 7.9, (84, 236, 186)),
        (4.8, 8.2, (162, 128, 240)),
        (-1.8, 12.4, (70, 224, 214)),
    )
    for cx, cz, col in cluster_centers:
        n_caps = int(rng.integers(2, 5))
        for m_i in range(n_caps):
            ang = m_i * 2.1 + float(rng.uniform(-0.4, 0.4))
            dist = 0.0 if m_i == 0 else float(rng.uniform(0.42, 0.92))
            mx = cx + math.cos(ang) * dist
            mz = cz + math.sin(ang) * dist
            my = float(_rainforest_height(mx, mz))
            mh = float(rng.uniform(0.95, 1.48)) if m_i == 0 else float(rng.uniform(0.42, 0.92))
            cap_r = mh * float(rng.uniform(0.44, 0.62))
            tilt_x = math.cos(ang) * mh * float(rng.uniform(0.08, 0.24))
            tilt_z = math.sin(ang) * mh * float(rng.uniform(0.08, 0.24))
            stem_top = (mx + tilt_x, my + mh, mz + tilt_z)
            # Slightly curved/tilted stem
            mb.add_cylinder((mx, my - 0.08, mz), stem_top, cap_r * 0.24, cap_r * 0.16, 6, (44, 84, 82))
            # Rounded two-tier glowing mushroom cap (flared brim + domed top)
            cap_mid = (stem_top[0] + tilt_x * 0.12, stem_top[1] + cap_r * 0.34, stem_top[2] + tilt_z * 0.12)
            cap_apex = (cap_mid[0], cap_mid[1] + cap_r * 0.24, cap_mid[2])
            mb.add_organic_cone(
                (stem_top[0], stem_top[1] - 0.04, stem_top[2]),
                cap_mid,
                cap_r,
                cap_r * 0.56,
                8,
                col,
                rng=rng,
                radial_jitter=0.10,
                color_jitter=8.0,
                cap_top=False,
                emissive=True,
            )
            mb.add_organic_cone(
                cap_mid,
                cap_apex,
                cap_r * 0.56,
                0.08,
                8,
                (min(242.0, col[0] + 18.0), min(242.0, col[1] + 16.0), min(242.0, col[2] + 12.0)),
                rng=rng,
                radial_jitter=0.08,
                color_jitter=5.0,
                emissive=True,
            )

    # Hero arched, segmented foreground fern frond curving gracefully toward golden raindrop at (0.0, 2.25, 6.1)
    f_ground = float(_rainforest_height(-2.9, 7.5))
    _add_arched_fern_frond(
        mb,
        (-2.95, f_ground - 0.12, 7.55),
        (-0.26, 2.34, 6.18),
        arch_height=1.55,
        max_leaflet_len=0.92,
        n_segments=9,
        stem_rgb=(32, 128, 90),
        leaf_rgb=(44, 166, 112),
    )
    # Companion smaller arching fern fronds radiating from the same clump + opposite bank for lush depth
    _add_arched_fern_frond(
        mb,
        (-3.10, f_ground - 0.12, 7.65),
        (-4.85, f_ground + 1.35, 6.40),
        arch_height=1.15,
        max_leaflet_len=0.58,
        n_segments=7,
        stem_rgb=(24, 98, 72),
        leaf_rgb=(30, 128, 88),
    )
    _add_arched_fern_frond(
        mb,
        (-2.80, f_ground - 0.12, 7.75),
        (-1.45, f_ground + 1.15, 9.20),
        arch_height=0.95,
        max_leaflet_len=0.52,
        n_segments=7,
        stem_rgb=(24, 96, 70),
        leaf_rgb=(28, 122, 86),
    )
    rf_ground = float(_rainforest_height(3.6, 7.0))
    _add_arched_fern_frond(
        mb,
        (3.65, rf_ground - 0.12, 7.05),
        (1.95, rf_ground + 1.32, 6.20),
        arch_height=1.05,
        max_leaflet_len=0.54,
        n_segments=7,
        stem_rgb=(24, 102, 76),
        leaf_rgb=(32, 134, 92),
    )

    # Glistening golden raindrop poised at the arching fern tip
    mb.add_icosa_rock((0.0, 2.25, 6.1), (0.50, 0.64, 0.50), (242, 204, 82), rng=rng, jitter=0.04, emissive=True)

    return BiomeScene(
        biome_id="biolum_rainforest",
        static_mesh=mb.compile(),
        sky_top=(12, 24, 44),
        sky_horizon=(28, 78, 88),
        fog_rgb=(20, 58, 68),
        sun_dir=_unit(np.array([-0.25, 0.86, 0.44], dtype=np.float32)),
        sun_color=np.array([0.56, 0.98, 0.92], dtype=np.float32),
        ambient_color=np.array([0.24, 0.46, 0.52], dtype=np.float32),
        fog_start=7.5,
        fog_span=22.0,
        exit_start_pos=np.array([0.0, 2.2, -3.8], dtype=np.float32),
        exit_hold_pos=np.array([0.0, 2.4, -1.2], dtype=np.float32),
        exit_look=np.array([0.0, 2.4, 8.0], dtype=np.float32),
        cam_angles=(
            (np.array([-4.2, 2.6, -1.0], dtype=np.float32), np.array([0.3, 2.2, 8.0], dtype=np.float32)),
            (np.array([4.4, 3.2, 0.2], dtype=np.float32), np.array([-0.4, 2.1, 8.0], dtype=np.float32)),
            (np.array([0.0, 2.0, -2.5], dtype=np.float32), np.array([0.0, 2.6, 7.5], dtype=np.float32)),
        ),
        portal_approach_pos=np.array([0.0, 2.25, 2.1], dtype=np.float32),
        portal_target_pos=np.array([0.0, 2.25, 6.0], dtype=np.float32),
        wipe_rgb=(172, 134, 36),
        wipe_ring_rgb=(248, 224, 118),
        wipe_style="droplet",
    )


def _build_biome_highland_savanna() -> BiomeScene:
    """Biome 6: Highland Savanna / Steppe at golden sunrise w/ forked acacias & round horizon sun."""
    mb = MeshBuilder()
    rng = np.random.default_rng(20707)

    # Rolling golden highland steppe hills
    xs = np.linspace(-26.0, 26.0, 22, dtype=np.float32)
    zs = np.linspace(-16.0, 32.0, 22, dtype=np.float32)
    gx, gz = np.meshgrid(xs, zs, indexing="ij")
    h = _savanna_height(gx, gz).astype(np.float32)
    rgb_g = np.zeros((22, 22, 3), dtype=np.float32)
    rgb_g[:, :, 0] = 198.0 + 18.0 * np.sin(gx * 0.25)
    rgb_g[:, :, 1] = 152.0 + 16.0 * np.cos(gz * 0.25)
    rgb_g[:, :, 2] = 62.0 + 10.0 * np.sin(gz * 0.3)
    mb.add_terrain_grid(xs, zs, h, rgb_g)

    # Slender forked acacia trees with layered flat canopies framing the golden horizon
    acacias = (
        (-9.4, 11.0, 5.4, 1.00),
        (10.0, 12.4, 5.8, 1.05),
        (-13.8, 18.8, 6.2, 1.08),
        (13.4, 20.2, 6.4, 1.08),
        (-6.2, 23.5, 4.4, 0.72),
        (7.4, 24.8, 4.6, 0.75),
    )
    for ax, az, ah, asc in acacias:
        _add_acacia_tree(mb, rng, ax, float(_savanna_height(ax, az)), az, ah, scale=asc)

    # Smooth 24-sided circular golden sunrise sun disc at (0.0, 4.2, 21.5) (halo drawn on sky layer)
    mb.add_faceted_disc(
        (0.0, 4.2, 21.5),
        3.05,
        3.05,
        24,
        (248, 220, 126),
        (244, 186, 82),
        emissive=True,
    )

    return BiomeScene(
        biome_id="highland_savanna",
        static_mesh=mb.compile(),
        sky_top=(68, 74, 134),
        sky_horizon=(242, 174, 88),
        fog_rgb=(224, 162, 86),
        sun_dir=_unit(np.array([0.0, 0.26, 0.96], dtype=np.float32)),
        sun_color=np.array([1.08, 0.88, 0.56], dtype=np.float32),
        ambient_color=np.array([0.58, 0.46, 0.34], dtype=np.float32),
        fog_start=12.0,
        fog_span=32.0,
        exit_start_pos=np.array([0.0, 1.3, -2.5], dtype=np.float32),
        exit_hold_pos=np.array([0.0, 1.8, 0.5], dtype=np.float32),
        exit_look=np.array([0.0, 3.4, 20.0], dtype=np.float32),
        cam_angles=(
            (np.array([-5.5, 2.2, 0.0], dtype=np.float32), np.array([0.2, 3.2, 18.0], dtype=np.float32)),
            (np.array([5.8, 3.0, 1.2], dtype=np.float32), np.array([-0.2, 3.0, 19.0], dtype=np.float32)),
            (np.array([0.0, 1.6, -1.0], dtype=np.float32), np.array([0.0, 3.8, 21.0], dtype=np.float32)),
        ),
        portal_approach_pos=np.array([0.0, 3.6, 8.5], dtype=np.float32),
        portal_target_pos=np.array([0.0, 4.2, 19.8], dtype=np.float32),
        wipe_rgb=(236, 168, 66),
        wipe_ring_rgb=(250, 228, 152),
        wipe_style="sun_ring",
    )


def _build_biome_pacific_coast_return() -> BiomeScene:
    """Biome 7: Pacific Coast Return — calm moonlit coastal ridge, pines, boulders & round silver moon."""
    mb = MeshBuilder()
    rng = np.random.default_rng(20808)

    # Gentle coastal meadow bluff sloping toward calm moonlit Pacific ocean (22x22)
    xs = np.linspace(-24.0, 24.0, 22, dtype=np.float32)
    zs = np.linspace(-16.0, 30.0, 22, dtype=np.float32)
    gx, gz = np.meshgrid(xs, zs, indexing="ij")
    land_mask = gz < 11.0
    h = _coast_return_height(gx, gz).astype(np.float32)
    rgb_g = np.zeros((22, 22, 3), dtype=np.float32)
    rgb_g[:, :, 0] = np.where(land_mask, 34.0 + 6.0 * np.sin(gx * 0.35), 22.0)
    rgb_g[:, :, 1] = np.where(land_mask, 60.0 + 8.0 * np.cos(gz * 0.35), 46.0)
    rgb_g[:, :, 2] = np.where(land_mask, 56.0 + 6.0 * np.sin(gz * 0.3), 82.0)
    mb.add_terrain_grid(xs, zs, h, rgb_g)

    # Staggered organic coastal pine/cedar silhouettes framing both headlands (callback to Biome 0)
    coastal_pines = (
        (-7.6, 4.8, 10.6, 0.56),
        (-10.2, 8.2, 11.8, 0.64),
        (-5.6, 9.2, 7.4, 0.42),
        (-12.6, 5.2, 9.6, 0.54),
        (7.8, 5.0, 10.8, 0.58),
        (10.5, 8.6, 12.0, 0.65),
        (5.9, 9.5, 7.6, 0.44),
        (12.8, 5.6, 9.8, 0.55),
    )
    for cx, cz, ch, cr in coastal_pines:
        cy = float(_coast_return_height(cx, cz))
        _add_organic_pine(
            mb,
            rng,
            cx,
            cy,
            cz,
            ch,
            cr,
            (40, 36, 44),
            (22, 44, 54),
            n_tiers=4 if ch > 9.0 else 3,
        )

    # Dark coastal shoreline boulders & bluff rocks grounding the foreground/midground ridge
    boulders = (
        (-4.6, 9.8, 0.95), (-3.5, 10.5, 0.62), (-6.8, 10.6, 1.15),
        (4.5, 10.0, 0.90), (5.8, 10.7, 1.08), (3.2, 10.6, 0.58),
        (-2.6, 6.4, 0.55), (2.9, 7.2, 0.64), (-5.2, 4.2, 0.72), (5.4, 4.8, 0.68),
    )
    for bx, bz, bsc in boulders:
        by = float(_coast_return_height(bx, bz))
        mb.add_icosa_rock(
            (bx, by + bsc * 0.22, bz),
            (bsc * 1.30, bsc * 0.62, bsc * 0.96),
            (32, 40, 54),
            rng=rng,
            jitter=0.22,
        )

    # Subtle silhouetted coastal bluff grass tufts along foreground meadow ridge
    for tx, tz in ((-3.4, 5.6), (-1.9, 7.8), (1.8, 8.2), (3.5, 6.0), (-4.2, 8.4), (4.1, 8.6)):
        ty = float(_coast_return_height(tx, tz))
        for b_i in range(4):
            ba = b_i * 1.5 + float(rng.uniform(-0.3, 0.3))
            bh = float(rng.uniform(0.45, 0.85))
            lean = float(rng.uniform(0.18, 0.36))
            p0 = np.array([tx - 0.06, ty - 0.05, tz], dtype=np.float32)
            p1 = np.array([tx + 0.06, ty - 0.05, tz], dtype=np.float32)
            p2 = np.array([tx + math.cos(ba) * lean, ty + bh, tz + math.sin(ba) * lean], dtype=np.float32)
            mb.add_triangles(
                np.vstack((p0, p1, p2)),
                np.array([[0, 1, 2]], dtype=np.int32),
                (28, 52, 54),
                double_sided=True,
            )

    # Smooth 24-sided silver full moon disc over the Pacific horizon (halo & stars on sky layer)
    mb.add_faceted_disc(
        (0.0, 7.6, 24.0),
        2.15,
        2.15,
        24,
        (228, 236, 246),
        (200, 216, 236),
        emissive=True,
    )

    return BiomeScene(
        biome_id="pacific_coast_return",
        static_mesh=mb.compile(),
        sky_top=(14, 24, 48),
        sky_horizon=(52, 78, 114),
        fog_rgb=(36, 56, 86),
        sun_dir=_unit(np.array([0.0, 0.36, 0.93], dtype=np.float32)),
        sun_color=np.array([0.74, 0.84, 0.98], dtype=np.float32),
        ambient_color=np.array([0.30, 0.38, 0.54], dtype=np.float32),
        fog_start=11.0,
        fog_span=30.0,
        exit_start_pos=np.array([0.0, 2.2, 4.2], dtype=np.float32),
        exit_hold_pos=np.array([0.0, 2.6, -1.8], dtype=np.float32),
        exit_look=np.array([0.0, 3.6, 18.0], dtype=np.float32),
        cam_angles=(
            (np.array([-4.0, 2.6, -1.5], dtype=np.float32), np.array([0.2, 3.4, 18.0], dtype=np.float32)),
            (np.array([4.2, 3.0, -1.0], dtype=np.float32), np.array([-0.2, 3.6, 18.0], dtype=np.float32)),
            (np.array([0.0, 2.5, -3.2], dtype=np.float32), np.array([0.0, 4.0, 20.0], dtype=np.float32)),
        ),
        portal_approach_pos=np.array([0.0, 2.8, -3.8], dtype=np.float32),
        portal_target_pos=np.array([0.0, 4.0, 20.0], dtype=np.float32),
        wipe_rgb=(8, 12, 22),
        wipe_ring_rgb=(120, 148, 188),
        wipe_style="none",
    )


def build_all_biomes() -> tuple[BiomeScene, ...]:
    """Pre-compile all 8 nature biomes once at startup."""
    return (
        _build_biome_misty_forest(),
        _build_biome_red_canyon(),
        _build_biome_glacial_peak(),
        _build_biome_kelp_ocean(),
        _build_biome_volcanic_coast(),
        _build_biome_biolum_rainforest(),
        _build_biome_highland_savanna(),
        _build_biome_pacific_coast_return(),
    )


# ---------------------------------------------------------------------------
# Dynamic Audio-Reactive Props (1x Structural Sway + 2x Shimmer Particles)
# ---------------------------------------------------------------------------


def _add_lowpoly_fish(
    mb: MeshBuilder,
    pos: np.ndarray,
    heading: np.ndarray,
    length: float,
    body_rgb: tuple[float, float, float],
    fin_rgb: tuple[float, float, float],
    tail_wag: float,
) -> None:
    """Append a tapered low-poly swimming fish with dorsal fin and oscillating tail."""
    fwd = _unit(heading)
    world_up = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    right = _unit(np.cross(fwd, world_up))
    if float(np.linalg.norm(right)) < 0.2:
        right = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    up = _unit(np.cross(right, fwd))

    hl = length * 0.5
    bw = length * 0.16
    bh = length * 0.24
    nose = pos + fwd * hl
    mid_c = pos + fwd * (hl * 0.15)
    top_m = mid_c + up * bh
    bot_m = mid_c - up * (bh * 0.85)
    lft_m = mid_c - right * bw
    rgt_m = mid_c + right * bw
    peduncle = pos - fwd * (hl * 0.72) + right * (tail_wag * bw * 0.45)

    body_v = np.vstack((nose, top_m, rgt_m, bot_m, lft_m, peduncle)).astype(np.float32)
    body_f = np.array(
        [
            [0, 1, 2], [0, 2, 3], [0, 3, 4], [0, 4, 1],
            [5, 2, 1], [5, 3, 2], [5, 4, 3], [5, 1, 4],
        ],
        dtype=np.int32,
    )
    mb.add_triangles(body_v, body_f, body_rgb, double_sided=True)

    # Oscillating caudal tail fin + dorsal fin
    tail_top = pos - fwd * (hl * 1.28) + up * (bh * 0.95) + right * (tail_wag * bw * 1.35)
    tail_bot = pos - fwd * (hl * 1.28) - up * (bh * 0.90) + right * (tail_wag * bw * 1.35)
    dorsal_tip = mid_c - fwd * (hl * 0.28) + up * (bh * 1.55)
    dorsal_back = mid_c - fwd * (hl * 0.42) + up * (bh * 0.45)
    fin_v = np.vstack((peduncle, tail_top, tail_bot, top_m, dorsal_tip, dorsal_back)).astype(np.float32)
    fin_f = np.array([[0, 1, 2], [3, 4, 5]], dtype=np.int32)
    mb.add_triangles(fin_v, fin_f, fin_rgb, double_sided=True)


def _add_soaring_bird(
    mb: MeshBuilder,
    pos: np.ndarray,
    heading: np.ndarray,
    wingspan: float,
    flap: float,
    rgb: tuple[float, float, float],
) -> None:
    """Append a distant low-poly soaring V-wing bird silhouette."""
    fwd = _unit(heading)
    right = _unit(np.cross(fwd, np.array([0.0, 1.0, 0.0], dtype=np.float32)))
    if float(np.linalg.norm(right)) < 0.2:
        right = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    up = _unit(np.cross(right, fwd))
    hw = wingspan * 0.5
    body_len = wingspan * 0.34
    nose = pos + fwd * (body_len * 0.55)
    tail = pos - fwd * (body_len * 0.65)
    tip_l = pos - right * hw - fwd * (body_len * 0.15) + up * (flap * hw * 0.42)
    tip_r = pos + right * hw - fwd * (body_len * 0.15) + up * (flap * hw * 0.42)
    verts = np.vstack((nose, tail, tip_l, tip_r)).astype(np.float32)
    faces = np.array([[0, 1, 2], [0, 3, 1]], dtype=np.int32)
    mb.add_triangles(verts, faces, rgb, double_sided=True)


# Precomputed deterministic savanna grass tuft layout: (gx, gz, blade_count, base_seed)
_SAVANNA_TUFT_LAYOUT: tuple[tuple[float, float, int], ...] = (
    (-7.8, 2.4, 4), (-5.1, 3.0, 4), (-2.4, 2.1, 4), (0.6, 2.7, 4), (3.4, 2.3, 4), (6.4, 2.9, 4),
    (-6.6, 5.4, 4), (-3.8, 5.8, 5), (-0.8, 5.2, 4), (2.2, 5.7, 5), (5.0, 5.3, 4), (7.8, 6.0, 4),
    (-8.2, 8.8, 4), (-4.8, 9.2, 4), (-1.5, 8.6, 4), (1.8, 9.0, 4), (4.6, 8.5, 4), (7.6, 9.4, 4),
    (-5.6, 12.6, 3), (-1.8, 12.2, 3), (2.4, 12.8, 3), (5.8, 12.4, 3),
)


def _build_dynamic_biome_mesh(
    biome_idx: int,
    t_sec: float,
    beat_1x: float,
    beat_2x: float,
    bass_rms: float,
    high_flux: float,
) -> MeshData | None:
    """Build lightweight animated 3D props driven by 1x beat/bass + 2x transient flux."""
    mb = MeshBuilder()
    sway_1x = math.sin(beat_1x * math.pi * 0.5) * (0.28 + 0.45 * bass_rms)
    shimmer_2x = 0.5 + 0.5 * math.sin(beat_2x * math.pi)

    if biome_idx == 0:
        # Misty forest floating sunlit dust/pollen motes
        for i in range(14):
            ang = i * 1.37 + t_sec * 0.18
            px = math.sin(ang) * (2.5 + (i % 4) * 1.4)
            py = 1.0 + (i % 5) * 0.85 + 0.25 * math.sin(t_sec * 0.9 + i)
            pz = 1.5 + (i % 6) * 1.8
            r = 0.06 + 0.04 * high_flux
            mb.add_box((px, py, pz), (r, r, r), (196, 222, 206), emissive=True)
        return mb.compile()

    if biome_idx == 3:
        # Swaying giant kelp fronds (1x bass wave) + rising shimmer bubbles (2x flux)
        kelp_roots = ((-4.2, 4.0), (-2.6, 8.2), (3.8, 5.2), (5.2, 9.5), (-5.8, 10.5), (2.2, 11.2))
        for k_i, (kx, kz) in enumerate(kelp_roots):
            px, py = kx, -0.5
            for seg in range(5):
                ny = py + 1.35
                nx = kx + sway_1x * (0.22 * (seg + 1) ** 1.25) * math.sin(k_i * 1.1 + seg * 0.7)
                mb.add_cylinder((px, py, kz), (nx, ny, kz), 0.14 - seg * 0.015, 0.11 - seg * 0.015, 4, (36, 138 + seg * 12, 94))
                px, py = nx, ny
        for b_i in range(12):
            by = ((t_sec * (0.7 + 0.25 * (b_i % 3)) + b_i * 0.9) % 6.5) + 0.2
            bx = math.sin(b_i * 2.1 + t_sec * 1.4) * 0.8 + (0.0 if b_i < 4 else ((b_i % 5) - 2) * 2.2)
            bz = 6.8 if b_i < 4 else 3.0 + (b_i % 5) * 2.4
            sz = 0.09 + 0.05 * high_flux * shimmer_2x
            mb.add_box((bx, by, bz), (sz, sz, sz), (168, 240, 244), emissive=True)

        # Two small serene schools of low-poly fish cruising through sunbeams & between kelp stalks
        # School 1: 5 sunlit amber-silver reef fish gliding smoothly in a wide curved loop
        s1_t = t_sec * 0.24
        s1_c = np.array(
            [
                4.4 * math.sin(s1_t),
                3.15 + 0.42 * math.sin(s1_t * 1.7 + beat_1x * 0.25),
                6.2 + 2.3 * math.cos(s1_t),
            ],
            dtype=np.float32,
        )
        s1_v = np.array(
            [
                4.4 * 0.24 * math.cos(s1_t),
                0.42 * 0.4 * math.cos(s1_t * 1.7),
                -2.3 * 0.24 * math.sin(s1_t),
            ],
            dtype=np.float32,
        )
        s1_offsets = (
            (0.0, 0.0, 0.0, 0.72),
            (-0.68, 0.28, -0.45, 0.62),
            (0.62, -0.22, -0.58, 0.64),
            (-0.42, -0.34, -1.02, 0.56),
            (0.45, 0.36, -0.95, 0.58),
        )
        for fi, (ox, oy, oz, flen) in enumerate(s1_offsets):
            f_pos = s1_c + np.array(
                [ox + 0.14 * math.sin(t_sec * 1.3 + fi), oy + 0.10 * math.sin(beat_1x * 0.6 + fi * 1.1), oz],
                dtype=np.float32,
            )
            wag = math.sin(t_sec * 6.8 + fi * 1.4 + beat_2x * 0.35) * (0.75 + 0.25 * bass_rms)
            _add_lowpoly_fish(mb, f_pos, s1_v, flen, (214, 198, 128), (236, 224, 166), wag)

        # School 2: 4 silvery-aqua fish drifting deeper in the opposite direction through the kelp
        s2_t = -t_sec * 0.19 + 2.2
        s2_c = np.array(
            [
                4.9 * math.sin(s2_t),
                2.05 + 0.35 * math.cos(s2_t * 1.5 + beat_1x * 0.2),
                9.6 + 2.2 * math.cos(s2_t),
            ],
            dtype=np.float32,
        )
        s2_v = np.array(
            [
                -4.9 * 0.19 * math.cos(s2_t),
                0.14 * math.sin(s2_t * 1.5),
                2.2 * 0.19 * math.sin(s2_t),
            ],
            dtype=np.float32,
        )
        s2_offsets = (
            (0.0, 0.0, 0.0, 0.66),
            (-0.58, 0.24, 0.42, 0.58),
            (0.55, -0.20, 0.52, 0.60),
            (-0.22, -0.32, 0.96, 0.52),
        )
        for fi, (ox, oy, oz, flen) in enumerate(s2_offsets):
            f_pos = s2_c + np.array(
                [ox + 0.12 * math.cos(t_sec * 1.1 + fi), oy + 0.08 * math.sin(beat_1x * 0.5 + fi), oz],
                dtype=np.float32,
            )
            wag = math.sin(t_sec * 6.2 + fi * 1.7 + beat_2x * 0.3) * (0.75 + 0.25 * bass_rms)
            _add_lowpoly_fish(mb, f_pos, s2_v, flen, (144, 224, 232), (196, 242, 244), wag)
        return mb.compile()

    if biome_idx == 4:
        # Volcanic coast rising glowing embers from lava fissure + swirling sparks around portal ember
        for e_i in range(18):
            ey = ((t_sec * (1.1 + 0.3 * (e_i % 4)) + e_i * 0.7) % 7.5) + 0.05
            ex = math.sin(t_sec * 1.3 + e_i * 1.7) * 1.4 + ((e_i % 7) - 3) * 1.4
            ez = 3.8 + (e_i % 6) * 1.6
            sz = 0.075 + 0.065 * (bass_rms * 0.5 + high_flux * 0.5)
            col = (246, 152, 54) if e_i % 2 == 0 else (238, 92, 42)
            mb.add_box((ex, ey, ez), (sz, sz, sz), col, emissive=True)
        # Tight rising/orbiting micro-sparks blending the floating portal ember at (0.0, 2.6, 6.2)
        for s_i in range(10):
            phase = (t_sec * (0.85 + 0.15 * (s_i % 3)) + s_i * 0.63) % 1.0
            ang = s_i * 2.15 + t_sec * 1.8
            rad = 0.55 + phase * 0.75
            sx = math.cos(ang) * rad
            sy = 2.25 + phase * 1.65
            sz_p = 6.2 + math.sin(ang) * rad * 0.7
            ss = (0.085 - 0.045 * phase) * (0.85 + 0.35 * high_flux * shimmer_2x)
            scol = (250, 206, 98) if phase < 0.45 else (244, 128, 44)
            mb.add_box((sx, sy, sz_p), (ss, ss, ss), scol, emissive=True)
        return mb.compile()

    if biome_idx == 5:
        # Bioluminescent rainforest fireflies pulsing with 2x high_flux
        for f_i in range(22):
            ang = t_sec * 0.55 + f_i * 1.45
            fx = math.sin(ang) * (2.0 + (f_i % 5) * 1.4)
            fy = 0.8 + ((f_i * 0.62 + math.sin(t_sec * 1.2 + f_i) * 0.45) % 4.5)
            fz = 2.0 + (f_i % 6) * 2.2
            sz = 0.07 + 0.07 * high_flux * (0.4 + 0.6 * shimmer_2x)
            col = (84, 242, 212) if f_i % 3 != 0 else (238, 228, 102)
            mb.add_box((fx, fy, fz), (sz, sz, sz), col, emissive=True)
        return mb.compile()

    if biome_idx == 6:
        # Highland savanna varied clustered grass tufts + distant soaring sunset birds + warm dust motes
        blade_colors = ((226, 184, 72), (206, 160, 58), (186, 138, 48), (236, 198, 86))
        for t_i, (gx, gz, n_blades) in enumerate(_SAVANNA_TUFT_LAYOUT):
            gy = float(_savanna_height(gx, gz)) - 0.06
            # Spatial wind wave + 1x bass gentle sway with unique tuft phase offset
            wind_wave = math.sin(t_sec * 1.35 + gx * 0.34 + gz * 0.28 + t_i * 0.7)
            for b_i in range(n_blades):
                b_ang = (b_i * 1.62 + t_i * 1.17) % (2.0 * math.pi)
                bh = 0.52 + 0.18 * ((t_i + b_i * 2) % 4) + 0.14 * bass_rms
                splay = 0.22 + 0.09 * ((t_i + b_i) % 3)
                bx = gx + math.cos(b_ang) * 0.14
                bz = gz + math.sin(b_ang) * 0.14
                sway_x = 0.18 + sway_1x * 0.38 + wind_wave * 0.24 + math.cos(b_ang) * splay
                sway_z = math.sin(b_ang) * splay + wind_wave * 0.08
                bw = 0.065
                verts = np.array(
                    [
                        [bx - bw, gy, bz],
                        [bx + bw, gy, bz + 0.02],
                        [bx + sway_x, gy + bh, bz + sway_z],
                    ],
                    dtype=np.float32,
                )
                mb.add_triangles(
                    verts,
                    np.array([[0, 1, 2]], dtype=np.int32),
                    blade_colors[(t_i + b_i) % len(blade_colors)],
                    double_sided=True,
                )

        # Distant low-poly soaring birds gliding slowly across the golden sunset sky
        for bird_i in range(5):
            b_u = ((t_sec * (0.042 + 0.008 * (bird_i % 3)) + bird_i * 0.21) % 1.0)
            bx = -16.5 + b_u * 33.0
            bz = 15.5 + (bird_i % 3) * 2.6 + math.sin(b_u * math.pi * 2.0 + bird_i) * 1.2
            by = 7.4 + (bird_i % 4) * 0.85 + 0.45 * math.sin(t_sec * 0.5 + bird_i * 1.4)
            flap = math.sin(t_sec * 2.4 + bird_i * 1.9) * 0.55 + 0.22
            _add_soaring_bird(
                mb,
                np.array([bx, by, bz], dtype=np.float32),
                np.array([1.0, 0.05 * math.cos(t_sec * 0.5 + bird_i), 0.12 * math.cos(b_u * math.pi * 2.0)], dtype=np.float32),
                wingspan=0.88 + 0.18 * (bird_i % 2),
                flap=flap,
                rgb=(62, 46, 54),
            )

        # Warm drifting golden dust motes catching the sunrise
        for d_i in range(12):
            dx = ((d_i * 2.9 + t_sec * 0.45) % 14.0) - 7.0
            dy = 1.0 + (d_i % 4) * 0.72 + 0.22 * math.sin(t_sec * 0.8 + d_i)
            dz = 2.8 + (d_i % 5) * 2.2
            dsz = 0.05 + 0.035 * high_flux * shimmer_2x
            mb.add_box((dx, dy, dz), (dsz, dsz, dsz), (248, 214, 128), emissive=True)
        return mb.compile()

    if biome_idx == 7:
        # Pacific coast layered wave-crest foam lines + calm moonlight water reflection ripples
        for w_i in range(5):
            # Gentle rolling shoreward wave-crest foam ribbons reflecting silver moonlight
            drift = (t_sec * 0.22 + w_i * 0.37) % 1.0
            wz = 16.4 - drift * 5.2
            wx = math.sin(t_sec * 0.35 + w_i * 1.6) * 1.6
            ww = 4.6 + 1.8 * math.sin(w_i * 1.3 + beat_1x * 0.35)
            # Tapered thin silver-blue foam ribbon
            foam_pts = np.array(
                [
                    [wx - ww * 0.5, wz - 0.06],
                    [wx, wz - 0.14],
                    [wx + ww * 0.5, wz - 0.05],
                    [wx + ww * 0.46, wz + 0.08],
                    [wx, wz + 0.02],
                    [wx - ww * 0.46, wz + 0.08],
                ],
                dtype=np.float32,
            )
            fade_c = 1.0 - 0.45 * abs(drift - 0.5) * 2.0
            f_rgb = (
                _clamp(112.0 * fade_c + 44.0, 60.0, 210.0),
                _clamp(138.0 * fade_c + 52.0, 78.0, 224.0),
                _clamp(172.0 * fade_c + 56.0, 108.0, 238.0),
            )
            mb.add_polygon_prism(foam_pts, -0.44, -0.37, f_rgb, f_rgb, emissive=True, bias=-0.18)

        for r_i in range(14):
            rz = 11.6 + r_i * 1.08
            rx = math.sin(t_sec * 0.85 + r_i * 1.45) * (0.45 + 0.32 * bass_rms)
            rw = (0.55 + 0.38 * math.sin(beat_1x * math.pi + r_i)) * (1.0 + 0.04 * r_i)
            col_r = (206, 222, 242) if (r_i % 3 != 0) else (164, 188, 220)
            mb.add_box((rx, -0.34, rz), (rw, 0.035, 0.15), col_r, emissive=True, bias=-0.24)
        return mb.compile()

    # Biomes 1 & 2: desert sand/quartz glints or alpine snow crystals
    col_p = (242, 206, 146) if biome_idx == 1 else (228, 240, 250)
    for p_i in range(14):
        px = ((p_i % 7) - 3) * 2.4 + math.sin(t_sec * 0.8 + p_i) * 0.8
        py = 0.8 + ((p_i * 0.7 - t_sec * (0.45 if biome_idx == 2 else -0.15)) % 4.8)
        pz = 2.5 + (p_i % 5) * 2.4
        sz = 0.07 + 0.04 * high_flux
        mb.add_box((px, py, pz), (sz, sz, sz), col_p, emissive=True)
    return mb.compile()


# ---------------------------------------------------------------------------
# Camera Choreography & Portal Transition Evaluator
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CameraState:
    """Resolved 3D camera position, look-at target, active biome & portal wipe parameters."""

    biome_idx: int
    cam_pos: np.ndarray
    look_at: np.ndarray
    fov_deg: float
    wipe_alpha: float         # [0..1] portal silhouette wipe coverage
    wipe_style: str
    wipe_rgb: tuple[int, int, int]
    wipe_ring_rgb: tuple[int, int, int]
    outro_fade: float         # [0..1] final fade-to-black at 9:00.0


def compute_camera_and_portal(
    t_sec: float,
    sections: tuple[BiomeSectionSpan, ...],
    biomes: tuple[BiomeScene, ...],
    beat_1x: float,
    bass_rms: float,
    duration_sec: float,
) -> CameraState:
    """Evaluate exact active biome, zoom-through portal transition, 2.5s exit hold & scenic cuts."""
    # Find active section
    b_idx = len(sections) - 1
    for sec in sections:
        if t_sec < sec.end_sec:
            b_idx = sec.index
            break

    sec = sections[b_idx]
    biome = biomes[b_idx]
    t_in_sec = max(0.0, t_sec - sec.start_sec)
    t_to_end = max(0.0, sec.end_sec - t_sec)

    # Subtle 1x beat/bass breathing on camera
    breath_y = 0.08 * math.sin(beat_1x * math.pi * 0.5) * (0.4 + 0.6 * bass_rms)
    fov_deg = 62.0

    # Check portal wipe overlap with previous boundary (exiting portal) or next boundary (entering portal)
    wipe_alpha = 0.0
    wipe_style = biome.wipe_style
    wipe_rgb = biome.wipe_rgb
    wipe_ring_rgb = biome.wipe_ring_rgb

    if b_idx > 0 and t_in_sec < PORTAL_EXIT_HOLD_SEC:
        # Pulling out from matching entry feature of current biome & holding ~2.5s
        prev_biome = biomes[b_idx - 1]
        u_exit = _smoothstep(0.0, PORTAL_EXIT_HOLD_SEC, t_in_sec)
        cam_pos = (biome.exit_start_pos * (1.0 - u_exit) + biome.exit_hold_pos * u_exit).astype(np.float32)
        look_at = biome.exit_look.copy()
        fov_deg = _lerp(76.0, 62.0, u_exit)
        if t_in_sec < PORTAL_WIPE_HALF_SEC:
            wipe_alpha = 1.0 - _smoothstep(0.0, PORTAL_WIPE_HALF_SEC, t_in_sec)
            wipe_style = prev_biome.wipe_style
            wipe_rgb = prev_biome.wipe_rgb
            wipe_ring_rgb = prev_biome.wipe_ring_rgb
    elif b_idx < len(biomes) - 1 and t_to_end < PORTAL_ZOOM_IN_SEC:
        # Zooming straight into foreground portal object of current biome
        u_zoom = _smoothstep(0.0, PORTAL_ZOOM_IN_SEC, PORTAL_ZOOM_IN_SEC - t_to_end)
        cam_pos = (
            biome.portal_approach_pos * (1.0 - u_zoom)
            + biome.portal_target_pos * u_zoom
        ).astype(np.float32)
        look_at = biome.portal_target_pos.copy()
        fov_deg = _lerp(62.0, 44.0, u_zoom)
        if t_to_end < PORTAL_WIPE_HALF_SEC:
            wipe_alpha = _smoothstep(0.0, PORTAL_WIPE_HALF_SEC, PORTAL_WIPE_HALF_SEC - t_to_end)
    else:
        # Cut cleanly between 3 slow panning/orbiting scenic camera angles synced to biome elapsed time
        n_angles = len(biome.cam_angles)
        cut_period = 14.0
        angle_i = int(t_in_sec // cut_period) % n_angles
        local_u = (t_in_sec % cut_period) / cut_period
        base_pos, base_look = biome.cam_angles[angle_i]
        orbit_pan = math.sin((local_u - 0.5) * math.pi) * 1.45
        orbit_z = (local_u - 0.5) * 1.1
        cam_pos = (base_pos + np.array([orbit_pan, breath_y, orbit_z], dtype=np.float32)).astype(np.float32)
        look_at = (base_look + np.array([orbit_pan * 0.25, 0.0, 0.0], dtype=np.float32)).astype(np.float32)

    # Gentle fade-to-black over final 4.5 seconds at 9:00.0
    outro_fade = 0.0
    if duration_sec - t_sec < 4.5:
        outro_fade = _smoothstep(0.0, 4.5, 4.5 - max(0.0, duration_sec - t_sec))

    return CameraState(
        biome_idx=b_idx,
        cam_pos=cam_pos,
        look_at=look_at,
        fov_deg=fov_deg,
        wipe_alpha=float(_clamp(wipe_alpha, 0.0, 1.0)),
        wipe_style=wipe_style,
        wipe_rgb=wipe_rgb,
        wipe_ring_rgb=wipe_ring_rgb,
        outro_fade=float(_clamp(outro_fade, 0.0, 1.0)),
    )


# ---------------------------------------------------------------------------
# Flat-Shaded 480x360 Native 3D Renderer -> Scaled Live / Export Canvas
# ---------------------------------------------------------------------------


class MeridianOdysseyRenderer:
    """Fast 480x360 flat-shaded 3D software renderer with Bayer sky & portal wipes."""

    def __init__(
        self,
        pygame_mod: Any,
        audio: MeridianAudioData,
        *,
        width: int = EXPORT_W,
        height: int = EXPORT_H,
        native_w: int = NATIVE_W,
        native_h: int = NATIVE_H,
    ) -> None:
        self.pg = pygame_mod
        self.audio = audio
        self.width = int(width)
        self.height = int(height)
        self.native_w = int(native_w)
        self.native_h = int(native_h)

        self.biomes: tuple[BiomeScene, ...] = build_all_biomes()
        self._bayer = build_bayer_dither_map(self.native_h, self.native_w)
        self._sky_surfaces: list[Any] = [self._bake_sky(b) for b in self.biomes]
        self._native_surf = self.pg.Surface((self.native_w, self.native_h))
        self._fx_surf = self.pg.Surface((self.native_w, self.native_h), self.pg.SRCALPHA)
        self._out_surf = (
            self._native_surf
            if (self.width == self.native_w and self.height == self.native_h)
            else self.pg.Surface((self.width, self.height))
        )
        # Precomputed deterministic upper-sky starfield for Biome 7 (Pacific Coast Return)
        star_rng = np.random.default_rng(20888)
        self._night_stars: tuple[tuple[int, int, float, float, int], ...] = tuple(
            (
                int(star_rng.integers(8, max(9, self.native_w - 8))),
                int(star_rng.integers(6, max(7, int(self.native_h * 0.44)))),
                float(star_rng.uniform(0.0, 2.0 * math.pi)),
                float(star_rng.uniform(0.9, 2.4)),
                1 if float(star_rng.random()) > 0.22 else 2,
            )
            for _ in range(38)
        )
        self.last_triangle_count: int = 0
        self.last_biome_id: str = self.biomes[0].biome_id

    def _bake_sky(self, biome: BiomeScene) -> Any:
        """Pre-render a 4x4 Bayer-dithered sky gradient surface at native resolution."""
        y_frac = np.linspace(0.0, 1.0, self.native_h, dtype=np.float32)[:, None, None]
        top = np.array(biome.sky_top, dtype=np.float32)[None, None, :]
        hor = np.array(biome.sky_horizon, dtype=np.float32)[None, None, :]
        # Smooth sky -> horizon curve
        grad = top * (1.0 - y_frac ** 0.78) + hor * (y_frac ** 0.78)
        dithered = np.clip(grad + self._bayer[:, :, None], 0.0, 236.0).astype(np.uint8)
        # Pygame surfarray expects (W, H, 3)
        surf = self.pg.surfarray.make_surface(np.transpose(dithered, (1, 0, 2)))
        return surf

    def _project_and_draw_mesh(
        self,
        mesh: MeshData,
        biome: BiomeScene,
        cam_pos: np.ndarray,
        right: np.ndarray,
        up: np.ndarray,
        fwd: np.ndarray,
        focal: float,
        bass_rms: float,
    ) -> int:
        """Vectorized NumPy camera transform, flat shading, fog & Painter's polygon draw."""
        if mesh.tri_count == 0:
            return 0
        rel = mesh.verts - cam_pos[None, :]
        cx = rel @ right
        cy = rel @ up
        cz = rel @ fwd

        f = mesh.faces
        z0 = cz[f[:, 0]]
        z1 = cz[f[:, 1]]
        z2 = cz[f[:, 2]]
        # Near-plane clip
        keep = (z0 > 0.25) & (z1 > 0.25) & (z2 > 0.25)
        if not np.any(keep):
            return 0

        f_k = f[keep]
        norms = mesh.normals[keep]
        cols = mesh.rgb[keep]
        emis = mesh.emissive[keep]
        ds = mesh.double_sided[keep]
        biases = mesh.bias[keep]

        # Backface cull for single-sided solids
        v0_w = mesh.verts[f_k[:, 0]]
        to_cam = cam_pos[None, :] - v0_w
        front = (np.sum(norms * to_cam, axis=1) > -0.05) | ds
        if not np.any(front):
            return 0

        f_k = f_k[front]
        norms = norms[front]
        cols = cols[front]
        emis = emis[front]
        biases = biases[front]

        tx = cx[f_k]
        ty = cy[f_k]
        tz = cz[f_k]
        inv_z = focal / np.maximum(0.25, tz)
        sx = self.native_w * 0.5 + tx * inv_z
        sy = self.native_h * 0.5 - ty * inv_z

        # Screen-bounds frustum cull
        in_view = (
            (np.max(sx, axis=1) >= -4.0)
            & (np.min(sx, axis=1) <= self.native_w + 4.0)
            & (np.max(sy, axis=1) >= -4.0)
            & (np.min(sy, axis=1) <= self.native_h + 4.0)
        )
        if not np.any(in_view):
            return 0

        sx = sx[in_view]
        sy = sy[in_view]
        tz = tz[in_view]
        norms = norms[in_view]
        cols = cols[in_view]
        emis = emis[in_view]
        biases = biases[in_view]

        # Flat directional + hemisphere lighting with gentle 1x bass warmth lift
        ndotl = np.clip(norms @ biome.sun_dir, 0.0, 1.0)
        hemi = 0.5 * (norms[:, 1] + 1.0)
        light_acc = (
            biome.ambient_color[None, :] * (0.68 + 0.32 * hemi)[:, None]
            + biome.sun_color[None, :] * ((0.76 + 0.12 * bass_rms) * ndotl)[:, None]
        )
        lit = np.where(emis[:, None], cols * (0.94 + 0.14 * bass_rms), cols * light_acc)

        depths = tz.mean(axis=1)
        fog_f = np.clip((depths - biome.fog_start) / biome.fog_span, 0.0, 0.72)[:, None]
        fog_f = np.where(emis[:, None], fog_f * 0.18, fog_f)
        fog_arr = np.array(biome.fog_rgb, dtype=np.float32)[None, :]
        final_rgb = np.clip(lit * (1.0 - fog_f) + fog_arr * fog_f, 0.0, 240.0).astype(np.uint8)

        order = np.argsort(-(depths + biases))
        sx_i = np.rint(sx[order]).astype(np.int32)
        sy_i = np.rint(sy[order]).astype(np.int32)
        pts_list = np.stack((sx_i, sy_i), axis=2).tolist()
        col_list = final_rgb[order].tolist()

        draw_poly = self.pg.draw.polygon
        surf = self._native_surf
        for col_t, tri_pts in zip(col_list, pts_list):
            draw_poly(surf, col_t, tri_pts)
        return len(col_list)

    def _project_point(
        self,
        world_pt: tuple[float, float, float],
        cam_pos: np.ndarray,
        right: np.ndarray,
        up: np.ndarray,
        fwd: np.ndarray,
        focal: float,
    ) -> tuple[float, float, float] | None:
        """Project a single 3D world coordinate to native (sx, sy, depth) if in front of camera."""
        rel = np.array(world_pt, dtype=np.float32) - cam_pos
        cz = float(np.dot(rel, fwd))
        if cz <= 0.35:
            return None
        cx = float(np.dot(rel, right))
        cy = float(np.dot(rel, up))
        inv_z = focal / cz
        return (self.native_w * 0.5 + cx * inv_z, self.native_h * 0.5 - cy * inv_z, cz)

    def _draw_sky_atmosphere(
        self,
        biome_idx: int,
        t_sec: float,
        beat_2x: float,
        bass_rms: float,
        high_flux: float,
        cam_pos: np.ndarray,
        right: np.ndarray,
        up: np.ndarray,
        fwd: np.ndarray,
        focal: float,
    ) -> None:
        """Draw sky-layer atmospheric details behind 3D silhouettes (sun/moon halos, clouds, stars)."""
        surf = self._native_surf
        w, h = self.native_w, self.native_h

        if biome_idx == 6:
            # Highland Savanna: warm high wispy sunset clouds + concentric golden sun glow rings
            fx = self._fx_surf
            fx.fill((0, 0, 0, 0))
            for ci in range(4):
                drift = ((t_sec * (2.6 + 0.6 * ci) + ci * 124.0) % (w + 180.0)) - 90.0
                cy = int(h * (0.14 + 0.065 * ci) + math.sin(t_sec * 0.25 + ci) * 3.0)
                cw = int(96 + 38 * (ci % 2))
                ch = int(10 + 4 * (ci % 3))
                self.pg.draw.ellipse(fx, (238, 168, 108, 22), (int(drift) - cw // 2, cy - ch // 2, cw, ch))
                self.pg.draw.ellipse(
                    fx, (246, 194, 128, 18), (int(drift) - cw // 3, cy - ch // 2 - 2, int(cw * 0.68), max(4, ch - 2))
                )
            proj_sun = self._project_point((0.0, 4.2, 21.5), cam_pos, right, up, fwd, focal)
            if proj_sun is not None:
                sx, sy, depth = proj_sun
                base_r = max(14.0, (3.05 * focal) / max(1.0, depth))
                pulse = 1.0 + 0.05 * bass_rms
                for mult, alpha, col in (
                    (2.35, 16, (244, 178, 86)),
                    (1.75, 24, (248, 198, 102)),
                    (1.32, 34, (250, 218, 126)),
                ):
                    self.pg.draw.circle(fx, (*col, alpha), (int(sx), int(sy)), int(base_r * mult * pulse))
            surf.blit(fx, (0, 0))

        elif biome_idx == 7:
            # Pacific Coast Return: sparse twinkling stars, faint horizon mist & soft moonlight halo
            fx = self._fx_surf
            fx.fill((0, 0, 0, 0))
            shimmer = 0.5 + 0.5 * math.sin(beat_2x * math.pi)
            for sx, sy, phase, freq, rad in self._night_stars:
                tw = 0.45 + 0.55 * (0.5 + 0.5 * math.sin(t_sec * freq + phase))
                alpha = int(_clamp((75.0 + 115.0 * tw + 24.0 * high_flux * shimmer), 45.0, 215.0))
                if rad == 1:
                    fx.set_at((sx, sy), (214, 226, 244, alpha))
                else:
                    self.pg.draw.circle(fx, (224, 234, 248, alpha), (sx, sy), 1)
            # Soft concentric moonlight halo ring behind the smooth silver moon disc
            proj_moon = self._project_point((0.0, 7.6, 24.0), cam_pos, right, up, fwd, focal)
            if proj_moon is not None:
                mx, my, depth = proj_moon
                base_r = max(10.0, (2.15 * focal) / max(1.0, depth))
                pulse = 1.0 + 0.04 * bass_rms
                for mult, alpha in ((2.45, 14), (1.80, 22), (1.32, 30)):
                    self.pg.draw.circle(fx, (186, 208, 238, alpha), (int(mx), int(my)), int(base_r * mult * pulse))
                self.pg.draw.circle(
                    fx, (198, 218, 242, 26), (int(mx), int(my)), int(base_r * 1.55 * pulse), 1
                )
            # Faint low horizon mist band softening the night ocean/sky seam
            mist_y = int(h * 0.50)
            for band, bh, alpha in ((0, 34, 16), (8, 22, 18), (15, 12, 14)):
                self.pg.draw.rect(fx, (88, 114, 148, alpha), (0, mist_y + band, w, bh))
            surf.blit(fx, (0, 0))

    def _draw_biome_atmosphere(
        self,
        biome_idx: int,
        t_sec: float,
        bass_rms: float,
        high_flux: float,
        cam_pos: np.ndarray,
        right: np.ndarray,
        up: np.ndarray,
        fwd: np.ndarray,
        focal: float,
    ) -> None:
        """Draw biome-specific foreground volumetric overlays (sunbeams, feathered steam, glow)."""
        surf = self._native_surf
        w, h = self.native_w, self.native_h
        if biome_idx == 3:
            # Turquoise underwater sunbeams slicing down from surface
            beam = self._fx_surf
            beam.fill((0, 0, 0, 0))
            for i in range(4):
                x0 = int(w * (0.16 + 0.22 * i) + math.sin(t_sec * 0.6 + i) * 18)
                bw = int(34 + 14 * bass_rms)
                alpha = int(28 + 20 * high_flux)
                self.pg.draw.polygon(
                    beam,
                    (118, 232, 236, alpha),
                    [(x0, 0), (x0 + bw, 0), (x0 + bw + 48, h), (x0 + 26, h)],
                )
            surf.blit(beam, (0, 0))
        elif biome_idx == 4:
            # Soft multi-layered fumarole steam wisps + warm portal ember glow blending into sparks
            veil = self._fx_surf
            veil.fill((0, 0, 0, 0))
            for i in range(4):
                cx = int(w * (0.20 + 0.20 * i) + math.sin(t_sec * 0.72 + i * 1.3) * 18)
                cy = int(h * 0.74 - ((t_sec * (18 + 4 * (i % 2)) + i * 28) % 98))
                rad = int(38 + 14 * bass_rms)
                for mult, alpha in ((1.35, 9), (1.0, 12), (0.62, 13)):
                    self.pg.draw.circle(veil, (182, 118, 104, alpha), (cx, cy), int(rad * mult))
            # Soft warm amber halo centered on the floating portal ember at (0.0, 2.6, 6.2)
            proj_ember = self._project_point((0.0, 2.6, 6.2), cam_pos, right, up, fwd, focal)
            if proj_ember is not None:
                ex, ey, depth = proj_ember
                er = max(8.0, (0.58 * focal) / max(0.8, depth))
                flicker = 1.0 + 0.14 * high_flux + 0.08 * bass_rms
                for mult, alpha, col in (
                    (3.1, 16, (228, 92, 34)),
                    (2.1, 26, (242, 134, 46)),
                    (1.35, 36, (250, 186, 74)),
                ):
                    self.pg.draw.circle(veil, (*col, alpha), (int(ex), int(ey)), int(er * mult * flicker))
            surf.blit(veil, (0, 0))
        elif biome_idx == 7:
            # Faint drifting low coastal shoreline mist
            veil = self._fx_surf
            veil.fill((0, 0, 0, 0))
            for i in range(3):
                mx = int(((t_sec * (6.5 + i * 2.0) + i * 170.0) % (w + 180.0)) - 90.0)
                my = int(h * (0.57 + 0.03 * i))
                self.pg.draw.ellipse(veil, (96, 124, 158, 14), (mx - 95, my - 12, 190, 24))
            surf.blit(veil, (0, 0))

    def _draw_portal_wipe(self, cam: CameraState) -> None:
        """Render the organic silhouette/iris portal wipe as camera clips through the portal object."""
        alpha = cam.wipe_alpha
        if alpha <= 0.005:
            return
        w, h = self.native_w, self.native_h
        cx, cy = w // 2, h // 2
        overlay = self._fx_surf
        overlay.fill((0, 0, 0, 0))
        fill_a = int(_clamp(alpha * 255.0, 0.0, 255.0))
        r_rgb = cam.wipe_rgb
        ring_rgb = cam.wipe_ring_rgb

        # Outer closing silhouette frame leaving a shrinking center aperture matching portal shape
        open_frac = max(0.0, 1.0 - alpha * 1.15)
        if open_frac <= 0.02:
            overlay.fill((*r_rgb, fill_a))
        else:
            overlay.fill((*r_rgb, int(_clamp(alpha * 245.0, 0.0, 245.0))))
            if cam.wipe_style == "fissure":
                # Narrow vertical cedar bark fissure opening
                rx = max(4, int(w * 0.24 * open_frac))
                ry = max(8, int(h * 0.56 * open_frac))
                pts = [(cx, cy - ry), (cx + rx, cy), (cx, cy + ry), (cx - rx, cy)]
                self.pg.draw.polygon(overlay, (*ring_rgb, int(180 * alpha)), pts, 4)
            elif cam.wipe_style == "facet":
                # Hexagonal crystalline quartz/obsidian facet aperture
                rad = int(min(w, h) * 0.52 * open_frac)
                pts = [
                    (cx + int(rad * math.cos(k * math.pi / 3.0)), cy + int(rad * math.sin(k * math.pi / 3.0)))
                    for k in range(6)
                ]
                self.pg.draw.polygon(overlay, (*ring_rgb, int(210 * alpha)), pts, 4)
            elif cam.wipe_style == "crack":
                # Jagged diagonal meltwater ice lens crack
                rw = int(w * 0.55 * open_frac)
                rh = int(h * 0.26 * open_frac)
                pts = [(cx - rw, cy - rh // 2), (cx, cy - rh), (cx + rw, cy + rh // 2), (cx, cy + rh)]
                self.pg.draw.polygon(overlay, (*ring_rgb, int(200 * alpha)), pts, 4)
            else:
                # Shimmering bubble / glowing ember / golden droplet / solar horizon ring
                rad = max(4, int(min(w, h) * 0.54 * open_frac))
                self.pg.draw.circle(overlay, (*ring_rgb, int(210 * alpha)), (cx, cy), rad, 5)
        self._native_surf.blit(overlay, (0, 0))

    def render_frame(self, frame_idx: int) -> Any:
        """Render frame ``frame_idx`` at 480x360 native and scale to target output surface."""
        idx = int(_clamp(frame_idx, 0, self.audio.total_frames - 1))
        t_sec = idx / float(self.audio.fps)
        b1 = float(self.audio.beat_1x[idx])
        b2 = float(self.audio.beat_2x[idx])
        bass = float(self.audio.bass_rms[idx])
        hflux = float(self.audio.high_flux[idx])

        cam = compute_camera_and_portal(
            t_sec, self.audio.sections, self.biomes, b1, bass, self.audio.duration_sec
        )
        biome = self.biomes[cam.biome_idx]
        self.last_biome_id = biome.biome_id

        # 1) Blit pre-baked 4x4 Bayer-dithered sky gradient
        self._native_surf.blit(self._sky_surfaces[cam.biome_idx], (0, 0))

        # 2) Build camera basis
        fwd = _unit(cam.look_at - cam.cam_pos)
        world_up = np.array([0.0, 1.0, 0.0], dtype=np.float32)
        if abs(float(np.dot(fwd, world_up))) > 0.96:
            world_up = np.array([0.0, 0.0, 1.0], dtype=np.float32)
        right = _unit(np.cross(fwd, world_up))
        up = _unit(np.cross(right, fwd))
        focal = (0.5 * self.native_h) / math.tan(math.radians(cam.fov_deg * 0.5))

        # 2.5) Sky-layer atmospheric details (stars, clouds, sun/moon halos behind 3D silhouettes)
        self._draw_sky_atmosphere(
            cam.biome_idx, t_sec, b2, bass, hflux, cam.cam_pos, right, up, fwd, focal
        )

        # 3) Render pre-compiled static biome + dynamic audio-reactive props
        tri_count = self._project_and_draw_mesh(
            biome.static_mesh, biome, cam.cam_pos, right, up, fwd, focal, bass
        )
        dyn_mesh = _build_dynamic_biome_mesh(cam.biome_idx, t_sec, b1, b2, bass, hflux)
        if dyn_mesh is not None:
            tri_count += self._project_and_draw_mesh(
                dyn_mesh, biome, cam.cam_pos, right, up, fwd, focal, bass
            )
        self.last_triangle_count = tri_count

        # 4) Biome volumetric atmosphere + foreground-object portal wipe + outro fade
        self._draw_biome_atmosphere(
            cam.biome_idx, t_sec, bass, hflux, cam.cam_pos, right, up, fwd, focal
        )
        self._draw_portal_wipe(cam)

        if cam.outro_fade > 0.005:
            fade_s = self.pg.Surface((self.native_w, self.native_h), self.pg.SRCALPHA)
            fade_s.fill((6, 8, 14, int(_clamp(cam.outro_fade * 255.0, 0.0, 255.0))))
            self._native_surf.blit(fade_s, (0, 0))

        if self._out_surf is self._native_surf:
            return self._native_surf
        self.pg.transform.scale(self._native_surf, (self.width, self.height), self._out_surf)
        return self._out_surf


# ---------------------------------------------------------------------------
# Pipeline Loader, Live Preview & Deterministic Offline MP4 Export
# ---------------------------------------------------------------------------


def _load_pipeline(
    pygame_mod: Any,
    track_name: str,
    width: int,
    height: int,
    fps: int,
    keep_stereo: bool = True,
) -> tuple[MeridianOdysseyRenderer, np.ndarray | None, int, Path]:
    """Load master.ogg, arrangement_map.json & available stems; build 3D portal renderer."""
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

    dur_sec = max(0.1, mono.shape[0] / float(sr))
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

    audio_data = extract_meridian_audio_data(mono, sr, amap, fps=fps, stem_curves=stem_curves)
    del mono
    renderer = MeridianOdysseyRenderer(pygame_mod, audio_data, width=width, height=height)
    return renderer, stereo, sr, audio_path


def run_visualizer(
    track_name: str = DEFAULT_TRACK_NAME,
    width: int = PREVIEW_W,
    height: int = PREVIEW_H,
    fps: int = PREVIEW_FPS,
) -> int:
    """Launch interactive 960x720 live Nature-Portal 3D preview synced to master.ogg."""
    # pylint: disable=import-outside-toplevel
    import pygame

    from player import Deck

    try:
        pygame.mixer.pre_init(SAMPLE_RATE, -16, 2, 1024)
        pygame.init()
        renderer, stereo, sr, _ = _load_pipeline(
            pygame, track_name, width=width, height=height, fps=fps, keep_stereo=True
        )
    except FileNotFoundError as exc:
        print(exc)
        return 1

    screen = pygame.display.set_mode((width, height))
    pygame.display.set_caption(f"{renderer.audio.title_display} — Nature-Portal 3D")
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
                    deck.seek_seconds(max(0.0, deck.current_sample() / float(sr) - 10.0))
                elif event.key == pygame.K_RIGHT:
                    deck.seek_seconds(
                        min(renderer.audio.duration_sec - 0.1, deck.current_sample() / float(sr) + 10.0)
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


def export_video(
    track_name: str = DEFAULT_TRACK_NAME,
    output_path: Path | None = None,
    max_duration: float | None = None,
    width: int = EXPORT_W,
    height: int = EXPORT_H,
    fps: int = EXPORT_FPS,
) -> int:
    """Deterministically export 1280x960 @ 30 FPS H.264 MP4 muxed directly with master.ogg."""
    if shutil.which("ffmpeg") is None:
        print("Error: ffmpeg is not installed or not found on PATH.")
        return 1

    if "DISPLAY" not in os.environ and "SDL_VIDEODRIVER" not in os.environ:
        os.environ["SDL_VIDEODRIVER"] = "dummy"
    os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

    # pylint: disable=import-outside-toplevel
    import pygame

    pygame.init()
    try:
        renderer, _, _, audio_path = _load_pipeline(
            pygame, track_name, width=width, height=height, fps=fps, keep_stereo=False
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
        f"Exporting {mp4_path} ({NATIVE_W}x{NATIVE_H} -> {width}x{height} @ {fps} FPS, "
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
                if frame_idx % 120 == 0 or frame_idx == total_frames - 1:
                    done = frame_idx + 1
                    pct = 100.0 * done / float(total_frames)
                    elapsed = max(0.001, time.monotonic() - t_start)
                    fps_rate = done / elapsed
                    eta = (total_frames - done) / max(0.1, fps_rate)
                    sys.stdout.write(
                        f"\r  [{pct:5.1f}%] {done:5d}/{total_frames}  {fps_rate:5.1f} fps  "
                        f"biome={renderer.last_biome_id:<20s} tris={renderer.last_triangle_count:4d}  "
                        f"ETA {int(eta):3d}s "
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
        description="Nature-Portal 3D visualizer & MP4 exporter for Meridian Odyssey (9:00)."
    )
    parser.add_argument("--track", default=DEFAULT_TRACK_NAME, help=f"Track name (default: {DEFAULT_TRACK_NAME})")
    parser.add_argument("--fps", type=int, default=None, help="Target FPS (default: 30).")
    parser.add_argument("--width", type=int, default=None, help="Output width.")
    parser.add_argument("--height", type=int, default=None, help="Output height.")
    parser.add_argument("--preview", action="store_true", help="Launch interactive 960x720 preview window.")
    parser.add_argument(
        "--export-video",
        "--render-video",
        dest="export_video",
        action="store_true",
        help="Export deterministic 1280x960 @ 30 FPS H.264 MP4 via ffmpeg.",
    )
    parser.add_argument("--output", type=Path, default=None, help="Optional MP4 output path.")
    parser.add_argument(
        "--duration",
        "--max-duration",
        dest="duration",
        type=float,
        default=None,
        help="Optional duration cap in seconds.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for visualizer_meridian_odyssey.py."""
    args = _parse_args(argv)
    do_export = bool(args.export_video or (args.output is not None and not args.preview))
    if do_export:
        w = args.width if args.width is not None else EXPORT_W
        h = args.height if args.height is not None else EXPORT_H
        fps = args.fps if args.fps is not None else EXPORT_FPS
        return export_video(
            track_name=args.track,
            output_path=args.output,
            max_duration=args.duration,
            width=w,
            height=h,
            fps=fps,
        )
    w = args.width if args.width is not None else PREVIEW_W
    h = args.height if args.height is not None else PREVIEW_H
    fps = args.fps if args.fps is not None else PREVIEW_FPS
    return run_visualizer(track_name=args.track, width=w, height=h, fps=fps)


__all__ = [
    "BIOME_NAMES",
    "BiomeScene",
    "BiomeSectionSpan",
    "CameraState",
    "DEFAULT_DURATION_SEC",
    "DEFAULT_TRACK_NAME",
    "EXPORT_FPS",
    "EXPORT_H",
    "EXPORT_W",
    "MeridianAudioData",
    "MeridianOdysseyRenderer",
    "MeshBuilder",
    "MeshData",
    "NATIVE_H",
    "NATIVE_W",
    "PORTAL_EXIT_HOLD_SEC",
    "PORTAL_WIPE_HALF_SEC",
    "PORTAL_ZOOM_IN_SEC",
    "PREVIEW_FPS",
    "PREVIEW_H",
    "PREVIEW_W",
    "STEM_FILES",
    "build_all_biomes",
    "build_bayer_dither_map",
    "compute_camera_and_portal",
    "export_video",
    "extract_meridian_audio_data",
    "main",
    "run_visualizer",
]


if __name__ == "__main__":
    sys.exit(main())
