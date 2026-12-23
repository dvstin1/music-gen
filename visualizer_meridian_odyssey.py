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
PORTAL_WIPE_HALF_SEC: float = 0.72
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


def _subdivide_icosa_unit(subdivisions: int) -> tuple[np.ndarray, np.ndarray]:
    """Return outward-wound unit icosphere (verts, faces) subdivided ``subdivisions`` times."""
    phi = (1.0 + math.sqrt(5.0)) * 0.5
    verts_l: list[np.ndarray] = [
        np.array(p, dtype=np.float32)
        for p in (
            (-1, phi, 0), (1, phi, 0), (-1, -phi, 0), (1, -phi, 0),
            (0, -1, phi), (0, 1, phi), (0, -1, -phi), (0, 1, -phi),
            (phi, 0, -1), (phi, 0, 1), (-phi, 0, -1), (-phi, 0, 1),
        )
    ]
    verts_l = [v / max(1e-7, float(np.linalg.norm(v))) for v in verts_l]
    faces_l: list[tuple[int, int, int]] = [
        (0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11),
        (1, 5, 9), (5, 11, 4), (11, 10, 2), (10, 7, 6), (7, 1, 8),
        (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8), (3, 8, 9),
        (4, 9, 5), (2, 4, 11), (6, 2, 10), (8, 6, 7), (9, 8, 1),
    ]
    for _ in range(max(0, subdivisions)):
        mid_cache: dict[tuple[int, int], int] = {}
        new_faces: list[tuple[int, int, int]] = []
        for a_i, b_i, c_i in faces_l:
            mids: list[int] = []
            for p_i, q_i in ((a_i, b_i), (b_i, c_i), (c_i, a_i)):
                key = (p_i, q_i) if p_i < q_i else (q_i, p_i)
                idx_m = mid_cache.get(key)
                if idx_m is None:
                    mv = verts_l[p_i] + verts_l[q_i]
                    mv = (mv / max(1e-7, float(np.linalg.norm(mv)))).astype(np.float32)
                    idx_m = len(verts_l)
                    verts_l.append(mv)
                    mid_cache[key] = idx_m
                mids.append(idx_m)
            ab, bc, ca = mids[0], mids[1], mids[2]
            new_faces.extend(((a_i, ab, ca), (b_i, bc, ab), (c_i, ca, bc), (ab, bc, ca)))
        faces_l = new_faces

    unit_v = np.vstack(verts_l).astype(np.float32)
    faces_arr = np.array(faces_l, dtype=np.int32)
    v0 = unit_v[faces_arr[:, 0]]
    v1 = unit_v[faces_arr[:, 1]]
    v2 = unit_v[faces_arr[:, 2]]
    flip_mask = np.sum(np.cross(v1 - v0, v2 - v0) * ((v0 + v1 + v2) / 3.0), axis=1) < 0.0
    if np.any(flip_mask):
        faces_arr[flip_mask] = faces_arr[flip_mask][:, [0, 2, 1]]
    return unit_v, faces_arr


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

    def add_tube(
        self,
        points: np.ndarray | list[tuple[float, float, float]],
        radii: np.ndarray | list[float],
        sides: int,
        rgb: tuple[float, float, float] | list[tuple[float, float, float]],
        *,
        cap_top: bool = True,
        cap_bottom: bool = False,
        rng: np.random.Generator | None = None,
        radial_jitter: float = 0.0,
        rib_amp: float = 0.0,
        color_jitter: float = 0.0,
        emissive: bool = False,
        double_sided: bool = False,
        bias: float = 0.0,
    ) -> None:
        """Append a continuous welded multi-segment tube sharing exact vertex rings (zero seams)."""
        pts = np.asarray(points, dtype=np.float32)
        rads = np.asarray(radii, dtype=np.float32)
        m = pts.shape[0]
        if m < 2 or sides < 3:
            return

        ang = np.linspace(0.0, 2.0 * math.pi, sides, endpoint=False, dtype=np.float32)
        ca, sa = np.cos(ang), np.sin(ang)
        rib_scale = (1.0 + rib_amp * np.cos(ang * (sides // 2))).astype(np.float32) if abs(rib_amp) > 1e-5 else np.ones(sides, dtype=np.float32)

        # Compute parallel-transport frames along polyline so adjacent rings never twist or separate
        tangents = np.zeros((m, 3), dtype=np.float32)
        for i in range(m):
            if i == 0:
                tangents[i] = _unit(pts[1] - pts[0])
            elif i == m - 1:
                tangents[i] = _unit(pts[-1] - pts[-2])
            else:
                tangents[i] = _unit(pts[i + 1] - pts[i - 1])

        t0 = tangents[0]
        ref = np.array([1.0, 0.0, 0.0], dtype=np.float32) if abs(float(t0[1])) > 0.9 else np.array([0.0, 1.0, 0.0], dtype=np.float32)
        u_cur = _unit(np.cross(t0, ref))
        v_cur = _unit(np.cross(t0, u_cur))

        rings: list[np.ndarray] = []
        for i in range(m):
            ti = tangents[i]
            if i > 0:
                # Project previous u_cur orthogonal to new tangent to keep minimal twist
                u_proj = u_cur - float(np.dot(u_cur, ti)) * ti
                if float(np.linalg.norm(u_proj)) > 1e-5:
                    u_cur = _unit(u_proj)
                else:
                    ref_i = np.array([1.0, 0.0, 0.0], dtype=np.float32) if abs(float(ti[1])) > 0.9 else np.array([0.0, 1.0, 0.0], dtype=np.float32)
                    u_cur = _unit(np.cross(ti, ref_i))
                v_cur = _unit(np.cross(ti, u_cur))
            r_mod = rads[i] * rib_scale
            if rng is not None and radial_jitter > 1e-5:
                r_mod = r_mod * (1.0 + rng.uniform(-radial_jitter, radial_jitter, size=sides)).astype(np.float32)
            ring = (
                pts[i][None, :]
                + (r_mod * ca)[:, None] * u_cur[None, :]
                + (r_mod * sa)[:, None] * v_cur[None, :]
            )
            rings.append(ring.astype(np.float32))

        vert_blocks = list(rings)
        top_c_idx = -1
        bot_c_idx = -1
        if cap_top and float(rads[-1]) > 1e-4:
            top_c_idx = m * sides
            vert_blocks.append(pts[-1][None, :])
        if cap_bottom and float(rads[0]) > 1e-4:
            bot_c_idx = m * sides + (1 if top_c_idx >= 0 else 0)
            vert_blocks.append(pts[0][None, :])
        verts = np.vstack(vert_blocks)

        idx = np.arange(sides, dtype=np.int32)
        nxt = (idx + 1) % sides
        per_seg_rgb = isinstance(rgb, list) or (isinstance(rgb, tuple) and len(rgb) > 0 and isinstance(rgb[0], (tuple, list, np.ndarray)))
        for seg in range(m - 1):
            r0_i = seg * sides
            r1_i = (seg + 1) * sides
            quads = np.stack((r0_i + idx, r0_i + nxt, r1_i + nxt, r1_i + idx), axis=1)
            seg_col = np.array(rgb[seg] if per_seg_rgb else rgb, dtype=np.float32)
            if rng is not None and color_jitter > 0.0:
                q_cols = np.clip(
                    seg_col[None, :] + rng.uniform(-color_jitter, color_jitter, size=(sides, 3)).astype(np.float32),
                    0.0,
                    255.0,
                )
            else:
                q_cols = np.broadcast_to(seg_col[None, :], (sides, 3)).copy()
            self.add_quads(verts, quads, q_cols, emissive=emissive, double_sided=double_sided, bias=bias)

        if top_c_idx >= 0:
            last_i = (m - 1) * sides
            top_col = np.array(rgb[-1] if per_seg_rgb else rgb, dtype=np.float32)
            tris = np.stack((last_i + idx, last_i + nxt, np.full(sides, top_c_idx, dtype=np.int32)), axis=1)
            self.add_triangles(verts, tris, top_col, emissive=emissive, double_sided=double_sided, bias=bias)
        if bot_c_idx >= 0:
            bot_col = np.array(rgb[0] if per_seg_rgb else rgb, dtype=np.float32)
            tris = np.stack((nxt, idx, np.full(sides, bot_c_idx, dtype=np.int32)), axis=1)
            self.add_triangles(verts, tris, bot_col, emissive=emissive, double_sided=double_sided, bias=bias)

    def add_welded_strata(
        self,
        ring_pts_xz: list[np.ndarray],
        ring_ys: list[float | np.ndarray],
        band_rgbs: list[tuple[float, float, float]],
        top_rgb: tuple[float, float, float] | None = None,
        *,
        rng: np.random.Generator | None = None,
        color_jitter: float = 7.0,
        cap_top: bool = True,
        cap_bottom: bool = False,
        bottom_rgb: tuple[float, float, float] | None = None,
        emissive: bool = False,
        double_sided: bool = False,
        bias: float = 0.0,
    ) -> None:
        """Append stacked strata rings sharing exact welded vertices (zero horizontal light leaks)."""
        k = len(ring_pts_xz)
        if k < 2:
            return
        pts0 = np.asarray(ring_pts_xz[0], dtype=np.float32)
        n = pts0.shape[0]
        if n < 3:
            return
        # Ensure clockwise in (X, Z) so right-handed cross products face outward and +Y upward
        x_p, z_p = pts0[:, 0], pts0[:, 1]
        flip = float(np.sum(x_p * np.roll(z_p, -1) - np.roll(x_p, -1) * z_p)) > 0.0

        ring_verts: list[np.ndarray] = []
        for i in range(k):
            pxz = np.asarray(ring_pts_xz[i], dtype=np.float32)
            if flip:
                pxz = pxz[::-1]
            y_val = ring_ys[i]
            if np.ndim(y_val) == 0:
                y_arr = np.full(n, float(y_val), dtype=np.float32)
            else:
                y_arr = np.asarray(y_val, dtype=np.float32)
                if flip:
                    y_arr = y_arr[::-1]
            ring_verts.append(np.stack((pxz[:, 0], y_arr, pxz[:, 1]), axis=1))

        blocks = list(ring_verts)
        top_c_idx = -1
        bot_c_idx = -1
        if cap_top:
            top_c_idx = k * n
            blocks.append(np.mean(ring_verts[-1], axis=0, keepdims=True).astype(np.float32))
        if cap_bottom:
            bot_c_idx = k * n + (1 if top_c_idx >= 0 else 0)
            blocks.append(np.mean(ring_verts[0], axis=0, keepdims=True).astype(np.float32))
        verts = np.vstack(blocks)

        idx = np.arange(n, dtype=np.int32)
        nxt = (idx + 1) % n
        for b_i in range(k - 1):
            r0 = b_i * n
            r1 = (b_i + 1) * n
            quads = np.stack((r0 + idx, r0 + nxt, r1 + nxt, r1 + idx), axis=1)
            s_base = np.array(band_rgbs[min(b_i, len(band_rgbs) - 1)], dtype=np.float32)
            if rng is not None and color_jitter > 0.0:
                s_cols = np.clip(
                    s_base[None, :] + rng.uniform(-color_jitter, color_jitter, size=(n, 3)).astype(np.float32),
                    0.0,
                    255.0,
                )
            else:
                s_cols = np.broadcast_to(s_base[None, :], (n, 3)).copy()
            self.add_quads(verts, quads, s_cols, emissive=emissive, double_sided=double_sided, bias=bias)

        if top_c_idx >= 0:
            last_r = (k - 1) * n
            tris = np.stack((last_r + idx, last_r + nxt, np.full(n, top_c_idx, dtype=np.int32)), axis=1)
            t_base = np.array(top_rgb if top_rgb is not None else band_rgbs[-1], dtype=np.float32)
            if rng is not None and color_jitter > 0.0:
                t_cols = np.clip(
                    t_base[None, :] + rng.uniform(-color_jitter * 0.6, color_jitter * 0.6, size=(n, 3)).astype(np.float32),
                    0.0,
                    255.0,
                )
            else:
                t_cols = np.broadcast_to(t_base[None, :], (n, 3)).copy()
            self.add_triangles(verts, tris, t_cols, emissive=emissive, double_sided=double_sided, bias=bias)

        if bot_c_idx >= 0:
            tris = np.stack((nxt, idx, np.full(n, bot_c_idx, dtype=np.int32)), axis=1)
            b_base = np.array(bottom_rgb if bottom_rgb is not None else band_rgbs[0], dtype=np.float32)
            self.add_triangles(verts, tris, b_base, emissive=emissive, double_sided=double_sided, bias=bias)

    def add_subdivided_icosa(
        self,
        center: tuple[float, float, float],
        scale: tuple[float, float, float],
        rgb: tuple[float, float, float],
        *,
        subdivisions: int = 1,
        rng: np.random.Generator | None = None,
        jitter: float = 0.14,
        color_jitter: float = 10.0,
        emissive: bool = False,
        bias: float = 0.0,
    ) -> None:
        """Append a watertight subdivided icosphere/boulder (1->80 tris, 2->320 tris)."""
        unit_v, faces_arr = _subdivide_icosa_unit(subdivisions)

        if jitter > 0.0 and rng is not None:
            # Smooth low-frequency organic rock lumps + subtle per-vertex facet jitter
            ax1 = _unit(rng.normal(size=3).astype(np.float32))
            ax2 = _unit(rng.normal(size=3).astype(np.float32))
            lump = 0.55 * jitter * np.sin(unit_v @ ax1 * 3.1) + 0.45 * jitter * np.cos(unit_v @ ax2 * 3.7)
            noise = rng.uniform(-jitter * 0.45, jitter * 0.45, size=unit_v.shape[0]).astype(np.float32)
            unit_v = unit_v * (1.0 + lump + noise)[:, None]

        verts = unit_v * np.array(scale, dtype=np.float32)[None, :] + np.array(center, dtype=np.float32)[None, :]
        nf = faces_arr.shape[0]
        base_col = np.array(rgb, dtype=np.float32)
        if rng is not None and color_jitter > 0.0:
            cols = np.clip(
                base_col[None, :] + rng.uniform(-color_jitter, color_jitter, size=(nf, 3)).astype(np.float32),
                0.0,
                255.0,
            )
        else:
            cols = np.broadcast_to(base_col[None, :], (nf, 3)).copy()
        self.add_triangles(verts, faces_arr, cols, emissive=emissive, bias=bias)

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
        """Append a smooth multi-sided vertical disc facing -Z with 3-ring gradient."""
        n = max(12, int(sides))
        ang = np.linspace(0.0, 2.0 * math.pi, n, endpoint=False, dtype=np.float32)
        cx, cy, cz = center
        r_in, r_mid = 0.56, 0.80
        ca, sa = np.cos(ang), np.sin(ang)
        ring_in = np.stack((cx + rx * r_in * ca, cy + ry * r_in * sa, np.full(n, cz, dtype=np.float32)), axis=1)
        ring_mid = np.stack((cx + rx * r_mid * ca, cy + ry * r_mid * sa, np.full(n, cz, dtype=np.float32)), axis=1)
        ring_out = np.stack((cx + rx * ca, cy + ry * sa, np.full(n, cz, dtype=np.float32)), axis=1)
        c_v = np.array([[cx, cy, cz]], dtype=np.float32)
        verts = np.vstack((c_v, ring_in, ring_mid, ring_out))
        idx = np.arange(n, dtype=np.int32)
        nxt = (idx + 1) % n
        # Facing -Z (toward camera): center -> ring[nxt] -> ring[idx]
        core_tris = np.stack((np.zeros(n, dtype=np.int32), 1 + nxt, 1 + idx), axis=1)
        self.add_triangles(verts, core_tris, core_rgb, emissive=emissive, double_sided=True, bias=bias)
        rim_col = rim_rgb if rim_rgb is not None else core_rgb
        mid_col = (
            core_rgb[0] * 0.55 + rim_col[0] * 0.45,
            core_rgb[1] * 0.55 + rim_col[1] * 0.45,
            core_rgb[2] * 0.55 + rim_col[2] * 0.45,
        )
        mid_quads = np.stack((1 + idx, 1 + nxt, 1 + n + nxt, 1 + n + idx), axis=1)
        self.add_quads(verts, mid_quads, mid_col, emissive=emissive, double_sided=True, bias=bias)
        rim_quads = np.stack((1 + n + idx, 1 + n + nxt, 1 + 2 * n + nxt, 1 + 2 * n + idx), axis=1)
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
    ramp_start_sec: float = -1.0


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
    bridge_by_act: dict[int, float] = {
        int(tb.get("act_index", 0)) - 1: float(tb.get("start_sec", -1.0))
        for tb in amap.get("tempo_bridges", [])
    }
    if len(raw_secs) == 8:
        sections = tuple(
            BiomeSectionSpan(
                index=i,
                name=str(s.get("name", f"Act {i + 1}")),
                biome=str(s.get("biome", BIOME_NAMES[i])),
                bpm=float(s.get("bpm", 116.0)),
                start_sec=float(s.get("start_sec", 0.0)),
                end_sec=float(s.get("end_sec", duration_sec)),
                ramp_start_sec=bridge_by_act.get(i, -1.0),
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
    # Foreground portal target to zoom smoothly toward (stopping before near-clip plane!)
    portal_approach_pos: np.ndarray
    portal_target_pos: np.ndarray
    wipe_rgb: tuple[int, int, int]
    wipe_ring_rgb: tuple[int, int, int]
    wipe_style: str  # "fissure", "facet", "crack", "bubble", "ember", "droplet", "sun_ring", "none"
    portal_stop_pos: np.ndarray | None = None
    portal_end_fov: float = 34.0
    exit_start_fov: float = 76.0
    pan_scale: float = 1.0
    bob_scale: float = 1.0
    yaw_pan_scale: float = 0.0


def _misty_forest_height(x: np.ndarray | float, z: np.ndarray | float) -> np.ndarray | float:
    """Analytical undulating mossy forest floor height for Biome 0."""
    return 0.45 * np.sin(x * 0.28) * np.cos(z * 0.24) - 0.15 * np.exp(-(x ** 2) / 20.0)


def _red_canyon_height(x: np.ndarray | float, z: np.ndarray | float) -> np.ndarray | float:
    """Analytical undulating sand dune & canyon floor height for Biome 1."""
    dune_phase = z * 0.42 + 0.65 * np.sin(x * 0.20) + 0.16 * x
    dune_ridge = 0.34 * np.sin(dune_phase) + 0.14 * np.sin(dune_phase * 2.0 - 0.6)
    valley_wall = 0.055 * np.maximum(0.0, np.abs(x) - 6.2) ** 1.48
    boulder_pad = 0.18 * np.exp(-((x) ** 2 + (z - 7.0) ** 2) / 5.5)
    return dune_ridge + valley_wall + boulder_pad


def _build_glacial_crevasse_spine(n_samples: int = 41) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sample a smooth curved J/C-shaped glacial crevasse centerline (pts_xz, normals_xz, u_vals)."""
    ctrl = np.array(
        [
            [1.95, 3.65],
            [1.05, 4.55],
            [0.28, 5.75],
            [-0.45, 7.15],
            [-1.70, 8.15],
            [-3.05, 7.80],
            [-3.65, 6.55],
        ],
        dtype=np.float32,
    )
    # Catmull-Rom-like smooth quadratic B-spline subdivision across control points
    u_vals = np.linspace(0.0, 1.0, n_samples, dtype=np.float32)
    m = len(ctrl) - 1
    pts = np.zeros((n_samples, 2), dtype=np.float32)
    for k, u in enumerate(u_vals):
        s = float(u) * m
        i = min(m - 1, int(s))
        t = s - i
        p0 = ctrl[max(0, i - 1)]
        p1 = ctrl[i]
        p2 = ctrl[min(m, i + 1)]
        p3 = ctrl[min(m, i + 2)]
        t2 = t * t
        t3 = t2 * t
        pts[k] = 0.5 * (
            (2.0 * p1)
            + (-p0 + p2) * t
            + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t2
            + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * t3
        )
    # Compute smooth unit perpendicular normals along curve
    tang = np.zeros_like(pts)
    tang[0] = pts[1] - pts[0]
    tang[-1] = pts[-1] - pts[-2]
    tang[1:-1] = pts[2:] - pts[:-2]
    t_len = np.maximum(1e-5, np.linalg.norm(tang, axis=1, keepdims=True))
    tang /= t_len
    norms = np.stack((-tang[:, 1], tang[:, 0]), axis=1).astype(np.float32)
    return pts, norms, u_vals


_CREVASSE_PTS_XZ, _CREVASSE_NORMS_XZ, _CREVASSE_U = _build_glacial_crevasse_spine(41)


def _glacial_crevasse_metrics(
    x: np.ndarray | float, z: np.ndarray | float
) -> tuple[np.ndarray | float, np.ndarray | float, np.ndarray | float]:
    """Return (dist_to_curve, crack_half_width, curve_env) for the curved J/C glacial crevasse."""
    is_scalar = np.ndim(x) == 0 and np.ndim(z) == 0
    xa = np.asarray(x, dtype=np.float32)
    za = np.asarray(z, dtype=np.float32)
    orig_shape = np.broadcast_shapes(xa.shape, za.shape)
    xf = np.broadcast_to(xa, orig_shape).ravel()
    zf = np.broadcast_to(za, orig_shape).ravel()

    # Exact distance to piecewise linear segments along the curved J/C centerline
    a_x = _CREVASSE_PTS_XZ[:-1, 0][None, :]
    a_z = _CREVASSE_PTS_XZ[:-1, 1][None, :]
    ab_x = (_CREVASSE_PTS_XZ[1:, 0] - _CREVASSE_PTS_XZ[:-1, 0])[None, :]
    ab_z = (_CREVASSE_PTS_XZ[1:, 1] - _CREVASSE_PTS_XZ[:-1, 1])[None, :]
    ab_len2 = np.maximum(1e-6, ab_x * ab_x + ab_z * ab_z)

    ap_x = xf[:, None] - a_x
    ap_z = zf[:, None] - a_z
    t_proj = np.clip((ap_x * ab_x + ap_z * ab_z) / ab_len2, 0.0, 1.0)
    cx_p = a_x + t_proj * ab_x
    cz_p = a_z + t_proj * ab_z
    d2 = (xf[:, None] - cx_p) ** 2 + (zf[:, None] - cz_p) ** 2

    best_seg = np.argmin(d2, axis=1)
    rows = np.arange(xf.shape[0])
    dist = np.sqrt(d2[rows, best_seg]).astype(np.float32)
    u_best = (
        _CREVASSE_U[best_seg]
        + t_proj[rows, best_seg] * (_CREVASSE_U[best_seg + 1] - _CREVASSE_U[best_seg])
    ).astype(np.float32)

    # Smooth pinch to zero width/depth at both tips of the curved J/C fissure
    end_env = np.clip(np.sin(np.pi * u_best), 0.0, 1.0) ** 0.72
    end_env = (end_env * end_env * (3.0 - 2.0 * end_env)).astype(np.float32)
    # Taper out cleanly away from curve tips
    tip_gate = np.where((u_best <= 0.005) | (u_best >= 0.995), np.exp(-(dist * dist) / 0.55), 1.0).astype(np.float32)
    c_env = (end_env * tip_gate).astype(np.float32)
    half_w = ((0.74 + 0.18 * np.sin(u_best * 9.0 + 0.4)) * c_env).astype(np.float32)

    if is_scalar:
        return float(dist[0]), float(half_w[0]), float(c_env[0])
    return dist.reshape(orig_shape), half_w.reshape(orig_shape), c_env.reshape(orig_shape)


def _glacial_height(x: np.ndarray | float, z: np.ndarray | float) -> np.ndarray | float:
    """Analytical continuous snowfield height with smooth sculpted curved J/C meltwater crevasse."""
    base = 0.24 * np.sin(x * 0.10) * np.cos(z * 0.08) + 0.028 * np.maximum(0.0, z - 16.0)
    dist, half_w, c_env = _glacial_crevasse_metrics(x, z)
    # Smooth wind-packed snowbank rims flanking the curved crevasse edge
    rim_dist = dist - (half_w + 1.05)
    rim_bank = (0.34 + 0.08 * np.sin(x * 0.8 + z * 0.7)) * c_env * np.exp(-(rim_dist * rim_dist) / 2.6)
    # Smooth sculpted plunge into the dark meltwater crack (zero diagonal grid sawtooth)
    t_crack = np.clip((dist - half_w * 0.48) / np.maximum(0.36, half_w * 1.15 + 0.28), 0.0, 1.0)
    t_smooth = t_crack * t_crack * (3.0 - 2.0 * t_crack)
    crack_depth = -1.04 * c_env * (1.0 - t_smooth)
    return base + rim_bank + crack_depth


def _kelp_seabed_height(x: np.ndarray | float, z: np.ndarray | float) -> np.ndarray | float:
    """Analytical rippled turquoise-lit ocean seabed height for Biome 3."""
    macro = 0.36 * np.sin(x * 0.40) * np.cos(z * 0.34) - 0.62
    ripples = 0.075 * np.sin(x * 1.45 + z * 0.55 + 0.4 * np.sin(z * 0.4))
    return macro + ripples


def _volcanic_channel_dist(x: np.ndarray | float, z: np.ndarray | float) -> np.ndarray | float:
    """Smooth approximate distance from the branching lava channel network in Biome 4."""
    # Main winding channel centerline x(z) for z in [2.3..9.9]
    cx_main = 0.32 * np.sin((z - 4.0) * 0.85) - 0.28 * np.exp(-((z - 2.8) ** 2) / 2.0)
    z_m = np.clip(z, 2.4, 9.8)
    d_main = np.hypot(x - cx_main, z - z_m) - (0.68 + 0.58 * np.exp(-((z - 6.0) ** 2) / 3.8))
    # Left & right branch channels for clean recessed shore banks
    t_l = np.clip((-x - 0.3) / 3.2, 0.0, 1.0)
    d_left = np.hypot(x - (-0.3 - 3.2 * t_l), z - (4.6 - 1.4 * t_l)) - (0.48 - 0.24 * t_l)
    t_r = np.clip((x - 0.3) / 3.3, 0.0, 1.0)
    d_right = np.hypot(x - (0.3 + 3.3 * t_r), z - (5.8 - 1.3 * t_r)) - (0.52 - 0.28 * t_r)
    t_rl = np.clip((-x - 0.15) / 3.1, 0.0, 1.0)
    d_rleft = np.hypot(x - (-0.15 - 3.1 * t_rl), z - (6.6 + 2.1 * t_rl)) - (0.46 - 0.26 * t_rl)
    return np.minimum(np.minimum(d_main, d_left), np.minimum(d_right, d_rleft))


def _volcanic_height(x: np.ndarray | float, z: np.ndarray | float) -> np.ndarray | float:
    """Analytical volcanic basalt shore height sealing tightly against the branching lava stream."""
    base = 0.18 * np.sin(x * 0.38 + z * 0.30) + 0.06 * np.cos(x * 0.72 - z * 0.45) - 0.14
    d_ch = _volcanic_channel_dist(x, z)
    # Smooth recessed channel trough (-0.64 inside stream) rising tightly to dark basalt shore banks (+0.08..+0.26)
    bank_t = np.clip((d_ch + 0.22) / 1.15, 0.0, 1.0)
    bank_s = bank_t * bank_t * (3.0 - 2.0 * bank_t)
    bank_lip = 0.24 * np.exp(-((d_ch - 0.75) ** 2) / 1.2)
    return base + bank_lip - 0.56 * (1.0 - bank_s)


def _rainforest_height(x: np.ndarray | float, z: np.ndarray | float) -> np.ndarray | float:
    """Analytical mossy nocturnal rainforest floor height for Biome 5."""
    return 0.38 * np.sin(x * 0.34) * np.cos(z * 0.28)


def _savanna_height(x: np.ndarray | float, z: np.ndarray | float) -> np.ndarray | float:
    """Analytical rolling golden highland steppe height for Biome 6."""
    return 0.52 * np.sin(x * 0.18) * np.cos(z * 0.16) + 0.08 * np.maximum(0.0, z - 14.0)


def _coast_return_height(x: np.ndarray | float, z: np.ndarray | float) -> np.ndarray | float:
    """Analytical smooth Pacific coast bluff sloping cleanly into calm moonlit ocean for Biome 7."""
    land_h = 0.42 * np.sin(x * 0.25) + 0.12 * np.cos(x * 0.55 + z * 0.35) + 0.11 * np.maximum(0.0, 10.2 - z)
    sea_h = -0.48 + 0.018 * np.sin(x * 0.45 + z * 0.55)
    t_shore = np.clip((z - 9.4) / 2.2, 0.0, 1.0)
    s_shore = t_shore * t_shore * (3.0 - 2.0 * t_shore)
    return land_h * (1.0 - s_shore) + sea_h * s_shore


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
    n_tiers: int = 5,
    add_lichen: bool = False,
) -> None:
    """Append a higher-poly conifer with welded curved trunk, root flare & multi-layered boughs."""
    lean_x = float(rng.uniform(-0.52, 0.52))
    lean_z = float(rng.uniform(-0.42, 0.42))
    bow_x = float(rng.uniform(-0.24, 0.24))
    bow_z = float(rng.uniform(-0.22, 0.22))

    # Single continuous welded 5-node curved trunk with pronounced root flare sunk below ground
    t_fracs = (0.0, 0.12, 0.42, 0.72, 1.0)
    t_pts: list[tuple[float, float, float]] = []
    t_rads: list[float] = []
    for f_u in t_fracs:
        py = base_y - 0.45 if f_u == 0.0 else base_y + height * f_u
        bend = math.sin(f_u * math.pi)
        px = tx + lean_x * f_u + bow_x * bend
        pz = tz + lean_z * f_u + bow_z * bend
        t_pts.append((px, py, pz))
        if f_u == 0.0:
            rad = trunk_r * 1.48
        elif f_u < 0.2:
            rad = trunk_r * 1.08
        else:
            rad = trunk_r * _lerp(0.95, 0.18, (f_u - 0.12) / 0.88)
        t_rads.append(rad)
    mb.add_tube(t_pts, t_rads, 10, trunk_rgb, rng=rng, radial_jitter=0.05, color_jitter=6.0)

    # Denser multi-layered asymmetric bough tiers (main tier + offset secondary bough lobes)
    tiers = max(4, int(n_tiers))
    y_cur = base_y + height * float(rng.uniform(0.22, 0.30))
    span_h = height * 0.74
    for tier in range(tiers):
        frac = tier / float(max(1, tiers - 1))
        step_h = (span_h / float(tiers)) * float(rng.uniform(0.86, 1.14))
        tier_h = step_h * float(rng.uniform(1.42, 1.78))
        y1 = min(base_y + height + 1.25, y_cur + tier_h)
        t_u0 = _clamp((y_cur - base_y) / max(0.5, height), 0.0, 1.0)
        t_u1 = _clamp((y1 - base_y) / max(0.5, height), 0.0, 1.0)
        sk_x = float(rng.uniform(-0.26, 0.26)) * (1.0 - 0.45 * frac)
        sk_z = float(rng.uniform(-0.24, 0.24)) * (1.0 - 0.45 * frac)
        b0 = math.sin(t_u0 * math.pi)
        b1 = math.sin(t_u1 * math.pi)
        p0 = (tx + lean_x * t_u0 + bow_x * b0 + sk_x, y_cur, tz + lean_z * t_u0 + bow_z * b0 + sk_z)
        p1 = (tx + lean_x * t_u1 + bow_x * b1 + sk_x * 0.3, y1, tz + lean_z * t_u1 + bow_z * b1 + sk_z * 0.3)
        base_rad = (2.95 - frac * 1.55) * (height / 13.0) * float(rng.uniform(0.88, 1.14))
        col = (
            _clamp(foliage_rgb[0] + tier * 4.5 + float(rng.uniform(-4.0, 4.0)), 8.0, 235.0),
            _clamp(foliage_rgb[1] + tier * 6.5 + float(rng.uniform(-5.0, 5.0)), 12.0, 235.0),
            _clamp(foliage_rgb[2] + tier * 3.8 + float(rng.uniform(-4.0, 4.0)), 10.0, 235.0),
        )
        mb.add_organic_cone(
            p0,
            p1,
            base_rad,
            0.12 if tier == tiers - 1 else 0.24,
            10,
            col,
            rng=rng,
            radial_jitter=0.25,
            droop=0.40 * (1.0 - 0.35 * frac),
            color_jitter=8.0,
        )
        # Secondary asymmetric sub-bough lobe breaking up the cone silhouette on lower/mid tiers
        if tier < tiers - 2:
            lobe_ang = float(rng.uniform(0.0, 2.0 * math.pi))
            lobe_off = base_rad * 0.32
            lp0 = (p0[0] + math.cos(lobe_ang) * lobe_off, p0[1] - 0.12, p0[2] + math.sin(lobe_ang) * lobe_off)
            lp1 = (p1[0] + math.cos(lobe_ang) * lobe_off * 0.4, p1[1] - 0.25, p1[2] + math.sin(lobe_ang) * lobe_off * 0.4)
            mb.add_organic_cone(
                lp0,
                lp1,
                base_rad * 0.66,
                0.18,
                7,
                (_clamp(col[0] - 4.0, 6.0, 235.0), _clamp(col[1] - 5.0, 10.0, 235.0), _clamp(col[2] - 3.0, 8.0, 235.0)),
                rng=rng,
                radial_jitter=0.24,
                droop=0.32,
                color_jitter=7.0,
            )
        # Subtle hanging pale-sage lichen/moss strands draping beneath lower pine boughs
        if add_lichen and tier < 2:
            n_strands = 3 if tier == 0 else 2
            for l_i in range(n_strands):
                la = float(rng.uniform(0.0, 2.0 * math.pi))
                lr = base_rad * float(rng.uniform(0.66, 0.90))
                lx = p0[0] + math.cos(la) * lr
                lz = p0[2] + math.sin(la) * lr
                ly = p0[1] + 0.04
                llen = float(rng.uniform(0.55, 1.18)) * (1.0 if tier == 0 else 0.78)
                sw = 0.055 + 0.025 * (l_i % 2)
                px_l, pz_l = -math.sin(la), math.cos(la)
                drift_x = math.cos(la) * 0.08
                drift_z = math.sin(la) * 0.08
                p_top = np.array([lx, ly, lz], dtype=np.float32)
                p_mid = np.array([lx + drift_x * 0.5, ly - llen * 0.52, lz + drift_z * 0.5], dtype=np.float32)
                p_tip = np.array([lx + drift_x, ly - llen, lz + drift_z], dtype=np.float32)
                sv = np.array([px_l, 0.0, pz_l], dtype=np.float32)
                lv = np.vstack(
                    (
                        p_top - sv * sw,
                        p_top + sv * sw,
                        p_mid - sv * (sw * 0.55),
                        p_mid + sv * (sw * 0.55),
                        p_tip,
                    )
                ).astype(np.float32)
                lcol = (
                    float(112 + rng.uniform(-8, 12)),
                    float(144 + rng.uniform(-10, 14)),
                    float(108 + rng.uniform(-8, 10)),
                )
                mb.add_triangles(
                    lv,
                    np.array([[0, 1, 3], [0, 3, 2], [2, 3, 4]], dtype=np.int32),
                    lcol,
                    double_sided=True,
                )
        y_cur += step_h


def _add_shelf_fungi_bracket(
    mb: MeshBuilder,
    cx: float,
    cy: float,
    cz: float,
    out_ang: float,
    radius: float,
    thickness: float,
    top_rgb: tuple[float, float, float] = (206, 184, 142),
    side_rgb: tuple[float, float, float] = (158, 134, 102),
) -> None:
    """Append a flat semicircular shelf-fungus bracket embedded snugly into a mossy log."""
    n_arc = 6
    angs = np.linspace(out_ang - math.pi * 0.58, out_ang + math.pi * 0.58, n_arc, dtype=np.float32)
    # Anchor back vertex slightly inside the bark center so bracket never floats
    back_x = cx - math.cos(out_ang) * (radius * 0.35)
    back_z = cz - math.sin(out_ang) * (radius * 0.35)
    rim_x = cx + np.cos(angs) * radius
    rim_z = cz + np.sin(angs) * radius
    pts = np.vstack((np.array([[back_x, back_z]], dtype=np.float32), np.stack((rim_x, rim_z), axis=1)))
    mb.add_polygon_prism(
        pts,
        cy - thickness * 0.5,
        cy + thickness * 0.5,
        side_rgb,
        top_rgb,
        top_scale=0.92,
        cap_top=True,
        bias=-0.08,
    )


def _add_hero_fissure_cedar(
    mb: MeshBuilder,
    rng: np.random.Generator,
    cx: float,
    cz: float,
) -> None:
    """Build a single watertight hero cedar trunk with an inset hollow bark fissure (zero seams)."""
    g_y = float(_misty_forest_height(cx, cz))
    # Densely pack angles near theta=0 (-Z camera-facing fissure) for crisp recessed bark walls
    front_th = np.array(
        [-0.48, -0.34, -0.22, -0.13, -0.05, 0.05, 0.13, 0.22, 0.34, 0.48],
        dtype=np.float32,
    )
    back_th = np.linspace(0.72, 2.0 * math.pi - 0.72, 14, dtype=np.float32)
    thetas = np.concatenate((front_th, back_th))
    n = thetas.shape[0]
    ys = np.array(
        [
            g_y - 0.55, g_y + 0.18, g_y + 0.95, g_y + 1.85, g_y + 2.80,
            g_y + 3.65, g_y + 4.30, g_y + 4.95, g_y + 6.20, g_y + 8.60, g_y + 12.60,
        ],
        dtype=np.float32,
    )
    k = ys.shape[0]

    rings: list[np.ndarray] = []
    for yi in range(k):
        yv = float(ys[yi])
        u = _clamp((yv - g_y) / 12.6, 0.0, 1.0)
        # Pronounced basal root flare tapering naturally upward
        base_r = 1.68 * (1.0 - 0.32 * u) + 0.58 * math.exp(-max(0.0, yv - (g_y - 0.2)) / 1.35)
        h_env = _smoothstep(g_y + 4.90, g_y + 3.55, yv)
        ring = np.zeros((n, 3), dtype=np.float32)
        for j in range(n):
            th = float(thetas[j])
            # Wrap to [-pi, pi]
            d_th = math.atan2(math.sin(th), math.cos(th))
            a_th = abs(d_th)
            # Subtle organic vertical cedar bark ribs
            flute = 0.065 * math.cos(th * 9.0 + yv * 0.22) + 0.035 * math.sin(th * 5.0 - yv * 0.18)
            rad = base_r + flute
            if h_env > 1e-4:
                if a_th < 0.28:
                    # Deep watertight inward recess forming the hollow fissure cavity
                    recess_f = math.cos((a_th / 0.28) * (math.pi * 0.5)) ** 0.78
                    rad = max(0.24, rad - 1.34 * h_env * recess_f)
                elif a_th < 0.48:
                    # Raised weathered split-bark jamb ridge framing the opening
                    ridge_f = math.sin(((0.48 - a_th) / 0.20) * math.pi)
                    rad += 0.14 * h_env * ridge_f
            # Clockwise in XZ so quad [r0+i, r0+nxt, r1+nxt, r1+i] has strictly outward normals
            ring[j, 0] = cx - rad * math.sin(th)
            ring[j, 1] = yv
            ring[j, 2] = cz - rad * math.cos(th)
        rings.append(ring)

    top_c = np.array([[cx, float(ys[-1]), cz]], dtype=np.float32)
    verts = np.vstack(rings + [top_c])

    # Build per-quad faces split into dark hollow interior vs lit cedar bark
    lit_quads: list[tuple[int, int, int, int]] = []
    lit_cols: list[tuple[float, float, float]] = []
    dark_quads: list[tuple[int, int, int, int]] = []
    dark_cols: list[tuple[float, float, float]] = []

    for yi in range(k - 1):
        y_mid = 0.5 * (float(ys[yi]) + float(ys[yi + 1]))
        r0 = yi * n
        r1 = (yi + 1) * n
        for j in range(n):
            jn = (j + 1) % n
            t0 = math.atan2(math.sin(float(thetas[j])), math.cos(float(thetas[j])))
            t1 = math.atan2(math.sin(float(thetas[jn])), math.cos(float(thetas[jn])))
            # Handle wrap across +/- pi
            if abs(t1 - t0) > math.pi:
                a_mid = math.pi
            else:
                a_mid = abs(0.5 * (t0 + t1))
            q = (r0 + j, r0 + jn, r1 + jn, r1 + j)
            if y_mid < g_y + 4.45 and a_mid < 0.16:
                dark_quads.append(q)
                dark_cols.append((16.0, 10.0, 9.0))
            elif y_mid < g_y + 4.75 and a_mid < 0.30:
                jit = float(rng.uniform(-5.0, 5.0))
                lit_quads.append(q)
                lit_cols.append((44.0 + jit, 28.0 + jit * 0.7, 20.0 + jit * 0.5))
            else:
                jit = float(rng.uniform(-9.0, 9.0))
                moss_t = _smoothstep(g_y + 1.6, g_y - 0.1, y_mid) * 0.35
                lit_quads.append(q)
                lit_cols.append(
                    (
                        _clamp(86.0 * (1.0 - moss_t) + 44.0 * moss_t + jit, 20.0, 140.0),
                        _clamp(56.0 * (1.0 - moss_t) + 68.0 * moss_t + jit * 0.8, 20.0, 130.0),
                        _clamp(40.0 * (1.0 - moss_t) + 46.0 * moss_t + jit * 0.6, 16.0, 110.0),
                    )
                )

    if lit_quads:
        mb.add_quads(verts, np.array(lit_quads, dtype=np.int32), np.array(lit_cols, dtype=np.float32))
    if dark_quads:
        mb.add_quads(
            verts, np.array(dark_quads, dtype=np.int32), np.array(dark_cols, dtype=np.float32), emissive=True
        )
    # Cap top cleanly
    idx = np.arange(n, dtype=np.int32)
    nxt = (idx + 1) % n
    last_r = (k - 1) * n
    top_tris = np.stack((last_r + idx, last_r + nxt, np.full(n, k * n, dtype=np.int32)), axis=1)
    mb.add_triangles(verts, top_tris, (74, 48, 34))

    # Dark mossy shadow threshold floor inside the hollow fissure base (prevents bright grass slicing inside)
    h_ang = np.linspace(0.0, 2.0 * math.pi, 10, endpoint=False, dtype=np.float32)
    h_pts = np.stack((cx + 0.72 * np.cos(h_ang), (cz - 0.72) - 0.62 * np.sin(h_ang)), axis=1).astype(np.float32)
    mb.add_polygon_prism(
        h_pts,
        g_y - 0.18,
        g_y + 0.08,
        (20, 16, 14),
        (22, 18, 15),
        emissive=True,
        bias=-0.10,
    )

    # 5 flared curved root spurs emerging from deep inside trunk core and diving below terrain
    root_angles = (-0.78, 0.78, -1.65, 1.68, 2.75)
    for ra in root_angles:
        dx_r = -math.sin(ra)
        dz_r = -math.cos(ra)
        end_x = cx + dx_r * 2.55
        end_z = cz + dz_r * 2.55
        end_y = float(_misty_forest_height(end_x, end_z)) - 0.42
        r_pts = [
            (cx + dx_r * 0.95, g_y + 1.85, cz + dz_r * 0.95),
            (cx + dx_r * 1.65, g_y + 0.85, cz + dz_r * 1.65),
            (cx + dx_r * 2.18, g_y + 0.12, cz + dz_r * 2.18),
            (end_x, end_y, end_z),
        ]
        mb.add_tube(r_pts, [0.34, 0.48, 0.44, 0.26], 7, (72, 48, 34), rng=rng, color_jitter=5.0)


def _add_forest_fern_clump(
    mb: MeshBuilder,
    rng: np.random.Generator,
    fx: float,
    ground_y: float,
    fz: float,
    scale: float = 1.0,
) -> None:
    """Append a lush forest-floor fern cluster with curved 2-segment fronds sunk below terrain."""
    n_fronds = int(rng.integers(5, 8))
    base_yaw = float(rng.uniform(0.0, 2.0 * math.pi))
    for i in range(n_fronds):
        ang = base_yaw + i * (2.0 * math.pi / n_fronds) + float(rng.uniform(-0.25, 0.25))
        reach = float(rng.uniform(0.65, 1.15)) * scale
        arch_y = float(rng.uniform(0.38, 0.68)) * scale
        ca, sa = math.cos(ang), math.sin(ang)
        px, pz = -sa, ca
        w0 = 0.11 * scale
        w1 = 0.16 * scale
        p_base = np.array([fx, ground_y - 0.14, fz], dtype=np.float32)
        p_mid = np.array([fx + ca * reach * 0.55, ground_y + arch_y, fz + sa * reach * 0.55], dtype=np.float32)
        p_tip = np.array([fx + ca * reach, ground_y + arch_y * 0.42, fz + sa * reach], dtype=np.float32)
        side_v = np.array([px, 0.0, pz], dtype=np.float32)
        verts = np.vstack(
            (
                p_base - side_v * w0,
                p_base + side_v * w0,
                p_mid - side_v * w1,
                p_mid + side_v * w1,
                p_tip,
            )
        ).astype(np.float32)
        faces = np.array([[0, 1, 3], [0, 3, 2], [2, 3, 4]], dtype=np.int32)
        col = (
            float(34 + rng.uniform(-6, 8)),
            float(96 + rng.uniform(-12, 16)),
            float(52 + rng.uniform(-6, 8)),
        )
        mb.add_triangles(verts, faces, col, double_sided=True)


def _add_sandstone_arch(mb: MeshBuilder, rng: np.random.Generator) -> None:
    """Append a distant sculpted sandstone natural arch spanning the midground canyon gap."""
    n_pts = 13
    arch_pts: list[tuple[float, float, float]] = []
    arch_rads: list[float] = []
    arch_cols: list[tuple[float, float, float]] = []
    # Sweeping sandstone arch framed cleanly in the mid-distance across x=-17.5..+17.5
    span_profile = (
        (-17.5, -2.0, 3.65, (166, 76, 48)),
        (-16.5, 3.4, 3.05, (182, 88, 52)),
        (-14.6, 8.2, 2.45, (198, 102, 58)),
        (-11.8, 11.4, 1.98, (212, 122, 70)),
        (-8.2, 13.4, 1.68, (224, 138, 82)),
        (-4.1, 14.5, 1.48, (220, 132, 78)),
        (0.0, 14.8, 1.40, (226, 142, 86)),
        (4.1, 14.4, 1.50, (218, 130, 76)),
        (8.2, 13.1, 1.74, (208, 114, 66)),
        (11.9, 11.0, 2.05, (198, 102, 58)),
        (14.7, 7.8, 2.52, (186, 90, 54)),
        (16.6, 3.1, 3.10, (172, 80, 48)),
        (17.6, -2.0, 3.70, (162, 74, 46)),
    )
    for i, (ax, ay, ar, acol) in enumerate(span_profile):
        u = i / float(n_pts - 1)
        az = 31.5 - 1.5 * math.sin(u * math.pi) + 0.28 * math.sin(u * math.pi * 3.0)
        if i in (0, n_pts - 1):
            ay = float(_red_canyon_height(ax, az)) - 1.8
        arch_pts.append((ax, ay, az))
        arch_rads.append(ar)
        if i < n_pts - 1:
            arch_cols.append(acol)
    mb.add_tube(
        arch_pts,
        arch_rads,
        10,
        arch_cols,
        cap_top=False,
        cap_bottom=False,
        rng=rng,
        radial_jitter=0.09,
        color_jitter=7.0,
        bias=-0.16,
    )


def _add_canyon_talus_fan(
    mb: MeshBuilder,
    rng: np.random.Generator,
    cx: float,
    cz: float,
    rx: float,
    rz: float,
    peak_h: float,
    yaw: float = 0.0,
) -> None:
    """Append a wind-drifted talus rubble fan & embedded stones banking against a canyon wall."""
    sides = 10
    ang = np.linspace(0.0, 2.0 * math.pi, sides, endpoint=False, dtype=np.float32) + yaw
    rj = (1.0 + 0.14 * np.cos(ang * 2.0) + rng.uniform(-0.08, 0.08, size=sides)).astype(np.float32)
    base_rel = np.stack((rx * rj * np.cos(ang), -rz * rj * np.sin(ang)), axis=1).astype(np.float32)
    c_xz = np.array([[cx, cz]], dtype=np.float32)
    r0 = c_xz + base_rel * 1.18
    r1 = c_xz + base_rel * 0.72
    r2 = c_xz + base_rel * 0.34
    y0 = np.asarray(_red_canyon_height(r0[:, 0], r0[:, 1]), dtype=np.float32) - 0.55
    y_c = float(_red_canyon_height(cx, cz))
    mb.add_welded_strata(
        [r0, r1, r2],
        [y0, y_c + peak_h * 0.56, y_c + peak_h],
        [(188, 102, 60), (172, 84, 50)],
        top_rgb=(168, 82, 48),
        rng=rng,
        color_jitter=6.5,
        cap_top=True,
        bias=0.10,
    )
    # 3 small embedded talus rubble stones scattered down the fan apron
    for s_i in range(3):
        sa = yaw + (s_i - 1) * 0.75 + float(rng.uniform(-0.25, 0.25))
        sr = float(rng.uniform(0.55, 0.92))
        sx = cx + math.cos(sa) * rx * sr
        sz = cz + math.sin(sa) * rz * sr
        sy = float(_red_canyon_height(sx, sz))
        sc = float(rng.uniform(0.22, 0.44))
        mb.add_subdivided_icosa(
            (sx, sy + sc * 0.08, sz),
            (sc * 1.32, sc * 0.56, sc * 1.05),
            (158, 76, 48),
            subdivisions=1,
            rng=rng,
            jitter=0.22,
            color_jitter=9.0,
            bias=-0.16,
        )


def _add_sandstone_mesa(
    mb: MeshBuilder,
    rng: np.random.Generator,
    cx: float,
    cz: float,
    rx: float,
    rz: float,
    height: float,
    yaw: float = 0.0,
    sides: int = 14,
    *,
    bias: float = -0.20,
) -> None:
    """Append a welded multi-strata sandstone canyon mesa/butte with zero horizontal seams."""
    ang = np.linspace(0.0, 2.0 * math.pi, sides, endpoint=False, dtype=np.float32)
    ang += rng.uniform(-0.10, 0.10, size=sides).astype(np.float32)
    # Coherent wind-carved cliff contours around the perimeter
    rad_j = (
        1.0
        + 0.16 * np.sin(ang * 2.0 + float(rng.uniform(0.0, 6.2)))
        + 0.10 * np.cos(ang * 3.0 + float(rng.uniform(0.0, 6.2)))
        + rng.uniform(-0.07, 0.07, size=sides)
    ).astype(np.float32)
    ca, sa = math.cos(yaw), math.sin(yaw)
    lx = rx * rad_j * np.cos(ang)
    lz = rz * rad_j * np.sin(ang)
    base_rel = np.stack((lx * ca - lz * sa, lx * sa + lz * ca), axis=1).astype(np.float32)

    # 10 welded vertical rings from buried talus apron (-0.14) to wind-eroded flat mesa caprock (1.0)
    ring_specs = (
        (-0.14, 1.32),  # Buried talus footing (sunk well below terrain)
        (0.06, 1.14),   # Lower talus fan
        (0.20, 0.98),   # Upper talus slope meeting vertical cliff
        (0.34, 0.93),   # Dark iron-oxide ledge
        (0.47, 0.89),   # Recessed wind-carved notch
        (0.60, 0.85),   # Warm terracotta cliff face
        (0.72, 0.79),   # Pale ochre sandstone band
        (0.83, 0.74),   # Deep rust undercut
        (0.92, 0.70),   # Caprock shoulder
        (1.00, 0.62),   # Eroded flat mesa rim
    )
    band_rgbs = [
        (146, 68, 44),   # Buried talus skirt
        (164, 78, 48),   # Talus apron slope
        (134, 56, 38),   # Dark iron-oxide band
        (178, 84, 50),   # Terracotta undercut
        (194, 96, 56),   # Warm sunlit terracotta wall
        (216, 136, 82),  # Pale ochre sandstone band
        (158, 66, 42),   # Deep rust recessed strata
        (192, 102, 60),  # Upper sandstone band
        (208, 118, 70),  # Caprock rim bevel
    ]
    drift_x = float(rng.uniform(-0.08, 0.08)) * rx
    drift_z = float(rng.uniform(-0.08, 0.08)) * rz
    ring_pts: list[np.ndarray] = []
    ring_ys: list[float | np.ndarray] = []
    for idx_r, (frac_y, sc_r) in enumerate(ring_specs):
        # Gentle subtle cliff contour undulation per ring without creating seams
        ring_mod = 1.0 + 0.04 * np.sin(ang * 3.0 + idx_r * 0.75)
        pts_i = base_rel * (sc_r * ring_mod[:, None]) + np.array(
            [cx + drift_x * max(0.0, frac_y), cz + drift_z * max(0.0, frac_y)], dtype=np.float32
        )[None, :]
        ring_pts.append(pts_i)
        if idx_r == len(ring_specs) - 1:
            ring_ys.append(height * frac_y + rng.uniform(-0.018 * height, 0.018 * height, size=sides).astype(np.float32))
        else:
            ring_ys.append(height * frac_y)

    mb.add_welded_strata(
        ring_pts,
        ring_ys,
        band_rgbs,
        top_rgb=(220, 142, 88),
        rng=rng,
        color_jitter=7.5,
        cap_top=True,
        bias=bias,
    )


def _add_quartz_crystal_spire(
    mb: MeshBuilder,
    rng: np.random.Generator,
    base_pt: np.ndarray,
    axis_dir: np.ndarray,
    radius: float,
    shaft_len: float,
    tip_len: float,
    rgb: tuple[float, float, float],
    *,
    bias: float = -0.32,
) -> None:
    """Append a closed watertight 6-sided faceted quartz crystal prism + pyramid apex."""
    d = _unit(axis_dir)
    ref = np.array([1.0, 0.0, 0.0], dtype=np.float32) if abs(float(d[1])) > 0.85 else np.array([0.0, 1.0, 0.0], dtype=np.float32)
    u = _unit(np.cross(d, ref))
    v = _unit(np.cross(d, u))
    sides = 6
    ang = np.linspace(0.0, 2.0 * math.pi, sides, endpoint=False, dtype=np.float32) + float(rng.uniform(0.0, 0.5))
    ca, sa = np.cos(ang), np.sin(ang)
    p0 = base_pt
    p1 = base_pt + d * shaft_len
    apex = p1 + d * tip_len
    ring0 = p0[None, :] + (radius * ca)[:, None] * u[None, :] + (radius * sa)[:, None] * v[None, :]
    ring1 = p1[None, :] + (radius * 0.86 * ca)[:, None] * u[None, :] + (radius * 0.86 * sa)[:, None] * v[None, :]
    verts = np.vstack((ring0, ring1, apex[None, :], p0[None, :])).astype(np.float32)
    idx = np.arange(sides, dtype=np.int32)
    nxt = (idx + 1) % sides
    base_c = np.array(rgb, dtype=np.float32)
    s_cols = np.clip(base_c[None, :] + rng.uniform(-16.0, 18.0, size=(sides, 3)).astype(np.float32), 70.0, 246.0)
    t_cols = np.clip(base_c[None, :] + 16.0 + rng.uniform(-12.0, 14.0, size=(sides, 3)).astype(np.float32), 95.0, 248.0)
    quads = np.stack((idx, nxt, sides + nxt, sides + idx), axis=1)
    mb.add_quads(verts, quads, s_cols, emissive=True, bias=bias)
    tip_tris = np.stack((sides + idx, sides + nxt, np.full(sides, 2 * sides, dtype=np.int32)), axis=1)
    mb.add_triangles(verts, tip_tris, t_cols, emissive=True, bias=bias)
    bot_tris = np.stack((nxt, idx, np.full(sides, 2 * sides + 1, dtype=np.int32)), axis=1)
    mb.add_triangles(verts, bot_tris, base_c * 0.7, emissive=True, bias=bias)


def _add_obsidian_quartz_boulder(
    mb: MeshBuilder,
    rng: np.random.Generator,
    cx: float,
    ground_y: float,
    cz: float,
) -> None:
    """Build a closed watertight obsidian boulder with cleanly recessed cradle & inset blue quartz cluster."""
    unit_v, faces_arr = _subdivide_icosa_unit(2)

    # Carve a gentle recessed cradle on the camera-facing front-upper obsidian face (no grazing folds)
    cradle_dir = _unit(np.array([0.08, 0.28, -0.96], dtype=np.float32))
    dot_c = unit_v @ cradle_dir
    ax1 = _unit(np.array([0.62, 0.45, -0.64], dtype=np.float32))
    ax2 = _unit(np.array([-0.52, 0.74, 0.42], dtype=np.float32))
    rock_disp = (
        1.0
        + 0.11 * np.sin(unit_v @ ax1 * 3.1)
        + 0.08 * np.cos(unit_v @ ax2 * 3.6)
        + rng.uniform(-0.032, 0.032, size=unit_v.shape[0]).astype(np.float32)
    )
    cradle_w = np.clip((dot_c - 0.82) / 0.18, 0.0, 1.0)
    rock_disp = rock_disp * (1.0 - 0.14 * (cradle_w * cradle_w))
    rock_disp = np.where(unit_v[:, 1] < -0.55, rock_disp * 0.90, rock_disp)

    scale = np.array([1.92, 1.50, 1.66], dtype=np.float32)
    center = np.array([cx, ground_y + 0.88, cz], dtype=np.float32)
    world_v = (unit_v * rock_disp[:, None]) * scale[None, :] + center[None, :]

    nf = faces_arr.shape[0]
    obs_cols = np.clip(
        np.array([44.0, 38.0, 62.0], dtype=np.float32)[None, :]
        + rng.uniform(-9.0, 13.0, size=(nf, 3)).astype(np.float32),
        22.0,
        96.0,
    )
    mb.add_triangles(world_v, faces_arr, obs_cols, bias=-0.26)

    # Fuller luminous light-blue quartz crystal cluster seated cleanly in front of the obsidian cradle
    socket_pt = center + (cradle_dir * 0.78) * scale
    _add_quartz_crystal_spire(
        mb, rng,
        socket_pt + np.array([0.04, 0.05, 0.06], dtype=np.float32),
        np.array([0.12, 0.36, -0.92], dtype=np.float32),
        0.48, 0.64, 0.40, (150, 212, 240), bias=-0.54,
    )
    _add_quartz_crystal_spire(
        mb, rng,
        socket_pt + np.array([-0.34, -0.04, 0.08], dtype=np.float32),
        np.array([-0.26, 0.24, -0.93], dtype=np.float32),
        0.36, 0.50, 0.34, (132, 196, 234), bias=-0.56,
    )
    _add_quartz_crystal_spire(
        mb, rng,
        socket_pt + np.array([0.36, -0.10, 0.08], dtype=np.float32),
        np.array([0.34, 0.20, -0.92], dtype=np.float32),
        0.32, 0.46, 0.32, (142, 204, 238), bias=-0.55,
    )
    _add_quartz_crystal_spire(
        mb, rng,
        socket_pt + np.array([-0.08, -0.24, 0.06], dtype=np.float32),
        np.array([-0.06, 0.06, -0.99], dtype=np.float32),
        0.30, 0.42, 0.28, (162, 222, 246), bias=-0.57,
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
    """Append a fluted/ribbed desert saguaro cactus with welded curved upturned arms."""
    col = (
        float(54 + rng.uniform(-6, 6)),
        float(96 + rng.uniform(-8, 8)),
        float(54 + rng.uniform(-5, 5)),
    )
    r = 0.19 + height * 0.015
    # 10-sided fluted trunk via welded multi-node tube sunk below ground
    trunk_pts = [
        (x, ground_y - 0.25, z),
        (x, ground_y + height * 0.25, z),
        (x, ground_y + height * 0.65, z),
        (x, ground_y + height * 0.92, z),
        (x, ground_y + height, z),
    ]
    trunk_rads = [r * 1.12, r * 1.04, r * 0.96, r * 0.88, r * 0.56]
    mb.add_tube(trunk_pts, trunk_rads, 10, col, rib_amp=0.085, rng=rng, color_jitter=5.0)
    dx, dz = math.cos(yaw), math.sin(yaw)

    # Smooth curved welded left arm
    arm1_y = ground_y + height * float(rng.uniform(0.36, 0.48))
    arm1_pts = [
        (x, arm1_y, z),
        (x + dx * 0.42, arm1_y + 0.04, z + dz * 0.42),
        (x + dx * 0.64, arm1_y + 0.24, z + dz * 0.64),
        (x + dx * 0.66, arm1_y + height * 0.34, z + dz * 0.66),
        (x + dx * 0.66, arm1_y + height * 0.42, z + dz * 0.66),
    ]
    mb.add_tube(arm1_pts, [r * 0.64, r * 0.66, r * 0.64, r * 0.58, r * 0.36], 8, col, rib_amp=0.07, rng=rng, color_jitter=5.0)

    # Smooth curved welded right arm
    if height > 2.1:
        arm2_y = ground_y + height * float(rng.uniform(0.48, 0.62))
        arm2_pts = [
            (x, arm2_y, z),
            (x - dx * 0.38, arm2_y + 0.03, z - dz * 0.38),
            (x - dx * 0.58, arm2_y + 0.20, z - dz * 0.58),
            (x - dx * 0.60, arm2_y + height * 0.26, z - dz * 0.60),
            (x - dx * 0.60, arm2_y + height * 0.34, z - dz * 0.60),
        ]
        mb.add_tube(arm2_pts, [r * 0.60, r * 0.62, r * 0.58, r * 0.52, r * 0.34], 8, col, rib_amp=0.07, rng=rng, color_jitter=5.0)


def _add_alpine_ridge_massif(
    mb: MeshBuilder,
    rng: np.random.Generator,
    *,
    x_min: float,
    x_max: float,
    z_front: float,
    z_crest: float,
    z_back: float,
    nx: int,
    nz_front: int,
    nz_back: int,
    crest_profile: list[tuple[float, float]],
    buttresses: tuple[tuple[float, float, float, float], ...] = (),
    snowline_base: float = 0.38,
    base_y: float = -2.2,
    bias: float = -0.44,
) -> None:
    """Append a continuous, connected sweeping diagonal low-poly alpine ridge massif.

    Builds a watertight faceted mountain range spanning ``x_min..x_max`` with sharp
    diagonal arêtes, sunlit upper snow slopes, and cool slate-blue rock ribs — avoiding
    disconnected chunky column peaks while leaving generous open alpine sky above.
    """
    ctrl_x = np.array([p[0] for p in crest_profile], dtype=np.float32)
    ctrl_h = np.array([p[1] for p in crest_profile], dtype=np.float32)

    xs_base = np.linspace(x_min, x_max, nx, dtype=np.float32)
    # Row parameters from front snow-apron toe (0.0) -> main knife-edge crest (1.0) -> back slope (2.0)
    u_front = np.linspace(0.0, 1.0, nz_front, dtype=np.float32)
    u_back = np.linspace(0.0, 1.0, nz_back + 1, dtype=np.float32)[1:]
    n_rows = nz_front + nz_back

    verts_grid = np.zeros((nx, n_rows, 3), dtype=np.float32)
    crest_h_row = np.interp(xs_base, ctrl_x, ctrl_h).astype(np.float32)
    # Subtle natural serration along the sweeping diagonal crest (zero blocky columns)
    crest_serration = (
        1.0
        + 0.065 * np.sin(xs_base * 0.13 + 0.5)
        + 0.040 * np.cos(xs_base * 0.27 - 0.9)
        + rng.uniform(-0.035, 0.035, size=nx).astype(np.float32)
    )
    crest_h_arr = np.maximum(2.2, crest_h_row * crest_serration)
    # Gentle organic plan-view curve of the ridgeline (sweeps forward slightly on high left flank)
    crest_z_arr = (
        z_crest
        - 7.0 * np.sin((xs_base - x_min) / max(1.0, x_max - x_min) * math.pi * 1.15)
        + 4.5 * np.cos(xs_base * 0.045)
        + rng.uniform(-2.6, 2.6, size=nx).astype(np.float32)
    )

    dx_step = (x_max - x_min) / max(1.0, float(nx - 1))
    for i in range(nx):
        x0 = float(xs_base[i])
        ch = float(crest_h_arr[i])
        cz = float(crest_z_arr[i])
        # Front slope rows (toe -> crest)
        for j, uf in enumerate(u_front):
            uf_f = float(uf)
            # Slight irregular horizontal & depth perturbation for crisp triangular alpine facets
            edge_mask = 0.0 if (i in (0, nx - 1) or j == 0) else 1.0
            jx = float(rng.uniform(-0.34, 0.34)) * dx_step * edge_mask
            jz = float(rng.uniform(-2.2, 2.2)) * edge_mask * (1.0 - 0.35 * uf_f)
            vx = x0 + jx
            vz = _lerp(z_front, cz, uf_f ** 0.94) + jz
            # Concave glacial valley profile rising smoothly from snowfield apron up to sharp arête
            slope_f = (uf_f ** 1.32) if uf_f < 1.0 else 1.0
            vy = _lerp(base_y, ch, slope_f)
            if j > 0:
                # Forward-jutting sculpted diagonal arête buttresses for dramatic light/shadow facets
                for bx, b_width, b_amp, b_skew in buttresses:
                    bx_at_u = bx + b_skew * (1.0 - uf_f)
                    db = (vx - bx_at_u) / max(1.0, b_width)
                    if abs(db) < 2.6:
                        rib = math.exp(-(db * db)) * math.sin(uf_f * math.pi * 0.92)
                        vy += b_amp * rib
                        vz -= b_amp * 0.48 * rib
                # Subtle micro-crag facet relief (damped near snow apron)
                vy += float(rng.uniform(-0.65, 0.65)) * (0.25 + 0.75 * uf_f) * edge_mask
            if j == 0:
                vy = base_y
            verts_grid[i, j] = (vx, vy, vz)

        # Back slope rows (crest -> far base, keeps solid silhouette with zero backface gaps)
        for jb, ub in enumerate(u_back):
            ub_f = float(ub)
            j = nz_front + jb
            vx = x0 + float(rng.uniform(-0.22, 0.22)) * dx_step * (0.0 if i in (0, nx - 1) else 1.0)
            vz = _lerp(cz, z_back, ub_f)
            vy = _lerp(ch, base_y - 1.5, ub_f ** 1.15)
            verts_grid[i, j] = (vx, vy, vz)

    verts = verts_grid.reshape(-1, 3)
    tris: list[tuple[int, int, int]] = []
    cols: list[tuple[float, float, float]] = []

    for i in range(nx - 1):
        for j in range(n_rows - 1):
            v00 = i * n_rows + j
            v10 = (i + 1) * n_rows + j
            v11 = (i + 1) * n_rows + (j + 1)
            v01 = i * n_rows + (j + 1)
            # Alternate diagonal orientation across cells so faceted slopes read as natural alpine triangles
            if (i + j) % 2 == 0:
                cell_tris = ((v00, v01, v11), (v00, v11, v10))
            else:
                cell_tris = ((v00, v01, v10), (v10, v01, v11))

            for a_i, b_i, c_i in cell_tris:
                pa, pb, pc = verts[a_i], verts[b_i], verts[c_i]
                nrm = np.cross(pb - pa, pc - pa)
                n_len = float(np.linalg.norm(nrm))
                ny = float(nrm[1] / n_len) if n_len > 1e-6 else 1.0
                avg_y = float((pa[1] + pb[1] + pc[1]) / 3.0)
                avg_x = float((pa[0] + pb[0] + pc[0]) / 3.0)
                local_ch = max(4.0, float(np.interp(avg_x, ctrl_x, ctrl_h)))
                h_rel = avg_y / local_ch

                # Lower snow apron blends seamlessly into snowfield; steep mid-faces expose cool slate rock;
                # upper ridges, shoulders & couloirs carry clean snow catching subtle warm dawn alpenglow
                snow_thresh = snowline_base + 0.13 * math.sin(avg_x * 0.09 + avg_y * 0.12)
                if j == 0 or (avg_y < 2.2 and j <= 1):
                    base_c = (218.0, 224.0, 236.0)
                elif h_rel < snow_thresh and ny < 0.76:
                    # Exposed alpine granite/slate face (cool blue-grey)
                    rock_t = _clamp(h_rel / max(0.15, snow_thresh), 0.0, 1.0)
                    base_c = (
                        _lerp(98.0, 128.0, rock_t),
                        _lerp(112.0, 140.0, rock_t),
                        _lerp(138.0, 164.0, rock_t),
                    )
                elif h_rel < snow_thresh + 0.16 and ny < 0.56:
                    # Frost-dusted steep granite ribs cutting through upper snowline
                    base_c = (154.0, 168.0, 190.0)
                else:
                    # Clean alpine snow & sunlit summit firn (bright base -> warm dawn sun tints lit faces)
                    crest_t = _clamp((h_rel - 0.30) / 0.70, 0.0, 1.0)
                    base_c = (
                        _lerp(222.0, 244.0, crest_t),
                        _lerp(228.0, 242.0, crest_t),
                        _lerp(240.0, 246.0, crest_t),
                    )
                cj = float(rng.uniform(-6.5, 6.5))
                tris.append((a_i, b_i, c_i))
                cols.append(
                    (
                        _clamp(base_c[0] + cj, 40.0, 244.0),
                        _clamp(base_c[1] + cj, 48.0, 244.0),
                        _clamp(base_c[2] + cj * 0.8, 64.0, 248.0),
                    )
                )

    mb.add_triangles(
        verts,
        np.array(tris, dtype=np.int32),
        np.array(cols, dtype=np.float32),
        bias=bias,
    )


def _build_biome_misty_forest() -> BiomeScene:
    """Biome 0: Pacific Northwest Misty Forest w/ watertight hero cedar bark fissure & lush floor."""
    mb = MeshBuilder()
    rng = np.random.default_rng(20101)

    # Higher-res undulating mossy forest floor (28x28)
    xs = np.linspace(-22.0, 22.0, 28, dtype=np.float32)
    zs = np.linspace(-18.0, 26.0, 28, dtype=np.float32)
    gx, gz = np.meshgrid(xs, zs, indexing="ij")
    h = _misty_forest_height(gx, gz).astype(np.float32)
    rgb_g = np.zeros((28, 28, 3), dtype=np.float32)
    rgb_g[:, :, 0] = 34.0 + 10.0 * np.sin(gx * 0.5)
    rgb_g[:, :, 1] = 64.0 + 14.0 * np.cos(gz * 0.4)
    rgb_g[:, :, 2] = 42.0 + 8.0 * np.sin((gx + gz) * 0.3)
    mb.add_terrain_grid(xs, zs, h, rgb_g)

    # Surrounding Pacific red cedar trunks + multi-layered drooping evergreen tiers anchored below terrain
    tree_coords = (
        (-8.5, 4.0), (-5.5, 9.5), (-11.0, 14.0), (-3.8, 16.5),
        (5.2, 5.5), (9.0, 10.0), (4.5, 14.5), (11.5, 16.0),
        (-7.5, -2.5), (7.2, -1.5), (-2.2, 20.0), (3.4, 21.5),
        (-13.5, 6.0), (13.2, 7.5), (-9.6, 19.2), (9.8, 19.8),
    )
    for tx, tz in tree_coords:
        th = float(rng.uniform(11.4, 16.4))
        tr = float(rng.uniform(0.54, 0.88))
        ty = float(_misty_forest_height(tx, tz))
        _add_organic_pine(
            mb,
            rng,
            tx,
            ty,
            tz,
            th,
            tr,
            (76, 52, 38),
            (28, 68, 48),
            n_tiers=6 if th > 13.6 else 5,
            add_lichen=True,
        )

    # Single watertight foreground ancient cedar trunk at (0.0, y, 5.5) with recessed bark fissure
    _add_hero_fissure_cedar(mb, rng, 0.0, 5.5)

    # Fallen mossy nurse logs anchored deeply into the undulating forest floor w/ shelf-fungi brackets
    nurse_logs = (
        ((-6.2, 2.2), (-4.0, 4.4), 0.34, True),
        ((2.3, 4.0), (5.1, 5.2), 0.38, True),
        ((-4.9, 7.8), (-2.6, 6.6), 0.35, True),
        ((4.2, 7.8), (6.8, 6.6), 0.30, False),
        ((-5.0, 12.2), (-2.4, 11.4), 0.32, False),
    )
    for (x0, z0), (x1, z1), lr, has_fungi in nurse_logs:
        pts_log: list[tuple[float, float, float]] = []
        rads_log: list[float] = []
        cols_log: list[tuple[float, float, float]] = []
        for si in range(5):
            u = si / 4.0
            lx = _lerp(x0, x1, u)
            lz = _lerp(z0, z1, u) + 0.14 * math.sin(u * math.pi)
            # Seat log deeper so bottom cylinder edge sinks cleanly below terrain (y_ground - epsilon)
            ly = float(_misty_forest_height(lx, lz)) + lr * 0.28
            pts_log.append((lx, ly, lz))
            rads_log.append(lr * _lerp(1.12, 0.72, u))
            if si < 4:
                cols_log.append((50, 74, 46) if si in (1, 2) else (70, 54, 38))
        mb.add_tube(pts_log, rads_log, 8, cols_log, cap_top=True, cap_bottom=True, rng=rng, color_jitter=6.0)
        if has_fungi:
            # Attach 4 small flat shelf-fungi brackets protruding from the camera-facing flank
            dx_l = x1 - x0
            dz_l = z1 - z0
            perp_ang = math.atan2(-dx_l, dz_l)
            if math.sin(perp_ang) > 0.0:
                perp_ang += math.pi
            for f_u, f_rad, f_dy in ((0.22, 0.22, 0.14), (0.34, 0.17, 0.02), (0.56, 0.24, 0.16), (0.72, 0.18, 0.06)):
                fx_b = _lerp(x0, x1, f_u) + math.cos(perp_ang) * (lr * 0.74)
                fz_b = _lerp(z0, z1, f_u) + 0.14 * math.sin(f_u * math.pi) + math.sin(perp_ang) * (lr * 0.74)
                fy_b = float(_misty_forest_height(fx_b, fz_b)) + lr * 0.30 + f_dy
                _add_shelf_fungi_bracket(mb, fx_b, fy_b, fz_b, perp_ang, f_rad, 0.065)

    # Forest floor fern & low sword-fern clusters sunk cleanly below terrain (breaking up grassy patches)
    fern_coords = (
        (-3.0, 2.4, 1.05), (2.9, 2.2, 0.95), (-4.6, 5.6, 1.15), (4.4, 4.2, 1.00),
        (-2.6, 7.6, 0.95), (2.8, 8.2, 1.10), (-1.9, 3.8, 0.85), (2.1, 3.9, 0.88),
        (-5.6, 8.2, 1.12), (5.8, 8.8, 1.05),
        # Extra low sword-fern clusters around nurse logs & open mossy patches
        (-3.6, 4.7, 0.82), (3.3, 3.5, 0.86), (3.8, 5.7, 0.92), (-2.1, 6.4, 0.78),
        (2.3, 6.4, 0.84), (-4.0, 9.6, 0.90), (4.1, 9.8, 0.88), (-1.3, 9.1, 0.80),
        (1.5, 9.3, 0.82), (-3.7, 1.3, 0.76), (3.5, 1.5, 0.78),
    )
    for fx, fz, fsc in fern_coords:
        _add_forest_fern_clump(mb, rng, fx, float(_misty_forest_height(fx, fz)), fz, scale=fsc)

    # Varied higher-poly mossy ground rocks sunk cleanly into the forest floor
    rock_specs = (
        (-3.5, 3.0, 0.92), (3.6, 2.6, 0.78), (-2.6, 8.8, 1.12), (2.8, 9.5, 0.88),
        (-1.8, 2.0, 0.52), (2.2, 1.8, 0.48), (-4.8, 6.8, 0.74), (4.7, 6.2, 0.68),
        (-0.9, 10.6, 0.82), (1.6, 11.4, 0.64),
    )
    for bx, bz, sc in rock_specs:
        by = float(_misty_forest_height(bx, bz))
        # Center slightly above ground so bottom vertices embed cleanly below terrain
        mb.add_subdivided_icosa(
            (bx, by + sc * 0.14, bz),
            (sc * 1.24, sc * 0.62, sc * 1.02),
            (54, 74, 58),
            subdivisions=1,
            rng=rng,
            jitter=0.18,
            color_jitter=10.0,
        )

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
        portal_approach_pos=np.array([0.0, 2.2, -0.4], dtype=np.float32),
        portal_target_pos=np.array([0.0, 2.2, 5.15], dtype=np.float32),
        portal_stop_pos=np.array([0.0, 2.2, 3.30], dtype=np.float32),
        portal_end_fov=30.0,
        wipe_rgb=(24, 14, 10),
        wipe_ring_rgb=(108, 68, 42),
        wipe_style="fissure",
    )


def _build_biome_red_canyon() -> BiomeScene:
    """Biome 1: Red Canyon Desert w/ towering distant mesas, dunes & watertight obsidian/quartz boulder."""
    mb = MeshBuilder()
    rng = np.random.default_rng(20202)

    # Non-uniform undulating terracotta sand dune floor (dense foreground, wide desert basin to distant cliffs)
    xs = np.unique(
        np.concatenate(
            (
                np.linspace(-48.0, -14.0, 9, dtype=np.float32),
                np.linspace(-14.0, 14.0, 22, dtype=np.float32),
                np.linspace(14.0, 48.0, 9, dtype=np.float32),
            )
        )
    )
    zs = np.unique(
        np.concatenate(
            (
                np.linspace(-18.0, -4.0, 7, dtype=np.float32),
                np.linspace(-4.0, 24.0, 22, dtype=np.float32),
                np.linspace(24.0, 68.0, 11, dtype=np.float32),
            )
        )
    )
    gx, gz = np.meshgrid(xs, zs, indexing="ij")
    h = _red_canyon_height(gx, gz).astype(np.float32)
    dune_crest = np.sin(gz * 0.42 + 0.65 * np.sin(gx * 0.20) + 0.16 * gx)
    rgb_g = np.zeros((len(xs), len(zs), 3), dtype=np.float32)
    rgb_g[:, :, 0] = np.clip(188.0 + 24.0 * dune_crest + 10.0 * np.cos(gx * 0.25), 140.0, 230.0)
    rgb_g[:, :, 1] = np.clip(104.0 + 22.0 * dune_crest + 8.0 * np.sin(gz * 0.30), 72.0, 146.0)
    rgb_g[:, :, 2] = np.clip(64.0 + 12.0 * dune_crest + 6.0 * np.cos(gx * 0.35), 42.0, 92.0)
    mb.add_terrain_grid(xs, zs, h, rgb_g, bias=0.55)

    # Welded eroded sandstone slot-canyon entry arch behind camera / framing exit at z=-3.5
    _add_sandstone_mesa(mb, rng, -4.4, -3.5, 2.2, 2.6, 9.2, yaw=0.18, sides=10, bias=-0.16)
    _add_sandstone_mesa(mb, rng, 4.4, -3.5, 2.2, 2.6, 9.4, yaw=-0.22, sides=10, bias=-0.16)
    arch_pts = np.array(
        [[-5.2, -5.2], [5.2, -5.0], [5.5, -2.0], [2.4, -1.6], [-2.6, -1.7], [-5.4, -2.2]],
        dtype=np.float32,
    )
    mb.add_polygon_prism(arch_pts, 7.2, 9.8, (186, 92, 56), (212, 122, 74), top_scale=0.86, rng=rng, bias=-0.16)

    # Balanced canyon cliff walls & distant wide-set mesas leaving generous blue sky above & through the arch
    mesa_specs = (
        (-28.5, 20.5, 9.6, 11.2, 15.2, 0.20),
        (30.0, 22.5, 10.0, 11.8, 16.0, -0.18),
        (-38.5, 48.0, 13.5, 14.0, 19.5, 0.30),
        (40.5, 50.5, 14.0, 14.5, 18.8, -0.25),
        (-27.5, 78.0, 13.5, 10.0, 14.8, 0.14),
        (29.5, 82.0, 14.5, 10.5, 15.6, -0.16),
        (2.5, 96.0, 11.0, 7.5, 8.8, 0.08),
    )
    for mx, mz, mrx, mrz, mh, myaw in mesa_specs:
        _add_sandstone_mesa(mb, rng, mx, mz, mrx, mrz, mh, yaw=myaw, sides=14, bias=-0.22)

    # Distant sculpted sandstone natural arch spanning the midground canyon gap
    _add_sandstone_arch(mb, rng)

    # Talus rubble fans & wind-drifted sand piles banking cleanly in the midground
    talus_fans = (
        (-13.8, 12.2, 3.6, 4.0, 1.45, 0.15),
        (14.2, 13.6, 3.8, 4.2, 1.55, -0.20),
        (-16.5, 25.0, 4.4, 4.6, 1.85, 0.30),
        (16.8, 26.2, 4.2, 4.5, 1.75, -0.25),
    )
    for tx, tz, trx, trz, tph, tyaw in talus_fans:
        _add_canyon_talus_fan(mb, rng, tx, tz, trx, trz, tph, yaw=tyaw)

    # Welded stratified sandstone rock outcrops flanking the canyon floor (zero seams / zero floor popping)
    outcrops = (
        (-6.2, 4.6, 1.35, 1.05, 1.45, 0.4),
        (6.4, 5.2, 1.55, 1.10, 1.65, -0.35),
        (-8.2, 12.5, 1.95, 1.45, 2.45, 0.25),
        (8.0, 13.4, 1.85, 1.30, 2.25, -0.45),
        (-4.6, 17.8, 1.50, 1.20, 1.85, 0.6),
        (4.8, 19.2, 1.75, 1.25, 2.05, -0.3),
    )
    for ox, oz, orx, orz, oh, oyaw in outcrops:
        oy = float(_red_canyon_height(ox, oz))
        ang = np.linspace(0.0, 2.0 * math.pi, 10, endpoint=False, dtype=np.float32) + oyaw
        rj = rng.uniform(0.78, 1.20, size=10).astype(np.float32)
        base_rel = np.stack((orx * rj * np.cos(ang), -orz * rj * np.sin(ang)), axis=1).astype(np.float32)
        c_xz = np.array([[ox, oz]], dtype=np.float32)
        mb.add_welded_strata(
            [c_xz + base_rel * 1.14, c_xz + base_rel * 0.94, c_xz + base_rel * 0.78, c_xz + base_rel * 0.56],
            [oy - 0.65, oy + oh * 0.42, oy + oh * 0.76, oy + oh],
            [(154, 68, 44), (186, 92, 54), (206, 118, 70)],
            top_rgb=(218, 136, 84),
            rng=rng,
            color_jitter=7.0,
            bias=-0.22,
        )

    # Fluted saguaro cacti with curved welded arms
    for sx, sz, sh, syaw in (
        (-5.8, 8.2, 2.85, 0.35),
        (6.4, 9.6, 3.15, -0.50),
        (-7.6, 14.5, 2.55, 0.72),
        (5.5, 15.6, 2.35, -0.25),
        (-4.5, 18.4, 2.65, 0.15),
    ):
        _add_saguaro(mb, rng, sx, float(_red_canyon_height(sx, sz)), sz, sh, yaw=syaw)

    # Denser branching desert scrub tufts anchored cleanly below sand surface
    scrub_coords = (
        (-4.2, 5.8), (4.4, 6.4), (-3.8, 10.6), (4.6, 11.2),
        (-5.2, 13.0), (3.4, 14.2), (-2.6, 4.4), (2.9, 9.4),
        (-1.8, 3.2), (2.2, 3.8), (-4.8, 8.6), (5.0, 8.0),
        (-2.2, 12.8), (1.8, 13.6),
    )
    for bx, bz in scrub_coords:
        by = float(_red_canyon_height(bx, bz))
        for twig in range(6):
            ta = twig * (2.0 * math.pi / 6.0) + float(rng.uniform(-0.28, 0.28))
            tr = float(rng.uniform(0.32, 0.62))
            th = float(rng.uniform(0.34, 0.66))
            scol = (84, 98, 54) if twig % 2 == 0 else (126, 110, 62)
            pts_t = [
                (bx, by - 0.14, bz),
                (bx + math.cos(ta) * tr * 0.55, by + th * 0.58, bz + math.sin(ta) * tr * 0.55),
                (bx + math.cos(ta) * tr, by + th, bz + math.sin(ta) * tr),
            ]
            mb.add_tube(pts_t, [0.065, 0.042, 0.014], 5, scol, bias=-0.12)

    # Low outer sand collar skirt (cap_top=False -> zero interior polygons popping through the boulder!)
    b_ground = float(_red_canyon_height(0.0, 7.0))
    berm_ang = np.linspace(0.0, 2.0 * math.pi, 14, endpoint=False, dtype=np.float32)
    berm_r = 2.50 * (1.0 + 0.10 * np.sin(berm_ang * 3.0) + rng.uniform(-0.05, 0.05, size=14)).astype(np.float32)
    berm_rel = np.stack((berm_r * np.cos(berm_ang), -berm_r * 0.88 * np.sin(berm_ang)), axis=1).astype(np.float32)
    berm_c = np.array([[0.0, 7.0]], dtype=np.float32)
    mb.add_welded_strata(
        [berm_c + berm_rel * 1.12, berm_c + berm_rel * 0.86],
        [b_ground - 0.36, b_ground + 0.12],
        [(186, 102, 60)],
        rng=rng,
        color_jitter=4.0,
        cap_top=False,
        bias=0.18,
    )
    _add_obsidian_quartz_boulder(mb, rng, 0.0, b_ground, 7.0)

    # Surrounding embedded obsidian & red-sandstone pebble clusters
    for p_i in range(18):
        pa = p_i * (2.0 * math.pi / 18.0) + float(rng.uniform(-0.18, 0.18))
        pr = float(rng.uniform(2.05, 3.55))
        px = math.cos(pa) * pr
        pz = 7.0 + math.sin(pa) * pr * 0.88
        py = float(_red_canyon_height(px, pz))
        psc = float(rng.uniform(0.15, 0.36))
        pcol = (50, 44, 66) if p_i % 3 == 0 else (158, 74, 46)
        mb.add_subdivided_icosa(
            (px, py + psc * 0.08, pz),
            (psc * 1.28, psc * 0.52, psc * 1.04),
            pcol,
            subdivisions=1,
            rng=rng,
            jitter=0.20,
            color_jitter=9.0,
            bias=-0.18,
        )

    return BiomeScene(
        biome_id="red_canyon",
        static_mesh=mb.compile(),
        sky_top=(48, 86, 148),
        sky_horizon=(228, 152, 92),
        fog_rgb=(210, 134, 86),
        sun_dir=_unit(np.array([0.55, 0.68, 0.48], dtype=np.float32)),
        sun_color=np.array([1.05, 0.88, 0.68], dtype=np.float32),
        ambient_color=np.array([0.52, 0.40, 0.34], dtype=np.float32),
        fog_start=24.0,
        fog_span=88.0,
        exit_start_pos=np.array([0.0, 2.2, -5.2], dtype=np.float32),
        exit_hold_pos=np.array([0.0, 2.4, -0.5], dtype=np.float32),
        exit_look=np.array([0.0, 3.2, 14.0], dtype=np.float32),
        cam_angles=(
            (np.array([-2.1, 2.75, 0.2], dtype=np.float32), np.array([0.2, 3.35, 12.5], dtype=np.float32)),
            (np.array([2.2, 2.65, 0.6], dtype=np.float32), np.array([-0.2, 3.35, 12.0], dtype=np.float32)),
            (np.array([0.0, 3.35, -1.0], dtype=np.float32), np.array([0.0, 3.10, 11.5], dtype=np.float32)),
        ),
        portal_approach_pos=np.array([0.12, b_ground + 1.65, 1.8], dtype=np.float32),
        portal_target_pos=np.array([0.10, b_ground + 1.48, 5.65], dtype=np.float32),
        portal_stop_pos=np.array([0.16, b_ground + 1.66, 4.18], dtype=np.float32),
        portal_end_fov=26.0,
        pan_scale=0.14,
        bob_scale=0.06,
        yaw_pan_scale=0.55,
        wipe_rgb=(138, 202, 236),
        wipe_ring_rgb=(196, 234, 248),
        wipe_style="facet",
    )


def _build_biome_glacial_peak() -> BiomeScene:
    """Biome 2: Alpine Glacial Peak w/ sweeping diagonal ridge, warm dawn alpenglow & clean curved crevasse."""
    mb = MeshBuilder()
    rng = np.random.default_rng(20303)

    # Clean, wide, gently undulating snowfield (smooth graded spacing -> zero grid-band seams)
    xs = np.unique(
        np.concatenate(
            (
                np.linspace(-98.0, -14.0, 14, dtype=np.float32),
                np.linspace(-14.0, -5.8, 10, dtype=np.float32),
                np.linspace(-5.8, 3.8, 44, dtype=np.float32),
                np.linspace(3.8, 14.0, 10, dtype=np.float32),
                np.linspace(14.0, 98.0, 14, dtype=np.float32),
            )
        )
    )
    zs = np.unique(
        np.concatenate(
            (
                np.linspace(-16.0, 2.2, 8, dtype=np.float32),
                np.linspace(2.2, 9.8, 44, dtype=np.float32),
                np.linspace(9.8, 26.0, 10, dtype=np.float32),
                np.linspace(26.0, 92.0, 14, dtype=np.float32),
            )
        )
    )
    gx, gz = np.meshgrid(xs, zs, indexing="ij")
    h = _glacial_height(gx, gz).astype(np.float32)

    # Color each continuous snowfield/crevasse cell smoothly by distance into the curved J/C fissure
    cx_cell = 0.5 * (gx[:-1, :-1] + gx[1:, 1:])
    cz_cell = 0.5 * (gz[:-1, :-1] + gz[1:, 1:])
    dist_c, hw_c, zenv_c = _glacial_crevasse_metrics(cx_cell, cz_cell)
    ch_cell = 0.25 * (h[:-1, :-1] + h[1:, :-1] + h[:-1, 1:] + h[1:, 1:])

    nx, nz = h.shape
    rgb_g = np.zeros((nx, nz, 3), dtype=np.float32)
    # Clean sunlit snowfield (warm dawn sun tints lit swells gently; ambient keeps shadows cool cyan-blue)
    snow_r = 224.0 + 8.0 * np.cos(cx_cell * 0.11)
    snow_g = 230.0 + 6.0 * np.sin(cz_cell * 0.10)
    snow_b = np.full_like(cx_cell, 240.0)

    # Blend smoothly: outer snow -> cyan ice lip -> deep sapphire crevasse walls -> dark meltwater floor
    in_crevasse = zenv_c > 0.08
    rel_d = dist_c / np.maximum(0.22, hw_c + 0.10)
    lip_w = np.where(in_crevasse, np.clip(1.0 - (rel_d - 0.72) / 0.85, 0.0, 1.0) * zenv_c, 0.0)
    wall_w = np.where(in_crevasse, np.clip((0.18 - ch_cell) / 0.65, 0.0, 1.0) * zenv_c, 0.0)
    deep_w = np.where(in_crevasse, np.clip((-0.34 - ch_cell) / 0.42, 0.0, 1.0) * zenv_c, 0.0)

    # Mix snow -> cyan glacial ice -> deep sapphire wall -> dark meltwater
    r_c = snow_r * (1.0 - lip_w) + 142.0 * lip_w
    g_c = snow_g * (1.0 - lip_w) + 210.0 * lip_w
    b_c = snow_b * (1.0 - lip_w) + 240.0 * lip_w

    r_c = r_c * (1.0 - wall_w) + 56.0 * wall_w
    g_c = g_c * (1.0 - wall_w) + 136.0 * wall_w
    b_c = b_c * (1.0 - wall_w) + 196.0 * wall_w

    r_c = r_c * (1.0 - deep_w) + 10.0 * deep_w
    g_c = g_c * (1.0 - deep_w) + 40.0 * deep_w
    b_c = b_c * (1.0 - deep_w) + 68.0 * deep_w

    rgb_g[:-1, :-1, 0] = np.clip(r_c, 8.0, 240.0)
    rgb_g[:-1, :-1, 1] = np.clip(g_c, 28.0, 244.0)
    rgb_g[:-1, :-1, 2] = np.clip(b_c, 50.0, 248.0)
    mb.add_terrain_grid(xs, zs, h, rgb_g, bias=0.45)

    # Single clean non-overlapping meltwater surface strip following the exact curved J/C crevasse spine
    w_indices = range(3, len(_CREVASSE_PTS_XZ) - 3, 2)
    w_verts: list[np.ndarray] = []
    for k_i in w_indices:
        pt = _CREVASSE_PTS_XZ[k_i]
        nrm = _CREVASSE_NORMS_XZ[k_i]
        _, hw_v, _ = _glacial_crevasse_metrics(float(pt[0]), float(pt[1]))
        hw_in = max(0.18, float(hw_v) * 0.84)
        row_pts = []
        for frac_w in (-1.0, -0.42, 0.42, 1.0):
            wx = float(pt[0] + nrm[0] * hw_in * frac_w)
            wz = float(pt[1] + nrm[1] * hw_in * frac_w)
            row_pts.append([wx, -0.26, wz])
        w_verts.append(np.array(row_pts, dtype=np.float32))
    wv_all = np.vstack(w_verts)
    w_quads: list[tuple[int, int, int, int]] = []
    w_cols: list[tuple[float, float, float]] = []
    for i in range(len(w_verts) - 1):
        r0 = i * 4
        r1 = (i + 1) * 4
        w_quads.extend(((r0 + 0, r1 + 0, r1 + 1, r0 + 1), (r0 + 1, r1 + 1, r1 + 2, r0 + 2), (r0 + 2, r1 + 2, r1 + 3, r0 + 3)))
        w_cols.extend(((36.0, 128.0, 168.0), (14.0, 56.0, 92.0), (36.0, 128.0, 168.0)))
    mb.add_quads(wv_all, np.array(w_quads, dtype=np.int32), np.array(w_cols, dtype=np.float32), emissive=True, double_sided=True, bias=-0.06)

    # Jagged crystalline ice cave exit arch at z=-3.2 (welded faceted pillars + arch keystone)
    mb.add_tube(
        [(-3.3, -0.8, -3.2), (-2.9, 2.6, -3.2), (-2.1, 6.4, -3.2)],
        [2.05, 1.60, 1.12],
        8,
        (108, 178, 224),
        rng=rng,
        radial_jitter=0.14,
        color_jitter=8.0,
    )
    mb.add_tube(
        [(3.3, -0.8, -3.2), (2.9, 2.6, -3.2), (2.1, 6.4, -3.2)],
        [2.05, 1.60, 1.12],
        8,
        (102, 172, 220),
        rng=rng,
        radial_jitter=0.14,
        color_jitter=8.0,
    )
    arch_ice = np.array(
        [[-3.9, -4.6], [3.8, -4.5], [4.1, -1.8], [1.2, -1.5], [-1.5, -1.7], [-3.8, -2.0]],
        dtype=np.float32,
    )
    mb.add_polygon_prism(arch_ice, 5.4, 7.6, (120, 192, 232), (212, 228, 240), top_scale=0.84, rng=rng)

    # Connected, sweeping diagonal alpine massif pushed far back (leaving ~45% open dawn sky above)
    _add_alpine_ridge_massif(
        mb,
        rng,
        x_min=-170.0,
        x_max=170.0,
        z_front=86.0,
        z_crest=126.0,
        z_back=158.0,
        nx=45,
        nz_front=6,
        nz_back=2,
        crest_profile=[
            (-170.0, 24.0),
            (-134.0, 32.0),
            (-104.0, 41.0),
            (-82.0, 36.5),
            (-56.0, 49.5),
            (-36.0, 35.0),
            (-18.0, 29.0),
            (4.0, 21.0),
            (26.0, 13.0),
            (50.0, 6.0),
            (74.0, 4.4),
            (102.0, 9.0),
            (136.0, 15.5),
            (170.0, 17.5),
        ],
        buttresses=(
            (-96.0, 15.0, 6.0, 7.0),
            (-56.0, 14.5, 8.6, 10.5),
            (-22.0, 14.0, 5.8, 8.5),
            (6.0, 12.5, 4.0, 7.0),
            (122.0, 18.0, 3.2, -6.0),
        ),
        snowline_base=0.30,
        base_y=-2.4,
        bias=-0.42,
    )

    # Subtle distant misty horizon ridge visible gently through the low dawn saddle
    _add_alpine_ridge_massif(
        mb,
        rng,
        x_min=-150.0,
        x_max=190.0,
        z_front=148.0,
        z_crest=178.0,
        z_back=205.0,
        nx=25,
        nz_front=4,
        nz_back=1,
        crest_profile=[
            (-150.0, 22.0),
            (-40.0, 18.0),
            (26.0, 13.0),
            (68.0, 8.5),
            (108.0, 13.5),
            (152.0, 19.5),
            (190.0, 16.0),
        ],
        buttresses=((74.0, 22.0, 2.4, 5.0),),
        snowline_base=0.25,
        base_y=-2.8,
        bias=-0.46,
    )

    # Aim portal cleanly into the widest central curve of the J/C crevasse
    p_mid = _CREVASSE_PTS_XZ[17]
    return BiomeScene(
        biome_id="glacial_peak",
        static_mesh=mb.compile(),
        sky_top=(82, 128, 192),
        sky_horizon=(238, 196, 162),
        fog_rgb=(208, 194, 206),
        sun_dir=_unit(np.array([0.70, 0.50, 0.51], dtype=np.float32)),
        sun_color=np.array([1.14, 1.00, 0.86], dtype=np.float32),
        ambient_color=np.array([0.48, 0.62, 0.80], dtype=np.float32),
        fog_start=46.0,
        fog_span=195.0,
        exit_start_pos=np.array([0.0, 2.3, -4.8], dtype=np.float32),
        exit_hold_pos=np.array([0.0, 2.8, -0.2], dtype=np.float32),
        exit_look=np.array([-0.3, 3.0, 24.0], dtype=np.float32),
        cam_angles=(
            (np.array([-1.6, 3.05, -0.4], dtype=np.float32), np.array([-0.2, 3.15, 24.0], dtype=np.float32)),
            (np.array([1.5, 3.25, 0.0], dtype=np.float32), np.array([-0.5, 3.00, 24.0], dtype=np.float32)),
            (np.array([-0.4, 3.15, -0.8], dtype=np.float32), np.array([-0.5, 2.45, 16.0], dtype=np.float32)),
        ),
        portal_approach_pos=np.array([float(p_mid[0]) + 0.1, 2.8, float(p_mid[1]) - 3.2], dtype=np.float32),
        portal_target_pos=np.array([float(p_mid[0]), -0.30, float(p_mid[1])], dtype=np.float32),
        portal_stop_pos=np.array([float(p_mid[0]) + 0.05, 0.65, float(p_mid[1]) - 1.15], dtype=np.float32),
        portal_end_fov=38.0,
        pan_scale=0.10,
        bob_scale=0.04,
        yaw_pan_scale=0.75,
        wipe_rgb=(10, 34, 58),
        wipe_ring_rgb=(82, 204, 224),
        wipe_style="crack",
    )


def _add_sea_star(
    mb: MeshBuilder,
    cx: float,
    cz: float,
    radius: float,
    yaw: float,
    rgb: tuple[float, float, float],
) -> None:
    """Append a compact 5-armed low-poly starfish resting snugly on the seabed."""
    pts: list[tuple[float, float]] = []
    for k in range(10):
        ang = yaw + k * (math.pi / 5.0)
        r = radius if k % 2 == 0 else radius * 0.42
        pts.append((cx + math.cos(ang) * r, cz + math.sin(ang) * r))
    pts_arr = np.array(pts, dtype=np.float32)
    y0 = float(_kelp_seabed_height(cx, cz)) - 0.04
    mb.add_polygon_prism(
        pts_arr,
        y0,
        y0 + radius * 0.24,
        (rgb[0] * 0.82, rgb[1] * 0.82, rgb[2] * 0.82),
        rgb,
        top_scale=0.58,
        cap_top=True,
        bias=-0.38,
    )


def _add_sea_anemone(
    mb: MeshBuilder,
    rng: np.random.Generator,
    cx: float,
    cz: float,
    scale: float,
    base_rgb: tuple[float, float, float],
    tip_rgb: tuple[float, float, float],
) -> None:
    """Append a clustered sea anemone w/ squat buried column and radiating soft tentacles."""
    gy = float(_kelp_seabed_height(cx, cz))
    mb.add_cylinder(
        (cx, gy - 0.16, cz),
        (cx, gy + 0.18 * scale, cz),
        0.24 * scale,
        0.20 * scale,
        7,
        base_rgb,
        cap_top=True,
        bias=-0.22,
    )
    n_tent = 8
    yaw0 = float(rng.uniform(0.0, 2.0 * math.pi))
    for i in range(n_tent):
        ang = yaw0 + i * (2.0 * math.pi / n_tent) + float(rng.uniform(-0.18, 0.18))
        reach = float(rng.uniform(0.24, 0.42)) * scale
        th = float(rng.uniform(0.32, 0.50)) * scale
        ca, sa = math.cos(ang), math.sin(ang)
        p0 = (cx + ca * 0.10 * scale, gy + 0.14 * scale, cz + sa * 0.10 * scale)
        p1 = (cx + ca * reach * 0.65, gy + th * 0.72, cz + sa * reach * 0.65)
        p2 = (cx + ca * reach, gy + th, cz + sa * reach)
        mb.add_tube([p0, p1, p2], [0.048 * scale, 0.036 * scale, 0.020 * scale], 5, [base_rgb, tip_rgb], bias=-0.22)


def _add_coral_tuft(
    mb: MeshBuilder,
    rng: np.random.Generator,
    cx: float,
    ground_y: float,
    cz: float,
    rgb: tuple[float, float, float],
    scale: float = 1.0,
) -> None:
    """Append a branching low-poly underwater coral tuft anchored below seabed/reef."""
    n_arms = int(rng.integers(4, 7))
    yaw0 = float(rng.uniform(0.0, 2.0 * math.pi))
    for i in range(n_arms):
        ang = yaw0 + i * (2.0 * math.pi / n_arms) + float(rng.uniform(-0.25, 0.25))
        arm_h = float(rng.uniform(0.55, 1.05)) * scale
        spread = float(rng.uniform(0.28, 0.56)) * scale
        ca, sa = math.cos(ang), math.sin(ang)
        p_mid = (cx + ca * spread * 0.52, ground_y + arm_h * 0.54, cz + sa * spread * 0.52)
        p_tip = (cx + ca * spread, ground_y + arm_h, cz + sa * spread)
        mb.add_tube(
            [(cx, ground_y - 0.20, cz), p_mid, p_tip],
            [0.095 * scale, 0.072 * scale, 0.044 * scale],
            6,
            rgb,
            rng=rng,
            color_jitter=8.0,
            bias=-0.22,
        )
        # Small forked coral sub-tip
        sub_ang = ang + float(rng.uniform(-0.7, 0.7))
        p_sub = (
            p_mid[0] + math.cos(sub_ang) * spread * 0.45,
            p_mid[1] + arm_h * 0.36,
            p_mid[2] + math.sin(sub_ang) * spread * 0.45,
        )
        mb.add_tube([p_mid, p_sub], [0.056 * scale, 0.032 * scale], 5, rgb, rng=rng, color_jitter=8.0, bias=-0.22)


def _build_biome_kelp_ocean() -> BiomeScene:
    """Biome 3: Deep Kelp Forest / Ocean w/ rippled seabed, reef rocks, coral & smooth air-bubble vent."""
    mb = MeshBuilder()
    rng = np.random.default_rng(20404)

    # Higher-res sand-rippled turquoise-lit ocean seabed (32x32, positive bias prevents floor/rock popping)
    xs = np.linspace(-22.0, 22.0, 32, dtype=np.float32)
    zs = np.linspace(-16.0, 26.0, 32, dtype=np.float32)
    gx, gz = np.meshgrid(xs, zs, indexing="ij")
    h = _kelp_seabed_height(gx, gz).astype(np.float32)
    ripple_s = np.sin(gx * 1.45 + gz * 0.55)
    rgb_g = np.zeros((32, 32, 3), dtype=np.float32)
    rgb_g[:, :, 0] = 28.0 + 10.0 * np.sin(gx * 0.5) + 5.0 * ripple_s
    rgb_g[:, :, 1] = 86.0 + 16.0 * np.cos(gz * 0.4) + 8.0 * ripple_s
    rgb_g[:, :, 2] = 98.0 + 14.0 * np.sin(gz * 0.3) + 6.0 * ripple_s
    mb.add_terrain_grid(xs, zs, h, rgb_g, bias=0.55)

    # Higher-poly reef rocks deeply sunk below seabed with clean sort bias (zero floor popping)
    reef_rocks = (
        (-6.5, 4.5, 1.8), (6.8, 6.0, 2.1), (-8.5, 13.5, 2.4), (8.2, 14.0, 2.2),
        (-2.5, 16.0, 1.9), (3.0, 18.0, 2.0), (-3.8, 2.8, 1.05), (4.4, 3.2, 1.15),
        (-5.2, 9.0, 1.35), (5.4, 10.2, 1.45),
    )
    for rx, rz, rs in reef_rocks:
        ry = float(_kelp_seabed_height(rx, rz))
        mb.add_subdivided_icosa(
            (rx, ry + rs * 0.12, rz),
            (rs, rs * 0.62, rs * 0.90),
            (32, 82, 94),
            subdivisions=1,
            rng=rng,
            jitter=0.18,
            color_jitter=10.0,
            bias=-0.32,
        )

    # Branching coral tufts anchored onto seabed & reef ledges
    corals = (
        (-4.6, 4.4, (164, 92, 94), 0.95),
        (5.0, 5.2, (152, 106, 86), 1.05),
        (-3.2, 6.4, (74, 164, 152), 0.82),
        (3.4, 7.6, (176, 102, 114), 0.88),
        (-6.2, 11.4, (158, 96, 90), 1.10),
        (6.0, 11.8, (86, 174, 156), 1.05),
        (1.6, 5.4, (168, 114, 92), 0.72),
    )
    for cx, cz, ccol, csc in corals:
        _add_coral_tuft(mb, rng, cx, float(_kelp_seabed_height(cx, cz)), cz, ccol, scale=csc)

    # Small starfish & sea-anemone accents clustered snugly around foreground & midground reef rocks
    starfish_specs = (
        (-2.9, 3.1, 0.34, 0.4, (214, 96, 68)),
        (3.4, 3.6, 0.30, 1.3, (202, 82, 108)),
        (-5.2, 5.2, 0.36, 2.1, (218, 114, 72)),
        (5.5, 6.6, 0.32, 0.9, (208, 88, 96)),
        (-1.6, 4.4, 0.28, 1.8, (222, 108, 70)),
        (2.4, 5.9, 0.30, 2.6, (196, 78, 112)),
    )
    for sx, sz, srad, syaw, scol in starfish_specs:
        _add_sea_star(mb, sx, sz, srad, syaw, scol)

    anemone_specs = (
        (-3.2, 3.6, 0.85, (148, 68, 118), (218, 132, 188)),
        (3.7, 4.1, 0.92, (162, 84, 74), (232, 152, 112)),
        (-5.4, 4.0, 0.95, (142, 74, 128), (206, 136, 198)),
        (5.6, 5.4, 0.88, (156, 78, 92), (226, 138, 146)),
        (-4.1, 8.6, 0.96, (138, 76, 126), (198, 138, 196)),
        (4.3, 9.6, 0.90, (164, 88, 76), (228, 154, 114)),
    )
    for ax, az, asc, abcol, atcol in anemone_specs:
        _add_sea_anemone(mb, rng, ax, az, asc, abcol, atcol)

    # Welded multi-ring hydrothermal reef vent chimney at (0.0, y, 6.8)
    vy = float(_kelp_seabed_height(0.0, 6.8))
    v_ang = np.linspace(0.0, 2.0 * math.pi, 12, endpoint=False, dtype=np.float32)
    v_rj = (1.0 + 0.12 * np.cos(v_ang * 3.0) + rng.uniform(-0.06, 0.06, size=12)).astype(np.float32)
    v_rel = np.stack((v_rj * np.cos(v_ang), -v_rj * np.sin(v_ang)), axis=1).astype(np.float32)
    v_c = np.array([[0.0, 6.8]], dtype=np.float32)
    mb.add_welded_strata(
        [v_c + v_rel * 1.65, v_c + v_rel * 1.24, v_c + v_rel * 0.92, v_c + v_rel * 0.66],
        [vy - 0.65, vy + 0.42, vy + 1.02, vy + 1.52],
        [(30, 56, 68), (38, 66, 78), (44, 76, 88)],
        top_rgb=(22, 46, 58),
        rng=rng,
        color_jitter=6.0,
        bias=-0.34,
    )
    # Smooth 2-subdivision shimmering portal air bubble (320 facets)
    mb.add_subdivided_icosa(
        (0.0, 2.4, 6.8),
        (0.86, 0.86, 0.86),
        (132, 228, 236),
        subdivisions=2,
        rng=rng,
        jitter=0.025,
        color_jitter=10.0,
        emissive=True,
        bias=-0.22,
    )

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
        portal_approach_pos=np.array([0.0, 2.4, 1.8], dtype=np.float32),
        portal_target_pos=np.array([0.0, 2.4, 6.8], dtype=np.float32),
        portal_stop_pos=np.array([0.0, 2.4, 4.86], dtype=np.float32),
        portal_end_fov=34.0,
        wipe_rgb=(104, 212, 226),
        wipe_ring_rgb=(176, 242, 246),
        wipe_style="bubble",
    )


def _add_lava_stream_strip(
    mb: MeshBuilder,
    centerline: tuple[tuple[float, float, float], ...],
    y_surface: float,
    *,
    has_core: bool = True,
    sub_steps: int = 2,
    bias: float = -0.14,
) -> None:
    """Append a single-layer non-overlapping subdivided lava stream (outer/mid/core side-by-side)."""
    if len(centerline) < 2:
        return
    # Interpolate centerline into finer segments so triangles stay compact for clean Painter's sort
    dense: list[tuple[float, float, float]] = []
    for i in range(len(centerline) - 1):
        x0, z0, w0 = centerline[i]
        x1, z1, w1 = centerline[i + 1]
        for s in range(sub_steps):
            u = s / float(sub_steps)
            dense.append((_lerp(x0, x1, u), _lerp(z0, z1, u), _lerp(w0, w1, u)))
    dense.append(centerline[-1])

    n = len(dense)
    # Cross-stream fractional offsets (side-by-side non-overlapping quads at one exact Y!)
    if has_core:
        offsets = (-1.0, -0.72, -0.30, 0.30, 0.72, 1.0)
        band_cols = (
            (168.0, 42.0, 18.0),   # Outer cooling crimson
            (234.0, 96.0, 26.0),   # Molten orange
            (248.0, 182.0, 64.0),  # Incandescent gold core
            (234.0, 96.0, 26.0),   # Molten orange
            (168.0, 42.0, 18.0),   # Outer cooling crimson
        )
    else:
        offsets = (-1.0, -0.58, 0.58, 1.0)
        band_cols = (
            (168.0, 42.0, 18.0),
            (234.0, 96.0, 26.0),
            (168.0, 42.0, 18.0),
        )
    m = len(offsets)

    rows: list[np.ndarray] = []
    for i, (cx, cz, hw) in enumerate(dense):
        if i == 0:
            tx, tz = dense[1][0] - cx, dense[1][1] - cz
        elif i == n - 1:
            tx, tz = cx - dense[n - 2][0], cz - dense[n - 2][1]
        else:
            tx, tz = dense[i + 1][0] - dense[i - 1][0], dense[i + 1][1] - dense[i - 1][1]
        t_len = max(1e-5, math.hypot(tx, tz))
        nx, nz = -tz / t_len, tx / t_len
        row = np.array(
            [[cx + nx * hw * f, y_surface, cz + nz * hw * f] for f in offsets],
            dtype=np.float32,
        )
        rows.append(row)

    verts = np.vstack(rows)
    quads: list[tuple[int, int, int, int]] = []
    cols: list[tuple[float, float, float]] = []
    for i in range(n - 1):
        r0 = i * m
        r1 = (i + 1) * m
        for b_j in range(m - 1):
            # Upward +Y winding: check cross((r0+j+1)-(r0+j), (r1+j+1)-(r0+j))
            quads.append((r0 + b_j, r0 + b_j + 1, r1 + b_j + 1, r1 + b_j))
            cols.append(band_cols[b_j])
    mb.add_quads(verts, np.array(quads, dtype=np.int32), np.array(cols, dtype=np.float32), emissive=True, double_sided=True, bias=bias)


def _add_magma_vein_filament(
    mb: MeshBuilder,
    pts_xz: tuple[tuple[float, float], ...],
    w0: float,
    w1: float,
    *,
    y_offset: float = 0.055,
    sub_steps: int = 3,
    bias: float = -0.34,
) -> None:
    """Append a thin cooling magma vein filament offset cleanly above dark shoreline rocks."""
    if len(pts_xz) < 2:
        return
    dense: list[tuple[float, float, float]] = []
    n_seg = len(pts_xz) - 1
    for i in range(n_seg):
        x0, z0 = pts_xz[i]
        x1, z1 = pts_xz[i + 1]
        for s in range(sub_steps):
            u_loc = s / float(sub_steps)
            u_tot = (i + u_loc) / float(n_seg)
            dense.append((_lerp(x0, x1, u_loc), _lerp(z0, z1, u_loc), _lerp(w0, w1, u_tot)))
    dense.append((pts_xz[-1][0], pts_xz[-1][1], w1))

    n = len(dense)
    left_v: list[np.ndarray] = []
    right_v: list[np.ndarray] = []
    for i, (cx, cz, hw) in enumerate(dense):
        if i == 0:
            tx, tz = dense[1][0] - cx, dense[1][1] - cz
        elif i == n - 1:
            tx, tz = cx - dense[n - 2][0], cz - dense[n - 2][1]
        else:
            tx, tz = dense[i + 1][0] - dense[i - 1][0], dense[i + 1][1] - dense[i - 1][1]
        t_len = max(1e-5, math.hypot(tx, tz))
        nx, nz = -tz / t_len, tx / t_len
        lx, lz = cx - nx * hw, cz - nz * hw
        rx, rz = cx + nx * hw, cz + nz * hw
        ly = float(_volcanic_height(lx, lz)) + y_offset
        ry = float(_volcanic_height(rx, rz)) + y_offset
        left_v.append(np.array([lx, ly, lz], dtype=np.float32))
        right_v.append(np.array([rx, ry, rz], dtype=np.float32))

    verts = np.vstack(left_v + right_v).astype(np.float32)
    quads: list[tuple[int, int, int, int]] = []
    cols: list[tuple[float, float, float]] = []
    for i in range(n - 1):
        u = i / float(max(1, n - 2))
        quads.append((i, i + 1, n + i + 1, n + i))
        cols.append((_lerp(236.0, 146.0, u), _lerp(106.0, 38.0, u), _lerp(30.0, 18.0, u)))
    mb.add_quads(verts, np.array(quads, dtype=np.int32), np.array(cols, dtype=np.float32), emissive=True, double_sided=True, bias=bias)


def _add_lava_lit_rock(
    mb: MeshBuilder,
    rng: np.random.Generator,
    cx: float,
    cy: float,
    cz: float,
    scale: tuple[float, float, float],
    base_rgb: tuple[float, float, float],
) -> None:
    """Append a subdivided volcanic rock w/ warm orange lava under-lighting on lower lava-facing faces."""
    unit_v, faces_arr = _subdivide_icosa_unit(1)
    ax1 = _unit(rng.normal(size=3).astype(np.float32))
    ax2 = _unit(rng.normal(size=3).astype(np.float32))
    lump = 0.12 * np.sin(unit_v @ ax1 * 3.1) + 0.10 * np.cos(unit_v @ ax2 * 3.7)
    noise = rng.uniform(-0.08, 0.08, size=unit_v.shape[0]).astype(np.float32)
    unit_v = unit_v * (1.0 + lump + noise)[:, None]
    verts = unit_v * np.array(scale, dtype=np.float32)[None, :] + np.array([cx, cy, cz], dtype=np.float32)[None, :]

    v0 = verts[faces_arr[:, 0]]
    v1 = verts[faces_arr[:, 1]]
    v2 = verts[faces_arr[:, 2]]
    cents = (v0 + v1 + v2) / 3.0
    norms = np.cross(v1 - v0, v2 - v0)
    norms /= np.maximum(1e-6, np.linalg.norm(norms, axis=1, keepdims=True))

    # Proximity to the glowing lava channel + facing toward center magma stream & downward bounce
    d_ch = np.asarray(_volcanic_channel_dist(cents[:, 0], cents[:, 2]), dtype=np.float32)
    prox = np.exp(-np.maximum(0.0, d_ch) / 3.6)
    to_lava = np.stack((-cents[:, 0], np.full_like(cents[:, 1], -0.35), 5.8 - cents[:, 2]), axis=1)
    to_lava /= np.maximum(1e-6, np.linalg.norm(to_lava, axis=1, keepdims=True))
    face_w = np.clip(np.sum(norms * to_lava, axis=1) * 0.72 + (0.42 - norms[:, 1]) * 0.55, 0.0, 1.0)
    low_w = np.clip((cy + scale[1] * 0.35 - cents[:, 1]) / max(0.25, scale[1] * 1.1), 0.0, 1.0)
    glow = np.clip(prox * face_w * (0.45 + 0.55 * low_w), 0.0, 0.85)[:, None]

    base_arr = np.array(base_rgb, dtype=np.float32)[None, :] + rng.uniform(-7.0, 7.0, size=(faces_arr.shape[0], 3)).astype(np.float32)
    lava_rim = np.array([196.0, 82.0, 28.0], dtype=np.float32)[None, :]
    cols = np.clip(base_arr * (1.0 - glow) + lava_rim * glow, 16.0, 232.0)
    mb.add_triangles(verts, faces_arr, cols)


def _add_basalt_column_cluster(
    mb: MeshBuilder,
    rng: np.random.Generator,
    cx: float,
    cz: float,
    base_h: float,
) -> None:
    """Append a stepped hexagonal/polygonal columnar basalt sea stack w/ warm lava under-lighting."""
    col_specs = (
        (0.0, 0.0, 1.00, 0.78, 6),
        (-1.15, 0.62, 0.76, 0.70, 6),
        (1.15, 0.54, 0.70, 0.68, 6),
        (0.18, -1.12, 0.60, 0.66, 6),
        (-0.92, -0.78, 0.44, 0.60, 6),
        (1.05, -0.68, 0.36, 0.58, 7),
    )
    for dx, dz, h_mul, rad, sides in col_specs:
        px, pz = cx + dx, cz + dz
        ch = base_h * h_mul
        yaw = float(rng.uniform(0.0, math.pi / 3.0))
        ang = np.linspace(0.0, 2.0 * math.pi, sides, endpoint=False, dtype=np.float32) + yaw
        rj = rad * rng.uniform(0.93, 1.07, size=sides).astype(np.float32)
        base_rel = np.stack((rj * np.cos(ang), -rj * np.sin(ang)), axis=1).astype(np.float32)
        c_xz = np.array([[px, pz]], dtype=np.float32)
        # Welded 5-ring stepped hexagonal column: buried footing -> lava-lit lower base -> mid shaft -> bevel -> cap
        low_y = min(ch * 0.24, 1.85)
        bevel_y = max(low_y + 0.35, ch - 0.24)
        mid_y = max(low_y + 0.20, ch * 0.52)
        tilt_x = float(rng.uniform(-0.08, 0.08))
        tilt_z = float(rng.uniform(-0.08, 0.08))
        off_low = np.array([[tilt_x * 0.22, tilt_z * 0.22]], dtype=np.float32)
        off_mid = np.array([[tilt_x * 0.52, tilt_z * 0.52]], dtype=np.float32)
        off_top = np.array([[tilt_x, tilt_z]], dtype=np.float32)
        top_dy = rng.uniform(-0.06, 0.06, size=sides).astype(np.float32)
        shade = float(rng.uniform(-4.0, 8.0))
        # Warm orange rim/under-lighting tint on lower faces closest to the glowing magma stream
        d_col = float(_volcanic_channel_dist(px, pz))
        lava_prox = math.exp(-max(0.0, d_col - 1.0) / 7.5)
        low_col = (
            _clamp(38.0 + shade + 112.0 * lava_prox, 22.0, 198.0),
            _clamp(34.0 + shade + 36.0 * lava_prox, 20.0, 110.0),
            _clamp(44.0 + shade - 14.0 * lava_prox, 18.0, 72.0),
        )
        mid_col = (
            _clamp(42.0 + shade + 44.0 * lava_prox, 24.0, 148.0),
            _clamp(38.0 + shade + 14.0 * lava_prox, 22.0, 88.0),
            _clamp(50.0 + shade - 6.0 * lava_prox, 24.0, 78.0),
        )
        mb.add_welded_strata(
            [
                c_xz + base_rel * 1.08,
                c_xz + off_low + base_rel * 1.03,
                c_xz + off_mid + base_rel * 1.00,
                c_xz + off_top + base_rel * 0.96,
                c_xz + off_top + base_rel * 0.80,
            ],
            [-0.85, low_y, mid_y, bevel_y, ch + top_dy],
            [
                low_col,
                mid_col,
                (44.0 + shade, 40.0 + shade, 52.0 + shade),
                (58.0 + shade, 50.0 + shade, 60.0 + shade),
            ],
            top_rgb=(50.0 + shade, 44.0 + shade, 54.0 + shade),
            rng=rng,
            color_jitter=5.5,
            cap_top=True,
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
    """Append a higher-poly curved rainforest tree w/ 3D buttress roots & multi-lobe canopy."""
    lean_x = float(rng.uniform(-0.82, 0.82))
    lean_z = float(rng.uniform(-0.62, 0.62))
    bow_x = float(rng.uniform(-0.38, 0.38))
    bow_z = float(rng.uniform(-0.32, 0.32))
    bark_col = (34, 48, 46)
    bark_hi = (42, 56, 52)

    # Smooth 5-segment curved welded trunk (10 sides) sunk firmly below mossy floor
    t_fracs = (0.0, 0.16, 0.42, 0.72, 1.0)
    t_pts: list[tuple[float, float, float]] = []
    t_rads: list[float] = []
    t_cols: list[tuple[float, float, float]] = []
    for idx_f, u in enumerate(t_fracs):
        py = ground_y - 0.50 if u == 0.0 else ground_y + height * u
        bend = math.sin(u * math.pi)
        t_pts.append((tx + lean_x * u + bow_x * bend, py, tz + lean_z * u + bow_z * bend))
        t_rads.append(trunk_r * (1.42 if u == 0.0 else _lerp(1.06, 0.28, u)))
        if idx_f < len(t_fracs) - 1:
            t_cols.append(bark_col if u < 0.4 else bark_hi)
    mb.add_tube(t_pts, t_rads, 10, t_cols, rng=rng, radial_jitter=0.05, color_jitter=5.0, bias=-0.18)
    top_p = t_pts[-1]

    # 5 sculptural 3D buttress roots sweeping outward from trunk into the mossy floor
    n_roots = 5
    root_yaw = float(rng.uniform(0.0, 2.0 * math.pi))
    for r_i in range(n_roots):
        ra = root_yaw + r_i * (2.0 * math.pi / n_roots) + float(rng.uniform(-0.22, 0.22))
        reach = trunk_r * float(rng.uniform(2.2, 3.1))
        r_h = float(rng.uniform(2.0, 3.0))
        ca, sa = math.cos(ra), math.sin(ra)
        end_x = tx + ca * reach
        end_z = tz + sa * reach
        end_y = float(_rainforest_height(end_x, end_z)) - 0.42
        r_pts = [
            (tx + ca * (trunk_r * 0.42) + lean_x * 0.12, ground_y + r_h, tz + sa * (trunk_r * 0.42) + lean_z * 0.12),
            (tx + ca * (reach * 0.46), ground_y + r_h * 0.42, tz + sa * (reach * 0.46)),
            (tx + ca * (reach * 0.80), ground_y + 0.18, tz + sa * (reach * 0.80)),
            (end_x, end_y, end_z),
        ]
        mb.add_tube(r_pts, [trunk_r * 0.24, trunk_r * 0.34, trunk_r * 0.28, trunk_r * 0.16], 6, bark_col, rng=rng, color_jitter=5.0, bias=-0.18)

    # 4 curved forked upper boughs + organic multi-lobe canopy clusters
    bough_u = 0.62
    bough_base = (
        tx + lean_x * bough_u + bow_x * math.sin(bough_u * math.pi),
        ground_y + height * bough_u,
        tz + lean_z * bough_u + bow_z * math.sin(bough_u * math.pi),
    )
    b_yaw = float(rng.uniform(0.0, 2.0 * math.pi))
    for b_i in range(4):
        ba = b_yaw + b_i * (2.0 * math.pi / 4.0) + float(rng.uniform(-0.30, 0.30))
        b_len = float(rng.uniform(2.2, 3.5))
        b_rise = float(rng.uniform(1.6, 2.9))
        ca, sa = math.cos(ba), math.sin(ba)
        mid_b = (bough_base[0] + ca * b_len * 0.52, bough_base[1] + b_rise * 0.46, bough_base[2] + sa * b_len * 0.52)
        tip = (bough_base[0] + ca * b_len, bough_base[1] + b_rise, bough_base[2] + sa * b_len)
        mb.add_tube([bough_base, mid_b, tip], [trunk_r * 0.34, trunk_r * 0.22, trunk_r * 0.12], 6, bark_col)

        # Multi-lobe subdivided organic canopy cluster at each bough tip
        c_rx = float(rng.uniform(1.85, 2.85))
        c_ry = float(rng.uniform(0.90, 1.38))
        c_col = (
            float(16 + rng.uniform(-4, 8)),
            float(64 + rng.uniform(-8, 18)),
            float(58 + rng.uniform(-6, 14)),
        )
        mb.add_subdivided_icosa(
            (tip[0], tip[1] + 0.32, tip[2]),
            (c_rx, c_ry, c_rx * float(rng.uniform(0.84, 1.15))),
            c_col,
            subdivisions=1,
            rng=rng,
            jitter=0.18,
            color_jitter=8.0,
        )
        # Secondary layered canopy lobe slightly offset outward/upward
        mb.add_subdivided_icosa(
            (tip[0] + ca * 0.72, tip[1] + 0.78, tip[2] + sa * 0.72),
            (c_rx * 0.68, c_ry * 0.68, c_rx * 0.66),
            (_clamp(c_col[0] + 6.0, 8.0, 230.0), _clamp(c_col[1] + 10.0, 16.0, 230.0), _clamp(c_col[2] + 8.0, 16.0, 230.0)),
            subdivisions=1,
            rng=rng,
            jitter=0.18,
            color_jitter=8.0,
        )

    # Multi-lobe upper crown capping the main trunk
    crown_r = float(rng.uniform(2.5, 3.4))
    mb.add_subdivided_icosa(
        (top_p[0], top_p[1] - 0.18, top_p[2]),
        (crown_r, float(rng.uniform(1.15, 1.55)), crown_r * 0.94),
        (22, 78, 68),
        subdivisions=1,
        rng=rng,
        jitter=0.18,
        color_jitter=8.0,
    )


def _add_glowing_mushroom(
    mb: MeshBuilder,
    rng: np.random.Generator,
    mx: float,
    ground_y: float,
    mz: float,
    height: float,
    cap_r: float,
    tilt_x: float,
    tilt_z: float,
    col: tuple[float, float, float],
) -> None:
    """Append a higher-poly glowing mushroom with curved stem, smooth dome cap & faint gill underside."""
    # Curved 4-segment tapered stem (8 sides) seated cleanly below mossy floor
    stem_pts = [
        (mx, ground_y - 0.20, mz),
        (mx + tilt_x * 0.28, ground_y + height * 0.34, mz + tilt_z * 0.28),
        (mx + tilt_x * 0.72, ground_y + height * 0.70, mz + tilt_z * 0.72),
        (mx + tilt_x, ground_y + height, mz + tilt_z),
    ]
    stem_rads = [cap_r * 0.26, cap_r * 0.21, cap_r * 0.17, cap_r * 0.15]
    mb.add_tube(stem_pts, stem_rads, 8, (44, 84, 82), rng=rng, color_jitter=5.0, bias=-0.24)

    sx, sy, sz = stem_pts[-1]
    sides = 12
    ang = np.linspace(0.0, 2.0 * math.pi, sides, endpoint=False, dtype=np.float32)
    rj = (1.0 + 0.06 * np.sin(ang * 3.0 + float(rng.uniform(0.0, 6.2))) + rng.uniform(-0.04, 0.04, size=sides)).astype(np.float32)
    base_rel = np.stack((rj * np.cos(ang), -rj * np.sin(ang)), axis=1).astype(np.float32)
    c_xz = np.array([[sx, sz]], dtype=np.float32)

    # Smooth 5-ring rounded dome cap (welded continuous strata: brim -> lower dome -> mid dome -> upper dome -> crown)
    cap_h = cap_r * 0.62
    ring_scales = (1.00, 0.94, 0.76, 0.48, 0.16)
    ring_y_offs = (-0.04, cap_h * 0.24, cap_h * 0.56, cap_h * 0.84, cap_h)
    brim_dy = rng.uniform(-0.03, 0.03, size=sides).astype(np.float32)
    ring_pts = [c_xz + base_rel * (cap_r * sc) for sc in ring_scales]
    ring_ys: list[float | np.ndarray] = [
        sy + ring_y_offs[0] + brim_dy,
        sy + ring_y_offs[1],
        sy + ring_y_offs[2],
        sy + ring_y_offs[3],
        sy + ring_y_offs[4],
    ]
    col_hi = (min(242.0, col[0] + 16.0), min(242.0, col[1] + 14.0), min(244.0, col[2] + 12.0))
    col_top = (min(246.0, col[0] + 28.0), min(246.0, col[1] + 24.0), min(248.0, col[2] + 18.0))
    mb.add_welded_strata(
        ring_pts,
        ring_ys,
        [col, col, col_hi, col_top],
        top_rgb=col_top,
        rng=rng,
        color_jitter=6.0,
        cap_top=True,
        emissive=True,
    )

    # Faint glowing gill underside recessed slightly below the dome brim (clean outward -Y normals)
    gill_col = (
        _clamp(col[0] * 0.62 + 16.0, 18.0, 220.0),
        _clamp(col[1] * 0.68 + 18.0, 24.0, 228.0),
        _clamp(col[2] * 0.72 + 20.0, 28.0, 232.0),
    )
    mb.add_welded_strata(
        [c_xz + base_rel * (cap_r * 0.20), c_xz + base_rel * (cap_r * 0.94)],
        [sy - 0.01, sy - 0.055 + brim_dy * 0.7],
        [gill_col],
        cap_top=False,
        emissive=True,
        double_sided=True,
    )


def _add_arched_fern_frond(
    mb: MeshBuilder,
    base_pos: tuple[float, float, float],
    tip_pos: tuple[float, float, float],
    arch_height: float,
    max_leaflet_len: float,
    *,
    n_segments: int = 14,
    stem_rgb: tuple[float, float, float] = (28, 114, 82),
    leaf_rgb: tuple[float, float, float] = (38, 148, 102),
    bias: float = 0.0,
) -> None:
    """Append a welded arched fern frond with smooth tapered spine & denser curved angled leaflets."""
    p0 = np.array(base_pos, dtype=np.float32)
    p2 = np.array(tip_pos, dtype=np.float32)
    p1 = (p0 + p2) * 0.5 + np.array([0.0, arch_height, 0.0], dtype=np.float32)

    pts: list[np.ndarray] = []
    rads: list[float] = []
    for i in range(n_segments + 1):
        u = i / float(n_segments)
        pt = ((1.0 - u) ** 2) * p0 + 2.0 * (1.0 - u) * u * p1 + (u ** 2) * p2
        pts.append(pt.astype(np.float32))
        rads.append(_lerp(0.115, 0.020, u ** 0.85))

    # Single continuous welded tapered spine (zero segment seams!)
    mb.add_tube([tuple(p) for p in pts], rads, 6, stem_rgb, cap_top=True, bias=bias)

    # Denser paired curved 2-segment angled leaflets framing the raindrop portal cleanly
    world_up = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    for i in range(1, n_segments):
        u0 = i / float(n_segments)
        u1 = (i + 1) / float(n_segments)
        a, b = pts[i], pts[i + 1]
        um = 0.5 * (u0 + u1)
        env = math.sin(math.pi * _clamp(um, 0.06, 0.97)) ** 0.68
        l_len = max_leaflet_len * env
        l_wid = l_len * 0.32
        fwd = _unit(b - a)
        side = _unit(np.cross(fwd, world_up))
        if float(np.linalg.norm(side)) < 0.2:
            side = np.array([1.0, 0.0, 0.0], dtype=np.float32)
        up_l = _unit(np.cross(side, fwd))
        mid = 0.5 * (a + b)
        for sign in (-1.0, 1.0):
            l_dir = _unit(side * (0.84 * sign) + fwd * 0.46 - up_l * 0.16)
            base_a = mid - fwd * (l_wid * 0.36) + side * (0.03 * sign)
            base_b = mid + fwd * (l_wid * 0.50) + side * (0.03 * sign)
            mid_a = mid + l_dir * (l_len * 0.52) - fwd * (l_wid * 0.24) + up_l * (l_len * 0.08)
            mid_b = mid + l_dir * (l_len * 0.52) + fwd * (l_wid * 0.30) + up_l * (l_len * 0.08)
            tip = mid + l_dir * l_len - up_l * (l_len * 0.10)
            verts = np.vstack((base_a, base_b, mid_a, mid_b, tip)).astype(np.float32)
            faces = np.array([[0, 1, 3], [0, 3, 2], [2, 3, 4]], dtype=np.int32)
            l_col = (
                _clamp(leaf_rgb[0] + um * 20.0, 0.0, 235.0),
                _clamp(leaf_rgb[1] + um * 26.0, 0.0, 235.0),
                _clamp(leaf_rgb[2] + um * 16.0, 0.0, 235.0),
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
    """Append a higher-poly savanna acacia with curved slender trunk, secondary forks & layered pads."""
    bark_col = (68, 46, 30)
    lean_x = float(rng.uniform(-0.62, 0.62)) * scale
    lean_z = float(rng.uniform(-0.42, 0.42)) * scale
    bow_x = float(rng.uniform(-0.28, 0.28)) * scale
    bow_z = float(rng.uniform(-0.24, 0.24)) * scale
    fork_y = ground_y + height * 0.48

    # Slender gently curved 4-node welded trunk sunk below rolling steppe terrain
    t_pts = [
        (ax, ground_y - 0.42, az),
        (ax + lean_x * 0.18 + bow_x * 0.65, ground_y + height * 0.16, az + lean_z * 0.18 + bow_z * 0.65),
        (ax + lean_x * 0.40 + bow_x * 0.85, ground_y + height * 0.34, az + lean_z * 0.40 + bow_z * 0.85),
        (ax + lean_x * 0.56, fork_y, az + lean_z * 0.56),
    ]
    mb.add_tube(t_pts, [0.25 * scale, 0.18 * scale, 0.145 * scale, 0.125 * scale], 8, bark_col, rng=rng, color_jitter=5.0)
    fork_p = t_pts[-1]

    # 4 primary spreading forks each splitting into 2 secondary sub-forks holding fuller layered canopy pads
    n_branches = 4
    base_yaw = float(rng.uniform(0.0, 2.0 * math.pi))
    for b_i in range(n_branches):
        ang = base_yaw + b_i * (2.0 * math.pi / n_branches) + float(rng.uniform(-0.32, 0.32))
        spread = float(rng.uniform(1.35, 2.35)) * scale
        tip_y = ground_y + height * float(rng.uniform(0.84, 1.04))
        mid_b = (
            fork_p[0] + math.cos(ang) * spread * 0.56,
            _lerp(fork_y, tip_y, 0.56),
            fork_p[2] + math.sin(ang) * spread * 0.56,
        )
        mb.add_tube([fork_p, mid_b], [0.105 * scale, 0.068 * scale], 6, bark_col, cap_top=False)

        # Two secondary sub-forks radiating from mid_b
        for s_sign in (-1.0, 1.0):
            s_ang = ang + s_sign * float(rng.uniform(0.32, 0.58))
            s_spread = spread * float(rng.uniform(0.55, 0.80))
            s_tip = (
                mid_b[0] + math.cos(s_ang) * s_spread,
                tip_y + float(rng.uniform(-0.18, 0.24)) * scale,
                mid_b[2] + math.sin(s_ang) * s_spread,
            )
            mb.add_tube([mid_b, s_tip], [0.064 * scale, 0.032 * scale], 5, bark_col)

        # Fuller multi-layered 12-sided beveled flat canopy pad bridging the fork crown
        crown_c = (
            fork_p[0] + math.cos(ang) * spread * 1.05,
            tip_y,
            fork_p[2] + math.sin(ang) * spread * 1.05,
        )
        c_sides = 12
        c_ang = np.linspace(0.0, 2.0 * math.pi, c_sides, endpoint=False, dtype=np.float32) + float(rng.uniform(-0.2, 0.2))
        c_rad = float(rng.uniform(1.65, 2.45)) * scale * (1.0 + 0.16 * np.sin(c_ang * 3.0) + rng.uniform(-0.08, 0.08, size=c_sides)).astype(np.float32)
        c_rel = np.stack((c_rad * np.cos(c_ang), -c_rad * 0.84 * np.sin(c_ang)), axis=1).astype(np.float32)
        c_xz = np.array([[crown_c[0], crown_c[2]]], dtype=np.float32)
        pad_h = float(rng.uniform(0.30, 0.48)) * scale
        shade = float(rng.uniform(-10.0, 12.0))
        low_col = (_clamp(70 + shade, 40, 125), _clamp(64 + shade, 38, 115), _clamp(30 + shade * 0.5, 18, 60))
        mid_col = (_clamp(92 + shade, 50, 145), _clamp(82 + shade, 46, 130), _clamp(38 + shade * 0.5, 22, 70))
        top_col = (_clamp(112 + shade, 60, 162), _clamp(98 + shade, 54, 148), _clamp(46 + shade * 0.5, 26, 78))
        # Welded 3-ring flat umbrella crown with sealed shaded underside (no sky peeking from below!)
        mb.add_welded_strata(
            [c_xz + c_rel * 0.72, c_xz + c_rel * 1.00, c_xz + c_rel * 0.82],
            [crown_c[1] - 0.10 * scale, crown_c[1] + pad_h * 0.35, crown_c[1] + pad_h],
            [low_col, mid_col],
            top_rgb=top_col,
            rng=rng,
            color_jitter=6.0,
            cap_top=True,
            cap_bottom=True,
            bottom_rgb=(_clamp(low_col[0] * 0.72, 24, 96), _clamp(low_col[1] * 0.72, 22, 90), _clamp(low_col[2] * 0.72, 12, 48)),
        )
        # Offset smaller upper canopy tuft for lush multi-layered acacia silhouette
        u_off = np.array([[float(rng.uniform(-0.35, 0.35)) * scale, float(rng.uniform(-0.30, 0.30)) * scale]], dtype=np.float32)
        mb.add_welded_strata(
            [c_xz + u_off + c_rel * 0.62, c_xz + u_off + c_rel * 0.46],
            [crown_c[1] + pad_h * 0.88, crown_c[1] + pad_h * 1.48],
            [mid_col],
            top_rgb=top_col,
            rng=rng,
            color_jitter=5.0,
            cap_top=True,
            cap_bottom=True,
            bottom_rgb=low_col,
        )


def _build_biome_volcanic_coast() -> BiomeScene:
    """Biome 4: Volcanic Basalt Coast w/ non-overlapping lava stream, 3D crust islands & hex sea stacks."""
    mb = MeshBuilder()
    rng = np.random.default_rng(20505)

    # Non-uniformly refined 38x38 volcanic basalt shore sealing tightly against the lava channels
    xs = np.unique(
        np.concatenate(
            (
                np.linspace(-24.0, -5.0, 9, dtype=np.float32),
                np.linspace(-5.0, 5.0, 20, dtype=np.float32),
                np.linspace(5.0, 24.0, 9, dtype=np.float32),
            )
        )
    )
    zs = np.unique(
        np.concatenate(
            (
                np.linspace(-16.0, 1.8, 9, dtype=np.float32),
                np.linspace(1.8, 10.6, 20, dtype=np.float32),
                np.linspace(10.6, 28.0, 9, dtype=np.float32),
            )
        )
    )
    gx, gz = np.meshgrid(xs, zs, indexing="ij")
    h = _volcanic_height(gx, gz).astype(np.float32)
    d_ch_g = np.asarray(_volcanic_channel_dist(gx, gz), dtype=np.float32)
    lava_bank_glow = np.exp(-np.maximum(0.0, d_ch_g) ** 2 / 2.2)
    rgb_g = np.zeros((len(xs), len(zs), 3), dtype=np.float32)
    rgb_g[:, :, 0] = np.clip(36.0 + 10.0 * np.sin(gz * 0.3) + 84.0 * lava_bank_glow, 20.0, 178.0)
    rgb_g[:, :, 1] = np.clip(28.0 + 7.0 * np.cos(gx * 0.3) + 26.0 * lava_bank_glow, 18.0, 92.0)
    rgb_g[:, :, 2] = np.clip(44.0 + 10.0 * np.sin(gx * 0.35) - 16.0 * lava_bank_glow, 18.0, 74.0)
    mb.add_terrain_grid(xs, zs, h, rgb_g, bias=0.28)

    # Stepped hexagonal/polygonal basalt sea stacks with beveled tops
    stack_clusters = (
        (-7.5, 8.0, 9.0), (-4.2, 13.5, 11.5), (5.5, 9.0, 10.2),
        (9.0, 15.0, 12.5), (-11.0, 17.5, 13.0), (0.8, 18.5, 11.0),
    )
    for cx, cz, ch in stack_clusters:
        _add_basalt_column_cluster(mb, rng, cx, cz, ch)

    # Single-layer, non-overlapping branching molten lava stream (outer/mid/core side-by-side at y=-0.22)
    main_stream = (
        (-1.15, 2.5, 0.58), (-0.55, 3.7, 0.90), (0.18, 4.9, 1.28),
        (-0.08, 6.2, 1.62), (0.45, 7.5, 1.20), (0.10, 8.7, 0.74), (-0.45, 9.8, 0.42),
    )
    _add_lava_stream_strip(mb, main_stream, -0.22, has_core=True, sub_steps=2, bias=-0.18)

    # Tributaries start cleanly at outer main-stream rim and sit 0.025 lower so zero coplanar overlap
    trib_left = ((-0.65, 4.55, 0.54), (-1.55, 4.20, 0.46), (-2.58, 3.72, 0.34), (-3.55, 3.22, 0.20))
    trib_right = ((0.88, 5.75, 0.58), (1.72, 5.45, 0.48), (2.72, 4.92, 0.36), (3.65, 4.50, 0.20))
    trib_rear = ((-0.95, 6.85, 0.54), (-1.68, 7.38, 0.44), (-2.54, 8.12, 0.30), (-3.35, 8.80, 0.18))
    trib_spur = ((0.88, 7.52, 0.44), (1.58, 7.88, 0.34), (2.38, 8.42, 0.20))
    for trib in (trib_left, trib_right, trib_rear, trib_spur):
        _add_lava_stream_strip(mb, trib, -0.245, has_core=False, sub_steps=2, bias=-0.14)

    # Thin cooling magma vein filaments branching delicately along open dark shoreline rock faces
    magma_veins = (
        ((-1.05, 3.35), (-1.78, 3.68), (-2.42, 4.10), (-2.88, 4.48)),
        ((-1.78, 3.68), (-2.05, 3.22), (-2.28, 2.86)),
        ((0.95, 4.42), (1.72, 4.18), (2.34, 3.85), (2.78, 3.62)),
        ((1.72, 4.18), (2.26, 4.55), (2.74, 4.86)),
        ((-1.55, 6.72), (-2.28, 7.10), (-2.88, 7.42)),
        ((1.62, 7.35), (2.34, 7.62), (2.92, 7.85)),
    )
    for v_i, v_pts in enumerate(magma_veins):
        w_start = 0.072 if v_i % 2 == 0 else 0.050
        _add_magma_vein_filament(mb, v_pts, w_start, 0.020, y_offset=0.052, sub_steps=3, bias=-0.06)

    # Raised 3D extruded cooled basalt crust islands w/ glowing orange lava under-lit rims
    crust_islands = (
        (np.array([[-0.56, 5.32], [0.08, 5.22], [0.26, 5.74], [-0.34, 5.94], [-0.70, 5.64]], dtype=np.float32), 0.12, 0.22),
        (np.array([[0.22, 6.36], [0.78, 6.28], [0.88, 6.78], [0.38, 6.96], [0.08, 6.66]], dtype=np.float32), 0.14, 0.24),
        (np.array([[-0.92, 6.16], [-0.36, 6.06], [-0.24, 6.54], [-0.76, 6.70]], dtype=np.float32), 0.10, 0.18),
        (np.array([[-0.24, 3.82], [0.22, 3.78], [0.28, 4.24], [-0.28, 4.30]], dtype=np.float32), 0.10, 0.18),
        (np.array([[0.10, 7.60], [0.60, 7.54], [0.68, 8.00], [0.16, 8.08]], dtype=np.float32), 0.11, 0.20),
    )
    for c_pts, y_rim, y_cap in crust_islands:
        c_mean = np.mean(c_pts, axis=0, keepdims=True)
        rel = c_pts - c_mean
        # 3 welded rings: submerged wide base (-0.50) -> lava-lit warm orange flank -> beveled cooled top cap
        mb.add_welded_strata(
            [c_mean + rel * 1.16, c_mean + rel * 0.94, c_mean + rel * 0.72],
            [-0.50, y_rim, y_cap],
            [(156, 64, 24), (72, 42, 42)],
            top_rgb=(42, 36, 44),
            rng=rng,
            color_jitter=5.0,
            cap_top=True,
            bias=-0.42,
        )

    # Low stepped hexagonal basalt shore boulders & broken columns w/ warm lava rim lighting
    for bx, bz, bh in ((-3.5, 5.8, 1.15), (-2.8, 6.2, 0.76), (3.4, 6.6, 1.28), (2.7, 7.0, 0.84), (-2.4, 8.9, 0.98)):
        ang = np.linspace(0.0, 2.0 * math.pi, 6, endpoint=False, dtype=np.float32) + float(rng.uniform(0.0, 1.0))
        rel_h = np.stack((0.56 * np.cos(ang), -0.56 * np.sin(ang)), axis=1).astype(np.float32)
        c_h = np.array([[bx, bz]], dtype=np.float32)
        low_band_y = min(bh * 0.46, 0.34)
        mb.add_welded_strata(
            [c_h + rel_h * 1.10, c_h + rel_h * 1.03, c_h + rel_h * 0.96, c_h + rel_h * 0.78],
            [-0.65, low_band_y, bh - 0.14, bh],
            [(146, 60, 26), (76, 44, 44), (54, 46, 56)],
            top_rgb=(48, 42, 52),
            rng=rng,
            color_jitter=5.0,
            bias=-0.34,
        )

    # Higher-poly volcanic shore rocks anchored cleanly into the basalt shore w/ orange lava rim-light
    volc_rocks = (
        (-3.2, 2.5, 0.62), (2.8, 3.2, 0.68), (-4.4, 5.2, 0.82), (4.2, 5.8, 0.88),
        (-3.8, 7.8, 0.74), (3.6, 8.2, 0.78), (-1.8, 10.6, 0.86), (1.9, 10.8, 0.72),
    )
    for rx, rz, rsc in volc_rocks:
        ry = float(_volcanic_height(rx, rz))
        _add_lava_lit_rock(
            mb,
            rng,
            rx,
            ry + rsc * 0.14,
            rz,
            (rsc * 1.28, rsc * 0.62, rsc * 1.04),
            (42, 36, 46),
        )

    # Hero floating glowing volcanic ember at (0.0, 2.6, 6.2) — single watertight 320-tri faceted ember
    mb.add_subdivided_icosa(
        (0.0, 2.6, 6.2),
        (0.54, 0.56, 0.54),
        (246, 186, 62),
        subdivisions=2,
        rng=rng,
        jitter=0.11,
        color_jitter=18.0,
        emissive=True,
        bias=-0.22,
    )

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
        exit_start_pos=np.array([0.0, 5.4, -3.2], dtype=np.float32),
        exit_hold_pos=np.array([0.0, 3.1, -1.8], dtype=np.float32),
        exit_look=np.array([0.0, 2.2, 8.2], dtype=np.float32),
        exit_start_fov=66.0,
        cam_angles=(
            (np.array([-5.2, 3.4, -0.5], dtype=np.float32), np.array([0.5, 2.8, 10.0], dtype=np.float32)),
            (np.array([5.4, 2.9, 0.5], dtype=np.float32), np.array([-0.5, 3.0, 11.0], dtype=np.float32)),
            (np.array([0.0, 4.4, -2.2], dtype=np.float32), np.array([0.0, 2.4, 8.5], dtype=np.float32)),
        ),
        portal_approach_pos=np.array([0.0, 2.6, 1.8], dtype=np.float32),
        portal_target_pos=np.array([0.0, 2.6, 6.2], dtype=np.float32),
        portal_stop_pos=np.array([0.0, 2.6, 4.94], dtype=np.float32),
        portal_end_fov=34.0,
        wipe_rgb=(238, 186, 62),
        wipe_ring_rgb=(252, 228, 126),
        wipe_style="ember",
    )


def _add_teardrop_portal(
    mb: MeshBuilder,
    cx: float,
    cy: float,
    cz: float,
    radius: float,
    height: float,
    rgb: tuple[float, float, float],
) -> None:
    """Append a smooth watertight 3D golden raindrop mesh of revolution (16 sides x 10 rings)."""
    sides = 16
    ang = np.linspace(0.0, 2.0 * math.pi, sides, endpoint=False, dtype=np.float32)
    ca, sa = np.cos(ang), -np.sin(ang)
    # Profile from bottom apex (u=0) through plump belly (u=0.32) to tapered hanging top tip (u=1)
    u_vals = (0.02, 0.12, 0.24, 0.36, 0.50, 0.64, 0.78, 0.90, 0.98)
    ring_pts: list[np.ndarray] = []
    ring_ys: list[float] = []
    band_rgbs: list[tuple[float, float, float]] = []
    for idx_u, u in enumerate(u_vals):
        # Teardrop curve: sin(pi*u) modulated by (1 - 0.58*u) for classic plump base & pointed apex
        r_u = radius * math.sin(math.pi * u) * (1.08 - 0.52 * u)
        ring_pts.append(np.stack((cx + r_u * ca, cz + r_u * sa), axis=1).astype(np.float32))
        ring_ys.append(cy + (u - 0.44) * height)
        if idx_u < len(u_vals) - 1:
            glow = 0.88 + 0.18 * math.sin(math.pi * u)
            band_rgbs.append(
                (
                    _clamp(rgb[0] * glow, 0.0, 248.0),
                    _clamp(rgb[1] * glow, 0.0, 236.0),
                    _clamp(rgb[2] * glow, 0.0, 140.0),
                )
            )
    mb.add_welded_strata(
        ring_pts,
        ring_ys,
        band_rgbs,
        top_rgb=(248, 226, 114),
        bottom_rgb=(228, 178, 58),
        cap_top=True,
        cap_bottom=True,
        emissive=True,
        bias=-0.30,
    )


def _build_biome_biolum_rainforest() -> BiomeScene:
    """Biome 5: Bioluminescent Rainforest w/ curved buttress trees, dome mushrooms & arched fern."""
    mb = MeshBuilder()
    rng = np.random.default_rng(20606)

    # Higher-res mossy nocturnal rainforest floor (28x28, positive bias prevents rock/floor clipping!)
    xs = np.linspace(-22.0, 22.0, 28, dtype=np.float32)
    zs = np.linspace(-16.0, 26.0, 28, dtype=np.float32)
    gx, gz = np.meshgrid(xs, zs, indexing="ij")
    h = _rainforest_height(gx, gz).astype(np.float32)
    rgb_g = np.zeros((28, 28, 3), dtype=np.float32)
    rgb_g[:, :, 0] = 16.0 + 6.0 * np.sin(gx * 0.5)
    rgb_g[:, :, 1] = 46.0 + 12.0 * np.cos(gz * 0.4)
    rgb_g[:, :, 2] = 48.0 + 10.0 * np.sin(gz * 0.3)
    mb.add_terrain_grid(xs, zs, h, rgb_g, bias=0.55)

    # Higher-poly curved buttress-rooted rainforest trees with multi-lobe canopies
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

    # Smooth domed glowing mushroom clusters w/ curved stems & gill undersides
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
        n_caps = int(rng.integers(3, 5))
        for m_i in range(n_caps):
            ang = m_i * 2.1 + float(rng.uniform(-0.4, 0.4))
            dist = 0.0 if m_i == 0 else float(rng.uniform(0.45, 0.96))
            mx = cx + math.cos(ang) * dist
            mz = cz + math.sin(ang) * dist
            my = float(_rainforest_height(mx, mz))
            mh = float(rng.uniform(0.95, 1.48)) if m_i == 0 else float(rng.uniform(0.42, 0.90))
            cap_r = mh * float(rng.uniform(0.44, 0.62))
            tilt_x = math.cos(ang) * mh * float(rng.uniform(0.08, 0.24))
            tilt_z = math.sin(ang) * mh * float(rng.uniform(0.08, 0.24))
            _add_glowing_mushroom(mb, rng, mx, my, mz, mh, cap_r, tilt_x, tilt_z, col)

    # Varied small mossy ground clusters & hummock boulders deeply seated below floor (zero popping!)
    moss_clusters = (
        (-2.2, 3.2, 0.56), (2.4, 3.6, 0.52), (-4.6, 6.0, 0.70), (4.6, 6.2, 0.66),
        (-1.2, 7.6, 0.48), (1.8, 8.4, 0.58), (-4.2, 11.2, 0.76), (4.4, 11.6, 0.72),
        (-0.8, 4.6, 0.42), (1.1, 5.2, 0.44),
    )
    for mx, mz, msc in moss_clusters:
        my = float(_rainforest_height(mx, mz))
        mb.add_subdivided_icosa(
            (mx, my + msc * 0.04, mz),
            (msc * 1.25, msc * 0.52, msc * 1.05),
            (24, 68, 56),
            subdivisions=1,
            rng=rng,
            jitter=0.16,
            color_jitter=8.0,
            bias=-0.34,
        )

    # Hero welded arched fern frond curving gracefully toward golden raindrop at (0.0, 2.25, 6.1)
    f_ground = float(_rainforest_height(-2.9, 7.5))
    _add_arched_fern_frond(
        mb,
        (-2.95, f_ground - 0.22, 7.55),
        (-0.24, 2.38, 6.16),
        arch_height=1.58,
        max_leaflet_len=0.96,
        n_segments=14,
        stem_rgb=(32, 128, 90),
        leaf_rgb=(44, 166, 112),
        bias=-0.16,
    )
    # Companion arching fern fronds radiating from the same clump + opposite bank
    _add_arched_fern_frond(
        mb,
        (-3.10, f_ground - 0.22, 7.65),
        (-4.85, f_ground + 1.38, 6.40),
        arch_height=1.18,
        max_leaflet_len=0.60,
        n_segments=10,
        stem_rgb=(24, 98, 72),
        leaf_rgb=(30, 128, 88),
        bias=-0.16,
    )
    _add_arched_fern_frond(
        mb,
        (-2.80, f_ground - 0.22, 7.75),
        (-1.45, f_ground + 1.18, 9.20),
        arch_height=0.98,
        max_leaflet_len=0.54,
        n_segments=10,
        stem_rgb=(24, 96, 70),
        leaf_rgb=(28, 122, 86),
        bias=-0.16,
    )
    rf_ground = float(_rainforest_height(3.6, 7.0))
    _add_arched_fern_frond(
        mb,
        (3.65, rf_ground - 0.22, 7.05),
        (1.95, rf_ground + 1.34, 6.20),
        arch_height=1.08,
        max_leaflet_len=0.56,
        n_segments=10,
        stem_rgb=(24, 102, 76),
        leaf_rgb=(32, 134, 92),
        bias=-0.16,
    )

    # Smooth watertight golden teardrop raindrop poised at the arching fern tip
    _add_teardrop_portal(mb, 0.0, 2.25, 6.1, 0.50, 1.24, (242, 204, 82))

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
        # Start close-up on the golden yellow droplet matching Act 5's yellow lava ball, then pull smoothly out
        exit_start_pos=np.array([0.0, 2.25, 5.05], dtype=np.float32),
        exit_hold_pos=np.array([0.0, 2.45, -1.4], dtype=np.float32),
        exit_look=np.array([0.0, 2.25, 6.1], dtype=np.float32),
        exit_start_fov=22.0,
        cam_angles=(
            (np.array([-4.2, 2.6, -1.0], dtype=np.float32), np.array([0.3, 2.2, 8.0], dtype=np.float32)),
            (np.array([4.4, 3.2, 0.2], dtype=np.float32), np.array([-0.4, 2.1, 8.0], dtype=np.float32)),
            (np.array([0.0, 2.0, -2.5], dtype=np.float32), np.array([0.0, 2.6, 7.5], dtype=np.float32)),
        ),
        portal_approach_pos=np.array([0.0, 2.25, 1.8], dtype=np.float32),
        portal_target_pos=np.array([0.0, 2.25, 6.1], dtype=np.float32),
        portal_stop_pos=np.array([0.0, 2.25, 5.05], dtype=np.float32),
        portal_end_fov=22.0,
        wipe_rgb=(236, 198, 76),
        wipe_ring_rgb=(252, 232, 136),
        wipe_style="droplet",
    )


def _build_biome_highland_savanna() -> BiomeScene:
    """Biome 6: Highland Savanna / Steppe at golden sunrise w/ layered acacias & smooth horizon sun."""
    mb = MeshBuilder()
    rng = np.random.default_rng(20707)

    # Higher-res rolling golden highland steppe hills (30x30)
    xs = np.linspace(-26.0, 26.0, 30, dtype=np.float32)
    zs = np.linspace(-16.0, 32.0, 30, dtype=np.float32)
    gx, gz = np.meshgrid(xs, zs, indexing="ij")
    h = _savanna_height(gx, gz).astype(np.float32)
    rgb_g = np.zeros((30, 30, 3), dtype=np.float32)
    rgb_g[:, :, 0] = 198.0 + 18.0 * np.sin(gx * 0.25)
    rgb_g[:, :, 1] = 152.0 + 16.0 * np.cos(gz * 0.25)
    rgb_g[:, :, 2] = 62.0 + 10.0 * np.sin(gz * 0.3)
    mb.add_terrain_grid(xs, zs, h, rgb_g)

    # Slender multi-forked acacia trees with fuller layered flat canopies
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

    # Sun-baked steppe rock outcrops deeply seated w/ nestled scattered base stones
    for rx, rz, rsc in ((-6.8, 7.6, 0.68), (7.2, 8.2, 0.74), (-3.8, 14.5, 0.85), (4.4, 15.8, 0.78)):
        ry = float(_savanna_height(rx, rz))
        mb.add_subdivided_icosa(
            (rx, ry + rsc * 0.08, rz),
            (rsc * 1.35, rsc * 0.54, rsc * 1.05),
            (152, 114, 68),
            subdivisions=1,
            rng=rng,
            jitter=0.18,
            color_jitter=8.0,
        )
        # Cluster 4 small scattered stones snugly around the boulder perimeter
        for st_i in range(4):
            sa = st_i * (0.5 * math.pi) + float(rng.uniform(-0.35, 0.35))
            sr = rsc * float(rng.uniform(0.95, 1.55))
            sx = rx + math.cos(sa) * sr
            sz = rz + math.sin(sa) * sr * 0.85
            sy = float(_savanna_height(sx, sz))
            ssc = float(rng.uniform(0.14, 0.28))
            mb.add_subdivided_icosa(
                (sx, sy + ssc * 0.04, sz),
                (ssc * 1.32, ssc * 0.50, ssc * 1.04),
                (144, 106, 62),
                subdivisions=1,
                rng=rng,
                jitter=0.20,
                color_jitter=9.0,
            )

    # Low, hazy distant kopje & highland mountain range silhouette along the far savanna horizon
    ridge_profile = (
        (-28.5, 3.8), (-24.0, 5.2), (-19.2, 5.5), (-15.0, 4.9), (-11.6, 3.6),
        (-8.4, 4.1), (-5.5, 3.2), (-2.6, 2.2), (0.0, 1.9), (2.8, 2.2),
        (5.8, 3.1), (9.2, 4.2), (12.8, 4.6), (16.4, 3.9), (20.5, 5.1),
        (24.6, 4.8), (28.5, 3.4),
    )
    n_rp = len(ridge_profile)
    r_front_bot: list[np.ndarray] = []
    r_front_top: list[np.ndarray] = []
    r_back_top: list[np.ndarray] = []
    for rx_h, ry_h in ridge_profile:
        rz_f = 28.8 + 0.8 * math.sin(rx_h * 0.14)
        r_front_bot.append(np.array([rx_h, -0.8, rz_f - 1.1], dtype=np.float32))
        r_front_top.append(np.array([rx_h, ry_h, rz_f], dtype=np.float32))
        r_back_top.append(np.array([rx_h, ry_h * 0.94, rz_f + 2.2], dtype=np.float32))
    ridge_verts = np.vstack(r_front_bot + r_front_top + r_back_top).astype(np.float32)
    ridge_quads: list[tuple[int, int, int, int]] = []
    ridge_cols: list[tuple[float, float, float]] = []
    for i in range(n_rp - 1):
        # Front slope facing -Z toward camera + flat kopje mesa cap
        ridge_quads.append((i, i + 1, n_rp + i + 1, n_rp + i))
        ridge_cols.append((164.0 + float(rng.uniform(-6, 6)), 118.0 + float(rng.uniform(-5, 5)), 92.0))
        ridge_quads.append((n_rp + i, n_rp + i + 1, 2 * n_rp + i + 1, 2 * n_rp + i))
        ridge_cols.append((182.0, 134.0, 98.0))
    mb.add_quads(ridge_verts, np.array(ridge_quads, dtype=np.int32), np.array(ridge_cols, dtype=np.float32), double_sided=True)

    # Smooth 32-sided 3-ring golden sunrise sun disc at (0.0, 4.2, 21.5) (smooth radial halo on sky layer)
    mb.add_faceted_disc(
        (0.0, 4.2, 21.5),
        3.05,
        3.05,
        32,
        (250, 224, 134),
        (244, 184, 80),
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
        portal_target_pos=np.array([0.0, 4.2, 21.5], dtype=np.float32),
        portal_stop_pos=np.array([0.0, 4.2, 19.6], dtype=np.float32),
        portal_end_fov=44.0,
        wipe_rgb=(236, 168, 66),
        wipe_ring_rgb=(250, 228, 152),
        wipe_style="sun_ring",
    )


def _build_biome_pacific_coast_return() -> BiomeScene:
    """Biome 7: Pacific Coast Return — smooth coastal bluff, layered pines, boulders & 32-sided moon."""
    mb = MeshBuilder()
    rng = np.random.default_rng(20808)

    # Higher-res smooth undulating coastal meadow bluff sloping into calm moonlit Pacific ocean (34x34)
    xs = np.linspace(-24.0, 24.0, 34, dtype=np.float32)
    zs = np.linspace(-16.0, 30.0, 34, dtype=np.float32)
    gx, gz = np.meshgrid(xs, zs, indexing="ij")
    h = _coast_return_height(gx, gz).astype(np.float32)
    shore_t = np.clip((gz - 9.4) / 2.2, 0.0, 1.0)
    shore_s = shore_t * shore_t * (3.0 - 2.0 * shore_t)
    rgb_g = np.zeros((34, 34, 3), dtype=np.float32)
    land_r = 34.0 + 6.0 * np.sin(gx * 0.35)
    land_g = 62.0 + 8.0 * np.cos(gz * 0.35)
    land_b = 56.0 + 6.0 * np.sin(gz * 0.3)
    rgb_g[:, :, 0] = land_r * (1.0 - shore_s) + 20.0 * shore_s
    rgb_g[:, :, 1] = land_g * (1.0 - shore_s) + 44.0 * shore_s
    rgb_g[:, :, 2] = land_b * (1.0 - shore_s) + 80.0 * shore_s
    mb.add_terrain_grid(xs, zs, h, rgb_g, bias=0.14)

    # Higher-poly organic coastal pine/cedar silhouettes framing both headlands (callback to Biome 0)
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
            (22, 46, 56),
            n_tiers=5 if ch > 9.0 else 4,
        )

    # Higher-poly dark coastal shoreline boulders sunk cleanly into the bluff & waterline
    boulders = (
        (-4.6, 9.8, 0.95), (-3.5, 10.5, 0.64), (-6.8, 10.6, 1.15),
        (4.5, 10.0, 0.92), (5.8, 10.7, 1.08), (3.2, 10.6, 0.60),
        (-2.6, 6.4, 0.56), (2.9, 7.2, 0.64), (-5.2, 4.2, 0.72), (5.4, 4.8, 0.68),
        (-1.4, 9.6, 0.46), (1.7, 9.8, 0.50),
    )
    for bx, bz, bsc in boulders:
        by = float(_coast_return_height(bx, bz))
        mb.add_subdivided_icosa(
            (bx, by + bsc * 0.14, bz),
            (bsc * 1.32, bsc * 0.58, bsc * 0.98),
            (32, 42, 56),
            subdivisions=1,
            rng=rng,
            jitter=0.20,
            color_jitter=8.0,
        )

    # Denser curved 2-segment coastal bluff grass clumps sunk cleanly below foreground ridge
    grass_spots = (
        (-3.4, 5.6), (-1.9, 7.8), (1.8, 8.2), (3.5, 6.0), (-4.2, 8.4), (4.1, 8.6),
        (-2.5, 4.4), (2.4, 4.6), (-0.8, 6.8), (0.9, 7.0), (-4.8, 6.6), (4.9, 6.8),
    )
    for tx, tz in grass_spots:
        ty = float(_coast_return_height(tx, tz))
        for b_i in range(6):
            ba = b_i * (2.0 * math.pi / 6.0) + float(rng.uniform(-0.28, 0.28))
            bh = float(rng.uniform(0.42, 0.84))
            lean = float(rng.uniform(0.20, 0.40))
            ca, sa = math.cos(ba), math.sin(ba)
            px, pz = -sa * 0.055, ca * 0.055
            p_b = np.array([tx + ca * 0.08, ty - 0.12, tz + sa * 0.08], dtype=np.float32)
            p_m = np.array([tx + ca * lean * 0.48, ty + bh * 0.56, tz + sa * lean * 0.48], dtype=np.float32)
            p_t = np.array([tx + ca * lean, ty + bh, tz + sa * lean], dtype=np.float32)
            sv = np.array([px, 0.0, pz], dtype=np.float32)
            verts = np.vstack((p_b - sv, p_b + sv, p_m - sv * 0.55, p_m + sv * 0.55, p_t)).astype(np.float32)
            mb.add_triangles(
                verts,
                np.array([[0, 1, 3], [0, 3, 2], [2, 3, 4]], dtype=np.int32),
                (26 + (b_i % 3) * 3, 52 + (b_i % 3) * 4, 54 + (b_i % 3) * 3),
                double_sided=True,
            )

    # Weathered silver-grey driftwood log seated along the grassy/rocky foreground shoreline bank
    drift_pts: list[tuple[float, float, float]] = []
    drift_rads: list[float] = []
    drift_cols: list[tuple[float, float, float]] = []
    for di in range(6):
        u = di / 5.0
        dx_d = _lerp(-1.95, 1.45, u)
        dz_d = _lerp(6.85, 8.05, u) + 0.24 * math.sin(u * math.pi)
        dr = _lerp(0.27, 0.15, u) * (1.24 if di == 0 else 1.0)
        dy_d = float(_coast_return_height(dx_d, dz_d)) + dr * 0.26
        drift_pts.append((dx_d, dy_d, dz_d))
        drift_rads.append(dr)
        if di < 5:
            drift_cols.append((96, 108, 124) if di % 2 == 0 else (78, 90, 106))
    mb.add_tube(drift_pts, drift_rads, 8, drift_cols, cap_top=True, cap_bottom=True, rng=rng, radial_jitter=0.06, color_jitter=5.0)
    # Short weathered broken branch stub curving gently upward from the driftwood log
    stub_base = drift_pts[4]
    mb.add_tube(
        [
            stub_base,
            (stub_base[0] + 0.36, stub_base[1] + 0.26, stub_base[2] - 0.14),
            (stub_base[0] + 0.66, stub_base[1] + 0.44, stub_base[2] - 0.26),
        ],
        [0.11, 0.08, 0.04],
        6,
        (92, 104, 120),
        cap_top=True,
    )

    # Distant dark forested islands / coastal headlands across the moonlit water (leaving moon channel open)
    island_specs = (
        (
            (-21.0, -1.0), (-17.8, 1.8), (-14.2, 2.5), (-10.6, 2.3), (-7.2, 1.7), (-4.8, 0.9), (-3.1, -0.9),
        ),
        (
            (5.4, -0.9), (7.6, 0.8), (10.8, 1.5), (14.4, 1.8), (18.0, 1.3), (21.4, -1.0),
        ),
    )
    for idx_is, prof in enumerate(island_specs):
        z_is = 26.8 if idx_is == 0 else 27.6
        np_i = len(prof)
        ib_v = [np.array([px_i, -1.2, z_is - 0.9], dtype=np.float32) for px_i, _ in prof]
        it_v = [np.array([px_i, py_i, z_is], dtype=np.float32) for px_i, py_i in prof]
        ir_v = [np.array([px_i, py_i * 0.92, z_is + 1.8], dtype=np.float32) for px_i, py_i in prof]
        iv_all = np.vstack(ib_v + it_v + ir_v).astype(np.float32)
        iqs: list[tuple[int, int, int, int]] = []
        ics: list[tuple[float, float, float]] = []
        for k in range(np_i - 1):
            iqs.append((k, k + 1, np_i + k + 1, np_i + k))
            ics.append((18.0, 28.0, 46.0))
            iqs.append((np_i + k, np_i + k + 1, 2 * np_i + k + 1, 2 * np_i + k))
            ics.append((14.0, 24.0, 40.0))
        mb.add_quads(iv_all, np.array(iqs, dtype=np.int32), np.array(ics, dtype=np.float32), double_sided=True)
        # Subtle dark coastal spruce crown silhouettes dotting the island ridgeline
        for k in range(1, np_i - 1):
            px_i, py_i = prof[k]
            if py_i > 0.7:
                for t_off in (-0.9, 0.1, 1.1):
                    tx_i = px_i + t_off
                    th_i = float(rng.uniform(0.95, 1.65))
                    mb.add_organic_cone(
                        (tx_i, py_i - 0.35, z_is + 0.15),
                        (tx_i, py_i + th_i, z_is + 0.15),
                        0.68,
                        0.06,
                        6,
                        (14, 24, 40),
                        rng=rng,
                        radial_jitter=0.16,
                        color_jitter=4.0,
                    )

    # Smooth 32-sided 3-ring silver full moon disc over the Pacific horizon (smooth halo & stars on sky layer)
    mb.add_faceted_disc(
        (0.0, 7.6, 24.0),
        2.15,
        2.15,
        32,
        (232, 240, 248),
        (198, 214, 236),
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
    """Append a detailed multi-section low-poly swimming fish w/ forked tail, dorsal & pectoral fins."""
    fwd = _unit(heading)
    world_up = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    right = _unit(np.cross(fwd, world_up))
    if float(np.linalg.norm(right)) < 0.2:
        right = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    up = _unit(np.cross(right, fwd))

    hl = length * 0.5
    bw = length * 0.165
    bh = length * 0.245
    nose = pos + fwd * hl
    # Ring A: gill / shoulder ring
    ca = pos + fwd * (hl * 0.44)
    a_t, a_r, a_b, a_l = ca + up * (bh * 0.82), ca + right * (bw * 0.86), ca - up * (bh * 0.72), ca - right * (bw * 0.86)
    # Ring B: full mid-body ring
    cb = pos + fwd * (hl * 0.02) + right * (tail_wag * bw * 0.12)
    b_t, b_r, b_b, b_l = cb + up * bh, cb + right * bw, cb - up * (bh * 0.88), cb - right * bw
    # Ring C: tapered rear body ring
    cc = pos - fwd * (hl * 0.44) + right * (tail_wag * bw * 0.34)
    c_t, c_r, c_b, c_l = cc + up * (bh * 0.48), cc + right * (bw * 0.46), cc - up * (bh * 0.44), cc - right * (bw * 0.46)
    peduncle = pos - fwd * (hl * 0.78) + right * (tail_wag * bw * 0.65)

    body_v = np.vstack((nose, a_t, a_r, a_b, a_l, b_t, b_r, b_b, b_l, c_t, c_r, c_b, c_l, peduncle)).astype(np.float32)
    body_f = np.array(
        [
            # Nose -> Ring A (1..4)
            [0, 1, 2], [0, 2, 3], [0, 3, 4], [0, 4, 1],
            # Ring A -> Ring B (5..8)
            [1, 5, 6], [1, 6, 2], [2, 6, 7], [2, 7, 3], [3, 7, 8], [3, 8, 4], [4, 8, 5], [4, 5, 1],
            # Ring B -> Ring C (9..12)
            [5, 9, 10], [5, 10, 6], [6, 10, 11], [6, 11, 7], [7, 11, 12], [7, 12, 8], [8, 12, 9], [8, 9, 5],
            # Ring C -> Peduncle (13)
            [9, 13, 10], [10, 13, 11], [11, 13, 12], [12, 13, 9],
        ],
        dtype=np.int32,
    )
    mb.add_triangles(body_v, body_f, body_rgb, double_sided=True)

    # Forked oscillating caudal tail fin, sweeping dorsal fin & paired pectoral fins
    tail_notch = pos - fwd * (hl * 1.06) + right * (tail_wag * bw * 1.12)
    tail_top = pos - fwd * (hl * 1.34) + up * (bh * 1.02) + right * (tail_wag * bw * 1.48)
    tail_bot = pos - fwd * (hl * 1.34) - up * (bh * 0.96) + right * (tail_wag * bw * 1.48)
    dorsal_tip = cb - fwd * (hl * 0.24) + up * (bh * 1.62)
    dorsal_back = cc + up * (bh * 0.56)
    pec_l_tip = ca - fwd * (hl * 0.34) - right * (bw * 2.15) - up * (bh * 0.32)
    pec_r_tip = ca - fwd * (hl * 0.34) + right * (bw * 2.15) - up * (bh * 0.32)
    fin_v = np.vstack(
        (
            peduncle, tail_top, tail_notch, tail_bot,
            b_t, dorsal_tip, dorsal_back,
            a_l, b_l, pec_l_tip,
            a_r, b_r, pec_r_tip,
        )
    ).astype(np.float32)
    fin_f = np.array(
        [
            [0, 1, 2], [0, 2, 3],   # Forked tail lobes
            [4, 5, 6],              # Dorsal fin
            [7, 8, 9], [10, 12, 11],  # Paired pectoral fins
        ],
        dtype=np.int32,
    )
    mb.add_triangles(fin_v, fin_f, fin_rgb, double_sided=True)


def _add_lowpoly_shark(
    mb: MeshBuilder,
    pos: np.ndarray,
    heading: np.ndarray,
    length: float,
    tail_sway: float,
    body_rgb: tuple[float, float, float] = (18, 44, 62),
    fin_rgb: tuple[float, float, float] = (14, 36, 52),
) -> None:
    """Append a sleek low-poly shark silhouette w/ swept dorsal, pectoral & asymmetric crescent tail."""
    fwd = _unit(heading)
    world_up = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    right = _unit(np.cross(fwd, world_up))
    if float(np.linalg.norm(right)) < 0.2:
        right = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    up = _unit(np.cross(right, fwd))

    hl = length * 0.5
    bw = length * 0.115
    bh = length * 0.125

    snout = pos + fwd * (hl * 1.04) - up * (bh * 0.08)
    # Ring A: gill/shoulder ring
    ca = pos + fwd * (hl * 0.44) + right * (tail_sway * bw * 0.06)
    a_t, a_r, a_b, a_l = ca + up * (bh * 0.88), ca + right * (bw * 0.96), ca - up * (bh * 0.68), ca - right * (bw * 0.96)
    # Ring B: muscular mid-body under dorsal fin
    cb = pos + fwd * (hl * 0.04) + right * (tail_sway * bw * 0.14)
    b_t, b_r, b_b, b_l = cb + up * bh, cb + right * bw, cb - up * (bh * 0.78), cb - right * bw
    # Ring C: tapered rear torso
    cc = pos - fwd * (hl * 0.48) + right * (tail_sway * bw * 0.42)
    c_t, c_r, c_b, c_l = cc + up * (bh * 0.46), cc + right * (bw * 0.44), cc - up * (bh * 0.40), cc - right * (bw * 0.44)
    # Narrow caudal peduncle
    ped = pos - fwd * (hl * 0.88) + right * (tail_sway * bw * 0.85)

    body_v = np.vstack((snout, a_t, a_r, a_b, a_l, b_t, b_r, b_b, b_l, c_t, c_r, c_b, c_l, ped)).astype(np.float32)
    body_f = np.array(
        [
            [0, 1, 2], [0, 2, 3], [0, 3, 4], [0, 4, 1],
            [1, 5, 6], [1, 6, 2], [2, 6, 7], [2, 7, 3], [3, 7, 8], [3, 8, 4], [4, 8, 5], [4, 5, 1],
            [5, 9, 10], [5, 10, 6], [6, 10, 11], [6, 11, 7], [7, 11, 12], [7, 12, 8], [8, 12, 9], [8, 9, 5],
            [9, 13, 10], [10, 13, 11], [11, 13, 12], [12, 13, 9],
        ],
        dtype=np.int32,
    )
    mb.add_triangles(body_v, body_f, body_rgb, double_sided=True, bias=-0.12)

    # Tall swept primary dorsal fin, small rear dorsal, long angled pectorals & asymmetric crescent tail
    dorsal_front = ca * 0.35 + cb * 0.65 + up * (bh * 0.90)
    dorsal_tip = cb - fwd * (hl * 0.22) + up * (bh * 2.55) + right * (tail_sway * bw * 0.16)
    dorsal_rear = cb - fwd * (hl * 0.30) + up * (bh * 0.72)

    d2_front = cc + fwd * (hl * 0.04) + up * (bh * 0.48)
    d2_tip = cc - fwd * (hl * 0.16) + up * (bh * 1.10) + right * (tail_sway * bw * 0.48)
    d2_rear = cc - fwd * (hl * 0.18) + up * (bh * 0.36)

    pec_l_tip = ca - fwd * (hl * 0.38) - right * (bw * 3.15) - up * (bh * 0.95)
    pec_r_tip = ca - fwd * (hl * 0.38) + right * (bw * 3.15) - up * (bh * 0.95)

    tail_notch = pos - fwd * (hl * 1.08) + right * (tail_sway * bw * 1.24)
    tail_top = pos - fwd * (hl * 1.48) + up * (bh * 1.85) + right * (tail_sway * bw * 1.85)
    tail_bot = pos - fwd * (hl * 1.32) - up * (bh * 1.08) + right * (tail_sway * bw * 1.65)

    fin_v = np.vstack(
        (
            dorsal_front, dorsal_tip, dorsal_rear,
            d2_front, d2_tip, d2_rear,
            a_l, b_l, pec_l_tip,
            a_r, b_r, pec_r_tip,
            ped, tail_top, tail_notch, tail_bot,
        )
    ).astype(np.float32)
    fin_f = np.array(
        [
            [0, 1, 2],          # Tall swept primary dorsal fin
            [3, 4, 5],          # Small rear dorsal fin
            [6, 7, 8],          # Swept left pectoral fin
            [9, 11, 10],        # Swept right pectoral fin
            [12, 13, 14],       # Tall upper caudal shark tail lobe
            [12, 14, 15],       # Lower caudal shark tail lobe
        ],
        dtype=np.int32,
    )
    mb.add_triangles(fin_v, fin_f, fin_rgb, double_sided=True, bias=-0.12)


def _add_manta_ray(
    mb: MeshBuilder,
    pos: np.ndarray,
    heading: np.ndarray,
    wingspan: float,
    wing_phase: float,
    rgb: tuple[float, float, float],
) -> None:
    """Append a graceful low-poly manta ray silhouette w/ undulating pectoral wings & whip tail."""
    fwd = _unit(heading)
    world_up = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    right = _unit(np.cross(fwd, world_up))
    if float(np.linalg.norm(right)) < 0.2:
        right = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    up = _unit(np.cross(right, fwd))

    hw = wingspan * 0.5
    bl = wingspan * 0.42
    # Sinusoidal travelling wave from inner pectoral shoulder to swept outer wingtip
    w_in = math.sin(wing_phase) * hw * 0.14
    w_out = math.sin(wing_phase - 0.85) * hw * 0.30

    nose = pos + fwd * (bl * 0.56)
    ceph_l = pos + fwd * (bl * 0.72) - right * (hw * 0.14)
    ceph_r = pos + fwd * (bl * 0.72) + right * (hw * 0.14)
    spine_mid = pos + up * (bl * 0.06)
    rump = pos - fwd * (bl * 0.58)
    tail_mid = pos - fwd * (bl * 1.15) - up * (math.sin(wing_phase) * 0.08)
    tail_tip = pos - fwd * (bl * 1.78) + up * (math.sin(wing_phase - 1.1) * 0.12)

    mid_l = pos - right * (hw * 0.52) + fwd * (bl * 0.08) + up * w_in
    mid_r = pos + right * (hw * 0.52) + fwd * (bl * 0.08) + up * w_in
    trail_l = pos - right * (hw * 0.44) - fwd * (bl * 0.38) + up * (w_in * 0.75)
    trail_r = pos + right * (hw * 0.44) - fwd * (bl * 0.38) + up * (w_in * 0.75)
    tip_l = pos - right * hw - fwd * (bl * 0.24) + up * w_out
    tip_r = pos + right * hw - fwd * (bl * 0.24) + up * w_out
    tail_w = right * (hw * 0.035)

    verts = np.vstack(
        (
            nose, ceph_l, ceph_r, spine_mid, rump,
            mid_l, mid_r, trail_l, trail_r, tip_l, tip_r,
            tail_mid - tail_w, tail_mid + tail_w, tail_tip,
        )
    ).astype(np.float32)
    faces = np.array(
        [
            [0, 1, 5], [0, 5, 3], [3, 5, 7], [3, 7, 4], [5, 9, 7],   # Left cephalic lobe & wing
            [0, 6, 2], [0, 3, 6], [3, 8, 6], [3, 4, 8], [6, 8, 10],  # Right cephalic lobe & wing
            [4, 11, 12], [11, 13, 12],                                # Slender whip tail
        ],
        dtype=np.int32,
    )
    mb.add_triangles(verts, faces, rgb, double_sided=True)


def _add_soaring_bird(
    mb: MeshBuilder,
    pos: np.ndarray,
    heading: np.ndarray,
    wingspan: float,
    flap: float,
    rgb: tuple[float, float, float],
) -> None:
    """Append an articulated low-poly soaring bird w/ inner/outer swept wings & forked tail."""
    fwd = _unit(heading)
    right = _unit(np.cross(fwd, np.array([0.0, 1.0, 0.0], dtype=np.float32)))
    if float(np.linalg.norm(right)) < 0.2:
        right = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    up = _unit(np.cross(right, fwd))
    hw = wingspan * 0.5
    body_len = wingspan * 0.36
    nose = pos + fwd * (body_len * 0.58)
    chest = pos + fwd * (body_len * 0.14)
    rump = pos - fwd * (body_len * 0.42)
    tail_l = pos - fwd * (body_len * 0.86) - right * (hw * 0.22)
    tail_r = pos - fwd * (body_len * 0.86) + right * (hw * 0.22)

    # Inner wing elbow + swept outer primary wingtip with subtle delayed tip flex
    inner_lift = flap * hw * 0.26
    outer_lift = (flap * 0.72 - 0.18 * math.cos(flap * 1.4)) * hw * 0.48
    elbow_l = pos - right * (hw * 0.54) + fwd * (body_len * 0.06) + up * inner_lift
    elbow_r = pos + right * (hw * 0.54) + fwd * (body_len * 0.06) + up * inner_lift
    trail_l = pos - right * (hw * 0.46) - fwd * (body_len * 0.26) + up * (inner_lift * 0.85)
    trail_r = pos + right * (hw * 0.46) - fwd * (body_len * 0.26) + up * (inner_lift * 0.85)
    tip_l = pos - right * hw - fwd * (body_len * 0.24) + up * outer_lift
    tip_r = pos + right * hw - fwd * (body_len * 0.24) + up * outer_lift

    verts = np.vstack(
        (nose, chest, rump, tail_l, tail_r, elbow_l, elbow_r, trail_l, trail_r, tip_l, tip_r)
    ).astype(np.float32)
    faces = np.array(
        [
            [0, 5, 2], [2, 5, 7], [5, 9, 7],   # Left inner + swept outer wing
            [0, 2, 6], [2, 8, 6], [6, 8, 10],  # Right inner + swept outer wing
            [2, 3, 4],                         # Forked tail
        ],
        dtype=np.int32,
    )
    mb.add_triangles(verts, faces, rgb, double_sided=True)


# Precomputed deterministic savanna grass clump layout: (gx, gz, blade_count)
_SAVANNA_TUFT_LAYOUT: tuple[tuple[float, float, int], ...] = (
    (-8.2, 2.2, 5), (-5.8, 2.8, 6), (-3.4, 1.9, 5), (-1.2, 2.5, 6), (1.0, 2.1, 5), (3.4, 2.6, 6), (6.0, 2.3, 5), (8.0, 2.9, 5),
    (-7.2, 5.1, 6), (-4.6, 5.6, 6), (-2.2, 4.9, 5), (0.4, 5.4, 6), (2.8, 5.1, 6), (5.2, 5.7, 5), (7.6, 5.3, 5),
    (-8.4, 8.5, 5), (-5.6, 9.0, 6), (-2.8, 8.3, 5), (-0.4, 8.8, 5), (2.2, 8.6, 6), (4.8, 9.1, 5), (7.4, 8.7, 5),
    (-6.4, 12.2, 4), (-3.2, 11.8, 5), (0.2, 12.4, 5), (3.4, 12.0, 4), (6.2, 12.5, 4),
    (-4.2, 15.2, 4), (-0.8, 15.6, 4), (2.8, 15.0, 4),
    # Dry-grass tufts nestled tightly around the 4 midground boulders (-6.8,7.6), (7.2,8.2), (-3.8,14.5), (4.4,15.8)
    (-7.6, 7.2, 5), (-6.0, 7.3, 5), (-6.7, 8.4, 4),
    (6.4, 7.8, 5), (8.0, 7.9, 5), (7.1, 9.0, 4),
    (-4.6, 14.1, 5), (-3.0, 14.2, 5), (-3.7, 15.4, 4),
    (3.6, 15.4, 5), (5.2, 15.5, 5), (4.5, 16.6, 4),
)

# Sparse seabed seagrass tuft placements for Act 4 (avoiding hydrothermal vent at 0, 6.8)
_KELP_SEAGRASS_LAYOUT: tuple[tuple[float, float, int], ...] = (
    (-4.8, 3.2, 4), (-2.4, 2.9, 4), (2.6, 3.0, 4), (5.2, 3.8, 4),
    (-5.6, 5.8, 4), (-3.1, 5.2, 4), (3.2, 5.0, 4), (5.8, 6.4, 4),
    (-4.6, 8.2, 4), (-2.3, 9.4, 4), (2.8, 9.0, 4), (4.8, 8.6, 4),
    (-3.6, 11.8, 4), (3.6, 12.4, 4),
)

# Hanging bioluminescent canopy vines for Act 6: (vx, vz, top_y, length, color_idx)
_RAINFOREST_VINE_LAYOUT: tuple[tuple[float, float, float, float, int], ...] = (
    (-5.4, 2.5, 8.8, 4.1, 0), (-3.6, 3.5, 8.4, 3.6, 1),
    (5.2, 2.8, 9.0, 4.3, 2), (3.6, 3.8, 8.2, 3.4, 0),
    (-6.6, 7.4, 10.2, 4.7, 2), (6.4, 7.6, 10.0, 4.5, 1),
    (-4.3, 9.6, 9.8, 4.2, 0), (4.4, 10.0, 10.0, 4.4, 2),
    (-2.3, 12.8, 10.4, 4.5, 1), (2.5, 13.2, 10.2, 4.3, 0),
    (-7.2, 13.6, 10.8, 4.9, 1), (7.0, 13.8, 10.6, 4.7, 2),
)


def _build_dynamic_biome_mesh(
    biome_idx: int,
    t_sec: float,
    beat_1x: float,
    beat_2x: float,
    bass_rms: float,
    high_flux: float,
    section: BiomeSectionSpan | None = None,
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
        # Welded continuous swaying kelp stalks (zero horizontal seams!) + curved leaf fronds + bubbles
        kelp_roots = (
            (-4.2, 4.0, 7.6), (-2.6, 8.2, 7.2), (3.8, 5.2, 7.8), (5.2, 9.5, 7.4),
            (-5.8, 10.5, 7.0), (2.2, 11.2, 6.8), (-1.8, 13.6, 7.4), (4.6, 13.8, 7.2),
        )
        n_segs = 8
        for k_i, (kx, kz, kh) in enumerate(kelp_roots):
            ky0 = float(_kelp_seabed_height(kx, kz)) - 0.30
            pts_k: list[tuple[float, float, float]] = []
            rads_k: list[float] = []
            cols_k: list[tuple[float, float, float]] = []
            for seg in range(n_segs + 1):
                u = seg / float(n_segs)
                phase = t_sec * 1.05 + k_i * 1.15 - u * 2.4
                amp = (u ** 1.35) * (0.48 + 0.32 * bass_rms)
                sx = kx + math.sin(phase) * amp + sway_1x * 0.22 * (u ** 1.4)
                sz = kz + math.cos(phase * 0.85) * amp * 0.35
                sy = ky0 + kh * u
                pts_k.append((sx, sy, sz))
                rads_k.append(_lerp(0.145, 0.045, u))
                if seg < n_segs:
                    cols_k.append((34.0, 128.0 + u * 54.0, 88.0 + u * 16.0))
            mb.add_tube(pts_k, rads_k, 6, cols_k, cap_top=True)

            # Attach curved low-poly translucent-look kelp leaf blades along the stalk
            for seg in range(1, n_segs):
                u = seg / float(n_segs)
                node = np.array(pts_k[seg], dtype=np.float32)
                b_sign = -1.0 if ((seg + k_i) % 2 == 0) else 1.0
                yaw_b = k_i * 0.9 + seg * 1.25 + math.sin(t_sec * 1.4 + seg + k_i) * 0.25
                blade_len = (0.72 + 0.28 * math.sin(u * math.pi)) * (1.0 - 0.22 * u)
                blade_w = 0.16 * (1.0 - 0.25 * u)
                dir_x = math.cos(yaw_b) * 0.72 + b_sign * 0.45
                dir_z = math.sin(yaw_b) * 0.55
                b_dir = _unit(np.array([dir_x, 0.22 + 0.12 * math.sin(t_sec * 1.8 + seg), dir_z], dtype=np.float32))
                b_up = np.array([0.0, 1.0, 0.0], dtype=np.float32)
                b_side = _unit(np.cross(b_dir, b_up))
                if float(np.linalg.norm(b_side)) < 0.2:
                    b_side = np.array([1.0, 0.0, 0.0], dtype=np.float32)
                flutter = math.sin(t_sec * 2.4 + seg * 1.3 + k_i + beat_2x * 0.3) * 0.10
                p_root = node
                p_m1 = node + b_dir * (blade_len * 0.46) + b_up * (0.08 + flutter)
                p_tip = node + b_dir * blade_len - b_up * (0.12 - flutter * 1.4)
                lv = np.vstack(
                    (
                        p_root - b_up * (blade_w * 0.45),
                        p_root + b_up * (blade_w * 0.45),
                        p_m1 - b_up * blade_w + b_side * 0.06,
                        p_m1 + b_up * blade_w - b_side * 0.06,
                        p_tip,
                    )
                ).astype(np.float32)
                lf = np.array([[0, 1, 3], [0, 3, 2], [2, 3, 4]], dtype=np.int32)
                l_col = (52.0 + u * 18.0, 162.0 + u * 34.0, 112.0 + u * 16.0)
                mb.add_triangles(lv, lf, l_col, double_sided=True)

        for b_i in range(14):
            by = ((t_sec * (0.7 + 0.25 * (b_i % 3)) + b_i * 0.9) % 6.5) + 0.2
            bx = math.sin(b_i * 2.1 + t_sec * 1.4) * 0.8 + (0.0 if b_i < 5 else ((b_i % 5) - 2) * 2.2)
            bz = 6.8 if b_i < 5 else 3.0 + (b_i % 5) * 2.4
            sz = 0.09 + 0.05 * high_flux * shimmer_2x
            mb.add_box((bx, by, bz), (sz, sz, sz), (168, 240, 244), emissive=True)

        # Act 4 -> Act 5 tension cue: when calm guitar hands off to the build/drop (ramp_start_sec),
        # small fish schools dart/scatter out of frame while a low-poly shark silhouette glides smoothly in
        if section is not None and section.ramp_start_sec > 0.0:
            shark_t0 = section.ramp_start_sec - 1.5
        elif section is not None:
            shark_t0 = section.end_sec - 16.5
        else:
            shark_t0 = 249.16
        dt_shark = max(0.0, t_sec - shark_t0)
        scatter_u = _smoothstep(0.0, 3.0, dt_shark) if dt_shark > 0.0 else 0.0

        # Two small serene schools of low-poly fish cruising through sunbeams & scattering when shark arrives
        if scatter_u < 0.99:
            s1_t = t_sec * 0.24
            s1_scatter = np.array(
                [-18.0 * (scatter_u ** 1.35), 2.4 * scatter_u, 2.2 * scatter_u],
                dtype=np.float32,
            )
            s1_c = (
                np.array(
                    [
                        4.4 * math.sin(s1_t),
                        3.15 + 0.42 * math.sin(s1_t * 1.7 + beat_1x * 0.25),
                        6.2 + 2.3 * math.cos(s1_t),
                    ],
                    dtype=np.float32,
                )
                + s1_scatter
            )
            s1_base_v = np.array(
                [
                    4.4 * 0.24 * math.cos(s1_t),
                    0.42 * 0.4 * math.cos(s1_t * 1.7),
                    -2.3 * 0.24 * math.sin(s1_t),
                ],
                dtype=np.float32,
            )
            s1_flee_v = np.array([-4.5, 0.85, 0.55], dtype=np.float32)
            s1_v = _unit(s1_base_v * (1.0 - scatter_u) + s1_flee_v * scatter_u)
            s1_offsets = (
                (0.0, 0.0, 0.0, 0.72),
                (-0.68, 0.28, -0.45, 0.62),
                (0.62, -0.22, -0.58, 0.64),
                (-0.42, -0.34, -1.02, 0.56),
                (0.45, 0.36, -0.95, 0.58),
            )
            wag_speed1 = 6.8 + 14.0 * scatter_u
            for fi, (ox, oy, oz, flen) in enumerate(s1_offsets):
                f_pos = s1_c + np.array(
                    [
                        ox * (1.0 + 0.8 * scatter_u) + 0.14 * math.sin(t_sec * 1.3 + fi),
                        oy * (1.0 + 0.6 * scatter_u) + 0.10 * math.sin(beat_1x * 0.6 + fi * 1.1),
                        oz,
                    ],
                    dtype=np.float32,
                )
                wag = math.sin(t_sec * wag_speed1 + fi * 1.4 + beat_2x * 0.35) * (0.75 + 0.25 * bass_rms + 0.65 * scatter_u)
                _add_lowpoly_fish(mb, f_pos, s1_v, flen, (214, 198, 128), (236, 224, 166), wag)

            # School 2: 5 bright silvery-aqua reef fish darting rapidly right/upward on shark cue
            s2_t = -t_sec * 0.21 + 1.85
            s2_scatter = np.array(
                [19.0 * (scatter_u ** 1.35), 2.8 * scatter_u, 1.8 * scatter_u],
                dtype=np.float32,
            )
            s2_c = (
                np.array(
                    [
                        4.8 * math.sin(s2_t) + 0.8,
                        4.15 + 0.36 * math.cos(s2_t * 1.4 + beat_1x * 0.22),
                        8.8 + 2.1 * math.cos(s2_t),
                    ],
                    dtype=np.float32,
                )
                + s2_scatter
            )
            s2_base_v = np.array(
                [
                    -4.8 * 0.21 * math.cos(s2_t),
                    0.15 * math.sin(s2_t * 1.4),
                    2.1 * 0.21 * math.sin(s2_t),
                ],
                dtype=np.float32,
            )
            s2_flee_v = np.array([4.8, 0.95, 0.45], dtype=np.float32)
            s2_v = _unit(s2_base_v * (1.0 - scatter_u) + s2_flee_v * scatter_u)
            s2_offsets = (
                (0.0, 0.0, 0.0, 0.74),
                (-0.66, 0.26, 0.44, 0.66),
                (0.60, -0.22, 0.54, 0.68),
                (-0.34, -0.34, 0.96, 0.60),
                (0.42, 0.32, 0.92, 0.62),
            )
            wag_speed2 = 6.4 + 14.0 * scatter_u
            for fi, (ox, oy, oz, flen) in enumerate(s2_offsets):
                f_pos = s2_c + np.array(
                    [
                        ox * (1.0 + 0.8 * scatter_u) + 0.13 * math.cos(t_sec * 1.1 + fi),
                        oy * (1.0 + 0.6 * scatter_u) + 0.09 * math.sin(beat_1x * 0.5 + fi),
                        oz,
                    ],
                    dtype=np.float32,
                )
                wag = math.sin(t_sec * wag_speed2 + fi * 1.7 + beat_2x * 0.3) * (0.75 + 0.25 * bass_rms + 0.65 * scatter_u)
                _add_lowpoly_fish(mb, f_pos, s2_v, flen, (154, 232, 238), (210, 246, 248), wag)

        # Menacing low-poly shark silhouette cruising smoothly across the midground during Act 4->5 build
        if dt_shark > 0.30:
            sh_u = _clamp((dt_shark - 0.30) / 13.5, 0.0, 1.0)
            sh_x = _lerp(-13.5, 11.5, sh_u)
            sh_z = 10.4 + 1.35 * math.sin(sh_u * math.pi * 2.0)
            sh_y = 3.65 + 0.34 * math.sin(t_sec * 0.72 + beat_1x * 0.18) - 0.25 * sh_u
            sh_head = np.array(
                [
                    25.0 / 13.5,
                    0.34 * 0.72 * math.cos(t_sec * 0.72 + beat_1x * 0.18) - 0.25 / 13.5,
                    (1.35 * 2.0 * math.pi / 13.5) * math.cos(sh_u * math.pi * 2.0),
                ],
                dtype=np.float32,
            )
            sh_tail = math.sin(t_sec * 3.1 + beat_1x * 0.42) * (0.85 + 0.25 * bass_rms)
            _add_lowpoly_shark(
                mb,
                np.array([sh_x, sh_y, sh_z], dtype=np.float32),
                sh_head,
                length=4.9,
                tail_sway=sh_tail,
            )

        # Distant slow-moving manta ray silhouette gliding quietly through the background turquoise haze
        m_u = (t_sec * 0.045 + 0.32) % 1.0
        m_x = _lerp(-10.5, 10.5, m_u)
        m_z = 14.2 + 1.4 * math.sin(m_u * math.pi * 2.0)
        m_y = 4.95 + 0.42 * math.sin(t_sec * 0.38 + beat_1x * 0.15)
        m_head = np.array(
            [1.0, 0.06 * math.cos(t_sec * 0.38), 0.22 * math.cos(m_u * math.pi * 2.0)],
            dtype=np.float32,
        )
        _add_manta_ray(
            mb,
            np.array([m_x, m_y, m_z], dtype=np.float32),
            m_head,
            wingspan=3.9,
            wing_phase=t_sec * 1.45 + beat_1x * 0.25,
            rgb=(12, 46, 66),
        )

        # Sparse waving seabed seagrass tufts anchored cleanly below terrain
        sg_cols = ((34, 128, 92), (46, 146, 104), (28, 116, 86))
        for sg_i, (gx, gz, n_bl) in enumerate(_KELP_SEAGRASS_LAYOUT):
            curr = math.sin(t_sec * 1.25 + gx * 0.45 + gz * 0.32 + sg_i * 0.8)
            for bi in range(n_bl):
                ba = bi * (2.0 * math.pi / n_bl) + sg_i * 0.9
                bx = gx + math.cos(ba) * 0.14
                bz = gz + math.sin(ba) * 0.14
                gy = float(_kelp_seabed_height(bx, bz)) - 0.12
                bh = 0.58 + 0.16 * ((sg_i + bi) % 3) + 0.08 * bass_rms
                sw_x = 0.20 * curr + sway_1x * 0.24 + math.cos(ba) * 0.16
                sw_z = 0.08 * curr + math.sin(ba) * 0.16
                px_s, pz_s = -math.sin(ba), math.cos(ba)
                verts_sg = np.array(
                    [
                        [bx - px_s * 0.055, gy, bz - pz_s * 0.055],
                        [bx + px_s * 0.055, gy, bz + pz_s * 0.055],
                        [bx + sw_x * 0.45 - px_s * 0.032, gy + bh * 0.56, bz + sw_z * 0.45 - pz_s * 0.032],
                        [bx + sw_x * 0.45 + px_s * 0.032, gy + bh * 0.56, bz + sw_z * 0.45 + pz_s * 0.032],
                        [bx + sw_x, gy + bh, bz + sw_z],
                    ],
                    dtype=np.float32,
                )
                mb.add_triangles(
                    verts_sg,
                    np.array([[0, 1, 3], [0, 3, 2], [2, 3, 4]], dtype=np.int32),
                    sg_cols[(sg_i + bi) % len(sg_cols)],
                    double_sided=True,
                )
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
        # Bioluminescent rainforest: hanging glowing canopy vines + orbiting mushroom moths + fireflies
        spore_pal = ((78, 240, 218), (108, 244, 192), (168, 136, 246))
        for v_i, (vx, vz, top_y, vlen, c_idx) in enumerate(_RAINFOREST_VINE_LAYOUT):
            v_pts: list[tuple[float, float, float]] = []
            v_rads: list[float] = []
            for s_i in range(4):
                u = s_i / 3.0
                ph = t_sec * 0.85 + v_i * 1.15 - u * 1.4
                dx_v = (u ** 1.3) * (math.sin(ph) * 0.22 + sway_1x * 0.18)
                dz_v = (u ** 1.3) * math.cos(ph * 0.8) * 0.12
                v_pts.append((vx + dx_v, top_y - vlen * u, vz + dz_v))
                v_rads.append(_lerp(0.044, 0.015, u))
            mb.add_tube(v_pts, v_rads, 4, (24, 78, 72), cap_top=False)
            # Glowing luminous spore beads along the lower hanging tendril
            sp_col = spore_pal[c_idx]
            for s_u in (0.42, 0.72, 0.98):
                idx_f = s_u * 3.0
                i0 = min(2, int(idx_f))
                f_loc = idx_f - i0
                p0_v, p1_v = v_pts[i0], v_pts[i0 + 1]
                bx = _lerp(p0_v[0], p1_v[0], f_loc)
                by = _lerp(p0_v[1], p1_v[1], f_loc)
                bz = _lerp(p0_v[2], p1_v[2], f_loc)
                bsz = (0.075 + 0.045 * high_flux * (0.45 + 0.55 * shimmer_2x)) * (1.25 if s_u > 0.9 else 0.92)
                mb.add_box((bx, by, bz), (bsz, bsz * 1.35, bsz), sp_col, emissive=True)

        # Subtle clusters of tiny fluttering glowing moths orbiting the foreground glowing mushrooms
        moth_anchors = (
            (-3.7, 4.3, (124, 248, 226)),
            (3.8, 4.8, (212, 178, 250)),
            (-5.1, 7.9, (132, 248, 206)),
            (4.8, 8.2, (216, 186, 248)),
        )
        for c_i, (mx_c, mz_c, mcol) in enumerate(moth_anchors):
            base_my = float(_rainforest_height(mx_c, mz_c))
            for m_i in range(3):
                orb_a = t_sec * (1.05 + 0.25 * m_i) * (1.0 if (c_i + m_i) % 2 == 0 else -1.0) + c_i * 1.8 + m_i * 2.1
                orb_r = 0.56 + 0.24 * m_i + 0.14 * math.sin(t_sec * 1.6 + m_i)
                mx = mx_c + math.cos(orb_a) * orb_r
                mz = mz_c + math.sin(orb_a) * orb_r
                my = base_my + 1.18 + 0.28 * m_i + 0.20 * math.sin(t_sec * 2.4 + c_i + m_i * 1.7)
                # Tiny 2-triangle fluttering V-wings pulsing rapidly on 2x double-time
                fw = 0.095 + 0.025 * high_flux
                flap_y = math.sin(t_sec * 15.0 + beat_2x * 1.5 + c_i * 2.3 + m_i * 1.9) * fw * 0.72
                tan_x, tan_z = -math.sin(orb_a), math.cos(orb_a)
                side_x, side_z = math.cos(orb_a), math.sin(orb_a)
                mv = np.array(
                    [
                        [mx + tan_x * fw * 0.65, my, mz + tan_z * fw * 0.65],
                        [mx - tan_x * fw * 0.65, my, mz - tan_z * fw * 0.65],
                        [mx - side_x * fw, my + flap_y, mz - side_z * fw],
                        [mx + side_x * fw, my + flap_y, mz + side_z * fw],
                    ],
                    dtype=np.float32,
                )
                mb.add_triangles(mv, np.array([[0, 1, 2], [0, 3, 1]], dtype=np.int32), mcol, emissive=True, double_sided=True)

        # Ambient rainforest fireflies pulsing with 2x high_flux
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
        # Highland savanna dense curved 2-segment grass clumps sunk below ground + soaring birds + dust
        blade_colors = ((224, 180, 68), (204, 158, 56), (184, 136, 46), (236, 196, 84))
        for t_i, (gx, gz, n_blades) in enumerate(_SAVANNA_TUFT_LAYOUT):
            wind_wave = math.sin(t_sec * 1.35 + gx * 0.34 + gz * 0.28 + t_i * 0.7)
            for b_i in range(n_blades):
                b_ang = (b_i * (2.0 * math.pi / n_blades) + t_i * 1.17) % (2.0 * math.pi)
                bh = 0.56 + 0.18 * ((t_i + b_i * 2) % 4) + 0.14 * bass_rms
                splay = 0.24 + 0.10 * ((t_i + b_i) % 3)
                bx = gx + math.cos(b_ang) * 0.18
                bz = gz + math.sin(b_ang) * 0.18
                # Anchor each individual blade cleanly below the analytical ground surface (zero gap/pop!)
                gy = float(_savanna_height(bx, bz)) - 0.14
                sway_x = 0.18 + sway_1x * 0.36 + wind_wave * 0.22 + math.cos(b_ang) * splay
                sway_z = math.sin(b_ang) * splay + wind_wave * 0.08
                bw0 = 0.058
                bw1 = 0.032
                px_b = -math.sin(b_ang)
                pz_b = math.cos(b_ang)
                # Curved 2-segment tapered grass blade (3 triangles: root quad + arched tip)
                mid_x = bx + sway_x * 0.42
                mid_y = gy + bh * 0.58
                mid_z = bz + sway_z * 0.42
                tip_x = bx + sway_x
                tip_y = gy + bh * 0.96
                tip_z = bz + sway_z
                verts = np.array(
                    [
                        [bx - px_b * bw0, gy, bz - pz_b * bw0],
                        [bx + px_b * bw0, gy, bz + pz_b * bw0],
                        [mid_x - px_b * bw1, mid_y, mid_z - pz_b * bw1],
                        [mid_x + px_b * bw1, mid_y, mid_z + pz_b * bw1],
                        [tip_x, tip_y, tip_z],
                    ],
                    dtype=np.float32,
                )
                mb.add_triangles(
                    verts,
                    np.array([[0, 1, 3], [0, 3, 2], [2, 3, 4]], dtype=np.int32),
                    blade_colors[(t_i + b_i) % len(blade_colors)],
                    double_sided=True,
                )

        # Articulated low-poly soaring birds gliding across the golden sunset sky
        for bird_i in range(6):
            b_u = ((t_sec * (0.042 + 0.008 * (bird_i % 3)) + bird_i * 0.18) % 1.0)
            bx = -16.5 + b_u * 33.0
            bz = 15.0 + (bird_i % 3) * 2.5 + math.sin(b_u * math.pi * 2.0 + bird_i) * 1.2
            by = 7.2 + (bird_i % 4) * 0.85 + 0.45 * math.sin(t_sec * 0.5 + bird_i * 1.4)
            flap = math.sin(t_sec * 2.5 + bird_i * 1.9) * 0.62 + 0.18
            _add_soaring_bird(
                mb,
                np.array([bx, by, bz], dtype=np.float32),
                np.array([1.0, 0.05 * math.cos(t_sec * 0.5 + bird_i), 0.12 * math.cos(b_u * math.pi * 2.0)], dtype=np.float32),
                wingspan=0.96 + 0.22 * (bird_i % 2),
                flap=flap,
                rgb=(58, 44, 54),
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
        # Pacific coast: strictly depth-separated wave crests (y=-0.40) & moon reflections (y=-0.31)
        # Ocean surface sits at y=-0.48 -> zero coplanar z-fighting!
        for w_i in range(6):
            drift = (t_sec * 0.20 + w_i * (1.0 / 6.0)) % 1.0
            wz = 18.2 - drift * 6.0
            wx = math.sin(t_sec * 0.35 + w_i * 1.6) * 1.8
            ww = 4.8 + 1.8 * math.sin(w_i * 1.3 + beat_1x * 0.35)
            # Multi-segment gently curving wave crest strictly above ocean surface (y=-0.40)
            xs_w = np.linspace(-0.5, 0.5, 7, dtype=np.float32)
            bow_z = -0.22 * (1.0 - (xs_w * 2.0) ** 2)
            thick = 0.12 * (1.0 - 0.72 * (xs_w * 2.0) ** 2)
            front_v = np.stack((wx + xs_w * ww, np.full(7, -0.40, dtype=np.float32), wz + bow_z - thick * 0.5), axis=1)
            back_v = np.stack((wx + xs_w * ww, np.full(7, -0.40, dtype=np.float32), wz + bow_z + thick * 0.5), axis=1)
            w_verts = np.vstack((front_v, back_v)).astype(np.float32)
            w_quads = np.array([[k, 7 + k, 7 + k + 1, k + 1] for k in range(6)], dtype=np.int32)
            fade_c = max(0.0, math.sin(drift * math.pi)) ** 0.7
            f_rgb = (
                _clamp(86.0 * fade_c + 44.0, 50.0, 198.0),
                _clamp(112.0 * fade_c + 56.0, 68.0, 214.0),
                _clamp(146.0 * fade_c + 64.0, 96.0, 232.0),
            )
            mb.add_quads(w_verts, w_quads, f_rgb, emissive=True, double_sided=True, bias=-0.16)

        # Clean non-overlapping horizontal moonlit water-reflection strips strictly above waves (y=-0.31)
        for r_i in range(16):
            u_r = r_i / 15.0
            rz = 12.1 + u_r * 12.2
            rx = math.sin(t_sec * 0.80 + r_i * 1.42) * (0.38 + 0.26 * bass_rms) * (1.0 - 0.35 * u_r)
            rw = (0.62 + 0.36 * math.sin(beat_1x * math.pi + r_i * 1.1)) * (1.18 - 0.42 * u_r)
            rd = 0.14 + 0.04 * u_r
            # Perspective fade & gentle shimmer toward moon horizon
            lum = 0.72 + 0.28 * (1.0 - 0.35 * u_r) + 0.08 * math.sin(t_sec * 1.8 + r_i)
            col_r = (
                _clamp(182.0 * lum, 120.0, 228.0),
                _clamp(202.0 * lum, 140.0, 238.0),
                _clamp(228.0 * lum, 168.0, 246.0),
            )
            # Single clean thin horizontal ribbon quad strictly above wave geometry (y=-0.31, bias=-0.34)
            hw_r = rw * 0.5
            hd_r = rd * 0.5
            r_verts = np.array(
                [
                    [rx - hw_r, -0.31, rz - hd_r],
                    [rx - hw_r, -0.31, rz + hd_r],
                    [rx + hw_r, -0.31, rz + hd_r],
                    [rx + hw_r, -0.31, rz - hd_r],
                ],
                dtype=np.float32,
            )
            mb.add_quads(r_verts, np.array([[0, 1, 2, 3]], dtype=np.int32), col_r, emissive=True, double_sided=True, bias=-0.34)
        return mb.compile()

    # Biomes 1 & 2: desert sand/quartz glints + distant circling hawk OR alpine snow & spindrift motes
    if biome_idx == 1:
        # Single distant soaring hawk silhouette circling lazily high in the blue canyon sky gap
        h_ang = t_sec * 0.24 + 0.75
        hx = 3.6 * math.sin(h_ang)
        hz = 16.4 + 2.2 * math.cos(h_ang)
        hy = 7.5 + 0.42 * math.sin(h_ang * 1.8)
        h_dir = np.array([3.6 * 0.24 * math.cos(h_ang), 0.10 * math.cos(h_ang * 1.8), -2.2 * 0.24 * math.sin(h_ang)], dtype=np.float32)
        # Predominantly steady thermal soaring glide with occasional subtle wingtip adjust
        hawk_flap = 0.24 + 0.16 * math.sin(t_sec * 1.25)
        _add_soaring_bird(mb, np.array([hx, hy, hz], dtype=np.float32), h_dir, wingspan=1.22, flap=hawk_flap, rgb=(48, 30, 28))

    col_p = (242, 206, 146) if biome_idx == 1 else (228, 240, 250)
    for p_i in range(14):
        px = ((p_i % 7) - 3) * 2.4 + math.sin(t_sec * 0.8 + p_i) * 0.8
        py = 0.8 + ((p_i * 0.7 - t_sec * (0.45 if biome_idx == 2 else -0.15)) % 4.8)
        pz = 2.5 + (p_i % 5) * 2.4
        sz = 0.07 + 0.04 * high_flux
        mb.add_box((px, py, pz), (sz, sz, sz), col_p, emissive=True)
    if biome_idx == 2:
        # Low wind-driven spindrift ice motes skimming across the glacier snowfield surface
        for sp_i in range(12):
            sx = (((sp_i * 2.1 + t_sec * (2.6 + 0.6 * bass_rms)) % 16.0) - 8.0)
            sz_p = 2.2 + (sp_i % 6) * 2.0 + math.sin(t_sec * 0.9 + sp_i) * 0.35
            sy = float(_glacial_height(sx, sz_p)) + 0.18 + 0.14 * ((sp_i % 3) * 0.5)
            ssz = 0.045 + 0.025 * high_flux * shimmer_2x
            mb.add_box((sx, sy, sz_p), (ssz * 2.4, ssz * 0.6, ssz * 0.7), (232, 242, 250), emissive=True)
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

    # Subtle 1x beat/bass breathing on camera (calm/flattened in Acts 2 & 3 via bob_scale)
    breath_y = 0.08 * biome.bob_scale * math.sin(beat_1x * math.pi * 0.5) * (0.4 + 0.6 * bass_rms)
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
        fov_deg = _lerp(biome.exit_start_fov, 62.0, u_exit)
        if t_in_sec < PORTAL_WIPE_HALF_SEC:
            wipe_alpha = 1.0 - _smoothstep(0.0, PORTAL_WIPE_HALF_SEC, t_in_sec)
            wipe_style = prev_biome.wipe_style
            wipe_rgb = prev_biome.wipe_rgb
            wipe_ring_rgb = prev_biome.wipe_ring_rgb
    elif b_idx < len(biomes) - 1 and t_to_end < PORTAL_ZOOM_IN_SEC:
        # Zooming smoothly toward foreground portal object, stopping cleanly before near-clip plane
        stop_pos = biome.portal_stop_pos if biome.portal_stop_pos is not None else biome.portal_target_pos
        u_zoom = _smoothstep(0.0, max(0.4, PORTAL_ZOOM_IN_SEC - 0.25), PORTAL_ZOOM_IN_SEC - t_to_end)
        cam_pos = (
            biome.portal_approach_pos * (1.0 - u_zoom)
            + stop_pos * u_zoom
        ).astype(np.float32)
        look_at = biome.portal_target_pos.copy()
        fov_deg = _lerp(62.0, biome.portal_end_fov, u_zoom)
        if t_to_end < PORTAL_WIPE_HALF_SEC:
            wipe_alpha = _smoothstep(0.0, PORTAL_WIPE_HALF_SEC, PORTAL_WIPE_HALF_SEC - t_to_end)
    else:
        # Cut cleanly between 3 slow panning/orbiting scenic camera angles synced to biome elapsed time
        n_angles = len(biome.cam_angles)
        cut_period = 14.0
        angle_i = int(t_in_sec // cut_period) % n_angles
        local_u = (t_in_sec % cut_period) / cut_period
        base_pos, base_look = biome.cam_angles[angle_i]
        orbit_pan = math.sin((local_u - 0.5) * math.pi) * (1.45 * biome.pan_scale)
        orbit_z = (
            (local_u - 0.5) * (0.45 * biome.pan_scale)
            if biome.yaw_pan_scale > 0.0
            else (local_u - 0.5) * (1.1 * (0.65 + 0.35 * biome.pan_scale))
        )
        cam_pos = (base_pos + np.array([orbit_pan, breath_y, orbit_z], dtype=np.float32)).astype(np.float32)
        yaw_shift = math.sin((local_u - 0.5) * math.pi) * biome.yaw_pan_scale
        look_at = (base_look + np.array([orbit_pan * 0.25 + yaw_shift, 0.0, 0.0], dtype=np.float32)).astype(np.float32)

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
        self._scale_x: float = self.native_w / float(NATIVE_W)
        self._scale_y: float = self.native_h / float(NATIVE_H)

        self.biomes: tuple[BiomeScene, ...] = build_all_biomes()
        self._bayer: np.ndarray | None = None
        self._sky_surfaces: list[Any | None] = [None] * len(self.biomes)
        self._native_surf = self.pg.Surface((self.native_w, self.native_h))
        self._fx_surf = self.pg.Surface((self.native_w, self.native_h), self.pg.SRCALPHA)
        self._out_surf = (
            self._native_surf
            if (self.width == self.native_w and self.height == self.native_h)
            else self.pg.Surface((self.width, self.height))
        )
        # Precomputed deterministic upper-sky starfield for Biome 7 (Pacific Coast Return)
        star_rng = np.random.default_rng(20888)
        mx_s = max(6, int(round(6.0 * self._scale_x)))
        my_s = max(5, int(round(5.0 * self._scale_y)))
        self._night_stars: tuple[tuple[int, int, float, float, int], ...] = tuple(
            (
                int(star_rng.integers(mx_s, max(mx_s + 1, self.native_w - mx_s))),
                int(star_rng.integers(my_s, max(my_s + 1, int(self.native_h * 0.46)))),
                float(star_rng.uniform(0.0, 2.0 * math.pi)),
                float(star_rng.uniform(0.9, 2.6)),
                2 if i < 10 else (1 if float(star_rng.random()) > 0.25 else 0),
            )
            for i in range(56)
        )
        # Pre-baked smooth radial gradient halo & atmospheric wisp sprites (zero concentric banding!)
        self._sun_halo_surf = self._bake_radial_halo(120, (248, 198, 108), (242, 162, 74), max_alpha=96.0, power=2.1)
        self._horizon_haze_surf = self._bake_radial_halo(96, (250, 208, 118), (240, 162, 76), max_alpha=54.0, power=1.9)
        self._moon_halo_surf = self._bake_radial_halo(96, (206, 224, 248), (156, 186, 228), max_alpha=84.0, power=2.2)
        self._ember_halo_surf = self._bake_radial_halo(76, (250, 188, 76), (226, 86, 30), max_alpha=110.0, power=2.3)
        self._steam_puff_surf = self._bake_radial_halo(64, (190, 132, 118), (144, 88, 86), max_alpha=34.0, power=1.9)
        self._fumarole_wisp_surf = self._bake_radial_halo(68, (206, 148, 152), (124, 86, 126), max_alpha=56.0, power=1.9)
        self._dust_wisp_surf = self._bake_radial_halo(64, (226, 156, 102), (206, 128, 78), max_alpha=24.0, power=2.0)
        self._spindrift_surf = self._bake_radial_halo(64, (232, 242, 250), (196, 220, 240), max_alpha=28.0, power=2.1)
        self._crevasse_glow_surf = self._bake_radial_halo(72, (74, 232, 244), (24, 138, 194), max_alpha=54.0, power=2.1)
        self._emerald_mist_surf = self._bake_radial_halo(64, (58, 192, 164), (24, 96, 94), max_alpha=26.0, power=2.0)
        self._coast_mist_surf = self._bake_radial_halo(64, (124, 152, 186), (72, 98, 134), max_alpha=24.0, power=2.0)
        self.last_triangle_count: int = 0
        self.last_biome_id: str = self.biomes[0].biome_id

    def _bake_radial_halo(
        self,
        radius: int,
        inner_rgb: tuple[int, int, int],
        outer_rgb: tuple[int, int, int],
        *,
        max_alpha: float,
        power: float = 2.0,
    ) -> Any:
        """Pre-render a smooth Bayer-dithered radial glow sprite with zero hard bands."""
        r = max(8, int(radius))
        sz = r * 2
        coords = (np.arange(sz, dtype=np.float32) - (r - 0.5)) / float(r)
        gx, gy = np.meshgrid(coords, coords, indexing="ij")
        dist = np.sqrt(gx * gx + gy * gy)
        t = np.clip(1.0 - dist, 0.0, 1.0)
        falloff = t ** power
        bayer = build_bayer_dither_map(sz, sz)
        alpha = np.clip(falloff * max_alpha + bayer * 0.65, 0.0, 255.0).astype(np.uint8)
        alpha[dist >= 1.0] = 0
        mix = np.clip(dist, 0.0, 1.0)[:, :, None]
        c_in = np.array(inner_rgb, dtype=np.float32)[None, None, :]
        c_out = np.array(outer_rgb, dtype=np.float32)[None, None, :]
        rgb = np.clip(c_in * (1.0 - mix) + c_out * mix, 0.0, 250.0).astype(np.uint8)
        surf = self.pg.Surface((sz, sz), self.pg.SRCALPHA)
        self.pg.surfarray.pixels3d(surf)[:] = rgb
        self.pg.surfarray.pixels_alpha(surf)[:] = alpha
        return surf

    def _blit_scaled_halo(self, dest: Any, halo_surf: Any, cx: float, cy: float, radius: float) -> None:
        """Blit a pre-baked smooth radial halo scaled to ``radius`` centered at (cx, cy)."""
        rad = max(6, int(round(radius)))
        diam = rad * 2
        scaled = self.pg.transform.smoothscale(halo_surf, (diam, diam))
        dest.blit(scaled, (int(round(cx)) - rad, int(round(cy)) - rad))

    def _blit_stretched_halo(
        self, dest: Any, halo_surf: Any, cx: float, cy: float, rx: float, ry: float
    ) -> None:
        """Blit a pre-baked smooth radial sprite stretched into an elliptical wisp/band."""
        rad_x = max(6, int(round(rx)))
        rad_y = max(4, int(round(ry)))
        scaled = self.pg.transform.smoothscale(halo_surf, (rad_x * 2, rad_y * 2))
        dest.blit(scaled, (int(round(cx)) - rad_x, int(round(cy)) - rad_y))

    def _get_sky_surface(self, biome_idx: int) -> Any:
        """Return (and lazily bake) the Bayer-dithered sky surface for ``biome_idx``."""
        surf = self._sky_surfaces[biome_idx]
        if surf is None:
            surf = self._bake_sky(self.biomes[biome_idx])
            self._sky_surfaces[biome_idx] = surf
        return surf

    def _bake_sky(self, biome: BiomeScene) -> Any:
        """Pre-render a 4x4 Bayer-dithered sky gradient surface at native resolution."""
        if self._bayer is None:
            self._bayer = build_bayer_dither_map(self.native_h, self.native_w)
        y_frac = np.linspace(0.0, 1.0, self.native_h, dtype=np.float32)[:, None, None]
        if biome.biome_id == "red_canyon":
            # Clear Southwest blue desert sky above & through the arch, warming smoothly near the low horizon
            top_c = np.array((42.0, 96.0, 174.0), dtype=np.float32)[None, None, :]
            mid_c = np.array((104.0, 164.0, 224.0), dtype=np.float32)[None, None, :]
            hor_c = np.array((232.0, 174.0, 118.0), dtype=np.float32)[None, None, :]
            t_up = np.clip(y_frac / 0.44, 0.0, 1.0)
            t_up = t_up * t_up * (3.0 - 2.0 * t_up)
            t_lo = np.clip((y_frac - 0.44) / 0.24, 0.0, 1.0)
            t_lo = t_lo * t_lo * (3.0 - 2.0 * t_lo)
            grad = top_c * (1.0 - t_up) + mid_c * t_up
            grad = grad * (1.0 - t_lo) + hor_c * t_lo
        elif biome.biome_id == "glacial_peak":
            # Warm dawn/alpenglow sky: pale alpine blue -> soft lavender mid-sky -> warm peach/gold horizon glow
            x_frac = np.linspace(0.0, 1.0, self.native_w, dtype=np.float32)[None, :, None]
            top_c = np.array(biome.sky_top, dtype=np.float32)[None, None, :]
            mid_c = np.array((158.0, 168.0, 210.0), dtype=np.float32)[None, None, :]
            hor_c = np.array(biome.sky_horizon, dtype=np.float32)[None, None, :]
            t_up = np.clip(y_frac / 0.34, 0.0, 1.0)
            t_up = t_up * t_up * (3.0 - 2.0 * t_up)
            t_lo = np.clip((y_frac - 0.26) / 0.32, 0.0, 1.0)
            t_lo = t_lo * t_lo * (3.0 - 2.0 * t_lo)
            grad_y = top_c * (1.0 - t_up) + mid_c * t_up
            grad_y = grad_y * (1.0 - t_lo) + hor_c * t_lo
            # Subtle warm peach/gold sunrise glow concentrated cleanly over the low left-side horizon saddle
            dx_s = (x_frac - 0.22) / 0.44
            dy_s = (y_frac - 0.48) / 0.20
            sun_w = np.exp(-(dx_s * dx_s + dy_s * dy_s)) * 0.54
            gold_c = np.array((248.0, 206.0, 152.0), dtype=np.float32)[None, None, :]
            grad = grad_y * (1.0 - sun_w) + gold_c * sun_w
        else:
            top = np.array(biome.sky_top, dtype=np.float32)[None, None, :]
            hor = np.array(biome.sky_horizon, dtype=np.float32)[None, None, :]
            # Smooth sky -> horizon curve
            grad = top * (1.0 - y_frac ** 0.78) + hor * (y_frac ** 0.78)
        dithered = np.clip(grad + self._bayer[:, :, None], 0.0, 236.0).astype(np.uint8)
        # Pygame surfarray expects (W, H, 3)
        surf = self.pg.surfarray.make_surface(np.transpose(dithered, (1, 0, 2)))
        return surf

    def _project_mesh_arrays(
        self,
        mesh: MeshData,
        biome: BiomeScene,
        cam_pos: np.ndarray,
        right: np.ndarray,
        up: np.ndarray,
        fwd: np.ndarray,
        focal: float,
        bass_rms: float,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
        """Project a single MeshData into screen-space (sx, sy, sort_key, final_rgb) arrays."""
        if mesh.tri_count == 0:
            return None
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
            return None

        f_k = f[keep]
        norms = mesh.normals[keep]
        cols = mesh.rgb[keep]
        emis = mesh.emissive[keep]
        ds = mesh.double_sided[keep]
        biases = mesh.bias[keep]

        # Strict outward backface cull for single-sided closed solids (prevents grazing pops)
        v0_w = mesh.verts[f_k[:, 0]]
        to_cam = cam_pos[None, :] - v0_w
        front = (np.sum(norms * to_cam, axis=1) > 0.0) | ds
        if not np.any(front):
            return None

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
            return None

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
        sort_key = (depths + biases).astype(np.float32)
        return sx, sy, sort_key, final_rgb

    def _project_and_draw_meshes(
        self,
        meshes: tuple[MeshData, ...],
        biome: BiomeScene,
        cam_pos: np.ndarray,
        right: np.ndarray,
        up: np.ndarray,
        fwd: np.ndarray,
        focal: float,
        bass_rms: float,
    ) -> int:
        """Project static + dynamic meshes and depth-sort ALL triangles in one unified Painter pass."""
        batches: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
        for mesh in meshes:
            res = self._project_mesh_arrays(mesh, biome, cam_pos, right, up, fwd, focal, bass_rms)
            if res is not None:
                batches.append(res)
        if not batches:
            return 0
        if len(batches) == 1:
            sx, sy, sort_key, final_rgb = batches[0]
        else:
            sx = np.concatenate([b[0] for b in batches], axis=0)
            sy = np.concatenate([b[1] for b in batches], axis=0)
            sort_key = np.concatenate([b[2] for b in batches], axis=0)
            final_rgb = np.concatenate([b[3] for b in batches], axis=0)

        order = np.argsort(-sort_key)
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

    def _draw_night_stars(
        self,
        fx: Any,
        t_sec: float,
        shimmer: float,
        high_flux: float,
        sy_u: float,
    ) -> None:
        """Render twinkling Biome 7 night-sky stars scaled cleanly for 480x360 or 4K."""
        w, h = self.native_w, self.native_h
        if sy_u <= 1.25:
            for sx, sy, phase, freq, tier in self._night_stars:
                tw = 0.42 + 0.58 * (0.5 + 0.5 * math.sin(t_sec * freq + phase))
                alpha = int(_clamp((68.0 + 132.0 * tw + 26.0 * high_flux * shimmer), 40.0, 228.0))
                if tier == 0:
                    fx.set_at((sx, sy), (194, 210, 236, int(alpha * 0.72)))
                elif tier == 1:
                    fx.set_at((sx, sy), (218, 230, 248, alpha))
                else:
                    fx.set_at((sx, sy), (236, 242, 252, alpha))
                    glint_a = int(alpha * 0.46)
                    for dx_s, dy_s in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                        nx_s, ny_s = sx + dx_s, sy + dy_s
                        if 0 <= nx_s < w and 0 <= ny_s < h:
                            fx.set_at((nx_s, ny_s), (206, 222, 246, glint_a))
            return

        r0 = max(1, int(round(0.30 * sy_u)))
        r1 = max(2, int(round(0.42 * sy_u)))
        r2 = max(2, int(round(0.56 * sy_u)))
        glint_len = max(3, int(round(1.55 * sy_u)))
        glint_w = max(1, int(round(0.32 * sy_u)))
        for sx, sy, phase, freq, tier in self._night_stars:
            tw = 0.42 + 0.58 * (0.5 + 0.5 * math.sin(t_sec * freq + phase))
            alpha = int(_clamp((68.0 + 132.0 * tw + 26.0 * high_flux * shimmer), 40.0, 228.0))
            if tier == 0:
                self.pg.draw.circle(fx, (194, 210, 236, int(alpha * 0.78)), (sx, sy), r0)
            elif tier == 1:
                self.pg.draw.circle(fx, (218, 230, 248, alpha), (sx, sy), r1)
            else:
                glint_a = int(alpha * 0.46)
                self.pg.draw.line(fx, (206, 222, 246, glint_a), (sx - glint_len, sy), (sx + glint_len, sy), glint_w)
                self.pg.draw.line(fx, (206, 222, 246, glint_a), (sx, sy - glint_len), (sx, sy + glint_len), glint_w)
                self.pg.draw.circle(fx, (236, 242, 252, alpha), (sx, sy), r2)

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
        sx_u, sy_u = self._scale_x, self._scale_y

        if biome_idx == 4:
            # Volcanic Coast: translucent fumarole steam plumes rising behind dark basalt sea stacks into dusk sky
            fx = self._fx_surf
            fx.fill((0, 0, 0, 0))
            stack_vents = (
                (-7.6, 8.8, 0.0),
                (-4.2, 14.2, 0.23),
                (5.6, 9.8, 0.47),
                (9.0, 15.6, 0.68),
                (0.8, 19.2, 0.84),
            )
            for v_i, (vx, vz, ph0) in enumerate(stack_vents):
                for p_j in range(4):
                    u_rise = (t_sec * (0.068 + 0.014 * (v_i % 2)) + ph0 + p_j * 0.25) % 1.0
                    wy = 5.8 + u_rise * 14.5
                    wx = vx + math.sin(u_rise * math.pi * 2.0 + v_i * 1.4 + t_sec * 0.35) * (1.3 + u_rise * 1.6) + u_rise * 1.6
                    proj = self._project_point((wx, wy, vz), cam_pos, right, up, fwd, focal)
                    if proj is not None:
                        px, py, depth = proj
                        vis = max(0.0, math.sin(u_rise * math.pi)) ** 0.65
                        base_r = max(14.0 * sy_u, ((2.8 + u_rise * 3.0) * focal) / max(1.5, depth))
                        if vis > 0.10:
                            self._blit_stretched_halo(
                                fx,
                                self._fumarole_wisp_surf,
                                px,
                                py,
                                base_r * (1.22 + 0.16 * bass_rms),
                                base_r * (1.02 + 0.26 * u_rise),
                            )
            surf.blit(fx, (0, 0))

        elif biome_idx == 6:
            # Highland Savanna: feathered wispy sunset clouds, smooth sun glow & warm golden horizon haze band
            fx = self._fx_surf
            fx.fill((0, 0, 0, 0))
            for ci in range(5):
                drift = (((t_sec * (2.2 + 0.55 * ci) + ci * 106.0) * sx_u) % (w + 200.0 * sx_u)) - 100.0 * sx_u
                cy = int(h * (0.12 + 0.055 * ci) + math.sin(t_sec * 0.25 + ci) * (3.0 * sy_u))
                cw = int((104 + 36 * (ci % 2)) * sy_u)
                ch = int((11 + 4 * (ci % 3)) * sy_u)
                # Multi-pass soft cloud wisp
                for scale_m, alpha_c, col_c in (
                    (1.22, 10, (232, 158, 100)),
                    (1.00, 14, (240, 174, 112)),
                    (0.68, 15, (248, 198, 130)),
                ):
                    rw = max(8, int(cw * scale_m))
                    rh = max(4, int(ch * scale_m))
                    self.pg.draw.ellipse(fx, (*col_c, alpha_c), (int(drift) - rw // 2, cy - rh // 2, rw, rh))
            proj_sun = self._project_point((0.0, 4.2, 21.5), cam_pos, right, up, fwd, focal)
            if proj_sun is not None:
                sx, sy, depth = proj_sun
                base_r = max(14.0 * sy_u, (3.05 * focal) / max(1.0, depth))
                pulse = 1.0 + 0.045 * bass_rms
                self._blit_scaled_halo(fx, self._sun_halo_surf, sx, sy, base_r * 2.85 * pulse)
                # Soft warm golden horizon haze band sitting just under the sun's lower arc
                haze_y = sy + base_r * 0.94
                self._blit_stretched_halo(
                    fx,
                    self._horizon_haze_surf,
                    sx,
                    haze_y,
                    w * 0.54 * (0.96 + 0.06 * bass_rms),
                    max(18.0 * sy_u, base_r * 0.72),
                )
            surf.blit(fx, (0, 0))

        elif biome_idx == 7:
            # Pacific Coast Return: twinkling starfield, 2 closing shooting stars, horizon mist & moon halo
            fx = self._fx_surf
            fx.fill((0, 0, 0, 0))
            shimmer = 0.5 + 0.5 * math.sin(beat_2x * math.pi)
            self._draw_night_stars(fx, t_sec, shimmer, high_flux, sy_u)
            # 2 slow, subtle shooting stars streaking briefly across the upper night sky in the closing bars
            shooting_stars = (
                (508.0, 2.8, 0.13 * w, 0.08 * h, 0.37 * w, 0.22 * h),
                (524.2, 2.8, 0.86 * w, 0.07 * h, 0.61 * w, 0.21 * h),
            )
            st_line_w = max(1, int(round(0.45 * sy_u))) if sy_u > 1.25 else 1
            for t0_st, dur_st, x0_st, y0_st, x1_st, y1_st in shooting_stars:
                if t0_st <= t_sec <= t0_st + dur_st:
                    u_st = _clamp((t_sec - t0_st) / dur_st, 0.0, 1.0)
                    env_st = max(0.0, math.sin(u_st * math.pi)) ** 0.85
                    tail_span = 0.20
                    n_segs = 10
                    for seg_k in range(n_segs):
                        ua = max(0.0, u_st - tail_span * (1.0 - seg_k / float(n_segs)))
                        ub = max(0.0, u_st - tail_span * (1.0 - (seg_k + 1) / float(n_segs)))
                        if ub <= ua:
                            continue
                        seg_f = ((seg_k + 1) / float(n_segs)) ** 1.6
                        sa = int(_clamp(195.0 * env_st * seg_f, 0.0, 215.0))
                        if sa > 3:
                            pa = (int(round(_lerp(x0_st, x1_st, ua))), int(round(_lerp(y0_st, y1_st, ua))))
                            pb = (int(round(_lerp(x0_st, x1_st, ub))), int(round(_lerp(y0_st, y1_st, ub))))
                            self.pg.draw.line(fx, (216, 232, 252, sa), pa, pb, st_line_w)
                    hx_s = int(round(_lerp(x0_st, x1_st, u_st)))
                    hy_s = int(round(_lerp(y0_st, y1_st, u_st)))
                    head_a = int(_clamp(232.0 * env_st, 0.0, 238.0))
                    if 0 <= hx_s < w and 0 <= hy_s < h and sy_u <= 1.25:
                        fx.set_at((hx_s, hy_s), (242, 248, 255, head_a))
                        if 0 <= hx_s + 1 < w:
                            fx.set_at((hx_s + 1, hy_s), (216, 232, 252, int(head_a * 0.55)))
                    elif 0 <= hx_s < w and 0 <= hy_s < h:
                        self.pg.draw.circle(fx, (242, 248, 255, head_a), (hx_s, hy_s), max(2, int(round(0.65 * sy_u))))
            # Smooth Bayer-dithered moonlight halo behind the 32-sided silver moon disc
            proj_moon = self._project_point((0.0, 7.6, 24.0), cam_pos, right, up, fwd, focal)
            if proj_moon is not None:
                mx, my, depth = proj_moon
                base_r = max(10.0 * sy_u, (2.15 * focal) / max(1.0, depth))
                pulse = 1.0 + 0.035 * bass_rms
                self._blit_scaled_halo(fx, self._moon_halo_surf, mx, my, base_r * 2.95 * pulse)
            # Soft multi-strip horizon mist gradient softening the night ocean/sky seam
            mist_y = int(h * 0.49)
            n_mist_rows = max(36, int(round(36.0 * sy_u)))
            for row in range(n_mist_rows):
                mf = math.sin((row / float(max(1, n_mist_rows - 1))) * math.pi)
                ma = int(20.0 * mf)
                if ma > 0:
                    self.pg.draw.line(fx, (86, 112, 148, ma), (0, mist_y + row), (w - 1, mist_y + row))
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
        beat_1x: float = 0.0,
    ) -> None:
        """Draw biome-specific foreground volumetric overlays (light shafts, mist, glow, spindrift)."""
        surf = self._native_surf
        w, h = self.native_w, self.native_h
        sx_u, sy_u = self._scale_x, self._scale_y
        if biome_idx == 0:
            # Pacific Northwest Misty Forest: 3 soft angled volumetric mist/light shafts filtering down
            beam = self._fx_surf
            beam.fill((0, 0, 0, 0))
            shaft_specs = (
                (0.14, 34.0, 108.0, 0.0),
                (0.46, 42.0, 122.0, 1.8),
                (0.74, 30.0, 96.0, 3.5),
            )
            for s_frac, bw_base, slant, ph in shaft_specs:
                drift = math.sin(t_sec * 0.28 + ph + beat_1x * 0.14) * (14.0 * sx_u)
                x0 = w * s_frac + drift
                bw = (bw_base + 8.0 * bass_rms) * sy_u
                slant_s = slant * sy_u
                # Multi-layer feathered sheath + gentle core so shaft edges read soft and volumetric
                for pad, alpha_m in ((18.0, 7.0 + 4.0 * bass_rms), (6.0, 9.0 + 5.0 * bass_rms + 3.0 * high_flux), (0.0, 7.0 + 4.0 * high_flux)):
                    pad_s = pad * sy_u
                    a_int = int(_clamp(alpha_m, 4.0, 24.0))
                    pts_s = [
                        (int(round(x0 - pad_s)), 0),
                        (int(round(x0 + bw + pad_s)), 0),
                        (int(round(x0 + bw + slant_s + pad_s * 1.4)), int(h * 0.94)),
                        (int(round(x0 + slant_s * 0.72 - pad_s * 1.4)), int(h * 0.94)),
                    ]
                    self.pg.draw.polygon(beam, (196, 224, 212, a_int), pts_s)
            surf.blit(beam, (0, 0))
        elif biome_idx == 1:
            # Red Canyon Desert: faint low drifting terracotta dust wisps sweeping across the sand
            veil = self._fx_surf
            veil.fill((0, 0, 0, 0))
            for i in range(4):
                dx_w = (((t_sec * (16.0 + 4.5 * i) + i * 142.0) * sx_u) % (w + 260.0 * sx_u)) - 130.0 * sx_u
                dy_w = h * (0.67 + 0.055 * i) + math.sin(t_sec * 0.55 + i * 1.7) * (5.0 * sy_u)
                self._blit_stretched_halo(
                    veil,
                    self._dust_wisp_surf,
                    dx_w,
                    dy_w,
                    (118.0 + 28.0 * (i % 2) + 12.0 * bass_rms) * sy_u,
                    (13.0 + 4.0 * (i % 3)) * sy_u,
                )
            surf.blit(veil, (0, 0))
        elif biome_idx == 2:
            # Alpine Glacial Peak: soft internal cyan crevasse glow + low wind-driven spindrift snow streaks
            veil = self._fx_surf
            veil.fill((0, 0, 0, 0))
            # Soft internal cyan glow / depth fog radiating slightly up from the curved J/C meltwater crevasse
            for k_g in (8, 15, 22, 29, 34):
                cx_g = float(_CREVASSE_PTS_XZ[k_g, 0])
                cz_g = float(_CREVASSE_PTS_XZ[k_g, 1])
                proj_c = self._project_point((cx_g, -0.10, cz_g), cam_pos, right, up, fwd, focal)
                if proj_c is not None:
                    gx_p, gy_p, depth = proj_c
                    r_base = max(14.0 * sy_u, (1.45 * focal) / max(1.0, depth))
                    glow_pulse = 1.0 + 0.10 * bass_rms + 0.08 * high_flux
                    self._blit_stretched_halo(
                        veil,
                        self._crevasse_glow_surf,
                        gx_p,
                        gy_p - r_base * 0.24,
                        r_base * 1.25 * glow_pulse,
                        r_base * 0.88 * glow_pulse,
                    )
            # Low wind-driven spindrift snow streaks skimming slowly across the snowfield surface
            for i in range(5):
                sx_d = (((t_sec * (24.0 + 6.0 * (i % 3)) + i * 124.0) * sx_u) % (w + 260.0 * sx_u)) - 130.0 * sx_u
                sy_d = h * (0.58 + 0.068 * i) + math.sin(t_sec * 0.7 + i * 1.3) * (4.0 * sy_u)
                self._blit_stretched_halo(
                    veil,
                    self._spindrift_surf,
                    sx_d,
                    sy_d,
                    (112.0 + 34.0 * (i % 2) + 14.0 * bass_rms) * sy_u,
                    (8.0 + 3.0 * (i % 3)) * sy_u,
                )
            surf.blit(veil, (0, 0))
        elif biome_idx == 3:
            # Turquoise underwater sunbeams slicing down from surface
            beam = self._fx_surf
            beam.fill((0, 0, 0, 0))
            for i in range(4):
                x0 = int(w * (0.16 + 0.22 * i) + math.sin(t_sec * 0.6 + i) * (18.0 * sx_u))
                bw = int((34 + 14 * bass_rms) * sy_u)
                alpha = int(28 + 20 * high_flux)
                self.pg.draw.polygon(
                    beam,
                    (118, 232, 236, alpha),
                    [
                        (x0, 0),
                        (x0 + bw, 0),
                        (x0 + bw + int(round(48.0 * sy_u)), h),
                        (x0 + int(round(26.0 * sy_u)), h),
                    ],
                )
            surf.blit(beam, (0, 0))
        elif biome_idx == 4:
            # Smooth feathered low shoreline steam wisps + smooth warm portal ember halo
            veil = self._fx_surf
            veil.fill((0, 0, 0, 0))
            for i in range(4):
                cx = w * (0.20 + 0.20 * i) + math.sin(t_sec * 0.72 + i * 1.3) * (18.0 * sx_u)
                cy = h * 0.76 - (((t_sec * (16.0 + 4.0 * (i % 2)) + i * 28.0) % 92.0) * sy_u)
                rad = (42.0 + 14.0 * bass_rms) * sy_u
                self._blit_scaled_halo(veil, self._steam_puff_surf, cx, cy, rad)
            # Smooth radial amber halo centered on the floating portal ember at (0.0, 2.6, 6.2)
            proj_ember = self._project_point((0.0, 2.6, 6.2), cam_pos, right, up, fwd, focal)
            if proj_ember is not None:
                ex, ey, depth = proj_ember
                er = max(8.0 * sy_u, (0.60 * focal) / max(0.8, depth))
                flicker = 1.0 + 0.14 * high_flux + 0.08 * bass_rms
                self._blit_scaled_halo(veil, self._ember_halo_surf, ex, ey, er * 3.2 * flicker)
            surf.blit(veil, (0, 0))
        elif biome_idx == 5:
            # Bioluminescent Rainforest: faint low emerald mist wisps skimming across damp floor
            veil = self._fx_surf
            veil.fill((0, 0, 0, 0))
            for i in range(5):
                mx_e = (((t_sec * (7.5 + 2.2 * (i % 3)) + i * 136.0) * sx_u) % (w + 260.0 * sx_u)) - 130.0 * sx_u
                my_e = h * (0.58 + 0.042 * i) + math.sin(t_sec * 0.45 + i * 1.5) * (4.5 * sy_u)
                self._blit_stretched_halo(
                    veil,
                    self._emerald_mist_surf,
                    mx_e,
                    my_e,
                    (126.0 + 28.0 * (i % 2) + 12.0 * bass_rms) * sy_u,
                    (18.0 + 5.0 * (i % 3)) * sy_u,
                )
            surf.blit(veil, (0, 0))
        elif biome_idx == 6:
            # Highland Savanna: subtle backlit golden horizon sheen softening distant kopjes & steppe
            proj_sun = self._project_point((0.0, 4.2, 21.5), cam_pos, right, up, fwd, focal)
            if proj_sun is not None:
                sx, sy, depth = proj_sun
                base_r = max(14.0 * sy_u, (3.05 * focal) / max(1.0, depth))
                veil = self._fx_surf
                veil.fill((0, 0, 0, 0))
                self._blit_stretched_halo(
                    veil,
                    self._horizon_haze_surf,
                    sx,
                    sy + base_r * 1.05,
                    w * 0.48,
                    max(12.0 * sy_u, base_r * 0.42),
                )
                surf.blit(veil, (0, 0))
        elif biome_idx == 7:
            # Pacific Coast Return: faint drifting coastal mist ribbons low over the moonlit water surface
            veil = self._fx_surf
            veil.fill((0, 0, 0, 0))
            for i in range(5):
                mx = (((t_sec * (5.5 + i * 1.6) + i * 144.0) * sx_u) % (w + 280.0 * sx_u)) - 140.0 * sx_u
                my = h * (0.535 + 0.024 * i) + math.sin(t_sec * 0.35 + i * 1.4) * (3.5 * sy_u)
                self._blit_stretched_halo(
                    veil,
                    self._coast_mist_surf,
                    mx,
                    my,
                    (128.0 + 34.0 * (i % 2)) * sy_u,
                    (11.0 + 4.0 * (i % 3)) * sy_u,
                )
            surf.blit(veil, (0, 0))

    def _draw_portal_wipe(self, cam: CameraState) -> None:
        """Render the organic silhouette/iris portal wipe as camera clips through the portal object."""
        alpha = cam.wipe_alpha
        if alpha <= 0.005:
            return
        w, h = self.native_w, self.native_h
        stroke_w = max(4, int(round(4.0 * self._scale_y)))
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
                self.pg.draw.polygon(overlay, (*ring_rgb, int(180 * alpha)), pts, stroke_w)
            elif cam.wipe_style == "facet":
                # Hexagonal crystalline quartz/obsidian facet aperture
                rad = int(min(w, h) * 0.52 * open_frac)
                pts = [
                    (cx + int(rad * math.cos(k * math.pi / 3.0)), cy + int(rad * math.sin(k * math.pi / 3.0)))
                    for k in range(6)
                ]
                self.pg.draw.polygon(overlay, (*ring_rgb, int(210 * alpha)), pts, stroke_w)
            elif cam.wipe_style == "crack":
                # Jagged diagonal meltwater ice lens crack
                rw = int(w * 0.55 * open_frac)
                rh = int(h * 0.26 * open_frac)
                pts = [(cx - rw, cy - rh // 2), (cx, cy - rh), (cx + rw, cy + rh // 2), (cx, cy + rh)]
                self.pg.draw.polygon(overlay, (*ring_rgb, int(200 * alpha)), pts, stroke_w)
            else:
                # Shimmering bubble / glowing ember / golden droplet / solar horizon ring
                rad = max(4, int(min(w, h) * 0.54 * open_frac))
                self.pg.draw.circle(overlay, (*ring_rgb, int(210 * alpha)), (cx, cy), rad, max(5, int(round(5.0 * self._scale_y))))
        self._native_surf.blit(overlay, (0, 0))

    def render_at_time(
        self,
        t_sec: float,
        *,
        beat_1x: float = 0.0,
        beat_2x: float = 0.0,
        bass_rms: float = 0.55,
        high_flux: float = 0.45,
        cam_override: CameraState | None = None,
    ) -> Any:
        """Render a single frame at arbitrary time ``t_sec`` using the renderer's native resolution."""
        cam = (
            cam_override
            if cam_override is not None
            else compute_camera_and_portal(
                t_sec, self.audio.sections, self.biomes, beat_1x, bass_rms, self.audio.duration_sec
            )
        )
        biome = self.biomes[cam.biome_idx]
        self.last_biome_id = biome.biome_id

        # 1) Blit pre-baked 4x4 Bayer-dithered sky gradient
        self._native_surf.blit(self._get_sky_surface(cam.biome_idx), (0, 0))

        # 2) Build camera basis (projection aspect ratio derives cleanly from native_w / native_h)
        fwd = _unit(cam.look_at - cam.cam_pos)
        world_up = np.array([0.0, 1.0, 0.0], dtype=np.float32)
        if abs(float(np.dot(fwd, world_up))) > 0.96:
            world_up = np.array([0.0, 0.0, 1.0], dtype=np.float32)
        right = _unit(np.cross(fwd, world_up))
        up = _unit(np.cross(right, fwd))
        focal = (0.5 * self.native_h) / math.tan(math.radians(cam.fov_deg * 0.5))

        # 2.5) Sky-layer atmospheric details (stars, clouds, sun/moon halos behind 3D silhouettes)
        self._draw_sky_atmosphere(
            cam.biome_idx, t_sec, beat_2x, bass_rms, high_flux, cam.cam_pos, right, up, fwd, focal
        )

        # 3) Render pre-compiled static biome + dynamic audio-reactive props in ONE unified depth sort
        sec_cur = self.audio.sections[cam.biome_idx] if cam.biome_idx < len(self.audio.sections) else None
        dyn_mesh = _build_dynamic_biome_mesh(cam.biome_idx, t_sec, beat_1x, beat_2x, bass_rms, high_flux, section=sec_cur)
        meshes = (biome.static_mesh, dyn_mesh) if dyn_mesh is not None else (biome.static_mesh,)
        tri_count = self._project_and_draw_meshes(
            meshes, biome, cam.cam_pos, right, up, fwd, focal, bass_rms
        )
        self.last_triangle_count = tri_count

        # 4) Biome volumetric atmosphere + foreground-object portal wipe + outro fade
        self._draw_biome_atmosphere(
            cam.biome_idx, t_sec, bass_rms, high_flux, cam.cam_pos, right, up, fwd, focal, beat_1x=beat_1x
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

    def render_frame(self, frame_idx: int) -> Any:
        """Render frame ``frame_idx`` at native resolution and scale to target output surface."""
        idx = int(_clamp(frame_idx, 0, self.audio.total_frames - 1))
        t_sec = idx / float(self.audio.fps)
        return self.render_at_time(
            t_sec,
            beat_1x=float(self.audio.beat_1x[idx]),
            beat_2x=float(self.audio.beat_2x[idx]),
            bass_rms=float(self.audio.bass_rms[idx]),
            high_flux=float(self.audio.high_flux[idx]),
        )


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
