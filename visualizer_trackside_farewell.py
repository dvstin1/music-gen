#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-SA-4.0
# Copyright 2026 Dustin Massop
"""High-detail offline 3D retirement tribute visualizer for ``trackside_farewell``.

Dedicated procedural 3D Pygame + NumPy visualizer celebrating a retiring coworker who runs
a small family motorcycle tire shop (1-2 crew members) and provides trackside superbike
tire support at road-racing circuits (108 BPM, 81 bars, 03:00 exact).

Supports:
  - Interactive preview (``--preview`` / ``--visualize``, 960x720, ``preview`` preset ~18k-25k tris)
  - Deterministic headless MP4 export (``--export-video`` / ``--render-video``, 1280x960 @ 30 FPS,
    ``export`` preset 65,000-90,000 triangles per frame, muxed directly with ``master.ogg``)
  - Multi-rate (1x/2x) audio-reactive choreography reading ``master.ogg`` + optional stems
    (``stem_bass.ogg``, ``stem_drums_groove.ogg``, ``stem_rhodes_keys.ogg``,
    ``stem_srv_lead_guitar.ogg``, ``stem_nylon_guitar.ogg``).
"""
# pylint: disable=too-many-lines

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

DEFAULT_TRACK_NAME: str = "trackside_farewell"
PREVIEW_W: int = 960
PREVIEW_H: int = 720
PREVIEW_FPS: int = 30
EXPORT_W: int = 1280
EXPORT_H: int = 960
EXPORT_FPS: int = 30
DEFAULT_BPM: float = 108.0
DEFAULT_TOTAL_BARS: int = 81
DEFAULT_DURATION_SEC: float = 180.0

CLOSING_TITLE: str = "Happy Retirement \u2014 Enjoy the Ride"
CLOSING_SUBTITLE: str = "Next Stop: Every Track Day"

STEM_FILES: dict[str, tuple[str, ...]] = {
    "bass": ("stem_bass.ogg", "stem_sub_bass.ogg"),
    "drums_groove": ("stem_drums_groove.ogg",),
    "rhodes_keys": ("stem_rhodes_keys.ogg",),
    "srv_lead_guitar": ("stem_srv_lead_guitar.ogg",),
    "nylon_guitar": ("stem_nylon_guitar.ogg",),
    "brass_strings": ("stem_brass_strings.ogg",),
}


@dataclass(frozen=True)
class QualityPreset:  # pylint: disable=too-many-instance-attributes
    """Procedural 3D mesh density parameters targeting preview (~20k) vs export (65k-90k) tris."""

    name: str
    tire_major: int
    tire_minor: int
    tread_blocks: int
    corrugation_ribs: int
    track_segs: int
    track_cross: int
    hill_u: int
    hill_v: int
    tree_count: int
    tree_tiers: int
    bike_wheel_major: int
    bike_wheel_minor: int
    char_sides: int
    shop_extra_stacks: int
    barrier_rows: int


QUALITY_PRESETS: dict[str, QualityPreset] = {
    "preview": QualityPreset(
        name="preview",
        tire_major=11,
        tire_minor=7,
        tread_blocks=5,
        corrugation_ribs=16,
        track_segs=48,
        track_cross=8,
        hill_u=22,
        hill_v=11,
        tree_count=16,
        tree_tiers=4,
        bike_wheel_major=10,
        bike_wheel_minor=6,
        char_sides=6,
        shop_extra_stacks=1,
        barrier_rows=1,
    ),
    "export": QualityPreset(
        name="export",
        tire_major=22,
        tire_minor=12,
        tread_blocks=16,
        corrugation_ribs=44,
        track_segs=96,
        track_cross=14,
        hill_u=46,
        hill_v=22,
        tree_count=42,
        tree_tiers=6,
        bike_wheel_major=18,
        bike_wheel_minor=10,
        char_sides=10,
        shop_extra_stacks=2,
        barrier_rows=2,
    ),
    "ultra": QualityPreset(
        name="ultra",
        tire_major=22,
        tire_minor=12,
        tread_blocks=18,
        corrugation_ribs=50,
        track_segs=108,
        track_cross=14,
        hill_u=52,
        hill_v=24,
        tree_count=48,
        tree_tiers=6,
        bike_wheel_major=20,
        bike_wheel_minor=11,
        char_sides=12,
        shop_extra_stacks=2,
        barrier_rows=2,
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
# Math Utilities & Pre-Compiled Vectorized Mesh Representation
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


def _lerp3(a: tuple[float, float, float], b: tuple[float, float, float], t: float) -> np.ndarray:
    u = float(_clamp(t, 0.0, 1.0))
    return np.array(
        [a[0] + (b[0] - a[0]) * u, a[1] + (b[1] - a[1]) * u, a[2] + (b[2] - a[2]) * u],
        dtype=np.float32,
    )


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
    double_sided: np.ndarray  # (F,) bool (False -> backface culled)
    rim: np.ndarray  # (F,) float32
    bias: np.ndarray  # (F,) float32 depth-sort bias (+ pushes back, - brings forward)

    @property
    def tri_count(self) -> int:
        """Number of triangles in this compiled mesh."""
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
        self._v_offset: int = 0

    def add_raw(  # pylint: disable=too-many-arguments,too-many-positional-arguments
        self,
        verts: np.ndarray,
        faces: np.ndarray,
        rgb: tuple[float, float, float] | np.ndarray,
        *,
        emissive: bool = False,
        double_sided: bool = False,
        rim: float = 0.25,
        bias: float = 0.0,
    ) -> None:
        """Append raw vertices and triangle indices."""
        v_arr = np.asarray(verts, dtype=np.float32)
        f_arr = np.asarray(faces, dtype=np.int32)
        if v_arr.shape[0] == 0 or f_arr.shape[0] == 0:
            return
        n_f = f_arr.shape[0]
        if isinstance(rgb, np.ndarray) and rgb.ndim == 2:
            c_arr = rgb.astype(np.float32)
        else:
            c_arr = np.broadcast_to(np.asarray(rgb, dtype=np.float32), (n_f, 3)).copy()
        self._verts.append(v_arr)
        self._faces.append(f_arr + self._v_offset)
        self._rgb.append(c_arr)
        self._emissive.append(np.full(n_f, bool(emissive), dtype=bool))
        self._double_sided.append(np.full(n_f, bool(double_sided), dtype=bool))
        self._rim.append(np.full(n_f, float(rim), dtype=np.float32))
        self._bias.append(np.full(n_f, float(bias), dtype=np.float32))
        self._v_offset += int(v_arr.shape[0])

    def add_mesh(  # pylint: disable=too-many-arguments,too-many-positional-arguments
        self,
        mesh: MeshData,
        pos: tuple[float, float, float] = (0.0, 0.0, 0.0),
        rot: np.ndarray | None = None,
        scale: tuple[float, float, float] | float = 1.0,
        rgb_tint: tuple[float, float, float] | None = None,
    ) -> None:
        """Instance an already-compiled MeshData with transform into this builder."""
        if mesh.tri_count == 0:
            return
        v = mesh.verts
        if isinstance(scale, (int, float)):
            if abs(float(scale) - 1.0) > 1e-6:
                v = v * np.float32(scale)
        else:
            v = v * np.asarray(scale, dtype=np.float32)[None, :]
        if rot is not None:
            v = v @ rot.T
        v = v + np.asarray(pos, dtype=np.float32)[None, :]

        cols = mesh.rgb if rgb_tint is None else np.clip(mesh.rgb * np.asarray(rgb_tint, dtype=np.float32), 0.0, 255.0)
        self._verts.append(v.astype(np.float32))
        self._faces.append(mesh.faces + self._v_offset)
        self._rgb.append(cols.astype(np.float32))
        self._emissive.append(mesh.emissive.copy())
        self._double_sided.append(mesh.double_sided.copy())
        self._rim.append(mesh.rim.copy())
        self._bias.append(mesh.bias.copy())
        self._v_offset += int(v.shape[0])

    def add_box(  # pylint: disable=too-many-arguments,too-many-positional-arguments,too-many-locals
        self,
        center: tuple[float, float, float],
        sx: float,
        sy: float,
        sz: float,
        rgb: tuple[float, float, float],
        *,
        rot: np.ndarray | None = None,
        emissive: bool = False,
        double_sided: bool = False,
        rim: float = 0.25,
        bias: float = 0.0,
    ) -> None:
        """Add an oriented closed 3D box (12 triangles, outward normals)."""
        hx, hy, hz = sx * 0.5, sy * 0.5, sz * 0.5
        v = np.array(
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
            v = v @ rot.T
        v += np.asarray(center, dtype=np.float32)[None, :]
        faces = np.array(
            [
                [0, 2, 1],
                [0, 3, 2],  # -Z
                [4, 5, 6],
                [4, 6, 7],  # +Z
                [0, 1, 5],
                [0, 5, 4],  # -Y
                [2, 3, 7],
                [2, 7, 6],  # +Y
                [0, 4, 7],
                [0, 7, 3],  # -X
                [1, 2, 6],
                [1, 6, 5],  # +X
            ],
            dtype=np.int32,
        )
        self.add_raw(v, faces, rgb, emissive=emissive, double_sided=double_sided, rim=rim, bias=bias)

    def add_quad(  # pylint: disable=too-many-arguments,too-many-positional-arguments
        self,
        p0: tuple[float, float, float],
        p1: tuple[float, float, float],
        p2: tuple[float, float, float],
        p3: tuple[float, float, float],
        rgb: tuple[float, float, float],
        *,
        emissive: bool = False,
        double_sided: bool = True,
        rim: float = 0.20,
    ) -> None:
        """Add a flat quad split into 2 triangles."""
        v = np.array([p0, p1, p2, p3], dtype=np.float32)
        f = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int32)
        self.add_raw(v, f, rgb, emissive=emissive, double_sided=double_sided, rim=rim)

    def add_tiled_quad(  # pylint: disable=too-many-arguments,too-many-positional-arguments,too-many-locals
        self,
        p0: tuple[float, float, float],
        p1: tuple[float, float, float],
        p2: tuple[float, float, float],
        p3: tuple[float, float, float],
        nu: int,
        nv: int,
        rgb: tuple[float, float, float],
        *,
        double_sided: bool = True,
        rim: float = 0.16,
        bias: float = 0.0,
    ) -> None:
        """Add a subdivided grid quad (2*nu*nv tris) so painter's depth sort never pops."""
        a0 = np.asarray(p0, dtype=np.float32)
        a1 = np.asarray(p1, dtype=np.float32)
        a2 = np.asarray(p2, dtype=np.float32)
        a3 = np.asarray(p3, dtype=np.float32)
        u = np.linspace(0.0, 1.0, nu + 1, dtype=np.float32)[:, None]
        v = np.linspace(0.0, 1.0, nv + 1, dtype=np.float32)[None, :]
        # Bilinear interpolation across (nu+1, nv+1, 3)
        top = a0[None, :] * (1.0 - u) + a1[None, :] * u
        bot = a3[None, :] * (1.0 - u) + a2[None, :] * u
        pts = top[:, None, :] * (1.0 - v[:, :, None]) + bot[:, None, :] * v[:, :, None]
        verts = pts.reshape(-1, 3).astype(np.float32)
        stride = nv + 1
        faces = []
        for i in range(nu):
            for j in range(nv):
                idx0 = i * stride + j
                idx1 = (i + 1) * stride + j
                idx2 = (i + 1) * stride + (j + 1)
                idx3 = i * stride + (j + 1)
                faces.append([idx0, idx1, idx2])
                faces.append([idx0, idx2, idx3])
        self.add_raw(verts, np.array(faces, dtype=np.int32), rgb, double_sided=double_sided, rim=rim, bias=bias)

    def add_cylinder(  # pylint: disable=too-many-arguments,too-many-positional-arguments,too-many-locals
        self,
        p0: tuple[float, float, float],
        p1: tuple[float, float, float],
        r0: float,
        r1: float,
        sides: int,
        rgb: tuple[float, float, float],
        *,
        cap: bool = True,
        emissive: bool = False,
        rim: float = 0.28,
    ) -> None:
        """Add a tapered closed cylinder connecting p0 -> p1."""
        a0 = np.asarray(p0, dtype=np.float32)
        a1 = np.asarray(p1, dtype=np.float32)
        axis = a1 - a0
        length = float(np.linalg.norm(axis))
        if length < 1e-5:
            return
        up = axis / length
        ref = np.array([0.0, 1.0, 0.0], dtype=np.float32) if abs(float(up[1])) < 0.92 else np.array([1.0, 0.0, 0.0], dtype=np.float32)
        u_vec = np.cross(up, ref)
        u_vec /= max(1e-6, float(np.linalg.norm(u_vec)))
        v_vec = np.cross(up, u_vec)

        n = max(4, int(sides))
        ang = np.linspace(0.0, 2.0 * math.pi, n, endpoint=False, dtype=np.float32)
        ca = np.cos(ang)[:, None]
        sa = np.sin(ang)[:, None]
        ring_dir = ca * u_vec[None, :] + sa * v_vec[None, :]
        ring0 = a0[None, :] + ring_dir * float(r0)
        ring1 = a1[None, :] + ring_dir * float(r1)

        verts_list = [ring0, ring1]
        faces_list: list[list[int]] = []
        for i in range(n):
            j = (i + 1) % n
            faces_list.append([i, j, n + j])
            faces_list.append([i, n + j, n + i])
        if cap:
            verts_list.append(a0[None, :])
            verts_list.append(a1[None, :])
            c0_idx = 2 * n
            c1_idx = 2 * n + 1
            for i in range(n):
                j = (i + 1) % n
                faces_list.append([c0_idx, j, i])
                faces_list.append([c1_idx, n + i, n + j])

        verts = np.vstack(verts_list).astype(np.float32)
        faces = np.array(faces_list, dtype=np.int32)
        self.add_raw(verts, faces, rgb, emissive=emissive, double_sided=False, rim=rim)

    def add_torus(  # pylint: disable=too-many-arguments,too-many-positional-arguments,too-many-locals,too-many-statements
        self,
        center: tuple[float, float, float],
        major_r: float,
        minor_r: float,
        major_seg: int,
        minor_seg: int,
        rgb: tuple[float, float, float],
        *,
        axis: str = "y",
        rot: np.ndarray | None = None,
        width_scale: float = 1.0,
        rim: float = 0.30,
        tread_blocks: int = 0,
        tread_rgb: tuple[float, float, float] | None = None,
    ) -> None:
        """Add a high-detail toroidal motorcycle tire with optional 3D tread blocks."""
        nu = max(8, int(major_seg))
        nv = max(6, int(minor_seg))
        u = np.linspace(0.0, 2.0 * math.pi, nu, endpoint=False, dtype=np.float32)
        v = np.linspace(0.0, 2.0 * math.pi, nv, endpoint=False, dtype=np.float32)
        uu, vv = np.meshgrid(u, v, indexing="ij")  # (nu, nv)

        # Slightly wider profile for motorcycle sport slick / treaded tire cross-section
        r_ring = float(major_r) + float(minor_r) * np.cos(vv)
        x_loc = r_ring * np.cos(uu)
        z_loc = r_ring * np.sin(uu)
        y_loc = float(minor_r) * float(width_scale) * np.sin(vv)

        if axis == "x":
            pts = np.stack((y_loc, z_loc, x_loc), axis=-1).reshape(-1, 3)
        elif axis == "z":
            pts = np.stack((x_loc, z_loc, y_loc), axis=-1).reshape(-1, 3)
        else:  # "y" (lying flat in a tire stack)
            pts = np.stack((x_loc, y_loc, z_loc), axis=-1).reshape(-1, 3)

        if rot is not None:
            pts = pts @ rot.T
        pts = pts + np.asarray(center, dtype=np.float32)[None, :]

        ii = np.arange(nu, dtype=np.int32)[:, None]
        jj = np.arange(nv, dtype=np.int32)[None, :]
        inext = (ii + 1) % nu
        jnext = (jj + 1) % nv

        p00 = (ii * nv + jj).reshape(-1)
        p10 = (inext * nv + jj).reshape(-1)
        p11 = (inext * nv + jnext).reshape(-1)
        p01 = (ii * nv + jnext).reshape(-1)

        f1 = np.stack((p00, p10, p11), axis=-1)
        f2 = np.stack((p00, p11, p01), axis=-1)
        faces = np.vstack((f1, f2)).astype(np.int32)
        self.add_raw(pts.astype(np.float32), faces, rgb, double_sided=False, rim=rim)

        # Optional raised 3D tread lugs around the outer crown for treaded street/rain tires
        if tread_blocks > 0:
            t_col = tread_rgb if tread_rgb is not None else (rgb[0] * 0.84, rgb[1] * 0.84, rgb[2] * 0.84)
            outer_r = float(major_r) + float(minor_r) * 0.96
            blk_w = float(minor_r) * float(width_scale) * 1.15
            blk_len = (2.0 * math.pi * outer_r) / float(tread_blocks) * 0.44
            blk_h = float(minor_r) * 0.20
            for k in range(tread_blocks):
                ang = (2.0 * math.pi * k) / float(tread_blocks)
                lx = math.cos(ang) * outer_r
                lz = math.sin(ang) * outer_r
                if axis == "x":
                    loc_c = np.array([0.0, lz, lx], dtype=np.float32)
                    loc_r = _rot_x(ang + 0.28)
                    dims = (blk_w, blk_len, blk_h)
                elif axis == "z":
                    loc_c = np.array([lx, lz, 0.0], dtype=np.float32)
                    loc_r = _rot_z(ang + 0.28)
                    dims = (blk_h, blk_len, blk_w)
                else:
                    loc_c = np.array([lx, 0.0, lz], dtype=np.float32)
                    loc_r = _rot_y(-ang + 0.26)
                    dims = (blk_h, blk_w, blk_len)
                if rot is not None:
                    world_c = tuple((loc_c @ rot.T + np.asarray(center, dtype=np.float32)).tolist())
                    world_r = rot @ loc_r
                else:
                    world_c = (
                        float(loc_c[0]) + center[0],
                        float(loc_c[1]) + center[1],
                        float(loc_c[2]) + center[2],
                    )
                    world_r = loc_r
                self.add_box(world_c, dims[0], dims[1], dims[2], t_col, rot=world_r, rim=rim * 0.8)

    def add_sphere(  # pylint: disable=too-many-arguments,too-many-positional-arguments,too-many-locals
        self,
        center: tuple[float, float, float],
        radii: tuple[float, float, float],
        stacks: int,
        slices: int,
        rgb: tuple[float, float, float],
        *,
        emissive: bool = False,
        rim: float = 0.35,
    ) -> None:
        """Add an ellipsoid / sphere mesh."""
        st = max(4, int(stacks))
        sl = max(6, int(slices))
        phi = np.linspace(0.0, math.pi, st + 1, dtype=np.float32)
        theta = np.linspace(0.0, 2.0 * math.pi, sl, endpoint=False, dtype=np.float32)
        pp, tt = np.meshgrid(phi, theta, indexing="ij")
        x = radii[0] * np.sin(pp) * np.cos(tt) + center[0]
        y = radii[1] * np.cos(pp) + center[1]
        z = radii[2] * np.sin(pp) * np.sin(tt) + center[2]
        verts = np.stack((x, y, z), axis=-1).reshape(-1, 3).astype(np.float32)

        faces: list[list[int]] = []
        for i in range(st):
            for j in range(sl):
                jn = (j + 1) % sl
                a = i * sl + j
                b = i * sl + jn
                c = (i + 1) * sl + jn
                d = (i + 1) * sl + j
                if i > 0:
                    faces.append([a, b, c])
                if i < st - 1:
                    faces.append([a, c, d])
        self.add_raw(verts, np.array(faces, dtype=np.int32), rgb, emissive=emissive, rim=rim)

    def add_pine_tree(  # pylint: disable=too-many-arguments,too-many-positional-arguments,too-many-locals
        self,
        base_pos: tuple[float, float, float],
        height: float,
        radius: float,
        tiers: int,
        rng: np.random.Generator,
        rgb: tuple[float, float, float],
    ) -> None:
        """Add a multi-tier sculpted conifer tree."""
        bx, by, bz = base_pos
        self.add_cylinder(
            (bx, by - 0.2, bz),
            (bx, by + height * 0.36, bz),
            max(0.10, radius * 0.14),
            max(0.06, radius * 0.08),
            5,
            (62.0, 44.0, 32.0),
            rim=0.12,
        )
        spokes = 8 if tiers >= 6 else 6
        for t_i in range(tiers):
            u0 = t_i / float(tiers)
            u1 = (t_i + 1.25) / float(tiers)
            y0 = by + height * (0.18 + 0.74 * u0)
            y1 = by + height * min(1.04, 0.26 + 0.78 * u1)
            tr = radius * ((1.0 - 0.76 * u0) ** 0.9) * float(rng.uniform(0.88, 1.12))
            phase = float(rng.uniform(0.0, 2.0 * math.pi))
            verts = np.zeros((spokes + 1, 3), dtype=np.float32)
            verts[0] = [bx, y1, bz]
            for k in range(spokes):
                ang = phase + (2.0 * math.pi * k) / float(spokes)
                rm = tr * (1.08 if k % 2 == 0 else 0.72)
                verts[k + 1] = [bx + math.cos(ang) * rm, y0 - tr * 0.14, bz + math.sin(ang) * rm]
            faces = [[0, 1 + (k + 1) % spokes, 1 + k] for k in range(spokes)]
            sv = float(rng.uniform(0.86, 1.14))
            self.add_raw(
                verts,
                np.array(faces, dtype=np.int32),
                (rgb[0] * sv, rgb[1] * sv, rgb[2] * sv),
                double_sided=True,
                rim=0.22,
            )

    def compile(self) -> MeshData:
        """Compile all added primitives into contiguous NumPy arrays with precomputed normals."""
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
        verts = np.vstack(self._verts).astype(np.float32)
        faces = np.vstack(self._faces).astype(np.int32)
        rgb = np.vstack(self._rgb).astype(np.float32)
        emissive = np.concatenate(self._emissive)
        double_sided = np.concatenate(self._double_sided)
        rim = np.concatenate(self._rim).astype(np.float32)
        bias = np.concatenate(self._bias).astype(np.float32)

        v0 = verts[faces[:, 0]]
        v1 = verts[faces[:, 1]]
        v2 = verts[faces[:, 2]]
        cross = np.cross(v1 - v0, v2 - v0)
        lens = np.linalg.norm(cross, axis=1, keepdims=True)
        normals = (cross / np.maximum(lens, 1e-6)).astype(np.float32)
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
# Audio Feature Extraction (Multi-Rate 1x / 2x + Stems)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TracksideAudioData:  # pylint: disable=too-many-instance-attributes
    """Per-frame audio-reactive curves and arrangement metadata for Trackside Farewell."""

    fps: int
    total_frames: int
    duration_sec: float
    bpm: float
    total_bars: int
    title_display: str
    bar_float: np.ndarray
    beat_1x: np.ndarray
    beat_2x: np.ndarray
    bass_rms: np.ndarray
    drums_rms: np.ndarray
    drums_flux: np.ndarray
    rhodes_rms: np.ndarray
    srv_rms: np.ndarray
    nylon_rms: np.ndarray
    loaded_stems: tuple[str, ...]


def _stem_rms_curve(  # pylint: disable=too-many-locals
    mono: np.ndarray, total_frames: int, sr: int, fps: int
) -> np.ndarray:
    """Compute normalized per-frame RMS envelope from a mono float32 audio stem."""
    n = mono.shape[0]
    if n < 8:
        return np.zeros(total_frames, dtype=np.float32)
    win = max(64, int(round(sr / float(max(1, fps)))))
    out = np.zeros(total_frames, dtype=np.float32)
    for f in range(total_frames):
        s0 = int(round((f / float(fps)) * sr))
        s1 = min(n, s0 + win)
        if s1 > s0:
            seg = mono[s0:s1]
            out[f] = float(np.sqrt(np.mean(seg * seg) + 1e-12))
    p95 = float(np.percentile(out, 96)) if out.size > 0 else 1.0
    scale = 1.0 / max(1e-4, p95)
    normed = np.clip(out * scale, 0.0, 1.35).astype(np.float32)
    # Light exponential smoothing so visual motion feels organic without jitter
    sm = np.empty_like(normed)
    cur = 0.0
    for f in range(total_frames):
        cur = 0.52 * cur + 0.48 * float(normed[f])
        sm[f] = cur
    return sm


def _flux_from_rms(rms: np.ndarray) -> np.ndarray:
    """Extract normalized positive onset transient flux from an RMS curve."""
    if rms.size < 2:
        return np.zeros_like(rms)
    diff = np.maximum(0.0, np.diff(rms, prepend=rms[0]))
    p95 = float(np.percentile(diff, 96)) if diff.size > 0 else 1.0
    return np.clip(diff / max(1e-4, p95), 0.0, 1.4).astype(np.float32)


def extract_trackside_audio_data(  # pylint: disable=too-many-arguments,too-many-positional-arguments,too-many-locals
    master_mono: np.ndarray,
    sample_rate: int,
    amap: dict[str, Any],
    *,
    fps: int = EXPORT_FPS,
    stem_rms_envelopes: dict[str, np.ndarray] | None = None,
    stem_monos: dict[str, np.ndarray] | None = None,
) -> TracksideAudioData:
    """Extract 1x/2x beat phases and per-stem reactive curves for all frames."""
    dur_sec = max(0.05, master_mono.shape[0] / float(sample_rate))
    total_frames = max(1, int(round(dur_sec * fps)))
    bpm = float(amap.get("bpm", DEFAULT_BPM))
    total_bars = int(amap.get("total_bars", DEFAULT_TOTAL_BARS))
    title_display = str(amap.get("title", "Trackside Farewell"))

    t_arr = np.arange(total_frames, dtype=np.float32) / float(fps)
    beats_per_sec = bpm / 60.0
    beat_phase = t_arr * beats_per_sec
    bar_float = (1.0 + beat_phase / 4.0).astype(np.float32)
    beat_1x = (beat_phase % 1.0).astype(np.float32)
    beat_2x = ((beat_phase * 2.0) % 1.0).astype(np.float32)

    master_rms = _stem_rms_curve(master_mono, total_frames, sample_rate, fps)

    env_map: dict[str, np.ndarray] = {}
    if stem_rms_envelopes:
        for k, arr in stem_rms_envelopes.items():
            env_map[k] = np.asarray(arr[:total_frames], dtype=np.float32)
    if stem_monos:
        for k, sm in stem_monos.items():
            if k not in env_map:
                env_map[k] = _stem_rms_curve(sm, total_frames, sample_rate, fps)

    bass_rms = env_map.get("bass", master_rms)
    drums_rms = env_map.get("drums_groove", master_rms)
    drums_flux = _flux_from_rms(drums_rms)
    rhodes_rms = env_map.get("rhodes_keys", master_rms * np.float32(0.85))
    srv_rms = env_map.get("srv_lead_guitar", np.where((bar_float >= 39.0) & (bar_float < 60.0), master_rms, 0.0).astype(np.float32))
    nylon_rms = env_map.get("nylon_guitar", np.where(bar_float >= 73.0, master_rms, 0.0).astype(np.float32))

    return TracksideAudioData(
        fps=fps,
        total_frames=total_frames,
        duration_sec=dur_sec,
        bpm=bpm,
        total_bars=total_bars,
        title_display=title_display,
        bar_float=bar_float,
        beat_1x=beat_1x,
        beat_2x=beat_2x,
        bass_rms=bass_rms,
        drums_rms=drums_rms,
        drums_flux=drums_flux,
        rhodes_rms=rhodes_rms,
        srv_rms=srv_rms,
        nylon_rms=nylon_rms,
        loaded_stems=tuple(sorted(env_map.keys())),
    )


# ---------------------------------------------------------------------------
# Dynamic Time-of-Day Sky & Lighting Palette (0:00 Sunrise -> 3:00 Indigo Dusk)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TimeOfDayLighting:  # pylint: disable=too-many-instance-attributes
    """Continuous sun angle, sky gradient, directional/rim light & interior lamp state."""

    sky_top: np.ndarray  # (3,) 0..255
    sky_mid: np.ndarray
    sky_hor: np.ndarray
    sun_rgb: np.ndarray
    sun_dir: np.ndarray  # unit vector pointing toward sun
    sun_color: np.ndarray  # (3,) directional light color multiplier
    ambient_color: np.ndarray  # (3,) hemisphere ambient multiplier
    rim_color: np.ndarray  # (3,) silhouette rim tint
    fog_rgb: np.ndarray  # (3,) 0..255
    bay_lamp_level: float  # 0..1 overhead shop lights
    desk_lamp_level: float  # 0..1 warm workbench desk lamp


def compute_time_of_day_lighting(
    t_sec: float,
    srv_rms: float = 0.0,
    nylon_rms: float = 0.0,
) -> TimeOfDayLighting:
    """Interpolate sun, sky, directional/rim lighting & interior shop lamps cleanly across 0..180s."""
    # pylint: disable=too-many-locals
    # Keyframe stops: (t_sec, sky_top, sky_mid, sky_hor, sun_rgb, sun_elev_deg, sun_az_deg,
    #                  sun_col, amb_col, rim_col, fog_rgb)
    stops = (
        (
            0.0,
            (58.0, 88.0, 148.0),
            (176.0, 144.0, 142.0),
            (255.0, 178.0, 102.0),
            (255.0, 224.0, 152.0),
            11.0,
            -26.0,
            (1.12, 0.86, 0.62),
            (0.42, 0.38, 0.44),
            (1.18, 0.72, 0.36),
            (218.0, 168.0, 134.0),
        ),
        (
            32.0,
            (66.0, 128.0, 204.0),
            (136.0, 182.0, 228.0),
            (226.0, 218.0, 198.0),
            (255.0, 246.0, 214.0),
            28.0,
            -18.0,
            (1.06, 0.98, 0.86),
            (0.48, 0.50, 0.56),
            (0.95, 0.88, 0.72),
            (192.0, 206.0, 218.0),
        ),
        (
            85.0,
            (46.0, 118.0, 214.0),
            (108.0, 168.0, 232.0),
            (196.0, 220.0, 238.0),
            (255.0, 252.0, 236.0),
            48.0,
            -6.0,
            (1.08, 1.05, 0.98),
            (0.50, 0.54, 0.60),
            (1.02, 0.98, 0.88),
            (172.0, 198.0, 224.0),
        ),
        (
            128.0,
            (52.0, 114.0, 206.0),
            (118.0, 168.0, 226.0),
            (218.0, 212.0, 192.0),
            (255.0, 244.0, 208.0),
            44.0,
            10.0,
            (1.10, 1.00, 0.86),
            (0.48, 0.50, 0.54),
            (1.12, 0.90, 0.62),
            (188.0, 194.0, 206.0),
        ),
        (
            148.0,
            (44.0, 62.0, 126.0),
            (168.0, 108.0, 96.0),
            (255.0, 146.0, 68.0),
            (255.0, 194.0, 106.0),
            13.0,
            24.0,
            (1.18, 0.76, 0.44),
            (0.38, 0.34, 0.42),
            (1.26, 0.68, 0.30),
            (204.0, 134.0, 92.0),
        ),
        (
            165.0,
            (22.0, 30.0, 68.0),
            (72.0, 56.0, 96.0),
            (218.0, 110.0, 68.0),
            (252.0, 168.0, 86.0),
            4.5,
            26.0,
            (0.68, 0.42, 0.30),
            (0.24, 0.24, 0.34),
            (1.06, 0.56, 0.28),
            (84.0, 60.0, 82.0),
        ),
        (
            180.0,
            (14.0, 20.0, 52.0),
            (46.0, 40.0, 78.0),
            (184.0, 90.0, 62.0),
            (242.0, 138.0, 70.0),
            1.8,
            28.0,
            (0.46, 0.28, 0.24),
            (0.17, 0.18, 0.28),
            (0.94, 0.48, 0.26),
            (54.0, 42.0, 68.0),
        ),
    )

    tc = _clamp(t_sec, 0.0, 180.0)
    idx = 0
    for i in range(len(stops) - 1):
        if stops[i][0] <= tc <= stops[i + 1][0]:
            idx = i
            break
    s0 = stops[idx]
    s1 = stops[min(len(stops) - 1, idx + 1)]
    span = max(1e-5, s1[0] - s0[0])
    u = _smoothstep(0.0, 1.0, (tc - s0[0]) / span)

    sky_top = _lerp3(s0[1], s1[1], u)
    sky_mid = _lerp3(s0[2], s1[2], u)
    sky_hor = _lerp3(s0[3], s1[3], u)
    sun_rgb = _lerp3(s0[4], s1[4], u)
    elev = math.radians(_lerp(s0[5], s1[5], u))
    azim = math.radians(_lerp(s0[6], s1[6], u))
    sun_dir = np.array(
        [math.cos(elev) * math.sin(azim), math.sin(elev), math.cos(elev) * math.cos(azim)],
        dtype=np.float32,
    )
    sun_dir /= max(1e-6, float(np.linalg.norm(sun_dir)))

    sun_col = _lerp3(s0[7], s1[7], u)
    amb_col = _lerp3(s0[8], s1[8], u)
    rim_col = _lerp3(s0[9], s1[9], u)
    fog_rgb = _lerp3(s0[10], s1[10], u)

    # Section B SRV guitar-solo warm amber intensity surge on rim & directional warmth
    if 84.0 <= tc <= 132.0:
        solo_boost = 0.26 * _clamp(srv_rms, 0.0, 1.2)
        rim_col = rim_col + np.array([solo_boost * 1.15, solo_boost * 0.58, solo_boost * 0.14], dtype=np.float32)

    # Interior shop lighting: stays warmly lit throughout Section C dusk (retiring from
    # technical writing while continuing to run the tire shop and track-day weekends!)
    if tc < 58.0:
        bay_lamp = 0.92
        desk_lamp = 0.35
    elif tc < 158.0:
        bay_lamp = 0.0
        desk_lamp = 0.0
    else:
        bay_lamp = 0.88
        desk_lamp = 0.88 + 0.22 * _clamp(nylon_rms, 0.0, 1.2)

    return TimeOfDayLighting(
        sky_top=sky_top,
        sky_mid=sky_mid,
        sky_hor=sky_hor,
        sun_rgb=sun_rgb,
        sun_dir=sun_dir,
        sun_color=sun_col,
        ambient_color=amb_col,
        rim_color=rim_col,
        fog_rgb=fog_rgb,
        bay_lamp_level=float(bay_lamp),
        desk_lamp_level=float(desk_lamp),
    )


# ---------------------------------------------------------------------------
# Procedural 3D Asset Prototypes (Shop, Cargo Van, Superbikes, Circuit, Crew)
# ---------------------------------------------------------------------------


def _build_superbike_meshes(
    preset: QualityPreset,
    fairing_rgb: tuple[float, float, float],
    accent_rgb: tuple[float, float, float],
) -> tuple[MeshData, MeshData, MeshData]:
    """Build high-detail sportbike chassis, cast-spoke wheel+slick, and electric tire warmer."""
    # pylint: disable=too-many-locals
    b = MeshBuilder()
    dark_metal = (48.0, 52.0, 58.0)
    alloy = (176.0, 182.0, 192.0)
    carbon = (34.0, 36.0, 42.0)
    gold_fork = (206.0, 164.0, 58.0)
    rotor_steel = (146.0, 152.0, 162.0)

    # Twin-spar aluminum frame beams (left & right)
    for sx in (-0.15, 0.15):
        b.add_cylinder((sx, 0.56, -0.34), (sx * 0.85, 0.82, 0.42), 0.042, 0.048, 8, alloy, rim=0.45)
        b.add_cylinder((sx, 0.42, -0.30), (sx * 0.9, 0.56, -0.34), 0.036, 0.040, 6, dark_metal, rim=0.35)
        # Rear swingarm arms
        b.add_cylinder((sx * 0.95, 0.42, -0.30), (sx * 0.88, 0.34, -0.78), 0.036, 0.030, 8, alloy, rim=0.42)
        # Inverted gold front forks
        b.add_cylinder((sx * 0.72, 0.92, 0.46), (sx * 0.72, 0.34, 0.74), 0.030, 0.024, 10, gold_fork, rim=0.55)
        # Dual perforated front brake rotors & radial calipers
        b.add_torus((sx * 0.70, 0.34, 0.74), 0.155, 0.014, 16, 6, rotor_steel, axis="x", width_scale=0.38, rim=0.60)
        b.add_box((sx * 0.74, 0.38, 0.62), 0.04, 0.08, 0.09, (192.0, 152.0, 46.0), rim=0.50)

    # Sculpted aerodynamic nose cowl, side fairings, belly pan & tail section
    b.add_box((0.0, 0.74, 0.56), 0.44, 0.38, 0.52, fairing_rgb, rot=_rot_x(-0.34), rim=0.55)
    b.add_box((0.0, 0.66, 0.78), 0.34, 0.24, 0.26, fairing_rgb, rot=_rot_x(-0.55), rim=0.60)
    # Headlight / race number plate panel
    b.add_box((0.0, 0.72, 0.88), 0.24, 0.18, 0.05, (244.0, 246.0, 250.0), rot=_rot_x(-0.48), emissive=False, rim=0.50)
    # Tinted aerodynamic windscreen
    b.add_box((0.0, 0.98, 0.60), 0.34, 0.26, 0.04, (42.0, 56.0, 74.0), rot=_rot_x(-0.78), double_sided=True, rim=0.65)
    # Side fairings with racing stripe accents & lower belly pan
    for sx in (-0.21, 0.21):
        b.add_box((sx, 0.54, 0.16), 0.07, 0.40, 0.74, fairing_rgb, rot=_rot_y(0.08 * (1 if sx > 0 else -1)), rim=0.52)
        b.add_box((sx * 1.06, 0.58, 0.20), 0.04, 0.12, 0.64, accent_rgb, rim=0.58)
    b.add_box((0.0, 0.30, 0.10), 0.36, 0.18, 0.78, carbon, rim=0.35)
    # Sculpted fuel tank & race seat + upswept tail cowl
    b.add_sphere((0.0, 0.86, 0.06), (0.21, 0.16, 0.32), 6, 10, fairing_rgb, rim=0.60)
    b.add_box((0.0, 0.78, -0.34), 0.26, 0.10, 0.42, (32.0, 34.0, 38.0), rim=0.22)
    b.add_box((0.0, 0.88, -0.68), 0.24, 0.16, 0.46, fairing_rgb, rot=_rot_x(0.24), rim=0.55)
    b.add_box((0.0, 0.92, -0.68), 0.18, 0.06, 0.32, accent_rgb, rot=_rot_x(0.24), rim=0.58)
    # Engine block core & radiator
    b.add_box((0.0, 0.48, 0.08), 0.32, 0.30, 0.40, dark_metal, rim=0.30)
    # Clip-on handlebars & grips
    for sx in (-1.0, 1.0):
        b.add_cylinder((sx * 0.11, 0.92, 0.44), (sx * 0.34, 0.87, 0.38), 0.018, 0.020, 6, carbon, rim=0.35)
    # Upswept titanium/carbon race exhaust canister on right side
    b.add_cylinder((0.18, 0.34, 0.02), (0.23, 0.44, -0.42), 0.032, 0.036, 8, alloy, rim=0.52)
    b.add_cylinder((0.24, 0.45, -0.40), (0.26, 0.56, -0.82), 0.056, 0.052, 10, (132.0, 138.0, 146.0), rim=0.58)
    b.add_cylinder((0.26, 0.56, -0.82), (0.265, 0.58, -0.88), 0.048, 0.042, 8, carbon, rim=0.35)
    body_mesh = b.compile()

    # Cast multi-spoke motorcycle wheel + wide slick tire (centered at origin, axle on X)
    wb = MeshBuilder()
    wb.add_torus(
        (0.0, 0.0, 0.0),
        0.245,
        0.088,
        preset.bike_wheel_major,
        preset.bike_wheel_minor,
        (28.0, 30.0, 34.0),
        axis="x",
        width_scale=1.18,
        rim=0.28,
    )
    wb.add_torus((0.0, 0.0, 0.0), 0.182, 0.022, preset.bike_wheel_major, 8, alloy, axis="x", width_scale=1.55, rim=0.55)
    wb.add_cylinder((-0.075, 0.0, 0.0), (0.075, 0.0, 0.0), 0.046, 0.046, 8, dark_metal, rim=0.40)
    for k in range(6):
        ang = (2.0 * math.pi * k) / 6.0
        wb.add_cylinder(
            (0.0, 0.0, 0.0),
            (0.0, math.sin(ang) * 0.18, math.cos(ang) * 0.18),
            0.014,
            0.012,
            5,
            alloy,
            rim=0.48,
        )
    wheel_mesh = wb.compile()

    # Quilted electric tire warmer sleeve wrapping around the slick + glowing indicator LED box
    wmb = MeshBuilder()
    wmb.add_torus(
        (0.0, 0.0, 0.0),
        0.246,
        0.104,
        max(14, preset.bike_wheel_major),
        max(8, preset.bike_wheel_minor),
        (196.0, 38.0, 34.0),
        axis="x",
        width_scale=1.30,
        rim=0.42,
    )
    # Black elasticized side skirt trim + thermostat LED indicator pod
    wmb.add_torus((0.0, 0.0, 0.0), 0.195, 0.018, 14, 6, (28.0, 30.0, 34.0), axis="x", width_scale=2.2, rim=0.20)
    wmb.add_box((0.12, 0.22, 0.18), 0.04, 0.06, 0.08, (26.0, 28.0, 32.0), rim=0.25)
    wmb.add_box((0.145, 0.23, 0.18), 0.02, 0.028, 0.028, (255.0, 74.0, 42.0), emissive=True, rim=0.0)
    warmer_mesh = wmb.compile()

    return body_mesh, wheel_mesh, warmer_mesh


def _build_cargo_van_meshes(
    preset: QualityPreset,
) -> tuple[MeshData, MeshData, MeshData, MeshData, MeshData]:
    """Build detailed service cargo van: chassis, left/right rear doors, wheel & interior tire rack."""
    # pylint: disable=too-many-locals
    b = MeshBuilder()
    van_white = (224.0, 226.0, 232.0)
    stripe_red = (196.0, 44.0, 42.0)
    stripe_gold = (224.0, 168.0, 56.0)
    trim = (42.0, 46.0, 54.0)
    glass = (52.0, 72.0, 96.0)
    steel = (118.0, 126.0, 138.0)

    # Boxy service cargo van hull (van faces +Z; rear doors open at Z = -2.45)
    # Floor pan & lower rocker skirt
    b.add_box((0.0, 0.44, 0.0), 2.08, 0.22, 4.90, trim, rim=0.20)
    # Cargo box side walls segmented into 4 panels so interior tires never Z-pop through sides!
    for sx in (-1.00, 1.00):
        for seg_i in range(4):
            cz = -2.44 + (seg_i + 0.5) * (3.72 / 4.0)
            seg_len = 3.72 / 4.0 + 0.01
            b.add_box((sx, 1.38, cz), 0.12, 1.66, seg_len, van_white, rim=0.38)
            b.add_box((sx * 1.06, 1.12, cz), 0.03, 0.18, seg_len * 0.98, stripe_red, rim=0.45)
            b.add_box((sx * 1.06, 1.28, cz), 0.03, 0.08, seg_len * 0.98, stripe_gold, rim=0.48)
    # Cargo roof & front cab bulkhead
    b.add_box((0.0, 2.24, -0.40), 2.08, 0.14, 4.10, van_white, rim=0.38)
    b.add_box((0.0, 1.36, 1.18), 1.92, 1.62, 0.10, (148.0, 152.0, 160.0), rim=0.22)
    # Cab body, hood, sloped windshield, side windows, mirrors, headlights & grille
    b.add_box((0.0, 0.92, 1.88), 2.04, 0.84, 1.22, van_white, rim=0.40)
    b.add_box((0.0, 1.68, 1.60), 1.98, 0.88, 0.86, van_white, rim=0.38)
    b.add_box((0.0, 1.72, 2.12), 1.84, 0.74, 0.08, glass, rot=_rot_x(-0.36), rim=0.65)
    for sx in (-1.01, 1.01):
        b.add_box((sx, 1.68, 1.62), 0.05, 0.56, 0.78, glass, rim=0.60)
        b.add_box((sx * 1.14, 1.56, 1.98), 0.14, 0.24, 0.12, trim, rim=0.30)
    b.add_box((0.0, 0.82, 2.50), 1.36, 0.36, 0.08, trim, rim=0.25)
    for sx in (-0.78, 0.78):
        b.add_box((sx, 0.88, 2.50), 0.32, 0.20, 0.08, (255.0, 244.0, 206.0), emissive=True, rim=0.0)
        b.add_box((sx * 1.16, 1.08, -2.44), 0.14, 0.40, 0.08, (218.0, 42.0, 36.0), emissive=True, rim=0.0)
    # Heavy-duty roof utility rack
    for sx in (-0.86, 0.86):
        b.add_cylinder((sx, 2.38, -2.25), (sx, 2.38, 1.40), 0.032, 0.032, 6, steel, rim=0.45)
    for rz in (-2.1, -1.0, 0.1, 1.2):
        b.add_cylinder((-0.86, 2.38, rz), (0.86, 2.38, rz), 0.026, 0.026, 6, steel, rim=0.45)
    # Interior multi-tier steel tire racks bolted inside left & right walls
    for sx in (-0.64, 0.64):
        for rz in (-2.15, -0.75, 0.65):
            b.add_cylinder((sx, 0.55, rz), (sx, 2.08, rz), 0.025, 0.025, 6, (186.0, 62.0, 44.0), rim=0.35)
        for ry in (1.16, 1.72):
            b.add_cylinder((sx - 0.18, ry, -2.20), (sx - 0.18, ry, 0.80), 0.022, 0.022, 6, steel, rim=0.35)
            b.add_cylinder((sx + 0.18, ry, -2.20), (sx + 0.18, ry, 0.80), 0.022, 0.022, 6, steel, rim=0.35)
    van_body = b.compile()

    # Left & Right hinged rear doors (local origin at hinge pivot so _rot_y swings cleanly!)
    dl = MeshBuilder()
    dl.add_box((0.48, 0.0, 0.0), 0.96, 1.62, 0.10, van_white, rim=0.36)
    dl.add_box((0.48, 0.34, -0.05), 0.72, 0.52, 0.04, glass, rim=0.55)
    dl.add_box((0.48, -0.26, -0.05), 0.92, 0.16, 0.04, stripe_red, rim=0.42)
    door_l = dl.compile()

    dr = MeshBuilder()
    dr.add_box((-0.48, 0.0, 0.0), 0.96, 1.62, 0.10, van_white, rim=0.36)
    dr.add_box((-0.48, 0.34, -0.05), 0.72, 0.52, 0.04, glass, rim=0.55)
    dr.add_box((-0.48, -0.26, -0.05), 0.92, 0.16, 0.04, stripe_red, rim=0.42)
    door_r = dr.compile()

    # Cargo van wheel (axle on X)
    vw = MeshBuilder()
    vw.add_torus(
        (0.0, 0.0, 0.0),
        0.28,
        0.11,
        max(14, preset.tire_major - 4),
        max(8, preset.tire_minor - 2),
        (30.0, 32.0, 36.0),
        axis="x",
        width_scale=1.15,
        rim=0.24,
    )
    vw.add_cylinder((-0.09, 0.0, 0.0), (0.09, 0.0, 0.0), 0.18, 0.18, 10, (164.0, 170.0, 180.0), rim=0.45)
    van_wheel = vw.compile()

    # Loaded slick motorcycle tires sitting tucked cleanly inside the van's interior steel racks
    rt = MeshBuilder()
    for sx in (-0.56, 0.56):
        for ry in (0.86, 1.48):
            for tz in (-1.92, -1.56, -1.20, -0.84, -0.48, -0.12):
                rt.add_torus(
                    (sx, ry, tz),
                    0.20,
                    0.072,
                    max(12, preset.tire_major - 4),
                    max(8, preset.tire_minor - 2),
                    (32.0, 34.0, 38.0),
                    axis="z",
                    width_scale=1.08,
                    rim=0.26,
                )
    rack_tires = rt.compile()

    return van_body, door_l, door_r, van_wheel, rack_tires


def _build_single_tire_mesh(preset: QualityPreset, treaded: bool = False) -> MeshData:
    """Pre-compile a single motorcycle slick or treaded tire (lying flat in XZ, Y-up)."""
    b = MeshBuilder()
    rubber = (30.0, 32.0, 36.0) if not treaded else (36.0, 38.0, 42.0)
    b.add_torus(
        (0.0, 0.0, 0.0),
        0.24,
        0.086,
        preset.tire_major,
        preset.tire_minor,
        rubber,
        axis="y",
        width_scale=1.12,
        rim=0.30,
        tread_blocks=preset.tread_blocks if treaded else 0,
    )
    return b.compile()


def _build_pressure_gauge_mesh() -> MeshData:
    """Removable analog dial tire pressure gauge (brass bezel, white face, red needle & chuck)."""
    b = MeshBuilder()
    b.add_cylinder((0.0, 0.0, -0.025), (0.0, 0.0, 0.025), 0.095, 0.095, 14, (192.0, 152.0, 56.0), rim=0.55)
    b.add_cylinder((0.0, 0.0, 0.024), (0.0, 0.0, 0.032), 0.080, 0.080, 14, (244.0, 242.0, 234.0), rim=0.35)
    b.add_box((0.02, 0.02, 0.036), 0.062, 0.012, 0.008, (224.0, 38.0, 34.0), rot=_rot_z(0.62), emissive=False, rim=0.25)
    # Hose stem & brass air chuck
    b.add_cylinder((0.0, -0.09, 0.0), (0.0, -0.24, 0.0), 0.016, 0.014, 8, (36.0, 38.0, 42.0), rim=0.20)
    b.add_cylinder((0.0, -0.24, 0.0), (0.05, -0.28, 0.0), 0.018, 0.014, 8, (198.0, 160.0, 62.0), rim=0.50)
    # Hanging loop at top
    b.add_torus((0.0, 0.11, 0.0), 0.022, 0.006, 10, 6, (186.0, 190.0, 196.0), axis="z", rim=0.45)
    return b.compile()


def _build_paddock_stand_mesh() -> MeshData:
    """Tubular steel rear paddock stand supporting a parked superbike rear axle."""
    b = MeshBuilder()
    stand_red = (198.0, 44.0, 40.0)
    roller_dark = (34.0, 36.0, 42.0)
    for sx in (-0.22, 0.22):
        # Upright swingarm spool arms & lower ground skid rails
        b.add_cylinder((sx, 0.34, -0.78), (sx, 0.04, -0.84), 0.018, 0.018, 6, stand_red, rim=0.40)
        b.add_cylinder((sx, 0.04, -0.84), (sx, 0.04, -1.24), 0.018, 0.018, 6, stand_red, rim=0.40)
        # Small dual caster wheels at rear bend
        b.add_cylinder((sx - 0.03, 0.03, -0.86), (sx + 0.03, 0.03, -0.86), 0.035, 0.035, 8, roller_dark, rim=0.25)
    # Rear lift crossbar handle
    b.add_cylinder((-0.22, 0.04, -1.24), (0.22, 0.04, -1.24), 0.018, 0.018, 6, stand_red, rim=0.40)
    return b.compile()


def _build_workbench_writing_props_mesh(
    lid_open_frac: float = 1.0,
    book_open_frac: float = 1.0,
) -> MeshData:
    """Build articulated laptop & technical manuals/notebooks on the shop workbench (Section C)."""
    # pylint: disable=too-many-locals
    b = MeshBuilder()
    chassis = (176.0, 182.0, 190.0)
    key_dark = (38.0, 42.0, 48.0)

    # 1) Articulated Laptop at (-1.35, 0.985, 5.38), hinge at Z = 5.52 facing -Z
    lx, ly, lz = -1.35, 0.985, 5.38
    b.add_box((lx, ly, lz), 0.44, 0.022, 0.30, chassis, rim=0.45)
    b.add_box((lx, ly + 0.013, lz + 0.01), 0.38, 0.008, 0.16, key_dark, rim=0.25)
    b.add_box((lx, ly + 0.013, lz - 0.10), 0.12, 0.008, 0.07, (124.0, 130.0, 140.0), rim=0.30)

    lid_ang = _lerp(0.03, 1.72, _clamp(lid_open_frac, 0.0, 1.0))
    lid_rot = _rot_x(lid_ang)
    hinge = np.array([lx, ly + 0.014, lz + 0.145], dtype=np.float32)
    lid_c = hinge + np.array([0.0, 0.012, -0.145], dtype=np.float32) @ lid_rot.T
    b.add_box(tuple(lid_c), 0.44, 0.016, 0.29, chassis, rot=lid_rot, rim=0.48)
    # Bright glowing technical-documentation screen on inner face (visible when open)
    if lid_open_frac > 0.12:
        scr_c = hinge + np.array([0.0, 0.002, -0.145], dtype=np.float32) @ lid_rot.T
        b.add_box(tuple(scr_c), 0.39, 0.006, 0.24, (226.0, 238.0, 250.0), rot=lid_rot, emissive=True, rim=0.0)
        for line_i, loff in enumerate((-0.20, -0.15, -0.10)):
            bar_w = 0.30 if line_i != 2 else 0.21
            bar_c = hinge + np.array([-0.02, -0.003, loff], dtype=np.float32) @ lid_rot.T
            b.add_box(tuple(bar_c), bar_w, 0.005, 0.018, (64.0, 88.0, 128.0), rot=lid_rot, emissive=True, rim=0.0)

    # 2) Stack of Technical Manuals & Spiral Notebooks at (-0.74, 0.985, 5.38)
    mx, my, mz = -0.74, 0.985, 5.38
    # Bottom navy-blue technical manual + cream page block
    b.add_box((mx, my + 0.018, mz), 0.30, 0.044, 0.24, (44.0, 68.0, 116.0), rot=_rot_y(0.06), rim=0.35)
    b.add_box((mx - 0.004, my + 0.018, mz - 0.006), 0.285, 0.032, 0.228, (238.0, 232.0, 218.0), rot=_rot_y(0.06), rim=0.22)
    # Middle forest-teal reference binder
    b.add_box((mx + 0.01, my + 0.060, mz - 0.01), 0.28, 0.040, 0.23, (46.0, 108.0, 98.0), rot=_rot_y(-0.08), rim=0.35)
    b.add_box((mx + 0.006, my + 0.060, mz - 0.015), 0.265, 0.028, 0.218, (242.0, 238.0, 226.0), rot=_rot_y(-0.08), rim=0.22)
    # Top notebook whose cover briskly folds shut
    nb_y = my + 0.092
    b.add_box((mx - 0.01, nb_y, mz + 0.01), 0.26, 0.022, 0.21, (244.0, 240.0, 228.0), rim=0.24)
    cover_ang = _lerp(0.02, 2.35, _clamp(book_open_frac, 0.0, 1.0))
    cov_rot = _rot_z(cover_ang)
    spine = np.array([mx - 0.14, nb_y + 0.012, mz + 0.01], dtype=np.float32)
    cov_c = spine + np.array([0.13, 0.006, 0.0], dtype=np.float32) @ cov_rot.T
    b.add_box(tuple(cov_c), 0.26, 0.010, 0.215, (186.0, 62.0, 48.0), rot=cov_rot, rim=0.38)
    # Pen resting beside manuals
    b.add_cylinder((mx + 0.22, my + 0.008, mz - 0.08), (mx + 0.25, my + 0.008, mz + 0.09), 0.008, 0.008, 6, (34.0, 42.0, 56.0), rim=0.45)

    return b.compile()


def _build_character_mesh(  # pylint: disable=too-many-arguments,too-many-positional-arguments,too-many-locals,too-many-statements
    preset: QualityPreset,
    *,
    shirt_rgb: tuple[float, float, float],
    pants_rgb: tuple[float, float, float],
    vest_rgb: tuple[float, float, float] | None = None,
    cap_rgb: tuple[float, float, float] | None = None,
    helmet_rgb: tuple[float, float, float] | None = None,
    left_arm_pitch: float = 0.0,
    right_arm_pitch: float = 0.0,
    left_arm_roll: float = 0.12,
    right_arm_roll: float = -0.12,
    head_nod: float = 0.0,
    head_yaw: float = 0.0,
    torso_lean: float = 0.0,
    knee_bend: float = 0.0,
    hold_mug: bool = False,
    hold_board: bool = False,
    hold_tire: bool = False,
    thumbs_up: bool = False,
) -> MeshData:
    """Build an articulated 3D character (specialist, shop crew, or helmeted superbike rider)."""
    b = MeshBuilder()
    sides = preset.char_sides
    skin = (224.0, 182.0, 148.0)
    boots = (34.0, 32.0, 36.0)

    # Legs (pelvis Y = 0.90)
    pelvis_y = 0.90 - 0.18 * knee_bend
    for sx in (-0.13, 0.13):
        knee_z = 0.24 * knee_bend
        knee_y = 0.46 - 0.08 * knee_bend
        b.add_cylinder((sx, pelvis_y, 0.0), (sx * 1.05, knee_y, knee_z), 0.092, 0.076, sides, pants_rgb, rim=0.25)
        b.add_cylinder((sx * 1.05, knee_y, knee_z), (sx, 0.08, -0.05 * knee_bend), 0.074, 0.062, sides, pants_rgb, rim=0.25)
        b.add_box((sx, 0.05, 0.04 - 0.05 * knee_bend), 0.11, 0.10, 0.22, boots, rim=0.22)

    # Torso & optional shop vest
    t_rot = _rot_x(torso_lean)
    sh_y = pelvis_y + 0.56 * math.cos(torso_lean)
    sh_z = 0.56 * math.sin(torso_lean)
    b.add_box((0.0, pelvis_y + 0.28, sh_z * 0.5), 0.40, 0.56, 0.23, shirt_rgb, rot=t_rot, rim=0.30)
    if vest_rgb is not None:
        b.add_box((0.0, pelvis_y + 0.29, sh_z * 0.5), 0.425, 0.52, 0.25, vest_rgb, rot=t_rot, rim=0.38)
        # High-vis reflective trim strip across retiring specialist's shop vest
        b.add_box((0.0, pelvis_y + 0.20, sh_z * 0.5), 0.435, 0.06, 0.26, (238.0, 224.0, 86.0), rot=t_rot, rim=0.45)

    # Head + distinctive shop cap OR full-face racing helmet
    head_c = (0.0, sh_y + 0.19, sh_z + 0.02)
    h_rot = _rot_y(head_yaw) @ _rot_x(head_nod)
    if helmet_rgb is not None:
        b.add_sphere(head_c, (0.145, 0.155, 0.175), 6, max(8, sides), helmet_rgb, rim=0.58)
        # Tinted racing visor
        v_off = np.array([0.0, 0.01, 0.13], dtype=np.float32) @ h_rot.T
        b.add_box(
            (head_c[0] + float(v_off[0]), head_c[1] + float(v_off[1]), head_c[2] + float(v_off[2])),
            0.22,
            0.09,
            0.08,
            (28.0, 36.0, 52.0),
            rot=h_rot,
            rim=0.65,
        )
    else:
        b.add_sphere(head_c, (0.115, 0.130, 0.120), 6, max(8, sides), skin, rim=0.35)
        if cap_rgb is not None:
            b.add_sphere((head_c[0], head_c[1] + 0.075, head_c[2]), (0.122, 0.075, 0.128), 5, max(8, sides), cap_rgb, rim=0.40)
            brim_off = np.array([0.0, 0.055, 0.125], dtype=np.float32) @ h_rot.T
            b.add_box(
                (head_c[0] + float(brim_off[0]), head_c[1] + float(brim_off[1]), head_c[2] + float(brim_off[2])),
                0.20,
                0.022,
                0.12,
                cap_rgb,
                rot=h_rot,
                rim=0.42,
            )
        else:
            b.add_sphere((head_c[0], head_c[1] + 0.06, head_c[2] - 0.02), (0.118, 0.085, 0.120), 5, max(8, sides), (62.0, 48.0, 38.0), rim=0.25)

    # Articulated Left & Right Arms (upper arm + forearm + hand)
    for is_right, pitch, roll in (
        (False, left_arm_pitch, left_arm_roll),
        (True, right_arm_pitch, right_arm_roll),
    ):
        sx = 0.25 if is_right else -0.25
        sh_p = np.array([sx, sh_y - 0.04, sh_z], dtype=np.float32)
        a_rot = _rot_x(pitch) @ _rot_z(roll)
        elb_p = sh_p + np.array([0.0, -0.28, 0.0], dtype=np.float32) @ a_rot.T
        hand_p = elb_p + np.array([0.0, -0.24, 0.12], dtype=np.float32) @ a_rot.T
        b.add_cylinder(tuple(sh_p), tuple(elb_p), 0.062, 0.054, max(6, sides - 2), shirt_rgb, rim=0.28)
        b.add_cylinder(tuple(elb_p), tuple(hand_p), 0.052, 0.044, max(6, sides - 2), skin if helmet_rgb is None else shirt_rgb, rim=0.28)
        b.add_sphere(tuple(hand_p), (0.048, 0.048, 0.052), 4, 6, skin if helmet_rgb is None else (34.0, 36.0, 40.0), rim=0.30)

        if is_right and hold_mug:
            mp = hand_p + np.array([0.0, 0.04, 0.05], dtype=np.float32)
            b.add_cylinder((float(mp[0]), float(mp[1]) - 0.05, float(mp[2])), (float(mp[0]), float(mp[1]) + 0.06, float(mp[2])), 0.045, 0.045, 8, (238.0, 232.0, 222.0), rim=0.45)
        if is_right and thumbs_up:
            tp = hand_p + np.array([0.0, 0.06, 0.02], dtype=np.float32)
            b.add_cylinder(tuple(hand_p), tuple(tp), 0.018, 0.016, 6, skin if helmet_rgb is None else (238.0, 224.0, 86.0), rim=0.42)
        if is_right and hold_board:
            bp = hand_p + np.array([-0.14, 0.22, 0.14], dtype=np.float32)
            b.add_box(tuple(bp), 0.68, 0.44, 0.035, (28.0, 32.0, 38.0), rim=0.35)
            # High-contrast pit board lap numbers (+P1 / BOX)
            b.add_box((float(bp[0]), float(bp[1]) + 0.09, float(bp[2]) + 0.024), 0.56, 0.10, 0.014, (242.0, 218.0, 54.0), emissive=True, rim=0.0)
            b.add_box((float(bp[0]), float(bp[1]) - 0.08, float(bp[2]) + 0.024), 0.44, 0.09, 0.014, (244.0, 246.0, 250.0), emissive=True, rim=0.0)

    if hold_tire:
        b.add_torus((0.0, pelvis_y + 0.24, 0.42), 0.23, 0.082, max(12, preset.tire_major - 6), max(6, preset.tire_minor - 4), (30.0, 32.0, 36.0), axis="z", width_scale=1.1, rim=0.28)

    return b.compile()


# ---------------------------------------------------------------------------
# Pre-Compiled Static Scene 1: Family Motorcycle Tire Shop & Driveway
# ---------------------------------------------------------------------------


def build_shop_static_scene(preset: QualityPreset) -> MeshData:
    """Build high-detail Family Tire Shop (corrugated facade, workbench, machines, tire stacks)."""
    # pylint: disable=too-many-locals,too-many-branches,too-many-statements
    b = MeshBuilder()
    rng = np.random.default_rng(8101)
    slick_tire = _build_single_tire_mesh(preset, treaded=False)
    tread_tire = _build_single_tire_mesh(preset, treaded=True)

    # 1) Exterior asphalt driveway & sunlit lawn/verge + clean concrete workshop floor (layered via bias!)
    b.add_tiled_quad((-36.0, -0.04, -32.0), (36.0, -0.04, -32.0), (36.0, -0.04, 22.0), (-36.0, -0.04, 22.0), 10, 10, (74.0, 96.0, 62.0), rim=0.10, bias=4.5)
    b.add_tiled_quad((-10.5, -0.01, -28.0), (10.5, -0.01, -28.0), (10.5, -0.01, -5.0), (-10.5, -0.01, -5.0), 8, 8, (66.0, 68.0, 74.0), rim=0.14, bias=2.6)
    # Shop concrete slab (X in [-6.2, 6.2], Z in [-5.2, 6.2])
    b.add_tiled_quad((-6.2, 0.01, -5.2), (6.2, 0.01, -5.2), (6.2, 0.01, 6.2), (-6.2, 0.01, 6.2), 10, 10, (126.0, 128.0, 134.0), rim=0.18, bias=1.8)
    # Subtle yellow safety bay floor markings
    for sx in (-3.3, 3.3):
        b.add_tiled_quad((sx - 0.08, 0.025, -4.8), (sx + 0.08, 0.025, -4.8), (sx + 0.08, 0.025, 3.8), (sx - 0.08, 0.025, 3.8), 1, 6, (224.0, 184.0, 56.0), rim=0.18, bias=1.2)

    # 2) Brick lower facade + 3D corrugated metal upper walls + pitched roof
    brick_rgb = (146.0, 76.0, 62.0)
    metal_rgb = (168.0, 174.0, 182.0)
    trim_red = (178.0, 46.0, 44.0)
    interior_wall = (196.0, 192.0, 182.0)

    # Back wall (Z = 6.2) & Left/Right walls (X = +-6.2) pushed back cleanly via bias so pegboard/tires pop!
    b.add_tiled_quad((-6.2, 0.0, 6.22), (6.2, 0.0, 6.22), (6.2, 4.70, 6.22), (-6.2, 4.70, 6.22), 8, 4, interior_wall, rim=0.20, bias=0.8)
    b.add_tiled_quad((-6.22, 0.0, -5.2), (-6.22, 0.0, 6.2), (-6.22, 4.70, 6.2), (-6.22, 4.70, -5.2), 8, 4, interior_wall, rim=0.20, bias=0.8)
    b.add_tiled_quad((6.22, 0.0, 6.2), (6.22, 0.0, -5.2), (6.22, 4.70, -5.2), (6.22, 4.70, 6.2), 8, 4, interior_wall, rim=0.20, bias=0.8)
    # Front wall flanking the wide open bay doorway (X in [-3.4, 3.4], Y in [0, 3.35])
    b.add_box((-4.85, 0.85, -5.2), 2.9, 1.70, 0.28, brick_rgb, rim=0.28)
    b.add_box((4.85, 0.85, -5.2), 2.9, 1.70, 0.28, brick_rgb, rim=0.28)
    b.add_box((-4.85, 3.20, -5.2), 2.9, 3.00, 0.26, metal_rgb, rim=0.34)
    b.add_box((4.85, 3.20, -5.2), 2.9, 3.00, 0.26, metal_rgb, rim=0.34)
    for hx in (-4.2, -1.4, 1.4, 4.2):
        b.add_box((hx, 4.02, -5.2), 2.82, 1.36, 0.26, metal_rgb, rim=0.35, bias=0.35)
    # 3D Corrugated metal siding vertical ribs on front fascia (clear of signboard area)
    n_ribs = preset.corrugation_ribs
    for i in range(n_ribs):
        u = i / float(max(1, n_ribs - 1))
        rx = -6.0 + 12.0 * u
        if abs(rx) > 3.45:
            b.add_box((rx, 3.20, -5.36), 0.08, 2.96, 0.05, (152.0, 158.0, 168.0), rim=0.40)
        elif abs(rx) > 3.18:
            b.add_box((rx, 4.02, -5.36), 0.08, 1.30, 0.05, (152.0, 158.0, 168.0), rim=0.40)
    # Red awning cornice & shop sign board mounted cleanly on the exterior front facade (-Z)
    b.add_box((0.0, 3.42, -5.58), 7.6, 0.22, 0.44, trim_red, rim=0.45)
    b.add_box((0.0, 4.10, -5.54), 6.2, 0.86, 0.14, (36.0, 42.0, 54.0), rim=0.36)
    b.add_box((0.0, 4.10, -5.66), 5.8, 0.66, 0.05, (242.0, 234.0, 212.0), rim=0.42)
    # Sign emblem: stylized tire ring + red accent bar on exterior shop sign
    b.add_torus((-2.15, 4.10, -5.76), 0.20, 0.06, 14, 6, (30.0, 32.0, 38.0), axis="z", rim=0.30)
    b.add_box((0.45, 4.22, -5.74), 3.6, 0.14, 0.04, trim_red, rim=0.35)
    b.add_box((0.45, 3.96, -5.74), 3.1, 0.12, 0.04, (44.0, 52.0, 68.0), rim=0.35)
    # Pitched metal roof + interior ceiling rafters & overhead bay light fixtures
    b.add_box((-3.25, 5.10, 0.5), 6.8, 0.18, 12.2, (92.0, 98.0, 108.0), rot=_rot_z(0.18), rim=0.30)
    b.add_box((3.25, 5.10, 0.5), 6.8, 0.18, 12.2, (92.0, 98.0, 108.0), rot=_rot_z(-0.18), rim=0.30)
    for lz in (-2.4, 0.8, 3.8):
        b.add_box((0.0, 4.46, lz), 11.8, 0.14, 0.16, (88.0, 72.0, 56.0), rim=0.18)
        for lx in (-2.2, 2.2):
            b.add_box((lx, 4.30, lz), 1.4, 0.08, 0.24, (238.0, 240.0, 242.0), rim=0.25)
            # Warm glowing underside fluorescent/LED diffuser strips (shop stays warmly lit at dusk!)
            b.add_box((lx, 4.255, lz), 1.32, 0.025, 0.18, (255.0, 242.0, 212.0), emissive=True, rim=0.0)

    # 3) Interior Heavy Workbench, Pegboard Wall, Desk Lamp & Coffee Station (Back Wall Z ~ 5.4)
    # Segmented into 4 sections with positive depth bias so tabletop props (laptop/manuals/wheel) never Z-pop!
    for seg_i in range(4):
        b.add_box((-2.775 + seg_i * 1.05, 0.92, 5.45), 1.06, 0.10, 1.05, (158.0, 118.0, 74.0), rim=0.30, bias=0.45)
    for bx in (-3.1, -1.2, 0.7):
        for bz in (5.0, 5.88):
            b.add_box((bx, 0.45, bz), 0.10, 0.90, 0.10, (54.0, 58.0, 66.0), rim=0.22)
    # Red tool chest under bench + vise on benchtop
    b.add_box((-2.4, 0.46, 5.45), 1.1, 0.82, 0.82, (186.0, 44.0, 40.0), rim=0.38)
    b.add_box((0.1, 1.08, 5.12), 0.24, 0.22, 0.30, (66.0, 96.0, 148.0), rim=0.45)
    # Pegboard tool wall above workbench with dedicated hook at (-0.6, 1.78, 5.95) for tire gauge!
    b.add_box((-1.2, 1.88, 6.02), 3.6, 1.35, 0.06, (164.0, 134.0, 94.0), rim=0.22, bias=-0.15)
    # Pegboard wrench silhouettes & gauge mounting hook
    for wx in (-2.4, -2.1, -1.8, -1.5):
        b.add_box((wx, 1.86, 5.95), 0.05, 0.42 - 0.05 * abs(wx + 2.4), 0.03, (172.0, 178.0, 186.0), rim=0.45, bias=-0.35)
    b.add_cylinder((-0.60, 1.78, 6.02), (-0.60, 1.78, 5.84), 0.016, 0.016, 6, (196.0, 198.0, 204.0), rim=0.45)
    # Cozy warm workbench desk lamp (shines softly during Section C dusk farewell!)
    b.add_cylinder((-0.15, 0.97, 5.55), (-0.15, 1.48, 5.55), 0.04, 0.02, 8, (48.0, 52.0, 58.0), rim=0.35)
    b.add_cylinder((-0.15, 1.48, 5.55), (-0.32, 1.40, 5.38), 0.04, 0.14, 10, (192.0, 138.0, 54.0), rim=0.45)
    b.add_sphere((-0.34, 1.35, 5.35), (0.06, 0.06, 0.06), 5, 8, (255.0, 218.0, 132.0), emissive=True, rim=0.0)
    # Coffee pot & table on right side of back wall
    b.add_box((2.4, 0.78, 5.45), 1.3, 0.08, 0.75, (148.0, 108.0, 72.0), rim=0.25)
    b.add_cylinder((2.2, 0.82, 5.45), (2.2, 1.18, 5.45), 0.11, 0.10, 10, (42.0, 44.0, 48.0), rim=0.35)
    b.add_cylinder((2.55, 0.82, 5.35), (2.55, 0.94, 5.35), 0.045, 0.045, 8, (238.0, 232.0, 222.0), rim=0.40)

    # 4) Pneumatic Tire-Changing Machine Base (Left-Center Bay at X = -2.2, Z = 1.2)
    b.add_box((-2.2, 0.44, 1.2), 0.94, 0.88, 0.94, (186.0, 46.0, 42.0), rim=0.40)
    b.add_box((-2.2, 1.28, 1.62), 0.24, 1.35, 0.26, (58.0, 62.0, 70.0), rim=0.36)
    # Articulated swing-arm & bead-breaker arm
    b.add_box((-2.2, 1.88, 1.30), 0.18, 0.14, 0.78, (186.0, 46.0, 42.0), rim=0.42)
    b.add_cylinder((-2.2, 1.84, 1.05), (-2.2, 1.14, 1.05), 0.032, 0.028, 8, (188.0, 194.0, 202.0), rim=0.52)
    b.add_box((-1.62, 0.36, 1.20), 0.36, 0.42, 0.18, (64.0, 68.0, 76.0), rot=_rot_z(0.28), rim=0.35)

    # 5) Wheel Balancer Machine (Right-Center Bay at X = 3.2, Z = 2.4)
    b.add_box((3.2, 0.56, 2.4), 0.88, 1.12, 0.78, (48.0, 96.0, 166.0), rim=0.40)
    b.add_cylinder((2.76, 0.82, 2.4), (2.36, 0.82, 2.4), 0.035, 0.032, 8, (184.0, 190.0, 198.0), rim=0.52)
    b.add_box((3.2, 1.34, 2.58), 0.62, 0.38, 0.22, (36.0, 40.0, 48.0), rot=_rot_x(-0.22), rim=0.35)
    b.add_box((3.2, 1.34, 2.45), 0.48, 0.24, 0.04, (64.0, 212.0, 134.0), rot=_rot_x(-0.22), emissive=True, rim=0.0)
    # Protective curved balancer hood
    b.add_box((2.58, 1.18, 2.4), 0.58, 0.10, 0.64, (214.0, 64.0, 52.0), rot=_rot_z(0.32), rim=0.45)

    # 6) Tall High-Detail Stacks of Motorcycle Slick & Treaded Tires + Right-Wall Multi-Tier Rack!
    # Multi-tier red/steel tire storage rack directly against the right-hand shop wall (X ~ 5.45)
    # at the crew's tire-pickup waypoint so crew walk right up to actual tire piles & rack!
    rack_red = (184.0, 48.0, 42.0)
    rack_steel = (144.0, 150.0, 160.0)
    for rz in (-2.7, -0.35, 2.0):
        for rx in (5.05, 5.85):
            b.add_cylinder((rx, 0.0, rz), (rx, 2.38, rz), 0.032, 0.032, 6, rack_red, rim=0.35)
        for ry in (0.78, 1.56, 2.32):
            b.add_cylinder((5.05, ry, rz), (5.85, ry, rz), 0.024, 0.024, 6, rack_red, rim=0.35)
    for ry in (0.78, 1.56):
        b.add_cylinder((5.18, ry, -2.75), (5.18, ry, 2.05), 0.026, 0.026, 6, rack_steel, rim=0.40)
        b.add_cylinder((5.72, ry, -2.75), (5.72, ry, 2.05), 0.026, 0.026, 6, rack_steel, rim=0.40)
    # Upright standing slick & treaded tires loaded across both tiers of the right-wall rack
    rack_rot = _rot_x(math.pi * 0.5)
    rack_z_slots = (-2.3, -1.45, -0.60, 0.25, 1.10, 1.72) if preset.shop_extra_stacks >= 2 else (-2.1, -0.7, 0.7, 1.6)
    for tier_i, ty in enumerate((1.06, 1.84)):
        for slot_i, rz in enumerate(rack_z_slots):
            proto = tread_tire if ((tier_i + slot_i) % 2 == 1) else slick_tire
            b.add_mesh(proto, pos=(5.45, ty, rz), rot=rack_rot)

    stack_specs = [
        # Left interior wall stacks (slicks & treaded street tires)
        (-5.1, -2.6, 5, False),
        (-5.1, -1.6, 6, True),
        (-5.1, -0.6, 5, False),
        (-5.1, 0.5, 6, True),
        (-5.1, 1.6, 5, False),
        (-5.1, 2.7, 5, True),
        (-5.1, 3.8, 4, False),
        # Prominent tall stacks right in front of the right-hand tire rack (crew pickup zone!)
        (4.35, -2.2, 5, True),
        (4.35, -1.2, 6, False),
        (4.35, -0.2, 5, True),
        (4.35, 0.8, 6, False),
        (4.35, 1.8, 5, True),
        (5.1, 3.5, 5, False),
        # Exterior display tire stacks flanking the bay entrance
        (-4.5, -6.2, 4, True),
        (-3.8, -6.3, 3, False),
    ]
    if preset.shop_extra_stacks >= 2:
        stack_specs.extend(
            [
                (-4.2, 4.4, 4, False),
                (4.2, 4.4, 4, True),
                (-4.3, -3.6, 4, True),
                (4.8, -6.1, 4, False),
            ]
        )

    for sx, sz, count, is_treaded in stack_specs:
        proto = tread_tire if is_treaded else slick_tire
        for k in range(count):
            jx = float(rng.uniform(-0.025, 0.025))
            jz = float(rng.uniform(-0.025, 0.025))
            yaw = float(rng.uniform(0.0, 2.0 * math.pi))
            b.add_mesh(proto, pos=(sx + jx, 0.11 + k * 0.215, sz + jz), rot=_rot_y(yaw))

    # 7) Exterior Driveway Trees & Perimeter Fence Framing Sunrise/Dusk Horizon
    tree_positions = (
        (-13.5, -16.0, 7.2, 2.4),
        (-15.0, -9.0, 8.0, 2.6),
        (-12.5, -2.0, 7.4, 2.3),
        (13.0, -15.5, 7.8, 2.5),
        (14.8, -8.5, 8.4, 2.7),
        (12.2, -1.5, 7.0, 2.2),
        (-16.0, 7.0, 8.6, 2.8),
        (16.0, 7.5, 8.2, 2.6),
    )
    for tx, tz, th, tr in tree_positions:
        b.add_pine_tree((tx, 0.0, tz), th, tr, preset.tree_tiers, rng, (38.0, 68.0, 44.0))

    return b.compile()


# ---------------------------------------------------------------------------
# Pre-Compiled Static Scene 2: Banked Road-Racing Circuit & Paddock
# ---------------------------------------------------------------------------


def circuit_corner_pose(u: float, lane_offset: float = 0.0) -> tuple[np.ndarray, float, float]:
    """Parametric banked sweeping circuit corner for u in [0, 1].

    Returns ``(world_pos, tangent_yaw, bank_angle_rad)``.
    Corner curves smoothly from (-26, z=28) through apex (0, z=4) out toward (+28, z=26).
    """
    ang = _lerp(-0.98, 0.98, u)
    radius = 25.0 + lane_offset
    cx, cz = 0.0, 29.0
    x = cx + radius * math.sin(ang)
    z = cz - radius * math.cos(ang)
    bank = 0.18 * math.cos(ang * 1.15)  # 10.3 deg authentic road-circuit banking at apex
    y = max(0.0, (lane_offset + 5.0) * math.sin(bank))
    yaw = math.atan2(math.cos(ang), math.sin(ang))  # tangent direction along increasing u
    return np.array([x, y, z], dtype=np.float32), float(yaw), float(bank)


def circuit_corner_curvature(u: float, lane_offset: float = 0.0) -> float:
    """Compute signed XZ-plane track curvature kappa = (dT/ds) . R_right at spline parameter u.

    Sign convention (consistent with local +Z forward, +X right, _rot_z(roll)):
      - kappa < 0: track bends toward rider's LEFT (-X local) -> requires positive roll (> 0)
        so bike & rider lean inward toward the left inside apex curbing.
      - kappa > 0: track bends toward rider's RIGHT (+X local) -> requires negative roll (< 0)
        so bike & rider lean inward toward the right inside apex curbing.
    """
    du = 1e-3
    p_prev, _, _ = circuit_corner_pose(u - du, lane_offset=lane_offset)
    p_curr, yaw, _ = circuit_corner_pose(u, lane_offset=lane_offset)
    p_next, _, _ = circuit_corner_pose(u + du, lane_offset=lane_offset)

    d0 = np.array([float(p_curr[0] - p_prev[0]), float(p_curr[2] - p_prev[2])], dtype=np.float64)
    d1 = np.array([float(p_next[0] - p_curr[0]), float(p_next[2] - p_curr[2])], dtype=np.float64)
    len0 = max(1e-7, float(np.linalg.norm(d0)))
    len1 = max(1e-7, float(np.linalg.norm(d1)))
    dt_ds = ((d1 / len1) - (d0 / len0)) / max(1e-7, 0.5 * (len0 + len1))
    # Bike local +X (rider's right) in world XZ plane under _rot_y(yaw) is (cos(yaw), -sin(yaw))
    return float(dt_ds[0] * math.cos(yaw) - dt_ds[1] * math.sin(yaw))


def _circuit_hill_height(x: float, z: float) -> float:
    """Deterministic rolling hill elevation at world (x, z) behind the road-racing circuit."""
    rise = _clamp((z - 28.0) / 34.0, 0.0, 1.0)
    return (
        rise
        * (
            8.5
            + 3.6 * math.sin(x * 0.085 + 0.5)
            + 2.2 * math.cos(x * 0.16 - z * 0.09)
            + 1.4 * math.sin(z * 0.14)
        )
        - 0.2
    )


def build_circuit_static_scene(preset: QualityPreset) -> MeshData:
    """Build continuous access road, paddock apron, banked corner, barriers & rolling hills."""
    # pylint: disable=too-many-locals,too-many-branches,too-many-statements
    b = MeshBuilder()
    slick_tire = _build_single_tire_mesh(preset, treaded=False)

    # 1) Broad racing complex infield grass, continuous asphalt access road & seamless paddock apron
    b.add_tiled_quad(
        (-68.0, -0.06, -32.0),
        (62.0, -0.06, -32.0),
        (62.0, -0.06, 60.0),
        (-68.0, -0.06, 60.0),
        16,
        14,
        (74.0, 102.0, 58.0),
        rim=0.08,
        bias=4.5,
    )
    # Continuous asphalt access road (X in [-64, +22], centerline Z = -12.8, width 6.0 m)
    # running seamlessly from the far left of the transit scene all the way into the paddock apron!
    b.add_tiled_quad(
        (-64.0, 0.005, -16.6),
        (22.0, 0.005, -16.6),
        (22.0, 0.005, -15.8),
        (-64.0, 0.005, -15.8),
        18,
        1,
        (114.0, 110.0, 102.0),
        rim=0.10,
        bias=2.6,
    )
    b.add_tiled_quad(
        (-64.0, 0.005, -9.8),
        (-15.5, 0.005, -9.8),
        (-15.5, 0.005, -9.0),
        (-64.0, 0.005, -9.0),
        12,
        1,
        (114.0, 110.0, 102.0),
        rim=0.10,
        bias=2.6,
    )
    b.add_tiled_quad(
        (-64.0, 0.012, -15.8),
        (22.0, 0.012, -15.8),
        (22.0, 0.012, -9.8),
        (-64.0, 0.012, -9.8),
        24,
        4,
        (68.0, 71.0, 78.0),
        rim=0.14,
        bias=2.0,
    )
    # Subtle white road-shoulder edge markings & dashed amber access-road centerlines
    b.add_tiled_quad(
        (-64.0, 0.022, -15.62),
        (20.0, 0.022, -15.62),
        (20.0, 0.022, -15.46),
        (-64.0, 0.022, -15.46),
        20,
        1,
        (226.0, 228.0, 232.0),
        rim=0.14,
        bias=1.4,
    )
    b.add_tiled_quad(
        (-64.0, 0.022, -10.14),
        (-15.5, 0.022, -10.14),
        (-15.5, 0.022, -9.98),
        (-64.0, 0.022, -9.98),
        12,
        1,
        (226.0, 228.0, 232.0),
        rim=0.14,
        bias=1.4,
    )
    for cx_dash in range(-60, -14, 4):
        b.add_tiled_quad(
            (float(cx_dash), 0.024, -12.88),
            (float(cx_dash) + 2.0, 0.024, -12.88),
            (float(cx_dash) + 2.0, 0.024, -12.72),
            (float(cx_dash), 0.024, -12.72),
            1,
            1,
            (226.0, 186.0, 68.0),
            rim=0.16,
            bias=1.3,
        )
    # Inland wooden/steel perimeter posts & guardrail along far side of access road (Z = -18.2)
    for fx in range(-58, 18, 4):
        b.add_box((float(fx), 0.45, -18.2), 0.12, 0.90, 0.12, (124.0, 130.0, 138.0), rim=0.28)
        if fx < 14:
            b.add_box((float(fx) + 2.0, 0.64, -18.2), 4.05, 0.14, 0.06, (176.0, 180.0, 188.0), rim=0.35)
    # Paddock tarmac apron seamlessly joined to access road (X in [-16, +20], Z in [-15.8, -1.5])
    b.add_tiled_quad(
        (-16.0, 0.01, -15.8),
        (20.0, 0.01, -15.8),
        (20.0, 0.01, -1.5),
        (-16.0, 0.01, -1.5),
        12,
        8,
        (72.0, 75.0, 82.0),
        rim=0.14,
        bias=2.2,
    )

    # 2) Parametric Banked Asphalt Corner Ribbon + Red/White Apex Curbing + Rumble Strips
    n_seg = preset.track_segs
    n_cross = preset.track_cross
    half_w = 5.4
    u_vals = np.linspace(0.0, 1.0, n_seg + 1, dtype=np.float32)
    w_vals = np.linspace(-half_w, half_w, n_cross + 1, dtype=np.float32)

    grid_v = np.zeros((n_seg + 1, n_cross + 1, 3), dtype=np.float32)
    for i, u in enumerate(u_vals):
        for j, w in enumerate(w_vals):
            pos, _, _ = circuit_corner_pose(float(u), lane_offset=float(w))
            grid_v[i, j] = pos

    faces_list: list[list[int]] = []
    cols_list: list[tuple[float, float, float]] = []
    stride = n_cross + 1
    for i in range(n_seg):
        is_red = (i // 2) % 2 == 0
        for j in range(n_cross):
            a = i * stride + j
            c_idx = (i + 1) * stride + (j + 1)
            b_idx = (i + 1) * stride + j
            d_idx = i * stride + (j + 1)
            faces_list.append([a, b_idx, c_idx])
            faces_list.append([a, c_idx, d_idx])
            if j in (0, n_cross - 1):
                col = (212.0, 44.0, 40.0) if is_red else (238.0, 240.0, 244.0)
            elif j in (1, n_cross - 2):
                col = (224.0, 226.0, 232.0)  # Crisp white track edge line
            else:
                shade = 56.0 + 4.0 * ((i + j) % 2)
                col = (shade, shade + 2.0, shade + 5.0)
            cols_list.append(col)
            cols_list.append(col)
    b.add_raw(
        grid_v.reshape(-1, 3),
        np.array(faces_list, dtype=np.int32),
        np.array(cols_list, dtype=np.float32),
        double_sided=True,
        rim=0.16,
    )

    # 3) Armco Steel Guardrails & Multi-Row Toroidal Tire Barriers Outside the Banked Corner
    armco_step = max(2, n_seg // 26)
    prev_p = None
    for i in range(0, n_seg + 1, armco_step):
        u = i / float(n_seg)
        p_out, _, _ = circuit_corner_pose(u, lane_offset=half_w + 2.6)
        b.add_box((float(p_out[0]), float(p_out[1]) + 0.55, float(p_out[2])), 0.14, 1.10, 0.14, (132.0, 138.0, 146.0), rim=0.32)
        if prev_p is not None:
            mid = 0.5 * (prev_p + p_out)
            seg_len = float(np.linalg.norm(p_out - prev_p))
            ang_seg = math.atan2(float(p_out[0] - prev_p[0]), float(p_out[2] - prev_p[2]))
            b.add_box((float(mid[0]), float(mid[1]) + 0.72, float(mid[2])), 0.12, 0.36, seg_len + 0.12, (182.0, 188.0, 196.0), rot=_rot_y(ang_seg), rim=0.45)
        prev_p = p_out

    # Multi-row tire safety barrier stacks along outside apex of corner
    barrier_u = np.linspace(0.08, 0.92, 21 if preset.barrier_rows >= 2 else 14)
    for row_idx in range(preset.barrier_rows):
        off_w = half_w + 1.35 + row_idx * 0.62
        for u_b in barrier_u:
            pb, _, _ = circuit_corner_pose(float(u_b), lane_offset=off_w)
            for k in range(2):
                b.add_mesh(slick_tire, pos=(float(pb[0]), float(pb[1]) + 0.12 + k * 0.22, float(pb[2])))

    # 4) Concrete Pit-Wall Barrier & Signaling Gantry (between paddock Z=-2.0 and track apex Z=+4.0)
    b.add_box((0.0, 0.58, -1.6), 19.0, 1.16, 0.42, (184.0, 186.0, 190.0), rim=0.28)
    # Red & white safety chevron top strip along pit wall
    for kx in range(-9, 9):
        c_top = (204.0, 46.0, 42.0) if (kx % 2 == 0) else (238.0, 240.0, 244.0)
        b.add_box((kx + 0.5, 1.18, -1.6), 0.98, 0.08, 0.44, c_top, rim=0.35)
    # Pit wall signaling posts & sponsor gantry bar
    for px in (-6.5, 6.5):
        b.add_cylinder((px, 1.16, -1.6), (px, 3.65, -1.6), 0.07, 0.06, 8, (132.0, 138.0, 146.0), rim=0.40)
    b.add_box((0.0, 3.55, -1.6), 13.4, 0.48, 0.16, (34.0, 42.0, 56.0), rim=0.35)
    b.add_box((0.0, 3.55, -1.69), 12.6, 0.20, 0.04, (226.0, 174.0, 52.0), rim=0.45)

    # 5) Distant Rolling Tree-Lined Hills Framing the Circuit Horizon
    hu, hv = preset.hill_u, preset.hill_v
    xs = np.linspace(-64.0, 62.0, hu + 1, dtype=np.float32)
    zs = np.linspace(26.0, 68.0, hv + 1, dtype=np.float32)
    xx, zz = np.meshgrid(xs, zs, indexing="ij")
    rise = np.clip((zz - 28.0) / 34.0, 0.0, 1.0)
    yy = (
        rise
        * (
            8.5
            + 3.6 * np.sin(xx * 0.085 + 0.5)
            + 2.2 * np.cos(xx * 0.16 - zz * 0.09)
            + 1.4 * np.sin(zz * 0.14)
        )
        - 0.2
    )
    h_verts = np.stack((xx, yy, zz), axis=-1).reshape(-1, 3).astype(np.float32)
    h_faces: list[list[int]] = []
    h_cols: list[tuple[float, float, float]] = []
    h_stride = hv + 1
    for i in range(hu):
        for j in range(hv):
            a = i * h_stride + j
            b_i = (i + 1) * h_stride + j
            c_i = (i + 1) * h_stride + (j + 1)
            d_i = i * h_stride + (j + 1)
            h_faces.append([a, b_i, c_i])
            h_faces.append([a, c_i, d_i])
            elev_t = float(np.clip(yy[i, j] / 12.0, 0.0, 1.0))
            col = (52.0 + 18.0 * elev_t, 82.0 + 16.0 * elev_t, 46.0 + 14.0 * elev_t)
            h_cols.append(col)
            h_cols.append(col)
    b.add_raw(
        h_verts,
        np.array(h_faces, dtype=np.int32),
        np.array(h_cols, dtype=np.float32),
        double_sided=True,
        rim=0.14,
    )

    return b.compile()


def build_paddock_gear_mesh(preset: QualityPreset) -> MeshData:
    """Build deployable crew paddock gear (folding table, generator, power box & spare slicks).

    Kept hidden while the cargo van drives into the paddock and until the pit canopy reaches
    >= 85% deployed height so nothing clips the arriving van or half-raised tent roof.
    """
    b = MeshBuilder()
    slick_tire = _build_single_tire_mesh(preset, treaded=False)
    # Folding table w/ clipboards & tire compound temperature charts (clear of left superbike)
    b.add_box((-4.2, 0.78, -5.8), 2.0, 0.08, 0.85, (226.0, 228.0, 232.0), rim=0.32)
    for lx in (-5.1, -3.3):
        for lz in (-6.15, -5.45):
            b.add_cylinder((lx, 0.0, lz), (lx, 0.76, lz), 0.024, 0.024, 6, (92.0, 96.0, 104.0), rim=0.30)
    b.add_box((-4.6, 0.84, -5.75), 0.34, 0.025, 0.44, (148.0, 108.0, 68.0), rot=_rot_y(0.18), rim=0.28)
    b.add_box((-4.6, 0.86, -5.75), 0.28, 0.015, 0.36, (244.0, 244.0, 240.0), rot=_rot_y(0.18), rim=0.25)
    b.add_box((-3.7, 0.84, -5.85), 0.40, 0.025, 0.34, (240.0, 238.0, 228.0), rot=_rot_y(-0.22), rim=0.25)
    # Portable red paddock generator & electric tire-warmer power distribution box
    b.add_box((-5.7, 0.32, -6.4), 0.72, 0.56, 0.52, (196.0, 44.0, 38.0), rim=0.40)
    b.add_box((-5.7, 0.32, -6.12), 0.54, 0.38, 0.06, (38.0, 42.0, 48.0), rim=0.30)
    b.add_box((-3.1, 0.20, -6.3), 0.46, 0.36, 0.34, (228.0, 174.0, 46.0), rim=0.40)
    # Spare slick tire stacks staged cleanly beside the deployed canopy
    for px, pz, cnt in ((-6.6, -5.0, 3), (-5.8, -4.6, 3), (3.4, -5.2, 3), (4.2, -4.8, 3)):
        for k in range(cnt):
            b.add_mesh(slick_tire, pos=(px, 0.11 + k * 0.215, pz))
    return b.compile()


@dataclass(frozen=True)
class SwayingTreesRig:
    """Pre-compiled hillside & roadside pine forest with trunk-anchored wind-sway attributes."""

    base_mesh: MeshData
    sway_weight: np.ndarray  # (V,) float32 — strictly 0.0 at every tree's trunk base
    phase_x: np.ndarray  # (V,) float32 — primary wind-wave spatial phase
    phase_z: np.ndarray  # (V,) float32 — secondary gust cross-wind phase


def build_circuit_trees(preset: QualityPreset) -> SwayingTreesRig:
    """Build hillside & access-roadside pine trees with trunk-anchored sway weights."""
    # pylint: disable=too-many-locals
    b = MeshBuilder()
    rng = np.random.default_rng(8202)
    sway_chunks: list[np.ndarray] = []
    px_chunks: list[np.ndarray] = []
    pz_chunks: list[np.ndarray] = []

    def _append_swaying_tree(
        base_pos: tuple[float, float, float], th: float, tr: float, idx_k: int
    ) -> None:
        tx, ty, tz = base_pos
        tb = MeshBuilder()
        tb.add_pine_tree(base_pos, th, tr, preset.tree_tiers, rng, (36.0, 66.0, 42.0))
        tm = tb.compile()
        b.add_mesh(tm)
        # Height above trunk anchor: strictly 0.0 at/below trunk base so trees stay firmly planted!
        h_norm = np.clip((tm.verts[:, 1] - np.float32(ty)) / np.float32(max(0.5, th)), 0.0, 1.0)
        sw = (np.power(h_norm, 1.65) * np.float32(th * 0.115)).astype(np.float32)
        n_v = tm.verts.shape[0]
        sway_chunks.append(sw)
        px_chunks.append(np.full(n_v, tx * 0.11 + tz * 0.07, dtype=np.float32))
        pz_chunks.append(np.full(n_v, tx * 0.06 - tz * 0.13 + idx_k * 0.73, dtype=np.float32))

    # Hillside conifer forest framing the banked corner
    for k in range(preset.tree_count):
        tx = float(rng.uniform(-48.0, 48.0))
        tz = float(rng.uniform(32.0, 56.0))
        ty = _circuit_hill_height(tx, tz) - 0.1
        _append_swaying_tree((tx, ty, tz), float(rng.uniform(4.4, 7.8)), float(rng.uniform(1.4, 2.3)), k)

    # Scenic inland roadside pines well behind the access-road perimeter fence (Z ~ -22..-26)
    road_trees = ((-54.0, -23.0), (-42.0, -24.5), (-30.0, -22.5), (-18.0, -24.0), (14.0, -23.5))
    for r_i, (rtx, rtz) in enumerate(road_trees):
        _append_swaying_tree(
            (rtx, 0.0, rtz), float(rng.uniform(5.6, 7.6)), float(rng.uniform(1.7, 2.3)), preset.tree_count + r_i
        )

    return SwayingTreesRig(
        base_mesh=b.compile(),
        sway_weight=np.concatenate(sway_chunks).astype(np.float32),
        phase_x=np.concatenate(px_chunks).astype(np.float32),
        phase_z=np.concatenate(pz_chunks).astype(np.float32),
    )


def _build_bay_door_mesh(open_frac: float = 0.0) -> MeshData:
    """Segmented corrugated steel roll-up bay door coiling cleanly into header drum (Y <= 3.35)."""
    b = MeshBuilder()
    lift = _clamp(open_frac, 0.0, 1.0) * 3.18
    for i in range(10):
        y = 0.17 + i * 0.335 + lift
        if y > 3.24:
            continue
        col = (202.0, 206.0, 212.0) if (i % 2 == 0) else (188.0, 192.0, 198.0)
        b.add_box((0.0, y, 0.0), 6.84, 0.31, 0.08, col, rim=0.35)
    # Bottom rubber seal & handle stay visible below header
    if lift < 3.16:
        b.add_box((0.0, 0.04 + lift, 0.0), 6.84, 0.08, 0.10, (34.0, 36.0, 40.0), rim=0.15)
    if 0.68 + lift < 3.18:
        b.add_box((0.0, 0.68 + lift, -0.05), 0.38, 0.08, 0.05, (44.0, 46.0, 52.0), rim=0.30)
    return b.compile()


def _build_canopy_mesh() -> MeshData:
    """Extendable 4-post paddock pit canopy tent (origin at ground center)."""
    b = MeshBuilder()
    frame = (174.0, 180.0, 188.0)
    canopy_red = (188.0, 42.0, 40.0)
    canopy_trim = (242.0, 236.0, 224.0)
    for sx in (-3.2, 3.2):
        for sz in (-2.2, 2.2):
            b.add_cylinder((sx, 0.0, sz), (sx, 2.65, sz), 0.045, 0.040, 6, frame, rim=0.38)
    # Valance skirt & pitched pyramid roof
    b.add_box((0.0, 2.52, -2.2), 6.5, 0.34, 0.06, canopy_red, double_sided=True, rim=0.40)
    b.add_box((0.0, 2.52, 2.2), 6.5, 0.34, 0.06, canopy_red, double_sided=True, rim=0.40)
    b.add_box((-3.2, 2.52, 0.0), 0.06, 0.34, 4.5, canopy_trim, double_sided=True, rim=0.40)
    b.add_box((3.2, 2.52, 0.0), 0.06, 0.34, 4.5, canopy_trim, double_sided=True, rim=0.40)
    peak = (0.0, 3.55, 0.0)
    c0, c1, c2, c3 = (-3.25, 2.65, -2.25), (3.25, 2.65, -2.25), (3.25, 2.65, 2.25), (-3.25, 2.65, 2.25)
    verts = np.array([peak, c0, c1, c2, c3], dtype=np.float32)
    faces = np.array([[0, 1, 2], [0, 2, 3], [0, 3, 4], [0, 4, 1]], dtype=np.int32)
    b.add_raw(verts, faces, canopy_red, double_sided=True, rim=0.48)
    return b.compile()


def _build_turntable_wheel_mesh(preset: QualityPreset) -> MeshData:
    """Rotating tire-changer turntable chuck + mounted motorcycle wheel (origin at center)."""
    b = MeshBuilder()
    b.add_cylinder((0.0, -0.04, 0.0), (0.0, 0.04, 0.0), 0.36, 0.36, 14, (132.0, 138.0, 148.0), rim=0.45)
    for k in range(4):
        ang = k * (math.pi * 0.5)
        b.add_box((math.cos(ang) * 0.22, 0.08, math.sin(ang) * 0.22), 0.06, 0.08, 0.06, (44.0, 48.0, 56.0), rim=0.35)
    b.add_torus(
        (0.0, 0.14, 0.0),
        0.24,
        0.085,
        preset.tire_major,
        preset.tire_minor,
        (28.0, 30.0, 34.0),
        axis="y",
        width_scale=1.15,
        rim=0.32,
    )
    b.add_torus((0.0, 0.14, 0.0), 0.175, 0.022, 16, 6, (182.0, 188.0, 196.0), axis="y", width_scale=1.4, rim=0.55)
    return b.compile()


# ---------------------------------------------------------------------------
# Section B Kinematics (Curvature Lean Spring-Damper + Stabilized 6-Shot Camera)
# ---------------------------------------------------------------------------

SECTION_B_START_SEC: float = 84.44
SECTION_B_END_SEC: float = 131.11

# Six slow, steady, critically-damped camera shots across the 46.67s racing sequence.
# Every hold is strictly 7.60-7.91s (well above the 6-8s minimum hold; zero rapid cuts/shakes).
SECTION_B_SHOTS: tuple[tuple[float, float, tuple[float, float, float], tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]], ...] = (
    (84.44, 92.20, (-10.5, 4.10, -0.2), (-4.5, 3.60, 0.4), (-3.5, 1.00, 8.5), (3.0, 1.00, 7.2)),
    (92.20, 100.00, (1.0, 2.25, 0.2), (5.2, 2.20, 0.8), (-3.0, 0.95, 6.5), (5.0, 0.95, 8.2)),
    (100.00, 107.60, (-3.2, 2.05, -8.0), (-2.0, 2.00, -7.2), (0.6, 1.32, -3.2), (1.1, 1.35, -2.5)),
    (107.60, 115.40, (-15.0, 3.30, 4.8), (-10.8, 3.00, 2.2), (-6.5, 0.95, 10.5), (2.5, 0.95, 6.2)),
    (115.40, 123.20, (11.5, 4.70, 1.8), (6.2, 4.30, 0.6), (-2.5, 2.60, 22.0), (2.5, 2.80, 24.0)),
    (123.20, 131.11, (7.5, 2.45, 0.2), (3.2, 2.35, -0.2), (1.0, 1.00, 6.2), (10.5, 1.10, 11.8)),
)

SECTION_B_BIKE_LANES: tuple[tuple[float, float], ...] = (
    (0.00, -1.6),
    (-0.14, 0.6),
    (-0.28, -0.4),
)


@dataclass(frozen=True)
class SectionBKinematics:
    """Pre-simulated deterministic Section B bike arc positions, spring-damped leans & camera."""

    bike_u: np.ndarray  # (3, total_frames) float32 in [0, 1)
    bike_lean: np.ndarray  # (3, total_frames) float32 radians (+ = left lean into left apex)
    cam_pos: np.ndarray  # (total_frames, 3) float32
    cam_target: np.ndarray  # (total_frames, 3) float32
    shot_index: np.ndarray  # (total_frames,) int32 in [0..5]


def _simulate_section_b_camera(
    n_f: int, fps: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Simulate rock-steady 6-shot critically damped Section B camera (min 7.6s holds)."""
    # pylint: disable=too-many-locals
    dt = 1.0 / fps
    cam_pos = np.zeros((n_f, 3), dtype=np.float32)
    cam_target = np.zeros((n_f, 3), dtype=np.float32)
    shot_index = np.zeros(n_f, dtype=np.int32)

    cur_p = np.asarray(SECTION_B_SHOTS[0][2], dtype=np.float64)
    cur_t = np.asarray(SECTION_B_SHOTS[0][4], dtype=np.float64)
    vel_p = np.zeros(3, dtype=np.float64)
    vel_t = np.zeros(3, dtype=np.float64)
    last_shot = -1
    cam_wn = 3.2

    for f in range(n_f):
        t_sec = f / fps
        s_idx = len(SECTION_B_SHOTS) - 1
        for i, shot in enumerate(SECTION_B_SHOTS):
            if t_sec < shot[1]:
                s_idx = i
                break
        shot_index[f] = s_idx
        t0, t1, p0, p1, tg0, tg1 = SECTION_B_SHOTS[s_idx]
        su = _smoothstep(0.0, 1.0, (t_sec - t0) / max(1e-5, t1 - t0))
        des_p = _lerp3(p0, p1, su).astype(np.float64)
        des_t = _lerp3(tg0, tg1, su).astype(np.float64)

        if s_idx != last_shot:
            cur_p = des_p.copy()
            cur_t = des_t.copy()
            vel_p[:] = 0.0
            vel_t[:] = 0.0
            last_shot = s_idx
        else:
            acc_p = (cam_wn * cam_wn) * (des_p - cur_p) - (2.0 * cam_wn) * vel_p
            vel_p += acc_p * dt
            cur_p += vel_p * dt
            acc_t = (cam_wn * cam_wn) * (des_t - cur_t) - (2.0 * cam_wn) * vel_t
            vel_t += acc_t * dt
            cur_t += vel_t * dt

        cam_pos[f] = cur_p.astype(np.float32)
        cam_target[f] = cur_t.astype(np.float32)

    return cam_pos, cam_target, shot_index


def compute_section_b_kinematics(audio: TracksideAudioData) -> SectionBKinematics:
    """Deterministically simulate monotonic bike laps, curvature lean spring-damping & steady camera."""
    # pylint: disable=too-many-locals
    n_f = audio.total_frames
    fps = float(max(1, audio.fps))
    dt = 1.0 / fps

    # Smooth SRV envelope heavily for silky bike pacing & lean modulation (zero jitter)
    srv_sm = np.empty(n_f, dtype=np.float32)
    cur_srv = 0.0
    alpha_srv = 1.0 - math.exp(-dt * 2.4)
    for f in range(n_f):
        cur_srv += alpha_srv * (float(audio.srv_rms[f]) - cur_srv)
        srv_sm[f] = cur_srv

    # 1) Monotonically integrated lead arc position (prevents SRV fluctuations from teleporting bikes!)
    u_acc = np.zeros(n_f, dtype=np.float64)
    acc = 0.12
    for f in range(n_f):
        t_sec = f / fps
        if SECTION_B_START_SEC <= t_sec <= SECTION_B_END_SEC:
            acc += (0.20 + 0.035 * float(_clamp(srv_sm[f], 0.0, 1.1))) * dt
        u_acc[f] = acc

    # 2) Curvature-driven inward roll angle with 2nd-order critically damped spring-damper
    bike_u = np.zeros((3, n_f), dtype=np.float32)
    bike_lean = np.zeros((3, n_f), dtype=np.float32)
    omega_n = 5.6
    zeta = 1.0

    for b_idx, (u_off, lane_off) in enumerate(SECTION_B_BIKE_LANES):
        roll = 0.0
        roll_vel = 0.0
        prev_u = -1.0
        for f in range(n_f):
            u_b = float((u_acc[f] + u_off) % 1.0)
            bike_u[b_idx, f] = u_b
            if prev_u > 0.85 and u_b < 0.15:
                roll = 0.0
                roll_vel = 0.0
            prev_u = u_b

            kappa = circuit_corner_curvature(u_b, lane_offset=lane_off)
            # Physically grounded roll sign: roll = -sign(curvature) so bikes lean INWARD!
            roll_sign = -1.0 if kappa > 0.0 else (1.0 if kappa < 0.0 else 0.0)
            entry_exit = _smoothstep(0.0, 0.15, u_b) * (1.0 - _smoothstep(0.85, 1.0, u_b))
            curv_scale = _clamp(abs(kappa) * 25.0, 0.45, 1.25)
            lean_mag = (0.64 + 0.18 * _clamp(float(srv_sm[f]), 0.0, 1.1)) * curv_scale * entry_exit
            target_roll = roll_sign * min(0.86, lean_mag)

            accel = (omega_n * omega_n) * (target_roll - roll) - (2.0 * zeta * omega_n) * roll_vel
            roll_vel += accel * dt
            roll += roll_vel * dt
            bike_lean[b_idx, f] = float(roll)

    cam_pos, cam_target, shot_index = _simulate_section_b_camera(n_f, fps)
    return SectionBKinematics(
        bike_u=bike_u,
        bike_lean=bike_lean,
        cam_pos=cam_pos,
        cam_target=cam_target,
        shot_index=shot_index,
    )


def deform_circuit_trees(
    rig: SwayingTreesRig,
    t_sec: float,
    b1: float,
    srv_rms: float,
    drums_rms: float,
) -> MeshData:
    """Animate hillside pine trees with trunk-anchored layered breeze + subtle music modulation."""
    base = rig.base_mesh
    sw = rig.sway_weight
    wind_slow = np.sin(np.float32(t_sec * 1.15) + rig.phase_x)
    wind_gust = np.float32(0.45) * np.sin(np.float32(t_sec * 2.35) + rig.phase_z)
    music_amp = np.float32(0.65 + 0.44 * _clamp(srv_rms, 0.0, 1.2) + 0.24 * _clamp(drums_rms, 0.0, 1.2))
    beat_wave = np.float32(
        0.26 * math.sin(2.0 * math.pi * b1) * (0.35 + 0.65 * _clamp(srv_rms + 0.5 * drums_rms, 0.0, 1.2))
    )
    dx = sw * (music_amp * (wind_slow + wind_gust) + beat_wave)
    dz = sw * (np.float32(0.46) * music_amp * np.cos(np.float32(t_sec * 0.95) + rig.phase_z))

    verts = base.verts.copy()
    verts[:, 0] += dx
    verts[:, 2] += dz
    return MeshData(
        verts=verts,
        faces=base.faces,
        normals=base.normals,
        rgb=base.rgb,
        emissive=base.emissive,
        double_sided=base.double_sided,
        rim=base.rim,
        bias=base.bias,
    )


# ---------------------------------------------------------------------------
# Main High-Detail 3D Storyboard Renderer (`TracksideFarewellRenderer`)
# ---------------------------------------------------------------------------


class TracksideFarewellRenderer:  # pylint: disable=too-many-instance-attributes
    """Deterministic high-detail 3D Pygame + NumPy renderer for Trackside Farewell."""

    def __init__(  # pylint: disable=too-many-arguments,too-many-positional-arguments
        self,
        pygame_mod: Any,
        audio: TracksideAudioData,
        *,
        width: int = EXPORT_W,
        height: int = EXPORT_H,
        quality: str = "export",
    ) -> None:
        self.pg = pygame_mod
        self.audio = audio
        self.width = int(width)
        self.height = int(height)
        self.preset = get_quality_preset(quality)

        # Pre-compiled static environments & reusable dynamic asset prototypes
        self.shop_static = build_shop_static_scene(self.preset)
        self.circuit_static = build_circuit_static_scene(self.preset)
        self.paddock_gear = build_paddock_gear_mesh(self.preset)
        self.circuit_trees = build_circuit_trees(self.preset)
        self.van_body, self.van_door_l, self.van_door_r, self.van_wheel, self.van_rack_tires = (
            _build_cargo_van_meshes(self.preset)
        )
        self.bike_meshes = (
            _build_superbike_meshes(self.preset, (206.0, 44.0, 42.0), (242.0, 236.0, 224.0)),
            _build_superbike_meshes(self.preset, (44.0, 104.0, 198.0), (242.0, 206.0, 52.0)),
            _build_superbike_meshes(self.preset, (38.0, 152.0, 92.0), (222.0, 228.0, 234.0)),
        )
        self.paddock_stand_mesh = _build_paddock_stand_mesh()
        self.bay_door_mesh = _build_bay_door_mesh()
        self.canopy_mesh = _build_canopy_mesh()
        self.turntable_mesh = _build_turntable_wheel_mesh(self.preset)
        self.gauge_mesh = _build_pressure_gauge_mesh()
        self.carry_tire_mesh = _build_single_tire_mesh(self.preset, treaded=False)
        self.section_b_kin = compute_section_b_kinematics(self.audio)

        # Pre-compiled sky backdrop coordinate grids & 4x4 ordered Bayer dithering
        self._sky_y = np.linspace(0.0, 1.0, self.height, dtype=np.float32)[:, None]
        self._sky_x = np.linspace(-1.0, 1.0, self.width, dtype=np.float32)[None, :]
        self._bayer = build_bayer_dither_map(self.height, self.width)
        self._sky_buf = np.empty((self.height, self.width, 3), dtype=np.float32)
        self._sky_u8 = np.empty((self.height, self.width, 3), dtype=np.uint8)
        self._surface = pygame_mod.Surface((self.width, self.height))

        # Fonts for the clean closing retirement title card (zero mid-song HUD clutter)
        self._font_title = pygame_mod.font.SysFont(
            "dejavusans,arial,helvetica", max(22, int(round(self.height * 0.056))), bold=True
        )
        self._font_sub = pygame_mod.font.SysFont(
            "dejavusans,arial,helvetica", max(14, int(round(self.height * 0.024))), bold=False
        )

        # Telemetry updated on every rendered frame (for verification & unit tests)
        self.last_triangle_count: int = 0
        self.last_scene_name: str = ""
        self.last_lighting: TimeOfDayLighting | None = None

    def _scene_mode_for_time(self, t_sec: float) -> str:
        """Return active storyboard scene phase for timestamp t_sec (0..180s)."""
        thresholds = (
            (24.44, "intro_shop"),
            (55.56, "a1_shop_van"),
            (62.0, "bridge_depart"),
            (75.0, "bridge_transit"),
            (84.44, "bridge_paddock"),
            (131.11, "b_trackside"),
            (160.0, "a2_golden_paddock"),
        )
        for cutoff, name in thresholds:
            if t_sec < cutoff:
                return name
        return "c_dusk_farewell"

    def _append_van_instance(  # pylint: disable=too-many-arguments,too-many-positional-arguments,too-many-locals
        self,
        dyn: MeshBuilder,
        pos: tuple[float, float, float],
        yaw: float,
        door_open_rad: float,
        wheel_spin: float,
        *,
        loaded_tires: bool = True,
        bounce_y: float = 0.0,
    ) -> None:
        """Append transformed cargo van, rear double doors, 4 spinning wheels & tire rack."""
        vp = np.array([pos[0], pos[1] + bounce_y, pos[2]], dtype=np.float32)
        vr = _rot_y(yaw)
        dyn.add_mesh(self.van_body, pos=tuple(vp), rot=vr)
        if loaded_tires:
            dyn.add_mesh(self.van_rack_tires, pos=tuple(vp), rot=vr)

        # Left & Right hinged rear doors at Z = -2.45, X = +-0.96, Y = 1.38
        hl = vp + np.array([-0.96, 1.38, -2.45], dtype=np.float32) @ vr.T
        hr = vp + np.array([0.96, 1.38, -2.45], dtype=np.float32) @ vr.T
        dyn.add_mesh(self.van_door_l, pos=tuple(hl), rot=vr @ _rot_y(door_open_rad))
        dyn.add_mesh(self.van_door_r, pos=tuple(hr), rot=vr @ _rot_y(-door_open_rad))

        w_rot = vr @ _rot_x(wheel_spin)
        for wx, wz in ((-1.02, 1.56), (1.02, 1.56), (-1.02, -1.52), (1.02, -1.52)):
            wp = np.array([pos[0], pos[1] + 0.39, pos[2]], dtype=np.float32) + np.array([wx, 0.0, wz], dtype=np.float32) @ vr.T
            dyn.add_mesh(self.van_wheel, pos=tuple(wp), rot=w_rot)

    def _append_superbike_instance(  # pylint: disable=too-many-arguments,too-many-positional-arguments,too-many-locals
        self,
        dyn: MeshBuilder,
        bike_idx: int,
        pos: tuple[float, float, float],
        yaw: float,
        lean_rad: float,
        wheel_spin: float,
        *,
        warmers_on: bool = False,
        warmer_peel_lift: float = 0.0,
        on_stand: bool = False,
        with_rider: bool = False,
        rider_thumbs_up: bool = False,
        b1: float = 0.0,
    ) -> None:
        """Append high-detail superbike with wheels, optional paddock stand, warmers & rider."""
        body_m, wheel_m, warmer_m = self.bike_meshes[bike_idx % len(self.bike_meshes)]
        bp = np.asarray(pos, dtype=np.float32)
        br = _rot_y(yaw) @ _rot_z(lean_rad)
        dyn.add_mesh(body_m, pos=tuple(bp), rot=br)
        if on_stand or warmers_on:
            dyn.add_mesh(self.paddock_stand_mesh, pos=(float(bp[0]), 0.0, float(bp[2])), rot=_rot_y(yaw))

        # Front & Rear cast-spoke wheels (+ quilted electric warmers when parked in paddock)
        for wz in (0.74, -0.78):
            w_loc = np.array([0.0, 0.34, wz], dtype=np.float32)
            wp = bp + w_loc @ br.T
            dyn.add_mesh(wheel_m, pos=tuple(wp), rot=br @ _rot_x(wheel_spin))
            if warmers_on:
                lift_v = np.array([0.0, warmer_peel_lift if wz < 0.0 else 0.0, 0.0], dtype=np.float32)
                dyn.add_mesh(warmer_m, pos=tuple(wp + lift_v), rot=br)

        if with_rider:
            livery_colors = (
                ((208.0, 48.0, 44.0), (236.0, 238.0, 244.0)),
                ((42.0, 96.0, 192.0), (240.0, 204.0, 56.0)),
                ((38.0, 148.0, 88.0), (232.0, 236.0, 240.0)),
            )
            suit_c, helm_c = livery_colors[bike_idx % 3]
            hang_x = -0.18 * math.sin(lean_rad)
            rider_m = _build_character_mesh(
                self.preset,
                shirt_rgb=suit_c,
                pants_rgb=(32.0, 34.0, 40.0),
                helmet_rgb=helm_c,
                left_arm_pitch=-1.18,
                right_arm_pitch=-1.55 if rider_thumbs_up else -1.18,
                head_nod=0.22 + 0.06 * math.sin(2.0 * math.pi * b1),
                torso_lean=0.62 if abs(lean_rad) > 0.15 else 0.25,
                knee_bend=0.88,
                thumbs_up=rider_thumbs_up,
            )
            rp = bp + np.array([hang_x, 0.32, -0.24], dtype=np.float32) @ br.T
            dyn.add_mesh(rider_m, pos=tuple(rp), rot=br)

    def build_frame_scene(  # pylint: disable=too-many-locals,too-many-branches,too-many-statements
        self,
        frame_idx: int,
    ) -> tuple[MeshData, MeshData, np.ndarray, np.ndarray, TimeOfDayLighting, str]:
        """Assemble (static_env, dynamic_mesh, cam_pos, cam_target, lighting, scene_mode)."""
        f = max(0, min(self.audio.total_frames - 1, int(frame_idx)))
        t_sec = f / float(self.audio.fps)
        b1 = float(self.audio.beat_1x[f])
        b2 = float(self.audio.beat_2x[f])
        bass = float(self.audio.bass_rms[f])
        drums = float(self.audio.drums_rms[f])
        flux = float(self.audio.drums_flux[f])
        srv = float(self.audio.srv_rms[f])
        nylon = float(self.audio.nylon_rms[f])

        lighting = compute_time_of_day_lighting(t_sec, srv_rms=srv, nylon_rms=nylon)
        mode = self._scene_mode_for_time(t_sec)
        dyn = MeshBuilder()

        # Subtle gentle camera motion only in non-racing shop/paddock scenes (ZERO beat shake in Section B!)
        cam_bob = 0.024 * bass * math.sin(2.0 * math.pi * b1) if mode in ("a1_shop_van", "a2_golden_paddock") else 0.0

        # ---- SCENE 1: INTRO (0:00-0:25) — Sunrise at the Shop ----
        if mode == "intro_shop":
            u = _clamp(t_sec / 24.44, 0.0, 1.0)
            static_env = self.shop_static
            # Roll-up bay door rises smoothly from closed -> open across 0:03..0:18
            door_open = _smoothstep(2.5, 17.5, t_sec)
            dyn.add_mesh(_build_bay_door_mesh(door_open), pos=(0.0, 0.0, -5.22))
            # Turntable idle, analog gauge hanging on pegboard hook
            dyn.add_mesh(self.turntable_mesh, pos=(-2.2, 0.90, 1.2))
            dyn.add_mesh(self.gauge_mesh, pos=(-0.60, 1.72, 5.83))
            # Service cargo van parked neatly outside right bay apron
            self._append_van_instance(dyn, pos=(5.8, 0.0, -9.8), yaw=-0.42, door_open_rad=0.0, wheel_spin=0.0, loaded_tires=False)

            # Retiring specialist (shop cap & vest) + 2 crew members sharing morning coffee
            nod = 0.08 * math.sin(2.0 * math.pi * b1)
            sip = -1.25 - 0.25 * math.sin(t_sec * 1.1)
            spec_m = _build_character_mesh(
                self.preset,
                shirt_rgb=(66.0, 96.0, 134.0),
                pants_rgb=(46.0, 52.0, 62.0),
                vest_rgb=(176.0, 72.0, 44.0),
                cap_rgb=(188.0, 46.0, 42.0),
                right_arm_pitch=sip,
                head_nod=nod,
                hold_mug=True,
            )
            crew1_m = _build_character_mesh(
                self.preset,
                shirt_rgb=(78.0, 118.0, 94.0),
                pants_rgb=(44.0, 48.0, 58.0),
                right_arm_pitch=-1.10 + 0.14 * math.sin(t_sec * 1.4),
                head_nod=-nod * 0.8,
                hold_mug=True,
            )
            crew2_m = _build_character_mesh(
                self.preset,
                shirt_rgb=(88.0, 102.0, 146.0),
                pants_rgb=(48.0, 50.0, 58.0),
                right_arm_pitch=-0.95,
                head_nod=nod * 0.6,
                hold_mug=True,
            )
            dyn.add_mesh(spec_m, pos=(-0.4, 0.0, 1.5), rot=_rot_y(2.85))
            dyn.add_mesh(crew1_m, pos=(1.0, 0.0, 1.9), rot=_rot_y(-2.45))
            dyn.add_mesh(crew2_m, pos=(-1.6, 0.0, 2.3), rot=_rot_y(2.15))

            # Slow exterior-to-interior dolly approaching shop sign & gliding through open bay door
            cam_pos = np.array([_lerp(-2.2, 0.4, u), _lerp(3.1, 2.05, u), _lerp(-14.8, -4.6, u)], dtype=np.float32)
            cam_target = np.array([_lerp(0.0, -0.3, u), _lerp(2.75, 1.45, u), _lerp(-3.5, 2.2, u)], dtype=np.float32)

        # ---- SCENE 2: SECTION A1 (0:25-0:55) — Shop Hustle & Cargo Van Load ----
        elif mode == "a1_shop_van":
            u = _clamp((t_sec - 24.44) / 31.12, 0.0, 1.0)
            static_env = self.shop_static
            dyn.add_mesh(_build_bay_door_mesh(0.98), pos=(0.0, 0.0, -5.22))
            # Beat-synced spinning motorcycle wheel on tire-changing turntable!
            spin_ang = t_sec * (3.6 + 2.8 * drums)
            dyn.add_mesh(self.turntable_mesh, pos=(-2.2, 0.90, 1.2), rot=_rot_y(spin_ang))
            # Cargo van aligned strictly straight with the shop bay driveway (yaw=0.0)
            self._append_van_instance(dyn, pos=(2.4, 0.0, -7.2), yaw=0.0, door_open_rad=2.15, wheel_spin=0.0, loaded_tires=True)

            # Retiring specialist inspecting mounted tire with removable analog pressure gauge
            spec_m = _build_character_mesh(
                self.preset,
                shirt_rgb=(66.0, 96.0, 134.0),
                pants_rgb=(46.0, 52.0, 62.0),
                vest_rgb=(176.0, 72.0, 44.0),
                cap_rgb=(188.0, 46.0, 42.0),
                left_arm_pitch=-0.95 - 0.16 * math.sin(2.0 * math.pi * b1),
                right_arm_pitch=-1.05 + 0.18 * math.sin(2.0 * math.pi * b2),
                torso_lean=0.18,
                head_nod=0.20 + 0.08 * math.sin(2.0 * math.pi * b2),
            )
            dyn.add_mesh(spec_m, pos=(-1.25, 0.0, 1.15), rot=_rot_y(-1.55))
            dyn.add_mesh(
                self.gauge_mesh,
                pos=(-1.62, 1.16 + 0.04 * math.sin(2.0 * math.pi * b2), 1.18),
                rot=_rot_y(-1.45),
            )

            # Crew members walk directly up to the right-wall tire stacks & multi-tier rack,
            # pick up actual tires from the stacks, then carry them toward the van/machine!
            c1_cy = (t_sec * 0.22) % 1.0
            c1_carrying = c1_cy < 0.5
            c1_leg = _smoothstep(0.04, 0.96, (c1_cy * 2.0) if c1_carrying else ((c1_cy - 0.5) * 2.0))
            c1_pick = (3.55, 0.35)  # right beside tall stacks at X=4.35 & rack at X=5.45
            c1_drop = (1.55, -4.25)  # bay doorway leading to open cargo van
            c1_x = _lerp(c1_pick[0], c1_drop[0], c1_leg) if c1_carrying else _lerp(c1_drop[0], c1_pick[0], c1_leg)
            c1_z = _lerp(c1_pick[1], c1_drop[1], c1_leg) if c1_carrying else _lerp(c1_drop[1], c1_pick[1], c1_leg)
            c1_yaw = math.atan2(c1_drop[0] - c1_pick[0], c1_drop[1] - c1_pick[1]) if c1_carrying else math.atan2(c1_pick[0] - c1_drop[0], c1_pick[1] - c1_drop[1])
            crew1_m = _build_character_mesh(
                self.preset,
                shirt_rgb=(78.0, 118.0, 94.0),
                pants_rgb=(44.0, 48.0, 58.0),
                left_arm_pitch=-0.85 if c1_carrying else 0.35 * math.sin(2.0 * math.pi * b1),
                right_arm_pitch=-0.85 if c1_carrying else -0.35 * math.sin(2.0 * math.pi * b1),
                hold_tire=c1_carrying,
            )
            dyn.add_mesh(crew1_m, pos=(c1_x, 0.0, c1_z), rot=_rot_y(c1_yaw))

            c2_cy = (t_sec * 0.22 + 0.5) % 1.0
            c2_carrying = c2_cy < 0.5
            c2_leg = _smoothstep(0.04, 0.96, (c2_cy * 2.0) if c2_carrying else ((c2_cy - 0.5) * 2.0))
            c2_pick = (3.55, -1.35)  # right beside front-right tire stacks at X=4.35 & rack
            c2_drop = (0.45, -3.55)  # bay apron / tire-changer staging
            c2_x = _lerp(c2_pick[0], c2_drop[0], c2_leg) if c2_carrying else _lerp(c2_drop[0], c2_pick[0], c2_leg)
            c2_z = _lerp(c2_pick[1], c2_drop[1], c2_leg) if c2_carrying else _lerp(c2_drop[1], c2_pick[1], c2_leg)
            c2_yaw = math.atan2(c2_drop[0] - c2_pick[0], c2_drop[1] - c2_pick[1]) if c2_carrying else math.atan2(c2_pick[0] - c2_drop[0], c2_pick[1] - c2_drop[1])
            crew2_m = _build_character_mesh(
                self.preset,
                shirt_rgb=(88.0, 102.0, 146.0),
                pants_rgb=(48.0, 50.0, 58.0),
                left_arm_pitch=-0.85 if c2_carrying else -0.30 * math.sin(2.0 * math.pi * b1),
                right_arm_pitch=-0.85 if c2_carrying else 0.30 * math.sin(2.0 * math.pi * b1),
                hold_tire=c2_carrying,
            )
            dyn.add_mesh(crew2_m, pos=(c2_x, 0.0, c2_z), rot=_rot_y(c2_yaw))

            # Smooth interior-to-bay camera showcasing tire changer, right-wall tire rack & van load
            cam_ang = _lerp(-0.52, 0.42, u)
            cam_pos = np.array([2.9 * math.sin(cam_ang) - 0.8, 2.30 + cam_bob, -3.6 - 2.4 * u], dtype=np.float32)
            cam_target = np.array([_lerp(-0.5, 2.0, u), 1.20, _lerp(0.5, -2.2, u)], dtype=np.float32)

        # ---- SCENE 3A: BRIDGE DEPARTURE (0:55-1:02) — Doors Shut & Straight-Line Reverse ----
        elif mode == "bridge_depart":
            u = _clamp((t_sec - 55.56) / 6.44, 0.0, 1.0)
            static_env = self.shop_static
            dyn.add_mesh(_build_bay_door_mesh(0.95 - 0.25 * u), pos=(0.0, 0.0, -5.22))
            dyn.add_mesh(self.turntable_mesh, pos=(-2.2, 0.90, 1.2))
            dyn.add_mesh(self.gauge_mesh, pos=(-0.60, 1.72, 5.83))
            # 1) Close rear cargo doors smoothly (0..0.40)
            # 2) Translate van STRICTLY backward along its heading axis (yaw=0.0, zero lateral drift,
            #    exact synchronized backward wheel rotation) until it nearly exits driveway frame!
            door_ang = 2.15 * (1.0 - _smoothstep(0.0, 0.40, u))
            rev_u = _smoothstep(0.42, 1.0, u)
            van_yaw = 0.0
            rev_dist = 9.4 * rev_u
            van_x = 2.4 - rev_dist * math.sin(van_yaw)
            van_z = -7.2 - rev_dist * math.cos(van_yaw)
            wheel_spin = -rev_dist / 0.39  # negative spin rolls wheels cleanly backward (-Z)
            self._append_van_instance(
                dyn,
                pos=(van_x, 0.0, van_z),
                yaw=van_yaw,
                door_open_rad=door_ang,
                wheel_spin=wheel_spin,
                loaded_tires=True,
                bounce_y=0.015 * bass * rev_u * math.sin(2.0 * math.pi * b1),
            )
            # Locked steady driveway framing so straight reverse reads cleanly before hard cut to transit
            cam_pos = np.array([-6.2, 2.60, -18.8], dtype=np.float32)
            cam_target = np.array([0.9, 1.35, -9.8], dtype=np.float32)

        # ---- SCENE 3B: BRIDGE TRANSIT (1:02-1:15) — Continuous Road & Clean Paddock Arrival ----
        elif mode == "bridge_transit":
            u = _clamp((t_sec - 62.0) / 13.0, 0.0, 1.0)
            static_env = self.circuit_static
            dyn.add_mesh(deform_circuit_trees(self.circuit_trees, t_sec, b1, srv, drums))
            # Hard-cut into forward transit along the continuous inland asphalt access road (Z=-12.8).
            # Canopy, pit table, warmers & superbikes remain strictly hidden while the van drives in!
            pull_u = _smoothstep(0.76, 1.0, u)
            cruise_u = _clamp(u / 0.76, 0.0, 1.0)
            if u < 0.76:
                van_x = _lerp(-34.0, 1.8, cruise_u)
                van_z = -12.8
                van_yaw = math.pi * 0.5
                travel_dist = van_x + 34.0
            else:
                van_x = _lerp(1.8, 6.6, pull_u)
                van_z = _lerp(-12.8, -9.4, pull_u)
                van_yaw = _lerp(math.pi * 0.5, 1.15, pull_u)
                travel_dist = 35.8 + 5.88 * pull_u
            self._append_van_instance(
                dyn,
                pos=(van_x, 0.0, van_z),
                yaw=van_yaw,
                door_open_rad=0.0,
                wheel_spin=travel_dist / 0.39,
                loaded_tires=True,
                bounce_y=0.022 * (1.0 - pull_u) * (0.5 + 0.5 * bass) * math.sin(2.0 * math.pi * b2),
            )
            # Smooth steady side-3/4 tracking shot matching the van along the continuous asphalt road
            cam_pos = np.array([van_x + 6.4, 2.25, van_z - 5.8], dtype=np.float32)
            cam_target = np.array([van_x + 0.6, 1.25, van_z + 1.0], dtype=np.float32)

        # ---- SCENE 3C: BRIDGE PADDOCK SETUP (1:15-1:25) — Crew Raises Canopy, Gear at 85%+ ----
        elif mode == "bridge_paddock":
            u = _clamp((t_sec - 75.0) / 9.44, 0.0, 1.0)
            static_env = self.circuit_static
            dyn.add_mesh(deform_circuit_trees(self.circuit_trees, t_sec, b1, srv, drums))
            canopy_h = _lerp(0.18, 1.0, _smoothstep(0.06, 0.62, u))
            dyn.add_mesh(self.canopy_mesh, pos=(-0.5, 0.0, -6.8), scale=(1.0, canopy_h, 1.0))
            self._append_van_instance(
                dyn,
                pos=(6.6, 0.0, -9.4),
                yaw=1.15,
                door_open_rad=1.95 * _smoothstep(0.0, 0.35, u),
                wheel_spin=0.0,
                loaded_tires=True,
            )
            # Keep superbikes, paddock stands, tire warmers & pit tables strictly hidden until
            # the canopy reaches >= 85% deployed height so nothing clips the rising roof!
            if canopy_h >= 0.85:
                dyn.add_mesh(self.paddock_gear)
                for idx_b, (bx, bz) in enumerate(((-2.3, -6.6), (-0.4, -6.6), (1.5, -6.6))):
                    self._append_superbike_instance(
                        dyn,
                        idx_b,
                        (bx, 0.08, bz),
                        yaw=0.18,
                        lean_rad=0.0,
                        wheel_spin=0.0,
                        warmers_on=True,
                        on_stand=True,
                    )
            # Retiring specialist + 2 shop crew standing between the parked van & canopy footprint,
            # raising/watching/gesturing as the tent deploys!
            gesture = -1.25 * _clamp(canopy_h, 0.2, 1.0) + 0.14 * math.sin(2.0 * math.pi * b1)
            spec_m = _build_character_mesh(
                self.preset,
                shirt_rgb=(66.0, 96.0, 134.0),
                pants_rgb=(46.0, 52.0, 62.0),
                vest_rgb=(176.0, 72.0, 44.0),
                cap_rgb=(188.0, 46.0, 42.0),
                right_arm_pitch=gesture,
                left_arm_pitch=-0.75 if canopy_h < 0.85 else -0.45,
                head_nod=-0.18 * (1.0 - canopy_h),
                torso_lean=0.10,
            )
            crew1_m = _build_character_mesh(
                self.preset,
                shirt_rgb=(78.0, 118.0, 94.0),
                pants_rgb=(44.0, 48.0, 58.0),
                left_arm_pitch=-1.45 * canopy_h,
                right_arm_pitch=-1.45 * canopy_h,
                head_nod=-0.22 * (1.0 - canopy_h),
            )
            crew2_m = _build_character_mesh(
                self.preset,
                shirt_rgb=(88.0, 102.0, 146.0),
                pants_rgb=(48.0, 50.0, 58.0),
                right_arm_pitch=-1.05 * canopy_h + 0.12 * math.sin(2.0 * math.pi * b2),
                left_arm_pitch=-0.55,
                head_nod=-0.12 * (1.0 - canopy_h),
            )
            dyn.add_mesh(spec_m, pos=(3.10, 0.0, -7.40), rot=_rot_y(-1.25))
            dyn.add_mesh(crew1_m, pos=(2.75, 0.0, -8.55), rot=_rot_y(-1.05))
            dyn.add_mesh(crew2_m, pos=(4.15, 0.0, -8.70), rot=_rot_y(-1.40))
            cam_pos = np.array([_lerp(-6.8, -4.2, u), _lerp(3.0, 2.35, u), _lerp(-14.8, -12.6, u)], dtype=np.float32)
            cam_target = np.array([1.2, 1.35, -7.2], dtype=np.float32)

        # ---- SCENE 4: SECTION B (1:25-2:10) — Trackside Adrenaline (SRV Blues Solo!) ----
        elif mode == "b_trackside":
            static_env = self.circuit_static
            dyn.add_mesh(deform_circuit_trees(self.circuit_trees, t_sec, b1, srv, drums))
            dyn.add_mesh(self.paddock_gear)
            dyn.add_mesh(self.canopy_mesh, pos=(-0.5, 0.0, -6.8))
            self._append_van_instance(dyn, pos=(6.6, 0.0, -9.4), yaw=1.15, door_open_rad=1.85, wheel_spin=0.0, loaded_tires=True)

            # 3 superbikes carving knee-down INWARD around the banked left-hand corner with
            # curvature-driven spring-damped roll physics & monotonic lap advancement!
            shot_idx = int(self.section_b_kin.shot_index[f])
            pit_shot = shot_idx == 2
            for idx_b, (_, lane_off) in enumerate(SECTION_B_BIKE_LANES):
                u_b = float(self.section_b_kin.bike_u[idx_b, f])
                lean = float(self.section_b_kin.bike_lean[idx_b, f])
                b_pos, b_yaw, _ = circuit_corner_pose(u_b, lane_offset=lane_off)
                self._append_superbike_instance(
                    dyn,
                    idx_b,
                    tuple(b_pos),
                    yaw=b_yaw,
                    lean_rad=lean,
                    wheel_spin=t_sec * 34.0,
                    warmers_on=False,
                    with_rider=True,
                    b1=b1,
                )
                # Tire-scrub smoke & heat-shimmer particles trailing rear slick on 2x flux peaks
                n_part = 4 if (flux > 0.35 or srv > 0.55) else 2
                for p_i in range(n_part):
                    back = 0.95 + p_i * 0.42 + 0.22 * b2
                    px = float(b_pos[0]) - math.sin(b_yaw) * back + 0.14 * math.sin(t_sec * 9.0 + p_i)
                    py = float(b_pos[1]) + 0.16 + p_i * 0.10
                    pz = float(b_pos[2]) - math.cos(b_yaw) * back
                    p_col = (232.0, 224.0, 212.0) if (p_i % 2 == 0) else (255.0, 198.0, 118.0)
                    dyn.add_sphere((px, py, pz), (0.14 + 0.05 * p_i, 0.10 + 0.04 * p_i, 0.14 + 0.05 * p_i), 4, 6, p_col, emissive=(p_i % 2 == 1), rim=0.20)

            # Retiring specialist at pit wall signaling with lap board & crew peeling tire warmer
            peel_phase = 0.5 + 0.5 * math.sin(t_sec * 2.2)
            self._append_superbike_instance(
                dyn,
                0,
                (-1.2, 0.08, -5.6),
                yaw=0.25,
                lean_rad=0.0,
                wheel_spin=0.0,
                warmers_on=True,
                on_stand=True,
                warmer_peel_lift=0.32 * peel_phase if pit_shot else 0.0,
            )
            spec_at_wall = _build_character_mesh(
                self.preset,
                shirt_rgb=(66.0, 96.0, 134.0),
                pants_rgb=(46.0, 52.0, 62.0),
                vest_rgb=(176.0, 72.0, 44.0),
                cap_rgb=(188.0, 46.0, 42.0),
                right_arm_pitch=-1.35 + 0.14 * math.sin(2.0 * math.pi * b1),
                left_arm_pitch=-0.65,
                torso_lean=0.14,
                hold_board=True,
            )
            crew_warmer = _build_character_mesh(
                self.preset,
                shirt_rgb=(78.0, 118.0, 94.0),
                pants_rgb=(44.0, 48.0, 58.0),
                left_arm_pitch=-0.95 - 0.20 * peel_phase,
                right_arm_pitch=-0.95 - 0.20 * peel_phase,
                torso_lean=0.38,
                knee_bend=0.45,
            )
            dyn.add_mesh(spec_at_wall, pos=(1.8, 0.0, -2.35), rot=_rot_y(0.05))
            dyn.add_mesh(crew_warmer, pos=(-1.8, 0.0, -6.1), rot=_rot_y(1.1))

            # Rock-steady pre-simulated 6-shot critically damped camera (ZERO beat shake or flashes!)
            cam_pos = self.section_b_kin.cam_pos[f].copy()
            cam_target = self.section_b_kin.cam_target[f].copy()

        # ---- SCENE 5: SECTION A2 (2:10-2:40) — Golden-Hour Wrap-Up & Rider Celebration ----
        elif mode == "a2_golden_paddock":
            u = _clamp((t_sec - 131.11) / 28.89, 0.0, 1.0)
            static_env = self.circuit_static
            dyn.add_mesh(deform_circuit_trees(self.circuit_trees, t_sec, b1, srv, drums))
            dyn.add_mesh(self.paddock_gear)
            dyn.add_mesh(self.canopy_mesh, pos=(-0.5, 0.0, -6.8))
            self._append_van_instance(dyn, pos=(6.6, 0.0, -9.4), yaw=1.15, door_open_rad=2.10, wheel_spin=0.0, loaded_tires=True)

            # Riders rolling smoothly into the golden-hour paddock giving thumbs-up & fist-bumps!
            roll_u = _smoothstep(0.0, 0.45, u)
            for idx_b, (x0, x1, bz) in enumerate(((-9.5, -2.4, -4.6), (-11.2, -0.2, -5.6), (-12.5, 1.8, -6.4))):
                bx = _lerp(x0, x1, roll_u)
                self._append_superbike_instance(
                    dyn,
                    idx_b,
                    (bx, 0.0, bz),
                    yaw=math.pi * 0.5,
                    lean_rad=0.0,
                    wheel_spin=roll_u * 14.0,
                    warmers_on=False,
                    with_rider=True,
                    rider_thumbs_up=(u > 0.35),
                    b1=b1,
                )

            # Retiring specialist celebrating with fist-bump / wave gesture
            pump = -1.45 - 0.28 * math.sin(2.0 * math.pi * b1)
            spec_m = _build_character_mesh(
                self.preset,
                shirt_rgb=(66.0, 96.0, 134.0),
                pants_rgb=(46.0, 52.0, 62.0),
                vest_rgb=(176.0, 72.0, 44.0),
                cap_rgb=(188.0, 46.0, 42.0),
                right_arm_pitch=pump,
                left_arm_pitch=-0.85,
                head_nod=0.10 * math.sin(2.0 * math.pi * b2),
                thumbs_up=True,
            )
            dyn.add_mesh(spec_m, pos=(-0.8, 0.0, -3.6), rot=_rot_y(2.9))

            # Crew loading scuffed race tires smoothly into the open cargo van rear doors
            load_cy = (t_sec * 0.25) % 1.0
            carrying = load_cy < 0.55
            leg_u = _smoothstep(0.0, 1.0, (load_cy / 0.55) if carrying else ((load_cy - 0.55) / 0.45))
            c1_x = _lerp(2.2, 4.1, leg_u) if carrying else _lerp(4.1, 2.2, leg_u)
            c1_z = _lerp(-5.6, -9.5, leg_u) if carrying else _lerp(-9.5, -5.6, leg_u)
            c1_yaw = math.atan2(4.1 - 2.2, -9.5 + 5.6) if carrying else math.atan2(2.2 - 4.1, -5.6 + 9.5)
            crew1_m = _build_character_mesh(
                self.preset,
                shirt_rgb=(78.0, 118.0, 94.0),
                pants_rgb=(44.0, 48.0, 58.0),
                left_arm_pitch=-0.85 if carrying else 0.28 * math.sin(2.0 * math.pi * b1),
                right_arm_pitch=-0.85 if carrying else -0.28 * math.sin(2.0 * math.pi * b1),
                hold_tire=carrying,
            )
            crew2_m = _build_character_mesh(
                self.preset,
                shirt_rgb=(88.0, 102.0, 146.0),
                pants_rgb=(48.0, 50.0, 58.0),
                right_arm_pitch=-1.35 + 0.18 * math.sin(2.0 * math.pi * b1),
                thumbs_up=True,
            )
            dyn.add_mesh(crew1_m, pos=(c1_x, 0.0, c1_z), rot=_rot_y(c1_yaw))
            dyn.add_mesh(crew2_m, pos=(1.4, 0.0, -4.4), rot=_rot_y(-2.4))

            cam_pos = np.array([_lerp(-5.6, 3.4, u), 2.35 + cam_bob, _lerp(-11.4, -13.2, u)], dtype=np.float32)
            cam_target = np.array([_lerp(-1.2, 1.4, u), 1.18, -5.8], dtype=np.float32)

        # ---- SCENE 6: SECTION C (2:40-3:00) — Retiring from Tech Writing -> Track Days Ahead ----
        else:
            u = _clamp((t_sec - 160.0) / 20.0, 0.0, 1.0)
            static_env = self.shop_static
            # Bay door wide open with warm shop lights shining out into the golden-dusk sunset!
            dyn.add_mesh(_build_bay_door_mesh(0.96), pos=(0.0, 0.0, -5.22))
            dyn.add_mesh(self.turntable_mesh, pos=(-2.2, 0.90, 1.2))
            # Cargo van + 2 ready superbikes parked outside in the glowing sunset for the next track day!
            self._append_van_instance(dyn, pos=(4.4, 0.0, -9.8), yaw=-0.45, door_open_rad=0.0, wheel_spin=0.0, loaded_tires=True)
            self._append_superbike_instance(dyn, 0, (-2.5, 0.0, -8.6), yaw=0.55, lean_rad=0.08, wheel_spin=0.0)
            self._append_superbike_instance(dyn, 1, (-4.0, 0.0, -9.5), yaw=0.42, lean_rad=0.08, wheel_spin=0.0)

            # Brisk technical-writing closure props on workbench (laptop + manuals/notebooks)
            lid_open = 1.0 - _smoothstep(0.03, 0.19, u)
            book_open = 1.0 - _smoothstep(0.18, 0.34, u)
            dyn.add_mesh(_build_workbench_writing_props_mesh(lid_open_frac=lid_open, book_open_frac=book_open))
            # Freshly mounted superbike wheel standing cleanly on the right end of the workbench
            _, mounted_wheel, _ = self.bike_meshes[0]
            dyn.add_mesh(mounted_wheel, pos=(0.48, 1.32, 5.28), rot=_rot_y(0.35))

            if u < 0.40:
                # 1) 2:40-2:48: Inside the warmly lit dusk shop — elevated 3/4 side-angle clearly
                #    showing the specialist briskly closing the laptop & technical manuals while
                #    her partner stands beside her holding the tire gauge by the mounted wheel!
                lap_act = math.sin(math.pi * _clamp((u - 0.02) / 0.18, 0.0, 1.0))
                book_act = math.sin(math.pi * _clamp((u - 0.17) / 0.18, 0.0, 1.0))
                turn_out = _smoothstep(0.34, 0.40, u)
                spec_m = _build_character_mesh(
                    self.preset,
                    shirt_rgb=(66.0, 96.0, 134.0),
                    pants_rgb=(46.0, 52.0, 62.0),
                    vest_rgb=(176.0, 72.0, 44.0),
                    cap_rgb=(188.0, 46.0, 42.0),
                    left_arm_pitch=-0.55 - 0.72 * lap_act,
                    right_arm_pitch=-0.55 - 0.72 * book_act,
                    head_nod=0.16 - 0.12 * turn_out,
                    head_yaw=0.28 * _smoothstep(0.26, 0.38, u),
                    torso_lean=0.12 * (1.0 - turn_out),
                )
                partner_m = _build_character_mesh(
                    self.preset,
                    shirt_rgb=(82.0, 122.0, 96.0),
                    pants_rgb=(44.0, 48.0, 58.0),
                    right_arm_pitch=-1.05 - 0.14 * math.sin(t_sec * 2.2),
                    left_arm_pitch=-1.18 if u > 0.24 else -0.35,
                    head_yaw=-0.38,
                    head_nod=0.06 * math.sin(t_sec * 2.4),
                    thumbs_up=(u > 0.24),
                )
                dyn.add_mesh(spec_m, pos=(-1.62, 0.0, 4.62), rot=_rot_y(0.45 + turn_out * 1.15))
                dyn.add_mesh(partner_m, pos=(0.18, 0.0, 4.62), rot=_rot_y(-0.32 + turn_out * 1.35))
                # Partner holds analog tire pressure gauge cleanly visible beside freshly mounted wheel
                dyn.add_mesh(self.gauge_mesh, pos=(0.28, 1.24 + 0.02 * math.sin(t_sec * 2.2), 5.02), rot=_rot_y(-0.85))

                # Golden dust motes drifting warmly in the dusk shop & desk lamp glow
                for m_i in range(6):
                    mx = -0.55 + 0.65 * math.sin(t_sec * 0.42 + m_i * 1.1)
                    my = 1.20 + 0.40 * math.cos(t_sec * 0.35 + m_i * 0.9)
                    mz = 5.05 + 0.30 * math.sin(t_sec * 0.30 + m_i * 1.7)
                    dyn.add_sphere((mx, my, mz), (0.024, 0.024, 0.024), 3, 5, (255.0, 214.0, 132.0), emissive=True, rim=0.0)

                # Elevated right-3/4 camera looking across workbench so laptop, manuals, partner,
                # gauge & freshly mounted wheel are ALL 100% unobstructed in frame!
                cam_pos = np.array(
                    [_lerp(-2.55, -2.25, u / 0.40), _lerp(2.02, 1.98, u / 0.40), _lerp(3.45, 3.65, u / 0.40)],
                    dtype=np.float32,
                )
                cam_target = np.array([-0.42, 1.16, 5.32], dtype=np.float32)
            else:
                # 2) 2:48-2:55 (u 0.40..0.75): Specialist & partner walk out side-by-side through
                #    the warmly lit open shop bay door toward the van & superbikes in golden dusk!
                # 3) 2:55-3:00 (u 0.75..1.00): Hold on the warm sunset silhouette of shop, van & bikes
                #    as "Happy Retirement — Enjoy the Ride / Next Stop: Every Track Day" fades in!
                walk_u = _smoothstep(0.40, 0.76, u)
                hold_u = _smoothstep(0.75, 1.0, u)
                stride = math.sin(t_sec * 4.2) * (1.0 - _smoothstep(0.70, 0.77, u))
                sx = _lerp(-0.42, 1.35, walk_u)
                sz = _lerp(-2.2, -7.8, walk_u)
                px = _lerp(0.42, 2.20, walk_u)
                pz = _lerp(-2.4, -8.1, walk_u)
                walk_yaw = math.atan2(1.77, -5.6)  # angled warmly toward the parked van
                spec_yaw = _lerp(walk_yaw, 2.55, hold_u)
                part_yaw = _lerp(walk_yaw, -2.65, hold_u)

                spec_m = _build_character_mesh(
                    self.preset,
                    shirt_rgb=(66.0, 96.0, 134.0),
                    pants_rgb=(46.0, 52.0, 62.0),
                    vest_rgb=(176.0, 72.0, 44.0),
                    cap_rgb=(188.0, 46.0, 42.0),
                    left_arm_pitch=0.22 * stride,
                    right_arm_pitch=-0.22 * stride - 0.35 * hold_u,
                    head_nod=0.05 * math.sin(t_sec * 1.4),
                )
                partner_m = _build_character_mesh(
                    self.preset,
                    shirt_rgb=(82.0, 122.0, 96.0),
                    pants_rgb=(44.0, 48.0, 58.0),
                    left_arm_pitch=-0.22 * stride - 0.35 * hold_u,
                    right_arm_pitch=0.22 * stride,
                    head_nod=0.04 * math.cos(t_sec * 1.3),
                )
                dyn.add_mesh(spec_m, pos=(sx, 0.0, sz), rot=_rot_y(spec_yaw))
                dyn.add_mesh(partner_m, pos=(px, 0.0, pz), rot=_rot_y(part_yaw))
                dyn.add_mesh(self.gauge_mesh, pos=(-0.60, 1.72, 5.83))

                # Exterior sunset camera looking directly toward the glowing setting sun behind
                # the warmly lit shop, parked cargo van, superbikes, and couple!
                pan_u = _smoothstep(0.40, 1.0, u)
                cam_pos = np.array(
                    [_lerp(-5.1, -6.3, pan_u), _lerp(2.05, 2.32, pan_u), _lerp(-16.8, -19.2, pan_u)],
                    dtype=np.float32,
                )
                cam_target = np.array([_lerp(0.5, 0.2, pan_u), _lerp(1.48, 1.62, pan_u), -7.4], dtype=np.float32)

        return static_env, dyn.compile(), cam_pos, cam_target, lighting, mode

    def _render_sky_backdrop(  # pylint: disable=too-many-locals
        self,
        lighting: TimeOfDayLighting,
        cam_rot: np.ndarray,
    ) -> None:
        """Render dithered dynamic time-of-day sky gradient and sun disc into self._surface."""
        # Horizon row shift based on camera pitch (cam_rot[2] is camera forward vector)
        pitch_y = float(cam_rot[2, 1])
        hor_v = _clamp(0.54 + pitch_y * 0.55, 0.18, 0.86)
        y = self._sky_y

        # Smooth 3-stop vertical sky gradient (sky_top -> sky_mid -> sky_hor -> ground base)
        t_up = np.clip(y / max(0.05, hor_v), 0.0, 1.0)
        w1 = np.clip(t_up * 2.0, 0.0, 1.0)[:, :, None]
        w2 = np.clip((t_up - 0.5) * 2.0, 0.0, 1.0)[:, :, None]
        upper = lighting.sky_top[None, None, :] * (1.0 - w1) + lighting.sky_mid[None, None, :] * w1
        sky_col = upper * (1.0 - w2) + lighting.sky_hor[None, None, :] * w2

        # Soft ground fill below horizon
        below = np.clip((y - hor_v) / max(0.05, 1.0 - hor_v), 0.0, 1.0)[:, :, None]
        g_col = lighting.fog_rgb[None, None, :] * np.float32(0.45)
        grad = np.where(y[:, :, None] <= hor_v, sky_col, lighting.sky_hor[None, None, :] * (1.0 - below) + g_col * below)
        self._sky_buf[:] = grad

        # Project sun direction into camera space to paint warm sun disc & atmospheric halo
        sun_cam = lighting.sun_dir @ cam_rot.T
        if float(sun_cam[2]) > 0.12:
            focal_n = 0.90
            sx = float(sun_cam[0] / sun_cam[2]) * focal_n * (self.height / float(self.width)) * 2.0
            sy = 0.5 - float(sun_cam[1] / sun_cam[2]) * focal_n
            dx = (self._sky_x - sx) * (self.width / float(self.height))
            dy = (self._sky_y - sy) * 2.0
            r2 = dx * dx + dy * dy
            halo = np.exp(-r2 * 16.0) * 0.42 + np.exp(-r2 * 260.0) * 0.95
            self._sky_buf += halo[:, :, None] * lighting.sun_rgb[None, None, :]

        # Ordered 4x4 Bayer dithering eliminates gradient banding completely
        self._sky_buf += self._bayer[:, :, None]
        np.clip(self._sky_buf, 0.0, 255.0, out=self._sky_buf)
        np.copyto(self._sky_u8, self._sky_buf, casting="unsafe")
        self.pg.surfarray.blit_array(self._surface, np.transpose(self._sky_u8, (1, 0, 2)))

    def _draw_closing_title_card(self, t_sec: float) -> None:  # pylint: disable=too-many-locals
        """Fade in the clean closing retirement tribute title card during 2:55-3:00."""
        alpha = _smoothstep(174.5, 177.2, t_sec)
        if alpha < 0.02:
            return
        # Subtle bottom dark gradient scrim for crisp legibility over the dusk doorway
        scrim_h = int(round(self.height * 0.28))
        scrim = self.pg.Surface((self.width, scrim_h), self.pg.SRCALPHA)
        scrim.fill((8, 10, 22, int(round(alpha * 150))))
        self._surface.blit(scrim, (0, self.height - scrim_h))

        t_main = self._font_title.render(CLOSING_TITLE, True, (252, 240, 212))
        t_shad = self._font_title.render(CLOSING_TITLE, True, (8, 8, 16))
        s_main = self._font_sub.render(CLOSING_SUBTITLE, True, (238, 186, 114))
        s_shad = self._font_sub.render(CLOSING_SUBTITLE, True, (8, 8, 16))

        a_fg = int(round(alpha * 248))
        a_sh = int(round(alpha * 195))
        for surf, av in ((t_main, a_fg), (t_shad, a_sh), (s_main, a_fg), (s_shad, a_sh)):
            surf.set_alpha(av)

        cx = self.width // 2
        ty = int(round(self.height * 0.78))
        self._surface.blit(t_shad, (cx - t_main.get_width() // 2 + 2, ty + 2))
        self._surface.blit(t_main, (cx - t_main.get_width() // 2, ty))
        sy = ty + t_main.get_height() + 10
        self._surface.blit(s_shad, (cx - s_main.get_width() // 2 + 1, sy + 1))
        self._surface.blit(s_main, (cx - s_main.get_width() // 2, sy))

    def render_frame(self, frame_idx: int) -> Any:  # pylint: disable=too-many-locals,too-many-statements
        """Render frame_idx to self._surface using vectorized NumPy transform, lighting & painter sort."""
        f = max(0, min(self.audio.total_frames - 1, int(frame_idx)))
        t_sec = f / float(self.audio.fps)
        static_env, dyn_mesh, cam_pos, cam_target, lighting, mode = self.build_frame_scene(f)
        self.last_triangle_count = static_env.tri_count + dyn_mesh.tri_count
        self.last_scene_name = mode
        self.last_lighting = lighting

        # Build orthonormal look-at camera basis
        fwd = cam_target - cam_pos
        fwd = (fwd / max(1e-6, float(np.linalg.norm(fwd)))).astype(np.float32)
        up_w = np.array([0.0, 1.0, 0.0], dtype=np.float32)
        right = np.cross(up_w, fwd)
        right = (right / max(1e-6, float(np.linalg.norm(right)))).astype(np.float32)
        up = np.cross(fwd, right).astype(np.float32)
        cam_rot = np.stack((right, up, fwd), axis=0).astype(np.float32)

        # 1) Sky gradient + sun + Bayer dithering
        self._render_sky_backdrop(lighting, cam_rot)

        # 2) Concatenate pre-compiled static environment + transformed dynamic rigs
        v_off = static_env.verts.shape[0]
        verts = np.vstack((static_env.verts, dyn_mesh.verts)) if dyn_mesh.verts.shape[0] > 0 else static_env.verts
        faces = (
            np.vstack((static_env.faces, dyn_mesh.faces + v_off))
            if dyn_mesh.faces.shape[0] > 0
            else static_env.faces
        )
        normals = (
            np.vstack((static_env.normals, dyn_mesh.normals))
            if dyn_mesh.normals.shape[0] > 0
            else static_env.normals
        )
        rgb = np.vstack((static_env.rgb, dyn_mesh.rgb)) if dyn_mesh.rgb.shape[0] > 0 else static_env.rgb
        emissive = (
            np.concatenate((static_env.emissive, dyn_mesh.emissive))
            if dyn_mesh.emissive.shape[0] > 0
            else static_env.emissive
        )
        dbl = (
            np.concatenate((static_env.double_sided, dyn_mesh.double_sided))
            if dyn_mesh.double_sided.shape[0] > 0
            else static_env.double_sided
        )
        rim_w = np.concatenate((static_env.rim, dyn_mesh.rim)) if dyn_mesh.rim.shape[0] > 0 else static_env.rim
        bias_w = np.concatenate((static_env.bias, dyn_mesh.bias)) if dyn_mesh.bias.shape[0] > 0 else static_env.bias

        # 3) Transform vertices to camera space & cull near-plane + backfaces
        cam_v = (verts - cam_pos[None, :]) @ cam_rot.T
        tri_c = cam_v[faces]  # (F, 3, 3)
        valid = tri_c[:, :, 2].min(axis=1) > 0.35

        # Backface culling in world space for closed solid meshes (2x speedup with zero visual loss!)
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

            focal = float(self.height) * 0.90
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

                # 4) Vectorized multi-light shading: sun + hemisphere + rim + shop bay/desk lamps
                centers = w_tri.mean(axis=1)
                ndotl = np.maximum(0.0, norms @ lighting.sun_dir)
                sky_hemi = np.clip(0.5 + 0.5 * norms[:, 1], 0.0, 1.0)
                light_acc = (
                    lighting.ambient_color[None, :] * (0.68 + 0.32 * sky_hemi)[:, None]
                    + lighting.sun_color[None, :] * (0.76 * ndotl)[:, None]
                )

                # Warm rim highlight along silhouette grazing edges facing sun
                to_cam = cam_pos[None, :] - centers
                to_cam /= np.maximum(1e-5, np.linalg.norm(to_cam, axis=1, keepdims=True))
                fresnel = np.power(np.clip(1.0 - np.abs(np.sum(norms * to_cam, axis=1)), 0.0, 1.0), 2.2)
                light_acc += (fresnel * rims * 0.48)[:, None] * lighting.rim_color[None, :]

                # Interior shop bay lights & cozy amber workbench desk lamp (warm glow throughout dusk!)
                if lighting.bay_lamp_level > 0.02:
                    bay_p = np.array([0.0, 4.1, 1.0], dtype=np.float32)
                    d2 = np.sum((bay_p[None, :] - centers) ** 2, axis=1)
                    atten = (lighting.bay_lamp_level * 0.56) / (1.0 + 0.050 * d2)
                    light_acc += atten[:, None] * np.array([1.06, 0.95, 0.80], dtype=np.float32)[None, :]
                if lighting.desk_lamp_level > 0.02:
                    lamp_p = np.array([-0.34, 1.38, 5.30], dtype=np.float32)
                    d2_l = np.sum((lamp_p[None, :] - centers) ** 2, axis=1)
                    lamp_gain = 0.72 if lighting.bay_lamp_level > 0.4 else 1.45
                    atten_l = (lighting.desk_lamp_level * lamp_gain) / (1.0 + 0.24 * d2_l)
                    light_acc += atten_l[:, None] * np.array([1.22, 0.82, 0.44], dtype=np.float32)[None, :]

                lit = np.where(emis[:, None], cols, cols * light_acc)

                # Smooth atmospheric distance fog
                depths = tri_c[:, :, 2].mean(axis=1)
                fog_f = np.clip((depths - 18.0) / 56.0, 0.0, 0.52)[:, None]
                fog_f = np.where(emis[:, None], fog_f * 0.12, fog_f)
                final_rgb = np.clip(lit * (1.0 - fog_f) + lighting.fog_rgb[None, :] * fog_f, 0.0, 255.0).astype(
                    np.uint8
                )

                # Back-to-front painter's sort (incorporating clean architectural depth bias)
                order = np.argsort(-(depths + biases))
                draw_poly = self.pg.draw.polygon
                surf = self._surface
                for idx in order:
                    c = final_rgb[idx]
                    pts = (
                        (int(sx_i[idx, 0]), int(sy_i[idx, 0])),
                        (int(sx_i[idx, 1]), int(sy_i[idx, 1])),
                        (int(sx_i[idx, 2]), int(sy_i[idx, 2])),
                    )
                    draw_poly(surf, (int(c[0]), int(c[1]), int(c[2])), pts)

        # 5) Closing title card during final 10s of Section C
        self._draw_closing_title_card(t_sec)
        return self._surface


# ---------------------------------------------------------------------------
# Pipeline Loader, Live Preview & Deterministic Offline MP4 Export
# ---------------------------------------------------------------------------


def _load_trackside_pipeline(  # pylint: disable=too-many-arguments,too-many-positional-arguments,too-many-locals
    pygame_mod: Any,
    track_name: str,
    width: int,
    height: int,
    fps: int,
    quality: str,
    keep_stereo: bool = True,
) -> tuple[TracksideFarewellRenderer, np.ndarray | None, int, Path]:
    """Load master.ogg, arrangement_map.json, and optional stems; build 3D renderer."""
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
    with map_path.open("r", encoding="utf-8") as f:
        amap = json.load(f)

    dur_sec = max(0.05, mono.shape[0] / float(sr))
    total_frames = max(1, int(round(dur_sec * fps)))
    out_dir = track_output_dir(track_name)
    stem_rms: dict[str, np.ndarray] = {}
    for key, candidates in STEM_FILES.items():
        for fname in candidates:
            spath = out_dir / fname
            if spath.exists():
                _, smono, _ = load_audio_stereo_and_mono(spath, sample_rate=sr)
                stem_rms[key] = _stem_rms_curve(smono, total_frames, sr, fps)
                del smono
                break

    audio_data = extract_trackside_audio_data(mono, sr, amap, fps=fps, stem_rms_envelopes=stem_rms)
    del mono
    renderer = TracksideFarewellRenderer(pygame_mod, audio_data, width=width, height=height, quality=quality)
    return renderer, stereo, sr, audio_path


def run_visualizer(  # pylint: disable=too-many-arguments,too-many-positional-arguments,too-many-locals
    track_name: str = DEFAULT_TRACK_NAME,
    width: int = PREVIEW_W,
    height: int = PREVIEW_H,
    fps: int = PREVIEW_FPS,
    quality: str = "preview",
) -> int:
    """Launch interactive live 3D Trackside Farewell preview synced to master.ogg."""
    # pylint: disable=import-outside-toplevel,no-member
    import pygame

    from player import Deck

    try:
        pygame.mixer.pre_init(SAMPLE_RATE, -16, 2, 1024)
        pygame.init()
        renderer, stereo, sr, _ = _load_trackside_pipeline(
            pygame, track_name, width=width, height=height, fps=fps, quality=quality
        )
    except FileNotFoundError as exc:
        print(exc)
        return 1

    screen = pygame.display.set_mode((width, height))
    pygame.display.set_caption(f"{renderer.audio.title_display} — 3D Tribute ({quality})")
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
                    deck.seek_seconds(min(renderer.audio.duration_sec - 0.1, deck.current_sample() / float(sr) + 5.0))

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
        renderer, _, _, audio_path = _load_trackside_pipeline(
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
                if frame_idx % 30 == 0 or frame_idx == total_frames - 1:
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
        description="High-detail offline 3D Trackside Farewell visualizer & MP4 exporter."
    )
    parser.add_argument("--track", default=DEFAULT_TRACK_NAME, help=f"Track name (default: {DEFAULT_TRACK_NAME})")
    parser.add_argument("--fps", type=int, default=None, help="Target FPS (default: 30).")
    parser.add_argument("--width", type=int, default=None, help=f"Width (default: {PREVIEW_W} preview / {EXPORT_W} export).")
    parser.add_argument("--height", type=int, default=None, help=f"Height (default: {PREVIEW_H} preview / {EXPORT_H} export).")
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
    parser.add_argument("--duration", type=float, default=None, help="Optional duration cap in seconds.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for visualizer_trackside_farewell.py."""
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
    "CLOSING_SUBTITLE",
    "CLOSING_TITLE",
    "DEFAULT_BPM",
    "DEFAULT_DURATION_SEC",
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
    "SECTION_B_BIKE_LANES",
    "SECTION_B_END_SEC",
    "SECTION_B_SHOTS",
    "SECTION_B_START_SEC",
    "STEM_FILES",
    "SectionBKinematics",
    "SwayingTreesRig",
    "TimeOfDayLighting",
    "TracksideAudioData",
    "TracksideFarewellRenderer",
    "build_bayer_dither_map",
    "build_circuit_static_scene",
    "build_circuit_trees",
    "build_paddock_gear_mesh",
    "build_shop_static_scene",
    "circuit_corner_curvature",
    "circuit_corner_pose",
    "compute_section_b_kinematics",
    "compute_time_of_day_lighting",
    "deform_circuit_trees",
    "export_video",
    "extract_trackside_audio_data",
    "get_quality_preset",
    "main",
    "run_visualizer",
]


if __name__ == "__main__":
    sys.exit(main())
