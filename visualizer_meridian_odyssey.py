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

    # Surrounding Pacific red cedar trunks + layered evergreen canopy cones
    tree_coords = (
        (-8.5, 4.0), (-5.5, 9.5), (-11.0, 14.0), (-3.8, 16.5),
        (5.2, 5.5), (9.0, 10.0), (4.5, 14.5), (11.5, 16.0),
        (-7.5, -2.5), (7.2, -1.5), (-2.2, 20.0), (3.4, 21.5),
        (-13.5, 6.0), (13.2, 7.5),
    )
    for tx, tz in tree_coords:
        th = float(rng.uniform(11.0, 16.0))
        tr = float(rng.uniform(0.55, 0.92))
        mb.add_cylinder((tx, -0.4, tz), (tx, th, tz), tr * 1.25, tr * 0.42, 7, (76, 52, 38))
        for tier in range(3):
            y0 = 4.2 + tier * 2.9
            mb.add_cylinder((tx, y0, tz), (tx, y0 + 3.4, tz), 2.8 - tier * 0.55, 0.22, 7, (28 + tier * 6, 68 + tier * 8, 48 + tier * 4))

    # Hero foreground ancient cedar trunk at (0.0, y, 5.5) with deep vertical hollow bark fissure
    # Left & right split bark jambs framing a dark interior cavity at z=5.5
    mb.add_cylinder((-1.15, -0.4, 5.5), (-1.05, 12.0, 5.5), 1.05, 0.72, 7, (86, 56, 40))
    mb.add_cylinder((1.15, -0.4, 5.5), (1.05, 12.0, 5.5), 1.05, 0.72, 7, (82, 54, 38))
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
    """Biome 1: Red Canyon Desert w/ sandstone slot-canyon arch & foreground quartz/obsidian boulder."""
    mb = MeshBuilder()
    rng = np.random.default_rng(20202)

    # Rippled terracotta desert canyon floor
    xs = np.linspace(-24.0, 24.0, 18, dtype=np.float32)
    zs = np.linspace(-18.0, 28.0, 18, dtype=np.float32)
    gx, gz = np.meshgrid(xs, zs, indexing="ij")
    h = (0.35 * np.sin(gx * 0.32 + gz * 0.18) + 0.06 * np.maximum(0.0, np.abs(gx) - 6.0) ** 1.5).astype(np.float32)
    rgb_g = np.zeros((18, 18, 3), dtype=np.float32)
    rgb_g[:, :, 0] = 186.0 + 18.0 * np.sin(gz * 0.35)
    rgb_g[:, :, 1] = 104.0 + 14.0 * np.cos(gx * 0.3)
    rgb_g[:, :, 2] = 68.0 + 10.0 * np.sin(gx * 0.4)
    mb.add_terrain_grid(xs, zs, h, rgb_g)

    # Sandstone slot-canyon entry arch behind camera / framing exit at z=-3.5
    mb.add_box((-3.8, 4.5, -3.5), (3.6, 10.0, 4.5), (176, 86, 54))
    mb.add_box((3.8, 4.5, -3.5), (3.6, 10.0, 4.5), (168, 82, 52))
    mb.add_box((0.0, 8.6, -3.5), (10.5, 2.8, 4.4), (192, 98, 60))

    # Sculpted layered red-rock mesa cliffs along left/right & distant horizon
    mesas = (
        (-11.0, 6.0, 6.5, 11.0, 9.0),
        (11.5, 7.5, 7.0, 12.5, 10.0),
        (-13.5, 17.5, 8.0, 14.0, 11.0),
        (13.0, 19.0, 8.5, 13.0, 10.0),
        (0.0, 24.5, 18.0, 9.5, 6.0),
    )
    for mx, mz, mw, mh, md in mesas:
        mb.add_box((mx, mh * 0.35, mz), (mw, mh * 0.7, md), (166, 76, 48))
        mb.add_box((mx, mh * 0.75, mz), (mw * 0.82, mh * 0.36, md * 0.82), (196, 102, 62))
        mb.add_box((mx, mh * 0.96, mz), (mw * 0.62, mh * 0.16, md * 0.62), (212, 126, 76))

    # Hero glistening faceted quartz/obsidian boulder at (0.0, 1.6, 7.0)
    mb.add_icosa_rock((0.0, 1.55, 7.0), (1.75, 1.55, 1.55), (44, 38, 62), rng=rng, jitter=0.16)
    mb.add_icosa_rock((0.25, 2.1, 6.1), (0.62, 0.78, 0.50), (146, 198, 224), rng=rng, jitter=0.12, emissive=True)
    mb.add_icosa_rock((-0.45, 1.8, 6.2), (0.50, 0.64, 0.45), (118, 168, 210), rng=rng, jitter=0.12)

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
    """Biome 2: Alpine Glacial Peak w/ ice cave exit arch & dark meltwater crack portal."""
    mb = MeshBuilder()

    # Crisp snowfield & frozen glacier shelf
    xs = np.linspace(-24.0, 24.0, 18, dtype=np.float32)
    zs = np.linspace(-16.0, 30.0, 18, dtype=np.float32)
    gx, gz = np.meshgrid(xs, zs, indexing="ij")
    h = (0.4 * np.sin(gx * 0.25) + 0.14 * np.maximum(0.0, gz - 10.0)).astype(np.float32)
    rgb_g = np.zeros((18, 18, 3), dtype=np.float32)
    rgb_g[:, :, 0] = 196.0 + 18.0 * np.cos(gx * 0.3)
    rgb_g[:, :, 1] = 214.0 + 14.0 * np.sin(gz * 0.3)
    rgb_g[:, :, 2] = 232.0
    mb.add_terrain_grid(xs, zs, h, rgb_g)

    # Ice cave arch framing biome exit at z=-3.2
    mb.add_cylinder((-3.2, -0.5, -3.2), (-2.2, 6.2, -3.2), 1.9, 1.2, 6, (108, 178, 224))
    mb.add_cylinder((3.2, -0.5, -3.2), (2.2, 6.2, -3.2), 1.9, 1.2, 6, (102, 172, 220))
    mb.add_box((0.0, 6.4, -3.2), (7.6, 2.2, 3.2), (124, 194, 234))

    # Jagged alpine granite & snow-capped peaks
    peaks = (
        (-13.0, 16.0, 7.0, 14.5), (-4.0, 22.0, 8.5, 18.0),
        (6.5, 20.0, 8.0, 16.5), (14.5, 15.0, 6.8, 13.5),
        (-10.5, 7.5, 4.5, 8.5), (10.8, 8.5, 4.8, 9.0),
    )
    for px, pz, pr, ph in peaks:
        mb.add_cylinder((px, -0.5, pz), (px, ph * 0.65, pz), pr, pr * 0.42, 6, (88, 102, 124))
        mb.add_cylinder((px, ph * 0.62, pz), (px, ph, pz), pr * 0.44, 0.15, 6, (218, 230, 240))

    # Foreground frozen glacier ice ridge with dark turquoise meltwater crack at (0, 0.25, 6.5)
    mb.add_box((-2.2, 0.35, 6.5), (3.4, 0.9, 4.2), (144, 206, 234))
    mb.add_box((2.2, 0.35, 6.5), (3.4, 0.9, 4.2), (138, 198, 230))
    # Dark meltwater fissure slot between ice plates
    mb.add_box((0.0, 0.08, 6.5), (1.35, 0.35, 4.4), (10, 38, 64), emissive=True)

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


def _build_biome_volcanic_coast() -> BiomeScene:
    """Biome 4: Volcanic Basalt Coast at dusk w/ hexagonal basalt sea stacks & drifting glowing ember."""
    mb = MeshBuilder()
    rng = np.random.default_rng(20505)

    # Dark volcanic sea surface & black basalt shore
    xs = np.linspace(-24.0, 24.0, 18, dtype=np.float32)
    zs = np.linspace(-16.0, 28.0, 18, dtype=np.float32)
    gx, gz = np.meshgrid(xs, zs, indexing="ij")
    h = (0.22 * np.sin(gx * 0.4 + gz * 0.35) - 0.35).astype(np.float32)
    rgb_g = np.zeros((18, 18, 3), dtype=np.float32)
    rgb_g[:, :, 0] = 36.0 + 12.0 * np.sin(gz * 0.3)
    rgb_g[:, :, 1] = 28.0 + 8.0 * np.cos(gx * 0.3)
    rgb_g[:, :, 2] = 44.0 + 12.0 * np.sin(gx * 0.35)
    mb.add_terrain_grid(xs, zs, h, rgb_g)

    # Hexagonal columnar black basalt sea stacks (clusters of 6-sided columns)
    stack_clusters = (
        (-7.5, 8.0, 9.0), (-4.2, 13.5, 11.5), (5.5, 9.0, 10.2),
        (9.0, 15.0, 12.5), (-11.0, 17.5, 13.0), (0.8, 18.5, 11.0),
    )
    for cx, cz, ch in stack_clusters:
        for dx, dz, h_mul in ((0.0, 0.0, 1.0), (-1.1, 0.6, 0.72), (1.1, 0.5, 0.66), (0.2, -1.0, 0.55)):
            mb.add_cylinder((cx + dx, -0.6, cz + dz), (cx + dx, ch * h_mul, cz + dz), 0.72, 0.68, 6, (34, 34, 42))

    # Glowing magma fissure veins along near basalt shelf
    mb.add_box((-2.5, -0.1, 5.2), (1.8, 0.45, 2.6), (38, 32, 36))
    mb.add_box((2.4, -0.1, 5.6), (1.8, 0.45, 2.6), (38, 32, 36))
    mb.add_box((0.0, -0.18, 6.2), (1.2, 0.25, 3.4), (234, 96, 36), emissive=True)

    # Hero drifting glowing volcanic ember at (0.0, 2.6, 6.2)
    mb.add_icosa_rock((0.0, 2.6, 6.2), (0.58, 0.58, 0.58), (242, 126, 42), rng=rng, jitter=0.14, emissive=True)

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
    """Biome 5: Bioluminescent Rainforest w/ misty fern canopy & golden raindrop on fern tip."""
    mb = MeshBuilder()
    rng = np.random.default_rng(20606)

    # Dark mossy nocturnal rainforest floor
    xs = np.linspace(-22.0, 22.0, 18, dtype=np.float32)
    zs = np.linspace(-16.0, 26.0, 18, dtype=np.float32)
    gx, gz = np.meshgrid(xs, zs, indexing="ij")
    h = (0.38 * np.sin(gx * 0.34) * np.cos(gz * 0.28)).astype(np.float32)
    rgb_g = np.zeros((18, 18, 3), dtype=np.float32)
    rgb_g[:, :, 0] = 16.0 + 6.0 * np.sin(gx * 0.5)
    rgb_g[:, :, 1] = 46.0 + 12.0 * np.cos(gz * 0.4)
    rgb_g[:, :, 2] = 48.0 + 10.0 * np.sin(gz * 0.3)
    mb.add_terrain_grid(xs, zs, h, rgb_g)

    # Buttress rainforest trunks & lush arching fern fronds
    trunks = ((-7.5, 5.0), (7.8, 5.5), (-5.5, 13.0), (6.0, 14.0), (-11.0, 11.0), (11.0, 11.5), (0.0, 18.5))
    for tx, tz in trunks:
        mb.add_cylinder((tx, -0.5, tz), (tx, 13.5, tz), 0.95, 0.45, 7, (34, 48, 46))
        mb.add_cylinder((tx, 6.5, tz), (tx, 10.5, tz), 3.6, 0.8, 7, (18, 66, 62))

    # Glowing cyan/violet bioluminescent mushrooms along forest floor
    mushrooms = ((-3.6, 4.2), (3.8, 4.8), (-2.8, 9.2), (3.2, 10.2), (-5.0, 7.8), (4.6, 8.2))
    for idx, (mx, mz) in enumerate(mushrooms):
        col = (64, 224, 206) if idx % 2 == 0 else (146, 118, 236)
        mb.add_cylinder((mx, 0.0, mz), (mx, 0.85, mz), 0.16, 0.12, 6, (48, 86, 84))
        mb.add_cylinder((mx, 0.80, mz), (mx, 1.15, mz), 0.65, 0.15, 7, col, emissive=True)

    # Hero arching foreground fern frond reaching toward (0.0, 2.3, 6.2) w/ golden raindrop at tip
    mb.add_cylinder((-2.6, 0.2, 7.4), (-0.4, 2.5, 6.3), 0.26, 0.08, 5, (32, 124, 92))
    mb.add_box((-1.3, 1.6, 6.8), (2.2, 0.14, 0.9), (36, 144, 104), yaw=0.45)
    # Glistening golden raindrop poised at the fern tip
    mb.add_icosa_rock((0.0, 2.25, 6.1), (0.52, 0.66, 0.52), (242, 204, 82), rng=rng, jitter=0.05, emissive=True)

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
    """Biome 6: Highland Savanna / Steppe at golden sunrise w/ horizon sun ring portal."""
    mb = MeshBuilder()
    rng = np.random.default_rng(20707)

    # Rolling golden highland steppe hills
    xs = np.linspace(-26.0, 26.0, 18, dtype=np.float32)
    zs = np.linspace(-16.0, 32.0, 18, dtype=np.float32)
    gx, gz = np.meshgrid(xs, zs, indexing="ij")
    h = (0.55 * np.sin(gx * 0.18) * np.cos(gz * 0.16) + 0.08 * np.maximum(0.0, gz - 14.0)).astype(np.float32)
    rgb_g = np.zeros((18, 18, 3), dtype=np.float32)
    rgb_g[:, :, 0] = 198.0 + 18.0 * np.sin(gx * 0.25)
    rgb_g[:, :, 1] = 152.0 + 16.0 * np.cos(gz * 0.25)
    rgb_g[:, :, 2] = 62.0 + 10.0 * np.sin(gz * 0.3)
    mb.add_terrain_grid(xs, zs, h, rgb_g)

    # Flat-topped silhouette acacia trees framing the golden horizon
    acacias = ((-9.5, 11.0, 5.2), (10.2, 12.5, 5.8), (-14.0, 19.0, 6.2), (13.5, 20.5, 6.4))
    for ax, az, ah in acacias:
        mb.add_cylinder((ax, -0.3, az), (ax + 0.3, ah, az), 0.34, 0.20, 6, (76, 52, 34))
        mb.add_cylinder((ax + 0.3, ah - 0.3, az), (ax + 0.3, ah + 0.75, az), 3.4, 2.8, 8, (96, 86, 42))

    # Distant low glowing golden horizon sun disc/ring at (0.0, 4.2, 22.0)
    mb.add_icosa_rock((0.0, 4.2, 21.5), (3.2, 3.2, 1.2), (246, 198, 92), rng=rng, jitter=0.02, emissive=True)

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
    """Biome 7: Pacific Coast Return — calm moonlit coastal meadow echoing Biome 0."""
    mb = MeshBuilder()
    rng = np.random.default_rng(20808)

    # Gentle coastal meadow bluff sloping toward calm moonlit Pacific ocean
    xs = np.linspace(-24.0, 24.0, 18, dtype=np.float32)
    zs = np.linspace(-16.0, 30.0, 18, dtype=np.float32)
    gx, gz = np.meshgrid(xs, zs, indexing="ij")
    land_mask = gz < 11.0
    h = np.where(
        land_mask,
        0.45 * np.sin(gx * 0.25) + 0.12 * np.maximum(0.0, 10.0 - gz),
        -0.45 + 0.08 * np.sin(gx * 0.4 + gz * 0.5),
    ).astype(np.float32)
    rgb_g = np.zeros((18, 18, 3), dtype=np.float32)
    rgb_g[:, :, 0] = np.where(land_mask, 36.0, 24.0)
    rgb_g[:, :, 1] = np.where(land_mask, 62.0, 48.0)
    rgb_g[:, :, 2] = np.where(land_mask, 56.0, 82.0)
    mb.add_terrain_grid(xs, zs, h, rgb_g)

    # Coastal cedar silhouettes framing the moonlit meadow (full-circle callback to Biome 0)
    cedars = ((-8.5, 4.5), (-10.8, 8.5), (8.6, 5.0), (11.2, 8.8))
    for cx, cz in cedars:
        mb.add_cylinder((cx, 0.0, cz), (cx, 10.5, cz), 0.68, 0.30, 7, (44, 38, 42))
        for tier in range(3):
            y0 = 3.2 + tier * 2.2
            mb.add_cylinder((cx, y0, cz), (cx, y0 + 2.8, cz), 2.5 - tier * 0.45, 0.2, 7, (26, 48, 56))

    # Calm silver full moon over the Pacific horizon
    mb.add_icosa_rock((0.0, 7.6, 24.0), (2.2, 2.2, 0.8), (222, 232, 244), rng=rng, jitter=0.01, emissive=True)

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
        # Misty forest floating sunlit dust/pollen motes + gentle fern sway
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
        return mb.compile()

    if biome_idx == 4:
        # Volcanic coast rising glowing embers & fumarole puffs
        for e_i in range(18):
            ey = ((t_sec * (1.1 + 0.3 * (e_i % 4)) + e_i * 0.7) % 7.5) + 0.1
            ex = math.sin(t_sec * 1.3 + e_i * 1.7) * 1.6 + ((e_i % 7) - 3) * 1.9
            ez = 4.5 + (e_i % 6) * 2.1
            sz = 0.08 + 0.07 * (bass_rms * 0.5 + high_flux * 0.5)
            col = (246, 152, 54) if e_i % 2 == 0 else (238, 92, 42)
            mb.add_box((ex, ey, ez), (sz, sz, sz), col, emissive=True)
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
        # Highland savanna wind-swept golden grass tufts undulating to 1x bass
        for g_i in range(24):
            gx = ((g_i % 8) - 3.5) * 2.4 + math.sin(g_i * 2.3) * 0.6
            gz = 2.2 + (g_i // 8) * 3.8
            lean = 0.35 + sway_1x * 0.65
            mb.add_cylinder((gx, -0.1, gz), (gx + lean, 0.95 + 0.25 * bass_rms, gz), 0.08, 0.02, 3, (226, 184, 72))
        return mb.compile()

    if biome_idx == 7:
        # Pacific coast moonlit shimmer ripples & calm night fireflies
        for r_i in range(12):
            rz = 11.8 + r_i * 1.15
            rx = math.sin(t_sec * 0.9 + r_i * 1.4) * (0.5 + 0.35 * bass_rms)
            rw = 0.65 + 0.35 * math.sin(beat_1x * math.pi + r_i)
            mb.add_box((rx, -0.36, rz), (rw, 0.04, 0.16), (192, 212, 236), emissive=True)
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
        self._out_surf = (
            self._native_surf
            if (self.width == self.native_w and self.height == self.native_h)
            else self.pg.Surface((self.width, self.height))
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

    def _draw_biome_atmosphere(
        self,
        biome_idx: int,
        t_sec: float,
        bass_rms: float,
        high_flux: float,
    ) -> None:
        """Draw biome-specific volumetric overlays (sunbeams, mist bands, steam)."""
        surf = self._native_surf
        w, h = self.native_w, self.native_h
        if biome_idx == 3:
            # Turquoise underwater sunbeams slicing down from surface
            beam = self.pg.Surface((w, h), self.pg.SRCALPHA)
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
            # Rising volcanic fumarole steam veil near lower horizon
            veil = self.pg.Surface((w, h), self.pg.SRCALPHA)
            for i in range(3):
                cx = int(w * (0.28 + 0.22 * i) + math.sin(t_sec * 0.8 + i) * 16)
                cy = int(h * 0.72 - ((t_sec * 22 + i * 35) % 90))
                rad = int(42 + 16 * bass_rms)
                self.pg.draw.circle(veil, (190, 128, 112, 26), (cx, cy), rad)
            surf.blit(veil, (0, 0))

    def _draw_portal_wipe(self, cam: CameraState) -> None:
        """Render the organic silhouette/iris portal wipe as camera clips through the portal object."""
        alpha = cam.wipe_alpha
        if alpha <= 0.005:
            return
        w, h = self.native_w, self.native_h
        cx, cy = w // 2, h // 2
        overlay = self.pg.Surface((w, h), self.pg.SRCALPHA)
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
        self._draw_biome_atmosphere(cam.biome_idx, t_sec, bass, hflux)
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
