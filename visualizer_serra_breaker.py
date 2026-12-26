#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright 2026 Dustin Massop
"""3D Cloud-Forest Gorge & Waterfall visualizer & MP4 exporter for Serra Breaker (136 BPM).

Pure Python / Pygame + NumPy perspective 3D software renderer (zero external GPU/OpenGL
dependencies) featuring layered moss-dark rocky gorge ridges, a welded cascading ribbon
waterfall dropping into a reflective basin, drifting translucent mist bands, volumetric
canopy light shafts, multi-rate (1x/2x) audio-reactive water/spray/rim-light physics,
and arrangement-synced camera choreography.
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

TRACK_ID: str = "serra_breaker"

NATIVE_W: int = 480
NATIVE_H: int = 360
PREVIEW_W: int = 960
PREVIEW_H: int = 720
PREVIEW_FPS: int = 60
EXPORT_W: int = 1280
EXPORT_H: int = 960
FPS: int = 30

# ---------------------------------------------------------------------------
# Math & Geometry Helpers
# ---------------------------------------------------------------------------


def _smoothstep(e0: float, e1: float, x: float) -> float:
    if e1 <= e0:
        return 1.0 if x >= e1 else 0.0
    t = max(0.0, min(1.0, (x - e0) / (e1 - e0)))
    return t * t * (3.0 - 2.0 * t)


def _lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


def _clamp01(x: float) -> float:
    return max(0.0, min(1.0, float(x)))


def _unit(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return (v / n).astype(np.float32) if n > 1e-8 else v.astype(np.float32)


def _look_at_basis(
    cam_pos: np.ndarray, target: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return right, up, forward orthonormal camera basis vectors."""
    fwd = _unit(target - cam_pos)
    world_up = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    right = _unit(np.cross(fwd, world_up))
    if float(np.linalg.norm(right)) < 1e-5:
        right = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    up = _unit(np.cross(right, fwd))
    return right, up, fwd


# ---------------------------------------------------------------------------
# Multi-Rate (1x/2x) Audio Feature Extraction & Stem Readers
# ---------------------------------------------------------------------------


@dataclass
class SerraAudioData:  # pylint: disable=too-many-instance-attributes
    """Precomputed 1x/2x beat phases, bar timeline, and stem RMS/flux envelopes."""

    duration_sec: float
    total_frames: int
    fps: int
    bpm: float
    total_bars: int
    beat_1x: np.ndarray           # (F,) continuous 1x beat phase
    beat_2x: np.ndarray           # (F,) continuous 2x double-time phase
    bar_float: np.ndarray         # (F,) continuous 0-based bar index [0..78]
    bass_rms: np.ndarray          # (F,) [0..1] combined sub + neuro bass RMS (1x heave)
    neuro_rms: np.ndarray         # (F,) [0..1] neuro_bass snarl envelope
    drums_rms: np.ndarray         # (F,) [0..1] drums punch envelope
    c7_flux: np.ndarray           # (F,) [0..1] C7 piano hammer transient flux (2x flash)
    horn_open_rms: np.ndarray     # (F,) [0..1] open French horn swell envelope
    horn_stopped_flux: np.ndarray # (F,) [0..1] stopped horn stab transient flux (2x rim)
    high_flux: np.ndarray         # (F,) [0..1] combined 2x high-band transient flux
    loaded_stems: tuple[str, ...] = ()
    section_bounds: tuple[tuple[str, float, float], ...] = ()


def _compute_rms_and_flux(
    mono: np.ndarray | None,
    total_frames: int,
    hop: int,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Compute normalized (rms, positive_flux) arrays at video frame rate."""
    if mono is None or mono.shape[0] == 0:
        return None
    rms = np.zeros(total_frames, dtype=np.float32)
    flux = np.zeros(total_frames, dtype=np.float32)
    n_samples = mono.shape[0]
    prev = 0.0
    for f in range(total_frames):
        s0 = f * hop
        s1 = min(n_samples, s0 + hop)
        if s1 > s0:
            seg = mono[s0:s1]
            val = float(np.sqrt(np.mean(seg * seg)))
            rms[f] = val
            flux[f] = max(0.0, val - prev)
            prev = val
    p_rms = float(np.percentile(rms, 98)) if rms.size > 0 else 1.0
    p_flx = float(np.percentile(flux, 98)) if flux.size > 0 else 1.0
    rms = np.clip(rms / max(1e-5, p_rms), 0.0, 1.0).astype(np.float32)
    flux = np.clip(flux / max(1e-5, p_flx), 0.0, 1.0).astype(np.float32)
    return rms, flux


def extract_serra_audio_data(  # pylint: disable=too-many-arguments,too-many-locals
    master_mono: np.ndarray,
    sample_rate: int,
    arrangement_map: dict,
    *,
    fps: int = FPS,
    stems_mono: dict[str, np.ndarray] | None = None,
) -> SerraAudioData:
    """Extract multi-rate 1x/2x beat phases and stem-aware envelopes."""
    duration_sec = max(
        0.5,
        float(
            arrangement_map.get("duration_seconds")
            or (master_mono.shape[0] / float(sample_rate))
        ),
    )
    total_frames = max(1, int(round(duration_sec * float(fps))))
    hop = max(1, int(round(float(sample_rate) / float(fps))))
    bpm = float(arrangement_map.get("bpm", 136.0))
    total_bars = int(arrangement_map.get("total_bars", 78))

    t_frames = np.arange(total_frames, dtype=np.float32) / float(fps)
    spb_bar = float(arrangement_map.get("samples_per_bar", 77820)) / float(sample_rate)
    bar_float = (t_frames / max(1e-4, spb_bar)).astype(np.float32)
    beat_1x = (bar_float * 4.0).astype(np.float32)
    beat_2x = (beat_1x * 2.0).astype(np.float32)

    m_pair = _compute_rms_and_flux(master_mono, total_frames, hop)
    master_rms = m_pair[0] if m_pair is not None else np.zeros(total_frames, dtype=np.float32)
    master_flux = m_pair[1] if m_pair is not None else np.zeros(total_frames, dtype=np.float32)

    stems_in = stems_mono or {}
    loaded: list[str] = []

    def _stem_env(name: str) -> tuple[np.ndarray, np.ndarray] | None:
        arr = stems_in.get(name)
        if arr is not None and arr.size > 0:
            res = _compute_rms_and_flux(arr, total_frames, hop)
            if res is not None:
                loaded.append(name)
                return res
        return None

    sub_p = _stem_env("sub_bass")
    neuro_p = _stem_env("neuro_bass")
    drums_p = _stem_env("drums")
    c7_p = _stem_env("c7_piano")
    h_open_p = _stem_env("horn_open")
    h_stop_p = _stem_env("horn_stopped")

    neuro_rms = neuro_p[0] if neuro_p is not None else master_rms * np.float32(0.75)
    sub_rms = sub_p[0] if sub_p is not None else master_rms * np.float32(0.80)
    bass_rms = np.clip(0.55 * sub_rms + 0.45 * neuro_rms, 0.0, 1.0).astype(np.float32)
    drums_rms = drums_p[0] if drums_p is not None else master_rms
    c7_flux = c7_p[1] if c7_p is not None else master_flux * np.float32(0.7)
    horn_open_rms = h_open_p[0] if h_open_p is not None else master_rms * np.float32(0.6)
    horn_stopped_flux = h_stop_p[1] if h_stop_p is not None else master_flux * np.float32(0.6)

    drums_flux = drums_p[1] if drums_p is not None else master_flux
    high_flux = np.clip(
        0.45 * drums_flux + 0.30 * c7_flux + 0.25 * horn_stopped_flux, 0.0, 1.0
    ).astype(np.float32)

    sec_bounds: list[tuple[str, float, float]] = []
    for sec in arrangement_map.get("sections", []):
        sec_bounds.append(
            (
                str(sec.get("name", "Section")),
                float(sec.get("start_bar", 1)) - 1.0,
                float(sec.get("end_bar", total_bars)),
            )
        )

    return SerraAudioData(
        duration_sec=duration_sec,
        total_frames=total_frames,
        fps=fps,
        bpm=bpm,
        total_bars=total_bars,
        beat_1x=beat_1x,
        beat_2x=beat_2x,
        bar_float=bar_float,
        bass_rms=bass_rms,
        neuro_rms=neuro_rms,
        drums_rms=drums_rms,
        c7_flux=c7_flux,
        horn_open_rms=horn_open_rms,
        horn_stopped_flux=horn_stopped_flux,
        high_flux=high_flux,
        loaded_stems=tuple(loaded),
        section_bounds=tuple(sec_bounds),
    )


def _load_track_audio_and_map(
    track_name: str, fps: int = FPS
) -> tuple[np.ndarray, SerraAudioData, dict]:
    """Load master.ogg, arrangement_map.json, and optional stems via audio_io."""
    master_path = track_master_ogg(track_name)
    map_path = track_map_path(track_name)
    amap = json.loads(map_path.read_text(encoding="utf-8")) if map_path.exists() else {}
    stereo_i16, master_mono, sr = load_audio_stereo_and_mono(master_path, sample_rate=SAMPLE_RATE)

    stems_mono: dict[str, np.ndarray] = {}
    for stem_name in ("sub_bass", "neuro_bass", "c7_piano", "horn_open", "horn_stopped", "drums"):
        sp = track_stem_ogg(track_name, stem_name)
        if sp.exists():
            _, s_mono, _ = load_audio_stereo_and_mono(sp, sample_rate=SAMPLE_RATE)
            stems_mono[stem_name] = s_mono

    audio = extract_serra_audio_data(
        master_mono, sr, amap, fps=fps, stems_mono=stems_mono
    )
    return stereo_i16, audio, amap


# ---------------------------------------------------------------------------
# Procedural 3D Cloud-Forest Gorge & Waterfall Mesh Builder
# ---------------------------------------------------------------------------


@dataclass
class GorgeSceneMesh:  # pylint: disable=too-many-instance-attributes
    """Static + animated 3D triangle mesh for the cloud-forest gorge & waterfall."""

    verts: np.ndarray       # (V, 3) float32
    faces: np.ndarray       # (F, 3) int32
    colors: np.ndarray      # (F, 3) float32 [0..255]
    kind: np.ndarray        # (F,) int8: 0=rock, 1=moss/canopy, 2=water_basin, 3=waterfall
    water_v_idx: np.ndarray # indices of basin water vertices for 1x ripple heave
    fall_v_idx: np.ndarray  # indices of waterfall ribbon vertices for animated flow
    fall_v_u: np.ndarray    # normalized height [0..1] along waterfall for flow wave


def _gorge_wall_height(x: float, z: float) -> float:
    """Procedural heightfield for the steep V/U cloud-forest gorge walls & headwall."""
    ax = abs(x)
    # Canyon floor channel widens gently near the basin (z in [6..22])
    basin_w = 4.6 + 2.4 * math.exp(-((z - 15.0) / 8.0) ** 2)
    wall_t = max(0.0, (ax - basin_w) / 14.0)
    cliff = 18.5 * (wall_t ** 1.32)
    # Terraced basalt ledges + rocky crags
    ridge = (
        1.55 * math.sin(z * 0.24 + ax * 0.18)
        + 0.95 * math.cos(z * 0.43 - ax * 0.31)
        + 0.55 * math.sin(ax * 0.72 + z * 0.15)
    ) * min(1.0, wall_t * 2.2)

    # Headwall cliff rising sharply behind the waterfall at z > 22
    head_t = _smoothstep(21.0, 26.5, z)
    head_h = head_t * (15.2 + 2.4 * math.cos(x * 0.22) + 0.9 * math.sin(x * 0.65))
    # Carve a slight waterfall notch at center of the headwall
    notch = head_t * 1.45 * math.exp(-((x / 3.4) ** 2))

    return max(-0.45, cliff + ridge, head_h - notch)


def build_gorge_scene() -> GorgeSceneMesh:  # pylint: disable=too-many-locals,too-many-branches,too-many-statements
    """Construct welded gorge cliff ridges, canopy trees, reflective basin, and waterfall."""
    verts_list: list[list[float]] = []
    faces_list: list[tuple[int, int, int]] = []
    colors_list: list[tuple[float, float, float]] = []
    kinds_list: list[int] = []

    def _add_tri(
        a: int, b: int, c: int, col: tuple[float, float, float], kind: int
    ) -> None:
        faces_list.append((a, b, c))
        colors_list.append(col)
        kinds_list.append(kind)

    # 1. Welded Gorge Terrain Grid (left cliff, canyon floor, right cliff, headwall)
    nx, nz = 27, 26
    xs = np.linspace(-22.0, 22.0, nx)
    zs = np.linspace(-8.0, 30.0, nz)
    grid_idx = np.zeros((nz, nx), dtype=np.int32)

    for iz, z_val in enumerate(zs):
        for ix, x_val in enumerate(xs):
            y_val = _gorge_wall_height(float(x_val), float(z_val))
            # Push canyon riverbed slightly below y=0.0 basin water plane to prevent z-fighting
            if y_val < 0.25 and abs(float(x_val)) < 7.2 and float(z_val) < 23.0:
                y_val = -0.35
            grid_idx[iz, ix] = len(verts_list)
            verts_list.append([float(x_val), float(y_val), float(z_val)])

    for iz in range(nz - 1):
        for ix in range(nx - 1):
            v00 = int(grid_idx[iz, ix])
            v10 = int(grid_idx[iz, ix + 1])
            v01 = int(grid_idx[iz + 1, ix])
            v11 = int(grid_idx[iz + 1, ix + 1])
            y_avg = 0.25 * (
                verts_list[v00][1] + verts_list[v10][1] + verts_list[v01][1] + verts_list[v11][1]
            )
            slope_x = abs(verts_list[v10][1] - verts_list[v00][1])
            # Steep faces = wet dark basalt rock; flatter upper ledges = lush dark moss
            if y_avg > 1.8 and slope_x < 1.35:
                col = (28.0 + (iz % 3) * 4.0, 62.0 + (ix % 4) * 5.0, 42.0)
                k_id = 1
            else:
                col = (36.0 + (iz % 3) * 5.0, 44.0 + (ix % 3) * 4.0, 48.0 + (iz % 2) * 4.0)
                k_id = 0
            _add_tri(v00, v01, v11, col, k_id)
            _add_tri(v00, v11, v10, col, k_id)

    # 2. Cloud-Forest Canopy Clusters seated slightly below rim terrain (y_ground - 0.18)
    rng = np.random.default_rng(4207)
    for _ in range(38):
        side = -1.0 if rng.random() < 0.5 else 1.0
        tx = side * float(rng.uniform(7.2, 18.5))
        tz = float(rng.uniform(-4.0, 26.5))
        ty = _gorge_wall_height(tx, tz) - 0.18
        if ty < 2.2:
            continue
        rad = float(rng.uniform(1.4, 2.7))
        ht = float(rng.uniform(2.2, 4.2))
        base_v = len(verts_list)
        # 5-sided low-poly cloud-forest canopy crown
        verts_list.append([tx, ty + ht, tz])  # apex
        for s_i in range(5):
            ang = s_i * (2.0 * math.pi / 5.0)
            verts_list.append([tx + rad * math.cos(ang), ty + 0.35, tz + rad * math.sin(ang)])
        col_c = (20.0 + float(rng.uniform(0, 10)), 58.0 + float(rng.uniform(0, 18)), 38.0)
        for s_i in range(5):
            v_a = base_v + 1 + s_i
            v_b = base_v + 1 + ((s_i + 1) % 5)
            _add_tri(base_v, v_a, v_b, col_c, 1)

    # 3. Reflective Basin Water Surface (y = 0.0, cleanly offset above -0.35 riverbed)
    wx_n, wz_n = 11, 14
    w_xs = np.linspace(-6.4, 6.4, wx_n)
    w_zs = np.linspace(-6.0, 22.8, wz_n)
    w_grid = np.zeros((wz_n, wx_n), dtype=np.int32)
    water_v_indices: list[int] = []
    for iz, z_val in enumerate(w_zs):
        for ix, x_val in enumerate(w_xs):
            idx_v = len(verts_list)
            w_grid[iz, ix] = idx_v
            water_v_indices.append(idx_v)
            verts_list.append([float(x_val), 0.0, float(z_val)])

    for iz in range(wz_n - 1):
        for ix in range(wx_n - 1):
            v00 = int(w_grid[iz, ix])
            v10 = int(w_grid[iz, ix + 1])
            v01 = int(w_grid[iz + 1, ix])
            v11 = int(w_grid[iz + 1, ix + 1])
            col_w = (26.0, 74.0 + (iz % 3) * 6.0, 92.0 + (ix % 2) * 8.0)
            _add_tri(v00, v01, v11, col_w, 2)
            _add_tri(v00, v11, v10, col_w, 2)

    # 4. Welded Cascading Waterfall Ribbon (y = 14.2 -> -0.15, z ≈ 22.4 -> 24.4)
    fx_n, fy_n = 7, 13
    f_grid = np.zeros((fy_n, fx_n), dtype=np.int32)
    fall_v_indices: list[int] = []
    fall_v_u: list[float] = []
    for iy in range(fy_n):
        u = iy / float(fy_n - 1)  # 0=crest top, 1=plunge pool bottom
        y_val = 14.2 * (1.0 - u) - 0.15 * u
        # Parabolic forward arc as water leaps off the cliff lip
        z_arc = 24.1 - 1.75 * math.sin(u * math.pi * 0.65) - 0.35 * u
        half_w = 2.45 + 0.55 * u
        for ix in range(fx_n):
            frac_x = (ix / float(fx_n - 1)) * 2.0 - 1.0
            x_val = frac_x * half_w
            # Slight concave curtain curvature
            z_cur = z_arc - 0.25 * (1.0 - frac_x * frac_x)
            idx_v = len(verts_list)
            f_grid[iy, ix] = idx_v
            fall_v_indices.append(idx_v)
            fall_v_u.append(u)
            verts_list.append([x_val, y_val, z_cur])

    for iy in range(fy_n - 1):
        u_mid = (iy + 0.5) / float(fy_n - 1)
        for ix in range(fx_n - 1):
            v00 = int(f_grid[iy, ix])
            v10 = int(f_grid[iy, ix + 1])
            v01 = int(f_grid[iy + 1, ix])
            v11 = int(f_grid[iy + 1, ix + 1])
            foam = 0.20 + 0.65 * (u_mid ** 1.4) + 0.15 * (1.0 - u_mid)
            col_f = (
                135.0 + 95.0 * foam,
                195.0 + 50.0 * foam,
                220.0 + 32.0 * foam,
            )
            _add_tri(v00, v10, v11, col_f, 3)
            _add_tri(v00, v11, v01, col_f, 3)

    return GorgeSceneMesh(
        verts=np.array(verts_list, dtype=np.float32),
        faces=np.array(faces_list, dtype=np.int32),
        colors=np.array(colors_list, dtype=np.float32),
        kind=np.array(kinds_list, dtype=np.int8),
        water_v_idx=np.array(water_v_indices, dtype=np.int32),
        fall_v_idx=np.array(fall_v_indices, dtype=np.int32),
        fall_v_u=np.array(fall_v_u, dtype=np.float32),
    )


# ---------------------------------------------------------------------------
# Camera Choreography (Synced to arrangement_map.json sections)
# ---------------------------------------------------------------------------


def camera_pose_for_bar(  # pylint: disable=too-many-locals
    bar_f: float,
    beat_1x: float,
    bass_rms: float,
) -> tuple[np.ndarray, np.ndarray, str]:
    """Compute (cam_pos, look_target, section_label) synced to Serra Breaker's 78 bars."""
    beat_pulse = 0.5 + 0.5 * math.sin(beat_1x * 2.0 * math.pi)

    # Intro (Bars 0-8): Slow glide through narrow mist-filled gorge looking up at falls
    if bar_f < 8.0:
        u = _clamp01(bar_f / 8.0)
        cam = np.array(
            [math.sin(u * 1.4) * 1.6, _lerp(3.2, 4.6, u), _lerp(-5.5, 4.0, u)],
            dtype=np.float32,
        )
        tgt = np.array([0.0, _lerp(9.2, 8.2, u), 23.0], dtype=np.float32)
        return cam, tgt, "Intro: Gorge Mist"

    # Build-Up (Bars 8-16): Smooth descent toward the basin rim
    if bar_f < 16.0:
        u = _clamp01((bar_f - 8.0) / 8.0)
        cam = np.array(
            [_lerp(1.5, -4.2, u), _lerp(4.6, 2.5, u), _lerp(4.0, 9.5, u)],
            dtype=np.float32,
        )
        tgt = np.array([0.0, _lerp(8.2, 5.8, u), 22.8], dtype=np.float32)
        return cam, tgt, "Build-Up: Gorge Descent"

    # Verse A (Bars 16-32): Low sweeping pan along canyon floor & basin edge w/ rhythmic zooms
    if bar_f < 32.0:
        u = _clamp01((bar_f - 16.0) / 16.0)
        zoom = (0.55 + 1.15 * bass_rms) * beat_pulse
        pan_x = 4.6 * math.sin(u * math.pi * 2.2 - 0.8)
        cam = np.array(
            [pan_x, 2.0 + 0.55 * math.sin(u * 6.0), 8.2 + 3.2 * math.cos(u * math.pi) + zoom],
            dtype=np.float32,
        )
        tgt = np.array([pan_x * 0.18, 5.2 + 0.6 * bass_rms, 22.8], dtype=np.float32)
        return cam, tgt, "Verse A: Basin Edge"

    # Breakdown (Bars 32-40): Nearly still, suspended camera hovering behind/above waterfall crest
    if bar_f < 40.0:
        u = _clamp01((bar_f - 32.0) / 8.0)
        cam = np.array(
            [0.8 * math.sin(u * 1.2), _lerp(15.2, 15.8, u), _lerp(24.6, 23.4, u)],
            dtype=np.float32,
        )
        tgt = np.array([0.0, _lerp(4.2, 5.5, u), _lerp(12.0, 8.0, u)], dtype=np.float32)
        return cam, tgt, "Breakdown: Waterfall Crest"

    # Full Reveal Drop (Bars 40-64) & Peak Variation (Bars 64-72): Sweeping pull-back & high orbit
    if bar_f < 72.0:
        u = _clamp01((bar_f - 40.0) / 32.0)
        reveal = _smoothstep(0.0, 0.22, u)
        orbit_ang = _lerp(-0.48, 0.56, u) + 0.14 * math.sin(u * math.pi * 3.0)
        radius = _lerp(15.0, 26.0, reveal) + 1.8 * math.sin(u * math.pi * 2.0)
        cx = radius * math.sin(orbit_ang) * 0.72
        cz = 22.5 - radius * math.cos(orbit_ang)
        cy = (
            _lerp(13.5, 11.4, reveal)
            + 2.4 * math.sin(u * math.pi * 1.5)
            + 0.45 * bass_rms * beat_pulse
        )
        cam = np.array([cx, cy, cz], dtype=np.float32)
        tgt = np.array([0.0, 6.4, 22.5], dtype=np.float32)
        label = "Peak Variation: High Orbit" if bar_f >= 64.0 else "Full Reveal: Gorge Panorama"
        return cam, tgt, label

    # Outro (Bars 72-78): Gentle ascent into the clouds as light fades
    u = _clamp01((bar_f - 72.0) / 6.0)
    cam = np.array(
        [_lerp(6.5, 2.0, u), _lerp(12.8, 22.5, u), _lerp(2.0, -3.5, u)],
        dtype=np.float32,
    )
    tgt = np.array([0.0, _lerp(6.8, 12.0, u), 22.5], dtype=np.float32)
    return cam, tgt, "Outro: Cloud Ascent"


# ---------------------------------------------------------------------------
# Procedural 3D Software Renderer
# ---------------------------------------------------------------------------


class SerraBreakerRenderer:  # pylint: disable=too-many-instance-attributes,too-few-public-methods
    """Pure Pygame + NumPy 3D renderer for the Cloud-Forest Gorge & Waterfall."""

    def __init__(
        self,
        pygame_mod,
        audio: SerraAudioData,
        width: int = NATIVE_W,
        height: int = NATIVE_H,
    ) -> None:
        self.pg = pygame_mod
        self.audio = audio
        self.w = int(width)
        self.h = int(height)
        self.surf = self.pg.Surface((self.w, self.h))
        self.overlay = self.pg.Surface((self.w, self.h), self.pg.SRCALPHA)
        self.mesh = build_gorge_scene()
        self.base_verts = self.mesh.verts.copy()
        self.last_section: str = "Intro: Gorge Mist"

        # Deterministic spray particles: [x, y, z, vx, vy, vz, life]
        rng = np.random.default_rng(13678)
        n_part = 96
        self.particles = np.zeros((n_part, 7), dtype=np.float32)
        self.particles[:, 0] = rng.uniform(-3.6, 3.6, n_part)
        self.particles[:, 1] = rng.uniform(0.1, 4.5, n_part)
        self.particles[:, 2] = rng.uniform(19.5, 23.8, n_part)
        self.particles[:, 3] = rng.uniform(-0.8, 0.8, n_part)
        self.particles[:, 4] = rng.uniform(1.0, 3.2, n_part)
        self.particles[:, 5] = rng.uniform(-1.4, -0.2, n_part)
        self.particles[:, 6] = rng.uniform(0.0, 1.0, n_part)
        self._rng = rng

        # Precompute sky gradient base colors
        self._sky_rows = np.linspace(0.0, 1.0, self.h, dtype=np.float32)

    def _draw_sky_backdrop(  # pylint: disable=too-many-locals
        self, sun_power: float, outro_fade: float
    ) -> None:
        """Render atmospheric cloud-forest sky gradient directly onto self.surf."""
        top_r = _lerp(14.0, 34.0, sun_power) * outro_fade
        top_g = _lerp(28.0, 66.0, sun_power) * outro_fade
        top_b = _lerp(36.0, 78.0, sun_power) * outro_fade

        hor_r = _lerp(42.0, 148.0, sun_power) * outro_fade
        hor_g = _lerp(72.0, 162.0, sun_power) * outro_fade
        hor_b = _lerp(74.0, 128.0, sun_power) * outro_fade

        # Fill banded vertical gradient (fast & crisp)
        bands = 36
        bh = max(1, self.h // bands)
        for i in range(bands):
            u = i / float(bands - 1)
            r = int(np.clip(_lerp(top_r, hor_r, u), 0, 255))
            g = int(np.clip(_lerp(top_g, hor_g, u), 0, 255))
            b = int(np.clip(_lerp(top_b, hor_b, u), 0, 255))
            y0 = i * bh
            h_cur = self.h - y0 if i == bands - 1 else bh
            self.surf.fill((r, g, b), (0, y0, self.w, h_cur))

    def _animate_vertices(self, t_sec: float, beat_1x: float, bass_rms: float) -> np.ndarray:
        """Animate water surface heave (1x + bass RMS) and waterfall ribbon flow."""
        verts = self.base_verts.copy()

        # 1x beat phase + bass RMS water surface ripples
        w_idx = self.mesh.water_v_idx
        wx = verts[w_idx, 0]
        wz = verts[w_idx, 2]
        amp = 0.08 + 0.24 * bass_rms
        phase = beat_1x * math.pi * 2.0
        verts[w_idx, 1] = amp * (
            np.sin(wz * 0.75 - phase) * 0.65 + np.cos(wx * 0.95 + phase * 0.5) * 0.35
        )

        # Animated cascading waterfall ribbon wave
        f_idx = self.mesh.fall_v_idx
        f_u = self.mesh.fall_v_u
        fx = verts[f_idx, 0]
        flow_wave = np.sin(f_u * 14.0 - t_sec * 11.0 + fx * 1.4)
        verts[f_idx, 2] += (0.14 + 0.16 * bass_rms) * flow_wave
        return verts

    def _update_particles(self, dt: float, high_flux: float, beat_2x: float) -> None:
        """Step waterfall spray particles accelerating on 2x phase + high-band transient flux."""
        speed_mult = 1.0 + 1.65 * high_flux + 0.45 * (0.5 + 0.5 * math.sin(beat_2x * math.pi * 2.0))
        self.particles[:, 0] += self.particles[:, 3] * dt * speed_mult
        self.particles[:, 1] += self.particles[:, 4] * dt * speed_mult
        self.particles[:, 2] += self.particles[:, 5] * dt * speed_mult
        self.particles[:, 4] -= 2.2 * dt  # gentle gravity
        self.particles[:, 6] -= dt * (0.42 + 0.55 * high_flux)

        dead = self.particles[:, 6] <= 0.0
        n_dead = int(np.sum(dead))
        if n_dead > 0:
            self.particles[dead, 0] = self._rng.uniform(-3.4, 3.4, n_dead)
            self.particles[dead, 1] = self._rng.uniform(0.05, 1.2, n_dead)
            self.particles[dead, 2] = self._rng.uniform(21.2, 23.6, n_dead)
            self.particles[dead, 3] = self._rng.uniform(-1.1, 1.1, n_dead)
            self.particles[dead, 4] = self._rng.uniform(1.8, 4.4 + 2.0 * high_flux, n_dead)
            self.particles[dead, 5] = self._rng.uniform(-2.0, -0.3, n_dead)
            self.particles[dead, 6] = self._rng.uniform(0.55, 1.0, n_dead)

    def render_frame(self, frame_idx: int) -> object:  # pylint: disable=too-many-locals,too-many-statements
        """Render a single 3D frame at native resolution and return the Pygame Surface."""
        f = max(0, min(self.audio.total_frames - 1, int(frame_idx)))
        t_sec = f / float(self.audio.fps)
        dt = 1.0 / float(self.audio.fps)

        bar_f = float(self.audio.bar_float[f])
        beat_1x = float(self.audio.beat_1x[f])
        beat_2x = float(self.audio.beat_2x[f])
        bass_rms = float(self.audio.bass_rms[f])
        c7_flux = float(self.audio.c7_flux[f])
        horn_open = float(self.audio.horn_open_rms[f])
        horn_stop = float(self.audio.horn_stopped_flux[f])
        high_flux = float(self.audio.high_flux[f])

        # Section-aware lighting & mist atmosphere
        drop_reveal = _smoothstep(39.5, 42.0, bar_f) * (1.0 - _smoothstep(71.5, 77.5, bar_f))
        breakdown_mist = _smoothstep(31.5, 34.0, bar_f) * (1.0 - _smoothstep(39.5, 41.2, bar_f))
        intro_mist = 1.0 - _smoothstep(6.0, 12.0, bar_f)
        outro_fade = 1.0 - 0.72 * _smoothstep(72.5, 78.0, bar_f)

        sun_power = _clamp01(0.18 + 0.68 * drop_reveal + 0.20 * horn_open + 0.14 * bass_rms)
        fog_density = _clamp01(
            0.32 + 0.34 * intro_mist + 0.40 * breakdown_mist - 0.14 * drop_reveal + 0.08 * bass_rms
        )
        rim_flash = _clamp01(0.55 * horn_stop + 0.45 * c7_flux) * (
            0.65 + 0.35 * math.sin(beat_2x * math.pi * 2.0)
        )

        self._draw_sky_backdrop(sun_power, outro_fade)

        cam_pos, look_tgt, sec_label = camera_pose_for_bar(bar_f, beat_1x, bass_rms)
        self.last_section = sec_label
        right, up, fwd = _look_at_basis(cam_pos, look_tgt)

        verts = self._animate_vertices(t_sec, beat_1x, bass_rms)

        # Transform vertices to camera space (vectorized NumPy)
        rel = verts - cam_pos[np.newaxis, :]
        cx = rel @ right
        cy = rel @ up
        cz = rel @ fwd

        faces = self.mesh.faces
        z0 = cz[faces[:, 0]]
        z1 = cz[faces[:, 1]]
        z2 = cz[faces[:, 2]]
        valid = (z0 > 0.35) & (z1 > 0.35) & (z2 > 0.35)

        if np.any(valid):
            v_idx = np.nonzero(valid)[0]
            f_vis = faces[v_idx]
            z_avg = (z0[v_idx] + z1[v_idx] + z2[v_idx]) / 3.0

            # Painter's algorithm sort (far to near)
            order = np.argsort(-z_avg)
            v_idx = v_idx[order]
            f_vis = f_vis[order]
            z_avg = z_avg[order]

            # Perspective projection
            fov_scale = float(self.w) * 0.72
            hw, hh = self.w * 0.5, self.h * 0.5
            inv_z = 1.0 / np.maximum(cz, 0.25)
            sx = hw + cx * inv_z * fov_scale
            sy = hh - cy * inv_z * fov_scale

            # Flat face normals & directional + warm rim lighting
            p0 = verts[f_vis[:, 0]]
            p1 = verts[f_vis[:, 1]]
            p2 = verts[f_vis[:, 2]]
            normals = np.cross(p1 - p0, p2 - p0)
            n_len = np.linalg.norm(normals, axis=1, keepdims=True)
            normals = normals / np.maximum(n_len, 1e-6)

            sun_dir = _unit(np.array([0.45, 0.78, -0.42], dtype=np.float32))
            ndotl = np.abs(normals @ sun_dir)

            base_col = self.mesh.colors[v_idx]
            f_kind = self.mesh.kind[v_idx]

            # Depth fog color blends with sunlit mist
            fog_r = _lerp(34.0, 122.0, sun_power) * outro_fade
            fog_g = _lerp(56.0, 144.0, sun_power) * outro_fade
            fog_b = _lerp(62.0, 126.0, sun_power) * outro_fade
            fog_col = np.array([fog_r, fog_g, fog_b], dtype=np.float32)

            fog_t = np.clip((z_avg - 5.0) / max(12.0, 44.0 - 18.0 * fog_density), 0.0, 0.88)

            lit_scale = (0.36 + 0.78 * ndotl * (0.65 + 0.50 * sun_power)) * outro_fade
            col_lit = base_col * lit_scale[:, np.newaxis]

            # Warm golden-amber rim flash on cliff rocks during stopped-horn stabs & C7 transients
            rock_mask = (f_kind == 0) | (f_kind == 1)
            if rim_flash > 0.02:
                rim_boost = (rim_flash * (0.35 + 0.65 * ndotl))[:, np.newaxis]
                rim_rgb = np.array([255.0, 168.0, 82.0], dtype=np.float32) * rim_boost * 0.42
                col_lit = np.where(rock_mask[:, np.newaxis], col_lit + rim_rgb, col_lit)

            # Waterfall & basin glow brighten with sun_power and bass pulse
            water_mask = f_kind == 2
            fall_mask = f_kind == 3
            water_glow = np.array([22.0, 46.0, 42.0], dtype=np.float32) * (
                sun_power * 0.75 + bass_rms * 0.35
            )
            col_lit = np.where(water_mask[:, np.newaxis], col_lit + water_glow, col_lit)
            col_lit = np.where(
                fall_mask[:, np.newaxis],
                col_lit * (0.95 + 0.35 * sun_power + 0.25 * high_flux),
                col_lit,
            )

            col_final = (
                col_lit * (1.0 - fog_t[:, np.newaxis])
                + fog_col[np.newaxis, :] * fog_t[:, np.newaxis]
            )
            col_u8 = np.clip(col_final, 0, 255).astype(np.int32)

            draw_poly = self.pg.draw.polygon
            surf = self.surf
            f0_s = f_vis[:, 0]
            f1_s = f_vis[:, 1]
            f2_s = f_vis[:, 2]
            for i in range(f_vis.shape[0]):
                i0, i1, i2 = int(f0_s[i]), int(f1_s[i]), int(f2_s[i])
                pts = (
                    (int(sx[i0]), int(sy[i0])),
                    (int(sx[i1]), int(sy[i1])),
                    (int(sx[i2]), int(sy[i2])),
                )
                draw_poly(surf, (int(col_u8[i, 0]), int(col_u8[i, 1]), int(col_u8[i, 2])), pts)

        # Translucent overlay: volumetric canopy light shafts, drifting mist bands & spray particles
        self.overlay.fill((0, 0, 0, 0))

        # 1. Volumetric-style diagonal canopy light shafts (ignite on Full Reveal Drop)
        shaft_alpha = int(np.clip((18.0 + 78.0 * sun_power + 26.0 * bass_rms) * outro_fade, 0, 120))
        if shaft_alpha > 4:
            for s_i in range(4):
                x_top = int(self.w * (0.18 + 0.20 * s_i) + 18.0 * math.sin(t_sec * 0.35 + s_i))
                w_top = int(self.w * (0.06 + 0.02 * (s_i % 2)))
                x_bot = x_top - int(self.w * 0.22)
                w_bot = int(w_top * 2.4)
                poly = (
                    (x_top, 0),
                    (x_top + w_top, 0),
                    (x_bot + w_bot, self.h),
                    (x_bot, self.h),
                )
                a_i = max(4, int(shaft_alpha * (0.75 if s_i % 2 else 1.0)))
                self.pg.draw.polygon(self.overlay, (245, 232, 178, a_i), poly)

        # 2. Drifting translucent mist bands breathing with 1x beat + bass RMS
        mist_alpha = int(
            np.clip((26.0 + 72.0 * fog_density + 18.0 * bass_rms) * outro_fade, 8, 125)
        )
        for m_i in range(4):
            y_base = int(self.h * (0.48 + 0.12 * m_i) + 8.0 * math.sin(beat_1x * math.pi + m_i))
            drift = int(42.0 * math.sin(t_sec * (0.28 + 0.08 * m_i) + m_i * 1.7))
            band_h = int(self.h * 0.14)
            rect = self.pg.Rect(drift - 60, y_base, self.w + 120, band_h)
            col_m = (176, 206, 204, mist_alpha // (1 + m_i // 2))
            self.pg.draw.ellipse(self.overlay, col_m, rect)

        # 3. Waterfall spray particles (2x phase + high-band transient flux)
        self._update_particles(dt, high_flux, beat_2x)
        p_rel = self.particles[:, :3] - cam_pos[np.newaxis, :]
        px = p_rel @ right
        py = p_rel @ up
        pz = p_rel @ fwd
        fov_scale = float(self.w) * 0.72
        hw, hh = self.w * 0.5, self.h * 0.5
        for p_i in range(self.particles.shape[0]):
            z_p = float(pz[p_i])
            if z_p <= 0.5:
                continue
            u_x = int(hw + (float(px[p_i]) / z_p) * fov_scale)
            u_y = int(hh - (float(py[p_i]) / z_p) * fov_scale)
            if 0 <= u_x < self.w and 0 <= u_y < self.h:
                rad = max(1, int(round((14.0 + 10.0 * high_flux) / z_p)))
                raw_a = self.particles[p_i, 6] * (120.0 + 95.0 * high_flux) * outro_fade
                alpha_p = int(np.clip(raw_a, 0, 220))
                self.pg.draw.circle(self.overlay, (226, 244, 250, alpha_p), (u_x, u_y), rad)

        self.surf.blit(self.overlay, (0, 0))
        return self.surf


# ---------------------------------------------------------------------------
# Live Preview & Headless MP4 Export Entrypoints
# ---------------------------------------------------------------------------


def run_visualizer(track_name: str = TRACK_ID) -> int:  # pylint: disable=too-many-locals
    """Launch 960x720 @ 60 FPS live interactive 3D preview synced to master.ogg."""
    import pygame  # pylint: disable=import-outside-toplevel

    stereo_i16, audio, _ = _load_track_audio_and_map(track_name, fps=PREVIEW_FPS)
    pygame.mixer.pre_init(SAMPLE_RATE, -16, 2, 1024)
    pygame.init()
    screen = pygame.display.set_mode((PREVIEW_W, PREVIEW_H))
    pygame.display.set_caption(f"Serra Breaker 3D — {track_name}")
    clock = pygame.time.Clock()
    renderer = SerraBreakerRenderer(pygame, audio, width=NATIVE_W, height=NATIVE_H)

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
    renderer = SerraBreakerRenderer(pygame, audio, width=NATIVE_W, height=NATIVE_H)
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
        "-crf", "16",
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
            if (f_idx + 1) % (FPS * 10) == 0 or f_idx + 1 == total_frames:
                print(f"  Frame {f_idx + 1}/{total_frames} ({renderer.last_section})")
        proc.stdin.close()
        ret = proc.wait()

    pygame.quit()
    if ret == 0:
        print(f"Wrote MP4 video: {out_file}")
    return int(ret)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Serra Breaker 3D Cloud-Forest Gorge Visualizer")
    parser.add_argument("--track", default=TRACK_ID, help="Track name (default: serra_breaker)")
    parser.add_argument("--export-video", action="store_true", help="Export 1280x960 @ 30 FPS MP4")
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
