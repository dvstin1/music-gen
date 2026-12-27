#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright 2026 Dustin Massop
"""3D Cloud-Forest Gorge & Waterfall visualizer & MP4 exporter for Serra Breaker (136 BPM).

Pure Python / Pygame + NumPy perspective 3D software renderer (zero external GPU/OpenGL
dependencies) featuring:
- Zero camera shake / smooth spline-eased choreography synced to arrangement_map.json
- Near-plane triangle clipping (zero missing/culled floor or cliff holes)
- Dark recessed basalt cliff ledges tightly flanking a multi-layer waterfall architecture:
    1. Base layer & smooth curving central crest: convex rounded laminar central sweep
       in deep turquoise-to-cyan transitioning into the vertical curtain & basin
    2. Top crest bubbling 3D white water: tumbling multi-faceted white/pale-cyan low-poly
       clusters churning over left/right cliff-edge lips & cascading down the outer flanks
    3. Flow layer: overlapping translucent scrolling longitudinal cyan & foam ribbons
    4. Splash layer: soft radial-feathered billowy foam puffs, splash pyramids & mist
    5. Music-reactive 3D drops & splash cubes: transient-driven electric white-cyan /
       light-blue particle color flashes morphing smoothly to deep aquatic blue/teal
       (strictly contained to water particles; landscape, sky & screen illumination stay stable)
- Continuous depth-sorted reflective basin water, soft vertical/plume mist, and
  multi-layered feathered canopy sun rays.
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
Z_NEAR: float = 0.45

# ---------------------------------------------------------------------------
# Math, Spline & Projection Helpers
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


def _catmull_rom(
    p0: np.ndarray, p1: np.ndarray, p2: np.ndarray, p3: np.ndarray, u: float
) -> np.ndarray:
    """Evaluate C1-continuous Catmull-Rom spline segment between p1 and p2 at u in [0, 1]."""
    u2 = u * u
    u3 = u2 * u
    return (
        0.5
        * (
            (2.0 * p1)
            + (-p0 + p2) * u
            + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * u2
            + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * u3
        )
    ).astype(np.float32)


def _clip_tri_near(
    v0: np.ndarray, v1: np.ndarray, v2: np.ndarray, z_near: float = Z_NEAR
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Clip a camera-space triangle against z >= z_near, returning 0, 1, or 2 triangles."""
    pts = (v0, v1, v2)
    inside = [p for p in pts if float(p[2]) >= z_near]
    outside = [p for p in pts if float(p[2]) < z_near]
    n_in = len(inside)
    if n_in == 0:
        return []
    if n_in == 3:
        return [(v0, v1, v2)]

    def _interp(pa: np.ndarray, pb: np.ndarray) -> np.ndarray:
        denom = float(pb[2] - pa[2])
        t = (z_near - float(pa[2])) / denom if abs(denom) > 1e-7 else 0.0
        return (pa + (pb - pa) * float(t)).astype(np.float32)

    if n_in == 1:
        a = inside[0]
        b = _interp(a, outside[0])
        c = _interp(a, outside[1])
        return [(a, b, c)]

    # n_in == 2
    a, b = inside[0], inside[1]
    out_p = outside[0]
    a_c = _interp(a, out_p)
    b_c = _interp(b, out_p)
    return [(a, b, b_c), (a, b_c, a_c)]


def _waterfall_surface_z(u_y: float, frac_x: float) -> float:
    """Analytical curved Z profile placed cleanly forward of the recessed basalt notch."""
    z_arc = 22.45 - 1.55 * math.sin(min(1.0, max(0.0, u_y)) * math.pi * 0.62) - 0.30 * u_y
    return z_arc - 0.22 * (1.0 - frac_x * frac_x)


def _waterfall_half_width(u_y: float) -> float:
    """Organic width taper: narrower near the crest, widening ~32% toward the splash zone."""
    u = max(0.0, min(1.0, float(u_y)))
    return 1.98 + 0.72 * (u ** 1.15)


def _waterfall_edge_jitter(u_y: float, side: float) -> float:
    """Subtle vertical low-poly edge displacement so waterfall borders aren't straight lines."""
    u = max(0.0, min(1.0, float(u_y)))
    return (
        0.16 * math.sin(u * 13.5 + side * 1.4)
        + 0.09 * math.cos(u * 23.0 - side * 2.1)
    ) * (0.35 + 0.65 * u)


def _waterfall_crest_y(frac_x: float) -> float:
    """Gently flattened natural waterfall shelf with a soft central dip and smooth shoulders."""
    ax = abs(float(frac_x))
    shoulder_t = _smoothstep(0.28, 0.76, ax)
    base_y = 13.94 + 0.28 * shoulder_t
    asym = 0.05 if frac_x < 0.0 else -0.02
    ripple = 0.08 * math.cos((ax - 0.72) * 4.5) * shoulder_t
    return base_y + asym * shoulder_t + ripple


def _waterfall_crest_bend(s: float, frac_x: float) -> tuple[float, float]:
    """Smooth convex quarter-ellipse bend (dy, dz) over the rocky precipice shelf.

    s=0.0 sits back on the horizontal laminar shelf; s=1.0 meets the vertical curtain
    tangentially at u=0.0. The wide central plateau sweeps in a gentle convex arc
    transitioning smoothly into the slightly higher foamy side shoulders.
    """
    s_c = max(0.0, min(1.0, float(s)))
    ax = abs(float(frac_x))
    central_w = max(0.0, 1.0 - (ax / 0.76) ** 2)
    r_y = 0.38 + 0.22 * central_w
    r_z = 0.85 + 0.90 * central_w
    ang = s_c * (math.pi * 0.5)
    dy = r_y * math.cos(ang)
    dz = r_z * (1.0 - math.sin(ang))
    return dy, dz


def compute_particle_flash_envelope(  # pylint: disable=too-many-locals
    drums_rms: np.ndarray,
    bass_rms: np.ndarray,
    high_flux: np.ndarray,
    beat_1x: np.ndarray,
    fps: int = FPS,
) -> np.ndarray:
    """Fast-attack, smooth-decay [0..1] flash envelope restricted strictly to water particles.

    Snaps upward on beats and heavy drum/bass/high transients, then decays smoothly
    (~0.20s time constant) toward 0.0 during quiet passages.
    """
    n = int(drums_rms.shape[0])
    if n == 0:
        return np.zeros(0, dtype=np.float32)
    out = np.zeros(n, dtype=np.float32)
    dt = 1.0 / max(1.0, float(fps))
    decay = math.exp(-dt / 0.20)
    cur = 0.0
    prev_d = float(drums_rms[0])
    prev_b = float(bass_rms[0])
    for i in range(n):
        d_val = float(drums_rms[i])
        b_val = float(bass_rms[i])
        h_val = float(high_flux[i])
        d_delta = max(0.0, d_val - prev_d) if i > 0 else d_val
        b_delta = max(0.0, b_val - prev_b) if i > 0 else b_val
        prev_d, prev_b = d_val, b_val

        beat_frac = float(beat_1x[i]) % 1.0
        on_beat = math.exp(-((beat_frac / 0.14) ** 2))
        transient_hit = max(
            h_val * 1.15,
            d_delta * 3.8,
            b_delta * 3.4,
            on_beat * (0.72 * d_val + 0.48 * b_val),
        )
        sustain_floor = 0.26 * d_val + 0.18 * b_val
        target = _clamp01(max(transient_hit, sustain_floor))
        cur = max(cur * decay, target)
        out[i] = cur
    return out


def particle_flash_color(
    flash: float,
    variant: float = 0.0,
    outro_fade: float = 1.0,
) -> tuple[int, int, int]:
    """Morph water-particle RGB from deep aquatic blue/teal (quiet) to electric white-cyan/blue.

    variant in [0.0, 1.0] blends between electric white-cyan (0.0) and light bright blue (1.0)
    at peak flash, and between dark aquatic teal and deep gorge blue when decayed.
    """
    k = _clamp01(flash) ** 0.78
    v = _clamp01(variant)
    # Quiet / decayed: dark blended aquatic blue/teal receding into gorge shading
    quiet_r = _lerp(28.0, 18.0, v)
    quiet_g = _lerp(82.0, 58.0, v)
    quiet_b = _lerp(106.0, 84.0, v)
    # Peak hit: brilliant electric white-cyan -> light bright blue
    peak_r = _lerp(242.0, 134.0, v)
    peak_g = _lerp(254.0, 226.0, v)
    peak_b = 255.0

    fade = _clamp01(outro_fade)
    r = int(np.clip(_lerp(quiet_r, peak_r, k) * fade, 0, 255))
    g = int(np.clip(_lerp(quiet_g, peak_g, k) * fade, 0, 255))
    b = int(np.clip(_lerp(quiet_b, peak_b, k) * fade, 0, 255))
    return (r, g, b)


def target_splash_cube_count(  # pylint: disable=too-many-arguments,too-many-positional-arguments
    drums_rms: float,
    bass_rms: float,
    high_flux: float,
    flash: float,
    min_cubes: int = 18,
    max_cubes: int = 140,
) -> int:
    """Scale active erupting splash cube count directly with audio RMS and transient hits."""
    drive = _clamp01(
        0.38 * float(drums_rms)
        + 0.22 * float(bass_rms)
        + 0.45 * float(high_flux)
        + 0.25 * float(flash)
    )
    return int(round(_lerp(float(min_cubes), float(max_cubes), drive)))


def _in_basin_cove(ix: int, iz: int, nx_cells: int, nz_cells: int) -> bool:
    """Tetris-style irregular corner/edge mask so the basin water reads as a mountain cove."""
    x_n = ((ix + 0.5) / float(nx_cells)) * 2.0 - 1.0
    z_n = (iz + 0.5) / float(nz_cells)
    ax = abs(x_n)

    if z_n < 0.22 and ax > (0.48 + z_n * 1.4):
        return False
    if z_n > 0.84 and ax > (0.62 + (1.0 - z_n) * 1.8):
        return False
    max_x = 0.88 - 0.14 * math.sin(z_n * 9.5 + (0.6 if x_n > 0 else -0.4))
    if z_n < 0.10 and ax > 0.52:
        return False
    return ax <= max_x


def _smooth_envelope(arr: np.ndarray, alpha: float = 0.06) -> np.ndarray:
    """Apply slow low-pass EMA (< 1.5 Hz at 30 FPS) for strictly photosensitive-safe motion."""
    if arr.size == 0:
        return arr.astype(np.float32)
    out = np.empty_like(arr, dtype=np.float32)
    cur = float(arr[0])
    a = float(np.clip(alpha, 0.005, 0.25))
    for i in range(arr.size):
        cur = cur + a * (float(arr[i]) - cur)
        out[i] = cur
    return out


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
    beat_1x: np.ndarray
    beat_2x: np.ndarray
    bar_float: np.ndarray
    bass_rms: np.ndarray
    neuro_rms: np.ndarray
    drums_rms: np.ndarray
    c7_flux: np.ndarray
    horn_open_rms: np.ndarray
    horn_stopped_flux: np.ndarray
    high_flux: np.ndarray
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
# Procedural 3D Cloud-Forest Gorge, Basalt Notch & Layer-1 Waterfall Mesh
# ---------------------------------------------------------------------------


@dataclass
class GorgeSceneMesh:  # pylint: disable=too-many-instance-attributes
    """Welded 3D mesh for gorge cliffs, basalt waterfall notch, basin water & Layer-1 falls."""

    verts: np.ndarray       # (V, 3) float32
    faces: np.ndarray       # (F, 3) int32
    colors: np.ndarray      # (F, 3) float32 [0..255]
    # (F,) int8: 0=basalt, 1=moss/canopy, 2=basin, 3=fall, 4=mid_ridge, 5=far_ridge
    kind: np.ndarray
    water_v_idx: np.ndarray # indices of basin water vertices for gentle 1x ripple heave
    fall_v_idx: np.ndarray  # indices of Layer-1 waterfall base sheet vertices
    fall_v_u: np.ndarray    # normalized height [0..1] along Layer-1 waterfall base


def _gorge_wall_height(x: float, z: float) -> float:
    """Procedural heightfield for terraced basalt gorge walls, recessed notch & craggy headwall."""
    ax = abs(x)
    basin_w = 5.0 + 2.2 * math.exp(-((z - 14.0) / 8.5) ** 2)
    wall_t = max(0.0, (ax - basin_w) / 14.5)
    cliff = 19.6 * (wall_t ** 1.24)
    # Terraced rock-ledge strata along the closer gorge walls
    strata = 0.46 * math.sin(cliff * 1.12 + z * 0.14) * min(1.0, wall_t * 2.4)
    ridge = (
        1.55 * math.sin(z * 0.22 + ax * 0.17)
        + 0.95 * math.cos(z * 0.41 - ax * 0.29)
        + 0.62 * math.sin(ax * 0.66 + z * 0.19)
        + 0.34 * math.cos(ax * 1.18 - z * 0.52)
    ) * min(1.0, wall_t * 2.2)

    # Steep craggy basalt headwall rising behind the waterfall at z > 22.8
    head_t = _smoothstep(22.2, 27.2, z)
    head_h = head_t * (
        16.8
        + 2.6 * math.cos(x * 0.18)
        + 1.15 * math.sin(x * 0.46 + 0.5)
        + 0.55 * math.cos(x * 0.92 - z * 0.25)
    )
    # Carve a wide recessed gorge notch around x in [-3.4, +3.4] behind the waterfall
    notch = head_t * 2.75 * math.exp(-((x / 3.45) ** 2))
    # Flanking dark basalt cliff shoulders pushed clearly outside the waterfall width (|x| ~ 5.6)
    flank = (
        _smoothstep(20.0, 23.8, z)
        * (1.0 - _smoothstep(26.2, 29.0, z))
        * math.exp(-(((ax - 5.6) / 2.2) ** 2))
        * 14.4
    )

    return max(-0.55, cliff + strata + ridge, head_h - notch, flank)


def build_gorge_scene() -> GorgeSceneMesh:  # pylint: disable=too-many-locals,too-many-branches,too-many-statements
    """Construct welded gorge cliffs, dark basalt notch ledges, basin water & Layer-1 falls."""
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

    # 1. Welded Gorge Terrain Grid (higher subdivision for craggy ledges & rock facets)
    nx, nz = 41, 36
    xs = np.linspace(-28.0, 28.0, nx)
    zs = np.linspace(-14.0, 36.0, nz)
    grid_idx = np.zeros((nz, nx), dtype=np.int32)

    for iz, z_val in enumerate(zs):
        for ix, x_val in enumerate(xs):
            y_val = _gorge_wall_height(float(x_val), float(z_val))
            # Keep canyon riverbed well below y=0.0 water plane to prevent z-fighting
            if y_val < 0.25 and abs(float(x_val)) < 7.8 and float(z_val) < 23.2:
                y_val = -0.55
            grid_idx[iz, ix] = len(verts_list)
            verts_list.append([float(x_val), float(y_val), float(z_val)])

    for iz in range(nz - 1):
        for ix in range(nx - 1):
            v00 = int(grid_idx[iz, ix])
            v10 = int(grid_idx[iz, ix + 1])
            v01 = int(grid_idx[iz + 1, ix])
            v11 = int(grid_idx[iz + 1, ix + 1])
            x_avg = 0.25 * (
                verts_list[v00][0] + verts_list[v10][0] + verts_list[v01][0] + verts_list[v11][0]
            )
            y_avg = 0.25 * (
                verts_list[v00][1] + verts_list[v10][1] + verts_list[v01][1] + verts_list[v11][1]
            )
            z_avg = 0.25 * (
                verts_list[v00][2] + verts_list[v10][2] + verts_list[v01][2] + verts_list[v11][2]
            )
            slope_x = abs(verts_list[v10][1] - verts_list[v00][1])
            slope_z = abs(verts_list[v01][1] - verts_list[v00][1])
            steep = max(slope_x, slope_z)
            # Subtle deterministic geological facet variation + wet-rock / mossy contrast
            near_cam = 1.0 - _smoothstep(10.0, 24.0, z_avg)
            facet_var = ((ix * 7 + iz * 13) % 7 - 3) * (1.9 + 1.15 * near_cam)
            strata_band = math.sin(y_avg * 0.95 + x_avg * 0.15) * 4.5
            dist_cool = _smoothstep(18.0, 35.0, z_avg)
            dist_dark = 1.0 - 0.24 * dist_cool
            flank_spray = (
                _smoothstep(14.5, 19.0, z_avg)
                * (1.0 - _smoothstep(26.5, 31.5, z_avg))
                * (1.0 - _smoothstep(5.5, 10.8, abs(x_avg)))
            )
            low_shelf_wet = 1.0 - _smoothstep(1.8, 4.6, y_avg)
            wetness = _clamp01(max(flank_spray, low_shelf_wet * 0.85))
            near_falls = (z_avg > 17.5) and (abs(x_avg) < 7.8)
            if near_falls or steep > 1.02 or y_avg < 2.6:
                # Cooler slate-grey / dark blue-grey wet basalt on waterfall flanks & low shelves
                ledge_lift = 7.0 if (steep < 1.35 and y_avg > 3.5) else 0.0
                wet_r = -4.5 * wetness
                wet_g = 0.5 * wetness
                wet_b = 7.5 * wetness
                col = (
                    max(
                        11.0,
                        (24.0 + wet_r + ledge_lift + facet_var + strata_band * 0.55) * dist_dark
                        + 8.0 * dist_cool,
                    ),
                    max(
                        16.0,
                        (31.0 + wet_g + ledge_lift * 1.05 + facet_var + strata_band * 0.65)
                        * dist_dark
                        + 13.0 * dist_cool,
                    ),
                    max(
                        22.0,
                        (39.0 + wet_b + ledge_lift * 1.15 + facet_var + strata_band * 0.75)
                        * dist_dark
                        + 18.0 * dist_cool,
                    ),
                )
                k_id = 0
            else:
                # Slightly warmer/deeper mossy green on drier upper ridges & outward slopes
                dry_w = 1.0 - 0.65 * wetness
                col = (
                    max(
                        14.0,
                        (26.5 * dry_w + 20.0 * (1.0 - dry_w) + facet_var * 0.85) * dist_dark
                        + 11.0 * dist_cool,
                    ),
                    max(
                        30.0,
                        (56.5 * dry_w + 40.0 * (1.0 - dry_w) + facet_var + strata_band * 0.6)
                        * dist_dark
                        + 13.0 * dist_cool,
                    ),
                    max(
                        20.0,
                        (31.0 * dry_w + 43.0 * (1.0 - dry_w) + facet_var * 0.65) * dist_dark
                        + 19.0 * dist_cool,
                    ),
                )
                k_id = 1
            # Per-triangle rock-face tonal variation (stronger on closest gorge walls for depth)
            tri_sign = 1.0 if ((ix + iz) % 2 == 0) else -1.0
            tri_step = (2.8 + 2.2 * near_cam) * tri_sign
            col_b = (
                max(10.0, col[0] - tri_step * 0.95),
                max(14.0, col[1] - tri_step * 0.85),
                max(18.0, col[2] - tri_step * 0.65),
            )
            _add_tri(v00, v01, v11, col, k_id)
            _add_tri(v00, v11, v10, col_b, k_id)

    # 1b. Multi-Tiered Background Mountain Ridges (craggy layered silhouettes, zero lone cones)
    def _add_mountain_ridge_tier(  # pylint: disable=too-many-arguments,too-many-positional-arguments,too-many-locals
        z_center: float,
        x_span: float,
        n_seg: int,
        base_h: float,
        amp_h: float,
        phase: float,
        shoulder_dz: float,
        col_slope: tuple[float, float, float],
        col_crest: tuple[float, float, float],
        kind_id: int,
    ) -> None:
        r_xs = np.linspace(-x_span, x_span, n_seg + 1)
        idx_bot: list[int] = []
        idx_mid: list[int] = []
        idx_top: list[int] = []
        for s_i, rx in enumerate(r_xs):
            fx = float(rx)
            # Multi-harmonic craggy silhouette: broad massif + asymmetric spurs + saddles
            h_crest = (
                base_h
                + amp_h * (
                    0.46 * math.sin(fx * 0.085 + phase)
                    + 0.30 * math.cos(fx * 0.165 - phase * 1.4)
                    + 0.18 * math.sin(fx * 0.31 + phase * 0.7)
                    + 0.10 * math.cos(fx * 0.58 + phase * 2.1)
                )
            )
            # Gentle central canyon valley dip so the waterfall frames cleanly against layered peaks
            valley_dip = 3.2 * math.exp(-((fx / (x_span * 0.24)) ** 2))
            h_crest = max(base_h * 0.55, h_crest - valley_dip)
            h_mid = h_crest * (0.56 + 0.08 * math.sin(fx * 0.24 + phase))
            z_crest = z_center + 2.4 * math.sin(fx * 0.11 + phase * 0.8)
            z_mid = z_crest - shoulder_dz * (0.82 + 0.28 * math.cos(fx * 0.19 - phase))
            z_bot = z_mid - shoulder_dz * 0.75

            idx_bot.append(len(verts_list))
            verts_list.append([fx, -1.5, z_bot])
            idx_mid.append(len(verts_list))
            verts_list.append([fx, h_mid, z_mid])
            idx_top.append(len(verts_list))
            verts_list.append([fx, h_crest, z_crest])

        for s_i in range(n_seg):
            fv = ((s_i * 5 + int(phase * 10)) % 5 - 2) * 1.8
            c_lo_a = (col_slope[0] + fv, col_slope[1] + fv, col_slope[2] + fv)
            c_lo_b = (col_slope[0] + fv - 2.5, col_slope[1] + fv - 2.0, col_slope[2] + fv - 1.5)
            c_hi_a = (col_crest[0] + fv, col_crest[1] + fv, col_crest[2] + fv)
            c_hi_b = (col_crest[0] + fv - 2.2, col_crest[1] + fv - 1.8, col_crest[2] + fv - 1.2)
            _add_tri(idx_bot[s_i], idx_mid[s_i], idx_mid[s_i + 1], c_lo_a, kind_id)
            _add_tri(idx_bot[s_i], idx_mid[s_i + 1], idx_bot[s_i + 1], c_lo_b, kind_id)
            _add_tri(idx_mid[s_i], idx_top[s_i], idx_top[s_i + 1], c_hi_a, kind_id)
            _add_tri(idx_mid[s_i], idx_top[s_i + 1], idx_mid[s_i + 1], c_hi_b, kind_id)

    # Mid-ground craggy cloud-forest ridge (deep mossy pine-slate green)
    _add_mountain_ridge_tier(
        z_center=39.0, x_span=46.0, n_seg=28, base_h=20.5, amp_h=6.8, phase=0.65,
        shoulder_dz=4.2, col_slope=(28.0, 55.0, 46.0), col_crest=(36.0, 66.0, 52.0), kind_id=4,
    )
    # Far serrated mountain chain (hazy blue-slate)
    _add_mountain_ridge_tier(
        z_center=53.0, x_span=58.0, n_seg=30, base_h=25.5, amp_h=8.5, phase=2.15,
        shoulder_dz=5.2, col_slope=(42.0, 62.0, 72.0), col_crest=(52.0, 74.0, 84.0), kind_id=5,
    )
    # Distant misty Serra skyline peaks (pale low-contrast cool blue-grey)
    _add_mountain_ridge_tier(
        z_center=70.0, x_span=74.0, n_seg=28, base_h=30.0, amp_h=9.2, phase=4.05,
        shoulder_dz=6.0, col_slope=(60.0, 80.0, 92.0), col_crest=(74.0, 94.0, 106.0), kind_id=5,
    )

    # 2. Terraced Beveled Basalt Cliff Formations flanking the recessed waterfall notch
    # Positioned clearly behind/outside the waterfall (|x| >= 4.9, z >= 22.6) with stepped
    # ledges & angled flat/mossy crowns (never sharp lone cones)
    rock_specs = (
        (-5.2, 23.4, 2.1, 15.6, 2.3, 0.35),
        (5.4, 23.6, 2.3, 14.5, 2.4, -0.32),
        (-7.4, 22.0, 2.6, 12.4, 2.7, 0.28),
        (7.2, 21.8, 2.5, 13.4, 2.6, -0.26),
        (-4.8, 24.8, 1.8, 16.8, 2.0, 0.18),
        (4.9, 24.9, 1.9, 16.0, 2.1, -0.22),
    )
    for idx_r, (bx, bz, bw, bh, bd, skew_x) in enumerate(rock_specs):
        b_base = len(verts_list)
        y0 = -0.6
        y_mid = bh * (0.56 + 0.05 * (idx_r % 2))
        y_cap = bh * 0.94
        ring_lo = (
            (bx - bw, y0, bz - bd * 0.85),
            (bx + bw * 0.2, y0, bz - bd),
            (bx + bw, y0, bz - bd * 0.4),
            (bx + bw * 0.9, y0, bz + bd * 0.9),
            (bx - bw * 0.8, y0, bz + bd),
        )
        ring_mid = (
            (bx - bw * 0.82 + skew_x * 0.5, y_mid, bz - bd * 0.68),
            (bx + bw * 0.18 + skew_x * 0.5, y_mid * 1.12, bz - bd * 0.78),
            (bx + bw * 0.78 + skew_x * 0.5, y_mid * 0.96, bz - bd * 0.30),
            (bx + bw * 0.72 + skew_x * 0.5, y_mid * 1.06, bz + bd * 0.74),
            (bx - bw * 0.66 + skew_x * 0.5, y_mid * 1.08, bz + bd * 0.78),
        )
        ring_top = (
            (bx - bw * 0.48 + skew_x, y_cap * 0.96, bz - bd * 0.42),
            (bx + bw * 0.12 + skew_x, bh * 1.01, bz - bd * 0.48),
            (bx + bw * 0.46 + skew_x, y_cap * 0.92, bz - bd * 0.16),
            (bx + bw * 0.42 + skew_x, y_cap * 0.98, bz + bd * 0.44),
            (bx - bw * 0.38 + skew_x, bh * 0.99, bz + bd * 0.48),
        )
        crown_cen = (bx + skew_x * 1.1, bh * 1.02, bz + bd * 0.06)
        for p in ring_lo:
            verts_list.append([p[0], p[1], p[2]])
        for p in ring_mid:
            verts_list.append([p[0], p[1], p[2]])
        for p in ring_top:
            verts_list.append([p[0], p[1], p[2]])
        verts_list.append([crown_cen[0], crown_cen[1], crown_cen[2]])
        crown_i = b_base + 15
        for s_i in range(5):
            sn = (s_i + 1) % 5
            sh = (s_i - 2) * 2.5
            # Cooler wet slate-grey / dark blue-grey on lower flanking buttress faces
            c_rock_lo = (
                18.0 + (idx_r % 3) * 2.5 + sh * 0.85,
                28.0 + (idx_r % 2) * 3.0 + sh * 0.95,
                40.0 + (idx_r % 2) * 3.0 + sh,
            )
            c_rock_lo_b = (
                max(11.0, c_rock_lo[0] - 2.4),
                max(16.0, c_rock_lo[1] - 2.2),
                max(24.0, c_rock_lo[2] - 1.6),
            )
            c_rock_hi = (
                24.0 + (idx_r % 3) * 2.5 + sh * 0.9,
                34.0 + (idx_r % 2) * 3.0 + sh,
                45.0 + sh,
            )
            c_rock_hi_b = (
                max(14.0, c_rock_hi[0] - 2.4),
                max(20.0, c_rock_hi[1] - 2.2),
                max(28.0, c_rock_hi[2] - 1.6),
            )
            # Slightly warmer/deeper mossy green on drier upper rock crowns
            c_moss = (26.0 + sh * 0.6, 54.0 + (idx_r % 3) * 4.0 + sh, 31.0 + sh * 0.5)
            _add_tri(b_base + s_i, b_base + 5 + s_i, b_base + 5 + sn, c_rock_lo, 0)
            _add_tri(b_base + s_i, b_base + 5 + sn, b_base + sn, c_rock_lo_b, 0)
            _add_tri(b_base + 5 + s_i, b_base + 10 + s_i, b_base + 10 + sn, c_rock_hi, 0)
            _add_tri(b_base + 5 + s_i, b_base + 10 + sn, b_base + 5 + sn, c_rock_hi_b, 0)
            _add_tri(b_base + 10 + s_i, crown_i, b_base + 10 + sn, c_moss, 1)

    # 2b. Irregular Cove Bank Promontories & Protruding Low-Poly Boulders framing the stepped pool
    # Tucks every carved corner & stepped water edge cleanly behind dark low-poly rocks
    cove_boulders = (
        (-5.6, 15.8, 2.4, 2.0, 2.3),
        (5.8, 16.4, 2.5, 2.1, 2.2),
        (-5.1, 10.6, 2.4, 1.6, 2.6),
        (5.4, 11.2, 2.6, 1.8, 2.5),
        (-4.9, 5.2, 2.5, 1.4, 2.4),
        (5.1, 4.8, 2.4, 1.5, 2.6),
        (-5.4, -0.6, 2.9, 1.7, 2.7),
        (5.2, -1.2, 2.8, 1.6, 2.8),
        (-3.6, 18.8, 1.7, 1.3, 1.5),
        (3.8, 19.0, 1.6, 1.2, 1.5),
        # Extra foreground & outer corner framing boulders hiding carved basin corners
        (-6.2, -5.8, 3.2, 2.2, 3.0),
        (6.0, -6.2, 3.1, 2.0, 3.1),
        (-4.2, -9.8, 2.8, 1.6, 2.6),
        (4.4, -10.2, 2.9, 1.7, 2.7),
        (-6.6, 20.6, 2.6, 2.4, 2.4),
        (6.6, 20.8, 2.5, 2.3, 2.4),
    )
    for idx_b, (bx, bz, bw, bh, bd) in enumerate(cove_boulders):
        b_v = len(verts_list)
        y_bot = -0.65
        verts_list.append([bx + 0.15 * (idx_b % 3 - 1), bh, bz])  # apex
        for s_i in range(6):
            ang = s_i * (2.0 * math.pi / 6.0) + 0.25 * idx_b
            r_scale = 0.85 + 0.22 * ((s_i + idx_b) % 2)
            verts_list.append(
                [bx + bw * r_scale * math.cos(ang), y_bot, bz + bd * r_scale * math.sin(ang)]
            )
        for s_i in range(6):
            sn = (s_i + 1) % 6
            f_sh = (s_i - 2.5) * 2.1
            c_b = (
                max(12.0, 20.0 + (idx_b % 3) * 3.0 + f_sh * 0.8),
                max(18.0, 31.0 + (idx_b % 2) * 4.0 + f_sh * 0.9),
                max(26.0, 42.0 + (idx_b % 2) * 3.0 + f_sh),
            )
            _add_tri(b_v, b_v + 1 + s_i, b_v + 1 + sn, c_b, 0)

    # 3. Layered Cloud-Forest Canopy Crowns seated slightly below rim terrain (y_ground - 0.25)
    # Broad 2-ring domed crowns (never sharp lone cones)
    rng = np.random.default_rng(4207)
    for _ in range(38):
        side = -1.0 if rng.random() < 0.5 else 1.0
        tx = side * float(rng.uniform(7.8, 21.5))
        tz = float(rng.uniform(-6.0, 28.5))
        ty = _gorge_wall_height(tx, tz) - 0.25
        if ty < 2.8:
            continue
        rad = float(rng.uniform(1.8, 3.2))
        ht = float(rng.uniform(1.8, 3.1))
        base_v = len(verts_list)
        # 6-sided lower canopy ring + 6-sided upper shoulder ring + low domed crown center
        for s_i in range(6):
            ang = s_i * (2.0 * math.pi / 6.0) + float(rng.uniform(-0.12, 0.12))
            r_lo = rad * (0.88 + 0.22 * (s_i % 2))
            verts_list.append([tx + r_lo * math.cos(ang), ty + 0.25, tz + r_lo * math.sin(ang)])
        for s_i in range(6):
            ang = s_i * (2.0 * math.pi / 6.0) + 0.25
            r_hi = rad * (0.56 + 0.14 * ((s_i + 1) % 2))
            verts_list.append(
                [tx + r_hi * math.cos(ang), ty + ht * 0.78, tz + r_hi * math.sin(ang)]
            )
        verts_list.append([tx, ty + ht, tz])
        top_i = base_v + 12
        d_cool = _smoothstep(15.0, 30.0, tz)
        d_dark = 1.0 - 0.26 * d_cool
        col_c = (
            (18.0 + float(rng.uniform(0, 8))) * d_dark + 10.0 * d_cool,
            (50.0 + float(rng.uniform(0, 13))) * d_dark + 12.0 * d_cool,
            (35.0 + float(rng.uniform(0, 8))) * d_dark + 18.0 * d_cool,
        )
        col_c_top = (col_c[0] + 5.0, col_c[1] + 7.0, col_c[2] + 4.0)
        for s_i in range(6):
            sn = (s_i + 1) % 6
            _add_tri(base_v + s_i, base_v + 6 + s_i, base_v + 6 + sn, col_c, 1)
            _add_tri(base_v + s_i, base_v + 6 + sn, base_v + sn, col_c, 1)
            _add_tri(base_v + 6 + s_i, top_i, base_v + 6 + sn, col_c_top, 1)

    # 4. Continuous Reflective Basin Water Plane (tucked cleanly under gorge walls)
    wx_n, wz_n = 15, 22
    w_xs = np.linspace(-9.2, 9.2, wx_n)
    w_zs = np.linspace(-12.0, 24.6, wz_n)
    w_grid = np.zeros((wz_n, wx_n), dtype=np.int32)
    water_v_indices: list[int] = []
    for iz, z_val in enumerate(w_zs):
        for ix, x_val in enumerate(w_xs):
            idx_v = len(verts_list)
            w_grid[iz, ix] = idx_v
            water_v_indices.append(idx_v)
            verts_list.append([float(x_val), 0.0, float(z_val)])

    for iz in range(wz_n - 1):
        z_mid = 0.5 * (float(w_zs[iz]) + float(w_zs[iz + 1]))
        for ix in range(wx_n - 1):
            # Tetris-style corner & edge cutout so zoomed-out pool never looks rectangular
            if not _in_basin_cove(ix, iz, wx_n - 1, wz_n - 1):
                continue
            x_mid = 0.5 * (float(w_xs[ix]) + float(w_xs[ix + 1]))
            v00 = int(w_grid[iz, ix])
            v10 = int(w_grid[iz, ix + 1])
            v01 = int(w_grid[iz + 1, ix])
            v11 = int(w_grid[iz + 1, ix + 1])
            refl = math.exp(-((x_mid / 4.2) ** 2)) * _smoothstep(4.0, 22.0, z_mid)
            col_w = (
                22.0 + 34.0 * refl,
                62.0 + 52.0 * refl,
                78.0 + 58.0 * refl,
            )
            _add_tri(v00, v01, v11, col_w, 2)
            _add_tri(v00, v11, v10, col_w, 2)

    # 5. Waterfall Layer 1 (Base Layer): Welded convex central crest sweep + 3-chute curtain
    fx_n = 13
    n_crest = 5  # rows 0..4 bend smoothly over the shelf (row 4 == u=0.0 shared ring)
    n_fall = 18
    fy_n = n_crest + n_fall - 1
    f_grid = np.zeros((fy_n, fx_n), dtype=np.int32)
    fall_v_indices: list[int] = []
    fall_v_u: list[float] = []
    for iy in range(fy_n):
        if iy < n_crest:
            s_crest = iy / float(n_crest - 1)
            u = 0.0
            half_w = _waterfall_half_width(0.0) * (0.86 + 0.14 * s_crest)
            j_left = _waterfall_edge_jitter(0.0, -1.0) * s_crest
            j_right = _waterfall_edge_jitter(0.0, 1.0) * s_crest
        else:
            s_crest = 1.0
            u = (iy - (n_crest - 1)) / float(n_fall - 1)
            half_w = _waterfall_half_width(u)
            j_left = _waterfall_edge_jitter(u, -1.0)
            j_right = _waterfall_edge_jitter(u, 1.0)

        for ix in range(fx_n):
            frac_x = (ix / float(fx_n - 1)) * 2.0 - 1.0
            y_top = _waterfall_crest_y(frac_x)
            if iy < n_crest:
                dy_b, dz_b = _waterfall_crest_bend(s_crest, frac_x)
                y_val = y_top + dy_b
                z_cur = _waterfall_surface_z(0.0, frac_x) + dz_b
                u_anim = -(1.0 - s_crest) * 0.12
            else:
                y_val = _lerp(y_top, -0.7, u)
                z_cur = _waterfall_surface_z(u, frac_x)
                u_anim = u
            # Taper & displace side edges organically while preserving smooth center
            edge_w = abs(frac_x) ** 1.5
            jitter = (j_left if frac_x < 0.0 else j_right) * edge_w
            x_val = frac_x * half_w + jitter
            idx_v = len(verts_list)
            f_grid[iy, ix] = idx_v
            fall_v_indices.append(idx_v)
            fall_v_u.append(u_anim)
            verts_list.append([x_val, y_val, z_cur])

    for iy in range(fy_n - 1):
        is_crest_band = iy < (n_crest - 1)
        s_mid = (iy + 0.5) / float(n_crest - 1) if is_crest_band else 1.0
        u_mid = (
            0.0
            if is_crest_band
            else ((iy - (n_crest - 1)) + 0.5) / float(n_fall - 1)
        )
        for ix in range(fx_n - 1):
            frac_x = ((ix + 0.5) / float(fx_n - 1)) * 2.0 - 1.0
            ax = abs(frac_x)
            central_ch = max(0.0, 1.0 - (ax / 0.62) ** 2)
            # Dark wet rock slivers peeking through between the 3 chutes near upper crest
            in_left_sliver = (not is_crest_band) and (-0.46 < frac_x < -0.28) and (u_mid < 0.30)
            in_right_sliver = (not is_crest_band) and (0.28 < frac_x < 0.46) and (u_mid < 0.29)
            v00 = int(f_grid[iy, ix])
            v10 = int(f_grid[iy, ix + 1])
            v01 = int(f_grid[iy + 1, ix])
            v11 = int(f_grid[iy + 1, ix + 1])
            if in_left_sliver or in_right_sliver:
                col_sliver = (18.0, 26.0, 32.0)
                _add_tri(v00, v10, v11, col_sliver, 3)
                _add_tri(v00, v11, v01, col_sliver, 3)
                continue

            if is_crest_band:
                # Smooth convex central curve: deep turquoise -> luminous cyan laminar sweep
                # Outer lip edges: brighter aerated foam base beneath tumbling 3D crest clusters
                c_r = _lerp(16.0, 34.0, s_mid)
                c_g = _lerp(82.0, 134.0, s_mid)
                c_b = _lerp(108.0, 162.0, s_mid)
                edge_r = _lerp(116.0, 148.0, s_mid)
                edge_g = _lerp(178.0, 206.0, s_mid)
                edge_b = _lerp(198.0, 224.0, s_mid)
                col_f = (
                    _lerp(edge_r, c_r, central_ch),
                    _lerp(edge_g, c_g, central_ch),
                    _lerp(edge_b, c_b, central_ch),
                )
            else:
                center_glow = 1.0 - 0.30 * (frac_x * frac_x)
                # Keep central upper channel deeper turquoise-to-cyan; brighten outer foam flanks
                crest_hl = math.exp(-((u_mid / 0.16) ** 2)) * (1.0 - 0.65 * central_ch)
                plunge_hl = math.exp(-(((1.0 - u_mid) / 0.22) ** 2))
                turq_r = _lerp(22.0, 48.0, u_mid) + 12.0 * (1.0 - central_ch)
                turq_g = _lerp(86.0, 132.0, u_mid) + 14.0 * central_ch * (1.0 - u_mid)
                turq_b = _lerp(112.0, 162.0, u_mid) + 16.0 * central_ch * (1.0 - u_mid)
                col_f = (
                    (turq_r + 74.0 * crest_hl + 68.0 * plunge_hl) * center_glow,
                    (turq_g + 72.0 * crest_hl + 64.0 * plunge_hl) * center_glow,
                    (turq_b + 60.0 * crest_hl + 56.0 * plunge_hl) * center_glow,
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
# Smooth Spline Camera Choreography (Zero Shake, Hard Cut on Bar 40 Drop)
# ---------------------------------------------------------------------------

FULL_REVEAL_CUT_BAR: float = 40.0

# Pre-drop spline (Bars 0.0 -> 40.0): pulls back smoothly in Breakdown (32-40)
# (bar, cam_x, cam_y, cam_z, tgt_x, tgt_y, tgt_z)
CAMERA_KEYFRAMES_PRE: tuple[tuple[float, float, float, float, float, float, float], ...] = (
    (0.0, 0.8, 3.6, -5.0, 0.0, 8.6, 23.0),     # Intro start: narrow mist gorge looking up
    (8.0, 0.2, 4.4, 2.5, 0.0, 7.6, 22.8),      # Build-Up start: gliding toward falls
    (16.0, -3.4, 2.8, 7.5, 0.0, 5.8, 22.6),    # Verse A start: low basin edge left
    (24.0, 0.0, 2.6, 9.0, 0.0, 5.6, 22.6),     # Verse A mid: smooth pan across basin
    (32.0, 3.5, 3.3, 8.4, 0.0, 6.2, 22.6),     # Verse A end -> Breakdown lift
    (36.0, 1.8, 10.4, 10.0, 0.0, 8.6, 22.6),   # Breakdown: pulled back with crest & cliff context
    (40.0, 0.6, 11.2, 10.6, 0.0, 8.2, 22.6),   # Breakdown end: poised before Bar 40 hard cut
)

# Post-drop spline (Bars 40.0 -> 78.0): hard cut to far-back low establishing angle,
# framing both top crest & bottom splash basin, then slow upward crane across Bars 40-64.
CAMERA_KEYFRAMES_POST: tuple[tuple[float, float, float, float, float, float, float], ...] = (
    (40.0, -1.8, 3.5, -7.0, 0.0, 7.6, 22.0),   # Full Reveal Drop: hard cut to low establishing shot
    (48.0, -0.8, 6.2, -5.8, 0.0, 7.4, 22.2),   # Full Reveal crane: steady smooth ascent
    (56.0, 0.6, 9.2, -4.4, 0.0, 7.2, 22.2),    # Full Reveal crane: rising panoramic gorge view
    (64.0, 2.4, 12.2, -2.6, 0.0, 7.0, 22.4),   # Peak Variation start: high vantage
    (72.0, 4.6, 13.6, 0.4, 0.0, 7.4, 22.4),    # Outro start: gentle cloud ascent
    (78.0, 1.6, 20.8, -2.5, 0.0, 11.8, 22.4),  # Outro end: ascending into clouds
)

# Combined tuple preserved for inspection/introspection
CAMERA_KEYFRAMES: tuple[tuple[float, float, float, float, float, float, float], ...] = (
    CAMERA_KEYFRAMES_PRE + CAMERA_KEYFRAMES_POST
)


def _eval_camera_spline(
    kfs: tuple[tuple[float, float, float, float, float, float, float], ...],
    bf: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate a C1-continuous Catmull-Rom camera spline on a single continuous shot."""
    n_kf = len(kfs)
    seg_i = n_kf - 2
    for idx in range(n_kf - 1):
        if kfs[idx][0] <= bf <= kfs[idx + 1][0]:
            seg_i = idx
            break

    u = _clamp01((bf - kfs[seg_i][0]) / max(1e-5, kfs[seg_i + 1][0] - kfs[seg_i][0]))
    u_ease = u * u * (3.0 - 2.0 * u)
    idxs = (max(0, seg_i - 1), seg_i, min(n_kf - 1, seg_i + 1), min(n_kf - 1, seg_i + 2))
    cam_pts = [np.array(kfs[i][1:4], dtype=np.float32) for i in idxs]
    tgt_pts = [np.array(kfs[i][4:7], dtype=np.float32) for i in idxs]
    return (
        _catmull_rom(cam_pts[0], cam_pts[1], cam_pts[2], cam_pts[3], u_ease),
        _catmull_rom(tgt_pts[0], tgt_pts[1], tgt_pts[2], tgt_pts[3], u_ease),
    )


def _section_label_for_bar(bar_f: float) -> str:
    thresholds = (
        (8.0, "Intro: Gorge Mist"),
        (16.0, "Build-Up: Gorge Descent"),
        (32.0, "Verse A: Basin Edge"),
        (40.0, "Breakdown: Waterfall Crest"),
        (64.0, "Full Reveal: Gorge Panorama"),
        (72.0, "Peak Variation: High Orbit"),
    )
    for limit, label in thresholds:
        if bar_f < limit:
            return label
    return "Outro: Cloud Ascent"


def camera_pose_for_bar(
    bar_f: float,
    beat_1x: float = 0.0,
    bass_rms: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, str]:
    """Smooth C1 spline camera choreography with a hard cut on Bar 40 and zero shake."""
    _ = (beat_1x, bass_rms)  # Explicitly ignored: zero transient-driven camera jitter
    bf = max(0.0, min(78.0, float(bar_f)))
    if bf < FULL_REVEAL_CUT_BAR:
        cam, tgt = _eval_camera_spline(CAMERA_KEYFRAMES_PRE, bf)
    else:
        cam, tgt = _eval_camera_spline(CAMERA_KEYFRAMES_POST, bf)
    return cam, tgt, _section_label_for_bar(bf)


# ---------------------------------------------------------------------------
# Pre-baked Soft Radial Sprites (Feathered Mist Plumes, Splash Puffs & Drops)
# ---------------------------------------------------------------------------


def _make_soft_radial_sprite(  # pylint: disable=too-many-locals
    pygame_mod,
    size: int,
    rgb: tuple[int, int, int],
    peak_alpha: int,
    power: float = 2.0,
) -> object:
    """Create a smooth radial-feathered SRCALPHA sprite (zero hard edges)."""
    s = max(4, int(size))
    surf = pygame_mod.Surface((s, s), pygame_mod.SRCALPHA)
    yy, xx = np.mgrid[0:s, 0:s]
    cx = (s - 1) * 0.5
    rad = max(1.0, s * 0.5)
    dist = np.sqrt((xx - cx) ** 2 + (yy - cx) ** 2) / rad
    falloff = np.clip(1.0 - dist, 0.0, 1.0) ** power
    alpha_arr = np.clip(falloff * float(peak_alpha), 0, 255).astype(np.uint8)

    rgb_px = pygame_mod.surfarray.pixels3d(surf)
    rgb_px[:, :, 0] = rgb[0]
    rgb_px[:, :, 1] = rgb[1]
    rgb_px[:, :, 2] = rgb[2]
    del rgb_px
    a_px = pygame_mod.surfarray.pixels_alpha(surf)
    a_px[:, :] = alpha_arr.T
    del a_px
    return surf


# ---------------------------------------------------------------------------
# Procedural 3D Software Renderer (4-Layer Waterfall + Scene Polish)
# ---------------------------------------------------------------------------


class SerraBreakerRenderer:  # pylint: disable=too-many-instance-attributes,too-few-public-methods
    """Pure Pygame + NumPy 3D renderer for the Cloud-Forest Gorge & Waterfall."""

    def __init__(  # pylint: disable=too-many-statements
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

        # Strictly photosensitive-safe slow-smoothed audio envelopes (< 1.5 Hz, zero flashing)
        # Used EXCLUSIVELY for landscape, sky, basin, mist & sun-ray illumination.
        self._bass_smooth = _smooth_envelope(audio.bass_rms, alpha=0.05)
        self._horn_smooth = _smooth_envelope(audio.horn_open_rms, alpha=0.04)
        self._high_smooth = _smooth_envelope(audio.high_flux, alpha=0.05)

        # Transient-driven fast-attack / smooth-decay color flash envelope restricted
        # STRICTLY to falling 3D drops and erupting 3D splash particles.
        self._particle_flash = compute_particle_flash_envelope(
            audio.drums_rms, audio.bass_rms, audio.high_flux, audio.beat_1x, fps=audio.fps
        )

        # 4 main churning splash pyramids: (x, z, rad_x, height, rad_z, phase_off, speed)
        self._main_splash_pyramids: tuple[
            tuple[float, float, float, float, float, float, float], ...
        ] = (
            (-2.05, 20.45, 1.08, 0.82, 0.88, 0.0, 1.15),
            (-0.72, 20.25, 1.28, 1.02, 0.96, 1.5, 1.05),
            (0.68, 20.20, 1.32, 1.06, 0.96, 3.1, 1.22),
            (2.02, 20.48, 1.10, 0.84, 0.88, 4.6, 1.10),
        )
        # 7 secondary emerging/subsiding splash pyramids around the perimeter
        # (base_x, base_z, drift_x, drift_z, max_rad, max_h, phase_off, cycle_sec)
        self._sec_splash_pyramids: tuple[
            tuple[float, float, float, float, float, float, float, float], ...
        ] = (
            (-3.15, 20.30, -0.55, -0.55, 0.78, 0.56, 0.12, 3.6),
            (-1.55, 19.65, -0.25, -0.80, 0.84, 0.62, 0.34, 4.1),
            (-0.10, 19.45, 0.05, -0.90, 0.88, 0.66, 0.58, 3.8),
            (1.45, 19.60, 0.25, -0.82, 0.82, 0.60, 0.77, 4.4),
            (3.10, 20.25, 0.55, -0.58, 0.76, 0.54, 0.22, 3.9),
            (-2.45, 19.40, -0.45, -0.75, 0.72, 0.50, 0.64, 4.6),
            (2.40, 19.35, 0.45, -0.78, 0.74, 0.52, 0.91, 4.2),
        )

        # Pre-baked soft radial sprites for Splash Layer, Billowing Vapor & Drops Layer
        self._mist_plume_sprite = _make_soft_radial_sprite(
            self.pg, 112, (204, 228, 234), peak_alpha=88, power=2.0
        )
        self._splash_puff_sprite = _make_soft_radial_sprite(
            self.pg, 72, (236, 250, 255), peak_alpha=150, power=1.75
        )
        self._drop_sprite_sm = _make_soft_radial_sprite(
            self.pg, 10, (240, 252, 255), peak_alpha=215, power=1.55
        )
        self._drop_sprite_md = _make_soft_radial_sprite(
            self.pg, 16, (232, 248, 255), peak_alpha=185, power=1.75
        )

        # Layer 2 (Flow Layer): 15 high-contrast scrolling vertical foam & slate-channel ribbons
        # (frac_x_center, half_width_frac, speed, phase_offset, alpha_weight, is_dark_channel)
        self._flow_strips: tuple[tuple[float, float, float, float, float, bool], ...] = (
            (-0.80, 0.20, 0.72, 0.11, 0.68, False),
            (-0.62, 0.22, 0.90, 0.37, 0.88, False),
            (-0.46, 0.16, 0.64, 0.22, 0.72, True),   # Dark slate-blue channel
            (-0.24, 0.22, 1.04, 0.62, 0.96, False),
            (-0.08, 0.24, 1.18, 0.18, 1.00, False),
            (0.04, 0.26, 1.12, 0.49, 1.00, False),
            (0.18, 0.22, 1.02, 0.77, 0.94, False),
            (0.38, 0.16, 0.68, 0.41, 0.72, True),    # Dark slate-blue channel
            (0.56, 0.22, 0.92, 0.29, 0.88, False),
            (0.76, 0.20, 0.76, 0.85, 0.66, False),
            (-0.70, 0.14, 1.24, 0.54, 0.80, False),
            (-0.16, 0.15, 1.32, 0.91, 0.92, False),
            (0.12, 0.15, 1.28, 0.05, 0.92, False),
            (0.66, 0.14, 1.20, 0.66, 0.78, False),
            (0.00, 0.14, 0.82, 0.33, 0.58, True),    # Subtle center depth trough
        )
        self._flow_phase: float = 0.0

        # Layer 3 (Splash Layer): 22 churning billowy foam puffs anchored in front of impact seam
        rng = np.random.default_rng(13678)
        self._rng = rng
        n_puffs = 22
        self._splash_puffs = np.zeros((n_puffs, 5), dtype=np.float32)
        self._splash_puffs[:, 0] = np.linspace(-3.3, 3.3, n_puffs) + rng.uniform(-0.2, 0.2, n_puffs)
        self._splash_puffs[:, 1] = rng.uniform(0.05, 1.25, n_puffs)
        self._splash_puffs[:, 2] = rng.uniform(19.6, 21.0, n_puffs)
        self._splash_puffs[:, 3] = rng.uniform(0.0, 2.0 * math.pi, n_puffs)
        self._splash_puffs[:, 4] = rng.uniform(0.95, 1.65, n_puffs)

        # Top Crest Bubbling 3D White Water (Sides & Lip):
        # 48 tumbling multi-faceted low-poly white/pale-cyan clusters churning over left &
        # right outer cliff-edge lips and rolling down the outer flanks before breaking into drops.
        # [side, lane_frac, cascade_u, speed, size, rot_phase, rot_speed, z_jit, shape_seed]
        n_crest_foam = 48
        self._crest_foam_clusters = np.zeros((n_crest_foam, 9), dtype=np.float32)
        sides = np.where(np.arange(n_crest_foam) % 2 == 0, -1.0, 1.0).astype(np.float32)
        self._crest_foam_clusters[:, 0] = sides
        self._crest_foam_clusters[:, 1] = rng.uniform(0.0, 1.0, n_crest_foam)
        self._crest_foam_clusters[:, 2] = rng.uniform(0.0, 1.0, n_crest_foam)
        self._crest_foam_clusters[:, 3] = rng.uniform(0.36, 0.64, n_crest_foam)
        self._crest_foam_clusters[:, 4] = rng.uniform(0.18, 0.36, n_crest_foam)
        self._crest_foam_clusters[:, 5] = rng.uniform(0.0, 2.0 * math.pi, n_crest_foam)
        self._crest_foam_clusters[:, 6] = rng.uniform(2.4, 5.4, n_crest_foam)
        self._crest_foam_clusters[:, 7] = rng.uniform(-0.24, 0.08, n_crest_foam)
        self._crest_foam_clusters[:, 8] = rng.uniform(0.0, 1.0, n_crest_foam)

        # Layer 4a (3D Falling Water Chunks): 64 tumbling 3D tetrahedrons falling down the falls
        # [frac_x, u_y, fall_speed, size, rot_phase, rot_speed, z_jitter]
        n_chunks = 64
        self._falling_chunks = np.zeros((n_chunks, 7), dtype=np.float32)
        self._falling_chunks[:, 0] = rng.uniform(-1.05, 1.05, n_chunks)
        self._falling_chunks[:, 1] = rng.uniform(0.0, 1.0, n_chunks)
        self._falling_chunks[:, 2] = rng.uniform(0.32, 0.58, n_chunks)
        self._falling_chunks[:, 3] = rng.uniform(0.14, 0.28, n_chunks)
        self._falling_chunks[:, 4] = rng.uniform(0.0, 2.0 * math.pi, n_chunks)
        self._falling_chunks[:, 5] = rng.uniform(2.5, 6.5, n_chunks)
        self._falling_chunks[:, 6] = rng.uniform(-0.32, -0.10, n_chunks)

        # Layer 4b (High-Flying 3D Splash Cubes): pool of 140 cubes whose active erupting
        # count & color flash scale dynamically with audio RMS and high-frequency transients.
        # [x, y, z, vx, vy, vz, size, rot, life]
        n_cubes = 140
        self._splash_cubes = np.zeros((n_cubes, 9), dtype=np.float32)
        self._splash_cubes[:, 1] = -1.0  # dormant until activated by target_splash_cube_count
        init_active = 22
        self._splash_cubes[:init_active, 0] = rng.uniform(-3.0, 3.0, init_active)
        self._splash_cubes[:init_active, 1] = rng.uniform(0.2, 3.2, init_active)
        self._splash_cubes[:init_active, 2] = rng.uniform(18.8, 20.8, init_active)
        self._splash_cubes[:init_active, 3] = rng.uniform(-2.2, 2.2, init_active)
        self._splash_cubes[:init_active, 4] = rng.uniform(4.2, 7.6, init_active)
        self._splash_cubes[:init_active, 5] = rng.uniform(-3.0, -0.5, init_active)
        self._splash_cubes[:init_active, 6] = rng.uniform(0.11, 0.24, init_active)
        self._splash_cubes[:init_active, 7] = rng.uniform(0.0, 2.0 * math.pi, init_active)
        self._splash_cubes[:init_active, 8] = rng.uniform(0.25, 1.0, init_active)

        # Billowing water vapor clouds rising from lower third of falls & rolling across basin
        # [x, y, z, phase, scale]
        self._mist_plumes = np.array(
            [
                [-4.8, 0.9, 19.2, 0.0, 1.55],
                [-2.6, 1.5, 20.1, 0.8, 1.75],
                [-0.8, 1.8, 20.3, 1.6, 1.85],
                [1.0, 1.7, 20.2, 2.4, 1.85],
                [2.8, 1.4, 19.9, 3.2, 1.70],
                [4.9, 1.0, 19.0, 4.0, 1.50],
                [-3.2, 3.4, 20.0, 0.5, 1.60],
                [0.0, 3.8, 20.2, 1.9, 1.75],
                [3.1, 3.3, 19.8, 3.5, 1.60],
                [-4.2, 1.2, 16.5, 1.2, 1.70],
                [-1.2, 1.1, 15.8, 2.7, 1.80],
                [1.8, 1.2, 16.2, 4.4, 1.75],
                [4.4, 1.1, 15.6, 5.3, 1.65],
                [-2.4, 2.2, 13.0, 0.9, 1.75],
                [2.2, 2.0, 12.6, 3.8, 1.75],
                [0.0, 1.6, 10.5, 5.1, 1.85],
            ],
            dtype=np.float32,
        )

    def _draw_sky_backdrop(  # pylint: disable=too-many-locals
        self, sun_power: float, outro_fade: float
    ) -> None:
        """Render atmospheric cloud-forest sky gradient directly onto self.surf."""
        top_r = _lerp(14.0, 32.0, sun_power) * outro_fade
        top_g = _lerp(28.0, 62.0, sun_power) * outro_fade
        top_b = _lerp(36.0, 74.0, sun_power) * outro_fade

        hor_r = _lerp(38.0, 134.0, sun_power) * outro_fade
        hor_g = _lerp(66.0, 152.0, sun_power) * outro_fade
        hor_b = _lerp(72.0, 126.0, sun_power) * outro_fade

        bands = 40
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
        """Animate gentle basin water ripples (1x + bass RMS) & subtle Layer-1 sheet wave."""
        verts = self.base_verts.copy()

        w_idx = self.mesh.water_v_idx
        wx = verts[w_idx, 0]
        wz = verts[w_idx, 2]
        amp = 0.05 + 0.14 * bass_rms
        phase = beat_1x * math.pi * 2.0
        verts[w_idx, 1] = amp * (
            np.sin(wz * 0.72 - phase) * 0.65 + np.cos(wx * 0.85 + phase * 0.5) * 0.35
        )

        # Gentle continuous wave on Layer-1 waterfall base sheet (no jagged distortion)
        f_idx = self.mesh.fall_v_idx
        f_u = self.mesh.fall_v_u
        fx = verts[f_idx, 0]
        flow_wave = np.sin(f_u * 9.0 - t_sec * 8.0 + fx * 0.8)
        verts[f_idx, 2] += (0.06 + 0.06 * bass_rms) * flow_wave
        return verts

    def _update_crest_foam(
        self, dt: float, drums_raw: float, neuro_raw: float
    ) -> None:
        """Advance tumbling white-water crest clusters along outer left/right lip & flanks."""
        churn_boost = 1.0 + 0.40 * neuro_raw + 0.30 * drums_raw
        cu = self._crest_foam_clusters[:, 2]
        # Slower bubbling roll at the lip (cu < 0.32), accelerating down the outer flanks
        accel = np.where(cu < 0.32, 0.65, 0.85 + 1.45 * (cu - 0.32))
        self._crest_foam_clusters[:, 2] = (
            cu + self._crest_foam_clusters[:, 3] * accel * dt * churn_boost
        ) % 1.0
        self._crest_foam_clusters[:, 5] += (
            self._crest_foam_clusters[:, 6] * dt * (0.9 + 0.35 * drums_raw)
        )

    def _update_drops(  # pylint: disable=too-many-arguments,too-many-positional-arguments,too-many-locals
        self,
        dt: float,
        drums_raw: float,
        bass_raw: float,
        neuro_raw: float,
        high_raw: float,
        flash_intensity: float,
    ) -> None:
        """Step 3D falling water chunks & music-reactive count of erupting 3D splash cubes."""
        # 1) 3D falling chunks accelerate down the waterfall curtain under gravity
        fall_boost = 1.0 + 0.55 * neuro_raw + 0.35 * drums_raw
        u_cur = self._falling_chunks[:, 1]
        self._falling_chunks[:, 1] = (
            u_cur + self._falling_chunks[:, 2] * (0.45 + 1.35 * u_cur) * dt * fall_boost
        ) % 1.0
        self._falling_chunks[:, 4] += self._falling_chunks[:, 5] * dt

        # 2) High-flying 3D splash cubes: active count scales directly with RMS & high transients
        burst_drive = max(drums_raw, high_raw, neuro_raw * 0.85, flash_intensity * 0.90)
        active = self._splash_cubes[:, 8] > 0.0
        if np.any(active):
            self._splash_cubes[active, 0] += self._splash_cubes[active, 3] * dt
            self._splash_cubes[active, 1] += self._splash_cubes[active, 4] * dt
            self._splash_cubes[active, 2] += self._splash_cubes[active, 5] * dt
            self._splash_cubes[active, 4] -= 9.6 * dt  # crisp ballistic arc gravity
            self._splash_cubes[active, 7] += (4.6 + 2.2 * flash_intensity) * dt
            self._splash_cubes[active, 8] -= dt * (0.68 + 0.35 * burst_drive)

        expired = (self._splash_cubes[:, 8] <= 0.0) | (self._splash_cubes[:, 1] < -0.15)
        self._splash_cubes[expired, 8] = 0.0

        active_now = self._splash_cubes[:, 8] > 0.0
        n_active = int(np.sum(active_now))
        target_n = target_splash_cube_count(
            drums_raw,
            bass_raw,
            high_raw,
            flash_intensity,
            min_cubes=18,
            max_cubes=int(self._splash_cubes.shape[0]),
        )
        n_to_spawn = max(0, target_n - n_active)
        if n_to_spawn > 0:
            dormant_idx = np.nonzero(~active_now)[0]
            spawn_idx = dormant_idx[: min(n_to_spawn, dormant_idx.size)]
            n_sp = int(spawn_idx.size)
            if n_sp > 0:
                # Launch speed yields apex y = vy^2 / (2 * 9.6) -> 2.4 to 5.0 units (>= 2x H)
                vy_lo = 6.2 + 1.5 * burst_drive
                vy_hi = 8.4 + 2.4 * burst_drive
                self._splash_cubes[spawn_idx, 0] = self._rng.uniform(-3.0, 3.0, n_sp)
                self._splash_cubes[spawn_idx, 1] = self._rng.uniform(0.15, 0.85, n_sp)
                self._splash_cubes[spawn_idx, 2] = self._rng.uniform(19.6, 20.9, n_sp)
                self._splash_cubes[spawn_idx, 3] = self._rng.uniform(-2.7, 2.7, n_sp)
                self._splash_cubes[spawn_idx, 4] = self._rng.uniform(vy_lo, vy_hi, n_sp)
                self._splash_cubes[spawn_idx, 5] = self._rng.uniform(-3.5, -0.6, n_sp)
                self._splash_cubes[spawn_idx, 6] = self._rng.uniform(0.11, 0.25, n_sp)
                self._splash_cubes[spawn_idx, 7] = self._rng.uniform(0.0, 2.0 * math.pi, n_sp)
                self._splash_cubes[spawn_idx, 8] = self._rng.uniform(0.65, 1.0, n_sp)

    def _project_point(  # pylint: disable=too-many-arguments,too-many-positional-arguments
        self,
        pt: np.ndarray,
        cam_pos: np.ndarray,
        right: np.ndarray,
        up: np.ndarray,
        fwd: np.ndarray,
    ) -> tuple[float, float, float] | None:
        rel = pt - cam_pos
        cz = float(np.dot(rel, fwd))
        if cz < Z_NEAR:
            return None
        cx = float(np.dot(rel, right))
        cy = float(np.dot(rel, up))
        fov_scale = float(self.w) * 0.72
        sx = self.w * 0.5 + (cx / cz) * fov_scale
        sy = self.h * 0.5 - (cy / cz) * fov_scale
        return sx, sy, cz

    def _draw_waterfall_flow_layer(  # pylint: disable=too-many-arguments,too-many-positional-arguments,too-many-locals,too-many-statements
        self,
        cam_pos: np.ndarray,
        right: np.ndarray,
        up: np.ndarray,
        fwd: np.ndarray,
        sun_power: float,
        energy: float,
        outro_fade: float,
    ) -> None:
        """Layer 2: Longitudinal turquoise-cyan central flow ribbons & outer foam streaks."""
        fov_scale = float(self.w) * 0.72
        hw, hh = self.w * 0.5, self.h * 0.5
        n_seg = 16
        for idx_s, (fx_c, hw_f, spd, ph0, a_w, is_dark) in enumerate(self._flow_strips):
            z_off = -0.07 - 0.010 * idx_s
            scroll = (self._flow_phase * spd + ph0) % 1.0
            y_top_c = _waterfall_crest_y(fx_c)
            is_central = abs(fx_c) < 0.52
            for seg_i in range(n_seg):
                # Central ribbons begin up along the convex rounded lip (u_ext in [-0.14, 1.0])
                u_start = -0.14 if is_central else 0.0
                u0 = _lerp(u_start, 1.0, seg_i / float(n_seg))
                u1 = _lerp(u_start, 1.0, (seg_i + 1) / float(n_seg))
                u_mid = 0.5 * (u0 + u1)
                # Crisp readable downward-scrolling longitudinal streaks
                wave = (0.5 + 0.5 * math.sin((u_mid - scroll) * 2.0 * math.pi * 2.5)) ** 1.35
                crest_boost = 0.42 * math.exp(-((max(0.0, u_mid) / 0.22) ** 2))
                edge_fade = 1.0 - 0.42 * (fx_c * fx_c)
                if is_dark:
                    alpha = int(np.clip((38.0 + 48.0 * (1.0 - wave)) * a_w * outro_fade, 0, 118))
                else:
                    alpha = int(
                        np.clip(
                            (34.0 + 104.0 * wave + 38.0 * crest_boost + 26.0 * energy)
                            * a_w
                            * edge_fade
                            * outro_fade,
                            0,
                            190,
                        )
                    )
                if alpha < 8:
                    continue

                def _ribbon_pt(
                    u_val: float, fx_edge: float, y_top_val: float, z_off_val: float
                ) -> np.ndarray:
                    if u_val < 0.0:
                        s_c = _clamp01(1.0 + u_val / 0.14)
                        dy_b, dz_b = _waterfall_crest_bend(s_c, fx_edge)
                        w_c = _waterfall_half_width(0.0) * (0.86 + 0.14 * s_c)
                        return np.array(
                            [
                                fx_edge * w_c,
                                y_top_val + dy_b,
                                _waterfall_surface_z(0.0, fx_edge) + dz_b + z_off_val,
                            ],
                            dtype=np.float32,
                        )
                    w_c = _waterfall_half_width(u_val)
                    return np.array(
                        [
                            fx_edge * w_c,
                            _lerp(y_top_val, -0.35, u_val),
                            _waterfall_surface_z(u_val, fx_edge) + z_off_val,
                        ],
                        dtype=np.float32,
                    )

                xl0, xr0 = max(-1.0, fx_c - hw_f), min(1.0, fx_c + hw_f)
                quad_world = (
                    _ribbon_pt(u0, xl0, y_top_c, z_off),
                    _ribbon_pt(u0, xr0, y_top_c, z_off),
                    _ribbon_pt(u1, xr0, y_top_c, z_off),
                    _ribbon_pt(u1, xl0, y_top_c, z_off),
                )
                pts_2d: list[tuple[int, int]] = []
                ok = True
                for pw in quad_world:
                    rel = pw - cam_pos
                    cz = float(np.dot(rel, fwd))
                    if cz < Z_NEAR:
                        ok = False
                        break
                    sx = hw + (float(np.dot(rel, right)) / cz) * fov_scale
                    sy = hh - (float(np.dot(rel, up)) / cz) * fov_scale
                    pts_2d.append((int(sx), int(sy)))
                if not ok:
                    continue

                if is_dark:
                    col_strip = (16, 62, 86, alpha)
                elif is_central:
                    # Distinct laminar turquoise-to-cyan longitudinal central ribbons
                    u_pos = _clamp01(u_mid)
                    r_raw = _lerp(66.0, 148.0, u_pos) + 46.0 * wave + 14.0 * sun_power
                    g_raw = _lerp(186.0, 224.0, u_pos) + 28.0 * wave + 10.0 * sun_power
                    r_c = int(np.clip(r_raw, 0, 255))
                    g_c = int(np.clip(g_raw, 0, 255))
                    b_c = int(np.clip(_lerp(214.0, 242.0, u_pos) + 14.0 * wave, 0, 255))
                    col_strip = (r_c, g_c, b_c, alpha)
                else:
                    # Brighter aerated white-cyan foam along outer flanks
                    r_c = int(np.clip(208.0 + 44.0 * wave + 18.0 * sun_power, 0, 255))
                    g_c = int(np.clip(238.0 + 17.0 * wave + 10.0 * sun_power, 0, 255))
                    b_c = int(np.clip(246.0 + 9.0 * wave, 0, 255))
                    col_strip = (r_c, g_c, b_c, alpha)
                self.pg.draw.polygon(self.overlay, col_strip, pts_2d)

    def _draw_basin_ripple_highlights(  # pylint: disable=too-many-arguments,too-many-positional-arguments,too-many-locals
        self,
        cam_pos: np.ndarray,
        right: np.ndarray,
        up: np.ndarray,
        fwd: np.ndarray,
        t_sec: float,
        sun_power: float,
        bass_rms: float,
        outro_fade: float,
    ) -> None:
        """Render soft horizontal ripple highlights & concentric splash rings on basin water."""
        # 7 animated bright-cyan/white concentric ripple rings expanding across pool surface
        for r_i in range(7):
            phase = (t_sec * 0.46 + r_i / 7.0) % 1.0
            rad_x = 2.4 + 5.2 * phase
            rad_z = 0.7 + 3.2 * phase
            alpha = int(np.clip((1.0 - phase) * (112.0 + 44.0 * bass_rms) * outro_fade, 0, 155))
            if alpha < 6:
                continue
            ring_pts: list[tuple[int, int]] = []
            for k in range(16):
                ang = k * (math.pi / 15.0)
                px = math.cos(ang) * rad_x
                pz = 20.6 - math.sin(ang) * rad_z
                proj = self._project_point(
                    np.array([px, 0.04, pz], dtype=np.float32), cam_pos, right, up, fwd
                )
                if proj is not None:
                    ring_pts.append((int(proj[0]), int(proj[1])))
            if len(ring_pts) >= 2:
                self.pg.draw.lines(self.overlay, (226, 248, 255, alpha), False, ring_pts, 2)

        # Soft horizontal water shimmer highlights across basin
        for h_i in range(12):
            z_line = 2.5 + h_i * 1.55 + 0.35 * math.sin(t_sec * 1.4 + h_i)
            span = 2.4 + 1.8 * math.sin(h_i * 0.9 + t_sec * 0.7)
            x_off = 0.9 * math.sin(h_i * 1.7 + t_sec * 0.5)
            p_a = self._project_point(
                np.array([x_off - span, 0.03, z_line], dtype=np.float32), cam_pos, right, up, fwd
            )
            p_b = self._project_point(
                np.array([x_off + span, 0.03, z_line], dtype=np.float32), cam_pos, right, up, fwd
            )
            if p_a is not None and p_b is not None:
                a_hl = int(np.clip((28.0 + 36.0 * sun_power + 16.0 * bass_rms) * outro_fade, 0, 78))
                self.pg.draw.line(
                    self.overlay,
                    (195, 228, 238, a_hl),
                    (int(p_a[0]), int(p_a[1])),
                    (int(p_b[0]), int(p_b[1])),
                    1,
                )

    def _draw_splash_and_mist_plumes(  # pylint: disable=too-many-arguments,too-many-positional-arguments,too-many-locals
        self,
        cam_pos: np.ndarray,
        right: np.ndarray,
        up: np.ndarray,
        fwd: np.ndarray,
        t_sec: float,
        fog_density: float,
        bass_rms: float,
        outro_fade: float,
    ) -> None:
        """Layer 3 (Splash Puffs) + Soft Drifting Cloud Plumes (no hard horizontal bands)."""
        # 1. Soft vertical/depth mist gradient near horizon & gorge floor
        grad_top = int(self.h * 0.42)
        grad_h = self.h - grad_top
        max_a = int(np.clip((18.0 + 44.0 * fog_density) * outro_fade, 0, 72))
        if max_a > 2 and grad_h > 4:
            strips = 18
            sh = max(1, grad_h // strips)
            for i in range(strips):
                u = i / float(strips - 1)
                # Bell-shaped vertical mist veil peaking gently in lower mid-frame
                a_s = int(max_a * math.sin(u * math.pi) ** 1.3)
                if a_s > 1:
                    self.pg.draw.rect(
                        self.overlay,
                        (164, 198, 202, a_s),
                        (0, grad_top + i * sh, self.w, sh + 1),
                    )

        # 2. Billowing water vapor clouds rising slowly from lower third & rolling over basin
        for pl in self._mist_plumes:
            rise_cycle = (t_sec * 0.14 + float(pl[3]) * 0.16) % 1.0
            px = float(pl[0]) + 1.05 * math.sin(t_sec * 0.24 + float(pl[3]))
            py = float(pl[1]) + 1.35 * rise_cycle + 0.18 * bass_rms
            pz = float(pl[2]) - 1.15 * rise_cycle
            proj = self._project_point(
                np.array([px, py, pz], dtype=np.float32), cam_pos, right, up, fwd
            )
            if proj is None:
                continue
            sx, sy, cz = proj
            pulse = 1.0 + 0.10 * math.sin(t_sec * 1.1 + float(pl[3])) + 0.08 * bass_rms
            diam = int(np.clip((float(pl[4]) * pulse * 1950.0) / cz, 34, 285))
            spr = self.pg.transform.smoothscale(self._mist_plume_sprite, (diam, int(diam * 0.72)))
            billow_env = math.sin(rise_cycle * math.pi)
            raw_vp = (95.0 + 115.0 * fog_density) * (0.45 + 0.55 * billow_env) * outro_fade
            a_vp = int(np.clip(raw_vp, 14, 215))
            spr.set_alpha(a_vp)
            self.overlay.blit(spr, (int(sx - diam * 0.5), int(sy - diam * 0.36)))

        # 3. Layer 3 (Splash Layer): billowy foam puffs anchored directly at the impact seam
        for pf in self._splash_puffs:
            phase = float(pf[3]) + t_sec * 1.4
            px = float(pf[0]) + 0.32 * math.sin(phase * 0.7)
            py = float(pf[1]) + 0.26 * (0.5 + 0.5 * math.sin(phase)) + 0.18 * bass_rms
            pz = float(pf[2]) - 0.35 * (0.5 + 0.5 * math.cos(phase * 0.8))
            proj = self._project_point(
                np.array([px, py, pz], dtype=np.float32), cam_pos, right, up, fwd
            )
            if proj is None:
                continue
            sx, sy, cz = proj
            diam = int(np.clip((float(pf[4]) * (780.0 + 180.0 * bass_rms)) / cz, 18, 150))
            spr = self.pg.transform.smoothscale(self._splash_puff_sprite, (diam, int(diam * 0.78)))
            spr.set_alpha(int(np.clip((155.0 + 60.0 * bass_rms) * outro_fade, 30, 220)))
            self.overlay.blit(spr, (int(sx - diam * 0.5), int(sy - diam * 0.39)))

    def _draw_crest_foam_clusters(  # pylint: disable=too-many-arguments,too-many-positional-arguments,too-many-locals,too-many-statements
        self,
        cam_pos: np.ndarray,
        right: np.ndarray,
        up: np.ndarray,
        fwd: np.ndarray,
        drums_raw: float,
        outro_fade: float,
    ) -> None:
        """Render tumbling multi-faceted white/pale-cyan 3D foam clusters on left/right crest."""
        fov_scale = float(self.w) * 0.72
        hw, hh = self.w * 0.5, self.h * 0.5
        tris: list[tuple[float, tuple[int, int, int], tuple[tuple[int, int], ...]]] = []

        def _cam_proj(pt: np.ndarray) -> tuple[float, float, float] | None:
            rel_p = pt - cam_pos
            cz = float(np.dot(rel_p, fwd))
            if cz < Z_NEAR:
                return None
            sx = hw + (float(np.dot(rel_p, right)) / cz) * fov_scale
            sy = hh - (float(np.dot(rel_p, up)) / cz) * fov_scale
            return sx, sy, cz

        for cl in self._crest_foam_clusters:
            side = float(cl[0])
            lane_f = float(cl[1])
            cu = float(cl[2])
            # Feather inner foam clusters slightly smaller for a smooth transition into the shelf
            inner_taper = 0.72 + 0.28 * _smoothstep(0.0, 0.32, lane_f)
            sz = float(cl[4]) * inner_taper * (1.0 - 0.30 * max(0.0, (cu - 0.65) / 0.35))
            rot = float(cl[5])
            z_jit = float(cl[7])
            seed_v = float(cl[8])

            frac_x = side * _lerp(0.44, 1.04, lane_f)
            fx_clamped = max(-1.0, min(1.0, frac_x))
            y_top = _waterfall_crest_y(fx_clamped)

            if cu < 0.32:
                # Churning & bubbling right over the outer cliff-edge rocks at the lip
                s_lip = cu / 0.32
                dy_b, dz_b = _waterfall_crest_bend(s_lip, fx_clamped)
                hop = (0.16 + 0.14 * drums_raw) * math.sin(s_lip * math.pi)
                w_lip = _waterfall_half_width(0.0) * (0.88 + 0.12 * s_lip)
                px = frac_x * w_lip + side * 0.08 * math.sin(rot * 0.7)
                py = y_top + dy_b + hop
                pz = _waterfall_surface_z(0.0, fx_clamped) + dz_b - 0.16 + z_jit
            else:
                # Tumbling & rolling downward along the left/right outer flanks into drops
                flank_t = (cu - 0.32) / 0.68
                u_y = (flank_t ** 1.25) * 0.38
                px = frac_x * _waterfall_half_width(u_y) + side * (0.14 * flank_t)
                py = _lerp(y_top, -0.7, u_y)
                pz = _waterfall_surface_z(u_y, fx_clamped) - 0.22 - 0.14 * flank_t + z_jit

            # Build irregular 5-vertex multi-faceted low-poly bipyramid/pyramid cluster
            sa = math.sin(rot)
            tilt = 0.45 * math.sin(rot * 0.6 + seed_v * 6.28)
            ct, st = math.cos(tilt), math.sin(tilt)
            cen = np.array([px, py, pz], dtype=np.float32)

            v_top = cen + np.array(
                [sa * sz * 0.35, sz * (1.10 + 0.25 * seed_v), st * sz * 0.35],
                dtype=np.float32,
            )
            v_bot = cen + np.array([-sa * sz * 0.30, -sz * 0.85, -st * sz * 0.25], dtype=np.float32)
            eq_pts = []
            for k in range(3):
                ang = rot + k * (2.0 * math.pi / 3.0) + seed_v * 0.8
                r_k = sz * (0.85 + 0.30 * ((k + int(seed_v * 5)) % 2))
                ex = math.cos(ang) * r_k
                ez = math.sin(ang) * r_k * ct
                ey = math.sin(ang) * r_k * st * 0.6
                eq_pts.append(cen + np.array([ex, ey, ez], dtype=np.float32))

            p_top = _cam_proj(v_top)
            p_bot = _cam_proj(v_bot)
            p_eq = [_cam_proj(ep) for ep in eq_pts]
            if p_top is None or p_bot is None or any(p is None for p in p_eq):
                continue

            # Crisp white and pale-cyan multi-faceted shading
            facet_cols = (
                (int(246 * outro_fade), int(253 * outro_fade), int(255 * outro_fade)),
                (int(218 * outro_fade), int(244 * outro_fade), int(253 * outro_fade)),
                (int(184 * outro_fade), int(230 * outro_fade), int(246 * outro_fade)),
            )
            for k in range(3):
                p_a = p_eq[k]
                p_b = p_eq[(k + 1) % 3]
                assert p_a is not None and p_b is not None
                z_up = (p_top[2] + p_a[2] + p_b[2]) / 3.0
                z_dn = (p_bot[2] + p_a[2] + p_b[2]) / 3.0
                tri_up = (
                    (int(p_top[0]), int(p_top[1])),
                    (int(p_a[0]), int(p_a[1])),
                    (int(p_b[0]), int(p_b[1])),
                )
                tri_dn = (
                    (int(p_bot[0]), int(p_bot[1])),
                    (int(p_a[0]), int(p_a[1])),
                    (int(p_b[0]), int(p_b[1])),
                )
                tris.append((z_up, facet_cols[k], tri_up))
                tris.append((z_dn + 0.01, facet_cols[(k + 1) % 3], tri_dn))

        tris.sort(key=lambda item: -item[0])
        draw_poly = self.pg.draw.polygon
        for _, col_p, pts_p in tris:
            draw_poly(self.surf, col_p, pts_p)

    def _draw_drops_layer(  # pylint: disable=too-many-arguments,too-many-positional-arguments,too-many-locals,too-many-statements
        self,
        cam_pos: np.ndarray,
        right: np.ndarray,
        up: np.ndarray,
        fwd: np.ndarray,
        flash_intensity: float,
        outro_fade: float,
    ) -> None:
        """Layer 4: Music-reactive color-flashing 3D falling chunks & erupting 3D splash cubes."""
        fov_scale = float(self.w) * 0.72
        hw, hh = self.w * 0.5, self.h * 0.5
        tris_3d: list[tuple[float, tuple[int, int, int], tuple[tuple[int, int], ...]]] = []

        def _cam_proj(pt: np.ndarray) -> tuple[float, float, float] | None:
            rel_p = pt - cam_pos
            cz = float(np.dot(rel_p, fwd))
            if cz < Z_NEAR:
                return None
            sx = hw + (float(np.dot(rel_p, right)) / cz) * fov_scale
            sy = hh - (float(np.dot(rel_p, up)) / cz) * fov_scale
            return sx, sy, cz

        # Precompute transient-driven particle colors (electric white-cyan / light bright blue
        # on hits, smoothly morphing to darker deep aquatic blue/teal as transients decay)
        c_chunk_a = particle_flash_color(flash_intensity, variant=0.15, outro_fade=outro_fade)
        c_chunk_b = particle_flash_color(flash_intensity, variant=0.78, outro_fade=outro_fade)

        # 1) 3D Tumbling Water Chunks (elongated tetrahedrons) falling down the curtain
        for ch in self._falling_chunks:
            fx, u_y, sz = float(ch[0]), float(ch[1]), float(ch[3])
            rot, z_jit = float(ch[4]), float(ch[6])
            px = fx * _waterfall_half_width(u_y)
            py = _lerp(_waterfall_crest_y(max(-1.0, min(1.0, fx))), 0.1, u_y)
            pz = _waterfall_surface_z(u_y, max(-1.0, min(1.0, fx))) + z_jit
            ca, sa = math.cos(rot), math.sin(rot)
            # 4 vertices of an elongated tumbling 3D tetrahedron
            v_top = np.array([px + sa * sz * 0.4, py + sz * 1.45, pz], dtype=np.float32)
            v_b0 = np.array([px + ca * sz, py - sz * 0.9, pz + sa * sz], dtype=np.float32)
            v_b1 = np.array([px - ca * sz, py - sz * 0.9, pz - sa * sz], dtype=np.float32)
            v_b2 = np.array([px - sa * sz * 0.7, py - sz * 0.6, pz + ca * sz], dtype=np.float32)
            p_t = _cam_proj(v_top)
            p_0 = _cam_proj(v_b0)
            p_1 = _cam_proj(v_b1)
            p_2 = _cam_proj(v_b2)
            if p_t is None or p_0 is None or p_1 is None or p_2 is None:
                continue
            z_avg = (p_t[2] + p_0[2] + p_1[2]) / 3.0
            tri_a = (
                (int(p_t[0]), int(p_t[1])),
                (int(p_0[0]), int(p_0[1])),
                (int(p_1[0]), int(p_1[1])),
            )
            tri_b = (
                (int(p_t[0]), int(p_t[1])),
                (int(p_1[0]), int(p_1[1])),
                (int(p_2[0]), int(p_2[1])),
            )
            tris_3d.append((z_avg, c_chunk_a, tri_a))
            tris_3d.append((z_avg + 0.01, c_chunk_b, tri_b))

        # 2) High-Flying 3D Splash Cubes erupting >= 2x pyramid height around splash zone
        for cb in self._splash_cubes:
            life = float(cb[8])
            if life <= 0.0:
                continue
            px, py, pz = float(cb[0]), float(cb[1]), float(cb[2])
            if py < -0.05:
                continue
            hs, rot = float(cb[6]), float(cb[7])
            ca, sa = math.cos(rot), math.sin(rot)
            # Build 8 corners of a tumbling 3D cube (Y-axis + slight X-tilt rotation)
            rx_v = np.array([ca * hs, sa * hs * 0.35, sa * hs], dtype=np.float32)
            ry_v = np.array([-sa * hs * 0.35, hs, ca * hs * 0.25], dtype=np.float32)
            rz_v = np.array([-sa * hs, -ca * hs * 0.25, ca * hs], dtype=np.float32)
            cen = np.array([px, py, pz], dtype=np.float32)
            corners = (
                cen - rx_v - ry_v - rz_v,
                cen + rx_v - ry_v - rz_v,
                cen + rx_v + ry_v - rz_v,
                cen - rx_v + ry_v - rz_v,
                cen - rx_v - ry_v + rz_v,
                cen + rx_v - ry_v + rz_v,
                cen + rx_v + ry_v + rz_v,
                cen - rx_v + ry_v + rz_v,
            )
            proj_c = [_cam_proj(c_pt) for c_pt in corners]
            if any(p is None for p in proj_c):
                continue
            # Render 3 visible cube faces with transient-driven electric flash -> deep teal morph
            fade_c = outro_fade * (0.60 + 0.40 * min(1.0, life * 1.4))
            c_f0 = particle_flash_color(flash_intensity, variant=0.00, outro_fade=fade_c)
            c_f1 = particle_flash_color(flash_intensity, variant=0.45, outro_fade=fade_c)
            c_f2 = particle_flash_color(flash_intensity, variant=0.88, outro_fade=fade_c)
            cube_faces = (
                ((0, 1, 2, 3), c_f0),
                ((3, 2, 6, 7), c_f1),
                ((1, 5, 6, 2), c_f2),
            )
            for (i0, i1, i2, i3), col_q in cube_faces:
                q0, q1, q2, q3 = proj_c[i0], proj_c[i1], proj_c[i2], proj_c[i3]
                assert q0 is not None and q1 is not None and q2 is not None and q3 is not None
                zq = 0.25 * (q0[2] + q1[2] + q2[2] + q3[2])
                quad_pts = (
                    (int(q0[0]), int(q0[1])),
                    (int(q1[0]), int(q1[1])),
                    (int(q2[0]), int(q2[1])),
                    (int(q3[0]), int(q3[1])),
                )
                tris_3d.append((zq, col_q, quad_pts))

        tris_3d.sort(key=lambda item: -item[0])
        draw_poly = self.pg.draw.polygon
        for _, col_p, pts_p in tris_3d:
            draw_poly(self.surf, col_p, pts_p)

    def _draw_feathered_sun_rays(  # pylint: disable=too-many-locals
        self, t_sec: float, sun_power: float, bass_rms: float, outro_fade: float
    ) -> None:
        """Multi-layered narrow feathered canopy sun rays blending into haze."""
        base_a = (8.0 + 28.0 * sun_power + 8.0 * bass_rms) * outro_fade
        if base_a < 2.5:
            return
        # 5 nested concentric width/alpha layers per shaft for soft Gaussian-like edges
        feathers = (
            (1.90, 0.16),
            (1.45, 0.24),
            (1.05, 0.34),
            (0.68, 0.44),
            (0.36, 0.52),
        )
        for s_i in range(4):
            x_center = self.w * (0.22 + 0.19 * s_i) + 14.0 * math.sin(t_sec * 0.22 + s_i * 1.3)
            base_w = self.w * (0.036 + 0.010 * (s_i % 2))
            slant = self.w * 0.20
            for w_mult, a_mult in feathers:
                hw_top = base_w * w_mult * 0.5
                hw_bot = hw_top * 2.15
                alpha = int(np.clip(base_a * a_mult, 1, 38))
                poly = (
                    (int(x_center - hw_top), 0),
                    (int(x_center + hw_top), 0),
                    (int(x_center - slant + hw_bot), self.h),
                    (int(x_center - slant - hw_bot), self.h),
                )
                self.pg.draw.polygon(self.overlay, (242, 234, 192, alpha), poly)

    def _draw_animated_splash_pyramids(  # pylint: disable=too-many-arguments,too-many-positional-arguments,too-many-locals
        self,
        cam_pos: np.ndarray,
        right: np.ndarray,
        up: np.ndarray,
        fwd: np.ndarray,
        t_sec: float,
        drums_raw: float,
        neuro_raw: float,
        high_raw: float,
        outro_fade: float,
    ) -> None:
        """Render snappy music-reactive 4 main splash pyramids + 7 secondary emerging mounds."""
        fov_scale = float(self.w) * 0.72
        hw, hh = self.w * 0.5, self.h * 0.5
        tris: list[tuple[float, tuple[int, int, int], tuple[tuple[int, int], ...]]] = []

        def _cam_pt(pt: np.ndarray) -> np.ndarray:
            rel_p = pt - cam_pos
            return np.array(
                [float(np.dot(rel_p, right)), float(np.dot(rel_p, up)), float(np.dot(rel_p, fwd))],
                dtype=np.float32,
            )

        def _append_pyramid(  # pylint: disable=too-many-arguments,too-many-positional-arguments
            cx: float,
            cz: float,
            y_base: float,
            peak_xyz: tuple[float, float, float],
            rad_xz: tuple[float, float],
            rot_ang: float,
            col_rgb: tuple[int, int, int],
        ) -> None:
            apex = np.array(peak_xyz, dtype=np.float32)
            rad_x, rad_z = rad_xz
            ring = [
                np.array(
                    [
                        cx + rad_x * math.cos(rot_ang + s_i * (2.0 * math.pi / 5.0)),
                        y_base,
                        cz + rad_z * math.sin(rot_ang + s_i * (2.0 * math.pi / 5.0)),
                    ],
                    dtype=np.float32,
                )
                for s_i in range(5)
            ]
            cv0 = _cam_pt(apex)
            if cv0[2] < Z_NEAR:
                return
            for s_i in range(5):
                cv1 = _cam_pt(ring[s_i])
                cv2 = _cam_pt(ring[(s_i + 1) % 5])
                if cv1[2] < Z_NEAR or cv2[2] < Z_NEAR:
                    continue
                z_m = (float(cv0[2]) + float(cv1[2]) + float(cv2[2])) / 3.0
                shade = 0.86 + 0.14 * math.sin(s_i * 1.2 + 0.5)
                c_sh = (
                    int(np.clip(col_rgb[0] * shade * outro_fade, 0, 248)),
                    int(np.clip(col_rgb[1] * shade * outro_fade, 0, 252)),
                    int(np.clip(col_rgb[2] * shade * outro_fade, 0, 255)),
                )
                pts = (
                    (
                        int(hw + (cv0[0] / cv0[2]) * fov_scale),
                        int(hh - (cv0[1] / cv0[2]) * fov_scale),
                    ),
                    (
                        int(hw + (cv1[0] / cv1[2]) * fov_scale),
                        int(hh - (cv1[1] / cv1[2]) * fov_scale),
                    ),
                    (
                        int(hw + (cv2[0] / cv2[2]) * fov_scale),
                        int(hh - (cv2[1] / cv2[2]) * fov_scale),
                    ),
                )
                tris.append((z_m, c_sh, pts))

        # 4 main churning splash pyramids: snappy punchy vertical pops & brisk irregular wobble
        for idx_m, (mx, mz, rx, mh, rz, ph, spd) in enumerate(self._main_splash_pyramids):
            ang_fast = t_sec * (spd * 3.8) + ph
            pop = (
                0.18 * math.sin(ang_fast)
                + 0.12 * math.sin(ang_fast * 1.9 + idx_m)
                + 0.52 * drums_raw
                + 0.36 * high_raw
            )
            sway_x = (0.16 + 0.22 * neuro_raw) * math.sin(ang_fast * 0.85 + 0.7 * idx_m)
            tilt_x = (0.24 + 0.32 * neuro_raw) * math.cos(ang_fast * 1.35 + idx_m)
            tilt_z = (0.18 + 0.24 * drums_raw) * math.sin(ang_fast * 1.15)
            sc = 0.90 + 0.14 * math.sin(ang_fast * 1.25) + 0.16 * drums_raw
            col_m = (206 + (idx_m % 2) * 14, 236 + (idx_m % 2) * 8, 248)
            _append_pyramid(
                mx + sway_x,
                mz,
                -0.18,
                (mx + sway_x + tilt_x, max(0.32, mh + pop), mz + tilt_z),
                (rx * sc, rz * sc),
                0.4 * idx_m + 0.32 * math.sin(ang_fast * 0.6),
                col_m,
            )

        # 7 secondary emerging/subsiding splash pyramids driven by turbulent drum/neuro energy
        for idx_s, (bx, bz, dx, dz, m_rad, m_h, ph0, cyc) in enumerate(self._sec_splash_pyramids):
            u = ((t_sec / (cyc * 0.65)) + ph0) % 1.0
            emerge = math.sin(u * math.pi) ** 1.15
            if emerge < 0.04:
                continue
            px = bx + dx * u
            pz = bz + dz * u
            rad_cur = m_rad * (0.45 + 0.72 * emerge + 0.18 * drums_raw)
            peak_y = -0.22 + (m_h + 0.24 + 0.38 * drums_raw + 0.25 * high_raw) * emerge
            col_s = (188 + (idx_s % 2) * 14, 226 + (idx_s % 2) * 10, 244)
            _append_pyramid(
                px,
                pz,
                -0.25,
                (px + 0.18 * math.sin(u * math.pi * 4.0 + idx_s), peak_y, pz - 0.14 * emerge),
                (rad_cur, rad_cur * 0.85),
                0.7 * idx_s + u * 1.2,
                col_s,
            )

        tris.sort(key=lambda item: -item[0])
        draw_poly = self.pg.draw.polygon
        for _, c_sh, pts in tris:
            draw_poly(self.surf, c_sh, pts)

    def render_frame(self, frame_idx: int) -> object:  # pylint: disable=too-many-locals,too-many-statements
        """Render a single 3D frame at native resolution and return the Pygame Surface."""
        f = max(0, min(self.audio.total_frames - 1, int(frame_idx)))
        t_sec = f / float(self.audio.fps)
        dt = 1.0 / float(self.audio.fps)

        bar_f = float(self.audio.bar_float[f])
        beat_1x = float(self.audio.beat_1x[f])
        # Strictly photosensitive-safe slow-smoothed envelopes (< 1.5 Hz) for landscape/sky ONLY
        bass_rms = float(self._bass_smooth[f])
        horn_open = float(self._horn_smooth[f])
        high_flux = float(self._high_smooth[f])
        # Raw snappy envelopes driving water geometry, crest foam & 3D drop/splash particles ONLY
        drums_raw = float(self.audio.drums_rms[f])
        bass_raw = float(self.audio.bass_rms[f])
        neuro_raw = float(self.audio.neuro_rms[f])
        high_raw = float(self.audio.high_flux[f])
        flash_intensity = float(self._particle_flash[f])

        # Advance continuous waterfall flow phase (modulated smoothly by track energy)
        energy = _clamp01(0.55 * bass_rms + 0.45 * high_flux)
        self._flow_phase += dt * (0.48 + 0.18 * energy)

        drop_reveal = _smoothstep(39.5, 42.0, bar_f) * (1.0 - _smoothstep(71.5, 77.5, bar_f))
        breakdown_mist = _smoothstep(31.5, 34.0, bar_f) * (1.0 - _smoothstep(39.5, 41.2, bar_f))
        intro_mist = 1.0 - _smoothstep(6.0, 12.0, bar_f)
        outro_fade = 1.0 - 0.72 * _smoothstep(72.5, 78.0, bar_f)

        sun_power = _clamp01(0.18 + 0.62 * drop_reveal + 0.14 * horn_open + 0.06 * bass_rms)
        fog_density = _clamp01(
            0.30 + 0.30 * intro_mist + 0.38 * breakdown_mist - 0.14 * drop_reveal + 0.04 * bass_rms
        )

        self._draw_sky_backdrop(sun_power, outro_fade)

        cam_pos, look_tgt, sec_label = camera_pose_for_bar(bar_f)
        self.last_section = sec_label
        right, up, fwd = _look_at_basis(cam_pos, look_tgt)

        verts = self._animate_vertices(t_sec, beat_1x, bass_rms)

        # Transform vertices to camera space (vectorized NumPy)
        rel = verts - cam_pos[np.newaxis, :]
        cx = rel @ right
        cy = rel @ up
        cz = rel @ fwd
        cam_verts = np.column_stack((cx, cy, cz))

        faces = self.mesh.faces
        z0 = cz[faces[:, 0]]
        z1 = cz[faces[:, 1]]
        z2 = cz[faces[:, 2]]
        # Keep any triangle with at least one vertex in front of Z_NEAR (clipped below)
        any_in = (z0 >= Z_NEAR) | (z1 >= Z_NEAR) | (z2 >= Z_NEAR)

        if np.any(any_in):
            v_idx = np.nonzero(any_in)[0]
            f_vis = faces[v_idx]
            z_avg = (
                np.maximum(z0[v_idx], Z_NEAR)
                + np.maximum(z1[v_idx], Z_NEAR)
                + np.maximum(z2[v_idx], Z_NEAR)
            ) / 3.0

            # Strictly ordered Painter's-algorithm draw passes so cliffs NEVER occlude the falls:
            #   Pass A (0): Flanking gorge cliff walls, basalt crags & canopy (kind in {0, 1})
            #   Pass B (1): Continuous basin water plane (kind == 2)
            #   Pass C (2): Waterfall Base layer (kind == 3, extending cleanly into basin)
            pass_rank = np.where(
                self.mesh.kind[v_idx] == 3,
                2,
                np.where(self.mesh.kind[v_idx] == 2, 1, 0),
            )
            order = np.lexsort((-z_avg, pass_rank))
            v_idx = v_idx[order]
            f_vis = f_vis[order]
            z_avg = z_avg[order]

            fov_scale = float(self.w) * 0.72
            hw, hh = self.w * 0.5, self.h * 0.5

            p0 = verts[f_vis[:, 0]]
            p1 = verts[f_vis[:, 1]]
            p2 = verts[f_vis[:, 2]]
            normals = np.cross(p1 - p0, p2 - p0)
            normals = normals / np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-6)

            sun_dir = _unit(np.array([0.42, 0.80, -0.42], dtype=np.float32))
            ndotl = np.abs(normals @ sun_dir)

            base_col = self.mesh.colors[v_idx]
            f_kind = self.mesh.kind[v_idx]

            fog_r = _lerp(30.0, 114.0, sun_power) * outro_fade
            fog_g = _lerp(52.0, 138.0, sun_power) * outro_fade
            fog_b = _lerp(60.0, 124.0, sun_power) * outro_fade
            fog_col = np.array([fog_r, fog_g, fog_b], dtype=np.float32)

            # Cool blue-grey atmospheric haze for mid-ground & distant mountain ridges
            ridge_haze_col = np.array(
                [
                    _lerp(42.0, 108.0, sun_power) * outro_fade,
                    _lerp(64.0, 134.0, sun_power) * outro_fade,
                    _lerp(78.0, 146.0, sun_power) * outro_fade,
                ],
                dtype=np.float32,
            )

            mid_ridge_mask = f_kind == 4
            far_ridge_mask = f_kind == 5
            # Compress lighting contrast progressively on mid-ground and distant ridges
            eff_ndotl = np.where(
                far_ridge_mask,
                0.58 + 0.22 * ndotl,
                np.where(mid_ridge_mask, 0.42 + 0.50 * ndotl, ndotl),
            )
            fog_t = np.clip((z_avg - 6.0) / max(14.0, 44.0 - 15.0 * fog_density), 0.0, 0.86)
            fog_t = np.where(mid_ridge_mask, np.maximum(fog_t, 0.34), fog_t)
            fog_t = np.where(far_ridge_mask, np.maximum(fog_t, 0.56), fog_t)

            lit_scale = (0.38 + 0.74 * eff_ndotl * (0.65 + 0.48 * sun_power)) * outro_fade
            col_lit = base_col * lit_scale[:, np.newaxis]

            # Zero abrupt rim-light flashes (strictly photosensitive-safe lighting)
            water_mask = f_kind == 2
            fall_mask = f_kind == 3
            water_glow = np.array([18.0, 40.0, 42.0], dtype=np.float32) * (
                sun_power * 0.62 + bass_rms * 0.14
            )
            col_lit = np.where(water_mask[:, np.newaxis], col_lit + water_glow, col_lit)
            col_lit = np.where(
                fall_mask[:, np.newaxis],
                col_lit * (0.96 + 0.24 * sun_power + 0.08 * energy),
                col_lit,
            )

            use_ridge_haze = (mid_ridge_mask | far_ridge_mask)[:, np.newaxis]
            target_fog = np.where(
                use_ridge_haze, ridge_haze_col[np.newaxis, :], fog_col[np.newaxis, :]
            )
            col_final = (
                col_lit * (1.0 - fog_t[:, np.newaxis])
                + target_fog * fog_t[:, np.newaxis]
            )
            col_u8 = np.clip(col_final, 0, 255).astype(np.int32)

            draw_poly = self.pg.draw.polygon
            surf = self.surf
            f0_s, f1_s, f2_s = f_vis[:, 0], f_vis[:, 1], f_vis[:, 2]
            for i in range(f_vis.shape[0]):
                i0, i1, i2 = int(f0_s[i]), int(f1_s[i]), int(f2_s[i])
                c_rgb = (int(col_u8[i, 0]), int(col_u8[i, 1]), int(col_u8[i, 2]))
                cv0, cv1, cv2 = cam_verts[i0], cam_verts[i1], cam_verts[i2]
                if cv0[2] >= Z_NEAR and cv1[2] >= Z_NEAR and cv2[2] >= Z_NEAR:
                    pts = (
                        (
                            int(hw + (cv0[0] / cv0[2]) * fov_scale),
                            int(hh - (cv0[1] / cv0[2]) * fov_scale),
                        ),
                        (
                            int(hw + (cv1[0] / cv1[2]) * fov_scale),
                            int(hh - (cv1[1] / cv1[2]) * fov_scale),
                        ),
                        (
                            int(hw + (cv2[0] / cv2[2]) * fov_scale),
                            int(hh - (cv2[1] / cv2[2]) * fov_scale),
                        ),
                    )
                    draw_poly(surf, c_rgb, pts)
                else:
                    for ta, tb, tc in _clip_tri_near(cv0, cv1, cv2, Z_NEAR):
                        pts = (
                            (
                                int(hw + (ta[0] / ta[2]) * fov_scale),
                                int(hh - (ta[1] / ta[2]) * fov_scale),
                            ),
                            (
                                int(hw + (tb[0] / tb[2]) * fov_scale),
                                int(hh - (tb[1] / tb[2]) * fov_scale),
                            ),
                            (
                                int(hw + (tc[0] / tc[2]) * fov_scale),
                                int(hh - (tc[1] / tc[2]) * fov_scale),
                            ),
                        )
                        draw_poly(surf, c_rgb, pts)

        # Top crest tumbling white-water clusters along outer left/right lip & flanks
        self._update_crest_foam(dt, drums_raw, neuro_raw)
        self._draw_crest_foam_clusters(cam_pos, right, up, fwd, drums_raw, outro_fade)

        # Snappy music-reactive splash pyramids (4 main + 7 secondary) & color-flashing 3D drops
        self._draw_animated_splash_pyramids(
            cam_pos, right, up, fwd, t_sec, drums_raw, neuro_raw, high_raw, outro_fade
        )
        self._update_drops(dt, drums_raw, bass_raw, neuro_raw, high_raw, flash_intensity)
        self._draw_drops_layer(cam_pos, right, up, fwd, flash_intensity, outro_fade)

        # Depth-ordered translucent overlay:
        #   Basin ripples -> Layer 2 Flow -> Layer 3 Splash Puffs & Vapor -> Feathered Sun Rays
        self.overlay.fill((0, 0, 0, 0))
        self._draw_basin_ripple_highlights(
            cam_pos, right, up, fwd, t_sec, sun_power, bass_rms, outro_fade
        )
        self._draw_waterfall_flow_layer(
            cam_pos, right, up, fwd, sun_power, energy, outro_fade
        )
        self._draw_splash_and_mist_plumes(
            cam_pos, right, up, fwd, t_sec, fog_density, bass_rms, outro_fade
        )
        self._draw_feathered_sun_rays(t_sec, sun_power, bass_rms, outro_fade)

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
