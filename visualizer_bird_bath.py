#!/usr/bin/env python3
# copyright 2026 Dustin Massop, License: GPLv2
"""Early-2000s 320x240 retro 3D software renderer & ffmpeg video exporter for Bird Bath."""

from __future__ import annotations

import argparse
from collections import deque
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import wave

import numpy as np

from config import SAMPLE_RATE, format_timestamp, track_map_path, track_master_wav, track_output_dir

# Native low-res retro 3D canvas & output resolutions
NATIVE_W: int = 320
NATIVE_H: int = 240
PREVIEW_W: int = 960
PREVIEW_H: int = 720
EXPORT_W: int = 1280
EXPORT_H: int = 960
FPS: int = 30

# Pixelation mosaic ladder for 8s intro & 8s outro (no black fades)
MOSAIC_STEPS: tuple[tuple[int, int], ...] = (
    (4, 3),
    (8, 6),
    (16, 12),
    (32, 24),
    (64, 48),
    (160, 120),
)
MOSAIC_TRANSITION_SEC: float = 8.0

# Bird bath geometry constants (world units, Y up)
BATH_RIM_Y: float = 1.78
BATH_WATER_Y: float = 1.70
BATH_RIM_RADIUS: float = 1.15
BATH_WATER_RADIUS: float = 0.94
NUM_BIRDS: int = 6
HISTORY_FRAMES: int = 90  # 3.0 seconds @ 30 FPS

# Section sky / fog palettes: (zenith_rgb, horizon_rgb, fog_rgb, sun_tint)
SECTION_PALETTES: tuple[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray], ...] = (
    # 0: Awakening Pulse (misty dawn)
    (
        np.array([76, 108, 168], dtype=np.float32),
        np.array([196, 206, 220], dtype=np.float32),
        np.array([188, 198, 214], dtype=np.float32),
        np.array([1.00, 0.96, 0.92], dtype=np.float32),
    ),
    # 1: Bass & Glitch Lock (clear nostalgic late morning)
    (
        np.array([58, 124, 204], dtype=np.float32),
        np.array([186, 218, 236], dtype=np.float32),
        np.array([178, 210, 228], dtype=np.float32),
        np.array([1.02, 1.00, 0.95], dtype=np.float32),
    ),
    # 2: Melodic Convergence - Drop 1 (golden afternoon)
    (
        np.array([62, 118, 194], dtype=np.float32),
        np.array([224, 210, 186], dtype=np.float32),
        np.array([214, 204, 184], dtype=np.float32),
        np.array([1.06, 0.98, 0.88], dtype=np.float32),
    ),
    # 3: Half-Time Glitch Breakdown (dreamy lavender twilight)
    (
        np.array([74, 68, 134], dtype=np.float32),
        np.array([188, 162, 204], dtype=np.float32),
        np.array([176, 154, 194], dtype=np.float32),
        np.array([0.96, 0.90, 1.04], dtype=np.float32),
    ),
    # 4: Climax / Wistful Overdrive (warm amber-indigo sunset)
    (
        np.array([64, 66, 128], dtype=np.float32),
        np.array([232, 162, 132], dtype=np.float32),
        np.array([214, 156, 134], dtype=np.float32),
        np.array([1.10, 0.90, 0.78], dtype=np.float32),
    ),
    # 5: Deconstruction Outro (tranquil silver dusk)
    (
        np.array([48, 62, 108], dtype=np.float32),
        np.array([154, 164, 192], dtype=np.float32),
        np.array([146, 156, 184], dtype=np.float32),
        np.array([0.90, 0.92, 1.00], dtype=np.float32),
    ),
)

SUN_DIR: np.ndarray = np.array([0.52, 0.78, -0.35], dtype=np.float32)
SUN_DIR = SUN_DIR / float(np.linalg.norm(SUN_DIR))


# ---------------------------------------------------------------------------
# Audio Feature Extraction (Deterministic 30 FPS Envelopes)
# ---------------------------------------------------------------------------


@dataclass
class AudioFeatures:
    """Precomputed 30 FPS audio & timeline features synced to master.wav."""

    duration_sec: float
    total_frames: int
    low_energy: np.ndarray       # bass drum / sub energy [0..1]
    high_flux: np.ndarray        # 8-bit glitch snare/transient spikes [0..1]
    pad_wind: np.ndarray         # smooth low-mid / pad sweep wind envelope [0..1]
    section_idx: np.ndarray      # integer section index 0..5 per frame
    section_starts: list[int]    # frame indices where major sections begin
    cycle_wraps: list[int]       # frame indices where Risset cycles wrap


def load_wav_mono_and_stereo(wav_path: Path) -> tuple[np.ndarray, np.ndarray, int]:
    """Load 16-bit WAV and return (stereo_int16, mono_float32, sample_rate)."""
    with wave.open(str(wav_path), "rb") as wf:
        sr = wf.getframerate()
        channels = wf.getnchannels()
        raw = np.frombuffer(wf.readframes(wf.getnframes()), dtype="<i2")
    data = raw.reshape(-1, channels)
    if channels == 1:
        data = np.repeat(data, 2, axis=1)
    stereo = np.ascontiguousarray(data)
    mono = stereo.mean(axis=1, dtype=np.float32) / 32768.0
    return stereo, mono, sr


def extract_audio_features(
    mono: np.ndarray,
    sr: int,
    amap: dict,
) -> AudioFeatures:
    """Extract deterministic 30 FPS bass, glitch-transient, pad-wind, and timeline features."""
    duration_sec = mono.shape[0] / float(sr)
    total_frames = max(1, int(round(duration_sec * FPS)))
    hop = max(1, int(round(sr / float(FPS))))

    low_energy = np.zeros(total_frames, dtype=np.float32)
    high_flux = np.zeros(total_frames, dtype=np.float32)
    pad_wind = np.zeros(total_frames, dtype=np.float32)

    prev_hi = 0.0
    for f in range(total_frames):
        s0 = f * hop
        s1 = min(mono.shape[0], s0 + hop)
        seg = mono[s0:s1]
        if seg.size < 16:
            continue
        # Fast FFT band energies per 33 ms video frame
        spec = np.abs(np.fft.rfft(seg))
        freqs = np.fft.rfftfreq(seg.size, d=1.0 / float(sr))
        lo_val = float(np.mean(spec[freqs < 130.0])) if np.any(freqs < 130.0) else 0.0
        mid_val = float(np.mean(spec[(freqs >= 180.0) & (freqs < 1200.0)]))
        hi_val = float(np.mean(spec[freqs >= 2400.0])) if np.any(freqs >= 2400.0) else 0.0

        low_energy[f] = lo_val
        high_flux[f] = max(0.0, hi_val - prev_hi * 0.72)
        prev_hi = hi_val
        pad_wind[f] = mid_val

    def _norm98(arr: np.ndarray) -> np.ndarray:
        p98 = float(np.percentile(arr, 98.5)) if arr.size else 1.0
        return np.clip(arr / max(1e-6, p98), 0.0, 1.0).astype(np.float32)

    low_energy = _norm98(low_energy)
    high_flux = _norm98(high_flux)
    pad_wind = _norm98(pad_wind)

    # Smooth pad wind envelope for natural tree/grass gusts
    kernel = np.ones(15, dtype=np.float32) / 15.0
    pad_wind = np.convolve(pad_wind, kernel, mode="same").astype(np.float32)

    # Map sections & Risset cycle wrap frames from arrangement_map.json
    sections = amap.get("sections", [])
    section_idx = np.zeros(total_frames, dtype=np.int32)
    section_starts: list[int] = []
    for idx, sec in enumerate(sections):
        f0 = int(round(float(sec["start_sec"]) * FPS))
        f1 = int(round(float(sec["end_sec"]) * FPS))
        section_idx[max(0, f0) : min(total_frames, f1)] = min(idx, len(SECTION_PALETTES) - 1)
        if idx in (1, 2, 4):  # major drops: Bass Lock, Drop 1, Climax
            section_starts.append(f0)

    cycle_sec = float(amap.get("cycle_seconds", 11.47))
    cycle_wraps: list[int] = []
    t_wrap = cycle_sec
    while t_wrap < duration_sec - 2.0:
        cycle_wraps.append(int(round(t_wrap * FPS)))
        t_wrap += cycle_sec

    return AudioFeatures(
        duration_sec=duration_sec,
        total_frames=total_frames,
        low_energy=low_energy,
        high_flux=high_flux,
        pad_wind=pad_wind,
        section_idx=section_idx,
        section_starts=section_starts,
        cycle_wraps=cycle_wraps,
    )


# ---------------------------------------------------------------------------
# Low-Poly 3D Mesh Builders (Ground, Bird Bath, Trees, Grass, Stones, Clouds)
# ---------------------------------------------------------------------------


@dataclass
class StaticMesh:
    """Packed static + wind-swayable triangle mesh in world coordinates."""

    verts: np.ndarray        # (V, 3) float32
    sway_w: np.ndarray       # (V,) float32 wind sway amplitude weight
    faces: np.ndarray        # (F, 3) int32 triangle indices
    colors: np.ndarray       # (F, 3) float32 base RGB [0..255]
    is_water: np.ndarray     # (F,) bool flags for water tint reflection
    is_ground: np.ndarray    # (F,) bool flags for painter's depth bias


class MeshBuilder:
    """Helper to accumulate low-poly triangles into packed NumPy buffers."""

    def __init__(self) -> None:
        self._verts: list[tuple[float, float, float]] = []
        self._sway: list[float] = []
        self._faces: list[tuple[int, int, int]] = []
        self._colors: list[tuple[float, float, float]] = []
        self._water: list[bool] = []
        self._ground: list[bool] = []

    def add_vert(self, x: float, y: float, z: float, sway: float = 0.0) -> int:
        idx = len(self._verts)
        self._verts.append((float(x), float(y), float(z)))
        self._sway.append(float(sway))
        return idx

    def add_tri(
        self,
        a: int,
        b: int,
        c: int,
        color: tuple[float, float, float],
        is_water: bool = False,
        is_ground: bool = False,
    ) -> None:
        self._faces.append((a, b, c))
        self._colors.append(color)
        self._water.append(is_water)
        self._ground.append(is_ground)

    def add_quad(
        self,
        a: int,
        b: int,
        c: int,
        d: int,
        color: tuple[float, float, float],
        is_water: bool = False,
        is_ground: bool = False,
    ) -> None:
        self.add_tri(a, b, c, color, is_water=is_water, is_ground=is_ground)
        self.add_tri(a, c, d, color, is_water=is_water, is_ground=is_ground)

    def add_frustum(
        self,
        cx: float,
        cz: float,
        y0: float,
        y1: float,
        r0: float,
        r1: float,
        sides: int,
        color: tuple[float, float, float],
        sway0: float = 0.0,
        sway1: float = 0.0,
        cap_top: bool = False,
        cap_color: tuple[float, float, float] | None = None,
    ) -> None:
        ring0 = []
        ring1 = []
        for i in range(sides):
            ang = 2.0 * math.pi * i / float(sides)
            ca, sa = math.cos(ang), math.sin(ang)
            ring0.append(self.add_vert(cx + r0 * ca, y0, cz + r0 * sa, sway=sway0))
            ring1.append(self.add_vert(cx + r1 * ca, y1, cz + r1 * sa, sway=sway1))
        for i in range(sides):
            j = (i + 1) % sides
            self.add_quad(ring0[i], ring0[j], ring1[j], ring1[i], color)
        if cap_top and r1 > 1e-4:
            center = self.add_vert(cx, y1, cz, sway=sway1)
            cc = cap_color if cap_color is not None else color
            for i in range(sides):
                j = (i + 1) % sides
                self.add_tri(center, ring1[i], ring1[j], cc)

    def add_cone(
        self,
        cx: float,
        cz: float,
        y0: float,
        y1: float,
        r0: float,
        sides: int,
        color: tuple[float, float, float],
        sway0: float = 0.0,
        sway1: float = 0.0,
    ) -> None:
        ring = []
        for i in range(sides):
            ang = 2.0 * math.pi * i / float(sides)
            ring.append(self.add_vert(cx + r0 * math.cos(ang), y0, cz + r0 * math.sin(ang), sway=sway0))
        apex = self.add_vert(cx, y1, cz, sway=sway1)
        for i in range(sides):
            j = (i + 1) % sides
            self.add_tri(ring[i], ring[j], apex, color)

    def build(self) -> StaticMesh:
        return StaticMesh(
            verts=np.array(self._verts, dtype=np.float32),
            sway_w=np.array(self._sway, dtype=np.float32),
            faces=np.array(self._faces, dtype=np.int32),
            colors=np.array(self._colors, dtype=np.float32),
            is_water=np.array(self._water, dtype=bool),
            is_ground=np.array(self._ground, dtype=bool),
        )


def build_nature_scene() -> StaticMesh:
    """Build the central stone bird bath, meadow ground, swaying trees, grass, & stones."""
    mb = MeshBuilder()
    rng = np.random.default_rng(2002)

    # 1) Rolling low-poly meadow ground (10x10 grid around bird bath)
    grid_n = 10
    span = 18.0
    xs = np.linspace(-span, span, grid_n + 1)
    zs = np.linspace(-span, span, grid_n + 1)
    g_idx = np.zeros((grid_n + 1, grid_n + 1), dtype=np.int32)
    for ix, x in enumerate(xs):
        for iz, z in enumerate(zs):
            dist = math.hypot(x, z)
            # Flat clearing around the bird bath; gentle hills further out
            hill = max(0.0, (dist - 3.6) * 0.09) * (
                0.6 + 0.4 * math.sin(x * 0.42) * math.cos(z * 0.38)
            )
            g_idx[ix, iz] = mb.add_vert(x, hill, z, sway=0.0)

    for ix in range(grid_n):
        for iz in range(grid_n):
            cx = 0.5 * (xs[ix] + xs[ix + 1])
            cz = 0.5 * (zs[iz] + zs[iz + 1])
            d = math.hypot(cx, cz)
            alt = (ix + iz) % 2
            if d < 2.8:
                col = (94, 134, 72) if alt == 0 else (88, 126, 68)
            else:
                col = (78, 122, 62) if alt == 0 else (70, 114, 56)
            mb.add_quad(
                int(g_idx[ix, iz]),
                int(g_idx[ix, iz + 1]),
                int(g_idx[ix + 1, iz + 1]),
                int(g_idx[ix + 1, iz]),
                col,
                is_ground=True,
            )

    # 2) Central Stone Pedestal Bird Bath at (0, 0, 0)
    stone_hi = (196, 192, 182)
    stone_mid = (168, 164, 155)
    stone_lo = (140, 138, 130)
    sides = 10
    # Stepped octagonal base
    mb.add_frustum(0.0, 0.0, 0.00, 0.18, 0.88, 0.76, sides, stone_lo, cap_top=True, cap_color=stone_mid)
    mb.add_frustum(0.0, 0.0, 0.18, 0.34, 0.66, 0.46, sides, stone_mid)
    # Tapered pedestal column
    mb.add_frustum(0.0, 0.0, 0.34, 1.24, 0.38, 0.28, sides, stone_mid)
    mb.add_frustum(0.0, 0.0, 1.24, 1.42, 0.32, 0.52, sides, stone_hi)
    # Flared stone bowl outer wall
    mb.add_frustum(0.0, 0.0, 1.42, BATH_RIM_Y, 0.52, BATH_RIM_RADIUS + 0.10, 12, stone_hi)

    # Top stone rim ledge (ring between outer rim and inner basin edge)
    rim_n = 12
    outer_r = BATH_RIM_RADIUS + 0.10
    inner_r = BATH_WATER_RADIUS
    outer_top = []
    inner_top = []
    inner_bot = []
    for i in range(rim_n):
        ang = 2.0 * math.pi * i / float(rim_n)
        ca, sa = math.cos(ang), math.sin(ang)
        outer_top.append(mb.add_vert(outer_r * ca, BATH_RIM_Y, outer_r * sa))
        inner_top.append(mb.add_vert(inner_r * ca, BATH_RIM_Y - 0.02, inner_r * sa))
        inner_bot.append(mb.add_vert(inner_r * 0.96 * ca, BATH_WATER_Y - 0.04, inner_r * 0.96 * sa))

    for i in range(rim_n):
        j = (i + 1) % rim_n
        # Flat rim ledge (perch surface)
        mb.add_quad(outer_top[i], outer_top[j], inner_top[j], inner_top[i], stone_hi)
        # Inner recessed bowl lip above water
        mb.add_quad(inner_top[i], inner_top[j], inner_bot[j], inner_bot[i], stone_lo)

    # Reflective water disc at BATH_WATER_Y
    w_center = mb.add_vert(0.0, BATH_WATER_Y, 0.0)
    w_ring = [
        mb.add_vert(
            BATH_WATER_RADIUS * math.cos(2.0 * math.pi * i / rim_n),
            BATH_WATER_Y,
            BATH_WATER_RADIUS * math.sin(2.0 * math.pi * i / rim_n),
        )
        for i in range(rim_n)
    ]
    for i in range(rim_n):
        j = (i + 1) % rim_n
        mb.add_tri(w_center, w_ring[i], w_ring[j], (92, 162, 206), is_water=True)

    # 3) Garden stones around clearing
    stone_spots = (
        (1.65, 0.95, 0.28),
        (-1.85, 0.72, 0.34),
        (1.25, -1.75, 0.24),
        (-1.40, -1.90, 0.30),
        (2.70, -0.45, 0.38),
        (-2.90, -0.60, 0.32),
        (0.55, 2.35, 0.26),
        (-2.35, 2.15, 0.36),
    )
    for sx, sz, sr in stone_spots:
        mb.add_cone(sx, sz, 0.0, sr * 0.72, sr, 5, (124, 128, 122))

    # 4) Stylized low-poly trees framing midground & background (sway with breeze)
    tree_spots = (
        (-5.6, 4.8, 1.15, (54, 108, 62)),
        (-3.9, 6.9, 0.95, (64, 118, 68)),
        (4.8, 5.4, 1.25, (48, 100, 58)),
        (6.8, 3.2, 1.00, (62, 116, 66)),
        (-6.8, -1.2, 1.10, (56, 110, 64)),
        (6.4, -3.5, 1.05, (52, 104, 60)),
        (-1.2, 8.6, 1.30, (46, 98, 58)),
        (2.4, 8.2, 1.05, (58, 112, 64)),
    )
    for tx, tz, sc, leaf_col in tree_spots:
        base_y = max(0.0, (math.hypot(tx, tz) - 3.6) * 0.06)
        # Trunk
        mb.add_frustum(tx, tz, base_y, base_y + 1.5 * sc, 0.22 * sc, 0.14 * sc, 5, (108, 82, 58), sway0=0.0, sway1=0.14)
        # Three stacked stylized foliage cones
        mb.add_cone(tx, tz, base_y + 1.1 * sc, base_y + 2.7 * sc, 1.15 * sc, 6, leaf_col, sway0=0.12, sway1=0.38)
        l2 = (min(255, leaf_col[0] + 10), min(255, leaf_col[1] + 12), min(255, leaf_col[2] + 8))
        mb.add_cone(tx, tz, base_y + 2.0 * sc, base_y + 3.6 * sc, 0.88 * sc, 6, l2, sway0=0.25, sway1=0.58)
        l3 = (min(255, leaf_col[0] + 18), min(255, leaf_col[1] + 20), min(255, leaf_col[2] + 12))
        mb.add_cone(tx, tz, base_y + 2.9 * sc, base_y + 4.3 * sc, 0.56 * sc, 6, l3, sway0=0.42, sway1=0.78)

    # 5) Low-poly swaying grass tufts around clearing & pedestal
    for _ in range(34):
        ang = float(rng.uniform(0.0, 2.0 * math.pi))
        rad = float(rng.uniform(1.15, 6.4))
        gx = rad * math.cos(ang)
        gz = rad * math.sin(ang)
        gy = max(0.0, (rad - 3.6) * 0.05)
        gh = float(rng.uniform(0.28, 0.55))
        gw = 0.13
        col = (88, 146, 68) if rng.random() < 0.5 else (102, 158, 76)
        # Two crossed triangular grass blades per tuft
        for blade_ang in (ang, ang + 1.1):
            dx = gw * math.cos(blade_ang)
            dz = gw * math.sin(blade_ang)
            v0 = mb.add_vert(gx - dx, gy, gz - dz, sway=0.0)
            v1 = mb.add_vert(gx + dx, gy, gz + dz, sway=0.0)
            vt = mb.add_vert(gx + dx * 0.25, gy + gh, gz + dz * 0.25, sway=0.42)
            mb.add_tri(v0, v1, vt, col)

    return mb.build()


def build_cloud_cluster_verts(
    cx: float,
    cy: float,
    cz: float,
    scale: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build a small low-poly cloud puff cluster (verts, faces, colors)."""
    mb = MeshBuilder()
    puffs = (
        (0.0, 0.0, 0.0, 1.0),
        (-0.85 * scale, -0.08 * scale, 0.15 * scale, 0.72),
        (0.90 * scale, -0.10 * scale, -0.10 * scale, 0.75),
    )
    for px, py, pz, ps in puffs:
        r = 0.85 * scale * ps
        h = 0.45 * scale * ps
        mb.add_cone(cx + px, cz + pz, cy + py, cy + py + h, r, 5, (242, 245, 250))
        mb.add_cone(cx + px, cz + pz, cy + py, cy + py - h * 0.55, r, 5, (216, 224, 236))
    mesh = mb.build()
    return mesh.verts, mesh.faces, mesh.colors


# ---------------------------------------------------------------------------
# Articulated Low-Poly Songbird Geometry
# ---------------------------------------------------------------------------


def build_bird_geometry(
    pos: np.ndarray,
    yaw: float,
    pitch: float,
    wing_angle: float,
    head_dip: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate world-space triangles for one articulated low-poly blue-grey songbird."""
    # Local bird space: +Z forward (beak), +Y up, +X right wing
    s = 0.26  # charming songbird scale relative to bird bath rim
    dip_rad = head_dip * 0.95
    cd, sd = math.cos(dip_rad), math.sin(dip_rad)

    def _dip(x: float, y: float, z: float) -> tuple[float, float, float]:
        # Pivot head/beak downward around neck when drinking
        dy = y - 0.55 * s
        dz = z - 0.55 * s
        return (x, 0.55 * s + dy * cd - dz * sd, 0.55 * s + dy * sd + dz * cd)

    # Articulated wing tip positions rotated around shoulder hinge
    cw, sw = math.cos(wing_angle), math.sin(wing_angle)
    lw_x, lw_y = -0.22 * s - 1.15 * s * cw, 0.44 * s + 1.15 * s * sw
    rw_x, rw_y = 0.22 * s + 1.15 * s * cw, 0.44 * s + 1.15 * s * sw

    local_verts = np.array(
        [
            # Body diamond (0..5)
            (0.0, 0.62 * s, 0.52 * s),    # 0 top-front
            (0.0, 0.58 * s, -0.62 * s),   # 1 top-back
            (-0.34 * s, 0.34 * s, 0.05 * s),  # 2 left mid
            (0.34 * s, 0.34 * s, 0.05 * s),   # 3 right mid
            (0.0, 0.04 * s, 0.12 * s),    # 4 belly
            # Tail fan (5..7)
            (-0.24 * s, 0.42 * s, -1.28 * s),  # 5 tail left
            (0.24 * s, 0.42 * s, -1.28 * s),   # 6 tail right
            # Head & beak (7..11)
            _dip(0.0, 0.96 * s, 0.64 * s),     # 7 crown
            _dip(-0.22 * s, 0.72 * s, 0.68 * s),  # 8 head left
            _dip(0.22 * s, 0.72 * s, 0.68 * s),   # 9 head right
            _dip(0.0, 0.58 * s, 0.88 * s),     # 10 chin
            _dip(0.0, 0.68 * s, 1.24 * s),     # 11 beak tip
            # Left wing (12..14)
            (-0.22 * s, 0.48 * s, 0.28 * s),   # 12 shoulder front
            (-0.20 * s, 0.46 * s, -0.34 * s),  # 13 shoulder back
            (lw_x, lw_y, -0.18 * s),           # 14 left tip
            # Right wing (15..17)
            (0.22 * s, 0.48 * s, 0.28 * s),    # 15 shoulder front
            (0.20 * s, 0.46 * s, -0.34 * s),   # 16 shoulder back
            (rw_x, rw_y, -0.18 * s),           # 17 right tip
        ],
        dtype=np.float32,
    )

    faces = np.array(
        [
            # Upper back (slate blue)
            (0, 2, 1),
            (0, 1, 3),
            # Breast & belly (pale grey-white)
            (0, 4, 2),
            (0, 3, 4),
            (1, 2, 4),
            (1, 4, 3),
            # Tail fan (deep slate)
            (1, 5, 6),
            (1, 6, 5),
            # Head
            (7, 8, 0),
            (7, 0, 9),
            (7, 10, 8),
            (7, 9, 10),
            # Beak (golden orange)
            (8, 10, 11),
            (9, 11, 10),
            (7, 8, 11),
            (7, 11, 9),
            # Left wing (two-sided)
            (12, 14, 13),
            (12, 13, 14),
            # Right wing (two-sided)
            (15, 16, 17),
            (15, 17, 16),
        ],
        dtype=np.int32,
    )

    slate = (92, 132, 184)
    breast = (206, 214, 224)
    tail_c = (62, 92, 134)
    head_c = (102, 144, 198)
    beak_c = (232, 168, 62)
    wing_c = (74, 114, 166)

    colors = np.array(
        [
            slate,
            slate,
            breast,
            breast,
            breast,
            breast,
            tail_c,
            tail_c,
            head_c,
            head_c,
            breast,
            breast,
            beak_c,
            beak_c,
            beak_c,
            beak_c,
            wing_c,
            wing_c,
            wing_c,
            wing_c,
        ],
        dtype=np.float32,
    )

    # Rotate local vertices by pitch (X) then yaw (Y), then translate to world pos
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    rx = np.array([[1.0, 0.0, 0.0], [0.0, cp, -sp], [0.0, sp, cp]], dtype=np.float32)
    ry = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], dtype=np.float32)
    rot = ry @ rx
    world_verts = local_verts @ rot.T + pos.astype(np.float32)
    return world_verts, faces, colors


# ---------------------------------------------------------------------------
# Bird AI State Machines, Group Scatter, Ripples, & 90-Frame Reverse-Time Glitch
# ---------------------------------------------------------------------------


@dataclass
class RippleEvent:
    """Concentric pixel ripple expanding across the bird bath water disc."""

    x: float
    z: float
    start_frame: int
    duration_frames: int = 48
    max_radius: float = 0.72


@dataclass
class SimulationCache:
    """Pre-simulated deterministic 30 FPS timeline for instant seeking & export."""

    bird_poses: np.ndarray        # (F, NUM_BIRDS, 7): x, y, z, yaw, pitch, wing, dip
    bird_visible: np.ndarray      # (F, NUM_BIRDS) bool
    bird_rewinding: np.ndarray    # (F, NUM_BIRDS) bool
    glitch_strength: np.ndarray   # (F,) float32 [0..1] for RGB split / scanlines
    ripples: list[RippleEvent]


class _BirdAgent:
    """Single songbird with independent state machine + 90-frame history ring buffer."""

    def __init__(self, bird_id: int, rng: np.random.Generator) -> None:
        self.bird_id = bird_id
        self.rng = rng
        self.state = "OFFSCREEN"
        self.timer = int(rng.integers(20, 210)) if bird_id > 0 else 10
        self.slot = -1
        self.pos = np.array([8.5, 4.2, -5.0], dtype=np.float32)
        self.start_pos = self.pos.copy()
        self.target_pos = self.pos.copy()
        self.yaw = 0.0
        self.pitch = 0.0
        self.wing = 0.0
        self.dip = 0.0
        self.move_len = 60
        self.move_t = 0
        self.circle_ang = float(rng.uniform(0.0, 2.0 * math.pi))
        self.circle_dir = 1.0 if bird_id % 2 == 0 else -1.0

        # 90-frame (3.0 s) rolling history ring buffer of pose tuples
        self.history: deque[np.ndarray] = deque(maxlen=HISTORY_FRAMES)
        self.rewind_frames_left = 0
        self.rewind_cursor = 0.0
        self.rewind_speed = 1.5
        self.rewind_snapshot: list[np.ndarray] = []

    def pose_vec(self) -> np.ndarray:
        return np.array(
            [self.pos[0], self.pos[1], self.pos[2], self.yaw, self.pitch, self.wing, self.dip],
            dtype=np.float32,
        )

    def start_rewind(self, frames: int, speed: float) -> bool:
        if len(self.history) < 25 or self.state == "OFFSCREEN" or self.rewind_frames_left > 0:
            return False
        self.rewind_snapshot = list(self.history)
        self.rewind_cursor = float(len(self.rewind_snapshot) - 1)
        self.rewind_speed = float(speed)
        self.rewind_frames_left = int(frames)
        return True

    def trigger_scatter(self) -> None:
        if self.state in ("PERCH", "HOP", "DRINK", "CIRCLE", "APPROACH"):
            self.state = "SCATTER"
            self.start_pos = self.pos.copy()
            ang = float(self.rng.uniform(0.0, 2.0 * math.pi))
            self.target_pos = np.array(
                [9.5 * math.cos(ang), float(self.rng.uniform(4.8, 7.2)), 9.5 * math.sin(ang)],
                dtype=np.float32,
            )
            self.move_t = 0
            self.move_len = int(self.rng.integers(42, 68))
            self.dip = 0.0
            self.slot = -1


def _slot_position(slot_idx: int, total_slots: int = 8) -> tuple[np.ndarray, float]:
    """Return world perch (x, y, z) on bird bath rim and inward-facing yaw."""
    ang = 2.0 * math.pi * slot_idx / float(total_slots) + 0.22
    pos = np.array(
        [BATH_RIM_RADIUS * math.cos(ang), BATH_RIM_Y + 0.01, BATH_RIM_RADIUS * math.sin(ang)],
        dtype=np.float32,
    )
    # Face inward toward center of water disc
    inward_yaw = math.atan2(-pos[0], -pos[2])
    return pos, inward_yaw


def run_simulation(features: AudioFeatures) -> SimulationCache:
    """Deterministically simulate all birds, startles, ripples, & reverse-time glitches."""
    n_frames = features.total_frames
    poses = np.zeros((n_frames, NUM_BIRDS, 7), dtype=np.float32)
    visible = np.zeros((n_frames, NUM_BIRDS), dtype=bool)
    rewinding = np.zeros((n_frames, NUM_BIRDS), dtype=bool)
    glitch_strength = np.zeros(n_frames, dtype=np.float32)
    ripples: list[RippleEvent] = []

    master_rng = np.random.default_rng(320240)
    birds = [_BirdAgent(i, np.random.default_rng(1000 + i * 73)) for i in range(NUM_BIRDS)]
    occupied_slots: dict[int, int] = {}

    scatter_cooldown = 0
    glitch_cooldown = 0
    drop_frames = set(features.section_starts)
    wrap_frames = set(features.cycle_wraps)

    for f in range(n_frames):
        # 1) Check Group Scatter triggers (major section drops or strong bass drum peaks)
        if scatter_cooldown > 0:
            scatter_cooldown -= 1
        do_scatter = f in drop_frames
        if not do_scatter and scatter_cooldown == 0 and f > 360:
            if features.low_energy[f] > 0.88 and master_rng.random() < 0.06:
                do_scatter = True
        if do_scatter:
            perched_any = False
            for b in birds:
                if b.state in ("PERCH", "HOP", "DRINK"):
                    perched_any = True
                    ripples.append(RippleEvent(b.pos[0] * 0.72, b.pos[2] * 0.72, f, 44, 0.78))
                    occupied_slots.pop(b.slot, None)
                    b.trigger_scatter()
            if perched_any:
                scatter_cooldown = 420  # ~14 s before next group startle

        # 2) Check Reverse-Time Glitch triggers (8-bit snare/glitch spikes & Risset wraps)
        if glitch_cooldown > 0:
            glitch_cooldown -= 1
        is_wrap = f in wrap_frames
        is_glitch_hit = (
            f > 280
            and glitch_cooldown == 0
            and (is_wrap or (features.high_flux[f] > 0.74 and master_rng.random() < 0.14))
        )
        if is_glitch_hit:
            candidates = [b for b in birds if b.state != "OFFSCREEN" and b.rewind_frames_left == 0]
            if candidates:
                # Occasionally rewind ALL active birds on dramatic cycle wraps; else 1-2 birds
                sec = int(features.section_idx[f])
                if is_wrap and sec in (3, 4) and master_rng.random() < 0.55:
                    chosen = candidates
                else:
                    k = min(len(candidates), int(master_rng.integers(1, 3)))
                    chosen = list(master_rng.choice(candidates, size=k, replace=False))
                dur = int(master_rng.integers(22, 46))
                spd = float(master_rng.uniform(1.15, 1.95))
                started = sum(1 for b in chosen if b.start_rewind(dur, spd))
                if started > 0:
                    glitch_cooldown = 95 if sec in (3, 4) else 155

        # 3) Step every bird (forward AI OR backward history rewind)
        active_rewinds = 0
        for b in birds:
            if b.rewind_frames_left > 0:
                active_rewinds += 1
                idx_f = max(0.0, b.rewind_cursor)
                i0 = int(math.floor(idx_f))
                i1 = min(len(b.rewind_snapshot) - 1, i0 + 1)
                frac = idx_f - i0
                p = b.rewind_snapshot[i0] * (1.0 - frac) + b.rewind_snapshot[i1] * frac
                b.pos = p[:3].copy()
                b.yaw, b.pitch, b.wing, b.dip = float(p[3]), float(p[4]), float(p[5]), float(p[6])
                b.rewind_cursor = max(0.0, b.rewind_cursor - b.rewind_speed)
                b.rewind_frames_left -= 1
                poses[f, b.bird_id] = p
                visible[f, b.bird_id] = True
                rewinding[f, b.bird_id] = True
                # When rewind finishes near rim, cleanly resume perched or circling
                if b.rewind_frames_left == 0:
                    if math.hypot(b.pos[0], b.pos[2]) < BATH_RIM_RADIUS + 0.35 and b.pos[1] < BATH_RIM_Y + 0.35:
                        b.state = "PERCH"
                        b.timer = int(b.rng.integers(45, 110))
                        b.pos[1] = BATH_RIM_Y + 0.01
                        ripples.append(RippleEvent(b.pos[0] * 0.72, b.pos[2] * 0.72, f, 40, 0.65))
                continue

            # Standard forward independent state machine
            if b.state == "OFFSCREEN":
                b.timer -= 1
                if b.timer <= 0:
                    ang = float(b.rng.uniform(0.0, 2.0 * math.pi))
                    b.start_pos = np.array(
                        [9.0 * math.cos(ang), float(b.rng.uniform(3.4, 5.4)), 9.0 * math.sin(ang)],
                        dtype=np.float32,
                    )
                    b.pos = b.start_pos.copy()
                    b.circle_ang = ang + 0.8
                    b.target_pos = np.array(
                        [2.4 * math.cos(b.circle_ang), 2.9, 2.4 * math.sin(b.circle_ang)],
                        dtype=np.float32,
                    )
                    b.move_t = 0
                    b.move_len = int(b.rng.integers(55, 85))
                    b.state = "APPROACH"

            elif b.state == "APPROACH":
                b.move_t += 1
                u = min(1.0, b.move_t / float(b.move_len))
                s_u = u * u * (3.0 - 2.0 * u)
                prev = b.pos.copy()
                b.pos = b.start_pos * (1.0 - s_u) + b.target_pos * s_u
                b.pos[1] += math.sin(u * math.pi) * 0.65
                vel = b.pos - prev
                b.yaw = math.atan2(float(vel[0]), float(vel[2]))
                b.pitch = float(np.clip(-vel[1] * 3.0, -0.4, 0.4))
                b.wing = 0.65 * math.sin(f * 0.62 + b.bird_id)
                b.dip = 0.0
                if b.move_t >= b.move_len:
                    b.state = "CIRCLE"
                    b.timer = int(b.rng.integers(40, 105))

            elif b.state == "CIRCLE":
                b.circle_ang += 0.048 * b.circle_dir
                rad = 2.15 + 0.35 * math.sin(f * 0.03 + b.bird_id)
                prev = b.pos.copy()
                b.pos = np.array(
                    [
                        rad * math.cos(b.circle_ang),
                        2.65 + 0.25 * math.sin(f * 0.07 + b.bird_id),
                        rad * math.sin(b.circle_ang),
                    ],
                    dtype=np.float32,
                )
                vel = b.pos - prev
                b.yaw = math.atan2(float(vel[0]), float(vel[2]))
                b.pitch = 0.08
                b.wing = 0.58 * math.sin(f * 0.55 + b.bird_id * 1.3)
                b.timer -= 1
                if b.timer <= 0:
                    free_slots = [s for s in range(8) if s not in occupied_slots]
                    if free_slots:
                        chosen_slot = int(b.rng.choice(free_slots))
                        occupied_slots[chosen_slot] = b.bird_id
                        b.slot = chosen_slot
                        b.start_pos = b.pos.copy()
                        b.target_pos, _ = _slot_position(chosen_slot)
                        b.move_t = 0
                        b.move_len = int(b.rng.integers(28, 44))
                        b.state = "LANDING"
                    else:
                        b.timer = 45

            elif b.state == "LANDING":
                b.move_t += 1
                u = min(1.0, b.move_t / float(b.move_len))
                ease = 1.0 - (1.0 - u) ** 2
                prev = b.pos.copy()
                b.pos = b.start_pos * (1.0 - ease) + b.target_pos * ease
                vel = b.pos - prev
                b.yaw = math.atan2(float(vel[0]), float(vel[2]))
                b.pitch = -0.18 * (1.0 - u)
                b.wing = 0.72 * math.sin(f * 0.75 + b.bird_id) * (1.0 - 0.5 * u)
                if b.move_t >= b.move_len:
                    b.pos, b.yaw = _slot_position(b.slot)
                    b.pitch = 0.0
                    b.wing = -0.35
                    b.state = "PERCH"
                    b.timer = int(b.rng.integers(55, 135))
                    ripples.append(RippleEvent(b.pos[0] * 0.75, b.pos[2] * 0.75, f, 44, 0.70))

            elif b.state == "PERCH":
                b.wing = -0.38 + 0.04 * math.sin(f * 0.14 + b.bird_id)
                b.dip = 0.0
                b.pitch = 0.04 * math.sin(f * 0.09 + b.bird_id)
                b.timer -= 1
                if b.timer <= 0:
                    roll = float(b.rng.random())
                    if roll < 0.44:
                        b.state = "DRINK"
                        b.move_t = 0
                        b.move_len = int(b.rng.integers(32, 50))
                    elif roll < 0.72:
                        # Hop to a neighboring free slot
                        neighbors = [(b.slot + d) % 8 for d in (-1, 1) if (b.slot + d) % 8 not in occupied_slots]
                        if neighbors:
                            new_slot = int(b.rng.choice(neighbors))
                            occupied_slots.pop(b.slot, None)
                            occupied_slots[new_slot] = b.bird_id
                            b.slot = new_slot
                            b.start_pos = b.pos.copy()
                            b.target_pos, _ = _slot_position(new_slot)
                            b.move_t = 0
                            b.move_len = 16
                            b.state = "HOP"
                        else:
                            b.timer = 40
                    else:
                        occupied_slots.pop(b.slot, None)
                        b.slot = -1
                        b.start_pos = b.pos.copy()
                        ang = float(b.rng.uniform(0.0, 2.0 * math.pi))
                        b.target_pos = np.array(
                            [9.5 * math.cos(ang), float(b.rng.uniform(4.2, 6.2)), 9.5 * math.sin(ang)],
                            dtype=np.float32,
                        )
                        b.move_t = 0
                        b.move_len = int(b.rng.integers(56, 86))
                        b.state = "DEPART"
                        ripples.append(RippleEvent(b.pos[0] * 0.75, b.pos[2] * 0.75, f, 36, 0.56))

            elif b.state == "DRINK":
                b.move_t += 1
                u = min(1.0, b.move_t / float(b.move_len))
                b.dip = math.sin(u * math.pi)
                b.pitch = 0.35 * b.dip
                b.wing = -0.32 + 0.14 * b.dip
                if b.move_t == b.move_len // 2:
                    ripples.append(RippleEvent(b.pos[0] * 0.62, b.pos[2] * 0.62, f, 50, 0.85))
                if b.move_t >= b.move_len:
                    b.dip = 0.0
                    b.pitch = 0.0
                    b.state = "PERCH"
                    b.timer = int(b.rng.integers(45, 110))

            elif b.state == "HOP":
                b.move_t += 1
                u = min(1.0, b.move_t / float(b.move_len))
                b.pos = b.start_pos * (1.0 - u) + b.target_pos * u
                b.pos[1] += math.sin(u * math.pi) * 0.24
                b.wing = -0.15 + 0.45 * math.sin(u * math.pi)
                if b.move_t >= b.move_len:
                    b.pos, b.yaw = _slot_position(b.slot)
                    b.wing = -0.38
                    b.state = "PERCH"
                    b.timer = int(b.rng.integers(45, 100))
                    ripples.append(RippleEvent(b.pos[0] * 0.75, b.pos[2] * 0.75, f, 34, 0.50))

            elif b.state in ("DEPART", "SCATTER"):
                b.move_t += 1
                u = min(1.0, b.move_t / float(b.move_len))
                ease = u * u
                prev = b.pos.copy()
                b.pos = b.start_pos * (1.0 - ease) + b.target_pos * ease
                b.pos[1] += math.sin(u * math.pi) * (1.1 if b.state == "SCATTER" else 0.7)
                vel = b.pos - prev
                b.yaw = math.atan2(float(vel[0]), float(vel[2]))
                b.pitch = float(np.clip(-vel[1] * 2.5, -0.45, 0.35))
                flap_rate = 0.92 if b.state == "SCATTER" else 0.68
                b.wing = 0.78 * math.sin(f * flap_rate + b.bird_id * 1.7)
                if b.move_t >= b.move_len:
                    b.state = "OFFSCREEN"
                    b.timer = int(b.rng.integers(50, 175))
                    b.history.clear()

            if b.state != "OFFSCREEN":
                pvec = b.pose_vec()
                b.history.append(pvec)
                poses[f, b.bird_id] = pvec
                visible[f, b.bird_id] = True

        if active_rewinds > 0:
            glitch_strength[f] = min(1.0, 0.45 + 0.14 * active_rewinds)

    return SimulationCache(
        bird_poses=poses,
        bird_visible=visible,
        bird_rewinding=rewinding,
        glitch_strength=glitch_strength,
        ripples=ripples,
    )


# ---------------------------------------------------------------------------
# Retro 320x240 Software 3D Renderer
# ---------------------------------------------------------------------------


def mosaic_resolution_at(t_sec: float, duration_sec: float) -> tuple[int, int] | None:
    """Return (w, h) downsample resolution during 8s intro/outro, or None for native 320x240."""
    n_steps = len(MOSAIC_STEPS)
    if t_sec < MOSAIC_TRANSITION_SEC:
        idx = int(math.floor((max(0.0, t_sec) / MOSAIC_TRANSITION_SEC) * n_steps))
        return MOSAIC_STEPS[min(n_steps - 1, idx)]
    remaining = duration_sec - t_sec
    if remaining < MOSAIC_TRANSITION_SEC:
        idx = int(math.floor((max(0.0, remaining) / MOSAIC_TRANSITION_SEC) * n_steps))
        return MOSAIC_STEPS[min(n_steps - 1, idx)]
    return None


class Retro3DRenderer:
    """Fast vectorized 320x240 early-2000s flat-shaded software 3D renderer."""

    def __init__(self, pygame_mod, features: AudioFeatures, sim: SimulationCache) -> None:
        self.pg = pygame_mod
        self.features = features
        self.sim = sim
        self.scene = build_nature_scene()
        self.canvas = pygame_mod.Surface((NATIVE_W, NATIVE_H))

        # Prebuild 5 drifting low-poly clouds framed cleanly across the upper sky
        self.cloud_specs = [
            (-8.5, 5.5, 11.0, 1.35, 0.28),
            (-2.0, 6.2, 12.2, 1.50, 0.22),
            (4.5, 5.2, 10.4, 1.20, 0.32),
            (10.2, 6.4, 13.0, 1.55, 0.20),
            (-5.8, 5.9, 13.6, 1.38, 0.25),
        ]
        self.cloud_meshes = [
            build_cloud_cluster_verts(0.0, cy, cz, sc)
            for _, cy, cz, sc, _ in self.cloud_specs
        ]

        # Pre-index active ripples per frame for O(1) lookup
        self.ripples_by_frame: list[list[RippleEvent]] = [[] for _ in range(features.total_frames)]
        for rip in sim.ripples:
            f0 = max(0, rip.start_frame)
            f1 = min(features.total_frames, rip.start_frame + rip.duration_frames)
            for f in range(f0, f1):
                self.ripples_by_frame[f].append(rip)

    def _palette_at(self, frame_idx: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Smoothly blend section sky/fog palettes over 2-second transitions."""
        sec_i = int(self.features.section_idx[frame_idx])
        # Check if within 60 frames of a section boundary for smooth sky tint transition
        if frame_idx + 60 < self.features.total_frames:
            next_sec = int(self.features.section_idx[frame_idx + 60])
            if next_sec != sec_i:
                # Find exact boundary
                b_idx = frame_idx
                while b_idx < frame_idx + 60 and int(self.features.section_idx[b_idx]) == sec_i:
                    b_idx += 1
                alpha = max(0.0, min(1.0, 1.0 - (b_idx - frame_idx) / 60.0)) * 0.5
                p0 = SECTION_PALETTES[sec_i]
                p1 = SECTION_PALETTES[next_sec]
                return tuple(c0 * (1.0 - alpha) + c1 * alpha for c0, c1 in zip(p0, p1))  # type: ignore[return-value]
        return SECTION_PALETTES[sec_i]

    def _camera_matrices(self, t_sec: float) -> tuple[np.ndarray, np.ndarray]:
        """Compute gently drifting camera position and look-at rotation matrix."""
        orbit = 0.34 * math.sin(t_sec * 0.085) + 0.12 * math.cos(t_sec * 0.041)
        dist = 5.45 + 0.35 * math.sin(t_sec * 0.055)
        cam_pos = np.array(
            [
                dist * math.sin(orbit),
                2.82 + 0.18 * math.sin(t_sec * 0.11),
                -dist * math.cos(orbit),
            ],
            dtype=np.float32,
        )
        target = np.array([0.0, 1.55, 0.0], dtype=np.float32)
        fwd = target - cam_pos
        fwd /= float(np.linalg.norm(fwd))
        up_world = np.array([0.0, 1.0, 0.0], dtype=np.float32)
        right = np.cross(up_world, fwd)
        right /= float(np.linalg.norm(right))
        up = np.cross(fwd, right)
        rot = np.stack((right, up, fwd), axis=0).astype(np.float32)
        return cam_pos, rot

    def _draw_sky_gradient(self, zenith: np.ndarray, horizon: np.ndarray) -> None:
        """Draw retro banded sky gradient on the 320x240 canvas."""
        horizon_y = 132
        band_h = 4
        for y in range(0, horizon_y, band_h):
            u = y / float(horizon_y)
            col = zenith * (1.0 - u) + horizon * u
            rgb = (int(col[0]), int(col[1]), int(col[2]))
            self.pg.draw.rect(self.canvas, rgb, (0, y, NATIVE_W, band_h))
        h_rgb = (int(horizon[0]), int(horizon[1]), int(horizon[2]))
        self.pg.draw.rect(self.canvas, h_rgb, (0, horizon_y, NATIVE_W, NATIVE_H - horizon_y))

    def _apply_glitch_postprocess(self, strength: float, frame_idx: int) -> None:
        """Apply subtle RGB channel split & scanline artifacts during reverse-time rewinds."""
        arr = self.pg.surfarray.pixels3d(self.canvas)  # shape (320, 240, 3)
        shift = max(1, int(round(2.0 + 2.5 * strength)))
        # Horizontal RGB channel split (R shifted left, B shifted right)
        r_src = arr[:, :, 0].copy()
        b_src = arr[:, :, 2].copy()
        arr[:-shift, :, 0] = r_src[shift:, :]
        arr[shift:, :, 2] = b_src[:-shift, :]

        # Subtle retro scanlines (darken alternating horizontal lines)
        scan_factor = 1.0 - 0.22 * strength
        arr[:, 1::2, :] = (arr[:, 1::2, :].astype(np.float32) * scan_factor).astype(np.uint8)

        # Occasional crisp horizontal glitch tear strip synced to frame
        tear_y = (frame_idx * 37) % (NATIVE_H - 18)
        tear_dx = shift * 2 if (frame_idx % 2 == 0) else -shift * 2
        strip = arr[:, tear_y : tear_y + 6, :].copy()
        arr[:, tear_y : tear_y + 6, :] = np.roll(strip, tear_dx, axis=0)
        del arr

    def render_frame(self, frame_idx: int):
        """Render frame_idx onto the native 320x240 Surface and return it."""
        f = max(0, min(self.features.total_frames - 1, int(frame_idx)))
        t = f / float(FPS)

        zenith, horizon, fog_col, sun_tint = self._palette_at(f)
        self._draw_sky_gradient(zenith, horizon)

        cam_pos, cam_rot = self._camera_matrices(t)

        # 1) Static nature scene with vectorized gentle sine breeze + pad-gust reactivity
        wind_gust = 0.08 + 0.14 * float(self.features.pad_wind[f])
        s_verts = self.scene.verts.copy()
        sway_mask = self.scene.sway_w > 0.0
        if np.any(sway_mask):
            vx = s_verts[sway_mask, 0]
            vz = s_verts[sway_mask, 2]
            sw = self.scene.sway_w[sway_mask]
            wave_x = np.sin(t * 1.45 + vx * 0.45 + vz * 0.35)
            wave_z = np.cos(t * 1.12 + vx * 0.32 - vz * 0.40)
            s_verts[sway_mask, 0] += (wave_x * sw * wind_gust).astype(np.float32)
            s_verts[sway_mask, 2] += (wave_z * sw * wind_gust * 0.65).astype(np.float32)

        s_colors = self.scene.colors.copy()
        # Water disc reflects sky tint + gentle sun shimmer
        water_col = 0.48 * horizon + 0.52 * np.array([76, 152, 206], dtype=np.float32)
        shimmer = 1.0 + 0.05 * math.sin(t * 2.6)
        s_colors[self.scene.is_water] = np.clip(water_col * shimmer, 0.0, 255.0)

        all_verts = [s_verts]
        all_faces = [self.scene.faces]
        all_colors = [s_colors]
        all_ground = [self.scene.is_ground]
        v_offset = s_verts.shape[0]

        # 2) Drifting low-poly clouds
        for (x0, _, _, _, speed), (cv, cf, cc) in zip(self.cloud_specs, self.cloud_meshes):
            dx = ((x0 + t * speed + 16.0) % 32.0) - 16.0
            moved = cv.copy()
            moved[:, 0] += dx
            # Tint clouds softly toward horizon color
            tinted_c = np.clip(cc * 0.72 + horizon * 0.28, 0.0, 255.0)
            all_verts.append(moved)
            all_faces.append(cf + v_offset)
            all_colors.append(tinted_c)
            all_ground.append(np.zeros(cf.shape[0], dtype=bool))
            v_offset += moved.shape[0]

        # 3) Articulated low-poly songbirds
        for b_idx in range(NUM_BIRDS):
            if not self.sim.bird_visible[f, b_idx]:
                continue
            p = self.sim.bird_poses[f, b_idx]
            bv, bf, bc = build_bird_geometry(
                pos=p[:3],
                yaw=float(p[3]),
                pitch=float(p[4]),
                wing_angle=float(p[5]),
                head_dip=float(p[6]),
            )
            if self.sim.bird_rewinding[f, b_idx]:
                # Subtle cyan/magenta ghost highlight on rewinding bird
                bc = np.clip(bc * 0.78 + np.array([65, 225, 255], dtype=np.float32) * 0.22, 0.0, 255.0)
            all_verts.append(bv)
            all_faces.append(bf + v_offset)
            all_colors.append(bc)
            all_ground.append(np.zeros(bf.shape[0], dtype=bool))
            v_offset += bv.shape[0]

        verts = np.concatenate(all_verts, axis=0)
        faces = np.concatenate(all_faces, axis=0)
        colors = np.concatenate(all_colors, axis=0)
        is_ground = np.concatenate(all_ground, axis=0)

        # 4) Transform all vertices to camera space & project to 320x240 with PS1 vertex snapping
        cam_v = (verts - cam_pos) @ cam_rot.T
        tri_v = cam_v[faces]  # (F, 3, 3)

        # Near-plane cull
        min_z = tri_v[:, :, 2].min(axis=1)
        valid = min_z > 0.35

        # Face normals & flat directional sunlight in world space
        w_tri = verts[faces]
        e1 = w_tri[:, 1] - w_tri[:, 0]
        e2 = w_tri[:, 2] - w_tri[:, 0]
        normals = np.cross(e1, e2)
        n_len = np.linalg.norm(normals, axis=1, keepdims=True)
        valid &= (n_len[:, 0] > 1e-6)

        tri_v = tri_v[valid]
        normals = normals[valid] / n_len[valid]
        colors = colors[valid]
        is_ground = is_ground[valid]

        # Perspective projection with early-2000s integer/grid vertex snapping (1.5 px)
        focal = 265.0
        zs = tri_v[:, :, 2]
        sx = (tri_v[:, :, 0] / zs) * focal + (NATIVE_W * 0.5)
        sy = -(tri_v[:, :, 1] / zs) * focal + (NATIVE_H * 0.5)

        snap = 1.5
        sx = np.round(sx / snap) * snap
        sy = np.round(sy / snap) * snap

        # Screen-space frustum cull
        in_view = (
            (sx.max(axis=1) >= -8)
            & (sx.min(axis=1) <= NATIVE_W + 8)
            & (sy.max(axis=1) >= -8)
            & (sy.min(axis=1) <= NATIVE_H + 8)
        )
        tri_v = tri_v[in_view]
        normals = normals[in_view]
        colors = colors[in_view]
        is_ground = is_ground[in_view]
        sx = sx[in_view]
        sy = sy[in_view]

        # Directional sunlight (two-sided abs dot for thin blades/wings, boosted upward sun)
        ndotl = np.abs(normals @ SUN_DIR)
        shade = (0.42 + 0.64 * ndotl)[:, np.newaxis]
        lit = colors * shade * sun_tint

        # Atmospheric distance fog
        depths = tri_v[:, :, 2].mean(axis=1)
        fog_f = np.clip((depths - 5.5) / 14.5, 0.0, 0.88)[:, np.newaxis]
        final_rgb = np.clip(lit * (1.0 - fog_f) + fog_col * fog_f, 0.0, 255.0).astype(np.uint8)

        # Painter's algorithm sort (ground always sorts cleanly behind bird bath & props)
        sort_depths = depths + np.where(is_ground, 100.0, 0.0)
        order = np.argsort(-sort_depths)
        sx_i = sx.astype(np.int32)
        sy_i = sy.astype(np.int32)
        draw_poly = self.pg.draw.polygon
        canvas = self.canvas
        for idx in order:
            c = final_rgb[idx]
            pts = (
                (int(sx_i[idx, 0]), int(sy_i[idx, 0])),
                (int(sx_i[idx, 1]), int(sy_i[idx, 1])),
                (int(sx_i[idx, 2]), int(sy_i[idx, 2])),
            )
            draw_poly(canvas, (int(c[0]), int(c[1]), int(c[2])), pts)

        # 5) Concentric 3D pixel ripples projected onto the bird bath water disc
        active_rips = self.ripples_by_frame[f]
        if active_rips:
            angs = np.linspace(0.0, 2.0 * math.pi, 14, endpoint=False)
            ca, sa = np.cos(angs), np.sin(angs)
            for rip in active_rips:
                age = (f - rip.start_frame) / float(rip.duration_frames)
                if age < 0.0 or age >= 1.0:
                    continue
                for ring_off in (0.0, -0.22):
                    u_r = age + ring_off
                    if u_r <= 0.02 or u_r >= 1.0:
                        continue
                    rad = 0.06 + u_r * rip.max_radius
                    wx = rip.x + rad * ca
                    wz = rip.z + rad * sa
                    # Clip ripple cleanly inside water disc radius
                    radial = np.hypot(wx, wz)
                    scale_in = np.minimum(1.0, (BATH_WATER_RADIUS - 0.03) / np.maximum(radial, 1e-5))
                    wx *= scale_in
                    wz *= scale_in
                    pts_w = np.stack((wx, np.full_like(wx, BATH_WATER_Y + 0.015), wz), axis=1).astype(np.float32)
                    pts_c = (pts_w - cam_pos) @ cam_rot.T
                    if np.all(pts_c[:, 2] > 0.3):
                        rx = np.round((pts_c[:, 0] / pts_c[:, 2]) * focal + NATIVE_W * 0.5).astype(np.int32)
                        ry = np.round(-(pts_c[:, 1] / pts_c[:, 2]) * focal + NATIVE_H * 0.5).astype(np.int32)
                        fade = 1.0 - u_r
                        rc = np.clip(
                            water_col * (1.0 - fade) + np.array([232, 248, 255], dtype=np.float32) * fade,
                            0.0,
                            255.0,
                        )
                        self.pg.draw.lines(
                            canvas,
                            (int(rc[0]), int(rc[1]), int(rc[2])),
                            True,
                            [(int(x), int(y)) for x, y in zip(rx, ry)],
                            1,
                        )

        # 6) Reverse-time glitch RGB split + scanlines
        g_str = float(self.sim.glitch_strength[f])
        if g_str > 0.01:
            self._apply_glitch_postprocess(g_str, f)

        # 7) Pixelation intro (0:00-0:08) & outro (final 8s) — nearest-neighbor mosaic
        mosaic = mosaic_resolution_at(t, self.features.duration_sec)
        if mosaic is not None:
            mw, mh = mosaic
            tiny = self.pg.transform.scale(canvas, (mw, mh))
            self.pg.transform.scale(tiny, (NATIVE_W, NATIVE_H), canvas)

        return canvas


# ---------------------------------------------------------------------------
# Dual Mode Entrypoints: Live Preview (--visualize) & Offline Export (--export-video)
# ---------------------------------------------------------------------------


def _load_scene_pipeline(pygame_mod, track_name: str) -> tuple[Retro3DRenderer, np.ndarray, int, Path]:
    """Load audio, arrangement map, features, simulation cache, and renderer."""
    wav_path = track_master_wav(track_name)
    map_path = track_map_path(track_name)
    if not wav_path.exists() or not map_path.exists():
        raise FileNotFoundError(
            f"Missing {wav_path} or {map_path}; render first with: "
            f"python3 main.py --track {track_name} --render"
        )
    with map_path.open(encoding="utf-8") as fh:
        amap = json.load(fh)
    stereo, mono, sr = load_wav_mono_and_stereo(wav_path)
    features = extract_audio_features(mono, sr, amap)
    sim = run_simulation(features)
    renderer = Retro3DRenderer(pygame_mod, features, sim)
    return renderer, stereo, sr, wav_path


def run_visualizer(track_name: str = "bird_bath") -> int:
    """Launch 960x720 live preview synced to output/<track>/master.wav."""
    import pygame

    from player import Deck

    try:
        pygame.mixer.pre_init(SAMPLE_RATE, -16, 2, 1024)
        pygame.init()
        renderer, stereo, sr, _ = _load_scene_pipeline(pygame, track_name)
    except FileNotFoundError as exc:
        print(exc)
        return 1

    screen = pygame.display.set_mode((PREVIEW_W, PREVIEW_H))
    pygame.display.set_caption(f"Bird Bath — Retro 3D Visualizer ({NATIVE_W}x{NATIVE_H} -> {PREVIEW_W}x{PREVIEW_H})")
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
                    cur_s = deck.current_sample() / float(sr)
                    deck.seek_seconds(max(0.0, cur_s - 5.0))
                elif event.key == pygame.K_RIGHT:
                    cur_s = deck.current_sample() / float(sr)
                    deck.seek_seconds(min(renderer.features.duration_sec - 0.1, cur_s + 5.0))

        cur_sample = deck.current_sample()
        if deck.playing and cur_sample >= deck.total:
            deck.pause()
            deck.pos = 0
        t_sec = cur_sample / float(sr)
        frame_idx = min(renderer.features.total_frames - 1, int(t_sec * FPS))

        canvas = renderer.render_frame(frame_idx)
        pygame.transform.scale(canvas, (PREVIEW_W, PREVIEW_H), screen)
        pygame.display.flip()
        clock.tick(FPS)

    deck.pause()
    pygame.quit()
    return 0


def export_video(
    track_name: str = "bird_bath",
    output_path: Path | None = None,
    max_duration: float | None = None,
) -> int:
    """Deterministically render 30 FPS frames at 1280x960 and pipe into ffmpeg MP4."""
    if shutil.which("ffmpeg") is None:
        print("Error: ffmpeg is not installed or not found on PATH.")
        return 1

    if "DISPLAY" not in os.environ and "SDL_VIDEODRIVER" not in os.environ:
        os.environ["SDL_VIDEODRIVER"] = "dummy"
    os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

    import pygame

    pygame.init()
    try:
        renderer, _, _, wav_path = _load_scene_pipeline(pygame, track_name)
    except FileNotFoundError as exc:
        print(exc)
        pygame.quit()
        return 1

    out_dir = track_output_dir(track_name)
    out_dir.mkdir(parents=True, exist_ok=True)
    mp4_path = output_path if output_path is not None else (out_dir / f"{track_name}.mp4")

    total_frames = renderer.features.total_frames
    if max_duration is not None and max_duration > 0.0:
        total_frames = min(total_frames, max(1, int(round(max_duration * FPS))))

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
        f"{EXPORT_W}x{EXPORT_H}",
        "-r",
        str(FPS),
        "-i",
        "-",
        "-i",
        str(wav_path),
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
        f"Exporting {mp4_path} ({EXPORT_W}x{EXPORT_H} @ {FPS} FPS, "
        f"{total_frames} frames / {format_timestamp(total_frames / float(FPS))})..."
    )
    scaled_surf = pygame.Surface((EXPORT_W, EXPORT_H))
    t_start = time.monotonic()

    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
        assert proc.stdin is not None
        try:
            for frame_idx in range(total_frames):
                canvas = renderer.render_frame(frame_idx)
                pygame.transform.scale(canvas, (EXPORT_W, EXPORT_H), scaled_surf)
                proc.stdin.write(pygame.image.tobytes(scaled_surf, "RGB"))

                if frame_idx % 30 == 0 or frame_idx == total_frames - 1:
                    done = frame_idx + 1
                    pct = 100.0 * done / float(total_frames)
                    elapsed = max(0.001, time.monotonic() - t_start)
                    fps_rate = done / elapsed
                    eta = (total_frames - done) / max(0.1, fps_rate)
                    bar_w = 28
                    filled = int(bar_w * done / float(total_frames))
                    bar = "#" * filled + "-" * (bar_w - filled)
                    sys.stdout.write(
                        f"\r  [{bar}] {pct:5.1f}%  {done:4d}/{total_frames}  "
                        f"{fps_rate:5.1f} fps  ETA {int(eta):3d}s "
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
    elapsed_total = time.monotonic() - t_start
    print(f"Wrote video: {mp4_path} ({size_mb:.1f} MB) in {elapsed_total:.1f}s")
    return 0


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Retro 320x240 3D Bird Bath visualizer & ffmpeg MP4 exporter."
    )
    parser.add_argument("--track", default="bird_bath", help="Track name (default: bird_bath)")
    parser.add_argument(
        "--export-video",
        action="store_true",
        help="Export 1280x960 30 FPS MP4 via ffmpeg instead of live preview.",
    )
    parser.add_argument(
        "--duration",
        type=float,
        default=None,
        help="Optional duration cap in seconds for quick export tests.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint when running visualizer_bird_bath.py directly."""
    args = _parse_args(argv)
    if args.export_video:
        return export_video(track_name=args.track, max_duration=args.duration)
    return run_visualizer(track_name=args.track)


if __name__ == "__main__":
    sys.exit(main())
