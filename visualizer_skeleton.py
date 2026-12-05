#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright 2026 Dustin Massop
"""Low-poly 320x240 retro 3D dancing skeleton & bonfire visualizer for Skeleton."""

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

# Native retro low-res 3D canvas & output resolutions
NATIVE_W: int = 320
NATIVE_H: int = 240
PREVIEW_W: int = 960
PREVIEW_H: int = 720
EXPORT_W: int = 1280
EXPORT_H: int = 960
FPS: int = 30

# World scene anchors (Y up, +Z away from camera)
FIRE_POS: np.ndarray = np.array([0.0, 0.22, 3.65], dtype=np.float32)
MOON_DIR: np.ndarray = np.array([-0.36, 0.74, -0.57], dtype=np.float32)
MOON_DIR = MOON_DIR / float(np.linalg.norm(MOON_DIR))

# Dance routine IDs
ROUTINE_BOUNCE: int = 0       # Phonk Bounce & Head-Nod
ROUTINE_SIDESTEP: int = 1     # Side-Step Arm Swing
ROUTINE_RAVE_PUMP: int = 2    # Hands-Up Rave Pump
ROUTINE_SHUFFLE: int = 3      # Double-Time Footwork Shuffle
ROUTINE_DROPOUT_SWAY: int = 4 # Dropout Breakdown Sway (Bars 17-32)

# Extended mode (3-skeleton trio + dirt mounds) world anchors & pulled-back framing.
# Forward (toward camera) is +Z; bonfire sits at world origin behind the hero skeleton.
EXT_FIRE_POS: np.ndarray = np.array([0.0, 0.0, 0.0], dtype=np.float32)
EXT_FIRE_RADIUS: float = 0.85
EXT_HERO_POS: np.ndarray = np.array([0.0, 0.0, 2.15], dtype=np.float32)
EXT_MOUND_LEFT_POS: np.ndarray = np.array([-2.45, 0.0, 0.55], dtype=np.float32)
EXT_MOUND_RIGHT_POS: np.ndarray = np.array([2.45, 0.0, 0.55], dtype=np.float32)
EXT_MOUND_RADIUS: float = 0.65
EXT_FLANK_LEFT_POS: np.ndarray = np.array([-1.65, 0.0, 2.15], dtype=np.float32)
EXT_FLANK_RIGHT_POS: np.ndarray = np.array([1.65, 0.0, 2.15], dtype=np.float32)
EXT_MOON_DIR: np.ndarray = np.array([-0.36, 0.74, 0.57], dtype=np.float32)
EXT_MOON_DIR = EXT_MOON_DIR / float(np.linalg.norm(EXT_MOON_DIR))

STD_FOCAL: float = 275.0
EXT_FOCAL: float = 235.0
STD_CAM_DIST: float = 4.35
EXT_CAM_DIST: float = 5.80  # ~33% pulled back from hero skeleton + wider FOV

# Extended choreography normalized timeline boundaries (t_norm in [0, 1])
EXT_MOUND_START_NORM: float = 0.42
EXT_EMERGE_START_NORM: float = 0.48
EXT_WALK_START_NORM: float = 0.53
EXT_TRIO_START_NORM: float = 0.58


# ---------------------------------------------------------------------------
# Dual-Rate (1x & 2x) Audio Feature Extraction
# ---------------------------------------------------------------------------


@dataclass
class SkeletonAudioData:
    """Precomputed 30 FPS 1x/2x beat phases, bass RMS, high-transient flux & bar state."""

    duration_sec: float
    total_frames: int
    bpm: float
    beat_1x: np.ndarray        # (F,) continuous 1x quarter-note beat phase
    beat_2x: np.ndarray        # (F,) continuous 2x double-time eighth-note phase
    bar_float: np.ndarray      # (F,) continuous 0-based bar position (0..total_bars)
    in_dropout: np.ndarray     # (F,) bool mask for bass dropout bars
    bass_rms: np.ndarray       # (F,) [0..1] smoothed 1x bass envelope (stem_reese_bass.ogg)
    bass_pulse: np.ndarray     # (F,) [0..1] punchy 1x bass impact envelope
    high_rms: np.ndarray       # (F,) [0..1] 2x high-band energy (>2.2 kHz)
    high_flux: np.ndarray      # (F,) [0..1] 2x high-transient onset spikes
    total_bars: int = 48
    is_chorus: np.ndarray | None = None
    cowbell_rms: np.ndarray | None = None
    drums_rms: np.ndarray | None = None


def _compute_stem_rms_frames(
    mono: np.ndarray | None,
    total_frames: int,
    hop: int,
) -> np.ndarray | None:
    """Compute normalized, lightly smoothed per-frame RMS from an optional mono stem."""
    if mono is None or mono.shape[0] == 0:
        return None
    raw = np.zeros(total_frames, dtype=np.float32)
    n_samples = mono.shape[0]
    for f in range(total_frames):
        s0 = f * hop
        s1 = min(n_samples, s0 + hop)
        if s1 > s0:
            seg = mono[s0:s1]
            raw[f] = float(np.sqrt(np.mean(seg * seg)))
    p_val = float(np.percentile(raw, 97.0)) if raw.size else 1.0
    normed = np.clip(raw / max(1e-6, p_val), 0.0, 1.0).astype(np.float32)
    kernel = np.array([0.20, 0.50, 0.30], dtype=np.float32)
    return np.convolve(normed, kernel, mode="same").astype(np.float32)


def extract_skeleton_audio_data(
    master_mono: np.ndarray,
    sr: int,
    amap: dict,
    bass_mono: np.ndarray | None = None,
    cowbell_mono: np.ndarray | None = None,
    drums_mono: np.ndarray | None = None,
) -> SkeletonAudioData:
    """Compute deterministic 30 FPS dual-rate (1x/2x) audio envelopes from master & stems."""
    duration_sec = master_mono.shape[0] / float(sr)
    total_frames = max(1, int(round(duration_sec * FPS)))
    hop = max(1, int(round(sr / float(FPS))))
    bpm = float(amap.get("bpm", 140.0))

    t_arr = np.arange(total_frames, dtype=np.float32) / float(FPS)
    beat_1x = (t_arr * (bpm / 60.0)).astype(np.float32)
    beat_2x = (beat_1x * 2.0).astype(np.float32)
    bar_float = (beat_1x * 0.25).astype(np.float32)

    bars_meta = amap.get("bars", [])
    total_bars = int(amap.get("total_bars", len(bars_meta) or 48))
    if bars_meta:
        dropout_bar_flags = np.array(
            [
                (not bool(b.get("tracks", {}).get("reese_bass", {}).get("active", True)))
                and ("dropout" in str(b.get("section", "")).lower())
                for b in bars_meta
            ],
            dtype=bool,
        )
        chorus_bar_flags = np.array(
            [
                bool(b.get("tracks", {}).get("chorus_hook", {}).get("active", False))
                for b in bars_meta
            ],
            dtype=bool,
        )
        bar_indices = np.clip(np.floor(bar_float).astype(np.int32), 0, len(bars_meta) - 1)
        in_dropout = dropout_bar_flags[bar_indices]
        is_chorus = chorus_bar_flags[bar_indices]
    else:
        # Bars 17-32 (1-based) == 0-based bar_float in [16.0, 32.0)
        in_dropout = (bar_float >= 16.0) & (bar_float < 32.0)
        is_chorus = (np.floor(bar_float).astype(np.int32) % 16) >= 12

    use_stem = bass_mono is not None and bass_mono.shape[0] > 0
    raw_bass = np.zeros(total_frames, dtype=np.float32)
    raw_hi = np.zeros(total_frames, dtype=np.float32)
    raw_flux = np.zeros(total_frames, dtype=np.float32)

    prev_hi = 0.0
    for f in range(total_frames):
        s0 = f * hop
        s1 = min(master_mono.shape[0], s0 + hop)
        seg = master_mono[s0:s1]
        if seg.size < 16:
            continue

        spec = np.abs(np.fft.rfft(seg))
        freqs = np.fft.rfftfreq(seg.size, d=1.0 / float(sr))
        hi_mask = freqs >= 2200.0
        hi_val = float(np.mean(spec[hi_mask])) if np.any(hi_mask) else 0.0
        raw_hi[f] = hi_val
        raw_flux[f] = max(0.0, hi_val - prev_hi * 0.68)
        prev_hi = hi_val

        if use_stem and bass_mono is not None:
            b1 = min(bass_mono.shape[0], s1)
            b_seg = bass_mono[s0:b1]
            raw_bass[f] = float(np.sqrt(np.mean(b_seg * b_seg))) if b_seg.size > 0 else 0.0
        else:
            lo_mask = freqs < 140.0
            raw_bass[f] = float(np.mean(spec[lo_mask])) if np.any(lo_mask) else 0.0

    def _norm(arr: np.ndarray, pct: float = 97.5) -> np.ndarray:
        p_val = float(np.percentile(arr, pct)) if arr.size else 1.0
        return np.clip(arr / max(1e-6, p_val), 0.0, 1.0).astype(np.float32)

    bass_n = _norm(raw_bass, 96.0)
    hi_n = _norm(raw_hi, 97.5)
    flux_n = _norm(raw_flux, 98.0)

    k_smooth = np.ones(6, dtype=np.float32) / 6.0
    k_pulse = np.array([0.20, 0.50, 0.30], dtype=np.float32)
    bass_rms = np.convolve(bass_n, k_smooth, mode="same").astype(np.float32)
    bass_pulse = np.convolve(bass_n, k_pulse, mode="same").astype(np.float32)
    high_rms = np.convolve(hi_n, k_pulse, mode="same").astype(np.float32)
    high_flux = np.clip(flux_n, 0.0, 1.0).astype(np.float32)

    cowbell_rms = _compute_stem_rms_frames(cowbell_mono, total_frames, hop)
    if cowbell_rms is None:
        cowbell_rms = high_rms.copy()
    drums_rms = _compute_stem_rms_frames(drums_mono, total_frames, hop)
    if drums_rms is None:
        drums_rms = bass_pulse.copy()

    return SkeletonAudioData(
        duration_sec=duration_sec,
        total_frames=total_frames,
        bpm=bpm,
        beat_1x=beat_1x,
        beat_2x=beat_2x,
        bar_float=bar_float,
        in_dropout=in_dropout,
        bass_rms=bass_rms,
        bass_pulse=bass_pulse,
        high_rms=high_rms,
        high_flux=high_flux,
        total_bars=total_bars,
        is_chorus=is_chorus,
        cowbell_rms=cowbell_rms,
        drums_rms=drums_rms,
    )


# ---------------------------------------------------------------------------
# Pre-Simulated Bonfire Smoke & Ember Particles (Deterministic 30 FPS)
# ---------------------------------------------------------------------------


@dataclass
class BonfireParticleSim:
    """Precomputed 30 FPS smoke puffs and glowing embers rising from the bonfire."""

    # Each frame stores list of tuples:
    # smoke: (x, y, z, radius, alpha_shade)
    # embers: (x, y, z, size, brightness)
    smoke_frames: list[list[tuple[float, float, float, float, float]]]
    ember_frames: list[list[tuple[float, float, float, float, float]]]
    fire_power: np.ndarray     # (F,) [0.28..1.45] overall bonfire scale & intensity
    inner_flicker: np.ndarray  # (F,) [0..1] 2x rapid inner yellow flame flicker


def simulate_bonfire(
    audio: SkeletonAudioData,
    extended_mode: bool = False,
) -> BonfireParticleSim:
    """Deterministically simulate 1x bass-driven bonfire power & 2x smoke/ember particles."""
    rng = np.random.default_rng(14099)
    n_frames = audio.total_frames
    dt = 1.0 / float(FPS)
    fire_origin = np.array([0.0, 0.22, 0.0], dtype=np.float32) if extended_mode else FIRE_POS

    fire_power = np.zeros(n_frames, dtype=np.float32)
    inner_flicker = np.zeros(n_frames, dtype=np.float32)

    # Active smoke puffs: [x, y, z, vx, vy, vz, age, max_age, base_r]
    smokes: list[list[float]] = []
    # Active ember sparks: [x, y, z, vx, vy, vz, age, max_age, phase]
    embers: list[list[float]] = []

    smoke_frames: list[list[tuple[float, float, float, float, float]]] = []
    ember_frames: list[list[tuple[float, float, float, float, float]]] = []

    smoke_accum = 0.0
    ember_accum = 0.0
    cur_power = 0.85

    for f in range(n_frames):
        b1 = float(audio.beat_1x[f])
        b2 = float(audio.beat_2x[f])
        bass_r = float(audio.bass_rms[f])
        bass_p = float(audio.bass_pulse[f])
        hi_f = float(audio.high_flux[f])
        hi_r = float(audio.high_rms[f])
        bar_pos = float(audio.bar_float[f])
        dropout = bool(audio.in_dropout[f])

        # 1x beat pulse + bass RMS controls primary flame height & firelight surge
        beat_thump = max(0.0, math.cos(2.0 * math.pi * b1)) ** 2
        if dropout:
            if extended_mode:
                lookahead = min(n_frames - 1, f + int(4.0 * FPS))
                near_end = 1.0 if not bool(audio.in_dropout[lookahead]) else 0.0
                riser = 0.26 * near_end
            else:
                # Bars 17-32 bass dropout: low glowing smolder (rising during Bars 29-32 riser)
                riser = max(0.0, (bar_pos - 28.0) / 4.0) * 0.28
            target_power = 0.30 + 0.10 * hi_r + 0.08 * beat_thump + riser
        else:
            if extended_mode:
                if 128.0 <= bar_pos < 160.0 or 176.0 <= bar_pos < 184.0:
                    block_boost = 0.28
                elif bar_pos >= 64.0:
                    block_boost = 0.16
                else:
                    block_boost = 0.0
            else:
                # Block 3 (Bars 33-48) erupts even bigger on the bass return!
                block_boost = 0.24 if bar_pos >= 32.0 else 0.0
            target_power = 0.68 + 0.44 * bass_r + 0.28 * bass_p + 0.14 * beat_thump + block_boost

        alpha = 0.28 if target_power > cur_power else 0.14
        cur_power = cur_power + (target_power - cur_power) * alpha
        fire_power[f] = float(np.clip(cur_power, 0.26, 1.52))

        # 2x double-time high-transient inner yellow flame flicker
        flick = 0.50 + 0.50 * math.sin(2.0 * math.pi * b2 + 0.3 * math.sin(b1 * 3.1))
        inner_flicker[f] = float(np.clip(0.35 * flick + 0.65 * hi_f + 0.25 * hi_r, 0.0, 1.0))

        # Spawn low-poly smoke puffs (rate scales with 2x high transients & fire power)
        smoke_rate = (2.4 + 4.8 * hi_f + 1.8 * cur_power) if not dropout else (2.0 + 2.8 * hi_f)
        smoke_accum += smoke_rate * dt
        while smoke_accum >= 1.0:
            smoke_accum -= 1.0
            sx = float(fire_origin[0] + rng.uniform(-0.34, 0.34))
            sy = float(fire_origin[1] + 0.75 + 0.45 * cur_power)
            sz = float(fire_origin[2] + rng.uniform(-0.30, 0.30))
            vx = float(rng.uniform(-0.22, 0.36))
            vy = float(rng.uniform(0.85, 1.35) * (0.75 + 0.35 * cur_power))
            vz = float(rng.uniform(-0.14, 0.24))
            max_age = float(rng.uniform(3.0, 4.8))
            base_r = float(rng.uniform(0.18, 0.28))
            smokes.append([sx, sy, sz, vx, vy, vz, 0.0, max_age, base_r])

        # Spawn bright glowing embers on 2x transients & bass slams
        ember_rate = (4.0 + 14.0 * hi_f + 5.0 * bass_p) if not dropout else (2.5 + 6.0 * hi_f)
        ember_accum += ember_rate * dt
        while ember_accum >= 1.0:
            ember_accum -= 1.0
            ex = float(fire_origin[0] + rng.uniform(-0.42, 0.42))
            ey = float(fire_origin[1] + 0.35 + rng.uniform(0.0, 0.55 * cur_power))
            ez = float(fire_origin[2] + rng.uniform(-0.40, 0.40))
            evx = float(rng.uniform(-0.55, 0.72))
            evy = float(rng.uniform(1.5, 2.7) * (0.75 + 0.35 * cur_power))
            evz = float(rng.uniform(-0.38, 0.38))
            e_age = float(rng.uniform(1.0, 2.1))
            embers.append([ex, ey, ez, evx, evy, evz, 0.0, e_age, float(rng.uniform(0.0, 6.28))])

        # Step smoke puffs
        next_smokes: list[list[float]] = []
        s_snap: list[tuple[float, float, float, float, float]] = []
        for p in smokes:
            p[6] += dt
            if p[6] >= p[7]:
                continue
            life = p[6] / p[7]
            p[0] += (p[3] + 0.16 * math.sin(p[6] * 1.4 + p[8] * 8.0)) * dt
            p[1] += p[4] * (1.0 - 0.25 * life) * dt
            p[2] += p[5] * dt
            rad = p[8] * (1.0 + 2.05 * life)
            shade = max(0.0, 1.0 - life)
            next_smokes.append(p)
            s_snap.append((p[0], p[1], p[2], rad, shade))
        smokes = next_smokes[-26:]
        smoke_frames.append(s_snap[-26:])

        # Step glowing embers
        next_embers: list[list[float]] = []
        e_snap: list[tuple[float, float, float, float, float]] = []
        for e in embers:
            e[6] += dt
            if e[6] >= e[7]:
                continue
            life = e[6] / e[7]
            e[0] += (e[3] + 0.45 * math.sin(e[6] * 5.2 + e[8])) * dt
            e[1] += e[4] * (1.0 - 0.30 * life) * dt
            e[2] += (e[5] + 0.35 * math.cos(e[6] * 4.4 + e[8])) * dt
            bright = max(0.0, 1.0 - life * life)
            next_embers.append(e)
            e_snap.append((e[0], e[1], e[2], 0.032 * (1.0 - 0.4 * life), bright))
        embers = next_embers[-34:]
        ember_frames.append(e_snap[-34:])

    return BonfireParticleSim(
        smoke_frames=smoke_frames,
        ember_frames=ember_frames,
        fire_power=fire_power,
        inner_flicker=inner_flicker,
    )


# ---------------------------------------------------------------------------
# Low-Poly 3D Geometry Batch Helper
# ---------------------------------------------------------------------------


class PolyBatch:
    """Collects low-poly 3D vertices, triangles, flat RGB colors, emissive & sort bias."""

    def __init__(self) -> None:
        self.verts: list[tuple[float, float, float]] = []
        self.faces: list[tuple[int, int, int]] = []
        self.colors: list[tuple[int, int, int]] = []
        self.emissive: list[bool] = []
        self.bias: list[float] = []
        self.rim_boost: list[float] = []  # extra warm bonfire rim-lighting weight (e.g. skeleton bones)

    def add_v(self, x: float, y: float, z: float) -> int:
        idx = len(self.verts)
        self.verts.append((float(x), float(y), float(z)))
        return idx

    def add_tri(
        self,
        a: int,
        b: int,
        c: int,
        color: tuple[int, int, int],
        emissive: bool = False,
        bias: float = 0.0,
        rim: float = 0.0,
    ) -> None:
        self.faces.append((a, b, c))
        self.colors.append(color)
        self.emissive.append(emissive)
        self.bias.append(bias)
        self.rim_boost.append(rim)

    def add_quad(
        self,
        a: int,
        b: int,
        c: int,
        d: int,
        color: tuple[int, int, int],
        emissive: bool = False,
        bias: float = 0.0,
        rim: float = 0.0,
    ) -> None:
        self.add_tri(a, b, c, color, emissive=emissive, bias=bias, rim=rim)
        self.add_tri(a, c, d, color, emissive=emissive, bias=bias, rim=rim)

    def add_oriented_box(
        self,
        center: np.ndarray,
        rot: np.ndarray,
        sx: float,
        sy: float,
        sz: float,
        color: tuple[int, int, int],
        emissive: bool = False,
        bias: float = 0.0,
        rim: float = 0.0,
    ) -> None:
        """Append a 3D box centered at `center` rotated by 3x3 matrix `rot`."""
        hx, hy, hz = sx * 0.5, sy * 0.5, sz * 0.5
        local = np.array(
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
        world = local @ rot.T + center
        base = len(self.verts)
        for row in world:
            self.verts.append((float(row[0]), float(row[1]), float(row[2])))
        quads = (
            (0, 1, 2, 3),
            (5, 4, 7, 6),
            (4, 0, 3, 7),
            (1, 5, 6, 2),
            (3, 2, 6, 7),
            (4, 5, 1, 0),
        )
        for q0, q1, q2, q3 in quads:
            self.add_quad(
                base + q0,
                base + q1,
                base + q2,
                base + q3,
                color,
                emissive=emissive,
                bias=bias,
                rim=rim,
            )

    def add_bone_segment(
        self,
        p0: np.ndarray,
        p1: np.ndarray,
        radius: float,
        color: tuple[int, int, int],
        bias: float = 0.0,
        rim: float = 0.9,
    ) -> None:
        """Append a 4-sided low-poly tapered bone prism connecting 3D joints p0 -> p1."""
        vec = p1 - p0
        length = float(np.linalg.norm(vec))
        if length < 1e-4:
            return
        axis = vec / length
        ref = np.array([0.0, 1.0, 0.0], dtype=np.float32)
        if abs(float(np.dot(axis, ref))) > 0.92:
            ref = np.array([1.0, 0.0, 0.0], dtype=np.float32)
        u = np.cross(axis, ref)
        u /= float(np.linalg.norm(u))
        v = np.cross(axis, u)

        # Slightly wider knobby joint ends, slimmer mid-shaft
        r0 = radius * 1.12
        r1 = radius * 0.96
        dirs = (u, v, -u, -v)
        b0 = [self.add_v(*(p0 + d * r0)) for d in dirs]
        b1 = [self.add_v(*(p1 + d * r1)) for d in dirs]
        for i in range(4):
            j = (i + 1) % 4
            self.add_quad(b0[i], b0[j], b1[j], b1[i], color, bias=bias, rim=rim)
        self.add_quad(b0[0], b0[3], b0[2], b0[1], color, bias=bias, rim=rim)
        self.add_quad(b1[0], b1[1], b1[2], b1[3], color, bias=bias, rim=rim)

    def add_cone(
        self,
        base_center: np.ndarray,
        tip_pos: np.ndarray,
        radius: float,
        sides: int,
        color: tuple[int, int, int],
        emissive: bool = False,
        bias: float = 0.0,
        rim: float = 0.0,
    ) -> None:
        """Append a low-poly faceted cone (ideal for animated bonfire flame tongues & pines)."""
        ring = []
        for i in range(sides):
            ang = 2.0 * math.pi * i / float(sides)
            ring.append(
                self.add_v(
                    float(base_center[0]) + math.cos(ang) * radius,
                    float(base_center[1]),
                    float(base_center[2]) + math.sin(ang) * radius,
                )
            )
        tip = self.add_v(float(tip_pos[0]), float(tip_pos[1]), float(tip_pos[2]))
        for i in range(sides):
            j = (i + 1) % sides
            self.add_tri(ring[i], ring[j], tip, color, emissive=emissive, bias=bias, rim=rim)

    def add_octahedron(
        self,
        center: np.ndarray,
        radius: float,
        color: tuple[int, int, int],
        emissive: bool = False,
        bias: float = 0.0,
        rim: float = 0.0,
    ) -> None:
        """Append a crisp 8-face low-poly octahedron (joint balls, smoke puffs, embers, stones)."""
        cx, cy, cz = float(center[0]), float(center[1]), float(center[2])
        r = float(radius)
        top = self.add_v(cx, cy + r, cz)
        bot = self.add_v(cx, cy - r, cz)
        ring = [
            self.add_v(cx + r, cy, cz),
            self.add_v(cx, cy, cz + r),
            self.add_v(cx - r, cy, cz),
            self.add_v(cx, cy, cz - r),
        ]
        for i in range(4):
            j = (i + 1) % 4
            self.add_tri(ring[i], ring[j], top, color, emissive=emissive, bias=bias, rim=rim)
            self.add_tri(ring[j], ring[i], bot, color, emissive=emissive, bias=bias, rim=rim)


# ---------------------------------------------------------------------------
# 3D Rotation Helpers & Hierarchical Dancing Skeleton
# ---------------------------------------------------------------------------


def _rot_x(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=np.float32)


def _rot_y(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float32)


def _rot_z(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)


def _euler_xyz(rx: float, ry: float, rz: float) -> np.ndarray:
    return (_rot_y(ry) @ _rot_x(rx) @ _rot_z(rz)).astype(np.float32)


@dataclass
class SkeletonPose:
    """Articulated joint angles & pelvis translation for the dancing low-poly skeleton."""

    hip_x: float = 0.0
    hip_y: float = 0.94
    hip_z: float = 0.0
    pelvis_yaw: float = 0.0
    pelvis_roll: float = 0.0
    torso_pitch: float = 0.0
    torso_yaw: float = 0.0
    torso_roll: float = 0.0
    head_pitch: float = 0.0
    head_yaw: float = 0.0
    head_roll: float = 0.0
    jaw_open: float = 0.0
    # Left / right shoulder (pitch, roll) & elbow flex & wrist snap
    l_sh_pitch: float = 0.2
    l_sh_roll: float = 0.25
    l_elbow: float = 0.45
    l_wrist_snap: float = 0.0
    r_sh_pitch: float = 0.2
    r_sh_roll: float = -0.25
    r_elbow: float = 0.45
    r_wrist_snap: float = 0.0
    # Left / right hip (pitch, roll) & knee flex & ankle pitch
    l_hip_pitch: float = -0.15
    l_hip_roll: float = 0.12
    l_knee: float = 0.30
    r_hip_pitch: float = -0.15
    r_hip_roll: float = -0.12
    r_knee: float = 0.30


def _lerp_pose(p0: SkeletonPose, p1: SkeletonPose, w: float) -> SkeletonPose:
    """Smoothly blend all joint fields of two SkeletonPose instances by w in [0, 1]."""
    kw = {}
    for field_name in p0.__dataclass_fields__:
        v0 = float(getattr(p0, field_name))
        v1 = float(getattr(p1, field_name))
        kw[field_name] = v0 * (1.0 - w) + v1 * w
    return SkeletonPose(**kw)


def routine_for_bar(bar_idx: int) -> int:
    """Map 0-based bar index (0..47) to one of the 5 cycling dance routines."""
    if 16 <= bar_idx < 28:
        return ROUTINE_DROPOUT_SWAY
    if 28 <= bar_idx < 32:
        # Chorus II builds from breakdown into hands-up rave pump!
        return ROUTINE_RAVE_PUMP if bar_idx >= 30 else ROUTINE_DROPOUT_SWAY
    if bar_idx in (12, 13, 14, 15, 44, 45, 46, 47):
        return ROUTINE_RAVE_PUMP
    if bar_idx < 4:
        return ROUTINE_BOUNCE
    if bar_idx < 8:
        return ROUTINE_SIDESTEP
    if bar_idx < 12:
        return ROUTINE_SHUFFLE
    if bar_idx < 36:
        return ROUTINE_BOUNCE
    if bar_idx < 40:
        return ROUTINE_SHUFFLE
    return ROUTINE_SIDESTEP


def _evaluate_routine(
    routine_id: int,
    b1: float,
    b2: float,
    bass_r: float,
    bass_p: float,
    hi_f: float,
) -> SkeletonPose:
    """Compute articulated joint angles for routine_id using 1x & 2x audio-reactive phases."""
    p1 = 2.0 * math.pi * b1            # 1x beat cycle (140 BPM)
    p1_half = math.pi * b1             # half-bar alternating L/R cycle
    p2 = 2.0 * math.pi * b2            # 2x double-time eighth-note cycle

    bounce_1x = (0.5 - 0.5 * math.cos(p1)) * (0.45 + 0.55 * bass_r + 0.25 * bass_p)
    nod_2x = math.sin(p2) * (0.12 + 0.16 * hi_f)
    snap_2x = math.sin(p2) * (0.28 + 0.42 * hi_f)

    if routine_id == ROUTINE_BOUNCE:
        # 1) Phonk Bounce & Head-Nod: wide stance knee bounce, skull nod, alternating arm pump
        alt = math.sin(p1_half)
        return SkeletonPose(
            hip_x=0.08 * alt,
            hip_y=0.92 - 0.16 * bounce_1x,
            pelvis_yaw=0.18 * alt,
            pelvis_roll=0.08 * alt,
            torso_pitch=0.14 + 0.12 * bounce_1x,
            torso_yaw=-0.22 * alt,
            torso_roll=-0.06 * alt,
            head_pitch=-0.10 + 0.22 * bounce_1x + nod_2x,
            head_yaw=0.16 * alt,
            head_roll=0.08 * math.cos(p1_half),
            jaw_open=0.06 + 0.18 * bass_p + 0.12 * hi_f,
            l_sh_pitch=0.55 + 0.45 * max(0.0, alt) + 0.18 * bounce_1x,
            l_sh_roll=0.42,
            l_elbow=1.15 + 0.30 * max(0.0, alt),
            l_wrist_snap=snap_2x,
            r_sh_pitch=0.55 + 0.45 * max(0.0, -alt) + 0.18 * bounce_1x,
            r_sh_roll=-0.42,
            r_elbow=1.15 + 0.30 * max(0.0, -alt),
            r_wrist_snap=-snap_2x,
            l_hip_pitch=0.30 + 0.34 * bounce_1x,
            l_hip_roll=0.22,
            l_knee=0.58 + 0.64 * bounce_1x,
            r_hip_pitch=0.30 + 0.34 * bounce_1x,
            r_hip_roll=-0.22,
            r_knee=0.58 + 0.64 * bounce_1x,
        )

    if routine_id == ROUTINE_SIDESTEP:
        # 2) Side-Step Arm Swing: lateral weight shift with swinging elbows & ribcage twist
        sway = math.sin(p1_half)
        step_lift = max(0.0, math.sin(p1))
        return SkeletonPose(
            hip_x=0.38 * sway,
            hip_y=0.95 - 0.11 * bounce_1x + 0.04 * abs(sway),
            pelvis_yaw=0.32 * sway,
            pelvis_roll=-0.14 * sway,
            torso_pitch=0.10 + 0.06 * bounce_1x,
            torso_yaw=-0.42 * sway,
            torso_roll=0.16 * sway,
            head_pitch=0.05 + nod_2x,
            head_yaw=0.34 * sway,
            head_roll=-0.14 * sway,
            jaw_open=0.05 + 0.14 * hi_f,
            l_sh_pitch=0.72 * sway + 0.35,
            l_sh_roll=0.58 + 0.22 * abs(sway),
            l_elbow=1.15 - 0.35 * sway,
            l_wrist_snap=snap_2x,
            r_sh_pitch=-0.72 * sway + 0.35,
            r_sh_roll=-0.58 - 0.22 * abs(sway),
            r_elbow=1.15 + 0.35 * sway,
            r_wrist_snap=-snap_2x,
            l_hip_pitch=0.22 + 0.48 * max(0.0, sway) * step_lift,
            l_hip_roll=0.20 + 0.18 * max(0.0, sway),
            l_knee=0.36 + 0.78 * max(0.0, sway) * step_lift + 0.26 * bounce_1x,
            r_hip_pitch=0.22 + 0.48 * max(0.0, -sway) * step_lift,
            r_hip_roll=-0.20 - 0.18 * max(0.0, -sway),
            r_knee=0.36 + 0.78 * max(0.0, -sway) * step_lift + 0.26 * bounce_1x,
        )

    if routine_id == ROUTINE_RAVE_PUMP:
        # 3) Hands-Up Rave Pump: alternating overhead fist pumps with hip sway
        pump_l = 0.5 + 0.5 * math.sin(p1)
        pump_r = 0.5 - 0.5 * math.sin(p1)
        hip_s = math.sin(p1_half)
        return SkeletonPose(
            hip_x=0.18 * hip_s,
            hip_y=0.94 - 0.14 * bounce_1x,
            pelvis_yaw=0.22 * hip_s,
            pelvis_roll=0.14 * hip_s,
            torso_pitch=-0.06 + 0.08 * bounce_1x,
            torso_yaw=-0.18 * hip_s,
            torso_roll=-0.12 * hip_s,
            head_pitch=-0.14 + nod_2x * 1.25,
            head_yaw=0.18 * math.cos(p1_half),
            head_roll=0.14 * hip_s,
            jaw_open=0.14 + 0.24 * bass_p + 0.14 * hi_f,
            l_sh_pitch=2.25 + 0.52 * pump_l,
            l_sh_roll=0.40 + 0.20 * pump_l,
            l_elbow=0.45 + 0.48 * (1.0 - pump_l),
            l_wrist_snap=snap_2x * 1.1,
            r_sh_pitch=2.25 + 0.52 * pump_r,
            r_sh_roll=-0.40 - 0.20 * pump_r,
            r_elbow=0.45 + 0.48 * (1.0 - pump_r),
            r_wrist_snap=-snap_2x * 1.1,
            l_hip_pitch=0.26 + 0.28 * bounce_1x,
            l_hip_roll=0.22,
            l_knee=0.48 + 0.54 * bounce_1x,
            r_hip_pitch=0.26 + 0.28 * bounce_1x,
            r_hip_roll=-0.22,
            r_knee=0.48 + 0.54 * bounce_1x,
        )

    if routine_id == ROUTINE_SHUFFLE:
        # 4) Double-Time Footwork Shuffle: rapid alternating heel-toe kicks & torso lean
        kick_l = max(0.0, math.sin(p1))
        kick_r = max(0.0, -math.sin(p1))
        fast_tw = math.sin(p2 * 0.5)
        return SkeletonPose(
            hip_x=0.18 * fast_tw,
            hip_y=0.96 - 0.11 * abs(math.sin(p1)) - 0.04 * bass_p,
            pelvis_yaw=0.28 * fast_tw,
            pelvis_roll=-0.12 * fast_tw,
            torso_pitch=0.16 + 0.08 * bounce_1x,
            torso_yaw=-0.34 * fast_tw,
            torso_roll=0.14 * fast_tw,
            head_pitch=-0.04 + nod_2x * 1.15,
            head_yaw=0.24 * fast_tw,
            head_roll=-0.10 * fast_tw,
            jaw_open=0.06 + 0.18 * hi_f,
            l_sh_pitch=0.42 + 0.78 * kick_r,
            l_sh_roll=0.52,
            l_elbow=1.25,
            l_wrist_snap=snap_2x,
            r_sh_pitch=0.42 + 0.78 * kick_l,
            r_sh_roll=-0.52,
            r_elbow=1.25,
            r_wrist_snap=-snap_2x,
            l_hip_pitch=0.14 + 0.88 * kick_l - 0.18 * kick_r,
            l_hip_roll=0.18 + 0.16 * kick_l,
            l_knee=0.22 + 0.92 * kick_l,
            r_hip_pitch=0.14 + 0.88 * kick_r - 0.18 * kick_l,
            r_hip_roll=-0.18 - 0.16 * kick_r,
            r_knee=0.22 + 0.92 * kick_r,
        )

    # 5) ROUTINE_DROPOUT_SWAY: dramatic slower wide-arm sway & head tilt during Bars 17-32 dropout
    slow_sw = math.sin(0.5 * p1_half)
    med_sw = math.cos(p1_half)
    return SkeletonPose(
        hip_x=0.22 * slow_sw,
        hip_y=0.96 - 0.04 * abs(med_sw),
        pelvis_yaw=0.20 * slow_sw,
        pelvis_roll=0.10 * slow_sw,
        torso_pitch=-0.06 + 0.08 * med_sw,
        torso_yaw=0.26 * slow_sw,
        torso_roll=0.20 * slow_sw,
        head_pitch=-0.16 + 0.10 * med_sw + nod_2x * 0.7,
        head_yaw=-0.28 * slow_sw,
        head_roll=0.28 * slow_sw,
        jaw_open=0.08 + 0.14 * hi_f,
        l_sh_pitch=0.55 + 0.34 * med_sw,
        l_sh_roll=1.18 + 0.24 * slow_sw,
        l_elbow=0.40 + 0.22 * abs(med_sw),
        l_wrist_snap=snap_2x * 0.8,
        r_sh_pitch=0.55 - 0.34 * med_sw,
        r_sh_roll=-1.18 + 0.24 * slow_sw,
        r_elbow=0.40 + 0.22 * abs(med_sw),
        r_wrist_snap=-snap_2x * 0.8,
        l_hip_pitch=0.18 + 0.10 * max(0.0, slow_sw),
        l_hip_roll=0.24,
        l_knee=0.32 + 0.14 * max(0.0, slow_sw),
        r_hip_pitch=0.18 + 0.10 * max(0.0, -slow_sw),
        r_hip_roll=-0.24,
        r_knee=0.32 + 0.14 * max(0.0, -slow_sw),
    )


def _smoothstep(val: float) -> float:
    """Clamp val to [0, 1] and apply C1 cubic Hermite smoothstep."""
    u = max(0.0, min(1.0, float(val)))
    return u * u * (3.0 - 2.0 * u)


def routine_for_bar_extended(bar_idx: int, in_dropout: bool, is_chorus: bool) -> int:
    """Map any 0-based bar index across 192-bar skeleton_extended to a dance routine."""
    if in_dropout:
        # Last 2 bars of a 16-bar dropout rise into hands-up rave pump!
        return ROUTINE_RAVE_PUMP if (bar_idx % 16) >= 14 else ROUTINE_DROPOUT_SWAY
    if is_chorus:
        return ROUTINE_RAVE_PUMP
    cycle = (ROUTINE_BOUNCE, ROUTINE_SIDESTEP, ROUTINE_SHUFFLE)
    return cycle[(bar_idx // 4) % len(cycle)]


def compute_skeleton_pose(
    audio: SkeletonAudioData,
    f: int,
    extended_mode: bool = False,
) -> SkeletonPose:
    """Compute smoothly crossfaded articulated pose across cycling routines at frame f."""
    b1 = float(audio.beat_1x[f])
    b2 = float(audio.beat_2x[f])
    bar_f = float(audio.bar_float[f])
    bass_r = float(audio.bass_rms[f])
    bass_p = float(audio.bass_pulse[f])
    hi_f = float(audio.high_flux[f])

    if not extended_mode:
        bar_i = max(0, min(47, int(math.floor(bar_f))))
        cur_r = routine_for_bar(bar_i)
        pose_cur = _evaluate_routine(cur_r, b1, b2, bass_r, bass_p, hi_f)
        if bar_i > 0:
            prev_r = routine_for_bar(bar_i - 1)
            frac_in_bar = bar_f - float(bar_i)
            if prev_r != cur_r and frac_in_bar < 0.35:
                u = frac_in_bar / 0.35
                w = 0.5 * (1.0 - math.cos(math.pi * u))
                pose_prev = _evaluate_routine(prev_r, b1, b2, bass_r, bass_p, hi_f)
                return _lerp_pose(pose_prev, pose_cur, w)
        return pose_cur

    max_bar = max(1, int(audio.total_bars)) - 1
    bar_i = max(0, min(max_bar, int(math.floor(bar_f))))
    drop_f = bool(audio.in_dropout[f])
    chor_f = bool(audio.is_chorus[f]) if audio.is_chorus is not None else ((bar_i % 16) >= 12)
    cur_r = routine_for_bar_extended(bar_i, drop_f, chor_f)
    cowbell_r = (
        float(audio.cowbell_rms[f])
        if audio.cowbell_rms is not None
        else float(audio.high_rms[f])
    )
    drums_r = float(audio.drums_rms[f]) if audio.drums_rms is not None else bass_p
    eff_hi = min(1.0, hi_f * 0.65 + cowbell_r * 0.55)
    eff_bp = min(1.0, bass_p * 0.65 + drums_r * 0.45)
    pose_cur = _evaluate_routine(cur_r, b1, b2, bass_r, eff_bp, eff_hi)

    if bar_i > 0:
        prev_f = max(0, f - int(round((60.0 / max(1.0, audio.bpm)) * 4.0 * FPS)))
        prev_drop = bool(audio.in_dropout[prev_f])
        prev_chor = (
            bool(audio.is_chorus[prev_f])
            if audio.is_chorus is not None
            else (((bar_i - 1) % 16) >= 12)
        )
        prev_r = routine_for_bar_extended(bar_i - 1, prev_drop, prev_chor)
        frac_in_bar = bar_f - float(bar_i)
        if prev_r != cur_r and frac_in_bar < 0.35:
            u = frac_in_bar / 0.35
            w = 0.5 * (1.0 - math.cos(math.pi * u))
            pose_prev = _evaluate_routine(prev_r, b1, b2, bass_r, eff_bp, eff_hi)
            return _lerp_pose(pose_prev, pose_cur, w)
    return pose_cur


@dataclass(frozen=True)
class ExtendedChoreographyState:  # pylint: disable=too-many-instance-attributes
    """Deterministic mid-track emergence & 3-skeleton trio choreography state."""

    t_norm: float
    phase: str  # "solo", "mound_rise", "emerge", "walk", "trio"
    mound_rise: float
    dirt_speck_intensity: float
    flank_visible: bool
    hero_pos: tuple[float, float, float]
    hero_yaw: float
    left_pos: tuple[float, float, float]
    right_pos: tuple[float, float, float]
    left_yaw: float
    right_yaw: float
    emerge_progress: float
    walk_progress: float
    trio_blend: float


def evaluate_extended_choreography(t_norm: float) -> ExtendedChoreographyState:
    """Evaluate exact spatial positions, headings, and stage progress for t_norm in [0, 1]."""
    t_n = max(0.0, min(1.0, float(t_norm)))
    hero_pos = (float(EXT_HERO_POS[0]), float(EXT_HERO_POS[1]), float(EXT_HERO_POS[2]))
    hero_yaw = math.pi  # Facing +Z toward the pulled-back extended camera

    l_start = (
        float(EXT_MOUND_LEFT_POS[0]),
        float(EXT_MOUND_LEFT_POS[1]),
        float(EXT_MOUND_LEFT_POS[2]),
    )
    r_start = (
        float(EXT_MOUND_RIGHT_POS[0]),
        float(EXT_MOUND_RIGHT_POS[1]),
        float(EXT_MOUND_RIGHT_POS[2]),
    )
    l_end = (
        float(EXT_FLANK_LEFT_POS[0]),
        float(EXT_FLANK_LEFT_POS[1]),
        float(EXT_FLANK_LEFT_POS[2]),
    )
    r_end = (
        float(EXT_FLANK_RIGHT_POS[0]),
        float(EXT_FLANK_RIGHT_POS[1]),
        float(EXT_FLANK_RIGHT_POS[2]),
    )

    # Local forward (0, 0, -1) rotated by _rot_y(yaw) points along (-sin(yaw), 0, -cos(yaw)).
    # Left walks (+0.80, +1.60); Right walks (-0.80, +1.60).
    walk_angle = math.atan2(abs(l_end[0] - l_start[0]), abs(l_end[2] - l_start[2]))
    left_walk_yaw = math.pi + walk_angle
    right_walk_yaw = math.pi - walk_angle

    if t_n < EXT_MOUND_START_NORM:
        return ExtendedChoreographyState(
            t_norm=t_n,
            phase="solo",
            mound_rise=0.0,
            dirt_speck_intensity=0.0,
            flank_visible=False,
            hero_pos=hero_pos,
            hero_yaw=hero_yaw,
            left_pos=l_start,
            right_pos=r_start,
            left_yaw=left_walk_yaw,
            right_yaw=right_walk_yaw,
            emerge_progress=0.0,
            walk_progress=0.0,
            trio_blend=0.0,
        )

    if t_n < EXT_EMERGE_START_NORM:
        u = (t_n - EXT_MOUND_START_NORM) / (EXT_EMERGE_START_NORM - EXT_MOUND_START_NORM)
        rise = _smoothstep(u)
        specks = math.sin(math.pi * max(0.0, min(1.0, u)))
        return ExtendedChoreographyState(
            t_norm=t_n,
            phase="mound_rise",
            mound_rise=rise,
            dirt_speck_intensity=specks,
            flank_visible=False,
            hero_pos=hero_pos,
            hero_yaw=hero_yaw,
            left_pos=l_start,
            right_pos=r_start,
            left_yaw=left_walk_yaw,
            right_yaw=right_walk_yaw,
            emerge_progress=0.0,
            walk_progress=0.0,
            trio_blend=0.0,
        )

    if t_n < EXT_WALK_START_NORM:
        u = (t_n - EXT_EMERGE_START_NORM) / (EXT_WALK_START_NORM - EXT_EMERGE_START_NORM)
        return ExtendedChoreographyState(
            t_norm=t_n,
            phase="emerge",
            mound_rise=1.0,
            dirt_speck_intensity=max(0.0, 1.0 - 0.55 * u),
            flank_visible=True,
            hero_pos=hero_pos,
            hero_yaw=hero_yaw,
            left_pos=l_start,
            right_pos=r_start,
            left_yaw=left_walk_yaw,
            right_yaw=right_walk_yaw,
            emerge_progress=u,
            walk_progress=0.0,
            trio_blend=0.0,
        )

    if t_n < EXT_TRIO_START_NORM:
        u = (t_n - EXT_WALK_START_NORM) / (EXT_TRIO_START_NORM - EXT_WALK_START_NORM)
        s = _smoothstep(u)
        lx = l_start[0] + (l_end[0] - l_start[0]) * s
        lz = l_start[2] + (l_end[2] - l_start[2]) * s
        rx = r_start[0] + (r_end[0] - r_start[0]) * s
        rz = r_start[2] + (r_end[2] - r_start[2]) * s

        # Smoothly turn to face forward (+Z) during final 30% of the walk
        turn_w = _smoothstep((u - 0.70) / 0.30)
        lyaw = left_walk_yaw * (1.0 - turn_w) + hero_yaw * turn_w
        ryaw = right_walk_yaw * (1.0 - turn_w) + hero_yaw * turn_w
        trio_w = _smoothstep((u - 0.80) / 0.20)
        return ExtendedChoreographyState(
            t_norm=t_n,
            phase="walk",
            mound_rise=1.0,
            dirt_speck_intensity=max(0.0, 0.45 * (1.0 - 2.2 * u)),
            flank_visible=True,
            hero_pos=hero_pos,
            hero_yaw=hero_yaw,
            left_pos=(lx, 0.0, lz),
            right_pos=(rx, 0.0, rz),
            left_yaw=lyaw,
            right_yaw=ryaw,
            emerge_progress=1.0,
            walk_progress=u,
            trio_blend=trio_w,
        )

    return ExtendedChoreographyState(
        t_norm=t_n,
        phase="trio",
        mound_rise=1.0,
        dirt_speck_intensity=0.0,
        flank_visible=True,
        hero_pos=hero_pos,
        hero_yaw=hero_yaw,
        left_pos=l_end,
        right_pos=r_end,
        left_yaw=hero_yaw,
        right_yaw=hero_yaw,
        emerge_progress=1.0,
        walk_progress=1.0,
        trio_blend=1.0,
    )


def _pose_emerge_from_mound(u: float, side: int, b1: float) -> SkeletonPose:
    """Procedural pull-out pose: hands claw mound rim -> heave torso -> stand clear."""
    p = max(0.0, min(1.0, float(u)))
    # Subtle natural timing offset between left (-1) and right (+1) skeleton
    wobble = 0.08 * math.sin(2.0 * math.pi * b1 + side * 1.1)

    if p < 0.35:
        # Phase 2a: Arms reach up & forward to grip mound rim as skull breaches the earth
        s = _smoothstep(p / 0.35)
        hip_y = -1.12 + 0.90 * s
        sh_p = 2.35 - 0.90 * s
        elb = 0.55 + 0.45 * s
        torso_p = 0.26 + 0.16 * s
        head_p = -0.32 + 0.20 * s
        hip_p = 0.55
        knee = 1.05
    elif p < 0.75:
        # Phase 2b: Push down on rim, heave ribcage and pelvis clear of the mound
        s = _smoothstep((p - 0.35) / 0.40)
        hip_y = -0.22 + 1.02 * s
        sh_p = 1.45 - 1.15 * s
        elb = 1.00 - 0.62 * s
        torso_p = 0.42 - 0.24 * s
        head_p = -0.12 + 0.12 * s
        hip_p = 0.55 - 0.30 * s
        knee = 1.05 - 0.60 * s
    else:
        # Phase 2c: Pull legs clear, stand upright on mound rim ready to step forward
        s = _smoothstep((p - 0.75) / 0.25)
        hip_y = 0.80 + 0.14 * s
        sh_p = 0.30 - 0.10 * s
        elb = 0.38 + 0.14 * s
        torso_p = 0.18 - 0.08 * s
        head_p = 0.0
        hip_p = 0.25 - 0.10 * s
        knee = 0.45 - 0.20 * s

    return SkeletonPose(
        hip_x=0.0,
        hip_y=hip_y,
        pelvis_yaw=0.08 * side * (1.0 - p),
        pelvis_roll=0.06 * wobble,
        torso_pitch=torso_p,
        torso_yaw=-0.10 * side * math.sin(math.pi * p),
        torso_roll=0.05 * wobble,
        head_pitch=head_p,
        head_yaw=0.14 * side * math.sin(math.pi * p),
        head_roll=0.08 * wobble,
        jaw_open=0.12 * math.sin(math.pi * p),
        l_sh_pitch=sh_p + 0.08 * side,
        l_sh_roll=0.42,
        l_elbow=elb,
        l_wrist_snap=0.18 * wobble,
        r_sh_pitch=sh_p - 0.08 * side,
        r_sh_roll=-0.42,
        r_elbow=elb,
        r_wrist_snap=-0.18 * wobble,
        l_hip_pitch=hip_p,
        l_hip_roll=0.16,
        l_knee=knee,
        r_hip_pitch=hip_p,
        r_hip_roll=-0.16,
        r_knee=knee,
    )


def _pose_walk_forward(u: float, side: int) -> SkeletonPose:
    """Clean 2-step procedural walk cycle stepping off mound rim to dance formation."""
    p = max(0.0, min(1.0, float(u)))
    # 2 full stride cycles (4 alternating steps) with subtle left/right stagger
    phase = 2.0 * math.pi * 2.0 * p + (0.45 if side > 0 else 0.0)
    stride = math.sin(phase)
    # Smooth step-down from mound rim during initial 25% of walk
    rim_drop = 0.14 * (1.0 - _smoothstep(p / 0.25))
    # Damp stride amplitude slightly at arrival for seamless handoff into dance
    amp = 1.0 - 0.55 * _smoothstep((p - 0.80) / 0.20)
    st = stride * amp

    return SkeletonPose(
        hip_x=0.04 * st,
        hip_y=0.94 + rim_drop + 0.05 * abs(st),
        pelvis_yaw=0.12 * st,
        pelvis_roll=-0.06 * st,
        torso_pitch=0.11,
        torso_yaw=-0.16 * st,
        torso_roll=0.06 * st,
        head_pitch=-0.04,
        head_yaw=0.08 * st,
        head_roll=-0.04 * st,
        jaw_open=0.06,
        l_sh_pitch=0.18 - 0.54 * st,
        l_sh_roll=0.30,
        l_elbow=0.58 + 0.25 * max(0.0, -st),
        l_wrist_snap=0.10 * st,
        r_sh_pitch=0.18 + 0.54 * st,
        r_sh_roll=-0.30,
        r_elbow=0.58 + 0.25 * max(0.0, st),
        r_wrist_snap=-0.10 * st,
        l_hip_pitch=0.14 + 0.60 * st,
        l_hip_roll=0.12,
        l_knee=0.22 + 0.72 * max(0.0, st),
        r_hip_pitch=0.14 - 0.60 * st,
        r_hip_roll=-0.12,
        r_knee=0.22 + 0.72 * max(0.0, -st),
    )


def compute_trio_pose(
    base_pose: SkeletonPose,
    side: int,
    b1: float,
    b2: float,
    cowbell_r: float,
    hi_f: float,
) -> SkeletonPose:
    """Adapt hero dance pose for center (0) or mirrored left (-1) / right (+1) dancers.

    All three share the 1x beat bounce and 2x cowbell head-nods while flanking dancers
    mirror arm/step choreography and keep inner arm rolls compact for zero limb clipping.
    """
    nod_accent = math.sin(2.0 * math.pi * b2) * (0.06 + 0.14 * cowbell_r + 0.08 * hi_f)
    jaw_accent = 0.08 * cowbell_r

    if side == 0:
        return SkeletonPose(
            hip_x=max(-0.15, min(0.15, base_pose.hip_x * 0.40)),
            hip_y=base_pose.hip_y,
            hip_z=base_pose.hip_z,
            pelvis_yaw=base_pose.pelvis_yaw,
            pelvis_roll=base_pose.pelvis_roll,
            torso_pitch=base_pose.torso_pitch,
            torso_yaw=base_pose.torso_yaw,
            torso_roll=base_pose.torso_roll,
            head_pitch=base_pose.head_pitch + nod_accent,
            head_yaw=base_pose.head_yaw,
            head_roll=base_pose.head_roll,
            jaw_open=min(0.55, base_pose.jaw_open + jaw_accent),
            l_sh_pitch=base_pose.l_sh_pitch,
            l_sh_roll=min(0.82, max(0.18, base_pose.l_sh_roll)),
            l_elbow=base_pose.l_elbow,
            l_wrist_snap=base_pose.l_wrist_snap,
            r_sh_pitch=base_pose.r_sh_pitch,
            r_sh_roll=max(-0.82, min(-0.18, base_pose.r_sh_roll)),
            r_elbow=base_pose.r_elbow,
            r_wrist_snap=base_pose.r_wrist_snap,
            l_hip_pitch=base_pose.l_hip_pitch,
            l_hip_roll=min(0.24, base_pose.l_hip_roll),
            l_knee=base_pose.l_knee,
            r_hip_pitch=base_pose.r_hip_pitch,
            r_hip_roll=max(-0.24, base_pose.r_hip_roll),
            r_knee=base_pose.r_knee,
        )

    # Flanking dancer (side == -1 left, side == +1 right):
    # Note: Skeleton faces +Z via _rot_y(pi), so local -X (l_sh) maps to world +X (toward
    # center for left dancer, outward for right dancer) and local +X (r_sh) maps to world -X!
    outer_boost = 0.28 * (0.5 + 0.5 * math.sin(math.pi * b1 + (0.0 if side < 0 else math.pi)))
    outer_boost += 0.22 * cowbell_r
    step_var = 0.14 * math.sin(2.0 * math.pi * b1) * side

    # Mirror L/R arm & leg motion relative to hero, keeping the inner arm compact (<= 0.52)
    # and lifting the outer arm dynamically for a lively V-framed trio silhouette.
    if side < 0:
        # Left dancer (-1.65): outer is -X (local +X = r_arm), inner is +X (local -X = l_arm)
        l_sh_p = base_pose.r_sh_pitch * 0.92
        r_sh_p = base_pose.l_sh_pitch + outer_boost
        l_sh_r = min(0.50, abs(base_pose.r_sh_roll) * 0.62)
        r_sh_r = -min(0.86, abs(base_pose.l_sh_roll) + 0.14)
    else:
        # Right dancer (+1.65): outer is +X (local -X = l_arm), inner is -X (local +X = r_arm)
        l_sh_p = base_pose.r_sh_pitch + outer_boost
        r_sh_p = base_pose.l_sh_pitch * 0.92
        l_sh_r = min(0.86, abs(base_pose.r_sh_roll) + 0.14)
        r_sh_r = -min(0.50, abs(base_pose.l_sh_roll) * 0.62)

    return SkeletonPose(
        hip_x=max(-0.12, min(0.12, -base_pose.hip_x * 0.32)),
        hip_y=base_pose.hip_y,
        hip_z=base_pose.hip_z,
        pelvis_yaw=-base_pose.pelvis_yaw * 0.85,
        pelvis_roll=-base_pose.pelvis_roll * 0.85,
        torso_pitch=base_pose.torso_pitch,
        torso_yaw=-base_pose.torso_yaw * 0.85,
        torso_roll=-base_pose.torso_roll * 0.85,
        head_pitch=base_pose.head_pitch + nod_accent * 1.1,
        head_yaw=-base_pose.head_yaw * 0.90,
        head_roll=-base_pose.head_roll * 0.90,
        jaw_open=min(0.55, base_pose.jaw_open + jaw_accent),
        l_sh_pitch=l_sh_p,
        l_sh_roll=l_sh_r,
        l_elbow=base_pose.r_elbow,
        l_wrist_snap=-base_pose.r_wrist_snap,
        r_sh_pitch=r_sh_p,
        r_sh_roll=r_sh_r,
        r_elbow=base_pose.l_elbow,
        r_wrist_snap=-base_pose.l_wrist_snap,
        l_hip_pitch=max(0.05, base_pose.r_hip_pitch + step_var),
        l_hip_roll=min(0.22, abs(base_pose.r_hip_roll)),
        l_knee=max(0.15, base_pose.r_knee + max(0.0, step_var)),
        r_hip_pitch=max(0.05, base_pose.l_hip_pitch - step_var),
        r_hip_roll=-min(0.22, abs(base_pose.l_hip_roll)),
        r_knee=max(0.15, base_pose.l_knee + max(0.0, -step_var)),
    )


def _clip_segment_above_y(
    p0: np.ndarray,
    p1: np.ndarray,
    min_y: float,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Clip 3D segment p0->p1 against horizontal plane y >= min_y."""
    y0, y1 = float(p0[1]), float(p1[1])
    if y0 < min_y and y1 < min_y:
        return None
    if y0 >= min_y and y1 >= min_y:
        return p0, p1
    t = (min_y - y0) / (y1 - y0)
    cut = (p0 + (p1 - p0) * np.float32(t)).astype(np.float32)
    return (cut, p1) if y0 < min_y else (p0, cut)


def append_dancing_skeleton(
    batch: PolyBatch,
    pose: SkeletonPose,
    fire_power: float,
    world_pos: tuple[float, float, float] | np.ndarray = (0.0, 0.0, 0.0),
    world_yaw: float = 0.0,
    clip_below_y: float | None = None,
) -> None:
    """Append hierarchical articulated low-poly 3D skeleton at world_pos rotated by world_yaw."""
    bone_c = (232, 224, 206)
    bone_shade = (206, 196, 178)
    joint_c = (218, 208, 188)
    socket_c = (18, 16, 24)
    # Subtle warm ember glint deep inside eye sockets when bonfire surges
    eye_glint = (
        int(min(255, 80 + 135 * max(0.0, fire_power - 0.55))),
        int(min(255, 32 + 65 * max(0.0, fire_power - 0.55))),
        18,
    )

    def _emit_box(
        center: np.ndarray,
        rot: np.ndarray,
        sx: float,
        sy: float,
        sz: float,
        color: tuple[int, int, int],
        emissive: bool = False,
        bias: float = 0.0,
        rim: float = 0.0,
    ) -> None:
        if clip_below_y is not None and float(center[1]) + sy * 0.5 < clip_below_y:
            return
        batch.add_oriented_box(
            center, rot, sx, sy, sz, color, emissive=emissive, bias=bias, rim=rim
        )

    def _emit_bone(
        p0: np.ndarray,
        p1: np.ndarray,
        radius: float,
        color: tuple[int, int, int],
        bias: float = 0.0,
        rim: float = 0.9,
    ) -> None:
        if clip_below_y is not None:
            clipped = _clip_segment_above_y(p0, p1, clip_below_y)
            if clipped is None:
                return
            p0, p1 = clipped
        batch.add_bone_segment(p0, p1, radius, color, bias=bias, rim=rim)

    def _emit_octa(
        center: np.ndarray,
        radius: float,
        color: tuple[int, int, int],
        rim: float = 0.0,
    ) -> None:
        if clip_below_y is not None and float(center[1]) + radius < clip_below_y:
            return
        batch.add_octahedron(center, radius, color, rim=rim)

    origin = np.asarray(world_pos, dtype=np.float32)
    r_world = _rot_y(world_yaw) if abs(world_yaw) > 1e-6 else np.eye(3, dtype=np.float32)
    hip_local = np.array([pose.hip_x, pose.hip_y, pose.hip_z], dtype=np.float32)
    hip = origin + r_world @ hip_local
    r_pelvis = r_world @ _euler_xyz(0.0, pose.pelvis_yaw, pose.pelvis_roll)
    r_torso = r_pelvis @ _euler_xyz(pose.torso_pitch, pose.torso_yaw, pose.torso_roll)

    # 1) Pelvis (iliac crest + sacrum)
    _emit_box(hip, r_pelvis, 0.36, 0.14, 0.18, bone_shade, rim=0.95)
    _emit_box(
        hip + r_pelvis @ np.array([0.0, -0.06, 0.0], dtype=np.float32),
        r_pelvis,
        0.22,
        0.10,
        0.14,
        bone_c,
        rim=0.90,
    )

    # 2) Spine (4 stacked low-poly vertebrae up to chest & neck)
    for i in range(4):
        y_off = 0.08 + i * 0.135
        pt = hip + r_torso @ np.array([0.0, y_off, 0.02 * math.sin(i * 0.7)], dtype=np.float32)
        _emit_box(pt, r_torso, 0.09, 0.085, 0.09, bone_shade, rim=0.95)

    chest_c = hip + r_torso @ np.array([0.0, 0.44, 0.0], dtype=np.float32)
    neck_base = hip + r_torso @ np.array([0.0, 0.64, 0.0], dtype=np.float32)
    neck_top = hip + r_torso @ np.array([0.0, 0.76, -0.01], dtype=np.float32)
    _emit_bone(neck_base, neck_top, 0.042, bone_shade, rim=0.90)

    # 3) Ribcage (sternum + 4 pairs of angled 3D curved ribs framing hollow dark chest)
    sternum_top = chest_c + r_torso @ np.array([0.0, 0.14, -0.14], dtype=np.float32)
    sternum_bot = chest_c + r_torso @ np.array([0.0, -0.12, -0.13], dtype=np.float32)
    _emit_bone(sternum_top, sternum_bot, 0.036, bone_c, rim=0.95)

    for r_i in range(4):
        ry = 0.12 - r_i * 0.085
        rw = 0.22 - 0.015 * abs(r_i - 1.2)
        rd = 0.13
        spine_anchor = chest_c + r_torso @ np.array([0.0, ry, 0.05], dtype=np.float32)
        front_anchor = chest_c + r_torso @ np.array([0.0, ry - 0.015, -rd], dtype=np.float32)
        for side in (-1.0, 1.0):
            side_mid = chest_c + r_torso @ np.array([side * rw, ry - 0.01, -0.03], dtype=np.float32)
            _emit_bone(spine_anchor, side_mid, 0.024, bone_c, rim=1.0)
            _emit_bone(side_mid, front_anchor, 0.023, bone_c, rim=0.95)

    # 4) Clavicles & Shoulders
    sh_l = neck_base + r_torso @ np.array([-0.28, -0.03, 0.0], dtype=np.float32)
    sh_r = neck_base + r_torso @ np.array([0.28, -0.03, 0.0], dtype=np.float32)
    _emit_bone(neck_base, sh_l, 0.030, bone_c, rim=1.0)
    _emit_bone(neck_base, sh_r, 0.030, bone_c, rim=1.0)
    _emit_octa(sh_l, 0.055, joint_c, rim=0.95)
    _emit_octa(sh_r, 0.055, joint_c, rim=0.95)

    # 5) Skull (cranium, cheekbones, articulated chattering jaw, recessed eye sockets & nose!)
    r_head = r_torso @ _euler_xyz(pose.head_pitch, pose.head_yaw, pose.head_roll)
    skull_c = neck_top + r_head @ np.array([0.0, 0.17, -0.01], dtype=np.float32)
    _emit_box(skull_c, r_head, 0.27, 0.25, 0.27, bone_c, rim=1.05)
    # Rounded low-poly skull crown cap
    _emit_box(
        skull_c + r_head @ np.array([0.0, 0.13, 0.01], dtype=np.float32),
        r_head,
        0.22,
        0.07,
        0.22,
        bone_c,
        rim=1.05,
    )
    # Upper jaw / teeth ridge facing local -Z
    _emit_box(
        skull_c + r_head @ np.array([0.0, -0.10, -0.11], dtype=np.float32),
        r_head,
        0.16,
        0.065,
        0.08,
        bone_shade,
        rim=0.85,
    )
    # Articulated lower mandible / jaw that opens & chatters on beat impacts
    jaw_c = skull_c + r_head @ np.array(
        [0.0, -0.175 - 0.05 * pose.jaw_open, -0.095], dtype=np.float32
    )
    _emit_box(
        jaw_c, r_head @ _rot_x(0.35 * pose.jaw_open), 0.15, 0.055, 0.11, bone_shade, rim=0.85
    )
    # Recessed dark eye sockets + subtle fiery ember pupils + dark nasal cavity
    for ex in (-0.068, 0.068):
        eye_pos = skull_c + r_head @ np.array([ex, 0.02, -0.136], dtype=np.float32)
        _emit_box(eye_pos, r_head, 0.072, 0.068, 0.022, socket_c, emissive=True, bias=-0.04)
        glint_pos = skull_c + r_head @ np.array([ex, 0.018, -0.146], dtype=np.float32)
        _emit_box(glint_pos, r_head, 0.026, 0.026, 0.010, eye_glint, emissive=True, bias=-0.06)
    nose_pos = skull_c + r_head @ np.array([0.0, -0.042, -0.138], dtype=np.float32)
    _emit_box(nose_pos, r_head, 0.036, 0.046, 0.018, socket_c, emissive=True, bias=-0.04)

    # 6) Articulated Arms (Left & Right)
    upper_arm_len = 0.33
    forearm_len = 0.31
    for side, sh_pos, sh_p, sh_r, elb_f, w_snap in (
        (-1.0, sh_l, pose.l_sh_pitch, pose.l_sh_roll, pose.l_elbow, pose.l_wrist_snap),
        (1.0, sh_r, pose.r_sh_pitch, pose.r_sh_roll, pose.r_elbow, pose.r_wrist_snap),
    ):
        r_uarm = r_torso @ _rot_x(sh_p) @ _rot_z(-sh_r)
        elbow = sh_pos + r_uarm @ np.array([0.0, -upper_arm_len, 0.0], dtype=np.float32)
        r_farm = r_uarm @ _rot_x(elb_f)
        wrist = elbow + r_farm @ np.array([0.0, -forearm_len, 0.0], dtype=np.float32)
        r_hand = r_farm @ _rot_x(w_snap)
        hand_c = wrist + r_hand @ np.array([0.0, -0.075, 0.0], dtype=np.float32)

        _emit_bone(sh_pos, elbow, 0.034, bone_c, rim=1.0)
        _emit_octa(elbow, 0.044, joint_c, rim=0.95)
        _emit_bone(elbow, wrist, 0.028, bone_c, rim=1.0)
        _emit_box(hand_c, r_hand, 0.085, 0.115, 0.055, bone_shade, rim=0.95)
        knuckle = hand_c + r_hand @ np.array([-side * 0.045, -0.02, -0.02], dtype=np.float32)
        _emit_octa(knuckle, 0.026, bone_c, rim=0.9)

    # 7) Articulated Legs (Left & Right)
    thigh_len = 0.44
    shin_len = 0.44
    for side, h_p, h_r, k_flex in (
        (-1.0, pose.l_hip_pitch, pose.l_hip_roll, pose.l_knee),
        (1.0, pose.r_hip_pitch, pose.r_hip_roll, pose.r_knee),
    ):
        hip_j = hip + r_pelvis @ np.array([side * 0.155, -0.05, 0.0], dtype=np.float32)
        r_thigh = r_pelvis @ _rot_x(h_p) @ _rot_z(-h_r)
        knee = hip_j + r_thigh @ np.array([0.0, -thigh_len, 0.0], dtype=np.float32)
        r_shin = r_thigh @ _rot_x(-k_flex)
        ankle = knee + r_shin @ np.array([0.0, -shin_len, 0.0], dtype=np.float32)
        # Clamp foot cleanly above ground plane Y >= 0.05 when standing/dancing above ground
        if clip_below_y is None and ankle[1] < 0.05:
            ankle = np.array([ankle[0], 0.05, ankle[2]], dtype=np.float32)
        foot_c = ankle + r_pelvis @ np.array([0.0, -0.025, -0.075], dtype=np.float32)

        _emit_octa(hip_j, 0.050, joint_c, rim=0.90)
        _emit_bone(hip_j, knee, 0.042, bone_c, rim=0.95)
        _emit_octa(knee, 0.048, joint_c, rim=0.95)
        _emit_bone(knee, ankle, 0.034, bone_c, rim=0.95)
        _emit_box(foot_c, r_pelvis, 0.095, 0.052, 0.21, bone_shade, rim=0.85)


def append_dirt_mound(
    batch: PolyBatch,
    center_xz: tuple[float, float],
    rise: float,
    radius: float = EXT_MOUND_RADIUS,
    t_sec: float = 0.0,
    speck_intensity: float = 0.0,
    seed: int = 101,
) -> None:
    """Append a low-poly faceted dirt mound rising from below y=0 with rising dirt specks."""
    r_frac = max(0.0, min(1.0, float(rise)))
    if r_frac <= 0.005:
        return

    cx, cz = float(center_xz[0]), float(center_xz[1])
    eff_r = radius * (0.52 + 0.48 * r_frac)
    peak_y = 0.46 * r_frac
    base_y = -0.08 * (1.0 - r_frac)

    # Outer faceted soil slope (8 sides, slightly asymmetrical peak)
    peak_pt = np.array(
        [cx + 0.03 * math.sin(seed), peak_y, cz - 0.02 * math.cos(seed)],
        dtype=np.float32,
    )
    batch.add_cone(
        np.array([cx, base_y, cz], dtype=np.float32),
        peak_pt,
        radius=eff_r,
        sides=8,
        color=(74, 54, 38),
        bias=0.7,
        rim=0.25,
    )
    # Disturbed darker earth crown ring
    batch.add_cone(
        np.array([cx, base_y + 0.12 * r_frac, cz], dtype=np.float32),
        np.array([cx - 0.02, peak_y * 1.06, cz + 0.03], dtype=np.float32),
        radius=eff_r * 0.64,
        sides=6,
        color=(58, 42, 30),
        bias=0.55,
        rim=0.20,
    )

    # Protruding low-poly dirt clods / broken turf rim chunks
    n_clods = 6
    for i in range(n_clods):
        ang = 2.0 * math.pi * i / float(n_clods) + 0.35 * (seed % 5)
        dist_r = eff_r * (0.64 + 0.18 * ((i + seed) % 2))
        clod_x = cx + math.cos(ang) * dist_r
        clod_z = cz + math.sin(ang) * dist_r
        clod_y = (0.09 + 0.05 * (i % 2)) * r_frac
        clod_rad = (0.09 + 0.03 * (i % 3)) * r_frac
        col = (88, 66, 46) if i % 2 == 0 else (64, 48, 34)
        batch.add_octahedron(
            np.array([clod_x, clod_y, clod_z], dtype=np.float32),
            clod_rad,
            col,
            bias=0.45,
            rim=0.20,
        )

    # Subtle rising dirt specks erupting from mound rim during formation & emergence
    if speck_intensity > 0.01:
        n_specks = 8
        for i in range(n_specks):
            cycle = (t_sec * (0.95 + 0.18 * (i % 3)) + i * 0.37 + seed * 0.13) % 1.0
            ang = 2.0 * math.pi * (i / float(n_specks)) + 0.5 * math.sin(t_sec + i)
            rad_off = eff_r * (0.28 + 0.45 * cycle)
            sx = cx + math.cos(ang) * rad_off
            sz = cz + math.sin(ang) * rad_off
            # Parabolic rise & drift
            sy = peak_y * 0.55 + (1.05 * cycle - 0.55 * cycle * cycle) * speck_intensity
            s_rad = (0.026 + 0.014 * (i % 2)) * (1.0 - 0.45 * cycle) * speck_intensity
            if s_rad > 0.008 and sy > 0.02:
                batch.add_octahedron(
                    np.array([sx, sy, sz], dtype=np.float32),
                    s_rad,
                    (96, 72, 52) if i % 2 == 0 else (76, 56, 40),
                    bias=-0.08,
                    rim=0.25,
                )


# ---------------------------------------------------------------------------
# Scene Geometry: Night Clearing, Stone-Ring Bonfire, Flames & Smoke
# ---------------------------------------------------------------------------


def append_night_clearing_and_bonfire(
    batch: PolyBatch,
    t_sec: float,
    fire_power: float,
    inner_flicker: float,
    smokes: list[tuple[float, float, float, float, float]],
    embers: list[tuple[float, float, float, float, float]],
    extended_mode: bool = False,
) -> None:
    """Append dark moonlit field, grass/stone tufts, burning bonfire, flames & smoke puffs."""
    # 1) Segmented low-poly dark night ground plane (segments let point-light falloff shine!)
    if extended_mode:
        gx_vals = np.linspace(-12.0, 12.0, 13)
        gz_vals = np.linspace(-9.5, 6.5, 11)
    else:
        gx_vals = np.linspace(-10.0, 10.0, 11)
        gz_vals = np.linspace(-3.5, 11.5, 10)
    for ix in range(len(gx_vals) - 1):
        for iz in range(len(gz_vals) - 1):
            x0, x1 = float(gx_vals[ix]), float(gx_vals[ix + 1])
            z0, z1 = float(gz_vals[iz]), float(gz_vals[iz + 1])
            col = (26, 36, 32) if (ix + iz) % 2 == 0 else (22, 31, 29)
            v0 = batch.add_v(x0, 0.0, z0)
            v1 = batch.add_v(x1, 0.0, z0)
            v2 = batch.add_v(x1, 0.0, z1)
            v3 = batch.add_v(x0, 0.0, z1)
            batch.add_quad(v0, v1, v2, v3, col, bias=18.0)

    # 2) Low-poly grass tufts & field stones scattered cleanly around the clearing perimeter
    if extended_mode:
        tuft_coords = (
            (-4.8, 2.8), (-4.2, -1.2), (-3.8, 3.6), (-5.4, 0.4),
            (4.8, 2.6), (4.2, -1.0), (3.8, 3.5), (5.4, 0.6),
            (-2.0, -3.2), (2.2, -3.0), (-4.0, -3.8), (4.0, -3.6),
        )
    else:
        tuft_coords = (
            (-2.6, -1.2), (-3.8, 0.8), (-2.1, 2.2), (-4.4, 3.6),
            (2.5, -1.0), (3.6, 0.6), (2.2, 2.5), (4.5, 3.4),
            (-1.6, 4.8), (1.8, 5.1), (-3.2, 5.8), (3.1, 6.0),
        )
    for idx, (tx, tz) in enumerate(tuft_coords):
        sway = 0.06 * math.sin(t_sec * 1.9 + idx * 1.3)
        h = 0.24 + 0.08 * (idx % 3)
        base = np.array([tx, 0.0, tz], dtype=np.float32)
        tip = np.array([tx + sway, h, tz], dtype=np.float32)
        batch.add_cone(base, tip, radius=0.14, sides=3, color=(34, 58, 42), bias=2.0)
        if idx % 3 == 0:
            batch.add_octahedron(
                np.array([tx + 0.28, 0.07, tz + 0.14], dtype=np.float32),
                0.12,
                (62, 66, 76),
                bias=1.5,
            )

    # 3) Distant low-poly pine trees framing the background clearing behind the bonfire
    if extended_mode:
        pine_coords = (
            (-7.4, -5.8, 3.1), (-5.2, -6.8, 3.5), (-3.0, -7.6, 2.9),
            (3.0, -7.5, 3.0), (5.3, -6.6, 3.6), (7.5, -5.6, 3.2),
        )
    else:
        pine_coords = (
            (-6.8, 8.6, 2.8), (-4.8, 9.4, 3.2), (-2.9, 10.2, 2.6),
            (2.8, 10.0, 2.7), (4.9, 9.2, 3.3), (6.9, 8.4, 2.9),
        )
    for px, pz, ph in pine_coords:
        batch.add_cone(
            np.array([px, 0.3, pz], dtype=np.float32),
            np.array([px, ph, pz], dtype=np.float32),
            radius=0.85,
            sides=5,
            color=(18, 28, 28),
            bias=8.0,
        )
        batch.add_cone(
            np.array([px, 0.3 + ph * 0.42, pz], dtype=np.float32),
            np.array([px, ph * 1.24, pz], dtype=np.float32),
            radius=0.58,
            sides=5,
            color=(22, 34, 32),
            bias=7.8,
        )

    # 4) Stone-Ring Bonfire Pit & Crossed Burning Logs
    fire_anchor = EXT_FIRE_POS if extended_mode else FIRE_POS
    fx, _, fz = float(fire_anchor[0]), float(fire_anchor[1]), float(fire_anchor[2])
    ring_r = 0.74 if extended_mode else 0.90
    coal_r = 0.62 if extended_mode else 0.72
    log_r = 0.58 if extended_mode else 0.68
    n_stones = 10
    for i in range(n_stones):
        ang = 2.0 * math.pi * i / float(n_stones)
        sx = fx + math.cos(ang) * ring_r
        sz = fz + math.sin(ang) * ring_r
        s_rad = (0.11 + 0.02 * (i % 2)) if extended_mode else (0.17 + 0.03 * (i % 2))
        batch.add_octahedron(
            np.array([sx, 0.09, sz], dtype=np.float32),
            s_rad,
            (84, 78, 76) if i % 2 == 0 else (72, 68, 70),
            bias=0.6,
            rim=0.4,
        )

    # Glowing hot coal bed inside stone ring (emissive!)
    coal_glow = float(np.clip(0.55 + 0.45 * fire_power, 0.45, 1.0))
    coal_c = (int(220 * coal_glow), int(76 * coal_glow), int(18 * coal_glow))
    batch.add_cone(
        np.array([fx, 0.02, fz], dtype=np.float32),
        np.array([fx, 0.24, fz], dtype=np.float32),
        radius=coal_r,
        sides=7,
        color=coal_c,
        emissive=True,
        bias=0.8,
    )

    # 5 crossed charred logs arranged in a low-poly bonfire pyramid
    for i in range(5):
        ang = 2.0 * math.pi * i / 5.0 + 0.25
        p0 = np.array(
            [fx + math.cos(ang) * log_r, 0.07, fz + math.sin(ang) * log_r],
            dtype=np.float32,
        )
        p1 = np.array(
            [fx - math.cos(ang) * 0.16, 0.56, fz - math.sin(ang) * 0.16],
            dtype=np.float32,
        )
        batch.add_bone_segment(p0, p1, 0.068, (54, 34, 24), bias=0.4, rim=0.5)

    # 5) Multi-layered Animated Bonfire Flames (1x bass height + 2x rapid inner flicker!)
    h_main = 0.72 + 1.32 * fire_power
    w_main = 0.36 + 0.26 * fire_power

    # Outer deep red-orange flames (1x bass-driven height)
    outer_specs = (
        (0.0, 0.0, 1.00, 1.00, 0.0),
        (-0.24, 0.14, 0.78, 0.72, 2.1),
        (0.24, -0.10, 0.82, 0.74, 4.3),
    )
    for ox, oz, h_sc, r_sc, ph in outer_specs:
        sway_x = 0.14 * math.sin(t_sec * 7.5 + ph) * (0.6 + 0.4 * fire_power)
        sway_z = 0.10 * math.cos(t_sec * 6.2 + ph)
        tip_y = 0.18 + h_main * h_sc * (0.90 + 0.12 * math.sin(t_sec * 11.0 + ph))
        batch.add_cone(
            np.array([fx + ox, 0.16, fz + oz], dtype=np.float32),
            np.array([fx + ox + sway_x, tip_y, fz + oz + sway_z], dtype=np.float32),
            radius=w_main * r_sc,
            sides=5,
            color=(226, 62, 20),
            emissive=True,
            bias=0.1,
        )

    # Mid bright orange flames
    mid_specs = (
        (0.0, -0.05, 0.82, 0.72, 1.1),
        (-0.16, -0.10, 0.65, 0.54, 3.4),
        (0.18, 0.08, 0.68, 0.56, 5.2),
    )
    for ox, oz, h_sc, r_sc, ph in mid_specs:
        sway_x = 0.16 * math.cos(t_sec * 11.5 + ph)
        tip_y = 0.20 + h_main * h_sc * (0.85 + 0.20 * inner_flicker)
        batch.add_cone(
            np.array([fx + ox, 0.18, fz + oz], dtype=np.float32),
            np.array([fx + ox + sway_x, tip_y, fz + oz], dtype=np.float32),
            radius=w_main * r_sc,
            sides=5,
            color=(255, 144, 32),
            emissive=True,
            bias=-0.05,
        )

    # Inner bright yellow-white core tongues (driven rapidly by 2x high-transient flicker!)
    core_h = h_main * (0.48 + 0.34 * inner_flicker)
    for ox, oz, ph in ((0.0, -0.08, 0.0), (-0.11, -0.04, 2.4), (0.11, -0.04, 4.7)):
        sway_x = 0.10 * math.sin(t_sec * 18.0 + ph)
        batch.add_cone(
            np.array([fx + ox, 0.20, fz + oz], dtype=np.float32),
            np.array([fx + ox + sway_x, 0.22 + core_h, fz + oz], dtype=np.float32),
            radius=w_main * (0.36 + 0.12 * inner_flicker),
            sides=4,
            color=(255, 244, 168),
            emissive=True,
            bias=-0.12,
        )

    # 6) Rising Low-Poly Smoke Puffs drifting up into the night sky
    for sx, sy, sz, rad, shade in smokes:
        # Warm charcoal-ember tint near bottom of plume, cooling to dark ash high up
        warm = max(0.0, 1.0 - (sy - 1.0) / 3.2) * (0.4 + 0.6 * fire_power)
        base_g = int(28 + 34 * shade)
        col = (
            min(255, int(base_g + 46 * warm)),
            min(255, int(base_g + 18 * warm)),
            min(255, int(base_g + 6 * shade)),
        )
        batch.add_octahedron(
            np.array([sx, sy, sz], dtype=np.float32),
            rad,
            col,
            emissive=True,
            bias=0.35,
        )

    # 7) Rising Bright Embers / Sparks
    for ex, ey, ez, sz_r, bright in embers:
        col = (
            int(255 * bright),
            int((140 + 95 * bright) * bright),
            int(48 * bright),
        )
        batch.add_octahedron(
            np.array([ex, ey, ez], dtype=np.float32),
            sz_r,
            col,
            emissive=True,
            bias=-0.20,
        )


# ---------------------------------------------------------------------------
# Retro 320x240 Software 3D Renderer (Point-Light Fire + Moonlight)
# ---------------------------------------------------------------------------


class SkeletonRenderer:
    """Retro 320x240 flat-shaded 3D renderer with dual-rate animation & firelight.

    Supports both classic single-skeleton mode (``extended_mode=False``) and
    pulled-back 3-skeleton dirt-mound emergence mode (``extended_mode=True``).
    """

    def __init__(
        self,
        pygame_mod,
        audio: SkeletonAudioData,
        fire_sim: BonfireParticleSim,
        extended_mode: bool = False,
    ) -> None:
        self.pg = pygame_mod
        self.audio = audio
        self.fire_sim = fire_sim
        self.extended_mode = bool(extended_mode)
        self.canvas = pygame_mod.Surface((NATIVE_W, NATIVE_H))

        rng = np.random.default_rng(77140)
        self.stars = [
            (int(rng.integers(4, NATIVE_W - 4)), int(rng.integers(4, 112)), int(rng.integers(125, 235)))
            for _ in range(55)
        ]

    def _draw_night_sky(self, t_sec: float, fire_power: float) -> None:
        """Draw dark moonlit night sky gradient, crescent moon, stars & treeline silhouette."""
        hor_y = 132
        zenith = np.array([9.0, 12.0, 26.0], dtype=np.float32)
        mid = np.array([18.0, 24.0, 44.0], dtype=np.float32)
        horizon = np.array(
            [28.0 + 18.0 * fire_power, 26.0 + 9.0 * fire_power, 42.0],
            dtype=np.float32,
        )

        band_h = 4
        for y in range(0, hor_y, band_h):
            u = y / float(hor_y)
            if u < 0.55:
                k = u / 0.55
                col = zenith * (1.0 - k) + mid * k
            else:
                k = (u - 0.55) / 0.45
                col = mid * (1.0 - k) + horizon * k
            self.pg.draw.rect(
                self.canvas,
                (int(col[0]), int(col[1]), int(col[2])),
                (0, y, NATIVE_W, band_h),
            )
        self.pg.draw.rect(self.canvas, (18, 24, 24), (0, hor_y, NATIVE_W, NATIVE_H - hor_y))

        # Twinkling stars
        for idx, (sx, sy, br) in enumerate(self.stars):
            tw = 0.65 + 0.35 * math.sin(t_sec * 2.4 + idx * 1.9)
            val = int(br * tw)
            self.canvas.set_at((sx, sy), (val, val, min(255, val + 20)))

        # Crisp pale crescent moon upper-left
        mx, my = 56, 38
        self.pg.draw.circle(self.canvas, (238, 242, 250), (mx, my), 11)
        self.pg.draw.circle(self.canvas, (14, 18, 35), (mx + 5, my - 2), 10)

        # Distant dark low-poly pine treeline silhouette along the horizon
        tree_pts = [(0, hor_y + 4)]
        for hx in range(0, NATIVE_W + 12, 12):
            peak = 10 + int(9 * abs(math.sin(hx * 0.043 + 0.5)) + 5 * ((hx // 12) % 3))
            tree_pts.append((hx, hor_y - peak))
        tree_pts.append((NATIVE_W, hor_y + 4))
        self.pg.draw.polygon(self.canvas, (12, 17, 22), tree_pts)

    def _camera_for_frame(self, f: int) -> tuple[np.ndarray, np.ndarray]:
        """Compute orbiting handheld camera (pulled back ~33% with wider FOV in extended mode)."""
        t = f / float(FPS)
        bar_f = float(self.audio.bar_float[f])
        bass_p = float(self.audio.bass_pulse[f])
        up_w = np.array([0.0, 1.0, 0.0], dtype=np.float32)

        if self.extended_mode:
            drop_blend = 1.0 if bool(self.audio.in_dropout[f]) else 0.0
            cam_x = 0.40 * math.sin(t * 0.26)
            cam_y = 2.15 + 0.07 * math.sin(t * 0.52) - 0.03 * bass_p
            cam_z = float(EXT_HERO_POS[2]) + EXT_CAM_DIST - 0.32 * drop_blend + 0.08 * bass_p
            cam_pos = np.array([cam_x, cam_y, cam_z], dtype=np.float32)
            target = np.array([0.0, 1.12, 1.35], dtype=np.float32)

            fwd = target - cam_pos
            fwd /= float(np.linalg.norm(fwd))
            # Camera at +Z looking toward -Z: fwd x up_w puts -X on screen-left, +X on right
            right = np.cross(fwd, up_w)
            right /= float(np.linalg.norm(right))
            up = np.cross(right, fwd)
            rot = np.stack((right, up, fwd), axis=0).astype(np.float32)
            return cam_pos, rot

        # Smooth dramatic push-in during Bars 17-32 bass dropout, snap back on Bar 33!
        if 16.0 <= bar_f < 32.0:
            drop_blend = min(1.0, (bar_f - 16.0) / 2.0, (32.0 - bar_f) / 1.0)
        else:
            drop_blend = 0.0

        cam_x = 0.55 * math.sin(t * 0.34)
        cam_y = 1.62 + 0.08 * math.sin(t * 0.62) - 0.03 * bass_p
        cam_z = -STD_CAM_DIST + 0.55 * drop_blend - 0.08 * bass_p

        cam_pos = np.array([cam_x, cam_y, cam_z], dtype=np.float32)
        target = np.array([0.0, 1.24, 0.35], dtype=np.float32)

        fwd = target - cam_pos
        fwd /= float(np.linalg.norm(fwd))
        right = np.cross(up_w, fwd)
        right /= float(np.linalg.norm(right))
        up = np.cross(fwd, right)
        rot = np.stack((right, up, fwd), axis=0).astype(np.float32)
        return cam_pos, rot

    def choreography_at(self, frame_idx: int) -> ExtendedChoreographyState | None:
        """Return extended choreography state for frame_idx (None in standard mode)."""
        if not self.extended_mode:
            return None
        f = max(0, min(self.audio.total_frames - 1, int(frame_idx)))
        denom = float(max(1, self.audio.total_frames - 1))
        return evaluate_extended_choreography(f / denom)

    def build_frame_batch(
        self,
        frame_idx: int,
    ) -> tuple[PolyBatch, ExtendedChoreographyState | None]:
        """Build the 3D scene PolyBatch for frame_idx without rasterizing."""
        f = max(0, min(self.audio.total_frames - 1, int(frame_idx)))
        t = f / float(FPS)
        fire_p = float(self.fire_sim.fire_power[f])
        flick = float(self.fire_sim.inner_flicker[f])

        batch = PolyBatch()
        append_night_clearing_and_bonfire(
            batch,
            t_sec=t,
            fire_power=fire_p,
            inner_flicker=flick,
            smokes=self.fire_sim.smoke_frames[f],
            embers=self.fire_sim.ember_frames[f],
            extended_mode=self.extended_mode,
        )

        if not self.extended_mode:
            pose = compute_skeleton_pose(self.audio, f, extended_mode=False)
            append_dancing_skeleton(batch, pose, fire_power=fire_p)
            return batch, None

        choreo = self.choreography_at(f)
        assert choreo is not None
        b1 = float(self.audio.beat_1x[f])
        b2 = float(self.audio.beat_2x[f])
        hi_f = float(self.audio.high_flux[f])
        cowbell_r = (
            float(self.audio.cowbell_rms[f])
            if self.audio.cowbell_rms is not None
            else float(self.audio.high_rms[f])
        )

        # Low-poly faceted dirt mounds flanking the bonfire
        if choreo.mound_rise > 0.0:
            append_dirt_mound(
                batch,
                (float(EXT_MOUND_LEFT_POS[0]), float(EXT_MOUND_LEFT_POS[2])),
                rise=choreo.mound_rise,
                radius=EXT_MOUND_RADIUS,
                t_sec=t,
                speck_intensity=choreo.dirt_speck_intensity,
                seed=101,
            )
            append_dirt_mound(
                batch,
                (float(EXT_MOUND_RIGHT_POS[0]), float(EXT_MOUND_RIGHT_POS[2])),
                rise=choreo.mound_rise,
                radius=EXT_MOUND_RADIUS,
                t_sec=t,
                speck_intensity=choreo.dirt_speck_intensity,
                seed=202,
            )

        base_pose = compute_skeleton_pose(self.audio, f, extended_mode=True)
        hero_pose = compute_trio_pose(base_pose, 0, b1, b2, cowbell_r, hi_f)
        append_dancing_skeleton(
            batch,
            hero_pose,
            fire_power=fire_p,
            world_pos=choreo.hero_pos,
            world_yaw=choreo.hero_yaw,
        )

        if choreo.flank_visible:
            for side, pos_w, yaw_w in (
                (-1, choreo.left_pos, choreo.left_yaw),
                (1, choreo.right_pos, choreo.right_yaw),
            ):
                trio_p = compute_trio_pose(base_pose, side, b1, b2, cowbell_r, hi_f)
                clip_y: float | None = None
                if choreo.phase == "emerge":
                    flank_pose = _pose_emerge_from_mound(choreo.emerge_progress, side, b1)
                    clip_y = -0.02
                elif choreo.phase == "walk":
                    walk_p = _pose_walk_forward(choreo.walk_progress, side)
                    flank_pose = (
                        _lerp_pose(walk_p, trio_p, choreo.trio_blend)
                        if choreo.trio_blend > 0.0
                        else walk_p
                    )
                else:
                    flank_pose = trio_p
                append_dancing_skeleton(
                    batch,
                    flank_pose,
                    fire_power=fire_p,
                    world_pos=pos_w,
                    world_yaw=yaw_w,
                    clip_below_y=clip_y,
                )

        return batch, choreo

    def render_frame(self, frame_idx: int):
        """Render frame_idx onto the 320x240 Surface and return it."""
        f = max(0, min(self.audio.total_frames - 1, int(frame_idx)))
        t = f / float(FPS)
        fire_p = float(self.fire_sim.fire_power[f])
        flick = float(self.fire_sim.inner_flicker[f])

        self._draw_night_sky(t, fire_p)
        cam_pos, cam_rot = self._camera_for_frame(f)
        batch, _ = self.build_frame_batch(f)

        # Vectorized 3D projection, dual moonlight + flickering bonfire point-light, painter's sort
        verts = np.array(batch.verts, dtype=np.float32)
        faces = np.array(batch.faces, dtype=np.int32)
        colors = np.array(batch.colors, dtype=np.float32)
        emissive = np.array(batch.emissive, dtype=bool)
        bias = np.array(batch.bias, dtype=np.float32)
        rim_w = np.array(batch.rim_boost, dtype=np.float32)

        cam_v = (verts - cam_pos) @ cam_rot.T
        tri_v = cam_v[faces]

        valid = tri_v[:, :, 2].min(axis=1) > 0.35
        w_tri = verts[faces]
        normals = np.cross(w_tri[:, 1] - w_tri[:, 0], w_tri[:, 2] - w_tri[:, 0])
        n_len = np.linalg.norm(normals, axis=1, keepdims=True)
        valid &= n_len[:, 0] > 1e-6

        tri_v = tri_v[valid]
        w_tri = w_tri[valid]
        normals = normals[valid] / n_len[valid]
        colors = colors[valid]
        emissive = emissive[valid]
        bias = bias[valid]
        rim_w = rim_w[valid]

        focal = EXT_FOCAL if self.extended_mode else STD_FOCAL
        zs = tri_v[:, :, 2]
        # Retro early-2000s integer vertex snapping!
        sx = np.round((tri_v[:, :, 0] / zs) * focal + (NATIVE_W * 0.5))
        sy = np.round(-(tri_v[:, :, 1] / zs) * focal + (NATIVE_H * 0.5))

        in_view = (
            (sx.max(axis=1) >= -12)
            & (sx.min(axis=1) <= NATIVE_W + 12)
            & (sy.max(axis=1) >= -12)
            & (sy.min(axis=1) <= NATIVE_H + 12)
        )
        tri_v = tri_v[in_view]
        w_tri = w_tri[in_view]
        normals = normals[in_view]
        colors = colors[in_view]
        emissive = emissive[in_view]
        bias = bias[in_view]
        rim_w = rim_w[in_view]
        sx = sx[in_view].astype(np.int32)
        sy = sy[in_view].astype(np.int32)

        # Dual lighting:
        # 1) Cool silver-blue moonlight from front-above so skeleton silhouettes stay crisp
        moon_dir = EXT_MOON_DIR if self.extended_mode else MOON_DIR
        n_moon = np.abs(normals @ moon_dir)
        moon_rgb = (0.24 + 0.42 * n_moon)[:, np.newaxis] * np.array(
            [0.72, 0.82, 1.04], dtype=np.float32
        )

        # 2) Warm flickering orange bonfire point-light behind the skeleton(s)!
        fire_anchor = EXT_FIRE_POS if self.extended_mode else FIRE_POS
        tri_center = w_tri.mean(axis=1)
        light_pos = np.array(
            [
                float(fire_anchor[0]) + 0.12 * math.sin(t * 14.0),
                0.85 + 0.55 * fire_p + 0.18 * flick,
                float(fire_anchor[2]),
            ],
            dtype=np.float32,
        )
        to_fire = light_pos - tri_center
        dist2 = np.sum(to_fire * to_fire, axis=1)
        dist = np.sqrt(np.maximum(0.05, dist2))
        fire_dir = to_fire / dist[:, np.newaxis]
        atten = (1.05 * fire_p + 0.30 * flick) / (1.0 + 0.15 * dist2)
        ndotf = np.maximum(0.0, np.abs(np.sum(normals * fire_dir, axis=1)))

        # Warm orange rim-wrap highlighting edges of bones facing/silhouetted against bonfire
        view_dir = cam_pos - tri_center
        view_dir /= np.maximum(1e-4, np.linalg.norm(view_dir, axis=1, keepdims=True))
        grazing = np.clip(1.0 - np.abs(np.sum(normals * view_dir, axis=1)), 0.0, 1.0)
        rim_fire = rim_w * (grazing ** 1.45) * (0.44 * fire_p + 0.18 * flick)

        fire_contrib = (atten * (0.30 + 0.88 * ndotf) + rim_fire)[:, np.newaxis] * np.array(
            [1.32, 0.58, 0.16], dtype=np.float32
        )

        lit = np.where(emissive[:, np.newaxis], colors, colors * (moon_rgb + fire_contrib))

        # Subtle dark midnight distance fog
        depths = tri_v[:, :, 2].mean(axis=1)
        fog_start = 7.3 if self.extended_mode else 5.5
        fog_col = np.array([18.0 + 8.0 * fire_p, 20.0 + 4.0 * fire_p, 32.0], dtype=np.float32)
        fog_f = np.clip((depths - fog_start) / 11.5, 0.0, 0.72)[:, np.newaxis]
        fog_f = np.where(emissive[:, np.newaxis], fog_f * 0.25, fog_f)
        final_rgb = np.clip(lit * (1.0 - fog_f) + fog_col * fog_f, 0.0, 255.0).astype(np.uint8)

        order = np.argsort(-(depths + bias))
        draw_poly = self.pg.draw.polygon
        canvas = self.canvas
        for idx in order:
            c = final_rgb[idx]
            pts = (
                (int(sx[idx, 0]), int(sy[idx, 0])),
                (int(sx[idx, 1]), int(sy[idx, 1])),
                (int(sx[idx, 2]), int(sy[idx, 2])),
            )
            draw_poly(canvas, (int(c[0]), int(c[1]), int(c[2])), pts)

        return canvas


# ---------------------------------------------------------------------------
# Dual Mode Entrypoints: Live Preview (--visualize) & Offline Export (--export-video)
# ---------------------------------------------------------------------------


def _load_optional_stem_mono(track_name: str, layer_name: str) -> np.ndarray | None:
    """Load an optional mono stem OGG if present on disk."""
    stem_path = track_stem_ogg(track_name, layer_name)
    if not stem_path.exists():
        return None
    _, mono, _ = load_audio_stereo_and_mono(stem_path, sample_rate=SAMPLE_RATE)
    return mono


def _load_skeleton_pipeline(
    pygame_mod,
    track_name: str = "skeleton",
    extended_mode: bool = False,
) -> tuple[SkeletonRenderer, np.ndarray, int, Path]:
    """Load master.ogg, optional stems, arrangement_map.json, & pre-simulate."""
    audio_path = track_master_ogg(track_name)
    map_path = track_map_path(track_name)
    if not audio_path.exists() or not map_path.exists():
        raise FileNotFoundError(
            f"Missing {audio_path} or {map_path}; render first with: "
            f"python3 main.py --track {track_name} --stems"
        )
    with map_path.open(encoding="utf-8") as fh:
        amap = json.load(fh)
    stereo, master_mono, sr = load_audio_stereo_and_mono(audio_path, sample_rate=SAMPLE_RATE)

    bass_mono = _load_optional_stem_mono(track_name, "reese_bass")
    cowbell_mono = _load_optional_stem_mono(track_name, "grunge_cowbell") if extended_mode else None
    drums_mono = _load_optional_stem_mono(track_name, "drums_phonk") if extended_mode else None

    audio_data = extract_skeleton_audio_data(
        master_mono,
        sr,
        amap,
        bass_mono=bass_mono,
        cowbell_mono=cowbell_mono,
        drums_mono=drums_mono,
    )
    fire_sim = simulate_bonfire(audio_data, extended_mode=extended_mode)
    renderer = SkeletonRenderer(pygame_mod, audio_data, fire_sim, extended_mode=extended_mode)
    return renderer, stereo, sr, audio_path


def run_visualizer(
    track_name: str = "skeleton",
    extended_mode: bool = False,
) -> int:
    """Launch 960x720 live preview synced to output/<track>/master.ogg."""
    import pygame

    from player import Deck

    try:
        pygame.mixer.pre_init(SAMPLE_RATE, -16, 2, 1024)
        pygame.init()
        renderer, stereo, sr, _ = _load_skeleton_pipeline(
            pygame, track_name, extended_mode=extended_mode
        )
    except FileNotFoundError as exc:
        print(exc)
        return 1

    screen = pygame.display.set_mode((PREVIEW_W, PREVIEW_H))
    title = (
        "Skeleton Extended — Trio 3D Visualizer"
        if extended_mode
        else "Skeleton — Retro 3D Visualizer"
    )
    pygame.display.set_caption(f"{title} ({NATIVE_W}x{NATIVE_H} -> {PREVIEW_W}x{PREVIEW_H})")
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
                    deck.seek_seconds(min(renderer.audio.duration_sec - 0.1, cur_s + 5.0))

        cur_sample = deck.current_sample()
        if deck.playing and cur_sample >= deck.total:
            deck.pause()
            deck.pos = 0
        frame_idx = min(renderer.audio.total_frames - 1, int((cur_sample / float(sr)) * FPS))

        canvas = renderer.render_frame(frame_idx)
        pygame.transform.scale(canvas, (PREVIEW_W, PREVIEW_H), screen)
        pygame.display.flip()
        clock.tick(FPS)

    deck.pause()
    pygame.quit()
    return 0


def export_video(
    track_name: str = "skeleton",
    output_path: Path | None = None,
    max_duration: float | None = None,
    extended_mode: bool = False,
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
        renderer, _, _, audio_path = _load_skeleton_pipeline(
            pygame, track_name, extended_mode=extended_mode
        )
    except FileNotFoundError as exc:
        print(exc)
        pygame.quit()
        return 1

    out_dir = track_output_dir(track_name)
    out_dir.mkdir(parents=True, exist_ok=True)
    mp4_path = output_path if output_path is not None else (out_dir / f"{track_name}.mp4")

    total_frames = renderer.audio.total_frames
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
                    prog_bar = "#" * filled + "-" * (bar_w - filled)
                    sys.stdout.write(
                        f"\r  [{prog_bar}] {pct:5.1f}%  {done:4d}/{total_frames}  "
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
        description="Retro 320x240 3D dancing skeleton & bonfire visualizer & MP4 exporter."
    )
    parser.add_argument(
        "--track", default="skeleton", help="Track name (default: skeleton)"
    )
    parser.add_argument(
        "--extended",
        action="store_true",
        help="Enable extended 3-skeleton dirt-mound emergence choreography & pulled-back framing.",
    )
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
    """CLI entrypoint when running visualizer_skeleton.py directly."""
    args = _parse_args(argv)
    use_ext = bool(args.extended or args.track == "skeleton_extended")
    if args.export_video:
        return export_video(
            track_name=args.track,
            max_duration=args.duration,
            extended_mode=use_ext,
        )
    return run_visualizer(track_name=args.track, extended_mode=use_ext)


if __name__ == "__main__":
    sys.exit(main())
