#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright 2026 Dustin Massop
"""Low-Res Late-90s Demoscene Cracktro Visualizer & MP4 Exporter for Keygen Horizon.

Renders crisp native 320x240 VGA pixel-mode visuals upscaled with nearest-neighbor scaling
to 960x720 (3x live preview @ 60 FPS) and 1280x960 (4x deterministic headless MP4 export @
30 FPS via ffmpeg muxed against master.ogg):
- Scene 1: 3D perspective starfield + pre-spawned note labels (C#6, F#5, A5, ...) flying
  from the left ahead of their audio timestamp (t_spawn = t_note - distance / vx) so each
  collision with the central pulsing barrier, impact pulse, color change, and transformation
  into a bouncing geometric shape occurs at the exact timestamp t_note when the note sounds.
- Section Transitions (Bars 17, 33, 49, 61): Full-screen neon square takeover rushing
  straight at the camera into Spiral Peel-Apart mandala sequences (unwinding tile-by-tile
  to empty black + scanline wipe) and Copper-Bar Raster Wave sequences (pixel-dissolving
  back into the starfield).
"""
# pylint: disable=too-many-lines,too-many-locals,too-many-statements,too-many-branches,too-many-arguments,too-many-positional-arguments,too-many-instance-attributes,too-many-return-statements,too-many-nested-blocks,line-too-long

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
    track_stem_ogg,
)

# Native 320x240 late-90s VGA demoscene canvas & clean integer nearest-neighbor upscale sizes
NATIVE_W: int = 320
NATIVE_H: int = 240
PREVIEW_W: int = 960   # 3x exact integer nearest-neighbor
PREVIEW_H: int = 720
PREVIEW_FPS: int = 60
EXPORT_W: int = 1280   # 4x exact integer nearest-neighbor
EXPORT_H: int = 960
EXPORT_FPS: int = 30

# Central pulsing geometric barrier X coordinate in native 320x240 space
BARRIER_X: int = 162
NOTE_HIT_X: float = float(BARRIER_X - 10)
NOTE_TARGET_TRAVEL_SEC: float = 0.42
TRANSITION_BARS: tuple[int, ...] = (17, 33, 49, 61)
SHAPE_KINDS: tuple[str, ...] = ("triangle", "diamond", "cross", "star", "hexagon")

# Bright late-90s VGA demoscene palette
VGA_BRIGHT_COLORS: tuple[tuple[int, int, int], ...] = (
    (36, 248, 255),   # electric cyan
    (255, 58, 212),   # hot magenta
    (255, 244, 68),   # acid yellow
    (74, 255, 114),   # neon lime
    (255, 134, 42),   # laser orange
    (184, 96, 255),   # plasma violet
    (82, 182, 255),   # VGA hyper sky
    (255, 78, 124),   # vivid neon coral
)

# Self-contained 5x7 crisp pixel bitmap font (zero external font dependencies)
_FONT_5X7: dict[str, tuple[str, ...]] = {
    "A": ("01110", "10001", "10001", "11111", "10001", "10001", "10001"),
    "B": ("11110", "10001", "10001", "11110", "10001", "10001", "11110"),
    "C": ("01110", "10001", "10000", "10000", "10000", "10001", "01110"),
    "D": ("11100", "10010", "10001", "10001", "10001", "10010", "11100"),
    "E": ("11111", "10000", "10000", "11110", "10000", "10000", "11111"),
    "F": ("11111", "10000", "10000", "11110", "10000", "10000", "10000"),
    "G": ("01110", "10001", "10000", "10111", "10001", "10001", "01110"),
    "H": ("10001", "10001", "10001", "11111", "10001", "10001", "10001"),
    "I": ("01110", "00100", "00100", "00100", "00100", "00100", "01110"),
    "J": ("00111", "00010", "00010", "00010", "10010", "10010", "01100"),
    "K": ("10001", "10010", "10100", "11000", "10100", "10010", "10001"),
    "L": ("10000", "10000", "10000", "10000", "10000", "10000", "11111"),
    "M": ("10001", "11011", "10101", "10101", "10001", "10001", "10001"),
    "N": ("10001", "11001", "10101", "10011", "10001", "10001", "10001"),
    "O": ("01110", "10001", "10001", "10001", "10001", "10001", "01110"),
    "P": ("11110", "10001", "10001", "11110", "10000", "10000", "10000"),
    "Q": ("01110", "10001", "10001", "10001", "10101", "10010", "01101"),
    "R": ("11110", "10001", "10001", "11110", "10100", "10010", "10001"),
    "S": ("01111", "10000", "10000", "01110", "00001", "00001", "11110"),
    "T": ("11111", "00100", "00100", "00100", "00100", "00100", "00100"),
    "U": ("10001", "10001", "10001", "10001", "10001", "10001", "01110"),
    "V": ("10001", "10001", "10001", "10001", "10001", "01010", "00100"),
    "W": ("10001", "10001", "10001", "10101", "10101", "11011", "10001"),
    "X": ("10001", "10001", "01010", "00100", "01010", "10001", "10001"),
    "Y": ("10001", "10001", "01010", "00100", "00100", "00100", "00100"),
    "Z": ("11111", "00001", "00010", "00100", "01000", "10000", "11111"),
    "0": ("01110", "10011", "10101", "10101", "11001", "10001", "01110"),
    "1": ("00100", "01100", "00100", "00100", "00100", "00100", "01110"),
    "2": ("01110", "10001", "00001", "00110", "01000", "10000", "11111"),
    "3": ("11110", "00001", "00001", "01110", "00001", "00001", "11110"),
    "4": ("00010", "00110", "01010", "10010", "11111", "00010", "00010"),
    "5": ("11111", "10000", "11110", "00001", "00001", "10001", "01110"),
    "6": ("01110", "10000", "11110", "10001", "10001", "10001", "01110"),
    "7": ("11111", "00001", "00010", "00100", "01000", "01000", "01000"),
    "8": ("01110", "10001", "10001", "01110", "10001", "10001", "01110"),
    "9": ("01110", "10001", "10001", "01111", "00001", "00010", "01100"),
    "#": ("01010", "11111", "01010", "01010", "11111", "01010", "00000"),
    "/": ("00001", "00010", "00010", "00100", "01000", "01000", "10000"),
    "-": ("00000", "00000", "00000", "11111", "00000", "00000", "00000"),
    "+": ("00000", "00100", "00100", "11111", "00100", "00100", "00000"),
    ":": ("00000", "00100", "00100", "00000", "00100", "00100", "00000"),
    ".": ("00000", "00000", "00000", "00000", "00000", "01100", "01100"),
    "!": ("00100", "00100", "00100", "00100", "00100", "00000", "00100"),
    " ": ("00000", "00000", "00000", "00000", "00000", "00000", "00000"),
}


def draw_pixel_text(
    surf,
    text: str,
    x: int,
    y: int,
    color: tuple[int, int, int],
    *,
    scale: int = 1,
    shadow_color: tuple[int, int, int] | None = (8, 8, 18),
) -> int:
    """Blit crisp 5x7 bitmap text onto a Pygame Surface; returns total pixel width drawn."""
    s = max(1, int(scale))
    cursor_x = int(x)
    top_y = int(y)
    for ch in str(text).upper():
        glyph = _FONT_5X7.get(ch, _FONT_5X7[" "])
        for row_i, row_str in enumerate(glyph):
            py = top_y + row_i * s
            for col_i, bit in enumerate(row_str):
                if bit == "1":
                    px = cursor_x + col_i * s
                    if shadow_color is not None:
                        surf.fill(shadow_color, (px + s, py + s, s, s))
                    surf.fill(color, (px, py, s, s))
        cursor_x += 6 * s
    return max(0, cursor_x - int(x) - s)


# ---------------------------------------------------------------------------
# Multi-Rate (1x/2x) Audio Feature Extraction & Stem Reader
# ---------------------------------------------------------------------------


@dataclass
class KeygenAudioData:
    """Precomputed multi-rate (1x/2x) audio envelopes & transition metadata."""

    duration_sec: float
    fps: int
    total_frames: int
    bpm: float
    loaded_stems: tuple[str, ...]
    bass_rms: np.ndarray            # 1x bass / bounce energy [0..1]
    drums_transient: np.ndarray     # 2x snare/break transient flux [0..1]
    lead_flux: np.ndarray           # lead OPL3 FM activity [0..1]
    stab_flux: np.ndarray           # 11025 Hz orchestra hit spikes [0..1]
    high_air: np.ndarray            # 2x high-band / 50 Hz arp energy [0..1]
    beat_phase_1x: np.ndarray       # 1x beat cycle [0..1)
    beat_phase_2x: np.ndarray       # 2x double-time cycle [0..1)
    transition_secs: tuple[float, ...]  # Exact timestamps for Bars 17, 33, 49, 61


def _smooth_env(arr: np.ndarray, attack: float = 0.65, release: float = 0.18) -> np.ndarray:
    """Fast-attack, smooth-release exponential envelope follower."""
    out = np.empty(arr.shape[0], dtype=np.float32)
    cur = 0.0
    a_up = float(np.clip(attack, 0.05, 1.0))
    a_dn = float(np.clip(release, 0.01, 1.0))
    for i, val in enumerate(arr):
        v = float(val)
        cur = cur + (v - cur) * (a_up if v > cur else a_dn)
        out[i] = cur
    return out


def _norm_pct(arr: np.ndarray, pct: float = 98.0) -> np.ndarray:
    """Robust percentile normalization into [0, 1]."""
    if arr.size == 0:
        return arr.astype(np.float32)
    ref = float(np.percentile(arr, pct))
    if ref < 1e-6:
        ref = float(np.max(arr))
    if ref < 1e-6:
        return np.zeros_like(arr, dtype=np.float32)
    return np.clip(arr / ref, 0.0, 1.0).astype(np.float32)


def _stem_rms_and_flux(
    mono: np.ndarray,
    total_frames: int,
    hop: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute per-frame RMS and positive onset flux from a mono stem."""
    rms = np.zeros(total_frames, dtype=np.float32)
    flux = np.zeros(total_frames, dtype=np.float32)
    n = mono.shape[0]
    prev = 0.0
    for f_idx in range(total_frames):
        s0 = f_idx * hop
        s1 = min(n, s0 + hop)
        if s1 > s0:
            seg = mono[s0:s1]
            val = float(np.sqrt(np.mean(seg * seg)))
            rms[f_idx] = val
            flux[f_idx] = max(0.0, val - prev * 0.80)
            prev = val
    return _norm_pct(rms, 98.0), _norm_pct(flux, 98.5)


def _resolve_transition_secs(amap: dict, bpm: float) -> tuple[float, ...]:
    """Resolve exact transition timestamps (seconds) for Bars 17, 33, 49, 61."""
    bars = amap.get("bars", [])
    sec_per_bar = (60.0 / max(40.0, bpm)) * 4.0
    out: list[float] = []
    for b_num in TRANSITION_BARS:
        if len(bars) >= b_num:
            out.append(float(bars[b_num - 1].get("start_sec", (b_num - 1) * sec_per_bar)))
        else:
            out.append((b_num - 1) * sec_per_bar)
    return tuple(out)


def extract_keygen_audio_data(
    mono: np.ndarray,
    sr: int,
    amap: dict,
    fps: int = EXPORT_FPS,
    *,
    bass_mono: np.ndarray | None = None,
    drums_mono: np.ndarray | None = None,
    lead_mono: np.ndarray | None = None,
    orch_mono: np.ndarray | None = None,
    arp_mono: np.ndarray | None = None,
) -> KeygenAudioData:
    """Precompute multi-rate (1x/2x) audio envelopes from master.ogg + optional stems."""
    n_samples = mono.shape[0]
    duration_sec = n_samples / float(max(1, sr))
    total_frames = max(1, int(round(duration_sec * fps)))
    hop = max(1, int(round(sr / float(fps))))

    win_n = min(2048, max(256, 1 << int(math.ceil(math.log2(max(256, hop * 2))))))
    half_w = win_n // 2
    window = np.hanning(win_n).astype(np.float32)
    freqs = np.fft.rfftfreq(win_n, d=1.0 / float(sr))

    m_bass = (freqs >= 35.0) & (freqs < 210.0)
    m_mid = (freqs >= 420.0) & (freqs < 3000.0)
    m_snare = (freqs >= 900.0) & (freqs < 5200.0)
    m_air = (freqs >= 3000.0) & (freqs <= min(16000.0, sr * 0.48))

    padded = np.pad(mono.astype(np.float32), (half_w, half_w))
    raw_bass = np.zeros(total_frames, dtype=np.float32)
    raw_drums = np.zeros(total_frames, dtype=np.float32)
    raw_lead = np.zeros(total_frames, dtype=np.float32)
    raw_air = np.zeros(total_frames, dtype=np.float32)
    prev_spec = np.zeros(freqs.shape[0], dtype=np.float32)

    for f_idx in range(total_frames):
        center = f_idx * hop
        seg = padded[center : center + win_n]
        if seg.shape[0] < win_n:
            seg = np.pad(seg, (0, win_n - seg.shape[0]))
        spec = np.abs(np.fft.rfft(seg * window)).astype(np.float32)
        raw_bass[f_idx] = float(np.sqrt(np.mean(spec[m_bass] ** 2))) if np.any(m_bass) else 0.0
        raw_air[f_idx] = float(np.sqrt(np.mean(spec[m_air] ** 2))) if np.any(m_air) else 0.0
        diff = np.maximum(0.0, spec - prev_spec * np.float32(0.78))
        raw_drums[f_idx] = float(np.mean(diff[m_snare])) if np.any(m_snare) else 0.0
        raw_lead[f_idx] = float(np.mean(diff[m_mid])) if np.any(m_mid) else 0.0
        prev_spec = spec

    bass_n = _norm_pct(raw_bass, 98.0)
    drums_n = _norm_pct(raw_drums, 98.5)
    lead_n = _norm_pct(raw_lead, 98.5)
    stab_n = drums_n.copy()
    air_n = _norm_pct(raw_air, 98.0)

    loaded: list[str] = []
    if bass_mono is not None and bass_mono.size > 0:
        b_rms, _ = _stem_rms_and_flux(bass_mono, total_frames, hop)
        bass_n = np.clip(0.28 * bass_n + 0.72 * b_rms, 0.0, 1.0)
        loaded.append("bass")
    if drums_mono is not None and drums_mono.size > 0:
        _, d_flux = _stem_rms_and_flux(drums_mono, total_frames, hop)
        drums_n = np.clip(0.22 * drums_n + 0.78 * d_flux, 0.0, 1.0)
        loaded.append("drums_tracker")
    if lead_mono is not None and lead_mono.size > 0:
        _, l_flux = _stem_rms_and_flux(lead_mono, total_frames, hop)
        lead_n = np.clip(0.25 * lead_n + 0.75 * l_flux, 0.0, 1.0)
        loaded.append("lead_opl_fm")
    if orch_mono is not None and orch_mono.size > 0:
        _, o_flux = _stem_rms_and_flux(orch_mono, total_frames, hop)
        stab_n = o_flux
        loaded.append("orch_stab_hits")
    if arp_mono is not None and arp_mono.size > 0:
        a_rms, _ = _stem_rms_and_flux(arp_mono, total_frames, hop)
        air_n = np.clip(0.28 * air_n + 0.72 * a_rms, 0.0, 1.0)
        loaded.append("counter_chip_arp")

    fps_scale = 30.0 / float(max(15, fps))
    bass_env = _smooth_env(bass_n, attack=0.66, release=0.18 * fps_scale)
    drums_env = _smooth_env(drums_n, attack=0.90, release=0.30 * fps_scale)
    lead_env = _smooth_env(lead_n, attack=0.84, release=0.24 * fps_scale)
    stab_env = _smooth_env(stab_n, attack=0.92, release=0.28 * fps_scale)
    air_env = _smooth_env(air_n, attack=0.60, release=0.20 * fps_scale)

    bpm = float(amap.get("bpm", 152.0))
    t_frames = np.arange(total_frames, dtype=np.float64) / float(max(1, fps))
    beats = t_frames * (bpm / 60.0)
    phase_1x = np.mod(beats, 1.0).astype(np.float32)
    phase_2x = np.mod(beats * 2.0, 1.0).astype(np.float32)
    trans_secs = _resolve_transition_secs(amap, bpm)

    return KeygenAudioData(
        duration_sec=duration_sec,
        fps=fps,
        total_frames=total_frames,
        bpm=bpm,
        loaded_stems=tuple(loaded),
        bass_rms=bass_env,
        drums_transient=drums_env,
        lead_flux=lead_env,
        stab_flux=stab_env,
        high_air=air_env,
        beat_phase_1x=phase_1x,
        beat_phase_2x=phase_2x,
        transition_secs=trans_secs,
    )


def _load_optional_keygen_stems(track_name: str) -> dict[str, np.ndarray]:
    """Load available keygen_horizon stems for multi-rate audio reactivity."""
    stems: dict[str, np.ndarray] = {}
    candidates = {
        "bass": ("bass", "bass_tracker_bounce"),
        "drums_tracker": ("drums_tracker",),
        "lead_opl_fm": ("lead_opl_fm",),
        "orch_stab_hits": ("orch_stab_hits",),
        "counter_chip_arp": ("counter_chip_arp",),
    }
    for key, names in candidates.items():
        for stem_name in names:
            p = track_stem_ogg(track_name, stem_name)
            if p.exists():
                try:
                    _, mono, _ = load_audio_stereo_and_mono(p, sample_rate=SAMPLE_RATE)
                    stems[key] = mono
                    break
                except (OSError, RuntimeError):
                    pass
    return stems


# ---------------------------------------------------------------------------
# Scene Timeline Choreographer (Square Takeover -> Spiral Peel / Copper Wave)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ScenePhase:
    """Active demoscene sequence state at timestamp t_sec."""

    mode: str           # "starfield", "square_takeover", "spiral_peel", "scanline_wipe", "copper_wave", "pixel_dissolve"
    progress: float     # normalized progress [0..1] inside the active transition/sequence
    transition_idx: int # 0..3 for Bars 17/33/49/61, or -1 for baseline starfield
    section_idx: int    # 0..4 corresponding to the 5 track sections


def scene_phase_at(t_sec: float, transition_secs: tuple[float, ...]) -> ScenePhase:
    """Determine the exact demoscene visual sequence active at timestamp t_sec."""
    t = max(0.0, float(t_sec))
    t17, t33, t49, t61 = (
        transition_secs[0] if len(transition_secs) > 0 else 25.26,
        transition_secs[1] if len(transition_secs) > 1 else 50.52,
        transition_secs[2] if len(transition_secs) > 2 else 75.79,
        transition_secs[3] if len(transition_secs) > 3 else 94.73,
    )

    # Current musical section index (0..4)
    if t < t17:
        sec_idx = 0
    elif t < t33:
        sec_idx = 1
    elif t < t49:
        sec_idx = 2
    elif t < t61:
        sec_idx = 3
    else:
        sec_idx = 4

    # Transition 0 (Bar 17): Full-Screen Square Takeover -> Spiral Peel-Apart (to black) -> Scanline Wipe
    if t17 <= t < t17 + 1.05:
        return ScenePhase("square_takeover", (t - t17) / 1.05, 0, sec_idx)
    if t17 + 1.05 <= t < t17 + 5.25:
        return ScenePhase("spiral_peel", (t - (t17 + 1.05)) / 4.20, 0, sec_idx)
    if t17 + 5.25 <= t < t17 + 5.95:
        return ScenePhase("scanline_wipe", (t - (t17 + 5.25)) / 0.70, 0, sec_idx)

    # Transition 1 (Bar 33): Full-Screen Square Takeover -> Copper-Bar Raster Wave -> Pixel Dissolve
    if t33 <= t < t33 + 1.05:
        return ScenePhase("square_takeover", (t - t33) / 1.05, 1, sec_idx)
    dissolve_start = max(t33 + 3.0, t49 - 1.35)
    if t33 + 1.05 <= t < dissolve_start:
        span = max(0.5, dissolve_start - (t33 + 1.05))
        return ScenePhase("copper_wave", (t - (t33 + 1.05)) / span, 1, sec_idx)
    if dissolve_start <= t < t49:
        span = max(0.2, t49 - dissolve_start)
        return ScenePhase("pixel_dissolve", (t - dissolve_start) / span, 1, sec_idx)

    # Transition 2 (Bar 49): Full-Screen Square Takeover -> Spiral Peel-Apart -> Scanline Wipe
    if t49 <= t < t49 + 1.00:
        return ScenePhase("square_takeover", (t - t49) / 1.00, 2, sec_idx)
    if t49 + 1.00 <= t < t49 + 4.80:
        return ScenePhase("spiral_peel", (t - (t49 + 1.00)) / 3.80, 2, sec_idx)
    if t49 + 4.80 <= t < t49 + 5.45:
        return ScenePhase("scanline_wipe", (t - (t49 + 4.80)) / 0.65, 2, sec_idx)

    # Transition 3 (Bar 61): Full-Screen Square Takeover -> Turbo Copper Wave -> Pixel Dissolve -> Climax Starfield
    if t61 <= t < t61 + 0.95:
        return ScenePhase("square_takeover", (t - t61) / 0.95, 3, sec_idx)
    if t61 + 0.95 <= t < t61 + 2.85:
        return ScenePhase("copper_wave", (t - (t61 + 0.95)) / 1.90, 3, sec_idx)
    if t61 + 2.85 <= t < t61 + 3.55:
        return ScenePhase("pixel_dissolve", (t - (t61 + 2.85)) / 0.70, 3, sec_idx)

    return ScenePhase("starfield", 0.0, -1, sec_idx)


# ---------------------------------------------------------------------------
# Pre-Simulated 3D Starfield + Note-to-Shape Barrier Bounce Physics
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class NoteParticleFrame:
    """Snapshot of a live note label (pre-hit) or transformed VGA geometric shape (post-hit)."""

    x: float
    y: float
    bounced: bool
    label: str
    shape: str
    color: tuple[int, int, int]
    angle: float
    size: float
    alpha: float


@dataclass(frozen=True)
class BarrierSpark:
    """Short-lived pixel spark burst emitted when a note hits the central barrier."""

    x: float
    y: float
    color: tuple[int, int, int]
    size: int


@dataclass(frozen=True)
class NoteTrajectoryRecord:
    """Pre-spawn and barrier-collision timing metadata for a simulated note projectile."""

    label: str
    layer: str
    t_note: float
    t_spawn: float
    travel_time: float
    spawn_frame: int
    impact_frame: int
    x_start: float
    hit_x: float
    vx_pre: float
    x_at_frame0: float | None


@dataclass
class KeygenSimCache:
    """Deterministic pre-simulated starfield trajectories, note-to-shape bounces & barrier impacts."""

    star_x: np.ndarray        # (F, N_STARS) normalized [-1.6, 1.6]
    star_y: np.ndarray        # (F, N_STARS) normalized [-1.2, 1.2]
    star_z: np.ndarray        # (F, N_STARS) depth [0.05..1.0]
    star_prev_z: np.ndarray   # (F, N_STARS) previous depth for motion streaks
    star_tint: np.ndarray     # (N_STARS,) palette index
    particles_by_frame: list[list[NoteParticleFrame]]
    sparks_by_frame: list[list[BarrierSpark]]
    barrier_impact: np.ndarray  # (F,) impact flash intensity [0..1]
    total_notes_spawned: int
    total_barrier_bounces: int
    shapes_used: tuple[str, ...]
    colors_used: tuple[tuple[int, int, int], ...]
    note_records: tuple[NoteTrajectoryRecord, ...] = ()


def _fallback_note_events(duration_sec: float, bpm: float) -> list[dict[str, Any]]:
    """Generate deterministic F# Dorian note events if arrangement_map lacks note_events."""
    cycle = ("F#5", "A5", "C#6", "B5", "E6", "D6", "G#5", "F#6")
    midis = (78, 81, 85, 83, 88, 86, 80, 90)
    step_s = (60.0 / max(40.0, bpm)) * 0.5
    out: list[dict[str, Any]] = []
    idx = 0
    t = 0.0
    while t < duration_sec:
        k = idx % len(cycle)
        out.append(
            {
                "time_sec": round(t, 4),
                "note": cycle[k],
                "midi": midis[k],
                "layer": "lead_opl_fm",
                "velocity": 1.0,
            }
        )
        t += step_s
        idx += 1
    return out


def simulate_keygen_world(
    audio: KeygenAudioData,
    amap: dict,
    *,
    num_stars: int = 160,
    seed: int = 9201,
) -> KeygenSimCache:
    """Deterministically simulate the 3D starfield & note-label-to-shape barrier bounce physics."""
    n_f = audio.total_frames
    fps = float(max(1, audio.fps))
    dt = 1.0 / fps
    rng = np.random.default_rng(int(seed))

    # 1) 3D Perspective Starfield simulation
    n_s = max(32, int(num_stars))
    sx = rng.uniform(-1.55, 1.55, size=n_s).astype(np.float32)
    sy = rng.uniform(-1.18, 1.18, size=n_s).astype(np.float32)
    sz = rng.uniform(0.06, 1.00, size=n_s).astype(np.float32)
    star_tint = rng.integers(0, 4, size=n_s, dtype=np.int32)

    star_x = np.empty((n_f, n_s), dtype=np.float32)
    star_y = np.empty((n_f, n_s), dtype=np.float32)
    star_z = np.empty((n_f, n_s), dtype=np.float32)
    star_prev_z = np.empty((n_f, n_s), dtype=np.float32)

    for f in range(n_f):
        prev_z = sz.copy()
        bass = float(audio.bass_rms[f])
        air = float(audio.high_air[f])
        # 1x bass drives star warp speed; 2x air adds subtle high-energy cruise lift
        warp = (0.48 + 0.85 * bass + 0.22 * air) * dt
        sz = sz - np.float32(warp)
        respawn = sz <= 0.055
        if np.any(respawn):
            cnt = int(np.sum(respawn))
            sx[respawn] = rng.uniform(-1.55, 1.55, size=cnt).astype(np.float32)
            sy[respawn] = rng.uniform(-1.18, 1.18, size=cnt).astype(np.float32)
            sz[respawn] = rng.uniform(0.86, 1.00, size=cnt).astype(np.float32)
            prev_z[respawn] = sz[respawn]
        star_x[f] = sx
        star_y[f] = sy
        star_z[f] = sz
        star_prev_z[f] = prev_z

    # 2) Pre-Spawned Note-Name Flight -> Exact Audio-Timestamp Barrier Collision -> Random Shape Bounce
    raw_events = amap.get("note_events")
    if not raw_events:
        raw_events = _fallback_note_events(audio.duration_sec, audio.bpm)

    particles_by_frame: list[list[NoteParticleFrame]] = [[] for _ in range(n_f)]
    sparks_by_frame: list[list[BarrierSpark]] = [[] for _ in range(n_f)]
    barrier_impact = np.zeros(n_f, dtype=np.float32)

    total_spawned = 0
    total_bounces = 0
    shapes_seen: set[str] = set()
    colors_seen: set[tuple[int, int, int]] = set()
    note_records: list[NoteTrajectoryRecord] = []

    hit_x_thresh = NOTE_HIT_X
    last_note_sec = -1.0
    last_label = ""
    for ev in raw_events:
        t_note = float(ev.get("time_sec", 0.0))
        if t_note < 0.0 or t_note >= audio.duration_sec:
            continue
        label = str(ev.get("note", "F#5")).upper()
        layer = str(ev.get("layer", "lead_opl_fm"))
        # Prevent exact-same-frame clutter while preserving every melody note & stab accent
        if t_note - last_note_sec < 0.045 and label == last_label:
            continue
        last_note_sec = t_note
        last_label = label

        f_hit = int(round(t_note * fps))
        if f_hit < 0 or f_hit >= n_f:
            continue

        total_spawned += 1
        midi_val = int(ev.get("midi", 78))
        # Map pitch cleanly to vertical collision lane (higher notes higher on screen) + slight jitter
        pitch_norm = float(np.clip((midi_val - 56) / 36.0, 0.0, 1.0))
        y_hit = (202.0 - pitch_norm * 158.0) + float(rng.uniform(-8.0, 8.0))
        y_hit = float(np.clip(y_hit, 34.0, 208.0))
        x_start = float(rng.uniform(6.0, 18.0))
        # Calibrate horizontal flight speed so travel_time = distance / vx_pre is ~0.42s
        vx_pre = float(rng.uniform(312.0, 354.0)) if layer == "lead_opl_fm" else float(rng.uniform(330.0, 372.0))
        vy_pre = float(rng.uniform(-10.0, 10.0))

        distance_to_barrier = hit_x_thresh - x_start
        travel_time = distance_to_barrier / vx_pre
        t_spawn = t_note - travel_time
        # Notes playing in [0.0, travel_time) start at frame 0 already in flight at exact fractional distance
        f_spawn = min(f_hit, max(0, int(math.ceil(t_spawn * fps - 1e-9))))
        x_at_f0: float | None = None
        if 0.0 < t_note < travel_time:
            x_at_f0 = hit_x_thresh - vx_pre * t_note

        # Pre-bounce color: bright crisp ice-white / cyan for lead, vivid gold for orch stabs
        pre_color = (242, 252, 255) if layer == "lead_opl_fm" else (255, 232, 118)
        # Randomized post-bounce geometric shape & bright VGA demoscene color
        shape_kind = SHAPE_KINDS[int(rng.integers(0, len(SHAPE_KINDS)))]
        col_idx = int(rng.integers(0, len(VGA_BRIGHT_COLORS)))
        post_color = VGA_BRIGHT_COLORS[col_idx]
        if post_color == pre_color:
            post_color = VGA_BRIGHT_COLORS[(col_idx + 1) % len(VGA_BRIGHT_COLORS)]

        # Randomized ricochet bounce direction off the left face of the barrier (angle in 118..242 deg)
        angle_deg = float(rng.uniform(118.0, 242.0))
        # Avoid nearly horizontal boring bounces; ensure lively diagonal scatter
        if 168.0 < angle_deg < 192.0:
            angle_deg += 22.0 if angle_deg >= 180.0 else -22.0
        speed_post = float(rng.uniform(102.0, 168.0))
        vx_post = math.cos(math.radians(angle_deg)) * speed_post
        vy_post = math.sin(math.radians(angle_deg)) * speed_post
        spin_rate = float(rng.uniform(-9.5, 9.5))
        if abs(spin_rate) < 2.2:
            spin_rate = 4.2 if spin_rate >= 0.0 else -4.2
        shape_size = float(rng.uniform(6.0, 9.5)) if layer == "lead_opl_fm" else float(rng.uniform(8.5, 11.5))

        angle_0 = float(rng.uniform(0.0, 2.0 * math.pi))

        # 2a) Pre-hit approach frames [f_spawn .. f_hit - 1]: exact analytical flight toward barrier
        for fi in range(f_spawn, f_hit):
            t_frame = fi * dt
            rem_t = max(0.0, t_note - t_frame)
            x_cur = hit_x_thresh - vx_pre * rem_t
            y_cur = y_hit - vy_pre * rem_t
            if x_cur < -24.0 or x_cur > NATIVE_W + 24.0 or y_cur < -24.0 or y_cur > NATIVE_H + 24.0:
                continue
            particles_by_frame[fi].append(
                NoteParticleFrame(
                    x=x_cur,
                    y=y_cur,
                    bounced=False,
                    label=label,
                    shape=shape_kind,
                    color=pre_color,
                    angle=angle_0,
                    size=shape_size,
                    alpha=1.0,
                )
            )

        # 2b) Exact collision on frame f_hit (timestamp t_note): barrier pulse, sparks & shape transform
        total_bounces += 1
        shapes_seen.add(shape_kind)
        colors_seen.add(post_color)
        barrier_impact[f_hit] = min(1.0, float(barrier_impact[f_hit]) + 0.72)

        # Emit 5 deterministic pixel sparks radiating from the collision point at t_note
        for _ in range(5):
            sp_ang = float(rng.uniform(0.0, 2.0 * math.pi))
            sp_spd = float(rng.uniform(42.0, 128.0))
            sp_vx = math.cos(sp_ang) * sp_spd
            sp_vy = math.sin(sp_ang) * sp_spd
            sp_life = max(4, int(round(float(rng.uniform(0.16, 0.34)) * fps)))
            for sf in range(sp_life):
                sfi = f_hit + sf
                if sfi >= n_f:
                    break
                st = sf * dt
                spx = hit_x_thresh + sp_vx * st
                spy = y_hit + sp_vy * st
                if 0.0 <= spx < NATIVE_W and 0.0 <= spy < NATIVE_H:
                    sparks_by_frame[sfi].append(
                        BarrierSpark(
                            x=spx,
                            y=spy,
                            color=post_color if sf % 2 == 0 else (255, 255, 255),
                            size=2 if sf < sp_life // 2 else 1,
                        )
                    )

        # 2c) Post-bounce ricochet frames [f_hit ..]: transformed VGA geometric shape flying away
        post_max_f = int(round(1.55 * fps)) + 1
        for df in range(post_max_f):
            fi = f_hit + df
            if fi >= n_f:
                break
            post_age = df * dt
            if post_age > 1.55:
                break
            x_cur = hit_x_thresh + vx_post * post_age
            y_cur = y_hit + vy_post * post_age
            if x_cur < -24.0 or x_cur > NATIVE_W + 24.0 or y_cur < -24.0 or y_cur > NATIVE_H + 24.0:
                break
            angle_cur = angle_0 + spin_rate * post_age
            alpha = max(0.15, 1.0 - post_age / 1.55)
            particles_by_frame[fi].append(
                NoteParticleFrame(
                    x=x_cur,
                    y=y_cur,
                    bounced=True,
                    label=label,
                    shape=shape_kind,
                    color=post_color,
                    angle=angle_cur,
                    size=shape_size,
                    alpha=alpha,
                )
            )

        note_records.append(
            NoteTrajectoryRecord(
                label=label,
                layer=layer,
                t_note=t_note,
                t_spawn=t_spawn,
                travel_time=travel_time,
                spawn_frame=f_spawn,
                impact_frame=f_hit,
                x_start=x_start,
                hit_x=hit_x_thresh,
                vx_pre=vx_pre,
                x_at_frame0=x_at_f0,
            )
        )

    # Smooth decay on barrier impact glow
    barrier_impact = _smooth_env(barrier_impact, attack=0.95, release=0.22 * (30.0 / max(15.0, fps)))

    return KeygenSimCache(
        star_x=star_x,
        star_y=star_y,
        star_z=star_z,
        star_prev_z=star_prev_z,
        star_tint=star_tint,
        particles_by_frame=particles_by_frame,
        sparks_by_frame=sparks_by_frame,
        barrier_impact=barrier_impact,
        total_notes_spawned=total_spawned,
        total_barrier_bounces=total_bounces,
        shapes_used=tuple(sorted(shapes_seen)),
        colors_used=tuple(sorted(colors_seen)),
        note_records=tuple(note_records),
    )


# ---------------------------------------------------------------------------
# Spiral Peel-Apart Grid & Pixel Dissolve Order Helpers
# ---------------------------------------------------------------------------


def _build_spiral_tile_order(cols: int = 20, rows: int = 15) -> list[tuple[int, int, float, float]]:
    """Return (col, row, radial_angle, norm_order) sorted along an outer-to-inner spiral."""
    cx = (cols - 1) * 0.5
    cy = (rows - 1) * 0.5
    entries: list[tuple[float, int, int, float]] = []
    for r in range(rows):
        for c in range(cols):
            dx = c - cx
            dy = r - cy
            rad = math.hypot(dx, dy)
            ang = math.atan2(dy, dx)
            # Archimedean spiral peel key: unwind cleanly from outer rim inward
            spiral_key = -rad * 2.4 + (ang + math.pi) / (2.0 * math.pi)
            entries.append((spiral_key, c, r, ang))
    entries.sort(key=lambda item: item[0])
    total = max(1, len(entries) - 1)
    return [
        (c, r, ang, idx / float(total))
        for idx, (_, c, r, ang) in enumerate(entries)
    ]


def _build_dissolve_thresholds(cols: int = 40, rows: int = 30, seed: int = 9301) -> np.ndarray:
    """Build deterministic 8x8 pixel-block dissolve thresholds in [0, 1)."""
    rng = np.random.default_rng(int(seed))
    return rng.random((rows, cols)).astype(np.float32)


# ---------------------------------------------------------------------------
# Low-Res 320x240 VGA Cracktro Renderer
# ---------------------------------------------------------------------------


class KeygenHorizonRenderer:
    """Native 320x240 late-90s demoscene renderer with clean nearest-neighbor upscale."""

    def __init__(
        self,
        pygame_mod,
        audio: KeygenAudioData,
        sim: KeygenSimCache,
        *,
        out_width: int = PREVIEW_W,
        out_height: int = PREVIEW_H,
    ) -> None:
        self.pg = pygame_mod
        self.audio = audio
        self.sim = sim
        self.out_w = int(out_width)
        self.out_h = int(out_height)

        self.canvas = pygame_mod.Surface((NATIVE_W, NATIVE_H))
        self.aux_canvas = pygame_mod.Surface((NATIVE_W, NATIVE_H))
        self.emblem_surf = pygame_mod.Surface((NATIVE_W, NATIVE_H))
        self.output_surf = pygame_mod.Surface((self.out_w, self.out_h))

        self._spiral_cols = 20
        self._spiral_rows = 15
        self._spiral_tiles = _build_spiral_tile_order(self._spiral_cols, self._spiral_rows)
        self._dissolve_grid = _build_dissolve_thresholds(40, 30, seed=9301)

    def _draw_geometric_shape(
        self,
        surf,
        shape: str,
        cx: float,
        cy: float,
        radius: float,
        angle: float,
        color: tuple[int, int, int],
    ) -> None:
        """Draw a crisp low-res VGA geometric shape (triangle, diamond, cross, star, hexagon)."""
        r = max(3.0, float(radius))
        if shape == "triangle":
            pts = [
                (
                    int(round(cx + math.cos(angle + i * 2.0943951) * r)),
                    int(round(cy + math.sin(angle + i * 2.0943951) * r)),
                )
                for i in range(3)
            ]
            self.pg.draw.polygon(surf, color, pts)
            self.pg.draw.polygon(surf, (255, 255, 255), pts, 1)
        elif shape == "diamond":
            pts = [
                (
                    int(round(cx + math.cos(angle + i * 1.5707963) * (r * (1.2 if i % 2 == 0 else 0.72)))),
                    int(round(cy + math.sin(angle + i * 1.5707963) * (r * (1.2 if i % 2 == 0 else 0.72)))),
                )
                for i in range(4)
            ]
            self.pg.draw.polygon(surf, color, pts)
            self.pg.draw.polygon(surf, (255, 255, 255), pts, 1)
        elif shape == "cross":
            for arm_off in (0.0, math.pi * 0.5):
                ca = math.cos(angle + arm_off) * r
                sa = math.sin(angle + arm_off) * r
                p0 = (int(round(cx - ca)), int(round(cy - sa)))
                p1 = (int(round(cx + ca)), int(round(cy + sa)))
                self.pg.draw.line(surf, color, p0, p1, 3)
                self.pg.draw.line(surf, (255, 255, 255), p0, p1, 1)
        elif shape == "star":
            pts = []
            for i in range(10):
                rad_i = r * (1.15 if i % 2 == 0 else 0.48)
                a_i = angle + i * (math.pi / 5.0)
                pts.append((int(round(cx + math.cos(a_i) * rad_i)), int(round(cy + math.sin(a_i) * rad_i))))
            self.pg.draw.polygon(surf, color, pts)
        else:  # "hexagon"
            pts = [
                (
                    int(round(cx + math.cos(angle + i * 1.0471975) * r)),
                    int(round(cy + math.sin(angle + i * 1.0471975) * r)),
                )
                for i in range(6)
            ]
            self.pg.draw.polygon(surf, color, pts)
            self.pg.draw.polygon(surf, (255, 255, 255), pts, 1)

    def _draw_starfield_and_barrier(self, surf, frame_idx: int, sec_idx: int) -> None:
        """Render Scene 1: 3D perspective starfield + pulsing barrier + live note-to-shape bounce."""
        bass = float(self.audio.bass_rms[frame_idx])
        drums = float(self.audio.drums_transient[frame_idx])
        beat_1x = float(self.audio.beat_phase_1x[frame_idx])
        beat_2x = float(self.audio.beat_phase_2x[frame_idx])
        impact = float(self.sim.barrier_impact[frame_idx])
        t_sec = frame_idx / float(max(1, self.audio.fps))

        # Deep space CRT background with subtle section hue shift
        bg_tints = ((4, 6, 16), (8, 4, 20), (4, 10, 20), (10, 5, 22), (12, 4, 24))
        surf.fill(bg_tints[sec_idx % len(bg_tints)])

        # Subtle retro horizon wireframe accent bands in overdrive/climax
        if sec_idx in (1, 3, 4):
            grid_col = (18, 32, 64) if sec_idx != 4 else (34, 20, 62)
            for gy in (18, 222):
                self.pg.draw.line(surf, grid_col, (0, gy), (NATIVE_W, gy), 1)

        # 1) 3D Perspective Starfield streaking toward camera
        cx_s = NATIVE_W * 0.5
        cy_s = NATIVE_H * 0.5
        focal = 128.0
        sx_arr = self.sim.star_x[frame_idx]
        sy_arr = self.sim.star_y[frame_idx]
        sz_arr = self.sim.star_z[frame_idx]
        pz_arr = self.sim.star_prev_z[frame_idx]
        tints = self.sim.star_tint

        for i in range(sx_arr.shape[0]):
            z = float(sz_arr[i])
            pz = float(pz_arr[i])
            px = int(round(cx_s + (float(sx_arr[i]) / z) * focal))
            py = int(round(cy_s + (float(sy_arr[i]) / z) * focal))
            if px < -4 or px >= NATIVE_W + 4 or py < -4 or py >= NATIVE_H + 4:
                continue
            bright = max(0.18, min(1.0, 1.12 - z))
            tint_id = int(tints[i])
            if tint_id == 0:
                col = (int(220 * bright), int(245 * bright), int(255 * bright))
            elif tint_id == 1:
                col = (int(90 * bright), int(230 * bright), int(255 * bright))
            elif tint_id == 2:
                col = (int(255 * bright), int(125 * bright), int(235 * bright))
            else:
                col = (int(195 * bright), int(255 * bright), int(175 * bright))

            if pz > z + 0.002 and z < 0.72:
                ox = int(round(cx_s + (float(sx_arr[i]) / pz) * focal))
                oy = int(round(cy_s + (float(sy_arr[i]) / pz) * focal))
                self.pg.draw.line(surf, col, (ox, oy), (px, py), 1)
            sz_px = 2 if z < 0.30 else 1
            surf.fill(col, (px, py, sz_px, sz_px))

        # 2) Central Pulsing Geometric Energy Barrier (1x bass scale + 2x flash shimmer)
        pulse_1x = 0.5 * (1.0 + math.sin(beat_1x * 2.0 * math.pi))
        flicker_2x = 0.5 * (1.0 + math.sin(beat_2x * 2.0 * math.pi))
        half_w = int(round(4 + 3.0 * bass + 3.5 * impact + 1.5 * pulse_1x))
        bar_col_outer = (28, 128, 224) if sec_idx != 4 else (228, 44, 178)
        bar_col_mid = (52, 238, 255) if impact < 0.45 else (255, 240, 92)
        bar_col_core = (255, 255, 255) if (impact > 0.32 or drums > 0.65) else (196, 250, 255)

        # Outer pulsing barrier column + geometric diamond lattice nodes along y
        self.pg.draw.rect(surf, bar_col_outer, (BARRIER_X - half_w, 16, half_w * 2, NATIVE_H - 32), 1)
        self.pg.draw.line(surf, bar_col_mid, (BARRIER_X - 1, 18), (BARRIER_X - 1, NATIVE_H - 18), 2)
        self.pg.draw.line(surf, bar_col_core, (BARRIER_X, 18), (BARRIER_X, NATIVE_H - 18), 1)

        node_shift = int(round((t_sec * 36.0) % 24.0))
        for ny in range(20 + node_shift, NATIVE_H - 18, 24):
            nr = 4 + int(round(2.5 * bass + 2.5 * impact + 1.0 * flicker_2x))
            d_pts = (
                (BARRIER_X, ny - nr),
                (BARRIER_X + nr, ny),
                (BARRIER_X, ny + nr),
                (BARRIER_X - nr, ny),
            )
            self.pg.draw.polygon(surf, bar_col_mid, d_pts, 1)

        # Central pulsing barrier medallion ring
        med_r = int(round(12 + 6.0 * bass + 6.0 * impact))
        self.pg.draw.circle(surf, bar_col_outer, (BARRIER_X, NATIVE_H // 2), med_r + 3, 1)
        self.pg.draw.circle(surf, bar_col_mid, (BARRIER_X, NATIVE_H // 2), med_r, 1)

        # 3) Barrier Impact Sparks
        for sp in self.sim.sparks_by_frame[frame_idx]:
            surf.fill(sp.color, (int(round(sp.x)), int(round(sp.y)), sp.size, sp.size))

        # 4) Active Note Labels (pre-bounce) & Transformed VGA Geometric Shapes (post-bounce)
        for p in self.sim.particles_by_frame[frame_idx]:
            if not p.bounced:
                # Subtle speed trail behind incoming note label
                tx = int(round(p.x))
                ty = int(round(p.y))
                self.pg.draw.line(surf, (44, 118, 178), (max(0, tx - 10), ty + 3), (tx - 2, ty + 3), 1)
                draw_pixel_text(surf, p.label, tx, ty, p.color, scale=1, shadow_color=(6, 10, 24))
            else:
                self._draw_geometric_shape(surf, p.shape, p.x, p.y, p.size, p.angle, p.color)

        # Brief crisp retro cracktro banner on Launch (0-4.2s) and Final Cadence (last 4.5s)
        if t_sec < 4.2 or (self.audio.duration_sec - t_sec) < 4.5:
            banner_col = VGA_BRIGHT_COLORS[int(t_sec * 6.0) % len(VGA_BRIGHT_COLORS)]
            draw_pixel_text(surf, "KEYGEN HORIZON", 118, 8, banner_col, scale=1)
            draw_pixel_text(surf, "152 BPM // F# DORIAN", 100, 226, (186, 238, 255), scale=1)

    def _draw_square_takeover(self, surf, frame_idx: int, progress: float, trans_idx: int) -> None:
        """Neon wireframe + solid square rushing straight at the camera to take over 100% of screen."""
        self._draw_starfield_and_barrier(surf, frame_idx, max(0, trans_idx))
        u = float(np.clip(progress, 0.0, 1.0))
        # Exponential camera rush curve so the square snaps cleanly to full-screen coverage
        rush = u * u * (3.0 - 2.0 * u)
        scale = 0.04 + 1.24 * (rush ** 1.45)

        cx = NATIVE_W // 2
        cy = NATIVE_H // 2
        half_w = int(round(NATIVE_W * 0.5 * scale))
        half_h = int(round(NATIVE_H * 0.5 * scale))

        primary = VGA_BRIGHT_COLORS[(trans_idx * 2) % len(VGA_BRIGHT_COLORS)]
        accent = VGA_BRIGHT_COLORS[(trans_idx * 2 + 1) % len(VGA_BRIGHT_COLORS)]
        fill_col = (
            int(primary[0] * (0.28 + 0.55 * rush)),
            int(primary[1] * (0.28 + 0.55 * rush)),
            int(primary[2] * (0.28 + 0.55 * rush)),
        )

        rect = self.pg.Rect(cx - half_w, cy - half_h, max(2, half_w * 2), max(2, half_h * 2))
        self.pg.draw.rect(surf, fill_col, rect)
        self.pg.draw.rect(surf, primary, rect, 3)

        # Nested rushing wireframe tunnel squares for 90s vector-demo depth
        for k in (0.78, 0.56, 0.34):
            iw = max(2, int(round(half_w * k)))
            ih = max(2, int(round(half_h * k)))
            irect = self.pg.Rect(cx - iw, cy - ih, iw * 2, ih * 2)
            self.pg.draw.rect(surf, accent if k > 0.5 else (255, 255, 255), irect, 1)

        # Diagonal corner perspective rays
        self.pg.draw.line(surf, primary, (0, 0), rect.topleft, 1)
        self.pg.draw.line(surf, primary, (NATIVE_W - 1, 0), rect.topright, 1)
        self.pg.draw.line(surf, primary, (0, NATIVE_H - 1), rect.bottomleft, 1)
        self.pg.draw.line(surf, primary, (NATIVE_W - 1, NATIVE_H - 1), rect.bottomright, 1)

    def _render_mandala_emblem(self, target_surf, angle: float, bass: float, trans_idx: int) -> None:
        """Render a vibrant rotating low-res geometric demoscene mandala emblem onto target_surf."""
        bg_c = (12, 8, 34) if trans_idx == 0 else (8, 22, 34)
        target_surf.fill(bg_c)
        cx = NATIVE_W * 0.5
        cy = NATIVE_H * 0.5

        # Concentric glowing checkerboard/radial rings + rotating octagram petals
        n_petals = 8
        for ring_i, base_r in enumerate((106.0, 78.0, 52.0, 26.0)):
            rad = base_r + bass * (10.0 - ring_i * 1.8)
            col = VGA_BRIGHT_COLORS[(ring_i + trans_idx * 2) % len(VGA_BRIGHT_COLORS)]
            pts = []
            for p_i in range(n_petals * 2):
                r_p = rad if (p_i % 2 == 0) else rad * 0.62
                ang_p = angle * (1.0 if ring_i % 2 == 0 else -1.35) + p_i * (math.pi / float(n_petals))
                pts.append((int(round(cx + math.cos(ang_p) * r_p)), int(round(cy + math.sin(ang_p) * r_p))))
            self.pg.draw.polygon(target_surf, col, pts, 0 if ring_i % 2 == 0 else 2)
            self.pg.draw.polygon(target_surf, (255, 255, 255), pts, 1)

        # Crisp radial symmetry spokes & corner framing chevrons
        spoke_col = VGA_BRIGHT_COLORS[(trans_idx + 4) % len(VGA_BRIGHT_COLORS)]
        for k in range(12):
            ang_k = angle * 0.6 + k * (math.pi / 6.0)
            x1 = int(round(cx + math.cos(ang_k) * 145.0))
            y1 = int(round(cy + math.sin(ang_k) * 145.0))
            self.pg.draw.line(target_surf, spoke_col, (int(cx), int(cy)), (x1, y1), 1)
        self.pg.draw.circle(target_surf, (255, 255, 255), (int(cx), int(cy)), int(round(10 + 5 * bass)), 2)

    def _draw_spiral_peel(self, surf, frame_idx: int, progress: float, trans_idx: int) -> None:
        """Rotating mandala emblem unwinds into a spiral & peels tile-by-tile off screen to empty black."""
        u = float(np.clip(progress, 0.0, 1.0))
        surf.fill((0, 0, 0))

        # Final tail [0.89..1.0]: guaranteed pure empty black after every tile has peeled away
        if u >= 0.89:
            return

        bass = float(self.audio.bass_rms[frame_idx])
        drums = float(self.audio.drums_transient[frame_idx])
        t_sec = frame_idx / float(max(1, self.audio.fps))
        rot_angle = t_sec * (1.8 + 0.6 * bass) + drums * 0.15

        self._render_mandala_emblem(self.emblem_surf, rot_angle, bass, trans_idx)

        tile_w = NATIVE_W // self._spiral_cols  # 16 px
        tile_h = NATIVE_H // self._spiral_rows  # 16 px

        # Hold rotating mandala intact for [0..0.18), then peel tile-by-tile in spiral order [0.18..0.89)
        if u < 0.18:
            surf.blit(self.emblem_surf, (0, 0))
            return

        peel_u = (u - 0.18) / (0.89 - 0.18)  # [0..1)
        tile_flight = 0.24

        for col, row, rad_ang, order_u in self._spiral_tiles:
            start_u = order_u * (1.0 - tile_flight)
            src_rect = self.pg.Rect(col * tile_w, row * tile_h, tile_w, tile_h)
            if peel_u < start_u:
                # Tile still locked on emblem canvas
                surf.blit(self.emblem_surf, src_rect.topleft, src_rect)
            else:
                local_t = (peel_u - start_u) / tile_flight
                if local_t >= 1.0:
                    continue  # Tile completely peeled off screen
                # Tangential spiral fling vector accelerating off-screen
                spiral_dir = rad_ang + local_t * 2.1
                dist = (local_t * local_t) * 240.0
                dx = math.cos(spiral_dir) * dist
                dy = math.sin(spiral_dir) * dist
                dst_x = int(round(col * tile_w + dx))
                dst_y = int(round(row * tile_h + dy))
                if -tile_w < dst_x < NATIVE_W and -tile_h < dst_y < NATIVE_H:
                    surf.blit(self.emblem_surf, (dst_x, dst_y), src_rect)

    def _draw_scanline_wipe(self, surf, frame_idx: int, progress: float, sec_idx: int) -> None:
        """Crisp horizontal scanline wipe transitioning cleanly from black back into the starfield."""
        u = float(np.clip(progress, 0.0, 1.0))
        surf.fill((0, 0, 0))
        self._draw_starfield_and_barrier(self.aux_canvas, frame_idx, sec_idx)

        # Interlaced alternating-direction horizontal scanline strips sweeping across 320px
        strip_h = 4
        reveal_w = int(round(u * NATIVE_W))
        for y in range(0, NATIVE_H, strip_h):
            if (y // strip_h) % 2 == 0:
                rect = self.pg.Rect(0, y, reveal_w, strip_h)
            else:
                rect = self.pg.Rect(NATIVE_W - reveal_w, y, reveal_w, strip_h)
            if rect.width > 0:
                surf.blit(self.aux_canvas, rect.topleft, rect)
                edge_x = rect.right - 1 if (y // strip_h) % 2 == 0 else rect.left
                surf.fill((90, 250, 255), (max(0, min(NATIVE_W - 1, edge_x)), y, 1, strip_h))

    def _draw_copper_wave(self, surf, frame_idx: int, progress: float, trans_idx: int) -> None:
        """Classic late-90s VGA Copper-Bar Raster Wave + undulating perspective wave grid."""
        del progress
        bass = float(self.audio.bass_rms[frame_idx])
        air = float(self.audio.high_air[frame_idx])
        beat_1x = float(self.audio.beat_phase_1x[frame_idx])
        beat_2x = float(self.audio.beat_phase_2x[frame_idx])
        t_sec = frame_idx / float(max(1, self.audio.fps))

        surf.fill((6, 4, 16))

        # 1) Undulating perspective copper wave grid in lower/mid half
        horizon_y = 112 + int(round(8.0 * math.sin(t_sec * 1.6)))
        grid_col = (34, 118, 206) if trans_idx == 1 else (196, 48, 178)
        for row_i in range(1, 13):
            depth = row_i / 12.0
            y_base = horizon_y + int(round((depth * depth) * (NATIVE_H - horizon_y)))
            wave_amp = (3.0 + 7.5 * bass) * depth
            pts = []
            for x in range(0, NATIVE_W + 16, 16):
                wy = y_base + int(round(math.sin(x * 0.045 + t_sec * 5.2 + row_i * 0.5) * wave_amp))
                pts.append((x, max(0, min(NATIVE_H - 1, wy))))
            self.pg.draw.lines(surf, grid_col, False, pts, 1)

        # Perspective longitudinal rays scrolling horizontally
        ray_shift = (t_sec * 64.0) % 32.0
        for rx in range(-160, NATIVE_W + 192, 32):
            bx = int(round(rx - ray_shift))
            top_x = int(round(NATIVE_W * 0.5 + (bx - NATIVE_W * 0.5) * 0.14))
            self.pg.draw.line(surf, (24, 68, 132), (top_x, horizon_y), (bx, NATIVE_H - 1), 1)

        # 2) Pulsing horizontal VGA Raster / Copper Bars with metallic specular highlights
        bar_palettes = (
            (36, 244, 255),
            (255, 58, 212),
            (255, 232, 64),
            (72, 255, 118),
            (178, 92, 255),
            (255, 126, 44),
        )
        shimmer = 0.78 + 0.22 * math.sin(beat_2x * 2.0 * math.pi)
        amp_y = 46.0 + 18.0 * bass + 8.0 * math.sin(beat_1x * 2.0 * math.pi)
        for b_i, base_col in enumerate(bar_palettes):
            center_y = int(
                round(
                    108.0
                    + math.sin(t_sec * 3.2 + b_i * 0.68) * amp_y
                    + math.cos(t_sec * 1.9 + b_i * 1.1) * 14.0
                )
            )
            bar_h = int(round(14 + 5 * bass + 3 * air))
            half_h = max(3, bar_h // 2)
            for dy in range(-half_h, half_h + 1):
                py = center_y + dy
                if 0 <= py < NATIVE_H:
                    prof = max(0.0, 1.0 - abs(dy) / float(half_h + 0.5))
                    spec = (prof ** 3.0) * 0.65 * shimmer
                    r_c = min(255, int(round(base_col[0] * prof + 255 * spec)))
                    g_c = min(255, int(round(base_col[1] * prof + 255 * spec)))
                    b_c = min(255, int(round(base_col[2] * prof + 255 * spec)))
                    surf.fill((r_c, g_c, b_c), (0, py, NATIVE_W, 1))

        # 3) Classic scrolling cracktro ticker strip along bottom
        surf.fill((10, 12, 28), (0, NATIVE_H - 18, NATIVE_W, 18))
        self.pg.draw.line(surf, (64, 240, 255), (0, NATIVE_H - 18), (NATIVE_W, NATIVE_H - 18), 1)
        ticker = "KEYGEN HORIZON // OPL3 FM + 50HZ 0XY ARP + 11025HZ ORCH STABS // 152 BPM F# DORIAN   "
        tick_w = len(ticker) * 6
        scroll_px = int(t_sec * 72.0) % max(1, tick_w)
        draw_pixel_text(surf, ticker, -scroll_px, NATIVE_H - 13, (255, 244, 96), scale=1)
        draw_pixel_text(surf, ticker, tick_w - scroll_px, NATIVE_H - 13, (255, 244, 96), scale=1)

    def _draw_pixel_dissolve(
        self,
        surf,
        frame_idx: int,
        progress: float,
        trans_idx: int,
        sec_idx: int,
    ) -> None:
        """Deterministic 8x8 pixel-block dissolve from Copper-Bar Raster Wave back into Starfield."""
        u = float(np.clip(progress, 0.0, 1.0))
        self._draw_copper_wave(surf, frame_idx, 1.0, trans_idx)
        self._draw_starfield_and_barrier(self.aux_canvas, frame_idx, sec_idx)

        block_sz = 8
        rows, cols = self._dissolve_grid.shape
        for r in range(rows):
            py = r * block_sz
            for c in range(cols):
                if float(self._dissolve_grid[r, c]) <= u:
                    rect = self.pg.Rect(c * block_sz, py, block_sz, block_sz)
                    surf.blit(self.aux_canvas, rect.topleft, rect)

    def render_native_frame(self, frame_idx: int):
        """Render frame_idx onto the crisp native 320x240 pixel Surface."""
        f = max(0, min(self.audio.total_frames - 1, int(frame_idx)))
        t_sec = f / float(max(1, self.audio.fps))
        phase = scene_phase_at(t_sec, self.audio.transition_secs)

        if phase.mode == "square_takeover":
            self._draw_square_takeover(self.canvas, f, phase.progress, phase.transition_idx)
        elif phase.mode == "spiral_peel":
            self._draw_spiral_peel(self.canvas, f, phase.progress, phase.transition_idx)
        elif phase.mode == "scanline_wipe":
            self._draw_scanline_wipe(self.canvas, f, phase.progress, phase.section_idx)
        elif phase.mode == "copper_wave":
            self._draw_copper_wave(self.canvas, f, phase.progress, phase.transition_idx)
        elif phase.mode == "pixel_dissolve":
            self._draw_pixel_dissolve(
                self.canvas, f, phase.progress, phase.transition_idx, phase.section_idx
            )
        else:
            self._draw_starfield_and_barrier(self.canvas, f, phase.section_idx)

        return self.canvas

    def render_frame(self, frame_idx: int):
        """Render native 320x240 frame and nearest-neighbor scale cleanly to (out_w, out_h)."""
        native = self.render_native_frame(frame_idx)
        if self.out_w == NATIVE_W and self.out_h == NATIVE_H:
            return native
        self.pg.transform.scale(native, (self.out_w, self.out_h), self.output_surf)
        return self.output_surf


# ---------------------------------------------------------------------------
# Pipeline Loader, Live Preview (--visualize) & Offline MP4 Export (--export-video)
# ---------------------------------------------------------------------------


def _load_keygen_pipeline(
    pygame_mod,
    track_name: str = "keygen_horizon",
    out_width: int = PREVIEW_W,
    out_height: int = PREVIEW_H,
    fps: int = PREVIEW_FPS,
) -> tuple[KeygenHorizonRenderer, np.ndarray, int, Path]:
    """Load master.ogg, optional stems, arrangement_map.json & initialize cracktro renderer."""
    audio_path = track_master_ogg(track_name)
    map_path = track_map_path(track_name)
    if not audio_path.exists() or not map_path.exists():
        raise FileNotFoundError(
            f"Missing {audio_path} or {map_path}; render first with: "
            f"python3 main.py --track {track_name} --render --stems"
        )
    with map_path.open(encoding="utf-8") as fh:
        amap = json.load(fh)

    stereo, mono, sr = load_audio_stereo_and_mono(audio_path, sample_rate=SAMPLE_RATE)
    stems = _load_optional_keygen_stems(track_name)
    adata = extract_keygen_audio_data(
        mono,
        sr,
        amap,
        fps=fps,
        bass_mono=stems.get("bass"),
        drums_mono=stems.get("drums_tracker"),
        lead_mono=stems.get("lead_opl_fm"),
        orch_mono=stems.get("orch_stab_hits"),
        arp_mono=stems.get("counter_chip_arp"),
    )
    sim = simulate_keygen_world(adata, amap)
    renderer = KeygenHorizonRenderer(
        pygame_mod, adata, sim, out_width=out_width, out_height=out_height
    )
    return renderer, stereo, sr, audio_path


def run_visualizer(track_name: str = "keygen_horizon") -> int:
    """Launch 960x720 (3x nearest-neighbor from 320x240) live late-90s cracktro visualizer."""
    # pylint: disable=import-outside-toplevel,no-member
    import pygame

    from player import Deck

    try:
        pygame.mixer.pre_init(SAMPLE_RATE, -16, 2, 1024)
        pygame.init()
        renderer, stereo, sr, _ = _load_keygen_pipeline(
            pygame,
            track_name=track_name,
            out_width=PREVIEW_W,
            out_height=PREVIEW_H,
            fps=PREVIEW_FPS,
        )
    except FileNotFoundError as exc:
        print(exc)
        return 1

    screen = pygame.display.set_mode((PREVIEW_W, PREVIEW_H))
    pygame.display.set_caption("Keygen Horizon — Low-Res 90s Demoscene Cracktro Visualizer")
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
        frame_idx = min(
            renderer.audio.total_frames - 1,
            int((cur_sample / float(sr)) * PREVIEW_FPS),
        )

        frame_surf = renderer.render_frame(frame_idx)
        screen.blit(frame_surf, (0, 0))
        pygame.display.flip()
        clock.tick(PREVIEW_FPS)

    deck.pause()
    pygame.quit()
    return 0


def export_video(
    track_name: str = "keygen_horizon",
    output_path: Path | None = None,
    max_duration: float | None = None,
) -> int:
    """Deterministically export 1280x960 (4x from 320x240) @ 30 FPS MP4 via ffmpeg."""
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
        renderer, _, _, audio_path = _load_keygen_pipeline(
            pygame,
            track_name=track_name,
            out_width=EXPORT_W,
            out_height=EXPORT_H,
            fps=EXPORT_FPS,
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
        total_frames = min(total_frames, max(1, int(round(max_duration * EXPORT_FPS))))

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
        str(EXPORT_FPS),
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
        f"Exporting {mp4_path} ({NATIVE_W}x{NATIVE_H} -> {EXPORT_W}x{EXPORT_H} @ {EXPORT_FPS} FPS, "
        f"{total_frames} frames / {format_timestamp(total_frames / float(EXPORT_FPS))})..."
    )
    t_start = time.monotonic()

    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
        assert proc.stdin is not None
        try:
            for frame_idx in range(total_frames):
                surf = renderer.render_frame(frame_idx)
                proc.stdin.write(pygame.image.tobytes(surf, "RGB"))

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
        description="Low-Res 90s Demoscene Cracktro Visualizer & MP4 Exporter for Keygen Horizon."
    )
    parser.add_argument(
        "--track",
        default="keygen_horizon",
        help="Track name to visualize or export (default: keygen_horizon)",
    )
    parser.add_argument(
        "--export-video",
        action="store_true",
        help="Export 1280x960 @ 30 FPS MP4 via ffmpeg instead of live preview.",
    )
    parser.add_argument(
        "--duration",
        type=float,
        default=None,
        help="Optional duration cap in seconds for quick export tests.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint when running visualizer_keygen_horizon.py directly."""
    args = _parse_args(argv)
    if args.export_video:
        return export_video(track_name=args.track, max_duration=args.duration)
    return run_visualizer(track_name=args.track)


if __name__ == "__main__":
    sys.exit(main())
