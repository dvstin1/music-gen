#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright 2026 Dustin Massop
"""Dark flat-prop foundry visualizer for Smelting Atrium with articulated bots & chain hoist."""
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

# Display title for Smelting Atrium (`smelting_atrium`)
DISPLAY_TITLE: str = "Smelting Atrium"

# Native render, live preview, and MP4 export resolutions
NATIVE_W: int = 640
NATIVE_H: int = 480
PREVIEW_W: int = 960
PREVIEW_H: int = 720
EXPORT_W: int = 1280
EXPORT_H: int = 960
FPS: int = 30

# Canonical 4x4 ordered Bayer dithering threshold matrix normalized to ~[-0.5, +0.5]
BAYER_4X4: np.ndarray = (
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
)

# Zero-bass dimming windows (1-based inclusive bars): Intro, Breakdown I, Breakdown II, Late Outro
DEFAULT_BASS_DROPOUTS: tuple[tuple[int, int], ...] = (
    (1, 16),
    (45, 60),
    (97, 116),
    (149, 155),
)
DEFAULT_BREAKDOWN_WINDOWS: tuple[tuple[int, int], ...] = (
    (45, 60),
    (97, 116),
    (149, 155),
)

# Slow section-locked camera framing modes (zero fast pans)
CAMERA_BEAT_MODES: tuple[str, ...] = (
    "wide_hall",
    "furnace_closeup",
    "bot_task",
    "workpiece_anvil",
    "chain_hoist",
    "guitar_solo",
    "passby",
)


@dataclass(frozen=True)
class CameraBeat:  # pylint: disable=too-many-instance-attributes
    """Section-locked static/slow camera framing beat over 1-based inclusive bars."""

    start_bar: int
    end_bar: int
    mode: str          # one of CAMERA_BEAT_MODES
    zoom: float        # 1.0 = full wide hall, >1.0 = tighter focal crop
    focus_x: float     # normalized world X [0..1]
    focus_y: float     # normalized world Y [0..1]
    side: int = 0      # -1 left, +1 right, 0 centered
    label: str = ""


# Slow, deliberate camera beats locked to Smelting Atrium's 8 sections & 8-bar sub-phases
CAMERA_BEATS: tuple[CameraBeat, ...] = (
    # Section 1: Atrium Awakening (Bars 1-16)
    CameraBeat(1, 8, "wide_hall", 1.00, 0.50, 0.52, 0, "WIDE HALL"),
    CameraBeat(9, 16, "furnace_closeup", 1.66, 0.50, 0.52, 0, "FURNACE CRUCIBLE"),
    # Section 2: Cobalt Lattice — Drive I (Bars 17-44)
    CameraBeat(17, 23, "wide_hall", 1.02, 0.50, 0.51, 0, "WIDE HALL 1A"),
    CameraBeat(24, 27, "chain_hoist", 1.56, 0.34, 0.38, -1, "CHAIN HOIST LIFT"),
    CameraBeat(28, 31, "bot_task", 1.58, 0.24, 0.63, -1, "SMITH BOT RIG"),
    CameraBeat(32, 35, "workpiece_anvil", 2.02, 0.32, 0.68, -1, "ANVIL WORKPIECE"),
    CameraBeat(36, 44, "furnace_closeup", 1.72, 0.50, 0.52, 0, "MOLTEN POUR 1C"),
    # Section 3: Breakdown I — Zero Bass Dimmed (Bars 45-60)
    CameraBeat(45, 52, "passby", 1.14, 0.50, 0.54, 1, "DIMMED PASS-BY I"),
    CameraBeat(53, 60, "bot_task", 1.54, 0.74, 0.63, 1, "TENDER BOT REST"),
    # Section 4: Turbine Surge — Drop II (Bars 61-96)
    CameraBeat(61, 68, "wide_hall", 1.02, 0.50, 0.51, 0, "WIDE HALL 2A"),
    CameraBeat(69, 72, "chain_hoist", 1.54, 0.38, 0.38, -1, "BILLET TRANSFER"),
    CameraBeat(73, 76, "workpiece_anvil", 2.05, 0.32, 0.68, -1, "HAMMER STRIKE"),
    CameraBeat(77, 80, "bot_task", 1.56, 0.72, 0.63, 1, "TROUGH SKIMMER"),
    CameraBeat(81, 88, "furnace_closeup", 1.76, 0.50, 0.52, 0, "CRUCIBLE SURGE 2C"),
    CameraBeat(89, 96, "wide_hall", 1.04, 0.50, 0.51, 0, "WIDE HALL 2D"),
    # Section 5: Breakdown II — Zero Bass Dimmed + Guitar Solo (Bars 97-116)
    CameraBeat(97, 104, "passby", 1.16, 0.50, 0.54, -1, "DIMMED PASS-BY II"),
    CameraBeat(105, 112, "guitar_solo", 1.94, 0.45, 0.53, 0, "GUITAR SOLO // HEAT SHIMMER"),
    CameraBeat(113, 116, "furnace_closeup", 1.64, 0.50, 0.52, 0, "RE-IGNITION"),
    # Section 6: Iron Atrium Climax (Bars 117-144)
    CameraBeat(117, 124, "wide_hall", 1.03, 0.50, 0.51, 0, "CLIMAX HALL 3A"),
    CameraBeat(125, 128, "chain_hoist", 1.58, 0.37, 0.39, -1, "CLIMAX HOIST CHARGE"),
    CameraBeat(129, 136, "furnace_closeup", 1.80, 0.50, 0.51, 0, "WHITE-HEAT POUR"),
    CameraBeat(137, 144, "bot_task", 1.54, 0.25, 0.63, -1, "SMITH BOT TAPER"),
    # Section 7-8: Guitar Coda & Late Outro (Bars 145-155)
    CameraBeat(145, 148, "wide_hall", 1.00, 0.50, 0.52, 0, "FINAL ECHO"),
    CameraBeat(149, 155, "passby", 1.14, 0.50, 0.55, 1, "COOLING COALS"),
)


def camera_beat_for_bar(bar_float: float) -> tuple[CameraBeat, float]:
    """Return ``(beat, progress_0_to_1)`` for 1-based floating-point bar index."""
    b = max(1.0, float(bar_float))
    for beat in CAMERA_BEATS:
        b_start = float(beat.start_bar)
        b_end = float(beat.end_bar) + 1.0
        if b_start <= b < b_end:
            prog = (b - b_start) / max(1e-6, b_end - b_start)
            return beat, float(np.clip(prog, 0.0, 1.0))
    return CAMERA_BEATS[-1], 1.0


def build_bayer_dither_map(height: int, width: int, strength: float = 6.0) -> np.ndarray:
    """Build a zero-mean 4x4 ordered Bayer dithering offset map tiled to ``(height, width)``."""
    h = max(1, int(height))
    w = max(1, int(width))
    tiled = np.tile(BAYER_4X4, (h // 4 + 1, w // 4 + 1))[:h, :w]
    return (tiled * np.float32(strength)).astype(np.float32)


def apply_bayer_dither_rgb(
    rgb_u8: np.ndarray,
    bayer_map: np.ndarray,
    *,
    levels: int = 28,
) -> np.ndarray:
    """Apply ordered 4x4 Bayer quantization dithering to an ``(H, W, 3)`` RGB array."""
    step = 255.0 / float(max(4, int(levels) - 1))
    dithered = rgb_u8.astype(np.float32) + bayer_map[:, :, np.newaxis]
    quant = np.round(dithered / step) * step
    return np.clip(quant, 0.0, 255.0).astype(np.uint8)


# ---------------------------------------------------------------------------
# 1. Multi-Rate (1x/2x) Audio Feature Extraction & Breakdown Dimming
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class AtriumSectionSpan:
    """Named section span parsed from arrangement_map.json."""

    index: int
    name: str
    start_bar: int
    end_bar: int
    start_sec: float
    end_sec: float
    mode: str = "phrygian"


@dataclass
class SmeltingAtriumAudioData:  # pylint: disable=too-many-instance-attributes
    """Precomputed 30 FPS multi-rate (1x/2x) audio & stem telemetry for Smelting Atrium."""

    duration_sec: float
    total_frames: int
    fps: int
    bpm: float
    total_bars: int
    beat_1x: np.ndarray
    beat_2x: np.ndarray
    bar_float: np.ndarray
    bass_rms: np.ndarray          # (F,) 1x bass_synth RMS (0.0 in breakdowns & late outro)
    drums_rms: np.ndarray         # (F,) 1x kick/industrial body drive
    drums_flux: np.ndarray        # (F,) 2x drum transient flux
    clarinet_rms: np.ndarray      # (F,) chalumeau clarinet/oboe/cello envelope
    guitar_rms: np.ndarray        # (F,) dry guitar interlude/solo envelope
    harp_rms: np.ndarray          # (F,) harp pluck envelope
    pads_rms: np.ndarray          # (F,) wide atrium pad envelope
    high_flux: np.ndarray         # (F,) 2x transient spark excitation
    sections: tuple[AtriumSectionSpan, ...] = ()
    bass_dropouts: tuple[tuple[int, int], ...] = DEFAULT_BASS_DROPOUTS
    breakdown_windows: tuple[tuple[int, int], ...] = DEFAULT_BREAKDOWN_WINDOWS
    loaded_stems: tuple[str, ...] = ()


def _smooth_ema(arr: np.ndarray, alpha: float) -> np.ndarray:
    """Exponential moving average for weighted industrial foundry motion."""
    if arr.size == 0:
        return arr.astype(np.float32)
    out = np.empty_like(arr, dtype=np.float32)
    a = float(np.clip(alpha, 0.02, 1.0))
    cur = float(arr[0])
    out[0] = cur
    for i in range(1, arr.shape[0]):
        cur = a * float(arr[i]) + (1.0 - a) * cur
        out[i] = cur
    return out


def _stem_env(
    mono: np.ndarray | None,
    total_frames: int,
    hop: int,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Compute normalized (rms, positive_transient_flux) envelopes for an optional stem."""
    if mono is None or mono.shape[0] == 0:
        return None
    raw = np.zeros(total_frames, dtype=np.float32)
    flux = np.zeros(total_frames, dtype=np.float32)
    n_s = mono.shape[0]
    prev = 0.0
    for f_i in range(total_frames):
        s0 = f_i * hop
        s1 = min(n_s, s0 + hop)
        if s1 > s0:
            seg = mono[s0:s1]
            v = float(np.sqrt(np.mean(seg * seg)))
            raw[f_i] = v
            flux[f_i] = max(0.0, v - prev * 0.68)
            prev = v
    p_rms = float(np.percentile(raw, 97.0)) if raw.size else 1.0
    p_flux = float(np.percentile(flux, 98.0)) if flux.size else 1.0
    if p_rms < 1e-6:
        return np.zeros(total_frames, dtype=np.float32), np.zeros(total_frames, dtype=np.float32)
    return (
        np.clip(raw / p_rms, 0.0, 1.0).astype(np.float32),
        np.clip(flux / max(1e-6, p_flux), 0.0, 1.0).astype(np.float32),
    )


def _parse_sections(amap: dict, duration_sec: float) -> tuple[AtriumSectionSpan, ...]:
    raw_secs = amap.get("sections", [])
    if not raw_secs:
        return (
            AtriumSectionSpan(0, DISPLAY_TITLE, 1, 155, 0.0, duration_sec, "phrygian"),
        )
    spans: list[AtriumSectionSpan] = []
    for idx, sec in enumerate(raw_secs):
        spans.append(
            AtriumSectionSpan(
                index=idx,
                name=str(sec.get("name", f"Section {idx + 1}")),
                start_bar=int(sec.get("start_bar", 1)),
                end_bar=int(sec.get("end_bar", 155)),
                start_sec=float(sec.get("start_sec", 0.0)),
                end_sec=float(sec.get("end_sec", duration_sec)),
                mode=str(sec.get("mode", "phrygian")),
            )
        )
    return tuple(spans)


def extract_smelting_audio_data(  # pylint: disable=too-many-arguments,too-many-locals,too-many-statements,too-many-branches
    master_mono: np.ndarray,
    sr: int,
    amap: dict,
    *,
    fps: int = FPS,
    bass_mono: np.ndarray | None = None,
    drums_mono: np.ndarray | None = None,
    clarinet_mono: np.ndarray | None = None,
    guitar_mono: np.ndarray | None = None,
    harp_mono: np.ndarray | None = None,
    pads_mono: np.ndarray | None = None,
) -> SmeltingAtriumAudioData:
    """Compute deterministic 1x/2x foundry telemetry envelopes & breakdown windows."""
    v_fps = max(1, int(fps))
    duration_sec = master_mono.shape[0] / float(max(1, sr))
    total_frames = max(1, int(round(duration_sec * float(v_fps))))
    hop = max(1, int(round(sr / float(v_fps))))
    bpm = float(amap.get("bpm", 124.0))
    total_bars = int(amap.get("total_bars", 155))

    t_arr = np.arange(total_frames, dtype=np.float32) / float(v_fps)
    beat_1x = (t_arr * (bpm / 60.0)).astype(np.float32)
    beat_2x = (beat_1x * 2.0).astype(np.float32)
    bar_float = (1.0 + beat_1x * 0.25).astype(np.float32)

    raw_bd = amap.get("bass_dropouts")
    bass_dropouts = (
        tuple((int(d["start_bar"]), int(d["end_bar"])) for d in raw_bd)
        if raw_bd
        else DEFAULT_BASS_DROPOUTS
    )
    breakdown_windows = tuple(
        (b0, b1) for b0, b1 in bass_dropouts if b0 >= 40
    ) or DEFAULT_BREAKDOWN_WINDOWS

    # Master spectral fallback bands (<140 Hz low, 140-2200 Hz mid, >2200 Hz high)
    win_n = 1024
    hann = np.hanning(win_n).astype(np.float32)
    freqs = np.fft.rfftfreq(win_n, d=1.0 / float(max(1, sr)))
    m_lo = freqs <= 140.0
    m_mid = (freqs > 140.0) & (freqs <= 2200.0)
    m_hi = freqs > 2200.0

    raw_lo = np.zeros(total_frames, dtype=np.float32)
    raw_mid = np.zeros(total_frames, dtype=np.float32)
    raw_hi = np.zeros(total_frames, dtype=np.float32)
    raw_hi_flux = np.zeros(total_frames, dtype=np.float32)
    prev_hi = 0.0
    n_samples = master_mono.shape[0]
    for f_i in range(total_frames):
        s0 = f_i * hop
        s1 = min(n_samples, s0 + win_n)
        seg = master_mono[s0:s1]
        if seg.shape[0] < win_n:
            seg = np.pad(seg, (0, win_n - seg.shape[0]))
        mag = np.abs(np.fft.rfft(seg * hann))
        raw_lo[f_i] = float(np.sqrt(np.mean(mag[m_lo] ** 2))) if np.any(m_lo) else 0.0
        raw_mid[f_i] = float(np.sqrt(np.mean(mag[m_mid] ** 2))) if np.any(m_mid) else 0.0
        hi_v = float(np.sqrt(np.mean(mag[m_hi] ** 2))) if np.any(m_hi) else 0.0
        raw_hi[f_i] = hi_v
        raw_hi_flux[f_i] = max(0.0, hi_v - prev_hi * 0.70)
        prev_hi = hi_v

    def _norm(arr: np.ndarray, pct: float = 97.0) -> np.ndarray:
        ref = float(np.percentile(arr, pct)) if arr.size else 1.0
        return np.clip(arr / max(1e-6, ref), 0.0, 1.0).astype(np.float32)

    loaded: list[str] = []
    e_bass = _stem_env(bass_mono, total_frames, hop)
    e_drums = _stem_env(drums_mono, total_frames, hop)
    e_clar = _stem_env(clarinet_mono, total_frames, hop)
    e_guit = _stem_env(guitar_mono, total_frames, hop)
    e_harp = _stem_env(harp_mono, total_frames, hop)
    e_pads = _stem_env(pads_mono, total_frames, hop)

    if e_bass is not None:
        loaded.append("bass_synth")
        bass_rms = _smooth_ema(e_bass[0], alpha=0.18)
    else:
        bass_rms = _smooth_ema(_norm(raw_lo), alpha=0.18)

    for f_i in range(total_frames):
        b_cur = float(bar_float[f_i])
        if any(b0 <= b_cur < (b1 + 1.0) for b0, b1 in bass_dropouts):
            bass_rms[f_i] *= np.float32(0.05)

    if e_drums is not None:
        loaded.append("drums_ind")
        drums_rms = _smooth_ema(e_drums[0], alpha=0.22)
        drums_flux = _smooth_ema(e_drums[1], alpha=0.38)
    else:
        drums_rms = _smooth_ema(_norm(raw_lo) * 0.6 + _norm(raw_hi) * 0.4, alpha=0.22)
        drums_flux = _smooth_ema(_norm(raw_hi_flux, 98.0), alpha=0.38)

    if e_clar is not None:
        loaded.append("clarinet_lead")
        clarinet_rms = _smooth_ema(e_clar[0], alpha=0.18)
    else:
        clarinet_rms = _smooth_ema(_norm(raw_mid), alpha=0.18)

    if e_guit is not None:
        loaded.append("guitar_interlude")
        guitar_rms = _smooth_ema(e_guit[0], alpha=0.24)
    else:
        guitar_rms = _smooth_ema(_norm(raw_mid) * 0.4, alpha=0.24)

    if e_harp is not None:
        loaded.append("harp_plucks")
        harp_rms = _smooth_ema(e_harp[0], alpha=0.22)
    else:
        harp_rms = _smooth_ema(_norm(raw_hi), alpha=0.22)

    if e_pads is not None:
        loaded.append("atrium_pads")
        pads_rms = _smooth_ema(e_pads[0], alpha=0.14)
    else:
        pads_rms = _smooth_ema(_norm(raw_mid), alpha=0.14)

    high_flux = _smooth_ema(
        np.maximum(drums_flux * 0.78, _norm(raw_hi_flux, 98.0) * 0.90), alpha=0.38
    )

    return SmeltingAtriumAudioData(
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
        clarinet_rms=clarinet_rms,
        guitar_rms=guitar_rms,
        harp_rms=harp_rms,
        pads_rms=pads_rms,
        high_flux=high_flux,
        sections=_parse_sections(amap, duration_sec),
        bass_dropouts=bass_dropouts,
        breakdown_windows=breakdown_windows,
        loaded_stems=tuple(loaded),
    )


# ---------------------------------------------------------------------------
# 2. Articulated 2D Kinematics, Overhead Chain Hoist & Flat-Prop Silhouettes
# ---------------------------------------------------------------------------


def _smoothstep(u: float) -> float:
    x = float(np.clip(u, 0.0, 1.0))
    return x * x * (3.0 - 2.0 * x)


def solve_two_bone_ik(  # pylint: disable=too-many-arguments,too-many-positional-arguments,too-many-locals
    shoulder: tuple[float, float],
    target: tuple[float, float],
    len_upper: float,
    len_fore: float,
    bend_sign: float = -1.0,
) -> tuple[tuple[float, float], tuple[float, float]]:
    """Analytical 2-bone 2D IK returning ``(elbow_xy, wrist_xy)`` reaching ``target``."""
    sx, sy = float(shoulder[0]), float(shoulder[1])
    tx, ty = float(target[0]), float(target[1])
    dx, dy = tx - sx, ty - sy
    dist = math.hypot(dx, dy)
    l1, l2 = max(4.0, float(len_upper)), max(4.0, float(len_fore))
    max_r = (l1 + l2) * 0.985
    min_r = abs(l1 - l2) + 2.0
    d_clamped = float(np.clip(dist, min_r, max_r))

    base_ang = math.atan2(dy, dx) if dist > 1e-5 else 0.0
    cos_num = l1 * l1 + d_clamped * d_clamped - l2 * l2
    cos_a = float(np.clip(cos_num / (2.0 * l1 * d_clamped), -1.0, 1.0))
    ang_shoulder = base_ang + float(bend_sign) * math.acos(cos_a)

    ex = sx + math.cos(ang_shoulder) * l1
    ey = sy + math.sin(ang_shoulder) * l1
    wx = sx + math.cos(base_ang) * d_clamped
    wy = sy + math.sin(base_ang) * d_clamped
    return (ex, ey), (wx, wy)


# Exact cycle release phases & persistent drop-off queue limits (zero vanishing payloads)
HOIST_CYCLE_BARS: float = 8.0
HOIST_CYCLE_PHASE_OFFSET: float = 0.34
HOIST_RELEASE_U: float = 0.792
MAX_HOIST_DROPOFF_QUEUE: int = 3
HOIST_DROPOFF_LIFETIME_BARS: float = 24.0
TROLLEY_WHEEL_RADIUS_PX: float = 6.0
TROLLEY_HAND_CHAIN_RATIO: float = 2.5
HOIST_HAND_CHAIN_RATIO: float = 1.6
HOIST_BILLET_W: int = 34
HOIST_BILLET_H: int = 15

SMITH_CYCLE_BARS: float = 16.0
SMITH_RELEASE_U: float = 0.68
MAX_RACK_DROPOFF_QUEUE: int = 4
RACK_DROPOFF_LIFETIME_BARS: float = 52.0


def _smoothstep_deriv(u: float) -> float:
    """Exact derivative of ``_smoothstep(u)`` on ``[0, 1]``."""
    x = float(np.clip(u, 0.0, 1.0))
    return 6.0 * x * (1.0 - x)


def hoist_cycle_index_for_bar(bar_f: float) -> int:
    """Return deterministic integer hoist cycle index for 1-based floating-point bar."""
    return int(math.floor(((float(bar_f) - 1.0) / HOIST_CYCLE_BARS) + HOIST_CYCLE_PHASE_OFFSET))


def hoist_slot_offsets(mouth_w: int) -> tuple[tuple[int, int], ...]:
    """Return canonical hearth-apron drop-off slot ``(dx, dy)`` offsets for hoist cycles."""
    return (
        (-int(mouth_w * 0.30), 0),
        (-int(mouth_w * 0.12), -2),
        (int(mouth_w * 0.24), 0),
    )


@dataclass(frozen=True)
class DroppedIngot:  # pylint: disable=too-many-instance-attributes
    """Persistent unlatched/dropped billet on the hearth apron or anvil output rack."""

    queue_id: str         # "hoist_hearth" | "smith_rack"
    cycle_index: int      # integer production cycle that released this billet
    slot_index: int       # deterministic capped-queue slot index
    age_bars: float       # bars elapsed since unlatch / set-down
    drop_progress: float  # 0.0 = released from jaws/tongs, 1.0 = settled on surface
    heat_glow: float      # 0.0..1.0 gradual thermal cooling radiance
    alpha: float          # 0.0..1.0 smooth end-of-life fade-out


@dataclass(frozen=True)
class PassbyCarrierTelemetry:
    """Per-frame telemetry for the articulated foreground pass-by carrier rig."""

    active: bool
    facing: int
    center_x: float
    billet_xy: tuple[float, float]
    furnace_rim_side: int


def compute_dropoff_queues(  # pylint: disable=too-many-locals
    bar_f: float,
    breakdown_windows: tuple[tuple[int, int], ...] = DEFAULT_BREAKDOWN_WINDOWS,
) -> tuple[tuple[DroppedIngot, ...], tuple[DroppedIngot, ...]]:
    """Deterministically compute persistent capped drop-off queues for hoist & smith handoffs."""
    cur_bar = float(bar_f)

    def _in_bd(b_val: float) -> bool:
        return any(float(b0) <= b_val < float(b1 + 1) for b0, b1 in breakdown_windows)

    # 1) Overhead hoist hearth drop-off queue (unlatches at u = HOIST_RELEASE_U every 8 bars)
    hoist_items: list[DroppedIngot] = []
    max_h_k = int(math.floor(((cur_bar - 1.0) / HOIST_CYCLE_BARS) + HOIST_CYCLE_PHASE_OFFSET))
    for k in range(max(0, max_h_k - 8), max_h_k + 1):
        bar_rel = 1.0 + (float(k) + HOIST_RELEASE_U - HOIST_CYCLE_PHASE_OFFSET) * HOIST_CYCLE_BARS
        if bar_rel < 1.0 or bar_rel > cur_bar or _in_bd(bar_rel):
            continue
        age = cur_bar - bar_rel
        if age >= HOIST_DROPOFF_LIFETIME_BARS:
            continue
        cool_u = float(np.clip(age / HOIST_DROPOFF_LIFETIME_BARS, 0.0, 1.0))
        alpha = 1.0 if cool_u < 0.74 else float(np.clip((1.0 - cool_u) / 0.26, 0.0, 1.0))
        hoist_items.append(
            DroppedIngot(
                queue_id="hoist_hearth",
                cycle_index=k,
                slot_index=k % MAX_HOIST_DROPOFF_QUEUE,
                age_bars=float(age),
                drop_progress=float(np.clip(age / 0.45, 0.0, 1.0)),
                heat_glow=float((1.0 - cool_u) ** 1.55),
                alpha=alpha,
            )
        )
    if len(hoist_items) > MAX_HOIST_DROPOFF_QUEUE:
        hoist_items = hoist_items[-MAX_HOIST_DROPOFF_QUEUE:]

    # 2) Left smith floor output rack queue (releases finished billet at u = SMITH_RELEASE_U)
    rack_items: list[DroppedIngot] = []
    max_s_k = int(math.floor((cur_bar - 1.0) / SMITH_CYCLE_BARS))
    for k in range(max(0, max_s_k - 6), max_s_k + 1):
        bar_rel = 1.0 + (float(k) + SMITH_RELEASE_U) * SMITH_CYCLE_BARS
        if bar_rel < 1.0 or bar_rel > cur_bar or _in_bd(bar_rel):
            continue
        age = cur_bar - bar_rel
        if age >= RACK_DROPOFF_LIFETIME_BARS:
            continue
        cool_u = float(np.clip(age / RACK_DROPOFF_LIFETIME_BARS, 0.0, 1.0))
        alpha = 1.0 if cool_u < 0.78 else float(np.clip((1.0 - cool_u) / 0.22, 0.0, 1.0))
        rack_items.append(
            DroppedIngot(
                queue_id="smith_rack",
                cycle_index=k,
                slot_index=k % MAX_RACK_DROPOFF_QUEUE,
                age_bars=float(age),
                drop_progress=float(np.clip(age / 0.25, 0.0, 1.0)),
                heat_glow=float(0.84 * ((1.0 - cool_u) ** 1.45)),
                alpha=alpha,
            )
        )
    if len(rack_items) > MAX_RACK_DROPOFF_QUEUE:
        rack_items = rack_items[-MAX_RACK_DROPOFF_QUEUE:]

    return tuple(hoist_items), tuple(rack_items)


@dataclass(frozen=True)
class HoistState:  # pylint: disable=too-many-instance-attributes
    """Deterministic roof-mounted chain-crane & unified payload state across an 8-bar cycle."""

    phase: str                  # "lower"|"latch"|"raise"|"translate"|"charge_lower"|"return"
    trolley_x: float            # unified world X of overhead gantry trolley on I-beam
    latch_y: float              # unified world Y of spreader/hook pivot
    latch_open: float           # 0.0 = clamped tight on billet, 1.0 = open jaws
    carrying_billet: bool       # True while billet is lifted/transported toward furnace
    billet_heat: float          # 0.0..1.0 furnace heating glow on carried billet
    sway_px: float              # damped lateral pendulum sway (0.0 at latch/release)
    charge_flare: float         # 0.0..1.0 furnace spark/glow surge on billet release
    chain_travel_px: float      # pulley-scaled (2x) load-chain scroll matching 2:1 kinematics
    furnace_proximity: float    # 0.0..1.0 proximity to furnace opening (scales brightness)
    cycle_index: int            # deterministic integer hoist cycle index
    target_slot_index: int      # deterministic drop-off slot index (0..MAX_HOIST_DROPOFF_QUEUE-1)
    hoist_mode: str             # "lowering" | "hold" | "raising"
    brake_locked: bool          # True when hoist ratchet/brake holds hook with zero vertical drift
    trolley_vx: float           # horizontal trolley velocity (px / bar) along overhead I-beam
    hoist_vy: float             # vertical hook velocity (px / bar; 0.0 when brake_locked)
    trolley_wheel_angle_rad: float  # geared trolley wheel rotation coupled to horizontal travel
    trolley_hand_chain_px: float    # trolley hand-chain loop scroll coupled to horizontal travel
    hoist_hand_chain_px: float      # hoist hand-chain loop scroll coupled to lift/lower travel
    load_chain_len_px: float        # live load-chain length from hoist block to hook
    slack_bag_fill: float           # 0.0..1.0 slack chain bag fill (inverse to load-chain length)
    hook_x: float                   # unified world X of hook/spreader center (trolley_x + sway_px)
    jaw_spread_px: float            # unified scissor jaw horizontal spread
    jaw_drop_px: float              # unified scissor jaw vertical drop from latch_y
    payload_x: float                # unified carried billet center X
    payload_y: float                # unified carried billet bottom-center Y
    release_x: float                # exact world X of payload at unlatch (u == HOIST_RELEASE_U)
    release_y: float                # exact world bottom-center Y of payload at unlatch


def furnace_proximity_at(  # pylint: disable=too-many-arguments,too-many-positional-arguments
    x_pos: float,
    y_pos: float,
    fx: float,
    fy: float,
    span_x: float,
    span_y: float,
) -> float:
    """Return smooth normalized ``[0.10, 1.0]`` radiance proximity to the furnace mouth."""
    dx = (float(x_pos) - float(fx)) / max(1.0, float(span_x))
    dy = (float(y_pos) - float(fy)) / max(1.0, float(span_y))
    dist_sq = dx * dx + dy * dy
    return float(np.clip(math.exp(-dist_sq * 2.2), 0.10, 1.0))


def compute_hoist_cycle(  # pylint: disable=too-many-arguments,too-many-positional-arguments,too-many-locals,too-many-statements,too-many-branches
    bar_f: float,
    beat_1x: float,
    x_load: float,
    x_furnace: float,
    y_rail: float,
    y_stack_top: float,
    y_travel: float,
    y_charge: float,
    *,
    in_breakdown: bool = False,
) -> HoistState:
    """Compute a unified 6-phase roof-mounted chain-crane state machine with 2:1 pulley math.

    Models horizontal geared-trolley travel along the overhead I-beam (wheel angle + trolley
    hand-chain loop coupled to horizontal velocity) and hoist raising, brake/ratchet holding
    (zero vertical drift), and lowering (live load-chain length, hoist hand-chain scroll, and
    slack chain bag fill inversely tracking live load-chain length). Carried payload and
    unlatch release coordinates are computed from a single source of truth.
    """
    cycle_bars = HOIST_CYCLE_BARS
    cyc_idx = hoist_cycle_index_for_bar(bar_f)
    slot_idx = cyc_idx % MAX_HOIST_DROPOFF_QUEUE

    if in_breakdown:
        u = 0.04
    else:
        u = (((float(bar_f) - 1.0) / cycle_bars) + HOIST_CYCLE_PHASE_OFFSET) % 1.0

    raw_sway = math.sin(beat_1x * math.pi * 0.5) * (0.8 if in_breakdown else 2.6)
    sway_damp = 1.0
    charge_flare = 0.0
    trolley_vx = 0.0
    hoist_vy = 0.0
    hoist_mode = "hold"

    if in_breakdown:
        phase = "lower"
        tx = x_load
        ly = y_travel
        latch_open = 1.0
        carrying = False
        hoist_mode = "hold"
        sway_damp = 0.35
    elif u < 0.15:
        s = u / 0.15
        p = _smoothstep(s)
        phase = "lower"
        tx = x_load
        ly = y_travel + (y_stack_top - y_travel) * p
        latch_open = 1.0
        carrying = False
        hoist_mode = "lowering"
        hoist_vy = (y_stack_top - y_travel) * _smoothstep_deriv(s) / (0.15 * cycle_bars)
        sway_damp = 1.0 - _smoothstep(max(0.0, (s - 0.65) / 0.35))
    elif u < 0.24:
        p = _smoothstep((u - 0.15) / 0.09)
        phase = "latch"
        tx = x_load
        ly = y_stack_top
        latch_open = 1.0 - p
        carrying = p >= 0.45
        hoist_mode = "hold"
        sway_damp = 0.0
    elif u < 0.44:
        s = (u - 0.24) / 0.20
        p = _smoothstep(s)
        phase = "raise"
        tx = x_load
        ly = y_stack_top + (y_travel - y_stack_top) * p
        latch_open = 0.0
        carrying = True
        hoist_mode = "raising"
        hoist_vy = (y_travel - y_stack_top) * _smoothstep_deriv(s) / (0.20 * cycle_bars)
        sway_damp = _smoothstep(min(1.0, s / 0.35))
    elif u < 0.72:
        s = (u - 0.44) / 0.28
        p = _smoothstep(s)
        phase = "translate"
        tx = x_load + (x_furnace - x_load) * p
        ly = y_travel  # Brake/ratchet locked: strictly zero vertical drift during horizontal travel
        latch_open = 0.0
        carrying = True
        hoist_mode = "hold"
        trolley_vx = (x_furnace - x_load) * _smoothstep_deriv(s) / (0.28 * cycle_bars)
        sway_damp = 1.0 - _smoothstep(max(0.0, (s - 0.78) / 0.22))
    elif u < 0.84:
        phase = "charge_lower"
        tx = x_furnace
        if u < 0.78:
            s_d = (u - 0.72) / 0.06
            p_d = _smoothstep(s_d)
            ly = y_travel + (y_charge - y_travel) * p_d
            hoist_mode = "lowering"
            hoist_vy = (y_charge - y_travel) * _smoothstep_deriv(s_d) / (0.06 * cycle_bars)
        else:
            ly = y_charge  # Brake locked at exact unlatch height
            hoist_mode = "hold"
        latch_open = _smoothstep((u - (HOIST_RELEASE_U - 0.008)) / 0.048)
        carrying = u < HOIST_RELEASE_U
        p_fl = _smoothstep((u - 0.72) / 0.12)
        charge_flare = math.sin(max(0.0, (p_fl - 0.48) / 0.52) * math.pi)
        sway_damp = 0.0
    else:
        s_x = (u - 0.84) / 0.16
        p_x = _smoothstep(s_x)
        phase = "return"
        tx = x_furnace + (x_load - x_furnace) * p_x
        trolley_vx = (x_load - x_furnace) * _smoothstep_deriv(s_x) / (0.16 * cycle_bars)
        if u < 0.92:
            s_y = (u - 0.84) / 0.08
            p_y = _smoothstep(s_y)
            ly = y_charge + (y_travel - y_charge) * p_y
            hoist_mode = "raising"
            hoist_vy = (y_travel - y_charge) * _smoothstep_deriv(s_y) / (0.08 * cycle_bars)
        else:
            ly = y_travel
            hoist_mode = "hold"
        latch_open = 1.0
        carrying = False
        sway_damp = _smoothstep(min(1.0, s_x / 0.25))

    ly = max(y_rail + 28.0, float(ly))
    y_charge_clamped = max(y_rail + 28.0, float(y_charge))
    sway = float(raw_sway * sway_damp)
    brake_locked = hoist_mode == "hold"
    if brake_locked:
        hoist_vy = 0.0

    # Exact 2:1 pulley kinematics: load-chain travel = 2x vertical lift displacement
    chain_travel_px = 2.0 * (float(y_stack_top) - float(ly))
    load_chain_len_px = max(14.0, float(ly) - (float(y_rail) + 10.0))
    # Slack chain bag fills as hook rises (load chain shortens) & pays out as hook lowers
    lift_span = max(1.0, float(y_stack_top) - float(y_travel))
    slack_bag_fill = float(np.clip((float(y_stack_top) - float(ly)) / lift_span, 0.0, 1.0))

    # Coupled trolley geared wheel + hand-chain & hoist hand-chain kinematics
    trolley_disp = float(tx) - float(x_load)
    trolley_wheel_angle_rad = trolley_disp / TROLLEY_WHEEL_RADIUS_PX
    trolley_hand_chain_px = trolley_disp * TROLLEY_HAND_CHAIN_RATIO
    hoist_hand_chain_px = chain_travel_px * HOIST_HAND_CHAIN_RATIO

    # Unified hook, jaw, carried payload & exact unlatch release coordinates
    latch_open_c = float(np.clip(latch_open, 0.0, 1.0))
    hook_x = float(tx) + sway
    jaw_spread_px = 12.0 + 12.0 * latch_open_c
    jaw_drop_px = 24.0 - 4.0 * latch_open_c
    payload_x = hook_x
    payload_y = float(ly) + jaw_drop_px + float(HOIST_BILLET_H) * 0.5 - 2.0

    rel_open = _smoothstep(0.008 / 0.048)
    rel_jaw_drop = 24.0 - 4.0 * rel_open
    release_x = float(x_furnace)
    release_y = y_charge_clamped + rel_jaw_drop + float(HOIST_BILLET_H) * 0.5 - 2.0

    # Smooth proximity radiance to furnace mouth using unified hook/payload coordinates
    prox = furnace_proximity_at(
        payload_x,
        ly,
        x_furnace,
        y_charge_clamped,
        span_x=max(60.0, abs(x_furnace - x_load) * 0.92),
        span_y=max(60.0, abs(y_stack_top - y_rail) * 0.95),
    )
    b_heat = float(np.clip(0.06 + 0.90 * prox, 0.05, 1.0)) if carrying else 0.0

    return HoistState(
        phase=phase,
        trolley_x=float(tx),
        latch_y=float(ly),
        latch_open=latch_open_c,
        carrying_billet=carrying,
        billet_heat=b_heat,
        sway_px=sway,
        charge_flare=float(np.clip(charge_flare, 0.0, 1.0)),
        chain_travel_px=float(chain_travel_px),
        furnace_proximity=prox,
        cycle_index=cyc_idx,
        target_slot_index=slot_idx,
        hoist_mode=hoist_mode,
        brake_locked=brake_locked,
        trolley_vx=float(trolley_vx),
        hoist_vy=float(hoist_vy),
        trolley_wheel_angle_rad=float(trolley_wheel_angle_rad),
        trolley_hand_chain_px=float(trolley_hand_chain_px),
        hoist_hand_chain_px=float(hoist_hand_chain_px),
        load_chain_len_px=float(load_chain_len_px),
        slack_bag_fill=slack_bag_fill,
        hook_x=hook_x,
        jaw_spread_px=float(jaw_spread_px),
        jaw_drop_px=float(jaw_drop_px),
        payload_x=payload_x,
        payload_y=payload_y,
        release_x=release_x,
        release_y=release_y,
    )


@dataclass(frozen=True)
class SmithCycleState:  # pylint: disable=too-many-instance-attributes
    """Multi-stage left track-bot workpiece cycle: forge -> clear_aside -> fetch_next -> place."""

    stage: str              # "forge" | "clear_aside" | "fetch_next" | "place_resume"
    bot_x_offset: float     # horizontal crawl offset toward left billet stack (<= 0)
    tread_scroll: float     # continuous tread phase matched to actual horizontal travel
    torso_yaw_bias: float   # negative turns left toward stack, positive faces anvil/furnace
    billet_pos_u: float     # 0.0 = on anvil, -1.0 = at stack, +1.0 = set aside on rack
    billet_lift_px: float   # vertical lift of billet held in forging tongs
    billet_on_anvil: bool   # True when glowing billet rests on anvil face
    billet_heat: float      # 0.15 (fresh cold billet) .. 1.0 (forged glowing billet)
    forging_active: bool    # True only during active hammer forging stage


def compute_smith_cycle(  # pylint: disable=too-many-locals
    bar_f: float,
    t_sec: float,
    *,
    in_breakdown: bool = False,
) -> SmithCycleState:
    """Compute 16-bar multi-stage forging cycle for the left track-bot.

    Stages across ``u in [0, 1)`` (16 bars):
      - ``0.00..0.52`` ``forge``: active hammering on heated billet on anvil
      - ``0.52..0.68`` ``clear_aside``: tongs lift finished billet & set aside on output rack
      - ``0.68..0.88`` ``fetch_next``: bot scrolls treads left to stack, grabs fresh billet, returns
      - ``0.88..1.00`` ``place_resume``: seats fresh billet on anvil & raises hammer to resume
    """
    if in_breakdown:
        return SmithCycleState(
            stage="forge",
            bot_x_offset=0.0,
            tread_scroll=(t_sec * 0.03) % 1.0,
            torso_yaw_bias=0.10,
            billet_pos_u=0.0,
            billet_lift_px=0.0,
            billet_on_anvil=True,
            billet_heat=0.32,
            forging_active=False,
        )

    u = ((float(bar_f) - 1.0) / 16.0) % 1.0
    if u < 0.52:
        p = u / 0.52
        return SmithCycleState(
            stage="forge",
            bot_x_offset=0.0,
            tread_scroll=(t_sec * 0.06) % 1.0,
            torso_yaw_bias=0.12,
            billet_pos_u=0.0,
            billet_lift_px=0.0,
            billet_on_anvil=True,
            billet_heat=0.72 + 0.28 * math.sin(p * math.pi),
            forging_active=True,
        )
    if u < 0.68:
        p = _smoothstep((u - 0.52) / 0.16)
        return SmithCycleState(
            stage="clear_aside",
            bot_x_offset=4.0 * math.sin(p * math.pi),
            tread_scroll=(0.12 * p) % 1.0,
            torso_yaw_bias=0.38 * math.sin(p * math.pi),
            billet_pos_u=p,
            billet_lift_px=18.0 * math.sin(p * math.pi),
            billet_on_anvil=False,
            billet_heat=0.82 - 0.35 * p,
            forging_active=False,
        )
    if u < 0.88:
        p = (u - 0.68) / 0.20
        # Back up to stack (0..0.42), grip fresh billet (0.42..0.58), roll back to anvil (0.58..1.0)
        if p < 0.42:
            q = _smoothstep(p / 0.42)
            x_off = -44.0 * q
            yaw_b = -0.75 * q
            b_u = -1.0
            b_lift = 0.0
            t_scr = (-q * 1.4) % 1.0
        elif p < 0.58:
            q = _smoothstep((p - 0.42) / 0.16)
            x_off = -44.0
            yaw_b = -0.75
            b_u = -1.0
            b_lift = 14.0 * q
            t_scr = 0.60
        else:
            q = _smoothstep((p - 0.58) / 0.42)
            x_off = -44.0 * (1.0 - q)
            yaw_b = -0.75 * (1.0 - q)
            b_u = -1.0 + q
            b_lift = 14.0 + 6.0 * math.sin(q * math.pi)
            t_scr = (0.60 + q * 1.4) % 1.0
        return SmithCycleState(
            stage="fetch_next",
            bot_x_offset=float(x_off),
            tread_scroll=float(t_scr),
            torso_yaw_bias=float(yaw_b),
            billet_pos_u=float(b_u),
            billet_lift_px=float(b_lift),
            billet_on_anvil=False,
            billet_heat=0.22,
            forging_active=False,
        )
    p = _smoothstep((u - 0.88) / 0.12)
    return SmithCycleState(
        stage="place_resume",
        bot_x_offset=0.0,
        tread_scroll=(0.04 * p) % 1.0,
        torso_yaw_bias=0.12 * p,
        billet_pos_u=0.0,
        billet_lift_px=14.0 * (1.0 - p),
        billet_on_anvil=p > 0.65,
        billet_heat=0.24 + 0.48 * p,
        forging_active=False,
    )


@dataclass(frozen=True)
class BotRigTelemetry:  # pylint: disable=too-many-instance-attributes
    """Per-frame kinematic pose telemetry for an articulated multi-pivot track-bot."""

    name: str
    tread_phase: float
    torso_width_scale: float
    head_angle_rad: float
    shoulder_xy: tuple[float, float]
    elbow_xy: tuple[float, float]
    wrist_xy: tuple[float, float]
    tool_tip_xy: tuple[float, float]
    workpiece_xy: tuple[float, float]
    contact_dist_px: float
    strike_impact: float


@dataclass(frozen=True)
class SilhouettePropSprite:
    """Pre-rendered flat 2D silhouette cutout + furnace-facing directional rim mask."""

    name: str
    base_surf: object
    rim_mask_rgba: np.ndarray
    width: int
    height: int
    rim_side: str


@dataclass(frozen=True)
class FoundrySpriteBank:
    """Pre-rendered static flat-prop silhouettes (pass-by crawler, billet stack, anvil)."""

    bot_passby: SilhouettePropSprite
    ingot_stack: SilhouettePropSprite
    anvil_prop: SilhouettePropSprite


def _bake_directional_rim_mask(  # pylint: disable=too-many-locals
    pg,
    base_surf,
    rim_side: str,
    rim_px: int = 2,
) -> np.ndarray:
    """Derive a crisp 1-2 px furnace-facing rim-light mask strictly from silhouette alpha."""
    alpha_wh = pg.surfarray.array_alpha(base_surf)
    solid = alpha_wh.T > 128
    h, w = solid.shape
    edge = np.zeros((h, w), dtype=bool)
    step = max(1, int(rim_px))

    if rim_side in ("right", "both"):
        for d in range(1, step + 1):
            shifted = np.zeros_like(solid)
            shifted[:, :-d] = solid[:, d:]
            edge |= solid & (~shifted)
    if rim_side in ("left", "both"):
        for d in range(1, step + 1):
            shifted = np.zeros_like(solid)
            shifted[:, d:] = solid[:, :-d]
            edge |= solid & (~shifted)

    up_shift = np.zeros_like(solid)
    up_shift[1:, :] = solid[:-1, :]
    top_edge = solid & (~up_shift)

    rgba = np.zeros((h, w, 4), dtype=np.uint8)
    rgba[edge, 0] = 255
    rgba[edge, 1] = 152
    rgba[edge, 2] = 62
    rgba[edge, 3] = 215
    top_only = top_edge & (~edge)
    rgba[top_only, 0] = 228
    rgba[top_only, 1] = 118
    rgba[top_only, 2] = 48
    rgba[top_only, 3] = 115
    return rgba


def _draw_scrolling_treads(  # pylint: disable=too-many-arguments,too-many-positional-arguments,too-many-locals
    pg,
    surf,
    cx: float,
    y_bot: float,
    track_w: float,
    track_h: float,
    tread_phase: float,
    rim_col: tuple[int, int, int],
    rim_side: int,
    slate_col: tuple[int, int, int] | None = None,
) -> None:
    """Draw animated caterpillar track-legs with scrolling cleat lugs & rotating bogies."""
    x0 = int(round(cx - track_w * 0.5))
    y0 = int(round(y_bot - track_h))
    tw, th = int(round(track_w)), int(round(track_h))
    body = (10, 10, 13, 255)
    recess = (5, 5, 7, 255)
    hub_col = (18, 17, 21, 255)

    # Outer tread housing silhouette
    pg.draw.rect(surf, body, pg.Rect(x0, y0, tw, th), border_radius=th // 2)
    # Recessed bogie channel
    pg.draw.rect(
        surf,
        recess,
        pg.Rect(x0 + 7, y0 + 4, max(8, tw - 14), max(4, th - 8)),
        border_radius=max(2, (th - 8) // 2),
    )

    # Rotating road-wheel hubs (4 bogies)
    n_wheels = 4
    w_rad = max(3, (th - 10) // 2)
    wy = int(round(y_bot - track_h * 0.5))
    spoke_ang = tread_phase * 2.0 * math.pi
    for k in range(n_wheels):
        wx = int(round(x0 + 11 + k * (tw - 22) / float(n_wheels - 1)))
        pg.draw.circle(surf, body, (wx, wy), w_rad)
        pg.draw.circle(surf, hub_col, (wx, wy), max(1, w_rad - 2), 1)
        sx = int(round(math.cos(spoke_ang + k * 0.7) * (w_rad - 1)))
        sy = int(round(math.sin(spoke_ang + k * 0.7) * (w_rad - 1)))
        pg.draw.line(surf, hub_col, (wx - sx, wy - sy), (wx + sx, wy + sy), 1)

    # Scrolling tread cleats moving along top & bottom runs
    n_cleats = 7
    span_x = max(12.0, track_w - 14.0)
    lug_col = (18, 16, 20, 255)
    for k in range(n_cleats):
        u_top = ((k / float(n_cleats)) + tread_phase) % 1.0
        u_bot = ((k / float(n_cleats)) - tread_phase) % 1.0
        tx_top = int(round(x0 + 7 + u_top * span_x))
        tx_bot = int(round(x0 + 7 + u_bot * span_x))
        pg.draw.rect(surf, lug_col, pg.Rect(tx_top - 2, y0 - 2, 4, 3))
        pg.draw.rect(surf, lug_col, pg.Rect(tx_bot - 2, y0 + th - 1, 4, 3))

    # Furnace-facing warm rim arc on the leading tread roller (zero lamps!)
    arc_x = (x0 + tw - th) if rim_side > 0 else x0
    a0, a1 = (-math.pi * 0.45, math.pi * 0.45) if rim_side > 0 else (math.pi * 0.55, math.pi * 1.45)
    pg.draw.arc(surf, rim_col, pg.Rect(arc_x, y0, th, th), a0, a1, 2)
    # Subtle cool slate/cobalt inner-bevel rim tick on trailing roller & bogie channel lip
    if slate_col is not None:
        back_x = x0 if rim_side > 0 else (x0 + tw - th)
        b0, b1 = (
            (math.pi * 0.62, math.pi * 1.38)
            if rim_side > 0
            else (-math.pi * 0.38, math.pi * 0.38)
        )
        pg.draw.arc(surf, slate_col, pg.Rect(back_x + 1, y0 + 1, th - 2, th - 2), b0, b1, 1)
        pg.draw.line(surf, slate_col, (x0 + 10, y0 + 4), (x0 + tw - 10, y0 + 4), 1)


def _draw_limb_segment(  # pylint: disable=too-many-arguments,too-many-positional-arguments,too-many-locals
    pg,
    surf,
    p0: tuple[float, float],
    p1: tuple[float, float],
    thickness: float,
    body_col: tuple[int, int, int, int],
    rim_col: tuple[int, int, int],
    rim_side: int,
    slate_col: tuple[int, int, int] | None = None,
) -> None:
    """Draw a beveled articulated mechanical limb with warm furnace & cool slate rims."""
    dx, dy = p1[0] - p0[0], p1[1] - p0[1]
    length = max(1e-4, math.hypot(dx, dy))
    nx, ny = -dy / length, dx / length
    hw = thickness * 0.5
    pts = [
        (int(round(p0[0] + nx * hw)), int(round(p0[1] + ny * hw))),
        (int(round(p1[0] + nx * hw * 0.85)), int(round(p1[1] + ny * hw * 0.85))),
        (int(round(p1[0] - nx * hw * 0.85)), int(round(p1[1] - ny * hw * 0.85))),
        (int(round(p0[0] - nx * hw)), int(round(p0[1] - ny * hw))),
    ]
    pg.draw.polygon(surf, body_col, pts)
    # Pick whichever side of the segment faces the furnace (+X if rim_side > 0 else -X)
    dot_furn = nx * float(rim_side)
    r_a, r_b = (pts[0], pts[1]) if dot_furn >= 0.0 else (pts[3], pts[2])
    s_a, s_b = (pts[3], pts[2]) if dot_furn >= 0.0 else (pts[0], pts[1])
    pg.draw.line(surf, rim_col, r_a, r_b, 2)
    if slate_col is not None:
        pg.draw.line(surf, slate_col, s_a, s_b, 1)
    pg.draw.circle(surf, (18, 17, 21, 255), (int(round(p0[0])), int(round(p0[1]))), max(3, int(hw)))


def _make_bot_passby(pg) -> SilhouettePropSprite:
    """Articulated foreground billet-carrier silhouette (chamfered hull, bogies, clamps, ingot)."""
    w, h = 340, 280
    surf = pg.Surface((w, h), pg.SRCALPHA)
    near_black = (6, 6, 9, 255)
    recess = (3, 3, 5, 255)
    seam = (14, 15, 20, 255)

    # Lower armored track bed with visible bogie recesses
    pg.draw.rect(surf, near_black, pg.Rect(24, h - 54, 214, 46), border_radius=22)
    pg.draw.rect(surf, recess, pg.Rect(40, h - 46, 182, 28), border_radius=12)
    for k in range(5):
        wx = 58 + k * 36
        pg.draw.circle(surf, near_black, (wx, h - 32), 11)
        pg.draw.circle(surf, seam, (wx, h - 32), 6, 1)

    # Chamfered upper armored chassis with recessed horizontal sensor slit (no pole/lamps)
    hull = [
        (36, h - 54),
        (222, h - 54),
        (228, h - 122),
        (206, h - 168),
        (168, h - 196),
        (82, h - 196),
        (46, h - 160),
        (34, h - 110),
    ]
    pg.draw.polygon(surf, near_black, hull)
    # Recessed horizontal sensor slit
    pg.draw.rect(surf, recess, pg.Rect(166, h - 174, 34, 7), border_radius=2)
    pg.draw.rect(surf, seam, pg.Rect(166, h - 174, 34, 7), 1, border_radius=2)

    # Twin articulated forward carrier arms & clamp jaws cradling an ingot in front
    pg.draw.polygon(
        surf,
        near_black,
        [
            (212, h - 146),
            (266, h - 162),
            (288, h - 134),
            (274, h - 124),
            (256, h - 146),
            (210, h - 132),
        ],
    )
    pg.draw.polygon(
        surf,
        near_black,
        [
            (214, h - 98),
            (268, h - 84),
            (288, h - 106),
            (274, h - 116),
            (256, h - 98),
            (212, h - 112),
        ],
    )
    # Distinct cradled billet/ingot held inside twin clamps
    ingot_pts = [(266, h - 102), (324, h - 102), (318, h - 136), (272, h - 136)]
    pg.draw.polygon(surf, (14, 13, 17, 255), ingot_pts)

    rim = _bake_directional_rim_mask(pg, surf, rim_side="both", rim_px=2)
    return SilhouettePropSprite("bot_passby", surf, rim, w, h, "both")


def _make_ingot_stack(pg) -> SilhouettePropSprite:
    """Flat-cutout dark pallet stack of heavy cast-iron billets for the overhead hoist."""
    w, h = 98, 54
    surf = pg.Surface((w, h), pg.SRCALPHA)
    col = (11, 11, 14, 255)
    pg.draw.rect(surf, col, pg.Rect(4, h - 10, w - 8, 8))
    for row, (x_off, count) in enumerate(((8, 3), (18, 2), (32, 1))):
        y_b = h - 10 - row * 13
        for k in range(count):
            ix = x_off + k * 27
            pg.draw.polygon(
                surf, col, [(ix, y_b), (ix + 24, y_b), (ix + 21, y_b - 11), (ix + 3, y_b - 11)]
            )
    rim = _bake_directional_rim_mask(pg, surf, rim_side="right", rim_px=2)
    return SilhouettePropSprite("ingot_stack", surf, rim, w, h, "right")


def _make_anvil_prop(pg) -> SilhouettePropSprite:
    """Heavy dark iron blacksmithing anvil on a cast pedestal beside the left track-bot."""
    w, h = 76, 66
    surf = pg.Surface((w, h), pg.SRCALPHA)
    col = (10, 10, 13, 255)
    # Heavy bolted base block seated below floor line
    pg.draw.polygon(surf, col, [(12, h - 2), (64, h - 2), (56, h - 30), (20, h - 30)])
    # Tapered anvil waist
    pg.draw.polygon(surf, col, [(22, h - 28), (54, h - 28), (48, h - 44), (28, h - 44)])
    # Classic horned anvil face & heel (workpiece rests on top at y = h - 58)
    face = [
        (6, h - 52),
        (20, h - 58),
        (64, h - 58),
        (72, h - 52),
        (56, h - 43),
        (22, h - 43),
    ]
    pg.draw.polygon(surf, col, face)
    rim = _bake_directional_rim_mask(pg, surf, rim_side="right", rim_px=2)
    return SilhouettePropSprite("anvil_prop", surf, rim, w, h, "right")


def build_foundry_sprite_bank(pygame_mod) -> FoundrySpriteBank:
    """Pre-render static flat-prop foundry silhouettes (pass-by crawler, billets, anvil)."""
    return FoundrySpriteBank(
        bot_passby=_make_bot_passby(pygame_mod),
        ingot_stack=_make_ingot_stack(pygame_mod),
        anvil_prop=_make_anvil_prop(pygame_mod),
    )


# ---------------------------------------------------------------------------
# 3. Dark Flat-Prop Foundry Renderer (Furnace, Articulated Rigs & Chain Hoist)
# ---------------------------------------------------------------------------


class SmeltingAtriumRenderer:  # pylint: disable=too-many-instance-attributes,too-few-public-methods
    """Dark 2D flat-prop foundry renderer with molten crucible, articulated rigs & hoist."""

    def __init__(  # pylint: disable=too-many-arguments,too-many-locals,too-many-statements
        self,
        pygame_mod,
        audio_data: SmeltingAtriumAudioData,
        *,
        width: int = NATIVE_W,
        height: int = NATIVE_H,
        seed: int = 6401,
    ) -> None:
        self.pg = pygame_mod
        self.audio = audio_data
        self.width = int(width)
        self.height = int(height)
        self.canvas = self.pg.Surface((self.width, self.height))
        self.world_w = int(round(self.width * 1.16))
        self.world_h = int(round(self.height * 1.12))
        self._world_surf = self.pg.Surface((self.world_w, self.world_h))

        # Pre-rendered static flat-prop silhouettes (zero head lamps)
        self.sprites = build_foundry_sprite_bank(self.pg)
        self.bayer_map = build_bayer_dither_map(self.height, self.width, strength=5.8)

        # World layout anchors
        self._fx = self.world_w // 2
        self._fy = int(round(self.world_h * 0.48))
        self._floor_y = int(round(self.world_h * 0.78))
        self._rail_y = int(round(self.world_h * 0.14))

        # Precompute dark foundry bounce-light fields, smoke puffs & static architecture planes
        self._init_lighting_fields()
        self._bg_arch_surf = self._bake_plane0_architecture()
        self._furnace_shell_surf, self._furnace_lip_surf = self._bake_plane1_furnace_cutouts()
        self._floor_deck_surf = self._bake_plane2_floor_deck()
        self._fg_frame_surf = self._bake_plane3_foreground_frame()
        self._smoke_warm_surf = self._bake_smoke_puff_sprite(56, (175, 108, 66), max_alpha=46)
        self._smoke_dark_surf = self._bake_smoke_puff_sprite(64, (44, 42, 50), max_alpha=42)
        self._steam_anvil_surf = self._bake_smoke_puff_sprite(42, (195, 185, 178), max_alpha=54)

        # Deterministic ember (1x) + transient spark (2x) + anvil strike spark + smoke plume pools
        rng = np.random.default_rng(int(seed))
        self._num_sparks = 116
        self._sp_x0 = rng.uniform(-58.0, 58.0, size=self._num_sparks).astype(np.float32)
        self._sp_phase = rng.uniform(0.0, 1.0, size=self._num_sparks).astype(np.float32)
        self._sp_speed = rng.uniform(0.20, 0.58, size=self._num_sparks).astype(np.float32)
        self._sp_drift = rng.uniform(-26.0, 26.0, size=self._num_sparks).astype(np.float32)
        self._sp_wobble = rng.uniform(1.2, 4.4, size=self._num_sparks).astype(np.float32)
        self._sp_is_2x = np.arange(self._num_sparks) >= 48
        # 18 radial spark directions for anvil hammer-contact bursts
        self._anvil_sp_ang = rng.uniform(
            -math.pi * 0.92, -math.pi * 0.08, size=18
        ).astype(np.float32)
        self._anvil_sp_spd = rng.uniform(14.0, 44.0, size=18).astype(np.float32)
        # 18 rising furnace/pour smoke plume puffs
        self._num_plumes = 18
        self._pl_x0 = rng.uniform(-44.0, 44.0, size=self._num_plumes).astype(np.float32)
        self._pl_phase = rng.uniform(0.0, 1.0, size=self._num_plumes).astype(np.float32)
        self._pl_speed = rng.uniform(0.09, 0.19, size=self._num_plumes).astype(np.float32)
        self._pl_drift = rng.uniform(-22.0, 22.0, size=self._num_plumes).astype(np.float32)

        # Public telemetry for unit tests & diagnostics
        self.last_camera_beat: str = "wide_hall"
        self.last_furnace_heat: float = 0.0
        self.last_active_sparks: int = 0
        self.last_prop_sway: float = 0.0
        self.last_in_breakdown: bool = False
        self.last_hoist_state: HoistState | None = None
        self.last_hoist_proximity: float = 0.0
        self.last_smith_stage: str = "forge"
        self.last_smith_x: float = 0.0
        self.last_solo_alpha: float = 0.0
        self.last_smoke_count: int = 0
        self.last_bot_poses: tuple[BotRigTelemetry, ...] = ()
        self.last_hoist_dropoff_count: int = 0
        self.last_rack_dropoff_count: int = 0
        self.last_passby_telemetry: PassbyCarrierTelemetry = PassbyCarrierTelemetry(
            active=False, facing=1, center_x=0.0, billet_xy=(0.0, 0.0), furnace_rim_side=0
        )
        self.last_hoist_upper_rim: tuple[int, int, int] = (24, 38, 64)
        self.last_passby_rim: tuple[int, int, int] = (36, 56, 90)

    def _bake_smoke_puff_sprite(
        self, diameter: int, rgb: tuple[int, int, int], *, max_alpha: int = 48
    ):
        """Pre-bake a soft radial translucent smoke/steam puff sprite."""
        d = max(16, int(diameter))
        yy, xx = np.mgrid[0:d, 0:d].astype(np.float32)
        c = (d - 1) * 0.5
        r = np.sqrt(((xx - c) / c) ** 2 + ((yy - c) / c) ** 2)
        falloff = np.clip(1.0 - r, 0.0, 1.0) ** 2.2
        rgba = np.zeros((d, d, 4), dtype=np.uint8)
        rgba[:, :, 0] = int(rgb[0])
        rgba[:, :, 1] = int(rgb[1])
        rgba[:, :, 2] = int(rgb[2])
        rgba[:, :, 3] = np.clip(falloff * float(max_alpha), 0.0, 255.0).astype(np.uint8)
        return self.pg.image.frombuffer(np.ascontiguousarray(rgba).tobytes(), (d, d), "RGBA")

    def _init_lighting_fields(self) -> None:  # pylint: disable=too-many-locals
        """Precompute smooth radial furnace bounce-light & molten core spatial maps."""
        yy, xx = np.mgrid[0 : self.world_h, 0 : self.world_w].astype(np.float32)
        dx = (xx - float(self._fx)) / float(max(1, self.world_w))
        dy = (yy - float(self._fy)) / float(max(1, self.world_h))

        r_room = np.sqrt((dx * 1.42) ** 2 + (dy * 1.72) ** 2)
        self._bounce_warm = np.exp(-((r_room * 2.45) ** 2)).astype(np.float32)
        floor_mask = np.clip((yy - float(self._floor_y - 16)) / 24.0, 0.0, 1.0)
        self._floor_glow = (
            floor_mask * np.exp(-((dx * 3.5) ** 2)) * np.exp(-(((yy - self._floor_y) / 96.0) ** 2))
        ).astype(np.float32)
        vault_y = np.clip(1.0 - yy / float(max(1, self.world_h * 0.70)), 0.0, 1.0)
        self._vault_cobalt = (vault_y * np.exp(-((dx * 2.2) ** 2))).astype(np.float32)

        # Furnace molten core ROI centered at (_fx, _fy)
        self._core_half_w = int(round(self.world_w * 0.145))
        self._core_half_h = int(round(self.world_h * 0.195))
        cw = self._core_half_w * 2
        ch = self._core_half_h * 2
        cy_g, cx_g = np.mgrid[0:ch, 0:cw].astype(np.float32)
        nx = (cx_g - float(self._core_half_w)) / float(max(1, self._core_half_w))
        ny = (cy_g - float(self._core_half_h * 1.06)) / float(max(1, self._core_half_h))
        arch_r = np.sqrt((nx * 1.24) ** 2 + (np.minimum(0.0, ny) * 1.04) ** 2)
        in_arch = (np.abs(nx) <= 0.78) & (ny <= 0.56) & ((ny >= 0.0) | (arch_r <= 0.96))
        self._core_mask = in_arch.astype(np.float32)
        r_core = np.sqrt((nx * 1.12) ** 2 + ((ny - 0.14) * 1.08) ** 2)
        self._core_temp = np.clip(1.0 - r_core * 0.90, 0.0, 1.0).astype(np.float32)
        self._shimmer_mask = np.clip(
            np.exp(-((nx * 1.32) ** 2)) * np.exp(-(((ny + 0.12) * 1.12) ** 2)), 0.0, 1.0
        ).astype(np.float32)
        self._shimmer_rows = np.arange(ch, dtype=np.float32)
        self._shimmer_cols = np.arange(cw, dtype=np.float32)[np.newaxis, :]

    def _bake_plane0_architecture(self):
        """Plane 0: Deep dark foundry trusses, overhead gantry hoist rail & distant piers."""
        surf = self.pg.Surface((self.world_w, self.world_h), self.pg.SRCALPHA)
        dark = (7, 8, 12, 255)
        steel = (14, 15, 22, 255)

        girder_y = self._rail_y
        self.pg.draw.rect(surf, dark, self.pg.Rect(0, girder_y, self.world_w, 18))
        self.pg.draw.rect(surf, steel, self.pg.Rect(0, girder_y + 18, self.world_w, 6))
        self.pg.draw.line(
            surf, (22, 34, 54, 255), (0, girder_y + 23), (self.world_w - 1, girder_y + 23), 1
        )
        step_x = 46
        for x0 in range(0, self.world_w, step_x):
            self.pg.draw.line(surf, dark, (x0, 0), (x0 + step_x, girder_y), 4)
            self.pg.draw.line(surf, dark, (x0 + step_x, 0), (x0, girder_y), 4)

        for frac_x in (0.07, 0.21, 0.79, 0.93):
            px = int(self.world_w * frac_x)
            self.pg.draw.rect(surf, dark, self.pg.Rect(px - 10, 0, 20, self.world_h))
            self.pg.draw.rect(surf, steel, self.pg.Rect(px - 3, 0, 6, self.world_h))
            dir_s = 1 if frac_x < 0.5 else -1
            self.pg.draw.line(
                surf, dark, (px, girder_y + 72), (px + dir_s * 52, girder_y + 18), 8
            )

        # Distant wall pipes (leave open bay behind central furnace)
        f_gap_l = self._fx - int(round(self.world_w * 0.175))
        f_gap_r = self._fx + int(round(self.world_w * 0.175))
        for py in (int(self.world_h * 0.34), int(self.world_h * 0.43)):
            self.pg.draw.rect(surf, dark, self.pg.Rect(0, py, f_gap_l, 9))
            self.pg.draw.rect(surf, dark, self.pg.Rect(f_gap_r, py, self.world_w - f_gap_r, 9))
            for vx in range(64, self.world_w, 128):
                if f_gap_l - 8 <= vx <= f_gap_r + 8:
                    continue
                self.pg.draw.rect(surf, steel, self.pg.Rect(vx - 4, py - 4, 8, 17))
        return surf

    def _bake_plane1_furnace_cutouts(self):  # pylint: disable=too-many-locals,too-many-statements
        """Plane 1: Iron furnace with refractory arch ribs, crucible, spout & trough."""
        shell = self.pg.Surface((self.world_w, self.world_h), self.pg.SRCALPHA)
        lip_layer = self.pg.Surface((self.world_w, self.world_h), self.pg.SRCALPHA)

        fx, fy = self._fx, self._fy
        fw = int(round(self.world_w * 0.33))
        fh = int(round(self.world_h * 0.58))
        iron = (10, 10, 14, 255)
        iron_hi = (24, 19, 22, 255)
        rib_col = (16, 14, 18, 255)
        rivet = (32, 24, 24, 255)

        # Tapered exhaust flue hood + damper housing above furnace arch
        flue_pts = [
            (fx - int(fw * 0.48), fy - int(fh * 0.22)),
            (fx + int(fw * 0.48), fy - int(fh * 0.22)),
            (fx + int(fw * 0.30), 0),
            (fx - int(fw * 0.30), 0),
        ]
        self.pg.draw.polygon(shell, iron, flue_pts)

        mouth_w = int(round(self._core_half_w * 1.46))
        mouth_top = fy - int(round(self._core_half_h * 0.80))
        mouth_bot = fy + int(round(self._core_half_h * 0.56))
        body_left = fx - fw // 2
        body_right = fx + fw // 2
        base_y = self._floor_y + 12

        # Heavy side refractory masonry buttresses
        left_w = (fx - mouth_w // 2) - body_left
        right_w = body_right - (fx + mouth_w // 2)
        wall_h = base_y - (mouth_top - 26)
        self.pg.draw.rect(shell, iron, self.pg.Rect(body_left, mouth_top - 26, left_w, wall_h))
        self.pg.draw.rect(
            shell, iron, self.pg.Rect(fx + mouth_w // 2, mouth_top - 26, right_w, wall_h)
        )
        # Upper refractory lintel & hooded crown
        self.pg.draw.rect(
            shell, iron, self.pg.Rect(body_left - 10, mouth_top - 36, fw + 20, 44), border_radius=4
        )

        # Curved refractory arch spandrels + pronounced radial refractory arch ribs & voussoirs
        arch_rx = mouth_w // 2
        arch_ry = int(round(self._core_half_h * 0.56))
        arch_cy = mouth_top + arch_ry + 4
        for side_s in (-1, 1):
            ax_outer = fx + side_s * (arch_rx + 6)
            spandrel = [(ax_outer, mouth_top - 4), (fx, mouth_top - 4)]
            for step_i in range(13):
                ang = (math.pi * 0.5) * (1.0 - step_i / 12.0)
                px_a = int(round(fx + side_s * arch_rx * math.cos(ang)))
                py_a = int(round(arch_cy - arch_ry * math.sin(ang)))
                spandrel.append((px_a, py_a))
            spandrel.append((ax_outer, arch_cy))
            self.pg.draw.polygon(shell, iron, spandrel)

        # Clean flush cast-iron refractory arch molding (no protruding radial spikes)
        arch_outer_ring = self.pg.Rect(
            fx - arch_rx - 8, arch_cy - arch_ry - 8, (arch_rx + 8) * 2, (arch_ry + 8) * 2
        )
        arch_inner_bevel = self.pg.Rect(
            fx - arch_rx - 3, arch_cy - arch_ry - 3, (arch_rx + 3) * 2, (arch_ry + 3) * 2
        )
        self.pg.draw.arc(shell, rib_col, arch_outer_ring, 0.0, math.pi, 6)
        self.pg.draw.arc(shell, iron_hi, arch_inner_bevel, 0.0, math.pi, 2)
        # Flush recessed rivet studs seated cleanly along the flat lintel fascia
        lintel_rivet_y = mouth_top - 16
        for rx_off in range(-int(fw * 0.36), int(fw * 0.37), 28):
            self.pg.draw.circle(shell, rivet, (fx + rx_off, lintel_rivet_y), 2)

        # Lower furnace hearth plinth seated below floor deck
        self.pg.draw.rect(
            shell, iron, self.pg.Rect(body_left - 14, mouth_bot + 16, fw + 28, base_y - mouth_bot)
        )
        # Heavy vertical cheek tie-rods & rivet bosses
        for side_s in (-1, 1):
            rx = fx + side_s * int(fw * 0.41)
            rib_rect = self.pg.Rect(rx - 5, mouth_top - 24, 10, base_y - mouth_top + 6)
            self.pg.draw.rect(shell, iron_hi, rib_rect)
            for ry in range(mouth_top - 10, base_y - 10, 20):
                self.pg.draw.circle(shell, rivet, (rx, ry), 2)

        # --- Crucible Vessel, Pouring Spout & Sloped Molten Launder Trough (lip_layer) ---
        # Visible tilted heavy iron crucible pot seated inside the furnace hearth
        cruc_w = int(mouth_w * 0.72)
        cruc_top = mouth_bot - 22
        cruc_bot = mouth_bot + 10
        cruc_pts = [
            (fx - cruc_w // 2, cruc_top),
            (fx + cruc_w // 2, cruc_top),
            (fx + int(cruc_w * 0.36), cruc_bot),
            (fx - int(cruc_w * 0.36), cruc_bot),
        ]
        self.pg.draw.polygon(lip_layer, (13, 11, 14, 255), cruc_pts)
        # Trunnion pivot mounts holding the crucible pot on left & right cheeks
        for side_s in (-1, 1):
            tx = fx + side_s * (cruc_w // 2 + 4)
            trun_rect = self.pg.Rect(tx - 6, cruc_top + 4, 12, 16)
            self.pg.draw.rect(lip_layer, (18, 15, 19, 255), trun_rect)
            self.pg.draw.circle(lip_layer, rivet, (tx, cruc_top + 12), 4)

        # Beveled refractory crucible lip & protruding pouring spout nozzle
        lip_w = int(mouth_w * 1.16)
        lip_y = mouth_bot + 2
        lip_pts = [
            (fx - lip_w // 2, lip_y),
            (fx + lip_w // 2, lip_y),
            (fx + int(lip_w * 0.44), lip_y + 14),
            (fx - int(lip_w * 0.44), lip_y + 14),
        ]
        self.pg.draw.polygon(lip_layer, (15, 13, 16, 255), lip_pts)
        spout_w = int(mouth_w * 0.24)
        self.pg.draw.polygon(
            lip_layer,
            (20, 15, 18, 255),
            [
                (fx - spout_w // 2 - 8, lip_y - 4),
                (fx - spout_w // 2, lip_y - 4),
                (fx - spout_w // 2 + 3, lip_y + 20),
                (fx - spout_w // 2 - 5, lip_y + 20),
            ],
        )
        self.pg.draw.polygon(
            lip_layer,
            (20, 15, 18, 255),
            [
                (fx + spout_w // 2, lip_y - 4),
                (fx + spout_w // 2 + 8, lip_y - 4),
                (fx + spout_w // 2 + 5, lip_y + 20),
                (fx + spout_w // 2 - 3, lip_y + 20),
            ],
        )

        # Visible cast-iron molten launder trough / catch channel seated in front of hearth
        trough_y = self._floor_y - 26
        trough_w = int(mouth_w * 1.06)
        # Left & right iron trough walls + angled spillway lip
        trough_hull = [
            (fx - trough_w // 2 - 8, trough_y),
            (fx + trough_w // 2 + 8, trough_y),
            (fx + trough_w // 2 - 4, trough_y + 28),
            (fx - trough_w // 2 + 4, trough_y + 28),
        ]
        self.pg.draw.polygon(lip_layer, (12, 11, 15, 255), trough_hull)
        self.pg.draw.rect(
            lip_layer,
            (24, 18, 20, 255),
            self.pg.Rect(fx - trough_w // 2 - 10, trough_y - 3, trough_w + 20, 5),
        )
        # Heavy iron trough support legs grounded below deck line
        for side_s in (-1, 1):
            lx = fx + side_s * int(trough_w * 0.36)
            self.pg.draw.rect(lip_layer, iron, self.pg.Rect(lx - 7, trough_y + 22, 14, 18))

        return shell, lip_layer

    def _bake_plane2_floor_deck(self):
        """Plane 2: Dark iron foundry floor grate, rail channels & subtle slate-cobalt bevels."""
        surf = self.pg.Surface((self.world_w, self.world_h), self.pg.SRCALPHA)
        deck = (9, 9, 13, 255)
        rail = (17, 16, 20, 255)
        slate_hi = (28, 40, 58, 255)
        slate_mid = (20, 29, 44, 255)
        self.pg.draw.rect(
            surf, deck, self.pg.Rect(0, self._floor_y, self.world_w, self.world_h - self._floor_y)
        )
        self.pg.draw.line(surf, rail, (0, self._floor_y + 2), (self.world_w, self._floor_y + 2), 3)
        self.pg.draw.line(
            surf, rail, (0, self._floor_y + 28), (self.world_w, self._floor_y + 28), 2
        )
        # Subtle cool slate/cobalt inner-bevel rim ticks on upper rail flanges & grate joints
        for seg_x in range(8, self.world_w - 8, 38):
            self.pg.draw.line(
                surf, slate_hi, (seg_x, self._floor_y + 1), (seg_x + 14, self._floor_y + 1), 1
            )
            self.pg.draw.line(
                surf,
                slate_mid,
                (seg_x + 10, self._floor_y + 27),
                (seg_x + 22, self._floor_y + 27),
                1,
            )
        for gx in range(0, self.world_w, 38):
            self.pg.draw.line(
                surf, (14, 13, 17, 255), (gx, self._floor_y + 4), (gx - 18, self.world_h), 2
            )
            # Crisp 1 px cool slate-cobalt bevel tick along upper perspective floor-grate rib
            tick_y1 = min(self.world_h - 46, self._floor_y + 34)
            self.pg.draw.line(
                surf, slate_mid, (gx + 1, self._floor_y + 5), (gx - 4, tick_y1), 1
            )
        return surf

    def _bake_plane3_foreground_frame(self):
        """Plane 3: Near-black extreme-foreground stanchions framing left/right edges."""
        surf = self.pg.Surface((self.world_w, self.world_h), self.pg.SRCALPHA)
        fg_col = (4, 4, 6, 255)
        self.pg.draw.rect(surf, fg_col, self.pg.Rect(0, 0, 22, self.world_h))
        self.pg.draw.rect(surf, fg_col, self.pg.Rect(self.world_w - 22, 0, 22, self.world_h))
        self.pg.draw.rect(surf, fg_col, self.pg.Rect(0, 0, self.world_w, 12))
        return surf

    def _compute_furnace_heat(  # pylint: disable=too-many-arguments,too-many-positional-arguments
        self,
        bar_f: float,
        beat_1x: float,
        bass_rms: float,
        drums_rms: float,
        pads_rms: float,
    ) -> tuple[float, float, bool]:
        """Return ``(furnace_heat, beat_pulse_1x, in_breakdown)`` with strict breakdown dimming."""
        in_breakdown = any(b0 <= bar_f < (b1 + 1.0) for b0, b1 in self.audio.breakdown_windows)
        in_intro = bar_f < 17.0
        beat_pulse_1x = 0.5 + 0.5 * math.sin(beat_1x * math.pi)

        if in_breakdown:
            if 113.0 <= bar_f < 117.0:
                u_rise = (bar_f - 113.0) / 4.0
                heat = 0.22 + 0.34 * u_rise + 0.06 * pads_rms
            elif bar_f >= 149.0:
                u_cool = np.clip((bar_f - 149.0) / 7.0, 0.0, 1.0)
                heat = float(0.24 * (1.0 - 0.65 * u_cool) + 0.04 * pads_rms)
            else:
                heat = 0.19 + 0.08 * pads_rms + 0.04 * beat_pulse_1x
            return float(np.clip(heat, 0.08, 0.56)), beat_pulse_1x, True

        if in_intro:
            u_in = float(np.clip((bar_f - 1.0) / 16.0, 0.0, 1.0))
            heat = 0.16 + 0.44 * (u_in**1.35) + 0.10 * drums_rms * beat_pulse_1x
            return float(np.clip(heat, 0.14, 0.72)), beat_pulse_1x, False

        raw = (
            0.42
            + 0.42 * bass_rms
            + 0.14 * drums_rms
            + 0.10 * beat_pulse_1x * (0.4 + 0.6 * bass_rms)
        )
        return float(np.clip(raw, 0.35, 1.0)), beat_pulse_1x, False

    def _render_molten_core_and_backdrop(  # pylint: disable=too-many-arguments,too-many-positional-arguments,too-many-locals
        self,
        t_sec: float,
        heat: float,
        beat_pulse_1x: float,
        pads_rms: float,
        parallax_x: float,
    ) -> np.ndarray:
        """Synthesize dark foundry backdrop + molten furnace core with heat distortion."""
        rgb = np.zeros((self.world_h, self.world_w, 3), dtype=np.float32)
        rgb[:, :, 0] = 4.0
        rgb[:, :, 1] = 5.0
        rgb[:, :, 2] = 8.0

        cob_g = 0.10 + 0.14 * pads_rms
        rgb[:, :, 0] += self._vault_cobalt * (10.0 * cob_g)
        rgb[:, :, 1] += self._vault_cobalt * (24.0 * cob_g)
        rgb[:, :, 2] += self._vault_cobalt * (46.0 * cob_g)

        b_scale = (heat**1.15) * (0.90 + 0.16 * beat_pulse_1x)
        rgb[:, :, 0] += self._bounce_warm * (116.0 * b_scale)
        rgb[:, :, 1] += self._bounce_warm * (46.0 * b_scale)
        rgb[:, :, 2] += self._bounce_warm * (14.0 * b_scale)

        f_scale = (heat**1.20) * (0.85 + 0.22 * beat_pulse_1x)
        rgb[:, :, 0] += self._floor_glow * (164.0 * f_scale)
        rgb[:, :, 1] += self._floor_glow * (68.0 * f_scale)
        rgb[:, :, 2] += self._floor_glow * (18.0 * f_scale)

        x0 = self._fx - self._core_half_w + int(round(parallax_x * 0.42))
        y0 = self._fy - self._core_half_h
        ch, cw = self._core_temp.shape
        x0 = max(0, min(self.world_w - cw, x0))
        y0 = max(0, min(self.world_h - ch, y0))

        wave_y = np.sin(self._shimmer_rows * 0.16 - t_sec * 4.4)[:, np.newaxis]
        wave_x = np.cos(self._shimmer_cols * 0.11 + t_sec * 2.2)
        convection = 0.058 * heat * (wave_y * wave_x)
        temp = np.clip((self._core_temp + convection) * (0.32 + 0.84 * heat), 0.0, 1.18)

        core_r = np.clip(temp * 325.0, 0.0, 255.0)
        core_g = np.clip(((temp - 0.17) / 0.80) * 248.0, 0.0, 255.0)
        core_b = np.clip(((temp - 0.54) / 0.46) * 218.0, 0.0, 250.0)
        core_rgb = np.stack((core_r, core_g, core_b), axis=2) * self._core_mask[:, :, np.newaxis]

        shim_amp = (0.80 + 2.45 * heat) * (0.88 + 0.18 * beat_pulse_1x)
        row_shift = (
            shim_amp
            * np.sin(self._shimmer_rows * 0.23 - t_sec * 6.8)
            * np.cos(self._shimmer_rows * 0.09 + t_sec * 2.7)
        )
        src_cols = np.clip(
            np.round(self._shimmer_cols + row_shift[:, np.newaxis] * self._shimmer_mask),
            0,
            cw - 1,
        ).astype(np.int32)
        rows_idx = np.arange(ch, dtype=np.int32)[:, np.newaxis]
        distorted_core = core_rgb[rows_idx, src_cols]

        roi = rgb[y0 : y0 + ch, x0 : x0 + cw]
        mask3 = self._core_mask[:, :, np.newaxis]
        rgb[y0 : y0 + ch, x0 : x0 + cw] = roi * (1.0 - mask3 * 0.85) + distorted_core
        return np.clip(rgb, 0.0, 255.0).astype(np.uint8)

    def _blit_silhouette_with_rim(  # pylint: disable=too-many-arguments,too-many-positional-arguments
        self,
        surf,
        prop: SilhouettePropSprite,
        x_pos: int,
        y_pos: int,
        rim_strength: float,
    ) -> None:
        """Blit a dark static flat-prop silhouette and its furnace-driven edge rim light."""
        surf.blit(prop.base_surf, (x_pos, y_pos))
        r_str = float(np.clip(rim_strength, 0.0, 1.0))
        if r_str <= 0.03:
            return
        rim_f = prop.rim_mask_rgba.astype(np.float32)
        rim_f[:, :, 0] *= 0.45 + 0.55 * r_str
        rim_f[:, :, 1] *= 0.28 + 0.72 * r_str
        rim_f[:, :, 2] *= 0.18 + 0.82 * r_str
        rim_f[:, :, 3] *= r_str
        rim_rgba = np.clip(rim_f, 0.0, 255.0).astype(np.uint8)
        rim_surf = self.pg.image.frombuffer(
            np.ascontiguousarray(rim_rgba).tobytes(), (prop.width, prop.height), "RGBA"
        )
        surf.blit(rim_surf, (x_pos, y_pos))

    def _draw_overhead_chain_hoist(  # pylint: disable=too-many-arguments,too-many-positional-arguments,too-many-locals,too-many-statements
        self,
        surf,
        hoist: HoistState,
        heat: float,
        parallax_x: float,
    ) -> None:
        """Render roof-mounted I-beam geared trolley, hand-chains, slack bag & twin load chains."""
        tx = int(round(hoist.trolley_x))
        rail_y = self._rail_y + 18
        ly = int(round(hoist.latch_y))
        sway = hoist.sway_px
        fx_world = float(self._fx) + parallax_x * 0.42
        fy_world = float(self._fy)

        iron = (11, 11, 15)
        iron_hi = (24, 22, 28)
        bag_col = (15, 14, 19)
        dx_f = fx_world - float(tx)
        furn_dir = 1 if dx_f >= 14.0 else (-1 if dx_f <= -14.0 else 0)

        def _prox_rim(x_p: float, y_p: float) -> tuple[int, int, int]:
            """Scale warm furnace reflection smoothly by distance to furnace mouth."""
            p_val = furnace_proximity_at(
                x_p, y_p, fx_world, fy_world, self.world_w * 0.36, self.world_h * 0.44
            )
            glow = float(np.clip(heat * (0.14 + 0.96 * p_val), 0.04, 1.0))
            return (
                int(np.clip(26 + 229 * glow, 0, 255)),
                int(np.clip(12 + 148 * (glow**1.12), 0, 255)),
                int(np.clip(8 + 58 * (glow**1.45), 0, 255)),
            )

        def _cobalt_rim(x_p: float, y_p: float) -> tuple[int, int, int]:
            """Dark cobalt/slate reflection for overhead I-beam, trolley, wheels & upper chains."""
            p_val = furnace_proximity_at(
                x_p, y_p, fx_world, fy_world, self.world_w * 0.42, self.world_h * 0.48
            )
            sheen = float(np.clip(0.24 + 0.52 * heat * (0.35 + 0.65 * p_val), 0.15, 0.85))
            return (
                int(np.clip(18 + 26 * sheen, 14, 54)),
                int(np.clip(28 + 42 * sheen, 22, 82)),
                int(np.clip(46 + 68 * sheen, 36, 128)),
            )

        def _draw_hand_chain_loop(  # pylint: disable=too-many-arguments,too-many-positional-arguments
            cx_loop: float,
            y_top_l: float,
            loop_len: float,
            scroll_px: float,
            half_sep: float = 4.0,
        ) -> None:
            """Draw a scrolling 2-strand hanging hand-chain loop with dark cobalt/slate sheen."""
            pitch = 8.0
            y_bot_l = y_top_l + loop_len
            for strand_dir, x_s in ((1.0, cx_loop - half_sep), (-1.0, cx_loop + half_sep)):
                s_mod = (strand_dir * scroll_px) % pitch
                yc = y_top_l + s_mod
                idx = int(math.floor((strand_dir * scroll_px) / pitch))
                while yc < y_bot_l - 3.0:
                    ix_s, iy_s = int(round(x_s)), int(round(yc))
                    c_rim = _cobalt_rim(x_s, yc)
                    if (idx % 2) == 0:
                        self.pg.draw.ellipse(surf, iron, self.pg.Rect(ix_s - 2, iy_s - 3, 4, 6), 1)
                    else:
                        self.pg.draw.line(surf, iron_hi, (ix_s, iy_s - 3), (ix_s, iy_s + 3), 2)
                    r_dx = furn_dir if furn_dir != 0 else (1 if strand_dir > 0 else -1)
                    self.pg.draw.line(
                        surf, c_rim, (ix_s + r_dx, iy_s - 2), (ix_s + r_dx, iy_s + 2), 1
                    )
                    yc += pitch
                    idx += 1
            # Bottom catenary U-bend connecting the two hand-chain strands
            bot_rect = self.pg.Rect(
                int(round(cx_loop - half_sep)),
                int(round(y_bot_l - half_sep * 2.0)),
                int(round(half_sep * 2.0)),
                int(round(half_sep * 2.0)),
            )
            self.pg.draw.arc(surf, iron_hi, bot_rect, math.pi, math.tau, 2)
            self.pg.draw.arc(surf, _cobalt_rim(cx_loop, y_bot_l), bot_rect, math.pi, math.tau, 1)

        trolley_rim = _cobalt_rim(float(tx), float(rail_y))
        self.last_hoist_upper_rim = trolley_rim
        latch_rim = _prox_rim(hoist.hook_x, float(ly))

        # 1) Roof-mounted geared I-beam trolley carriage + rotating flanged trolley wheels
        # Crisp dark cobalt/slate lower flange rail reflection seated under the trolley wheels
        self.pg.draw.line(
            surf,
            trolley_rim,
            (max(0, tx - 44), rail_y + 2),
            (min(self.world_w - 1, tx + 44), rail_y + 2),
            2,
        )
        trolley_body = self.pg.Rect(tx - 28, rail_y - 9, 56, 20)
        self.pg.draw.rect(surf, iron, trolley_body, border_radius=3)
        self.pg.draw.rect(surf, trolley_rim, trolley_body, 1, border_radius=3)

        # Twin geared trolley wheels rolling along the overhead I-beam flange (coupled to trolley_x)
        w_ang = hoist.trolley_wheel_angle_rad
        for wx in (tx - 15, tx + 15):
            wy = rail_y - 3
            self.pg.draw.circle(surf, (19, 18, 23), (wx, wy), int(TROLLEY_WHEEL_RADIUS_PX))
            self.pg.draw.circle(surf, trolley_rim, (wx, wy), int(TROLLEY_WHEEL_RADIUS_PX), 1)
            for spoke_off in (0.0, math.pi * 0.5):
                sa = w_ang + spoke_off
                sp_x = int(round(math.cos(sa) * 4.5))
                sp_y = int(round(math.sin(sa) * 4.5))
                self.pg.draw.line(
                    surf, trolley_rim, (wx - sp_x, wy - sp_y), (wx + sp_x, wy + sp_y), 1
                )

        # 2) Trolley travel hand-chain wheel & loop (left side, coupled to horizontal velocity)
        th_x = float(tx - 24)
        th_y = rail_y + 7
        self.pg.draw.circle(surf, iron, (int(th_x), th_y), 5)
        self.pg.draw.circle(surf, trolley_rim, (int(th_x), th_y), 5, 1)
        th_ang = hoist.trolley_hand_chain_px / 5.0
        self.pg.draw.line(
            surf,
            trolley_rim,
            (int(round(th_x - math.cos(th_ang) * 4)), int(round(th_y - math.sin(th_ang) * 4))),
            (int(round(th_x + math.cos(th_ang) * 4)), int(round(th_y + math.sin(th_ang) * 4))),
            1,
        )
        _draw_hand_chain_loop(
            th_x, float(th_y + 4), 74.0, hoist.trolley_hand_chain_px, half_sep=3.5
        )

        # 3) Chain-block hoist drum, ratchet brake pawl, hoist hand-chain & slack chain bag
        block_rect = self.pg.Rect(tx - 13, rail_y + 9, 26, 16)
        self.pg.draw.rect(surf, iron, block_rect, border_radius=4)
        self.pg.draw.rect(surf, trolley_rim, block_rect, 1, border_radius=4)
        # Brake/ratchet lock pawl indicator (locks cleanly during hold phases)
        pawl_col = trolley_rim if hoist.brake_locked else (42, 48, 60)
        self.pg.draw.rect(surf, pawl_col, self.pg.Rect(tx - 4, rail_y + 12, 8, 4), border_radius=1)

        # Hoist hand-chain sprocket & loop (right side: scrolls on lift/lower, freezes on hold)
        hh_x = float(tx + 22)
        hh_y = rail_y + 14
        self.pg.draw.circle(surf, iron, (int(hh_x), hh_y), 6)
        self.pg.draw.circle(surf, trolley_rim, (int(hh_x), hh_y), 6, 1)
        hh_ang = hoist.hoist_hand_chain_px / 5.5
        for spoke_off in (0.0, math.pi * 0.5):
            sa = hh_ang + spoke_off
            sx = int(round(math.cos(sa) * 4.5))
            sy = int(round(math.sin(sa) * 4.5))
            self.pg.draw.line(
                surf, trolley_rim, (int(hh_x) - sx, hh_y - sy), (int(hh_x) + sx, hh_y + sy), 1
            )
        _draw_hand_chain_loop(hh_x, float(hh_y + 5), 88.0, hoist.hoist_hand_chain_px, half_sep=4.0)

        # Slack chain bag beside chain block: fills when hook rises, pays out when hook lowers
        bag_x = tx - 14
        bag_top = rail_y + 19
        bag_h = int(round(14.0 + 24.0 * hoist.slack_bag_fill))
        bag_w = int(round(12.0 + 10.0 * hoist.slack_bag_fill))
        bag_rim = _cobalt_rim(float(bag_x), float(bag_top + bag_h * 0.5))
        bag_pts = [
            (bag_x - 5, bag_top),
            (bag_x + 5, bag_top),
            (bag_x + bag_w // 2, bag_top + bag_h - 4),
            (bag_x + bag_w // 3, bag_top + bag_h),
            (bag_x - bag_w // 3, bag_top + bag_h),
            (bag_x - bag_w // 2, bag_top + bag_h - 4),
        ]
        self.pg.draw.polygon(surf, bag_col, bag_pts)
        self.pg.draw.polygon(surf, iron_hi, bag_pts, 1)
        # Furnace-facing rim on the slack chain bag & coiled chain links visible near the bag rim
        rim_e0, rim_e1 = (bag_pts[1], bag_pts[2]) if furn_dir >= 0 else (bag_pts[0], bag_pts[5])
        self.pg.draw.line(surf, bag_rim, rim_e0, rim_e1, 1)
        n_coils = int(round(1 + 4 * hoist.slack_bag_fill))
        for c_i in range(n_coils):
            cy_c = bag_top + 3 + int(round((c_i / max(1.0, float(n_coils))) * (bag_h - 8)))
            self.pg.draw.line(surf, bag_rim, (bag_x - 3, cy_c), (bag_x + 3, cy_c), 1)

        # 4) Twin scrolling load chains: dark cobalt/slate upper hardware, warm glow only low
        chain_top = float(rail_y + 18)
        chain_bot = float(max(chain_top + 10.0, float(ly) - 6.0))
        chain_span = chain_bot - chain_top
        upper_cut = float(self._fy) - float(self.world_h) * 0.10
        link_pitch = 10.0
        scroll_mod = (-hoist.chain_travel_px) % link_pitch

        for side_s in (-10, 10):
            y_cur = chain_top + scroll_mod
            link_idx = int(math.floor((-hoist.chain_travel_px) / link_pitch))
            while y_cur < chain_bot:
                frac = float(np.clip((y_cur - chain_top) / max(1.0, chain_span), 0.0, 1.0))
                cx_f = float(tx + side_s) + sway * (frac**1.35)
                cx_k, cy_k = int(round(cx_f)), int(round(y_cur))
                c_cool = _cobalt_rim(cx_f, y_cur)
                if y_cur <= upper_cut:
                    l_rim = c_cool
                else:
                    warm_span = max(24.0, float(self._fy) - upper_cut)
                    warm_w = _smoothstep((y_cur - upper_cut) / warm_span)
                    c_warm = _prox_rim(cx_f, y_cur)
                    l_rim = (
                        int(round(c_cool[0] * (1.0 - warm_w) + c_warm[0] * warm_w)),
                        int(round(c_cool[1] * (1.0 - warm_w) + c_warm[1] * warm_w)),
                        int(round(c_cool[2] * (1.0 - warm_w) + c_warm[2] * warm_w)),
                    )
                is_face_link = (link_idx % 2) == 0
                if is_face_link:
                    self.pg.draw.ellipse(surf, iron, self.pg.Rect(cx_k - 3, cy_k - 5, 6, 10), 2)
                else:
                    self.pg.draw.line(surf, iron_hi, (cx_k, cy_k - 5), (cx_k, cy_k + 5), 3)
                # Consistent reflection on BOTH chains facing furnace & scrolling with each link
                r_off = (-2 if side_s > 0 else 2) if furn_dir == 0 else (2 * furn_dir)
                rx_k = cx_k + r_off
                self.pg.draw.line(surf, l_rim, (rx_k, cy_k - 3), (rx_k, cy_k + 3), 1)
                y_cur += link_pitch
                link_idx += 1

        # 5) Heavy spreader crossbar & articulated scissor-jaw billet latch (unified coordinates)
        lx = int(round(hoist.hook_x))
        self.pg.draw.rect(surf, iron, self.pg.Rect(lx - 18, ly - 8, 36, 12), border_radius=2)
        self.pg.draw.line(surf, latch_rim, (lx - 17, ly + 4), (lx + 17, ly + 4), 2)

        jaw_spread = int(round(hoist.jaw_spread_px))
        jaw_drop = int(round(hoist.jaw_drop_px))
        for side_s in (-1, 1):
            p_top = (lx + side_s * 6, ly + 2)
            p_knuckle = (lx + side_s * (jaw_spread + 6), ly + jaw_drop // 2)
            p_tip = (lx + side_s * jaw_spread, ly + jaw_drop)
            self.pg.draw.line(surf, iron, p_top, p_knuckle, 5)
            self.pg.draw.line(surf, iron, p_knuckle, p_tip, 5)
            self.pg.draw.line(surf, latch_rim, p_knuckle, p_tip, 1)

        # 6) Carried iron billet/ingot drawn strictly at unified (payload_x, payload_y)
        if hoist.carrying_billet:
            bw, bh = HOIST_BILLET_W, HOIST_BILLET_H
            bx = int(round(hoist.payload_x - bw * 0.5))
            by_bot = int(round(hoist.payload_y))
            by = by_bot - bh
            b_pts = [(bx, by_bot), (bx + bw, by_bot), (bx + bw - 4, by), (bx + 4, by)]
            ingot_prox = furnace_proximity_at(
                hoist.payload_x,
                hoist.payload_y,
                fx_world,
                fy_world,
                self.world_w * 0.34,
                self.world_h * 0.42,
            )
            bh_v = float(np.clip(ingot_prox * (0.30 + 0.70 * heat), 0.05, 1.0))
            b_col = (
                int(np.clip(12 + 162 * bh_v, 8, 240)),
                int(np.clip(10 + 74 * (bh_v**1.25), 7, 175)),
                int(np.clip(12 + 22 * (bh_v**1.60), 8, 82)),
            )
            ingot_rim = _prox_rim(hoist.payload_x, hoist.payload_y)
            self.pg.draw.polygon(surf, b_col, b_pts)
            self.pg.draw.polygon(surf, ingot_rim, b_pts, 2)

    def _draw_hoist_dropoff_queue(  # pylint: disable=too-many-arguments,too-many-positional-arguments,too-many-locals
        self,
        surf,
        hoist_queue: tuple[DroppedIngot, ...],
        hoist: HoistState,
        heat: float,
        parallax_x: float,
    ) -> int:
        """Draw persistent unlatched hoist ingots dropping vertically from exact jaw release."""
        if not hoist_queue:
            return 0
        fx = float(self._fx) + parallax_x * 0.42
        mouth_w = int(round(self._core_half_w * 1.46))
        mouth_bot = float(self._fy + int(round(self._core_half_h * 0.56)))
        y_release = hoist.release_y
        y_shelf = mouth_bot + 1.0
        slot_offsets = hoist_slot_offsets(mouth_w)
        bw, bh = HOIST_BILLET_W, HOIST_BILLET_H
        drawn = 0

        for item in hoist_queue:
            if item.alpha <= 0.02:
                continue
            sx_off, sy_off = slot_offsets[item.slot_index % len(slot_offsets)]
            # Strictly vertical gravity drop from exact jaw unlatch X onto matching hearth slot
            bx_c = fx + float(sx_off)
            dp = item.drop_progress
            if dp < 1.0:
                grav = dp * dp
                by_b = y_release + (y_shelf + float(sy_off) - y_release) * grav
            else:
                by_b = y_shelf + float(sy_off)

            glow = float(np.clip(item.heat_glow * (0.38 + 0.62 * heat), 0.05, 1.0))
            body_rgb = (
                int(np.clip(14 + 185 * glow, 10, 245)),
                int(np.clip(11 + 88 * (glow**1.25), 8, 188)),
                int(np.clip(13 + 28 * (glow**1.65), 9, 96)),
            )
            rim_rgb = (
                int(np.clip(40 + 215 * glow, 18, 255)),
                int(np.clip(22 + 156 * (glow**1.12), 12, 232)),
                int(np.clip(14 + 70 * (glow**1.50), 8, 140)),
            )
            a_u8 = int(np.clip(round(item.alpha * 255.0), 0, 255))
            ingot_surf = self.pg.Surface((bw + 4, bh + 4), self.pg.SRCALPHA)
            pts = [(2, bh + 1), (bw + 2, bh + 1), (bw - 2, 2), (6, 2)]
            self.pg.draw.polygon(ingot_surf, (*body_rgb, a_u8), pts)
            self.pg.draw.polygon(ingot_surf, (*rim_rgb, a_u8), pts, 2)
            surf.blit(ingot_surf, (int(round(bx_c - (bw + 4) * 0.5)), int(round(by_b - bh - 1))))
            drawn += 1
        return drawn

    def _draw_smith_bot_and_anvil(  # pylint: disable=too-many-arguments,too-many-positional-arguments,too-many-locals,too-many-statements,too-many-branches
        self,
        surf,
        t_sec: float,
        bar_f: float,
        beat_1x: float,
        heat: float,
        bass_rms: float,
        pads_rms: float,
        high_flux: float,
        in_breakdown: bool,
        p2_x: int,
        rack_queue: tuple[DroppedIngot, ...],
    ) -> tuple[BotRigTelemetry, SmithCycleState]:
        """Render left track-bot executing 4-stage cycle + persistent floor output rack queue."""
        deck_y = self._floor_y + 4
        smith_st = compute_smith_cycle(bar_f, t_sec, in_breakdown=in_breakdown)

        # Heavy anvil + persistent multi-slot finished-billet output rack beside anvil
        anvil_x = int(self.world_w * 0.305) + p2_x
        anvil_y = deck_y - self.sprites.anvil_prop.height
        self._blit_silhouette_with_rim(
            surf, self.sprites.anvil_prop, anvil_x, anvil_y, rim_strength=heat * 0.92
        )
        # Cast-iron floor drop-off rack between anvil and furnace base (holds up to 4 billets)
        rack_x = anvil_x + 64
        rack_y = deck_y - 16
        slate_c = (
            int(np.clip(28 + 18 * pads_rms, 22, 54)),
            int(np.clip(40 + 26 * pads_rms, 30, 74)),
            int(np.clip(62 + 38 * pads_rms, 44, 108)),
        )
        self.pg.draw.rect(surf, (10, 10, 14), self.pg.Rect(rack_x - 20, rack_y, 40, 15))
        self.pg.draw.line(surf, slate_c, (rack_x - 20, rack_y), (rack_x + 20, rack_y), 1)
        # Render persistent dropped billets cooling & fading smoothly in capped rack queue
        rack_slots = ((-9, -5), (9, -5), (-7, -12), (7, -12))
        for item in rack_queue:
            if item.alpha <= 0.02:
                continue
            rx_o, ry_o = rack_slots[item.slot_index % len(rack_slots)]
            drop_off = (1.0 - item.drop_progress) * 4.0
            q_heat = float(np.clip(item.heat_glow * (0.45 + 0.55 * heat), 0.04, 1.0))
            q_col = (
                int(np.clip(24 + 215 * q_heat, 14, 245)),
                int(np.clip(14 + 140 * (q_heat**1.28), 10, 200)),
                int(np.clip(12 + 52 * (q_heat**1.70), 10, 110)),
            )
            q_rim = (
                int(np.clip(42 + 210 * q_heat, 22, 255)),
                int(np.clip(26 + 150 * (q_heat**1.15), 16, 225)),
                int(np.clip(18 + 68 * (q_heat**1.55), 14, 130)),
            )
            a_u8 = int(np.clip(round(item.alpha * 255.0), 0, 255))
            b_surf = self.pg.Surface((22, 7), self.pg.SRCALPHA)
            self.pg.draw.rect(b_surf, (*q_col, a_u8), self.pg.Rect(0, 0, 22, 7), border_radius=2)
            self.pg.draw.line(b_surf, (*q_rim, a_u8), (2, 1), (19, 1), 1)
            surf.blit(
                b_surf,
                (int(rack_x + rx_o - 11), int(round(rack_y + ry_o - drop_off))),
            )

        # Compute workpiece (billet) position across the 4 stages (lands cleanly on next rack slot!)
        cur_cycle = max(0, int(math.floor((float(bar_f) - 1.0) / SMITH_CYCLE_BARS)))
        next_rx_o, next_ry_o = rack_slots[cur_cycle % len(rack_slots)]
        anvil_wp_x, anvil_wp_y = float(anvil_x + 38), float(anvil_y + 7)
        stack_wp_x = float(int(self.world_w * 0.105) + p2_x + self.sprites.ingot_stack.width * 0.55)
        stack_wp_y = float(deck_y - self.sprites.ingot_stack.height + 6)
        rack_wp_x, rack_wp_y = float(rack_x + next_rx_o), float(rack_y + next_ry_o + 3)

        if smith_st.billet_pos_u < 0.0:
            frac = min(1.0, abs(smith_st.billet_pos_u))
            wp_x = anvil_wp_x + (stack_wp_x - anvil_wp_x) * frac
            wp_y = anvil_wp_y + (stack_wp_y - anvil_wp_y) * frac - smith_st.billet_lift_px
        else:
            frac = min(1.0, smith_st.billet_pos_u)
            wp_x = anvil_wp_x + (rack_wp_x - anvil_wp_x) * frac
            wp_y = anvil_wp_y + (rack_wp_y - anvil_wp_y) * frac - smith_st.billet_lift_px

        # Draw workpiece billet (glowing orange when forged, darker iron when freshly fetched)
        wp_heat = float(np.clip(smith_st.billet_heat * (0.35 + 0.65 * heat), 0.12, 1.0))
        wp_col = (
            int(np.clip(32 + 220 * wp_heat, 0, 255)),
            int(np.clip(14 + 165 * (wp_heat**1.25), 0, 255)),
            int(np.clip(10 + 78 * (wp_heat**1.75), 0, 255)),
        )
        self.pg.draw.rect(
            surf, wp_col, self.pg.Rect(int(wp_x - 14), int(wp_y - 4), 28, 7), border_radius=2
        )

        # Articulated multi-pivot left track-bot (crawls left to fetch fresh billets!)
        bot_cx = float(int(self.world_w * 0.215) + p2_x) + smith_st.bot_x_offset
        tread_phase = smith_st.tread_scroll
        torso_yaw = smith_st.torso_yaw_bias + math.sin(beat_1x * math.pi * 0.25) * (
            0.18 if in_breakdown else 0.42
        )
        width_scale = 0.94 + 0.12 * math.cos(torso_yaw)
        yaw_shift = 6.0 * math.sin(torso_yaw)
        bob_y = (0.7 if in_breakdown else 1.4 + 2.4 * bass_rms) * math.sin(beat_1x * math.pi)

        rim_c = (
            int(np.clip(60 + 195 * heat, 0, 255)),
            int(np.clip(24 + 128 * heat, 0, 255)),
            int(np.clip(10 + 48 * heat, 0, 255)),
        )
        body = (11, 11, 14, 255)
        seam = (19, 18, 22, 255)

        # 1) Scrolling caterpillar treads synced to actual crawl travel
        _draw_scrolling_treads(
            self.pg,
            surf,
            bot_cx,
            float(deck_y - 2),
            78.0,
            22.0,
            tread_phase,
            rim_c,
            rim_side=1,
            slate_col=slate_c,
        )

        # 2) Hydraulic waist & yaw-modulated torso chassis
        hip_y = float(deck_y - 24)
        torso_w = 50.0 * width_scale
        torso_h = 46.0
        tx_l = bot_cx - torso_w * 0.52 + yaw_shift * 0.35
        tx_r = bot_cx + torso_w * 0.48 + yaw_shift * 0.35
        ty_b = hip_y - 14.0 + bob_y * 0.4
        ty_t = ty_b - torso_h
        waist_pts = [
            (int(bot_cx - 18), int(hip_y)),
            (int(bot_cx + 18), int(hip_y)),
            (int(bot_cx + 14 + yaw_shift * 0.3), int(ty_b + 2)),
            (int(bot_cx - 14 + yaw_shift * 0.3), int(ty_b + 2)),
        ]
        self.pg.draw.polygon(surf, body, waist_pts)
        self.pg.draw.line(surf, slate_c, waist_pts[0], waist_pts[3], 1)
        torso_pts = [
            (int(tx_l), int(ty_b)),
            (int(tx_r), int(ty_b)),
            (int(tx_r + 6), int(ty_t + 4)),
            (int(tx_l + 6), int(ty_t)),
            (int(tx_l - 4), int(ty_t + 18)),
        ]
        self.pg.draw.polygon(surf, body, torso_pts)
        self.pg.draw.line(surf, rim_c, torso_pts[1], torso_pts[2], 2)
        self.pg.draw.line(surf, rim_c, torso_pts[2], torso_pts[3], 1)
        # Subtle cool slate/cobalt inner-bevel rim ticks on distant back silhouette edges
        self.pg.draw.line(surf, slate_c, torso_pts[0], torso_pts[4], 1)
        self.pg.draw.line(surf, slate_c, torso_pts[4], torso_pts[3], 1)
        pack_rect = self.pg.Rect(int(tx_l - 16), int(ty_t + 6), 16, 30)
        self.pg.draw.rect(surf, body, pack_rect, border_radius=3)
        self.pg.draw.line(
            surf,
            slate_c,
            (pack_rect.left + 1, pack_rect.top + 2),
            (pack_rect.left + 1, pack_rect.bottom - 3),
            1,
        )
        self.pg.draw.rect(surf, seam, self.pg.Rect(int(tx_l - 8), int(ty_t - 12), 5, 20))

        # 3) Articulated unlit head block rotating smoothly to follow active task (ZERO lamps!)
        beat_frac = beat_1x % 1.0
        if not smith_st.forging_active:
            lift_u = 0.72 if smith_st.stage in ("clear_aside", "fetch_next") else 0.42
            strike_impact = 0.0
        else:
            if beat_frac < 0.14:
                lift_u = _smoothstep(beat_frac / 0.14) * 0.15
                strike_impact = 1.0 - (beat_frac / 0.14)
            elif beat_frac < 0.80:
                lift_u = 0.15 + 0.85 * _smoothstep((beat_frac - 0.14) / 0.66)
                strike_impact = 0.0
            else:
                lift_u = 1.0 - _smoothstep((beat_frac - 0.80) / 0.20)
                strike_impact = _smoothstep((beat_frac - 0.90) / 0.10)

        head_angle = -0.20 + 0.28 * (1.0 - lift_u) + 0.14 * math.sin(torso_yaw)
        neck_x, neck_y = bot_cx + 4.0 + yaw_shift * 0.65, ty_t - 2.0
        ca, sa = math.cos(head_angle), math.sin(head_angle)
        head_local = [(-14.0, 2.0), (14.0, 2.0), (16.0, -14.0), (-6.0, -18.0), (-15.0, -10.0)]
        head_pts = [
            (int(round(neck_x + lx * ca - ly * sa)), int(round(neck_y + lx * sa + ly * ca)))
            for lx, ly in head_local
        ]
        self.pg.draw.polygon(surf, body, head_pts)
        self.pg.draw.line(surf, rim_c, head_pts[1], head_pts[2], 2)
        self.pg.draw.line(surf, rim_c, head_pts[2], head_pts[3], 1)
        self.pg.draw.line(surf, slate_c, head_pts[0], head_pts[4], 1)
        self.pg.draw.line(surf, slate_c, head_pts[4], head_pts[3], 1)

        # 4) Back/Support Arm (Shoulder -> Elbow -> Wrist -> Tongs tracking billet across stages!)
        reaching_left = wp_x < bot_cx
        sh_tongs = (tx_l + 6.0, ty_t + 16.0) if reaching_left else (tx_r - 6.0, ty_t + 16.0)
        tongs_off_x = 24.0 if reaching_left else -32.0
        tongs_wrist_target = (wp_x + tongs_off_x, wp_y - 10.0)
        el_tongs, wr_tongs = solve_two_bone_ik(
            sh_tongs,
            tongs_wrist_target,
            len_upper=28.0,
            len_fore=26.0,
            bend_sign=-1.0 if reaching_left else 1.0,
        )
        _draw_limb_segment(
            self.pg, surf, sh_tongs, el_tongs, 7.0, body, rim_c, rim_side=1, slate_col=slate_c
        )
        _draw_limb_segment(
            self.pg, surf, el_tongs, wr_tongs, 6.0, body, rim_c, rim_side=1, slate_col=slate_c
        )
        w_t0 = (int(wr_tongs[0]), int(wr_tongs[1]))
        w_t1 = (int(wr_tongs[0]), int(wr_tongs[1]) + 2)
        grip_x = int(wp_x + (6 if reaching_left else -6))
        self.pg.draw.line(surf, (16, 15, 19), w_t0, (grip_x, int(wp_y - 2)), 3)
        self.pg.draw.line(surf, rim_c, w_t1, (grip_x, int(wp_y + 2)), 2)

        # 5) Front/Strike Arm (Hammer parked cleanly during clear/fetch, strikes anvil in forge!)
        sh_ham = (tx_r - 12.0, ty_t + 12.0)
        if smith_st.forging_active or smith_st.stage == "place_resume":
            ham_tip = (anvil_wp_x - 20.0 * lift_u, (anvil_wp_y - 4.0) - 48.0 * lift_u)
            handle_ang = math.pi + 0.18 - 0.95 * lift_u
        else:
            # Parked safe upright carry while tongs move finished/fresh billets
            ham_tip = (tx_r + 14.0, ty_t - 28.0)
            handle_ang = math.pi * 0.68
        wr_target = (
            ham_tip[0] + math.cos(handle_ang) * 28.0,
            ham_tip[1] + math.sin(handle_ang) * 28.0,
        )
        el_ham, wr_ham = solve_two_bone_ik(
            sh_ham, wr_target, len_upper=32.0, len_fore=30.0, bend_sign=-1.0
        )
        _draw_limb_segment(
            self.pg, surf, sh_ham, el_ham, 8.5, body, rim_c, rim_side=1, slate_col=slate_c
        )
        _draw_limb_segment(
            self.pg, surf, el_ham, wr_ham, 7.0, body, rim_c, rim_side=1, slate_col=slate_c
        )

        actual_tip = (
            wr_ham[0] - math.cos(handle_ang) * 28.0,
            wr_ham[1] - math.sin(handle_ang) * 28.0,
        )
        h_p0 = (int(wr_ham[0]), int(wr_ham[1]))
        h_p1 = (int(actual_tip[0]), int(actual_tip[1]))
        self.pg.draw.line(surf, (22, 18, 20), h_p0, h_p1, 4)
        h_dx, h_dy = actual_tip[0] - wr_ham[0], actual_tip[1] - wr_ham[1]
        h_len = max(1e-4, math.hypot(h_dx, h_dy))
        ux, uy = h_dx / h_len, h_dy / h_len
        px_n, py_n = -uy, ux
        head_rect_pts = [
            (int(actual_tip[0] - ux * 5 + px_n * 9), int(actual_tip[1] - uy * 5 + py_n * 9)),
            (int(actual_tip[0] + ux * 6 + px_n * 9), int(actual_tip[1] + uy * 6 + py_n * 9)),
            (int(actual_tip[0] + ux * 6 - px_n * 9), int(actual_tip[1] + uy * 6 - py_n * 9)),
            (int(actual_tip[0] - ux * 5 - px_n * 9), int(actual_tip[1] - uy * 5 - py_n * 9)),
        ]
        self.pg.draw.polygon(surf, body, head_rect_pts)
        self.pg.draw.line(surf, rim_c, head_rect_pts[1], head_rect_pts[2], 2)

        # Anvil impact spark burst + hot scale steam puff on active forge hammer strikes!
        if strike_impact > 0.08 and smith_st.forging_active:
            burst_r = (1.0 - strike_impact) * (1.0 + 0.55 * high_flux)
            for k in range(self._anvil_sp_ang.shape[0]):
                ang = float(self._anvil_sp_ang[k])
                dist_k = float(self._anvil_sp_spd[k]) * (0.25 + burst_r)
                sx_k = int(round(anvil_wp_x + math.cos(ang) * dist_k))
                sy_k = int(round(anvil_wp_y + math.sin(ang) * dist_k + 6.0 * (burst_r**2)))
                if 2 <= sx_k < self.world_w - 2 and 2 <= sy_k < self.world_h - 2:
                    sc = (
                        255,
                        int(np.clip(165 + 80 * strike_impact, 0, 255)),
                        int(np.clip(70 + 120 * strike_impact, 0, 255)),
                    )
                    sp_tail = (int(sx_k - math.cos(ang) * 4), int(sy_k - math.sin(ang) * 4))
                    self.pg.draw.line(surf, sc, (sx_k, sy_k), sp_tail, 1)

        contact_dist = math.hypot(actual_tip[0] - anvil_wp_x, actual_tip[1] - anvil_wp_y)
        pose = BotRigTelemetry(
            name="smith_left",
            tread_phase=tread_phase,
            torso_width_scale=width_scale,
            head_angle_rad=head_angle,
            shoulder_xy=sh_ham,
            elbow_xy=el_ham,
            wrist_xy=wr_ham,
            tool_tip_xy=actual_tip,
            workpiece_xy=(anvil_wp_x, anvil_wp_y),
            contact_dist_px=contact_dist,
            strike_impact=strike_impact,
        )
        return pose, smith_st

    def _draw_tender_bot_right(  # pylint: disable=too-many-arguments,too-many-positional-arguments,too-many-locals,too-many-statements
        self,
        surf,
        t_sec: float,
        beat_1x: float,
        heat: float,
        bass_rms: float,
        pads_rms: float,
        in_breakdown: bool,
        p2_x: int,
        trough_contact_xy: tuple[float, float],
    ) -> BotRigTelemetry:
        """Render articulated right crucible/trough tender track-bot (zero head lamps)."""
        deck_y = self._floor_y + 4
        bot_cx = float(int(self.world_w * 0.725) + p2_x)
        tread_phase = (-t_sec * (0.035 if in_breakdown else 0.14)) % 1.0
        torso_yaw = math.sin(beat_1x * math.pi * 0.25 + 1.2) * (0.20 if in_breakdown else 0.80)
        width_scale = 0.95 + 0.12 * math.cos(torso_yaw)
        yaw_shift = -4.5 * math.sin(torso_yaw)
        bob_y = (0.7 if in_breakdown else 1.4 + 2.2 * bass_rms) * math.cos(beat_1x * math.pi)

        rim_c = (
            int(np.clip(58 + 195 * heat, 0, 255)),
            int(np.clip(22 + 124 * heat, 0, 255)),
            int(np.clip(10 + 46 * heat, 0, 255)),
        )
        slate_c = (
            int(np.clip(28 + 18 * pads_rms, 22, 54)),
            int(np.clip(40 + 26 * pads_rms, 30, 74)),
            int(np.clip(62 + 38 * pads_rms, 44, 108)),
        )
        body = (10, 10, 13, 255)
        seam = (18, 17, 21, 255)

        # 1) Scrolling caterpillar treads (rim facing left toward furnace, cool slate back bevel)
        _draw_scrolling_treads(
            self.pg,
            surf,
            bot_cx,
            float(deck_y - 2),
            84.0,
            23.0,
            tread_phase,
            rim_c,
            rim_side=-1,
            slate_col=slate_c,
        )

        # 2) Yaw-modulated heavy foundry tender torso
        hip_y = float(deck_y - 25)
        torso_w = 56.0 * width_scale
        torso_h = 48.0
        tx_l = bot_cx - torso_w * 0.50 + yaw_shift * 0.35
        tx_r = bot_cx + torso_w * 0.50 + yaw_shift * 0.35
        ty_b = hip_y - 14.0 + bob_y * 0.4
        ty_t = ty_b - torso_h
        self.pg.draw.rect(surf, body, self.pg.Rect(int(bot_cx - 20), int(ty_b), 40, 16))
        self.pg.draw.line(
            surf, slate_c, (int(bot_cx + 19), int(ty_b)), (int(bot_cx + 19), int(ty_b + 14)), 1
        )
        torso_pts = [
            (int(tx_l), int(ty_b)),
            (int(tx_r), int(ty_b)),
            (int(tx_r + 4), int(ty_t + 10)),
            (int(tx_l + 6), int(ty_t)),
            (int(tx_l - 4), int(ty_t + 16)),
        ]
        self.pg.draw.polygon(surf, body, torso_pts)
        self.pg.draw.line(surf, rim_c, torso_pts[0], torso_pts[4], 2)
        self.pg.draw.line(surf, rim_c, torso_pts[4], torso_pts[3], 2)
        # Subtle cool slate/cobalt inner-bevel rim ticks on outer right silhouette edge
        self.pg.draw.line(surf, slate_c, torso_pts[1], torso_pts[2], 1)
        self.pg.draw.line(surf, slate_c, torso_pts[2], torso_pts[3], 1)
        self.pg.draw.rect(surf, seam, self.pg.Rect(int(tx_r - 4), int(ty_t - 14), 6, 22))
        self.pg.draw.line(
            surf, slate_c, (int(tx_r + 1), int(ty_t - 13)), (int(tx_r + 1), int(ty_t + 6)), 1
        )

        # 3) Articulated unlit head cowl rotating toward the molten trough (ZERO lamps!)
        skim_phase = 0.5 + 0.5 * math.sin(beat_1x * math.pi * 0.5)
        head_angle = 0.18 - 0.24 * skim_phase + 0.08 * math.sin(torso_yaw)
        neck_x, neck_y = bot_cx - 4.0 + yaw_shift * 0.6, ty_t - 2.0
        ca, sa = math.cos(head_angle), math.sin(head_angle)
        head_local = [(-16.0, 2.0), (14.0, 2.0), (14.0, -14.0), (-8.0, -17.0), (-17.0, -9.0)]
        head_pts = [
            (int(round(neck_x + lx * ca - ly * sa)), int(round(neck_y + lx * sa + ly * ca)))
            for lx, ly in head_local
        ]
        self.pg.draw.polygon(surf, body, head_pts)
        self.pg.draw.line(surf, rim_c, head_pts[0], head_pts[4], 2)
        self.pg.draw.line(surf, rim_c, head_pts[4], head_pts[3], 1)
        self.pg.draw.line(surf, slate_c, head_pts[1], head_pts[2], 1)
        self.pg.draw.line(surf, slate_c, head_pts[2], head_pts[3], 1)

        # 4) Articulated Shoulder -> Elbow -> Wrist -> Long Crucible Tongs aligned to molten trough
        sh_xy = (tx_l + 8.0, ty_t + 16.0)
        tx_wp, ty_wp = trough_contact_xy
        tip_target = (
            tx_wp + 6.0 * (1.0 - skim_phase),
            ty_wp - 6.0 * skim_phase,
        )
        wr_target = (
            tip_target[0] + 58.0,
            tip_target[1] - 16.0 - 8.0 * skim_phase,
        )
        el_xy, wr_xy = solve_two_bone_ik(
            sh_xy, wr_target, len_upper=32.0, len_fore=30.0, bend_sign=1.0
        )
        _draw_limb_segment(
            self.pg, surf, sh_xy, el_xy, 8.0, body, rim_c, rim_side=-1, slate_col=slate_c
        )
        _draw_limb_segment(
            self.pg, surf, el_xy, wr_xy, 6.5, body, rim_c, rim_side=-1, slate_col=slate_c
        )

        # Long crucible tongs / skimmer shaft extending from wrist right to molten trough contact
        t_p0 = (int(wr_xy[0]), int(wr_xy[1]))
        t_p1 = (int(tip_target[0]), int(tip_target[1]))
        self.pg.draw.line(surf, (16, 15, 19), t_p0, t_p1, 4)
        self.pg.draw.line(
            surf,
            rim_c,
            (int(wr_xy[0]), int(wr_xy[1]) - 2),
            (int(tip_target[0]), int(tip_target[1]) - 2),
            2,
        )
        # Tongs gripping jaws catching bright molten heat at trough surface
        self.pg.draw.line(
            surf,
            rim_c,
            (int(tip_target[0] + 4), int(tip_target[1] - 5)),
            (int(tip_target[0] - 8), int(tip_target[1] + 2)),
            2,
        )
        self.pg.draw.line(
            surf,
            rim_c,
            (int(tip_target[0] + 4), int(tip_target[1] + 5)),
            (int(tip_target[0] - 8), int(tip_target[1] + 2)),
            2,
        )

        contact_dist = math.hypot(tip_target[0] - tx_wp, tip_target[1] - ty_wp)
        return BotRigTelemetry(
            name="tender_right",
            tread_phase=tread_phase,
            torso_width_scale=width_scale,
            head_angle_rad=head_angle,
            shoulder_xy=sh_xy,
            elbow_xy=el_xy,
            wrist_xy=wr_xy,
            tool_tip_xy=tip_target,
            workpiece_xy=trough_contact_xy,
            contact_dist_px=contact_dist,
            strike_impact=0.0,
        )

    def _draw_furnace_melt_and_sparks(  # pylint: disable=too-many-arguments,too-many-positional-arguments,too-many-locals,too-many-statements
        self,
        surf,
        t_sec: float,
        heat: float,
        beat_pulse_1x: float,
        beat_2x: float,
        high_flux: float,
        charge_flare: float,
        parallax_x: float,
    ) -> int:
        """Draw glowing crucible bath, molten lip, pour stream, filled trough & 1x/2x sparks."""
        fx = self._fx + int(round(parallax_x * 0.42))
        mouth_w = int(round(self._core_half_w * 1.46))
        mouth_top = self._fy - int(round(self._core_half_h * 0.80))
        mouth_bot = self._fy + int(round(self._core_half_h * 0.56))
        eff_heat = float(np.clip(heat + 0.25 * charge_flare, 0.08, 1.0))

        # 1) Warm glowing inner refractory arch rim & cheek highlights
        cheek_col = (
            int(np.clip(58 + 165 * eff_heat, 0, 255)),
            int(np.clip(20 + 96 * eff_heat, 0, 255)),
            int(np.clip(8 + 32 * eff_heat, 0, 255)),
        )
        arch_rx = mouth_w // 2
        arch_ry = int(round(self._core_half_h * 0.56))
        arch_cy = mouth_top + arch_ry + 4
        arch_rect = self.pg.Rect(
            fx - arch_rx - 1, arch_cy - arch_ry - 1, (arch_rx + 1) * 2, (arch_ry + 1) * 2
        )
        self.pg.draw.arc(surf, cheek_col, arch_rect, 0.0, math.pi, 2)
        for side_s in (-1, 1):
            cx_in = fx + side_s * (arch_rx + 1)
            self.pg.draw.line(surf, cheek_col, (cx_in, arch_cy), (cx_in, mouth_bot + 2), 2)

        # 2) Brimming molten metal bath at top of crucible pot & incandescent molten lip
        lip_r = int(np.clip(92 + 163 * eff_heat, 0, 255))
        lip_g = int(np.clip(32 + 178 * (eff_heat**1.12), 0, 255))
        lip_b = int(np.clip(12 + 125 * (eff_heat**1.55), 0, 255))
        hot_core = (
            min(255, lip_r + 24),
            min(255, lip_g + 38),
            min(255, lip_b + 65),
        )
        cruc_w = int(mouth_w * 0.70)
        cruc_top = mouth_bot - 22
        self.pg.draw.ellipse(
            surf,
            (lip_r, lip_g, lip_b),
            self.pg.Rect(fx - cruc_w // 2 + 4, cruc_top - 4, cruc_w - 8, 9),
        )
        self.pg.draw.ellipse(
            surf,
            hot_core,
            self.pg.Rect(fx - cruc_w // 3, cruc_top - 2, (cruc_w * 2) // 3, 5),
        )

        # Glowing molten lip across the pouring apron
        lip_w = int(mouth_w * 1.06)
        lip_y = mouth_bot + 2
        self.pg.draw.line(
            surf,
            (lip_r, lip_g, lip_b),
            (fx - lip_w // 2 + 6, lip_y - 1),
            (fx + lip_w // 2 - 6, lip_y - 1),
            max(2, int(round(2 + 2.5 * eff_heat))),
        )

        # 3) Unmistakable liquid molten-metal pour stream cascading from spout into launder trough!
        trough_y = self._floor_y - 26
        trough_w = int(mouth_w * 0.98)
        stream_w = max(4, int(round(4 + 7 * eff_heat + 1.5 * beat_pulse_1x)))
        stream_top = lip_y + 2
        stream_bot = trough_y + 2
        # Slightly rippling outer orange sheath + white-hot inner molten core
        for sy in range(stream_top, stream_bot, 3):
            wob = int(round(math.sin(sy * 0.24 - t_sec * 16.0) * (0.8 + 1.1 * eff_heat)))
            self.pg.draw.line(
                surf,
                (lip_r, int(lip_g * 0.85), int(lip_b * 0.65)),
                (fx + wob - stream_w // 2, sy),
                (fx + wob + stream_w // 2, sy),
                3,
            )
            inner_w = max(2, stream_w // 2)
            self.pg.draw.line(
                surf,
                hot_core,
                (fx + wob - inner_w // 2, sy),
                (fx + wob + inner_w // 2, sy),
                3,
            )

        # 4) Filled glowing molten launder trough & splash crown at pour impact
        self.pg.draw.rect(
            surf,
            (lip_r, int(lip_g * 0.88), int(lip_b * 0.60)),
            self.pg.Rect(fx - trough_w // 2, trough_y - 2, trough_w, 8),
            border_radius=3,
        )
        self.pg.draw.rect(
            surf,
            hot_core,
            self.pg.Rect(fx - trough_w // 3, trough_y - 1, (trough_w * 2) // 3, 4),
            border_radius=2,
        )
        # Splash crown where liquid metal hits trough
        splash_r = int(round(5 + 9 * eff_heat + 3 * beat_pulse_1x))
        self.pg.draw.ellipse(
            surf,
            hot_core,
            self.pg.Rect(fx - splash_r, trough_y - 4, splash_r * 2, 7),
        )

        # 5) Rising embers (1x) + bright transient spark showers (2x high_flux + charge flare)
        pulse_2x = 0.5 + 0.5 * math.sin(beat_2x * math.pi)
        spark_boost = float(
            np.clip(high_flux * 0.85 + 0.30 * pulse_2x * high_flux + 0.45 * charge_flare, 0.0, 1.0)
        )
        active_count = 0
        rise_h = float(self._core_half_h * 2.45)

        for i in range(self._num_sparks):
            is_2x = bool(self._sp_is_2x[i])
            if is_2x:
                thresh = 0.08 + 0.62 * (float(i - 48) / 68.0)
                if spark_boost * (0.35 + 0.65 * eff_heat) < thresh * 0.45:
                    continue
                spd = float(self._sp_speed[i]) * (1.28 + 0.95 * spark_boost)
            else:
                if eff_heat < 0.14 and (i % 2 == 1):
                    continue
                spd = float(self._sp_speed[i]) * (0.65 + 0.55 * eff_heat)

            u = (float(self._sp_phase[i]) + t_sec * spd) % 1.0
            # Spawn half of sparks from trough splash & half from crucible lip
            y_origin = float(trough_y - 2) if (i % 3 == 0) else float(lip_y - 4)
            px = (
                float(fx)
                + float(self._sp_x0[i]) * (0.55 + 0.62 * u)
                + float(self._sp_drift[i]) * u
                + math.sin(t_sec * float(self._sp_wobble[i]) + float(i)) * (3.0 + 5.0 * u)
            )
            py = y_origin - u * rise_h
            ix, iy = int(round(px)), int(round(py))
            if not (4 <= ix < self.world_w - 4 and 4 <= iy < self.world_h - 4):
                continue

            life = max(0.0, 1.0 - u)
            bright = life * (0.58 + 0.55 * eff_heat + (0.45 * spark_boost if is_2x else 0.0))
            cr = int(np.clip(255.0 * bright, 24, 255))
            cg = int(np.clip((192.0 if is_2x else 138.0) * (bright**1.05), 14, 248))
            cb = int(np.clip((98.0 if is_2x else 38.0) * (bright**1.4), 6, 200))

            if is_2x and spark_boost > 0.24:
                tail = int(round(3.0 + 6.5 * spark_boost * life))
                self.pg.draw.line(surf, (cr, cg, cb), (ix, iy), (ix, iy + tail), 1)
                self.pg.draw.circle(surf, (min(255, cr + 25), min(255, cg + 35), cb), (ix, iy), 1)
            else:
                rad = 2 if (life > 0.55 and eff_heat > 0.55) else 1
                self.pg.draw.circle(surf, (cr, cg, cb), (ix, iy), rad)
            active_count += 1

        return active_count

    def _draw_smoke_and_steam_plumes(  # pylint: disable=too-many-arguments,too-many-positional-arguments,too-many-locals
        self,
        surf,
        t_sec: float,
        heat: float,
        parallax_x: float,
        anvil_wp_xy: tuple[float, float],
        strike_impact: float,
        forging_active: bool,
    ) -> int:
        """Draw subtle translucent smoke/steam plumes rising from furnace/pour & anvil impacts."""
        fx = float(self._fx) + parallax_x * 0.42
        trough_y = float(self._floor_y - 28)
        mouth_top = float(self._fy - int(round(self._core_half_h * 0.72)))
        drawn = 0

        # 1) Subtle furnace mouth & molten pour trough rising smoke/steam plumes
        for i in range(self._num_plumes):
            u = (float(self._pl_phase[i]) + t_sec * float(self._pl_speed[i])) % 1.0
            from_trough = (i % 2) == 0
            y0 = trough_y if from_trough else mouth_top
            rise = 135.0 if from_trough else 155.0
            px = (
                fx
                + float(self._pl_x0[i]) * (0.45 + 0.70 * u)
                + float(self._pl_drift[i]) * u
                + math.sin(t_sec * 1.1 + float(i)) * 7.0 * u
            )
            py = y0 - u * rise
            # Warm furnace-lit smoke near molten mouth, cooling to faint dark rafters smoke
            puff = self._smoke_warm_surf if (u < 0.42 and heat > 0.22) else self._smoke_dark_surf
            pw, ph = puff.get_size()
            scale = 0.65 + 0.85 * u
            sw, sh = max(12, int(round(pw * scale))), max(12, int(round(ph * scale)))
            alpha = int(np.clip(math.sin(u * math.pi) * (120.0 + 95.0 * heat), 12, 210))
            tmp = self.pg.transform.smoothscale(puff, (sw, sh))
            tmp.set_alpha(alpha)
            surf.blit(tmp, (int(round(px - sw * 0.5)), int(round(py - sh * 0.5))))
            drawn += 1

        # 2) Delicate hot-scale steam puffs rising from anvil hammer impacts
        if forging_active and strike_impact > 0.05:
            ax, ay = anvil_wp_xy
            rise_u = 1.0 - strike_impact
            for k in range(3):
                sx = ax + (k - 1) * (10.0 + 14.0 * rise_u)
                sy = ay - 6.0 - (14.0 + 28.0 * rise_u) - k * 4.0
                sw = int(round(22 + 24 * rise_u))
                tmp = self.pg.transform.smoothscale(self._steam_anvil_surf, (sw, sw))
                tmp.set_alpha(int(np.clip(strike_impact * 155.0, 14, 165)))
                surf.blit(tmp, (int(round(sx - sw * 0.5)), int(round(sy - sw * 0.5))))
                drawn += 1

        return drawn

    def _draw_guitar_solo_treatment(  # pylint: disable=too-many-arguments,too-many-positional-arguments,too-many-locals
        self,
        surf,
        t_sec: float,
        bar_f: float,
        beat_2x: float,
        guitar_rms: float,
        high_flux: float,
        parallax_x: float,
    ) -> float:
        """Render Bar 105-112 guitar-solo subtle convection shimmer, embers & flush inner rim."""
        if not 104.5 <= bar_f <= 113.2:
            return 0.0
        fade_in = float(np.clip((bar_f - 104.5) / 0.75, 0.0, 1.0))
        fade_out = float(np.clip((113.2 - bar_f) / 0.75, 0.0, 1.0))
        solo_a = 0.5 * (1.0 - math.cos(math.pi * min(fade_in, fade_out)))
        if solo_a <= 0.02:
            return 0.0

        fx = float(self._fx) + parallax_x * 0.42
        mouth_w = int(round(self._core_half_w * 1.46))
        mouth_top = self._fy - int(round(self._core_half_h * 0.80))
        mouth_bot = self._fy + int(round(self._core_half_h * 0.56))
        cruc_top = mouth_bot - 22
        arch_rx = mouth_w // 2
        arch_ry = int(round(self._core_half_h * 0.56))
        arch_cy = mouth_top + arch_ry + 4
        pulse_2x = 0.5 + 0.5 * math.sin(beat_2x * math.pi)
        accent_raw = (0.35 + 0.65 * guitar_rms) * (0.45 + 0.55 * pulse_2x + 0.45 * high_flux)
        accent_2x = float(np.clip(accent_raw, 0.0, 1.0))

        # 1) Subtle translucent convection heat-shimmer wisps strictly in upper hearth cavity
        # (kept above crucible rim so crucible pot & molten lip stay completely unobstructed)
        shimmer_h = max(24, int(cruc_top - mouth_top - 4))
        shimmer_w = max(24, mouth_w - 8)
        shimmer_surf = self.pg.Surface((shimmer_w, shimmer_h), self.pg.SRCALPHA)
        for w_i in range(5):
            u_col = (w_i + 0.5) / 5.0
            drift_x = math.sin(t_sec * (2.6 + w_i * 0.45) + w_i * 1.7) * (4.0 + 3.0 * guitar_rms)
            cx_w = shimmer_w * (0.18 + 0.64 * u_col) + drift_x
            rise_u = (t_sec * (0.28 + 0.05 * w_i) + w_i * 0.21) % 1.0
            cy_w = shimmer_h * (0.86 - 0.66 * rise_u)
            rad_x = int(round(12 + 8 * math.sin(rise_u * math.pi)))
            rad_y = int(round(14 + 10 * (0.5 + 0.5 * guitar_rms)))
            w_alpha = int(
                np.clip(math.sin(rise_u * math.pi) * solo_a * (14.0 + 20.0 * accent_2x), 0, 42)
            )
            if w_alpha > 2:
                self.pg.draw.ellipse(
                    shimmer_surf,
                    (255, 178, 86, w_alpha),
                    self.pg.Rect(
                        int(round(cx_w - rad_x)),
                        int(round(cy_w - rad_y)),
                        rad_x * 2,
                        rad_y * 2,
                    ),
                )
        surf.blit(shimmer_surf, (int(round(fx - shimmer_w * 0.5)), int(mouth_top + 4)))

        # 2) Delicate rising copper-gold solo embers in upper cavity (2x-coupled, no crossing lines)
        n_solo_embers = 18
        for e_i in range(n_solo_embers):
            e_spd = 0.24 + 0.03 * (e_i % 5) + 0.14 * guitar_rms
            eu = (e_i * 0.137 + t_sec * e_spd) % 1.0
            ex = (
                fx
                + math.sin(e_i * 2.31) * (mouth_w * 0.34)
                + math.sin(t_sec * (3.1 + (e_i % 4)) + e_i) * (3.5 + 3.0 * eu)
            )
            ey = float(cruc_top - 6) - eu * float(shimmer_h + 18)
            ix, iy = int(round(ex)), int(round(ey))
            if not (4 <= ix < self.world_w - 4 and 4 <= iy < self.world_h - 4):
                continue
            e_life = math.sin(eu * math.pi)
            e_b = solo_a * e_life * (0.48 + 0.52 * accent_2x)
            ec = (
                int(np.clip(255 * e_b, 24, 255)),
                int(np.clip(186 * e_b, 16, 240)),
                int(np.clip(92 * e_b, 8, 175)),
            )
            tail = int(round(2.0 + 4.5 * e_life * (0.4 + 0.6 * accent_2x)))
            self.pg.draw.line(surf, ec, (ix, iy), (ix, iy + tail), 1)
            self.pg.draw.circle(
                surf, (min(255, ec[0] + 20), min(255, ec[1] + 25), ec[2]), (ix, iy), 1
            )

        # 3) Clean flush inner-arch rim pulse on 2x beat (strictly flush, zero protruding spikes)
        rim_b = solo_a * (0.30 + 0.60 * accent_2x)
        rim_c = (
            int(np.clip(255 * rim_b, 20, 255)),
            int(np.clip(168 * rim_b, 12, 230)),
            int(np.clip(78 * rim_b, 8, 155)),
        )
        flush_arch = self.pg.Rect(
            int(round(fx - arch_rx - 1)),
            int(round(arch_cy - arch_ry - 1)),
            (arch_rx + 1) * 2,
            (arch_ry + 1) * 2,
        )
        self.pg.draw.arc(surf, rim_c, flush_arch, 0.0, math.pi, 2)

        return float(solo_a)

    def _draw_passby_carrier_rig(  # pylint: disable=too-many-arguments,too-many-positional-arguments,too-many-locals,too-many-statements
        self,
        surf,
        beat: CameraBeat,
        beat_prog: float,
        beat_1x: float,
        eff_heat: float,
        pads_rms: float,
        prop_sway: float,
        parallax_x: float,
    ) -> PassbyCarrierTelemetry:
        """Draw articulated foreground pass-by billet carrier (chamfered hull, bogies, clamps)."""
        facing = 1 if beat.side >= 0 else -1
        span = float(self.world_w) + 340.0
        cx = (
            (-170.0 + span * beat_prog)
            if facing > 0
            else ((self.world_w + 170.0) - span * beat_prog)
        )
        # Grounded squarely on the visible foreground rail deck inside the 1.14x-1.16x passby crop
        base_y = float(self._floor_y + 60) + prop_sway * 0.45
        fx_world = float(self._fx) + parallax_x * 0.42
        fy_world = float(self._fy)

        prox = furnace_proximity_at(
            cx, base_y - 82.0, fx_world, fy_world, self.world_w * 0.48, self.world_h * 0.56
        )
        # Lock foreground pass-by silhouette/rim highlights to cool cobalt/slate across the pass
        # (no orange-to-blue / blue-to-orange edge flips as cx crosses the furnace center)
        rim_g = float(np.clip((0.28 + 0.72 * eff_heat) * (0.35 + 0.65 * prox), 0.12, 1.0))
        cobalt_rim = (
            int(np.clip(34 + 26 * rim_g, 24, 68)),
            int(np.clip(54 + 40 * rim_g, 38, 102)),
            int(np.clip(86 + 62 * rim_g, 62, 158)),
        )
        self.last_passby_rim = cobalt_rim
        slate_c = (
            int(np.clip(26 + 18 * pads_rms, 20, 50)),
            int(np.clip(40 + 26 * pads_rms, 30, 72)),
            int(np.clip(64 + 38 * pads_rms, 48, 108)),
        )
        body = (6, 6, 9, 255)
        recess = (3, 3, 5, 255)
        hub_c = (20, 20, 26, 255)

        def _pt(dx: float, dy: float) -> tuple[int, int]:
            return (int(round(cx + dx * float(facing))), int(round(base_y + dy)))

        def _ptf(dx: float, dy: float) -> tuple[float, float]:
            return (cx + dx * float(facing), base_y + dy)

        # 1) Armored lower tread bed & 5 clearly visible rotating bogie wheels + scrolling cleats
        tread_x0 = int(round(min(cx - 110.0 * facing, cx + 82.0 * facing)))
        tread_w = 192
        tread_h = 38
        tread_y0 = int(round(base_y - tread_h))
        tread_rect = self.pg.Rect(tread_x0, tread_y0, tread_w, tread_h)
        self.pg.draw.rect(surf, body, tread_rect, border_radius=18)
        self.pg.draw.rect(
            surf,
            recess,
            self.pg.Rect(tread_x0 + 12, tread_y0 + 6, tread_w - 24, tread_h - 12),
            border_radius=10,
        )
        # Subtle slate inner-bevel along bogie skirt lip
        self.pg.draw.line(
            surf, slate_c, (tread_x0 + 16, tread_y0 + 5), (tread_x0 + tread_w - 16, tread_y0 + 5), 1
        )
        tread_phase = (beat_prog * 5.2 * float(facing)) % 1.0
        spoke_ang = tread_phase * 2.0 * math.pi
        bogie_dxs = (-84.0, -46.0, -8.0, 28.0, 62.0)
        wy = int(round(base_y - tread_h * 0.5))
        for k, bdx in enumerate(bogie_dxs):
            wx = int(round(cx + bdx * float(facing)))
            rad = 10 if k in (0, 4) else 11
            self.pg.draw.circle(surf, body, (wx, wy), rad)
            self.pg.draw.circle(surf, hub_c, (wx, wy), rad - 1, 1)
            self.pg.draw.circle(surf, slate_c, (wx, wy), 4, 1)
            sx = int(round(math.cos(spoke_ang + k * 0.65) * (rad - 3)))
            sy = int(round(math.sin(spoke_ang + k * 0.65) * (rad - 3)))
            self.pg.draw.line(surf, slate_c, (wx - sx, wy - sy), (wx + sx, wy + sy), 1)
        # Bogie suspension rocker bars linking middle road wheels
        self.pg.draw.line(surf, hub_c, _pt(-64, -24), _pt(-28, -24), 3)
        self.pg.draw.line(surf, hub_c, _pt(10, -24), _pt(44, -24), 3)
        # Scrolling tread cleats around top & bottom runs
        n_cleats = 10
        for k in range(n_cleats):
            u_top = ((k / float(n_cleats)) + tread_phase) % 1.0
            u_bot = ((k / float(n_cleats)) - tread_phase) % 1.0
            tx_t = int(round(tread_x0 + 14 + u_top * (tread_w - 28)))
            tx_b = int(round(tread_x0 + 14 + u_bot * (tread_w - 28)))
            self.pg.draw.rect(surf, hub_c, self.pg.Rect(tx_t - 3, tread_y0 - 3, 6, 4))
            self.pg.draw.rect(surf, hub_c, self.pg.Rect(tx_b - 3, tread_y0 + tread_h - 1, 6, 4))
        # Cool cobalt/slate roller rim arcs (locked to travel facing, zero mid-pass side flips)
        lead_right = facing > 0
        lead_arc_x = (tread_x0 + tread_w - tread_h) if lead_right else tread_x0
        trail_arc_x = tread_x0 if lead_right else (tread_x0 + tread_w - tread_h)
        la0, la1 = (
            (-math.pi * 0.45, math.pi * 0.45)
            if lead_right
            else (math.pi * 0.55, math.pi * 1.45)
        )
        ta0, ta1 = (
            (math.pi * 0.55, math.pi * 1.45)
            if lead_right
            else (-math.pi * 0.45, math.pi * 0.45)
        )
        self.pg.draw.arc(
            surf, cobalt_rim, self.pg.Rect(lead_arc_x, tread_y0, tread_h, tread_h), la0, la1, 2
        )
        self.pg.draw.arc(
            surf, slate_c, self.pg.Rect(trail_arc_x, tread_y0, tread_h, tread_h), ta0, ta1, 1
        )

        # 2) Chamfered heavy upper chassis (angled brow, sloped bustle, NO pole/head-lamp)
        hull_pts = [
            _pt(-102, -38),
            _pt(72, -38),
            _pt(78, -94),
            _pt(60, -138),
            _pt(22, -160),
            _pt(-54, -160),
            _pt(-90, -132),
            _pt(-108, -90),
        ]
        self.pg.draw.polygon(surf, body, hull_pts)
        # Subtle inner panel chamfer seam & bolted rear exhaust louver box
        self.pg.draw.line(surf, (16, 18, 26), _pt(-72, -126), _pt(44, -126), 2)
        self.pg.draw.polygon(
            surf, (10, 10, 14), [_pt(-104, -88), _pt(-80, -88), _pt(-72, -126), _pt(-92, -126)]
        )
        # Locked cool cobalt/slate silhouette rims across the entire furnace pass
        front_edges = (
            (hull_pts[1], hull_pts[2]),
            (hull_pts[2], hull_pts[3]),
            (hull_pts[3], hull_pts[4]),
        )
        back_edges = (
            (hull_pts[5], hull_pts[6]),
            (hull_pts[6], hull_pts[7]),
            (hull_pts[7], hull_pts[0]),
        )
        for ea, eb in front_edges:
            self.pg.draw.line(surf, cobalt_rim, ea, eb, 2)
        for ea, eb in back_edges:
            self.pg.draw.line(surf, slate_c, ea, eb, 1)
        self.pg.draw.line(surf, cobalt_rim, hull_pts[4], hull_pts[5], 2)

        # 3) Distinct unlit recessed horizontal sensor slit inset into chamfered front brow
        slit_pts = [_pt(16, -142), _pt(50, -140), _pt(52, -132), _pt(14, -134)]
        self.pg.draw.polygon(surf, recess, slit_pts)
        self.pg.draw.line(surf, slate_c, slit_pts[0], slit_pts[1], 1)
        self.pg.draw.line(surf, slate_c, slit_pts[3], slit_pts[2], 1)
        self.pg.draw.line(surf, cobalt_rim, slit_pts[1], slit_pts[2], 1)
        self.pg.draw.line(surf, slate_c, _pt(34, -141), _pt(35, -133), 1)

        # 4) Twin articulated forward carrier arms & hydraulic clamp jaws (with 1x sway)
        arm_flex = math.sin(beat_1x * math.pi * 0.5) * 2.8
        # Upper articulated arm + clamp jaw
        u_sh = _ptf(60.0, -118.0)
        u_el = _ptf(98.0, -134.0 + arm_flex)
        u_wr = _ptf(124.0, -116.0 + arm_flex * 0.7)
        u_jaw = _ptf(142.0, -108.0 + arm_flex * 0.4)
        _draw_limb_segment(
            self.pg, surf, u_sh, u_el, 11.0, body, cobalt_rim, facing, slate_col=slate_c
        )
        _draw_limb_segment(
            self.pg, surf, u_el, u_wr, 9.0, body, cobalt_rim, facing, slate_col=slate_c
        )
        _draw_limb_segment(
            self.pg, surf, u_wr, u_jaw, 7.5, body, cobalt_rim, facing, slate_col=slate_c
        )

        # Lower articulated support arm + lower clamp jaw
        l_sh = _ptf(66.0, -72.0)
        l_el = _ptf(104.0, -56.0 - arm_flex * 0.6)
        l_wr = _ptf(126.0, -76.0 - arm_flex * 0.4)
        l_jaw = _ptf(142.0, -82.0 + arm_flex * 0.4)
        _draw_limb_segment(
            self.pg, surf, l_sh, l_el, 11.0, body, cobalt_rim, facing, slate_col=slate_c
        )
        _draw_limb_segment(
            self.pg, surf, l_el, l_wr, 9.0, body, cobalt_rim, facing, slate_col=slate_c
        )
        _draw_limb_segment(
            self.pg, surf, l_wr, l_jaw, 7.5, body, cobalt_rim, facing, slate_col=slate_c
        )

        # 5) Distinct carried billet/ingot cradled cleanly in front inside twin clamp jaws
        billet_c = _ptf(138.0, -95.0 + arm_flex * 0.4)
        b_prox = furnace_proximity_at(
            billet_c[0], billet_c[1], fx_world, fy_world, self.world_w * 0.42, self.world_h * 0.50
        )
        b_heat = float(np.clip((0.22 + 0.78 * eff_heat) * (0.28 + 0.85 * b_prox), 0.10, 1.0))
        ingot_col = (
            int(np.clip(16 + 150 * b_heat, 10, 225)),
            int(np.clip(12 + 68 * (b_heat**1.28), 8, 162)),
            int(np.clip(14 + 22 * (b_heat**1.65), 9, 80)),
        )
        by_off = arm_flex * 0.4
        ingot_pts = [
            _pt(114, -83 + by_off),
            _pt(162, -83 + by_off),
            _pt(156, -108 + by_off),
            _pt(120, -108 + by_off),
        ]
        self.pg.draw.polygon(surf, ingot_col, ingot_pts)
        # Consistent cool cobalt/slate rim on carried billet (no mid-pass edge flips)
        self.pg.draw.line(surf, cobalt_rim, ingot_pts[2], ingot_pts[3], 2)
        self.pg.draw.line(surf, cobalt_rim, ingot_pts[1], ingot_pts[2], 2)
        self.pg.draw.line(surf, slate_c, ingot_pts[0], ingot_pts[3], 1)

        return PassbyCarrierTelemetry(
            active=True,
            facing=facing,
            center_x=float(cx),
            billet_xy=billet_c,
            furnace_rim_side=0,
        )

    def render_frame(self, frame_idx: int):  # pylint: disable=too-many-locals,too-many-statements
        """Render deterministic frame_idx onto the native 640x480 pygame Surface (zero HUD)."""
        f_idx = int(np.clip(frame_idx, 0, max(0, self.audio.total_frames - 1)))
        t_sec = f_idx / float(max(1, self.audio.fps))

        beat_1x = float(self.audio.beat_1x[f_idx])
        beat_2x = float(self.audio.beat_2x[f_idx])
        bar_f = float(self.audio.bar_float[f_idx])
        bass_rms = float(self.audio.bass_rms[f_idx])
        drums_rms = float(self.audio.drums_rms[f_idx])
        guitar_rms = float(self.audio.guitar_rms[f_idx])
        pads_rms = float(self.audio.pads_rms[f_idx])
        high_flux = float(self.audio.high_flux[f_idx])

        beat, beat_prog = camera_beat_for_bar(bar_f)
        heat, beat_pulse_1x, in_breakdown = self._compute_furnace_heat(
            bar_f, beat_1x, bass_rms, drums_rms, pads_rms
        )

        # Gentle breathing parallax drift (zero fast pans)
        slow_drift_x = 7.5 * math.sin(t_sec * 0.14)
        prop_sway = float(
            (0.45 if in_breakdown else 1.2 + 2.4 * bass_rms) * math.sin(beat_1x * math.pi)
        )

        # Compute unified roof-mounted chain-crane state & persistent drop-offs (single source)
        p2_x = int(round(slow_drift_x * 0.78))
        fx_world = float(self._fx) + slow_drift_x * 0.42
        mouth_w = int(round(self._core_half_w * 1.46))
        slot_offsets = hoist_slot_offsets(mouth_w)
        cur_hoist_cyc = hoist_cycle_index_for_bar(bar_f)
        cur_slot_dx, _ = slot_offsets[cur_hoist_cyc % len(slot_offsets)]
        stack_x = float(int(self.world_w * 0.105) + p2_x + self.sprites.ingot_stack.width * 0.5)
        deck_y = self._floor_y + 4
        hoist = compute_hoist_cycle(
            bar_f=bar_f,
            beat_1x=beat_1x,
            x_load=stack_x,
            x_furnace=fx_world + float(cur_slot_dx),
            y_rail=float(self._rail_y + 18),
            y_stack_top=float(deck_y - self.sprites.ingot_stack.height - 8),
            y_travel=float(self.world_h * 0.34),
            y_charge=float(self._fy + int(round(self._core_half_h * 0.25))),
            in_breakdown=in_breakdown,
        )
        hoist_queue, rack_queue = compute_dropoff_queues(bar_f, self.audio.breakdown_windows)

        # 1) Dark foundry bounce-light backdrop + molten core w/ convective heat distortion
        eff_heat = float(np.clip(heat + 0.18 * hoist.charge_flare, 0.08, 1.0))
        bg_hw = self._render_molten_core_and_backdrop(
            t_sec, eff_heat, beat_pulse_1x, pads_rms, slow_drift_x
        )
        self.pg.surfarray.blit_array(self._world_surf, np.transpose(bg_hw, (1, 0, 2)))

        # 2) Plane 0: Deep dark foundry trusses & gantry rail (0.15x parallax)
        p0_x = int(round(slow_drift_x * 0.15))
        self._world_surf.blit(self._bg_arch_surf, (p0_x, 0))

        # 3) Plane 1: Refractory-ribbed furnace shell, crucible, spout, trough & sparks (0.42x)
        p1_x = int(round(slow_drift_x * 0.42))
        self._world_surf.blit(self._furnace_shell_surf, (p1_x, 0))
        self._world_surf.blit(self._furnace_lip_surf, (p1_x, 0))
        active_sparks = self._draw_furnace_melt_and_sparks(
            self._world_surf,
            t_sec,
            heat,
            beat_pulse_1x,
            beat_2x,
            high_flux,
            hoist.charge_flare,
            slow_drift_x,
        )
        # Dedicated Bar 105-112 guitar-solo heat-shimmer arcs & 2x refractory rib accents
        solo_alpha = self._draw_guitar_solo_treatment(
            self._world_surf, t_sec, bar_f, beat_2x, guitar_rms, high_flux, slow_drift_x
        )

        # Animated roof-mounted chain crane & persistent hearth drop-off queue (unified coords)
        hoist_dropped_drawn = self._draw_hoist_dropoff_queue(
            self._world_surf, hoist_queue, hoist, eff_heat, slow_drift_x
        )
        self._draw_overhead_chain_hoist(self._world_surf, hoist, eff_heat, slow_drift_x)

        # 4) Plane 2: Iron floor deck, billet staging pallet, anvil & articulated track-bots (0.78x)
        self._world_surf.blit(self._floor_deck_surf, (p2_x, 0))
        self._blit_silhouette_with_rim(
            self._world_surf,
            self.sprites.ingot_stack,
            int(self.world_w * 0.105) + p2_x,
            deck_y - self.sprites.ingot_stack.height,
            rim_strength=eff_heat * 0.56,
        )

        smith_pose, smith_st = self._draw_smith_bot_and_anvil(
            self._world_surf,
            t_sec,
            bar_f,
            beat_1x,
            eff_heat,
            bass_rms,
            pads_rms,
            high_flux,
            in_breakdown,
            p2_x,
            rack_queue,
        )
        trough_right_xy = (
            float(self._fx + p1_x + int(round(self._core_half_w * 0.68))),
            float(self._floor_y - 26),
        )
        tender_pose = self._draw_tender_bot_right(
            self._world_surf,
            t_sec,
            beat_1x,
            eff_heat,
            bass_rms,
            pads_rms,
            in_breakdown,
            p2_x,
            trough_right_xy,
        )

        # Subtle rising smoke/steam plumes from furnace/pour & anvil impacts
        smoke_count = self._draw_smoke_and_steam_plumes(
            self._world_surf,
            t_sec,
            eff_heat,
            slow_drift_x,
            smith_pose.workpiece_xy,
            smith_pose.strike_impact,
            smith_st.forging_active,
        )

        # 5) Plane 3: Extreme-foreground framing & articulated billet-carrier pass-by (1.22x)
        p3_x = int(round(slow_drift_x * 1.22))
        self._world_surf.blit(self._fg_frame_surf, (p3_x, 0))
        if beat.mode == "passby":
            passby_tel = self._draw_passby_carrier_rig(
                self._world_surf,
                beat,
                beat_prog,
                beat_1x,
                eff_heat,
                pads_rms,
                prop_sway,
                slow_drift_x,
            )
        else:
            passby_tel = PassbyCarrierTelemetry(
                active=False, facing=1, center_x=0.0, billet_xy=(0.0, 0.0), furnace_rim_side=0
            )

        # 6) Section-locked static/slow camera framing crop (tracking hoist slightly on hoist shots)
        zoom = beat.zoom + (0.015 * math.sin(beat_prog * math.pi))
        crop_w = max(64, min(self.world_w, int(round(self.width / zoom))))
        crop_h = max(48, min(self.world_h, int(round(self.height / zoom))))
        if beat.mode == "chain_hoist":
            cx = int(round(0.62 * hoist.trolley_x + 0.38 * self._fx))
            cy = int(round(0.55 * hoist.latch_y + 0.45 * self._fy))
        else:
            cx = int(round(beat.focus_x * self.world_w))
            cy = int(round(beat.focus_y * self.world_h))
        rx = int(np.clip(cx - crop_w // 2, 0, self.world_w - crop_w))
        ry = int(np.clip(cy - crop_h // 2, 0, self.world_h - crop_h))
        sub = self._world_surf.subsurface(self.pg.Rect(rx, ry, crop_w, crop_h))
        self.pg.transform.smoothscale(sub, (self.width, self.height), self.canvas)

        # 7) Ordered 4x4 Bayer dithering pass for dark foundry tonal cohesion (zero HUD text!)
        raw_wh = self.pg.surfarray.array3d(self.canvas)
        dithered_hw = apply_bayer_dither_rgb(
            np.transpose(raw_wh, (1, 0, 2)), self.bayer_map, levels=28
        )
        self.pg.surfarray.blit_array(self.canvas, np.transpose(dithered_hw, (1, 0, 2)))

        # Smooth intro fade-in (1.8s) and outro fade-out (3.4s)
        dur = max(1.0, self.audio.duration_sec)
        fade = 1.0
        if t_sec < 1.8:
            u = float(np.clip(t_sec / 1.8, 0.0, 1.0))
            fade *= 0.5 * (1.0 - math.cos(math.pi * u))
        if t_sec > dur - 3.4:
            u = float(np.clip((dur - t_sec) / 3.4, 0.0, 1.0))
            fade *= 0.5 * (1.0 - math.cos(math.pi * u))
        if fade < 0.999:
            arr = self.pg.surfarray.array3d(self.canvas).astype(np.float32) * np.float32(fade)
            self.pg.surfarray.blit_array(self.canvas, np.clip(arr, 0.0, 255.0).astype(np.uint8))

        self.last_camera_beat = beat.mode
        self.last_furnace_heat = heat
        self.last_active_sparks = active_sparks
        self.last_prop_sway = prop_sway
        self.last_in_breakdown = in_breakdown
        self.last_hoist_state = hoist
        self.last_hoist_proximity = hoist.furnace_proximity
        self.last_smith_stage = smith_st.stage
        self.last_smith_x = float(int(self.world_w * 0.215) + p2_x) + smith_st.bot_x_offset
        self.last_solo_alpha = solo_alpha
        self.last_smoke_count = smoke_count
        self.last_bot_poses = (smith_pose, tender_pose)
        self.last_hoist_dropoff_count = hoist_dropped_drawn
        self.last_rack_dropoff_count = len(rack_queue)
        self.last_passby_telemetry = passby_tel
        return self.canvas


# ---------------------------------------------------------------------------
# 4. Audio Pipeline, Live Preview & Headless FFmpeg MP4 Exporter
# ---------------------------------------------------------------------------


class _PlaybackDeck:  # pylint: disable=too-many-instance-attributes
    """Minimal interactive audio playback wrapper for live preview mode."""

    def __init__(self, pygame_mod, stereo_int16: np.ndarray, sample_rate: int = SAMPLE_RATE):
        self.pg = pygame_mod
        self.stereo = np.ascontiguousarray(stereo_int16, dtype=np.int16)
        self.sr = int(sample_rate)
        self.total = int(self.stereo.shape[0])
        self.pos = 0
        self.playing = False
        self._start_t = 0.0
        self._sound = None
        self._channel = None

        try:
            self.pg.mixer.init(frequency=self.sr, size=-16, channels=2, buffer=1024)
            self._sound = self.pg.sndarray.make_sound(self.stereo)
        except Exception:  # pylint: disable=broad-exception-caught
            self._sound = None

    def play(self) -> None:
        """Start or resume playback."""
        if self.playing:
            return
        self.playing = True
        self._start_t = time.monotonic()
        if self._sound is not None:
            if self.pos > 0:
                sliced = np.ascontiguousarray(self.stereo[self.pos :])
                if sliced.shape[0] > 0:
                    self._channel = self.pg.sndarray.make_sound(sliced).play()
            else:
                self._channel = self._sound.play()

    def pause(self) -> None:
        """Pause playback at current sample."""
        if not self.playing:
            return
        self.pos = self.current_sample()
        self.playing = False
        if self._channel is not None:
            self._channel.stop()
            self._channel = None

    def toggle(self) -> None:
        """Toggle play/pause."""
        if self.playing:
            self.pause()
        else:
            self.play()

    def seek_seconds(self, sec: float) -> None:
        """Seek playback to timestamp in seconds."""
        was_playing = self.playing
        if was_playing:
            self.pause()
        self.pos = int(np.clip(round(sec * float(self.sr)), 0, max(0, self.total - 1)))
        if was_playing:
            self.play()

    def current_sample(self) -> int:
        """Return current playback sample index."""
        if not self.playing:
            return self.pos
        elapsed = max(0.0, time.monotonic() - self._start_t)
        return min(self.total, self.pos + int(round(elapsed * float(self.sr))))


def _load_optional_stem_mono(track_name: str, stem_name: str, sr: int) -> np.ndarray | None:
    path = track_stem_ogg(track_name, stem_name)
    if not path.exists():
        return None
    try:
        _, mono, _ = load_audio_stereo_and_mono(path, sample_rate=sr)
        return mono
    except Exception:  # pylint: disable=broad-exception-caught
        return None


def _load_atrium_pipeline(pygame_mod, track_name: str):
    """Load master.ogg, arrangement_map.json, optional stems & construct renderer."""
    audio_path = track_master_ogg(track_name)
    map_path = track_map_path(track_name)
    if not audio_path.exists():
        raise FileNotFoundError(
            f"Missing rendered audio: {audio_path}. "
            f"Run `python3 main.py --track {track_name} --render --stems` first."
        )
    amap: dict = {}
    if map_path.exists():
        with map_path.open("r", encoding="utf-8") as fh:
            amap = json.load(fh)

    stereo, mono, sr = load_audio_stereo_and_mono(audio_path, sample_rate=SAMPLE_RATE)
    bass_mono = _load_optional_stem_mono(track_name, "bass_synth", sr)
    if bass_mono is None:
        bass_mono = _load_optional_stem_mono(track_name, "bass", sr)

    audio_data = extract_smelting_audio_data(
        mono,
        sr,
        amap,
        fps=FPS,
        bass_mono=bass_mono,
        drums_mono=_load_optional_stem_mono(track_name, "drums_ind", sr),
        clarinet_mono=_load_optional_stem_mono(track_name, "clarinet_lead", sr),
        guitar_mono=_load_optional_stem_mono(track_name, "guitar_interlude", sr),
        harp_mono=_load_optional_stem_mono(track_name, "harp_plucks", sr),
        pads_mono=_load_optional_stem_mono(track_name, "atrium_pads", sr),
    )
    renderer = SmeltingAtriumRenderer(pygame_mod, audio_data, width=NATIVE_W, height=NATIVE_H)
    return renderer, stereo, sr, audio_path


def run_visualizer(track_name: str = "smelting_atrium") -> int:
    """Launch the interactive 960x720 live Smelting Atrium flat-prop foundry visualizer."""
    import pygame  # pylint: disable=import-outside-toplevel

    pygame.init()
    try:
        renderer, stereo, sr, _ = _load_atrium_pipeline(pygame, track_name)
    except FileNotFoundError as exc:
        print(exc)
        pygame.quit()
        return 1

    screen = pygame.display.set_mode((PREVIEW_W, PREVIEW_H))
    pygame.display.set_caption(
        f"{DISPLAY_TITLE} — Dark Flat-Prop Foundry Visualizer ({PREVIEW_W}x{PREVIEW_H})"
    )
    clock = pygame.time.Clock()
    deck = _PlaybackDeck(pygame, stereo, sample_rate=sr)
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


def export_video(  # pylint: disable=too-many-locals
    track_name: str = "smelting_atrium",
    output_path: Path | None = None,
    max_duration: float | None = None,
) -> int:
    """Deterministically export 1280x960 @ 30 FPS H.264/AAC MP4 muxed with master.ogg."""
    if shutil.which("ffmpeg") is None:
        print("Error: ffmpeg is not installed or not found on PATH.")
        return 1

    if "DISPLAY" not in os.environ and "SDL_VIDEODRIVER" not in os.environ:
        os.environ["SDL_VIDEODRIVER"] = "dummy"
    os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

    import pygame  # pylint: disable=import-outside-toplevel

    pygame.init()
    try:
        renderer, _, _, audio_path = _load_atrium_pipeline(pygame, track_name)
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
        description=(
            f"Dark flat-prop foundry visualizer & 1280x960 MP4 exporter for {DISPLAY_TITLE}."
        )
    )
    parser.add_argument(
        "--track", default="smelting_atrium", help="Track name (default: smelting_atrium)"
    )
    parser.add_argument(
        "--export-video",
        "--render-video",
        dest="export_video",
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
    """CLI entrypoint when running visualizer_smelting_atrium.py directly."""
    args = _parse_args(argv)
    if args.export_video:
        return export_video(track_name=args.track, max_duration=args.duration)
    return run_visualizer(track_name=args.track)


if __name__ == "__main__":
    sys.exit(main())
