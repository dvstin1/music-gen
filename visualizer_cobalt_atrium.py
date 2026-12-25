#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright 2026 Dustin Massop
"""Dark flat-prop foundry visualizer for Cobalt Atrium centered on furnace detail."""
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

# Valid slow camera beat modes (no fast pans, locked to track sections/sub-phases)
CAMERA_BEAT_MODES: tuple[str, ...] = (
    "wide_hall",
    "furnace_closeup",
    "bot_task",
    "passby",
)


@dataclass(frozen=True)
class CameraBeat:  # pylint: disable=too-many-instance-attributes
    """Section-locked static/slow camera framing beat over 1-based inclusive bars."""

    start_bar: int
    end_bar: int
    mode: str          # "wide_hall" | "furnace_closeup" | "bot_task" | "passby"
    zoom: float        # 1.0 = full wide hall, >1.0 = tighter focal crop
    focus_x: float     # normalized world X [0..1]
    focus_y: float     # normalized world Y [0..1]
    side: int = 0      # -1 left bot crop, +1 right bot crop, 0 centered
    label: str = ""


# Slow, deliberate camera beats locked strictly to Cobalt Atrium's 8 sections & 8-bar sub-phases
CAMERA_BEATS: tuple[CameraBeat, ...] = (
    # Section 1: Atrium Awakening (Bars 1-16)
    CameraBeat(1, 8, "wide_hall", 1.00, 0.50, 0.52, 0, "WIDE HALL // COLD HEARTH"),
    CameraBeat(9, 16, "furnace_closeup", 1.66, 0.50, 0.48, 0, "FURNACE // IGNITION LIP"),
    # Section 2: Cobalt Lattice — Drive I (Bars 17-44)
    CameraBeat(17, 27, "wide_hall", 1.02, 0.50, 0.51, 0, "WIDE HALL // DRIVE 1A"),
    CameraBeat(28, 35, "bot_task", 1.54, 0.30, 0.61, -1, "TENDER BOT // CRUCIBLE TONGS"),
    CameraBeat(36, 44, "furnace_closeup", 1.72, 0.50, 0.47, 0, "FURNACE // MOLTEN LIFT 1C"),
    # Section 3: Breakdown I — Zero Bass (Bars 45-60)
    CameraBeat(45, 52, "passby", 1.14, 0.50, 0.53, 1, "PASS-BY // DIMMED HEARTH I"),
    CameraBeat(53, 60, "bot_task", 1.52, 0.70, 0.61, 1, "HAULER BOT // EMBER REST"),
    # Section 4: Turbine Surge — Drop II (Bars 61-96)
    CameraBeat(61, 72, "wide_hall", 1.02, 0.50, 0.51, 0, "WIDE HALL // SURGE 2A"),
    CameraBeat(73, 80, "bot_task", 1.54, 0.30, 0.61, -1, "TENDER BOT // HALF-TIME 2B"),
    CameraBeat(81, 88, "furnace_closeup", 1.74, 0.50, 0.47, 0, "FURNACE // CORE SURGE 2C"),
    CameraBeat(89, 96, "wide_hall", 1.04, 0.50, 0.51, 0, "WIDE HALL // SPIRAL 2D"),
    # Section 5: Breakdown II — Zero Bass (Bars 97-116)
    CameraBeat(97, 104, "passby", 1.16, 0.50, 0.53, -1, "PASS-BY // SUSPENDED VAULT"),
    CameraBeat(105, 116, "furnace_closeup", 1.62, 0.50, 0.48, 0, "FURNACE // RE-IGNITION"),
    # Section 6: Iron Atrium Climax (Bars 117-144)
    CameraBeat(117, 128, "wide_hall", 1.03, 0.50, 0.51, 0, "WIDE HALL // CLIMAX 3A"),
    CameraBeat(129, 136, "furnace_closeup", 1.78, 0.50, 0.46, 0, "FURNACE // WHITE-HEAT SUMMIT"),
    CameraBeat(137, 144, "bot_task", 1.50, 0.70, 0.61, 1, "INSPECTOR BOT // TAPER 3C"),
    # Section 7-8: Guitar Coda & Late Outro (Bars 145-155)
    CameraBeat(145, 148, "wide_hall", 1.00, 0.50, 0.52, 0, "WIDE HALL // FINAL ECHO"),
    CameraBeat(149, 155, "passby", 1.14, 0.50, 0.54, 1, "PASS-BY // COOLING COALS"),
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


def build_bayer_dither_map(height: int, width: int, strength: float = 6.5) -> np.ndarray:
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
class CobaltAtriumAudioData:  # pylint: disable=too-many-instance-attributes
    """Precomputed 30 FPS multi-rate (1x/2x) audio & stem telemetry for Cobalt Atrium."""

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
    guitar_rms: np.ndarray        # (F,) dry guitar interlude envelope
    harp_rms: np.ndarray          # (F,) harp pluck envelope
    pads_rms: np.ndarray          # (F,) wide atrium pad envelope
    high_flux: np.ndarray         # (F,) 2x transient spark excitation
    sections: tuple[AtriumSectionSpan, ...] = ()
    bass_dropouts: tuple[tuple[int, int], ...] = DEFAULT_BASS_DROPOUTS
    breakdown_windows: tuple[tuple[int, int], ...] = DEFAULT_BREAKDOWN_WINDOWS
    loaded_stems: tuple[str, ...] = ()


def _smooth_ema(arr: np.ndarray, alpha: float) -> np.ndarray:
    """Exponential moving average for calm, weighted foundry motion."""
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
            AtriumSectionSpan(0, "Cobalt Atrium", 1, 155, 0.0, duration_sec, "phrygian"),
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


def extract_cobalt_audio_data(  # pylint: disable=too-many-arguments,too-many-locals,too-many-statements,too-many-branches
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
) -> CobaltAtriumAudioData:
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

    # Enforce dimmed bass envelope cleanly inside declared zero-bass windows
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

    return CobaltAtriumAudioData(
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
# 2. Pre-Rendered 2D Silhouette Cutout Sprites (Track-Legged Bots, Zero Lamps)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SilhouettePropSprite:
    """Pre-rendered flat 2D silhouette cutout + furnace-facing directional rim mask."""

    name: str
    base_surf: object         # pygame.Surface (SRCALPHA) strictly dark charcoal (no lamps)
    rim_mask_rgba: np.ndarray # (H, W, 4) uint8 warm furnace-facing edge highlight
    width: int
    height: int
    rim_side: str             # "right" (furnace to right), "left" (furnace to left), "both"


@dataclass(frozen=True)
class FoundrySpriteBank:
    """Collection of pre-rendered 2D flat-prop silhouettes for the 4 parallax planes."""

    bot_tongs_left: SilhouettePropSprite     # Track-legged furnace tender (left, facing right)
    bot_haul_right: SilhouettePropSprite     # Track-legged ingot hauler (right, facing left)
    bot_inspect_right: SilhouettePropSprite  # Track-legged valve operator (far-right, facing left)
    bot_passby: SilhouettePropSprite         # Near-black foreground pass-by crawler silhouette
    ingot_stack: SilhouettePropSprite        # Flat-cutout stacked cast-iron ingot pallet
    gantry_hook: SilhouettePropSprite        # Overhead dark foundry chain & lifting hook


def _bake_directional_rim_mask(  # pylint: disable=too-many-locals
    pg,
    base_surf,
    rim_side: str,
    rim_px: int = 2,
) -> np.ndarray:
    """Derive a crisp 1-2 px furnace-facing rim-light mask strictly from silhouette alpha."""
    alpha_wh = pg.surfarray.array_alpha(base_surf)  # (W, H)
    solid = alpha_wh.T > 128                        # (H, W)
    h, w = solid.shape
    edge = np.zeros((h, w), dtype=bool)
    step = max(1, int(rim_px))

    if rim_side in ("right", "both"):
        # Exposed right-facing silhouette edges catch light from a furnace to the right
        for d in range(1, step + 1):
            shifted = np.zeros_like(solid)
            shifted[:, :-d] = solid[:, d:]
            edge |= solid & (~shifted)
    if rim_side in ("left", "both"):
        # Exposed left-facing silhouette edges catch light from a furnace to the left
        for d in range(1, step + 1):
            shifted = np.zeros_like(solid)
            shifted[:, d:] = solid[:, :-d]
            edge |= solid & (~shifted)

    # Subtle top-edge bounce from furnace flue overhead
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


def _draw_track_base(  # pylint: disable=too-many-arguments,too-many-positional-arguments
    pg, surf, x0: int, y_bot: int, track_w: int, track_h: int, col
) -> None:
    """Draw a heavy caterpillar track-leg silhouette with recessed bogie wheel cutouts."""
    rect = pg.Rect(x0, y_bot - track_h, track_w, track_h)
    pg.draw.rect(surf, col, rect, border_radius=track_h // 2)
    # Dark interior track slot & recessed roller silhouette detail (still dark charcoal, zero lamps)
    recess = (6, 6, 8, 255)
    inner_y = y_bot - track_h + 4
    inner_h = max(4, track_h - 8)
    pg.draw.rect(
        surf,
        recess,
        pg.Rect(x0 + 6, inner_y, max(8, track_w - 12), inner_h),
        border_radius=max(2, inner_h // 2),
    )
    n_wheels = max(3, track_w // 14)
    for k in range(n_wheels):
        wx = x0 + 9 + int(round(k * (track_w - 18) / float(max(1, n_wheels - 1))))
        wy = y_bot - track_h // 2
        pg.draw.circle(surf, col, (wx, wy), max(3, inner_h // 2 - 1))


def _make_bot_tongs_left(pg) -> SilhouettePropSprite:
    """Track-legged furnace tender crouched on left holding crucible tongs (no head lamps)."""
    w, h = 156, 136
    surf = pg.Surface((w, h), pg.SRCALPHA)
    body = (11, 11, 14, 255)
    seam = (18, 17, 21, 255)

    # Lower caterpillar track-leg assembly + sloped suspension bogie
    _draw_track_base(pg, surf, 14, h - 4, 72, 22, body)
    pg.draw.polygon(surf, body, [(28, h - 24), (72, h - 24), (66, h - 42), (34, h - 42)])

    # Compact hydraulic torso leaning slightly forward toward the furnace (right)
    torso = [(26, h - 40), (74, h - 40), (84, h - 82), (42, h - 88), (22, h - 68)]
    pg.draw.polygon(surf, body, torso)
    # Counterweight backpack silhouette
    pg.draw.rect(surf, body, pg.Rect(12, h - 82, 20, 32), border_radius=3)
    # Plain unlit flat sensor cowl / hood (strictly zero headlamps or glowing eyes)
    head = [(46, h - 88), (74, h - 84), (78, h - 102), (56, h - 106), (44, h - 98)]
    pg.draw.polygon(surf, body, head)
    # Small dorsal exhaust stub
    pg.draw.rect(surf, seam, pg.Rect(28, h - 96, 6, 16))

    # Extended articulated arm gripping long foundry crucible tongs reaching toward furnace mouth
    pg.draw.line(surf, body, (66, h - 74), (96, h - 64), 10)
    pg.draw.line(surf, body, (96, h - 64), (114, h - 72), 8)
    pg.draw.circle(surf, seam, (96, h - 64), 6)
    # Long iron furnace tongs extending cleanly to right
    pg.draw.line(surf, body, (108, h - 72), (148, h - 79), 4)
    pg.draw.line(surf, body, (108, h - 70), (146, h - 66), 3)
    pg.draw.line(surf, seam, (144, h - 81), (153, h - 74), 3)
    pg.draw.line(surf, seam, (142, h - 65), (152, h - 71), 3)

    rim = _bake_directional_rim_mask(pg, surf, rim_side="right", rim_px=2)
    return SilhouettePropSprite("bot_tongs_left", surf, rim, w, h, "right")


def _make_bot_haul_right(pg) -> SilhouettePropSprite:
    """Track-legged heavy ingot hauler on right facing furnace (no head lamps)."""
    w, h = 152, 132
    surf = pg.Surface((w, h), pg.SRCALPHA)
    body = (10, 10, 13, 255)
    seam = (17, 16, 20, 255)

    # Wide heavy track chassis
    _draw_track_base(pg, surf, 46, h - 4, 88, 24, body)
    pg.draw.rect(surf, body, pg.Rect(58, h - 40, 62, 16))

    # Sloped boxy foundry chassis + overhead ingot hoist boom facing left
    hull = [(52, h - 38), (124, h - 38), (128, h - 76), (86, h - 86), (56, h - 72)]
    pg.draw.polygon(surf, body, hull)
    # Unlit boxy turret cap (zero lamps)
    pg.draw.polygon(surf, body, [(66, h - 84), (98, h - 84), (94, h - 102), (70, h - 100)])
    # Short rear exhaust stack
    pg.draw.rect(surf, seam, pg.Rect(114, h - 98, 7, 24))

    # Forward hoist jib arm holding a dark suspended ingot crucible bucket (left-facing)
    pg.draw.line(surf, body, (66, h - 72), (32, h - 92), 9)
    pg.draw.line(surf, body, (32, h - 92), (18, h - 76), 7)
    pg.draw.circle(surf, seam, (32, h - 92), 5)
    # Suspended heavy cast bucket silhouette
    pg.draw.line(surf, body, (18, h - 76), (18, h - 54), 3)
    pg.draw.polygon(surf, body, [(8, h - 54), (29, h - 54), (26, h - 34), (11, h - 34)])

    rim = _bake_directional_rim_mask(pg, surf, rim_side="left", rim_px=2)
    return SilhouettePropSprite("bot_haul_right", surf, rim, w, h, "left")


def _make_bot_inspect_right(pg) -> SilhouettePropSprite:
    """Upright track-legged valve/gauge operator silhouette (no head lamps)."""
    w, h = 112, 148
    surf = pg.Surface((w, h), pg.SRCALPHA)
    body = (12, 12, 15, 255)
    seam = (18, 18, 22, 255)

    _draw_track_base(pg, surf, 32, h - 4, 58, 20, body)
    # Tall mast-like upright industrial torso
    pg.draw.polygon(surf, body, [(44, h - 22), (78, h - 22), (72, h - 96), (48, h - 96)])
    # Flat unlit cylindrical head cap & twin thin antenna whips (zero lamps)
    pg.draw.rect(surf, body, pg.Rect(46, h - 114, 28, 18), border_radius=4)
    pg.draw.line(surf, seam, (68, h - 114), (74, h - 138), 2)

    # Twin articulated manipulator arms reaching left toward a conduit valve wheel
    pg.draw.line(surf, body, (50, h - 84), (26, h - 76), 7)
    pg.draw.line(surf, body, (26, h - 76), (16, h - 86), 5)
    pg.draw.line(surf, body, (50, h - 68), (28, h - 62), 6)
    pg.draw.circle(surf, seam, (14, h - 88), 9, 3)

    rim = _bake_directional_rim_mask(pg, surf, rim_side="left", rim_px=2)
    return SilhouettePropSprite("bot_inspect_right", surf, rim, w, h, "left")


def _make_bot_passby(pg) -> SilhouettePropSprite:
    """Oversized near-black foreground silhouette crawler for slow pass-by camera beats."""
    w, h = 340, 320
    surf = pg.Surface((w, h), pg.SRCALPHA)
    near_black = (5, 5, 7, 255)
    seam = (9, 9, 12, 255)

    # Broad foreground caterpillar track silhouette
    _draw_track_base(pg, surf, 28, h - 6, 284, 58, near_black)
    # Massive hunched foundry crawler superstructure (strictly unlit, zero lamps)
    hull = [
        (42, h - 62),
        (298, h - 62),
        (286, h - 172),
        (224, h - 228),
        (110, h - 232),
        (54, h - 168),
    ]
    pg.draw.polygon(surf, near_black, hull)
    # Unlit boxy mast & sloped crane boom
    pg.draw.rect(surf, near_black, pg.Rect(128, h - 282, 82, 54), border_radius=6)
    boom = [(210, h - 246), (322, h - 294), (328, h - 274), (218, h - 224)]
    pg.draw.polygon(surf, near_black, boom)
    pg.draw.rect(surf, seam, pg.Rect(78, h - 252, 16, 48))

    rim = _bake_directional_rim_mask(pg, surf, rim_side="both", rim_px=2)
    return SilhouettePropSprite("bot_passby", surf, rim, w, h, "both")


def _make_ingot_stack(pg) -> SilhouettePropSprite:
    """Flat-cutout dark stack of cooled iron ingots on a floor pallet."""
    w, h = 92, 48
    surf = pg.Surface((w, h), pg.SRCALPHA)
    col = (12, 12, 15, 255)
    pg.draw.rect(surf, col, pg.Rect(4, h - 10, w - 8, 8))
    for row, (x_off, count) in enumerate(((10, 3), (18, 2))):
        y_b = h - 10 - row * 14
        for k in range(count):
            ix = x_off + k * 24
            pg.draw.polygon(
                surf, col, [(ix, y_b), (ix + 21, y_b), (ix + 18, y_b - 12), (ix + 3, y_b - 12)]
            )
    rim = _bake_directional_rim_mask(pg, surf, rim_side="both", rim_px=1)
    return SilhouettePropSprite("ingot_stack", surf, rim, w, h, "both")


def _make_gantry_hook(pg) -> SilhouettePropSprite:
    """Overhead chain & dark foundry ladle hook cutout."""
    w, h = 44, 156
    surf = pg.Surface((w, h), pg.SRCALPHA)
    col = (9, 9, 12, 255)
    cx = w // 2
    for link_y in range(0, 108, 12):
        pg.draw.ellipse(surf, col, pg.Rect(cx - 4, link_y, 8, 14), 3)
    pg.draw.rect(surf, col, pg.Rect(cx - 10, 104, 20, 22), border_radius=3)
    pg.draw.arc(surf, col, pg.Rect(cx - 12, 122, 24, 28), math.pi * 0.85, math.pi * 2.15, 5)
    rim = _bake_directional_rim_mask(pg, surf, rim_side="both", rim_px=1)
    return SilhouettePropSprite("gantry_hook", surf, rim, w, h, "both")


def build_foundry_sprite_bank(pygame_mod) -> FoundrySpriteBank:
    """Pre-render all 2D flat-prop foundry silhouettes (strictly zero head lamps)."""
    return FoundrySpriteBank(
        bot_tongs_left=_make_bot_tongs_left(pygame_mod),
        bot_haul_right=_make_bot_haul_right(pygame_mod),
        bot_inspect_right=_make_bot_inspect_right(pygame_mod),
        bot_passby=_make_bot_passby(pygame_mod),
        ingot_stack=_make_ingot_stack(pygame_mod),
        gantry_hook=_make_gantry_hook(pygame_mod),
    )


# ---------------------------------------------------------------------------
# 3. Dark Flat-Prop Foundry Renderer (Furnace Core, Heat Shimmer & 4 Planes)
# ---------------------------------------------------------------------------


class CobaltAtriumRenderer:  # pylint: disable=too-many-instance-attributes,too-few-public-methods
    """Dark 2D flat-prop foundry renderer centered on molten furnace detail."""

    def __init__(  # pylint: disable=too-many-arguments,too-many-locals
        self,
        pygame_mod,
        audio_data: CobaltAtriumAudioData,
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
        # Oversized world stage allows clean parallax shifts & camera crops without seams
        self.world_w = int(round(self.width * 1.16))
        self.world_h = int(round(self.height * 1.12))
        self._world_surf = self.pg.Surface((self.world_w, self.world_h))

        self.pg.font.init()
        self.font_hud = self.pg.font.SysFont("dejavusansmono,monospace", 11)
        self.font_title = self.pg.font.SysFont("dejavusansmono,monospace", 13, bold=True)

        # Pre-rendered 2D silhouette props (track-legged robots, zero head lamps)
        self.sprites = build_foundry_sprite_bank(self.pg)
        self.bayer_map = build_bayer_dither_map(self.height, self.width, strength=5.8)

        # Furnace anchor in world pixel space
        self._fx = self.world_w // 2
        self._fy = int(round(self.world_h * 0.50))
        self._floor_y = int(round(self.world_h * 0.78))

        # Precompute static dark foundry bounce-light radial fields & furnace core maps
        self._init_lighting_fields()
        self._bg_arch_surf = self._bake_plane0_architecture()
        self._furnace_shell_surf, self._furnace_lip_surf = self._bake_plane1_furnace_cutouts()
        self._floor_deck_surf = self._bake_plane2_floor_deck()
        self._fg_frame_surf = self._bake_plane3_foreground_frame()

        # Deterministic ember & 2x-reactive spark particle pool
        rng = np.random.default_rng(int(seed))
        self._num_sparks = 108
        self._sp_x0 = rng.uniform(-54.0, 54.0, size=self._num_sparks).astype(np.float32)
        self._sp_phase = rng.uniform(0.0, 1.0, size=self._num_sparks).astype(np.float32)
        self._sp_speed = rng.uniform(0.18, 0.54, size=self._num_sparks).astype(np.float32)
        self._sp_drift = rng.uniform(-24.0, 24.0, size=self._num_sparks).astype(np.float32)
        self._sp_wobble = rng.uniform(1.2, 4.2, size=self._num_sparks).astype(np.float32)
        # First 44 are slow furnace embers (1x), remaining 64 are crisp 2x transient sparks
        self._sp_is_2x = np.arange(self._num_sparks) >= 44

        # Public telemetry attributes for unit tests & diagnostics
        self.last_camera_beat: str = "wide_hall"
        self.last_furnace_heat: float = 0.0
        self.last_active_sparks: int = 0
        self.last_prop_sway: float = 0.0
        self.last_in_breakdown: bool = False

    def _init_lighting_fields(self) -> None:  # pylint: disable=too-many-locals
        """Precompute smooth radial furnace bounce-light & molten core spatial maps."""
        yy, xx = np.mgrid[0 : self.world_h, 0 : self.world_w].astype(np.float32)
        dx = (xx - float(self._fx)) / float(max(1, self.world_w))
        dy = (yy - float(self._fy)) / float(max(1, self.world_h))

        # Room bounce light: concentrated around furnace, falling into near-black dark corners
        r_room = np.sqrt((dx * 1.45) ** 2 + (dy * 1.75) ** 2)
        self._bounce_warm = np.exp(-((r_room * 2.55) ** 2)).astype(np.float32)
        # Floor reflection sheen below crucible lip (y >= floor_y - 18)
        floor_mask = np.clip((yy - float(self._floor_y - 14)) / 26.0, 0.0, 1.0)
        self._floor_glow = (
            floor_mask * np.exp(-((dx * 3.8) ** 2)) * np.exp(-(((yy - self._floor_y) / 96.0) ** 2))
        ).astype(np.float32)
        # Subtle deep cold cobalt-slate ambient tint strictly in upper cathedral vault
        vault_y = np.clip(1.0 - yy / float(max(1, self.world_h * 0.72)), 0.0, 1.0)
        self._vault_cobalt = (vault_y * np.exp(-((dx * 2.2) ** 2))).astype(np.float32)

        # Furnace mouth molten core ROI (centered at _fx, _fy)
        self._core_half_w = int(round(self.world_w * 0.145))
        self._core_half_h = int(round(self.world_h * 0.195))
        cw = self._core_half_w * 2
        ch = self._core_half_h * 2
        cy_g, cx_g = np.mgrid[0:ch, 0:cw].astype(np.float32)
        nx = (cx_g - float(self._core_half_w)) / float(max(1, self._core_half_w))
        ny = (cy_g - float(self._core_half_h * 1.08)) / float(max(1, self._core_half_h))
        # Arched refractory furnace chamber aperture mask
        arch_r = np.sqrt((nx * 1.25) ** 2 + (np.minimum(0.0, ny) * 1.05) ** 2)
        in_arch = (np.abs(nx) <= 0.78) & (ny <= 0.56) & ((ny >= 0.0) | (arch_r <= 0.96))
        self._core_mask = in_arch.astype(np.float32)
        # Concentric molten core temperature gradient (hottest near hearth bottom-center)
        r_core = np.sqrt((nx * 1.15) ** 2 + ((ny - 0.12) * 1.10) ** 2)
        self._core_temp = np.clip(1.0 - r_core * 0.92, 0.0, 1.0).astype(np.float32)
        # Convective heat-distortion plume envelope (strongest inside & directly above mouth)
        self._shimmer_mask = np.clip(
            np.exp(-((nx * 1.35) ** 2)) * np.exp(-(((ny + 0.15) * 1.15) ** 2)), 0.0, 1.0
        ).astype(np.float32)
        self._shimmer_rows = np.arange(ch, dtype=np.float32)
        self._shimmer_cols = np.arange(cw, dtype=np.float32)[np.newaxis, :]

    def _bake_plane0_architecture(self):
        """Plane 0: Deep dark foundry trusses, overhead gantry rail & smokestack arches."""
        surf = self.pg.Surface((self.world_w, self.world_h), self.pg.SRCALPHA)
        dark = (7, 8, 12, 255)
        steel = (12, 14, 20, 255)

        # Overhead horizontal gantry girder & truss cross-bracing
        girder_y = int(self.world_h * 0.14)
        self.pg.draw.rect(surf, dark, self.pg.Rect(0, girder_y, self.world_w, 18))
        self.pg.draw.rect(surf, steel, self.pg.Rect(0, girder_y + 18, self.world_w, 5))
        step_x = 46
        for x0 in range(0, self.world_w, step_x):
            self.pg.draw.line(surf, dark, (x0, 0), (x0 + step_x, girder_y), 4)
            self.pg.draw.line(surf, dark, (x0 + step_x, 0), (x0, girder_y), 4)

        # Distant vertical cathedral foundry I-beams & vaulted pipe silhouettes
        for frac_x in (0.08, 0.21, 0.79, 0.92):
            px = int(self.world_w * frac_x)
            self.pg.draw.rect(surf, dark, self.pg.Rect(px - 10, 0, 20, self.world_h))
            self.pg.draw.rect(surf, steel, self.pg.Rect(px - 3, 0, 6, self.world_h))
            # Diagonal structural knee brace
            dir_s = 1 if frac_x < 0.5 else -1
            self.pg.draw.line(
                surf, dark, (px, girder_y + 72), (px + dir_s * 54, girder_y + 16), 8
            )

        # Horizontal dark steam pipes & manifold valves along far rear wall (skip behind furnace)
        f_gap_l = self._fx - int(round(self.world_w * 0.17))
        f_gap_r = self._fx + int(round(self.world_w * 0.17))
        for py in (int(self.world_h * 0.34), int(self.world_h * 0.43)):
            self.pg.draw.rect(surf, dark, self.pg.Rect(0, py, f_gap_l, 9))
            self.pg.draw.rect(surf, dark, self.pg.Rect(f_gap_r, py, self.world_w - f_gap_r, 9))
            for vx in range(64, self.world_w, 128):
                if f_gap_l - 8 <= vx <= f_gap_r + 8:
                    continue
                self.pg.draw.rect(surf, steel, self.pg.Rect(vx - 4, py - 4, 8, 17))
        return surf

    def _bake_plane1_furnace_cutouts(self):  # pylint: disable=too-many-locals,too-many-statements
        """Plane 1: Heavy riveted iron furnace shroud, flue hood & beveled crucible lip."""
        shell = self.pg.Surface((self.world_w, self.world_h), self.pg.SRCALPHA)
        lip_layer = self.pg.Surface((self.world_w, self.world_h), self.pg.SRCALPHA)

        fx, fy = self._fx, self._fy
        fw = int(round(self.world_w * 0.31))
        fh = int(round(self.world_h * 0.58))
        iron = (10, 10, 14, 255)
        iron_hi = (22, 18, 22, 255)
        rivet = (28, 22, 24, 255)

        # Tall tapered chimney flue hood rising to top of foundry
        flue_pts = [
            (fx - int(fw * 0.48), fy - int(fh * 0.22)),
            (fx + int(fw * 0.48), fy - int(fh * 0.22)),
            (fx + int(fw * 0.30), 0),
            (fx - int(fw * 0.30), 0),
        ]
        self.pg.draw.polygon(shell, iron, flue_pts)

        # Heavy side buttresses flanking the arched molten mouth (leaving mouth open!)
        mouth_w = int(round(self._core_half_w * 1.46))
        mouth_top = fy - int(round(self._core_half_h * 0.82))
        mouth_bot = fy + int(round(self._core_half_h * 0.62))
        body_left = fx - fw // 2
        body_right = fx + fw // 2
        base_y = self._floor_y + 10

        # Left & right armored furnace cheek walls
        left_w = (fx - mouth_w // 2) - body_left
        right_w = body_right - (fx + mouth_w // 2)
        wall_h = base_y - (mouth_top - 26)
        self.pg.draw.rect(shell, iron, self.pg.Rect(body_left, mouth_top - 26, left_w, wall_h))
        self.pg.draw.rect(
            shell, iron, self.pg.Rect(fx + mouth_w // 2, mouth_top - 26, right_w, wall_h)
        )
        # Upper lintel & heavy cast arch keystone above molten opening
        self.pg.draw.rect(
            shell, iron, self.pg.Rect(body_left - 8, mouth_top - 34, fw + 16, 42), border_radius=4
        )
        # Smooth arched refractory hood spandrels hugging the curved molten opening cleanly
        arch_rx = mouth_w // 2
        arch_ry = int(round(self._core_half_h * 0.56))
        arch_cy = mouth_top + arch_ry + 4
        for side_s in (-1, 1):
            ax_outer = fx + side_s * (arch_rx + 4)
            spandrel = [(ax_outer, mouth_top - 2), (fx, mouth_top - 2)]
            for step_i in range(11):
                ang = (math.pi * 0.5) * (1.0 - step_i / 10.0)
                px_a = int(round(fx + side_s * arch_rx * math.cos(ang)))
                py_a = int(round(arch_cy - arch_ry * math.sin(ang)))
                spandrel.append((px_a, py_a))
            spandrel.append((ax_outer, arch_cy))
            self.pg.draw.polygon(shell, iron, spandrel)
        # Inner refractory keystone bevel & cast brick seam lines around arch
        for k_ang in (-0.95, -0.55, -0.18, 0.18, 0.55, 0.95):
            r_in = arch_rx + 1
            r_out = arch_rx + 14
            s_a, c_a = math.sin(k_ang), math.cos(k_ang)
            p_in = (int(round(fx + r_in * s_a)), int(round(arch_cy - arch_ry * c_a)))
            p_out = (int(round(fx + r_out * s_a)), int(round(arch_cy - (arch_ry + 14) * c_a)))
            self.pg.draw.line(shell, iron_hi, p_in, p_out, 2)

        # Lower furnace hearth plinth seated cleanly below floor deck (y_ground + epsilon)
        self.pg.draw.rect(
            shell, iron, self.pg.Rect(body_left - 14, mouth_bot, fw + 28, base_y - mouth_bot + 14)
        )
        # Structural vertical iron ribs & subtle rivet studs along furnace cheeks
        for side_s in (-1, 1):
            rx = fx + side_s * int(fw * 0.42)
            rib_rect = self.pg.Rect(rx - 4, mouth_top - 22, 8, base_y - mouth_top)
            self.pg.draw.rect(shell, iron_hi, rib_rect)
            for ry in range(mouth_top - 10, base_y - 12, 22):
                self.pg.draw.circle(shell, rivet, (rx, ry), 2)

        # Crucible lip & pouring spout cutout (drawn on top of molten mouth bottom)
        lip_w = int(mouth_w * 1.18)
        lip_y = mouth_bot - 4
        # Overhanging iron crucible lip apron
        lip_pts = [
            (fx - lip_w // 2, lip_y),
            (fx + lip_w // 2, lip_y),
            (fx + int(lip_w * 0.42), lip_y + 20),
            (fx - int(lip_w * 0.42), lip_y + 20),
        ]
        self.pg.draw.polygon(lip_layer, (14, 12, 15, 255), lip_pts)
        # Central U-shaped pouring spout notch & iron spillway trough
        spout_w = int(mouth_w * 0.30)
        self.pg.draw.rect(
            lip_layer, (18, 14, 16, 255), self.pg.Rect(fx - spout_w // 2 - 6, lip_y - 4, 6, 30)
        )
        self.pg.draw.rect(
            lip_layer, (18, 14, 16, 255), self.pg.Rect(fx + spout_w // 2, lip_y - 4, 6, 30)
        )
        # Heavy bevel edge line along crucible lip (catches warm specular glint dynamically)
        self.pg.draw.line(
            lip_layer,
            (58, 34, 22, 255),
            (fx - lip_w // 2 + 2, lip_y + 1),
            (fx + lip_w // 2 - 2, lip_y + 1),
            2,
        )
        return shell, lip_layer

    def _bake_plane2_floor_deck(self):
        """Plane 2: Dark iron foundry floor grate & recessed rail channels."""
        surf = self.pg.Surface((self.world_w, self.world_h), self.pg.SRCALPHA)
        deck = (9, 9, 13, 255)
        rail = (17, 16, 20, 255)
        self.pg.draw.rect(
            surf, deck, self.pg.Rect(0, self._floor_y, self.world_w, self.world_h - self._floor_y)
        )
        # Iron floor rail line & subtle grate seam ticks
        self.pg.draw.line(surf, rail, (0, self._floor_y + 2), (self.world_w, self._floor_y + 2), 3)
        self.pg.draw.line(
            surf, rail, (0, self._floor_y + 28), (self.world_w, self._floor_y + 28), 2
        )
        for gx in range(0, self.world_w, 38):
            self.pg.draw.line(
                surf, (14, 13, 17, 255), (gx, self._floor_y + 4), (gx - 18, self.world_h), 2
            )
        return surf

    def _bake_plane3_foreground_frame(self):
        """Plane 3: Near-black extreme-foreground stanchions framing left/right edges."""
        surf = self.pg.Surface((self.world_w, self.world_h), self.pg.SRCALPHA)
        fg_col = (4, 4, 6, 255)
        # Left & right vertical dark foreground columns
        self.pg.draw.rect(surf, fg_col, self.pg.Rect(0, 0, 26, self.world_h))
        self.pg.draw.rect(surf, fg_col, self.pg.Rect(self.world_w - 26, 0, 26, self.world_h))
        # Top shadow lintel bar
        self.pg.draw.rect(surf, fg_col, self.pg.Rect(0, 0, self.world_w, 16))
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
            # Visibly dim furnace in Breakdown I (45-60), Breakdown II (97-116) & Outro (149-155)
            # Gentle ember re-ignition ramp on Bars 113-116 leading into Iron Atrium Climax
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
            # Slow cold-hearth awakening ramp across Bars 1-16
            u_in = float(np.clip((bar_f - 1.0) / 16.0, 0.0, 1.0))
            heat = 0.16 + 0.44 * (u_in**1.35) + 0.10 * drums_rms * beat_pulse_1x
            return float(np.clip(heat, 0.14, 0.72)), beat_pulse_1x, False

        # Active industrial/IDM drive sections: 1x beat phase + bass_synth RMS primary drive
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
        # 1) Mostly dark room lit primarily by furnace bounce + faint cold cobalt vault haze
        rgb = np.zeros((self.world_h, self.world_w, 3), dtype=np.float32)
        rgb[:, :, 0] = 4.0
        rgb[:, :, 1] = 5.0
        rgb[:, :, 2] = 8.0

        # Subtle cool cobalt-slate cathedral air in upper dark room (responsive to wide pads)
        cob_g = 0.10 + 0.14 * pads_rms
        rgb[:, :, 0] += self._vault_cobalt * (10.0 * cob_g)
        rgb[:, :, 1] += self._vault_cobalt * (24.0 * cob_g)
        rgb[:, :, 2] += self._vault_cobalt * (46.0 * cob_g)

        # Primary warm furnace bounce & floor sheen scaled strongly by heat (dims in breakdowns)
        b_scale = (heat**1.15) * (0.90 + 0.16 * beat_pulse_1x)
        rgb[:, :, 0] += self._bounce_warm * (112.0 * b_scale)
        rgb[:, :, 1] += self._bounce_warm * (44.0 * b_scale)
        rgb[:, :, 2] += self._bounce_warm * (14.0 * b_scale)

        f_scale = (heat**1.20) * (0.85 + 0.22 * beat_pulse_1x)
        rgb[:, :, 0] += self._floor_glow * (158.0 * f_scale)
        rgb[:, :, 1] += self._floor_glow * (66.0 * f_scale)
        rgb[:, :, 2] += self._floor_glow * (18.0 * f_scale)

        # 2) Detailed molten core gradient inside furnace aperture ROI with heat-shimmer distortion
        x0 = self._fx - self._core_half_w + int(round(parallax_x * 0.42))
        y0 = self._fy - self._core_half_h
        ch, cw = self._core_temp.shape
        x0 = max(0, min(self.world_w - cw, x0))
        y0 = max(0, min(self.world_h - ch, y0))

        # Subtle undulating molten convection ripple in temperature field
        wave_y = np.sin(self._shimmer_rows * 0.16 - t_sec * 4.2)[:, np.newaxis]
        wave_x = np.cos(self._shimmer_cols * 0.11 + t_sec * 2.1)
        convection = 0.055 * heat * (wave_y * wave_x)
        temp = np.clip((self._core_temp + convection) * (0.30 + 0.82 * heat), 0.0, 1.15)

        # Multi-stop blackbody-inspired molten gradient: crimson -> amber -> white-gold core
        core_r = np.clip(temp * 320.0, 0.0, 255.0)
        core_g = np.clip(((temp - 0.18) / 0.82) * 245.0, 0.0, 255.0)
        core_b = np.clip(((temp - 0.56) / 0.46) * 210.0, 0.0, 245.0)
        core_rgb = np.stack((core_r, core_g, core_b), axis=2) * self._core_mask[:, :, np.newaxis]

        # Subtle horizontal convective heat distortion inside & just above furnace mouth
        shim_amp = (0.75 + 2.35 * heat) * (0.88 + 0.18 * beat_pulse_1x)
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
        """Blit a dark flat-prop silhouette and its furnace-driven edge rim light."""
        surf.blit(prop.base_surf, (x_pos, y_pos))
        r_str = float(np.clip(rim_strength, 0.0, 1.0))
        if r_str <= 0.03:
            return
        # Scale pre-baked warm furnace-facing rim mask smoothly by furnace heat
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

    def _draw_crucible_glow_and_sparks(  # pylint: disable=too-many-arguments,too-many-positional-arguments,too-many-locals,too-many-statements
        self,
        surf,
        t_sec: float,
        heat: float,
        beat_pulse_1x: float,
        beat_2x: float,
        high_flux: float,
        parallax_x: float,
    ) -> int:
        """Draw molten crucible lip shimmer, pouring slit glow & 1x/2x ember/spark particles."""
        fx = self._fx + int(round(parallax_x * 0.42))
        mouth_bot = self._fy + int(round(self._core_half_h * 0.62))
        lip_w = int(round(self._core_half_w * 1.46 * 1.02))

        # Molten meniscus & glowing pouring slit along the crucible lip
        lip_r = int(np.clip(80 + 175 * heat, 0, 255))
        lip_g = int(np.clip(28 + 165 * (heat**1.15), 0, 255))
        lip_b = int(np.clip(10 + 95 * (heat**1.6), 0, 255))
        mouth_w = int(round(self._core_half_w * 1.46))
        mouth_top = self._fy - int(round(self._core_half_h * 0.82))
        # Warm inner cheek rim glow inside the furnace frame
        cheek_col = (
            int(np.clip(54 + 145 * heat, 0, 255)),
            int(np.clip(18 + 82 * heat, 0, 255)),
            int(np.clip(8 + 26 * heat, 0, 255)),
        )
        arch_cy = mouth_top + int(round(self._core_half_h * 0.56)) + 6
        for side_s in (-1, 1):
            cx_in = fx + side_s * (mouth_w // 2 + 1)
            self.pg.draw.line(surf, cheek_col, (cx_in, arch_cy), (cx_in, mouth_bot - 4), 2)

        self.pg.draw.line(
            surf,
            (lip_r, lip_g, lip_b),
            (fx - lip_w // 2 + 6, mouth_bot - 5),
            (fx + lip_w // 2 - 6, mouth_bot - 5),
            max(2, int(round(2 + 2 * heat))),
        )
        # Thin glowing molten spillway stream & slag basin sheen beneath central spout
        if heat > 0.24:
            drip_h = int(round(14 + 26 * heat + 4 * beat_pulse_1x))
            self.pg.draw.line(
                surf,
                (min(255, lip_r + 18), min(255, lip_g + 24), min(255, lip_b + 30)),
                (fx, mouth_bot - 2),
                (fx, mouth_bot + drip_h),
                2 if heat < 0.65 else 3,
            )
            pool_w = int(round(22 + 34 * heat))
            pool_y = min(self._floor_y - 3, mouth_bot + drip_h + 2)
            self.pg.draw.ellipse(
                surf,
                (int(lip_r * 0.78), int(lip_g * 0.58), int(lip_b * 0.38)),
                self.pg.Rect(fx - pool_w // 2, pool_y - 3, pool_w, 6),
            )

        # Animated ember (1x) & spark (2x transient flux) particle stream
        pulse_2x = 0.5 + 0.5 * math.sin(beat_2x * math.pi)
        spark_boost = float(np.clip(high_flux * 0.85 + 0.30 * pulse_2x * high_flux, 0.0, 1.0))
        active_count = 0
        rise_h = float(self._core_half_h * 2.25)

        for i in range(self._num_sparks):
            is_2x = bool(self._sp_is_2x[i])
            if is_2x:
                # Secondary sparks surge from 2x transient flux; few fire in quiet breakdowns
                thresh = 0.08 + 0.62 * (float(i - 44) / 64.0)
                if spark_boost * (0.35 + 0.65 * heat) < thresh * 0.45:
                    continue
                spd = float(self._sp_speed[i]) * (1.25 + 0.95 * spark_boost)
            else:
                # Primary warm furnace embers drift gently even in dimmed breakdowns
                if heat < 0.14 and (i % 2 == 1):
                    continue
                spd = float(self._sp_speed[i]) * (0.65 + 0.55 * heat)

            u = (float(self._sp_phase[i]) + t_sec * spd) % 1.0
            px = (
                float(fx)
                + float(self._sp_x0[i]) * (0.70 + 0.55 * u)
                + float(self._sp_drift[i]) * u
                + math.sin(t_sec * float(self._sp_wobble[i]) + float(i)) * (3.0 + 5.0 * u)
            )
            py = float(mouth_bot - 6) - u * rise_h
            ix, iy = int(round(px)), int(round(py))
            if not (4 <= ix < self.world_w - 4 and 4 <= iy < self.world_h - 4):
                continue

            life = max(0.0, 1.0 - u)
            bright = life * (0.55 + 0.55 * heat + (0.45 * spark_boost if is_2x else 0.0))
            cr = int(np.clip(255.0 * bright, 24, 255))
            cg = int(np.clip((185.0 if is_2x else 135.0) * (bright**1.05), 14, 245))
            cb = int(np.clip((92.0 if is_2x else 36.0) * (bright**1.4), 6, 195))

            if is_2x and spark_boost > 0.25:
                tail = int(round(3.0 + 6.0 * spark_boost * life))
                self.pg.draw.line(surf, (cr, cg, cb), (ix, iy), (ix, iy + tail), 1)
                self.pg.draw.circle(surf, (min(255, cr + 25), min(255, cg + 35), cb), (ix, iy), 1)
            else:
                rad = 2 if (life > 0.55 and heat > 0.55) else 1
                self.pg.draw.circle(surf, (cr, cg, cb), (ix, iy), rad)
            active_count += 1

        return active_count

    def render_frame(self, frame_idx: int):  # pylint: disable=too-many-locals,too-many-statements
        """Render deterministic frame_idx onto the native 640x480 pygame Surface."""
        f_idx = int(np.clip(frame_idx, 0, max(0, self.audio.total_frames - 1)))
        t_sec = f_idx / float(max(1, self.audio.fps))

        beat_1x = float(self.audio.beat_1x[f_idx])
        beat_2x = float(self.audio.beat_2x[f_idx])
        bar_f = float(self.audio.bar_float[f_idx])
        bass_rms = float(self.audio.bass_rms[f_idx])
        drums_rms = float(self.audio.drums_rms[f_idx])
        pads_rms = float(self.audio.pads_rms[f_idx])
        high_flux = float(self.audio.high_flux[f_idx])

        beat, beat_prog = camera_beat_for_bar(bar_f)
        heat, beat_pulse_1x, in_breakdown = self._compute_furnace_heat(
            bar_f, beat_1x, bass_rms, drums_rms, pads_rms
        )

        # Very gentle slow breathing parallax drift (zero fast pans!)
        slow_drift_x = 8.0 * math.sin(t_sec * 0.14)
        prop_sway = float(
            (0.45 if in_breakdown else (1.2 + 2.4 * bass_rms)) * math.sin(beat_1x * math.pi)
        )

        # 1) Dark foundry bounce-light backdrop + molten furnace core w/ heat shimmer
        bg_hw = self._render_molten_core_and_backdrop(
            t_sec, heat, beat_pulse_1x, pads_rms, slow_drift_x
        )
        self.pg.surfarray.blit_array(self._world_surf, np.transpose(bg_hw, (1, 0, 2)))

        # 2) Plane 0: Deep background trusses & girders (0.15x parallax)
        p0_x = int(round(slow_drift_x * 0.15))
        self._world_surf.blit(self._bg_arch_surf, (p0_x, 0))
        # Subtle overhead foundry hooks swinging gently on 1x beat
        hook_sway = int(round(prop_sway * 0.9))
        self._blit_silhouette_with_rim(
            self._world_surf,
            self.sprites.gantry_hook,
            int(self.world_w * 0.24) + p0_x + hook_sway,
            int(self.world_h * 0.14),
            rim_strength=heat * 0.52,
        )
        self._blit_silhouette_with_rim(
            self._world_surf,
            self.sprites.gantry_hook,
            int(self.world_w * 0.72) + p0_x - hook_sway,
            int(self.world_h * 0.14),
            rim_strength=heat * 0.52,
        )

        # 3) Plane 1: Focal iron furnace shell, crucible lip & 1x/2x spark stream (0.42x parallax)
        p1_x = int(round(slow_drift_x * 0.42))
        self._world_surf.blit(self._furnace_shell_surf, (p1_x, 0))
        self._world_surf.blit(self._furnace_lip_surf, (p1_x, 0))
        active_sparks = self._draw_crucible_glow_and_sparks(
            self._world_surf, t_sec, heat, beat_pulse_1x, beat_2x, high_flux, slow_drift_x
        )

        # 4) Plane 2: Iron floor deck + track-legged silhouette robots in simple task poses (0.78x)
        p2_x = int(round(slow_drift_x * 0.78))
        self._world_surf.blit(self._floor_deck_surf, (p2_x, 0))

        # Seated floor ingots & track-legged bots (y_ground + 2 px so treads sit flush on deck)
        deck_y = self._floor_y + 4
        sway_y = int(round(prop_sway * 0.65))
        rim_mid = float(np.clip(heat * (0.85 + 0.15 * beat_pulse_1x), 0.10, 1.0))

        self._blit_silhouette_with_rim(
            self._world_surf,
            self.sprites.ingot_stack,
            int(self.world_w * 0.13) + p2_x,
            deck_y - self.sprites.ingot_stack.height,
            rim_strength=rim_mid * 0.68,
        )
        self._blit_silhouette_with_rim(
            self._world_surf,
            self.sprites.bot_tongs_left,
            int(self.world_w * 0.20) + p2_x,
            deck_y - self.sprites.bot_tongs_left.height + sway_y,
            rim_strength=rim_mid * 0.96,
        )
        self._blit_silhouette_with_rim(
            self._world_surf,
            self.sprites.bot_haul_right,
            int(self.world_w * 0.60) + p2_x,
            deck_y - self.sprites.bot_haul_right.height - sway_y,
            rim_strength=rim_mid * 0.94,
        )
        self._blit_silhouette_with_rim(
            self._world_surf,
            self.sprites.bot_inspect_right,
            int(self.world_w * 0.80) + p2_x,
            deck_y - self.sprites.bot_inspect_right.height + (sway_y // 2),
            rim_strength=rim_mid * 0.62,
        )

        # 5) Plane 3: Near-black extreme-foreground stanchions & slow pass-by silhouette (1.22x)
        p3_x = int(round(slow_drift_x * 1.22))
        self._world_surf.blit(self._fg_frame_surf, (p3_x, 0))
        if beat.mode == "passby":
            pb = self.sprites.bot_passby
            # Single calm glide across extreme foreground (no fast motion)
            if beat.side >= 0:
                pb_x = int(round(-pb.width * 0.65 + (self.world_w + pb.width * 0.35) * beat_prog))
            else:
                pb_span = self.world_w + pb.width * 0.35
                pb_x = int(round((self.world_w - pb.width * 0.35) - pb_span * beat_prog))
            pb_y = self.world_h - pb.height + 18 + int(round(prop_sway * 0.4))
            self._blit_silhouette_with_rim(
                self._world_surf, pb, pb_x, pb_y, rim_strength=heat * 0.42
            )

        # 6) Section-locked static/slow camera crop onto native 640x480 canvas
        zoom = beat.zoom + (0.015 * math.sin(beat_prog * math.pi))
        crop_w = max(64, min(self.world_w, int(round(self.width / zoom))))
        crop_h = max(48, min(self.world_h, int(round(self.height / zoom))))
        cx = int(round(beat.focus_x * self.world_w))
        cy = int(round(beat.focus_y * self.world_h))
        rx = int(np.clip(cx - crop_w // 2, 0, self.world_w - crop_w))
        ry = int(np.clip(cy - crop_h // 2, 0, self.world_h - crop_h))
        sub = self._world_surf.subsurface(self.pg.Rect(rx, ry, crop_w, crop_h))
        self.pg.transform.smoothscale(sub, (self.width, self.height), self.canvas)

        # 7) Ordered 4x4 Bayer dithering pass for dark tonal cohesion (zero banding in dark glow)
        raw_wh = self.pg.surfarray.array3d(self.canvas)
        dithered_hw = apply_bayer_dither_rgb(
            np.transpose(raw_wh, (1, 0, 2)), self.bayer_map, levels=28
        )
        self.pg.surfarray.blit_array(self.canvas, np.transpose(dithered_hw, (1, 0, 2)))

        # Minimal low-luminance foundry HUD (kept subtle so dark room & furnace stay primary)
        bar_num = min(self.audio.total_bars, max(1, int(math.floor(bar_f))))
        title_s = self.font_title.render("COBALT ATRIUM // FOUNDRY", True, (186, 134, 92))
        cam_s = self.font_hud.render(f"CAM  {beat.label}", True, (132, 102, 82))
        state_tag = "DIMMED (BASS 0.0)" if in_breakdown else f"HEAT {heat:0.2f}"
        tele_s = self.font_hud.render(
            f"BAR {bar_num:03d}/{self.audio.total_bars:03d}  "
            f"T {format_timestamp(t_sec)}  {state_tag}",
            True,
            (132, 102, 82),
        )
        self.canvas.blit(title_s, (14, 10))
        self.canvas.blit(cam_s, (14, 26))
        self.canvas.blit(tele_s, (14, self.height - 20))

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

    audio_data = extract_cobalt_audio_data(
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
    renderer = CobaltAtriumRenderer(pygame_mod, audio_data, width=NATIVE_W, height=NATIVE_H)
    return renderer, stereo, sr, audio_path


def run_visualizer(track_name: str = "cobalt_atrium") -> int:
    """Launch the interactive 960x720 live Cobalt Atrium flat-prop foundry visualizer."""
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
        f"Cobalt Atrium — Dark Flat-Prop Foundry Visualizer ({PREVIEW_W}x{PREVIEW_H})"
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
    track_name: str = "cobalt_atrium",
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
                # Crisp integer 2x scale preserves ordered 4x4 Bayer dithering aesthetic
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
        description="Dark flat-prop foundry visualizer & 1280x960 MP4 exporter for Cobalt Atrium."
    )
    parser.add_argument(
        "--track", default="cobalt_atrium", help="Track name (default: cobalt_atrium)"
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
    """CLI entrypoint when running visualizer_cobalt_atrium.py directly."""
    args = _parse_args(argv)
    if args.export_video:
        return export_video(track_name=args.track, max_duration=args.duration)
    return run_visualizer(track_name=args.track)


if __name__ == "__main__":
    sys.exit(main())
