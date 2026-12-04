#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-SA-4.0
# Copyright 2026 Dustin Massop
"""Audio-reactive low-poly 3D office visualizer for When The SSH Drops (172 BPM, 152 Bars).

Wired to both ``when_the_ssh_drops`` (6-layer instrumental metal) and
``when_the_ssh_drops_vocal`` (7-layer metal + lead vocals). Supports 1x live preview
(``--preview`` / ``--visualize``) and deterministic 2x supersampled MP4 export
(``--export-video`` / ``--render-video``) muxed directly with ``master.ogg`` via ffmpeg.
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

import numpy as np

from audio_io import load_audio_stereo_and_mono
from config import (
    SAMPLE_RATE,
    format_timestamp,
    track_map_path,
    track_master_ogg,
    track_output_dir,
)

# Display & supersampling defaults
NATIVE_W: int = 640
NATIVE_H: int = 480
PREVIEW_W: int = 960
PREVIEW_H: int = 720
PREVIEW_FPS: int = 30
EXPORT_W: int = 1280
EXPORT_H: int = 960
EXPORT_FPS: int = 30
DEFAULT_BPM: float = 172.0
DEFAULT_TOTAL_BARS: int = 152

# Available stem filenames for audio-reactive binding (graceful fallback to master.ogg)
STEM_FILES: dict[str, tuple[str, ...]] = {
    "drums_metal": ("stem_drums_metal.ogg",),
    "guitar_left": ("stem_guitar_left.ogg",),
    "guitar_right": ("stem_guitar_right.ogg",),
    "bass": ("stem_bass.ogg", "stem_bass_guitar.ogg"),
    "lead_guitar": ("stem_lead_guitar.ogg",),
    "rage_ambience": ("stem_rage_ambience.ogg",),
    "lead_vocals": ("stem_lead_vocals.ogg",),
}


# ---------------------------------------------------------------------------
# Office Floorplan, Landmarks & 6-Beat Storyboard Specification
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DeskSpec:  # pylint: disable=too-many-instance-attributes
    """One workstation in the 10-desk 2-row office layout."""

    desk_id: int
    row: int
    col: int
    x: float
    z: float
    occupied: bool
    is_main_dev: bool = False
    is_neighbor: bool = False
    shirt_rgb: tuple[int, int, int] = (76, 98, 128)
    hair_rgb: tuple[int, int, int] = (46, 38, 34)


@dataclass(frozen=True)
class CeilingLightSpec:
    """One rectangular overhead ceiling fluorescent fixture."""

    light_id: int
    label: str
    pos: tuple[float, float, float]
    size_xz: tuple[float, float]


@dataclass(frozen=True)
class StoryboardBeat:
    """One of the 6 narrative sections spanning bars 1..152 at 172 BPM."""

    beat_id: int
    name: str
    start_bar: int
    end_bar: int
    start_time: str
    end_time: str
    summary: str


# 10 desks arranged in 2 rows of 5 (6 occupied, 4 unoccupied for clean sightlines)
MAIN_DEV_DESK_IDX: int = 2
NEIGHBOR_LEFT_DESK_IDX: int = 1
NEIGHBOR_RIGHT_DESK_IDX: int = 3

DESK_LAYOUT: tuple[DeskSpec, ...] = (
    # Row 0 (front row, Z = -2.0, facing +Z)
    DeskSpec(0, 0, 0, -4.0, -2.0, True, shirt_rgb=(66, 118, 134), hair_rgb=(54, 40, 32)),
    DeskSpec(
        1, 0, 1, -2.0, -2.0, True, is_neighbor=True, shirt_rgb=(82, 132, 92), hair_rgb=(36, 32, 34)
    ),
    DeskSpec(
        2, 0, 2, 0.0, -2.0, True, is_main_dev=True, shirt_rgb=(178, 52, 58), hair_rgb=(34, 30, 36)
    ),
    DeskSpec(
        3, 0, 3, 2.0, -2.0, True, is_neighbor=True, shirt_rgb=(188, 126, 62), hair_rgb=(74, 52, 36)
    ),
    DeskSpec(4, 0, 4, 4.0, -2.0, False),  # Unoccupied for right-side sightline
    # Row 1 (back row, Z = 1.4, facing +Z)
    DeskSpec(5, 1, 0, -4.0, 1.4, False),  # Unoccupied for washroom/server sprint aisle
    DeskSpec(6, 1, 1, -2.0, 1.4, True, shirt_rgb=(104, 88, 152), hair_rgb=(62, 46, 38)),
    DeskSpec(7, 1, 2, 0.0, 1.4, False),   # Unoccupied for center-aisle sightline
    DeskSpec(8, 1, 3, 2.0, 1.4, True, shirt_rgb=(74, 114, 156), hair_rgb=(42, 36, 34)),
    DeskSpec(9, 1, 4, 4.0, 1.4, False),   # Unoccupied for photocopier/kitchenette sightline
)

# 4 distinct overhead rectangular ceiling fluorescent fixtures (Y = 3.28)
CEILING_LIGHTS: tuple[CeilingLightSpec, ...] = (
    CeilingLightSpec(0, "Light 0 (Main Dev Desk)", (0.0, 3.28, -2.0), (1.7, 0.42)),
    CeilingLightSpec(1, "Light 1 (Server Wing)", (-3.6, 3.28, 1.5), (1.7, 0.42)),
    CeilingLightSpec(2, "Light 2 (Center Aisle)", (0.0, 3.28, 1.6), (1.7, 0.42)),
    CeilingLightSpec(3, "Light 3 (Copier / Kitchenette)", (3.6, 3.28, 1.5), (1.7, 0.42)),
)

# Landmark world coordinates (Y up, floor Y = 0.0, ceiling Y = 3.4)
ROOM_HALF_X: float = 7.4
ROOM_MIN_Z: float = -6.0
ROOM_MAX_Z: float = 6.4
ROOM_HEIGHT: float = 3.4

ENTRANCE_DOOR_POS: tuple[float, float, float] = (0.0, 0.0, -6.0)
WASHROOM_DOOR_POS: tuple[float, float, float] = (-7.4, 0.0, 2.1)
SERVER_RACK_POS: tuple[float, float, float] = (-5.7, 0.0, 4.8)
CRASH_CART_POS: tuple[float, float, float] = (-4.3, 0.0, 4.7)
KITCHENETTE_POS: tuple[float, float, float] = (5.4, 0.0, 4.9)
COPIER_POS: tuple[float, float, float] = (5.8, 0.0, 0.2)

# 6-beat narrative storyboard matching tracks/when_the_ssh_drops/song.py SECTIONS
STORYBOARD_BEATS: tuple[StoryboardBeat, ...] = (
    StoryboardBeat(
        0,
        "Cold Steel Intro",
        1,
        16,
        "00:00",
        "00:22",
        "Establishing office pan; 6 devs typing; coworker pours coffee & walks past copier",
    ),
    StoryboardBeat(
        1,
        "Thrash Assault — Verse 1",
        17,
        48,
        "00:22",
        "01:07",
        "Cut to main dev; hits Enter (git push), sips coffee, monitors flood red FAIL on hits",
    ),
    StoryboardBeat(
        2,
        "Iron Chorus 1",
        49,
        72,
        "01:07",
        "01:40",
        "Neighbors roll chairs over pointing; copier jams ejecting paper; Light 0 flickers",
    ),
    StoryboardBeat(
        3,
        "Guitar Solo & Shred Bridge",
        73,
        96,
        "01:40",
        "02:14",
        "Dev sprints past washroom to server rack & crash-cart; Light 0 solo climax flicker",
    ),
    StoryboardBeat(
        4,
        "Crushing Half-Time Breakdown",
        97,
        128,
        "02:14",
        "02:58",
        "Dev hits power switch; SSH DROPPED dim blue room; Lights 1, 2, 3 flicker in sequence",
    ),
    StoryboardBeat(
        5,
        "Final Blitz & Feedback Outro",
        129,
        152,
        "02:58",
        "03:32",
        "Montage: server green, dev slumps on desk, coworker exits washroom, pull-back door",
    ),
)


def beat_for_bar(bar_number: int) -> StoryboardBeat:
    """Return the StoryboardBeat covering a 1-based bar number in [1, 152]."""
    b = max(1, min(DEFAULT_TOTAL_BARS, int(bar_number)))
    for beat in STORYBOARD_BEATS:
        if beat.start_bar <= b <= beat.end_bar:
            return beat
    return STORYBOARD_BEATS[-1]


# ---------------------------------------------------------------------------
# Audio & Multi-Stem Feature Extraction + Light Flicker Timeline
# ---------------------------------------------------------------------------


@dataclass
class OfficeAudioData:  # pylint: disable=too-many-instance-attributes
    """Precomputed per-frame multi-stem envelopes, 1x/2x beat phases & bar timeline."""

    duration_sec: float
    fps: int
    total_frames: int
    bpm: float
    total_bars: int
    title_display: str
    subtitle_display: str
    beat_1x: np.ndarray            # (F,) continuous 1x quarter-note beat phase
    beat_2x: np.ndarray            # (F,) continuous 2x double-time eighth-note phase
    bar_float: np.ndarray          # (F,) continuous 1-based bar position [1.0 .. 153.0)
    drums_rms: np.ndarray          # (F,) [0..1] drums_metal energy
    drums_transient: np.ndarray    # (F,) [0..1] drums_metal snare/kick/china transients
    guitar_l_rms: np.ndarray       # (F,) [0..1] guitar_left energy
    guitar_l_transient: np.ndarray # (F,) [0..1] guitar_left attack transients
    guitar_r_rms: np.ndarray       # (F,) [0..1] guitar_right energy
    bass_rms: np.ndarray           # (F,) [0..1] bass 1x structural RMS
    bass_pulse: np.ndarray         # (F,) [0..1] bass 1x impact pulse
    lead_rms: np.ndarray           # (F,) [0..1] lead_guitar solo energy
    ambience_rms: np.ndarray       # (F,) [0..1] rage_ambience feedback/roar energy
    vocals_rms: np.ndarray         # (F,) [0..1] optional lead_vocals energy
    vocals_transient: np.ndarray   # (F,) [0..1] optional lead_vocals shout/callout spikes
    high_flux: np.ndarray          # (F,) [0..1] 2x high-band transient flux (>2.2 kHz)
    has_vocals: bool
    loaded_stems: tuple[str, ...]


@dataclass(frozen=True)
class FlickerEvent:
    """One scheduled short rapid fluorescent light flicker window."""

    light_id: int
    kind: str
    start_bar: float
    end_bar: float
    peak_bar: float


@dataclass
class OfficeSimulation:
    """Deterministic per-frame light intensities, flicker metadata & particle lists."""

    light_levels: np.ndarray  # (F, 4) float32 in [0.0..1.35] for Lights 0..3
    flicker_events: tuple[FlickerEvent, ...]
    paper_frames: list[list[tuple[float, float, float, float, float, float]]]
    spark_frames: list[list[tuple[float, float, float, float, float]]]


def _smooth_env(arr: np.ndarray, attack: float = 0.65, release: float = 0.22) -> np.ndarray:
    """Fast-attack, controlled-release 1-pole envelope follower."""
    out = np.empty_like(arr, dtype=np.float32)
    cur = 0.0
    a_up = float(np.clip(attack, 0.05, 1.0))
    a_dn = float(np.clip(release, 0.02, 1.0))
    for idx, val in enumerate(arr):
        v = float(val)
        cur += (v - cur) * (a_up if v > cur else a_dn)
        out[idx] = cur
    return out


def _norm_pct(arr: np.ndarray, pct: float = 98.0) -> np.ndarray:
    """Normalize positive signal into [0, 1] using an upper percentile."""
    if arr.size == 0:
        return arr.astype(np.float32)
    ref = float(np.percentile(arr, pct))
    if ref < 1e-6:
        ref = float(np.max(arr))
    if ref < 1e-6:
        return np.zeros_like(arr, dtype=np.float32)
    return np.clip(arr / ref, 0.0, 1.0).astype(np.float32)


def _frame_rms_and_flux(
    sig: np.ndarray,
    total_frames: int,
    hop: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute per-frame RMS and positive onset delta from a mono float32 waveform."""
    rms = np.zeros(total_frames, dtype=np.float32)
    flux = np.zeros(total_frames, dtype=np.float32)
    n_s = sig.shape[0]
    prev = 0.0
    for f in range(total_frames):
        s0 = f * hop
        if s0 >= n_s:
            break
        s1 = min(n_s, s0 + hop)
        seg = sig[s0:s1]
        if seg.size == 0:
            continue
        val = float(np.sqrt(np.mean(seg * seg)))
        rms[f] = val
        flux[f] = max(0.0, val - prev * 0.72)
        prev = val
    return _norm_pct(rms, 97.5), _norm_pct(flux, 98.5)


def _load_optional_office_stems(track_name: str) -> dict[str, np.ndarray]:
    """Load any available stem_*.ogg files from output/<track>/ without failing if absent."""
    out_dir = track_output_dir(track_name)
    loaded: dict[str, np.ndarray] = {}
    if not out_dir.exists():
        return loaded

    for key, candidates in STEM_FILES.items():
        for fname in candidates:
            path = out_dir / fname
            if path.exists():
                try:
                    _, mono, _ = load_audio_stereo_and_mono(path, sample_rate=SAMPLE_RATE)
                    loaded[key] = mono
                    break
                except (OSError, RuntimeError):
                    pass
    return loaded


def extract_office_audio_data(  # pylint: disable=too-many-locals,too-many-branches,too-many-statements
    master_mono: np.ndarray,
    sr: int,
    amap: dict,
    fps: int = PREVIEW_FPS,
    stem_monos: dict[str, np.ndarray] | None = None,
) -> OfficeAudioData:
    """Extract deterministic multi-stem & dual-rate (1x/2x) audio envelopes at target FPS."""
    n_samples = master_mono.shape[0]
    duration_sec = n_samples / float(sr)
    total_frames = max(1, int(round(duration_sec * fps)))
    hop = max(1, int(round(sr / float(fps))))

    bpm = float(amap.get("bpm", DEFAULT_BPM))
    total_bars = int(amap.get("total_bars", DEFAULT_TOTAL_BARS))
    spb_samples = float(amap.get("samples_per_bar", 0))

    t_arr = np.arange(total_frames, dtype=np.float32) / float(fps)
    if spb_samples > 0.0:
        bar_0 = (t_arr * float(sr)) / spb_samples
        beat_1x = (bar_0 * 4.0).astype(np.float32)
    else:
        beat_1x = (t_arr * (bpm / 60.0)).astype(np.float32)
        bar_0 = beat_1x * 0.25
    beat_2x = (beat_1x * 2.0).astype(np.float32)
    bar_float = (1.0 + bar_0).astype(np.float32)

    # Spectral fallback bands extracted from master_mono (always computed for high_flux & fallbacks)
    win_n = 2048
    half_w = win_n // 2
    window = np.hanning(win_n).astype(np.float32)
    freqs = np.fft.rfftfreq(win_n, d=1.0 / float(sr))
    m_low = (freqs >= 25.0) & (freqs < 150.0)
    m_mid = (freqs >= 150.0) & (freqs < 1200.0)
    m_lead = (freqs >= 900.0) & (freqs < 3800.0)
    m_hi = (freqs >= 2200.0) & (freqs <= 14000.0)

    padded = np.pad(master_mono.astype(np.float32), (half_w, half_w))
    raw_low = np.zeros(total_frames, dtype=np.float32)
    raw_mid = np.zeros(total_frames, dtype=np.float32)
    raw_lead = np.zeros(total_frames, dtype=np.float32)
    raw_hi = np.zeros(total_frames, dtype=np.float32)
    raw_hflux = np.zeros(total_frames, dtype=np.float32)

    prev_hi = 0.0
    for f in range(total_frames):
        c0 = f * hop
        seg = padded[c0 : c0 + win_n]
        if seg.shape[0] < win_n:
            seg = np.pad(seg, (0, win_n - seg.shape[0]))
        spec = np.abs(np.fft.rfft(seg * window)).astype(np.float32)
        raw_low[f] = float(np.sqrt(np.mean(spec[m_low] ** 2))) if np.any(m_low) else 0.0
        raw_mid[f] = float(np.sqrt(np.mean(spec[m_mid] ** 2))) if np.any(m_mid) else 0.0
        raw_lead[f] = float(np.sqrt(np.mean(spec[m_lead] ** 2))) if np.any(m_lead) else 0.0
        hi_v = float(np.sqrt(np.mean(spec[m_hi] ** 2))) if np.any(m_hi) else 0.0
        raw_hi[f] = hi_v
        raw_hflux[f] = max(0.0, hi_v - prev_hi * 0.70)
        prev_hi = hi_v

    stems = stem_monos or {}
    loaded_names = tuple(sorted(stems.keys()))
    fps_scale = 30.0 / float(max(15, fps))

    # Drums stem (or high+low master fallback)
    if "drums_metal" in stems and stems["drums_metal"].size > 0:
        d_rms, d_tr = _frame_rms_and_flux(stems["drums_metal"], total_frames, hop)
    else:
        d_rms = _norm_pct(0.55 * raw_low + 0.45 * raw_hi, 97.5)
        d_tr = _norm_pct(raw_hflux, 98.5)

    # Left & Right Guitars
    if "guitar_left" in stems and stems["guitar_left"].size > 0:
        gl_rms, gl_tr = _frame_rms_and_flux(stems["guitar_left"], total_frames, hop)
    else:
        gl_rms = _norm_pct(raw_mid, 97.5)
        gl_tr = _norm_pct(np.maximum(0.0, np.diff(gl_rms, prepend=0.0)), 98.0)

    if "guitar_right" in stems and stems["guitar_right"].size > 0:
        gr_rms, _ = _frame_rms_and_flux(stems["guitar_right"], total_frames, hop)
    else:
        gr_rms = gl_rms.copy()

    # Bass stem
    if "bass" in stems and stems["bass"].size > 0:
        b_rms_raw, b_tr_raw = _frame_rms_and_flux(stems["bass"], total_frames, hop)
    else:
        b_rms_raw = _norm_pct(raw_low, 97.0)
        b_tr_raw = _norm_pct(np.maximum(0.0, np.diff(b_rms_raw, prepend=0.0)), 98.0)

    # Lead guitar stem
    if "lead_guitar" in stems and stems["lead_guitar"].size > 0:
        ld_rms, _ = _frame_rms_and_flux(stems["lead_guitar"], total_frames, hop)
    else:
        ld_rms = _norm_pct(raw_lead, 97.5)

    # Rage ambience stem
    if "rage_ambience" in stems and stems["rage_ambience"].size > 0:
        amb_rms, _ = _frame_rms_and_flux(stems["rage_ambience"], total_frames, hop)
    else:
        amb_rms = _norm_pct(raw_hi * 0.5 + raw_mid * 0.5, 98.0)

    # Optional lead vocals stem
    has_vocals = False
    if "lead_vocals" in stems and stems["lead_vocals"].size > 0:
        if float(np.max(np.abs(stems["lead_vocals"]))) > 1e-4:
            has_vocals = True
            vox_rms, vox_tr = _frame_rms_and_flux(stems["lead_vocals"], total_frames, hop)
        else:
            vox_rms = np.zeros(total_frames, dtype=np.float32)
            vox_tr = np.zeros(total_frames, dtype=np.float32)
    else:
        vox_rms = np.zeros(total_frames, dtype=np.float32)
        vox_tr = np.zeros(total_frames, dtype=np.float32)

    title_display = str(amap.get("title", "When The SSH Drops")).strip() or "When The SSH Drops"
    root = str(amap.get("root_note", "C")).strip()
    scale = str(amap.get("scale", "phrygian_dominant")).replace("_", " ").upper()
    subtitle_display = f"{int(round(bpm))} BPM  •  DROP {root.upper()} {scale}"

    return OfficeAudioData(
        duration_sec=duration_sec,
        fps=fps,
        total_frames=total_frames,
        bpm=bpm,
        total_bars=total_bars,
        title_display=title_display,
        subtitle_display=subtitle_display,
        beat_1x=beat_1x,
        beat_2x=beat_2x,
        bar_float=bar_float,
        drums_rms=_smooth_env(d_rms, 0.72, 0.24 * fps_scale),
        drums_transient=_smooth_env(d_tr, 0.90, 0.34 * fps_scale),
        guitar_l_rms=_smooth_env(gl_rms, 0.68, 0.22 * fps_scale),
        guitar_l_transient=_smooth_env(gl_tr, 0.88, 0.32 * fps_scale),
        guitar_r_rms=_smooth_env(gr_rms, 0.68, 0.22 * fps_scale),
        bass_rms=_smooth_env(b_rms_raw, 0.56, 0.18 * fps_scale),
        bass_pulse=_smooth_env(b_tr_raw, 0.85, 0.28 * fps_scale),
        lead_rms=_smooth_env(ld_rms, 0.62, 0.20 * fps_scale),
        ambience_rms=_smooth_env(amb_rms, 0.48, 0.14 * fps_scale),
        vocals_rms=_smooth_env(vox_rms, 0.70, 0.22 * fps_scale),
        vocals_transient=_smooth_env(vox_tr, 0.90, 0.32 * fps_scale),
        high_flux=_smooth_env(_norm_pct(raw_hflux, 98.5), 0.90, 0.32 * fps_scale),
        has_vocals=has_vocals,
        loaded_stems=loaded_names,
    )


def _find_peak_bar_in_window(
    bar_float: np.ndarray,
    signal: np.ndarray,
    start_bar: float,
    end_bar: float,
    fallback_bar: float,
) -> float:
    """Return the bar position of the strongest signal peak inside [start_bar, end_bar]."""
    mask = (bar_float >= start_bar) & (bar_float <= end_bar)
    idxs = np.flatnonzero(mask)
    if idxs.size == 0:
        return fallback_bar
    sub = signal[idxs]
    if float(np.max(sub)) <= 1e-4:
        return fallback_bar
    best_i = int(idxs[int(np.argmax(sub))])
    return float(bar_float[best_i])


def _rapid_fluorescent_flicker(u: float, seed_phase: float = 0.0) -> float:
    """Deterministic sharp fluorescent ballast strobe pattern across normalized window u in [0, 1].

    Produces crisp dark-off / bright-flash transitions mimicking a failing office tube ballast.
    """
    if u <= 0.0 or u >= 1.0:
        return 1.0
    # Combine high-frequency ballast buzz (~16 Hz) + asymmetric dropout gate
    wave = math.sin(u * 28.0 + seed_phase) * 0.55 + math.sin(u * 61.0 + seed_phase * 1.7) * 0.45
    envelope = math.sin(math.pi * u) ** 0.45
    if wave < -0.10:
        return max(0.06, 0.14 * (1.0 - 0.65 * envelope))
    if wave > 0.38:
        return 1.0 + 0.32 * envelope
    return 0.42 + 0.35 * (1.0 - envelope)


def simulate_office_events(  # pylint: disable=too-many-locals,too-many-branches,too-many-statements
    audio: OfficeAudioData,
) -> OfficeSimulation:
    """Precompute deterministic ceiling light flicker curves, copier paper & server sparks."""
    n_frames = audio.total_frames
    fps = float(max(1, audio.fps))
    dt = 1.0 / fps
    bar_f = audio.bar_float

    # 1) Determine exact flicker trigger bars from audio stems (with deterministic fallbacks)
    # Chorus 1 peak stressed flicker on Light 0 (Bars 61-65)
    chorus_peak_bar = _find_peak_bar_in_window(
        bar_f,
        0.65 * audio.drums_transient + 0.35 * audio.lead_rms,
        61.0,
        66.0,
        63.5,
    )
    ev_chorus = FlickerEvent(
        light_id=0,
        kind="chorus_peak_flicker",
        start_bar=max(60.5, chorus_peak_bar - 0.75),
        end_bar=min(66.5, chorus_peak_bar + 0.75),
        peak_bar=chorus_peak_bar,
    )

    # Guitar Solo climax short rapid flicker on Light 0 inside Bars 88-95 (driven by lead_guitar)
    solo_peak_bar = _find_peak_bar_in_window(
        bar_f,
        audio.lead_rms + 0.25 * audio.drums_transient,
        88.5,
        94.5,
        91.5,
    )
    solo_peak_bar = float(np.clip(solo_peak_bar, 88.8, 94.2))
    ev_solo = FlickerEvent(
        light_id=0,
        kind="solo_climax_flicker",
        start_bar=max(88.0, solo_peak_bar - 0.70),
        end_bar=min(95.0, solo_peak_bar + 0.70),
        peak_bar=solo_peak_bar,
    )

    # 3 heavy late-vocal / breakdown snare slams in Bars 113-128 -> Lights 1, 2, 3 in sequence!
    slam_signal = (
        0.55 * audio.vocals_transient + 0.45 * audio.drums_transient
        if audio.has_vocals
        else 0.75 * audio.drums_transient + 0.25 * audio.high_flux
    )
    bd_windows = (
        (1, "breakdown_slam_1", 114.0, 117.5, 115.5),
        (2, "breakdown_slam_2", 119.0, 122.5, 120.5),
        (3, "breakdown_slam_3", 124.0, 127.5, 125.5),
    )
    bd_events: list[FlickerEvent] = []
    for light_id, kind, w0, w1, default_b in bd_windows:
        pk = _find_peak_bar_in_window(bar_f, slam_signal, w0, w1, default_b)
        pk = float(np.clip(pk, w0 + 0.35, w1 - 0.35))
        bd_events.append(
            FlickerEvent(
                light_id=light_id,
                kind=kind,
                start_bar=max(113.0, pk - 0.55),
                end_bar=min(128.0, pk + 0.55),
                peak_bar=pk,
            )
        )

    flicker_events = (ev_chorus, ev_solo, *bd_events)

    # 2) Evaluate per-frame intensity for all 4 overhead lights [0..3]
    light_levels = np.ones((n_frames, 4), dtype=np.float32)
    for f in range(n_frames):
        b = float(bar_f[f])
        # Base room lighting profile by storyboard section
        if b < 97.0:
            # Bright utilitarian office fluorescent lighting (subtle 1x throb on heavy hits)
            throb = 0.04 * float(audio.drums_transient[f]) if b >= 17.0 else 0.0
            base = np.array([1.0 + throb] * 4, dtype=np.float32)
        elif b < 129.0:
            # Crushing Half-Time Breakdown (Bars 97-128): SSH dropped -> dim moody emergency room!
            drop_in = _smoothstep(97.0, 99.5, b)
            dim_lvl = 1.0 - 0.78 * drop_in
            # Light 0 stays dead/very dim near the tripped breaker; Lights 1-3 wait in dim gloom
            base = np.array(
                [dim_lvl * 0.62, dim_lvl * 0.85, dim_lvl * 0.85, dim_lvl * 0.85],
                dtype=np.float32,
            )
        elif b < 145.0:
            # Final Blitz (Bars 129-144): power surges back online cleanly
            rec = _smoothstep(129.0, 132.5, b)
            lvl = 0.24 + 0.78 * rec
            base = np.array([lvl, lvl, lvl, lvl], dtype=np.float32)
        else:
            # Feedback Outro (Bars 145-152): lights stabilize cleanly warm-white
            base = np.array([0.96, 0.96, 0.96, 0.96], dtype=np.float32)

        # Apply scheduled rapid fluorescent flicker windows
        for ev in flicker_events:
            if ev.start_bar <= b <= ev.end_bar:
                u = (b - ev.start_bar) / max(1e-4, ev.end_bar - ev.start_bar)
                flk = _rapid_fluorescent_flicker(u, seed_phase=ev.light_id * 1.9 + ev.start_bar)
                if ev.kind.startswith("breakdown_slam"):
                    # In dim breakdown, the fluorescent tube violently surges & strobes bright/off!
                    if flk > 0.75:
                        base[ev.light_id] = 1.25 * flk
                    elif flk < 0.25:
                        base[ev.light_id] = 0.05
                    else:
                        base[ev.light_id] = 0.58 * flk
                else:
                    base[ev.light_id] *= flk

        light_levels[f] = np.clip(base, 0.04, 1.38)

    # 3) Deterministic particles: copier paper ejection (Chorus 1) & server sparks (Breakdown)
    rng = np.random.default_rng(17209)
    papers: list[list[float]] = []  # [x, y, z, vx, vy, vz, age, max_age, pitch, yaw]
    sparks: list[list[float]] = []  # [x, y, z, vx, vy, vz, age, max_age]
    paper_frames: list[list[tuple[float, float, float, float, float, float]]] = []
    spark_frames: list[list[tuple[float, float, float, float, float]]] = []

    paper_accum = 0.0
    spark_accum = 0.0

    for f in range(n_frames):
        b = float(bar_f[f])
        d_tr = float(audio.drums_transient[f])
        hi_f = float(audio.high_flux[f])
        b_rms = float(audio.bass_rms[f])

        # Photocopier paper jam burst during Iron Chorus 1 (Bars 49-72)
        if 49.0 <= b < 73.0:
            rate = 4.5 + 14.0 * d_tr + 7.5 * hi_f
            paper_accum += rate * dt
            while paper_accum >= 1.0:
                paper_accum -= 1.0
                papers.append(
                    [
                        COPIER_POS[0] - 0.55,
                        1.08,
                        COPIER_POS[2] + float(rng.uniform(-0.18, 0.18)),
                        float(rng.uniform(-2.6, -1.35)),
                        float(rng.uniform(1.1, 2.25)),
                        float(rng.uniform(-0.85, 0.85)),
                        0.0,
                        float(rng.uniform(1.3, 2.3)),
                        float(rng.uniform(0.0, 6.28)),
                        float(rng.uniform(0.0, 6.28)),
                    ]
                )

        # Electrical sparks from server rack when SSH drops at Bar 97-128 (strongest at switch slam)
        if 97.0 <= b < 129.0:
            burst_boost = 28.0 if (98.0 <= b <= 102.5) else 0.0
            s_rate = burst_boost + 4.0 + 18.0 * d_tr + 8.0 * hi_f + 5.0 * b_rms
            spark_accum += s_rate * dt
            while spark_accum >= 1.0:
                spark_accum -= 1.0
                sparks.append(
                    [
                        SERVER_RACK_POS[0] + 0.52,
                        1.45 + float(rng.uniform(-0.35, 0.55)),
                        SERVER_RACK_POS[2] + float(rng.uniform(-0.32, 0.32)),
                        float(rng.uniform(0.45, 2.4)),
                        float(rng.uniform(0.5, 2.2)),
                        float(rng.uniform(-1.3, 1.3)),
                        0.0,
                        float(rng.uniform(0.35, 0.95)),
                    ]
                )

        # Step fluttering paper sheets
        next_papers: list[list[float]] = []
        p_snap: list[tuple[float, float, float, float, float, float]] = []
        for p in papers:
            p[6] += dt
            if p[6] >= p[7] or p[1] <= 0.03:
                continue
            p[3] *= 1.0 - 0.85 * dt
            p[4] -= 2.9 * dt
            p[5] *= 1.0 - 0.85 * dt
            p[0] += p[3] * dt
            p[1] = max(0.03, p[1] + p[4] * dt)
            p[2] += p[5] * dt
            p[8] += 4.5 * dt
            p[9] += 3.2 * dt
            next_papers.append(p)
            p_snap.append((p[0], p[1], p[2], p[8], p[9], 1.0 - p[6] / p[7]))
        papers = next_papers[-28:]
        paper_frames.append(p_snap[-28:])

        # Step electrical sparks
        next_sparks: list[list[float]] = []
        s_snap: list[tuple[float, float, float, float, float]] = []
        for sp in sparks:
            sp[6] += dt
            if sp[6] >= sp[7] or sp[1] <= 0.02:
                continue
            sp[4] -= 6.8 * dt
            sp[0] += sp[3] * dt
            sp[1] = max(0.02, sp[1] + sp[4] * dt)
            sp[2] += sp[5] * dt
            life = sp[6] / sp[7]
            bright = max(0.0, 1.0 - life * life)
            next_sparks.append(sp)
            s_snap.append((sp[0], sp[1], sp[2], 0.045 * (1.0 - 0.35 * life), bright))
        sparks = next_sparks[-32:]
        spark_frames.append(s_snap[-32:])

    return OfficeSimulation(
        light_levels=light_levels,
        flicker_events=flicker_events,
        paper_frames=paper_frames,
        spark_frames=spark_frames,
    )


# ---------------------------------------------------------------------------
# Math & Low-Poly 3D Geometry Batch Helper
# ---------------------------------------------------------------------------


def _smoothstep(edge0: float, edge1: float, val: float) -> float:
    """Cubic Hermite smoothstep clamped to [0, 1]."""
    if edge1 <= edge0:
        return 1.0 if val >= edge1 else 0.0
    u = max(0.0, min(1.0, (val - edge0) / (edge1 - edge0)))
    return u * u * (3.0 - 2.0 * u)


def _lerp(a: float, b: float, t: float) -> float:
    k = max(0.0, min(1.0, float(t)))
    return a + (b - a) * k


def _lerp_vec3(a: np.ndarray, b: np.ndarray, t: float) -> np.ndarray:
    k = max(0.0, min(1.0, float(t)))
    return (a * (1.0 - k) + b * k).astype(np.float32)


def _rot_y(yaw: float) -> np.ndarray:
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float32)


def _rot_x(pitch: float) -> np.ndarray:
    c, s = math.cos(pitch), math.sin(pitch)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=np.float32)


def _rot_z(roll: float) -> np.ndarray:
    c, s = math.cos(roll), math.sin(roll)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)


_EYE3: np.ndarray = np.eye(3, dtype=np.float32)


class PolyBatch:
    """Collects flat-shaded low-poly 3D vertices, triangles, RGB colors, emissive & sort bias."""

    def __init__(self) -> None:
        self.verts: list[tuple[float, float, float]] = []
        self.faces: list[tuple[int, int, int]] = []
        self.colors: list[tuple[int, int, int]] = []
        self.emissive: list[bool] = []
        self.bias: list[float] = []

    def add_v(self, x: float, y: float, z: float) -> int:
        """Append a 3D vertex and return its index."""
        idx = len(self.verts)
        self.verts.append((float(x), float(y), float(z)))
        return idx

    def add_tri(  # pylint: disable=too-many-arguments,too-many-positional-arguments
        self,
        a: int,
        b: int,
        c: int,
        color: tuple[int, int, int],
        emissive: bool = False,
        bias: float = 0.0,
    ) -> None:
        """Append one flat-shaded triangle."""
        self.faces.append((a, b, c))
        self.colors.append(color)
        self.emissive.append(emissive)
        self.bias.append(bias)

    def add_quad(  # pylint: disable=too-many-arguments,too-many-positional-arguments
        self,
        a: int,
        b: int,
        c: int,
        d: int,
        color: tuple[int, int, int],
        emissive: bool = False,
        bias: float = 0.0,
    ) -> None:
        """Append a quad split into two triangles."""
        self.add_tri(a, b, c, color, emissive=emissive, bias=bias)
        self.add_tri(a, c, d, color, emissive=emissive, bias=bias)

    def add_box(  # pylint: disable=too-many-arguments,too-many-positional-arguments,too-many-locals
        self,
        center: tuple[float, float, float] | np.ndarray,
        sx: float,
        sy: float,
        sz: float,
        color: tuple[int, int, int],
        rot: np.ndarray | None = None,
        emissive: bool = False,
        bias: float = 0.0,
    ) -> None:
        """Append an axis-aligned or oriented 3D box centered at `center`."""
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
        c_arr = np.asarray(center, dtype=np.float32)
        world = (local @ rot.T + c_arr) if rot is not None else (local + c_arr)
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
            )

    def add_limb(  # pylint: disable=too-many-arguments,too-many-positional-arguments,too-many-locals
        self,
        p0: np.ndarray,
        p1: np.ndarray,
        radius: float,
        color: tuple[int, int, int],
        bias: float = 0.0,
    ) -> None:
        """Append a clean 4-sided low-poly capsule/box limb connecting 3D joints p0 -> p1."""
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
        dirs = (u, v, -u, -v)
        b0 = [self.add_v(*(p0 + d * radius)) for d in dirs]
        b1 = [self.add_v(*(p1 + d * (radius * 0.88))) for d in dirs]
        for i in range(4):
            j = (i + 1) % 4
            self.add_quad(b0[i], b0[j], b1[j], b1[i], color, bias=bias)
        self.add_quad(b0[0], b0[3], b0[2], b0[1], color, bias=bias)
        self.add_quad(b1[0], b1[1], b1[2], b1[3], color, bias=bias)

    def add_octahedron(  # pylint: disable=too-many-arguments,too-many-positional-arguments
        self,
        center: tuple[float, float, float] | np.ndarray,
        radius: float,
        color: tuple[int, int, int],
        emissive: bool = False,
        bias: float = 0.0,
    ) -> None:
        """Append a low-poly 8-face spark/mug/indicator octahedron."""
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
            self.add_tri(ring[i], ring[j], top, color, emissive=emissive, bias=bias)
            self.add_tri(ring[j], ring[i], bot, color, emissive=emissive, bias=bias)


# ---------------------------------------------------------------------------
# Low-Poly 3D Office Scene Builders (Environment, Desks, Landmarks, Characters)
# ---------------------------------------------------------------------------


def _screen_mode_for_bar(bar_num: float, is_main: bool) -> str:
    """Return monitor state string ('green', 'fail', 'dropped', 'reboot', 'fade')."""
    if bar_num < 26.0:
        return "green"
    if bar_num < 97.0:
        if is_main or bar_num >= 49.0:
            return "fail"
        return "green" if bar_num < 38.0 else "fail"
    if bar_num < 129.0:
        return "dropped"
    if bar_num < 145.0:
        return "reboot"
    return "fade"


def _append_room_shell(  # pylint: disable=too-many-locals,too-many-statements
    batch: PolyBatch,
    light_levels: np.ndarray,
    cam_pos: np.ndarray,
) -> None:
    """Append office floor tiles, walls, glass/wood entrance door, washroom alcove & 4 lights."""
    # Floor checkerboard carpet tiles (clean spatial depth readability)
    tile_step = 2.4
    xs = np.arange(-ROOM_HALF_X, ROOM_HALF_X, tile_step)
    zs = np.arange(ROOM_MIN_Z, ROOM_MAX_Z, tile_step)
    for ix, x0 in enumerate(xs):
        x1 = min(ROOM_HALF_X, float(x0 + tile_step))
        for iz, z0 in enumerate(zs):
            z1 = min(ROOM_MAX_Z, float(z0 + tile_step))
            col = (68, 74, 86) if ((ix + iz) % 2 == 0) else (60, 66, 78)
            v0 = batch.add_v(float(x0), 0.0, float(z0))
            v1 = batch.add_v(x1, 0.0, float(z0))
            v2 = batch.add_v(x1, 0.0, z1)
            v3 = batch.add_v(float(x0), 0.0, z1)
            batch.add_quad(v0, v1, v2, v3, col, bias=1.2)

    # Ceiling plane (subtle acoustic tile grey)
    c0 = batch.add_v(-ROOM_HALF_X, ROOM_HEIGHT, ROOM_MIN_Z)
    c1 = batch.add_v(ROOM_HALF_X, ROOM_HEIGHT, ROOM_MIN_Z)
    c2 = batch.add_v(ROOM_HALF_X, ROOM_HEIGHT, ROOM_MAX_Z)
    c3 = batch.add_v(-ROOM_HALF_X, ROOM_HEIGHT, ROOM_MAX_Z)
    batch.add_quad(c0, c3, c2, c1, (164, 170, 180), bias=1.4)

    # Back wall (Z = ROOM_MAX_Z) + dark baseboard
    w_col = (182, 188, 196)
    base_col = (54, 58, 68)
    bw0 = batch.add_v(-ROOM_HALF_X, 0.0, ROOM_MAX_Z)
    bw1 = batch.add_v(ROOM_HALF_X, 0.0, ROOM_MAX_Z)
    bw2 = batch.add_v(ROOM_HALF_X, ROOM_HEIGHT, ROOM_MAX_Z)
    bw3 = batch.add_v(-ROOM_HALF_X, ROOM_HEIGHT, ROOM_MAX_Z)
    batch.add_quad(bw0, bw1, bw2, bw3, w_col, bias=1.0)
    batch.add_box((0.0, 0.09, ROOM_MAX_Z - 0.04), ROOM_HALF_X * 2.0, 0.18, 0.08, base_col)

    # Right wall (X = +ROOM_HALF_X)
    rw0 = batch.add_v(ROOM_HALF_X, 0.0, ROOM_MIN_Z)
    rw1 = batch.add_v(ROOM_HALF_X, 0.0, ROOM_MAX_Z)
    rw2 = batch.add_v(ROOM_HALF_X, ROOM_HEIGHT, ROOM_MAX_Z)
    rw3 = batch.add_v(ROOM_HALF_X, ROOM_HEIGHT, ROOM_MIN_Z)
    batch.add_quad(rw0, rw1, rw2, rw3, (172, 178, 188), bias=1.0)
    batch.add_box(
        (ROOM_HALF_X - 0.04, 0.09, 0.2), 0.08, 0.18, ROOM_MAX_Z - ROOM_MIN_Z, base_col
    )

    # Left wall (X = -ROOM_HALF_X) with Washroom Side Alcove recessed around Z in [1.1, 3.1]
    lw_a0 = batch.add_v(-ROOM_HALF_X, 0.0, ROOM_MIN_Z)
    lw_a1 = batch.add_v(-ROOM_HALF_X, 0.0, 1.1)
    lw_a2 = batch.add_v(-ROOM_HALF_X, ROOM_HEIGHT, 1.1)
    lw_a3 = batch.add_v(-ROOM_HALF_X, ROOM_HEIGHT, ROOM_MIN_Z)
    batch.add_quad(lw_a1, lw_a0, lw_a3, lw_a2, (172, 178, 188), bias=1.0)

    lw_b0 = batch.add_v(-ROOM_HALF_X, 0.0, 3.1)
    lw_b1 = batch.add_v(-ROOM_HALF_X, 0.0, ROOM_MAX_Z)
    lw_b2 = batch.add_v(-ROOM_HALF_X, ROOM_HEIGHT, ROOM_MAX_Z)
    lw_b3 = batch.add_v(-ROOM_HALF_X, ROOM_HEIGHT, 3.1)
    batch.add_quad(lw_b1, lw_b0, lw_b3, lw_b2, (172, 178, 188), bias=1.0)

    # Recessed washroom side alcove (X from -7.4 to -8.5, Z in [1.1, 3.1])
    alc_x = -ROOM_HALF_X - 1.1
    batch.add_box((alc_x + 0.55, 0.02, 2.1), 1.1, 0.04, 2.0, (82, 92, 102))
    batch.add_box((alc_x + 0.55, ROOM_HEIGHT - 0.05, 2.1), 1.1, 0.1, 2.0, (148, 154, 166))
    batch.add_box((alc_x + 0.55, 1.7, 1.1), 1.1, ROOM_HEIGHT, 0.08, (152, 160, 172))
    batch.add_box((alc_x + 0.55, 1.7, 3.1), 1.1, ROOM_HEIGHT, 0.08, (152, 160, 172))
    # Washroom door + frame + brass handle + restroom sign plaque
    batch.add_box((alc_x + 0.06, 1.12, 2.1), 0.12, 2.24, 1.15, (64, 98, 114))
    batch.add_box((alc_x + 0.14, 1.05, 2.48), 0.08, 0.08, 0.16, (218, 188, 96))
    batch.add_box(
        (-ROOM_HALF_X + 0.05, 2.55, 2.1), 0.08, 0.34, 0.72, (46, 128, 152), emissive=True
    )
    batch.add_box(
        (-ROOM_HALF_X + 0.09, 2.55, 2.1), 0.04, 0.14, 0.42, (226, 240, 248), emissive=True
    )

    # Front glass/wood entrance wall (Z = ROOM_MIN_Z): only draw side panels + open glass door frame
    # so the camera can pull cleanly back through the glass entrance doorway in Bars 145-152!
    if float(cam_pos[2]) < ROOM_MIN_Z + 12.0:
        # Left & right wall wings around the central glass entrance (X in [-1.5, 1.5])
        batch.add_box((-4.45, 1.7, ROOM_MIN_Z), 5.9, ROOM_HEIGHT, 0.14, (162, 168, 178))
        batch.add_box((4.45, 1.7, ROOM_MIN_Z), 5.9, ROOM_HEIGHT, 0.14, (162, 168, 178))
        # Upper transom header above door
        batch.add_box((0.0, 2.88, ROOM_MIN_Z), 3.0, 1.04, 0.16, (112, 82, 58))
        # Wood door jambs & horizontal mullion accents (leaving central glass aperture clear!)
        wood_col = (118, 82, 52)
        batch.add_box((-1.45, 1.22, ROOM_MIN_Z), 0.16, 2.44, 0.22, wood_col)
        batch.add_box((1.45, 1.22, ROOM_MIN_Z), 0.16, 2.44, 0.22, wood_col)
        batch.add_box((0.0, 2.38, ROOM_MIN_Z), 3.0, 0.14, 0.22, wood_col)
        # Subtle glass edge highlights + steel push handle on right edge of doorway
        batch.add_box((-1.28, 1.18, ROOM_MIN_Z), 0.12, 2.26, 0.06, (132, 186, 212), emissive=False)
        batch.add_box((1.28, 1.18, ROOM_MIN_Z), 0.12, 2.26, 0.06, (132, 186, 212), emissive=False)
        batch.add_box((1.06, 1.05, ROOM_MIN_Z - 0.10), 0.07, 0.42, 0.08, (206, 212, 222))

    # 4 Overhead Ceiling Fluorescent Light Fixtures (Light 0..3)
    for spec in CEILING_LIGHTS:
        lvl = float(light_levels[spec.light_id])
        lx, ly, lz = spec.pos
        sx, sz = spec.size_xz
        # Metallic ceiling fixture housing
        batch.add_box((lx, ly + 0.06, lz), sx + 0.16, 0.08, sz + 0.14, (108, 114, 126))
        # Emissive fluorescent diffuser tube panel reflecting live flicker level!
        r_c = int(np.clip(45.0 + 210.0 * lvl, 28, 255))
        g_c = int(np.clip(54.0 + 200.0 * lvl, 34, 255))
        b_c = int(np.clip(68.0 + 188.0 * lvl, 42, 255))
        batch.add_box((lx, ly - 0.01, lz), sx, 0.06, sz, (r_c, g_c, b_c), emissive=True, bias=-0.1)


def _append_desk_and_monitors(  # pylint: disable=too-many-arguments,too-many-positional-arguments,too-many-locals,too-many-branches,too-many-statements
    batch: PolyBatch,
    desk: DeskSpec,
    bar_f: float,
    drums_tr: float,
    guitar_tr: float,
    amb_rms: float,
    chair_dx: float = 0.0,
    chair_dz: float = 0.0,
    chair_yaw: float = 0.0,
    mug_on_desk: bool = True,
) -> None:
    """Append one low-poly box desk, rolling task chair, keyboard, mug & dual code monitors."""
    dx, dz = desk.x, desk.z
    # Desktop slab + slim steel legs
    top_col = (168, 134, 96) if desk.is_main_dev else (146, 124, 98)
    leg_col = (64, 68, 78)
    batch.add_box((dx, 0.74, dz), 1.56, 0.07, 0.82, top_col)
    for sx in (-0.72, 0.72):
        for sz in (-0.34, 0.34):
            batch.add_box((dx + sx, 0.36, dz + sz), 0.07, 0.72, 0.07, leg_col)

    # Low-poly keyboard & mouse
    batch.add_box((dx - 0.04, 0.79, dz - 0.12), 0.46, 0.03, 0.16, (44, 48, 56))
    batch.add_box((dx + 0.30, 0.79, dz - 0.12), 0.09, 0.03, 0.12, (56, 60, 70))

    # Coffee mug on desk (omitted when Main Dev lifts it to sip!)
    if mug_on_desk:
        mug_col = (224, 72, 66) if desk.is_main_dev else (218, 222, 228)
        batch.add_box((dx + 0.54, 0.84, dz - 0.16), 0.09, 0.12, 0.09, mug_col)

    # Dual monitors angled slightly toward the seated dev (facing -Z toward chair at dz - 0.62)
    screen_mode = _screen_mode_for_bar(bar_f, desk.is_main_dev)
    fade_k = 1.0 - _smoothstep(145.5, 151.2, bar_f) if screen_mode == "fade" else 1.0
    fail_flash = min(1.0, 0.35 + 0.95 * max(drums_tr, guitar_tr))

    for m_idx, (mx_off, m_yaw) in enumerate(((-0.34, 0.22), (0.34, -0.22))):
        rot_m = _rot_y(m_yaw)
        mc = np.array([dx + mx_off, 1.08, dz + 0.22], dtype=np.float32)
        # Monitor stand + bezel
        batch.add_box((dx + mx_off, 0.85, dz + 0.24), 0.08, 0.20, 0.08, (46, 50, 58))
        batch.add_box((dx + mx_off, 0.78, dz + 0.24), 0.22, 0.03, 0.18, (46, 50, 58))
        batch.add_box(mc, 0.56, 0.36, 0.045, (32, 36, 44), rot=rot_m)

        # Screen backdrop & dynamic horizontal terminal/code status bars
        fwd_screen = rot_m @ np.array([0.0, 0.0, -0.026], dtype=np.float32)
        if screen_mode == "dropped":
            bg_c = (18, 10, 14)
        elif screen_mode == "fail":
            bg_c = (int(42 + 44 * fail_flash), 14, 18)
        elif screen_mode == "fade":
            bg_c = (int(18 * fade_k + 10), int(26 * fade_k + 10), int(24 * fade_k + 12))
        else:
            bg_c = (16, 30, 26)
        batch.add_box(mc + fwd_screen, 0.50, 0.30, 0.01, bg_c, rot=rot_m, emissive=True, bias=-0.05)

        # 3 horizontal code/terminal status bars per monitor
        for row_i, y_off in enumerate((0.08, 0.0, -0.08)):
            phase_shift = (desk.desk_id * 3 + m_idx * 5 + row_i) % 7
            bar_w = 0.24 + 0.18 * (0.5 + 0.5 * math.sin(bar_f * 1.4 + phase_shift))
            if screen_mode in ("green", "reboot"):
                b_col = (56, 224, 126) if row_i != 1 else (94, 242, 168)
            elif screen_mode == "fail":
                # Flashing red FAIL blocks locked tightly to drums_metal & guitar_left transients!
                pulse = 0.55 + 0.45 * fail_flash
                if (row_i + m_idx) % 2 == 0:
                    b_col = (int(min(255, 245 * pulse)), int(38 * pulse), int(44 * pulse))
                else:
                    b_col = (int(min(255, 255 * pulse)), int(136 * pulse), 36)
                bar_w = 0.34 + 0.10 * fail_flash
            elif screen_mode == "dropped":
                # Disconnected SSH: dark screen with sparse pulsing crimson error line
                blink = 1.0 if (math.sin(bar_f * 4.5 + row_i) > 0.1 or amb_rms > 0.45) else 0.25
                b_col = (int(185 * blink), 18, 22) if row_i == 1 else (28, 14, 18)
                bar_w = 0.36 if row_i == 1 else 0.16
            else:
                # Outro fade out
                b_col = (
                    int(48 * fade_k + 12),
                    int(196 * fade_k + 12),
                    int(114 * fade_k + 12),
                )
            bar_local = np.array([-0.22 + bar_w * 0.5, y_off, -0.032], dtype=np.float32)
            bar_pos = mc + rot_m @ bar_local
            batch.add_box(bar_pos, bar_w, 0.045, 0.008, b_col, rot=rot_m, emissive=True, bias=-0.08)

    # Rolling task chair behind desk (default Z = dz - 0.64)
    cx = dx + chair_dx
    cz = dz - 0.64 + chair_dz
    rot_c = _rot_y(chair_yaw)
    chair_col = (48, 52, 62) if not desk.is_main_dev else (66, 44, 52)
    batch.add_box((cx, 0.08, cz), 0.46, 0.06, 0.08, (40, 44, 52), rot=rot_c)
    batch.add_box((cx, 0.08, cz), 0.08, 0.06, 0.46, (40, 44, 52), rot=rot_c)
    batch.add_box((cx, 0.27, cz), 0.07, 0.36, 0.07, (54, 58, 68))
    batch.add_box((cx, 0.48, cz), 0.48, 0.07, 0.46, chair_col, rot=rot_c)
    back_pos = np.array([cx, 0.78, cz], dtype=np.float32) + rot_c @ np.array(
        [0.0, 0.0, -0.21], dtype=np.float32
    )
    batch.add_box(back_pos, 0.46, 0.56, 0.07, chair_col, rot=rot_c)


def _append_server_corner(  # pylint: disable=too-many-locals,too-many-branches,too-many-statements
    batch: PolyBatch,
    bar_f: float,
    beat_2x: float,
    drums_tr: float,
    lead_rms: float,
) -> None:
    """Append dark server rack cabinet, LED strips, status beacon & crash-cart laptop."""
    sx, _, sz = SERVER_RACK_POS
    # Dark steel rack cabinet
    batch.add_box((sx, 1.18, sz), 1.12, 2.36, 0.96, (34, 38, 46))
    batch.add_box((sx + 0.57, 1.18, sz), 0.05, 2.22, 0.84, (24, 28, 34))

    # Horizontal server rack blade faces + blinking green/amber LED strips
    ssh_dropped = 98.0 <= bar_f < 129.0
    alert_red = 49.0 <= bar_f < 98.0
    rebooting = 129.0 <= bar_f < 134.0

    for u_idx in range(6):
        uy = 0.42 + u_idx * 0.30
        batch.add_box((sx + 0.59, uy, sz), 0.04, 0.20, 0.76, (44, 48, 58))
        # Individual blinking LED strip indicators
        blink_on = math.sin(beat_2x * 3.1 + u_idx * 1.37) > -0.15
        if ssh_dropped:
            led_c = (38, 14, 16) if (u_idx != 2 or not blink_on) else (160, 26, 28)
        elif alert_red:
            led_c = (245, 168, 42) if (blink_on and u_idx % 2 == 0) else (238, 44, 48)
        elif rebooting:
            # Rebooting cascade from bottom to top turning bright green!
            prog = (bar_f - 129.0) / 5.0
            led_c = (62, 244, 134) if (u_idx / 6.0) <= prog else (245, 178, 48)
        else:
            led_c = (56, 232, 128) if blink_on else (228, 172, 52)
        batch.add_box(
            (sx + 0.62, uy, sz - 0.16), 0.03, 0.05, 0.26, led_c, emissive=True, bias=-0.06
        )

    # Prominent status beacon on top of rack: steady green -> rapid blinking red -> dark -> green
    if bar_f < 36.0:
        beacon_c = (52, 236, 126)
    elif bar_f < 98.0:
        rapid = math.sin(beat_2x * 6.4) > 0.0 or drums_tr > 0.55
        beacon_c = (255, 36, 42) if rapid else (96, 16, 20)
    elif bar_f < 129.0:
        beacon_c = (30, 14, 16)
    elif bar_f < 133.5:
        rapid_g = math.sin(beat_2x * 5.2) > 0.0
        beacon_c = (72, 255, 146) if rapid_g else (242, 186, 48)
    else:
        beacon_c = (56, 242, 134)

    batch.add_box((sx, 2.42, sz), 0.28, 0.14, 0.28, (50, 54, 64))
    batch.add_octahedron((sx, 2.58, sz), 0.16, beacon_c, emissive=True, bias=-0.08)

    # Power switch box on side of rack (slammed at Bar 97-101!)
    sw_col = (224, 48, 48) if not ssh_dropped else (84, 24, 28)
    batch.add_box((sx + 0.61, 1.28, sz + 0.32), 0.08, 0.18, 0.14, sw_col, emissive=not ssh_dropped)

    # Wheeled crash-cart + open glowing laptop right beside server rack
    cx, _, cz = CRASH_CART_POS
    batch.add_box((cx, 0.92, cz), 0.72, 0.06, 0.56, (108, 114, 126))
    batch.add_box((cx, 0.46, cz), 0.12, 0.88, 0.12, (62, 68, 78))
    batch.add_box((cx, 0.08, cz), 0.58, 0.08, 0.46, (44, 48, 56))
    # Crash-cart laptop base + angled lid facing +X (toward main dev standing at X=-3.55)
    batch.add_box((cx, 0.97, cz), 0.38, 0.03, 0.28, (46, 52, 62))
    lid_rot = _rot_z(0.28)
    if 73.0 <= bar_f < 98.0:
        lid_c = (242, 62, 58)
    elif ssh_dropped:
        lid_c = (28, 16, 22)
    else:
        lid_c = (64, 226, 142)
    if 73.0 <= bar_f < 97.0 and lead_rms > 0.35:
        lid_c = (255, int(110 + 115 * lead_rms), 64)
    batch.add_box((cx - 0.18, 1.12, cz), 0.03, 0.28, 0.36, (38, 44, 52), rot=lid_rot)
    batch.add_box(
        (cx - 0.16, 1.12, cz), 0.015, 0.22, 0.30, lid_c, rot=lid_rot, emissive=True, bias=-0.06
    )


def _append_kitchenette_and_copier(
    batch: PolyBatch,
    bar_f: float,
    beat_2x: float,
    drums_tr: float,
) -> None:
    """Append Kitchenette Corner (counter, fridge, microwave, coffee maker) & Photocopier Alcove."""
    kx, _, kz = KITCHENETTE_POS
    # Kitchenette lower cabinets & counter
    batch.add_box((kx, 0.45, kz), 2.2, 0.90, 0.86, (124, 102, 82))
    batch.add_box((kx, 0.93, kz), 2.28, 0.07, 0.92, (206, 210, 216))
    # Tall boxy fridge on right of counter
    batch.add_box((kx + 1.48, 1.02, kz), 0.86, 2.04, 0.86, (214, 220, 226))
    batch.add_box((kx + 1.14, 1.24, kz - 0.44), 0.05, 0.48, 0.05, (142, 148, 158))
    # Boxy microwave with glowing green clock display
    batch.add_box((kx + 0.56, 1.14, kz + 0.08), 0.62, 0.36, 0.44, (186, 192, 200))
    batch.add_box((kx + 0.48, 1.14, kz - 0.15), 0.38, 0.22, 0.02, (36, 42, 50))
    batch.add_box((kx + 0.78, 1.18, kz - 0.15), 0.10, 0.06, 0.02, (64, 224, 128), emissive=True)
    # Coffee machine with warm glowing brew LED & mug spot
    batch.add_box((kx - 0.52, 1.20, kz + 0.06), 0.36, 0.48, 0.34, (48, 52, 62))
    batch.add_box((kx - 0.52, 1.38, kz - 0.12), 0.22, 0.08, 0.03, (238, 142, 54), emissive=True)
    if 5.5 <= bar_f <= 10.5:
        # Mug sitting under the coffee spout while coworker pours!
        batch.add_box((kx - 0.52, 1.03, kz - 0.08), 0.10, 0.13, 0.10, (238, 226, 198))

    # Print / Photocopier Alcove along right wall (X = 5.8, Z = 0.2)
    px, _, pz = COPIER_POS
    batch.add_box((px, 0.54, pz), 1.02, 1.08, 0.88, (202, 206, 214))
    batch.add_box((px - 0.52, 0.40, pz), 0.04, 0.62, 0.76, (164, 170, 180))
    batch.add_box((px, 1.13, pz), 1.04, 0.10, 0.88, (118, 124, 136))  # Scanner lid
    # Copier output tray on -X side
    batch.add_box((px - 0.62, 0.94, pz), 0.26, 0.04, 0.44, (86, 92, 102))

    # Glowing status panel (green normally -> rapid flashing red/amber jam during Iron Chorus 1!)
    if 49.0 <= bar_f < 73.0:
        jam_flash = math.sin(beat_2x * 5.4) > 0.0 or drums_tr > 0.5
        panel_c = (255, 52, 48) if jam_flash else (255, 184, 48)
    elif 97.0 <= bar_f < 129.0:
        panel_c = (44, 24, 28)
    else:
        panel_c = (56, 226, 134)
    batch.add_box(
        (px - 0.48, 1.08, pz - 0.26), 0.16, 0.08, 0.24, panel_c, emissive=True, bias=-0.06
    )


@dataclass
class CharacterPose:  # pylint: disable=too-many-instance-attributes
    """Articulated pose for one segmented low-poly office worker."""

    pos: np.ndarray           # (3,) world anchor (floor under feet / chair base)
    yaw: float                # facing yaw in radians (0 = +Z)
    seated: bool = True
    walk_phase: float = 0.0
    walk_amp: float = 0.0
    lean_forward: float = 0.0 # positive leans torso forward (slump/typing), negative leans back
    head_nod: float = 0.0
    head_yaw: float = 0.0
    typing_amp: float = 0.0
    typing_phase: float = 0.0
    right_arm_mode: str = "type"  # "type", "enter", "sip", "point", "switch", "mug", "slump"
    left_arm_mode: str = "type"
    hold_mug: bool = False
    shirt_rgb: tuple[int, int, int] = (78, 104, 138)
    hair_rgb: tuple[int, int, int] = (46, 38, 34)
    has_headphones: bool = False


def _append_character(  # pylint: disable=too-many-locals,too-many-branches,too-many-statements
    batch: PolyBatch,
    pose: CharacterPose,
) -> None:
    """Append a segmented low-poly character (torso, head, upper/lower arms, legs)."""
    rot_body = _rot_y(pose.yaw)
    base = pose.pos
    skin = (224, 184, 152)
    pants = (48, 54, 68)
    shoes = (34, 36, 42)

    def _to_world(local_xyz: tuple[float, float, float]) -> np.ndarray:
        return base + rot_body @ np.array(local_xyz, dtype=np.float32)

    if pose.seated:
        pelvis_l = np.array([0.0, 0.56, 0.0], dtype=np.float32)
    else:
        bob = abs(math.sin(pose.walk_phase)) * 0.045 * pose.walk_amp
        pelvis_l = np.array([0.0, 0.90 + bob, 0.0], dtype=np.float32)

    # Torso inclination (lean forward for frantic typing / face-down slump, back for coffee sip)
    lean = pose.lean_forward
    torso_vec = np.array([0.0, 0.48 * math.cos(lean), 0.48 * math.sin(lean)], dtype=np.float32)
    shoulder_c = pelvis_l + torso_vec
    torso_mid = pelvis_l + torso_vec * 0.52

    torso_rot = rot_body @ _rot_x(lean)
    batch.add_box(base + rot_body @ torso_mid, 0.36, 0.46, 0.22, pose.shirt_rgb, rot=torso_rot)
    batch.add_box(base + rot_body @ pelvis_l, 0.32, 0.14, 0.20, pants, rot=rot_body)

    # Head with nod/yaw + hair cap + optional dev headphones
    head_l = shoulder_c + np.array(
        [0.0, 0.19 * math.cos(lean * 0.7), 0.19 * math.sin(lean * 0.7)], dtype=np.float32
    )
    head_rot = rot_body @ _rot_y(pose.head_yaw) @ _rot_x(lean * 0.65 + pose.head_nod)
    head_w = base + rot_body @ head_l
    batch.add_box(head_w, 0.23, 0.24, 0.23, skin, rot=head_rot)
    hair_off = head_rot @ np.array([0.0, 0.11, -0.02], dtype=np.float32)
    batch.add_box(head_w + hair_off, 0.25, 0.09, 0.25, pose.hair_rgb, rot=head_rot)
    if pose.has_headphones:
        for side in (-0.13, 0.13):
            ear_w = head_w + head_rot @ np.array([side, 0.0, 0.0], dtype=np.float32)
            batch.add_box(ear_w, 0.05, 0.11, 0.11, (38, 42, 52), rot=head_rot)

    # Legs (seated 90-deg knees or procedural 2-step walk/sprint cycle)
    for side_i, sx in enumerate((-0.10, 0.10)):
        hip_w = base + rot_body @ (pelvis_l + np.array([sx, -0.04, 0.0], dtype=np.float32))
        if pose.seated:
            knee_w = base + rot_body @ (pelvis_l + np.array([sx, -0.05, 0.34], dtype=np.float32))
            foot_w = _to_world((sx, 0.06, 0.36))
        else:
            ph = pose.walk_phase + (math.pi if side_i == 1 else 0.0)
            stride = math.sin(ph) * 0.36 * pose.walk_amp
            lift = max(0.0, math.cos(ph)) * 0.14 * pose.walk_amp
            knee_w = base + rot_body @ np.array(
                [sx, 0.48 + lift * 0.6, stride * 0.55], dtype=np.float32
            )
            foot_w = _to_world((sx, 0.06 + lift, stride))
        batch.add_limb(hip_w, knee_w, 0.065, pants)
        batch.add_limb(knee_w, foot_w, 0.055, pants)
        batch.add_box(foot_w, 0.10, 0.08, 0.19, shoes, rot=rot_body)

    # Arms (Left = -X, Right = +X): typing, sip, point, enter slam, walk swing & slump
    for is_right, sx, mode in (
        (False, -0.22, pose.left_arm_mode),
        (True, 0.22, pose.right_arm_mode),
    ):
        sh_l = shoulder_c + np.array([sx, -0.04, 0.0], dtype=np.float32)
        t_osc = math.sin(pose.typing_phase + (0.0 if is_right else math.pi)) * pose.typing_amp

        if mode == "type":
            el_l = sh_l + np.array([0.02 * (1 if is_right else -1), -0.22, 0.14], dtype=np.float32)
            ha_l = el_l + np.array(
                [-0.08 if is_right else 0.08, -0.04 + 0.055 * t_osc, 0.28], dtype=np.float32
            )
        elif mode == "enter":
            el_l = sh_l + np.array([0.04, -0.05, 0.20], dtype=np.float32)
            ha_l = el_l + np.array([-0.06, 0.14 + 0.12 * t_osc, 0.24], dtype=np.float32)
        elif mode == "sip":
            el_l = sh_l + np.array([0.04, -0.14, 0.18], dtype=np.float32)
            ha_l = head_l + np.array([0.06, -0.05, 0.19], dtype=np.float32)
        elif mode == "point":
            el_l = sh_l + np.array([0.02, -0.02, 0.26], dtype=np.float32)
            ha_l = el_l + np.array([0.0, 0.04 + 0.04 * t_osc, 0.34], dtype=np.float32)
        elif mode == "switch":
            el_l = sh_l + np.array([0.0, 0.06, 0.26], dtype=np.float32)
            ha_l = el_l + np.array([0.0, 0.08, 0.32], dtype=np.float32)
        elif mode == "mug":
            el_l = sh_l + np.array([0.02, -0.22, 0.10], dtype=np.float32)
            ha_l = el_l + np.array([-0.03, 0.02, 0.22], dtype=np.float32)
        elif mode == "slump":
            el_l = sh_l + np.array([0.06 * (1 if is_right else -1), -0.18, 0.22], dtype=np.float32)
            ha_l = el_l + np.array([-0.05 if is_right else 0.05, -0.06, 0.26], dtype=np.float32)
        else:
            # Walk / sprint counter-swing
            ph = pose.walk_phase + (0.0 if is_right else math.pi)
            sw = math.sin(ph) * 0.28 * pose.walk_amp
            el_l = sh_l + np.array(
                [0.02 * (1 if is_right else -1), -0.24, sw * 0.5], dtype=np.float32
            )
            ha_l = el_l + np.array([0.0, -0.20, sw * 0.8 + 0.08], dtype=np.float32)

        sh_w = base + rot_body @ sh_l
        el_w = base + rot_body @ el_l
        ha_w = base + rot_body @ ha_l
        batch.add_limb(sh_w, el_w, 0.052, pose.shirt_rgb)
        batch.add_limb(el_w, ha_w, 0.044, skin)
        if is_right and pose.hold_mug:
            mug_col = (224, 72, 66) if pose.has_headphones else (238, 226, 198)
            mug_pos = ha_w + np.array([0.0, 0.04, 0.0], dtype=np.float32)
            batch.add_box(mug_pos, 0.09, 0.12, 0.09, mug_col)


# ---------------------------------------------------------------------------
# 6-Beat Choreography: Camera Path + All Character States
# ---------------------------------------------------------------------------


def compute_camera_for_bar(  # pylint: disable=too-many-branches,too-many-statements
    bar_f: float,
    beat_1x: float,
    drums_tr: float,
    bass_p: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute (cam_pos, cam_target) across all 6 storyboard beats (Bars 1..152)."""
    shake = (0.035 * drums_tr + 0.025 * bass_p) if (17.0 <= bar_f < 145.0) else 0.0
    sh_x = shake * math.sin(beat_1x * 11.3)
    sh_y = shake * math.cos(beat_1x * 13.7)

    if bar_f < 17.0:
        # Beat 0: Cold Steel Intro (Bars 1-16) — slow establishing pan across the 10-desk office
        u = _smoothstep(1.0, 17.0, bar_f)
        pos = _lerp_vec3(
            np.array([-5.2, 2.55, -5.2], dtype=np.float32),
            np.array([4.4, 2.35, -4.7], dtype=np.float32),
            u,
        )
        tgt = _lerp_vec3(
            np.array([0.0, 1.05, 1.0], dtype=np.float32),
            np.array([1.2, 1.05, 1.6], dtype=np.float32),
            u,
        )
    elif bar_f < 49.0:
        # Beat 1: Thrash Assault — Verse 1 (Bars 17-48) — closer cut on Main Dev's desk & monitors
        u = _smoothstep(17.0, 49.0, bar_f)
        pos = np.array(
            [
                _lerp(1.35, -1.15, u) + 0.18 * math.sin(u * 6.28),
                _lerp(1.52, 1.42, u),
                _lerp(-3.85, -3.55, u),
            ],
            dtype=np.float32,
        )
        tgt = np.array([0.0, 1.05, -1.95], dtype=np.float32)
    elif bar_f < 73.0:
        # Beat 2: Iron Chorus 1 (Bars 49-72) — neighbors rolling in, copier jam & Light 0
        u = _smoothstep(49.0, 73.0, bar_f)
        pos = np.array(
            [
                _lerp(-1.8, -0.6, u) + 0.25 * math.sin(u * 4.5),
                2.10,
                _lerp(-4.85, -5.15, u),
            ],
            dtype=np.float32,
        )
        tgt = np.array([1.2, 1.25, -0.9], dtype=np.float32)
    elif bar_f < 97.0:
        # Beat 3: Guitar Solo (Bars 73-96) — sprint past washroom -> orbit server rack
        if bar_f < 81.0:
            u = _smoothstep(73.0, 81.0, bar_f)
            pos = _lerp_vec3(
                np.array([-1.2, 1.95, -4.1], dtype=np.float32),
                np.array([-1.4, 1.85, 2.2], dtype=np.float32),
                u,
            )
            tgt = _lerp_vec3(
                np.array([-3.6, 1.15, -0.4], dtype=np.float32),
                np.array([-5.0, 1.25, 4.4], dtype=np.float32),
                u,
            )
        else:
            u = (bar_f - 81.0) / 16.0
            ang = -0.55 + u * 1.45
            rad = 3.25
            center = np.array(
                [SERVER_RACK_POS[0] + 0.9, 1.25, SERVER_RACK_POS[2] - 0.1],
                dtype=np.float32,
            )
            pos = np.array(
                [
                    center[0] + math.cos(ang) * rad,
                    1.78 + 0.18 * math.sin(u * 6.28),
                    center[2] - math.sin(ang) * rad,
                ],
                dtype=np.float32,
            )
            tgt = center
    elif bar_f < 129.0:
        # Beat 4: Crushing Half-Time Breakdown (Bars 97-128)
        if bar_f < 113.0:
            # Slow dramatic push-in as dev hits power switch & SSH drops
            u = _smoothstep(97.0, 113.0, bar_f)
            pos = _lerp_vec3(
                np.array([-1.8, 1.72, 2.2], dtype=np.float32),
                np.array([-3.1, 1.50, 3.6], dtype=np.float32),
                u,
            )
            tgt = np.array([SERVER_RACK_POS[0] + 0.35, 1.32, SERVER_RACK_POS[2]], dtype=np.float32)
        else:
            # Wide moody low-angle framing so ceiling Lights 1, 2, 3 flicker visibly in sequence!
            u = _smoothstep(113.0, 129.0, bar_f)
            pos = _lerp_vec3(
                np.array([-0.8, 1.35, -4.9], dtype=np.float32),
                np.array([0.8, 1.42, -5.2], dtype=np.float32),
                u,
            )
            tgt = np.array([0.0, 2.08, 2.2], dtype=np.float32)
    else:
        # Beat 5: Final Blitz & Feedback Outro (Bars 129-152) — montage cuts -> pull-back door
        if bar_f < 134.0:
            # Cut 1: Server rack LEDs rebooting green
            u = (bar_f - 129.0) / 5.0
            pos = np.array([-3.2 + 0.4 * u, 1.55, 3.1], dtype=np.float32)
            tgt = np.array([SERVER_RACK_POS[0] + 0.3, 1.45, SERVER_RACK_POS[2]], dtype=np.float32)
        elif bar_f < 140.0:
            # Cut 2: Main dev slumps face-down on keyboard in exhaustion
            u = (bar_f - 134.0) / 6.0
            pos = np.array([1.25 - 0.55 * u, 1.48, -3.55], dtype=np.float32)
            tgt = np.array([0.0, 0.96, -2.0], dtype=np.float32)
        elif bar_f < 145.0:
            # Cut 3: Coworker casually exits washroom alcove with fresh mug
            u = (bar_f - 140.0) / 5.0
            pos = np.array([-3.6 + 0.6 * u, 1.62, -0.4], dtype=np.float32)
            tgt = np.array([-6.0 + 1.4 * u, 1.15, 2.0], dtype=np.float32)
        else:
            # Cut 4 (Bars 145-152): Smooth pull-back through the main glass entrance door!
            u = _smoothstep(145.0, 152.5, bar_f)
            pos = _lerp_vec3(
                np.array([0.0, 1.72, -4.4], dtype=np.float32),
                np.array([0.0, 1.68, -9.2], dtype=np.float32),
                u,
            )
            tgt = np.array([0.0, 1.35, 0.8], dtype=np.float32)

    pos = pos + np.array([sh_x, sh_y, 0.0], dtype=np.float32)
    return pos, tgt


def _build_characters_and_desk_offsets(  # pylint: disable=too-many-arguments,too-many-positional-arguments,too-many-locals,too-many-branches,too-many-statements
    bar_f: float,
    beat_1x: float,
    beat_2x: float,
    drums_tr: float,
    lead_rms: float,
    vocals_rms: float,
) -> tuple[list[CharacterPose], dict[int, tuple[float, float, float]], bool]:
    """Compute all 7 characters' poses, rolling chair offsets & Main Dev mug-on-desk flag."""
    chair_offsets: dict[int, tuple[float, float, float]] = {}
    poses: list[CharacterPose] = []
    main_mug_on_desk = True

    # 1) Background seated devs (Desks 0, 6, 8)
    for d_idx in (0, 6, 8):
        desk = DESK_LAYOUT[d_idx]
        intense = 1.0 if (17.0 <= bar_f < 97.0 or 129.0 <= bar_f < 145.0) else 0.45
        typing_rate = beat_2x if intense > 0.7 else beat_1x
        poses.append(
            CharacterPose(
                pos=np.array([desk.x, 0.0, desk.z - 0.64], dtype=np.float32),
                yaw=0.0,
                seated=True,
                lean_forward=0.14 if bar_f < 97.0 else 0.04,
                head_nod=0.10 * math.sin(2.0 * math.pi * beat_1x + d_idx) * intense,
                typing_amp=0.85 * intense if bar_f < 97.0 else 0.15,
                typing_phase=2.0 * math.pi * typing_rate + d_idx * 1.1,
                shirt_rgb=desk.shirt_rgb,
                hair_rgb=desk.hair_rgb,
            )
        )

    # 2) Two neighbors (Desks 1 & 3) — roll chairs over pointing at Main Dev in Chorus 1!
    if 49.0 <= bar_f < 73.0:
        roll_k = min(_smoothstep(49.0, 52.5, bar_f), 1.0 - _smoothstep(70.0, 73.0, bar_f))
    else:
        roll_k = 0.0

    for d_idx, sign in ((NEIGHBOR_LEFT_DESK_IDX, 1.0), (NEIGHBOR_RIGHT_DESK_IDX, -1.0)):
        desk = DESK_LAYOUT[d_idx]
        c_dx = sign * 0.92 * roll_k
        c_dz = -0.18 * roll_k
        c_yaw = sign * 0.58 * roll_k
        chair_offsets[d_idx] = (c_dx, c_dz, c_yaw)
        pointing = roll_k > 0.45
        poses.append(
            CharacterPose(
                pos=np.array([desk.x + c_dx, 0.0, desk.z - 0.64 + c_dz], dtype=np.float32),
                yaw=c_yaw,
                seated=True,
                lean_forward=0.22 if pointing else 0.12,
                head_nod=0.14 * math.sin(2.0 * math.pi * beat_1x + sign),
                head_yaw=sign * 0.18 * roll_k,
                typing_amp=1.0 if pointing else (0.75 if bar_f < 97.0 else 0.15),
                typing_phase=2.0 * math.pi * beat_2x + d_idx,
                right_arm_mode="point" if (pointing and sign > 0) else "type",
                left_arm_mode="point" if (pointing and sign < 0) else "type",
                shirt_rgb=desk.shirt_rgb,
                hair_rgb=desk.hair_rgb,
            )
        )

    # 3) Main Dev (Hero character at Desk 2, sprints to server rack, hits switch, slumps in Outro!)
    main_desk = DESK_LAYOUT[MAIN_DEV_DESK_IDX]
    main_chair = np.array([main_desk.x, 0.0, main_desk.z - 0.64], dtype=np.float32)

    if bar_f < 17.0:
        # Intro: calm steady coding
        main_pose = CharacterPose(
            pos=main_chair,
            yaw=0.0,
            seated=True,
            lean_forward=0.12,
            head_nod=0.08 * math.sin(2.0 * math.pi * beat_1x),
            typing_amp=0.65,
            typing_phase=2.0 * math.pi * beat_1x,
            shirt_rgb=main_desk.shirt_rgb,
            hair_rgb=main_desk.hair_rgb,
            has_headphones=True,
        )
    elif bar_f < 21.5:
        # Verse 1 opening: slams Enter (`git push`)!
        hit_enter = bar_f >= 20.0
        main_pose = CharacterPose(
            pos=main_chair,
            yaw=0.0,
            seated=True,
            lean_forward=0.22,
            head_nod=0.12 * math.sin(2.0 * math.pi * beat_2x),
            typing_amp=1.0,
            typing_phase=2.0 * math.pi * beat_2x,
            right_arm_mode="enter" if hit_enter else "type",
            shirt_rgb=main_desk.shirt_rgb,
            hair_rgb=main_desk.hair_rgb,
            has_headphones=True,
        )
    elif bar_f < 26.5:
        # Leans back casually to sip coffee right before tests explode!
        main_mug_on_desk = False
        sip_k = min(_smoothstep(21.5, 22.8, bar_f), 1.0 - _smoothstep(25.2, 26.5, bar_f))
        chair_offsets[MAIN_DEV_DESK_IDX] = (0.0, -0.18 * sip_k, 0.0)
        main_pose = CharacterPose(
            pos=main_chair + np.array([0.0, 0.0, -0.18 * sip_k], dtype=np.float32),
            yaw=0.0,
            seated=True,
            lean_forward=-0.26 * sip_k,
            head_nod=-0.10 * sip_k,
            right_arm_mode="sip",
            left_arm_mode="type",
            hold_mug=True,
            shirt_rgb=main_desk.shirt_rgb,
            hair_rgb=main_desk.hair_rgb,
            has_headphones=True,
        )
    elif bar_f < 73.0:
        # Monitors red FAIL + Iron Chorus panic frantic 2x typing & head-shakes!
        panic = 1.0 + 0.5 * drums_tr + 0.35 * vocals_rms
        main_pose = CharacterPose(
            pos=main_chair,
            yaw=0.0,
            seated=True,
            lean_forward=0.28,
            head_nod=0.18 * math.sin(2.0 * math.pi * beat_2x) * panic,
            head_yaw=0.22 * math.sin(2.0 * math.pi * beat_1x * 0.5),
            typing_amp=1.25,
            typing_phase=2.0 * math.pi * beat_2x * 1.4,
            shirt_rgb=main_desk.shirt_rgb,
            hair_rgb=main_desk.hair_rgb,
            has_headphones=True,
        )
    elif bar_f < 80.5:
        # Guitar Solo: sprints down left aisle past washroom door to server corner!
        u = _smoothstep(73.0, 80.5, bar_f)
        # Waypoints: Desk 2 -> left aisle -> past washroom (-5.1, 2.0) -> crash cart (-3.5, 4.7)
        if u < 0.45:
            k = u / 0.45
            p = _lerp_vec3(
                np.array([0.0, 0.0, -3.1], dtype=np.float32),
                np.array([-5.1, 0.0, 0.8], dtype=np.float32),
                k,
            )
            yaw = math.atan2(-5.1, 3.9)
        else:
            k = (u - 0.45) / 0.55
            p = _lerp_vec3(
                np.array([-5.1, 0.0, 0.8], dtype=np.float32),
                np.array([-3.55, 0.0, 4.7], dtype=np.float32),
                k,
            )
            yaw = math.atan2(1.55, 3.9)
        chair_offsets[MAIN_DEV_DESK_IDX] = (0.0, -0.35, 0.35)
        main_pose = CharacterPose(
            pos=p,
            yaw=yaw,
            seated=False,
            walk_phase=2.0 * math.pi * beat_2x,
            walk_amp=1.15,
            lean_forward=0.26,
            head_nod=0.10 * math.sin(2.0 * math.pi * beat_2x),
            right_arm_mode="walk",
            left_arm_mode="walk",
            shirt_rgb=main_desk.shirt_rgb,
            hair_rgb=main_desk.hair_rgb,
            has_headphones=True,
        )
    elif bar_f < 97.0:
        # At crash-cart laptop in front of server rack, typing frantically during shred solo!
        chair_offsets[MAIN_DEV_DESK_IDX] = (0.0, -0.35, 0.35)
        shred = 1.0 + 0.65 * lead_rms
        main_pose = CharacterPose(
            pos=np.array([-3.55, 0.0, 4.7], dtype=np.float32),
            yaw=-math.pi * 0.5,  # Facing -X toward crash-cart laptop & server rack
            seated=False,
            lean_forward=0.22,
            head_nod=0.20 * math.sin(2.0 * math.pi * beat_2x) * shred,
            typing_amp=1.35 * shred,
            typing_phase=2.0 * math.pi * beat_2x * 1.6,
            shirt_rgb=main_desk.shirt_rgb,
            hair_rgb=main_desk.hair_rgb,
            has_headphones=True,
        )
    elif bar_f < 129.0:
        # Breakdown: slams server power switch -> stands stunned in dim blue emergency light!
        chair_offsets[MAIN_DEV_DESK_IDX] = (0.0, -0.35, 0.35)
        hitting_switch = bar_f < 101.5
        main_pose = CharacterPose(
            pos=np.array([-4.65, 0.0, 5.05], dtype=np.float32),
            yaw=-math.pi * 0.5,
            seated=False,
            lean_forward=0.14 if hitting_switch else 0.04,
            head_nod=0.12 * math.sin(math.pi * beat_1x) if not hitting_switch else 0.0,
            right_arm_mode="switch" if hitting_switch else "walk",
            left_arm_mode="walk",
            shirt_rgb=main_desk.shirt_rgb,
            hair_rgb=main_desk.hair_rgb,
            has_headphones=True,
        )
    else:
        # Final Blitz & Outro: back at Desk 2, slumps face-down onto keyboard in pure exhaustion!
        slump_k = _smoothstep(133.5, 136.5, bar_f)
        main_pose = CharacterPose(
            pos=main_chair,
            yaw=0.0,
            seated=True,
            lean_forward=0.20 + 0.92 * slump_k,
            head_nod=0.32 * slump_k,
            right_arm_mode="slump" if slump_k > 0.3 else "type",
            left_arm_mode="slump" if slump_k > 0.3 else "type",
            shirt_rgb=main_desk.shirt_rgb,
            hair_rgb=main_desk.hair_rgb,
            has_headphones=True,
        )
    poses.append(main_pose)

    # 4) Roaming Coworker #7:
    #    - Bars 1-16 (Intro): stands, walks to kitchenette, pours coffee, walks past photocopier
    #    - Bars 17-139: off-stage / in washroom
    #    - Bars 140-152 (Outro): casually walks back out from washroom alcove with a fresh mug!
    if bar_f < 17.0:
        if bar_f < 6.0:
            u = _smoothstep(1.0, 6.0, bar_f)
            c_pos = _lerp_vec3(
                np.array([3.6, 0.0, 1.0], dtype=np.float32),
                np.array([4.85, 0.0, 4.15], dtype=np.float32),
                u,
            )
            c_yaw = math.atan2(1.25, 3.15)
            c_amp = 0.85
            r_mode, has_mug = "walk", False
        elif bar_f < 10.2:
            # Pours coffee at kitchenette counter
            c_pos = np.array([4.85, 0.0, 4.15], dtype=np.float32)
            c_yaw = 0.0
            c_amp = 0.0
            r_mode, has_mug = "switch", False
        else:
            # Walks past photocopier alcove carrying steaming mug!
            u = _smoothstep(10.2, 16.8, bar_f)
            c_pos = _lerp_vec3(
                np.array([4.85, 0.0, 4.15], dtype=np.float32),
                np.array([4.75, 0.0, -2.2], dtype=np.float32),
                u,
            )
            c_yaw = math.pi
            c_amp = 0.82
            r_mode, has_mug = "mug", True
        poses.append(
            CharacterPose(
                pos=c_pos,
                yaw=c_yaw,
                seated=False,
                walk_phase=2.0 * math.pi * beat_1x * 0.75,
                walk_amp=c_amp,
                right_arm_mode=r_mode,
                left_arm_mode="walk",
                hold_mug=has_mug,
                shirt_rgb=(94, 152, 146),
                hair_rgb=(82, 58, 38),
            )
        )
    elif bar_f >= 139.5:
        # Walks casually back out of the washroom alcove carrying a fresh mug!
        u = _smoothstep(139.5, 149.0, bar_f)
        c_pos = _lerp_vec3(
            np.array([-7.2, 0.0, 2.1], dtype=np.float32),
            np.array([-3.0, 0.0, 0.6], dtype=np.float32),
            u,
        )
        poses.append(
            CharacterPose(
                pos=c_pos,
                yaw=math.atan2(4.2, -1.5),
                seated=False,
                walk_phase=2.0 * math.pi * beat_1x * 0.65,
                walk_amp=0.78 if u < 0.96 else 0.0,
                right_arm_mode="mug",
                left_arm_mode="walk",
                hold_mug=True,
                shirt_rgb=(94, 152, 146),
                hair_rgb=(82, 58, 38),
            )
        )

    return poses, chair_offsets, main_mug_on_desk


# ---------------------------------------------------------------------------
# Low-Poly 3D Office Software Renderer (Vectorized NumPy + Pygame)
# ---------------------------------------------------------------------------


class OfficeVisualizerRenderer:  # pylint: disable=too-many-instance-attributes
    """Deterministic low-poly 3D flat-shaded office renderer with 1x/2x supersampling."""

    def __init__(  # pylint: disable=too-many-arguments,too-many-positional-arguments
        self,
        pygame_mod,
        audio: OfficeAudioData,
        sim: OfficeSimulation,
        width: int = PREVIEW_W,
        height: int = PREVIEW_H,
        supersample: int = 1,
    ) -> None:
        self.pg = pygame_mod
        self.audio = audio
        self.sim = sim
        self.out_w = int(width)
        self.out_h = int(height)
        self.supersample = max(1, min(2, int(supersample)))

        # 1x preview renders at fast crisp NATIVE_W x NATIVE_H (640x480) scaled to output;
        # 2x supersampled export renders above output resolution (up to 1920x1440) and
        # downsamples via pygame.transform.smoothscale for crisp anti-aliased polygon edges.
        if self.supersample >= 2:
            self.render_w = min(self.out_w * self.supersample, 1920)
            self.render_h = min(self.out_h * self.supersample, 1440)
        else:
            self.render_w = min(NATIVE_W, self.out_w)
            self.render_h = min(NATIVE_H, self.out_h)

        self.render_surf = pygame_mod.Surface((self.render_w, self.render_h))
        self.out_surf = pygame_mod.Surface((self.out_w, self.out_h))
        self._light_positions = np.array([lt.pos for lt in CEILING_LIGHTS], dtype=np.float32)
        self._font_title = pygame_mod.font.SysFont(
            "dejavusans,arial,helvetica", max(18, int(round(self.out_h * 0.048))), bold=True
        )
        self._font_sub = pygame_mod.font.SysFont(
            "dejavusans,arial,helvetica", max(12, int(round(self.out_h * 0.022))), bold=False
        )

    def build_frame_batch(  # pylint: disable=too-many-locals
        self,
        frame_idx: int,
    ) -> tuple[PolyBatch, np.ndarray, np.ndarray]:
        """Assemble the full 3D PolyBatch, camera position & look-at target for frame_idx."""
        f = max(0, min(self.audio.total_frames - 1, int(frame_idx)))
        bar_f = float(self.audio.bar_float[f])
        b1 = float(self.audio.beat_1x[f])
        b2 = float(self.audio.beat_2x[f])
        drums_tr = float(self.audio.drums_transient[f])
        guitar_tr = float(self.audio.guitar_l_transient[f])
        bass_p = float(self.audio.bass_pulse[f])
        lead_rms = float(self.audio.lead_rms[f])
        amb_rms = float(self.audio.ambience_rms[f])
        vox_rms = float(self.audio.vocals_rms[f])
        lights = self.sim.light_levels[f]

        cam_pos, cam_target = compute_camera_for_bar(bar_f, b1, drums_tr, bass_p)

        batch = PolyBatch()
        _append_room_shell(batch, lights, cam_pos)

        poses, chair_offsets, main_mug_on_desk = _build_characters_and_desk_offsets(
            bar_f, b1, b2, drums_tr, lead_rms, vox_rms
        )

        # 10 Desks in 2 Rows (with dual dynamic code/FAIL/SSH-dropped monitors)
        for desk in DESK_LAYOUT:
            cdx, cdz, cyaw = chair_offsets.get(desk.desk_id, (0.0, 0.0, 0.0))
            has_mug = main_mug_on_desk if desk.is_main_dev else desk.occupied
            _append_desk_and_monitors(
                batch,
                desk,
                bar_f=bar_f,
                drums_tr=drums_tr,
                guitar_tr=guitar_tr,
                amb_rms=amb_rms,
                chair_dx=cdx,
                chair_dz=cdz,
                chair_yaw=cyaw,
                mug_on_desk=has_mug,
            )

        # Server / Network Corner, Kitchenette Corner & Photocopier Alcove
        _append_server_corner(batch, bar_f, b2, drums_tr, lead_rms)
        _append_kitchenette_and_copier(batch, bar_f, b2, drums_tr)

        # Articulated low-poly characters
        for pose in poses:
            _append_character(batch, pose)

        # Animated ejected photocopier paper sheets (Iron Chorus 1)
        for px, py, pz, pitch, yaw, _ in self.sim.paper_frames[f]:
            batch.add_box(
                (px, py, pz),
                0.24,
                0.012,
                0.32,
                (244, 246, 250),
                rot=_rot_y(yaw) @ _rot_x(pitch),
                emissive=False,
                bias=-0.12,
            )

        # Animated server rack sparks (Crushing Half-Time Breakdown)
        for sx, sy, sz, srad, bright in self.sim.spark_frames[f]:
            sc = (
                int(min(255, 255 * bright)),
                int(min(255, 196 * bright)),
                int(min(255, 84 * bright)),
            )
            batch.add_octahedron((sx, sy, sz), srad, sc, emissive=True, bias=-0.15)

        return batch, cam_pos, cam_target

    def _draw_title_overlay(self, t_sec: float) -> None:  # pylint: disable=too-many-locals
        """Render clean intro & outro title overlay (zero debug clutter mid-song)."""
        dur = max(1.0, self.audio.duration_sec)
        intro_a = _smoothstep(0.4, 1.5, t_sec) * (1.0 - _smoothstep(5.0, 6.6, t_sec))
        outro_a = _smoothstep(max(0.0, dur - 6.8), max(0.1, dur - 5.2), t_sec) * (
            1.0 - _smoothstep(max(0.1, dur - 1.2), dur, t_sec)
        )
        alpha = max(intro_a, outro_a)
        if alpha < 0.03:
            return

        t_surf = self._font_title.render(self.audio.title_display, True, (242, 246, 252))
        t_shad = self._font_title.render(self.audio.title_display, True, (8, 10, 14))
        s_surf = self._font_sub.render(self.audio.subtitle_display, True, (236, 98, 88))
        s_shad = self._font_sub.render(self.audio.subtitle_display, True, (8, 10, 14))

        a_main = int(round(alpha * 245))
        a_sh = int(round(alpha * 190))
        for surf, a_val in ((t_surf, a_main), (t_shad, a_sh), (s_surf, a_main), (s_shad, a_sh)):
            surf.set_alpha(a_val)

        cx = self.out_w // 2
        ty = int(round(self.out_h * 0.11))
        self.out_surf.blit(t_shad, (cx - t_surf.get_width() // 2 + 2, ty + 2))
        self.out_surf.blit(t_surf, (cx - t_surf.get_width() // 2, ty))
        sy = ty + t_surf.get_height() + 6
        self.out_surf.blit(s_shad, (cx - s_surf.get_width() // 2 + 1, sy + 1))
        self.out_surf.blit(s_surf, (cx - s_surf.get_width() // 2, sy))

    def render_frame(  # pylint: disable=too-many-locals,too-many-statements
        self,
        frame_idx: int,
    ):
        """Render frame_idx to the output pygame.Surface and return it."""
        f = max(0, min(self.audio.total_frames - 1, int(frame_idx)))
        bar_f = float(self.audio.bar_float[f])
        t_sec = f / float(self.audio.fps)
        lights = self.sim.light_levels[f]
        drums_tr = float(self.audio.drums_transient[f])

        # Backdrop fill (cool dark exterior visible behind entrance glass door)
        in_breakdown = 97.0 <= bar_f < 129.0
        if in_breakdown:
            self.render_surf.fill((10, 14, 24))
        else:
            self.render_surf.fill((22, 26, 36))

        batch, cam_pos, cam_target = self.build_frame_batch(f)

        fwd = cam_target - cam_pos
        fwd_len = float(np.linalg.norm(fwd))
        fwd = fwd / max(1e-6, fwd_len)
        up_w = np.array([0.0, 1.0, 0.0], dtype=np.float32)
        right = np.cross(up_w, fwd)
        r_len = float(np.linalg.norm(right))
        right = right / max(1e-6, r_len)
        up = np.cross(fwd, right)
        cam_rot = np.stack((right, up, fwd), axis=0).astype(np.float32)

        verts = np.array(batch.verts, dtype=np.float32)
        faces = np.array(batch.faces, dtype=np.int32)
        colors = np.array(batch.colors, dtype=np.float32)
        emissive = np.array(batch.emissive, dtype=bool)
        bias = np.array(batch.bias, dtype=np.float32)

        cam_v = (verts - cam_pos) @ cam_rot.T
        tri_v = cam_v[faces]

        # Near-plane clipping & degenerate triangle removal
        valid = tri_v[:, :, 2].min(axis=1) > 0.25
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

        focal = float(self.render_h) * 0.92
        zs = tri_v[:, :, 2]
        sx = (tri_v[:, :, 0] / zs) * focal + (self.render_w * 0.5)
        sy = -(tri_v[:, :, 1] / zs) * focal + (self.render_h * 0.5)

        in_view = (
            (sx.max(axis=1) >= -16.0)
            & (sx.min(axis=1) <= self.render_w + 16.0)
            & (sy.max(axis=1) >= -16.0)
            & (sy.min(axis=1) <= self.render_h + 16.0)
        )
        tri_v = tri_v[in_view]
        w_tri = w_tri[in_view]
        normals = normals[in_view]
        colors = colors[in_view]
        emissive = emissive[in_view]
        bias = bias[in_view]
        sx_i = np.rint(sx[in_view]).astype(np.int32)
        sy_i = np.rint(sy[in_view]).astype(np.int32)

        # Vectorized multi-light shading across all 4 overhead fixtures + emergency light
        tri_c = w_tri.mean(axis=1)  # (T, 3)
        if in_breakdown:
            ambient = np.array([0.14, 0.19, 0.34], dtype=np.float32)
            tube_tint = np.array([0.86, 0.92, 1.05], dtype=np.float32)
        elif 49.0 <= bar_f < 97.0:
            ambient = np.array([0.28 + 0.04 * drums_tr, 0.25, 0.28], dtype=np.float32)
            tube_tint = np.array([0.98, 0.95, 0.94], dtype=np.float32)
        else:
            ambient = np.array([0.30, 0.32, 0.36], dtype=np.float32)
            tube_tint = np.array([0.96, 0.98, 1.00], dtype=np.float32)

        light_acc = np.broadcast_to(ambient, (tri_c.shape[0], 3)).copy()
        for l_idx in range(4):
            lvl = float(lights[l_idx])
            if lvl <= 0.02:
                continue
            to_l = self._light_positions[l_idx] - tri_c
            d2 = np.sum(to_l * to_l, axis=1)
            dist = np.sqrt(np.maximum(0.15, d2))
            l_dir = to_l / dist[:, np.newaxis]
            ndotl = 0.36 + 0.64 * np.abs(np.sum(normals * l_dir, axis=1))
            atten = (lvl * 0.56) / (1.0 + 0.055 * d2)
            light_acc += (atten * ndotl)[:, np.newaxis] * tube_tint

        # Emergency red server-corner / FAIL monitor spill light during crisis & breakdown
        if 36.0 <= bar_f < 131.0:
            srv_p = np.array([SERVER_RACK_POS[0] + 0.6, 1.6, SERVER_RACK_POS[2]], dtype=np.float32)
            to_s = srv_p - tri_c
            sd2 = np.sum(to_s * to_s, axis=1)
            s_str = (0.48 + 0.35 * drums_tr) if in_breakdown else (0.28 + 0.22 * drums_tr)
            s_atten = s_str / (1.0 + 0.09 * sd2)
            light_acc += s_atten[:, np.newaxis] * np.array([1.25, 0.22, 0.20], dtype=np.float32)

        lit = np.where(emissive[:, np.newaxis], colors, colors * light_acc)

        # Subtle depth haze so foreground desks pop crisply from rear wall
        depths = tri_v[:, :, 2].mean(axis=1)
        fog_rgb = [14.0, 20.0, 36.0] if in_breakdown else [28.0, 32.0, 42.0]
        fog_col = np.array(fog_rgb, dtype=np.float32)
        fog_f = np.clip((depths - 8.5) / 14.0, 0.0, 0.42)[:, np.newaxis]
        fog_f = np.where(emissive[:, np.newaxis], fog_f * 0.15, fog_f)
        final_rgb = np.clip(lit * (1.0 - fog_f) + fog_col * fog_f, 0.0, 255.0).astype(np.uint8)

        order = np.argsort(-(depths + bias))
        draw_poly = self.pg.draw.polygon
        surf = self.render_surf
        for idx in order:
            c = final_rgb[idx]
            pts = (
                (int(sx_i[idx, 0]), int(sy_i[idx, 0])),
                (int(sx_i[idx, 1]), int(sy_i[idx, 1])),
                (int(sx_i[idx, 2]), int(sy_i[idx, 2])),
            )
            draw_poly(surf, (int(c[0]), int(c[1]), int(c[2])), pts)

        if self.render_w == self.out_w and self.render_h == self.out_h:
            self.out_surf.blit(self.render_surf, (0, 0))
        elif self.supersample >= 2:
            self.pg.transform.smoothscale(self.render_surf, (self.out_w, self.out_h), self.out_surf)
        else:
            self.pg.transform.scale(self.render_surf, (self.out_w, self.out_h), self.out_surf)

        self._draw_title_overlay(t_sec)
        return self.out_surf


# ---------------------------------------------------------------------------
# Dual Mode Entrypoints: Live Preview (--preview / --visualize) & MP4 Export
# ---------------------------------------------------------------------------


def _load_office_pipeline(  # pylint: disable=too-many-arguments,too-many-positional-arguments,too-many-locals
    pygame_mod,
    track_name: str = "when_the_ssh_drops",
    width: int = PREVIEW_W,
    height: int = PREVIEW_H,
    fps: int = PREVIEW_FPS,
    supersample: int = 1,
) -> tuple[OfficeVisualizerRenderer, np.ndarray, int, Path]:
    """Load master.ogg, arrangement_map.json & available stems, then initialize renderer."""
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
    stems = _load_optional_office_stems(track_name)
    audio_data = extract_office_audio_data(master_mono, sr, amap, fps=fps, stem_monos=stems)
    sim = simulate_office_events(audio_data)
    renderer = OfficeVisualizerRenderer(
        pygame_mod,
        audio_data,
        sim,
        width=width,
        height=height,
        supersample=supersample,
    )
    return renderer, stereo, sr, audio_path


def run_visualizer(  # pylint: disable=too-many-locals
    track_name: str = "when_the_ssh_drops",
    width: int = PREVIEW_W,
    height: int = PREVIEW_H,
    fps: int = PREVIEW_FPS,
) -> int:
    """Launch 1x low-poly 3D office live preview synced to output/<track>/master.ogg."""
    # pylint: disable=import-outside-toplevel,no-member
    import pygame

    from player import Deck

    try:
        pygame.mixer.pre_init(SAMPLE_RATE, -16, 2, 1024)
        pygame.init()
        renderer, stereo, sr, _ = _load_office_pipeline(
            pygame, track_name, width=width, height=height, fps=fps, supersample=1
        )
    except FileNotFoundError as exc:
        print(exc)
        return 1

    screen = pygame.display.set_mode((width, height))
    pygame.display.set_caption(f"{renderer.audio.title_display} — Low-Poly 3D Office Visualizer")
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
            int((cur_sample / float(sr)) * fps),
        )

        canvas = renderer.render_frame(frame_idx)
        screen.blit(canvas, (0, 0))
        pygame.display.flip()
        clock.tick(fps)

    deck.pause()
    pygame.quit()
    return 0


def export_video(  # pylint: disable=too-many-arguments,too-many-positional-arguments,too-many-locals
    track_name: str = "when_the_ssh_drops",
    output_path: Path | None = None,
    max_duration: float | None = None,
    width: int = EXPORT_W,
    height: int = EXPORT_H,
    fps: int = EXPORT_FPS,
    supersample: int = 2,
) -> int:
    """Deterministically render 2x supersampled MP4 frames and pipe into ffmpeg muxed with OGG."""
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
        renderer, _, _, audio_path = _load_office_pipeline(
            pygame,
            track_name,
            width=width,
            height=height,
            fps=fps,
            supersample=supersample,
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
        f"Exporting {mp4_path} ({width}x{height} @ {fps} FPS, {supersample}x SS, "
        f"{total_frames} frames / {format_timestamp(total_frames / float(fps))})..."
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
        description="Low-poly 3D office visualizer & MP4 exporter for When The SSH Drops."
    )
    parser.add_argument(
        "--track",
        default="when_the_ssh_drops",
        help="Track name (default: when_the_ssh_drops; also supports when_the_ssh_drops_vocal)",
    )
    parser.add_argument(
        "--fps",
        type=int,
        default=None,
        help="Target frame rate (default: 30).",
    )
    parser.add_argument(
        "--width",
        type=int,
        default=None,
        help="Output width in pixels (default: 960 preview / 1280 export).",
    )
    parser.add_argument(
        "--height",
        type=int,
        default=None,
        help="Output height in pixels (default: 720 preview / 960 export).",
    )
    parser.add_argument(
        "--preview",
        action="store_true",
        help="Launch 1x interactive preview window (default when not exporting).",
    )
    parser.add_argument(
        "--export-video",
        "--render-video",
        dest="export_video",
        action="store_true",
        help="Export 2x supersampled MP4 via ffmpeg instead of live preview.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional MP4 output path (implies video export if provided with --export-video).",
    )
    parser.add_argument(
        "--duration",
        type=float,
        default=None,
        help="Optional duration cap in seconds for quick export tests.",
    )
    parser.add_argument(
        "--supersample",
        type=int,
        default=None,
        help="Internal render supersampling factor (1 for preview, 2 for export).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint when running visualizer_when_the_ssh_drops.py directly."""
    args = _parse_args(argv)
    do_export = bool(args.export_video or (args.output is not None and not args.preview))
    if do_export:
        w = args.width if args.width is not None else EXPORT_W
        h = args.height if args.height is not None else EXPORT_H
        fps = args.fps if args.fps is not None else EXPORT_FPS
        ss = args.supersample if args.supersample is not None else 2
        return export_video(
            track_name=args.track,
            output_path=args.output,
            max_duration=args.duration,
            width=w,
            height=h,
            fps=fps,
            supersample=ss,
        )
    w = args.width if args.width is not None else PREVIEW_W
    h = args.height if args.height is not None else PREVIEW_H
    fps = args.fps if args.fps is not None else PREVIEW_FPS
    return run_visualizer(track_name=args.track, width=w, height=h, fps=fps)


if __name__ == "__main__":
    sys.exit(main())
