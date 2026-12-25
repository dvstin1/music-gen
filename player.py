# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright 2026 Dustin Massop
"""Resizable Studio Playback Deck: live layer matrix, DAW roll, analyzers & stem mixer."""
# pylint: disable=too-many-lines

from __future__ import annotations

from bisect import bisect_right
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
import json
import math
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np

from audio_io import load_audio_stereo_int16
from config import (
    OUTPUT_ROOT,
    SAMPLE_RATE,
    format_timestamp,
    track_map_path,
    track_master_ogg,
    track_stem_ogg,
)

DEFAULT_WIDTH, DEFAULT_HEIGHT = 1440, 860
MIN_WIDTH, MIN_HEIGHT = 1024, 640
WIDTH, HEIGHT = DEFAULT_WIDTH, DEFAULT_HEIGHT
TARGET_FPS = 60

# Dark studio theme palette
BG = (12, 13, 19)
PANEL = (22, 24, 35)
PANEL_ALT = (28, 31, 45)
BORDER = (46, 50, 72)
FG = (234, 236, 246)
DIM = (122, 128, 152)
ACCENT = (255, 70, 120)
CYAN = (70, 210, 255)
AMBER = (255, 196, 68)
GREEN = (82, 224, 132)
RED = (255, 72, 78)

TRACK_COLORS: dict[str, tuple[int, int, int]] = {
    # Sunset (drift / Brazilian phonk)
    "kick_snare": (255, 90, 90),
    "perc_hats": (255, 190, 70),
    "bass_808": (120, 90, 255),
    "cowbell_lead": (80, 220, 160),
    "atmosphere_arp": (80, 170, 255),
    # Bird Bath (decelerating Risset chiptune / synth)
    "risset_drums": (255, 185, 65),
    "bass_drum": (255, 75, 95),
    "synth_bass": (155, 90, 255),
    "lead_synth": (60, 235, 175),
    "pluck_counter": (75, 195, 255),
    "harmony_pad": (255, 115, 210),
    # Chill Groove / Evening Bike Ride (96 BPM nocturnal electronic)
    "drums_12bit": (255, 170, 75),
    "sub_bass": (130, 85, 255),
    "mid_bass": (210, 110, 255),
    "epiano_chords": (95, 185, 255),
    "bell_arp": (255, 220, 110),
    # Skeleton family (skeleton & skeleton_extended, 140 BPM aggressive phonk)
    "drums_phonk": (255, 80, 85),
    "reese_bass": (155, 70, 255),
    "grunge_cowbell": (255, 175, 65),
    "beepy_glitch": (75, 240, 220),
    "buzzy_porta": (255, 95, 195),
    "chorus_hook": (110, 235, 125),
    # Sunlit Cruise (112 BPM cheerful F Major/Lydian synthwave; shares synth_bass above)
    "drums_synthwave": (255, 110, 80),
    "poly_chords": (255, 195, 70),
    "arp_runner": (70, 225, 245),
    "lead_melody": (255, 95, 175),
    "bell_counter": (125, 240, 145),
    "string_swell": (145, 175, 255),
    # Baile Phonk family (regular, slow, extended; shares sub_bass & mid_bass above)
    "drums_baile": (255, 85, 70),
    "perc_tamborzao": (255, 195, 55),
    "main_melody": (55, 235, 165),
    "octave_backup": (75, 215, 255),
    "sustain_bed": (255, 120, 210),
    # Crimson Horizon (128 BPM Big Beat Electronic; shares sub_bass above)
    "drums_breakbeat": (255, 70, 95),
    "perc_fills": (255, 165, 60),
    "acid_reese_bass": (195, 75, 255),
    "string_anthem": (110, 185, 255),
    "lead_brass_hook": (255, 215, 75),
    "arp_pulse": (65, 235, 195),
    # Submerged Signal (174 BPM Liquid-Tech Drum & Bass; shares sub_bass above)
    "drums_dnb": (255, 78, 105),
    "perc_breaks": (255, 182, 68),
    "neuro_bass": (215, 72, 245),
    "atmo_pads": (72, 168, 255),
    "dub_stabs": (64, 232, 198),
    "liquid_arp": (135, 242, 148),
    # Sunset Remastered (130 BPM Drift / Brazilian Phonk; shares kick_snare, perc_hats,
    # sub_bass, mid_bass, cowbell_lead above)
    "counter_atmo": (255, 125, 215),
    # Abyssal Pulse (140 BPM Deep Dubstep; shares sub_bass above)
    "drums_dubstep": (255, 76, 92),
    "wobble_bass": (198, 72, 255),
    "fm_growl_stab": (255, 168, 58),
    "sparse_motif": (72, 236, 212),
    "atmo_pad": (78, 158, 255),
    # Hearthvale Village (Act I - 108 BPM G Major/Mixolydian RPG Town Theme)
    "flute_lead": (255, 224, 92),
    "lute_harp": (245, 162, 74),
    "village_bass": (132, 108, 248),
    "strings_horn": (98, 208, 148),
    "town_perc": (250, 118, 96),
    "chime_bells": (118, 232, 255),
    # Hearthvale Ashes (Act II - 74 BPM G Minor/Phrygian Ruined Village Theme)
    "music_box_lead": (182, 218, 255),
    "mournful_woodwind": (142, 168, 238),
    "ash_strings": (176, 118, 218),
    "ember_bass": (196, 86, 78),
    "ruin_timpani": (224, 134, 68),
    "wind_embers": (146, 178, 172),
    # When The SSH Drops (172 BPM Drop-C Thrash / Groove Metal) & When The SSH Drops (Vocal)
    "drums_metal": (235, 58, 52),
    "guitar_left": (255, 134, 42),
    "guitar_right": (255, 204, 54),
    "bass_guitar": (152, 76, 236),
    "lead_guitar": (92, 238, 255),
    "rage_ambience": (214, 92, 148),
    "lead_vocals": (255, 84, 186),
    # Carioca Bounce family (132 BPM Funky Brazilian Phonk - 4 variants)
    "drums_carioca": (255, 96, 68),
    "perc_funk": (255, 212, 52),
    "sub_glide": (124, 92, 255),
    "mid_growl": (222, 82, 240),
    "vocal_chops": (48, 236, 168),
    "funk_keys": (72, 206, 255),
    # Fractured Revelation (92 BPM F# Minor Post-Twist Suspense RPG Hybrid)
    "shakuhachi_lead": (122, 232, 208),
    "celesta_counter": (196, 224, 255),
    "horn_strings_motif": (228, 152, 92),
    "modern_pulse_arp": (108, 174, 255),
    "sub_cello_anchor": (166, 86, 228),
    "suspense_perc_fx": (238, 102, 134),
    # Trackside Farewell (108 BPM Jazz-Fusion / Texas Blues Retirement Tribute; shares sub_bass & mid_bass)
    "drums_groove": (255, 136, 78),
    "rhodes_keys": (255, 206, 88),
    "brass_strings": (116, 198, 255),
    "srv_lead_guitar": (255, 86, 94),
    "nylon_guitar": (124, 236, 168),
    # Cold Dominion (138 BPM D Phrygian/Locrian Dark Phonk)
    "drums_surgical": (228, 66, 78),
    "perc_industrial": (196, 178, 120),
    "sub_chop": (112, 82, 238),
    "synth_chop_bass": (176, 68, 224),
    "thin_obsidian_lead": (98, 214, 232),
    "gated_resin_pad": (86, 148, 216),
    # Forest Sprint (148 BPM D Major / Mixolydian Upbeat Chiptune)
    "drums_chip": (255, 112, 74),
    "triangle_bass": (138, 96, 252),
    "lead_pulse": (74, 238, 128),
    "counter_harmony": (84, 212, 255),
    "chip_arp_sparkle": (255, 226, 78),
    "modern_pad_glow": (186, 148, 255),
    # Keygen Horizon (152 BPM F# Minor / Dorian Late-90s Cracktro)
    "drums_tracker": (255, 88, 118),
    "bass_tracker_bounce": (148, 76, 255),
    "lead_opl_fm": (44, 242, 255),
    "counter_chip_arp": (122, 255, 112),
    "orch_stab_hits": (255, 214, 58),
    "pad_democrystal": (255, 118, 236),
    # Obsidian Dune (116 BPM D Dorian Ambient-Industrial / IDM)
    "drums_idm": (218, 122, 74),
    "perc_mineral": (214, 184, 108),
    "didgeridoo_sub": (158, 92, 62),
    "kalimba_motif": (108, 218, 188),
    "granular_clouds": (126, 172, 224),
    "industrial_air": (148, 142, 168),
    # Boreal Night Watch (82 BPM F Dorian lo-fi; sub_bass/mid_bass reuse shared colors)
    "drums_lofi": (176, 138, 104),
    "rhodes_chords": (212, 170, 120),
    "wistful_lead": (132, 190, 186),
    "hand_drum": (194, 146, 114),
    # Thunder Surge suite (144 BPM D Phrygian Agro Phonk; shares perc_industrial, sub_bass, cowbell_lead)
    "drums_agro": (255, 68, 78),
    "reese_mid": (172, 74, 255),
    "dark_choir_synth": (96, 182, 255),
    # Pacific Meadow (112 BPM F Lydian / Dorian synth-driven electronica; shares drums_groove, sub_bass)
    "perc_air": (132, 224, 138),
    "groove_bass": (178, 114, 246),
    "synth_lead": (255, 208, 86),
    "arp_synth": (98, 232, 238),
    "meadow_pads": (96, 178, 224),
    # Canopy Glitch (140 BPM F Minor / Phrygian Dubstep; shares sub_bass, chip_arp_sparkle)
    "drums_dubstep_chip": (255, 86, 102),
    "wobble_retro_bass": (196, 72, 248),
    "retro_lead": (64, 242, 168),
    "canopy_pad": (66, 186, 232),
    # Meridian Odyssey (9:00 Multi-Tempo Modern-Hybrid; shares sub_bass, mid_bass)
    "drums_hybrid": (255, 104, 84),
    "keys_plucks": (255, 214, 96),
    "strings_cello": (232, 134, 92),
    "lead_hooks": (72, 238, 186),
    "choir_pads": (108, 178, 255),
    # Voronoi Prism (152 BPM E Dorian Hybrid IDM / Voronoi Polyrhythm)
    "drums": (244, 118, 86),
    "bass": (118, 96, 242),
    "lead": (68, 226, 212),
    "voices": (232, 178, 88),
    "fx": (132, 168, 238),
    # Cobalt Atrium (124 BPM D Dorian / Phrygian Industrial)
    "drums_ind": (246, 98, 76),
    "bass_synth": (74, 128, 255),
    "clarinet_lead": (78, 226, 206),
    "guitar_interlude": (244, 188, 92),
    "harp_plucks": (146, 222, 255),
    "atrium_pads": (98, 118, 232),
    "fx_cuts": (182, 148, 228),
}
FALLBACK_PALETTE = (
    (255, 90, 90),
    (255, 190, 70),
    (130, 100, 255),
    (70, 230, 165),
    (80, 185, 255),
    (255, 120, 205),
)
SECTION_SHADES = ((34, 37, 56), (25, 27, 42))

# Analyzer defaults
FFT_SIZE = 2048
FFT_BANDS = 48
FFT_FMIN = 20.0
FFT_FMAX = 18000.0
DB_FLOOR = -48.0
STEM_ENV_RATE_HZ = 60.0
ROLL_HALF_WINDOW = 16.0

_HANN_CACHE: dict[int, np.ndarray] = {}


def load_audio(path: Path, sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    """Load an audio file (.ogg/.wav) as contiguous 16-bit stereo PCM (N, 2)."""
    stereo, _ = load_audio_stereo_int16(path, sample_rate=sample_rate)
    return stereo


# ---------------------------------------------------------------------------
# Responsive Layout Engine
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DeckLayout:  # pylint: disable=too-many-instance-attributes
    """Named pygame.Rect layout regions for the 4-band studio playback deck."""

    window: Any
    header: Any
    middle: Any
    layer_matrix: Any
    matrix_lanes: Any
    matrix_footer: Any
    arrangement_roll: Any
    roll_lanes: Any
    fx_strip: Any
    analyzer_strip: Any
    spectrum: Any
    oscilloscope: Any
    goniometer: Any
    master_meters: Any
    footer_band: Any
    section_pills: Any
    timeline: Any
    shortcuts_bar: Any

    def layer_row_geometry(self, n_tracks: int) -> tuple[int, int, int]:
        """Return (top_y, row_step, row_h) shared identically by matrix & DAW roll."""
        count = max(1, n_tracks)
        avail = max(count * 16, self.matrix_lanes.height)
        row_step = max(16, avail // count)
        gap = 4 if row_step >= 30 else 2
        row_h = max(14, row_step - gap)
        return self.matrix_lanes.y, row_step, row_h


def compute_layout(width: int, height: int) -> DeckLayout:  # pylint: disable=too-many-locals
    """Compute responsive named pygame.Rect panels for any window size >= 1024x640."""
    import pygame  # pylint: disable=import-outside-toplevel

    w = max(MIN_WIDTH, int(width))
    h = max(MIN_HEIGHT, int(height))

    pad = 12
    gap = 8
    inner_w = w - 2 * pad

    header_h = 88 if h >= 760 else 80
    footer_h = 115 if h >= 760 else 106
    analyzer_h = min(220, max(168, int(round(h * 0.25))))
    mid_h = max(190, h - 2 * pad - header_h - analyzer_h - footer_h - 3 * gap)

    y_header = pad
    y_mid = y_header + header_h + gap
    y_an = y_mid + mid_h + gap
    y_foot = y_an + analyzer_h + gap

    # Middle split: ~45% Layer Matrix (left), ~55% Arrangement Roll (right)
    left_w = int(round((inner_w - gap) * 0.45))
    right_w = inner_w - gap - left_w
    right_x = pad + left_w + gap

    ruler_h = 24
    fx_h = 46 if mid_h >= 290 else 38
    lanes_h = max(110, mid_h - ruler_h - fx_h - 6)

    matrix_rect = pygame.Rect(pad, y_mid, left_w, mid_h)
    matrix_lanes = pygame.Rect(pad + 6, y_mid + ruler_h, left_w - 12, lanes_h)
    matrix_footer = pygame.Rect(pad + 6, y_mid + ruler_h + lanes_h + 4, left_w - 12, fx_h - 4)

    roll_rect = pygame.Rect(right_x, y_mid, right_w, mid_h - fx_h - 6)
    roll_lanes = pygame.Rect(right_x + 4, y_mid + ruler_h, right_w - 8, lanes_h)
    fx_rect = pygame.Rect(right_x, y_mid + mid_h - fx_h, right_w, fx_h)

    # Signal analyzer strip (4 sub-panels)
    an_rect = pygame.Rect(pad, y_an, inner_w, analyzer_h)
    an_gap = 8
    avail_an = inner_w - 3 * an_gap
    spec_w = int(round(avail_an * 0.42))
    osc_w = int(round(avail_an * 0.24))
    gonio_w = int(round(avail_an * 0.16))
    meter_w = avail_an - spec_w - osc_w - gonio_w

    spec_rect = pygame.Rect(pad, y_an, spec_w, analyzer_h)
    osc_rect = pygame.Rect(spec_rect.right + an_gap, y_an, osc_w, analyzer_h)
    gonio_rect = pygame.Rect(osc_rect.right + an_gap, y_an, gonio_w, analyzer_h)
    meter_rect = pygame.Rect(gonio_rect.right + an_gap, y_an, meter_w, analyzer_h)

    # Footer band: section pills + full-song waveform timeline + shortcut bar
    foot_rect = pygame.Rect(pad, y_foot, inner_w, footer_h)
    pills_h = 24
    short_h = 22
    tl_h = max(44, footer_h - pills_h - short_h - 10)
    pills_rect = pygame.Rect(pad + 6, y_foot + 4, inner_w - 12, pills_h)
    timeline_rect = pygame.Rect(pad + 6, pills_rect.bottom + 3, inner_w - 12, tl_h)
    shortcuts_rect = pygame.Rect(pad + 6, foot_rect.bottom - short_h - 2, inner_w - 12, short_h)

    return DeckLayout(
        window=pygame.Rect(0, 0, w, h),
        header=pygame.Rect(pad, y_header, inner_w, header_h),
        middle=pygame.Rect(pad, y_mid, inner_w, mid_h),
        layer_matrix=matrix_rect,
        matrix_lanes=matrix_lanes,
        matrix_footer=matrix_footer,
        arrangement_roll=roll_rect,
        roll_lanes=roll_lanes,
        fx_strip=fx_rect,
        analyzer_strip=an_rect,
        spectrum=spec_rect,
        oscilloscope=osc_rect,
        goniometer=gonio_rect,
        master_meters=meter_rect,
        footer_band=foot_rect,
        section_pills=pills_rect,
        timeline=timeline_rect,
        shortcuts_bar=shortcuts_rect,
    )


def choose_initial_window_size(pygame_mod) -> tuple[int, int]:
    """Clamp default 1440x860 window safely to desktop bounds with 1024x640 floor."""
    target_w, target_h = DEFAULT_WIDTH, DEFAULT_HEIGHT
    try:
        sizes = pygame_mod.display.get_desktop_sizes()
        if sizes and sizes[0][0] > 0 and sizes[0][1] > 0:
            desk_w, desk_h = sizes[0]
            target_w = min(target_w, max(MIN_WIDTH, desk_w - 48))
            target_h = min(target_h, max(MIN_HEIGHT, desk_h - 80))
    except Exception:  # pylint: disable=broad-exception-caught
        pass
    return max(MIN_WIDTH, target_w), max(MIN_HEIGHT, target_h)


# ---------------------------------------------------------------------------
# Pure NumPy Real-Time DSP & Precomputation Helpers
# ---------------------------------------------------------------------------


def _slice_stereo_float(audio: np.ndarray, pos: int, count: int) -> np.ndarray:
    """Extract `count` stereo float32 samples in [-1, 1] ending at `pos`."""
    if count <= 0 or audio.shape[0] == 0:
        return np.zeros((max(1, count), 2), dtype=np.float32)
    end = int(max(0, min(audio.shape[0], pos)))
    start = max(0, end - count)
    seg = audio[start:end]
    scale = (1.0 / 32768.0) if np.issubdtype(audio.dtype, np.integer) else 1.0
    out = seg.astype(np.float32) * scale
    if out.shape[0] < count:
        pad = np.zeros((count - out.shape[0], 2), dtype=np.float32)
        out = np.vstack((pad, out))
    return out


def compute_fft_bands(  # pylint: disable=too-many-arguments,too-many-positional-arguments,too-many-locals
    audio: np.ndarray,
    pos: int,
    sample_rate: int = SAMPLE_RATE,
    n_fft: int = FFT_SIZE,
    n_bands: int = FFT_BANDS,
    f_min: float = FFT_FMIN,
    f_max: float = FFT_FMAX,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute log-spaced FFT spectrum band levels in [0, 1] and band center frequencies."""
    seg = _slice_stereo_float(audio, pos, n_fft)
    mono = 0.5 * (seg[:, 0] + seg[:, 1])

    win = _HANN_CACHE.get(n_fft)
    if win is None:
        win = np.hanning(n_fft).astype(np.float32)
        _HANN_CACHE[n_fft] = win

    spec = np.abs(np.fft.rfft(mono * win)) / max(1e-6, float(win.sum()) * 0.5)
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / float(sample_rate))

    top_f = min(float(f_max), float(sample_rate) * 0.48)
    edges = np.geomspace(max(1.0, float(f_min)), top_f, n_bands + 1)
    centers = np.sqrt(edges[:-1] * edges[1:]).astype(np.float32)

    levels = np.zeros(n_bands, dtype=np.float32)
    bin_hz = float(sample_rate) / float(n_fft)
    max_bin = len(spec) - 1

    for idx in range(n_bands):
        lo = int(np.searchsorted(freqs, edges[idx], side="left"))
        hi = int(np.searchsorted(freqs, edges[idx + 1], side="right"))
        if hi <= lo:
            nearest = int(round(centers[idx] / bin_hz))
            lo = max(0, min(max_bin, nearest))
            hi = lo + 1
        lo = max(0, min(max_bin, lo))
        hi = max(lo + 1, min(len(spec), hi))
        band_slice = spec[lo:hi]
        mag = float(np.sqrt(np.mean(band_slice * band_slice)))
        db = 20.0 * math.log10(max(mag, 1e-7))
        levels[idx] = float(np.clip((db + 64.0) / 62.0, 0.0, 1.0))

    return levels, centers


def compute_oscilloscope(
    audio: np.ndarray,
    pos: int,
    sample_rate: int = SAMPLE_RATE,
    window_ms: float = 25.0,
    n_points: int = 240,
) -> np.ndarray:
    """Return a rising zero-crossing stabilized mono waveform slice in [-1, 1]."""
    win_samples = max(64, int(round(window_ms * 0.001 * sample_rate)))
    seg = _slice_stereo_float(audio, pos, win_samples * 2)
    mono = 0.5 * (seg[:, 0] + seg[:, 1])

    # Search for a strong rising zero-crossing in the first half for phase lock
    half = win_samples
    crossings = np.where((mono[:half] <= 0.0) & (mono[1 : half + 1] > 0.0))[0]
    if crossings.size > 0:
        # Prefer the latest crossing in the search half for lowest visual latency
        start = int(crossings[-1])
    else:
        start = half // 2

    window = mono[start : start + win_samples]
    if window.shape[0] < win_samples:
        window = np.pad(window, (0, win_samples - window.shape[0]))

    indices = np.linspace(0, win_samples - 1, max(2, n_points))
    return np.interp(indices, np.arange(win_samples), window).astype(np.float32)


def compute_stereo_analysis(
    audio: np.ndarray,
    pos: int,
    n_samples: int = 512,
) -> tuple[np.ndarray, float]:
    """Compute rotated goniometer (side, mid) points in [-1, 1] and L/R phase correlation."""
    seg = _slice_stereo_float(audio, pos, n_samples)
    left = seg[:, 0]
    right = seg[:, 1]

    # Classic 45-degree broadcast goniometer: vertical = mono (L+R), horizontal = side (R-L)
    gx = np.clip((right - left) * 0.5, -1.0, 1.0)
    gy = np.clip((left + right) * 0.5, -1.0, 1.0)
    points = np.column_stack((gx, gy)).astype(np.float32)

    energy_l = float(np.dot(left, left))
    energy_r = float(np.dot(right, right))
    denom = math.sqrt(energy_l * energy_r)
    if denom > 1e-10:
        corr = float(np.clip(float(np.dot(left, right)) / denom, -1.0, 1.0))
    else:
        corr = 0.0
    return points, corr


def compute_master_dbfs(
    audio: np.ndarray,
    pos: int,
    sample_rate: int = SAMPLE_RATE,
    window_ms: float = 40.0,
    floor_db: float = -60.0,
) -> tuple[float, float, float, float]:
    """Return (rms_l_db, rms_r_db, peak_l_db, peak_r_db) clamped to [floor_db, 0.0]."""
    win = max(64, int(round(window_ms * 0.001 * sample_rate)))
    seg = _slice_stereo_float(audio, pos, win)

    def _to_db(val: float) -> float:
        if val <= 1e-7:
            return floor_db
        return float(max(floor_db, min(0.0, 20.0 * math.log10(val))))

    rms_l = float(np.sqrt(np.mean(seg[:, 0] * seg[:, 0])))
    rms_r = float(np.sqrt(np.mean(seg[:, 1] * seg[:, 1])))
    peak_l = float(np.max(np.abs(seg[:, 0])))
    peak_r = float(np.max(np.abs(seg[:, 1])))
    return _to_db(rms_l), _to_db(rms_r), _to_db(peak_l), _to_db(peak_r)


def compute_waveform_buckets(
    audio: np.ndarray,
    n_buckets: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Downsample stereo PCM into (peak_pos, peak_neg, rms) buckets in [-1, 1] / [0, 1]."""
    buckets = max(1, int(n_buckets))
    total = audio.shape[0]
    if total == 0:
        zeros = np.zeros(buckets, dtype=np.float32)
        return zeros, zeros.copy(), zeros.copy()

    scale = (1.0 / 32768.0) if np.issubdtype(audio.dtype, np.integer) else 1.0
    mono = audio.mean(axis=1, dtype=np.float32) * scale

    if total < buckets:
        idx = np.linspace(0, total - 1, buckets).astype(np.int64)
        vals = mono[idx]
        return np.maximum(0.0, vals), np.minimum(0.0, vals), np.abs(vals)

    step = total // buckets
    trimmed = mono[: step * buckets].reshape(buckets, step)
    peak_pos = np.max(trimmed, axis=1).astype(np.float32)
    peak_neg = np.min(trimmed, axis=1).astype(np.float32)
    rms = np.sqrt(np.mean(trimmed * trimmed, axis=1)).astype(np.float32)
    return peak_pos, peak_neg, rms


def compute_stem_envelopes(
    stems: dict[str, np.ndarray],
    sample_rate: int = SAMPLE_RATE,
    rate_hz: float = STEM_ENV_RATE_HZ,
) -> dict[str, np.ndarray]:
    """Precompute compact per-stem RMS envelopes at `rate_hz` normalized to [0, 1]."""
    hop = max(1, int(round(sample_rate / float(rate_hz))))
    envelopes: dict[str, np.ndarray] = {}
    for name, buf in stems.items():
        total = buf.shape[0]
        if total == 0:
            envelopes[name] = np.zeros(1, dtype=np.float32)
            continue
        scale = (1.0 / 32768.0) if np.issubdtype(buf.dtype, np.integer) else 1.0
        n_frames = max(1, total // hop)
        mono = buf[: n_frames * hop].mean(axis=1, dtype=np.float32) * scale
        blocks = mono.reshape(n_frames, hop)
        rms = np.sqrt(np.mean(blocks * blocks, axis=1))
        # Perceptual lift so quiet pads and snappy hits both read cleanly
        envelopes[name] = np.clip(np.power(rms * 3.2, 0.72), 0.0, 1.0).astype(np.float32)
    return envelopes


# ---------------------------------------------------------------------------
# Arrangement Metadata & Timeline Event Helpers
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TimelineEvent:  # pylint: disable=too-many-instance-attributes
    """Normalized knob automation, cutout, or turnaround marker."""

    kind: str  # "automation", "cutout", "turnaround"
    label: str
    detail: str
    start_bar: float
    end_bar: float
    start_sec: float
    end_sec: float
    color: tuple[int, int, int]


def _bar_bounds_to_sec(amap: dict, start_bar: int, end_bar: int) -> tuple[float, float]:
    """Map 1-based inclusive [start_bar, end_bar] to (start_sec, end_sec)."""
    bars = amap.get("bars", [])
    if not bars:
        return 0.0, 0.0
    i0 = max(0, min(len(bars) - 1, start_bar - 1))
    i1 = max(0, min(len(bars) - 1, end_bar - 1))
    return float(bars[i0].get("start_sec", 0.0)), float(bars[i1].get("end_sec", 0.0))


def _sec_to_bar_float(amap: dict, sec: float) -> float:
    """Approximate 1-based bar/frame index from timestamp in seconds."""
    bars = amap.get("bars", [])
    if not bars:
        return 1.0
    total_dur = max(0.001, float(amap.get("duration_seconds", 1.0)))
    return 1.0 + (sec / total_dur) * len(bars)


def extract_timeline_events(amap: dict) -> list[TimelineEvent]:
    """Normalize knob_automations, cutouts, and turnarounds across all track schemas."""
    events: list[TimelineEvent] = []

    for auto in amap.get("knob_automations", []):
        if "start_bar" in auto:
            sb = int(auto["start_bar"])
            eb = int(auto.get("end_bar", sb))
            s0, s1 = _bar_bounds_to_sec(amap, sb, eb)
        else:
            s0 = float(auto.get("start_sec", 0.0))
            s1 = float(auto.get("end_sec", s0 + 4.0))
            sb = _sec_to_bar_float(amap, s0)
            eb = _sec_to_bar_float(amap, s1)
        detail = auto.get("range") or auto.get("curve") or auto.get("target", "")
        events.append(
            TimelineEvent(
                kind="automation",
                label=str(auto.get("name", "Automation")),
                detail=str(detail),
                start_bar=float(sb),
                end_bar=float(eb),
                start_sec=s0,
                end_sec=s1,
                color=CYAN,
            )
        )

    for cut in amap.get("cutouts", []):
        sb = int(cut.get("start_bar", 1))
        eb = int(cut.get("end_bar", sb))
        s0, s1 = _bar_bounds_to_sec(amap, sb, eb)
        kind = str(cut.get("kind", "cutout"))
        events.append(
            TimelineEvent(
                kind="cutout",
                label=f"CUTOUT: {kind}",
                detail=f"Bars {sb}-{eb}" if eb > sb else f"Bar {sb}",
                start_bar=float(sb),
                end_bar=float(eb),
                start_sec=s0,
                end_sec=s1,
                color=ACCENT,
            )
        )

    for turn in amap.get("turnarounds", []):
        bar_num = int(turn.get("bar", 1))
        s0, s1 = _bar_bounds_to_sec(amap, bar_num, bar_num)
        kind = str(turn.get("kind", "fill"))
        events.append(
            TimelineEvent(
                kind="turnaround",
                label=f"FILL: {kind}",
                detail=f"Bar {bar_num}",
                start_bar=float(bar_num),
                end_bar=float(bar_num),
                start_sec=s0,
                end_sec=s1,
                color=AMBER,
            )
        )

    events.sort(key=lambda ev: (ev.start_sec, ev.end_sec))
    return events


def section_sample_bounds(amap: dict, section: dict, total_samples: int) -> tuple[int, int]:
    """Return exact (start_sample, end_sample) for a section entry."""
    sr = int(amap.get("sample_rate", SAMPLE_RATE))
    bars = amap.get("bars", [])
    sb = section.get("start_bar")
    eb = section.get("end_bar")
    if bars and isinstance(sb, int) and isinstance(eb, int) and 1 <= sb <= len(bars):
        i0 = sb - 1
        i1 = max(i0, min(len(bars) - 1, eb - 1))
        s0 = int(bars[i0]["start_sample"])
        s1 = int(bars[i1].get("end_sample", total_samples))
        return max(0, s0), min(total_samples, max(s0 + 1, s1))
    s0 = int(round(float(section.get("start_sec", 0.0)) * sr))
    s1 = int(round(float(section.get("end_sec", total_samples / float(sr))) * sr))
    return max(0, s0), min(total_samples, max(s0 + 1, s1))


def list_rendered_tracks() -> list[str]:
    """Return track names with rendered master.ogg + arrangement_map.json in registry order."""
    from tracks import available_tracks  # pylint: disable=import-outside-toplevel

    rendered: list[str] = []
    seen: set[str] = set()
    for name in available_tracks():
        if track_master_ogg(name).exists() and track_map_path(name).exists():
            rendered.append(name)
            seen.add(name)
    if OUTPUT_ROOT.exists():
        for child in sorted(OUTPUT_ROOT.iterdir()):
            if (
                child.is_dir()
                and child.name not in seen
                and (child / "master.ogg").exists()
                and (child / "arrangement_map.json").exists()
            ):
                rendered.append(child.name)
    return rendered


# ---------------------------------------------------------------------------
# Playback Engine (Backwards-Compatible + Section Loop + Stem Mixer)
# ---------------------------------------------------------------------------


class Deck:  # pylint: disable=too-many-instance-attributes
    """Playback engine with sample-position tracking, section looping, and live stem mixing."""

    def __init__(  # pylint: disable=too-many-arguments,too-many-positional-arguments
        self,
        pygame_mod,
        audio: np.ndarray,
        sample_rate: int = SAMPLE_RATE,
        frame_starts: list[int] | None = None,
        stems: dict[str, np.ndarray] | None = None,
    ) -> None:
        self.pg = pygame_mod
        self.audio = audio
        self.sample_rate = sample_rate
        self.total = audio.shape[0]
        self.frame_starts = frame_starts or [0]
        self.pos = 0
        self.playing = False
        self._t0 = 0.0
        self._sound = None

        # Section loop state
        self.loop_enabled = False
        self.loop_start = 0
        self.loop_end = self.total

        # Optional live stem mixer state
        self.stems: dict[str, np.ndarray] = {}
        if stems:
            for layer, buf in stems.items():
                self.stems[layer] = self._align_stem(buf)
        self.muted: set[str] = set()
        self.soloed: set[str] = set()
        self._mix_audio: np.ndarray | None = None

    def _align_stem(self, buf: np.ndarray) -> np.ndarray:
        """Pad or slice stem PCM so its sample length matches self.total."""
        if buf.shape[0] == self.total:
            return np.ascontiguousarray(buf, dtype=np.int16)
        out = np.zeros((self.total, 2), dtype=np.int16)
        n = min(self.total, buf.shape[0])
        out[:n] = buf[:n]
        return out

    @property
    def has_stems(self) -> bool:
        """True if per-layer stems are loaded for live mute/solo mixing."""
        return bool(self.stems)

    @property
    def active_audio(self) -> np.ndarray:
        """Currently audible stereo PCM (original master unless mute/solo is active)."""
        if self._mix_audio is not None:
            return self._mix_audio
        return self.audio

    def is_layer_audible(self, layer: str) -> bool:
        """Return True if layer is currently audible under stem mute/solo state."""
        if not self.has_stems:
            return True
        if self.soloed:
            return layer in self.soloed and layer not in self.muted
        return layer not in self.muted

    def _rebuild_stem_mix(self) -> None:
        """Rebuild summed stereo PCM when mute/solo changes, and hot-swap sound if playing."""
        if not self.has_stems or (not self.muted and not self.soloed):
            self._mix_audio = None
        else:
            acc = np.zeros((self.total, 2), dtype=np.int32)
            for layer, buf in self.stems.items():
                if self.is_layer_audible(layer):
                    acc += buf.astype(np.int32)
            self._mix_audio = np.ascontiguousarray(
                np.clip(acc, -32768, 32767).astype(np.int16)
            )
        if self.playing:
            cur = self.current_sample()
            self.pg.mixer.stop()
            self.playing = False
            self.pos = cur
            self.play()

    def toggle_mute(self, layer: str) -> bool:
        """Toggle mute on a stem layer. Returns True if state changed."""
        if not self.has_stems or layer not in self.stems:
            return False
        if layer in self.muted:
            self.muted.remove(layer)
        else:
            self.muted.add(layer)
            self.soloed.discard(layer)
        self._rebuild_stem_mix()
        return True

    def toggle_solo(self, layer: str) -> bool:
        """Toggle solo on a stem layer. Returns True if state changed."""
        if not self.has_stems or layer not in self.stems:
            return False
        if layer in self.soloed:
            self.soloed.remove(layer)
        else:
            self.soloed.add(layer)
            self.muted.discard(layer)
        self._rebuild_stem_mix()
        return True

    def clear_stem_mix(self) -> None:
        """Reset all stem mutes and solos back to original master mix."""
        if self.muted or self.soloed:
            self.muted.clear()
            self.soloed.clear()
            self._rebuild_stem_mix()

    def set_loop_range(self, start_sample: int, end_sample: int, enabled: bool = True) -> None:
        """Configure section loop range and refresh playback buffer if needed."""
        s0 = max(0, min(max(0, self.total - 1), int(start_sample)))
        s1 = max(s0 + 1, min(self.total, int(end_sample)))
        self.loop_start = s0
        self.loop_end = s1
        self.loop_enabled = enabled
        if self.playing:
            cur = self.current_sample()
            if enabled and (cur < s0 or cur >= s1):
                cur = s0
            self.seek_sample(cur)

    def clear_loop(self) -> None:
        """Disable section loop cleanly while keeping current playback position."""
        if not self.loop_enabled:
            return
        self.loop_enabled = False
        if self.playing:
            cur = self.current_sample()
            self.seek_sample(cur)

    def current_sample(self) -> int:
        """Return current playback position in samples."""
        if self.playing:
            elapsed = int((time.monotonic() - self._t0) * self.sample_rate)
            return min(self.total, self.pos + elapsed)
        return self.pos

    def current_frame_index(self) -> int:
        """Return 0-based index into arrangement_map['bars'] for the current playhead."""
        idx = bisect_right(self.frame_starts, self.current_sample()) - 1
        return max(0, min(len(self.frame_starts) - 1, idx))

    def play(self) -> None:
        """Start (or resume) playback from the stored position."""
        if self.pos >= self.total:
            self.pos = 0
        src = self.active_audio
        if self.loop_enabled and self.loop_start <= self.pos < self.loop_end:
            chunk = np.ascontiguousarray(src[self.pos : self.loop_end])
        else:
            chunk = np.ascontiguousarray(src[self.pos :])
        if chunk.shape[0] == 0:
            return
        self._sound = self.pg.mixer.Sound(buffer=chunk.tobytes())
        self._sound.play()
        self._t0 = time.monotonic()
        self.playing = True

    def pause(self) -> None:
        """Pause playback, remembering position."""
        self.pos = self.current_sample()
        self.playing = False
        self.pg.mixer.stop()

    def toggle(self) -> None:
        """Toggle play/pause."""
        if self.playing:
            self.pause()
        else:
            self.play()

    def seek_sample(self, sample: int) -> None:
        """Jump to an exact sample position."""
        was_playing = self.playing
        self.pg.mixer.stop()
        self.playing = False
        self.pos = int(max(0, min(max(0, self.total - 1), sample)))
        if was_playing:
            self.play()

    def seek_frame(self, frame_index: int) -> None:
        """Jump to a 0-based frame/bar entry in the loaded arrangement map."""
        clamped = max(0, min(len(self.frame_starts) - 1, frame_index))
        self.seek_sample(self.frame_starts[clamped])

    def seek_bar(self, bar_number: int) -> None:
        """Jump to a 1-based bar/frame index (backwards-compatible helper)."""
        self.seek_frame(bar_number - 1)

    def seek_seconds(self, seconds: float) -> None:
        """Jump to an arbitrary timestamp in seconds."""
        self.seek_sample(int(round(seconds * self.sample_rate)))

    def update_playback(self) -> bool:
        """Handle section loop wrap-around or end-of-track stop. Returns True if finished."""
        if not self.playing:
            return False
        sample = self.current_sample()
        if self.loop_enabled and self.loop_end > self.loop_start and sample >= self.loop_end:
            self.seek_sample(self.loop_start)
            return False
        if sample >= self.total:
            self.pause()
            self.pos = 0
            return True
        return False

    def levels(self) -> tuple[float, float]:
        """Return (left, right) RMS levels (0..1) for the last ~40 ms of audio."""
        pos = self.current_sample()
        win = int(0.04 * self.sample_rate)
        src = self.active_audio
        seg = src[max(0, pos - win) : pos].astype(np.float32) / 32768.0
        if seg.shape[0] == 0:
            return 0.0, 0.0
        rms = np.sqrt(np.mean(seg * seg, axis=0))
        return float(min(1.0, rms[0] * 2.2)), float(min(1.0, rms[1] * 2.2))

    def dbfs_levels(self) -> tuple[float, float, float, float]:
        """Return (rms_l_db, rms_r_db, peak_l_db, peak_r_db) for active audio."""
        if not self.playing:
            return -60.0, -60.0, -60.0, -60.0
        return compute_master_dbfs(self.active_audio, self.current_sample(), self.sample_rate)


# ---------------------------------------------------------------------------
# Asset Loading
# ---------------------------------------------------------------------------


@dataclass
class TrackAssets:  # pylint: disable=too-many-instance-attributes
    """Loaded audio, arrangement metadata, stems, stem envelopes, and timeline events."""

    track_name: str
    amap: dict
    audio: np.ndarray
    starts: list[int]
    sample_rate: int
    stems: dict[str, np.ndarray] = field(default_factory=dict)
    stem_envelopes: dict[str, np.ndarray] = field(default_factory=dict)
    events: list[TimelineEvent] = field(default_factory=list)


def _load_stems_parallel(
    track_name: str,
    layers: list[str],
    sample_rate: int,
) -> dict[str, np.ndarray]:
    """Load available stem_<layer>.ogg files in parallel via ThreadPoolExecutor."""
    existing = [(layer, track_stem_ogg(track_name, layer)) for layer in layers]
    existing = [(layer, path) for layer, path in existing if path.exists()]
    if not existing:
        return {}

    def _decode(item: tuple[str, Path]) -> tuple[str, np.ndarray]:
        layer, path = item
        return layer, load_audio(path, sample_rate=sample_rate)

    stems: dict[str, np.ndarray] = {}
    with ThreadPoolExecutor(max_workers=min(8, len(existing))) as pool:
        for layer, pcm in pool.map(_decode, existing):
            stems[layer] = pcm
    return stems


def _load_track_assets(track_name: str) -> tuple[dict, np.ndarray, list[int]]:
    """Load arrangement_map.json, master.ogg, and frame start offsets for track_name."""
    map_path = track_map_path(track_name)
    audio_path = track_master_ogg(track_name)
    with map_path.open(encoding="utf-8") as fh:
        amap = json.load(fh)
    sr = int(amap.get("sample_rate", SAMPLE_RATE))
    audio = load_audio(audio_path, sample_rate=sr)
    starts = [int(entry["start_sample"]) for entry in amap["bars"]]
    return amap, audio, starts


def load_studio_assets(track_name: str, load_stems: bool = True) -> TrackAssets:
    """Load master audio, arrangement map, optional per-layer stems, envelopes & events."""
    amap, audio, starts = _load_track_assets(track_name)
    sr = int(amap.get("sample_rate", SAMPLE_RATE))
    stems: dict[str, np.ndarray] = {}
    stem_envs: dict[str, np.ndarray] = {}
    if load_stems:
        stems = _load_stems_parallel(track_name, list(amap.get("tracks", [])), sr)
        if stems:
            stem_envs = compute_stem_envelopes(stems, sample_rate=sr, rate_hz=STEM_ENV_RATE_HZ)
    events = extract_timeline_events(amap)
    return TrackAssets(
        track_name=track_name,
        amap=amap,
        audio=audio,
        starts=starts,
        sample_rate=sr,
        stems=stems,
        stem_envelopes=stem_envs,
        events=events,
    )


# ---------------------------------------------------------------------------
# Smoothed Visual Analyzer State
# ---------------------------------------------------------------------------


@dataclass
class AnalyzerState:  # pylint: disable=too-many-instance-attributes
    """Temporal smoothing and peak-hold state for 60 FPS studio meters & spectrum."""

    fft_smooth: np.ndarray = field(default_factory=lambda: np.zeros(FFT_BANDS, dtype=np.float32))
    fft_peaks: np.ndarray = field(default_factory=lambda: np.zeros(FFT_BANDS, dtype=np.float32))
    fft_hold: np.ndarray = field(default_factory=lambda: np.zeros(FFT_BANDS, dtype=np.int32))
    rms_l_db: float = -60.0
    rms_r_db: float = -60.0
    peak_l_db: float = -60.0
    peak_r_db: float = -60.0
    hold_l_db: float = -60.0
    hold_r_db: float = -60.0
    hold_l_frames: int = 0
    hold_r_frames: int = 0
    clip_l_frames: int = 0
    clip_r_frames: int = 0
    corr_smooth: float = 0.0

    def reset(self) -> None:
        """Reset all smoothed values (e.g., on track switch)."""
        self.fft_smooth.fill(0.0)
        self.fft_peaks.fill(0.0)
        self.fft_hold.fill(0)
        self.rms_l_db = self.rms_r_db = -60.0
        self.peak_l_db = self.peak_r_db = -60.0
        self.hold_l_db = self.hold_r_db = -60.0
        self.hold_l_frames = self.hold_r_frames = 0
        self.clip_l_frames = self.clip_r_frames = 0
        self.corr_smooth = 0.0

    def update_fft(self, raw_bands: np.ndarray) -> None:
        """Update smooth spectrum bars and falling peak-hold caps."""
        attack = 0.55
        release = 0.18
        rising = raw_bands >= self.fft_smooth
        self.fft_smooth = np.where(
            rising,
            self.fft_smooth + (raw_bands - self.fft_smooth) * attack,
            self.fft_smooth + (raw_bands - self.fft_smooth) * release,
        )
        above_peak = self.fft_smooth >= self.fft_peaks
        self.fft_peaks = np.where(above_peak, self.fft_smooth, self.fft_peaks)
        self.fft_hold = np.where(above_peak, 22, np.maximum(0, self.fft_hold - 1))
        falling = self.fft_hold == 0
        self.fft_peaks = np.where(falling, np.maximum(0.0, self.fft_peaks - 0.012), self.fft_peaks)

    @staticmethod
    def _step_peak_hold(
        peak_db: float,
        hold_db: float,
        hold_frames: int,
        clip_frames: int,
    ) -> tuple[float, int, int]:
        if peak_db >= hold_db:
            hold_db, hold_frames = peak_db, 45
        elif hold_frames > 0:
            hold_frames -= 1
        else:
            hold_db = max(-60.0, hold_db - 0.35)
        clip_frames = 90 if peak_db > -0.1 else max(0, clip_frames - 1)
        return hold_db, hold_frames, clip_frames

    def update_meters(self, rms_l: float, rms_r: float, peak_l: float, peak_r: float) -> None:
        """Update dBFS meters, peak-hold ticks, and clip LED hold timers."""
        self.rms_l_db = max(rms_l, self.rms_l_db + (rms_l - self.rms_l_db) * 0.25)
        self.rms_r_db = max(rms_r, self.rms_r_db + (rms_r - self.rms_r_db) * 0.25)
        self.peak_l_db = max(peak_l, -60.0, self.peak_l_db - 0.6)
        self.peak_r_db = max(peak_r, -60.0, self.peak_r_db - 0.6)
        self.hold_l_db, self.hold_l_frames, self.clip_l_frames = self._step_peak_hold(
            peak_l, self.hold_l_db, self.hold_l_frames, self.clip_l_frames
        )
        self.hold_r_db, self.hold_r_frames, self.clip_r_frames = self._step_peak_hold(
            peak_r, self.hold_r_db, self.hold_r_frames, self.clip_r_frames
        )


# ---------------------------------------------------------------------------
# Studio Deck UI Renderer & Interaction Controller
# ---------------------------------------------------------------------------


def _truncate_text(font, text: str, max_px: int) -> str:
    """Ellipsize text so its rendered pixel width fits inside max_px."""
    if max_px <= 10 or not text:
        return ""
    if font.size(text)[0] <= max_px:
        return text
    trimmed = text
    while len(trimmed) > 1 and font.size(trimmed + "...")[0] > max_px:
        trimmed = trimmed[:-1]
    return trimmed + "..."


def _scale_color(color: tuple[int, int, int], factor: float) -> tuple[int, int, int]:
    """Scale an RGB color tuple cleanly into [0, 255]."""
    return (
        int(max(0, min(255, round(color[0] * factor)))),
        int(max(0, min(255, round(color[1] * factor)))),
        int(max(0, min(255, round(color[2] * factor)))),
    )


def _db_to_norm(db_val: float, floor_db: float = DB_FLOOR) -> float:
    """Map dBFS in [floor_db, 0] linearly to [0.0, 1.0]."""
    return float(max(0.0, min(1.0, (db_val - floor_db) / abs(floor_db))))


class StudioDeckApp:  # pylint: disable=too-many-instance-attributes
    """Interactive 60 FPS resizable Studio Playback Deck."""

    def __init__(self, pygame_mod, track_name: str) -> None:
        self.pg = pygame_mod
        self.track_name = track_name
        self.rendered_tracks = list_rendered_tracks()
        if track_name not in self.rendered_tracks:
            self.rendered_tracks.append(track_name)

        self.assets = load_studio_assets(track_name, load_stems=True)
        self.sr = self.assets.sample_rate

        self.pg.mixer.pre_init(self.sr, -16, 2, 1024)
        self.pg.init()  # pylint: disable=no-member

        win_w, win_h = choose_initial_window_size(self.pg)
        self.screen = self.pg.display.set_mode(
            (win_w, win_h),
            self.pg.RESIZABLE,  # pylint: disable=no-member
        )
        self.layout = compute_layout(win_w, win_h)
        self.clock = self.pg.time.Clock()

        self.font_xl = self.pg.font.SysFont("monospace", 34, bold=True)
        self.font_lg = self.pg.font.SysFont("monospace", 20, bold=True)
        self.font_md = self.pg.font.SysFont("monospace", 15, bold=True)
        self.font_sm = self.pg.font.SysFont("monospace", 13)
        self.font_xs = self.pg.font.SysFont("monospace", 11)

        self.deck = Deck(
            self.pg,
            self.assets.audio,
            sample_rate=self.sr,
            frame_starts=self.assets.starts,
            stems=self.assets.stems,
        )
        self.analyzer = AnalyzerState()
        self.status = "Press SPACE to play"
        self.scrubbing = False
        self.running = True

        # Interactive hitboxes refreshed during rendering
        self._mute_rects: dict[str, Any] = {}
        self._solo_rects: dict[str, Any] = {}
        self._section_pill_rects: list[tuple[Any, int]] = []

        # Cached waveform/timeline background surface
        self._timeline_surface: Any = None
        self._update_caption()
        self._rebuild_timeline_cache()

    def _update_caption(self) -> None:
        title = self.assets.amap.get("title", self.track_name)
        self.pg.display.set_caption(f"Studio Playback Deck — {title}")

    def _rebuild_timeline_cache(self) -> None:  # pylint: disable=too-many-locals
        """Pre-render the full-song waveform, section tints, and event ticks to a surface."""
        tl = self.layout.timeline
        surf = self.pg.Surface((max(1, tl.width), max(1, tl.height)))
        surf.fill(PANEL)

        amap = self.assets.amap
        total_dur = max(0.001, float(amap["duration_seconds"]))

        # 1. Section tinted bands + vertical boundaries
        for idx, sec in enumerate(amap["sections"]):
            x0 = int(tl.width * (float(sec["start_sec"]) / total_dur))
            x1 = int(tl.width * (float(sec["end_sec"]) / total_dur))
            w = max(1, x1 - x0)
            self.pg.draw.rect(surf, SECTION_SHADES[idx % 2], (x0, 0, w, tl.height))
            if x0 > 0:
                self.pg.draw.line(surf, BORDER, (x0, 0), (x0, tl.height), 1)

        # 2. Full-song stereo/mono waveform silhouette
        n_cols = max(1, tl.width)
        peak_pos, peak_neg, rms = compute_waveform_buckets(self.assets.audio, n_cols)
        mid_y = tl.height // 2
        amp = max(6.0, (tl.height - 10) * 0.48)
        for col in range(n_cols):
            y_hi = mid_y - int(round(float(peak_pos[col]) * amp))
            y_lo = mid_y - int(round(float(peak_neg[col]) * amp))
            if y_lo < y_hi:
                y_hi, y_lo = y_lo, y_hi
            self.pg.draw.line(surf, (76, 128, 178), (col, y_hi), (col, y_lo), 1)

            r_half = int(round(float(rms[col]) * amp))
            if r_half > 0:
                self.pg.draw.line(
                    surf,
                    (118, 206, 248),
                    (col, mid_y - r_half),
                    (col, mid_y + r_half),
                    1,
                )

        # Center hairline
        self.pg.draw.line(surf, (45, 52, 74), (0, mid_y), (tl.width, mid_y), 1)

        # 3. Event ticks (automations top strip, cutouts/turnarounds bottom ticks)
        for ev in self.assets.events:
            x0 = int(tl.width * max(0.0, min(1.0, ev.start_sec / total_dur)))
            x1 = int(tl.width * max(0.0, min(1.0, ev.end_sec / total_dur)))
            span = max(3, x1 - x0)
            if ev.kind == "automation":
                self.pg.draw.rect(surf, CYAN, (x0, 1, span, 3))
            elif ev.kind == "cutout":
                self.pg.draw.rect(surf, ACCENT, (x0, tl.height - 5, span, 4))
            else:
                self.pg.draw.rect(surf, AMBER, (x0, tl.height - 5, 3, 4))

        self.pg.draw.rect(surf, BORDER, (0, 0, tl.width, tl.height), 1)
        self._timeline_surface = surf

    # ------------------------------------------------------------------
    # Track Switching, Section Navigation & Event Handling
    # ------------------------------------------------------------------

    def _switch_track(self, new_track: str, resume_sample: int | None = None) -> None:
        """Load another rendered track cleanly into the deck."""
        was_playing = self.deck.playing
        self.deck.pause()
        self.track_name = new_track
        self.assets = load_studio_assets(new_track, load_stems=True)
        self.sr = self.assets.sample_rate
        self.deck = Deck(
            self.pg,
            self.assets.audio,
            sample_rate=self.sr,
            frame_starts=self.assets.starts,
            stems=self.assets.stems,
        )
        self.analyzer.reset()
        self._update_caption()
        self._rebuild_timeline_cache()
        if resume_sample is not None:
            self.deck.seek_sample(resume_sample)
        if was_playing:
            self.deck.play()
        self.status = f"Loaded {new_track}"

    def _cycle_track(self, delta: int) -> None:
        self.rendered_tracks = list_rendered_tracks()
        if len(self.rendered_tracks) <= 1:
            self.status = "Only 1 rendered track in output/"
            return
        try:
            idx = self.rendered_tracks.index(self.track_name)
        except ValueError:
            idx = 0
        nxt = self.rendered_tracks[(idx + delta) % len(self.rendered_tracks)]
        self._switch_track(nxt)

    def _current_section_index(self, secs: float) -> int:
        sections = self.assets.amap.get("sections", [])
        for idx, sec in enumerate(sections):
            if float(sec["start_sec"]) <= secs < float(sec["end_sec"]):
                return idx
        return max(0, len(sections) - 1)

    def _jump_to_section(self, sec_idx: int) -> None:
        sections = self.assets.amap.get("sections", [])
        if not 0 <= sec_idx < len(sections):
            return
        s0, s1 = section_sample_bounds(self.assets.amap, sections[sec_idx], self.deck.total)
        if self.deck.loop_enabled:
            self.deck.set_loop_range(s0, s1, enabled=True)
        self.deck.seek_sample(s0)
        self.status = f"Section {sec_idx + 1}: {sections[sec_idx]['name']}"

    def _toggle_section_loop(self) -> None:
        if self.deck.loop_enabled:
            self.deck.clear_loop()
            self.status = "Loop OFF"
            return
        secs = self.deck.current_sample() / float(self.sr)
        idx = self._current_section_index(secs)
        sec = self.assets.amap["sections"][idx]
        s0, s1 = section_sample_bounds(self.assets.amap, sec, self.deck.total)
        self.deck.set_loop_range(s0, s1, enabled=True)
        self.status = f"Looping: {sec['name']}"

    def _reload_current_track(self) -> None:
        from tracks import get_track  # pylint: disable=import-outside-toplevel

        was_playing = self.deck.playing
        resume_sample = self.deck.current_sample()
        self.deck.pause()
        self.screen.fill(BG)
        msg = self.font_lg.render(f"Re-rendering {self.track_name}...", True, ACCENT)
        self.screen.blit(msg, (30, 30))
        self.pg.display.flip()
        get_track(self.track_name).render_track(export_stems=self.deck.has_stems, quiet=True)
        self._switch_track(self.track_name, resume_sample=resume_sample)
        if was_playing and not self.deck.playing:
            self.deck.play()
        self.status = f"Reloaded {self.track_name}"

    def _scrub_to_mouse(self, mouse_x: int) -> None:
        tl = self.layout.timeline
        frac = (mouse_x - tl.x) / float(max(1, tl.width))
        frac = min(max(frac, 0.0), 1.0)
        self.deck.seek_sample(int(frac * max(0, self.deck.total - 1)))

    def _handle_number_key(self, num: int, mods: int) -> None:
        tracks = self.assets.amap.get("tracks", [])
        is_shift = bool(mods & self.pg.KMOD_SHIFT)  # pylint: disable=no-member
        is_ctrl = bool(mods & self.pg.KMOD_CTRL)  # pylint: disable=no-member
        if (is_shift or is_ctrl) and self.deck.has_stems:
            if 0 <= num - 1 < len(tracks):
                layer = tracks[num - 1]
                if is_ctrl:
                    self.deck.toggle_solo(layer)
                    self.status = f"Solo toggled: {layer}"
                else:
                    self.deck.toggle_mute(layer)
                    self.status = f"Mute toggled: {layer}"
            return
        self._jump_to_section(num - 1)

    def _handle_keydown(self, event) -> None:  # pylint: disable=too-many-branches
        pg = self.pg
        key = event.key
        cur_idx = self.deck.current_frame_index()
        if key in (pg.K_ESCAPE, pg.K_q):  # pylint: disable=no-member
            self.running = False
        elif key == pg.K_SPACE:  # pylint: disable=no-member
            self.deck.toggle()
            self.status = "Playing" if self.deck.playing else "Paused"
        elif key == pg.K_LEFT:  # pylint: disable=no-member
            self.deck.seek_frame(cur_idx - 4)
        elif key == pg.K_RIGHT:  # pylint: disable=no-member
            self.deck.seek_frame(cur_idx + 4)
        elif key == pg.K_DOWN:  # pylint: disable=no-member
            self.deck.seek_frame(cur_idx - 16)
        elif key == pg.K_UP:  # pylint: disable=no-member
            self.deck.seek_frame(cur_idx + 16)
        elif key == pg.K_l:  # pylint: disable=no-member
            self._toggle_section_loop()
        elif key == pg.K_LEFTBRACKET:  # pylint: disable=no-member
            self._cycle_track(-1)
        elif key == pg.K_RIGHTBRACKET:  # pylint: disable=no-member
            self._cycle_track(1)
        elif key == pg.K_r:  # pylint: disable=no-member
            self._reload_current_track()
        elif key == pg.K_0:  # pylint: disable=no-member
            self.deck.clear_stem_mix()
            self.status = "Stem mix cleared (master)"
        elif pg.K_1 <= key <= pg.K_9:  # pylint: disable=no-member
            self._handle_number_key(key - pg.K_0, event.mod)  # pylint: disable=no-member

    def _handle_click(self, pos: tuple[int, int]) -> None:
        # 1. Timeline scrub
        if self.layout.timeline.inflate(0, 10).collidepoint(pos):
            self.scrubbing = True
            self._scrub_to_mouse(pos[0])
            return
        # 2. Section header pills
        for rect, sec_idx in self._section_pill_rects:
            if rect.collidepoint(pos):
                self._jump_to_section(sec_idx)
                return
        # 3. Stem Mute / Solo buttons
        for layer, rect in self._mute_rects.items():
            if rect.collidepoint(pos):
                if self.deck.toggle_mute(layer):
                    self.status = f"Mute: {layer}"
                return
        for layer, rect in self._solo_rects.items():
            if rect.collidepoint(pos):
                if self.deck.toggle_solo(layer):
                    self.status = f"Solo: {layer}"
                return

    def _handle_event(self, event) -> None:
        pg = self.pg
        if event.type == pg.QUIT:  # pylint: disable=no-member
            self.running = False
        elif event.type == pg.VIDEORESIZE:  # pylint: disable=no-member
            new_w = max(MIN_WIDTH, event.w)
            new_h = max(MIN_HEIGHT, event.h)
            self.screen = pg.display.set_mode(
                (new_w, new_h),
                pg.RESIZABLE,  # pylint: disable=no-member
            )
            self.layout = compute_layout(new_w, new_h)
            self._rebuild_timeline_cache()
        elif event.type == pg.KEYDOWN:  # pylint: disable=no-member
            self._handle_keydown(event)
        elif event.type == pg.MOUSEBUTTONDOWN and event.button == 1:  # pylint: disable=no-member
            self._handle_click(event.pos)
        elif event.type == pg.MOUSEBUTTONUP and event.button == 1:  # pylint: disable=no-member
            self.scrubbing = False
        elif event.type == pg.MOUSEMOTION and self.scrubbing:  # pylint: disable=no-member
            self._scrub_to_mouse(event.pos[0])

    # ------------------------------------------------------------------
    # Frame Timing & Beat Pulse Helpers
    # ------------------------------------------------------------------

    def _compute_beat_phase(self, sample: int, frame_info: dict) -> tuple[int, int, float]:
        """Return (beat_0_to_3, step16_0_to_15, bar_progress_0_to_1)."""
        amap = self.assets.amap
        bpb = int(amap.get("beats_per_bar", 4))
        spb = amap.get("samples_per_beat")
        s0 = int(frame_info.get("start_sample", 0))
        s1 = int(frame_info.get("end_sample", s0 + self.sr))
        bar_len = max(1, s1 - s0)
        bar_frac = max(0.0, min(0.9999, (sample - s0) / float(bar_len)))

        if spb and int(spb) > 0:
            beat_f = max(0.0, (sample - s0) / float(spb))
            beat_idx = int(beat_f) % max(1, bpb)
            step16 = int(beat_f * 4.0) % max(4, bpb * 4)
            return beat_idx, step16, bar_frac

        # Continuous-tempo fallback (e.g., bird_bath)
        live_bpm = float(frame_info.get("bpm", 100.0))
        beat_f = (sample / float(self.sr)) * (live_bpm / 60.0)
        return int(beat_f) % 4, int(beat_f * 4.0) % 16, bar_frac

    def _layer_activity(self, layer: str, sample: int, bar_track_info: dict) -> float:
        """Return [0, 1] live activity level (60 Hz stem RMS if loaded, else scheduled gain)."""
        if not self.deck.is_layer_audible(layer):
            return 0.0
        sched = min(1.0, float(bar_track_info["gain"]) / 1.15) if bar_track_info["active"] else 0.0
        env = self.assets.stem_envelopes.get(layer)
        if env is not None and env.size > 0 and self.deck.playing:
            idx = int((sample / float(self.sr)) * STEM_ENV_RATE_HZ)
            idx = max(0, min(env.size - 1, idx))
            return float(env[idx])
        return sched

    # ------------------------------------------------------------------
    # Panel Renderers (4-Band Studio Deck)
    # ------------------------------------------------------------------

    def _draw_panel_box(self, rect, fill=PANEL) -> None:
        self.pg.draw.rect(self.screen, fill, rect, border_radius=6)
        self.pg.draw.rect(self.screen, BORDER, rect, 1, border_radius=6)

    def _render_header(  # pylint: disable=too-many-locals,too-many-branches,too-many-statements
        self,
        sample: int,
        frame_idx: int,
        frame_info: dict,
        sec_idx: int,
    ) -> None:
        box = self.layout.header
        self._draw_panel_box(box)

        amap = self.assets.amap
        sections = amap["sections"]
        sec = sections[sec_idx]
        secs = sample / float(self.sr)

        # Left column: BAR/CYCLE headline + 4-beat pulse LEDs + 16th ticker
        unit_label = amap.get("unit_label", "BAR")
        if unit_label == "CYCLE":
            cur_cycle = frame_info.get("cycle", 1)
            total_cycles = amap.get("total_cycles", 1)
            headline = f"CYCLE {cur_cycle:02d}/{total_cycles:02d}"
        else:
            cur_bar = frame_info.get("bar", frame_idx + 1)
            headline = f"{unit_label} {cur_bar:03d}/{amap['total_bars']}"

        head_surf = self.font_xl.render(headline, True, FG)
        self.screen.blit(head_surf, (box.x + 14, box.y + 8))

        beat_idx, step16, _ = self._compute_beat_phase(sample, frame_info)
        led_x = box.x + 18 + head_surf.get_width()
        led_y = box.y + 20
        for b in range(4):
            active = self.deck.playing and b == beat_idx
            col = ACCENT if (active and b == 0) else (CYAN if active else (46, 52, 72))
            self.pg.draw.circle(self.screen, col, (led_x + b * 18, led_y), 6)
        # Compact 16th-note ticker directly under beat LEDs
        for s in range(16):
            sx = led_x - 4 + s * 4
            scol = CYAN if (self.deck.playing and s == step16) else (44, 48, 66)
            self.pg.draw.rect(self.screen, scol, (sx, led_y + 11, 3, 4))

        # Section title + description (middle column)
        sec_x = led_x + 84
        right_reserve = 320
        mid_max_w = max(140, box.right - right_reserve - sec_x)
        sec_title = _truncate_text(self.font_lg, sec["name"].upper(), mid_max_w)
        self.screen.blit(self.font_lg.render(sec_title, True, ACCENT), (sec_x, box.y + 10))

        desc = str(sec.get("description", ""))
        desc_fit = _truncate_text(self.font_sm, desc, mid_max_w)
        self.screen.blit(self.font_sm.render(desc_fit, True, DIM), (sec_x, box.y + 36))

        # Next section preview badge on bottom line of header
        if sec_idx + 1 < len(sections):
            nxt = sections[sec_idx + 1]
            cur_bar_num = int(frame_info.get("bar", frame_idx + 1))
            nxt_bar = int(nxt.get("start_bar", cur_bar_num))
            rem = max(0, nxt_bar - cur_bar_num)
            unit_word = "s" if unit_label == "CYCLE" else "bars"
            if unit_label == "CYCLE":
                rem_val = max(0, int(round(float(nxt["start_sec"]) - secs)))
                nxt_txt = f"NEXT (in {rem_val}{unit_word}): {nxt['name']}"
            else:
                nxt_txt = f"NEXT (in {rem} {unit_word}): {nxt['name']}"
        else:
            nxt_txt = "FINAL SECTION"
        nxt_fit = _truncate_text(self.font_xs, nxt_txt, box.width - right_reserve - 24)
        self.screen.blit(self.font_xs.render(nxt_fit, True, AMBER), (box.x + 14, box.bottom - 20))

        # Right column: MM:SS clock, BPM/key badge, and state pill
        stamp = f"{format_timestamp(secs)} / {amap['duration_formatted']}"
        stamp_surf = self.font_lg.render(stamp, True, FG)
        self.screen.blit(stamp_surf, (box.right - 14 - stamp_surf.get_width(), box.y + 8))

        live_bpm = frame_info.get("bpm")
        if live_bpm is not None:
            bpm_str = f"{live_bpm:5.1f} BPM"
        else:
            bpm_str = str(amap.get("bpm_display", ""))
        key_str = f"{amap.get('root_note', '')} {amap.get('scale', '')}".strip()
        meta = f"{bpm_str}  |  {key_str}"
        meta_surf = self.font_sm.render(meta, True, CYAN)
        self.screen.blit(meta_surf, (box.right - 14 - meta_surf.get_width(), box.y + 36))

        # Status pill (PLAYING / LOOPING / PAUSED) + track counter
        if self.deck.loop_enabled and self.deck.playing:
            pill_txt, pill_col = "LOOPING", AMBER
        elif self.deck.playing:
            pill_txt, pill_col = "PLAYING", GREEN
        elif self.deck.loop_enabled:
            pill_txt, pill_col = "LOOP PAUSED", AMBER
        else:
            pill_txt, pill_col = "PAUSED", DIM

        pill_w = self.font_xs.size(pill_txt)[0] + 16
        pill_rect = self.pg.Rect(box.right - 14 - pill_w, box.bottom - 24, pill_w, 18)
        self.pg.draw.rect(self.screen, _scale_color(pill_col, 0.25), pill_rect, border_radius=4)
        self.pg.draw.rect(self.screen, pill_col, pill_rect, 1, border_radius=4)
        self.screen.blit(
            self.font_xs.render(pill_txt, True, pill_col),
            (pill_rect.x + 8, pill_rect.y + 3),
        )
        stat_fit = _truncate_text(self.font_xs, self.status, 200)
        stat_surf = self.font_xs.render(stat_fit, True, DIM)
        self.screen.blit(stat_surf, (pill_rect.x - 10 - stat_surf.get_width(), box.bottom - 20))

    def _render_layer_matrix(  # pylint: disable=too-many-locals,too-many-branches,too-many-statements
        self,
        sample: int,
        frame_info: dict,
    ) -> None:
        box = self.layout.layer_matrix
        self._draw_panel_box(box)
        self._mute_rects.clear()
        self._solo_rects.clear()

        tracks: list[str] = self.assets.amap["tracks"]
        # Header label inside matrix box
        hdr = f"LIVE LAYER MATRIX ({len(tracks)} layers)"
        self.screen.blit(self.font_xs.render(hdr, True, CYAN), (box.x + 10, box.y + 6))
        if self.deck.has_stems:
            tag = "LIVE STEMS"
            tag_surf = self.font_xs.render(tag, True, GREEN)
            self.screen.blit(tag_surf, (box.right - 10 - tag_surf.get_width(), box.y + 6))

        top_y, row_step, row_h = self.layout.layer_row_geometry(len(tracks))
        lx = self.layout.matrix_lanes.x
        lw = self.layout.matrix_lanes.width

        for idx, name in enumerate(tracks):
            y = top_y + idx * row_step
            row_rect = self.pg.Rect(lx, y, lw, row_h)
            st = frame_info["tracks"][name]
            active = bool(st["active"])
            audible = self.deck.is_layer_audible(name)
            color = TRACK_COLORS.get(name, FALLBACK_PALETTE[idx % len(FALLBACK_PALETTE)])

            bg_col = PANEL_ALT if (active and audible) else (18, 19, 28)
            self.pg.draw.rect(self.screen, bg_col, row_rect, border_radius=4)

            cy = y + row_h // 2
            # 1. Status LED
            led_col = color if (active and audible) else (52, 56, 72)
            self.pg.draw.circle(self.screen, led_col, (lx + 11, cy), 5)

            # 2. Layer name
            name_w = min(132, int(lw * 0.25))
            name_col = color if (active and audible) else DIM
            name_txt = _truncate_text(self.font_sm, name, name_w)
            self.screen.blit(self.font_sm.render(name_txt, True, name_col), (lx + 22, cy - 7))

            # 3. Active clip pill
            clip_x = lx + 26 + name_w
            clip_w = min(118, int(lw * 0.21))
            clip_name = st.get("clip") or "—"
            clip_rect = self.pg.Rect(clip_x, y + 3, clip_w, max(12, row_h - 6))
            if active and st.get("clip"):
                self.pg.draw.rect(
                    self.screen, _scale_color(color, 0.22), clip_rect, border_radius=3
                )
                clip_lbl = _truncate_text(self.font_xs, str(clip_name), clip_w - 8)
                self.screen.blit(
                    self.font_xs.render(clip_lbl, True, FG if audible else DIM),
                    (clip_rect.x + 4, cy - 6),
                )
            else:
                self.screen.blit(self.font_xs.render("—", True, (62, 66, 86)), (clip_x + 6, cy - 6))

            # 4. Gain ramp indicator (↗ / ↘ / —)
            ramp_x = clip_rect.right + 6
            g_start = float(st.get("gain_start", st.get("gain", 0.0)))
            g_end = float(st.get("gain_end", st.get("gain", 0.0)))
            if not active:
                ramp_sym, ramp_col = "·", DIM
            elif g_end > g_start + 0.005:
                ramp_sym, ramp_col = "↗", GREEN
            elif g_end < g_start - 0.005:
                ramp_sym, ramp_col = "↘", AMBER
            else:
                ramp_sym, ramp_col = "—", DIM
            self.screen.blit(self.font_sm.render(ramp_sym, True, ramp_col), (ramp_x, cy - 7))

            # 5. Interactive [M] / [S] buttons on far right when stems exist
            right_cursor = lx + lw - 4
            if self.deck.has_stems:
                btn_s = self.pg.Rect(right_cursor - 20, y + 3, 20, max(12, row_h - 6))
                btn_m = self.pg.Rect(btn_s.x - 23, y + 3, 20, max(12, row_h - 6))
                self._solo_rects[name] = btn_s
                self._mute_rects[name] = btn_m
                right_cursor = btn_m.x - 6

                is_muted = name in self.deck.muted
                is_solo = name in self.deck.soloed
                m_bg = RED if is_muted else (36, 39, 56)
                s_bg = AMBER if is_solo else (36, 39, 56)
                self.pg.draw.rect(self.screen, m_bg, btn_m, border_radius=3)
                self.pg.draw.rect(self.screen, s_bg, btn_s, border_radius=3)
                self.screen.blit(
                    self.font_xs.render("M", True, BG if is_muted else DIM),
                    (btn_m.x + 6, cy - 6),
                )
                self.screen.blit(
                    self.font_xs.render("S", True, BG if is_solo else DIM),
                    (btn_s.x + 6, cy - 6),
                )

            # 6. Visual LPF cutoff bar
            lpf_w = 54
            lpf_x = right_cursor - lpf_w
            right_cursor = lpf_x - 6
            lpf_hz = st.get("lp_cutoff_hz")
            if active and lpf_hz:
                lpf_norm = max(
                    0.0,
                    min(1.0, (math.log10(max(120.0, float(lpf_hz))) - 2.08) / (4.20 - 2.08)),
                )
                bar_r = self.pg.Rect(lpf_x, cy + 2, lpf_w, 5)
                self.pg.draw.rect(self.screen, (38, 42, 60), bar_r, border_radius=2)
                self.pg.draw.rect(
                    self.screen, CYAN, (lpf_x, cy + 2, int(lpf_w * lpf_norm), 5), border_radius=2
                )
                hz_txt = f"{lpf_hz / 1000.0:.1f}k" if lpf_hz >= 1000 else f"{int(lpf_hz)}"
                self.screen.blit(self.font_xs.render(f"LP {hz_txt}", True, CYAN), (lpf_x, cy - 10))
            else:
                self.screen.blit(
                    self.font_xs.render("FULL", True, (62, 66, 86)),
                    (lpf_x + 8, cy - 6),
                )

            # 7. Live activity meter (stem RMS or scheduled gain)
            meter_x = ramp_x + 18
            meter_w = max(30, right_cursor - meter_x)
            meter_h = min(12, max(6, row_h - 14))
            meter_y = cy - meter_h // 2
            self.pg.draw.rect(
                self.screen, (34, 38, 54), (meter_x, meter_y, meter_w, meter_h), border_radius=3
            )
            lvl = self._layer_activity(name, sample, st)
            fill_w = int(round(meter_w * max(0.0, min(1.0, lvl))))
            if fill_w > 0:
                self.pg.draw.rect(
                    self.screen, color, (meter_x, meter_y, fill_w, meter_h), border_radius=3
                )
            # Subtle scheduled-gain tick when using live stem RMS
            if self.deck.has_stems and active:
                sched = min(1.0, float(st["gain"]) / 1.15)
                tx = meter_x + int(round(meter_w * sched))
                self.pg.draw.line(self.screen, FG, (tx, meter_y - 1), (tx, meter_y + meter_h), 1)

        # Left footer strip: Stem mixer summary
        mf = self.layout.matrix_footer
        self.pg.draw.rect(self.screen, (17, 19, 28), mf, border_radius=4)
        self.pg.draw.rect(self.screen, BORDER, mf, 1, border_radius=4)
        if self.deck.has_stems:
            m_cnt, s_cnt = len(self.deck.muted), len(self.deck.soloed)
            info = (
                f"STEM MIXER: {len(self.deck.stems)}/{len(tracks)} loaded  |  "
                f"Muted: {m_cnt}  Solo: {s_cnt}  |  [0] Clear"
            )
            col = AMBER if (m_cnt or s_cnt) else GREEN
        else:
            info = "MASTER MIX MODE  (run --stems for live per-layer mute/solo & stem RMS)"
            col = DIM
        info_fit = _truncate_text(self.font_xs, info, mf.width - 14)
        self.screen.blit(
            self.font_xs.render(info_fit, True, col),
            (mf.x + 8, mf.y + mf.height // 2 - 6),
        )

    def _render_arrangement_roll(  # pylint: disable=too-many-locals,too-many-statements
        self,
        sample: int,
        frame_idx: int,
        frame_info: dict,
    ) -> None:
        box = self.layout.arrangement_roll
        self._draw_panel_box(box)

        amap = self.assets.amap
        bars = amap["bars"]
        tracks: list[str] = amap["tracks"]
        _, _, bar_frac = self._compute_beat_phase(sample, frame_info)
        center_bar_f = float(frame_idx) + bar_frac  # 0-based continuous index

        lanes = self.layout.roll_lanes
        top_y, row_step, row_h = self.layout.layer_row_geometry(len(tracks))
        px_per_bar = lanes.width / (2.0 * ROLL_HALF_WINDOW)
        center_x = lanes.x + lanes.width * 0.5

        # Header ruler
        self.screen.blit(
            self.font_xs.render("SCROLLING DAW ARRANGEMENT ROLL (±16 bars)", True, CYAN),
            (box.x + 10, box.y + 6),
        )

        # Visible bar range
        b_min = max(0, int(math.floor(center_bar_f - ROLL_HALF_WINDOW)) - 1)
        b_max = min(len(bars) - 1, int(math.ceil(center_bar_f + ROLL_HALF_WINDOW)) + 1)

        # Set clip rect for clean scrolling edges
        prev_clip = self.screen.get_clip()
        clip_r = self.pg.Rect(lanes.x, box.y + 18, lanes.width, lanes.bottom - box.y - 16)
        self.screen.set_clip(clip_r)

        # Subtle lane backgrounds
        for t_idx in range(len(tracks)):
            ly = top_y + t_idx * row_step
            shade = (18, 20, 30) if t_idx % 2 == 0 else (15, 17, 26)
            self.pg.draw.rect(self.screen, shade, (lanes.x, ly, lanes.width, row_h))

        # Vertical bar gridlines + bar numbers + section boundaries
        prev_sec = bars[b_min]["section"] if b_min < len(bars) else ""
        for b_idx in range(b_min, b_max + 1):
            bx = int(round(center_x + (b_idx - center_bar_f) * px_per_bar))
            is_major = (b_idx % 4) == 0
            sec_change = b_idx > 0 and bars[b_idx]["section"] != prev_sec
            prev_sec = bars[b_idx]["section"]

            line_col = ACCENT if sec_change else ((50, 56, 78) if is_major else (28, 32, 46))
            self.pg.draw.line(self.screen, line_col, (bx, lanes.y), (bx, lanes.bottom), 1)
            if is_major or sec_change:
                bar_num = bars[b_idx].get("bar", b_idx + 1)
                lbl_col = ACCENT if sec_change else DIM
                self.screen.blit(
                    self.font_xs.render(str(bar_num), True, lbl_col),
                    (bx + 2, box.y + 12),
                )

        # Per-lane clip blocks scaled by gain_start -> gain_end
        for t_idx, name in enumerate(tracks):
            ly = top_y + t_idx * row_step
            color = TRACK_COLORS.get(name, FALLBACK_PALETTE[t_idx % len(FALLBACK_PALETTE)])
            audible = self.deck.is_layer_audible(name)
            draw_col = color if audible else _scale_color(color, 0.3)

            for b_idx in range(b_min, b_max + 1):
                st = bars[b_idx]["tracks"][name]
                if not st["active"]:
                    continue
                x0 = int(round(center_x + (b_idx - center_bar_f) * px_per_bar))
                x1 = int(round(center_x + (b_idx + 1 - center_bar_f) * px_per_bar))
                bw = max(2, x1 - x0 - 1)
                g0 = min(1.0, max(0.15, float(st.get("gain_start", st["gain"])) / 1.15))
                g1 = min(1.0, max(0.15, float(st.get("gain_end", st["gain"])) / 1.15))
                h0 = max(3, int(round((row_h - 4) * g0)))
                h1 = max(3, int(round((row_h - 4) * g1)))
                y_bot = ly + row_h - 2
                # Draw trapezoid reflecting gain ramp across the bar
                pts = [
                    (x0, y_bot),
                    (x0, y_bot - h0),
                    (x0 + bw, y_bot - h1),
                    (x0 + bw, y_bot),
                ]
                fill_col = _scale_color(draw_col, 0.45 + 0.45 * ((g0 + g1) * 0.5))
                self.pg.draw.polygon(self.screen, fill_col, pts)
                self.pg.draw.line(self.screen, draw_col, (x0, y_bot - h0), (x0 + bw, y_bot - h1), 2)

        # Cutout / turnaround highlights on roll
        for ev in self.assets.events:
            if ev.kind == "automation":
                continue
            eb0 = ev.start_bar - 1.0
            eb1 = ev.end_bar
            if eb1 < b_min or eb0 > b_max + 1:
                continue
            x0 = int(round(center_x + (eb0 - center_bar_f) * px_per_bar))
            x1 = int(round(center_x + (eb1 - center_bar_f) * px_per_bar))
            self.pg.draw.rect(self.screen, ev.color, (x0, lanes.y, max(3, x1 - x0), 4))

        # Fixed center playhead
        px = int(round(center_x))
        self.pg.draw.line(self.screen, FG, (px, lanes.y - 2), (px, lanes.bottom + 2), 2)
        self.pg.draw.polygon(
            self.screen,
            ACCENT,
            [(px - 5, lanes.y - 4), (px + 5, lanes.y - 4), (px, lanes.y + 3)],
        )
        self.screen.set_clip(prev_clip)

    def _render_fx_strip(  # pylint: disable=too-many-locals,too-many-statements
        self,
        sample: int,
        sec_idx: int,
    ) -> None:
        box = self.layout.fx_strip
        self._draw_panel_box(box, fill=(18, 20, 30))

        secs = sample / float(self.sr)
        sec = self.assets.amap["sections"][sec_idx]

        # Section-level metadata badges (knob_focus, scene_morph, drive_range)
        badges: list[tuple[str, tuple[int, int, int]]] = []
        if sec.get("knob_focus"):
            badges.append((f"KNOB: {sec['knob_focus']}", CYAN))
        if sec.get("scene_morph"):
            badges.append((f"MORPH: {sec['scene_morph']}", AMBER))
        if sec.get("drive_range"):
            dr = sec["drive_range"]
            badges.append((f"DRIVE {dr[0]:.2f}→{dr[1]:.2f}", ACCENT))

        # Active events + next upcoming event
        active_evs = [ev for ev in self.assets.events if ev.start_sec <= secs <= ev.end_sec]
        upcoming_evs = [ev for ev in self.assets.events if ev.start_sec > secs]

        x = box.x + 8
        y_top = box.y + 5
        self.screen.blit(self.font_xs.render("FX / EVENTS:", True, DIM), (x, y_top))
        x += 88

        if active_evs:
            ev = active_evs[0]
            dur = max(0.001, ev.end_sec - ev.start_sec)
            prog = max(0.0, min(1.0, (secs - ev.start_sec) / dur))
            ev_txt = f"{ev.label} ({ev.detail})" if ev.detail else ev.label
            max_w = max(140, box.width // 2 - 40)
            ev_fit = _truncate_text(self.font_xs, ev_txt, max_w)
            self.screen.blit(self.font_xs.render(ev_fit, True, ev.color), (x, y_top))
            # Live progress bar under active event
            bar_w = min(max_w, max(90, self.font_xs.size(ev_fit)[0]))
            pb_rect = self.pg.Rect(x, box.bottom - 12, bar_w, 6)
            self.pg.draw.rect(self.screen, (36, 40, 58), pb_rect, border_radius=2)
            self.pg.draw.rect(
                self.screen,
                ev.color,
                (pb_rect.x, pb_rect.y, int(round(bar_w * prog)), pb_rect.height),
                border_radius=2,
            )
            x += bar_w + 14
        elif upcoming_evs:
            nxt = upcoming_evs[0]
            eta = max(0.0, nxt.start_sec - secs)
            up_txt = f"Next in {eta:4.1f}s: {nxt.label}"
            up_fit = _truncate_text(self.font_xs, up_txt, max(140, box.width // 2 - 40))
            self.screen.blit(self.font_xs.render(up_fit, True, DIM), (x, y_top))
            x += self.font_xs.size(up_fit)[0] + 14
        else:
            self.screen.blit(self.font_xs.render("Steady state", True, DIM), (x, y_top))
            x += 96

        # Right-side section badges
        bx = box.right - 8
        for txt, col in reversed(badges):
            bw = self.font_xs.size(txt)[0] + 12
            if bx - bw < x:
                break
            br = self.pg.Rect(bx - bw, box.y + (box.height - 20) // 2, bw, 20)
            self.pg.draw.rect(self.screen, _scale_color(col, 0.18), br, border_radius=4)
            self.pg.draw.rect(self.screen, col, br, 1, border_radius=4)
            self.screen.blit(self.font_xs.render(txt, True, col), (br.x + 6, br.y + 4))
            bx = br.x - 6

    def _render_spectrum(self, sample: int) -> None:  # pylint: disable=too-many-locals
        box = self.layout.spectrum
        self._draw_panel_box(box)
        self.screen.blit(
            self.font_xs.render("48-BAND LOG FFT SPECTRUM (20 Hz – 18 kHz)", True, CYAN),
            (box.x + 10, box.y + 6),
        )

        if self.deck.playing:
            raw_bands, _ = compute_fft_bands(
                self.deck.active_audio,
                sample,
                sample_rate=self.sr,
                n_fft=FFT_SIZE,
                n_bands=FFT_BANDS,
            )
        else:
            raw_bands = np.zeros(FFT_BANDS, dtype=np.float32)
        self.analyzer.update_fft(raw_bands)

        plot = self.pg.Rect(box.x + 10, box.y + 24, box.width - 20, box.height - 44)
        self.pg.draw.rect(self.screen, (15, 17, 25), plot, border_radius=3)

        # Horizontal dB gridlines
        for frac in (0.25, 0.5, 0.75):
            gy = plot.y + int(plot.height * frac)
            self.pg.draw.line(self.screen, (28, 32, 46), (plot.x, gy), (plot.right, gy), 1)

        # Frequency zone markers + 120 Hz mono sub boundary
        top_f = min(FFT_FMAX, self.sr * 0.48)
        log_min = math.log10(FFT_FMIN)
        log_span = math.log10(top_f) - log_min

        def _freq_x(hz: float) -> int:
            norm = (math.log10(hz) - log_min) / log_span
            return plot.x + int(round(plot.width * max(0.0, min(1.0, norm))))

        sub_x = _freq_x(120.0)
        for dy in range(plot.y, plot.bottom, 6):
            y2 = min(plot.bottom, dy + 3)
            self.pg.draw.line(self.screen, ACCENT, (sub_x, dy), (sub_x, y2), 1)

        zone_labels = (
            (55.0, "SUB <120Hz", ACCENT),
            (300.0, "LOW", AMBER),
            (1600.0, "MID", GREEN),
            (8000.0, "AIR", CYAN),
        )
        for hz, lbl, col in zone_labels:
            zx = _freq_x(hz)
            lsurf = self.font_xs.render(lbl, True, col)
            lx = max(plot.x, min(plot.right - lsurf.get_width(), zx - lsurf.get_width() // 2))
            self.screen.blit(lsurf, (lx, plot.bottom + 4))

        # 48 bars + falling peak caps
        band_w = plot.width / float(FFT_BANDS)
        for i in range(FFT_BANDS):
            val = float(self.analyzer.fft_smooth[i])
            pk = float(self.analyzer.fft_peaks[i])
            bx = plot.x + int(round(i * band_w)) + 1
            bw = max(2, int(round((i + 1) * band_w)) - int(round(i * band_w)) - 2)
            bh = int(round(val * (plot.height - 4)))
            if bh > 0:
                t = i / float(max(1, FFT_BANDS - 1))
                # Gradient: purple/accent sub -> cyan mids -> bright aqua air
                col = (
                    int(175 * (1.0 - t) + 70 * t),
                    int(80 * (1.0 - t) + 225 * t),
                    int(255 * (1.0 - 0.1 * t)),
                )
                self.pg.draw.rect(self.screen, col, (bx, plot.bottom - bh, bw, bh))
            if pk > 0.02:
                py = plot.bottom - int(round(pk * (plot.height - 4)))
                self.pg.draw.rect(self.screen, FG, (bx, py, bw, 2))

    def _render_oscilloscope(self, sample: int) -> None:
        box = self.layout.oscilloscope
        self._draw_panel_box(box)
        self.screen.blit(
            self.font_xs.render("OSCILLOSCOPE (25 ms Z-CROSS)", True, CYAN),
            (box.x + 10, box.y + 6),
        )

        plot = self.pg.Rect(box.x + 10, box.y + 24, box.width - 20, box.height - 34)
        self.pg.draw.rect(self.screen, (15, 17, 25), plot, border_radius=3)

        mid_y = plot.y + plot.height // 2
        self.pg.draw.line(self.screen, (36, 42, 60), (plot.x, mid_y), (plot.right, mid_y), 1)

        if self.deck.playing:
            wave = compute_oscilloscope(
                self.deck.active_audio,
                sample,
                sample_rate=self.sr,
                window_ms=25.0,
                n_points=min(240, max(64, plot.width)),
            )
        else:
            wave = np.zeros(64, dtype=np.float32)

        n_pts = wave.shape[0]
        amp = (plot.height - 12) * 0.48
        pts = [
            (
                plot.x + int(round((i / float(max(1, n_pts - 1))) * (plot.width - 1))),
                mid_y - int(round(float(wave[i]) * amp)),
            )
            for i in range(n_pts)
        ]
        if len(pts) >= 2:
            self.pg.draw.aalines(self.screen, GREEN, False, pts)

    def _render_goniometer(self, sample: int) -> None:  # pylint: disable=too-many-locals
        box = self.layout.goniometer
        self._draw_panel_box(box)
        self.screen.blit(
            self.font_xs.render("STEREO PHASE", True, CYAN),
            (box.x + 10, box.y + 6),
        )

        corr_h = 24
        plot = self.pg.Rect(box.x + 10, box.y + 24, box.width - 20, box.height - 36 - corr_h)
        self.pg.draw.rect(self.screen, (15, 17, 25), plot, border_radius=3)

        cx = plot.x + plot.width // 2
        cy = plot.y + plot.height // 2
        radius = max(12, min(plot.width, plot.height) // 2 - 6)

        # Reference circle + M/S crosshairs
        self.pg.draw.circle(self.screen, (34, 40, 58), (cx, cy), radius, 1)
        self.pg.draw.line(self.screen, (32, 36, 52), (cx, cy - radius), (cx, cy + radius), 1)
        self.pg.draw.line(self.screen, (32, 36, 52), (cx - radius, cy), (cx + radius, cy), 1)

        if self.deck.playing:
            pts_xy, corr = compute_stereo_analysis(self.deck.active_audio, sample, n_samples=384)
            self.analyzer.corr_smooth += (corr - self.analyzer.corr_smooth) * 0.25
            for idx in range(0, pts_xy.shape[0], 2):
                px = cx + int(round(float(pts_xy[idx, 0]) * radius))
                py = cy - int(round(float(pts_xy[idx, 1]) * radius))
                if plot.collidepoint((px, py)):
                    self.screen.fill(CYAN, (px, py, 2, 2))
        else:
            self.analyzer.corr_smooth *= 0.85

        # Phase correlation bar (-1 .. 0 .. +1)
        bar_y = plot.bottom + 8
        bar_r = self.pg.Rect(plot.x, bar_y, plot.width, 10)
        self.pg.draw.rect(self.screen, (20, 22, 32), bar_r, border_radius=3)
        mid_x = bar_r.x + bar_r.width // 2
        self.pg.draw.line(self.screen, BORDER, (mid_x, bar_r.y), (mid_x, bar_r.bottom), 1)

        c_val = max(-1.0, min(1.0, self.analyzer.corr_smooth))
        fill_len = int(round(abs(c_val) * (bar_r.width * 0.5)))
        c_col = GREEN if c_val >= 0.2 else (AMBER if c_val >= -0.1 else RED)
        if c_val >= 0:
            self.pg.draw.rect(self.screen, c_col, (mid_x, bar_r.y + 1, fill_len, bar_r.height - 2))
        else:
            self.pg.draw.rect(
                self.screen, c_col, (mid_x - fill_len, bar_r.y + 1, fill_len, bar_r.height - 2)
            )

        self.screen.blit(self.font_xs.render("-1", True, DIM), (bar_r.x, bar_r.bottom + 2))
        c_txt = f"{c_val:+.2f}"
        cs = self.font_xs.render(c_txt, True, c_col)
        self.screen.blit(cs, (mid_x - cs.get_width() // 2, bar_r.bottom + 2))
        p1 = self.font_xs.render("+1", True, DIM)
        self.screen.blit(p1, (bar_r.right - p1.get_width(), bar_r.bottom + 2))

    def _render_master_meters(self) -> None:  # pylint: disable=too-many-locals
        box = self.layout.master_meters
        self._draw_panel_box(box)
        self.screen.blit(
            self.font_xs.render("MASTER dBFS", True, CYAN),
            (box.x + 10, box.y + 6),
        )

        rms_l, rms_r, peak_l, peak_r = self.deck.dbfs_levels()
        self.analyzer.update_meters(rms_l, rms_r, peak_l, peak_r)

        # Dual vertical calibrated dBFS bars + scale ticks + clip LEDs
        top_y = box.y + 28
        bot_y = box.bottom - 42
        bar_h = max(40, bot_y - top_y)
        bar_w = max(18, min(32, (box.width - 68) // 2))
        x_l = box.x + 36
        x_r = x_l + bar_w + 14

        # dB scale labels on the left
        for db_mark in (0, -6, -12, -24, -36, -48):
            frac = _db_to_norm(float(db_mark))
            my = bot_y - int(round(frac * bar_h))
            self.screen.blit(self.font_xs.render(f"{db_mark:>3d}", True, DIM), (box.x + 6, my - 6))
            self.pg.draw.line(self.screen, (36, 40, 58), (x_l - 4, my), (x_r + bar_w + 4, my), 1)

        channels = (
            ("L", x_l, self.analyzer.rms_l_db, self.analyzer.peak_l_db,
             self.analyzer.hold_l_db, self.analyzer.clip_l_frames),
            ("R", x_r, self.analyzer.rms_r_db, self.analyzer.peak_r_db,
             self.analyzer.hold_r_db, self.analyzer.clip_r_frames),
        )
        for lbl, bx, r_db, p_db, h_db, clip_f in channels:
            # Clip LED above bar
            clip_col = RED if clip_f > 0 else (40, 28, 34)
            self.pg.draw.rect(self.screen, clip_col, (bx, top_y - 9, bar_w, 6), border_radius=2)

            # Bar background
            self.pg.draw.rect(self.screen, (15, 17, 25), (bx, top_y, bar_w, bar_h), border_radius=3)

            # Peak (translucent tint) + RMS (solid color zones)
            p_h = int(round(_db_to_norm(p_db) * bar_h))
            if p_h > 0:
                self.pg.draw.rect(self.screen, (52, 86, 110), (bx, bot_y - p_h, bar_w, p_h))

            r_h = int(round(_db_to_norm(r_db) * bar_h))
            if r_h > 0:
                # Segmented green / amber / red zones
                for seg_lo, seg_hi, scol in (
                    (0.0, 0.72, GREEN),
                    (0.72, 0.90, AMBER),
                    (0.90, 1.0, RED),
                ):
                    lo_px = int(round(seg_lo * bar_h))
                    hi_px = min(r_h, int(round(seg_hi * bar_h)))
                    if hi_px > lo_px:
                        self.pg.draw.rect(
                            self.screen,
                            scol,
                            (bx + 2, bot_y - hi_px, bar_w - 4, hi_px - lo_px),
                        )

            # Peak-hold tick
            if h_db > DB_FLOOR + 0.5:
                hy = bot_y - int(round(_db_to_norm(h_db) * bar_h))
                self.pg.draw.rect(self.screen, FG, (bx, hy, bar_w, 2))

            self.screen.blit(self.font_xs.render(lbl, True, FG), (bx + bar_w // 2 - 3, bot_y + 3))

        # Numeric Peak / RMS readout at bottom
        pk_max = max(self.analyzer.hold_l_db, self.analyzer.hold_r_db)
        rms_avg = 0.5 * (self.analyzer.rms_l_db + self.analyzer.rms_r_db)
        pk_str = f"PK {pk_max:5.1f}" if pk_max > -59.5 else "PK  -inf"
        rms_str = f"RMS {rms_avg:5.1f}" if rms_avg > -59.5 else "RMS -inf"
        self.screen.blit(self.font_xs.render(pk_str, True, AMBER), (box.x + 10, box.bottom - 20))
        rs = self.font_xs.render(rms_str, True, DIM)
        self.screen.blit(rs, (box.right - 10 - rs.get_width(), box.bottom - 20))

    def _render_timeline_and_footer(  # pylint: disable=too-many-locals
        self,
        sample: int,
        sec_idx: int,
    ) -> None:
        foot = self.layout.footer_band
        self._draw_panel_box(foot)

        amap = self.assets.amap
        sections = amap["sections"]
        total_dur = max(0.001, float(amap["duration_seconds"]))
        pills = self.layout.section_pills
        tl = self.layout.timeline

        # 1. Clickable section header pills aligned above timeline
        self._section_pill_rects.clear()
        for idx, sec in enumerate(sections):
            x0 = pills.x + int(pills.width * (float(sec["start_sec"]) / total_dur))
            x1 = pills.x + int(pills.width * (float(sec["end_sec"]) / total_dur))
            pw = max(14, x1 - x0 - 2)
            pr = self.pg.Rect(x0, pills.y, pw, pills.height)
            self._section_pill_rects.append((pr, idx))

            is_cur = idx == sec_idx
            fill = _scale_color(ACCENT, 0.28) if is_cur else SECTION_SHADES[idx % 2]
            bcol = ACCENT if is_cur else BORDER
            self.pg.draw.rect(self.screen, fill, pr, border_radius=4)
            self.pg.draw.rect(self.screen, bcol, pr, 1, border_radius=4)

            lbl = _truncate_text(self.font_xs, f"{idx + 1}. {sec['name']}", pw - 8)
            if lbl:
                self.screen.blit(
                    self.font_xs.render(lbl, True, FG if is_cur else DIM),
                    (pr.x + 4, pr.y + 5),
                )

        # 2. Cached waveform timeline surface
        if self._timeline_surface is not None:
            self.screen.blit(self._timeline_surface, tl.topleft)

        # 3. Section loop overlay highlight
        if self.deck.loop_enabled and self.deck.total > 0:
            lx0 = tl.x + int(tl.width * (self.deck.loop_start / float(self.deck.total)))
            lx1 = tl.x + int(tl.width * (self.deck.loop_end / float(self.deck.total)))
            lw = max(3, lx1 - lx0)
            loop_overlay = self.pg.Surface((lw, tl.height), self.pg.SRCALPHA)  # pylint: disable=no-member
            loop_overlay.fill((255, 196, 68, 42))
            self.screen.blit(loop_overlay, (lx0, tl.y))
            self.pg.draw.rect(self.screen, AMBER, (lx0, tl.y, lw, tl.height), 2)

        # 4. Playhead progress bar + vertical cursor
        frac = min(1.0, sample / float(max(1, self.deck.total)))
        px = tl.x + int(round(tl.width * frac))
        self.pg.draw.rect(self.screen, ACCENT, (tl.x, tl.bottom - 4, max(0, px - tl.x), 4))
        self.pg.draw.line(self.screen, FG, (px, tl.y - 3), (px, tl.bottom + 3), 2)

        # 5. Single-line compact shortcut footer
        sb = self.layout.shortcuts_bar
        shortcuts = (
            "SPACE Play/Pause  |  ←/→ ±4  |  ↑/↓ ±16  |  1-9 Section  |  L Loop Section  |  "
            "[/] Switch Track  |  Shift/Ctrl+1-9 Mute/Solo  |  R Re-render  |  Q Quit"
        )
        s_fit = _truncate_text(self.font_xs, shortcuts, sb.width)
        self.screen.blit(self.font_xs.render(s_fit, True, DIM), (sb.x, sb.y + 4))

    # ------------------------------------------------------------------
    # Main Loop
    # ------------------------------------------------------------------

    def render_frame(self) -> None:
        """Render a single complete frame of the Studio Playback Deck."""
        if self.deck.update_playback():
            self.status = "Finished"

        sample = self.deck.current_sample()
        frame_idx = self.deck.current_frame_index()
        frame_info = self.assets.amap["bars"][frame_idx]
        sec_idx = self._current_section_index(sample / float(self.sr))

        self.screen.fill(BG)
        self._render_header(sample, frame_idx, frame_info, sec_idx)
        self._render_layer_matrix(sample, frame_info)
        self._render_arrangement_roll(sample, frame_idx, frame_info)
        self._render_fx_strip(sample, sec_idx)
        self._render_spectrum(sample)
        self._render_oscilloscope(sample)
        self._render_goniometer(sample)
        self._render_master_meters()
        self._render_timeline_and_footer(sample, sec_idx)

    def run(self) -> int:
        """Run the interactive 60 FPS event & render loop until quit."""
        while self.running:
            for event in self.pg.event.get():
                self._handle_event(event)
            self.render_frame()
            self.pg.display.flip()
            self.clock.tick(TARGET_FPS)
        self.pg.quit()  # pylint: disable=no-member
        return 0


def run_player(track_name: str = "bird_bath") -> int:
    """Launch the resizable Studio Playback Deck for track_name. Returns an exit code."""
    import pygame  # pylint: disable=import-outside-toplevel

    audio_path = track_master_ogg(track_name)
    map_path = track_map_path(track_name)
    if not audio_path.exists() or not map_path.exists():
        print(
            f"Missing {audio_path} or {map_path}; "
            f"run with: python3 main.py --track {track_name} --render"
        )
        return 1

    app = StudioDeckApp(pygame, track_name=track_name)
    return app.run()


if __name__ == "__main__":
    arg_track = sys.argv[1] if len(sys.argv) > 1 else "bird_bath"
    sys.exit(run_player(arg_track))
