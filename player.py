# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright 2026 Dustin Massop
"""Resizable Studio Playback Deck: live layer matrix, DAW roll, analyzers & stem mixer."""
# pylint: disable=too-many-lines

from __future__ import annotations

from bisect import bisect_right
from concurrent.futures import ThreadPoolExecutor
import copy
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
    # Trackside Farewell (108 BPM Jazz-Fusion / Blues; shares sub_bass & mid_bass)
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
    # Thunder Surge suite (144 BPM D Phrygian Agro Phonk; shares perc_industrial/sub_bass/cowbell)
    "drums_agro": (255, 68, 78),
    "reese_mid": (172, 74, 255),
    "dark_choir_synth": (96, 182, 255),
    # Pacific Meadow (112 BPM F Lydian/Dorian electronica; shares drums_groove & sub_bass)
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
    # Smelting Atrium (124 BPM Pure D Phrygian Industrial)
    "drums_ind": (246, 98, 76),
    "bass_synth": (74, 128, 255),
    "clarinet_lead": (78, 226, 206),
    "guitar_interlude": (244, 188, 92),
    "harp_plucks": (146, 222, 255),
    "atrium_pads": (98, 118, 232),
    "fx_cuts": (182, 148, 228),
    # Serra Breaker (136 BPM Brazilian Phonk x Big-Beat; shares drums, sub_bass,
    # neuro_bass, vocal_chops above)
    "c7_piano": (248, 224, 118),
    "horn_open": (255, 164, 72),
    "horn_stopped": (236, 94, 152),
    "fx_risers": (106, 202, 246),
    # Hornstrandir Drift (140 BPM Arctic Future Bass; shares drums, sub_bass, lead above)
    "supersaws": (122, 198, 255),
    "plucks": (250, 228, 124),
    "ambience": (166, 186, 214),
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

# Analyzer & roll defaults
FFT_SIZE = 2048
FFT_BANDS = 48
FFT_FMIN = 20.0
FFT_FMAX = 18000.0
DB_FLOOR = -48.0
STEM_ENV_RATE_HZ = 60.0
BAR_ENV_POINTS = 8
ROLL_ZOOM_LEVELS = (8.0, 16.0, 32.0)
ROLL_HALF_WINDOW = 16.0
MAX_VISIBLE_LAYERS = 8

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
    """Named pygame.Rect layout regions for the 5-zone studio telemetry deck."""

    window: Any
    header: Any
    middle: Any
    layer_matrix: Any
    matrix_lanes: Any
    matrix_footer: Any
    arrangement_roll: Any
    tempo_lane: Any
    harmony_lane: Any
    event_lane: Any
    roll_lanes: Any
    fx_strip: Any
    macro_drawer: Any
    drawer_open: bool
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
        count = max(1, min(MAX_VISIBLE_LAYERS, n_tracks))
        avail = max(count * 16, self.matrix_lanes.height)
        row_step = max(16, avail // count)
        gap = 4 if row_step >= 30 else 2
        row_h = max(14, row_step - gap)
        return self.matrix_lanes.y, row_step, row_h


def compute_layout(  # pylint: disable=too-many-locals,too-many-statements
    width: int,
    height: int,
    drawer_open: bool = True,
) -> DeckLayout:
    """Compute responsive named pygame.Rect panels for any window size >= 1024x640."""
    import pygame  # pylint: disable=import-outside-toplevel

    w = max(MIN_WIDTH, int(width))
    h = max(MIN_HEIGHT, int(height))

    pad = 12 if h >= 760 else 10
    gap = 7 if h >= 760 else 6
    inner_w = w - 2 * pad

    header_h = 74 if h >= 760 else 68
    footer_h = 98 if h >= 760 else 92
    analyzer_h = min(196, max(144, int(round(h * 0.22))))
    drawer_h = (76 if h >= 760 else 64) if drawer_open else 0
    n_gaps = 4 if drawer_open else 3
    mid_h = max(190, h - 2 * pad - header_h - drawer_h - analyzer_h - footer_h - n_gaps * gap)

    y_header = pad
    y_mid = y_header + header_h + gap
    if drawer_open:
        y_drawer = y_mid + mid_h + gap
        y_an = y_drawer + drawer_h + gap
    else:
        y_drawer = y_mid + mid_h
        y_an = y_mid + mid_h + gap
    y_foot = y_an + analyzer_h + gap

    # Zone 2 split: ~35% Layer Matrix (left), ~65% Arrangement Roll + Automation Lanes (right)
    left_w = int(round((inner_w - gap) * 0.35))
    right_w = inner_w - gap - left_w
    right_x = pad + left_w + gap

    # Top automation lanes aligned horizontally with the scrolling roll
    ruler_h = 18
    tempo_h = 16 if h >= 760 else 14
    harm_h = 18 if h >= 760 else 15
    ev_h = 24 if h >= 760 else 20
    top_stack_h = ruler_h + tempo_h + harm_h + ev_h + 6
    mat_foot_h = 22 if h >= 760 else 18
    lanes_h = max(112, mid_h - top_stack_h - mat_foot_h - 6)

    matrix_rect = pygame.Rect(pad, y_mid, left_w, mid_h)
    matrix_lanes = pygame.Rect(pad + 6, y_mid + top_stack_h, left_w - 12, lanes_h)
    matrix_footer = pygame.Rect(
        pad + 6,
        matrix_lanes.bottom + 4,
        left_w - 12,
        max(16, matrix_rect.bottom - matrix_lanes.bottom - 8),
    )

    roll_rect = pygame.Rect(right_x, y_mid, right_w, mid_h)
    lane_x = right_x + 4
    lane_w = right_w - 8
    y_tempo = y_mid + ruler_h + 1
    tempo_rect = pygame.Rect(lane_x, y_tempo, lane_w, tempo_h)
    harmony_rect = pygame.Rect(lane_x, tempo_rect.bottom + 2, lane_w, harm_h)
    event_rect = pygame.Rect(lane_x, harmony_rect.bottom + 2, lane_w, ev_h)
    roll_lanes = pygame.Rect(lane_x, y_mid + top_stack_h, lane_w, lanes_h)
    # Keep fx_strip rect pointing at the bottom strip of the roll box
    fx_h_bot = max(16, roll_rect.bottom - roll_lanes.bottom - 8)
    fx_rect = pygame.Rect(lane_x, roll_lanes.bottom + 4, lane_w, fx_h_bot)

    # Zone 3: Collapsible Live Telemetry & Macro Drawer
    drawer_rect = pygame.Rect(pad, y_drawer, inner_w, drawer_h)

    # Zone 4: Signal analyzer strip (4 sub-panels)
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

    # Zone 5: Footer band: section pills + full-song waveform timeline + shortcut bar
    foot_rect = pygame.Rect(pad, y_foot, inner_w, footer_h)
    pills_h = 22
    short_h = 18
    tl_h = max(40, footer_h - pills_h - short_h - 10)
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
        tempo_lane=tempo_rect,
        harmony_lane=harmony_rect,
        event_lane=event_rect,
        roll_lanes=roll_lanes,
        fx_strip=fx_rect,
        macro_drawer=drawer_rect,
        drawer_open=bool(drawer_open),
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


def compute_bar_envelopes(  # pylint: disable=too-many-locals
    stem_envelopes: dict[str, np.ndarray],
    bars: list[dict],
    sample_rate: int = SAMPLE_RATE,
    rate_hz: float = STEM_ENV_RATE_HZ,
    points_per_bar: int = BAR_ENV_POINTS,
) -> dict[str, np.ndarray]:
    """Precompute per-bar downsampled stem envelopes (n_bars, points_per_bar) in [0, 1]."""
    n_bars = len(bars)
    pts = max(2, int(points_per_bar))
    if not stem_envelopes or n_bars == 0:
        return {}

    sr_f = float(max(1, sample_rate))
    rate_f = float(max(1.0, rate_hz))
    bar_bounds: list[tuple[int, int]] = []
    for entry in bars:
        s0 = int(entry.get("start_sample", round(float(entry.get("start_sec", 0.0)) * sr_f)))
        s1 = int(entry.get("end_sample", round(float(entry.get("end_sec", 0.0)) * sr_f)))
        if s1 <= s0:
            s1 = s0 + int(sr_f)
        bar_bounds.append((s0, s1))

    out: dict[str, np.ndarray] = {}
    for name, env in stem_envelopes.items():
        grid = np.zeros((n_bars, pts), dtype=np.float32)
        env_len = int(env.size)
        if env_len == 0:
            out[name] = grid
            continue
        for b_idx, (s0, s1) in enumerate(bar_bounds):
            i0 = max(0, min(env_len - 1, int(round((s0 / sr_f) * rate_f))))
            i1 = max(i0 + 1, min(env_len, int(round((s1 / sr_f) * rate_f))))
            seg = env[i0:i1]
            if seg.size == 0:
                continue
            if seg.size >= pts:
                edges = np.linspace(0, seg.size, pts + 1).astype(np.int64)
                for p in range(pts):
                    a, b = int(edges[p]), max(int(edges[p]) + 1, int(edges[p + 1]))
                    grid[b_idx, p] = float(np.max(seg[a:b]))
            else:
                src_x = np.linspace(0.0, 1.0, seg.size)
                dst_x = np.linspace(0.0, 1.0, pts)
                grid[b_idx] = np.interp(dst_x, src_x, seg).astype(np.float32)
        out[name] = grid
    return out


# ---------------------------------------------------------------------------
# Arrangement Metadata Normalization & Timeline Event Helpers
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TimelineEvent:  # pylint: disable=too-many-instance-attributes
    """Normalized knob automation, cutout, turnaround, or flanger macro marker."""

    kind: str  # "automation", "cutout", "turnaround", "macro"
    label: str
    detail: str
    start_bar: float
    end_bar: float
    start_sec: float
    end_sec: float
    color: tuple[int, int, int]


def _find_section_for_bar(sections: list[dict], bar_num: int) -> dict | None:
    for sec in sections:
        sb = int(sec.get("start_bar", 1))
        eb = int(sec.get("end_bar", sb))
        if sb <= bar_num <= eb:
            return sec
    return sections[-1] if sections else None


def normalize_arrangement_map(data: dict) -> dict:  # pylint: disable=too-many-locals,too-many-branches,too-many-statements
    """Normalize arrangement_map.json across all track schema generations without mutating input."""
    amap = copy.deepcopy(data) if isinstance(data, dict) else {}
    sr = int(amap.get("sample_rate", SAMPLE_RATE))
    amap["sample_rate"] = sr
    bpb = max(1, int(amap.get("beats_per_bar", 4)))
    amap["beats_per_bar"] = bpb

    tracks = list(amap.get("tracks") or amap.get("track_order") or [])
    amap["tracks"] = tracks

    sections = list(amap.get("sections", []))
    raw_bars = list(amap.get("bars") or [])

    total_samples = int(amap.get("total_samples") or 0)
    dur_sec = float(amap.get("duration_seconds") or 0.0)
    if dur_sec <= 0.0 < total_samples:
        dur_sec = total_samples / float(sr)
    elif dur_sec <= 0.0 and sections:
        dur_sec = max(float(s.get("end_sec", 0.0)) for s in sections)
    if dur_sec <= 0.0:
        dur_sec = 1.0
    if total_samples <= 0:
        total_samples = int(round(dur_sec * sr))

    amap["duration_seconds"] = dur_sec
    amap["total_samples"] = total_samples
    if not amap.get("duration_formatted"):
        amap["duration_formatted"] = format_timestamp(dur_sec)

    if not amap.get("unit_label"):
        amap["unit_label"] = "BAR"

    # Key / root_note / scale reconciliation
    if not amap.get("key"):
        root = str(amap.get("root_note", "")).strip()
        scale = str(amap.get("scale", "")).strip()
        amap["key"] = f"{root} {scale}".strip()
    elif not amap.get("root_note"):
        parts = str(amap["key"]).split(None, 1)
        amap["root_note"] = parts[0] if parts else ""
        if len(parts) > 1 and not amap.get("scale"):
            amap["scale"] = parts[1]

    if not amap.get("bpm_display"):
        bpm_val = amap.get("bpm")
        amap["bpm_display"] = f"{float(bpm_val):g} BPM" if bpm_val is not None else ""

    # Synthesize bars when absent (e.g. trackside_farewell)
    total_bars = int(amap.get("total_bars") or 0)
    if total_bars <= 0:
        if raw_bars:
            total_bars = len(raw_bars)
        elif sections:
            total_bars = max(int(s.get("end_bar", 1)) for s in sections)
        else:
            total_bars = 1
    amap["total_bars"] = total_bars

    spb_bar = int(amap.get("samples_per_bar") or max(1, total_samples // max(1, total_bars)))
    if not raw_bars:
        synthesized: list[dict] = []
        for idx in range(total_bars):
            bar_num = idx + 1
            s0 = min(total_samples, idx * spb_bar)
            s1 = min(total_samples, (idx + 1) * spb_bar if idx + 1 < total_bars else total_samples)
            if s1 <= s0:
                s1 = min(total_samples, s0 + spb_bar)
            sec = _find_section_for_bar(sections, bar_num)
            sec_name = sec.get("name", "Section") if sec else "Section"
            trk_map = {
                t: {
                    "active": True,
                    "clip": None,
                    "gain": 0.85,
                    "gain_start": 0.85,
                    "gain_end": 0.85,
                    "lp_cutoff_hz": None,
                }
                for t in tracks
            }
            synthesized.append(
                {
                    "bar": bar_num,
                    "section": sec_name,
                    "start_sample": s0,
                    "end_sample": s1,
                    "start_sec": round(s0 / float(sr), 4),
                    "end_sec": round(s1 / float(sr), 4),
                    "tracks": trk_map,
                }
            )
        raw_bars = synthesized

    # Normalize every bar entry (e.g. voronoi_prism active_tracks & missing start_sample)
    norm_bars: list[dict] = []
    for idx, bar_raw in enumerate(raw_bars):
        b = dict(bar_raw)
        bar_num = int(b.get("bar", idx + 1))
        b["bar"] = bar_num

        if "start_sample" not in b or b["start_sample"] is None:
            if "start_sec" in b and b["start_sec"] is not None:
                b["start_sample"] = int(round(float(b["start_sec"]) * sr))
            else:
                b["start_sample"] = min(total_samples, idx * spb_bar)
        else:
            b["start_sample"] = int(b["start_sample"])

        if "end_sample" not in b or b["end_sample"] is None:
            if "end_sec" in b and b["end_sec"] is not None:
                b["end_sample"] = int(round(float(b["end_sec"]) * sr))
            elif idx + 1 < len(raw_bars) and "start_sample" in raw_bars[idx + 1]:
                b["end_sample"] = int(raw_bars[idx + 1]["start_sample"])
            else:
                b["end_sample"] = min(total_samples, b["start_sample"] + spb_bar)
        else:
            b["end_sample"] = int(b["end_sample"])

        if "start_sec" not in b or b["start_sec"] is None:
            b["start_sec"] = b["start_sample"] / float(sr)
        if "end_sec" not in b or b["end_sec"] is None:
            b["end_sec"] = b["end_sample"] / float(sr)

        if not b.get("section"):
            sec = _find_section_for_bar(sections, bar_num)
            b["section"] = sec.get("name", "Section") if sec else "Section"

        # Synthesize per-layer dict if missing (voronoi_prism uses active_tracks list)
        trk_dict = b.get("tracks")
        if not isinstance(trk_dict, dict):
            active_set = set(b.get("active_tracks") or [])
            trk_dict = {
                t: {
                    "active": t in active_set,
                    "clip": None,
                    "gain": 0.85 if t in active_set else 0.0,
                    "gain_start": 0.85 if t in active_set else 0.0,
                    "gain_end": 0.85 if t in active_set else 0.0,
                    "lp_cutoff_hz": None,
                }
                for t in tracks
            }
        else:
            fixed_trks: dict[str, dict] = {}
            for t in tracks:
                tv = trk_dict.get(t)
                if isinstance(tv, dict):
                    entry = dict(tv)
                    entry.setdefault("active", False)
                    entry.setdefault("gain", 0.85 if entry["active"] else 0.0)
                    entry.setdefault("gain_start", entry["gain"])
                    entry.setdefault("gain_end", entry["gain"])
                    entry.setdefault("clip", None)
                    entry.setdefault("lp_cutoff_hz", None)
                    fixed_trks[t] = entry
                else:
                    fixed_trks[t] = {
                        "active": False,
                        "clip": None,
                        "gain": 0.0,
                        "gain_start": 0.0,
                        "gain_end": 0.0,
                        "lp_cutoff_hz": None,
                    }
            trk_dict = fixed_trks
        b["tracks"] = trk_dict
        norm_bars.append(b)

    amap["bars"] = norm_bars
    amap["total_bars"] = max(total_bars, len(norm_bars))

    # Ensure sections have start_sec / end_sec
    if not sections:
        sections = [
            {
                "name": str(amap.get("title", "Track")),
                "start_bar": 1,
                "end_bar": len(norm_bars),
                "start_sec": 0.0,
                "end_sec": dur_sec,
            }
        ]
    else:
        norm_secs: list[dict] = []
        for s in sections:
            sc = dict(s)
            sb = int(sc.get("start_bar", 1))
            eb = int(sc.get("end_bar", sb))
            if "start_sec" not in sc and norm_bars:
                i0 = max(0, min(len(norm_bars) - 1, sb - 1))
                sc["start_sec"] = float(norm_bars[i0]["start_sec"])
            if "end_sec" not in sc and norm_bars:
                i1 = max(0, min(len(norm_bars) - 1, eb - 1))
                sc["end_sec"] = float(norm_bars[i1]["end_sec"])
            norm_secs.append(sc)
        sections = norm_secs
    amap["sections"] = sections

    # Normalize event lists (label/name, bar/start_bar, label/kind)
    norm_autos: list[dict] = []
    for auto in amap.get("knob_automations", []):
        a = dict(auto)
        if not a.get("name"):
            a["name"] = str(a.get("label") or a.get("param") or "Automation")
        if not a.get("range") and not a.get("curve") and ("from_val" in a or "to_val" in a):
            a["range"] = f"{a.get('from_val', '')} -> {a.get('to_val', '')}".strip()
        norm_autos.append(a)
    if norm_autos:
        amap["knob_automations"] = norm_autos

    norm_cuts: list[dict] = []
    for cut in amap.get("cutouts", []):
        c = dict(cut)
        if "start_bar" not in c and "bar" in c:
            c["start_bar"] = int(c["bar"])
        if "end_bar" not in c:
            c["end_bar"] = int(c.get("start_bar", 1))
        if not c.get("kind"):
            c["kind"] = str(c.get("label") or "cutout")
        norm_cuts.append(c)
    if norm_cuts:
        amap["cutouts"] = norm_cuts

    norm_turns: list[dict] = []
    for turn in amap.get("turnarounds", []):
        t_ev = dict(turn)
        if not t_ev.get("kind"):
            t_ev["kind"] = str(t_ev.get("label") or "fill")
        norm_turns.append(t_ev)
    if norm_turns:
        amap["turnarounds"] = norm_turns

    return amap


def _bar_bounds_to_sec(amap: dict, start_bar: int, end_bar: int) -> tuple[float, float]:
    """Map 1-based inclusive [start_bar, end_bar] to (start_sec, end_sec)."""
    bars = amap.get("bars", [])
    if not bars:
        return 0.0, 0.0
    i0 = max(0, min(len(bars) - 1, start_bar - 1))
    i1 = max(0, min(len(bars) - 1, end_bar - 1))
    return float(bars[i0].get("start_sec", 0.0)), float(bars[i1].get("end_sec", 0.0))


def _sec_to_bar_float(amap: dict, sec: float) -> float:
    """Exact 1-based continuous bar/frame index from timestamp in seconds (multi-tempo safe)."""
    bars = amap.get("bars", [])
    if not bars:
        return 1.0
    starts = [float(b.get("start_sec", 0.0)) for b in bars]
    idx = bisect_right(starts, sec) - 1
    idx = max(0, min(len(bars) - 1, idx))
    s0 = float(bars[idx].get("start_sec", 0.0))
    s1 = float(bars[idx].get("end_sec", s0 + 1.0))
    frac = max(0.0, min(1.0, (sec - s0) / max(1e-6, s1 - s0)))
    return 1.0 + idx + frac


def compute_beat_phase(
    amap: dict,
    sample: int,
    frame_info: dict,
    sample_rate: int = SAMPLE_RATE,
) -> tuple[int, int, float]:
    """Return (beat_0_to_bpb-1, step16_0_to_4*bpb-1, bar_progress_0_to_1) multi-tempo safely."""
    bpb = max(1, int(amap.get("beats_per_bar", 4)))
    s0 = int(frame_info.get("start_sample", 0))
    s1 = int(frame_info.get("end_sample", 0))
    bar_len = (s1 - s0) if s1 > s0 else int(amap.get("samples_per_bar") or sample_rate)
    bar_len = max(1, bar_len)
    bar_frac = max(0.0, min(0.9999, (sample - s0) / float(bar_len)))

    # Continuous-tempo cycle mode (e.g., bird_bath where bars are 1-second frames)
    if amap.get("unit_label") == "CYCLE":
        live_bpm = float(frame_info.get("bpm", 100.0))
        beat_f = (sample / float(max(1, sample_rate))) * (live_bpm / 60.0)
        return int(beat_f) % 4, int(beat_f * 4.0) % 16, bar_frac

    # Derive exact per-bar samples-per-beat so multi-tempo tracks & ramps never desync
    if s1 > s0:
        spb = bar_len / float(bpb)
    else:
        raw_spb = amap.get("samples_per_beat")
        spb = float(raw_spb) if raw_spb and float(raw_spb) > 0 else bar_len / float(bpb)

    beat_f = max(0.0, (sample - s0) / max(1.0, spb))
    beat_idx = min(bpb - 1, int(beat_f))
    step16 = min(bpb * 4 - 1, int(beat_f * 4.0))
    return beat_idx, step16, bar_frac


def extract_timeline_events(amap: dict) -> list[TimelineEvent]:  # pylint: disable=too-many-locals
    """Normalize knob_automations, cutouts, turnarounds, and flanger_macros across all schemas."""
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
        label = str(auto.get("name") or auto.get("label") or auto.get("param") or "Automation")
        detail = auto.get("range") or auto.get("curve") or auto.get("target", "")
        if not detail and ("from_val" in auto or "to_val" in auto):
            detail = f"{auto.get('from_val', '')}->{auto.get('to_val', '')}"
        events.append(
            TimelineEvent(
                kind="automation",
                label=label,
                detail=str(detail),
                start_bar=float(sb),
                end_bar=float(eb),
                start_sec=s0,
                end_sec=s1,
                color=CYAN,
            )
        )

    for cut in amap.get("cutouts", []):
        sb = int(cut.get("start_bar", cut.get("bar", 1)))
        eb = int(cut.get("end_bar", sb))
        s0, s1 = _bar_bounds_to_sec(amap, sb, eb)
        if "start_sec" in cut and "end_sec" in cut:
            s0, s1 = float(cut["start_sec"]), float(cut["end_sec"])
        kind = str(cut.get("kind") or cut.get("label") or "cutout")
        lbl = str(cut.get("label") or f"CUTOUT: {kind}")
        if (
            not lbl.upper().startswith("CUTOUT")
            and "cut" not in lbl.lower()
            and "drop" not in lbl.lower()
        ):
            lbl = f"CUTOUT: {lbl}"
        events.append(
            TimelineEvent(
                kind="cutout",
                label=lbl,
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
        kind = str(turn.get("kind") or turn.get("label") or "fill")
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

    for mac in amap.get("flanger_macros", []):
        sb = int(mac.get("start_bar", 1))
        eb = int(mac.get("end_bar", sb))
        s0 = float(mac.get("start_sec", _bar_bounds_to_sec(amap, sb, eb)[0]))
        s1 = float(mac.get("end_sec", _bar_bounds_to_sec(amap, sb, eb)[1]))
        lbl = str(mac.get("label") or mac.get("param") or "Flanger Macro")
        dr = mac.get("drive_range")
        detail = f"Drive {dr[0]:.2f}->{dr[1]:.2f}" if isinstance(dr, list) and len(dr) >= 2 else ""
        events.append(
            TimelineEvent(
                kind="macro",
                label=lbl,
                detail=detail,
                start_bar=float(sb),
                end_bar=float(eb),
                start_sec=s0,
                end_sec=s1,
                color=GREEN,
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
    """Loaded audio, normalized arrangement metadata, stems, envelopes, and timeline events."""

    track_name: str
    amap: dict
    audio: np.ndarray
    starts: list[int]
    sample_rate: int
    stems: dict[str, np.ndarray] = field(default_factory=dict)
    stem_envelopes: dict[str, np.ndarray] = field(default_factory=dict)
    bar_envelopes: dict[str, np.ndarray] = field(default_factory=dict)
    events: list[TimelineEvent] = field(default_factory=list)
    note_events_by_bar: dict[int, list[dict]] = field(default_factory=dict)
    has_any_lpf: bool = False
    drum_layers: tuple[str, ...] = ()


def _detect_drum_layers(tracks: list[str]) -> tuple[str, ...]:
    """Identify primary kick/drum stem layers for sidechain-duck pulse estimation."""
    keywords = ("drum", "kick", "timpani", "perc")
    found = [t for t in tracks if any(k in t.lower() for k in keywords)]
    if not found and tracks:
        return (tracks[0],)
    return tuple(found[:2])


def _index_note_events(amap: dict) -> dict[int, list[dict]]:
    """Group optional arrangement_map['note_events'] by 1-based bar index for roll rendering."""
    grouped: dict[int, list[dict]] = {}
    for ev in amap.get("note_events", []):
        bar_num = int(ev.get("bar", 0))
        if bar_num > 0:
            grouped.setdefault(bar_num, []).append(ev)
    return grouped


def _track_has_any_lpf(amap: dict) -> bool:
    """True if any bar/layer entry defines a numeric lp_cutoff_hz."""
    for bar_entry in amap.get("bars", []):
        for tv in bar_entry.get("tracks", {}).values():
            if tv.get("lp_cutoff_hz") is not None:
                return True
    return False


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
    """Load normalized arrangement_map.json, master.ogg, and frame start offsets for track_name."""
    map_path = track_map_path(track_name)
    audio_path = track_master_ogg(track_name)
    with map_path.open(encoding="utf-8") as fh:
        raw_amap = json.load(fh)
    amap = normalize_arrangement_map(raw_amap)
    sr = int(amap.get("sample_rate", SAMPLE_RATE))
    audio = load_audio(audio_path, sample_rate=sr)
    starts = [int(entry["start_sample"]) for entry in amap["bars"]]
    return amap, audio, starts


def load_studio_assets(track_name: str, load_stems: bool = True) -> TrackAssets:
    """Load master audio, normalized map, optional per-layer stems, envelopes & events."""
    amap, audio, starts = _load_track_assets(track_name)
    sr = int(amap.get("sample_rate", SAMPLE_RATE))
    stems: dict[str, np.ndarray] = {}
    stem_envs: dict[str, np.ndarray] = {}
    bar_envs: dict[str, np.ndarray] = {}
    if load_stems:
        stems = _load_stems_parallel(track_name, list(amap.get("tracks", [])), sr)
        if stems:
            stem_envs = compute_stem_envelopes(stems, sample_rate=sr, rate_hz=STEM_ENV_RATE_HZ)
            bar_envs = compute_bar_envelopes(
                stem_envs,
                amap.get("bars", []),
                sample_rate=sr,
                rate_hz=STEM_ENV_RATE_HZ,
                points_per_bar=BAR_ENV_POINTS,
            )
    events = extract_timeline_events(amap)
    return TrackAssets(
        track_name=track_name,
        amap=amap,
        audio=audio,
        starts=starts,
        sample_rate=sr,
        stems=stems,
        stem_envelopes=stem_envs,
        bar_envelopes=bar_envs,
        events=events,
        note_events_by_bar=_index_note_events(amap),
        has_any_lpf=_track_has_any_lpf(amap),
        drum_layers=_detect_drum_layers(list(amap.get("tracks", []))),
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


def _wrap_text(font, text: str, max_px: int, max_lines: int = 3) -> list[str]:
    """Word-wrap text into up to max_lines lines fitting within max_px."""
    if max_px <= 16 or not text:
        return []
    words = text.split()
    lines: list[str] = []
    cur = ""
    for word in words:
        cand = f"{cur} {word}".strip() if cur else word
        if font.size(cand)[0] <= max_px:
            cur = cand
        else:
            if cur:
                lines.append(cur)
                if len(lines) >= max_lines:
                    lines[-1] = _truncate_text(font, lines[-1] + " " + word, max_px)
                    return lines
                cur = word
            else:
                lines.append(_truncate_text(font, word, max_px))
                if len(lines) >= max_lines:
                    return lines
                cur = ""
    if cur and len(lines) < max_lines:
        lines.append(_truncate_text(font, cur, max_px))
    return lines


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
        self.drawer_open = True
        self.roll_zoom_idx = 1  # ±16 bars default
        self.layer_scroll_offset = 0
        self.layout = compute_layout(win_w, win_h, drawer_open=self.drawer_open)
        self.clock = self.pg.time.Clock()

        self.font_xl = self.pg.font.SysFont("monospace", 28, bold=True)
        self.font_lg = self.pg.font.SysFont("monospace", 18, bold=True)
        self.font_md = self.pg.font.SysFont("monospace", 14, bold=True)
        self.font_sm = self.pg.font.SysFont("monospace", 12)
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
        self.scrubbing_roll = False
        self._dragging_loop_handle: str | None = None
        self.running = True

        # Interactive hitboxes refreshed during rendering
        self._mute_rects: dict[str, Any] = {}
        self._solo_rects: dict[str, Any] = {}
        self._section_pill_rects: list[tuple[Any, int]] = []
        self._loop_handle_a_rect: Any = None
        self._loop_handle_b_rect: Any = None
        self._sc_duck_pulse: dict[str, float] = {}

        # Cached waveform/timeline background surface
        self._timeline_surface: Any = None
        self._update_caption()
        self._rebuild_timeline_cache()

    @property
    def roll_half_window(self) -> float:
        """Current arrangement roll half-window in bars (±8, ±16, or ±32)."""
        return float(ROLL_ZOOM_LEVELS[self.roll_zoom_idx])

    def _update_caption(self) -> None:
        title = self.assets.amap.get("title", self.track_name)
        self.pg.display.set_caption(f"Studio Playback Deck — {title}")

    def _rebuild_timeline_cache(self) -> None:  # pylint: disable=too-many-locals,too-many-statements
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

        # 1b. Tempo bridge bands & bass dropout shading on timeline
        for bridge in amap.get("tempo_bridges", []):
            f0 = max(0.0, min(1.0, float(bridge.get("start_sec", 0.0)) / total_dur))
            f1 = max(0.0, min(1.0, float(bridge.get("end_sec", 0.0)) / total_dur))
            bx0, bx1 = int(tl.width * f0), int(tl.width * f1)
            bw = max(3, bx1 - bx0)
            self.pg.draw.rect(surf, (44, 54, 48), (bx0, 0, bw, tl.height))
            self.pg.draw.rect(surf, AMBER, (bx0, 0, bw, 2))

        for drop in amap.get("bass_dropouts", []):
            d_sb = int(drop.get("start_bar", 1))
            d_eb = int(drop.get("end_bar", d_sb))
            ds0, ds1 = _bar_bounds_to_sec(amap, d_sb, d_eb)
            dx0 = int(tl.width * max(0.0, min(1.0, ds0 / total_dur)))
            dx1 = int(tl.width * max(0.0, min(1.0, ds1 / total_dur)))
            dw = max(3, dx1 - dx0)
            self.pg.draw.rect(surf, (42, 24, 34), (dx0, 0, dw, tl.height))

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

        # 3. Event ticks (automations/macros top strip, cutouts/turnarounds bottom ticks)
        for ev in self.assets.events:
            x0 = int(tl.width * max(0.0, min(1.0, ev.start_sec / total_dur)))
            x1 = int(tl.width * max(0.0, min(1.0, ev.end_sec / total_dur)))
            span = max(3, x1 - x0)
            if ev.kind == "automation":
                self.pg.draw.rect(surf, CYAN, (x0, 2, span, 3))
            elif ev.kind == "macro":
                self.pg.draw.rect(surf, GREEN, (x0, 5, span, 2))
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
        self.layer_scroll_offset = 0
        self._sc_duck_pulse.clear()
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

    def _scrub_roll_to_mouse(self, mouse_x: int) -> None:  # pylint: disable=too-many-locals
        lanes = self.layout.roll_lanes
        bars = self.assets.amap["bars"]
        if not bars or lanes.width <= 0:
            return
        cur_sample = self.deck.current_sample()
        frame_idx = self.deck.current_frame_index()
        frame_info = bars[frame_idx]
        _, _, bar_frac = self._compute_beat_phase(cur_sample, frame_info)
        center_bar_f = float(frame_idx) + bar_frac
        px_per_bar = lanes.width / (2.0 * self.roll_half_window)
        center_x = lanes.x + lanes.width * 0.5
        target_bar_f = center_bar_f + (mouse_x - center_x) / max(1.0, px_per_bar)
        target_bar_f = max(0.0, min(float(len(bars)) - 0.001, target_bar_f))
        b_idx = int(math.floor(target_bar_f))
        b_frac = target_bar_f - b_idx
        b_info = bars[max(0, min(len(bars) - 1, b_idx))]
        s0 = int(b_info["start_sample"])
        s1 = int(b_info.get("end_sample", s0 + self.sr))
        target_sample = int(round(s0 + b_frac * max(1, s1 - s0)))
        self.deck.seek_sample(target_sample)

    def _update_loop_handle_drag(self, mouse_x: int) -> None:
        tl = self.layout.timeline
        frac = min(max((mouse_x - tl.x) / float(max(1, tl.width)), 0.0), 1.0)
        target = int(frac * max(1, self.deck.total))
        min_span = max(self.sr // 2, int(self.assets.amap.get("samples_per_bar") or self.sr))
        if self._dragging_loop_handle == "a":
            new_start = max(0, min(self.deck.loop_end - min_span, target))
            self.deck.set_loop_range(new_start, self.deck.loop_end, enabled=True)
            self.status = f"Loop A -> {format_timestamp(new_start / float(self.sr))}"
        elif self._dragging_loop_handle == "b":
            new_end = min(self.deck.total, max(self.deck.loop_start + min_span, target))
            self.deck.set_loop_range(self.deck.loop_start, new_end, enabled=True)
            self.status = f"Loop B -> {format_timestamp(new_end / float(self.sr))}"

    def _set_loop_marker(self, which: str) -> None:
        cur = self.deck.current_sample()
        min_span = max(self.sr // 2, int(self.assets.amap.get("samples_per_bar") or self.sr))
        if which == "a":
            if self.deck.loop_enabled and self.deck.loop_end > cur + min_span:
                end = self.deck.loop_end
            else:
                end = min(self.deck.total, cur + 4 * min_span)
            self.deck.set_loop_range(cur, max(cur + min_span, end), enabled=True)
            self.status = f"Loop A set @ {format_timestamp(cur / float(self.sr))}"
        else:
            if self.deck.loop_enabled and self.deck.loop_start + min_span < cur:
                start = self.deck.loop_start
            else:
                start = max(0, cur - 4 * min_span)
            self.deck.set_loop_range(start, max(start + min_span, cur), enabled=True)
            self.status = f"Loop B set @ {format_timestamp(cur / float(self.sr))}"

    def _toggle_macro_drawer(self) -> None:
        self.drawer_open = not self.drawer_open
        w, h = self.layout.window.size
        self.layout = compute_layout(w, h, drawer_open=self.drawer_open)
        self._rebuild_timeline_cache()
        self.status = f"Telemetry drawer {'ON' if self.drawer_open else 'OFF'}"

    def _adjust_roll_zoom(self, delta: int) -> None:
        nxt = max(0, min(len(ROLL_ZOOM_LEVELS) - 1, self.roll_zoom_idx + delta))
        if nxt != self.roll_zoom_idx:
            self.roll_zoom_idx = nxt
            self.status = f"Roll zoom: ±{int(self.roll_half_window)} bars"

    def _scroll_layers(self, delta: int) -> None:
        n_tracks = len(self.assets.amap.get("tracks", []))
        max_off = max(0, n_tracks - MAX_VISIBLE_LAYERS)
        self.layer_scroll_offset = max(0, min(max_off, self.layer_scroll_offset + delta))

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
        elif key == pg.K_t:  # pylint: disable=no-member
            self._toggle_macro_drawer()
        elif key == pg.K_a:  # pylint: disable=no-member
            self._set_loop_marker("a")
        elif key == pg.K_b:  # pylint: disable=no-member
            self._set_loop_marker("b")
        elif key in (pg.K_MINUS, pg.K_KP_MINUS):  # pylint: disable=no-member
            self._adjust_roll_zoom(1)
        elif key in (pg.K_EQUALS, pg.K_PLUS, pg.K_KP_PLUS):  # pylint: disable=no-member
            self._adjust_roll_zoom(-1)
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

    def _handle_click(self, pos: tuple[int, int]) -> None:  # pylint: disable=too-many-branches,too-many-return-statements
        # 0. Draggable A/B loop handles on timeline
        if self.deck.loop_enabled:
            ha, hb = self._loop_handle_a_rect, self._loop_handle_b_rect
            if ha and ha.inflate(8, 8).collidepoint(pos):
                self._dragging_loop_handle = "a"
                return
            if hb and hb.inflate(8, 8).collidepoint(pos):
                self._dragging_loop_handle = "b"
                return
        # 1. Timeline scrub
        if self.layout.timeline.inflate(0, 8).collidepoint(pos):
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
        # 4. Direct click/scrub on scrolling DAW arrangement roll & top automation lanes
        if self.layout.arrangement_roll.collidepoint(pos):
            self.scrubbing_roll = True
            self._scrub_roll_to_mouse(pos[0])
            return

    def _handle_event(self, event) -> None:  # pylint: disable=too-many-branches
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
            self.layout = compute_layout(new_w, new_h, drawer_open=self.drawer_open)
            self._rebuild_timeline_cache()
        elif event.type == pg.KEYDOWN:  # pylint: disable=no-member
            self._handle_keydown(event)
        elif event.type == pg.MOUSEBUTTONDOWN:  # pylint: disable=no-member
            if event.button == 1:
                self._handle_click(event.pos)
            elif event.button == 4:
                self._scroll_layers(-1)
            elif event.button == 5:
                self._scroll_layers(1)
        elif event.type == pg.MOUSEWHEEL:  # pylint: disable=no-member
            self._scroll_layers(-int(event.y))
        elif event.type == pg.MOUSEBUTTONUP and event.button == 1:  # pylint: disable=no-member
            self.scrubbing = False
            self.scrubbing_roll = False
            self._dragging_loop_handle = None
        elif event.type == pg.MOUSEMOTION:  # pylint: disable=no-member
            if self._dragging_loop_handle is not None:
                self._update_loop_handle_drag(event.pos[0])
            elif self.scrubbing:
                self._scrub_to_mouse(event.pos[0])
            elif self.scrubbing_roll:
                self._scrub_roll_to_mouse(event.pos[0])

    # ------------------------------------------------------------------
    # Frame Timing & Beat Pulse Helpers
    # ------------------------------------------------------------------

    def _compute_beat_phase(self, sample: int, frame_info: dict) -> tuple[int, int, float]:
        """Return (beat_0_to_3, step16_0_to_15, bar_progress_0_to_1) multi-tempo safely."""
        return compute_beat_phase(self.assets.amap, sample, frame_info, sample_rate=self.sr)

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

    def _active_sub_phase(self, bar_num: int) -> dict | None:
        for sp in self.assets.amap.get("sub_phases", []):
            if int(sp.get("start_bar", 0)) <= bar_num <= int(sp.get("end_bar", 0)):
                return sp
        return None

    def _active_tempo_bridge(self, secs: float) -> dict | None:
        for br in self.assets.amap.get("tempo_bridges", []):
            if float(br.get("start_sec", 0.0)) <= secs <= float(br.get("end_sec", 0.0)):
                return br
        return None

    def _estimate_sidechain_duck(  # pylint: disable=too-many-locals
        self, layer: str, sample: int, active: bool
    ) -> float:
        """Estimate subtle sidechain-duck pulse [0, 1] from drum transient vs layer RMS dip."""
        prev = self._sc_duck_pulse.get(layer, 0.0)
        if not self.deck.playing or not active or layer in self.assets.drum_layers:
            val = prev * 0.78
            self._sc_duck_pulse[layer] = val
            return val
        env = self.assets.stem_envelopes.get(layer)
        if env is None or env.size < 8 or not self.assets.drum_layers:
            return 0.0
        idx = max(0, min(env.size - 1, int((sample / float(self.sr)) * STEM_ENV_RATE_HZ)))
        drum_lvl = 0.0
        for d_name in self.assets.drum_layers:
            d_env = self.assets.stem_envelopes.get(d_name)
            if d_env is not None and d_env.size > 0:
                di = max(0, min(d_env.size - 1, idx))
                drum_lvl = max(drum_lvl, float(d_env[di]))
        lo = max(0, idx - 12)
        recent_mean = float(np.mean(env[lo : idx + 1])) if idx > lo else float(env[idx])
        cur_lvl = float(env[idx])
        if drum_lvl > 0.45 and recent_mean > 0.12 and cur_lvl < recent_mean * 0.86:
            pulse = min(1.0, (recent_mean - cur_lvl) / max(0.08, recent_mean) * 2.2)
            val = max(prev * 0.82, pulse)
        else:
            val = prev * 0.82
        self._sc_duck_pulse[layer] = val
        return val

    # ------------------------------------------------------------------
    # Panel Renderers (5-Zone Studio Telemetry Deck)
    # ------------------------------------------------------------------

    def _draw_panel_box(self, rect, fill=PANEL) -> None:
        self.pg.draw.rect(self.screen, fill, rect, border_radius=6)
        self.pg.draw.rect(self.screen, BORDER, rect, 1, border_radius=6)

    def _draw_pill(  # pylint: disable=too-many-arguments,too-many-positional-arguments
        self,
        x: int,
        y: int,
        text: str,
        color: tuple[int, int, int],
        height: int = 16,
    ) -> Any:
        pw = self.font_xs.size(text)[0] + 10
        rect = self.pg.Rect(x, y, pw, height)
        self.pg.draw.rect(self.screen, _scale_color(color, 0.22), rect, border_radius=4)
        self.pg.draw.rect(self.screen, color, rect, 1, border_radius=4)
        self.screen.blit(self.font_xs.render(text, True, color), (rect.x + 5, rect.y + 2))
        return rect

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
        cur_bar_num = int(frame_info.get("bar", frame_idx + 1))

        # --- LEFT COLUMN: BAR/CYCLE + Beat/16th LEDs + Live Tempo/Meter ---
        unit_label = amap.get("unit_label", "BAR")
        if unit_label == "CYCLE":
            cur_cycle = frame_info.get("cycle", 1)
            total_cycles = amap.get("total_cycles", 1)
            headline = f"CYC {cur_cycle:02d}/{total_cycles:02d}"
        else:
            headline = f"{unit_label} {cur_bar_num:03d}/{amap['total_bars']}"

        head_surf = self.font_xl.render(headline, True, FG)
        self.screen.blit(head_surf, (box.x + 12, box.y + 6))

        beat_idx, step16, _ = self._compute_beat_phase(sample, frame_info)
        led_x = box.x + 16 + head_surf.get_width()
        led_y = box.y + 16
        bpb = max(1, min(8, int(amap.get("beats_per_bar", 4))))
        for b in range(bpb):
            active = self.deck.playing and b == beat_idx
            col = ACCENT if (active and b == 0) else (CYAN if active else (46, 52, 72))
            self.pg.draw.circle(self.screen, col, (led_x + b * 15, led_y), 5)
        for s in range(16):
            sx = led_x - 3 + s * 4
            scol = CYAN if (self.deck.playing and s == step16) else (44, 48, 66)
            self.pg.draw.rect(self.screen, scol, (sx, led_y + 9, 3, 4))

        # Bottom-left tempo/meter badges (BPM, Ramp, Swing, Varispeed)
        live_bpm = frame_info.get("bpm")
        if live_bpm is None:
            live_bpm = sec.get("bpm", amap.get("bpm"))
        if live_bpm is not None:
            bpm_txt = f"{float(live_bpm):5.1f} BPM"
        else:
            bpm_txt = str(amap.get("bpm_display", ""))[:12]
        tx = box.x + 12
        ty = box.bottom - 22
        bpm_surf = self.font_md.render(bpm_txt, True, CYAN)
        self.screen.blit(bpm_surf, (tx, ty))
        tx += bpm_surf.get_width() + 8

        bridge = self._active_tempo_bridge(secs)
        if frame_info.get("is_ramp") or bridge is not None:
            arrow = "↗"
            if bridge is not None:
                if float(bridge.get("end_bpm", 0)) < float(bridge.get("start_bpm", 0)):
                    arrow = "↘"
            pr = self._draw_pill(tx, ty - 1, f"RAMP {arrow}", AMBER)
            tx = pr.right + 6

        swing = amap.get("swing")
        if swing is not None and float(swing) > 0.505:
            pr = self._draw_pill(tx, ty - 1, f"SWG {int(round(float(swing) * 100))}%", GREEN)
            tx = pr.right + 6

        v_ratio = amap.get("varispeed_ratio") or amap.get("speed_ratio")
        if v_ratio is not None and abs(float(v_ratio) - 1.0) > 0.01:
            pr = self._draw_pill(tx, ty - 1, f"{float(v_ratio):.2f}x", ACCENT)
            tx = pr.right + 6

        left_end = max(led_x + 68, tx + 6)

        # --- RIGHT COLUMN (computed first so center column never overlaps) ---
        stamp = f"{format_timestamp(secs)} / {amap['duration_formatted']}"
        stamp_surf = self.font_lg.render(stamp, True, FG)
        stamp_x = box.right - 12 - stamp_surf.get_width()
        self.screen.blit(stamp_surf, (stamp_x, box.y + 6))

        if self.deck.loop_enabled and self.deck.playing:
            pill_txt, pill_col = "LOOPING", AMBER
        elif self.deck.playing:
            pill_txt, pill_col = "PLAYING", GREEN
        elif self.deck.loop_enabled:
            pill_txt, pill_col = "LOOP PAUSED", AMBER
        else:
            pill_txt, pill_col = "PAUSED", DIM

        pill_w = self.font_xs.size(pill_txt)[0] + 12
        pill_rect = self._draw_pill(
            box.right - 12 - pill_w, box.bottom - 22, pill_txt, pill_col, height=17
        )

        # Live Harmony Card (Key / Modal shift + Live Chord readout)
        live_chord = frame_info.get("chord")
        live_mode = frame_info.get("mode") or sec.get("mode")
        root_note = str(amap.get("root_note", "")).strip()
        if live_mode and root_note:
            key_lbl = f"{root_note} {str(live_mode).capitalize()}"
        else:
            key_lbl = str(amap.get("key") or f"{root_note} {amap.get('scale', '')}").strip()
        key_lbl = _truncate_text(self.font_xs, key_lbl, 150)

        chord_w = (self.font_md.size(str(live_chord))[0] + 14) if live_chord else 0
        harm_text_w = max(86, self.font_xs.size(f"KEY: {key_lbl}")[0] + 12)
        harm_w = harm_text_w + (chord_w + 6 if chord_w else 0)
        harm_x = min(stamp_x, pill_rect.x) - harm_w - 10
        harm_rect = self.pg.Rect(harm_x, box.y + 8, harm_w, box.height - 16)
        self.pg.draw.rect(self.screen, (17, 19, 30), harm_rect, border_radius=5)
        self.pg.draw.rect(self.screen, BORDER, harm_rect, 1, border_radius=5)
        self.screen.blit(
            self.font_xs.render("HARMONY", True, DIM), (harm_rect.x + 6, harm_rect.y + 5)
        )
        self.screen.blit(
            self.font_xs.render(key_lbl or "—", True, CYAN), (harm_rect.x + 6, harm_rect.y + 22)
        )
        if amap.get("modal_arc"):
            arc_fit = _truncate_text(self.font_xs, str(amap["modal_arc"]), harm_rect.width - 10)
            self.screen.blit(
                self.font_xs.render(arc_fit, True, DIM), (harm_rect.x + 6, harm_rect.bottom - 15)
            )
        if live_chord:
            cr = self.pg.Rect(harm_rect.right - chord_w - 4, harm_rect.y + 6, chord_w, 26)
            self.pg.draw.rect(self.screen, _scale_color(AMBER, 0.22), cr, border_radius=4)
            self.pg.draw.rect(self.screen, AMBER, cr, 1, border_radius=4)
            cs = self.font_md.render(str(live_chord), True, AMBER)
            self.screen.blit(cs, (cr.x + (cr.width - cs.get_width()) // 2, cr.y + 5))

        stat_space = max(0, pill_rect.x - harm_rect.right - 14)
        if stat_space >= 48:
            stat_fit = _truncate_text(self.font_xs, self.status, stat_space)
            ss = self.font_xs.render(stat_fit, True, DIM)
            self.screen.blit(ss, (pill_rect.x - 8 - ss.get_width(), box.bottom - 19))

        # --- CENTER COLUMN: Act/Section + Sub-Phase/Biome Pill + Description + NEXT ---
        sec_x = left_end + 8
        mid_max_w = max(120, harm_rect.x - sec_x - 10)

        # Optional sub_phase or biome/energy context pill on right edge of title line
        ctx_tag = ""
        sub_p = self._active_sub_phase(cur_bar_num)
        if sub_p is not None:
            ctx_tag = f"SUB {sub_p.get('id', '')}"
        elif sec.get("biome"):
            biome_lbl = str(sec["biome"]).replace("_", " ").upper()
            energy_lbl = str(sec.get("energy", "")).upper()
            ctx_tag = f"{biome_lbl} • {energy_lbl}" if energy_lbl else biome_lbl

        tag_w = (self.font_xs.size(ctx_tag)[0] + 14) if ctx_tag else 0
        title_w = max(80, mid_max_w - (tag_w + 8 if ctx_tag else 0))
        sec_title = _truncate_text(self.font_lg, sec["name"].upper(), title_w)
        title_surf = self.font_lg.render(sec_title, True, ACCENT)
        self.screen.blit(title_surf, (sec_x, box.y + 6))
        if ctx_tag and title_surf.get_width() + tag_w + 6 <= mid_max_w:
            self._draw_pill(sec_x + title_surf.get_width() + 8, box.y + 8, ctx_tag, CYAN)

        # Description with graceful fallback to scene_morph or sub_phase melody
        desc = str(sec.get("description") or "").strip()
        if not desc:
            if sub_p is not None and sub_p.get("cutoff_trajectory"):
                desc = f"{sub_p.get('melody', '')} | {sub_p.get('cutoff_trajectory', '')}"
            elif sec.get("scene_morph"):
                desc = str(sec["scene_morph"])
        desc_fit = _truncate_text(self.font_sm, desc, mid_max_w)
        self.screen.blit(self.font_sm.render(desc_fit, True, DIM), (sec_x, box.y + 30))

        if sec_idx + 1 < len(sections):
            nxt = sections[sec_idx + 1]
            if unit_label == "CYCLE":
                rem_val = max(0, int(round(float(nxt["start_sec"]) - secs)))
                nxt_txt = f"NEXT (in {rem_val}s): {nxt['name']}"
            else:
                rem = max(0, int(nxt.get("start_bar", cur_bar_num)) - cur_bar_num)
                nxt_txt = f"NEXT (in {rem} bars): {nxt['name']}"
        else:
            nxt_txt = "FINAL SECTION"
        nxt_fit = _truncate_text(self.font_xs, nxt_txt, mid_max_w)
        self.screen.blit(self.font_xs.render(nxt_fit, True, AMBER), (sec_x, box.bottom - 18))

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
        n_total = len(tracks)
        max_off = max(0, n_total - MAX_VISIBLE_LAYERS)
        self.layer_scroll_offset = max(0, min(max_off, self.layer_scroll_offset))
        visible = tracks[self.layer_scroll_offset : self.layer_scroll_offset + MAX_VISIBLE_LAYERS]

        # Header area inside matrix box (aligned with top automation stack)
        hdr = f"CHANNEL STRIP ({n_total} layers)"
        self.screen.blit(self.font_xs.render(hdr, True, CYAN), (box.x + 10, box.y + 5))
        if self.deck.has_stems:
            tag_surf = self.font_xs.render("LIVE STEMS", True, GREEN)
            self.screen.blit(tag_surf, (box.right - 10 - tag_surf.get_width(), box.y + 5))
        elif n_total > MAX_VISIBLE_LAYERS:
            lo_i = self.layer_scroll_offset + 1
            hi_i = self.layer_scroll_offset + len(visible)
            sc_surf = self.font_xs.render(f"{lo_i}-{hi_i}/{n_total}", True, AMBER)
            self.screen.blit(sc_surf, (box.right - 10 - sc_surf.get_width(), box.y + 5))

        # Compact column legend right above matrix_lanes
        col_y = self.layout.matrix_lanes.y - 16
        self.screen.blit(self.font_xs.render("LAYER", True, DIM), (box.x + 22, col_y))
        self.screen.blit(
            self.font_xs.render("CLIP", True, DIM), (box.x + int(box.width * 0.28), col_y)
        )
        self.screen.blit(
            self.font_xs.render("RMS / SC", True, DIM), (box.x + int(box.width * 0.50), col_y)
        )
        flt_lbl = "LPF" if self.assets.has_any_lpf else "PK dB"
        flt_hdr_x = box.right - (96 if self.deck.has_stems else 52)
        self.screen.blit(self.font_xs.render(flt_lbl, True, DIM), (flt_hdr_x, col_y))

        top_y, row_step, row_h = self.layout.layer_row_geometry(len(visible))
        lx = self.layout.matrix_lanes.x
        lw = self.layout.matrix_lanes.width - (6 if n_total > MAX_VISIBLE_LAYERS else 0)

        for v_idx, name in enumerate(visible):
            abs_idx = self.layer_scroll_offset + v_idx
            y = top_y + v_idx * row_step
            row_rect = self.pg.Rect(lx, y, lw, row_h)
            st = frame_info["tracks"][name]
            active = bool(st["active"])
            audible = self.deck.is_layer_audible(name)
            color = TRACK_COLORS.get(name, FALLBACK_PALETTE[abs_idx % len(FALLBACK_PALETTE)])

            bg_col = PANEL_ALT if (active and audible) else (18, 19, 28)
            self.pg.draw.rect(self.screen, bg_col, row_rect, border_radius=4)

            cy = y + row_h // 2
            # 1. Status LED
            led_col = color if (active and audible) else (52, 56, 72)
            self.pg.draw.circle(self.screen, led_col, (lx + 9, cy), 4)

            # 2. Layer name
            name_w = min(116, max(72, int(lw * 0.24)))
            name_col = color if (active and audible) else DIM
            name_txt = _truncate_text(self.font_sm, name, name_w)
            self.screen.blit(self.font_sm.render(name_txt, True, name_col), (lx + 18, cy - 6))

            # 3. Active clip pill
            clip_x = lx + 22 + name_w
            clip_w = min(98, max(52, int(lw * 0.20)))
            clip_name = st.get("clip") or "—"
            clip_rect = self.pg.Rect(clip_x, y + 2, clip_w, max(11, row_h - 4))
            if active and st.get("clip"):
                self.pg.draw.rect(
                    self.screen, _scale_color(color, 0.22), clip_rect, border_radius=3
                )
                clip_lbl = _truncate_text(self.font_xs, str(clip_name), clip_w - 6)
                self.screen.blit(
                    self.font_xs.render(clip_lbl, True, FG if audible else DIM),
                    (clip_rect.x + 3, cy - 5),
                )
            else:
                self.screen.blit(self.font_xs.render("—", True, (62, 66, 86)), (clip_x + 4, cy - 5))

            # 4. Interactive [M] / [S] buttons on far right when stems exist
            right_cursor = lx + lw - 3
            if self.deck.has_stems:
                btn_h = max(12, min(20, row_h - 4))
                btn_y = cy - btn_h // 2
                btn_s = self.pg.Rect(right_cursor - 18, btn_y, 18, btn_h)
                btn_m = self.pg.Rect(btn_s.x - 20, btn_y, 18, btn_h)
                self._solo_rects[name] = btn_s
                self._mute_rects[name] = btn_m
                right_cursor = btn_m.x - 5

                is_muted = name in self.deck.muted
                is_solo = name in self.deck.soloed
                m_bg = RED if is_muted else (36, 39, 56)
                s_bg = AMBER if is_solo else (36, 39, 56)
                self.pg.draw.rect(self.screen, m_bg, btn_m, border_radius=3)
                self.pg.draw.rect(self.screen, s_bg, btn_s, border_radius=3)
                self.screen.blit(
                    self.font_xs.render("M", True, BG if is_muted else DIM),
                    (btn_m.x + 5, cy - 5),
                )
                self.screen.blit(
                    self.font_xs.render("S", True, BG if is_solo else DIM),
                    (btn_s.x + 5, cy - 5),
                )

            # 5. Compact LPF/HPF filter pill (or live peak-dB fallback when LPF unused)
            flt_w = 48
            flt_x = right_cursor - flt_w
            right_cursor = flt_x - 5
            lvl = self._layer_activity(name, sample, st)
            lpf_hz = st.get("lp_cutoff_hz")
            hpf_hz = st.get("hp_cutoff_hz")
            if active and (lpf_hz or hpf_hz):
                hz_val = float(lpf_hz or hpf_hz)
                tag_p = "LP" if lpf_hz else "HP"
                lpf_norm = max(
                    0.0, min(1.0, (math.log10(max(120.0, hz_val)) - 2.08) / (4.20 - 2.08))
                )
                hz_txt = f"{hz_val / 1000.0:.1f}k" if hz_val >= 1000 else f"{int(hz_val)}"
                pill_r = self.pg.Rect(flt_x, cy - 7, flt_w, 14)
                self.pg.draw.rect(self.screen, (24, 34, 48), pill_r, border_radius=3)
                fill_r = (flt_x, cy - 7, int(flt_w * lpf_norm), 14)
                self.pg.draw.rect(self.screen, _scale_color(CYAN, 0.35), fill_r, border_radius=3)
                lbl_s = self.font_xs.render(f"{tag_p}{hz_txt}", True, CYAN)
                self.screen.blit(lbl_s, (flt_x + 2, cy - 6))
            elif self.assets.has_any_lpf:
                self.screen.blit(
                    self.font_xs.render("FULL", True, (62, 66, 86)), (flt_x + 8, cy - 5)
                )
            else:
                has_sig = active and audible and lvl > 0.005
                db_est = 20.0 * math.log10(max(1e-3, lvl)) if has_sig else -60.0
                db_txt = f"{db_est:4.0f}dB" if db_est > -58.0 else "  -∞"
                self.screen.blit(
                    self.font_xs.render(db_txt, True, DIM if active else (54, 58, 76)),
                    (flt_x + 4, cy - 5),
                )

            # 6. Subtle sidechain-duck pulse LED ("SC")
            sc_w = 18
            sc_x = right_cursor - sc_w
            right_cursor = sc_x - 4
            sc_val = self._estimate_sidechain_duck(name, sample, active and audible)
            if sc_val > 0.15:
                sc_col = _scale_color(AMBER, 0.45 + 0.55 * sc_val)
                sc_bg = _scale_color(AMBER, 0.22)
                self.pg.draw.rect(self.screen, sc_bg, (sc_x, cy - 6, sc_w, 12), border_radius=2)
                self.screen.blit(self.font_xs.render("SC", True, sc_col), (sc_x + 2, cy - 5))
            else:
                self.pg.draw.circle(self.screen, (36, 40, 56), (sc_x + sc_w // 2, cy), 2)

            # 7. Live activity meter (stem RMS or scheduled gain)
            meter_x = clip_rect.right + 6
            meter_w = max(24, right_cursor - meter_x)
            meter_h = min(11, max(6, row_h - 10))
            meter_y = cy - meter_h // 2
            self.pg.draw.rect(
                self.screen, (34, 38, 54), (meter_x, meter_y, meter_w, meter_h), border_radius=3
            )
            fill_w = int(round(meter_w * max(0.0, min(1.0, lvl))))
            if fill_w > 0:
                self.pg.draw.rect(
                    self.screen, color, (meter_x, meter_y, fill_w, meter_h), border_radius=3
                )
            if self.deck.has_stems and active:
                sched = min(1.0, float(st["gain"]) / 1.15)
                tx_m = meter_x + int(round(meter_w * sched))
                self.pg.draw.line(
                    self.screen, FG, (tx_m, meter_y - 1), (tx_m, meter_y + meter_h), 1
                )

        # Scrollbar indicator if > 8 layers
        if n_total > MAX_VISIBLE_LAYERS:
            sb_x = self.layout.matrix_lanes.right - 4
            sb_y = self.layout.matrix_lanes.y
            sb_h = self.layout.matrix_lanes.height
            self.pg.draw.rect(self.screen, (28, 32, 46), (sb_x, sb_y, 3, sb_h), border_radius=2)
            thumb_h = max(18, int(sb_h * (MAX_VISIBLE_LAYERS / float(n_total))))
            s_frac = self.layer_scroll_offset / float(max(1, max_off))
            thumb_y = sb_y + int((sb_h - thumb_h) * s_frac)
            self.pg.draw.rect(self.screen, CYAN, (sb_x, thumb_y, 3, thumb_h), border_radius=2)

        # Left footer strip: Stem mixer summary
        mf = self.layout.matrix_footer
        self.pg.draw.rect(self.screen, (17, 19, 28), mf, border_radius=4)
        self.pg.draw.rect(self.screen, BORDER, mf, 1, border_radius=4)
        if self.deck.has_stems:
            m_cnt, s_cnt = len(self.deck.muted), len(self.deck.soloed)
            info = f"STEMS {len(self.deck.stems)}/{n_total} | M:{m_cnt} S:{s_cnt} | [0] Clear"
            col = AMBER if (m_cnt or s_cnt) else GREEN
        else:
            info = "MASTER MODE (--stems for mute/solo & RMS)"
            col = DIM
        info_fit = _truncate_text(self.font_xs, info, mf.width - 12)
        self.screen.blit(
            self.font_xs.render(info_fit, True, col), (mf.x + 6, mf.y + mf.height // 2 - 5)
        )

    def _render_top_automation_lanes(  # pylint: disable=too-many-arguments,too-many-positional-arguments,too-many-locals,too-many-branches,too-many-statements
        self,
        bars: list[dict],
        b_min: int,
        b_max: int,
        center_bar_f: float,
        center_x: float,
        px_per_bar: float,
    ) -> None:
        """Render Tempo/Bridge, Harmony/Mode, and stacked FX/Event lanes above the DAW roll."""
        amap = self.assets.amap
        default_bpm = float(amap.get("bpm") or 120.0)

        # 1. Tempo / Bridge Lane
        tl = self.layout.tempo_lane
        self.pg.draw.rect(self.screen, (16, 18, 28), tl, border_radius=3)
        bpms = [float(bars[i].get("bpm") or default_bpm) for i in range(b_min, b_max + 1)]
        b_lo = min(bpms) - 4.0 if bpms else 60.0
        b_hi = max(bpms) + 4.0 if bpms else 180.0
        if b_hi - b_lo < 12.0:
            mid_b = 0.5 * (b_lo + b_hi)
            b_lo, b_hi = mid_b - 6.0, mid_b + 6.0

        # Highlight tempo_bridges ramp spans
        for br in amap.get("tempo_bridges", []):
            sb = _sec_to_bar_float(amap, float(br.get("start_sec", 0.0))) - 1.0
            eb = _sec_to_bar_float(amap, float(br.get("end_sec", 0.0))) - 1.0
            if eb < b_min or sb > b_max + 1:
                continue
            x0 = int(round(center_x + (sb - center_bar_f) * px_per_bar))
            x1 = int(round(center_x + (eb - center_bar_f) * px_per_bar))
            br_r = (x0, tl.y + 1, max(3, x1 - x0), tl.height - 2)
            self.pg.draw.rect(self.screen, _scale_color(AMBER, 0.28), br_r)

        pts: list[tuple[int, int]] = []
        for idx_offset, b_idx in enumerate(range(b_min, b_max + 1)):
            bx = int(round(center_x + (b_idx + 0.5 - center_bar_f) * px_per_bar))
            norm = (bpms[idx_offset] - b_lo) / max(1.0, b_hi - b_lo)
            by = tl.bottom - 2 - int(round(norm * (tl.height - 4)))
            pts.append((bx, by))
        if len(pts) >= 2:
            self.pg.draw.aalines(self.screen, CYAN, False, pts)
        self.screen.blit(self.font_xs.render("TEMPO", True, DIM), (tl.x + 4, tl.y + 1))

        # 2. Harmony / Mode Lane
        hl = self.layout.harmony_lane
        self.pg.draw.rect(self.screen, (16, 18, 28), hl, border_radius=3)
        prev_mode = bars[b_min].get("mode") if b_min < len(bars) else None
        has_chords = False
        for b_idx in range(b_min, b_max + 1):
            bar_entry = bars[b_idx]
            x0 = int(round(center_x + (b_idx - center_bar_f) * px_per_bar))
            x1 = int(round(center_x + (b_idx + 1 - center_bar_f) * px_per_bar))
            bw = max(2, x1 - x0 - 1)
            chord = bar_entry.get("chord")
            mode = bar_entry.get("mode")
            if chord:
                has_chords = True
                cr = (x0, hl.y + 1, bw, hl.height - 2)
                self.pg.draw.rect(self.screen, (26, 30, 46), cr, border_radius=2)
                self.pg.draw.rect(self.screen, (52, 62, 90), cr, 1, border_radius=2)
                if bw >= 22:
                    c_fit = _truncate_text(self.font_xs, str(chord), bw - 4)
                    self.screen.blit(self.font_xs.render(c_fit, True, AMBER), (x0 + 2, hl.y + 2))
            if mode and mode != prev_mode:
                self.pg.draw.line(self.screen, GREEN, (x0, hl.y), (x0, hl.bottom), 2)
                self.screen.blit(self.font_xs.render(f"→{mode}", True, GREEN), (x0 + 3, hl.y + 2))
            prev_mode = mode
        if not has_chords:
            k_lbl = _truncate_text(self.font_xs, f"HARMONY: {amap.get('key', '')}", hl.width - 12)
            self.screen.blit(self.font_xs.render(k_lbl, True, DIM), (hl.x + 4, hl.y + 2))

        # 3. Stacked FX / Event Lane (Top row: automation/macro, Bottom row: cutout/turnaround)
        el = self.layout.event_lane
        self.pg.draw.rect(self.screen, (16, 18, 28), el, border_radius=3)
        half_h = max(8, (el.height - 3) // 2)
        for ev in self.assets.events:
            eb0 = ev.start_bar - 1.0
            eb1 = max(eb0 + 0.35, ev.end_bar)
            if eb1 < b_min or eb0 > b_max + 1:
                continue
            x0 = int(round(center_x + (eb0 - center_bar_f) * px_per_bar))
            x1 = int(round(center_x + (eb1 - center_bar_f) * px_per_bar))
            bw = max(4, x1 - x0)
            row_y = el.y + 1 if ev.kind in ("automation", "macro") else el.y + half_h + 2
            ev_r = (x0, row_y, bw, half_h)
            self.pg.draw.rect(self.screen, _scale_color(ev.color, 0.32), ev_r, border_radius=2)
            self.pg.draw.rect(self.screen, ev.color, ev_r, 1, border_radius=2)
            if bw >= 34:
                lbl_fit = _truncate_text(self.font_xs, ev.label, bw - 4)
                self.screen.blit(self.font_xs.render(lbl_fit, True, FG), (x0 + 2, row_y - 1))

    def _render_arrangement_roll(  # pylint: disable=too-many-locals,too-many-branches,too-many-statements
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
        visible = tracks[self.layer_scroll_offset : self.layer_scroll_offset + MAX_VISIBLE_LAYERS]
        _, _, bar_frac = self._compute_beat_phase(sample, frame_info)
        center_bar_f = float(frame_idx) + bar_frac

        lanes = self.layout.roll_lanes
        top_y, row_step, row_h = self.layout.layer_row_geometry(len(visible))
        half_win = self.roll_half_window
        px_per_bar = lanes.width / (2.0 * half_win)
        center_x = lanes.x + lanes.width * 0.5

        # Ruler header
        hdr = f"DAW TIMELINE (±{int(half_win)} bars  •  Click/Drag Scrub  •  -/= Zoom)"
        self.screen.blit(self.font_xs.render(hdr, True, CYAN), (box.x + 8, box.y + 4))

        b_min = max(0, int(math.floor(center_bar_f - half_win)) - 1)
        b_max = min(len(bars) - 1, int(math.ceil(center_bar_f + half_win)) + 1)

        prev_clip = self.screen.get_clip()
        clip_r = self.pg.Rect(lanes.x, box.y + 16, lanes.width, lanes.bottom - box.y - 14)
        self.screen.set_clip(clip_r)

        # Top pinned automation lanes (Tempo, Harmony, Stacked FX/Events)
        self._render_top_automation_lanes(bars, b_min, b_max, center_bar_f, center_x, px_per_bar)

        # Subtle lane backgrounds
        for t_idx in range(len(visible)):
            ly = top_y + t_idx * row_step
            shade = (18, 20, 30) if t_idx % 2 == 0 else (15, 17, 26)
            self.pg.draw.rect(self.screen, shade, (lanes.x, ly, lanes.width, row_h))

        # Vertical bar gridlines + section boundaries
        prev_sec = bars[b_min]["section"] if b_min < len(bars) else ""
        for b_idx in range(b_min, b_max + 1):
            bx = int(round(center_x + (b_idx - center_bar_f) * px_per_bar))
            is_major = (b_idx % 4) == 0
            sec_change = b_idx > 0 and bars[b_idx]["section"] != prev_sec
            prev_sec = bars[b_idx]["section"]
            line_col = ACCENT if sec_change else ((46, 52, 72) if is_major else (26, 30, 44))
            self.pg.draw.line(self.screen, line_col, (bx, lanes.y), (bx, lanes.bottom), 1)
            if is_major or sec_change:
                bar_num = bars[b_idx].get("bar", b_idx + 1)
                self.screen.blit(
                    self.font_xs.render(str(bar_num), True, ACCENT if sec_change else DIM),
                    (bx + 2, lanes.y + 1),
                )

        # Per-lane clip blocks: 8-point sub-bar RMS silhouettes when stems exist, else trapezoid
        for t_idx, name in enumerate(visible):
            abs_idx = self.layer_scroll_offset + t_idx
            ly = top_y + t_idx * row_step
            color = TRACK_COLORS.get(name, FALLBACK_PALETTE[abs_idx % len(FALLBACK_PALETTE)])
            audible = self.deck.is_layer_audible(name)
            draw_col = color if audible else _scale_color(color, 0.28)
            bar_env_arr = self.assets.bar_envelopes.get(name)
            y_bot = ly + row_h - 2
            avail_h = max(4, row_h - 4)

            for b_idx in range(b_min, b_max + 1):
                st = bars[b_idx]["tracks"][name]
                if not st["active"]:
                    continue
                x0 = int(round(center_x + (b_idx - center_bar_f) * px_per_bar))
                x1 = int(round(center_x + (b_idx + 1 - center_bar_f) * px_per_bar))
                bw = max(2, x1 - x0 - 1)

                if bar_env_arr is not None and b_idx < bar_env_arr.shape[0]:
                    vals = bar_env_arr[b_idx]
                    n_p = vals.shape[0]
                    pts_poly = [(x0, y_bot)]
                    top_pts = []
                    for p_i in range(n_p):
                        px_i = x0 + int(round((p_i / float(max(1, n_p - 1))) * bw))
                        ph = max(2, int(round(float(vals[p_i]) * avail_h)))
                        top_pts.append((px_i, y_bot - ph))
                    pts_poly.extend(top_pts)
                    pts_poly.append((x0 + bw, y_bot))
                    mean_v = float(np.mean(vals))
                    fill_col = _scale_color(draw_col, 0.30 + 0.55 * mean_v)
                    self.pg.draw.polygon(self.screen, fill_col, pts_poly)
                    if len(top_pts) >= 2:
                        self.pg.draw.lines(self.screen, draw_col, False, top_pts, 1)
                else:
                    g0 = min(1.0, max(0.15, float(st.get("gain_start", st["gain"])) / 1.15))
                    g1 = min(1.0, max(0.15, float(st.get("gain_end", st["gain"])) / 1.15))
                    h0 = max(3, int(round(avail_h * g0)))
                    h1 = max(3, int(round(avail_h * g1)))
                    pts = [(x0, y_bot), (x0, y_bot - h0), (x0 + bw, y_bot - h1), (x0 + bw, y_bot)]
                    fill_col = _scale_color(draw_col, 0.45 + 0.45 * ((g0 + g1) * 0.5))
                    self.pg.draw.polygon(self.screen, fill_col, pts)
                    self.pg.draw.line(
                        self.screen, draw_col, (x0, y_bot - h0), (x0 + bw, y_bot - h1), 2
                    )

                # Optional note_events pitch dots (e.g. keygen_horizon)
                bar_num = int(bars[b_idx].get("bar", b_idx + 1))
                nev_list = self.assets.note_events_by_bar.get(bar_num)
                if nev_list:
                    for nev in nev_list:
                        if nev.get("layer") != name:
                            continue
                        step_frac = max(0.0, min(0.98, float(nev.get("step", 0.0)) / 16.0))
                        midi = float(nev.get("midi", 64))
                        pitch_norm = max(0.0, min(1.0, (midi - 48.0) / 42.0))
                        nx = x0 + int(round(step_frac * bw))
                        ny = y_bot - 2 - int(round(pitch_norm * max(2, avail_h - 4)))
                        self.pg.draw.circle(self.screen, FG if audible else DIM, (nx, ny), 2)

        # Fixed center playhead spanning automation lanes + roll
        px = int(round(center_x))
        ty_top = self.layout.tempo_lane.y
        self.pg.draw.line(self.screen, FG, (px, ty_top), (px, lanes.bottom + 2), 2)
        self.pg.draw.polygon(
            self.screen,
            ACCENT,
            [(px - 5, ty_top - 2), (px + 5, ty_top - 2), (px, ty_top + 4)],
        )
        self.screen.set_clip(prev_clip)

        # Bottom compact concurrent-event status bar inside roll panel
        fx_bar = self.layout.fx_strip
        self.pg.draw.rect(self.screen, (17, 19, 28), fx_bar, border_radius=4)
        self.pg.draw.rect(self.screen, BORDER, fx_bar, 1, border_radius=4)
        secs = sample / float(self.sr)
        active_evs = [ev for ev in self.assets.events if ev.start_sec <= secs <= ev.end_sec]
        upcoming_evs = [ev for ev in self.assets.events if ev.start_sec > secs]
        ex = fx_bar.x + 6
        ey = fx_bar.y + fx_bar.height // 2 - 5
        if active_evs:
            for ev in active_evs[:3]:
                max_ew = max(90, (fx_bar.width - 20) // min(3, len(active_evs)) - 10)
                txt = _truncate_text(self.font_xs, ev.label, max_ew - 10)
                if ex + self.font_xs.size(txt)[0] + 12 > fx_bar.right - 4:
                    break
                ph_ev = max(14, fx_bar.height - 2)
                pr = self._draw_pill(ex, fx_bar.y + 1, txt, ev.color, height=ph_ev)
                ex = pr.right + 6
        elif upcoming_evs:
            nxt = upcoming_evs[0]
            eta = max(0.0, nxt.start_sec - secs)
            up_lbl = f"Next in {eta:4.1f}s: {nxt.label}"
            up_txt = _truncate_text(self.font_xs, up_lbl, fx_bar.width - 14)
            self.screen.blit(self.font_xs.render(up_txt, True, DIM), (ex, ey))
        else:
            idle_s = "Steady state — press [T] for telemetry drawer"
            self.screen.blit(self.font_xs.render(idle_s, True, DIM), (ex, ey))

    def _render_macro_drawer(  # pylint: disable=too-many-locals,too-many-branches,too-many-statements
        self,
        sample: int,
        frame_info: dict,
        sec_idx: int,
    ) -> None:
        """Zone 3: Collapsible Live Telemetry & Macro Drawer (toggled with T)."""
        box = self.layout.macro_drawer
        if not self.layout.drawer_open or box.height <= 0:
            return
        self._draw_panel_box(box, fill=(18, 20, 31))

        amap = self.assets.amap
        sec = amap["sections"][sec_idx]
        secs = sample / float(self.sr)
        s0 = float(sec.get("start_sec", 0.0))
        s1 = float(sec.get("end_sec", max(s0 + 1.0, float(amap["duration_seconds"]))))
        sec_prog = max(0.0, min(1.0, (secs - s0) / max(0.001, s1 - s0)))

        # Left ~36%: Live interpolated Macro Gauges
        gauge_w = int(box.width * 0.36)
        gauge_box = self.pg.Rect(box.x + 8, box.y + 6, gauge_w - 12, box.height - 12)
        self.screen.blit(
            self.font_xs.render("LIVE MACROS [T]", True, CYAN), (gauge_box.x, gauge_box.y)
        )

        gauges: list[tuple[str, float, str, tuple[int, int, int]]] = []
        if sec.get("drive_range") and len(sec["drive_range"]) >= 2:
            d0, d1 = float(sec["drive_range"][0]), float(sec["drive_range"][1])
            d_live = d0 + (d1 - d0) * sec_prog
            d_norm = max(0.0, min(1.0, (d_live - 1.0) / 5.5))
            gauges.append(("DRIVE", d_norm, f"{d_live:.2f}x", ACCENT))

        # Active flanger macro override/addition
        for fm in amap.get("flanger_macros", []):
            fm_s0 = float(fm.get("start_sec", 0.0))
            fm_s1 = float(fm.get("end_sec", 0.0))
            if fm_s0 <= secs <= fm_s1:
                f_prog = max(0.0, min(1.0, (secs - fm_s0) / max(0.001, fm_s1 - fm_s0)))
                gauges.append(("FLANGE", f_prog, str(fm.get("rate_schedule", "LFO")), GREEN))
                break

        # Active LPF average across active layers
        lpf_vals = [
            float(tv["lp_cutoff_hz"])
            for tv in frame_info["tracks"].values()
            if tv.get("active") and tv.get("lp_cutoff_hz")
        ]
        if lpf_vals:
            avg_lpf = sum(lpf_vals) / len(lpf_vals)
            lpf_norm = max(0.0, min(1.0, (math.log10(max(120.0, avg_lpf)) - 2.08) / (4.20 - 2.08)))
            lpf_lbl = f"{avg_lpf / 1000.0:.1f}k" if avg_lpf >= 1000 else f"{int(avg_lpf)}Hz"
            gauges.append(("LPF", lpf_norm, lpf_lbl, CYAN))

        if sec.get("scene_morph") or amap.get("lock_states"):
            gauges.append(("MORPH", sec_prog, f"{int(round(sec_prog * 100))}%", AMBER))

        if gauges:
            g_start_y = gauge_box.y + 16
            g_step = max(12, (gauge_box.height - 16) // len(gauges))
            for idx, (g_lbl, g_val, g_txt, g_col) in enumerate(gauges[:3]):
                gy = g_start_y + idx * g_step
                self.screen.blit(self.font_xs.render(g_lbl, True, DIM), (gauge_box.x, gy))
                bx = gauge_box.x + 48
                bw = max(40, gauge_box.width - 104)
                self.pg.draw.rect(self.screen, (32, 36, 52), (bx, gy + 2, bw, 8), border_radius=2)
                g_fill = (bx, gy + 2, int(round(bw * g_val)), 8)
                self.pg.draw.rect(self.screen, g_col, g_fill, border_radius=2)
                self.screen.blit(self.font_xs.render(g_txt, True, g_col), (bx + bw + 6, gy))
        else:
            no_m = self.font_xs.render("No automated macros in section", True, DIM)
            self.screen.blit(no_m, (gauge_box.x, gauge_box.y + 20))

        # Vertical divider
        div_x = box.x + gauge_w
        self.pg.draw.line(self.screen, BORDER, (div_x, box.y + 6), (div_x, box.bottom - 6), 1)

        # Right ~64%: Wrapped Active Event & Section Inspector (never drops long strings)
        insp_x = div_x + 10
        insp_w = max(120, box.right - insp_x - 10)
        parts: list[str] = []
        if sec.get("knob_focus"):
            parts.append(f"KNOB: {sec['knob_focus']}")
        if sec.get("scene_morph"):
            parts.append(f"MORPH: {sec['scene_morph']}")
        sub_p = self._active_sub_phase(int(frame_info.get("bar", 1)))
        if sub_p is not None:
            sp_desc = f"{sub_p.get('drum_mode', '')} | {sub_p.get('cutoff_trajectory', '')}"
            parts.append(f"SUB {sub_p.get('id')}: {sp_desc}")
        active_evs = [ev for ev in self.assets.events if ev.start_sec <= secs <= ev.end_sec]
        if active_evs:
            ev_items = [
                f"{ev.label} ({ev.detail})" if ev.detail else ev.label for ev in active_evs[:3]
            ]
            parts.append(f"ACTIVE: {'; '.join(ev_items)}")
        fallback_txt = str(sec.get("description") or "Steady-state playback")
        full_text = "  •  ".join(parts) if parts else fallback_txt
        max_lines = 4 if box.height >= 72 else 3
        wrapped = _wrap_text(self.font_xs, full_text, insp_w, max_lines=max_lines)
        for l_idx, line in enumerate(wrapped):
            l_surf = self.font_xs.render(line, True, FG if l_idx == 0 else DIM)
            self.screen.blit(l_surf, (insp_x, box.y + 7 + l_idx * 15))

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

        # Target ceiling marker from master_peak_dbfs when present
        target_db = self.assets.amap.get("master_peak_dbfs")
        if target_db is not None:
            t_val = float(target_db)
            ty = bot_y - int(round(_db_to_norm(t_val) * bar_h))
            x_end = x_r + bar_w + 3
            for dx in range(x_l - 3, x_end, 6):
                self.pg.draw.line(self.screen, CYAN, (dx, ty), (min(x_end, dx + 3), ty), 1)
            t_lbl = self.font_xs.render(f"CEIL {t_val:.1f}", True, CYAN)
            self.screen.blit(t_lbl, (box.right - 8 - t_lbl.get_width(), box.y + 6))

        # Numeric Peak / RMS readout at bottom
        pk_max = max(self.analyzer.hold_l_db, self.analyzer.hold_r_db)
        rms_avg = 0.5 * (self.analyzer.rms_l_db + self.analyzer.rms_r_db)
        pk_str = f"PK {pk_max:5.1f}" if pk_max > -59.5 else "PK  -inf"
        rms_str = f"RMS {rms_avg:5.1f}" if rms_avg > -59.5 else "RMS -inf"
        self.screen.blit(self.font_xs.render(pk_str, True, AMBER), (box.x + 10, box.bottom - 20))
        rs = self.font_xs.render(rms_str, True, DIM)
        self.screen.blit(rs, (box.right - 10 - rs.get_width(), box.bottom - 20))

    def _render_timeline_and_footer(  # pylint: disable=too-many-locals,too-many-branches,too-many-statements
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

        # 1. Min-width-enforced clickable section pills aligned above timeline
        self._section_pill_rects.clear()
        n_sec = max(1, len(sections))
        min_pw = min(36, max(18, pills.width // max(1, n_sec) - 2))
        raw_widths = []
        for sec_item in sections:
            sec_dur = float(sec_item["end_sec"]) - float(sec_item["start_sec"])
            span_f = max(0.01, sec_dur / total_dur)
            raw_widths.append(max(min_pw, int(round(pills.width * span_f)) - 2))
        total_w = sum(raw_widths) + 2 * max(0, n_sec - 1)
        if total_w > pills.width and total_w > 0:
            scale = (pills.width - 2 * max(0, n_sec - 1)) / float(max(1, sum(raw_widths)))
            raw_widths = [max(16, int(math.floor(rw * scale))) for rw in raw_widths]

        cursor_x = pills.x
        mouse_pos = self.pg.mouse.get_pos()
        hovered_tip: tuple[Any, dict, int] | None = None
        for idx, (sec, pw) in enumerate(zip(sections, raw_widths)):
            if idx == n_sec - 1:
                pw = max(16, pills.right - cursor_x)
            pr = self.pg.Rect(cursor_x, pills.y, pw, pills.height)
            self._section_pill_rects.append((pr, idx))
            cursor_x = pr.right + 2

            is_cur = idx == sec_idx
            is_hov = pr.collidepoint(mouse_pos)
            if is_cur:
                fill = _scale_color(ACCENT, 0.28)
            else:
                fill = PANEL_ALT if is_hov else SECTION_SHADES[idx % 2]
            bcol = ACCENT if is_cur else (CYAN if is_hov else BORDER)
            self.pg.draw.rect(self.screen, fill, pr, border_radius=4)
            self.pg.draw.rect(self.screen, bcol, pr, 1, border_radius=4)

            lbl = _truncate_text(self.font_xs, f"{idx + 1}. {sec['name']}", pw - 6)
            if lbl:
                self.screen.blit(
                    self.font_xs.render(lbl, True, FG if (is_cur or is_hov) else DIM),
                    (pr.x + 3, pr.y + 4),
                )
            if is_hov:
                hovered_tip = (pr, sec, idx)

        # 2. Cached waveform timeline surface
        if self._timeline_surface is not None:
            self.screen.blit(self._timeline_surface, tl.topleft)

        # 3. Section / A-B loop overlay highlight + draggable A/B handles
        self._loop_handle_a_rect = None
        self._loop_handle_b_rect = None
        if self.deck.loop_enabled and self.deck.total > 0:
            lx0 = tl.x + int(tl.width * (self.deck.loop_start / float(self.deck.total)))
            lx1 = tl.x + int(tl.width * (self.deck.loop_end / float(self.deck.total)))
            lw = max(4, lx1 - lx0)
            loop_overlay = self.pg.Surface((lw, tl.height), self.pg.SRCALPHA)  # pylint: disable=no-member
            loop_overlay.fill((255, 196, 68, 42))
            self.screen.blit(loop_overlay, (lx0, tl.y))
            self.pg.draw.rect(self.screen, AMBER, (lx0, tl.y, lw, tl.height), 2)

            ha = self.pg.Rect(max(tl.x, lx0 - 6), tl.y, 12, 14)
            hb = self.pg.Rect(min(tl.right - 12, lx1 - 6), tl.y, 12, 14)
            self._loop_handle_a_rect = ha
            self._loop_handle_b_rect = hb
            self.pg.draw.rect(self.screen, AMBER, ha, border_radius=2)
            self.pg.draw.rect(self.screen, AMBER, hb, border_radius=2)
            self.screen.blit(self.font_xs.render("A", True, BG), (ha.x + 3, ha.y + 1))
            self.screen.blit(self.font_xs.render("B", True, BG), (hb.x + 3, hb.y + 1))

        # 4. Playhead progress bar + vertical cursor
        frac = min(1.0, sample / float(max(1, self.deck.total)))
        px = tl.x + int(round(tl.width * frac))
        self.pg.draw.rect(self.screen, ACCENT, (tl.x, tl.bottom - 4, max(0, px - tl.x), 4))
        self.pg.draw.line(self.screen, FG, (px, tl.y - 3), (px, tl.bottom + 3), 2)

        # 5. Single-line compact shortcut footer
        sb = self.layout.shortcuts_bar
        shortcuts = (
            "SPACE Play  |  ←/→ ±4  |  1-9 Section  |  L/A/B Loop  |  T Drawer  |  "
            "-/= Zoom  |  [/] Track  |  Shift/Ctrl+1-9 Mute/Solo  |  R Reload  |  Q Quit"
        )
        s_fit = _truncate_text(self.font_xs, shortcuts, sb.width)
        self.screen.blit(self.font_xs.render(s_fit, True, DIM), (sb.x, sb.y + 3))

        # 6. Hover tooltip above hovered section pill
        if hovered_tip is not None:
            pr, sec, idx = hovered_tip
            dur_s = max(0.0, float(sec["end_sec"]) - float(sec["start_sec"]))
            n_b = max(1, int(sec.get("end_bar", 1)) - int(sec.get("start_bar", 1)) + 1)
            t0_s = format_timestamp(float(sec["start_sec"]))
            t1_s = format_timestamp(float(sec["end_sec"]))
            tip_txt = f"{idx + 1}. {sec['name']}  ({t0_s}-{t1_s}, {n_b} bars / {dur_s:.0f}s)"
            tw = self.font_xs.size(tip_txt)[0] + 14
            tx = max(foot.x + 4, min(foot.right - tw - 4, pr.centerx - tw // 2))
            ty = max(4, pr.y - 24)
            tr = self.pg.Rect(tx, ty, tw, 20)
            self.pg.draw.rect(self.screen, (14, 16, 26), tr, border_radius=4)
            self.pg.draw.rect(self.screen, CYAN, tr, 1, border_radius=4)
            self.screen.blit(self.font_xs.render(tip_txt, True, FG), (tr.x + 7, tr.y + 4))

    # ------------------------------------------------------------------
    # Main Loop
    # ------------------------------------------------------------------

    def render_frame(self) -> None:
        """Render a single complete frame of the 5-Zone Studio Telemetry Deck."""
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
        self._render_macro_drawer(sample, frame_info, sec_idx)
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
