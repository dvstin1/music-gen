# copyright 2026 Dustin Massop, License: GPLv2
"""Risset Glitch config & exact analytical decelerating Risset rhythm engine."""

from __future__ import annotations

import math
from pathlib import Path

from config import (
    SAMPLE_RATE,
    build_scale_table,
    format_timestamp,
    note_to_freq,
    track_map_path,
    track_master_wav,
    track_output_dir,
)

TRACK_ID: str = "risset_glitch"
TRACK_TITLE: str = "Risset Glitch (Perpetual Deceleration)"

# 3 min 30 sec (210 s) continuous composition
TOTAL_DURATION_SECONDS: float = 210.0
TOTAL_SAMPLES: int = int(round(TOTAL_DURATION_SECONDS * SAMPLE_RATE))

# Decelerating Risset curve: BPM(t) = BPM_HIGH * 2^(-((t % T_CYCLE) / T_CYCLE))
# Ramps smoothly downward from 150 BPM -> 75 BPM per cycle, then wraps seamlessly.
# Choosing CYCLE_BEATS = 16 gives T_CYCLE = 16 * 120 * ln(2) / 150 ~= 8.8723 s,
# so all 4 octave layers (0.5x, 1x, 2x, 4x) complete exact integer bar counts
# (2, 4, 8, 16 bars) at every cycle wrap for 100% seamless phase handoff.
BPM_HIGH: float = 150.0
BPM_LOW: float = 75.0
CYCLE_BEATS: float = 16.0
T_CYCLE: float = (CYCLE_BEATS * 120.0 * math.log(2.0)) / BPM_HIGH
TOTAL_CYCLES: int = int(math.ceil(TOTAL_DURATION_SECONDS / T_CYCLE))

# 4 octave-spaced Risset layers: 0.5x (m=-1), 1x (m=0), 2x (m=1), 4x (m=2)
RISSET_OCTAVE_INDICES: tuple[int, ...] = (-1, 0, 1, 2)
RISSET_LAYER_RATES: tuple[float, ...] = (0.5, 1.0, 2.0, 4.0)

# Dark, tense F Phrygian / Locrian pitch set (F, Gb, Ab, Bb, B, C, Db, Eb)
ROOT_NOTE: str = "F"
SCALE: str = "phrygian_locrian"
F_DARK_SCALE: dict[str, float] = build_scale_table(
    ROOT_NOTE, SCALE, min_octave=1, max_octave=6, prefer_flats=True
)

TRACK_NAMES: tuple[str, ...] = (
    "risset_drums",
    "bass_drum",
    "synth_bass",
    "lead_synth",
    "pluck_counter",
    "harmony_pad",
)

OUTPUT_DIR: Path = track_output_dir(TRACK_ID)
MASTER_WAV_PATH: Path = track_master_wav(TRACK_ID)
ARRANGEMENT_MAP_PATH: Path = track_map_path(TRACK_ID)


def cycle_progress(t_sec: float) -> tuple[int, float]:
    """Return (0-based cycle_index, normalized progress u in [0, 1)) for time t_sec."""
    t_clamped = max(0.0, float(t_sec))
    cycle_idx = int(math.floor(t_clamped / T_CYCLE))
    u = (t_clamped - cycle_idx * T_CYCLE) / T_CYCLE
    return cycle_idx, u


def bpm_at(t_sec: float) -> float:
    """Return instantaneous decelerating tempo BPM(t) = 150 * 2^(-((t % T_CYCLE) / T_CYCLE))."""
    _, u = cycle_progress(t_sec)
    return BPM_HIGH * (2.0 ** (-u))


def phase_at(t_sec: float) -> float:
    """Exact analytical musical phase integral phi(t) = integral_0^t (BPM(tau)/60) dtau.

    For BPM(tau) = BPM_HIGH * 2^(-u) with CYCLE_BEATS = 16:
        phi(t) = CYCLE_BEATS * (k + 2 * (1 - 2^(-u)))
    """
    cycle_idx, u = cycle_progress(t_sec)
    return CYCLE_BEATS * (cycle_idx + 2.0 * (1.0 - (2.0 ** (-u))))


def time_for_phase(phi_beats: float) -> float:
    """Exact analytical inverse t(phi) mapping cumulative beats to timestamp in seconds."""
    phi = max(0.0, float(phi_beats))
    cycle_idx = int(math.floor(phi / CYCLE_BEATS))
    rem = (phi - cycle_idx * CYCLE_BEATS) / CYCLE_BEATS
    u = -math.log2(max(1e-12, 1.0 - 0.5 * rem))
    return (cycle_idx + u) * T_CYCLE


def risset_octave_weight(octave_index: int, u: float) -> float:
    """Inverted raised-cosine spectral/amplitude window for decelerating Risset layers.

    As u progresses 0 -> 1, each layer m slows down by one octave:
    - m=2  (4x) at u=0 (600 BPM)  -> 0.0 (fades IN transparently at top)
    - m=-1 (0.5x) at u=1 (37.5 BPM) -> 0.0 (fades OUT smoothly at bottom)
    - Continuous downward handoff: W(m, 1) == W(m - 1, 0)
    - Constant total energy: sum_{m=-1..2} W(m, u) == 2.0 for all u in [0, 1)
    """
    pos = (float(octave_index) + 2.0 - float(u)) / 4.0
    if pos <= 0.0 or pos >= 1.0:
        return 0.0
    return 0.5 * (1.0 - math.cos(2.0 * math.pi * pos))


def freq_of(note_name: str) -> float:
    """Resolve note frequency from F Phrygian/Locrian table or general pitch helper."""
    if note_name in F_DARK_SCALE:
        return F_DARK_SCALE[note_name]
    return note_to_freq(note_name)


__all__ = [
    "ARRANGEMENT_MAP_PATH",
    "BPM_HIGH",
    "BPM_LOW",
    "CYCLE_BEATS",
    "F_DARK_SCALE",
    "MASTER_WAV_PATH",
    "OUTPUT_DIR",
    "RISSET_LAYER_RATES",
    "RISSET_OCTAVE_INDICES",
    "ROOT_NOTE",
    "SAMPLE_RATE",
    "SCALE",
    "T_CYCLE",
    "TOTAL_CYCLES",
    "TOTAL_DURATION_SECONDS",
    "TOTAL_SAMPLES",
    "TRACK_ID",
    "TRACK_NAMES",
    "TRACK_TITLE",
    "bpm_at",
    "cycle_progress",
    "format_timestamp",
    "freq_of",
    "phase_at",
    "risset_octave_weight",
    "time_for_phase",
]
