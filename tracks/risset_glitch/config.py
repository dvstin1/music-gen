# copyright 2026 Dustin Massop, License: GPLv2
"""Risset Glitch track config & exact analytical Risset accelerando rhythm engine."""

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
TRACK_TITLE: str = "Risset Glitch (Perpetual Accelerando)"

# 3 min 30 sec (210 s) continuous composition
TOTAL_DURATION_SECONDS: float = 210.0
TOTAL_SAMPLES: int = int(round(TOTAL_DURATION_SECONDS * SAMPLE_RATE))

# Risset accelerando curve: BPM(t) = 75 * 2^((t % T_CYCLE) / T_CYCLE)
# Choosing CYCLE_BEATS = 16 gives T_CYCLE = 16 * 60 * ln(2) / 75 ~= 8.8723 s,
# so all 4 octave layers (0.5x, 1x, 2x, 4x) complete exact integer bar counts
# (2, 4, 8, 16 bars) at every cycle wrap for 100% seamless phase handoff.
BASE_BPM: float = 75.0
MAX_BPM: float = 150.0
CYCLE_BEATS: float = 16.0
T_CYCLE: float = (CYCLE_BEATS * 60.0 * math.log(2.0)) / BASE_BPM
TOTAL_CYCLES: int = int(math.ceil(TOTAL_DURATION_SECONDS / T_CYCLE))

# 4 octave-spaced Risset layers: 0.5x (m=-1), 1x (m=0), 2x (m=1), 4x (m=2)
RISSET_OCTAVE_INDICES: tuple[int, ...] = (-1, 0, 1, 2)
RISSET_LAYER_RATES: tuple[float, ...] = (0.5, 1.0, 2.0, 4.0)

ROOT_NOTE: str = "D"
SCALE: str = "dorian"
D_DORIAN_SCALE: dict[str, float] = build_scale_table(
    ROOT_NOTE, SCALE, min_octave=1, max_octave=6, prefer_flats=False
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
    """Return instantaneous Risset base tempo BPM(t) = 75 * 2^((t % T_CYCLE) / T_CYCLE)."""
    _, u = cycle_progress(t_sec)
    return BASE_BPM * (2.0 ** u)


def phase_at(t_sec: float) -> float:
    """Exact analytical musical phase integral phi(t) = integral_0^t (BPM(tau)/60) dtau."""
    cycle_idx, u = cycle_progress(t_sec)
    return CYCLE_BEATS * (cycle_idx + (2.0 ** u) - 1.0)


def time_for_phase(phi_beats: float) -> float:
    """Exact analytical inverse t(phi) mapping cumulative beats to timestamp in seconds."""
    phi = max(0.0, float(phi_beats))
    cycle_idx = int(math.floor(phi / CYCLE_BEATS))
    rem = (phi - cycle_idx * CYCLE_BEATS) / CYCLE_BEATS
    u = math.log2(1.0 + rem)
    return (cycle_idx + u) * T_CYCLE


def risset_octave_weight(octave_index: int, u: float) -> float:
    """Raised-cosine spectral/amplitude window across the 4 octave layers (m in {-1,0,1,2}).

    Properties:
    - m=-1 at u=0 -> 0.0 (fades in smoothly from silence)
    - m=2  at u=1 -> 0.0 (fades out cleanly before wrapping)
    - Continuous handoff: W(m, 1) == W(m + 1, 0)
    - Constant total energy: sum_{m=-1..2} W(m, u) == 2.0 for all u in [0, 1)
    """
    pos = (float(octave_index) + 1.0 + float(u)) / 4.0
    if pos <= 0.0 or pos >= 1.0:
        return 0.0
    return 0.5 * (1.0 - math.cos(2.0 * math.pi * pos))


def freq_of(note_name: str) -> float:
    """Resolve note frequency from D Dorian lookup table or general pitch helper."""
    if note_name in D_DORIAN_SCALE:
        return D_DORIAN_SCALE[note_name]
    return note_to_freq(note_name)


__all__ = [
    "ARRANGEMENT_MAP_PATH",
    "BASE_BPM",
    "CYCLE_BEATS",
    "D_DORIAN_SCALE",
    "MASTER_WAV_PATH",
    "MAX_BPM",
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
