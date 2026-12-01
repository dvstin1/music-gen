# SPDX-License-Identifier: CC-BY-SA-4.0
# Copyright 2026 Dustin Massop
"""Bird Bath config & exact analytical decelerating Risset rhythm engine."""

from __future__ import annotations

import math
from pathlib import Path

from config import (
    SAMPLE_RATE,
    build_scale_table,
    format_timestamp,
    note_to_freq,
    track_map_path,
    track_master_ogg,
    track_output_dir,
)

TRACK_ID: str = "bird_bath"
TRACK_TITLE: str = "Bird Bath (Decelerating Risset)"

# 3 min 30 sec (210 s) continuous composition
TOTAL_DURATION_SECONDS: float = 210.0
TOTAL_SAMPLES: int = int(round(TOTAL_DURATION_SECONDS * SAMPLE_RATE))

# Decelerating Risset curve: BPM(t) = BPM_HIGH * 2^(-((t % T_CYCLE) / T_CYCLE))
# Dips deeply down to a heavy, syrupy 58 BPM floor per cycle while preserving
# an exact 2:1 octave ratio (116 -> 58 BPM on 1x; 232 -> 116 BPM on 2x passing
# right through 145 BPM; 464 -> 232 on 4x; 58 -> 29 on 0.5x) so all 4 octave
# streams hand off with zero tempo jump and exact integer bar counts (2, 4, 8, 16).
BPM_HIGH: float = 116.0
BPM_LOW: float = 58.0
CYCLE_BEATS: float = 16.0
T_CYCLE: float = (CYCLE_BEATS * 120.0 * math.log(2.0)) / BPM_HIGH
TOTAL_CYCLES: int = int(math.ceil(TOTAL_DURATION_SECONDS / T_CYCLE))

# 4 octave-spaced Risset layers: 0.5x (m=-1), 1x (m=0), 2x (m=1), 4x (m=2)
RISSET_OCTAVE_INDICES: tuple[int, ...] = (-1, 0, 1, 2)
RISSET_LAYER_RATES: tuple[float, ...] = (0.5, 1.0, 2.0, 4.0)

# Wistful F Natural Minor / Dorian pitch set (F, G, Ab, Bb, C, Db, D, Eb) — no Gb or B
ROOT_NOTE: str = "F"
SCALE: str = "natural_minor"
F_MINOR_SCALE: dict[str, float] = {
    **build_scale_table("F", "natural_minor", min_octave=0, max_octave=6, prefer_flats=True),
    **build_scale_table("F", "dorian", min_octave=0, max_octave=6, prefer_flats=True),
}

TRACK_NAMES: tuple[str, ...] = (
    "risset_drums",
    "bass_drum",
    "synth_bass",
    "lead_synth",
    "pluck_counter",
    "harmony_pad",
)

OUTPUT_DIR: Path = track_output_dir(TRACK_ID)
MASTER_OGG_PATH: Path = track_master_ogg(TRACK_ID)
ARRANGEMENT_MAP_PATH: Path = track_map_path(TRACK_ID)


def cycle_progress(t_sec: float) -> tuple[int, float]:
    """Return (0-based cycle_index, normalized progress u in [0, 1)) for time t_sec."""
    t_clamped = max(0.0, float(t_sec))
    cycle_idx = int(math.floor(t_clamped / T_CYCLE))
    u = (t_clamped - cycle_idx * T_CYCLE) / T_CYCLE
    return cycle_idx, u


def bpm_at(t_sec: float) -> float:
    """Return instantaneous decelerating tempo BPM(t) = BPM_HIGH * 2^(-((t % T_CYCLE) / T_CYCLE))."""
    _, u = cycle_progress(t_sec)
    return BPM_HIGH * (2.0 ** (-u))


def phase_at(t_sec: float) -> float:
    """Exact analytical musical phase integral phi(t) = integral_0^t (BPM(tau)/60) dtau."""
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
    """Inverted raised-cosine spectral/amplitude window for decelerating Risset layers."""
    pos = (float(octave_index) + 2.0 - float(u)) / 4.0
    if pos <= 0.0 or pos >= 1.0:
        return 0.0
    return 0.5 * (1.0 - math.cos(2.0 * math.pi * pos))


def freq_of(note_name: str) -> float:
    """Resolve note frequency from F Natural Minor / Dorian table or general pitch helper."""
    if note_name in F_MINOR_SCALE:
        return F_MINOR_SCALE[note_name]
    return note_to_freq(note_name)


__all__ = [
    "ARRANGEMENT_MAP_PATH",
    "BPM_HIGH",
    "BPM_LOW",
    "CYCLE_BEATS",
    "F_MINOR_SCALE",
    "MASTER_OGG_PATH",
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
