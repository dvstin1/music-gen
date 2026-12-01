# SPDX-License-Identifier: CC-BY-SA-4.0
# Copyright 2026 Dustin Massop
"""Agro Phonk config: 140 BPM, 48 bars (~82.3s), C# Phrygian/Minor, exact integer grid."""

from __future__ import annotations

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

TRACK_ID: str = "agro_phonk"
TRACK_TITLE: str = "Agro Phonk (140 BPM Aggressive Phonk)"

BPM: int = 140
BEATS_PER_BAR: int = 4
TOTAL_BARS: int = 48  # Three 16-bar blocks = 48 bars (~82.29 seconds)
ROOT_NOTE: str = "C#"
SCALE: str = "phrygian"

# Exact integer timing: 44100 * 60 / 140 == 18900.0 samples/beat (zero drift!)
SAMPLES_PER_BEAT: int = (SAMPLE_RATE * 60) // BPM
SAMPLES_PER_BAR: int = SAMPLES_PER_BEAT * BEATS_PER_BAR
TOTAL_SAMPLES: int = SAMPLES_PER_BAR * TOTAL_BARS
TOTAL_DURATION_SECONDS: float = TOTAL_SAMPLES / float(SAMPLE_RATE)

# Chorus hook pitch-shift & time-compression factor: +4 semitones == 1.25992x speed
CHORUS_PITCH_SEMITONES: float = 4.0
CHORUS_SPEED_FACTOR: float = 2.0 ** (CHORUS_PITCH_SEMITONES / 12.0)

# 6 live-looper / stem tracks
TRACK_NAMES: tuple[str, ...] = (
    "drums_phonk",
    "reese_bass",
    "grunge_cowbell",
    "beepy_glitch",
    "buzzy_porta",
    "chorus_hook",
)

OUTPUT_DIR: Path = track_output_dir(TRACK_ID)
MASTER_OGG_PATH: Path = track_master_ogg(TRACK_ID)
ARRANGEMENT_MAP_PATH: Path = track_map_path(TRACK_ID)

# C# Phrygian + Natural Minor lookup table across octaves 0-6 (sharps)
CSHARP_PHRYGIAN_SCALE: dict[str, float] = {
    **build_scale_table("C#", "natural_minor", min_octave=0, max_octave=6, prefer_flats=False),
    **build_scale_table("C#", "phrygian", min_octave=0, max_octave=6, prefer_flats=False),
}


def freq_of(note_name: str) -> float:
    """Resolve note frequency from C# Phrygian/Minor table or general pitch helper."""
    if note_name in CSHARP_PHRYGIAN_SCALE:
        return CSHARP_PHRYGIAN_SCALE[note_name]
    return note_to_freq(note_name)


def step_to_sample(step: int, steps_per_bar: int = 16) -> int:
    """Convert a grid step offset to an exact integer sample position."""
    return (step * SAMPLES_PER_BAR) // steps_per_bar


def bar_to_sample(bar_index: int) -> int:
    """Convert a 0-based bar index to its exact starting sample."""
    return bar_index * SAMPLES_PER_BAR


def bar_to_seconds(bar_index: int) -> float:
    """Convert a 0-based bar index to its exact timestamp in seconds."""
    return bar_to_sample(bar_index) / float(SAMPLE_RATE)


__all__ = [
    "ARRANGEMENT_MAP_PATH",
    "BEATS_PER_BAR",
    "BPM",
    "CHORUS_PITCH_SEMITONES",
    "CHORUS_SPEED_FACTOR",
    "CSHARP_PHRYGIAN_SCALE",
    "MASTER_OGG_PATH",
    "OUTPUT_DIR",
    "ROOT_NOTE",
    "SAMPLE_RATE",
    "SAMPLES_PER_BAR",
    "SAMPLES_PER_BEAT",
    "SCALE",
    "TOTAL_BARS",
    "TOTAL_DURATION_SECONDS",
    "TOTAL_SAMPLES",
    "TRACK_ID",
    "TRACK_NAMES",
    "TRACK_TITLE",
    "bar_to_sample",
    "bar_to_seconds",
    "format_timestamp",
    "freq_of",
    "step_to_sample",
]
