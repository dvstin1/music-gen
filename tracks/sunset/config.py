# SPDX-License-Identifier: CC-BY-SA-4.0
# Copyright 2026 Dustin Massop
"""Sunset track: 130 BPM F natural minor drift / Brazilian phonk configuration."""

from __future__ import annotations

from pathlib import Path

from config import (
    SAMPLE_RATE,
    build_scale_table,
    format_timestamp,
    midi_to_freq,
    note_to_freq,
    note_to_midi,
    track_map_path,
    track_master_ogg,
    track_output_dir,
)

TRACK_ID: str = "sunset"
TRACK_TITLE: str = "Sunset (Drift / Brazilian Phonk)"

BPM: int = 130
BEATS_PER_BAR: int = 4
TOTAL_BARS: int = 160
ROOT_NOTE: str = "F"
SCALE: str = "natural_minor"

# Strict integer sample-accurate timing constants
SAMPLES_PER_BEAT: int = int(SAMPLE_RATE * 60 / BPM)
SAMPLES_PER_BAR: int = SAMPLES_PER_BEAT * BEATS_PER_BAR
TOTAL_SAMPLES: int = SAMPLES_PER_BAR * TOTAL_BARS
TOTAL_DURATION_SECONDS: float = TOTAL_SAMPLES / SAMPLE_RATE

TRACK_NAMES: tuple[str, ...] = (
    "kick_snare",
    "perc_hats",
    "bass_808",
    "cowbell_lead",
    "atmosphere_arp",
)

OUTPUT_DIR: Path = track_output_dir(TRACK_ID)
MASTER_OGG_PATH: Path = track_master_ogg(TRACK_ID)
ARRANGEMENT_MAP_PATH: Path = track_map_path(TRACK_ID)

F_MINOR_NOTES: tuple[str, ...] = ("F", "G", "Ab", "Bb", "C", "Db", "Eb")
F_MINOR_SCALE: dict[str, float] = build_scale_table(
    ROOT_NOTE, SCALE, min_octave=1, max_octave=6, prefer_flats=True
)


def scale_freq(degree: int, octave: int = 4) -> float:
    """Return frequency for a 1-indexed F natural minor scale degree at the given octave."""
    zero_based = degree - 1
    octave_shift, idx = divmod(zero_based, len(F_MINOR_NOTES))
    note = F_MINOR_NOTES[idx]
    target_octave = octave + octave_shift
    key = f"{note}{target_octave}"
    if key in F_MINOR_SCALE:
        return F_MINOR_SCALE[key]
    return note_to_freq(key)


def step_to_sample(step: int, steps_per_bar: int = 16) -> int:
    """Convert a grid step offset to an exact integer sample position without drift."""
    return (step * SAMPLES_PER_BAR) // steps_per_bar


def bar_to_sample(bar_index: int) -> int:
    """Convert a 0-based bar index to its exact starting sample."""
    return bar_index * SAMPLES_PER_BAR


def bar_to_seconds(bar_index: int) -> float:
    """Convert a 0-based bar index to its exact timestamp in seconds."""
    return bar_to_sample(bar_index) / SAMPLE_RATE


def seconds_to_bar(seconds: float) -> int:
    """Convert a timestamp in seconds to a 1-based bar number clamped to [1, TOTAL_BARS]."""
    sample = int(max(0.0, seconds) * SAMPLE_RATE)
    bar_one_based = (sample // SAMPLES_PER_BAR) + 1
    return max(1, min(TOTAL_BARS, bar_one_based))


__all__ = [
    "ARRANGEMENT_MAP_PATH",
    "BEATS_PER_BAR",
    "BPM",
    "F_MINOR_NOTES",
    "F_MINOR_SCALE",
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
    "midi_to_freq",
    "note_to_freq",
    "note_to_midi",
    "scale_freq",
    "seconds_to_bar",
    "step_to_sample",
]
