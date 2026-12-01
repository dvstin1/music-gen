# SPDX-License-Identifier: CC-BY-SA-4.0
# Copyright 2026 Dustin Massop
"""Sunlit Cruise config: 112 BPM, 152 bars (~5:26), F Major/Lydian & 7 track layers."""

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

TRACK_ID: str = "sunlit_cruise"
TRACK_TITLE: str = "Sunlit Cruise (112 BPM Synthwave)"

BPM: int = 112
BEATS_PER_BAR: int = 4
TOTAL_BARS: int = 152
ROOT_NOTE: str = "F"
SCALE: str = "major_lydian"

# Exact integer sample timing: 44100 * 60 / 112 == 23625 samples/beat, 94500 samples/bar
# 152 bars * 94500 == 14,364,000 samples == 325.7143s (~05:26)
SAMPLES_PER_BEAT: int = (SAMPLE_RATE * 60) // BPM
SAMPLES_PER_BAR: int = SAMPLES_PER_BEAT * BEATS_PER_BAR
TOTAL_SAMPLES: int = SAMPLES_PER_BAR * TOTAL_BARS
TOTAL_DURATION_SECONDS: float = TOTAL_SAMPLES / float(SAMPLE_RATE)

# 7 live-looper tracks: percussion, bass, and 5 interweaving melodic/harmonic layers
TRACK_NAMES: tuple[str, ...] = (
    "drums_synthwave",
    "synth_bass",
    "poly_chords",
    "arp_runner",
    "lead_melody",
    "bell_counter",
    "string_swell",
)

OUTPUT_DIR: Path = track_output_dir(TRACK_ID)
MASTER_OGG_PATH: Path = track_master_ogg(TRACK_ID)
ARRANGEMENT_MAP_PATH: Path = track_map_path(TRACK_ID)

# Bright, uplifting F Major / Lydian pitch lookup (F, G, A, Bb, B, C, D, E across octaves 1-6)
F_SUNLIT_SCALE: dict[str, float] = {
    **build_scale_table("F", "major", min_octave=1, max_octave=6, prefer_flats=True),
    **{f"B{oct_num}": note_to_freq(f"B{oct_num}") for oct_num in range(1, 7)},
}


def freq_of(note_name: str) -> float:
    """Resolve note frequency from F Major/Lydian table or general pitch helper."""
    if note_name in F_SUNLIT_SCALE:
        return F_SUNLIT_SCALE[note_name]
    return note_to_freq(note_name)


def step_to_sample(step: int, steps_per_bar: int = 16) -> int:
    """Convert a grid step offset to an exact integer sample offset within a bar."""
    return (step * SAMPLES_PER_BAR) // steps_per_bar


def bar_to_sample(bar_index: int) -> int:
    """Convert a 0-based bar index to exact starting sample."""
    return bar_index * SAMPLES_PER_BAR


def bar_to_seconds(bar_index: int) -> float:
    """Convert a 0-based bar index to exact timestamp in seconds."""
    return bar_to_sample(bar_index) / float(SAMPLE_RATE)


__all__ = [
    "ARRANGEMENT_MAP_PATH",
    "BEATS_PER_BAR",
    "BPM",
    "F_SUNLIT_SCALE",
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
