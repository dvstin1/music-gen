# SPDX-License-Identifier: CC-BY-SA-4.0
# Copyright 2026 Dustin Massop
"""Evening Bike Ride config: 96 BPM, 96 bars (4:00), 58% swing grid & D Minor/Dorian."""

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

TRACK_ID: str = "evening_bike_ride"
TRACK_TITLE: str = "Evening Bike Ride (96 BPM Nocturnal)"

BPM: int = 96
BEATS_PER_BAR: int = 4
TOTAL_BARS: int = 96
SWING_RATIO: float = 0.58  # 58% laid-back 16th-note shuffle swing
ROOT_NOTE: str = "D"
SCALE: str = "dorian"

# Swappable chord layer texture: "strings", "marimba", "80s_synth", or "hybrid"
VALID_CHORD_STYLES: tuple[str, ...] = ("strings", "marimba", "80s_synth", "hybrid")
CHORD_STYLE: str = "hybrid"

# Exact integer sample timing: 44100 * 60 * 4 / 96 == 110250 samples/bar -> exact 240.000s (4:00)
SAMPLES_PER_BAR: int = int(round(SAMPLE_RATE * 60.0 * BEATS_PER_BAR / BPM))
SAMPLES_PER_BEAT: int = SAMPLES_PER_BAR // BEATS_PER_BAR
TOTAL_SAMPLES: int = SAMPLES_PER_BAR * TOTAL_BARS
TOTAL_DURATION_SECONDS: float = TOTAL_SAMPLES / float(SAMPLE_RATE)

# 6 live-looper tracks for chill_groove
TRACK_NAMES: tuple[str, ...] = (
    "drums_12bit",
    "sub_bass",
    "mid_bass",
    "epiano_chords",
    "lead_synth",
    "bell_arp",
)

OUTPUT_DIR: Path = track_output_dir(TRACK_ID)
MASTER_OGG_PATH: Path = track_master_ogg(TRACK_ID)
ARRANGEMENT_MAP_PATH: Path = track_map_path(TRACK_ID)

# D Minor / Dorian combined lookup table (D, E, F, G, A, Bb, B, C) across octaves 1-6
D_CHILL_SCALE: dict[str, float] = {
    **build_scale_table("D", "natural_minor", min_octave=1, max_octave=6, prefer_flats=True),
    **build_scale_table("D", "dorian", min_octave=1, max_octave=6, prefer_flats=False),
}


def freq_of(note_name: str) -> float:
    """Resolve note frequency from D Minor/Dorian table or general pitch helper."""
    if note_name in D_CHILL_SCALE:
        return D_CHILL_SCALE[note_name]
    return note_to_freq(note_name)


def step_to_sample(step: int, steps_per_bar: int = 16, swing: float = 0.0) -> int:
    """Convert a grid step offset to exact integer sample with optional 16th shuffle swing."""
    if steps_per_bar == 16 and swing > 0.5 and (step % 2 == 1):
        pair_idx = step // 2
        return int(round((pair_idx + swing) * SAMPLES_PER_BAR / 8.0))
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
    "CHORD_STYLE",
    "D_CHILL_SCALE",
    "MASTER_OGG_PATH",
    "OUTPUT_DIR",
    "ROOT_NOTE",
    "SAMPLE_RATE",
    "SAMPLES_PER_BAR",
    "SAMPLES_PER_BEAT",
    "SCALE",
    "SWING_RATIO",
    "TOTAL_BARS",
    "TOTAL_DURATION_SECONDS",
    "TOTAL_SAMPLES",
    "TRACK_ID",
    "TRACK_NAMES",
    "TRACK_TITLE",
    "VALID_CHORD_STYLES",
    "bar_to_sample",
    "bar_to_seconds",
    "format_timestamp",
    "freq_of",
    "step_to_sample",
]
