# SPDX-License-Identifier: CC-BY-SA-4.0
# Copyright 2026 Dustin Massop
"""Boreal Night Watch config: 82 BPM, 92 bars (~269.27s / 04:29), F Dorian / Minor lo-fi."""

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
from groovebox import HarmonyTrack

TRACK_ID: str = "boreal_night_watch"
TRACK_TITLE: str = "Boreal Night Watch (82 BPM Late-Night Lo-Fi)"

BPM: int = 82
BEATS_PER_BAR: int = 4
TOTAL_BARS: int = 92
ROOT_NOTE: str = "F"
SCALE: str = "dorian"
SWING: float = 0.58

# Exact integer timing: floor(44100 * 60 / 82) == 32268 samples/beat
SAMPLES_PER_BEAT: int = (SAMPLE_RATE * 60) // BPM  # 32268
SAMPLES_PER_BAR: int = SAMPLES_PER_BEAT * BEATS_PER_BAR  # 129072
TOTAL_SAMPLES: int = SAMPLES_PER_BAR * TOTAL_BARS  # 11,874,624
TOTAL_DURATION_SECONDS: float = TOTAL_SAMPLES / float(SAMPLE_RATE)  # ~269.27s / 04:29

# 6 layers (plus stem_bass.ogg = sub_bass + mid_bass under --stems)
TRACK_NAMES: tuple[str, ...] = (
    "drums_lofi",
    "sub_bass",
    "mid_bass",
    "rhodes_chords",
    "wistful_lead",
    "forest_night_air",
)

OUTPUT_DIR: Path = track_output_dir(TRACK_ID)
MASTER_OGG_PATH: Path = track_master_ogg(TRACK_ID)
ARRANGEMENT_MAP_PATH: Path = track_map_path(TRACK_ID)

F_DORIAN_SCALE: dict[str, float] = build_scale_table(
    "F", "dorian", min_octave=1, max_octave=6, prefer_flats=True
)
SCALE_PITCH_CLASSES: tuple[str, ...] = ("F", "G", "Ab", "Bb", "C", "D", "Eb")

# 8-bar cycle: Fm9 -> Bb13 -> Dbmaj7 -> C7alt, then Abmaj7 -> Gm7 -> Fm9 -> Eb6/9
CHORD_PROGRESSION_8BAR: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("Fm9", ("F3", "Ab3", "C4", "Eb4", "G4")),
    ("Bb13", ("Ab3", "D4", "F4", "G4")),
    ("Dbmaj7", ("F3", "Ab3", "C4", "Eb4")),
    ("C7alt", ("E3", "Bb3", "Db4", "Ab4")),
    ("Abmaj7", ("Ab3", "C4", "Eb4", "G4")),
    ("Gm7", ("G3", "Bb3", "D4", "F4")),
    ("Fm9", ("F3", "Ab3", "C4", "Eb4", "G4")),
    ("Eb6/9", ("G3", "Bb3", "C4", "F4")),
)

# Bass roots per bar (all below 115 Hz): F2 Bb1 Db2 C2 | Ab1 G1 F2 Eb2
BASS_ROOTS_8BAR: tuple[str, ...] = ("F2", "Bb1", "Db2", "C2", "Ab1", "G1", "F2", "Eb2")
BASS_FIFTHS_8BAR: tuple[str, ...] = ("C2", "F2", "Ab1", "G1", "Eb2", "D2", "C2", "Bb1")


def build_harmony_track(total_bars: int = TOTAL_BARS) -> HarmonyTrack:
    """Build bar-indexed HarmonyTrack repeating the 8-bar F Dorian cycle."""
    spans: list[tuple[int, int, str, tuple[str, ...]]] = []
    for bar_num in range(1, int(total_bars) + 1):
        ch_name, ch_notes = CHORD_PROGRESSION_8BAR[(bar_num - 1) % len(CHORD_PROGRESSION_8BAR)]
        spans.append((bar_num, bar_num, ch_name, ch_notes))
    return HarmonyTrack.from_progression(spans, SCALE_PITCH_CLASSES)


HARMONY_TRACK: HarmonyTrack = build_harmony_track(TOTAL_BARS)


def freq_of(note_name: str) -> float:
    """Resolve note frequency from the F Dorian table or the general pitch helper."""
    if note_name in F_DORIAN_SCALE:
        return F_DORIAN_SCALE[note_name]
    return note_to_freq(note_name)


def step_to_sample(step: int, steps_per_bar: int = 16) -> int:
    """Convert an integer grid step offset to an exact integer sample position."""
    return (int(step) * SAMPLES_PER_BAR) // int(steps_per_bar)


def bar_to_sample(bar_index: int) -> int:
    """Convert a 0-based bar index to its exact starting sample."""
    return int(bar_index) * SAMPLES_PER_BAR


def bar_to_seconds(bar_index: int) -> float:
    """Convert a 0-based bar index to its exact timestamp in seconds."""
    return bar_to_sample(bar_index) / float(SAMPLE_RATE)


__all__ = [
    "ARRANGEMENT_MAP_PATH",
    "BASS_FIFTHS_8BAR",
    "BASS_ROOTS_8BAR",
    "BEATS_PER_BAR",
    "BPM",
    "CHORD_PROGRESSION_8BAR",
    "F_DORIAN_SCALE",
    "HARMONY_TRACK",
    "MASTER_OGG_PATH",
    "OUTPUT_DIR",
    "ROOT_NOTE",
    "SAMPLE_RATE",
    "SAMPLES_PER_BAR",
    "SAMPLES_PER_BEAT",
    "SCALE",
    "SCALE_PITCH_CLASSES",
    "SWING",
    "TOTAL_BARS",
    "TOTAL_DURATION_SECONDS",
    "TOTAL_SAMPLES",
    "TRACK_ID",
    "TRACK_NAMES",
    "TRACK_TITLE",
    "bar_to_sample",
    "bar_to_seconds",
    "build_harmony_track",
    "format_timestamp",
    "freq_of",
    "step_to_sample",
]
