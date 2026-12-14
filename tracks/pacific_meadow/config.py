# SPDX-License-Identifier: CC-BY-SA-4.0
# Copyright 2026 Dustin Massop
"""Pacific Meadow config: 102 BPM, 96 bars (~225.88s / 03:46), F Dorian / Mixolydian."""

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

TRACK_NAME: str = "pacific_meadow"
TRACK_ID: str = TRACK_NAME
TRACK_TITLE: str = "Pacific Meadow (102 BPM Ambient Electronica)"

BPM: int = 102
BEATS_PER_BAR: int = 4
TOTAL_BARS: int = 96
SWING: float = 0.55
ROOT_NOTE: str = "F"
SCALE: str = "dorian"

# Exact integer timing: floor(44100 * 60 / 102) == 25941 samples/beat
SAMPLES_PER_BEAT: int = (SAMPLE_RATE * 60) // BPM  # 25941
SAMPLES_PER_BAR: int = SAMPLES_PER_BEAT * BEATS_PER_BAR  # 103764
TOTAL_SAMPLES: int = TOTAL_BARS * SAMPLES_PER_BAR  # 9,961,344
TOTAL_DURATION_SECONDS: float = TOTAL_SAMPLES / float(SAMPLE_RATE)  # ~225.88s (~03:46)

# 7 layers (plus combined stem_bass.ogg exported under --stems)
TRACK_NAMES: tuple[str, ...] = (
    "drums_ambient",
    "perc_foliage",
    "sub_bass",
    "warm_mid_bass",
    "kalimba_lead",
    "bell_response",
    "meadow_pads",
)

OUTPUT_DIR: Path = track_output_dir(TRACK_NAME)
MASTER_OGG_PATH: Path = track_master_ogg(TRACK_NAME)
ARRANGEMENT_MAP_PATH: Path = track_map_path(TRACK_NAME)

# F Dorian pitch table across octaves 1-6 (F, G, Ab, Bb, C, D, Eb)
F_DORIAN_SCALE: dict[str, float] = build_scale_table(
    "F", "dorian", min_octave=1, max_octave=6, prefer_flats=True
)
# F Mixolydian color tones across octaves 1-6 (F, G, A, Bb, C, D, Eb)
F_MIXOLYDIAN_SCALE: dict[str, float] = {
    f"{pc}{oct_n}": note_to_freq(f"{pc}{oct_n}")
    for oct_n in range(1, 7)
    for pc in ("F", "G", "A", "Bb", "C", "D", "Eb")
}

SCALE_PITCH_CLASSES: tuple[str, ...] = ("F", "G", "Ab", "Bb", "C", "D", "Eb")

# 8-bar harmonic cycle combining Progression A & Progression B:
#   A: Fm9 -> Bb13 -> Dbmaj7 -> Eb6/9
#   B: Abmaj7 -> Gm7 -> Fm9 -> Csus4
PROGRESSION_A_4BAR: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("Fm9", ("F3", "Ab3", "C4", "Eb4", "G4")),
    ("Bb13", ("Bb2", "D3", "Ab3", "C4", "G4")),
    ("Dbmaj7", ("Db3", "F3", "Ab3", "C4", "Eb4")),
    ("Eb6/9", ("Eb3", "G3", "Bb3", "C4", "F4")),
)

PROGRESSION_B_4BAR: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("Abmaj7", ("Ab2", "C3", "Eb3", "G3", "Bb3")),
    ("Gm7", ("G2", "Bb2", "D3", "F3", "C4")),
    ("Fm9", ("F2", "Ab2", "C3", "Eb3", "G3")),
    ("Csus4", ("C3", "F3", "G3", "Bb3", "Eb4")),
)

CHORD_PROGRESSION_8BAR: tuple[tuple[str, tuple[str, ...]], ...] = (
    PROGRESSION_A_4BAR + PROGRESSION_B_4BAR
)

BASS_ROOTS_8BAR: tuple[str, ...] = ("F1", "Bb1", "Db2", "Eb2", "Ab1", "G1", "F1", "C2")
BASS_FIFTHS_8BAR: tuple[str, ...] = ("C2", "F2", "Ab1", "Bb1", "Eb2", "D2", "C2", "G1")


def build_harmony_track(total_bars: int = TOTAL_BARS) -> HarmonyTrack:
    """Build bar-indexed HarmonyTrack cycling Fm9->Bb13->Dbmaj7->Eb6/9 & Abmaj7->Gm7->Fm9->Csus4."""
    spans: list[tuple[int, int, str, tuple[str, ...]]] = []
    for bar_num in range(1, int(total_bars) + 1):
        ch_name, ch_notes = CHORD_PROGRESSION_8BAR[(bar_num - 1) % len(CHORD_PROGRESSION_8BAR)]
        spans.append((bar_num, bar_num, ch_name, ch_notes))
    return HarmonyTrack.from_progression(spans, SCALE_PITCH_CLASSES)


HARMONY_TRACK: HarmonyTrack = build_harmony_track(TOTAL_BARS)


def freq_of(note_name: str) -> float:
    """Resolve note frequency from F Dorian / Mixolydian scale tables or general pitch helper."""
    if note_name in F_DORIAN_SCALE:
        return F_DORIAN_SCALE[note_name]
    if note_name in F_MIXOLYDIAN_SCALE:
        return F_MIXOLYDIAN_SCALE[note_name]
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
    "F_MIXOLYDIAN_SCALE",
    "HARMONY_TRACK",
    "MASTER_OGG_PATH",
    "OUTPUT_DIR",
    "PROGRESSION_A_4BAR",
    "PROGRESSION_B_4BAR",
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
    "TRACK_NAME",
    "TRACK_NAMES",
    "TRACK_TITLE",
    "bar_to_sample",
    "bar_to_seconds",
    "build_harmony_track",
    "format_timestamp",
    "freq_of",
    "step_to_sample",
]
