# SPDX-License-Identifier: CC-BY-SA-4.0
# Copyright 2026 Dustin Massop
"""Pacific Meadow config: 112 BPM, 96 bars (~205.71s / 03:25), F Lydian / Dorian."""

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
TRACK_TITLE: str = "Pacific Meadow (112 BPM Synth-Driven Electronica)"

BPM: int = 112
BEATS_PER_BAR: int = 4
TOTAL_BARS: int = 96
SWING: float = 0.56
ROOT_NOTE: str = "F"
SCALE: str = "lydian"

# Exact integer timing: (44100 * 60) // 112 == 23625 samples/beat (zero remainder)
SAMPLES_PER_BEAT: int = (SAMPLE_RATE * 60) // BPM  # 23625
SAMPLES_PER_BAR: int = SAMPLES_PER_BEAT * BEATS_PER_BAR  # 94500
TOTAL_SAMPLES: int = TOTAL_BARS * SAMPLES_PER_BAR  # 9,072,000
TOTAL_DURATION_SECONDS: float = TOTAL_SAMPLES / float(SAMPLE_RATE)  # ~205.71s (03:25)

# 7 layers (plus combined stem_bass.ogg exported under --stems)
TRACK_NAMES: tuple[str, ...] = (
    "drums_groove",
    "perc_air",
    "sub_bass",
    "groove_bass",
    "synth_lead",
    "arp_synth",
    "meadow_pads",
)

OUTPUT_DIR: Path = track_output_dir(TRACK_NAME)
MASTER_OGG_PATH: Path = track_master_ogg(TRACK_NAME)
ARRANGEMENT_MAP_PATH: Path = track_map_path(TRACK_NAME)

# F Lydian (F, G, A, B, C, D, E) and F Dorian (F, G, Ab, Bb, C, D, Eb) pitch tables
F_LYDIAN_SCALE: dict[str, float] = {
    f"{pc}{oct_n}": note_to_freq(f"{pc}{oct_n}")
    for oct_n in range(1, 7)
    for pc in ("F", "G", "A", "B", "C", "D", "E")
}
F_DORIAN_SCALE: dict[str, float] = build_scale_table(
    "F", "dorian", min_octave=1, max_octave=6, prefer_flats=True
)

SCALE_PITCH_CLASSES: tuple[str, ...] = ("F", "G", "A", "B", "C", "D", "E")

# 8-bar F Lydian / Dorian progression:
#   A: Fmaj9 -> Em7 -> Dbmaj7#11 -> Eb6/9
#   B: Bbmaj7 -> Am7 -> Gm9 -> Csus4
PROGRESSION_A_4BAR: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("Fmaj9", ("F3", "A3", "C4", "E4", "G4")),
    ("Em7", ("E3", "G3", "B3", "D4", "A4")),
    ("Dbmaj7#11", ("Db3", "F3", "Ab3", "C4", "G4")),
    ("Eb6/9", ("Eb3", "G3", "Bb3", "C4", "F4")),
)

PROGRESSION_B_4BAR: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("Bbmaj7", ("Bb2", "D3", "F3", "A3", "C4")),
    ("Am7", ("A2", "C3", "E3", "G3", "D4")),
    ("Gm9", ("G2", "Bb2", "D3", "F3", "A3")),
    ("Csus4", ("C3", "F3", "G3", "Bb3", "D4")),
)

CHORD_PROGRESSION_8BAR: tuple[tuple[str, tuple[str, ...]], ...] = (
    PROGRESSION_A_4BAR + PROGRESSION_B_4BAR
)

BASS_ROOTS_8BAR: tuple[str, ...] = ("F1", "E1", "Db2", "Eb2", "Bb1", "A1", "G1", "C2")
BASS_FIFTHS_8BAR: tuple[str, ...] = ("C2", "B1", "Ab1", "Bb1", "F2", "E2", "D2", "G1")


def build_harmony_track(total_bars: int = TOTAL_BARS) -> HarmonyTrack:
    """Build bar-indexed HarmonyTrack cycling the 8-bar F Lydian / Dorian progression."""
    spans: list[tuple[int, int, str, tuple[str, ...]]] = []
    for bar_num in range(1, int(total_bars) + 1):
        ch_name, ch_notes = CHORD_PROGRESSION_8BAR[(bar_num - 1) % len(CHORD_PROGRESSION_8BAR)]
        spans.append((bar_num, bar_num, ch_name, ch_notes))
    return HarmonyTrack.from_progression(spans, SCALE_PITCH_CLASSES)


HARMONY_TRACK: HarmonyTrack = build_harmony_track(TOTAL_BARS)


def freq_of(note_name: str) -> float:
    """Resolve note frequency from F Lydian / Dorian scale tables or general pitch helper."""
    if note_name in F_LYDIAN_SCALE:
        return F_LYDIAN_SCALE[note_name]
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
    "F_LYDIAN_SCALE",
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
