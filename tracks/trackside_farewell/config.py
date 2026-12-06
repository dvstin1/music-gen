# SPDX-License-Identifier: CC-BY-SA-4.0
# Copyright 2026 Dustin Massop
"""Trackside Farewell config: 108 BPM, 81 bars (180.00s exact), F Major/D Dorian -> D Blues."""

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
from groovebox import HarmonyTrack

TRACK_ID: str = "trackside_farewell"
TRACK_TITLE: str = "Trackside Farewell (108 BPM Jazz-Fusion / Texas Blues Tribute)"

BPM: float = 108.0
BEATS_PER_BAR: int = 4
TOTAL_BARS: int = 81
ROOT_NOTE: str = "F"
SCALE: str = "major"

# Exact integer sample timing (zero floating-point drift):
#   SAMPLES_PER_BEAT = (44100 * 60) // 108 == 24,500 samples/beat
#   SAMPLES_PER_BAR  = 24,500 * 4          == 98,000 samples/bar
#   TOTAL_SAMPLES    = 98,000 * 81         == 7,938,000 samples == 180.0000s (03:00 exact)
SAMPLES_PER_BEAT: int = (SAMPLE_RATE * 60) // int(BPM)
SAMPLES_PER_BAR: int = SAMPLES_PER_BEAT * BEATS_PER_BAR
TOTAL_SAMPLES: int = SAMPLES_PER_BAR * TOTAL_BARS
TOTAL_DURATION_SECONDS: float = TOTAL_SAMPLES / float(SAMPLE_RATE)

# 7 distinct layers (plus combined stem_bass.ogg exported on --stems)
TRACK_NAMES: tuple[str, ...] = (
    "drums_groove",
    "sub_bass",
    "mid_bass",
    "rhodes_keys",
    "brass_strings",
    "srv_lead_guitar",
    "nylon_guitar",
)

OUTPUT_DIR: Path = track_output_dir(TRACK_ID)
MASTER_OGG_PATH: Path = track_master_ogg(TRACK_ID)
ARRANGEMENT_MAP_PATH: Path = track_map_path(TRACK_ID)

# Full F Major / D Dorian + D Blues / Mixolydian pitch table across octaves 1-6
SCALE_TABLE: dict[str, float] = build_scale_table(
    "F", "major", min_octave=1, max_octave=6, prefer_flats=True
)
for _oct in range(1, 7):
    for _extra in ("F#", "Gb", "Ab", "G#", "C#", "Db", "Eb", "B"):
        SCALE_TABLE[f"{_extra}{_oct}"] = note_to_freq(f"{_extra}{_oct}")

# Clean, warm Yacht-Soul / F Major Pentatonic chord voicings (no dissonant 9th/cluster clashes)
FUSION_VOICINGS: dict[str, tuple[str, ...]] = {
    "Fmaj7": ("F3", "A3", "C4", "E4"),
    "Dm7": ("D3", "F3", "A3", "C4"),
    "Bbmaj7": ("Bb2", "D3", "F3", "A3"),
    "Csus4": ("C3", "F3", "G3", "C4"),
    "C": ("C3", "E3", "G3", "C4"),
    "Gm7": ("G3", "Bb3", "D4", "F4"),
    "Am7": ("A3", "C4", "E4", "G4"),
    "F": ("F2", "C3", "F3", "A3", "C4", "F4"),
}

# Gritty D Blues / Mixolydian chord voicings for Section B (Trackside Adrenaline)
BLUES_VOICINGS: dict[str, tuple[str, ...]] = {
    "D7#9": ("D3", "F#3", "C4", "F4", "A4"),
    "G9": ("G3", "B3", "D4", "F4", "A4"),
    "A7#9": ("A3", "C#4", "G4", "C5"),
    "A7": ("A3", "C#4", "E4", "G4"),
    "D7": ("D3", "F#3", "A3", "C4"),
}

ALL_VOICINGS: dict[str, tuple[str, ...]] = {**FUSION_VOICINGS, **BLUES_VOICINGS}

# Bass root notes per chord symbol (sub fundamental octave 1-2)
CHORD_BASS_ROOTS: dict[str, str] = {
    "Fmaj7": "F1",
    "Dm7": "D2",
    "Bbmaj7": "Bb1",
    "Csus4": "C2",
    "C": "C2",
    "Gm7": "G1",
    "Am7": "A1",
    "F": "F1",
    "D7#9": "D2",
    "G9": "G1",
    "A7#9": "A1",
    "A7": "A1",
    "D7": "D2",
}

# Bar-by-bar 81-bar harmonic roadmap (1-based bar indices 1..81):
#   Intro (1-11):   Warm Yacht-Soul Fmaj7 -> Dm7 -> Bbmaj7 -> Csus4 / C
#   A1 (12-25):     Catchy 4-bar F Major Pentatonic Yacht-Soul cycles
#   Bridge (26-38): Rising pentatonic anticipation (C->D->F->G->A) pivoting on A7 -> D Blues
#   B (39-59):      21 bars of Stevie Ray Vaughan Texas D Blues / Mixolydian resolving cleanly on D7
#   A2 (60-72):     Triumphant golden-hour return of the 4-bar Fmaj7 -> Dm7 -> Bbmaj7 -> Csus4 / C hook
#   C (73-81):      Fade-out (73-74) -> solo nylon echoing the 4-bar hook -> open F - C - A - F home
BAR_CHORD_PROGRESSION: tuple[str, ...] = (
    # Intro: Morning at the Shop (Bars 1-11, 11 bars)
    "Fmaj7",
    "Dm7",
    "Bbmaj7",
    "Csus4",
    "Fmaj7",
    "Dm7",
    "Bbmaj7",
    "C",
    "Fmaj7",
    "Bbmaj7",
    "C",
    # Section A1: The Shop & Van (Bars 12-25, 14 bars)
    "Fmaj7",
    "Dm7",
    "Bbmaj7",
    "Csus4",
    "Fmaj7",
    "Dm7",
    "Bbmaj7",
    "C",
    "Fmaj7",
    "Dm7",
    "Bbmaj7",
    "Csus4",
    "Fmaj7",
    "C",
    # Bridge: Highway to the Circuit (Bars 26-38, 13 bars)
    "Bbmaj7",
    "C",
    "Dm7",
    "Fmaj7",
    "Bbmaj7",
    "C",
    "Am7",
    "Dm7",
    "Gm7",
    "Am7",
    "Bbmaj7",
    "Csus4",
    "A7",
    # Section B: Trackside Adrenaline — D Blues / Mixolydian (Bars 39-59, 21 bars)
    "D7#9",
    "D7#9",
    "D7#9",
    "D7",
    "G9",
    "G9",
    "D7#9",
    "D7",
    "A7#9",
    "G9",
    "D7#9",
    "A7#9",
    "D7#9",
    "D7#9",
    "G9",
    "G9",
    "D7#9",
    "A7",
    "G9",
    "D7",
    "D7",
    # Section A2: Golden-Hour Paddock (Bars 60-72, 13 bars)
    "Fmaj7",
    "Dm7",
    "Bbmaj7",
    "Csus4",
    "Fmaj7",
    "Dm7",
    "Bbmaj7",
    "C",
    "Fmaj7",
    "Dm7",
    "Bbmaj7",
    "Csus4",
    "C",
    # Section C: Retirement Outro (Bars 73-81, 9 bars)
    "Fmaj7",
    "Bbmaj7",
    "Fmaj7",
    "Dm7",
    "Bbmaj7",
    "Csus4",
    "Fmaj7",
    "Bbmaj7",
    "F",
)

assert len(BAR_CHORD_PROGRESSION) == TOTAL_BARS


def chord_name_at(bar_num: int) -> str:
    """Return the chord symbol for 1-based bar_num (clamped to 1..TOTAL_BARS)."""
    idx = max(0, min(TOTAL_BARS - 1, int(bar_num) - 1))
    return BAR_CHORD_PROGRESSION[idx]


def chord_notes_at(bar_num: int) -> tuple[str, ...]:
    """Return the chord note names for 1-based bar_num."""
    return ALL_VOICINGS[chord_name_at(bar_num)]


def bass_root_at(bar_num: int) -> str:
    """Return the sub-bass root note name for 1-based bar_num."""
    return CHORD_BASS_ROOTS[chord_name_at(bar_num)]


def build_harmony_track() -> HarmonyTrack:
    """Build the 81-bar HarmonyTrack covering F Major/D Dorian and D Blues/Mixolydian."""
    scale_notes = ("F", "G", "A", "Bb", "C", "D", "E", "F#", "Ab", "B", "C#")
    spans: list[tuple[int, int, str, tuple[str, ...]]] = []
    for bar_num in range(1, TOTAL_BARS + 1):
        cname = chord_name_at(bar_num)
        spans.append((bar_num, bar_num, cname, ALL_VOICINGS[cname]))
    return HarmonyTrack.from_progression(spans, scale_notes)


HARMONY_TRACK: HarmonyTrack = build_harmony_track()


def freq_of(note_name: str) -> float:
    """Resolve note frequency from the track scale table or general helper."""
    if note_name in SCALE_TABLE:
        return SCALE_TABLE[note_name]
    return note_to_freq(note_name)


def step_to_sample(step: int, steps_per_bar: int = 16) -> int:
    """Convert a grid step offset to exact integer sample within a bar."""
    return (int(step) * SAMPLES_PER_BAR) // int(steps_per_bar)


def step_duration_s(steps: float, steps_per_bar: int = 16) -> float:
    """Convert a fractional step span into exact duration in seconds."""
    return (float(steps) * SAMPLES_PER_BAR) / float(steps_per_bar * SAMPLE_RATE)


def bar_to_sample(bar_index: int) -> int:
    """Convert a 0-based bar index to exact starting sample."""
    return int(bar_index) * SAMPLES_PER_BAR


def bar_to_seconds(bar_index: int) -> float:
    """Convert a 0-based bar index to exact timestamp in seconds."""
    return bar_to_sample(bar_index) / float(SAMPLE_RATE)


__all__ = [
    "ALL_VOICINGS",
    "ARRANGEMENT_MAP_PATH",
    "BAR_CHORD_PROGRESSION",
    "BEATS_PER_BAR",
    "BLUES_VOICINGS",
    "BPM",
    "CHORD_BASS_ROOTS",
    "FUSION_VOICINGS",
    "HARMONY_TRACK",
    "MASTER_OGG_PATH",
    "OUTPUT_DIR",
    "ROOT_NOTE",
    "SAMPLE_RATE",
    "SAMPLES_PER_BAR",
    "SAMPLES_PER_BEAT",
    "SCALE",
    "SCALE_TABLE",
    "TOTAL_BARS",
    "TOTAL_DURATION_SECONDS",
    "TOTAL_SAMPLES",
    "TRACK_ID",
    "TRACK_NAMES",
    "TRACK_TITLE",
    "bar_to_sample",
    "bar_to_seconds",
    "bass_root_at",
    "build_harmony_track",
    "chord_name_at",
    "chord_notes_at",
    "format_timestamp",
    "freq_of",
    "midi_to_freq",
    "note_to_freq",
    "note_to_midi",
    "step_duration_s",
    "step_to_sample",
]
