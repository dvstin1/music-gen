# SPDX-License-Identifier: CC-BY-SA-4.0
# Copyright 2026 Dustin Massop
"""Serra Breaker config: 136 BPM, 78 bars (137.64s / 02:18), D minor / Phrygian."""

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

TRACK_ID: str = "serra_breaker"
TRACK_NAME: str = "serra_breaker"
TRACK_TITLE: str = "Serra Breaker (136 BPM Brazilian Phonk x Big-Beat)"

BPM: int = 136
BEATS_PER_BAR: int = 4
TOTAL_BARS: int = 78
ROOT_NOTE: str = "D"
SCALE: str = "natural_minor"

# Exact integer sample timing:
#   SAMPLES_PER_BEAT = (44100 * 60) // 136 == 19455 samples/beat
#   SAMPLES_PER_BAR  = 19455 * 4 == 77820 samples/bar
#   TOTAL_SAMPLES    = 77820 * 78 == 6,069,960 samples == 137.6408s (~02:18)
SAMPLES_PER_BEAT: int = (SAMPLE_RATE * 60) // BPM
SAMPLES_PER_BAR: int = SAMPLES_PER_BEAT * BEATS_PER_BAR
TOTAL_SAMPLES: int = SAMPLES_PER_BAR * TOTAL_BARS
TOTAL_DURATION_SECONDS: float = TOTAL_SAMPLES / float(SAMPLE_RATE)

# 8 distinct stems exported under --stems
TRACK_NAMES: tuple[str, ...] = (
    "drums",
    "sub_bass",
    "neuro_bass",
    "c7_piano",
    "horn_open",
    "horn_stopped",
    "vocal_chops",
    "fx_risers",
)

OUTPUT_DIR: Path = track_output_dir(TRACK_ID)
MASTER_OGG_PATH: Path = track_master_ogg(TRACK_ID)
ARRANGEMENT_MAP_PATH: Path = track_map_path(TRACK_ID)

# D minor with Phrygian b2 (Eb) tension accents for Brazilian phonk edge
D_MINOR_NOTES: tuple[str, ...] = ("D", "E", "F", "G", "A", "Bb", "C")
D_PHRYGIAN_NOTES: tuple[str, ...] = ("D", "Eb", "F", "G", "A", "Bb", "C")
D_MINOR_SCALE: dict[str, float] = build_scale_table(
    "D", "natural_minor", min_octave=1, max_octave=6, prefer_flats=True
)
D_PHRYGIAN_SCALE: dict[str, float] = build_scale_table(
    "D", "phrygian", min_octave=1, max_octave=6, prefer_flats=True
)

# 4-bar chord cycle: Dm9 -> Bbmaj7 -> Gm7 -> Eb/A7sus4 (Phrygian tension turnaround)
CHORD_PROGRESSION_MAIN: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("Dm9", ("D3", "F3", "A3", "C4", "E4")),
    ("Bbmaj7", ("Bb2", "D3", "F3", "A3", "D4")),
    ("Gm7", ("G2", "Bb2", "D3", "F3", "A3")),
    ("A7(b9)", ("A2", "C#3", "E3", "G3", "Bb3")),
)

CHORD_PROGRESSION_PHRYGIAN: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("Dm", ("D3", "F3", "A3", "D4")),
    ("Bbmaj7", ("Bb2", "D3", "F3", "A3")),
    ("Gm7", ("G2", "Bb2", "D3", "F3")),
    ("Ebmaj7#11", ("Eb2", "G2", "Bb2", "D3", "A3")),
)

# Strictly sub-register bass roots (< 120 Hz mono core)
BASS_ROOTS_MAIN: tuple[str, ...] = ("D1", "Bb1", "G1", "A1")
BASS_ROOTS_PHRYGIAN: tuple[str, ...] = ("D1", "Bb1", "G1", "Eb1")


def is_phrygian_bar(bar_index: int) -> bool:
    """Return True on Verse A & Peak tension turnaround bars (0-based bar_index)."""
    return (16 <= bar_index < 32) or (64 <= bar_index < 72)


def build_harmony_track() -> HarmonyTrack:
    """Build the 78-bar D minor / Phrygian-tinged HarmonyTrack."""
    spans: list[tuple[int, int, str, tuple[str, ...]]] = []
    for bar_idx in range(TOTAL_BARS):
        bar_num = bar_idx + 1
        prog = (
            CHORD_PROGRESSION_PHRYGIAN
            if is_phrygian_bar(bar_idx)
            else CHORD_PROGRESSION_MAIN
        )
        cname, cnotes = prog[bar_idx % len(prog)]
        spans.append((bar_num, bar_num, cname, cnotes))
    return HarmonyTrack.from_progression(spans, D_MINOR_NOTES)


HARMONY_TRACK: HarmonyTrack = build_harmony_track()


def freq_of(note_name: str) -> float:
    """Resolve note frequency from D minor / Phrygian tables or general pitch helper."""
    if note_name in D_MINOR_SCALE:
        return D_MINOR_SCALE[note_name]
    if note_name in D_PHRYGIAN_SCALE:
        return D_PHRYGIAN_SCALE[note_name]
    return note_to_freq(note_name)


def step_to_sample(step: int, steps_per_bar: int = 16) -> int:
    """Convert an integer grid step offset to exact integer sample within a bar."""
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
    "ARRANGEMENT_MAP_PATH",
    "BASS_ROOTS_MAIN",
    "BASS_ROOTS_PHRYGIAN",
    "BEATS_PER_BAR",
    "BPM",
    "CHORD_PROGRESSION_MAIN",
    "CHORD_PROGRESSION_PHRYGIAN",
    "D_MINOR_NOTES",
    "D_MINOR_SCALE",
    "D_PHRYGIAN_NOTES",
    "D_PHRYGIAN_SCALE",
    "HARMONY_TRACK",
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
    "TRACK_NAME",
    "TRACK_NAMES",
    "TRACK_TITLE",
    "bar_to_sample",
    "bar_to_seconds",
    "build_harmony_track",
    "format_timestamp",
    "freq_of",
    "is_phrygian_bar",
    "midi_to_freq",
    "note_to_freq",
    "note_to_midi",
    "step_duration_s",
    "step_to_sample",
]
