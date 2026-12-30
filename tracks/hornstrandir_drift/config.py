# SPDX-License-Identifier: CC-BY-SA-4.0
# Copyright 2026 Dustin Massop
"""Hornstrandir Drift config: 140 BPM (half-time 70 BPM), 120 bars (03:26), Eb Major / C Minor."""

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

TRACK_NAME: str = "hornstrandir_drift"
TRACK_ID: str = TRACK_NAME
TRACK_TITLE: str = "Hornstrandir Drift (140 BPM Arctic Future Bass)"

BPM: int = 140
BEATS_PER_BAR: int = 4
TOTAL_BARS: int = 120
ROOT_NOTE: str = "Eb"
SCALE: str = "major"

# Exact integer timing: (44100 * 60) // 140 == 18900 samples/beat (zero remainder)
SAMPLES_PER_BEAT: int = (SAMPLE_RATE * 60) // BPM  # 18900
SAMPLES_PER_BAR: int = SAMPLES_PER_BEAT * BEATS_PER_BAR  # 75600
TOTAL_SAMPLES: int = TOTAL_BARS * SAMPLES_PER_BAR  # 9,072,000
TOTAL_DURATION_SECONDS: float = TOTAL_SAMPLES / float(SAMPLE_RATE)  # 205.7143s (03:26)

# 6 distinct stems
TRACK_NAMES: tuple[str, ...] = (
    "drums",
    "sub_bass",
    "supersaws",
    "plucks",
    "lead",
    "ambience",
)

OUTPUT_DIR: Path = track_output_dir(TRACK_NAME)
MASTER_OGG_PATH: Path = track_master_ogg(TRACK_NAME)
ARRANGEMENT_MAP_PATH: Path = track_map_path(TRACK_NAME)

# E-flat Major / C Natural Minor pitch table: Eb, F, G, Ab, Bb, C, D
EB_MAJOR_SCALE: dict[str, float] = build_scale_table(
    "Eb", "major", min_octave=1, max_octave=6, prefer_flats=True
)
SCALE_PITCH_CLASSES: tuple[str, ...] = ("Eb", "F", "G", "Ab", "Bb", "C", "D")

# Luminous 4-bar Arctic Future Bass progression (IVmaj9 -> V6 -> vi9 -> Imaj7)
# Voiced cleanly to avoid close-register minor-2nd rubs across reverb/delay tails
CHORD_PROGRESSION_4BAR: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("Abmaj9", ("Ab2", "Eb3", "G3", "Bb3", "C4", "Eb4")),
    ("Bb6", ("Bb2", "F3", "G3", "Bb3", "D4", "F4")),
    ("Cm9", ("C3", "G3", "Bb3", "D4", "Eb4", "G4")),
    ("Ebmaj7", ("Eb3", "Bb3", "D4", "G4", "Bb4")),
)

# Strictly mono < 120 Hz sub-bass roots (51.9 Hz, 58.3 Hz, 65.4 Hz, 77.8 Hz)
BASS_ROOTS_4BAR: tuple[str, ...] = ("Ab1", "Bb1", "C2", "Eb2")


def build_harmony_track(total_bars: int = TOTAL_BARS) -> HarmonyTrack:
    """Build 120-bar HarmonyTrack locked to Eb Major / C Natural Minor."""
    spans: list[tuple[int, int, str, tuple[str, ...]]] = []
    for bar_num in range(1, int(total_bars) + 1):
        ch_name, ch_notes = CHORD_PROGRESSION_4BAR[(bar_num - 1) % 4]
        spans.append((bar_num, bar_num, ch_name, ch_notes))
    return HarmonyTrack.from_progression(spans, SCALE_PITCH_CLASSES)


HARMONY_TRACK: HarmonyTrack = build_harmony_track(TOTAL_BARS)


def freq_of(note_name: str) -> float:
    """Resolve note frequency from Eb Major scale table or general pitch helper."""
    if note_name in EB_MAJOR_SCALE:
        return EB_MAJOR_SCALE[note_name]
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
    "BASS_ROOTS_4BAR",
    "BEATS_PER_BAR",
    "BPM",
    "CHORD_PROGRESSION_4BAR",
    "EB_MAJOR_SCALE",
    "HARMONY_TRACK",
    "MASTER_OGG_PATH",
    "OUTPUT_DIR",
    "ROOT_NOTE",
    "SAMPLE_RATE",
    "SAMPLES_PER_BAR",
    "SAMPLES_PER_BEAT",
    "SCALE",
    "SCALE_PITCH_CLASSES",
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
