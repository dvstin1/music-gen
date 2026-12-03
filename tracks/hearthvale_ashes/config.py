# SPDX-License-Identifier: CC-BY-SA-4.0
# Copyright 2026 Dustin Massop
"""Hearthvale Ashes config: 74 BPM, 38 bars (02:03), G Minor/Phrygian ruined village theme."""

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

TRACK_ID: str = "hearthvale_ashes"
TRACK_TITLE: str = "Hearthvale Ashes (Act II - 74 BPM Ruined Village Theme)"

BPM: int = 74
BEATS_PER_BAR: int = 4
TOTAL_BARS: int = 38
ROOT_NOTE: str = "G"
SCALE: str = "phrygian"

# Exact integer sample timing:
#   SAMPLES_PER_BEAT = (44100 * 60) // 74 == 35756 samples/beat
#   SAMPLES_PER_BAR  = 35756 * 4 == 143024 samples/bar
#   TOTAL_SAMPLES    = 143024 * 38 == 5,434,912 samples == 123.2406s (02:03)
SAMPLES_PER_BEAT: int = (SAMPLE_RATE * 60) // BPM
SAMPLES_PER_BAR: int = SAMPLES_PER_BEAT * BEATS_PER_BAR
TOTAL_SAMPLES: int = SAMPLES_PER_BAR * TOTAL_BARS
TOTAL_DURATION_SECONDS: float = TOTAL_SAMPLES / float(SAMPLE_RATE)

# 6 haunting Act II ruined-village layers (plus stem_bass.ogg on --stems)
TRACK_NAMES: tuple[str, ...] = (
    "music_box_lead",
    "mournful_woodwind",
    "ash_strings",
    "ember_bass",
    "ruin_timpani",
    "wind_embers",
)

OUTPUT_DIR: Path = track_output_dir(TRACK_ID)
MASTER_OGG_PATH: Path = track_master_ogg(TRACK_ID)
ARRANGEMENT_MAP_PATH: Path = track_map_path(TRACK_ID)

# G Phrygian / Minor pitch lookup across octaves 1-6 (includes both Phrygian Ab & minor 9th A)
G_MINOR_PHRYGIAN_SCALE: dict[str, float] = build_scale_table(
    "G", "phrygian", min_octave=1, max_octave=6, prefer_flats=True
)
for _oct in range(1, 7):
    G_MINOR_PHRYGIAN_SCALE[f"A{_oct}"] = note_to_freq(f"A{_oct}")

# Tragic 8-bar transformation: Gm9 -> Ebmaj7 -> Cm7 -> Abmaj7 -> D7sus4 -> Gm
CHORD_VOICINGS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("Gm9", ("G2", "Bb2", "D3", "F3", "A3")),
    ("Gm9", ("G2", "D3", "F3", "A3", "Bb3")),
    ("Ebmaj7", ("Eb2", "Bb2", "D3", "G3", "Bb3")),
    ("Cm7", ("C2", "G2", "Bb2", "Eb3", "G3")),
    ("Abmaj7", ("Ab2", "Eb3", "G3", "C4", "Eb4")),
    ("D7sus4", ("D2", "A2", "C3", "G3", "D4")),
    ("Gm", ("G2", "Bb2", "D3", "G3", "Bb3")),
    ("Gm", ("G2", "D3", "G3", "Bb3")),
)

# Deep low-cello / sub pedal roots anchoring grief without rhythmic bounce
BASS_ROOTS: tuple[str, ...] = ("G1", "G1", "Eb1", "C2", "Ab1", "D2", "G1", "G1")


def build_harmony_track() -> HarmonyTrack:
    """Build the 38-bar G Minor / Phrygian HarmonyTrack locking every layer cleanly."""
    scale_notes = ("G", "Ab", "A", "Bb", "C", "D", "Eb", "F")
    spans: list[tuple[int, int, str, tuple[str, ...]]] = []
    for bar_num in range(1, TOTAL_BARS + 1):
        chord_idx = (bar_num - 1) % len(CHORD_VOICINGS)
        chord_name, chord_notes = CHORD_VOICINGS[chord_idx]
        spans.append((bar_num, bar_num, chord_name, chord_notes))
    return HarmonyTrack.from_progression(spans, scale_notes)


HARMONY_TRACK: HarmonyTrack = build_harmony_track()


def freq_of(note_name: str) -> float:
    """Resolve note frequency from G Minor/Phrygian scale table or general helper."""
    if note_name in G_MINOR_PHRYGIAN_SCALE:
        return G_MINOR_PHRYGIAN_SCALE[note_name]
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
    "ARRANGEMENT_MAP_PATH",
    "BASS_ROOTS",
    "BEATS_PER_BAR",
    "BPM",
    "CHORD_VOICINGS",
    "G_MINOR_PHRYGIAN_SCALE",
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
    "TRACK_NAMES",
    "TRACK_TITLE",
    "bar_to_sample",
    "bar_to_seconds",
    "build_harmony_track",
    "format_timestamp",
    "freq_of",
    "midi_to_freq",
    "note_to_freq",
    "note_to_midi",
    "step_duration_s",
    "step_to_sample",
]
