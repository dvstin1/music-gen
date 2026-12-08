# SPDX-License-Identifier: CC-BY-SA-4.0
# Copyright 2026 Dustin Massop
"""Obsidian Dune config: 116 BPM, 112 bars (~231.72s / 03:52), D Dorian / Suspended Modal."""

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

TRACK_ID: str = "obsidian_dune"
TRACK_TITLE: str = "Obsidian Dune (116 BPM Ambient-Industrial / IDM)"

BPM: int = 116
BEATS_PER_BAR: int = 4
TOTAL_BARS: int = 112
ROOT_NOTE: str = "D"
SCALE: str = "dorian"

# Exact integer timing: floor(44100 * 60 / 116) == 22810 samples/beat
SAMPLES_PER_BEAT: int = (SAMPLE_RATE * 60) // BPM  # 22810
SAMPLES_PER_BAR: int = SAMPLES_PER_BEAT * BEATS_PER_BAR  # 91240
TOTAL_SAMPLES: int = SAMPLES_PER_BAR * TOTAL_BARS  # 10,218,880
TOTAL_DURATION_SECONDS: float = TOTAL_SAMPLES / float(SAMPLE_RATE)  # ~231.72s / 03:52

# 6 layers (plus stem_bass.ogg exported under --stems mapped to didgeridoo_sub)
TRACK_NAMES: tuple[str, ...] = (
    "drums_idm",
    "perc_mineral",
    "didgeridoo_sub",
    "kalimba_motif",
    "granular_clouds",
    "industrial_air",
)

OUTPUT_DIR: Path = track_output_dir(TRACK_ID)
MASTER_OGG_PATH: Path = track_master_ogg(TRACK_ID)
ARRANGEMENT_MAP_PATH: Path = track_map_path(TRACK_ID)

# D Dorian pitch table across octaves 1-6 (D, E, F, G, A, B, C)
D_DORIAN_SCALE: dict[str, float] = build_scale_table(
    "D", "dorian", min_octave=1, max_octave=6, prefer_flats=False
)

SCALE_PITCH_CLASSES: tuple[str, ...] = ("D", "E", "F", "G", "A", "B", "C")

# 4-bar D Dorian / Suspended Modal cycle over D pedal: D -> C/D -> Am7/D -> Gsus2/D
CHORD_PROGRESSION_4BAR: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("D", ("D3", "F3", "A3", "E4")),
    ("C/D", ("D3", "C4", "E4", "G4")),
    ("Am7/D", ("D3", "A3", "C4", "E4", "G4")),
    ("Gsus2/D", ("D3", "G3", "A3", "D4")),
)


def build_harmony_track(total_bars: int = TOTAL_BARS) -> HarmonyTrack:
    """Build bar-indexed HarmonyTrack repeating D -> C/D -> Am7/D -> Gsus2/D."""
    spans: list[tuple[int, int, str, tuple[str, ...]]] = []
    for bar_num in range(1, int(total_bars) + 1):
        ch_name, ch_notes = CHORD_PROGRESSION_4BAR[(bar_num - 1) % len(CHORD_PROGRESSION_4BAR)]
        spans.append((bar_num, bar_num, ch_name, ch_notes))
    return HarmonyTrack.from_progression(spans, SCALE_PITCH_CLASSES)


HARMONY_TRACK: HarmonyTrack = build_harmony_track(TOTAL_BARS)


def freq_of(note_name: str) -> float:
    """Resolve note frequency from D Dorian scale table or general pitch helper."""
    if note_name in D_DORIAN_SCALE:
        return D_DORIAN_SCALE[note_name]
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
    "BEATS_PER_BAR",
    "BPM",
    "CHORD_PROGRESSION_4BAR",
    "D_DORIAN_SCALE",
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
    "TRACK_NAMES",
    "TRACK_TITLE",
    "bar_to_sample",
    "bar_to_seconds",
    "build_harmony_track",
    "format_timestamp",
    "freq_of",
    "step_to_sample",
]
