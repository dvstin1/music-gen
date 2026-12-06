# SPDX-License-Identifier: CC-BY-SA-4.0
# Copyright 2026 Dustin Massop
"""Cold Dominion config: 138 BPM, 156 bars (~271.3s / 04:31), D Phrygian/Locrian."""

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

TRACK_ID: str = "cold_dominion"
TRACK_TITLE: str = "Cold Dominion (138 BPM Dark Phonk)"

BPM: int = 138
BEATS_PER_BAR: int = 4
TOTAL_BARS: int = 156
ROOT_NOTE: str = "D"
SCALE: str = "phrygian_locrian"

# Exact integer timing: floor(44100 * 60 / 138) == 19173 samples/beat
SAMPLES_PER_BEAT: int = (SAMPLE_RATE * 60) // BPM  # 19173
SAMPLES_PER_BAR: int = SAMPLES_PER_BEAT * BEATS_PER_BAR  # 76692
TOTAL_SAMPLES: int = SAMPLES_PER_BAR * TOTAL_BARS  # 11,963,952
TOTAL_DURATION_SECONDS: float = TOTAL_SAMPLES / float(SAMPLE_RATE)  # ~271.29s / 04:31

# 6 live-looper / stem layers (plus combined stem_bass.ogg exported under --stems)
TRACK_NAMES: tuple[str, ...] = (
    "drums_surgical",
    "perc_industrial",
    "sub_chop",
    "synth_chop_bass",
    "thin_obsidian_lead",
    "gated_resin_pad",
)

OUTPUT_DIR: Path = track_output_dir(TRACK_ID)
MASTER_OGG_PATH: Path = track_master_ogg(TRACK_ID)
ARRANGEMENT_MAP_PATH: Path = track_map_path(TRACK_ID)

# D Phrygian + Locrian pitch table across octaves 0-6 (flats for Eb, Ab, Bb)
D_PHRYGIAN_LOCRIAN_SCALE: dict[str, float] = {
    **build_scale_table("D", "phrygian", min_octave=0, max_octave=6, prefer_flats=True),
    **build_scale_table("D", "phrygian_locrian", min_octave=0, max_octave=6, prefer_flats=True),
}

SCALE_PITCH_CLASSES: tuple[str, ...] = ("D", "Eb", "F", "G", "Ab", "A", "Bb", "C")

# 4-bar harmonic cycle: Dm(addb9) -> Ebmaj7#11 -> Bbmaj7 -> A7sus4(b9)
CHORD_PROGRESSION_4BAR: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("Dm(addb9)", ("D3", "Eb3", "F3", "A3")),
    ("Ebmaj7#11", ("Eb3", "G3", "A3", "D4")),
    ("Bbmaj7", ("Bb2", "D3", "F3", "A3")),
    ("A7sus4(b9)", ("A2", "Bb2", "D3", "G3")),
)


def build_harmony_track(total_bars: int = TOTAL_BARS) -> HarmonyTrack:
    """Build bar-indexed HarmonyTrack repeating the 4-bar D Phrygian/Locrian progression."""
    spans: list[tuple[int, int, str, tuple[str, ...]]] = []
    for bar_num in range(1, int(total_bars) + 1):
        ch_name, ch_notes = CHORD_PROGRESSION_4BAR[(bar_num - 1) % len(CHORD_PROGRESSION_4BAR)]
        spans.append((bar_num, bar_num, ch_name, ch_notes))
    return HarmonyTrack.from_progression(spans, SCALE_PITCH_CLASSES)


HARMONY_TRACK: HarmonyTrack = build_harmony_track(TOTAL_BARS)


def freq_of(note_name: str) -> float:
    """Resolve note frequency from D Phrygian/Locrian scale table or general pitch helper."""
    if note_name in D_PHRYGIAN_LOCRIAN_SCALE:
        return D_PHRYGIAN_LOCRIAN_SCALE[note_name]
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
    "D_PHRYGIAN_LOCRIAN_SCALE",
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
