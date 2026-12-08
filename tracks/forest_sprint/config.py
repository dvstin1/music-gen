# SPDX-License-Identifier: CC-BY-SA-4.0
# Copyright 2026 Dustin Massop
"""Forest Sprint config: 148 BPM, 144 bars (~233.51s / 03:53), D Major / Mixolydian."""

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

TRACK_ID: str = "forest_sprint"
TRACK_TITLE: str = "Forest Sprint (148 BPM Upbeat Chiptune)"

BPM: int = 148
BEATS_PER_BAR: int = 4
TOTAL_BARS: int = 144
ROOT_NOTE: str = "D"
SCALE: str = "major_mixolydian"

# Exact integer timing: floor(44100 * 60 / 148) == 17878 samples/beat
SAMPLES_PER_BEAT: int = (SAMPLE_RATE * 60) // BPM  # 17878
SAMPLES_PER_BAR: int = SAMPLES_PER_BEAT * BEATS_PER_BAR  # 71512
TOTAL_SAMPLES: int = SAMPLES_PER_BAR * TOTAL_BARS  # 10,297,728
TOTAL_DURATION_SECONDS: float = TOTAL_SAMPLES / float(SAMPLE_RATE)  # ~233.51s / 03:53

# 6 live-looper / stem layers (plus stem_bass.ogg mapped to triangle_bass under --stems)
TRACK_NAMES: tuple[str, ...] = (
    "drums_chip",
    "triangle_bass",
    "lead_pulse",
    "counter_harmony",
    "chip_arp_sparkle",
    "modern_pad_glow",
)

OUTPUT_DIR: Path = track_output_dir(TRACK_ID)
MASTER_OGG_PATH: Path = track_master_ogg(TRACK_ID)
ARRANGEMENT_MAP_PATH: Path = track_map_path(TRACK_ID)

# D Major / Mixolydian pitch table across octaves 1-6 (includes C natural Mixolydian sparkle)
D_MAJOR_MIXOLYDIAN_SCALE: dict[str, float] = {
    **build_scale_table("D", "major", min_octave=1, max_octave=6, prefer_flats=False),
    **{f"C{oct_i}": note_to_freq(f"C{oct_i}") for oct_i in range(1, 7)},
}

SCALE_PITCH_CLASSES: tuple[str, ...] = ("D", "E", "F#", "G", "A", "B", "C", "C#")

# 8-bar D Major / Mixolydian progression:
# D -> A/C# -> Bm7 -> Gmaj7 -> Em7 -> A7sus4 -> D -> A7sus4
CHORD_PROGRESSION_8BAR: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("D", ("D4", "F#4", "A4")),
    ("A/C#", ("C#4", "E4", "A4")),
    ("Bm7", ("B3", "D4", "F#4", "A4")),
    ("Gmaj7", ("G3", "B3", "D4", "F#4")),
    ("Em7", ("E3", "G3", "B3", "D4")),
    ("A7sus4", ("A3", "D4", "E4", "G4")),
    ("D", ("D4", "F#4", "A4")),
    ("A7sus4", ("A3", "D4", "E4", "G4")),
)

BASS_ROOT_8BAR: tuple[str, ...] = (
    "D2",
    "C#2",
    "B1",
    "G2",
    "E2",
    "A2",
    "D2",
    "A2",
)


def build_harmony_track(total_bars: int = TOTAL_BARS) -> HarmonyTrack:
    """Build bar-indexed HarmonyTrack cycling D -> A/C# -> Bm7 -> Gmaj7 -> Em7 -> A7sus4."""
    spans: list[tuple[int, int, str, tuple[str, ...]]] = []
    for bar_num in range(1, int(total_bars) + 1):
        if bar_num == int(total_bars):
            # Final triumphant D-major resolution cadence
            ch_name, ch_notes = "D", ("D4", "F#4", "A4")
        elif bar_num == int(total_bars) - 1:
            ch_name, ch_notes = "A7sus4", ("A3", "D4", "E4", "G4")
        else:
            ch_name, ch_notes = CHORD_PROGRESSION_8BAR[(bar_num - 1) % len(CHORD_PROGRESSION_8BAR)]
        spans.append((bar_num, bar_num, ch_name, ch_notes))
    return HarmonyTrack.from_progression(spans, SCALE_PITCH_CLASSES)


HARMONY_TRACK: HarmonyTrack = build_harmony_track(TOTAL_BARS)


def freq_of(note_name: str) -> float:
    """Resolve note frequency from D Major / Mixolydian scale table or general pitch helper."""
    if note_name in D_MAJOR_MIXOLYDIAN_SCALE:
        return D_MAJOR_MIXOLYDIAN_SCALE[note_name]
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
    "BASS_ROOT_8BAR",
    "BEATS_PER_BAR",
    "BPM",
    "CHORD_PROGRESSION_8BAR",
    "D_MAJOR_MIXOLYDIAN_SCALE",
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
