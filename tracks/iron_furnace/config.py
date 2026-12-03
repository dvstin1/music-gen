# SPDX-License-Identifier: CC-BY-SA-4.0
# Copyright 2026 Dustin Massop
"""Iron Furnace config: 172 BPM, 152 bars (03:32), Drop C / C Phrygian Dominant Metal."""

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

TRACK_ID: str = "iron_furnace"
TRACK_TITLE: str = "Iron Furnace (172 BPM Drop-C Thrash / Groove Metal)"

BPM: int = 172
BEATS_PER_BAR: int = 4
TOTAL_BARS: int = 152
ROOT_NOTE: str = "C"
SCALE: str = "phrygian_dominant"

# Exact integer sample timing:
#   SAMPLES_PER_BEAT = (44100 * 60) // 172 == 15383 samples/beat
#   SAMPLES_PER_BAR  = 15383 * 4 == 61532 samples/bar
#   TOTAL_SAMPLES    = 61532 * 152 == 9,352,864 samples == 212.0831s (03:32)
SAMPLES_PER_BEAT: int = (SAMPLE_RATE * 60) // BPM
SAMPLES_PER_BAR: int = SAMPLES_PER_BEAT * BEATS_PER_BAR
TOTAL_SAMPLES: int = SAMPLES_PER_BAR * TOTAL_BARS
TOTAL_DURATION_SECONDS: float = TOTAL_SAMPLES / float(SAMPLE_RATE)

# 6 pure organic metal layers (zero electronic synth pads/risers/percussion)
TRACK_NAMES: tuple[str, ...] = (
    "drums_metal",
    "guitar_left",
    "guitar_right",
    "bass_guitar",
    "lead_guitar",
    "rage_ambience",
)

OUTPUT_DIR: Path = track_output_dir(TRACK_ID)
MASTER_OGG_PATH: Path = track_master_ogg(TRACK_ID)
ARRANGEMENT_MAP_PATH: Path = track_map_path(TRACK_ID)

# Drop C / C Phrygian Dominant scale table (C, Db, E, F, G, Ab, Bb) across octaves 1-6
C_PHRYGIAN_DOM_SCALE: dict[str, float] = build_scale_table(
    "C", "phrygian_dominant", min_octave=1, max_octave=6, prefer_flats=True
)

# Power-chord progression roots for HarmonyTrack locking across thrash & chorus sections
CHORD_VOICINGS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("C5", ("C2", "G2", "C3", "E3")),
    ("Db5", ("Db2", "Ab2", "Db3", "F3")),
    ("Ab5", ("Ab2", "Eb3", "Ab3", "C4")),
    ("Bb5", ("Bb2", "F3", "Bb3", "D4")),
    ("G5", ("G2", "D3", "G3", "B3")),
)


def build_harmony_track() -> HarmonyTrack:
    """Build the 152-bar Drop-C Phrygian Dominant HarmonyTrack."""
    scale_notes = ("C", "Db", "E", "F", "G", "Ab", "Bb")
    spans: list[tuple[int, int, str, tuple[str, ...]]] = []
    for bar_num in range(1, TOTAL_BARS + 1):
        if 49 <= bar_num <= 72 or 129 <= bar_num <= 144:
            # Iron Chorus & Final Blitz 4-bar power-chord anthem cycle: C5 -> Ab5 -> Bb5 -> Db5
            cyc = (bar_num - 1) % 4
            chord_idx = (0, 2, 3, 1)[cyc]
        elif 97 <= bar_num <= 128:
            # Crushing Half-Time Breakdown: brutal Drop-C pedal with Db5 tension on bar 4
            chord_idx = 1 if (bar_num % 4 == 0) else 0
        else:
            # Intro, Thrash Assault, Solo Bridge & Outro: Drop-C Phrygian pedal w/ Db5/Ab5 turns
            cyc = (bar_num - 1) % 4
            chord_idx = (0, 0, 1, 2)[cyc]
        chord_name, chord_notes = CHORD_VOICINGS[chord_idx]
        spans.append((bar_num, bar_num, chord_name, chord_notes))
    return HarmonyTrack.from_progression(spans, scale_notes)


HARMONY_TRACK: HarmonyTrack = build_harmony_track()


def freq_of(note_name: str) -> float:
    """Resolve note frequency from C Phrygian Dominant table or general pitch helper."""
    if note_name in C_PHRYGIAN_DOM_SCALE:
        return C_PHRYGIAN_DOM_SCALE[note_name]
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
    "BEATS_PER_BAR",
    "BPM",
    "CHORD_VOICINGS",
    "C_PHRYGIAN_DOM_SCALE",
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
