# SPDX-License-Identifier: CC-BY-SA-4.0
# Copyright 2026 Dustin Massop
"""Abyssal Pulse config: 140 BPM, 128 bars (03:39), F Minor Deep Dubstep & HarmonyTrack."""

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

TRACK_ID: str = "abyssal_pulse"
TRACK_TITLE: str = "Abyssal Pulse (140 BPM Deep Dubstep)"

BPM: int = 140
BEATS_PER_BAR: int = 4
TOTAL_BARS: int = 128
ROOT_NOTE: str = "F"
SCALE: str = "natural_minor"

# Exact integer sample timing:
#   SAMPLES_PER_BEAT = (44100 * 60) // 140 == 18900 samples/beat
#   SAMPLES_PER_BAR  = 18900 * 4 == 75600 samples/bar
#   TOTAL_SAMPLES    = 75600 * 128 == 9,676,800 samples == 219.4286s (03:39)
SAMPLES_PER_BEAT: int = (SAMPLE_RATE * 60) // BPM
SAMPLES_PER_BAR: int = SAMPLES_PER_BEAT * BEATS_PER_BAR
TOTAL_SAMPLES: int = SAMPLES_PER_BAR * TOTAL_BARS
TOTAL_DURATION_SECONDS: float = TOTAL_SAMPLES / float(SAMPLE_RATE)

# 6 focused Deep Dubstep layers (plus combined stem_bass.ogg on --stems)
TRACK_NAMES: tuple[str, ...] = (
    "drums_dubstep",
    "sub_bass",
    "wobble_bass",
    "fm_growl_stab",
    "sparse_motif",
    "atmo_pad",
)

OUTPUT_DIR: Path = track_output_dir(TRACK_ID)
MASTER_OGG_PATH: Path = track_master_ogg(TRACK_ID)
ARRANGEMENT_MAP_PATH: Path = track_map_path(TRACK_ID)

# F Natural Minor pitch lookup across octaves 1-6 (F, G, Ab, Bb, C, Db, Eb)
F_MINOR_SCALE: dict[str, float] = build_scale_table(
    "F", "natural_minor", min_octave=1, max_octave=6, prefer_flats=True
)

# Dark 8-bar F-Minor progression (2 bars per chord so 140 BPM half-time breathes deeply)
CHORD_VOICINGS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("Fm9", ("F2", "C3", "Eb3", "G3", "Ab3")),
    ("Fm7", ("F2", "Ab2", "C3", "Eb3", "G3")),
    ("Dbmaj7", ("Db2", "Ab2", "C3", "F3", "Ab3")),
    ("Cm7", ("C2", "G2", "Bb2", "Eb3", "F3")),
)

# Sub-bass roots locked in the golden 43-70 Hz club sub register (< 115 Hz pure mono)
BASS_ROOTS: tuple[str, ...] = ("F1", "F1", "Db2", "C2")


def build_harmony_track() -> HarmonyTrack:
    """Build the 128-bar F-minor HarmonyTrack locking pads, motifs & mutated bass."""
    scale_notes = ("F", "G", "Ab", "Bb", "C", "Db", "Eb")
    spans: list[tuple[int, int, str, tuple[str, ...]]] = []
    for bar_num in range(1, TOTAL_BARS + 1):
        chord_idx = ((bar_num - 1) // 2) % len(CHORD_VOICINGS)
        chord_name, chord_notes = CHORD_VOICINGS[chord_idx]
        spans.append((bar_num, bar_num, chord_name, chord_notes))
    return HarmonyTrack.from_progression(spans, scale_notes)


HARMONY_TRACK: HarmonyTrack = build_harmony_track()


def freq_of(note_name: str) -> float:
    """Resolve note frequency from F Minor scale table or general pitch helper."""
    if note_name in F_MINOR_SCALE:
        return F_MINOR_SCALE[note_name]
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
    "F_MINOR_SCALE",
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
