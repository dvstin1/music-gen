# SPDX-License-Identifier: CC-BY-SA-4.0
# Copyright 2026 Dustin Massop
"""Voronoi Prism config: 152 BPM, 114 bars (~03:00), E Dorian / Minor & HarmonyTrack."""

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

TRACK_ID: str = "voronoi_prism"
TRACK_NAME: str = "voronoi_prism"
TRACK_TITLE: str = "Voronoi Prism (152 BPM Hybrid IDM / Voronoi Polyrhythm)"

BPM: int = 152
BEATS_PER_BAR: int = 4
TOTAL_BARS: int = 114
ROOT_NOTE: str = "E"
SCALE: str = "dorian"

# Exact integer sample timing matching config.py conventions:
#   SAMPLES_PER_BEAT = (44100 * 60) // 152 == 17407 samples/beat
#   SAMPLES_PER_BAR  = 17407 * 4 == 69628 samples/bar
#   TOTAL_SAMPLES    = 69628 * 114 == 7,937,592 samples == 179.9907s (~03:00)
SAMPLES_PER_BEAT: int = (SAMPLE_RATE * 60) // BPM
SAMPLES_PER_BAR: int = SAMPLES_PER_BEAT * BEATS_PER_BAR
TOTAL_SAMPLES: int = SAMPLES_PER_BAR * TOTAL_BARS
TOTAL_DURATION_SECONDS: float = TOTAL_SAMPLES / float(SAMPLE_RATE)

# 5 distinct stems exported under --stems: drums, bass, lead, voices, fx
TRACK_NAMES: tuple[str, ...] = (
    "drums",
    "bass",
    "lead",
    "voices",
    "fx",
)

# Noticeable, non-dominant Voronoi warp blend defaults
VORONOI_SEED: int = 9801
VORONOI_NUM_SITES: int = 14
VORONOI_BLEND_GROOVE: float = 0.32
VORONOI_BLEND_FRACTURE: float = 0.40
VORONOI_BLEND_BREAKDOWN: float = 0.28

OUTPUT_DIR: Path = track_output_dir(TRACK_ID)
MASTER_OGG_PATH: Path = track_master_ogg(TRACK_ID)
ARRANGEMENT_MAP_PATH: Path = track_map_path(TRACK_ID)

# E Dorian & E Natural Minor tables across octaves 1-6
E_DORIAN_SCALE: dict[str, float] = build_scale_table(
    "E", "dorian", min_octave=1, max_octave=6, prefer_flats=False
)
E_MINOR_SCALE: dict[str, float] = build_scale_table(
    "E", "natural_minor", min_octave=1, max_octave=6, prefer_flats=False
)
COMBINED_SCALE: dict[str, float] = {**E_MINOR_SCALE, **E_DORIAN_SCALE}

# 4-bar chord progressions (all sub roots sit cleanly in 41-66 Hz < 120 Hz mono range)
CHORD_VOICINGS_A: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("Em9", ("E2", "B2", "D3", "F#3", "G3")),
    ("Gmaj7", ("G2", "D3", "F#3", "B3", "D4")),
    ("Am9", ("A2", "E3", "G3", "B3", "C4")),
    ("Bm7", ("B2", "F#3", "A3", "D4", "E4")),
)

CHORD_VOICINGS_B: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("Cmaj7", ("C2", "G2", "B2", "E3", "G3")),
    ("Am9", ("A2", "E3", "G3", "B3", "D4")),
    ("F#m7", ("F#2", "C#3", "E3", "A3", "B3")),
    ("Bsus4", ("B2", "F#3", "A3", "E4", "F#4")),
)

BASS_ROOTS_A: tuple[str, ...] = ("E1", "G1", "A1", "B1")
BASS_ROOTS_B: tuple[str, ...] = ("C2", "A1", "F#1", "B1")


def build_harmony_track() -> HarmonyTrack:
    """Build the 114-bar E Dorian / Natural Minor HarmonyTrack across A and B progressions."""
    scale_notes = ("E", "F#", "G", "A", "B", "C", "C#", "D")
    spans: list[tuple[int, int, str, tuple[str, ...]]] = []
    for bar_num in range(1, TOTAL_BARS + 1):
        # Use progression B in Voronoi Fracture Bridge (37-52) and Peak B second half (65-76)
        use_b = (37 <= bar_num <= 52) or (65 <= bar_num <= 76)
        prog = CHORD_VOICINGS_B if use_b else CHORD_VOICINGS_A
        chord_idx = (bar_num - 1) % len(prog)
        chord_name, chord_notes = prog[chord_idx]
        spans.append((bar_num, bar_num, chord_name, chord_notes))
    return HarmonyTrack.from_progression(spans, scale_notes)


HARMONY_TRACK: HarmonyTrack = build_harmony_track()


def freq_of(note_name: str) -> float:
    """Resolve note frequency from E Dorian / Minor scale or general pitch helper."""
    if note_name in COMBINED_SCALE:
        return COMBINED_SCALE[note_name]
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
    "BASS_ROOTS_A",
    "BASS_ROOTS_B",
    "BEATS_PER_BAR",
    "BPM",
    "CHORD_VOICINGS_A",
    "CHORD_VOICINGS_B",
    "COMBINED_SCALE",
    "E_DORIAN_SCALE",
    "E_MINOR_SCALE",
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
    "VORONOI_BLEND_BREAKDOWN",
    "VORONOI_BLEND_FRACTURE",
    "VORONOI_BLEND_GROOVE",
    "VORONOI_NUM_SITES",
    "VORONOI_SEED",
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
