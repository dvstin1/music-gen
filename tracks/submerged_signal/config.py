# SPDX-License-Identifier: CC-BY-SA-4.0
# Copyright 2026 Dustin Massop
"""Submerged Signal config: 174 BPM, 174 bars (04:00), D Minor/Dorian & HarmonyTrack."""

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

TRACK_ID: str = "submerged_signal"
TRACK_TITLE: str = "Submerged Signal (174 BPM Liquid-Tech Drum & Bass)"

BPM: int = 174
BEATS_PER_BAR: int = 4
TOTAL_BARS: int = 174
ROOT_NOTE: str = "D"
SCALE: str = "d_minor_dorian"

# Exact integer sample timing:
#   SAMPLES_PER_BEAT = (44100 * 60) // 174 == 15206 samples/beat
#   SAMPLES_PER_BAR  = 15206 * 4 == 60824 samples/bar
#   TOTAL_SAMPLES    = 60824 * 174 == 10,583,376 samples == 239.9859s (04:00 exact)
SAMPLES_PER_BEAT: int = (SAMPLE_RATE * 60) // BPM
SAMPLES_PER_BAR: int = SAMPLES_PER_BEAT * BEATS_PER_BAR
TOTAL_SAMPLES: int = SAMPLES_PER_BAR * TOTAL_BARS
TOTAL_DURATION_SECONDS: float = TOTAL_SAMPLES / float(SAMPLE_RATE)

# 7 distinct Liquid-Tech DnB layers (plus combined stem_bass.ogg on --stems)
TRACK_NAMES: tuple[str, ...] = (
    "drums_dnb",
    "perc_breaks",
    "sub_bass",
    "neuro_bass",
    "atmo_pads",
    "dub_stabs",
    "liquid_arp",
)

OUTPUT_DIR: Path = track_output_dir(TRACK_ID)
MASTER_OGG_PATH: Path = track_master_ogg(TRACK_ID)
ARRANGEMENT_MAP_PATH: Path = track_map_path(TRACK_ID)

# D Minor / Dorian pitch lookup across octaves 1-6
D_SUBMERGED_SCALE: dict[str, float] = {
    **build_scale_table("D", "natural_minor", min_octave=1, max_octave=6, prefer_flats=True),
    **build_scale_table("D", "dorian", min_octave=1, max_octave=6, prefer_flats=True),
}

# 4-bar Liquid-Tech DnB harmony progression: Dm9 -> Bbmaj7 -> Gm9 -> Am7
# Each chord lasts 2 bars (8-bar harmonic phrase) so 174 BPM breathes effortlessly!
CHORD_VOICINGS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("Dm9", ("D3", "F3", "A3", "C4", "E4")),
    ("Bbmaj7", ("Bb2", "D3", "F3", "A3", "D4")),
    ("Gm9", ("G2", "Bb2", "D3", "F3", "A3")),
    ("Am7", ("A2", "C3", "E3", "G3", "C4")),
)

# Sub-bass roots in the golden 49-74 Hz club sub register (< 105 Hz)
BASS_ROOTS: tuple[str, ...] = ("D2", "Bb1", "G1", "A1")


def build_harmony_track() -> HarmonyTrack:
    """Build the full 174-bar HarmonyTrack locking every bar to Dm9->Bbmaj7->Gm9->Am7."""
    scale_notes = ("D", "E", "F", "G", "A", "Bb", "C")
    spans: list[tuple[int, int, str, tuple[str, ...]]] = []
    for bar_num in range(1, TOTAL_BARS + 1):
        # 2 bars per chord across an 8-bar harmonic cycle
        chord_idx = ((bar_num - 1) // 2) % len(CHORD_VOICINGS)
        chord_name, chord_notes = CHORD_VOICINGS[chord_idx]
        spans.append((bar_num, bar_num, chord_name, chord_notes))
    return HarmonyTrack.from_progression(spans, scale_notes)


HARMONY_TRACK: HarmonyTrack = build_harmony_track()


def freq_of(note_name: str) -> float:
    """Resolve note frequency from D Minor/Dorian table or general pitch helper."""
    if note_name in D_SUBMERGED_SCALE:
        return D_SUBMERGED_SCALE[note_name]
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
    "D_SUBMERGED_SCALE",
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
