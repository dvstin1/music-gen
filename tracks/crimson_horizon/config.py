# SPDX-License-Identifier: CC-BY-SA-4.0
# Copyright 2026 Dustin Massop
"""Crimson Horizon config: 128 BPM, 128 bars (~4:00), F Minor/Dorian & HarmonyTrack."""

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

TRACK_ID: str = "crimson_horizon"
TRACK_TITLE: str = "Crimson Horizon (128 BPM Big Beat Electronic)"

BPM: int = 128
BEATS_PER_BAR: int = 4
TOTAL_BARS: int = 128
ROOT_NOTE: str = "F"
SCALE: str = "f_minor_dorian"

# Exact integer sample timing: (44100 * 60) // 128 == 20671 samples/beat, 82684 samples/bar
# 128 bars * 82684 == 10,583,552 samples == 239.9898s (~04:00)
SAMPLES_PER_BEAT: int = (SAMPLE_RATE * 60) // BPM
SAMPLES_PER_BAR: int = SAMPLES_PER_BEAT * BEATS_PER_BAR
TOTAL_SAMPLES: int = SAMPLES_PER_BAR * TOTAL_BARS
TOTAL_DURATION_SECONDS: float = TOTAL_SAMPLES / float(SAMPLE_RATE)

# 7 live-looper layers (plus combined stem_bass.ogg on --stems)
TRACK_NAMES: tuple[str, ...] = (
    "drums_breakbeat",
    "perc_fills",
    "sub_bass",
    "acid_reese_bass",
    "string_anthem",
    "lead_brass_hook",
    "arp_pulse",
)

OUTPUT_DIR: Path = track_output_dir(TRACK_ID)
MASTER_OGG_PATH: Path = track_master_ogg(TRACK_ID)
ARRANGEMENT_MAP_PATH: Path = track_map_path(TRACK_ID)

# F Minor / Dorian combined pitch lookup (F, G, Ab, Bb, C, Db, D, Eb across octaves 1-6)
F_CRIMSON_SCALE: dict[str, float] = {
    **build_scale_table("F", "natural_minor", min_octave=1, max_octave=6, prefer_flats=True),
    **build_scale_table("F", "dorian", min_octave=1, max_octave=6, prefer_flats=True),
}

# Chord definitions for the 4-bar progressions:
#   Prog A: Fm9 -> Dbmaj7 -> Abmaj7 -> Eb6
#   Prog B (Catharsis / Breakdown / Build): Fm9 -> Dbmaj7 -> Abmaj7 -> Csus4
CHORD_VOICINGS_A: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("Fm9", ("F3", "Ab3", "C4", "Eb4", "G4")),
    ("Dbmaj7", ("Db3", "F3", "Ab3", "C4", "F4")),
    ("Abmaj7", ("Ab2", "Eb3", "G3", "C4", "Eb4")),
    ("Eb6", ("Eb3", "G3", "Bb3", "C4", "Eb4")),
)

CHORD_VOICINGS_B: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("Fm9", ("F3", "Ab3", "C4", "Eb4", "G4")),
    ("Dbmaj7", ("Db3", "F3", "Ab3", "C4", "F4")),
    ("Abmaj7", ("Ab2", "Eb3", "G3", "C4", "Eb4")),
    ("Csus4", ("C3", "F3", "G3", "Bb3", "C4")),
)


def build_harmony_track() -> HarmonyTrack:
    """Build the full 128-bar HarmonyTrack locking every bar to active chord & scale tones."""
    scale_notes = ("F", "G", "Ab", "Bb", "C", "Db", "Eb")
    spans: list[tuple[int, int, str, tuple[str, ...]]] = []
    for bar_num in range(1, TOTAL_BARS + 1):
        # Use Prog B (Csus4 turnaround) in Eye of the Storm, Relentless Build & Catharsis Climax
        use_prog_b = 57 <= bar_num <= 112
        prog = CHORD_VOICINGS_B if use_prog_b else CHORD_VOICINGS_A
        chord_name, chord_notes = prog[(bar_num - 1) % 4]
        spans.append((bar_num, bar_num, chord_name, chord_notes))
    return HarmonyTrack.from_progression(spans, scale_notes)


HARMONY_TRACK: HarmonyTrack = build_harmony_track()


def freq_of(note_name: str) -> float:
    """Resolve note frequency from F Minor/Dorian table or general pitch helper."""
    if note_name in F_CRIMSON_SCALE:
        return F_CRIMSON_SCALE[note_name]
    return note_to_freq(note_name)


def step_to_sample(step: int, steps_per_bar: int = 16) -> int:
    """Convert a grid step offset to exact integer sample within a bar."""
    return (step * SAMPLES_PER_BAR) // steps_per_bar


def step_duration_s(steps: float, steps_per_bar: int = 16) -> float:
    """Convert a fractional step span into exact duration in seconds."""
    return (steps * SAMPLES_PER_BAR) / float(steps_per_bar * SAMPLE_RATE)


def bar_to_sample(bar_index: int) -> int:
    """Convert a 0-based bar index to exact starting sample."""
    return bar_index * SAMPLES_PER_BAR


def bar_to_seconds(bar_index: int) -> float:
    """Convert a 0-based bar index to exact timestamp in seconds."""
    return bar_to_sample(bar_index) / float(SAMPLE_RATE)


__all__ = [
    "ARRANGEMENT_MAP_PATH",
    "BEATS_PER_BAR",
    "BPM",
    "CHORD_VOICINGS_A",
    "CHORD_VOICINGS_B",
    "F_CRIMSON_SCALE",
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
