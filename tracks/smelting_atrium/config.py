# SPDX-License-Identifier: CC-BY-SA-4.0
# Copyright 2026 Dustin Massop
"""Smelting Atrium config: 124 BPM, 155 bars (~300s), pure D Phrygian & HarmonyTrack."""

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

TRACK_ID: str = "smelting_atrium"
TRACK_NAME: str = "smelting_atrium"
TRACK_TITLE: str = "Smelting Atrium (124 BPM Pure D Phrygian Industrial)"

BPM: int = 124
BEATS_PER_BAR: int = 4
TOTAL_BARS: int = 155
ROOT_NOTE: str = "D"
SCALE: str = "phrygian"

# Exact integer sample timing matching config.py conventions:
#   SAMPLES_PER_BEAT = (44100 * 60) // 124 == 21338 samples/beat
#   SAMPLES_PER_BAR  = 21338 * 4 == 85352 samples/bar
#   TOTAL_SAMPLES    = 85352 * 155 == 13,229,560 samples == 299.9900s (~05:00)
SAMPLES_PER_BEAT: int = (SAMPLE_RATE * 60) // BPM
SAMPLES_PER_BAR: int = SAMPLES_PER_BEAT * BEATS_PER_BAR
TOTAL_SAMPLES: int = SAMPLES_PER_BAR * TOTAL_BARS
TOTAL_DURATION_SECONDS: float = TOTAL_SAMPLES / float(SAMPLE_RATE)

# 7 distinct stems exported under --stems (+ combined stem_bass.ogg)
TRACK_NAMES: tuple[str, ...] = (
    "drums_ind",
    "bass_synth",
    "clarinet_lead",
    "guitar_interlude",
    "harp_plucks",
    "atrium_pads",
    "fx_cuts",
)

# Strict 0.0 bass_synth gain windows (1-based inclusive bars)
BASS_DROPOUT_RANGES: tuple[tuple[int, int], ...] = (
    (1, 16),     # Opening Ramp: 4-stage Intro (zero bass until Bar 17 lock)
    (45, 60),    # Breakdown I: Reed & String Chamber
    (97, 116),   # Breakdown II: Suspended Vault
    (149, 155),  # Cobalt Afterglow: Late Outro
)

# Dry grid-locked guitar windows (1-based inclusive bars, zero finger slides)
GUITAR_INTERLUDE_RANGES: tuple[tuple[int, int], ...] = (
    (9, 12),     # Intro Stage 3: Dry guitar plucks & anvil ticks (4 bars)
    (53, 60),    # Breakdown I guitar interlude (8 bars, richer uneven phrasing)
    (69, 72),    # Drop II Sub-Phase 2A quiet guitar entrance (4 bars)
    (105, 112),  # Breakdown II Phrygian solo (8 bars, expressive negative space)
    (125, 128),  # Climax 3A->3B short guitar spot (4 bars)
    (137, 143),  # Climax 3C taper guitar spot (7 bars)
    (145, 147),  # Brief Guitar Coda (3 bars)
)

OUTPUT_DIR: Path = track_output_dir(TRACK_ID)
MASTER_OGG_PATH: Path = track_master_ogg(TRACK_ID)
ARRANGEMENT_MAP_PATH: Path = track_map_path(TRACK_ID)

# Pure D Phrygian scale table across octaves 1-6: {D, Eb, F, G, A, Bb, C}
D_PHRYGIAN_NOTES: tuple[str, ...] = ("D", "Eb", "F", "G", "A", "Bb", "C")
D_PHRYGIAN_PITCH_CLASSES: frozenset[int] = frozenset({2, 3, 5, 7, 9, 10, 0})
D_PHRYGIAN_SCALE: dict[str, float] = build_scale_table(
    "D", "phrygian", min_octave=1, max_octave=6, prefer_flats=True
)

# Consonant 4-bar pure D Phrygian pedal/drone voicings emphasizing D, Eb, A anchors
CHORD_VOICINGS_PHRYGIAN: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("D5", ("D2", "A2", "D3", "F3")),
    ("Dm7", ("D2", "A2", "C3", "F3")),
    ("Eb5", ("Eb2", "Bb2", "Eb3", "G3")),
    ("Dm/A", ("A2", "D3", "F3", "A3")),
)

CHORD_VOICINGS_BREAKDOWN: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("D5", ("D2", "A2", "D3")),
    ("Dm", ("D2", "A2", "F3")),
    ("Eb5", ("Eb2", "Bb2", "Eb3")),
    ("A5(D)", ("A2", "D3", "A3")),
)

# Bass roots anchored strictly on D1, Eb1, A1 (36.7-55.0 Hz < 120 Hz mono sub range)
BASS_ROOTS_PHRYGIAN: tuple[str, ...] = ("D1", "D1", "Eb1", "A1")


def mode_for_bar(bar_number: int) -> str:
    """Return section regime ('chamber' in breakdowns, 'phrygian' elsewhere)."""
    if (45 <= bar_number <= 60) or (97 <= bar_number <= 116):
        return "chamber"
    return "phrygian"


def is_bass_dropout_bar(bar_number: int) -> bool:
    """Return True if 1-based bar_number requires strict 0.0 bass_synth gain."""
    return any(b0 <= bar_number <= b1 for b0, b1 in BASS_DROPOUT_RANGES)


def is_guitar_interlude_bar(bar_number: int) -> bool:
    """Return True if 1-based bar_number lies in one of the guitar interlude spans."""
    return any(b0 <= bar_number <= b1 for b0, b1 in GUITAR_INTERLUDE_RANGES)


def build_harmony_track() -> HarmonyTrack:
    """Build the 155-bar pure D Phrygian HarmonyTrack anchored on D, Eb, and A."""
    spans: list[tuple[int, int, str, tuple[str, ...]]] = []
    for bar_num in range(1, TOTAL_BARS + 1):
        prog = (
            CHORD_VOICINGS_BREAKDOWN
            if mode_for_bar(bar_num) == "chamber"
            else CHORD_VOICINGS_PHRYGIAN
        )
        chord_idx = (bar_num - 1) % len(prog)
        chord_name, chord_notes = prog[chord_idx]
        spans.append((bar_num, bar_num, chord_name, chord_notes))
    return HarmonyTrack.from_progression(spans, D_PHRYGIAN_NOTES)


HARMONY_TRACK: HarmonyTrack = build_harmony_track()


def freq_of(note_name: str) -> float:
    """Resolve note frequency from pure D Phrygian scale or general pitch helper."""
    if note_name in D_PHRYGIAN_SCALE:
        return D_PHRYGIAN_SCALE[note_name]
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
    "BASS_DROPOUT_RANGES",
    "BASS_ROOTS_PHRYGIAN",
    "BEATS_PER_BAR",
    "BPM",
    "CHORD_VOICINGS_BREAKDOWN",
    "CHORD_VOICINGS_PHRYGIAN",
    "D_PHRYGIAN_NOTES",
    "D_PHRYGIAN_PITCH_CLASSES",
    "D_PHRYGIAN_SCALE",
    "GUITAR_INTERLUDE_RANGES",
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
    "bar_to_sample",
    "bar_to_seconds",
    "build_harmony_track",
    "format_timestamp",
    "freq_of",
    "is_bass_dropout_bar",
    "is_guitar_interlude_bar",
    "midi_to_freq",
    "mode_for_bar",
    "note_to_freq",
    "note_to_midi",
    "step_duration_s",
    "step_to_sample",
]
