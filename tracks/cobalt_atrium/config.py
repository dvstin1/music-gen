# SPDX-License-Identifier: CC-BY-SA-4.0
# Copyright 2026 Dustin Massop
"""Cobalt Atrium config: 124 BPM, 155 bars (~300s), D Dorian / Phrygian & HarmonyTrack."""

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

TRACK_ID: str = "cobalt_atrium"
TRACK_NAME: str = "cobalt_atrium"
TRACK_TITLE: str = "Cobalt Atrium (124 BPM Industrial / Chalumeau & Guitar)"

BPM: int = 124
BEATS_PER_BAR: int = 4
TOTAL_BARS: int = 155
ROOT_NOTE: str = "D"
SCALE: str = "dorian"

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
    (45, 60),    # Breakdown I: Reed & String Chamber
    (97, 116),   # Breakdown II: Suspended Vault
    (149, 155),  # Cobalt Afterglow: Late Outro
)

# Close-miked dry/intimate guitar interlude windows (1-based inclusive bars)
GUITAR_INTERLUDE_RANGES: tuple[tuple[int, int], ...] = (
    (53, 60),    # Breakdown I guitar interlude (8 bars)
    (105, 112),  # Breakdown II guitar interlude (8 bars)
    (145, 147),  # Brief Guitar Coda (3 bars)
)

OUTPUT_DIR: Path = track_output_dir(TRACK_ID)
MASTER_OGG_PATH: Path = track_master_ogg(TRACK_ID)
ARRANGEMENT_MAP_PATH: Path = track_map_path(TRACK_ID)

# D Dorian & D Phrygian scale tables across octaves 1-6
D_DORIAN_SCALE: dict[str, float] = build_scale_table(
    "D", "dorian", min_octave=1, max_octave=6, prefer_flats=True
)
D_PHRYGIAN_SCALE: dict[str, float] = build_scale_table(
    "D", "phrygian", min_octave=1, max_octave=6, prefer_flats=True
)
COMBINED_SCALE: dict[str, float] = {**D_PHRYGIAN_SCALE, **D_DORIAN_SCALE}

# 4-bar chord progressions across D Dorian & D Phrygian (sub roots sit cleanly in 36-66 Hz)
CHORD_VOICINGS_DORIAN: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("Dm9", ("D2", "A2", "C3", "E3", "F3")),
    ("G13", ("G2", "D3", "F3", "B3", "E4")),
    ("Fmaj7", ("F2", "C3", "E3", "A3", "C4")),
    ("Am7", ("A2", "E3", "G3", "C4", "D4")),
)

CHORD_VOICINGS_PHRYGIAN: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("Dm(b9)", ("D2", "A2", "C3", "Eb3", "F3")),
    ("Ebmaj7", ("Eb2", "Bb2", "D3", "G3", "Bb3")),
    ("Cm7", ("C2", "G2", "Bb2", "Eb3", "G3")),
    ("Asus4", ("A2", "D3", "E3", "G3", "A3")),
)

CHORD_VOICINGS_BREAKDOWN: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("Dm9", ("D2", "A2", "C3", "E3", "F3")),
    ("Ebmaj7", ("Eb2", "Bb2", "D3", "G3", "A3")),
    ("Fmaj7", ("F2", "C3", "E3", "A3", "C4")),
    ("Am7", ("A2", "E3", "G3", "C4", "E4")),
)

BASS_ROOTS_DORIAN: tuple[str, ...] = ("D1", "G1", "F1", "A1")
BASS_ROOTS_PHRYGIAN: tuple[str, ...] = ("D1", "Eb1", "C2", "A1")


def mode_for_bar(bar_number: int) -> str:
    """Return modal regime ('dorian', 'phrygian', or 'chamber') for 1-based bar_number."""
    if (45 <= bar_number <= 60) or (97 <= bar_number <= 116):
        return "chamber"
    if (61 <= bar_number <= 96) or (117 <= bar_number <= 144):
        return "phrygian"
    return "dorian"


def is_bass_dropout_bar(bar_number: int) -> bool:
    """Return True if 1-based bar_number requires strict 0.0 bass_synth gain."""
    return any(b0 <= bar_number <= b1 for b0, b1 in BASS_DROPOUT_RANGES)


def is_guitar_interlude_bar(bar_number: int) -> bool:
    """Return True if 1-based bar_number lies in one of the guitar interlude spans."""
    return any(b0 <= bar_number <= b1 for b0, b1 in GUITAR_INTERLUDE_RANGES)


def build_harmony_track() -> HarmonyTrack:
    """Build the 155-bar D Dorian / Phrygian HarmonyTrack across all 8 sections."""
    scale_notes = ("D", "Eb", "E", "F", "G", "A", "Bb", "B", "C")
    spans: list[tuple[int, int, str, tuple[str, ...]]] = []
    for bar_num in range(1, TOTAL_BARS + 1):
        regime = mode_for_bar(bar_num)
        if regime == "chamber":
            prog = CHORD_VOICINGS_BREAKDOWN
        elif regime == "phrygian":
            prog = CHORD_VOICINGS_PHRYGIAN
        else:
            prog = CHORD_VOICINGS_DORIAN
        chord_idx = (bar_num - 1) % len(prog)
        chord_name, chord_notes = prog[chord_idx]
        spans.append((bar_num, bar_num, chord_name, chord_notes))
    return HarmonyTrack.from_progression(spans, scale_notes)


HARMONY_TRACK: HarmonyTrack = build_harmony_track()


def freq_of(note_name: str) -> float:
    """Resolve note frequency from D Dorian / Phrygian scale or general pitch helper."""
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
    "BASS_DROPOUT_RANGES",
    "BASS_ROOTS_DORIAN",
    "BASS_ROOTS_PHRYGIAN",
    "BEATS_PER_BAR",
    "BPM",
    "CHORD_VOICINGS_BREAKDOWN",
    "CHORD_VOICINGS_DORIAN",
    "CHORD_VOICINGS_PHRYGIAN",
    "COMBINED_SCALE",
    "D_DORIAN_SCALE",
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
