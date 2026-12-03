# SPDX-License-Identifier: CC-BY-SA-4.0
# Copyright 2026 Dustin Massop
"""Fractured Revelation config: 92 BPM, 46 bars (02:00), F# Minor modal suspense RPG score."""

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

TRACK_ID: str = "fractured_revelation"
TRACK_TITLE: str = "Fractured Revelation (92 BPM Post-Twist Suspense RPG)"

BPM: int = 92
BEATS_PER_BAR: int = 4
TOTAL_BARS: int = 46
ROOT_NOTE: str = "F#"
SCALE: str = "natural_minor"

# Exact integer sample timing:
#   SAMPLES_PER_BEAT = round((44100 * 60) / 92) == 28761 samples/beat
#   SAMPLES_PER_BAR  = 28761 * 4 == 115044 samples/bar
#   TOTAL_SAMPLES    = 115044 * 46 == 5,292,024 samples == 120.0005s (02:00)
SAMPLES_PER_BEAT: int = round((SAMPLE_RATE * 60) / BPM)
SAMPLES_PER_BAR: int = SAMPLES_PER_BEAT * BEATS_PER_BAR
TOTAL_SAMPLES: int = SAMPLES_PER_BAR * TOTAL_BARS
TOTAL_DURATION_SECONDS: float = TOTAL_SAMPLES / float(SAMPLE_RATE)

# 6 interlocking retro-RPG / modern-hybrid layers (plus stem_bass.ogg on --stems)
TRACK_NAMES: tuple[str, ...] = (
    "shakuhachi_lead",
    "celesta_counter",
    "horn_strings_motif",
    "modern_pulse_arp",
    "sub_cello_anchor",
    "suspense_perc_fx",
)

# Retro console RPG layers receiving gentle ~28 kHz 12-bit sampler warmth
RETRO_RPG_LAYERS: tuple[str, ...] = (
    "shakuhachi_lead",
    "celesta_counter",
    "horn_strings_motif",
)

OUTPUT_DIR: Path = track_output_dir(TRACK_ID)
MASTER_OGG_PATH: Path = track_master_ogg(TRACK_ID)
ARRANGEMENT_MAP_PATH: Path = track_map_path(TRACK_ID)

# F# Minor pitch table (octaves 1-6) + Dorian (D#), Phrygian (G) & augmented (E#/F) pivots
F_SHARP_MODAL_SCALE: dict[str, float] = build_scale_table(
    "F#", "natural_minor", min_octave=1, max_octave=6, prefer_flats=False
)
for _oct in range(1, 7):
    F_SHARP_MODAL_SCALE[f"G{_oct}"] = note_to_freq(f"G{_oct}")
    F_SHARP_MODAL_SCALE[f"D#{_oct}"] = note_to_freq(f"D#{_oct}")
    F_SHARP_MODAL_SCALE[f"F{_oct}"] = note_to_freq(f"F{_oct}")

# Unsettling 6-chord modal progression (never settling comfortably):
#   0: F#m9      (dark natural minor 9th anchor)
#   1: Dmaj7#11  (Lydian #11 G# shimmer creating eerie dissonance)
#   2: Bm9       (subdominant minor 9th darkening)
#   3: Gmaj7/B   (Phrygian bII G over B pedal pivot)
#   4: C#7sus4   (unresolved dominant suspension)
#   5: F#m(add9) (hovering add9 mirage with no settled tonic cadence)
CHORD_VOICINGS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("F#m9", ("F#2", "A2", "C#3", "E3", "G#3")),
    ("Dmaj7#11", ("D2", "A2", "C#3", "F#3", "G#3")),
    ("Bm9", ("B1", "F#2", "A2", "C#3", "D3")),
    ("Gmaj7/B", ("B1", "G2", "B2", "D3", "F#3")),
    ("C#7sus4", ("C#2", "G#2", "B2", "F#3", "G#3")),
    ("F#m(add9)", ("F#2", "A2", "C#3", "G#3", "F#3")),
)

# Deep bowed-cello & sub-bass roots matching the 6-chord progression
BASS_ROOTS: tuple[str, ...] = ("F#1", "D2", "B1", "B1", "C#2", "F#1")

# 46-bar harmonic roadmap aligned to the 5 narrative Acts so every Act launches on F#m9,
# Acts 1, 2 & 4 hang on C#7sus4, Act 3 completes two 6-bar cycles, and Act 5 finishes on
# the unresolved C#7sus4 -> F#m(add9) suspension across Bars 45-46.
BAR_CHORD_INDICES: tuple[int, ...] = (
    # Act 1 — Shock & Silence (Bars 1-10)
    0, 1, 2, 3, 4, 5, 1, 2, 3, 4,
    # Act 2 — Unanswered Questions (Bars 11-20)
    0, 1, 2, 3, 4, 5, 1, 2, 3, 4,
    # Act 3 — Convergence of Truth (Bars 21-32: two full 6-chord cycles)
    0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 5,
    # Act 4 — Fractured Uncertainty (Bars 33-40)
    0, 1, 2, 3, 4, 5, 3, 4,
    # Act 5 — Hanging on the Edge (Bars 41-46: final full 6-chord arc ending C#7sus4 -> F#m(add9))
    0, 1, 2, 3, 4, 5,
)


def chord_spec_for_bar(bar_number: int) -> tuple[str, tuple[str, ...]]:
    """Return (chord_name, chord_notes) for a 1-based bar number in [1, TOTAL_BARS]."""
    idx = max(0, min(len(BAR_CHORD_INDICES) - 1, int(bar_number) - 1))
    return CHORD_VOICINGS[BAR_CHORD_INDICES[idx]]


def bass_root_for_bar(bar_number: int) -> str:
    """Return the bass root note name for a 1-based bar number in [1, TOTAL_BARS]."""
    idx = max(0, min(len(BAR_CHORD_INDICES) - 1, int(bar_number) - 1))
    return BASS_ROOTS[BAR_CHORD_INDICES[idx]]


def build_harmony_track() -> HarmonyTrack:
    """Build the 46-bar F# Minor modal HarmonyTrack (Dorian D#, Phrygian G, aug E#/F pivots)."""
    scale_notes = ("F#", "G#", "A", "B", "C#", "D", "E", "G", "D#", "F")
    spans: list[tuple[int, int, str, tuple[str, ...]]] = []
    for bar_num in range(1, TOTAL_BARS + 1):
        chord_name, chord_notes = chord_spec_for_bar(bar_num)
        spans.append((bar_num, bar_num, chord_name, chord_notes))
    return HarmonyTrack.from_progression(spans, scale_notes)


HARMONY_TRACK: HarmonyTrack = build_harmony_track()


def freq_of(note_name: str) -> float:
    """Resolve note frequency from the F# modal table or general pitch helper."""
    if note_name in F_SHARP_MODAL_SCALE:
        return F_SHARP_MODAL_SCALE[note_name]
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
    "BAR_CHORD_INDICES",
    "BASS_ROOTS",
    "BEATS_PER_BAR",
    "BPM",
    "CHORD_VOICINGS",
    "F_SHARP_MODAL_SCALE",
    "HARMONY_TRACK",
    "MASTER_OGG_PATH",
    "OUTPUT_DIR",
    "RETRO_RPG_LAYERS",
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
    "bass_root_for_bar",
    "build_harmony_track",
    "chord_spec_for_bar",
    "format_timestamp",
    "freq_of",
    "midi_to_freq",
    "note_to_freq",
    "note_to_midi",
    "step_duration_s",
    "step_to_sample",
]
