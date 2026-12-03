# SPDX-License-Identifier: CC-BY-SA-4.0
# Copyright 2026 Dustin Massop
"""Sunset Remastered config: 130 BPM, 160 bars, F Minor & HarmonyTrack."""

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

TRACK_ID: str = "sunset_remastered"
TRACK_TITLE: str = "Sunset Remastered (130 BPM Drift / Brazilian Phonk)"

BPM: int = 130
BEATS_PER_BAR: int = 4
TOTAL_BARS: int = 160
ROOT_NOTE: str = "F"
SCALE: str = "natural_minor"

# Strict integer sample-accurate timing constants matching tracks/sunset/config.py identically:
#   SAMPLES_PER_BEAT = int(44100 * 60 / 130) == 20353
#   SAMPLES_PER_BAR  = 20353 * 4 == 81412
#   TOTAL_SAMPLES    = 81412 * 160 == 13,025,920 (295.3723s / 04:55)
SAMPLES_PER_BEAT: int = int(SAMPLE_RATE * 60 / BPM)
SAMPLES_PER_BAR: int = SAMPLES_PER_BEAT * BEATS_PER_BAR
TOTAL_SAMPLES: int = SAMPLES_PER_BAR * TOTAL_BARS
TOTAL_DURATION_SECONDS: float = TOTAL_SAMPLES / SAMPLE_RATE

# 6 distinct live-looper layers (plus combined stem_bass.ogg on --stems)
TRACK_NAMES: tuple[str, ...] = (
    "kick_snare",
    "perc_hats",
    "sub_bass",
    "mid_bass",
    "cowbell_lead",
    "counter_atmo",
)

OUTPUT_DIR: Path = track_output_dir(TRACK_ID)
MASTER_OGG_PATH: Path = track_master_ogg(TRACK_ID)
ARRANGEMENT_MAP_PATH: Path = track_map_path(TRACK_ID)

F_MINOR_NOTES: tuple[str, ...] = ("F", "G", "Ab", "Bb", "C", "Db", "Eb")
F_MINOR_SCALE: dict[str, float] = build_scale_table(
    ROOT_NOTE, SCALE, min_octave=1, max_octave=6, prefer_flats=True
)

# 4-bar harmonic progression preserved from sunset: Fm9 -> Dbmaj7 -> Bbm7 -> Eb/C
CHORD_VOICINGS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("Fm9", ("F3", "Ab3", "C4", "Eb4", "G4")),
    ("Dbmaj7", ("Db3", "F3", "Ab3", "C4")),
    ("Bbm7", ("Bb2", "Db3", "F3", "Ab3")),
    ("Eb/C", ("C3", "Eb3", "G3", "Bb3")),
)

# Octave-lifted chord voicings for Sunset Overdrive Climax (Bars 113-144)
CHORD_VOICINGS_CLIMAX: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("Fm9", ("F4", "Ab4", "C5", "Eb5", "G5")),
    ("Dbmaj7", ("Db4", "F4", "Ab4", "C5")),
    ("Bbm7", ("Bb3", "Db4", "F4", "Ab4")),
    ("Eb/C", ("C4", "Eb4", "G4", "Bb4")),
)

# Grounded sub-bass roots in the golden club sub range (F1=43.65 Hz .. Eb2=77.78 Hz, < 115 Hz)
BASS_ROOTS: tuple[str, ...] = ("F1", "Db1", "Bb1", "Eb1")


def build_harmony_track() -> HarmonyTrack:
    """Build the full 160-bar HarmonyTrack locking every bar to Fm9->Dbmaj7->Bbm7->Eb/C."""
    spans: list[tuple[int, int, str, tuple[str, ...]]] = []
    for bar_num in range(1, TOTAL_BARS + 1):
        chord_name, chord_notes = CHORD_VOICINGS[(bar_num - 1) % len(CHORD_VOICINGS)]
        spans.append((bar_num, bar_num, chord_name, chord_notes))
    return HarmonyTrack.from_progression(spans, F_MINOR_NOTES)


HARMONY_TRACK: HarmonyTrack = build_harmony_track()


def freq_of(note_name: str) -> float:
    """Resolve note frequency from F natural minor table or general pitch helper."""
    if note_name in F_MINOR_SCALE:
        return F_MINOR_SCALE[note_name]
    return note_to_freq(note_name)


def scale_freq(degree: int, octave: int = 4) -> float:
    """Return frequency for a 1-indexed F natural minor scale degree at the given octave."""
    zero_based = degree - 1
    octave_shift, idx = divmod(zero_based, len(F_MINOR_NOTES))
    note = F_MINOR_NOTES[idx]
    target_octave = octave + octave_shift
    return freq_of(f"{note}{target_octave}")


def step_to_sample(step: int, steps_per_bar: int = 16) -> int:
    """Convert a grid step offset to an exact integer sample position without drift."""
    return (int(step) * SAMPLES_PER_BAR) // int(steps_per_bar)


def step_duration_s(steps: float, steps_per_bar: int = 16) -> float:
    """Convert a fractional step span into duration in seconds matching exact sample timing."""
    return (float(steps) * SAMPLES_PER_BAR) / float(steps_per_bar * SAMPLE_RATE)


def bar_to_sample(bar_index: int) -> int:
    """Convert a 0-based bar index to its exact starting sample."""
    return int(bar_index) * SAMPLES_PER_BAR


def bar_to_seconds(bar_index: int) -> float:
    """Convert a 0-based bar index to its exact timestamp in seconds."""
    return bar_to_sample(bar_index) / float(SAMPLE_RATE)


def seconds_to_bar(seconds: float) -> int:
    """Convert a timestamp in seconds to a 1-based bar number clamped to [1, TOTAL_BARS]."""
    sample = int(max(0.0, seconds) * SAMPLE_RATE)
    bar_one_based = (sample // SAMPLES_PER_BAR) + 1
    return max(1, min(TOTAL_BARS, bar_one_based))


__all__ = [
    "ARRANGEMENT_MAP_PATH",
    "BASS_ROOTS",
    "BEATS_PER_BAR",
    "BPM",
    "CHORD_VOICINGS",
    "CHORD_VOICINGS_CLIMAX",
    "F_MINOR_NOTES",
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
    "scale_freq",
    "seconds_to_bar",
    "step_duration_s",
    "step_to_sample",
]
