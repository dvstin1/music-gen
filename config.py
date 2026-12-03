# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright 2026 Dustin Massop
"""Shared audio constants, pitch/scale helpers, and per-track output paths."""

from __future__ import annotations

from pathlib import Path

# Global shared audio sample rate
SAMPLE_RATE: int = 44100

# Project & output directories
PROJECT_ROOT: Path = Path(__file__).resolve().parent
OUTPUT_ROOT: Path = PROJECT_ROOT / "output"

# Semitone mapping relative to C
_NOTE_OFFSETS: dict[str, int] = {
    "C": 0,
    "C#": 1,
    "Db": 1,
    "D": 2,
    "D#": 3,
    "Eb": 3,
    "E": 4,
    "F": 5,
    "F#": 6,
    "Gb": 6,
    "G": 7,
    "G#": 8,
    "Ab": 8,
    "A": 9,
    "A#": 10,
    "Bb": 10,
    "B": 11,
}

SCALE_INTERVALS: dict[str, tuple[int, ...]] = {
    "natural_minor": (0, 2, 3, 5, 7, 8, 10),
    "dorian": (0, 2, 3, 5, 7, 9, 10),
    "phrygian": (0, 1, 3, 5, 7, 8, 10),
    "phrygian_dominant": (0, 1, 4, 5, 7, 8, 10),
    "locrian": (0, 1, 3, 5, 6, 8, 10),
    "phrygian_locrian": (0, 1, 3, 5, 6, 7, 8, 10),
    "major": (0, 2, 4, 5, 7, 9, 11),
}

_SHARP_NAMES: tuple[str, ...] = (
    "C",
    "C#",
    "D",
    "D#",
    "E",
    "F",
    "F#",
    "G",
    "G#",
    "A",
    "A#",
    "B",
)
_FLAT_NAMES: tuple[str, ...] = (
    "C",
    "Db",
    "D",
    "Eb",
    "E",
    "F",
    "Gb",
    "G",
    "Ab",
    "A",
    "Bb",
    "B",
)


def track_output_dir(track_name: str) -> Path:
    """Return the dedicated output directory for a named track."""
    return OUTPUT_ROOT / track_name


def track_master_ogg(track_name: str) -> Path:
    """Return the master.ogg path for a named track."""
    return track_output_dir(track_name) / "master.ogg"


def track_stem_ogg(track_name: str, stem_name: str) -> Path:
    """Return the stem_<stem_name>.ogg path for a named track."""
    return track_output_dir(track_name) / f"stem_{stem_name}.ogg"


def track_map_path(track_name: str) -> Path:
    """Return the arrangement_map.json path for a named track."""
    return track_output_dir(track_name) / "arrangement_map.json"


def note_to_midi(note_name: str) -> int:
    """Convert a scientific pitch name (e.g. 'F1', 'Ab4', 'D#5') to MIDI note number."""
    cleaned = note_name.strip()
    if len(cleaned) < 2:
        raise ValueError(f"Invalid note name: {note_name!r}")

    if cleaned[1] in ("#", "b"):
        pitch_class = cleaned[:2]
        octave_str = cleaned[2:]
    else:
        pitch_class = cleaned[:1]
        octave_str = cleaned[1:]

    pitch_key = pitch_class[0].upper() + pitch_class[1:]
    if pitch_key not in _NOTE_OFFSETS:
        raise ValueError(f"Unknown pitch class in note: {note_name!r}")

    try:
        octave = int(octave_str)
    except ValueError as exc:
        raise ValueError(f"Invalid octave in note: {note_name!r}") from exc

    return (octave + 1) * 12 + _NOTE_OFFSETS[pitch_key]


def midi_to_freq(midi_note: float) -> float:
    """Convert a MIDI note number to frequency in Hz (A4 = 440 Hz)."""
    return float(440.0 * (2.0 ** ((midi_note - 69.0) / 12.0)))


def note_to_freq(note_name: str) -> float:
    """Convert a note name (e.g. 'F4', 'D2') directly to frequency in Hz."""
    return midi_to_freq(note_to_midi(note_name))


def build_scale_table(
    root: str,
    scale: str = "natural_minor",
    min_octave: int = 1,
    max_octave: int = 6,
    prefer_flats: bool = True,
) -> dict[str, float]:
    """Build a note-to-frequency table for a given root and scale across octaves."""
    if root not in _NOTE_OFFSETS:
        raise ValueError(f"Unknown root note: {root!r}")
    if scale not in SCALE_INTERVALS:
        raise ValueError(f"Unknown scale: {scale!r}")

    root_semitone = _NOTE_OFFSETS[root]
    names = _FLAT_NAMES if prefer_flats else _SHARP_NAMES
    table: dict[str, float] = {}
    for octave in range(min_octave, max_octave + 1):
        for interval in SCALE_INTERVALS[scale]:
            midi = (octave + 1) * 12 + root_semitone + interval
            note_label = names[midi % 12]
            note_oct = (midi // 12) - 1
            table[f"{note_label}{note_oct}"] = midi_to_freq(midi)
    return table


def format_timestamp(seconds: float) -> str:
    """Format seconds as MM:SS."""
    total_secs = max(0, int(seconds))
    minutes, secs = divmod(total_secs, 60)
    return f"{minutes:02d}:{secs:02d}"
