# SPDX-License-Identifier: CC-BY-SA-4.0
# Copyright 2026 Dustin Massop
"""Pacific Meadow config: 112 BPM, 96 bars (03:25), F Dorian (Bars 1-64) -> F Lydian (65-96)."""

from __future__ import annotations

from pathlib import Path

from config import (
    SAMPLE_RATE,
    build_scale_table,
    format_timestamp,
    note_to_freq,
    track_map_path,
    track_master_ogg,
    track_output_dir,
)
from groovebox import HarmonyTrack

TRACK_NAME: str = "pacific_meadow"
TRACK_ID: str = TRACK_NAME
TRACK_TITLE: str = "Pacific Meadow (112 BPM Synth-Driven Electronica)"

BPM: int = 112
BEATS_PER_BAR: int = 4
TOTAL_BARS: int = 96
SWING: float = 0.56
ROOT_NOTE: str = "F"
SCALE: str = "dorian"
LYDIAN_MODULATION_BAR: int = 65  # F Dorian (Bars 1-64) -> F Lydian (Bars 65-96)

# Exact integer timing: (44100 * 60) // 112 == 23625 samples/beat (zero remainder)
SAMPLES_PER_BEAT: int = (SAMPLE_RATE * 60) // BPM  # 23625
SAMPLES_PER_BAR: int = SAMPLES_PER_BEAT * BEATS_PER_BAR  # 94500
TOTAL_SAMPLES: int = TOTAL_BARS * SAMPLES_PER_BAR  # 9,072,000
TOTAL_DURATION_SECONDS: float = TOTAL_SAMPLES / float(SAMPLE_RATE)  # ~205.71s (03:25)

# 7 layers (plus combined stem_bass.ogg exported under --stems)
TRACK_NAMES: tuple[str, ...] = (
    "drums_groove",
    "perc_air",
    "sub_bass",
    "groove_bass",
    "synth_lead",
    "arp_synth",
    "meadow_pads",
)

OUTPUT_DIR: Path = track_output_dir(TRACK_NAME)
MASTER_OGG_PATH: Path = track_master_ogg(TRACK_NAME)
ARRANGEMENT_MAP_PATH: Path = track_map_path(TRACK_NAME)

# F Dorian (F, G, Ab, Bb, C, D, Eb) and F Lydian (F, G, A, B, C, D, E) pitch tables
F_DORIAN_SCALE: dict[str, float] = build_scale_table(
    "F", "dorian", min_octave=1, max_octave=6, prefer_flats=True
)
F_LYDIAN_SCALE: dict[str, float] = {
    f"{pc}{oct_n}": note_to_freq(f"{pc}{oct_n}")
    for oct_n in range(1, 7)
    for pc in ("F", "G", "A", "B", "C", "D", "E")
}

DORIAN_PITCH_CLASSES: tuple[str, ...] = ("F", "G", "Ab", "Bb", "C", "D", "Eb")
LYDIAN_PITCH_CLASSES: tuple[str, ...] = ("F", "G", "A", "B", "C", "D", "E")
SCALE_PITCH_CLASSES: tuple[str, ...] = DORIAN_PITCH_CLASSES

# Sections 1-4 (Bars 1-64): F Dorian — shaded, mysterious, groovy
DORIAN_PROGRESSION_4BAR: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("Fm9", ("F3", "Ab3", "C4", "Eb4", "G4")),
    ("Bb13", ("Bb2", "D3", "Ab3", "C4", "G4")),
    ("Dbmaj7", ("Db3", "F3", "Ab3", "C4", "Eb4")),
    ("Eb6/9", ("Eb3", "G3", "Bb3", "C4", "F4")),
)

# Sections 5-6 (Bars 65-96): F Lydian — bright, floating, triumphant
LYDIAN_PROGRESSION_4BAR: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("Fmaj9", ("F3", "A3", "C4", "E4", "G4")),
    ("G/F", ("F3", "G3", "B3", "D4", "G4")),
    ("Em7", ("E3", "G3", "B3", "D4", "A4")),
    ("Am9", ("A2", "C3", "E3", "G3", "B3")),
)

DORIAN_BASS_ROOTS_4BAR: tuple[str, ...] = ("F1", "Bb1", "Db2", "Eb2")
DORIAN_BASS_FIFTHS_4BAR: tuple[str, ...] = ("C2", "F2", "Ab1", "Bb1")

LYDIAN_BASS_ROOTS_4BAR: tuple[str, ...] = ("F1", "F1", "E1", "A1")
LYDIAN_BASS_FIFTHS_4BAR: tuple[str, ...] = ("C2", "G1", "B1", "E2")


def modal_mode_for_bar(bar_num: int) -> str:
    """Return ``'dorian'`` for Bars 1-64 and ``'lydian'`` for Bars 65-96."""
    return "lydian" if int(bar_num) >= LYDIAN_MODULATION_BAR else "dorian"


def build_harmony_track(total_bars: int = TOTAL_BARS) -> HarmonyTrack:
    """Build 96-bar HarmonyTrack: F Dorian (Bars 1-64) modulating to F Lydian (Bars 65-96)."""
    spans: list[tuple[int, int, str, tuple[str, ...]]] = []
    for bar_num in range(1, int(total_bars) + 1):
        if bar_num < LYDIAN_MODULATION_BAR:
            ch_name, ch_notes = DORIAN_PROGRESSION_4BAR[(bar_num - 1) % 4]
        else:
            ch_name, ch_notes = LYDIAN_PROGRESSION_4BAR[(bar_num - LYDIAN_MODULATION_BAR) % 4]
        spans.append((bar_num, bar_num, ch_name, ch_notes))
    return HarmonyTrack.from_progression(spans, DORIAN_PITCH_CLASSES)


def build_modal_harmony_track(mode: str, total_bars: int = 16) -> HarmonyTrack:
    """Build a dedicated single-mode HarmonyTrack for ``'dorian'`` or ``'lydian'`` clips."""
    is_lydian = str(mode).strip().lower() == "lydian"
    prog = LYDIAN_PROGRESSION_4BAR if is_lydian else DORIAN_PROGRESSION_4BAR
    pcs = LYDIAN_PITCH_CLASSES if is_lydian else DORIAN_PITCH_CLASSES
    spans = [
        (b, b, prog[(b - 1) % 4][0], prog[(b - 1) % 4][1]) for b in range(1, int(total_bars) + 1)
    ]
    return HarmonyTrack.from_progression(spans, pcs)


HARMONY_TRACK: HarmonyTrack = build_harmony_track(TOTAL_BARS)
DORIAN_HARMONY: HarmonyTrack = build_modal_harmony_track("dorian", TOTAL_BARS)
LYDIAN_HARMONY: HarmonyTrack = build_modal_harmony_track("lydian", TOTAL_BARS)


def freq_of(note_name: str) -> float:
    """Resolve note frequency from F Dorian / F Lydian tables or general pitch helper."""
    if note_name in F_DORIAN_SCALE:
        return F_DORIAN_SCALE[note_name]
    if note_name in F_LYDIAN_SCALE:
        return F_LYDIAN_SCALE[note_name]
    return note_to_freq(note_name)


def step_to_sample(step: int, steps_per_bar: int = 16) -> int:
    """Convert an integer grid step offset to an exact integer sample position."""
    return (int(step) * SAMPLES_PER_BAR) // int(steps_per_bar)


def bar_to_sample(bar_index: int) -> int:
    """Convert a 0-based bar index to its exact starting sample."""
    return int(bar_index) * SAMPLES_PER_BAR


def bar_to_seconds(bar_index: int) -> float:
    """Convert a 0-based bar index to its exact timestamp in seconds."""
    return bar_to_sample(bar_index) / float(SAMPLE_RATE)


__all__ = [
    "ARRANGEMENT_MAP_PATH",
    "BEATS_PER_BAR",
    "BPM",
    "DORIAN_BASS_FIFTHS_4BAR",
    "DORIAN_BASS_ROOTS_4BAR",
    "DORIAN_HARMONY",
    "DORIAN_PITCH_CLASSES",
    "DORIAN_PROGRESSION_4BAR",
    "F_DORIAN_SCALE",
    "F_LYDIAN_SCALE",
    "HARMONY_TRACK",
    "LYDIAN_BASS_FIFTHS_4BAR",
    "LYDIAN_BASS_ROOTS_4BAR",
    "LYDIAN_HARMONY",
    "LYDIAN_MODULATION_BAR",
    "LYDIAN_PITCH_CLASSES",
    "LYDIAN_PROGRESSION_4BAR",
    "MASTER_OGG_PATH",
    "OUTPUT_DIR",
    "ROOT_NOTE",
    "SAMPLE_RATE",
    "SAMPLES_PER_BAR",
    "SAMPLES_PER_BEAT",
    "SCALE",
    "SCALE_PITCH_CLASSES",
    "SWING",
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
    "build_modal_harmony_track",
    "format_timestamp",
    "freq_of",
    "modal_mode_for_bar",
    "step_to_sample",
]
