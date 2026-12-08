# SPDX-License-Identifier: CC-BY-SA-4.0
# Copyright 2026 Dustin Massop
"""Keygen Horizon config: 152 BPM, 68 bars (~107.36s / 01:47), F# Minor / Dorian."""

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

TRACK_ID: str = "keygen_horizon"
TRACK_TITLE: str = "Keygen Horizon (152 BPM Late-90s Cracktro)"

BPM: int = 152
BEATS_PER_BAR: int = 4
TOTAL_BARS: int = 68
ROOT_NOTE: str = "F#"
SCALE: str = "dorian"

# Exact integer timing: floor(44100 * 60 / 152) == 17407 samples/beat
SAMPLES_PER_BEAT: int = (SAMPLE_RATE * 60) // BPM  # 17407
SAMPLES_PER_BAR: int = SAMPLES_PER_BEAT * BEATS_PER_BAR  # 69628
TOTAL_SAMPLES: int = SAMPLES_PER_BAR * TOTAL_BARS  # 4,734,704
TOTAL_DURATION_SECONDS: float = TOTAL_SAMPLES / float(SAMPLE_RATE)  # ~107.36s / 01:47

# 6 live-looper / stem layers (plus stem_bass.ogg mapped to bass_tracker_bounce under --stems)
TRACK_NAMES: tuple[str, ...] = (
    "drums_tracker",
    "bass_tracker_bounce",
    "lead_opl_fm",
    "counter_chip_arp",
    "orch_stab_hits",
    "pad_democrystal",
)

OUTPUT_DIR: Path = track_output_dir(TRACK_ID)
MASTER_OGG_PATH: Path = track_master_ogg(TRACK_ID)
ARRANGEMENT_MAP_PATH: Path = track_map_path(TRACK_ID)

# F# Minor / Dorian pitch table across octaves 1-6 (includes D natural for Dmaj7/Bm7 & F/E# for C#7)
F_SHARP_DORIAN_SCALE: dict[str, float] = {
    **build_scale_table("F#", "natural_minor", min_octave=1, max_octave=6, prefer_flats=False),
    **build_scale_table("F#", "dorian", min_octave=1, max_octave=6, prefer_flats=False),
    **{f"F{oct_i}": note_to_freq(f"F{oct_i}") for oct_i in range(1, 7)},
}

SCALE_PITCH_CLASSES: tuple[str, ...] = ("F#", "G#", "A", "B", "C#", "D", "D#", "E")

# 8-bar F# Minor / Dorian cracktro progression:
# Bars 1-4: F#m7 -> Dmaj7 -> E6 -> C#m7
# Bars 5-8: F#m7 -> Dmaj7 -> Bm7 -> C#7
CHORD_PROGRESSION_8BAR: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("F#m7", ("F#4", "A4", "C#5", "E5")),
    ("Dmaj7", ("D4", "F#4", "A4", "C#5")),
    ("E6", ("E4", "G#4", "B4", "C#5")),
    ("C#m7", ("C#4", "E4", "G#4", "B4")),
    ("F#m7", ("F#4", "A4", "C#5", "E5")),
    ("Dmaj7", ("D4", "F#4", "A4", "C#5")),
    ("Bm7", ("B3", "D4", "F#4", "A4")),
    ("C#7", ("C#4", "F4", "G#4", "B4")),
)

# Matching bass roots, tracker 0xy hex arpeggio codes, and orchestra stab qualities per bar
BASS_ROOT_8BAR: tuple[str, ...] = ("F#2", "D2", "E2", "C#2", "F#2", "D2", "B1", "C#2")
ARP_CODES_8BAR: tuple[tuple[str, str], ...] = (
    ("F#4", "037"),  # F#m triad
    ("D4", "047"),   # D major triad
    ("E4", "049"),   # E6 sparkle
    ("C#4", "037"),  # C#m triad
    ("F#4", "03A"),  # F#m7 blur
    ("D4", "04B"),   # Dmaj7 blur
    ("B3", "037"),   # Bm triad
    ("C#4", "04A"),  # C#7 dominant turnaround
)
ORCH_STAB_8BAR: tuple[tuple[str, str], ...] = (
    ("F#4", "minor"),
    ("D4", "major"),
    ("E4", "major"),
    ("C#4", "minor"),
    ("F#4", "minor"),
    ("D4", "major"),
    ("B3", "minor"),
    ("C#4", "major"),
)


def build_harmony_track(total_bars: int = TOTAL_BARS) -> HarmonyTrack:
    """Build bar-indexed HarmonyTrack cycling F#m7 -> Dmaj7 -> E6 -> C#m7 / Bm7 -> C#7."""
    n_bars = int(total_bars)
    spans: list[tuple[int, int, str, tuple[str, ...]]] = []
    for bar_num in range(1, n_bars + 1):
        if bar_num == n_bars:
            # Final decisive F#m7 / F# cracktro cadence resolution
            ch_name, ch_notes = "F#m7", ("F#4", "A4", "C#5", "E5")
        elif bar_num == n_bars - 1:
            ch_name, ch_notes = "C#7", ("C#4", "F4", "G#4", "B4")
        else:
            ch_name, ch_notes = CHORD_PROGRESSION_8BAR[(bar_num - 1) % len(CHORD_PROGRESSION_8BAR)]
        spans.append((bar_num, bar_num, ch_name, ch_notes))
    return HarmonyTrack.from_progression(spans, SCALE_PITCH_CLASSES)


HARMONY_TRACK: HarmonyTrack = build_harmony_track(TOTAL_BARS)


def freq_of(note_name: str) -> float:
    """Resolve note frequency from F# Dorian scale table or general pitch helper."""
    if note_name in F_SHARP_DORIAN_SCALE:
        return F_SHARP_DORIAN_SCALE[note_name]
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
    "ARP_CODES_8BAR",
    "ARRANGEMENT_MAP_PATH",
    "BASS_ROOT_8BAR",
    "BEATS_PER_BAR",
    "BPM",
    "CHORD_PROGRESSION_8BAR",
    "F_SHARP_DORIAN_SCALE",
    "HARMONY_TRACK",
    "MASTER_OGG_PATH",
    "ORCH_STAB_8BAR",
    "OUTPUT_DIR",
    "ROOT_NOTE",
    "SAMPLE_RATE",
    "SAMPLES_PER_BAR",
    "SAMPLES_PER_BEAT",
    "SCALE",
    "SCALE_PITCH_CLASSES",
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
    "step_to_sample",
]
