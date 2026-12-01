# SPDX-License-Identifier: CC-BY-SA-4.0
# Copyright 2026 Dustin Massop
"""Archived upbeat D Dorian chiptune lead & counter-melody motifs.

Originally composed for the first (accelerating) version of ``risset_glitch``
and saved here for clean reuse in future upbeat / melodic chiptune tracks.

Musical Context:
- Scale & Key: D Dorian (D, E, F, G, A, B, C) — bright minor with raised 6th (B).
- Tempo Feel: Energetic 110-150 BPM driving feel (or accelerating 75->150 BPM Risset).
- Chord Progression (4-chord loop):
    Dm9  (D3, F3, A3, C4, E4)
    G9   (G2, B2, D3, F3, A3)
    Fmaj7 (F2, A2, C3, E3, G3)
    Am9  (A2, C3, E3, G3, B3)

Recommended Voice Settings (from ``synth.py``):
- Lead: ``synth_chip_lead(freq, duration, slide_from_freq=..., vibrato_hz=5.6, vibrato_depth=0.0085)``
  (25% pulse wave + slightly detuned companion pulse + octave-down triangle sub-oscillator,
  delayed expressive vibrato, portamento glide, paired with 0.32s stereo ping-pong delay).
- Counter-Melody: ``synth_pluck_counter(freq, duration=0.22, fm_ratio=2.0, fm_index=2.8..3.6)``
  (2-operator bell FM + bandpass-filtered square sparkle, paired with 0.24s stereo ping-pong delay).
"""

from __future__ import annotations

from typing import Optional

ROOT_NOTE: str = "D"
SCALE: str = "dorian"
RECOMMENDED_BPM_RANGE: tuple[float, float] = (110.0, 150.0)

LEAD_VOICE_PRESET: dict[str, float | str] = {
    "synth": "synth_chip_lead",
    "vibrato_hz": 5.6,
    "vibrato_depth": 0.0085,
    "delay_sec": 0.32,
    "delay_feedback": 0.44,
    "delay_mix": 0.34,
}

COUNTER_VOICE_PRESET: dict[str, float | str] = {
    "synth": "synth_pluck_counter",
    "note_duration_sec": 0.22,
    "fm_ratio": 2.0,
    "fm_index_main": 2.8,
    "fm_index_climax": 3.6,
    "delay_sec": 0.24,
    "delay_feedback": 0.38,
    "delay_mix": 0.30,
}

# 4-chord D Dorian harmonic progression
CHORD_PROGRESSION: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("Dm9", ("D3", "F3", "A3", "C4", "E4")),
    ("G9", ("G2", "B2", "D3", "F3", "A3")),
    ("Fmaj7", ("F2", "A2", "C3", "E3", "G3")),
    ("Am9", ("A2", "C3", "E3", "G3", "B3")),
)

# 16-beat lead melody phrases: (beat_offset, note_name, duration_beats, slide_from_note)
LEAD_MELODY_A: tuple[tuple[float, str, float, Optional[str]], ...] = (
    (0.0, "D5", 1.4, None),
    (1.5, "F5", 0.9, "E5"),
    (2.5, "A5", 1.3, None),
    (4.0, "G5", 1.4, "A5"),
    (5.5, "F5", 0.9, None),
    (6.5, "E5", 1.3, None),
    (8.0, "F5", 1.4, "D5"),
    (9.5, "A5", 0.9, None),
    (10.5, "C6", 1.4, "B5"),
    (12.0, "B5", 1.4, None),
    (13.5, "A5", 0.9, None),
    (14.5, "G5", 0.7, None),
    (15.25, "E5", 0.7, None),
)

# Variation B: soaring Dorian B-natural lift & heroic cadence
LEAD_MELODY_B: tuple[tuple[float, str, float, Optional[str]], ...] = (
    (0.0, "A5", 1.4, "F5"),
    (1.5, "B5", 0.9, None),
    (2.5, "C6", 1.3, None),
    (4.0, "D6", 1.8, "C6"),
    (6.0, "C6", 0.9, None),
    (7.0, "A5", 0.9, None),
    (8.0, "G5", 1.4, "A5"),
    (9.5, "F5", 0.9, None),
    (10.5, "E5", 1.3, None),
    (12.0, "F5", 1.0, None),
    (13.0, "G5", 0.9, None),
    (14.0, "A5", 1.8, "G5"),
)

# Sparse echoing breakdown / outro lead phrase
LEAD_MELODY_SPARSE: tuple[tuple[float, str, float, Optional[str]], ...] = (
    (0.0, "A5", 2.8, "F5"),
    (4.0, "B5", 2.6, "A5"),
    (8.0, "C6", 2.8, None),
    (12.0, "D6", 3.2, "C6"),
)

# Syncopated offbeat counter-melody pluck notes & 4-beat pattern:
# (beat_offset_in_4, index_into_COUNTER_SCALE_NOTES, stereo_pan)
COUNTER_SCALE_NOTES: tuple[str, ...] = (
    "D4",
    "E4",
    "F4",
    "G4",
    "A4",
    "B4",
    "C5",
    "D5",
    "E5",
    "F5",
)

COUNTER_PLUCK_PATTERN: tuple[tuple[float, int, float], ...] = (
    (0.50, 4, -0.45),
    (1.00, 6, 0.45),
    (2.00, 7, -0.35),
    (2.50, 5, 0.35),
    (3.25, 8, -0.48),
    (3.75, 4, 0.48),
)
