# SPDX-License-Identifier: CC-BY-SA-4.0
# Copyright 2026 Dustin Massop
"""Archived v2 G Minor / Phrygian melodies from baile_phonk before the 3-note staccato rework.

Musical Context:
- Scale & Key: G Minor / Phrygian Dominant (G, A/Ab, Bb, C, D, Eb, F).
- Tempo: 136 BPM (regular & extended) / 96 BPM (slow), 4/4 time.
- Progression: Gm7 -> Ebmaj7 -> Cm7 -> Dsus4.
- Voices (from ``synth.py``):
  - Layered detuned ``synth_cowbell`` + stereo saw + ``synth_chip_lead``
  - ``synth_pluck_counter`` / ``synth_soft_bell_pluck`` (+12/+24 st octave backup)
"""

from __future__ import annotations

ROOT_NOTE: str = "G"
SCALE: str = "g_minor_phrygian_dominant"
TEMPO_BPM: int = 136

# (bar_in_4, step16, note_name, step_len, velocity)
MAIN_HOOK_V2_A: tuple[tuple[int, int, str, float, float], ...] = (
    (0, 0, "G4", 1.6, 1.00),
    (0, 2, "G4", 0.9, 0.88),
    (0, 3, "Bb4", 2.4, 0.98),
    (0, 6, "D5", 1.8, 1.00),
    (0, 8, "C5", 1.4, 0.92),
    (0, 10, "Bb4", 2.0, 0.96),
    (1, 0, "Eb5", 2.2, 1.00),
    (1, 3, "D5", 2.0, 0.96),
    (1, 6, "Bb4", 1.6, 0.92),
    (1, 8, "G4", 2.0, 0.90),
    (1, 14, "Bb4", 1.0, 0.88),
    (1, 15, "C5", 0.9, 0.94),
    (2, 0, "C5", 1.6, 1.00),
    (2, 2, "C5", 0.9, 0.88),
    (2, 3, "Eb5", 2.4, 1.00),
    (2, 6, "D5", 1.8, 0.96),
    (2, 8, "C5", 1.4, 0.90),
    (2, 10, "Bb4", 2.0, 0.94),
    (3, 0, "D5", 2.2, 1.00),
    (3, 3, "C5", 1.6, 0.92),
    (3, 6, "A4", 2.0, 0.95),
    (3, 8, "G4", 2.0, 0.96),
    (3, 14, "D5", 1.5, 0.94),
)

MAIN_HOOK_V2_B: tuple[tuple[int, int, str, float, float], ...] = (
    (0, 0, "G4", 1.6, 1.00),
    (0, 2, "G4", 0.9, 0.88),
    (0, 3, "Bb4", 2.4, 0.98),
    (0, 6, "D5", 1.8, 1.00),
    (0, 8, "C5", 1.4, 0.92),
    (0, 10, "Bb4", 2.0, 0.96),
    (1, 0, "Eb5", 2.2, 1.00),
    (1, 3, "D5", 2.0, 0.96),
    (1, 6, "Bb4", 1.6, 0.92),
    (1, 8, "G4", 2.0, 0.90),
    (1, 14, "Bb4", 1.0, 0.88),
    (1, 15, "C5", 0.9, 0.94),
    (2, 0, "C5", 1.6, 1.00),
    (2, 2, "C5", 0.9, 0.88),
    (2, 3, "Eb5", 2.4, 1.00),
    (2, 6, "F5", 1.8, 1.00),
    (2, 8, "Eb5", 1.4, 0.94),
    (2, 10, "D5", 2.0, 0.96),
    (3, 0, "D5", 2.2, 1.00),
    (3, 3, "Bb4", 1.6, 0.94),
    (3, 6, "Ab4", 2.0, 1.00),
    (3, 8, "G4", 2.2, 0.98),
    (3, 14, "Ab4", 0.9, 0.92),
    (3, 15, "G4", 0.9, 0.96),
)
