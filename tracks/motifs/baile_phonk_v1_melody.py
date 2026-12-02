# SPDX-License-Identifier: CC-BY-SA-4.0
# Copyright 2026 Dustin Massop
"""Archived v1 G Minor / Phrygian melodies from baile_phonk before the hook & drum upgrade.

Musical Context:
- Scale & Key: G Minor / Phrygian Dominant (G, A/Ab, Bb, C, D, Eb, F).
- Tempo: 136 BPM (regular & extended) / 96 BPM (slow), 4/4 time.
- Progression: Gm7 -> Ebmaj7 -> Cm7 -> Dsus4.
- Voices (from ``synth.py``):
  - ``synth_cowbell`` layered with ``synth_chip_lead``
  - ``synth_pluck_counter`` / ``synth_soft_bell_pluck`` (+12/+24 st octave backup)
"""

from __future__ import annotations

ROOT_NOTE: str = "G"
SCALE: str = "g_minor_phrygian_dominant"
TEMPO_BPM: int = 136

# (bar_in_4, step16, note_name, step_len, velocity)
MAIN_HOOK_V1_A: tuple[tuple[int, int, str, float, float], ...] = (
    (0, 0, "G4", 2.2, 1.00),
    (0, 3, "Bb4", 2.2, 0.94),
    (0, 6, "D5", 1.8, 0.98),
    (0, 8, "C5", 1.5, 0.88),
    (0, 10, "Bb4", 1.8, 0.92),
    (0, 12, "G4", 2.2, 0.90),
    (1, 0, "Eb5", 2.4, 1.00),
    (1, 3, "D5", 2.2, 0.95),
    (1, 6, "Bb4", 2.0, 0.90),
    (1, 10, "G4", 1.8, 0.86),
    (1, 12, "Bb4", 1.8, 0.92),
    (1, 14, "D5", 1.6, 0.90),
    (2, 0, "C5", 2.2, 0.98),
    (2, 3, "Eb5", 2.2, 0.96),
    (2, 6, "D5", 1.8, 0.94),
    (2, 8, "C5", 1.6, 0.88),
    (2, 10, "Bb4", 1.8, 0.92),
    (2, 12, "G4", 2.2, 0.90),
    (3, 0, "D5", 2.4, 1.00),
    (3, 3, "C5", 2.0, 0.92),
    (3, 6, "A4", 2.2, 0.94),
    (3, 10, "G4", 1.6, 0.88),
    (3, 12, "A4", 1.6, 0.90),
    (3, 14, "Bb4", 1.6, 0.94),
)

MAIN_HOOK_V1_B: tuple[tuple[int, int, str, float, float], ...] = (
    (0, 0, "G4", 2.2, 1.00),
    (0, 3, "Bb4", 2.2, 0.95),
    (0, 6, "D5", 1.8, 0.98),
    (0, 8, "C5", 1.5, 0.90),
    (0, 10, "Bb4", 1.8, 0.92),
    (0, 12, "G4", 2.2, 0.90),
    (1, 0, "Eb5", 2.4, 1.00),
    (1, 3, "D5", 2.2, 0.96),
    (1, 6, "Bb4", 2.0, 0.92),
    (1, 10, "G4", 1.8, 0.88),
    (1, 12, "Bb4", 1.8, 0.92),
    (1, 14, "D5", 1.6, 0.92),
    (2, 0, "C5", 2.2, 0.98),
    (2, 3, "Eb5", 2.2, 0.96),
    (2, 6, "F5", 1.8, 1.00),
    (2, 8, "Eb5", 1.6, 0.92),
    (2, 10, "D5", 1.8, 0.94),
    (2, 12, "Bb4", 2.2, 0.90),
    (3, 0, "D5", 2.4, 1.00),
    (3, 3, "C5", 1.8, 0.92),
    (3, 6, "Bb4", 1.8, 0.94),
    (3, 8, "Ab4", 2.2, 0.98),
    (3, 11, "G4", 1.6, 0.92),
    (3, 13, "Ab4", 1.2, 0.90),
    (3, 14, "G4", 1.6, 0.96),
)
