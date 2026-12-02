# SPDX-License-Identifier: CC-BY-SA-4.0
# Copyright 2026 Dustin Massop
"""Archived v3 3-note staccato ostinato from baile_phonk before the sparse hook & formant stab overhaul.

Musical Context:
- Scale & Key: G Minor / Phrygian Dominant (G, Bb, D + occasional Eb turnaround).
- Tempo: 136 BPM (regular & extended) / 96 BPM (slow), 4/4 time.
- Voices (from ``synth.py``):
  - Layered detuned ``synth_cowbell`` + stereo saw + ``synth_chip_lead``
  - ``synth_pluck_counter`` / ``synth_soft_bell_pluck`` (+12/+24 st + 1/32nd stutters)
"""

from __future__ import annotations

ROOT_NOTE: str = "G"
SCALE: str = "g_minor_phrygian_dominant"
TEMPO_BPM: int = 136

# (bar_in_4, step16, note_name, step_len, velocity)
MAIN_HOOK_V3_A: tuple[tuple[int, int, str, float, float], ...] = (
    (0, 0, "G4", 1.15, 1.00),
    (0, 3, "Bb4", 1.15, 0.96),
    (0, 6, "D5", 1.05, 1.00),
    (0, 8, "G4", 0.62, 0.90),
    (0, 10, "Bb4", 1.15, 0.96),
    (1, 0, "D5", 1.15, 1.00),
    (1, 3, "Bb4", 1.15, 0.96),
    (1, 6, "G4", 1.15, 0.98),
    (1, 10, "Bb4", 0.62, 0.92),
    (1, 12, "D5", 0.62, 0.95),
    (1, 14, "Bb4", 0.62, 0.90),
    (2, 0, "G4", 1.15, 1.00),
    (2, 3, "Bb4", 1.15, 0.96),
    (2, 6, "D5", 1.05, 1.00),
    (2, 8, "G4", 0.62, 0.90),
    (2, 10, "Bb4", 1.15, 0.96),
    (3, 0, "D5", 1.15, 1.00),
    (3, 3, "Bb4", 1.15, 0.96),
    (3, 6, "G4", 1.15, 0.98),
    (3, 10, "Bb4", 0.62, 0.92),
    (3, 12, "D5", 0.62, 0.95),
    (3, 14, "Eb5", 0.62, 0.98),
)

MAIN_HOOK_V3_B: tuple[tuple[int, int, str, float, float], ...] = (
    (0, 0, "G4", 1.15, 1.00),
    (0, 3, "Bb4", 1.15, 0.96),
    (0, 6, "D5", 1.05, 1.00),
    (0, 8, "G4", 0.62, 0.92),
    (0, 10, "Bb4", 1.15, 0.96),
    (1, 0, "D5", 1.15, 1.00),
    (1, 3, "Bb4", 1.15, 0.96),
    (1, 6, "G4", 1.15, 0.98),
    (1, 10, "Bb4", 0.62, 0.92),
    (1, 12, "D5", 0.62, 0.95),
    (1, 14, "Bb4", 0.62, 0.92),
    (2, 0, "G4", 1.15, 1.00),
    (2, 3, "Bb4", 1.15, 0.96),
    (2, 6, "D5", 1.05, 1.00),
    (2, 8, "G4", 0.62, 0.92),
    (2, 10, "Bb4", 1.15, 0.96),
    (3, 0, "Eb5", 1.15, 1.00),
    (3, 3, "D5", 1.15, 0.98),
    (3, 6, "Bb4", 1.15, 0.96),
    (3, 10, "G4", 0.62, 0.94),
    (3, 12, "Bb4", 0.62, 0.94),
    (3, 14, "Eb5", 0.62, 0.98),
)
