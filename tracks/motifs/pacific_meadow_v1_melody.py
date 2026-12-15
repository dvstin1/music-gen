# SPDX-License-Identifier: CC-BY-SA-4.0
# Copyright 2026 Dustin Massop
"""Archived v1 Pacific Meadow (102 BPM F Dorian) kalimba & bell call-and-response motifs.

Saved prior to the v2 112 BPM F Lydian/Dorian synth-lead, off-beat arp & groovy bass overhaul.
"""

from __future__ import annotations

TEMPO_BPM: int = 102
ROOT_NOTE: str = "F"
SCALE: str = "dorian"

# Original 4-bar F Dorian kalimba lead hook: (step_in_4bars, note, dur_steps, vel, prob, pan)
KALIMBA_V1_HOOK_4BAR: tuple[tuple[int, str, float, float, float, float], ...] = (
    (0, "F4", 2.0, 0.92, 1.00, -0.14),
    (3, "Ab4", 2.0, 0.84, 0.92, 0.12),
    (5, "C5", 2.0, 0.88, 1.00, -0.08),
    (7, "D5", 1.8, 0.84, 0.86, 0.16),
    (16, "C5", 2.0, 0.86, 1.00, -0.10),
    (19, "Bb4", 2.0, 0.82, 0.88, 0.14),
    (22, "G4", 2.2, 0.80, 0.94, -0.12),
    (32, "Ab4", 2.0, 0.88, 1.00, -0.16),
    (35, "C5", 2.0, 0.86, 0.90, 0.12),
    (37, "Eb5", 2.0, 0.90, 1.00, -0.06),
    (39, "F5", 1.8, 0.84, 0.82, 0.18),
    (48, "Eb5", 2.0, 0.86, 1.00, -0.12),
    (51, "C5", 2.0, 0.82, 0.86, 0.10),
    (54, "Bb4", 2.2, 0.78, 0.78, 0.04),
)

# Original 8-bar bell response answering inside kalimba rests
BELL_V1_RESPONSE_8BAR: tuple[tuple[int, int, str, float, float, float], ...] = (
    (1, 10, "F5", 2.0, 0.74, 0.24),
    (1, 13, "Eb5", 1.8, 0.66, -0.20),
    (3, 10, "G5", 2.0, 0.76, 0.26),
    (3, 12, "F5", 2.0, 0.70, -0.22),
    (5, 10, "D5", 2.0, 0.72, 0.22),
    (5, 13, "C5", 1.8, 0.64, -0.18),
    (7, 10, "G5", 2.0, 0.78, 0.26),
    (7, 13, "F5", 1.8, 0.72, -0.20),
)
