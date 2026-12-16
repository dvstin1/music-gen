# SPDX-License-Identifier: CC-BY-SA-4.0
# Copyright 2026 Dustin Massop
"""Archived v2 Pacific Meadow (112 BPM F Lydian/Dorian) synth_lead & arp_synth motifs.

Saved prior to the v3 F Dorian -> F Lydian modal arc flip and 4-bar call-and-response lead rewrite.
"""

from __future__ import annotations

TEMPO_BPM: int = 112
ROOT_NOTE: str = "F"
SCALE: str = "lydian"

# Archived v2 8-bar lead motif: (bar_in_8, step_in_bar, note, dur_steps, vel, pan)
SYNTH_LEAD_V2_8BAR: tuple[tuple[int, int, str, float, float, float], ...] = (
    (0, 0, "F4", 1.9, 0.90, -0.10),
    (0, 2, "C5", 1.9, 0.86, 0.08),
    (0, 4, "E5", 1.9, 0.90, -0.06),
    (0, 6, "G5", 2.4, 0.94, 0.12),
    (1, 0, "E4", 1.9, 0.86, -0.08),
    (1, 2, "B4", 1.9, 0.84, 0.10),
    (1, 4, "D5", 1.9, 0.88, -0.08),
    (1, 6, "A5", 2.3, 0.84, 0.10),
    (2, 0, "Db4", 1.9, 0.88, -0.12),
    (2, 2, "Ab4", 1.9, 0.84, 0.10),
    (2, 4, "C5", 1.9, 0.90, -0.06),
    (2, 6, "G5", 2.4, 0.92, 0.14),
    (3, 0, "Eb4", 1.9, 0.88, -0.10),
    (3, 2, "Bb4", 1.9, 0.86, 0.08),
    (3, 4, "C5", 1.9, 0.88, -0.06),
    (3, 6, "F5", 2.4, 0.90, 0.10),
    (4, 0, "Bb4", 1.9, 0.90, -0.10),
    (4, 2, "F5", 1.9, 0.88, 0.12),
    (4, 4, "A5", 1.9, 0.92, -0.08),
    (4, 6, "G5", 2.3, 0.86, 0.10),
    (5, 0, "A4", 1.9, 0.88, -0.08),
    (5, 2, "E5", 1.9, 0.84, 0.10),
    (5, 4, "G5", 1.9, 0.88, -0.06),
    (5, 6, "D5", 2.3, 0.82, 0.08),
    (6, 0, "G4", 1.9, 0.90, -0.12),
    (6, 2, "D5", 1.9, 0.86, 0.10),
    (6, 4, "F5", 1.9, 0.90, -0.06),
    (6, 6, "A5", 2.4, 0.94, 0.14),
    (7, 0, "G4", 1.9, 0.86, -0.08),
    (7, 2, "C5", 1.9, 0.86, 0.08),
    (7, 4, "D5", 1.9, 0.84, -0.06),
    (7, 6, "F5", 2.3, 0.88, 0.06),
)

ARP_V2_CHORD_TONES_8BAR: tuple[tuple[str, str, str, str], ...] = (
    ("A4", "C5", "E5", "G5"),
    ("G4", "B4", "D5", "A5"),
    ("F4", "Ab4", "C5", "G5"),
    ("G4", "Bb4", "C5", "F5"),
    ("D5", "F5", "A5", "C6"),
    ("C5", "E5", "G5", "D6"),
    ("Bb4", "D5", "F5", "A5"),
    ("F5", "G5", "Bb5", "D6"),
)
