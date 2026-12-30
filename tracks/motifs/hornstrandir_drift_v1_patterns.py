# SPDX-License-Identifier: CC-BY-SA-4.0
# Copyright 2026 Dustin Massop
"""Archived v1 Hornstrandir Drift melodic & pluck patterns (Eb Major / C Natural Minor).

Saved prior to the v2 creative Future Bass upgrade (vocal-pad choir ambience, FM pluck
replacement, high-register vocal chops & crystalline arps, boosted gliding sub-bass, and
plate-reverb drum bus).
"""

from __future__ import annotations

ROOT_NOTE: str = "Eb"
SCALE: str = "major"

INTRO_BELL_MOTIF_V1: tuple[tuple[int, str, float, float], ...] = (
    (0, "Eb5", 0.72, -0.22),
    (6, "Bb4", 0.58, 0.24),
    (12, "G4", 0.52, -0.10),
)

VERSE_KALIMBA_ARPS_V1: tuple[tuple[tuple[int, str, float], ...], ...] = (
    ((0, "Eb4", -0.25), (3, "G4", 0.18), (6, "Bb4", -0.12), (10, "C5", 0.25)),
    ((0, "F4", -0.20), (3, "Bb4", 0.22), (6, "D5", -0.15)),
    ((0, "G4", -0.25), (3, "Bb4", 0.18), (6, "Eb5", 0.25), (12, "D5", -0.18)),
    ((0, "Bb4", -0.20), (6, "G4", 0.20), (10, "Eb4", -0.10)),
)

DROP_A_CHIME_LEAD_V1: tuple[tuple[int, int, str, float, float, float], ...] = (
    (0, 0, "G5", 1.25, 0.84, -0.14),
    (0, 6, "Eb5", 1.00, 0.78, 0.16),
    (0, 10, "C5", 1.25, 0.74, -0.08),
    (1, 4, "D5", 1.50, 0.76, 0.14),
    (2, 0, "Eb5", 1.25, 0.82, -0.12),
    (2, 6, "G5", 1.25, 0.86, 0.18),
    (2, 12, "Bb5", 1.00, 0.78, -0.16),
    (3, 2, "G5", 1.50, 0.72, 0.10),
)
