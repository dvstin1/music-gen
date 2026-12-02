# SPDX-License-Identifier: CC-BY-SA-4.0
# Copyright 2026 Dustin Massop
"""Archived v1 Bird Bath F Natural Minor call-and-response melody & chord motifs.

Originally composed inline in ``tracks/bird_bath/song.py`` prior to the calm,
spacious Fold4Wrap5-inspired Risset thinning, modulo-3/div-3 raindrop triad,
whole-note G2->D2->F2->C2 bass anchor, and minimal 4-slice percussion refinement.
"""

from __future__ import annotations

from typing import Optional

ROOT_NOTE: str = "F"
SCALE: str = "natural_minor"
BPM_RANGE: tuple[float, float] = (58.0, 116.0)

# Original 4-bar F Natural Minor chord progression: Fm7 -> Dbmaj7 -> Bbm7 -> Csus4
CHORD_PROGRESSION_V1: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("Fm7", ("F2", "C3", "Eb3", "Ab3")),
    ("Dbmaj7", ("Db2", "Ab2", "C3", "F3")),
    ("Bbm7", ("Bb2", "F3", "Ab3", "Db4")),
    ("Csus4", ("C2", "G2", "C3", "F3")),
)

# Original matching bass roots: F1 -> Db1 -> Bb0 -> C1
BASS_PROGRESSION_V1: tuple[tuple[str, str], ...] = (
    ("F1", "C2"),
    ("Db1", "Ab1"),
    ("Bb0", "F1"),
    ("C1", "G1"),
)

# Original 16-beat wistful lead phrases: (beat_offset, note_name, duration_beats, slide_from)
LEAD_MOTIF_V1_A: tuple[tuple[float, str, float, Optional[str]], ...] = (
    (0.0, "C5", 1.4, None),
    (1.5, "Ab4", 0.9, None),
    (2.5, "Bb4", 0.9, None),
    (4.0, "Ab4", 1.3, "Bb4"),
    (5.5, "F4", 1.1, None),
    (8.0, "Bb4", 0.9, None),
    (9.0, "C5", 1.3, None),
    (10.5, "Eb5", 0.8, None),
    (12.0, "C5", 1.8, "Eb5"),
)

LEAD_MOTIF_V1_B: tuple[tuple[float, str, float, Optional[str]], ...] = (
    (0.0, "C5", 1.4, None),
    (1.5, "Eb5", 0.9, None),
    (2.5, "F5", 1.0, "Eb5"),
    (4.0, "Eb5", 1.3, None),
    (5.5, "C5", 1.1, None),
    (8.0, "Bb4", 1.3, None),
    (9.5, "Ab4", 0.9, None),
    (10.5, "G4", 0.8, None),
    (12.0, "F4", 2.0, "G4"),
)

LEAD_BREAKDOWN_V1: tuple[tuple[float, str, float, Optional[str]], ...] = (
    (0.0, "C5", 2.0, None),
    (2.5, "Eb5", 1.2, None),
    (4.0, "Ab4", 2.2, "Bb4"),
)

LEAD_OUTRO_V1: tuple[tuple[float, str, float, Optional[str]], ...] = (
    (0.0, "C5", 2.4, None),
    (4.0, "Ab4", 2.4, "Bb4"),
    (8.0, "Eb5", 2.2, "C5"),
)

# Original call-and-response secondary bell patterns: (beat_offset, note_name, dur_s, vel, pan)
PLUCK_CALL_RESPONSE_V1: tuple[tuple[float, str, float, float, float], ...] = (
    (3.25, "F5", 0.42, 0.72, 0.36),
    (3.75, "Eb5", 0.38, 0.64, -0.32),
    (6.75, "C5", 0.44, 0.78, 0.40),
    (7.25, "Ab4", 0.44, 0.70, -0.38),
    (7.75, "Bb4", 0.36, 0.66, 0.28),
    (11.25, "F5", 0.42, 0.74, -0.40),
    (11.75, "C5", 0.38, 0.68, 0.34),
    (14.50, "G4", 0.46, 0.76, -0.36),
    (15.00, "Bb4", 0.44, 0.72, 0.38),
    (15.50, "C5", 0.48, 0.78, -0.26),
)

PLUCK_UNDERSTATED_V1: tuple[tuple[float, str, float, float, float], ...] = (
    (0.0, "C5", 0.55, 0.74, 0.22),
    (2.0, "Ab4", 0.50, 0.66, -0.26),
    (4.0, "Ab4", 0.55, 0.70, 0.26),
    (6.0, "F4", 0.55, 0.64, -0.22),
    (8.0, "Bb4", 0.52, 0.72, 0.28),
    (10.0, "Eb5", 0.56, 0.76, -0.30),
    (12.0, "C5", 0.60, 0.74, 0.24),
    (14.5, "G4", 0.52, 0.66, -0.24),
)

PLUCK_BREAKDOWN_RELAY_V1: tuple[tuple[float, str, float, float, float], ...] = (
    (6.75, "F5", 0.46, 0.68, 0.38),
    (8.00, "Bb4", 0.58, 0.80, -0.28),
    (9.50, "C5", 0.54, 0.78, 0.30),
    (11.00, "Eb5", 0.62, 0.84, -0.34),
    (12.50, "C5", 0.60, 0.78, 0.32),
    (14.50, "G4", 0.58, 0.72, -0.26),
)

PLUCK_OUTRO_WHISPER_V1: tuple[tuple[float, str, float, float, float], ...] = (
    (6.75, "F5", 0.52, 0.66, 0.36),
    (11.50, "C5", 0.60, 0.62, -0.36),
    (14.50, "Ab4", 0.64, 0.56, 0.28),
)
