# SPDX-License-Identifier: CC-BY-SA-4.0
# Copyright 2026 Dustin Massop
"""Archived v1 spacious cowbell hooks from sunset_remastered before exact-melody anchor.

Musical Context:
- Scale & Key: F Natural Minor (F, G, Ab, Bb, C, Db, Eb).
- Tempo: 130 BPM, 4/4 time.
- Progression: Fm9 -> Dbmaj7 -> Bbm7 -> Eb/C.
- Rhythmic Negative Space: ~40.6% (38.0 / 64 steps occupied).
- Voices (from ``synth.py``):
  - ``synth_grungy_cowbell_saw`` + ``+14 st`` 18 ms pitch-drop punch + ``effect_stereo_chorus``
"""

from __future__ import annotations

ROOT_NOTE: str = "F"
SCALE: str = "natural_minor"
TEMPO_BPM: int = 130

# (bar_in_4, step16, note_name, step_len, velocity)
COWBELL_HOOK_V1_MAIN: tuple[tuple[int, int, str, float, float], ...] = (
    (0, 0, "F4", 2.0, 1.00),
    (0, 3, "Ab4", 2.0, 0.90),
    (0, 6, "C5", 2.5, 0.98),
    (0, 10, "Bb4", 1.5, 0.88),
    (0, 12, "C5", 2.0, 0.96),
    (1, 0, "Db5", 2.5, 1.00),
    (1, 3, "C5", 2.0, 0.94),
    (1, 6, "Ab4", 2.0, 0.90),
    (1, 10, "F4", 2.0, 0.88),
    (2, 0, "Bb4", 2.0, 0.98),
    (2, 3, "Db5", 2.0, 0.94),
    (2, 6, "F5", 2.5, 1.00),
    (2, 10, "Eb5", 1.5, 0.92),
    (2, 12, "Db5", 2.0, 0.94),
    (3, 0, "Eb5", 2.5, 1.00),
    (3, 3, "C5", 2.0, 0.94),
    (3, 6, "Bb4", 2.0, 0.92),
    (3, 10, "Ab4", 1.5, 0.88),
    (3, 12, "G4", 1.5, 0.90),
)

COWBELL_HOOK_V1_HIGH: tuple[tuple[int, int, str, float, float], ...] = (
    (0, 0, "F5", 2.0, 0.98),
    (0, 3, "Ab5", 2.0, 0.90),
    (0, 6, "C6", 2.5, 1.00),
    (0, 10, "Bb5", 1.5, 0.88),
    (0, 12, "Ab5", 2.0, 0.94),
    (1, 0, "Db5", 2.5, 0.98),
    (1, 3, "F5", 2.0, 0.94),
    (1, 6, "Ab5", 2.0, 0.92),
    (1, 10, "C5", 2.0, 0.88),
    (2, 0, "Bb5", 2.0, 0.98),
    (2, 3, "Ab5", 2.0, 0.92),
    (2, 6, "F5", 2.5, 1.00),
    (2, 10, "Db5", 1.5, 0.90),
    (2, 12, "F5", 2.0, 0.94),
    (3, 0, "Eb5", 2.5, 1.00),
    (3, 3, "G5", 2.0, 0.94),
    (3, 6, "C6", 2.0, 0.98),
    (3, 10, "Bb5", 1.5, 0.90),
    (3, 12, "G5", 1.5, 0.88),
)
