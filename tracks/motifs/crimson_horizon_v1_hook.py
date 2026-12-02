# SPDX-License-Identifier: CC-BY-SA-4.0
# Copyright 2026 Dustin Massop
"""Archived v1 F Minor/Dorian anthem hook from crimson_horizon before the 8-bar melody rework.

Musical Context:
- Scale & Key: F Minor / Dorian (F, G, Ab, Bb, C, Db, Eb).
- Tempo: 128 BPM, 4/4 time.
- Progression: Fm9 -> Dbmaj7 -> Abmaj7 -> Eb6 / Csus4.
- Voices (from ``synth.py``):
  - ``synth_80s_polysynth`` + ``synth_chill_lead`` unison stack + ``effect_stereo_chorus``
"""

from __future__ import annotations

ROOT_NOTE: str = "F"
SCALE: str = "f_minor_dorian"
TEMPO_BPM: int = 128

# (bar_in_4, step16, note_name, step_len, velocity)
ANTHEM_HOOK_V1: tuple[tuple[int, int, str, float, float], ...] = (
    (0, 0, "C5", 2.8, 1.00),
    (0, 3, "Eb5", 2.6, 0.96),
    (0, 6, "G5", 4.2, 1.00),
    (0, 12, "F5", 3.4, 0.94),
    (1, 0, "Eb5", 2.8, 0.98),
    (1, 3, "C5", 2.6, 0.94),
    (1, 6, "Ab4", 4.0, 0.92),
    (1, 12, "C5", 3.2, 0.94),
    (2, 0, "Eb5", 2.6, 0.98),
    (2, 3, "G5", 2.6, 1.00),
    (2, 6, "Ab5", 4.4, 1.00),
    (2, 12, "G5", 3.4, 0.96),
    (3, 0, "F5", 2.6, 0.98),
    (3, 3, "Eb5", 2.6, 0.96),
    (3, 6, "C5", 5.2, 0.98),
    (3, 14, "Bb4", 1.8, 0.90),
)
