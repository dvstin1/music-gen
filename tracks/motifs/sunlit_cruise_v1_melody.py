# SPDX-License-Identifier: CC-BY-SA-4.0
# Copyright 2026 Dustin Massop
"""Archived v1 F Major/Lydian melodies from sunlit_cruise before the unified-motif refinement.

Musical Context:
- Scale & Key: F Major / Lydian (F, G, A, Bb/B, C, D, E).
- Tempo: 112 BPM, 4/4 time.
- Progressions: Fmaj9 -> Em7 -> Dm9 -> Bbmaj7 and Fmaj9 -> G6/F -> Am7 -> Bbmaj7.
- Voices (from ``synth.py``):
  - ``synth_chill_lead`` + ``ping_pong_delay``
  - ``synth_marimba_xylophone`` + ``effect_dotted_delay``
"""

from __future__ import annotations

from typing import Optional

ROOT_NOTE: str = "F"
SCALE: str = "major_lydian"
TEMPO_BPM: int = 112

# (bar_0based, step_16, note_name, slide_from_note, step_len, vel)
LEAD_V1_VERSE: tuple[tuple[int, int, str, Optional[str], float, float], ...] = (
    (0, 0, "A4", None, 2.8, 0.92),
    (0, 3, "C5", "A4", 2.6, 0.96),
    (0, 6, "E5", None, 3.4, 1.00),
    (0, 10, "D5", "E5", 2.6, 0.94),
    (0, 13, "C5", None, 2.5, 0.90),
    (1, 0, "B4", "C5", 3.4, 0.96),
    (1, 4, "G4", None, 3.6, 0.88),
    (2, 0, "A4", None, 2.6, 0.92),
    (2, 3, "C5", None, 2.6, 0.94),
    (2, 6, "F5", "D5", 3.8, 1.00),
    (2, 11, "E5", None, 2.2, 0.94),
    (2, 14, "D5", None, 2.0, 0.92),
    (3, 0, "C5", "D5", 3.4, 0.96),
    (3, 4, "A4", None, 3.6, 0.90),
)

LEAD_V1_CHORUS: tuple[tuple[int, int, str, Optional[str], float, float], ...] = (
    (0, 0, "C5", None, 2.8, 0.96),
    (0, 3, "E5", "C5", 2.8, 1.00),
    (0, 6, "G5", "E5", 4.2, 1.02),
    (0, 11, "E5", None, 2.4, 0.94),
    (0, 14, "D5", None, 2.0, 0.92),
    (1, 0, "B4", None, 2.8, 0.96),
    (1, 3, "D5", "B4", 2.8, 0.98),
    (1, 6, "E5", None, 4.4, 1.00),
    (1, 12, "D5", "E5", 3.2, 0.92),
    (2, 0, "C5", None, 2.6, 0.96),
    (2, 3, "E5", None, 2.6, 0.98),
    (2, 6, "A5", "G5", 4.4, 1.04),
    (2, 11, "G5", None, 2.4, 0.98),
    (2, 14, "E5", None, 2.0, 0.94),
    (3, 0, "F5", "E5", 3.6, 1.02),
    (3, 4, "D5", None, 3.0, 0.96),
    (3, 8, "C5", "D5", 3.4, 0.94),
    (3, 12, "A4", None, 3.4, 0.90),
)

# (bar_0based, step_16, note_name, vel, pan)
BELL_V1_BRIDGE: tuple[tuple[int, int, str, float, float], ...] = (
    (0, 0, "F5", 0.80, -0.36),
    (0, 6, "A5", 0.84, 0.36),
    (0, 10, "C6", 0.82, -0.26),
    (0, 14, "G5", 0.76, 0.30),
    (1, 0, "B5", 0.86, -0.34),
    (1, 6, "D6", 0.84, 0.34),
    (1, 10, "B5", 0.80, -0.24),
    (1, 14, "G5", 0.76, 0.28),
    (2, 0, "A5", 0.82, -0.36),
    (2, 6, "E5", 0.80, 0.36),
    (2, 10, "C6", 0.86, -0.28),
    (2, 14, "A5", 0.78, 0.30),
    (3, 0, "F5", 0.84, -0.34),
    (3, 6, "A5", 0.88, 0.34),
    (3, 10, "D6", 0.86, -0.24),
    (3, 14, "C6", 0.80, 0.28),
)
