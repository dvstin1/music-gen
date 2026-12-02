# SPDX-License-Identifier: CC-BY-SA-4.0
# Copyright 2026 Dustin Massop
"""Archived v2 Bird Bath sustained-chord chill arrangement (G2->D2->F2->C2).

Saved from ``tracks/bird_bath/patterns.py`` prior to the full phase-locked
Risset re-architecture so these warm sustained chord voicings, whole-note bass
progression, spacious calm lead phrases, and raindrop triad settings can be
reused cleanly in future regular-grid chill/ambient compositions.
"""

from __future__ import annotations

from typing import Optional

ROOT_NOTE: str = "G"
SCALE: str = "dorian"
RECOMMENDED_BPM_RANGE: tuple[float, float] = (68.0, 96.0)

# Sustained whole-note (1n) bass progression
BASS_PROGRESSION_V2: tuple[str, ...] = ("G2", "D2", "F2", "C2")
BASS_LPF_HZ_V2: float = 220.0

# Warm sustained 4-bar chord voicings: Gm7 -> Dm7 -> Fmaj7 -> Cadd9
CHORD_PROGRESSION_V2: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("Gm7", ("G2", "D3", "F3", "Bb3")),
    ("Dm7", ("D2", "A2", "C3", "F3")),
    ("Fmaj7", ("F2", "C3", "E3", "A3")),
    ("Cadd9", ("C2", "G2", "D3", "E3")),
)

# Matching consonant triad specs for mod-3 / div-3 raindrop voicings
CHORD_TRIAD_SPECS_V2: tuple[tuple[str, tuple[int, int, int]], ...] = (
    ("G3", (0, 3, 7)),
    ("D3", (0, 3, 7)),
    ("F3", (0, 4, 7)),
    ("C3", (0, 4, 7)),
)

RAINDROP_SEED_V2: int = 40503
RAINDROP_REST_PROB_V2: float = 0.45

# Calm 16-beat lead phrases harmonized over Gm7 -> Dm7 -> Fmaj7 -> Cadd9
# Tuple format: (beat_offset, note_name, duration_beats, slide_from_note)
LEAD_CALM_V2_A: tuple[tuple[float, str, float, Optional[str]], ...] = (
    (0.0, "D5", 2.4, None),
    (4.5, "A4", 2.2, "C5"),
    (8.0, "C5", 2.6, None),
    (12.5, "G4", 2.4, "A4"),
)

LEAD_CALM_V2_B: tuple[tuple[float, str, float, Optional[str]], ...] = (
    (0.0, "Bb4", 2.2, None),
    (2.5, "D5", 1.2, None),
    (4.0, "C5", 2.4, "D5"),
    (8.5, "A4", 2.5, None),
    (12.0, "G4", 2.6, "A4"),
)

LEAD_CALM_V2_BREAKDOWN: tuple[tuple[float, str, float, Optional[str]], ...] = (
    (0.0, "D5", 3.0, None),
    (8.0, "C5", 3.0, "D5"),
)

LEAD_CALM_V2_OUTRO: tuple[tuple[float, str, float, Optional[str]], ...] = (
    (0.0, "D5", 3.2, None),
    (8.0, "G4", 3.2, "A4"),
)

# Dual-phase cascade & Stream B bridge defaults saved for reference
PERC_PHRASE_ACTIVE_S_V2: float = 6.0
PERC_PHRASE_REST_S_V2: float = 3.0
PERC_BRIDGE_PATTERN_V2: dict[int, tuple[str, float, float]] = {
    0: ("wood_click", 0.30, -0.22),
    2: ("airy_hat", 0.22, 0.24),
    3: ("rim_tick", 0.26, 0.16),
    5: ("wood_click", 0.27, -0.18),
    7: ("airy_hat", 0.20, -0.24),
}
