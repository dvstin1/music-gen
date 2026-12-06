# SPDX-License-Identifier: CC-BY-SA-4.0
# Copyright 2026 Dustin Massop
"""Archived v1 jazz-fusion, SRV solo ending & nylon outro melodies from trackside_farewell.

Preserved prior to the F Major Pentatonic Yacht-Soul melodic revision per the
Audio-Preserving Stem Edit Rule.

Musical Context:
- Key & Scale: F Major / D Dorian -> D Blues / Mixolydian -> F Major.
- Tempo: 108 BPM, 4/4 time, 81 bars (180.00s exact).
- Original Progression: 5-bar extended jazz cycle (Fmaj9 -> Em7 -> Dm9 -> Bbmaj7 -> C13sus4),
  Section B D Blues ending (A7#9 -> G9 -> D7 -> C13sus4), and Fmaj9 classical nylon outro.
- Recommended Voices (from ``synth.py``):
  - ``synth_epiano_chord`` + ``effect_stereo_chorus`` + ``effect_tape_wobble``
  - ``synth_80s_polysynth`` & ``synth_analog_strings``
  - ``synth_metal_guitar`` via ``ArticulationVoice`` + ``amp_cab_sim``
  - ``synth_nylon_guitar`` + ``stereo_reverb_swell``
"""

from __future__ import annotations

ROOT_NOTE: str = "F"
SCALE: str = "major"
TEMPO_BPM: int = 108

# Original v1 extended jazz voicings (Bars 1-38, 60-81)
FUSION_VOICINGS_V1: dict[str, tuple[str, ...]] = {
    "Fmaj9": ("F3", "A3", "C4", "E4", "G4"),
    "Em7": ("E3", "G3", "B3", "D4", "G4"),
    "Dm9": ("D3", "F3", "A3", "C4", "E4"),
    "Bbmaj7": ("Bb2", "D3", "F3", "A3", "D4"),
    "C13sus4": ("C3", "F3", "G3", "Bb3", "D4", "A4"),
    "Gm9": ("G3", "Bb3", "D4", "F4", "A4"),
    "Am7": ("A3", "C4", "E4", "G4"),
}

# Original v1 Intro sunrise Rhodes bell melody (bar_num -> ((step, note, dur_steps, gain), ...))
RHODES_INTRO_V1: dict[int, tuple[tuple[int, str, float, float], ...]] = {
    1: ((0, "G4", 6.0, 0.42), (8, "A4", 4.0, 0.46), (12, "C5", 4.0, 0.50)),
    2: ((0, "A4", 8.0, 0.44), (10, "G4", 6.0, 0.40)),
    3: ((0, "G4", 6.0, 0.42), (8, "E4", 6.0, 0.38)),
    4: ((0, "F4", 6.0, 0.45), (8, "A4", 4.0, 0.48), (12, "G4", 4.0, 0.42)),
    5: ((0, "D4", 6.0, 0.40), (8, "F4", 6.0, 0.46)),
    6: ((0, "G4", 8.0, 0.46), (10, "A4", 6.0, 0.44)),
    7: ((0, "C5", 6.0, 0.52), (8, "A4", 4.0, 0.46), (12, "G4", 4.0, 0.44)),
    8: ((0, "G4", 6.0, 0.42), (8, "B4", 4.0, 0.44), (12, "A4", 4.0, 0.42)),
    9: ((0, "A4", 6.0, 0.46), (8, "F4", 4.0, 0.42), (12, "E4", 4.0, 0.40)),
    10: ((0, "D4", 6.0, 0.44), (8, "F4", 4.0, 0.46), (12, "A4", 4.0, 0.48)),
    11: ((0, "G4", 8.0, 0.48), (10, "A4", 6.0, 0.52)),
}

# Original v1 SRV lead solo closing 4 bars (Bars 56-59)
# Format: (bar_num, step, note, dur_steps, articulation, vel, bend_st, vib_depth, double_stop)
SRV_SOLO_ENDING_V1: tuple[tuple[int, float, str, float, str, float, float, float, bool], ...] = (
    (56, 0.0, "E5", 3.4, "accent", 1.12, 0.0, 0.36, False),
    (56, 4.0, "D5", 2.0, "open", 1.02, 0.0, 0.22, False),
    (56, 6.6, "C5", 2.2, "open", 1.04, 1.0, 0.26, False),
    (56, 9.6, "A4", 4.8, "accent", 1.06, 0.0, 0.34, False),
    (57, 0.0, "G4", 3.0, "accent", 1.06, 2.0, 0.34, False),
    (57, 3.6, "F4", 2.2, "open", 0.96, 0.5, 0.20, False),
    (57, 6.4, "D4", 3.4, "accent", 1.02, 0.0, 0.28, True),
    (57, 11.0, "A4", 2.0, "open", 0.98, 0.0, 0.20, False),
    (57, 13.4, "C5", 2.2, "open", 1.02, 0.0, 0.22, False),
    (58, 0.0, "D5", 4.2, "accent", 1.10, 0.0, 0.38, False),
    (58, 5.2, "C5", 2.2, "open", 0.98, 0.0, 0.24, False),
    (58, 8.0, "A4", 3.0, "open", 0.96, 0.0, 0.28, False),
    (58, 11.6, "G4", 3.8, "open", 0.94, 0.0, 0.30, False),
    (59, 0.0, "A4", 4.5, "open", 0.96, 0.0, 0.34, False),
    (59, 5.5, "G4", 4.0, "open", 0.90, 0.0, 0.30, False),
    (59, 10.5, "F4", 5.2, "open", 0.86, 0.0, 0.26, False),
)

# Original v1 Section C classical nylon outro arpeggio bars (Bars 73-80)
# Format: (bar_num, ((step_float, note_name, dur_steps, vel, pan), ...))
NYLON_OUTRO_V1: tuple[tuple[int, tuple[tuple[float, str, float, float, float], ...]], ...] = (
    (
        73,
        (
            (0.0, "F2", 8.0, 0.72, -0.06),
            (2.0, "C3", 6.0, 0.60, -0.04),
            (4.0, "A3", 6.0, 0.66, 0.04),
            (6.0, "E4", 6.0, 0.70, 0.08),
            (8.0, "G4", 7.0, 0.76, 0.10),
            (10.0, "E4", 5.0, 0.64, 0.06),
            (12.0, "C4", 5.0, 0.60, 0.02),
            (14.0, "A3", 4.0, 0.58, 0.00),
        ),
    ),
    (
        74,
        (
            (0.0, "Bb2", 8.0, 0.76, -0.06),
            (2.0, "F3", 6.0, 0.64, -0.02),
            (4.0, "A3", 6.0, 0.70, 0.04),
            (6.0, "D4", 6.0, 0.76, 0.08),
            (8.0, "F4", 7.5, 0.82, 0.10),
            (10.0, "D4", 5.0, 0.68, 0.06),
            (12.0, "A3", 5.0, 0.64, 0.02),
            (14.0, "F3", 4.5, 0.60, -0.02),
        ),
    ),
    (
        75,
        (
            (0.0, "F2", 10.0, 0.86, -0.08),
            (2.0, "C3", 7.0, 0.70, -0.04),
            (4.0, "A3", 7.0, 0.74, 0.03),
            (6.0, "C4", 6.0, 0.72, 0.06),
            (8.0, "G4", 8.0, 0.88, 0.10),
            (10.0, "E4", 6.0, 0.74, 0.06),
            (12.0, "A4", 6.5, 0.86, 0.12),
            (14.0, "G4", 5.0, 0.76, 0.08),
        ),
    ),
    (
        76,
        (
            (0.0, "D2", 10.0, 0.86, -0.08),
            (2.0, "A2", 7.0, 0.70, -0.04),
            (4.0, "F3", 7.0, 0.74, 0.02),
            (6.0, "C4", 6.0, 0.74, 0.06),
            (8.0, "E4", 8.0, 0.86, 0.10),
            (10.0, "C4", 6.0, 0.72, 0.06),
            (12.0, "F4", 6.5, 0.84, 0.10),
            (14.0, "E4", 5.0, 0.74, 0.08),
        ),
    ),
    (
        77,
        (
            (0.0, "Bb2", 10.0, 0.88, -0.08),
            (2.0, "F3", 7.0, 0.72, -0.04),
            (4.0, "A3", 7.0, 0.76, 0.03),
            (6.0, "D4", 6.5, 0.80, 0.08),
            (8.0, "F4", 8.5, 0.90, 0.12),
            (10.0, "D4", 6.0, 0.74, 0.06),
            (12.0, "C4", 6.0, 0.76, 0.04),
            (14.0, "A3", 5.5, 0.70, 0.02),
        ),
    ),
    (
        78,
        (
            (0.0, "C2", 10.0, 0.84, -0.08),
            (2.0, "G2", 7.0, 0.68, -0.04),
            (4.0, "F3", 7.0, 0.74, 0.02),
            (6.0, "Bb3", 7.0, 0.76, 0.06),
            (8.0, "D4", 8.0, 0.84, 0.10),
            (10.0, "A4", 7.0, 0.86, 0.12),
            (12.0, "G4", 7.0, 0.78, 0.08),
            (14.0, "E4", 6.0, 0.72, 0.04),
        ),
    ),
    (
        79,
        (
            (0.0, "F2", 10.0, 0.86, -0.08),
            (2.2, "C3", 7.5, 0.70, -0.04),
            (4.4, "A3", 7.5, 0.74, 0.03),
            (6.6, "E4", 7.5, 0.78, 0.08),
            (8.8, "G4", 9.0, 0.84, 0.10),
            (11.4, "E4", 7.0, 0.70, 0.06),
            (13.8, "C4", 6.5, 0.66, 0.02),
        ),
    ),
    (
        80,
        (
            (0.0, "Bb2", 7.5, 0.80, -0.08),
            (2.0, "F3", 6.5, 0.68, -0.02),
            (4.0, "A3", 6.5, 0.72, 0.04),
            (6.0, "D4", 6.5, 0.76, 0.08),
            (8.0, "F2", 22.0, 0.88, -0.10),
            (8.22, "C3", 21.5, 0.76, -0.06),
            (8.44, "F3", 21.0, 0.74, -0.02),
            (8.66, "A3", 20.5, 0.78, 0.03),
            (8.88, "E4", 20.0, 0.80, 0.07),
            (9.12, "G4", 19.8, 0.84, 0.12),
        ),
    ),
)

__all__ = [
    "FUSION_VOICINGS_V1",
    "NYLON_OUTRO_V1",
    "RHODES_INTRO_V1",
    "ROOT_NOTE",
    "SCALE",
    "SRV_SOLO_ENDING_V1",
    "TEMPO_BPM",
]
