# SPDX-License-Identifier: CC-BY-SA-4.0
# Copyright 2026 Dustin Massop
"""Archived v6 Act V B-section pattern snapshot for Meridian Odyssey prior to v7 Act V polish.

Preserves the original v6 ``ACT5_COWBELL_B_4BAR`` response riff and beat-2 octave-jump Reese
configuration saved before smoothing out the post-Bar-8 (~4:42) dissonant Bb5/Eb5 clashes over
Bbmaj7/Asus4, microtonal -3.5 st vocal scoops, and competing octave-jump Reese glides.
"""
# pylint: disable=duplicate-code

from __future__ import annotations

# v6 Act V Bars 9-16 & 25-32 alternate cowbell + vocal chop response riff:
ACT5_COWBELL_B_V6_4BAR: tuple[tuple[int, int, str, float], ...] = (
    (0, 8, "F5", 0.94),
    (0, 10, "Eb5", 0.88),
    (0, 12, "D5", 0.92),
    (0, 14, "A4", 0.86),
    (1, 8, "G5", 0.94),
    (1, 10, "F5", 0.88),
    (1, 12, "Eb5", 0.92),
    (1, 14, "D5", 0.86),
    (2, 8, "A5", 0.96),
    (2, 11, "G5", 0.88),
    (2, 13, "F5", 0.90),
    (2, 15, "Eb5", 0.84),
    (3, 8, "Bb5", 0.96),
    (3, 10, "A5", 0.90),
    (3, 12, "G5", 0.88),
    (3, 14, "Eb5", 0.86),
)

ACT5_B_SECTION_V6_META: dict[str, object] = {
    "reese_b_glides": "beat_2_octave_jump_2x_on_bars_1_and_3",
    "reese_b_drive": 5.2,
    "reese_b_lpf_hz": 2600.0,
    "vocal_chop_scoop_st": -3.5,
}

__all__ = [
    "ACT5_B_SECTION_V6_META",
    "ACT5_COWBELL_B_V6_4BAR",
]
