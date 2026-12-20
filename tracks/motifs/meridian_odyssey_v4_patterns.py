# SPDX-License-Identifier: CC-BY-SA-4.0
# Copyright 2026 Dustin Massop
"""Archived v4 Act I bass patterns for Meridian Odyssey prior to heavy dirty Reese swap.

Preserves the v4 Act I sunset-style D-Minor split-band synth_grungy_808 pattern
(ACT1_808_EVENTS_V4_4BAR) and FM offbeat ghost-bass metadata saved prior to removing
synth_grungy_808 from Act I (leaving it exclusive to Act VIII) and replacing Act I's
low end with a heavy, sustained, split-band dirty Reese bass with deliberate empty space.
"""

from __future__ import annotations

from typing import Optional

# v4 Act I sunset-style D-Minor split-band 808 (moderate grit 2.6..3.6):
# (bar_in_4, step_16, start_note, slide_to_note, dur_steps, grit, gain)
ACT1_808_EVENTS_V4_4BAR: tuple[tuple[int, int, str, Optional[str], float, float, float], ...] = (
    # Bar 0 (Dm9)
    (0, 0, "D1", None, 5.2, 2.6, 0.96),
    (0, 6, "D1", "D2", 3.6, 3.2, 0.90),
    (0, 10, "A1", "F1", 3.4, 3.0, 0.88),
    (0, 14, "G1", None, 1.8, 2.8, 0.82),
    # Bar 1 (Bbmaj7)
    (1, 0, "Bb1", None, 5.0, 2.8, 0.95),
    (1, 6, "Bb1", "Bb2", 3.6, 3.5, 0.88),
    (1, 10, "F1", "D2", 3.4, 3.2, 0.88),
    (1, 14, "A1", None, 1.8, 2.6, 0.82),
    # Bar 2 (Fmaj9 — syncopated 0, 3, 6, 10 bar variation)
    (2, 0, "F1", None, 2.9, 2.8, 0.96),
    (2, 3, "F2", "F1", 2.8, 3.4, 0.86),
    (2, 6, "G1", "A1", 3.6, 3.2, 0.90),
    (2, 10, "C2", "F1", 5.0, 3.6, 0.90),
    # Bar 3 (Csus4 turnaround back into D1)
    (3, 0, "C2", None, 4.8, 2.9, 0.94),
    (3, 6, "G1", "C2", 3.6, 3.4, 0.90),
    (3, 10, "F1", "A1", 3.5, 3.6, 0.90),
    (3, 14, "A1", "D1", 1.8, 3.2, 0.84),
)

# v4 Act I bass processing snapshot
ACT1_BASS_V4_META: dict[str, object] = {
    "voice": "synth_grungy_808",
    "grit_range": (2.6, 3.6),
    "sidechain_duck_depth": 0.50,
    "sidechain_release_ms": 130.0,
    "sidechain_lowpass_hz": 115.0,
    "fm_ghost_steps": (4, 12),
}

__all__ = [
    "ACT1_808_EVENTS_V4_4BAR",
    "ACT1_BASS_V4_META",
]
