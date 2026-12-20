# SPDX-License-Identifier: CC-BY-SA-4.0
# Copyright 2026 Dustin Massop
"""Archived v2 patterns for Meridian Odyssey prior to Act I/III/VIII energy & lead upgrade.

Preserves the v2 96 BPM mellow Act I/VIII felt-piano ostinato specs and the v2 28-note
Act III lead melody prior to upgrading Act I & Act VIII to 116 BPM groove-driven energy
and locking Act III's lead strictly to D Natural Minor with 40-50% negative space.
"""

from __future__ import annotations

# v2 Act III 28-note lead melody (dense, included F Lydian B5 lift)
ACT3_LEAD_MELODY_V2_8BAR: tuple[tuple[int, int, str, float, float], ...] = (
    (0, 0, "D5", 3.0, 0.94),
    (0, 4, "F5", 2.0, 0.88),
    (0, 6, "A5", 4.0, 0.98),
    (0, 12, "G5", 2.5, 0.86),
    (1, 0, "F5", 3.5, 0.92),
    (1, 6, "E5", 2.0, 0.84),
    (1, 8, "D5", 4.0, 0.90),
    (2, 0, "C5", 3.0, 0.88),
    (2, 4, "E5", 2.0, 0.88),
    (2, 6, "G5", 4.0, 0.96),
    (2, 12, "A5", 2.5, 0.92),
    (3, 0, "G5", 3.0, 0.92),
    (3, 4, "F5", 2.5, 0.86),
    (3, 8, "E5", 4.0, 0.84),
    (4, 0, "D5", 2.5, 0.94),
    (4, 3, "F5", 2.5, 0.90),
    (4, 6, "A5", 3.5, 0.98),
    (4, 10, "C6", 4.0, 1.00),
    (5, 0, "A5", 3.5, 0.94),
    (5, 6, "G5", 2.5, 0.88),
    (5, 10, "F5", 4.0, 0.90),
    (6, 0, "E5", 2.5, 0.88),
    (6, 4, "G5", 2.5, 0.92),
    (6, 8, "B5", 4.0, 0.98),
    (6, 14, "A5", 2.0, 0.90),
    (7, 0, "G5", 3.5, 0.94),
    (7, 6, "F5", 3.0, 0.88),
    (7, 10, "D5", 4.0, 0.86),
)

# v2 Act I & Act VIII calm 96 BPM tempo/structure snapshot
ACT1_V2_META: dict[str, object] = {
    "bpm": 96,
    "const_bars": 19,
    "ramp_bars": 8,
    "energy_gain": 0.72,
}

ACT8_V2_META: dict[str, object] = {
    "bpm": 96,
    "const_bars": 24,
    "fade_seconds": 8.5,
    "energy_gain": 0.68,
}

__all__ = [
    "ACT1_V2_META",
    "ACT3_LEAD_MELODY_V2_8BAR",
    "ACT8_V2_META",
]
