# SPDX-License-Identifier: CC-BY-SA-4.0
# Copyright 2026 Dustin Massop
"""Archived v1 patterns for Meridian Odyssey prior to listening-feedback refinements.

Preserves the original Act I, Act III, Act V->VI dry percussion bridge, and Act VIII
looping ocean/wind outro specifications before the v2 pulse, lead, bridge, and wind cleanup.
"""

from __future__ import annotations

# Original Act I static whole-note cello counterline (96 BPM)
ACT1_CELLO_V1: tuple[tuple[int, str, str | None, float], ...] = (
    (0, "D3", None, 2.35),
    (1, "F3", "D3", 2.35),
    (2, "A3", "F3", 2.35),
    (3, "G3", "A3", 2.35),
)

# Original Act III 5-hit chord-stab polysynth steps (128 BPM, no dedicated lead melody)
ACT3_POLYSYNTH_STABS_V1: tuple[tuple[int, float, float], ...] = (
    (0, 2.0, 1.0),
    (3, 1.5, 0.86),
    (6, 2.0, 0.94),
    (10, 2.0, 0.90),
    (14, 1.5, 0.84),
)

# Original Act V -> Act VI dry percussion-only ramp steps (140 -> 172 BPM)
ACT5_DRY_BRIDGE_STEPS_V1: tuple[tuple[int, str, float, float], ...] = (
    (0, "atabaque_lo", 0.98, -0.10),
    (3, "atabaque_hi", 0.86, 0.16),
    (6, "atabaque_lo", 0.90, -0.14),
    (8, "atabaque_hi", 0.92, 0.12),
    (10, "cuica_up", 0.78, 0.28),
    (12, "atabaque_lo", 0.95, -0.08),
    (14, "cuica_hi", 0.82, -0.26),
)

# Original Act VIII repeating ocean/wind LFO parameters (removed in v2)
ACT8_OCEAN_SURF_V1: dict[str, float] = {
    "surf_lfo_hz": 0.092,
    "bandpass_low_hz": 160.0,
    "bandpass_high_hz": 2200.0,
    "noise_gain": 0.24,
}

__all__ = [
    "ACT1_CELLO_V1",
    "ACT3_POLYSYNTH_STABS_V1",
    "ACT5_DRY_BRIDGE_STEPS_V1",
    "ACT8_OCEAN_SURF_V1",
]
