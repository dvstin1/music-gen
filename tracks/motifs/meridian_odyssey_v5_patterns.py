# SPDX-License-Identifier: CC-BY-SA-4.0
# Copyright 2026 Dustin Massop
"""Archived v5 patterns & arrangement snapshots for Meridian Odyssey prior to v6 evolution pass.

Preserves the v5 single-loop Act I/II/III/VI/VII structure and v5 simultaneous full-crossfade
Act I -> Act II bridge metadata saved prior to introducing:
- 8-bar musical evolution in Act I (Bars 9-24) and Act II (Bars 41-62),
- staggered Act I -> Act II handoff (melody/pads out over Bars 25-28, Act II didge/kalimba in
  over Act I's steady beat, crisp Bar 32 pickup cutover to Act II IDM drums at Bar 33),
- Act III B-section lead variation, Act V strategic micro-breakdowns, Act VI extra voices/octaves,
  and Act VII melody variation + mid-act snare swap.
"""
# pylint: disable=duplicate-code

from __future__ import annotations

# v5 Act I single repeating 4-bar hook (Bars 1-24 identical loop):
ACT1_HOOK_V5_4BAR: tuple[tuple[int, int, str, float, float], ...] = (
    (0, 0, "D5", 2.0, 0.94),
    (0, 3, "F5", 2.0, 0.88),
    (0, 6, "A5", 2.5, 0.96),
    (0, 10, "G5", 2.0, 0.86),
    (0, 14, "F5", 1.5, 0.82),
    (1, 0, "F5", 2.0, 0.90),
    (1, 4, "D5", 2.0, 0.86),
    (1, 6, "A4", 2.5, 0.88),
    (1, 10, "C5", 2.5, 0.90),
    (2, 0, "C5", 2.0, 0.92),
    (2, 3, "F5", 2.0, 0.88),
    (2, 6, "A5", 2.5, 0.96),
    (2, 10, "G5", 2.5, 0.90),
    (3, 0, "G5", 2.0, 0.92),
    (3, 3, "F5", 2.0, 0.86),
)

# v5 Act III single repeating 8-bar lead (Bars 1-32 identical loop):
ACT3_LEAD_MELODY_V5_8BAR: tuple[tuple[int, int, str, float, float], ...] = (
    (0, 0, "D5", 2.5, 0.96),
    (0, 6, "F5", 1.8, 0.88),
    (0, 8, "A5", 3.2, 0.98),
    (1, 8, "F5", 2.8, 0.92),
    (1, 12, "D5", 2.5, 0.88),
    (2, 0, "C5", 2.5, 0.92),
    (2, 4, "F5", 2.5, 0.90),
    (2, 8, "A5", 3.2, 0.96),
    (3, 4, "G5", 2.8, 0.92),
    (3, 8, "F5", 2.8, 0.88),
    (4, 0, "A5", 2.5, 0.98),
    (4, 6, "G5", 1.8, 0.88),
    (4, 8, "F5", 3.2, 0.94),
    (5, 8, "Bb5", 2.8, 0.96),
    (5, 12, "A5", 2.5, 0.90),
    (6, 0, "C6", 2.8, 1.00),
    (6, 6, "A5", 1.8, 0.90),
    (6, 8, "G5", 3.2, 0.94),
    (7, 8, "G5", 2.2, 0.92),
    (7, 11, "F5", 2.2, 0.88),
    (7, 14, "D5", 1.8, 0.90),
)

# v5 Act I -> Act II full simultaneous crossfade & single-loop acts metadata snapshot
MERIDIAN_V5_META: dict[str, object] = {
    "act1_to_act2_drums": "simultaneous_8bar_crossfade_bars_25_32",
    "act1_bars_9_24": "identical_4bar_hook_and_8bar_reese_tile",
    "act2_bars_41_62": "identical_4bar_kalimba_and_idm_tile",
    "act3_bars_9_32": "identical_8bar_lead_tile",
    "act5_micro_breakdowns": (),
    "act6_bars_9_36": "identical_4bar_piano_and_arp_tile",
    "act7_bars_9_24": "identical_4bar_motif_and_gated_snare_only",
}

__all__ = [
    "ACT1_HOOK_V5_4BAR",
    "ACT3_LEAD_MELODY_V5_8BAR",
    "MERIDIAN_V5_META",
]
