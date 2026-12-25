# SPDX-License-Identifier: CC-BY-SA-4.0
# Copyright 2026 Dustin Massop
"""Archived v1 Cobalt Atrium (124 BPM D Dorian / Phrygian) clarinet & guitar motifs."""

from __future__ import annotations

# Original v1 mixed D Dorian / Phrygian clarinet phrases saved prior to the pure D Phrygian salvage
CLARINET_DORIAN_V1_4BAR: tuple[tuple[int, int, str, float, float, str | None], ...] = (
    (0, 0, "D4", 5.5, 0.86, None),
    (0, 8, "F4", 3.5, 0.82, "D4"),
    (0, 12, "E4", 3.5, 0.78, "F4"),
    (1, 0, "B3", 5.0, 0.80, "E4"),
    (1, 8, "D4", 4.5, 0.84, "B3"),
    (2, 0, "C4", 5.5, 0.82, None),
    (2, 8, "A3", 4.0, 0.78, "C4"),
    (2, 13, "G3", 2.5, 0.74, None),
    (3, 0, "A3", 7.0, 0.86, "G3"),
    (3, 10, "C4", 4.0, 0.76, "A3"),
)

CLARINET_PHRYGIAN_V1_4BAR: tuple[tuple[int, int, str, float, float, str | None], ...] = (
    (0, 0, "D4", 4.5, 0.92, None),
    (0, 6, "Eb4", 4.5, 0.90, "D4"),
    (0, 12, "C4", 3.2, 0.84, "Eb4"),
    (1, 0, "Bb3", 5.5, 0.86, "C4"),
    (1, 8, "G3", 4.5, 0.82, "Bb3"),
    (2, 0, "F4", 4.5, 0.92, None),
    (2, 6, "Eb4", 3.5, 0.88, "F4"),
    (2, 10, "D4", 4.5, 0.86, "Eb4"),
    (3, 0, "A3", 6.5, 0.90, "D4"),
    (3, 10, "C4", 4.0, 0.82, "A3"),
)

CLARINET_CHAMBER_V1_4BAR: tuple[tuple[int, int, str, float, float, str | None], ...] = (
    (0, 0, "D3", 7.5, 0.84, None),
    (0, 10, "A3", 5.0, 0.80, "D3"),
    (1, 0, "Bb3", 6.5, 0.82, "A3"),
    (1, 10, "G3", 4.5, 0.76, "Bb3"),
    (2, 0, "F3", 7.5, 0.84, None),
    (2, 10, "E3", 4.5, 0.74, "F3"),
    (3, 0, "A3", 9.0, 0.86, "E3"),
)

CLARINET_CLIMAX_V1_4BAR: tuple[tuple[int, int, str, float, float, str | None], ...] = (
    (0, 0, "D5", 4.5, 0.94, None),
    (0, 6, "Eb5", 4.5, 0.92, "D5"),
    (0, 12, "C5", 3.2, 0.86, "Eb5"),
    (1, 0, "Bb4", 5.5, 0.88, "C5"),
    (1, 8, "G4", 4.5, 0.84, "Bb4"),
    (2, 0, "F5", 4.5, 0.94, None),
    (2, 6, "Eb5", 3.5, 0.90, "F5"),
    (2, 10, "D5", 4.5, 0.88, "Eb5"),
    (3, 0, "A4", 6.5, 0.90, "D5"),
    (3, 10, "C5", 4.0, 0.84, "A4"),
)

COBALT_ATRIUM_V1_META: dict[str, object] = {
    "bpm": 124,
    "bars": 155,
    "scale": "D dorian/phrygian (v1)",
    "notes": "Archived prior to pure D Phrygian salvage pass (slide-free grid-locked guitar).",
}

__all__ = [
    "CLARINET_CHAMBER_V1_4BAR",
    "CLARINET_CLIMAX_V1_4BAR",
    "CLARINET_DORIAN_V1_4BAR",
    "CLARINET_PHRYGIAN_V1_4BAR",
    "COBALT_ATRIUM_V1_META",
]
