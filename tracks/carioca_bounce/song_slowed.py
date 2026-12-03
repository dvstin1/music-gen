# SPDX-License-Identifier: CC-BY-SA-4.0
# Copyright 2026 Dustin Massop
"""Carioca Bounce Slowed (0.85x DJ varispeed & reverb, ~102.7s) renderer entrypoint."""

from __future__ import annotations

from pathlib import Path

from tracks.carioca_bounce.config import SLOWED_CONFIG
from tracks.carioca_bounce.song import build_arrangement_map as _build_map
from tracks.carioca_bounce.song import render_variant


def build_arrangement_map() -> dict:
    """Build the arrangement_map dict for carioca_bounce_slowed."""
    return _build_map(SLOWED_CONFIG)


def render_track(
    output_dir: Path | None = None,
    export_stems: bool = False,
    quiet: bool = False,
) -> dict:
    """Render the 0.85x DJ varispeed-slowed Carioca Bounce variant (~102.7s)."""
    return render_variant(
        SLOWED_CONFIG, output_dir=output_dir, export_stems=export_stems, quiet=quiet
    )


if __name__ == "__main__":
    render_track(export_stems=False, quiet=False)
