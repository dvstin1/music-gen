# SPDX-License-Identifier: CC-BY-SA-4.0
# Copyright 2026 Dustin Massop
"""Carioca Bounce Ultra Slowed (0.72x DJ varispeed, reverb & tape wobble, ~126.0s) entrypoint."""

from __future__ import annotations

from pathlib import Path

from tracks.carioca_bounce.config import ULTRA_SLOWED_CONFIG
from tracks.carioca_bounce.song import build_arrangement_map as _build_map
from tracks.carioca_bounce.song import render_variant


def build_arrangement_map() -> dict:
    """Build the arrangement_map dict for carioca_bounce_ultra_slowed."""
    return _build_map(ULTRA_SLOWED_CONFIG)


def render_track(
    output_dir: Path | None = None,
    export_stems: bool = False,
    quiet: bool = False,
) -> dict:
    """Render the 0.72x DJ varispeed ultra-slowed Carioca Bounce variant (~126.0s)."""
    return render_variant(
        ULTRA_SLOWED_CONFIG, output_dir=output_dir, export_stems=export_stems, quiet=quiet
    )


if __name__ == "__main__":
    render_track(export_stems=False, quiet=False)
