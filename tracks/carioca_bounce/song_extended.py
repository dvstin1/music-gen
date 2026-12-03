# SPDX-License-Identifier: CC-BY-SA-4.0
# Copyright 2026 Dustin Massop
"""Carioca Bounce Extended (132 BPM, 144 bars / 04:22 DJ Mix) renderer entrypoint."""

from __future__ import annotations

from pathlib import Path

from tracks.carioca_bounce.config import EXTENDED_CONFIG
from tracks.carioca_bounce.song import build_arrangement_map as _build_map
from tracks.carioca_bounce.song import render_variant


def build_arrangement_map() -> dict:
    """Build the arrangement_map dict for carioca_bounce_extended."""
    return _build_map(EXTENDED_CONFIG)


def render_track(
    output_dir: Path | None = None,
    export_stems: bool = False,
    quiet: bool = False,
) -> dict:
    """Render the 144-bar (132 BPM, 04:22) Extended DJ Mix Carioca Bounce variant."""
    return render_variant(
        EXTENDED_CONFIG, output_dir=output_dir, export_stems=export_stems, quiet=quiet
    )


if __name__ == "__main__":
    render_track(export_stems=False, quiet=False)
