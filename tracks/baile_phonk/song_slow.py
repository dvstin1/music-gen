# SPDX-License-Identifier: CC-BY-SA-4.0
# Copyright 2026 Dustin Massop
"""Baile Phonk Slow (96 BPM, 45 bars / 112.50s) track renderer entrypoint."""

from __future__ import annotations

from pathlib import Path

from tracks.baile_phonk.config import SLOW_CONFIG
from tracks.baile_phonk.song import build_arrangement_map as _build_map
from tracks.baile_phonk.song import render_variant


def build_arrangement_map() -> dict:
    """Build the arrangement_map dict for baile_phonk_slow."""
    return _build_map(SLOW_CONFIG)


def render_track(
    output_dir: Path | None = None,
    export_stems: bool = False,
    quiet: bool = False,
) -> dict:
    """Render the 45-bar (96 BPM, 112.50s) super-slowed Baile Phonk variant."""
    return render_variant(
        SLOW_CONFIG, output_dir=output_dir, export_stems=export_stems, quiet=quiet
    )


if __name__ == "__main__":
    render_track(export_stems=False, quiet=False)
