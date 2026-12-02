# SPDX-License-Identifier: CC-BY-SA-4.0
# Copyright 2026 Dustin Massop
"""Baile Phonk Extended (136 BPM, 156 bars / 4m 35s) track renderer entrypoint."""

from __future__ import annotations

from pathlib import Path

from tracks.baile_phonk.config import EXTENDED_CONFIG
from tracks.baile_phonk.song import build_arrangement_map as _build_map
from tracks.baile_phonk.song import render_variant


def build_arrangement_map() -> dict:
    """Build the arrangement_map dict for baile_phonk_extended."""
    return _build_map(EXTENDED_CONFIG)


def render_track(
    output_dir: Path | None = None,
    export_stems: bool = False,
    quiet: bool = False,
) -> dict:
    """Render the 156-bar (136 BPM, 4m 35s) 8-section extended Baile Phonk variant."""
    return render_variant(
        EXTENDED_CONFIG, output_dir=output_dir, export_stems=export_stems, quiet=quiet
    )


if __name__ == "__main__":
    render_track(export_stems=False, quiet=False)
