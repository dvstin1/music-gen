# SPDX-License-Identifier: CC-BY-SA-4.0
# Copyright 2026 Dustin Massop
"""Thunder Surge Agro Phonk track suite (Normal, Slowed & Ultra Slowed)."""

from tracks.thunder_surge.config import (
    BASE_BPM,
    BPM,
    NORMAL_CONFIG,
    SLOWED_CONFIG,
    TOTAL_BARS,
    TOTAL_DURATION_SECONDS,
    TOTAL_SAMPLES,
    TRACK_ID,
    TRACK_NAMES,
    TRACK_TITLE,
    ULTRA_SLOWED_CONFIG,
    VARIANTS,
)
from tracks.thunder_surge.song import render_track, render_variant

__all__ = [
    "BASE_BPM",
    "BPM",
    "NORMAL_CONFIG",
    "SLOWED_CONFIG",
    "TOTAL_BARS",
    "TOTAL_DURATION_SECONDS",
    "TOTAL_SAMPLES",
    "TRACK_ID",
    "TRACK_NAMES",
    "TRACK_TITLE",
    "ULTRA_SLOWED_CONFIG",
    "VARIANTS",
    "render_track",
    "render_variant",
]
