# SPDX-License-Identifier: CC-BY-SA-4.0
# Copyright 2026 Dustin Massop
"""Trackside Farewell: 108 BPM (81 bars / 03:00) retirement tribute track package."""

from tracks.trackside_farewell.config import (
    BPM,
    SAMPLES_PER_BAR,
    SAMPLES_PER_BEAT,
    TOTAL_BARS,
    TOTAL_DURATION_SECONDS,
    TOTAL_SAMPLES,
    TRACK_ID,
    TRACK_NAMES,
    TRACK_TITLE,
)
from tracks.trackside_farewell.song import render_track

__all__ = [
    "BPM",
    "SAMPLES_PER_BAR",
    "SAMPLES_PER_BEAT",
    "TOTAL_BARS",
    "TOTAL_DURATION_SECONDS",
    "TOTAL_SAMPLES",
    "TRACK_ID",
    "TRACK_NAMES",
    "TRACK_TITLE",
    "render_track",
]
