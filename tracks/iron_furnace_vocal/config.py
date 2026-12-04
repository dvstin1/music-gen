# SPDX-License-Identifier: CC-BY-SA-4.0
# Copyright 2026 Dustin Massop
"""Iron Furnace Vocal config: 172 BPM, 152 bars (03:32), 7 layers incl. lead_vocals."""

from __future__ import annotations

from pathlib import Path

from config import (
    PROJECT_ROOT,
    SAMPLE_RATE,
    format_timestamp,
    track_map_path,
    track_master_ogg,
    track_output_dir,
)
from tracks.iron_furnace.config import (
    BEATS_PER_BAR,
    BPM,
    ROOT_NOTE,
    SAMPLES_PER_BAR,
    SAMPLES_PER_BEAT,
    SCALE,
    TOTAL_BARS,
    TOTAL_DURATION_SECONDS,
    TOTAL_SAMPLES,
    bar_to_sample,
    bar_to_seconds,
    step_duration_s,
    step_to_sample,
)

TRACK_ID: str = "iron_furnace_vocal"
TRACK_TITLE: str = "Iron Furnace Vocal (172 BPM Drop-C Thrash / Groove Metal + Lead Vocals)"

# 6 pure organic metal layers from Iron Furnace + 7th processed lead_vocals layer
TRACK_NAMES: tuple[str, ...] = (
    "drums_metal",
    "guitar_left",
    "guitar_right",
    "bass_guitar",
    "lead_guitar",
    "rage_ambience",
    "lead_vocals",
)

OUTPUT_DIR: Path = track_output_dir(TRACK_ID)
MASTER_OGG_PATH: Path = track_master_ogg(TRACK_ID)
ARRANGEMENT_MAP_PATH: Path = track_map_path(TRACK_ID)

# Local raw vocal recording path (ignored by git via input/ in .gitignore)
VOCAL_INPUT_PATH: Path = PROJECT_ROOT / "input" / "lead_vocals.wav"

__all__ = [
    "ARRANGEMENT_MAP_PATH",
    "BEATS_PER_BAR",
    "BPM",
    "MASTER_OGG_PATH",
    "OUTPUT_DIR",
    "ROOT_NOTE",
    "SAMPLE_RATE",
    "SAMPLES_PER_BAR",
    "SAMPLES_PER_BEAT",
    "SCALE",
    "TOTAL_BARS",
    "TOTAL_DURATION_SECONDS",
    "TOTAL_SAMPLES",
    "TRACK_ID",
    "TRACK_NAMES",
    "TRACK_TITLE",
    "VOCAL_INPUT_PATH",
    "bar_to_sample",
    "bar_to_seconds",
    "format_timestamp",
    "step_duration_s",
    "step_to_sample",
]
