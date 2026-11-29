# copyright 2026 Dustin Massop, License: GPLv2
"""Sanity tests for sample-accurate timing and pattern lengths."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import config  # noqa: E402
import patterns  # noqa: E402
from arrange import ARRANGEMENT_GRID, build_arrangement_map  # noqa: E402


def test_sample_constants():
    assert config.SAMPLES_PER_BEAT == int(44100 * 60 / 130)
    assert config.SAMPLES_PER_BAR == config.SAMPLES_PER_BEAT * 4
    assert config.TOTAL_SAMPLES == config.SAMPLES_PER_BAR * 160


def test_pattern_lengths():
    cases = [
        (patterns.drums_intro_sparse(2), 2),
        (patterns.drums_brazilian_groove(2), 2),
        (patterns.drums_full_drift(4), 4),
        (patterns.bass_sub_pulse(2), 2),
        (patterns.bass_grungy_drop(4), 4),
        (patterns.melody_cowbell_main(4), 4),
        (patterns.melody_cowbell_high(4), 4),
        (patterns.melody_breakdown_arp(4), 4),
    ]
    for clip, bars in cases:
        assert clip.dtype == np.float32
        assert clip.shape == (config.SAMPLES_PER_BAR * bars, 2)
        assert np.isfinite(clip).all()


def test_map_and_grid():
    amap = build_arrangement_map()
    assert len(amap["bars"]) == 160
    assert amap["bars"][32]["section"] == "Drop 1"
    assert set(ARRANGEMENT_GRID) == set(config.TRACK_NAMES)
