# copyright 2026 Dustin Massop, License: GPLv2
"""Tests for multi-track registry, sunset timing, Risset phase engine, and DSP synths."""

from __future__ import annotations

import math
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import config  # noqa: E402
import main as cli_main  # noqa: E402
import synth  # noqa: E402
from tracks import DEFAULT_TRACK, available_tracks, get_track  # noqa: E402
from tracks.risset_glitch import config as risset_cfg  # noqa: E402
from tracks.risset_glitch import song as risset_song  # noqa: E402
from tracks.sunset import config as sunset_cfg  # noqa: E402
from tracks.sunset import patterns as sunset_patterns  # noqa: E402
from tracks.sunset import song as sunset_song  # noqa: E402


def test_registry_and_cli_defaults():
    assert set(available_tracks()) == {"sunset", "risset_glitch"}
    assert DEFAULT_TRACK == "risset_glitch"
    assert get_track("sunset").name == "sunset"
    assert get_track("risset_glitch").name == "risset_glitch"
    args = cli_main.parse_args([])
    assert args.track == "risset_glitch"
    args_sunset = cli_main.parse_args(["--track", "sunset", "--render"])
    assert args_sunset.track == "sunset"
    assert args_sunset.render is True


def test_sunset_sample_constants_and_patterns():
    assert sunset_cfg.SAMPLES_PER_BEAT == int(44100 * 60 / 130)
    assert sunset_cfg.SAMPLES_PER_BAR == sunset_cfg.SAMPLES_PER_BEAT * 4
    assert sunset_cfg.TOTAL_SAMPLES == sunset_cfg.SAMPLES_PER_BAR * 160

    cases = [
        (sunset_patterns.drums_intro_sparse(2), 2),
        (sunset_patterns.drums_brazilian_groove(2), 2),
        (sunset_patterns.drums_full_drift(4), 4),
        (sunset_patterns.bass_sub_pulse(2), 2),
        (sunset_patterns.bass_grungy_drop(4), 4),
        (sunset_patterns.melody_cowbell_main(4), 4),
        (sunset_patterns.melody_cowbell_high(4), 4),
        (sunset_patterns.melody_breakdown_arp(4), 4),
    ]
    for clip, bars in cases:
        assert clip.dtype == np.float32
        assert clip.shape == (sunset_cfg.SAMPLES_PER_BAR * bars, 2)
        assert np.isfinite(clip).all()

    amap = sunset_song.build_arrangement_map()
    assert amap["track_name"] == "sunset"
    assert len(amap["bars"]) == 160
    assert amap["bars"][32]["section"] == "Drop 1"
    assert set(sunset_song.ARRANGEMENT_GRID) == set(sunset_cfg.TRACK_NAMES)


def test_risset_phase_integral_and_inverse():
    # Analytical phase integral must match numerical integration of BPM(tau)/60
    t_grid = np.linspace(0.0, risset_cfg.T_CYCLE * 2.5, 25000)
    rates = np.array([risset_cfg.bpm_at(float(t)) / 60.0 for t in t_grid])
    num_phi = float(np.trapezoid(rates, t_grid))
    ana_phi = risset_cfg.phase_at(float(t_grid[-1]))
    assert math.isclose(ana_phi, num_phi, rel_tol=1e-4)

    # Exact inverse t(phi(t)) == t across cycle wraps
    for t_val in (0.0, 1.5, risset_cfg.T_CYCLE * 0.5, risset_cfg.T_CYCLE, 42.3, 180.7):
        phi = risset_cfg.phase_at(t_val)
        assert math.isclose(risset_cfg.time_for_phase(phi), t_val, abs_tol=1e-6)


def test_risset_octave_window_continuity_and_constant_sum():
    # Raised-cosine window must fade in from 0 at m=-1,u=0, fade to 0 at m=2,u=1,
    # hand off continuously between octaves, and sum to 2.0 everywhere.
    assert math.isclose(risset_cfg.risset_octave_weight(-1, 0.0), 0.0, abs_tol=1e-9)
    assert math.isclose(risset_cfg.risset_octave_weight(2, 1.0), 0.0, abs_tol=1e-9)
    for m in (-1, 0, 1):
        assert math.isclose(
            risset_cfg.risset_octave_weight(m, 1.0 - 1e-9),
            risset_cfg.risset_octave_weight(m + 1, 0.0),
            abs_tol=1e-6,
        )
    for u in np.linspace(0.0, 0.999, 25):
        total_w = sum(
            risset_cfg.risset_octave_weight(m, float(u))
            for m in risset_cfg.RISSET_OCTAVE_INDICES
        )
        assert math.isclose(total_w, 2.0, abs_tol=1e-6)


def test_risset_instruments_and_map():
    kick = synth.synth_8bit_kick()
    snare = synth.synth_glitch_snare_hat(style="snare", stutter_rate_hz=48.0)
    hat = synth.synth_glitch_snare_hat(style="hat")
    bass = synth.synth_pwm_bass(config.note_to_freq("D1"), 0.25)
    lead = synth.synth_chip_lead(config.note_to_freq("D5"), 0.30, slide_from_freq=config.note_to_freq("C5"))
    pluck = synth.synth_pluck_counter(config.note_to_freq("A4"), 0.20)
    pad = synth.synth_harmony_pad([config.note_to_freq("D3"), config.note_to_freq("F3")], 0.40)

    for arr in (kick, snare, hat, bass, lead, pluck, pad):
        assert arr.dtype == np.float32
        assert arr.size > 0
        assert np.isfinite(arr).all()
        assert float(np.max(np.abs(arr))) > 0.01

    amap = risset_song.build_arrangement_map()
    assert amap["track_name"] == "risset_glitch"
    assert amap["duration_formatted"] == "03:30"
    assert len(amap["sections"]) == 6
    assert len(amap["bars"]) == 210
    assert amap["tracks"] == list(risset_cfg.TRACK_NAMES)
