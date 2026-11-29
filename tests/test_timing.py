# copyright 2026 Dustin Massop, License: GPLv2
"""Tests for multi-track registry, sunset, decelerating Risset engine, motifs & synths."""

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
from tracks.motifs import upbeat_chiptune_lead  # noqa: E402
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


def test_archived_upbeat_motif_integrity():
    assert upbeat_chiptune_lead.ROOT_NOTE == "D"
    assert upbeat_chiptune_lead.SCALE == "dorian"
    assert len(upbeat_chiptune_lead.LEAD_MELODY_A) >= 10
    assert len(upbeat_chiptune_lead.LEAD_MELODY_B) >= 10
    assert len(upbeat_chiptune_lead.COUNTER_PLUCK_PATTERN) == 6
    # Verify all archived note names resolve cleanly to valid frequencies
    for phrase in (
        upbeat_chiptune_lead.LEAD_MELODY_A,
        upbeat_chiptune_lead.LEAD_MELODY_B,
        upbeat_chiptune_lead.LEAD_MELODY_SPARSE,
    ):
        for _, note_name, _, slide_from in phrase:
            assert config.note_to_freq(note_name) > 20.0
            if slide_from is not None:
                assert config.note_to_freq(slide_from) > 20.0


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


def test_decelerating_risset_phase_integral_and_inverse():
    # Tempo must strictly decelerate from 116 -> 58 BPM (exact 2:1 octave span) per cycle
    assert math.isclose(risset_cfg.bpm_at(0.0), 116.0, rel_tol=1e-9)
    assert math.isclose(
        risset_cfg.bpm_at(risset_cfg.T_CYCLE * 0.5), 116.0 / math.sqrt(2.0), rel_tol=1e-6
    )
    assert math.isclose(risset_cfg.bpm_at(risset_cfg.T_CYCLE * 0.9999), 58.0, rel_tol=1e-3)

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


def test_decelerating_risset_octave_window_continuity_and_constant_sum():
    # Inverted raised-cosine window: 4x (m=2) enters at 0.0 when u=0,
    # 0.5x (m=-1) exits at 0.0 when u=1, downward handoff W(m, 1) == W(m-1, 0),
    # and sum across all 4 layers is identically 2.0.
    assert math.isclose(risset_cfg.risset_octave_weight(2, 0.0), 0.0, abs_tol=1e-9)
    assert math.isclose(risset_cfg.risset_octave_weight(-1, 1.0), 0.0, abs_tol=1e-9)
    for m in (2, 1, 0):
        assert math.isclose(
            risset_cfg.risset_octave_weight(m, 1.0 - 1e-9),
            risset_cfg.risset_octave_weight(m - 1, 0.0),
            abs_tol=1e-6,
        )
    for u in np.linspace(0.0, 0.999, 25):
        total_w = sum(
            risset_cfg.risset_octave_weight(m, float(u))
            for m in risset_cfg.RISSET_OCTAVE_INDICES
        )
        assert math.isclose(total_w, 2.0, abs_tol=1e-6)


def test_wistful_risset_instruments_and_map():
    kick = synth.synth_8bit_kick()
    snare = synth.synth_glitch_snare_hat(style="snare", stutter_rate_hz=48.0)
    hat = synth.synth_glitch_snare_hat(style="hat")
    bass = synth.synth_warm_sub_bass(config.note_to_freq("Bb0"), 0.40)
    lead = synth.synth_wistful_lead(config.note_to_freq("C5"), 0.65, slide_from_freq=config.note_to_freq("Bb4"))
    bell = synth.synth_soft_bell_pluck(config.note_to_freq("F5"), 0.42)
    pad = synth.synth_warm_minor_pad(
        [config.note_to_freq("F2"), config.note_to_freq("C3"), config.note_to_freq("Eb3"), config.note_to_freq("Ab3")],
        0.90,
    )

    for arr in (kick, snare, hat, bass, lead, bell, pad):
        assert arr.dtype == np.float32
        assert arr.size > 0
        assert np.isfinite(arr).all()
        assert float(np.max(np.abs(arr))) > 0.01

    amap = risset_song.build_arrangement_map()
    assert amap["track_name"] == "risset_glitch"
    assert amap["root_note"] == "F"
    assert amap["scale"] == "natural_minor"
    assert amap["duration_formatted"] == "03:30"
    assert len(amap["sections"]) == 6
    assert len(amap["bars"]) == 210
    assert amap["tracks"] == list(risset_cfg.TRACK_NAMES)
    assert len(amap["knob_automations"]) == 5


def test_knob_automation_processors():
    sr = config.SAMPLE_RATE
    t = np.arange(int(0.6 * sr), dtype=np.float32) / float(sr)
    tone = synth.to_stereo(0.35 * np.sin(2.0 * np.pi * 220.0 * t) + 0.15 * np.sin(2.0 * np.pi * 1200.0 * t))

    hp_curve = np.geomspace(120.0, 1500.0, tone.shape[0])
    hp_out = synth.highpass_sweep(tone, hp_curve, order=3, sample_rate=sr)
    assert hp_out.shape == tone.shape and np.isfinite(hp_out).all()

    wet_curve = np.linspace(0.15, 0.65, tone.shape[0], dtype=np.float32)
    rv_out = synth.stereo_reverb_swell(tone, wet_curve=wet_curve, sample_rate=sr)
    assert rv_out.shape == tone.shape and np.isfinite(rv_out).all()

    dr_curve = np.linspace(1.0, 3.2, tone.shape[0], dtype=np.float32)
    dr_out = synth.drive_ramp(tone, dr_curve, sample_rate=sr)
    assert dr_out.shape == tone.shape and np.isfinite(dr_out).all()
    assert float(np.max(np.abs(dr_out))) < 1.0
