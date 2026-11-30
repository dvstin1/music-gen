# copyright 2026 Dustin Massop, License: GPLv2
"""Tests for multi-track registry, sunset, bird_bath Risset engine, motifs, synths & 3D visualizer."""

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
from tracks.bird_bath import config as bath_cfg  # noqa: E402
from tracks.bird_bath import song as bath_song  # noqa: E402
from tracks.evening_bike_ride import config as ride_cfg  # noqa: E402
from tracks.evening_bike_ride import patterns as ride_patterns  # noqa: E402
from tracks.evening_bike_ride import song as ride_song  # noqa: E402
from tracks.motifs import upbeat_chiptune_lead  # noqa: E402
from tracks.sunset import config as sunset_cfg  # noqa: E402
from tracks.sunset import patterns as sunset_patterns  # noqa: E402
from tracks.sunset import song as sunset_song  # noqa: E402
import visualizer_bird_bath as vis  # noqa: E402
import visualizer_evening_bike_ride as bike_vis  # noqa: E402


def test_registry_and_cli_defaults():
    assert set(available_tracks()) == {"sunset", "bird_bath", "evening_bike_ride"}
    assert DEFAULT_TRACK == "bird_bath"
    assert get_track("sunset").name == "sunset"
    assert get_track("bird_bath").name == "bird_bath"
    assert get_track("evening_bike_ride").name == "evening_bike_ride"
    args = cli_main.parse_args([])
    assert args.track == "bird_bath"
    args_vis = cli_main.parse_args(["--track", "bird_bath", "--visualize", "--export-video"])
    assert args_vis.visualize is True
    assert args_vis.export_video is True
    args_ride = cli_main.parse_args(["--track", "evening_bike_ride", "--render", "--stems", "--export-video"])
    assert args_ride.track == "evening_bike_ride"
    assert args_ride.render is True
    assert args_ride.stems is True
    assert args_ride.export_video is True
    args_sunset = cli_main.parse_args(["--track", "sunset", "--render"])
    assert args_sunset.track == "sunset"
    assert args_sunset.render is True


def test_archived_upbeat_motif_integrity():
    assert upbeat_chiptune_lead.ROOT_NOTE == "D"
    assert upbeat_chiptune_lead.SCALE == "dorian"
    assert len(upbeat_chiptune_lead.LEAD_MELODY_A) >= 10
    assert len(upbeat_chiptune_lead.LEAD_MELODY_B) >= 10
    assert len(upbeat_chiptune_lead.COUNTER_PLUCK_PATTERN) == 6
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
    assert math.isclose(bath_cfg.bpm_at(0.0), 116.0, rel_tol=1e-9)
    assert math.isclose(
        bath_cfg.bpm_at(bath_cfg.T_CYCLE * 0.5), 116.0 / math.sqrt(2.0), rel_tol=1e-6
    )
    assert math.isclose(bath_cfg.bpm_at(bath_cfg.T_CYCLE * 0.9999), 58.0, rel_tol=1e-3)

    t_grid = np.linspace(0.0, bath_cfg.T_CYCLE * 2.5, 25000)
    rates = np.array([bath_cfg.bpm_at(float(t)) / 60.0 for t in t_grid])
    num_phi = float(np.trapezoid(rates, t_grid))
    ana_phi = bath_cfg.phase_at(float(t_grid[-1]))
    assert math.isclose(ana_phi, num_phi, rel_tol=1e-4)

    for t_val in (0.0, 1.5, bath_cfg.T_CYCLE * 0.5, bath_cfg.T_CYCLE, 42.3, 180.7):
        phi = bath_cfg.phase_at(t_val)
        assert math.isclose(bath_cfg.time_for_phase(phi), t_val, abs_tol=1e-6)


def test_decelerating_risset_octave_window_continuity_and_constant_sum():
    assert math.isclose(bath_cfg.risset_octave_weight(2, 0.0), 0.0, abs_tol=1e-9)
    assert math.isclose(bath_cfg.risset_octave_weight(-1, 1.0), 0.0, abs_tol=1e-9)
    for m in (2, 1, 0):
        assert math.isclose(
            bath_cfg.risset_octave_weight(m, 1.0 - 1e-9),
            bath_cfg.risset_octave_weight(m - 1, 0.0),
            abs_tol=1e-6,
        )
    for u in np.linspace(0.0, 0.999, 25):
        total_w = sum(
            bath_cfg.risset_octave_weight(m, float(u))
            for m in bath_cfg.RISSET_OCTAVE_INDICES
        )
        assert math.isclose(total_w, 2.0, abs_tol=1e-6)


def test_bird_bath_instruments_and_map():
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

    amap = bath_song.build_arrangement_map()
    assert amap["track_name"] == "bird_bath"
    assert amap["root_note"] == "F"
    assert amap["scale"] == "natural_minor"
    assert amap["duration_formatted"] == "03:30"
    assert len(amap["sections"]) == 6
    assert len(amap["bars"]) == 210
    assert amap["tracks"] == list(bath_cfg.TRACK_NAMES)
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


def test_visualizer_mosaic_and_scene_mesh():
    # Intro ramps 4x3 -> 160x120 over 0..8s, native 320x240 in middle, reverses to 4x3 at end
    assert vis.mosaic_resolution_at(0.1, 210.0) == (4, 3)
    assert vis.mosaic_resolution_at(7.8, 210.0) == (160, 120)
    assert vis.mosaic_resolution_at(30.0, 210.0) is None
    assert vis.mosaic_resolution_at(202.2, 210.0) == (160, 120)
    assert vis.mosaic_resolution_at(209.9, 210.0) == (4, 3)

    mesh = vis.build_nature_scene()
    assert mesh.verts.ndim == 2 and mesh.verts.shape[1] == 3
    assert mesh.faces.shape[0] > 150
    assert np.any(mesh.is_water)
    assert np.any(mesh.is_ground)
    assert np.any(mesh.sway_w > 0.0)

    bv, bf, bc = vis.build_bird_geometry(np.array([1.0, 1.8, 0.0], dtype=np.float32), 0.5, 0.1, 0.4, 0.2)
    assert bv.shape[1] == 3 and bf.shape[0] == bc.shape[0] == 20


def test_evening_bike_ride_dsp_patterns_map_and_visualizer():
    sr = config.SAMPLE_RATE
    t = np.arange(int(0.5 * sr), dtype=np.float32) / float(sr)
    sub = synth.to_stereo(0.8 * np.sin(2.0 * np.pi * 55.0 * t))
    mids = synth.to_stereo(0.4 * np.sin(2.0 * np.pi * 330.0 * t))

    clipped = synth.bus_soft_clip(sub, mids, sub_gain=1.2, mid_gain=0.4, drive=1.5)
    assert clipped.shape == sub.shape and np.isfinite(clipped).all()
    assert float(np.max(np.abs(clipped))) <= 1.05

    chor = synth.effect_stereo_chorus(mids, rate=0.6, depth_ms=3.5, mix=0.45)
    wob = synth.effect_tape_wobble(mids, wow_rate=0.45, wow_depth=0.002, flutter_rate=5.5, flutter_depth=0.0006)
    dly = synth.effect_dotted_delay(mids, bpm=96, mix=0.3, feedback=0.42, cutoff_hz=2200)
    s12 = synth.effect_12bit_sampler(mids, bits=12, downsample=2)
    for arr in (chor, wob, dly, s12):
        assert arr.shape == mids.shape and arr.dtype == np.float32 and np.isfinite(arr).all()

    assert ride_cfg.SAMPLES_PER_BAR == 110250
    assert ride_cfg.TOTAL_DURATION_SECONDS == 240.0
    assert ride_cfg.step_to_sample(1, 16, swing=0.58) > ride_cfg.step_to_sample(1, 16, swing=0.0)

    for clip, bars in (
        (ride_patterns.drums_intro_hats(2), 2),
        (ride_patterns.drums_pocket_groove(4), 4),
        (ride_patterns.sub_bass_groove(4), 4),
        (ride_patterns.mid_bass_groove(4), 4),
        (ride_patterns.chords_80s_polysynth(4), 4),
        (ride_patterns.chords_analog_strings(4), 4),
        (ride_patterns.chords_marimba_broken(4, accent_only=False), 4),
        (ride_patterns.chords_marimba_broken(4, accent_only=True), 4),
        (ride_patterns.lead_chill_main(4), 4),
        (ride_patterns.bell_arp_texture(4), 4),
    ):
        assert clip.dtype == np.float32
        assert clip.shape == (ride_cfg.SAMPLES_PER_BAR * bars, 2)
        assert np.isfinite(clip).all()

    dm9 = [config.note_to_freq(n) for n in ("D3", "F3", "A3", "C4", "E4")]
    v_str = synth.synth_analog_strings(dm9, 0.8)
    v_mar = synth.synth_marimba_xylophone(config.note_to_freq("A4"), 0.45, brightness=0.35)
    v_80s = synth.synth_80s_polysynth(dm9, 0.8)
    for arr in (v_str, v_mar, v_80s):
        assert arr.dtype == np.float32 and np.isfinite(arr).all() and float(np.max(np.abs(arr))) > 0.01

    assert ride_cfg.CHORD_STYLE in ride_cfg.VALID_CHORD_STYLES
    amap = ride_song.build_arrangement_map()
    assert amap["track_name"] == "evening_bike_ride"
    assert amap["chord_style"] == ride_cfg.CHORD_STYLE
    assert amap["duration_formatted"] == "04:00"
    assert len(amap["bars"]) == 96
    assert len(amap["sections"]) == 6
    assert set(ride_song.ARRANGEMENT_GRID) == set(ride_cfg.TRACK_NAMES)

    # Verify Evening Bike Ride choreography timeline (pedaling, 90-deg T-turn, passing car, store break)
    dummy_mono = np.zeros(int(240 * 1000), dtype=np.float32)
    adata = bike_vis.extract_ride_audio_data(dummy_mono, 1000, amap)
    tl = bike_vis.simulate_ride(adata)
    assert tl.arc_s.shape[0] == adata.total_frames
    assert tl.bike_x.shape[0] == adata.total_frames
    assert tl.bike_z.shape[0] == adata.total_frames

    # 1) Forward crank & wheel rotation: angular velocity must be negative in YZ circle
    # so top of pedal/wheel moves forward (+Z) and bottom moves backward (-Z)
    f_ride = int(15 * 30)
    assert float(tl.crank_ang[f_ride + 1] - tl.crank_ang[f_ride]) < -0.05
    assert float(tl.wheel_ang[f_ride + 1] - tl.wheel_ang[f_ride]) < -0.1

    # 2) T-intersection 90-degree right turn from +Z park path onto continuous +X road
    assert abs(float(tl.bike_yaw[int(10 * 30)])) < 0.25
    assert abs(float(tl.bike_yaw[int(42 * 30)]) - (math.pi * 0.5)) < 0.05
    assert float(np.max(np.abs(tl.bike_roll[int(22 * 30) : int(36 * 30)]))) > 0.12

    # 3) Realistic passing car: right lane behind -> left passing lane -> merge back into right lane ahead
    assert math.isnan(float(tl.car_x[100]))
    assert math.isnan(float(tl.car_z[100]))
    f_approach = int(61 * 30)
    f_overtake = int(70 * 30)
    f_merged = int(75 * 30)
    right_lane_z = tl.z_inter - bike_vis.LANE_OFFSET
    left_lane_z = tl.z_inter + bike_vis.LANE_OFFSET
    assert float(tl.car_x[f_approach]) < float(tl.bike_x[f_approach]) - 5.0
    assert abs(float(tl.car_z[f_approach]) - right_lane_z) < 0.2
    assert abs(float(tl.car_z[f_overtake]) - left_lane_z) < 0.2
    assert float(tl.car_x[f_merged]) > float(tl.bike_x[f_merged]) + 10.0
    assert abs(float(tl.car_z[f_merged]) - right_lane_z) < 0.2

    # 4) Rider must come to a full stop and hold water bottle during Lush Breakdown (2:00-2:40)
    assert float(tl.speed[int(137 * 30)]) < 0.05
    assert bool(tl.bottle_in_hand[int(137 * 30)]) is True
    assert float(tl.speed[int(175 * 30)]) > 2.0
