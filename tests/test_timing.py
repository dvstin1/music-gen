# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright 2026 Dustin Massop
"""Tests for multi-track registry, sunset, bird_bath Risset engine, motifs, synths & 3D visualizer."""

from __future__ import annotations

import ast
import math
from pathlib import Path
import sys
import wave
import zipfile

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import audio_io  # noqa: E402
import config  # noqa: E402
import groovebox  # noqa: E402
import main as cli_main  # noqa: E402
import player  # noqa: E402
import synth  # noqa: E402
from tracks import DEFAULT_TRACK, available_tracks, get_track  # noqa: E402
from tracks.abyssal_pulse import config as abyss_cfg  # noqa: E402
from tracks.abyssal_pulse import patterns as abyss_patterns  # noqa: E402
from tracks.abyssal_pulse import song as abyss_song  # noqa: E402
from tracks.baile_phonk import config as baile_cfg  # noqa: E402
from tracks.baile_phonk import patterns as baile_patterns  # noqa: E402
from tracks.baile_phonk import song as baile_song  # noqa: E402
from tracks.baile_phonk import song_extended as baile_ext_song  # noqa: E402
from tracks.baile_phonk import song_slow as baile_slow_song  # noqa: E402
from tracks.bird_bath import config as bath_cfg  # noqa: E402
from tracks.bird_bath import patterns as bath_patterns  # noqa: E402
from tracks.bird_bath import song as bath_song  # noqa: E402
from tracks.boreal_night_watch import config as boreal_cfg  # noqa: E402
from tracks.boreal_night_watch import patterns as boreal_patterns  # noqa: E402
from tracks.boreal_night_watch import song as boreal_song  # noqa: E402
from tracks.canopy_glitch import config as canopy_cfg  # noqa: E402
from tracks.canopy_glitch import patterns as canopy_patterns  # noqa: E402
from tracks.canopy_glitch import song as canopy_song  # noqa: E402
from tracks.smelting_atrium import config as smelting_cfg  # noqa: E402
from tracks.smelting_atrium import patterns as smelting_patterns  # noqa: E402
from tracks.smelting_atrium import song as smelting_song  # noqa: E402
from tracks.serra_breaker import config as serra_cfg  # noqa: E402
from tracks.serra_breaker import patterns as serra_patterns  # noqa: E402
from tracks.serra_breaker import song as serra_song  # noqa: E402
from tracks.cold_dominion import config as cold_cfg  # noqa: E402
from tracks.cold_dominion import patterns as cold_patterns  # noqa: E402
from tracks.cold_dominion import song as cold_song  # noqa: E402
from tracks.crimson_horizon import config as crimson_cfg  # noqa: E402
from tracks.crimson_horizon import patterns as crimson_patterns  # noqa: E402
from tracks.crimson_horizon import song as crimson_song  # noqa: E402
from tracks.evening_bike_ride import config as ride_cfg  # noqa: E402
from tracks.evening_bike_ride import patterns as ride_patterns  # noqa: E402
from tracks.evening_bike_ride import song as ride_song  # noqa: E402
from tracks.forest_sprint import config as forest_cfg  # noqa: E402
from tracks.forest_sprint import patterns as forest_patterns  # noqa: E402
from tracks.forest_sprint import song as forest_song  # noqa: E402
from tracks.fractured_revelation import config as frac_cfg  # noqa: E402
from tracks.fractured_revelation import patterns as frac_patterns  # noqa: E402
from tracks.fractured_revelation import song as frac_song  # noqa: E402
from tracks.hearthvale_ashes import config as hv_ashes_cfg  # noqa: E402
from tracks.hearthvale_ashes import patterns as hv_ashes_patterns  # noqa: E402
from tracks.hearthvale_ashes import song as hv_ashes_song  # noqa: E402
from tracks.hearthvale_village import config as hv_village_cfg  # noqa: E402
from tracks.hearthvale_village import patterns as hv_village_patterns  # noqa: E402
from tracks.hearthvale_village import song as hv_village_song  # noqa: E402
from tracks.hornstrandir_drift import config as horn_cfg  # noqa: E402
from tracks.hornstrandir_drift import patterns as horn_patterns  # noqa: E402
from tracks.hornstrandir_drift import song as horn_song  # noqa: E402
from tracks.keygen_horizon import config as keygen_cfg  # noqa: E402
from tracks.keygen_horizon import patterns as keygen_patterns  # noqa: E402
from tracks.keygen_horizon import song as keygen_song  # noqa: E402
from tracks.meridian_odyssey import config as meridian_cfg  # noqa: E402
from tracks.meridian_odyssey import patterns as meridian_patterns  # noqa: E402
from tracks.meridian_odyssey import song as meridian_song  # noqa: E402
from tracks.obsidian_dune import config as dune_cfg  # noqa: E402
from tracks.obsidian_dune import patterns as dune_patterns  # noqa: E402
from tracks.obsidian_dune import song as dune_song  # noqa: E402
from tracks.pacific_meadow import config as meadow_cfg  # noqa: E402
from tracks.pacific_meadow import patterns as meadow_patterns  # noqa: E402
from tracks.pacific_meadow import song as meadow_song  # noqa: E402
from tracks.voronoi_prism import config as voronoi_cfg  # noqa: E402
from tracks.voronoi_prism import patterns as voronoi_patterns  # noqa: E402
from tracks.voronoi_prism import song as voronoi_song  # noqa: E402
from tracks.motifs import (  # noqa: E402
    agro_phonk_v1_melody,
    baile_phonk_v1_melody,
    baile_phonk_v2_melody,
    baile_phonk_v3_melody,
    bird_bath_v1_melody,
    bird_bath_v2_sustained,
    cobalt_atrium_v1_patterns,
    crimson_horizon_v1_hook,
    forest_sprint_v1_melody,
    forest_sprint_v2_melody,
    forest_sprint_v3_melody,
    keygen_horizon_v1_melody,
    pacific_meadow_v1_melody,
    pacific_meadow_v2_melody,
    meridian_odyssey_v1_patterns,
    meridian_odyssey_v2_patterns,
    meridian_odyssey_v3_patterns,
    meridian_odyssey_v4_patterns,
    meridian_odyssey_v5_patterns,
    meridian_odyssey_v6_patterns,
    sunlit_cruise_v1_melody,
    sunset_remastered_v1_cowbell,
    thunder_surge_v1_patterns,
    trackside_farewell_v1_melody,
    upbeat_chiptune_lead,
)
from tracks.skeleton import config as skel_cfg  # noqa: E402
from tracks.skeleton import patterns as skel_patterns  # noqa: E402
from tracks.skeleton import song as skel_song  # noqa: E402
from tracks.skeleton import song_extended as skel_ext_song  # noqa: E402
from tracks.submerged_signal import config as sub_cfg  # noqa: E402
from tracks.submerged_signal import patterns as sub_patterns  # noqa: E402
from tracks.submerged_signal import song as sub_song  # noqa: E402
from tracks.sunlit_cruise import config as sunlit_cfg  # noqa: E402
from tracks.sunlit_cruise import patterns as sunlit_patterns  # noqa: E402
from tracks.sunlit_cruise import song as sunlit_song  # noqa: E402
from tracks.sunset import config as sunset_cfg  # noqa: E402
from tracks.sunset import patterns as sunset_patterns  # noqa: E402
from tracks.sunset import song as sunset_song  # noqa: E402
from tracks.sunset_remastered import config as sunset_rem_cfg  # noqa: E402
from tracks.sunset_remastered import patterns as sunset_rem_patterns  # noqa: E402
from tracks.sunset_remastered import song as sunset_rem_song  # noqa: E402
from tracks.thunder_surge import config as thunder_cfg  # noqa: E402
from tracks.thunder_surge import patterns as thunder_patterns  # noqa: E402
from tracks.thunder_surge import song as thunder_song  # noqa: E402
from tracks.thunder_surge import song_slowed as thunder_slow_song  # noqa: E402
from tracks.thunder_surge import song_ultra_slowed as thunder_ultra_song  # noqa: E402
from tracks.trackside_farewell import config as trackside_cfg  # noqa: E402
from tracks.trackside_farewell import patterns as trackside_patterns  # noqa: E402
from tracks.trackside_farewell import song as trackside_song  # noqa: E402
from tracks.when_the_ssh_drops import config as ssh_cfg  # noqa: E402
from tracks.when_the_ssh_drops import patterns as ssh_patterns  # noqa: E402
from tracks.when_the_ssh_drops import song as ssh_song  # noqa: E402
from tracks.when_the_ssh_drops_vocal import config as ssh_vox_cfg  # noqa: E402
from tracks.when_the_ssh_drops_vocal import patterns as ssh_vox_patterns  # noqa: E402
from tracks.when_the_ssh_drops_vocal import song as ssh_vox_song  # noqa: E402
import visualizer_bird_bath as vis  # noqa: E402
import visualizer_boreal_night_watch as boreal_vis  # noqa: E402
import visualizer_canopy_glitch as canopy_vis  # noqa: E402
import visualizer_smelting_atrium as smelting_vis  # noqa: E402
import visualizer_serra_breaker as serra_vis  # noqa: E402
import visualizer_cold_dominion as cold_vis  # noqa: E402
import visualizer_default as default_vis  # noqa: E402
import visualizer_evening_bike_ride as bike_vis  # noqa: E402
import visualizer_forest_sprint as forest_vis  # noqa: E402
import visualizer_hornstrandir_drift as horn_vis  # noqa: E402
import visualizer_keygen_horizon as keygen_vis  # noqa: E402
import visualizer_meridian_odyssey as meridian_vis  # noqa: E402
import visualizer_obsidian_dune as dune_vis  # noqa: E402
import visualizer_pacific_meadow as meadow_vis  # noqa: E402
import visualizer_skeleton as skel_vis  # noqa: E402
import visualizer_skeleton_extended as skel_ext_vis  # noqa: E402
import visualizer_sunset_remastered as sunset_rem_vis  # noqa: E402
import visualizer_thunder_surge as thunder_vis  # noqa: E402
import visualizer_trackside_farewell as trackside_vis  # noqa: E402
import visualizer_voronoi_prism as voronoi_vis  # noqa: E402
import visualizer_when_the_ssh_drops as ssh_vis  # noqa: E402


def test_registry_and_cli_defaults():
    assert set(available_tracks()) == {
        "sunset",
        "sunset_remastered",
        "bird_bath",
        "evening_bike_ride",
        "skeleton",
        "skeleton_extended",
        "sunlit_cruise",
        "baile_phonk",
        "baile_phonk_slow",
        "baile_phonk_extended",
        "crimson_horizon",
        "submerged_signal",
        "abyssal_pulse",
        "hearthvale_village",
        "hearthvale_ashes",
        "when_the_ssh_drops",
        "when_the_ssh_drops_vocal",
        "carioca_bounce",
        "carioca_bounce_slowed",
        "carioca_bounce_ultra_slowed",
        "carioca_bounce_extended",
        "fractured_revelation",
        "trackside_farewell",
        "cold_dominion",
        "forest_sprint",
        "keygen_horizon",
        "obsidian_dune",
        "boreal_night_watch",
        "thunder_surge",
        "thunder_surge_slowed",
        "thunder_surge_ultra_slowed",
        "pacific_meadow",
        "canopy_glitch",
        "meridian_odyssey",
        "voronoi_prism",
        "smelting_atrium",
        "serra_breaker",
        "hornstrandir_drift",
    }
    assert DEFAULT_TRACK == "bird_bath"
    assert get_track("sunset").name == "sunset"
    assert get_track("sunset_remastered").name == "sunset_remastered"
    assert get_track("bird_bath").name == "bird_bath"
    assert get_track("evening_bike_ride").name == "evening_bike_ride"
    assert get_track("skeleton").name == "skeleton"
    assert get_track("skeleton_extended").name == "skeleton_extended"
    assert get_track("sunlit_cruise").name == "sunlit_cruise"
    assert get_track("baile_phonk").name == "baile_phonk"
    assert get_track("baile_phonk_slow").name == "baile_phonk_slow"
    assert get_track("baile_phonk_extended").name == "baile_phonk_extended"
    assert get_track("crimson_horizon").name == "crimson_horizon"
    assert get_track("submerged_signal").name == "submerged_signal"
    assert get_track("abyssal_pulse").name == "abyssal_pulse"
    assert get_track("hearthvale_village").name == "hearthvale_village"
    assert get_track("hearthvale_ashes").name == "hearthvale_ashes"
    assert get_track("when_the_ssh_drops").name == "when_the_ssh_drops"
    assert get_track("when_the_ssh_drops_vocal").name == "when_the_ssh_drops_vocal"
    assert get_track("carioca_bounce").name == "carioca_bounce"
    assert get_track("carioca_bounce_slowed").name == "carioca_bounce_slowed"
    assert get_track("carioca_bounce_ultra_slowed").name == "carioca_bounce_ultra_slowed"
    assert get_track("carioca_bounce_extended").name == "carioca_bounce_extended"
    assert get_track("fractured_revelation").name == "fractured_revelation"
    assert get_track("trackside_farewell").name == "trackside_farewell"
    assert cli_main.VISUALIZER_MODULES["skeleton"] == "visualizer_skeleton"
    assert cli_main.VISUALIZER_MODULES["skeleton_extended"] == "visualizer_skeleton_extended"
    assert cli_main.VISUALIZER_MODULES["trackside_farewell"] == "visualizer_trackside_farewell"
    args = cli_main.parse_args([])
    assert args.track == "bird_bath"
    assert args.convert_wavs is False
    args_conv = cli_main.parse_args(["--convert-wavs"])
    assert args_conv.convert_wavs is True
    args_skel = cli_main.parse_args(
        ["--track", "skeleton", "--render", "--stems", "--visualize", "--export-video"]
    )
    assert args_skel.track == "skeleton"
    assert args_skel.render is True
    assert args_skel.stems is True
    assert args_skel.visualize is True
    assert args_skel.export_video is True
    args_skel_ext = cli_main.parse_args(["--track", "skeleton_extended", "--render", "--stems"])
    assert args_skel_ext.track == "skeleton_extended"
    assert args_skel_ext.render is True
    assert args_skel_ext.stems is True
    args_sunlit = cli_main.parse_args(["--track", "sunlit_cruise", "--render", "--stems"])
    assert args_sunlit.track == "sunlit_cruise"
    assert args_sunlit.render is True
    assert args_sunlit.stems is True
    for baile_id in ("baile_phonk", "baile_phonk_slow", "baile_phonk_extended"):
        args_b = cli_main.parse_args(["--track", baile_id, "--render", "--stems"])
        assert args_b.track == baile_id
        assert args_b.render is True
        assert args_b.stems is True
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
    args_sunset_rem = cli_main.parse_args(["--track", "sunset_remastered", "--render", "--stems"])
    assert args_sunset_rem.track == "sunset_remastered"
    assert args_sunset_rem.render is True
    assert args_sunset_rem.stems is True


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


def test_bird_bath_calm_fold4wrap5_patterns_and_voices():
    # 0) Archived v1 & v2 sustained-chord motifs integrity
    assert bird_bath_v1_melody.ROOT_NOTE == "F"
    assert len(bird_bath_v1_melody.LEAD_MOTIF_V1_A) >= 8
    assert len(bird_bath_v1_melody.PLUCK_CALL_RESPONSE_V1) >= 8
    assert bird_bath_v2_sustained.BASS_PROGRESSION_V2 == ("G2", "D2", "F2", "C2")
    assert len(bird_bath_v2_sustained.CHORD_PROGRESSION_V2) == 4
    assert len(bird_bath_v2_sustained.LEAD_CALM_V2_A) >= 4

    # 1) Phase-offset Risset layer thinning: 4x strictly 0 in faster half (u < 0.5) & <= 0.60 overall
    for tick in range(24):
        assert bath_patterns.risset_layer_phase_gate(-1, tick, 0.2) == 1.0
        assert bath_patterns.risset_layer_phase_gate(0, tick, 0.2) == 1.0
        assert bath_patterns.risset_layer_phase_gate(2, tick, 0.25) == 0.0
        assert bath_patterns.risset_layer_phase_gate(2, tick, 0.49) == 0.0
    gates_4x_slow = [bath_patterns.risset_layer_phase_gate(2, t, 0.85) for t in range(16)]
    assert any(g == 0.0 for g in gates_4x_slow)
    assert any(g > 0.0 for g in gates_4x_slow)
    assert max(gates_4x_slow) <= bath_patterns.RISSET_4X_GAIN_SCALE + 1e-6

    gates_2x = [bath_patterns.risset_layer_phase_gate(1, t, 0.30) for t in range(12)]
    assert any(g == 0.0 for g in gates_2x) and any(g > 0.0 for g in gates_2x)

    # Soft water-droplet voice: gentle 12-18 ms attack ramp & highs > 3.2 kHz rolled off
    drop = bath_patterns.synth_water_droplet_voice(freq=587.33, duration=0.26, attack_s=0.015)
    assert drop.dtype == np.float32 and np.isfinite(drop).all()
    peak_drop = float(np.max(np.abs(drop)))
    assert peak_drop > 0.05
    assert float(np.max(np.abs(drop[: int(0.002 * config.SAMPLE_RATE)]))) < peak_drop * 0.20
    spec_d = np.abs(np.fft.rfft(drop))
    freqs_d = np.fft.rfftfreq(drop.size, d=1.0 / config.SAMPLE_RATE)
    hi_energy = float(np.mean(spec_d[freqs_d > 3400.0] ** 2))
    lo_energy = float(np.mean(spec_d[(freqs_d >= 200.0) & (freqs_d <= 2500.0)] ** 2))
    assert hi_energy < lo_energy * 0.01

    # 2) Phase-locked 1x breathing bass (<240 Hz) & 0.5x phase-pulsed chord swells
    assert bath_patterns.BASS_PROGRESSION == ("G2", "D2", "F2", "C2")
    bass_g2 = bath_patterns.synth_phase_breathing_bass(freq=config.note_to_freq("G2"), duration=1.4)
    assert bass_g2.dtype == np.float32 and np.isfinite(bass_g2).all()
    pk_b = float(np.max(np.abs(bass_g2)))
    assert pk_b > 0.15
    # Breathing envelope starts & finishes cleanly near zero
    assert float(np.max(np.abs(bass_g2[:64]))) < pk_b * 0.15
    assert float(np.max(np.abs(bass_g2[-64:]))) < pk_b * 0.15
    spec_b = np.abs(np.fft.rfft(bass_g2))
    freqs_b = np.fft.rfftfreq(bass_g2.size, d=1.0 / config.SAMPLE_RATE)
    assert float(np.mean(spec_b[freqs_b > 420.0] ** 2)) < float(np.mean(spec_b[freqs_b <= 240.0] ** 2)) * 0.01

    gm7_freqs = [config.note_to_freq(n) for n in ("G2", "D3", "F3", "Bb3")]
    swell = bath_patterns.synth_phase_chord_swell(gm7_freqs, duration=1.2)
    broken = bath_patterns.synth_phase_chord_swell(gm7_freqs[1:], duration=1.2, broken_stagger_s=0.06)
    for arr in (swell, broken):
        assert arr.dtype == np.float32 and arr.ndim == 2 and arr.shape[1] == 2
        assert np.isfinite(arr).all() and float(np.max(np.abs(arr))) > 0.05
        # Phase-pulsed bell envelope blooms in middle and fades cleanly at edges
        mid_rms = float(np.sqrt(np.mean(arr[arr.shape[0] // 3 : 2 * arr.shape[0] // 3] ** 2)))
        end_rms = float(np.sqrt(np.mean(arr[-800:] ** 2)))
        assert end_rms < mid_rms * 0.25

    # 3) Ultra-sparse 2x descending phase mod-3/div-3 raindrop plucks & 2-3 note lead calls
    assert 2 <= len(bath_patterns.LEAD_CALL_A) <= 3
    assert 2 <= len(bath_patterns.LEAD_CALL_B) <= 3
    assert 2 <= len(bath_patterns.LEAD_CALL_BREAKDOWN) <= 3
    assert 2 <= len(bath_patterns.LEAD_CALL_OUTRO) <= 3

    events_a = bath_patterns.generate_raindrop_events(max_phi_beats=200.0)
    events_b = bath_patterns.generate_raindrop_events(max_phi_beats=200.0)
    assert events_a == events_b
    rest_ratio = 1.0 - (len(events_a) / 400.0)
    assert rest_ratio >= 0.75
    for idx in range(1, len(events_a)):
        assert events_a[idx].phi_beats - events_a[idx - 1].phi_beats >= bath_patterns.RAINDROP_MIN_GAP_BEATS - 1e-9
    for ev in events_a:
        assert 0 <= ev.n_val <= 11
        assert 0.40 <= ev.span_beats <= 0.85
        assert math.isclose((ev.phi_beats * 2.0) % 1.0, 0.0, abs_tol=1e-9)
        bar_idx = int(ev.phi_beats // 4.0)
        root_name, triad = bath_patterns.CHORD_TRIAD_SPECS[bar_idx % 4]
        diff = ev.midi_note - config.note_to_midi(root_name)
        assert (diff % 12) in triad
        assert (diff // 12) in (0, 1, 2)
    bell = bath_patterns.synth_raindrop_bell(freq=587.33, duration=0.62)
    assert bell.dtype == np.float32 and np.isfinite(bell).all() and float(np.max(np.abs(bell))) > 0.05

    # 4) Clean 4-voice G-minor percussion (zero shaker/scratching), 4/8-tick hats & macro waves
    assert not hasattr(bath_patterns, "synth_brush_shaker_swell")
    assert bath_patterns.TOM_TUNING_HZ == {"G2": 98.0, "D3": 146.8, "F3": 174.6}
    assert len(bath_patterns.PERC_SYNCOPATED_BARS) == 4
    # Bar 3 stays completely open; no bar stacks multiple voices on the same step
    assert len(bath_patterns.PERC_SYNCOPATED_BARS[3]) == 0
    for bar_spec in bath_patterns.PERC_SYNCOPATED_BARS:
        steps = [ev[0] for ev in bar_spec]
        assert len(steps) == len(set(steps))

    # Varying 14-24 s macro waves separated by 4-7 s quiet recovery windows
    assert len(bath_patterns.MACRO_WAVES) >= 4
    wave_durs = [w.duration_sec for w in bath_patterns.MACRO_WAVES]
    assert all(14.0 <= d <= 24.0 for d in wave_durs)
    assert len(set(round(d, 1) for d in wave_durs)) >= 3
    for w in bath_patterns.MACRO_WAVES:
        assert w.entry_ticks in (4, 8) and w.exit_ticks in (4, 8)
    for w0, w1 in bath_patterns.RECOVERY_WINDOWS:
        assert 4.0 <= (w1 - w0) <= 7.0

    # Smooth 4- and 8-tick closed hi-hat phrase velocity tapers
    v4 = bath_patterns.hat_phrase_velocities(4, shape="fade_out")
    v8 = bath_patterns.hat_phrase_velocities(8, shape="fade_out")
    assert len(v4) == 4 and len(v8) == 8
    assert v4[0] > v4[-1] and v8[0] > v8[-1]

    # Strictly non-overlapping percussion schedule & silent inside recovery windows
    sched = bath_song.build_percussion_schedule()
    assert len(sched) >= 40
    for idx in range(1, len(sched)):
        assert sched[idx].t_start >= sched[idx - 1].t_end
    for hit in sched:
        for w0, w1 in bath_patterns.RECOVERY_WINDOWS:
            assert not (w0 <= hit.t_start < w1)

    v1_kick = bath_patterns.synth_soft_low_kick(body_hz=72.0, duration=0.26, attack_s=0.010)
    v2_tom = bath_patterns.synth_tuned_hand_tom(body_hz=98.0, duration=0.135)
    v3_rim = bath_patterns.synth_muted_rim_clave(pitch_hz=1180.0, duration=0.042)
    v4_hat = bath_patterns.synth_gentle_closed_hat(duration=0.044, velocity=1.0)
    assert v2_tom.size <= int(round(0.141 * config.SAMPLE_RATE))
    assert v3_rim.size <= int(round(0.056 * config.SAMPLE_RATE))
    assert int(round(0.035 * config.SAMPLE_RATE)) <= v4_hat.size <= int(round(0.056 * config.SAMPLE_RATE))
    for arr in (v1_kick, v2_tom, v3_rim, v4_hat):
        assert arr.dtype == np.float32 and np.isfinite(arr).all()
        assert 0.02 < float(np.max(np.abs(arr))) <= 1.0
    # Pillowy 10 ms kick attack & clean < 265 Hz low-pass body
    pk_lk = float(np.max(np.abs(v1_kick)))
    assert float(np.max(np.abs(v1_kick[: int(0.002 * config.SAMPLE_RATE)]))) < pk_lk * 0.25
    spec_lk = np.abs(np.fft.rfft(v1_kick))
    freqs_lk = np.fft.rfftfreq(v1_kick.size, d=1.0 / config.SAMPLE_RATE)
    assert float(np.mean(spec_lk[freqs_lk > 500.0] ** 2)) < float(np.mean(spec_lk[freqs_lk <= 260.0] ** 2)) * 0.01

    # 5) Smooth penultimate boundary transition (181-185 s raised-cosine fade, no abrupt drop)
    assert bath_song.PENULTIMATE_FADE_SEC >= 3.0
    for layer in ("risset_drums", "lead_synth", "pluck_counter", "harmony_pad"):
        g_end_climax = bath_song.SECTION_TRACK_PLAN["Climax / Wistful Overdrive"][layer][1]
        g_start_outro = bath_song.SECTION_TRACK_PLAN["Deconstruction Outro"][layer][0]
        assert math.isclose(g_end_climax, g_start_outro, abs_tol=1e-6)
    assert bath_song._track_gain_at("synth_bass", 181.0) > 0.85
    assert 0.25 < bath_song._track_gain_at("synth_bass", 183.0) < 0.70
    assert bath_song._track_gain_at("synth_bass", 184.95) < 0.02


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


def test_ogg_io_and_wav_conversion(tmp_path: Path):
    sr = config.SAMPLE_RATE
    t = np.arange(sr, dtype=np.float32) / float(sr)
    tone = np.column_stack((0.4 * np.sin(2.0 * np.pi * 220.0 * t), 0.4 * np.sin(2.0 * np.pi * 330.0 * t))).astype(
        np.float32
    )
    ogg_path = tmp_path / "sample.ogg"
    audio_io.write_ogg(ogg_path, tone, sample_rate=sr)
    assert ogg_path.exists() and ogg_path.stat().st_size > 1000

    stereo, mono, out_sr = audio_io.load_audio_stereo_and_mono(ogg_path, sample_rate=sr)
    assert out_sr == sr
    assert stereo.dtype == np.int16 and stereo.shape[1] == 2
    assert abs(stereo.shape[0] - sr) < 256
    assert mono.dtype == np.float32 and float(np.sqrt(np.mean(mono * mono))) > 0.15

    # Write a legacy WAV and verify convert_wavs_to_ogg converts and removes it
    sub_dir = tmp_path / "legacy_track"
    sub_dir.mkdir()
    wav_path = sub_dir / "master.wav"
    pcm = (np.clip(tone, -1.0, 1.0) * 32767.0).astype("<i2")
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())

    res = audio_io.convert_wavs_to_ogg(output_root=tmp_path, remove_wav=True, verbose=False)
    assert not wav_path.exists()
    assert (sub_dir / "master.ogg").exists()
    assert res["ogg_bytes"] < res["wav_bytes"]


def test_skeleton_structure_motifs_bass_dropout_and_visualizer():
    # Verify archived v1 agro_phonk melody motif integrity
    assert agro_phonk_v1_melody.ROOT_NOTE == "C#"
    assert agro_phonk_v1_melody.SCALE == "phrygian"
    assert len(agro_phonk_v1_melody.COWBELL_V1_A) >= 20
    assert len(agro_phonk_v1_melody.BEEPY_GLITCH_V1_A) >= 18
    assert len(agro_phonk_v1_melody.BUZZY_PORTA_V1_A) == 16

    assert skel_cfg.BPM == 140
    assert skel_cfg.TOTAL_BARS == 48
    assert skel_cfg.SAMPLES_PER_BEAT == 18900
    assert skel_cfg.SAMPLES_PER_BAR == 75600
    assert 82.0 <= skel_cfg.TOTAL_DURATION_SECONDS <= 86.0

    # Verify arrangement map structure (3 x 16-bar blocks, chorus repeats every 16 bars)
    amap = skel_song.build_arrangement_map()
    assert amap["track_name"] == "skeleton"
    assert amap["audio_file"] == "master.ogg"
    assert len(amap["bars"]) == 48
    assert len(amap["sections"]) == 3
    # Chorus hook repeats on Bars 13-16, 29-32, 45-48 (every 16 bars)
    chorus_bars = [b["bar"] for b in amap["bars"] if b["tracks"]["chorus_hook"]["active"]]
    assert chorus_bars == [13, 14, 15, 16, 29, 30, 31, 32, 45, 46, 47, 48]
    # Bass strictly inactive on Bars 17-32 (complete 16-bar dropout)
    bass_bars = [b["bar"] for b in amap["bars"] if b["tracks"]["reese_bass"]["active"]]
    assert bass_bars == list(range(1, 17)) + list(range(33, 49))

    # Verify sustained Reese bass audio: Block 1 active, Block 2 EXACT silence, Block 3 max return,
    # and sharp 150-250 ms micro-cutouts drop to ~0 silence inside their cutout windows
    bass = skel_patterns.render_sustained_reese_track(skel_cfg.TOTAL_SAMPLES)
    s16 = skel_cfg.bar_to_sample(16)
    s32 = skel_cfg.bar_to_sample(32)
    assert float(np.sqrt(np.mean(bass[:s16] ** 2))) > 0.25
    assert float(np.max(np.abs(bass[s16:s32]))) == 0.0
    assert float(np.sqrt(np.mean(bass[s32:] ** 2))) > 0.28

    _, b1_cuts, _, b3_cuts = skel_patterns.build_bass_notes_and_cutouts()
    for c0, c1 in b1_cuts + b3_cuts:
        dur_ms = (c1 - c0) * 1000.0 / float(skel_cfg.SAMPLE_RATE)
        assert 150.0 <= dur_ms <= 250.0
        mid_a = c0 + int(0.015 * skel_cfg.SAMPLE_RATE)
        mid_b = c1 - int(0.015 * skel_cfg.SAMPLE_RATE)
        assert float(np.max(np.abs(bass[mid_a:mid_b]))) < 1e-4

    # Verify all 4 melodic & hook layers + pitch/time-compressed chorus resampling
    cowbell = skel_patterns.render_grunge_cowbell_clip("a")
    glitch = skel_patterns.render_beepy_glitch_clip("a")
    porta = skel_patterns.render_buzzy_portamento_clip("a")
    chorus = skel_patterns.render_chorus_hook_4bars()
    assert cowbell.shape == (4 * skel_cfg.SAMPLES_PER_BAR, 2)
    assert glitch.shape == (4 * skel_cfg.SAMPLES_PER_BAR, 2)
    assert porta.shape == (8 * skel_cfg.SAMPLES_PER_BAR, 2)
    assert chorus.shape == (4 * skel_cfg.SAMPLES_PER_BAR, 2)
    for clip in (cowbell, glitch, porta, chorus):
        assert np.isfinite(clip).all()
        assert float(np.max(np.abs(clip))) > 0.15

    # Verify upward pitch-shift glitch shifts high-frequency centroid upward in second half
    g_note = synth.synth_beepy_glitch_lead(554.37, duration=0.25, glitch_semitones=12.0, glitch_at=0.4)
    assert g_note.ndim == 1 and np.isfinite(g_note).all()
    n_half = g_note.shape[0] // 2
    spec1 = np.abs(np.fft.rfft(g_note[: n_half - 400]))
    spec2 = np.abs(np.fft.rfft(g_note[n_half + 400 :]))
    f1 = np.fft.rfftfreq(n_half - 400, d=1.0 / skel_cfg.SAMPLE_RATE)
    f2 = np.fft.rfftfreq(g_note.shape[0] - (n_half + 400), d=1.0 / skel_cfg.SAMPLE_RATE)
    assert float(f2[np.argmax(spec2)]) > float(f1[np.argmax(spec1)]) * 1.6

    # Verify Skeleton 3D visualizer: 5 dance routines, dual-rate 1x/2x phases & bonfire dropout smolder
    seen_routines = {skel_vis.routine_for_bar(b) for b in range(48)}
    assert seen_routines == {0, 1, 2, 3, 4}
    sr_fast = 1000
    n_fast = int(round(skel_cfg.TOTAL_DURATION_SECONDS * sr_fast))
    dummy_master = np.zeros(n_fast, dtype=np.float32)
    dummy_bass = np.ones(n_fast, dtype=np.float32) * 0.5
    dummy_bass[int(27.43 * sr_fast) : int(54.86 * sr_fast)] = 0.0
    sdata = skel_vis.extract_skeleton_audio_data(dummy_master, sr_fast, amap, bass_mono=dummy_bass)
    assert np.allclose(sdata.beat_2x, sdata.beat_1x * 2.0)
    fsim = skel_vis.simulate_bonfire(sdata)
    # Bonfire drops to low smolder during Bars 17-32 bass dropout and flares back up at Bar 33+
    f_b1 = int(10.0 * skel_vis.FPS)
    f_drop = int(38.0 * skel_vis.FPS)
    f_b3 = int(64.0 * skel_vis.FPS)
    assert float(fsim.fire_power[f_drop]) < float(fsim.fire_power[f_b1]) * 0.55
    assert float(fsim.fire_power[f_b3]) > float(fsim.fire_power[f_b1])


def test_skeleton_extended_timing_chorus_cadence_and_bass_dropouts():
    # Exact 140 BPM integer timing & 192-bar (329.14s / 05:29) duration
    assert skel_ext_song.TRACK_ID == "skeleton_extended"
    assert skel_ext_song.BPM == 140
    assert skel_ext_song.ROOT_NOTE == "C#"
    assert skel_ext_song.SCALE == "phrygian"
    assert skel_ext_song.SAMPLES_PER_BEAT == 18900
    assert skel_ext_song.SAMPLES_PER_BAR == 75600
    assert skel_ext_song.TOTAL_BARS == 192
    assert skel_ext_song.TOTAL_SAMPLES == 75600 * 192
    assert math.isclose(skel_ext_song.TOTAL_DURATION_SECONDS, 329.142857, abs_tol=1e-4)

    # All 6 layers have distinct colors in player.TRACK_COLORS
    ext_colors = [player.TRACK_COLORS[name] for name in skel_ext_song.TRACK_NAMES]
    assert len(set(ext_colors)) == 6

    # Arrangement map, 8 sections, LockStates, Perform FX & 16-bar chorus cadence
    amap = skel_ext_song.build_arrangement_map()
    assert amap["track_name"] == "skeleton_extended"
    assert amap["audio_file"] == "master.ogg"
    assert amap["total_bars"] == 192
    assert amap["duration_formatted"] == "05:29"
    assert math.isclose(amap["duration_seconds"], 329.1429, abs_tol=1e-3)
    assert len(amap["bars"]) == 192
    assert len(amap["sections"]) == 8
    assert [sec["name"] for sec in amap["sections"]] == [
        "Crypt Awakening",
        "Heavy Assault (Double Block)",
        "Bass Dropout I",
        "Overload & Beat-Repeat Drop",
        "Half-Time Abyss & Tape-Stop Breakdown",
        "Relentless Overdrive (Peak Climax)",
        "Bass Dropout II",
        "Bone Dust Outro",
    ]
    assert len(amap["lock_states"]) >= 6
    assert len(amap["perform_fx"]) >= 5
    assert set(skel_ext_song.ARRANGEMENT_GRID) == set(skel_ext_song.TRACK_NAMES)

    # Chorus hook repeats at the end of every 16-bar block (Bars 13-16, 29-32, ..., 189-192)
    expected_chorus_bars = [
        bar
        for block_idx in range(12)
        for bar in range(block_idx * 16 + 13, block_idx * 16 + 17)
    ]
    chorus_bars = [b["bar"] for b in amap["bars"] if b["tracks"]["chorus_hook"]["active"]]
    assert chorus_bars == expected_chorus_bars
    assert len(chorus_bars) == 48

    # Both 16-bar bass dropouts (Bars 49-64 & Bars 161-176) and intro (1-8) strictly inactive in map
    for bar_num in list(range(1, 9)) + list(range(49, 65)) + list(range(161, 177)):
        assert amap["bars"][bar_num - 1]["tracks"]["reese_bass"]["active"] is False
    for bar_num in (9, 17, 33, 65, 97, 113, 129, 145, 177):
        assert amap["bars"][bar_num - 1]["tracks"]["reese_bass"]["active"] is True

    # Verify rendered Reese bass audio: exact 0.0 silence in both 16-bar dropouts, strong RMS
    # in active assault/overload/climax blocks, and 165-240 ms micro-cutouts drop to ~0
    bass = skel_ext_song.render_extended_reese_track(skel_ext_song.TOTAL_SAMPLES)
    assert bass.shape == (skel_ext_song.TOTAL_SAMPLES, 2)
    assert bass.dtype == np.float32 and np.isfinite(bass).all()
    for drop_start, drop_end in skel_ext_song.BASS_DROPOUT_RANGES:
        s0 = skel_cfg.bar_to_sample(drop_start - 1)
        s1 = skel_cfg.bar_to_sample(drop_end)
        assert float(np.max(np.abs(bass[s0:s1]))) == 0.0
    assert float(np.max(np.abs(bass[: skel_cfg.bar_to_sample(8)]))) == 0.0
    assert float(np.sqrt(np.mean(bass[skel_cfg.bar_to_sample(16) : skel_cfg.bar_to_sample(32)] ** 2))) > 0.25
    assert float(np.sqrt(np.mean(bass[skel_cfg.bar_to_sample(128) : skel_cfg.bar_to_sample(160)] ** 2))) > 0.28

    cutouts = skel_ext_song.build_extended_bass_cutouts()
    assert len(cutouts) >= 50
    for c0, c1 in cutouts:
        dur_ms = (c1 - c0) * 1000.0 / float(skel_cfg.SAMPLE_RATE)
        assert 165.0 <= dur_ms <= 240.0
        mid_a = c0 + int(0.015 * skel_cfg.SAMPLE_RATE)
        mid_b = c1 - int(0.015 * skel_cfg.SAMPLE_RATE)
        assert float(np.max(np.abs(bass[mid_a:mid_b]))) < 1e-4


def test_sunlit_cruise_timing_gated_snare_patterns_and_map():
    # Verify archived v1 sunlit_cruise melody motif integrity
    assert sunlit_cruise_v1_melody.ROOT_NOTE == "F"
    assert sunlit_cruise_v1_melody.TEMPO_BPM == 112
    assert len(sunlit_cruise_v1_melody.LEAD_V1_VERSE) >= 12
    assert len(sunlit_cruise_v1_melody.LEAD_V1_CHORUS) >= 14

    # Verify exact 112 BPM integer timing and ~05:26 duration
    assert sunlit_cfg.BPM == 112
    assert sunlit_cfg.BEATS_PER_BAR == 4
    assert sunlit_cfg.TOTAL_BARS == 152
    assert sunlit_cfg.SAMPLE_RATE == 44100
    assert sunlit_cfg.SAMPLES_PER_BEAT == 23625
    assert sunlit_cfg.SAMPLES_PER_BAR == 94500
    assert sunlit_cfg.TOTAL_SAMPLES == 94500 * 152
    assert math.isclose(sunlit_cfg.TOTAL_DURATION_SECONDS, 325.7143, abs_tol=1e-3)

    # Verify warm F Major / D Minor relative harmony & soulful D4-D5 core motif range
    assert [name for name, _ in sunlit_patterns.CHORDS_PROG_A] == ["Fmaj9", "Am7", "Dm9", "Bbmaj7"]
    assert [name for name, _ in sunlit_patterns.CHORDS_PROG_B] == ["Dm9", "Bbmaj7", "Fmaj9", "Csus4"]
    d4_midi, d5_midi = config.note_to_midi("D4"), config.note_to_midi("D5")
    for motif in (sunlit_patterns.CORE_MOTIF_A, sunlit_patterns.CORE_MOTIF_B):
        for _, _, note_name, _, _, _ in motif:
            midi_val = config.note_to_midi(note_name)
            assert d4_midi <= midi_val <= d5_midi, f"Core motif note {note_name} outside D4-D5"

    # Verify Horizon Lift (Bar 37, Dm9) opening bar uses strictly consonant Dm7/9 chord tones
    bar37_notes = {note_name for ev_bar, _, note_name, _, _, _ in sunlit_patterns.CORE_MOTIF_B if ev_bar == 0}
    assert bar37_notes <= {"D4", "F4", "A4", "C5", "D5"}

    # Verify bell_counter answer mode stays strictly silent during Bar 1 & Bar 3 (only Bar 2 & 4 rests)
    bell_ans = sunlit_patterns.bell_counter_loop(4, prog="a", mode="answer")
    bar_n = sunlit_cfg.SAMPLES_PER_BAR
    assert float(np.max(np.abs(bell_ans[:bar_n]))) < 1e-6
    assert float(np.max(np.abs(bell_ans[2 * bar_n + 20000 : 3 * bar_n]))) < 1e-4

    # Verify synth_gated_snare(): punchy 195 Hz body + 180 ms gated stereo burst
    snare = synth.synth_gated_snare(duration=0.28, body_hz=195.0, gate_ms=180.0, seed=1984)
    assert snare.dtype == np.float32
    assert snare.ndim == 2 and snare.shape[1] == 2
    assert np.isfinite(snare).all()
    gate_idx = int(round(0.180 * sunlit_cfg.SAMPLE_RATE))
    rms_burst = float(np.sqrt(np.mean(snare[:gate_idx] ** 2)))
    rms_post_gate = float(np.sqrt(np.mean(snare[gate_idx + 400 :] ** 2)))
    assert rms_burst > 0.08
    assert rms_post_gate < rms_burst * 0.15

    # Verify distinct player.py TRACK_COLORS for all 7 layers
    sunlit_colors = [player.TRACK_COLORS[name] for name in sunlit_cfg.TRACK_NAMES]
    assert len(set(sunlit_colors)) == 7

    # Verify all reusable 4-bar pattern generators, 3 bass articulations, half-time & ear candy
    for clip in (
        sunlit_patterns.drums_cruise_groove(4),
        sunlit_patterns.drums_chorus_drive(4),
        sunlit_patterns.drums_perc_spotlight(4),
        sunlit_patterns.drums_bridge_halftime(4),
        sunlit_patterns.drums_bridge_perc(4),
        sunlit_patterns.drums_bridge_build(4),
        sunlit_patterns.sub_bass_octave(4, prog="a", style="pocket"),
        sunlit_patterns.sub_bass_octave(4, prog="b", style="rolling16"),
        sunlit_patterns.sub_bass_octave(4, prog="b", style="staccato"),
        sunlit_patterns.mid_bass_octave(4, prog="a", style="pocket"),
        sunlit_patterns.mid_bass_octave(4, prog="b", style="rolling16"),
        sunlit_patterns.mid_bass_octave(4, prog="b", style="staccato"),
        sunlit_patterns.poly_chords_loop(4, prog="a"),
        sunlit_patterns.poly_ear_candy_stabs(4, prog="b"),
        sunlit_patterns.arp_runner_loop(4, prog="b", mode="trade"),
        sunlit_patterns.lead_melody_loop(4, variant="chorus_warm"),
        sunlit_patterns.bell_counter_loop(4, prog="a", mode="answer"),
        sunlit_patterns.bell_counter_loop(4, prog="b", mode="bridge"),
        sunlit_patterns.string_swell_loop(4, prog="b"),
    ):
        assert clip.dtype == np.float32
        assert clip.shape == (sunlit_cfg.SAMPLES_PER_BAR * 4, 2)
        assert np.isfinite(clip).all()
        assert float(np.max(np.abs(clip))) > 0.02

    # Verify 2-beat turnaround & 1-bar flourish generators
    tom_2b = sunlit_patterns.make_80s_tom_turnaround_2beats()
    riser_2b = sunlit_patterns.make_noise_riser_2beats()
    fl_1b = sunlit_patterns.lead_tail_flourish(prog="b")
    assert tom_2b.shape == (sunlit_cfg.SAMPLES_PER_BEAT * 2, 2) and np.isfinite(tom_2b).all()
    assert riser_2b.shape == (sunlit_cfg.SAMPLES_PER_BEAT * 2, 2) and np.isfinite(riser_2b).all()
    assert fl_1b.shape == (sunlit_cfg.SAMPLES_PER_BAR, 2) and np.isfinite(fl_1b).all()

    # Verify arrangement map, 8 sections, turnarounds, energetic Bar 1 launch & melodic weaving
    amap = sunlit_song.build_arrangement_map()
    assert amap["track_name"] == "sunlit_cruise"
    assert amap["audio_file"] == "master.ogg"
    assert amap["duration_formatted"] == "05:26"
    assert len(amap["bars"]) == 152
    assert len(amap["sections"]) == 8
    assert len(amap["knob_automations"]) >= 5
    assert len(amap["turnarounds"]) >= 10
    assert amap["bars"][76]["tracks"]["drums_synthwave"]["clip"] == "drums_bridge_halftime"
    assert amap["bars"][88]["tracks"]["drums_synthwave"]["clip"] == "drums_cruise_groove"
    assert amap["bars"][16]["tracks"]["synth_bass"]["clip"] == "bass_a_pocket"
    assert amap["bars"][36]["tracks"]["synth_bass"]["clip"] == "bass_b_rolling16"
    assert amap["bars"][56]["tracks"]["synth_bass"]["clip"] == "bass_b_staccato"
    assert set(sunlit_song.ARRANGEMENT_GRID) == set(sunlit_cfg.TRACK_NAMES)

    # Energetic launch on Bar 1 (drums, bass, poly_chords active immediately; arp enters Bar 9)
    bar1 = amap["bars"][0]["tracks"]
    assert bar1["drums_synthwave"]["active"] is True
    assert bar1["synth_bass"]["active"] is True
    assert bar1["poly_chords"]["active"] is True
    assert bar1["arp_runner"]["active"] is False
    assert amap["bars"][8]["tracks"]["arp_runner"]["active"] is True
    assert amap["bars"][16]["tracks"]["arp_runner"]["active"] is False

    # All 5 melodic layers never clutter simultaneously outside Peak Daylight Chorus (Bars 97-120)
    melodic_layers = ("poly_chords", "arp_runner", "lead_melody", "bell_counter", "string_swell")
    for b_entry in amap["bars"]:
        active_melodic = sum(1 for m in melodic_layers if b_entry["tracks"][m]["active"])
        if not (97 <= b_entry["bar"] <= 120):
            assert active_melodic < 5, f"All 5 melodic layers active on non-chorus bar {b_entry['bar']}"


def test_baile_phonk_variants_timing_harmony_patterns_and_maps():
    # 0) Verify archived v1 & v2 melody motifs + 4 genre-authentic Brazilian phonk drum voices
    assert baile_phonk_v1_melody.ROOT_NOTE == "G"
    assert len(baile_phonk_v1_melody.MAIN_HOOK_V1_A) >= 20
    assert len(baile_phonk_v1_melody.MAIN_HOOK_V1_B) >= 20
    assert baile_phonk_v2_melody.ROOT_NOTE == "G"
    assert len(baile_phonk_v2_melody.MAIN_HOOK_V2_A) >= 20
    assert len(baile_phonk_v2_melody.MAIN_HOOK_V2_B) >= 20
    assert baile_phonk_v3_melody.ROOT_NOTE == "G"
    assert len(baile_phonk_v3_melody.MAIN_HOOK_V3_A) >= 20
    assert len(baile_phonk_v3_melody.MAIN_HOOK_V3_B) >= 20

    bk = synth.synth_baile_kick(duration=0.28, drive=2.2)
    ps = synth.synth_pancadao_snare(duration=0.22, drive=2.0)
    at_lo = synth.synth_atabaque_tom(pitch_hz=98.0, duration=0.26, drive=1.6)
    at_mid = synth.synth_atabaque_tom(pitch_hz=142.0, duration=0.22, drive=1.6)
    ph_c = synth.synth_phonk_hat(duration=0.07, open_hat=False)
    ph_o = synth.synth_phonk_hat(duration=0.07, open_hat=True)
    sub_punch = synth.synth_sub_bass(
        49.0, duration=0.35, attack_s=0.004, punch_start_hz=95.0, punch_ms=22.0
    )
    for arr in (bk, ps, at_lo, at_mid, ph_c, ph_o, sub_punch):
        assert arr.dtype == np.float32
        assert arr.ndim == 1 and arr.size > 0
        assert np.isfinite(arr).all()
        assert float(np.max(np.abs(arr))) > 0.08
    assert ph_o.shape[0] > ph_c.shape[0]

    # Verify sparse 5-note call-and-response hook: {G4, Bb4, C5, D5} + single Eb5 on Bar 4,
    # Bars 1 & 3 (Call) have 3-4 hits, Bars 2 & 4 (Response) have 2-3 hits + full beats 3-4 rest,
    # and >= 45% of the 64-step 4-bar phrase is free of melody notes.
    for hook in (baile_patterns.MAIN_HOOK_A, baile_patterns.MAIN_HOOK_B):
        all_notes = {note for _, _, note, _, _ in hook}
        assert all_notes == {"G4", "Bb4", "C5", "D5", "Eb5"}
        eb5_bars = [bar_i for bar_i, _, note, _, _ in hook if note == "Eb5"]
        assert eb5_bars == [3]
        for call_bar in (0, 2):
            hits = [ev for ev in hook if ev[0] == call_bar]
            assert 3 <= len(hits) <= 4
        for resp_bar in (1, 3):
            hits = [ev for ev in hook if ev[0] == resp_bar]
            assert 2 <= len(hits) <= 3
            assert all(ev[1] < 8 for ev in hits)
        sounding_steps = sum(ev[3] for ev in hook)
        free_frac = 1.0 - (sounding_steps / 64.0)
        assert free_frac >= 0.45

    # 1) Exact integer timing & durations for all three registered variants
    reg = baile_cfg.REGULAR_CONFIG
    slow = baile_cfg.SLOW_CONFIG
    ext = baile_cfg.EXTENDED_CONFIG

    assert reg.track_id == "baile_phonk"
    assert reg.bpm == 136
    assert reg.total_bars == 48
    assert reg.samples_per_beat == 19455
    assert reg.samples_per_bar == 77820
    assert reg.total_samples == 77820 * 48
    assert 84.65 <= reg.total_duration_seconds <= 84.75

    assert slow.track_id == "baile_phonk_slow"
    assert slow.bpm == 96
    assert slow.total_bars == 45
    assert slow.samples_per_bar == 110250
    assert slow.total_samples == 110250 * 45
    assert math.isclose(slow.total_duration_seconds, 112.5, abs_tol=1e-4)
    assert slow.melody_lp_hz < reg.melody_lp_hz
    assert slow.sub_weight_mult > reg.sub_weight_mult
    assert slow.reverb_base_wet > reg.reverb_base_wet

    assert ext.track_id == "baile_phonk_extended"
    assert ext.bpm == 136
    assert ext.total_bars == 156
    assert ext.samples_per_beat == 19455
    assert ext.samples_per_bar == 77820
    assert ext.total_samples == 77820 * 156
    assert 275.20 <= ext.total_duration_seconds <= 275.35

    # 2) Distinct player.py TRACK_COLORS for all 7 layers
    baile_colors = [player.TRACK_COLORS[name] for name in baile_cfg.TRACK_NAMES]
    assert len(set(baile_colors)) == 7

    # 3) Strictly harmonized accent stabs: +12 st derived directly from main_melody's 3 key accents
    for hook in (baile_patterns.MAIN_HOOK_A, baile_patterns.MAIN_HOOK_B):
        hook_lookup = {(bar_i, st): note for bar_i, st, note, _, _ in hook}
        derived = baile_patterns.derive_octave_backup_events(hook, include_two_octaves=False)
        assert 2 <= len(derived) <= 3
        shifts = {shift_st for _, _, _, shift_st, _, _, _ in derived}
        assert shifts == {12}
        for bar_i, st, src_note, shift_st, target_midi, _, _ in derived:
            assert (bar_i, st) in hook_lookup
            assert hook_lookup[(bar_i, st)] == src_note
            assert target_midi == config.note_to_midi(src_note) + shift_st
            assert (target_midi % 12) == (config.note_to_midi(src_note) % 12)

    # Verify sustain chords match Gm7 -> Ebmaj7 -> Cm7 -> Dsus4
    assert [name for name, _ in baile_patterns.SUSTAIN_CHORDS] == [
        "Gm7",
        "Ebmaj7",
        "Cm7",
        "Dsus4",
    ]

    # 4) Verify reusable 4-bar clips and 1-beat turnaround generators for regular & slow configs
    for cfg in (reg, slow):
        for clip in (
            baile_patterns.drums_baile_intro(4, cfg=cfg),
            baile_patterns.drums_baile_main(4, climax=False, cfg=cfg),
            baile_patterns.drums_baile_main(4, climax=True, cfg=cfg),
            baile_patterns.drums_baile_halftime(4, cfg=cfg),
            baile_patterns.drums_baile_build(4, cfg=cfg),
            baile_patterns.perc_tamborzao_groove(4, spotlight=False, cfg=cfg),
            baile_patterns.perc_tamborzao_groove(4, spotlight=True, cfg=cfg),
            baile_patterns.sub_bass_loop(4, mode="steady", cfg=cfg),
            baile_patterns.mid_bass_loop(4, mode="steady", cfg=cfg),
            baile_patterns.main_melody_loop(4, variant="a", cfg=cfg),
            baile_patterns.main_melody_loop(4, variant="b", cfg=cfg),
            baile_patterns.octave_backup_loop(4, variant="a", mode="full", cfg=cfg),
            baile_patterns.sustain_bed_loop(4, sparse=True, cfg=cfg),
        ):
            assert clip.dtype == np.float32
            assert clip.shape == (cfg.samples_per_bar * 4, 2)
            assert np.isfinite(clip).all()
            assert float(np.max(np.abs(clip))) > 0.02

        # Verify sub_bass is strictly mono (<115 Hz core) & drives bus_soft_clip to ~1.35-1.60 pre-tanh
        sub_clip = baile_patterns.sub_bass_loop(4, mode="steady", cfg=cfg)
        mid_clip = baile_patterns.mid_bass_loop(4, mode="steady", cfg=cfg)
        assert np.allclose(sub_clip[:, 0], sub_clip[:, 1], atol=1e-6)
        pre_clip_pk = float(np.max(np.abs(sub_clip * cfg.sub_weight_mult * 1.50 + mid_clip * 0.52)))
        assert 1.35 <= pre_clip_pk <= 1.65

        t_fill = baile_patterns.make_tamborzao_turnaround_1beat(cfg=cfg)
        t_rise = baile_patterns.make_hat_roll_riser_1beat(cfg=cfg)
        ts_1b = baile_patterns.make_timestretch_fill_1bar(cfg=cfg)
        ts_2b = baile_patterns.make_timestretch_fill_2bar(cfg=cfg)
        assert t_fill.shape == (cfg.samples_per_beat, 2) and np.isfinite(t_fill).all()
        assert t_rise.shape == (cfg.samples_per_beat, 2) and np.isfinite(t_rise).all()
        assert ts_1b.shape == (cfg.samples_per_bar, 2) and np.isfinite(ts_1b).all()
        assert ts_2b.shape == (2 * cfg.samples_per_bar, 2) and np.isfinite(ts_2b).all()

    # 5) Verify bass bus_soft_clip drive curves stay within [1.3, 1.6] and arrangement maps have zero clashes
    maps_and_specs = (
        (baile_song.build_arrangement_map(reg), reg, 3),
        (baile_slow_song.build_arrangement_map(), slow, 3),
        (baile_ext_song.build_arrangement_map(), ext, 8),
    )
    for amap, cfg, expected_sections in maps_and_specs:
        drive_curve = baile_song.build_bass_drive_curve(cfg)
        assert drive_curve.shape == (cfg.total_samples,)
        assert float(np.min(drive_curve)) >= 1.30 - 1e-5
        assert float(np.max(drive_curve)) <= 1.60 + 1e-5
        assert float(np.max(drive_curve)) >= 1.58

        assert amap["track_name"] == cfg.track_id
        assert amap["audio_file"] == "master.ogg"
        assert amap["bpm"] == cfg.bpm
        assert amap["total_bars"] == cfg.total_bars
        assert len(amap["bars"]) == cfg.total_bars
        assert len(amap["sections"]) == expected_sections
        assert len(amap["knob_automations"]) >= 5
        assert len(amap["cutouts"]) >= 2
        assert len(amap["turnarounds"]) >= 3

        # Zero harmonic clashes: Phrygian Hook B never coincides with Dsus4 sustain_bed,
        # and octave_backup always matches main_melody's exact hook variant (a vs b).
        for bar_entry in amap["bars"]:
            tr = bar_entry["tracks"]
            mel_clip = tr["main_melody"]["clip"]
            oct_clip = tr["octave_backup"]["clip"]
            if tr["sustain_bed"]["active"]:
                assert mel_clip != "main_melody_b", f"Clash on bar {bar_entry['bar']} of {cfg.track_id}"
                assert oct_clip not in ("octave_backup_b", "octave_backup_b_soft")
            if tr["main_melody"]["active"] and tr["octave_backup"]["active"]:
                is_b_mel = mel_clip == "main_melody_b"
                is_b_oct = oct_clip in ("octave_backup_b", "octave_backup_b_soft")
                assert is_b_mel == is_b_oct

    # Verify extended 8-section journey names & formatted duration (04:35)
    ext_map = baile_ext_song.build_arrangement_map()
    assert ext_map["duration_formatted"] == "04:35"
    assert [sec["name"] for sec in ext_map["sections"]] == [
        "Intro Sweep",
        "Groove Lock",
        "Main Drop",
        "Tamborzao Perc & HPF Breakdown",
        "Half-Time Sub Bridge",
        "Knob-Twist Riser",
        "Climax Drop",
        "Progressive Mute-Out Outro",
    ]


def test_groovebox_primitives_perform_fx_and_crimson_horizon():
    sr = config.SAMPLE_RATE
    spb = crimson_cfg.SAMPLES_PER_BAR

    # 1) Groove quantize, MPC swing, micro-timing jitter & velocity accents
    straight = groovebox.humanize_grid([0, 1, 2, 3], spb, swing=0.50, jitter_ms=0.0, seed=1)
    swung = groovebox.humanize_grid([0, 1, 2, 3], spb, swing=0.58, jitter_ms=0.0, seed=1)
    assert swung[1][0] > straight[1][0]
    assert swung[3][0] > straight[3][0]
    assert swung[0][1] > swung[1][1]

    # 2) Step probability (0.0 vs 1.0) & ratcheting with smooth decay
    hit = synth.synth_phonk_hat(duration=0.05)
    ev_never = [groovebox.StepEvent(0, hit, velocity=1.0, prob=0.0, ratchet=1)]
    ev_ratchet = [groovebox.StepEvent(0, hit, velocity=1.0, prob=1.0, ratchet=4)]
    buf_never = groovebox.render_step_sequence(ev_never, spb, bars=1, seed=9)
    buf_ratch = groovebox.render_step_sequence(ev_ratchet, spb, bars=1, seed=9)
    assert float(np.max(np.abs(buf_never))) == 0.0
    assert buf_ratch.shape == (spb, 2) and np.isfinite(buf_ratch).all()
    assert float(np.max(np.abs(buf_ratch))) > 0.1

    # 3) Perform FX in synth.py: effect_tape_stop, effect_beat_repeat, effect_speaker_flavor
    t = np.arange(sr, dtype=np.float32) / float(sr)
    tone = synth.to_stereo(0.45 * np.sin(2.0 * np.pi * 440.0 * t))
    stopped = synth.effect_tape_stop(tone, stop_beats=1.0, bpm=128.0, curve=2.2)
    repeated = synth.effect_beat_repeat(tone, repeat_samples=sr // 8, num_repeats=4, filter_rise=True)
    for mode in ("radio", "boombox", "cassette"):
        flavored = synth.effect_speaker_flavor(tone, mode=mode)
        assert flavored.shape == tone.shape and np.isfinite(flavored).all()
    assert stopped.shape == tone.shape and np.isfinite(stopped).all()
    assert float(np.max(np.abs(stopped[-64:]))) < 0.02
    assert repeated.shape == tone.shape and np.isfinite(repeated).all()

    # 4) LockStates & morph_states
    sa = groovebox.LockState("A", {"drums": 0.0, "pad": 1.0}, lpf_hz=800.0, drive=1.0, reverb_wet=0.5)
    sb = groovebox.LockState("B", {"drums": 1.0, "pad": 0.2}, lpf_hz=12000.0, drive=2.0, reverb_wet=0.1)
    m = groovebox.morph_states(sa, sb, 1000, curve="cosine")
    assert math.isclose(float(m["track_gains"]["drums"][0]), 0.0, abs_tol=1e-5)
    assert math.isclose(float(m["track_gains"]["drums"][-1]), 1.0, abs_tol=1e-5)
    assert math.isclose(float(m["lpf_hz"][0]), 800.0, rel_tol=1e-4)
    assert math.isclose(float(m["lpf_hz"][-1]), 12000.0, rel_tol=1e-4)

    # 5) HarmonyTrack chord/scale lock snapping
    harm = crimson_cfg.HARMONY_TRACK
    assert harm.chord_at(1).name == "Fm9"
    assert harm.chord_at(4).name == "Eb6"
    assert harm.chord_at(60).name == "Csus4"
    # F#4 (MIDI 66) is outside Fm9; must snap cleanly to F4 (65) or G4 (67)
    snapped_chord = harm.snap_to_harmony(66, bar=1, mode="chord")
    assert (snapped_chord % 12) in harm.chord_at(1).chord_tones

    # 6) Crimson Horizon archived v1 hook, 8-bar anthem hook, storm re-entry & timing
    assert crimson_horizon_v1_hook.ROOT_NOTE == "F"
    assert len(crimson_horizon_v1_hook.ANTHEM_HOOK_V1) == 16
    assert {ev[0] for ev in crimson_patterns.ANTHEM_HOOK_8BAR} == set(range(8))
    # Opening call (Bar 0) repeats identically on Bar 4, and Bar 6 holds sustained C6 climax
    bar0_call = [(st, n, l) for b, st, n, l, _ in crimson_patterns.ANTHEM_HOOK_8BAR if b == 0]
    bar4_call = [(st, n, l) for b, st, n, l, _ in crimson_patterns.ANTHEM_HOOK_8BAR if b == 4]
    assert bar0_call == bar4_call
    assert any(b == 6 and n == "C6" and l >= 6.0 for b, _, n, l, _ in crimson_patterns.ANTHEM_HOOK_8BAR)

    assert crimson_cfg.BPM == 128
    assert crimson_cfg.TOTAL_BARS == 128
    assert crimson_cfg.SAMPLES_PER_BEAT == 20671
    assert crimson_cfg.SAMPLES_PER_BAR == 82684
    assert crimson_cfg.TOTAL_SAMPLES == 82684 * 128
    assert 239.95 <= crimson_cfg.TOTAL_DURATION_SECONDS <= 240.05

    crimson_colors = [player.TRACK_COLORS[name] for name in crimson_cfg.TRACK_NAMES]
    assert len(set(crimson_colors)) == 7

    for clip, bars in (
        (crimson_patterns.drums_breakbeat_loop(4), 4),
        (crimson_patterns.perc_fills_groove(4), 4),
        (crimson_patterns.perc_storm_reentry_10bars(), 10),
        (crimson_patterns.sub_bass_loop(4, prog="a"), 4),
        (crimson_patterns.acid_reese_bass_loop(4, prog="a"), 4),
        (crimson_patterns.string_anthem_loop(4, prog="a"), 4),
        (crimson_patterns.lead_brass_hook_loop(8, start_bar_global=33), 8),
        (crimson_patterns.breakdown_piano_bell_motif(4, start_bar_global=57), 4),
        (crimson_patterns.arp_pulse_loop(4, start_bar_global=17), 4),
    ):
        assert clip.dtype == np.float32
        assert clip.shape == (crimson_cfg.SAMPLES_PER_BAR * bars, 2)
        assert np.isfinite(clip).all()
        assert float(np.max(np.abs(clip))) > 0.02

    cmap = crimson_song.build_arrangement_map()
    assert cmap["track_name"] == "crimson_horizon"
    assert cmap["audio_file"] == "master.ogg"
    assert cmap["duration_formatted"] == "04:00"
    assert len(cmap["bars"]) == 128
    assert len(cmap["sections"]) == 7
    assert len(cmap["lock_states"]) >= 6
    assert len(cmap["perform_fx"]) >= 5
    # Eye of the Storm: Bars 57-62 percussion strictly stripped; Bar 63-72 re-entry active
    for b_num in range(57, 63):
        assert cmap["bars"][b_num - 1]["tracks"]["perc_fills"]["active"] is False
    for b_num in range(63, 73):
        assert cmap["bars"][b_num - 1]["tracks"]["perc_fills"]["active"] is True
        assert cmap["bars"][b_num - 1]["tracks"]["perc_fills"]["clip"] == "perc_storm_reentry"
    assert set(crimson_song.ARRANGEMENT_GRID) == set(crimson_cfg.TRACK_NAMES)


def test_skill_package_in_sync():
    root = config.PROJECT_ROOT
    agents_md = root / "AGENTS.md"
    skill_dir = root / "skills" / "music-gen-studio"
    skill_md = skill_dir / "SKILL.md"
    dsp_ref = skill_dir / "references" / "dsp_and_effects.md"
    tracks_ref = skill_dir / "references" / "tracks_cli_visualizers.md"
    skill_zip = root / "skills" / "music-gen-studio.zip"

    for p in (agents_md, skill_md, dsp_ref, tracks_ref, skill_zip):
        assert p.exists(), f"Missing governance/skill artifact: {p}"

    # Verify SKILL.md YAML frontmatter
    skill_text = skill_md.read_text(encoding="utf-8")
    assert skill_text.startswith("---\n")
    assert "name: music-gen-studio" in skill_text
    assert "description:" in skill_text

    # Every public function in synth.py & audio_io.py must appear in dsp_and_effects.md
    dsp_text = dsp_ref.read_text(encoding="utf-8")
    for mod_file in ("synth.py", "audio_io.py"):
        tree = ast.parse((root / mod_file).read_text(encoding="utf-8"))
        for node in tree.body:
            if isinstance(node, ast.FunctionDef) and not node.name.startswith("_"):
                assert f"`{node.name}(" in dsp_text, (
                    f"{mod_file}:{node.name} missing from {dsp_ref}"
                )

    # Every registered track & CLI flag in main.py must appear in tracks_cli_visualizers.md
    tracks_text = tracks_ref.read_text(encoding="utf-8")
    for track_name in available_tracks():
        assert f"`{track_name}`" in tracks_text, f"Track {track_name} missing from {tracks_ref}"
    for flag in ("--track", "--render", "--stems", "--play", "--visualize", "--export-video", "--convert-wavs"):
        assert f"`{flag}`" in tracks_text, f"CLI flag {flag} missing from {tracks_ref}"

    # Verify zip archive is valid and matches files on disk byte-for-byte
    with zipfile.ZipFile(skill_zip, "r") as zf:
        assert zf.testzip() is None
        names = sorted(zf.namelist())
        expected = [
            "music-gen-studio/SKILL.md",
            "music-gen-studio/references/dsp_and_effects.md",
            "music-gen-studio/references/tracks_cli_visualizers.md",
        ]
        assert names == expected
        for arc_name in expected:
            disk_bytes = (root / "skills" / arc_name).read_bytes()
            assert zf.read(arc_name) == disk_bytes


def test_split_licensing_and_spdx_headers():
    root = config.PROJECT_ROOT
    gpl_license = root / "LICENSE"
    music_license = root / "tracks" / "LICENSE"
    music_notice = root / "LICENSE-MUSIC.md"

    assert gpl_license.exists() and "GNU GENERAL PUBLIC LICENSE" in gpl_license.read_text(encoding="utf-8")
    assert "Version 3" in gpl_license.read_text(encoding="utf-8")
    assert music_license.exists() and "CC BY-SA 4.0" in music_license.read_text(encoding="utf-8")
    assert "Music by Dustin Massop" in music_license.read_text(encoding="utf-8")
    assert music_notice.exists() and "tracks/LICENSE" in music_notice.read_text(encoding="utf-8")

    gpl_engine_files = {
        "audio_io.py",
        "config.py",
        "groovebox.py",
        "main.py",
        "player.py",
        "synth.py",
        "visualizer_bird_bath.py",
        "visualizer_boreal_night_watch.py",
        "visualizer_canopy_glitch.py",
        "visualizer_smelting_atrium.py",
        "visualizer_default.py",
        "visualizer_evening_bike_ride.py",
        "visualizer_forest_sprint.py",
        "visualizer_keygen_horizon.py",
        "visualizer_meridian_odyssey.py",
        "visualizer_obsidian_dune.py",
        "visualizer_pacific_meadow.py",
        "visualizer_skeleton.py",
        "visualizer_thunder_surge.py",
        "visualizer_voronoi_prism.py",
        "tests/test_timing.py",
        "tools/export_meridian_wallpapers.py",
        "tracks/__init__.py",
    }

    for py_path in sorted(root.rglob("*.py")):
        rel = py_path.relative_to(root).as_posix()
        top_lines = py_path.read_text(encoding="utf-8").splitlines()[:3]
        if rel in gpl_engine_files:
            assert "# SPDX-License-Identifier: GPL-3.0-or-later" in top_lines, (
                f"Expected GPL-3.0-or-later SPDX header in {rel}"
            )
        elif rel.startswith("tracks/") or rel in (
            "visualizer_cold_dominion.py",
            "visualizer_skeleton_extended.py",
            "visualizer_when_the_ssh_drops.py",
        ):
            assert "# SPDX-License-Identifier: CC-BY-SA-4.0" in top_lines, (
                f"Expected CC-BY-SA-4.0 SPDX header in {rel}"
            )


def test_studio_deck_layout_and_resize():
    # Default 1440x860, minimum floor 1024x640, below-floor clamp, and large 1920x1080
    for req_w, req_h, exp_w, exp_h in (
        (1440, 860, 1440, 860),
        (1024, 640, 1024, 640),
        (720, 400, player.MIN_WIDTH, player.MIN_HEIGHT),
        (1920, 1080, 1920, 1080),
    ):
        lay = player.compute_layout(req_w, req_h)
        assert lay.window.size == (exp_w, exp_h)
        # Non-overlapping 4-band vertical stacking
        assert lay.header.bottom < lay.middle.top
        assert lay.middle.bottom < lay.analyzer_strip.top
        assert lay.analyzer_strip.bottom < lay.footer_band.top
        assert lay.footer_band.bottom <= lay.window.bottom
        # Matrix and DAW roll share exact horizontal split and vertical lane alignment
        assert lay.layer_matrix.right < lay.arrangement_roll.left
        assert lay.matrix_lanes.y == lay.roll_lanes.y
        assert lay.matrix_lanes.height == lay.roll_lanes.height
        # Analyzer sub-panels sit strictly inside analyzer_strip without overlapping
        assert lay.spectrum.right < lay.oscilloscope.left
        assert lay.oscilloscope.right < lay.goniometer.left
        assert lay.goniometer.right < lay.master_meters.left
        assert lay.master_meters.right <= lay.analyzer_strip.right + 1
        # 7-layer row geometry fits cleanly inside matrix_lanes
        top_y, step, row_h = lay.layer_row_geometry(7)
        assert top_y == lay.matrix_lanes.y
        assert row_h >= 14 and step >= row_h
        assert top_y + 6 * step + row_h <= lay.matrix_lanes.bottom + 8


def test_studio_deck_dsp_analyzers():
    sr = config.SAMPLE_RATE
    n = sr  # 1 second
    t = np.arange(n, dtype=np.float32) / float(sr)

    # 1 kHz mono sine at ~-1 dBFS
    sine_1k = (np.sin(2.0 * np.pi * 1000.0 * t) * 0.9 * 32767.0).astype(np.int16)
    stereo_1k = np.column_stack((sine_1k, sine_1k))

    # 80 Hz mono sub sine
    sine_80 = (np.sin(2.0 * np.pi * 80.0 * t) * 0.9 * 32767.0).astype(np.int16)
    stereo_80 = np.column_stack((sine_80, sine_80))

    # Inverted stereo (L = -R)
    stereo_inv = np.column_stack((sine_1k, -sine_1k))
    silence = np.zeros((n, 2), dtype=np.int16)

    # 48-band log FFT
    bands_1k, freqs = player.compute_fft_bands(stereo_1k, n // 2, sample_rate=sr)
    bands_80, _ = player.compute_fft_bands(stereo_80, n // 2, sample_rate=sr)
    bands_sil, _ = player.compute_fft_bands(silence, n // 2, sample_rate=sr)
    assert bands_1k.shape == (player.FFT_BANDS,)
    assert freqs.shape == (player.FFT_BANDS,)
    assert np.all(np.diff(freqs) > 0.0)
    assert np.all((bands_1k >= 0.0) & (bands_1k <= 1.0))
    assert 700.0 <= float(freqs[int(np.argmax(bands_1k))]) <= 1400.0
    assert float(freqs[int(np.argmax(bands_80))]) <= 120.0
    assert float(np.max(bands_sil)) == 0.0

    # Zero-crossing oscilloscope
    osc = player.compute_oscilloscope(stereo_80, n // 2, sample_rate=sr, window_ms=25.0, n_points=180)
    assert osc.shape == (180,)
    assert np.all((osc >= -1.0) & (osc <= 1.0))
    assert float(np.max(np.abs(osc))) > 0.7
    assert osc[0] <= 0.15 and osc[3] > osc[0]

    # Stereo goniometer & phase correlation
    pts_mono, corr_mono = player.compute_stereo_analysis(stereo_1k, n // 2, n_samples=512)
    pts_inv, corr_inv = player.compute_stereo_analysis(stereo_inv, n // 2, n_samples=512)
    assert pts_mono.shape == (512, 2)
    assert corr_mono > 0.99
    assert float(np.max(np.abs(pts_mono[:, 0]))) < 1e-4  # zero side energy for mono
    assert corr_inv < -0.99
    assert float(np.max(np.abs(pts_inv[:, 1]))) < 1e-4  # zero mid energy for L=-R

    # Calibrated dBFS meters
    rms_l, rms_r, peak_l, peak_r = player.compute_master_dbfs(stereo_1k, n // 2, sample_rate=sr)
    assert -1.5 <= peak_l <= -0.5 and -1.5 <= peak_r <= -0.5
    assert -4.5 <= rms_l <= -3.0 and -4.5 <= rms_r <= -3.0
    s_rl, s_rr, s_pl, s_pr = player.compute_master_dbfs(silence, n // 2, sample_rate=sr)
    assert s_rl == -60.0 and s_rr == -60.0 and s_pl == -60.0 and s_pr == -60.0


def test_studio_deck_waveform_buckets_and_stem_envelopes():
    sr = config.SAMPLE_RATE
    n = sr  # 1 second
    t = np.arange(n, dtype=np.float32) / float(sr)

    # First half quiet, second half loud
    sig = np.sin(2.0 * np.pi * 220.0 * t)
    env = np.where(t < 0.5, 0.15, 0.85)
    pcm = (sig * env * 32767.0).astype(np.int16)
    stereo = np.column_stack((pcm, pcm))

    p_pos, p_neg, rms = player.compute_waveform_buckets(stereo, n_buckets=400)
    assert p_pos.shape == (400,) and p_neg.shape == (400,) and rms.shape == (400,)
    assert np.all(p_pos >= -1e-6) and np.all(p_neg <= 1e-6)
    assert np.all(rms >= 0.0)
    assert float(np.mean(rms[220:])) > 4.0 * float(np.mean(rms[:180]))

    # 60 Hz stem RMS envelopes
    quiet_pcm = (sig * 0.05 * 32767.0).astype(np.int16)
    loud_pcm = (sig * 0.70 * 32767.0).astype(np.int16)
    stems = {
        "drums": np.column_stack((loud_pcm, loud_pcm)),
        "pad": np.column_stack((quiet_pcm, quiet_pcm)),
        "silent": np.zeros((n, 2), dtype=np.int16),
    }
    envs = player.compute_stem_envelopes(stems, sample_rate=sr, rate_hz=60.0)
    assert set(envs.keys()) == {"drums", "pad", "silent"}
    for arr in envs.values():
        assert arr.shape == (60,)
        assert np.all((arr >= 0.0) & (arr <= 1.0))
    assert float(np.mean(envs["drums"])) > float(np.mean(envs["pad"])) > 0.05
    assert float(np.max(envs["silent"])) == 0.0


def test_studio_deck_stem_mixer_loop_and_headless_render(monkeypatch):
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    monkeypatch.setenv("SDL_AUDIODRIVER", "dummy")
    import pygame  # noqa: E402

    sr = config.SAMPLE_RATE
    n = sr // 2
    t = np.arange(n, dtype=np.float32) / float(sr)
    stem_a = np.column_stack(
        ((np.sin(2.0 * np.pi * 110.0 * t) * 8000).astype(np.int16),) * 2
    )
    stem_b = np.column_stack(
        ((np.sin(2.0 * np.pi * 440.0 * t) * 8000).astype(np.int16),) * 2
    )
    master = (stem_a.astype(np.int32) + stem_b.astype(np.int32)).astype(np.int16)

    pygame.mixer.pre_init(sr, -16, 2, 1024)
    pygame.init()
    try:
        deck = player.Deck(
            pygame,
            master,
            sample_rate=sr,
            frame_starts=[0, n // 2],
            stems={"bass": stem_a, "lead": stem_b},
        )
        assert deck.has_stems
        assert np.array_equal(deck.active_audio, master)

        # Mute bass -> only lead remains
        assert deck.toggle_mute("bass")
        assert not deck.is_layer_audible("bass") and deck.is_layer_audible("lead")
        assert np.array_equal(deck.active_audio, stem_b)

        # Solo bass -> unmutes bass and isolates it
        assert deck.toggle_solo("bass")
        assert deck.is_layer_audible("bass") and not deck.is_layer_audible("lead")
        assert np.array_equal(deck.active_audio, stem_a)

        # Clear returns to original master buffer
        deck.clear_stem_mix()
        assert np.array_equal(deck.active_audio, master)

        # Section loop & backwards-compatible helpers
        deck.set_loop_range(1000, 8000, enabled=True)
        assert deck.loop_enabled and deck.loop_start == 1000 and deck.loop_end == 8000
        deck.seek_bar(2)
        assert deck.current_frame_index() == 1
        lvl_l, lvl_r = deck.levels()
        assert 0.0 <= lvl_l <= 1.0 and 0.0 <= lvl_r <= 1.0
        deck.clear_loop()
        assert not deck.loop_enabled
    finally:
        pygame.quit()

    # Full headless StudioDeckApp render + VIDEORESIZE smoke test on rendered track(s)
    rendered = player.list_rendered_tracks()
    assert rendered, "Expected at least one rendered track in output/"
    test_tracks = [t_name for t_name in ("bird_bath", "baile_phonk") if t_name in rendered]
    if not test_tracks:
        test_tracks = [rendered[0]]

    for trk in test_tracks:
        app = player.StudioDeckApp(pygame, trk)
        try:
            app.render_frame()
            # Trigger VIDEORESIZE and confirm layout & cached timeline surface update
            resize_ev = pygame.event.Event(pygame.VIDEORESIZE, {"w": 1280, "h": 760})
            app._handle_event(resize_ev)
            assert app.layout.window.size == (1280, 760)
            assert app._timeline_surface.get_size() == app.layout.timeline.size
            app._toggle_section_loop()
            assert app.deck.loop_enabled
            app.render_frame()
        finally:
            pygame.quit()


def test_default_visualizer_fallback_and_headless_render(monkeypatch):
    # 1) Dedicated visualizers stay mapped; all other tracks resolve to visualizer_default
    assert cli_main.resolve_visualizer_module("sunset_remastered") == "visualizer_sunset_remastered"
    assert cli_main.resolve_visualizer_module("bird_bath") == "visualizer_bird_bath"
    assert cli_main.resolve_visualizer_module("evening_bike_ride") == "visualizer_evening_bike_ride"
    assert cli_main.resolve_visualizer_module("skeleton") == "visualizer_skeleton"
    assert (
        cli_main.resolve_visualizer_module("skeleton_extended")
        == "visualizer_skeleton_extended"
    )
    assert cli_main.resolve_visualizer_module("when_the_ssh_drops") == "visualizer_when_the_ssh_drops"
    assert (
        cli_main.resolve_visualizer_module("when_the_ssh_drops_vocal")
        == "visualizer_when_the_ssh_drops"
    )
    for fallback_track in (
        "sunset",
        "sunlit_cruise",
        "baile_phonk",
        "baile_phonk_slow",
        "baile_phonk_extended",
        "crimson_horizon",
        "submerged_signal",
        "abyssal_pulse",
        "future_unregistered_track",
    ):
        assert cli_main.resolve_visualizer_module(fallback_track) == "visualizer_default"
    assert cli_main._load_visualizer("baile_phonk") is default_vis

    # 2) Title choreography: large centered intro -> small corner middle -> large centered outro
    ix, iy, i_sc, i_a, i_sub = default_vis.compute_title_choreography(2.5, 90.0, 960, 720)
    mx, my, m_sc, m_a, m_sub = default_vis.compute_title_choreography(45.0, 90.0, 960, 720)
    ox, oy, o_sc, o_a, o_sub = default_vis.compute_title_choreography(87.5, 90.0, 960, 720)
    assert i_sc > 0.95 and abs(ix - 480.0) < 5.0 and abs(iy - 360.0) < 5.0
    assert m_sc < 0.42 and mx < 120.0 and my > 620.0 and m_sub < 0.05
    assert o_sc > 0.95 and abs(ox - 480.0) < 5.0 and abs(oy - 360.0) < 5.0
    assert i_a > 0.8 and o_a > 0.8 and i_sub > 0.5 and o_sub > 0.5 and m_a > 0.2

    # 3) Multi-band extraction & headless HarmonicOrbsRenderer frame render under dummy SDL
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    monkeypatch.setenv("SDL_AUDIODRIVER", "dummy")
    import pygame  # noqa: E402

    sr = config.SAMPLE_RATE
    dur_s = 2.0
    n = int(sr * dur_s)
    t = np.arange(n, dtype=np.float32) / float(sr)
    sig_l = 0.5 * np.sin(2.0 * np.pi * 65.0 * t) + 0.25 * np.sin(2.0 * np.pi * 920.0 * t)
    sig_r = 0.5 * np.sin(2.0 * np.pi * 65.0 * t) + 0.25 * np.sin(2.0 * np.pi * 1380.0 * t + 0.8)
    stereo = np.column_stack(((sig_l * 24000).astype(np.int16), (sig_r * 24000).astype(np.int16)))
    mono = stereo.mean(axis=1, dtype=np.float32) / 32768.0
    amap = {
        "track_name": "crimson_horizon",
        "title": "Crimson Horizon (128 BPM Big Beat Electronic)",
        "bpm": 128,
        "root_note": "F",
        "scale": "f_minor_dorian",
        "sections": [
            {"name": "Intro", "start_sec": 0.0, "end_sec": 1.0},
            {"name": "Drop", "start_sec": 1.0, "end_sec": 2.0},
        ],
    }

    env = default_vis.extract_audio_envelopes(stereo, mono, sr, amap, fps=30)
    assert env.total_frames == 60
    assert env.title_display == "Crimson Horizon"
    assert "128 BPM" in env.subtitle_display
    for band in (
        env.sub_bass,
        env.low_mid,
        env.presence,
        env.air,
        env.stereo_width,
        env.onset,
        env.bass_onset,
    ):
        assert band.shape == (60,)
        assert np.isfinite(band).all()
        assert float(np.min(band)) >= 0.0 and float(np.max(band)) <= 1.0 + 1e-6

    pygame.init()
    try:
        renderer = default_vis.HarmonicOrbsRenderer(pygame, env, width=960, height=720)
        # 4) Physics invariants: strict max_speed cap & framed viewport bounds across all frames
        speeds = np.hypot(renderer.physics.velocities[:, :, 0], renderer.physics.velocities[:, :, 1])
        assert float(np.max(speeds)) <= renderer.physics.max_speed + 1e-3
        for f_i in range(env.total_frames):
            for o_i in range(default_vis.NUM_ORBS):
                ox, oy = float(renderer.physics.positions[f_i, o_i, 0]), float(renderer.physics.positions[f_i, o_i, 1])
                rad = float(renderer.physics.radii[f_i, o_i])
                assert rad <= ox <= 960.0 - rad
                assert rad <= oy <= 720.0 - rad

        for frame_i in (0, 20, 45):
            surf = renderer.render_frame(frame_i)
            assert surf.get_size() == (960, 720)
            px_arr = pygame.surfarray.array3d(surf)
            assert float(np.std(px_arr)) > 5.0
    finally:
        pygame.quit()

    # 5) Direct elastic circle-to-circle collision separation, momentum conservation & speed cap
    a = default_vis.OrbBody(x=200.0, y=200.0, vx=180.0, vy=0.0, radius=24.0, mass=2.0)
    b = default_vis.OrbBody(x=230.0, y=200.0, vx=-120.0, vy=0.0, radius=24.0, mass=1.0)
    p_before = a.mass * a.vx + b.mass * b.vx
    n_hits = default_vis.resolve_orb_collisions([a, b], restitution=0.78, max_speed=240.0, clearance=1.5)
    assert n_hits == 1
    assert math.hypot(b.x - a.x, b.y - a.y) >= a.radius + b.radius + 1.5 - 1e-4
    assert a.vx < 180.0 and b.vx > 0.0
    assert math.isclose(a.mass * a.vx + b.mass * b.vx, p_before, rel_tol=1e-3)
    assert a.collision_glow > 0.3 and b.collision_glow > 0.3
    assert math.hypot(a.vx, a.vy) <= 240.0 + 1e-5 and math.hypot(b.vx, b.vy) <= 240.0 + 1e-5


def test_batch2_groovebox_dsp_and_submerged_signal(monkeypatch):
    sr = config.SAMPLE_RATE

    # 1) Choke Groups (`render_choke_group`): clean truncation w/ 3-6 ms anti-click ramp
    t_long = np.arange(sr // 2, dtype=np.float32) / float(sr)
    long_voice = (0.7 * np.sin(2.0 * np.pi * 440.0 * t_long)).astype(np.float32)
    short_choker = np.zeros(64, dtype=np.float32)
    choke_at = 4000
    choked = groovebox.render_choke_group(
        [(0, long_voice, 1.0), (choke_at, short_choker, 1.0)],
        total_samples=sr // 2,
        choke_fade_ms=4.5,
        sample_rate=sr,
    )
    assert choked.shape == (sr // 2, 2) and choked.dtype == np.float32 and np.isfinite(choked).all()
    fade_n = int(round(0.0045 * sr))
    # Signal rings strongly before choke_at, ramps down smoothly, and is strictly 0.0 after fade
    assert float(np.sqrt(np.mean(choked[1000:3500] ** 2))) > 0.30
    assert float(np.max(np.abs(choked[choke_at + fade_n + 4 :]))) == 0.0
    # Smooth anti-click boundary at choke_at (no discontinuous hard step)
    max_step = float(np.max(np.abs(np.diff(choked[choke_at - 8 : choke_at + fade_n + 8, 0]))))
    assert max_step < 0.08

    # 2) Velocity-Layered & Round-Robin Kits (`VelocityRoundRobinVoice`)
    base_hat = sub_patterns.synth_dnb_hat(duration=0.06, is_open=False, seed=9001)
    rr_voice = groovebox.VelocityRoundRobinVoice(
        base_hat,
        layers=4,
        pitch_cents=10.0,
        lpf_min_hz=2600.0,
        lpf_max_hz=16000.0,
        transient_snap=0.30,
        seed=9010,
    )
    h1 = rr_voice.hit(velocity=0.85)
    h2 = rr_voice.hit(velocity=0.85)
    assert h1.dtype == np.float32 and h2.dtype == np.float32
    # Repeated hits must differ (eliminating robotic machine-gun cloning)
    min_len = min(h1.shape[0], h2.shape[0])
    assert float(np.max(np.abs(h1[:min_len] - h2[:min_len]))) > 0.01
    # Deterministic replay after reset()
    rr_voice.reset()
    h1_replay = rr_voice.hit(velocity=0.85)
    assert np.array_equal(h1, h1_replay)
    # Soft hits are darker (lower high-frequency energy ratio) than hard hits
    rr_voice.reset()
    soft_hit = rr_voice.hit(velocity=0.22)
    rr_voice.reset()
    hard_hit = rr_voice.hit(velocity=1.00)
    f_s = np.fft.rfftfreq(soft_hit.size, d=1.0 / sr)
    f_h = np.fft.rfftfreq(hard_hit.size, d=1.0 / sr)
    sp_s = np.abs(np.fft.rfft(soft_hit)) ** 2
    sp_h = np.abs(np.fft.rfft(hard_hit)) ** 2
    hi_ratio_soft = float(np.sum(sp_s[f_s > 6000.0])) / max(1e-9, float(np.sum(sp_s)))
    hi_ratio_hard = float(np.sum(sp_h[f_h > 6000.0])) / max(1e-9, float(np.sum(sp_h)))
    assert hi_ratio_hard > hi_ratio_soft * 1.4

    # 3) Transient Shaper & Parallel Drum Glue (`synth.transient_shaper`, `synth.parallel_drum_glue`)
    t_hit = np.arange(int(0.25 * sr), dtype=np.float64) / float(sr)
    rng = np.random.default_rng(77)
    raw_snare = (
        0.75 * np.sin(2.0 * np.pi * 200.0 * t_hit) * np.exp(-t_hit / 0.065)
        + 0.25 * rng.standard_normal(t_hit.size) * np.exp(-t_hit / 0.090)
    ).astype(np.float32)
    drum_sig = synth.to_stereo(raw_snare)
    in_peak = float(np.max(np.abs(drum_sig)))
    shaped = synth.transient_shaper(drum_sig, attack_boost=0.45, sustain_cut=0.40)
    assert shaped.shape == drum_sig.shape and shaped.dtype == np.float32 and np.isfinite(shaped).all()
    # Attack-to-tail energy ratio increases & peak clipping is NOT raised
    atk_n = int(0.015 * sr)
    tail_s = int(0.055 * sr)
    ratio_in = float(np.sqrt(np.mean(drum_sig[:atk_n] ** 2))) / max(
        1e-6, float(np.sqrt(np.mean(drum_sig[tail_s:] ** 2)))
    )
    ratio_out = float(np.sqrt(np.mean(shaped[:atk_n] ** 2))) / max(
        1e-6, float(np.sqrt(np.mean(shaped[tail_s:] ** 2)))
    )
    assert ratio_out > ratio_in * 1.15
    assert float(np.max(np.abs(shaped))) <= in_peak + 1e-4

    # Verify NumPy fallback (scipy_signal=None) works cleanly for transient_shaper & parallel_drum_glue
    monkeypatch.setattr(synth, "scipy_signal", None)
    shaped_np = synth.transient_shaper(drum_sig, attack_boost=0.35, sustain_cut=0.25)
    glued_np = synth.parallel_drum_glue(drum_sig, threshold_db=-18.0, ratio=4.5, wet=0.32)
    monkeypatch.undo()
    assert shaped_np.shape == drum_sig.shape and np.isfinite(shaped_np).all()
    assert glued_np.shape == drum_sig.shape and np.isfinite(glued_np).all()

    dry_same = synth.parallel_drum_glue(drum_sig, wet=0.0)
    assert np.array_equal(dry_same, drum_sig)
    glued = synth.parallel_drum_glue(drum_sig, threshold_db=-18.0, ratio=4.5, wet=0.35)
    assert glued.shape == drum_sig.shape and glued.dtype == np.float32 and np.isfinite(glued).all()
    assert float(np.sqrt(np.mean(glued ** 2))) > float(np.sqrt(np.mean(drum_sig ** 2))) * 1.05
    assert float(np.max(np.abs(glued))) <= 0.99

    # 4) Euclidean Rhythm Generator (`euclidean_pattern`)
    assert groovebox.euclidean_pattern(3, 8) == [0, 3, 6]
    assert groovebox.euclidean_pattern(5, 16) == [0, 3, 6, 9, 12]
    assert groovebox.euclidean_pattern(7, 16) == [0, 3, 5, 7, 10, 12, 14]
    assert groovebox.euclidean_pattern(3, 8, rotation=1) == [1, 4, 7]
    euc_events = groovebox.euclidean_pattern(5, 16, note_or_fn=base_hat, velocity=0.7)
    assert len(euc_events) == 5 and all(isinstance(e, groovebox.StepEvent) for e in euc_events)

    # 5) Conditional Triggers & Pattern Mutation Engine (`eval_step_condition`, `PatternMutator`)
    assert groovebox.eval_step_condition("1:2", 0) is True
    assert groovebox.eval_step_condition("1:2", 1) is False
    assert groovebox.eval_step_condition("2:2", 1) is True
    assert groovebox.eval_step_condition("4:4", 3) is True
    assert groovebox.eval_step_condition("4:4", 2) is False
    assert groovebox.eval_step_condition("fill", 3, is_fill=True) is True
    assert groovebox.eval_step_condition("not_fill", 3, is_fill=True) is False

    mut = groovebox.PatternMutator(steps_per_bar=16, harmony=sub_cfg.HARMONY_TRACK, seed=4040)
    riff_2bar = [
        groovebox.StepEvent(0, 50, velocity=1.0),
        groovebox.StepEvent(4, 53, velocity=0.9),
        groovebox.StepEvent(10, 57, velocity=0.95),
        groovebox.StepEvent(16 + 0, 50, velocity=1.0),
        groovebox.StepEvent(16 + 12, 55, velocity=0.9, condition="not_fill"),
        groovebox.StepEvent(16 + 14, 57, velocity=1.0, condition="fill"),
    ]
    inv = mut.invert_tail(riff_2bar, tail_steps=6, bar_number=4)
    scat = mut.octave_scatter(riff_2bar, prob=1.0, shifts=(12,), bar_number=4)
    sync = mut.syncopate_shift(riff_2bar, shift_steps=-1, min_step=2)
    assert len(inv) == len(riff_2bar)
    assert all(e.note_or_fn >= 62 for e in scat)
    assert any(e.step == 3 for e in sync)  # step 4 shifted to 3
    evolved = mut.evolve_pattern(
        riff_2bar, total_bars=4, fill_every=4, mutations=("syncopate_shift", "invert_tail")
    )
    assert len(evolved) >= 10
    # Bar 2 (index 1, non-fill) vs Bar 4 (index 3, fill) evolve differently (steps & pitches)
    bar1_pairs = [(e.step, e.note_or_fn) for e in evolved if 0 <= e.step < 16]
    bar3_pairs = [(e.step - 32, e.note_or_fn) for e in evolved if 32 <= e.step < 48]
    bar2_pairs = [(e.step - 16, e.note_or_fn) for e in evolved if 16 <= e.step < 32]
    bar4_pairs = [(e.step - 48, e.note_or_fn) for e in evolved if 48 <= e.step < 64]
    assert bar1_pairs != bar3_pairs
    assert bar2_pairs != bar4_pairs

    # 6) Submerged Signal (174 BPM Liquid-Tech DnB): exact timing, harmony, clips & map
    assert sub_cfg.BPM == 174
    assert sub_cfg.TOTAL_BARS == 174
    assert sub_cfg.SAMPLES_PER_BEAT == 15206
    assert sub_cfg.SAMPLES_PER_BAR == 60824
    assert sub_cfg.TOTAL_SAMPLES == 60824 * 174
    assert 239.95 <= sub_cfg.TOTAL_DURATION_SECONDS <= 240.05

    # Harmony progression: Dm9 -> Bbmaj7 -> Gm9 -> Am7 (2 bars per chord)
    assert sub_cfg.HARMONY_TRACK.chord_at(1).name == "Dm9"
    assert sub_cfg.HARMONY_TRACK.chord_at(3).name == "Bbmaj7"
    assert sub_cfg.HARMONY_TRACK.chord_at(5).name == "Gm9"
    assert sub_cfg.HARMONY_TRACK.chord_at(7).name == "Am7"

    # Distinct player.py TRACK_COLORS for all 7 layers
    sub_colors = [player.TRACK_COLORS[name] for name in sub_cfg.TRACK_NAMES]
    assert len(set(sub_colors)) == 7

    for clip, bars in (
        (sub_patterns.drums_intro_hats_loop(4), 4),
        (sub_patterns.drums_dnb_twostep_loop(4, neuro=False), 4),
        (sub_patterns.drums_dnb_twostep_loop(4, neuro=True), 4),
        (sub_patterns.drums_tension_roll_8bars(), 8),
        (sub_patterns.perc_breaks_loop(4, mode="drop1"), 4),
        (sub_patterns.perc_breaks_loop(4, mode="breakdown"), 4),
        (sub_patterns.perc_breaks_loop(4, mode="drop2"), 4),
        (sub_patterns.sub_bass_loop(4, style="rolling"), 4),
        (sub_patterns.sub_bass_fakeout_swell_2bars(), 2),
        (sub_patterns.neuro_bass_loop(4, mutated=False), 4),
        (sub_patterns.neuro_bass_loop(4, mutated=True, start_bar_global=113), 4),
        (sub_patterns.atmo_pads_loop(4, lush=True), 4),
        (sub_patterns.dub_stabs_loop(4, start_bar_global=1), 4),
        (sub_patterns.dub_stabs_fakeout_2bars(), 2),
        (sub_patterns.liquid_arp_loop(4, start_bar_global=81, airy=True), 4),
    ):
        assert clip.dtype == np.float32
        assert clip.shape == (sub_cfg.SAMPLES_PER_BAR * bars, 2)
        assert np.isfinite(clip).all()
        assert float(np.max(np.abs(clip))) > 0.02

    # Sub-bass must be strictly mono (< 105 Hz)
    sub_clip = sub_patterns.sub_bass_loop(4)
    assert np.allclose(sub_clip[:, 0], sub_clip[:, 1], atol=1e-6)

    smap = sub_song.build_arrangement_map()
    assert smap["track_name"] == "submerged_signal"
    assert smap["audio_file"] == "master.ogg"
    assert smap["bpm"] == 174
    assert smap["total_bars"] == 174
    assert smap["duration_formatted"] == "04:00"
    assert len(smap["bars"]) == 174
    assert len(smap["sections"]) == 6
    assert len(smap["lock_states"]) >= 6
    assert len(smap["perform_fx"]) >= 5
    assert set(sub_song.ARRANGEMENT_GRID) == set(sub_cfg.TRACK_NAMES)
    # Bars 31-32 fakeout cutout: isolated dub_stabs + sub_bass swell, no neuro_bass/perc_breaks
    for b_num in (31, 32):
        tr = smap["bars"][b_num - 1]["tracks"]
        assert tr["dub_stabs"]["clip"] == "dub_fakeout"
        assert tr["sub_bass"]["clip"] == "sub_fakeout_swell"
        assert tr["neuro_bass"]["active"] is False
        assert tr["perc_breaks"]["active"] is False
    # Bars 81-112 Submerged Breakdown: drums_dnb, sub_bass, neuro_bass stripped
    for b_num in (81, 96, 112):
        tr = smap["bars"][b_num - 1]["tracks"]
        assert tr["drums_dnb"]["active"] is False
        assert tr["sub_bass"]["active"] is False
        assert tr["neuro_bass"]["active"] is False
        assert tr["atmo_pads"]["active"] is True
        assert tr["liquid_arp"]["active"] is True





def test_sunset_remastered_timing_dual_bass_harmony_and_map():
    # 1) Exact 130 BPM / 160-bar timing matching original sunset identically
    assert sunset_rem_cfg.TRACK_ID == "sunset_remastered"
    assert sunset_rem_cfg.BPM == 130
    assert sunset_rem_cfg.TOTAL_BARS == 160
    assert sunset_rem_cfg.ROOT_NOTE == "F"
    assert sunset_rem_cfg.SCALE == "natural_minor"
    assert sunset_rem_cfg.SAMPLES_PER_BEAT == sunset_cfg.SAMPLES_PER_BEAT == 20353
    assert sunset_rem_cfg.SAMPLES_PER_BAR == sunset_cfg.SAMPLES_PER_BAR == 81412
    assert sunset_rem_cfg.TOTAL_SAMPLES == sunset_cfg.TOTAL_SAMPLES == 81412 * 160
    assert math.isclose(
        sunset_rem_cfg.TOTAL_DURATION_SECONDS,
        sunset_cfg.TOTAL_DURATION_SECONDS,
        abs_tol=1e-9,
    )

    # 2) All 6 live-looper layers registered with mutually distinct player.py colors
    assert sunset_rem_cfg.TRACK_NAMES == (
        "kick_snare",
        "perc_hats",
        "sub_bass",
        "mid_bass",
        "cowbell_lead",
        "counter_atmo",
    )
    rem_colors = [player.TRACK_COLORS[name] for name in sunset_rem_cfg.TRACK_NAMES]
    assert len(set(rem_colors)) == 6

    # 3) HarmonyTrack locks every 4-bar cycle to Fm9 -> Dbmaj7 -> Bbm7 -> Eb/C
    assert sunset_rem_cfg.HARMONY_TRACK.chord_at(1).name == "Fm9"
    assert sunset_rem_cfg.HARMONY_TRACK.chord_at(2).name == "Dbmaj7"
    assert sunset_rem_cfg.HARMONY_TRACK.chord_at(3).name == "Bbm7"
    assert sunset_rem_cfg.HARMONY_TRACK.chord_at(4).name == "Eb/C"
    assert sunset_rem_cfg.HARMONY_TRACK.chord_at(113).name == "Fm9"
    # Non-scale note (e.g., F#4=66) snaps cleanly into F minor harmony
    snapped = sunset_rem_cfg.HARMONY_TRACK.snap_to_harmony(66, bar=1, mode="chord_or_scale")
    assert (snapped % 12) in sunset_rem_cfg.HARMONY_TRACK.chord_at(1).scale_tones

    # 4) Exact original sunset cowbell melody + restrained 8th-bar final-2-note turnaround
    assert sunset_remastered_v1_cowbell.ROOT_NOTE == "F"
    assert len(sunset_remastered_v1_cowbell.COWBELL_HOOK_V1_MAIN) == 19
    assert len(sunset_rem_patterns.COWBELL_HOOK_MAIN) == 31
    assert len(sunset_rem_patterns.COWBELL_HOOK_HIGH) == 33

    for variant, expected_4bar_notes, start_bar in (
        ("main", 31, 33),
        ("high", 33, 81),
    ):
        ev_raw = sunset_rem_patterns.build_cowbell_step_events(
            bars=8, variant=variant, mutate=False, start_bar_global=start_bar
        )
        ev_mut = sunset_rem_patterns.build_cowbell_step_events(
            bars=8, variant=variant, mutate=True, start_bar_global=start_bar
        )
        # Exact same note count & step timing (zero extra hits, zero syncopate_shift)
        assert len(ev_raw) == len(ev_mut) == expected_4bar_notes * 2
        assert [e.step for e in ev_raw] == [e.step for e in ev_mut]

        # Bars 1-7 (steps 0..111) are 100% identical to original sunset cowbell melody
        assert [e for e in ev_raw if e.step < 112] == [e for e in ev_mut if e.step < 112]

        # Bar 8 (steps 112..127): earlier hits identical; ONLY the final 2 notes mutate
        b8_raw = [e for e in ev_raw if e.step >= 112]
        b8_mut = [e for e in ev_mut if e.step >= 112]
        assert b8_raw[:-2] == b8_mut[:-2]
        changed_tail = [i for i in range(len(b8_raw)) if b8_raw[i].note_or_fn != b8_mut[i].note_or_fn]
        assert len(changed_tail) in (1, 2)
        assert all(idx >= len(b8_raw) - 2 for idx in changed_tail)
        # Final turnaround hit lifts +12 st via PatternMutator
        assert b8_mut[-1].note_or_fn == b8_raw[-1].note_or_fn + 12

    # Intro (1-16) and Golden Hour Breakdown (65-80) stay strictly unmutated (cb_main)
    amap_cb = sunset_rem_song.build_arrangement_map()
    for unmut_bar in (1, 8, 16, 65, 72, 80, 145, 160):
        assert amap_cb["bars"][unmut_bar - 1]["tracks"]["cowbell_lead"]["clip"] == "cb_main"
    for mut_bar in (33, 64, 81, 112, 113, 144):
        assert amap_cb["bars"][mut_bar - 1]["tracks"]["cowbell_lead"]["clip"] in (
            "cb_drop_mut",
            "cb_high_mut",
        )

    # 5) All pattern generators return exact sample-accurate stereo float32 buffers
    for clip, bars in (
        (sunset_rem_patterns.kick_snare_intro(4), 4),
        (sunset_rem_patterns.kick_snare_groove(4), 4),
        (sunset_rem_patterns.kick_snare_agro_drop(8, climax=False), 8),
        (sunset_rem_patterns.kick_snare_agro_drop(8, climax=True), 8),
        (sunset_rem_patterns.perc_hats_intro(4), 4),
        (sunset_rem_patterns.perc_hats_groove(4, spotlight=False), 4),
        (sunset_rem_patterns.perc_hats_groove(4, spotlight=True), 4),
        (sunset_rem_patterns.perc_hats_drift_drop(8, climax=False), 8),
        (sunset_rem_patterns.perc_hats_drift_drop(8, climax=True), 8),
        (sunset_rem_patterns.sub_bass_loop(4, mode="groove"), 4),
        (sunset_rem_patterns.sub_bass_loop(4, mode="drop"), 4),
        (sunset_rem_patterns.mid_bass_groovy_loop(4), 4),
        (sunset_rem_patterns.cowbell_lead_loop(8, variant="main", mutate=True), 8),
        (sunset_rem_patterns.cowbell_lead_loop(8, variant="high", mutate=True), 8),
        (sunset_rem_patterns.counter_drop_interplay(8, start_bar_global=41, climax=False), 8),
        (sunset_rem_patterns.counter_drop_interplay(8, start_bar_global=113, climax=True), 8),
        (sunset_rem_patterns.counter_breakdown_lush(8, start_bar_global=65), 8),
        (sunset_rem_patterns.counter_switchup_accent(8, start_bar_global=89), 8),
    ):
        assert clip.dtype == np.float32
        assert clip.shape == (sunset_rem_cfg.SAMPLES_PER_BAR * bars, 2)
        assert np.isfinite(clip).all()
        assert float(np.max(np.abs(clip))) > 0.02

    # Time-stretched fills & turnaround exact sample lengths
    fill_1b = sunset_rem_patterns.make_tamborzao_turnaround_1beat()
    fill_1bar = sunset_rem_patterns.make_timestretch_fill_1bar()
    fill_2bar = sunset_rem_patterns.make_timestretch_fill_2bar()
    assert fill_1b.shape == (sunset_rem_cfg.SAMPLES_PER_BEAT, 2) and np.isfinite(fill_1b).all()
    assert fill_1bar.shape == (sunset_rem_cfg.SAMPLES_PER_BAR, 2) and np.isfinite(fill_1bar).all()
    assert fill_2bar.shape == (2 * sunset_rem_cfg.SAMPLES_PER_BAR, 2) and np.isfinite(fill_2bar).all()

    # 6) Strictly mono (< 115 Hz) sub_bass & 165-240 ms Reese mid_bass pre-impact cutouts
    sub_clip = sunset_rem_patterns.sub_bass_loop(4, mode="drop")
    assert np.allclose(sub_clip[:, 0], sub_clip[:, 1], atol=1e-6)
    spec_sub = np.abs(np.fft.rfft(sub_clip[:, 0])) ** 2
    freqs_sub = np.fft.rfftfreq(sub_clip.shape[0], d=1.0 / sunset_rem_cfg.SAMPLE_RATE)
    lo_sub = float(np.sum(spec_sub[freqs_sub <= 115.0]))
    hi_sub = float(np.sum(spec_sub[freqs_sub >= 260.0]))
    assert hi_sub < lo_sub * 0.01

    reese_span, cuts_abs = sunset_rem_patterns.render_reese_mid_bass_span(33, 40, climax=False)
    assert reese_span.shape == (8 * sunset_rem_cfg.SAMPLES_PER_BAR, 2)
    assert len(cuts_abs) >= 1
    span_off = sunset_rem_cfg.bar_to_sample(32)
    for c0, c1 in cuts_abs:
        dur_ms = (c1 - c0) * 1000.0 / float(sunset_rem_cfg.SAMPLE_RATE)
        assert 165.0 <= dur_ms <= 240.0
        r0 = (c0 - span_off) + int(0.015 * sunset_rem_cfg.SAMPLE_RATE)
        r1 = (c1 - span_off) - int(0.015 * sunset_rem_cfg.SAMPLE_RATE)
        assert float(np.max(np.abs(reese_span[r0:r1]))) < 1e-4

    # 7) Dual-band bass bus drive curve strictly in [1.30, 1.60], peaking at 1.60 in Climax
    drive_curve = sunset_rem_song.build_bass_drive_curve()
    assert drive_curve.shape == (sunset_rem_cfg.TOTAL_SAMPLES,)
    assert float(np.min(drive_curve)) >= 1.30 - 1e-5
    assert float(np.max(drive_curve)) <= 1.60 + 1e-5
    c_start = sunset_rem_cfg.bar_to_sample(112)
    c_end = sunset_rem_cfg.bar_to_sample(144)
    assert float(np.max(drive_curve[c_start:c_end])) >= 1.595

    clipped_bass = synth.bus_soft_clip(
        sub_clip,
        sunset_rem_patterns.mid_bass_groovy_loop(4),
        sub_gain=1.48,
        mid_gain=0.50,
        drive=1.55,
    )
    assert clipped_bass.shape == sub_clip.shape and np.isfinite(clipped_bass).all()

    # Master bus normalization cleanly inside [-0.8, -0.6] dBFS
    master_test, _ = sunset_rem_song.apply_master_bus(clipped_bass, target_dbfs=-0.7)
    peak_dbfs = 20.0 * math.log10(max(1e-9, float(np.max(np.abs(master_test)))))
    assert -0.8 <= peak_dbfs <= -0.6

    # 8) Arrangement map & Studio Deck telemetry (knob_automations, cutouts, turnarounds, sections)
    amap = sunset_rem_song.build_arrangement_map()
    assert amap["track_name"] == "sunset_remastered"
    assert amap["audio_file"] == "master.ogg"
    assert amap["bpm"] == 130
    assert amap["total_bars"] == 160
    assert amap["duration_formatted"] == "04:55"
    assert len(amap["bars"]) == 160
    assert len(amap["sections"]) == 7
    assert len(amap["lock_states"]) >= 6
    assert len(amap["knob_automations"]) >= 6
    assert len(amap["cutouts"]) >= 4
    assert len(amap["turnarounds"]) >= 8
    assert set(sunset_rem_song.ARRANGEMENT_GRID) == set(sunset_rem_cfg.TRACK_NAMES)

    for sec in amap["sections"]:
        assert sec["knob_focus"]
        assert sec["scene_morph"]
        assert len(sec["drive_range"]) == 2
        assert 1.30 <= sec["drive_range"][0] <= 1.60
        assert 1.30 <= sec["drive_range"][1] <= 1.60

    # Confirm player.py extracts all timeline events cleanly
    events = player.extract_timeline_events(amap)
    kinds = {ev.kind for ev in events}
    assert kinds == {"automation", "cutout", "turnaround"}


def test_batch3_groovebox_dsp_and_abyssal_pulse(monkeypatch):
    sr = config.SAMPLE_RATE
    spb = abyss_cfg.SAMPLES_PER_BAR  # 75600 samples/bar @ 140 BPM

    # 1) Tempo-Synced LFO (`sync_lfo`): shapes, ranges, rate switches & phase continuity
    sched = ((0.0, "1/4"), (1.0, "1/8T"), (2.0, "1/16"), (3.0, "1/2"))
    for shape in ("sine", "triangle", "saw_down", "sample_and_hold"):
        uni = groovebox.sync_lfo(4 * spb, spb, sched, shape=shape, bipolar=False, seed=505)
        bi = groovebox.sync_lfo(4 * spb, spb, sched, shape=shape, bipolar=True, seed=505)
        assert uni.shape == (4 * spb,) and uni.dtype == np.float32 and np.isfinite(uni).all()
        assert bi.shape == (4 * spb,) and bi.dtype == np.float32 and np.isfinite(bi).all()
        assert float(np.min(uni)) >= -1e-6 and float(np.max(uni)) <= 1.0 + 1e-6
        assert float(np.min(bi)) >= -1.0 - 1e-6 and float(np.max(bi)) <= 1.0 + 1e-6
    # Deterministic sample_and_hold replay
    sh1 = groovebox.sync_lfo(2 * spb, spb, "1/8", shape="sample_and_hold", seed=99)
    sh2 = groovebox.sync_lfo(2 * spb, spb, "1/8", shape="sample_and_hold", seed=99)
    assert np.array_equal(sh1, sh2)
    # Phase continuity across rate switch boundaries for sine & triangle (no discontinuity spike)
    sine_lfo = groovebox.sync_lfo(4 * spb, spb, sched, shape="sine", bipolar=True)
    tri_lfo = groovebox.sync_lfo(4 * spb, spb, sched, shape="triangle", bipolar=True)
    for boundary in (spb, 2 * spb, 3 * spb):
        assert abs(float(sine_lfo[boundary] - sine_lfo[boundary - 1])) < 0.01
        assert abs(float(tri_lfo[boundary] - tri_lfo[boundary - 1])) < 0.01
    # Exact cycle count: 1/8T = 12 cycles/bar -> 12 upward zero crossings in 1 bar of bipolar sine
    trip_lfo = groovebox.sync_lfo(spb, spb, "1/8T", shape="sine", bipolar=True)
    up_crossings = int(np.sum((trip_lfo[:-1] <= 0.0) & (trip_lfo[1:] > 0.0)))
    assert up_crossings == 12

    # 2) MPC Note Repeat Rate-Ramp Engine (`render_note_repeat`)
    snare_dry = abyss_patterns.synth_dubstep_snare(cavernous=False, seed=9209)
    ramp = groovebox.render_note_repeat(
        snare_dry,
        samples_per_bar=spb,
        rate_stages=((4.0, "1/4"), (4.0, "1/8"), (4.0, "1/8T"), (2.0, "1/16"), (2.0, "1/32")),
        velocity_start=0.35,
        velocity_end=1.0,
        velocity_curve="exp",
        pan_spread=0.2,
    )
    assert ramp.shape == (4 * spb, 2) and ramp.dtype == np.float32 and np.isfinite(ramp).all()
    # Accelerating density + rising velocity curve increases RMS cleanly from bar 1 -> bar 4
    rms_b1 = float(np.sqrt(np.mean(ramp[:spb] ** 2)))
    rms_b4 = float(np.sqrt(np.mean(ramp[3 * spb :] ** 2)))
    assert rms_b4 > rms_b1 * 1.4
    # Decelerating ramp works cleanly too
    decel = groovebox.render_note_repeat(
        snare_dry,
        samples_per_bar=spb,
        rate_stages=((2.0, "1/16"), (2.0, "1/4")),
        velocity_start=1.0,
        velocity_end=0.4,
        velocity_curve="linear",
    )
    assert decel.shape == (spb, 2) and np.isfinite(decel).all()

    # 3) Slice & Reverse + Reverse-Swell Engine (`slice_and_reverse`, `effect_reverse_swell`)
    t_bar = np.arange(spb, dtype=np.float32) / float(sr)
    ramp_sig = synth.to_stereo(np.linspace(0.05, 0.95, spb, dtype=np.float32) * np.sin(2.0 * np.pi * 320.0 * t_bar))
    sliced = synth.slice_and_reverse(ramp_sig, slices=16, reverse_indices=(12, 15), fade_ms=3.0)
    assert sliced.shape == ramp_sig.shape and sliced.dtype == np.float32 and np.isfinite(sliced).all()
    # Unreversed slice 0 stays identical; reversed slice 12 interior matches reversed source
    s0_end = spb // 16
    assert np.allclose(sliced[:s0_end], ramp_sig[:s0_end], atol=1e-6)
    s12_a = int(round(12 * spb / 16.0))
    s12_b = int(round(13 * spb / 16.0))
    xf = int(round(0.003 * sr)) + 2
    assert np.allclose(
        sliced[s12_a + xf : s12_b - xf],
        ramp_sig[s12_a:s12_b][::-1][xf:-xf],
        atol=1e-5,
    )

    swell_st = synth.effect_reverse_swell(snare_dry, duration_samples=spb, curve=2.4)
    assert swell_st.shape == (spb,) and swell_st.dtype == np.float32 and np.isfinite(swell_st).all()
    # Exponential suction grows strongly toward the drop impact
    early_rms = float(np.sqrt(np.mean(swell_st[: spb // 5] ** 2)))
    late_rms = float(np.sqrt(np.mean(swell_st[4 * spb // 5 :] ** 2)))
    assert late_rms > early_rms * 5.0
    swell_stereo = synth.effect_reverse_swell(synth.to_stereo(snare_dry), duration_samples=spb // 2, curve=2.4)
    assert swell_stereo.shape == (spb // 2, 2) and np.isfinite(swell_stereo).all()

    # 4) Multi-Band Crossover & Stereo Width Sculptor (`multiband_split`, `stereo_width_sculpt`)
    n_mb = sr // 2
    t_mb = np.arange(n_mb, dtype=np.float64) / float(sr)
    # Distinct L/R tones in sub (60 Hz), mid (800 Hz), and high (6000 Hz) bands
    sub_l = 0.50 * np.sin(2.0 * np.pi * 60.0 * t_mb)
    sub_r = 0.50 * np.sin(2.0 * np.pi * 60.0 * t_mb + 1.1)
    mid_l = 0.30 * np.sin(2.0 * np.pi * 800.0 * t_mb)
    mid_r = 0.22 * np.sin(2.0 * np.pi * 800.0 * t_mb + 0.5)
    hi_l = 0.20 * np.sin(2.0 * np.pi * 6000.0 * t_mb)
    hi_r = 0.14 * np.sin(2.0 * np.pi * 6000.0 * t_mb + 0.6)
    test_st = np.column_stack((sub_l + mid_l + hi_l, sub_r + mid_r + hi_r)).astype(np.float32)

    low, mid, high = synth.multiband_split(test_st, low_hz=120.0, high_hz=2800.0)
    assert low.shape == mid.shape == high.shape == test_st.shape
    # Exact phase-coherent reconstruction: low + mid + high == input
    assert np.allclose(low + mid + high, test_st, atol=1e-5)
    # Band energy separation check
    assert float(np.sqrt(np.mean(low ** 2))) > 0.25
    assert float(np.sqrt(np.mean(mid ** 2))) > 0.12
    assert float(np.sqrt(np.mean(high ** 2))) > 0.08

    sculpted = synth.stereo_width_sculpt(test_st, sub_mono_hz=120.0, mid_width=1.18, high_width=1.40)
    assert sculpted.shape == test_st.shape and sculpted.dtype == np.float32 and np.isfinite(sculpted).all()
    sc_lo, sc_mid, sc_hi = synth.multiband_split(sculpted, low_hz=120.0, high_hz=2800.0)
    # Pure mono enforced below 120 Hz (L-R side energy collapsed to ~0)
    sub_side_in = float(np.sqrt(np.mean((low[:, 0] - low[:, 1]) ** 2)))
    sub_side_out = float(np.sqrt(np.mean((sc_lo[:, 0] - sc_lo[:, 1]) ** 2)))
    assert sub_side_in > 0.15
    assert sub_side_out < sub_side_in * 0.05
    # Mid & high stereo side widened cleanly while preserving mono sum (zero phase cancellation)
    mid_side_in = float(np.sqrt(np.mean((mid[:, 0] - mid[:, 1]) ** 2)))
    mid_side_out = float(np.sqrt(np.mean((sc_mid[:, 0] - sc_mid[:, 1]) ** 2)))
    hi_side_in = float(np.sqrt(np.mean((high[:, 0] - high[:, 1]) ** 2)))
    hi_side_out = float(np.sqrt(np.mean((sc_hi[:, 0] - sc_hi[:, 1]) ** 2)))
    assert mid_side_out > mid_side_in * 1.12
    assert hi_side_out > hi_side_in * 1.32
    mono_in = 0.5 * (test_st[:, 0] + test_st[:, 1])
    mono_out = 0.5 * (sculpted[:, 0] + sculpted[:, 1])
    assert float(np.corrcoef(mono_in, mono_out)[0, 1]) > 0.999

    # Verify NumPy fallback (scipy_signal=None) for multiband_split & stereo_width_sculpt
    monkeypatch.setattr(synth, "scipy_signal", None)
    lo_np, mid_np, hi_np = synth.multiband_split(test_st, low_hz=120.0, high_hz=2800.0)
    sc_np = synth.stereo_width_sculpt(test_st, sub_mono_hz=120.0, mid_width=1.18, high_width=1.40)
    monkeypatch.undo()
    assert np.allclose(lo_np + mid_np + hi_np, test_st, atol=1e-5)
    assert sc_np.shape == test_st.shape and np.isfinite(sc_np).all()

    # 5) Call-and-Response Phrase Alternator (`CallResponseSequencer`)
    seq = groovebox.CallResponseSequencer(
        spb,
        call_beats=3.5,
        rest_after_call_beats=0.5,
        response_beats=3.5,
        rest_after_response_beats=0.5,
    )
    slots = seq.build_schedule(bars=4)
    roles = [s.role for s in slots]
    assert roles == ["call", "rest", "response", "rest", "call", "rest", "response", "rest"]
    mask_a, mask_b = seq.build_masks(bars=4)
    # Strictly non-overlapping everywhere & silent inside explicit rest windows
    assert float(np.max(mask_a * mask_b)) == 0.0
    for sl in slots:
        if sl.role == "rest":
            assert float(np.max(mask_a[sl.start_sample : sl.end_sample])) == 0.0
            assert float(np.max(mask_b[sl.start_sample : sl.end_sample])) == 0.0

    ones = np.ones((4 * spb, 2), dtype=np.float32) * 0.5
    st_a, st_b, comb = seq.render_alternation(ones, ones, bars=4)
    assert float(np.max(np.abs(st_a) * np.abs(st_b))) == 0.0
    assert np.allclose(comb, st_a + st_b, atol=1e-6)

    # 6) Abyssal Pulse (140 BPM, 128 bars = 219.43s, F Minor Deep Dubstep)
    assert abyss_cfg.TRACK_ID == "abyssal_pulse"
    assert abyss_cfg.BPM == 140
    assert abyss_cfg.TOTAL_BARS == 128
    assert abyss_cfg.ROOT_NOTE == "F"
    assert abyss_cfg.SCALE == "natural_minor"
    assert abyss_cfg.SAMPLES_PER_BEAT == 18900
    assert abyss_cfg.SAMPLES_PER_BAR == 75600
    assert abyss_cfg.TOTAL_SAMPLES == 9_676_800
    assert math.isclose(abyss_cfg.TOTAL_DURATION_SECONDS, 219.4286, abs_tol=1e-3)

    # 6 distinct player.py TRACK_COLORS
    assert len(abyss_cfg.TRACK_NAMES) == 6
    abyss_colors = [player.TRACK_COLORS[name] for name in abyss_cfg.TRACK_NAMES]
    assert len(set(abyss_colors)) == 6

    # HarmonyTrack locks to F minor
    assert abyss_cfg.HARMONY_TRACK.chord_at(1).name == "Fm9"
    assert abyss_cfg.HARMONY_TRACK.chord_at(5).name == "Dbmaj7"
    assert abyss_cfg.HARMONY_TRACK.chord_at(7).name == "Cm7"

    # Drop 1 & Drop 2 Call-Response stems strictly non-overlapping
    wob1, grw1 = abyss_patterns.render_bass_call_response_drop1(bars=4)
    wob2, grw2 = abyss_patterns.render_bass_call_response_drop2(bars=4)
    assert wob1.shape == grw1.shape == (4 * spb, 2)
    assert wob2.shape == grw2.shape == (4 * spb, 2)
    assert float(np.max(np.abs(wob1) * np.abs(grw1))) == 0.0
    assert float(np.max(np.abs(wob2) * np.abs(grw2))) == 0.0

    # Tension build Bar 24 (bar index 7) strictly silent for pre-drop suction breath
    t_build = abyss_patterns.drums_tension_build_8bars()
    assert t_build.shape == (8 * spb, 2)
    assert float(np.sqrt(np.mean(t_build[: 7 * spb] ** 2))) > 0.05
    assert float(np.max(np.abs(t_build[7 * spb :]))) == 0.0

    # Pure mono (< 115 Hz) sub-bass
    sub_d1 = abyss_patterns.sub_bass_loop(4, style="drop1")
    assert np.allclose(sub_d1[:, 0], sub_d1[:, 1], atol=1e-6)
    spec_s = np.abs(np.fft.rfft(sub_d1[:, 0])) ** 2
    freqs_s = np.fft.rfftfreq(sub_d1.shape[0], d=1.0 / sr)
    assert float(np.sum(spec_s[freqs_s >= 240.0])) < float(np.sum(spec_s[freqs_s <= 115.0])) * 0.01

    # Verify all remaining clips
    for clip, bars in (
        (abyss_patterns.drums_intro_halftime_loop(4), 4),
        (abyss_patterns.drums_dubstep_halftime_loop(4, heavy=False), 4),
        (abyss_patterns.drums_dubstep_halftime_loop(4, heavy=True), 4),
        (abyss_patterns.sub_bass_pre_drop_1bar(), 1),
        (abyss_patterns.sub_bass_loop(4, style="outro"), 4),
        (abyss_patterns.sparse_motif_loop(4, start_bar_global=1), 4),
        (abyss_patterns.atmo_pad_loop(4, lush=True), 4),
        (abyss_patterns.atmo_reverse_suction_1bar(), 1),
    ):
        assert clip.dtype == np.float32
        assert clip.shape == (bars * spb, 2)
        assert np.isfinite(clip).all()
        assert float(np.max(np.abs(clip))) > 0.02

    # Bass drive curve in [1.45, 1.60] peaking at 1.60 in Drop 2
    drv = abyss_song.build_bass_drive_curve()
    assert drv.shape == (abyss_cfg.TOTAL_SAMPLES,)
    assert float(np.min(drv)) >= 1.45 - 1e-5
    assert float(np.max(drv)) <= 1.60 + 1e-5
    assert float(np.max(drv[abyss_cfg.bar_to_sample(72) : abyss_cfg.bar_to_sample(112)])) >= 1.595

    # Arrangement map, sparse_motif strictly muted in Drops/Tension, & full player.py telemetry
    amap = abyss_song.build_arrangement_map()
    assert amap["track_name"] == "abyssal_pulse"
    assert amap["audio_file"] == "master.ogg"
    assert amap["bpm"] == 140
    assert amap["total_bars"] == 128
    assert amap["duration_formatted"] == "03:39"
    assert len(amap["bars"]) == 128
    assert len(amap["sections"]) == 6
    assert len(amap["knob_automations"]) >= 6
    assert len(amap["turnarounds"]) >= 5
    assert len(amap["cutouts"]) >= 2
    assert set(abyss_song.ARRANGEMENT_GRID) == set(abyss_cfg.TRACK_NAMES)

    # Zero melody overkill: sparse_motif ONLY active in Intro (1-16), Breakdown (57-72), Outro (113-128)
    motif_bars = [b["bar"] for b in amap["bars"] if b["tracks"]["sparse_motif"]["active"]]
    expected_motif_bars = list(range(1, 17)) + list(range(57, 73)) + list(range(113, 129))
    assert motif_bars == expected_motif_bars
    # Breakdown strips bass & drums cleanly
    for b_num in (57, 64, 72):
        tr = amap["bars"][b_num - 1]["tracks"]
        assert tr["drums_dubstep"]["active"] is False
        assert tr["sub_bass"]["active"] is False
        assert tr["wobble_bass"]["active"] is False
        assert tr["fm_growl_stab"]["active"] is False
        assert tr["sparse_motif"]["active"] is True
        assert tr["atmo_pad"]["active"] is True

    events_ap = player.extract_timeline_events(amap)
    assert {ev.kind for ev in events_ap} == {"automation", "cutout", "turnaround"}


def test_hearthvale_companion_tracks_timing_harmony_and_motif_link():
    sr = config.SAMPLE_RATE

    # 1) Hearthvale Village (Act I): 108 BPM, 55 bars, 122.22s / 02:02
    assert hv_village_cfg.TRACK_ID == "hearthvale_village"
    assert hv_village_cfg.BPM == 108
    assert hv_village_cfg.BEATS_PER_BAR == 4
    assert hv_village_cfg.TOTAL_BARS == 55
    assert hv_village_cfg.ROOT_NOTE == "G"
    assert hv_village_cfg.SAMPLES_PER_BEAT == 24500
    assert hv_village_cfg.SAMPLES_PER_BAR == 98000
    assert hv_village_cfg.TOTAL_SAMPLES == 5_390_000
    assert math.isclose(hv_village_cfg.TOTAL_DURATION_SECONDS, 122.2222, abs_tol=1e-3)

    # 2) Hearthvale Ashes (Act II): 74 BPM, 38 bars, 123.24s / 02:03
    assert hv_ashes_cfg.TRACK_ID == "hearthvale_ashes"
    assert hv_ashes_cfg.BPM == 74
    assert hv_ashes_cfg.BEATS_PER_BAR == 4
    assert hv_ashes_cfg.TOTAL_BARS == 38
    assert hv_ashes_cfg.ROOT_NOTE == "G"
    assert hv_ashes_cfg.SCALE == "phrygian"
    assert hv_ashes_cfg.SAMPLES_PER_BEAT == 35756
    assert hv_ashes_cfg.SAMPLES_PER_BAR == 143024
    assert hv_ashes_cfg.TOTAL_SAMPLES == 5_434_912
    assert math.isclose(hv_ashes_cfg.TOTAL_DURATION_SECONDS, 123.2406, abs_tol=1e-3)

    # 3) Distinct player.py TRACK_COLORS for all 12 layers across both tracks + default visualizer
    v_colors = [player.TRACK_COLORS[name] for name in hv_village_cfg.TRACK_NAMES]
    a_colors = [player.TRACK_COLORS[name] for name in hv_ashes_cfg.TRACK_NAMES]
    assert len(set(v_colors)) == 6
    assert len(set(a_colors)) == 6
    assert len(set(v_colors + a_colors)) == 12
    assert cli_main.resolve_visualizer_module("hearthvale_village") == "visualizer_default"
    assert cli_main.resolve_visualizer_module("hearthvale_ashes") == "visualizer_default"

    # 4) HarmonyTrack progressions & snapping
    village_chords = [hv_village_cfg.HARMONY_TRACK.chord_at(b).name for b in range(1, 8)]
    assert village_chords == ["G", "D/F#", "Em7", "Cmaj7", "Am7", "Dsus4", "G"]
    ashes_chords = [hv_ashes_cfg.HARMONY_TRACK.chord_at(b).name for b in (1, 3, 4, 5, 6, 7)]
    assert ashes_chords == ["Gm9", "Ebmaj7", "Cm7", "Abmaj7", "D7sus4", "Gm"]
    # Non-scale note (e.g. C#5=73) snaps cleanly into each track's HarmonyTrack
    snap_v = hv_village_cfg.HARMONY_TRACK.snap_to_harmony(73, bar=1, mode="chord_or_scale")
    snap_a = hv_ashes_cfg.HARMONY_TRACK.snap_to_harmony(73, bar=5, mode="chord_or_scale")
    assert (snap_v % 12) in hv_village_cfg.HARMONY_TRACK.chord_at(1).scale_tones
    assert (snap_a % 12) in hv_ashes_cfg.HARMONY_TRACK.chord_at(5).scale_tones

    # 5) Shared 8-bar Hearthvale motif link (G Major -> G Minor/Phrygian B->Bb, E->Eb, Ab)
    #    and 45-55% negative space in Act II music_box_lead
    maj_notes = {ev[2] for ev in hv_village_patterns.CORE_MOTIF_MAJOR}
    min_notes = {ev[2] for ev in hv_ashes_patterns.CORE_MOTIF_MINOR}
    assert {"B5", "E5", "A5", "F#5"} <= maj_notes
    assert {"Bb5", "Eb5", "Ab5", "F5"} <= min_notes
    assert hv_village_patterns.CORE_MOTIF_MAJOR[0][2] == hv_ashes_patterns.CORE_MOTIF_MINOR[0][2] == "D5"
    assert hv_village_patterns.CORE_MOTIF_MAJOR[1][2] == hv_ashes_patterns.CORE_MOTIF_MINOR[1][2] == "G5"
    assert hv_village_patterns.CORE_MOTIF_MAJOR[3][2] == "B5"
    assert hv_ashes_patterns.CORE_MOTIF_MINOR[3][2] == "Bb5"
    neg_space = hv_ashes_patterns.motif_negative_space_ratio()
    assert 0.45 <= neg_space <= 0.55

    # 6) Verify Act I (hearthvale_village) pattern generators & centered mono sub-bass
    v_spb = hv_village_cfg.SAMPLES_PER_BAR
    for clip, bars in (
        (hv_village_patterns.flute_lead_loop(bars=8, mode="core"), 8),
        (hv_village_patterns.flute_lead_loop(bars=8, mode="festival"), 8),
        (hv_village_patterns.lute_harp_loop(bars=8, style="rolling"), 8),
        (hv_village_patterns.village_bass_loop(bars=8, style="walk"), 8),
        (hv_village_patterns.strings_horn_loop(bars=8, include_horn=True), 8),
        (hv_village_patterns.town_perc_loop(bars=8, intensity="stroll"), 8),
        (hv_village_patterns.chime_bells_loop(bars=8, density="phrase_ends"), 8),
    ):
        assert clip.dtype == np.float32
        assert clip.shape == (bars * v_spb, 2)
        assert np.isfinite(clip).all()
        assert float(np.max(np.abs(clip))) > 0.02

    vb_lo, _, _ = synth.multiband_split(
        hv_village_patterns.village_bass_loop(bars=4, style="walk"), low_hz=125.0, high_hz=1200.0
    )
    assert float(np.sqrt(np.mean((vb_lo[:, 0] - vb_lo[:, 1]) ** 2))) < 1e-4

    # 7) Verify Act II (hearthvale_ashes) pattern generators & CallResponseSequencer clips
    a_spb = hv_ashes_cfg.SAMPLES_PER_BAR
    box_cr, wind_cr = hv_ashes_patterns.render_call_response_lament(bars=8, start_bar_global=9)
    for clip, bars in (
        (hv_ashes_patterns.music_box_lead_loop(bars=8, mode="solitary"), 8),
        (hv_ashes_patterns.music_box_lead_loop(bars=5, mode="outro"), 5),
        (box_cr, 8),
        (wind_cr, 8),
        (hv_ashes_patterns.mournful_woodwind_climax_10bars(start_bar_global=17), 10),
        (hv_ashes_patterns.ash_strings_loop(bars=8, intensity="grieving"), 8),
        (hv_ashes_patterns.ember_bass_loop(bars=8, intensity="pedal"), 8),
        (hv_ashes_patterns.ruin_timpani_loop(bars=8, mode="sparse"), 8),
        (hv_ashes_patterns.wind_embers_loop(bars=8, start_bar_global=1), 8),
    ):
        assert clip.dtype == np.float32
        assert clip.shape == (bars * a_spb, 2)
        assert np.isfinite(clip).all()
        assert float(np.max(np.abs(clip))) > 0.01

    eb_lo, _, _ = synth.multiband_split(
        hv_ashes_patterns.ember_bass_loop(bars=4, intensity="pedal"), low_hz=120.0, high_hz=900.0
    )
    assert float(np.sqrt(np.mean((eb_lo[:, 0] - eb_lo[:, 1]) ** 2))) < 1e-4

    # 8) Arrangement maps & Studio Deck telemetry for both companion themes
    v_map = hv_village_song.build_arrangement_map()
    assert v_map["track_name"] == "hearthvale_village"
    assert v_map["audio_file"] == "master.ogg"
    assert v_map["bpm"] == 108
    assert v_map["total_bars"] == 55
    assert v_map["duration_formatted"] == "02:02"
    assert len(v_map["bars"]) == 55
    assert [sec["name"] for sec in v_map["sections"]] == [
        "Morning Hearth",
        "Market Stroll",
        "Festival Square",
        "Riverbank Breeze",
        "Sunset Return",
    ]
    assert len(v_map["knob_automations"]) >= 5
    assert len(v_map["turnarounds"]) >= 5
    assert set(hv_village_song.ARRANGEMENT_GRID) == set(hv_village_cfg.TRACK_NAMES)
    assert {ev.kind for ev in player.extract_timeline_events(v_map)} == {"automation", "turnaround"}

    a_map = hv_ashes_song.build_arrangement_map()
    assert a_map["track_name"] == "hearthvale_ashes"
    assert a_map["audio_file"] == "master.ogg"
    assert a_map["bpm"] == 74
    assert a_map["total_bars"] == 38
    assert a_map["duration_formatted"] == "02:03"
    assert len(a_map["bars"]) == 38
    assert [sec["name"] for sec in a_map["sections"]] == [
        "Smoldering Gate",
        "Empty Foundations",
        "Memory of Harvest",
        "Cold Wind Over Ruined Crops",
        "Fading Embers Outro",
    ]
    assert len(a_map["knob_automations"]) >= 5
    assert len(a_map["turnarounds"]) >= 5
    assert set(hv_ashes_song.ARRANGEMENT_GRID) == set(hv_ashes_cfg.TRACK_NAMES)
    assert {ev.kind for ev in player.extract_timeline_events(a_map)} == {"automation", "turnaround"}

    # Verify CLI parsing for both new tracks
    for tid in ("hearthvale_village", "hearthvale_ashes"):
        parsed = cli_main.parse_args(["--track", tid, "--render", "--stems"])
        assert parsed.track == tid
        assert parsed.render is True
        assert parsed.stems is True

    # Sanity-check sr reference
    assert sr == 44100


def test_batch4_organic_metal_dsp_groovebox_and_when_the_ssh_drops(monkeypatch):
    sr = config.SAMPLE_RATE
    c2_hz = config.note_to_freq("C2")

    # 1) Keyswitch-Driven Physical Guitar (`synth_metal_guitar` + `ArticulationVoice`)
    g_mute = synth.synth_metal_guitar(c2_hz, duration=0.35, articulation="mute", pick_direction="down", seed=101)
    g_open = synth.synth_metal_guitar(c2_hz, duration=0.35, articulation="open", pick_direction="down", seed=101)
    g_open_up = synth.synth_metal_guitar(c2_hz, duration=0.35, articulation="open", pick_direction="up", seed=101)
    g_acc = synth.synth_metal_guitar(c2_hz, duration=0.35, articulation="accent", pick_direction="down", seed=101)
    g_pinch = synth.synth_metal_guitar(c2_hz, duration=0.35, articulation="pinch", seed=101)
    g_slide = synth.synth_metal_guitar(
        c2_hz, duration=0.35, articulation="slide", slide_to_freq=config.note_to_freq("G2"), seed=101
    )
    for arr in (g_mute, g_open, g_open_up, g_acc, g_pinch, g_slide):
        assert arr.dtype == np.float32 and arr.ndim == 1
        assert np.isfinite(arr).all() and float(np.max(np.abs(arr))) > 0.15

    # Palm-muted chug decays significantly faster than open ringing power chord
    tail_idx = int(0.18 * sr)
    rms_mute_tail = float(np.sqrt(np.mean(g_mute[tail_idx:] ** 2)))
    rms_open_tail = float(np.sqrt(np.mean(g_open[tail_idx:] ** 2)))
    assert rms_mute_tail < rms_open_tail * 0.55

    # Down-pick vs up-pick produces distinct micro-timbre
    assert float(np.max(np.abs(g_open - g_open_up))) > 0.05

    # Pinch harmonic shifts spectral centroid markedly upward vs open chord
    f_g = np.fft.rfftfreq(g_open.size, d=1.0 / sr)
    p_open = np.abs(np.fft.rfft(g_open)) ** 2
    p_pinch = np.abs(np.fft.rfft(g_pinch)) ** 2
    cent_open = float(np.sum(f_g * p_open) / max(1e-9, float(np.sum(p_open))))
    cent_pinch = float(np.sum(f_g * p_pinch) / max(1e-9, float(np.sum(p_pinch))))
    assert cent_pinch > cent_open * 1.15

    # ArticulationVoice: alternating down/up, forced down on accent, and deterministic reset
    av = groovebox.ArticulationVoice(synth.synth_metal_guitar, seed=4242)
    h_a = av(("C2", "mute"), 0.18, 0.95)
    h_b = av(("C2", "mute"), 0.18, 0.95)
    h_c = av(("Db2", "accent"), 0.22, 1.05)
    h_d = av({"note": "G2", "articulation": "pinch", "harmonic_mult": 3.0}, 0.28, 1.0)
    assert av.stroke_history == [
        ("mute", "down"),
        ("mute", "up"),
        ("accent", "down"),
        ("pinch", "up"),
    ]
    for h in (h_a, h_b, h_c, h_d):
        assert h.dtype == np.float32 and np.isfinite(h).all()
    av.reset()
    assert np.array_equal(av(("C2", "mute"), 0.18, 0.95), h_a)

    # 2) Multi-Stage Tube Amp & 4x12 Cabinet Simulator (`amp_cab_sim`)
    amped = synth.amp_cab_sim(g_open, gain=6.8, cab_hpf_hz=75.0, cab_lpf_hz=5800.0)
    assert amped.shape == g_open.shape and amped.dtype == np.float32 and np.isfinite(amped).all()
    assert float(np.max(np.abs(amped))) <= 1.0
    # 4x12 cabinet steep cone rolloff (> 7 kHz strongly attenuated vs 200-3500 Hz midrange)
    f_amp = np.fft.rfftfreq(amped.size, d=1.0 / sr)
    p_amp = np.abs(np.fft.rfft(amped)) ** 2
    mid_e = float(np.mean(p_amp[(f_amp >= 200.0) & (f_amp <= 3500.0)]))
    fizz_e = float(np.mean(p_amp[f_amp >= 7500.0]))
    sub_e = float(np.mean(p_amp[f_amp <= 45.0]))
    assert fizz_e < mid_e * 0.02
    assert sub_e < mid_e * 0.05

    # Verify NumPy fallback (scipy_signal=None) for amp_cab_sim & acoustic_drum_kit_mix
    monkeypatch.setattr(synth, "scipy_signal", None)
    amped_np = synth.amp_cab_sim(g_open, gain=6.2)
    monkeypatch.undo()
    assert amped_np.shape == g_open.shape and np.isfinite(amped_np).all()

    # 3) Alternating-Foot Double-Bass Pedal Engine (`DoubleKickEngine`)
    kick_src = ssh_patterns.synth_metal_kick(duration=0.22, seed=8101)
    dk = groovebox.DoubleKickEngine(
        kick_src,
        left_vel_ratio=0.90,
        left_pitch_cents=-16.0,
        stamina_drift_ms=2.5,
        seed=6161,
    )
    # 16 rapid 16th-note kicks at 172 BPM (~87 ms spacing -> well below 135 ms rapid threshold)
    step16 = ssh_cfg.SAMPLES_PER_BAR // 16
    rapid_triggers = [i * step16 for i in range(16)]
    dk_buf = dk.render_hits(rapid_triggers, ssh_cfg.SAMPLES_PER_BAR)
    assert dk_buf.shape == (ssh_cfg.SAMPLES_PER_BAR, 2) and np.isfinite(dk_buf).all()
    assert len(dk.last_hits) == 16
    assert [h.foot for h in dk.last_hits] == ["R", "L"] * 8
    # Right foot hits stronger than left foot hits on average, and stamina fatigue grows across burst
    r_vels = [h.velocity for h in dk.last_hits if h.foot == "R"]
    l_vels = [h.velocity for h in dk.last_hits if h.foot == "L"]
    assert float(np.mean(r_vels)) > float(np.mean(l_vels)) * 1.05
    assert dk.last_hits[-1].fatigue > dk.last_hits[1].fatigue > 0.0
    # Self-ducking prevents runaway low-end pileup compared to naive overlapping kick sum
    naive = synth.make_stereo_buffer(ssh_cfg.SAMPLES_PER_BAR)
    for pos in rapid_triggers:
        synth.mix_into(naive, kick_src, pos, gain=1.0)
    naive_lo, _, _ = synth.multiband_split(naive, low_hz=140.0, high_hz=2400.0)
    dk_lo, _, _ = synth.multiband_split(dk_buf, low_hz=140.0, high_hz=2400.0)
    assert float(np.max(np.abs(dk_lo))) < float(np.max(np.abs(naive_lo)))

    # 4) Acoustic Drum Room & Sympathetic Snare Bleed (`acoustic_drum_kit_mix`)
    n_kit = sr // 2
    k_only = synth.make_stereo_buffer(n_kit)
    s_silent = synth.make_stereo_buffer(n_kit)
    synth.mix_into(k_only, kick_src, 0, gain=1.0)
    kit_no_bleed = synth.acoustic_drum_kit_mix(
        k_only, s_silent, overhead_mix=0.0, room_mix=0.0, snare_bleed=0.0, seed=4201
    )
    kit_with_bleed = synth.acoustic_drum_kit_mix(
        k_only, s_silent, overhead_mix=0.0, room_mix=0.0, snare_bleed=0.25, seed=4201
    )
    kit_full_room = synth.acoustic_drum_kit_mix(
        k_only, s_silent, overhead_mix=0.32, room_mix=0.28, snare_bleed=0.18, seed=4201
    )
    for arr in (kit_no_bleed, kit_with_bleed, kit_full_room):
        assert arr.shape == (n_kit, 2) and arr.dtype == np.float32 and np.isfinite(arr).all()
    # Sympathetic snare wires inject measurable 1.5-6 kHz energy when heavy kick hits
    diff_bleed = kit_with_bleed[:, 0] - kit_no_bleed[:, 0]
    f_b = np.fft.rfftfreq(diff_bleed.size, d=1.0 / sr)
    p_b = np.abs(np.fft.rfft(diff_bleed)) ** 2
    assert float(np.sum(p_b[(f_b >= 1500.0) & (f_b <= 6000.0)])) > 0.5
    # Room reflections add natural tail energy past 20 ms
    assert float(np.sqrt(np.mean(kit_full_room[int(0.03 * sr) : int(0.15 * sr)] ** 2))) > float(
        np.sqrt(np.mean(kit_no_bleed[int(0.03 * sr) : int(0.15 * sr)] ** 2))
    )

    monkeypatch.setattr(synth, "scipy_signal", None)
    kit_np = synth.acoustic_drum_kit_mix(k_only, s_silent, overhead_mix=0.25, room_mix=0.20, snare_bleed=0.15)
    monkeypatch.undo()
    assert kit_np.shape == (n_kit, 2) and np.isfinite(kit_np).all()

    # 5) Odd-Meter & Half-Time Riff Sequencer (`OddMeterSequencer`)
    om_seq = groovebox.OddMeterSequencer(
        ssh_cfg.SAMPLES_PER_BEAT,
        meter_cycle=((4, 4), (4, 4), (4, 4), (7, 8)),
    )
    assert om_seq.cycle_steps == 62  # 16 + 16 + 16 + 14
    assert [b.steps for b in om_seq.cycle_bars] == [16, 16, 16, 14]
    expected_7_8_samples = (ssh_cfg.SAMPLES_PER_BEAT * 4 * 7) // 8
    assert (om_seq.cycle_bars[3].end_sample - om_seq.cycle_bars[3].start_sample) == expected_7_8_samples
    assert om_seq.cycle_samples == 3 * ssh_cfg.SAMPLES_PER_BAR + expected_7_8_samples

    # Guitar-to-kick rhythmic lock matches riff trigger sample offsets 1:1
    locked_trig, locked_vel = om_seq.lock_kick_to_riff(ssh_patterns.THRASH_ASSAULT_RIFF, cycles=1)
    assert len(locked_trig) == len(locked_vel) >= 40
    assert locked_trig[0] == 0
    assert om_seq.step_to_sample(60) in locked_trig

    # Instant half-time switching doubles step timing and shifts snare backbeat to Beat 3
    ht_seq = groovebox.OddMeterSequencer(ssh_cfg.SAMPLES_PER_BEAT, meter_cycle=((4, 4),), half_time=False)
    normal_snare = ht_seq.half_time_backbeat_samples(cycles=1, half_time=False)
    ht_snare = ht_seq.half_time_backbeat_samples(cycles=1, half_time=True)
    assert len(normal_snare) == 2
    assert ht_snare == [ssh_cfg.SAMPLES_PER_BAR // 2]
    assert ht_seq.step_to_sample(4, half_time=True) == ht_seq.step_to_sample(8, half_time=False)

    # 6) When The SSH Drops (172 BPM, 152 bars, Drop C / C Phrygian Dominant Thrash/Groove Metal)
    assert ssh_cfg.TRACK_ID == "when_the_ssh_drops"
    assert ssh_cfg.TRACK_TITLE == "When The SSH Drops"
    assert ssh_cfg.BPM == 172
    assert ssh_cfg.TOTAL_BARS == 152
    assert ssh_cfg.ROOT_NOTE == "C"
    assert ssh_cfg.SCALE == "phrygian_dominant"
    assert ssh_cfg.SAMPLES_PER_BEAT == 15383
    assert ssh_cfg.SAMPLES_PER_BAR == 61532
    assert ssh_cfg.TOTAL_SAMPLES == 61532 * 152 == 9_352_864
    assert math.isclose(ssh_cfg.TOTAL_DURATION_SECONDS, 212.0831, abs_tol=1e-3)

    # 6 distinct colors in player.TRACK_COLORS & dedicated office 3D visualizer
    assert len(ssh_cfg.TRACK_NAMES) == 6
    metal_colors = [player.TRACK_COLORS[name] for name in ssh_cfg.TRACK_NAMES]
    assert len(set(metal_colors)) == 6
    assert cli_main.resolve_visualizer_module("when_the_ssh_drops") == "visualizer_when_the_ssh_drops"

    # Double-tracked L/R rhythm guitars are independently rendered and hard-panned L (-0.88) / R (+0.88)
    g_l = ssh_patterns.guitar_thrash_oddmeter_4bars(side="left", seed=4120)
    g_r = ssh_patterns.guitar_thrash_oddmeter_4bars(side="right", seed=5223)
    assert g_l.shape == g_r.shape == (4 * ssh_cfg.SAMPLES_PER_BAR, 2)
    assert float(np.sqrt(np.mean(g_l[:, 0] ** 2))) > float(np.sqrt(np.mean(g_l[:, 1] ** 2))) * 4.0
    assert float(np.sqrt(np.mean(g_r[:, 1] ** 2))) > float(np.sqrt(np.mean(g_r[:, 0] ** 2))) * 4.0
    assert float(np.max(np.abs(g_l[:, 0] - g_r[:, 1]))) > 0.10

    # Picked bass guitar enforces pure mono below 115 Hz
    b_thrash = ssh_patterns.bass_thrash_oddmeter_4bars(seed=8320)
    assert b_thrash.shape == (4 * ssh_cfg.SAMPLES_PER_BAR, 2)
    b_lo, _, _ = synth.multiband_split(b_thrash, low_hz=115.0, high_hz=2200.0)
    assert float(np.sqrt(np.mean((b_lo[:, 0] - b_lo[:, 1]) ** 2))) < 1e-4

    # Verify core pattern generators return finite, sample-accurate stereo float32 clips
    for clip, bars in (
        (ssh_patterns.drums_thrash_oddmeter_4bars(intense=False), 4),
        (ssh_patterns.drums_chorus_drive_4bars(climax=True), 4),
        (ssh_patterns.drums_breakdown_halftime_4bars(heavy_china=True), 4),
        (ssh_patterns.guitar_breakdown_halftime_4bars(side="left"), 4),
        (ssh_patterns.bass_breakdown_halftime_4bars(), 4),
        (ssh_patterns.lead_chorus_harmony_4bars(octave_climax=False), 4),
        (ssh_patterns.rage_pick_scrape_1bar(), 1),
        (ssh_patterns.rage_power_roar_4bars(), 4),
    ):
        assert clip.dtype == np.float32
        assert clip.shape == (bars * ssh_cfg.SAMPLES_PER_BAR, 2)
        assert np.isfinite(clip).all()
        assert float(np.max(np.abs(clip))) > 0.02

    # Arrangement map, 6 metal sections, Bar 1-8 lone guitar intro -> Bar 9 slam & telemetry
    imap = ssh_song.build_arrangement_map()
    assert imap["track_name"] == "when_the_ssh_drops"
    assert imap["title"] == "When The SSH Drops"
    assert imap["audio_file"] == "master.ogg"
    assert imap["bpm"] == 172
    assert imap["total_bars"] == 152
    assert imap["duration_formatted"] == "03:32"
    assert len(imap["bars"]) == 152
    assert [sec["name"] for sec in imap["sections"]] == [
        "Cold Steel Intro",
        "Thrash Assault (Verse & Riff I)",
        "Iron Chorus",
        "Guitar Solo & Shred Bridge",
        "Crushing Half-Time Breakdown",
        "Final Blitz & Feedback Outro",
    ]
    assert set(ssh_song.ARRANGEMENT_GRID) == set(ssh_cfg.TRACK_NAMES)
    # Bars 1-8: lone guitar_left + rage_ambience; drums, bass & guitar_right slam in at Bar 9
    for b_num in range(1, 9):
        tr = imap["bars"][b_num - 1]["tracks"]
        assert tr["guitar_left"]["active"] is True
        assert tr["guitar_right"]["active"] is False
        assert tr["drums_metal"]["active"] is False
        assert tr["bass_guitar"]["active"] is False
    bar9 = imap["bars"][8]["tracks"]
    assert bar9["guitar_right"]["active"] is True
    assert bar9["drums_metal"]["active"] is True
    assert bar9["bass_guitar"]["active"] is True
    # Lead guitar active in Iron Chorus, Shred Solo & Final Blitz
    assert imap["bars"][48]["tracks"]["lead_guitar"]["active"] is True
    assert imap["bars"][72]["tracks"]["lead_guitar"]["active"] is True
    assert imap["bars"][128]["tracks"]["lead_guitar"]["active"] is True
    assert {ev.kind for ev in player.extract_timeline_events(imap)} == {
        "automation",
        "cutout",
        "turnaround",
    }

    parsed_ssh = cli_main.parse_args(["--track", "when_the_ssh_drops", "--render", "--stems"])
    assert parsed_ssh.track == "when_the_ssh_drops"
    assert parsed_ssh.render is True
    assert parsed_ssh.stems is True


def test_batch5_groovebox_and_carioca_bounce_suite(monkeypatch):
    """Verify Batch 5 DSP/groovebox primitives and the 4-variant Carioca Bounce suite."""
    import main as cli_main
    import groovebox
    import player
    import synth
    import tracks as track_registry
    from tracks.carioca_bounce import config as cb_cfg
    from tracks.carioca_bounce import patterns as cb_patterns
    from tracks.carioca_bounce import song as cb_song
    from tracks.carioca_bounce import song_extended as cb_ext
    from tracks.carioca_bounce import song_slowed as cb_slow
    from tracks.carioca_bounce import song_ultra_slowed as cb_ultra

    sr = cb_cfg.SAMPLE_RATE
    spb = cb_cfg.SAMPLES_PER_BAR

    # 1) GlideBassSequencer: continuous portamento, +12/+7 st scoops, zero clicks & mono < 115 Hz
    glide_seq = groovebox.GlideBassSequencer(spb, default_glide_ms=36.0, sub_cutoff_hz=114.0)
    demo_notes = (
        groovebox.GlideBassNote(0.0, "G1", duration_steps=4.0, velocity=1.0, glide_ms=0.0, scoop_st=0.0),
        groovebox.GlideBassNote(4.0, "G1", duration_steps=4.0, velocity=0.96, glide_ms=30.0, scoop_st=12.0, scoop_ms=50.0, scoop_at=0.0),
        groovebox.GlideBassNote(8.0, "C2", duration_steps=4.0, velocity=0.98, glide_ms=42.0, scoop_st=7.0, scoop_ms=48.0, scoop_at=0.55),
        groovebox.GlideBassNote(12.0, "D2", duration_steps=4.0, velocity=0.95, glide_ms=35.0, scoop_st=-7.0, scoop_ms=42.0, scoop_at=0.0),
    )
    f_curve, a_env = glide_seq.build_pitch_and_env(demo_notes, bars=1)
    assert f_curve.shape == (spb,) and a_env.shape == (spb,)
    # Verify +12 st upward funk scoop reaches ~2x G1 (~98 Hz) and smooth portamento has zero sudden jumps
    g1_hz = cb_cfg.freq_of("G1")
    assert float(np.max(f_curve[spb // 4 : spb // 2])) > g1_hz * 1.85
    sub_out = glide_seq.render_sub(demo_notes, bars=1, mono_stereo=True)
    mid_out = glide_seq.render_mid_growl(demo_notes, bars=1, hp_hz=122.0, lp_hz=545.0)
    assert sub_out.shape == (spb, 2) and sub_out.dtype == np.float32 and np.isfinite(sub_out).all()
    assert mid_out.shape == (spb, 2) and mid_out.dtype == np.float32 and np.isfinite(mid_out).all()
    # Strictly mono sub & zero inter-note click spikes (max sample-to-sample jump stays tiny)
    assert np.array_equal(sub_out[:, 0], sub_out[:, 1])
    assert float(np.max(np.abs(np.diff(sub_out[:, 0])))) < 0.035

    # 2) carioca_groove_pocket: non-uniform asymmetric micro-timing shifts & velocity accents
    pocket_straight = groovebox.carioca_groove_pocket(range(16), spb, intensity=0.0, jitter_ms=0.0)
    pocket_funk = groovebox.carioca_groove_pocket(range(16), spb, intensity=1.0, jitter_ms=0.0, seed=2501)
    assert len(pocket_funk) == 16
    # Syncopated tamborzao step 3 (1a) & step 6 (2&) are pushed early (< straight); step 1 (1e) laid back (> straight)
    assert pocket_funk[3][0] < pocket_straight[3][0]
    assert pocket_funk[6][0] < pocket_straight[6][0]
    assert pocket_funk[1][0] > pocket_straight[1][0]
    # Non-uniform asymmetric shifts across odd 16th subdivisions (step 1 late vs step 3 early)
    assert (pocket_funk[1][0] - pocket_straight[1][0]) > 0
    assert (pocket_funk[3][0] - pocket_straight[3][0]) < 0
    assert pocket_funk[3][1] > pocket_funk[1][1]  # pushed tamborzao accent louder than ghost

    # 3) synth_baile_vocal_chop & chop_gate_pattern
    vowels_audio = {}
    for v_name in ("ah", "eh", "oh", "ee"):
        clip_v = synth.synth_baile_vocal_chop(392.0, duration=0.22, vowel=v_name, seed=5501)
        assert clip_v.ndim == 1 and clip_v.dtype == np.float32 and np.isfinite(clip_v).all()
        assert float(np.max(np.abs(clip_v))) > 0.1
        vowels_audio[v_name] = clip_v
    # Distinct vowel formant profiles ("ee" has much stronger high-mid F2/F3 energy than darker "oh")
    f_v = np.fft.rfftfreq(vowels_audio["ee"].size, d=1.0 / sr)
    p_ee = np.abs(np.fft.rfft(vowels_audio["ee"])) ** 2
    p_oh = np.abs(np.fft.rfft(vowels_audio["oh"])) ** 2
    ee_hi_ratio = float(np.sum(p_ee[(f_v >= 1800.0) & (f_v <= 3400.0)])) / max(1e-9, float(np.sum(p_ee)))
    oh_hi_ratio = float(np.sum(p_oh[(f_v >= 1800.0) & (f_v <= 3400.0)])) / max(1e-9, float(np.sum(p_oh)))
    assert ee_hi_ratio > oh_hi_ratio * 2.0

    # Buffer gating mode + note synthesis mode for chop_gate_pattern
    steady_tone = np.sin(2.0 * np.pi * 440.0 * np.arange(spb, dtype=np.float64) / sr).astype(np.float32)
    gated = groovebox.chop_gate_pattern(steady_tone, spb, gate_steps="x.x.x.x.x.x.x.x.", duty_cycle=0.65)
    assert gated.shape == (spb, 2) and gated.dtype == np.float32 and np.isfinite(gated).all()
    assert float(np.mean(np.abs(gated))) < float(np.mean(np.abs(steady_tone))) * 0.75
    chop_notes = [(0, "G4", "ah", 1.0, 1.5), (6, "Bb4", "eh", 0.95, 1.5), (12, "D5", "oh", 0.98, 1.5)]
    chops_rendered = groovebox.chop_gate_pattern(chop_notes, spb, gate_steps=(1,) * 16, bars=1)
    assert chops_rendered.shape == (spb, 2) and np.isfinite(chops_rendered).all()
    assert float(np.max(np.abs(chops_rendered))) > 0.1

    # 4) dj_varispeed_render: linked pitch drop + time stretch + reverb bloom & wobble
    n_tone = sr  # 1.0 s 440 Hz stereo sine
    t_tone = np.arange(n_tone, dtype=np.float64) / float(sr)
    tone_440 = np.column_stack((np.sin(2.0 * np.pi * 440.0 * t_tone), np.sin(2.0 * np.pi * 440.0 * t_tone))).astype(
        np.float32
    )
    slowed_85 = synth.dj_varispeed_render(tone_440, speed_ratio=0.85, reverb_wet=0.22, tail_seconds=0.0)
    expected_85 = int(round(n_tone / 0.85))
    assert slowed_85.shape == (expected_85, 2) and slowed_85.dtype == np.float32 and np.isfinite(slowed_85).all()
    # Dominant spectral peak shifts down proportionally to 440 * 0.85 = 374 Hz
    spec_85 = np.abs(np.fft.rfft(slowed_85[:, 0]))
    freqs_85 = np.fft.rfftfreq(slowed_85.shape[0], d=1.0 / sr)
    peak_hz_85 = float(freqs_85[int(np.argmax(spec_85))])
    assert abs(peak_hz_85 - (440.0 * 0.85)) < 4.0

    ultra_72 = synth.dj_varispeed_render(
        tone_440, speed_ratio=0.72, reverb_wet=0.32, wobble_depth=0.0018, tail_seconds=0.5
    )
    expected_72 = int(round(n_tone / 0.72)) + int(round(0.5 * sr))
    assert ultra_72.shape == (expected_72, 2) and np.isfinite(ultra_72).all()
    # Reverb tail carries smooth decaying energy past the stretched source end
    assert float(np.sqrt(np.mean(ultra_72[-int(0.45 * sr) : -int(0.15 * sr)] ** 2))) > 1e-4

    # Verify NumPy fallback (scipy_signal=None) for vocal chop, cuica & varispeed
    monkeypatch.setattr(synth, "scipy_signal", None)
    v_np = synth.synth_baile_vocal_chop(392.0, duration=0.14, vowel="eh")
    c_np = synth.synth_cuica_perc(392.0, duration=0.14, style="cuica_whoop")
    d_np = synth.dj_varispeed_render(tone_440[: sr // 4], speed_ratio=0.85, reverb_wet=0.20)
    monkeypatch.undo()
    for arr in (v_np, c_np, d_np):
        assert arr.dtype == np.float32 and np.isfinite(arr).all()

    # 5) synth_cuica_perc & PercussionBreakBuilder
    for st in ("cuica_whoop", "cuica_squeak", "agogo_low", "agogo_high", "agogo_pair"):
        c_hit = synth.synth_cuica_perc(392.0, duration=0.16, style=st, seed=5601)
        assert c_hit.dtype == np.float32 and np.isfinite(c_hit).all() and float(np.max(np.abs(c_hit))) > 0.1
    # Agogo high bell peaks higher in frequency than agogo low bell
    ag_lo = synth.synth_cuica_perc(523.25, duration=0.18, style="agogo_low", agogo_interval_st=5.0)
    ag_hi = synth.synth_cuica_perc(523.25, duration=0.18, style="agogo_high", agogo_interval_st=5.0)
    f_ag = np.fft.rfftfreq(ag_lo.size, d=1.0 / sr)
    assert float(f_ag[int(np.argmax(np.abs(np.fft.rfft(ag_hi))))]) > float(
        f_ag[int(np.argmax(np.abs(np.fft.rfft(ag_lo))))]
    ) * 1.25

    harmony = cb_cfg.build_harmony_track(48)
    brk = groovebox.PercussionBreakBuilder(spb, root_hz=cb_cfg.freq_of("G4"), harmony=harmony, seed=5701)
    fills = brk.build_break_fill(bars=2)
    assert set(fills.keys()) == {"tamborzao", "cuica_agogo", "vocal_chops", "combined"}
    for arr in fills.values():
        assert arr.shape == (2 * spb, 2) and np.isfinite(arr).all() and float(np.max(np.abs(arr))) > 0.05

    # apply_break cleanly strips sub_glide, mid_growl & funk_keys across [2, 3] (2 bars)
    test_stems = {
        "drums_carioca": np.full((4 * spb, 2), 0.25, dtype=np.float32),
        "perc_funk": np.zeros((4 * spb, 2), dtype=np.float32),
        "sub_glide": np.full((4 * spb, 2), 0.50, dtype=np.float32),
        "mid_growl": np.full((4 * spb, 2), 0.40, dtype=np.float32),
        "vocal_chops": np.zeros((4 * spb, 2), dtype=np.float32),
        "funk_keys": np.full((4 * spb, 2), 0.35, dtype=np.float32),
    }
    spec = brk.apply_break(test_stems, 2, 3)
    assert spec.start_bar == 2 and spec.end_bar == 3 and spec.duration_bars == 2
    assert set(spec.stripped_tracks) == {"sub_glide", "mid_growl", "funk_keys"}
    mid_brk = spb + spb // 2
    assert float(np.max(np.abs(test_stems["sub_glide"][mid_brk : mid_brk + 2000]))) < 1e-5
    assert float(np.max(np.abs(test_stems["funk_keys"][mid_brk : mid_brk + 2000]))) < 1e-5
    assert float(np.max(np.abs(test_stems["perc_funk"][spb : 3 * spb]))) > 0.05
    assert float(np.max(np.abs(test_stems["vocal_chops"][spb : 3 * spb]))) > 0.05

    # 6) All 4 registered Carioca Bounce variants, exact target duration windows, colors & telemetry
    expected_windows = {
        "carioca_bounce": (cb_cfg.NORMAL_CONFIG, cb_song.build_arrangement_map(), 80.0, 90.0, 48),
        "carioca_bounce_slowed": (cb_cfg.SLOWED_CONFIG, cb_slow.build_arrangement_map(), 100.0, 120.0, 48),
        "carioca_bounce_ultra_slowed": (
            cb_cfg.ULTRA_SLOWED_CONFIG,
            cb_ultra.build_arrangement_map(),
            120.0,
            140.0,
            48,
        ),
        "carioca_bounce_extended": (cb_cfg.EXTENDED_CONFIG, cb_ext.build_arrangement_map(), 240.0, 300.0, 144),
    }
    assert len(cb_cfg.TRACK_NAMES) == 6
    cb_colors = [player.TRACK_COLORS[name] for name in cb_cfg.TRACK_NAMES]
    assert len(set(cb_colors)) == 6

    for tid, (vcfg, amap, lo_s, hi_s, bars_n) in expected_windows.items():
        assert tid in track_registry.TRACKS
        assert cli_main.resolve_visualizer_module(tid) == "visualizer_default"
        assert lo_s <= vcfg.total_duration_seconds <= hi_s, f"{tid} duration {vcfg.total_duration_seconds:.2f}s"
        assert amap["track_name"] == tid
        assert amap["audio_file"] == "master.ogg"
        assert amap["total_bars"] == bars_n
        assert len(amap["bars"]) == bars_n
        assert amap["bars"][-1]["end_sample"] == vcfg.total_samples
        assert lo_s <= amap["duration_seconds"] <= hi_s
        assert {ev.kind for ev in player.extract_timeline_events(amap)} == {
            "automation",
            "cutout",
            "turnaround",
        }
        parsed_cb = cli_main.parse_args(["--track", tid, "--render", "--stems"])
        assert parsed_cb.track == tid and parsed_cb.render is True and parsed_cb.stems is True

    # Verify core Carioca Bounce pattern generators return finite, sample-accurate 4-bar stereo clips
    sub_4, mid_4 = cb_patterns.bass_glide_pair_4bars(cb_cfg.NORMAL_CONFIG, climax=False)
    for clip in (
        cb_patterns.drums_carioca_loop(cb_cfg.NORMAL_CONFIG, bars=4, mode="main"),
        cb_patterns.perc_funk_loop(cb_cfg.NORMAL_CONFIG, harmony, bars=4, mode="main"),
        sub_4,
        mid_4,
        cb_patterns.vocal_chops_loop(cb_cfg.NORMAL_CONFIG, harmony, bars=4, mode="main"),
        cb_patterns.funk_keys_loop(cb_cfg.NORMAL_CONFIG, bars=4, mode="stabs"),
    ):
        assert clip.dtype == np.float32
        assert clip.shape == (4 * spb, 2)
        assert np.isfinite(clip).all()
        assert float(np.max(np.abs(clip))) > 0.03
    # Strict mono sub below 115 Hz
    assert np.array_equal(sub_4[:, 0], sub_4[:, 1])


def test_fractured_revelation_timing_harmony_counterpoint_and_map():
    """Verify Fractured Revelation 92 BPM timing, modal HarmonyTrack, counterpoint & telemetry."""
    spb = frac_cfg.SAMPLES_PER_BAR

    # 1) Exact 92 BPM integer timing & ~120.0s / 02:00 runtime
    assert frac_cfg.TRACK_ID == "fractured_revelation"
    assert frac_cfg.BPM == 92
    assert frac_cfg.BEATS_PER_BAR == 4
    assert frac_cfg.TOTAL_BARS == 46
    assert frac_cfg.ROOT_NOTE == "F#"
    assert frac_cfg.SCALE == "natural_minor"
    assert frac_cfg.SAMPLES_PER_BEAT == 28761
    assert frac_cfg.SAMPLES_PER_BAR == 115044
    assert frac_cfg.TOTAL_SAMPLES == 5_292_024
    assert math.isclose(frac_cfg.TOTAL_DURATION_SECONDS, 120.0005, abs_tol=1e-3)

    # 2) 6 distinct player.py TRACK_COLORS & automatic visualizer_default fallback
    assert len(frac_cfg.TRACK_NAMES) == 6
    frac_colors = [player.TRACK_COLORS[name] for name in frac_cfg.TRACK_NAMES]
    assert len(set(frac_colors)) == 6
    assert cli_main.resolve_visualizer_module("fractured_revelation") == "visualizer_default"

    # 3) HarmonyTrack modal progression (F#m9 -> Dmaj7#11 -> Bm9 -> Gmaj7/B -> C#7sus4 -> F#m(add9))
    expected_cycle = ["F#m9", "Dmaj7#11", "Bm9", "Gmaj7/B", "C#7sus4", "F#m(add9)"]
    assert [frac_cfg.HARMONY_TRACK.chord_at(b).name for b in range(1, 7)] == expected_cycle
    assert [frac_cfg.HARMONY_TRACK.chord_at(b).name for b in range(21, 27)] == expected_cycle
    assert [frac_cfg.HARMONY_TRACK.chord_at(b).name for b in range(41, 47)] == expected_cycle
    # Non-scale pitch (C5=72) snaps cleanly into the active F# modal HarmonyTrack
    snapped_c5 = frac_cfg.HARMONY_TRACK.snap_to_harmony(72, bar=4, mode="chord_or_scale")
    assert (snapped_c5 % 12) in frac_cfg.HARMONY_TRACK.chord_at(4).scale_tones

    # 4) Rising 3-bar suspense contour dipping onto unresolved suspension at end of Bar 4
    bar_peaks = [
        max(config.note_to_midi(ev[2]) for ev in frac_patterns.RISING_SUSPENSE_MOTIF if ev[0] == b)
        for b in range(4)
    ]
    assert bar_peaks[0] < bar_peaks[1] < bar_peaks[2]
    last_bar4_note = frac_patterns.RISING_SUSPENSE_MOTIF[-1][2]
    assert last_bar4_note == "G#4"  # Unresolved suspension, not settled F#4
    assert config.note_to_midi(last_bar4_note) < bar_peaks[2]
    assert frac_patterns.ACT5_FINAL_SUSPENSION[-1][2] == "G#4"
    # Act 1 shakuhachi_lead preserves ~45% tense open negative space
    neg_ratio = frac_patterns.act1_negative_space_ratio()
    assert 0.40 <= neg_ratio <= 0.52

    # 5) Act 2 CallResponseSequencer dry alternation is strictly non-overlapping
    shaku_dry, cel_dry = frac_patterns.render_act2_call_response(
        bars=10, start_bar_global=11, apply_reverb=False
    )
    assert shaku_dry.shape == cel_dry.shape == (10 * spb, 2)
    assert float(np.max(np.abs(shaku_dry))) > 0.05
    assert float(np.max(np.abs(cel_dry))) > 0.05
    assert float(np.max(np.abs(shaku_dry) * np.abs(cel_dry))) == 0.0

    # 6) sub_cello_anchor enforces rock-solid mono lows (< 120 Hz) with wide stereo upper cello
    sub_clip = frac_patterns.sub_cello_anchor_loop(bars=4, mode="convergence", start_bar_global=21)
    assert sub_clip.shape == (4 * spb, 2)
    f_sc = np.fft.rfftfreq(sub_clip.shape[0], d=1.0 / frac_cfg.SAMPLE_RATE)
    sc_mid_spec = np.abs(np.fft.rfft(0.5 * (sub_clip[:, 0] + sub_clip[:, 1]))) ** 2
    sc_side_spec = np.abs(np.fft.rfft(0.5 * (sub_clip[:, 0] - sub_clip[:, 1]))) ** 2
    sub_band = f_sc <= 115.0
    cello_band = (f_sc >= 180.0) & (f_sc <= 1600.0)
    assert float(np.sum(sc_side_spec[sub_band])) < float(np.sum(sc_mid_spec[sub_band])) * 1e-4
    assert float(np.sum(sc_side_spec[cello_band])) > float(np.sum(sc_mid_spec[cello_band])) * 0.10

    # 7) Verify representative clips across all 6 layers & 5 Acts
    for clip, bars in (
        (frac_patterns.shakuhachi_act1_10bars(start_bar_global=1), 10),
        (frac_patterns.celesta_act1_10bars(start_bar_global=1), 10),
        (frac_patterns.shakuhachi_act3_convergence_12bars(start_bar_global=21), 12),
        (frac_patterns.celesta_act3_counterpoint_12bars(start_bar_global=21), 12),
        (frac_patterns.horn_strings_act3_12bars(start_bar_global=21), 12),
        (frac_patterns.celesta_act4_fractured_8bars(start_bar_global=33), 8),
        (frac_patterns.shakuhachi_act5_outro_6bars(start_bar_global=41), 6),
        (frac_patterns.modern_pulse_arp_loop(bars=4, mode="pulse", start_bar_global=11), 4),
        (frac_patterns.suspense_perc_fx_loop(bars=4, mode="act2", start_bar_global=11), 4),
        (frac_patterns.suspense_perc_fx_loop(bars=8, mode="act4", start_bar_global=33), 8),
    ):
        assert clip.dtype == np.float32
        assert clip.shape == (bars * spb, 2)
        assert np.isfinite(clip).all()
        assert float(np.max(np.abs(clip))) > 0.015

    # 8) Arrangement map, 5-Act narrative choreography & full player.py telemetry
    fmap = frac_song.build_arrangement_map()
    assert fmap["track_name"] == "fractured_revelation"
    assert fmap["audio_file"] == "master.ogg"
    assert fmap["bpm"] == 92
    assert fmap["total_bars"] == 46
    assert fmap["duration_formatted"] == "02:00"
    assert math.isclose(fmap["duration_seconds"], 120.0005, abs_tol=1e-3)
    assert len(fmap["bars"]) == 46
    assert len(fmap["sections"]) == 5
    assert [(s["name"], s["start_bar"], s["end_bar"]) for s in fmap["sections"]] == [
        ("Act 1: Shock & Silence", 1, 10),
        ("Act 2: Unanswered Questions", 11, 20),
        ("Act 3: Convergence of Truth", 21, 32),
        ("Act 4: Fractured Uncertainty", 33, 40),
        ("Act 5: Hanging on the Edge", 41, 46),
    ]
    assert set(frac_song.ARRANGEMENT_GRID) == set(frac_cfg.TRACK_NAMES)
    assert len(fmap["knob_automations"]) >= 5
    assert len(fmap["turnarounds"]) >= 5
    assert len(fmap["cutouts"]) >= 2

    # Narrative isolation checks: horn withheld Acts 1-2, enters Act 3; pulse silent Act 1 & Bars 45-46
    for b_num in range(1, 21):
        assert fmap["bars"][b_num - 1]["tracks"]["horn_strings_motif"]["active"] is False
    for b_num in range(21, 33):
        tr = fmap["bars"][b_num - 1]["tracks"]
        assert tr["shakuhachi_lead"]["active"] is True
        assert tr["celesta_counter"]["active"] is True
        assert tr["horn_strings_motif"]["active"] is True
    for b_num in list(range(1, 11)) + [45, 46]:
        assert fmap["bars"][b_num - 1]["tracks"]["modern_pulse_arp"]["active"] is False

    assert {ev.kind for ev in player.extract_timeline_events(fmap)} == {
        "automation",
        "cutout",
        "turnaround",
    }
    parsed_fr = cli_main.parse_args(["--track", "fractured_revelation", "--render", "--stems"])
    assert parsed_fr.track == "fractured_revelation"
    assert parsed_fr.render is True
    assert parsed_fr.stems is True


def test_metal_vocal_dsp_and_when_the_ssh_drops_vocal(tmp_path: Path, monkeypatch):
    """Verify process_metal_vocals DSP chain and when_the_ssh_drops_vocal 7-layer track & fallback."""
    sr = config.SAMPLE_RATE

    # 1) process_metal_vocals: exact silence preservation & -38 dBFS noise gate
    silent_in = np.zeros(sr // 2, dtype=np.float32)
    silent_out = synth.process_metal_vocals(silent_in, sr=sr, bpm=172.0)
    assert silent_out.shape == (sr // 2, 2)
    assert silent_out.dtype == np.float32
    assert float(np.max(np.abs(silent_out))) == 0.0

    rng = np.random.default_rng(707)
    floor_noise = (rng.standard_normal(sr) * (10.0 ** (-46.0 / 20.0))).astype(np.float32)
    gated_noise = synth.process_metal_vocals(floor_noise, sr=sr, bpm=172.0)
    assert float(np.max(np.abs(gated_noise))) < 1e-4, "Noise below -38 dBFS must be cleanly gated"

    # 2) process_metal_vocals: non-clipping, HPF rumble removal & stereo widening
    n_vox = sr
    t = np.arange(n_vox, dtype=np.float64) / float(sr)
    rumble = 0.25 * np.sin(2.0 * np.pi * 45.0 * t)
    voice_sig = (
        rumble
        + 0.35 * np.sin(2.0 * np.pi * 240.0 * t)
        + 0.20 * np.sin(2.0 * np.pi * 720.0 * t)
        + 0.10 * np.sin(2.0 * np.pi * 2850.0 * t)
    ).astype(np.float32)
    narrow_out = synth.process_metal_vocals(voice_sig, sr=sr, bpm=172.0, double_width_curve=0.0)
    wide_out = synth.process_metal_vocals(voice_sig, sr=sr, bpm=172.0, double_width_curve=1.0)
    for out in (narrow_out, wide_out):
        assert out.shape == (n_vox, 2)
        assert out.dtype == np.float32
        assert np.isfinite(out).all()
        assert float(np.max(np.abs(out))) <= 0.96, "Processed vocals must not clip"

    narrow_side = float(np.sqrt(np.mean((narrow_out[:, 0] - narrow_out[:, 1]) ** 2)))
    wide_side = float(np.sqrt(np.mean((wide_out[:, 0] - wide_out[:, 1]) ** 2)))
    assert wide_side > narrow_side * 4.0, "Chorus stereo widening must boost L-R side energy"

    # Verify 95 Hz HPF strongly removes 45 Hz rumble relative to 240-3200 Hz vocal energy
    mid_vox = 0.5 * (narrow_out[:, 0] + narrow_out[:, 1])
    spec = np.abs(np.fft.rfft(mid_vox.astype(np.float64))) ** 2
    freqs = np.fft.rfftfreq(n_vox, d=1.0 / float(sr))
    rumble_e = float(np.sum(spec[freqs < 70.0]))
    vocal_e = float(np.sum(spec[(freqs >= 180.0) & (freqs <= 4000.0)]))
    assert vocal_e > rumble_e * 25.0

    # Verify pure-NumPy fallback path when scipy_signal is unavailable
    monkeypatch.setattr(synth, "scipy_signal", None)
    np_out = synth.process_metal_vocals(voice_sig[: sr // 4], sr=sr, bpm=172.0, double_width_curve=0.8)
    assert np_out.shape == (sr // 4, 2)
    assert np.isfinite(np_out).all()
    assert float(np.max(np.abs(np_out))) <= 0.96
    monkeypatch.undo()

    # 3) when_the_ssh_drops_vocal config, registry, dedicated visualizer & player color
    assert ssh_vox_cfg.TRACK_ID == "when_the_ssh_drops_vocal"
    assert ssh_vox_cfg.TRACK_TITLE == "When The SSH Drops (Vocal)"
    assert ssh_vox_cfg.BPM == ssh_cfg.BPM == 172
    assert ssh_vox_cfg.TOTAL_BARS == ssh_cfg.TOTAL_BARS == 152
    assert ssh_vox_cfg.TOTAL_SAMPLES == ssh_cfg.TOTAL_SAMPLES == 9_352_864
    assert len(ssh_vox_cfg.TRACK_NAMES) == 7
    assert "lead_vocals" in ssh_vox_cfg.TRACK_NAMES
    assert "lead_vocals" in player.TRACK_COLORS
    assert (
        cli_main.resolve_visualizer_module("when_the_ssh_drops_vocal")
        == "visualizer_when_the_ssh_drops"
    )

    # 4) Section-automated stereo width curve: tighter in verses, massive in choruses/callouts
    w_curve = ssh_vox_patterns.build_vocal_double_width_curve()
    assert w_curve.shape == (ssh_vox_cfg.TOTAL_SAMPLES,)
    verse_mid = float(w_curve[ssh_vox_cfg.bar_to_sample(24)])
    chorus_mid = float(w_curve[ssh_vox_cfg.bar_to_sample(56)])
    callout_mid = float(w_curve[ssh_vox_cfg.bar_to_sample(118)])
    final_mid = float(w_curve[ssh_vox_cfg.bar_to_sample(135)])
    assert verse_mid < 0.30
    assert chorus_mid >= 0.90
    assert callout_mid >= 0.90
    assert final_mid >= 0.95

    # 5) Safe silent fallback when input/lead_vocals.wav is absent (CI / fresh clone safety)
    missing_wav = tmp_path / "does_not_exist_lead_vocals.wav"
    raw_fb, loaded_raw = ssh_vox_patterns.load_lead_vocals_mono(missing_wav, total_samples=4096)
    assert loaded_raw is False
    assert raw_fb.shape == (4096,)
    assert float(np.max(np.abs(raw_fb))) == 0.0

    proc_fb, loaded_proc = ssh_vox_patterns.render_processed_lead_vocals(
        missing_wav, total_samples=4096
    )
    assert loaded_proc is False
    assert proc_fb.shape == (4096, 2)
    assert float(np.max(np.abs(proc_fb))) == 0.0

    # 6) Vocal-driven sidechain ducking (~2.5-3.5 dB on guitars when vocals active, none when silent)
    n_test = sr
    t_s = np.arange(n_test, dtype=np.float32) / float(sr)
    tone = (0.35 * np.sin(2.0 * np.pi * 330.0 * t_s)).astype(np.float32)
    stereo_tone = np.column_stack((tone, tone))
    base_stems = {name: np.zeros((n_test, 2), dtype=np.float32) for name in ssh_vox_cfg.TRACK_NAMES}
    base_stems["guitar_left"][:] = stereo_tone
    base_stems["guitar_right"][:] = stereo_tone
    base_stems["lead_guitar"][:] = stereo_tone
    base_stems["drums_metal"][:] = stereo_tone

    stems_no_vox, _ = ssh_vox_song.mix_vocal_and_instrumental_stems(base_stems)
    active_stems = {k: v.copy() for k, v in base_stems.items()}
    active_stems["lead_vocals"][sr // 4 : (3 * sr) // 4] = stereo_tone[sr // 4 : (3 * sr) // 4]
    stems_with_vox, _ = ssh_vox_song.mix_vocal_and_instrumental_stems(active_stems)

    sl = slice(sr // 3, (2 * sr) // 3)
    for g_name in ("guitar_left", "guitar_right", "lead_guitar"):
        rms_dry = float(np.sqrt(np.mean(stems_no_vox[g_name][sl] ** 2)))
        rms_ducked = float(np.sqrt(np.mean(stems_with_vox[g_name][sl] ** 2)))
        duck_db = 20.0 * math.log10(rms_ducked / rms_dry)
        assert -3.6 <= duck_db <= -2.2, f"Expected ~2.5-3.5 dB duck on {g_name}, got {duck_db:.2f} dB"

    # 7) Arrangement map & CLI parsing
    vmap = ssh_vox_song.build_arrangement_map()
    assert vmap["track_name"] == "when_the_ssh_drops_vocal"
    assert vmap["title"] == "When The SSH Drops (Vocal)"
    assert vmap["audio_file"] == "master.ogg"
    assert vmap["bpm"] == 172
    assert vmap["total_bars"] == 152
    assert vmap["tracks"] == list(ssh_vox_cfg.TRACK_NAMES)
    assert len(vmap["bars"]) == 152
    assert {ev.kind for ev in player.extract_timeline_events(vmap)} == {
        "automation",
        "cutout",
        "turnaround",
    }
    parsed_sv = cli_main.parse_args(
        ["--track", "when_the_ssh_drops_vocal", "--render", "--stems"]
    )
    assert parsed_sv.track == "when_the_ssh_drops_vocal"
    assert parsed_sv.render is True
    assert parsed_sv.stems is True


def test_when_the_ssh_drops_office_visualizer_storyboard_geometry_and_flickers(monkeypatch):
    """Verify low-poly 3D office visualizer wiring, 152-bar storyboard, geometry & light flickers."""
    # 1) CLI & module wiring for both instrumental and vocal variants
    for tid in ("when_the_ssh_drops", "when_the_ssh_drops_vocal"):
        assert cli_main.resolve_visualizer_module(tid) == "visualizer_when_the_ssh_drops"
        assert cli_main._load_visualizer(tid) is ssh_vis

    cli_preview = ssh_vis._parse_args(
        ["--track", "when_the_ssh_drops", "--preview", "--width", "640", "--height", "480", "--fps", "30"]
    )
    assert cli_preview.track == "when_the_ssh_drops"
    assert cli_preview.preview is True
    assert cli_preview.width == 640 and cli_preview.height == 480 and cli_preview.fps == 30

    cli_export = ssh_vis._parse_args(
        [
            "--track",
            "when_the_ssh_drops_vocal",
            "--render-video",
            "--output",
            "/tmp/test_ssh.mp4",
            "--duration",
            "2.0",
        ]
    )
    assert cli_export.track == "when_the_ssh_drops_vocal"
    assert cli_export.export_video is True
    assert str(cli_export.output) == "/tmp/test_ssh.mp4"
    assert math.isclose(cli_export.duration, 2.0)

    # 2) Office geometry invariants: 10 desks in 2 rows (6 occupied, 4 empty), 4 overhead lights
    assert len(ssh_vis.DESK_LAYOUT) == 10
    assert {d.row for d in ssh_vis.DESK_LAYOUT} == {0, 1}
    assert sum(1 for d in ssh_vis.DESK_LAYOUT if d.occupied) == 6
    assert sum(1 for d in ssh_vis.DESK_LAYOUT if not d.occupied) == 4
    assert len(ssh_vis.CEILING_LIGHTS) == 4
    main_desk = ssh_vis.DESK_LAYOUT[ssh_vis.MAIN_DEV_DESK_IDX]
    light0 = ssh_vis.CEILING_LIGHTS[0]
    assert math.isclose(light0.pos[0], main_desk.x, abs_tol=0.1)
    assert math.isclose(light0.pos[2], main_desk.z, abs_tol=0.1)

    # 3) All 152 bars mapped contiguously across the 6 storyboard beats
    expected_spans = [
        (0, 1, 16),
        (1, 17, 48),
        (2, 49, 72),
        (3, 73, 96),
        (4, 97, 128),
        (5, 129, 152),
    ]
    assert len(ssh_vis.STORYBOARD_BEATS) == 6
    assert [(b.beat_id, b.start_bar, b.end_bar) for b in ssh_vis.STORYBOARD_BEATS] == expected_spans
    for bar_n in range(1, 153):
        beat = ssh_vis.beat_for_bar(bar_n)
        assert beat.start_bar <= bar_n <= beat.end_bar

    # 4) Synthetic 152-bar multi-stem signal verifying solo climax flicker & 3 breakdown flickers
    sr_fast = 240
    fps_fast = 15
    total_sec = ssh_cfg.TOTAL_DURATION_SECONDS
    n_s = int(round(total_sec * sr_fast))
    bar_sec = total_sec / 152.0

    def _pulse_at_bar(buf: np.ndarray, bar_1based: float, width_s: float = 0.25, amp: float = 1.0):
        i0 = max(0, int(round((bar_1based - 1.0) * bar_sec * sr_fast)))
        i1 = min(n_s, i0 + max(8, int(round(width_s * sr_fast))))
        buf[i0:i1] = amp

    master_mono = np.full(n_s, 0.05, dtype=np.float32)
    drums_mono = np.full(n_s, 0.08, dtype=np.float32)
    lead_mono = np.zeros(n_s, dtype=np.float32)
    vox_mono = np.zeros(n_s, dtype=np.float32)

    # Inject lead_guitar climax peak at Bar 92 (inside Bars 88-95)
    _pulse_at_bar(lead_mono, 92.0, width_s=1.2, amp=1.0)
    # Inject 3 heavy breakdown snare/vocal slams in Bars 113-128 (Bars 115.5, 120.5, 125.5)
    for slam_bar in (115.5, 120.5, 125.5):
        _pulse_at_bar(drums_mono, slam_bar, width_s=0.35, amp=1.0)
        _pulse_at_bar(vox_mono, slam_bar, width_s=0.40, amp=1.0)
    # Inject chorus drum bursts in Bars 49-72 for copier paper ejection
    for b_c in range(50, 72, 2):
        _pulse_at_bar(drums_mono, float(b_c), width_s=0.2, amp=0.95)

    amap = ssh_vox_song.build_arrangement_map()
    amap_fast = dict(amap)
    amap_fast["samples_per_bar"] = bar_sec * sr_fast

    audio_data = ssh_vis.extract_office_audio_data(
        master_mono,
        sr_fast,
        amap_fast,
        fps=fps_fast,
        stem_monos={
            "drums_metal": drums_mono,
            "guitar_left": drums_mono * 0.7,
            "guitar_right": drums_mono * 0.7,
            "bass": master_mono,
            "lead_guitar": lead_mono,
            "rage_ambience": master_mono,
            "lead_vocals": vox_mono,
        },
    )
    assert audio_data.has_vocals is True
    assert audio_data.total_bars == 152
    assert np.allclose(audio_data.beat_2x, audio_data.beat_1x * 2.0)

    sim = ssh_vis.simulate_office_events(audio_data)
    assert sim.light_levels.shape == (audio_data.total_frames, 4)

    # Verify Light 0 solo climax flicker triggers inside Bars 88-95 with sharp brightness swings
    solo_ev = next(ev for ev in sim.flicker_events if ev.kind == "solo_climax_flicker")
    assert solo_ev.light_id == 0
    assert 88.0 <= solo_ev.start_bar < solo_ev.end_bar <= 95.0
    solo_mask = (audio_data.bar_float >= solo_ev.start_bar) & (
        audio_data.bar_float <= solo_ev.end_bar
    )
    l0_solo = sim.light_levels[solo_mask, 0]
    assert l0_solo.size >= 6
    assert float(np.max(l0_solo) - np.min(l0_solo)) > 0.65

    # Verify Lights 1, 2, 3 execute 3 distinct sequential flickers inside Bars 113-128
    bd_evs = [ev for ev in sim.flicker_events if ev.kind.startswith("breakdown_slam_")]
    assert len(bd_evs) == 3
    assert [ev.light_id for ev in bd_evs] == [1, 2, 3]
    for ev in bd_evs:
        assert 113.0 <= ev.start_bar < ev.end_bar <= 128.0
        bd_mask = (audio_data.bar_float >= ev.start_bar) & (audio_data.bar_float <= ev.end_bar)
        lv = sim.light_levels[bd_mask, ev.light_id]
        assert lv.size >= 5
        assert float(np.max(lv) - np.min(lv)) > 0.70
    assert bd_evs[0].end_bar < bd_evs[1].start_bar
    assert bd_evs[1].end_bar < bd_evs[2].start_bar

    # Verify copier paper spawns during Chorus 1 (Bars 49-72) & sparks spawn in Breakdown (97-128)
    chorus_frames = np.flatnonzero((audio_data.bar_float >= 52.0) & (audio_data.bar_float <= 70.0))
    bd_frames = np.flatnonzero((audio_data.bar_float >= 99.0) & (audio_data.bar_float <= 125.0))
    assert any(len(sim.paper_frames[int(fi)]) > 0 for fi in chorus_frames)
    assert any(len(sim.spark_frames[int(fi)]) > 0 for fi in bd_frames)

    # 5) Headless initialization & frame rendering across all 6 beats (1x preview & 2x supersampled)
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    monkeypatch.setenv("SDL_AUDIODRIVER", "dummy")
    import pygame  # noqa: E402

    pygame.init()
    try:
        r_prev = ssh_vis.OfficeVisualizerRenderer(
            pygame, audio_data, sim, width=320, height=240, supersample=1
        )
        r_ss2 = ssh_vis.OfficeVisualizerRenderer(
            pygame, audio_data, sim, width=320, height=240, supersample=2
        )
        assert r_ss2.render_w == 640 and r_ss2.render_h == 480

        sample_bars = (4.0, 24.0, 60.0, 92.0, 116.0, 148.0)
        for sb in sample_bars:
            f_idx = int(np.argmin(np.abs(audio_data.bar_float - sb)))
            batch, _, _ = r_prev.build_frame_batch(f_idx)
            assert len(batch.verts) > 400 and len(batch.faces) > 600
            surf = r_prev.render_frame(f_idx)
            assert surf.get_size() == (320, 240)
            arr = pygame.surfarray.array3d(surf)
            assert arr.shape == (320, 240, 3)
            assert float(np.std(arr)) > 8.0

        surf_ss2 = r_ss2.render_frame(int(np.argmin(np.abs(audio_data.bar_float - 92.0))))
        assert surf_ss2.get_size() == (320, 240)
    finally:
        pygame.quit()


def test_skeleton_extended_visualizer_choreography_and_spatial_layout(monkeypatch):
    # 1) Shared-core inheritance & CLI registration (zero code duplication)
    assert cli_main.resolve_visualizer_module("skeleton_extended") == "visualizer_skeleton_extended"
    assert cli_main._load_visualizer("skeleton_extended") is skel_ext_vis
    assert issubclass(skel_ext_vis.SkeletonExtendedRenderer, skel_vis.SkeletonRenderer)

    # Pulled-back camera (~33% farther from hero) & wider FOV than standard skeleton
    assert skel_ext_vis.EXT_CAM_DIST / skel_ext_vis.STD_CAM_DIST >= 1.28
    assert skel_ext_vis.EXT_FOCAL < skel_ext_vis.STD_FOCAL

    # 2) Exact world anchor coordinates & zero fire overlap / limb collision spacing (>= 1.5)
    fire = skel_ext_vis.EXT_FIRE_POS
    hero = skel_ext_vis.EXT_HERO_POS
    mound_l = skel_ext_vis.EXT_MOUND_LEFT_POS
    mound_r = skel_ext_vis.EXT_MOUND_RIGHT_POS
    flank_l = skel_ext_vis.EXT_FLANK_LEFT_POS
    flank_r = skel_ext_vis.EXT_FLANK_RIGHT_POS

    assert np.allclose(fire, [0.0, 0.0, 0.0])
    assert np.allclose(hero, [0.0, 0.0, 2.15])
    assert np.allclose(mound_l, [-2.45, 0.0, 0.55])
    assert np.allclose(mound_r, [2.45, 0.0, 0.55])
    assert np.allclose(flank_l, [-1.65, 0.0, 2.15])
    assert np.allclose(flank_r, [1.65, 0.0, 2.15])

    def _xz_dist(a, b) -> float:
        return math.hypot(float(a[0]) - float(b[0]), float(a[2]) - float(b[2]))

    # Clear grass gap between bonfire (r=0.85) and both dirt mounds (r=0.65)
    min_fire_mound_clearance = skel_ext_vis.EXT_FIRE_RADIUS + skel_ext_vis.EXT_MOUND_RADIUS + 0.8
    assert _xz_dist(mound_l, fire) > min_fire_mound_clearance
    assert _xz_dist(mound_r, fire) > min_fire_mound_clearance
    assert _xz_dist(hero, fire) > skel_ext_vis.EXT_FIRE_RADIUS + 1.0
    assert math.isclose(_xz_dist(flank_l, hero), 1.65, abs_tol=1e-5)
    assert math.isclose(_xz_dist(flank_r, hero), 1.65, abs_tol=1e-5)
    assert _xz_dist(flank_l, flank_r) >= 3.29

    # 3) Sweep full normalized timeline verifying smooth phase transitions & non-clipping paths
    st_solo = skel_ext_vis.evaluate_extended_choreography(0.20)
    st_mound = skel_ext_vis.evaluate_extended_choreography(0.45)
    st_emerge = skel_ext_vis.evaluate_extended_choreography(0.505)
    st_walk = skel_ext_vis.evaluate_extended_choreography(0.555)
    st_trio = skel_ext_vis.evaluate_extended_choreography(0.70)

    assert st_solo.phase == "solo" and st_solo.mound_rise == 0.0 and st_solo.flank_visible is False
    assert (
        st_mound.phase == "mound_rise"
        and 0.0 < st_mound.mound_rise < 1.0
        and st_mound.dirt_speck_intensity > 0.5
        and st_mound.flank_visible is False
    )
    assert (
        st_emerge.phase == "emerge"
        and st_emerge.mound_rise == 1.0
        and st_emerge.flank_visible is True
        and 0.0 < st_emerge.emerge_progress < 1.0
        and np.allclose(st_emerge.left_pos, [-2.45, 0.0, 0.55])
        and np.allclose(st_emerge.right_pos, [2.45, 0.0, 0.55])
    )
    assert (
        st_walk.phase == "walk"
        and st_walk.flank_visible is True
        and -2.45 < st_walk.left_pos[0] < -1.65
        and 0.55 < st_walk.left_pos[2] < 2.15
        and 1.65 < st_walk.right_pos[0] < 2.45
        and 0.55 < st_walk.right_pos[2] < 2.15
    )
    assert (
        st_trio.phase == "trio"
        and st_trio.flank_visible is True
        and np.allclose(st_trio.left_pos, [-1.65, 0.0, 2.15])
        and np.allclose(st_trio.right_pos, [1.65, 0.0, 2.15])
        and math.isclose(st_trio.left_yaw, math.pi, abs_tol=1e-6)
        and math.isclose(st_trio.right_yaw, math.pi, abs_tol=1e-6)
    )

    prev_l = None
    prev_r = None
    for t_n in np.linspace(0.0, 1.0, 1001):
        st = skel_ext_vis.evaluate_extended_choreography(float(t_n))
        if st.flank_visible:
            # Never touch bonfire and always keep >= 1.5 spacing from hero & each other
            assert _xz_dist(st.left_pos, fire) >= skel_ext_vis.EXT_FIRE_RADIUS + 1.2
            assert _xz_dist(st.right_pos, fire) >= skel_ext_vis.EXT_FIRE_RADIUS + 1.2
            assert _xz_dist(st.left_pos, st.hero_pos) >= 1.5
            assert _xz_dist(st.right_pos, st.hero_pos) >= 1.5
            assert _xz_dist(st.left_pos, st.right_pos) >= 3.0
            if prev_l is not None and prev_r is not None:
                assert _xz_dist(st.left_pos, prev_l) < 0.08
                assert _xz_dist(st.right_pos, prev_r) < 0.08
            prev_l = st.left_pos
            prev_r = st.right_pos

    # Verify mirrored trio dance poses share beat bounce & keep inner shoulder rolls compact
    base_p = skel_vis._evaluate_routine(skel_vis.ROUTINE_SIDESTEP, 2.25, 4.5, 0.8, 0.7, 0.6)
    p_hero = skel_ext_vis.compute_trio_pose(base_p, 0, 2.25, 4.5, 0.7, 0.6)
    p_left = skel_ext_vis.compute_trio_pose(base_p, -1, 2.25, 4.5, 0.7, 0.6)
    p_right = skel_ext_vis.compute_trio_pose(base_p, 1, 2.25, 4.5, 0.7, 0.6)
    assert math.isclose(p_hero.hip_y, p_left.hip_y, abs_tol=1e-6)
    assert math.isclose(p_hero.hip_y, p_right.hip_y, abs_tol=1e-6)
    assert abs(p_left.l_sh_roll) <= 0.52 and abs(p_right.r_sh_roll) <= 0.52
    assert math.isclose(p_left.pelvis_yaw, p_right.pelvis_yaw, abs_tol=1e-6)
    assert not math.isclose(p_left.l_sh_pitch, p_left.r_sh_pitch, abs_tol=1e-3)

    # 4) Headless Pygame renderer smoke check across solo -> mound -> emerge -> walk -> trio
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    monkeypatch.setenv("SDL_AUDIODRIVER", "dummy")
    import pygame  # noqa: E402

    amap = skel_ext_song.build_arrangement_map()
    sr_fast = 200
    n_fast = int(round(skel_ext_song.TOTAL_DURATION_SECONDS * sr_fast))
    dummy_master = np.full(n_fast, 0.12, dtype=np.float32)
    dummy_bass = np.full(n_fast, 0.55, dtype=np.float32)
    bar_sec = skel_cfg.SAMPLES_PER_BAR / float(skel_cfg.SAMPLE_RATE)
    for drop_s, drop_e in skel_ext_song.BASS_DROPOUT_RANGES:
        i0 = int(round((drop_s - 1) * bar_sec * sr_fast))
        i1 = int(round(drop_e * bar_sec * sr_fast))
        dummy_bass[i0:i1] = 0.0

    sdata = skel_ext_vis.extract_skeleton_audio_data(
        dummy_master,
        sr_fast,
        amap,
        bass_mono=dummy_bass,
        cowbell_mono=dummy_master,
        drums_mono=dummy_master,
    )
    assert sdata.total_bars == 192
    fsim = skel_ext_vis.simulate_bonfire(sdata)
    # Verify bonfire smolders in Bass Dropout I (Bars 49-64) and erupts in Peak Climax (Bars 129-160)
    f_drop1 = int(round(56.0 * bar_sec * skel_ext_vis.FPS))
    f_climax = int(round(140.0 * bar_sec * skel_ext_vis.FPS))
    assert float(fsim.fire_power[f_drop1]) < float(fsim.fire_power[f_climax]) * 0.55

    pygame.init()
    try:
        renderer = skel_ext_vis.SkeletonExtendedRenderer(pygame, sdata, fsim)
        assert renderer.extended_mode is True

        face_counts: dict[str, int] = {}
        for label, t_norm in (
            ("solo", 0.15),
            ("mound_rise", 0.45),
            ("emerge", 0.51),
            ("walk", 0.555),
            ("trio", 0.72),
        ):
            f_idx = int(round(t_norm * (sdata.total_frames - 1)))
            batch, ch = renderer.build_frame_batch(f_idx)
            assert ch is not None and ch.phase == label
            face_counts[label] = len(batch.faces)
            surf = renderer.render_frame(f_idx)
            assert surf.get_size() == (skel_ext_vis.NATIVE_W, skel_ext_vis.NATIVE_H)
            arr = pygame.surfarray.array3d(surf)
            assert arr.shape == (skel_ext_vis.NATIVE_W, skel_ext_vis.NATIVE_H, 3)
            assert float(np.std(arr)) > 8.0

        # Mounds add geometry over solo; 3 skeletons in trio add substantially more geometry
        assert face_counts["mound_rise"] > face_counts["solo"]
        assert face_counts["trio"] > face_counts["mound_rise"] + 300

        # Verify all 5 key world anchors project comfortably inside the 320x240 frame
        f_trio = int(round(0.72 * (sdata.total_frames - 1)))
        cam_pos, cam_rot = renderer._camera_for_frame(f_trio)
        for anchor in (
            np.array([0.0, 0.8, 0.0], dtype=np.float32),
            np.array([-2.45, 0.25, 0.55], dtype=np.float32),
            np.array([2.45, 0.25, 0.55], dtype=np.float32),
            np.array([-1.65, 1.0, 2.15], dtype=np.float32),
            np.array([0.0, 1.0, 2.15], dtype=np.float32),
            np.array([1.65, 1.0, 2.15], dtype=np.float32),
        ):
            cv = (anchor - cam_pos) @ cam_rot.T
            assert float(cv[2]) > 2.0
            px = (float(cv[0]) / float(cv[2])) * skel_ext_vis.EXT_FOCAL + skel_ext_vis.NATIVE_W * 0.5
            py = -(float(cv[1]) / float(cv[2])) * skel_ext_vis.EXT_FOCAL + skel_ext_vis.NATIVE_H * 0.5
            assert 20.0 <= px <= skel_ext_vis.NATIVE_W - 20.0
            assert 20.0 <= py <= skel_ext_vis.NATIVE_H - 20.0
    finally:
        pygame.quit()


def test_sunset_remastered_coastal_visualizer_headless_and_spectrum(monkeypatch):
    import tracemalloc  # noqa: E402

    # 1) Dedicated CLI registration & video/preview argument contracts
    assert cli_main.resolve_visualizer_module("sunset_remastered") == "visualizer_sunset_remastered"
    assert cli_main._load_visualizer("sunset_remastered") is sunset_rem_vis
    cli_args = cli_main.parse_args(["--track", "sunset_remastered", "--render-video"])
    assert cli_args.track == "sunset_remastered" and cli_args.export_video is True

    vis_args = sunset_rem_vis._parse_args(
        [
            "--render-video",
            "--width",
            "1280",
            "--height",
            "960",
            "--fps",
            "30",
            "--quality",
            "export",
            "--duration",
            "2.0",
        ]
    )
    assert vis_args.export_video is True
    assert vis_args.width == 1280 and vis_args.height == 960
    assert vis_args.fps == 30 and vis_args.quality == "export"

    prev_args = sunset_rem_vis._parse_args(["--preview", "--quality", "preview"])
    assert prev_args.preview is True and prev_args.export_video is False

    # 2) Quality presets: export ocean mesh >= 40,000 tris & static geometry builds cleanly
    p_prev = sunset_rem_vis.get_quality_preset("preview")
    p_exp = sunset_rem_vis.get_quality_preset("export")
    assert p_exp.ocean_triangle_count >= 40000
    assert p_prev.ocean_triangle_count < p_exp.ocean_triangle_count

    dither = sunset_rem_vis.build_bayer_dither_map(240, 320)
    assert dither.shape == (240, 320)
    assert abs(float(np.mean(dither))) < 0.08

    # 3) Multi-band FFT spectrum extraction with contrasting quiet vs rich multi-band frames
    sr_test = 8000
    dur_s = 4.0
    n_s = int(sr_test * dur_s)
    t_s = np.arange(n_s, dtype=np.float32) / float(sr_test)
    # First 2s quiet low hum; last 2s energetic multi-band chord + bright cowbell/hat harmonics
    quiet_sig = 0.03 * np.sin(2.0 * math.pi * 65.0 * t_s)
    loud_sig = (
        0.45 * np.sin(2.0 * math.pi * 70.0 * t_s)
        + 0.35 * np.sin(2.0 * math.pi * 440.0 * t_s)
        + 0.30 * np.sin(2.0 * math.pi * 1320.0 * t_s)
        + 0.28 * np.sin(2.0 * math.pi * 2950.0 * t_s)
    )
    master_mono = np.where(t_s < 2.0, quiet_sig, loud_sig).astype(np.float32)
    amap = sunset_rem_song.build_arrangement_map()
    audio_data = sunset_rem_vis.extract_sunset_audio_data(
        master_mono,
        sr_test,
        amap,
        fps=15,
        stem_monos={"bass": master_mono * 0.6, "cowbell_lead": master_mono * 0.5},
    )
    assert audio_data.spectrum_bands.shape == (audio_data.total_frames, sunset_rem_vis.N_SPECTRUM_BANDS)
    assert np.isfinite(audio_data.spectrum_bands).all()
    assert "bass" in audio_data.loaded_stems and "cowbell_lead" in audio_data.loaded_stems

    f_quiet = int(round(0.8 * audio_data.fps))
    f_loud = int(round(3.1 * audio_data.fps))
    assert float(np.mean(audio_data.spectrum_bands[f_loud])) > (
        float(np.mean(audio_data.spectrum_bands[f_quiet])) + 0.18
    )

    # 4) Headless initialization, high-detail mesh bounds, flat memory, locked camera & ripples
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    monkeypatch.setenv("SDL_AUDIODRIVER", "dummy")
    import pygame  # noqa: E402

    pygame.init()
    tracemalloc.start()
    try:
        r_exp = sunset_rem_vis.SunsetCoastalRenderer(
            pygame, audio_data, width=320, height=240, quality="export"
        )
        assert r_exp.ocean.triangle_count >= 40000
        assert r_exp.static_scene.far_seastacks.faces.shape[0] > 400
        assert r_exp.static_scene.right_headland.faces.shape[0] > 5000
        assert r_exp.static_scene.foreground_beach.faces.shape[0] > 2000
        assert r_exp.total_triangles >= 55000

        # Verify strictly locked-off tripod camera across arbitrary frames (zero drift/shake)
        c0_pos, c0_tgt, c0_rot = r_exp.camera_state_for_frame(0)
        for fi in (1, f_quiet, f_loud, audio_data.total_frames - 1):
            ci_pos, ci_tgt, ci_rot = r_exp.camera_state_for_frame(fi)
            assert np.array_equal(ci_pos, c0_pos)
            assert np.array_equal(ci_tgt, c0_tgt)
            assert np.array_equal(ci_rot, c0_rot)

        # Render quiet vs energetic frame and verify spectrum-locked ripple amplitude jumps cleanly
        surf_q = r_exp.render_frame(f_quiet)
        rip_q = r_exp.last_ripple_rms
        assert surf_q.get_size() == (320, 240)
        arr_q = pygame.surfarray.array3d(surf_q)
        assert arr_q.shape == (320, 240, 3)
        assert float(np.std(arr_q)) > 15.0

        mem_before, _ = tracemalloc.get_traced_memory()
        surf_l = r_exp.render_frame(f_loud)
        rip_l = r_exp.last_ripple_rms
        assert surf_l.get_size() == (320, 240)
        assert rip_l > rip_q * 1.35

        # Memory remains safely bounded & flat across repeated frames (compiled static geometry)
        for fi in range(f_loud, min(audio_data.total_frames, f_loud + 4)):
            r_exp.render_frame(fi)
        mem_after, mem_peak = tracemalloc.get_traced_memory()
        assert (mem_after - mem_before) < 4 * 1024 * 1024
        assert mem_peak < 220 * 1024 * 1024

        # Verify responsive preview preset initializes cleanly too
        r_prev = sunset_rem_vis.SunsetCoastalRenderer(
            pygame, audio_data, width=320, height=240, quality="preview"
        )
        assert r_prev.ocean.triangle_count < r_exp.ocean.triangle_count
        surf_p = r_prev.render_frame(f_loud)
        assert surf_p.get_size() == (320, 240)
    finally:
        tracemalloc.stop()
        pygame.quit()


def test_trackside_farewell_timing_harmony_and_nylon_voice():
    # 1) Exact integer timing: 108 BPM, 81 bars == 180.0000s exact
    assert trackside_cfg.BPM == 108.0
    assert trackside_cfg.SAMPLES_PER_BEAT == 24500
    assert trackside_cfg.SAMPLES_PER_BAR == 98000
    assert trackside_cfg.TOTAL_BARS == 81
    assert trackside_cfg.TOTAL_SAMPLES == 7_938_000
    assert math.isclose(trackside_cfg.TOTAL_DURATION_SECONDS, 180.0, abs_tol=1e-9)
    assert len(trackside_cfg.TRACK_NAMES) == 7
    for layer in trackside_cfg.TRACK_NAMES:
        assert layer in player.TRACK_COLORS

    # 2) Section boundaries & full player.py arrangement_map telemetry
    amap = trackside_song.build_arrangement_map()
    assert amap["audio_file"] == "master.ogg"
    assert amap["total_bars"] == 81
    assert amap["total_samples"] == 7_938_000
    assert len(amap["sections"]) == 6
    expected_spans = ((1, 11), (12, 25), (26, 38), (39, 59), (60, 72), (73, 81))
    assert tuple((s["start_bar"], s["end_bar"]) for s in amap["sections"]) == expected_spans
    for sec in amap["sections"]:
        assert sec["knob_focus"] and sec["scene_morph"] and len(sec["drive_range"]) == 2
    assert len(amap["knob_automations"]) >= 4
    assert len(amap["turnarounds"]) >= 4
    assert len(amap["cutouts"]) >= 2

    # 3) HarmonyTrack transitions cleanly: Yacht-Soul F Major -> D Blues (Section B) -> Open F Outro
    assert trackside_cfg.chord_name_at(1) == "Fmaj7"
    assert trackside_cfg.chord_name_at(2) == "Dm7"
    assert trackside_cfg.chord_name_at(3) == "Bbmaj7"
    assert trackside_cfg.chord_name_at(4) == "Csus4"
    assert trackside_cfg.chord_name_at(39) == "D7#9"
    assert trackside_cfg.chord_name_at(43) == "G9"
    assert trackside_cfg.chord_name_at(47) == "A7#9"
    assert trackside_cfg.chord_name_at(56) == "A7"
    assert trackside_cfg.chord_name_at(59) == "D7"
    assert trackside_cfg.chord_name_at(60) == "Fmaj7"
    assert trackside_cfg.chord_name_at(81) == "F"
    assert set(n[:-1] for n in trackside_cfg.chord_notes_at(81)) == {"F", "C", "A"}

    # 3b) Strictly consonant F Major Pentatonic 4-bar call-and-response hook & Bridge climb
    pent = trackside_patterns.F_MAJOR_PENTATONIC_CLASSES
    assert pent == frozenset({"F", "G", "A", "C", "D"})
    for _, _, note_s, _, _ in trackside_patterns.CORE_PENTATONIC_HOOK:
        assert note_s[:-1] in pent
    for _, _, note_s, _, _ in trackside_patterns.BRASS_RESPONSE_HOOK:
        assert note_s[:-1] in pent
    for events in trackside_patterns.BRIDGE_PENTATONIC_CLIMB.values():
        for _, note_s, _, _ in events:
            assert note_s[:-1] in pent

    # 3c) Archived v1 melody motif integrity
    assert trackside_farewell_v1_melody.ROOT_NOTE == "F"
    assert trackside_farewell_v1_melody.TEMPO_BPM == 108
    assert len(trackside_farewell_v1_melody.RHODES_INTRO_V1) == 11
    assert len(trackside_farewell_v1_melody.SRV_SOLO_ENDING_V1) >= 12
    assert len(trackside_farewell_v1_melody.NYLON_OUTRO_V1) == 8

    # 4) Deterministic classical nylon-string guitar DSP voice in synth.py
    n1 = synth.synth_nylon_guitar(trackside_cfg.freq_of("A3"), duration=0.8, velocity=0.85, seed=7301)
    n2 = synth.synth_nylon_guitar(trackside_cfg.freq_of("A3"), duration=0.8, velocity=0.85, seed=7301)
    assert n1.dtype == np.float32 and n1.ndim == 1
    assert np.array_equal(n1, n2)
    assert 0.35 < float(np.max(np.abs(n1))) <= 1.0
    assert float(np.sqrt(np.mean(n1[-800:] ** 2))) < float(np.sqrt(np.mean(n1[:4000] ** 2))) * 0.5

    # 5) Verify CC-BY-SA-4.0 SPDX headers across track package, archived motif & visualizer
    root = Path(__file__).resolve().parent.parent
    for rel in (
        "tracks/trackside_farewell/__init__.py",
        "tracks/trackside_farewell/config.py",
        "tracks/trackside_farewell/patterns.py",
        "tracks/trackside_farewell/song.py",
        "tracks/motifs/trackside_farewell_v1_melody.py",
        "visualizer_trackside_farewell.py",
    ):
        head = (root / rel).read_text(encoding="utf-8")[:240]
        assert "SPDX-License-Identifier: CC-BY-SA-4.0" in head
        assert "Copyright 2026 Dustin Massop" in head


def test_trackside_farewell_visualizer_headless_and_triangle_budget(monkeypatch):
    # 1) CLI wiring & argument parsing
    assert cli_main.resolve_visualizer_module("trackside_farewell") == "visualizer_trackside_farewell"
    assert cli_main._load_visualizer("trackside_farewell") is trackside_vis
    cli_args = cli_main.parse_args(["--track", "trackside_farewell", "--render-video"])
    assert cli_args.track == "trackside_farewell" and cli_args.export_video is True

    vis_args = trackside_vis._parse_args(["--export-video", "--quality", "export", "--duration", "2.0"])
    assert vis_args.export_video is True and vis_args.quality == "export" and vis_args.duration == 2.0

    # 2) Dynamic time-of-day lighting progression (Sunrise -> Midday -> Golden Hour -> Warm Lit Dusk)
    l_sunrise = trackside_vis.compute_time_of_day_lighting(5.0)
    l_midday = trackside_vis.compute_time_of_day_lighting(105.0, srv_rms=0.9)
    l_golden = trackside_vis.compute_time_of_day_lighting(148.0)
    l_dusk_early = trackside_vis.compute_time_of_day_lighting(164.0, nylon_rms=0.6)
    l_dusk_late = trackside_vis.compute_time_of_day_lighting(172.0, nylon_rms=0.8)
    assert float(l_midday.sun_dir[1]) > float(l_sunrise.sun_dir[1]) > float(l_dusk_late.sun_dir[1])
    assert float(l_golden.sky_hor[0]) > float(l_golden.sky_hor[2]) * 1.4
    assert l_dusk_early.bay_lamp_level > 0.7 and l_dusk_late.bay_lamp_level > 0.7
    assert l_dusk_late.desk_lamp_level > 0.9
    assert trackside_vis.CLOSING_TITLE == "Happy Retirement \u2014 Enjoy the Ride"
    assert trackside_vis.CLOSING_SUBTITLE == "Next Stop: Every Track Day"

    # 2b) Curvature-driven cornering lean physics & minimum 6-8s Section B camera shot holds
    assert trackside_vis.circuit_corner_curvature(0.5, lane_offset=0.0) < -0.02
    for t0, t1, *_ in trackside_vis.SECTION_B_SHOTS:
        assert (t1 - t0) >= 6.0

    # 3) Headless Pygame rendering across all 6 storyboard scenes & triangle budget checks
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    monkeypatch.setenv("SDL_AUDIODRIVER", "dummy")
    import pygame  # noqa: E402

    amap = trackside_song.build_arrangement_map()
    sr_fast = 200
    n_fast = int(round(180.0 * sr_fast))
    t_arr = np.arange(n_fast, dtype=np.float32) / float(sr_fast)
    dummy_sig = (0.28 * np.sin(2.0 * math.pi * 6.0 * t_arr) + 0.14).astype(np.float32)
    adata = trackside_vis.extract_trackside_audio_data(
        dummy_sig,
        sr_fast,
        amap,
        fps=10,
        stem_monos={
            "bass": dummy_sig,
            "drums_groove": dummy_sig,
            "rhodes_keys": dummy_sig,
            "srv_lead_guitar": dummy_sig,
            "nylon_guitar": dummy_sig,
        },
    )
    assert adata.total_frames == 1800
    assert "srv_lead_guitar" in adata.loaded_stems and "nylon_guitar" in adata.loaded_stems

    pygame.init()
    try:
        r_exp = trackside_vis.TracksideFarewellRenderer(
            pygame, adata, width=320, height=240, quality="export"
        )
        r_prev = trackside_vis.TracksideFarewellRenderer(
            pygame, adata, width=320, height=240, quality="preview"
        )
        # Verify export preset stays strictly in the 65,000-90,000 triangle budget across every scene!
        seen_scenes: set[str] = set()
        for ts in (10.0, 40.0, 60.0, 70.0, 80.0, 105.0, 145.0, 175.0):
            fi = int(round(ts * adata.fps))
            surf = r_exp.render_frame(fi)
            seen_scenes.add(r_exp.last_scene_name)
            assert surf.get_size() == (320, 240)
            assert 65_000 <= r_exp.last_triangle_count <= 90_000
            arr = pygame.surfarray.array3d(surf)
            assert float(np.std(arr)) > 10.0

            surf_p = r_prev.render_frame(fi)
            assert surf_p.get_size() == (320, 240)
            assert r_prev.last_triangle_count < r_exp.last_triangle_count * 0.45

        assert seen_scenes == {
            "intro_shop",
            "a1_shop_van",
            "bridge_depart",
            "bridge_transit",
            "bridge_paddock",
            "b_trackside",
            "a2_golden_paddock",
            "c_dusk_farewell",
        }
        # Verify Section B bikes lean inward (positive roll for left-hand corner) & trees stay anchored at base
        f_apex = int(round(105.0 * adata.fps))
        assert float(np.max(r_exp.section_b_kin.bike_lean[:, f_apex])) > 0.25
        assert float(np.min(r_exp.circuit_trees.sway_weight)) == 0.0
        assert float(np.max(r_exp.circuit_trees.sway_weight)) > 0.35
        # Verify paddock bikes & gear stay hidden until canopy reaches >= 85% deployed height
        r_exp.render_frame(int(round(77.0 * adata.fps)))
        tris_early_paddock = r_exp.last_triangle_count
        r_exp.render_frame(int(round(82.0 * adata.fps)))
        assert r_exp.last_triangle_count > tris_early_paddock + 10_000
    finally:
        pygame.quit()


def test_batch6_dsp_groovebox_and_cold_dominion_track():
    sr = config.SAMPLE_RATE
    spb = cold_cfg.SAMPLES_PER_BAR

    # 1) trance_gate_chopper: click-free rapid-fire 1/16, 1/32, 1/16T gating & stereo pan_spread
    n_1bar = spb
    t = np.arange(n_1bar, dtype=np.float32) / float(sr)
    drone = synth.to_stereo(0.45 * np.sin(2.0 * math.pi * 220.0 * t))
    gated_16 = synth.trance_gate_chopper(
        drone,
        spb,
        division="1/16",
        step_mask="x.x.x.x.",
        duty_cycle=0.50,
        fade_ms=2.5,
        pan_spread=0.55,
        depth=1.0,
    )
    gated_32 = synth.trance_gate_chopper(
        drone, spb, division="1/32", step_mask="x.xx", duty_cycle=0.45, fade_ms=2.5, depth=1.0
    )
    gated_16t = synth.trance_gate_chopper(
        drone, spb, division="1/16T", step_mask="x.x", duty_cycle=0.55, fade_ms=2.5, depth=1.0
    )
    for arr in (gated_16, gated_32, gated_16t):
        assert arr.dtype == np.float32
        assert arr.shape == (n_1bar, 2)
        assert np.isfinite(arr).all()
        assert float(np.max(np.abs(arr))) > 0.25
    # Silent step 1 in "x.x.x.x." must be completely gated to 0.0
    st1_s0 = spb // 16 + 150
    st1_s1 = (2 * spb) // 16 - 150
    assert float(np.max(np.abs(gated_16[st1_s0:st1_s1]))) < 1e-6
    # pan_spread creates alternating L/R stereo contrast on active bursts
    assert float(np.max(np.abs(gated_16[:, 0] - gated_16[:, 1]))) > 0.15

    # 2) morphing_synth_voice: deterministic continuous glassy -> saturated rasp + downward bend
    mv1 = synth.morphing_synth_voice(
        cold_cfg.freq_of("D4"),
        duration=0.75,
        pitch_bend_st=-2.0,
        end_drive=3.0,
        bitcrush_mix=0.45,
        seed=6101,
    )
    mv2 = synth.morphing_synth_voice(
        cold_cfg.freq_of("D4"),
        duration=0.75,
        pitch_bend_st=-2.0,
        end_drive=3.0,
        bitcrush_mix=0.45,
        seed=6101,
    )
    assert mv1.dtype == np.float32 and mv1.ndim == 1
    assert np.array_equal(mv1, mv2)
    assert np.isfinite(mv1).all()
    assert 0.25 < float(np.max(np.abs(mv1))) <= 1.0

    # 3) formant_filter_morph: sweeping F1/F2/F3 cavities shifts spectral centroid cleanly
    saw = (2.0 * ((110.0 * t) % 1.0) - 1.0).astype(np.float32) * 0.45
    fm_st = synth.formant_filter_morph(
        synth.to_stereo(saw), start_state="dark", end_state="glass", q_factor=4.8, mix=1.0, curve="linear"
    )
    assert fm_st.dtype == np.float32 and fm_st.shape == (n_1bar, 2) and np.isfinite(fm_st).all()
    q_len = n_1bar // 4
    freqs_q = np.fft.rfftfreq(q_len, d=1.0 / float(sr))
    spec_start = np.abs(np.fft.rfft(fm_st[:q_len, 0]))
    spec_end = np.abs(np.fft.rfft(fm_st[-q_len:, 0]))
    c_start = float(np.sum(freqs_q * spec_start) / max(1e-6, float(np.sum(spec_start))))
    c_end = float(np.sum(freqs_q * spec_end) / max(1e-6, float(np.sum(spec_end))))
    assert c_end > c_start * 1.25 and (c_end - c_start) > 400.0

    # 4) EnvelopeMorphMacro: synchronized 8-bar cutoff/drive/grit/width curves
    macro = groovebox.EnvelopeMorphMacro(
        spb,
        cutoff_range=(320.0, 920.0),
        drive_range=(1.4, 3.2),
        grit_range=(0.05, 0.45),
        width_range=(0.85, 1.40),
    )
    curves = macro.generate(bars=8, shape="tension")
    assert set(curves.keys()) == {"progress", "cutoff_hz", "drive", "bitcrush_grit", "stereo_width"}
    for arr in curves.values():
        assert arr.shape == (8 * spb,) and arr.dtype == np.float32 and np.isfinite(arr).all()
    assert curves["cutoff_hz"][-1] > curves["cutoff_hz"][0] * 2.5
    assert curves["drive"][-1] > curves["drive"][0] * 2.0
    assert curves["bitcrush_grit"][-1] > curves["bitcrush_grit"][0] * 5.0
    assert curves["stereo_width"][-1] > curves["stereo_width"][0] * 1.5
    applied = macro.apply(drone, macro.generate(bars=1, shape="ramp"))
    assert applied.shape == drone.shape and np.isfinite(applied).all()

    # 5) ChopBassSequencer: strictly mono <115 Hz sub, 120-750 Hz mid & explicit dead-stop gate_gap_ms
    seq = groovebox.ChopBassSequencer(spb, default_gate_gap_ms=32.0)
    chop_notes = [
        groovebox.ChopBassNote(0, "D1", 2.0, 1.0, gate_gap_ms=34.0, pitch_snarl_st=-1.5),
        groovebox.ChopBassNote(2, "Eb1", 2.0, 0.95, gate_gap_ms=34.0, drive_start=2.4, drive_end=3.6),
    ]
    sub_b = seq.render_sub(chop_notes, bars=1, mono_stereo=True)
    mid_b = seq.render_mid_growl(chop_notes, bars=1, macro_curves=macro.generate(bars=1, shape="ramp"))
    assert sub_b.shape == (spb, 2) and mid_b.shape == (spb, 2)
    assert np.isfinite(sub_b).all() and np.isfinite(mid_b).all()
    # Sub must be strictly mono (L == R)
    assert np.allclose(sub_b[:, 0], sub_b[:, 1], atol=1e-6)
    # Inter-note dead silence gap right before step 2 must be exact 0.0
    step2_pos = (2 * spb) // 16
    gap_check_start = step2_pos - int(round(0.024 * sr))
    gap_check_end = step2_pos - int(round(0.004 * sr))
    assert float(np.max(np.abs(sub_b[gap_check_start:gap_check_end]))) == 0.0
    assert float(np.max(np.abs(mid_b[gap_check_start:gap_check_end]))) == 0.0

    # 6) cold_dominion timing (138 BPM, 156 bars, ~271.3s), harmony, patterns, mix & arrangement map
    assert cold_cfg.BPM == 138
    assert cold_cfg.SAMPLES_PER_BEAT == 19173
    assert cold_cfg.SAMPLES_PER_BAR == 76692
    assert cold_cfg.TOTAL_BARS == 156
    assert cold_cfg.TOTAL_SAMPLES == 76692 * 156
    assert 271.25 <= cold_cfg.TOTAL_DURATION_SECONDS <= 271.35
    assert len(cold_cfg.TRACK_NAMES) == 6
    for layer in cold_cfg.TRACK_NAMES:
        assert layer in player.TRACK_COLORS
    # Thin obsidian lead sits ~-7 dB below lead drums/bass
    lead_ratio_db = 20.0 * math.log10(
        cold_song.TRACK_MIX_GAINS["thin_obsidian_lead"] / cold_song.TRACK_MIX_GAINS["drums_surgical"]
    )
    assert -8.5 <= lead_ratio_db <= -6.0

    harm = cold_cfg.HARMONY_TRACK
    assert [harm.chord_at(b).name for b in (1, 2, 3, 4)] == [
        "Dm(addb9)",
        "Ebmaj7#11",
        "Bbmaj7",
        "A7sus4(b9)",
    ]

    # Motif contains D4 -> Eb4 -> D4 -> Bb3 -> A3 -> Ab3 -> G3
    motif_notes = [n for _, _, _, n, _, _ in cold_patterns.THIN_OBSIDIAN_MOTIF_A[:7]]
    assert motif_notes == ["D4", "Eb4", "D4", "Bb3", "A3", "Ab3", "G3"]

    d_clip, sc_clip = cold_patterns.drums_surgical_loop(4, mode="drop1")
    p_clip = cold_patterns.perc_industrial_loop(4, mode="drop1")
    s_clip, m_clip = cold_patterns.chop_bass_pair_bars(4, mode="drop1")
    l_clip = cold_patterns.thin_obsidian_lead_loop(8, variant="a")
    g_clip = cold_patterns.gated_resin_pad_loop(4, mode="gate32")
    for arr, exp_bars in (
        (d_clip, 4),
        (sc_clip, 4),
        (p_clip, 4),
        (s_clip, 4),
        (m_clip, 4),
        (l_clip, 8),
        (g_clip, 4),
    ):
        assert arr.dtype == np.float32
        assert arr.shape == (spb * exp_bars, 2)
        assert np.isfinite(arr).all()
        assert float(np.max(np.abs(arr))) > 0.02

    drive_curve = cold_song.build_bass_drive_curve()
    assert drive_curve.shape == (cold_cfg.TOTAL_SAMPLES,)
    assert float(np.min(drive_curve)) >= 1.42 - 1e-5
    assert float(np.max(drive_curve)) <= 1.62 + 1e-5

    amap = cold_song.build_arrangement_map()
    assert amap["track_name"] == "cold_dominion"
    assert amap["audio_file"] == "master.ogg"
    assert amap["total_bars"] == 156
    assert amap["duration_formatted"] == "04:31"
    assert len(amap["sections"]) == 7
    assert tuple((s["start_bar"], s["end_bar"]) for s in amap["sections"]) == (
        (1, 16),
        (17, 32),
        (33, 64),
        (65, 88),
        (89, 120),
        (121, 140),
        (141, 156),
    )
    assert set(cold_song.ARRANGEMENT_GRID) == set(cold_cfg.TRACK_NAMES)


def test_cold_dominion_visualizer_headless_cooldown_and_vhs_glitch(monkeypatch):
    # 1) CLI wiring & visualizer registration
    assert cli_main.resolve_visualizer_module("cold_dominion") == "visualizer_cold_dominion"
    assert cli_main._load_visualizer("cold_dominion") is cold_vis
    cli_args = cli_main.parse_args(["--track", "cold_dominion", "--export-video"])
    assert cli_args.track == "cold_dominion" and cli_args.export_video is True

    # 2) Build synthetic audio with repeated loud snare/gate spikes every 0.5s across 20s
    sr_fast = 4000
    dur_s = 20.0
    n_s = int(sr_fast * dur_s)
    t_s = np.arange(n_s, dtype=np.float32) / float(sr_fast)
    master = (0.18 * np.sin(2.0 * math.pi * 68.0 * t_s)).astype(np.float32)
    drums = np.zeros(n_s, dtype=np.float32)
    pad = np.zeros(n_s, dtype=np.float32)
    bass = (0.35 * np.sin(2.0 * math.pi * 55.0 * t_s)).astype(np.float32)

    # Inject sharp snare & gate peaks every 0.5s so cooldown guard is actively stress-tested
    for hit_idx in range(4, 38):
        p0 = int(hit_idx * 0.5 * sr_fast)
        p1 = min(n_s, p0 + int(0.08 * sr_fast))
        drums[p0:p1] = 0.95
        pad[p0:p1] = 0.90 * np.sin(2.0 * math.pi * 920.0 * t_s[p0:p1])

    amap = cold_song.build_arrangement_map()
    adata = cold_vis.extract_cold_dominion_audio_data(
        master + drums * 0.4 + pad * 0.3,
        sr_fast,
        amap,
        fps=30,
        bass_mono=bass,
        pad_mono=pad,
        drums_mono=drums,
    )
    assert adata.total_frames == 600
    assert set(adata.loaded_stems) == {"bass", "drums_surgical", "gated_resin_pad"}

    # 3) Verify angle-cut cooldown >= 2.0s (strictly >= 2.4s configured) & brief 0.35-0.75s snaps
    assert set(cold_vis.ALT_ANGLE_NAMES) == {
        "wide_castle_gate",
        "front_teeth_macro",
        "cheekbone_three_quarter",
    }
    cuts = cold_vis.plan_camera_cuts(adata)
    assert len(cuts) >= 4
    for prev_cut, next_cut in zip(cuts, cuts[1:]):
        gap_sec = next_cut.start_sec - prev_cut.start_sec
        assert gap_sec >= 2.0, f"Camera cut cooldown violated: {gap_sec:.3f}s"
        assert gap_sec >= cold_vis.MIN_CUT_COOLDOWN_SEC - 1e-4
    for c in cuts:
        dur = c.end_sec - c.start_sec
        assert 0.30 <= dur <= 0.78
        assert c.angle_name in cold_vis.ALT_ANGLE_NAMES

    # 4) Verify dark VHS screen-tearing/glitch post-FX produces visible displacement & zero white flash
    sim = cold_vis.simulate_ash_and_embers(adata)
    assert float(np.max(sim.glitch_intensity)) > 0.35
    assert sim.torch_flicker.shape == (adata.total_frames, 3)
    assert len(sim.smoke_frames) == adata.total_frames

    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    monkeypatch.setenv("SDL_AUDIODRIVER", "dummy")
    import pygame  # noqa: E402

    pygame.init()
    try:
        # Verify sculpted watertight low-poly skull mesh anatomy, proportions & grounding
        skull_data = cold_vis.build_faceted_skull_mesh().compile()
        sv = skull_data["verts"]
        sc = skull_data["colors"]
        assert skull_data["faces"].shape[0] >= 1500
        # Elongated cranium front-to-back & grounded into foreground dirt/ash mound
        x_span = float(sv[:, 0].max() - sv[:, 0].min())
        z_span = float(sv[:, 2].max() - sv[:, 2].min())
        assert z_span / max(1e-5, x_span) >= 1.08
        assert float(sv[:, 1].min()) < -0.05 and float(sv[:, 1].max()) > 0.90
        # Contains dark recessed socket/nasal interior faces and aged bone facets
        dark_cavity_faces = np.all(sc <= np.array([15.0, 15.0, 18.0]), axis=1)
        assert int(np.sum(dark_cavity_faces)) >= 40

        # Verify night-time castle gate environment (ashlar wall, archway voussoirs, torches & rubble)
        castle_data = cold_vis.build_castle_gate_environment().compile()
        cv = castle_data["verts"]
        assert castle_data["faces"].shape[0] >= 800
        # Spans wide curtain wall behind skull, rises to battlements, extends deep into courtyard
        assert float(cv[:, 0].max() - cv[:, 0].min()) >= 14.0
        assert float(cv[:, 1].max()) >= 5.0
        assert float(cv[:, 2].min()) < cold_vis.CASTLE_WALL_Z - 4.0

        renderer = cold_vis.ColdDominionRenderer(pygame, adata, sim, cuts, width=320, height=240)
        assert renderer.static_data["faces"].shape[0] > 3500

        # Verify ALL camera angles (base orbit + every alt preset) stay strictly front/3/4/wide
        # with ZERO behind-the-skull angles, and wide_castle_gate pulls back >= 1.6x base distance
        skull_fwd = cold_vis.skull_forward_direction()
        orbit_dists: list[float] = []
        for fi in range(0, adata.total_frames, 15):
            o_pos, _, _ = renderer._base_orbital_camera(fi)
            vec = o_pos - cold_vis.SKULL_ANCHOR
            dist = float(np.linalg.norm(vec))
            orbit_dists.append(dist)
            assert float(np.dot(vec / dist, skull_fwd)) > 0.45, f"Rear camera detected on orbit frame {fi}"
        avg_orbit_dist = float(np.mean(orbit_dists))

        for preset in cold_vis.ALT_ANGLE_NAMES:
            a_pos, _, _ = renderer._alt_angle_camera(preset, 3.0)
            vec = a_pos - cold_vis.SKULL_ANCHOR
            dist = float(np.linalg.norm(vec))
            assert float(np.dot(vec / dist, skull_fwd)) > 0.45, f"Rear camera detected on preset {preset}"
            if preset == "wide_castle_gate":
                assert dist >= 1.6 * avg_orbit_dist

        # Render orbital frame, alternate cut frame & peak glitch frame
        cut_f = cuts[0].start_frame + 2
        glitch_f = int(np.argmax(sim.glitch_intensity))
        for fi in (0, cut_f, glitch_f):
            # Confirm skull stays cleanly in front of camera near plane (no camera clipping)
            c_pos, c_rot, _ = renderer.camera_for_frame(fi)
            cam_skull_z = ((sv - c_pos) @ c_rot.T)[:, 2]
            assert float(cam_skull_z.min()) > 0.45

            surf = renderer.render_frame(fi)
            assert surf.get_size() == (320, 240)
            arr = pygame.surfarray.array3d(surf)
            assert arr.shape == (320, 240, 3)
            assert float(np.std(arr)) > 8.0
            # Photosensitivity guard: zero bright/white full-screen flash
            assert float(np.mean(arr)) < 115.0
            assert int(np.max(arr)) <= 224

        # Confirm cut frame actually activates an alternate angle
        renderer.render_frame(cut_f)
        assert renderer.last_angle_name == cuts[0].angle_name

        # Confirm VHS post-FX visibly alters pixels via tearing/RGB offset when glitch_level is high
        base_img = np.zeros((240, 320, 3), dtype=np.uint8)
        base_img[:, 120:200, :] = (110, 140, 160)
        glitched_hi = cold_vis.apply_vhs_glitch_postfx(base_img, glitch_level=0.88, frame_idx=42, bass_pulse=0.8)
        assert glitched_hi.shape == base_img.shape
        assert not np.array_equal(glitched_hi, base_img)
        assert int(np.max(glitched_hi)) <= 224
    finally:
        pygame.quit()


def test_batch7_chiptune_dsp_groovebox_and_forest_sprint(monkeypatch):
    sr = config.SAMPLE_RATE
    spb = forest_cfg.SAMPLES_PER_BAR  # 71512 samples/bar @ 148 BPM

    # 1) synth_pulse_duty_lead: 12.5%, 25%, 50% duty cycles, mid-note switching & NumPy fallback
    f_a4 = 440.0
    p_125 = synth.synth_pulse_duty_lead(f_a4, duration=0.35, duty=0.125, vibrato_depth=0.0, seed=7101)
    p_25 = synth.synth_pulse_duty_lead(f_a4, duration=0.35, duty=0.25, vibrato_depth=0.0, seed=7101)
    p_50 = synth.synth_pulse_duty_lead(f_a4, duration=0.35, duty=0.50, vibrato_depth=0.0, seed=7101)
    p_sw = synth.synth_pulse_duty_lead(
        f_a4,
        duration=0.35,
        duty=(0.125, 0.25, 0.50),
        vibrato_depth=0.006,
        seed=7101,
    )
    p_sw2 = synth.synth_pulse_duty_lead(
        f_a4,
        duration=0.35,
        duty=(0.125, 0.25, 0.50),
        vibrato_depth=0.006,
        seed=7101,
    )
    assert np.array_equal(p_sw, p_sw2)
    for arr in (p_125, p_25, p_50, p_sw):
        assert arr.dtype == np.float32 and arr.ndim == 1
        assert np.isfinite(arr).all()
        assert 0.20 < float(np.max(np.abs(arr))) <= 0.97

    # 50% square cancels even harmonics (2nd harmonic @ 880 Hz << 25% & 12.5% pulse)
    mid_s0, mid_s1 = int(0.06 * sr), int(0.28 * sr)
    win = np.hanning(mid_s1 - mid_s0)
    freqs_p = np.fft.rfftfreq(mid_s1 - mid_s0, d=1.0 / float(sr))
    spec_50 = np.abs(np.fft.rfft(p_50[mid_s0:mid_s1] * win))
    spec_25 = np.abs(np.fft.rfft(p_25[mid_s0:mid_s1] * win))
    m_f1 = (freqs_p >= 415.0) & (freqs_p <= 465.0)
    m_f2 = (freqs_p >= 855.0) & (freqs_p <= 905.0)
    h2_ratio_50 = float(np.max(spec_50[m_f2])) / max(1e-6, float(np.max(spec_50[m_f1])))
    h2_ratio_25 = float(np.max(spec_25[m_f2])) / max(1e-6, float(np.max(spec_25[m_f1])))
    assert h2_ratio_50 < 0.08
    assert h2_ratio_25 > 0.35

    # 2) synth_nes_triangle_bass: 16-step quantized 4-bit NES triangle (80%) + 20% mono sub + punch
    f_d2 = forest_cfg.freq_of("D2")
    tb1 = synth.synth_nes_triangle_bass(f_d2, duration=0.35, retro_mix=0.80, punch_semitones=7.0, seed=7201)
    tb2 = synth.synth_nes_triangle_bass(f_d2, duration=0.35, retro_mix=0.80, punch_semitones=7.0, seed=7201)
    assert np.array_equal(tb1, tb2)
    assert tb1.dtype == np.float32 and tb1.ndim == 1 and np.isfinite(tb1).all()
    assert 0.30 < float(np.max(np.abs(tb1))) <= 0.97
    # Pure NumPy fallback (scipy_signal=None) works cleanly for both Batch 7 synths
    monkeypatch.setattr(synth, "scipy_signal", None)
    p_np = synth.synth_pulse_duty_lead(f_a4, duration=0.20, duty=0.125, duty_end=0.50)
    tb_np = synth.synth_nes_triangle_bass(f_d2, duration=0.20, retro_mix=0.80)
    monkeypatch.undo()
    assert np.isfinite(p_np).all() and np.isfinite(tb_np).all()
    assert float(np.max(np.abs(p_np))) > 0.20 and float(np.max(np.abs(tb_np))) > 0.20

    # 3) ChipArpSequencer: rapid 30-60 Hz and 1/32-1/64 chord arps with continuous phase
    arp_hz = groovebox.ChipArpSequencer(spb, rate_hz=50.0, duty=0.25, pattern="up", seed=7301)
    arp_div = groovebox.ChipArpSequencer(spb, division="1/64", duty=0.125, pattern="up_down", seed=7301)
    chord_buf = arp_hz.render_chord(("D5", "F#5", "A5"), duration_samples=spb)
    prog_buf = arp_div.render_progression(forest_cfg.HARMONY_TRACK, bars=4, start_bar=1, octave=5)
    assert chord_buf.shape == (spb, 2) and chord_buf.dtype == np.float32 and np.isfinite(chord_buf).all()
    assert prog_buf.shape == (4 * spb, 2) and prog_buf.dtype == np.float32 and np.isfinite(prog_buf).all()
    assert float(np.max(np.abs(chord_buf))) > 0.20
    assert float(np.max(np.abs(prog_buf))) > 0.20

    # 4) ChiptuneCounterpointEngine: 3 interlocking voices locked to HarmonyTrack, 3rds/6ths & rest answers
    cp_engine = groovebox.ChiptuneCounterpointEngine(
        spb, forest_cfg.HARMONY_TRACK, lead_duty=0.25, counter_duty=0.50, arp_duty=0.125, arp_rate_hz=45.0
    )
    sample_lead = [
        groovebox.ChipNoteEvent(0.0, "D5", 2.0, 0.95, 0.25),
        groovebox.ChipNoteEvent(2.0, "F#5", 2.0, 0.95, 0.25),
        groovebox.ChipNoteEvent(4.0, "A5", 2.0, 1.00, 0.50),
        # Steps 6..15 intentionally open rest so counter_harmony answers cleanly!
    ]
    planned = cp_engine.plan_voices(sample_lead, bars=1, start_bar=1, answer_in_rests=True, harmonize_lead=True)
    assert len(planned["lead"]) == 3
    assert len(planned["counter"]) >= 4
    # Counter-melody contains both harmonized notes on lead steps and answering notes in rest (>= step 6)
    lead_steps = {ev.step: int(ev.note) for ev in planned["lead"]}
    rest_answers = [ev for ev in planned["counter"] if ev.step >= 6.0]
    assert len(rest_answers) >= 2
    for cev in planned["counter"]:
        # Every counter note snaps cleanly to bar 1 D-major harmony and avoids semitone/tritone clashes
        assert (int(cev.note) % 12) in forest_cfg.HARMONY_TRACK.chord_at(1).scale_tones
        if cev.step in lead_steps:
            iv = abs(int(cev.note) - lead_steps[cev.step]) % 12
            assert iv not in (0, 1, 6, 11)
            assert iv in (3, 4, 8, 9)  # Consonant diatonic 3rd or 6th

    rendered_cp = cp_engine.render(sample_lead, bars=2, start_bar=1)
    assert set(rendered_cp.keys()) == {"lead", "counter", "arp", "mix"}
    for arr in rendered_cp.values():
        assert arr.shape == (2 * spb, 2) and arr.dtype == np.float32 and np.isfinite(arr).all()
        assert float(np.max(np.abs(arr))) > 0.08

    # 5) forest_sprint track specs: 148 BPM, 76 bars (~123.24s / 02:03, within 1:40-2:20), D Major
    assert forest_cfg.TRACK_ID == "forest_sprint"
    assert forest_cfg.BPM == 148
    assert forest_cfg.SAMPLES_PER_BEAT == 17878
    assert forest_cfg.SAMPLES_PER_BAR == 71512
    assert forest_cfg.TOTAL_BARS == 76
    assert forest_cfg.TOTAL_SAMPLES == 71512 * 76
    assert 100.0 <= forest_cfg.TOTAL_DURATION_SECONDS <= 140.0
    assert math.isclose(forest_cfg.TOTAL_DURATION_SECONDS, 123.2406, abs_tol=1e-2)
    assert len(forest_cfg.TRACK_NAMES) == 6
    fs_colors = [player.TRACK_COLORS[name] for name in forest_cfg.TRACK_NAMES]
    assert len(set(fs_colors)) == 6

    # Harmony progression: D -> A/C# -> Bm7 -> Gmaj7 -> Em7 -> A7sus4, Bar 76 resolves on D
    assert [forest_cfg.HARMONY_TRACK.chord_at(b).name for b in range(1, 7)] == [
        "D",
        "A/C#",
        "Bm7",
        "Gmaj7",
        "Em7",
        "A7sus4",
    ]
    assert forest_cfg.HARMONY_TRACK.chord_at(76).name == "D"

    # Archived v1 & v2 motif integrity under tracks/motifs/
    assert forest_sprint_v1_melody.ROOT_NOTE == "D"
    assert forest_sprint_v1_melody.TEMPO_BPM == 148
    assert len(forest_sprint_v1_melody.MAIN_HOOK_V1_A) >= 40
    assert len(forest_sprint_v1_melody.CANOPY_HOOK_V1_B) >= 40
    assert len(forest_sprint_v1_melody.BREAKDOWN_ECHO_V1) >= 12
    assert len(forest_sprint_v1_melody.OVERDRIVE_CADENCE_V1) >= 40

    assert forest_sprint_v2_melody.ROOT_NOTE == "D"
    assert forest_sprint_v2_melody.TEMPO_BPM == 148
    assert len(forest_sprint_v2_melody.MAIN_HOOK_V2_A) >= 24
    assert len(forest_sprint_v2_melody.CANOPY_HOOK_V2_B) >= 24
    assert len(forest_sprint_v2_melody.BREAKDOWN_ECHO_V2) >= 12
    assert len(forest_sprint_v2_melody.OVERDRIVE_CADENCE_V2) >= 24

    assert forest_sprint_v3_melody.ROOT_NOTE == "D"
    assert forest_sprint_v3_melody.TEMPO_BPM == 148
    assert len(forest_sprint_v3_melody.MAIN_HOOK_V3_A) >= 24
    assert len(forest_sprint_v3_melody.CANOPY_HOOK_V3_B) >= 24
    assert len(forest_sprint_v3_melody.BREAKDOWN_3B_LYRICAL_V3) >= 20
    assert len(forest_sprint_v3_melody.BREAKDOWN_ECHO_V3) >= 20
    assert len(forest_sprint_v3_melody.OVERDRIVE_CADENCE_V3) >= 24

    # Strictly diatonic pure D Major (D, E, F#, G, A, B, C# — zero C natural or chromatic clashes)
    d_major_pcs = {2, 4, 6, 7, 9, 11, 1}
    for hook in (
        forest_patterns.MAIN_HOOK_A,
        forest_patterns.CANOPY_HOOK_B,
        forest_patterns.BREAKDOWN_ECHO_HOOK,
        forest_patterns.OVERDRIVE_CADENCE_8BAR,
        forest_patterns.SUMMIT_FINALE_8BAR,
        forest_patterns.VICTORY_FANFARE_4BAR,
    ):
        for _, note_name, _, _, _, slide_from in hook:
            assert (config.note_to_midi(note_name) % 12) in d_major_pcs, f"Non-D-Major note: {note_name}"
            if slide_from is not None:
                assert (config.note_to_midi(slide_from) % 12) in d_major_pcs

    # Bars 65-72 Summit Finale & Bars 73-76 Victory Fanfare differ melodically from Bars 57-64,
    # climb to B5/D6 w/ 16th turnarounds on Bars 66/68/70/72 & heroic G5->A5->B5->C#6->D6 cadence
    assert forest_patterns.SUMMIT_FINALE_8BAR != forest_patterns.CANOPY_HOOK_B
    fin_notes = {n for _, n, _, _, _, _ in forest_patterns.SUMMIT_FINALE_8BAR}
    assert "B5" in fin_notes and "D6" in fin_notes
    fin_steps = {st for st, _, dur, _, _, _ in forest_patterns.SUMMIT_FINALE_8BAR if dur <= 1.05}
    for turn_bar_end in (28.0, 60.0, 92.0, 124.0):
        assert {turn_bar_end + k for k in range(4)}.issubset(fin_steps)
    vic_downbeats = [
        n for st, n, _, _, _, _ in forest_patterns.VICTORY_FANFARE_4BAR if st in (0.0, 16.0, 32.0, 40.0, 48.0)
    ]
    assert vic_downbeats == ["G5", "A5", "B5", "C#6", "D6"]
    assert any(st == 56.0 and n == "D6" and dur >= 7.0 for st, n, dur, _, _, _ in forest_patterns.VICTORY_FANFARE_4BAR)
    assert {n for st, n, dur, _ in forest_patterns.VICTORY_FANFARE_COUNTER_4BAR if st == 56.0 and dur >= 7.0} == {
        "F#5",
        "A5",
    }
    # Zero half-step rubs between lead & counter across dedicated Bars 65-72 and Bars 73-76 finale
    for lead_pat, ctr_pat in (
        (forest_patterns.SUMMIT_FINALE_8BAR, forest_patterns.SUMMIT_FINALE_COUNTER_8BAR),
        (forest_patterns.VICTORY_FANFARE_4BAR, forest_patterns.VICTORY_FANFARE_COUNTER_4BAR),
    ):
        l_spans = [(st, st + dur, config.note_to_midi(n)) for st, n, dur, _, _, _ in lead_pat]
        for c_st, c_n, c_dur, _ in ctr_pat:
            cm = config.note_to_midi(c_n)
            assert (cm % 12) in d_major_pcs
            for l0, l1, lm in l_spans:
                if l0 < (c_st + c_dur) - 1e-4 and l1 > c_st + 1e-4:
                    assert abs(cm - lm) % 12 not in (1, 11)

    # Verify v3 "Breezy Sunlit Stage" Call/Response, Second Half & Canopy Chorus arcs
    call_notes = [n for st, n, _, _, _, _ in forest_patterns.MAIN_HOOK_A if st < 32.0]
    resp_notes = [n for st, n, _, _, _, _ in forest_patterns.MAIN_HOOK_A if 32.0 <= st < 64.0]
    second_notes = [n for st, n, _, _, _, _ in forest_patterns.MAIN_HOOK_A if 64.0 <= st < 96.0]
    chorus_notes = [n for st, n, _, _, _, _ in forest_patterns.CANOPY_HOOK_B if st < 64.0]
    assert call_notes[:7] == ["A4", "D5", "F#5", "E5", "D5", "B4", "D5"]
    assert resp_notes == ["E5", "F#5", "A5", "F#5", "E5", "D5"]
    assert second_notes[:7] == ["B4", "D5", "G5", "F#5", "E5", "C#5", "D5"]
    assert chorus_notes == [
        "D5",
        "F#5",
        "A5",
        "B5",
        "A5",
        "F#5",
        "G5",
        "A5",
        "B5",
        "A5",
        "F#5",
        "E5",
        "F#5",
        "D5",
    ]
    # Stage 3B lyrical lower-octave preview sits below C5 on average and stays strictly diatonic
    bd_3b_midis = [config.note_to_midi(n) for _, n, _, _ in forest_patterns.BREAKDOWN_3B_LYRICAL_PREVIEW]
    assert all((m % 12) in d_major_pcs for m in bd_3b_midis)
    assert float(np.mean(bd_3b_midis)) < 68.5

    # Every counter_harmony note is strictly a chord tone (3rd/5th/octave) w/ zero half-step rubs
    chord_allowed_pcs = {
        cname: {config.note_to_midi(n) % 12 for n in notes}
        for cname, notes in forest_patterns.CHORD_COUNTER_VOICINGS.items()
    }
    for var_name, raw_h, sb in (
        ("sprint", forest_patterns.MAIN_HOOK_A, 1),
        ("canopy", forest_patterns.CANOPY_HOOK_B, 17),
        ("breakdown_3b", forest_patterns.BREAKDOWN_ECHO_HOOK, 41),
        ("breakdown_3c", forest_patterns.BREAKDOWN_ECHO_HOOK, 49),
        ("overdrive", forest_patterns.CANOPY_HOOK_B, 57),
        ("cadence", forest_patterns.OVERDRIVE_CADENCE_8BAR, 69),
    ):
        c_evs = forest_patterns.build_counter_harmony_events(raw_h, variant=var_name, start_bar=sb)
        assert len(c_evs) >= 16
        lead_spans = [(st, st + dur, config.note_to_midi(n)) for st, n, dur, _, _, _ in raw_h]
        for cev in c_evs:
            c_midi = config.note_to_midi(str(cev.note))
            assert (c_midi % 12) in d_major_pcs
            bar_i = sb + (int(cev.step) // 16)
            cname = forest_cfg.HARMONY_TRACK.chord_at(bar_i).name
            assert (c_midi % 12) in chord_allowed_pcs[cname], f"{cev.note} not chord tone of {cname}"
            c0, c1 = cev.step, cev.step + cev.duration_steps
            for l0, l1, lm in lead_spans:
                if l0 < c1 - 1e-4 and l1 > c0 + 1e-4:
                    assert abs(c_midi - lm) % 12 not in (1, 11), (
                        f"Half-step rub between counter {cev.note} and lead midi {lm} at step {c0}"
                    )

    # Verify pattern clips, strict mono triangle bass & 3-stage layered breakdown build
    d_spr, sc_spr = forest_patterns.drums_chip_loop(8, mode="sprint")
    d_bd_3a, sc_bd_3a = forest_patterns.drums_chip_loop(8, mode="breakdown_3a")
    d_bd_3b, sc_bd_3b = forest_patterns.drums_chip_loop(8, mode="breakdown_3b")
    d_bd_3c, sc_bd_3c = forest_patterns.drums_chip_loop(8, mode="breakdown_3c")
    d_fill = forest_patterns.make_breakdown_exit_fill_1bar()
    b_spr = forest_patterns.triangle_bass_loop(8, mode="sprint")
    b_bd_3a = forest_patterns.triangle_bass_loop(8, mode="breakdown_3a")
    b_bd_3b = forest_patterns.triangle_bass_loop(8, mode="breakdown_3b")
    b_bd_3c = forest_patterns.triangle_bass_loop(8, mode="breakdown_3c")
    l_spr, c_spr, a_spr = forest_patterns.render_counterpoint_8bars(variant="sprint", start_bar=1)
    _, _, a_bd_3a = forest_patterns.render_counterpoint_8bars(variant="breakdown_3a", start_bar=33)
    _, c_bd_3b, _ = forest_patterns.render_counterpoint_8bars(variant="breakdown_3b", start_bar=41)
    l_bd_3c, _, _ = forest_patterns.render_counterpoint_8bars(variant="breakdown_3c", start_bar=49)
    l_over, c_over, _ = forest_patterns.render_counterpoint_8bars(variant="overdrive", start_bar=57)
    l_fin, c_fin, a_fin = forest_patterns.render_summit_finale_8bars(start_bar=65)
    l_vic, c_vic, a_vic = forest_patterns.render_victory_fanfare_4bars(start_bar=73)
    pad_w = forest_patterns.modern_pad_glow_loop(8, mode="warm")

    assert not np.allclose(l_over, l_fin)
    assert not np.allclose(c_over, c_fin)
    assert float(np.max(np.abs(sc_spr))) > 0.40
    assert float(np.max(np.abs(sc_bd_3a))) == 0.0  # Zero heavy kick triggers in Stage 3A minimal core
    assert float(np.max(np.abs(sc_bd_3b))) > 0.05  # Light filtered kick pulse enters in Stage 3B
    assert float(np.max(np.abs(sc_bd_3c))) > 0.10  # Rising drum build in Stage 3C
    assert np.allclose(b_spr[:, 0], b_spr[:, 1], atol=1e-6)  # Strictly mono NES triangle bass
    assert np.allclose(b_bd_3a[:, 0], b_bd_3a[:, 1], atol=1e-6)

    for arr, exp_bars in (
        (d_spr, 8),
        (d_bd_3a, 8),
        (d_bd_3b, 8),
        (d_bd_3c, 8),
        (d_fill, 1),
        (b_spr, 8),
        (b_bd_3a, 8),
        (b_bd_3b, 8),
        (b_bd_3c, 8),
        (l_spr, 8),
        (c_spr, 8),
        (a_spr, 8),
        (a_bd_3a, 8),
        (c_bd_3b, 8),
        (l_bd_3c, 8),
        (l_fin, 8),
        (c_fin, 8),
        (a_fin, 8),
        (l_vic, 4),
        (c_vic, 4),
        (a_vic, 4),
        (pad_w, 8),
    ):
        assert arr.dtype == np.float32
        assert arr.shape == (spb * exp_bars, 2)
        assert np.isfinite(arr).all()
        assert float(np.max(np.abs(arr))) > 0.02

    # Arrangement map: 6 stages spanning 76 bars (~02:03) with 3-stage breakdown (33-56) & Bar 57 return
    amap = forest_song.build_arrangement_map()
    assert amap["track_name"] == "forest_sprint"
    assert amap["audio_file"] == "master.ogg"
    assert amap["bpm"] == 148
    assert amap["total_bars"] == 76
    assert amap["duration_formatted"] == "02:03"
    assert len(amap["bars"]) == 76
    assert len(amap["sections"]) == 6
    assert tuple((s["start_bar"], s["end_bar"]) for s in amap["sections"]) == (
        (1, 16),
        (17, 32),
        (33, 40),
        (41, 48),
        (49, 56),
        (57, 76),
    )
    assert set(forest_song.ARRANGEMENT_GRID) == set(forest_cfg.TRACK_NAMES)
    # Bar 1 Beat 1 starts immediately at full speed (drums, bass, lead, counter all active)
    bar1_tr = amap["bars"][0]["tracks"]
    for active_layer in ("drums_chip", "triangle_bass", "lead_pulse", "counter_harmony"):
        assert bar1_tr[active_layer]["active"] is True
        assert bar1_tr[active_layer]["gain_start"] >= 0.90
    # 3-Stage Breakdown progressive layering:
    # Stage 3A (Bar 33): stripped to bouncy bass + ticks/hats + chimes (lead, counter, pad off)
    bar33_tr = amap["bars"][32]["tracks"]
    assert bar33_tr["drums_chip"]["clip"] == "drums_bd_3a"
    assert bar33_tr["triangle_bass"]["clip"] == "bass_bd_3a"
    assert bar33_tr["chip_arp_sparkle"]["clip"] == "arp_bd_3a"
    assert bar33_tr["lead_pulse"]["active"] is False
    assert bar33_tr["counter_harmony"]["active"] is False
    assert bar33_tr["modern_pad_glow"]["active"] is False
    # Stage 3B (Bar 41): counter_harmony & modern_pad_glow enter while lead_pulse still rests
    bar41_tr = amap["bars"][40]["tracks"]
    assert bar41_tr["drums_chip"]["clip"] == "drums_bd_3b"
    assert bar41_tr["counter_harmony"]["active"] is True
    assert bar41_tr["modern_pad_glow"]["active"] is True
    assert bar41_tr["lead_pulse"]["active"] is False
    # Stage 3C (Bar 49): rising lead_pulse enters alongside accelerating snare build
    bar49_tr = amap["bars"][48]["tracks"]
    assert bar49_tr["drums_chip"]["clip"] == "drums_bd_3c"
    assert bar49_tr["lead_pulse"]["active"] is True
    # Stage 4 (Bar 57): slams straight back to full speed with all 6 layers active
    bar57_tr = amap["bars"][56]["tracks"]
    for layer_name in forest_cfg.TRACK_NAMES:
        assert bar57_tr[layer_name]["active"] is True
    assert bar57_tr["drums_chip"]["clip"] == "drums_overdrive"
    assert bar57_tr["triangle_bass"]["clip"] == "bass_overdrive"
    assert bar57_tr["lead_pulse"]["clip"] == "lead_overdrive"
    assert amap["bars"][63]["tracks"]["lead_pulse"]["clip"] == "lead_overdrive"
    # Dedicated Bars 65-72 Summit Finale & Bars 73-76 Victory Fanfare clips
    assert amap["bars"][64]["tracks"]["lead_pulse"]["clip"] == "lead_summit_finale"
    assert amap["bars"][64]["tracks"]["counter_harmony"]["clip"] == "counter_summit_finale"
    assert amap["bars"][72]["tracks"]["lead_pulse"]["clip"] == "lead_victory_fanfare"
    assert amap["bars"][72]["tracks"]["counter_harmony"]["clip"] == "counter_victory_fanfare"
    assert amap["bars"][75]["tracks"]["lead_pulse"]["clip"] == "lead_victory_fanfare"
    assert {ev.kind for ev in player.extract_timeline_events(amap)} == {
        "automation",
        "cutout",
        "turnaround",
    }


def test_forest_sprint_visualizer_headless_parallax_sprites(monkeypatch):
    # 1) CLI wiring & visualizer registration
    assert cli_main.resolve_visualizer_module("forest_sprint") == "visualizer_forest_sprint"
    assert cli_main._load_visualizer("forest_sprint") is forest_vis
    cli_args = cli_main.parse_args(["--track", "forest_sprint", "--render", "--stems", "--export-video"])
    assert cli_args.track == "forest_sprint"
    assert cli_args.render is True and cli_args.stems is True and cli_args.export_video is True

    # 2) Build synthetic audio spanning full-speed & 3-stage breakdown timestamps to test pacing + spawns
    amap = forest_song.build_arrangement_map()
    sr_fast = 4000
    dur_s = 120.0  # Covers Bars 1..74 (includes Stage 1/2 sprint, Bars 33-56 breakdown @ ~52-91s & Stage 4)
    n_s = int(sr_fast * dur_s)
    t_s = np.arange(n_s, dtype=np.float32) / float(sr_fast)
    master = (0.20 * np.sin(2.0 * math.pi * 110.0 * t_s)).astype(np.float32)
    bass = (0.35 * np.sin(2.0 * math.pi * 73.4 * t_s)).astype(np.float32)
    drums = np.zeros(n_s, dtype=np.float32)
    lead = np.zeros(n_s, dtype=np.float32)
    arp = (0.45 * np.sin(2.0 * math.pi * 1760.0 * t_s)).astype(np.float32)

    # Inject sharp snare & lead transients every 0.8s so startled birds trigger deterministically
    for idx in range(2, 145):
        p0 = int(idx * 0.8 * sr_fast)
        p1 = min(n_s, p0 + int(0.06 * sr_fast))
        drums[p0:p1] = 0.92
        lead[p0:p1] = 0.85 * np.sin(2.0 * math.pi * 880.0 * t_s[p0:p1])

    adata = forest_vis.extract_forest_audio_data(
        master + drums * 0.35 + arp * 0.25,
        sr_fast,
        amap,
        fps=30,
        bass_mono=bass,
        lead_mono=lead,
        arp_mono=arp,
        drums_mono=drums,
    )
    assert adata.total_frames == 3600
    assert set(adata.loaded_stems) == {"bass", "drums_chip", "lead_pulse", "chip_arp_sparkle"}

    sim = forest_vis.simulate_forest_world(adata)
    # 7-layer parallax depth speed multipliers (strictly increasing distant->near terrestrial order)
    assert (
        forest_vis.PARALLAX_CLOUD_SPEED,
        forest_vis.PARALLAX_MOUNTAIN_SPEED,
        forest_vis.PARALLAX_FAR_FOREST_SPEED,
        forest_vis.PARALLAX_MID_FAR_TREE_SPEED,
        forest_vis.PARALLAX_FORE_TREE_SPEED,
        forest_vis.PARALLAX_PATH_SPEED,
        forest_vis.PARALLAX_NEAR_TREE_SPEED,
    ) == (0.12, 0.06, 0.22, 0.45, 0.85, 1.00, 1.35)
    assert (
        forest_vis.PARALLAX_MOUNTAIN_SPEED
        <= 0.08
        < forest_vis.PARALLAX_FAR_FOREST_SPEED
        <= 0.25
        < forest_vis.PARALLAX_MID_FAR_TREE_SPEED
        < forest_vis.PARALLAX_FORE_TREE_SPEED
        < forest_vis.PARALLAX_PATH_SPEED
        < forest_vis.PARALLAX_NEAR_TREE_SPEED
    )
    # Sparse mid-far lone tree spacing (190-260 px) & crown top heights (y = 95..115)
    mf_xs = sorted(t[0] for t in forest_vis.MID_FAR_LONE_TREES)
    mf_gaps = [mf_xs[i + 1] - mf_xs[i] for i in range(len(mf_xs) - 1)] + [
        (mf_xs[0] + forest_vis.MID_FAR_TILE_W) - mf_xs[-1]
    ]
    assert all(190 <= g <= 260 for g in mf_gaps)
    assert all(95 <= t[2] <= 115 for t in forest_vis.MID_FAR_LONE_TREES)
    # Near-camera framing tree spacing (260-340 px)
    nc_xs = sorted(t[0] for t in forest_vis.NEAR_CAMERA_TREES)
    nc_gaps = [nc_xs[i + 1] - nc_xs[i] for i in range(len(nc_xs) - 1)] + [
        (nc_xs[0] + forest_vis.NEAR_TREE_TILE_W) - nc_xs[-1]
    ]
    assert all(260 <= g <= 340 for g in nc_gaps)
    # All 3 independent per-layer bird spawners trigger deterministically
    assert sim.total_mid_far_birds_spawned >= 10
    assert sim.total_trailside_birds_spawned >= 15
    assert sim.total_near_birds_spawned >= 8
    assert sim.total_birds_spawned == (
        sim.total_mid_far_birds_spawned
        + sim.total_trailside_birds_spawned
        + sim.total_near_birds_spawned
    )
    # Falling leaf count remains reduced by 80% (0.20x spawn scale & MAX_ACTIVE_LEAVES <= 5 active cap)
    assert math.isclose(forest_vis.LEAF_SPAWN_SCALE, 0.20, abs_tol=1e-6)
    assert forest_vis.MAX_ACTIVE_LEAVES == 5
    max_concurrent_leaves = max(len(frame_leaves) for frame_leaves in sim.leaves_by_frame)
    assert 0 < sim.total_leaves_spawned <= 180
    assert 1 <= max_concurrent_leaves <= forest_vis.MAX_ACTIVE_LEAVES
    # Full-speed scroll delta (t=10s) must be noticeably brisker than breakdown stroll (t=65s, Bars 33-56)
    f_sprint = 10 * 30
    f_break = 65 * 30
    assert float(adata.breakdown_mask[f_sprint]) < 0.05
    assert float(adata.breakdown_mask[f_break]) > 0.95
    v_sprint = float(sim.scroll_x[f_sprint + 30] - sim.scroll_x[f_sprint])
    v_break = float(sim.scroll_x[f_break + 30] - sim.scroll_x[f_break])
    assert v_sprint > v_break * 2.0

    # 3) Headless Pygame smoke check: 320x240 native canvas, 6-frame articulated sprite, nearest-neighbor upscale
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    monkeypatch.setenv("SDL_AUDIODRIVER", "dummy")
    import pygame  # noqa: E402

    pygame.init()
    try:
        assert forest_vis.NUM_CHAR_FRAMES == 6
        assert tuple(p.name for p in forest_vis.CHARACTER_CYCLE_POSES) == (
            "contact_r",
            "passing_r",
            "push_off_r",
            "contact_l",
            "passing_l",
            "push_off_l",
        )
        # Passing frames raise head/shoulders by 1 px; extended frames stay grounded at 0
        assert [p.head_rise for p in forest_vis.CHARACTER_CYCLE_POSES] == [0, -1, 0, 0, -1, 0]
        # Stride phase advances proportionally to horizontal ground scroll speed
        expected_phase = (sim.scroll_x[f_sprint] / forest_vis.STRIDE_CYCLE_PX) * 6.0 % 6.0
        assert math.isclose(float(sim.stride_phase[f_sprint]), expected_phase, abs_tol=1e-4)

        char_sprint = forest_vis.build_character_sprites(pygame, posture="sprint")
        char_stroll = forest_vis.build_character_sprites(pygame, posture="stroll")
        assert len(char_sprint) == 6 and len(char_stroll) == 6
        sprint_bytes = set()
        for spr_s, spr_w in zip(char_sprint, char_stroll):
            assert spr_s.get_size() == (16, 24)
            assert spr_w.get_size() == (16, 24)
            b_s = pygame.image.tobytes(spr_s, "RGBA")
            b_w = pygame.image.tobytes(spr_w, "RGBA")
            assert b_s != b_w  # Sprint lean/arm swing visibly distinct from upright stroll
            sprint_bytes.add(b_s)
        assert len(sprint_bytes) == 6  # All 6 frames in walk/run cycle are distinct

        bird_sprites = forest_vis.build_bird_sprites(pygame)
        assert len(bird_sprites) == 3
        layered_birds = forest_vis.build_layered_bird_sprites(pygame)
        assert set(layered_birds.keys()) == {"mid_far", "trailside", "near"}
        for layer_key, exp_size in (
            ("mid_far", (3, 2)),
            ("trailside", (5, 3)),
            ("near", (7, 4)),
        ):
            bank = layered_birds[layer_key]
            assert len(bank) == 3
            for (r0, r1), (l0, l1) in bank:
                assert r0.get_size() == exp_size and r1.get_size() == exp_size
                assert l0.get_size() == exp_size and l1.get_size() == exp_size
                assert pygame.image.tobytes(r0, "RGBA") != pygame.image.tobytes(r1, "RGBA")

        leaf_sprites = forest_vis.build_leaf_sprites(pygame)
        assert len(leaf_sprites) == 4

        renderer = forest_vis.ForestSprintRenderer(
            pygame, adata, sim, out_width=forest_vis.PREVIEW_W, out_height=forest_vis.PREVIEW_H
        )
        # Verify near-camera framing tile anchors trunks at bottom edge (y=239), has canopy in y=0..38,
        # and leaves unobstructed viewing band y=42..165 strictly transparent away from the 2 trunks
        near_tile = renderer.near_trees_tile
        assert near_tile.get_size() == (forest_vis.NEAR_TREE_TILE_W, 240)
        for tx, tw in forest_vis.NEAR_CAMERA_TREES:
            assert near_tile.get_at((tx + tw // 2, 239)).a == 255
            assert any(near_tile.get_at((tx + tw // 2, y)).a == 255 for y in range(0, 38))
        # Midpoint between the two wide framing trunks must be 100% transparent across y=42..165
        mid_gap_x = (forest_vis.NEAR_CAMERA_TREES[0][0] + forest_vis.NEAR_CAMERA_TREES[0][1] + forest_vis.NEAR_CAMERA_TREES[1][0]) // 2
        assert all(near_tile.get_at((mid_gap_x, y)).a == 0 for y in range(42, 166))
        # Main trailside tree tops sit cleanly inside y=48..72 underneath near-camera boughs
        fore_tile = renderer.fore_trees_tile
        assert any(fore_tile.get_at((x, y)).a == 255 for x in range(320) for y in range(48, 73))
        assert all(fore_tile.get_at((x, y)).a == 0 for x in range(320) for y in range(0, 42))

        # Organic dirt-to-grass path borders: undulating +/-2..3 px contours & non-uniform pixel edges
        top_c, bot_c = forest_vis.compute_path_edge_contours(forest_vis.NATIVE_W)
        assert int(top_c.max() - top_c.min()) >= 4 and len(set(int(v) for v in top_c)) >= 5
        assert int(bot_c.max() - bot_c.min()) >= 4 and len(set(int(v) for v in bot_c)) >= 5
        assert abs(int(top_c[0]) - int(top_c[-1])) <= 1
        assert abs(int(bot_c[0]) - int(bot_c[-1])) <= 1
        path_arr = pygame.surfarray.array3d(renderer.path_tile)  # (W, H, 3)
        dirt_mask = (path_arr[:, :, 0].astype(np.int16) - path_arr[:, :, 1].astype(np.int16)) > 12
        top_edge_px = [int(np.argmax(dirt_mask[x])) for x in range(forest_vis.NATIVE_W) if np.any(dirt_mask[x])]
        bot_edge_px = [
            int(dirt_mask.shape[1] - 1 - np.argmax(dirt_mask[x, ::-1]))
            for x in range(forest_vis.NATIVE_W)
            if np.any(dirt_mask[x])
        ]
        assert len(top_edge_px) == forest_vis.NATIVE_W
        assert len(set(top_edge_px)) >= 5 and (max(top_edge_px) - min(top_edge_px)) >= 4
        assert len(set(bot_edge_px)) >= 5 and (max(bot_edge_px) - min(bot_edge_px)) >= 4

        nat0 = renderer.render_native_frame(f_sprint)
        arr_nat0 = pygame.surfarray.array3d(nat0).copy()
        assert nat0.get_size() == (320, 240)
        assert float(np.std(arr_nat0)) > 15.0

        # Upscaled live preview frame is exact 960x720 nearest-neighbor (each 3x3 block uniform)
        up0 = renderer.render_frame(f_sprint)
        assert up0.get_size() == (960, 720)
        arr_up0 = pygame.surfarray.array3d(up0)
        assert np.array_equal(arr_up0[0::3, 0::3, :], arr_up0[1::3, 1::3, :])
        assert np.array_equal(arr_up0[0::3, 0::3, :], arr_nat0)

        # Motion & breakdown palette shift visibly change frames
        nat1 = renderer.render_native_frame(f_sprint + 12)
        arr_nat1 = pygame.surfarray.array3d(nat1).copy()
        assert not np.array_equal(arr_nat0, arr_nat1)

        nat_bd = renderer.render_native_frame(f_break)
        arr_bd = pygame.surfarray.array3d(nat_bd).copy()
        assert not np.array_equal(arr_nat0, arr_bd)
    finally:
        pygame.quit()


def test_batch8_keygen_dsp_groovebox_and_keygen_horizon(monkeypatch):
    """Verify Batch 8 late-90s .XM tracker DSP/groovebox features and keygen_horizon track."""
    sr = config.SAMPLE_RATE
    spb = keygen_cfg.SAMPLES_PER_BAR  # 69628 samples/bar @ 152 BPM

    # 1) synth_tracker_orch_hit: 11025 Hz ZOH aliasing crunch, chord qualities, 130-180 ms stab & determinism
    f_fs4 = keygen_cfg.freq_of("F#4")
    orch_min_1 = synth.synth_tracker_orch_hit(
        f_fs4, duration=0.16, chord_quality="minor", sample_hold_hz=11025.0, seed=8101
    )
    orch_min_2 = synth.synth_tracker_orch_hit(
        f_fs4, duration=0.16, chord_quality="minor", sample_hold_hz=11025.0, seed=8101
    )
    orch_maj = synth.synth_tracker_orch_hit(
        f_fs4, duration=0.16, chord_quality="major", sample_hold_hz=11025.0, seed=8101
    )
    assert np.array_equal(orch_min_1, orch_min_2)
    assert not np.allclose(orch_min_1, orch_maj)
    for arr in (orch_min_1, orch_maj):
        assert arr.dtype == np.float32 and arr.ndim == 1 and np.isfinite(arr).all()
        assert int(round(0.13 * sr)) <= arr.size <= int(round(0.18 * sr))
        assert 0.30 < float(np.max(np.abs(arr))) <= 0.97
    # Punchy attack envelope: initial 50 ms carries higher RMS than final 30 ms tail
    assert float(np.sqrt(np.mean(orch_min_1[: int(0.05 * sr)] ** 2))) > float(
        np.sqrt(np.mean(orch_min_1[-int(0.03 * sr) :] ** 2))
    ) * 1.4

    # 2) synth_opl_fm_bell & synth_fm_bass: decaying FM mod index, bright attack vs pure tail, determinism
    f_a5 = config.note_to_freq("A5")
    bell_1 = synth.synth_opl_fm_bell(f_a5, duration=0.30, mod_ratio=2.0, mod_index=4.4, seed=8201)
    bell_2 = synth.synth_opl_fm_bell(f_a5, duration=0.30, mod_ratio=2.0, mod_index=4.4, seed=8201)
    bell_slide = synth.synth_opl_fm_bell(
        f_a5, duration=0.30, slide_from_freq=config.note_to_freq("F#5"), glide_ms=32.0, seed=8201
    )
    assert np.array_equal(bell_1, bell_2)
    assert not np.allclose(bell_1, bell_slide)
    assert bell_1.dtype == np.float32 and bell_1.ndim == 1 and np.isfinite(bell_1).all()
    assert 0.30 < float(np.max(np.abs(bell_1))) <= 0.97
    # Decaying mod index produces richer early high-harmonic energy than later tail
    early_seg = bell_1[: int(0.06 * sr)]
    late_seg = bell_1[int(0.14 * sr) : int(0.24 * sr)]
    f_early = np.fft.rfftfreq(early_seg.size, d=1.0 / sr)
    f_late = np.fft.rfftfreq(late_seg.size, d=1.0 / sr)
    p_early = np.abs(np.fft.rfft(early_seg)) ** 2
    p_late = np.abs(np.fft.rfft(late_seg)) ** 2
    hi_ratio_early = float(np.sum(p_early[f_early > 2200.0])) / max(1e-9, float(np.sum(p_early)))
    hi_ratio_late = float(np.sum(p_late[f_late > 2200.0])) / max(1e-9, float(np.sum(p_late)))
    assert hi_ratio_early > hi_ratio_late * 1.15

    fm_b = synth.synth_fm_bass(keygen_cfg.freq_of("F#2"), duration=0.25, seed=8301)
    assert fm_b.dtype == np.float32 and fm_b.ndim == 1 and np.isfinite(fm_b).all()
    assert 0.30 < float(np.max(np.abs(fm_b))) <= 0.97

    # Pure-NumPy fallback (scipy_signal=None) works cleanly for all Batch 8 voices
    monkeypatch.setattr(synth, "scipy_signal", None)
    orch_np = synth.synth_tracker_orch_hit(f_fs4, duration=0.15)
    bell_np = synth.synth_opl_fm_bell(f_a5, duration=0.20)
    fmb_np = synth.synth_fm_bass(keygen_cfg.freq_of("F#2"), duration=0.20)
    monkeypatch.undo()
    for arr in (orch_np, bell_np, fmb_np):
        assert arr.dtype == np.float32 and np.isfinite(arr).all() and float(np.max(np.abs(arr))) > 0.20

    # 3) TrackerEffectSequencer: 0xy (50 Hz arp blur), 3xx (smooth portamento), E9x (32nd retrig)
    t_seq = groovebox.TrackerEffectSequencer(spb, tick_hz=50.0, voice="pulse", duty=0.25, seed=8401)
    assert t_seq.parse_effect("037") == ("arp", 3, 7)
    assert t_seq.parse_effect("320") == ("porta", 0x20, 0)
    assert t_seq.parse_effect("E92") == ("retrig", 2, 0)
    assert t_seq.parse_effect(None) == ("none", 0, 0)

    ev_plain = [groovebox.TrackerStepEvent(0.0, "F#5", 4.0, 1.0, None)]
    ev_arp = [groovebox.TrackerStepEvent(0.0, "F#5", 4.0, 1.0, "037")]
    ev_porta = [
        groovebox.TrackerStepEvent(0.0, "F#5", 2.0, 1.0, None),
        groovebox.TrackerStepEvent(2.0, "C#6", 4.0, 1.0, "320"),
    ]
    ev_no_porta = [
        groovebox.TrackerStepEvent(0.0, "F#5", 2.0, 1.0, None),
        groovebox.TrackerStepEvent(2.0, "C#6", 4.0, 1.0, None),
    ]
    ev_retrig = [groovebox.TrackerStepEvent(0.0, "C#6", 4.0, 1.0, "E92")]

    buf_plain = t_seq.render(ev_plain, bars=1)
    buf_arp = t_seq.render(ev_arp, bars=1)
    buf_porta = t_seq.render(ev_porta, bars=1)
    buf_no_porta = t_seq.render(ev_no_porta, bars=1)
    buf_retrig = t_seq.render(ev_retrig, bars=1)
    for b in (buf_plain, buf_arp, buf_porta, buf_no_porta, buf_retrig):
        assert b.shape == (spb, 2) and b.dtype == np.float32 and np.isfinite(b).all()
        assert float(np.max(np.abs(b))) > 0.20
    assert not np.allclose(buf_plain, buf_arp)
    assert not np.allclose(buf_porta, buf_no_porta)
    assert not np.allclose(buf_plain, buf_retrig)

    # 4) KeygenBreakLoopSlicer: pitched-up tracker breakbeat & 16th shaker/ghost rolls on 152 BPM
    slicer = groovebox.KeygenBreakLoopSlicer(
        spb, pitch_semitones=4.0, sample_hold_hz=22050.0, shaker_hp_hz=6400.0, seed=8501
    )
    brk_launch, sc_launch = slicer.render_break(bars=4, mode="launch")
    brk_bd, sc_bd = slicer.render_break(bars=4, mode="breakdown")
    assert brk_launch.shape == (4 * spb, 2) and brk_launch.dtype == np.float32 and np.isfinite(brk_launch).all()
    assert brk_bd.shape == (4 * spb, 2) and brk_bd.dtype == np.float32 and np.isfinite(brk_bd).all()
    assert float(np.max(np.abs(sc_launch))) > 0.40
    assert float(np.max(np.abs(sc_bd))) == 0.0  # Breakdown strips heavy kicks, keeping shaker/ghost rolls
    assert float(np.max(np.abs(brk_bd))) > 0.15

    # 5) keygen_horizon v1 motif archive + v2 decluttered melodic phrasing & call-response arp
    assert keygen_horizon_v1_melody.ROOT_NOTE == "F#"
    assert keygen_horizon_v1_melody.TEMPO_BPM == 152
    assert len(keygen_horizon_v1_melody.MAIN_LEAD_V1_8BAR) == 54
    assert len(keygen_horizon_v1_melody.OVERDRIVE_LEAD_V1_8BAR) == 54
    assert len(keygen_horizon_v1_melody.BREAKDOWN_BELL_V1_8BAR) == 28
    assert len(keygen_horizon_v1_melody.COPPER_RETURN_V1_12BAR) == 77
    assert len(keygen_horizon_v1_melody.CLIMAX_FINALE_V1_8BAR) == 46

    v1_68bar_notes = (
        2 * len(keygen_horizon_v1_melody.MAIN_LEAD_V1_8BAR)
        + 2 * len(keygen_horizon_v1_melody.OVERDRIVE_LEAD_V1_8BAR)
        + 2 * len(keygen_horizon_v1_melody.BREAKDOWN_BELL_V1_8BAR)
        + len(keygen_horizon_v1_melody.COPPER_RETURN_V1_12BAR)
        + len(keygen_horizon_v1_melody.CLIMAX_FINALE_V1_8BAR)
    )
    v2_68bar_notes = (
        2 * len(keygen_patterns.MAIN_LEAD_8BAR)
        + 2 * len(keygen_patterns.OVERDRIVE_LEAD_8BAR)
        + 2 * len(keygen_patterns.BREAKDOWN_BELL_8BAR)
        + len(keygen_patterns.COPPER_RETURN_12BAR)
        + len(keygen_patterns.CLIMAX_FINALE_8BAR)
    )
    # ~40-50% fewer notes than v1 while preserving core F# minor/Dorian contour
    assert 0.50 <= (v2_68bar_notes / float(v1_68bar_notes)) <= 0.62

    # Quarter (4.0) & dotted-quarter (>=5.5) ringing notes + Bar 2 / Bar 6 breathing rests
    for pat_rows, v1_rows in (
        (keygen_patterns.MAIN_LEAD_8BAR, keygen_horizon_v1_melody.MAIN_LEAD_V1_8BAR),
        (keygen_patterns.OVERDRIVE_LEAD_8BAR, keygen_horizon_v1_melody.OVERDRIVE_LEAD_V1_8BAR),
    ):
        durs = [dur for _, _, dur, _, _, _ in pat_rows]
        assert sum(1 for d in durs if d >= 4.0) >= 10
        assert sum(1 for d in durs if d >= 5.5) >= 3
        gaps = keygen_patterns.lead_breathing_gaps(pat_rows, 8, min_gap_steps=4.0)
        v1_gaps = keygen_patterns.lead_breathing_gaps(v1_rows, 8, min_gap_steps=4.0)
        gap_bars = {b_i for b_i, _, _ in gaps}
        assert {1, 5}.issubset(gap_bars)  # Bar 2 & Bar 6 have >= 1-beat breathing rests
        assert len(gaps) > len(v1_gaps)
        assert keygen_patterns.lead_negative_space_ratio(pat_rows, 8) > (
            keygen_patterns.lead_negative_space_ratio(v1_rows, 8) + 0.05
        )

    # 3xx / E9x ornaments reserved strictly for turnaround bars (Bar 4/8, Bar 12, Bar 67)
    for pat_rows, allowed_bars in (
        (keygen_patterns.MAIN_LEAD_8BAR, {3, 7}),
        (keygen_patterns.OVERDRIVE_LEAD_8BAR, {3, 7}),
        (keygen_patterns.BREAKDOWN_BELL_8BAR, {3, 7}),
        (keygen_patterns.COPPER_RETURN_12BAR, {3, 7, 11}),
        (keygen_patterns.CLIMAX_FINALE_8BAR, {3, 6}),
    ):
        fx_bars = {int(st // 16) for st, _, _, _, eff, _ in pat_rows if eff is not None}
        assert fx_bars == allowed_bars

    # Call-and-response counter_chip_arp: steps back during active Bar 1 lead, fires in Bar 2/6 gaps
    arp_launch = keygen_patterns.counter_chip_arp_loop(8, mode="launch", start_bar=1)
    bar1_active_rms = float(
        np.sqrt(np.mean(arp_launch[: int(0.75 * spb)] ** 2))
    )
    bar2_gap_s0 = spb + int(round((10.0 / 16.0) * spb))
    bar2_gap_s1 = 2 * spb
    bar2_gap_rms = float(np.sqrt(np.mean(arp_launch[bar2_gap_s0:bar2_gap_s1] ** 2)))
    assert bar1_active_rms < 1e-4  # Beats 1-3 of Bar 1 completely clear for lead hook
    assert bar2_gap_rms > 0.06  # 50 Hz 0xy arp bursts step forward inside Bar 2 breathing gap

    arp_bd = keygen_patterns.counter_chip_arp_loop(8, mode="breakdown", start_bar=33)
    bd_bar1_rms = float(np.sqrt(np.mean(arp_bd[: int(0.75 * spb)] ** 2)))
    assert bd_bar1_rms > 0.06  # Breakdown keeps 50 Hz 0xy arps front-and-center

    # 6) keygen_horizon track specs: 152 BPM, 68 bars (~107.36s / 01:47), F# Minor/Dorian, 6 layers
    assert keygen_cfg.TRACK_ID == "keygen_horizon"
    assert keygen_cfg.BPM == 152
    assert keygen_cfg.SAMPLES_PER_BEAT == 17407
    assert keygen_cfg.SAMPLES_PER_BAR == 69628
    assert keygen_cfg.TOTAL_BARS == 68
    assert keygen_cfg.TOTAL_SAMPLES == 69628 * 68
    assert 90.0 <= keygen_cfg.TOTAL_DURATION_SECONDS <= 120.0
    assert math.isclose(keygen_cfg.TOTAL_DURATION_SECONDS, 107.3629, abs_tol=0.05)
    assert keygen_cfg.TRACK_NAMES == (
        "drums_tracker",
        "bass_tracker_bounce",
        "lead_opl_fm",
        "counter_chip_arp",
        "orch_stab_hits",
        "pad_democrystal",
    )
    kg_colors = [player.TRACK_COLORS[name] for name in keygen_cfg.TRACK_NAMES]
    assert len(set(kg_colors)) == 6

    # HarmonyTrack progression: F#m7 -> Dmaj7 -> E6 -> C#m7 / Bm7 -> C#7, Bar 68 resolves on F#m7
    assert [keygen_cfg.HARMONY_TRACK.chord_at(b).name for b in range(1, 9)] == [
        "F#m7",
        "Dmaj7",
        "E6",
        "C#m7",
        "F#m7",
        "Dmaj7",
        "Bm7",
        "C#7",
    ]
    assert keygen_cfg.HARMONY_TRACK.chord_at(68).name == "F#m7"

    # Pattern clips & strictly mono < 120 Hz bass
    bass_clip = keygen_patterns.bass_tracker_bounce_loop(8, mode="launch", start_bar=1)
    assert np.allclose(bass_clip[:, 0], bass_clip[:, 1], atol=1e-6)
    for clip, bars_n in (
        (keygen_patterns.drums_tracker_loop(8, mode="launch")[0], 8),
        (keygen_patterns.drums_tracker_loop(8, mode="breakdown_build")[0], 8),
        (bass_clip, 8),
        (keygen_patterns.lead_opl_fm_loop(keygen_patterns.MAIN_LEAD_8BAR, bars=8, mode="launch"), 8),
        (keygen_patterns.lead_opl_fm_loop(keygen_patterns.CLIMAX_FINALE_8BAR, bars=8, mode="climax"), 8),
        (arp_launch, 8),
        (arp_bd, 8),
        (keygen_patterns.orch_stab_hits_loop(8, mode="overdrive", start_bar=17), 8),
        (keygen_patterns.pad_democrystal_loop(8, mode="breakdown", start_bar=33), 8),
    ):
        assert clip.dtype == np.float32
        assert clip.shape == (spb * bars_n, 2)
        assert np.isfinite(clip).all()
        assert float(np.max(np.abs(clip))) > 0.03

    # Arrangement map: 5 sections spanning 68 bars (~01:47) + exported live note_events
    amap = keygen_song.build_arrangement_map()
    assert amap["track_name"] == "keygen_horizon"
    assert amap["audio_file"] == "master.ogg"
    assert amap["bpm"] == 152
    assert amap["total_bars"] == 68
    assert amap["duration_formatted"] == "01:47"
    assert len(amap["bars"]) == 68
    assert len(amap["sections"]) == 5
    assert tuple((s["start_bar"], s["end_bar"]) for s in amap["sections"]) == (
        (1, 16),
        (17, 32),
        (33, 48),
        (49, 60),
        (61, 68),
    )
    assert set(keygen_song.ARRANGEMENT_GRID) == set(keygen_cfg.TRACK_NAMES)
    # Bar 1 Beat 1 launches straight at full speed
    bar1 = amap["bars"][0]["tracks"]
    for active_l in ("drums_tracker", "bass_tracker_bounce", "lead_opl_fm", "counter_chip_arp", "orch_stab_hits"):
        assert bar1[active_l]["active"] is True
        assert bar1[active_l]["gain_start"] >= 0.85
    # Exported note_events reflect decluttered lead + orch stabs (exact pitch labels C#6, F#5, A5, E6)
    note_evs = amap["note_events"]
    lead_evs = [ev for ev in note_evs if ev["layer"] == "lead_opl_fm"]
    assert len(lead_evs) == v2_68bar_notes
    assert len(lead_evs) < v1_68bar_notes * 0.65
    assert len(note_evs) >= 250
    note_labels = {ev["note"] for ev in note_evs}
    assert {"C#6", "F#5", "A5", "E6"}.issubset(note_labels)
    assert {"lead_opl_fm", "orch_stab_hits"} == {ev["layer"] for ev in note_evs}
    assert {ev.kind for ev in player.extract_timeline_events(amap)} == {
        "automation",
        "cutout",
        "turnaround",
    }


def test_keygen_horizon_visualizer_headless_starfield_bounce_and_transitions(monkeypatch):
    """Headless smoke test verifying 320x240 starfield, note-to-shape bounce & square->spiral peel."""
    # 1) CLI & visualizer registration
    assert cli_main.resolve_visualizer_module("keygen_horizon") == "visualizer_keygen_horizon"
    assert cli_main._load_visualizer("keygen_horizon") is keygen_vis
    cli_args = cli_main.parse_args(
        ["--track", "keygen_horizon", "--render", "--stems", "--export-video"]
    )
    assert cli_args.track == "keygen_horizon"
    assert cli_args.render is True and cli_args.stems is True and cli_args.export_video is True

    # 2) Build synthetic 107.4s multi-stem audio covering all 5 sections & Bars 17/33/49/61 transitions
    amap = keygen_song.build_arrangement_map()
    sr_fast = 4000
    dur_s = float(amap["duration_seconds"])
    n_s = int(round(sr_fast * dur_s))
    t_s = np.arange(n_s, dtype=np.float32) / float(sr_fast)
    master = (0.25 * np.sin(2.0 * math.pi * 110.0 * t_s)).astype(np.float32)
    bass = (0.40 * np.sin(2.0 * math.pi * 73.4 * t_s)).astype(np.float32)
    drums = (0.30 * np.sin(2.0 * math.pi * 920.0 * t_s)).astype(np.float32)
    lead = (0.35 * np.sin(2.0 * math.pi * 1100.0 * t_s)).astype(np.float32)
    orch = (0.32 * np.sin(2.0 * math.pi * 660.0 * t_s)).astype(np.float32)
    arp = (0.28 * np.sin(2.0 * math.pi * 1760.0 * t_s)).astype(np.float32)

    fps_test = 30
    adata = keygen_vis.extract_keygen_audio_data(
        master + drums * 0.25 + arp * 0.20,
        sr_fast,
        amap,
        fps=fps_test,
        bass_mono=bass,
        drums_mono=drums,
        lead_mono=lead,
        orch_mono=orch,
        arp_mono=arp,
    )
    assert len(adata.transition_secs) == 4
    assert set(adata.loaded_stems) == {
        "bass",
        "drums_tracker",
        "lead_opl_fm",
        "orch_stab_hits",
        "counter_chip_arp",
    }

    # 3) Verify deterministic pre-spawned note-to-shape barrier bounce physics & exact audio alignment
    sim = keygen_vis.simulate_keygen_world(adata, amap)
    assert sim.total_notes_spawned >= 200
    assert sim.total_barrier_bounces == sim.total_notes_spawned
    assert len(sim.note_records) == sim.total_notes_spawned
    # Transformed notes cycle across multiple geometric shapes and bright VGA colors
    assert set(sim.shapes_used) == set(keygen_vis.SHAPE_KINDS)
    assert len(sim.colors_used) >= 6

    # Verify every note projectile is pre-spawned by exact travel_time = distance / vx so collision == t_note
    for rec in sim.note_records:
        expected_travel = (rec.hit_x - rec.x_start) / rec.vx_pre
        assert math.isclose(rec.travel_time, expected_travel, abs_tol=1e-6)
        assert math.isclose(rec.t_spawn, rec.t_note - rec.travel_time, abs_tol=1e-6)
        assert rec.impact_frame == int(round(rec.t_note * fps_test))
        assert 0.30 <= rec.travel_time <= 0.55

    # Verify early Bar 1 notes (t = 0.0 and 0 < t_note < travel_time) collide on beat / start mid-flight
    rec_t0 = [r for r in sim.note_records if r.t_note == 0.0]
    assert len(rec_t0) >= 1
    assert rec_t0[0].impact_frame == 0
    assert float(sim.barrier_impact[0]) > 0.50
    assert any(p.bounced and math.isclose(p.x, keygen_vis.NOTE_HIT_X, abs_tol=1e-3) for p in sim.particles_by_frame[0])

    early_mid_flight = [r for r in sim.note_records if 0.0 < r.t_note < r.travel_time]
    assert len(early_mid_flight) >= 1
    for rec in early_mid_flight:
        assert rec.spawn_frame == 0
        assert rec.x_at_frame0 is not None
        expected_x0 = rec.hit_x - rec.vx_pre * rec.t_note
        assert math.isclose(rec.x_at_frame0, expected_x0, abs_tol=1e-5)
        assert rec.x_start < rec.x_at_frame0 < rec.hit_x
        assert any(
            (not p.bounced) and p.label == rec.label and math.isclose(p.x, expected_x0, abs_tol=1e-3)
            for p in sim.particles_by_frame[0]
        )

    # Verify a mid-track note spawns strictly before t_note and transforms right on impact_frame
    sample_rec = next(r for r in sim.note_records if r.t_note > 2.0)
    assert sample_rec.spawn_frame < sample_rec.impact_frame
    assert any((not p.bounced) and p.label == sample_rec.label for p in sim.particles_by_frame[sample_rec.spawn_frame])
    assert any(
        p.bounced and p.label == sample_rec.label and math.isclose(p.x, sample_rec.hit_x, abs_tol=1e-3)
        for p in sim.particles_by_frame[sample_rec.impact_frame]
    )
    assert float(sim.barrier_impact[sample_rec.impact_frame]) > 0.50

    # Confirm both pre-bounce note labels & post-bounce transformed geometric shapes appear in starfield
    f_star = int(round(3.0 * fps_test))
    active_p = sim.particles_by_frame[f_star]
    assert any(not p.bounced and len(p.label) >= 2 for p in active_p)
    assert any(p.bounced and p.shape in keygen_vis.SHAPE_KINDS for p in active_p)

    # 4) Verify section transition choreography at Bars 17, 33, 49, 61
    t17, t33, t49, t61 = adata.transition_secs
    assert keygen_vis.scene_phase_at(3.0, adata.transition_secs).mode == "starfield"
    assert keygen_vis.scene_phase_at(t17 + 0.50, adata.transition_secs).mode == "square_takeover"
    assert keygen_vis.scene_phase_at(t17 + 2.50, adata.transition_secs).mode == "spiral_peel"
    assert keygen_vis.scene_phase_at(t17 + 5.05, adata.transition_secs).mode == "spiral_peel"
    assert keygen_vis.scene_phase_at(t17 + 5.50, adata.transition_secs).mode == "scanline_wipe"
    assert keygen_vis.scene_phase_at(t33 + 0.50, adata.transition_secs).mode == "square_takeover"
    assert keygen_vis.scene_phase_at(t33 + 5.00, adata.transition_secs).mode == "copper_wave"
    assert keygen_vis.scene_phase_at(t49 - 0.50, adata.transition_secs).mode == "pixel_dissolve"
    assert keygen_vis.scene_phase_at(t49 + 0.50, adata.transition_secs).mode == "square_takeover"
    assert keygen_vis.scene_phase_at(t61 + 0.45, adata.transition_secs).mode == "square_takeover"

    # 5) Headless Pygame rendering smoke check (320x240 native -> 960x720 nearest-neighbor upscale)
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    monkeypatch.setenv("SDL_AUDIODRIVER", "dummy")
    import pygame  # noqa: E402

    pygame.init()
    try:
        renderer = keygen_vis.KeygenHorizonRenderer(
            pygame, adata, sim, out_width=keygen_vis.PREVIEW_W, out_height=keygen_vis.PREVIEW_H
        )

        # Starfield + note-to-shape barrier bounce frame
        nat_star = renderer.render_native_frame(f_star)
        arr_star = pygame.surfarray.array3d(nat_star).copy()
        assert nat_star.get_size() == (320, 240)
        assert float(np.std(arr_star)) > 10.0

        # Upscaled 960x720 preview is exact 3x nearest-neighbor
        up_star = renderer.render_frame(f_star)
        assert up_star.get_size() == (960, 720)
        arr_up = pygame.surfarray.array3d(up_star)
        assert np.array_equal(arr_up[0::3, 0::3, :], arr_up[1::3, 1::3, :])
        assert np.array_equal(arr_up[0::3, 0::3, :], arr_star)

        # Full-screen square takeover near peak covers entire 320x240 canvas (corners filled)
        f_sq_full = int(round((t17 + 0.98) * fps_test))
        arr_sq = pygame.surfarray.array3d(renderer.render_native_frame(f_sq_full)).copy()
        assert int(np.max(arr_sq[0, 0])) > 40
        assert int(np.max(arr_sq[319, 239])) > 40
        assert not np.array_equal(arr_star, arr_sq)

        # Spiral Peel-Apart: active mandala mid-peel -> pure empty black at end of unwind!
        f_peel_mid = int(round((t17 + 2.20) * fps_test))
        f_peel_black = int(round((t17 + 5.05) * fps_test))
        arr_peel_mid = pygame.surfarray.array3d(renderer.render_native_frame(f_peel_mid)).copy()
        arr_peel_black = pygame.surfarray.array3d(renderer.render_native_frame(f_peel_black)).copy()
        assert float(np.std(arr_peel_mid)) > 15.0
        assert int(np.max(arr_peel_black)) == 0, "Spiral peel-apart must unwind cleanly to empty black"

        # Copper-Bar Raster Wave & Scanline Wipe render distinct non-empty frames
        f_wipe = int(round((t17 + 5.55) * fps_test))
        f_copper = int(round((t33 + 5.00) * fps_test))
        arr_wipe = pygame.surfarray.array3d(renderer.render_native_frame(f_wipe)).copy()
        arr_copper = pygame.surfarray.array3d(renderer.render_native_frame(f_copper)).copy()
        assert float(np.std(arr_wipe)) > 8.0
        assert float(np.std(arr_copper)) > 20.0
        assert not np.array_equal(arr_copper, arr_star)
    finally:
        pygame.quit()


def test_batch9_world_idm_dsp_groovebox_and_obsidian_dune(monkeypatch):
    """Verify Batch 9 world/IDM DSP & groovebox features and obsidian_dune (112 bars / ~231.7s)."""
    sr = config.SAMPLE_RATE
    spb = dune_cfg.SAMPLES_PER_BAR  # 91240 samples/bar @ 116 BPM

    # 1) synth_didgeridoo_drone: 45-110 Hz lip-buzz, F1/F2 vocal-tract sweeps, circular breathing & determinism
    didge_1 = synth.synth_didgeridoo_drone(
        freq=73.42, duration=1.6, breath_rate_hz=1.933, breath_depth=0.40, seed=9101
    )
    didge_2 = synth.synth_didgeridoo_drone(
        freq=73.42, duration=1.6, breath_rate_hz=1.933, breath_depth=0.40, seed=9101
    )
    didge_hi = synth.synth_didgeridoo_drone(
        freq=98.0, duration=1.0, f1_range=(360.0, 720.0), f2_range=(1100.0, 2100.0), seed=9102
    )
    assert np.array_equal(didge_1, didge_2)
    assert not np.allclose(didge_1[: didge_hi.size], didge_hi)
    for arr in (didge_1, didge_hi):
        assert arr.dtype == np.float32 and arr.ndim == 1 and np.isfinite(arr).all()
        assert 0.25 < float(np.max(np.abs(arr))) <= 0.96
    # Verify low bore fundamental (<125 Hz) + formant-shaped upper harmonics (240-2200 Hz) both carry energy
    spec_d = np.abs(np.fft.rfft(didge_1)) ** 2
    freqs_d = np.fft.rfftfreq(didge_1.size, d=1.0 / sr)
    assert float(np.sum(spec_d[(freqs_d >= 45.0) & (freqs_d <= 125.0)])) > 0.0
    assert float(np.sum(spec_d[(freqs_d >= 240.0) & (freqs_d <= 2200.0)])) > 0.0

    # 2) synth_kalimba_tine: 1.0f, 2.78f, 5.35f cantilever overtones + soundboard & thumb buzz
    f_d4 = dune_cfg.freq_of("D4")
    kal_1 = synth.synth_kalimba_tine(f_d4, duration=0.72, velocity=0.90, seed=9201)
    kal_2 = synth.synth_kalimba_tine(f_d4, duration=0.72, velocity=0.90, seed=9201)
    assert np.array_equal(kal_1, kal_2)
    assert kal_1.dtype == np.float32 and kal_1.ndim == 1 and np.isfinite(kal_1).all()
    assert 0.25 < float(np.max(np.abs(kal_1))) <= 0.96
    # Verify 1.0f fundamental and ~2.78f cantilever metallic overtone peaks in early transient
    early_k = kal_1[: int(0.18 * sr)]
    spec_k = np.abs(np.fft.rfft(early_k))
    freqs_k = np.fft.rfftfreq(early_k.size, d=1.0 / sr)
    f1_pk = float(np.max(spec_k[np.abs(freqs_k - f_d4) < 18.0]))
    f278_pk = float(np.max(spec_k[np.abs(freqs_k - f_d4 * 2.78) < 28.0]))
    assert f1_pk > 0.0 and f278_pk > f1_pk * 0.08

    # 3) synth_wood_xylophone: crisp short-decay rosewood bar (1.0f + 3.0f / 3.93f)
    f_a5 = dune_cfg.freq_of("A5")
    xylo_1 = synth.synth_wood_xylophone(f_a5, duration=0.22, decay_s=0.055, seed=9301)
    xylo_2 = synth.synth_wood_xylophone(f_a5, duration=0.22, decay_s=0.055, seed=9301)
    assert np.array_equal(xylo_1, xylo_2)
    assert xylo_1.dtype == np.float32 and xylo_1.ndim == 1 and np.isfinite(xylo_1).all()
    assert 0.25 < float(np.max(np.abs(xylo_1))) <= 0.96
    # Crisp short decay: first 45 ms carries much stronger RMS than final 55 ms tail
    assert float(np.sqrt(np.mean(xylo_1[: int(0.045 * sr)] ** 2))) > float(
        np.sqrt(np.mean(xylo_1[-int(0.055 * sr) :] ** 2))
    ) * 2.2

    # 4) GranularMicroDelay: 25-90 ms Hann grains, 0.5x/1.0x/1.5x/2.0x pitch scatter & stereo drift
    grain_in = synth.make_stereo_buffer(int(1.6 * sr))
    synth.mix_into(grain_in, kal_1, int(0.05 * sr), gain=0.95, pan=-0.1)
    synth.mix_into(grain_in, xylo_1, int(0.45 * sr), gain=0.85, pan=0.2)
    gmd = synth.GranularMicroDelay(
        grain_min_ms=25.0,
        grain_max_ms=90.0,
        pitch_ratios=(0.5, 1.0, 1.5, 2.0),
        stereo_drift=0.78,
        seed=9401,
    )
    assert groovebox.GranularMicroDelay is synth.GranularMicroDelay
    cloud_1 = gmd.process(grain_in, wet_only=True)
    cloud_2 = gmd.process(grain_in, wet_only=True)
    assert np.array_equal(cloud_1, cloud_2)
    assert cloud_1.shape == grain_in.shape and cloud_1.dtype == np.float32 and np.isfinite(cloud_1).all()
    assert float(np.max(np.abs(cloud_1))) > 0.08
    # Stereo drift produces distinct L/R channels
    assert float(np.mean(np.abs(cloud_1[:, 0] - cloud_1[:, 1]))) > 0.005

    # Pure-NumPy fallback (scipy_signal=None) works cleanly for all Batch 9 DSP voices & granular delay
    monkeypatch.setattr(synth, "scipy_signal", None)
    d_np = synth.synth_didgeridoo_drone(73.42, duration=0.5)
    k_np = synth.synth_kalimba_tine(f_d4, duration=0.4)
    x_np = synth.synth_wood_xylophone(f_a5, duration=0.18)
    g_np = gmd.process(grain_in[: int(0.8 * sr)], wet_only=True)
    monkeypatch.undo()
    for arr in (d_np, k_np, x_np, g_np):
        assert arr.dtype == np.float32 and np.isfinite(arr).all() and float(np.max(np.abs(arr))) > 0.05

    # 5) IDMPolyrhythmEngine: 5/8 & 7/8 over 4/4, -12..+18 ms rush/drag jitter, prob & 32nd/64th ratchets
    idm = groovebox.IDMPolyrhythmEngine(spb, rush_ms=12.0, drag_ms=18.0, ratchet_prob=0.22, seed=9501)
    ev_5 = idm.generate_polyrhythm_steps(8, cycle_steps=5, base_subdiv=8, voice="rim", prob=0.92, ratchet_subdiv=64)
    ev_7 = idm.generate_polyrhythm_steps(8, cycle_steps=7, base_subdiv=8, voice="tick", prob=0.92, ratchet_subdiv=32)
    ev_all = idm.generate_interlocking_pattern(8, mode="dense")
    assert len(ev_5) >= 20 and len(ev_7) >= 20
    assert {e.cycle_len for e in ev_all} >= {5, 7, 16}
    # Verify rush/drag micro-timing stays inside [-12 ms, +18 ms] and includes both negative & positive shifts
    jitters = [e.jitter_ms for e in ev_5 + ev_7]
    assert min(jitters) >= -12.001 and max(jitters) <= 18.001
    assert any(j < -1.0 for j in jitters) and any(j > 1.0 for j in jitters)
    # Verify both 32nd and 64th micro-ratchet bursts occur
    assert any(e.ratchet_subdiv == 64 and e.ratchet_count >= 2 for e in ev_5 + ev_all)
    assert any(e.ratchet_subdiv == 32 and e.ratchet_count >= 2 for e in ev_7 + ev_all)

    idm_buf = idm.render_events(
        ev_all,
        8,
        {"kick": synth.synth_dusty_kick(0.18), "snare": synth.synth_snare_rim(0.12), "rim": xylo_1, "tick": xylo_1},
    )
    assert idm_buf.shape == (8 * spb, 2) and idm_buf.dtype == np.float32 and np.isfinite(idm_buf).all()
    assert float(np.max(np.abs(idm_buf))) > 0.25

    # 6) obsidian_dune track specs: 116 BPM, 112 bars (~231.72s / 03:52), D Dorian, 6 layers & 6 sections
    assert dune_cfg.TRACK_ID == "obsidian_dune"
    assert dune_cfg.BPM == 116
    assert dune_cfg.SAMPLES_PER_BEAT == 22810
    assert dune_cfg.SAMPLES_PER_BAR == 91240
    assert dune_cfg.TOTAL_BARS == 112
    assert dune_cfg.TOTAL_SAMPLES == 91240 * 112
    assert math.isclose(dune_cfg.TOTAL_DURATION_SECONDS, 231.7206, abs_tol=0.05)
    assert dune_cfg.TRACK_NAMES == (
        "drums_idm",
        "perc_mineral",
        "didgeridoo_sub",
        "kalimba_motif",
        "granular_clouds",
        "industrial_air",
    )
    od_colors = [player.TRACK_COLORS[name] for name in dune_cfg.TRACK_NAMES]
    assert len(set(od_colors)) == 6
    assert [dune_cfg.HARMONY_TRACK.chord_at(b).name for b in range(1, 5)] == [
        "D",
        "C/D",
        "Am7/D",
        "Gsus2/D",
    ]

    # Verify pattern loops & mono <120 Hz didgeridoo_sub
    d_loop, sc_loop = dune_patterns.drums_idm_loop(4, mode="groove")
    p_loop = dune_patterns.perc_mineral_loop(4, mode="groove")
    b_loop = dune_patterns.didgeridoo_sub_loop(4, mode="groove")
    k_loop = dune_patterns.kalimba_motif_loop(4, variant="theme")
    g_loop = dune_patterns.granular_clouds_from_sources(k_loop, p_loop)
    a_loop = dune_patterns.industrial_air_loop(4, mode="wind")
    for clip in (d_loop, sc_loop, p_loop, b_loop, k_loop, g_loop, a_loop):
        assert clip.shape == (4 * spb, 2) and clip.dtype == np.float32 and np.isfinite(clip).all()
        assert float(np.max(np.abs(clip))) > 0.04
    # Sub-bass band (<115 Hz) of didgeridoo_sub is strictly mono
    sub_l = synth.lowpass_filter(b_loop[:, 0], 110.0, order=4, sample_rate=sr)
    sub_r = synth.lowpass_filter(b_loop[:, 1], 110.0, order=4, sample_rate=sr)
    assert float(np.sqrt(np.mean((sub_l - sub_r) ** 2))) < float(np.sqrt(np.mean(sub_l ** 2))) * 0.04

    # Verify 6-section arrangement map
    amap = dune_song.build_arrangement_map()
    assert amap["track_name"] == "obsidian_dune"
    assert amap["audio_file"] == "master.ogg"
    assert amap["bpm"] == 116
    assert amap["total_bars"] == 112
    assert math.isclose(amap["duration_seconds"], 231.7206, abs_tol=0.05)
    assert len(amap["bars"]) == 112
    assert len(amap["sections"]) == 6
    assert [s["name"] for s in amap["sections"]] == [
        "Wind & Bore",
        "First Footsteps",
        "Ridge & Mound",
        "Sand Hollow",
        "Under The Bark — Breakdown",
        "Stream Bank Convergence",
    ]
    assert tuple((s["start_bar"], s["end_bar"]) for s in amap["sections"]) == (
        (1, 16),
        (17, 36),
        (37, 56),
        (57, 72),
        (73, 92),
        (93, 112),
    )
    assert set(dune_song.ARRANGEMENT_GRID) == set(dune_cfg.TRACK_NAMES)


def test_obsidian_dune_visualizer_headless_scorpion_journey(monkeypatch):
    """Headless smoke check for visualizer_obsidian_dune verifying walk, climb, dig & hide states."""
    assert cli_main.resolve_visualizer_module("obsidian_dune") == "visualizer_obsidian_dune"
    assert cli_main._load_visualizer("obsidian_dune") is dune_vis
    cli_args = cli_main.parse_args(
        ["--track", "obsidian_dune", "--render", "--stems", "--export-video"]
    )
    assert cli_args.track == "obsidian_dune"
    assert cli_args.render is True and cli_args.stems is True and cli_args.export_video is True

    # Build fast synthetic 231.7s multi-stem audio covering all 6 sections
    amap = dune_song.build_arrangement_map()
    sr_fast = 1000
    dur_s = float(amap["duration_seconds"])
    n_s = int(round(sr_fast * dur_s))
    t_s = np.arange(n_s, dtype=np.float32) / float(sr_fast)
    master = (0.30 * np.sin(2.0 * math.pi * 73.4 * t_s) + 0.18 * np.sin(2.0 * math.pi * 293.7 * t_s)).astype(np.float32)
    bass = (0.45 * np.sin(2.0 * math.pi * 73.4 * t_s)).astype(np.float32)
    kalimba = (0.32 * np.sin(2.0 * math.pi * 293.7 * t_s)).astype(np.float32)
    drums = (0.28 * np.sin(2.0 * math.pi * 180.0 * t_s)).astype(np.float32)

    fps_test = 15
    adata = dune_vis.extract_obsidian_dune_audio_data(
        master,
        sr_fast,
        amap,
        fps=fps_test,
        bass_mono=bass,
        kalimba_mono=kalimba,
        drums_mono=drums,
    )
    assert set(adata.loaded_stems) == {"bass", "kalimba_motif", "drums_idm"}
    assert np.allclose(adata.beat_2x, adata.beat_1x * 2.0)

    sim = dune_vis.simulate_scorpion_journey(adata)
    # All 5 scorpion behaviors must occur across the 112-bar journey
    assert set(sim.behaviors_seen) == {"walk", "alert_pause", "climb", "dig", "hide_under_bark"}

    def _frame_for_bar(bar_num: float) -> int:
        sec = (bar_num - 1.0) * (dune_cfg.SAMPLES_PER_BAR / float(dune_cfg.SAMPLE_RATE))
        return int(np.clip(round(sec * fps_test), 0, adata.total_frames - 1))

    f_walk = _frame_for_bar(6.0)
    f_alert = _frame_for_bar(23.5)
    f_climb = _frame_for_bar(29.0)
    f_dig = _frame_for_bar(64.0)
    f_hide = _frame_for_bar(82.0)
    f_stream = _frame_for_bar(98.0)

    assert sim.states[f_walk].behavior == "walk"
    assert sim.states[f_alert].behavior == "alert_pause"
    assert sim.states[f_climb].behavior == "climb"
    assert sim.states[f_dig].behavior == "dig"
    assert sim.states[f_hide].behavior == "hide_under_bark"
    assert sim.states[f_stream].behavior == "walk"

    # Digging kicks up active sand/soil particles; hiding crouches low beneath the curved bark slab
    assert len(sim.dig_frames[f_dig]) > 0
    assert sim.states[f_hide].hide_crouch > 0.85
    assert sim.states[f_alert].tail_lift > sim.states[f_hide].tail_lift + 0.45

    # Headless Pygame rendering smoke check across walk, climb, dig & hide-under-bark frames
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    monkeypatch.setenv("SDL_AUDIODRIVER", "dummy")
    import pygame  # noqa: E402

    pygame.init()
    try:
        renderer = dune_vis.ObsidianDuneRenderer(pygame, adata, sim)
        rendered: dict[str, np.ndarray] = {}
        for label, f_idx in (
            ("walk", f_walk),
            ("climb", f_climb),
            ("dig", f_dig),
            ("hide_under_bark", f_hide),
        ):
            surf = renderer.render_frame(f_idx)
            assert surf.get_size() == (dune_vis.NATIVE_W, dune_vis.NATIVE_H)
            assert renderer.last_behavior == label
            arr = pygame.surfarray.array3d(surf).copy()
            assert float(np.std(arr)) > 12.0
            rendered[label] = arr

        assert not np.array_equal(rendered["walk"], rendered["climb"])
        assert not np.array_equal(rendered["dig"], rendered["hide_under_bark"])
    finally:
        pygame.quit()






def test_boreal_night_watch_timing_arrangement_and_patterns():
    """Verify boreal_night_watch: 82 BPM, 92 bars (269.27s), 6 sections, harmony and layers."""
    sr = config.SAMPLE_RATE
    spb = boreal_cfg.SAMPLES_PER_BAR
    assert boreal_cfg.TRACK_ID == "boreal_night_watch"
    assert boreal_cfg.BPM == 82
    assert boreal_cfg.SAMPLES_PER_BEAT == 32268
    assert boreal_cfg.SAMPLES_PER_BAR == 129072
    assert boreal_cfg.TOTAL_BARS == 92
    assert boreal_cfg.TOTAL_SAMPLES == 11_874_624 == 129072 * 92
    assert math.isclose(boreal_cfg.TOTAL_DURATION_SECONDS, 269.2659, abs_tol=0.01)
    assert 240.0 <= boreal_cfg.TOTAL_DURATION_SECONDS <= 300.0
    assert boreal_cfg.step_to_sample(8) == spb // 2
    assert boreal_cfg.bar_to_sample(92) == boreal_cfg.TOTAL_SAMPLES
    assert boreal_cfg.TRACK_NAMES == (
        "drums_lofi", "sub_bass", "mid_bass", "rhodes_chords", "wistful_lead", "hand_drum",
    )
    assert [boreal_cfg.HARMONY_TRACK.chord_at(b).name for b in range(1, 9)] == [
        "Fm9", "Bb13", "Dbmaj7", "C7alt", "Abmaj7", "Gm7", "Fm9", "Eb6/9",
    ]
    assert get_track("boreal_night_watch").module_path == "tracks.boreal_night_watch.song"
    for name in ("drums_lofi", "rhodes_chords", "wistful_lead", "hand_drum"):
        assert name in player.TRACK_COLORS
    assert cli_main.VISUALIZER_MODULES["boreal_night_watch"] == "visualizer_boreal_night_watch"

    # Bass roots are sub-115 Hz anchors
    for root in boreal_cfg.BASS_ROOTS_8BAR:
        assert boreal_cfg.freq_of(root) < 115.0

    # Arrangement map: 6 sections / 92 bars / required keys
    amap = boreal_song.build_arrangement_map()
    assert amap["audio_file"] == "master.ogg"
    assert amap["bpm"] == 82 and amap["total_bars"] == 92 and len(amap["bars"]) == 92
    assert amap["master_peak_dbfs"] == -1.4
    assert [s_["name"] for s_ in amap["sections"]] == [
        "Dusk Perch", "Quiet Canopy", "Moonlit Vigil", "Meadow Watch — Breakdown",
        "Deep Focus Groove", "Pre-Dawn Roost",
    ]
    assert tuple((s_["start_bar"], s_["end_bar"]) for s_ in amap["sections"]) == (
        (1, 12), (13, 28), (29, 48), (49, 64), (65, 80), (81, 92),
    )
    assert set(boreal_song.ARRANGEMENT_GRID) == set(boreal_cfg.TRACK_NAMES)
    assert amap["bars"][48]["scene"] == "meadow" and amap["bars"][47]["scene"] == "forest"
    assert amap["bars"][64]["scene"] == "forest"
    assert amap["bars"][0]["tracks"]["wistful_lead"]["active"] is False
    assert amap["bars"][29]["tracks"]["wistful_lead"]["active"] is True
    assert amap["bars"][82]["tracks"]["rhodes_chords"]["lp_cutoff_hz"] < 1600.0
    assert amap["bars"][-1]["tracks"]["rhodes_chords"]["lp_cutoff_hz"] > 420.0
    assert [m_["start_bar"] for m_ in amap["meadow_cuts"]] == [21, 45, 49, 77]

    # Lead/bell negative space ~45-55% and 8-bar lead loop sanity
    assert 0.42 <= boreal_patterns.lead_negative_space_ratio() <= 0.58

    drums, sc = boreal_patterns.drums_lofi_loop(2, mode="pocket")
    assert drums.shape == sc.shape == (2 * spb, 2) and np.isfinite(drums).all()
    assert float(np.max(np.abs(drums))) > 0.2 and float(np.max(np.abs(sc))) > 0.05
    sub = boreal_patterns.sub_bass_loop(4)
    assert sub.shape == (4 * spb, 2) and np.array_equal(sub[:, 0], sub[:, 1])
    mid = boreal_patterns.mid_bass_loop(4)
    assert mid.shape == (4 * spb, 2) and float(np.max(np.abs(mid))) > 0.05
    lead = boreal_patterns.wistful_lead_loop(4, variant="theme")
    bells = boreal_patterns.wistful_lead_loop(4, variant="counter")
    assert lead.shape == bells.shape == (4 * spb, 2) and not np.allclose(lead, bells)
    # Rest windows (beats 3-4 of each call/response half) stay quiet apart from delay tails
    assert float(np.max(np.abs(lead))) > 0.02
    # Gentle, rapid, high-pitched F Dorian hand_drum layer (zero white-noise/water hiss)
    hd_roll = boreal_patterns.hand_drum_loop(4, mode="rolling")
    hd_sparse = boreal_patterns.hand_drum_loop(4, mode="sparse")
    assert hd_roll.shape == hd_sparse.shape == (4 * spb, 2) and np.isfinite(hd_roll).all()
    assert 0.05 < float(np.max(np.abs(hd_roll))) <= 1.0
    assert float(np.sqrt(np.mean(hd_roll ** 2))) > float(np.sqrt(np.mean(hd_sparse ** 2)))


def test_boreal_night_watch_visualizer_headless_owl_choreography(monkeypatch):
    """Headless smoke test: roost, head snap, preen, meadow hunt cut and landing frames."""
    assert cli_main.resolve_visualizer_module("boreal_night_watch") == "visualizer_boreal_night_watch"
    assert cli_main._load_visualizer("boreal_night_watch") is boreal_vis
    assert boreal_vis.PREVIEW_FPS == 60 and boreal_vis.FPS == 30
    assert (boreal_vis.PREVIEW_W, boreal_vis.PREVIEW_H) == (960, 720)
    assert (boreal_vis.EXPORT_W, boreal_vis.EXPORT_H) == (1280, 960)

    sr = config.SAMPLE_RATE
    amap = boreal_song.build_arrangement_map()
    n = int(sr * 270.0)
    rng = np.random.default_rng(5)
    t_axis = np.arange(n, dtype=np.float32) / sr
    master = (0.2 * np.sin(2 * np.pi * 110.0 * t_axis) * (0.6 + 0.4 * np.sin(2 * np.pi * t_axis * 1.36))
              + 0.03 * rng.standard_normal(n)).astype(np.float32)
    adata = boreal_vis.extract_boreal_audio_data(master, sr, amap, fps=30, lead_mono=np.abs(master))
    assert adata.total_frames == int(round(n / sr * 30))
    assert adata.cuts[2] == (49, 64, "breakdown_hunt")
    assert np.all(np.diff(adata.beat_1x) > 0) and np.allclose(adata.beat_2x, adata.beat_1x * 2.0)
    sim = boreal_vis.simulate_owl(adata)

    def frame(bar: float) -> int:
        return int((bar - 1.0) * 4 * 60.0 / 82.0 * 30)

    assert sim.states[frame(10)].scene == "forest" and sim.states[frame(10)].pose in ("roost", "head_turn")
    # 4-shot perch-and-pounce hunting sequence (no mid-air hovering)
    assert sim.states[frame(50.5)].scene == "meadow" and sim.states[frame(50.5)].pose == "perch_watch"
    assert sim.states[frame(56.0)].pose == "grass_voles" and sim.states[frame(56.0)].meadow_shot == "grass_voles"
    assert sim.states[frame(58.5)].pose == "head_lock" and sim.states[frame(60.4)].pose == "launch"
    st_swoop = sim.states[frame(62.4)]
    assert st_swoop.pose == "swoop" and st_swoop.flight_blend == 1.0 and 0.52 <= st_swoop.body_pitch <= 0.80
    assert st_swoop.head_pitch <= -0.45
    st_strike = sim.states[frame(64.75)]
    assert st_strike.pose == "strike_flare" and st_strike.landing_flare > 0.5 and st_strike.body_pitch < -0.2
    # Forest return: forward approach followed by explicit braking landing flare
    f_ret = frame(65.0)
    assert sim.states[f_ret + 15].scene == "forest" and sim.states[f_ret + 15].pose == "approach"
    st_flare = sim.states[f_ret + 56]
    assert st_flare.pose == "landing_flare" and st_flare.landing_flare > 0.8
    assert st_flare.body_pitch < -0.40 and st_flare.tail_spread > 1.3
    assert sim.states[frame(21.3)].scene == "meadow"  # brief drop-in cut
    assert any(st_.pose == "preen" for st_ in sim.states)
    assert not any(st_.pose == "hover" for st_ in sim.states)
    # Head yaw stays within +/-110 degrees snap range (preen turns up to ~112 degrees)
    yaws = [abs(st_.head_yaw) for st_ in sim.states if st_.scene == "forest" and st_.pose != "preen"]
    assert max(yaws) <= 1.93 + 1e-3
    # Mostly roosting: majority of forest frames are roost/head_turn/preen on the branch
    forest = [st_ for st_ in sim.states if st_.scene == "forest"]
    assert len(forest) > 0.6 * len(sim.states)

    # Complete low-poly vole mesh: all vertices parented near (x, ground_y, z), not orphaned at origin
    v_mesh = boreal_vis.build_vole(-1.55, 2.45, 0.8, 0.3).compile()
    assert v_mesh["faces"].shape[0] > 80
    assert float(np.max(np.abs(v_mesh["verts"][:, 0] - (-1.55)))) < 0.45
    assert float(np.max(np.abs(v_mesh["verts"][:, 2] - 2.45))) < 0.45

    # Sky-locked moon projection depends ONLY on camera rotation (zero translation parallax)
    rot_id = np.eye(3, dtype=np.float32)
    m_xy_a = boreal_vis.project_sky_direction(boreal_vis.MOON_WORLD_DIR, rot_id, 480, 360)
    m_xy_b = boreal_vis.project_sky_direction(boreal_vis.MOON_WORLD_DIR, rot_id, 480, 360)
    assert m_xy_a is not None and m_xy_a == m_xy_b
    m_xy_rot = boreal_vis.project_sky_direction(
        boreal_vis.MOON_WORLD_DIR, boreal_vis.rot_y(0.25), 480, 360
    )
    assert m_xy_rot is not None and abs(m_xy_rot[0] - m_xy_a[0]) > 20.0

    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    monkeypatch.setenv("SDL_AUDIODRIVER", "dummy")
    import pygame  # noqa: E402

    pygame.init()
    try:
        renderer = boreal_vis.BorealRenderer(pygame, adata, sim)
        shots: dict[str, np.ndarray] = {}
        for label, f_idx in (
            ("roost", frame(10)),
            ("perch_watch", frame(50.5)),
            ("grass_voles", frame(56.0)),
            ("swoop", frame(62.4)),
            ("landing_flare", f_ret + 56),
        ):
            surf = renderer.render_frame(f_idx)
            assert surf.get_size() == (boreal_vis.NATIVE_W, boreal_vis.NATIVE_H)
            assert renderer.last_pose == sim.states[f_idx].pose
            arr = pygame.surfarray.array3d(surf).copy()
            assert float(np.std(arr)) > 10.0
            shots[label] = arr
        assert not np.array_equal(shots["roost"], shots["perch_watch"])
        assert not np.array_equal(shots["grass_voles"], shots["swoop"])
        assert not np.array_equal(shots["swoop"], shots["landing_flare"])
    finally:
        pygame.quit()


def test_thunder_surge_groovebox_primitives():
    """Verify PatternChainSequencer, SidechainPumpMatrix, AccentFlangerDriveMacro & ProbabilityFillGrid."""
    import json

    sr = config.SAMPLE_RATE
    spb = thunder_cfg.SAMPLES_PER_BAR  # 73500 @ 144 BPM

    # 1) PatternChainSequencer: auto 4th-bar turnaround fill, repeat mutation & CUTOUT silence
    click_a = synth.synth_agro_kick(duration=0.12, drive=3.0)
    click_fill = synth.synth_agro_snare(duration=0.14, drive=3.0)
    patterns = {
        "A": [
            groovebox.StepEvent(0, "k", velocity=1.0),
            groovebox.StepEvent(6, "k", velocity=0.9),
            groovebox.StepEvent(10, "k", velocity=0.95),
        ],
        "FILL": [
            groovebox.StepEvent(4, "s", velocity=1.0),
            groovebox.StepEvent(12, "s", velocity=1.0, ratchet=2),
            groovebox.StepEvent(14, "s", velocity=0.95, ratchet=2),
        ],
    }
    chain = (
        groovebox.ChainSlot("A", repeats=4, mutate_on_repeat=True, mutation_mode="syncopate"),
        groovebox.ChainSlot("CUTOUT", repeats=1),
    )
    seq = groovebox.PatternChainSequencer(spb, fill_every=4, fill_pattern_id="FILL", seed=7601)
    plan = seq.plan_chain(chain, patterns)
    assert len(plan) == 5
    assert plan[0]["resolved_id"] == "A" and plan[0]["is_mutated"] is False
    assert plan[1]["resolved_id"] == "A" and plan[1]["is_mutated"] is True
    assert plan[3]["resolved_id"] == "FILL" and plan[3]["is_fill"] is True
    assert plan[4]["is_cutout"] is True
    rendered_chain = seq.render_chain(
        chain,
        patterns,
        voice_fn=lambda tag, _d, _v: click_fill if tag == "s" else click_a,
    )
    assert rendered_chain.shape == (5 * spb, 2)
    assert rendered_chain.dtype == np.float32 and np.isfinite(rendered_chain).all()
    assert float(np.max(np.abs(rendered_chain[: 4 * spb]))) > 0.2
    assert float(np.max(np.abs(rendered_chain[4 * spb :]))) == 0.0  # Exact CUTOUT silence

    # 2) SidechainPumpMatrix: per-stem depth, slope & sub_only/mid_high/full routing
    n_sc = spb
    kick_trig = synth.make_stereo_buffer(n_sc)
    snare_trig = synth.make_stereo_buffer(n_sc)
    synth.mix_into(kick_trig, click_a, 0, gain=1.0)
    synth.mix_into(snare_trig, click_fill, spb // 4, gain=0.9)
    t_ax = np.arange(n_sc, dtype=np.float64) / float(sr)
    tone_sub = np.column_stack((np.sin(2 * np.pi * 60.0 * t_ax), np.sin(2 * np.pi * 60.0 * t_ax))).astype(np.float32)
    tone_reese = np.column_stack((np.sin(2 * np.pi * 320.0 * t_ax), np.sin(2 * np.pi * 320.0 * t_ax))).astype(np.float32)
    tone_lead = np.column_stack((np.sin(2 * np.pi * 880.0 * t_ax), np.sin(2 * np.pi * 880.0 * t_ax))).astype(np.float32)
    matrix = groovebox.SidechainPumpMatrix(
        targets=(
            groovebox.PumpTarget("reese_mid", depth=0.78, release_ms=95.0, slope=1.15, band_mode="mid_high"),
            groovebox.PumpTarget("sub_bass", depth=0.55, release_ms=70.0, slope=0.85, band_mode="sub_only"),
            groovebox.PumpTarget("cowbell_lead", depth=0.38, release_ms=85.0, slope=1.0, band_mode="full"),
        ),
        kick_weight=1.0,
        snare_weight=0.65,
    )
    ducked, envs = matrix.process_stems(
        {"reese_mid": tone_reese, "sub_bass": tone_sub, "cowbell_lead": tone_lead},
        kick_trig,
        snare_trig,
    )
    # Reese ducks deeper than lead (min env ~0.22 vs ~0.62)
    assert float(np.min(envs["reese_mid"])) < float(np.min(envs["sub_bass"])) < float(np.min(envs["cowbell_lead"]))
    for k, arr in ducked.items():
        assert arr.shape == (n_sc, 2) and np.isfinite(arr).all()
        assert float(np.sqrt(np.mean(arr ** 2))) < float(np.sqrt(np.mean(tone_reese ** 2)))

    # 3) AccentFlangerDriveMacro: comb-flanger sweep + drive ramp + stutter + JSON telemetry
    macro = groovebox.AccentFlangerDriveMacro(
        spb,
        rate_schedule=((1.0, "1/8"), (1.0, "1/16")),
        drive_start=1.6,
        drive_end=5.2,
        stutter_division="1/16",
        stutter_bars=(1,),
        stutter_reverse=True,
        seed=7701,
    )
    two_bars = np.tile(tone_reese * 0.5 + tone_lead * 0.35, (2, 1))
    fx_out = macro.apply(two_bars, wet=0.85)
    assert fx_out.shape == two_bars.shape and fx_out.dtype == np.float32 and np.isfinite(fx_out).all()
    assert not np.allclose(fx_out, two_bars)
    telemetry = macro.render_automation(two_bars.shape[0], start_bar=9, label="Test Macro", track="cowbell_lead")
    encoded = json.dumps(telemetry)
    assert "Test Macro" in encoded and telemetry["start_bar"] == 9 and telemetry["end_bar"] == 10
    assert telemetry["drive_range"] == [1.6, 5.2]

    # 4) ProbabilityFillGrid: conditional Euclidean grid + accelerating 16th/32nd pressure ramps
    pfg = groovebox.ProbabilityFillGrid(spb, seed=7801)
    grid_ev = pfg.build_bar_grid(hat_pulses=11, snare_pulses=5, ramp_beats=1.5)
    conds = {ev.condition for ev in grid_ev}
    assert {"1:2", "2:2", "4:4", "fill"}.issubset(conds)
    assert any(ev.condition == "fill" and ev.ratchet >= 2 for ev in grid_ev)
    hat_hit = synth.synth_trap_hihat(duration=0.04, seed=7802)
    fill_audio = pfg.render_pressure_fill(
        4, hat_voice=hat_hit, snare_voice=click_fill, fill_bars=(3,), ramp_beats=1.5
    )
    assert fill_audio.shape == (4 * spb, 2) and np.isfinite(fill_audio).all()
    # Final fill bar carries higher transient energy than bar 1
    bar1_rms = float(np.sqrt(np.mean(fill_audio[:spb] ** 2)))
    bar4_rms = float(np.sqrt(np.mean(fill_audio[3 * spb :] ** 2)))
    assert bar4_rms > bar1_rms


def test_thunder_surge_suite_timing_patterns_and_maps():
    """Verify thunder_surge (144 BPM, 52 bars), slowed (0.85x) & ultra_slowed (0.72x) suite."""
    assert thunder_cfg.TRACK_ID == "thunder_surge"
    assert thunder_cfg.BPM == 144
    assert thunder_cfg.SAMPLES_PER_BEAT == 18375
    assert thunder_cfg.SAMPLES_PER_BAR == 73500
    assert thunder_cfg.TOTAL_BARS == 52
    assert thunder_cfg.TOTAL_SAMPLES == 73500 * 52 == 3_822_000
    assert math.isclose(thunder_cfg.TOTAL_DURATION_SECONDS, 86.6667, abs_tol=0.01)
    assert 85.0 <= thunder_cfg.TOTAL_DURATION_SECONDS <= 95.0

    # Slowed (0.85x + 1.6s tail) & Ultra Slowed (0.72x + 3.8s tail) exact sample counts & durations
    slow_cfg = thunder_cfg.SLOWED_CONFIG
    ultra_cfg = thunder_cfg.ULTRA_SLOWED_CONFIG
    assert slow_cfg.speed_ratio == 0.85
    assert slow_cfg.total_samples == int(round(3_822_000 / 0.85)) + int(round(1.6 * config.SAMPLE_RATE))
    assert math.isclose(slow_cfg.total_duration_seconds, 103.56, abs_tol=0.05)
    assert ultra_cfg.speed_ratio == 0.72
    assert ultra_cfg.total_samples == int(round(3_822_000 / 0.72)) + int(round(3.8 * config.SAMPLE_RATE))
    assert math.isclose(ultra_cfg.total_duration_seconds, 124.17, abs_tol=0.05)

    # Registration, TRACK_COLORS, and visualizer wiring for all 3 variants
    for tid in ("thunder_surge", "thunder_surge_slowed", "thunder_surge_ultra_slowed"):
        assert get_track(tid).name == tid
        assert cli_main.resolve_visualizer_module(tid) == "visualizer_thunder_surge"
    assert len(thunder_cfg.TRACK_NAMES) == 7
    assert "lead_melody" in thunder_cfg.TRACK_NAMES
    colors = [player.TRACK_COLORS[t] for t in thunder_cfg.TRACK_NAMES]
    assert len(set(colors)) == 7

    # Archived v1 motif integrity & sparser v2 percussion comparison
    assert thunder_surge_v1_patterns.TEMPO_BPM == 144
    assert len(thunder_surge_v1_patterns.COWBELL_STEPS_V1) == 10
    v1_perc = thunder_surge_v1_patterns.perc_industrial_v1_loop(2, intense=False)
    v2_perc = thunder_patterns.perc_industrial_loop(2, intense=False)
    assert v1_perc.shape == v2_perc.shape == (2 * thunder_cfg.SAMPLES_PER_BAR, 2)
    assert float(np.sqrt(np.mean(v2_perc ** 2))) < float(np.sqrt(np.mean(v1_perc ** 2))) * 0.80

    # Arrangement maps, dialed-back 1.38-1.45 drive & varispeed_ratio metadata
    for mod, expected_ratio, expected_id in (
        (thunder_song, 1.0, "thunder_surge"),
        (thunder_slow_song, 0.85, "thunder_surge_slowed"),
        (thunder_ultra_song, 0.72, "thunder_surge_ultra_slowed"),
    ):
        amap = mod.build_arrangement_map()
        assert amap["track_name"] == expected_id
        assert amap["audio_file"] == "master.ogg"
        assert amap["total_bars"] == 52 and len(amap["bars"]) == 52
        assert math.isclose(amap["varispeed_ratio"], expected_ratio, abs_tol=1e-6)
        assert [s_["name"] for s_ in amap["sections"]] == [
            "Storm Front Surge",
            "High-Voltage Drop I",
            "Eye of the Squall — Half-Time Tension",
            "Overload Drop II",
            "Dissipating Surge Outro",
        ]
        for sec_m in amap["sections"]:
            assert 1.37 <= sec_m["drive_range"][0] <= 1.46
            assert 1.37 <= sec_m["drive_range"][1] <= 1.46
        # Eye of the Squall (Bars 25-32): bass dropout active -> sub_bass & reese_mid inactive
        for b_num in range(25, 33):
            tr = amap["bars"][b_num - 1]["tracks"]
            assert tr["sub_bass"]["active"] is False
            assert tr["reese_mid"]["active"] is False
            assert tr["lead_melody"]["active"] is True
        assert amap["bars"][20]["tracks"]["dark_choir_synth"]["clip"] == "choir_chorus"
        assert amap["bars"][44]["tracks"]["dark_choir_synth"]["clip"] == "choir_chorus"
        assert any(k["param"] == "flanger_drive_macro" for k in amap["knob_automations"])

    # Verify exact D Phrygian carrying lead melody notes & non-overlapping CallResponse separation
    assert [row[2] for row in thunder_patterns.CARRYING_MELODY_CALL] == [
        "D4", "Eb4", "G4", "Ab4", "G4", "Eb4", "D4", "C4",
    ]
    assert [row[2] for row in thunder_patterns.CARRYING_MELODY_ANSWER] == [
        "D4", "F4", "G4", "Bb4", "A4", "G4", "Eb4", "D4",
    ]
    spb = thunder_cfg.SAMPLES_PER_BAR
    lead_4, cb_4 = thunder_patterns.melody_and_cowbell_pair_loop(4, octave_lift=False, phaser_warp=True)
    assert lead_4.shape == cb_4.shape == (4 * spb, 2)
    assert np.isfinite(lead_4).all() and np.isfinite(cb_4).all()
    assert float(np.max(np.abs(lead_4))) > 0.10 and float(np.max(np.abs(cb_4))) > 0.08
    # CallResponseSequencer keeps melody & cowbell in non-overlapping pockets
    lead_env = np.sqrt(np.mean(lead_4 ** 2, axis=1))
    cb_env = np.sqrt(np.mean(cb_4 ** 2, axis=1))
    overlap = float(np.mean((lead_env > 0.05) & (cb_env > 0.05)))
    assert overlap < 0.02

    # Pattern sanity: steady drums, mono <115 Hz sub_bass, saturated reese_mid, perc & choir
    drums, k_trig, s_trig = thunder_patterns.drums_agro_block(4, mode="drop1")
    assert drums.shape == k_trig.shape == s_trig.shape == (4 * spb, 2)
    assert np.isfinite(drums).all() and float(np.max(np.abs(drums))) > 0.25
    sub, reese, cuts = thunder_patterns.render_sub_and_reese_block(4, drive=5.2, climax=True, section_start_bar=33)
    assert sub.shape == reese.shape == (4 * spb, 2) and len(cuts) >= 1
    assert np.array_equal(sub[:, 0], sub[:, 1])  # Strictly mono sub_bass
    c0, c1 = cuts[0]
    assert float(np.max(np.abs(sub[c0 + 200 : c1 - 200]))) < 1e-6
    for clip in (
        thunder_patterns.perc_industrial_loop(2, intense=True),
        thunder_patterns.lead_melody_loop(2, octave_lift=True),
        thunder_patterns.cowbell_lead_loop(2, drive=5.0, phaser_warp=True),
        thunder_patterns.dark_choir_synth_loop(2, include_chorus_hook=True, formant_sweep=True),
    ):
        assert clip.shape == (2 * spb, 2) and clip.dtype == np.float32 and np.isfinite(clip).all()
        assert float(np.max(np.abs(clip))) > 0.05


def test_thunder_surge_visualizer_puddle_cuts_and_varispeed(monkeypatch):
    """Verify puddle cutaways (>= 2.6s holds), varispeed rain/lightning scaling & headless render."""
    for tid in ("thunder_surge", "thunder_surge_slowed", "thunder_surge_ultra_slowed"):
        assert cli_main.resolve_visualizer_module(tid) == "visualizer_thunder_surge"
        assert cli_main._load_visualizer(tid) is thunder_vis
    assert (thunder_vis.PREVIEW_W, thunder_vis.PREVIEW_H, thunder_vis.PREVIEW_FPS) == (960, 720, 60)
    assert (thunder_vis.EXPORT_W, thunder_vis.EXPORT_H, thunder_vis.FPS) == (1280, 960, 30)

    # Varispeed ratio resolution & rain/puddle/lightning physics scaling
    r_norm = thunder_vis.resolve_varispeed_ratio("thunder_surge", thunder_song.build_arrangement_map())
    r_slow = thunder_vis.resolve_varispeed_ratio("thunder_surge_slowed", thunder_slow_song.build_arrangement_map())
    r_ultra = thunder_vis.resolve_varispeed_ratio("thunder_surge_ultra_slowed", thunder_ultra_song.build_arrangement_map())
    assert (r_norm, r_slow, r_ultra) == (1.0, 0.85, 0.72)

    rain_n, pud_n, light_n = thunder_vis.compute_storm_physics_scales(r_norm)
    rain_s, pud_s, light_s = thunder_vis.compute_storm_physics_scales(r_slow)
    rain_u, pud_u, light_u = thunder_vis.compute_storm_physics_scales(r_ultra)
    assert (rain_n, pud_n, light_n) == (1.0, 1.0, 1.0)
    assert math.isclose(rain_s, 0.85, abs_tol=1e-4) and math.isclose(pud_s, 0.85, abs_tol=1e-4)
    assert math.isclose(rain_u, 0.72, abs_tol=1e-4) and math.isclose(pud_u, 0.72, abs_tol=1e-4)
    assert 0.85 <= light_s <= 0.91 and 0.75 <= light_u <= 0.81
    assert light_n > light_s > light_u

    # Camera puddle cutaways strictly hold >= 2.6s
    sched_norm = thunder_vis.build_camera_schedule(86.67, varispeed_ratio=1.0)
    puddle_wins = [w for w in sched_norm if w.mode == "puddle"]
    assert len(puddle_wins) >= 3
    for w in puddle_wins:
        assert (w.end_sec - w.start_sec) >= thunder_vis.MIN_PUDDLE_HOLD_SEC

    # Synthetic audio extraction + lightning duration scaling comparison (Normal vs Ultra Slowed)
    sr = config.SAMPLE_RATE
    t_ax = np.arange(int(sr * 20.0), dtype=np.float32) / float(sr)
    # Periodic snare/drop pulses every 2.0 s to trigger lightning reliably
    pulses = np.exp(-(((t_ax % 2.0) / 0.04) ** 2))
    synth_mono = (0.35 * pulses * np.sin(2 * np.pi * 120.0 * t_ax)).astype(np.float32)

    ad_norm = thunder_vis.extract_thunder_audio_data(
        synth_mono, sr, thunder_song.build_arrangement_map(), track_name="thunder_surge", fps=30
    )
    ad_ultra = thunder_vis.extract_thunder_audio_data(
        synth_mono, sr, thunder_ultra_song.build_arrangement_map(), track_name="thunder_surge_ultra_slowed", fps=30
    )
    assert ad_norm.rain_rate_scale == 1.0 and math.isclose(ad_ultra.rain_rate_scale, 0.72, abs_tol=1e-4)
    st_norm = thunder_vis.simulate_lightning_strikes(ad_norm, seed=9101)
    st_ultra = thunder_vis.simulate_lightning_strikes(ad_ultra, seed=9101)
    assert len(st_norm) >= 2 and len(st_ultra) >= 2
    mean_dur_norm = float(np.mean([s.duration_sec for s in st_norm]))
    mean_dur_ultra = float(np.mean([s.duration_sec for s in st_ultra]))
    assert mean_dur_ultra > mean_dur_norm * 1.15  # Ultra slowed bolts linger visibly slower

    # Organic irregular multi-lobed low-poly puddle geometry & containment checks
    polys = thunder_vis.build_irregular_puddle_polygons(240.0, 210.0, 175.0, 105.0, num_verts=32, seed=9401)
    assert set(polys) == {"mud_bank", "water", "meniscus", "deep_core"}
    assert 24 <= len(polys["water"]) <= 36
    # Verify clearly non-elliptical radial variation (multi-harmonic lobes/coves)
    r_water = np.array(
        [math.hypot((px - 240.0) / 175.0, (py - 210.0) / 105.0) for px, py in polys["water"]],
        dtype=np.float32,
    )
    r_mud = np.array(
        [math.hypot((px - 240.0) / 175.0, (py - 210.0) / 105.0) for px, py in polys["mud_bank"]],
        dtype=np.float32,
    )
    r_men = np.array(
        [math.hypot((px - 240.0) / 175.0, (py - 210.0) / 105.0) for px, py in polys["meniscus"]],
        dtype=np.float32,
    )
    r_core = np.array(
        [math.hypot((px - 240.0) / 175.0, (py - 210.0) / 105.0) for px, py in polys["deep_core"]],
        dtype=np.float32,
    )
    assert float(np.std(r_water)) > 0.08
    assert float(np.mean(r_mud)) > float(np.mean(r_water)) > float(np.mean(r_men)) > float(np.mean(r_core))
    assert thunder_vis.point_in_polygon(240.0, 210.0, polys["water"]) is True
    assert thunder_vis.point_in_polygon(5.0, 5.0, polys["water"]) is False

    # Headless Pygame render smoke test for both vista and puddle shots
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    monkeypatch.setenv("SDL_AUDIODRIVER", "dummy")
    import pygame  # noqa: E402

    pygame.init()
    try:
        renderer = thunder_vis.ThunderSurgeRenderer(pygame, ad_norm, seed=9301)
        f_vista = int(2.0 * 30)
        puddle_w = next(w for w in ad_norm.shots if w.mode == "puddle")
        f_puddle = int((puddle_w.start_sec + 0.5) * 30)

        surf_vista = renderer.render_frame(f_vista)
        assert surf_vista.get_size() == (thunder_vis.NATIVE_W, thunder_vis.NATIVE_H)
        assert renderer.last_shot_mode == "vista"
        arr_vista = pygame.surfarray.array3d(surf_vista).copy()
        assert float(np.std(arr_vista)) > 8.0

        surf_puddle = renderer.render_frame(f_puddle)
        assert renderer.last_shot_mode == "puddle"
        arr_puddle = pygame.surfarray.array3d(surf_puddle).copy()
        assert float(np.std(arr_puddle)) > 6.0
        assert not np.array_equal(arr_vista, arr_puddle)
    finally:
        pygame.quit()


def test_pacific_meadow_timing_harmony_patterns_and_map():
    """Verify pacific_meadow 112 BPM timing, F Lydian/Dorian harmony, synth stems & map."""
    assert meadow_cfg.TRACK_NAME == "pacific_meadow"
    assert meadow_cfg.BPM == 112
    assert meadow_cfg.SAMPLE_RATE == 44100
    assert meadow_cfg.SAMPLES_PER_BEAT == 23625
    assert meadow_cfg.SAMPLES_PER_BAR == 94500
    assert meadow_cfg.TOTAL_BARS == 96
    assert meadow_cfg.TOTAL_SAMPLES == 96 * 94500
    assert meadow_cfg.step_to_sample(16) == meadow_cfg.SAMPLES_PER_BAR
    assert meadow_cfg.bar_to_sample(96) == meadow_cfg.TOTAL_SAMPLES

    # Archived v1 & v2 motif integrity
    assert pacific_meadow_v1_melody.TEMPO_BPM == 102
    assert len(pacific_meadow_v1_melody.KALIMBA_V1_HOOK_4BAR) == 14
    assert len(pacific_meadow_v1_melody.BELL_V1_RESPONSE_8BAR) == 8
    assert pacific_meadow_v2_melody.TEMPO_BPM == 112
    assert len(pacific_meadow_v2_melody.SYNTH_LEAD_V2_8BAR) == 32

    # Registry, CLI, layer list & player deck colors
    assert get_track("pacific_meadow").name == "pacific_meadow"
    assert list(meadow_cfg.TRACK_NAMES) == [
        "drums_groove",
        "perc_air",
        "sub_bass",
        "groove_bass",
        "synth_lead",
        "arp_synth",
        "meadow_pads",
    ]
    assert cli_main.VISUALIZER_MODULES["pacific_meadow"] == "visualizer_pacific_meadow"
    assert cli_main.resolve_visualizer_module("pacific_meadow") == "visualizer_pacific_meadow"
    for layer in meadow_cfg.TRACK_NAMES:
        assert layer in player.TRACK_COLORS

    # Flipped Modal Arc: F Dorian (Bars 1-64) -> F Lydian (Bars 65-96)
    assert [meadow_cfg.HARMONY_TRACK.chord_at(b).name for b in range(1, 5)] == [
        "Fm9", "Bb13", "Dbmaj7", "Eb6/9",
    ]
    assert [meadow_cfg.HARMONY_TRACK.chord_at(b).name for b in range(65, 69)] == [
        "Fmaj9", "G/F", "Em7", "Am9",
    ]
    assert meadow_cfg.modal_mode_for_bar(64) == "dorian"
    assert meadow_cfg.modal_mode_for_bar(65) == "lydian"
    # Signature leaps: Dorian Root->5th->m7->oct vs Lydian Root->5th->M7->#4 (B)
    assert [r[2] for r in meadow_patterns.DORIAN_LEAD_HOOK_4BAR[:4]] == ["F4", "C5", "Eb5", "F5"]
    assert [r[2] for r in meadow_patterns.LYDIAN_LEAD_HOOK_4BAR[:4]] == ["F4", "C5", "E5", "B5"]

    # Arrangement map schema, 6 sections (including Owl Shadow Escape) & modal telemetry
    amap = meadow_song.build_arrangement_map()
    assert amap["track_name"] == "pacific_meadow"
    assert amap["audio_file"] == "master.ogg"
    assert amap["bpm"] == 112
    assert amap["total_bars"] == 96
    assert len(amap["bars"]) == 96
    assert [s["name"] for s in amap["sections"]] == [
        "Dew & Mist Intro",
        "Wet Meadow Bound",
        "Stream Bank & Foraging",
        "Moss Burrow Sleep (Breakdown)",
        "Owl Shadow Escape (Climax)",
        "Twilight Nest Outro",
    ]
    assert amap["sections"][3]["mode"] == "dorian"
    assert amap["sections"][4]["mode"] == "lydian"
    assert amap["sections"][4]["start_bar"] == 65 and amap["sections"][4]["end_bar"] == 84
    assert len(amap["knob_automations"]) >= 8
    assert len(amap["turnarounds"]) >= 8
    assert len(amap["cutouts"]) >= 4
    assert len(amap["scene_morph"]) >= 3
    assert meadow_song.HPF_BUILD_WINDOWS == ((11, 12), (27, 28), (63, 64))
    assert meadow_song.NOTE_REPEAT_BARS == (8, 16, 24, 32, 40, 48, 72, 80)
    assert meadow_song.STUTTER_GLITCH_BARS == (20, 36, 76)
    assert meadow_song.FLANGER_PUNCH_BARS == (16, 32, 68, 84)
    assert len(meadow_song.GRANULAR_THROW_BARS) >= 6

    # Phrase-ending breathing space (1.75 beats at end of every 2-bar phrase)
    for hm in ("dorian", "lydian"):
        neg_ratio = meadow_patterns.melodic_negative_space_ratio(hm)
        assert 0.20 <= neg_ratio <= 0.45

    # Pattern synthesis checks across both F Dorian & F Lydian modes
    spb = meadow_cfg.SAMPLES_PER_BAR
    drums, k_tr, s_tr = meadow_patterns.drums_groove_loop(2, mode="bound", seed=11201)
    assert drums.shape == k_tr.shape == s_tr.shape == (2 * spb, 2)
    assert np.isfinite(drums).all() and float(np.max(np.abs(drums))) > 0.15

    perc = meadow_patterns.perc_air_loop(2, mode="escape", harmonic_mode="lydian", seed=11301)
    assert perc.shape == (2 * spb, 2) and np.isfinite(perc).all()
    assert float(np.max(np.abs(perc))) > 0.05

    sub = meadow_patterns.sub_bass_loop(2, mode="main", harmonic_mode="dorian", seed=11401)
    groove = meadow_patterns.groove_bass_loop(2, mode="escape", harmonic_mode="lydian", seed=11402)
    assert sub.shape == groove.shape == (2 * spb, 2)
    assert np.array_equal(sub[:, 0], sub[:, 1])  # Strictly mono <115 Hz sub_bass
    bass_bus = meadow_patterns.bass_bus_process(sub, groove)
    assert bass_bus.shape == (2 * spb, 2) and np.isfinite(bass_bus).all()

    for v_name, hm, sb in (("theme", "dorian", 13), ("escape", "lydian", 65)):
        lead, arp = meadow_patterns.synth_lead_and_arp_pair_loop(
            4, variant=v_name, harmonic_mode=hm, start_bar_global=sb
        )
        assert lead.shape == arp.shape == (4 * spb, 2)
        assert np.isfinite(lead).all() and np.isfinite(arp).all()
        assert float(np.max(np.abs(lead))) > 0.08 and float(np.max(np.abs(arp))) > 0.05

    pads = meadow_patterns.meadow_pads_loop(4, mode="escape", harmonic_mode="lydian", seed=11601)
    assert pads.shape == (4 * spb, 2) and np.isfinite(pads).all()
    assert float(np.max(np.abs(pads))) > 0.05

    # Live-looper automation & groovebox FX unit smoke checks (in-place processors)
    d_fx = drums.copy()
    meadow_patterns.apply_dj_hpf_build(d_fx, 0, 2 * spb)
    assert d_fx.shape == drums.shape and np.isfinite(d_fx).all()

    p_fx = pads.copy()
    meadow_patterns.apply_phrase_lpf_breath(p_fx, 0, 4 * spb, bars=4)
    assert p_fx.shape == pads.shape and np.isfinite(p_fx).all()

    perc_r, arp_r = perc.copy(), arp[: 2 * spb].copy()
    meadow_patterns.render_turnaround_note_repeat_rolls(perc_r, arp_r, (2,))
    assert np.isfinite(perc_r).all() and np.isfinite(arp_r).all()

    st_d, st_p = drums.copy(), perc.copy()
    meadow_patterns.apply_micro_stutter_glitches(st_d, st_p, (2,))
    assert np.isfinite(st_d).all() and np.isfinite(st_p).all()

    fl_out = groove.copy()
    meadow_patterns.apply_momentary_flanger_punches(fl_out, (2,))
    assert np.isfinite(fl_out).all()

    gr_out = lead.copy()
    meadow_patterns.apply_momentary_lead_granular_throws(gr_out, (2, 4))
    assert np.isfinite(gr_out).all()

    # Verify Bar 64 reverse lead-in & Bars 47-48 trance gate bounds-safe handling
    big_lead = np.zeros((64 * spb, 2), dtype=np.float32)
    big_pads = np.zeros((64 * spb, 2), dtype=np.float32)
    big_lead[63 * spb : 64 * spb] = lead[:spb]
    big_pads[46 * spb : 48 * spb] = pads[: 2 * spb]
    meadow_patterns.apply_burrow_entry_trance_gate(big_pads)
    meadow_patterns.apply_bar64_lydian_reverse_leadin(big_lead, big_pads)
    assert np.isfinite(big_lead).all() and np.isfinite(big_pads).all()
    assert float(np.max(np.abs(big_pads[63 * spb : 64 * spb]))) > 0.05
    assert float(np.max(np.abs(big_pads[46 * spb : 48 * spb]))) > 0.02


def test_pacific_meadow_visualizer_mouse_reactivity_and_scenes(monkeypatch):
    """Verify realistic 3-state locomotion, Owl Shadow Escape tracking camera & headless render."""
    assert cli_main._load_visualizer("pacific_meadow") is meadow_vis
    assert (meadow_vis.PREVIEW_W, meadow_vis.PREVIEW_H, meadow_vis.PREVIEW_FPS) == (960, 720, 60)
    assert (meadow_vis.EXPORT_W, meadow_vis.EXPORT_H, meadow_vis.FPS) == (1280, 960, 30)
    assert math.isclose(meadow_vis.TAIL_LEN / meadow_vis.HEAD_BODY_LEN, 1.5, abs_tol=1e-6)
    assert 0.55 <= meadow_vis.OBSTACLE_HOP_DURATION_SEC <= 0.75
    assert meadow_vis.MIN_LANDING_PAUSE_SEC >= 0.80
    assert meadow_vis.ESCAPE_TRAVEL_SPEED / meadow_vis.NORMAL_TRAVEL_SPEED >= 3.5

    # Shot schedule covers all 5 scenes, holds each single-food close-up 3.5s-5.0s,
    # and NEVER cuts directly from one food close-up to another (>= 3.0s walk gap)
    shots = meadow_vis.build_shot_schedule(112.0, 96)
    envs_seen = {w.environment for w in shots}
    assert envs_seen == {
        "wet_meadow", "foraging_macro", "moss_burrow", "owl_escape", "twilight_woodland",
    }
    macro_foods: list[str] = []
    for idx_w, w in enumerate(shots):
        if w.environment == "foraging_macro":
            dur_w = w.end_sec - w.start_sec
            assert 3.5 <= dur_w <= 5.0
            macro_foods.append(w.food_kind)
            # Must be preceded & followed by a wet_meadow foraging walk >= 3.0s
            assert idx_w > 0 and shots[idx_w - 1].environment == "wet_meadow"
            assert (shots[idx_w - 1].end_sec - shots[idx_w - 1].start_sec) >= 3.0
            assert idx_w + 1 < len(shots) and shots[idx_w + 1].environment == "wet_meadow"
            assert (shots[idx_w + 1].end_sec - shots[idx_w + 1].start_sec) >= 3.0
    assert macro_foods == [
        "grass_seeds", "wild_berries", "woodland_fungi", "tender_shoots", "log_beetle",
    ]
    # Even if given back-to-back foraging cuts, build_shot_schedule prevents consecutive macros
    adj_shots = meadow_vis.build_shot_schedule(
        112.0, 96, foraging_cuts=((15, 16, "grass_seeds"), (17, 18, "wild_berries"))
    )
    assert all(
        not (
            adj_shots[i].environment == "foraging_macro"
            and adj_shots[i + 1].environment == "foraging_macro"
        )
        for i in range(len(adj_shots) - 1)
    )

    # Synthetic audio fixture & 112 BPM extraction verification (including live-looper metadata)
    amap = meadow_song.build_arrangement_map()
    sr = config.SAMPLE_RATE
    t_ax = np.arange(int(sr * 10.0), dtype=np.float32) / float(sr)
    synth_mono = (
        0.35 * np.sin(2.0 * np.pi * 65.0 * t_ax) + 0.15 * np.sin(2.0 * np.pi * 2400.0 * t_ax)
    ).astype(np.float32)
    ad_short = meadow_vis.extract_pacific_meadow_audio_data(synth_mono, sr, amap, fps=30)
    assert ad_short.total_frames == 300 and math.isclose(ad_short.bpm, 112.0, abs_tol=1e-4)
    assert set(ad_short.hpf_build_bars) >= {11, 12, 27, 28, 63, 64}
    assert set(ad_short.turnaround_bars) >= {8, 16, 24, 32, 48, 64, 72, 80}

    # Full-timeline simulation at 10 FPS to test 3-state exploration gait + Owl Escape tracking
    fps_sim = 10
    dur_sec = meadow_cfg.TOTAL_DURATION_SECONDS
    n_f = int(round(dur_sec * fps_sim))
    t_sim = np.arange(n_f, dtype=np.float32) / float(fps_sim)
    b1_arr = (t_sim * (112.0 / 60.0)).astype(np.float32)
    bars_arr = (1.0 + b1_arr * 0.25).astype(np.float32)
    ad_full = meadow_vis.PacificMeadowAudioData(
        duration_sec=dur_sec,
        total_frames=n_f,
        fps=fps_sim,
        bpm=112.0,
        total_bars=96,
        beat_1x=b1_arr,
        beat_2x=(b1_arr * 2.0).astype(np.float32),
        bar_float=bars_arr,
        bass_rms=np.full(n_f, 0.65, dtype=np.float32),
        drums_rms=np.full(n_f, 0.60, dtype=np.float32),
        perc_flux=np.full(n_f, 0.45, dtype=np.float32),
        lead_rms=np.full(n_f, 0.60, dtype=np.float32),
        lead_flux=np.full(n_f, 0.50, dtype=np.float32),
        pads_rms=np.full(n_f, 0.70, dtype=np.float32),
        high_flux=np.full(n_f, 0.55, dtype=np.float32),
        foraging_cuts=meadow_vis.DEFAULT_FORAGING_CUTS,
    )
    poses, obstacles = meadow_vis.simulate_mouse_locomotion(ad_full, shots)
    assert len(obstacles) >= 2

    # Verify realistic 3-state exploration ratios in wet_meadow (zero pogo-stick bouncing!)
    meadow_poses = [p for p in poses if p.environment == "wet_meadow"]
    trot_frac = sum(1 for p in meadow_poses if p.gait_state == "trot") / float(len(meadow_poses))
    freeze_frac = sum(1 for p in meadow_poses if p.gait_state == "freeze") / float(len(meadow_poses))
    hop_frac = sum(1 for p in meadow_poses if p.gait_state == "obstacle_hop") / float(len(meadow_poses))
    assert 0.52 <= trot_frac <= 0.78
    assert 0.16 <= freeze_frac <= 0.34
    assert 0.04 <= hop_frac <= 0.16
    assert all(p.hop_height == 0.0 for p in meadow_poses if p.gait_state in ("trot", "freeze"))

    # Verify Owl Shadow Escape (Bars 65-84): fast sprint + elevated pulled-back 3rd-person camera
    escape_indices = [i for i, p in enumerate(poses) if p.environment == "owl_escape"]
    assert len(escape_indices) > 50
    esc_first = poses[escape_indices[0]]
    esc_last = poses[escape_indices[-1]]
    assert float(esc_last.pos[2] - esc_first.pos[2]) > 80.0
    cam_start, rot_start = meadow_vis.PacificMeadowRenderer.compute_camera(esc_first, 0.0, 0.6)
    cam_end, _ = meadow_vis.PacificMeadowRenderer.compute_camera(esc_last, 30.0, 0.6)
    # Tracking camera z advances right alongside the sprinting mouse
    assert float(cam_end[2] - cam_start[2]) > 80.0
    # Elevated & pulled back behind the mouse, pitched forward/downward, owl soaring above camera
    assert float(cam_start[1]) >= 2.0
    assert float(esc_first.pos[2] - cam_start[2]) >= 3.5
    assert float(rot_start[2, 1]) < -0.15
    assert float(esc_first.owl_pos[1]) > float(cam_start[1]) + 0.8
    assert meadow_vis.build_gliding_owl_and_shadow(esc_first.owl_pos, 0.5).compile()["faces"].shape[0] > 20

    # Verify Bayer-dithered sky luminance safely capped (zero bright flashes)
    for env in ("wet_meadow", "foraging_macro", "moss_burrow", "owl_escape", "twilight_woodland"):
        sky = meadow_vis.build_dithered_sky(160, 120, bar_f=70.0, environment=env)
        assert sky.shape == (160, 120, 3) and int(sky.max()) <= 232

    # Headless Pygame render smoke test across all 5 environments & distinct single-food cuts
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    monkeypatch.setenv("SDL_AUDIODRIVER", "dummy")
    import pygame  # noqa: E402

    pygame.init()
    try:
        renderer = meadow_vis.PacificMeadowRenderer(pygame, ad_full, width=240, height=180)
        rendered: dict[str, np.ndarray] = {}
        for bar_sample, expected_env, expected_food in (
            (15.0, "wet_meadow", "none"),
            (31.5, "foraging_macro", "wild_berries"),
            (43.5, "foraging_macro", "log_beetle"),
            (56.0, "moss_burrow", "none"),
            (74.0, "owl_escape", "none"),
            (90.0, "twilight_woodland", "none"),
        ):
            f_i = int(np.argmin(np.abs(ad_full.bar_float - bar_sample)))
            surf = renderer.render_frame(f_i)
            assert surf.get_size() == (240, 180)
            assert renderer.last_environment == expected_env
            assert renderer.last_food_kind == expected_food
            assert renderer.last_tri_count > 100
            arr = pygame.surfarray.array3d(surf).copy()
            assert float(np.std(arr)) > 8.0
            rendered[f"{expected_env}:{expected_food}"] = arr
        assert not np.array_equal(rendered["wet_meadow:none"], rendered["owl_escape:none"])
        assert not np.array_equal(rendered["moss_burrow:none"], rendered["twilight_woodland:none"])
        assert not np.array_equal(
            rendered["foraging_macro:wild_berries"], rendered["foraging_macro:log_beetle"]
        )
    finally:
        pygame.quit()


def test_canopy_glitch_timing_harmony_patterns_and_map():
    """Verify canopy_glitch 140 BPM timing, F minor/Phrygian harmony, 6 layers & map."""
    assert canopy_cfg.TRACK_ID == "canopy_glitch"
    assert canopy_cfg.BPM == 140
    assert canopy_cfg.SAMPLE_RATE == 44100
    assert canopy_cfg.SAMPLES_PER_BEAT == 18900
    assert canopy_cfg.SAMPLES_PER_BAR == 75600
    assert canopy_cfg.TOTAL_BARS == 120
    assert canopy_cfg.TOTAL_SAMPLES == 120 * 75600
    assert math.isclose(canopy_cfg.TOTAL_DURATION_SECONDS, 205.7143, abs_tol=1e-3)
    assert canopy_cfg.step_to_sample(16) == canopy_cfg.SAMPLES_PER_BAR
    assert canopy_cfg.bar_to_sample(120) == canopy_cfg.TOTAL_SAMPLES

    # Registry, CLI wiring, 6 layers & distinct player colors
    assert get_track("canopy_glitch").name == "canopy_glitch"
    assert list(canopy_cfg.TRACK_NAMES) == [
        "drums_dubstep_chip",
        "sub_bass",
        "wobble_retro_bass",
        "retro_lead",
        "chip_arp_sparkle",
        "canopy_pad",
    ]
    assert cli_main.VISUALIZER_MODULES["canopy_glitch"] == "visualizer_canopy_glitch"
    assert cli_main.resolve_visualizer_module("canopy_glitch") == "visualizer_canopy_glitch"
    layer_colors = [player.TRACK_COLORS[layer] for layer in canopy_cfg.TRACK_NAMES]
    assert len(set(layer_colors)) == len(canopy_cfg.TRACK_NAMES)

    # HarmonyTrack: Fm9 -> Dbmaj7 -> Bbm7 -> C7sus4
    assert [canopy_cfg.HARMONY_TRACK.chord_at(b).name for b in range(1, 5)] == [
        "Fm9",
        "Dbmaj7",
        "Bbm7",
        "C7sus4",
    ]

    # Arrangement map schema, 6 sections, turnarounds & cutouts
    amap = canopy_song.build_arrangement_map()
    assert amap["track_name"] == "canopy_glitch"
    assert amap["audio_file"] == "master.ogg"
    assert amap["bpm"] == 140
    assert amap["total_bars"] == 120
    assert len(amap["bars"]) == 120
    assert [s["name"] for s in amap["sections"]] == [
        "Rainforest Boot-Up (Intro)",
        "Canopy Descent (Build)",
        "Drop I: Python Wobble",
        "Mist & Canopy (Breakdown)",
        "Drop II: Retro Boss Climax",
        "Signal Fade (Outro)",
    ]
    assert [(s["start_bar"], s["end_bar"]) for s in amap["sections"]] == [
        (1, 16),
        (17, 24),
        (25, 56),
        (57, 72),
        (73, 104),
        (105, 120),
    ]
    assert len(amap["knob_automations"]) >= 6
    assert {t["bar"] for t in amap["turnarounds"]} >= {24, 40, 72, 88}
    assert len(amap["cutouts"]) >= 2

    # Breakdown Bars 57-72 have full bass dropout
    for b_idx in range(56, 72):
        assert not amap["bars"][b_idx]["tracks"]["sub_bass"]["active"]
        assert not amap["bars"][b_idx]["tracks"]["wobble_retro_bass"]["active"]

    # Pattern synthesis smoke tests across all 6 layers
    spb = canopy_cfg.SAMPLES_PER_BAR
    d_drop = canopy_patterns.drums_drop_loop(bars=2, heavy=False, seed=12120)
    assert d_drop.shape == (2 * spb, 2) and np.isfinite(d_drop).all()
    assert float(np.max(np.abs(d_drop))) > 0.15
    d_rev = canopy_patterns.apply_drum_slice_turnaround(d_drop[:spb])
    assert d_rev.shape == (spb, 2) and np.isfinite(d_rev).all()

    d_build = canopy_patterns.drums_canopy_build_8bars(seed=12160)
    assert d_build.shape == (8 * spb, 2)
    assert float(np.max(np.abs(d_build[7 * spb :]))) == 0.0  # Bar 24 pre-drop drum cutout

    sub = canopy_patterns.sub_bass_loop(bars=4, style="drop1")
    assert sub.shape == (4 * spb, 2) and np.isfinite(sub).all()
    assert np.array_equal(sub[:, 0], sub[:, 1])  # Strictly mono < 115 Hz sub_bass

    wob = canopy_patterns.wobble_retro_bass_loop(bars=4, drop_stage=2, start_bar_global=73)
    assert wob.shape == (4 * spb, 2) and np.isfinite(wob).all()
    assert float(np.max(np.abs(wob))) > 0.10
    bass_bus = canopy_patterns.combine_bass_bus(sub, wob, drive=1.50)
    assert bass_bus.shape == (4 * spb, 2) and np.isfinite(bass_bus).all()

    lead = canopy_patterns.retro_lead_loop(bars=4, variant="drop2", start_bar_global=73)
    assert lead.shape == (4 * spb, 2) and np.isfinite(lead).all()
    assert float(np.max(np.abs(lead))) > 0.10

    arp = canopy_patterns.chip_arp_sparkle_loop(bars=4, mode="breakdown", start_bar_global=57)
    assert arp.shape == (4 * spb, 2) and np.isfinite(arp).all()
    assert float(np.max(np.abs(arp))) > 0.08

    pad = canopy_patterns.canopy_pad_loop(bars=4, lush=True)
    assert pad.shape == (4 * spb, 2) and np.isfinite(pad).all()
    assert float(np.max(np.abs(pad))) > 0.05


def test_canopy_glitch_visualizer_clearances_and_render(monkeypatch):
    """Verify 3D rainforest clearances (camera, python, birds, vines), tris & headless render."""
    assert cli_main._load_visualizer("canopy_glitch") is canopy_vis
    assert (canopy_vis.EXPORT_W, canopy_vis.EXPORT_H, canopy_vis.EXPORT_FPS) == (1280, 960, 30)
    assert (canopy_vis.PREVIEW_W, canopy_vis.PREVIEW_H) == (960, 720)

    # Mandatory full-timeline 3D collision & sightline verification (zero popping/blocking)
    report = canopy_vis.verify_scene_clearances(num_samples=160)
    assert report.all_passed, f"Scene clearance verification failed: {report}"
    assert report.min_camera_trunk_clearance > 1.2
    assert report.min_sightline_trunk_clearance > 0.8
    assert report.min_sightline_canopy_clearance > 0.4
    assert report.min_sightline_vine_clearance > 0.3
    assert report.min_python_terrain_clearance > 0.0
    assert report.min_python_branch_clearance >= 0.0
    assert report.min_bird_trunk_clearance > 0.6
    assert report.min_bird_vine_clearance > 0.2

    # Headless Pygame render smoke test across preview & export presets
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    monkeypatch.setenv("SDL_AUDIODRIVER", "dummy")
    import pygame  # noqa: E402

    amap = canopy_song.build_arrangement_map()
    sr = config.SAMPLE_RATE
    t_ax = np.arange(int(sr * 6.0), dtype=np.float32) / float(sr)
    synth_mono = (
        0.38 * np.sin(2.0 * np.pi * 55.0 * t_ax) + 0.16 * np.sin(2.0 * np.pi * 1800.0 * t_ax)
    ).astype(np.float32)
    ad_short = canopy_vis.extract_canopy_audio_data(synth_mono, sr, amap, fps=30)
    assert ad_short.total_frames == 180 and math.isclose(ad_short.bpm, 140.0, abs_tol=1e-4)

    pygame.init()
    try:
        r_prev = canopy_vis.CanopyGlitchRenderer(pygame, ad_short, width=320, height=240, quality="preview")
        s_prev = r_prev.render_frame(10)
        assert s_prev.get_size() == (320, 240)
        prev_tris = r_prev.last_triangle_count

        r_exp = canopy_vis.CanopyGlitchRenderer(pygame, ad_short, width=320, height=240, quality="export")
        s_exp = r_exp.render_frame(10)
        assert s_exp.get_size() == (320, 240)
        exp_tris = r_exp.last_triangle_count
        assert 35000 <= exp_tris <= 70000
        assert prev_tris < exp_tris

        arr = pygame.surfarray.array3d(s_exp)
        assert float(np.std(arr)) > 10.0
        assert int(arr.max()) <= 238
    finally:
        pygame.quit()


def test_modern_hybrid_dsp_and_groovebox_primitives():
    """Verify upright piano, supersaw pad, legato cello, choir pad, TempoBridgeRamp & CrossfadeStemBus."""
    sr = config.SAMPLE_RATE

    # 1) synth_upright_piano
    p_lo = synth.synth_upright_piano(293.66, duration=0.8, velocity=0.45, felt_softness=0.8, seed=101)
    p_hi = synth.synth_upright_piano(293.66, duration=0.8, velocity=1.0, felt_softness=0.2, seed=101)
    assert p_lo.ndim == 1 and p_lo.dtype == np.float32 and np.isfinite(p_lo).all()
    assert float(np.max(np.abs(p_hi))) > float(np.max(np.abs(p_lo)))
    # Determinism check
    p_hi2 = synth.synth_upright_piano(293.66, duration=0.8, velocity=1.0, felt_softness=0.2, seed=101)
    assert np.array_equal(p_hi, p_hi2)

    # 2) synth_supersaw_pad (7-voice detuned stereo stack + slow filter envelope)
    ss = synth.synth_supersaw_pad([293.66, 349.23, 440.0, 523.25], duration=1.2, detune_cents=18.0, seed=202)
    assert ss.shape == (int(round(1.2 * sr)), 2) and ss.dtype == np.float32 and np.isfinite(ss).all()
    assert float(np.max(np.abs(ss[:, 0] - ss[:, 1]))) > 0.02  # True stereo spread

    # 3) synth_cello_legato (bow pressure, glide, vibrato)
    cel = synth.synth_cello_legato(146.83, duration=1.0, bow_pressure=0.65, slide_from_freq=130.81, seed=303)
    assert cel.ndim == 1 and cel.dtype == np.float32 and np.isfinite(cel).all()
    assert float(np.max(np.abs(cel))) > 0.15

    # 4) synth_vocal_pad_choir ("oo" / "ah" through formant_filter_morph + stereo chorus)
    ch = synth.synth_vocal_pad_choir([293.66, 349.23, 440.0], duration=1.1, vowel="oo", end_vowel="ah", seed=404)
    assert ch.shape == (int(round(1.1 * sr)), 2) and ch.dtype == np.float32 and np.isfinite(ch).all()
    assert float(np.max(np.abs(ch))) > 0.08

    # 5) TempoBridgeRamp (exact phase integral & inverse for linear and cosine curves)
    for curve in ("linear", "cosine"):
        ramp = groovebox.TempoBridgeRamp(96.0, 116.0, 8, curve=curve)
        expected_dur = (120.0 * 32.0) / (96.0 + 116.0)
        assert math.isclose(ramp.duration_seconds, expected_dur, rel_tol=1e-9)
        assert math.isclose(ramp.phase_at(0.0), 0.0, abs_tol=1e-12)
        assert math.isclose(ramp.phase_at(ramp.duration_seconds), 32.0, abs_tol=1e-9)
        assert math.isclose(ramp.bpm_at(0.0), 96.0, abs_tol=1e-9)
        assert math.isclose(ramp.bpm_at(ramp.duration_seconds), 116.0, abs_tol=1e-9)
        for beat in (0.0, 4.0, 12.5, 24.0, 32.0):
            t_inv = ramp.time_for_phase(beat)
            assert math.isclose(ramp.phase_at(t_inv), beat, abs_tol=1e-9)
        bounds = ramp.bar_sample_boundaries()
        assert len(bounds) == 9 and bounds[0] == 0 and bounds[-1] == ramp.total_samples
        assert all(bounds[i] < bounds[i + 1] for i in range(8))
        # Later bars are shorter in samples when accelerating 96 -> 116 BPM
        assert (bounds[8] - bounds[7]) < (bounds[1] - bounds[0])

        kick = synth.synth_dusty_kick(duration=0.18)
        rendered = ramp.render_events([groovebox.StepEvent(0, kick), groovebox.StepEvent(8, kick)], seed=505)
        assert rendered.shape == (ramp.total_samples, 2) and np.isfinite(rendered).all()
        assert float(np.max(np.abs(rendered))) > 0.1

    # 6) CrossfadeStemBus (equal-power cos^2 + sin^2 == 1, LockState + morph_states compatible)
    xf = groovebox.CrossfadeStemBus(["drums_a"], ["drums_b"], curve="cosine", sub_mono_hz=120.0)
    ga, gb = xf.equal_power_gains(4096)
    assert np.allclose(ga * ga + gb * gb, 1.0, atol=1e-5)
    assert math.isclose(float(ga[0]), 1.0, abs_tol=1e-5) and math.isclose(float(gb[-1]), 1.0, abs_tol=1e-5)

    st_a, st_b = xf.build_lock_states(
        "scene_a", "scene_b", state_a_kwargs={"hpf_hz": 40.0}, state_b_kwargs={"hpf_hz": 420.0}
    )
    t_ax = np.arange(8820, dtype=np.float32) / float(sr)
    buf_a = synth.to_stereo(0.4 * np.sin(2.0 * np.pi * 60.0 * t_ax).astype(np.float32), pan=-0.5)
    buf_b = synth.to_stereo(0.4 * np.sin(2.0 * np.pi * 440.0 * t_ax).astype(np.float32), pan=0.5)
    out = xf.crossfade_stems({"drums_a": buf_a, "drums_b": buf_b}, 0, 8820, state_a=st_a, state_b=st_b)
    assert out.shape == (8820, 2) and np.isfinite(out).all() and float(np.max(np.abs(out))) > 0.05


def test_meridian_odyssey_timing_harmony_and_map():
    """Verify meridian_odyssey exact 9:00 (540.00s) 8-act timeline, harmony, registry & map."""
    assert meridian_cfg.TRACK_ID == "meridian_odyssey"
    assert meridian_cfg.SAMPLE_RATE == 44100
    assert math.isclose(meridian_cfg.TOTAL_DURATION_SECONDS, 540.0, abs_tol=1e-6)
    assert meridian_cfg.TOTAL_SAMPLES == 540 * 44100
    assert len(meridian_cfg.ACTS) == 8
    assert meridian_cfg.ACTS[0].start_sample == 0
    assert meridian_cfg.ACTS[-1].end_sample == meridian_cfg.TOTAL_SAMPLES
    # Continuous contiguous act boundaries
    for i in range(7):
        assert meridian_cfg.ACTS[i].end_sample == meridian_cfg.ACTS[i + 1].start_sample
        assert meridian_cfg.ACTS[i].end_bar + 1 == meridian_cfg.ACTS[i + 1].start_bar

    # Registry, CLI wiring, 7 layers & distinct player colors
    assert get_track("meridian_odyssey").name == "meridian_odyssey"
    assert cli_main.VISUALIZER_MODULES["meridian_odyssey"] == "visualizer_meridian_odyssey"
    assert cli_main.resolve_visualizer_module("meridian_odyssey") == "visualizer_meridian_odyssey"
    assert list(meridian_cfg.TRACK_NAMES) == [
        "drums_hybrid",
        "sub_bass",
        "mid_bass",
        "keys_plucks",
        "strings_cello",
        "lead_hooks",
        "choir_pads",
    ]
    layer_colors = [player.TRACK_COLORS[layer] for layer in meridian_cfg.TRACK_NAMES]
    assert len(set(layer_colors)) == len(meridian_cfg.TRACK_NAMES)

    # HarmonyTrack: Dm9 -> Bbmaj7 -> Fmaj9 -> Csus4 in Act I, D Phrygian in Act V
    assert [meridian_cfg.HARMONY_TRACK.chord_at(b).name for b in range(1, 5)] == [
        "Dm9",
        "Bbmaj7",
        "Fmaj9",
        "Csus4",
    ]
    act5_b0 = meridian_cfg.ACTS[4].start_bar
    assert meridian_cfg.HARMONY_TRACK.chord_at(act5_b0).name == "Dm(b9)"

    # Arrangement map schema
    amap = meridian_song.build_arrangement_map()
    assert amap["track_name"] == "meridian_odyssey"
    assert amap["audio_file"] == "master.ogg"
    assert math.isclose(amap["duration_seconds"], 540.0, abs_tol=1e-4)
    assert amap["duration_formatted"] == "09:00"
    assert len(amap["sections"]) == 8
    assert len(amap["portal_transitions"]) == 7
    assert len(amap["tempo_bridges"]) >= 5
    assert len(amap["bars"]) == meridian_cfg.TOTAL_BARS
    assert len(amap["knob_automations"]) == 8
    assert len(amap["cutouts"]) >= 2
    assert len(amap["turnarounds"]) >= 7

    # Bass bus & master normalization helpers (strict mono <120 Hz + -1.0 dBFS peak)
    sr = config.SAMPLE_RATE
    t_ax = np.arange(sr, dtype=np.float32) / float(sr)
    sub_test = synth.to_stereo(0.5 * np.sin(2.0 * np.pi * 55.0 * t_ax).astype(np.float32), pan=0.4)
    mid_test = synth.to_stereo(0.4 * np.sin(2.0 * np.pi * 320.0 * t_ax).astype(np.float32), pan=-0.3)
    bass_out = meridian_patterns.combine_bass_bus(sub_test, mid_test, drive=1.45)
    assert bass_out.shape == (sr, 2) and np.isfinite(bass_out).all()
    low_band, _, _ = synth.multiband_split(bass_out, low_hz=110.0, high_hz=2400.0)
    side_ratio = float(np.sqrt(np.mean((low_band[:, 0] - low_band[:, 1]) ** 2))) / max(
        1e-6, float(np.sqrt(np.mean((low_band[:, 0] + low_band[:, 1]) ** 2)))
    )
    assert side_ratio < 0.02  # Strictly mono <120 Hz sub-bass (< -34 dB side leakage)

    master_out, _ = meridian_patterns.apply_master_bus(bass_out, target_dbfs=-1.0)
    peak_db = 20.0 * math.log10(max(1e-9, float(np.max(np.abs(master_out)))))
    assert math.isclose(peak_db, -1.0, abs_tol=0.05)

    # Verify v1/v2/v3/v4 archived motifs & v5 Act I split-band dirty Reese upgrade
    assert len(meridian_odyssey_v1_patterns.ACT1_CELLO_V1) == 4
    assert len(meridian_odyssey_v1_patterns.ACT3_POLYSYNTH_STABS_V1) == 5
    assert len(meridian_odyssey_v1_patterns.ACT5_DRY_BRIDGE_STEPS_V1) == 7
    assert len(meridian_odyssey_v2_patterns.ACT3_LEAD_MELODY_V2_8BAR) == 28
    assert len(meridian_odyssey_v3_patterns.ACT1_HOOK_V3_4BAR) == 17
    assert meridian_odyssey_v3_patterns.ACT7_BRIDGE_V3_META["ramp_end_bpm"] == 96
    assert len(meridian_odyssey_v4_patterns.ACT1_808_EVENTS_V4_4BAR) == 16
    assert meridian_odyssey_v4_patterns.ACT1_BASS_V4_META["voice"] == "synth_grungy_808"
    assert len(meridian_odyssey_v5_patterns.ACT1_HOOK_V5_4BAR) == 15
    assert len(meridian_odyssey_v5_patterns.ACT3_LEAD_MELODY_V5_8BAR) == 21
    assert len(meridian_odyssey_v6_patterns.ACT5_COWBELL_B_V6_4BAR) == 16
    assert meridian_odyssey_v6_patterns.ACT5_B_SECTION_V6_META["vocal_chop_scoop_st"] == -3.5
    assert len(meridian_patterns.ACT1_HOOK_4BAR) >= 15
    assert len(meridian_patterns.ACT1_HOOK_B_4BAR) == 15
    assert len(meridian_patterns.ACT1_COUNTER_ARP_4BAR) >= 12
    # Act 1 Bar 3 lead rests on steps 6..15 so cello/choir turnarounds sit strictly in the gap
    assert all(st < 6 for b_o, st, _, _, _ in meridian_patterns.ACT1_HOOK_4BAR if b_o == 3)
    assert all(st < 6 for b_o, st, _, _, _ in meridian_patterns.ACT1_HOOK_B_4BAR if b_o == 3)

    # Verify Act 1 heavy sustained dirty Reese bass (1.5-3.0 beat notes, >=0.5 beat gaps, half-bar dropouts)
    d_minor_pcs = {0, 2, 4, 5, 7, 9, 10}
    act1_events = meridian_patterns.ACT1_DIRTY_BASS_EVENTS_8BAR
    assert len(act1_events) == 10
    spans_steps: list[tuple[float, float]] = []
    for b_i, st, n_name, d_st, gain in act1_events:
        assert 0 <= b_i < 8
        assert 6.0 <= d_st <= 12.0  # 1.50..3.00 beats
        assert 0.8 <= gain <= 1.0
        assert (config.note_to_midi(n_name) % 12) in d_minor_pcs
        assert meridian_cfg.freq_of(n_name) < 120.0
        t0 = b_i * 16.0 + float(st)
        spans_steps.append((t0, t0 + float(d_st)))
    gaps_beats: list[float] = []
    for idx_e, (_s0, e0) in enumerate(spans_steps):
        next_s = spans_steps[(idx_e + 1) % len(spans_steps)][0]
        if idx_e + 1 == len(spans_steps):
            next_s += 128.0
        gap_b = (next_s - e0) / 4.0
        assert gap_b >= 0.5  # At least 0.5 beats of clear empty bass space between every hit
        gaps_beats.append(gap_b)
    assert sum(1 for g in gaps_beats if g >= 2.0) >= 2  # Half-bar turnaround dropouts

    # Verify split-band dirty Reese renderer: strictly mono <120 Hz sub, 120-2200 Hz stereo growl, silent rests
    spb_116 = meridian_cfg.samples_per_bar_for_bpm(116)
    sub_8b, mid_8b = meridian_patterns.render_act1_dirty_reese_8bar(spb_116, act1_events)
    assert sub_8b.shape == (8 * spb_116, 2) and mid_8b.shape == (8 * spb_116, 2)
    assert float(np.max(np.abs(sub_8b[:, 0] - sub_8b[:, 1]))) < 1e-6  # Strictly mono sub
    assert float(np.max(np.abs(mid_8b[:, 0] - mid_8b[:, 1]))) > 0.02  # Subtle stereo spread on dirty upper band
    # Verify half-bar dropout on Bar 3 steps 9..15 is cleanly silent in both sub and dirty mid bands
    gap_s0 = 3 * spb_116 + (9 * spb_116) // 16
    gap_s1 = 3 * spb_116 + (15 * spb_116) // 16
    assert float(np.max(np.abs(sub_8b[gap_s0:gap_s1]))) < 1e-5
    assert float(np.max(np.abs(mid_8b[gap_s0:gap_s1]))) < 1e-5
    # Verify dirty upper band stays focused in 120-2500 Hz without harsh fizz above 2.5 kHz
    mid_mono = 0.5 * (mid_8b[:, 0] + mid_8b[:, 1])
    spec = np.abs(np.fft.rfft(mid_mono[: 2 * spb_116])) ** 2
    freqs = np.fft.rfftfreq(2 * spb_116, d=1.0 / float(sr))
    total_e = float(np.sum(spec)) + 1e-12
    fizz_ratio = float(np.sum(spec[freqs > 2500.0])) / total_e
    sub_leak_ratio = float(np.sum(spec[freqs < 100.0])) / total_e
    assert fizz_ratio < 0.03
    assert sub_leak_ratio < 0.03

    # Verify sunset-style D-Minor 808 remains exclusive to Act 8 (rich grit 3.8..5.0)
    assert len(meridian_patterns.ACT8_808_EVENTS_4BAR) == 16
    glides_per_bar = {b: 0 for b in range(4)}
    for b_i, _st, n0, n1, d_st, grit, _gain in meridian_patterns.ACT8_808_EVENTS_4BAR:
        assert 3.8 <= grit <= 5.0
        assert (config.note_to_midi(n0) % 12) in d_minor_pcs
        if n1 is not None:
            assert (config.note_to_midi(n1) % 12) in d_minor_pcs
            glides_per_bar[b_i] += 1
        assert d_st >= 1.8
    assert all(2 <= cnt <= 4 for cnt in glides_per_bar.values())

    # Strictly mono Act 8 808 renderer check
    test_808 = meridian_patterns.render_dminor_grungy_808_4bar(
        spb_116, meridian_patterns.ACT8_808_EVENTS_4BAR
    )
    assert test_808.shape == (4 * spb_116, 2)
    assert float(np.max(np.abs(test_808[:, 0] - test_808[:, 1]))) < 1e-6

    # Act 7 dedicated smoothed synth_gated_snare bus: 5-8 kHz de-harsh EQ + 4.2 kHz resting LPF + lift sweeps + -2 dB trim
    spb_112 = meridian_cfg.samples_per_bar_for_bpm(112)
    sn_raw = synth.synth_gated_snare(duration=0.30, body_hz=195.0, gate_ms=190.0, seed=17101)
    sn_eq = meridian_patterns.smooth_act7_gated_snare_hit(sn_raw, desizzle_db=-3.2)
    assert sn_eq.shape == sn_raw.shape and np.isfinite(sn_eq).all()
    f_sn = np.fft.rfftfreq(sn_raw.shape[0], d=1.0 / float(sr))
    raw_mono_sn = 0.5 * (sn_raw[:, 0] + sn_raw[:, 1])
    eq_mono_sn = 0.5 * (sn_eq[:, 0] + sn_eq[:, 1])
    raw_grit = float(np.sum(np.abs(np.fft.rfft(raw_mono_sn))[(f_sn >= 5000.0) & (f_sn <= 8000.0)] ** 2))
    eq_grit = float(np.sum(np.abs(np.fft.rfft(eq_mono_sn))[(f_sn >= 5000.0) & (f_sn <= 8000.0)] ** 2))
    assert eq_grit < raw_grit * 0.65  # >= ~2 dB average reduction across 5.0-8.0 kHz crunch band
    assert len(meridian_patterns.ACT7_SNARE_LIFT_WINDOWS) >= 3
    sn_seq_4b = groovebox.render_step_sequence(
        [groovebox.StepEvent(4, sn_eq, velocity=0.96), groovebox.StepEvent(12, sn_eq, velocity=0.98)],
        spb_112,
        bars=4,
        swing=0.52,
        jitter_ms=1.5,
        seed=17110,
    )
    sn_bus_28b = meridian_patterns.process_act7_gated_snare_bus(
        np.tile(sn_seq_4b, (7, 1)), spb_112, rest_lpf_hz=4200.0, lpf_order=3, level_trim_db=-2.0
    )
    rest_seg = 0.5 * (sn_bus_28b[spb_112 : 2 * spb_112, 0] + sn_bus_28b[spb_112 : 2 * spb_112, 1])
    peak_seg = 0.5 * (sn_bus_28b[21 * spb_112 : 23 * spb_112, 0] + sn_bus_28b[21 * spb_112 : 23 * spb_112, 1])
    rest_spec = np.abs(np.fft.rfft(rest_seg)) ** 2
    rest_freqs = np.fft.rfftfreq(len(rest_seg), d=1.0 / float(sr))
    peak_spec = np.abs(np.fft.rfft(peak_seg)) ** 2
    peak_freqs = np.fft.rfftfreq(len(peak_seg), d=1.0 / float(sr))
    # Resting bar preserves <500 Hz body/punch while cutting >8 kHz fizz to <0.5%
    assert float(np.sum(rest_spec[rest_freqs < 500.0])) / (float(np.sum(rest_spec)) + 1e-12) > 0.65
    assert float(np.sum(rest_spec[rest_freqs > 8000.0])) / (float(np.sum(rest_spec)) + 1e-12) < 0.005
    # Climax peak lift opens 4-9 kHz air noticeably relative to resting bars
    rest_air = float(np.sum(rest_spec[(rest_freqs >= 4000.0) & (rest_freqs <= 9000.0)])) / (float(np.sum(rest_spec)) + 1e-12)
    peak_air = float(np.sum(peak_spec[(peak_freqs >= 4000.0) & (peak_freqs <= 9000.0)])) / (float(np.sum(peak_spec)) + 1e-12)
    assert peak_air > rest_air * 1.8

    # Act 6 -> Act 7 bridge drums match Act 7's smoothed resting gated snare (<0.5% energy >8 kHz)
    act6 = meridian_cfg.ACTS[5]
    act6_stems = meridian_patterns.render_act6_liquid_dnb()
    act6_ramp_s0 = act6.ramp_start_sample - act6.start_sample
    act6_ramp_d = 0.5 * (
        act6_stems["drums_hybrid"][act6_ramp_s0:, 0] + act6_stems["drums_hybrid"][act6_ramp_s0:, 1]
    )
    a6_spec = np.abs(np.fft.rfft(act6_ramp_d)) ** 2
    a6_freqs = np.fft.rfftfreq(len(act6_ramp_d), d=1.0 / float(sr))
    assert float(np.sum(a6_spec[a6_freqs > 8000.0])) / (float(np.sum(a6_spec)) + 1e-12) < 0.005

    # Act 7->8 smooth 112->116 BPM handoff (zero whiplash)
    act7 = meridian_cfg.ACTS[6]
    act8 = meridian_cfg.ACTS[7]
    assert (act7.ramp_start_bpm, act7.ramp_end_bpm) == (112, 116)
    assert act8.bpm == 116

    # Act 8 counter-bell sits strictly in open rests of MERIDIAN_MOTIF_EVENTS and below C5
    motif_occupied: dict[int, list[tuple[float, float]]] = {b: [] for b in range(4)}
    for b_o, st, _n, d_st, _v in meridian_patterns.MERIDIAN_MOTIF_EVENTS:
        motif_occupied[b_o].append((float(st), float(st) + float(d_st)))
    for b_o, st, n_name, _d_st, _v in meridian_patterns.ACT8_COUNTER_BELL_4BAR:
        assert config.note_to_midi(n_name) < config.note_to_midi("C5")
        assert all(not (a <= st < b) for a, b in motif_occupied[b_o])

    # Strict D Natural Minor {D=2, E=4, F=5, G=7, A=9, Bb=10, C=0} + negative space on Act 3 lead A & B
    act3_lead = meridian_patterns.ACT3_LEAD_MELODY_8BAR
    act3_lead_b = meridian_patterns.ACT3_LEAD_MELODY_B_8BAR
    assert 16 <= len(act3_lead) <= 22  # ~35-50% sparser than v2's 28-note nonstop lead
    assert 16 <= len(act3_lead_b) <= 22
    assert act3_lead_b != act3_lead
    assert all((config.note_to_midi(n) % 12) in d_minor_pcs for _, _, n, _, _ in act3_lead)
    assert all((config.note_to_midi(n) % 12) in d_minor_pcs for _, _, n, _, _ in act3_lead_b)
    # Strong chord tones {D, F, A, C} on beat-1 downbeats
    downbeat_pcs = {0, 2, 5, 9}
    assert all((config.note_to_midi(n) % 12) in downbeat_pcs for _, st, n, _, _ in act3_lead if st == 0)
    assert all((config.note_to_midi(n) % 12) in downbeat_pcs for _, st, n, _, _ in act3_lead_b if st == 0)

    # Confirm Act 2, 5, 6, 7 evolution constants stay within D Minor / Dorian / Lydian pitch sets
    d_dorian_minor_pcs = d_minor_pcs | {11}  # Allow Dorian/Lydian B natural
    assert all((config.note_to_midi(n) % 12) in d_dorian_minor_pcs for _, _, n, _, _ in meridian_patterns.ACT2_KALIMBA_B_4BAR)
    assert all((config.note_to_midi(n) % 12) in d_dorian_minor_pcs for _, _, n, _, _, _ in meridian_patterns.ACT2_CELLO_COUNTER_4BAR)
    assert all((config.note_to_midi(n) % 12) in d_minor_pcs for _, _, n, _, _ in meridian_patterns.ACT6_BELL_COUNTER_4BAR)
    assert all((config.note_to_midi(n) % 12) in d_minor_pcs for _, _, n, _, _ in meridian_patterns.ACT6_LIQUID_TOPLINE_4BAR)
    # Act 6 bell chimes answer strictly inside topline open rests (zero overlap, zero E-over-Csus4 clash)
    a6_top_spans: dict[int, list[tuple[float, float]]] = {b: [] for b in range(4)}
    for b_o, st, n_name, d_st, _v in meridian_patterns.ACT6_LIQUID_TOPLINE_4BAR:
        a6_top_spans[b_o].append((float(st), float(st) + float(d_st)))
        if b_o == 3:
            assert (config.note_to_midi(n_name) % 12) != 4  # Never play E over Csus4 (F)
    for b_o, st, n_name, _d_st, _v in meridian_patterns.ACT6_BELL_COUNTER_4BAR:
        assert all(not (a <= st < b) for a, b in a6_top_spans[b_o])
        if b_o == 3:
            assert (config.note_to_midi(n_name) % 12) != 4
    # ACT7_MELODY_B_8BAR stays strictly in pure D Natural Minor {D,E,F,G,A,Bb,C} (no B-natural tritone clash)
    assert all((config.note_to_midi(n) % 12) in d_minor_pcs for _, _, n, _, _ in meridian_patterns.ACT7_MELODY_B_8BAR)
    # Act 5 keeps a single tight pre-peak cutout (180..250 ms) & D Phrygian B-section cowbell riff
    d_phrygian_pcs = {0, 2, 3, 5, 7, 9, 10}
    assert len(meridian_patterns.ACT5_MICRO_BREAKDOWNS) == 1
    assert 180.0 <= meridian_patterns.ACT5_MICRO_BREAKDOWNS[0][2] <= 250.0
    assert all((config.note_to_midi(n) % 12) in d_phrygian_pcs for _, _, n, _ in meridian_patterns.ACT5_COWBELL_B_4BAR)
    assert meridian_patterns.ACT7_SNARE_SWAP_BARS == (8, 16)

    # Confirm Act 1 & Act 8 run full active groove (beat + sub/FM bass + keys/lead)
    act1_tracks = set(meridian_song.ACT_ACTIVE_TRACKS[0])
    act3_tracks = set(meridian_song.ACT_ACTIVE_TRACKS[2])
    act5_tracks = set(meridian_song.ACT_ACTIVE_TRACKS[4])
    act8_tracks = set(meridian_song.ACT_ACTIVE_TRACKS[7])
    assert {"drums_hybrid", "sub_bass", "mid_bass", "keys_plucks", "lead_hooks"} <= act1_tracks
    assert {"strings_cello", "lead_hooks", "keys_plucks"} <= act3_tracks
    assert "keys_plucks" in act5_tracks  # Act 6 upright piano preview in 140->172 bridge
    assert {"drums_hybrid", "sub_bass", "mid_bass", "keys_plucks", "lead_hooks"} <= act8_tracks


def test_meridian_odyssey_act1_to_act2_bridge():
    """Verify Act 1 -> Act 2 8-bar 116 BPM CrossfadeStemBus + LockState transition bridge."""
    assert 4 <= meridian_patterns.ACT1_BRIDGE_BARS <= 8
    act1 = meridian_cfg.ACTS[0]
    spb_116 = meridian_cfg.samples_per_bar_for_bpm(116)
    bridge_bars = meridian_patterns.ACT1_BRIDGE_BARS
    bridge_s0 = (act1.const_bars - bridge_bars) * spb_116

    # Direct helper check: pre-bridge samples must remain bit-for-bit untouched
    dummy_n = 10 * spb_116
    pre_n = dummy_n - bridge_bars * spb_116
    rng = np.random.default_rng(2026)
    dummy_stems = {
        name: rng.uniform(-0.2, 0.2, size=(dummy_n, 2)).astype(np.float32)
        for name in meridian_cfg.TRACK_NAMES
    }
    pre_snapshot = {name: buf[:pre_n].copy() for name, buf in dummy_stems.items()}
    bridged_dummy = meridian_patterns.apply_act1_to_act2_bridge(
        dummy_stems, spb_116, bpm=116, bridge_bars=bridge_bars
    )
    for name in meridian_cfg.TRACK_NAMES:
        assert np.array_equal(bridged_dummy[name][:pre_n], pre_snapshot[name])

    # Render full Act 1 and verify layered bridge behavior across Bars 25-32
    a1 = meridian_patterns.render_act1_mist_piano()
    for name in meridian_cfg.TRACK_NAMES:
        assert a1[name].shape == (act1.end_sample - act1.start_sample, 2)
        assert np.isfinite(a1[name]).all()

    def _bar_rms(buf: np.ndarray, bar_idx: int) -> float:
        seg = buf[bar_idx * spb_116 : (bar_idx + 1) * spb_116]
        return float(np.sqrt(np.mean(seg.astype(np.float64) ** 2)))

    # 1) Bridge sub_bass stays strictly mono <120 Hz and lands smoothly on didgeridoo energy
    low_b, _, _ = synth.multiband_split(a1["sub_bass"][bridge_s0:], low_hz=110.0, high_hz=2400.0)
    side_ratio = float(np.sqrt(np.mean((low_b[:, 0] - low_b[:, 1]) ** 2))) / max(
        1e-6, float(np.sqrt(np.mean((low_b[:, 0] + low_b[:, 1]) ** 2)))
    )
    assert side_ratio < 0.02
    assert _bar_rms(a1["sub_bass"], 31) > 0.15  # Didgeridoo sub is solidly established by Bar 32

    # 2) Act 2 kalimba/xylophone (keys_plucks) blooms strongly across the bridge into Bar 32
    assert _bar_rms(a1["keys_plucks"], 31) > _bar_rms(a1["keys_plucks"], 24) * 3.0
    assert _bar_rms(a1["keys_plucks"], 31) > 0.08

    # 3) Act 1 heavy Reese mid_bass eases down from Bars 23-24 across the bridge into Act 2 FM bass
    assert _bar_rms(a1["mid_bass"], 29) < _bar_rms(a1["mid_bass"], 22) * 0.55
    assert _bar_rms(a1["mid_bass"], 31) > 0.05  # Act 2 FM bass pocket active by Bar 32

    # 4) Act 1 lead_hooks, choir_pads, and strings_cello taper smoothly to silence by Bar 32 end
    tail_n = int(0.10 * config.SAMPLE_RATE)
    assert _bar_rms(a1["lead_hooks"], 28) < _bar_rms(a1["lead_hooks"], 24) * 0.75
    assert _bar_rms(a1["lead_hooks"], 31) < _bar_rms(a1["lead_hooks"], 24) * 0.15
    assert _bar_rms(a1["choir_pads"], 31) < _bar_rms(a1["choir_pads"], 24) * 0.20
    for fading_stem in ("lead_hooks", "choir_pads", "strings_cello"):
        assert float(np.max(np.abs(a1[fading_stem][-tail_n:]))) < 1e-3

    # 5) Staggered percussion handoff: Act 1 groove stays steady through Bar 31 (high correlation w/ core
    #    beat, zero muddy Act 2 IDM wash) and executes a distinct half-bar pickup fill on Bar 32 beats 3-4.
    assert _bar_rms(a1["drums_hybrid"], 31) > 0.12
    bar5_d = a1["drums_hybrid"][4 * spb_116 : 5 * spb_116].ravel()
    bar29_d = a1["drums_hybrid"][28 * spb_116 : 29 * spb_116].ravel()
    corr_steady = float(np.corrcoef(bar5_d, bar29_d)[0, 1])
    assert corr_steady > 0.90  # Steady Act 1 core groove preserved underneath Bars 29-31
    # Bar 32 second half is a distinct pickup fill rather than a verbatim loop of Bar 28 second half
    b28_h2 = a1["drums_hybrid"][27 * spb_116 + spb_116 // 2 : 28 * spb_116].ravel()
    b32_h2 = a1["drums_hybrid"][31 * spb_116 + spb_116 // 2 : 32 * spb_116].ravel()
    assert float(np.corrcoef(b28_h2, b32_h2)[0, 1]) < 0.70

    # 6) Act 1 8-bar evolution: Bars 9-16 counter-arp & Bars 17-24 B-hook differ cleanly from Bars 1-8
    assert _bar_rms(a1["keys_plucks"], 10) > _bar_rms(a1["keys_plucks"], 5) * 1.6
    lead_b5 = a1["lead_hooks"][4 * spb_116 : 8 * spb_116]
    lead_b17 = a1["lead_hooks"][16 * spb_116 : 20 * spb_116]
    assert float(np.mean(np.abs(lead_b17 - lead_b5))) > 0.015


def test_meridian_odyssey_act_evolutions_and_polish():
    """Verify Act 2 evolution, Act 3 B-section, Act 5 micro-breakdowns, Act 6 lifts & Act 7 snare swap."""
    sr = config.SAMPLE_RATE

    def _bar_rms(buf: np.ndarray, spb: int, bar_idx: int) -> float:
        seg = buf[bar_idx * spb : (bar_idx + 1) * spb]
        return float(np.sqrt(np.mean(seg.astype(np.float64) ** 2)))

    # Act 2: Bars 33-40 (local 0..7) untouched (silent cello/echo), Bars 41-48 add cello/echo,
    # Bars 49-56 vary kalimba motif & apply isolated beat gates (local bars 15 & 23)
    spb_116 = meridian_cfg.samples_per_bar_for_bpm(116)
    a2 = meridian_patterns.render_act2_desert_pulse()
    assert _bar_rms(a2["strings_cello"], spb_116, 4) < 1e-6
    assert _bar_rms(a2["lead_hooks"], spb_116, 4) < 1e-6
    assert _bar_rms(a2["strings_cello"], spb_116, 10) > 0.02
    assert _bar_rms(a2["lead_hooks"], spb_116, 10) > 0.01
    # Kalimba B-section (local bars 16..19) differs clearly from A-section (local bars 0..3)
    assert float(np.mean(np.abs(a2["keys_plucks"][16 * spb_116 : 20 * spb_116] - a2["keys_plucks"][: 4 * spb_116]))) > 0.01
    # Local bar 23 final quarter-bar (steps 12..15) is a clean beat gate on drums & FM bass
    g2_s0 = 23 * spb_116 + (12 * spb_116) // 16 + int(0.01 * sr)
    g2_s1 = 24 * spb_116 - int(0.01 * sr)
    assert float(np.max(np.abs(a2["drums_hybrid"][g2_s0:g2_s1]))) < 1e-4
    assert float(np.max(np.abs(a2["mid_bass"][g2_s0:g2_s1]))) < 1e-4

    # Act 3: Bars 9-16 B-section lead differs from Bars 1-8 and adds harmonic response stabs
    spb_128 = meridian_cfg.samples_per_bar_for_bpm(128)
    a3 = meridian_patterns.render_act3_kinetic_house()
    assert float(np.mean(np.abs(a3["lead_hooks"][8 * spb_128 : 16 * spb_128] - a3["lead_hooks"][: 8 * spb_128]))) > 0.015
    assert _bar_rms(a3["keys_plucks"], spb_128, 9) > 0.01

    # Act 5: single tight ~214 ms pre-peak silence cutout (Bar 16 -> Bar 17) & Bars 9-16 evolution
    spb_140 = meridian_cfg.samples_per_bar_for_bpm(140)
    a5 = meridian_patterns.render_act5_abyssal_phonk()
    for mb_bar, _mb_step, sil_ms, _mb_style in meridian_patterns.ACT5_MICRO_BREAKDOWNS:
        sil_n = int(round(sil_ms * 0.001 * sr))
        s1 = (mb_bar + 1) * spb_140
        s0 = s1 - sil_n + int(0.008 * sr)
        for st_name in ("drums_hybrid", "sub_bass", "mid_bass", "lead_hooks", "choir_pads"):
            assert float(np.max(np.abs(a5[st_name][s0:s1]))) < 1e-4
    # Act 5 Bars 9-12 evolve wobble bass, cowbell response & hi-hat energy vs Bars 1-4 (groove uninterrupted)
    assert float(np.mean(np.abs(a5["mid_bass"][8 * spb_140 : 12 * spb_140] - a5["mid_bass"][: 4 * spb_140]))) > 0.015
    assert float(np.mean(np.abs(a5["lead_hooks"][8 * spb_140 : 12 * spb_140] - a5["lead_hooks"][: 4 * spb_140]))) > 0.015
    assert _bar_rms(a5["drums_hybrid"], spb_140, 11) > 0.15  # Bar 12 uninterrupted (old breakdown removed)
    # Act 5 B-section cowbell riff is strictly consonant over Bbmaj7 (bar 2) & Asus4 (bar 3), no step-15 bleed
    for b_i, st, n_name, _vel in meridian_patterns.ACT5_COWBELL_B_4BAR:
        assert st <= 14
        if b_i == 2:
            assert n_name not in ("Eb5", "E5")
        if b_i == 3:
            assert n_name not in ("Bb5", "Eb5")

    # Act 6: Bars 9-36 layer uncluttered choir/bell/piano-octave/topline depth vs Bars 1-8 (same chord bars)
    spb_172 = meridian_cfg.samples_per_bar_for_bpm(172)
    a6 = meridian_patterns.render_act6_liquid_dnb()
    assert float(np.mean(np.abs(a6["lead_hooks"][16 * spb_172 : 20 * spb_172] - a6["lead_hooks"][: 4 * spb_172]))) > 0.02
    assert _bar_rms(a6["lead_hooks"], spb_172, 28) > _bar_rms(a6["lead_hooks"], spb_172, 0) * 1.05
    assert float(np.mean(np.abs(a6["keys_plucks"][16 * spb_172 : 20 * spb_172] - a6["keys_plucks"][: 4 * spb_172]))) > 0.015
    assert _bar_rms(a6["keys_plucks"], spb_172, 20) > _bar_rms(a6["keys_plucks"], spb_172, 4) * 1.02
    assert _bar_rms(a6["choir_pads"], spb_172, 13) > _bar_rms(a6["choir_pads"], spb_172, 1) * 1.05

    # Act 7: Bars 9-16 evolve melody & swap snare voice; Bar 17 brings smoothed gated snare back
    spb_112 = meridian_cfg.samples_per_bar_for_bpm(112)
    a7 = meridian_patterns.render_act7_golden_climax()
    assert float(np.mean(np.abs(a7["lead_hooks"][8 * spb_112 : 12 * spb_112] - a7["lead_hooks"][: 4 * spb_112]))) > 0.02
    assert float(np.mean(np.abs(a7["drums_hybrid"][8 * spb_112 : 12 * spb_112] - a7["drums_hybrid"][: 4 * spb_112]))) > 0.015
    # Global Bars 236-238 (local 13-15) & 243-245 (local 20-22) stay smooth across boundaries (no splice clicks)
    for b_seam in (13, 16, 20, 24):
        s_seam = b_seam * spb_112
        for st_name in ("lead_hooks", "strings_cello", "drums_hybrid"):
            jump = float(np.max(np.abs(a7[st_name][s_seam] - a7[st_name][s_seam - 1])))
            assert jump < 0.25
    # Bar 18 (index 17) returns to the smoothed gated snare closely matching Bar 2 (index 1)
    d_b2 = a7["drums_hybrid"][spb_112 : 2 * spb_112].ravel()
    d_b18 = a7["drums_hybrid"][17 * spb_112 : 18 * spb_112].ravel()
    assert float(np.corrcoef(d_b2, d_b18)[0, 1]) > 0.96


def test_meridian_odyssey_visualizer_biomes_and_portals(monkeypatch):
    """Verify all 8 nature biomes, 7 portal wipes, 480x360->1280x960 pipeline & headless render."""
    assert cli_main._load_visualizer("meridian_odyssey") is meridian_vis
    assert (meridian_vis.NATIVE_W, meridian_vis.NATIVE_H) == (480, 360)
    assert (meridian_vis.PREVIEW_W, meridian_vis.PREVIEW_H) == (960, 720)
    assert (meridian_vis.EXPORT_W, meridian_vis.EXPORT_H, meridian_vis.EXPORT_FPS) == (1280, 960, 30)

    biomes = meridian_vis.build_all_biomes()
    assert len(biomes) == 8
    assert tuple(b.biome_id for b in biomes) == meridian_vis.BIOME_NAMES
    assert all(b.static_mesh.tri_count > 200 for b in biomes)

    amap = meridian_song.build_arrangement_map()
    bridge_by_act = {int(tb["act_index"]) - 1: float(tb["start_sec"]) for tb in amap.get("tempo_bridges", [])}
    secs = tuple(
        meridian_vis.BiomeSectionSpan(
            i, s["name"], s["biome"], s["bpm"], s["start_sec"], s["end_sec"], ramp_start_sec=bridge_by_act.get(i, -1.0)
        )
        for i, s in enumerate(amap["sections"])
    )

    # Verify every portal stops cleanly before near-clip plane, triggers high-opacity wipe, and clears after exit hold
    for i in range(7):
        assert biomes[i].portal_stop_pos is not None
        stop_dist = float(np.linalg.norm(biomes[i].portal_target_pos - biomes[i].portal_stop_pos))
        assert stop_dist >= 0.95
        seam_t = secs[i].end_sec
        cam_pre = meridian_vis.compute_camera_and_portal(seam_t - 0.05, secs, biomes, 10.0, 0.7, 540.0)
        cam_post = meridian_vis.compute_camera_and_portal(seam_t + 0.05, secs, biomes, 10.2, 0.7, 540.0)
        cam_hold = meridian_vis.compute_camera_and_portal(seam_t + 1.5, secs, biomes, 12.0, 0.7, 540.0)
        assert cam_pre.biome_idx == i and cam_pre.wipe_alpha > 0.7
        assert cam_post.biome_idx == i + 1 and cam_post.wipe_alpha > 0.7
        assert cam_hold.biome_idx == i + 1 and cam_hold.wipe_alpha == 0.0

    # Verify Act 2 crystal wipe & reduced parallax, Act 3 curved J-crevasse & reduced parallax,
    # Act 4 shark cue, Act 5 high-to-low opening glide, and Act 6 close-up yellow droplet pull-back
    assert biomes[1].wipe_rgb[2] > 200 and biomes[1].wipe_rgb[2] > biomes[1].wipe_rgb[0]
    assert biomes[1].pan_scale <= 0.5 and biomes[2].pan_scale <= 0.5
    crev_x_span = float(meridian_vis._CREVASSE_PTS_XZ[:, 0].max() - meridian_vis._CREVASSE_PTS_XZ[:, 0].min())
    assert crev_x_span > 4.0
    shark_mesh = meridian_vis._build_dynamic_biome_mesh(3, secs[3].ramp_start_sec + 4.5, 400.0, 800.0, 0.7, 0.5, section=secs[3])
    assert shark_mesh is not None and shark_mesh.tri_count > 100
    assert float(biomes[4].exit_start_pos[1]) > float(biomes[4].exit_hold_pos[1]) + 1.5
    assert float(biomes[5].exit_start_pos[2]) > 4.5 and biomes[5].exit_start_fov < 35.0

    # Outro fade reaches full darkness at 9:00.0
    cam_end = meridian_vis.compute_camera_and_portal(539.95, secs, biomes, 900.0, 0.0, 540.0)
    assert cam_end.biome_idx == 7 and cam_end.outro_fade > 0.95

    # Headless Pygame render smoke test across all 8 biomes
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    monkeypatch.setenv("SDL_AUDIODRIVER", "dummy")
    import pygame  # noqa: E402

    nf = 540 * 30
    ad = meridian_vis.MeridianAudioData(
        duration_sec=540.0,
        total_frames=nf,
        fps=30,
        title_display="Meridian Odyssey",
        sections=secs,
        beat_1x=np.linspace(0.0, 1000.0, nf, dtype=np.float32),
        beat_2x=np.linspace(0.0, 2000.0, nf, dtype=np.float32),
        bass_rms=np.full(nf, 0.65, dtype=np.float32),
        drums_rms=np.full(nf, 0.55, dtype=np.float32),
        high_flux=np.full(nf, 0.50, dtype=np.float32),
        melody_rms=np.full(nf, 0.60, dtype=np.float32),
        pad_rms=np.full(nf, 0.50, dtype=np.float32),
    )

    pygame.init()
    try:
        r = meridian_vis.MeridianOdysseyRenderer(pygame, ad, width=480, height=360)
        samples: list[np.ndarray] = []
        for s in secs:
            f_mid = int(0.5 * (s.start_sec + s.end_sec) * 30)
            surf = r.render_frame(f_mid)
            assert surf.get_size() == (480, 360)
            assert r.last_biome_id == s.biome
            assert r.last_triangle_count > 80
            arr = pygame.surfarray.array3d(surf).copy()
            assert float(np.std(arr)) > 10.0
            samples.append(arr)
        # Neighboring biomes are visually distinct
        for i in range(7):
            assert not np.array_equal(samples[i], samples[i + 1])

        # Verify arbitrary native 16:9 resolution rendering (zero letterboxing / aspect-aware projection)
        r_wide = meridian_vis.MeridianOdysseyRenderer(pygame, ad, width=640, height=360, native_w=640, native_h=360)
        wide_surf = r_wide.render_at_time(secs[2].start_sec + 21.0, bass_rms=0.58, high_flux=0.50)
        assert wide_surf.get_size() == (640, 360)
        wide_arr = pygame.surfarray.array3d(wide_surf)
        assert float(wide_arr[:16, :, :].mean()) > 4.0 and float(wide_arr[-16:, :, :].mean()) > 4.0
        assert float(wide_arr[:, :16, :].mean()) > 4.0 and float(wide_arr[:, -16:, :].mean()) > 4.0
    finally:
        pygame.quit()


def test_meridian_odyssey_wallpaper_exporter_cli(tmp_path):
    """Verify headless 16:9 wallpaper CLI helpers & native-resolution PNG export."""
    from tools import export_meridian_wallpapers as wp  # noqa: E402

    assert wp.parse_acts_arg(None) == (1, 2, 3, 4, 5, 6, 7, 8)
    assert wp.parse_acts_arg(["3", "1,8"]) == (1, 3, 8)
    assert len(wp.HERO_SHOTS) == 24

    written = wp.export_wallpapers(width=320, height=180, img_format="png", acts=[3, 8], out_dir=tmp_path)
    assert len(written) == 6
    assert all(p.exists() and p.suffix == ".png" and p.stat().st_size > 1000 for p in written)


def test_voronoi_time_warp_and_voice_mutation_determinism(monkeypatch):
    """Verify pure-NumPy Voronoi warp, VoronoiWarpSequencer & FormantGrainMutator determinism."""
    phases = np.linspace(0.0, 1.0, 16, endpoint=False)
    res_a = groovebox.voronoi_time_warp(phases, num_sites=14, blend=0.34, warp_strength_ms=13.5, seed=9801)
    res_b = groovebox.voronoi_time_warp(phases, num_sites=14, blend=0.34, warp_strength_ms=13.5, seed=9801)
    for key in ("warped_phase", "timing_offset_ms", "timing_offset_samples", "gate_scale", "cutoff_norm", "cell_id", "edge_proximity"):
        assert np.array_equal(res_a[key], res_b[key])

    # Blend=0.0 yields exact straight grid; noticeable blend produces bounded non-zero offsets
    res_zero = groovebox.voronoi_time_warp(phases, num_sites=14, blend=0.0, warp_strength_ms=13.5, seed=9801)
    assert np.allclose(res_zero["timing_offset_ms"], 0.0)
    assert np.allclose(res_zero["gate_scale"], 1.0)
    assert float(np.max(np.abs(res_a["timing_offset_ms"]))) > 1.5
    assert float(np.max(np.abs(res_a["timing_offset_ms"]))) <= 13.5 + 1e-4
    assert float(np.min(res_a["gate_scale"])) >= 0.42 - 1e-5
    assert float(np.max(res_a["gate_scale"])) <= 1.38 + 1e-5

    # Sequencer cutoff curve & warped step timing
    seq = groovebox.VoronoiWarpSequencer(voronoi_cfg.SAMPLES_PER_BAR, num_sites=14, blend=0.34, seed=9801)
    warped = seq.warp_steps([0, 4, 8, 12], bars=2, steps_per_bar=16, anchor_downbeats=True)
    assert len(warped) == 8
    assert abs(warped[0].offset_ms) < 3.0  # Beat 1 anchored tightly
    curve = seq.cutoff_curve(voronoi_cfg.SAMPLES_PER_BAR, min_hz=500.0, max_hz=6800.0)
    assert curve.shape == (voronoi_cfg.SAMPLES_PER_BAR,)
    assert float(np.min(curve)) >= 499.0 and float(np.max(curve)) <= 6801.0

    # Voice mutation filter determinism & SciPy-optional NumPy fallback
    lead_test = synth.synth_pulse_duty_lead(440.0, duration=1.58, duty=0.25, seed=101)
    mut_a = synth.voice_mutation_filter(lead_test, samples_per_bar=voronoi_cfg.SAMPLES_PER_BAR, mutation_prob=0.65, seed=9941)
    mut_b = synth.FormantGrainMutator(samples_per_bar=voronoi_cfg.SAMPLES_PER_BAR, mutation_prob=0.65, seed=9941).process(lead_test)
    assert mut_a.shape == (lead_test.shape[0], 2)
    assert np.allclose(mut_a, mut_b, atol=1e-6)
    assert float(np.mean(np.abs(mut_a - synth.to_stereo(lead_test)))) > 0.01

    # Verify SciPy-absent pure-NumPy fallback executes cleanly without errors
    monkeypatch.setattr(synth, "scipy_signal", None)
    mut_np = synth.voice_mutation_filter(lead_test, samples_per_bar=voronoi_cfg.SAMPLES_PER_BAR, mutation_prob=0.65, seed=9941)
    assert mut_np.shape == (lead_test.shape[0], 2)
    assert np.all(np.isfinite(mut_np))


def test_voronoi_prism_timing_registration_and_stems():
    """Verify voronoi_prism exact integer timing, registry, TRACK_COLORS, patterns & mono sub."""
    assert voronoi_cfg.BPM == 152
    assert voronoi_cfg.BEATS_PER_BAR == 4
    assert voronoi_cfg.SAMPLES_PER_BEAT == 17407
    assert voronoi_cfg.SAMPLES_PER_BAR == 69628
    assert voronoi_cfg.TOTAL_BARS == 114
    assert voronoi_cfg.TOTAL_SAMPLES == 69628 * 114
    assert abs(voronoi_cfg.TOTAL_DURATION_SECONDS - 180.0) < 0.05
    assert voronoi_cfg.TRACK_NAMES == ("drums", "bass", "lead", "voices", "fx")

    # Registration, CLI & distinct player.py colors
    spec = get_track("voronoi_prism")
    assert spec.name == "voronoi_prism"
    assert cli_main.VISUALIZER_MODULES["voronoi_prism"] == "visualizer_voronoi_prism"
    assert cli_main._load_visualizer("voronoi_prism") is voronoi_vis
    layer_colors = [player.TRACK_COLORS[layer] for layer in voronoi_cfg.TRACK_NAMES]
    assert len(set(layer_colors)) == len(voronoi_cfg.TRACK_NAMES)

    # Arrangement map integrity
    amap = voronoi_song.build_arrangement_map()
    assert amap["audio_file"] == "master.ogg"
    assert amap["total_bars"] == 114
    assert len(amap["bars"]) == 114
    assert len(amap["sections"]) == 6
    assert amap["sections"][0]["start_bar"] == 1
    assert amap["sections"][-1]["end_bar"] == 114

    # Deterministic sample bank & pattern clips + strictly mono < 120 Hz bass
    bank1 = voronoi_patterns.build_voronoi_sample_bank(seed=9811)
    bank2 = voronoi_patterns.build_voronoi_sample_bank(seed=9811)
    assert np.array_equal(bank1.kick_deep, bank2.kick_deep)
    assert np.array_equal(bank1.fm_click_hi, bank2.fm_click_hi)
    assert np.array_equal(bank1.grain_slice_a, bank2.grain_slice_a)

    drums_clip, sc_clip = voronoi_patterns.render_drums_loop(bank1, bars=2, mode="dense_a", seed=9822)
    assert drums_clip.shape == (2 * voronoi_cfg.SAMPLES_PER_BAR, 2)
    assert sc_clip.shape == drums_clip.shape
    assert float(np.sqrt(np.mean(drums_clip * drums_clip))) > 0.04

    bass_clip = voronoi_patterns.render_bass_loop(bars=2, progression="A", mode="groove", seed=9842)
    assert bass_clip.shape == (2 * voronoi_cfg.SAMPLES_PER_BAR, 2)
    # Verify < 120 Hz sub-bass is overwhelmingly mono vs mid energy (FFT side/mid ratio)
    freqs = np.fft.rfftfreq(bass_clip.shape[0], d=1.0 / float(config.SAMPLE_RATE))
    sub_mask = (freqs >= 25.0) & (freqs < 120.0)
    mid_spec = np.abs(np.fft.rfft(0.5 * (bass_clip[:, 0] + bass_clip[:, 1])))
    side_spec = np.abs(np.fft.rfft(0.5 * (bass_clip[:, 0] - bass_clip[:, 1])))
    sub_side_ratio = float(np.sqrt(np.mean(side_spec[sub_mask] ** 2))) / max(
        1e-9, float(np.sqrt(np.mean(mid_spec[sub_mask] ** 2)))
    )
    assert sub_side_ratio < 0.02  # Strictly mono < 120 Hz sub-bass


def test_voronoi_prism_visualizer_low_flash_and_headless(monkeypatch):
    """Verify low-flash luminance clamping & headless rendering for visualizer_voronoi_prism."""
    assert (voronoi_vis.EXPORT_W, voronoi_vis.EXPORT_H, voronoi_vis.FPS) == (1280, 960, 30)
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    monkeypatch.setenv("SDL_AUDIODRIVER", "dummy")
    import pygame  # noqa: E402

    amap = voronoi_song.build_arrangement_map()
    sr = config.SAMPLE_RATE
    # 4-second synthetic test master with abrupt amplitude step to stress-test low-flash guard
    t = np.arange(sr * 4, dtype=np.float32) / float(sr)
    mono = (0.4 * np.sin(2.0 * np.pi * 65.0 * t) + 0.25 * np.sin(2.0 * np.pi * 1200.0 * t)).astype(np.float32)
    mono[sr * 2 :] *= 2.5
    ad = voronoi_vis.extract_voronoi_audio_data(mono, sr, amap, fps=30)
    assert ad.total_frames == 120

    pygame.init()
    try:
        r = voronoi_vis.VoronoiPrismRenderer(pygame, ad, width=320, height=240)
        prev_lum = None
        for f_idx in range(30, 80):
            surf = r.render_frame(f_idx)
            assert surf.get_size() == (320, 240)
            arr = pygame.surfarray.array3d(surf)
            assert int(arr.max()) <= int(voronoi_vis.MAX_PIXEL_VAL)
            if prev_lum is not None:
                assert abs(r.last_mean_luminance - prev_lum) <= voronoi_vis.MAX_FRAME_LUM_DELTA + 0.15
            prev_lum = r.last_mean_luminance
        # Ensure rendered frames have rich visual contrast (not blank)
        assert float(np.std(arr)) > 8.0
    finally:
        pygame.quit()


def test_clarinet_chalumeau_and_close_guitar_dsp(monkeypatch):
    """Verify clarinet odd-harmonic reed voice, close-miked guitar slides/picks & NumPy fallback."""
    sr = config.SAMPLE_RATE

    # 1) Chalumeau clarinet: determinism, odd-harmonic dominance, breath noise & formant compatibility
    f0 = 220.0  # A3 chalumeau register
    cl_a = synth.synth_clarinet_chalumeau(f0, duration=0.85, reed_pressure=0.62, breathiness=0.18, seed=9951)
    cl_b = synth.synth_clarinet_chalumeau(f0, duration=0.85, reed_pressure=0.62, breathiness=0.18, seed=9951)
    assert cl_a.ndim == 1 and cl_a.dtype == np.float32
    assert np.array_equal(cl_a, cl_b)
    assert float(np.max(np.abs(cl_a))) > 0.20

    # Steady-state middle slice: odd harmonics (1f, 3f, 5f) must strongly dominate even (2f, 4f)
    mid = cl_a[int(0.20 * sr) : int(0.65 * sr)]
    spec = np.abs(np.fft.rfft(mid * np.hanning(mid.shape[0]))) ** 2
    freqs = np.fft.rfftfreq(mid.shape[0], d=1.0 / float(sr))

    def _band_e(target_hz: float) -> float:
        m = (freqs >= target_hz - 18.0) & (freqs <= target_hz + 18.0)
        return float(np.sum(spec[m]))

    odd_e = _band_e(f0) + _band_e(3.0 * f0) + _band_e(5.0 * f0)
    even_e = _band_e(2.0 * f0) + _band_e(4.0 * f0)
    assert odd_e > even_e * 6.0

    # Compatibility with formant_filter_morph and FormantGrainMutator
    morphed = synth.formant_filter_morph(cl_a, start_state="oo", end_state="hollow", sample_rate=sr)
    mutated = synth.FormantGrainMutator(
        samples_per_bar=smelting_cfg.SAMPLES_PER_BAR, mutation_prob=0.8, seed=9953
    ).process(cl_a)
    assert morphed.shape == cl_a.shape and np.all(np.isfinite(morphed))
    assert mutated.shape == (cl_a.shape[0], 2) and np.all(np.isfinite(mutated))

    # 2) Close-miked guitar note, wound-string finger slide & CloseGuitarInterludeHelper
    g_pick = synth.synth_close_guitar_note(146.83, duration=0.65, pick_contact=0.75, seed=9961)
    g_nopick = synth.synth_close_guitar_note(146.83, duration=0.65, pick_contact=0.0, seed=9961)
    assert g_pick.ndim == 1 and g_pick.dtype == np.float32
    # Pick-on-string contact transient adds measurable crisp attack energy in first 8 ms
    atk_n = int(0.008 * sr)
    assert float(np.sqrt(np.mean((g_pick[:atk_n] - g_nopick[:atk_n]) ** 2))) > 0.01

    slide_a = synth.synth_guitar_finger_slide(146.83, 220.0, duration=0.14, velocity=0.6, seed=9967)
    slide_b = synth.synth_guitar_finger_slide(146.83, 220.0, duration=0.14, velocity=0.6, seed=9967)
    assert np.array_equal(slide_a, slide_b)
    assert float(np.max(np.abs(slide_a))) > 0.05

    helper = groovebox.CloseGuitarInterludeHelper(smelting_cfg.SAMPLES_PER_BAR, seed=9971)
    ev_pair = (
        groovebox.CloseGuitarEvent(0, 0.0, "D3", 4.0, 0.82),
        groovebox.CloseGuitarEvent(0, 6.0, "A3", 5.0, 0.84, slide_in=True),
    )
    phrase_a = helper.render_interlude(ev_pair, bars=1)
    phrase_b = helper.render_interlude(ev_pair, bars=1)
    assert phrase_a.shape == (smelting_cfg.SAMPLES_PER_BAR, 2)
    assert np.array_equal(phrase_a, phrase_b)
    assert float(np.sqrt(np.mean(phrase_a * phrase_a))) > 0.02

    # 3) Conical oboe, GateArticulationRampSequencer & ConsonantFlutterWindGenerator
    ob_a = synth.synth_oboe(440.0, duration=0.65, reed_bite=0.64, seed=9981)
    ob_b = synth.synth_oboe(440.0, duration=0.65, reed_bite=0.64, seed=9981)
    assert ob_a.ndim == 1 and ob_a.dtype == np.float32 and np.array_equal(ob_a, ob_b)
    # Conical bore oboe has strong 2nd (even) harmonic energy relative to fundamental
    ob_mid = ob_a[int(0.18 * sr) : int(0.50 * sr)]
    ob_spec = np.abs(np.fft.rfft(ob_mid * np.hanning(ob_mid.shape[0]))) ** 2
    ob_freqs = np.fft.rfftfreq(ob_mid.shape[0], d=1.0 / float(sr))
    ob_h1 = float(np.sum(ob_spec[(ob_freqs >= 420.0) & (ob_freqs <= 460.0)]))
    ob_h2 = float(np.sum(ob_spec[(ob_freqs >= 860.0) & (ob_freqs <= 900.0)]))
    assert ob_h2 > ob_h1 * 0.40

    ramp_seq = groovebox.GateArticulationRampSequencer(
        smelting_cfg.SAMPLES_PER_BAR, gate_start=0.92, gate_end=0.26, seed=9983
    )
    ramp_plan = ramp_seq.plan_ramp(smelting_patterns.OBOE_INTRO_RAMP_EVENTS, bars=4)
    assert len(ramp_plan) == len(smelting_patterns.OBOE_INTRO_RAMP_EVENTS)
    assert ramp_plan[0].gate_ratio > 0.85 and ramp_plan[-1].gate_ratio < 0.35
    assert ramp_plan[0].attack_s > ramp_plan[-1].attack_s
    ramp_buf_a = ramp_seq.render_ramp(smelting_patterns.OBOE_INTRO_RAMP_EVENTS, bars=4)
    ramp_buf_b = ramp_seq.render_ramp(smelting_patterns.OBOE_INTRO_RAMP_EVENTS, bars=4)
    assert ramp_buf_a.shape == (4 * smelting_cfg.SAMPLES_PER_BAR, 2)
    assert np.array_equal(ramp_buf_a, ramp_buf_b)

    flutter_gen = groovebox.ConsonantFlutterWindGenerator(
        smelting_cfg.SAMPLES_PER_BAR, harmony=smelting_cfg.HARMONY_TRACK, seed=9989
    )
    fl_buf, fl_events = flutter_gen.render_flutters(4, trigger_bars=(0, 1, 2, 3), start_bar_global=1)
    assert fl_buf.shape == (4 * smelting_cfg.SAMPLES_PER_BAR, 2) and len(fl_events) >= 8
    # Verify zero b2 (+/-1 semitone) rubs between consecutive fast flutter notes or against chord root
    for i in range(1, len(fl_events)):
        if fl_events[i].bar == fl_events[i - 1].bar:
            assert abs(fl_events[i].midi_note - fl_events[i - 1].midi_note) % 12 not in (1, 11)
    for ev in fl_events:
        chord_pcs = smelting_cfg.HARMONY_TRACK.chord_at(1 + ev.bar).chord_tones
        assert ((ev.pitch_class - chord_pcs[0]) % 12) not in (1, 11)

    # 4) SciPy-absent pure-NumPy fallback executes cleanly without errors
    monkeypatch.setattr(synth, "scipy_signal", None)
    cl_np = synth.synth_clarinet_chalumeau(220.0, duration=0.45, formant_start="oo", formant_end="eh", seed=9951)
    g_np = synth.synth_close_guitar_note(196.0, duration=0.45, slide_from_freq=146.83, seed=9961)
    ob_np = synth.synth_oboe(440.0, duration=0.45, seed=9981)
    assert np.all(np.isfinite(cl_np)) and float(np.max(np.abs(cl_np))) > 0.1
    assert np.all(np.isfinite(g_np)) and float(np.max(np.abs(g_np))) > 0.1
    assert np.all(np.isfinite(ob_np)) and float(np.max(np.abs(ob_np))) > 0.1


def test_smelting_atrium_timing_breakdowns_and_stems():
    """Verify smelting_atrium 124 BPM/155-bar timing, strict 0.0 bass dropouts, guitar windows & stems."""
    assert smelting_cfg.BPM == 124
    assert smelting_cfg.BEATS_PER_BAR == 4
    assert smelting_cfg.SAMPLES_PER_BEAT == 21338
    assert smelting_cfg.SAMPLES_PER_BAR == 85352
    assert smelting_cfg.TOTAL_BARS == 155
    assert smelting_cfg.TOTAL_SAMPLES == 85352 * 155
    assert abs(smelting_cfg.TOTAL_DURATION_SECONDS - 300.0) < 0.05
    assert smelting_cfg.TRACK_NAMES == (
        "drums_ind",
        "bass_synth",
        "clarinet_lead",
        "guitar_interlude",
        "harp_plucks",
        "atrium_pads",
        "fx_cuts",
    )

    # Registry, CLI visualizer mapping & distinct player.py colors
    spec = get_track("smelting_atrium")
    assert spec.name == "smelting_atrium"
    assert cli_main.VISUALIZER_MODULES["smelting_atrium"] == "visualizer_smelting_atrium"
    assert cli_main._load_visualizer("smelting_atrium") is smelting_vis
    layer_colors = [player.TRACK_COLORS[layer] for layer in smelting_cfg.TRACK_NAMES]
    assert len(set(layer_colors)) == len(smelting_cfg.TRACK_NAMES)

    # Arrangement map integrity & strict 0.0 bass_synth gain metadata during dropouts
    amap = smelting_song.build_arrangement_map()
    assert amap["audio_file"] == "master.ogg"
    assert amap["total_bars"] == 155
    assert len(amap["bars"]) == 155
    assert len(amap["sections"]) == 8
    assert amap["sections"][0]["start_bar"] == 1
    assert amap["sections"][-1]["end_bar"] == 155

    for b0, b1 in ((1, 16), (45, 60), (97, 116), (149, 155)):
        for bar_num in range(b0, b1 + 1):
            b_meta = amap["bars"][bar_num - 1]
            assert b_meta["tracks"]["bass_synth"]["active"] is False
            assert b_meta["tracks"]["bass_synth"]["gain"] == 0.0

    # Rendered bass_synth timeline: exact 0.0 in Bars 1-16, 45-60, 97-116, 149-155 & mono <120 Hz
    bass_raw, macros = smelting_patterns.render_bass_synth_timeline(seed=6451)
    bass_clean = smelting_song._enforce_zero_bass_windows(bass_raw)
    assert len(macros) >= 3
    assert bass_clean.shape == (smelting_cfg.TOTAL_SAMPLES, 2)
    for b0, b1 in ((1, 16), (45, 60), (97, 116), (149, 155)):
        s0 = smelting_cfg.bar_to_sample(b0 - 1)
        s1 = smelting_cfg.bar_to_sample(b1)
        assert float(np.max(np.abs(bass_clean[s0:s1]))) == 0.0

    # Active Drive I bass (Bars 17-20) has strong mono <120 Hz energy
    drive_seg = bass_clean[smelting_cfg.bar_to_sample(16) : smelting_cfg.bar_to_sample(20)]
    assert float(np.sqrt(np.mean(drive_seg * drive_seg))) > 0.08
    freqs = np.fft.rfftfreq(drive_seg.shape[0], d=1.0 / float(config.SAMPLE_RATE))
    sub_mask = (freqs >= 25.0) & (freqs < 120.0)
    mid_spec = np.abs(np.fft.rfft(0.5 * (drive_seg[:, 0] + drive_seg[:, 1])))
    side_spec = np.abs(np.fft.rfft(0.5 * (drive_seg[:, 0] - drive_seg[:, 1])))
    sub_side_ratio = float(np.sqrt(np.mean(side_spec[sub_mask] ** 2))) / max(
        1e-9, float(np.sqrt(np.mean(mid_spec[sub_mask] ** 2)))
    )
    assert sub_side_ratio < 0.02

    # Guitar interlude stem active in 9-12, 53-60, 69-72 (quiet), 105-112 (breathing solo), 125-128, 137-143 & 145-147
    guitar_stem = smelting_patterns.render_guitar_interlude_timeline(seed=6611)
    assert guitar_stem.shape == (smelting_cfg.TOTAL_SAMPLES, 2)
    for g0, g1 in ((9, 12), (53, 60), (69, 72), (105, 112), (125, 128), (137, 143), (145, 147)):
        seg = guitar_stem[smelting_cfg.bar_to_sample(g0 - 1) : smelting_cfg.bar_to_sample(g1)]
        assert float(np.sqrt(np.mean(seg * seg))) > 0.015
    # Bar 53 interlude richer than 2 notes/bar (>24); Bar 105 solo expressive & less dense (40..62)
    assert len(smelting_patterns.GUITAR_INTERLUDE_1_NOTES) >= 28
    assert 40 <= len(smelting_patterns.GUITAR_INTERLUDE_2_NOTES) <= 62
    assert len(smelting_patterns.GUITAR_DROP2_QUIET_NOTES) >= 10
    assert len(smelting_patterns.GUITAR_SPOT_1_NOTES) >= 20
    assert len(smelting_patterns.GUITAR_SPOT_2_NOTES) >= 25
    # Clarinet mix gain trimmed ~10% and staggered out on Bar 61 for smooth Bar 60->61 transition
    assert smelting_song.TRACK_MIX_GAINS["clarinet_lead"] <= 0.78
    assert amap["bars"][60]["tracks"]["clarinet_lead"]["active"] is False
    drive_g = guitar_stem[smelting_cfg.bar_to_sample(16) : smelting_cfg.bar_to_sample(44)]
    assert float(np.max(np.abs(drive_g))) == 0.0

    # Pure D Phrygian checks across chords, clarinet, oboe ramps, pickups & guitar plucks
    phryg_pcs = smelting_cfg.D_PHRYGIAN_PITCH_CLASSES
    assert smelting_cfg.SCALE == "phrygian"
    assert phryg_pcs == frozenset({2, 3, 5, 7, 9, 10, 0})
    for _c_name, c_notes in smelting_cfg.CHORD_VOICINGS_PHRYGIAN + smelting_cfg.CHORD_VOICINGS_BREAKDOWN:
        assert all((config.note_to_midi(n) % 12) in phryg_pcs for n in c_notes)
    for motif in (
        smelting_patterns.CLARINET_OSTINATO_4BAR,
        smelting_patterns.CLARINET_DESC_B_4BAR,
        smelting_patterns.CLARINET_UPPER_LIFT_4BAR,
        smelting_patterns.CLARINET_SURGE_A_4BAR,
        smelting_patterns.CLARINET_ARCH_C_4BAR,
        smelting_patterns.CLARINET_OCTAVE_ALT_4BAR,
        smelting_patterns.CLARINET_CHAMBER_4BAR,
        smelting_patterns.CLARINET_CLIMAX_4BAR,
        smelting_patterns.CELLO_COUNTER_4BAR,
    ):
        assert all((config.note_to_midi(n) % 12) in phryg_pcs for _, _, n, _, _, _ in motif)
    for seq_ev in (
        smelting_patterns.OBOE_INTRO_RAMP_EVENTS,
        smelting_patterns.OBOE_PRELOCK_EVENTS,
        smelting_patterns.CLARINET_PICKUP_DOUBLETS,
        smelting_patterns.GUITAR_INTRO_NOTES,
        smelting_patterns.GUITAR_INTERLUDE_1_NOTES,
        smelting_patterns.GUITAR_DROP2_QUIET_NOTES,
        smelting_patterns.GUITAR_INTERLUDE_2_NOTES,
        smelting_patterns.GUITAR_SPOT_1_NOTES,
        smelting_patterns.GUITAR_SPOT_2_NOTES,
        smelting_patterns.GUITAR_CODA_NOTES,
    ):
        assert all((config.note_to_midi(n) % 12) in phryg_pcs for _, _, n, _, _ in seq_ev)
    # 8-bar sub-phases cover Bars 20-44, 65-96 & 121-144 with >=2 distinct changes per transition
    sub_phases = amap["sub_phases"]
    assert len(sub_phases) == 10
    covered_bars = {
        b for sp in sub_phases for b in range(int(sp["start_bar"]), int(sp["end_bar"]) + 1)
    }
    for req_a, req_b in ((20, 44), (65, 96), (121, 144)):
        assert set(range(req_a, req_b + 1)).issubset(covered_bars)
    for idx in range(1, len(sub_phases)):
        prev_sp, cur_sp = sub_phases[idx - 1], sub_phases[idx]
        if int(cur_sp["start_bar"]) == int(prev_sp["end_bar"]) + 1:
            diffs = sum(
                prev_sp[k] != cur_sp[k]
                for k in ("melody", "secondary_voice", "cutoff_trajectory", "drum_mode")
            )
            assert diffs >= 2

    # Audible wide-stereo atrium_pads (>135 Hz) & evolving Bars 1-16 ambience bed
    pads_stem = smelting_patterns.render_atrium_pads_timeline(seed=6811)
    pad_drive = pads_stem[smelting_cfg.bar_to_sample(20) : smelting_cfg.bar_to_sample(24)]
    assert float(np.sqrt(np.mean(pad_drive * pad_drive))) > 0.035
    p_freqs = np.fft.rfftfreq(pad_drive.shape[0], d=1.0 / float(config.SAMPLE_RATE))
    hi_mask = (p_freqs >= 180.0) & (p_freqs <= 3500.0)
    p_mid = np.abs(np.fft.rfft(0.5 * (pad_drive[:, 0] + pad_drive[:, 1])))
    p_side = np.abs(np.fft.rfft(0.5 * (pad_drive[:, 0] - pad_drive[:, 1])))
    pad_side_ratio = float(np.sqrt(np.mean(p_side[hi_mask] ** 2))) / max(
        1e-9, float(np.sqrt(np.mean(p_mid[hi_mask] ** 2)))
    )
    assert pad_side_ratio > 0.15

    # Wind-free Bars 1-16 fx_cuts: Bars 2-15 have zero continuous wind noise (only Bar 1 stab & Bar 16 swell)
    bank = smelting_patterns.build_industrial_drum_bank(seed=6411)
    fx_stem = smelting_patterns.render_fx_cuts_timeline(
        bank, np.zeros((smelting_cfg.TOTAL_SAMPLES, 2), dtype=np.float32), seed=6911
    )
    intro_mid_fx = fx_stem[smelting_cfg.bar_to_sample(2) : smelting_cfg.bar_to_sample(15)]
    assert float(np.max(np.abs(intro_mid_fx))) < 1e-4
    assert not hasattr(smelting_patterns, "_render_evolving_intro_ambience")

    # Guitar finger-slide coupling is removed from smelting_atrium patterns
    pat_src = Path(smelting_patterns.__file__).read_text(encoding="utf-8")
    assert "synth_guitar_finger_slide" not in pat_src
    assert "CloseGuitarInterludeHelper" not in pat_src
    assert len(cobalt_atrium_v1_patterns.CLARINET_DORIAN_V1_4BAR) > 0


def test_smelting_atrium_visualizer_bayer_cutaways_and_headless(monkeypatch):
    """Verify Smelting Atrium foundry bots, passby carrier, persistent queues, no HUD & dimming."""
    assert smelting_vis.DISPLAY_TITLE == "Smelting Atrium"
    assert get_track("smelting_atrium").title.startswith("Smelting Atrium")
    assert (smelting_vis.EXPORT_W, smelting_vis.EXPORT_H, smelting_vis.FPS) == (1280, 960, 30)
    bmap = smelting_vis.build_bayer_dither_map(16, 16, strength=6.5)
    assert bmap.shape == (16, 16)
    assert np.allclose(bmap[:4, :4], bmap[4:8, 4:8])  # Exact 4x4 periodic Bayer tiling
    grad = np.tile(np.linspace(20, 180, 16, dtype=np.uint8)[:, None, None], (1, 16, 3))
    dith = smelting_vis.apply_bayer_dither_rgb(grad, bmap, levels=24)
    assert dith.shape == (16, 16, 3) and dith.dtype == np.uint8

    # Camera beats cover Bars 1-155 continuously with all 6 shot types (>=4 bars each)
    covered = set()
    seen_modes = set()
    for cb in smelting_vis.CAMERA_BEATS:
        assert cb.mode in smelting_vis.CAMERA_BEAT_MODES
        assert (cb.end_bar - cb.start_bar + 1) >= 4
        seen_modes.add(cb.mode)
        covered.update(range(cb.start_bar, cb.end_bar + 1))
    assert covered == set(range(1, 156))
    assert seen_modes == {
        "wide_hall",
        "furnace_closeup",
        "bot_task",
        "workpiece_anvil",
        "chain_hoist",
        "guitar_solo",
        "passby",
    }

    # Overhead roof-mounted chain crane: 6-phase cycle, geared trolley, brake/ratchet hold,
    # inverse slack bag fill, 2:1 pulley math, proximity glow & single-source drop alignment
    hoist_phases = set()
    hoist_modes = set()
    carried_xs = []
    prox_at_stack = []
    prox_near_furnace = []
    translate_ys = []
    bag_high_lift = []
    bag_low_lift = []
    for k in range(80):
        bf = 17.0 + k * 0.1
        hs = smelting_vis.compute_hoist_cycle(
            bf, k * 0.4, 120.0, 360.0, 80.0, 360.0, 170.0, 260.0, in_breakdown=False
        )
        hoist_phases.add(hs.phase)
        hoist_modes.add(hs.hoist_mode)
        assert abs(hs.chain_travel_px - 2.0 * (360.0 - hs.latch_y)) < 1e-4
        assert abs(hs.load_chain_len_px - (hs.latch_y - 90.0)) < 1e-4
        assert abs(
            hs.trolley_wheel_angle_rad
            - (hs.trolley_x - 120.0) / smelting_vis.TROLLEY_WHEEL_RADIUS_PX
        ) < 1e-4
        assert abs(
            hs.trolley_hand_chain_px
            - (hs.trolley_x - 120.0) * smelting_vis.TROLLEY_HAND_CHAIN_RATIO
        ) < 1e-4
        assert abs(
            hs.hoist_hand_chain_px - hs.chain_travel_px * smelting_vis.HOIST_HAND_CHAIN_RATIO
        ) < 1e-4
        if hs.phase == "translate":
            assert hs.brake_locked is True and hs.hoist_vy == 0.0
            translate_ys.append(hs.latch_y)
        if hs.phase in ("lower", "latch", "raise", "charge_lower"):
            assert hs.trolley_vx == 0.0
        if hs.latch_y <= 175.0:
            bag_high_lift.append(hs.slack_bag_fill)
        elif hs.latch_y >= 340.0:
            bag_low_lift.append(hs.slack_bag_fill)
        if hs.carrying_billet:
            carried_xs.append(hs.trolley_x)
            if hs.trolley_x < 140.0:
                prox_at_stack.append(hs.furnace_proximity)
            elif hs.trolley_x > 330.0:
                prox_near_furnace.append(hs.furnace_proximity)
    assert hoist_phases == {"lower", "latch", "raise", "translate", "charge_lower", "return"}
    assert hoist_modes == {"lowering", "hold", "raising"}
    assert max(translate_ys) - min(translate_ys) < 1e-6  # Zero vertical drift under brake lock
    assert min(bag_high_lift) > 0.90 and max(bag_low_lift) < 0.15  # Slack bag fills inversely
    assert min(carried_xs) <= 130.0 and max(carried_xs) >= 340.0
    assert max(prox_near_furnace) > max(prox_at_stack) * 2.0

    # Exact single-source unlatch alignment: payload_xy matches release_xy with zero teleport
    rel_cyc = 3
    bar_rel = 1.0 + (
        float(rel_cyc) + smelting_vis.HOIST_RELEASE_U - smelting_vis.HOIST_CYCLE_PHASE_OFFSET
    ) * smelting_vis.HOIST_CYCLE_BARS
    hs_pre = smelting_vis.compute_hoist_cycle(
        bar_rel - 1e-4, 1.5, 120.0, 360.0, 80.0, 360.0, 170.0, 260.0, in_breakdown=False
    )
    hs_post = smelting_vis.compute_hoist_cycle(
        bar_rel + 1e-4, 1.5, 120.0, 360.0, 80.0, 360.0, 170.0, 260.0, in_breakdown=False
    )
    assert hs_pre.carrying_billet is True and hs_post.carrying_billet is False
    assert hs_pre.brake_locked is True and hs_pre.hoist_vy == 0.0
    assert abs(hs_pre.payload_x - hs_pre.release_x) < 1e-2
    assert abs(hs_pre.payload_y - hs_pre.release_y) < 0.25
    h_at_rel, _ = smelting_vis.compute_dropoff_queues(bar_rel + 1e-4)
    assert h_at_rel[-1].slot_index == hs_pre.target_slot_index
    assert h_at_rel[-1].drop_progress < 0.05

    # Left track-bot executes 4-stage forge -> clear_aside -> fetch_next -> place_resume cycle
    smith_stages = set()
    min_smith_x_off = 0.0
    for k in range(160):
        st = smelting_vis.compute_smith_cycle(17.0 + k * 0.1, k * 0.2, in_breakdown=False)
        smith_stages.add(st.stage)
        min_smith_x_off = min(min_smith_x_off, st.bot_x_offset)
    assert smith_stages == {"forge", "clear_aside", "fetch_next", "place_resume"}
    assert min_smith_x_off < -35.0

    # Persistent unlatch / drop-off queues: released payloads persist, cool, fade, and stay capped
    h_early, _ = smelting_vis.compute_dropoff_queues(12.7)
    assert len(h_early) >= 1 and len(h_early) <= smelting_vis.MAX_HOIST_DROPOFF_QUEUE
    assert h_early[-1].drop_progress < 1.0  # freshly unlatched billet is still dropping
    h_later, r_later = smelting_vis.compute_dropoff_queues(38.0)
    assert 1 <= len(h_later) <= smelting_vis.MAX_HOIST_DROPOFF_QUEUE
    assert 1 <= len(r_later) <= smelting_vis.MAX_RACK_DROPOFF_QUEUE
    assert h_later[0].heat_glow < h_later[-1].heat_glow  # older dropped ingot has cooled more
    assert all(0.0 <= item.alpha <= 1.0 for item in h_later + r_later)

    # 2-bone arm IK aligns wrist accurately within reach
    el, wr = smelting_vis.solve_two_bone_ik((0.0, 0.0), (36.0, 12.0), 28.0, 26.0, bend_sign=-1.0)
    assert abs(math.hypot(wr[0] - 36.0, wr[1] - 12.0)) < 1e-3
    assert abs(math.hypot(el[0], el[1]) - 28.0) < 1e-3

    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    monkeypatch.setenv("SDL_AUDIODRIVER", "dummy")
    import pygame  # noqa: E402

    amap = smelting_song.build_arrangement_map()
    fps = 30
    total_frames = int(round(smelting_cfg.TOTAL_DURATION_SECONDS * fps))
    t_arr = np.arange(total_frames, dtype=np.float32) / float(fps)
    beat_1x = (t_arr * (smelting_cfg.BPM / 60.0)).astype(np.float32)
    bar_f = (1.0 + beat_1x * 0.25).astype(np.float32)
    bass_env = np.full(total_frames, 0.85, dtype=np.float32)
    high_env = np.full(total_frames, 0.65, dtype=np.float32)
    for b0, b1 in ((1, 16), (45, 60), (97, 116), (149, 155)):
        m = (bar_f >= float(b0)) & (bar_f < float(b1 + 1))
        bass_env[m] = 0.0
        high_env[m] = 0.08
    ad = smelting_vis.SmeltingAtriumAudioData(
        duration_sec=smelting_cfg.TOTAL_DURATION_SECONDS,
        total_frames=total_frames,
        fps=fps,
        bpm=float(smelting_cfg.BPM),
        total_bars=smelting_cfg.TOTAL_BARS,
        beat_1x=beat_1x,
        beat_2x=(beat_1x * 2.0).astype(np.float32),
        bar_float=bar_f,
        bass_rms=bass_env,
        drums_rms=np.where(bass_env > 0.0, 0.72, 0.12).astype(np.float32),
        drums_flux=high_env,
        clarinet_rms=np.full(total_frames, 0.55, dtype=np.float32),
        guitar_rms=np.full(total_frames, 0.45, dtype=np.float32),
        harp_rms=np.full(total_frames, 0.35, dtype=np.float32),
        pads_rms=np.full(total_frames, 0.52, dtype=np.float32),
        high_flux=high_env,
        sections=smelting_vis._parse_sections(amap, smelting_cfg.TOTAL_DURATION_SECONDS),
    )

    pygame.init()
    try:
        # Static silhouette props stay dark charcoal (strictly zero head lamps)
        bank = smelting_vis.build_foundry_sprite_bank(pygame)
        for prop in (bank.bot_passby, bank.ingot_stack, bank.anvil_prop):
            px_rgb = pygame.surfarray.array3d(prop.base_surf)
            px_a = pygame.surfarray.array_alpha(prop.base_surf)
            assert int(np.sum(px_a > 128)) > 400
            assert int(px_rgb[px_a > 128].max()) <= 32

        r = smelting_vis.SmeltingAtriumRenderer(pygame, ad, width=320, height=240)
        f_wide = int(round(smelting_cfg.bar_to_seconds(20) * fps))
        f_hoist = int(round(smelting_cfg.bar_to_seconds(25) * fps))
        f_bot = int(round(smelting_cfg.bar_to_seconds(29) * fps))
        f_anvil = int(round(smelting_cfg.bar_to_seconds(32) * fps))
        f_furn = int(round(smelting_cfg.bar_to_seconds(40) * fps))
        f_bd1 = int(round(smelting_cfg.bar_to_seconds(48) * fps))
        f_bd2 = int(round(smelting_cfg.bar_to_seconds(100) * fps))
        f_out = int(round(smelting_cfg.bar_to_seconds(151) * fps))

        s_wide = r.render_frame(f_wide)
        assert s_wide.get_size() == (320, 240)
        assert r.last_camera_beat == "wide_hall"
        assert r.last_in_breakdown is False
        assert len(r.last_bot_poses) == 2
        # Upper crane/hoist hardware reflections stay dark cobalt/slate (never orange furnace bounce)
        hr, hg, hb = r.last_hoist_upper_rim
        assert hb > hg > hr and hr <= 60
        # Verify bottom HUD readout is removed (no bright HUD text along bottom-left strip)
        arr_wide = pygame.surfarray.array3d(s_wide).copy()
        bottom_left = arr_wide[:180, -24:, :]
        assert int(bottom_left.max()) < 40
        assert float(np.std(arr_wide)) > 12.0
        assert float(np.mean(arr_wide)) < 72.0
        heat_drive = r.last_furnace_heat
        sparks_drive = r.last_active_sparks
        pose_a = r.last_bot_poses[0]

        r.render_frame(f_hoist)
        assert r.last_camera_beat == "chain_hoist"
        assert r.last_hoist_state is not None
        hr2, hg2, hb2 = r.last_hoist_upper_rim
        assert hb2 > hg2 > hr2 and hr2 <= 60

        r.render_frame(f_bot)
        assert r.last_camera_beat == "bot_task"
        pose_b = r.last_bot_poses[0]
        assert pose_a.tread_phase != pose_b.tread_phase

        # At exact downbeat on Bar 18 (forge stage), forging hammer contacts glowing workpiece cleanly
        r.render_frame(int(round(smelting_cfg.bar_to_seconds(18) * fps)))
        assert r.last_smith_stage == "forge"
        assert r.last_bot_poses[0].contact_dist_px < 10.0
        assert r.last_smoke_count >= 18

        # Dedicated Bar 105-112 guitar-solo treatment: closer framing, heat arcs, zero HUD
        f_solo = int(round(smelting_cfg.bar_to_seconds(108) * fps))
        s_solo = r.render_frame(f_solo)
        assert r.last_camera_beat == "guitar_solo"
        assert r.last_solo_alpha > 0.90
        assert not hasattr(r, "font_hud")

        r.render_frame(f_anvil)
        assert r.last_camera_beat == "workpiece_anvil"

        s_furn = r.render_frame(f_furn)
        assert r.last_camera_beat == "furnace_closeup"
        assert not np.array_equal(arr_wide, pygame.surfarray.array3d(s_furn))

        # Breakdown I (45-60), Breakdown II (97-116) & Late Outro (149-155) visibly dim furnace
        # Foreground pass-by carrier stays locked to cool cobalt/slate across the furnace pass
        for f_dim, exp_facing in ((f_bd1, 1), (f_bd2, -1), (f_out, 1)):
            s_dim = r.render_frame(f_dim)
            assert r.last_in_breakdown is True
            assert r.last_camera_beat == "passby"
            assert r.last_passby_telemetry.active is True
            assert r.last_passby_telemetry.facing == exp_facing
            assert r.last_passby_telemetry.furnace_rim_side == 0
            pr, pg_c, pb = r.last_passby_rim
            assert pb > pg_c > pr and pr <= 75
            billet_lead = (
                r.last_passby_telemetry.billet_xy[0] - r.last_passby_telemetry.center_x
            ) * float(exp_facing)
            assert billet_lead > 100.0
            assert r.last_furnace_heat < heat_drive * 0.50
            assert float(np.mean(pygame.surfarray.array3d(s_dim))) < float(np.mean(arr_wide)) * 0.70
            assert r.last_active_sparks < sparks_drive
    finally:
        pygame.quit()


def test_c7_grand_piano_and_french_horn_dsp():
    sr = config.SAMPLE_RATE
    f_d4 = config.note_to_freq("D4")

    # 1) Yamaha C7 concert grand piano: deterministic stereo (N, 2), velocity brightness, unison detune
    p_loud_a = synth.synth_c7_grand_piano(f_d4, 0.85, velocity=1.0, brightness=1.1, seed=42)
    p_loud_b = synth.synth_c7_grand_piano(f_d4, 0.85, velocity=1.0, brightness=1.1, seed=42)
    p_soft = synth.synth_c7_grand_piano(f_d4, 0.85, velocity=0.35, brightness=0.75, seed=42)
    assert np.array_equal(p_loud_a, p_loud_b)
    assert p_loud_a.dtype == np.float32 and p_loud_a.ndim == 2 and p_loud_a.shape[1] == 2
    assert np.isfinite(p_loud_a).all() and float(np.max(np.abs(p_loud_a))) > 0.15
    # Dual-string stereo unison detune creates real L/R difference
    assert float(np.max(np.abs(p_loud_a[:, 0] - p_loud_a[:, 1]))) > 0.01

    # Higher velocity + brightness produces stronger upper harmonic centroid
    def _centroid(sig: np.ndarray) -> float:
        m = sig.mean(axis=1) if sig.ndim == 2 else sig
        sp = np.abs(np.fft.rfft(m))
        fr = np.fft.rfftfreq(m.size, d=1.0 / float(sr))
        return float(np.sum(fr * sp) / max(1e-8, float(np.sum(sp))))

    assert _centroid(p_loud_a) > _centroid(p_soft) * 1.15

    # 2) French horn: open warm swell vs stopped nasal metallic stab
    h_open_a = synth.synth_french_horn(f_d4, 1.1, velocity=0.85, stopped=False, seed=7)
    h_open_b = synth.synth_french_horn(f_d4, 1.1, velocity=0.85, stopped=False, seed=7)
    h_stop = synth.synth_french_horn(f_d4, 0.45, velocity=0.90, stopped=True, seed=7)
    assert np.array_equal(h_open_a, h_open_b)
    for arr in (h_open_a, h_stop):
        assert arr.dtype == np.float32 and arr.ndim == 1
        assert np.isfinite(arr).all() and float(np.max(np.abs(arr))) > 0.15

    # Stopped horn is significantly brighter/nasal (1.2-2.2 kHz formant) than open horn
    assert _centroid(h_stop) > _centroid(h_open_a) * 1.35

    # Stopped horn rolls off low end below 250 Hz relative to 1.2-2.2 kHz formant band
    sp_st = np.abs(np.fft.rfft(h_stop)) ** 2
    fr_st = np.fft.rfftfreq(h_stop.size, d=1.0 / float(sr))
    low_e = float(np.mean(sp_st[fr_st < 220.0]))
    nasal_e = float(np.mean(sp_st[(fr_st >= 1200.0) & (fr_st <= 2200.0)]))
    assert nasal_e > low_e * 3.0


def test_serra_breaker_timing_arrangement_and_visualizer():
    # Exact 136 BPM integer timing & 78-bar (137.64s / 02:18) duration
    assert serra_cfg.BPM == 136
    assert serra_cfg.SAMPLES_PER_BEAT == 19455
    assert serra_cfg.SAMPLES_PER_BAR == 77820
    assert serra_cfg.TOTAL_BARS == 78
    assert serra_cfg.TOTAL_SAMPLES == 77820 * 78
    assert 120.0 <= serra_cfg.TOTAL_DURATION_SECONDS <= 150.0
    assert math.isclose(serra_cfg.TOTAL_DURATION_SECONDS, 137.640816, abs_tol=1e-4)
    assert serra_cfg.step_to_sample(4) == serra_cfg.SAMPLES_PER_BEAT
    assert serra_cfg.bar_to_sample(40) == 40 * serra_cfg.SAMPLES_PER_BAR

    # Registry, CLI & distinct layer colors in player.TRACK_COLORS
    assert get_track("serra_breaker").name == "serra_breaker"
    assert cli_main.VISUALIZER_MODULES["serra_breaker"] == "visualizer_serra_breaker"
    serra_colors = [player.TRACK_COLORS[name] for name in serra_cfg.TRACK_NAMES]
    assert len(serra_colors) == 8
    assert len(set(serra_colors)) == 8

    # Arrangement map integrity
    amap = serra_song.build_arrangement_map()
    assert amap["track_name"] == "serra_breaker"
    assert amap["audio_file"] == "master.ogg"
    assert amap["total_bars"] == 78
    assert amap["duration_formatted"] == "02:17"
    assert len(amap["bars"]) == 78
    assert len(amap["sections"]) == 7
    assert amap["tracks"] == list(serra_cfg.TRACK_NAMES)

    # Verify early-hint -> Verse A -> Breakdown -> Full Reveal -> Peak -> Outro declarations
    assert len(serra_patterns.MAIN_MELODY_HINT) >= 4
    assert len(serra_patterns.MAIN_MELODY_FULL) >= 16
    assert len(serra_patterns.INTRO_HAT_32ND_STEPS) == 3  # Sparse 2-3 light taps per bar
    assert len(serra_patterns.STOPPED_HORN_PEAK_STABS) >= 10
    assert serra_patterns.BASS_ROOTS_PEAK != serra_cfg.BASS_ROOTS_MAIN
    # Verify live-looper automations, Intro harmonic glue & Peak Variation consonant D-minor horn
    assert len(amap.get("knob_automations", [])) == 2
    assert amap["bars"][0]["tracks"]["sub_bass"]["clip"] == "intro_warm_drone"
    assert amap["bars"][0]["tracks"]["horn_open"]["clip"] == "intro_warm_breath"
    assert amap["bars"][0]["tracks"]["vocal_chops"]["active"]
    assert amap["bars"][65]["tracks"]["horn_open"]["clip"] == "peak_low_downbeats"
    assert amap["bars"][65]["tracks"]["horn_stopped"]["active"]

    # Verify Intro vocal chop ducking (-4 to -6 dB dip on distant horn_stopped blasts)
    b8 = serra_cfg.bar_to_sample(8)
    duck_env = serra_patterns.build_intro_vocal_duck_envelope(b8, duck_db=-5.0)
    assert float(duck_env[serra_cfg.bar_to_sample(0) + serra_cfg.step_to_sample(2)]) > 0.99
    hit_sample = serra_cfg.bar_to_sample(1) + serra_cfg.step_to_sample(11)
    assert 0.50 <= float(duck_env[hit_sample]) <= 0.63

    # Verify Final Variation Outro (Bars 72-78) distinct interplay & 4-bar shouldered fade (74-78)
    for stem_k in ("drums", "sub_bass", "neuro_bass", "c7_piano", "horn_open", "horn_stopped"):
        assert amap["bars"][74]["tracks"][stem_k]["active"]
    outro_c7_steps = {(b, s) for b, s, _, _, _ in serra_patterns.OUTRO_C7_VARIATION}
    outro_ho_steps = {(b, s) for b, s, _, _, _ in serra_patterns.OUTRO_HORN_OPEN_PHRASES}
    outro_hs_steps = {(b, s) for b, s, _, _, _ in serra_patterns.STOPPED_HORN_OUTRO_STABS}
    assert outro_c7_steps.isdisjoint(outro_ho_steps)
    assert outro_c7_steps.isdisjoint(outro_hs_steps)
    assert outro_ho_steps.isdisjoint(outro_hs_steps)

    fade_env = serra_song.build_shouldered_fade_curve()
    assert float(fade_env[serra_cfg.bar_to_sample(73)]) == 1.0
    g74 = float(fade_env[serra_cfg.bar_to_sample(74)])
    g76 = float(fade_env[serra_cfg.bar_to_sample(76)])
    g_end = float(fade_env[-1])
    assert abs(g74 - 1.0) < 1e-4
    assert 0.68 <= g76 <= 0.76
    assert g_end == 0.0
    assert (g76 - g_end) > (g74 - g76) * 2.0

    # Audit every Peak Variation horn_stopped stab: strictly D-minor chord tone & answers C7 rests
    c7_steps_by_bar = {b: set() for b in range(4)}
    for m_bar, m_step, _, _, _ in serra_patterns.MAIN_MELODY_FULL:
        c7_steps_by_bar[m_bar].add(m_step)
    peak_chord_pcs = {
        0: {2, 5, 9, 0},    # Dm7: D, F, A, C
        1: {5, 9, 0, 2},    # Fmaj7/Dm7: F, A, C, D
        2: {7, 10, 2, 5},   # Gm7: G, Bb, D, F
        3: {9, 0, 4, 7, 2}, # Am7/Dm: A, C, E, G, D
    }
    for h_bar, h_step, h_note, _, _ in serra_patterns.STOPPED_HORN_PEAK_STABS:
        pc = config.note_to_midi(h_note) % 12
        assert pc in peak_chord_pcs[h_bar], f"Clash: {h_note} on Peak bar {h_bar}"
        assert h_step not in c7_steps_by_bar[h_bar], f"Stomps C7 step {h_step} on bar {h_bar}"
        bass_pc = config.note_to_midi(serra_patterns.BASS_ROOTS_PEAK[h_bar]) % 12
        interval = (pc - bass_pc) % 12
        assert interval not in (1, 6, 11), f"Dissonant interval {interval} against bass on bar {h_bar}"
    assert serra_vis._waterfall_half_width(1.0) > serra_vis._waterfall_half_width(0.0) * 1.25
    # Verify Tetris-style corner removal on basin cove & photosensitive-safe envelope smoothing
    assert serra_vis._in_basin_cove(0, 0, 14, 21) is False
    assert serra_vis._in_basin_cove(13, 0, 14, 21) is False
    assert serra_vis._in_basin_cove(7, 10, 14, 21) is True
    spike = np.zeros(30, dtype=np.float32)
    spike[10] = 1.0
    sm = serra_vis._smooth_envelope(spike, alpha=0.05)
    assert float(np.max(sm)) < 0.12

    # Verify flattened waterfall crest shelf retains a slight soft dip (not a steep U-shape)
    dy_c0, dz_c0 = serra_vis._waterfall_crest_bend(0.0, 0.0)
    dy_c1, dz_c1 = serra_vis._waterfall_crest_bend(1.0, 0.0)
    dy_e0, dz_e0 = serra_vis._waterfall_crest_bend(0.0, 1.0)
    assert dy_c0 > dy_e0 > 0.0 and dz_c0 > dz_e0 > 0.0
    assert abs(dy_c1) < 1e-5 and abs(dz_c1) < 1e-5
    y_center_apex = serra_vis._waterfall_crest_y(0.0) + dy_c0
    y_side_left = serra_vis._waterfall_crest_y(-0.68) + serra_vis._waterfall_crest_bend(0.0, -0.68)[0]
    y_side_right = serra_vis._waterfall_crest_y(0.68) + serra_vis._waterfall_crest_bend(0.0, 0.68)[0]
    crest_dip = min(y_side_left, y_side_right) - y_center_apex
    assert 0.08 <= crest_dip <= 0.30

    # Verify Breakdown pullback, Bar 40 hard cut to far-back low establishing shot,
    # clean framing of top crest + splash basin, and smooth upward crane (Bars 40-64)
    cam_bd_mid, _, _ = serra_vis.camera_pose_for_bar(36.0)
    cam_bd_end, _, _ = serra_vis.camera_pose_for_bar(39.99)
    cam_drop, tgt_drop, _ = serra_vis.camera_pose_for_bar(40.0)
    assert float(cam_bd_mid[2]) <= 11.5 and float(cam_bd_end[2]) <= 11.5
    assert float(cam_drop[2]) <= float(cam_bd_end[2]) - 14.0  # Hard cut far back
    assert 2.8 <= float(cam_drop[1]) <= 4.5  # Low-ish establishing angle clear of water/rocks
    cam_48, _, _ = serra_vis.camera_pose_for_bar(48.0)
    cam_56, _, _ = serra_vis.camera_pose_for_bar(56.0)
    cam_64, _, _ = serra_vis.camera_pose_for_bar(64.0)
    assert float(cam_drop[1]) < float(cam_48[1]) < float(cam_56[1]) < float(cam_64[1])

    # Check both top crest and bottom splash basin project cleanly inside the Bar 40 drop frame
    r_d, u_d, f_d = serra_vis._look_at_basis(cam_drop, tgt_drop)
    fov_s = float(serra_vis.NATIVE_W) * 0.72
    for pt_check in (
        np.array([0.0, 14.8, 22.4], dtype=np.float32),  # Top crest
        np.array([0.0, 0.0, 20.2], dtype=np.float32),   # Bottom splash basin
    ):
        rel_p = pt_check - cam_drop
        cz_p = float(np.dot(rel_p, f_d))
        sy_p = serra_vis.NATIVE_H * 0.5 - (float(np.dot(rel_p, u_d)) / cz_p) * fov_s
        assert 20.0 <= sy_p <= serra_vis.NATIVE_H - 20.0

    # Verify music-reactive water particle flash envelope, color morph & dynamic cube count
    zeros_30 = np.zeros(30, dtype=np.float32)
    beats_30 = np.linspace(0.0, 2.0, 30, dtype=np.float32)
    quiet_env = serra_vis.compute_particle_flash_envelope(
        zeros_30, zeros_30, zeros_30, beats_30, fps=30
    )
    assert float(np.max(quiet_env)) < 1e-5
    hit_env = serra_vis.compute_particle_flash_envelope(
        spike, zeros_30, spike, beats_30, fps=30
    )
    assert float(hit_env[10]) >= 0.90
    assert float(hit_env[10]) > float(hit_env[13]) > float(hit_env[18]) > 0.0

    col_quiet = serra_vis.particle_flash_color(0.0, variant=0.0)
    col_flash_wc = serra_vis.particle_flash_color(1.0, variant=0.0)
    col_flash_lb = serra_vis.particle_flash_color(1.0, variant=1.0)
    assert col_quiet[0] < 40 and col_quiet[2] < 120
    assert col_flash_wc[0] >= 235 and col_flash_wc[1] >= 250 and col_flash_wc[2] == 255
    assert col_flash_lb[1] >= 220 and col_flash_lb[2] == 255

    n_quiet = serra_vis.target_splash_cube_count(0.0, 0.0, 0.0, 0.0)
    n_peak = serra_vis.target_splash_cube_count(0.95, 0.90, 0.95, 1.0)
    assert n_peak > n_quiet * 4

    # Verify zero water/rain/mist noise in fx_risers during Intro (0-8) and Outro (72-78)
    bank = serra_patterns.build_drum_bank()
    fx_buf = serra_patterns.render_fx_risers_timeline(bank)
    assert float(np.max(np.abs(fx_buf[: serra_cfg.bar_to_sample(8)]))) < 1e-6
    assert float(np.max(np.abs(fx_buf[serra_cfg.bar_to_sample(72) :]))) < 1e-6

    # Headless 3D visualizer mesh, multi-tiered mountain ridges, zero-shake spline camera & near-clip
    mesh = serra_vis.build_gorge_scene()
    assert mesh.verts.ndim == 2 and mesh.verts.shape[1] == 3
    assert mesh.faces.shape[0] > 800
    assert mesh.water_v_idx.size > 0 and mesh.fall_v_idx.size > 0
    assert np.any(mesh.kind == 4) and np.any(mesh.kind == 5)

    for bar_probe in (2.0, 12.0, 24.0, 36.0, 52.0, 68.0, 75.0):
        cam_a, tgt_a, lbl = serra_vis.camera_pose_for_bar(bar_probe, 0.0, 0.0)
        cam_b, tgt_b, _ = serra_vis.camera_pose_for_bar(bar_probe, 0.5, 1.0)
        assert cam_a.shape == (3,) and tgt_a.shape == (3,) and bool(lbl)
        assert np.allclose(cam_a, cam_b) and np.allclose(tgt_a, tgt_b)

    clipped = serra_vis._clip_tri_near(
        np.array([0.0, 0.0, 2.0], dtype=np.float32),
        np.array([1.0, 0.0, -0.5], dtype=np.float32),
        np.array([-1.0, 0.0, -0.5], dtype=np.float32),
    )
    assert len(clipped) == 1
    assert all(float(v[2]) >= serra_vis.Z_NEAR - 1e-5 for v in clipped[0])

    import os as _os  # pylint: disable=import-outside-toplevel
    _os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    _os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
    import pygame  # pylint: disable=import-outside-toplevel

    sr_fast = 1000
    dummy = np.zeros(int(round(serra_cfg.TOTAL_DURATION_SECONDS * sr_fast)), dtype=np.float32)
    adata = serra_vis.extract_serra_audio_data(dummy, sr_fast, amap, fps=30)
    assert np.allclose(adata.beat_2x, adata.beat_1x * 2.0)

    pygame.init()
    try:
        rend = serra_vis.SerraBreakerRenderer(pygame, adata, width=240, height=180)
        s0 = rend.render_frame(10)
        s_drop = rend.render_frame(int(serra_cfg.bar_to_seconds(45) * 30))
        assert s0.get_size() == (240, 180)
        assert s_drop.get_size() == (240, 180)
    finally:
        pygame.quit()


def test_hornstrandir_drift_timing_patterns_and_visualizer():
    # Exact 140 BPM integer timing & 120-bar (205.71s / 03:26) duration
    assert horn_cfg.TRACK_NAME == "hornstrandir_drift"
    assert horn_cfg.BPM == 140
    assert horn_cfg.TOTAL_BARS == 120
    assert horn_cfg.SAMPLES_PER_BEAT == 18900
    assert horn_cfg.SAMPLES_PER_BAR == 75600
    assert horn_cfg.TOTAL_SAMPLES == 9_072_000
    assert math.isclose(horn_cfg.TOTAL_DURATION_SECONDS, 205.7142857, abs_tol=1e-4)
    assert horn_cfg.bar_to_sample(0) == 0
    assert horn_cfg.bar_to_sample(16) == 16 * 75600
    assert horn_cfg.bar_to_sample(120) == 9_072_000
    assert horn_cfg.step_to_sample(8, 16) == 37800

    # Registry, CLI & distinct layer colors in player.TRACK_COLORS
    assert get_track("hornstrandir_drift").name == "hornstrandir_drift"
    assert cli_main.VISUALIZER_MODULES["hornstrandir_drift"] == "visualizer_hornstrandir_drift"
    colors = [player.TRACK_COLORS[name] for name in horn_cfg.TRACK_NAMES]
    assert len(set(colors)) == 6

    # Arrangement map: 8 sections, 120 bars, audio_file == master.ogg
    amap = horn_song.build_arrangement_map()
    assert amap["track_name"] == "hornstrandir_drift"
    assert amap["audio_file"] == "master.ogg"
    assert amap["total_bars"] == 120
    assert amap["total_samples"] == 9_072_000
    assert amap["duration_formatted"] == "03:25"
    assert len(amap["sections"]) == 8
    assert len(amap["bars"]) == 120
    assert amap["tracks"] == list(horn_cfg.TRACK_NAMES)

    # Verify deterministic drum one-shots, snow foley & FM pluck replacement (no kalimba)
    for voice in (
        horn_patterns.synth_fb_kick(),
        horn_patterns.synth_fb_snare_clap(),
        horn_patterns.synth_fb_rim(),
        horn_patterns.synth_fb_hat(),
        horn_patterns.synth_fb_tom_foley(),
        horn_patterns.synth_snow_foley_click("crunch"),
        horn_patterns.synth_snow_foley_click("pebble"),
        horn_patterns.synth_fb_fm_pluck(horn_cfg.freq_of("Eb5")),
        horn_patterns.synth_warm_fb_lead(horn_cfg.freq_of("G5"), duration=0.45),
    ):
        assert voice.dtype == np.float32
        assert np.isfinite(voice).all()
        assert float(np.max(np.abs(voice))) > 0.05

    # Intro enriched right from bar 1 (sub_bass & plucks active) and bar 5 (lead active);
    # plucks rest cleanly in Breakdown (bars 57-72) & late Outro (bars 111-120)
    assert amap["bars"][0]["tracks"]["sub_bass"]["active"] is True
    assert amap["bars"][0]["tracks"]["plucks"]["active"] is True
    assert amap["bars"][4]["tracks"]["lead"]["active"] is True
    assert amap["bars"][60]["tracks"]["plucks"]["active"] is False
    assert amap["bars"][114]["tracks"]["plucks"]["active"] is False

    plucks_buf = horn_patterns.render_plucks_layer(horn_cfg.TOTAL_SAMPLES)
    assert float(np.max(np.abs(plucks_buf[horn_cfg.bar_to_sample(57) : horn_cfg.bar_to_sample(72)]))) == 0.0
    assert float(np.max(np.abs(plucks_buf[horn_cfg.bar_to_sample(111) :]))) == 0.0

    drums, kick_trig, _ = horn_patterns.render_drums_layer(horn_cfg.TOTAL_SAMPLES)
    assert drums.shape == (horn_cfg.TOTAL_SAMPLES, 2)
    assert float(np.max(np.abs(drums[: horn_cfg.bar_to_sample(16)]))) == 0.0
    assert float(np.max(np.abs(kick_trig[horn_cfg.bar_to_sample(38) : horn_cfg.bar_to_sample(40)]))) == 0.0
    assert float(np.max(np.abs(drums[horn_cfg.bar_to_sample(57) : horn_cfg.bar_to_sample(71)]))) < 1e-4
    assert float(np.max(np.abs(drums[horn_cfg.bar_to_sample(105) :]))) < 1e-4

    # Verify 3D visualizer: 3 isolated zones, 8 scenes, rock stepping, den ducking & clearance
    seen_scenes = {horn_vis.scene_for_bar(float(b)) for b in range(120)}
    assert len(seen_scenes) == 8
    seen_zones = {horn_vis.zone_for_bar(float(b)) for b in range(120)}
    assert seen_zones == {horn_vis.ZONE_SHORELINE, horn_vis.ZONE_TUNDRA, horn_vis.ZONE_DEN}
    # Den zone strictly restricted to Breakdown (56-72) & Build (72-80); never on coast or tundra
    for b in range(120):
        z = horn_vis.zone_for_bar(float(b))
        if 56 <= b < 80:
            assert z == horn_vis.ZONE_DEN
        else:
            assert z != horn_vis.ZONE_DEN

    # Rock stepping elevates surface_height above base terrain_height on shoreline boulders
    bx, bz = horn_vis.ZONE_BOULDERS[horn_vis.ZONE_SHORELINE][0][:2]
    assert (
        horn_vis.surface_height(horn_vis.ZONE_SHORELINE, bx, bz)
        > horn_vis.terrain_height(horn_vis.ZONE_SHORELINE, bx, bz) + 0.12
    )

    # Tundra snow-dive zones are guaranteed rock-free (>= 3.0-unit clearance)
    for tx, tz, *_ in horn_vis.ZONE_BOULDERS[horn_vis.ZONE_TUNDRA]:
        assert horn_vis.is_clear_of_snow_dives(tx, tz)

    # Upgraded anatomical Arctic fox mesh has high-detail polygon count (>= 400 tris)
    probe_pose, _, _, _ = horn_vis.compute_fox_and_camera(4.0, 6.8, 16.0, 32.0, 0.1)
    assert horn_vis.build_arctic_fox_mesh(probe_pose).finalize()[1].shape[0] >= 400

    # Den ducking triggers cleanly in Zone C during entry (bar ~58.8) & uncurl/exit (~73.8)
    duck_enter, _, _, _ = horn_vis.compute_fox_and_camera(58.8, 100.8, 235.2, 470.4, 0.2)
    duck_exit, _, _, _ = horn_vis.compute_fox_and_camera(73.8, 126.5, 295.2, 590.4, 0.2)
    assert duck_enter.zone == horn_vis.ZONE_DEN and duck_enter.duck_amt > 0.50
    assert duck_exit.zone == horn_vis.ZONE_DEN and duck_exit.duck_amt > 0.50
    # Active tangential pivot stepping & yaw_rate-driven C-curve during turn (no rigid spin)
    turn_pose, _, _, _ = horn_vis.compute_fox_and_camera(59.7, 102.3, 238.8, 477.6, 0.2)
    assert turn_pose.gait_mode == "walk" and turn_pose.yaw_rate > 0.80
    assert turn_pose.spine_curve >= 0.45
    piv_st, _ = horn_vis.compute_foot_target(
        horn_vis.ZONE_DEN, turn_pose.pos, 0.0, (0.105, 0.24), 0.10,
        speed_mps=0.0, stride_hz=1.65, yaw_rate=1.30,
    )
    piv_sw, is_st_piv = horn_vis.compute_foot_target(
        horn_vis.ZONE_DEN, turn_pose.pos, 0.0, (0.105, 0.24), 0.80,
        speed_mps=0.0, stride_hz=1.65, yaw_rate=1.30,
    )
    assert is_st_piv is False and 0.03 <= float(piv_sw[1] - piv_st[1]) <= 0.075
    # Smooth wake head lift while curled (bar 72.5) and continuous uncurl (bar 73.6)
    wake_pose, _, _, _ = horn_vis.compute_fox_and_camera(72.5, 124.3, 290.0, 580.0, 0.1)
    uncurl_pose, _, _, _ = horn_vis.compute_fox_and_camera(73.6, 126.2, 294.4, 588.8, 0.1)
    assert wake_pose.curl_amt == 1.0 and wake_pose.wake_head_lift > 0.30
    assert 0.10 < uncurl_pose.curl_amt < 0.90 and uncurl_pose.wake_head_lift == 1.0
    # Continuous fox mesh across curl_amt (zero hard snap/teleport around 0.35-0.40)
    p_a = horn_vis.compute_fox_and_camera(61.2, 104.9, 244.8, 489.6, 0.1)[0]
    p_b = horn_vis.compute_fox_and_camera(61.25, 105.0, 245.0, 490.0, 0.1)[0]
    va = horn_vis.build_arctic_fox_mesh(p_a).finalize()[0]
    vb = horn_vis.build_arctic_fox_mesh(p_b).finalize()[0]
    assert va.shape == vb.shape and float(np.max(np.abs(va - vb))) < 0.08
    # Rests curled up for remainder of Breakdown (e.g. bar 64)
    rest_pose, _, _, _ = horn_vis.compute_fox_and_camera(64.0, 109.7, 256.0, 512.0, 0.1)
    assert rest_pose.curl_amt == 1.0 and rest_pose.speed_mps == 0.0

    # Natural speeds (0.6-0.9 m/s patrol walk, 1.8-2.2 m/s light trot) & foot-locked stance pinning
    walk_pose, _, _, _ = horn_vis.compute_fox_and_camera(18.0, 31.0, 72.0, 144.0, 0.2)
    trot_pose, _, _, _ = horn_vis.compute_fox_and_camera(82.0, 140.0, 328.0, 656.0, 0.2)
    assert walk_pose.gait_mode == "walk" and 0.6 <= walk_pose.speed_mps <= 0.9
    assert trot_pose.gait_mode == "trot" and 1.8 <= trot_pose.speed_mps <= 2.2
    p0 = np.array([0.5, 0.0, 0.0], dtype=np.float32)
    p1 = np.array([0.5, 0.0, 0.20], dtype=np.float32)
    f0, st0 = horn_vis.compute_foot_target(
        horn_vis.ZONE_SHORELINE, p0, 0.0, (0.1, 0.24), 0.10, speed_mps=0.80, stride_hz=1.6
    )
    # Body moves +0.20 in +Z over 0.25s => leg_phase advances by 0.25 * 1.6 = 0.40 (still in stance)
    f1, st1 = horn_vis.compute_foot_target(
        horn_vis.ZONE_SHORELINE, p1, 0.0, (0.1, 0.24), 0.50, speed_mps=0.80, stride_hz=1.6
    )
    assert st0 is True and st1 is True
    assert abs(float(f1[2]) - float(f0[2])) < 1e-4  # Paw stays locked in world space during stance
    f_sw, st_sw = horn_vis.compute_foot_target(
        horn_vis.ZONE_SHORELINE, p1, 0.0, (0.1, 0.24), 0.80, speed_mps=0.80, stride_hz=1.6
    )
    assert st_sw is False and float(f_sw[1]) > float(f1[1]) + 0.10  # Lifted during swing phase

    # Strict camera clearance (cam_y >= surface_height(zone, x, z) + MIN_CAM_CLEARANCE) across 120 bars
    for b in range(0, 120, 2):
        pose_b, cam_p, _, _ = horn_vis.compute_fox_and_camera(
            float(b) + 0.3, b * 1.7, b * 4.0, b * 8.0, 0.5
        )
        ground_y = horn_vis.surface_height(pose_b.zone, float(cam_p[0]), float(cam_p[2]))
        assert float(cam_p[1]) >= ground_y + horn_vis.MIN_CAM_CLEARANCE - 1e-4

    import os as _os  # pylint: disable=import-outside-toplevel
    _os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    _os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
    import pygame  # pylint: disable=import-outside-toplevel

    sr_fast = 1000
    dummy = np.zeros(int(round(horn_cfg.TOTAL_DURATION_SECONDS * sr_fast)), dtype=np.float32)
    adata = horn_vis.extract_hornstrandir_audio_data(dummy, sr_fast, amap, fps=30)
    assert np.allclose(adata.beat_2x, adata.beat_1x * 2.0)

    pygame.init()
    try:
        rend = horn_vis.HornstrandirRenderer(pygame, adata, width=240, height=180)
        for bar_probe in (4, 24, 36, 40.6, 64, 76, 88, 118):
            f_idx = min(adata.total_frames - 1, int(horn_cfg.bar_to_seconds(int(bar_probe)) * 30))
            surf = rend.render_frame(f_idx)
            assert surf.get_size() == (240, 180)
            assert rend.last_tri_count > 100
    finally:
        pygame.quit()
