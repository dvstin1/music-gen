# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright 2026 Dustin Massop
"""Regression tests for the 5-Zone Studio Telemetry Deck in player.py."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import config  # pylint: disable=wrong-import-position
import player  # pylint: disable=wrong-import-position


def test_normalize_arrangement_map_all_rendered_tracks():
    """Every rendered arrangement_map.json under output/ normalizes cleanly without KeyErrors."""
    out_root = config.OUTPUT_ROOT
    maps = sorted(out_root.glob("*/arrangement_map.json"))
    assert maps, "Expected rendered arrangement_map.json files under output/"
    for path in maps:
        raw = json.loads(path.read_text(encoding="utf-8"))
        norm = player.normalize_arrangement_map(raw)
        assert norm["bars"], f"{path.parent.name} produced empty bars"
        assert norm["duration_formatted"]
        assert norm["tracks"]
        b0 = norm["bars"][0]
        assert "start_sample" in b0 and "end_sample" in b0
        assert "section" in b0
        assert isinstance(b0["tracks"], dict)
        for layer in norm["tracks"]:
            assert layer in b0["tracks"]
        events = player.extract_timeline_events(norm)
        for ev in events:
            assert ev.label and ev.label != "Automation" and ev.label != "FILL: fill"


def test_normalize_trackside_farewell_and_voronoi_prism_and_thunder_surge():
    """Verify exact schema fallbacks for trackside_farewell, voronoi_prism, and thunder_surge."""
    # 1. Missing bars + missing duration_formatted (trackside_farewell schema)
    raw_tf = {
        "title": "Trackside Farewell",
        "bpm": 108.0,
        "key": "F major / D dorian -> D blues",
        "sample_rate": 44100,
        "samples_per_beat": 24500,
        "samples_per_bar": 98000,
        "total_bars": 8,
        "total_samples": 8 * 98000,
        "duration_seconds": (8 * 98000) / 44100.0,
        "tracks": ["drums_groove", "rhodes_keys"],
        "sections": [
            {"name": "Intro", "start_bar": 1, "end_bar": 4, "start_sec": 0.0, "end_sec": 8.8889},
            {
                "name": "Outro",
                "start_bar": 5,
                "end_bar": 8,
                "start_sec": 8.8889,
                "end_sec": 17.7778,
            },
        ],
        "knob_automations": [{"start_bar": 1, "end_bar": 4, "label": "Sunrise Rhodes LPF"}],
        "turnarounds": [{"bar": 4, "label": "Rim Pickup"}],
    }
    norm_tf = player.normalize_arrangement_map(raw_tf)
    assert len(norm_tf["bars"]) == 8
    assert norm_tf["duration_formatted"] == "00:17"
    assert norm_tf["bars"][0]["start_sample"] == 0
    assert norm_tf["bars"][4]["section"] == "Outro"
    evs_tf = player.extract_timeline_events(norm_tf)
    assert any(ev.label == "Sunrise Rhodes LPF" for ev in evs_tf)
    assert any("Rim Pickup" in ev.label for ev in evs_tf)

    # 2. active_tracks list & missing start_sample (voronoi_prism schema)
    raw_vp = {
        "title": "Voronoi Prism",
        "bpm": 152,
        "key": "E dorian",
        "sample_rate": 44100,
        "samples_per_bar": 69628,
        "total_bars": 2,
        "total_samples": 139256,
        "duration_seconds": 3.1578,
        "tracks": ["drums", "bass", "lead"],
        "sections": [
            {"name": "Cell Seed", "start_bar": 1, "end_bar": 2, "start_sec": 0.0, "end_sec": 3.1578}
        ],
        "bars": [
            {
                "bar": 1,
                "start_sec": 0.0,
                "end_sec": 1.5789,
                "section": "Cell Seed",
                "active_tracks": ["drums"],
            },
            {
                "bar": 2,
                "start_sec": 1.5789,
                "end_sec": 3.1578,
                "section": "Cell Seed",
                "active_tracks": ["drums", "bass"],
            },
        ],
        "turnarounds": [{"bar": 2, "label": "cell_seed_reverse_suction"}],
    }
    norm_vp = player.normalize_arrangement_map(raw_vp)
    assert norm_vp["bars"][0]["start_sample"] == 0
    assert norm_vp["bars"][0]["tracks"]["drums"]["active"] is True
    assert norm_vp["bars"][0]["tracks"]["bass"]["active"] is False
    assert norm_vp["bars"][1]["tracks"]["bass"]["active"] is True
    assert norm_vp["root_note"] == "E" and norm_vp["scale"] == "dorian"

    # 3. thunder_surge cutouts using 'bar' instead of 'start_bar'
    raw_ts = {
        "title": "Thunder Surge",
        "bpm": 144,
        "sample_rate": 44100,
        "samples_per_bar": 73500,
        "total_bars": 32,
        "total_samples": 32 * 73500,
        "duration_seconds": (32 * 73500) / 44100.0,
        "tracks": ["drums_agro", "sub_bass"],
        "sections": [
            {"name": "Drop", "start_bar": 1, "end_bar": 32, "start_sec": 0.0, "end_sec": 53.333}
        ],
        "cutouts": [
            {"bar": 25, "end_bar": 32, "kind": "bass_dropout", "label": "Eye of the Squall"}
        ],
    }
    norm_ts = player.normalize_arrangement_map(raw_ts)
    evs_ts = player.extract_timeline_events(norm_ts)
    assert len(evs_ts) == 1
    assert evs_ts[0].start_bar == 25.0 and evs_ts[0].end_bar == 32.0
    assert "Eye of the Squall" in evs_ts[0].label


def test_multi_tempo_beat_phase_stays_locked():
    """Per-bar sample length drives beat/16th phase so 104–172 BPM acts never desync."""
    amap = {
        "beats_per_bar": 4,
        "samples_per_beat": 22810,  # Act I 116 BPM
        "unit_label": "BAR",
    }
    # Act VI at 172 BPM: bar length = 61532 samples (spb = 15383)
    bar_172 = {"start_sample": 100000, "end_sample": 161532, "bpm": 172.0}
    beat0, step0, frac0 = player.compute_beat_phase(amap, 100000, bar_172)
    assert beat0 == 0 and step0 == 0 and frac0 == 0.0
    # 85% through the 172 BPM bar MUST be Beat 3 (0-indexed: beat 3 = 4th beat!)
    beat3, step13, _ = player.compute_beat_phase(amap, 100000 + int(61532 * 0.85), bar_172)
    assert beat3 == 3 and step13 == 13

    # Act IV at 104 BPM: bar length = 101768 samples (spb = 25442)
    bar_104 = {"start_sample": 50000, "end_sample": 151768, "bpm": 104.0}
    beat3_slow, _, _ = player.compute_beat_phase(amap, 50000 + int(101768 * 0.90), bar_104)
    assert beat3_slow == 3  # Does NOT prematurely wrap back to beat 0!


def test_compute_bar_envelopes_shape_and_contrast():
    """compute_bar_envelopes downsamples 60 Hz stem envelopes cleanly per bar."""
    sr = config.SAMPLE_RATE
    # 2 bars of 1.0s each: bar 1 silent, bar 2 active in second half
    env = np.zeros(120, dtype=np.float32)
    env[90:120] = 0.8
    bars = [
        {"start_sample": 0, "end_sample": sr},
        {"start_sample": sr, "end_sample": 2 * sr},
    ]
    bar_envs = player.compute_bar_envelopes(
        {"lead": env}, bars, sample_rate=sr, rate_hz=60.0, points_per_bar=8
    )
    assert bar_envs["lead"].shape == (2, 8)
    assert float(np.max(bar_envs["lead"][0])) == 0.0
    assert float(np.mean(bar_envs["lead"][1, :4])) == 0.0
    assert float(np.mean(bar_envs["lead"][1, 4:])) >= 0.75


def test_five_zone_layout_drawer_toggle_and_ab_loop(monkeypatch):
    """Verify 5-zone DeckLayout bounds at 1024x640 & 1440x860, T drawer toggle, and A/B loop."""
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    monkeypatch.setenv("SDL_AUDIODRIVER", "dummy")
    import pygame  # pylint: disable=import-outside-toplevel

    for w, h in ((1024, 640), (1440, 860)):
        for drawer_open in (True, False):
            lay = player.compute_layout(w, h, drawer_open=drawer_open)
            assert lay.header.bottom < lay.middle.top
            if drawer_open:
                assert lay.macro_drawer.height > 0
                assert lay.middle.bottom < lay.macro_drawer.top
                assert lay.macro_drawer.bottom < lay.analyzer_strip.top
            else:
                assert lay.macro_drawer.height == 0
                assert lay.middle.bottom < lay.analyzer_strip.top
            assert lay.analyzer_strip.bottom < lay.footer_band.top
            assert lay.footer_band.bottom <= lay.window.bottom
            assert lay.tempo_lane.bottom < lay.harmony_lane.top
            assert lay.harmony_lane.bottom < lay.event_lane.top
            assert lay.event_lane.bottom <= lay.roll_lanes.top
            assert lay.matrix_lanes.y == lay.roll_lanes.y
            assert lay.matrix_lanes.height == lay.roll_lanes.height

    # Headless render smoke test on tricky tracks
    rendered = set(player.list_rendered_tracks())
    for trk in ("meridian_odyssey", "smelting_atrium", "trackside_farewell", "voronoi_prism"):
        if trk not in rendered:
            continue
        app = player.StudioDeckApp(pygame, trk)
        try:
            app.render_frame()
            assert app.drawer_open is True
            # Trigger T drawer toggle, -/= zoom, and A/B loop via KEYDOWN events
            app._handle_event(  # pylint: disable=protected-access
                pygame.event.Event(pygame.KEYDOWN, {"key": pygame.K_t, "mod": 0})  # pylint: disable=no-member
            )
            assert app.drawer_open is False and app.layout.macro_drawer.height == 0
            app.render_frame()
            app._handle_event(  # pylint: disable=protected-access
                pygame.event.Event(pygame.KEYDOWN, {"key": pygame.K_EQUALS, "mod": 0})  # pylint: disable=no-member
            )
            assert app.roll_half_window == 8.0
            app._handle_event(  # pylint: disable=protected-access
                pygame.event.Event(pygame.KEYDOWN, {"key": pygame.K_MINUS, "mod": 0})  # pylint: disable=no-member
            )
            app._handle_event(  # pylint: disable=protected-access
                pygame.event.Event(pygame.KEYDOWN, {"key": pygame.K_MINUS, "mod": 0})  # pylint: disable=no-member
            )
            assert app.roll_half_window == 32.0
            app.deck.seek_bar(2)
            app._handle_event(  # pylint: disable=protected-access
                pygame.event.Event(pygame.KEYDOWN, {"key": pygame.K_a, "mod": 0})  # pylint: disable=no-member
            )
            app.deck.seek_bar(6)
            app._handle_event(  # pylint: disable=protected-access
                pygame.event.Event(pygame.KEYDOWN, {"key": pygame.K_b, "mod": 0})  # pylint: disable=no-member
            )
            assert app.deck.loop_enabled and app.deck.loop_end > app.deck.loop_start
            app.render_frame()
        finally:
            pygame.quit()  # pylint: disable=no-member
