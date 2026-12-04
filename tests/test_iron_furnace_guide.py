# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright 2026 Dustin Massop
"""Unit tests for the Iron Furnace headphone vocal recording guide renderer."""

from __future__ import annotations

import math
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# pylint: disable=wrong-import-position
from audio_io import load_audio_stereo_int16  # noqa: E402
from tools import render_iron_furnace_guide as guide_mod  # noqa: E402
from tracks.iron_furnace import config as iron_cfg  # noqa: E402
# pylint: enable=wrong-import-position


def _slice_bars(buf: np.ndarray, start_bar_1based: int, end_bar_1based: int) -> np.ndarray:
    """Slice 1-based inclusive bar range from a full-length Iron Furnace buffer."""
    return buf[
        iron_cfg.bar_to_sample(start_bar_1based - 1) : iron_cfg.bar_to_sample(end_bar_1based)
    ]


def test_guide_melody_structure_levels_and_silence() -> None:
    """Verify dead-center -6 dBFS vocal guide phrasing, rests, and silent sections."""
    guide = guide_mod.build_guide_melody_track()
    assert guide.shape == (iron_cfg.TOTAL_SAMPLES, 2)
    assert guide.dtype == np.float32
    assert np.array_equal(guide[:, 0], guide[:, 1]), "Guide melody must be panned dead-center"

    peak_dbfs = 20.0 * math.log10(float(np.max(np.abs(guide))))
    assert abs(peak_dbfs - (-6.0)) < 0.05

    # Completely silent spans: Intro, Verse 2-bar rest, Bar 48, Solo, Bar 128, Outro
    for start_bar, end_bar in (
        (1, 16),
        (31, 32),
        (48, 48),
        (73, 96),
        (128, 128),
        (145, 152),
    ):
        seg = _slice_bars(guide, start_bar, end_bar)
        assert float(np.max(np.abs(seg))) == 0.0, f"Expected silence in Bars {start_bar}-{end_bar}"

    # Active vocal spans
    for start_bar, end_bar in (
        (17, 30),
        (33, 47),
        (49, 60),
        (61, 72),
        (97, 112),
        (113, 127),
        (129, 144),
    ):
        seg = _slice_bars(guide, start_bar, end_bar)
        assert (
            float(np.max(np.abs(seg))) > 0.35
        ), f"Expected active guide in Bars {start_bar}-{end_bar}"

    # Breakdown Part II (Bars 113-127) must leave substantial chug gaps (< 50% active duty cycle)
    bd2 = _slice_bars(guide, 113, 127)[:, 0]
    active_ratio = float(np.mean(np.abs(bd2) > 1e-4))
    assert 0.20 < active_ratio < 0.50

    # Chorus 1 halves (Bars 49-60 and 61-72) match identically
    c1a = _slice_bars(guide, 49, 60)
    c1b = _slice_bars(guide, 61, 72)
    assert np.allclose(c1a, c1b, atol=1e-6)


def test_guide_melody_pitches_within_c3_to_f3() -> None:
    """All vocal guide notes stay in the comfortable baritone/tenor C3-F3 range."""
    allowed_verse = {"C3", "D3", "Eb3"}
    allowed_chorus = {"C3", "Eb3", "F3"}
    allowed_all = {"C3", "D3", "Eb3", "F3"}

    for phrase in (guide_mod.VERSE_LINE_3BAR, guide_mod.VERSE_LINE_2BAR_CLOSE):
        notes = {n for _, n, _, _ in phrase}
        assert notes == allowed_verse

    for phrase in (guide_mod.CHORUS_PHRASE_4BAR, guide_mod.CHORUS_PHRASE_4BAR_CLOSE):
        notes = {n for _, n, _, _ in phrase}
        assert notes == allowed_chorus

    for phrase in (guide_mod.BREAKDOWN_SLOW_4BAR, guide_mod.BREAKDOWN_CALLOUT_4BAR):
        notes = {n for _, n, _, _ in phrase}
        assert notes.issubset(allowed_all)


def test_count_in_clicks_exact_bars_and_beats() -> None:
    """4 crisp clicks occur on Beats 1-4 of Bars 16, 48, 96, and 128 and nowhere else."""
    clicks = guide_mod.build_count_in_clicks_track()
    assert clicks.shape == (iron_cfg.TOTAL_SAMPLES, 2)
    assert np.array_equal(clicks[:, 0], clicks[:, 1])

    count_in_set = set(guide_mod.COUNT_IN_BARS)
    assert count_in_set == {16, 48, 96, 128}

    for bar_num in range(1, iron_cfg.TOTAL_BARS + 1):
        bar_seg = _slice_bars(clicks, bar_num, bar_num)[:, 0]
        if bar_num in count_in_set:
            beat_peaks = [
                float(
                    np.max(
                        np.abs(
                            bar_seg[
                                b * iron_cfg.SAMPLES_PER_BEAT : b * iron_cfg.SAMPLES_PER_BEAT
                                + 2000
                            ]
                        )
                    )
                )
                for b in range(4)
            ]
            assert all(pk > 0.40 for pk in beat_peaks), f"Missing click in Bar {bar_num}"
            assert beat_peaks[0] > beat_peaks[1], "Beat 1 click should be accented"
        else:
            assert float(np.max(np.abs(bar_seg))) == 0.0, f"Unexpected click in Bar {bar_num}"


def test_headphone_backing_attenuation_ratio() -> None:
    """Attenuated stems (-6.5 dB) scale down relative to crisp drums and bass."""
    assert guide_mod.ATTENUATION_DB == -6.5
    assert set(guide_mod.ATTENUATED_STEMS) == {
        "guitar_left",
        "guitar_right",
        "lead_guitar",
        "rage_ambience",
    }
    expected_lin = 10.0 ** (-6.5 / 20.0)
    assert abs(guide_mod.ATTENUATION_GAIN - expected_lin) < 1e-7

    # Synthetic short-impulse check using mix_headphone_backing on full-length silent/tone stems
    n = iron_cfg.TOTAL_SAMPLES
    t = np.arange(4096, dtype=np.float32) / float(iron_cfg.SAMPLE_RATE)
    tone = (0.2 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)

    stems_a = {name: np.zeros((n, 2), dtype=np.float32) for name in iron_cfg.TRACK_NAMES}
    stems_a["drums_metal"][:4096, :] = tone[:, np.newaxis]
    stems_a["guitar_left"][10000:14096, :] = tone[:, np.newaxis]

    mixed = guide_mod.mix_headphone_backing(stems_a, attenuation_db=-6.5)
    assert mixed.shape == (n, 2)
    drum_rms = float(np.sqrt(np.mean(mixed[:4096] ** 2)))
    gtr_rms = float(np.sqrt(np.mean(mixed[10000:14096] ** 2)))
    # Ratio reflects TRACK_MIX_GAINS['guitar_left'] * 10**(-6.5/20) vs drums_metal
    # (within small master bus / stereo width tolerance)
    assert gtr_rms < drum_rms * 0.55


def test_rendered_guide_ogg_matches_master_length() -> None:
    """Rendered output/iron_furnace/guide_vocals.ogg matches master.ogg sample length exactly."""
    guide_path = guide_mod.DEFAULT_GUIDE_OGG_PATH
    master_path = iron_cfg.MASTER_OGG_PATH
    assert guide_path.exists(), f"Missing rendered guide file: {guide_path}"
    assert master_path.exists(), f"Missing master file: {master_path}"

    guide_pcm, guide_sr = load_audio_stereo_int16(guide_path)
    master_pcm, master_sr = load_audio_stereo_int16(master_path)
    assert guide_sr == master_sr == iron_cfg.SAMPLE_RATE
    assert guide_pcm.shape == master_pcm.shape == (iron_cfg.TOTAL_SAMPLES, 2)


def test_audacity_cue_sheet_formatting_and_cli(capsys) -> None:
    """Cue sheet reports exact Audacity timestamps, count-ins, and quick cues."""
    sheet = guide_mod.format_cue_sheet()
    for expected in (
        "00:22 Verse 1A",
        "00:44 Verse 1B",
        "01:07 Chorus 1",
        "02:14 Breakdown",
        "02:58 Final Chorus",
        "00:22.32",
        "00:44.65",
        "01:06.97",
        "02:13.95",
        "02:58.60",
        "Bar  16",
        "Bar  48",
        "Bar  96",
        "Bar 128",
    ):
        assert expected in sheet, f"Missing {expected!r} in cue sheet"

    ret = guide_mod.main(["--cue-sheet"])
    assert ret == 0
    captured = capsys.readouterr()
    assert "IRON FURNACE VOCAL RECORDING CUE SHEET" in captured.out
    assert "00:22 Verse 1A" in captured.out
