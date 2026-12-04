# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright 2026 Dustin Massop
"""Unit tests for the Iron Furnace 1-to-1 syllable-locked vocal recording guide."""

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


def test_every_phrase_is_one_to_one_syllable_locked() -> None:
    """Every synth note aligns 1-to-1 with the spoken syllables of its lyric phrase."""
    expected_counts = [
        # Verse 1A (Bars 17-32)
        (17, 19, 8),
        (21, 23, 8),
        (25, 27, 7),
        (29, 31, 8),
        # Verse 1B (Bars 33-48)
        (33, 35, 8),
        (37, 39, 7),
        (41, 43, 7),
        (45, 47, 8),
        # Chorus 1 (Bars 49-72)
        (49, 51, 9),
        (53, 55, 9),
        (57, 59, 9),
        (61, 63, 10),
        (65, 67, 9),
        (69, 71, 10),
        # Breakdown Part I (Bars 97-112)
        (97, 98, 4),
        (101, 102, 5),
        (105, 106, 4),
        (109, 110, 6),
        # Breakdown Part II (Bars 113-128)
        (113, 113, 4),
        (117, 117, 4),
        (121, 121, 4),
        (125, 125, 4),
        # Final Chorus (Bars 129-144)
        (129, 131, 9),
        (133, 135, 9),
        (137, 139, 9),
        (141, 143, 10),
    ]
    assert len(guide_mod.LYRIC_PHRASES) == len(expected_counts)

    for phrase, (sb, eb, count) in zip(guide_mod.LYRIC_PHRASES, expected_counts):
        assert (phrase.start_bar, phrase.end_bar) == (sb, eb)
        assert len(phrase.notes) == count, f"Syllable count mismatch in {phrase.section}"
        # Verify syllables match the tokenized lyric text 1-to-1
        tokens = [
            tok
            for part in phrase.lyric.replace("/", " ").split()
            for tok in part.split("-")
            if tok
        ]
        note_syls = [n.syllable.strip("-") for n in phrase.notes]
        assert note_syls == tokens, f"Syllable mismatch in {phrase.section}"
        # Verify strictly non-overlapping monotonic steps inside [start_bar, end_bar]
        max_steps = (eb - sb + 1) * 16
        prev_end = -1.0
        for note in phrase.notes:
            assert note.step_offset >= prev_end - 1e-6, f"Overlapping note in {phrase.section}"
            assert note.step_offset + note.dur_steps <= max_steps
            prev_end = note.step_offset + note.dur_steps


def test_guide_melody_structure_levels_and_silence() -> None:
    """Verify dead-center -6 dBFS vocal guide, active phrases, and completely silent rest bars."""
    guide = guide_mod.build_guide_melody_track()
    assert guide.shape == (iron_cfg.TOTAL_SAMPLES, 2)
    assert guide.dtype == np.float32
    assert np.array_equal(guide[:, 0], guide[:, 1]), "Guide melody must be panned dead-center"

    peak_dbfs = 20.0 * math.log10(float(np.max(np.abs(guide))))
    assert abs(peak_dbfs - (-6.0)) < 0.05

    # Every silent structural section and every between-phrase rest bar must be exact 0.0
    silent_spans = (
        (1, 16),
        (20, 20),
        (24, 24),
        (28, 28),
        (32, 32),
        (36, 36),
        (40, 40),
        (44, 44),
        (48, 48),
        (52, 52),
        (56, 56),
        (60, 60),
        (64, 64),
        (68, 68),
        (72, 96),
        (99, 100),
        (103, 104),
        (107, 108),
        (111, 112),
        (114, 116),
        (118, 120),
        (122, 124),
        (126, 128),
        (132, 132),
        (136, 136),
        (140, 140),
        (144, 152),
    )
    for start_bar, end_bar in silent_spans:
        seg = _slice_bars(guide, start_bar, end_bar)
        assert float(np.max(np.abs(seg))) == 0.0, f"Expected silence in Bars {start_bar}-{end_bar}"

    # Every lyric phrase must be clearly active
    for phrase in guide_mod.LYRIC_PHRASES:
        seg = _slice_bars(guide, phrase.start_bar, phrase.end_bar)
        assert float(np.max(np.abs(seg))) > 0.35, f"Expected active guide in {phrase.section}"

    # Final Chorus (Bars 129-144) matches Chorus 1 main block (Bars 49-64) identically
    c1_main = _slice_bars(guide, 49, 64)
    c_final = _slice_bars(guide, 129, 144)
    assert np.allclose(c1_main, c_final, atol=1e-6)


def test_guide_melody_pitches_within_c3_to_f3() -> None:
    """All vocal guide notes stay in the comfortable baritone/tenor C3-F3 range."""
    allowed_verse = {"C3", "D3", "Eb3"}
    allowed_chorus = {"C3", "Eb3", "F3"}
    allowed_all = {"C3", "D3", "Eb3", "F3"}

    for phrase in guide_mod.LYRIC_PHRASES:
        pitches = {n.pitch for n in phrase.notes}
        assert pitches.issubset(allowed_all)
        if phrase.section.startswith("Verse"):
            assert pitches == allowed_verse
        elif "Chorus" in phrase.section:
            assert pitches.issubset(allowed_chorus)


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
    """Cue sheet reports exact Audacity timestamps, count-ins, and 1-to-1 lyric lines."""
    sheet = guide_mod.format_cue_sheet()
    for expected in (
        "00:22 Verse 1A",
        "00:44 Verse 1B",
        "01:07 Chorus 1",
        "02:14 Breakdown",
        "02:58 Final Chorus",
        "SKIPPED the A-GENTS / RIGHT at the START!",
        "ALL tests GREEN now / READ-y to MERGE!",
        "READ-y to MERGE / WHEN it BREAKS the BUILD!",
        "STOP ship-ping GAR-bage / DOWN the MAIN-line ROAD!",
        "WARNED you BE-fore",
        "WHEN the S-S-H DROPS",
        "FOL-lowed STALE notes!",
        "NEV-er THOUGHT twice!",
        "Bar  16",
        "Bar  48",
        "Bar  96",
        "Bar 128",
    ):
        assert expected in sheet, f"Missing {expected!r} in cue sheet"

    ret = guide_mod.main(["--cue-sheet"])
    assert ret == 0
    captured = capsys.readouterr()
    assert "IRON FURNACE LYRIC-TO-BAR CUE SHEET" in captured.out
    assert "SKIPPED the A-GENTS" in captured.out
