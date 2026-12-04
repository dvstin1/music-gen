#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright 2026 Dustin Massop
"""Render a headphone vocal recording guide track for Iron Furnace.

Writes output/iron_furnace/guide_vocals.ogg without modifying tracks/iron_furnace/
or its master instrumental render (master.ogg).
"""
# pylint: disable=too-many-lines

from __future__ import annotations

import argparse
from dataclasses import dataclass
import math
from pathlib import Path
import sys

import numpy as np

# Ensure the repository root is importable when invoked directly as `python3 tools/...`.
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

# pylint: disable=wrong-import-position
from audio_io import write_ogg  # noqa: E402
from synth import (  # noqa: E402
    adsr_envelope,
    bandpass_filter,
    biquad_bandpass,
    compute_sidechain_envelope,
    highpass_filter,
    lowpass_filter,
    lowpass_sweep,
    make_mono_buffer,
    make_stereo_buffer,
    mix_into,
)
from tracks.iron_furnace.config import (  # noqa: E402
    BPM,
    OUTPUT_DIR,
    SAMPLE_RATE,
    SAMPLES_PER_BAR,
    SAMPLES_PER_BEAT,
    TOTAL_BARS,
    TOTAL_SAMPLES,
    TRACK_NAMES,
    bar_to_sample,
    bar_to_seconds,
    note_to_freq,
    step_duration_s,
    step_to_sample,
)
from tracks.iron_furnace.patterns import (  # noqa: E402
    bass_breakdown_halftime_4bars,
    bass_bridge_4bars,
    bass_chorus_4bars,
    bass_intro_4bars,
    bass_outro_chord_8bars,
    bass_thrash_oddmeter_4bars,
    drums_breakdown_halftime_4bars,
    drums_bridge_toms_4bars,
    drums_chorus_drive_4bars,
    drums_intro_slam_8bars,
    drums_outro_impact_8bars,
    drums_thrash_oddmeter_4bars,
    guitar_breakdown_halftime_4bars,
    guitar_bridge_4bars,
    guitar_chorus_4bars,
    guitar_intro_4bars,
    guitar_outro_chord_8bars,
    guitar_thrash_oddmeter_4bars,
    lead_chorus_harmony_4bars,
    lead_solo_24bars,
    rage_amp_feedback_swell,
    rage_outro_feedback_decay_8bars,
    rage_pick_scrape_1bar,
    rage_power_roar_4bars,
)
from tracks.iron_furnace.song import (  # noqa: E402
    ARRANGEMENT_GRID,
    TRACK_MIX_GAINS,
    TrackBlock,
    apply_master_bus,
)
# pylint: enable=wrong-import-position

# Default output path alongside master.ogg (never overwriting master.ogg)
DEFAULT_GUIDE_OGG_PATH: Path = OUTPUT_DIR / "guide_vocals.ogg"

# Headphone backing balance: pull guitars, lead & ambience down by -6.5 dB while
# keeping drums_metal and bass_guitar crisp and full-level.
ATTENUATED_STEMS: tuple[str, ...] = (
    "guitar_left",
    "guitar_right",
    "lead_guitar",
    "rage_ambience",
)
ATTENUATION_DB: float = -6.5
ATTENUATION_GAIN: float = 10.0 ** (ATTENUATION_DB / 20.0)

# Vocal guide voice and metronome count-in targets
GUIDE_TARGET_DBFS: float = -6.0
CLICK_TARGET_DBFS: float = -4.5
BACKING_TARGET_DBFS: float = -3.0

# 1-based bars carrying the 4-beat woodblock count-in before each vocal entry
COUNT_IN_BARS: tuple[int, ...] = (16, 48, 96, 128)

QUICK_CUE_SUMMARY: str = (
    "00:22 Verse 1A | 00:44 Verse 1B | 01:07 Chorus 1 | "
    "02:14 Breakdown | 02:58 Final Chorus"
)


@dataclass(frozen=True)
class SyllableNote:
    """Single 1-to-1 syllable-locked vocal guide synth note within a phrase."""

    step_offset: int
    pitch: str
    dur_steps: float
    velocity: float
    syllable: str


@dataclass(frozen=True)
class LyricPhrase:
    """Declarative lyric phrase mapping exact bar bounds to 1-to-1 syllable notes."""

    start_bar: int
    end_bar: int
    section: str
    lyric: str
    notes: tuple[SyllableNote, ...]
    count_in_bar: int | None = None
    rest_bars: tuple[int, int] | None = None


def _n(
    step_offset: int, pitch: str, dur_steps: float, velocity: float, syllable: str
) -> SyllableNote:
    """Compact constructor for a 1-to-1 SyllableNote."""
    return SyllableNote(step_offset, pitch, dur_steps, velocity, syllable)


# ---------------------------------------------------------------------------
# Declarative 1-to-1 Syllable-Locked Lyric Phrases (C3-F3 baritone/tenor range)
# Every single synth note corresponds 1-to-1 with one spoken/sung syllable.
# ---------------------------------------------------------------------------

# Reusable Chorus 4-bar lines (bold quarter/half-note chant: C3 -> Eb3 -> F3 -> Eb3)
CHORUS_NOTES_A: tuple[SyllableNote, ...] = (
    _n(0, "C3", 3.4, 1.06, "READ-"),
    _n(4, "C3", 1.8, 0.90, "y"),
    _n(6, "C3", 1.8, 0.90, "to"),
    _n(8, "Eb3", 6.8, 1.08, "MERGE"),
    _n(16, "Eb3", 3.4, 1.06, "WHEN"),
    _n(20, "Eb3", 1.8, 0.90, "it"),
    _n(22, "F3", 5.2, 1.10, "BREAKS"),
    _n(28, "F3", 3.2, 0.92, "the"),
    _n(32, "Eb3", 8.5, 1.08, "BUILD!"),
)

CHORUS_NOTES_B: tuple[SyllableNote, ...] = (
    _n(0, "C3", 3.4, 1.06, "ZE-"),
    _n(4, "C3", 1.8, 0.90, "ro"),
    _n(6, "Eb3", 3.4, 1.08, "TESTS"),
    _n(10, "Eb3", 4.8, 1.02, "run"),
    _n(16, "Eb3", 3.4, 1.06, "AND"),
    _n(20, "Eb3", 1.8, 0.90, "the"),
    _n(22, "F3", 5.2, 1.10, "PIPE-"),
    _n(28, "F3", 3.2, 0.96, "line's"),
    _n(32, "Eb3", 8.5, 1.08, "KILLED!"),
)

CHORUS_NOTES_C: tuple[SyllableNote, ...] = (
    _n(0, "C3", 3.4, 1.08, "READ"),
    _n(4, "C3", 1.8, 0.90, "the"),
    _n(6, "Eb3", 3.4, 1.08, "A-"),
    _n(10, "Eb3", 4.8, 1.06, "GENTS"),
    _n(16, "Eb3", 3.4, 1.08, "FILE"),
    _n(20, "Eb3", 1.8, 0.90, "be-"),
    _n(22, "F3", 5.2, 1.10, "FORE"),
    _n(28, "F3", 3.2, 0.94, "you"),
    _n(32, "Eb3", 8.5, 1.08, "CODE!"),
)

CHORUS_NOTES_D: tuple[SyllableNote, ...] = (
    _n(0, "C3", 3.4, 1.08, "STOP"),
    _n(4, "C3", 1.8, 0.92, "ship-"),
    _n(6, "C3", 1.8, 0.92, "ping"),
    _n(8, "Eb3", 3.4, 1.08, "GAR-"),
    _n(12, "Eb3", 3.4, 1.00, "bage"),
    _n(16, "Eb3", 3.4, 1.08, "DOWN"),
    _n(20, "Eb3", 1.8, 0.90, "the"),
    _n(22, "F3", 5.2, 1.10, "MAIN-"),
    _n(28, "F3", 3.2, 0.98, "line"),
    _n(32, "C3", 9.0, 1.10, "ROAD!"),
)

LYRIC_PHRASES: tuple[LyricPhrase, ...] = (
    # ---- Verse 1A (Bars 17-32, 4 lines x 4 bars; 4-beat count-in on Bar 16) ----
    LyricPhrase(
        start_bar=17,
        end_bar=19,
        section="Verse 1A (Line 1)",
        lyric="SKIPPED the A-GENTS / RIGHT at the START!",
        count_in_bar=16,
        rest_bars=(20, 20),
        notes=(
            _n(0, "C3", 3.2, 1.06, "SKIPPED"),
            _n(4, "C3", 1.7, 0.86, "the"),
            _n(6, "Eb3", 3.2, 1.06, "A-"),
            _n(10, "D3", 4.2, 1.04, "GENTS"),
            _n(24, "Eb3", 3.2, 1.06, "RIGHT"),
            _n(28, "D3", 1.7, 0.86, "at"),
            _n(30, "D3", 1.7, 0.86, "the"),
            _n(32, "C3", 7.0, 1.08, "START!"),
        ),
    ),
    LyricPhrase(
        start_bar=21,
        end_bar=23,
        section="Verse 1A (Line 2)",
        lyric="NEV-er RAN tests / TORE the RE-po!",
        rest_bars=(24, 24),
        notes=(
            _n(0, "C3", 1.7, 1.06, "NEV-"),
            _n(2, "C3", 1.7, 0.86, "er"),
            _n(4, "Eb3", 3.2, 1.06, "RAN"),
            _n(8, "D3", 4.5, 1.02, "tests"),
            _n(24, "Eb3", 3.2, 1.06, "TORE"),
            _n(28, "D3", 1.7, 0.86, "the"),
            _n(32, "D3", 3.2, 1.06, "RE-"),
            _n(36, "C3", 6.0, 1.06, "po!"),
        ),
    ),
    LyricPhrase(
        start_bar=25,
        end_bar=27,
        section="Verse 1A (Line 3)",
        lyric="DID-n't BUILD it / CHECKED no LINT!",
        rest_bars=(28, 28),
        notes=(
            _n(0, "C3", 1.7, 1.06, "DID-"),
            _n(2, "C3", 1.7, 0.86, "n't"),
            _n(4, "Eb3", 3.2, 1.06, "BUILD"),
            _n(8, "D3", 3.6, 0.94, "it"),
            _n(24, "Eb3", 3.4, 1.06, "CHECKED"),
            _n(28, "D3", 3.2, 0.92, "no"),
            _n(32, "C3", 7.0, 1.08, "LINT!"),
        ),
    ),
    LyricPhrase(
        start_bar=29,
        end_bar=31,
        section="Verse 1A (Line 4)",
        lyric="SHIPPED a BRO-ken / BRO-ken COM-mit!",
        rest_bars=(32, 32),
        notes=(
            _n(0, "C3", 3.2, 1.06, "SHIPPED"),
            _n(4, "C3", 1.7, 0.86, "a"),
            _n(6, "Eb3", 3.2, 1.06, "BRO-"),
            _n(10, "D3", 3.6, 0.94, "ken"),
            _n(24, "Eb3", 3.2, 1.06, "BRO-"),
            _n(28, "D3", 2.6, 0.90, "ken"),
            _n(32, "D3", 3.2, 1.06, "COM-"),
            _n(36, "C3", 6.5, 1.08, "mit!"),
        ),
    ),
    # ---- Verse 1B (Bars 33-48, 4 lines x 4 bars; Bar 48 count-in to Chorus 1) ----
    LyricPhrase(
        start_bar=33,
        end_bar=35,
        section="Verse 1B (Line 5)",
        lyric="ALL tests GREEN now / READ-y to MERGE!",
        rest_bars=(36, 36),
        notes=(
            _n(0, "C3", 3.2, 1.06, "ALL"),
            _n(4, "C3", 2.8, 0.96, "tests"),
            _n(8, "Eb3", 3.2, 1.06, "GREEN"),
            _n(12, "D3", 3.2, 0.94, "now"),
            _n(24, "Eb3", 2.6, 1.06, "READ-"),
            _n(28, "D3", 1.7, 0.86, "y"),
            _n(30, "D3", 1.7, 0.86, "to"),
            _n(32, "C3", 7.0, 1.08, "MERGE!"),
        ),
    ),
    LyricPhrase(
        start_bar=37,
        end_bar=39,
        section="Verse 1B (Line 6)",
        lyric="BUILD is DY-ing / ON the VERGE!",
        rest_bars=(40, 40),
        notes=(
            _n(0, "C3", 3.2, 1.06, "BUILD"),
            _n(4, "C3", 1.7, 0.86, "is"),
            _n(6, "Eb3", 3.2, 1.06, "DY-"),
            _n(10, "D3", 3.6, 0.92, "ing"),
            _n(24, "Eb3", 3.4, 1.06, "ON"),
            _n(28, "D3", 3.2, 0.90, "the"),
            _n(32, "C3", 7.0, 1.08, "VERGE!"),
        ),
    ),
    LyricPhrase(
        start_bar=41,
        end_bar=43,
        section="Verse 1B (Line 7)",
        lyric="RED on LINE one / FAILS to RUN!",
        rest_bars=(44, 44),
        notes=(
            _n(0, "C3", 3.2, 1.06, "RED"),
            _n(4, "C3", 1.7, 0.86, "on"),
            _n(6, "Eb3", 3.2, 1.06, "LINE"),
            _n(10, "D3", 3.8, 0.96, "one"),
            _n(24, "Eb3", 3.4, 1.06, "FAILS"),
            _n(28, "D3", 3.2, 0.90, "to"),
            _n(32, "C3", 7.0, 1.08, "RUN!"),
        ),
    ),
    LyricPhrase(
        start_bar=45,
        end_bar=47,
        section="Verse 1B (Line 8)",
        lyric="CLAIMS it's DONE now / NOT e-ven BUILT!",
        rest_bars=(48, 48),
        notes=(
            _n(0, "C3", 3.2, 1.06, "CLAIMS"),
            _n(4, "C3", 1.7, 0.86, "it's"),
            _n(6, "Eb3", 3.2, 1.06, "DONE"),
            _n(10, "D3", 3.8, 0.94, "now"),
            _n(24, "Eb3", 3.2, 1.06, "NOT"),
            _n(28, "D3", 1.7, 0.88, "e-"),
            _n(30, "D3", 1.7, 0.88, "ven"),
            _n(32, "C3", 7.0, 1.08, "BUILT!"),
        ),
    ),
    # ---- Chorus 1 (Bars 49-72, 4-bar lines + anthem hook reprise; Bar 48 count-in) ----
    LyricPhrase(
        start_bar=49,
        end_bar=51,
        section="Chorus 1 (Line 1)",
        lyric="READ-y to MERGE / WHEN it BREAKS the BUILD!",
        count_in_bar=48,
        rest_bars=(52, 52),
        notes=CHORUS_NOTES_A,
    ),
    LyricPhrase(
        start_bar=53,
        end_bar=55,
        section="Chorus 1 (Line 2)",
        lyric="ZE-ro TESTS run / AND the PIPE-line's KILLED!",
        rest_bars=(56, 56),
        notes=CHORUS_NOTES_B,
    ),
    LyricPhrase(
        start_bar=57,
        end_bar=59,
        section="Chorus 1 (Line 3)",
        lyric="READ the A-GENTS / FILE be-FORE you CODE!",
        rest_bars=(60, 60),
        notes=CHORUS_NOTES_C,
    ),
    LyricPhrase(
        start_bar=61,
        end_bar=63,
        section="Chorus 1 (Line 4)",
        lyric="STOP ship-ping GAR-bage / DOWN the MAIN-line ROAD!",
        rest_bars=(64, 64),
        notes=CHORUS_NOTES_D,
    ),
    LyricPhrase(
        start_bar=65,
        end_bar=67,
        section="Chorus 1 (Hook 3x2)",
        lyric="READ the A-GENTS / FILE be-FORE you CODE!",
        rest_bars=(68, 68),
        notes=CHORUS_NOTES_C,
    ),
    LyricPhrase(
        start_bar=69,
        end_bar=71,
        section="Chorus 1 (Hook 4x2)",
        lyric="STOP ship-ping GAR-bage / DOWN the MAIN-line ROAD!",
        rest_bars=(72, 72),
        notes=CHORUS_NOTES_D,
    ),
    # ---- Breakdown Part I (Bars 97-112: 2-bar half-time phrases + 2-bar rests; Bar 96 CI) ----
    LyricPhrase(
        start_bar=97,
        end_bar=98,
        section="Breakdown I (Line 1)",
        lyric="WARNED you BE-fore",
        count_in_bar=96,
        rest_bars=(99, 100),
        notes=(
            _n(0, "C3", 6.8, 1.06, "WARNED"),
            _n(8, "C3", 5.8, 0.94, "you"),
            _n(16, "Eb3", 6.8, 1.08, "BE-"),
            _n(24, "D3", 6.8, 1.02, "fore"),
        ),
    ),
    LyricPhrase(
        start_bar=101,
        end_bar=102,
        section="Breakdown I (Line 2)",
        lyric="RE-boot-ing the BOX",
        rest_bars=(103, 104),
        notes=(
            _n(0, "C3", 4.2, 1.06, "RE-"),
            _n(6, "C3", 2.6, 0.94, "boot-"),
            _n(10, "Eb3", 3.2, 0.94, "ing"),
            _n(16, "D3", 4.2, 0.94, "the"),
            _n(24, "C3", 7.0, 1.08, "BOX"),
        ),
    ),
    LyricPhrase(
        start_bar=105,
        end_bar=106,
        section="Breakdown I (Line 3)",
        lyric="STILL threw a FIT",
        rest_bars=(107, 108),
        notes=(
            _n(0, "C3", 6.8, 1.06, "STILL"),
            _n(8, "Eb3", 6.2, 1.02, "threw"),
            _n(16, "D3", 5.2, 0.94, "a"),
            _n(24, "F3", 7.0, 1.10, "FIT"),
        ),
    ),
    LyricPhrase(
        start_bar=109,
        end_bar=110,
        section="Breakdown I (Line 4)",
        lyric="WHEN the S-S-H DROPS",
        rest_bars=(111, 112),
        notes=(
            _n(0, "Eb3", 3.4, 1.06, "WHEN"),
            _n(4, "D3", 2.8, 0.92, "the"),
            _n(8, "C3", 3.4, 1.06, "S-"),
            _n(12, "D3", 3.4, 1.06, "S-"),
            _n(16, "Eb3", 5.8, 1.08, "H"),
            _n(24, "C3", 7.0, 1.10, "DROPS"),
        ),
    ),
    # ---- Breakdown Part II (Bars 113-128: 4 punchy 4-syllable callouts w/ chug gap bars) ----
    LyricPhrase(
        start_bar=113,
        end_bar=113,
        section="Breakdown II (Call 1)",
        lyric="FOL-lowed STALE notes!",
        rest_bars=(114, 116),
        notes=(
            _n(0, "C3", 3.2, 1.06, "FOL-"),
            _n(4, "C3", 2.8, 0.96, "lowed"),
            _n(8, "Eb3", 3.4, 1.10, "STALE"),
            _n(12, "F3", 3.6, 1.08, "notes!"),
        ),
    ),
    LyricPhrase(
        start_bar=117,
        end_bar=117,
        section="Breakdown II (Call 2)",
        lyric="NEV-er ASKED why!",
        rest_bars=(118, 120),
        notes=(
            _n(0, "C3", 3.2, 1.06, "NEV-"),
            _n(4, "C3", 2.8, 0.96, "er"),
            _n(8, "Eb3", 3.4, 1.10, "ASKED"),
            _n(12, "F3", 3.6, 1.08, "why!"),
        ),
    ),
    LyricPhrase(
        start_bar=121,
        end_bar=121,
        section="Breakdown II (Call 3)",
        lyric="TRUST-ing OLD notes!",
        rest_bars=(122, 124),
        notes=(
            _n(0, "Eb3", 3.2, 1.08, "TRUST-"),
            _n(4, "D3", 2.8, 0.96, "ing"),
            _n(8, "F3", 3.4, 1.10, "OLD"),
            _n(12, "Eb3", 3.6, 1.08, "notes!"),
        ),
    ),
    LyricPhrase(
        start_bar=125,
        end_bar=125,
        section="Breakdown II (Call 4)",
        lyric="NEV-er THOUGHT twice!",
        rest_bars=(126, 128),
        notes=(
            _n(0, "Eb3", 3.2, 1.08, "NEV-"),
            _n(4, "D3", 2.8, 0.96, "er"),
            _n(8, "C3", 3.4, 1.10, "THOUGHT"),
            _n(12, "C3", 3.6, 1.10, "twice!"),
        ),
    ),
    # ---- Final Chorus (Bars 129-144: same 1-to-1 syllable chant as Chorus 1; Bar 128 CI) ----
    LyricPhrase(
        start_bar=129,
        end_bar=131,
        section="Final Chorus (Line 1)",
        lyric="READ-y to MERGE / WHEN it BREAKS the BUILD!",
        count_in_bar=128,
        rest_bars=(132, 132),
        notes=CHORUS_NOTES_A,
    ),
    LyricPhrase(
        start_bar=133,
        end_bar=135,
        section="Final Chorus (Line 2)",
        lyric="ZE-ro TESTS run / AND the PIPE-line's KILLED!",
        rest_bars=(136, 136),
        notes=CHORUS_NOTES_B,
    ),
    LyricPhrase(
        start_bar=137,
        end_bar=139,
        section="Final Chorus (Line 3)",
        lyric="READ the A-GENTS / FILE be-FORE you CODE!",
        rest_bars=(140, 140),
        notes=CHORUS_NOTES_C,
    ),
    LyricPhrase(
        start_bar=141,
        end_bar=143,
        section="Final Chorus (Line 4)",
        lyric="STOP ship-ping GAR-bage / DOWN the MAIN-line ROAD!",
        rest_bars=(144, 144),
        notes=CHORUS_NOTES_D,
    ),
)


# ---------------------------------------------------------------------------
# 1. Vocal Reference Voice & Crisp Woodblock Count-In Synthesis
# ---------------------------------------------------------------------------


def synth_guide_voice_note(
    freq: float,
    duration: float,
    *,
    velocity: float = 1.0,
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    """Synthesize a clean, warm, non-fatiguing square/triangle vocal reference syllable."""
    n = max(16, int(round(max(0.02, float(duration)) * float(sample_rate))))
    t = np.arange(n, dtype=np.float64) / float(sample_rate)

    # Subtle delayed vocal vibrato on held chorus/breakdown notes (> 140 ms)
    vib_onset = np.clip((t - 0.14) / 0.12, 0.0, 1.0)
    phase = (
        2.0
        * np.pi
        * np.cumsum(float(freq) * (1.0 + 0.0025 * vib_onset * np.sin(2.0 * np.pi * 5.2 * t)))
        / float(sample_rate)
    )

    # Warm triangle core + softened band-limited square blend + gentle 2nd harmonic
    # so baritone/tenor pitches (C3-F3) have an unmistakable center on headphones.
    raw = (
        0.54 * (2.0 / np.pi) * np.arcsin(np.sin(phase))
        + 0.42
        * (4.0 / np.pi * 0.72)
        * (
            np.sin(phase)
            + (1.0 / 3.0) * np.sin(3.0 * phase)
            + (1.0 / 5.0) * np.sin(5.0 * phase)
            + (1.0 / 7.0) * np.sin(7.0 * phase)
        )
        + 0.14 * (2.0 / np.pi) * np.arcsin(np.sin(2.0 * phase))
    ).astype(np.float32)

    # Warm vocal tonal shaping: clear of kick/sub (<105 Hz), smooth top (<1950 Hz),
    # plus gentle midrange vocal formant presence around ~980 Hz.
    shaped = lowpass_filter(
        highpass_filter(raw, 105.0, order=2, sample_rate=sample_rate),
        1950.0,
        order=3,
        sample_rate=sample_rate,
    )
    formant = biquad_bandpass(shaped, center_hz=980.0, q_factor=1.8, sample_rate=sample_rate)
    env = adsr_envelope(
        n,
        attack_s=0.008,
        decay_s=0.030,
        sustain=0.78,
        release_s=min(0.024, max(0.008, duration * 0.18)),
        sample_rate=sample_rate,
    )
    out = (
        (shaped * np.float32(0.86) + formant * np.float32(0.20))
        * env
        * np.float32(np.clip(velocity, 0.25, 1.25))
    )

    # Guarantee click-free exact-zero tail so no energy bleeds across bar boundaries
    fade_out = min(n // 5, max(16, int(0.006 * sample_rate)))
    if fade_out > 1:
        out[-fade_out:] *= np.linspace(1.0, 0.0, fade_out, dtype=np.float32)
    return out.astype(np.float32)


def synth_woodblock_click(
    accent: bool = False,
    *,
    duration: float = 0.065,
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    """Synthesize a crisp studio woodblock/metronome count-in click."""
    n = max(16, int(round(duration * sample_rate)))
    t = np.arange(n, dtype=np.float64) / float(sample_rate)

    # Beat 1 accented slightly higher (1560 Hz); beats 2-4 crisp classic woodblock (1180 Hz)
    modes = ((1560.0, 0.72, 0.017), (2780.0, 0.34, 0.009), (4150.0, 0.16, 0.004)) if accent else (
        (1180.0, 0.72, 0.017),
        (2140.0, 0.34, 0.009),
        (3320.0, 0.16, 0.004),
    )
    body = sum(amp * np.sin(2.0 * np.pi * hz * t) * np.exp(-t / tau) for hz, amp, tau in modes)

    rng = np.random.default_rng(9101 if accent else 9102)
    strike = bandpass_filter(
        rng.standard_normal(n).astype(np.float32),
        1800.0,
        6200.0,
        order=2,
        sample_rate=sample_rate,
    ).astype(np.float64)
    raw = ((body + strike * np.exp(-t / 0.0018) * 0.48) * np.minimum(1.0, t / 0.0006)).astype(
        np.float32
    )
    raw = highpass_filter(raw, 480.0, order=2, sample_rate=sample_rate)

    fade = min(n // 4, max(16, int(0.006 * sample_rate)))
    if fade > 1:
        raw[-fade:] *= np.linspace(1.0, 0.0, fade, dtype=np.float32)

    peak = float(np.max(np.abs(raw)))
    if peak > 1e-9:
        raw = (raw / np.float32(peak)).astype(np.float32)
    return (raw * np.float32(1.0 if accent else 0.86)).astype(np.float32)


# ---------------------------------------------------------------------------
# 2. Vocal Guide Melody & Count-In Track Builders
# ---------------------------------------------------------------------------


def _place_lyric_phrase(dest_mono: np.ndarray, phrase: LyricPhrase) -> None:
    """Place a 1-to-1 syllable-locked LyricPhrase into dest_mono without bleeding past end_bar."""
    base_sample = bar_to_sample(phrase.start_bar - 1)
    max_sample = min(dest_mono.shape[0], bar_to_sample(phrase.end_bar))
    for note in phrase.notes:
        bar_delta, step_in_bar = divmod(int(note.step_offset), 16)
        pos = base_sample + bar_delta * SAMPLES_PER_BAR + step_to_sample(step_in_bar)
        if pos >= max_sample:
            continue
        dur_s = min(
            step_duration_s(note.dur_steps),
            max(0.02, (max_sample - pos) / float(SAMPLE_RATE)),
        )
        note_audio = synth_guide_voice_note(
            note_to_freq(note.pitch),
            dur_s,
            velocity=note.velocity,
            sample_rate=SAMPLE_RATE,
        )
        mix_into(dest_mono, note_audio, pos, gain=1.0)


def build_guide_melody_track(target_dbfs: float = GUIDE_TARGET_DBFS) -> np.ndarray:
    """Build the 152-bar dead-center stereo 1-to-1 syllable vocal guide at target_dbfs."""
    mono = make_mono_buffer(TOTAL_SAMPLES)

    for phrase in LYRIC_PHRASES:
        _place_lyric_phrase(mono, phrase)

    # Normalize peak to exact target_dbfs (-6.0 dBFS) and pan dead-center (L == R)
    peak = float(np.max(np.abs(mono)))
    if peak > 1e-9:
        target_lin = 10.0 ** (float(target_dbfs) / 20.0)
        mono = (mono * np.float32(target_lin / peak)).astype(np.float32)

    return np.column_stack((mono, mono)).astype(np.float32)


def build_count_in_clicks_track(
    count_in_bars: tuple[int, ...] = COUNT_IN_BARS,
    target_dbfs: float = CLICK_TARGET_DBFS,
) -> np.ndarray:
    """Build 4 crisp woodblock/metronome clicks on the 4 beats of each count-in bar."""
    mono = make_mono_buffer(TOTAL_SAMPLES)
    click_hi = synth_woodblock_click(accent=True, sample_rate=SAMPLE_RATE)
    click_lo = synth_woodblock_click(accent=False, sample_rate=SAMPLE_RATE)

    for bar_num in count_in_bars:
        bar_start = bar_to_sample(bar_num - 1)
        for beat_idx in range(4):
            pos = bar_start + beat_idx * SAMPLES_PER_BEAT
            smp = click_hi if beat_idx == 0 else click_lo
            mix_into(mono, smp, pos, gain=1.0)

    peak = float(np.max(np.abs(mono)))
    if peak > 1e-9:
        target_lin = 10.0 ** (float(target_dbfs) / 20.0)
        mono = (mono * np.float32(target_lin / peak)).astype(np.float32)

    return np.column_stack((mono, mono)).astype(np.float32)


# ---------------------------------------------------------------------------
# 3. Iron Furnace Stem Rendering & Headphone-Balanced Backing Mix
# ---------------------------------------------------------------------------


def _build_iron_furnace_clips() -> dict[str, np.ndarray]:
    """Synthesize Iron Furnace's exact stem clip library (matching tracks/iron_furnace/song.py)."""
    return {
        "drums_intro_slam": drums_intro_slam_8bars(seed=8410),
        "drums_thrash_base": drums_thrash_oddmeter_4bars(intense=False, seed=8420),
        "drums_thrash_intense": drums_thrash_oddmeter_4bars(intense=True, seed=8425),
        "drums_chorus": drums_chorus_drive_4bars(climax=False, seed=8430),
        "drums_bridge_toms": drums_bridge_toms_4bars(seed=8440),
        "drums_breakdown_a": drums_breakdown_halftime_4bars(heavy_china=False, seed=8450),
        "drums_breakdown_b": drums_breakdown_halftime_4bars(heavy_china=True, seed=8455),
        "drums_climax": drums_chorus_drive_4bars(climax=True, seed=8435),
        "drums_outro_impact": drums_outro_impact_8bars(seed=8460),
        "gtr_l_intro": guitar_intro_4bars(side="left", seed=4110),
        "gtr_l_thrash": guitar_thrash_oddmeter_4bars(side="left", seed=4120),
        "gtr_l_chorus": guitar_chorus_4bars(side="left", seed=4130),
        "gtr_l_bridge": guitar_bridge_4bars(side="left", seed=4140),
        "gtr_l_breakdown": guitar_breakdown_halftime_4bars(side="left", seed=4150),
        "gtr_l_outro": guitar_outro_chord_8bars(side="left", seed=4160),
        "gtr_r_intro": guitar_intro_4bars(side="right", seed=5211),
        "gtr_r_thrash": guitar_thrash_oddmeter_4bars(side="right", seed=5223),
        "gtr_r_chorus": guitar_chorus_4bars(side="right", seed=5237),
        "gtr_r_bridge": guitar_bridge_4bars(side="right", seed=5249),
        "gtr_r_breakdown": guitar_breakdown_halftime_4bars(side="right", seed=5259),
        "gtr_r_outro": guitar_outro_chord_8bars(side="right", seed=5267),
        "bass_intro": bass_intro_4bars(seed=8310),
        "bass_thrash": bass_thrash_oddmeter_4bars(seed=8320),
        "bass_chorus": bass_chorus_4bars(seed=8330),
        "bass_bridge": bass_bridge_4bars(seed=8340),
        "bass_breakdown": bass_breakdown_halftime_4bars(seed=8350),
        "bass_outro": bass_outro_chord_8bars(seed=8360),
        "lead_chorus": lead_chorus_harmony_4bars(octave_climax=False, seed=8510),
        "lead_solo_24": lead_solo_24bars(seed=8520),
        "lead_climax_oct": lead_chorus_harmony_4bars(octave_climax=True, seed=8530),
        "rage_fb_intro": rage_amp_feedback_swell(bars=7, base_note="C3", swell_in=True, seed=8610),
        "rage_pick_scrape": rage_pick_scrape_1bar(seed=8620),
        "rage_power_roar": rage_power_roar_4bars(seed=8630),
        "rage_outro_fb": rage_outro_feedback_decay_8bars(seed=8640),
    }


def _render_track_block(block: TrackBlock, clip_lib: dict[str, np.ndarray]) -> np.ndarray:
    """Render a TrackBlock clip tiled cleanly to exact integer bar length."""
    num_bars = block.end_bar - block.start_bar + 1
    n = num_bars * SAMPLES_PER_BAR
    clip = clip_lib[block.clip]
    reps = (n + clip.shape[0] - 1) // clip.shape[0]
    seg = np.tile(clip, (reps, 1))[:n].astype(np.float32, copy=True)

    if block.lp_sweep is not None:
        seg = lowpass_sweep(seg, block.lp_sweep[0], block.lp_sweep[1], order=3)

    if abs(block.gain_start - block.gain_end) > 1e-6:
        ramp = np.linspace(block.gain_start, block.gain_end, n, dtype=np.float32)[:, np.newaxis]
        seg *= ramp
    elif abs(block.gain_start - 1.0) > 1e-6:
        seg *= np.float32(block.gain_start)

    edge = min(n // 4, int(0.004 * SAMPLE_RATE))
    if edge > 1:
        fade = np.linspace(0.0, 1.0, edge, dtype=np.float32)[:, np.newaxis]
        seg[:edge] *= fade
        seg[-edge:] *= fade[::-1]
    return seg


def render_iron_furnace_stems() -> dict[str, np.ndarray]:
    """Render all 6 Iron Furnace stereo stems at exact 172 BPM / 152-bar sample timing."""
    clip_lib = _build_iron_furnace_clips()
    stems: dict[str, np.ndarray] = {
        name: make_stereo_buffer(TOTAL_SAMPLES) for name in TRACK_NAMES
    }
    for t_name in TRACK_NAMES:
        buf = stems[t_name]
        for blk in ARRANGEMENT_GRID[t_name]:
            s0 = bar_to_sample(blk.start_bar - 1)
            seg = _render_track_block(blk, clip_lib)
            s1 = min(TOTAL_SAMPLES, s0 + seg.shape[0])
            buf[s0:s1] += seg[: s1 - s0]
    return stems


def mix_headphone_backing(
    stems: dict[str, np.ndarray],
    attenuation_db: float = ATTENUATION_DB,
    backing_target_dbfs: float = BACKING_TARGET_DBFS,
) -> np.ndarray:
    """Mix Iron Furnace stems with -6.5 dB attenuation on guitars, lead & ambience."""
    atten = np.float32(10.0 ** (float(attenuation_db) / 20.0))

    # Preserve exact kick-to-bass pocket sidechain tuck from tracks/iron_furnace/song.py
    kick_tuck = compute_sidechain_envelope(
        stems["drums_metal"], duck_depth=0.22, release_ms=42.0, lowpass_hz=150.0
    )
    bass_mixed = (
        stems["bass_guitar"]
        * kick_tuck[:, np.newaxis]
        * np.float32(TRACK_MIX_GAINS["bass_guitar"])
    )

    # Preserve solo rhythm-guitar midrange tuck (-1.4 dB) on top of -6.5 dB headphone attenuation
    solo_s0, solo_s1 = bar_to_sample(72), bar_to_sample(96)
    gtr_l = stems["guitar_left"] * np.float32(TRACK_MIX_GAINS["guitar_left"]) * atten
    gtr_r = stems["guitar_right"] * np.float32(TRACK_MIX_GAINS["guitar_right"]) * atten
    gtr_l[solo_s0:solo_s1] *= np.float32(0.86)
    gtr_r[solo_s0:solo_s1] *= np.float32(0.86)

    lead_mixed = stems["lead_guitar"] * np.float32(TRACK_MIX_GAINS["lead_guitar"]) * atten
    rage_mixed = stems["rage_ambience"] * np.float32(TRACK_MIX_GAINS["rage_ambience"]) * atten
    drums_mixed = stems["drums_metal"] * np.float32(TRACK_MIX_GAINS["drums_metal"])

    backing_raw = (drums_mixed + bass_mixed + gtr_l + gtr_r + lead_mixed + rage_mixed).astype(
        np.float32
    )
    backing_bus, _ = apply_master_bus(backing_raw, target_dbfs=backing_target_dbfs)
    return backing_bus


def _soft_ceiling_guard(
    audio: np.ndarray,
    threshold: float = 0.88,
    ceiling: float = 0.96,
) -> np.ndarray:
    """Transparent unity gain below threshold; smooth tanh knee above threshold up to ceiling."""
    abs_x = np.abs(audio)
    over = abs_x > threshold
    if not np.any(over):
        return audio.astype(np.float32, copy=False)
    headroom = max(1e-6, ceiling - threshold)
    out = audio.astype(np.float32, copy=True)
    excess = (abs_x[over] - threshold) / headroom
    out[over] = np.sign(audio[over]) * (threshold + headroom * np.tanh(excess))
    return out


def _peak_dbfs(audio: np.ndarray) -> float:
    """Return peak amplitude in dBFS."""
    peak = float(np.max(np.abs(audio)))
    return 20.0 * math.log10(peak) if peak > 1e-12 else -120.0


def _format_audacity_time(seconds: float) -> str:
    """Format seconds as MM:SS.ss for exact Audacity timeline scrubbing."""
    total_cs = max(0, int(round(float(seconds) * 100.0)))
    mins, rem_cs = divmod(total_cs, 6000)
    secs = rem_cs / 100.0
    return f"{mins:02d}:{secs:05.2f}"


def _format_cue_row(
    start_bar: int,
    end_bar: int,
    section: str,
    count_in_bar: int | None,
    cue_text: str,
) -> str:
    """Format a single aligned row for the Audacity lyric-to-bar cue sheet."""
    t0 = _format_audacity_time(bar_to_seconds(start_bar - 1))
    t1 = _format_audacity_time(bar_to_seconds(end_bar))
    bars_str = f"{start_bar:03d}" if start_bar == end_bar else f"{start_bar:03d}-{end_bar:03d}"
    if count_in_bar is not None:
        ci_time = _format_audacity_time(bar_to_seconds(count_in_bar - 1))
        ci_str = f"Bar {count_in_bar:>3d} ({ci_time})"
    else:
        ci_str = "-"
    return f"  {t0}-{t1:<10} {bars_str:<9} {section:<24} {ci_str:<20} {cue_text}"


def format_cue_sheet() -> str:
    """Build a formatted Audacity lyric-to-bar cue sheet with exact timestamps and count-ins."""
    width = 136
    lines: list[str] = [
        "",
        "=" * width,
        f"  IRON FURNACE LYRIC-TO-BAR CUE SHEET  |  {BPM} BPM  |  {TOTAL_BARS} Bars  |  "
        f"Guide: 1-to-1 Syllables C3-F3 (-6 dBFS)  |  Backing: -6.5 dB gtr",
        f"  Quick Cues: {QUICK_CUE_SUMMARY}",
        "=" * width,
        f"  {'Audacity Time':<19} {'Bars':<9} {'Section':<24} {'Count-In':<20} "
        f"{'Exact Lyric & Rest Cue (1-to-1 Notes)'}",
        "-" * width,
        _format_cue_row(1, 16, "Intro (Silent)", None, "Wait: lone guitar -> Bar 9 band slam"),
    ]
    for phrase in LYRIC_PHRASES:
        if phrase.start_bar == 97:
            lines.append(
                _format_cue_row(73, 96, "Guitar Solo (Silent)", None, "Rest during 24-bar solo")
            )
        rest_tag = ""
        if phrase.rest_bars is not None:
            r0, r1 = phrase.rest_bars
            rest_span = f"Bar {r0}" if r0 == r1 else f"Bars {r0}-{r1}"
            rest_tag = f"  [{len(phrase.notes)} hits | {rest_span} rest]"
        lines.append(
            _format_cue_row(
                phrase.start_bar,
                phrase.end_bar,
                phrase.section,
                phrase.count_in_bar,
                f"{phrase.lyric}{rest_tag}",
            )
        )
    lines.append(
        _format_cue_row(
            145, 152, "Feedback Outro (Silent)", None, "Guide silent; Drop-C feedback decay"
        )
    )
    lines.append("=" * width)
    lines.append("")
    return "\n".join(lines)


def print_cue_sheet() -> None:
    """Print the Audacity vocal recording cue sheet to stdout."""
    print(format_cue_sheet())


def render_iron_furnace_guide(
    output_path: Path = DEFAULT_GUIDE_OGG_PATH,
    *,
    quiet: bool = False,
) -> Path:
    """Render output/iron_furnace/guide_vocals.ogg without touching master.ogg."""
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)

    if not quiet:
        print(
            f"Rendering Iron Furnace vocal recording guide "
            f"({TOTAL_BARS} bars @ {BPM} BPM, {TOTAL_SAMPLES:,} samples)..."
        )
        print("  1/3 Rendering Iron Furnace stems (guitars/lead/ambience at -6.5 dB)...")
    stems = render_iron_furnace_stems()
    backing_bus = mix_headphone_backing(stems)

    if not quiet:
        print("  2/3 Synthesizing dead-center vocal guide (-6.0 dBFS) & count-in clicks...")
    guide_melody = build_guide_melody_track(target_dbfs=GUIDE_TARGET_DBFS)
    count_in_clicks = build_count_in_clicks_track(
        count_in_bars=COUNT_IN_BARS, target_dbfs=CLICK_TARGET_DBFS
    )

    combined = _soft_ceiling_guard(backing_bus + guide_melody + count_in_clicks)
    assert combined.shape == (TOTAL_SAMPLES, 2)

    if not quiet:
        print(f"  3/3 Encoding Ogg Vorbis guide track -> {target}")
    write_ogg(target, combined, sample_rate=SAMPLE_RATE)

    if not quiet:
        print(
            f"Wrote vocal guide OGG: {target}\n"
            f"  Backing peak:  {_peak_dbfs(backing_bus):+.2f} dBFS "
            f"(guitars/lead/ambience at {ATTENUATION_DB:+.1f} dB)\n"
            f"  Guide peak:    {_peak_dbfs(guide_melody):+.2f} dBFS (dead-center C3-F3)\n"
            f"  Count-in peak: {_peak_dbfs(count_in_clicks):+.2f} dBFS "
            f"(4-beat clicks on Bars {', '.join(str(b) for b in COUNT_IN_BARS)})\n"
            f"  Final peak:    {_peak_dbfs(combined):+.2f} dBFS | "
            f"Length: {combined.shape[0]:,} samples ({combined.shape[0] / SAMPLE_RATE:.4f}s)"
        )
        print_cue_sheet()
    return target


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Render a headphone vocal recording guide track for Iron Furnace "
            "(output/iron_furnace/guide_vocals.ogg) without modifying master.ogg."
        )
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_GUIDE_OGG_PATH,
        help=f"Output OGG path (default: {DEFAULT_GUIDE_OGG_PATH})",
    )
    parser.add_argument(
        "--cue-sheet",
        action="store_true",
        help="Print the Audacity vocal recording cue sheet and exit without re-rendering.",
    )
    parser.add_argument("--quiet", action="store_true", help="Suppress progress output.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for rendering Iron Furnace vocal guide."""
    args = _parse_args(argv)
    if args.cue_sheet:
        print_cue_sheet()
        return 0
    render_iron_furnace_guide(output_path=args.output, quiet=args.quiet)
    return 0


if __name__ == "__main__":
    sys.exit(main())
