#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright 2026 Dustin Massop
"""Render a headphone vocal recording guide track for Iron Furnace.

Writes output/iron_furnace/guide_vocals.ogg without modifying tracks/iron_furnace/
or its master instrumental render (master.ogg).
"""

from __future__ import annotations

import argparse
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

# Audacity recording cue sheet: (start_bar, end_bar, cue_label, count_in_bar, notes)
VOCAL_CUE_SHEET: tuple[tuple[int, int, str, int | None, str], ...] = (
    (1, 16, "Intro (Silent)", None, "Wait for lone guitar -> Bar 9 full-band slam"),
    (17, 30, "Verse 1A", 16, "C3 -> Eb3 -> D3 -> C3 rhythmic 4-line cadence"),
    (31, 32, "Verse 2-Bar Rest", None, "2-bar silent breath before double-kick escalation"),
    (33, 47, "Verse 1B", None, "C3 -> Eb3 -> D3 -> C3 lines 5-8 (Bar 48 open)"),
    (49, 60, "Chorus 1 (Part A)", 48, "Bold C3 -> Eb3 -> F3 -> Eb3 chanted anthem"),
    (61, 72, "Chorus 1 (Part B)", None, "Repeat bold C3 -> Eb3 -> F3 -> Eb3 chant"),
    (73, 96, "Guitar Solo (Silent)", None, "Guide silent; rest during 24-bar shred solo"),
    (97, 112, "Breakdown (Part I)", 96, "Slow deliberate half-time phrases (C3-F3)"),
    (113, 127, "Breakdown (Part II)", None, "Punchy callout hits w/ guitar chug gaps"),
    (129, 144, "Final Chorus", 128, "Bold C3 -> Eb3 -> F3 -> Eb3 climax chant"),
    (145, 152, "Feedback Outro (Silent)", None, "Guide silent; sustained Drop-C feedback decay"),
)

QUICK_CUE_SUMMARY: str = (
    "00:22 Verse 1A | 00:44 Verse 1B | 01:07 Chorus 1 | "
    "02:14 Breakdown | 02:58 Final Chorus"
)

# ---------------------------------------------------------------------------
# Declarative Vocal Guide Note Phrases: (step_16th_offset, note_name, dur_steps, velocity)
# Comfortable baritone/tenor register: C3 (130.81 Hz) .. F3 (174.61 Hz)
# ---------------------------------------------------------------------------

# Verse 1 (Bars 17-48): Rhythmic C3 -> Eb3 -> D3 -> C3 syllabic cadence (3-bar line + Bar 4 breath)
VERSE_LINE_3BAR: tuple[tuple[int, str, float, float], ...] = (
    # Bar +0: punchy 8th-note thrash delivery C3 -> Eb3 -> D3
    (0, "C3", 1.7, 1.00),
    (2, "C3", 1.7, 0.94),
    (4, "C3", 1.7, 0.96),
    (6, "Eb3", 2.6, 1.04),
    (10, "Eb3", 1.7, 0.96),
    (12, "D3", 2.8, 1.00),
    # Bar +1: answering syllabic push C3 -> Eb3 -> D3
    (16, "C3", 1.7, 0.98),
    (18, "C3", 1.7, 0.94),
    (20, "Eb3", 2.6, 1.04),
    (24, "Eb3", 1.7, 0.96),
    (26, "D3", 1.7, 0.96),
    (28, "D3", 2.8, 1.00),
    # Bar +2: resolving cadence Eb3 -> D3 -> C3 with strong held landing
    (32, "Eb3", 1.7, 1.02),
    (34, "D3", 1.7, 0.98),
    (36, "C3", 1.7, 0.96),
    (38, "D3", 1.7, 0.98),
    (40, "C3", 5.5, 1.05),
)

# Verse 1 Line 4 (Bars 29-30): tight 2-bar closing cadence leaving a clear 2-bar rest (Bars 31-32)
VERSE_LINE_2BAR_CLOSE: tuple[tuple[int, str, float, float], ...] = (
    # Bar +0 (Bar 29)
    (0, "C3", 1.7, 1.00),
    (2, "C3", 1.7, 0.94),
    (4, "C3", 1.7, 0.96),
    (6, "Eb3", 2.6, 1.04),
    (10, "Eb3", 1.7, 0.96),
    (12, "D3", 2.8, 1.00),
    # Bar +1 (Bar 30): firm cadence ending cleanly before the Bars 31-32 rest
    (16, "Eb3", 1.7, 1.02),
    (18, "D3", 1.7, 0.98),
    (20, "C3", 1.7, 0.96),
    (22, "D3", 1.7, 0.98),
    (24, "C3", 6.0, 1.06),
)

# Chorus 1 (Bars 49-60, 61-72) & Final Chorus (Bars 129-144): Bold C3 -> Eb3 -> F3 -> Eb3 chant
CHORUS_PHRASE_4BAR: tuple[tuple[int, str, float, float], ...] = (
    # Bar +0 (C5): bold chanted C3 -> Eb3
    (0, "C3", 5.2, 1.04),
    (6, "C3", 1.7, 0.96),
    (8, "Eb3", 6.2, 1.06),
    # Bar +1 (Ab5): climb Eb3 -> F3
    (16, "Eb3", 5.2, 1.04),
    (22, "Eb3", 1.7, 0.96),
    (24, "F3", 6.2, 1.08),
    # Bar +2 (Bb5): peak F3 -> Eb3
    (32, "F3", 5.2, 1.08),
    (38, "F3", 1.7, 0.98),
    (40, "Eb3", 6.2, 1.06),
    # Bar +3 (Db5 turnaround): bold chanted turnaround Eb3 -> F3 -> Eb3 -> C3
    (48, "Eb3", 3.4, 1.04),
    (52, "F3", 3.4, 1.06),
    (56, "Eb3", 3.4, 1.04),
    (60, "C3", 3.2, 1.02),
)

# Closing 4-bar chorus phrase resolving firmly on C3 with clean breath at bar end
CHORUS_PHRASE_4BAR_CLOSE: tuple[tuple[int, str, float, float], ...] = (
    (0, "C3", 5.2, 1.04),
    (6, "C3", 1.7, 0.96),
    (8, "Eb3", 6.2, 1.06),
    (16, "Eb3", 5.2, 1.04),
    (22, "Eb3", 1.7, 0.96),
    (24, "F3", 6.2, 1.08),
    (32, "F3", 5.2, 1.08),
    (38, "F3", 1.7, 0.98),
    (40, "Eb3", 6.2, 1.06),
    (48, "Eb3", 3.4, 1.04),
    (52, "Eb3", 3.4, 1.02),
    (56, "C3", 6.5, 1.08),
)

# Breakdown Part I (Bars 97-112): Slow, deliberate half-time phrases locked to Beat 1 & Beat 3 snare
BREAKDOWN_SLOW_4BAR: tuple[tuple[int, str, float, float], ...] = (
    # Bar +0: heavy half-time syllables
    (0, "C3", 6.4, 1.04),
    (8, "Eb3", 6.4, 1.06),
    # Bar +1: descending resolution with open room for guitar pinch on steps 14-15
    (16, "D3", 6.0, 1.02),
    (24, "C3", 5.6, 1.04),
    # Bar +2: dramatic lift to F3 on Beat 3 snare slam
    (32, "C3", 6.4, 1.04),
    (40, "F3", 6.4, 1.08),
    # Bar +3: heavy deliberate cadence Eb3 -> D3 -> C3
    (48, "Eb3", 5.2, 1.06),
    (54, "D3", 3.6, 1.02),
    (58, "C3", 4.4, 1.06),
)

# Breakdown Part II (Bars 113-128): Punchy callout hits leaving wide gaps for Drop-C guitar chugs
BREAKDOWN_CALLOUT_4BAR: tuple[tuple[int, str, float, float], ...] = (
    # Bar +0: 3 punchy callout hits -> Beat 4 open gap for chugs
    (0, "C3", 2.4, 1.06),
    (4, "C3", 2.0, 1.00),
    (8, "Eb3", 3.4, 1.08),
    # Bar +1: Beats 1-2 open chug gap -> heavy Beat 3 callout slam -> Beat 4 open gap for pinch
    (24, "F3", 3.4, 1.10),
    # Bar +2: 3 punchy answering callout hits -> Beat 4 open gap for chugs
    (32, "Eb3", 2.4, 1.06),
    (36, "D3", 2.0, 1.02),
    (40, "C3", 3.4, 1.08),
    # Bar +3: single Beat 1 callout impact -> Beats 2-4 completely open for chugs & floor-tom slam
    (48, "C3", 3.2, 1.08),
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


def _place_phrase(
    dest_mono: np.ndarray,
    start_bar_1based: int,
    phrase: tuple[tuple[int, str, float, float], ...],
    *,
    max_bar_1based: int | None = None,
) -> None:
    """Place a tuple of (step_16th_offset, note_name, dur_steps, velocity) into dest_mono."""
    base_sample = bar_to_sample(start_bar_1based - 1)
    max_sample = bar_to_sample(max_bar_1based) if max_bar_1based is not None else dest_mono.shape[0]
    for step_offset, note_name, dur_steps, vel in phrase:
        bar_delta, step_in_bar = divmod(int(step_offset), 16)
        pos = base_sample + bar_delta * SAMPLES_PER_BAR + step_to_sample(step_in_bar)
        if pos >= max_sample:
            continue
        dur_s = min(step_duration_s(dur_steps), max(0.02, (max_sample - pos) / float(SAMPLE_RATE)))
        note_audio = synth_guide_voice_note(
            note_to_freq(note_name),
            dur_s,
            velocity=vel,
            sample_rate=SAMPLE_RATE,
        )
        mix_into(dest_mono, note_audio, pos, gain=1.0)


def build_guide_melody_track(target_dbfs: float = GUIDE_TARGET_DBFS) -> np.ndarray:
    """Build the 152-bar dead-center stereo vocal reference track at target_dbfs."""
    mono = make_mono_buffer(TOTAL_SAMPLES)

    # Verse 1 (Bars 17-48): 8-line verse phrasing with clear 2-bar rest on Bars 31-32
    # Stanza 1: Lines 1-3 (3 bars each + Bar 4 turnaround breath), Line 4 (Bars 29-30) -> Rest 31-32
    for start_bar in (17, 21, 25):
        _place_phrase(mono, start_bar, VERSE_LINE_3BAR, max_bar_1based=start_bar + 3)
    _place_phrase(mono, 29, VERSE_LINE_2BAR_CLOSE, max_bar_1based=30)
    # Bars 31-32: 2-bar silent rest before Stanza 2 (Bar 33)
    # Stanza 2: Lines 5-8 (Bars 33-35, 37-39, 41-43, 45-47; Bar 48 open for Chorus count-in)
    for start_bar in (33, 37, 41, 45):
        _place_phrase(mono, start_bar, VERSE_LINE_3BAR, max_bar_1based=start_bar + 3)

    # Chorus 1 (Bars 49-72): two 12-bar halves (Bars 49-60 and Bars 61-72)
    for half_start in (49, 61):
        _place_phrase(mono, half_start, CHORUS_PHRASE_4BAR, max_bar_1based=half_start + 4)
        _place_phrase(mono, half_start + 4, CHORUS_PHRASE_4BAR, max_bar_1based=half_start + 8)
        _place_phrase(
            mono, half_start + 8, CHORUS_PHRASE_4BAR_CLOSE, max_bar_1based=half_start + 12
        )

    # Silent Solo Rest (Bars 73-96): completely silent

    # Half-Time Breakdown Part I (Bars 97-112): 4 x 4-bar slow deliberate half-time phrases
    for start_bar in (97, 101, 105, 109):
        _place_phrase(mono, start_bar, BREAKDOWN_SLOW_4BAR, max_bar_1based=start_bar + 4)

    # Half-Time Breakdown Part II (Bars 113-128): punchy callouts leaving gaps for guitar chugs
    # Bar 128 stays completely clear for the 4-beat count-in clicks into Final Chorus (Bar 129).
    for start_bar in (113, 117, 121):
        _place_phrase(mono, start_bar, BREAKDOWN_CALLOUT_4BAR, max_bar_1based=start_bar + 4)
    _place_phrase(mono, 125, BREAKDOWN_CALLOUT_4BAR, max_bar_1based=127)

    # Final Chorus (Bars 129-144): same bold chorus guide melody (4 x 4-bar cycles)
    for start_bar in (129, 133, 137):
        _place_phrase(mono, start_bar, CHORUS_PHRASE_4BAR, max_bar_1based=start_bar + 4)
    _place_phrase(mono, 141, CHORUS_PHRASE_4BAR_CLOSE, max_bar_1based=144)

    # Feedback Outro (Bars 145-152): completely silent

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


def format_cue_sheet() -> str:
    """Build a formatted Audacity recording cue sheet with exact bar timestamps and count-ins."""
    width = 118
    lines: list[str] = [
        "",
        "=" * width,
        f"  IRON FURNACE VOCAL RECORDING CUE SHEET  |  {BPM} BPM  |  {TOTAL_BARS} Bars  |  "
        f"Guide: C3-F3 (-6 dBFS)  |  Backing: -6.5 dB gtr",
        f"  Quick Cues: {QUICK_CUE_SUMMARY}",
        "=" * width,
        f"  {'Audacity Time':<19} {'Bars':<9} {'Section':<24} {'Count-In':<20} {'Vocal Guide Cue'}",
        "-" * width,
    ]
    for start_bar, end_bar, label, count_in_bar, cue_notes in VOCAL_CUE_SHEET:
        t0 = _format_audacity_time(bar_to_seconds(start_bar - 1))
        t1 = _format_audacity_time(bar_to_seconds(end_bar))
        if count_in_bar is not None:
            ci_time = _format_audacity_time(bar_to_seconds(count_in_bar - 1))
            ci_str = f"Bar {count_in_bar:>3d} ({ci_time})"
        else:
            ci_str = "-"
        lines.append(
            f"  {t0}-{t1:<10} {start_bar:03d}-{end_bar:03d}   "
            f"{label:<24} {ci_str:<20} {cue_notes}"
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
