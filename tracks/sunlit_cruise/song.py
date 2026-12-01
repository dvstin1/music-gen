# SPDX-License-Identifier: CC-BY-SA-4.0
# Copyright 2026 Dustin Massop
"""Sunlit Cruise: 152-bar (~5:26) 112 BPM warm F Major / D Minor synthwave renderer."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Callable, Optional

import numpy as np

from audio_io import write_ogg
from synth import (
    bus_soft_clip,
    compute_sidechain_envelope,
    drive_ramp,
    effect_dotted_delay,
    effect_stereo_chorus,
    highpass_sweep,
    lowpass_filter,
    lowpass_sweep,
    make_stereo_buffer,
    ping_pong_delay,
    resonant_lowpass,
    soft_clip,
    stereo_reverb_swell,
)
from tracks.sunlit_cruise.config import (
    ARRANGEMENT_MAP_PATH,
    BEATS_PER_BAR,
    BPM,
    MASTER_OGG_PATH,
    OUTPUT_DIR,
    ROOT_NOTE,
    SAMPLE_RATE,
    SAMPLES_PER_BAR,
    SAMPLES_PER_BEAT,
    SCALE,
    TOTAL_BARS,
    TOTAL_DURATION_SECONDS,
    TOTAL_SAMPLES,
    TRACK_ID,
    TRACK_NAMES,
    TRACK_TITLE,
    bar_to_sample,
    bar_to_seconds,
    format_timestamp,
)
from tracks.sunlit_cruise.patterns import (
    arp_runner_loop,
    bell_counter_loop,
    drums_bridge_build,
    drums_bridge_halftime,
    drums_bridge_perc,
    drums_chorus_drive,
    drums_cruise_groove,
    drums_perc_spotlight,
    lead_melody_loop,
    lead_tail_flourish,
    make_80s_tom_turnaround_2beats,
    make_noise_riser_2beats,
    mid_bass_octave,
    poly_chords_loop,
    poly_ear_candy_stabs,
    string_swell_loop,
    sub_bass_octave,
)


@dataclass(frozen=True)
class SectionSpec:
    """Named structural section spanning 1-based inclusive bars [start_bar, end_bar]."""

    name: str
    start_bar: int
    end_bar: int
    knob_focus: str
    description: str


@dataclass(frozen=True)
class TrackBlock:
    """Declarative clip placement and automation over 1-based inclusive bars."""

    start_bar: int
    end_bar: int
    clip: str
    gain_start: float = 1.0
    gain_end: float = 1.0
    lp_sweep: Optional[tuple[float, float]] = None
    resonant_bloom: bool = False


# Exact 152-bar (325.71s / ~05:26 at 112 BPM) dynamic synthwave arrangement arc
SECTIONS: tuple[SectionSpec, ...] = (
    SectionSpec(
        "Sunlit Launch",
        1,
        16,
        "LPF 700->3400 Hz",
        "Immediate upbeat beat + pocket bass + Juno poly opening filter; arp joins Bar 9",
    ),
    SectionSpec(
        "Coastal Cruise",
        17,
        36,
        "Pocket + Turnarounds",
        "Verse 1: unified core hook, syncopated 8th pocket bass, bell answers & 8-bar turnarounds",
    ),
    SectionSpec(
        "Horizon Lift",
        37,
        56,
        "Rolling 16s + Drive",
        "Chorus 1: consonant Dm9 lift, rolling 16th octave bass, warm ~2.8 kHz lead/strings",
    ),
    SectionSpec(
        "Percussion & Arp Groove",
        57,
        76,
        "Staccato + HPF/Rev",
        "Knob Twist 1: staccato bass stabs, perc fills, chord arp/bell trade; HPF + reverb swell",
    ),
    SectionSpec(
        "Golden Hour Bridge",
        77,
        96,
        "Half-Time -> Toms",
        "Bars 77-84 half-time beat-3 reverb snare, Bar 89 driving beat return, Bar 96 80s toms",
    ),
    SectionSpec(
        "Peak Daylight Chorus",
        97,
        120,
        "Rolling 16s + Arp",
        "Chorus 2: rolling 16th bass, warm harmony lead, stereo stabs, sweeping arp & turnarounds",
    ),
    SectionSpec(
        "Live-Looper Relay",
        121,
        136,
        "4-Bar Relay + Rev",
        "4-bar core-motif solo relay (bell -> arp -> lead -> duet) over staccato bass & swells",
    ),
    SectionSpec(
        "Breezy Outro",
        137,
        152,
        "LPF 3600->420 Hz",
        "Progressive live-looper mute-outs every 4 bars + closing low-pass sweep over steady beat",
    ),
)

# 8-bar turnarounds (1-based bar_number, kind) alternating micro-dropouts, 80s toms & noise risers
TURNAROUND_PLAN: tuple[tuple[int, str], ...] = (
    (8, "noise_riser"),
    (16, "tom_fill"),
    (24, "dropout"),
    (32, "tom_fill"),
    (36, "noise_riser"),
    (44, "dropout"),
    (52, "noise_riser"),
    (56, "tom_fill"),
    (64, "tom_fill"),
    (72, "dropout"),
    (104, "dropout"),
    (112, "noise_riser"),
    (120, "tom_fill"),
)


# Declarative 152-bar arrangement grid across all 7 tracks
ARRANGEMENT_GRID: dict[str, tuple[TrackBlock, ...]] = {
    "drums_synthwave": (
        # Bars 1-16: Sunlit Launch (immediate energetic synthwave beat on Bar 1!)
        TrackBlock(1, 16, "drums_cruise_groove", gain_start=0.95, gain_end=1.00),
        # Bars 17-36: Coastal Cruise (Verse 1)
        TrackBlock(17, 36, "drums_cruise_groove", gain_start=1.00, gain_end=1.02),
        # Bars 37-56: Horizon Lift (Chorus 1)
        TrackBlock(37, 56, "drums_chorus_drive", gain_start=1.02, gain_end=1.06),
        # Bars 57-76: Percussion & Arp Groove (Knob Twist 1)
        TrackBlock(57, 76, "drums_perc_spotlight", gain_start=1.04, gain_end=1.08),
        # Bars 77-84: Spacious half-time feel (beat-3 wide reverb snare, no kick!)
        TrackBlock(77, 84, "drums_bridge_halftime", gain_start=0.92, gain_end=0.94),
        # Bars 85-88: Kick-free transition shimmer completing the 12-bar kick dropout
        TrackBlock(85, 88, "drums_bridge_perc", gain_start=0.90, gain_end=0.98),
        # Bars 89-92: Full driving beat locks back in cleanly at Bar 89!
        TrackBlock(
            89,
            92,
            "drums_cruise_groove",
            gain_start=0.82,
            gain_end=0.98,
            lp_sweep=(2000.0, 12000.0),
        ),
        # Bars 93-96: Driving build + classic descending 80s tom fill on Bar 96 beats 1-4
        TrackBlock(93, 96, "drums_bridge_build", gain_start=0.98, gain_end=1.08),
        # Bars 97-120: Peak Daylight Chorus (Chorus 2)
        TrackBlock(97, 120, "drums_chorus_drive", gain_start=1.06, gain_end=1.10),
        # Bars 121-136: Live-Looper Relay
        TrackBlock(121, 136, "drums_perc_spotlight", gain_start=1.02, gain_end=1.04),
        # Bars 137-152: Breezy Outro (steady beat throughout, warm taper in final 4 bars)
        TrackBlock(137, 148, "drums_cruise_groove", gain_start=0.98, gain_end=0.90),
        TrackBlock(
            149,
            152,
            "drums_cruise_groove",
            gain_start=0.88,
            gain_end=0.14,
            lp_sweep=(9500.0, 1200.0),
        ),
    ),
    "synth_bass": (
        # Bars 1-16: Sunlit Launch (tight syncopated 8th-note pocket groove)
        TrackBlock(1, 16, "bass_a_pocket", gain_start=0.92, gain_end=1.00),
        # Bars 17-36: Coastal Cruise / Verse 1 (syncopated 8th-note pocket pattern)
        TrackBlock(17, 36, "bass_a_pocket", gain_start=1.00, gain_end=1.02),
        # Bars 37-56: Horizon Lift / Chorus 1 (energetic rolling 16th-note octave synthwave bass!)
        TrackBlock(37, 56, "bass_b_rolling16", gain_start=1.02, gain_end=1.06),
        # Bars 57-76: Percussion & Arp Groove (punchy staccato bass stabs!)
        TrackBlock(57, 76, "bass_b_staccato", gain_start=1.04, gain_end=1.06),
        # Bars 77-88: Muted during 12-bar Golden Hour kick dropout (half-time + transition)
        # Bars 89-96: Driving pocket bass returns at Bar 89, rising into Chorus 2
        TrackBlock(
            89, 96, "bass_b_pocket", gain_start=0.55, gain_end=1.02, lp_sweep=(380.0, 1250.0)
        ),
        # Bars 97-120: Peak Daylight Chorus / Chorus 2 (energetic rolling 16th-note octave bass!)
        TrackBlock(97, 120, "bass_b_rolling16", gain_start=1.06, gain_end=1.10),
        # Bars 121-136: Live-Looper Relay (punchy staccato bass stabs leaving space for solos)
        TrackBlock(121, 136, "bass_a_staccato", gain_start=1.00, gain_end=1.02),
        # Bars 137-148: Breezy Outro (pocket bass, progressive mute-out at Bar 149)
        TrackBlock(137, 144, "bass_a_pocket", gain_start=0.96, gain_end=0.86),
        TrackBlock(
            145, 148, "bass_a_pocket", gain_start=0.84, gain_end=0.38, lp_sweep=(1100.0, 320.0)
        ),
    ),
    "poly_chords": (
        # Bars 1-16: Sunlit Launch with continuous resonant LP filter opening 700 -> 3400 Hz
        TrackBlock(
            1,
            16,
            "poly_chords_a_launch",
            gain_start=0.76,
            gain_end=0.96,
            lp_sweep=(700.0, 3400.0),
            resonant_bloom=True,
        ),
        # Bars 17-36: Coastal Cruise (smooth sustained harmonic bed under core hook)
        TrackBlock(17, 36, "poly_chords_a", gain_start=0.84, gain_end=0.88),
        # Bars 37-56: Horizon Lift (warm sustained Dm9-Bbmaj7-Fmaj9-Csus4 bed)
        TrackBlock(37, 56, "poly_chords_b", gain_start=0.90, gain_end=0.96),
        # Bars 57-68: Steps out for perc + arp spotlight; rejoins gently Bars 69-76
        TrackBlock(69, 76, "poly_chords_b", gain_start=0.40, gain_end=0.72),
        # Bars 77-88: Muted during first 12 bars of Golden Hour Bridge (strings hold harmony)
        # Bars 89-96: Swells back in at Bar 89 with smooth LPF build sweep into Chorus 2
        TrackBlock(
            89, 92, "poly_chords_b", gain_start=0.45, gain_end=0.76, lp_sweep=(650.0, 1750.0)
        ),
        TrackBlock(
            93,
            96,
            "poly_chords_b",
            gain_start=0.78,
            gain_end=0.98,
            lp_sweep=(700.0, 2900.0),
            resonant_bloom=True,
        ),
        # Bars 97-120: Peak Daylight Chorus (warm sustained bed)
        TrackBlock(97, 120, "poly_chords_b", gain_start=0.92, gain_end=0.98),
        # Bars 121-136: Live-Looper Relay (warm supportive pad bed)
        TrackBlock(121, 136, "poly_chords_a", gain_start=0.74, gain_end=0.74),
        # Bars 137-152: Breezy Outro with smooth closing LP filter sweep 3600 -> 420 Hz
        TrackBlock(
            137,
            152,
            "poly_chords_a_launch",
            gain_start=0.88,
            gain_end=0.05,
            lp_sweep=(3600.0, 420.0),
        ),
    ),
    "arp_runner": (
        # Bars 9-16: Chord-locked 16th arp fades in halfway through Sunlit Launch
        TrackBlock(
            9, 16, "arp_a_full", gain_start=0.16, gain_end=0.80, lp_sweep=(900.0, 3000.0)
        ),
        # Bars 17-36: Weaves out cleanly during Verse 1 to leave space for core hook & bell answers
        # Bars 37-56: Rejoins at half-gain in Horizon Lift (Chorus 1)
        TrackBlock(37, 56, "arp_b_full", gain_start=0.46, gain_end=0.54),
        # Bars 57-76: Knob Twist 1 spotlight trading cleanly with bell_counter
        TrackBlock(57, 76, "arp_b_trade", gain_start=0.90, gain_end=0.96),
        # Bars 77-92: Muted in Golden Hour Bridge
        # Bars 93-96: Smooth LPF filter sweep build accompanying Bar 96 descending tom fill
        TrackBlock(
            93, 96, "arp_b_full", gain_start=0.35, gain_end=0.90, lp_sweep=(700.0, 3000.0)
        ),
        # Bars 97-120: Peak Daylight Chorus with sweeping chord-locked filter automation
        TrackBlock(
            97, 104, "arp_b_full", gain_start=0.78, gain_end=0.88, lp_sweep=(900.0, 3200.0)
        ),
        TrackBlock(
            105, 112, "arp_b_full", gain_start=0.88, gain_end=0.80, lp_sweep=(3200.0, 900.0)
        ),
        TrackBlock(
            113, 120, "arp_b_full", gain_start=0.80, gain_end=0.92, lp_sweep=(900.0, 3200.0)
        ),
        # Bars 125-128 & 133-136: Live-Looper Relay solo spotlight + duet handoff
        TrackBlock(
            125, 128, "arp_a_relay", gain_start=0.94, gain_end=1.00, lp_sweep=(1000.0, 3200.0)
        ),
        TrackBlock(133, 136, "arp_a_full", gain_start=0.64, gain_end=0.72),
        # Bars 137-144: Breezy Outro (mutes out at Bar 145)
        TrackBlock(
            137, 144, "arp_a_full", gain_start=0.66, gain_end=0.18, lp_sweep=(3000.0, 820.0)
        ),
    ),
    "lead_melody": (
        # Bars 17-36: Coastal Cruise (Verse 1) unified 4-bar core hook
        TrackBlock(17, 36, "lead_verse", gain_start=0.94, gain_end=1.00),
        # Bars 37-56: Horizon Lift (Chorus 1) consonant Dm9 lift + warm mid-register core hook
        TrackBlock(37, 56, "lead_chorus", gain_start=1.00, gain_end=1.04),
        # Bars 57-76: Weaves out cleanly for Knob Twist 1
        # Bars 81-92: Golden Hour Bridge echoing core-motif fragments
        TrackBlock(81, 92, "lead_bridge_echo", gain_start=0.72, gain_end=0.86),
        # Bars 97-120: Peak Daylight Chorus with warm soulful mid-register harmony
        TrackBlock(97, 120, "lead_chorus_warm", gain_start=1.00, gain_end=1.06),
        # Bars 129-132: Live-Looper Relay 4-bar core-motif solo spotlight
        TrackBlock(129, 132, "lead_relay_solo", gain_start=0.98, gain_end=1.04),
        # Bars 137-152: Muted cleanly at Outro entry (Bar 137)
    ),
    "bell_counter": (
        # Bars 17-36: Coastal Cruise structured 2-3 note answers strictly inside bar 2 & 4 rests
        TrackBlock(17, 36, "bell_a_answer", gain_start=0.78, gain_end=0.88),
        # Bars 37-56: Steps out during Chorus 1 so 4 layers breathe cleanly
        # Bars 57-76: Knob Twist 1 core-motif trade with arp_runner
        TrackBlock(57, 76, "bell_b_trade", gain_start=0.90, gain_end=0.98),
        # Bars 77-92: Golden Hour Bridge clean, predictable chord-tone ostinato pulse
        TrackBlock(77, 92, "bell_b_bridge", gain_start=0.80, gain_end=0.88),
        # Bars 109-120: Peak Daylight Chorus final 12-bar structured rest answers
        TrackBlock(109, 120, "bell_b_answer", gain_start=0.58, gain_end=0.74),
        # Bars 121-124 & 133-136: Live-Looper Relay core-motif solo + closing duet handoff
        TrackBlock(121, 124, "bell_a_relay", gain_start=0.96, gain_end=1.00),
        TrackBlock(133, 136, "bell_a_answer", gain_start=0.84, gain_end=0.88),
        # Bars 137-140: Breezy Outro first 4 bars, then mutes out at Bar 141
        TrackBlock(137, 140, "bell_a_answer", gain_start=0.72, gain_end=0.22),
    ),
    "string_swell": (
        # Bars 37-56: Horizon Lift (Chorus 1) warm soulful mid-register strings
        TrackBlock(37, 56, "strings_b", gain_start=0.45, gain_end=0.92, lp_sweep=(1100.0, 2600.0)),
        # Bars 57-76: Weaves out cleanly for Knob Twist 1
        # Bars 77-96: Golden Hour Bridge warm harmonic bed + smooth LPF build into Chorus 2
        TrackBlock(77, 92, "strings_b", gain_start=0.88, gain_end=0.94, lp_sweep=(1100.0, 2300.0)),
        TrackBlock(93, 96, "strings_b", gain_start=0.94, gain_end=1.02, lp_sweep=(850.0, 2750.0)),
        # Bars 97-120: Peak Daylight Chorus warm mid-register harmonic lift
        TrackBlock(97, 120, "strings_b", gain_start=0.90, gain_end=0.98),
        # Bars 121-152: Weaves out cleanly for Live-Looper Relay & Breezy Outro
    ),
}


# Mix balance gains (percussion-forward, dynamic octave bass, cohesive melodic clarity)
TRACK_MIX_GAINS: dict[str, float] = {
    "drums_synthwave": 0.95,
    "synth_bass": 0.78,
    "poly_chords": 1.55,
    "arp_runner": 2.05,
    "lead_melody": 1.28,
    "bell_counter": 0.94,
    "string_swell": 1.60,
}

# Documented knob-twisting automations exported to arrangement_map.json
KNOB_AUTOMATIONS: tuple[dict[str, object], ...] = (
    {
        "name": "Sunlit Launch Resonant LPF Open",
        "effect": "lowpass_sweep",
        "target": "poly_chords",
        "start_bar": 1,
        "end_bar": 16,
        "range": "700 Hz -> 3400 Hz",
    },
    {
        "name": "Horizon Lift Analog Drive & Chorus Bloom",
        "effect": "drive_ramp",
        "target": "melodic_bus",
        "start_bar": 37,
        "end_bar": 56,
        "range": "1.0x -> 2.1x + chorus shimmer (~2.8 kHz warm ceiling)",
    },
    {
        "name": "Knob Twist 1 High-Pass Arch",
        "effect": "highpass_sweep",
        "target": "melodic_bus",
        "start_bar": 57,
        "end_bar": 76,
        "range": "80 Hz -> 1100 Hz -> 80 Hz",
    },
    {
        "name": "Knob Twist 1 Reverb Wash",
        "effect": "stereo_reverb_swell",
        "target": "melodic_bus",
        "start_bar": 57,
        "end_bar": 76,
        "range": "wet 0.18 -> 0.58",
    },
    {
        "name": "Golden Hour Bridge Half-Time -> Driving Build & Bar 96 Toms",
        "effect": "lowpass_sweep",
        "target": "drums_synthwave, poly_chords, arp_runner, string_swell",
        "start_bar": 77,
        "end_bar": 96,
        "range": "Half-time beat-3 reverb snare -> Bar 89 beat -> Bar 96 80s toms",
    },
    {
        "name": "Peak Daylight Arp Filter Wave",
        "effect": "lowpass_sweep",
        "target": "arp_runner",
        "start_bar": 97,
        "end_bar": 120,
        "range": "900 Hz <-> 3200 Hz (~2.8 kHz warm lead/string ceiling)",
    },
    {
        "name": "Live-Looper Relay Reverb Swells",
        "effect": "stereo_reverb_swell",
        "target": "melodic_bus",
        "start_bar": 121,
        "end_bar": 136,
        "range": "4-bar rhythmic swells 0.16 -> 0.48",
    },
    {
        "name": "Breezy Outro Closing LPF Sweep",
        "effect": "lowpass_sweep",
        "target": "poly_chords",
        "start_bar": 137,
        "end_bar": 152,
        "range": "3600 Hz -> 420 Hz",
    },
)


def _build_clip_library() -> dict[str, np.ndarray]:
    """Synthesize and cache every reusable 4-bar loop clip once per render."""
    sub_a_p = sub_bass_octave(bars=4, prog="a", style="pocket")
    sub_a_s = sub_bass_octave(bars=4, prog="a", style="staccato")
    sub_b_p = sub_bass_octave(bars=4, prog="b", style="pocket")
    sub_b_r = sub_bass_octave(bars=4, prog="b", style="rolling16")
    sub_b_s = sub_bass_octave(bars=4, prog="b", style="staccato")

    mid_a_p = mid_bass_octave(bars=4, prog="a", style="pocket")
    mid_a_s = mid_bass_octave(bars=4, prog="a", style="staccato")
    mid_b_p = mid_bass_octave(bars=4, prog="b", style="pocket")
    mid_b_r = mid_bass_octave(bars=4, prog="b", style="rolling16")
    mid_b_s = mid_bass_octave(bars=4, prog="b", style="staccato")

    builders: dict[str, Callable[[], np.ndarray]] = {
        "drums_cruise_groove": lambda: drums_cruise_groove(bars=4),
        "drums_chorus_drive": lambda: drums_chorus_drive(bars=4),
        "drums_perc_spotlight": lambda: drums_perc_spotlight(bars=4),
        "drums_bridge_halftime": lambda: drums_bridge_halftime(bars=4),
        "drums_bridge_perc": lambda: drums_bridge_perc(bars=4),
        "drums_bridge_build": lambda: drums_bridge_build(bars=4),
        "bass_a_pocket": lambda: bus_soft_clip(
            sub_a_p, mid_a_p, sub_gain=1.15, mid_gain=0.45, drive=1.45
        ),
        "bass_a_staccato": lambda: bus_soft_clip(
            sub_a_s, mid_a_s, sub_gain=1.18, mid_gain=0.48, drive=1.58
        ),
        "bass_b_pocket": lambda: bus_soft_clip(
            sub_b_p, mid_b_p, sub_gain=1.15, mid_gain=0.45, drive=1.48
        ),
        "bass_b_rolling16": lambda: bus_soft_clip(
            sub_b_r, mid_b_r, sub_gain=1.18, mid_gain=0.50, drive=1.68
        ),
        "bass_b_staccato": lambda: bus_soft_clip(
            sub_b_s, mid_b_s, sub_gain=1.18, mid_gain=0.50, drive=1.62
        ),
        "poly_chords_a_launch": lambda: poly_chords_loop(bars=4, prog="a", stabs=True),
        "poly_chords_a": lambda: poly_chords_loop(bars=4, prog="a", stabs=False),
        "poly_chords_b": lambda: poly_chords_loop(bars=4, prog="b", stabs=False),
        "arp_a_full": lambda: arp_runner_loop(bars=4, prog="a", mode="full"),
        "arp_a_relay": lambda: arp_runner_loop(bars=4, prog="a", mode="relay"),
        "arp_b_full": lambda: arp_runner_loop(bars=4, prog="b", mode="full"),
        "arp_b_trade": lambda: arp_runner_loop(bars=4, prog="b", mode="trade"),
        "lead_verse": lambda: lead_melody_loop(bars=4, variant="verse"),
        "lead_chorus": lambda: lead_melody_loop(bars=4, variant="chorus"),
        "lead_chorus_warm": lambda: lead_melody_loop(bars=4, variant="chorus_warm"),
        "lead_bridge_echo": lambda: lead_melody_loop(bars=4, variant="bridge_echo"),
        "lead_relay_solo": lambda: lead_melody_loop(bars=4, variant="relay_solo"),
        "bell_a_answer": lambda: bell_counter_loop(bars=4, prog="a", mode="answer"),
        "bell_a_relay": lambda: bell_counter_loop(bars=4, prog="a", mode="relay"),
        "bell_b_answer": lambda: bell_counter_loop(bars=4, prog="b", mode="answer"),
        "bell_b_trade": lambda: bell_counter_loop(bars=4, prog="b", mode="trade"),
        "bell_b_bridge": lambda: bell_counter_loop(bars=4, prog="b", mode="bridge"),
        "strings_b": lambda: string_swell_loop(bars=4, prog="b"),
    }
    return {name: fn() for name, fn in builders.items()}


def section_for_bar(bar_number: int) -> SectionSpec:
    """Return the SectionSpec containing a 1-based bar number."""
    for sec in SECTIONS:
        if sec.start_bar <= bar_number <= sec.end_bar:
            return sec
    return SECTIONS[-1]


def _tile_clip(clip: np.ndarray, target_samples: int) -> np.ndarray:
    """Tile a loop clip to exact integer target_samples without phase drift."""
    c_len = clip.shape[0]
    if c_len <= 0 or target_samples <= 0:
        return make_stereo_buffer(target_samples)
    reps = (target_samples + c_len - 1) // c_len
    return np.tile(clip, (reps, 1))[:target_samples].astype(np.float32, copy=True)


def _render_block(block: TrackBlock, clip_lib: dict[str, np.ndarray]) -> np.ndarray:
    """Render a TrackBlock with exact linear gain automation & optional resonant LP sweep."""
    num_bars = block.end_bar - block.start_bar + 1
    n = num_bars * SAMPLES_PER_BAR
    seg = _tile_clip(clip_lib[block.clip], n)

    if block.lp_sweep is not None:
        f0, f1 = block.lp_sweep
        swept = lowpass_sweep(seg, f0, f1, order=4, sample_rate=SAMPLE_RATE)
        if block.resonant_bloom:
            res_mid = resonant_lowpass(
                seg, cutoff_hz=float(np.sqrt(f0 * f1)), resonance=0.36, sample_rate=SAMPLE_RATE
            )
            seg = (swept * np.float32(0.84) + res_mid * np.float32(0.16)).astype(np.float32)
        else:
            seg = swept

    if abs(block.gain_start - block.gain_end) > 1e-6:
        ramp = np.linspace(block.gain_start, block.gain_end, n, dtype=np.float32)[:, np.newaxis]
        seg *= ramp
    elif abs(block.gain_start - 1.0) > 1e-6:
        seg *= np.float32(block.gain_start)

    edge = min(n // 4, int(0.005 * SAMPLE_RATE))
    if edge > 1:
        fade = np.linspace(0.0, 1.0, edge, dtype=np.float32)[:, np.newaxis]
        seg[:edge] *= fade
        seg[-edge:] *= fade[::-1]

    return seg


def _apply_turnarounds_and_ear_candy(tracks: dict[str, np.ndarray]) -> None:
    """Inject 8-bar turnarounds (micro-dropouts, 80s toms, noise risers) & stereo ear candy."""
    drums = tracks["drums_synthwave"]
    bass = tracks["synth_bass"]
    tom_2b = make_80s_tom_turnaround_2beats()
    riser_2b = make_noise_riser_2beats(seed=8080)
    fade_n = max(4, int(0.006 * SAMPLE_RATE))

    for bar_num, kind in TURNAROUND_PLAN:
        bar_s0 = bar_to_sample(bar_num - 1)
        beat3_s0 = bar_s0 + SAMPLES_PER_BEAT * 2
        beat4_s0 = bar_s0 + SAMPLES_PER_BEAT * 3
        bar_s1 = min(TOTAL_SAMPLES, bar_s0 + SAMPLES_PER_BAR)

        if kind == "dropout":
            # 1-beat dramatic drum + bass micro-dropout on beat 4 (steps 12-15)
            for buf in (drums, bass):
                fo0 = max(bar_s0, beat4_s0 - fade_n)
                if beat4_s0 > fo0:
                    ramp_dn = np.linspace(1.0, 0.0, beat4_s0 - fo0, dtype=np.float32)[:, np.newaxis]
                    buf[fo0:beat4_s0] *= ramp_dn
                buf[beat4_s0:bar_s1] = 0.0
                fi1 = min(TOTAL_SAMPLES, bar_s1 + fade_n)
                if fi1 > bar_s1:
                    ramp_up = np.linspace(0.0, 1.0, fi1 - bar_s1, dtype=np.float32)[:, np.newaxis]
                    buf[bar_s1:fi1] *= ramp_up
        elif kind == "tom_fill":
            # Crisp 2-beat 80s descending tom-tom turnaround across beats 3-4
            span = min(tom_2b.shape[0], bar_s1 - beat3_s0)
            drums[beat3_s0 : beat3_s0 + span] *= np.float32(0.35)
            drums[beat3_s0 : beat3_s0 + span] += tom_2b[:span] * np.float32(0.95)
        elif kind == "noise_riser":
            # Filtered stereo noise + shaker swell lifting into the next downbeat
            span = min(riser_2b.shape[0], bar_s1 - beat3_s0)
            drums[beat3_s0 : beat3_s0 + span] += riser_2b[:span] * np.float32(0.88)

    # Stereo-panned brassy poly-stabs in alternating 4-bar phrase gaps
    stabs_a = poly_ear_candy_stabs(bars=4, prog="a")
    stabs_b = poly_ear_candy_stabs(bars=4, prog="b")
    for sb, eb, stab_clip, g_val in (
        (25, 36, stabs_a, 0.42),
        (45, 56, stabs_b, 0.48),
        (105, 120, stabs_b, 0.50),
        (121, 136, stabs_a, 0.44),
    ):
        s0 = bar_to_sample(sb - 1)
        s1 = min(TOTAL_SAMPLES, bar_to_sample(eb))
        tracks["poly_chords"][s0:s1] += _tile_clip(stab_clip, s1 - s0) * np.float32(g_val)

    # Subtle pitch-bent lead tail flourishes in empty phrase-end gaps (pre-delay!)
    fl_a = lead_tail_flourish(prog="a")
    fl_b = lead_tail_flourish(prog="b")
    for b_num, fl_clip in (
        (20, fl_a),
        (28, fl_a),
        (40, fl_b),
        (48, fl_b),
        (100, fl_b),
        (108, fl_b),
        (116, fl_b),
    ):
        s0 = bar_to_sample(b_num - 1)
        s1 = min(TOTAL_SAMPLES, s0 + SAMPLES_PER_BAR)
        tracks["lead_melody"][s0:s1] += fl_clip[: s1 - s0] * np.float32(0.65)


def _crossfade_replace(
    dest: np.ndarray,
    s0: int,
    s1: int,
    processed: np.ndarray,
    xf_ms: float = 24.0,
) -> None:
    """Replace dest[s0:s1] with processed audio using smooth cosine crossfades at boundaries."""
    seg_len = s1 - s0
    if seg_len <= 0:
        return
    xf = min(seg_len // 4, max(2, int((xf_ms / 1000.0) * SAMPLE_RATE)))
    orig = dest[s0:s1].copy()
    out = processed[:seg_len].copy()
    if xf > 1:
        w = (0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, xf, dtype=np.float32))))[:, np.newaxis]
        out[:xf] = orig[:xf] * (1.0 - w) + out[:xf] * w
        out[-xf:] = out[-xf:] * (1.0 - w) + orig[-xf:] * w
    dest[s0:s1] = out


def _apply_melodic_knob_automations(melodic_bus: np.ndarray) -> np.ndarray:
    """Apply continuous knob-twisting FX across the melodic bus (drive, chorus, HPF, reverb)."""
    out = melodic_bus.copy()

    # 1) Horizon Lift (Bars 37-56): warm drive_ramp (1.0 -> 2.1) + mellow 2.8 kHz LP + chorus
    c1_s0, c1_s1 = bar_to_sample(36), bar_to_sample(56)
    c1_len = c1_s1 - c1_s0
    c1_drive = np.linspace(1.0, 2.1, c1_len, dtype=np.float32)
    c1_proc = drive_ramp(out[c1_s0:c1_s1], c1_drive, sample_rate=SAMPLE_RATE)
    c1_warm = lowpass_filter(c1_proc, cutoff_hz=2800.0, order=2, sample_rate=SAMPLE_RATE)
    c1_shimmer = effect_stereo_chorus(
        c1_warm, rate=0.68, depth_ms=3.8, mix=0.34, sample_rate=SAMPLE_RATE
    )
    _crossfade_replace(out, c1_s0, c1_s1, c1_shimmer, xf_ms=30.0)

    # 2) Peak Daylight Chorus (Bars 97-120): warm drive_ramp (1.3 -> 2.0) + 2.8 kHz LP + chorus
    c2_s0, c2_s1 = bar_to_sample(96), bar_to_sample(120)
    c2_len = c2_s1 - c2_s0
    c2_drive = np.linspace(1.3, 2.0, c2_len, dtype=np.float32)
    c2_proc = drive_ramp(out[c2_s0:c2_s1], c2_drive, sample_rate=SAMPLE_RATE)
    c2_warm = lowpass_filter(c2_proc, cutoff_hz=2800.0, order=2, sample_rate=SAMPLE_RATE)
    c2_shimmer = effect_stereo_chorus(
        c2_warm, rate=0.72, depth_ms=4.0, mix=0.36, sample_rate=SAMPLE_RATE
    )
    _crossfade_replace(out, c2_s0, c2_s1, c2_shimmer, xf_ms=30.0)

    # 3) Knob Twist 1 (Bars 57-76): highpass_sweep (80 Hz -> 1100 Hz -> 80 Hz)
    hp_s0, hp_s1 = bar_to_sample(56), bar_to_sample(76)
    hp_len = hp_s1 - hp_s0
    u_hp = np.linspace(0.0, 1.0, hp_len, dtype=np.float64)
    arch_hp = 0.5 * (1.0 - np.cos(2.0 * np.pi * u_hp))
    hp_curve = 80.0 * ((1100.0 / 80.0) ** arch_hp)
    hp_proc = highpass_sweep(out[hp_s0:hp_s1], hp_curve, order=3, sample_rate=SAMPLE_RATE)
    _crossfade_replace(out, hp_s0, hp_s1, hp_proc, xf_ms=35.0)

    # 4) Continuous stereo_reverb_swell across Knob Twist 1, Golden Hour Bridge, & Relay
    win1_s0, win1_s1 = bar_to_sample(56), bar_to_sample(98)
    w1_len = win1_s1 - win1_s0
    wet1 = np.full(w1_len, 0.16, dtype=np.float32)
    kt_len = bar_to_sample(76) - win1_s0
    u_kt = np.linspace(0.0, 1.0, kt_len, dtype=np.float64)
    arch_kt = 0.5 * (1.0 - np.cos(2.0 * np.pi * u_kt))
    wet1[:kt_len] = (0.18 + 0.40 * arch_kt).astype(np.float32)
    br_s0 = kt_len
    br_s1 = bar_to_sample(92) - win1_s0
    u_br = np.linspace(0.0, 1.0, br_s1 - br_s0, dtype=np.float64)
    wet1[br_s0:br_s1] = (0.22 + 0.20 * np.sin(np.pi * u_br)).astype(np.float32)
    bd_s1 = bar_to_sample(96) - win1_s0
    wet1[br_s1:bd_s1] = np.linspace(0.22, 0.10, bd_s1 - br_s1, dtype=np.float32)
    rv1 = stereo_reverb_swell(
        out[win1_s0:win1_s1], wet_curve=wet1, feedback=0.78, damp=0.42, sample_rate=SAMPLE_RATE
    )
    _crossfade_replace(out, win1_s0, win1_s1, rv1, xf_ms=40.0)

    win2_s0, win2_s1 = bar_to_sample(120), TOTAL_SAMPLES
    w2_len = win2_s1 - win2_s0
    wet2 = np.full(w2_len, 0.18, dtype=np.float32)
    relay_len = bar_to_sample(136) - win2_s0
    u_rel = np.linspace(0.0, 4.0, relay_len, dtype=np.float64)
    phase_4 = u_rel % 1.0
    swell_4 = np.power(np.sin(np.pi * phase_4), 2.0)
    wet2[:relay_len] = (0.16 + 0.32 * swell_4).astype(np.float32)
    wet2[relay_len:] = np.linspace(0.18, 0.34, w2_len - relay_len, dtype=np.float32)
    rv2 = stereo_reverb_swell(
        out[win2_s0:win2_s1], wet_curve=wet2, feedback=0.76, damp=0.40, sample_rate=SAMPLE_RATE
    )
    _crossfade_replace(out, win2_s0, win2_s1, rv2, xf_ms=40.0)

    return out


def apply_master_bus(
    drums_buf: np.ndarray,
    bass_buf: np.ndarray,
    melodic_bus: np.ndarray,
    target_dbfs: float = -1.0,
) -> tuple[np.ndarray, float]:
    """Combine percussion, bass, and automated melodic bus with warm glue & -1.0 dBFS norm."""
    mix = (
        drums_buf * np.float32(TRACK_MIX_GAINS["drums_synthwave"])
        + bass_buf * np.float32(TRACK_MIX_GAINS["synth_bass"])
        + melodic_bus
    )

    headroom = mix * np.float32(0.54)

    block = 1024
    num_blocks = max(1, headroom.shape[0] // block)
    trimmed = headroom[: num_blocks * block].reshape(num_blocks, block, 2)
    rms = np.sqrt(np.mean(trimmed * trimmed, axis=(1, 2)) + 1e-9)
    threshold = 0.27
    ratio = 2.1
    comp_gain = np.where(
        rms > threshold,
        (threshold + (rms - threshold) / ratio) / rms,
        1.0,
    ).astype(np.float32)
    gain_curve = np.repeat(comp_gain, block)
    if gain_curve.shape[0] < headroom.shape[0]:
        pad = headroom.shape[0] - gain_curve.shape[0]
        gain_curve = np.concatenate((gain_curve, np.full(pad, comp_gain[-1], dtype=np.float32)))

    glued = soft_clip(headroom * gain_curve[:, np.newaxis], drive=1.24)
    target_peak = 10.0 ** (target_dbfs / 20.0)
    peak = float(np.max(np.abs(glued)))
    norm_scale = target_peak / peak if peak > 1e-9 else 1.0
    master = (glued * np.float32(norm_scale)).astype(np.float32)
    return master, norm_scale


def build_arrangement_map() -> dict:
    """Build declarative bar-to-timestamp and live-looper track map for player.py."""
    sections_meta = [
        {
            "name": sec.name,
            "start_bar": sec.start_bar,
            "end_bar": sec.end_bar,
            "start_sec": round(bar_to_seconds(sec.start_bar - 1), 4),
            "end_sec": round(bar_to_seconds(sec.end_bar), 4),
            "start_time": format_timestamp(bar_to_seconds(sec.start_bar - 1)),
            "end_time": format_timestamp(bar_to_seconds(sec.end_bar)),
            "knob_focus": sec.knob_focus,
            "description": sec.description,
        }
        for sec in SECTIONS
    ]

    bars_meta: list[dict] = []
    for bar_num in range(1, TOTAL_BARS + 1):
        sec = section_for_bar(bar_num)
        s0 = bar_to_sample(bar_num - 1)
        s1 = bar_to_sample(bar_num)
        t0 = s0 / float(SAMPLE_RATE)
        t1 = s1 / float(SAMPLE_RATE)

        track_states: dict[str, dict] = {}
        for t_name in TRACK_NAMES:
            blk: Optional[TrackBlock] = None
            for cand in ARRANGEMENT_GRID[t_name]:
                if cand.start_bar <= bar_num <= cand.end_bar:
                    blk = cand
                    break

            if blk is None:
                track_states[t_name] = {
                    "active": False,
                    "clip": None,
                    "gain": 0.0,
                    "gain_start": 0.0,
                    "gain_end": 0.0,
                    "lp_cutoff_hz": None,
                }
            else:
                span = max(1, blk.end_bar - blk.start_bar + 1)
                idx = bar_num - blk.start_bar
                f0 = idx / float(span)
                f1 = (idx + 1) / float(span)
                g0 = blk.gain_start + (blk.gain_end - blk.gain_start) * f0
                g1 = blk.gain_start + (blk.gain_end - blk.gain_start) * f1
                lp_hz: Optional[float] = None
                if blk.lp_sweep is not None:
                    c0, c1 = blk.lp_sweep
                    lp_hz = round(c0 * ((c1 / c0) ** ((idx + 0.5) / float(span))), 1)
                track_states[t_name] = {
                    "active": True,
                    "clip": blk.clip,
                    "gain": round(0.5 * (g0 + g1), 3),
                    "gain_start": round(g0, 3),
                    "gain_end": round(g1, 3),
                    "lp_cutoff_hz": lp_hz,
                }

        bars_meta.append(
            {
                "bar": bar_num,
                "section": sec.name,
                "start_sample": s0,
                "end_sample": s1,
                "start_sec": round(t0, 4),
                "end_sec": round(t1, 4),
                "start_time": format_timestamp(t0),
                "tracks": track_states,
            }
        )

    return {
        "track_name": TRACK_ID,
        "title": TRACK_TITLE,
        "audio_file": MASTER_OGG_PATH.name,
        "unit_label": "BAR",
        "bpm_display": f"{BPM} BPM",
        "sample_rate": SAMPLE_RATE,
        "bpm": BPM,
        "beats_per_bar": BEATS_PER_BAR,
        "total_bars": TOTAL_BARS,
        "samples_per_beat": SAMPLES_PER_BEAT,
        "samples_per_bar": SAMPLES_PER_BAR,
        "total_samples": TOTAL_SAMPLES,
        "duration_seconds": round(TOTAL_DURATION_SECONDS, 4),
        "duration_formatted": format_timestamp(round(TOTAL_DURATION_SECONDS)),
        "root_note": ROOT_NOTE,
        "scale": SCALE,
        "tracks": list(TRACK_NAMES),
        "sections": sections_meta,
        "knob_automations": list(KNOB_AUTOMATIONS),
        "turnarounds": [{"bar": b, "kind": k} for b, k in TURNAROUND_PLAN],
        "bars": bars_meta,
    }


def print_summary_table(arrangement_map: dict) -> None:
    """Print a concise Bar-to-Timestamp summary table to stdout."""
    print()
    print("=" * 110)
    print(
        f"  SUNLIT CRUISE RENDER COMPLETE  |  "
        f"{BPM} BPM  |  {ROOT_NOTE} Major / D Minor  |  "
        f"{TOTAL_BARS} Bars ({arrangement_map['duration_formatted']} / "
        f"{arrangement_map['duration_seconds']:.2f}s)"
    )
    print("=" * 110)
    print(f"  {'Bars':<10} {'Time':<13} {'Section':<24} {'Knob Focus':<22} {'Active Tracks'}")
    print("-" * 110)
    bars = arrangement_map["bars"]
    for sec in arrangement_map["sections"]:
        sb, eb = sec["start_bar"], sec["end_bar"]
        active = [
            t
            for t in TRACK_NAMES
            if any(bars[b - 1]["tracks"][t]["active"] for b in range(sb, eb + 1))
        ]
        print(
            f"  {sb:03d}-{eb:03d}    {sec['start_time']}-{sec['end_time']:<7} "
            f"{sec['name']:<24} {sec['knob_focus']:<22} {', '.join(active)}"
        )
    print("=" * 110)
    print()


def render_track(
    output_dir: Path = OUTPUT_DIR,
    export_stems: bool = False,
    quiet: bool = False,
) -> dict:
    """Render the full 152-bar (~5:26) Sunlit Cruise track + arrangement_map.json."""
    output_dir.mkdir(parents=True, exist_ok=True)

    if not quiet:
        print(f"Rendering {TRACK_TITLE} ({TOTAL_BARS} bars @ {BPM} BPM, F Major / D Minor)...")
        print("  Synthesizing dynamic drums, 3-style octave bass, and 5 unified melodic layers...")
    clip_lib = _build_clip_library()

    if not quiet:
        print(f"  Arranging {TOTAL_BARS} bars across {len(TRACK_NAMES)} live-looper tracks...")
    tracks: dict[str, np.ndarray] = {
        name: make_stereo_buffer(TOTAL_SAMPLES) for name in TRACK_NAMES
    }

    for t_name in TRACK_NAMES:
        t_buf = tracks[t_name]
        for blk in ARRANGEMENT_GRID[t_name]:
            s0 = bar_to_sample(blk.start_bar - 1)
            seg = _render_block(blk, clip_lib)
            s1 = min(TOTAL_SAMPLES, s0 + seg.shape[0])
            t_buf[s0:s1] += seg[: s1 - s0]

    # Inject 8-bar turnarounds (dropouts, 80s toms, noise risers), stereo stabs & lead flourishes
    if not quiet:
        print("  Applying 8-bar turnarounds, micro-dropouts, stereo stabs & lead flourishes...")
    _apply_turnarounds_and_ear_candy(tracks)

    # Track-level signature delays: warm ping_pong_delay on lead_melody, dotted delay on bell
    if not quiet:
        print("  Applying ping-pong delay (lead), dotted delay (bell), and sidechain ducking...")
    dotted_8th_samples = int(round(SAMPLES_PER_BEAT * 0.75))
    lead_main_dly = ping_pong_delay(
        tracks["lead_melody"],
        delay_samples=dotted_8th_samples,
        feedback=0.38,
        mix=0.28,
        damp_hz=2800.0,
        num_taps=6,
        sample_rate=SAMPLE_RATE,
    )
    br_s0, br_s1 = bar_to_sample(76), bar_to_sample(96)
    lead_bridge_dly = ping_pong_delay(
        tracks["lead_melody"][br_s0:br_s1],
        delay_samples=dotted_8th_samples,
        feedback=0.52,
        mix=0.44,
        damp_hz=2400.0,
        num_taps=8,
        sample_rate=SAMPLE_RATE,
    )
    _crossfade_replace(lead_main_dly, br_s0, br_s1, lead_bridge_dly, xf_ms=30.0)
    tracks["lead_melody"] = lead_main_dly

    tracks["bell_counter"] = effect_dotted_delay(
        tracks["bell_counter"],
        bpm=BPM,
        mix=0.26,
        feedback=0.34,
        cutoff_hz=2600.0,
        sample_rate=SAMPLE_RATE,
    )

    # Kick/snare sidechain ducking (suppress trigger during 12-bar kick dropout Bars 77-88)
    sc_trigger = tracks["drums_synthwave"].copy()
    sc_trigger[bar_to_sample(76) : bar_to_sample(88)] = 0.0
    sc_bass = compute_sidechain_envelope(
        sc_trigger,
        duck_depth=0.46,
        release_ms=95.0,
        lowpass_hz=260.0,
        sample_rate=SAMPLE_RATE,
    )
    sc_pads = compute_sidechain_envelope(
        sc_trigger,
        duck_depth=0.22,
        release_ms=105.0,
        lowpass_hz=260.0,
        sample_rate=SAMPLE_RATE,
    )
    tracks["synth_bass"] *= sc_bass[:, np.newaxis]
    tracks["poly_chords"] *= sc_pads[:, np.newaxis]
    tracks["string_swell"] *= sc_pads[:, np.newaxis]

    # Sum the 5 melodic tracks into a cohesive melodic bus for knob-twisting automations
    if not quiet:
        print("  Applying knob-twisting automations (drive, HPF sweep, stereo_reverb_swell)...")
    melodic_names = ("poly_chords", "arp_runner", "lead_melody", "bell_counter", "string_swell")
    melodic_bus = make_stereo_buffer(TOTAL_SAMPLES)
    for m_name in melodic_names:
        melodic_bus += tracks[m_name] * np.float32(TRACK_MIX_GAINS[m_name])
    melodic_bus = _apply_melodic_knob_automations(melodic_bus)

    if not quiet:
        print("  Mixing master bus (glue compression + -1.0 dBFS normalization)...")
    master_audio, norm_scale = apply_master_bus(
        tracks["drums_synthwave"], tracks["synth_bass"], melodic_bus, target_dbfs=-1.0
    )

    master_path = output_dir / MASTER_OGG_PATH.name
    map_path = output_dir / ARRANGEMENT_MAP_PATH.name
    write_ogg(master_path, master_audio, sample_rate=SAMPLE_RATE)
    if not quiet:
        print(f"Wrote master OGG: {master_path}")

    if export_stems:
        stem_scale = np.float32(0.54 * norm_scale)
        for t_name in TRACK_NAMES:
            stem_path = output_dir / f"stem_{t_name}.ogg"
            stem_audio = tracks[t_name] * np.float32(TRACK_MIX_GAINS[t_name]) * stem_scale
            if float(np.max(np.abs(stem_audio))) > 0.98:
                stem_audio = soft_clip(stem_audio, drive=1.1) * np.float32(0.95)
            write_ogg(stem_path, stem_audio, sample_rate=SAMPLE_RATE)
            if not quiet:
                print(f"Wrote stem OGG:   {stem_path}")

    arrangement_map = build_arrangement_map()
    with map_path.open("w", encoding="utf-8") as fh:
        json.dump(arrangement_map, fh, indent=2)
    if not quiet:
        print(f"Wrote timeline:   {map_path}")
        print_summary_table(arrangement_map)

    return arrangement_map


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Render the 152-bar (~5:26) Sunlit Cruise procedural synthwave track."
    )
    parser.add_argument(
        "--stems",
        action="store_true",
        help="Also export individual stem OGGs (output/sunlit_cruise/stem_*.ogg).",
    )
    return parser.parse_args()


def main() -> None:
    """CLI entrypoint when running tracks/sunlit_cruise/song.py directly."""
    args = _parse_args()
    render_track(output_dir=OUTPUT_DIR, export_stems=args.stems, quiet=False)


if __name__ == "__main__":
    main()
