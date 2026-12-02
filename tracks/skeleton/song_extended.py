# SPDX-License-Identifier: CC-BY-SA-4.0
# Copyright 2026 Dustin Massop
"""Skeleton Extended: 192-bar (05:29) 140 BPM 8-section aggressive phonk renderer."""
# pylint: disable=too-many-lines

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Optional

import numpy as np

from audio_io import write_ogg
from config import track_map_path, track_master_ogg, track_output_dir
from groovebox import (
    LockState,
    apply_state_morph,
    effect_beat_repeat,
    effect_tape_stop,
    morph_states,
)
from synth import (
    compute_sidechain_envelope,
    lowpass_sweep,
    make_stereo_buffer,
    mix_into,
    soft_clip,
    stereo_reverb_swell,
    synth_agro_kick,
    synth_agro_reese_bass,
    synth_agro_snare,
    synth_trap_hihat,
)
from tracks.skeleton.config import (
    BEATS_PER_BAR,
    BPM,
    CHORUS_PITCH_SEMITONES,
    CHORUS_SPEED_FACTOR,
    ROOT_NOTE,
    SAMPLE_RATE,
    SAMPLES_PER_BAR,
    SAMPLES_PER_BEAT,
    SCALE,
    TRACK_NAMES,
    bar_to_sample,
    bar_to_seconds,
    format_timestamp,
    freq_of,
    step_to_sample,
)
from tracks.skeleton.patterns import (
    render_beepy_glitch_clip,
    render_buzzy_portamento_clip,
    render_chorus_hook_4bars,
    render_drums_block,
    render_grunge_cowbell_clip,
)

TRACK_ID: str = "skeleton_extended"
TRACK_TITLE: str = "Skeleton Extended (140 BPM 8-Section Aggressive Phonk)"

# 12 x 16-bar blocks = 192 bars (~329.14s / 05:29 at 140 BPM, exact integer grid)
TOTAL_BARS: int = 192
TOTAL_SAMPLES: int = SAMPLES_PER_BAR * TOTAL_BARS
TOTAL_DURATION_SECONDS: float = TOTAL_SAMPLES / float(SAMPLE_RATE)

OUTPUT_DIR: Path = track_output_dir(TRACK_ID)
MASTER_OGG_PATH: Path = track_master_ogg(TRACK_ID)
ARRANGEMENT_MAP_PATH: Path = track_map_path(TRACK_ID)

# Full 16-bar bass dropout windows (1-based inclusive bar ranges)
BASS_DROPOUT_RANGES: tuple[tuple[int, int], ...] = (
    (49, 64),
    (161, 176),
)

# 12 x 4-bar chorus hook cadence repeating at the end of every 16-bar block
CHORUS_BLOCK_RANGES: tuple[tuple[int, int], ...] = tuple(
    (block_idx * 16 + 13, block_idx * 16 + 16) for block_idx in range(TOTAL_BARS // 16)
)


@dataclass(frozen=True)
class SectionSpec:
    """Named structural section spanning 1-based inclusive bars [start_bar, end_bar]."""

    name: str
    start_bar: int
    end_bar: int
    scene_morph: str
    description: str


@dataclass(frozen=True)
class TrackBlock:
    """Declarative clip placement and gain/LPF automation over 1-based inclusive bars."""

    start_bar: int
    end_bar: int
    clip: str
    gain_start: float = 1.0
    gain_end: float = 1.0
    lp_sweep: Optional[tuple[float, float]] = None


@dataclass(frozen=True)
class BassSegmentSpec:
    """Continuous Reese bass block specification with drive, glide, and micro-cutouts."""

    start_bar: int
    end_bar: int
    drive: float
    glide_ms: float
    gain: float
    mode: str  # "standard", "max", "halftime"
    cutouts: tuple[tuple[int, float, float], ...]  # (bar_1based, beat_1based, dur_ms)


SECTIONS: tuple[SectionSpec, ...] = (
    SectionSpec(
        "Crypt Awakening",
        1,
        16,
        "Radio Flavor -> Full Slam",
        "Radio-filtered cowbell & trap hats morphing open at Bar 9 into Reese bass + Chorus I",
    ),
    SectionSpec(
        "Heavy Assault (Double Block)",
        17,
        48,
        "Sustained Reese + Cutouts",
        "Full sustained Reese bass w/ 165-240ms cutouts & call-and-response + Chorus II & III",
    ),
    SectionSpec(
        "Bass Dropout I",
        49,
        64,
        "16-Bar Bass Silence + Riser",
        "Complete 16-bar bass silence (0.0), 32nd trap hat rolls, porta glides, Chorus IV & riser",
    ),
    SectionSpec(
        "Overload & Beat-Repeat Drop",
        65,
        96,
        "Max Drive + Bar 80 Repeat",
        "Max-drive Reese slam, Bar 80 1/8-beat stutter w/ rising filter into Chorus V & VI",
    ),
    SectionSpec(
        "Half-Time Abyss & Tape-Stop Breakdown",
        97,
        128,
        "Half-Time -> Stop -> LPF Build",
        "Half-time stomp & wide reverb -> Bar 112 tape stop -> 16-bar LPF build (Chorus VII-VIII)",
    ),
    SectionSpec(
        "Relentless Overdrive (Peak Climax)",
        129,
        160,
        "Max Drive Peak Density",
        "Maximum drive & full multi-layer melodic density w/ micro-cutouts + Chorus IX & X",
    ),
    SectionSpec(
        "Bass Dropout II",
        161,
        176,
        "16-Bar Stripped Dropout",
        "Second full 16-bar bass silence, stripped perc, glitch chirps, Chorus XI & snare riser",
    ),
    SectionSpec(
        "Bone Dust Outro",
        177,
        192,
        "Final Slam -> Mute-Out LPF",
        "Final 8-bar max-drive slam -> progressive mute-out & closing LPF sweep into Chorus XII",
    ),
)


def _make_lock_state(  # pylint: disable=too-many-arguments,too-many-positional-arguments
    name: str,
    gains: tuple[float, float, float, float, float, float],
    lpf_hz: float,
    hpf_hz: float,
    reverb_wet: float,
    drive: float,
    speaker_mode: Optional[str] = None,
) -> LockState:
    """Build a LockState mapping the 6 Skeleton layers in canonical TRACK_NAMES order."""
    return LockState(
        name=name,
        track_gains=dict(zip(TRACK_NAMES, gains)),
        lpf_hz=lpf_hz,
        hpf_hz=hpf_hz,
        reverb_wet=reverb_wet,
        drive=drive,
        speaker_mode=speaker_mode,
    )


LOCK_STATES: dict[str, LockState] = {
    "crypt_radio": _make_lock_state(
        "Crypt Radio", (0.96, 0.0, 1.05, 0.0, 0.0, 0.0), 2400.0, 220.0, 0.14, 1.18, "radio"
    ),
    "crypt_open": _make_lock_state(
        "Crypt Open", (1.04, 0.0, 1.04, 0.0, 0.0, 0.0), 17500.0, 25.0, 0.04, 1.22
    ),
    "abyss_entry": _make_lock_state(
        "Abyss Entry", (0.96, 0.92, 0.72, 0.96, 1.04, 0.96), 9200.0, 32.0, 0.20, 1.08
    ),
    "abyss_deep": _make_lock_state(
        "Abyss Deep", (1.02, 0.98, 0.86, 1.06, 1.12, 1.04), 12500.0, 28.0, 0.34, 1.16
    ),
    "build_submerged": _make_lock_state(
        "Build Submerged", (0.56, 0.52, 0.68, 0.64, 0.78, 0.82), 680.0, 65.0, 0.28, 1.08
    ),
    "build_ignite": _make_lock_state(
        "Build Ignite", (1.08, 1.06, 1.04, 1.04, 1.06, 1.08), 17500.0, 25.0, 0.04, 1.55
    ),
    "outro_mute_start": _make_lock_state(
        "Outro Mute Start", (0.96, 0.88, 0.92, 0.70, 0.88, 1.00), 14500.0, 26.0, 0.08, 1.18
    ),
    "bone_dust_end": _make_lock_state(
        "Bone Dust End", (0.24, 0.0, 0.28, 0.0, 0.14, 0.42), 380.0, 95.0, 0.44, 1.00
    ),
}


def _cutouts_16bar(
    start_bar: int,
    offset_ms: float = 0.0,
    last_bar_override: Optional[int] = None,
    last_ms: float = 235.0,
) -> tuple[tuple[int, float, float], ...]:
    """Generate 8 sharp pre-impact micro-cutouts (165-240 ms) across a 16-bar Reese block."""
    pattern = (
        (1, 4.0, 175.0),
        (3, 4.0, 210.0),
        (5, 3.5, 166.0),
        (7, 4.0, 235.0),
        (9, 4.0, 180.0),
        (11, 4.0, 225.0),
        (13, 3.5, 170.0),
        (15, 4.0, last_ms),
    )
    out: list[tuple[int, float, float]] = []
    for idx, (bar_off, beat, ms) in enumerate(pattern):
        bar_num = start_bar + bar_off
        dur = min(240.0, max(165.0, ms + offset_ms))
        if idx == 7 and last_bar_override is not None:
            bar_num = last_bar_override
            dur = last_ms
        out.append((bar_num, beat, dur))
    return tuple(out)


# Active sustained Reese bass segments (Bars 1-8 intro, 49-64 Dropout I,
# 161-176 Dropout II, and 189-192 outro dissolve are intentionally omitted!)
BASS_SEGMENTS: tuple[BassSegmentSpec, ...] = (
    BassSegmentSpec(
        9, 16, 4.6, 30.0, 1.00, "standard",
        ((10, 4.0, 175.0), (12, 4.0, 220.0), (14, 3.5, 170.0), (16, 4.0, 235.0)),
    ),
    BassSegmentSpec(17, 32, 4.8, 28.0, 1.02, "standard", _cutouts_16bar(17, offset_ms=0.0)),
    BassSegmentSpec(
        33, 48, 5.4, 27.0, 1.05, "max", _cutouts_16bar(33, offset_ms=5.0, last_ms=240.0)
    ),
    BassSegmentSpec(
        65, 80, 6.0, 26.0, 1.08, "max",
        _cutouts_16bar(65, offset_ms=10.0, last_bar_override=79, last_ms=210.0),
    ),
    BassSegmentSpec(81, 96, 6.1, 26.0, 1.09, "max", _cutouts_16bar(81, offset_ms=10.0)),
    BassSegmentSpec(
        97, 112, 4.4, 42.0, 0.96, "halftime",
        ((100, 4.0, 200.0), (104, 4.0, 225.0), (108, 4.0, 215.0), (111, 4.0, 190.0)),
    ),
    BassSegmentSpec(
        113, 128, 5.2, 28.0, 1.02, "standard",
        ((116, 4.0, 180.0), (120, 4.0, 215.0), (124, 4.0, 230.0), (128, 4.0, 240.0)),
    ),
    BassSegmentSpec(
        129, 144, 6.4, 24.0, 1.12, "max", _cutouts_16bar(129, offset_ms=10.0, last_ms=240.0)
    ),
    BassSegmentSpec(
        145, 160, 6.5, 24.0, 1.14, "max", _cutouts_16bar(145, offset_ms=10.0, last_ms=240.0)
    ),
    BassSegmentSpec(
        177, 188, 6.3, 25.0, 1.10, "max",
        (
            (178, 4.0, 185.0), (180, 4.0, 225.0), (182, 3.5, 175.0),
            (184, 4.0, 240.0), (186, 4.0, 190.0), (188, 4.0, 230.0),
        ),
    ),
)


ARRANGEMENT_GRID: dict[str, tuple[TrackBlock, ...]] = {
    "drums_phonk": (
        TrackBlock(1, 8, "drums_intro_hats", gain_start=0.88, gain_end=1.00),
        TrackBlock(9, 16, "drums_main", gain_start=1.00, gain_end=1.04),
        TrackBlock(17, 32, "drums_main", gain_start=1.02, gain_end=1.05),
        TrackBlock(33, 48, "drums_max", gain_start=1.05, gain_end=1.08),
        TrackBlock(49, 64, "drums_dropout1", gain_start=1.00, gain_end=1.08),
        TrackBlock(65, 80, "drums_max", gain_start=1.08, gain_end=1.10),
        TrackBlock(81, 96, "drums_max", gain_start=1.08, gain_end=1.10),
        TrackBlock(97, 112, "drums_halftime", gain_start=0.96, gain_end=1.04),
        TrackBlock(113, 128, "drums_build", gain_start=0.88, gain_end=1.10),
        TrackBlock(129, 160, "drums_max", gain_start=1.10, gain_end=1.14),
        TrackBlock(161, 176, "drums_dropout2", gain_start=0.94, gain_end=1.08),
        TrackBlock(177, 184, "drums_max", gain_start=1.10, gain_end=1.08),
        TrackBlock(185, 188, "drums_main", gain_start=0.94, gain_end=0.70),
        TrackBlock(189, 192, "drums_outro_hats", gain_start=0.68, gain_end=0.18),
    ),
    "reese_bass": (
        # Bars 1-8 omitted (Crypt Awakening intro)
        TrackBlock(9, 16, "reese_s1_entry", gain_start=0.98, gain_end=1.04),
        TrackBlock(17, 32, "reese_s2a_assault", gain_start=1.02, gain_end=1.05),
        TrackBlock(33, 48, "reese_s2b_escalate", gain_start=1.05, gain_end=1.08),
        # Bars 49-64 omitted (Bass Dropout I: complete 16-bar 0.0 silence)
        TrackBlock(65, 80, "reese_s4a_overload", gain_start=1.08, gain_end=1.12),
        TrackBlock(81, 96, "reese_s4b_overload", gain_start=1.10, gain_end=1.12),
        TrackBlock(97, 112, "reese_s5a_halftime", gain_start=0.94, gain_end=1.00),
        TrackBlock(113, 128, "reese_s5b_build", gain_start=0.82, gain_end=1.08),
        TrackBlock(129, 144, "reese_s6a_climax", gain_start=1.12, gain_end=1.15),
        TrackBlock(145, 160, "reese_s6b_climax", gain_start=1.14, gain_end=1.16),
        # Bars 161-176 omitted (Bass Dropout II: complete 16-bar 0.0 silence)
        TrackBlock(177, 184, "reese_s8_slam", gain_start=1.12, gain_end=1.10),
        TrackBlock(185, 188, "reese_s8_fade", gain_start=0.88, gain_end=0.32),
        # Bars 189-192 omitted (Bone Dust Outro final dissolve into Chorus XII)
    ),
    "grunge_cowbell": (
        TrackBlock(1, 8, "cowbell_a", gain_start=0.90, gain_end=1.00),
        TrackBlock(9, 12, "cowbell_b", gain_start=0.96, gain_end=1.00),
        TrackBlock(13, 16, "cowbell_a", gain_start=0.68, gain_end=0.74),
        TrackBlock(17, 24, "cowbell_a", gain_start=0.96, gain_end=1.00),
        TrackBlock(25, 28, "cowbell_b", gain_start=0.98, gain_end=1.02),
        TrackBlock(29, 32, "cowbell_a", gain_start=0.70, gain_end=0.76),
        TrackBlock(33, 40, "cowbell_b", gain_start=1.00, gain_end=1.04),
        TrackBlock(41, 44, "cowbell_a", gain_start=0.98, gain_end=1.02),
        TrackBlock(45, 48, "cowbell_b", gain_start=0.72, gain_end=0.78),
        TrackBlock(49, 56, "cowbell_b", gain_start=0.96, gain_end=1.00),
        TrackBlock(57, 60, "cowbell_a", gain_start=0.94, gain_end=0.98),
        TrackBlock(61, 64, "cowbell_a", gain_start=0.72, gain_end=0.78),
        TrackBlock(65, 72, "cowbell_b", gain_start=1.00, gain_end=1.06),
        TrackBlock(73, 76, "cowbell_a", gain_start=0.98, gain_end=1.02),
        TrackBlock(77, 80, "cowbell_b", gain_start=0.74, gain_end=0.82),
        TrackBlock(81, 88, "cowbell_a", gain_start=1.00, gain_end=1.05),
        TrackBlock(89, 92, "cowbell_b", gain_start=1.02, gain_end=1.05),
        TrackBlock(93, 96, "cowbell_a", gain_start=0.74, gain_end=0.80),
        TrackBlock(
            105, 112, "cowbell_a", gain_start=0.68, gain_end=0.82, lp_sweep=(1400.0, 4200.0)
        ),
        TrackBlock(113, 124, "cowbell_b", gain_start=0.78, gain_end=1.02),
        TrackBlock(125, 128, "cowbell_a", gain_start=0.74, gain_end=0.82),
        TrackBlock(129, 136, "cowbell_b", gain_start=1.02, gain_end=1.08),
        TrackBlock(137, 140, "cowbell_a", gain_start=1.00, gain_end=1.06),
        TrackBlock(141, 144, "cowbell_b", gain_start=0.76, gain_end=0.84),
        TrackBlock(145, 152, "cowbell_b", gain_start=1.04, gain_end=1.10),
        TrackBlock(153, 156, "cowbell_a", gain_start=1.02, gain_end=1.06),
        TrackBlock(157, 160, "cowbell_b", gain_start=0.78, gain_end=0.86),
        TrackBlock(169, 176, "cowbell_a", gain_start=0.76, gain_end=0.92),
        TrackBlock(177, 184, "cowbell_b", gain_start=1.04, gain_end=1.00),
        TrackBlock(185, 192, "cowbell_a", gain_start=0.80, gain_end=0.22),
    ),
    "beepy_glitch": (
        TrackBlock(9, 12, "glitch_a", gain_start=0.84, gain_end=0.94),
        TrackBlock(17, 24, "glitch_a", gain_start=0.88, gain_end=0.96),
        TrackBlock(25, 28, "glitch_b", gain_start=0.94, gain_end=1.00),
        TrackBlock(37, 44, "glitch_b", gain_start=0.96, gain_end=1.02),
        TrackBlock(45, 48, "glitch_a", gain_start=0.66, gain_end=0.72),
        TrackBlock(49, 56, "glitch_b", gain_start=0.94, gain_end=1.02),
        TrackBlock(57, 60, "glitch_a", gain_start=0.96, gain_end=1.00),
        TrackBlock(65, 76, "glitch_b", gain_start=0.96, gain_end=1.04),
        TrackBlock(81, 92, "glitch_a", gain_start=0.94, gain_end=1.02),
        TrackBlock(93, 96, "glitch_b", gain_start=0.68, gain_end=0.76),
        TrackBlock(97, 112, "glitch_a", gain_start=0.86, gain_end=1.02),
        TrackBlock(117, 124, "glitch_b", gain_start=0.80, gain_end=1.04),
        TrackBlock(129, 140, "glitch_b", gain_start=1.00, gain_end=1.06),
        TrackBlock(141, 144, "glitch_b", gain_start=0.70, gain_end=0.76),
        TrackBlock(145, 156, "glitch_b", gain_start=1.02, gain_end=1.08),
        TrackBlock(157, 160, "glitch_b", gain_start=0.72, gain_end=0.78),
        TrackBlock(161, 172, "glitch_b", gain_start=0.96, gain_end=1.06),
        TrackBlock(173, 176, "glitch_a", gain_start=0.72, gain_end=0.80),
        TrackBlock(177, 184, "glitch_b", gain_start=1.00, gain_end=0.96),
        TrackBlock(185, 188, "glitch_a", gain_start=0.72, gain_end=0.18),
    ),
    "buzzy_porta": (
        TrackBlock(9, 16, "porta_a", gain_start=0.74, gain_end=0.92, lp_sweep=(1200.0, 3400.0)),
        TrackBlock(25, 32, "porta_a", gain_start=0.82, gain_end=0.96),
        TrackBlock(33, 48, "porta_b", gain_start=0.90, gain_end=1.02),
        TrackBlock(53, 60, "porta_b", gain_start=0.92, gain_end=1.02),
        TrackBlock(61, 64, "porta_a", gain_start=0.82, gain_end=0.98, lp_sweep=(1600.0, 3600.0)),
        TrackBlock(65, 80, "porta_b", gain_start=0.96, gain_end=1.04),
        TrackBlock(85, 96, "porta_a", gain_start=0.88, gain_end=1.00),
        TrackBlock(97, 112, "porta_b", gain_start=0.94, gain_end=1.06),
        TrackBlock(113, 128, "porta_a", gain_start=0.80, gain_end=1.06, lp_sweep=(900.0, 4800.0)),
        TrackBlock(129, 144, "porta_b", gain_start=1.00, gain_end=1.08),
        TrackBlock(145, 160, "porta_b", gain_start=1.04, gain_end=1.10),
        TrackBlock(165, 176, "porta_a", gain_start=0.84, gain_end=1.00, lp_sweep=(1500.0, 3800.0)),
        TrackBlock(177, 184, "porta_b", gain_start=1.00, gain_end=0.94),
        TrackBlock(185, 192, "porta_a", gain_start=0.78, gain_end=0.14),
    ),
    "chorus_hook": tuple(
        TrackBlock(
            sb,
            eb,
            "chorus_shifted_4bar",
            gain_start=0.96 if idx == 0 else (1.06 if idx in (8, 9) else 1.00),
            gain_end=0.78 if idx == 11 else (1.10 if idx in (8, 9) else 1.06),
        )
        for idx, (sb, eb) in enumerate(CHORUS_BLOCK_RANGES)
    ),
}

TRACK_MIX_GAINS: dict[str, float] = {
    "drums_phonk": 1.10,
    "reese_bass": 1.06,
    "grunge_cowbell": 0.72,
    "beepy_glitch": 0.56,
    "buzzy_porta": 0.62,
    "chorus_hook": 0.78,
}

PERFORM_FX_EVENTS: tuple[dict[str, object], ...] = (
    {
        "name": "Crypt Awakening Radio -> Full-Spectrum Morph",
        "effect": "effect_speaker_flavor + apply_state_morph",
        "start_bar": 1,
        "end_bar": 8,
        "details": "Radio-filtered cowbell & trap hats morphing open into Bar 9 Reese slam",
    },
    {
        "name": "Overload Bar 80 Beat-Repeat Turnaround",
        "effect": "effect_beat_repeat",
        "start_bar": 80,
        "end_bar": 80,
        "details": "1/8-beat stutter x 16 repeats with rising filter sweep into Bar 81",
    },
    {
        "name": "Half-Time Abyss Wide Reverb Morph & Tape Stop",
        "effect": "stereo_reverb_swell + apply_state_morph + effect_tape_stop",
        "start_bar": 97,
        "end_bar": 112,
        "details": "Half-time stomp, wide reverb on porta/glitch, ending Bar 112 w/ vinyl brake",
    },
    {
        "name": "Abyss 16-Bar LPF Filter-Opening Build",
        "effect": "apply_state_morph",
        "start_bar": 113,
        "end_bar": 128,
        "details": "Exponential LPF sweep 680->17500 Hz & drive 1.08->1.55x into Climax",
    },
    {
        "name": "Bone Dust Outro Mute-Out & Closing LPF Sweep",
        "effect": "apply_state_morph",
        "start_bar": 185,
        "end_bar": 192,
        "details": "Progressive live-looper mute-out & LPF 14500->380 Hz dissolve into Chorus XII",
    },
)

KNOB_AUTOMATIONS: tuple[dict[str, object], ...] = (
    {
        "name": "Crypt Radio -> Open",
        "target": "master_bus",
        "start_bar": 1,
        "end_bar": 8,
        "range": "radio 2.4kHz -> 17.5kHz",
    },
    {
        "name": "Abyss Reverb Swell",
        "target": "buzzy_porta, beepy_glitch",
        "start_bar": 97,
        "end_bar": 112,
        "range": "wet 0.22 -> 0.56",
    },
    {
        "name": "Abyss LPF Build",
        "target": "master_bus",
        "start_bar": 113,
        "end_bar": 128,
        "range": "LPF 680Hz -> 17.5kHz",
    },
    {
        "name": "Bone Dust Closing LPF",
        "target": "master_bus",
        "start_bar": 185,
        "end_bar": 192,
        "range": "LPF 14.5kHz -> 380Hz",
    },
)

STRUCTURAL_CUTOUTS_META: tuple[dict[str, object], ...] = (
    {"start_bar": 49, "end_bar": 64, "kind": "16-bar bass dropout I"},
    {"start_bar": 161, "end_bar": 176, "kind": "16-bar bass dropout II"},
)

TURNAROUNDS_META: tuple[dict[str, object], ...] = (
    {"bar": 64, "kind": "snare riser -> overload"},
    {"bar": 80, "kind": "1/8-beat repeat rise"},
    {"bar": 112, "kind": "vinyl tape stop"},
    {"bar": 128, "kind": "snare riser -> climax"},
    {"bar": 176, "kind": "snare riser -> outro slam"},
)

_BASS_CYCLE_STANDARD: tuple[tuple[int, float, float, str], ...] = (
    (0, 0.0, 4.0, "C#1"),
    (1, 0.0, 3.0, "C#1"),
    (1, 3.0, 1.0, "D1"),
    (2, 0.0, 4.0, "A0"),
    (3, 0.0, 2.5, "G#0"),
    (3, 2.5, 1.5, "D1"),
)

_BASS_CYCLE_MAX: tuple[tuple[int, float, float, str], ...] = (
    (0, 0.0, 3.5, "C#1"),
    (0, 3.5, 0.5, "E1"),
    (1, 0.0, 2.5, "C#1"),
    (1, 2.5, 1.5, "D1"),
    (2, 0.0, 2.0, "A0"),
    (2, 2.0, 2.0, "F#1"),
    (3, 0.0, 2.0, "G#0"),
    (3, 2.0, 1.0, "D1"),
    (3, 3.0, 1.0, "C#2"),
)

_BASS_CYCLE_HALFTIME: tuple[tuple[int, float, float, str], ...] = (
    (0, 0.0, 4.0, "C#1"),
    (1, 0.0, 4.0, "A0"),
    (2, 0.0, 4.0, "D1"),
    (3, 0.0, 2.0, "G#0"),
    (3, 2.0, 2.0, "D1"),
)


# ---------------------------------------------------------------------------
# Extended Drum Generators (Intro Hats, Half-Time Stomp, Stripped Dropout II)
# ---------------------------------------------------------------------------


def _add_trap_roll_32nd(
    buf: np.ndarray,
    bar_start: int,
    step_range: range,
    rolls: tuple[np.ndarray, ...],
) -> None:
    """Mix a descending-pitch 32nd-note trap hi-hat roll into buf."""
    span = float(max(1, len(step_range)))
    n_rolls = len(rolls)
    for idx, st32 in enumerate(step_range):
        frac = idx / span
        pick = rolls[min(n_rolls - 1, int(frac * n_rolls))]
        pos = bar_start + step_to_sample(st32, 32)
        mix_into(buf, pick, pos, gain=0.34 + 0.24 * frac, pan=-0.24 + 0.48 * frac)


def _add_snare_riser_2bars(
    buf: np.ndarray,
    bar_idx: int,
    num_bars: int,
    snare_snap: np.ndarray,
    snare_ghost: np.ndarray,
) -> None:
    """Mix an escalating 2-bar snare riser stopping just before the drop."""
    b0 = bar_idx * SAMPLES_PER_BAR
    if bar_idx == num_bars - 2:
        for st in range(0, 16, 2):
            vel = 0.42 + 0.46 * (st / 16.0)
            mix_into(buf, snare_ghost, b0 + step_to_sample(st, 16), gain=vel, pan=0.0)
    elif bar_idx == num_bars - 1:
        for st in range(0, 14):
            vel = 0.52 + 0.46 * (st / 14.0)
            mix_into(buf, snare_snap, b0 + step_to_sample(st, 16), gain=vel * 0.82, pan=0.0)
        for st32 in range(24, 29):
            mix_into(buf, snare_ghost, b0 + step_to_sample(st32, 32), gain=0.88, pan=0.0)


def _render_drums_intro_hats(num_bars: int = 8) -> tuple[np.ndarray, np.ndarray]:
    """Render crisp 16th/32nd trap hats + light ghost snare accents for Crypt Awakening (1-8)."""
    buf = make_stereo_buffer(num_bars * SAMPLES_PER_BAR)
    sc_buf = make_stereo_buffer(num_bars * SAMPLES_PER_BAR)
    kit = {
        "hc": synth_trap_hihat(duration=0.048, pitch_scale=1.02, open_hat=False, seed=411),
        "ho": synth_trap_hihat(duration=0.17, pitch_scale=0.98, open_hat=True, seed=412),
        "sg": synth_agro_snare(duration=0.15, tone_hz=242.0, drive=2.6),
    }
    rolls = (
        synth_trap_hihat(duration=0.036, pitch_scale=1.20, open_hat=False, seed=413),
        synth_trap_hihat(duration=0.036, pitch_scale=0.94, open_hat=False, seed=414),
        synth_trap_hihat(duration=0.038, pitch_scale=0.74, open_hat=False, seed=415),
    )

    for b in range(num_bars):
        b0 = b * SAMPLES_PER_BAR
        for st16 in range(16):
            pos = b0 + step_to_sample(st16, 16)
            if st16 in (2, 10) and (b % 4) % 2 == 1:
                mix_into(buf, kit["ho"], pos, gain=0.40, pan=0.20)
            else:
                vel = 0.54 if st16 % 4 == 0 else (0.42 if st16 % 2 == 0 else 0.28)
                mix_into(buf, kit["hc"], pos, gain=vel, pan=-0.16 if st16 % 2 == 0 else 0.16)
        if b % 4 in (1, 3):
            _add_trap_roll_32nd(buf, b0, range(24, 32), rolls)
        if b >= 4:
            for st in (4, 12):
                vel = 0.44 + 0.06 * (b - 4)
                mix_into(buf, kit["sg"], b0 + step_to_sample(st, 16), gain=vel, pan=0.04)
        if b == num_bars - 1:
            for st in (12, 13, 14, 15):
                vel = 0.48 + 0.12 * (st - 12)
                mix_into(buf, kit["sg"], b0 + step_to_sample(st, 16), gain=vel, pan=0.0)

    return (soft_clip(buf, drive=1.25) * np.float32(0.90)).astype(np.float32), sc_buf


def _render_drums_halftime(num_bars: int = 16) -> tuple[np.ndarray, np.ndarray]:
    """Render heavy half-time phonk stomp drums for Half-Time Abyss (Bars 97-112)."""
    buf = make_stereo_buffer(num_bars * SAMPLES_PER_BAR)
    sc_buf = make_stereo_buffer(num_bars * SAMPLES_PER_BAR)
    kit = {
        "kd": synth_agro_kick(duration=0.34, punch_hz=178.0, tail_hz=41.0, drive=4.2),
        "sn": synth_agro_snare(duration=0.28, tone_hz=195.0, drive=3.6),
        "sg": synth_agro_snare(duration=0.14, tone_hz=235.0, drive=2.4),
        "hc": synth_trap_hihat(duration=0.052, pitch_scale=0.90, open_hat=False, seed=421),
        "ho": synth_trap_hihat(duration=0.22, pitch_scale=0.86, open_hat=True, seed=422),
    }

    for b in range(num_bars):
        b0 = b * SAMPLES_PER_BAR
        bar_in_4 = b % 4
        for st in ((0, 10) if bar_in_4 in (0, 2) else (0, 3, 14)):
            pos = b0 + step_to_sample(st, 16)
            vel = 1.00 if st == 0 else 0.82
            mix_into(buf, kit["kd"], pos, gain=vel * 0.96, pan=0.0)
            mix_into(sc_buf, kit["kd"], pos, gain=vel, pan=0.0)

        sn_pos = b0 + step_to_sample(8, 16)
        mix_into(buf, kit["sn"], sn_pos, gain=0.98, pan=0.02)
        mix_into(sc_buf, kit["sn"], sn_pos, gain=0.80, pan=0.0)
        if bar_in_4 == 3:
            mix_into(buf, kit["sg"], b0 + step_to_sample(14, 16), gain=0.40, pan=-0.10)

        for st16 in range(0, 16, 2):
            pos = b0 + step_to_sample(st16, 16)
            if st16 == 6 and bar_in_4 % 2 == 1:
                mix_into(buf, kit["ho"], pos, gain=0.38, pan=0.24)
            else:
                vel = 0.44 if st16 % 4 == 0 else 0.30
                pan = -0.22 if (st16 // 2) % 2 == 0 else 0.22
                mix_into(buf, kit["hc"], pos, gain=vel, pan=pan)

    return (soft_clip(buf, drive=1.32) * np.float32(0.92)).astype(np.float32), sc_buf


def _render_drums_dropout2(num_bars: int = 16) -> tuple[np.ndarray, np.ndarray]:
    """Render stripped percussion + snare riser for Bass Dropout II (Bars 161-176)."""
    buf = make_stereo_buffer(num_bars * SAMPLES_PER_BAR)
    sc_buf = make_stereo_buffer(num_bars * SAMPLES_PER_BAR)
    kit = {
        "kd": synth_agro_kick(duration=0.24, punch_hz=190.0, tail_hz=48.0, drive=3.4),
        "sn": synth_agro_snare(duration=0.21, tone_hz=232.0, drive=3.2),
        "sg": synth_agro_snare(duration=0.14, tone_hz=248.0, drive=2.6),
        "hc": synth_trap_hihat(duration=0.046, pitch_scale=1.06, open_hat=False, seed=431),
    }
    rolls = (
        synth_trap_hihat(duration=0.034, pitch_scale=1.22, open_hat=False, seed=432),
        synth_trap_hihat(duration=0.038, pitch_scale=0.76, open_hat=False, seed=433),
    )

    for b in range(num_bars):
        b0 = b * SAMPLES_PER_BAR
        if b >= 8:
            for st in (0, 10):
                pos = b0 + step_to_sample(st, 16)
                mix_into(buf, kit["kd"], pos, gain=0.84, pan=0.0)
                mix_into(sc_buf, kit["kd"], pos, gain=0.84, pan=0.0)
        for st, vel in ((4, 0.86), (12, 0.92)):
            pos = b0 + step_to_sample(st, 16)
            mix_into(buf, kit["sn"], pos, gain=vel, pan=0.04)
            mix_into(sc_buf, kit["sn"], pos, gain=vel * 0.65, pan=0.0)
        for st16 in range(16):
            if b < 4 and st16 % 2 == 1:
                continue
            vel = 0.50 if st16 % 4 == 0 else (0.38 if st16 % 2 == 0 else 0.24)
            pos = b0 + step_to_sample(st16, 16)
            mix_into(buf, kit["hc"], pos, gain=vel, pan=-0.18 if st16 % 2 == 0 else 0.18)
        if b % 4 in (1, 3):
            _add_trap_roll_32nd(buf, b0, range(26, 32), rolls)
        _add_snare_riser_2bars(buf, b, num_bars, kit["sn"], kit["sg"])

    return (soft_clip(buf, drive=1.30) * np.float32(0.90)).astype(np.float32), sc_buf


def _render_drums_outro_hats(num_bars: int = 4) -> tuple[np.ndarray, np.ndarray]:
    """Render minimal fading trap hats for final 4 bars (Bars 189-192) of Bone Dust Outro."""
    total = num_bars * SAMPLES_PER_BAR
    buf = make_stereo_buffer(total)
    sc_buf = make_stereo_buffer(total)
    hat_closed = synth_trap_hihat(duration=0.048, pitch_scale=0.96, open_hat=False, seed=441)
    for b in range(num_bars):
        b0 = b * SAMPLES_PER_BAR
        fade_bar = max(0.25, 1.0 - 0.22 * b)
        for st16 in range(0, 16, 2):
            vel = (0.46 if st16 % 4 == 0 else 0.30) * fade_bar
            pan = -0.16 if st16 % 4 == 0 else 0.16
            mix_into(buf, hat_closed, b0 + step_to_sample(st16, 16), gain=vel, pan=pan)
    return buf, sc_buf


# ---------------------------------------------------------------------------
# Extended Sustained 808/Reese Bass Builder (Cutouts + Two 16-Bar Dropouts)
# ---------------------------------------------------------------------------


def _expand_bass_notes_for_segment(spec: BassSegmentSpec) -> list[tuple[int, int, float]]:
    """Expand C# Phrygian sustained bass notes over a BassSegmentSpec in global samples."""
    seg_end = bar_to_sample(spec.end_bar)
    events: list[tuple[int, int, float]] = []
    num_reps = ((spec.end_bar - spec.start_bar + 1) + 3) // 4

    for rep in range(num_reps):
        if spec.mode == "halftime":
            pat = _BASS_CYCLE_HALFTIME
        elif spec.mode == "max" and rep % 2 == 1:
            pat = _BASS_CYCLE_MAX
        else:
            pat = _BASS_CYCLE_STANDARD

        base_bar_0 = (spec.start_bar - 1) + rep * 4
        for b_off, beat_s, dur_b, note in pat:
            s0 = bar_to_sample(base_bar_0 + b_off) + int(round(beat_s * SAMPLES_PER_BEAT))
            if s0 < seg_end:
                s1 = min(seg_end, s0 + int(round(dur_b * SAMPLES_PER_BEAT)))
                events.append((s0, s1, freq_of(note)))
    return events


def _cutout_window(bar_1based: int, beat_1based: float, dur_ms: float) -> tuple[int, int]:
    """Compute a razor-sharp micro-silence window ending right on a key impact."""
    impact = bar_to_sample(bar_1based - 1) + int(round((beat_1based - 1.0) * SAMPLES_PER_BEAT))
    dur_samp = int(round((dur_ms / 1000.0) * SAMPLE_RATE))
    return max(0, impact - dur_samp), impact


def build_extended_bass_cutouts() -> list[tuple[int, int]]:
    """Return all global (start_sample, end_sample) Reese bass micro-cutouts."""
    return [
        _cutout_window(bar_num, beat_num, dur_ms)
        for spec in BASS_SEGMENTS
        for bar_num, beat_num, dur_ms in spec.cutouts
    ]


def _enforce_bass_dropouts(bass_buf: np.ndarray) -> None:
    """Guarantee exact 0.0 silence on intro (1-8), Dropouts I/II, and outro dissolve."""
    bass_buf[: bar_to_sample(8)] = 0.0
    for drop_start, drop_end in BASS_DROPOUT_RANGES:
        bass_buf[bar_to_sample(drop_start - 1) : bar_to_sample(drop_end)] = 0.0
    bass_buf[bar_to_sample(188) :] = 0.0


def render_extended_reese_track(total_samples: int = TOTAL_SAMPLES) -> np.ndarray:
    """Render the full 192-bar Reese bass with micro-cutouts & two exact 16-bar 0.0 dropouts."""
    bass_full = make_stereo_buffer(total_samples)

    for spec in BASS_SEGMENTS:
        s_start = bar_to_sample(spec.start_bar - 1)
        s_end = min(total_samples, bar_to_sample(spec.end_bar))
        seg_len = s_end - s_start
        if seg_len <= 0:
            continue

        notes_local = [
            (s0 - s_start, s1 - s_start, f)
            for s0, s1, f in _expand_bass_notes_for_segment(spec)
        ]
        cuts_local = [
            (c0 - s_start, c1 - s_start)
            for c0, c1 in (_cutout_window(b, bt, ms) for b, bt, ms in spec.cutouts)
        ]

        seg_audio = synth_agro_reese_bass(
            notes_local,
            total_samples=seg_len,
            cutouts_samples=cuts_local,
            drive=spec.drive,
            glide_ms=spec.glide_ms,
            sample_rate=SAMPLE_RATE,
        )
        if spec.start_bar == 177 and spec.end_bar == 188:
            fade_start = bar_to_sample(184) - s_start
            fade_len = seg_len - fade_start
            if fade_len > 1:
                ramp = np.linspace(1.0, 0.25, fade_len, dtype=np.float32)[:, np.newaxis]
                seg_audio[fade_start:] *= ramp

        bass_full[s_start:s_end] = seg_audio * np.float32(spec.gain)

    _enforce_bass_dropouts(bass_full)
    return np.clip(bass_full, -0.99, 0.99).astype(np.float32)


# ---------------------------------------------------------------------------
# Arrangement Helpers, LockState Morphing & Perform FX Pipeline
# ---------------------------------------------------------------------------


def section_for_bar(bar_number: int) -> SectionSpec:
    """Return the SectionSpec containing 1-based bar_number."""
    for sec in SECTIONS:
        if sec.start_bar <= bar_number <= sec.end_bar:
            return sec
    return SECTIONS[-1]


def _loop_clip(clip: np.ndarray, target_samples: int) -> np.ndarray:
    """Tile a stereo clip seamlessly to target_samples."""
    if clip.shape[0] >= target_samples:
        return clip[:target_samples].copy()
    reps = int(np.ceil(target_samples / float(clip.shape[0])))
    return np.tile(clip, (reps, 1))[:target_samples].copy()


def _render_block(block: TrackBlock, clip_lib: dict[str, np.ndarray]) -> np.ndarray:
    """Render a melodic/hook TrackBlock with gain ramp and optional low-pass sweep."""
    seg_len = (block.end_bar - block.start_bar + 1) * SAMPLES_PER_BAR
    seg = _loop_clip(clip_lib[block.clip], seg_len)
    if block.lp_sweep is not None:
        seg = lowpass_sweep(
            seg,
            start_hz=block.lp_sweep[0],
            end_hz=block.lp_sweep[1],
            order=3,
            sample_rate=SAMPLE_RATE,
        )
    if block.gain_start != 1.0 or block.gain_end != 1.0:
        ramp = np.linspace(block.gain_start, block.gain_end, seg_len, dtype=np.float32)
        seg = seg * ramp[:, np.newaxis]
    return seg


def _crossfade_replace(
    dest: np.ndarray,
    s0: int,
    s1: int,
    processed: np.ndarray,
    xf_ms: float = 28.0,
) -> None:
    """Replace dest[s0:s1] with processed audio using smooth cosine crossfades."""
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


def _render_extended_drums() -> tuple[np.ndarray, np.ndarray]:
    """Render all 192 bars of extended drums + sidechain trigger bus."""
    drums_full = make_stereo_buffer(TOTAL_SAMPLES)
    sc_trigger = make_stereo_buffer(TOTAL_SAMPLES)
    clips: dict[str, tuple[np.ndarray, np.ndarray]] = {
        "intro8": _render_drums_intro_hats(8),
        "main8": render_drums_block(8, mode="main", end_riser=False),
        "main16": render_drums_block(16, mode="main", end_riser=False),
        "max16": render_drums_block(16, mode="max", end_riser=False),
        "drop1": render_drums_block(16, mode="breakdown", end_riser=True),
        "half16": _render_drums_halftime(16),
        "build16": render_drums_block(16, mode="main", end_riser=True),
        "drop2": _render_drums_dropout2(16),
        "max8": render_drums_block(8, mode="max", end_riser=False),
        "main4": render_drums_block(4, mode="main", end_riser=False),
        "outro4": _render_drums_outro_hats(4),
    }
    placements = (
        (1, 8, "intro8", 0.96),
        (9, 16, "main8", 1.00),
        (17, 32, "main16", 1.02),
        (33, 48, "max16", 1.05),
        (49, 64, "drop1", 1.04),
        (65, 80, "max16", 1.08),
        (81, 96, "max16", 1.08),
        (97, 112, "half16", 1.00),
        (113, 128, "build16", 1.02),
        (129, 144, "max16", 1.10),
        (145, 160, "max16", 1.12),
        (161, 176, "drop2", 1.02),
        (177, 184, "max8", 1.08),
        (185, 188, "main4", 0.84),
        (189, 192, "outro4", 0.56),
    )
    for sb, eb, key, gain in placements:
        s0, s1 = bar_to_sample(sb - 1), bar_to_sample(eb)
        d_seg, sc_seg = clips[key]
        drums_full[s0:s1] = d_seg[: s1 - s0] * np.float32(gain)
        sc_trigger[s0:s1] = sc_seg[: s1 - s0]
    return drums_full, sc_trigger


def _apply_abyss_reverb(tracks: dict[str, np.ndarray]) -> None:
    """Apply wide stereo_reverb_swell to buzzy_porta & beepy_glitch in Half-Time Abyss."""
    s97, s112 = bar_to_sample(96), bar_to_sample(112)
    wet_env = morph_states(
        LockState("r0", {}, reverb_wet=0.22),
        LockState("r1", {}, reverb_wet=0.56),
        s112 - s97,
        curve="cosine",
    )["reverb_wet"]
    tracks["buzzy_porta"][s97:s112] = stereo_reverb_swell(
        tracks["buzzy_porta"][s97:s112],
        wet_curve=wet_env,
        feedback=0.84,
        damp=0.38,
        sample_rate=SAMPLE_RATE,
    )
    tracks["beepy_glitch"][s97:s112] = stereo_reverb_swell(
        tracks["beepy_glitch"][s97:s112],
        wet_curve=wet_env * np.float32(0.85),
        feedback=0.82,
        damp=0.40,
        sample_rate=SAMPLE_RATE,
    )


def _apply_scene_morphs_and_perform_fx(
    base_mix: np.ndarray,
    scaled_stems: dict[str, np.ndarray],
) -> np.ndarray:
    """Apply LockState morphs, Bar 80 beat repeat, Bar 112 tape stop, & closing LPF sweep."""
    out = base_mix.copy()

    # 1) Crypt Awakening (Bars 1-8): Radio speaker flavor morphing open into Bar 9 slam
    intro_morph = apply_state_morph(
        scaled_stems,
        LOCK_STATES["crypt_radio"],
        LOCK_STATES["crypt_open"],
        bar_to_sample(0),
        bar_to_sample(8),
        curve="exp",
        sample_rate=SAMPLE_RATE,
    )
    _crossfade_replace(out, bar_to_sample(0), bar_to_sample(8), intro_morph, xf_ms=24.0)

    # 2) Overload Bar 80 turnaround: 1/8-beat stutter x 16 repeats w/ rising filter sweep
    b80_0, b80_1 = bar_to_sample(79), bar_to_sample(80)
    out[b80_0:b80_1] = effect_beat_repeat(
        out[b80_0:b80_1],
        repeat_samples=SAMPLES_PER_BEAT // 8,
        num_repeats=16,
        filter_rise=True,
        sample_rate=SAMPLE_RATE,
    )

    # 3) Half-Time Abyss (Bars 97-112): LockState dark reverb morph ending Bar 112 w/ tape stop
    abyss_morph = apply_state_morph(
        scaled_stems,
        LOCK_STATES["abyss_entry"],
        LOCK_STATES["abyss_deep"],
        bar_to_sample(96),
        bar_to_sample(112),
        curve="cosine",
        sample_rate=SAMPLE_RATE,
    )
    abyss_stopped = effect_tape_stop(
        abyss_morph, stop_beats=2.0, bpm=BPM, curve=2.2, sample_rate=SAMPLE_RATE
    )
    _crossfade_replace(out, bar_to_sample(96), bar_to_sample(112), abyss_stopped, xf_ms=35.0)

    # 4) Abyss 16-Bar LPF Filter-Opening Build (Bars 113-128) into Relentless Overdrive
    build_morph = apply_state_morph(
        scaled_stems,
        LOCK_STATES["build_submerged"],
        LOCK_STATES["build_ignite"],
        bar_to_sample(112),
        bar_to_sample(128),
        curve="exp",
        sample_rate=SAMPLE_RATE,
    )
    _crossfade_replace(out, bar_to_sample(112), bar_to_sample(128), build_morph, xf_ms=32.0)

    # 5) Bone Dust Outro (Bars 185-192): Progressive mute-out & closing LPF sweep into Chorus XII
    outro_morph = apply_state_morph(
        scaled_stems,
        LOCK_STATES["outro_mute_start"],
        LOCK_STATES["bone_dust_end"],
        bar_to_sample(184),
        TOTAL_SAMPLES,
        curve="cosine",
        sample_rate=SAMPLE_RATE,
    )
    tail_n = min(outro_morph.shape[0] // 2, int(1.0 * SAMPLE_RATE))
    if tail_n > 1:
        outro_morph[-tail_n:] *= np.linspace(1.0, 0.0, tail_n, dtype=np.float32)[:, np.newaxis]
    _crossfade_replace(out, bar_to_sample(184), TOTAL_SAMPLES, outro_morph, xf_ms=40.0)

    return out


def apply_master_bus(
    mix: np.ndarray,
    target_dbfs: float = -0.6,
) -> tuple[np.ndarray, float]:
    """Aggressive phonk master bus: glue saturation, hard ceiling & -0.6 dBFS normalize."""
    glued = soft_clip(mix * np.float32(0.56), drive=1.65)
    glued = np.clip(glued * np.float32(1.06), -0.995, 0.995).astype(np.float32)

    peak = float(np.max(np.abs(glued)))
    target_peak = 10.0 ** (target_dbfs / 20.0)
    norm_scale = target_peak / peak if peak > 1e-9 else 1.0
    return (glued * np.float32(norm_scale)).astype(np.float32), norm_scale


def _bar_track_state(bar_num: int, track_name: str) -> dict:
    """Compute arrangement_map state dict for a single track on 1-based bar_num."""
    blk = next(
        (c for c in ARRANGEMENT_GRID[track_name] if c.start_bar <= bar_num <= c.end_bar),
        None,
    )
    if blk is None:
        return {
            "active": False,
            "clip": None,
            "gain": 0.0,
            "gain_start": 0.0,
            "gain_end": 0.0,
            "lp_cutoff_hz": None,
        }
    span = float(max(1, blk.end_bar - blk.start_bar + 1))
    idx = bar_num - blk.start_bar
    f0, f1 = idx / span, (idx + 1) / span
    f_mid = 0.5 * (f0 + f1)
    dg = blk.gain_end - blk.gain_start
    lp_hz = None
    if blk.lp_sweep is not None:
        c0, c1 = blk.lp_sweep
        lp_hz = round(c0 * ((c1 / c0) ** f_mid), 1)
    return {
        "active": True,
        "clip": blk.clip,
        "gain": round(blk.gain_start + dg * f_mid, 3),
        "gain_start": round(blk.gain_start + dg * f0, 3),
        "gain_end": round(blk.gain_start + dg * f1, 3),
        "lp_cutoff_hz": lp_hz,
    }


def build_arrangement_map() -> dict:
    """Build 192-bar timestamp, LockState, Perform FX & track-activity map for player.py."""
    sections_meta = [
        {
            "name": sec.name,
            "start_bar": sec.start_bar,
            "end_bar": sec.end_bar,
            "start_sec": round(bar_to_seconds(sec.start_bar - 1), 4),
            "end_sec": round(bar_to_seconds(sec.end_bar), 4),
            "start_time": format_timestamp(round(bar_to_seconds(sec.start_bar - 1))),
            "end_time": format_timestamp(round(bar_to_seconds(sec.end_bar))),
            "scene_morph": sec.scene_morph,
            "description": sec.description,
        }
        for sec in SECTIONS
    ]
    cutouts_meta = [
        {
            "start_sec": round(c0 / float(SAMPLE_RATE), 4),
            "end_sec": round(c1 / float(SAMPLE_RATE), 4),
            "duration_ms": round((c1 - c0) * 1000.0 / float(SAMPLE_RATE), 1),
        }
        for c0, c1 in build_extended_bass_cutouts()
    ]
    bars_meta = [
        {
            "bar": bar_num,
            "section": section_for_bar(bar_num).name,
            "start_sample": bar_to_sample(bar_num - 1),
            "end_sample": bar_to_sample(bar_num),
            "start_sec": round(bar_to_seconds(bar_num - 1), 4),
            "end_sec": round(bar_to_seconds(bar_num), 4),
            "start_time": format_timestamp(bar_to_seconds(bar_num - 1)),
            "tracks": {t: _bar_track_state(bar_num, t) for t in TRACK_NAMES},
        }
        for bar_num in range(1, TOTAL_BARS + 1)
    ]

    return {
        "track_name": TRACK_ID,
        "title": TRACK_TITLE,
        "audio_file": MASTER_OGG_PATH.name,
        "unit_label": "BAR",
        "bpm_display": f"{BPM} BPM (Aggressive Phonk Extended)",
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
        "chorus_pitch_semitones": CHORUS_PITCH_SEMITONES,
        "chorus_speed_factor": round(CHORUS_SPEED_FACTOR, 5),
        "bass_cutouts": cutouts_meta,
        "lock_states": list(LOCK_STATES.keys()),
        "perform_fx": list(PERFORM_FX_EVENTS),
        "knob_automations": list(KNOB_AUTOMATIONS),
        "cutouts": list(STRUCTURAL_CUTOUTS_META),
        "turnarounds": list(TURNAROUNDS_META),
        "tracks": list(TRACK_NAMES),
        "sections": sections_meta,
        "bars": bars_meta,
    }


def print_summary_table(arrangement_map: dict) -> None:
    """Print the 8-section overview for Skeleton Extended."""
    print()
    print("=" * 108)
    print(
        f"  SKELETON EXTENDED — {BPM} BPM | {ROOT_NOTE} {SCALE.title()} | "
        f"{TOTAL_BARS} Bars | {arrangement_map['duration_seconds']:.2f}s "
        f"({arrangement_map['duration_formatted']})"
    )
    print(
        f"  Chorus Hook: +{CHORUS_PITCH_SEMITONES:g} st / {CHORUS_SPEED_FACTOR:.3f}x (12 blocks) "
        f"| Bass Micro-Cutouts: {len(arrangement_map['bass_cutouts'])} (165-240 ms)"
    )
    print("=" * 108)
    print(f"  {'BARS':<9} {'TIME SPAN':<13} {'SECTION':<38} {'SCENE / PERFORM FX'}")
    print("-" * 108)
    for sec in arrangement_map["sections"]:
        span = f"{sec['start_bar']:03d}-{sec['end_bar']:03d}"
        tspan = f"{sec['start_time']}-{sec['end_time']}"
        print(f"  {span:<9} {tspan:<13} {sec['name']:<38} {sec['scene_morph']}")
    print("=" * 108)
    print()


def _populate_melodic_tracks(tracks: dict[str, np.ndarray]) -> None:
    """Synthesize and arrange all 4 melodic & hook layers onto tracks in-place."""
    clip_lib: dict[str, np.ndarray] = {
        "cowbell_a": render_grunge_cowbell_clip("a"),
        "cowbell_b": render_grunge_cowbell_clip("b"),
        "glitch_a": render_beepy_glitch_clip("a"),
        "glitch_b": render_beepy_glitch_clip("b"),
        "porta_a": render_buzzy_portamento_clip("a"),
        "porta_b": render_buzzy_portamento_clip("b"),
        "chorus_shifted_4bar": render_chorus_hook_4bars(),
    }
    for t_name in ("grunge_cowbell", "beepy_glitch", "buzzy_porta", "chorus_hook"):
        buf = tracks[t_name]
        for blk in ARRANGEMENT_GRID[t_name]:
            s0 = bar_to_sample(blk.start_bar - 1)
            seg = _render_block(blk, clip_lib)
            s1 = min(TOTAL_SAMPLES, s0 + seg.shape[0])
            buf[s0:s1] += seg[: s1 - s0]


def _write_stems(
    target_dir: Path,
    scaled_stems: dict[str, np.ndarray],
    norm_scale: float,
    quiet: bool,
) -> None:
    """Export per-layer stem_<layer>.ogg files with gentle safety soft-clip."""
    stem_scale = np.float32(0.56 * norm_scale)
    for t_name in TRACK_NAMES:
        stem_path = target_dir / f"stem_{t_name}.ogg"
        stem_audio = scaled_stems[t_name] * stem_scale
        if float(np.max(np.abs(stem_audio))) > 0.98:
            stem_audio = soft_clip(stem_audio, drive=1.15) * np.float32(0.95)
        write_ogg(stem_path, stem_audio, sample_rate=SAMPLE_RATE)
        if not quiet:
            print(f"Wrote stem OGG:   {stem_path}")


def _apply_sidechain_and_mix(
    tracks: dict[str, np.ndarray],
    sc_trigger: np.ndarray,
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Apply sidechain ducking, enforce bass dropouts, and apply LockState/Perform FX."""
    sc_bass = compute_sidechain_envelope(
        sc_trigger, duck_depth=0.64, release_ms=95.0, sample_rate=SAMPLE_RATE
    )
    sc_porta = compute_sidechain_envelope(
        sc_trigger, duck_depth=0.44, release_ms=105.0, sample_rate=SAMPLE_RATE
    )
    tracks["reese_bass"] *= sc_bass[:, np.newaxis]
    tracks["buzzy_porta"] *= sc_porta[:, np.newaxis]
    _enforce_bass_dropouts(tracks["reese_bass"])

    scaled_stems = {
        t_name: tracks[t_name] * np.float32(TRACK_MIX_GAINS[t_name]) for t_name in TRACK_NAMES
    }
    base_mix = make_stereo_buffer(TOTAL_SAMPLES)
    for t_name in TRACK_NAMES:
        base_mix += scaled_stems[t_name]
    morphed_mix = _apply_scene_morphs_and_perform_fx(base_mix, scaled_stems)
    return scaled_stems, morphed_mix


def render_track(
    output_dir: Path | None = None,
    export_stems: bool = False,
    quiet: bool = False,
) -> dict:
    """Render the full 192-bar (05:29) 140 BPM Skeleton Extended track to OGG + stems & map."""
    target_dir = Path(output_dir) if output_dir is not None else OUTPUT_DIR
    target_dir.mkdir(parents=True, exist_ok=True)

    if not quiet:
        print(
            f"Rendering {TRACK_TITLE} ({TOTAL_BARS} bars / "
            f"{TOTAL_DURATION_SECONDS:.2f}s @ {BPM} BPM)..."
        )
        print("  [1/6] Extended phonk drums (intro hats, main/max, half-time stomp & risers)...")
    drums_full, sc_trigger = _render_extended_drums()

    if not quiet:
        print("  [2/6] Heavy sustained Reese bass (165-240ms cutouts + 2x 16-bar 0.0 dropouts)...")
    tracks: dict[str, np.ndarray] = {
        "drums_phonk": drums_full,
        "reese_bass": render_extended_reese_track(TOTAL_SAMPLES),
        "grunge_cowbell": make_stereo_buffer(TOTAL_SAMPLES),
        "beepy_glitch": make_stereo_buffer(TOTAL_SAMPLES),
        "buzzy_porta": make_stereo_buffer(TOTAL_SAMPLES),
        "chorus_hook": make_stereo_buffer(TOTAL_SAMPLES),
    }

    if not quiet:
        print("  [3/6] Synthesizing cowbell, beepy glitch, buzzy portamento & +4st chorus clips...")
    _populate_melodic_tracks(tracks)
    _apply_abyss_reverb(tracks)

    if not quiet:
        print("  [4/6] Applying sidechain ducking, LockState morphs & Perform FX...")
    scaled_stems, morphed_mix = _apply_sidechain_and_mix(tracks, sc_trigger)

    if not quiet:
        print("  [5/6] Mixing master bus (phonk saturation + -0.6 dBFS normalization)...")
    master_audio, norm_scale = apply_master_bus(morphed_mix, target_dbfs=-0.6)

    write_ogg(target_dir / MASTER_OGG_PATH.name, master_audio, sample_rate=SAMPLE_RATE)
    if not quiet:
        print(f"  [6/6] Wrote master OGG: {target_dir / MASTER_OGG_PATH.name}")
    if export_stems:
        _write_stems(target_dir, scaled_stems, norm_scale, quiet=quiet)

    arrangement_map = build_arrangement_map()
    with (target_dir / ARRANGEMENT_MAP_PATH.name).open("w", encoding="utf-8") as fh:
        json.dump(arrangement_map, fh, indent=2)
    if not quiet:
        print(f"Wrote timeline:   {target_dir / ARRANGEMENT_MAP_PATH.name}")
        print_summary_table(arrangement_map)

    return arrangement_map


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Render the 192-bar (05:29) 140 BPM Skeleton Extended aggressive phonk track."
    )
    parser.add_argument(
        "--stems",
        action="store_true",
        help="Also export individual stem OGGs (output/skeleton_extended/stem_*.ogg).",
    )
    return parser.parse_args()


def main() -> None:
    """CLI entrypoint when running tracks/skeleton/song_extended.py directly."""
    args = _parse_args()
    render_track(output_dir=OUTPUT_DIR, export_stems=args.stems, quiet=False)


if __name__ == "__main__":
    main()
