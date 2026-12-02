# SPDX-License-Identifier: CC-BY-SA-4.0
# Copyright 2026 Dustin Massop
"""Baile Phonk shared renderer for regular (48b), slow (45b) & extended (156b) variants."""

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
    effect_dotted_delay,
    highpass_sweep,
    lowpass_sweep,
    make_stereo_buffer,
    resonant_lowpass,
    soft_clip,
    stereo_reverb_swell,
)
from tracks.baile_phonk.config import (
    BEATS_PER_BAR,
    EXTENDED_CONFIG,
    REGULAR_CONFIG,
    ROOT_NOTE,
    SAMPLE_RATE,
    SCALE,
    SLOW_CONFIG,
    TRACK_NAMES,
    VARIANTS,
    VariantConfig,
    format_timestamp,
)
from tracks.baile_phonk.patterns import (
    drums_baile_build,
    drums_baile_halftime,
    drums_baile_intro,
    drums_baile_main,
    main_melody_loop,
    make_hat_roll_riser_1beat,
    make_stereo_fx_accent_loop,
    make_tamborzao_turnaround_1beat,
    make_timestretch_fill_1bar,
    make_timestretch_fill_2bar,
    mid_bass_loop,
    octave_backup_loop,
    perc_tamborzao_groove,
    sub_bass_loop,
    sustain_bed_loop,
)


@dataclass(frozen=True)
class SectionSpec:
    """Named structural section spanning 1-based inclusive bars [start_bar, end_bar]."""

    name: str
    start_bar: int
    end_bar: int
    drive_range: tuple[float, float]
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


# ---------------------------------------------------------------------------
# Section Plans (Regular 3x16b, Slow 45b, Extended 8-section 156b)
# ---------------------------------------------------------------------------

SECTIONS_REGULAR: tuple[SectionSpec, ...] = (
    SectionSpec(
        "Baile Lock-In",
        1,
        16,
        (1.32, 1.46),
        "LPF Open -> HPF Lift",
        "Driving kick & tamborzao lock with catchy G minor hook, octave accents & pre-drop HPF",
    ),
    SectionSpec(
        "Phrygian Switch & Sweep",
        17,
        32,
        (1.44, 1.54),
        "Phrygian + HPF/Rev Arch",
        "Phrygian drop bars 17-24, followed by HPF arch + stereo reverb swell & sustain bed",
    ),
    SectionSpec(
        "Max Bailao Climax",
        33,
        48,
        (1.50, 1.60),
        "Max Drive -> LPF Outro",
        "Peak bus_soft_clip drive, full +1/+2 oct shimmer, closing 4-bar resonant LPF sweep",
    ),
)

SECTIONS_SLOW: tuple[SectionSpec, ...] = (
    SectionSpec(
        "Slowed Intro & Deep Lock",
        1,
        16,
        (1.34, 1.48),
        "Resonant LPF + Deep Sub",
        "96 BPM slowed resonant LPF sweep into heavy sub weight & lush dotted-8th reverb tails",
    ),
    SectionSpec(
        "Hypnotic Drop & Wash",
        17,
        32,
        (1.46, 1.56),
        "Phrygian + Lush Reverb",
        "Deep Phrygian groove bars 17-24, blooming into resonant HPF arch & wide reverb wash",
    ),
    SectionSpec(
        "Heavy Sub Climax & Fade",
        33,
        45,
        (1.50, 1.60),
        "Heavy Sub -> Reverb Tail",
        "Maximum slowed sub punch peaking at 1.60x drive, melting into a 5-bar reverb outro",
    ),
)

SECTIONS_EXTENDED: tuple[SectionSpec, ...] = (
    SectionSpec(
        "Intro Sweep",
        1,
        16,
        (1.30, 1.38),
        "Resonant LPF 650->3600 Hz",
        "Filtered intro drums, tamborzao pulse & catchy hook opening smoothly into full bandwidth",
    ),
    SectionSpec(
        "Groove Lock",
        17,
        36,
        (1.36, 1.46),
        "Steady Bass + Pre-Drop HPF",
        "Grounded root/fifth bass locks to kick, octave backup Bar 25, 2-bar cutout Bars 35-36",
    ),
    SectionSpec(
        "Main Drop",
        37,
        60,
        (1.46, 1.56),
        "Phrygian Drop + Drive",
        "Full Brazilian phonk drop with Eb5 turnaround, 32nd hat rolls & Bar 60 cutout break",
    ),
    SectionSpec(
        "Tamborzao Perc & HPF Breakdown",
        61,
        80,
        (1.30, 1.42),
        "1-Bar HPF Entry -> 190 Hz",
        "Bass drops out for atabaque spotlight: 1-bar HPF spike relaxing to warm 190 Hz + Bar 80 fill",
    ),
    SectionSpec(
        "Half-Time Sub Bridge",
        81,
        96,
        (1.32, 1.42),
        "Half-Time Sub + Lush Pad",
        "Seismic sustained half-time sub, sparse groove, warm sustain bed & stutter bell echoes",
    ),
    SectionSpec(
        "Knob-Twist Riser",
        97,
        112,
        (1.40, 1.52),
        "HPF Build + 2-Bar Cutout",
        "Continuous filter climb & 2-bar kick/bass cutout Bars 111-112 with time-stretched burst",
    ),
    SectionSpec(
        "Climax Drop",
        113,
        140,
        (1.50, 1.60),
        "Peak Drive 1.60x + +2 Oct",
        "Maximum bailao energy with full +1/+2 oct shimmer, stereo perc accents & driving groove",
    ),
    SectionSpec(
        "Progressive Mute-Out Outro",
        141,
        156,
        (1.44, 1.30),
        "4-Bar Mute-Outs + LPF",
        "Live-looper mute-outs every 4 bars with closing LPF sweep & fading stereo reverb tail",
    ),
)

SECTIONS_BY_VARIANT: dict[str, tuple[SectionSpec, ...]] = {
    "regular": SECTIONS_REGULAR,
    "slow": SECTIONS_SLOW,
    "extended": SECTIONS_EXTENDED,
}


# 1-Bar & 2-Bar Structural Kick/Bass Cutouts + Strategic Time-Stretched Fills
# Tuple: (start_bar_1based, end_bar_1based_inclusive, kind)
CUTOUTS_BY_VARIANT: dict[str, tuple[tuple[int, int, str], ...]] = {
    "regular": (
        (15, 16, "timestretch_2bar"),
        (32, 32, "timestretch_1bar"),
    ),
    "slow": (
        (15, 16, "timestretch_2bar"),
        (32, 32, "timestretch_1bar"),
    ),
    "extended": (
        (15, 16, "timestretch_2bar"),
        (35, 36, "timestretch_2bar"),
        (60, 60, "timestretch_1bar"),
        (80, 80, "timestretch_1bar"),
        (111, 112, "timestretch_2bar"),
    ),
}

# 1-Beat Turnaround Plans (Every 8 Bars — excluding bars owned by full 1/2-bar cutouts)
TURNAROUNDS_BY_VARIANT: dict[str, tuple[tuple[int, str], ...]] = {
    "regular": (
        (8, "tamborzao_fill"),
        (24, "dropout"),
        (40, "tamborzao_fill"),
    ),
    "slow": (
        (8, "tamborzao_fill"),
        (24, "dropout"),
        (40, "tamborzao_fill"),
    ),
    "extended": (
        (8, "tamborzao_fill"),
        (24, "tamborzao_fill"),
        (32, "dropout"),
        (44, "tamborzao_fill"),
        (52, "dropout"),
        (68, "tamborzao_fill"),
        (76, "hat_roll_riser"),
        (88, "tamborzao_fill"),
        (96, "dropout"),
        (104, "tamborzao_fill"),
        (120, "tamborzao_fill"),
        (128, "dropout"),
        (136, "hat_roll_riser"),
        (144, "tamborzao_fill"),
    ),
}


# ---------------------------------------------------------------------------
# Declarative Arrangement Grids (Strictly Harmonized — Zero Clashing Notes)
# ---------------------------------------------------------------------------


def _grid_regular() -> dict[str, tuple[TrackBlock, ...]]:
    """48-bar (3 x 16-bar) regular Baile Phonk grid (136 BPM, 84.70s)."""
    return {
        "drums_baile": (
            TrackBlock(1, 4, "drums_intro", gain_start=0.86, gain_end=0.96),
            TrackBlock(5, 16, "drums_main", gain_start=0.98, gain_end=1.02),
            TrackBlock(17, 24, "drums_climax", gain_start=1.02, gain_end=1.05),
            TrackBlock(25, 30, "drums_intro", gain_start=0.82, gain_end=0.92),
            TrackBlock(31, 32, "drums_build", gain_start=0.94, gain_end=1.06),
            TrackBlock(33, 44, "drums_climax", gain_start=1.06, gain_end=1.10),
            TrackBlock(
                45, 48, "drums_main", gain_start=0.92, gain_end=0.14, lp_sweep=(9500.0, 1200.0)
            ),
        ),
        "perc_tamborzao": (
            TrackBlock(1, 4, "perc_sparse", gain_start=0.72, gain_end=0.88),
            TrackBlock(5, 16, "perc_main", gain_start=0.94, gain_end=1.00),
            TrackBlock(17, 24, "perc_main", gain_start=1.02, gain_end=1.06),
            TrackBlock(25, 32, "perc_spotlight", gain_start=0.92, gain_end=1.02),
            TrackBlock(33, 44, "perc_main", gain_start=1.04, gain_end=1.08),
            TrackBlock(45, 48, "perc_sparse", gain_start=0.86, gain_end=0.12),
        ),
        "sub_bass": (
            TrackBlock(1, 4, "sub_steady", gain_start=0.76, gain_end=0.92),
            TrackBlock(5, 16, "sub_steady", gain_start=0.98, gain_end=1.02),
            TrackBlock(17, 24, "sub_steady", gain_start=1.04, gain_end=1.08),
            # Bars 25-28 brief sub dropout for HPF breakdown lift; returns Bar 29-31
            TrackBlock(29, 31, "sub_steady", gain_start=0.65, gain_end=0.96),
            TrackBlock(33, 44, "sub_steady", gain_start=1.06, gain_end=1.10),
            TrackBlock(45, 48, "sub_steady", gain_start=0.90, gain_end=0.10),
        ),
        "mid_bass": (
            TrackBlock(
                1, 4, "mid_steady", gain_start=0.55, gain_end=0.86, lp_sweep=(240.0, 520.0)
            ),
            TrackBlock(5, 16, "mid_steady", gain_start=0.94, gain_end=1.00),
            TrackBlock(17, 24, "mid_steady", gain_start=1.02, gain_end=1.06),
            TrackBlock(29, 31, "mid_steady", gain_start=0.62, gain_end=0.94),
            TrackBlock(33, 44, "mid_steady", gain_start=1.04, gain_end=1.08),
            TrackBlock(
                45, 48, "mid_steady", gain_start=0.84, gain_end=0.08, lp_sweep=(500.0, 220.0)
            ),
        ),
        "main_melody": (
            TrackBlock(
                1,
                4,
                "main_melody_a",
                gain_start=0.72,
                gain_end=0.96,
                lp_sweep=(950.0, 3800.0),
                resonant_bloom=True,
            ),
            TrackBlock(5, 16, "main_melody_a", gain_start=0.98, gain_end=1.02),
            # Hook B (Phrygian Ab4->G4) strictly on sustain-free drop bars 17-24 & 33-40
            TrackBlock(17, 24, "main_melody_b", gain_start=1.02, gain_end=1.06),
            TrackBlock(25, 32, "main_melody_a", gain_start=0.86, gain_end=0.98),
            TrackBlock(33, 40, "main_melody_b", gain_start=1.04, gain_end=1.08),
            TrackBlock(41, 44, "main_melody_a", gain_start=1.04, gain_end=1.06),
            TrackBlock(
                45,
                48,
                "main_melody_a",
                gain_start=0.90,
                gain_end=0.08,
                lp_sweep=(3600.0, 520.0),
            ),
        ),
        "octave_backup": (
            TrackBlock(9, 16, "octave_backup_a", gain_start=0.58, gain_end=0.82),
            TrackBlock(17, 24, "octave_backup_b", gain_start=0.84, gain_end=0.94),
            TrackBlock(25, 32, "octave_backup_a_soft", gain_start=0.68, gain_end=0.82),
            TrackBlock(33, 40, "octave_backup_b", gain_start=0.92, gain_end=1.00),
            TrackBlock(41, 44, "octave_backup_a", gain_start=0.94, gain_end=0.98),
        ),
        "sustain_bed": (
            # Enters sparsely only on select consonant Hook A phrases & breakdown
            TrackBlock(9, 16, "sustain_sparse", gain_start=0.45, gain_end=0.72),
            TrackBlock(25, 30, "sustain_full", gain_start=0.78, gain_end=0.86),
            TrackBlock(41, 44, "sustain_sparse", gain_start=0.68, gain_end=0.76),
            TrackBlock(
                45, 48, "sustain_sparse", gain_start=0.65, gain_end=0.05, lp_sweep=(1100.0, 360.0)
            ),
        ),
    }


def _grid_slow() -> dict[str, tuple[TrackBlock, ...]]:
    """45-bar super-slowed Baile Phonk grid (96 BPM, 112.50s) with deeper filters & lush tails."""
    return {
        "drums_baile": (
            TrackBlock(
                1, 4, "drums_intro", gain_start=0.78, gain_end=0.94, lp_sweep=(1200.0, 7200.0)
            ),
            TrackBlock(5, 16, "drums_main", gain_start=0.98, gain_end=1.02),
            TrackBlock(17, 24, "drums_climax", gain_start=1.02, gain_end=1.06),
            TrackBlock(25, 30, "drums_halftime", gain_start=0.88, gain_end=0.94),
            TrackBlock(31, 32, "drums_build", gain_start=0.94, gain_end=1.04),
            TrackBlock(33, 40, "drums_climax", gain_start=1.06, gain_end=1.10),
            TrackBlock(
                41, 43, "drums_main", gain_start=0.88, gain_end=0.18, lp_sweep=(6800.0, 900.0)
            ),
        ),
        "perc_tamborzao": (
            TrackBlock(1, 4, "perc_sparse", gain_start=0.68, gain_end=0.86),
            TrackBlock(5, 16, "perc_main", gain_start=0.94, gain_end=1.00),
            TrackBlock(17, 24, "perc_main", gain_start=1.02, gain_end=1.06),
            TrackBlock(25, 32, "perc_spotlight", gain_start=0.90, gain_end=1.00),
            TrackBlock(33, 40, "perc_main", gain_start=1.04, gain_end=1.08),
            TrackBlock(41, 44, "perc_sparse", gain_start=0.80, gain_end=0.10),
        ),
        "sub_bass": (
            TrackBlock(1, 4, "sub_halftime", gain_start=0.72, gain_end=0.94),
            TrackBlock(5, 16, "sub_steady", gain_start=1.02, gain_end=1.08),
            TrackBlock(17, 24, "sub_steady", gain_start=1.08, gain_end=1.12),
            TrackBlock(25, 31, "sub_halftime", gain_start=0.86, gain_end=1.00),
            TrackBlock(33, 40, "sub_steady", gain_start=1.10, gain_end=1.14),
            TrackBlock(41, 44, "sub_halftime", gain_start=0.96, gain_end=0.08),
        ),
        "mid_bass": (
            TrackBlock(
                1, 4, "mid_halftime", gain_start=0.48, gain_end=0.82, lp_sweep=(200.0, 380.0)
            ),
            TrackBlock(5, 16, "mid_steady", gain_start=0.92, gain_end=0.98),
            TrackBlock(17, 24, "mid_steady", gain_start=1.00, gain_end=1.04),
            TrackBlock(25, 31, "mid_halftime", gain_start=0.74, gain_end=0.90),
            TrackBlock(33, 40, "mid_steady", gain_start=1.02, gain_end=1.06),
            TrackBlock(
                41, 43, "mid_halftime", gain_start=0.78, gain_end=0.08, lp_sweep=(380.0, 190.0)
            ),
        ),
        "main_melody": (
            TrackBlock(
                1,
                4,
                "main_melody_a",
                gain_start=0.68,
                gain_end=0.96,
                lp_sweep=(480.0, 2150.0),
                resonant_bloom=True,
            ),
            TrackBlock(5, 16, "main_melody_a", gain_start=0.96, gain_end=1.00),
            TrackBlock(17, 24, "main_melody_b", gain_start=1.00, gain_end=1.04),
            TrackBlock(25, 32, "main_melody_a", gain_start=0.84, gain_end=0.96),
            TrackBlock(33, 36, "main_melody_b", gain_start=1.02, gain_end=1.06),
            TrackBlock(37, 40, "main_melody_a", gain_start=1.02, gain_end=1.04),
            TrackBlock(
                41,
                45,
                "main_melody_a",
                gain_start=0.88,
                gain_end=0.03,
                lp_sweep=(2150.0, 340.0),
                resonant_bloom=True,
            ),
        ),
        "octave_backup": (
            TrackBlock(9, 16, "octave_backup_a_soft", gain_start=0.62, gain_end=0.86),
            TrackBlock(17, 24, "octave_backup_b_soft", gain_start=0.82, gain_end=0.92),
            TrackBlock(25, 32, "octave_backup_a_soft", gain_start=0.76, gain_end=0.88),
            TrackBlock(33, 36, "octave_backup_b_soft", gain_start=0.88, gain_end=0.96),
            TrackBlock(37, 40, "octave_backup_a_soft", gain_start=0.90, gain_end=0.94),
            TrackBlock(
                41,
                44,
                "octave_backup_a_soft",
                gain_start=0.72,
                gain_end=0.08,
                lp_sweep=(2400.0, 620.0),
            ),
        ),
        "sustain_bed": (
            TrackBlock(1, 4, "sustain_sparse", gain_start=0.45, gain_end=0.70),
            TrackBlock(9, 16, "sustain_sparse", gain_start=0.58, gain_end=0.76),
            TrackBlock(25, 32, "sustain_full", gain_start=0.82, gain_end=0.92),
            TrackBlock(37, 40, "sustain_sparse", gain_start=0.72, gain_end=0.80),
            TrackBlock(
                41, 45, "sustain_full", gain_start=0.78, gain_end=0.04, lp_sweep=(900.0, 290.0)
            ),
        ),
    }


def _grid_extended() -> dict[str, tuple[TrackBlock, ...]]:
    """156-bar (4m 35s) 8-section live-looper Baile Phonk grid (136 BPM)."""
    return {
        "drums_baile": (
            # 1) Intro Sweep (1-16)
            TrackBlock(
                1, 8, "drums_intro", gain_start=0.42, gain_end=0.88, lp_sweep=(1200.0, 11500.0)
            ),
            TrackBlock(9, 16, "drums_intro", gain_start=0.90, gain_end=1.00),
            # 2) Groove Lock (17-36)
            TrackBlock(17, 36, "drums_main", gain_start=0.98, gain_end=1.04),
            # 3) Main Drop (37-60)
            TrackBlock(37, 60, "drums_climax", gain_start=1.04, gain_end=1.08),
            # 4) Tamborzao Perc & HPF Breakdown (61-80)
            TrackBlock(
                65, 72, "drums_intro", gain_start=0.45, gain_end=0.82, lp_sweep=(1400.0, 9500.0)
            ),
            TrackBlock(73, 80, "drums_main", gain_start=0.88, gain_end=0.98),
            # 5) Half-Time Sub Bridge (81-96)
            TrackBlock(81, 96, "drums_halftime", gain_start=0.94, gain_end=1.00),
            # 6) Knob-Twist Riser (97-112)
            TrackBlock(97, 108, "drums_main", gain_start=0.98, gain_end=1.04),
            TrackBlock(109, 112, "drums_build", gain_start=1.02, gain_end=1.10),
            # 7) Climax Drop (113-140)
            TrackBlock(113, 140, "drums_climax", gain_start=1.06, gain_end=1.10),
            # 8) Progressive Mute-Out Outro (141-156)
            TrackBlock(141, 148, "drums_main", gain_start=0.96, gain_end=0.82),
            TrackBlock(
                149, 152, "drums_intro", gain_start=0.78, gain_end=0.16, lp_sweep=(9000.0, 1100.0)
            ),
        ),
        "perc_tamborzao": (
            TrackBlock(1, 8, "perc_sparse", gain_start=0.58, gain_end=0.86),
            TrackBlock(9, 16, "perc_main", gain_start=0.86, gain_end=0.96),
            TrackBlock(17, 36, "perc_main", gain_start=0.96, gain_end=1.02),
            TrackBlock(37, 60, "perc_main", gain_start=1.02, gain_end=1.08),
            # Tamborzao spotlight centerpiece in Breakdown (61-80)
            TrackBlock(61, 80, "perc_spotlight", gain_start=1.04, gain_end=1.10),
            TrackBlock(81, 96, "perc_sparse", gain_start=0.74, gain_end=0.86),
            TrackBlock(97, 112, "perc_main", gain_start=0.94, gain_end=1.06),
            TrackBlock(113, 140, "perc_main", gain_start=1.04, gain_end=1.10),
            TrackBlock(141, 148, "perc_main", gain_start=0.94, gain_end=0.82),
            TrackBlock(149, 156, "perc_sparse", gain_start=0.76, gain_end=0.06),
        ),
        "sub_bass": (
            # Intro Sweep: gentle sub pulse enters Bar 9
            TrackBlock(9, 16, "sub_halftime", gain_start=0.55, gain_end=0.88),
            # Groove Lock & Main Drop
            TrackBlock(17, 36, "sub_steady", gain_start=0.98, gain_end=1.02),
            TrackBlock(37, 60, "sub_steady", gain_start=1.04, gain_end=1.08),
            # Breakdown: muted Bars 61-72, returns Bars 73-80
            TrackBlock(73, 80, "sub_steady", gain_start=0.68, gain_end=0.96),
            # Half-Time Sub Bridge: seismic sustained sub
            TrackBlock(81, 96, "sub_halftime", gain_start=1.02, gain_end=1.06),
            # Knob-Twist Riser: steady push up to Bar 111, silent Bar 112 before Climax slam!
            TrackBlock(97, 111, "sub_steady", gain_start=0.96, gain_end=1.04),
            # Climax Drop
            TrackBlock(113, 140, "sub_steady", gain_start=1.06, gain_end=1.12),
            # Progressive Mute-Out Outro: stays through Bar 152, fades smoothly
            TrackBlock(141, 148, "sub_steady", gain_start=0.96, gain_end=0.84),
            TrackBlock(149, 152, "sub_halftime", gain_start=0.80, gain_end=0.10),
        ),
        "mid_bass": (
            TrackBlock(
                9, 16, "mid_halftime", gain_start=0.38, gain_end=0.78, lp_sweep=(220.0, 480.0)
            ),
            TrackBlock(17, 36, "mid_steady", gain_start=0.94, gain_end=1.00),
            TrackBlock(37, 60, "mid_steady", gain_start=1.02, gain_end=1.06),
            TrackBlock(
                73, 80, "mid_steady", gain_start=0.56, gain_end=0.94, lp_sweep=(260.0, 520.0)
            ),
            TrackBlock(81, 96, "mid_halftime", gain_start=0.86, gain_end=0.94),
            TrackBlock(97, 111, "mid_steady", gain_start=0.92, gain_end=1.02),
            TrackBlock(113, 140, "mid_steady", gain_start=1.04, gain_end=1.10),
            # Mutes out at Bar 145 in Progressive Mute-Out Outro
            TrackBlock(
                141, 144, "mid_steady", gain_start=0.90, gain_end=0.34, lp_sweep=(520.0, 240.0)
            ),
        ),
        "main_melody": (
            # Intro Sweep: resonant LPF opening 650 -> 3600 Hz
            TrackBlock(
                1,
                16,
                "main_melody_a",
                gain_start=0.52,
                gain_end=0.98,
                lp_sweep=(650.0, 3600.0),
                resonant_bloom=True,
            ),
            # Groove Lock: catchy Hook A
            TrackBlock(17, 36, "main_melody_a", gain_start=0.98, gain_end=1.02),
            # Main Drop: Phrygian Hook B (37-52, sustain muted!), Hook A (53-60, sustain lift)
            TrackBlock(37, 52, "main_melody_b", gain_start=1.02, gain_end=1.06),
            TrackBlock(53, 60, "main_melody_a", gain_start=1.02, gain_end=1.04),
            # Breakdown: rests Bars 61-68 so tamborzao shines; filtered Hook A re-enters 69-80
            TrackBlock(
                69, 80, "main_melody_a", gain_start=0.58, gain_end=0.92, lp_sweep=(900.0, 3400.0)
            ),
            # Half-Time Sub Bridge: warm mellow Hook A Bars 85-96
            TrackBlock(
                85, 96, "main_melody_a", gain_start=0.78, gain_end=0.90, lp_sweep=(1500.0, 2900.0)
            ),
            # Knob-Twist Riser: resonant opening sweep into Climax
            TrackBlock(
                97,
                112,
                "main_melody_a",
                gain_start=0.84,
                gain_end=1.04,
                lp_sweep=(1100.0, 4200.0),
                resonant_bloom=True,
            ),
            # Climax Drop: Phrygian Hook B (113-128, sustain muted!), Hook A (129-140, sustain lift)
            TrackBlock(113, 128, "main_melody_b", gain_start=1.04, gain_end=1.10),
            TrackBlock(129, 140, "main_melody_a", gain_start=1.06, gain_end=1.08),
            # Progressive Mute-Out Outro: closing LPF sweeps through Bar 152
            TrackBlock(
                141, 148, "main_melody_a", gain_start=0.94, gain_end=0.68, lp_sweep=(3400.0, 1400.0)
            ),
            TrackBlock(
                149, 152, "main_melody_a", gain_start=0.66, gain_end=0.10, lp_sweep=(1400.0, 420.0)
            ),
        ),
        "octave_backup": (
            TrackBlock(25, 36, "octave_backup_a", gain_start=0.56, gain_end=0.86),
            TrackBlock(37, 52, "octave_backup_b", gain_start=0.86, gain_end=0.96),
            TrackBlock(53, 60, "octave_backup_a", gain_start=0.88, gain_end=0.92),
            # Shimmering soft bells across Breakdown & Half-Time Bridge
            TrackBlock(61, 80, "octave_backup_a_soft", gain_start=0.72, gain_end=0.88),
            TrackBlock(81, 96, "octave_backup_a_soft", gain_start=0.70, gain_end=0.82),
            TrackBlock(105, 112, "octave_backup_a", gain_start=0.66, gain_end=0.96),
            TrackBlock(113, 128, "octave_backup_b", gain_start=0.92, gain_end=1.02),
            TrackBlock(129, 140, "octave_backup_a", gain_start=0.96, gain_end=1.00),
            # First melodic layer muted in Outro (active 141-144 only)
            TrackBlock(141, 144, "octave_backup_a_soft", gain_start=0.76, gain_end=0.18),
        ),
        "sustain_bed": (
            # Sparsely placed strictly on select Hook A phrases, Breakdown, Bridge & Outro
            TrackBlock(9, 16, "sustain_sparse", gain_start=0.38, gain_end=0.68),
            TrackBlock(53, 60, "sustain_sparse", gain_start=0.60, gain_end=0.76),
            TrackBlock(61, 76, "sustain_full", gain_start=0.76, gain_end=0.88),
            TrackBlock(81, 96, "sustain_full", gain_start=0.82, gain_end=0.90),
            TrackBlock(129, 140, "sustain_sparse", gain_start=0.70, gain_end=0.82),
            TrackBlock(
                141, 156, "sustain_sparse", gain_start=0.74, gain_end=0.03, lp_sweep=(1250.0, 320.0)
            ),
        ),
    }


ARRANGEMENT_GRIDS: dict[str, dict[str, tuple[TrackBlock, ...]]] = {
    "regular": _grid_regular(),
    "slow": _grid_slow(),
    "extended": _grid_extended(),
}

# Mix balance gains (heavy forward bass bus, punchy drums/atabaque, tight 3-note staccato hook)
TRACK_MIX_GAINS: dict[str, float] = {
    "drums_baile": 1.04,
    "perc_tamborzao": 0.90,
    "sub_bass": 1.00,
    "mid_bass": 1.00,
    "main_melody": 0.90,
    "octave_backup": 0.68,
    "sustain_bed": 0.36,
}


# ---------------------------------------------------------------------------
# Knob-Automation Documentation Metadata (Per Variant)
# ---------------------------------------------------------------------------


def _knob_automations_for(variant_key: str) -> tuple[dict[str, object], ...]:
    """Return documented knob-twisting automations for arrangement_map.json."""
    if variant_key == "slow":
        return (
            {
                "name": "Slowed Intro Resonant LPF Open",
                "effect": "lowpass_sweep",
                "target": "main_melody, drums_baile",
                "start_bar": 1,
                "end_bar": 4,
                "range": "480 Hz -> 2150 Hz (resonant)",
            },
            {
                "name": "Pre-Drop HPF Thinning Sweep",
                "effect": "highpass_sweep",
                "target": "melodic_bus, perc_tamborzao",
                "start_bar": 15,
                "end_bar": 16,
                "range": "75 Hz -> 880 Hz",
            },
            {
                "name": "Hypnotic Wash HPF Arch & Lush Reverb Swell",
                "effect": "stereo_reverb_swell",
                "target": "melodic_bus",
                "start_bar": 25,
                "end_bar": 32,
                "range": "HPF 65->950->65 Hz, reverb wet 0.24 -> 0.62",
            },
            {
                "name": "Bass Bus Soft-Clip Drive Breath",
                "effect": "bus_soft_clip",
                "target": "sub_bass + mid_bass",
                "start_bar": 1,
                "end_bar": 45,
                "range": "sub_gain=1.50, mid_gain=0.52, drive 1.34 -> 1.60 (pre-clip ~1.4-1.55)",
            },
            {
                "name": "Slowed Closing LPF & Reverb Tail Fade",
                "effect": "lowpass_sweep",
                "target": "main_melody, sustain_bed",
                "start_bar": 41,
                "end_bar": 45,
                "range": "2150 Hz -> 340 Hz, reverb wet 0.30 -> 0.65",
            },
        )
    if variant_key == "extended":
        return (
            {
                "name": "Intro Resonant LPF Open",
                "effect": "lowpass_sweep",
                "target": "main_melody, drums_baile",
                "start_bar": 1,
                "end_bar": 16,
                "range": "650 Hz -> 3600 Hz",
            },
            {
                "name": "Groove Lock Pre-Drop HPF Sweep",
                "effect": "highpass_sweep",
                "target": "melodic_bus, perc_tamborzao",
                "start_bar": 35,
                "end_bar": 36,
                "range": "80 Hz -> 1050 Hz",
            },
            {
                "name": "Tamborzao Breakdown 1-Bar HPF Entry & Warm Body",
                "effect": "highpass_sweep",
                "target": "melodic_bus",
                "start_bar": 61,
                "end_bar": 80,
                "range": "Bar 61 entry spike 180->1150->195 Hz (1.76s), then warm 195->165 Hz",
            },
            {
                "name": "Knob-Twist Riser HPF & Reverb Snap",
                "effect": "stereo_reverb_swell",
                "target": "melodic_bus, perc_tamborzao",
                "start_bar": 105,
                "end_bar": 112,
                "range": "HPF 80->1400 Hz, reverb wet 0.18 -> 0.56 -> dry",
            },
            {
                "name": "Bass Bus Soft-Clip Drive Automation",
                "effect": "bus_soft_clip",
                "target": "sub_bass + mid_bass",
                "start_bar": 1,
                "end_bar": 156,
                "range": "sub_gain=1.50, mid_gain=0.52, drive 1.30 -> 1.60 (pre-clip ~1.4-1.55)",
            },
            {
                "name": "Progressive Mute-Out Closing LPF & Reverb Tail",
                "effect": "lowpass_sweep",
                "target": "main_melody, sustain_bed",
                "start_bar": 141,
                "end_bar": 156,
                "range": "3400 Hz -> 420 Hz, reverb wet 0.18 -> 0.44",
            },
        )
    return (
        {
            "name": "Baile Lock-In LPF Open",
            "effect": "lowpass_sweep",
            "target": "main_melody",
            "start_bar": 1,
            "end_bar": 4,
            "range": "950 Hz -> 3800 Hz",
        },
        {
            "name": "Pre-Drop HPF Thinning Sweep",
            "effect": "highpass_sweep",
            "target": "melodic_bus, perc_tamborzao",
            "start_bar": 15,
            "end_bar": 16,
            "range": "80 Hz -> 920 Hz",
        },
        {
            "name": "Switch-Up HPF Arch & Stereo Reverb Swell",
            "effect": "stereo_reverb_swell",
            "target": "melodic_bus",
            "start_bar": 25,
            "end_bar": 32,
            "range": "HPF 70->1150->70 Hz, reverb wet 0.14 -> 0.50",
        },
        {
            "name": "Bass Bus Soft-Clip Drive Automation",
            "effect": "bus_soft_clip",
            "target": "sub_bass + mid_bass",
            "start_bar": 1,
            "end_bar": 48,
            "range": "sub_gain=1.50, mid_gain=0.52, drive 1.32 -> 1.60 (pre-clip ~1.4-1.55)",
        },
        {
            "name": "Max Bailao Closing LPF Sweep",
            "effect": "lowpass_sweep",
            "target": "main_melody, drums_baile",
            "start_bar": 45,
            "end_bar": 48,
            "range": "3600 Hz -> 520 Hz",
        },
    )


# ---------------------------------------------------------------------------
# Clip Synthesis, Tiling, Turnarounds & Knob-Twisting Processors
# ---------------------------------------------------------------------------


def _build_clip_library(cfg: VariantConfig) -> dict[str, np.ndarray]:
    """Synthesize and cache every reusable 4-bar clip for the given variant."""
    builders: dict[str, Callable[[], np.ndarray]] = {
        "drums_intro": lambda: drums_baile_intro(bars=4, cfg=cfg),
        "drums_main": lambda: drums_baile_main(bars=4, climax=False, cfg=cfg),
        "drums_climax": lambda: drums_baile_main(bars=4, climax=True, cfg=cfg),
        "drums_halftime": lambda: drums_baile_halftime(bars=4, cfg=cfg),
        "drums_build": lambda: drums_baile_build(bars=4, cfg=cfg),
        "perc_sparse": lambda: perc_tamborzao_groove(bars=4, sparse=True, cfg=cfg),
        "perc_main": lambda: perc_tamborzao_groove(bars=4, spotlight=False, cfg=cfg),
        "perc_spotlight": lambda: perc_tamborzao_groove(bars=4, spotlight=True, cfg=cfg),
        "sub_steady": lambda: sub_bass_loop(bars=4, mode="steady", cfg=cfg),
        "sub_halftime": lambda: sub_bass_loop(bars=4, mode="halftime", cfg=cfg),
        "mid_steady": lambda: mid_bass_loop(bars=4, mode="steady", cfg=cfg),
        "mid_halftime": lambda: mid_bass_loop(bars=4, mode="halftime", cfg=cfg),
        "main_melody_a": lambda: main_melody_loop(bars=4, variant="a", cfg=cfg),
        "main_melody_b": lambda: main_melody_loop(bars=4, variant="b", cfg=cfg),
        "octave_backup_a": lambda: octave_backup_loop(bars=4, variant="a", mode="full", cfg=cfg),
        "octave_backup_b": lambda: octave_backup_loop(bars=4, variant="b", mode="full", cfg=cfg),
        "octave_backup_a_soft": lambda: octave_backup_loop(
            bars=4, variant="a", mode="soft", cfg=cfg
        ),
        "octave_backup_b_soft": lambda: octave_backup_loop(
            bars=4, variant="b", mode="soft", cfg=cfg
        ),
        "sustain_sparse": lambda: sustain_bed_loop(bars=4, sparse=True, cfg=cfg),
        "sustain_full": lambda: sustain_bed_loop(bars=4, sparse=False, cfg=cfg),
    }
    return {name: fn() for name, fn in builders.items()}


def section_for_bar(bar_number: int, variant_key: str = "regular") -> SectionSpec:
    """Return the SectionSpec containing a 1-based bar number for variant_key."""
    sections = SECTIONS_BY_VARIANT[variant_key]
    for sec in sections:
        if sec.start_bar <= bar_number <= sec.end_bar:
            return sec
    return sections[-1]


def _tile_clip(clip: np.ndarray, target_samples: int) -> np.ndarray:
    """Tile a loop clip to exact integer target_samples without phase drift."""
    c_len = clip.shape[0]
    if c_len <= 0 or target_samples <= 0:
        return make_stereo_buffer(target_samples)
    reps = (target_samples + c_len - 1) // c_len
    return np.tile(clip, (reps, 1))[:target_samples].astype(np.float32, copy=True)


def _render_block(
    block: TrackBlock,
    clip_lib: dict[str, np.ndarray],
    cfg: VariantConfig,
) -> np.ndarray:
    """Render a TrackBlock with linear gain automation & optional resonant LP sweep."""
    num_bars = block.end_bar - block.start_bar + 1
    n = num_bars * cfg.samples_per_bar
    seg = _tile_clip(clip_lib[block.clip], n)

    if block.lp_sweep is not None:
        f0, f1 = block.lp_sweep
        swept = lowpass_sweep(seg, f0, f1, order=4, sample_rate=SAMPLE_RATE)
        if block.resonant_bloom:
            res_mid = resonant_lowpass(
                seg, cutoff_hz=float(np.sqrt(f0 * f1)), resonance=0.38, sample_rate=SAMPLE_RATE
            )
            seg = (swept * np.float32(0.82) + res_mid * np.float32(0.18)).astype(np.float32)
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


def _crossfade_replace(
    dest: np.ndarray,
    s0: int,
    s1: int,
    processed: np.ndarray,
    xf_ms: float = 24.0,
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


def _mute_window(buf: np.ndarray, s0: int, s1: int, fade_n: int) -> None:
    """Zero out buf[s0:s1] with click-free edge ramps."""
    n = buf.shape[0]
    s0_c = max(0, min(n, s0))
    s1_c = max(s0_c, min(n, s1))
    if s1_c <= s0_c:
        return
    fo0 = max(0, s0_c - fade_n)
    if s0_c > fo0:
        ramp_dn = np.linspace(1.0, 0.0, s0_c - fo0, dtype=np.float32)[:, np.newaxis]
        buf[fo0:s0_c] *= ramp_dn
    buf[s0_c:s1_c] = 0.0
    fi1 = min(n, s1_c + fade_n)
    if fi1 > s1_c:
        ramp_up = np.linspace(0.0, 1.0, fi1 - s1_c, dtype=np.float32)[:, np.newaxis]
        buf[s1_c:fi1] *= ramp_up


def _apply_cutouts_and_timestretch_fills(
    tracks: dict[str, np.ndarray],
    cfg: VariantConfig,
) -> None:
    """Carve 1- and 2-bar kick/bass cutouts with strategic time-stretched percussion breaks."""
    drums = tracks["drums_baile"]
    perc = tracks["perc_tamborzao"]
    sub = tracks["sub_bass"]
    mid = tracks["mid_bass"]

    fill_1bar = make_timestretch_fill_1bar(cfg, seed=5601)
    fill_2bar = make_timestretch_fill_2bar(cfg, seed=5701)
    fade_n = max(4, int(0.005 * SAMPLE_RATE))

    for start_bar, end_bar, kind in CUTOUTS_BY_VARIANT[cfg.variant_key]:
        s0 = cfg.bar_to_sample(start_bar - 1)
        s1 = min(cfg.total_samples, cfg.bar_to_sample(end_bar))
        span = s1 - s0
        if span <= 0:
            continue

        # Completely mute kick & bass for the entire 1- or 2-bar structural cutout window
        for buf in (drums, sub, mid):
            _mute_window(buf, s0, s1, fade_n)

        # Isolate solo time-stretched atabaque / accelerating pancadao break on perc_tamborzao
        _mute_window(perc, s0, s1, fade_n)
        fill_src = fill_2bar if kind == "timestretch_2bar" else fill_1bar
        copy_n = min(span, fill_src.shape[0])
        perc[s0 : s0 + copy_n] += fill_src[:copy_n] * np.float32(1.02)


def _apply_turnarounds_and_ear_candy(
    tracks: dict[str, np.ndarray],
    cfg: VariantConfig,
) -> None:
    """Inject 1-beat 8-bar turnaround fills/dropouts & subtle stereo percussion ear candy."""
    drums = tracks["drums_baile"]
    perc = tracks["perc_tamborzao"]
    sub = tracks["sub_bass"]
    mid = tracks["mid_bass"]

    fill_1b = make_tamborzao_turnaround_1beat(cfg)
    riser_1b = make_hat_roll_riser_1beat(cfg, seed=4601)
    fade_n = max(4, int(0.006 * SAMPLE_RATE))

    for bar_num, kind in TURNAROUNDS_BY_VARIANT[cfg.variant_key]:
        bar_s0 = cfg.bar_to_sample(bar_num - 1)
        beat4_s0 = bar_s0 + cfg.samples_per_beat * 3
        bar_s1 = min(cfg.total_samples, bar_s0 + cfg.samples_per_bar)
        span = max(0, bar_s1 - beat4_s0)
        if span <= 0:
            continue

        if kind == "dropout":
            for buf in (drums, sub, mid):
                _mute_window(buf, beat4_s0, bar_s1, fade_n)
        elif kind == "tamborzao_fill":
            drums[beat4_s0:bar_s1] *= np.float32(0.35)
            perc[beat4_s0:bar_s1] *= np.float32(0.45)
            perc[beat4_s0 : beat4_s0 + min(span, fill_1b.shape[0])] += (
                fill_1b[: min(span, fill_1b.shape[0])] * np.float32(0.92)
            )
        elif kind == "hat_roll_riser":
            drums[beat4_s0 : beat4_s0 + min(span, riser_1b.shape[0])] += (
                riser_1b[: min(span, riser_1b.shape[0])] * np.float32(0.90)
            )

    # Layer subtle stereo woodblock ear-candy accents during energetic drop phrases
    fx_clip = make_stereo_fx_accent_loop(bars=4, cfg=cfg)
    accent_spans = (
        ((17, 24), (33, 44))
        if cfg.variant_key == "regular"
        else ((17, 24), (33, 40))
        if cfg.variant_key == "slow"
        else ((37, 59), (61, 79), (113, 140))
    )
    for sb, eb in accent_spans:
        s0 = cfg.bar_to_sample(sb - 1)
        s1 = min(cfg.total_samples, cfg.bar_to_sample(eb))
        perc[s0:s1] += _tile_clip(fx_clip, s1 - s0) * np.float32(0.42)

    # Apply structural 1-bar & 2-bar kick/bass cutouts + time-stretched percussion breaks last
    _apply_cutouts_and_timestretch_fills(tracks, cfg)


def _apply_hpf_window(
    buf: np.ndarray,
    s0: int,
    s1: int,
    low_hz: float,
    peak_hz: float,
    arch: bool = False,
) -> None:
    """Apply either a rising pre-drop HPF sweep or a smooth cosine HPF arch over [s0, s1]."""
    seg_len = s1 - s0
    if seg_len <= 0:
        return
    u = np.linspace(0.0, 1.0, seg_len, dtype=np.float64)
    shape = 0.5 * (1.0 - np.cos(2.0 * np.pi * u)) if arch else (u ** 1.5)
    curve = low_hz * ((peak_hz / low_hz) ** shape)
    proc = highpass_sweep(buf[s0:s1], curve, order=3, sample_rate=SAMPLE_RATE)
    _crossfade_replace(buf, s0, s1, proc, xf_ms=26.0)


def _apply_knob_automations(
    melodic_bus: np.ndarray,
    perc_bus: np.ndarray,
    cfg: VariantConfig,
) -> np.ndarray:
    """Apply continuous HPF thinning sweeps & stereo_reverb_swell across transitions."""
    out = melodic_bus.copy()
    n = cfg.total_samples

    if cfg.variant_key in ("regular", "slow"):
        # 1) Pre-drop HPF thinning on Bars 15-16
        s15, s16 = cfg.bar_to_sample(14), cfg.bar_to_sample(16)
        peak_pre = 880.0 if cfg.variant_key == "slow" else 920.0
        _apply_hpf_window(out, s15, s16, low_hz=75.0, peak_hz=peak_pre, arch=False)
        _apply_hpf_window(perc_bus, s15, s16, low_hz=85.0, peak_hz=720.0, arch=False)

        # 2) Breakdown HPF arch across Bars 25-32
        s25, s32 = cfg.bar_to_sample(24), cfg.bar_to_sample(32)
        peak_arch = 950.0 if cfg.variant_key == "slow" else 1150.0
        _apply_hpf_window(out, s25, s32, low_hz=68.0, peak_hz=peak_arch, arch=True)

        # 3) Continuous stereo_reverb_swell (extra lush baseline & tails on slow variant)
        wet = np.full(n, cfg.reverb_base_wet, dtype=np.float32)
        u_bd = np.linspace(0.0, 1.0, s32 - s25, dtype=np.float64)
        peak_wet = 0.62 if cfg.variant_key == "slow" else 0.50
        wet[s25:s32] = (
            cfg.reverb_base_wet + (peak_wet - cfg.reverb_base_wet) * np.sin(np.pi * u_bd)
        ).astype(np.float32)

        outro_bar = 41 if cfg.variant_key == "slow" else 45
        so = cfg.bar_to_sample(outro_bar - 1)
        outro_end_wet = 0.65 if cfg.variant_key == "slow" else 0.44
        wet[so:] = np.linspace(cfg.reverb_base_wet + 0.06, outro_end_wet, n - so, dtype=np.float32)
        out = stereo_reverb_swell(
            out,
            wet_curve=wet,
            feedback=cfg.reverb_feedback,
            damp=cfg.reverb_damp,
            sample_rate=SAMPLE_RATE,
        )
        return out

    # Extended 156-bar 8-section knob-twisting automations
    # 1) Pre-drop HPF thinning on Bars 35-36
    s35, s36 = cfg.bar_to_sample(34), cfg.bar_to_sample(36)
    _apply_hpf_window(out, s35, s36, low_hz=80.0, peak_hz=1050.0, arch=False)
    _apply_hpf_window(perc_bus, s35, s36, low_hz=90.0, peak_hz=760.0, arch=False)

    # 2) Tamborzao Breakdown HPF: brief 1-bar (1.76s) entry spike relaxing smoothly to warm ~185 Hz
    s61, s62, s80 = cfg.bar_to_sample(60), cfg.bar_to_sample(61), cfg.bar_to_sample(80)
    bd_n = s80 - s61
    entry_n = min(bd_n, s62 - s61)
    bd_hpf = np.empty(bd_n, dtype=np.float64)
    # Bar 61 (1.76s): smooth entry spike up to 1150 Hz and relaxing cleanly down to 195 Hz
    u_entry = np.linspace(0.0, 1.0, entry_n, dtype=np.float64)
    spike = np.sin(np.pi * u_entry) ** 1.4
    bd_hpf[:entry_n] = 195.0 * ((1150.0 / 195.0) ** spike)
    # Bars 62-80: warm, full-bodied 195 -> 165 Hz groove (never thin or jarring)
    if bd_n > entry_n:
        bd_hpf[entry_n:] = np.geomspace(195.0, 165.0, bd_n - entry_n)
    bd_proc = highpass_sweep(out[s61:s80], bd_hpf, order=3, sample_rate=SAMPLE_RATE)
    _crossfade_replace(out, s61, s80, bd_proc, xf_ms=26.0)

    # 3) Knob-Twist Riser thinning HPF climb across Bars 105-112
    s105, s112 = cfg.bar_to_sample(104), cfg.bar_to_sample(112)
    _apply_hpf_window(out, s105, s112, low_hz=80.0, peak_hz=1400.0, arch=False)
    _apply_hpf_window(perc_bus, s105, s112, low_hz=90.0, peak_hz=950.0, arch=False)

    # 4) Windowed stereo_reverb_swell across Breakdown/Bridge/Riser (61-113) & Outro (141-156)
    w1_s0, w1_s1 = cfg.bar_to_sample(60), cfg.bar_to_sample(114)
    wet1 = np.full(w1_s1 - w1_s0, cfg.reverb_base_wet, dtype=np.float32)
    bd_len = s80 - w1_s0
    u_bd = np.linspace(0.0, 1.0, bd_len, dtype=np.float64)
    wet1[:bd_len] = (0.16 + 0.38 * np.sin(np.pi * u_bd)).astype(np.float32)
    br_s1 = cfg.bar_to_sample(96) - w1_s0
    wet1[bd_len:br_s1] = 0.24
    r_s0 = cfg.bar_to_sample(104) - w1_s0
    r_s1 = cfg.bar_to_sample(112) - w1_s0
    wet1[r_s0:r_s1] = np.linspace(0.18, 0.56, r_s1 - r_s0, dtype=np.float32)
    rv1 = stereo_reverb_swell(
        out[w1_s0:w1_s1],
        wet_curve=wet1,
        feedback=cfg.reverb_feedback,
        damp=cfg.reverb_damp,
        sample_rate=SAMPLE_RATE,
    )
    _crossfade_replace(out, w1_s0, w1_s1, rv1, xf_ms=35.0)

    w2_s0 = cfg.bar_to_sample(140)
    wet2 = np.linspace(0.18, 0.46, n - w2_s0, dtype=np.float32)
    rv2 = stereo_reverb_swell(
        out[w2_s0:n],
        wet_curve=wet2,
        feedback=cfg.reverb_feedback,
        damp=cfg.reverb_damp,
        sample_rate=SAMPLE_RATE,
    )
    _crossfade_replace(out, w2_s0, n, rv2, xf_ms=35.0)
    return out


def build_bass_drive_curve(cfg: VariantConfig) -> np.ndarray:
    """Build smooth per-sample bus_soft_clip drive curve strictly in [1.3, 1.6]."""
    curve = np.full(cfg.total_samples, 1.45, dtype=np.float32)
    for sec in SECTIONS_BY_VARIANT[cfg.variant_key]:
        s0 = cfg.bar_to_sample(sec.start_bar - 1)
        s1 = min(cfg.total_samples, cfg.bar_to_sample(sec.end_bar))
        d0, d1 = sec.drive_range
        if s1 > s0:
            curve[s0:s1] = np.linspace(d0, d1, s1 - s0, dtype=np.float32)
    return np.clip(curve, 1.30, 1.60).astype(np.float32)


def apply_master_bus(
    tracks: dict[str, np.ndarray],
    melodic_bus: np.ndarray,
    bass_bus: np.ndarray,
    target_dbfs: float = -0.8,
) -> tuple[np.ndarray, float]:
    """Mix heavy bass bus, punchy drums/atabaque & staccato melodic bus with glue & norm."""
    mix = (
        tracks["drums_baile"] * np.float32(TRACK_MIX_GAINS["drums_baile"])
        + tracks["perc_tamborzao"] * np.float32(TRACK_MIX_GAINS["perc_tamborzao"])
        + bass_bus * np.float32(1.18)
        + melodic_bus * np.float32(0.88)
    )
    headroom = mix * np.float32(0.54)

    # Gentle RMS bus glue compression
    block = 1024
    num_blocks = max(1, headroom.shape[0] // block)
    trimmed = headroom[: num_blocks * block].reshape(num_blocks, block, 2)
    rms = np.sqrt(np.mean(trimmed * trimmed, axis=(1, 2)) + 1e-9)
    threshold = 0.28
    ratio = 2.2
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
    return (glued * np.float32(norm_scale)).astype(np.float32), norm_scale


# ---------------------------------------------------------------------------
# Arrangement Map & Summary Output
# ---------------------------------------------------------------------------


def build_arrangement_map(cfg: VariantConfig = REGULAR_CONFIG) -> dict:
    """Build bar-to-timestamp and live-looper track map for player.py."""
    sections = SECTIONS_BY_VARIANT[cfg.variant_key]
    grid = ARRANGEMENT_GRIDS[cfg.variant_key]

    sections_meta = [
        {
            "name": sec.name,
            "start_bar": sec.start_bar,
            "end_bar": sec.end_bar,
            "start_sec": round(cfg.bar_to_seconds(sec.start_bar - 1), 4),
            "end_sec": round(cfg.bar_to_seconds(sec.end_bar), 4),
            "start_time": format_timestamp(cfg.bar_to_seconds(sec.start_bar - 1)),
            "end_time": format_timestamp(cfg.bar_to_seconds(sec.end_bar)),
            "drive_range": list(sec.drive_range),
            "knob_focus": sec.knob_focus,
            "description": sec.description,
        }
        for sec in sections
    ]

    bars_meta: list[dict] = []
    for bar_num in range(1, cfg.total_bars + 1):
        sec = section_for_bar(bar_num, cfg.variant_key)
        s0 = cfg.bar_to_sample(bar_num - 1)
        s1 = cfg.bar_to_sample(bar_num)
        t0 = s0 / float(SAMPLE_RATE)
        t1 = s1 / float(SAMPLE_RATE)

        track_states: dict[str, dict] = {}
        for t_name in TRACK_NAMES:
            blk = next(
                (c for c in grid[t_name] if c.start_bar <= bar_num <= c.end_bar),
                None,
            )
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
                g0 = blk.gain_start + (blk.gain_end - blk.gain_start) * (idx / float(span))
                g1 = blk.gain_start + (blk.gain_end - blk.gain_start) * ((idx + 1) / float(span))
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
        "track_name": cfg.track_id,
        "title": cfg.title,
        "variant": cfg.variant_key,
        "audio_file": cfg.master_ogg_path.name,
        "unit_label": "BAR",
        "bpm_display": f"{cfg.bpm} BPM",
        "sample_rate": SAMPLE_RATE,
        "bpm": cfg.bpm,
        "beats_per_bar": BEATS_PER_BAR,
        "total_bars": cfg.total_bars,
        "samples_per_beat": cfg.samples_per_beat,
        "samples_per_bar": cfg.samples_per_bar,
        "total_samples": cfg.total_samples,
        "duration_seconds": round(cfg.total_duration_seconds, 4),
        "duration_formatted": format_timestamp(cfg.total_duration_seconds),
        "root_note": ROOT_NOTE,
        "scale": SCALE,
        "tracks": list(TRACK_NAMES),
        "knob_automations": list(_knob_automations_for(cfg.variant_key)),
        "cutouts": [
            {"start_bar": sb, "end_bar": eb, "kind": kind}
            for sb, eb, kind in CUTOUTS_BY_VARIANT[cfg.variant_key]
        ],
        "turnarounds": [
            {"bar": bar_num, "kind": kind}
            for bar_num, kind in TURNAROUNDS_BY_VARIANT[cfg.variant_key]
        ],
        "sections": sections_meta,
        "bars": bars_meta,
    }


def print_summary_table(arrangement_map: dict) -> None:
    """Print a concise Bar-to-Timestamp summary table to stdout."""
    print()
    print("=" * 108)
    print(
        f"  {arrangement_map['title'].upper()} RENDER COMPLETE  |  "
        f"{arrangement_map['bpm']} BPM  |  G Minor / Phrygian Dominant  |  "
        f"{arrangement_map['total_bars']} Bars ({arrangement_map['duration_formatted']} / "
        f"{arrangement_map['duration_seconds']:.2f}s)"
    )
    print("=" * 108)
    print(f"  {'Bars':<10} {'Time':<13} {'Section':<32} {'Drive':<12} {'Active Tracks'}")
    print("-" * 108)
    bars = arrangement_map["bars"]
    for sec in arrangement_map["sections"]:
        sb, eb = sec["start_bar"], sec["end_bar"]
        active = [
            t
            for t in TRACK_NAMES
            if any(bars[b - 1]["tracks"][t]["active"] for b in range(sb, eb + 1))
        ]
        d0, d1 = sec["drive_range"]
        drive_lbl = f"{d0:.2f}->{d1:.2f}x"
        print(
            f"  {sb:03d}-{eb:03d}    {sec['start_time']}-{sec['end_time']:<7} "
            f"{sec['name']:<32} {drive_lbl:<12} {', '.join(active)}"
        )
    print("=" * 108)
    print()


# ---------------------------------------------------------------------------
# Main Variant Renderer
# ---------------------------------------------------------------------------


def _export_track_stems(
    output_dir: Path,
    tracks: dict[str, np.ndarray],
    bass_bus: np.ndarray,
    norm_scale: float,
    quiet: bool,
) -> None:
    """Export all 7 individual stems plus combined bus_soft_clip stem_bass.ogg."""
    stem_scale = np.float32(0.54 * norm_scale)
    for t_name in TRACK_NAMES:
        stem_path = output_dir / f"stem_{t_name}.ogg"
        stem_audio = tracks[t_name] * np.float32(TRACK_MIX_GAINS[t_name]) * stem_scale
        if float(np.max(np.abs(stem_audio))) > 0.98:
            stem_audio = soft_clip(stem_audio, drive=1.1) * np.float32(0.95)
        write_ogg(stem_path, stem_audio, sample_rate=SAMPLE_RATE)
        if not quiet:
            print(f"Wrote stem OGG:   {stem_path}")

    bass_stem_path = output_dir / "stem_bass.ogg"
    bass_stem = bass_bus * np.float32(1.18) * stem_scale
    if float(np.max(np.abs(bass_stem))) > 0.98:
        bass_stem = soft_clip(bass_stem, drive=1.1) * np.float32(0.95)
    write_ogg(bass_stem_path, bass_stem, sample_rate=SAMPLE_RATE)
    if not quiet:
        print(f"Wrote stem OGG:   {bass_stem_path}")


def render_variant(
    cfg: VariantConfig,
    output_dir: Path | None = None,
    export_stems: bool = False,
    quiet: bool = False,
) -> dict:
    """Render master.ogg, optional stems, and arrangement_map.json for cfg."""
    target_dir = output_dir if output_dir is not None else cfg.output_dir
    target_dir.mkdir(parents=True, exist_ok=True)

    if not quiet:
        print(
            f"Rendering {cfg.title} ({cfg.total_bars} bars @ {cfg.bpm} BPM, "
            f"{cfg.total_duration_seconds:.2f}s)..."
        )
        print("  Synthesizing reusable Baile Phonk loops (drums, tamborzao, dual bass, hooks)...")
    clip_lib = _build_clip_library(cfg)

    grid = ARRANGEMENT_GRIDS[cfg.variant_key]
    tracks: dict[str, np.ndarray] = {
        name: make_stereo_buffer(cfg.total_samples) for name in TRACK_NAMES
    }
    for t_name in TRACK_NAMES:
        t_buf = tracks[t_name]
        for blk in grid[t_name]:
            s0 = cfg.bar_to_sample(blk.start_bar - 1)
            seg = _render_block(blk, clip_lib, cfg)
            s1 = min(cfg.total_samples, s0 + seg.shape[0])
            t_buf[s0:s1] += seg[: s1 - s0]

    # 1-beat 8-bar turnaround fills/dropouts & stereo percussion ear candy
    _apply_turnarounds_and_ear_candy(tracks, cfg)

    # Dotted-eighth stereo delay at low wet mix so sparse notes linger cleanly into rests
    if not quiet:
        print("  Applying dotted-8th delay, kick sidechain, bus_soft_clip & knob automations...")
    tracks["main_melody"] = effect_dotted_delay(
        tracks["main_melody"],
        bpm=cfg.bpm,
        mix=min(0.20, cfg.delay_mix * 0.78),
        feedback=min(0.36, cfg.delay_feedback * 0.86),
        cutoff_hz=cfg.delay_cutoff_hz,
        sample_rate=SAMPLE_RATE,
    )
    tracks["octave_backup"] = effect_dotted_delay(
        tracks["octave_backup"],
        bpm=cfg.bpm,
        mix=min(0.26, cfg.delay_mix * 0.90),
        feedback=min(0.42, cfg.delay_feedback * 0.90),
        cutoff_hz=cfg.delay_cutoff_hz * 1.05,
        sample_rate=SAMPLE_RATE,
    )

    # Kick-triggered sidechain ducking envelope
    sc_bass = compute_sidechain_envelope(
        tracks["drums_baile"],
        duck_depth=cfg.sidechain_depth,
        release_ms=cfg.sidechain_release_ms,
        lowpass_hz=150.0,
        sample_rate=SAMPLE_RATE,
    )
    sc_pad = compute_sidechain_envelope(
        tracks["drums_baile"],
        duck_depth=0.24,
        release_ms=cfg.sidechain_release_ms * 1.15,
        lowpass_hz=150.0,
        sample_rate=SAMPLE_RATE,
    )
    tracks["sustain_bed"] *= sc_pad[:, np.newaxis]

    # Route full-level sub_bass (<115 Hz) + mid_bass (120-550 Hz) directly into bus_soft_clip
    # without pre-attenuation so pre-tanh peaks genuinely hit ~1.35-1.55!
    drive_curve = build_bass_drive_curve(cfg)
    sub_feed = tracks["sub_bass"] * np.float32(cfg.sub_weight_mult)
    mid_feed = tracks["mid_bass"]
    bass_bus = bus_soft_clip(
        sub_feed,
        mid_feed,
        sub_gain=1.50,
        mid_gain=0.52,
        drive=drive_curve,
    )
    bass_bus *= sc_bass[:, np.newaxis]

    # Sum melodic layers & run continuous HPF thinning sweeps + stereo reverb swells
    melodic_bus = (
        tracks["main_melody"] * np.float32(TRACK_MIX_GAINS["main_melody"])
        + tracks["octave_backup"] * np.float32(TRACK_MIX_GAINS["octave_backup"])
        + tracks["sustain_bed"] * np.float32(TRACK_MIX_GAINS["sustain_bed"])
    )
    melodic_bus = _apply_knob_automations(melodic_bus, tracks["perc_tamborzao"], cfg)

    master_audio, norm_scale = apply_master_bus(
        tracks, melodic_bus=melodic_bus, bass_bus=bass_bus, target_dbfs=-0.8
    )

    master_path = target_dir / cfg.master_ogg_path.name
    map_path = target_dir / cfg.arrangement_map_path.name
    write_ogg(master_path, master_audio, sample_rate=SAMPLE_RATE)
    if not quiet:
        print(f"Wrote master OGG: {master_path}")

    if export_stems:
        _export_track_stems(target_dir, tracks, bass_bus, norm_scale, quiet)

    arrangement_map = build_arrangement_map(cfg)
    with map_path.open("w", encoding="utf-8") as fh:
        json.dump(arrangement_map, fh, indent=2)
    if not quiet:
        print(f"Wrote timeline:   {map_path}")
        print_summary_table(arrangement_map)

    return arrangement_map


def render_track(
    output_dir: Path | None = None,
    export_stems: bool = False,
    quiet: bool = False,
) -> dict:
    """Render the regular 48-bar (136 BPM) Baile Phonk track."""
    return render_variant(
        REGULAR_CONFIG, output_dir=output_dir, export_stems=export_stems, quiet=quiet
    )


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Render a Baile Phonk variant track.")
    parser.add_argument(
        "--variant",
        choices=tuple(VARIANTS.keys()),
        default="baile_phonk",
        help="Which Baile Phonk variant to render (default: baile_phonk).",
    )
    parser.add_argument("--stems", action="store_true", help="Also export individual stem OGGs.")
    return parser.parse_args()


def main() -> None:
    """CLI entrypoint when running tracks/baile_phonk/song.py directly."""
    args = _parse_args()
    cfg = VARIANTS[args.variant]
    render_variant(cfg, output_dir=cfg.output_dir, export_stems=args.stems, quiet=False)


if __name__ == "__main__":
    main()

__all__ = [
    "ARRANGEMENT_GRIDS",
    "CUTOUTS_BY_VARIANT",
    "EXTENDED_CONFIG",
    "REGULAR_CONFIG",
    "SECTIONS_BY_VARIANT",
    "SECTIONS_EXTENDED",
    "SECTIONS_REGULAR",
    "SECTIONS_SLOW",
    "SLOW_CONFIG",
    "SectionSpec",
    "TRACK_MIX_GAINS",
    "TURNAROUNDS_BY_VARIANT",
    "TrackBlock",
    "apply_master_bus",
    "build_arrangement_map",
    "build_bass_drive_curve",
    "print_summary_table",
    "render_track",
    "render_variant",
    "section_for_bar",
]
