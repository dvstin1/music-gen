# SPDX-License-Identifier: CC-BY-SA-4.0
# Copyright 2026 Dustin Massop
"""Canopy Glitch: 120-bar (03:26) 140 BPM F Minor / Phrygian Retro Jungle Dubstep renderer."""
# pylint: disable=line-too-long,too-many-locals

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Optional

import numpy as np

from audio_io import write_ogg
from groovebox import (
    LockState,
    apply_state_morph,
    effect_beat_repeat,
    effect_tape_stop,
)
from synth import (
    compute_sidechain_envelope,
    lowpass_sweep,
    make_stereo_buffer,
    soft_clip,
)
from tracks.canopy_glitch.config import (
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
from tracks.canopy_glitch.patterns import (
    apply_drum_slice_turnaround,
    canopy_pad_loop,
    canopy_reverse_suction_1bar,
    chime_outro_unresolved_tail_4bars,
    chip_arp_sparkle_loop,
    combine_bass_bus,
    drums_breakdown_woodpecker_loop,
    drums_canopy_build_8bars,
    drums_drop_loop,
    drums_intro_loop,
    retro_lead_loop,
    sub_bass_loop,
    sub_bass_pre_drop_1bar,
    wobble_retro_bass_loop,
)


@dataclass(frozen=True)
class SectionSpec:
    """Named structural section spanning 1-based inclusive bars [start_bar, end_bar]."""

    name: str
    start_bar: int
    end_bar: int
    scene_morph: str
    knob_focus: str
    drive_range: tuple[float, float]
    description: str


@dataclass(frozen=True)
class TrackBlock:
    """Declarative clip placement and gain automation over 1-based inclusive bars."""

    start_bar: int
    end_bar: int
    clip: str
    gain_start: float = 1.0
    gain_end: float = 1.0
    lp_sweep: Optional[tuple[float, float]] = None


# 120-bar (03:26 / 205.71s at 140 BPM) 6-section Retro Jungle Dubstep journey
SECTIONS: tuple[SectionSpec, ...] = (
    SectionSpec(
        "Rainforest Boot-Up (Intro)",
        1,
        16,
        "Radio Flavor -> Open",
        "effect_speaker_flavor('radio') -> LockState LPF 1100 -> 15800 Hz",
        (1.42, 1.44),
        "Filtered retro lead, kalimba/wood taps & canopy pad fading into half-time pulse",
    ),
    SectionSpec(
        "Canopy Descent (Build)",
        17,
        24,
        "Note-Repeat + Reverse Swell",
        "render_note_repeat 1/4->1/32 + Bar 24 Reverse Suction & Cutout",
        (1.44, 1.48),
        "Accelerating snare/chip build (1/4->1/32), Bar 24 pre-drop cutout & reverse swell",
    ),
    SectionSpec(
        "Drop I: Python Wobble",
        25,
        56,
        "Call-Response + Slice Fill",
        "sync_lfo 1/4->1/8T->1/16->1/2 + Bar 40 slice_and_reverse",
        (1.46, 1.52),
        "Full half-time dubstep drop; 1/8T & 1/16 wobble bass trading bars w/ NES/FM leads",
    ),
    SectionSpec(
        "Mist & Canopy (Breakdown)",
        57,
        72,
        "Reverb Swell -> Tape Stop",
        "Bass Dropout + LockState stereo_reverb_swell + Bar 72 tape stop",
        (1.42, 1.44),
        "Bass dropout, stereo_reverb_swell, sparkling chip arps & kalimba/woodpecker polyrhythms",
    ),
    SectionSpec(
        "Drop II: Retro Boss Climax",
        73,
        104,
        "Boss Octave + Beat-Repeat",
        "Octave-lifted lead + 1/8T & 1/2 PatternMutator + Bar 88 repeat",
        (1.52, 1.58),
        "Octave-lifted retro lead, heavier 1/8T & 1/2 wobble switchups & Bar 88 beat repeat",
    ),
    SectionSpec(
        "Signal Fade (Outro)",
        105,
        120,
        "Progressive Mute-Out",
        "LockState Mute-Out + lowpass_sweep + Unresolved Chime Tail",
        (1.48, 1.42),
        "Progressive mute-out, lowpass_sweep & final unresolved rainforest chime tail",
    ),
)


# Declarative LockState snapshots powering section transitions
LOCK_STATES: dict[str, LockState] = {
    "canopy_radio": LockState(
        name="Canopy Radio",
        track_gains={
            "drums_dubstep_chip": 0.62,
            "sub_bass": 0.0,
            "wobble_retro_bass": 0.0,
            "retro_lead": 0.86,
            "chip_arp_sparkle": 0.90,
            "canopy_pad": 0.94,
        },
        lpf_hz=1100.0,
        hpf_hz=135.0,
        reverb_wet=0.26,
        drive=1.04,
        speaker_mode="radio",
    ),
    "canopy_open": LockState(
        name="Canopy Open",
        track_gains={
            "drums_dubstep_chip": 0.98,
            "sub_bass": 0.0,
            "wobble_retro_bass": 0.0,
            "retro_lead": 0.98,
            "chip_arp_sparkle": 0.96,
            "canopy_pad": 0.96,
        },
        lpf_hz=15800.0,
        hpf_hz=30.0,
        reverb_wet=0.12,
        drive=1.08,
        speaker_mode=None,
    ),
    "mist_entry": LockState(
        name="Mist Entry",
        track_gains={
            "drums_dubstep_chip": 0.72,
            "sub_bass": 0.0,
            "wobble_retro_bass": 0.0,
            "retro_lead": 0.0,
            "chip_arp_sparkle": 1.00,
            "canopy_pad": 1.02,
        },
        lpf_hz=6400.0,
        hpf_hz=75.0,
        reverb_wet=0.34,
        drive=1.02,
    ),
    "mist_swell": LockState(
        name="Mist Swell",
        track_gains={
            "drums_dubstep_chip": 0.62,
            "sub_bass": 0.0,
            "wobble_retro_bass": 0.0,
            "retro_lead": 0.0,
            "chip_arp_sparkle": 1.06,
            "canopy_pad": 1.12,
        },
        lpf_hz=13200.0,
        hpf_hz=45.0,
        reverb_wet=0.54,
        drive=1.06,
    ),
    "signal_outro_start": LockState(
        name="Signal Outro Start",
        track_gains={
            "drums_dubstep_chip": 0.78,
            "sub_bass": 0.88,
            "wobble_retro_bass": 0.0,
            "retro_lead": 0.86,
            "chip_arp_sparkle": 0.94,
            "canopy_pad": 0.96,
        },
        lpf_hz=11800.0,
        hpf_hz=28.0,
        reverb_wet=0.22,
        drive=1.04,
    ),
    "signal_outro_fade": LockState(
        name="Signal Outro Fade",
        track_gains={
            "drums_dubstep_chip": 0.0,
            "sub_bass": 0.36,
            "wobble_retro_bass": 0.0,
            "retro_lead": 0.44,
            "chip_arp_sparkle": 0.92,
            "canopy_pad": 0.68,
        },
        lpf_hz=1450.0,
        hpf_hz=36.0,
        reverb_wet=0.48,
        drive=1.00,
    ),
}


# Declarative 120-bar arrangement grid across all 6 layers
ARRANGEMENT_GRID: dict[str, tuple[TrackBlock, ...]] = {
    "drums_dubstep_chip": (
        # Bars 1-16: Filtered retro pulse fading into half-time pocket
        TrackBlock(1, 16, "drums_intro", gain_start=0.52, gain_end=0.96),
        # Bars 17-24: Accelerating snare/chip note-repeat build (17-23) + Bar 24 cutout
        TrackBlock(17, 24, "drums_build", gain_start=0.94, gain_end=1.04),
        # Bars 25-56: Drop I half-time dubstep + 8-bit perc (+ Bar 40 slice_and_reverse)
        TrackBlock(25, 56, "drums_drop1", gain_start=1.04, gain_end=1.08),
        # Bars 57-71: Sparse woodpecker/click polyrhythms in Mist & Canopy Breakdown
        TrackBlock(57, 71, "drums_breakdown", gain_start=0.72, gain_end=0.84),
        # Bars 73-104: Drop II heavy half-time boss climax drums
        TrackBlock(73, 104, "drums_drop2", gain_start=1.08, gain_end=1.12),
        # Bars 105-112: Progressive mute-out during Signal Fade
        TrackBlock(105, 112, "drums_intro", gain_start=0.76, gain_end=0.14),
    ),
    "sub_bass": (
        # Bar 24: Pre-drop downward sub-drop
        TrackBlock(24, 24, "sub_pre_drop", gain_start=0.94, gain_end=0.94),
        # Bars 25-56: Drop I strictly mono < 115 Hz half-time wobble sub
        TrackBlock(25, 56, "sub_drop1", gain_start=1.02, gain_end=1.06),
        # Bars 57-72: Complete bass dropout during Mist & Canopy Breakdown!
        # Bars 73-104: Drop II heavier triplet/half-bar mono sub
        TrackBlock(73, 104, "sub_drop2", gain_start=1.06, gain_end=1.10),
        # Bars 105-114: Fading sub pulse in early Outro
        TrackBlock(105, 114, "sub_outro", gain_start=0.88, gain_end=0.22),
    ),
    "wobble_retro_bass": (
        # Bars 25-56: Drop I sync_lfo wobble alternating w/ NES/FM stabs & formant growls
        TrackBlock(25, 56, "wobble_drop1", gain_start=0.98, gain_end=1.04),
        # Bars 57-72: Complete bass dropout during Mist & Canopy Breakdown!
        # Bars 73-104: Drop II heavier 1/8T & 1/2 PatternMutator switchups
        TrackBlock(73, 104, "wobble_drop2", gain_start=1.04, gain_end=1.10),
    ),
    "retro_lead": (
        # Bars 1-16: Filtered 16-bit jungle stage motif in Intro
        TrackBlock(1, 16, "lead_intro", gain_start=0.68, gain_end=0.96, lp_sweep=(1250.0, 9600.0)),
        # Bars 25-56: Drop I urgent 4-bar minor/Phrygian stage motif trading w/ wobble bass
        TrackBlock(25, 56, "lead_drop1", gain_start=0.96, gain_end=1.04),
        # Bars 73-104: Drop II octave-lifted Retro Boss Climax lead
        TrackBlock(73, 104, "lead_drop2", gain_start=1.04, gain_end=1.10),
        # Bars 105-116: Filtered fading echo in Signal Fade Outro
        TrackBlock(105, 116, "lead_outro", gain_start=0.84, gain_end=0.18, lp_sweep=(6800.0, 920.0)),
    ),
    "chip_arp_sparkle": (
        # Bars 1-16: Kalimba/wood taps + rainforest sparkles in Intro
        TrackBlock(1, 16, "arp_intro", gain_start=0.72, gain_end=0.92),
        # Bars 25-56: Rapid 45-55 Hz chip arps tucked into lead breathing gaps
        TrackBlock(25, 56, "arp_drop1", gain_start=0.82, gain_end=0.90),
        # Bars 57-72: Sparkling breakdown showcase + sparse kalimba/woodpecker polyrhythms
        TrackBlock(57, 72, "arp_breakdown", gain_start=0.96, gain_end=1.06),
        # Bars 73-104: Rapid 1/32 chip arps energizing Drop II climax
        TrackBlock(73, 104, "arp_drop2", gain_start=0.88, gain_end=0.96),
        # Bars 105-116: Progressive fade of rainforest arps
        TrackBlock(105, 116, "arp_outro", gain_start=0.82, gain_end=0.34),
        # Bars 117-120: Final unresolved chime tail
        TrackBlock(117, 120, "chime_outro_tail", gain_start=0.96, gain_end=0.92),
    ),
    "canopy_pad": (
        # Bars 1-16: Dark lush rainforest canopy pad bed
        TrackBlock(1, 16, "pad_dark", gain_start=0.80, gain_end=0.98),
        # Bars 17-23: Receding under note-repeat snare ramp
        TrackBlock(17, 23, "pad_dark", gain_start=0.90, gain_end=0.44),
        # Bar 24: Pre-Drop I effect_reverse_swell suction
        TrackBlock(24, 24, "pad_reverse_suction", gain_start=1.04, gain_end=1.08),
        # Bars 41-56: Dark lush hover across second half of Drop I
        TrackBlock(41, 56, "pad_dark", gain_start=0.38, gain_end=0.52),
        # Bars 57-71: Lush stereo_reverb_swell Breakdown showcase
        TrackBlock(57, 71, "pad_lush", gain_start=0.98, gain_end=1.08),
        # Bar 72: Pre-Drop II reverse suction
        TrackBlock(72, 72, "pad_reverse_suction", gain_start=1.04, gain_end=1.10),
        # Bars 89-104: Atmospheric lift through second half of Drop II
        TrackBlock(89, 104, "pad_dark", gain_start=0.44, gain_end=0.58),
        # Bars 105-120: Progressive lowpass_sweep fade into mist
        TrackBlock(105, 120, "pad_lush", gain_start=0.88, gain_end=0.14, lp_sweep=(4800.0, 520.0)),
    ),
}

TRACK_MIX_GAINS: dict[str, float] = {
    "drums_dubstep_chip": 1.06,
    "sub_bass": 1.00,
    "wobble_retro_bass": 0.98,
    "retro_lead": 0.88,
    "chip_arp_sparkle": 0.78,
    "canopy_pad": 0.72,
}

KNOB_AUTOMATIONS: tuple[dict[str, object], ...] = (
    {
        "name": "Rainforest Boot-Up Radio LockState Morph",
        "effect": "effect_speaker_flavor + apply_state_morph",
        "target": "drums_dubstep_chip, retro_lead, chip_arp_sparkle, canopy_pad",
        "start_bar": 1,
        "end_bar": 16,
        "range": "radio -> open, LPF 1100 Hz -> 15800 Hz",
    },
    {
        "name": "Canopy Descent Note-Repeat Ramp & Reverse Suction",
        "effect": "render_note_repeat + highpass_sweep + effect_reverse_swell",
        "target": "drums_dubstep_chip, canopy_pad, sub_bass",
        "start_bar": 17,
        "end_bar": 24,
        "range": "1/4 -> 1/8 -> 1/8T -> 1/16 -> 1/32, HPF 115 -> 1340 Hz + Bar 24 suction",
    },
    {
        "name": "Drop I Wobble LFO & Retro Bass Call-Response",
        "effect": "sync_lfo + CallResponseSequencer + formant_filter_morph",
        "target": "wobble_retro_bass, sub_bass, retro_lead",
        "start_bar": 25,
        "end_bar": 56,
        "range": "1/4 -> 1/8T -> 1/16 -> 1/2 wobble vs NES/FM stabs, drive 1.46 -> 1.52",
    },
    {
        "name": "Mist & Canopy Breakdown Reverb Swell & Tape Stop",
        "effect": "apply_state_morph + stereo_reverb_swell + effect_tape_stop",
        "target": "canopy_pad, chip_arp_sparkle",
        "start_bar": 57,
        "end_bar": 72,
        "range": "bass dropout, reverb wet 0.34 -> 0.54, Bar 72 2-beat tape stop",
    },
    {
        "name": "Drop II Boss Climax Wobble Switchups & Octave Lead",
        "effect": "sync_lfo + PatternMutator + TrackerEffectSequencer + effect_beat_repeat",
        "target": "wobble_retro_bass, retro_lead, drums_dubstep_chip",
        "start_bar": 73,
        "end_bar": 104,
        "range": "1/8T & 1/2 switchups, octave-lifted lead, drive 1.52 -> 1.58, Bar 88 repeat",
    },
    {
        "name": "Signal Fade Progressive Mute-Out & Lowpass Sweep",
        "effect": "apply_state_morph + lowpass_sweep",
        "target": "master_bus, canopy_pad, retro_lead, chip_arp_sparkle",
        "start_bar": 105,
        "end_bar": 120,
        "range": "LPF 11800 -> 1450 Hz, unresolved chime tail Bars 117-120",
    },
)

PERFORM_FX_EVENTS: tuple[dict[str, object], ...] = (
    {
        "name": "Rainforest Boot-Up Radio -> Open Morph",
        "effect": "effect_speaker_flavor + apply_state_morph",
        "start_bar": 1,
        "end_bar": 16,
        "details": "Radio speaker flavor morphing smoothly into full-bandwidth jungle stage clarity",
    },
    {
        "name": "Canopy Descent Note-Repeat & Reverse Suction",
        "effect": "render_note_repeat + effect_reverse_swell",
        "start_bar": 17,
        "end_bar": 24,
        "details": "Accelerating 1/4->1/32 snare/chip roll into Bar 24 cutout & suction swell",
    },
    {
        "name": "Drop I Bar 40 Slice & Reverse Drum Turnaround",
        "effect": "slice_and_reverse",
        "start_bar": 40,
        "end_bar": 40,
        "details": "16-slice drum buffer reversing slices (10, 12, 14, 15) w/ 3 ms Hann edges",
    },
    {
        "name": "Mist & Canopy Bar 72 Tape Stop + Reverse Swell",
        "effect": "effect_tape_stop + effect_reverse_swell",
        "start_bar": 72,
        "end_bar": 72,
        "details": "2-beat vinyl halt + exponential suction swell launching Drop II Boss Climax",
    },
    {
        "name": "Drop II Bar 88 Beat-Repeat Turnaround",
        "effect": "effect_beat_repeat",
        "start_bar": 88,
        "end_bar": 88,
        "details": "1/8-beat x 8 repeats with rising resonant sweep inside Boss Climax",
    },
)

CUTOUT_EVENTS: tuple[dict[str, object], ...] = (
    {
        "kind": "1-bar pre-Drop I drum cutout, sub-drop & reverse suction",
        "start_bar": 24,
        "end_bar": 24,
    },
    {
        "kind": "Mist & Canopy Breakdown full bass dropout",
        "start_bar": 57,
        "end_bar": 72,
    },
)

TURNAROUND_EVENTS: tuple[dict[str, object], ...] = (
    {"bar": 24, "kind": "effect_reverse_swell pre-drop suction"},
    {"bar": 40, "kind": "slice_and_reverse drum turnaround"},
    {"bar": 72, "kind": "effect_tape_stop + effect_reverse_swell"},
    {"bar": 88, "kind": "effect_beat_repeat turnaround"},
)


def build_bass_drive_curve() -> np.ndarray:
    """Build per-sample bass bus soft-clip drive curve in [1.42, 1.58]."""
    curve = np.full(TOTAL_SAMPLES, 1.42, dtype=np.float32)
    for sec in SECTIONS:
        s0 = bar_to_sample(sec.start_bar - 1)
        s1 = bar_to_sample(sec.end_bar)
        if s1 > s0:
            curve[s0:s1] = np.linspace(
                sec.drive_range[0], sec.drive_range[1], s1 - s0, dtype=np.float32
            )
    return curve


def _build_clip_library() -> dict[str, np.ndarray]:
    """Synthesize and cache all reusable Canopy Glitch clips once per render."""
    return {
        "drums_intro": drums_intro_loop(bars=8, seed=12110),
        "drums_build": drums_canopy_build_8bars(seed=12160),
        "drums_drop1": drums_drop_loop(bars=8, heavy=False, seed=12120),
        "drums_breakdown": drums_breakdown_woodpecker_loop(bars=8, seed=12190),
        "drums_drop2": drums_drop_loop(bars=8, heavy=True, seed=12140),
        "sub_pre_drop": sub_bass_pre_drop_1bar(),
        "sub_drop1": sub_bass_loop(bars=8, style="drop1"),
        "sub_drop2": sub_bass_loop(bars=8, style="drop2"),
        "sub_outro": sub_bass_loop(bars=8, style="outro"),
        "wobble_drop1": wobble_retro_bass_loop(bars=8, drop_stage=1, start_bar_global=25, seed=12510),
        "wobble_drop2": wobble_retro_bass_loop(bars=8, drop_stage=2, start_bar_global=73, seed=12540),
        "lead_intro": retro_lead_loop(bars=8, variant="intro", start_bar_global=1, seed=12401),
        "lead_drop1": retro_lead_loop(bars=8, variant="drop1", start_bar_global=25, seed=12411),
        "lead_drop2": retro_lead_loop(bars=8, variant="drop2", start_bar_global=73, seed=12421),
        "lead_outro": retro_lead_loop(bars=8, variant="outro", start_bar_global=105, seed=12431),
        "arp_intro": chip_arp_sparkle_loop(bars=8, mode="intro", start_bar_global=1, seed=12601),
        "arp_drop1": chip_arp_sparkle_loop(bars=8, mode="drop1", start_bar_global=25, seed=12611),
        "arp_breakdown": chip_arp_sparkle_loop(bars=8, mode="breakdown", start_bar_global=57, seed=12621),
        "arp_drop2": chip_arp_sparkle_loop(bars=8, mode="drop2", start_bar_global=73, seed=12631),
        "arp_outro": chip_arp_sparkle_loop(bars=8, mode="outro", start_bar_global=105, seed=12641),
        "chime_outro_tail": chime_outro_unresolved_tail_4bars(seed=12690),
        "pad_dark": canopy_pad_loop(bars=8, lush=False),
        "pad_lush": canopy_pad_loop(bars=8, lush=True),
        "pad_reverse_suction": canopy_reverse_suction_1bar(seed=12650),
    }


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
    """Render a TrackBlock with optional LP sweep, gain automation & click-free edge fades."""
    num_bars = block.end_bar - block.start_bar + 1
    n = num_bars * SAMPLES_PER_BAR
    seg = _tile_clip(clip_lib[block.clip], n)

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


def _apply_scene_morphs_and_perform_fx(
    base_mix: np.ndarray,
    scaled_stems: dict[str, np.ndarray],
    suction_1bar: np.ndarray,
) -> np.ndarray:
    """Apply LockState scene morphs, Bar 72 tape stop, Bar 88 beat repeat & Outro sweep."""
    out = base_mix.copy()

    # 1) Rainforest Boot-Up (Bars 1-16): Radio speaker flavor morphing open via LockState
    s0, s16 = bar_to_sample(0), bar_to_sample(16)
    intro_morph = apply_state_morph(
        scaled_stems,
        LOCK_STATES["canopy_radio"],
        LOCK_STATES["canopy_open"],
        s0,
        s16,
        curve="cosine",
    )
    _crossfade_replace(out, s0, s16, intro_morph, xf_ms=30.0)

    # 2) Mist & Canopy Breakdown (Bars 57-72): LockState reverb swell + Bar 72 tape stop + suction
    s57, s72 = bar_to_sample(56), bar_to_sample(72)
    bd_morph = apply_state_morph(
        scaled_stems,
        LOCK_STATES["mist_entry"],
        LOCK_STATES["mist_swell"],
        s57,
        s72,
        curve="cosine",
    )
    bd_stopped = effect_tape_stop(
        bd_morph, stop_beats=2.0, bpm=BPM, curve=2.25, sample_rate=SAMPLE_RATE
    )
    bd_stopped[-SAMPLES_PER_BAR:] += suction_1bar * np.float32(0.74)
    _crossfade_replace(out, s57, s72, bd_stopped, xf_ms=35.0)

    # 3) Drop II Bar 88 turnaround: crisp 1/8-beat effect_beat_repeat w/ rising filter
    b88_0, b88_1 = bar_to_sample(87), bar_to_sample(88)
    out[b88_0:b88_1] = effect_beat_repeat(
        out[b88_0:b88_1],
        repeat_samples=SAMPLES_PER_BEAT // 2,
        num_repeats=8,
        filter_rise=True,
        sample_rate=SAMPLE_RATE,
    )

    # 4) Signal Fade Outro (Bars 105-120): Progressive LockState mute-out + lowpass_sweep + unresolved chime
    s105, s120 = bar_to_sample(104), TOTAL_SAMPLES
    outro_morph = apply_state_morph(
        scaled_stems,
        LOCK_STATES["signal_outro_start"],
        LOCK_STATES["signal_outro_fade"],
        s105,
        s120,
        curve="cosine",
    )
    # Keep the final 4-bar unresolved chime sparkling cleanly over the lowpass-swept outro bed
    s_chime = bar_to_sample(116)
    chime_tail = scaled_stems["chip_arp_sparkle"][s_chime:s120]
    outro_swept = lowpass_sweep(outro_morph, 11800.0, 1150.0, order=2, sample_rate=SAMPLE_RATE)
    outro_swept[-(s120 - s_chime) :] += chime_tail * np.float32(0.55)
    tail_n = min(outro_swept.shape[0] // 3, int(2.0 * SAMPLE_RATE))
    if tail_n > 1:
        fade_out = (
            0.5 * (1.0 + np.cos(np.linspace(0.0, np.pi, tail_n, dtype=np.float32)))
        )[:, np.newaxis]
        outro_swept[-tail_n:] *= fade_out
    _crossfade_replace(out, s105, s120, outro_swept, xf_ms=40.0)

    return out


def apply_master_bus(mix: np.ndarray, target_dbfs: float = -1.0) -> tuple[np.ndarray, float]:
    """Apply cohesive master bus glue, soft-clip ceiling & exact -1.0 dBFS normalization."""
    headroom = mix * np.float32(0.56)
    block = 1024
    num_blocks = max(1, headroom.shape[0] // block)
    trimmed = headroom[: num_blocks * block].reshape(num_blocks, block, 2)
    rms = np.sqrt(np.mean(trimmed * trimmed, axis=(1, 2)) + 1e-9)
    threshold = 0.28
    ratio = 2.3
    comp_gain = np.where(
        rms > threshold, (threshold + (rms - threshold) / ratio) / rms, 1.0
    ).astype(np.float32)
    gain_curve = np.repeat(comp_gain, block)
    if gain_curve.shape[0] < headroom.shape[0]:
        pad = headroom.shape[0] - gain_curve.shape[0]
        gain_curve = np.concatenate((gain_curve, np.full(pad, comp_gain[-1], dtype=np.float32)))

    glued = soft_clip(headroom * gain_curve[:, np.newaxis], drive=1.22)
    target_peak = 10.0 ** (target_dbfs / 20.0)
    peak = float(np.max(np.abs(glued)))
    norm_scale = target_peak / peak if peak > 1e-9 else 1.0
    return (glued * np.float32(norm_scale)).astype(np.float32), norm_scale


def build_arrangement_map() -> dict:
    """Build declarative bar-to-timestamp, telemetry & live-looper track map."""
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
            "knob_focus": sec.knob_focus,
            "drive_range": [sec.drive_range[0], sec.drive_range[1]],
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
            blk = next(
                (c for c in ARRANGEMENT_GRID[t_name] if c.start_bar <= bar_num <= c.end_bar),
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
                lp_val = None
                if blk.lp_sweep is not None:
                    frac = (idx + 0.5) / float(span)
                    lp_val = round(
                        blk.lp_sweep[0] * ((blk.lp_sweep[1] / blk.lp_sweep[0]) ** frac), 1
                    )
                track_states[t_name] = {
                    "active": True,
                    "clip": blk.clip,
                    "gain": round(0.5 * (g0 + g1), 3),
                    "gain_start": round(g0, 3),
                    "gain_end": round(g1, 3),
                    "lp_cutoff_hz": lp_val,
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
        "lock_states": list(LOCK_STATES.keys()),
        "knob_automations": list(KNOB_AUTOMATIONS),
        "perform_fx": list(PERFORM_FX_EVENTS),
        "cutouts": list(CUTOUT_EVENTS),
        "turnarounds": list(TURNAROUND_EVENTS),
        "sections": sections_meta,
        "bars": bars_meta,
    }


def print_summary_table(arrangement_map: dict) -> None:
    """Print a concise Bar-to-Timestamp summary table to stdout."""
    print()
    print("=" * 120)
    print(
        f"  CANOPY GLITCH RENDER COMPLETE  |  {BPM} BPM  |  F Minor / Phrygian  |  "
        f"{TOTAL_BARS} Bars ({arrangement_map['duration_formatted']} / "
        f"{arrangement_map['duration_seconds']:.2f}s)"
    )
    print("=" * 120)
    print(f"  {'Bars':<10} {'Time':<13} {'Section':<34} {'Scene / Perform FX':<28} {'Active Tracks'}")
    print("-" * 120)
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
            f"{sec['name']:<34} {sec['scene_morph']:<28} {', '.join(active)}"
        )
    print("=" * 120)
    print()


def _safe_stem(audio: np.ndarray) -> np.ndarray:
    """Guard exported stems against hard clipping."""
    peak = float(np.max(np.abs(audio)))
    if peak > 0.98:
        return (soft_clip(audio, drive=1.1) * np.float32(0.95)).astype(np.float32)
    return audio.astype(np.float32)


def render_track(  # pylint: disable=too-many-locals
    output_dir: Path | None = None,
    export_stems: bool = False,
    quiet: bool = False,
) -> dict:
    """Render the full 120-bar (03:26) Canopy Glitch track + arrangement map."""
    target_dir = output_dir if output_dir is not None else OUTPUT_DIR
    target_dir.mkdir(parents=True, exist_ok=True)

    if not quiet:
        print(f"Rendering {TRACK_TITLE} ({TOTAL_BARS} bars @ {BPM} BPM, 03:26)...")
        print(
            "  Synthesizing dubstep/chip drums, wobble+retro bass, tracker lead & rainforest arps..."
        )
    clip_lib = _build_clip_library()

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

    # Bake Bar 40 slice_and_reverse turnaround onto drums_dubstep_chip
    r0, r1 = bar_to_sample(39), bar_to_sample(40)
    tracks["drums_dubstep_chip"][r0:r1] = apply_drum_slice_turnaround(
        tracks["drums_dubstep_chip"][r0:r1]
    )

    if not quiet:
        print("  Applying kick/snare sidechain ducking, bus_soft_clip & LockState scene morphs...")

    # Tight kick/snare sidechain ducking on sub_bass, wobble_retro_bass & subtle pad breathing
    sc_bass = compute_sidechain_envelope(
        tracks["drums_dubstep_chip"], duck_depth=0.58, release_ms=95.0, lowpass_hz=240.0
    )
    sc_pad = compute_sidechain_envelope(
        tracks["drums_dubstep_chip"], duck_depth=0.28, release_ms=120.0, lowpass_hz=240.0
    )

    sub_ducked = (tracks["sub_bass"] * sc_bass[:, np.newaxis]).astype(np.float32)
    wobble_ducked = (tracks["wobble_retro_bass"] * sc_bass[:, np.newaxis]).astype(np.float32)
    pad_ducked = (tracks["canopy_pad"] * sc_pad[:, np.newaxis]).astype(np.float32)

    # Combine sub_bass + wobble_retro_bass via bus_soft_clip & stereo_width_sculpt
    drive_curve = build_bass_drive_curve()
    bass_bus = combine_bass_bus(sub_ducked, wobble_ducked, drive=drive_curve)

    scaled_stems: dict[str, np.ndarray] = {
        "drums_dubstep_chip": tracks["drums_dubstep_chip"] * np.float32(TRACK_MIX_GAINS["drums_dubstep_chip"]),
        "sub_bass": sub_ducked * np.float32(TRACK_MIX_GAINS["sub_bass"]),
        "wobble_retro_bass": wobble_ducked * np.float32(TRACK_MIX_GAINS["wobble_retro_bass"]),
        "retro_lead": tracks["retro_lead"] * np.float32(TRACK_MIX_GAINS["retro_lead"]),
        "chip_arp_sparkle": tracks["chip_arp_sparkle"] * np.float32(TRACK_MIX_GAINS["chip_arp_sparkle"]),
        "canopy_pad": pad_ducked * np.float32(TRACK_MIX_GAINS["canopy_pad"]),
    }

    base_mix = (
        scaled_stems["drums_dubstep_chip"]
        + bass_bus
        + scaled_stems["retro_lead"]
        + scaled_stems["chip_arp_sparkle"]
        + scaled_stems["canopy_pad"]
    ).astype(np.float32)

    final_raw = _apply_scene_morphs_and_perform_fx(
        base_mix, scaled_stems, clip_lib["pad_reverse_suction"]
    )
    master, norm_scale = apply_master_bus(final_raw, target_dbfs=-1.0)

    master_path = target_dir / MASTER_OGG_PATH.name
    write_ogg(master_path, master, sample_rate=SAMPLE_RATE)

    if export_stems:
        stem_scale = np.float32(0.56 * norm_scale)
        for name in TRACK_NAMES:
            stem_audio = _safe_stem(scaled_stems[name] * stem_scale)
            write_ogg(target_dir / f"stem_{name}.ogg", stem_audio, sample_rate=SAMPLE_RATE)
        # Export combined stem_bass.ogg for visualizer & studio deck bass metering
        write_ogg(target_dir / "stem_bass.ogg", _safe_stem(bass_bus * stem_scale), sample_rate=SAMPLE_RATE)

    arrangement_map = build_arrangement_map()
    map_path = target_dir / ARRANGEMENT_MAP_PATH.name
    with map_path.open("w", encoding="utf-8") as fh:
        json.dump(arrangement_map, fh, indent=2)

    if not quiet:
        print(f"  Wrote master: {master_path}")
        if export_stems:
            print(f"  Wrote 6 layer stems + combined stem_bass.ogg in {target_dir}")
        print(f"  Wrote map:    {map_path}")
        print_summary_table(arrangement_map)

    return arrangement_map


def main(argv: list[str] | None = None) -> int:
    """Standalone CLI entrypoint for rendering Canopy Glitch."""
    parser = argparse.ArgumentParser(description=f"Render {TRACK_TITLE}")
    parser.add_argument("--stems", action="store_true", help="Also export per-layer stem_*.ogg + stem_bass.ogg")
    parser.add_argument("--quiet", action="store_true", help="Suppress progress output")
    args = parser.parse_args(argv)
    render_track(export_stems=args.stems, quiet=args.quiet)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
