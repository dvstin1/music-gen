# SPDX-License-Identifier: CC-BY-SA-4.0
# Copyright 2026 Dustin Massop
"""Abyssal Pulse: 128-bar (03:39) 140 BPM Deep / Melodic-Intro Dubstep renderer."""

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
    bus_soft_clip,
    compute_sidechain_envelope,
    lowpass_sweep,
    make_stereo_buffer,
    soft_clip,
)
from tracks.abyssal_pulse.config import (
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
from tracks.abyssal_pulse.patterns import (
    apply_drum_slice_turnaround,
    atmo_pad_loop,
    atmo_reverse_suction_1bar,
    drums_dubstep_halftime_loop,
    drums_intro_halftime_loop,
    drums_tension_build_8bars,
    render_bass_call_response_drop1,
    render_bass_call_response_drop2,
    sparse_motif_loop,
    sub_bass_loop,
    sub_bass_pre_drop_1bar,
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


# 128-bar (03:39 / 219.43s at 140 BPM) 6-section Deep Dubstep journey
SECTIONS: tuple[SectionSpec, ...] = (
    SectionSpec(
        "Abyssal Drift (Atmospheric Intro)",
        1,
        16,
        "Radio Flavor -> Open",
        "LockState LPF 980 -> 15500 Hz + Sparse 3-Note Motif",
        (1.45, 1.45),
        "Dark atmo_pad, haunting 3-note F-minor motif & filtered half-time percussion morphing open",
    ),
    SectionSpec(
        "Tension Ramp & Reverse Suction",
        17,
        24,
        "Note-Repeat + Reverse Swell",
        "render_note_repeat 1/4->1/32 + Bar 24 Sub-Drop & Suction",
        (1.45, 1.48),
        "Accelerating snare build (1/4->1/32), Bar 24 silence/sub-drop & effect_reverse_swell suction",
    ),
    SectionSpec(
        "Drop 1 (Half-Time Wobble & Call-Response)",
        25,
        56,
        "Call-Response + Slice Fill",
        "sync_lfo 1/4->1/8T->1/16->1/2 + Bar 40 Reverse & Bar 56 Repeat",
        (1.46, 1.54),
        "Heavy half-time drums; wobble_bass & fm_growl_stab trade 1-bar calls (sparse_motif muted)",
    ),
    SectionSpec(
        "Deep Trench Breakdown",
        57,
        72,
        "Reverb Swell -> Tape Stop",
        "LockState Strip + Reverb 0.34->0.52 + Bar 72 Stop/Suction",
        (1.45, 1.45),
        "Bass/drums stripped into lush atmo_pad & 3-note sparse_motif; Bar 72 tape stop + reverse swell",
    ),
    SectionSpec(
        "Drop 2 (Triplet & Half-Bar Growl Switchup)",
        73,
        112,
        "Triplet LFO + Wide Multiband",
        "sync_lfo 1/8T & 1/2 + PatternMutator + stereo_width_sculpt",
        (1.54, 1.60),
        "Heavier 1/8T triplet & half-bar CallResponse switchup, wide mids & Bar 96 slice turnaround",
    ),
    SectionSpec(
        "Submerge Outro",
        113,
        128,
        "Progressive Mute-Out",
        "LockState LPF 12800 -> 1150 Hz + Sub & Sparse Motif Fade",
        (1.48, 1.45),
        "Progressive LockState mute-out returning briefly to the 3-note sparse_motif & deep sub pulse",
    ),
)


# Declarative LockState snapshots powering section transitions
LOCK_STATES: dict[str, LockState] = {
    "abyssal_radio": LockState(
        name="Abyssal Radio",
        track_gains={
            "drums_dubstep": 0.66,
            "sub_bass": 0.0,
            "wobble_bass": 0.0,
            "fm_growl_stab": 0.0,
            "sparse_motif": 0.88,
            "atmo_pad": 0.94,
        },
        lpf_hz=980.0,
        hpf_hz=125.0,
        reverb_wet=0.28,
        drive=1.04,
        speaker_mode="radio",
    ),
    "abyssal_open": LockState(
        name="Abyssal Open",
        track_gains={
            "drums_dubstep": 0.98,
            "sub_bass": 0.0,
            "wobble_bass": 0.0,
            "fm_growl_stab": 0.0,
            "sparse_motif": 0.98,
            "atmo_pad": 0.96,
        },
        lpf_hz=15500.0,
        hpf_hz=30.0,
        reverb_wet=0.12,
        drive=1.08,
        speaker_mode=None,
    ),
    "trench_entry": LockState(
        name="Trench Entry",
        track_gains={
            "drums_dubstep": 0.0,
            "sub_bass": 0.0,
            "wobble_bass": 0.0,
            "fm_growl_stab": 0.0,
            "sparse_motif": 0.96,
            "atmo_pad": 1.02,
        },
        lpf_hz=6800.0,
        hpf_hz=65.0,
        reverb_wet=0.34,
        drive=1.02,
    ),
    "trench_deep": LockState(
        name="Trench Deep",
        track_gains={
            "drums_dubstep": 0.0,
            "sub_bass": 0.0,
            "wobble_bass": 0.0,
            "fm_growl_stab": 0.0,
            "sparse_motif": 1.04,
            "atmo_pad": 1.10,
        },
        lpf_hz=12800.0,
        hpf_hz=42.0,
        reverb_wet=0.52,
        drive=1.06,
    ),
    "outro_drift": LockState(
        name="Outro Drift",
        track_gains={
            "drums_dubstep": 0.72,
            "sub_bass": 0.92,
            "wobble_bass": 0.0,
            "fm_growl_stab": 0.0,
            "sparse_motif": 0.94,
            "atmo_pad": 0.92,
        },
        lpf_hz=12800.0,
        hpf_hz=28.0,
        reverb_wet=0.18,
        drive=1.04,
    ),
    "outro_submerge": LockState(
        name="Outro Submerge",
        track_gains={
            "drums_dubstep": 0.0,
            "sub_bass": 0.56,
            "wobble_bass": 0.0,
            "fm_growl_stab": 0.0,
            "sparse_motif": 0.78,
            "atmo_pad": 0.58,
        },
        lpf_hz=1150.0,
        hpf_hz=32.0,
        reverb_wet=0.46,
        drive=1.00,
    ),
}


# Declarative 128-bar arrangement grid across all 6 Deep Dubstep layers
# NOTE: `sparse_motif` plays STRICTLY ONLY in Intro (1-16), Breakdown (57-72), and Outro (113-128)!
ARRANGEMENT_GRID: dict[str, tuple[TrackBlock, ...]] = {
    "drums_dubstep": (
        # Bars 1-16: Filtered half-time percussion morphing open via LockState
        TrackBlock(1, 16, "drums_intro", gain_start=0.56, gain_end=0.96),
        # Bars 17-24: MPC render_note_repeat snare ramp (17-23) + Bar 24 silence cutout
        TrackBlock(17, 24, "drums_tension_build", gain_start=0.94, gain_end=1.04),
        # Bars 25-56: Drop 1 heavy half-time dubstep drums (+ Bar 40 slice_and_reverse turnaround)
        TrackBlock(25, 56, "drums_drop1", gain_start=1.04, gain_end=1.08),
        # Bars 57-72: Stripped completely in Deep Trench Breakdown
        # Bars 73-112: Drop 2 heavier half-time drums (+ Bar 96 slice_and_reverse turnaround)
        TrackBlock(73, 112, "drums_drop2", gain_start=1.08, gain_end=1.12),
        # Bars 113-120: Progressive half-time fade out, silent Bars 121-128
        TrackBlock(113, 120, "drums_intro", gain_start=0.78, gain_end=0.14),
    ),
    "sub_bass": (
        # Bar 24: Pre-drop downward sub-drop before Drop 1
        TrackBlock(24, 24, "sub_pre_drop", gain_start=0.96, gain_end=0.96),
        # Bars 25-56: Drop 1 pure mono (< 115 Hz) half-time wobble sub
        TrackBlock(25, 56, "sub_drop1", gain_start=1.02, gain_end=1.06),
        # Bars 57-72: Stripped in Deep Trench Breakdown
        # Bars 73-112: Drop 2 triplet-modulated mono sub
        TrackBlock(73, 112, "sub_drop2", gain_start=1.06, gain_end=1.10),
        # Bars 113-126: Deep sub pulse riding out the Submerge Outro
        TrackBlock(113, 126, "sub_outro", gain_start=0.94, gain_end=0.32),
    ),
    "wobble_bass": (
        # Bars 25-56: Drop 1 CallResponseSequencer Voice A (sync_lfo 1/4->1/8T->1/16->1/2)
        TrackBlock(25, 56, "wobble_drop1", gain_start=0.98, gain_end=1.04),
        # Bars 57-72: Stripped in Deep Trench Breakdown
        # Bars 73-112: Drop 2 CallResponseSequencer Voice A (1/8T & 1/2 + PatternMutator)
        TrackBlock(73, 112, "wobble_drop2", gain_start=1.04, gain_end=1.10),
    ),
    "fm_growl_stab": (
        # Bars 25-56: Drop 1 CallResponseSequencer Voice B (1-bar metallic FM answers)
        TrackBlock(25, 56, "growl_drop1", gain_start=0.98, gain_end=1.04),
        # Bars 57-72: Stripped in Deep Trench Breakdown
        # Bars 73-112: Drop 2 CallResponseSequencer Voice B (half-bar + triplet note-repeat stabs)
        TrackBlock(73, 112, "growl_drop2", gain_start=1.04, gain_end=1.10),
    ),
    "sparse_motif": (
        # Bars 1-16: Haunting 3-note F-minor bell motif in Atmospheric Intro
        TrackBlock(1, 16, "motif_intro", gain_start=0.72, gain_end=0.96),
        # Bars 17-56: STRICTLY MUTED (zero melody overkill in tension build & Drop 1!)
        # Bars 57-72: Deep Trench Breakdown spotlight
        TrackBlock(57, 72, "motif_breakdown", gain_start=0.92, gain_end=1.02),
        # Bars 73-112: STRICTLY MUTED (zero melody overkill in Drop 2!)
        # Bars 113-128: Brief nostalgic return in Submerge Outro
        TrackBlock(113, 128, "motif_outro", gain_start=0.90, gain_end=0.22),
    ),
    "atmo_pad": (
        # Bars 1-16: Dark cinematic F-minor pad bed
        TrackBlock(1, 16, "pad_dark", gain_start=0.80, gain_end=0.98),
        # Bars 17-23: Fading dark atmosphere under snare ramp
        TrackBlock(17, 23, "pad_dark", gain_start=0.92, gain_end=0.45),
        # Bar 24: Pre-drop effect_reverse_swell suction into Drop 1!
        TrackBlock(24, 24, "pad_reverse_suction", gain_start=1.04, gain_end=1.08),
        # Bars 41-56: Subtle dark atmospheric tension in second half of Drop 1
        TrackBlock(41, 56, "pad_dark", gain_start=0.38, gain_end=0.52),
        # Bars 57-71: Lush Deep Trench Breakdown pad showcase
        TrackBlock(57, 71, "pad_lush", gain_start=0.98, gain_end=1.08),
        # Bar 72: Pre-Drop 2 effect_reverse_swell suction!
        TrackBlock(72, 72, "pad_reverse_suction", gain_start=1.04, gain_end=1.10),
        # Bars 89-112: Cinematic dark atmosphere hovering over second half of Drop 2
        TrackBlock(89, 112, "pad_dark", gain_start=0.42, gain_end=0.56),
        # Bars 113-128: Dissolving dark outro pad
        TrackBlock(113, 128, "pad_lush", gain_start=0.86, gain_end=0.10),
    ),
}

TRACK_MIX_GAINS: dict[str, float] = {
    "drums_dubstep": 1.08,
    "sub_bass": 1.00,
    "wobble_bass": 0.98,
    "fm_growl_stab": 0.96,
    "sparse_motif": 0.78,
    "atmo_pad": 0.74,
}

KNOB_AUTOMATIONS: tuple[dict[str, object], ...] = (
    {
        "name": "Abyssal Drift Radio LockState Morph",
        "effect": "effect_speaker_flavor + apply_state_morph",
        "target": "drums_dubstep, atmo_pad, sparse_motif",
        "start_bar": 1,
        "end_bar": 16,
        "range": "radio -> open, LPF 980 Hz -> 15500 Hz",
    },
    {
        "name": "MPC Note Repeat Tension Ramp & Reverse Suction",
        "effect": "render_note_repeat + highpass_sweep + effect_reverse_swell",
        "target": "drums_dubstep, atmo_pad, sub_bass",
        "start_bar": 17,
        "end_bar": 24,
        "range": "1/4 -> 1/8 -> 1/8T -> 1/16 -> 1/32, HPF 110 -> 1280 Hz + Bar 24 suction",
    },
    {
        "name": "Drop 1 Tempo-Synced LFO Wobble & Call-Response",
        "effect": "sync_lfo + CallResponseSequencer + stereo_width_sculpt",
        "target": "wobble_bass, fm_growl_stab",
        "start_bar": 25,
        "end_bar": 56,
        "range": "1/4 -> 1/8T -> 1/16 -> 1/2 wobble vs 1-bar FM growl answers",
    },
    {
        "name": "Deep Trench Breakdown Reverb Swell & Bar 72 Tape Stop",
        "effect": "apply_state_morph + stereo_reverb_swell + effect_tape_stop + effect_reverse_swell",
        "target": "atmo_pad, sparse_motif",
        "start_bar": 57,
        "end_bar": 72,
        "range": "reverb wet 0.34 -> 0.52, 2-beat tape stop + pre-drop suction",
    },
    {
        "name": "Drop 2 Triplet Switchup & Multiband Wide Aggression",
        "effect": "sync_lfo + PatternMutator + multiband_split + stereo_width_sculpt",
        "target": "wobble_bass, fm_growl_stab, sub_bass",
        "start_bar": 73,
        "end_bar": 112,
        "range": "1/8T & 1/2 LFO + half-bar CallResponse + drive 1.54 -> 1.60",
    },
    {
        "name": "Submerge Outro Progressive LockState Mute-Out",
        "effect": "apply_state_morph",
        "target": "master_bus",
        "start_bar": 113,
        "end_bar": 128,
        "range": "LPF 12800 Hz -> 1150 Hz, reverb wet 0.18 -> 0.46",
    },
)

PERFORM_FX_EVENTS: tuple[dict[str, object], ...] = (
    {
        "name": "Abyssal Drift Radio -> Open Morph",
        "effect": "effect_speaker_flavor + apply_state_morph",
        "start_bar": 1,
        "end_bar": 16,
        "details": "Radio speaker flavor morphing smoothly to full-spectrum dubstep clarity",
    },
    {
        "name": "Bars 17-24 Note-Repeat Build & Reverse Suction",
        "effect": "render_note_repeat + effect_reverse_swell",
        "start_bar": 17,
        "end_bar": 24,
        "details": "Accelerating 1/4->1/32 snare ramp into Bar 24 silence/sub-drop & suction swell",
    },
    {
        "name": "Drop 1 Bar 40 Slice & Reverse Drum Turnaround",
        "effect": "slice_and_reverse",
        "start_bar": 40,
        "end_bar": 40,
        "details": "16-slice drum buffer reversing slices (10, 12, 14, 15) w/ 3 ms Hann edges",
    },
    {
        "name": "Drop 1 Bar 56 Beat-Repeat Turnaround",
        "effect": "effect_beat_repeat",
        "start_bar": 56,
        "end_bar": 56,
        "details": "1/8-beat x 8 repeats with rising resonant sweep into Breakdown",
    },
    {
        "name": "Deep Trench Breakdown Bar 72 Tape Stop + Reverse Swell",
        "effect": "effect_tape_stop + effect_reverse_swell",
        "start_bar": 72,
        "end_bar": 72,
        "details": "2-beat vinyl tape halt + exponential reverse suction launching Drop 2",
    },
    {
        "name": "Drop 2 Bar 96 Slice & Reverse Drum Turnaround",
        "effect": "slice_and_reverse",
        "start_bar": 96,
        "end_bar": 96,
        "details": "16-slice glitch turnaround fill mid-way through Drop 2 switchup",
    },
)

CUTOUT_EVENTS: tuple[dict[str, object], ...] = (
    {
        "kind": "1-bar pre-Drop 1 silence, sub-drop & reverse suction",
        "start_bar": 24,
        "end_bar": 24,
    },
    {
        "kind": "Deep Trench Breakdown drum & bass strip",
        "start_bar": 57,
        "end_bar": 72,
    },
)

TURNAROUND_EVENTS: tuple[dict[str, object], ...] = (
    {"bar": 24, "kind": "effect_reverse_swell pre-drop suction"},
    {"bar": 40, "kind": "slice_and_reverse drum turnaround"},
    {"bar": 56, "kind": "effect_beat_repeat turnaround"},
    {"bar": 72, "kind": "effect_tape_stop + effect_reverse_swell"},
    {"bar": 96, "kind": "slice_and_reverse drum turnaround"},
)


def build_bass_drive_curve() -> np.ndarray:
    """Build per-sample bass bus soft-clip drive curve in [1.45, 1.60]."""
    curve = np.full(TOTAL_SAMPLES, 1.45, dtype=np.float32)
    for sec in SECTIONS:
        s0 = bar_to_sample(sec.start_bar - 1)
        s1 = bar_to_sample(sec.end_bar)
        if s1 > s0:
            curve[s0:s1] = np.linspace(
                sec.drive_range[0], sec.drive_range[1], s1 - s0, dtype=np.float32
            )
    return curve


def _build_clip_library() -> dict[str, np.ndarray]:
    """Synthesize and cache all reusable Deep Dubstep clips once per render."""
    wobble_d1, growl_d1 = render_bass_call_response_drop1(bars=8, seed=9510)
    wobble_d2, growl_d2 = render_bass_call_response_drop2(bars=8, start_bar_global=73, seed=9540)
    return {
        "drums_intro": drums_intro_halftime_loop(bars=8, seed=9110),
        "drums_tension_build": drums_tension_build_8bars(seed=9160),
        "drums_drop1": drums_dubstep_halftime_loop(bars=8, heavy=False, seed=9120),
        "drums_drop2": drums_dubstep_halftime_loop(bars=8, heavy=True, seed=9140),
        "sub_pre_drop": sub_bass_pre_drop_1bar(),
        "sub_drop1": sub_bass_loop(bars=8, style="drop1"),
        "sub_drop2": sub_bass_loop(bars=8, style="drop2"),
        "sub_outro": sub_bass_loop(bars=8, style="outro"),
        "wobble_drop1": wobble_d1,
        "growl_drop1": growl_d1,
        "wobble_drop2": wobble_d2,
        "growl_drop2": growl_d2,
        "motif_intro": sparse_motif_loop(bars=8, start_bar_global=1, outro=False),
        "motif_breakdown": sparse_motif_loop(bars=8, start_bar_global=57, outro=False),
        "motif_outro": sparse_motif_loop(bars=16, start_bar_global=113, outro=True),
        "pad_dark": atmo_pad_loop(bars=8, lush=False),
        "pad_lush": atmo_pad_loop(bars=8, lush=True),
        "pad_reverse_suction": atmo_reverse_suction_1bar(seed=9650),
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
    """Render a TrackBlock with linear gain automation & click-free edge fades."""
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
    """Apply LockState scene morphs, Bar 56 beat repeat, Bar 72 tape stop + reverse suction."""
    out = base_mix.copy()

    # 1) Abyssal Drift Intro (Bars 1-16): Radio speaker flavor morphing open via LockState
    s0, s16 = bar_to_sample(0), bar_to_sample(16)
    intro_morph = apply_state_morph(
        scaled_stems,
        LOCK_STATES["abyssal_radio"],
        LOCK_STATES["abyssal_open"],
        s0,
        s16,
        curve="cosine",
    )
    _crossfade_replace(out, s0, s16, intro_morph, xf_ms=30.0)

    # 2) Drop 1 Bar 56 turnaround: crisp 1/8-beat effect_beat_repeat with rising filter
    b56_0, b56_1 = bar_to_sample(55), bar_to_sample(56)
    out[b56_0:b56_1] = effect_beat_repeat(
        out[b56_0:b56_1],
        repeat_samples=SAMPLES_PER_BEAT // 2,
        num_repeats=8,
        filter_rise=True,
        sample_rate=SAMPLE_RATE,
    )

    # 3) Deep Trench Breakdown (Bars 57-72): LockState lush pad/motif morph + Bar 72 tape stop & swell
    s57, s72 = bar_to_sample(56), bar_to_sample(72)
    bd_morph = apply_state_morph(
        scaled_stems,
        LOCK_STATES["trench_entry"],
        LOCK_STATES["trench_deep"],
        s57,
        s72,
        curve="cosine",
    )
    bd_stopped = effect_tape_stop(
        bd_morph, stop_beats=2.0, bpm=BPM, curve=2.3, sample_rate=SAMPLE_RATE
    )
    # Layer clean exponential effect_reverse_swell across Bar 72 into Drop 2 impact at Bar 73!
    bd_stopped[-SAMPLES_PER_BAR:] += suction_1bar * np.float32(0.76)
    _crossfade_replace(out, s57, s72, bd_stopped, xf_ms=35.0)

    # 4) Submerge Outro (Bars 113-128): Progressive LockState mute-out returning to motif & sub pulse
    s113, s128 = bar_to_sample(112), TOTAL_SAMPLES
    outro_morph = apply_state_morph(
        scaled_stems,
        LOCK_STATES["outro_drift"],
        LOCK_STATES["outro_submerge"],
        s113,
        s128,
        curve="cosine",
    )
    tail_n = min(outro_morph.shape[0] // 2, int(2.2 * SAMPLE_RATE))
    if tail_n > 1:
        fade_out = (
            0.5 * (1.0 + np.cos(np.linspace(0.0, np.pi, tail_n, dtype=np.float32)))
        )[:, np.newaxis]
        outro_morph[-tail_n:] *= fade_out
    _crossfade_replace(out, s113, s128, outro_morph, xf_ms=40.0)

    return out


def apply_master_bus(mix: np.ndarray, target_dbfs: float = -0.8) -> tuple[np.ndarray, float]:
    """Apply heavyweight Dubstep master bus glue, soft-clip ceiling & normalization."""
    headroom = mix * np.float32(0.55)
    block = 1024
    num_blocks = max(1, headroom.shape[0] // block)
    trimmed = headroom[: num_blocks * block].reshape(num_blocks, block, 2)
    rms = np.sqrt(np.mean(trimmed * trimmed, axis=(1, 2)) + 1e-9)
    threshold = 0.28
    ratio = 2.4
    comp_gain = np.where(
        rms > threshold, (threshold + (rms - threshold) / ratio) / rms, 1.0
    ).astype(np.float32)
    gain_curve = np.repeat(comp_gain, block)
    if gain_curve.shape[0] < headroom.shape[0]:
        pad = headroom.shape[0] - gain_curve.shape[0]
        gain_curve = np.concatenate((gain_curve, np.full(pad, comp_gain[-1], dtype=np.float32)))

    glued = soft_clip(headroom * gain_curve[:, np.newaxis], drive=1.26)
    target_peak = 10.0 ** (target_dbfs / 20.0)
    peak = float(np.max(np.abs(glued)))
    norm_scale = target_peak / peak if peak > 1e-9 else 1.0
    return (glued * np.float32(norm_scale)).astype(np.float32), norm_scale


def build_arrangement_map() -> dict:
    """Build declarative bar-to-timestamp, telemetry & live-looper track map for player.py."""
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
                track_states[t_name] = {
                    "active": True,
                    "clip": blk.clip,
                    "gain": round(0.5 * (g0 + g1), 3),
                    "gain_start": round(g0, 3),
                    "gain_end": round(g1, 3),
                    "lp_cutoff_hz": None,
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
        f"  ABYSSAL PULSE RENDER COMPLETE  |  {BPM} BPM  |  F Minor  |  "
        f"{TOTAL_BARS} Bars ({arrangement_map['duration_formatted']} / "
        f"{arrangement_map['duration_seconds']:.2f}s)"
    )
    print("=" * 120)
    print(f"  {'Bars':<10} {'Time':<13} {'Section':<42} {'Scene / Perform FX':<28} {'Active Tracks'}")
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
            f"{sec['name']:<42} {sec['scene_morph']:<28} {', '.join(active)}"
        )
    print("=" * 120)
    print()


def render_track(  # pylint: disable=too-many-locals
    output_dir: Path | None = None,
    export_stems: bool = False,
    quiet: bool = False,
) -> dict:
    """Render the full 128-bar (03:39) Abyssal Pulse Deep Dubstep track + arrangement map."""
    target_dir = output_dir if output_dir is not None else OUTPUT_DIR
    target_dir.mkdir(parents=True, exist_ok=True)

    if not quiet:
        print(f"Rendering {TRACK_TITLE} ({TOTAL_BARS} bars @ {BPM} BPM, 03:39)...")
        print(
            "  Synthesizing half-time drums, sync_lfo wobbles, CallResponse FM growls & sparse motif..."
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

    # Bake Bar 40 & Bar 96 slice_and_reverse glitch turnarounds directly onto drums_dubstep
    for rev_bar in (40, 96):
        r0, r1 = bar_to_sample(rev_bar - 1), bar_to_sample(rev_bar)
        tracks["drums_dubstep"][r0:r1] = apply_drum_slice_turnaround(
            tracks["drums_dubstep"][r0:r1]
        )

    if not quiet:
        print("  Applying half-time kick/snare sidechain, bus_soft_clip & LockState scene morphs...")

    # Tight kick/snare sidechain ducking on bass bus & subtle breathing on atmo_pad
    sc_bass = compute_sidechain_envelope(
        tracks["drums_dubstep"], duck_depth=0.58, release_ms=95.0, lowpass_hz=240.0
    )
    sc_pad = compute_sidechain_envelope(
        tracks["drums_dubstep"], duck_depth=0.26, release_ms=115.0, lowpass_hz=240.0
    )
    tracks["atmo_pad"] *= sc_pad[:, np.newaxis]

    # Route mono sub_bass + CallResponse (wobble_bass + fm_growl_stab) through bus_soft_clip
    mid_bass_bus = (
        tracks["wobble_bass"] * np.float32(TRACK_MIX_GAINS["wobble_bass"])
        + tracks["fm_growl_stab"] * np.float32(TRACK_MIX_GAINS["fm_growl_stab"])
    )
    drive_curve = build_bass_drive_curve()
    bass_bus = bus_soft_clip(
        tracks["sub_bass"],
        mid_bass_bus,
        sub_gain=1.48,
        mid_gain=0.52,
        drive=drive_curve,
    )
    bass_bus *= sc_bass[:, np.newaxis]

    scaled_stems: dict[str, np.ndarray] = {
        "drums_dubstep": tracks["drums_dubstep"] * np.float32(TRACK_MIX_GAINS["drums_dubstep"]),
        "sub_bass": bass_bus * np.float32(0.76),
        "wobble_bass": tracks["wobble_bass"] * np.float32(0.50),
        "fm_growl_stab": tracks["fm_growl_stab"] * np.float32(0.50),
        "sparse_motif": tracks["sparse_motif"] * np.float32(TRACK_MIX_GAINS["sparse_motif"]),
        "atmo_pad": tracks["atmo_pad"] * np.float32(TRACK_MIX_GAINS["atmo_pad"]),
    }
    base_mix = (
        scaled_stems["drums_dubstep"]
        + bass_bus * np.float32(1.16)
        + scaled_stems["sparse_motif"]
        + scaled_stems["atmo_pad"]
    )
    morphed_mix = _apply_scene_morphs_and_perform_fx(
        base_mix,
        scaled_stems,
        clip_lib["pad_reverse_suction"],
    )
    master_audio, norm_scale = apply_master_bus(morphed_mix, target_dbfs=-1.0)

    master_path = target_dir / MASTER_OGG_PATH.name
    map_path = target_dir / ARRANGEMENT_MAP_PATH.name
    write_ogg(master_path, master_audio, sample_rate=SAMPLE_RATE)
    if not quiet:
        print(f"Wrote master OGG: {master_path}")

    if export_stems:
        stem_scale = np.float32(0.55 * norm_scale)
        for t_name in TRACK_NAMES:
            stem_path = target_dir / f"stem_{t_name}.ogg"
            stem_audio = tracks[t_name] * np.float32(TRACK_MIX_GAINS[t_name]) * stem_scale
            if float(np.max(np.abs(stem_audio))) > 0.98:
                stem_audio = soft_clip(stem_audio, drive=1.1) * np.float32(0.95)
            write_ogg(stem_path, stem_audio, sample_rate=SAMPLE_RATE)
            if not quiet:
                print(f"Wrote stem OGG:   {stem_path}")

        # Combined bass stem for visualizers and stem remixing
        bass_stem_path = target_dir / "stem_bass.ogg"
        bass_stem = bass_bus * np.float32(1.16) * stem_scale
        if float(np.max(np.abs(bass_stem))) > 0.98:
            bass_stem = soft_clip(bass_stem, drive=1.1) * np.float32(0.95)
        write_ogg(bass_stem_path, bass_stem, sample_rate=SAMPLE_RATE)
        if not quiet:
            print(f"Wrote stem OGG:   {bass_stem_path}")

    arrangement_map = build_arrangement_map()
    with map_path.open("w", encoding="utf-8") as fh:
        json.dump(arrangement_map, fh, indent=2)
    if not quiet:
        print(f"Wrote timeline:   {map_path}")
        print_summary_table(arrangement_map)

    return arrangement_map


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Render the 128-bar (03:39) Abyssal Pulse 140 BPM Deep Dubstep track."
    )
    parser.add_argument("--stems", action="store_true", help="Also export individual stem OGGs.")
    return parser.parse_args()


if __name__ == "__main__":
    cli_args = _parse_args()
    render_track(export_stems=cli_args.stems)
