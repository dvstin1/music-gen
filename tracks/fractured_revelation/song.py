# SPDX-License-Identifier: CC-BY-SA-4.0
# Copyright 2026 Dustin Massop
"""Fractured Revelation: 46-bar (02:00) 92 BPM post-twist suspense RPG hybrid renderer."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Optional

import numpy as np

from audio_io import write_ogg
from groovebox import LockState, apply_state_morph
from synth import (
    effect_12bit_sampler,
    lowpass_filter,
    lowpass_sweep,
    make_stereo_buffer,
    soft_clip,
    stereo_width_sculpt,
)
from tracks.fractured_revelation.config import (
    ARRANGEMENT_MAP_PATH,
    BEATS_PER_BAR,
    BPM,
    MASTER_OGG_PATH,
    OUTPUT_DIR,
    RETRO_RPG_LAYERS,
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
from tracks.fractured_revelation.patterns import (
    celesta_act1_10bars,
    celesta_act3_counterpoint_12bars,
    celesta_act4_fractured_8bars,
    celesta_act5_outro_6bars,
    horn_strings_act3_12bars,
    horn_strings_act4_echoes_8bars,
    horn_strings_act5_outro_6bars,
    modern_pulse_arp_loop,
    render_act2_call_response,
    shakuhachi_act1_10bars,
    shakuhachi_act3_convergence_12bars,
    shakuhachi_act4_echoes_8bars,
    shakuhachi_act5_outro_6bars,
    sub_cello_anchor_loop,
    suspense_perc_fx_loop,
)


@dataclass(frozen=True)
class SectionSpec:
    """Named structural Act spanning 1-based inclusive bars [start_bar, end_bar]."""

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


# 46-bar (02:00 / 120.00s at 92 BPM) 5-Act post-twist suspense narrative arc
SECTIONS: tuple[SectionSpec, ...] = (
    SectionSpec(
        "Act 1: Shock & Silence",
        1,
        10,
        "Shock Void -> Awakening Breath",
        "effect_reverse_swell + ~45% Open Space + Isolated Shakuhachi & Celesta",
        (1.02, 1.05),
        "Sparse reverse swells, lonely celesta fragments & isolated rising shakuhachi phrases",
    ),
    SectionSpec(
        "Act 2: Unanswered Questions",
        11,
        20,
        "Pulse Lock -> Call/Response",
        "CallResponseSequencer + sync_lfo Arp + Euclidean(5,16) Muted Rim Ticks",
        (1.05, 1.10),
        "Modern pulsing ostinato & rim ticks enter as shakuhachi and celesta trade phrases",
    ),
    SectionSpec(
        "Act 3: Convergence of Truth",
        21,
        32,
        "3-Part Counterpoint -> Peak",
        "3-Voice Counterpoint + Swelling Sub/Cello + stereo_reverb_swell",
        (1.10, 1.16),
        "Shakuhachi, celesta & muted horn/strings weave in 3-part counterpoint as truth lands",
    ),
    SectionSpec(
        "Act 4: Fractured Uncertainty",
        33,
        40,
        "LockState Strip-Back -> Echoes",
        "LockState Cutback + Staggered Echoes + slice_and_reverse Shimmers",
        (1.04, 1.06),
        "Sudden strip-back separating voices into staggered echoes & reversed shimmer bursts",
    ),
    SectionSpec(
        "Act 5: Hanging on the Edge",
        41,
        46,
        "Final Rise -> Unresolved Hang",
        "LockState LPF 14600 -> 5200 Hz + Reverb 0.56 + C#7sus4/F#m(add9) Heartbeat",
        (1.06, 1.01),
        "Final rising melody dipping onto unresolved C#7sus4/F#m(add9) suspension & sub pulse",
    ),
)

# Declarative LockState scene snapshots driving the 5-Act tension & strip-back choreography
LOCK_STATES: dict[str, LockState] = {
    "shock_void": LockState(
        name="Shock Void",
        track_gains={
            "shakuhachi_lead": 0.92,
            "celesta_counter": 0.86,
            "horn_strings_motif": 0.0,
            "modern_pulse_arp": 0.0,
            "sub_cello_anchor": 0.58,
            "suspense_perc_fx": 0.88,
        },
        lpf_hz=4600.0,
        hpf_hz=26.0,
        reverb_wet=0.34,
        drive=1.02,
    ),
    "shock_awakening": LockState(
        name="Shock Awakening",
        track_gains={
            "shakuhachi_lead": 1.00,
            "celesta_counter": 0.94,
            "horn_strings_motif": 0.0,
            "modern_pulse_arp": 0.0,
            "sub_cello_anchor": 0.86,
            "suspense_perc_fx": 0.96,
        },
        lpf_hz=14400.0,
        hpf_hz=25.0,
        reverb_wet=0.22,
        drive=1.04,
    ),
    "questions_enter": LockState(
        name="Questions Enter",
        track_gains={
            "shakuhachi_lead": 1.00,
            "celesta_counter": 0.96,
            "horn_strings_motif": 0.0,
            "modern_pulse_arp": 0.84,
            "sub_cello_anchor": 0.94,
            "suspense_perc_fx": 0.92,
        },
        lpf_hz=13200.0,
        hpf_hz=25.0,
        reverb_wet=0.18,
        drive=1.05,
    ),
    "questions_tighten": LockState(
        name="Questions Tighten",
        track_gains={
            "shakuhachi_lead": 1.04,
            "celesta_counter": 1.02,
            "horn_strings_motif": 0.0,
            "modern_pulse_arp": 1.00,
            "sub_cello_anchor": 1.02,
            "suspense_perc_fx": 1.02,
        },
        lpf_hz=16400.0,
        hpf_hz=25.0,
        reverb_wet=0.24,
        drive=1.08,
    ),
    "convergence_rise": LockState(
        name="Convergence Rise",
        track_gains={
            "shakuhachi_lead": 1.04,
            "celesta_counter": 1.00,
            "horn_strings_motif": 0.94,
            "modern_pulse_arp": 0.96,
            "sub_cello_anchor": 1.04,
            "suspense_perc_fx": 1.00,
        },
        lpf_hz=15600.0,
        hpf_hz=25.0,
        reverb_wet=0.22,
        drive=1.09,
    ),
    "convergence_peak": LockState(
        name="Convergence Peak",
        track_gains={
            "shakuhachi_lead": 1.10,
            "celesta_counter": 1.06,
            "horn_strings_motif": 1.12,
            "modern_pulse_arp": 1.06,
            "sub_cello_anchor": 1.12,
            "suspense_perc_fx": 1.08,
        },
        lpf_hz=17400.0,
        hpf_hz=25.0,
        reverb_wet=0.34,
        drive=1.15,
    ),
    "fractured_strip": LockState(
        name="Fractured Strip-Back",
        track_gains={
            "shakuhachi_lead": 0.96,
            "celesta_counter": 1.00,
            "horn_strings_motif": 0.88,
            "modern_pulse_arp": 0.34,
            "sub_cello_anchor": 0.62,
            "suspense_perc_fx": 0.86,
        },
        lpf_hz=8400.0,
        hpf_hz=28.0,
        reverb_wet=0.38,
        drive=1.03,
    ),
    "fractured_drift": LockState(
        name="Fractured Drift",
        track_gains={
            "shakuhachi_lead": 0.98,
            "celesta_counter": 1.04,
            "horn_strings_motif": 0.92,
            "modern_pulse_arp": 0.56,
            "sub_cello_anchor": 0.78,
            "suspense_perc_fx": 0.94,
        },
        lpf_hz=12400.0,
        hpf_hz=26.0,
        reverb_wet=0.44,
        drive=1.05,
    ),
    "edge_statement": LockState(
        name="Edge Statement",
        track_gains={
            "shakuhachi_lead": 1.04,
            "celesta_counter": 0.96,
            "horn_strings_motif": 0.94,
            "modern_pulse_arp": 0.58,
            "sub_cello_anchor": 0.94,
            "suspense_perc_fx": 0.84,
        },
        lpf_hz=14600.0,
        hpf_hz=26.0,
        reverb_wet=0.28,
        drive=1.05,
    ),
    "edge_hang": LockState(
        name="Edge Unresolved Hang",
        track_gains={
            "shakuhachi_lead": 0.88,
            "celesta_counter": 0.92,
            "horn_strings_motif": 0.84,
            "modern_pulse_arp": 0.0,
            "sub_cello_anchor": 0.72,
            "suspense_perc_fx": 0.48,
        },
        lpf_hz=5200.0,
        hpf_hz=28.0,
        reverb_wet=0.56,
        drive=1.01,
    ),
}

# Declarative 46-bar arrangement grid across all 6 interlocking layers
ARRANGEMENT_GRID: dict[str, tuple[TrackBlock, ...]] = {
    "shakuhachi_lead": (
        TrackBlock(1, 10, "shaku_act1", gain_start=0.86, gain_end=0.98),
        TrackBlock(11, 20, "shaku_act2_cr", gain_start=0.96, gain_end=1.02),
        TrackBlock(21, 32, "shaku_act3", gain_start=1.00, gain_end=1.08),
        TrackBlock(33, 40, "shaku_act4", gain_start=0.90, gain_end=0.94),
        TrackBlock(41, 46, "shaku_act5", gain_start=1.00, gain_end=0.82),
    ),
    "celesta_counter": (
        TrackBlock(1, 10, "celesta_act1", gain_start=0.84, gain_end=0.94),
        TrackBlock(11, 20, "celesta_act2_cr", gain_start=0.94, gain_end=1.02),
        TrackBlock(21, 32, "celesta_act3", gain_start=0.94, gain_end=1.04),
        TrackBlock(33, 40, "celesta_act4", gain_start=0.96, gain_end=1.00),
        TrackBlock(41, 46, "celesta_act5", gain_start=0.92, gain_end=0.78),
    ),
    "horn_strings_motif": (
        # Withheld in Acts 1-2 so Act 3 3-part counterpoint hits with full emotional weight
        TrackBlock(21, 32, "horn_act3", gain_start=0.86, gain_end=1.10),
        TrackBlock(33, 40, "horn_act4", gain_start=0.84, gain_end=0.88),
        TrackBlock(41, 46, "horn_act5", gain_start=0.90, gain_end=0.70),
    ),
    "modern_pulse_arp": (
        # Silent in Act 1; enters in Act 2, swells in Act 3, strips back in Act 4, exits by Bar 44
        TrackBlock(11, 20, "pulse_act2", gain_start=0.78, gain_end=0.98),
        TrackBlock(21, 32, "pulse_act3", gain_start=0.96, gain_end=1.06),
        TrackBlock(33, 40, "pulse_act4", gain_start=0.52, gain_end=0.68),
        TrackBlock(41, 44, "pulse_act5", gain_start=0.64, gain_end=0.14),
    ),
    "sub_cello_anchor": (
        # Quiet low whisper entering mid-Act 1, locking in Act 2, swelling Act 3, heartbeat Act 5
        TrackBlock(5, 10, "sub_act1", gain_start=0.44, gain_end=0.78),
        TrackBlock(11, 20, "sub_act2", gain_start=0.88, gain_end=0.98),
        TrackBlock(21, 32, "sub_act3", gain_start=0.98, gain_end=1.10),
        TrackBlock(33, 40, "sub_act4", gain_start=0.66, gain_end=0.82),
        TrackBlock(41, 46, "sub_act5", gain_start=0.92, gain_end=0.54),
    ),
    "suspense_perc_fx": (
        TrackBlock(1, 10, "perc_act1", gain_start=0.84, gain_end=0.98),
        TrackBlock(11, 20, "perc_act2", gain_start=0.86, gain_end=1.00),
        TrackBlock(21, 32, "perc_act3", gain_start=0.98, gain_end=1.08),
        TrackBlock(33, 40, "perc_act4", gain_start=0.84, gain_end=0.94),
        TrackBlock(41, 46, "perc_act5", gain_start=0.82, gain_end=0.38),
    ),
}

TRACK_MIX_GAINS: dict[str, float] = {
    "shakuhachi_lead": 1.06,
    "celesta_counter": 0.90,
    "horn_strings_motif": 0.88,
    "modern_pulse_arp": 0.78,
    "sub_cello_anchor": 1.04,
    "suspense_perc_fx": 0.82,
}

KNOB_AUTOMATIONS: tuple[dict[str, object], ...] = (
    {
        "name": "Act 1 Shock Void -> Awakening Filter Bloom",
        "effect": "apply_state_morph + effect_reverse_swell",
        "target": "shakuhachi_lead, celesta_counter, suspense_perc_fx",
        "start_bar": 1,
        "end_bar": 10,
        "range": "LPF 4600 Hz -> 14400 Hz, reverb 0.34 -> 0.22, ~45% open space",
    },
    {
        "name": "Act 2 Call/Response & Tempo-Synced LFO Pulse",
        "effect": "CallResponseSequencer + sync_lfo + euclidean_pattern(5, 16)",
        "target": "shakuhachi_lead, celesta_counter, modern_pulse_arp, suspense_perc_fx",
        "start_bar": 11,
        "end_bar": 20,
        "range": "sync_lfo 1/8 -> 1/8T, LPF 13200 -> 16400 Hz",
    },
    {
        "name": "Act 3 Convergence 3-Part Counterpoint Swell",
        "effect": "apply_state_morph + stereo_reverb_swell + stereo_width_sculpt",
        "target": "shakuhachi_lead, celesta_counter, horn_strings_motif, sub_cello_anchor",
        "start_bar": 21,
        "end_bar": 32,
        "range": "LPF 15600 -> 17400 Hz, reverb 0.22 -> 0.34, drive 1.09 -> 1.15",
    },
    {
        "name": "Act 4 Fractured Strip-Back & Reversed Shimmers",
        "effect": "apply_state_morph + slice_and_reverse",
        "target": "celesta_counter, suspense_perc_fx, modern_pulse_arp",
        "start_bar": 33,
        "end_bar": 40,
        "range": "LPF 8400 -> 12400 Hz, reverb 0.38 -> 0.44, arp cut 0.34 -> 0.56",
    },
    {
        "name": "Act 5 Hanging on the Edge Unresolved Reverb Tail",
        "effect": "apply_state_morph + stereo_reverb_swell",
        "target": "master_bus",
        "start_bar": 41,
        "end_bar": 46,
        "range": "LPF 14600 -> 5200 Hz, reverb 0.28 -> 0.56, C#7sus4/F#m(add9) hang",
    },
)

PERFORM_FX_EVENTS: tuple[dict[str, object], ...] = (
    {
        "name": "Act 1 Ghostly Reverse Breath Swells",
        "effect": "effect_reverse_swell + apply_state_morph",
        "start_bar": 1,
        "end_bar": 10,
        "details": "Reverse chord/breath suctions framing isolated shakuhachi & celesta phrases",
    },
    {
        "name": "Act 2 Non-Overlapping Call & Response",
        "effect": "CallResponseSequencer + sync_lfo",
        "start_bar": 11,
        "end_bar": 20,
        "details": "Shakuhachi calls & celesta answers trade cleanly over pulsing synth ostinato",
    },
    {
        "name": "Act 3 Three-Part Counterpoint Convergence",
        "effect": "apply_state_morph + multiband_split + stereo_width_sculpt",
        "start_bar": 21,
        "end_bar": 32,
        "details": "Woodwind, celesta & muted horn/strings lock together over wide bowed cello/sub",
    },
    {
        "name": "Act 4 LockState Strip-Back & Reversed Echoes",
        "effect": "apply_state_morph + slice_and_reverse",
        "start_bar": 33,
        "end_bar": 40,
        "details": "Sudden drop into staggered melodic echoes and reversed harmonic shimmer bursts",
    },
    {
        "name": "Act 5 Unresolved Suspension & Sub Heartbeat",
        "effect": "apply_state_morph + stereo_reverb_swell",
        "start_bar": 41,
        "end_bar": 46,
        "details": "Rising melody dips onto hanging C#7sus4/F#m(add9) over faint sub heartbeat",
    },
)

CUTOUT_EVENTS: tuple[dict[str, object], ...] = (
    {
        "start_bar": 33,
        "end_bar": 33,
        "kind": "LockState strip-back drop into Act 4 fractured echoes",
    },
    {
        "start_bar": 45,
        "end_bar": 46,
        "kind": "modern_pulse_arp drop-out leaving unresolved suspension & sub heartbeat",
    },
)

TURNAROUND_EVENTS: tuple[dict[str, object], ...] = (
    {"bar": 10, "kind": "C#7sus4 ghostly reverse swell pulling into Act 2 pulse"},
    {"bar": 20, "kind": "full-bar reverse suction swell launching Act 3 convergence"},
    {"bar": 26, "kind": "augmented/Dorian modal pivot into intensified 3-part Cycle B"},
    {"bar": 32, "kind": "reverse breath cliff into sudden Act 4 LockState strip-back"},
    {"bar": 40, "kind": "reversed celesta shimmer & C#7sus4 swell into Act 5 finale"},
    {"bar": 46, "kind": "unresolved F#m(add9) G#4 suspension fading over sub heartbeat"},
)


def apply_console_rpg_warmth(audio: np.ndarray) -> np.ndarray:
    """Apply gentle high-rate ~28 kHz 12-bit sampler warmth to nostalgic console RPG layers."""
    # Pre-bandlimit near ~13.6 kHz (~28 kHz effective Nyquist) & blend subtle 12-bit DAC character
    rpg_band = lowpass_filter(audio, cutoff_hz=13600.0, order=3, sample_rate=SAMPLE_RATE)
    vintage_12bit = effect_12bit_sampler(rpg_band, bits=12, downsample=2, sample_rate=SAMPLE_RATE)
    return (rpg_band * np.float32(0.62) + vintage_12bit * np.float32(0.38)).astype(np.float32)


def _build_clip_library() -> dict[str, np.ndarray]:
    """Synthesize and cache all Act-aligned Fractured Revelation clips once per render."""
    shaku_act2, celesta_act2 = render_act2_call_response(
        bars=10, start_bar_global=11, seed=7301, apply_reverb=True
    )
    return {
        "shaku_act1": shakuhachi_act1_10bars(start_bar_global=1, seed=7101),
        "shaku_act2_cr": shaku_act2,
        "shaku_act3": shakuhachi_act3_convergence_12bars(start_bar_global=21, seed=7401),
        "shaku_act4": shakuhachi_act4_echoes_8bars(start_bar_global=33, seed=7501),
        "shaku_act5": shakuhachi_act5_outro_6bars(start_bar_global=41, seed=7601),
        "celesta_act1": celesta_act1_10bars(start_bar_global=1, seed=7201),
        "celesta_act2_cr": celesta_act2,
        "celesta_act3": celesta_act3_counterpoint_12bars(start_bar_global=21, seed=7441),
        "celesta_act4": celesta_act4_fractured_8bars(start_bar_global=33, seed=7541),
        "celesta_act5": celesta_act5_outro_6bars(start_bar_global=41, seed=7641),
        "horn_act3": horn_strings_act3_12bars(start_bar_global=21),
        "horn_act4": horn_strings_act4_echoes_8bars(start_bar_global=33),
        "horn_act5": horn_strings_act5_outro_6bars(start_bar_global=41),
        "pulse_act2": modern_pulse_arp_loop(bars=10, mode="pulse", start_bar_global=11, seed=7701),
        "pulse_act3": modern_pulse_arp_loop(
            bars=12, mode="convergence", start_bar_global=21, seed=7721
        ),
        "pulse_act4": modern_pulse_arp_loop(
            bars=8, mode="fractured", start_bar_global=33, seed=7733
        ),
        "pulse_act5": modern_pulse_arp_loop(
            bars=4, mode="fractured", start_bar_global=41, seed=7741
        ),
        "sub_act1": sub_cello_anchor_loop(bars=6, mode="whisper", start_bar_global=5, seed=7805),
        "sub_act2": sub_cello_anchor_loop(bars=10, mode="pedal", start_bar_global=11, seed=7811),
        "sub_act3": sub_cello_anchor_loop(
            bars=12, mode="convergence", start_bar_global=21, seed=7821
        ),
        "sub_act4": sub_cello_anchor_loop(bars=8, mode="pedal", start_bar_global=33, seed=7833),
        "sub_act5": sub_cello_anchor_loop(
            bars=6, mode="heartbeat", start_bar_global=41, seed=7841
        ),
        "perc_act1": suspense_perc_fx_loop(bars=10, mode="act1", start_bar_global=1, seed=7901),
        "perc_act2": suspense_perc_fx_loop(bars=10, mode="act2", start_bar_global=11, seed=7911),
        "perc_act3": suspense_perc_fx_loop(bars=12, mode="act3", start_bar_global=21, seed=7921),
        "perc_act4": suspense_perc_fx_loop(bars=8, mode="act4", start_bar_global=33, seed=7933),
        "perc_act5": suspense_perc_fx_loop(bars=6, mode="act5", start_bar_global=41, seed=7941),
    }


def section_for_bar(bar_number: int) -> SectionSpec:
    """Return the SectionSpec containing a 1-based bar number."""
    for sec in SECTIONS:
        if sec.start_bar <= bar_number <= sec.end_bar:
            return sec
    return SECTIONS[-1]


def _tile_clip(clip: np.ndarray, target_samples: int) -> np.ndarray:
    """Tile or trim a clip to exact integer target_samples without phase drift."""
    c_len = clip.shape[0]
    if c_len <= 0 or target_samples <= 0:
        return make_stereo_buffer(target_samples)
    reps = (target_samples + c_len - 1) // c_len
    return np.tile(clip, (reps, 1))[:target_samples].astype(np.float32, copy=True)


def _render_block(block: TrackBlock, clip_lib: dict[str, np.ndarray]) -> np.ndarray:
    """Render a TrackBlock with linear gain automation & smooth click-free edge fades."""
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

    edge = min(n // 4, int(0.014 * SAMPLE_RATE))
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
    xf_ms: float = 36.0,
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


def _apply_scene_morphs(  # pylint: disable=too-many-locals
    base_mix: np.ndarray,
    scaled_stems: dict[str, np.ndarray],
) -> np.ndarray:
    """Apply LockState scene morphs across all 5 Acts of the suspense narrative arc."""
    out = base_mix.copy()

    morph_plan = (
        (0, 10, "shock_void", "shock_awakening", 42.0),
        (10, 20, "questions_enter", "questions_tighten", 44.0),
        (20, 32, "convergence_rise", "convergence_peak", 48.0),
        (32, 40, "fractured_strip", "fractured_drift", 32.0),
        (40, TOTAL_BARS, "edge_statement", "edge_hang", 48.0),
    )
    for b0, b1, state_a_key, state_b_key, xf_ms in morph_plan:
        s0 = bar_to_sample(b0)
        s1 = TOTAL_SAMPLES if b1 >= TOTAL_BARS else bar_to_sample(b1)
        morphed = apply_state_morph(
            scaled_stems,
            LOCK_STATES[state_a_key],
            LOCK_STATES[state_b_key],
            s0,
            s1,
            curve="cosine",
        )
        if b1 >= TOTAL_BARS:
            # Gentle final 1.6 s raised-cosine breath-out preserving the hanging suspension
            tail_n = min(morphed.shape[0] // 2, int(1.6 * SAMPLE_RATE))
            if tail_n > 1:
                fade_out = (
                    0.5 * (1.0 + np.cos(np.linspace(0.0, np.pi, tail_n, dtype=np.float32)))
                )[:, np.newaxis]
                morphed[-tail_n:] *= fade_out
        _crossfade_replace(out, s0, s1, morphed, xf_ms=xf_ms)

    return out


def apply_hybrid_master(
    mix: np.ndarray,
    target_dbfs: float = -1.0,
) -> tuple[np.ndarray, float]:
    """Modern hybrid score mastering: mono < 120 Hz lows, wide upper stereo, soft glue."""
    headroom = mix * np.float32(0.56)
    wide = stereo_width_sculpt(
        headroom,
        sub_mono_hz=120.0,
        mid_width=1.16,
        high_width=1.34,
        high_hz=2600.0,
        sample_rate=SAMPLE_RATE,
    )
    glued = soft_clip(wide, drive=1.14)
    target_peak = 10.0 ** (target_dbfs / 20.0)
    peak = float(np.max(np.abs(glued)))
    norm_scale = target_peak / peak if peak > 1e-9 else 1.0
    return (glued * np.float32(norm_scale)).astype(np.float32), norm_scale


def build_arrangement_map() -> dict:  # pylint: disable=too-many-locals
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
        f"  FRACTURED REVELATION RENDER COMPLETE  |  {BPM} BPM  |  F# Minor Modal Suspense  |  "
        f"{TOTAL_BARS} Bars ({arrangement_map['duration_formatted']} / "
        f"{arrangement_map['duration_seconds']:.2f}s)"
    )
    print("=" * 120)
    print(f"  {'Bars':<10} {'Time':<13} {'Section':<30} {'Scene / Dynamics':<32} {'Active Tracks'}")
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
            f"{sec['name']:<30} {sec['scene_morph']:<32} {', '.join(active)}"
        )
    print("=" * 120)
    print()


def render_track(  # pylint: disable=too-many-locals,too-many-branches
    output_dir: Path | None = None,
    export_stems: bool = False,
    quiet: bool = False,
) -> dict:
    """Render the full 46-bar (02:00) Fractured Revelation suspense theme + arrangement map."""
    target_dir = output_dir if output_dir is not None else OUTPUT_DIR
    target_dir.mkdir(parents=True, exist_ok=True)

    if not quiet:
        print(f"Rendering {TRACK_TITLE} ({TOTAL_BARS} bars @ {BPM} BPM, 02:00)...")
        print(
            "  Synthesizing shakuhachi, celesta/harp, muted horn/strings, "
            "LFO pulse arp, sub-cello & reverse/Euclidean FX..."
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

    if not quiet:
        print(
            "  Applying ~28 kHz 12-bit warmth to console RPG stems "
            "(keeping modern pulse & sub-cello full-bandwidth)..."
        )

    # 50/50 retro-modern split: warm ~28 kHz 12-bit sampler sheen on nostalgic RPG layers only;
    # modern_pulse_arp, sub_cello_anchor & suspense_perc_fx remain full-bandwidth modern.
    scaled_stems: dict[str, np.ndarray] = {}
    for t_name in TRACK_NAMES:
        raw_stem = tracks[t_name]
        processed = (
            apply_console_rpg_warmth(raw_stem) if t_name in RETRO_RPG_LAYERS else raw_stem
        )
        scaled_stems[t_name] = (processed * np.float32(TRACK_MIX_GAINS[t_name])).astype(np.float32)

    base_mix = make_stereo_buffer(TOTAL_SAMPLES)
    for stem in scaled_stems.values():
        base_mix += stem

    morphed_mix = _apply_scene_morphs(base_mix, scaled_stems)
    master_audio, norm_scale = apply_hybrid_master(morphed_mix, target_dbfs=-1.0)

    master_path = target_dir / MASTER_OGG_PATH.name
    map_path = target_dir / ARRANGEMENT_MAP_PATH.name
    write_ogg(master_path, master_audio, sample_rate=SAMPLE_RATE)
    if not quiet:
        print(f"Wrote master OGG: {master_path}")

    if export_stems:
        stem_scale = np.float32(0.56 * norm_scale)
        for t_name in TRACK_NAMES:
            stem_path = target_dir / f"stem_{t_name}.ogg"
            stem_audio = scaled_stems[t_name] * stem_scale
            if float(np.max(np.abs(stem_audio))) > 0.98:
                stem_audio = soft_clip(stem_audio, drive=1.1) * np.float32(0.95)
            write_ogg(stem_path, stem_audio, sample_rate=SAMPLE_RATE)
            if not quiet:
                print(f"Wrote stem OGG:   {stem_path}")

        # Export standard stem_bass.ogg alias mapped to sub_cello_anchor for visualizers/remixing
        bass_stem_path = target_dir / "stem_bass.ogg"
        bass_stem = scaled_stems["sub_cello_anchor"] * stem_scale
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
        description="Render the 46-bar (02:00) Fractured Revelation 92 BPM suspense RPG theme."
    )
    parser.add_argument("--stems", action="store_true", help="Also export individual stem OGGs.")
    return parser.parse_args()


if __name__ == "__main__":
    cli_args = _parse_args()
    render_track(export_stems=cli_args.stems)
