# SPDX-License-Identifier: CC-BY-SA-4.0
# Copyright 2026 Dustin Massop
"""Crimson Horizon: 128-bar (04:00) 128 BPM Epic Passionate Big Beat Electronic renderer."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Callable, Optional

import numpy as np

from audio_io import write_ogg
from groovebox import (
    LockState,
    apply_state_morph,
    effect_beat_repeat,
    effect_tape_stop,
    morph_states,
)
from synth import (
    bus_soft_clip,
    compute_sidechain_envelope,
    effect_dotted_delay,
    lowpass_sweep,
    make_stereo_buffer,
    soft_clip,
)
from tracks.crimson_horizon.config import (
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
from tracks.crimson_horizon.patterns import (
    acid_reese_bass_loop,
    arp_pulse_loop,
    breakdown_piano_bell_motif,
    drums_breakbeat_loop,
    lead_brass_hook_loop,
    perc_fills_groove,
    perc_relentless_build_16bars,
    perc_storm_reentry_10bars,
    string_anthem_loop,
    sub_bass_loop,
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
    """Declarative clip placement and gain automation over 1-based inclusive bars."""

    start_bar: int
    end_bar: int
    clip: str
    gain_start: float = 1.0
    gain_end: float = 1.0
    lp_sweep: Optional[tuple[float, float]] = None


# 128-bar (04:00 at 128 BPM) 7-section Big Beat Electronic journey
SECTIONS: tuple[SectionSpec, ...] = (
    SectionSpec(
        "Rising Horizon",
        1,
        16,
        "Radio -> Full Clarity",
        "Filtered breakbeat + sub pulse morphing via LockState from radio flavor to full spectrum",
    ),
    SectionSpec(
        "Ignition",
        17,
        32,
        "Big Beat Pocket Lock",
        "Heavy breakbeat drums, growling bus_soft_clip acid/reese bass & HarmonyTrack arp lock in",
    ),
    SectionSpec(
        "Anthem Drop 1",
        33,
        56,
        "Full Anthem + Beat Repeat",
        "Soaring brass lead & analog strings erupt; capped by Bar 56 effect_beat_repeat turnaround",
    ),
    SectionSpec(
        "Eye of the Storm",
        57,
        72,
        "Hats Bar 63 + Snare -> Stop",
        "Bars 57-62 lush strings/bells, Bar 63 16th hats, Bars 71-72 snare into effect_tape_stop",
    ),
    SectionSpec(
        "Relentless Build",
        73,
        88,
        "LPF/Drive + Snare Ratchets",
        "16-bar morph_states sweep raising LPF, drive & probability-driven snare ratchets",
    ),
    SectionSpec(
        "Catharsis Climax",
        89,
        112,
        "Octave Brass + Max Drive",
        "Peak passion: octave-doubled brass hook, sweeping strings, arp & thunderous Big Beat",
    ),
    SectionSpec(
        "Afterglow Outro",
        113,
        128,
        "Dissolve -> Reverb Tail",
        "LockState morph gradually dissolves drums & bass into echoing strings & warm LPF fade",
    ),
)


# Declarative LockState snapshots powering section transitions
LOCK_STATES: dict[str, LockState] = {
    "radio_horizon": LockState(
        name="Radio Horizon",
        track_gains={
            "drums_breakbeat": 0.72,
            "perc_fills": 0.45,
            "sub_bass": 0.55,
            "acid_reese_bass": 0.40,
            "string_anthem": 0.55,
            "lead_brass_hook": 0.0,
            "arp_pulse": 0.35,
        },
        lpf_hz=1200.0,
        hpf_hz=110.0,
        reverb_wet=0.22,
        drive=1.05,
        speaker_mode="radio",
    ),
    "ignition_ready": LockState(
        name="Ignition Ready",
        track_gains={
            "drums_breakbeat": 1.00,
            "perc_fills": 0.85,
            "sub_bass": 1.00,
            "acid_reese_bass": 0.92,
            "string_anthem": 0.78,
            "lead_brass_hook": 0.0,
            "arp_pulse": 0.90,
        },
        lpf_hz=16500.0,
        hpf_hz=28.0,
        reverb_wet=0.06,
        drive=1.22,
        speaker_mode=None,
    ),
    "storm_entry": LockState(
        name="Storm Entry",
        track_gains={
            "drums_breakbeat": 0.0,
            "perc_fills": 0.90,
            "sub_bass": 0.0,
            "acid_reese_bass": 0.0,
            "string_anthem": 0.94,
            "lead_brass_hook": 0.92,
            "arp_pulse": 0.25,
        },
        lpf_hz=7200.0,
        hpf_hz=85.0,
        reverb_wet=0.30,
        drive=1.02,
    ),
    "storm_deep": LockState(
        name="Storm Deep",
        track_gains={
            "drums_breakbeat": 0.0,
            "perc_fills": 1.06,
            "sub_bass": 0.0,
            "acid_reese_bass": 0.0,
            "string_anthem": 1.02,
            "lead_brass_hook": 1.00,
            "arp_pulse": 0.42,
        },
        lpf_hz=11500.0,
        hpf_hz=55.0,
        reverb_wet=0.46,
        drive=1.06,
    ),
    "build_start": LockState(
        name="Build Start",
        track_gains={
            "drums_breakbeat": 0.25,
            "perc_fills": 0.72,
            "sub_bass": 0.35,
            "acid_reese_bass": 0.30,
            "string_anthem": 0.78,
            "lead_brass_hook": 0.45,
            "arp_pulse": 0.70,
        },
        lpf_hz=720.0,
        hpf_hz=45.0,
        reverb_wet=0.38,
        drive=1.10,
    ),
    "build_peak": LockState(
        name="Build Peak",
        track_gains={
            "drums_breakbeat": 0.92,
            "perc_fills": 1.08,
            "sub_bass": 0.85,
            "acid_reese_bass": 0.98,
            "string_anthem": 1.04,
            "lead_brass_hook": 0.92,
            "arp_pulse": 1.06,
        },
        lpf_hz=15500.0,
        hpf_hz=320.0,
        reverb_wet=0.14,
        drive=1.95,
    ),
    "outro_start": LockState(
        name="Outro Start",
        track_gains={
            "drums_breakbeat": 0.90,
            "perc_fills": 0.72,
            "sub_bass": 0.88,
            "acid_reese_bass": 0.76,
            "string_anthem": 0.96,
            "lead_brass_hook": 0.70,
            "arp_pulse": 0.72,
        },
        lpf_hz=11500.0,
        hpf_hz=30.0,
        reverb_wet=0.22,
        drive=1.12,
    ),
    "afterglow_end": LockState(
        name="Afterglow End",
        track_gains={
            "drums_breakbeat": 0.0,
            "perc_fills": 0.0,
            "sub_bass": 0.0,
            "acid_reese_bass": 0.0,
            "string_anthem": 0.22,
            "lead_brass_hook": 0.0,
            "arp_pulse": 0.05,
        },
        lpf_hz=420.0,
        hpf_hz=110.0,
        reverb_wet=0.62,
        drive=1.00,
    ),
}


# Declarative 128-bar arrangement grid across all 7 tracks
ARRANGEMENT_GRID: dict[str, tuple[TrackBlock, ...]] = {
    "drums_breakbeat": (
        TrackBlock(1, 16, "drums_main", gain_start=0.80, gain_end=1.00),
        TrackBlock(17, 32, "drums_main", gain_start=1.00, gain_end=1.04),
        TrackBlock(33, 56, "drums_climax", gain_start=1.04, gain_end=1.08),
        # Bars 57-72 muted during Eye of the Storm emotional breakdown
        TrackBlock(73, 87, "drums_main", gain_start=0.35, gain_end=0.95),
        TrackBlock(89, 112, "drums_climax", gain_start=1.08, gain_end=1.12),
        TrackBlock(113, 124, "drums_main", gain_start=0.92, gain_end=0.12),
    ),
    "perc_fills": (
        TrackBlock(9, 16, "perc_mid", gain_start=0.45, gain_end=0.85),
        TrackBlock(17, 32, "perc_mid", gain_start=0.84, gain_end=0.92),
        TrackBlock(33, 56, "perc_high", gain_start=0.94, gain_end=1.02),
        # Bars 57-62 silent (stripped breakdown); Bars 63-72 16th hats + Bars 71-72 snare fill
        TrackBlock(63, 72, "perc_storm_reentry", gain_start=0.86, gain_end=1.08),
        # Bars 73-88: 16-bar escalating snare ratchet build
        TrackBlock(73, 88, "perc_build_16", gain_start=0.96, gain_end=1.08),
        TrackBlock(89, 112, "perc_high", gain_start=1.00, gain_end=1.08),
        TrackBlock(113, 120, "perc_mid", gain_start=0.78, gain_end=0.18),
    ),
    "sub_bass": (
        TrackBlock(1, 16, "sub_a", gain_start=0.65, gain_end=0.95),
        TrackBlock(17, 32, "sub_a", gain_start=1.00, gain_end=1.04),
        TrackBlock(33, 56, "sub_a", gain_start=1.04, gain_end=1.08),
        # Bars 57-72 muted in Eye of the Storm
        TrackBlock(73, 87, "sub_b", gain_start=0.45, gain_end=0.92),
        TrackBlock(89, 112, "sub_b", gain_start=1.08, gain_end=1.12),
        TrackBlock(113, 124, "sub_a", gain_start=0.92, gain_end=0.08),
    ),
    "acid_reese_bass": (
        TrackBlock(5, 16, "reese_a", gain_start=0.42, gain_end=0.90),
        TrackBlock(17, 32, "reese_a", gain_start=0.96, gain_end=1.04),
        TrackBlock(33, 56, "reese_a_agg", gain_start=1.02, gain_end=1.08),
        # Bars 57-72 muted in Eye of the Storm
        TrackBlock(73, 87, "reese_b", gain_start=0.40, gain_end=0.96),
        TrackBlock(89, 112, "reese_b_agg", gain_start=1.06, gain_end=1.12),
        TrackBlock(113, 122, "reese_a", gain_start=0.84, gain_end=0.10),
    ),
    "string_anthem": (
        TrackBlock(5, 16, "strings_a", gain_start=0.48, gain_end=0.82),
        TrackBlock(33, 56, "strings_a", gain_start=0.92, gain_end=1.02),
        TrackBlock(57, 72, "strings_b", gain_start=0.96, gain_end=1.06),
        TrackBlock(73, 88, "strings_b", gain_start=0.82, gain_end=1.04),
        TrackBlock(89, 112, "strings_b", gain_start=1.02, gain_end=1.10),
        TrackBlock(113, 128, "strings_a", gain_start=0.96, gain_end=0.04),
    ),
    "lead_brass_hook": (
        # Bars 33-56: Anthem Drop 1 soaring brass/saw hook
        TrackBlock(33, 56, "lead_drop1", gain_start=0.96, gain_end=1.06),
        # Bars 57-72: Intimate Eye of the Storm piano/bell motif
        TrackBlock(57, 72, "bell_storm", gain_start=0.92, gain_end=1.04),
        # Bars 81-88: Brass hook swells back in during second half of Relentless Build
        TrackBlock(81, 88, "lead_climax", gain_start=0.42, gain_end=0.92),
        # Bars 89-112: Catharsis Climax octave-doubled brass anthem
        TrackBlock(89, 112, "lead_climax", gain_start=1.04, gain_end=1.12),
        # Bars 113-120: Fading echo in Afterglow Outro
        TrackBlock(113, 120, "lead_drop1", gain_start=0.72, gain_end=0.12),
    ),
    "arp_pulse": (
        TrackBlock(9, 16, "arp_a", gain_start=0.35, gain_end=0.84),
        TrackBlock(17, 32, "arp_a", gain_start=0.92, gain_end=1.00),
        TrackBlock(33, 56, "arp_a", gain_start=0.86, gain_end=0.94),
        TrackBlock(65, 72, "arp_b", gain_start=0.22, gain_end=0.52),
        TrackBlock(73, 88, "arp_b", gain_start=0.72, gain_end=1.06),
        TrackBlock(89, 112, "arp_b", gain_start=0.96, gain_end=1.04),
        TrackBlock(113, 124, "arp_a", gain_start=0.76, gain_end=0.06),
    ),
}

TRACK_MIX_GAINS: dict[str, float] = {
    "drums_breakbeat": 1.06,
    "perc_fills": 0.88,
    "sub_bass": 1.00,
    "acid_reese_bass": 1.00,
    "string_anthem": 0.86,
    "lead_brass_hook": 0.92,
    "arp_pulse": 0.64,
}

PERFORM_FX_EVENTS: tuple[dict[str, object], ...] = (
    {
        "name": "Rising Horizon Radio -> Full-Spectrum LockState Morph",
        "effect": "effect_speaker_flavor + apply_state_morph",
        "start_bar": 1,
        "end_bar": 16,
        "details": "Radio flavor & 1200 Hz LPF morphing cleanly into full clarity",
    },
    {
        "name": "Anthem Drop 1 Beat-Repeat Turnaround",
        "effect": "effect_beat_repeat",
        "start_bar": 56,
        "end_bar": 56,
        "details": "1/8-beat slice x 8 repeats with rising filter sweep into Breakdown",
    },
    {
        "name": "Eye of the Storm Lush LockState Morph & Tape Stop",
        "effect": "apply_state_morph + effect_tape_stop",
        "start_bar": 57,
        "end_bar": 72,
        "details": "Reverb strings + bell motif ending Bar 72 with 2-beat vinyl tape stop",
    },
    {
        "name": "Relentless Build 16-Bar Scene Morph & Snare Ratchets",
        "effect": "morph_states + render_step_sequence",
        "start_bar": 73,
        "end_bar": 88,
        "details": "LPF 720->15500 Hz, drive 1.1->1.95x & escalating probability ratchets",
    },
    {
        "name": "Catharsis Climax Midpoint Beat-Repeat Lift",
        "effect": "effect_beat_repeat",
        "start_bar": 100,
        "end_bar": 100,
        "details": "1/4-beat slice x 4 repeats with rising filter sweep into final peak",
    },
    {
        "name": "Afterglow Outro Dissolve Morph",
        "effect": "apply_state_morph",
        "start_bar": 113,
        "end_bar": 128,
        "details": "Drums & bass dissolve into echoing strings, 420 Hz LPF & reverb tail",
    },
)


def _build_clip_library() -> dict[str, np.ndarray]:
    """Synthesize and cache all reusable clips once per render."""
    builders: dict[str, Callable[[], np.ndarray]] = {
        "drums_main": lambda: drums_breakbeat_loop(bars=4, climax=False, seed=7101),
        "drums_climax": lambda: drums_breakbeat_loop(bars=4, climax=True, seed=7151),
        "perc_mid": lambda: perc_fills_groove(bars=4, intensity=0.72, seed=7201),
        "perc_high": lambda: perc_fills_groove(bars=4, intensity=1.00, seed=7251),
        "perc_storm_reentry": lambda: perc_storm_reentry_10bars(seed=7281),
        "perc_build_16": lambda: perc_relentless_build_16bars(seed=7301),
        "sub_a": lambda: sub_bass_loop(bars=4, prog="a"),
        "sub_b": lambda: sub_bass_loop(bars=4, prog="b"),
        "reese_a": lambda: acid_reese_bass_loop(bars=4, prog="a", aggressive=False),
        "reese_a_agg": lambda: acid_reese_bass_loop(bars=4, prog="a", aggressive=True),
        "reese_b": lambda: acid_reese_bass_loop(bars=4, prog="b", aggressive=False),
        "reese_b_agg": lambda: acid_reese_bass_loop(bars=4, prog="b", aggressive=True),
        "strings_a": lambda: string_anthem_loop(bars=4, prog="a"),
        "strings_b": lambda: string_anthem_loop(bars=4, prog="b"),
        "lead_drop1": lambda: lead_brass_hook_loop(bars=8, start_bar_global=33, octave_double=False),
        "lead_climax": lambda: lead_brass_hook_loop(bars=8, start_bar_global=89, octave_double=True),
        "bell_storm": lambda: breakdown_piano_bell_motif(bars=4, start_bar_global=57),
        "arp_a": lambda: arp_pulse_loop(bars=4, start_bar_global=17, seed=7401),
        "arp_b": lambda: arp_pulse_loop(bars=4, start_bar_global=89, seed=7451),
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


def _apply_scene_morphs_and_perform_fx(
    base_mix: np.ndarray,
    scaled_stems: dict[str, np.ndarray],
) -> np.ndarray:
    """Apply LockState scene morphs, effect_beat_repeat turnarounds, & Bar 72 tape stop."""
    out = base_mix.copy()

    # 1) Rising Horizon (Bars 1-16): Radio speaker flavor -> full-spectrum LockState morph
    s0, s1 = bar_to_sample(0), bar_to_sample(16)
    intro_morph = apply_state_morph(
        scaled_stems,
        LOCK_STATES["radio_horizon"],
        LOCK_STATES["ignition_ready"],
        s0,
        s1,
        curve="cosine",
    )
    _crossfade_replace(out, s0, s1, intro_morph, xf_ms=35.0)

    # 2) Anthem Drop 1 Bar 56 turnaround: effect_beat_repeat (1/8-beat x 8 with rising filter)
    b56_0, b56_1 = bar_to_sample(55), bar_to_sample(56)
    out[b56_0:b56_1] = effect_beat_repeat(
        out[b56_0:b56_1],
        repeat_samples=SAMPLES_PER_BEAT // 2,
        num_repeats=8,
        filter_rise=True,
        sample_rate=SAMPLE_RATE,
    )

    # 3) Eye of the Storm (Bars 57-72): Lush reverb LockState morph + Bar 72 tape stop!
    s57, s72 = bar_to_sample(56), bar_to_sample(72)
    storm_morph = apply_state_morph(
        scaled_stems,
        LOCK_STATES["storm_entry"],
        LOCK_STATES["storm_deep"],
        s57,
        s72,
        curve="cosine",
    )
    storm_stopped = effect_tape_stop(
        storm_morph, stop_beats=2.0, bpm=BPM, curve=2.2, sample_rate=SAMPLE_RATE
    )
    _crossfade_replace(out, s57, s72, storm_stopped, xf_ms=40.0)

    # 4) Relentless Build (Bars 73-88): 16-bar morph_states LPF + drive + ratchet sweep
    s73, s88 = bar_to_sample(72), bar_to_sample(88)
    build_morph = apply_state_morph(
        scaled_stems,
        LOCK_STATES["build_start"],
        LOCK_STATES["build_peak"],
        s73,
        s88,
        curve="exp",
    )
    _crossfade_replace(out, s73, s88, build_morph, xf_ms=35.0)

    # 5) Catharsis Climax Bar 100 energy lift: crisp 1/4-beat repeat turnaround
    b100_0, b100_1 = bar_to_sample(99), bar_to_sample(100)
    out[b100_0:b100_1] = effect_beat_repeat(
        out[b100_0:b100_1],
        repeat_samples=SAMPLES_PER_BEAT // 2,
        num_repeats=4,
        filter_rise=True,
        sample_rate=SAMPLE_RATE,
    )

    # 6) Afterglow Outro (Bars 113-128): Dissolve LockState morph into echoing strings & reverb
    s113, s128 = bar_to_sample(112), TOTAL_SAMPLES
    outro_morph = apply_state_morph(
        scaled_stems,
        LOCK_STATES["outro_start"],
        LOCK_STATES["afterglow_end"],
        s113,
        s128,
        curve="cosine",
    )
    # Clean final 1.2s fade to silence at Bar 128 end
    tail_n = min(outro_morph.shape[0] // 2, int(1.2 * SAMPLE_RATE))
    if tail_n > 1:
        outro_morph[-tail_n:] *= np.linspace(1.0, 0.0, tail_n, dtype=np.float32)[:, np.newaxis]
    _crossfade_replace(out, s113, s128, outro_morph, xf_ms=45.0)

    return out


def apply_master_bus(mix: np.ndarray, target_dbfs: float = -0.8) -> tuple[np.ndarray, float]:
    """Apply Big Beat master glue compression, soft-clip saturation & normalization."""
    headroom = mix * np.float32(0.52)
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

    glued = soft_clip(headroom * gain_curve[:, np.newaxis], drive=1.26)
    target_peak = 10.0 ** (target_dbfs / 20.0)
    peak = float(np.max(np.abs(glued)))
    norm_scale = target_peak / peak if peak > 1e-9 else 1.0
    return (glued * np.float32(norm_scale)).astype(np.float32), norm_scale


def build_arrangement_map() -> dict:
    """Build declarative bar-to-timestamp and live-looper track map for player.py."""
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
        "perform_fx": list(PERFORM_FX_EVENTS),
        "sections": sections_meta,
        "bars": bars_meta,
    }


def print_summary_table(arrangement_map: dict) -> None:
    """Print a concise Bar-to-Timestamp summary table to stdout."""
    print()
    print("=" * 108)
    print(
        f"  CRIMSON HORIZON RENDER COMPLETE  |  {BPM} BPM  |  F Minor / Dorian  |  "
        f"{TOTAL_BARS} Bars ({arrangement_map['duration_formatted']} / "
        f"{arrangement_map['duration_seconds']:.2f}s)"
    )
    print("=" * 108)
    print(f"  {'Bars':<10} {'Time':<13} {'Section':<24} {'Scene / Perform FX':<28} {'Active Tracks'}")
    print("-" * 108)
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
            f"{sec['name']:<24} {sec['scene_morph']:<28} {', '.join(active)}"
        )
    print("=" * 108)
    print()


def render_track(
    output_dir: Path | None = None,
    export_stems: bool = False,
    quiet: bool = False,
) -> dict:
    """Render the full 128-bar (~4:00) Crimson Horizon Big Beat track + arrangement_map.json."""
    target_dir = output_dir if output_dir is not None else OUTPUT_DIR
    target_dir.mkdir(parents=True, exist_ok=True)

    if not quiet:
        print(f"Rendering {TRACK_TITLE} ({TOTAL_BARS} bars @ {BPM} BPM, ~04:00)...")
        print("  Synthesizing Big Beat breakbeats, acid/reese bass, strings, brass & HarmonyTrack arp...")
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

    # Stereo dotted-eighth delay on soaring lead & driving arp
    if not quiet:
        print("  Applying dotted delay, heavy kick sidechain, bus_soft_clip, LockState morphs & Perform FX...")
    tracks["lead_brass_hook"] = effect_dotted_delay(
        tracks["lead_brass_hook"], bpm=BPM, mix=0.26, feedback=0.40, cutoff_hz=3200.0
    )
    tracks["arp_pulse"] = effect_dotted_delay(
        tracks["arp_pulse"], bpm=BPM, mix=0.20, feedback=0.34, cutoff_hz=3800.0
    )

    # Heavy Big Beat kick sidechain ducking on bass bus, strings & arp
    sc_bass = compute_sidechain_envelope(
        tracks["drums_breakbeat"], duck_depth=0.56, release_ms=105.0, lowpass_hz=150.0
    )
    sc_strings = compute_sidechain_envelope(
        tracks["drums_breakbeat"], duck_depth=0.34, release_ms=120.0, lowpass_hz=150.0
    )
    sc_arp = compute_sidechain_envelope(
        tracks["drums_breakbeat"], duck_depth=0.24, release_ms=95.0, lowpass_hz=150.0
    )
    tracks["string_anthem"] *= sc_strings[:, np.newaxis]
    tracks["arp_pulse"] *= sc_arp[:, np.newaxis]

    # Route mono sub_bass + wide acid_reese_bass through bus_soft_clip(1.45, 0.50, drive=1.55)
    drive_env = morph_states(
        LockState("d0", {}, drive=1.48), LockState("d1", {}, drive=1.60), TOTAL_SAMPLES
    )["drive"]
    bass_bus = bus_soft_clip(
        tracks["sub_bass"],
        tracks["acid_reese_bass"],
        sub_gain=1.45,
        mid_gain=0.50,
        drive=drive_env,
    )
    bass_bus *= sc_bass[:, np.newaxis]

    # Build scaled stems for LockState scene morphing + full base mix
    scaled_stems: dict[str, np.ndarray] = {
        "drums_breakbeat": tracks["drums_breakbeat"] * np.float32(TRACK_MIX_GAINS["drums_breakbeat"]),
        "perc_fills": tracks["perc_fills"] * np.float32(TRACK_MIX_GAINS["perc_fills"]),
        "sub_bass": bass_bus * np.float32(0.70),
        "acid_reese_bass": bass_bus * np.float32(0.45),
        "string_anthem": tracks["string_anthem"] * np.float32(TRACK_MIX_GAINS["string_anthem"]),
        "lead_brass_hook": tracks["lead_brass_hook"] * np.float32(TRACK_MIX_GAINS["lead_brass_hook"]),
        "arp_pulse": tracks["arp_pulse"] * np.float32(TRACK_MIX_GAINS["arp_pulse"]),
    }
    base_mix = (
        scaled_stems["drums_breakbeat"]
        + scaled_stems["perc_fills"]
        + bass_bus * np.float32(1.15)
        + scaled_stems["string_anthem"]
        + scaled_stems["lead_brass_hook"]
        + scaled_stems["arp_pulse"]
    )
    morphed_mix = _apply_scene_morphs_and_perform_fx(base_mix, scaled_stems)
    master_audio, norm_scale = apply_master_bus(morphed_mix, target_dbfs=-0.8)

    master_path = target_dir / MASTER_OGG_PATH.name
    map_path = target_dir / ARRANGEMENT_MAP_PATH.name
    write_ogg(master_path, master_audio, sample_rate=SAMPLE_RATE)
    if not quiet:
        print(f"Wrote master OGG: {master_path}")

    if export_stems:
        stem_scale = np.float32(0.52 * norm_scale)
        for t_name in TRACK_NAMES:
            stem_path = target_dir / f"stem_{t_name}.ogg"
            stem_audio = tracks[t_name] * np.float32(TRACK_MIX_GAINS[t_name]) * stem_scale
            if float(np.max(np.abs(stem_audio))) > 0.98:
                stem_audio = soft_clip(stem_audio, drive=1.1) * np.float32(0.95)
            write_ogg(stem_path, stem_audio, sample_rate=SAMPLE_RATE)
            if not quiet:
                print(f"Wrote stem OGG:   {stem_path}")

        bass_stem_path = target_dir / "stem_bass.ogg"
        bass_stem = bass_bus * np.float32(1.15) * stem_scale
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
        description="Render the 128-bar (~4:00) Crimson Horizon Big Beat track."
    )
    parser.add_argument("--stems", action="store_true", help="Also export individual stem OGGs.")
    return parser.parse_args()


def main() -> None:
    """CLI entrypoint when running tracks/crimson_horizon/song.py directly."""
    args = _parse_args()
    render_track(output_dir=OUTPUT_DIR, export_stems=args.stems, quiet=False)


if __name__ == "__main__":
    main()
