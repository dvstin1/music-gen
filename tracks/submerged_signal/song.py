# SPDX-License-Identifier: CC-BY-SA-4.0
# Copyright 2026 Dustin Massop
"""Submerged Signal: 174-bar (04:00) 174 BPM Liquid-Tech Drum & Bass renderer."""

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
)
from synth import (
    bus_soft_clip,
    compute_sidechain_envelope,
    effect_dotted_delay,
    lowpass_sweep,
    make_stereo_buffer,
    soft_clip,
)
from tracks.submerged_signal.config import (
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
from tracks.submerged_signal.patterns import (
    atmo_pads_loop,
    drums_dnb_twostep_loop,
    drums_intro_hats_loop,
    drums_tension_roll_8bars,
    dub_stabs_fakeout_2bars,
    dub_stabs_loop,
    liquid_arp_loop,
    neuro_bass_loop,
    perc_breaks_loop,
    sub_bass_fakeout_swell_2bars,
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


# 174-bar (04:00 exact at 174 BPM) 6-section Liquid-Tech Drum & Bass journey
SECTIONS: tuple[SectionSpec, ...] = (
    SectionSpec(
        "Deep Current (Atmospheric Intro)",
        1,
        24,
        "Speaker Flavor -> Open",
        "Lush Dm9/Bbmaj7 pads, echoing dub stabs & filtered choked hats morphing open via LockState",
    ),
    SectionSpec(
        "Tension Roll & Fakeout",
        25,
        32,
        "Ratchets + 2-Bar Fakeout",
        "Rising StepEvent snare/hat ratchets into a classic 2-bar DnB fakeout (dub stabs + sub swell)",
    ),
    SectionSpec(
        "Drop 1 (Two-Step Rolling Drive)",
        33,
        80,
        "Two-Step + Bar 64 Repeat",
        "Full 174 BPM breakbeat, deep sub + neuro bass & liquid arp with Bar 64 effect_beat_repeat",
    ),
    SectionSpec(
        "Submerged Breakdown",
        81,
        112,
        "Strip -> Bar 112 Tape Stop",
        "LockState strips drums/bass into lush Dm9/Bbmaj7 pads, glassy arp, half-time perc & tape stop",
    ),
    SectionSpec(
        "Drop 2 (Neuro Switchup)",
        113,
        158,
        "Mutated Neuro + Polyrhythm",
        "Full-intensity switchup: PatternMutator neuro riffs, extra Euclidean perc & soaring pads",
    ),
    SectionSpec(
        "Tide Out (Drum-and-Space Outro)",
        159,
        174,
        "Progressive Mute-Out",
        "LockState mute-out leaving crisp two-step drums, sub pulse & echoing dub stabs",
    ),
)


# Declarative LockState snapshots powering section transitions
LOCK_STATES: dict[str, LockState] = {
    "deep_submerged": LockState(
        name="Deep Submerged",
        track_gains={
            "drums_dnb": 0.62,
            "perc_breaks": 0.35,
            "sub_bass": 0.0,
            "neuro_bass": 0.0,
            "atmo_pads": 0.92,
            "dub_stabs": 0.85,
            "liquid_arp": 0.0,
        },
        lpf_hz=1150.0,
        hpf_hz=120.0,
        reverb_wet=0.32,
        drive=1.04,
        speaker_mode="radio",
    ),
    "surface_ready": LockState(
        name="Surface Ready",
        track_gains={
            "drums_dnb": 0.96,
            "perc_breaks": 0.82,
            "sub_bass": 0.0,
            "neuro_bass": 0.0,
            "atmo_pads": 0.96,
            "dub_stabs": 0.98,
            "liquid_arp": 0.55,
        },
        lpf_hz=16500.0,
        hpf_hz=32.0,
        reverb_wet=0.10,
        drive=1.10,
        speaker_mode=None,
    ),
    "breakdown_entry": LockState(
        name="Breakdown Entry",
        track_gains={
            "drums_dnb": 0.0,
            "perc_breaks": 0.85,
            "sub_bass": 0.0,
            "neuro_bass": 0.0,
            "atmo_pads": 1.00,
            "dub_stabs": 0.96,
            "liquid_arp": 0.94,
        },
        lpf_hz=8200.0,
        hpf_hz=80.0,
        reverb_wet=0.34,
        drive=1.02,
    ),
    "breakdown_deep": LockState(
        name="Breakdown Deep",
        track_gains={
            "drums_dnb": 0.0,
            "perc_breaks": 1.02,
            "sub_bass": 0.0,
            "neuro_bass": 0.0,
            "atmo_pads": 1.08,
            "dub_stabs": 1.04,
            "liquid_arp": 1.06,
        },
        lpf_hz=13800.0,
        hpf_hz=45.0,
        reverb_wet=0.46,
        drive=1.06,
    ),
    "outro_tide": LockState(
        name="Outro Tide",
        track_gains={
            "drums_dnb": 1.00,
            "perc_breaks": 0.60,
            "sub_bass": 0.96,
            "neuro_bass": 0.25,
            "atmo_pads": 0.48,
            "dub_stabs": 0.98,
            "liquid_arp": 0.20,
        },
        lpf_hz=14500.0,
        hpf_hz=28.0,
        reverb_wet=0.14,
        drive=1.04,
    ),
    "outro_space": LockState(
        name="Outro Space",
        track_gains={
            "drums_dnb": 0.62,
            "perc_breaks": 0.0,
            "sub_bass": 0.56,
            "neuro_bass": 0.0,
            "atmo_pads": 0.0,
            "dub_stabs": 0.72,
            "liquid_arp": 0.0,
        },
        lpf_hz=2800.0,
        hpf_hz=35.0,
        reverb_wet=0.42,
        drive=1.00,
    ),
}


# Declarative 174-bar arrangement grid across all 7 Liquid-Tech DnB layers
ARRANGEMENT_GRID: dict[str, tuple[TrackBlock, ...]] = {
    "drums_dnb": (
        # Bars 1-24: Filtered rolling choked hats + ghost ticks
        TrackBlock(1, 24, "drums_intro_hats", gain_start=0.58, gain_end=0.96),
        # Bars 25-32: Tension roll ratchets (25-30) -> 2-bar fakeout cutout (31-32)
        TrackBlock(25, 32, "drums_tension_roll", gain_start=0.92, gain_end=1.02),
        # Bars 33-80: Drop 1 full 174 BPM two-step breakbeat
        TrackBlock(33, 80, "drums_twostep", gain_start=1.02, gain_end=1.06),
        # Bars 81-112: Stripped completely in Submerged Breakdown
        # Bars 113-158: Drop 2 high-intensity neuro chopped breakbeat
        TrackBlock(113, 158, "drums_neuro", gain_start=1.06, gain_end=1.10),
        # Bars 159-174: Crisp two-step drum-and-space outro
        TrackBlock(159, 174, "drums_twostep", gain_start=0.98, gain_end=0.46),
    ),
    "perc_breaks": (
        TrackBlock(9, 24, "perc_drop1", gain_start=0.40, gain_end=0.82),
        TrackBlock(25, 30, "perc_drop1", gain_start=0.82, gain_end=0.92),
        # Bars 31-32 silent during 2-bar fakeout cutout
        TrackBlock(33, 80, "perc_drop1", gain_start=0.88, gain_end=0.96),
        # Bars 81-112: Spacious half-time Euclidean percussion
        TrackBlock(81, 112, "perc_breakdown", gain_start=0.72, gain_end=0.96),
        # Bars 113-158: Extra dense Euclidean polyrhythm layer E(5,16)+E(7,16)+E(3,8)
        TrackBlock(113, 158, "perc_drop2", gain_start=0.98, gain_end=1.06),
        TrackBlock(159, 166, "perc_drop1", gain_start=0.68, gain_end=0.14),
    ),
    "sub_bass": (
        # Bars 31-32: Classic DnB 2-bar fakeout sub swell launching into Drop 1
        TrackBlock(31, 32, "sub_fakeout_swell", gain_start=0.92, gain_end=1.06),
        TrackBlock(33, 80, "sub_rolling", gain_start=1.00, gain_end=1.04),
        # Bars 81-112: Stripped cleanly in Submerged Breakdown
        TrackBlock(113, 158, "sub_rolling", gain_start=1.04, gain_end=1.08),
        # Bars 159-174: Deep sub pulse riding out with two-step drums & dub stabs
        TrackBlock(159, 174, "sub_outro", gain_start=0.96, gain_end=0.42),
    ),
    "neuro_bass": (
        # Bars 33-80: Drop 1 smooth moving-notch Reese mid-bass
        TrackBlock(33, 80, "neuro_drop1", gain_start=0.94, gain_end=1.02),
        # Bars 81-112: Stripped in Submerged Breakdown
        # Bars 113-158: Drop 2 PatternMutator neuro switchup!
        TrackBlock(113, 158, "neuro_drop2", gain_start=1.02, gain_end=1.08),
        TrackBlock(159, 162, "neuro_drop1", gain_start=0.55, gain_end=0.08),
    ),
    "atmo_pads": (
        TrackBlock(1, 24, "pads_intro", gain_start=0.78, gain_end=0.96),
        TrackBlock(25, 30, "pads_intro", gain_start=0.94, gain_end=0.72),
        # Bars 31-32 open air for isolated dub stabs + sub swell fakeout
        TrackBlock(49, 80, "pads_intro", gain_start=0.58, gain_end=0.78),
        # Bars 81-112: Lush Dm9 -> Bbmaj7 -> Gm9 -> Am7 breakdown showcase
        TrackBlock(81, 112, "pads_lush", gain_start=0.96, gain_end=1.08),
        # Bars 113-158: Soaring atmospheric pads riding over Drop 2
        TrackBlock(113, 158, "pads_lush", gain_start=0.84, gain_end=0.96),
        TrackBlock(159, 166, "pads_intro", gain_start=0.62, gain_end=0.06),
    ),
    "dub_stabs": (
        TrackBlock(5, 24, "dub_intro", gain_start=0.65, gain_end=0.94),
        TrackBlock(25, 30, "dub_intro", gain_start=0.92, gain_end=0.98),
        # Bars 31-32: Isolated echoing dub stabs in 2-bar DnB fakeout!
        TrackBlock(31, 32, "dub_fakeout", gain_start=1.04, gain_end=1.08),
        TrackBlock(33, 80, "dub_drop1", gain_start=0.84, gain_end=0.90),
        TrackBlock(81, 112, "dub_breakdown", gain_start=0.88, gain_end=0.98),
        TrackBlock(113, 158, "dub_drop2", gain_start=0.88, gain_end=0.94),
        # Bars 159-174: Echoing dub stabs carrying the Tide Out outro
        TrackBlock(159, 174, "dub_outro", gain_start=0.96, gain_end=0.58),
    ),
    "liquid_arp": (
        TrackBlock(17, 24, "arp_drop1", gain_start=0.30, gain_end=0.62),
        # Drop 1 second half: glassy counter-melody weaves through the two-step drive
        TrackBlock(49, 80, "arp_drop1", gain_start=0.82, gain_end=0.94),
        # Submerged Breakdown: crystalline airy arp spotlight
        TrackBlock(81, 112, "arp_breakdown", gain_start=0.94, gain_end=1.06),
        # Drop 2: soaring liquid arp weaving over mutated neuro bass
        TrackBlock(121, 158, "arp_drop2", gain_start=0.86, gain_end=0.96),
        TrackBlock(159, 164, "arp_drop1", gain_start=0.54, gain_end=0.06),
    ),
}

TRACK_MIX_GAINS: dict[str, float] = {
    "drums_dnb": 1.06,
    "perc_breaks": 0.78,
    "sub_bass": 1.00,
    "neuro_bass": 1.00,
    "atmo_pads": 0.76,
    "dub_stabs": 0.88,
    "liquid_arp": 0.72,
}

PERFORM_FX_EVENTS: tuple[dict[str, object], ...] = (
    {
        "name": "Deep Current Speaker Flavor -> Open LockState Morph",
        "effect": "effect_speaker_flavor + apply_state_morph",
        "start_bar": 1,
        "end_bar": 24,
        "details": "Radio speaker flavor & 1150 Hz LPF morphing open to full spectrum",
    },
    {
        "name": "Tension Roll Ratchets & 2-Bar DnB Fakeout Cutout",
        "effect": "StepEvent ratchets + isolated dub_stabs/sub_bass swell",
        "start_bar": 25,
        "end_bar": 32,
        "details": "Snare/hat ratchet build (25-30) -> 2-bar fakeout cutout (31-32)",
    },
    {
        "name": "Drop 1 Bar 64 Beat-Repeat Turnaround",
        "effect": "effect_beat_repeat",
        "start_bar": 64,
        "end_bar": 64,
        "details": "1/8-beat slice x 8 repeats with rising resonant filter sweep",
    },
    {
        "name": "Submerged Breakdown LockState Morph & Bar 112 Tape Stop",
        "effect": "apply_state_morph + effect_tape_stop",
        "start_bar": 81,
        "end_bar": 112,
        "details": "Lush Dm9/Bbmaj7 pads + glassy arp ending Bar 112 with 2-beat tape stop",
    },
    {
        "name": "Tide Out Drum-and-Space Progressive Mute-Out",
        "effect": "apply_state_morph",
        "start_bar": 159,
        "end_bar": 174,
        "details": "LockState fades pads/neuro/arp leaving crisp two-step, sub & dub echoes",
    },
)

CUTOUT_EVENTS: tuple[dict[str, object], ...] = (
    {
        "kind": "2-bar DnB fakeout cutout",
        "start_bar": 31,
        "end_bar": 32,
    },
    {
        "kind": "Submerged Breakdown drum/bass strip",
        "start_bar": 81,
        "end_bar": 112,
    },
)

TURNAROUND_EVENTS: tuple[dict[str, object], ...] = (
    {"bar": 32, "kind": "fakeout snare pickup"},
    {"bar": 64, "kind": "effect_beat_repeat turnaround"},
    {"bar": 112, "kind": "effect_tape_stop drop"},
    {"bar": 144, "kind": "PatternMutator neuro switchup"},
)


def _build_clip_library() -> dict[str, np.ndarray]:
    """Synthesize and cache all reusable Liquid-Tech DnB clips once per render."""
    builders: dict[str, Callable[[], np.ndarray]] = {
        "drums_intro_hats": lambda: drums_intro_hats_loop(bars=4, seed=8110),
        "drums_tension_roll": lambda: drums_tension_roll_8bars(seed=8160),
        "drums_twostep": lambda: drums_dnb_twostep_loop(bars=8, neuro=False, seed=8120),
        "drums_neuro": lambda: drums_dnb_twostep_loop(bars=8, neuro=True, seed=8135),
        "perc_drop1": lambda: perc_breaks_loop(bars=8, mode="drop1", seed=8410),
        "perc_breakdown": lambda: perc_breaks_loop(bars=8, mode="breakdown", seed=8420),
        "perc_drop2": lambda: perc_breaks_loop(bars=8, mode="drop2", seed=8430),
        "sub_rolling": lambda: sub_bass_loop(bars=8, style="rolling"),
        "sub_outro": lambda: sub_bass_loop(bars=8, style="outro"),
        "sub_fakeout_swell": sub_bass_fakeout_swell_2bars,
        "neuro_drop1": lambda: neuro_bass_loop(bars=8, mutated=False, start_bar_global=33, seed=8510),
        "neuro_drop2": lambda: neuro_bass_loop(bars=8, mutated=True, start_bar_global=113, seed=8530),
        "pads_intro": lambda: atmo_pads_loop(bars=8, lush=False, seed=8610),
        "pads_lush": lambda: atmo_pads_loop(bars=8, lush=True, seed=8625),
        "dub_intro": lambda: dub_stabs_loop(bars=8, start_bar_global=5),
        "dub_fakeout": dub_stabs_fakeout_2bars,
        "dub_drop1": lambda: dub_stabs_loop(bars=8, start_bar_global=33),
        "dub_breakdown": lambda: dub_stabs_loop(bars=8, start_bar_global=81),
        "dub_drop2": lambda: dub_stabs_loop(bars=8, start_bar_global=113),
        "dub_outro": lambda: dub_stabs_loop(bars=8, start_bar_global=159),
        "arp_drop1": lambda: liquid_arp_loop(bars=8, start_bar_global=49, airy=False, seed=8710),
        "arp_breakdown": lambda: liquid_arp_loop(bars=8, start_bar_global=81, airy=True, seed=8725),
        "arp_drop2": lambda: liquid_arp_loop(bars=8, start_bar_global=121, airy=False, seed=8740),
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
) -> np.ndarray:
    """Apply LockState scene morphs, Bar 64 beat repeat & Bar 112 tape stop."""
    out = base_mix.copy()

    # 1) Deep Current Intro (Bars 1-24): Radio speaker flavor morphing open via LockState
    s0, s24 = bar_to_sample(0), bar_to_sample(24)
    intro_morph = apply_state_morph(
        scaled_stems,
        LOCK_STATES["deep_submerged"],
        LOCK_STATES["surface_ready"],
        s0,
        s24,
        curve="cosine",
    )
    _crossfade_replace(out, s0, s24, intro_morph, xf_ms=30.0)

    # 2) Drop 1 Bar 64 turnaround: crisp 1/8-beat effect_beat_repeat with rising filter
    b64_0, b64_1 = bar_to_sample(63), bar_to_sample(64)
    out[b64_0:b64_1] = effect_beat_repeat(
        out[b64_0:b64_1],
        repeat_samples=SAMPLES_PER_BEAT // 2,
        num_repeats=8,
        filter_rise=True,
        sample_rate=SAMPLE_RATE,
    )

    # 3) Submerged Breakdown (Bars 81-112): LockState lush pad/arp morph + Bar 112 tape stop!
    s81, s112 = bar_to_sample(80), bar_to_sample(112)
    bd_morph = apply_state_morph(
        scaled_stems,
        LOCK_STATES["breakdown_entry"],
        LOCK_STATES["breakdown_deep"],
        s81,
        s112,
        curve="cosine",
    )
    bd_stopped = effect_tape_stop(
        bd_morph, stop_beats=2.0, bpm=BPM, curve=2.3, sample_rate=SAMPLE_RATE
    )
    _crossfade_replace(out, s81, s112, bd_stopped, xf_ms=35.0)

    # 4) Tide Out Outro (Bars 159-174): Progressive LockState mute-out to drum-and-space
    s159, s174 = bar_to_sample(158), TOTAL_SAMPLES
    outro_morph = apply_state_morph(
        scaled_stems,
        LOCK_STATES["outro_tide"],
        LOCK_STATES["outro_space"],
        s159,
        s174,
        curve="cosine",
    )
    tail_n = min(outro_morph.shape[0] // 2, int(1.4 * SAMPLE_RATE))
    if tail_n > 1:
        outro_morph[-tail_n:] *= np.linspace(1.0, 0.0, tail_n, dtype=np.float32)[:, np.newaxis]
    _crossfade_replace(out, s159, s174, outro_morph, xf_ms=40.0)

    return out


def apply_master_bus(mix: np.ndarray, target_dbfs: float = -1.0) -> tuple[np.ndarray, float]:
    """Apply clean Liquid-Tech DnB master bus glue, soft-clip ceiling & normalization."""
    headroom = mix * np.float32(0.54)
    block = 1024
    num_blocks = max(1, headroom.shape[0] // block)
    trimmed = headroom[: num_blocks * block].reshape(num_blocks, block, 2)
    rms = np.sqrt(np.mean(trimmed * trimmed, axis=(1, 2)) + 1e-9)
    threshold = 0.27
    ratio = 2.2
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
        "cutouts": list(CUTOUT_EVENTS),
        "turnarounds": list(TURNAROUND_EVENTS),
        "sections": sections_meta,
        "bars": bars_meta,
    }


def print_summary_table(arrangement_map: dict) -> None:
    """Print a concise Bar-to-Timestamp summary table to stdout."""
    print()
    print("=" * 116)
    print(
        f"  SUBMERGED SIGNAL RENDER COMPLETE  |  {BPM} BPM  |  D Minor / Dorian  |  "
        f"{TOTAL_BARS} Bars ({arrangement_map['duration_formatted']} / "
        f"{arrangement_map['duration_seconds']:.2f}s)"
    )
    print("=" * 116)
    print(f"  {'Bars':<10} {'Time':<13} {'Section':<32} {'Scene / Perform FX':<26} {'Active Tracks'}")
    print("-" * 116)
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
            f"{sec['name']:<32} {sec['scene_morph']:<26} {', '.join(active)}"
        )
    print("=" * 116)
    print()


def render_track(  # pylint: disable=too-many-locals
    output_dir: Path | None = None,
    export_stems: bool = False,
    quiet: bool = False,
) -> dict:
    """Render the full 174-bar (04:00) Submerged Signal Liquid-Tech DnB track + map."""
    target_dir = output_dir if output_dir is not None else OUTPUT_DIR
    target_dir.mkdir(parents=True, exist_ok=True)

    if not quiet:
        print(f"Rendering {TRACK_TITLE} ({TOTAL_BARS} bars @ {BPM} BPM, 04:00)...")
        print("  Synthesizing 174 BPM two-step breaks, Euclidean perc, neuro bass, dub stabs & liquid arp...")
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

    # Hypnotic dotted-eighth dub delay on dub_stabs & shimmering delay on liquid_arp
    if not quiet:
        print("  Applying dotted dub delay, rapid kick/snare sidechain, bus_soft_clip & LockStates...")
    tracks["dub_stabs"] = effect_dotted_delay(
        tracks["dub_stabs"], bpm=BPM, mix=0.44, feedback=0.52, cutoff_hz=1950.0
    )
    tracks["liquid_arp"] = effect_dotted_delay(
        tracks["liquid_arp"], bpm=BPM, mix=0.26, feedback=0.38, cutoff_hz=3800.0
    )

    # Rapid 174 BPM kick/snare sidechain ducking on sub_bass, bass_bus & atmo_pads
    sc_sub = compute_sidechain_envelope(
        tracks["drums_dnb"], duck_depth=0.52, release_ms=72.0, lowpass_hz=260.0
    )
    sc_pads = compute_sidechain_envelope(
        tracks["drums_dnb"], duck_depth=0.28, release_ms=90.0, lowpass_hz=260.0
    )
    tracks["atmo_pads"] *= sc_pads[:, np.newaxis]

    # Route mono sub_bass + moving-notch neuro_bass through bus_soft_clip(1.42, 0.48, drive=1.48)
    bass_bus = bus_soft_clip(
        tracks["sub_bass"],
        tracks["neuro_bass"],
        sub_gain=1.42,
        mid_gain=0.48,
        drive=1.48,
    )
    bass_bus *= sc_sub[:, np.newaxis]

    scaled_stems: dict[str, np.ndarray] = {
        "drums_dnb": tracks["drums_dnb"] * np.float32(TRACK_MIX_GAINS["drums_dnb"]),
        "perc_breaks": tracks["perc_breaks"] * np.float32(TRACK_MIX_GAINS["perc_breaks"]),
        "sub_bass": bass_bus * np.float32(0.72),
        "neuro_bass": bass_bus * np.float32(0.42),
        "atmo_pads": tracks["atmo_pads"] * np.float32(TRACK_MIX_GAINS["atmo_pads"]),
        "dub_stabs": tracks["dub_stabs"] * np.float32(TRACK_MIX_GAINS["dub_stabs"]),
        "liquid_arp": tracks["liquid_arp"] * np.float32(TRACK_MIX_GAINS["liquid_arp"]),
    }
    base_mix = (
        scaled_stems["drums_dnb"]
        + scaled_stems["perc_breaks"]
        + bass_bus * np.float32(1.14)
        + scaled_stems["atmo_pads"]
        + scaled_stems["dub_stabs"]
        + scaled_stems["liquid_arp"]
    )
    morphed_mix = _apply_scene_morphs_and_perform_fx(base_mix, scaled_stems)
    master_audio, norm_scale = apply_master_bus(morphed_mix, target_dbfs=-1.0)

    master_path = target_dir / MASTER_OGG_PATH.name
    map_path = target_dir / ARRANGEMENT_MAP_PATH.name
    write_ogg(master_path, master_audio, sample_rate=SAMPLE_RATE)
    if not quiet:
        print(f"Wrote master OGG: {master_path}")

    if export_stems:
        stem_scale = np.float32(0.54 * norm_scale)
        for t_name in TRACK_NAMES:
            stem_path = target_dir / f"stem_{t_name}.ogg"
            stem_audio = tracks[t_name] * np.float32(TRACK_MIX_GAINS[t_name]) * stem_scale
            if float(np.max(np.abs(stem_audio))) > 0.98:
                stem_audio = soft_clip(stem_audio, drive=1.1) * np.float32(0.95)
            write_ogg(stem_path, stem_audio, sample_rate=SAMPLE_RATE)
            if not quiet:
                print(f"Wrote stem OGG:   {stem_path}")

        bass_stem_path = target_dir / "stem_bass.ogg"
        bass_stem = bass_bus * np.float32(1.14) * stem_scale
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
        description="Render the 174-bar (04:00) Submerged Signal Liquid-Tech DnB track."
    )
    parser.add_argument("--stems", action="store_true", help="Also export individual stem OGGs.")
    return parser.parse_args()


def main() -> None:
    """CLI entrypoint when running tracks/submerged_signal/song.py directly."""
    args = _parse_args()
    render_track(output_dir=OUTPUT_DIR, export_stems=args.stems, quiet=False)


if __name__ == "__main__":
    main()
