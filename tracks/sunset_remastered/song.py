# SPDX-License-Identifier: CC-BY-SA-4.0
# Copyright 2026 Dustin Massop
"""Sunset Remastered: 160-bar (04:55) 130 BPM Drift / Brazilian Phonk renderer."""
# pylint: disable=too-many-lines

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
    highpass_sweep,
    lowpass_sweep,
    make_stereo_buffer,
    parallel_drum_glue,
    resonant_lowpass,
    soft_clip,
    stereo_reverb_swell,
    transient_shaper,
)
from tracks.sunset_remastered.config import (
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
from tracks.sunset_remastered.patterns import (
    counter_breakdown_lush,
    counter_drop_interplay,
    counter_switchup_accent,
    cowbell_lead_loop,
    kick_snare_agro_drop,
    kick_snare_groove,
    kick_snare_intro,
    make_tamborzao_turnaround_1beat,
    make_timestretch_fill_1bar,
    make_timestretch_fill_2bar,
    mid_bass_groovy_loop,
    perc_hats_drift_drop,
    perc_hats_groove,
    perc_hats_intro,
    render_reese_mid_bass_span,
    sub_bass_loop,
)


@dataclass(frozen=True)
class SectionSpec:
    """Named structural section spanning 1-based inclusive bars [start_bar, end_bar]."""

    name: str
    start_bar: int
    end_bar: int
    drive_range: tuple[float, float]
    knob_focus: str
    scene_morph: str
    description: str


@dataclass(frozen=True)
class TrackBlock:
    """Declarative clip placement and gain/filter automation over 1-based inclusive bars."""

    start_bar: int
    end_bar: int
    clip: str
    gain_start: float = 1.0
    gain_end: float = 1.0
    lp_sweep: Optional[tuple[float, float]] = None


# 160-bar (04:55 exact at 130 BPM) structural arc matching sunset's macro layout
SECTIONS: tuple[SectionSpec, ...] = (
    SectionSpec(
        "Sunset Radio Intro",
        1,
        16,
        (1.30, 1.36),
        "Radio LPF 520->16500 Hz",
        "Radio Flavor -> Open",
        "Radio speaker-flavor cowbell + choked hats morphing open via LockState & resonant LPF",
    ),
    SectionSpec(
        "Groove Lock",
        17,
        32,
        (1.36, 1.44),
        "Atabaque Lock + HPF Fill",
        "Groove -> 0.75x/32nd Fill",
        "Mono sub, groovy mid-bass & atabaque lock, capped by Bars 31-32 HPF & stretched fill",
    ),
    SectionSpec(
        "Drift Drop 1",
        33,
        64,
        (1.46, 1.54),
        "Agro Kit + Reese Cutouts",
        "Drift Drop + Bar 64 Repeat",
        "Agro kit, bus_soft_clip Reese micro-cutouts, PatternMutator & Bar 64 beat repeat",
    ),
    SectionSpec(
        "Golden Hour Breakdown",
        65,
        80,
        (1.30, 1.38),
        "Reverb Swell + Tape Arp",
        "Swell -> Bar 80 Tape Stop",
        "LockState reverb swell, warm pad + strings + tape-wobble arp & Bar 80 tape stop",
    ),
    SectionSpec(
        "Brazilian Switch-Up",
        81,
        112,
        (1.42, 1.52),
        "Tamborzao + HPF Riser",
        "Atabaque Switch -> Build",
        "Syncopated atabaque + Euclidean E(5,16)/E(7,16) woodblocks, cutouts & Bars 111-112 HPF",
    ),
    SectionSpec(
        "Sunset Overdrive Climax",
        113,
        144,
        (1.54, 1.60),
        "Max 1.60x Drive + Oct Lift",
        "Overdrive Peak (1.60x)",
        "Peak 1.60x dual-band drive, agro kit, full counter portamento/glitch & octave-lifted bed",
    ),
    SectionSpec(
        "Afterglow Outro",
        145,
        160,
        (1.44, 1.30),
        "Dotted Delay + Reverb Fade",
        "Progressive Mute-Out",
        "Progressive LockState mute-out with dotted-eighth delay tails & stereo reverb fade",
    ),
)

# Declarative LockState snapshots powering section transitions
LOCK_STATES: dict[str, LockState] = {
    "radio_intro": LockState(
        name="Radio Intro",
        track_gains={
            "kick_snare": 0.64,
            "perc_hats": 0.58,
            "sub_bass": 0.0,
            "mid_bass": 0.0,
            "cowbell_lead": 0.88,
            "counter_atmo": 0.0,
        },
        lpf_hz=1250.0,
        hpf_hz=160.0,
        reverb_wet=0.18,
        drive=1.08,
        speaker_mode="radio",
    ),
    "sunset_open": LockState(
        name="Sunset Open",
        track_gains={
            "kick_snare": 0.96,
            "perc_hats": 0.92,
            "sub_bass": 0.0,
            "mid_bass": 0.0,
            "cowbell_lead": 1.00,
            "counter_atmo": 0.0,
        },
        lpf_hz=16500.0,
        hpf_hz=30.0,
        reverb_wet=0.06,
        drive=1.12,
        speaker_mode=None,
    ),
    "breakdown_entry": LockState(
        name="Breakdown Entry",
        track_gains={
            "kick_snare": 0.0,
            "perc_hats": 0.45,
            "sub_bass": 0.0,
            "mid_bass": 0.0,
            "cowbell_lead": 0.78,
            "counter_atmo": 1.02,
        },
        lpf_hz=7200.0,
        hpf_hz=75.0,
        reverb_wet=0.28,
        drive=1.02,
    ),
    "breakdown_bloom": LockState(
        name="Breakdown Bloom",
        track_gains={
            "kick_snare": 0.0,
            "perc_hats": 0.86,
            "sub_bass": 0.0,
            "mid_bass": 0.0,
            "cowbell_lead": 0.92,
            "counter_atmo": 1.12,
        },
        lpf_hz=14200.0,
        hpf_hz=45.0,
        reverb_wet=0.52,
        drive=1.06,
    ),
    "outro_glow": LockState(
        name="Outro Glow",
        track_gains={
            "kick_snare": 0.94,
            "perc_hats": 0.90,
            "sub_bass": 0.86,
            "mid_bass": 0.72,
            "cowbell_lead": 0.94,
            "counter_atmo": 0.88,
        },
        lpf_hz=13500.0,
        hpf_hz=30.0,
        reverb_wet=0.16,
        drive=1.04,
    ),
    "outro_fade": LockState(
        name="Outro Fade",
        track_gains={
            "kick_snare": 0.0,
            "perc_hats": 0.18,
            "sub_bass": 0.0,
            "mid_bass": 0.0,
            "cowbell_lead": 0.36,
            "counter_atmo": 0.56,
        },
        lpf_hz=1150.0,
        hpf_hz=65.0,
        reverb_wet=0.56,
        drive=1.00,
    ),
}

# Declarative 160-bar arrangement grid across all 6 live-looper layers
ARRANGEMENT_GRID: dict[str, tuple[TrackBlock, ...]] = {
    "kick_snare": (
        TrackBlock(1, 16, "ks_intro", gain_start=0.58, gain_end=0.92),
        TrackBlock(17, 32, "ks_groove", gain_start=0.94, gain_end=1.02),
        # Drift Drop 1: high-drive agro kick & snare
        TrackBlock(33, 64, "ks_agro_drop", gain_start=1.02, gain_end=1.06),
        # Golden Hour Breakdown (65-80): muted cleanly
        # Brazilian Switch-Up: baile/pancadao -> agro hybrid push
        TrackBlock(81, 96, "ks_groove", gain_start=0.96, gain_end=1.02),
        TrackBlock(97, 112, "ks_agro_drop", gain_start=1.00, gain_end=1.06),
        # Sunset Overdrive Climax: peak agro kit
        TrackBlock(113, 144, "ks_agro_climax", gain_start=1.06, gain_end=1.10),
        # Afterglow Outro: drops out after Bar 152
        TrackBlock(145, 152, "ks_groove", gain_start=0.92, gain_end=0.45),
    ),
    "perc_hats": (
        TrackBlock(
            5, 16, "ph_intro", gain_start=0.42, gain_end=0.88, lp_sweep=(1100.0, 13500.0)
        ),
        TrackBlock(17, 32, "ph_groove", gain_start=0.90, gain_end=1.02),
        TrackBlock(33, 64, "ph_drift_drop", gain_start=0.98, gain_end=1.04),
        # Golden Hour Breakdown: filtered hat shimmer rising in Bars 73-80
        TrackBlock(
            73, 80, "ph_intro", gain_start=0.30, gain_end=0.84, lp_sweep=(950.0, 9800.0)
        ),
        # Brazilian Switch-Up: full atabaque + Euclidean E(5,16)/E(7,16) spotlight
        TrackBlock(81, 104, "ph_switchup_spotlight", gain_start=0.96, gain_end=1.08),
        TrackBlock(105, 112, "ph_drift_drop", gain_start=1.02, gain_end=1.10),
        # Sunset Overdrive Climax: full drift rolls + interlocking Euclidean woodblocks
        TrackBlock(113, 144, "ph_drift_climax", gain_start=1.04, gain_end=1.10),
        # Afterglow Outro: progressively thins out through Bar 156
        TrackBlock(145, 152, "ph_groove", gain_start=0.90, gain_end=0.68),
        TrackBlock(
            153, 156, "ph_intro", gain_start=0.66, gain_end=0.18, lp_sweep=(8800.0, 1400.0)
        ),
    ),
    "sub_bass": (
        # Intro (1-16): muted
        TrackBlock(17, 32, "sub_groove", gain_start=0.90, gain_end=1.02),
        TrackBlock(33, 64, "sub_drop", gain_start=1.02, gain_end=1.06),
        # Breakdown (65-80): muted
        TrackBlock(81, 112, "sub_switch", gain_start=0.98, gain_end=1.06),
        TrackBlock(113, 144, "sub_drop", gain_start=1.06, gain_end=1.12),
        # Outro: drops out after Bar 148
        TrackBlock(145, 148, "sub_groove", gain_start=0.92, gain_end=0.52),
    ),
    "mid_bass": (
        # Intro (1-16): muted
        TrackBlock(17, 32, "mid_groovy", gain_start=0.84, gain_end=1.00),
        # Drop 1: agro Reese + groovy mid-bass with 165-240 ms pre-impact micro-cutouts
        TrackBlock(33, 64, "mid_reese_drop1", gain_start=1.02, gain_end=1.06),
        # Breakdown (65-80): muted
        TrackBlock(81, 112, "mid_groovy", gain_start=0.94, gain_end=1.04),
        # Climax: peak agro Reese + groovy mid-bass with 165-240 ms micro-cutouts
        TrackBlock(113, 144, "mid_reese_climax", gain_start=1.06, gain_end=1.12),
        # Outro: rolls off smoothly after Bar 148
        TrackBlock(
            145, 148, "mid_groovy", gain_start=0.88, gain_end=0.35, lp_sweep=(540.0, 240.0)
        ),
    ),
    "cowbell_lead": (
        # Sunset Radio Intro: filtered cowbell hook opening smoothly
        TrackBlock(
            1, 16, "cb_main", gain_start=0.58, gain_end=0.96, lp_sweep=(520.0, 4800.0)
        ),
        # Groove Lock: teased cowbell lift Bars 25-32
        TrackBlock(
            25, 32, "cb_main", gain_start=0.38, gain_end=0.92, lp_sweep=(720.0, 5200.0)
        ),
        # Drift Drop 1: spacious PatternMutator cowbell hook
        TrackBlock(33, 64, "cb_drop_mut", gain_start=1.00, gain_end=1.04),
        # Golden Hour Breakdown: spacious echoed cowbell over lush bed
        TrackBlock(
            65, 80, "cb_main", gain_start=0.72, gain_end=0.90, lp_sweep=(1200.0, 4600.0)
        ),
        # Brazilian Switch-Up: octave-lifted cowbell hook
        TrackBlock(81, 112, "cb_high_mut", gain_start=0.96, gain_end=1.04),
        # Sunset Overdrive Climax: high -> main full-presence alternation
        TrackBlock(113, 128, "cb_high_mut", gain_start=1.04, gain_end=1.08),
        TrackBlock(129, 144, "cb_drop_mut", gain_start=1.06, gain_end=1.04),
        # Afterglow Outro: carries through Bar 160 with closing LPF sweep & delay tail
        TrackBlock(145, 152, "cb_main", gain_start=0.90, gain_end=0.72),
        TrackBlock(
            153, 160, "cb_main", gain_start=0.70, gain_end=0.06, lp_sweep=(4800.0, 360.0)
        ),
    ),
    "counter_atmo": (
        # Drift Drop 1: HarmonyTrack-locked portamento + glitch chirps + +12 st formant stabs
        TrackBlock(41, 64, "ca_drop1", gain_start=0.68, gain_end=0.96),
        # Golden Hour Breakdown: warm minor pad + analog strings + tape-wobble arp spotlight
        TrackBlock(
            65, 80, "ca_breakdown", gain_start=0.92, gain_end=1.08, lp_sweep=(1050.0, 5200.0)
        ),
        # Brazilian Switch-Up: formant peaks, glitch answers & subtle arp lift
        TrackBlock(89, 112, "ca_switchup", gain_start=0.62, gain_end=0.92),
        # Sunset Overdrive Climax: full counter interplay + octave-lifted harmonic bed
        TrackBlock(113, 144, "ca_climax", gain_start=0.96, gain_end=1.08),
        # Afterglow Outro: warm pad & tape-wobble arp lingering to the end
        TrackBlock(
            145, 160, "ca_breakdown", gain_start=0.82, gain_end=0.05, lp_sweep=(3800.0, 420.0)
        ),
    ),
}

# Pre-master mix balance per layer
TRACK_MIX_GAINS: dict[str, float] = {
    "kick_snare": 1.04,
    "perc_hats": 0.84,
    "sub_bass": 1.00,
    "mid_bass": 1.00,
    "cowbell_lead": 0.86,
    "counter_atmo": 0.72,
}

# Structural cutouts (kick & bass muted; solo time-stretched fill or breakdown strip)
CUTOUT_EVENTS: tuple[dict[str, object], ...] = (
    {"start_bar": 31, "end_bar": 32, "kind": "0.75x->32nd pre-drop fill cutout"},
    {"start_bar": 65, "end_bar": 80, "kind": "Golden Hour Breakdown drum/bass strip"},
    {"start_bar": 96, "end_bar": 96, "kind": "1-bar Brazilian atabaque cutout"},
    {"start_bar": 111, "end_bar": 112, "kind": "2-bar pre-Climax HPF cutout build"},
)

# 1-beat & structural turnaround events
TURNAROUND_EVENTS: tuple[dict[str, object], ...] = (
    {"bar": 24, "kind": "tamborzao_fill"},
    {"bar": 32, "kind": "0.75x->32nd snare/tom fill"},
    {"bar": 48, "kind": "tamborzao_fill"},
    {"bar": 64, "kind": "effect_beat_repeat turnaround"},
    {"bar": 80, "kind": "effect_tape_stop vinyl brake"},
    {"bar": 88, "kind": "tamborzao_fill"},
    {"bar": 96, "kind": "1-bar atabaque timestretch fill"},
    {"bar": 104, "kind": "tamborzao_fill"},
    {"bar": 112, "kind": "HPF build + 32nd surge"},
    {"bar": 128, "kind": "tamborzao_fill"},
    {"bar": 136, "kind": "tamborzao_fill"},
)

# Knob-twisting automations & Perform FX telemetry for player.py FX/Events strip
KNOB_AUTOMATIONS: tuple[dict[str, object], ...] = (
    {
        "name": "Sunset Radio Intro LockState & Resonant LPF Open",
        "effect": "effect_speaker_flavor + apply_state_morph + resonant_lowpass",
        "target": "cowbell_lead, perc_hats, kick_snare",
        "start_bar": 1,
        "end_bar": 16,
        "range": "radio -> open, LPF 520 Hz -> 16500 Hz",
    },
    {
        "name": "Groove Lock Pre-Drop HPF & 0.75x->32nd Fill",
        "effect": "highpass_sweep",
        "target": "cowbell_lead, perc_hats",
        "start_bar": 31,
        "end_bar": 32,
        "range": "HPF 90 Hz -> 1150 Hz + time-stretched snare/tom burst",
    },
    {
        "name": "Drift Drop 1 Bar 64 Beat-Repeat Turnaround",
        "effect": "effect_beat_repeat",
        "target": "master_bus",
        "start_bar": 64,
        "end_bar": 64,
        "range": "1/8-beat x 8 repeats w/ rising filter sweep",
    },
    {
        "name": "Golden Hour Breakdown Reverb Swell & Bar 80 Tape Stop",
        "effect": "apply_state_morph + stereo_reverb_swell + effect_tape_stop",
        "target": "counter_atmo, cowbell_lead",
        "start_bar": 65,
        "end_bar": 80,
        "range": "reverb wet 0.28 -> 0.52, tape-wobble arp, 2-beat vinyl brake",
    },
    {
        "name": "Brazilian Switch-Up Pre-Climax HPF Build",
        "effect": "highpass_sweep",
        "target": "cowbell_lead, counter_atmo, perc_hats",
        "start_bar": 111,
        "end_bar": 112,
        "range": "HPF 85 Hz -> 1450 Hz into 1.60x Climax",
    },
    {
        "name": "Dual-Band Bass Bus Soft-Clip Drive Curve",
        "effect": "bus_soft_clip",
        "target": "sub_bass + mid_bass",
        "start_bar": 17,
        "end_bar": 148,
        "range": "sub_gain=1.48, mid_gain=0.50, drive 1.30 -> 1.60",
    },
    {
        "name": "Afterglow Outro Mute-Out, Dotted Delay & Reverb Fade",
        "effect": "apply_state_morph + effect_dotted_delay + stereo_reverb_swell",
        "target": "master_bus",
        "start_bar": 145,
        "end_bar": 160,
        "range": "LPF 13500 -> 1150 Hz, reverb wet 0.16 -> 0.56",
    },
)


def section_for_bar(bar_number: int) -> SectionSpec:
    """Return the SectionSpec containing a 1-based bar number."""
    for sec in SECTIONS:
        if sec.start_bar <= bar_number <= sec.end_bar:
            return sec
    return SECTIONS[-1]


def build_bass_drive_curve() -> np.ndarray:
    """Build smooth per-sample bus_soft_clip drive curve strictly in [1.30, 1.60]."""
    curve = np.full(TOTAL_SAMPLES, 1.40, dtype=np.float32)
    for sec in SECTIONS:
        s0 = bar_to_sample(sec.start_bar - 1)
        s1 = min(TOTAL_SAMPLES, bar_to_sample(sec.end_bar))
        d0, d1 = sec.drive_range
        if s1 > s0:
            curve[s0:s1] = np.linspace(d0, d1, s1 - s0, dtype=np.float32)
    return np.clip(curve, 1.30, 1.60).astype(np.float32)


def _tile_clip(clip: np.ndarray, target_samples: int) -> np.ndarray:
    """Tile a loop clip to exact integer target_samples without phase drift."""
    c_len = clip.shape[0]
    if c_len <= 0 or target_samples <= 0:
        return make_stereo_buffer(target_samples)
    reps = (target_samples + c_len - 1) // c_len
    return np.tile(clip, (reps, 1))[:target_samples].astype(np.float32, copy=True)


def _render_block(block: TrackBlock, clip_lib: dict[str, np.ndarray]) -> np.ndarray:
    """Render a TrackBlock with linear gain ramp, optional LP sweep & anti-click fades."""
    num_bars = block.end_bar - block.start_bar + 1
    n = num_bars * SAMPLES_PER_BAR
    seg = _tile_clip(clip_lib[block.clip], n)

    if block.lp_sweep is not None:
        seg = lowpass_sweep(
            seg, block.lp_sweep[0], block.lp_sweep[1], order=4, sample_rate=SAMPLE_RATE
        )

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


def _mute_window(buf: np.ndarray, s0: int, s1: int, fade_n: int) -> None:
    """Zero out buf[s0:s1] with click-free edge ramps."""
    n = buf.shape[0]
    s0_c = max(0, min(n, s0))
    s1_c = max(s0_c, min(n, s1))
    if s1_c <= s0_c:
        return
    fo0 = max(0, s0_c - fade_n)
    if s0_c > fo0:
        buf[fo0:s0_c] *= np.linspace(1.0, 0.0, s0_c - fo0, dtype=np.float32)[:, np.newaxis]
    buf[s0_c:s1_c] = 0.0
    fi1 = min(n, s1_c + fade_n)
    if fi1 > s1_c:
        buf[s1_c:fi1] *= np.linspace(0.0, 1.0, fi1 - s1_c, dtype=np.float32)[:, np.newaxis]


def _apply_hpf_build(buf: np.ndarray, s0: int, s1: int, low_hz: float, peak_hz: float) -> None:
    """Apply a rising exponential high-pass build sweep over [s0, s1]."""
    seg_len = s1 - s0
    if seg_len <= 0:
        return
    u = np.linspace(0.0, 1.0, seg_len, dtype=np.float64) ** 1.5
    curve = low_hz * ((peak_hz / low_hz) ** u)
    proc = highpass_sweep(buf[s0:s1], curve, order=3, sample_rate=SAMPLE_RATE)
    _crossfade_replace(buf, s0, s1, proc, xf_ms=24.0)


def _build_clip_library() -> tuple[dict[str, np.ndarray], list[tuple[int, int]]]:
    """Synthesize and cache all reusable clips plus drop/climax Reese spans & micro-cutouts."""
    reese_drop1, cuts_drop1 = render_reese_mid_bass_span(33, 64, climax=False)
    reese_climax, cuts_climax = render_reese_mid_bass_span(113, 144, climax=True)

    builders: dict[str, Callable[[], np.ndarray]] = {
        "ks_intro": lambda: kick_snare_intro(bars=4, seed=6101),
        "ks_groove": lambda: kick_snare_groove(bars=4, seed=6111),
        "ks_agro_drop": lambda: kick_snare_agro_drop(bars=8, climax=False, seed=6121),
        "ks_agro_climax": lambda: kick_snare_agro_drop(bars=8, climax=True, seed=6141),
        "ph_intro": lambda: perc_hats_intro(bars=4, seed=6201),
        "ph_groove": lambda: perc_hats_groove(bars=4, spotlight=False, seed=6211),
        "ph_switchup_spotlight": lambda: perc_hats_groove(bars=4, spotlight=True, seed=6231),
        "ph_drift_drop": lambda: perc_hats_drift_drop(bars=8, climax=False, seed=6221),
        "ph_drift_climax": lambda: perc_hats_drift_drop(bars=8, climax=True, seed=6241),
        "sub_groove": lambda: sub_bass_loop(bars=4, mode="groove"),
        "sub_drop": lambda: sub_bass_loop(bars=4, mode="drop"),
        "sub_switch": lambda: sub_bass_loop(bars=4, mode="switch"),
        "mid_groovy": lambda: mid_bass_groovy_loop(bars=4, cutoff_hz=520.0),
        "mid_reese_drop1": lambda: reese_drop1,
        "mid_reese_climax": lambda: reese_climax,
        "cb_main": lambda: cowbell_lead_loop(bars=8, variant="main", mutate=False, seed=6501),
        "cb_drop_mut": lambda: cowbell_lead_loop(
            bars=8, variant="main", mutate=True, start_bar_global=33, seed=6521
        ),
        "cb_high_mut": lambda: cowbell_lead_loop(
            bars=8, variant="high", mutate=True, start_bar_global=81, seed=6541
        ),
        "ca_drop1": lambda: counter_drop_interplay(bars=8, start_bar_global=41, climax=False),
        "ca_breakdown": lambda: counter_breakdown_lush(bars=8, start_bar_global=65),
        "ca_switchup": lambda: counter_switchup_accent(bars=8, start_bar_global=89),
        "ca_climax": lambda: counter_drop_interplay(bars=8, start_bar_global=113, climax=True),
    }
    return {name: fn() for name, fn in builders.items()}, (cuts_drop1 + cuts_climax)


def _apply_cutouts_fills_and_builds(  # pylint: disable=too-many-locals
    tracks: dict[str, np.ndarray],
    micro_cutouts: list[tuple[int, int]],
) -> None:
    """Apply pre-impact bass micro-cutouts, structural cutouts, 0.75x->32nd fills & HPF builds."""
    ks = tracks["kick_snare"]
    ph = tracks["perc_hats"]
    sub = tracks["sub_bass"]
    mid = tracks["mid_bass"]
    cb = tracks["cowbell_lead"]
    ca = tracks["counter_atmo"]

    # 1) Mirror the 165-240 ms Reese pre-impact micro-cutouts onto sub_bass for clean breath
    micro_fade = max(2, int(0.004 * SAMPLE_RATE))
    for c0, c1 in micro_cutouts:
        _mute_window(sub, c0, c1, micro_fade)

    # 2) 1-beat tamborzao turnaround fills on 8-bar landmarks
    fill_1b = make_tamborzao_turnaround_1beat(seed=6271)
    for bar_num in (24, 48, 88, 104, 128, 136):
        b0 = bar_to_sample(bar_num - 1) + SAMPLES_PER_BEAT * 3
        b1 = min(TOTAL_SAMPLES, bar_to_sample(bar_num))
        span = max(0, b1 - b0)
        if span > 0:
            ks[b0:b1] *= np.float32(0.35)
            ph[b0:b1] *= np.float32(0.45)
            copy_n = min(span, fill_1b.shape[0])
            ph[b0 : b0 + copy_n] += fill_1b[:copy_n] * np.float32(0.92)

    # 3) Structural 1-bar & 2-bar kick/bass cutouts + time-stretched 0.75x->16th/32nd fills
    fill_1bar = make_timestretch_fill_1bar(seed=6261)
    fill_2bar = make_timestretch_fill_2bar(seed=6251)
    fade_n = max(4, int(0.005 * SAMPLE_RATE))

    for sb, eb, fill_src in (
        (31, 32, fill_2bar),
        (96, 96, fill_1bar),
        (111, 112, fill_2bar),
    ):
        s0 = bar_to_sample(sb - 1)
        s1 = min(TOTAL_SAMPLES, bar_to_sample(eb))
        span = s1 - s0
        if span <= 0:
            continue
        for buf in (ks, sub, mid, ph):
            _mute_window(buf, s0, s1, fade_n)
        copy_n = min(span, fill_src.shape[0])
        ph[s0 : s0 + copy_n] += fill_src[:copy_n] * np.float32(1.04)

    # 4) Pre-drop HPF sweeps at Bars 31-32 (into Drift Drop 1) & Bars 111-112 (into Climax)
    s31, s32 = bar_to_sample(30), bar_to_sample(32)
    _apply_hpf_build(cb, s31, s32, low_hz=90.0, peak_hz=1150.0)
    _apply_hpf_build(ph, s31, s32, low_hz=95.0, peak_hz=820.0)

    s111, s112 = bar_to_sample(110), bar_to_sample(112)
    _apply_hpf_build(cb, s111, s112, low_hz=85.0, peak_hz=1450.0)
    _apply_hpf_build(ca, s111, s112, low_hz=90.0, peak_hz=1380.0)
    _apply_hpf_build(ph, s111, s112, low_hz=95.0, peak_hz=960.0)


def _apply_scene_morphs_and_perform_fx(  # pylint: disable=too-many-locals
    base_mix: np.ndarray,
    scaled_stems: dict[str, np.ndarray],
) -> np.ndarray:
    """Apply LockState scene morphs, resonant intro bloom, Bar 64 beat repeat & Bar 80 tape stop."""
    out = base_mix.copy()

    # 1) Bars 1-16 (Sunset Radio Intro): LockState radio->open + resonant LPF warmth
    s0, s16 = bar_to_sample(0), bar_to_sample(16)
    intro_morph = apply_state_morph(
        scaled_stems,
        LOCK_STATES["radio_intro"],
        LOCK_STATES["sunset_open"],
        s0,
        s16,
        curve="cosine",
        sample_rate=SAMPLE_RATE,
    )
    intro_res = resonant_lowpass(
        intro_morph, cutoff_hz=3200.0, resonance=0.38, sample_rate=SAMPLE_RATE
    )
    intro_blend = (intro_morph * np.float32(0.82) + intro_res * np.float32(0.18)).astype(np.float32)
    _crossfade_replace(out, s0, s16, intro_blend, xf_ms=32.0)

    # 2) Bar 64 (Drift Drop 1 turnaround): crisp 1/8-beat effect_beat_repeat with rising filter
    b64_0, b64_1 = bar_to_sample(63), bar_to_sample(64)
    out[b64_0:b64_1] = effect_beat_repeat(
        out[b64_0:b64_1],
        repeat_samples=SAMPLES_PER_BEAT // 2,
        num_repeats=8,
        filter_rise=True,
        sample_rate=SAMPLE_RATE,
    )

    # 3) Bars 65-80 (Golden Hour Breakdown): LockState reverb swell + Bar 80 effect_tape_stop
    s65, s80 = bar_to_sample(64), bar_to_sample(80)
    bd_morph = apply_state_morph(
        scaled_stems,
        LOCK_STATES["breakdown_entry"],
        LOCK_STATES["breakdown_bloom"],
        s65,
        s80,
        curve="cosine",
        sample_rate=SAMPLE_RATE,
    )
    bd_stopped = effect_tape_stop(
        bd_morph, stop_beats=2.0, bpm=BPM, curve=2.2, sample_rate=SAMPLE_RATE
    )
    _crossfade_replace(out, s65, s80, bd_stopped, xf_ms=35.0)

    # 4) Bars 145-160 (Afterglow Outro): LockState mute-out + dotted delay + stereo reverb fade
    s145, s160 = bar_to_sample(144), TOTAL_SAMPLES
    outro_morph = apply_state_morph(
        scaled_stems,
        LOCK_STATES["outro_glow"],
        LOCK_STATES["outro_fade"],
        s145,
        s160,
        curve="cosine",
        sample_rate=SAMPLE_RATE,
    )
    outro_dly = effect_dotted_delay(
        outro_morph, bpm=BPM, mix=0.28, feedback=0.44, cutoff_hz=2600.0, sample_rate=SAMPLE_RATE
    )
    wet_tail = np.linspace(0.18, 0.54, outro_dly.shape[0], dtype=np.float32)
    outro_rev = stereo_reverb_swell(
        outro_dly, wet_curve=wet_tail, feedback=0.82, damp=0.44, sample_rate=SAMPLE_RATE
    )
    fade_n = min(outro_rev.shape[0] // 2, int(2.2 * SAMPLE_RATE))
    if fade_n > 1:
        outro_rev[-fade_n:] *= np.linspace(1.0, 0.0, fade_n, dtype=np.float32)[:, np.newaxis]
    _crossfade_replace(out, s145, s160, outro_rev, xf_ms=42.0)

    return out


def apply_master_bus(  # pylint: disable=too-many-locals
    mix: np.ndarray, target_dbfs: float = -0.7
) -> tuple[np.ndarray, float]:
    """Apply RMS bus glue, gentle soft-clip ceiling & exact normalization to -0.7 dBFS."""
    headroom = mix * np.float32(0.54)
    block = 1024
    num_blocks = max(1, headroom.shape[0] // block)
    trimmed = headroom[: num_blocks * block].reshape(num_blocks, block, 2)
    rms = np.sqrt(np.mean(trimmed * trimmed, axis=(1, 2)) + 1e-9)
    threshold = 0.28
    ratio = 2.2
    comp_gain = np.where(
        rms > threshold, (threshold + (rms - threshold) / ratio) / rms, 1.0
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


def build_arrangement_map() -> dict:  # pylint: disable=too-many-locals
    """Build declarative 160-bar map with full Studio Deck telemetry for player.py."""
    sections_meta = [
        {
            "name": sec.name,
            "start_bar": sec.start_bar,
            "end_bar": sec.end_bar,
            "start_sec": round(bar_to_seconds(sec.start_bar - 1), 4),
            "end_sec": round(bar_to_seconds(sec.end_bar), 4),
            "start_time": format_timestamp(bar_to_seconds(sec.start_bar - 1)),
            "end_time": format_timestamp(bar_to_seconds(sec.end_bar)),
            "drive_range": list(sec.drive_range),
            "knob_focus": sec.knob_focus,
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
                lp_hz: Optional[float] = None
                if blk.lp_sweep is not None:
                    f0, f1 = blk.lp_sweep
                    lp_hz = round(f0 * ((f1 / f0) ** ((idx + 0.5) / float(span))), 1)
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
        "duration_formatted": format_timestamp(TOTAL_DURATION_SECONDS),
        "root_note": ROOT_NOTE,
        "scale": SCALE,
        "tracks": list(TRACK_NAMES),
        "lock_states": list(LOCK_STATES.keys()),
        "knob_automations": list(KNOB_AUTOMATIONS),
        "cutouts": list(CUTOUT_EVENTS),
        "turnarounds": list(TURNAROUND_EVENTS),
        "sections": sections_meta,
        "bars": bars_meta,
    }


def print_summary_table(arrangement_map: dict) -> None:
    """Print a concise Bar-to-Timestamp summary table to stdout."""
    print()
    print("=" * 114)
    print(
        f"  SUNSET REMASTERED RENDER COMPLETE  |  {BPM} BPM  |  F Natural Minor  |  "
        f"{TOTAL_BARS} Bars ({arrangement_map['duration_formatted']} / "
        f"{arrangement_map['duration_seconds']:.2f}s)"
    )
    print("=" * 114)
    print(
        f"  {'Bars':<10} {'Time':<13} {'Section':<25} "
        f"{'Drive':<12} {'Scene Morph':<28} {'Layers'}"
    )
    print("-" * 114)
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
            f"{sec['name']:<25} {drive_lbl:<12} {sec['scene_morph']:<28} {', '.join(active)}"
        )
    print("=" * 114)
    print()


def _export_stems(
    output_dir: Path,
    tracks: dict[str, np.ndarray],
    bass_bus: np.ndarray,
    norm_scale: float,
    quiet: bool,
) -> None:
    """Export all 6 individual layer stems plus combined bus_soft_clip stem_bass.ogg."""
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
    bass_stem = bass_bus * np.float32(1.16) * stem_scale
    if float(np.max(np.abs(bass_stem))) > 0.98:
        bass_stem = soft_clip(bass_stem, drive=1.1) * np.float32(0.95)
    write_ogg(bass_stem_path, bass_stem, sample_rate=SAMPLE_RATE)
    if not quiet:
        print(f"Wrote stem OGG:   {bass_stem_path}")


def render_track(  # pylint: disable=too-many-locals
    output_dir: Path | None = None,
    export_stems: bool = False,
    quiet: bool = False,
) -> dict:
    """Render the full 160-bar Sunset Remastered track, optional stems & arrangement map."""
    target_dir = output_dir if output_dir is not None else OUTPUT_DIR
    target_dir.mkdir(parents=True, exist_ok=True)

    if not quiet:
        print(
            f"Rendering {TRACK_TITLE} ({TOTAL_BARS} bars @ {BPM} BPM, "
            f"{TOTAL_DURATION_SECONDS:.2f}s)..."
        )
        print(
            "  Synthesizing groovebox drums, dual-band bass, spacious cowbell & counter layers..."
        )
    clip_lib, micro_cutouts = _build_clip_library()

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

    # Cutouts, time-stretched fills & pre-drop HPF builds
    _apply_cutouts_fills_and_builds(tracks, micro_cutouts)

    if not quiet:
        print(
            "  Applying transient_shaper, parallel_drum_glue, sidechain, bus_soft_clip & scenes..."
        )

    # Drum bus transient shaping & New York parallel glue on kick_snare + perc_hats
    tracks["kick_snare"] = parallel_drum_glue(
        transient_shaper(tracks["kick_snare"], attack_boost=0.34, sustain_cut=0.22),
        threshold_db=-18.0,
        ratio=4.5,
        wet=0.30,
        sample_rate=SAMPLE_RATE,
    )
    tracks["perc_hats"] = parallel_drum_glue(
        transient_shaper(tracks["perc_hats"], attack_boost=0.30, sustain_cut=0.26),
        threshold_db=-20.0,
        ratio=4.0,
        wet=0.26,
        sample_rate=SAMPLE_RATE,
    )

    # Dotted-eighth stereo delay on cowbell_lead & counter_atmo so negative space blooms cleanly
    tracks["cowbell_lead"] = effect_dotted_delay(
        tracks["cowbell_lead"], bpm=BPM, mix=0.20, feedback=0.34, cutoff_hz=3100.0
    )
    tracks["counter_atmo"] = effect_dotted_delay(
        tracks["counter_atmo"], bpm=BPM, mix=0.28, feedback=0.40, cutoff_hz=2800.0
    )

    # Multi-bus kick-triggered sidechain ducking (separate depths/releases per bus)
    sc_bass = compute_sidechain_envelope(
        tracks["kick_snare"], duck_depth=0.58, release_ms=95.0, lowpass_hz=135.0
    )
    sc_cowbell = compute_sidechain_envelope(
        tracks["kick_snare"], duck_depth=0.34, release_ms=115.0, lowpass_hz=135.0
    )
    sc_counter = compute_sidechain_envelope(
        tracks["kick_snare"], duck_depth=0.22, release_ms=145.0, lowpass_hz=135.0
    )
    tracks["cowbell_lead"] *= sc_cowbell[:, np.newaxis]
    tracks["counter_atmo"] *= sc_counter[:, np.newaxis]

    # Route sub_bass (<115 Hz) + mid_bass (120-550 Hz) directly into bus_soft_clip (1.30..1.60)
    drive_curve = build_bass_drive_curve()
    bass_bus = bus_soft_clip(
        tracks["sub_bass"],
        tracks["mid_bass"],
        sub_gain=1.48,
        mid_gain=0.50,
        drive=drive_curve,
    )
    bass_bus *= sc_bass[:, np.newaxis]

    scaled_stems: dict[str, np.ndarray] = {
        "kick_snare": tracks["kick_snare"] * np.float32(TRACK_MIX_GAINS["kick_snare"]),
        "perc_hats": tracks["perc_hats"] * np.float32(TRACK_MIX_GAINS["perc_hats"]),
        "sub_bass": bass_bus * np.float32(0.72),
        "mid_bass": bass_bus * np.float32(0.44),
        "cowbell_lead": tracks["cowbell_lead"] * np.float32(TRACK_MIX_GAINS["cowbell_lead"]),
        "counter_atmo": tracks["counter_atmo"] * np.float32(TRACK_MIX_GAINS["counter_atmo"]),
    }
    base_mix = (
        scaled_stems["kick_snare"]
        + scaled_stems["perc_hats"]
        + bass_bus * np.float32(1.16)
        + scaled_stems["cowbell_lead"]
        + scaled_stems["counter_atmo"]
    )
    morphed_mix = _apply_scene_morphs_and_perform_fx(base_mix, scaled_stems)
    master_audio, norm_scale = apply_master_bus(morphed_mix, target_dbfs=-0.7)

    master_path = target_dir / MASTER_OGG_PATH.name
    map_path = target_dir / ARRANGEMENT_MAP_PATH.name
    write_ogg(master_path, master_audio, sample_rate=SAMPLE_RATE)
    if not quiet:
        print(f"Wrote master OGG: {master_path}")

    if export_stems:
        _export_stems(target_dir, tracks, bass_bus, norm_scale, quiet)

    arrangement_map = build_arrangement_map()
    with map_path.open("w", encoding="utf-8") as fh:
        json.dump(arrangement_map, fh, indent=2)
    if not quiet:
        print(f"Wrote timeline:   {map_path}")
        print_summary_table(arrangement_map)

    return arrangement_map


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Render the 160-bar Sunset Remastered Drift / Brazilian Phonk track."
    )
    parser.add_argument("--stems", action="store_true", help="Also export individual stem OGGs.")
    return parser.parse_args()


def main() -> None:
    """CLI entrypoint when running tracks/sunset_remastered/song.py directly."""
    args = _parse_args()
    render_track(output_dir=OUTPUT_DIR, export_stems=args.stems, quiet=False)


if __name__ == "__main__":
    main()

__all__ = [
    "ARRANGEMENT_GRID",
    "CUTOUT_EVENTS",
    "KNOB_AUTOMATIONS",
    "LOCK_STATES",
    "SECTIONS",
    "SectionSpec",
    "TRACK_MIX_GAINS",
    "TURNAROUND_EVENTS",
    "TrackBlock",
    "apply_master_bus",
    "build_arrangement_map",
    "build_bass_drive_curve",
    "print_summary_table",
    "render_track",
    "section_for_bar",
]
