# SPDX-License-Identifier: CC-BY-SA-4.0
# Copyright 2026 Dustin Massop
"""Hearthvale Village (Act I): 55-bar (02:02) 108 BPM G Major/Mixolydian RPG town renderer."""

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
from tracks.hearthvale_village.config import (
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
from tracks.hearthvale_village.patterns import (
    chime_bells_loop,
    flute_lead_loop,
    lute_harp_loop,
    strings_horn_loop,
    town_perc_loop,
    village_bass_loop,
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


# 55-bar (02:02 / 122.22s at 108 BPM) 5-section loopable RPG village arc
SECTIONS: tuple[SectionSpec, ...] = (
    SectionSpec(
        "Morning Hearth",
        1,
        8,
        "Dawn Warmth -> Open Village",
        "LockState LPF 4800 -> 15800 Hz + Iconic 8-Bar Flute Motif",
        (1.06, 1.10),
        "Sunlit morning awakening: rolling lute/harp, cozy bass & flute introducing Hearthvale",
    ),
    SectionSpec(
        "Market Stroll",
        9,
        24,
        "Lively Town Groove",
        "Euclidean(5,8) Shaker + Round-Robin Lute & Glockenspiel Accents",
        (1.10, 1.14),
        "Cheerful village stroll with frame-drum pulse, playful flute ornaments & sunlit chimes",
    ),
    SectionSpec(
        "Festival Square",
        25,
        40,
        "Chorus Swell -> Peak Joy",
        "LockState Strings/Horn Bloom + Mixolydian Flute & Stereo Width",
        (1.14, 1.18),
        "B-section town-square chorus: lush RPG strings & French horn counter-melody swelling",
    ),
    SectionSpec(
        "Riverbank Breeze",
        41,
        48,
        "Pastoral Breath",
        "LockState LPF 11200 Hz + Reverb 0.28 + Stripped Hand Perc",
        (1.08, 1.10),
        "Tender pastoral breeze by the stream: gentle lute shimmer, warm strings & singing flute",
    ),
    SectionSpec(
        "Sunset Return",
        49,
        55,
        "Golden Cadence -> Loop",
        "LockState LPF 14200 -> 5800 Hz + Warm G-Major Chime Resolve",
        (1.10, 1.04),
        "Golden-hour return to the hearth, tapering smoothly into a warm G-major loopable cadence",
    ),
)

# Declarative LockState snapshots for smooth retro-modern section dynamics
LOCK_STATES: dict[str, LockState] = {
    "morning_dawn": LockState(
        name="Morning Dawn",
        track_gains={
            "flute_lead": 0.92,
            "lute_harp": 0.86,
            "village_bass": 0.84,
            "strings_horn": 0.0,
            "town_perc": 0.0,
            "chime_bells": 0.78,
        },
        lpf_hz=4800.0,
        hpf_hz=28.0,
        reverb_wet=0.26,
        drive=1.02,
    ),
    "morning_open": LockState(
        name="Morning Open",
        track_gains={
            "flute_lead": 1.00,
            "lute_harp": 0.98,
            "village_bass": 0.98,
            "strings_horn": 0.28,
            "town_perc": 0.56,
            "chime_bells": 0.92,
        },
        lpf_hz=15800.0,
        hpf_hz=25.0,
        reverb_wet=0.14,
        drive=1.05,
    ),
    "festival_lift": LockState(
        name="Festival Lift",
        track_gains={
            "flute_lead": 1.04,
            "lute_harp": 1.02,
            "village_bass": 1.02,
            "strings_horn": 0.94,
            "town_perc": 1.02,
            "chime_bells": 0.96,
        },
        lpf_hz=15200.0,
        hpf_hz=25.0,
        reverb_wet=0.18,
        drive=1.07,
    ),
    "festival_peak": LockState(
        name="Festival Peak",
        track_gains={
            "flute_lead": 1.08,
            "lute_harp": 1.04,
            "village_bass": 1.05,
            "strings_horn": 1.10,
            "town_perc": 1.06,
            "chime_bells": 1.08,
        },
        lpf_hz=16800.0,
        hpf_hz=25.0,
        reverb_wet=0.22,
        drive=1.09,
    ),
    "riverbank_entry": LockState(
        name="Riverbank Entry",
        track_gains={
            "flute_lead": 0.96,
            "lute_harp": 0.92,
            "village_bass": 0.92,
            "strings_horn": 0.82,
            "town_perc": 0.64,
            "chime_bells": 0.88,
        },
        lpf_hz=11200.0,
        hpf_hz=28.0,
        reverb_wet=0.26,
        drive=1.03,
    ),
    "riverbank_glow": LockState(
        name="Riverbank Glow",
        track_gains={
            "flute_lead": 1.00,
            "lute_harp": 0.96,
            "village_bass": 0.94,
            "strings_horn": 0.90,
            "town_perc": 0.56,
            "chime_bells": 0.94,
        },
        lpf_hz=13800.0,
        hpf_hz=26.0,
        reverb_wet=0.30,
        drive=1.04,
    ),
    "sunset_home": LockState(
        name="Sunset Home",
        track_gains={
            "flute_lead": 0.98,
            "lute_harp": 0.94,
            "village_bass": 0.94,
            "strings_horn": 0.78,
            "town_perc": 0.68,
            "chime_bells": 0.94,
        },
        lpf_hz=14200.0,
        hpf_hz=26.0,
        reverb_wet=0.20,
        drive=1.04,
    ),
    "sunset_cadence": LockState(
        name="Sunset Cadence",
        track_gains={
            "flute_lead": 0.84,
            "lute_harp": 0.80,
            "village_bass": 0.82,
            "strings_horn": 0.52,
            "town_perc": 0.0,
            "chime_bells": 0.98,
        },
        lpf_hz=5800.0,
        hpf_hz=30.0,
        reverb_wet=0.34,
        drive=1.01,
    ),
}

# Declarative 55-bar arrangement grid across all 6 village layers
ARRANGEMENT_GRID: dict[str, tuple[TrackBlock, ...]] = {
    "flute_lead": (
        # Bars 1-8: Iconic 8-bar Hearthvale theme introduced warmly
        TrackBlock(1, 8, "flute_core", gain_start=0.88, gain_end=0.98),
        # Bars 9-24: Market Stroll (Core 8-bar statement + playful Market variation)
        TrackBlock(9, 16, "flute_core", gain_start=0.96, gain_end=1.00),
        TrackBlock(17, 24, "flute_market", gain_start=0.98, gain_end=1.04),
        # Bars 25-40: Festival Square B-section chorus + soaring reprise
        TrackBlock(25, 32, "flute_festival", gain_start=1.02, gain_end=1.08),
        TrackBlock(33, 40, "flute_market", gain_start=1.02, gain_end=1.04),
        # Bars 41-48: Riverbank Breeze tender restatement
        TrackBlock(41, 48, "flute_core", gain_start=0.92, gain_end=0.96),
        # Bars 49-55: Sunset Return nostalgic cadence resolving to G5 on Bar 55
        TrackBlock(49, 55, "flute_gentle", gain_start=0.96, gain_end=0.82),
    ),
    "lute_harp": (
        TrackBlock(1, 8, "lute_morning", gain_start=0.82, gain_end=0.96),
        TrackBlock(9, 24, "lute_rolling", gain_start=0.96, gain_end=1.02),
        TrackBlock(25, 40, "lute_festival", gain_start=1.02, gain_end=1.06),
        TrackBlock(41, 48, "lute_morning", gain_start=0.92, gain_end=0.94),
        TrackBlock(49, 55, "lute_rolling", gain_start=0.94, gain_end=0.68),
    ),
    "village_bass": (
        TrackBlock(1, 8, "bass_gentle", gain_start=0.78, gain_end=0.94),
        TrackBlock(9, 24, "bass_walk", gain_start=0.96, gain_end=1.02),
        TrackBlock(25, 40, "bass_festival", gain_start=1.02, gain_end=1.06),
        TrackBlock(41, 48, "bass_gentle", gain_start=0.90, gain_end=0.92),
        TrackBlock(49, 55, "bass_gentle", gain_start=0.94, gain_end=0.74),
    ),
    "strings_horn": (
        # Bars 1-16: Reserved so the B-section & second verse bloom feels rewarding
        TrackBlock(17, 24, "strings_warm", gain_start=0.45, gain_end=0.74),
        # Bars 25-40: Full RPG ensemble strings & French horn counter-melody!
        TrackBlock(25, 40, "strings_horn_full", gain_start=0.92, gain_end=1.08),
        # Bars 41-48: Tender riverbank string bed
        TrackBlock(41, 48, "strings_warm", gain_start=0.80, gain_end=0.88),
        # Bars 49-55: Warm golden-hour strings fading cleanly into the final G chord
        TrackBlock(49, 55, "strings_warm", gain_start=0.82, gain_end=0.52),
    ),
    "town_perc": (
        # Bars 5-8: Light shaker & frame-drum pickup into Market Stroll
        TrackBlock(5, 8, "perc_breeze", gain_start=0.32, gain_end=0.72),
        # Bars 9-24: Buoyant Market Stroll groove
        TrackBlock(9, 24, "perc_stroll", gain_start=0.90, gain_end=1.00),
        # Bars 25-40: Festival Square lively hand percussion
        TrackBlock(25, 40, "perc_festival", gain_start=1.00, gain_end=1.06),
        # Bars 41-48: Gentle riverbank breeze percussion
        TrackBlock(41, 48, "perc_breeze", gain_start=0.74, gain_end=0.62),
        # Bars 49-53: Gentle sunset pulse dropping out for final 2-bar hearth cadence
        TrackBlock(49, 53, "perc_breeze", gain_start=0.72, gain_end=0.18),
    ),
    "chime_bells": (
        TrackBlock(1, 8, "chimes_phrase", gain_start=0.74, gain_end=0.88),
        TrackBlock(9, 24, "chimes_phrase", gain_start=0.86, gain_end=0.94),
        TrackBlock(25, 40, "chimes_festival", gain_start=0.96, gain_end=1.06),
        TrackBlock(41, 48, "chimes_phrase", gain_start=0.88, gain_end=0.92),
        TrackBlock(49, 55, "chimes_phrase", gain_start=0.92, gain_end=0.96),
    ),
}

TRACK_MIX_GAINS: dict[str, float] = {
    "flute_lead": 1.04,
    "lute_harp": 0.88,
    "village_bass": 1.00,
    "strings_horn": 0.82,
    "town_perc": 0.78,
    "chime_bells": 0.76,
}

KNOB_AUTOMATIONS: tuple[dict[str, object], ...] = (
    {
        "name": "Morning Hearth Dawn LockState Bloom",
        "effect": "apply_state_morph",
        "target": "flute_lead, lute_harp, village_bass, chime_bells",
        "start_bar": 1,
        "end_bar": 8,
        "range": "LPF 4800 Hz -> 15800 Hz, reverb 0.26 -> 0.14",
    },
    {
        "name": "Market Stroll Humanized Swing & Euclidean Groove",
        "effect": "humanize_grid + euclidean_pattern(5, 8) + VelocityRoundRobinVoice",
        "target": "lute_harp, town_perc",
        "start_bar": 9,
        "end_bar": 24,
        "range": "swing 0.54-0.55, 4-layer round-robin timbre",
    },
    {
        "name": "Festival Square Strings & French Horn Chorus Swell",
        "effect": "apply_state_morph + stereo_width_sculpt",
        "target": "strings_horn, flute_lead, chime_bells",
        "start_bar": 25,
        "end_bar": 40,
        "range": "LPF 15200 -> 16800 Hz, mid width 1.14 / high width 1.32",
    },
    {
        "name": "Riverbank Breeze Pastoral Filter & Reverb",
        "effect": "apply_state_morph",
        "target": "master_bus",
        "start_bar": 41,
        "end_bar": 48,
        "range": "LPF 11200 -> 13800 Hz, reverb 0.26 -> 0.30",
    },
    {
        "name": "Sunset Return Golden Cadence & Vintage DAC Warmth",
        "effect": "apply_state_morph + effect_12bit_sampler",
        "target": "master_bus",
        "start_bar": 49,
        "end_bar": 55,
        "range": "LPF 14200 -> 5800 Hz, reverb 0.20 -> 0.34, 26 kHz DAC sheen",
    },
)

PERFORM_FX_EVENTS: tuple[dict[str, object], ...] = (
    {
        "name": "Morning Hearth Sunrise Open",
        "effect": "apply_state_morph",
        "start_bar": 1,
        "end_bar": 8,
        "details": "Warm dawn filter opening smoothly into full village daylight",
    },
    {
        "name": "Festival Square Ensemble Lift",
        "effect": "apply_state_morph + stereo_width_sculpt",
        "start_bar": 25,
        "end_bar": 40,
        "details": "Strings & French horn swell into sunlit B-section town-square chorus",
    },
    {
        "name": "Riverbank Breeze Breath",
        "effect": "apply_state_morph",
        "start_bar": 41,
        "end_bar": 48,
        "details": "Percussion pulls back while lute/harp and flute shimmer by the river",
    },
    {
        "name": "Sunset Return Loopable Cadence",
        "effect": "apply_state_morph",
        "start_bar": 49,
        "end_bar": 55,
        "details": "Warm golden-hour G-major resolution with sunlit glockenspiel tail",
    },
)

TURNAROUND_EVENTS: tuple[dict[str, object], ...] = (
    {"bar": 8, "kind": "Mixolydian F5->E5 flute pickup & frame-drum entry"},
    {"bar": 16, "kind": "glockenspiel dotted-eighth sparkle into Market A'"},
    {"bar": 24, "kind": "string & French horn lift into Festival Square"},
    {"bar": 40, "kind": "pastoral taper into Riverbank Breeze"},
    {"bar": 48, "kind": "warm reprise pickup into Sunset Return"},
    {"bar": 55, "kind": "final G-major village hearth bell cadence"},
)


def _build_clip_library() -> dict[str, np.ndarray]:
    """Synthesize and cache all reusable Hearthvale Village clips once per render."""
    return {
        "flute_core": flute_lead_loop(bars=8, mode="core", start_bar_global=1, seed=2101),
        "flute_market": flute_lead_loop(bars=8, mode="market", start_bar_global=17, seed=2117),
        "flute_festival": flute_lead_loop(bars=8, mode="festival", start_bar_global=25, seed=2125),
        "flute_gentle": flute_lead_loop(bars=8, mode="gentle", start_bar_global=49, seed=2149),
        "lute_morning": lute_harp_loop(bars=8, style="morning", start_bar_global=1, seed=2201),
        "lute_rolling": lute_harp_loop(bars=8, style="rolling", start_bar_global=9, seed=2209),
        "lute_festival": lute_harp_loop(bars=8, style="festival", start_bar_global=25, seed=2225),
        "bass_gentle": village_bass_loop(bars=8, style="gentle", start_bar_global=1),
        "bass_walk": village_bass_loop(bars=8, style="walk", start_bar_global=9),
        "bass_festival": village_bass_loop(bars=8, style="festival", start_bar_global=25),
        "strings_warm": strings_horn_loop(bars=8, include_horn=False, start_bar_global=17),
        "strings_horn_full": strings_horn_loop(bars=8, include_horn=True, start_bar_global=25),
        "perc_breeze": town_perc_loop(bars=8, intensity="breeze", seed=2401),
        "perc_stroll": town_perc_loop(bars=8, intensity="stroll", seed=2409),
        "perc_festival": town_perc_loop(bars=8, intensity="festival", seed=2425),
        "chimes_phrase": chime_bells_loop(bars=8, density="phrase_ends", start_bar_global=1),
        "chimes_festival": chime_bells_loop(bars=8, density="festival", start_bar_global=25),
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

    edge = min(n // 4, int(0.012 * SAMPLE_RATE))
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
    """Apply smooth LockState scene morphs across the 5-section RPG town arc."""
    out = base_mix.copy()

    # 1) Morning Hearth (Bars 1-8): Dawn warmth morphing open into village daylight
    s0, s8 = bar_to_sample(0), bar_to_sample(8)
    morning_morph = apply_state_morph(
        scaled_stems,
        LOCK_STATES["morning_dawn"],
        LOCK_STATES["morning_open"],
        s0,
        s8,
        curve="cosine",
    )
    _crossfade_replace(out, s0, s8, morning_morph, xf_ms=42.0)

    # 2) Festival Square (Bars 25-40): Swelling chorus warmth & brilliance
    s25, s40 = bar_to_sample(24), bar_to_sample(40)
    fest_morph = apply_state_morph(
        scaled_stems,
        LOCK_STATES["festival_lift"],
        LOCK_STATES["festival_peak"],
        s25,
        s40,
        curve="cosine",
    )
    _crossfade_replace(out, s25, s40, fest_morph, xf_ms=48.0)

    # 3) Riverbank Breeze (Bars 41-48): Gentle pastoral breeze & shimmer
    s41, s48 = bar_to_sample(40), bar_to_sample(48)
    river_morph = apply_state_morph(
        scaled_stems,
        LOCK_STATES["riverbank_entry"],
        LOCK_STATES["riverbank_glow"],
        s41,
        s48,
        curve="cosine",
    )
    _crossfade_replace(out, s41, s48, river_morph, xf_ms=48.0)

    # 4) Sunset Return (Bars 49-55): Warm golden-hour cadence resolving cleanly for looping
    s49, s55 = bar_to_sample(48), TOTAL_SAMPLES
    sunset_morph = apply_state_morph(
        scaled_stems,
        LOCK_STATES["sunset_home"],
        LOCK_STATES["sunset_cadence"],
        s49,
        s55,
        curve="cosine",
    )
    tail_n = min(sunset_morph.shape[0] // 2, int(1.4 * SAMPLE_RATE))
    if tail_n > 1:
        fade_out = (
            0.5 * (1.0 + np.cos(np.linspace(0.0, np.pi, tail_n, dtype=np.float32)))
        )[:, np.newaxis]
        sunset_morph[-tail_n:] *= fade_out
    _crossfade_replace(out, s49, s55, sunset_morph, xf_ms=48.0)

    return out


def apply_retro_modern_master(
    mix: np.ndarray,
    target_dbfs: float = -1.0,
) -> tuple[np.ndarray, float]:
    """Blend 75% classic ~26 kHz console DAC warmth with 25% modern studio stereo polish."""
    headroom = mix * np.float32(0.58)
    # Gentle vintage ~26 kHz anti-aliased DAC character (Nyquist ~13 kHz, 12-bit warmth)
    dac_pre = lowpass_filter(headroom, cutoff_hz=12400.0, order=3, sample_rate=SAMPLE_RATE)
    vintage_12bit = effect_12bit_sampler(dac_pre, bits=12, downsample=2, sample_rate=SAMPLE_RATE)
    # Blend subtle 12-bit DAC character underneath crisp studio detail (no harsh aliasing)
    blended = (
        headroom * np.float32(0.68) + vintage_12bit * np.float32(0.32)
    ).astype(np.float32)

    # Modern studio width: keep cozy bass strictly mono < 125 Hz, open mids/highs gently
    wide = stereo_width_sculpt(
        blended,
        sub_mono_hz=125.0,
        mid_width=1.14,
        high_width=1.32,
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
        "cutouts": [],
        "turnarounds": list(TURNAROUND_EVENTS),
        "sections": sections_meta,
        "bars": bars_meta,
    }


def print_summary_table(arrangement_map: dict) -> None:
    """Print a concise Bar-to-Timestamp summary table to stdout."""
    print()
    print("=" * 118)
    print(
        f"  HEARTHVALE VILLAGE (ACT I) RENDER COMPLETE  |  {BPM} BPM  |  G Major / Mixolydian  |  "
        f"{TOTAL_BARS} Bars ({arrangement_map['duration_formatted']} / "
        f"{arrangement_map['duration_seconds']:.2f}s)"
    )
    print("=" * 118)
    print(f"  {'Bars':<10} {'Time':<13} {'Section':<24} {'Scene / Dynamics':<30} {'Active Tracks'}")
    print("-" * 118)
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
            f"{sec['name']:<24} {sec['scene_morph']:<30} {', '.join(active)}"
        )
    print("=" * 118)
    print()


def render_track(  # pylint: disable=too-many-locals,too-many-branches
    output_dir: Path | None = None,
    export_stems: bool = False,
    quiet: bool = False,
) -> dict:
    """Render the full 55-bar (02:02) Hearthvale Village Act I theme + arrangement map."""
    target_dir = output_dir if output_dir is not None else OUTPUT_DIR
    target_dir.mkdir(parents=True, exist_ok=True)

    if not quiet:
        print(f"Rendering {TRACK_TITLE} ({TOTAL_BARS} bars @ {BPM} BPM, 02:02)...")
        print("  Synthesizing wooden flute, lute/harp, fretless bass, RPG strings/horn & chimes...")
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
        print("  Applying LockState town dynamics, ~26 kHz 12-bit DAC warmth & stereo polish...")

    scaled_stems: dict[str, np.ndarray] = {
        t_name: (tracks[t_name] * np.float32(TRACK_MIX_GAINS[t_name])).astype(np.float32)
        for t_name in TRACK_NAMES
    }
    base_mix = make_stereo_buffer(TOTAL_SAMPLES)
    for stem in scaled_stems.values():
        base_mix += stem

    morphed_mix = _apply_scene_morphs(base_mix, scaled_stems)
    master_audio, norm_scale = apply_retro_modern_master(morphed_mix, target_dbfs=-1.0)

    master_path = target_dir / MASTER_OGG_PATH.name
    map_path = target_dir / ARRANGEMENT_MAP_PATH.name
    write_ogg(master_path, master_audio, sample_rate=SAMPLE_RATE)
    if not quiet:
        print(f"Wrote master OGG: {master_path}")

    if export_stems:
        stem_scale = np.float32(0.58 * norm_scale)
        for t_name in TRACK_NAMES:
            stem_path = target_dir / f"stem_{t_name}.ogg"
            stem_audio = scaled_stems[t_name] * stem_scale
            if float(np.max(np.abs(stem_audio))) > 0.98:
                stem_audio = soft_clip(stem_audio, drive=1.1) * np.float32(0.95)
            write_ogg(stem_path, stem_audio, sample_rate=SAMPLE_RATE)
            if not quiet:
                print(f"Wrote stem OGG:   {stem_path}")

        # Export standard stem_bass.ogg alias for visualizers and stem remixing
        bass_stem_path = target_dir / "stem_bass.ogg"
        bass_stem = scaled_stems["village_bass"] * stem_scale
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
        description="Render the 55-bar (02:02) Hearthvale Village Act I 108 BPM RPG town theme."
    )
    parser.add_argument("--stems", action="store_true", help="Also export individual stem OGGs.")
    return parser.parse_args()


if __name__ == "__main__":
    cli_args = _parse_args()
    render_track(export_stems=cli_args.stems)
