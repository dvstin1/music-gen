# SPDX-License-Identifier: CC-BY-SA-4.0
# Copyright 2026 Dustin Massop
"""Sunlit Cruise: 152-bar (~5:26) 112 BPM cheerful F Major/Lydian synthwave renderer."""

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
    drums_bridge_perc,
    drums_chorus_drive,
    drums_cruise_groove,
    drums_perc_spotlight,
    lead_melody_loop,
    mid_bass_octave,
    poly_chords_loop,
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


# Exact 152-bar (325.71s / ~05:26 at 112 BPM) energetic sunlit synthwave arc
SECTIONS: tuple[SectionSpec, ...] = (
    SectionSpec(
        "Sunlit Launch",
        1,
        16,
        "LPF 700->3400 Hz",
        "Immediate upbeat beat + rolling octave bass + Juno poly opening filter; arp joins Bar 9",
    ),
    SectionSpec(
        "Coastal Cruise",
        17,
        36,
        "Lead <-> Bell",
        "Verse 1: joyful main lead hook + bell counter in phrase gaps; arp weaves out for space",
    ),
    SectionSpec(
        "Horizon Lift",
        37,
        56,
        "Drive 1.0->2.1x",
        "Chorus 1: analog strings bloom, arp rejoins half-gain, warm drive_ramp + chorus shimmer",
    ),
    SectionSpec(
        "Percussion & Arp Groove",
        57,
        76,
        "HPF + Rev Swell",
        "Knob Twist 1: perc fills + rolling bass + arp/bell trading; HPF arch + reverb swell",
    ),
    SectionSpec(
        "Golden Hour Bridge",
        77,
        96,
        "Kick Drop + Build",
        "12-bar kick dropout (toms/shakers, strings, bells, echo lead) + 4-bar snare/tom LPF build",
    ),
    SectionSpec(
        "Peak Daylight Chorus",
        97,
        120,
        "Arp 900<->4200 Hz",
        "Chorus 2: full groove slams back with octave-lifted lead, strings, poly & sweeping arp",
    ),
    SectionSpec(
        "Live-Looper Relay",
        121,
        136,
        "4-Bar Relay + Rev",
        "Rapid 4-bar solo relay (bell -> arp -> lead -> duet) over punchy drums & reverb swells",
    ),
    SectionSpec(
        "Breezy Outro",
        137,
        152,
        "LPF 3600->420 Hz",
        "Progressive live-looper mute-outs every 4 bars + closing low-pass sweep over steady beat",
    ),
)


# Declarative 152-bar arrangement grid across all 7 tracks
# Melodic layers weave in and out so all 5 never clutter at once outside Peak Daylight Chorus lift.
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
        # Bars 77-92: Golden Hour Bridge (kick dropped out Bars 77-88 + gentle perc rise 89-92)
        TrackBlock(77, 88, "drums_bridge_perc", gain_start=0.86, gain_end=0.90),
        TrackBlock(89, 92, "drums_bridge_perc", gain_start=0.90, gain_end=0.98),
        # Bars 93-96: 4-bar escalating snare/tom fill building back into Chorus 2
        TrackBlock(93, 96, "drums_bridge_build", gain_start=0.96, gain_end=1.08),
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
        # Bars 1-16: Sunlit Launch (immediate rolling octave bass on Bar 1!)
        TrackBlock(1, 16, "bass_prog_a", gain_start=0.92, gain_end=1.00),
        # Bars 17-36: Coastal Cruise (Verse 1)
        TrackBlock(17, 36, "bass_prog_a", gain_start=1.00, gain_end=1.02),
        # Bars 37-56: Horizon Lift (Chorus 1)
        TrackBlock(37, 56, "bass_prog_b", gain_start=1.02, gain_end=1.06),
        # Bars 57-76: Percussion & Arp Groove (Knob Twist 1)
        TrackBlock(57, 76, "bass_prog_b_groovy", gain_start=1.04, gain_end=1.06),
        # Bars 77-88: Muted during 12-bar Golden Hour kick dropout
        # Bars 89-96: Warm rising bass pulse leading through the 4-bar fill into Chorus 2
        TrackBlock(
            89, 96, "bass_prog_b", gain_start=0.25, gain_end=1.02, lp_sweep=(320.0, 1200.0)
        ),
        # Bars 97-120: Peak Daylight Chorus (Chorus 2)
        TrackBlock(97, 120, "bass_prog_b_groovy", gain_start=1.06, gain_end=1.10),
        # Bars 121-136: Live-Looper Relay
        TrackBlock(121, 136, "bass_prog_a_groovy", gain_start=1.00, gain_end=1.02),
        # Bars 137-148: Breezy Outro (progressive mute-out at Bar 149)
        TrackBlock(137, 144, "bass_prog_a", gain_start=0.96, gain_end=0.86),
        TrackBlock(
            145, 148, "bass_prog_a", gain_start=0.84, gain_end=0.38, lp_sweep=(1100.0, 320.0)
        ),
    ),
    "poly_chords": (
        # Bars 1-16: Sunlit Launch with continuous resonant LP filter opening 700 -> 3400 Hz
        TrackBlock(
            1,
            16,
            "poly_chords_a",
            gain_start=0.76,
            gain_end=0.96,
            lp_sweep=(700.0, 3400.0),
            resonant_bloom=True,
        ),
        # Bars 17-36: Coastal Cruise (Verse 1)
        TrackBlock(17, 36, "poly_chords_a", gain_start=0.86, gain_end=0.90),
        # Bars 37-56: Horizon Lift (Chorus 1)
        TrackBlock(37, 56, "poly_chords_b", gain_start=0.92, gain_end=0.98),
        # Bars 57-68: Steps out so perc + bass + arp/bell take spotlight; gently rejoins 69-76
        TrackBlock(69, 76, "poly_chords_b_pad", gain_start=0.40, gain_end=0.72),
        # Bars 77-88: Muted during first 12 bars of Golden Hour Bridge (strings carry harmony)
        # Bars 89-96: Swells back in with LPF build sweep into Chorus 2
        TrackBlock(
            89, 92, "poly_chords_b_pad", gain_start=0.45, gain_end=0.76, lp_sweep=(650.0, 1800.0)
        ),
        TrackBlock(
            93,
            96,
            "poly_chords_b",
            gain_start=0.78,
            gain_end=1.00,
            lp_sweep=(700.0, 4200.0),
            resonant_bloom=True,
        ),
        # Bars 97-120: Peak Daylight Chorus (Chorus 2)
        TrackBlock(97, 120, "poly_chords_b", gain_start=0.95, gain_end=1.00),
        # Bars 121-136: Live-Looper Relay (warm supportive pad bed)
        TrackBlock(121, 136, "poly_chords_a_pad", gain_start=0.72, gain_end=0.72),
        # Bars 137-152: Breezy Outro with smooth closing LP filter sweep 3600 -> 420 Hz
        TrackBlock(
            137,
            152,
            "poly_chords_a",
            gain_start=0.88,
            gain_end=0.05,
            lp_sweep=(3600.0, 420.0),
        ),
    ),
    "arp_runner": (
        # Bars 9-16: Fades in cleanly halfway through Sunlit Launch
        TrackBlock(
            9, 16, "arp_a_full", gain_start=0.16, gain_end=0.82, lp_sweep=(900.0, 3200.0)
        ),
        # Bars 17-36: Weaves out cleanly during Verse 1 to leave space for lead & bell
        # Bars 37-56: Rejoins at half-gain in Horizon Lift (Chorus 1)
        TrackBlock(37, 56, "arp_b_full", gain_start=0.48, gain_end=0.56),
        # Bars 57-76: Knob Twist 1 spotlight trading phrases with bell_counter
        TrackBlock(57, 76, "arp_b_trade", gain_start=0.90, gain_end=0.98),
        # Bars 77-92: Muted in Golden Hour Bridge
        # Bars 93-96: Rising LPF filter sweep build into Chorus 2
        TrackBlock(
            93, 96, "arp_b_full", gain_start=0.35, gain_end=0.92, lp_sweep=(700.0, 4200.0)
        ),
        # Bars 97-120: Peak Daylight Chorus with sweeping filter automation 900 <-> 4200 Hz
        TrackBlock(
            97, 104, "arp_b_full", gain_start=0.84, gain_end=0.92, lp_sweep=(900.0, 4200.0)
        ),
        TrackBlock(
            105, 112, "arp_b_full", gain_start=0.92, gain_end=0.86, lp_sweep=(4200.0, 900.0)
        ),
        TrackBlock(
            113, 120, "arp_b_full", gain_start=0.86, gain_end=0.96, lp_sweep=(900.0, 4200.0)
        ),
        # Bars 125-128 & 133-136: Live-Looper Relay solo spotlight + final duet handoff
        TrackBlock(
            125, 128, "arp_a_relay", gain_start=0.96, gain_end=1.02, lp_sweep=(1100.0, 4000.0)
        ),
        TrackBlock(133, 136, "arp_a_full", gain_start=0.66, gain_end=0.74),
        # Bars 137-144: Breezy Outro (mutes out at Bar 145)
        TrackBlock(
            137, 144, "arp_a_full", gain_start=0.68, gain_end=0.18, lp_sweep=(3200.0, 850.0)
        ),
    ),
    "lead_melody": (
        # Bars 17-36: Coastal Cruise (Verse 1) main cheerful hook
        TrackBlock(17, 36, "lead_verse", gain_start=0.92, gain_end=1.00),
        # Bars 37-56: Horizon Lift (Chorus 1) soaring F Lydian hook
        TrackBlock(37, 56, "lead_chorus", gain_start=1.00, gain_end=1.05),
        # Bars 57-76: Weaves out cleanly for Knob Twist 1
        # Bars 81-92: Golden Hour Bridge echoing lead fragments
        TrackBlock(81, 92, "lead_bridge_echo", gain_start=0.72, gain_end=0.86),
        # Bars 97-120: Peak Daylight Chorus with octave-lifted harmonies
        TrackBlock(97, 120, "lead_chorus_octave", gain_start=1.02, gain_end=1.08),
        # Bars 129-132: Live-Looper Relay 4-bar solo spotlight
        TrackBlock(129, 132, "lead_relay_solo", gain_start=0.98, gain_end=1.04),
        # Bars 137-152: First melodic lead muted at Outro entry (Bar 137)
    ),
    "bell_counter": (
        # Bars 17-36: Coastal Cruise (Verse 1) playful call-and-response in lead phrase gaps
        TrackBlock(17, 36, "bell_a_answer", gain_start=0.78, gain_end=0.90),
        # Bars 37-56: Steps out during Chorus 1 so 4 layers breathe cleanly
        # Bars 57-76: Knob Twist 1 trading phrases with arp_runner
        TrackBlock(57, 76, "bell_b_trade", gain_start=0.92, gain_end=1.00),
        # Bars 77-92: Golden Hour Bridge shimmering mallet motifs over strings
        TrackBlock(77, 92, "bell_b_bridge", gain_start=0.84, gain_end=0.92),
        # Bars 109-120: Peak Daylight Chorus final 12-bar full-5-layer harmonic sparkle
        TrackBlock(109, 120, "bell_b_answer", gain_start=0.58, gain_end=0.74),
        # Bars 121-124 & 133-136: Live-Looper Relay opening solo + closing duet handoff
        TrackBlock(121, 124, "bell_a_relay", gain_start=0.96, gain_end=1.02),
        TrackBlock(133, 136, "bell_a_answer", gain_start=0.84, gain_end=0.88),
        # Bars 137-140: Breezy Outro first 4 bars, then mutes out at Bar 141
        TrackBlock(137, 140, "bell_a_answer", gain_start=0.74, gain_end=0.22),
    ),
    "string_swell": (
        # Bars 37-56: Horizon Lift (Chorus 1) analog string ensemble bloom
        TrackBlock(37, 56, "strings_b", gain_start=0.45, gain_end=0.94, lp_sweep=(1200.0, 2900.0)),
        # Bars 57-76: Weaves out cleanly for Knob Twist 1
        # Bars 77-96: Golden Hour Bridge lush warm pad lift + rising LPF sweep build
        TrackBlock(77, 92, "strings_b", gain_start=0.88, gain_end=0.96, lp_sweep=(1200.0, 2500.0)),
        TrackBlock(93, 96, "strings_b", gain_start=0.96, gain_end=1.04, lp_sweep=(900.0, 3800.0)),
        # Bars 97-120: Peak Daylight Chorus wide sunlit harmonic lift
        TrackBlock(97, 120, "strings_b", gain_start=0.92, gain_end=1.02),
        # Bars 121-152: Weaves out cleanly for Live-Looper Relay & Breezy Outro
    ),
}


# Mix balance gains (percussion-forward, warm octave bass, radiant melodic clarity)
TRACK_MIX_GAINS: dict[str, float] = {
    "drums_synthwave": 0.95,
    "synth_bass": 0.76,
    "poly_chords": 1.55,
    "arp_runner": 2.10,
    "lead_melody": 1.22,
    "bell_counter": 0.96,
    "string_swell": 1.65,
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
        "range": "1.0x -> 2.1x + chorus shimmer",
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
        "name": "Golden Hour Bridge Build LPF Open",
        "effect": "lowpass_sweep",
        "target": "poly_chords, arp_runner, string_swell",
        "start_bar": 93,
        "end_bar": 96,
        "range": "700 Hz -> 4200 Hz",
    },
    {
        "name": "Peak Daylight Arp Filter Wave",
        "effect": "lowpass_sweep",
        "target": "arp_runner",
        "start_bar": 97,
        "end_bar": 120,
        "range": "900 Hz <-> 4200 Hz",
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
    # Pre-build sub_bass & mid_bass clips routed through bus_soft_clip for warm analog glue
    sub_a = sub_bass_octave(bars=4, prog="a")
    sub_b = sub_bass_octave(bars=4, prog="b")
    mid_a = mid_bass_octave(bars=4, prog="a", groovy=False)
    mid_a_grv = mid_bass_octave(bars=4, prog="a", groovy=True)
    mid_b = mid_bass_octave(bars=4, prog="b", groovy=False)
    mid_b_grv = mid_bass_octave(bars=4, prog="b", groovy=True)

    builders: dict[str, Callable[[], np.ndarray]] = {
        "drums_cruise_groove": lambda: drums_cruise_groove(bars=4),
        "drums_chorus_drive": lambda: drums_chorus_drive(bars=4),
        "drums_perc_spotlight": lambda: drums_perc_spotlight(bars=4),
        "drums_bridge_perc": lambda: drums_bridge_perc(bars=4),
        "drums_bridge_build": lambda: drums_bridge_build(bars=4),
        "bass_prog_a": lambda: bus_soft_clip(
            sub_a, mid_a, sub_gain=1.15, mid_gain=0.44, drive=1.45
        ),
        "bass_prog_a_groovy": lambda: bus_soft_clip(
            sub_a, mid_a_grv, sub_gain=1.15, mid_gain=0.48, drive=1.60
        ),
        "bass_prog_b": lambda: bus_soft_clip(
            sub_b, mid_b, sub_gain=1.18, mid_gain=0.46, drive=1.55
        ),
        "bass_prog_b_groovy": lambda: bus_soft_clip(
            sub_b, mid_b_grv, sub_gain=1.20, mid_gain=0.50, drive=1.72
        ),
        "poly_chords_a": lambda: poly_chords_loop(bars=4, prog="a", stabs=True),
        "poly_chords_a_pad": lambda: poly_chords_loop(bars=4, prog="a", stabs=False),
        "poly_chords_b": lambda: poly_chords_loop(bars=4, prog="b", stabs=True),
        "poly_chords_b_pad": lambda: poly_chords_loop(bars=4, prog="b", stabs=False),
        "arp_a_full": lambda: arp_runner_loop(bars=4, prog="a", mode="full"),
        "arp_a_relay": lambda: arp_runner_loop(bars=4, prog="a", mode="relay"),
        "arp_b_full": lambda: arp_runner_loop(bars=4, prog="b", mode="full"),
        "arp_b_trade": lambda: arp_runner_loop(bars=4, prog="b", mode="trade"),
        "lead_verse": lambda: lead_melody_loop(bars=4, variant="verse"),
        "lead_chorus": lambda: lead_melody_loop(bars=4, variant="chorus"),
        "lead_chorus_octave": lambda: lead_melody_loop(bars=4, variant="chorus_octave"),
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
            # Blend subtle resonant mid-filter shimmer for authentic analog filter-knob feel
            res_mid = resonant_lowpass(
                seg, cutoff_hz=float(np.sqrt(f0 * f1)), resonance=0.38, sample_rate=SAMPLE_RATE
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

    # 1) Horizon Lift (Bars 37-56): warm drive_ramp (1.0 -> 2.1) + stereo chorus shimmer lift
    c1_s0, c1_s1 = bar_to_sample(36), bar_to_sample(56)
    c1_len = c1_s1 - c1_s0
    c1_drive = np.linspace(1.0, 2.1, c1_len, dtype=np.float32)
    c1_proc = drive_ramp(out[c1_s0:c1_s1], c1_drive, sample_rate=SAMPLE_RATE)
    c1_shimmer = effect_stereo_chorus(
        c1_proc, rate=0.72, depth_ms=4.2, mix=0.38, sample_rate=SAMPLE_RATE
    )
    _crossfade_replace(out, c1_s0, c1_s1, c1_shimmer, xf_ms=30.0)

    # 2) Peak Daylight Chorus (Bars 97-120): warm drive_ramp (1.3 -> 2.0) + wide chorus shimmer
    c2_s0, c2_s1 = bar_to_sample(96), bar_to_sample(120)
    c2_len = c2_s1 - c2_s0
    c2_drive = np.linspace(1.3, 2.0, c2_len, dtype=np.float32)
    c2_proc = drive_ramp(out[c2_s0:c2_s1], c2_drive, sample_rate=SAMPLE_RATE)
    c2_shimmer = effect_stereo_chorus(
        c2_proc, rate=0.78, depth_ms=4.5, mix=0.40, sample_rate=SAMPLE_RATE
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

    # 4) Continuous stereo_reverb_swell across Knob Twist 1, Golden Hour Bridge, & Live-Looper Relay
    # Process two spacious windows (Bars 57-98 and Bars 121-152) to keep FFT crisp & memory-light
    win1_s0, win1_s1 = bar_to_sample(56), bar_to_sample(98)
    w1_len = win1_s1 - win1_s0
    wet1 = np.full(w1_len, 0.16, dtype=np.float32)
    # Bars 57-76: stereo_reverb_swell 0.18 -> 0.58 -> 0.24
    kt_len = bar_to_sample(76) - win1_s0
    u_kt = np.linspace(0.0, 1.0, kt_len, dtype=np.float64)
    arch_kt = 0.5 * (1.0 - np.cos(2.0 * np.pi * u_kt))
    wet1[:kt_len] = (0.18 + 0.40 * arch_kt).astype(np.float32)
    # Bars 77-92: Golden Hour warm ambient shimmer (0.24 -> 0.44 -> 0.20)
    br_s0 = kt_len
    br_s1 = bar_to_sample(92) - win1_s0
    u_br = np.linspace(0.0, 1.0, br_s1 - br_s0, dtype=np.float64)
    wet1[br_s0:br_s1] = (0.22 + 0.22 * np.sin(np.pi * u_br)).astype(np.float32)
    # Bars 93-96: Tighten reverb dry for crisp Chorus 2 impact
    bd_s1 = bar_to_sample(96) - win1_s0
    wet1[br_s1:bd_s1] = np.linspace(0.22, 0.10, bd_s1 - br_s1, dtype=np.float32)
    rv1 = stereo_reverb_swell(
        out[win1_s0:win1_s1], wet_curve=wet1, feedback=0.78, damp=0.38, sample_rate=SAMPLE_RATE
    )
    _crossfade_replace(out, win1_s0, win1_s1, rv1, xf_ms=40.0)

    # Bars 121-152: Live-Looper Relay rhythmic 4-bar reverb-tail swells + breezy outro shimmer
    win2_s0, win2_s1 = bar_to_sample(120), TOTAL_SAMPLES
    w2_len = win2_s1 - win2_s0
    wet2 = np.full(w2_len, 0.18, dtype=np.float32)
    relay_len = bar_to_sample(136) - win2_s0
    # 4 rhythmic reverb swells peaking cleanly at each 4-bar relay handoff
    u_rel = np.linspace(0.0, 4.0, relay_len, dtype=np.float64)
    phase_4 = u_rel % 1.0
    swell_4 = np.power(np.sin(np.pi * phase_4), 2.0)
    wet2[:relay_len] = (0.16 + 0.32 * swell_4).astype(np.float32)
    # Outro gentle airy bloom (0.18 -> 0.34)
    wet2[relay_len:] = np.linspace(0.18, 0.34, w2_len - relay_len, dtype=np.float32)
    rv2 = stereo_reverb_swell(
        out[win2_s0:win2_s1], wet_curve=wet2, feedback=0.76, damp=0.36, sample_rate=SAMPLE_RATE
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

    # Gentle bus glue compression for cohesive 80s analog master warmth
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
        "bars": bars_meta,
    }


def print_summary_table(arrangement_map: dict) -> None:
    """Print a concise Bar-to-Timestamp summary table to stdout."""
    print()
    print("=" * 108)
    print(
        f"  SUNLIT CRUISE RENDER COMPLETE  |  "
        f"{BPM} BPM  |  {ROOT_NOTE} Major / Lydian  |  "
        f"{TOTAL_BARS} Bars ({arrangement_map['duration_formatted']} / "
        f"{arrangement_map['duration_seconds']:.2f}s)"
    )
    print("=" * 108)
    print(f"  {'Bars':<10} {'Time':<13} {'Section':<24} {'Knob Focus':<19} {'Active Tracks'}")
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
            f"{sec['name']:<24} {sec['knob_focus']:<19} {', '.join(active)}"
        )
    print("=" * 108)
    print()


def render_track(
    output_dir: Path = OUTPUT_DIR,
    export_stems: bool = False,
    quiet: bool = False,
) -> dict:
    """Render the full 152-bar (~5:26) Sunlit Cruise track + arrangement_map.json."""
    output_dir.mkdir(parents=True, exist_ok=True)

    if not quiet:
        print(f"Rendering {TRACK_TITLE} ({TOTAL_BARS} bars @ {BPM} BPM, F Major/Lydian)...")
        print("  Synthesizing 80s percussion, octave bass, and 5 interweaving melodic layers...")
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

    # Track-level signature delays: ping_pong_delay on lead_melody, dotted delay on bell_counter
    if not quiet:
        print("  Applying ping-pong delay (lead), dotted delay (bell), and sidechain ducking...")
    dotted_8th_samples = int(round(SAMPLES_PER_BEAT * 0.75))
    lead_main_dly = ping_pong_delay(
        tracks["lead_melody"],
        delay_samples=dotted_8th_samples,
        feedback=0.40,
        mix=0.30,
        damp_hz=4200.0,
        num_taps=6,
        sample_rate=SAMPLE_RATE,
    )
    # Deeper dreamy echo tail on lead fragments during Golden Hour Bridge (Bars 77-96)
    br_s0, br_s1 = bar_to_sample(76), bar_to_sample(96)
    lead_bridge_dly = ping_pong_delay(
        tracks["lead_melody"][br_s0:br_s1],
        delay_samples=dotted_8th_samples,
        feedback=0.56,
        mix=0.48,
        damp_hz=3200.0,
        num_taps=8,
        sample_rate=SAMPLE_RATE,
    )
    _crossfade_replace(lead_main_dly, br_s0, br_s1, lead_bridge_dly, xf_ms=30.0)
    tracks["lead_melody"] = lead_main_dly

    tracks["bell_counter"] = effect_dotted_delay(
        tracks["bell_counter"],
        bpm=BPM,
        mix=0.28,
        feedback=0.38,
        cutoff_hz=3200.0,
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
