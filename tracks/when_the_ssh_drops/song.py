# SPDX-License-Identifier: CC-BY-SA-4.0
# Copyright 2026 Dustin Massop
"""When The SSH Drops: 152-bar (03:32) 172 BPM Drop-C Thrash / Groove Metal renderer."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Optional

import numpy as np

from audio_io import write_ogg
from synth import (
    compute_sidechain_envelope,
    lowpass_sweep,
    make_stereo_buffer,
    soft_clip,
    stereo_width_sculpt,
)
from tracks.when_the_ssh_drops.config import (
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
from tracks.when_the_ssh_drops.patterns import (
    bass_breakdown_halftime_4bars,
    bass_bridge_4bars,
    bass_chorus_4bars,
    bass_intro_4bars,
    bass_outro_chord_8bars,
    bass_thrash_oddmeter_4bars,
    drums_breakdown_halftime_4bars,
    drums_bridge_toms_4bars,
    drums_chorus_drive_4bars,
    drums_intro_slam_8bars,
    drums_outro_impact_8bars,
    drums_thrash_oddmeter_4bars,
    guitar_breakdown_halftime_4bars,
    guitar_bridge_4bars,
    guitar_chorus_4bars,
    guitar_intro_4bars,
    guitar_outro_chord_8bars,
    guitar_thrash_oddmeter_4bars,
    lead_chorus_harmony_4bars,
    lead_solo_24bars,
    rage_amp_feedback_swell,
    rage_outro_feedback_decay_8bars,
    rage_pick_scrape_1bar,
    rage_power_roar_4bars,
)


@dataclass(frozen=True)
class SectionSpec:
    """Named structural metal section spanning 1-based inclusive bars [start_bar, end_bar]."""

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


# 152-bar (03:32 / 212.08s at 172 BPM) 6-section pure Thrash / Groove Metal arrangement
SECTIONS: tuple[SectionSpec, ...] = (
    SectionSpec(
        "Cold Steel Intro",
        1,
        16,
        "Lone Guitar -> Stereo Slam",
        "guitar_left + Tube Feedback -> Bar 9 Full Band & China Slam",
        (6.2, 6.8),
        "Lone hard-left Drop-C riff & tube feedback bloom, slammed open at Bar 9 by R guitar, bass & drums",
    ),
    SectionSpec(
        "Thrash Assault (Verse & Riff I)",
        17,
        48,
        "Mixed-Meter 7/8 Thrash",
        "172 BPM Gallop + DoubleKickEngine + OddMeter 7/8 Turnarounds",
        (6.8, 7.2),
        "Full-speed Drop-C palm-muted gallop, 16th/32nd double-kick runs & 7/8 turnarounds every 4 bars",
    ),
    SectionSpec(
        "Iron Chorus",
        49,
        72,
        "Power-Chord Anthem",
        "Double-Tracked Open Chords + Octave Lead + Relentless 16th Kicks",
        (7.0, 7.4),
        "Driving Drop-C Phrygian-dominant chorus anthem with soaring lead harmony & continuous double-kick",
    ),
    SectionSpec(
        "Guitar Solo & Shred Bridge",
        73,
        96,
        "Shred Solo & Tom Fills",
        "Phrygian-Dominant / Melodic-Minor Shred + Bends & Pinch Harmonics",
        (7.2, 7.8),
        "24-bar high-gain lead solo ripping over syncopated rhythm chugs and rolling acoustic tom fills",
    ),
    SectionSpec(
        "Crushing Half-Time Breakdown",
        97,
        128,
        "Half-Time Groove Switch",
        "Beat-3 Snare + Trashy China + Drop-C Chugs & Double-Kick Triplets",
        (7.4, 7.8),
        "OddMeterSequencer half-time switch: Beat-3 snare, china crashes, pinch squeals & kick triplets",
    ),
    SectionSpec(
        "Final Blitz & Feedback Outro",
        129,
        152,
        "Climax Blitz -> Feedback Decay",
        "32nd Double-Kick Climax -> Sustained Drop-C Chord & Amp Feedback",
        (7.6, 8.6),
        "High-speed climax chorus slamming into a sustained open Drop-C power chord decaying into feedback",
    ),
)


# Declarative 152-bar arrangement grid across all 6 pure organic metal layers
ARRANGEMENT_GRID: dict[str, tuple[TrackBlock, ...]] = {
    "drums_metal": (
        # Bars 1-8: Silent while lone guitar & amp feedback stalk in
        # Bars 9-16: Massive snare/china slam + accelerating double-kick/tom fill into Bar 17
        TrackBlock(9, 16, "drums_intro_slam", gain_start=0.96, gain_end=1.08),
        # Bars 17-32: Full-speed Thrash Assault locked to 3x 4/4 + 7/8 turnarounds
        TrackBlock(17, 32, "drums_thrash_base", gain_start=1.02, gain_end=1.06),
        # Bars 33-48: Escalated Thrash Assault with 32nd double-kick bursts & double-kick fills
        TrackBlock(33, 48, "drums_thrash_intense", gain_start=1.06, gain_end=1.10),
        # Bars 49-72: Relentless 16th double-kick Iron Chorus drive
        TrackBlock(49, 72, "drums_chorus", gain_start=1.06, gain_end=1.10),
        # Bars 73-96: Tom-heavy Guitar Solo & Shred Bridge groove
        TrackBlock(73, 96, "drums_bridge_toms", gain_start=1.04, gain_end=1.08),
        # Bars 97-112: Crushing Half-Time Breakdown Pt I (Beat 3 snare + china + triplets)
        TrackBlock(97, 112, "drums_breakdown_a", gain_start=1.08, gain_end=1.12),
        # Bars 113-128: Crushing Half-Time Breakdown Pt II (heavy china overdrive)
        TrackBlock(113, 128, "drums_breakdown_b", gain_start=1.12, gain_end=1.15),
        # Bars 129-144: Final Blitz Climax Chorus (16th + 32nd double-kick blitz)
        TrackBlock(129, 144, "drums_climax", gain_start=1.10, gain_end=1.15),
        # Bars 145-152: Final crashing china/snare/kick impact decaying into room air
        TrackBlock(145, 152, "drums_outro_impact", gain_start=1.10, gain_end=1.00),
    ),
    "guitar_left": (
        # Bars 1-8: Lone hard-left (-0.88) distorted riff opening
        TrackBlock(1, 8, "gtr_l_intro", gain_start=0.92, gain_end=1.02),
        # Bars 9-16: Full stereo wall lock-in
        TrackBlock(9, 16, "gtr_l_intro", gain_start=1.04, gain_end=1.06),
        # Bars 17-48: Thrash Assault mixed-meter 7/8 gallop
        TrackBlock(17, 48, "gtr_l_thrash", gain_start=1.04, gain_end=1.08),
        # Bars 49-72: Iron Chorus driving power-chord walls
        TrackBlock(49, 72, "gtr_l_chorus", gain_start=1.06, gain_end=1.08),
        # Bars 73-96: Syncopated Shred Bridge chugs
        TrackBlock(73, 96, "gtr_l_bridge", gain_start=0.98, gain_end=1.02),
        # Bars 97-128: Crushing Half-Time Breakdown chugs + pinch harmonics
        TrackBlock(97, 128, "gtr_l_breakdown", gain_start=1.08, gain_end=1.12),
        # Bars 129-144: Final Blitz Climax Chorus
        TrackBlock(129, 144, "gtr_l_chorus", gain_start=1.10, gain_end=1.12),
        # Bars 145-152: Sustained open Drop-C power chord decaying into feedback
        TrackBlock(145, 152, "gtr_l_outro", gain_start=1.08, gain_end=0.96),
    ),
    "guitar_right": (
        # Bars 1-8: Silent for lone-guitar mono-left dramatic contrast
        # Bars 9-16: Slams open hard-right (+0.88) at Bar 9!
        TrackBlock(9, 16, "gtr_r_intro", gain_start=1.04, gain_end=1.06),
        # Bars 17-48: Independently double-tracked Thrash Assault 7/8 gallop
        TrackBlock(17, 48, "gtr_r_thrash", gain_start=1.04, gain_end=1.08),
        # Bars 49-72: Double-tracked Iron Chorus wall
        TrackBlock(49, 72, "gtr_r_chorus", gain_start=1.06, gain_end=1.08),
        # Bars 73-96: Double-tracked Shred Bridge chugs
        TrackBlock(73, 96, "gtr_r_bridge", gain_start=0.98, gain_end=1.02),
        # Bars 97-128: Double-tracked Crushing Half-Time Breakdown
        TrackBlock(97, 128, "gtr_r_breakdown", gain_start=1.08, gain_end=1.12),
        # Bars 129-144: Final Blitz Climax Chorus
        TrackBlock(129, 144, "gtr_r_chorus", gain_start=1.10, gain_end=1.12),
        # Bars 145-152: Sustained open Drop-C power chord decaying into feedback
        TrackBlock(145, 152, "gtr_r_outro", gain_start=1.08, gain_end=0.96),
    ),
    "bass_guitar": (
        # Bars 1-8: Silent during lone guitar intro
        # Bars 9-16: Slams in at Bar 9 with aggressive picked Drop-C clank
        TrackBlock(9, 16, "bass_intro", gain_start=1.00, gain_end=1.06),
        # Bars 17-48: Locked tightly to Thrash Assault 7/8 chugs
        TrackBlock(17, 48, "bass_thrash", gain_start=1.04, gain_end=1.08),
        # Bars 49-72: Iron Chorus heavy low-end foundation
        TrackBlock(49, 72, "bass_chorus", gain_start=1.06, gain_end=1.08),
        # Bars 73-96: Shred Bridge syncopated bass drive
        TrackBlock(73, 96, "bass_bridge", gain_start=1.04, gain_end=1.06),
        # Bars 97-128: Crushing Half-Time Breakdown Drop-C sub weight + fret clank
        TrackBlock(97, 128, "bass_breakdown", gain_start=1.08, gain_end=1.12),
        # Bars 129-144: Final Blitz Climax Chorus
        TrackBlock(129, 144, "bass_chorus", gain_start=1.10, gain_end=1.12),
        # Bars 145-152: Sustained Drop-C bass ring decaying under final power chord
        TrackBlock(145, 152, "bass_outro", gain_start=1.06, gain_end=0.90),
    ),
    "lead_guitar": (
        # Bars 49-72: Iron Chorus soaring Phrygian-dominant harmony hook
        TrackBlock(49, 72, "lead_chorus", gain_start=0.96, gain_end=1.04),
        # Bars 73-96: 24-bar fast Phrygian-dominant / melodic-minor shred solo!
        TrackBlock(73, 96, "lead_solo_24", gain_start=1.06, gain_end=1.14),
        # Bars 129-144: Final Blitz high-octave harmony lead climax
        TrackBlock(129, 144, "lead_climax_oct", gain_start=1.06, gain_end=1.12),
    ),
    "rage_ambience": (
        # Bars 1-7: Raw tube-amp harmonic feedback blooming behind lone intro guitar
        TrackBlock(1, 7, "rage_fb_intro", gain_start=0.72, gain_end=1.04),
        # Bar 8: Aggressive pick scrape launching Bar 9 full-band stereo slam
        TrackBlock(8, 8, "rage_pick_scrape", gain_start=1.00, gain_end=1.05),
        # Bar 16: Pick scrape launching Bar 17 Thrash Assault
        TrackBlock(16, 16, "rage_pick_scrape", gain_start=1.04, gain_end=1.08),
        # Bar 48: Pick scrape launching Bar 49 Iron Chorus
        TrackBlock(48, 48, "rage_pick_scrape", gain_start=0.96, gain_end=1.02),
        # Bar 96: Pick scrape launching Bar 97 Crushing Half-Time Breakdown
        TrackBlock(96, 96, "rage_pick_scrape", gain_start=1.06, gain_end=1.10),
        # Bars 105-127: Raw 4x12 cab room roar & feedback heat rising across breakdown
        TrackBlock(105, 127, "rage_power_roar", gain_start=0.55, gain_end=0.88),
        # Bar 128: Pick scrape launching Bar 129 Final Blitz
        TrackBlock(128, 128, "rage_pick_scrape", gain_start=1.08, gain_end=1.12),
        # Bars 145-152: Raw howling tube-amp harmonic feedback outro decay
        TrackBlock(145, 152, "rage_outro_fb", gain_start=1.02, gain_end=1.06),
    ),
}

TRACK_MIX_GAINS: dict[str, float] = {
    "drums_metal": 1.12,
    "guitar_left": 0.96,
    "guitar_right": 0.96,
    "bass_guitar": 1.04,
    "lead_guitar": 0.92,
    "rage_ambience": 0.68,
}

KNOB_AUTOMATIONS: tuple[dict[str, object], ...] = (
    {
        "name": "Cold Steel Intro Tube Feedback & Bar 9 Stereo Slam",
        "effect": "amp_cab_sim + stereo_reverb_swell + double-track entry",
        "target": "guitar_left, guitar_right, rage_ambience, drums_metal",
        "start_bar": 1,
        "end_bar": 16,
        "range": "Mono-Left -> Full +/-0.88 Stereo Wall + Tube Feedback Swell",
    },
    {
        "name": "Thrash Assault Mixed-Meter 7/8 & Double-Kick Escalation",
        "effect": "OddMeterSequencer + DoubleKickEngine + ArticulationVoice",
        "target": "guitar_left, guitar_right, bass_guitar, drums_metal",
        "start_bar": 17,
        "end_bar": 48,
        "range": "3x 4/4 + 7/8 turnarounds, 16th -> 32nd double-kick bursts",
    },
    {
        "name": "Iron Chorus Open Power-Chord Wall & Octave Lead",
        "effect": "amp_cab_sim + ArticulationVoice + DoubleKickEngine",
        "target": "guitar_left, guitar_right, lead_guitar, drums_metal",
        "start_bar": 49,
        "end_bar": 72,
        "range": "Open C5-Ab5-Bb5-Db5 chords + continuous 16th double-kick",
    },
    {
        "name": "Shred Bridge High-Gain Solo & Acoustic Tom Room",
        "effect": "synth_metal_guitar + amp_cab_sim + acoustic_drum_kit_mix",
        "target": "lead_guitar, drums_metal",
        "start_bar": 73,
        "end_bar": 96,
        "range": "Phrygian-dominant -> melodic-minor 16th shred + bends/pinch",
    },
    {
        "name": "Crushing Half-Time Breakdown Switch & Triplet Lock",
        "effect": "OddMeterSequencer(half_time=True) + DoubleKickEngine",
        "target": "drums_metal, guitar_left, guitar_right, bass_guitar, rage_ambience",
        "start_bar": 97,
        "end_bar": 128,
        "range": "Beat-3 snare + china crashes + Drop-C chugs locked to kick triplets",
    },
    {
        "name": "Final Blitz Climax & Tube-Amp Feedback Decay Outro",
        "effect": "DoubleKickEngine + amp_cab_sim + stereo_reverb_swell",
        "target": "master_bus, guitar_left, guitar_right, rage_ambience",
        "start_bar": 129,
        "end_bar": 152,
        "range": "32nd climax blitz -> Bar 145 Drop-C chord decaying into raw feedback",
    },
)

PERFORM_FX_EVENTS: tuple[dict[str, object], ...] = (
    {
        "name": "Bar 8 Pick Scrape -> Bar 9 Full Band Stereo Slam",
        "effect": "rage_pick_scrape_1bar + double-track reveal",
        "start_bar": 8,
        "end_bar": 9,
        "details": "Wound-string pick scrape launches guitar_right, bass_guitar & china/snare slams",
    },
    {
        "name": "Thrash Assault 7/8 Odd-Meter Turnarounds",
        "effect": "OddMeterSequencer((4,4),(4,4),(4,4),(7,8))",
        "start_bar": 17,
        "end_bar": 48,
        "details": "Every 4th bar snaps through a jagged 7/8 turnaround + 1/8 dead-stop slam",
    },
    {
        "name": "Bar 96 Solo Dive Slide & Breakdown Pick Scrape",
        "effect": "synth_metal_guitar('slide') + rage_pick_scrape_1bar",
        "start_bar": 96,
        "end_bar": 96,
        "details": "Lead octave dive + pick scrape dropping into Crushing Half-Time Breakdown",
    },
    {
        "name": "Bars 97-128 Instant Half-Time Breakdown Switch",
        "effect": "OddMeterSequencer(half_time=True)",
        "start_bar": 97,
        "end_bar": 128,
        "details": "Beat-3 snare, china wash, Drop-C palm-mute chugs, pinch harmonics & kick triplets",
    },
    {
        "name": "Bars 145-152 Sustained Drop-C Chord -> Raw Feedback Decay",
        "effect": "amp_cab_sim + rage_outro_feedback_decay_8bars",
        "start_bar": 145,
        "end_bar": 152,
        "details": "Open Drop-C power chord naturally blooming into high-gain tube feedback decay",
    },
)

CUTOUT_EVENTS: tuple[dict[str, object], ...] = (
    {
        "kind": "Lone guitar_left intro (drums, bass & guitar_right tacet)",
        "start_bar": 1,
        "end_bar": 8,
    },
    {
        "kind": "Final sustained Drop-C chord & tube feedback decay (rhythm stop)",
        "start_bar": 145,
        "end_bar": 152,
    },
)

TURNAROUND_EVENTS: tuple[dict[str, object], ...] = (
    {"bar": 8, "kind": "pick scrape into stereo band slam"},
    {"bar": 16, "kind": "acoustic tom cascade & pick scrape into Thrash Assault"},
    {"bar": 20, "kind": "OddMeterSequencer 7/8 thrash turnaround"},
    {"bar": 24, "kind": "OddMeterSequencer 7/8 thrash turnaround"},
    {"bar": 32, "kind": "OddMeterSequencer 7/8 thrash turnaround -> 32nd kick escalation"},
    {"bar": 48, "kind": "7/8 turnaround & pick scrape into Iron Chorus"},
    {"bar": 96, "kind": "solo dive slide & pick scrape into Half-Time Breakdown"},
    {"bar": 128, "kind": "breakdown tom slam & pick scrape into Final Blitz"},
)


def _build_clip_library() -> dict[str, np.ndarray]:
    """Synthesize and cache all organic Thrash / Groove Metal clips once per render."""
    return {
        # Acoustic metal drum kit clips
        "drums_intro_slam": drums_intro_slam_8bars(seed=8410),
        "drums_thrash_base": drums_thrash_oddmeter_4bars(intense=False, seed=8420),
        "drums_thrash_intense": drums_thrash_oddmeter_4bars(intense=True, seed=8425),
        "drums_chorus": drums_chorus_drive_4bars(climax=False, seed=8430),
        "drums_bridge_toms": drums_bridge_toms_4bars(seed=8440),
        "drums_breakdown_a": drums_breakdown_halftime_4bars(heavy_china=False, seed=8450),
        "drums_breakdown_b": drums_breakdown_halftime_4bars(heavy_china=True, seed=8455),
        "drums_climax": drums_chorus_drive_4bars(climax=True, seed=8435),
        "drums_outro_impact": drums_outro_impact_8bars(seed=8460),
        # Hard-left (-0.88) rhythm guitar clips
        "gtr_l_intro": guitar_intro_4bars(side="left", seed=4110),
        "gtr_l_thrash": guitar_thrash_oddmeter_4bars(side="left", seed=4120),
        "gtr_l_chorus": guitar_chorus_4bars(side="left", seed=4130),
        "gtr_l_bridge": guitar_bridge_4bars(side="left", seed=4140),
        "gtr_l_breakdown": guitar_breakdown_halftime_4bars(side="left", seed=4150),
        "gtr_l_outro": guitar_outro_chord_8bars(side="left", seed=4160),
        # Hard-right (+0.88) independently double-tracked rhythm guitar clips
        "gtr_r_intro": guitar_intro_4bars(side="right", seed=5211),
        "gtr_r_thrash": guitar_thrash_oddmeter_4bars(side="right", seed=5223),
        "gtr_r_chorus": guitar_chorus_4bars(side="right", seed=5237),
        "gtr_r_bridge": guitar_bridge_4bars(side="right", seed=5249),
        "gtr_r_breakdown": guitar_breakdown_halftime_4bars(side="right", seed=5259),
        "gtr_r_outro": guitar_outro_chord_8bars(side="right", seed=5267),
        # Clanky picked Drop-C bass guitar clips
        "bass_intro": bass_intro_4bars(seed=8310),
        "bass_thrash": bass_thrash_oddmeter_4bars(seed=8320),
        "bass_chorus": bass_chorus_4bars(seed=8330),
        "bass_bridge": bass_bridge_4bars(seed=8340),
        "bass_breakdown": bass_breakdown_halftime_4bars(seed=8350),
        "bass_outro": bass_outro_chord_8bars(seed=8360),
        # Expressive high-gain lead guitar clips
        "lead_chorus": lead_chorus_harmony_4bars(octave_climax=False, seed=8510),
        "lead_solo_24": lead_solo_24bars(seed=8520),
        "lead_climax_oct": lead_chorus_harmony_4bars(octave_climax=True, seed=8530),
        # Raw organic tube-amp feedback, pick scrapes & cab roar
        "rage_fb_intro": rage_amp_feedback_swell(bars=7, base_note="C3", swell_in=True, seed=8610),
        "rage_pick_scrape": rage_pick_scrape_1bar(seed=8620),
        "rage_power_roar": rage_power_roar_4bars(seed=8630),
        "rage_outro_fb": rage_outro_feedback_decay_8bars(seed=8640),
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


def apply_master_bus(mix: np.ndarray, target_dbfs: float = -0.8) -> tuple[np.ndarray, float]:
    """Analog-style rock/metal console bus glue, mono-sub discipline & -0.8 dBFS ceiling."""
    sculpted = stereo_width_sculpt(
        mix,
        sub_mono_hz=115.0,
        mid_width=1.06,
        high_width=1.14,
        high_hz=2800.0,
        sample_rate=SAMPLE_RATE,
    )
    headroom = sculpted * np.float32(0.56)

    # Punchy SSL-style master bus glue compressor (gentle 2.5:1 ratio preserving drum snap)
    block = 1024
    num_blocks = max(1, headroom.shape[0] // block)
    trimmed = headroom[: num_blocks * block].reshape(num_blocks, block, 2)
    rms = np.sqrt(np.mean(trimmed * trimmed, axis=(1, 2)) + 1e-9)
    threshold = 0.27
    ratio = 2.5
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
    print("=" * 124)
    print(
        f"  WHEN THE SSH DROPS RENDER COMPLETE  |  {BPM} BPM  |  Drop C / Phrygian Dominant  |  "
        f"{TOTAL_BARS} Bars ({arrangement_map['duration_formatted']} / "
        f"{arrangement_map['duration_seconds']:.2f}s)"
    )
    print("=" * 124)
    print(f"  {'Bars':<10} {'Time':<13} {'Section':<36} {'Feel / Technique':<28} {'Active Tracks'}")
    print("-" * 124)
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
            f"{sec['name']:<36} {sec['scene_morph']:<28} {', '.join(active)}"
        )
    print("=" * 124)
    print()


def render_track(  # pylint: disable=too-many-locals
    output_dir: Path | None = None,
    export_stems: bool = False,
    quiet: bool = False,
) -> dict:
    """Render the full 152-bar (03:32) When The SSH Drops Thrash / Groove Metal track + map."""
    target_dir = output_dir if output_dir is not None else OUTPUT_DIR
    target_dir.mkdir(parents=True, exist_ok=True)

    if not quiet:
        print(f"Rendering {TRACK_TITLE} ({TOTAL_BARS} bars @ {BPM} BPM, 03:32)...")
        print(
            "  Synthesizing physical double-tracked guitars, 4x12 tube amps, double-kick drums & solo..."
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
        print("  Mixing acoustic drum room, double-tracked L/R guitars, mono-low bass & bus glue...")

    # Subtle, tight organic kick-to-bass pocket tuck (keeps double kicks punchy without EDM pumping)
    kick_tuck = compute_sidechain_envelope(
        tracks["drums_metal"], duck_depth=0.22, release_ms=42.0, lowpass_hz=150.0
    )
    bass_mixed = tracks["bass_guitar"] * kick_tuck[:, np.newaxis] * np.float32(
        TRACK_MIX_GAINS["bass_guitar"]
    )

    # Gentle organic rhythm-guitar midrange tuck (-1.4 dB) during the 24-bar Shred Solo (Bars 73-96)
    solo_s0, solo_s1 = bar_to_sample(72), bar_to_sample(96)
    gtr_l = tracks["guitar_left"] * np.float32(TRACK_MIX_GAINS["guitar_left"])
    gtr_r = tracks["guitar_right"] * np.float32(TRACK_MIX_GAINS["guitar_right"])
    gtr_l[solo_s0:solo_s1] *= np.float32(0.86)
    gtr_r[solo_s0:solo_s1] *= np.float32(0.86)

    mix = (
        tracks["drums_metal"] * np.float32(TRACK_MIX_GAINS["drums_metal"])
        + gtr_l
        + gtr_r
        + bass_mixed
        + tracks["lead_guitar"] * np.float32(TRACK_MIX_GAINS["lead_guitar"])
        + tracks["rage_ambience"] * np.float32(TRACK_MIX_GAINS["rage_ambience"])
    ).astype(np.float32)

    master_audio, norm_scale = apply_master_bus(mix, target_dbfs=-0.8)

    master_path = target_dir / MASTER_OGG_PATH.name
    map_path = target_dir / ARRANGEMENT_MAP_PATH.name
    write_ogg(master_path, master_audio, sample_rate=SAMPLE_RATE)
    if not quiet:
        print(f"Wrote master OGG: {master_path}")

    if export_stems:
        stem_scale = np.float32(0.56 * norm_scale)
        for t_name in TRACK_NAMES:
            stem_path = target_dir / f"stem_{t_name}.ogg"
            if t_name == "bass_guitar":
                stem_audio = bass_mixed * stem_scale
            elif t_name == "guitar_left":
                stem_audio = gtr_l * stem_scale
            elif t_name == "guitar_right":
                stem_audio = gtr_r * stem_scale
            else:
                stem_audio = tracks[t_name] * np.float32(TRACK_MIX_GAINS[t_name]) * stem_scale
            if float(np.max(np.abs(stem_audio))) > 0.98:
                stem_audio = soft_clip(stem_audio, drive=1.1) * np.float32(0.95)
            write_ogg(stem_path, stem_audio, sample_rate=SAMPLE_RATE)
            if not quiet:
                print(f"Wrote stem OGG:   {stem_path}")

        # Export stem_bass.ogg for visualizer & stem-mixer compatibility
        bass_stem_path = target_dir / "stem_bass.ogg"
        bass_stem = bass_mixed * stem_scale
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
        description="Render the 152-bar (03:32) When The SSH Drops 172 BPM Thrash / Groove Metal track."
    )
    parser.add_argument("--stems", action="store_true", help="Also export individual stem OGGs.")
    return parser.parse_args()


if __name__ == "__main__":
    cli_args = _parse_args()
    render_track(export_stems=cli_args.stems)
