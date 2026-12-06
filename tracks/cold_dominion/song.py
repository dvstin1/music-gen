# SPDX-License-Identifier: CC-BY-SA-4.0
# Copyright 2026 Dustin Massop
"""Cold Dominion: 156-bar (~04:31) 138 BPM D Phrygian/Locrian dark phonk renderer."""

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
)
from synth import (
    bus_soft_clip,
    compute_sidechain_envelope,
    effect_beat_repeat,
    effect_tape_stop,
    lowpass_sweep,
    make_stereo_buffer,
    mix_into,
    soft_clip,
    stereo_reverb_swell,
    stereo_width_sculpt,
)
from tracks.cold_dominion.config import (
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
from tracks.cold_dominion.patterns import (
    chop_bass_pair_bars,
    drums_surgical_loop,
    gated_resin_pad_loop,
    make_reverse_swell_1bar,
    perc_industrial_loop,
    thin_obsidian_lead_loop,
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
    """Declarative arrangement block over 1-based inclusive bars."""

    start_bar: int
    end_bar: int
    clip: str
    gain_start: float = 1.0
    gain_end: float = 1.0
    lp_sweep: Optional[tuple[float, float]] = None


# 7 Sections spanning exact 156 bars (~271.30s / 04:31 at 138 BPM)
SECTIONS: tuple[SectionSpec, ...] = (
    SectionSpec(
        "Cold Standoff",
        1,
        16,
        (1.42, 1.44),
        "Radio LockState + 1/16 Gate",
        "cold_standoff -> calculated_pulse",
        "Sparse surgical stomp, cold Euclidean ticks, and radio-filtered 1/16 gated resin opening",
    ),
    SectionSpec(
        "Calculated Pulse",
        17,
        32,
        (1.44, 1.48),
        "Chop Bass Entry + Reverse Swell",
        "calculated_pulse -> drop_i",
        "Choppy sub & synth bass lock in under the tucked obsidian lead; Bar 32 cutout + reverse swell",
    ),
    SectionSpec(
        "Iron Restraint — Drop I",
        33,
        64,
        (1.48, 1.54),
        "16-Bar Morph Macro + Beat Repeat",
        "iron_restraint",
        "Full 32-bar dark phonk drop with razor inter-note bass gaps, 1/16->1/32 gates & Bar 48 stutter",
    ),
    SectionSpec(
        "Fractured Glass — Gated Breakdown",
        65,
        88,
        (1.42, 1.48),
        "1/16T Formant Gate + Tape Stop",
        "fractured_glass -> subzero_drop",
        "Bass drops out for 1/16T formant-morphed resin bursts & obsidian lead; Bar 88 tape stop + swell",
    ),
    SectionSpec(
        "Subzero Pressure — Drop II",
        89,
        120,
        (1.52, 1.58),
        "Heavy Snarl Bass + 1/32 Chopper",
        "subzero_pressure",
        "Maximum synthetic chop-bass snarl, 1/32 stereo-spread trance gates & Bar 104 beat repeat",
    ),
    SectionSpec(
        "Relentless Grip — Climax",
        121,
        140,
        (1.56, 1.62),
        "Peak 1.62x Drive + Full Density",
        "relentless_grip -> ash_outro",
        "Peak 1.62x sub-driven saturation, octave bass stabs, 1/32 gates & Bar 140 vinyl tape brake",
    ),
    SectionSpec(
        "Ash & Silence — Outro",
        141,
        156,
        (1.46, 1.42),
        "Progressive Strip -> Cold LPF",
        "ash_silence",
        "Controlled deconstruction peeling back bass and drums into decaying gated resin & obsidian echo",
    ),
)

ARRANGEMENT_GRID: dict[str, tuple[TrackBlock, ...]] = {
    "drums_surgical": (
        TrackBlock(1, 16, "drums_intro", 0.78, 0.96),
        TrackBlock(17, 32, "drums_pulse", 0.96, 1.00),
        TrackBlock(33, 64, "drums_drop1", 1.00, 1.00),
        TrackBlock(65, 88, "drums_breakdown", 0.88, 0.96),
        TrackBlock(89, 120, "drums_drop2", 1.00, 1.02),
        TrackBlock(121, 140, "drums_climax", 1.02, 1.04),
        TrackBlock(141, 152, "drums_outro", 0.92, 0.42, lp_sweep=(11500.0, 1400.0)),
    ),
    "perc_industrial": (
        TrackBlock(5, 16, "perc_intro", 0.72, 0.95),
        TrackBlock(17, 32, "perc_pulse", 0.94, 1.00),
        TrackBlock(33, 64, "perc_drop1", 1.00, 1.00),
        TrackBlock(65, 88, "perc_breakdown", 0.90, 0.98),
        TrackBlock(89, 120, "perc_drop2", 1.00, 1.02),
        TrackBlock(121, 140, "perc_climax", 1.02, 1.04),
        TrackBlock(141, 154, "perc_outro", 0.86, 0.26),
    ),
    "sub_chop": (
        TrackBlock(17, 31, "sub_pulse", 0.90, 0.98),
        TrackBlock(33, 63, "sub_drop1", 1.00, 1.00),
        # Bars 65-80 stripped in Fractured Glass breakdown; low pulse creeps back Bars 81-87
        TrackBlock(81, 87, "sub_pulse", 0.76, 0.94),
        TrackBlock(89, 119, "sub_drop2", 1.00, 1.02),
        TrackBlock(121, 140, "sub_climax", 1.02, 1.04),
        TrackBlock(141, 148, "sub_outro", 0.88, 0.34),
    ),
    "synth_chop_bass": (
        TrackBlock(17, 31, "mid_pulse", 0.86, 0.98),
        TrackBlock(33, 63, "mid_drop1", 0.98, 1.02),
        TrackBlock(81, 87, "mid_pulse", 0.72, 0.92),
        TrackBlock(89, 119, "mid_drop2", 1.00, 1.04),
        TrackBlock(121, 140, "mid_climax", 1.04, 1.06),
        TrackBlock(141, 148, "mid_outro", 0.84, 0.28, lp_sweep=(740.0, 260.0)),
    ),
    "thin_obsidian_lead": (
        TrackBlock(9, 16, "lead_a", 0.76, 0.92),
        TrackBlock(17, 32, "lead_a", 0.92, 0.96),
        TrackBlock(33, 64, "lead_a", 0.96, 1.00),
        TrackBlock(65, 88, "lead_b", 1.00, 1.04),
        TrackBlock(89, 120, "lead_b", 0.96, 1.00),
        TrackBlock(121, 140, "lead_b", 1.00, 1.02),
        TrackBlock(141, 156, "lead_a", 0.94, 0.22, lp_sweep=(3200.0, 780.0)),
    ),
    "gated_resin_pad": (
        TrackBlock(1, 16, "pad_intro", 0.78, 0.98),
        TrackBlock(17, 32, "pad_gate16", 0.92, 1.00),
        TrackBlock(33, 48, "pad_gate16", 0.96, 1.00),
        TrackBlock(49, 64, "pad_gate32", 1.00, 1.04),
        TrackBlock(65, 88, "pad_breakdown", 0.96, 1.06),
        TrackBlock(89, 120, "pad_gate32", 1.00, 1.04),
        TrackBlock(121, 140, "pad_gate32", 1.04, 1.06),
        TrackBlock(141, 156, "pad_outro", 0.90, 0.18, lp_sweep=(3400.0, 520.0)),
    ),
}

# Mix balance: thin_obsidian_lead intentionally ~-7 dB (~0.44x) below lead drums/bass
TRACK_MIX_GAINS: dict[str, float] = {
    "drums_surgical": 1.04,
    "perc_industrial": 0.76,
    "sub_chop": 1.00,
    "synth_chop_bass": 0.96,
    "thin_obsidian_lead": 0.45,
    "gated_resin_pad": 0.68,
}

# Structural pre-impact cutouts (1-based bar, beat_0based_start, beat_0based_end, kind)
STRUCTURAL_CUTOUTS: tuple[tuple[int, float, float, str], ...] = (
    (32, 2.0, 4.0, "pre_drop1_reverse_swell"),
    (64, 2.5, 4.0, "pre_breakdown_breath"),
    (88, 2.0, 4.0, "pre_drop2_tape_stop_swell"),
    (120, 2.5, 4.0, "pre_climax_dead_cut"),
)

TURNAROUND_BARS: tuple[tuple[int, str], ...] = (
    (32, "reverse_swell_into_drop1"),
    (48, "effect_beat_repeat_16th"),
    (64, "breakdown_cut_entry"),
    (88, "effect_tape_stop_and_reverse_swell"),
    (104, "effect_beat_repeat_16th"),
    (120, "pre_climax_dead_cut"),
    (132, "effect_beat_repeat_16th"),
    (140, "effect_tape_stop_into_outro"),
)

KNOB_AUTOMATIONS: tuple[dict, ...] = (
    {
        "name": "Cold Standoff Radio Open",
        "start_bar": 1,
        "end_bar": 16,
        "target": "gated_resin_pad",
        "range": "radio -> full + 1/16 gate",
    },
    {
        "name": "Drop I Chop-Bass Morph Macro",
        "start_bar": 33,
        "end_bar": 64,
        "target": "synth_chop_bass",
        "range": "380 -> 740 Hz | 2.0 -> 3.1x drive",
    },
    {
        "name": "Fractured Glass Formant + Reverb Swell",
        "start_bar": 65,
        "end_bar": 88,
        "target": "gated_resin_pad",
        "range": "oo -> glass 1/16T + 38% reverb",
    },
    {
        "name": "Subzero Pressure 1/32 Gate & Snarl",
        "start_bar": 89,
        "end_bar": 120,
        "target": "synth_chop_bass",
        "range": "1.52 -> 1.58x bus drive + 1/32 chop",
    },
    {
        "name": "Relentless Grip Peak Saturation",
        "start_bar": 121,
        "end_bar": 140,
        "target": "sub_chop + synth_chop_bass",
        "range": "1.56 -> 1.62x bus_soft_clip",
    },
    {
        "name": "Ash & Silence Outro LPF",
        "start_bar": 141,
        "end_bar": 156,
        "target": "master",
        "range": "3.4k -> 520 Hz",
    },
)


def section_for_bar(bar_number: int) -> SectionSpec:
    """Return the SectionSpec containing 1-based bar_number."""
    for sec in SECTIONS:
        if sec.start_bar <= bar_number <= sec.end_bar:
            return sec
    return SECTIONS[-1]


def build_bass_drive_curve() -> np.ndarray:
    """Build exact per-sample bus_soft_clip drive curve spanning [1.42, 1.62]."""
    curve = np.full(TOTAL_SAMPLES, 1.44, dtype=np.float32)
    for sec in SECTIONS:
        s0 = bar_to_sample(sec.start_bar - 1)
        s1 = bar_to_sample(sec.end_bar)
        if s1 > s0:
            curve[s0:s1] = np.linspace(
                sec.drive_range[0], sec.drive_range[1], s1 - s0, dtype=np.float32
            )
    return curve


def _place_block(dest: np.ndarray, clip: np.ndarray, blk: TrackBlock) -> None:
    """Tile a stereo clip cleanly across blk.start_bar..blk.end_bar with smooth boundary fades."""
    s0 = bar_to_sample(blk.start_bar - 1)
    s1 = bar_to_sample(blk.end_bar)
    seg_len = max(0, s1 - s0)
    if seg_len == 0 or clip.shape[0] == 0:
        return

    reps = (seg_len + clip.shape[0] - 1) // clip.shape[0]
    tiled = np.tile(clip, (reps, 1))[:seg_len].copy()

    if blk.lp_sweep is not None:
        tiled = lowpass_sweep(
            tiled, blk.lp_sweep[0], blk.lp_sweep[1], order=3, sample_rate=SAMPLE_RATE
        )

    if abs(blk.gain_start - blk.gain_end) > 1e-4:
        gain_env = np.linspace(blk.gain_start, blk.gain_end, seg_len, dtype=np.float32)[
            :, np.newaxis
        ]
        tiled *= gain_env
    else:
        tiled *= np.float32(blk.gain_start)

    fade_n = min(seg_len // 8, int(0.008 * SAMPLE_RATE))
    if fade_n > 2:
        ramp = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, fade_n, dtype=np.float32)))
        tiled[:fade_n] *= ramp[:, np.newaxis]
        tiled[-fade_n:] *= ramp[::-1, np.newaxis]

    dest[s0:s1] += tiled


def _apply_dead_cutout(buf: np.ndarray, s0: int, s1: int) -> None:
    """Mute [s0, s1) cleanly to exact 0.0 with 3 ms Hann edges."""
    n = buf.shape[0]
    c0 = max(0, min(n, int(s0)))
    c1 = max(c0, min(n, int(s1)))
    if c1 <= c0:
        return
    fade_n = max(4, int(round(0.003 * SAMPLE_RATE)))
    pre = min(c0, fade_n)
    if pre >= 2:
        ramp_dn = 0.5 * (1.0 + np.cos(np.linspace(0.0, np.pi, pre, dtype=np.float32)))
        buf[c0 - pre : c0] *= ramp_dn[:, np.newaxis]
    buf[c0:c1] = 0.0
    post = min(n - c1, fade_n)
    if post >= 2:
        ramp_up = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, post, dtype=np.float32)))
        buf[c1 : c1 + post] *= ramp_up[:, np.newaxis]


def _apply_beat_repeat_bar(
    tracks: dict[str, np.ndarray],
    bar_num: int,
    target_names: tuple[str, ...] = ("drums_surgical", "perc_industrial", "gated_resin_pad"),
) -> None:
    """Apply a crisp 16th-note beat-repeat stutter on the final 2 beats of bar_num."""
    b_start = bar_to_sample(bar_num - 1)
    b_end = bar_to_sample(bar_num)
    r_start = b_start + (b_end - b_start) // 2
    rep_len = max(64, SAMPLES_PER_BEAT // 4)
    for t_name in target_names:
        seg = tracks[t_name][r_start:b_end]
        if seg.shape[0] > rep_len:
            tracks[t_name][r_start:b_end] = effect_beat_repeat(
                seg,
                repeat_samples=rep_len,
                num_repeats=8,
                filter_rise=True,
                sample_rate=SAMPLE_RATE,
            )[: seg.shape[0]]


def build_arrangement_map() -> dict:
    """Build full 156-bar timestamp, section & telemetry map for player.py & visualizer."""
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

    cutouts_meta = [
        {
            "start_bar": b_num,
            "end_bar": b_num,
            "start_sec": round(
                (bar_to_sample(b_num - 1) + int(round(b0 * SAMPLES_PER_BEAT))) / float(SAMPLE_RATE),
                4,
            ),
            "end_sec": round(
                (bar_to_sample(b_num - 1) + int(round(b1 * SAMPLES_PER_BEAT))) / float(SAMPLE_RATE),
                4,
            ),
            "kind": kind,
        }
        for b_num, b0, b1, kind in STRUCTURAL_CUTOUTS
    ]

    turnarounds_meta = [{"bar": b_num, "kind": kind} for b_num, kind in TURNAROUND_BARS]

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
                f_mid = 0.5 * (f0 + f1)
                g0 = blk.gain_start + (blk.gain_end - blk.gain_start) * f0
                g1 = blk.gain_start + (blk.gain_end - blk.gain_start) * f1
                g_mid = blk.gain_start + (blk.gain_end - blk.gain_start) * f_mid
                lp_hz = None
                if blk.lp_sweep is not None:
                    c0, c1 = blk.lp_sweep
                    lp_hz = round(c0 * ((c1 / c0) ** f_mid), 1)
                track_states[t_name] = {
                    "active": True,
                    "clip": blk.clip,
                    "gain": round(g_mid, 3),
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
        "bpm_display": f"{BPM} BPM (Dark Phonk)",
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
        "sections": sections_meta,
        "knob_automations": list(KNOB_AUTOMATIONS),
        "cutouts": cutouts_meta,
        "turnarounds": turnarounds_meta,
        "bars": bars_meta,
    }


def print_summary_table(arrangement_map: dict) -> None:
    """Print the 7-section arrangement summary table."""
    print()
    print("=" * 100)
    print(
        f"  COLD DOMINION — {BPM} BPM | {ROOT_NOTE} Phrygian/Locrian | "
        f"{TOTAL_BARS} Bars | {arrangement_map['duration_seconds']:.2f}s "
        f"({arrangement_map['duration_formatted']})"
    )
    print("=" * 100)
    print(f"  {'SECTION':<36} {'BARS':<9} {'TIME SPAN':<17} KNOB FOCUS")
    print("-" * 100)
    for sec in arrangement_map["sections"]:
        span = f"{sec['start_bar']:>3d}-{sec['end_bar']:<3d}"
        tspan = f"{sec['start_time']} - {sec['end_time']}"
        print(f"  {sec['name']:<36} {span:<9} {tspan:<17} {sec['knob_focus']}")
    print("=" * 100)
    print()


def render_track(  # pylint: disable=too-many-locals,too-many-statements
    output_dir: Path = OUTPUT_DIR,
    export_stems: bool = False,
    quiet: bool = False,
) -> dict:
    """Render the full 156-bar (~04:31) Cold Dominion dark phonk track to OGG."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if not quiet:
        print(
            f"Rendering {TRACK_TITLE} ({TOTAL_BARS} bars / {TOTAL_DURATION_SECONDS:.2f}s @ {BPM} BPM)..."
        )

    # 1) Build clip library across all 6 layers
    if not quiet:
        print("  [1/6] Surgical drums & industrial percussion (Euclidean ticks + choked hats)...")
    d_intro, sc_intro = drums_surgical_loop(4, mode="intro", seed=8101)
    d_pulse, sc_pulse = drums_surgical_loop(4, mode="pulse", seed=8102)
    d_drop1, sc_drop1 = drums_surgical_loop(4, mode="drop1", seed=8103)
    d_break, sc_break = drums_surgical_loop(4, mode="breakdown", seed=8104)
    d_drop2, sc_drop2 = drums_surgical_loop(4, mode="drop2", seed=8105)
    d_climax, sc_climax = drums_surgical_loop(4, mode="climax", seed=8106)
    d_outro, sc_outro = drums_surgical_loop(4, mode="outro", seed=8107)

    if not quiet:
        print("  [2/6] ChopBassSequencer + EnvelopeMorphMacro (mono <115 Hz sub + 120-750 Hz chop)...")
    sub_pulse, mid_pulse = chop_bass_pair_bars(bars=8, mode="pulse", macro_shape="ramp", seed=8301)
    sub_drop1, mid_drop1 = chop_bass_pair_bars(bars=16, mode="drop1", macro_shape="tension", seed=8302)
    sub_drop2, mid_drop2 = chop_bass_pair_bars(bars=16, mode="drop2", macro_shape="pulse", seed=8303)
    sub_climax, mid_climax = chop_bass_pair_bars(bars=12, mode="climax", macro_shape="tension", seed=8304)
    sub_outro, mid_outro = chop_bass_pair_bars(bars=8, mode="outro", macro_shape="decay", seed=8305)

    if not quiet:
        print("  [3/6] Thin obsidian morphing lead + formant-morphed trance-gated resin pads...")
    clip_lib: dict[str, np.ndarray] = {
        "drums_intro": d_intro,
        "drums_pulse": d_pulse,
        "drums_drop1": d_drop1,
        "drums_breakdown": d_break,
        "drums_drop2": d_drop2,
        "drums_climax": d_climax,
        "drums_outro": d_outro,
        "perc_intro": perc_industrial_loop(4, mode="intro", seed=8201),
        "perc_pulse": perc_industrial_loop(4, mode="pulse", seed=8202),
        "perc_drop1": perc_industrial_loop(4, mode="drop1", seed=8203),
        "perc_breakdown": perc_industrial_loop(4, mode="breakdown", seed=8204),
        "perc_drop2": perc_industrial_loop(4, mode="drop2", seed=8205),
        "perc_climax": perc_industrial_loop(4, mode="climax", seed=8206),
        "perc_outro": perc_industrial_loop(4, mode="outro", seed=8207),
        "sub_pulse": sub_pulse,
        "sub_drop1": sub_drop1,
        "sub_drop2": sub_drop2,
        "sub_climax": sub_climax,
        "sub_outro": sub_outro,
        "mid_pulse": mid_pulse,
        "mid_drop1": mid_drop1,
        "mid_drop2": mid_drop2,
        "mid_climax": mid_climax,
        "mid_outro": mid_outro,
        "lead_a": thin_obsidian_lead_loop(8, variant="a", seed=8401),
        "lead_b": thin_obsidian_lead_loop(8, variant="b", seed=8402),
        "pad_intro": gated_resin_pad_loop(8, mode="intro", seed=8501),
        "pad_gate16": gated_resin_pad_loop(8, mode="gate16", seed=8502),
        "pad_gate32": gated_resin_pad_loop(8, mode="gate32", seed=8503),
        "pad_breakdown": gated_resin_pad_loop(8, mode="breakdown", seed=8504),
        "pad_outro": gated_resin_pad_loop(8, mode="outro", seed=8505),
    }

    sc_clips: dict[str, np.ndarray] = {
        "drums_intro": sc_intro,
        "drums_pulse": sc_pulse,
        "drums_drop1": sc_drop1,
        "drums_breakdown": sc_break,
        "drums_drop2": sc_drop2,
        "drums_climax": sc_climax,
        "drums_outro": sc_outro,
    }

    # 2) Assemble 156-bar timeline buffers
    tracks: dict[str, np.ndarray] = {name: make_stereo_buffer(TOTAL_SAMPLES) for name in TRACK_NAMES}
    sc_trigger = make_stereo_buffer(TOTAL_SAMPLES)

    for t_name in TRACK_NAMES:
        for blk in ARRANGEMENT_GRID[t_name]:
            _place_block(tracks[t_name], clip_lib[blk.clip], blk)
            if t_name == "drums_surgical":
                _place_block(sc_trigger, sc_clips[blk.clip], blk)

    # 3) Perform FX: LockState radio intro, breakdown reverb swell, reverse swells, beat-repeat & tape-stop
    if not quiet:
        print("  [4/6] Applying LockState scene morphs, reverse swells, beat-repeat & tape-stop FX...")

    # Intro Bars 1-16: Cold radio speaker flavor opening into razor clarity on gated_resin_pad
    s_i0, s_i1 = bar_to_sample(0), bar_to_sample(16)
    st_radio = LockState("cold_radio", {"gated_resin_pad": 0.90}, lpf_hz=2600.0, speaker_mode="radio")
    st_open = LockState("cold_open", {"gated_resin_pad": 1.00}, lpf_hz=18000.0, speaker_mode=None)
    tracks["gated_resin_pad"][s_i0:s_i1] = apply_state_morph(
        tracks, st_radio, st_open, s_i0, s_i1, curve="cosine", bus_tracks=("gated_resin_pad",)
    )

    # Breakdown Bars 65-88: Atmospheric stereo reverb bloom on gated_resin_pad & thin_obsidian_lead
    s_bd0, s_bd1 = bar_to_sample(64), bar_to_sample(88)
    bd_wet = np.linspace(0.18, 0.42, s_bd1 - s_bd0, dtype=np.float32)
    tracks["gated_resin_pad"][s_bd0:s_bd1] = stereo_reverb_swell(
        tracks["gated_resin_pad"][s_bd0:s_bd1], wet_curve=bd_wet, feedback=0.78, damp=0.44
    )
    tracks["thin_obsidian_lead"][s_bd0:s_bd1] = stereo_reverb_swell(
        tracks["thin_obsidian_lead"][s_bd0:s_bd1], wet_curve=bd_wet * np.float32(0.75), feedback=0.76
    )

    # Beat-repeat stutters on Bars 48, 104, 132
    for rep_bar in (48, 104, 132):
        _apply_beat_repeat_bar(tracks, rep_bar)

    # Vinyl tape-stop brakes at Bar 88 (into Drop II) and Bar 140 (into Outro)
    for stop_bar, stop_beats in ((88, 1.5), (140, 2.0)):
        sb0, sb1 = bar_to_sample(stop_bar - 1), bar_to_sample(stop_bar)
        for t_name in ("drums_surgical", "perc_industrial", "gated_resin_pad", "synth_chop_bass"):
            tracks[t_name][sb0:sb1] = effect_tape_stop(
                tracks[t_name][sb0:sb1], stop_beats=stop_beats, bpm=float(BPM), curve=2.3
            )

    # Structural dead cutouts + reverse swells on Bars 32 & 88
    swell_1bar = make_reverse_swell_1bar()
    for b_num, beat_s, beat_e, kind in STRUCTURAL_CUTOUTS:
        c0 = bar_to_sample(b_num - 1) + int(round(beat_s * SAMPLES_PER_BEAT))
        c1 = bar_to_sample(b_num - 1) + int(round(beat_e * SAMPLES_PER_BEAT))
        for t_name in ("sub_chop", "synth_chop_bass", "drums_surgical"):
            _apply_dead_cutout(tracks[t_name], c0, c1)
        _apply_dead_cutout(sc_trigger, c0, c1)
        if "reverse_swell" in kind:
            mix_into(tracks["gated_resin_pad"], swell_1bar, bar_to_sample(b_num - 1), gain=0.92)

    # 4) Tight kick/snare sidechain ducking on bass & gated pad
    if not quiet:
        print("  [5/6] Sidechain ducking, sub-driven bus_soft_clip & stereo_width_sculpt...")
    sc_sub = compute_sidechain_envelope(sc_trigger, duck_depth=0.58, release_ms=85.0)
    sc_mid = compute_sidechain_envelope(sc_trigger, duck_depth=0.52, release_ms=92.0)
    sc_pad = compute_sidechain_envelope(sc_trigger, duck_depth=0.46, release_ms=100.0)
    sc_lead = compute_sidechain_envelope(sc_trigger, duck_depth=0.22, release_ms=105.0)

    tracks["sub_chop"] *= sc_sub[:, np.newaxis]
    tracks["synth_chop_bass"] *= sc_mid[:, np.newaxis]
    tracks["gated_resin_pad"] *= sc_pad[:, np.newaxis]
    tracks["thin_obsidian_lead"] *= sc_lead[:, np.newaxis]

    # Re-guarantee pure mono sub_chop (<115 Hz) & sculpt stereo width on synth_chop_bass + gated_resin_pad
    sub_mono_avg = (0.5 * (tracks["sub_chop"][:, 0] + tracks["sub_chop"][:, 1])).astype(np.float32)
    tracks["sub_chop"][:, 0] = sub_mono_avg
    tracks["sub_chop"][:, 1] = sub_mono_avg

    tracks["synth_chop_bass"] = stereo_width_sculpt(
        tracks["synth_chop_bass"], sub_mono_hz=120.0, mid_width=1.18, high_width=1.32
    )
    tracks["gated_resin_pad"] = stereo_width_sculpt(
        tracks["gated_resin_pad"], sub_mono_hz=160.0, mid_width=1.24, high_width=1.42
    )

    # 5) Sub-driven bus_soft_clip (sub_gain=1.46, mid_gain=0.52, drive=1.42..1.62)
    bass_drive = build_bass_drive_curve()
    sub_weighted = tracks["sub_chop"] * np.float32(TRACK_MIX_GAINS["sub_chop"])
    mid_weighted = tracks["synth_chop_bass"] * np.float32(TRACK_MIX_GAINS["synth_chop_bass"])
    combined_bass = bus_soft_clip(
        sub_weighted,
        mid_weighted,
        sub_gain=1.46,
        mid_gain=0.52,
        drive=bass_drive,
    )
    combined_bass = stereo_width_sculpt(
        combined_bass, sub_mono_hz=115.0, mid_width=1.16, high_width=1.24
    )

    upper_mix = (
        tracks["drums_surgical"] * np.float32(TRACK_MIX_GAINS["drums_surgical"])
        + tracks["perc_industrial"] * np.float32(TRACK_MIX_GAINS["perc_industrial"])
        + tracks["thin_obsidian_lead"] * np.float32(TRACK_MIX_GAINS["thin_obsidian_lead"])
        + tracks["gated_resin_pad"] * np.float32(TRACK_MIX_GAINS["gated_resin_pad"])
    ).astype(np.float32)

    master_raw = (combined_bass * np.float32(0.84) + upper_mix * np.float32(0.86)).astype(np.float32)
    master_glued = soft_clip(master_raw * np.float32(0.68), drive=1.34)
    master_glued = stereo_width_sculpt(
        master_glued, sub_mono_hz=115.0, mid_width=1.08, high_width=1.18
    )

    # Clean 1.5s closing fade to silence at track end
    end_fade = min(TOTAL_SAMPLES // 12, int(1.5 * SAMPLE_RATE))
    if end_fade > 2:
        fade_curve = 0.5 * (1.0 + np.cos(np.linspace(0.0, np.pi, end_fade, dtype=np.float32)))
        master_glued[-end_fade:] *= fade_curve[:, np.newaxis]

    peak = float(np.max(np.abs(master_glued)))
    target_peak = 10.0 ** (-0.7 / 20.0)
    norm_scale = target_peak / peak if peak > 1e-9 else 1.0
    master_audio = (master_glued * np.float32(norm_scale)).astype(np.float32)

    # 6) Export master.ogg, optional stems (+ combined stem_bass.ogg), and arrangement_map.json
    if not quiet:
        print("  [6/6] Writing master.ogg, stems & arrangement_map.json...")
    master_path = output_dir / MASTER_OGG_PATH.name
    map_path = output_dir / ARRANGEMENT_MAP_PATH.name
    write_ogg(master_path, master_audio, sample_rate=SAMPLE_RATE)
    if not quiet:
        print(f"Wrote master OGG: {master_path}")

    if export_stems:
        stem_scale = np.float32(0.68 * norm_scale)
        for t_name in TRACK_NAMES:
            stem_path = output_dir / f"stem_{t_name}.ogg"
            stem_audio = tracks[t_name] * np.float32(TRACK_MIX_GAINS[t_name]) * stem_scale
            if float(np.max(np.abs(stem_audio))) > 0.98:
                stem_audio = soft_clip(stem_audio, drive=1.10) * np.float32(0.95)
            write_ogg(stem_path, stem_audio, sample_rate=SAMPLE_RATE)
            if not quiet:
                print(f"Wrote stem OGG:   {stem_path}")

        # Combined bass stem (sub_chop + synth_chop_bass through bus_soft_clip) for visualizer
        bass_stem_path = output_dir / "stem_bass.ogg"
        bass_stem = combined_bass * np.float32(0.84) * stem_scale
        if float(np.max(np.abs(bass_stem))) > 0.98:
            bass_stem = soft_clip(bass_stem, drive=1.10) * np.float32(0.95)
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
        description="Render the 156-bar (~04:31) 138 BPM Cold Dominion dark phonk track."
    )
    parser.add_argument(
        "--stems",
        action="store_true",
        help="Also export individual stems + combined stem_bass.ogg.",
    )
    return parser.parse_args()


def main() -> None:
    """CLI entrypoint when running tracks/cold_dominion/song.py directly."""
    args = _parse_args()
    render_track(output_dir=OUTPUT_DIR, export_stems=args.stems, quiet=False)


if __name__ == "__main__":
    main()
