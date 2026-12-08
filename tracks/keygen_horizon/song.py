# SPDX-License-Identifier: CC-BY-SA-4.0
# Copyright 2026 Dustin Massop
"""Keygen Horizon: 68-bar (~01:47) 152 BPM F# Minor/Dorian late-90s cracktro renderer."""
# pylint: disable=line-too-long,too-many-branches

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
    compute_sidechain_envelope,
    effect_beat_repeat,
    lowpass_sweep,
    make_stereo_buffer,
    soft_clip,
    stereo_width_sculpt,
)
from tracks.keygen_horizon.config import (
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
from tracks.keygen_horizon.patterns import (
    BREAKDOWN_BELL_8BAR,
    CLIMAX_FINALE_8BAR,
    COPPER_RETURN_12BAR,
    MAIN_LEAD_8BAR,
    OVERDRIVE_LEAD_8BAR,
    bass_tracker_bounce_loop,
    collect_arrangement_note_events,
    counter_chip_arp_loop,
    drums_tracker_loop,
    lead_opl_fm_loop,
    orch_stab_hits_loop,
    pad_democrystal_loop,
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


# 5 Sections spanning exact 68 bars (~107.36s / 01:47 at 152 BPM)
SECTIONS: tuple[SectionSpec, ...] = (
    SectionSpec(
        "Cracktro Launch",
        1,
        16,
        (1.16, 1.22),
        "Full-Speed Bar 1 Launch + OPL3 Lead",
        "cracktro_launch",
        "Immediate 152 BPM launch with tracker breakbeats, octave FM/NES bass, OPL3 lead & orch stabs",
    ),
    SectionSpec(
        "Keygen Overdrive",
        17,
        32,
        (1.22, 1.28),
        "12.5% Pulse + OPL3 Octave Lift & E92 Retrigs",
        "square_takeover -> spiral_peel",
        "High-register keygen overdrive hook, syncopated 11025 Hz orch stabs & 50 Hz 0xy chord blurs",
    ),
    SectionSpec(
        "Tracker Arp Breakdown",
        33,
        48,
        (1.08, 1.18),
        "50 Hz 0xy Blurs + 16th Shaker & Snare Rush",
        "square_takeover -> copper_wave",
        "Heavy kicks drop for 50 Hz 0xy arps, ghost rolls, crystal OPL bells & Bars 47-48 snare build",
    ),
    SectionSpec(
        "Copper-Wave Return",
        49,
        60,
        (1.24, 1.30),
        "Sliced Break Chops + 3xx Glide Bass",
        "square_takeover -> spiral_return",
        "Full-energy return trading soaring OPL3/pulse phrases with sliced breakbeat turnarounds",
    ),
    SectionSpec(
        "Final Scene Climax & Cadence",
        61,
        68,
        (1.30, 1.34),
        "All 6 Layers Max Drive -> Bar 68 F# Cadence",
        "square_takeover -> final_climax",
        "Peak late-90s demoscene climax soaring to F#6 with E92 retrigs & decisive Bar 68 cadence",
    ),
)

ARRANGEMENT_GRID: dict[str, tuple[TrackBlock, ...]] = {
    "drums_tracker": (
        TrackBlock(1, 16, "drums_launch", 1.00, 1.02),
        TrackBlock(17, 32, "drums_overdrive", 1.02, 1.06),
        TrackBlock(33, 40, "drums_breakdown", 0.90, 0.94),
        TrackBlock(41, 48, "drums_bd_build", 0.94, 1.08),
        TrackBlock(49, 60, "drums_copper", 1.04, 1.08),
        TrackBlock(61, 68, "drums_climax", 1.06, 1.10),
    ),
    "bass_tracker_bounce": (
        TrackBlock(1, 16, "bass_launch", 1.00, 1.02),
        TrackBlock(17, 32, "bass_overdrive", 1.02, 1.06),
        TrackBlock(33, 40, "bass_breakdown", 0.86, 0.92),
        TrackBlock(41, 48, "bass_bd_build", 0.92, 1.02),
        TrackBlock(49, 60, "bass_copper", 1.04, 1.06),
        TrackBlock(61, 68, "bass_climax", 1.06, 1.08),
    ),
    "lead_opl_fm": (
        TrackBlock(1, 16, "lead_launch", 1.00, 1.02),
        TrackBlock(17, 32, "lead_overdrive", 1.04, 1.06),
        TrackBlock(33, 40, "lead_breakdown", 0.86, 0.94),
        TrackBlock(41, 48, "lead_breakdown", 0.94, 1.06),
        TrackBlock(49, 60, "lead_copper", 1.04, 1.08),
        TrackBlock(61, 68, "lead_climax", 1.08, 1.12),
    ),
    "counter_chip_arp": (
        TrackBlock(1, 16, "arp_launch", 0.86, 0.94),
        TrackBlock(17, 32, "arp_overdrive", 0.96, 1.04),
        TrackBlock(33, 40, "arp_breakdown", 1.04, 1.10),
        TrackBlock(41, 48, "arp_bd_build", 1.04, 1.12),
        TrackBlock(49, 60, "arp_copper", 1.00, 1.06),
        TrackBlock(61, 68, "arp_climax", 1.06, 1.10),
    ),
    "orch_stab_hits": (
        TrackBlock(1, 16, "orch_launch", 0.96, 1.00),
        TrackBlock(17, 32, "orch_overdrive", 1.00, 1.06),
        TrackBlock(33, 40, "orch_breakdown", 0.80, 0.86),
        TrackBlock(41, 48, "orch_bd_build", 0.88, 1.02),
        TrackBlock(49, 60, "orch_copper", 1.02, 1.08),
        TrackBlock(61, 68, "orch_climax", 1.06, 1.12),
    ),
    "pad_democrystal": (
        TrackBlock(9, 16, "pad_launch", 0.78, 0.92),
        TrackBlock(17, 32, "pad_overdrive", 0.92, 1.00),
        TrackBlock(33, 40, "pad_breakdown", 0.96, 1.10),
        TrackBlock(41, 48, "pad_bd_build", 1.04, 1.14),
        TrackBlock(49, 60, "pad_copper", 0.98, 1.04),
        TrackBlock(61, 68, "pad_climax", 1.04, 1.00),
    ),
}

TRACK_MIX_GAINS: dict[str, float] = {
    "drums_tracker": 1.00,
    "bass_tracker_bounce": 0.98,
    "lead_opl_fm": 0.94,
    "counter_chip_arp": 0.72,
    "orch_stab_hits": 0.80,
    "pad_democrystal": 0.44,
}

STRUCTURAL_CUTOUTS: tuple[tuple[int, float, float, str], ...] = (
    (32, 3.0, 4.0, "breakdown_entry_cutout"),
    (48, 3.0, 4.0, "pre_copper_wave_lift"),
)

TURNAROUND_BARS: tuple[tuple[int, str], ...] = (
    (16, "square_takeover_beat_repeat"),
    (32, "tracker_breakdown_drop"),
    (48, "snare_rush_to_copper_wave"),
    (60, "climax_retrigger_launch"),
    (68, "final_scene_fsharp_cadence"),
)

KNOB_AUTOMATIONS: tuple[dict, ...] = (
    {
        "name": "Cracktro Launch",
        "start_bar": 1,
        "end_bar": 16,
        "target": "lead_opl_fm + bass_tracker_bounce + orch_stab_hits",
        "range": "152 BPM instant Bar 1 launch | 11025 Hz ZOH stabs",
    },
    {
        "name": "Keygen Overdrive",
        "start_bar": 17,
        "end_bar": 32,
        "target": "lead_opl_fm + counter_chip_arp",
        "range": "12.5% pulse + OPL3 octave soar & E92 retriggers",
    },
    {
        "name": "Tracker Arp Breakdown Morph",
        "start_bar": 33,
        "end_bar": 48,
        "target": "counter_chip_arp + pad_democrystal + drums_tracker",
        "range": "50 Hz 0xy arps + LockState shimmer -> Bars 47-48 snare rush",
    },
    {
        "name": "Copper-Wave Return",
        "start_bar": 49,
        "end_bar": 60,
        "target": "drums_tracker + bass_tracker_bounce + lead_opl_fm",
        "range": "Pitched break chops + 3xx portamento bounce",
    },
    {
        "name": "Final Scene Climax & Cadence",
        "start_bar": 61,
        "end_bar": 68,
        "target": "all_voices",
        "range": "All 6 layers peak drive -> Bar 68 F#6 + orch cadence",
    },
)


def section_for_bar(bar_number: int) -> SectionSpec:
    """Return the SectionSpec containing 1-based bar_number."""
    for sec in SECTIONS:
        if sec.start_bar <= bar_number <= sec.end_bar:
            return sec
    return SECTIONS[-1]


def _place_block(dest: np.ndarray, clip: np.ndarray, blk: TrackBlock) -> None:
    """Tile a stereo clip cleanly across blk.start_bar..blk.end_bar with micro-fades."""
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

    fade_n = min(seg_len // 12, int(0.004 * SAMPLE_RATE))
    if fade_n > 2:
        ramp = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, fade_n, dtype=np.float32)))
        if blk.start_bar > 1:
            tiled[:fade_n] *= ramp[:, np.newaxis]
        tiled[-fade_n:] *= ramp[::-1, np.newaxis]

    dest[s0:s1] += tiled


def _apply_beat_repeat_bar(
    tracks: dict[str, np.ndarray],
    bar_num: int,
    target_names: tuple[str, ...] = ("drums_tracker", "counter_chip_arp"),
    beats_span: float = 1.0,
) -> None:
    """Apply crisp 16th-note effect_beat_repeat stutter on the end of bar_num."""
    b_start = bar_to_sample(bar_num - 1)
    b_end = bar_to_sample(bar_num)
    span_samples = min(b_end - b_start, int(round(beats_span * SAMPLES_PER_BEAT)))
    r_start = b_end - span_samples
    rep_len = max(64, SAMPLES_PER_BEAT // 4)
    num_reps = max(2, int(round(span_samples / float(rep_len))))
    for t_name in target_names:
        seg = tracks[t_name][r_start:b_end]
        if seg.shape[0] > rep_len:
            tracks[t_name][r_start:b_end] = effect_beat_repeat(
                seg,
                repeat_samples=rep_len,
                num_repeats=num_reps,
                filter_rise=True,
                sample_rate=SAMPLE_RATE,
            )[: seg.shape[0]]


def build_arrangement_map() -> dict:  # pylint: disable=too-many-locals
    """Build full 68-bar timestamp, section, note_events & telemetry map."""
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

    note_events = collect_arrangement_note_events()

    return {
        "track_name": TRACK_ID,
        "title": TRACK_TITLE,
        "audio_file": MASTER_OGG_PATH.name,
        "unit_label": "BAR",
        "bpm_display": f"{BPM} BPM (Late-90s Cracktro)",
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
        "note_events": note_events,
        "bars": bars_meta,
    }


def print_summary_table(arrangement_map: dict) -> None:
    """Print the 5-section Keygen Horizon arrangement summary table."""
    print()
    print("=" * 108)
    print(
        f"  KEYGEN HORIZON — {BPM} BPM | {ROOT_NOTE} Minor/Dorian | "
        f"{TOTAL_BARS} Bars | {arrangement_map['duration_seconds']:.2f}s "
        f"({arrangement_map['duration_formatted']})"
    )
    print("=" * 108)
    print(f"  {'SECTION':<36} {'BARS':<9} {'TIME SPAN':<17} KNOB FOCUS")
    print("-" * 108)
    for sec in arrangement_map["sections"]:
        span = f"{sec['start_bar']:>3d}-{sec['end_bar']:<3d}"
        tspan = f"{sec['start_time']} - {sec['end_time']}"
        print(f"  {sec['name']:<36} {span:<9} {tspan:<17} {sec['knob_focus']}")
    print("=" * 108)
    print()


def render_track(  # pylint: disable=too-many-locals,too-many-statements
    output_dir: Path = OUTPUT_DIR,
    export_stems: bool = False,
    quiet: bool = False,
) -> dict:
    """Render the full 68-bar (~01:47) Keygen Horizon track to OGG Vorbis."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if not quiet:
        print(
            f"Rendering {TRACK_TITLE} ({TOTAL_BARS} bars / {TOTAL_DURATION_SECONDS:.2f}s @ {BPM} BPM)..."
        )

    # 1) Build clip library across all 6 tracker layers
    if not quiet:
        print("  [1/6] Pitched-up tracker breakbeat drums & 16th shaker/ghost rolls...")
    d_launch, sc_launch = drums_tracker_loop(8, mode="launch", seed=8601)
    d_over, sc_over = drums_tracker_loop(8, mode="overdrive", seed=8602)
    d_bd, sc_bd = drums_tracker_loop(8, mode="breakdown", seed=8603)
    d_bd_build, sc_bd_build = drums_tracker_loop(8, mode="breakdown_build", seed=8604)
    d_copper, sc_copper = drums_tracker_loop(12, mode="copper_return", seed=8605)
    d_climax, sc_climax = drums_tracker_loop(8, mode="climax", seed=8606)

    if not quiet:
        print("  [2/6] Octave-jumping NES triangle + FM bass hybrid w/ 3xx glides...")
    b_launch = bass_tracker_bounce_loop(8, mode="launch", start_bar=1, seed=8701)
    b_over = bass_tracker_bounce_loop(8, mode="overdrive", start_bar=17, seed=8702)
    b_bd = bass_tracker_bounce_loop(8, mode="breakdown", start_bar=33, seed=8703)
    b_bd_build = bass_tracker_bounce_loop(8, mode="launch", start_bar=41, seed=8704)
    b_copper = bass_tracker_bounce_loop(12, mode="copper_return", start_bar=49, seed=8705)
    b_climax = bass_tracker_bounce_loop(8, mode="climax", start_bar=61, seed=8706)

    if not quiet:
        print("  [3/6] Soaring OPL3 FM + pulse lead, 50 Hz 0xy arps, orch stabs & crystal pad...")
    l_launch = lead_opl_fm_loop(MAIN_LEAD_8BAR, bars=8, mode="launch", seed=8801)
    l_over = lead_opl_fm_loop(OVERDRIVE_LEAD_8BAR, bars=8, mode="overdrive", seed=8802)
    l_bd = lead_opl_fm_loop(BREAKDOWN_BELL_8BAR, bars=8, mode="breakdown", seed=8803)
    l_copper = lead_opl_fm_loop(COPPER_RETURN_12BAR, bars=12, mode="copper_return", seed=8804)
    l_climax = lead_opl_fm_loop(CLIMAX_FINALE_8BAR, bars=8, mode="climax", seed=8805)

    clip_lib: dict[str, np.ndarray] = {
        "drums_launch": d_launch,
        "drums_overdrive": d_over,
        "drums_breakdown": d_bd,
        "drums_bd_build": d_bd_build,
        "drums_copper": d_copper,
        "drums_climax": d_climax,
        "bass_launch": b_launch,
        "bass_overdrive": b_over,
        "bass_breakdown": b_bd,
        "bass_bd_build": b_bd_build,
        "bass_copper": b_copper,
        "bass_climax": b_climax,
        "lead_launch": l_launch,
        "lead_overdrive": l_over,
        "lead_breakdown": l_bd,
        "lead_copper": l_copper,
        "lead_climax": l_climax,
        "arp_launch": counter_chip_arp_loop(8, mode="launch", start_bar=1, seed=8901),
        "arp_overdrive": counter_chip_arp_loop(8, mode="overdrive", start_bar=17, seed=8902),
        "arp_breakdown": counter_chip_arp_loop(8, mode="breakdown", start_bar=33, seed=8903),
        "arp_bd_build": counter_chip_arp_loop(8, mode="breakdown", start_bar=41, seed=8904),
        "arp_copper": counter_chip_arp_loop(12, mode="copper_return", start_bar=49, seed=8905),
        "arp_climax": counter_chip_arp_loop(8, mode="climax", start_bar=61, seed=8906),
        "orch_launch": orch_stab_hits_loop(8, mode="launch", start_bar=1, seed=9001),
        "orch_overdrive": orch_stab_hits_loop(8, mode="overdrive", start_bar=17, seed=9002),
        "orch_breakdown": orch_stab_hits_loop(8, mode="breakdown", start_bar=33, seed=9003),
        "orch_bd_build": orch_stab_hits_loop(8, mode="launch", start_bar=41, seed=9004),
        "orch_copper": orch_stab_hits_loop(12, mode="copper_return", start_bar=49, seed=9005),
        "orch_climax": orch_stab_hits_loop(8, mode="climax", start_bar=61, seed=9006),
        "pad_launch": pad_democrystal_loop(8, mode="launch", start_bar=9, seed=9101),
        "pad_overdrive": pad_democrystal_loop(8, mode="overdrive", start_bar=17, seed=9102),
        "pad_breakdown": pad_democrystal_loop(8, mode="breakdown", start_bar=33, seed=9103),
        "pad_bd_build": pad_democrystal_loop(8, mode="breakdown", start_bar=41, seed=9104),
        "pad_copper": pad_democrystal_loop(12, mode="copper_return", start_bar=49, seed=9105),
        "pad_climax": pad_democrystal_loop(8, mode="climax", start_bar=61, seed=9106),
    }

    sc_clips: dict[str, np.ndarray] = {
        "drums_launch": sc_launch,
        "drums_overdrive": sc_over,
        "drums_breakdown": sc_bd,
        "drums_bd_build": sc_bd_build,
        "drums_copper": sc_copper,
        "drums_climax": sc_climax,
    }

    # 2) Assemble 68-bar timeline buffers
    tracks: dict[str, np.ndarray] = {name: make_stereo_buffer(TOTAL_SAMPLES) for name in TRACK_NAMES}
    sc_trigger = make_stereo_buffer(TOTAL_SAMPLES)

    for t_name in TRACK_NAMES:
        for blk in ARRANGEMENT_GRID[t_name]:
            _place_block(tracks[t_name], clip_lib[blk.clip], blk)
            if t_name == "drums_tracker":
                _place_block(sc_trigger, sc_clips[blk.clip], blk)

    # 3) Perform FX: Breakdown LockState crystal shimmer & section-boundary beat repeats
    if not quiet:
        print("  [4/6] Applying Breakdown LockState morph & section-boundary beat repeats...")
    s_bd0, s_bd1 = bar_to_sample(32), bar_to_sample(48)
    st_in = LockState("bd_in", {"pad_democrystal": 0.90}, lpf_hz=3200.0, reverb_wet=0.22)
    st_out = LockState("bd_out", {"pad_democrystal": 1.14}, lpf_hz=9600.0, reverb_wet=0.34)
    tracks["pad_democrystal"][s_bd0:s_bd1] = apply_state_morph(
        tracks, st_in, st_out, s_bd0, s_bd1, curve="cosine", bus_tracks=("pad_democrystal",)
    )

    _apply_beat_repeat_bar(
        tracks, 16, target_names=("drums_tracker", "counter_chip_arp"), beats_span=1.0
    )
    _apply_beat_repeat_bar(tracks, 32, target_names=("drums_tracker",), beats_span=1.0)
    _apply_beat_repeat_bar(
        tracks, 48, target_names=("counter_chip_arp",), beats_span=1.0
    )
    _apply_beat_repeat_bar(
        tracks, 60, target_names=("drums_tracker", "counter_chip_arp"), beats_span=1.0
    )

    # 4) Kick sidechain breathing & strict mono < 120 Hz bass lock
    if not quiet:
        print("  [5/6] Kick sidechain ducking, mono < 120 Hz bass lock & stereo_width_sculpt...")
    sc_pad = compute_sidechain_envelope(sc_trigger, duck_depth=0.34, release_ms=85.0)
    sc_arp = compute_sidechain_envelope(sc_trigger, duck_depth=0.18, release_ms=65.0)
    sc_bass = compute_sidechain_envelope(sc_trigger, duck_depth=0.14, release_ms=55.0)

    tracks["pad_democrystal"] *= sc_pad[:, np.newaxis]
    tracks["counter_chip_arp"] *= sc_arp[:, np.newaxis]
    tracks["bass_tracker_bounce"] *= sc_bass[:, np.newaxis]

    bass_mono = (
        0.5 * (tracks["bass_tracker_bounce"][:, 0] + tracks["bass_tracker_bounce"][:, 1])
    ).astype(np.float32)
    tracks["bass_tracker_bounce"][:, 0] = bass_mono
    tracks["bass_tracker_bounce"][:, 1] = bass_mono

    # 5) Sum all 6 layers, sculpt stereo width, glue & normalize to -1.0 dBFS
    master_raw = make_stereo_buffer(TOTAL_SAMPLES)
    for t_name in TRACK_NAMES:
        master_raw += tracks[t_name] * np.float32(TRACK_MIX_GAINS[t_name])

    master_sculpted = stereo_width_sculpt(
        master_raw, sub_mono_hz=120.0, mid_width=1.10, high_width=1.22, sample_rate=SAMPLE_RATE
    )
    master_glued = soft_clip(master_sculpted * np.float32(0.76), drive=1.22)

    end_fade = min(TOTAL_SAMPLES // 20, int(0.35 * SAMPLE_RATE))
    if end_fade > 2:
        fade_curve = 0.5 * (1.0 + np.cos(np.linspace(0.0, np.pi, end_fade, dtype=np.float32)))
        master_glued[-end_fade:] *= fade_curve[:, np.newaxis]

    peak = float(np.max(np.abs(master_glued)))
    target_peak = 10.0 ** (-1.0 / 20.0)
    norm_scale = target_peak / peak if peak > 1e-9 else 1.0
    master_audio = (master_glued * np.float32(norm_scale)).astype(np.float32)

    # 6) Write master.ogg, optional stems (+ stem_bass.ogg), and arrangement_map.json
    if not quiet:
        print("  [6/6] Writing master.ogg, stems & arrangement_map.json...")
    master_path = output_dir / MASTER_OGG_PATH.name
    map_path = output_dir / ARRANGEMENT_MAP_PATH.name
    write_ogg(master_path, master_audio, sample_rate=SAMPLE_RATE)
    if not quiet:
        print(f"Wrote master OGG: {master_path}")

    if export_stems:
        stem_scale = np.float32(0.76 * norm_scale)
        for t_name in TRACK_NAMES:
            stem_path = output_dir / f"stem_{t_name}.ogg"
            stem_audio = tracks[t_name] * np.float32(TRACK_MIX_GAINS[t_name]) * stem_scale
            if float(np.max(np.abs(stem_audio))) > 0.98:
                stem_audio = soft_clip(stem_audio, drive=1.10) * np.float32(0.95)
            write_ogg(stem_path, stem_audio, sample_rate=SAMPLE_RATE)
            if not quiet:
                print(f"Wrote stem OGG:   {stem_path}")

        bass_stem_path = output_dir / "stem_bass.ogg"
        bass_stem = (
            tracks["bass_tracker_bounce"]
            * np.float32(TRACK_MIX_GAINS["bass_tracker_bounce"])
            * stem_scale
        )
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
        description="Render the 68-bar (~01:47) 152 BPM Keygen Horizon late-90s cracktro track."
    )
    parser.add_argument(
        "--stems",
        action="store_true",
        help="Also export individual stems + stem_bass.ogg.",
    )
    return parser.parse_args()


def main() -> None:
    """CLI entrypoint when running tracks/keygen_horizon/song.py directly."""
    args = _parse_args()
    render_track(output_dir=OUTPUT_DIR, export_stems=args.stems, quiet=False)


if __name__ == "__main__":
    main()
