# SPDX-License-Identifier: CC-BY-SA-4.0
# Copyright 2026 Dustin Massop
"""Smelting Atrium: 155-bar (~300s / 05:00) 124 BPM Pure D Phrygian Industrial renderer."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Optional

import numpy as np

from audio_io import write_ogg
from groovebox import LockState, PumpTarget, SidechainPumpMatrix, apply_state_morph
from synth import (
    bus_soft_clip,
    effect_dotted_delay,
    highpass_filter,
    lowpass_filter,
    soft_clip,
    stereo_reverb_swell,
    stereo_width_sculpt,
)
from tracks.smelting_atrium.config import (
    ARRANGEMENT_MAP_PATH,
    BASS_DROPOUT_RANGES,
    BEATS_PER_BAR,
    BPM,
    GUITAR_INTERLUDE_RANGES,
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
    TRACK_NAME,
    TRACK_NAMES,
    TRACK_TITLE,
    bar_to_sample,
    bar_to_seconds,
    format_timestamp,
    mode_for_bar,
)
from tracks.smelting_atrium.patterns import (
    SUB_PHASE_SPECS,
    build_industrial_drum_bank,
    render_atrium_pads_timeline,
    render_bass_synth_timeline,
    render_clarinet_lead_timeline,
    render_drums_ind_timeline,
    render_fx_cuts_timeline,
    render_guitar_interlude_timeline,
    render_harp_plucks_timeline,
)

MASTER_PEAK_DBFS: float = -1.0


@dataclass(frozen=True)
class SectionSpec:
    """Named structural section spanning 1-based inclusive bars [start_bar, end_bar]."""

    name: str
    start_bar: int
    end_bar: int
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
    lp_cutoff_hz: Optional[float] = None


# 8 Sections spanning exact 155 bars (299.99s / ~05:00 at 124 BPM, pure D Phrygian)
SECTIONS: tuple[SectionSpec, ...] = (
    SectionSpec(
        "Atrium Awakening (4-Stage Ramp)",
        1,
        16,
        "1-4 Pad/Harp Anchor -> 5-8 Oboe/Pulse -> 9-12 Guitar -> 13-16 Swell",
        "atrium_awake -> cobalt_piston",
        "Wind-free 4-stage intro: wide Phrygian pads, oboe ramp, dry guitar & pre-lock swell",
    ),
    SectionSpec(
        "Cobalt Lattice (Drive I: 1A/1B/1C)",
        17,
        44,
        "8-Bar Phases: 1A IDM -> 1B Cello Half-Time -> 1C Oboe/HPF Lift",
        "cobalt_piston -> chamber_breakdown_1",
        "Dark cinematic / IDM-hybrid 8-bar phases shifting contour, cello/oboe, LPF/HPF & drums",
    ),
    SectionSpec(
        "Breakdown I: Reed & String Chamber",
        45,
        60,
        "0.0 Bass Silence + Clarinet (45-52) -> Guitar (53-60)",
        "chamber_breakdown_1 -> turbine_surge",
        "Strict zero-bass breakdown: sparse chalumeau reed & wide pads into dry grid guitar",
    ),
    SectionSpec(
        "Turbine Surge (Drop II: 2A-2D)",
        61,
        96,
        "8-Bar Phases: 2A IDM -> 2B Cello -> 2C Oboe/7:8 -> 2D HPF Spiral",
        "turbine_surge -> suspended_vault",
        "Four 8-bar cinematic/IDM sub-phases evolving melody, cello/oboe, LPF/HPF & dropouts",
    ),
    SectionSpec(
        "Breakdown II: Suspended Vault",
        97,
        116,
        "0.0 Bass Silence + Guitar (105-112) + Riser (113-116)",
        "suspended_vault -> iron_climax",
        "Wide Phrygian hall pads, sparse reed, dry grid guitar & tight pre-climax build",
    ),
    SectionSpec(
        "Iron Atrium Climax (3A/3B/3C)",
        117,
        144,
        "8-Bar Phases: 3A Cello/IDM -> 3B Summit/Oboe -> 3C Taper Descent",
        "iron_climax -> guitar_coda",
        "Three 8-bar climax sub-phases peaking with octave reed + oboe then deconstructing",
    ),
    SectionSpec(
        "Guitar Coda: Final Echo",
        145,
        148,
        "Grid-Locked Dry Guitar Coda (145-147) + Bass Exhale",
        "guitar_coda -> cobalt_afterglow",
        "Drums & bass step back for a 3-bar dry D Phrygian guitar coda before Bar 148 exhale",
    ),
    SectionSpec(
        "Cobalt Afterglow (Late Outro)",
        149,
        155,
        "0.0 Bass Silence + Reverb Tail to 05:00",
        "cobalt_afterglow -> silence",
        "Strict zero-bass outro dissolving sparse chalumeau & open-fifth drone to silence",
    ),
)

# Declarative arrangement grid (bass_synth strictly 0.0 on Bars 1-16, 45-60, 97-116, 149-155)
ARRANGEMENT_GRID: dict[str, tuple[TrackBlock, ...]] = {
    "drums_ind": (
        TrackBlock(5, 8, "intro_pulse", 0.42, 0.62),
        TrackBlock(9, 12, "intro_anvil", 0.64, 0.76),
        TrackBlock(13, 16, "prelock_swell", 0.78, 0.96),
        TrackBlock(17, 44, "drive_chain", 0.96, 1.02),
        TrackBlock(45, 50, "break_ticks", 0.42, 0.30),
        TrackBlock(59, 60, "pressure_ramp", 0.54, 0.88),
        TrackBlock(61, 96, "surge_chain", 1.00, 1.04),
        TrackBlock(97, 100, "break_ticks", 0.38, 0.28),
        TrackBlock(113, 116, "pressure_ramp", 0.54, 0.94),
        TrackBlock(117, 144, "climax_chain", 1.02, 1.06),
        TrackBlock(148, 148, "outro_exhale", 0.52, 0.24),
    ),
    "bass_synth": (
        # Bars 1-16: STRICT 0.0 bass_synth silence (4-Stage Opening Ramp)
        TrackBlock(17, 44, "drive_bass", 0.96, 1.02),
        # Bars 45-60: STRICT 0.0 bass_synth silence (Breakdown I)
        TrackBlock(61, 96, "surge_bass", 1.00, 1.04),
        # Bars 97-116: STRICT 0.0 bass_synth silence (Breakdown II)
        TrackBlock(117, 144, "climax_bass", 1.04, 1.06),
        TrackBlock(148, 148, "coda_exhale", 0.54, 0.18),
        # Bars 149-155: STRICT 0.0 bass_synth silence (Late Outro)
    ),
    "clarinet_lead": (
        TrackBlock(5, 8, "oboe_gate_ramp", 0.76, 0.92),
        TrackBlock(13, 16, "oboe_prelock", 0.78, 0.94),
        TrackBlock(17, 44, "phrygian_ostinato", 0.84, 0.88),
        TrackBlock(45, 52, "chamber_bd1", 0.86, 0.82),
        TrackBlock(62, 68, "phrygian_ostinato", 0.84, 0.88),
        TrackBlock(71, 96, "phrygian_ostinato", 0.82, 0.88),
        TrackBlock(97, 104, "chamber_bd2", 0.84, 0.80),
        TrackBlock(117, 124, "climax_ostinato", 0.86, 0.88),
        TrackBlock(127, 138, "climax_ostinato", 0.86, 0.84),
        TrackBlock(141, 144, "climax_taper", 0.80, 0.74),
        TrackBlock(149, 153, "outro_breath", 0.64, 0.20),
    ),
    "guitar_interlude": (
        TrackBlock(9, 12, "intro_grid_plucks", 0.82, 0.88),
        TrackBlock(53, 60, "grid_pluck_1", 0.88, 0.86),
        TrackBlock(69, 72, "drop2_quiet_entry", 0.56, 0.68),
        TrackBlock(105, 112, "phrygian_solo_2", 0.92, 0.94),
        TrackBlock(125, 128, "climax_spot_1", 0.86, 0.90),
        TrackBlock(137, 143, "taper_spot_2", 0.84, 0.90),
        TrackBlock(145, 147, "grid_coda", 0.88, 0.82),
    ),
    "harp_plucks": (
        TrackBlock(1, 8, "drone_intro", 0.42, 0.52),
        TrackBlock(13, 16, "prelock_drone", 0.52, 0.64),
        TrackBlock(17, 44, "drone_ticks", 0.66, 0.72),
        TrackBlock(45, 52, "chamber_drone", 0.52, 0.44),
        TrackBlock(61, 96, "drone_ticks", 0.70, 0.76),
        TrackBlock(97, 104, "chamber_drone", 0.48, 0.42),
        TrackBlock(113, 116, "drone_riser", 0.54, 0.66),
        TrackBlock(117, 144, "drone_ticks", 0.74, 0.80),
        TrackBlock(148, 153, "outro_chimes", 0.48, 0.16),
    ),
    "atrium_pads": (
        TrackBlock(1, 4, "anchor_hall", 0.78, 0.88),
        TrackBlock(5, 16, "awake_drone", 0.76, 0.92),
        TrackBlock(17, 44, "phrygian_drone", 0.70, 0.76),
        TrackBlock(45, 60, "chamber_drone", 0.86, 0.56),
        TrackBlock(61, 96, "phrygian_drone", 0.72, 0.78),
        TrackBlock(97, 116, "vault_drone", 0.88, 0.60),
        TrackBlock(117, 144, "climax_drone", 0.78, 0.84),
        TrackBlock(145, 155, "afterglow_drone", 0.74, 0.14),
    ),
    "fx_cuts": (
        TrackBlock(1, 1, "intro_chime_stab", 0.48, 0.44),
        TrackBlock(16, 16, "prelock_swell_fx", 0.56, 0.76),
        TrackBlock(17, 44, "drive_stabs", 0.48, 0.56),
        TrackBlock(45, 60, "chamber_flutters", 0.50, 0.58),
        TrackBlock(61, 96, "surge_stabs", 0.52, 0.60),
        TrackBlock(97, 116, "vault_flutters", 0.52, 0.68),
        TrackBlock(117, 144, "climax_stabs", 0.56, 0.64),
        TrackBlock(149, 155, "outro_flutters", 0.48, 0.12),
    ),
}

TRACK_MIX_GAINS: dict[str, float] = {
    "drums_ind": 1.04,
    "bass_synth": 0.94,
    "clarinet_lead": 0.76,
    "guitar_interlude": 0.90,
    "harp_plucks": 0.60,
    "atrium_pads": 0.96,
    "fx_cuts": 0.62,
}

KNOB_AUTOMATIONS: tuple[dict[str, object], ...] = (
    {
        "name": "Atrium Awakening LockState Filter Open",
        "start_bar": 1,
        "end_bar": 16,
        "target": "atrium_pads",
        "range": "LPF 720 Hz -> 4.2 kHz + reverb 28% -> 14%",
    },
    {
        "name": "Drive I Restrained Mid-Bass Flanger Lift",
        "start_bar": 37,
        "end_bar": 44,
        "target": "bass_synth (>122 Hz)",
        "range": "AccentFlangerDriveMacro drive 1.15x -> 1.55x (wet 34%)",
    },
    {
        "name": "Breakdown I Zero-Bass Chamber & Dry Guitar",
        "start_bar": 45,
        "end_bar": 60,
        "target": "bass_synth (0.0) + clarinet_lead + guitar_interlude",
        "range": "bass_synth=0.0, pad reverb 20% -> 38%, dry grid guitar Bars 53-60",
    },
    {
        "name": "Turbine Surge Restrained Flanger Lift",
        "start_bar": 73,
        "end_bar": 96,
        "target": "bass_synth (>122 Hz)",
        "range": "AccentFlangerDriveMacro 1.20x -> 1.70x (wet 34%)",
    },
    {
        "name": "Breakdown II Suspended Vault & Dry Guitar II",
        "start_bar": 97,
        "end_bar": 116,
        "target": "bass_synth (0.0) + clarinet_lead + guitar_interlude",
        "range": "bass_synth=0.0, dry grid guitar Bars 105-112, pre-climax build 113-116",
    },
    {
        "name": "Iron Atrium Climax Controlled Drive",
        "start_bar": 129,
        "end_bar": 144,
        "target": "bass_synth + clarinet_lead + drums_ind",
        "range": "AccentFlangerDriveMacro 1.25x -> 1.85x (wet 34%)",
    },
    {
        "name": "Cobalt Afterglow Zero-Bass Dissolution",
        "start_bar": 149,
        "end_bar": 155,
        "target": "bass_synth (0.0) + atrium_pads + clarinet_lead",
        "range": "bass_synth=0.0, reverb swell 24% -> 48% fading cleanly to 05:00",
    },
)

TURNAROUND_BARS: tuple[tuple[int, str], ...] = (
    (16, "intro_pressure_fill_and_reverse_swell"),
    (44, "pre_breakdown1_taper"),
    (60, "breakdown1_to_turbine_surge_ramp"),
    (96, "pre_breakdown2_taper"),
    (116, "breakdown2_to_iron_climax_ramp"),
    (144, "climax_strip_to_guitar_coda"),
    (148, "guitar_coda_final_exhale"),
)

CUTOUTS: tuple[dict[str, object], ...] = (
    {"start_bar": 1, "end_bar": 16, "kind": "intro_4stage_bass_zero"},
    {"start_bar": 45, "end_bar": 60, "kind": "breakdown_1_bass_zero"},
    {"start_bar": 97, "end_bar": 116, "kind": "breakdown_2_bass_zero"},
    {"start_bar": 145, "end_bar": 147, "kind": "guitar_coda_drums_bass_cut"},
    {"start_bar": 149, "end_bar": 155, "kind": "late_outro_bass_zero"},
)


def section_for_bar(bar_number: int) -> SectionSpec:
    """Return the SectionSpec containing 1-based bar_number."""
    for sec in SECTIONS:
        if sec.start_bar <= bar_number <= sec.end_bar:
            return sec
    return SECTIONS[-1]


def _enforce_zero_bass_windows(audio: np.ndarray) -> np.ndarray:
    """Enforce exact 0.0 samples across all BASS_DROPOUT_RANGES with click-free pre-fades."""
    out = audio.copy()
    fade_n = int(round(0.012 * float(SAMPLE_RATE)))
    for b0, b1 in BASS_DROPOUT_RANGES:
        s0 = bar_to_sample(b0 - 1)
        s1 = min(out.shape[0], bar_to_sample(b1))
        if s0 >= fade_n:
            ramp = 0.5 * (1.0 + np.cos(np.linspace(0.0, math.pi, fade_n, dtype=np.float32)))
            out[s0 - fade_n : s0] *= ramp[:, np.newaxis]
        out[s0:s1] = np.float32(0.0)
    return out


def build_arrangement_map(macro_telemetry: Optional[list[dict]] = None) -> dict:  # pylint: disable=too-many-locals
    """Build the JSON-serializable 155-bar arrangement_map.json timeline for Smelting Atrium."""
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
            "scene_morph": sec.scene_morph,
            "mode": mode_for_bar(sec.start_bar),
            "description": sec.description,
        }
        for sec in SECTIONS
    ]

    bars_meta: list[dict[str, object]] = []
    for bar_num in range(1, TOTAL_BARS + 1):
        sec = section_for_bar(bar_num)
        s0 = bar_to_sample(bar_num - 1)
        s1 = bar_to_sample(bar_num)
        track_states: dict[str, dict[str, object]] = {}
        active_list: list[str] = []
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
                }
                continue
            active_list.append(t_name)
            span = max(1, blk.end_bar - blk.start_bar + 1)
            idx = bar_num - blk.start_bar
            f0, f1 = idx / float(span), (idx + 1) / float(span)
            f_mid = 0.5 * (f0 + f1)
            g0 = blk.gain_start + (blk.gain_end - blk.gain_start) * f0
            g1 = blk.gain_start + (blk.gain_end - blk.gain_start) * f1
            g_mid = blk.gain_start + (blk.gain_end - blk.gain_start) * f_mid
            track_states[t_name] = {
                "active": True,
                "clip": blk.clip,
                "gain": round(g_mid, 3),
                "gain_start": round(g0, 3),
                "gain_end": round(g1, 3),
            }

        bars_meta.append(
            {
                "bar": bar_num,
                "section": sec.name,
                "mode": mode_for_bar(bar_num),
                "start_sample": s0,
                "end_sample": s1,
                "start_sec": round(s0 / float(SAMPLE_RATE), 4),
                "end_sec": round(s1 / float(SAMPLE_RATE), 4),
                "start_time": format_timestamp(s0 / float(SAMPLE_RATE)),
                "active_tracks": active_list,
                "tracks": track_states,
            }
        )

    return {
        "track_id": TRACK_ID,
        "track_name": TRACK_NAME,
        "title": TRACK_TITLE,
        "audio_file": MASTER_OGG_PATH.name,
        "unit_label": "BAR",
        "bpm_display": f"{BPM} BPM (Pure D Phrygian Dark Cinematic / IDM-Hybrid)",
        "sample_rate": SAMPLE_RATE,
        "bpm": BPM,
        "beats_per_bar": BEATS_PER_BAR,
        "total_bars": TOTAL_BARS,
        "samples_per_beat": SAMPLES_PER_BEAT,
        "samples_per_bar": SAMPLES_PER_BAR,
        "total_samples": TOTAL_SAMPLES,
        "duration_seconds": round(TOTAL_DURATION_SECONDS, 4),
        "duration_formatted": format_timestamp(TOTAL_DURATION_SECONDS),
        "key": f"{ROOT_NOTE} {SCALE}",
        "root_note": ROOT_NOTE,
        "scale": SCALE,
        "master_peak_dbfs": MASTER_PEAK_DBFS,
        "tracks": list(TRACK_NAMES),
        "bass_dropouts": [
            {"start_bar": b0, "end_bar": b1} for b0, b1 in BASS_DROPOUT_RANGES
        ],
        "guitar_interludes": [
            {"start_bar": b0, "end_bar": b1} for b0, b1 in GUITAR_INTERLUDE_RANGES
        ],
        "sections": sections_meta,
        "sub_phases": list(SUB_PHASE_SPECS),
        "knob_automations": list(KNOB_AUTOMATIONS),
        "flanger_macros": list(macro_telemetry or ()),
        "turnarounds": [{"bar": b, "kind": k} for b, k in TURNAROUND_BARS],
        "cutouts": list(CUTOUTS),
        "bars": bars_meta,
    }


def print_summary_table(arrangement_map: dict) -> None:
    """Print the 8-section CLI arrangement summary table for Smelting Atrium."""
    print()
    print("=" * 108)
    print(
        f"  SMELTING ATRIUM — {BPM} BPM | Pure D Phrygian | "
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
    output_dir: Path | None = None,
    export_stems: bool = False,
    quiet: bool = False,
) -> dict:
    """Render Smelting Atrium to master.ogg, optional stems (+ stem_bass.ogg) & map."""
    out_dir = Path(output_dir) if output_dir is not None else OUTPUT_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    say = (lambda *_a, **_k: None) if quiet else print

    say(
        f"Rendering {TRACK_TITLE} ({TOTAL_BARS} bars / "
        f"{TOTAL_DURATION_SECONDS:.2f}s @ {BPM} BPM, Pure D Phrygian)..."
    )

    # 1) Synthesize tight straight-grid industrial drums, pure D Phrygian bass, clarinet & guitar
    say("  [1/6] Synthesizing straight-grid drums, D Phrygian bass, clarinet & dry guitar...")
    bank = build_industrial_drum_bank(seed=6411)
    drums_ind, kick_trig, snare_trig = render_drums_ind_timeline(bank, seed=6421)
    bass_synth, macro_telemetry = render_bass_synth_timeline(seed=6451)
    clarinet_lead = render_clarinet_lead_timeline(seed=6511)
    guitar_interlude = render_guitar_interlude_timeline(seed=6611)
    harp_plucks = render_harp_plucks_timeline(seed=6711)
    atrium_pads = render_atrium_pads_timeline(seed=6811)
    fx_cuts = render_fx_cuts_timeline(bank, clarinet_lead, seed=6911)

    tracks: dict[str, np.ndarray] = {
        "drums_ind": drums_ind,
        "bass_synth": bass_synth,
        "clarinet_lead": clarinet_lead,
        "guitar_interlude": guitar_interlude,
        "harp_plucks": harp_plucks,
        "atrium_pads": atrium_pads,
        "fx_cuts": fx_cuts,
    }

    # 2) Dry-first light continuous FX (guitar_interlude remains 100% dry & grid-locked!)
    say("  [2/6] Applying subtle dotted delays, LockState intro morph & breakdown reverbs...")
    tracks["harp_plucks"] = effect_dotted_delay(
        tracks["harp_plucks"], bpm=float(BPM), mix=0.20, feedback=0.30, cutoff_hz=3000.0
    )
    tracks["clarinet_lead"] = effect_dotted_delay(
        tracks["clarinet_lead"], bpm=float(BPM), mix=0.12, feedback=0.22, cutoff_hz=2400.0
    )

    # Audible wide-stereo (>135 Hz) intro LockState swell (zero wind noise in Bars 1-16)
    s_i0, s_i1 = bar_to_sample(0), bar_to_sample(16)
    st_awake = LockState("atrium_awake", {"atrium_pads": 0.92}, lpf_hz=1250.0, reverb_wet=0.30)
    st_piston = LockState("cobalt_piston", {"atrium_pads": 1.04}, lpf_hz=5600.0, reverb_wet=0.16)
    tracks["atrium_pads"][s_i0:s_i1] = apply_state_morph(
        tracks, st_awake, st_piston, s_i0, s_i1, curve="cosine", bus_tracks=("atrium_pads",)
    )
    # Subtle room tail on Bar 1 chime downbeat (no wind noise in Bars 1-16)
    s_fl0, s_fl1 = bar_to_sample(0), bar_to_sample(2)
    tracks["fx_cuts"][s_fl0:s_fl1] = stereo_reverb_swell(
        tracks["fx_cuts"][s_fl0:s_fl1], wet_curve=0.28, feedback=0.68, damp=0.46
    )

    # Restrained reverb swells during Breakdown I (45-60), Breakdown II (97-116), Outro (149-155)
    for b0, b1, w_start, w_end in (
        (45, 60, 0.20, 0.38),
        (97, 116, 0.22, 0.42),
        (149, 155, 0.24, 0.48),
    ):
        sa, sb = bar_to_sample(b0 - 1), bar_to_sample(b1)
        wet_c = np.linspace(w_start, w_end, sb - sa, dtype=np.float32)
        tracks["atrium_pads"][sa:sb] = stereo_reverb_swell(
            tracks["atrium_pads"][sa:sb], wet_curve=wet_c, feedback=0.76, damp=0.48
        )
        tracks["clarinet_lead"][sa:sb] = stereo_reverb_swell(
            tracks["clarinet_lead"][sa:sb],
            wet_curve=wet_c * np.float32(0.42),
            feedback=0.72,
            damp=0.50,
        )

    # 3) SidechainPumpMatrix driven by industrial kick + snare (guitar_interlude untouched!)
    say("  [3/6] Running SidechainPumpMatrix & enforcing strict 0.0 bass dropout windows...")
    pump_matrix = SidechainPumpMatrix(
        targets=(
            PumpTarget(
                "bass_synth",
                depth=0.48,
                release_ms=88.0,
                slope=1.20,
                band_mode="split",
                crossover_hz=120.0,
                low_depth=0.54,
                high_depth=0.34,
            ),
            PumpTarget("atrium_pads", depth=0.34, release_ms=120.0, slope=1.05),
            PumpTarget("harp_plucks", depth=0.22, release_ms=92.0, slope=1.0),
            PumpTarget("fx_cuts", depth=0.28, release_ms=105.0, slope=1.0),
        ),
        kick_weight=1.0,
        snare_weight=0.38,
        sample_rate=SAMPLE_RATE,
    )
    pumped, _ = pump_matrix.process_stems(tracks, kick_trig, snare_trig)
    for t_name in ("bass_synth", "atrium_pads", "harp_plucks", "fx_cuts"):
        tracks[t_name] = pumped[t_name]

    # Enforce strict mono < 120 Hz on bass_synth AND strict 0.0 across Bars 45-60, 97-116, 149-155
    tracks["bass_synth"] = stereo_width_sculpt(
        tracks["bass_synth"], sub_mono_hz=120.0, mid_width=1.12, high_width=1.18
    )
    tracks["bass_synth"] = _enforce_zero_bass_windows(tracks["bass_synth"])

    # 4) Sub-driven bus_soft_clip glue (mono <120 Hz sub) & -1.0 dBFS mastering
    say("  [4/6] Mastering with mono <120 Hz bus_soft_clip & -1.0 dBFS normalization...")
    bass_weighted = tracks["bass_synth"] * np.float32(TRACK_MIX_GAINS["bass_synth"])
    sub_bus = lowpass_filter(bass_weighted, cutoff_hz=118.0, order=4, sample_rate=SAMPLE_RATE)
    sub_m = 0.5 * (sub_bus[:, 0] + sub_bus[:, 1])
    sub_bus = np.stack((sub_m, sub_m), axis=1).astype(np.float32)
    sub_bus = _enforce_zero_bass_windows(sub_bus)

    bass_mid_hi = highpass_filter(bass_weighted, cutoff_hz=118.0, order=3, sample_rate=SAMPLE_RATE)
    bass_mid_hi = _enforce_zero_bass_windows(bass_mid_hi)

    mids_highs = (
        tracks["drums_ind"] * np.float32(TRACK_MIX_GAINS["drums_ind"])
        + bass_mid_hi
        + tracks["clarinet_lead"] * np.float32(TRACK_MIX_GAINS["clarinet_lead"])
        + tracks["guitar_interlude"] * np.float32(TRACK_MIX_GAINS["guitar_interlude"])
        + tracks["harp_plucks"] * np.float32(TRACK_MIX_GAINS["harp_plucks"])
        + tracks["atrium_pads"] * np.float32(TRACK_MIX_GAINS["atrium_pads"])
        + tracks["fx_cuts"] * np.float32(TRACK_MIX_GAINS["fx_cuts"])
    ).astype(np.float32)

    master_glued = bus_soft_clip(
        sub_bus, mids_highs, sub_gain=1.18, mid_gain=0.62, drive=1.26
    )
    master_glued = stereo_width_sculpt(
        master_glued, sub_mono_hz=120.0, mid_width=1.06, high_width=1.14, sample_rate=SAMPLE_RATE
    )

    end_fade = min(TOTAL_SAMPLES // 12, SAMPLES_PER_BAR * 2)
    if end_fade > 2:
        fade_curve = 0.5 * (1.0 + np.cos(np.linspace(0.0, math.pi, end_fade, dtype=np.float32)))
        master_glued[-end_fade:] *= fade_curve[:, np.newaxis]
        for t_name in TRACK_NAMES:
            tracks[t_name][-end_fade:] *= fade_curve[:, np.newaxis]

    tracks["bass_synth"] = _enforce_zero_bass_windows(tracks["bass_synth"])

    peak = float(np.max(np.abs(master_glued)))
    target_peak = 10.0 ** (MASTER_PEAK_DBFS / 20.0)
    norm_scale = target_peak / peak if peak > 1e-9 else 1.0
    master_audio = (master_glued * np.float32(norm_scale)).astype(np.float32)

    # 5) Write master.ogg & optional 7 stems + combined stem_bass.ogg
    say("  [5/6] Writing master.ogg and optional stems (+ stem_bass.ogg)...")
    master_path = out_dir / MASTER_OGG_PATH.name
    map_path = out_dir / ARRANGEMENT_MAP_PATH.name
    write_ogg(master_path, master_audio, sample_rate=SAMPLE_RATE)
    say(f"Wrote master OGG: {master_path}")

    if export_stems:
        stem_scale = np.float32(0.64 * norm_scale)

        def _write_stem(path: Path, audio: np.ndarray) -> None:
            buf_out = audio
            if float(np.max(np.abs(buf_out))) > 0.98:
                buf_out = soft_clip(buf_out, drive=1.10) * np.float32(0.95)
            write_ogg(path, buf_out, sample_rate=SAMPLE_RATE)
            say(f"Wrote stem OGG:   {path}")

        for t_name in TRACK_NAMES:
            stem_buf = tracks[t_name] * np.float32(TRACK_MIX_GAINS[t_name]) * stem_scale
            _write_stem(out_dir / f"stem_{t_name}.ogg", stem_buf)

        combined_bass_stem = (
            tracks["bass_synth"] * np.float32(TRACK_MIX_GAINS["bass_synth"]) * stem_scale
        )
        _write_stem(out_dir / "stem_bass.ogg", combined_bass_stem)

    # 6) Write arrangement_map.json & print summary
    say("  [6/6] Writing arrangement_map.json...")
    arrangement_map = build_arrangement_map(macro_telemetry=macro_telemetry)
    with map_path.open("w", encoding="utf-8") as fh:
        json.dump(arrangement_map, fh, indent=2)
    say(f"Wrote timeline:   {map_path}")
    if not quiet:
        print_summary_table(arrangement_map)

    return arrangement_map


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Render the 155-bar (~05:00) 124 BPM Pure D Phrygian Smelting Atrium track."
    )
    parser.add_argument(
        "--stems",
        action="store_true",
        help="Also export all 7 individual stems plus combined stem_bass.ogg.",
    )
    return parser.parse_args()


def main() -> None:
    """CLI entrypoint when running tracks/smelting_atrium/song.py directly."""
    args = _parse_args()
    render_track(output_dir=OUTPUT_DIR, export_stems=args.stems, quiet=False)


if __name__ == "__main__":
    main()
