# SPDX-License-Identifier: CC-BY-SA-4.0
# Copyright 2026 Dustin Massop
"""Pacific Meadow: 96-bar (03:25) 112 BPM F Dorian (1-64) -> F Lydian (65-96) renderer."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Optional

import numpy as np

from audio_io import write_ogg
from groovebox import LockState, PumpTarget, SidechainPumpMatrix, apply_state_morph
from synth import (
    lowpass_sweep,
    make_stereo_buffer,
    soft_clip,
    stereo_reverb_swell,
    stereo_width_sculpt,
)
from tracks.pacific_meadow.config import (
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
    SWING,
    TOTAL_BARS,
    TOTAL_DURATION_SECONDS,
    TOTAL_SAMPLES,
    TRACK_NAME,
    TRACK_NAMES,
    TRACK_TITLE,
    bar_to_sample,
    bar_to_seconds,
    format_timestamp,
    modal_mode_for_bar,
)
from tracks.pacific_meadow.patterns import (
    CYCLE_BARS,
    apply_bar64_lydian_reverse_leadin,
    apply_burrow_entry_trance_gate,
    apply_dj_hpf_build,
    apply_micro_stutter_glitches,
    apply_momentary_flanger_punches,
    apply_momentary_lead_granular_throws,
    apply_phrase_lpf_breath,
    bass_bus_process,
    drums_groove_loop,
    groove_bass_loop,
    meadow_pads_loop,
    perc_air_loop,
    render_turnaround_note_repeat_rolls,
    sub_bass_loop,
    synth_lead_and_arp_pair_loop,
)

MASTER_PEAK_DBFS: float = -1.0

HPF_BUILD_WINDOWS: tuple[tuple[int, int], ...] = ((11, 12), (27, 28), (63, 64))
NOTE_REPEAT_BARS: tuple[int, ...] = (8, 16, 24, 32, 40, 48, 72, 80)
STUTTER_GLITCH_BARS: tuple[int, ...] = (20, 36, 76)
FLANGER_PUNCH_BARS: tuple[int, ...] = (16, 32, 68, 84)
GRANULAR_THROW_BARS: tuple[int, ...] = (12, 20, 28, 44, 60, 72, 80, 88)


@dataclass(frozen=True)
class SectionSpec:
    """Named structural section spanning 1-based inclusive bars [start_bar, end_bar]."""

    name: str
    start_bar: int
    end_bar: int
    knob_focus: str
    scene_morph: str
    environment: str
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


# 6 Sections spanning exact 96 bars (~205.71s / 03:25 at 112 BPM)
SECTIONS: tuple[SectionSpec, ...] = (
    SectionSpec(
        "Dew & Mist Intro",
        1,
        12,
        "HPF Build (11-12) + LPF Breath + Note-Repeat",
        "dew_mist -> wet_meadow",
        "wet_meadow",
        "Shaded F Dorian formant pads, granular shimmer & Bar 11-12 resonant HPF build into drop",
    ),
    SectionSpec(
        "Wet Meadow Bound",
        13,
        28,
        "LPF Arch + Bar 20 Stutter + Bar 27-28 HPF",
        "wet_meadow -> stream_foraging",
        "wet_meadow",
        "Groovy bass & PWM-morph lead with Bar 16 flanger punch, Bar 20 glitch & Bar 27-28 HPF",
    ),
    SectionSpec(
        "Stream Bank & Foraging",
        29,
        48,
        "Bar 36 Glitch + Bar 47-48 Trance Gate",
        "stream_foraging -> moss_burrow",
        "foraging_stream",
        "Call-response FM formant dialogue, Bar 32 flanger punch & Bars 47-48 trance gate dissolve",
    ),
    SectionSpec(
        "Moss Burrow Sleep (Breakdown)",
        49,
        64,
        "Deep Reverb Swell + Bar 63-64 HPF/Reverse",
        "moss_burrow -> owl_escape",
        "moss_burrow",
        "Underground F Dorian hush swelling into Bar 63-64 HPF build & pitched Lydian reverse pull",
    ),
    SectionSpec(
        "Owl Shadow Escape (Climax)",
        65,
        84,
        "F Lydian (#4 B) + Bar 68/84 Flanger + 76 Glitch",
        "owl_escape -> twilight_nest",
        "owl_escape",
        "Bright F Lydian chase climax with 8th-bar 1/32 ratchets, Bar 76 stutter & flanger punches",
    ),
    SectionSpec(
        "Twilight Nest Outro",
        85,
        96,
        "F Lydian LPF Taper + Granular Phrase Throws",
        "twilight_nest -> quiet_dew",
        "twilight_woodland",
        "Radiant F Lydian pads, Bar 88 granular echo throw & gentle LPF fade into twilight",
    ),
)

ARRANGEMENT_GRID: dict[str, tuple[TrackBlock, ...]] = {
    "drums_groove": (
        TrackBlock(1, 12, "intro", 0.40, 0.86),
        TrackBlock(13, 28, "bound", 0.92, 0.98),
        TrackBlock(29, 48, "foraging", 0.96, 1.00),
        TrackBlock(49, 64, "sleep", 0.60, 0.70),
        TrackBlock(65, 84, "escape", 1.00, 1.04),
        TrackBlock(85, 92, "outro", 0.82, 0.24, lp_sweep=(4600.0, 620.0)),
    ),
    "perc_air": (
        TrackBlock(1, 12, "intro_dorian", 0.50, 0.84),
        TrackBlock(13, 28, "bound_dorian", 0.88, 0.96),
        TrackBlock(29, 48, "bound_dorian", 0.94, 1.00),
        TrackBlock(49, 64, "sleep_dorian", 0.54, 0.64),
        TrackBlock(65, 84, "escape_lydian", 0.98, 1.04),
        TrackBlock(85, 95, "outro_lydian", 0.78, 0.18, lp_sweep=(5400.0, 1200.0)),
    ),
    "sub_bass": (
        TrackBlock(13, 28, "main_dorian", 0.88, 0.96),
        TrackBlock(29, 48, "main_dorian", 0.96, 1.00),
        TrackBlock(49, 64, "sleep_dorian", 0.66, 0.74),
        TrackBlock(65, 84, "escape_lydian", 1.00, 1.04),
        TrackBlock(85, 94, "sleep_lydian", 0.80, 0.16),
    ),
    "groove_bass": (
        TrackBlock(13, 28, "main_dorian", 0.84, 0.96),
        TrackBlock(29, 48, "main_dorian", 0.94, 1.00),
        TrackBlock(49, 60, "sparse_dorian", 0.42, 0.26),
        TrackBlock(65, 84, "escape_lydian", 0.98, 1.04),
        TrackBlock(85, 90, "sparse_lydian", 0.72, 0.14),
    ),
    "synth_lead": (
        TrackBlock(5, 12, "intro_dorian", 0.58, 0.86),
        TrackBlock(13, 28, "theme_dorian", 0.92, 0.98),
        TrackBlock(29, 48, "foraging_dorian", 0.96, 1.00),
        TrackBlock(49, 64, "sleep_dorian", 0.62, 0.74),
        TrackBlock(65, 84, "escape_lydian", 1.00, 1.04),
        TrackBlock(85, 94, "outro_lydian", 0.82, 0.16, lp_sweep=(4600.0, 720.0)),
    ),
    "arp_synth": (
        TrackBlock(5, 12, "intro_dorian", 0.52, 0.82),
        TrackBlock(13, 28, "theme_dorian", 0.88, 0.96),
        TrackBlock(29, 48, "foraging_dorian", 0.94, 1.00),
        TrackBlock(49, 64, "sleep_dorian", 0.70, 0.82),
        TrackBlock(65, 84, "escape_lydian", 0.98, 1.04),
        TrackBlock(85, 96, "outro_lydian", 0.78, 0.20),
    ),
    "meadow_pads": (
        TrackBlock(1, 12, "mist_dorian", 0.64, 0.92),
        TrackBlock(13, 28, "lush_dorian", 0.90, 0.96),
        TrackBlock(29, 48, "lush_dorian", 0.94, 0.98),
        TrackBlock(49, 64, "sleep_dorian", 0.96, 1.06),
        TrackBlock(65, 84, "escape_lydian", 0.98, 1.04),
        TrackBlock(85, 96, "outro_lydian", 0.90, 0.18, lp_sweep=(4600.0, 520.0)),
    ),
}

TRACK_MIX_GAINS: dict[str, float] = {
    "drums_groove": 0.90,
    "perc_air": 0.64,
    "sub_bass": 0.74,
    "groove_bass": 0.72,
    "synth_lead": 0.96,
    "arp_synth": 0.78,
    "meadow_pads": 0.74,
}
BASS_BUS_GAIN: float = 0.68

KNOB_AUTOMATIONS: tuple[dict, ...] = (
    {
        "name": "Intro Resonant HPF Build",
        "start_bar": 11,
        "end_bar": 12,
        "target": "drums_groove + groove_bass",
        "range": "HPF 40 Hz -> 950 Hz (snap to 20 Hz at Bar 13)",
    },
    {
        "name": "Phrase LPF Cutoff Breathing (Wet Meadow)",
        "start_bar": 13,
        "end_bar": 28,
        "target": "meadow_pads + arp_synth",
        "range": "EnvelopeMorphMacro LPF 650 Hz <-> 5400 Hz",
    },
    {
        "name": "Pre-Foraging Resonant HPF Build",
        "start_bar": 27,
        "end_bar": 28,
        "target": "drums_groove + groove_bass",
        "range": "HPF 40 Hz -> 950 Hz (snap to 20 Hz at Bar 29)",
    },
    {
        "name": "Phrase LPF Cutoff Breathing (Foraging)",
        "start_bar": 29,
        "end_bar": 46,
        "target": "meadow_pads + arp_synth",
        "range": "EnvelopeMorphMacro LPF 650 Hz <-> 5400 Hz",
    },
    {
        "name": "Burrow Entry Trance Gate Pulse",
        "start_bar": 47,
        "end_bar": 48,
        "target": "meadow_pads",
        "range": "1/16 trance_gate_chopper -> stereo_reverb_swell",
    },
    {
        "name": "Moss Burrow Sleep Deep Reverb Swell",
        "start_bar": 49,
        "end_bar": 64,
        "target": "meadow_pads + synth_lead + arp_synth",
        "range": "stereo_reverb_swell wet 24% -> 58% + LockState hush",
    },
    {
        "name": "Pre-Escape HPF Build & Lydian Reverse Swell",
        "start_bar": 63,
        "end_bar": 64,
        "target": "drums_groove + groove_bass + synth_lead + meadow_pads",
        "range": "HPF 40 -> 950 Hz + Bar 64 reverse_swell & slice_and_reverse",
    },
    {
        "name": "Owl Escape LPF Arch & Momentary Flanger Punches",
        "start_bar": 65,
        "end_bar": 84,
        "target": "meadow_pads + arp_synth + groove_bass",
        "range": "LPF 650 <-> 5400 Hz + Bar 68/84 AccentFlangerDriveMacro",
    },
    {
        "name": "Twilight Nest LPF Taper & Granular Throws",
        "start_bar": 85,
        "end_bar": 96,
        "target": "drums_groove -> groove_bass -> synth_lead -> pads",
        "range": "LPF 4600 Hz -> 520 Hz + Bar 88 GranularMicroDelay throw",
    },
)

TURNAROUND_BARS: tuple[tuple[int, str], ...] = (
    (8, "note_repeat_16_to_32"),
    (12, "hpf_drop_and_granular_throw"),
    (16, "flanger_punch_and_note_repeat"),
    (20, "micro_stutter_glitch_and_granular_throw"),
    (24, "note_repeat_16_to_32"),
    (28, "hpf_drop_and_granular_throw"),
    (32, "flanger_punch_and_note_repeat"),
    (36, "micro_stutter_glitch"),
    (40, "note_repeat_16_to_32"),
    (44, "granular_throw"),
    (48, "trance_gate_dissolve_and_note_repeat"),
    (60, "granular_throw"),
    (64, "hpf_drop_and_lydian_reverse_swell"),
    (68, "flanger_punch"),
    (72, "note_repeat_and_granular_throw"),
    (76, "micro_stutter_glitch"),
    (80, "note_repeat_and_granular_throw"),
    (84, "flanger_punch_and_woodland_dive"),
    (88, "granular_throw"),
)

CUTOUTS: tuple[dict, ...] = (
    {"start_bar": 20, "end_bar": 20, "kind": "beat3_micro_stutter_reverb_window"},
    {"start_bar": 36, "end_bar": 36, "kind": "beat3_micro_stutter_reverb_window"},
    {"start_bar": 61, "end_bar": 64, "kind": "groove_bass_burrow_hush"},
    {"start_bar": 76, "end_bar": 76, "kind": "beat3_micro_stutter_reverb_window"},
    {"start_bar": 93, "end_bar": 96, "kind": "drums_groove_twilight_rest"},
)

# Single-food close-up cutaways strictly separated by >= 2-bar (~4.29s) foraging walk segments:
#   Walk -> Single-Food (4.29s) -> Walk (4.29s+) -> Next Single-Food (4.29s)
FORAGING_CUTS: tuple[tuple[int, int, str], ...] = (
    (19, 20, "grass_seeds"),      # Wet meadow nodding grass seed stalk
    (31, 32, "wild_berries"),     # Stream-bank wild salmonberry
    (35, 36, "woodland_fungi"),   # Moist woodland mushroom cap
    (39, 40, "tender_shoots"),    # Bog tender green shoot
    (43, 44, "log_beetle"),       # Mossy log iridescent beetle
)


def section_for_bar(bar_number: int) -> SectionSpec:
    """Return the SectionSpec containing 1-based ``bar_number``."""
    for sec in SECTIONS:
        if sec.start_bar <= bar_number <= sec.end_bar:
            return sec
    return SECTIONS[-1]


def _place_block(
    dest: np.ndarray, clip: np.ndarray, blk: TrackBlock, clip_bars: int = CYCLE_BARS
) -> None:
    """Tile a stereo clip aligned to the global bar grid across blk.start_bar..blk.end_bar."""
    s0 = bar_to_sample(blk.start_bar - 1)
    s1 = bar_to_sample(blk.end_bar)
    seg_len = max(0, s1 - s0)
    if seg_len == 0 or clip.shape[0] == 0:
        return
    clip_len = min(clip.shape[0], clip_bars * SAMPLES_PER_BAR)
    idx = (np.arange(seg_len, dtype=np.int64) + s0) % clip_len
    tiled = clip[idx].copy()

    if blk.lp_sweep is not None:
        tiled = lowpass_sweep(
            tiled, blk.lp_sweep[0], blk.lp_sweep[1], order=3, sample_rate=SAMPLE_RATE
        )
    if abs(blk.gain_start - blk.gain_end) > 1e-4:
        tiled *= np.linspace(blk.gain_start, blk.gain_end, seg_len, dtype=np.float32)[:, None]
    else:
        tiled *= np.float32(blk.gain_start)

    fade_n = min(seg_len // 8, int(0.018 * SAMPLE_RATE))
    if fade_n > 2:
        ramp = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, fade_n, dtype=np.float32)))
        tiled[:fade_n] *= ramp[:, None]
        tiled[-fade_n:] *= ramp[::-1, None]
    dest[s0:s1] += tiled


def build_arrangement_map() -> dict:  # pylint: disable=too-many-locals
    """Build the full 96-bar timestamp, modal arc, live-looper automation & telemetry map."""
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
            "environment": sec.environment,
            "mode": modal_mode_for_bar(sec.start_bar),
            "description": sec.description,
        }
        for sec in SECTIONS
    ]

    bars_meta: list[dict] = []
    for bar_num in range(1, TOTAL_BARS + 1):
        sec = section_for_bar(bar_num)
        s0 = bar_to_sample(bar_num - 1)
        s1 = bar_to_sample(bar_num)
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
                continue
            span = max(1, blk.end_bar - blk.start_bar + 1)
            idx = bar_num - blk.start_bar
            f0, f1 = idx / float(span), (idx + 1) / float(span)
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
                "environment": sec.environment,
                "mode": modal_mode_for_bar(bar_num),
                "start_sample": s0,
                "end_sample": s1,
                "start_sec": round(s0 / float(SAMPLE_RATE), 4),
                "end_sec": round(s1 / float(SAMPLE_RATE), 4),
                "start_time": format_timestamp(s0 / float(SAMPLE_RATE)),
                "tracks": track_states,
            }
        )

    scene_morphs = [
        {
            "name": "intro_mist_open",
            "start_bar": 1,
            "end_bar": 12,
            "from_state": "dew_mist",
            "to_state": "wet_meadow",
        },
        {
            "name": "burrow_sleep_hush",
            "start_bar": 49,
            "end_bar": 64,
            "from_state": "stream_foraging",
            "to_state": "moss_burrow",
        },
        {
            "name": "lydian_owl_escape_surge",
            "start_bar": 65,
            "end_bar": 72,
            "from_state": "moss_burrow",
            "to_state": "owl_escape",
        },
        {
            "name": "twilight_woodland_settle",
            "start_bar": 85,
            "end_bar": 96,
            "from_state": "owl_escape",
            "to_state": "twilight_woodland",
        },
    ]

    return {
        "track_name": TRACK_NAME,
        "title": TRACK_TITLE,
        "audio_file": MASTER_OGG_PATH.name,
        "unit_label": "BAR",
        "bpm_display": f"{BPM} BPM (F Dorian -> F Lydian Electronica)",
        "sample_rate": SAMPLE_RATE,
        "bpm": BPM,
        "swing": SWING,
        "beats_per_bar": BEATS_PER_BAR,
        "total_bars": TOTAL_BARS,
        "samples_per_beat": SAMPLES_PER_BEAT,
        "samples_per_bar": SAMPLES_PER_BAR,
        "total_samples": TOTAL_SAMPLES,
        "duration_seconds": round(TOTAL_DURATION_SECONDS, 4),
        "duration_formatted": format_timestamp(TOTAL_DURATION_SECONDS),
        "root_note": ROOT_NOTE,
        "scale": SCALE,
        "modal_arc": "F Dorian (Bars 1-64) -> F Lydian (Bars 65-96)",
        "master_peak_dbfs": MASTER_PEAK_DBFS,
        "tracks": list(TRACK_NAMES),
        "sections": sections_meta,
        "knob_automations": list(KNOB_AUTOMATIONS),
        "turnarounds": [{"bar": b, "kind": k} for b, k in TURNAROUND_BARS],
        "cutouts": list(CUTOUTS),
        "scene_morph": scene_morphs,
        "foraging_cuts": [
            {"start_bar": a, "end_bar": b, "food": food} for a, b, food in FORAGING_CUTS
        ],
        "bars": bars_meta,
    }


def print_summary_table(arrangement_map: dict) -> None:
    """Print the 6-section CLI arrangement summary table."""
    print()
    print("=" * 104)
    print(
        f"  PACIFIC MEADOW — {BPM} BPM | F Dorian (1-64) -> F Lydian (65-96) | "
        f"{TOTAL_BARS} Bars | {arrangement_map['duration_seconds']:.2f}s "
        f"({arrangement_map['duration_formatted']})"
    )
    print("=" * 104)
    print(f"  {'SECTION':<34} {'BARS':<9} {'TIME SPAN':<17} KNOB FOCUS")
    print("-" * 104)
    for sec in arrangement_map["sections"]:
        span = f"{sec['start_bar']:>3d}-{sec['end_bar']:<3d}"
        tspan = f"{sec['start_time']} - {sec['end_time']}"
        print(f"  {sec['name']:<34} {span:<9} {tspan:<17} {sec['knob_focus']}")
    print("=" * 104)
    print()


def _build_clip_library() -> tuple[
    dict[str, np.ndarray], dict[str, np.ndarray], dict[str, np.ndarray]
]:
    """Synthesize F Dorian (Bars 1-64) & F Lydian (Bars 65-96) looping clips."""
    clips: dict[str, np.ndarray] = {}
    kick_trigs: dict[str, np.ndarray] = {}
    snare_trigs: dict[str, np.ndarray] = {}

    for idx, d_mode in enumerate(("intro", "bound", "foraging", "sleep", "escape", "outro")):
        d_buf, k_tr, s_tr = drums_groove_loop(4, mode=d_mode, seed=11210 + idx)
        clips[f"drums_groove:{d_mode}"] = d_buf
        kick_trigs[d_mode] = k_tr
        snare_trigs[d_mode] = s_tr

    for idx, (p_mode, h_mode) in enumerate(
        (
            ("intro", "dorian"),
            ("bound", "dorian"),
            ("sleep", "dorian"),
            ("escape", "lydian"),
            ("outro", "lydian"),
        )
    ):
        clips[f"perc_air:{p_mode}_{h_mode}"] = perc_air_loop(
            4, mode=p_mode, harmonic_mode=h_mode, seed=11310 + idx
        )

    clips["sub_bass:main_dorian"] = sub_bass_loop(
        8, mode="main", harmonic_mode="dorian", seed=11410
    )
    clips["sub_bass:sleep_dorian"] = sub_bass_loop(
        8, mode="sleep", harmonic_mode="dorian", seed=11411
    )
    clips["sub_bass:escape_lydian"] = sub_bass_loop(
        8, mode="escape", harmonic_mode="lydian", seed=11412
    )
    clips["sub_bass:sleep_lydian"] = sub_bass_loop(
        8, mode="sleep", harmonic_mode="lydian", seed=11413
    )

    clips["groove_bass:main_dorian"] = groove_bass_loop(
        8, mode="main", harmonic_mode="dorian", seed=11420
    )
    clips["groove_bass:sparse_dorian"] = groove_bass_loop(
        8, mode="sparse", harmonic_mode="dorian", seed=11421
    )
    clips["groove_bass:escape_lydian"] = groove_bass_loop(
        8, mode="escape", harmonic_mode="lydian", seed=11422
    )
    clips["groove_bass:sparse_lydian"] = groove_bass_loop(
        8, mode="sparse", harmonic_mode="lydian", seed=11423
    )

    for idx, (variant, h_mode, start_bar) in enumerate(
        (
            ("intro", "dorian", 5),
            ("theme", "dorian", 13),
            ("foraging", "dorian", 29),
            ("sleep", "dorian", 49),
            ("escape", "lydian", 65),
            ("outro", "lydian", 85),
        )
    ):
        lead_clip, arp_clip = synth_lead_and_arp_pair_loop(
            8,
            variant=variant,
            harmonic_mode=h_mode,
            start_bar_global=start_bar,
            seed=11510 + idx * 17,
        )
        clips[f"synth_lead:{variant}_{h_mode}"] = lead_clip
        clips[f"arp_synth:{variant}_{h_mode}"] = arp_clip

    for idx, (pad_mode, h_mode) in enumerate(
        (
            ("mist", "dorian"),
            ("lush", "dorian"),
            ("sleep", "dorian"),
            ("escape", "lydian"),
            ("outro", "lydian"),
        )
    ):
        clips[f"meadow_pads:{pad_mode}_{h_mode}"] = meadow_pads_loop(
            8, mode=pad_mode, harmonic_mode=h_mode, seed=11610 + idx
        )

    return clips, kick_trigs, snare_trigs


def render_track(  # pylint: disable=too-many-locals,too-many-statements
    output_dir: Path = OUTPUT_DIR,
    export_stems: bool = False,
    quiet: bool = False,
) -> dict:
    """Render the full 96-bar 112 BPM Pacific Meadow track with live-looper FX automation."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    say = (lambda *_a, **_k: None) if quiet else print

    say(
        f"Rendering {TRACK_TITLE} ({TOTAL_BARS} bars / "
        f"{TOTAL_DURATION_SECONDS:.2f}s @ {BPM} BPM, F Dorian -> F Lydian)..."
    )

    say(
        "  [1/7] Synthesizing F Dorian & F Lydian drums, granular perc, bass, morph lead & pads"
    )
    clips, kick_trigs, snare_trigs = _build_clip_library()

    say("  [2/7] Assembling 96-bar timeline aligned to exact integer bar boundaries...")
    tracks: dict[str, np.ndarray] = {
        name: make_stereo_buffer(TOTAL_SAMPLES) for name in TRACK_NAMES
    }
    kick_trigger_full = make_stereo_buffer(TOTAL_SAMPLES)
    snare_trigger_full = make_stereo_buffer(TOTAL_SAMPLES)

    for t_name in TRACK_NAMES:
        clip_bars = 4 if t_name in ("drums_groove", "perc_air") else CYCLE_BARS
        for blk in ARRANGEMENT_GRID[t_name]:
            _place_block(tracks[t_name], clips[f"{t_name}:{blk.clip}"], blk, clip_bars)
            if t_name == "drums_groove":
                _place_block(kick_trigger_full, kick_trigs[blk.clip], blk, clip_bars)
                _place_block(snare_trigger_full, snare_trigs[blk.clip], blk, clip_bars)

    say("  [3/7] Live-looper HPF/LPF knob sweeps, note-repeat rolls, stutters & reverse swell...")
    # 3a) DJ-style resonant HPF builds (40 -> 950 Hz) right before drops (Bars 11-12, 27-28, 63-64)
    for idx, (b0, b1) in enumerate(HPF_BUILD_WINDOWS):
        s0, s1 = bar_to_sample(b0 - 1), bar_to_sample(b1)
        apply_dj_hpf_build(tracks["drums_groove"], s0, s1, seed=12101 + idx)
        apply_dj_hpf_build(tracks["groove_bass"], s0, s1, seed=12111 + idx)

    # 3b) Slow phrase LPF openings/closings (650 <-> 5400 Hz) on meadow_pads & arp_synth
    for idx, (b0, b1) in enumerate(((13, 28), (29, 46), (65, 84))):
        s0, s1 = bar_to_sample(b0 - 1), bar_to_sample(b1)
        n_b = b1 - b0 + 1
        apply_phrase_lpf_breath(
            tracks["meadow_pads"], s0, s1, bars=n_b, low_hz=650.0, high_hz=5400.0,
            seed=12201 + idx,
        )
        apply_phrase_lpf_breath(
            tracks["arp_synth"], s0, s1, bars=n_b, low_hz=720.0, high_hz=5400.0,
            seed=12221 + idx,
        )

    # 3c) 8th-bar 1/16 -> 1/32 ratchet note-repeat rolls on perc_air & arp_synth
    render_turnaround_note_repeat_rolls(
        tracks["perc_air"], tracks["arp_synth"], NOTE_REPEAT_BARS, seed=12301
    )

    # 3d) Bar 20, 36, 76 micro-stutter glitches (2-beat slice + 1-beat open reverb tail)
    apply_micro_stutter_glitches(
        tracks["drums_groove"], tracks["perc_air"], STUTTER_GLITCH_BARS, seed=12401
    )

    # 3e) Momentary AccentFlangerDriveMacro punches on groove_bass (Bars 16, 32, 68, 84)
    apply_momentary_flanger_punches(tracks["groove_bass"], FLANGER_PUNCH_BARS, seed=12501)

    # 3f) Momentary GranularMicroDelay throws on synth_lead phrase endings
    apply_momentary_lead_granular_throws(tracks["synth_lead"], GRANULAR_THROW_BARS, seed=12601)

    # 3g) Bars 47-48 trance_gate_chopper dissolving into Moss Burrow Sleep
    apply_burrow_entry_trance_gate(tracks["meadow_pads"])

    # 3h) Bar 64 pitched reverse swell + slice_and_reverse pull-in into Bar 65 F Lydian climax
    apply_bar64_lydian_reverse_leadin(tracks["synth_lead"], tracks["meadow_pads"])

    say("  [4/7] Applying LockState scene morphs & Moss Burrow Sleep reverb swell...")
    s_i0, s_i1 = bar_to_sample(0), bar_to_sample(12)
    st_mist = LockState("dew_mist", {"meadow_pads": 0.90}, lpf_hz=1550.0, reverb_wet=0.26)
    st_meadow = LockState("wet_meadow", {"meadow_pads": 1.00}, lpf_hz=8800.0, reverb_wet=0.14)
    tracks["meadow_pads"][s_i0:s_i1] = apply_state_morph(
        tracks, st_mist, st_meadow, s_i0, s_i1, curve="cosine", bus_tracks=("meadow_pads",)
    )

    s_b0, s_b1 = bar_to_sample(48), bar_to_sample(64)
    st_stream = LockState("stream_foraging", {"meadow_pads": 0.98}, lpf_hz=7200.0, reverb_wet=0.16)
    st_burrow = LockState("moss_burrow", {"meadow_pads": 0.95}, lpf_hz=2050.0, reverb_wet=0.40)
    tracks["meadow_pads"][s_b0:s_b1] = apply_state_morph(
        tracks, st_stream, st_burrow, s_b0, s_b1, curve="cosine", bus_tracks=("meadow_pads",)
    )
    burrow_wet = np.linspace(0.24, 0.58, s_b1 - s_b0, dtype=np.float32)
    tracks["meadow_pads"][s_b0:s_b1] = stereo_reverb_swell(
        tracks["meadow_pads"][s_b0:s_b1], wet_curve=burrow_wet, feedback=0.82, damp=0.44
    )
    tracks["synth_lead"][s_b0:s_b1] = stereo_reverb_swell(
        tracks["synth_lead"][s_b0:s_b1],
        wet_curve=burrow_wet * np.float32(0.75),
        feedback=0.78,
        damp=0.46,
    )
    tracks["arp_synth"][s_b0:s_b1] = stereo_reverb_swell(
        tracks["arp_synth"][s_b0:s_b1],
        wet_curve=burrow_wet * np.float32(0.80),
        feedback=0.80,
        damp=0.42,
    )

    s_e0, s_e1 = bar_to_sample(64), bar_to_sample(72)
    st_wake = LockState("burrow_wake", {"meadow_pads": 0.92}, lpf_hz=2600.0, reverb_wet=0.24)
    st_escape = LockState("owl_escape", {"meadow_pads": 1.04}, lpf_hz=12500.0, reverb_wet=0.10)
    tracks["meadow_pads"][s_e0:s_e1] = apply_state_morph(
        tracks, st_wake, st_escape, s_e0, s_e1, curve="cosine", bus_tracks=("meadow_pads",)
    )

    say("  [5/7] Running SidechainPumpMatrix & mono <115 Hz groovy bass bus...")
    pump_matrix = SidechainPumpMatrix(
        targets=(
            PumpTarget("sub_bass", depth=0.38, release_ms=115.0, slope=1.15),
            PumpTarget("groove_bass", depth=0.36, release_ms=108.0, slope=1.10),
            PumpTarget("meadow_pads", depth=0.28, release_ms=130.0, slope=1.0),
        ),
        kick_weight=1.0,
        snare_weight=0.30,
        sample_rate=SAMPLE_RATE,
    )
    pumped, _ = pump_matrix.process_stems(tracks, kick_trigger_full, snare_trigger_full)
    tracks["sub_bass"] = pumped["sub_bass"]
    tracks["groove_bass"] = pumped["groove_bass"]
    tracks["meadow_pads"] = pumped["meadow_pads"]

    bass_bus = bass_bus_process(tracks["sub_bass"], tracks["groove_bass"])

    say("  [6/7] Cohesive bus mixing, stereo width sculpting & -1.0 dBFS mastering...")
    master_raw = make_stereo_buffer(TOTAL_SAMPLES)
    for t_name in TRACK_NAMES:
        if t_name in ("sub_bass", "groove_bass"):
            continue
        master_raw += tracks[t_name] * np.float32(TRACK_MIX_GAINS[t_name])
    master_raw += bass_bus * np.float32(BASS_BUS_GAIN)

    master = soft_clip(master_raw * np.float32(0.66), drive=1.18)
    master = stereo_width_sculpt(
        master, sub_mono_hz=115.0, mid_width=1.08, high_width=1.18, sample_rate=SAMPLE_RATE
    )

    end_fade = min(TOTAL_SAMPLES // 12, int(2.6 * SAMPLE_RATE))
    if end_fade > 2:
        fade_curve = 0.5 * (1.0 + np.cos(np.linspace(0.0, np.pi, end_fade, dtype=np.float32)))
        master[-end_fade:] *= fade_curve[:, None]

    peak = float(np.max(np.abs(master)))
    target_peak = 10.0 ** (MASTER_PEAK_DBFS / 20.0)
    norm_scale = target_peak / peak if peak > 1e-9 else 1.0
    master_audio = (master * np.float32(norm_scale)).astype(np.float32)

    say("  [7/7] Writing master.ogg, optional stems (+ stem_bass.ogg) & arrangement_map.json...")
    master_path = output_dir / MASTER_OGG_PATH.name
    map_path = output_dir / ARRANGEMENT_MAP_PATH.name
    write_ogg(master_path, master_audio, sample_rate=SAMPLE_RATE)
    say(f"Wrote master OGG: {master_path}")

    if export_stems:
        stem_scale = np.float32(0.66 * norm_scale)

        def _write_stem(path: Path, audio: np.ndarray) -> None:
            if float(np.max(np.abs(audio))) > 0.98:
                audio = soft_clip(audio, drive=1.10) * np.float32(0.95)
            write_ogg(path, audio, sample_rate=SAMPLE_RATE)
            say(f"Wrote stem OGG:   {path}")

        for t_name in TRACK_NAMES:
            _write_stem(
                output_dir / f"stem_{t_name}.ogg",
                tracks[t_name] * np.float32(TRACK_MIX_GAINS[t_name]) * stem_scale,
            )
        _write_stem(
            output_dir / "stem_bass.ogg",
            bass_bus * np.float32(BASS_BUS_GAIN) * stem_scale,
        )

    arrangement_map = build_arrangement_map()
    with map_path.open("w", encoding="utf-8") as fh:
        json.dump(arrangement_map, fh, indent=2)
    if not quiet:
        print(f"Wrote timeline:   {map_path}")
        print_summary_table(arrangement_map)

    return arrangement_map


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Render the 96-bar 112 BPM Pacific Meadow track with live-looper automation."
    )
    parser.add_argument(
        "--stems",
        action="store_true",
        help="Also export individual stems + combined stem_bass.ogg.",
    )
    return parser.parse_args()


def main() -> None:
    """CLI entrypoint when running tracks/pacific_meadow/song.py directly."""
    args = _parse_args()
    render_track(output_dir=OUTPUT_DIR, export_stems=args.stems, quiet=False)


if __name__ == "__main__":
    main()
