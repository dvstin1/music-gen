# SPDX-License-Identifier: CC-BY-SA-4.0
# Copyright 2026 Dustin Massop
"""Forest Sprint: 76-bar (~02:03) 148 BPM D Major upbeat chiptune renderer."""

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
from tracks.forest_sprint.config import (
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
from tracks.forest_sprint.patterns import (
    drums_chip_loop,
    modern_pad_glow_loop,
    render_counterpoint_8bars,
    render_summit_finale_8bars,
    render_victory_fanfare_4bars,
    triangle_bass_loop,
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


# 6 Sections spanning exact 76 bars (~123.24s / 02:03 at 148 BPM)
SECTIONS: tuple[SectionSpec, ...] = (
    SectionSpec(
        "Stage 1: Full-Speed Launch",
        1,
        16,
        (1.12, 1.16),
        "Full-Speed Bar 1 Launch + 25% Pulse",
        "full_speed_launch",
        "Instant 148 BPM start with main D-major lead_pulse hook, counter_harmony, triangle_bass & drums",
    ),
    SectionSpec(
        "Stage 2: Canopy Counterpoint Chorus",
        17,
        32,
        (1.16, 1.20),
        "Twin-Harmonized Chorus + 48 Hz Arp",
        "canopy_counterpoint_chorus",
        "Full arrangement with octave-doubled 12.5% chorus lift, chord-tone answers & chip_arp_sparkle",
    ),
    SectionSpec(
        "Stage 3A: Breakdown — Minimal Playful Core",
        33,
        40,
        (1.06, 1.08),
        "Stripped Triangle + Hats/Rim + Chimes",
        "breakdown_3a_minimal",
        "Heavy kicks/leads drop out for bouncy triangle_bass, closed hats/rim clicks & music-box plucks",
    ),
    SectionSpec(
        "Stage 3B: Breakdown — Counterpoint & Bass Lift",
        41,
        48,
        (1.08, 1.14),
        "Counter-Harmony + Octave Bass + Pad",
        "breakdown_3b_lift",
        "Layers playful counter_harmony answers, warmer octave triangle_bass, light kicks & pad swell",
    ),
    SectionSpec(
        "Stage 3C: Breakdown — Rising Build & Drum Roll",
        49,
        56,
        (1.14, 1.22),
        "Rising Lead + 1/16->1/32 Snare Roll",
        "breakdown_3c -> summit_overdrive",
        "Layers rising lead_pulse, accelerating 1/16->1/32 snare build & Bar 56 beat-repeat turnaround",
    ),
    SectionSpec(
        "Stage 4: Summit Overdrive & Cadence",
        57,
        76,
        (1.22, 1.26),
        "All 6 Layers + Triumphant D Cadence",
        "summit_overdrive -> cadence",
        "Full-speed triumphant return with all 6 layers locked together & decisive Bar 76 D-major cadence",
    ),
)

ARRANGEMENT_GRID: dict[str, tuple[TrackBlock, ...]] = {
    "drums_chip": (
        TrackBlock(1, 16, "drums_sprint", 1.00, 1.00),
        TrackBlock(17, 32, "drums_canopy", 1.00, 1.02),
        TrackBlock(33, 40, "drums_bd_3a", 0.90, 0.94),
        TrackBlock(41, 48, "drums_bd_3b", 0.92, 0.98),
        TrackBlock(49, 56, "drums_bd_3c", 0.96, 1.06),
        TrackBlock(57, 68, "drums_overdrive", 1.04, 1.06),
        TrackBlock(69, 76, "drums_cadence", 1.04, 1.06),
    ),
    "triangle_bass": (
        TrackBlock(1, 16, "bass_sprint", 1.00, 1.00),
        TrackBlock(17, 32, "bass_canopy", 1.00, 1.02),
        TrackBlock(33, 40, "bass_bd_3a", 0.88, 0.92),
        TrackBlock(41, 48, "bass_bd_3b", 0.92, 0.98),
        TrackBlock(49, 56, "bass_bd_3c", 0.96, 1.02),
        TrackBlock(57, 68, "bass_overdrive", 1.04, 1.06),
        TrackBlock(69, 76, "bass_cadence", 1.04, 1.08),
    ),
    "lead_pulse": (
        TrackBlock(1, 16, "lead_sprint", 1.00, 1.02),
        TrackBlock(17, 32, "lead_canopy", 1.00, 1.04),
        # Stage 3A (33-40) & Stage 3B (41-48): lead_pulse rests so playful core & counter shine
        TrackBlock(49, 56, "lead_bd_3c", 0.78, 1.02),
        TrackBlock(57, 64, "lead_overdrive", 1.04, 1.053),
        TrackBlock(65, 72, "lead_summit_finale", 1.06, 1.08),
        TrackBlock(73, 76, "lead_victory_fanfare", 1.08, 1.10),
    ),
    "counter_harmony": (
        TrackBlock(1, 16, "counter_sprint", 0.94, 1.00),
        TrackBlock(17, 32, "counter_canopy", 1.00, 1.04),
        # Stage 3A (33-40): stripped to bass + ticks + chimes; Stage 3B (41-48) enters playfully
        TrackBlock(41, 48, "counter_bd_3b", 0.86, 0.98),
        TrackBlock(49, 56, "counter_bd_3c", 0.94, 1.04),
        TrackBlock(57, 64, "counter_overdrive", 1.04, 1.067),
        TrackBlock(65, 72, "counter_summit_finale", 1.06, 1.08),
        TrackBlock(73, 76, "counter_victory_fanfare", 1.08, 1.10),
    ),
    "chip_arp_sparkle": (
        TrackBlock(9, 16, "arp_sprint", 0.78, 0.92),
        TrackBlock(17, 32, "arp_canopy", 0.96, 1.02),
        TrackBlock(33, 40, "arp_bd_3a", 0.98, 1.04),
        TrackBlock(41, 48, "arp_bd_3b", 0.96, 1.04),
        TrackBlock(49, 56, "arp_bd_3c", 1.00, 1.08),
        TrackBlock(57, 64, "arp_overdrive", 1.04, 1.067),
        TrackBlock(65, 72, "arp_summit_finale", 1.06, 1.08),
        TrackBlock(73, 76, "arp_victory_fanfare", 1.06, 1.10),
    ),
    "modern_pad_glow": (
        TrackBlock(17, 32, "pad_warm", 0.88, 0.98),
        # Stage 3A stays dry & playful; Stage 3B-3C swells warm stereo glow underneath
        TrackBlock(41, 48, "pad_breakdown", 0.76, 1.04),
        TrackBlock(49, 56, "pad_breakdown", 1.00, 1.10),
        TrackBlock(57, 68, "pad_overdrive", 1.00, 1.06),
        TrackBlock(69, 76, "pad_cadence", 1.04, 1.00),
    ),
}

# 80/20 retro-modern mix balance: crisp chip drums, NES triangle & pulse counterpoint lead front;
# warm stereo pad bed sits gently underneath (~20% modern polish)
TRACK_MIX_GAINS: dict[str, float] = {
    "drums_chip": 1.00,
    "triangle_bass": 0.98,
    "lead_pulse": 0.94,
    "counter_harmony": 0.78,
    "chip_arp_sparkle": 0.68,
    "modern_pad_glow": 0.34,
}

STRUCTURAL_CUTOUTS: tuple[tuple[int, float, float, str], ...] = (
    (32, 3.0, 4.0, "breakdown_entry_breath"),
    (56, 2.0, 4.0, "pre_summit_bass_lift"),
)

TURNAROUND_BARS: tuple[tuple[int, str], ...] = (
    (16, "effect_beat_repeat_16th"),
    (32, "clearing_entry_stutter"),
    (40, "stage_3b_counterpoint_entry"),
    (48, "stage_3c_lead_build_entry"),
    (56, "breakdown_snare_roll_and_beat_repeat"),
    (68, "summit_cadence_pickup"),
    (76, "triumphant_d_major_cadence"),
)

KNOB_AUTOMATIONS: tuple[dict, ...] = (
    {
        "name": "Stage 1 Full-Speed Launch",
        "start_bar": 1,
        "end_bar": 16,
        "target": "lead_pulse + triangle_bass",
        "range": "148 BPM Bar 1 Beat 1 | 25% D-Major hook",
    },
    {
        "name": "Stage 2 Canopy Chorus Lift",
        "start_bar": 17,
        "end_bar": 32,
        "target": "lead_pulse + counter_harmony + chip_arp_sparkle",
        "range": "12.5% octave chorus + 48 Hz chip arp",
    },
    {
        "name": "Stage 3A Minimal Playful Core",
        "start_bar": 33,
        "end_bar": 40,
        "target": "triangle_bass + drums_chip + chip_arp_sparkle",
        "range": "Zero heavy kick/lead | bouncy bass & music-box chimes",
    },
    {
        "name": "Stage 3B Counterpoint & Bass Lift",
        "start_bar": 41,
        "end_bar": 48,
        "target": "counter_harmony + triangle_bass + modern_pad_glow",
        "range": "Chord-tone answers + octave bass + pad swell",
    },
    {
        "name": "Stage 3C Rising Build & Snare Roll",
        "start_bar": 49,
        "end_bar": 56,
        "target": "lead_pulse + drums_chip + chip_arp_sparkle",
        "range": "1/16 -> 1/32 snare roll + Bar 56 beat repeat",
    },
    {
        "name": "Stage 4 Summit Overdrive & Cadence",
        "start_bar": 57,
        "end_bar": 76,
        "target": "all_voices",
        "range": "All 6 layers full speed -> Bar 76 D6 cadence",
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

    # Very short 4 ms anti-click edges preserve crisp Bar 1 Beat 1 transient punch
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
    target_names: tuple[str, ...] = ("drums_chip", "chip_arp_sparkle"),
    beats_span: float = 2.0,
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
    """Build full 144-bar timestamp, section & telemetry map for player.py & visualizer."""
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
        "bpm_display": f"{BPM} BPM (Upbeat Chiptune)",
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
    """Print the 6-section arrangement summary table."""
    print()
    print("=" * 108)
    print(
        f"  FOREST SPRINT — {BPM} BPM | {ROOT_NOTE} Major | "
        f"{TOTAL_BARS} Bars | {arrangement_map['duration_seconds']:.2f}s "
        f"({arrangement_map['duration_formatted']})"
    )
    print("=" * 108)
    print(f"  {'SECTION':<48} {'BARS':<9} {'TIME SPAN':<17} KNOB FOCUS")
    print("-" * 108)
    for sec in arrangement_map["sections"]:
        span = f"{sec['start_bar']:>3d}-{sec['end_bar']:<3d}"
        tspan = f"{sec['start_time']} - {sec['end_time']}"
        print(f"  {sec['name']:<48} {span:<9} {tspan:<17} {sec['knob_focus']}")
    print("=" * 108)
    print()


def render_track(  # pylint: disable=too-many-locals,too-many-statements,too-many-branches
    output_dir: Path = OUTPUT_DIR,
    export_stems: bool = False,
    quiet: bool = False,
) -> dict:
    """Render the full 76-bar (~02:03) Forest Sprint upbeat chiptune track to OGG."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if not quiet:
        print(
            f"Rendering {TRACK_TITLE} ({TOTAL_BARS} bars / {TOTAL_DURATION_SECONDS:.2f}s @ {BPM} BPM)..."
        )

    # 1) Build clip library across all 6 layers & 3-stage breakdown build
    if not quiet:
        print("  [1/6] Crisp 8-bit chiptune drums (LFSR noise, 3-stage breakdown & parallel glue)...")
    d_sprint, sc_sprint = drums_chip_loop(8, mode="sprint", seed=7501)
    d_canopy, sc_canopy = drums_chip_loop(8, mode="canopy", seed=7502)
    d_bd_3a, sc_bd_3a = drums_chip_loop(8, mode="breakdown_3a", seed=7503)
    d_bd_3b, sc_bd_3b = drums_chip_loop(8, mode="breakdown_3b", seed=7504)
    d_bd_3c, sc_bd_3c = drums_chip_loop(8, mode="breakdown_3c", seed=7505)
    d_overdrive, sc_overdrive = drums_chip_loop(8, mode="overdrive", seed=7506)
    d_cadence, sc_cadence = drums_chip_loop(8, mode="cadence", seed=7507)

    if not quiet:
        print("  [2/6] 16-step 4-bit NES triangle bass (80% crunch + 20% clean mono sub)...")
    b_sprint = triangle_bass_loop(8, mode="sprint", seed=7601)
    b_canopy = triangle_bass_loop(8, mode="canopy", seed=7602)
    b_bd_3a = triangle_bass_loop(8, mode="breakdown_3a", seed=7603)
    b_bd_3b = triangle_bass_loop(8, mode="breakdown_3b", seed=7604)
    b_bd_3c = triangle_bass_loop(8, mode="breakdown_3c", seed=7605)
    b_overdrive = triangle_bass_loop(8, mode="overdrive", seed=7606)
    b_cadence = triangle_bass_loop(8, mode="cadence", seed=7607)

    if not quiet:
        print("  [3/6] Pure D-Major lead_pulse, chord-tone counter_harmony & chip_arp_sparkle...")
    l_sprint, c_sprint, a_sprint = render_counterpoint_8bars(variant="sprint", start_bar=1, seed=7701)
    l_canopy, c_canopy, a_canopy = render_counterpoint_8bars(variant="canopy", start_bar=17, seed=7702)
    _, _, a_bd_3a = render_counterpoint_8bars(variant="breakdown_3a", start_bar=33, seed=7703)
    _, c_bd_3b, a_bd_3b = render_counterpoint_8bars(variant="breakdown_3b", start_bar=41, seed=7704)
    l_bd_3c, c_bd_3c, a_bd_3c = render_counterpoint_8bars(variant="breakdown_3c", start_bar=49, seed=7705)
    l_over, c_over, a_over = render_counterpoint_8bars(variant="overdrive", start_bar=57, seed=7706)
    l_fin, c_fin, a_fin = render_summit_finale_8bars(start_bar=65, seed=7765)
    l_vic, c_vic, a_vic = render_victory_fanfare_4bars(start_bar=73, seed=7773)

    clip_lib: dict[str, np.ndarray] = {
        "drums_sprint": d_sprint,
        "drums_canopy": d_canopy,
        "drums_bd_3a": d_bd_3a,
        "drums_bd_3b": d_bd_3b,
        "drums_bd_3c": d_bd_3c,
        "drums_overdrive": d_overdrive,
        "drums_cadence": d_cadence,
        "bass_sprint": b_sprint,
        "bass_canopy": b_canopy,
        "bass_bd_3a": b_bd_3a,
        "bass_bd_3b": b_bd_3b,
        "bass_bd_3c": b_bd_3c,
        "bass_overdrive": b_overdrive,
        "bass_cadence": b_cadence,
        "lead_sprint": l_sprint,
        "lead_canopy": l_canopy,
        "lead_bd_3c": l_bd_3c,
        "lead_overdrive": l_over,
        "lead_summit_finale": l_fin,
        "lead_victory_fanfare": l_vic,
        "counter_sprint": c_sprint,
        "counter_canopy": c_canopy,
        "counter_bd_3b": c_bd_3b,
        "counter_bd_3c": c_bd_3c,
        "counter_overdrive": c_over,
        "counter_summit_finale": c_fin,
        "counter_victory_fanfare": c_vic,
        "arp_sprint": a_sprint,
        "arp_canopy": a_canopy,
        "arp_bd_3a": a_bd_3a,
        "arp_bd_3b": a_bd_3b,
        "arp_bd_3c": a_bd_3c,
        "arp_overdrive": a_over,
        "arp_summit_finale": a_fin,
        "arp_victory_fanfare": a_vic,
        "pad_warm": modern_pad_glow_loop(8, mode="warm"),
        "pad_breakdown": modern_pad_glow_loop(8, mode="breakdown"),
        "pad_overdrive": modern_pad_glow_loop(8, mode="overdrive"),
        "pad_cadence": modern_pad_glow_loop(8, mode="cadence"),
    }

    sc_clips: dict[str, np.ndarray] = {
        "drums_sprint": sc_sprint,
        "drums_canopy": sc_canopy,
        "drums_bd_3a": sc_bd_3a,
        "drums_bd_3b": sc_bd_3b,
        "drums_bd_3c": sc_bd_3c,
        "drums_overdrive": sc_overdrive,
        "drums_cadence": sc_cadence,
    }

    # 2) Assemble 76-bar timeline buffers
    tracks: dict[str, np.ndarray] = {name: make_stereo_buffer(TOTAL_SAMPLES) for name in TRACK_NAMES}
    sc_trigger = make_stereo_buffer(TOTAL_SAMPLES)

    for t_name in TRACK_NAMES:
        for blk in ARRANGEMENT_GRID[t_name]:
            _place_block(tracks[t_name], clip_lib[blk.clip], blk)
            if t_name == "drums_chip":
                _place_block(sc_trigger, sc_clips[blk.clip], blk)

    # 3) Perform FX: Stage 3B-3C LockState pad swell & crisp beat-repeat turnarounds
    if not quiet:
        print("  [4/6] Applying Stage 3B-3C LockState pad swell & Bar 56 beat-repeat turnaround...")

    # Stage 3B-3C (Bars 41-56): warm pad shimmer swelling cleanly toward Bar 57 Summit Overdrive
    s_bd0, s_bd1 = bar_to_sample(40), bar_to_sample(56)
    st_clear_in = LockState("clearing_in", {"modern_pad_glow": 0.88}, lpf_hz=2200.0, reverb_wet=0.18)
    st_clear_out = LockState("clearing_out", {"modern_pad_glow": 1.12}, lpf_hz=7200.0, reverb_wet=0.28)
    tracks["modern_pad_glow"][s_bd0:s_bd1] = apply_state_morph(
        tracks, st_clear_in, st_clear_out, s_bd0, s_bd1, curve="cosine", bus_tracks=("modern_pad_glow",)
    )

    # Beat-repeat chip turnarounds on Bars 16, 32, and Bar 56 launching cleanly into Summit Overdrive
    _apply_beat_repeat_bar(
        tracks, 16, target_names=("drums_chip", "chip_arp_sparkle"), beats_span=1.0
    )
    _apply_beat_repeat_bar(tracks, 32, target_names=("drums_chip",), beats_span=1.0)
    _apply_beat_repeat_bar(
        tracks, 56, target_names=("chip_arp_sparkle", "lead_pulse"), beats_span=1.5
    )

    # 4) Light modern sidechain breathing on pad & arp (preserving dry 80% chip punch)
    if not quiet:
        print("  [5/6] Light sidechain breathing, mono <120 Hz bass lock & stereo_width_sculpt...")
    sc_pad = compute_sidechain_envelope(sc_trigger, duck_depth=0.30, release_ms=90.0)
    sc_arp = compute_sidechain_envelope(sc_trigger, duck_depth=0.14, release_ms=70.0)

    tracks["modern_pad_glow"] *= sc_pad[:, np.newaxis]
    tracks["chip_arp_sparkle"] *= sc_arp[:, np.newaxis]

    # Re-assert strictly mono triangle_bass (< 120 Hz mono rock-solid)
    bass_mono = (0.5 * (tracks["triangle_bass"][:, 0] + tracks["triangle_bass"][:, 1])).astype(
        np.float32
    )
    tracks["triangle_bass"][:, 0] = bass_mono
    tracks["triangle_bass"][:, 1] = bass_mono

    # 5) Sum all 6 layers with 80/20 retro-modern balance & gentle master polish
    master_raw = make_stereo_buffer(TOTAL_SAMPLES)
    for t_name in TRACK_NAMES:
        master_raw += tracks[t_name] * np.float32(TRACK_MIX_GAINS[t_name])

    master_sculpted = stereo_width_sculpt(
        master_raw, sub_mono_hz=120.0, mid_width=1.08, high_width=1.18, sample_rate=SAMPLE_RATE
    )
    master_glued = soft_clip(master_sculpted * np.float32(0.76), drive=1.18)

    # Clean 0.35s end micro-fade after decisive Bar 76 D-major cadence ring
    end_fade = min(TOTAL_SAMPLES // 20, int(0.35 * SAMPLE_RATE))
    if end_fade > 2:
        fade_curve = 0.5 * (1.0 + np.cos(np.linspace(0.0, np.pi, end_fade, dtype=np.float32)))
        master_glued[-end_fade:] *= fade_curve[:, np.newaxis]

    peak = float(np.max(np.abs(master_glued)))
    target_peak = 10.0 ** (-1.0 / 20.0)
    norm_scale = target_peak / peak if peak > 1e-9 else 1.0
    master_audio = (master_glued * np.float32(norm_scale)).astype(np.float32)

    # 6) Export master.ogg, optional stems (+ stem_bass.ogg), and arrangement_map.json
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

        # Export stem_bass.ogg mapped to triangle_bass for visualizer compatibility
        bass_stem_path = output_dir / "stem_bass.ogg"
        bass_stem = tracks["triangle_bass"] * np.float32(TRACK_MIX_GAINS["triangle_bass"]) * stem_scale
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
        description="Render the 76-bar (~02:03) 148 BPM Forest Sprint upbeat chiptune track."
    )
    parser.add_argument(
        "--stems",
        action="store_true",
        help="Also export individual stems + stem_bass.ogg.",
    )
    return parser.parse_args()


def main() -> None:
    """CLI entrypoint when running tracks/forest_sprint/song.py directly."""
    args = _parse_args()
    render_track(output_dir=OUTPUT_DIR, export_stems=args.stems, quiet=False)


if __name__ == "__main__":
    main()
