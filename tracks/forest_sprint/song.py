# SPDX-License-Identifier: CC-BY-SA-4.0
# Copyright 2026 Dustin Massop
"""Forest Sprint: 144-bar (~03:53) 148 BPM D Major / Mixolydian upbeat chiptune renderer."""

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
    make_breakdown_exit_fill_1bar,
    modern_pad_glow_loop,
    render_counterpoint_8bars,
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


# 5 Sections spanning exact 144 bars (~233.51s / 03:53 at 148 BPM)
SECTIONS: tuple[SectionSpec, ...] = (
    SectionSpec(
        "Stage 1: Trailhead Sprint",
        1,
        32,
        (1.12, 1.16),
        "Full-Speed Bar 1 Launch + Duty Switch",
        "trailhead_sprint",
        "Immediate 148 BPM launch with bouncy NES triangle bass, crisp 8-bit drums & catchy pulse hook",
    ),
    SectionSpec(
        "Stage 2: Canopy Counterpoint",
        33,
        64,
        (1.16, 1.20),
        "3-Voice Counterpoint + 48 Hz Arp",
        "canopy_counterpoint",
        "All 3 melodic chip voices interlock over driving 8-bit drums and 20% modern stereo glue",
    ),
    SectionSpec(
        "Stage 3: Sunlit Clearing Breakdown",
        65,
        80,
        (1.06, 1.12),
        "Shimmering 1/32 Chip Arp + Bar 80 Fill",
        "sunlit_clearing -> second_wind",
        "~26s breakdown: kicks drop out for shimmering chip chimes, soft triangle bass & Bar 80 snare fill",
    ),
    SectionSpec(
        "Stage 4: Second Wind Return",
        81,
        112,
        (1.18, 1.22),
        "Twin-Harmonized Leads + 54 Hz Arp",
        "second_wind_return",
        "Slams straight back to full speed on Bar 81 with twin-harmonized 3rd/6th leads & energized arps",
    ),
    SectionSpec(
        "Stage 5: Summit Overdrive & Cadence",
        113,
        144,
        (1.22, 1.26),
        "60 Hz Arp + 16th Chip Fills + D Cadence",
        "summit_overdrive -> cadence",
        "Peak multi-voice counterpoint, rapid 16th-note chip fills, and decisive triumphant D-major cadence",
    ),
)

ARRANGEMENT_GRID: dict[str, tuple[TrackBlock, ...]] = {
    "drums_chip": (
        TrackBlock(1, 32, "drums_sprint", 1.00, 1.00),
        TrackBlock(33, 64, "drums_canopy", 1.00, 1.02),
        TrackBlock(65, 79, "drums_breakdown", 0.84, 0.90),
        TrackBlock(80, 80, "drums_break_fill", 0.96, 1.05),
        TrackBlock(81, 112, "drums_return", 1.02, 1.04),
        TrackBlock(113, 136, "drums_overdrive", 1.04, 1.06),
        TrackBlock(137, 144, "drums_cadence", 1.04, 1.06),
    ),
    "triangle_bass": (
        TrackBlock(1, 32, "bass_sprint", 1.00, 1.00),
        TrackBlock(33, 64, "bass_canopy", 1.00, 1.02),
        TrackBlock(65, 79, "bass_breakdown", 0.78, 0.84),
        TrackBlock(81, 112, "bass_return", 1.02, 1.04),
        TrackBlock(113, 136, "bass_overdrive", 1.04, 1.06),
        TrackBlock(137, 144, "bass_cadence", 1.04, 1.08),
    ),
    "lead_pulse": (
        TrackBlock(1, 32, "lead_sprint", 1.00, 1.02),
        TrackBlock(33, 64, "lead_canopy", 1.00, 1.04),
        TrackBlock(65, 80, "lead_breakdown", 0.82, 0.90),
        TrackBlock(81, 112, "lead_return", 1.02, 1.05),
        TrackBlock(113, 136, "lead_overdrive", 1.04, 1.06),
        TrackBlock(137, 144, "lead_cadence", 1.06, 1.08),
    ),
    "counter_harmony": (
        TrackBlock(1, 32, "counter_sprint", 0.92, 1.00),
        TrackBlock(33, 64, "counter_canopy", 1.00, 1.04),
        TrackBlock(65, 79, "counter_breakdown", 0.74, 0.84),
        TrackBlock(81, 112, "counter_return", 1.02, 1.06),
        TrackBlock(113, 136, "counter_overdrive", 1.04, 1.08),
        TrackBlock(137, 144, "counter_cadence", 1.06, 1.08),
    ),
    "chip_arp_sparkle": (
        TrackBlock(17, 32, "arp_sprint", 0.82, 0.96),
        TrackBlock(33, 64, "arp_canopy", 0.96, 1.02),
        TrackBlock(65, 80, "arp_breakdown", 1.02, 1.08),
        TrackBlock(81, 112, "arp_return", 1.00, 1.04),
        TrackBlock(113, 136, "arp_overdrive", 1.04, 1.08),
        TrackBlock(137, 144, "arp_cadence", 1.04, 1.08),
    ),
    "modern_pad_glow": (
        TrackBlock(17, 32, "pad_warm", 0.72, 0.90),
        TrackBlock(33, 64, "pad_warm", 0.90, 0.98),
        TrackBlock(65, 80, "pad_breakdown", 0.98, 1.08),
        TrackBlock(81, 112, "pad_warm", 0.92, 1.00),
        TrackBlock(113, 136, "pad_overdrive", 1.00, 1.06),
        TrackBlock(137, 144, "pad_cadence", 1.04, 1.00),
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
    (64, 3.0, 4.0, "clearing_breath_cutout"),
    (80, 0.0, 4.0, "bass_drop_into_second_wind"),
)

TURNAROUND_BARS: tuple[tuple[int, str], ...] = (
    (16, "chip_tom_turnaround"),
    (32, "effect_beat_repeat_16th"),
    (48, "canopy_chip_fill"),
    (64, "clearing_entry_stutter"),
    (80, "breakdown_snare_fill_and_beat_repeat"),
    (96, "effect_beat_repeat_16th"),
    (112, "overdrive_launch_stutter"),
    (128, "summit_16th_chip_fill"),
    (144, "triumphant_d_major_cadence"),
)

KNOB_AUTOMATIONS: tuple[dict, ...] = (
    {
        "name": "Trailhead Full-Speed Launch",
        "start_bar": 1,
        "end_bar": 32,
        "target": "lead_pulse + triangle_bass",
        "range": "148 BPM Bar 1 Beat 1 | 12.5/25/50% duty",
    },
    {
        "name": "Canopy 3-Voice Counterpoint",
        "start_bar": 33,
        "end_bar": 64,
        "target": "lead_pulse + counter_harmony + chip_arp_sparkle",
        "range": "48 Hz chip arp + stereo_width_sculpt",
    },
    {
        "name": "Sunlit Clearing Breakdown Shimmer",
        "start_bar": 65,
        "end_bar": 80,
        "target": "chip_arp_sparkle + modern_pad_glow",
        "range": "Zero heavy kick | 1/32 chimes + Bar 80 fill",
    },
    {
        "name": "Second Wind Twin-Harmony Return",
        "start_bar": 81,
        "end_bar": 112,
        "target": "lead_pulse + counter_harmony",
        "range": "Instant full-speed slam | 3rd/6th twin leads",
    },
    {
        "name": "Summit Overdrive & D-Major Cadence",
        "start_bar": 113,
        "end_bar": 144,
        "target": "all_voices",
        "range": "60 Hz chip arp + 16th fills -> D6 cadence",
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
    """Print the 5-section arrangement summary table."""
    print()
    print("=" * 100)
    print(
        f"  FOREST SPRINT — {BPM} BPM | {ROOT_NOTE} Major / Mixolydian | "
        f"{TOTAL_BARS} Bars | {arrangement_map['duration_seconds']:.2f}s "
        f"({arrangement_map['duration_formatted']})"
    )
    print("=" * 100)
    print(f"  {'SECTION':<38} {'BARS':<9} {'TIME SPAN':<17} KNOB FOCUS")
    print("-" * 100)
    for sec in arrangement_map["sections"]:
        span = f"{sec['start_bar']:>3d}-{sec['end_bar']:<3d}"
        tspan = f"{sec['start_time']} - {sec['end_time']}"
        print(f"  {sec['name']:<38} {span:<9} {tspan:<17} {sec['knob_focus']}")
    print("=" * 100)
    print()


def render_track(  # pylint: disable=too-many-locals,too-many-statements,too-many-branches
    output_dir: Path = OUTPUT_DIR,
    export_stems: bool = False,
    quiet: bool = False,
) -> dict:
    """Render the full 144-bar (~03:53) Forest Sprint upbeat chiptune track to OGG."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if not quiet:
        print(
            f"Rendering {TRACK_TITLE} ({TOTAL_BARS} bars / {TOTAL_DURATION_SECONDS:.2f}s @ {BPM} BPM)..."
        )

    # 1) Build clip library across all 6 layers
    if not quiet:
        print("  [1/6] Crisp 8-bit chiptune drums (LFSR noise, choked hats & parallel glue)...")
    d_sprint, sc_sprint = drums_chip_loop(8, mode="sprint", seed=7501)
    d_canopy, sc_canopy = drums_chip_loop(8, mode="canopy", seed=7502)
    d_break, sc_break = drums_chip_loop(8, mode="breakdown", seed=7503)
    d_break_fill = make_breakdown_exit_fill_1bar(seed=7599)
    d_return, sc_return = drums_chip_loop(8, mode="return", seed=7504)
    d_overdrive, sc_overdrive = drums_chip_loop(8, mode="overdrive", seed=7505)
    d_cadence, sc_cadence = drums_chip_loop(8, mode="cadence", seed=7506)

    if not quiet:
        print("  [2/6] 16-step 4-bit NES triangle bass (80% crunch + 20% clean mono sub)...")
    b_sprint = triangle_bass_loop(8, mode="sprint", seed=7601)
    b_canopy = triangle_bass_loop(8, mode="canopy", seed=7602)
    b_break = triangle_bass_loop(8, mode="breakdown", seed=7603)
    b_return = triangle_bass_loop(8, mode="return", seed=7604)
    b_overdrive = triangle_bass_loop(8, mode="overdrive", seed=7605)
    b_cadence = triangle_bass_loop(8, mode="cadence", seed=7606)

    if not quiet:
        print("  [3/6] 3-Voice ChiptuneCounterpointEngine (Lead Pulse, Counter Square, Chip Arp)...")
    l_sprint, c_sprint, a_sprint = render_counterpoint_8bars(variant="sprint", start_bar=1, seed=7701)
    l_canopy, c_canopy, a_canopy = render_counterpoint_8bars(variant="canopy", start_bar=33, seed=7702)
    l_break, c_break, a_break = render_counterpoint_8bars(variant="breakdown", start_bar=65, seed=7703)
    l_return, c_return, a_return = render_counterpoint_8bars(variant="return", start_bar=81, seed=7704)
    l_over, c_over, a_over = render_counterpoint_8bars(variant="overdrive", start_bar=113, seed=7705)
    l_cad, c_cad, a_cad = render_counterpoint_8bars(variant="cadence", start_bar=137, seed=7706)

    clip_lib: dict[str, np.ndarray] = {
        "drums_sprint": d_sprint,
        "drums_canopy": d_canopy,
        "drums_breakdown": d_break,
        "drums_break_fill": d_break_fill,
        "drums_return": d_return,
        "drums_overdrive": d_overdrive,
        "drums_cadence": d_cadence,
        "bass_sprint": b_sprint,
        "bass_canopy": b_canopy,
        "bass_breakdown": b_break,
        "bass_return": b_return,
        "bass_overdrive": b_overdrive,
        "bass_cadence": b_cadence,
        "lead_sprint": l_sprint,
        "lead_canopy": l_canopy,
        "lead_breakdown": l_break,
        "lead_return": l_return,
        "lead_overdrive": l_over,
        "lead_cadence": l_cad,
        "counter_sprint": c_sprint,
        "counter_canopy": c_canopy,
        "counter_breakdown": c_break,
        "counter_return": c_return,
        "counter_overdrive": c_over,
        "counter_cadence": c_cad,
        "arp_sprint": a_sprint,
        "arp_canopy": a_canopy,
        "arp_breakdown": a_break,
        "arp_return": a_return,
        "arp_overdrive": a_over,
        "arp_cadence": a_cad,
        "pad_warm": modern_pad_glow_loop(8, mode="warm"),
        "pad_breakdown": modern_pad_glow_loop(8, mode="breakdown"),
        "pad_overdrive": modern_pad_glow_loop(8, mode="overdrive"),
        "pad_cadence": modern_pad_glow_loop(8, mode="cadence"),
    }

    sc_clips: dict[str, np.ndarray] = {
        "drums_sprint": sc_sprint,
        "drums_canopy": sc_canopy,
        "drums_breakdown": sc_break,
        "drums_break_fill": make_stereo_buffer(SAMPLES_PER_BAR),
        "drums_return": sc_return,
        "drums_overdrive": sc_overdrive,
        "drums_cadence": sc_cadence,
    }

    # 2) Assemble 144-bar timeline buffers
    tracks: dict[str, np.ndarray] = {name: make_stereo_buffer(TOTAL_SAMPLES) for name in TRACK_NAMES}
    sc_trigger = make_stereo_buffer(TOTAL_SAMPLES)

    for t_name in TRACK_NAMES:
        for blk in ARRANGEMENT_GRID[t_name]:
            _place_block(tracks[t_name], clip_lib[blk.clip], blk)
            if t_name == "drums_chip":
                _place_block(sc_trigger, sc_clips[blk.clip], blk)

    # 3) Perform FX: Breakdown LockState shimmer morph & crisp beat-repeat turnarounds
    if not quiet:
        print("  [4/6] Applying Sunlit Clearing LockState shimmer & beat-repeat turnarounds...")

    # Sunlit Clearing Breakdown (Bars 65-80): gentle sunlit pad shimmer opening toward Bar 81 return
    s_bd0, s_bd1 = bar_to_sample(64), bar_to_sample(80)
    st_clear_in = LockState("clearing_in", {"modern_pad_glow": 0.92}, lpf_hz=2600.0, reverb_wet=0.20)
    st_clear_out = LockState("clearing_out", {"modern_pad_glow": 1.08}, lpf_hz=6800.0, reverb_wet=0.28)
    tracks["modern_pad_glow"][s_bd0:s_bd1] = apply_state_morph(
        tracks, st_clear_in, st_clear_out, s_bd0, s_bd1, curve="cosine", bus_tracks=("modern_pad_glow",)
    )

    # Beat-repeat chip turnarounds on Bars 32, 64, 80, 96, 112
    for rep_bar in (32, 96, 112):
        _apply_beat_repeat_bar(tracks, rep_bar, target_names=("drums_chip", "chip_arp_sparkle"), beats_span=1.0)
    _apply_beat_repeat_bar(tracks, 64, target_names=("drums_chip",), beats_span=1.0)
    # Bar 80: crisp beat-repeat stutter on chip_arp_sparkle over the accelerating snare buildup
    _apply_beat_repeat_bar(tracks, 80, target_names=("chip_arp_sparkle",), beats_span=1.5)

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

    # Clean 0.35s end micro-fade after decisive Bar 144 D-major cadence ring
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
        description="Render the 144-bar (~03:53) 148 BPM Forest Sprint upbeat chiptune track."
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
