# SPDX-License-Identifier: CC-BY-SA-4.0
# Copyright 2026 Dustin Massop
"""Pacific Meadow: 96-bar (~03:46) 102 BPM F Dorian / Mixolydian ambient electronica renderer."""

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
)
from tracks.pacific_meadow.patterns import (
    CYCLE_BARS,
    bass_bus_process,
    drums_ambient_loop,
    kalimba_and_bell_pair_loop,
    meadow_pads_loop,
    perc_foliage_loop,
    sub_bass_loop,
    warm_mid_bass_loop,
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


# 6 Sections spanning exact 96 bars (~225.88s / ~03:46 at 102 BPM)
SECTIONS: tuple[SectionSpec, ...] = (
    SectionSpec(
        "Dew & Mist Intro",
        1,
        12,
        "LockState Mist Open + Granular Droplets",
        "dew_mist -> wet_meadow",
        "wet_meadow",
        "Lush chorus pads, E(5,16) wood-xylophone droplets & soft brushed shaker mist",
    ),
    SectionSpec(
        "Wet Meadow Bound",
        13,
        28,
        "0.55-Swing Pocket + Kalimba Hook Entry",
        "wet_meadow -> stream_foraging",
        "wet_meadow",
        "Warm sub/mid bass and dusty groove lock under the singable F Dorian kalimba hook",
    ),
    SectionSpec(
        "Stream Bank & Foraging",
        29,
        48,
        "PatternMutator Variations + Call-Response Bells",
        "stream_foraging -> moss_burrow",
        "foraging_stream",
        "Evolving kalimba phrases trade open rests with crystalline bells & E(7,16) foliage perc",
    ),
    SectionSpec(
        "Moss Burrow Sleep (Breakdown)",
        49,
        64,
        "Deep Stereo Reverb Swell + Hushed Heartbeat",
        "moss_burrow -> woodland_bloom",
        "moss_burrow",
        "Stripped subterranean hush: deep reverb pad bloom, soft sub heartbeat & sparse bells",
    ),
    SectionSpec(
        "Bog & Woodland Bloom (Climax)",
        65,
        84,
        "1/2 + 1/4T LFO Pad Bloom + Full Polyrhythm",
        "woodland_bloom -> twilight_nest",
        "bog_woodland",
        "All 7 layers blossom with octave-shimmering bells, lively IDM droplets & full warm bass",
    ),
    SectionSpec(
        "Twilight Nest Outro",
        85,
        96,
        "Progressive Layer Taper + LPF 4.2k -> 480 Hz",
        "twilight_nest -> quiet_dew",
        "bog_woodland",
        "Layers gently fold back into dewdrop echoes, soft sub warmth & twilight pads",
    ),
)

ARRANGEMENT_GRID: dict[str, tuple[TrackBlock, ...]] = {
    "drums_ambient": (
        TrackBlock(1, 12, "intro", 0.35, 0.85),
        TrackBlock(13, 28, "bound", 0.90, 0.98),
        TrackBlock(29, 48, "foraging", 0.96, 1.00),
        TrackBlock(49, 64, "sleep", 0.68, 0.76),
        TrackBlock(65, 84, "bloom", 0.98, 1.02),
        TrackBlock(85, 92, "outro", 0.84, 0.25, lp_sweep=(4200.0, 620.0)),
    ),
    "perc_foliage": (
        TrackBlock(1, 12, "mist", 0.55, 0.86),
        TrackBlock(13, 28, "meadow", 0.86, 0.94),
        TrackBlock(29, 48, "foraging", 0.94, 1.00),
        TrackBlock(49, 64, "sleep", 0.64, 0.72),
        TrackBlock(65, 84, "bloom", 0.98, 1.02),
        TrackBlock(85, 96, "outro", 0.80, 0.18, lp_sweep=(4800.0, 900.0)),
    ),
    "sub_bass": (
        TrackBlock(13, 28, "main", 0.86, 0.96),
        TrackBlock(29, 48, "main", 0.96, 1.00),
        TrackBlock(49, 64, "sleep", 0.68, 0.74),
        TrackBlock(65, 84, "bloom", 0.98, 1.02),
        TrackBlock(85, 94, "sleep", 0.82, 0.16),
    ),
    "warm_mid_bass": (
        TrackBlock(13, 28, "main", 0.78, 0.92),
        TrackBlock(29, 48, "main", 0.92, 0.98),
        TrackBlock(49, 60, "sparse", 0.45, 0.30),
        TrackBlock(65, 84, "bloom", 0.96, 1.00),
        TrackBlock(85, 90, "sparse", 0.72, 0.12),
    ),
    "kalimba_lead": (
        TrackBlock(5, 12, "intro", 0.55, 0.84),
        TrackBlock(13, 28, "theme", 0.90, 0.96),
        TrackBlock(29, 48, "foraging", 0.96, 1.00),
        TrackBlock(49, 64, "sleep", 0.64, 0.76),
        TrackBlock(65, 84, "bloom", 0.98, 1.02),
        TrackBlock(85, 94, "outro", 0.82, 0.16, lp_sweep=(4200.0, 680.0)),
    ),
    "bell_response": (
        TrackBlock(5, 12, "intro", 0.50, 0.82),
        TrackBlock(13, 28, "theme", 0.86, 0.94),
        TrackBlock(29, 48, "foraging", 0.94, 1.00),
        TrackBlock(49, 64, "sleep", 0.78, 0.88),
        TrackBlock(65, 84, "bloom", 0.96, 1.02),
        TrackBlock(85, 96, "outro", 0.80, 0.22),
    ),
    "meadow_pads": (
        TrackBlock(1, 12, "mist", 0.62, 0.92),
        TrackBlock(13, 28, "lush", 0.90, 0.96),
        TrackBlock(29, 48, "lush", 0.94, 0.98),
        TrackBlock(49, 64, "sleep", 0.96, 1.06),
        TrackBlock(65, 84, "bloom", 0.98, 1.04),
        TrackBlock(85, 96, "outro", 0.92, 0.18, lp_sweep=(4200.0, 480.0)),
    ),
}

# Cohesive ambient balance: generous warmth, open space, and crisp melodic clarity
TRACK_MIX_GAINS: dict[str, float] = {
    "drums_ambient": 0.86,
    "perc_foliage": 0.68,
    "sub_bass": 0.72,
    "warm_mid_bass": 0.68,
    "kalimba_lead": 0.92,
    "bell_response": 0.76,
    "meadow_pads": 0.78,
}
BASS_BUS_GAIN: float = 0.64

KNOB_AUTOMATIONS: tuple[dict, ...] = (
    {
        "name": "Dew & Mist LockState Filter Opening",
        "start_bar": 1,
        "end_bar": 12,
        "target": "meadow_pads + perc_foliage",
        "range": "LockState lpf 1.4k -> 7.8k, reverb 30% -> 14%",
    },
    {
        "name": "Stream Bank Sync-LFO Shimmer & Mutator",
        "start_bar": 29,
        "end_bar": 48,
        "target": "meadow_pads + kalimba_lead + bell_response",
        "range": "sync_lfo 1/2 -> 1/4T + 4th/8th-bar PatternMutator",
    },
    {
        "name": "Moss Burrow Sleep Deep Reverb Swell",
        "start_bar": 49,
        "end_bar": 64,
        "target": "meadow_pads + kalimba_lead + bell_response",
        "range": "stereo_reverb_swell wet 24% -> 56% + LockState hush",
    },
    {
        "name": "Bog & Woodland Bloom Opening Morph",
        "start_bar": 65,
        "end_bar": 72,
        "target": "meadow_pads + perc_foliage",
        "range": "LockState lpf 2.4k -> 12.0k, bloom chorus & droplets",
    },
    {
        "name": "Twilight Nest Progressive Taper",
        "start_bar": 85,
        "end_bar": 96,
        "target": "drums_ambient -> warm_mid_bass -> kalimba -> pads",
        "range": "LPF 4200 Hz -> 480 Hz + 2.8s cosine fade",
    },
)

TURNAROUND_BARS: tuple[tuple[int, str], ...] = (
    (12, "meadow_pocket_drop_in"),
    (28, "stream_foraging_lift"),
    (48, "moss_burrow_descent"),
    (64, "burrow_wake_bloom"),
    (84, "twilight_nest_taper"),
)

CUTOUTS: tuple[dict, ...] = (
    {"start_bar": 61, "end_bar": 64, "kind": "warm_mid_bass_burrow_hush"},
    {"start_bar": 93, "end_bar": 96, "kind": "drums_ambient_twilight_rest"},
)

# Visual foraging close-up cutaway cues (1-based inclusive bars, >= 2.6s each)
FORAGING_CUTS: tuple[tuple[int, int, str], ...] = (
    (21, 22, "seed_stalks"),
    (29, 34, "grass_seeds"),
    (35, 40, "wild_berries"),
    (41, 44, "woodland_fungi"),
    (45, 48, "shoots_insects"),
    (73, 75, "bog_berries"),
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
    """Build the full 96-bar timestamp, section, scene_morph & telemetry map."""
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
            "name": "woodland_bloom_open",
            "start_bar": 65,
            "end_bar": 72,
            "from_state": "moss_burrow",
            "to_state": "woodland_bloom",
        },
    ]

    return {
        "track_name": TRACK_NAME,
        "title": TRACK_TITLE,
        "audio_file": MASTER_OGG_PATH.name,
        "unit_label": "BAR",
        "bpm_display": f"{BPM} BPM (Ambient Electronica)",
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
        f"  PACIFIC MEADOW — {BPM} BPM | {ROOT_NOTE} Dorian / Mixolydian | "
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
    """Synthesize all looping clips; returns ``(clips, kick_triggers, snare_triggers)``."""
    clips: dict[str, np.ndarray] = {}
    kick_trigs: dict[str, np.ndarray] = {}
    snare_trigs: dict[str, np.ndarray] = {}

    for idx, d_mode in enumerate(("intro", "bound", "foraging", "sleep", "bloom", "outro")):
        d_buf, k_tr, s_tr = drums_ambient_loop(4, mode=d_mode, seed=10210 + idx)
        clips[f"drums_ambient:{d_mode}"] = d_buf
        kick_trigs[d_mode] = k_tr
        snare_trigs[d_mode] = s_tr

    for idx, p_mode in enumerate(("mist", "meadow", "foraging", "sleep", "bloom", "outro")):
        clips[f"perc_foliage:{p_mode}"] = perc_foliage_loop(8, mode=p_mode, seed=10310 + idx)

    clips["sub_bass:main"] = sub_bass_loop(8, mode="main", seed=10410)
    clips["sub_bass:sleep"] = sub_bass_loop(8, mode="sleep", seed=10411)
    clips["sub_bass:bloom"] = sub_bass_loop(8, mode="bloom", seed=10412)

    clips["warm_mid_bass:main"] = warm_mid_bass_loop(8, mode="main", seed=10420)
    clips["warm_mid_bass:sparse"] = warm_mid_bass_loop(8, mode="sparse", seed=10421)
    clips["warm_mid_bass:bloom"] = warm_mid_bass_loop(8, mode="bloom", seed=10422)

    for idx, (variant, start_bar) in enumerate(
        (
            ("intro", 5),
            ("theme", 13),
            ("foraging", 29),
            ("sleep", 49),
            ("bloom", 65),
            ("outro", 85),
        )
    ):
        kal_clip, bell_clip = kalimba_and_bell_pair_loop(
            8, variant=variant, start_bar_global=start_bar, seed=10510 + idx * 17
        )
        clips[f"kalimba_lead:{variant}"] = kal_clip
        clips[f"bell_response:{variant}"] = bell_clip

    for idx, pad_mode in enumerate(("mist", "lush", "sleep", "bloom", "outro")):
        clips[f"meadow_pads:{pad_mode}"] = meadow_pads_loop(8, mode=pad_mode, seed=10610 + idx)

    return clips, kick_trigs, snare_trigs


def render_track(  # pylint: disable=too-many-locals,too-many-statements
    output_dir: Path = OUTPUT_DIR,
    export_stems: bool = False,
    quiet: bool = False,
) -> dict:
    """Render the full 96-bar Pacific Meadow ambient electronica track to OGG."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    say = (lambda *_a, **_k: None) if quiet else print

    say(
        f"Rendering {TRACK_TITLE} ({TOTAL_BARS} bars / "
        f"{TOTAL_DURATION_SECONDS:.2f}s @ {BPM} BPM)..."
    )

    say("  [1/6] Synthesizing ambient drums, granular foliage, bass, kalimba/bells & pads...")
    clips, kick_trigs, snare_trigs = _build_clip_library()

    say("  [2/6] Assembling 96-bar timeline aligned to exact integer bar boundaries...")
    tracks: dict[str, np.ndarray] = {
        name: make_stereo_buffer(TOTAL_SAMPLES) for name in TRACK_NAMES
    }
    kick_trigger_full = make_stereo_buffer(TOTAL_SAMPLES)
    snare_trigger_full = make_stereo_buffer(TOTAL_SAMPLES)

    for t_name in TRACK_NAMES:
        clip_bars = 4 if t_name == "drums_ambient" else CYCLE_BARS
        for blk in ARRANGEMENT_GRID[t_name]:
            _place_block(tracks[t_name], clips[f"{t_name}:{blk.clip}"], blk, clip_bars)
            if t_name == "drums_ambient":
                _place_block(kick_trigger_full, kick_trigs[blk.clip], blk, clip_bars)
                _place_block(snare_trigger_full, snare_trigs[blk.clip], blk, clip_bars)

    say("  [3/6] Applying LockState scene morphs & Moss Burrow Sleep reverb swell...")
    # Intro mist opening (Bars 1-12)
    s_i0, s_i1 = bar_to_sample(0), bar_to_sample(12)
    st_mist = LockState("dew_mist", {"meadow_pads": 0.90}, lpf_hz=1450.0, reverb_wet=0.28)
    st_meadow = LockState("wet_meadow", {"meadow_pads": 1.00}, lpf_hz=8200.0, reverb_wet=0.14)
    tracks["meadow_pads"][s_i0:s_i1] = apply_state_morph(
        tracks, st_mist, st_meadow, s_i0, s_i1, curve="cosine", bus_tracks=("meadow_pads",)
    )

    # Moss Burrow Sleep Breakdown (Bars 49-64): deep subterranean reverb swell & warm hush
    s_b0, s_b1 = bar_to_sample(48), bar_to_sample(64)
    st_stream = LockState("stream_foraging", {"meadow_pads": 0.98}, lpf_hz=6800.0, reverb_wet=0.16)
    st_burrow = LockState("moss_burrow", {"meadow_pads": 0.95}, lpf_hz=1950.0, reverb_wet=0.38)
    tracks["meadow_pads"][s_b0:s_b1] = apply_state_morph(
        tracks, st_stream, st_burrow, s_b0, s_b1, curve="cosine", bus_tracks=("meadow_pads",)
    )
    burrow_wet = np.linspace(0.24, 0.56, s_b1 - s_b0, dtype=np.float32)
    tracks["meadow_pads"][s_b0:s_b1] = stereo_reverb_swell(
        tracks["meadow_pads"][s_b0:s_b1], wet_curve=burrow_wet, feedback=0.82, damp=0.44
    )
    tracks["kalimba_lead"][s_b0:s_b1] = stereo_reverb_swell(
        tracks["kalimba_lead"][s_b0:s_b1],
        wet_curve=burrow_wet * np.float32(0.75),
        feedback=0.78,
        damp=0.46,
    )
    tracks["bell_response"][s_b0:s_b1] = stereo_reverb_swell(
        tracks["bell_response"][s_b0:s_b1],
        wet_curve=burrow_wet * np.float32(0.85),
        feedback=0.80,
        damp=0.42,
    )

    # Woodland Bloom wake-up morph (Bars 65-72)
    s_w0, s_w1 = bar_to_sample(64), bar_to_sample(72)
    st_wake = LockState("burrow_wake", {"meadow_pads": 0.92}, lpf_hz=2400.0, reverb_wet=0.28)
    st_bloom = LockState("woodland_bloom", {"meadow_pads": 1.02}, lpf_hz=12000.0, reverb_wet=0.12)
    tracks["meadow_pads"][s_w0:s_w1] = apply_state_morph(
        tracks, st_wake, st_bloom, s_w0, s_w1, curve="cosine", bus_tracks=("meadow_pads",)
    )

    say("  [4/6] Running SidechainPumpMatrix & mono <115 Hz bass bus saturation...")
    pump_matrix = SidechainPumpMatrix(
        targets=(
            PumpTarget("sub_bass", depth=0.36, release_ms=125.0, slope=1.15),
            PumpTarget("warm_mid_bass", depth=0.36, release_ms=115.0, slope=1.10),
            PumpTarget("meadow_pads", depth=0.24, release_ms=140.0, slope=1.0),
        ),
        kick_weight=1.0,
        snare_weight=0.28,
        sample_rate=SAMPLE_RATE,
    )
    pumped, _ = pump_matrix.process_stems(tracks, kick_trigger_full, snare_trigger_full)
    tracks["sub_bass"] = pumped["sub_bass"]
    tracks["warm_mid_bass"] = pumped["warm_mid_bass"]
    tracks["meadow_pads"] = pumped["meadow_pads"]

    bass_bus = bass_bus_process(tracks["sub_bass"], tracks["warm_mid_bass"])

    say("  [5/6] Cohesive bus mixing, stereo width sculpting & -1.0 dBFS mastering...")
    master_raw = make_stereo_buffer(TOTAL_SAMPLES)
    for t_name in TRACK_NAMES:
        if t_name in ("sub_bass", "warm_mid_bass"):
            continue
        master_raw += tracks[t_name] * np.float32(TRACK_MIX_GAINS[t_name])
    master_raw += bass_bus * np.float32(BASS_BUS_GAIN)

    master = soft_clip(master_raw * np.float32(0.66), drive=1.16)
    master = stereo_width_sculpt(
        master, sub_mono_hz=115.0, mid_width=1.08, high_width=1.18, sample_rate=SAMPLE_RATE
    )

    # Smooth 2.8s cosine fade into twilight stillness
    end_fade = min(TOTAL_SAMPLES // 12, int(2.8 * SAMPLE_RATE))
    if end_fade > 2:
        fade_curve = 0.5 * (1.0 + np.cos(np.linspace(0.0, np.pi, end_fade, dtype=np.float32)))
        master[-end_fade:] *= fade_curve[:, None]

    peak = float(np.max(np.abs(master)))
    target_peak = 10.0 ** (MASTER_PEAK_DBFS / 20.0)
    norm_scale = target_peak / peak if peak > 1e-9 else 1.0
    master_audio = (master * np.float32(norm_scale)).astype(np.float32)

    say("  [6/6] Writing master.ogg, optional stems (+ stem_bass.ogg) & arrangement_map.json...")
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
        description="Render the 96-bar 102 BPM Pacific Meadow ambient electronica track."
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
