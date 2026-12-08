# SPDX-License-Identifier: CC-BY-SA-4.0
# Copyright 2026 Dustin Massop
"""Obsidian Dune: 112-bar (~03:52) 116 BPM D Dorian ambient-industrial / IDM renderer."""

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
    lowpass_sweep,
    make_stereo_buffer,
    soft_clip,
    stereo_reverb_swell,
    stereo_width_sculpt,
)
from tracks.obsidian_dune.config import (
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
from tracks.obsidian_dune.patterns import (
    didgeridoo_sub_loop,
    drums_idm_loop,
    granular_clouds_from_sources,
    industrial_air_loop,
    kalimba_motif_loop,
    perc_mineral_loop,
)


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
    lp_sweep: Optional[tuple[float, float]] = None


# 6 Sections spanning exact 112 bars (~231.72s / 03:52 at 116 BPM)
SECTIONS: tuple[SectionSpec, ...] = (
    SectionSpec(
        "Wind & Bore",
        1,
        16,
        "Didgeridoo F1/F2 Formants + Wind Conduit",
        "wind_bore -> first_footsteps",
        "Metallic wind drone, circular-breathing D2 didgeridoo bore, and sparse mineral taps",
    ),
    SectionSpec(
        "First Footsteps",
        17,
        36,
        "5/8 & 7/8 IDM Polyrhythms + Kalimba Theme",
        "first_footsteps -> ridge_mound",
        "Surgical micro-timed IDM drums lock in under the understated D Dorian kalimba motif",
    ),
    SectionSpec(
        "Ridge & Mound",
        37,
        56,
        "64th Micro-Ratchets + Granular Cloud Bloom",
        "ridge_mound -> sand_hollow",
        "Dense interlocking 5/8 + 7/8 percussion, kalimba answer variation, and wide grain clouds",
    ),
    SectionSpec(
        "Sand Hollow",
        57,
        72,
        "Dry Rosewood Taps + Circular-Breath Pulse",
        "sand_hollow -> under_the_bark",
        "Tactile mineral xylophone flurries and deeper didgeridoo pulses across the digging basin",
    ),
    SectionSpec(
        "Under The Bark — Breakdown",
        73,
        92,
        "Hollow Formant Swell + Granular Drift",
        "under_the_bark -> stream_convergence",
        "Stripped nocturnal shelter beneath fallen bark: sparse kalimba, sub breath & clouds",
    ),
    SectionSpec(
        "Stream Bank Convergence",
        93,
        112,
        "Full Polyrhythmic Convergence -> Mist Fade",
        "stream_convergence -> dusk_outro",
        "All 6 layers reunite with shimmering granular droplets before tapering cleanly into wind",
    ),
)

ARRANGEMENT_GRID: dict[str, tuple[TrackBlock, ...]] = {
    "drums_idm": (
        TrackBlock(9, 16, "drums_sparse", 0.45, 0.78),
        TrackBlock(17, 36, "drums_groove", 0.88, 0.98),
        TrackBlock(37, 56, "drums_dense", 0.98, 1.02),
        TrackBlock(57, 72, "drums_groove", 0.96, 0.88),
        TrackBlock(73, 92, "drums_breakdown", 0.62, 0.72),
        TrackBlock(93, 108, "drums_dense", 0.96, 0.88),
        TrackBlock(109, 112, "drums_sparse", 0.70, 0.18, lp_sweep=(9500.0, 1100.0)),
    ),
    "perc_mineral": (
        TrackBlock(5, 16, "perc_sparse", 0.58, 0.86),
        TrackBlock(17, 36, "perc_groove", 0.88, 0.96),
        TrackBlock(37, 56, "perc_dense", 0.96, 1.02),
        TrackBlock(57, 72, "perc_dense", 1.02, 0.94),
        TrackBlock(73, 92, "perc_breakdown", 0.68, 0.76),
        TrackBlock(93, 110, "perc_dense", 0.98, 0.76),
        TrackBlock(111, 112, "perc_sparse", 0.62, 0.15),
    ),
    "didgeridoo_sub": (
        TrackBlock(1, 16, "didge_intro", 0.74, 0.96),
        TrackBlock(17, 36, "didge_groove", 0.96, 1.00),
        TrackBlock(37, 56, "didge_dense", 1.00, 1.02),
        TrackBlock(57, 72, "didge_groove", 1.00, 0.92),
        TrackBlock(73, 92, "didge_breakdown", 0.76, 0.88),
        TrackBlock(93, 108, "didge_dense", 0.98, 0.94),
        TrackBlock(109, 112, "didge_intro", 0.86, 0.20, lp_sweep=(1800.0, 320.0)),
    ),
    "kalimba_motif": (
        TrackBlock(9, 16, "kalimba_hollow", 0.64, 0.86),
        TrackBlock(17, 36, "kalimba_theme", 0.90, 0.96),
        TrackBlock(37, 56, "kalimba_answer", 0.94, 1.00),
        TrackBlock(57, 72, "kalimba_theme", 0.92, 0.84),
        TrackBlock(73, 92, "kalimba_hollow", 0.96, 0.92),
        TrackBlock(93, 108, "kalimba_answer", 0.96, 0.90),
        TrackBlock(109, 112, "kalimba_hollow", 0.82, 0.22),
    ),
    # granular_clouds is generated directly from the assembled kalimba_motif + perc_mineral tracks
    "granular_clouds": (
        TrackBlock(9, 16, "granular_live", 0.55, 0.82),
        TrackBlock(17, 36, "granular_live", 0.82, 0.92),
        TrackBlock(37, 56, "granular_live", 0.94, 1.02),
        TrackBlock(57, 72, "granular_live", 0.90, 0.88),
        TrackBlock(73, 92, "granular_live", 1.04, 1.06),
        TrackBlock(93, 112, "granular_live", 0.98, 0.30),
    ),
    "industrial_air": (
        TrackBlock(1, 16, "air_wind", 0.84, 0.96),
        TrackBlock(17, 36, "air_conduit", 0.86, 0.92),
        TrackBlock(37, 56, "air_conduit", 0.92, 0.98),
        TrackBlock(57, 72, "air_wind", 0.90, 0.86),
        TrackBlock(73, 92, "air_hollow", 0.96, 1.02),
        TrackBlock(93, 112, "air_stream", 0.94, 0.24, lp_sweep=(3200.0, 560.0)),
    ),
}

# Understated, balanced mix: kalimba sits cleanly inside the IDM percussion & didgeridoo bore
TRACK_MIX_GAINS: dict[str, float] = {
    "drums_idm": 0.94,
    "perc_mineral": 0.78,
    "didgeridoo_sub": 1.02,
    "kalimba_motif": 0.58,
    "granular_clouds": 0.62,
    "industrial_air": 0.56,
}

KNOB_AUTOMATIONS: tuple[dict, ...] = (
    {
        "name": "Wind & Bore Opening Morph",
        "start_bar": 1,
        "end_bar": 16,
        "target": "industrial_air + didgeridoo_sub",
        "range": "dark -> hollow formant + slow breath",
    },
    {
        "name": "Ridge & Mound Polyrhythm Density",
        "start_bar": 37,
        "end_bar": 56,
        "target": "drums_idm + perc_mineral",
        "range": "5/8 + 7/8 interlocking + 64th ratchets",
    },
    {
        "name": "Sand Hollow Circular-Breath Surge",
        "start_bar": 57,
        "end_bar": 72,
        "target": "didgeridoo_sub + perc_mineral",
        "range": "F1/F2 sweep + mineral xylophone bursts",
    },
    {
        "name": "Under The Bark Sheltered Reverb Swell",
        "start_bar": 73,
        "end_bar": 92,
        "target": "kalimba_motif + granular_clouds",
        "range": "22% -> 46% stereo reverb + pitch scatter",
    },
    {
        "name": "Stream Bank Mist Dissolution",
        "start_bar": 105,
        "end_bar": 112,
        "target": "master",
        "range": "3.2k -> 560 Hz air taper",
    },
)

TURNAROUND_BARS: tuple[tuple[int, str], ...] = (
    (16, "didgeridoo_entry_swell"),
    (36, "idm_64th_ratchet_crest"),
    (56, "sand_hollow_drop_in"),
    (72, "bark_shelter_strip_down"),
    (92, "stream_bank_emergence"),
)


def section_for_bar(bar_number: int) -> SectionSpec:
    """Return the SectionSpec containing 1-based bar_number."""
    for sec in SECTIONS:
        if sec.start_bar <= bar_number <= sec.end_bar:
            return sec
    return SECTIONS[-1]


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

    fade_n = min(seg_len // 8, int(0.012 * SAMPLE_RATE))
    if fade_n > 2:
        ramp = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, fade_n, dtype=np.float32)))
        tiled[:fade_n] *= ramp[:, np.newaxis]
        tiled[-fade_n:] *= ramp[::-1, np.newaxis]

    dest[s0:s1] += tiled


def _apply_gain_schedule(buf: np.ndarray, blocks: tuple[TrackBlock, ...]) -> np.ndarray:
    """Apply TrackBlock gain envelope mask directly onto a pre-rendered full-length buffer."""
    out = make_stereo_buffer(buf.shape[0])
    for blk in blocks:
        s0 = bar_to_sample(blk.start_bar - 1)
        s1 = bar_to_sample(blk.end_bar)
        seg_len = max(0, s1 - s0)
        if seg_len == 0:
            continue
        seg = buf[s0:s1].copy()
        if abs(blk.gain_start - blk.gain_end) > 1e-4:
            env = np.linspace(
                blk.gain_start, blk.gain_end, seg_len, dtype=np.float32
            )[:, np.newaxis]
            seg *= env
        else:
            seg *= np.float32(blk.gain_start)
        fade_n = min(seg_len // 8, int(0.015 * SAMPLE_RATE))
        if fade_n > 2:
            ramp = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, fade_n, dtype=np.float32)))
            seg[:fade_n] *= ramp[:, np.newaxis]
            seg[-fade_n:] *= ramp[::-1, np.newaxis]
        out[s0:s1] += seg
    return out


def build_arrangement_map() -> dict:  # pylint: disable=too-many-locals
    """Build full 112-bar timestamp, section & telemetry map for player.py & visualizer."""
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
            "description": sec.description,
        }
        for sec in SECTIONS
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
        "bpm_display": f"{BPM} BPM (Ambient-Industrial / IDM)",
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
        "cutouts": [],
        "turnarounds": turnarounds_meta,
        "bars": bars_meta,
    }


def print_summary_table(arrangement_map: dict) -> None:
    """Print the 6-section arrangement summary table."""
    print()
    print("=" * 100)
    print(
        f"  OBSIDIAN DUNE — {BPM} BPM | {ROOT_NOTE} Dorian / Suspended Modal | "
        f"{TOTAL_BARS} Bars | {arrangement_map['duration_seconds']:.2f}s "
        f"({arrangement_map['duration_formatted']})"
    )
    print("=" * 100)
    print(f"  {'SECTION':<34} {'BARS':<9} {'TIME SPAN':<17} KNOB FOCUS")
    print("-" * 100)
    for sec in arrangement_map["sections"]:
        span = f"{sec['start_bar']:>3d}-{sec['end_bar']:<3d}"
        tspan = f"{sec['start_time']} - {sec['end_time']}"
        print(f"  {sec['name']:<34} {span:<9} {tspan:<17} {sec['knob_focus']}")
    print("=" * 100)
    print()


def render_track(  # pylint: disable=too-many-locals,too-many-statements,too-many-branches
    output_dir: Path = OUTPUT_DIR,
    export_stems: bool = False,
    quiet: bool = False,
) -> dict:
    """Render the full 112-bar (~03:52) Obsidian Dune ambient-industrial / IDM track to OGG."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if not quiet:
        print(
            f"Rendering {TRACK_TITLE} ({TOTAL_BARS} bars / "
            f"{TOTAL_DURATION_SECONDS:.2f}s @ {BPM} BPM)..."
        )

    # 1) Synthesize clip library
    if not quiet:
        print("  [1/6] IDM polyrhythmic drums (5/8 + 7/8 over 4/4, 64th micro-ratchets)...")
    d_sparse, sc_sparse = drums_idm_loop(4, mode="sparse", seed=9101)
    d_groove, sc_groove = drums_idm_loop(4, mode="groove", seed=9102)
    d_dense, sc_dense = drums_idm_loop(4, mode="dense", seed=9103)
    d_break, sc_break = drums_idm_loop(4, mode="breakdown", seed=9104)

    if not quiet:
        print("  [2/6] Rosewood xylophone mineral percussion & circular-breathing didgeridoo...")
    clip_lib: dict[str, np.ndarray] = {
        "drums_sparse": d_sparse,
        "drums_groove": d_groove,
        "drums_dense": d_dense,
        "drums_breakdown": d_break,
        "perc_sparse": perc_mineral_loop(4, mode="sparse", seed=9201),
        "perc_groove": perc_mineral_loop(4, mode="groove", seed=9202),
        "perc_dense": perc_mineral_loop(4, mode="dense", seed=9203),
        "perc_breakdown": perc_mineral_loop(4, mode="breakdown", seed=9204),
        "didge_intro": didgeridoo_sub_loop(4, mode="intro", seed=9301),
        "didge_groove": didgeridoo_sub_loop(4, mode="groove", seed=9302),
        "didge_dense": didgeridoo_sub_loop(4, mode="dense", seed=9303),
        "didge_breakdown": didgeridoo_sub_loop(4, mode="breakdown", seed=9304),
        "kalimba_theme": kalimba_motif_loop(4, variant="theme", seed=9401),
        "kalimba_answer": kalimba_motif_loop(4, variant="answer", seed=9402),
        "kalimba_hollow": kalimba_motif_loop(4, variant="hollow", seed=9403),
        "air_wind": industrial_air_loop(4, mode="wind", seed=9501),
        "air_conduit": industrial_air_loop(4, mode="conduit", seed=9502),
        "air_hollow": industrial_air_loop(4, mode="hollow", seed=9503),
        "air_stream": industrial_air_loop(4, mode="stream", seed=9504),
    }

    sc_clips: dict[str, np.ndarray] = {
        "drums_sparse": sc_sparse,
        "drums_groove": sc_groove,
        "drums_dense": sc_dense,
        "drums_breakdown": sc_break,
    }

    # 2) Assemble timeline buffers
    tracks: dict[str, np.ndarray] = {
        name: make_stereo_buffer(TOTAL_SAMPLES) for name in TRACK_NAMES
    }
    sc_trigger = make_stereo_buffer(TOTAL_SAMPLES)

    for t_name in TRACK_NAMES:
        if t_name == "granular_clouds":
            continue
        for blk in ARRANGEMENT_GRID[t_name]:
            _place_block(tracks[t_name], clip_lib[blk.clip], blk)
            if t_name == "drums_idm":
                _place_block(sc_trigger, sc_clips[blk.clip], blk)

    # 3) Generate pitch-scattered GranularMicroDelay clouds directly from kalimba + perc_mineral
    if not quiet:
        print("  [3/6] Generating GranularMicroDelay clouds from kalimba & wooden percussion...")
    raw_clouds = granular_clouds_from_sources(
        tracks["kalimba_motif"], tracks["perc_mineral"], seed=9601
    )
    tracks["granular_clouds"] = _apply_gain_schedule(
        raw_clouds, ARRANGEMENT_GRID["granular_clouds"]
    )

    # 4) Section scene morphs & spatial reverb swells
    if not quiet:
        print("  [4/6] Applying LockState intro morph & Under The Bark breakdown reverb swell...")
    s_i0, s_i1 = bar_to_sample(0), bar_to_sample(16)
    st_wind = LockState("wind_bore", {"industrial_air": 0.92}, lpf_hz=1900.0, reverb_wet=0.22)
    st_open = LockState("open_dune", {"industrial_air": 1.00}, lpf_hz=8500.0, reverb_wet=0.14)
    tracks["industrial_air"][s_i0:s_i1] = apply_state_morph(
        tracks, st_wind, st_open, s_i0, s_i1, curve="cosine", bus_tracks=("industrial_air",)
    )

    # Under The Bark Breakdown (Bars 73-92): hushed sheltered reverb bloom on kalimba & clouds
    s_bd0, s_bd1 = bar_to_sample(72), bar_to_sample(92)
    bd_wet = np.linspace(0.22, 0.44, s_bd1 - s_bd0, dtype=np.float32)
    tracks["kalimba_motif"][s_bd0:s_bd1] = stereo_reverb_swell(
        tracks["kalimba_motif"][s_bd0:s_bd1], wet_curve=bd_wet, feedback=0.76, damp=0.46
    )
    tracks["granular_clouds"][s_bd0:s_bd1] = stereo_reverb_swell(
        tracks["granular_clouds"][s_bd0:s_bd1],
        wet_curve=bd_wet * np.float32(0.85),
        feedback=0.80,
        damp=0.42,
    )

    # 5) Subtle kick sidechain ducking, mono <120 Hz bass enforcement & -1.0 dBFS mastering
    if not quiet:
        print("  [5/6] Sidechain breathing, mono <120 Hz sculpting & -1.0 dBFS mastering...")
    sc_didge = compute_sidechain_envelope(sc_trigger, duck_depth=0.34, release_ms=95.0)
    sc_air = compute_sidechain_envelope(sc_trigger, duck_depth=0.28, release_ms=115.0)
    sc_clouds = compute_sidechain_envelope(sc_trigger, duck_depth=0.22, release_ms=105.0)

    tracks["didgeridoo_sub"] *= sc_didge[:, np.newaxis]
    tracks["industrial_air"] *= sc_air[:, np.newaxis]
    tracks["granular_clouds"] *= sc_clouds[:, np.newaxis]

    tracks["didgeridoo_sub"] = stereo_width_sculpt(
        tracks["didgeridoo_sub"], sub_mono_hz=120.0, mid_width=1.08, high_width=1.16
    )

    master_raw = make_stereo_buffer(TOTAL_SAMPLES)
    for t_name in TRACK_NAMES:
        master_raw += tracks[t_name] * np.float32(TRACK_MIX_GAINS[t_name])

    master_glued = soft_clip(master_raw * np.float32(0.66), drive=1.22)
    master_glued = stereo_width_sculpt(
        master_glued, sub_mono_hz=120.0, mid_width=1.08, high_width=1.18
    )

    # Smooth 2.0s outro fade into quiet desert wind
    end_fade = min(TOTAL_SAMPLES // 12, int(2.0 * SAMPLE_RATE))
    if end_fade > 2:
        fade_curve = 0.5 * (1.0 + np.cos(np.linspace(0.0, np.pi, end_fade, dtype=np.float32)))
        master_glued[-end_fade:] *= fade_curve[:, np.newaxis]

    peak = float(np.max(np.abs(master_glued)))
    target_peak = 10.0 ** (-1.0 / 20.0)
    norm_scale = target_peak / peak if peak > 1e-9 else 1.0
    master_audio = (master_glued * np.float32(norm_scale)).astype(np.float32)

    # 6) Export master.ogg, optional stems (+ stem_bass.ogg mapped to didgeridoo_sub), and map
    if not quiet:
        print("  [6/6] Writing master.ogg, stems & arrangement_map.json...")
    master_path = output_dir / MASTER_OGG_PATH.name
    map_path = output_dir / ARRANGEMENT_MAP_PATH.name
    write_ogg(master_path, master_audio, sample_rate=SAMPLE_RATE)
    if not quiet:
        print(f"Wrote master OGG: {master_path}")

    if export_stems:
        stem_scale = np.float32(0.66 * norm_scale)
        for t_name in TRACK_NAMES:
            stem_path = output_dir / f"stem_{t_name}.ogg"
            stem_audio = tracks[t_name] * np.float32(TRACK_MIX_GAINS[t_name]) * stem_scale
            if float(np.max(np.abs(stem_audio))) > 0.98:
                stem_audio = soft_clip(stem_audio, drive=1.10) * np.float32(0.95)
            write_ogg(stem_path, stem_audio, sample_rate=SAMPLE_RATE)
            if not quiet:
                print(f"Wrote stem OGG:   {stem_path}")

        # Export stem_bass.ogg alias for didgeridoo_sub (visualizer & deck convention)
        bass_stem_path = output_dir / "stem_bass.ogg"
        bass_stem = (
            tracks["didgeridoo_sub"]
            * np.float32(TRACK_MIX_GAINS["didgeridoo_sub"])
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
        description="Render the 112-bar (~03:52) 116 BPM Obsidian Dune track."
    )
    parser.add_argument(
        "--stems",
        action="store_true",
        help="Also export individual stems + stem_bass.ogg.",
    )
    return parser.parse_args()


def main() -> None:
    """CLI entrypoint when running tracks/obsidian_dune/song.py directly."""
    args = _parse_args()
    render_track(output_dir=OUTPUT_DIR, export_stems=args.stems, quiet=False)


if __name__ == "__main__":
    main()
