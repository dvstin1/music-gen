# SPDX-License-Identifier: CC-BY-SA-4.0
# Copyright 2026 Dustin Massop
"""Voronoi Prism: 114-bar (~03:00) 152 BPM Hybrid IDM / Voronoi-Warped Polyrhythm renderer."""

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
    bus_soft_clip,
    compute_sidechain_envelope,
    effect_dotted_delay,
    effect_reverse_swell,
    highpass_filter,
    lowpass_filter,
    lowpass_sweep,
    make_stereo_buffer,
    mix_into,
    ping_pong_delay,
    soft_clip,
    stereo_reverb_swell,
    stereo_width_sculpt,
    voice_mutation_filter,
)
from tracks.voronoi_prism.config import (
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
    VORONOI_BLEND_BREAKDOWN,
    VORONOI_BLEND_FRACTURE,
    VORONOI_BLEND_GROOVE,
    VORONOI_NUM_SITES,
    VORONOI_SEED,
    bar_to_sample,
    bar_to_seconds,
    format_timestamp,
)
from tracks.voronoi_prism.patterns import (
    build_prism_fx_clouds,
    build_voronoi_sample_bank,
    render_bass_loop,
    render_drums_loop,
    render_lead_loop,
    render_voices_loop,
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


# 6 Sections spanning exact 114 bars (179.99s / ~03:00 at 152 BPM)
SECTIONS: tuple[SectionSpec, ...] = (
    SectionSpec(
        "Intro: Cell Seed",
        1,
        12,
        "Voronoi Seed Taps + Filter Open",
        "cell_seed -> dense_idm_a",
        "Sparse procedural kalimba/wood clicks, Voronoi micro-taps, and rising FM sub pulse",
    ),
    SectionSpec(
        "Dense IDM A: Tessellation",
        13,
        36,
        "Voronoi Pocket (0.32) + Dual-Voice Counterpoint",
        "dense_idm_a -> voronoi_fracture",
        "Busy hybrid IDM drum pocket, mono <120 Hz sub, pulse/morph lead & OPL bell answers",
    ),
    SectionSpec(
        "Voronoi Fracture Bridge",
        37,
        52,
        "High Warp (0.40) + Formant/Reverse Fractures",
        "voronoi_fracture -> peak_polyrhythm_b",
        "Elevated Voronoi time-warp tension, sliced micro-cuts, and formant-mutated voices",
    ),
    SectionSpec(
        "Peak Polyrhythm B: Prism Lattice",
        53,
        76,
        "5/8 + 7/8 Polyrhythms + Stereo Split Mutations",
        "peak_polyrhythm_b -> mutated_breakdown",
        "Maximum percussive density, interlocking odd-meter clicks, and full prism lead stack",
    ),
    SectionSpec(
        "Mutated Breakdown: Refracted Voices",
        77,
        92,
        "FormantGrainMutator + Reverse Swells",
        "mutated_breakdown -> final_prism_return",
        "Stripped pocket showcasing vocaloid formant hops, micro-glides, and crystal clouds",
    ),
    SectionSpec(
        "Final Prism Return & Clean Tail",
        93,
        114,
        "Full Prism Convergence -> Clean Reverb Tail",
        "final_prism_return -> clean_tail",
        "Final dense IDM reprise tapering cleanly into a glassy Voronoi decay tail at 03:00",
    ),
)

ARRANGEMENT_GRID: dict[str, tuple[TrackBlock, ...]] = {
    "drums": (
        TrackBlock(1, 12, "drums_intro", 0.58, 0.92),
        TrackBlock(13, 36, "drums_dense_a", 0.96, 1.02),
        TrackBlock(37, 52, "drums_fracture", 0.98, 1.04),
        TrackBlock(53, 76, "drums_peak_b", 1.02, 1.06),
        TrackBlock(77, 92, "drums_breakdown", 0.66, 0.88),
        TrackBlock(93, 108, "drums_peak_b", 1.02, 0.96),
        TrackBlock(109, 112, "drums_outro", 0.84, 0.34, lp_sweep=(11000.0, 1400.0)),
    ),
    "bass": (
        TrackBlock(5, 12, "bass_intro", 0.62, 0.92),
        TrackBlock(13, 36, "bass_groove_a", 0.96, 1.00),
        TrackBlock(37, 52, "bass_fracture_b", 0.98, 1.02),
        TrackBlock(53, 64, "bass_peak_a", 1.02, 1.04),
        TrackBlock(65, 76, "bass_peak_b", 1.04, 1.02),
        TrackBlock(77, 92, "bass_breakdown", 0.74, 0.86),
        TrackBlock(93, 108, "bass_peak_a", 1.00, 0.94),
        TrackBlock(109, 112, "bass_intro", 0.78, 0.24, lp_sweep=(2400.0, 220.0)),
    ),
    "lead": (
        TrackBlock(9, 12, "lead_a_clean", 0.42, 0.78, lp_sweep=(1600.0, 7200.0)),
        TrackBlock(13, 24, "lead_a_clean", 0.88, 0.96),
        TrackBlock(25, 36, "lead_a_mutated", 0.94, 1.00),
        TrackBlock(37, 52, "lead_b_mutated", 0.96, 1.02),
        TrackBlock(53, 64, "lead_a_mutated", 1.00, 1.04),
        TrackBlock(65, 76, "lead_b_mutated", 1.04, 1.02),
        TrackBlock(77, 88, "lead_a_clean", 0.56, 0.72, lp_sweep=(2200.0, 5600.0)),
        TrackBlock(93, 108, "lead_b_mutated", 1.00, 0.90),
        TrackBlock(109, 112, "lead_a_clean", 0.68, 0.18, lp_sweep=(6400.0, 1100.0)),
    ),
    "voices": (
        TrackBlock(1, 12, "voices_intro", 0.52, 0.86),
        TrackBlock(13, 36, "voices_counter_a", 0.86, 0.96),
        TrackBlock(37, 52, "voices_fracture_b", 0.94, 1.02),
        TrackBlock(53, 64, "voices_peak_a", 0.96, 1.02),
        TrackBlock(65, 76, "voices_peak_b", 1.00, 1.04),
        TrackBlock(77, 92, "voices_breakdown", 0.92, 1.04),
        TrackBlock(93, 108, "voices_peak_a", 0.98, 0.90),
        TrackBlock(109, 112, "voices_intro", 0.76, 0.28, lp_sweep=(6800.0, 1200.0)),
    ),
    "fx": (
        TrackBlock(1, 12, "fx_clouds", 0.52, 0.76),
        TrackBlock(13, 36, "fx_clouds", 0.56, 0.68),
        TrackBlock(37, 52, "fx_clouds", 0.82, 0.96),
        TrackBlock(53, 76, "fx_clouds", 0.72, 0.84),
        TrackBlock(77, 92, "fx_clouds", 0.96, 1.02),
        TrackBlock(93, 110, "fx_clouds", 0.78, 0.64),
        TrackBlock(111, 114, "fx_clouds", 0.58, 0.08),
    ),
}

TRACK_MIX_GAINS: dict[str, float] = {
    "drums": 1.06,
    "bass": 0.92,
    "lead": 0.78,
    "voices": 0.76,
    "fx": 0.58,
}

KNOB_AUTOMATIONS: tuple[dict[str, object], ...] = (
    {
        "name": "Cell Seed Opening Filter Morph",
        "start_bar": 1,
        "end_bar": 12,
        "target": "drums + voices + fx",
        "range": "1.6k -> 12k Hz + Voronoi seed emergence",
    },
    {
        "name": "Voronoi Fracture Time-Warp Surge",
        "start_bar": 37,
        "end_bar": 52,
        "target": "drums + lead + voices",
        "range": "blend 0.32 -> 0.40 + reverse micro-slices",
    },
    {
        "name": "Prism Lattice Polyrhythm Crest",
        "start_bar": 53,
        "end_bar": 76,
        "target": "drums + bass + lead",
        "range": "5/8 + 7/8 interlocking + >130 Hz stereo split",
    },
    {
        "name": "Refracted Voices Formant Mutation Swell",
        "start_bar": 77,
        "end_bar": 92,
        "target": "voices + fx",
        "range": "FormantGrainMutator + 22% -> 46% stereo reverb",
    },
    {
        "name": "Clean Prism Tail Dissolution",
        "start_bar": 109,
        "end_bar": 114,
        "target": "master",
        "range": "11k -> 900 Hz clean tail fade to silence",
    },
)

TURNAROUND_BARS: tuple[tuple[int, str], ...] = (
    (12, "cell_seed_reverse_suction"),
    (36, "tessellation_fracture_cut"),
    (52, "fracture_pressure_ramp"),
    (76, "prism_lattice_strip_down"),
    (92, "refracted_voices_return_swell"),
    (108, "final_prism_deconstruction"),
)


def section_for_bar(bar_number: int) -> SectionSpec:
    """Return the SectionSpec containing 1-based bar_number."""
    for sec in SECTIONS:
        if sec.start_bar <= bar_number <= sec.end_bar:
            return sec
    return SECTIONS[-1]


def _place_block(dest: np.ndarray, clip: np.ndarray, blk: TrackBlock) -> None:
    """Tile a stereo clip cleanly across blk.start_bar..blk.end_bar with phase alignment."""
    s0 = bar_to_sample(blk.start_bar - 1)
    s1 = bar_to_sample(blk.end_bar)
    seg_len = max(0, s1 - s0)
    if seg_len == 0 or clip.shape[0] == 0:
        return

    c_len = clip.shape[0]
    # Keep loop phase aligned to global bar grid (s0 % c_len) so chord loops never drift
    phase_off = s0 % c_len
    idx = (np.arange(seg_len, dtype=np.int64) + phase_off) % c_len
    tiled = clip[idx].copy()

    if blk.lp_sweep is not None:
        tiled = lowpass_sweep(
            tiled,
            start_hz=blk.lp_sweep[0],
            end_hz=blk.lp_sweep[1],
            order=3,
            sample_rate=SAMPLE_RATE,
        )

    if abs(blk.gain_start - blk.gain_end) > 1e-4 or abs(blk.gain_start - 1.0) > 1e-4:
        g_curve = np.linspace(blk.gain_start, blk.gain_end, seg_len, dtype=np.float32)
        tiled *= g_curve[:, np.newaxis]

    # Gentle 6 ms raised-cosine boundary fades prevent block-edge splice clicks
    fade_n = min(seg_len // 8, int(round(0.006 * SAMPLE_RATE)))
    if fade_n > 2:
        ramp = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, fade_n, dtype=np.float32)))
        tiled[:fade_n] *= ramp[:, np.newaxis]
        tiled[-fade_n:] *= ramp[::-1, np.newaxis]

    dest[s0:s1] += tiled


def _apply_gain_schedule(audio: np.ndarray, blocks: tuple[TrackBlock, ...]) -> np.ndarray:
    """Apply a piecewise linear per-block gain mask over a continuous full-track FX buffer."""
    out = make_stereo_buffer(audio.shape[0])
    for blk in blocks:
        s0 = bar_to_sample(blk.start_bar - 1)
        s1 = min(audio.shape[0], bar_to_sample(blk.end_bar))
        seg_len = max(0, s1 - s0)
        if seg_len == 0:
            continue
        g_curve = np.linspace(blk.gain_start, blk.gain_end, seg_len, dtype=np.float32)
        seg = audio[s0:s1] * g_curve[:, np.newaxis]
        fade_n = min(seg_len // 8, int(round(0.008 * SAMPLE_RATE)))
        if fade_n > 2:
            ramp = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, fade_n, dtype=np.float32)))
            seg[:fade_n] *= ramp[:, np.newaxis]
            seg[-fade_n:] *= ramp[::-1, np.newaxis]
        out[s0:s1] += seg
    return out.astype(np.float32)


def build_arrangement_map() -> dict:
    """Build the JSON-serializable arrangement_map.json timeline for Voronoi Prism."""
    bars_meta: list[dict[str, object]] = []
    for bar_num in range(1, TOTAL_BARS + 1):
        sec = section_for_bar(bar_num)
        active: list[str] = []
        for t_name in TRACK_NAMES:
            if any(b.start_bar <= bar_num <= b.end_bar for b in ARRANGEMENT_GRID[t_name]):
                active.append(t_name)
        bars_meta.append(
            {
                "bar": bar_num,
                "start_sec": round(bar_to_seconds(bar_num - 1), 4),
                "end_sec": round(bar_to_seconds(bar_num), 4),
                "section": sec.name,
                "active_tracks": active,
            }
        )

    sections_meta = [
        {
            "name": sec.name,
            "start_bar": sec.start_bar,
            "end_bar": sec.end_bar,
            "start_sec": round(bar_to_seconds(sec.start_bar - 1), 4),
            "end_sec": round(bar_to_seconds(sec.end_bar), 4),
            "knob_focus": sec.knob_focus,
            "scene_morph": sec.scene_morph,
            "description": sec.description,
        }
        for sec in SECTIONS
    ]

    return {
        "track_id": TRACK_ID,
        "title": TRACK_TITLE,
        "audio_file": "master.ogg",
        "bpm": BPM,
        "beats_per_bar": BEATS_PER_BAR,
        "sample_rate": SAMPLE_RATE,
        "samples_per_beat": SAMPLES_PER_BEAT,
        "samples_per_bar": SAMPLES_PER_BAR,
        "total_bars": TOTAL_BARS,
        "total_samples": TOTAL_SAMPLES,
        "duration_seconds": round(TOTAL_DURATION_SECONDS, 4),
        "key": f"{ROOT_NOTE} {SCALE}",
        "tracks": list(TRACK_NAMES),
        "voronoi_warp": {
            "seed": VORONOI_SEED,
            "num_sites": VORONOI_NUM_SITES,
            "blend_groove": VORONOI_BLEND_GROOVE,
            "blend_fracture": VORONOI_BLEND_FRACTURE,
            "blend_breakdown": VORONOI_BLEND_BREAKDOWN,
        },
        "sections": sections_meta,
        "bars": bars_meta,
        "knob_automations": list(KNOB_AUTOMATIONS),
        "turnarounds": [
            {
                "bar": b,
                "time_sec": round(bar_to_seconds(b - 1), 4),
                "label": lbl,
            }
            for b, lbl in TURNAROUND_BARS
        ],
    }


def print_summary_table(arrangement_map: dict) -> None:
    """Print a concise CLI section overview table for Voronoi Prism."""
    print(f"\n=== {arrangement_map['title']} ===")
    print(
        f"BPM: {arrangement_map['bpm']} | Bars: {arrangement_map['total_bars']} | "
        f"Length: {format_timestamp(arrangement_map['duration_seconds'])} "
        f"({arrangement_map['duration_seconds']:.2f}s) | Key: {arrangement_map['key']}"
    )
    print(f"{'Section':<38} {'Bars':<10} {'Time':<13} {'Knob Focus'}")
    print("-" * 96)
    for sec in arrangement_map["sections"]:
        bar_span = f"{sec['start_bar']:>3}-{sec['end_bar']:<3}"
        t_span = f"{format_timestamp(sec['start_sec'])}-{format_timestamp(sec['end_sec'])}"
        print(f"{sec['name']:<38} {bar_span:<10} {t_span:<13} {sec['knob_focus']}")
    print()


def render_track(  # pylint: disable=too-many-locals,too-many-statements,too-many-branches
    output_dir: Path | None = None,
    export_stems: bool = False,
    quiet: bool = False,
) -> dict:
    """Render Voronoi Prism to master.ogg, optional stems, and arrangement_map.json."""
    out_dir = output_dir if output_dir is not None else OUTPUT_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1) Synthesize deterministic procedural sample bank & dry pattern clips
    if not quiet:
        print("  [1/6] Synthesizing procedural Voronoi Prism sample bank & pattern clips...")
    bank = build_voronoi_sample_bank(seed=9811)

    d_intro, sc_intro = render_drums_loop(bank, bars=4, mode="intro", seed=9821)
    d_dense_a, sc_dense_a = render_drums_loop(bank, bars=4, mode="dense_a", seed=9822)
    d_fracture, sc_fracture = render_drums_loop(bank, bars=4, mode="fracture", seed=9823)
    d_peak_b, sc_peak_b = render_drums_loop(bank, bars=4, mode="peak_b", seed=9824)
    d_break, sc_break = render_drums_loop(bank, bars=4, mode="breakdown", seed=9825)
    d_outro, sc_outro = render_drums_loop(bank, bars=4, mode="outro", seed=9826)

    clip_lib: dict[str, np.ndarray] = {
        "drums_intro": d_intro,
        "drums_dense_a": d_dense_a,
        "drums_fracture": d_fracture,
        "drums_peak_b": d_peak_b,
        "drums_breakdown": d_break,
        "drums_outro": d_outro,
        "bass_intro": render_bass_loop(4, progression="A", mode="intro", seed=9841),
        "bass_groove_a": render_bass_loop(4, progression="A", mode="groove", seed=9842),
        "bass_fracture_b": render_bass_loop(4, progression="B", mode="fracture", seed=9843),
        "bass_peak_a": render_bass_loop(4, progression="A", mode="peak", seed=9844),
        "bass_peak_b": render_bass_loop(4, progression="B", mode="peak", seed=9845),
        "bass_breakdown": render_bass_loop(4, progression="A", mode="breakdown", seed=9846),
        "lead_a_clean": render_lead_loop(4, variant="A", mutate=False, seed=9861),
        "lead_a_mutated": render_lead_loop(4, variant="A", mutate=True, seed=9862),
        "lead_b_mutated": render_lead_loop(4, variant="B", mutate=True, seed=9863),
        "voices_intro": render_voices_loop(4, progression="A", mode="intro", seed=9881),
        "voices_counter_a": render_voices_loop(4, progression="A", mode="counter", seed=9882),
        "voices_fracture_b": render_voices_loop(4, progression="B", mode="fracture", seed=9883),
        "voices_peak_a": render_voices_loop(4, progression="A", mode="peak", seed=9884),
        "voices_peak_b": render_voices_loop(4, progression="B", mode="peak", seed=9885),
        "voices_breakdown": render_voices_loop(4, progression="A", mode="breakdown", seed=9886),
    }
    sc_clips: dict[str, np.ndarray] = {
        "drums_intro": sc_intro,
        "drums_dense_a": sc_dense_a,
        "drums_fracture": sc_fracture,
        "drums_peak_b": sc_peak_b,
        "drums_breakdown": sc_break,
        "drums_outro": sc_outro,
    }

    # 2) Assemble continuous dry stems on the exact integer bar grid
    if not quiet:
        print("  [2/6] Assembling 114-bar dry timeline buffers...")
    tracks: dict[str, np.ndarray] = {
        name: make_stereo_buffer(TOTAL_SAMPLES) for name in TRACK_NAMES
    }
    sc_trigger = make_stereo_buffer(TOTAL_SAMPLES)

    for t_name in ("drums", "bass", "lead", "voices"):
        for blk in ARRANGEMENT_GRID[t_name]:
            _place_block(tracks[t_name], clip_lib[blk.clip], blk)
            if t_name == "drums":
                _place_block(sc_trigger, sc_clips[blk.clip], blk)

    # 3) Dry-first continuous FX: dotted/ping-pong delays, prism grain clouds & reverse swells
    if not quiet:
        print(
            "  [3/6] Applying continuous delays, prism grain clouds & reverse swells..."
        )
    tracks["lead"] = effect_dotted_delay(
        tracks["lead"], bpm=float(BPM), mix=0.22, feedback=0.34, cutoff_hz=3800.0
    )
    tracks["voices"] = ping_pong_delay(
        tracks["voices"],
        delay_samples=(SAMPLES_PER_BEAT * 3) // 4,
        feedback=0.32,
        mix=0.20,
        damp_hz=4200.0,
        num_taps=5,
    )

    raw_clouds = build_prism_fx_clouds(tracks["lead"], tracks["voices"], seed=9901)
    tracks["fx"] = _apply_gain_schedule(raw_clouds, ARRANGEMENT_GRID["fx"])

    # Pre-section reverse suction swells placed cleanly into the FX stem
    swell_dur = SAMPLES_PER_BEAT * 2
    swell_bars = (12, 36, 52, 92)
    for sb in swell_bars:
        swell_clip = effect_reverse_swell(
            bank.snare_snap if sb in (12, 52) else bank.kalimba_f5,
            duration_samples=swell_dur,
            curve=2.2,
            reverb_tail=True,
            sample_rate=SAMPLE_RATE,
        )
        swell_pos = max(0, bar_to_sample(sb) - swell_dur)
        mix_into(tracks["fx"], swell_clip, swell_pos, gain=0.52)

    # 4) Section scene morphs, breakdown reverb bloom & periodic fracture voice mutation
    if not quiet:
        print("  [4/6] Applying LockState intro morph, breakdown reverb & prism tail...")
    s_i0, s_i1 = bar_to_sample(0), bar_to_sample(12)
    st_seed = LockState("cell_seed", {"voices": 0.82}, lpf_hz=1800.0, reverb_wet=0.26)
    st_open = LockState("dense_idm_a", {"voices": 1.00}, lpf_hz=12500.0, reverb_wet=0.14)
    tracks["voices"][s_i0:s_i1] = apply_state_morph(
        tracks, st_seed, st_open, s_i0, s_i1, curve="cosine", bus_tracks=("voices",)
    )

    # Mutated Breakdown (Bars 77-92): rich stereo reverb bloom + extra voice mutation on voices
    s_bd0, s_bd1 = bar_to_sample(76), bar_to_sample(92)
    bd_wet = np.linspace(0.22, 0.44, s_bd1 - s_bd0, dtype=np.float32)
    tracks["voices"][s_bd0:s_bd1] = stereo_reverb_swell(
        tracks["voices"][s_bd0:s_bd1], wet_curve=bd_wet, feedback=0.78, damp=0.42
    )
    tracks["fx"][s_bd0:s_bd1] = stereo_reverb_swell(
        tracks["fx"][s_bd0:s_bd1], wet_curve=bd_wet * np.float32(0.82), feedback=0.80, damp=0.40
    )

    # Extra voice mutation accent across Voronoi Fracture Bridge lead (Bars 37-52)
    s_fr0, s_fr1 = bar_to_sample(36), bar_to_sample(52)
    tracks["lead"][s_fr0:s_fr1] = voice_mutation_filter(
        tracks["lead"][s_fr0:s_fr1],
        samples_per_bar=SAMPLES_PER_BAR,
        cell_subdiv=8,
        mutation_prob=0.34,
        glide_semitones=(-5.0, 2.0, 5.0, 7.0, 12.0),
        formant_states=("glass", "eh", "ee", "metal"),
        reverse_prob=0.24,
        glide_prob=0.40,
        stereo_split_hz=160.0,
        mix=0.42,
        seed=9943,
    )

    # Clean prism decay tail over Bars 109-114 (reverb bloom feeding into Bars 113-114 silence)
    s_t0, s_t1 = bar_to_sample(108), TOTAL_SAMPLES
    tail_wet = np.linspace(0.18, 0.56, s_t1 - s_t0, dtype=np.float32)
    tracks["voices"][s_t0:s_t1] = stereo_reverb_swell(
        tracks["voices"][s_t0:s_t1], wet_curve=tail_wet, feedback=0.78, damp=0.46
    )
    tracks["fx"][s_t0:s_t1] = stereo_reverb_swell(
        tracks["fx"][s_t0:s_t1], wet_curve=tail_wet, feedback=0.82, damp=0.44
    )

    # 5) Sidechain breathing, strict mono < 120 Hz bass enforcement & -1.0 dBFS mastering
    if not quiet:
        print("  [5/6] Sidechain ducking, mono <120 Hz enforcement & -1.0 dBFS mastering...")
    sc_bass = compute_sidechain_envelope(sc_trigger, duck_depth=0.40, release_ms=72.0)
    sc_voices = compute_sidechain_envelope(sc_trigger, duck_depth=0.28, release_ms=92.0)
    sc_fx = compute_sidechain_envelope(sc_trigger, duck_depth=0.32, release_ms=98.0)

    tracks["bass"] *= sc_bass[:, np.newaxis]
    tracks["voices"] *= sc_voices[:, np.newaxis]
    tracks["fx"] *= sc_fx[:, np.newaxis]

    # Enforce strict mono below 120 Hz on bass stem
    tracks["bass"] = stereo_width_sculpt(
        tracks["bass"], sub_mono_hz=120.0, mid_width=1.18, high_width=1.28
    )

    # Split mono sub core vs upper mix for musical bus_soft_clip glue
    bass_weighted = tracks["bass"] * np.float32(TRACK_MIX_GAINS["bass"])
    sub_bus = lowpass_filter(bass_weighted, cutoff_hz=118.0, order=4, sample_rate=SAMPLE_RATE)
    sub_m = 0.5 * (sub_bus[:, 0] + sub_bus[:, 1])
    sub_bus = np.stack((sub_m, sub_m), axis=1).astype(np.float32)

    mids_highs = (
        tracks["drums"] * np.float32(TRACK_MIX_GAINS["drums"])
        + highpass_filter(bass_weighted, cutoff_hz=118.0, order=3, sample_rate=SAMPLE_RATE)
        + tracks["lead"] * np.float32(TRACK_MIX_GAINS["lead"])
        + tracks["voices"] * np.float32(TRACK_MIX_GAINS["voices"])
        + tracks["fx"] * np.float32(TRACK_MIX_GAINS["fx"])
    ).astype(np.float32)

    master_glued = bus_soft_clip(
        sub_bus, mids_highs, sub_gain=1.16, mid_gain=0.64, drive=1.28
    )
    master_glued = stereo_width_sculpt(
        master_glued, sub_mono_hz=120.0, mid_width=1.08, high_width=1.20
    )

    # Smooth 2-bar raised-cosine outro fade to pure silence at 03:00
    end_fade = min(TOTAL_SAMPLES // 10, SAMPLES_PER_BAR * 2)
    if end_fade > 2:
        fade_curve = 0.5 * (1.0 + np.cos(np.linspace(0.0, np.pi, end_fade, dtype=np.float32)))
        master_glued[-end_fade:] *= fade_curve[:, np.newaxis]
        for t_name in TRACK_NAMES:
            tracks[t_name][-end_fade:] *= fade_curve[:, np.newaxis]

    peak = float(np.max(np.abs(master_glued)))
    target_peak = 10.0 ** (-1.0 / 20.0)
    norm_scale = target_peak / peak if peak > 1e-9 else 1.0
    master_audio = (master_glued * np.float32(norm_scale)).astype(np.float32)

    # 6) Export master.ogg, optional stems (drums, bass, lead, voices, fx), and map
    if not quiet:
        print("  [6/6] Writing master.ogg, stems & arrangement_map.json...")
    master_path = out_dir / MASTER_OGG_PATH.name
    map_path = out_dir / ARRANGEMENT_MAP_PATH.name
    write_ogg(master_path, master_audio, sample_rate=SAMPLE_RATE)
    if not quiet:
        print(f"Wrote master OGG: {master_path}")

    if export_stems:
        stem_scale = np.float32(0.68 * norm_scale)
        for t_name in TRACK_NAMES:
            stem_path = out_dir / f"stem_{t_name}.ogg"
            stem_audio = tracks[t_name] * np.float32(TRACK_MIX_GAINS[t_name]) * stem_scale
            if float(np.max(np.abs(stem_audio))) > 0.98:
                stem_audio = soft_clip(stem_audio, drive=1.10) * np.float32(0.95)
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
        description="Render the 114-bar (~03:00) 152 BPM Voronoi Prism track."
    )
    parser.add_argument(
        "--stems",
        action="store_true",
        help="Also export individual stems (drums, bass, lead, voices, fx).",
    )
    return parser.parse_args()


def main() -> None:
    """CLI entrypoint when running tracks/voronoi_prism/song.py directly."""
    args = _parse_args()
    render_track(output_dir=OUTPUT_DIR, export_stems=args.stems, quiet=False)


if __name__ == "__main__":
    main()
