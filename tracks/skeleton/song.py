# SPDX-License-Identifier: CC-BY-SA-4.0
# Copyright 2026 Dustin Massop
"""Skeleton: 48-bar (~82.3s) 140 BPM aggressive phonk arrangement & OGG renderer."""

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
)
from tracks.skeleton.config import (
    ARRANGEMENT_MAP_PATH,
    BEATS_PER_BAR,
    BPM,
    CHORUS_PITCH_SEMITONES,
    CHORUS_SPEED_FACTOR,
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
from tracks.skeleton.patterns import (
    build_bass_notes_and_cutouts,
    render_beepy_glitch_clip,
    render_buzzy_portamento_clip,
    render_chorus_hook_4bars,
    render_drums_block,
    render_grunge_cowbell_clip,
    render_sustained_reese_track,
)


@dataclass(frozen=True)
class Section:
    """Named 16-bar musical block (1-based inclusive bars)."""

    name: str
    start_bar: int
    end_bar: int
    description: str


@dataclass(frozen=True)
class TrackBlock:
    """Declarative arrangement block for a melodic/hook track."""

    start_bar: int
    end_bar: int
    clip: str
    gain_start: float = 1.0
    gain_end: float = 1.0
    lp_sweep: Optional[tuple[float, float]] = None


# Three 16-bar blocks = 48 bars total (~82.3s at 140 BPM)
SECTIONS: tuple[Section, ...] = (
    Section(
        "Block 1: Heavy Assault",
        1,
        16,
        "Sustained Reese bass w/ 165-240ms micro-cutouts + cowbell + glitch + Chorus I (13-16)",
    ),
    Section(
        "Block 2: 16-Bar Bass Dropout",
        17,
        32,
        "Complete 16-bar bass silence — pure trap drums, melodies, riser & Chorus II (29-32)",
    ),
    Section(
        "Block 3: Max Drive Return",
        33,
        48,
        "Full-power max-drive sustained bass slams back in + all layers + Chorus III (45-48)",
    ),
)


ARRANGEMENT_GRID: dict[str, list[TrackBlock]] = {
    "drums_phonk": [
        TrackBlock(1, 16, "drums_main", gain_start=1.0, gain_end=1.0),
        TrackBlock(17, 32, "drums_breakdown", gain_start=1.0, gain_end=1.05),
        TrackBlock(33, 48, "drums_max", gain_start=1.08, gain_end=1.08),
    ],
    "reese_bass": [
        TrackBlock(1, 16, "reese_block1_cutouts", gain_start=1.0, gain_end=1.04),
        # Bars 17-32 intentionally OMITTED: complete 16-bar bass dropout!
        TrackBlock(33, 48, "reese_block3_max_drive", gain_start=1.12, gain_end=1.15),
    ],
    "grunge_cowbell": [
        TrackBlock(1, 8, "cowbell_a", gain_start=0.88, gain_end=0.96),
        TrackBlock(9, 12, "cowbell_b", gain_start=0.96, gain_end=1.00),
        TrackBlock(13, 16, "cowbell_a", gain_start=0.68, gain_end=0.72),
        TrackBlock(17, 24, "cowbell_b", gain_start=0.98, gain_end=1.02),
        TrackBlock(25, 28, "cowbell_a", gain_start=0.95, gain_end=1.00),
        TrackBlock(29, 32, "cowbell_a", gain_start=0.72, gain_end=0.78),
        TrackBlock(33, 40, "cowbell_b", gain_start=1.00, gain_end=1.05),
        TrackBlock(41, 44, "cowbell_a", gain_start=0.98, gain_end=1.02),
        TrackBlock(45, 48, "cowbell_b", gain_start=0.74, gain_end=0.80),
    ],
    "beepy_glitch": [
        TrackBlock(5, 12, "glitch_a", gain_start=0.82, gain_end=0.94),
        TrackBlock(17, 24, "glitch_b", gain_start=0.92, gain_end=1.00),
        TrackBlock(25, 28, "glitch_a", gain_start=0.96, gain_end=1.00),
        TrackBlock(33, 36, "glitch_a", gain_start=0.92, gain_end=0.96),
        TrackBlock(37, 44, "glitch_b", gain_start=0.96, gain_end=1.02),
        TrackBlock(45, 48, "glitch_b", gain_start=0.66, gain_end=0.72),
    ],
    "buzzy_porta": [
        TrackBlock(9, 16, "porta_a", gain_start=0.76, gain_end=0.92, lp_sweep=(1200.0, 3400.0)),
        TrackBlock(21, 28, "porta_b", gain_start=0.88, gain_end=1.00),
        TrackBlock(29, 32, "porta_a", gain_start=0.78, gain_end=0.96, lp_sweep=(1600.0, 3600.0)),
        TrackBlock(33, 40, "porta_b", gain_start=0.96, gain_end=1.04),
        TrackBlock(41, 48, "porta_b", gain_start=0.92, gain_end=1.00),
    ],
    # 16-bar repeating pitch-shifted (+4st) & time-compressed (~1.26x) Chorus Hook!
    "chorus_hook": [
        TrackBlock(13, 16, "chorus_shifted_4bar", gain_start=0.96, gain_end=1.00),
        TrackBlock(29, 32, "chorus_shifted_4bar", gain_start=1.02, gain_end=1.08),
        TrackBlock(45, 48, "chorus_shifted_4bar", gain_start=1.04, gain_end=1.08),
    ],
}

TRACK_MIX_GAINS: dict[str, float] = {
    "drums_phonk": 1.10,
    "reese_bass": 1.06,
    "grunge_cowbell": 0.72,
    "beepy_glitch": 0.56,
    "buzzy_porta": 0.62,
    "chorus_hook": 0.78,
}


def section_for_bar(bar_number: int) -> Section:
    """Return the Section containing 1-based bar_number."""
    for sec in SECTIONS:
        if sec.start_bar <= bar_number <= sec.end_bar:
            return sec
    return SECTIONS[-1]


def _loop_clip(clip: np.ndarray, target_samples: int) -> np.ndarray:
    """Tile a stereo clip seamlessly to target_samples."""
    if clip.shape[0] >= target_samples:
        return clip[:target_samples].copy()
    reps = int(np.ceil(target_samples / float(clip.shape[0])))
    return np.tile(clip, (reps, 1))[:target_samples].copy()


def _render_block(block: TrackBlock, clip_lib: dict[str, np.ndarray]) -> np.ndarray:
    """Render a melodic/hook TrackBlock with gain ramp and optional low-pass sweep."""
    num_bars = block.end_bar - block.start_bar + 1
    seg_len = num_bars * SAMPLES_PER_BAR
    seg = _loop_clip(clip_lib[block.clip], seg_len)

    if block.lp_sweep is not None:
        seg = lowpass_sweep(
            seg,
            start_hz=block.lp_sweep[0],
            end_hz=block.lp_sweep[1],
            order=3,
            sample_rate=SAMPLE_RATE,
        )

    if block.gain_start != 1.0 or block.gain_end != 1.0:
        ramp = np.linspace(block.gain_start, block.gain_end, seg_len, dtype=np.float32)
        seg = seg * ramp[:, np.newaxis]
    return seg


def apply_master_bus(
    tracks: dict[str, np.ndarray],
    target_dbfs: float = -0.6,
) -> tuple[np.ndarray, float]:
    """Aggressive phonk master bus: weighted sum, glue saturation, hard ceiling & normalize."""
    mix = make_stereo_buffer(TOTAL_SAMPLES)
    for t_name in TRACK_NAMES:
        mix += tracks[t_name] * np.float32(TRACK_MIX_GAINS[t_name])

    # Aggressive phonk loudness/glue bus
    glued = soft_clip(mix * np.float32(0.56), drive=1.65)
    glued = np.clip(glued * np.float32(1.06), -0.995, 0.995).astype(np.float32)

    peak = float(np.max(np.abs(glued)))
    target_peak = 10.0 ** (target_dbfs / 20.0)
    norm_scale = target_peak / peak if peak > 1e-9 else 1.0
    return (glued * np.float32(norm_scale)).astype(np.float32), norm_scale


def build_arrangement_map() -> dict:
    """Build 48-bar timestamp & track-activity map for player.py and CLI reporting."""
    sections_meta = [
        {
            "name": sec.name,
            "start_bar": sec.start_bar,
            "end_bar": sec.end_bar,
            "start_sec": round(bar_to_seconds(sec.start_bar - 1), 4),
            "end_sec": round(bar_to_seconds(sec.end_bar), 4),
            "start_time": format_timestamp(bar_to_seconds(sec.start_bar - 1)),
            "end_time": format_timestamp(bar_to_seconds(sec.end_bar)),
            "description": sec.description,
        }
        for sec in SECTIONS
    ]

    _, b1_cuts, _, b3_cuts = build_bass_notes_and_cutouts()
    cutouts_meta = [
        {
            "start_sec": round(c0 / float(SAMPLE_RATE), 4),
            "end_sec": round(c1 / float(SAMPLE_RATE), 4),
            "duration_ms": round((c1 - c0) * 1000.0 / float(SAMPLE_RATE), 1),
        }
        for c0, c1 in (b1_cuts + b3_cuts)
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
        "bpm_display": f"{BPM} BPM (Aggressive Phonk)",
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
        "chorus_pitch_semitones": CHORUS_PITCH_SEMITONES,
        "chorus_speed_factor": round(CHORUS_SPEED_FACTOR, 5),
        "bass_cutouts": cutouts_meta,
        "tracks": list(TRACK_NAMES),
        "sections": sections_meta,
        "bars": bars_meta,
    }


def print_summary_table(arrangement_map: dict) -> None:
    """Print the 3-block overview and full 48-bar timestamp & track-activity table."""
    print()
    print("=" * 98)
    print(
        f"  SKELETON — {BPM} BPM | {ROOT_NOTE} {SCALE.title()} | "
        f"{TOTAL_BARS} Bars | {arrangement_map['duration_seconds']:.2f}s "
        f"({arrangement_map['duration_formatted']})"
    )
    print(
        f"  Chorus Hook: +{CHORUS_PITCH_SEMITONES:g} st / {CHORUS_SPEED_FACTOR:.3f}x speed-up "
        f"| Bass Micro-Cutouts: {len(arrangement_map['bass_cutouts'])} (165-245 ms)"
    )
    print("=" * 98)
    print(f"  {'SECTION':<30} {'BARS':<9} {'TIME SPAN':<17} DESCRIPTION")
    print("-" * 98)
    for sec in arrangement_map["sections"]:
        span = f"{sec['start_bar']:>2d}-{sec['end_bar']:<2d}"
        tspan = f"{sec['start_sec']:5.2f}s - {sec['end_sec']:5.2f}s"
        print(f"  {sec['name']:<30} {span:<9} {tspan:<17} {sec['description']}")

    print("-" * 98)
    print(f"  {'BAR':<4} {'TIME':<7} {'SEC':<7} {'SECTION':<28} ACTIVE LAYERS")
    print("-" * 98)
    short_names = {
        "drums_phonk": "DRUMS",
        "reese_bass": "BASS",
        "grunge_cowbell": "COWBELL",
        "beepy_glitch": "GLITCH",
        "buzzy_porta": "PORTA",
        "chorus_hook": "CHORUS*",
    }
    for entry in arrangement_map["bars"]:
        active_labels = [
            short_names[t] for t in TRACK_NAMES if entry["tracks"][t]["active"]
        ]
        print(
            f"  {entry['bar']:>3d}  {entry['start_time']:<7} {entry['start_sec']:6.2f}s "
            f"{entry['section']:<28} {', '.join(active_labels)}"
        )
    print("=" * 98)
    print()


def render_track(
    output_dir: Path = OUTPUT_DIR,
    export_stems: bool = False,
    quiet: bool = False,
) -> dict:
    """Render the full 48-bar Agro Phonk track to OGG, plus optional stems & map."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if not quiet:
        print(
            f"Rendering {TRACK_TITLE} ({TOTAL_BARS} bars / {TOTAL_DURATION_SECONDS:.2f}s @ {BPM} BPM)..."
        )

    # 1) Render drums across the three 16-bar blocks + sidechain trigger bus
    if not quiet:
        print("  [1/6] Phonk drums + rapid 16th/32nd trap hi-hat rolls & riser...")
    drums_full = make_stereo_buffer(TOTAL_SAMPLES)
    sc_trigger = make_stereo_buffer(TOTAL_SAMPLES)

    d1, sc1 = render_drums_block(16, mode="main", end_riser=False)
    d2, sc2 = render_drums_block(16, mode="breakdown", end_riser=True)
    d3, sc3 = render_drums_block(16, mode="max", end_riser=False)

    s16 = bar_to_sample(16)
    s32 = bar_to_sample(32)
    drums_full[:s16] = d1
    drums_full[s16:s32] = d2
    drums_full[s32:] = d3 * np.float32(1.06)
    sc_trigger[:s16] = sc1
    sc_trigger[s16:s32] = sc2
    sc_trigger[s32:] = sc3

    # 2) Heavy sustained 808/Reese bass with micro-cutouts & complete 16-bar dropout (Bars 17-32)
    if not quiet:
        print("  [2/6] Heavy sustained Reese bass (150-250ms micro-cutouts + Bars 17-32 dropout)...")
    reese_bass = render_sustained_reese_track(TOTAL_SAMPLES)

    # 3) Four distinct melodic & hook layers
    if not quiet:
        print("  [3/6] Layer 1: Grungy distorted low-mid cowbell/saw melody...")
        print("  [4/6] Layer 2: High-pitch beepy lead w/ upward pitch-shift glitches...")
        print("  [5/6] Layer 3: Buzzy multi-sound portamento synth...")
        print("  [6/6] Layer 4: 16-bar repeating pitched-up/time-compressed chorus hook...")

    clip_lib: dict[str, np.ndarray] = {
        "cowbell_a": render_grunge_cowbell_clip("a"),
        "cowbell_b": render_grunge_cowbell_clip("b"),
        "glitch_a": render_beepy_glitch_clip("a"),
        "glitch_b": render_beepy_glitch_clip("b"),
        "porta_a": render_buzzy_portamento_clip("a"),
        "porta_b": render_buzzy_portamento_clip("b"),
        "chorus_shifted_4bar": render_chorus_hook_4bars(),
    }

    tracks: dict[str, np.ndarray] = {
        "drums_phonk": drums_full,
        "reese_bass": reese_bass,
        "grunge_cowbell": make_stereo_buffer(TOTAL_SAMPLES),
        "beepy_glitch": make_stereo_buffer(TOTAL_SAMPLES),
        "buzzy_porta": make_stereo_buffer(TOTAL_SAMPLES),
        "chorus_hook": make_stereo_buffer(TOTAL_SAMPLES),
    }

    for t_name in ("grunge_cowbell", "beepy_glitch", "buzzy_porta", "chorus_hook"):
        buf = tracks[t_name]
        for blk in ARRANGEMENT_GRID[t_name]:
            s0 = bar_to_sample(blk.start_bar - 1)
            seg = _render_block(blk, clip_lib)
            s1 = min(TOTAL_SAMPLES, s0 + seg.shape[0])
            buf[s0:s1] += seg[: s1 - s0]

    # Aggressive kick/snare-driven sidechain ducking on sustained bass & buzzy portamento synth
    if not quiet:
        print("  Applying aggressive sidechain ducking to reese_bass & buzzy_porta...")
    sc_bass = compute_sidechain_envelope(
        sc_trigger, duck_depth=0.64, release_ms=95.0, sample_rate=SAMPLE_RATE
    )
    sc_porta = compute_sidechain_envelope(
        sc_trigger, duck_depth=0.44, release_ms=105.0, sample_rate=SAMPLE_RATE
    )
    tracks["reese_bass"] *= sc_bass[:, np.newaxis]
    tracks["buzzy_porta"] *= sc_porta[:, np.newaxis]
    # Re-guarantee dead silence across the 16-bar bass dropout (Bars 17-32)
    tracks["reese_bass"][s16:s32] = 0.0

    if not quiet:
        print("  Mixing master bus (phonk saturation + -0.6 dBFS normalization)...")
    master_audio, norm_scale = apply_master_bus(tracks, target_dbfs=-0.6)

    master_path = output_dir / MASTER_OGG_PATH.name
    map_path = output_dir / ARRANGEMENT_MAP_PATH.name
    write_ogg(master_path, master_audio, sample_rate=SAMPLE_RATE)
    if not quiet:
        print(f"Wrote master OGG: {master_path}")

    if export_stems:
        stem_scale = np.float32(0.56 * norm_scale)
        for t_name in TRACK_NAMES:
            stem_path = output_dir / f"stem_{t_name}.ogg"
            stem_audio = tracks[t_name] * np.float32(TRACK_MIX_GAINS[t_name]) * stem_scale
            if float(np.max(np.abs(stem_audio))) > 0.98:
                stem_audio = soft_clip(stem_audio, drive=1.15) * np.float32(0.95)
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
        description="Render the 48-bar (~82.3s) 140 BPM Skeleton aggressive phonk track."
    )
    parser.add_argument(
        "--stems",
        action="store_true",
        help="Also export individual stem OGGs (output/skeleton/stem_*.ogg).",
    )
    return parser.parse_args()


def main() -> None:
    """CLI entrypoint when running tracks/skeleton/song.py directly."""
    args = _parse_args()
    render_track(output_dir=OUTPUT_DIR, export_stems=args.stems, quiet=False)


if __name__ == "__main__":
    main()
