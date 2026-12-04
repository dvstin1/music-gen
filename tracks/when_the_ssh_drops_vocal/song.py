# SPDX-License-Identifier: CC-BY-SA-4.0
# Copyright 2026 Dustin Massop
"""When The SSH Drops (Vocal): 152-bar (03:32) 172 BPM Drop-C Metal + Lead Vocals renderer."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from audio_io import write_ogg
from synth import (
    compute_sidechain_envelope,
    lowpass_sweep,
    make_stereo_buffer,
    soft_clip,
)
from tracks.when_the_ssh_drops import patterns as base_patterns
from tracks.when_the_ssh_drops import song as base_song
from tracks.when_the_ssh_drops_vocal.config import (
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
    VOCAL_INPUT_PATH,
    bar_to_sample,
    bar_to_seconds,
    format_timestamp,
)
from tracks.when_the_ssh_drops_vocal.patterns import render_processed_lead_vocals

# Instrumental track names reused directly from When The SSH Drops
INSTRUMENTAL_TRACK_NAMES: tuple[str, ...] = tuple(
    name for name in TRACK_NAMES if name != "lead_vocals"
)

# Vocal-triggered guitar sidechain ducking (~2.9 dB sustained pocket tuck on L/R rhythm & lead)
VOCAL_DUCK_DEPTH: float = 0.38
VOCAL_DUCK_RELEASE_MS: float = 400.0
MASTER_TARGET_DBFS: float = -0.7

# 7-layer arrangement grid: When The SSH Drops's exact 6 instrumental layers + lead_vocals
ARRANGEMENT_GRID: dict[str, tuple[base_song.TrackBlock, ...]] = {
    **base_song.ARRANGEMENT_GRID,
    "lead_vocals": (
        base_song.TrackBlock(17, 48, "vox_verse_tight", gain_start=1.00, gain_end=1.04),
        base_song.TrackBlock(49, 72, "vox_chorus_wide", gain_start=1.06, gain_end=1.10),
        base_song.TrackBlock(97, 112, "vox_breakdown_wide", gain_start=1.05, gain_end=1.08),
        base_song.TrackBlock(113, 128, "vox_callouts_massive", gain_start=1.08, gain_end=1.12),
        base_song.TrackBlock(129, 144, "vox_final_chorus_max", gain_start=1.10, gain_end=1.14),
    ),
}

TRACK_MIX_GAINS: dict[str, float] = {
    **base_song.TRACK_MIX_GAINS,
    "lead_vocals": 1.24,
}

KNOB_AUTOMATIONS: tuple[dict[str, object], ...] = (
    *base_song.KNOB_AUTOMATIONS,
    {
        "name": "Metal Vocal Chain: Stereo Doubler Widening & Guitar Sidechain Pocket",
        "effect": "process_metal_vocals (+/-9c 14ms double) + compute_sidechain_envelope (-3.1 dB)",
        "target": "lead_vocals, guitar_left, guitar_right, lead_guitar",
        "start_bar": 17,
        "end_bar": 144,
        "range": "Verse 0.22 center -> Chorus/Callouts 0.92-1.00 wide + -3.1 dB guitar tuck",
    },
)

PERFORM_FX_EVENTS: tuple[dict[str, object], ...] = (
    *base_song.PERFORM_FX_EVENTS,
    {
        "name": "Vocal-Driven Guitar Pocket Ducking & Dotted-Eighth Throws",
        "effect": "process_metal_vocals + compute_sidechain_envelope",
        "start_bar": 17,
        "end_bar": 144,
        "details": (
            "Tight -38 dBFS gate, 5:1 metal comp, 2.85 kHz presence, tube grit & ducked throws"
        ),
    },
)


def _build_instrumental_clip_library() -> dict[str, np.ndarray]:
    """Synthesize When The SSH Drops's exact instrumental clips without mutating the base track."""
    return {
        "drums_intro_slam": base_patterns.drums_intro_slam_8bars(seed=8410),
        "drums_thrash_base": base_patterns.drums_thrash_oddmeter_4bars(intense=False, seed=8420),
        "drums_thrash_intense": base_patterns.drums_thrash_oddmeter_4bars(intense=True, seed=8425),
        "drums_chorus": base_patterns.drums_chorus_drive_4bars(climax=False, seed=8430),
        "drums_bridge_toms": base_patterns.drums_bridge_toms_4bars(seed=8440),
        "drums_breakdown_a": base_patterns.drums_breakdown_halftime_4bars(
            heavy_china=False, seed=8450
        ),
        "drums_breakdown_b": base_patterns.drums_breakdown_halftime_4bars(
            heavy_china=True, seed=8455
        ),
        "drums_climax": base_patterns.drums_chorus_drive_4bars(climax=True, seed=8435),
        "drums_outro_impact": base_patterns.drums_outro_impact_8bars(seed=8460),
        "gtr_l_intro": base_patterns.guitar_intro_4bars(side="left", seed=4110),
        "gtr_l_thrash": base_patterns.guitar_thrash_oddmeter_4bars(side="left", seed=4120),
        "gtr_l_chorus": base_patterns.guitar_chorus_4bars(side="left", seed=4130),
        "gtr_l_bridge": base_patterns.guitar_bridge_4bars(side="left", seed=4140),
        "gtr_l_breakdown": base_patterns.guitar_breakdown_halftime_4bars(side="left", seed=4150),
        "gtr_l_outro": base_patterns.guitar_outro_chord_8bars(side="left", seed=4160),
        "gtr_r_intro": base_patterns.guitar_intro_4bars(side="right", seed=5211),
        "gtr_r_thrash": base_patterns.guitar_thrash_oddmeter_4bars(side="right", seed=5223),
        "gtr_r_chorus": base_patterns.guitar_chorus_4bars(side="right", seed=5237),
        "gtr_r_bridge": base_patterns.guitar_bridge_4bars(side="right", seed=5249),
        "gtr_r_breakdown": base_patterns.guitar_breakdown_halftime_4bars(side="right", seed=5259),
        "gtr_r_outro": base_patterns.guitar_outro_chord_8bars(side="right", seed=5267),
        "bass_intro": base_patterns.bass_intro_4bars(seed=8310),
        "bass_thrash": base_patterns.bass_thrash_oddmeter_4bars(seed=8320),
        "bass_chorus": base_patterns.bass_chorus_4bars(seed=8330),
        "bass_bridge": base_patterns.bass_bridge_4bars(seed=8340),
        "bass_breakdown": base_patterns.bass_breakdown_halftime_4bars(seed=8350),
        "bass_outro": base_patterns.bass_outro_chord_8bars(seed=8360),
        "lead_chorus": base_patterns.lead_chorus_harmony_4bars(octave_climax=False, seed=8510),
        "lead_solo_24": base_patterns.lead_solo_24bars(seed=8520),
        "lead_climax_oct": base_patterns.lead_chorus_harmony_4bars(octave_climax=True, seed=8530),
        "rage_fb_intro": base_patterns.rage_amp_feedback_swell(
            bars=7, base_note="C3", swell_in=True, seed=8610
        ),
        "rage_pick_scrape": base_patterns.rage_pick_scrape_1bar(seed=8620),
        "rage_power_roar": base_patterns.rage_power_roar_4bars(seed=8630),
        "rage_outro_fb": base_patterns.rage_outro_feedback_decay_8bars(seed=8640),
    }


def _render_block(
    block: base_song.TrackBlock,
    clip_lib: dict[str, np.ndarray],
) -> np.ndarray:
    """Render an instrumental TrackBlock tiled cleanly to exact integer bar length."""
    num_bars = block.end_bar - block.start_bar + 1
    n = num_bars * SAMPLES_PER_BAR
    clip = clip_lib[block.clip]
    reps = (n + clip.shape[0] - 1) // clip.shape[0]
    seg = np.tile(clip, (reps, 1))[:n].astype(np.float32, copy=True)

    if block.lp_sweep is not None:
        seg = lowpass_sweep(seg, block.lp_sweep[0], block.lp_sweep[1], order=3)

    if abs(block.gain_start - block.gain_end) > 1e-6:
        ramp = np.linspace(block.gain_start, block.gain_end, n, dtype=np.float32)[:, np.newaxis]
        seg *= ramp
    elif abs(block.gain_start - 1.0) > 1e-6:
        seg *= np.float32(block.gain_start)

    edge = min(n // 4, int(0.004 * SAMPLE_RATE))
    if edge > 1:
        fade = np.linspace(0.0, 1.0, edge, dtype=np.float32)[:, np.newaxis]
        seg[:edge] *= fade
        seg[-edge:] *= fade[::-1]
    return seg


def build_arrangement_map() -> dict:
    """Build declarative 7-layer arrangement_map.json for When The SSH Drops (Vocal)."""
    sections_meta = [
        {
            "name": sec.name,
            "start_bar": sec.start_bar,
            "end_bar": sec.end_bar,
            "start_sec": round(bar_to_seconds(sec.start_bar - 1), 4),
            "end_sec": round(bar_to_seconds(sec.end_bar), 4),
            "start_time": format_timestamp(round(bar_to_seconds(sec.start_bar - 1))),
            "end_time": format_timestamp(round(bar_to_seconds(sec.end_bar))),
            "scene_morph": sec.scene_morph,
            "knob_focus": sec.knob_focus,
            "drive_range": [sec.drive_range[0], sec.drive_range[1]],
            "description": sec.description,
        }
        for sec in base_song.SECTIONS
    ]

    bars_meta: list[dict] = []
    for bar_num in range(1, TOTAL_BARS + 1):
        sec = base_song.section_for_bar(bar_num)
        s0 = bar_to_sample(bar_num - 1)
        s1 = bar_to_sample(bar_num)
        t0 = s0 / float(SAMPLE_RATE)
        t1 = s1 / float(SAMPLE_RATE)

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
            else:
                span = max(1, blk.end_bar - blk.start_bar + 1)
                idx = bar_num - blk.start_bar
                g0 = blk.gain_start + (blk.gain_end - blk.gain_start) * (idx / float(span))
                g1 = blk.gain_start + (blk.gain_end - blk.gain_start) * ((idx + 1) / float(span))
                track_states[t_name] = {
                    "active": True,
                    "clip": blk.clip,
                    "gain": round(0.5 * (g0 + g1), 3),
                    "gain_start": round(g0, 3),
                    "gain_end": round(g1, 3),
                    "lp_cutoff_hz": None,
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
        "bpm_display": f"{BPM} BPM",
        "sample_rate": SAMPLE_RATE,
        "bpm": BPM,
        "beats_per_bar": BEATS_PER_BAR,
        "total_bars": TOTAL_BARS,
        "samples_per_beat": SAMPLES_PER_BEAT,
        "samples_per_bar": SAMPLES_PER_BAR,
        "total_samples": TOTAL_SAMPLES,
        "duration_seconds": round(TOTAL_DURATION_SECONDS, 4),
        "duration_formatted": format_timestamp(round(TOTAL_DURATION_SECONDS)),
        "root_note": ROOT_NOTE,
        "scale": SCALE,
        "tracks": list(TRACK_NAMES),
        "knob_automations": list(KNOB_AUTOMATIONS),
        "perform_fx": list(PERFORM_FX_EVENTS),
        "cutouts": list(base_song.CUTOUT_EVENTS),
        "turnarounds": list(base_song.TURNAROUND_EVENTS),
        "sections": sections_meta,
        "bars": bars_meta,
    }


def print_summary_table(arrangement_map: dict) -> None:
    """Print a concise Bar-to-Timestamp summary table to stdout."""
    print()
    print("=" * 128)
    print(
        f"  WHEN THE SSH DROPS (VOCAL) RENDER COMPLETE  |  {BPM} BPM  |  "
        f"Drop C / Phrygian Dominant  |  {TOTAL_BARS} Bars "
        f"({arrangement_map['duration_formatted']} / {arrangement_map['duration_seconds']:.2f}s)"
    )
    print("=" * 128)
    print(
        f"  {'Bars':<10} {'Time':<13} {'Section':<36} {'Feel / Technique':<28} {'Active Tracks'}"
    )
    print("-" * 128)
    bars = arrangement_map["bars"]
    for sec in arrangement_map["sections"]:
        sb, eb = sec["start_bar"], sec["end_bar"]
        active = [
            t
            for t in TRACK_NAMES
            if any(bars[b - 1]["tracks"][t]["active"] for b in range(sb, eb + 1))
        ]
        print(
            f"  {sb:03d}-{eb:03d}    {sec['start_time']}-{sec['end_time']:<7} "
            f"{sec['name']:<36} {sec['scene_morph']:<28} {', '.join(active)}"
        )
    print("=" * 128)
    print()


def mix_vocal_and_instrumental_stems(
    tracks: dict[str, np.ndarray],
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Apply kick-to-bass tuck, vocal-driven guitar ducking (~3.1 dB), and sum 7 stems."""
    kick_tuck = compute_sidechain_envelope(
        tracks["drums_metal"], duck_depth=0.22, release_ms=42.0, lowpass_hz=150.0
    )
    bass_mixed = (
        tracks["bass_guitar"]
        * kick_tuck[:, np.newaxis]
        * np.float32(TRACK_MIX_GAINS["bass_guitar"])
    )

    lead_vocals_mixed = tracks["lead_vocals"] * np.float32(TRACK_MIX_GAINS["lead_vocals"])

    # Vocal-driven sidechain ducking (~3.1 dB) carving a clear pocket in rhythm & lead guitars
    vocal_duck = compute_sidechain_envelope(
        lead_vocals_mixed,
        duck_depth=VOCAL_DUCK_DEPTH,
        release_ms=VOCAL_DUCK_RELEASE_MS,
        lowpass_hz=None,
        sample_rate=SAMPLE_RATE,
    )
    vocal_duck_col = vocal_duck[:, np.newaxis]

    solo_s0, solo_s1 = bar_to_sample(72), bar_to_sample(96)
    gtr_l = tracks["guitar_left"] * np.float32(TRACK_MIX_GAINS["guitar_left"]) * vocal_duck_col
    gtr_r = tracks["guitar_right"] * np.float32(TRACK_MIX_GAINS["guitar_right"]) * vocal_duck_col
    gtr_l[solo_s0:solo_s1] *= np.float32(0.86)
    gtr_r[solo_s0:solo_s1] *= np.float32(0.86)

    lead_mixed = (
        tracks["lead_guitar"] * np.float32(TRACK_MIX_GAINS["lead_guitar"]) * vocal_duck_col
    )
    drums_mixed = tracks["drums_metal"] * np.float32(TRACK_MIX_GAINS["drums_metal"])
    rage_mixed = tracks["rage_ambience"] * np.float32(TRACK_MIX_GAINS["rage_ambience"])

    mixed_stems: dict[str, np.ndarray] = {
        "drums_metal": drums_mixed,
        "guitar_left": gtr_l,
        "guitar_right": gtr_r,
        "bass_guitar": bass_mixed,
        "lead_guitar": lead_mixed,
        "rage_ambience": rage_mixed,
        "lead_vocals": lead_vocals_mixed,
    }
    total_mix = (
        drums_mixed
        + gtr_l
        + gtr_r
        + bass_mixed
        + lead_mixed
        + rage_mixed
        + lead_vocals_mixed
    ).astype(np.float32)
    return mixed_stems, total_mix


def _export_stems_to_dir(
    target_dir: Path,
    mixed_stems: dict[str, np.ndarray],
    norm_scale: float,
    quiet: bool,
) -> None:
    """Write all 7 individual stem_*.ogg files plus stem_bass.ogg compatibility stem."""
    stem_scale = np.float32(0.56 * norm_scale)
    for t_name in TRACK_NAMES:
        stem_path = target_dir / f"stem_{t_name}.ogg"
        stem_audio = mixed_stems[t_name] * stem_scale
        if float(np.max(np.abs(stem_audio))) > 0.98:
            stem_audio = soft_clip(stem_audio, drive=1.1) * np.float32(0.95)
        write_ogg(stem_path, stem_audio, sample_rate=SAMPLE_RATE)
        if not quiet:
            print(f"Wrote stem OGG:   {stem_path}")

    bass_stem_path = target_dir / "stem_bass.ogg"
    bass_stem = mixed_stems["bass_guitar"] * stem_scale
    if float(np.max(np.abs(bass_stem))) > 0.98:
        bass_stem = soft_clip(bass_stem, drive=1.1) * np.float32(0.95)
    write_ogg(bass_stem_path, bass_stem, sample_rate=SAMPLE_RATE)
    if not quiet:
        print(f"Wrote stem OGG:   {bass_stem_path}")


def _render_instrumental_stems() -> dict[str, np.ndarray]:
    """Render all 6 When The SSH Drops instrumental stereo stems at 172 BPM / 152 bars."""
    clip_lib = _build_instrumental_clip_library()
    tracks: dict[str, np.ndarray] = {
        name: make_stereo_buffer(TOTAL_SAMPLES) for name in INSTRUMENTAL_TRACK_NAMES
    }
    for t_name in INSTRUMENTAL_TRACK_NAMES:
        t_buf = tracks[t_name]
        for blk in ARRANGEMENT_GRID[t_name]:
            s0 = bar_to_sample(blk.start_bar - 1)
            seg = _render_block(blk, clip_lib)
            s1 = min(TOTAL_SAMPLES, s0 + seg.shape[0])
            t_buf[s0:s1] += seg[: s1 - s0]
    return tracks


def render_track(
    output_dir: Path | None = None,
    export_stems: bool = False,
    quiet: bool = False,
    *,
    vocal_path: Path | None = None,
) -> dict:
    """Render the full 152-bar (03:32) When The SSH Drops (Vocal) 7-layer master, stems & map."""
    target_dir = output_dir if output_dir is not None else OUTPUT_DIR
    target_dir.mkdir(parents=True, exist_ok=True)
    src_vocal = vocal_path if vocal_path is not None else VOCAL_INPUT_PATH

    if not quiet:
        print(f"Rendering {TRACK_TITLE} ({TOTAL_BARS} bars @ {BPM} BPM, 03:32)...")
        print("  1/3 Rendering When The SSH Drops instrumental stems (152 bars @ 172 BPM)...")

    tracks = _render_instrumental_stems()

    if not quiet:
        print(f"  2/3 Processing lead_vocals from {src_vocal} via synth.process_metal_vocals...")
    tracks["lead_vocals"], vocals_loaded = render_processed_lead_vocals(
        vocal_path=src_vocal,
        total_samples=TOTAL_SAMPLES,
        sample_rate=SAMPLE_RATE,
    )
    if not quiet and not vocals_loaded:
        print(f"      Note: {src_vocal} not found; rendering with silent lead_vocals fallback.")

    if not quiet:
        print("  3/3 Mixing 7 layers with vocal-driven guitar ducking & -0.7 dBFS master bus...")
    mixed_stems, total_mix = mix_vocal_and_instrumental_stems(tracks)
    master_audio, norm_scale = base_song.apply_master_bus(
        total_mix, target_dbfs=MASTER_TARGET_DBFS
    )

    write_ogg(target_dir / MASTER_OGG_PATH.name, master_audio, sample_rate=SAMPLE_RATE)
    if not quiet:
        print(f"Wrote master OGG: {target_dir / MASTER_OGG_PATH.name}")

    if export_stems:
        _export_stems_to_dir(target_dir, mixed_stems, norm_scale, quiet)

    arrangement_map = build_arrangement_map()
    with (target_dir / ARRANGEMENT_MAP_PATH.name).open("w", encoding="utf-8") as fh:
        json.dump(arrangement_map, fh, indent=2)
    if not quiet:
        print(f"Wrote timeline:   {target_dir / ARRANGEMENT_MAP_PATH.name}")
        print_summary_table(arrangement_map)

    return arrangement_map


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Render the 152-bar (03:32) When The SSH Drops (Vocal) 172 BPM Metal + Vocals track."
        )
    )
    parser.add_argument("--stems", action="store_true", help="Also export individual stem OGGs.")
    return parser.parse_args()


if __name__ == "__main__":
    cli_args = _parse_args()
    render_track(export_stems=cli_args.stems)
