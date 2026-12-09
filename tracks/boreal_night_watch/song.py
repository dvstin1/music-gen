# SPDX-License-Identifier: CC-BY-SA-4.0
# Copyright 2026 Dustin Massop
"""Boreal Night Watch: 92-bar (~04:29) 82 BPM F Dorian late-night lo-fi renderer."""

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
from tracks.boreal_night_watch.config import (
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
    TRACK_ID,
    TRACK_NAMES,
    TRACK_TITLE,
    bar_to_sample,
    bar_to_seconds,
    format_timestamp,
)
from tracks.boreal_night_watch.patterns import (
    CYCLE_BARS,
    bass_bus_loop,
    drums_lofi_loop,
    forest_night_air_loop,
    mid_bass_loop,
    rhodes_chords_loop,
    sub_bass_loop,
    wistful_lead_loop,
)

MASTER_PEAK_DBFS: float = -1.4


@dataclass(frozen=True)
class SectionSpec:
    """Named structural section spanning 1-based inclusive bars [start_bar, end_bar]."""

    name: str
    start_bar: int
    end_bar: int
    knob_focus: str
    scene: str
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


SECTIONS: tuple[SectionSpec, ...] = (
    SectionSpec(
        "Dusk Perch", 1, 12, "Tape-Warm Rhodes + Breeze Air", "forest_roost",
        "Tape-warm Rhodes, soft breeze air, gentle shaker/rim pulse",
    ),
    SectionSpec(
        "Quiet Canopy", 13, 28, "Sub/Mid Bass + Dusty Boom-Bap Lock-In", "forest_roost",
        "Warm sub/mid bass and the dusty boom-bap pocket lock in",
    ),
    SectionSpec(
        "Moonlit Vigil", 29, 48, "Wistful Lead / Soft Bell Call-and-Response", "forest_roost",
        "Wistful lead and soft bell call-and-response theme enters",
    ),
    SectionSpec(
        "Meadow Watch — Breakdown", 49, 64, "LockState Reverb Swell Suspense", "meadow_hunt",
        "Drums pull back to brushed hats/rims; reverb-swell tension over the hunting scene",
    ),
    SectionSpec(
        "Deep Focus Groove", 65, 80, "Full Pocket + Octave-Lifted Bell Counter", "forest_roost",
        "Full warm pocket returns with octave-lifted bell counter-harmony",
    ),
    SectionSpec(
        "Pre-Dawn Roost", 81, 92, "Live-Looper Mute-Out + LPF 1600 -> 420 Hz", "forest_roost",
        "Progressive live-looper mute-out and gentle low-pass fade",
    ),
)

ARRANGEMENT_GRID: dict[str, tuple[TrackBlock, ...]] = {
    "drums_lofi": (
        TrackBlock(1, 12, "intro", 0.0, 1.0),
        TrackBlock(13, 48, "pocket", 0.92, 0.98),
        TrackBlock(49, 64, "breakdown", 0.78, 0.84),
        TrackBlock(65, 80, "groove", 0.98, 0.96),
        TrackBlock(81, 84, "outro", 0.82, 0.40, lp_sweep=(1600.0, 420.0)),
    ),
    "sub_bass": (
        TrackBlock(13, 48, "main", 0.80, 0.94),
        TrackBlock(49, 64, "sparse", 0.62, 0.70),
        TrackBlock(65, 80, "main", 0.96, 0.94),
        TrackBlock(81, 90, "main", 0.88, 0.0),
    ),
    "mid_bass": (
        TrackBlock(13, 48, "main", 0.70, 0.88),
        TrackBlock(65, 80, "groove", 0.90, 0.88),
        TrackBlock(81, 86, "main", 0.78, 0.0),
    ),
    "rhodes_chords": (
        TrackBlock(1, 12, "main", 0.60, 0.92),
        TrackBlock(13, 48, "main", 0.92, 0.96),
        TrackBlock(49, 64, "soft", 0.84, 0.90),
        TrackBlock(65, 80, "main", 0.96, 0.96),
        TrackBlock(81, 92, "soft", 0.90, 0.20, lp_sweep=(1600.0, 420.0)),
    ),
    "wistful_lead": (
        TrackBlock(29, 48, "theme", 0.84, 0.96),
        TrackBlock(49, 64, "bells_only", 0.80, 0.90),
        TrackBlock(65, 80, "counter", 0.96, 0.96),
        TrackBlock(81, 88, "bells_only", 0.84, 0.0, lp_sweep=(1600.0, 420.0)),
    ),
    "forest_night_air": (
        TrackBlock(1, 12, "dusk", 0.70, 0.92),
        TrackBlock(13, 48, "canopy", 0.90, 0.92),
        TrackBlock(49, 64, "hollow", 0.96, 1.02),
        TrackBlock(65, 80, "canopy", 0.92, 0.90),
        TrackBlock(81, 92, "dawn", 0.92, 0.34, lp_sweep=(1600.0, 420.0)),
    ),
}

TRACK_MIX_GAINS: dict[str, float] = {
    "drums_lofi": 0.78,
    "sub_bass": 0.30,
    "mid_bass": 0.30,
    "rhodes_chords": 2.30,
    "wistful_lead": 1.90,
    "forest_night_air": 1.90,
}
BASS_BUS_GAIN: float = 0.31

KNOB_AUTOMATIONS: tuple[dict, ...] = (
    {
        "name": "Dusk Perch Air Opening",
        "start_bar": 1, "end_bar": 12,
        "target": "forest_night_air",
        "range": "LockState lpf 2.2k -> 9k, reverb 22% -> 12%",
    },
    {
        "name": "Meadow Watch Suspense Reverb Swell",
        "start_bar": 49, "end_bar": 64,
        "target": "wistful_lead + rhodes_chords + forest_night_air",
        "range": "stereo_reverb_swell wet 20% -> 50% + LockState hush",
    },
    {
        "name": "Pre-Dawn Live-Looper Mute-Out",
        "start_bar": 81, "end_bar": 92,
        "target": "drums_lofi -> mid_bass -> lead -> sub_bass -> rhodes -> air",
        "range": "layers drop out in order; low-pass 1600 Hz -> 420 Hz",
    },
)

FX_TELEMETRY: dict[str, dict] = {
    "drums_lofi": {"swing": SWING, "jitter_ms": 3.2, "sampler": "12-bit /2", "glue_wet": 0.16},
    "sub_bass": {"attack_ms": 14, "duck_depth": 0.38, "release_ms": 135.0, "mono_below_hz": 115},
    "mid_bass": {"band_hz": [120, 480], "bus": "bus_soft_clip 1.28/0.42/1.22"},
    "rhodes_chords": {"tape_wobble": True, "chorus_mix": 0.30, "pad_cutoff_hz": 1650},
    "wistful_lead": {"dotted_delay_mix": 0.22, "delay_cutoff_hz": 1650},
    "forest_night_air": {"lowpass_hz": 1200, "speaker": "cassette"},
}

TURNAROUND_BARS: tuple[tuple[int, str], ...] = (
    (12, "tape_pocket_entry"),
    (28, "wistful_theme_entry"),
    (48, "meadow_cut_swell"),
    (64, "pocket_return_drop_in"),
    (80, "looper_mute_out_begin"),
)

# Scene cuts consumed by visualizer_boreal_night_watch (1-based inclusive bars)
MEADOW_CUTS: tuple[tuple[int, int, str], ...] = (
    (21, 22, "drop_in"),
    (45, 46, "drop_in"),
    (49, 64, "breakdown_hunt"),
    (77, 78, "drop_in"),
)

# Live-looper mute-out schedule: layer -> last audible bar
MUTE_OUT_BARS: dict[str, int] = {
    "drums_lofi": 84,
    "mid_bass": 86,
    "wistful_lead": 88,
    "sub_bass": 90,
    "rhodes_chords": 92,
    "forest_night_air": 92,
}


def section_for_bar(bar_number: int) -> SectionSpec:
    """Return the SectionSpec containing 1-based bar_number."""
    for sec in SECTIONS:
        if sec.start_bar <= bar_number <= sec.end_bar:
            return sec
    return SECTIONS[-1]


def _place_block(
    dest: np.ndarray, clip: np.ndarray, blk: TrackBlock, clip_bars: int = CYCLE_BARS
) -> None:
    """Tile a stereo clip across the block, aligned to the global bar grid, with fades."""
    s0 = bar_to_sample(blk.start_bar - 1)
    s1 = bar_to_sample(blk.end_bar)
    seg_len = max(0, s1 - s0)
    if seg_len == 0 or clip.shape[0] == 0:
        return
    clip_len = clip_bars * SAMPLES_PER_BAR
    idx = (np.arange(seg_len, dtype=np.int64) + s0) % clip_len
    tiled = clip[idx].copy()

    if blk.lp_sweep is not None:
        tiled = lowpass_sweep(tiled, blk.lp_sweep[0], blk.lp_sweep[1], order=3,
                              sample_rate=SAMPLE_RATE)
    if abs(blk.gain_start - blk.gain_end) > 1e-4:
        tiled *= np.linspace(blk.gain_start, blk.gain_end, seg_len, dtype=np.float32)[:, None]
    else:
        tiled *= np.float32(blk.gain_start)

    fade_n = min(seg_len // 8, int(0.02 * SAMPLE_RATE))
    if fade_n > 2:
        ramp = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, fade_n, dtype=np.float32)))
        tiled[:fade_n] *= ramp[:, None]
        tiled[-fade_n:] *= ramp[::-1, None]
    dest[s0:s1] += tiled


def build_arrangement_map() -> dict:  # pylint: disable=too-many-locals
    """Build the full 92-bar timestamp, section and FX telemetry map."""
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
            "scene": sec.scene,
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
                (c for c in ARRANGEMENT_GRID[t_name] if c.start_bar <= bar_num <= c.end_bar), None
            )
            if blk is None:
                track_states[t_name] = {
                    "active": False, "clip": None, "gain": 0.0,
                    "gain_start": 0.0, "gain_end": 0.0, "lp_cutoff_hz": None,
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
                "scene": "meadow"
                if any(a <= bar_num <= b for a, b, _ in MEADOW_CUTS)
                else "forest",
                "start_sample": s0,
                "end_sample": s1,
                "start_sec": round(s0 / float(SAMPLE_RATE), 4),
                "end_sec": round(s1 / float(SAMPLE_RATE), 4),
                "start_time": format_timestamp(s0 / float(SAMPLE_RATE)),
                "tracks": track_states,
            }
        )

    return {
        "track_name": TRACK_ID,
        "title": TRACK_TITLE,
        "audio_file": MASTER_OGG_PATH.name,
        "unit_label": "BAR",
        "bpm_display": f"{BPM} BPM (Late-Night Lo-Fi)",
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
        "fx": FX_TELEMETRY,
        "cutouts": [],
        "turnarounds": [{"bar": b, "kind": k} for b, k in TURNAROUND_BARS],
        "meadow_cuts": [
            {"start_bar": a, "end_bar": b, "kind": kind} for a, b, kind in MEADOW_CUTS
        ],
        "mute_out_bars": dict(MUTE_OUT_BARS),
        "bars": bars_meta,
    }


def print_summary_table(arrangement_map: dict) -> None:
    """Print the 6-section arrangement summary table."""
    print()
    print("=" * 100)
    print(
        f"  BOREAL NIGHT WATCH — {BPM} BPM | {ROOT_NOTE} Dorian / Minor | "
        f"{TOTAL_BARS} Bars | {arrangement_map['duration_seconds']:.2f}s "
        f"({arrangement_map['duration_formatted']})"
    )
    print("=" * 100)
    print(f"  {'SECTION':<30} {'BARS':<9} {'TIME SPAN':<17} KNOB FOCUS")
    print("-" * 100)
    for sec in arrangement_map["sections"]:
        span = f"{sec['start_bar']:>3d}-{sec['end_bar']:<3d}"
        tspan = f"{sec['start_time']} - {sec['end_time']}"
        print(f"  {sec['name']:<30} {span:<9} {tspan:<17} {sec['knob_focus']}")
    print("=" * 100)
    print()


def _build_clip_library() -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Synthesize all looping clips; returns ``(clips, sidechain_triggers)``."""
    d_intro, sc_intro = drums_lofi_loop(4, mode="intro", seed=8211)
    d_pocket, sc_pocket = drums_lofi_loop(4, mode="pocket", seed=8212)
    d_break, sc_break = drums_lofi_loop(4, mode="breakdown", seed=8213)
    d_groove, sc_groove = drums_lofi_loop(4, mode="groove", seed=8214)
    d_outro, sc_outro = drums_lofi_loop(4, mode="outro", seed=8215)
    clips: dict[str, np.ndarray] = {
        "drums_lofi:intro": d_intro,
        "drums_lofi:pocket": d_pocket,
        "drums_lofi:breakdown": d_break,
        "drums_lofi:groove": d_groove,
        "drums_lofi:outro": d_outro,
        "sub_bass:main": sub_bass_loop(8, mode="main"),
        "sub_bass:sparse": sub_bass_loop(8, mode="sparse"),
        "mid_bass:main": mid_bass_loop(8, mode="main"),
        "mid_bass:groove": mid_bass_loop(8, mode="groove"),
        "rhodes_chords:main": rhodes_chords_loop(8, mode="main"),
        "rhodes_chords:soft": rhodes_chords_loop(8, mode="soft"),
        "wistful_lead:theme": wistful_lead_loop(8, variant="theme"),
        "wistful_lead:bells_only": wistful_lead_loop(8, variant="bells_only"),
        "wistful_lead:counter": wistful_lead_loop(8, variant="counter"),
        "forest_night_air:dusk": forest_night_air_loop(8, mode="dusk"),
        "forest_night_air:canopy": forest_night_air_loop(8, mode="canopy"),
        "forest_night_air:hollow": forest_night_air_loop(8, mode="hollow"),
        "forest_night_air:dawn": forest_night_air_loop(8, mode="dawn"),
    }
    sc = {
        "intro": sc_intro, "pocket": sc_pocket, "breakdown": sc_break,
        "groove": sc_groove, "outro": sc_outro,
    }
    return clips, sc


def render_track(  # pylint: disable=too-many-locals,too-many-statements
    output_dir: Path = OUTPUT_DIR,
    export_stems: bool = False,
    quiet: bool = False,
) -> dict:
    """Render the full 92-bar Boreal Night Watch lo-fi track to OGG."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    say = (lambda *_a, **_k: None) if quiet else print
    say(
        f"Rendering {TRACK_TITLE} ({TOTAL_BARS} bars / "
        f"{TOTAL_DURATION_SECONDS:.2f}s @ {BPM} BPM)..."
    )

    say("  [1/6] Synthesizing lo-fi drums, bass, Rhodes, lead/bell, forest air clips...")
    clips, sc_clips = _build_clip_library()

    say("  [2/6] Assembling timeline blocks aligned to the global bar grid...")
    tracks = {name: make_stereo_buffer(TOTAL_SAMPLES) for name in TRACK_NAMES}
    sc_trigger = make_stereo_buffer(TOTAL_SAMPLES)
    for t_name in TRACK_NAMES:
        for blk in ARRANGEMENT_GRID[t_name]:
            clip_bars = 4 if t_name == "drums_lofi" else CYCLE_BARS
            _place_block(tracks[t_name], clips[f"{t_name}:{blk.clip}"], blk, clip_bars)
            if t_name == "drums_lofi":
                _place_block(sc_trigger, sc_clips[blk.clip], blk, clip_bars)

    say("  [3/6] LockState air morph & Meadow Watch reverb swell...")
    s_i0, s_i1 = bar_to_sample(0), bar_to_sample(12)
    st_dusk = LockState("dusk_perch", {"forest_night_air": 0.9}, lpf_hz=2200.0, reverb_wet=0.22)
    st_open = LockState("quiet_canopy", {"forest_night_air": 1.0}, lpf_hz=9000.0, reverb_wet=0.12)
    tracks["forest_night_air"][s_i0:s_i1] = apply_state_morph(
        tracks, st_dusk, st_open, s_i0, s_i1, curve="cosine", bus_tracks=("forest_night_air",)
    )
    s_b0, s_b1 = bar_to_sample(48), bar_to_sample(64)
    st_hush = LockState("meadow_hush", {"forest_night_air": 1.0}, lpf_hz=5200.0, reverb_wet=0.18)
    st_hunt = LockState("meadow_hunt", {"forest_night_air": 1.0}, lpf_hz=3000.0, reverb_wet=0.34)
    tracks["forest_night_air"][s_b0:s_b1] = apply_state_morph(
        tracks, st_hush, st_hunt, s_b0, s_b1, curve="cosine", bus_tracks=("forest_night_air",)
    )
    wet = np.linspace(0.20, 0.50, s_b1 - s_b0, dtype=np.float32)
    for name, fb, damp, scale in (
        ("wistful_lead", 0.78, 0.46, 1.0),
        ("rhodes_chords", 0.74, 0.50, 0.7),
        ("forest_night_air", 0.80, 0.44, 0.6),
    ):
        tracks[name][s_b0:s_b1] = stereo_reverb_swell(
            tracks[name][s_b0:s_b1], wet_curve=wet * np.float32(scale), feedback=fb, damp=damp
        )

    say("  [4/6] Kick sidechain ducking, mono sub, bass bus & stem balance...")
    tracks["sub_bass"] *= compute_sidechain_envelope(
        sc_trigger, duck_depth=0.38, release_ms=135.0
    )[:, None]
    tracks["mid_bass"] *= compute_sidechain_envelope(
        sc_trigger, duck_depth=0.30, release_ms=120.0
    )[:, None]
    tracks["forest_night_air"] *= compute_sidechain_envelope(
        sc_trigger, duck_depth=0.18, release_ms=140.0
    )[:, None]
    bass_bus = bass_bus_loop(tracks["sub_bass"], tracks["mid_bass"])

    say("  [5/6] Mixing & mastering to -1.4 dBFS (gentle, no aggressive limiting)...")
    master_raw = make_stereo_buffer(TOTAL_SAMPLES)
    for t_name in TRACK_NAMES:
        if t_name in ("sub_bass", "mid_bass"):
            continue
        master_raw += tracks[t_name] * np.float32(TRACK_MIX_GAINS[t_name])
    master_raw += bass_bus * np.float32(BASS_BUS_GAIN)

    master = soft_clip(master_raw * np.float32(0.62), drive=1.06)
    master = stereo_width_sculpt(master, sub_mono_hz=115.0, mid_width=1.06, high_width=1.10)
    end_fade = min(TOTAL_SAMPLES // 12, int(3.0 * SAMPLE_RATE))
    if end_fade > 2:
        master[-end_fade:] *= (
            0.5 * (1.0 + np.cos(np.linspace(0.0, np.pi, end_fade, dtype=np.float32)))
        )[:, None]
    peak = float(np.max(np.abs(master)))
    target_peak = 10.0 ** (MASTER_PEAK_DBFS / 20.0)
    norm_scale = target_peak / peak if peak > 1e-9 else 1.0
    master_audio = (master * np.float32(norm_scale)).astype(np.float32)

    say("  [6/6] Writing master.ogg, stems & arrangement_map.json...")
    master_path = output_dir / MASTER_OGG_PATH.name
    map_path = output_dir / ARRANGEMENT_MAP_PATH.name
    write_ogg(master_path, master_audio, sample_rate=SAMPLE_RATE)
    say(f"Wrote master OGG: {master_path}")

    if export_stems:
        stem_scale = np.float32(0.62 * norm_scale)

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
            output_dir / "stem_bass.ogg", bass_bus * np.float32(BASS_BUS_GAIN) * stem_scale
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
        description="Render the 92-bar 82 BPM Boreal Night Watch track."
    )
    parser.add_argument("--stems", action="store_true", help="Also export stems + stem_bass.ogg.")
    return parser.parse_args()


def main() -> None:
    """CLI entrypoint when running tracks/boreal_night_watch/song.py directly."""
    args = _parse_args()
    render_track(output_dir=OUTPUT_DIR, export_stems=args.stems, quiet=False)


if __name__ == "__main__":
    main()
