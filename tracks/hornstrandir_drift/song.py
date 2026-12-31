# SPDX-License-Identifier: CC-BY-SA-4.0
# Copyright 2026 Dustin Massop
"""Hornstrandir Drift: 120-bar (03:25) 140 BPM Arctic Future Bass renderer."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np

from audio_io import write_ogg
from groovebox import PumpTarget, SidechainPumpMatrix
from synth import (
    bus_soft_clip,
    effect_dotted_delay,
    effect_reverse_swell,
    highpass_filter,
    lowpass_filter,
    make_stereo_buffer,
    mix_into,
    soft_clip,
    stereo_reverb_swell,
    stereo_width_sculpt,
    synth_supersaw_pad,
)
from tracks.hornstrandir_drift.config import (
    ARRANGEMENT_MAP_PATH,
    BEATS_PER_BAR,
    BPM,
    CHORD_PROGRESSION_4BAR,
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
    TRACK_NAME,
    TRACK_NAMES,
    TRACK_TITLE,
    bar_to_sample,
    bar_to_seconds,
    format_timestamp,
    freq_of,
)
from tracks.hornstrandir_drift.patterns import (
    render_ambience_layer,
    render_drums_layer,
    render_lead_layer,
    render_plucks_layer,
    render_sub_bass_layer,
    render_supersaws_layer,
)

MASTER_PEAK_DBFS: float = -1.0
SUB_STEM_TARGET_DBFS: float = -3.7


@dataclass(frozen=True)
class SectionSpec:
    """Named structural section spanning 1-based inclusive bars [start_bar, end_bar]."""

    name: str
    start_bar: int
    end_bar: int
    scene_id: str
    knob_focus: str
    description: str


# 8 Sections spanning exact 120 bars (205.71s / 03:25 at 140 BPM, half-time 70 BPM)
SECTIONS: tuple[SectionSpec, ...] = (
    SectionSpec(
        "Intro — Cliffside Mist",
        1,
        16,
        "intro_cliffside",
        "Vocal Choir + Fast Chime Arp + Bar-5 Melody + Sub Pulse",
        "Airy vocal pads, sparkling chime arps, frost shimmer, sub pulses & bar-5 high melody",
    ),
    SectionSpec(
        "Verse A — Coastal Patrol",
        17,
        32,
        "verse_patrol",
        "Plate-Reverb Pocket + Gliding Sub + Wide FM Plucks",
        "Half-time kick/rim + snow foley pocket, warm gliding sub-bass & detuned FM plucks",
    ),
    SectionSpec(
        "Pre-Drop — Snow Hover",
        33,
        40,
        "predrop_hover",
        "Supersaw Rise + 16th Arp Lift + Bar 39-40 Dropout",
        "Rising supersaws and 16th chime arps, drums dropping on bars 39-40 into reverse swell",
    ),
    SectionSpec(
        "Drop A — Hornstrandir Drift",
        41,
        56,
        "drop_a_pounce",
        "Sidechain Supersaws + Warm Layered Lead + Heavy Sub + Snare Splash",
        "Lush sidechained supersaws, warm dual-saw/flute layered lead, mid counter-pad & heavy sub",
    ),
    SectionSpec(
        "Breakdown — Into the Den",
        57,
        72,
        "breakdown_den",
        "Beat & Pluck Drop-Out + Muffled Chords + Vocal Choir",
        "Intimate muffled chords & slow-attack vocal choir with full drum and pluck rest",
    ),
    SectionSpec(
        "Build — Emerging",
        73,
        80,
        "build_emerging",
        "Filter Lift + 16th Arp + Off-Beat Hats + Reverse Swell",
        "Gradual filter open, sparkling 16th arps, off-beat hat ticks & reverse swell into Drop B",
    ),
    SectionSpec(
        "Drop B — Fjord Pounce",
        81,
        104,
        "drop_b_fjord",
        "Wide Supersaws + Brighter Layered Lead + Spaced Plucks + Foley Toms",
        "Brighter wider drop with warm layered synth lead, spaced plucks, foley toms & 1-beat gaps",
    ),
    SectionSpec(
        "Outro — Sea Horizon",
        105,
        120,
        "outro_horizon",
        "Sustained Vocal Choir + Sparse Early Plucks + 4-Bar Fade",
        "Strips back to airy vocal pads, early fading plucks (105-110) & sustained 4-bar fade-out",
    ),
)

TRACK_MIX_GAINS: dict[str, float] = {
    "drums": 0.96,
    "sub_bass": 1.18,
    "supersaws": 0.76,
    "plucks": 0.74,
    "lead": 0.78,
    "ambience": 0.64,
}

# Active bar intervals (1-based inclusive) per layer for arrangement_map.json telemetry
LAYER_ACTIVE_RANGES: dict[str, tuple[tuple[int, int], ...]] = {
    "drums": ((17, 38), (41, 56), (73, 104)),
    "sub_bass": ((1, 38), (41, 56), (81, 104)),
    "supersaws": ((1, 120),),
    "plucks": ((1, 56), (73, 110)),
    "lead": ((5, 16), (41, 56), (81, 104)),
    "ambience": ((1, 120),),
}


def _layer_is_active(track_name: str, bar_num: int) -> bool:
    return any(b0 <= bar_num <= b1 for b0, b1 in LAYER_ACTIVE_RANGES.get(track_name, ()))


def _section_for_bar(bar_num: int) -> SectionSpec:
    for sec in SECTIONS:
        if sec.start_bar <= bar_num <= sec.end_bar:
            return sec
    return SECTIONS[-1]


def build_arrangement_map() -> dict:
    """Build arrangement_map.json metadata for player.py and visualizer_hornstrandir_drift.py."""
    sections_meta = [
        {
            "name": sec.name,
            "scene_id": sec.scene_id,
            "start_bar": sec.start_bar,
            "end_bar": sec.end_bar,
            "bars": sec.end_bar - sec.start_bar + 1,
            "start_sec": round(bar_to_seconds(sec.start_bar - 1), 4),
            "end_sec": round(bar_to_seconds(sec.end_bar), 4),
            "start_formatted": format_timestamp(bar_to_seconds(sec.start_bar - 1)),
            "end_formatted": format_timestamp(bar_to_seconds(sec.end_bar)),
            "knob_focus": sec.knob_focus,
            "description": sec.description,
        }
        for sec in SECTIONS
    ]

    bars_meta: list[dict] = []
    for bar_num in range(1, TOTAL_BARS + 1):
        b_idx = bar_num - 1
        sec = _section_for_bar(bar_num)
        chord_name = CHORD_PROGRESSION_4BAR[b_idx % 4][0]
        s0 = bar_to_sample(b_idx)
        s1 = bar_to_sample(b_idx + 1)
        trk_state = {}
        for t_name in TRACK_NAMES:
            active = _layer_is_active(t_name, bar_num)
            trk_state[t_name] = {
                "active": active,
                "clip": sec.scene_id if active else None,
                "gain": TRACK_MIX_GAINS[t_name] if active else 0.0,
                "gain_start": TRACK_MIX_GAINS[t_name] if active else 0.0,
                "gain_end": TRACK_MIX_GAINS[t_name] if active else 0.0,
                "lp_cutoff_hz": None,
            }
        bars_meta.append(
            {
                "bar": bar_num,
                "section": sec.name,
                "scene_id": sec.scene_id,
                "chord": chord_name,
                "start_sample": s0,
                "end_sample": s1,
                "start_sec": round(s0 / float(SAMPLE_RATE), 4),
                "end_sec": round(s1 / float(SAMPLE_RATE), 4),
                "tracks": trk_state,
            }
        )

    knob_automations = [
        {
            "name": "Intro Bar-5 High Melody & Arp Bloom",
            "start_bar": 5,
            "end_bar": 16,
            "start_sec": round(bar_to_seconds(4), 4),
            "end_sec": round(bar_to_seconds(16), 4),
            "parameter": "lead_and_arp_lift",
        },
        {
            "name": "Pre-Drop Supersaw Rise & Reverse Swell",
            "start_bar": 33,
            "end_bar": 40,
            "start_sec": round(bar_to_seconds(32), 4),
            "end_sec": round(bar_to_seconds(40), 4),
            "parameter": "supersaws_lpf_and_reverse",
        },
        {
            "name": "Breakdown Felt Piano & Vocal Choir Swell",
            "start_bar": 57,
            "end_bar": 72,
            "start_sec": round(bar_to_seconds(56), 4),
            "end_sec": round(bar_to_seconds(72), 4),
            "parameter": "choir_and_reverb_wet",
        },
        {
            "name": "Build Harmonic Lift & Reverse Swell",
            "start_bar": 73,
            "end_bar": 80,
            "start_sec": round(bar_to_seconds(72), 4),
            "end_sec": round(bar_to_seconds(80), 4),
            "parameter": "supersaws_lpf_and_reverse",
        },
        {
            "name": "Sea Horizon 4-Bar Cosine Fade-Out",
            "start_bar": 117,
            "end_bar": 120,
            "start_sec": round(bar_to_seconds(116), 4),
            "end_sec": round(bar_to_seconds(120), 4),
            "parameter": "master_fade",
        },
    ]

    return {
        "track_name": TRACK_NAME,
        "title": TRACK_TITLE,
        "audio_file": MASTER_OGG_PATH.name,
        "bpm": BPM,
        "bpm_display": f"{BPM} BPM (half-time 70)",
        "beats_per_bar": BEATS_PER_BAR,
        "sample_rate": SAMPLE_RATE,
        "samples_per_beat": SAMPLES_PER_BEAT,
        "samples_per_bar": SAMPLES_PER_BAR,
        "total_bars": TOTAL_BARS,
        "total_samples": TOTAL_SAMPLES,
        "duration_seconds": round(TOTAL_DURATION_SECONDS, 4),
        "duration_formatted": format_timestamp(TOTAL_DURATION_SECONDS),
        "root_note": ROOT_NOTE,
        "scale": SCALE,
        "key": "Eb Major / C Natural Minor",
        "tracks": list(TRACK_NAMES),
        "sections": sections_meta,
        "bars": bars_meta,
        "knob_automations": knob_automations,
    }


def _add_reverse_swells(supersaws: np.ndarray) -> None:
    """Inject smooth reverse chord suction swells on bar 39 and bar 79 leading into Drops."""
    chord_freqs = [freq_of(n) for n in CHORD_PROGRESSION_4BAR[0][1]]
    source_chord = synth_supersaw_pad(
        chord_freqs,
        duration=1.1,
        detune_cents=20.0,
        stereo_spread=0.85,
        start_cutoff_hz=1200.0,
        peak_cutoff_hz=6000.0,
        end_cutoff_hz=2400.0,
        attack_s=0.04,
        release_s=0.25,
        sub_mix=0.0,
        seed=14601,
    )
    swell = effect_reverse_swell(
        source_chord,
        duration_samples=SAMPLES_PER_BAR,
        curve=2.4,
        reverb_tail=True,
        sample_rate=SAMPLE_RATE,
    )
    swell = highpass_filter(swell, 180.0, order=2, sample_rate=SAMPLE_RATE)
    mix_into(supersaws, swell, bar_to_sample(39), gain=0.72)
    mix_into(supersaws, swell, bar_to_sample(79), gain=0.80)


def print_summary_table(amap: dict) -> None:
    """Print concise arrangement summary table to stdout."""
    print(f"\n=== {amap['title']} ({amap['duration_formatted']}) ===")
    print(f"Key: {amap['key']} | BPM: {amap['bpm_display']} | Bars: {amap['total_bars']}")
    print("-" * 78)
    print(f"{'Section':<30} {'Bars':<10} {'Time':<15} {'Knob Focus'}")
    print("-" * 78)
    for sec in amap["sections"]:
        bars_str = f"{sec['start_bar']}-{sec['end_bar']}"
        time_str = f"{sec['start_formatted']}-{sec['end_formatted']}"
        print(f"{sec['name']:<30} {bars_str:<10} {time_str:<15} {sec['knob_focus']}")
    print("-" * 78)


def render_track(  # pylint: disable=too-many-locals,too-many-statements,too-many-branches
    output_dir: Path | None = None,
    export_stems: bool = False,
    quiet: bool = False,
) -> dict:
    """Render Hornstrandir Drift to OGG master, optional stems, and arrangement_map.json."""
    out_dir = Path(output_dir) if output_dir is not None else OUTPUT_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    def say(msg: str) -> None:
        if not quiet:
            print(msg)

    say(
        f"Rendering {TRACK_TITLE} ({TOTAL_BARS} bars / "
        f"{format_timestamp(TOTAL_DURATION_SECONDS)})..."
    )
    say("  [1/5] Synthesizing drums, gliding FM sub, supersaws, FM plucks, vocal chops & choir...")
    drums, kick_trig, snare_trig = render_drums_layer(TOTAL_SAMPLES)
    sub_bass = render_sub_bass_layer(TOTAL_SAMPLES)
    supersaws = render_supersaws_layer(TOTAL_SAMPLES)
    plucks = render_plucks_layer(TOTAL_SAMPLES)
    lead = render_lead_layer(TOTAL_SAMPLES)
    ambience = render_ambience_layer(TOTAL_SAMPLES)

    say("  [2/5] Applying reverse swells, dotted delay & lush stereo reverb tails (dry-first)...")
    _add_reverse_swells(supersaws)

    plucks = stereo_reverb_swell(
        plucks, wet_curve=0.28, feedback=0.74, damp=0.45, sample_rate=SAMPLE_RATE
    )
    # Keep Breakdown (56..72) & late Outro (110..120) cleanly rested of reverb pluck tails
    reverb_fade = int(0.85 * SAMPLE_RATE)
    for rest_start, rest_end in ((56, 72), (110, 120)):
        s0 = bar_to_sample(rest_start)
        s1 = bar_to_sample(rest_end)
        f_end = min(s1, s0 + reverb_fade)
        if f_end > s0:
            plucks[s0:f_end] *= np.linspace(1.0, 0.0, f_end - s0, dtype=np.float32)[:, None]
        if s1 > f_end:
            plucks[f_end:s1] = 0.0

    lead = effect_dotted_delay(
        lead, bpm=float(BPM), mix=0.26, feedback=0.36, cutoff_hz=3600.0, sample_rate=SAMPLE_RATE
    )
    lead = stereo_reverb_swell(
        lead, wet_curve=0.28, feedback=0.78, damp=0.38, sample_rate=SAMPLE_RATE
    )

    supersaws = stereo_reverb_swell(
        supersaws, wet_curve=0.22, feedback=0.78, damp=0.44, sample_rate=SAMPLE_RATE
    )
    supersaws = highpass_filter(supersaws, 125.0, order=3, sample_rate=SAMPLE_RATE)

    say("  [3/5] Applying tight SidechainPumpMatrix ducking on kick/snare transients...")
    tracks: dict[str, np.ndarray] = {
        "drums": drums,
        "sub_bass": sub_bass,
        "supersaws": supersaws,
        "plucks": plucks,
        "lead": lead,
        "ambience": ambience,
    }
    pump_matrix = SidechainPumpMatrix(
        targets=(
            PumpTarget("supersaws", depth=0.60, release_ms=140.0, slope=1.18),
            PumpTarget("sub_bass", depth=0.52, release_ms=105.0, slope=1.22),
            PumpTarget("plucks", depth=0.32, release_ms=105.0, slope=1.05),
            PumpTarget("ambience", depth=0.34, release_ms=145.0, slope=1.05),
        ),
        kick_weight=1.0,
        snare_weight=0.25,
        sample_rate=SAMPLE_RATE,
    )
    pumped, _ = pump_matrix.process_stems(tracks, kick_trig, snare_trig)
    for k in ("supersaws", "sub_bass", "plucks", "ambience"):
        tracks[k] = pumped[k]

    # Calibrate sub_bass strictly mono < 100 Hz with genuine physical weight (~ -3.7 dBFS stem)
    sub_mono = lowpass_filter(
        tracks["sub_bass"].mean(axis=1), 100.0, order=4, sample_rate=SAMPLE_RATE
    )
    sub_peak = float(np.max(np.abs(sub_mono)))
    sub_target = 10.0 ** (SUB_STEM_TARGET_DBFS / 20.0)
    if sub_peak > 1e-6:
        sub_mono = (sub_mono * np.float32(sub_target / sub_peak)).astype(np.float32)
    tracks["sub_bass"] = np.column_stack((sub_mono, sub_mono)).astype(np.float32)

    say("  [4/5] Sculpting stereo width, bus glue, 4-bar outro fade & -1.0 dBFS mastering...")
    mids_and_highs = make_stereo_buffer(TOTAL_SAMPLES)
    for t_name in TRACK_NAMES:
        if t_name == "sub_bass":
            continue
        mids_and_highs += tracks[t_name] * np.float32(TRACK_MIX_GAINS[t_name])

    mids_and_highs = stereo_width_sculpt(
        mids_and_highs,
        sub_mono_hz=120.0,
        mid_width=1.14,
        high_width=1.28,
        sample_rate=SAMPLE_RATE,
    )
    glued = bus_soft_clip(
        tracks["sub_bass"], mids_and_highs, sub_gain=1.28, mid_gain=0.84, drive=1.24
    )
    master = soft_clip(glued * np.float32(0.80), drive=1.12)
    master = stereo_width_sculpt(
        master, sub_mono_hz=115.0, mid_width=1.04, high_width=1.10, sample_rate=SAMPLE_RATE
    )

    # Gentle 4-bar shouldered cosine fade-out on bars 117..120 (0-based 116..120)
    fade_samples = 4 * SAMPLES_PER_BAR
    fade_curve = (
        0.5 * (1.0 + np.cos(np.linspace(0.0, np.pi, fade_samples, dtype=np.float32)))
    ) ** 1.25
    master[-fade_samples:] *= fade_curve[:, None]
    for t_name in TRACK_NAMES:
        tracks[t_name][-fade_samples:] *= fade_curve[:, None]

    peak = float(np.max(np.abs(master)))
    target_peak = 10.0 ** (MASTER_PEAK_DBFS / 20.0)
    norm_scale = target_peak / peak if peak > 1e-9 else 1.0
    master_audio = (master * np.float32(norm_scale)).astype(np.float32)

    say("  [5/5] Writing master.ogg, optional stems & arrangement_map.json...")
    master_path = out_dir / MASTER_OGG_PATH.name
    map_path = out_dir / ARRANGEMENT_MAP_PATH.name
    write_ogg(master_path, master_audio, sample_rate=SAMPLE_RATE)
    say(f"Wrote master OGG: {master_path}")

    if export_stems:
        stem_scale = np.float32(0.78 * norm_scale)
        for t_name in TRACK_NAMES:
            if t_name == "sub_bass":
                # Preserve calibrated -3.7 dBFS sub-bass stem weight
                stem_buf = tracks["sub_bass"]
            else:
                stem_buf = tracks[t_name] * np.float32(TRACK_MIX_GAINS[t_name]) * stem_scale
                if float(np.max(np.abs(stem_buf))) > 0.98:
                    stem_buf = soft_clip(stem_buf, drive=1.10) * np.float32(0.95)
            stem_path = out_dir / f"stem_{t_name}.ogg"
            write_ogg(stem_path, stem_buf, sample_rate=SAMPLE_RATE)
            say(f"Wrote stem OGG:   {stem_path}")

    arrangement_map = build_arrangement_map()
    with map_path.open("w", encoding="utf-8") as fh:
        json.dump(arrangement_map, fh, indent=2)
    if not quiet:
        print(f"Wrote timeline:   {map_path}")
        print_summary_table(arrangement_map)

    return arrangement_map


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Render the 120-bar 140 BPM Hornstrandir Drift Arctic Future Bass track."
    )
    parser.add_argument(
        "--stems",
        action="store_true",
        help="Also export individual stem_*.ogg files.",
    )
    return parser.parse_args()


def main() -> None:
    """CLI entrypoint when running tracks/hornstrandir_drift/song.py directly."""
    args = _parse_args()
    render_track(output_dir=OUTPUT_DIR, export_stems=args.stems, quiet=False)


if __name__ == "__main__":
    main()
