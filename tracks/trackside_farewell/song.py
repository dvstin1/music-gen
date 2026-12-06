# SPDX-License-Identifier: CC-BY-SA-4.0
# Copyright 2026 Dustin Massop
"""Trackside Farewell: 81-bar (180.00s) 108 BPM retirement tribute renderer."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Optional

import numpy as np

from audio_io import write_ogg
from groovebox import LockState, morph_states
from synth import (
    bus_soft_clip,
    compute_sidechain_envelope,
    lowpass_filter,
    lowpass_sweep,
    make_stereo_buffer,
    multiband_split,
    soft_clip,
    stereo_width_sculpt,
)
from tracks.trackside_farewell.config import (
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
from tracks.trackside_farewell.patterns import (
    render_bass_tracks,
    render_brass_strings_track,
    render_drums_track,
    render_nylon_guitar_track,
    render_rhodes_track,
    render_srv_lead_guitar_track,
)


@dataclass(frozen=True)
class SectionSpec:
    """Named structural section spanning 1-based inclusive bars [start_bar, end_bar]."""

    name: str
    start_bar: int
    end_bar: int
    scene_morph: str
    knob_focus: str
    drive_range: tuple[float, float]
    description: str


@dataclass(frozen=True)
class TrackBlock:
    """Declarative clip placement and gain automation for player.py DAW roll."""

    start_bar: int
    end_bar: int
    clip: str
    gain_start: float = 1.0
    gain_end: float = 1.0
    lp_sweep: Optional[tuple[float, float]] = None


# Exact 81-bar (180.00s / 03:00 at 108 BPM) 6-section retirement storyboard arc
SECTIONS: tuple[SectionSpec, ...] = (
    SectionSpec(
        "Intro: Morning at the Shop",
        1,
        11,
        "Sunrise Warmth -> Open Bay",
        "Bob James Rhodes + Chorus/Tape Wobble & Brushed Hats",
        (1.06, 1.12),
        "Golden sunrise over the family tire shop: Fender Rhodes chords & brushed morning hats",
    ),
    SectionSpec(
        "Section A1: The Shop & Van",
        12,
        25,
        "70s Jazz-Fusion Pocket",
        "Swing 0.55 Pocket + Slap/Glide Bass & Warm Brass Stabs",
        (1.16, 1.22),
        "Bob James 1970s fusion groove: syncopated bassline, rim pocket & loading the cargo van",
    ),
    SectionSpec(
        "Bridge: Highway to the Circuit",
        26,
        38,
        "Shop -> Circuit Swell",
        "LockState Analog Strings Swell + Rising Note-Repeat Toms",
        (1.20, 1.32),
        "Transit from shop to paddock: swelling Rhodes/strings & accelerating tom builds",
    ),
    SectionSpec(
        "Section B: Trackside Adrenaline",
        39,
        59,
        "Texas Blues-Rock Overdrive",
        "SRV Lead Solo (5.8 Hz Vibrato, Bends, Tube Amp) + Shuffle Rock",
        (1.30, 1.38),
        "Superbikes carving the circuit: D Blues SRV overdriven lead solo & driving shuffle kit",
    ),
    SectionSpec(
        "Section A2: Golden-Hour Paddock",
        60,
        72,
        "Golden-Hour Celebration",
        "Triumphant Rhodes Voicings + Warm Brass/Strings & Fusion Bass",
        (1.18, 1.24),
        "Late-afternoon paddock wrap-up: riders celebrate, warm fusion pocket & joyful stabs",
    ),
    SectionSpec(
        "Section C: Retirement Outro",
        73,
        81,
        "Band Fade -> Solo Nylon",
        "LockState Fade (Bars 73-74) -> Solo Classical Nylon Fmaj9",
        (1.12, 1.03),
        "Quiet dusk at the shop: electric band fades into intimate classical nylon guitar Fmaj9",
    ),
)

# Declarative LockState snapshots governing bridge build & Section C electric-to-nylon transition
LOCK_STATES: dict[str, LockState] = {
    "bridge_start": LockState(
        name="Bridge Start",
        track_gains={
            "drums_groove": 0.94,
            "sub_bass": 0.96,
            "mid_bass": 0.94,
            "rhodes_keys": 0.96,
            "brass_strings": 0.72,
            "srv_lead_guitar": 0.0,
            "nylon_guitar": 0.0,
        },
        lpf_hz=12500.0,
        hpf_hz=25.0,
        reverb_wet=0.14,
        drive=1.16,
    ),
    "bridge_climax": LockState(
        name="Bridge Climax",
        track_gains={
            "drums_groove": 1.08,
            "sub_bass": 1.04,
            "mid_bass": 1.06,
            "rhodes_keys": 1.06,
            "brass_strings": 1.12,
            "srv_lead_guitar": 1.00,
            "nylon_guitar": 0.0,
        },
        lpf_hz=17500.0,
        hpf_hz=25.0,
        reverb_wet=0.18,
        drive=1.28,
    ),
    "outro_band": LockState(
        name="Outro Band Entry",
        track_gains={
            "drums_groove": 0.85,
            "sub_bass": 0.82,
            "mid_bass": 0.80,
            "rhodes_keys": 0.88,
            "brass_strings": 0.55,
            "srv_lead_guitar": 0.0,
            "nylon_guitar": 0.78,
        },
        lpf_hz=11800.0,
        hpf_hz=25.0,
        reverb_wet=0.20,
        drive=1.10,
    ),
    "outro_solo_nylon": LockState(
        name="Solo Nylon Intimate",
        track_gains={
            "drums_groove": 0.0,
            "sub_bass": 0.0,
            "mid_bass": 0.0,
            "rhodes_keys": 0.0,
            "brass_strings": 0.0,
            "srv_lead_guitar": 0.0,
            "nylon_guitar": 1.05,
        },
        lpf_hz=16500.0,
        hpf_hz=25.0,
        reverb_wet=0.28,
        drive=1.02,
    ),
}

TRACK_ARRANGEMENT: dict[str, tuple[TrackBlock, ...]] = {
    "drums_groove": (
        TrackBlock(1, 11, "brushed_sunrise_hats", 0.35, 0.90),
        TrackBlock(12, 25, "fusion_pocket_kit", 0.96, 1.00),
        TrackBlock(26, 38, "highway_tom_build", 0.94, 1.08),
        TrackBlock(39, 59, "texas_shuffle_rock", 1.04, 1.06),
        TrackBlock(60, 72, "golden_hour_pocket", 1.00, 1.02),
        TrackBlock(73, 74, "outro_band_fade", 0.72, 0.00),
    ),
    "sub_bass": (
        TrackBlock(8, 11, "sunrise_sub_swell", 0.45, 0.85),
        TrackBlock(12, 25, "fusion_mono_sub", 0.98, 1.00),
        TrackBlock(26, 38, "bridge_drive_sub", 0.96, 1.04),
        TrackBlock(39, 59, "blues_shuffle_sub", 1.02, 1.04),
        TrackBlock(60, 72, "paddock_mono_sub", 1.00, 1.00),
        TrackBlock(73, 74, "outro_sub_fade", 0.75, 0.00),
    ),
    "mid_bass": (
        TrackBlock(8, 11, "warm_finger_swell", 0.40, 0.78),
        TrackBlock(12, 25, "slap_finger_fusion", 0.96, 1.02),
        TrackBlock(26, 38, "highway_octave_push", 0.96, 1.06),
        TrackBlock(39, 59, "walking_blues_bass", 1.02, 1.06),
        TrackBlock(60, 72, "joyful_fusion_bass", 1.02, 1.04),
        TrackBlock(73, 74, "outro_bass_fade", 0.72, 0.00),
    ),
    "rhodes_keys": (
        TrackBlock(1, 11, "sunrise_rhodes_chords", 0.86, 1.00, lp_sweep=(6200.0, 15800.0)),
        TrackBlock(12, 25, "bob_james_comping", 0.96, 1.00),
        TrackBlock(26, 38, "highway_rhodes_swell", 0.96, 1.06),
        TrackBlock(39, 59, "gritty_blues_comp", 0.76, 0.80),
        TrackBlock(60, 72, "golden_rhodes_bells", 1.02, 1.06),
        TrackBlock(73, 74, "outro_rhodes_fade", 0.80, 0.00),
    ),
    "brass_strings": (
        TrackBlock(12, 25, "warm_fusion_stabs", 0.88, 0.94),
        TrackBlock(26, 38, "analog_strings_swell", 0.72, 1.12),
        TrackBlock(60, 72, "triumphant_brass_strings", 0.96, 1.06),
    ),
    "srv_lead_guitar": (
        TrackBlock(38, 38, "blues_pickup_rake", 0.85, 1.00),
        TrackBlock(39, 59, "srv_texas_blues_solo", 1.02, 1.08),
    ),
    "nylon_guitar": (
        TrackBlock(73, 74, "nylon_fade_in", 0.78, 1.04),
        TrackBlock(75, 81, "solo_classical_fmaj9", 1.05, 0.96),
    ),
}


def build_arrangement_map() -> dict:
    """Build arrangement_map.json payload with full player.py telemetry."""
    sections_json = []
    for sec in SECTIONS:
        t0 = bar_to_seconds(sec.start_bar - 1)
        t1 = bar_to_seconds(sec.end_bar)
        sections_json.append(
            {
                "name": sec.name,
                "start_bar": sec.start_bar,
                "end_bar": sec.end_bar,
                "start_sec": round(t0, 3),
                "end_sec": round(t1, 3),
                "start_time": format_timestamp(t0),
                "end_time": format_timestamp(t1),
                "scene_morph": sec.scene_morph,
                "knob_focus": sec.knob_focus,
                "drive_range": [sec.drive_range[0], sec.drive_range[1]],
                "description": sec.description,
            }
        )

    tracks_json = {}
    for t_name in TRACK_NAMES:
        blocks = TRACK_ARRANGEMENT.get(t_name, ())
        tracks_json[t_name] = [
            {
                "start_bar": blk.start_bar,
                "end_bar": blk.end_bar,
                "clip": blk.clip,
                "gain_start": blk.gain_start,
                "gain_end": blk.gain_end,
                "lp_sweep": list(blk.lp_sweep) if blk.lp_sweep is not None else None,
            }
            for blk in blocks
        ]

    knob_automations = [
        {
            "start_bar": 1,
            "end_bar": 11,
            "kind": "lpf_open",
            "label": "Sunrise Rhodes LPF 6.2k -> 15.8k Hz",
            "target": "rhodes_keys",
        },
        {
            "start_bar": 26,
            "end_bar": 38,
            "kind": "scene_morph",
            "label": "LockState: Shop -> Circuit Strings & Drive Swell",
            "target": "brass_strings",
        },
        {
            "start_bar": 39,
            "end_bar": 59,
            "kind": "drive",
            "label": "SRV Texas Tube Overdrive & Dotted Echo",
            "target": "srv_lead_guitar",
        },
        {
            "start_bar": 73,
            "end_bar": 74,
            "kind": "scene_morph",
            "label": "LockState: Electric Band Fade -> Solo Nylon",
            "target": "nylon_guitar",
        },
    ]

    turnarounds = [
        {"bar": 11, "label": "Rim Pickup -> Fusion Pocket"},
        {"bar": 25, "label": "Shop Van Load -> Highway Bridge"},
        {"bar": 38, "label": "Note-Repeat Tom Build + SRV Pickup"},
        {"bar": 59, "label": "Blues Resolve -> Golden-Hour Paddock"},
        {"bar": 74, "label": "Band Fade -> Intimate Solo Nylon"},
    ]

    cutouts = [
        {"start_bar": 1, "end_bar": 7, "label": "Sunrise Rhodes & Brushes (No Bass)"},
        {"start_bar": 75, "end_bar": 81, "label": "Pure Solo Classical Nylon Outro"},
    ]

    return {
        "track": TRACK_ID,
        "title": TRACK_TITLE,
        "bpm": BPM,
        "beats_per_bar": BEATS_PER_BAR,
        "total_bars": TOTAL_BARS,
        "duration_seconds": round(TOTAL_DURATION_SECONDS, 4),
        "sample_rate": SAMPLE_RATE,
        "samples_per_beat": SAMPLES_PER_BEAT,
        "samples_per_bar": SAMPLES_PER_BAR,
        "total_samples": TOTAL_SAMPLES,
        "key": f"{ROOT_NOTE} {SCALE} / D dorian -> D blues",
        "audio_file": "master.ogg",
        "track_order": list(TRACK_NAMES),
        "sections": sections_json,
        "tracks": tracks_json,
        "knob_automations": knob_automations,
        "turnarounds": turnarounds,
        "cutouts": cutouts,
    }


def _build_master_drive_curve() -> np.ndarray:
    """Build smooth per-sample bus_soft_clip drive curve matching each section's character."""
    drive = np.full(TOTAL_SAMPLES, 1.18, dtype=np.float32)
    for sec in SECTIONS:
        s0 = bar_to_sample(sec.start_bar - 1)
        s1 = min(TOTAL_SAMPLES, bar_to_sample(sec.end_bar))
        if s1 > s0:
            drive[s0:s1] = np.linspace(sec.drive_range[0], sec.drive_range[1], s1 - s0, dtype=np.float32)
    return drive


def _safe_stem_ceiling(buf: np.ndarray, ceiling: float = 0.94) -> np.ndarray:
    """Prevent clipping on exported stems without altering clean dynamics."""
    peak = float(np.max(np.abs(buf)))
    if peak > 0.98:
        buf = soft_clip(buf * np.float32(ceiling / peak), drive=1.10) * np.float32(0.96)
    return buf.astype(np.float32)


def render_track(
    output_dir: Optional[Path] = None,
    export_stems: bool = False,
    quiet: bool = False,
) -> dict:
    """Synthesize, mix, master to -1.0 dBFS Ogg Vorbis, and write arrangement_map.json."""
    # pylint: disable=too-many-locals,too-many-statements
    out_dir = Path(output_dir) if output_dir is not None else OUTPUT_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    master_path = out_dir / MASTER_OGG_PATH.name
    map_path = out_dir / ARRANGEMENT_MAP_PATH.name

    if not quiet:
        print(
            f"Rendering '{TRACK_ID}' ({BPM:.0f} BPM, {TOTAL_BARS} bars / "
            f"{format_timestamp(TOTAL_DURATION_SECONDS)})..."
        )

    # 1) Render all 7 instrument stems deterministically
    drums_groove, kick_trigger = render_drums_track()
    sub_bass, mid_bass = render_bass_tracks()
    rhodes_keys = render_rhodes_track()
    brass_strings = render_brass_strings_track()
    srv_lead_guitar = render_srv_lead_guitar_track()
    nylon_guitar = render_nylon_guitar_track()

    # 2) Intro sunrise Rhodes warm LPF opening sweep (Bars 1-11)
    intro_end = bar_to_sample(11)
    rhodes_keys[:intro_end] = lowpass_sweep(
        rhodes_keys[:intro_end], 6200.0, 15800.0, order=2, sample_rate=SAMPLE_RATE
    )

    stems: dict[str, np.ndarray] = {
        "drums_groove": drums_groove,
        "sub_bass": sub_bass,
        "mid_bass": mid_bass,
        "rhodes_keys": rhodes_keys,
        "brass_strings": brass_strings,
        "srv_lead_guitar": srv_lead_guitar,
        "nylon_guitar": nylon_guitar,
    }

    # 3) Apply LockState scene morph across Bridge (Bars 26-38)
    br_s0 = bar_to_sample(25)
    br_s1 = bar_to_sample(38)
    br_curves = morph_states(
        LOCK_STATES["bridge_start"], LOCK_STATES["bridge_climax"], br_s1 - br_s0, curve="cosine"
    )
    for t_name, gain_curve in br_curves["track_gains"].items():
        if t_name in stems and t_name != "srv_lead_guitar":
            stems[t_name][br_s0:br_s1] *= gain_curve[:, np.newaxis]

    # 4) Apply LockState fade-out across Bars 73-74 (electric band -> intimate solo nylon)
    out_s0 = bar_to_sample(72)
    out_s1 = bar_to_sample(74)
    out_curves = morph_states(
        LOCK_STATES["outro_band"], LOCK_STATES["outro_solo_nylon"], out_s1 - out_s0, curve="cosine"
    )
    for t_name, gain_curve in out_curves["track_gains"].items():
        if t_name in stems:
            stems[t_name][out_s0:out_s1] *= gain_curve[:, np.newaxis]
    # Hard silence electric layers on Bars 75-81 so solo classical nylon breathes completely clean
    solo_s0 = bar_to_sample(74)
    for electric_name in TRACK_NAMES[:-1]:
        stems[electric_name][solo_s0:] = 0.0

    # 5) Kick-triggered sidechain ducking for tight 70s fusion & blues-rock pocket
    sc_bass = compute_sidechain_envelope(
        kick_trigger, duck_depth=0.36, release_ms=92.0, lowpass_hz=180.0, sample_rate=SAMPLE_RATE
    )[:, np.newaxis]
    sc_keys = compute_sidechain_envelope(
        kick_trigger, duck_depth=0.22, release_ms=85.0, lowpass_hz=180.0, sample_rate=SAMPLE_RATE
    )[:, np.newaxis]

    stems["sub_bass"] = (stems["sub_bass"] * sc_bass).astype(np.float32)
    stems["mid_bass"] = (stems["mid_bass"] * sc_bass).astype(np.float32)
    stems["rhodes_keys"] = (stems["rhodes_keys"] * sc_keys).astype(np.float32)
    stems["brass_strings"] = (stems["brass_strings"] * sc_keys).astype(np.float32)

    # 6) Multiband stereo sculpting: strictly mono < 120 Hz, warm mid/high stereo stage
    sub_low, _, _ = multiband_split(
        stems["sub_bass"], low_hz=120.0, high_hz=2800.0, order=3, sample_rate=SAMPLE_RATE
    )
    sub_mono_ch = (0.5 * (sub_low[:, 0] + sub_low[:, 1])).astype(np.float32)
    stems["sub_bass"] = np.column_stack((sub_mono_ch, sub_mono_ch)).astype(np.float32)

    # Balance stems into sub-bus and mid/high-bus -> bus_soft_clip() warm analog bus glue
    sub_bus = stems["sub_bass"] * np.float32(0.84)
    mids_and_highs = make_stereo_buffer(TOTAL_SAMPLES)
    mids_and_highs += stems["drums_groove"] * np.float32(0.82)
    mids_and_highs += stems["mid_bass"] * np.float32(0.68)
    mids_and_highs += stems["rhodes_keys"] * np.float32(0.76)
    mids_and_highs += stems["brass_strings"] * np.float32(0.56)
    mids_and_highs += stems["srv_lead_guitar"] * np.float32(0.78)
    mids_and_highs += stems["nylon_guitar"] * np.float32(0.92)

    # Keep drum kick sub clean & mono below 120 Hz as well
    mids_sculpted = stereo_width_sculpt(
        mids_and_highs,
        sub_mono_hz=120.0,
        mid_width=1.12,
        high_width=1.24,
        high_hz=2800.0,
        sample_rate=SAMPLE_RATE,
    )

    drive_curve = _build_master_drive_curve()
    master = bus_soft_clip(
        sub_bus,
        mids_sculpted,
        sub_gain=1.08,
        mid_gain=0.92,
        drive=drive_curve,
    )

    # Final strict <120 Hz mono safety pass via multiband_split + stereo_width_sculpt
    master = stereo_width_sculpt(
        master,
        sub_mono_hz=120.0,
        mid_width=1.02,
        high_width=1.04,
        high_hz=2800.0,
        sample_rate=SAMPLE_RATE,
    )

    # Gentle anti-aliasing air cap & exact -1.0 dBFS peak normalization
    master = lowpass_filter(master, 19200.0, order=2, sample_rate=SAMPLE_RATE)
    target_peak = float(10.0 ** (-1.0 / 20.0))  # -1.0 dBFS (~0.89125)
    cur_peak = float(np.max(np.abs(master)))
    if cur_peak > 1e-6:
        master = (master * np.float32(target_peak / cur_peak)).astype(np.float32)

    write_ogg(master_path, master, sample_rate=SAMPLE_RATE)

    if export_stems:
        for t_name in TRACK_NAMES:
            stem_out = _safe_stem_ceiling(stems[t_name])
            write_ogg(out_dir / f"stem_{t_name}.ogg", stem_out, sample_rate=SAMPLE_RATE)
        # Export combined stem_bass.ogg (sub_bass + mid_bass) for visualizer & deck compatibility
        combined_bass = _safe_stem_ceiling(
            stems["sub_bass"] * np.float32(0.88) + stems["mid_bass"] * np.float32(0.76)
        )
        write_ogg(out_dir / "stem_bass.ogg", combined_bass, sample_rate=SAMPLE_RATE)

    amap = build_arrangement_map()
    with map_path.open("w", encoding="utf-8") as f:
        json.dump(amap, f, indent=2)

    if not quiet:
        print(f"Wrote master: {master_path} (peak={20.0 * np.log10(max(1e-9, float(np.max(np.abs(master))))):.2f} dBFS)")
        print(f"Wrote map:    {map_path}")
        print("\nSection Arrangement:")
        for sec in SECTIONS:
            t0 = format_timestamp(bar_to_seconds(sec.start_bar - 1))
            t1 = format_timestamp(bar_to_seconds(sec.end_bar))
            print(f"  Bars {sec.start_bar:2d}-{sec.end_bar:2d} ({t0}-{t1})  {sec.name}")

    return amap


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Render Trackside Farewell (108 BPM, 81 bars).")
    parser.add_argument("--stems", action="store_true", help="Also export individual stem_*.ogg files.")
    parser.add_argument("--quiet", action="store_true", help="Suppress console summary.")
    return parser.parse_args(argv)


if __name__ == "__main__":
    _args = _parse_args()
    render_track(export_stems=_args.stems, quiet=_args.quiet)
