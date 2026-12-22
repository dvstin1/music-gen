# SPDX-License-Identifier: CC-BY-SA-4.0
# Copyright 2026 Dustin Massop
"""Meridian Odyssey — 9:00 (540.00s) 8-act multi-tempo arrangement renderer & map exporter."""
# pylint: disable=line-too-long,too-many-statements

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from audio_io import write_ogg
from synth import compute_sidechain_envelope, make_stereo_buffer, soft_clip
from tracks.meridian_odyssey.config import (
    ACTS,
    ARRANGEMENT_MAP_PATH,
    BAR_TIMINGS,
    BPM,
    HARMONY_TRACK,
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
    format_timestamp,
)
from tracks.meridian_odyssey.patterns import (
    apply_master_bus,
    combine_bass_bus,
    render_act1_mist_piano,
    render_act2_desert_pulse,
    render_act3_kinetic_house,
    render_act4_glass_cathedral,
    render_act5_abyssal_phonk,
    render_act6_liquid_dnb,
    render_act7_golden_climax,
    render_act8_earth_return,
)

# Balanced mix gains across all 7 stems
TRACK_MIX_GAINS: dict[str, float] = {
    "drums_hybrid": 1.04,
    "sub_bass": 1.00,
    "mid_bass": 0.94,
    "keys_plucks": 0.90,
    "strings_cello": 0.86,
    "lead_hooks": 0.88,
    "choir_pads": 0.78,
}

# Per-act loudness contour reinforcing dynamic energy arc across all 8 acts
ACT_ENERGY_GAIN: tuple[float, ...] = (
    0.90,  # Act I: Medium-High opening groove
    0.86,  # Act II: Medium-Chill
    1.04,  # Act III: Hard
    0.66,  # Act IV: Very Soft
    1.10,  # Act V: Very Hard
    0.94,  # Act VI: Fast & Smooth
    1.06,  # Act VII: Loud & Triumphant
    0.90,  # Act VIII: Medium-Energy Finale -> clean resolution hit
)

# Per-act bass-bus soft-clip drive levels
ACT_BASS_DRIVE: tuple[float, ...] = (
    1.34,  # Act I
    1.30,  # Act II
    1.48,  # Act III
    1.10,  # Act IV
    1.62,  # Act V
    1.38,  # Act VI
    1.52,  # Act VII
    1.34,  # Act VIII
)

# Active stem declarations per act for arrangement_map.json telemetry
ACT_ACTIVE_TRACKS: tuple[tuple[str, ...], ...] = (
    ("drums_hybrid", "sub_bass", "mid_bass", "keys_plucks", "strings_cello", "lead_hooks", "choir_pads"),
    ("drums_hybrid", "sub_bass", "mid_bass", "keys_plucks", "strings_cello", "lead_hooks", "choir_pads"),
    ("drums_hybrid", "sub_bass", "mid_bass", "keys_plucks", "strings_cello", "lead_hooks", "choir_pads"),
    ("drums_hybrid", "keys_plucks", "strings_cello", "choir_pads"),
    ("drums_hybrid", "sub_bass", "mid_bass", "keys_plucks", "lead_hooks", "choir_pads"),
    ("drums_hybrid", "sub_bass", "keys_plucks", "lead_hooks", "choir_pads"),
    ("drums_hybrid", "sub_bass", "mid_bass", "strings_cello", "lead_hooks", "choir_pads"),
    ("drums_hybrid", "sub_bass", "mid_bass", "keys_plucks", "strings_cello", "lead_hooks", "choir_pads"),
)

PORTAL_TRANSITIONS: tuple[dict[str, object], ...] = (
    {
        "index": 1,
        "from_biome": "misty_forest",
        "to_biome": "red_canyon",
        "portal_object": "hollow_cedar_bark_fissure",
        "exit_feature": "sandstone_slot_canyon_arch",
        "center_sec": round(ACTS[0].end_sec, 4),
    },
    {
        "index": 2,
        "from_biome": "red_canyon",
        "to_biome": "glacial_peak",
        "portal_object": "quartz_obsidian_boulder_facet",
        "exit_feature": "ice_cave_opening",
        "center_sec": round(ACTS[1].end_sec, 4),
    },
    {
        "index": 3,
        "from_biome": "glacial_peak",
        "to_biome": "kelp_ocean",
        "portal_object": "meltwater_crack",
        "exit_feature": "turquoise_sunbeams_kelp",
        "center_sec": round(ACTS[2].end_sec, 4),
    },
    {
        "index": 4,
        "from_biome": "kelp_ocean",
        "to_biome": "volcanic_coast",
        "portal_object": "rising_air_bubble_vent",
        "exit_feature": "fumarole_steam_basalt_stacks",
        "center_sec": round(ACTS[3].end_sec, 4),
    },
    {
        "index": 5,
        "from_biome": "volcanic_coast",
        "to_biome": "biolum_rainforest",
        "portal_object": "drifting_glowing_ember",
        "exit_feature": "fireflies_misty_fern_canopy",
        "center_sec": round(ACTS[4].end_sec, 4),
    },
    {
        "index": 6,
        "from_biome": "biolum_rainforest",
        "to_biome": "highland_savanna",
        "portal_object": "golden_raindrop_fern_tip",
        "exit_feature": "windswept_golden_grass_sunrise",
        "center_sec": round(ACTS[5].end_sec, 4),
    },
    {
        "index": 7,
        "from_biome": "highland_savanna",
        "to_biome": "pacific_coast_return",
        "portal_object": "low_glowing_horizon_sun_ring",
        "exit_feature": "moonlit_coastal_meadow",
        "center_sec": round(ACTS[6].end_sec, 4),
    },
)

KNOB_AUTOMATIONS: tuple[dict[str, object], ...] = (
    {
        "name": "Act I 8-Bar Evolution & Staggered Act I->II Handoff",
        "effect": "lowpass_sweep + synth_agro_reese_bass + CrossfadeStemBus + LockState + effect_dotted_delay",
        "target": "drums_hybrid, sub_bass, mid_bass, keys_plucks, lead_hooks, choir_pads",
        "start_bar": ACTS[0].start_bar,
        "end_bar": ACTS[0].end_bar,
        "range": "Bars 9-24 counter-arp, stab swell & B-hook -> Bars 25-28 melody/pad fade over steady beat -> Bars 29-32 didge/kalimba + Bar 32 pickup cutover",
    },
    {
        "name": "Act II Reverse Swell + LockState HPF + CrossfadeStemBus",
        "effect": "effect_reverse_swell + CrossfadeStemBus + LockState",
        "target": "drums_hybrid, choir_pads, sub_bass",
        "start_bar": ACTS[1].start_bar + ACTS[1].const_bars,
        "end_bar": ACTS[1].end_bar,
        "range": "116->128 BPM, HPF 35->780 Hz, desert->house equal-power",
    },
    {
        "name": "Act III SidechainPumpMatrix & Beat-Repeat/Tape-Stop Halt",
        "effect": "SidechainPumpMatrix + effect_beat_repeat + effect_tape_stop",
        "target": "sub_bass, mid_bass, choir_pads, lead_hooks, drums_hybrid",
        "start_bar": ACTS[2].start_bar,
        "end_bar": ACTS[2].end_bar,
        "range": "128 BPM pump, bar-end stutter + 2.4-beat tape stop into silence",
    },
    {
        "name": "Act IV Cathedral Formant Reverb & ProbabilityFillGrid Ramp",
        "effect": "formant_filter_morph + stereo_reverb_swell + ProbabilityFillGrid + TempoBridgeRamp",
        "target": "choir_pads, drums_hybrid",
        "start_bar": ACTS[3].start_bar,
        "end_bar": ACTS[3].end_bar,
        "range": "oo->ah->ee formant morph, reverb 0.28->0.58, 104->140 BPM fill",
    },
    {
        "name": "Act V CallResponse Wobble, 180ms Cutouts & Layered 140->172 Crossfade Bridge",
        "effect": "ChopBassSequencer + CallResponseSequencer + AccentFlangerDriveMacro + CrossfadeStemBus",
        "target": "sub_bass, mid_bass, keys_plucks, lead_hooks, drums_hybrid, choir_pads",
        "start_bar": ACTS[4].start_bar,
        "end_bar": ACTS[4].end_bar,
        "range": "140->172 BPM, drive 1.5->3.4x, LP-swept phonk -> DnB riser + Reese drone + piano preview",
    },
    {
        "name": "Act VI Liquid Sky Lowpass Half-Time Drop",
        "effect": "lowpass_sweep + TempoBridgeRamp",
        "target": "drums_hybrid, keys_plucks, lead_hooks",
        "start_bar": ACTS[5].start_bar + 36,
        "end_bar": ACTS[5].end_bar,
        "range": "172 BPM -> 86 BPM half-time LPF 12500->920 Hz -> 112 BPM",
    },
    {
        "name": "Act VII Trance Gate Shimmer & 112->116 BPM Twilight Bridge",
        "effect": "trance_gate_chopper + apply_state_morph + TempoBridgeRamp",
        "target": "choir_pads, strings_cello, drums_hybrid, sub_bass, lead_hooks",
        "start_bar": ACTS[6].start_bar + 24,
        "end_bar": ACTS[6].end_bar,
        "range": "112->116 BPM, subtle twilight pull-back (LPF 4500 Hz) + rising drum pickup fill",
    },
    {
        "name": "Act VIII Groovy 808 Finale & Decisive Chord Resolution",
        "effect": "parallel_drum_glue + synth_grungy_808 + effect_dotted_delay + stereo_reverb_swell",
        "target": "drums_hybrid, sub_bass, mid_bass, keys_plucks, strings_cello, lead_hooks, choir_pads",
        "start_bar": ACTS[7].start_bar,
        "end_bar": ACTS[7].end_bar,
        "range": "116 BPM D-Minor 808 (grit 4.0..5.0) + single-voice lead handoffs -> Bar 28 hit + 1.5s tail",
    },
)

CUTOUT_EVENTS: tuple[dict[str, object], ...] = (
    {
        "kind": "Act II isolated 1/2-bar & 1/4-bar percussion/FM-bass beat gates (Bars 48 & 56)",
        "start_bar": ACTS[1].start_bar + 15,
        "end_bar": ACTS[1].start_bar + 23,
    },
    {
        "kind": "Act III tape-stop silence drop before Glass Cathedral Breakdown",
        "start_bar": ACTS[2].end_bar,
        "end_bar": ACTS[2].end_bar,
    },
    {
        "kind": "Act V 180 ms pre-impact bass cutouts & single tight 1/8-bar (214 ms) pre-peak snap cutout (Bar 16)",
        "start_bar": ACTS[4].start_bar,
        "end_bar": ACTS[4].start_bar + ACTS[4].const_bars - 1,
    },
)

TURNAROUND_EVENTS: tuple[dict[str, object], ...] = (
    {"bar": ACTS[0].end_bar, "kind": "Staggered Bars 25-32 Act I->II handoff + crisp Bar 32 half-bar pickup cutover"},
    {"bar": ACTS[1].end_bar, "kind": "4-bar effect_reverse_swell + CrossfadeStemBus snap"},
    {"bar": ACTS[2].end_bar - 1, "kind": "effect_beat_repeat stutter turnaround"},
    {"bar": ACTS[2].end_bar, "kind": "effect_tape_stop halt into silence"},
    {"bar": ACTS[3].end_bar, "kind": "ProbabilityFillGrid 1/16->1/32 ramp into Act V"},
    {"bar": ACTS[4].end_bar, "kind": "Layered CrossfadeStemBus 140->172 DnB riser, Reese drone & piano preview"},
    {"bar": ACTS[5].end_bar, "kind": "lowpass_sweep half-time drop -> 112 BPM"},
    {"bar": ACTS[6].end_bar, "kind": "Subtle twilight pull-back + 112->116 BPM filtered drum pickup into Act VIII"},
)


def build_bass_drive_curve() -> np.ndarray:
    """Build per-sample bass bus drive curve matching each act's energy contour."""
    curve = np.full(TOTAL_SAMPLES, 1.25, dtype=np.float32)
    for act, drv in zip(ACTS, ACT_BASS_DRIVE):
        curve[act.start_sample : act.end_sample] = np.float32(drv)
    return curve


def build_arrangement_map() -> dict:
    """Build JSON-serializable arrangement_map.json with exact 8-act & portal markers."""
    sections_meta: list[dict[str, object]] = []
    tempo_bridges_meta: list[dict[str, object]] = []
    for act in ACTS:
        sections_meta.append(
            {
                "index": act.index + 1,
                "name": act.name,
                "biome": act.biome,
                "energy": act.energy,
                "bpm": act.bpm,
                "start_bar": act.start_bar,
                "end_bar": act.end_bar,
                "start_sample": act.start_sample,
                "end_sample": act.end_sample,
                "start_sec": round(act.start_sec, 4),
                "end_sec": round(act.end_sec, 4),
                "start_time": format_timestamp(act.start_sec),
                "end_time": format_timestamp(act.end_sec),
                "scene_morph": act.transition_desc,
                "drive_range": [ACT_BASS_DRIVE[act.index], ACT_BASS_DRIVE[act.index]],
            }
        )
        if act.ramp_bars > 0:
            tempo_bridges_meta.append(
                {
                    "act_index": act.index + 1,
                    "start_bpm": act.ramp_start_bpm,
                    "end_bpm": act.ramp_end_bpm,
                    "bars": act.ramp_bars,
                    "start_sec": round(act.ramp_start_sec, 4),
                    "end_sec": round(act.end_sec, 4),
                }
            )

    bars_meta: list[dict[str, object]] = []
    for bt in BAR_TIMINGS:
        act = ACTS[bt.act_index]
        active_set = set(ACT_ACTIVE_TRACKS[bt.act_index])
        track_state = {
            t_name: {
                "active": t_name in active_set,
                "gain": round(TRACK_MIX_GAINS[t_name] * ACT_ENERGY_GAIN[bt.act_index], 3)
                if t_name in active_set
                else 0.0,
            }
            for t_name in TRACK_NAMES
        }
        chord_name = HARMONY_TRACK.chord_at(bt.bar).name
        bars_meta.append(
            {
                "bar": bt.bar,
                "act": bt.act_index + 1,
                "section": act.name,
                "biome": act.biome,
                "bpm": bt.bpm,
                "is_ramp": bt.is_ramp,
                "chord": chord_name,
                "start_sample": bt.start_sample,
                "end_sample": bt.end_sample,
                "start_sec": round(bt.start_sec, 4),
                "end_sec": round(bt.end_sec, 4),
                "timestamp": format_timestamp(bt.start_sec),
                "tracks": track_state,
            }
        )

    return {
        "track_name": TRACK_ID,
        "title": TRACK_TITLE,
        "audio_file": MASTER_OGG_PATH.name,
        "bpm": BPM,
        "bpm_display": "116->116->128->104->140->172->112->116 BPM (8-Act Multi-Tempo)",
        "sample_rate": SAMPLE_RATE,
        "beats_per_bar": 4,
        "total_bars": TOTAL_BARS,
        "samples_per_beat": SAMPLES_PER_BEAT,
        "samples_per_bar": SAMPLES_PER_BAR,
        "total_samples": TOTAL_SAMPLES,
        "duration_seconds": round(TOTAL_DURATION_SECONDS, 4),
        "duration_formatted": format_timestamp(round(TOTAL_DURATION_SECONDS)),
        "root_note": ROOT_NOTE,
        "scale": SCALE,
        "tracks": list(TRACK_NAMES),
        "tempo_bridges": tempo_bridges_meta,
        "portal_transitions": list(PORTAL_TRANSITIONS),
        "knob_automations": list(KNOB_AUTOMATIONS),
        "cutouts": list(CUTOUT_EVENTS),
        "turnarounds": list(TURNAROUND_EVENTS),
        "sections": sections_meta,
        "bars": bars_meta,
    }


def print_summary_table(arrangement_map: dict) -> None:
    """Print an 8-Act timeline summary table to stdout."""
    print()
    print("=" * 124)
    print(
        f"  MERIDIAN ODYSSEY RENDER COMPLETE  |  D Minor / Dorian  |  "
        f"{TOTAL_BARS} Bars ({arrangement_map['duration_formatted']} / "
        f"{arrangement_map['duration_seconds']:.2f}s)"
    )
    print("=" * 124)
    print(f"  {'Bars':<10} {'Time':<13} {'BPM':<5} {'Energy':<18} {'Act':<42} {'Biome'}")
    print("-" * 124)
    for sec in arrangement_map["sections"]:
        print(
            f"  {sec['start_bar']:03d}-{sec['end_bar']:03d}    "
            f"{sec['start_time']}-{sec['end_time']:<7} "
            f"{sec['bpm']:<5} {sec['energy']:<18} {sec['name']:<42} {sec['biome']}"
        )
    print("=" * 124)
    print()


def _safe_stem(audio: np.ndarray) -> np.ndarray:
    """Guard exported stems against hard clipping."""
    peak = float(np.max(np.abs(audio)))
    if peak > 0.98:
        return (soft_clip(audio, drive=1.1) * np.float32(0.95)).astype(np.float32)
    return audio.astype(np.float32)


def _blend_act_boundary(buf: np.ndarray, boundary_sample: int, fade_ms: float = 16.0) -> None:
    """Apply a tiny symmetric micro-fade across an act splice point to avoid clicks."""
    half_n = max(4, int(round(fade_ms * 0.0005 * SAMPLE_RATE)))
    s0 = max(0, boundary_sample - half_n)
    s1 = min(buf.shape[0], boundary_sample + half_n)
    if s1 <= s0 or boundary_sample <= 0 or boundary_sample >= buf.shape[0]:
        return
    left_n = boundary_sample - s0
    right_n = s1 - boundary_sample
    if left_n >= 2:
        buf[s0:boundary_sample] *= np.linspace(1.0, 0.85, left_n, dtype=np.float32)[:, np.newaxis]
    if right_n >= 2:
        buf[boundary_sample:s1] *= np.linspace(0.85, 1.0, right_n, dtype=np.float32)[:, np.newaxis]


def render_track(  # pylint: disable=too-many-locals,too-many-branches
    output_dir: Path | None = None,
    export_stems: bool = False,
    quiet: bool = False,
) -> dict:
    """Render the full 9:00 (540.00s) Meridian Odyssey master, stems & arrangement_map.json."""
    target_dir = output_dir if output_dir is not None else OUTPUT_DIR
    target_dir.mkdir(parents=True, exist_ok=True)

    act_renderers = (
        render_act1_mist_piano,
        render_act2_desert_pulse,
        render_act3_kinetic_house,
        render_act4_glass_cathedral,
        render_act5_abyssal_phonk,
        render_act6_liquid_dnb,
        render_act7_golden_climax,
        render_act8_earth_return,
    )

    if not quiet:
        print(
            f"Rendering {TRACK_TITLE} ({TOTAL_BARS} bars, {TOTAL_DURATION_SECONDS:.2f}s / 09:00)..."
        )

    tracks: dict[str, np.ndarray] = {name: make_stereo_buffer(TOTAL_SAMPLES) for name in TRACK_NAMES}

    for act, render_fn in zip(ACTS, act_renderers):
        if not quiet:
            print(
                f"  [{act.index + 1}/8] {act.name} "
                f"({format_timestamp(act.start_sec)}-{format_timestamp(act.end_sec)}, "
                f"{act.bpm} BPM, {act.energy})..."
            )
        act_stems = render_fn()
        e_gain = np.float32(ACT_ENERGY_GAIN[act.index])
        seg_len = act.end_sample - act.start_sample
        for t_name in TRACK_NAMES:
            seg = act_stems[t_name]
            n_copy = min(seg_len, seg.shape[0])
            tracks[t_name][act.start_sample : act.start_sample + n_copy] = (
                seg[:n_copy] * e_gain
            )

    # Smooth micro-splices between non-silent act junctions
    for act in ACTS[1:]:
        if act.index == 3:  # Act III ends cleanly into silence via tape stop
            continue
        for t_name in TRACK_NAMES:
            _blend_act_boundary(tracks[t_name], act.start_sample, fade_ms=14.0)

    if not quiet:
        print("  Applying bus sidechain ducking, bus_soft_clip, mono <120 Hz sub & -1.0 dBFS master...")

    # Global subtle drum sidechain pocket on sub_bass & choir_pads (Act III already pumped tighter)
    sc_sub = compute_sidechain_envelope(
        tracks["drums_hybrid"], duck_depth=0.34, release_ms=95.0, lowpass_hz=220.0
    )
    # Act I light-to-moderate kick sidechain (<115 Hz) so the sustained dirty Reese growl blooms smoothly
    mid_ducked = tracks["mid_bass"].copy()
    act1_s0, act1_s1 = ACTS[0].start_sample, ACTS[0].end_sample
    sc_act1_sub = compute_sidechain_envelope(
        tracks["drums_hybrid"][act1_s0:act1_s1],
        duck_depth=0.34,
        release_ms=115.0,
        lowpass_hz=115.0,
    )
    sc_act1_mid = compute_sidechain_envelope(
        tracks["drums_hybrid"][act1_s0:act1_s1],
        duck_depth=0.28,
        release_ms=125.0,
        lowpass_hz=115.0,
    )
    sc_sub[act1_s0:act1_s1] = sc_act1_sub
    mid_ducked[act1_s0:act1_s1] *= sc_act1_mid[:, np.newaxis]

    # Act VIII sunset-style 808 ducking against <115 Hz kick peaks (0.50 depth, 2.5 ms atk, 130 ms rel)
    act8_s0, act8_s1 = ACTS[7].start_sample, ACTS[7].end_sample
    sc_808 = compute_sidechain_envelope(
        tracks["drums_hybrid"][act8_s0:act8_s1],
        duck_depth=0.50,
        release_ms=130.0,
        lowpass_hz=115.0,
    )
    sc_sub[act8_s0:act8_s1] = sc_808
    mid_ducked[act8_s0:act8_s1] *= sc_808[:, np.newaxis]

    sc_pads = compute_sidechain_envelope(
        tracks["drums_hybrid"], duck_depth=0.20, release_ms=130.0, lowpass_hz=220.0
    )

    sub_ducked = (tracks["sub_bass"] * sc_sub[:, np.newaxis]).astype(np.float32)
    pads_ducked = (tracks["choir_pads"] * sc_pads[:, np.newaxis]).astype(np.float32)

    drive_curve = build_bass_drive_curve()
    bass_bus = combine_bass_bus(sub_ducked, mid_ducked, drive=drive_curve)

    scaled_stems: dict[str, np.ndarray] = {
        "drums_hybrid": tracks["drums_hybrid"] * np.float32(TRACK_MIX_GAINS["drums_hybrid"]),
        "sub_bass": sub_ducked * np.float32(TRACK_MIX_GAINS["sub_bass"]),
        "mid_bass": mid_ducked * np.float32(TRACK_MIX_GAINS["mid_bass"]),
        "keys_plucks": tracks["keys_plucks"] * np.float32(TRACK_MIX_GAINS["keys_plucks"]),
        "strings_cello": tracks["strings_cello"] * np.float32(TRACK_MIX_GAINS["strings_cello"]),
        "lead_hooks": tracks["lead_hooks"] * np.float32(TRACK_MIX_GAINS["lead_hooks"]),
        "choir_pads": pads_ducked * np.float32(TRACK_MIX_GAINS["choir_pads"]),
    }

    raw_mix = (
        scaled_stems["drums_hybrid"]
        + bass_bus
        + scaled_stems["keys_plucks"]
        + scaled_stems["strings_cello"]
        + scaled_stems["lead_hooks"]
        + scaled_stems["choir_pads"]
    ).astype(np.float32)

    master, norm_scale = apply_master_bus(raw_mix, target_dbfs=-1.0)
    # Guarantee exact silence tail at 9:00.0
    zero_tail = int(round(0.10 * SAMPLE_RATE))
    master[-zero_tail:] = 0.0

    master_path = target_dir / MASTER_OGG_PATH.name
    write_ogg(master_path, master, sample_rate=SAMPLE_RATE)

    if export_stems:
        stem_scale = np.float32(0.56 * norm_scale)
        for name in TRACK_NAMES:
            stem_audio = _safe_stem(scaled_stems[name] * stem_scale)
            stem_audio[-zero_tail:] = 0.0
            write_ogg(target_dir / f"stem_{name}.ogg", stem_audio, sample_rate=SAMPLE_RATE)
        # Export combined stem_bass.ogg for visualizer & studio deck metering
        bass_stem = _safe_stem(bass_bus * stem_scale)
        bass_stem[-zero_tail:] = 0.0
        write_ogg(target_dir / "stem_bass.ogg", bass_stem, sample_rate=SAMPLE_RATE)

    arrangement_map = build_arrangement_map()
    map_path = target_dir / ARRANGEMENT_MAP_PATH.name
    with map_path.open("w", encoding="utf-8") as fh:
        json.dump(arrangement_map, fh, indent=2)

    if not quiet:
        print(f"  Wrote master: {master_path}")
        if export_stems:
            print(f"  Wrote 7 layer stems + combined stem_bass.ogg in {target_dir}")
        print(f"  Wrote map:    {map_path}")
        print_summary_table(arrangement_map)

    return arrangement_map


def main(argv: list[str] | None = None) -> int:
    """Standalone CLI entrypoint for rendering Meridian Odyssey."""
    parser = argparse.ArgumentParser(description=f"Render {TRACK_TITLE}")
    parser.add_argument(
        "--stems",
        action="store_true",
        help="Also export per-layer stem_*.ogg + combined stem_bass.ogg",
    )
    parser.add_argument("--quiet", action="store_true", help="Suppress progress output")
    args = parser.parse_args(argv)
    render_track(export_stems=args.stems, quiet=args.quiet)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
