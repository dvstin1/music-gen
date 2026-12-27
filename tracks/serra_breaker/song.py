# SPDX-License-Identifier: CC-BY-SA-4.0
# Copyright 2026 Dustin Massop
"""Serra Breaker: 78-bar (137.64s / 02:18) 136 BPM Brazilian Phonk x Big-Beat renderer."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Optional

import numpy as np

from audio_io import write_ogg
from groovebox import PumpTarget, SidechainPumpMatrix
from synth import bus_soft_clip, soft_clip
from tracks.serra_breaker.config import (
    BEATS_PER_BAR,
    BPM,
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
)
from tracks.serra_breaker.patterns import (
    build_drum_bank,
    render_c7_piano_timeline,
    render_drums_timeline,
    render_fx_risers_timeline,
    render_horn_open_timeline,
    render_horn_stopped_timeline,
    render_neuro_bass_timeline,
    render_sub_bass_timeline,
    render_vocal_chops_timeline,
)

MASTER_PEAK_DBFS: float = -0.8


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
    lp_cutoff_hz: Optional[float] = None


# 7 Sections spanning exact 78 bars (137.64s / 02:18 at 136 BPM)
SECTIONS: tuple[SectionSpec, ...] = (
    SectionSpec(
        "Intro — Early Hint",
        1,
        8,
        "Filtered C7 Motif + Sparse Hats + Subtle Vocal Chops + Stopped Horn",
        "gorge_mist -> build_filter_open",
        "Sparse C7 motif hint, 2-3 hat taps, LPF pulse, ducked subtle vocal chops & stopped horn",
    ),
    SectionSpec(
        "Build-Up",
        9,
        16,
        "Filtered Big-Beat Break + Carioca Pocket + Reverse Swell",
        "build_filter_open -> verse_pocket",
        "LP-swept breakbeat, Carioca micro-swing percussion & reverse swell into Verse A",
    ),
    SectionSpec(
        "Verse A — Secondary Melody",
        17,
        32,
        "Syncopated C7 Chords + Vocal Chops + Stopped Horn + Neuro Fills",
        "verse_pocket -> breakdown_space",
        "Main melody hidden; rhythmic secondary chords, Baile vocal chops & stopped horn stabs",
    ),
    SectionSpec(
        "Breakdown — Tension & Space",
        33,
        40,
        "Drum LPF Strip -> Open French Horn Swells + C7 Arp + Reverse Swell",
        "breakdown_space -> full_reveal_drop",
        "Drums strip out via LPF sweep; wide open French horn swells & C7 arpeggio build tension",
    ),
    SectionSpec(
        "Full Reveal / Main Drop",
        41,
        64,
        "Full C7 + Open Horn + Looper Sweeps/Stutters (47-48, 55-56)",
        "full_reveal_drop -> peak_variation",
        "Complete main melody over slamming drums, neuro bass & live-looper filter/stutter moments",
    ),
    SectionSpec(
        "Peak Variation",
        65,
        72,
        "Double-Time Break + Inverted Bass + Split-Octave C7 + Stopped/Low Horn",
        "peak_variation -> outro_winddown",
        "Distinct Peak: double-time break, split-octave C7 power, stopped stabs & low horn weight",
    ),
    SectionSpec(
        "Outro — Final Variation & Fade",
        73,
        78,
        "Leaner Groovebox Pocket + Warm Bass + C7/Horn Interplay + 4-Bar Shouldered Fade",
        "outro_variation -> cloud_fade",
        "Relaxed final variation (~20% down) with 4-bar shouldered fade (74-76 mild, 76-78 steep)",
    ),
)

# Declarative arrangement grid (1-based inclusive bar ranges)
ARRANGEMENT_GRID: dict[str, tuple[TrackBlock, ...]] = {
    "drums": (
        TrackBlock(1, 8, "intro_airy_hats", 0.36, 0.48),
        TrackBlock(9, 16, "filtered_build_break", 0.65, 0.96, lp_cutoff_hz=4200.0),
        TrackBlock(17, 32, "verse_phonk_groove", 0.98, 1.00),
        TrackBlock(33, 34, "breakdown_lpf_strip", 0.85, 0.10, lp_cutoff_hz=850.0),
        TrackBlock(40, 40, "drop_pickup_fill", 0.72, 1.00),
        TrackBlock(41, 64, "main_drop_slam", 1.02, 1.04),
        TrackBlock(65, 72, "peak_doubletime_break", 1.04, 1.06),
        TrackBlock(73, 78, "outro_lean_pocket", 0.80, 0.76, lp_cutoff_hz=6800.0),
    ),
    "sub_bass": (
        TrackBlock(1, 8, "intro_warm_drone", 0.36, 0.36),
        TrackBlock(13, 16, "build_sub_enter", 0.58, 0.78),
        TrackBlock(17, 32, "verse_sub_pocket", 0.94, 0.96),
        TrackBlock(41, 64, "drop_sub_anchor", 1.00, 1.02),
        TrackBlock(65, 72, "peak_sub_anchor", 1.02, 1.00),
        TrackBlock(73, 78, "outro_relaxed_drive", 0.80, 0.76),
    ),
    "neuro_bass": (
        TrackBlock(17, 32, "verse_neuro_fills", 0.78, 0.86),
        TrackBlock(41, 64, "drop_neuro_snarl", 0.98, 1.02),
        TrackBlock(65, 72, "peak_neuro_overdrive", 1.04, 1.00),
        TrackBlock(73, 78, "outro_warm_growl", 0.72, 0.66, lp_cutoff_hz=2000.0),
    ),
    "c7_piano": (
        TrackBlock(1, 8, "intro_early_hint", 0.82, 0.88, lp_cutoff_hz=1800.0),
        TrackBlock(9, 16, "build_chords_pulse", 0.68, 0.86),
        TrackBlock(17, 32, "verse_secondary_chords", 0.86, 0.90),
        TrackBlock(33, 40, "breakdown_breathing_arp", 0.76, 0.88),
        TrackBlock(41, 64, "drop_main_melody_full", 1.00, 1.04),
        TrackBlock(65, 72, "peak_main_melody_lift", 1.04, 1.02),
        TrackBlock(73, 78, "outro_chord_interplay", 0.82, 0.76, lp_cutoff_hz=3200.0),
    ),
    "horn_open": (
        TrackBlock(1, 8, "intro_warm_breath", 0.34, 0.38, lp_cutoff_hz=920.0),
        TrackBlock(33, 40, "breakdown_cinematic_swells", 0.84, 0.98),
        TrackBlock(41, 64, "drop_heroic_lead", 0.96, 1.00),
        TrackBlock(65, 72, "peak_low_downbeats", 0.58, 0.54),
        TrackBlock(73, 78, "outro_warm_answers", 0.74, 0.68, lp_cutoff_hz=3100.0),
    ),
    "horn_stopped": (
        TrackBlock(1, 8, "intro_distant_stabs", 0.48, 0.56),
        TrackBlock(17, 32, "verse_punchy_stabs", 0.88, 0.92),
        TrackBlock(41, 64, "drop_call_response", 0.90, 0.94),
        TrackBlock(65, 72, "peak_aggressive_stabs", 0.98, 1.00),
        TrackBlock(73, 78, "outro_chord_stabs", 0.70, 0.64, lp_cutoff_hz=3400.0),
    ),
    "vocal_chops": (
        TrackBlock(1, 8, "intro_subtle_chops", 0.36, 0.40, lp_cutoff_hz=2200.0),
        TrackBlock(17, 32, "verse_baile_hooks", 0.86, 0.90),
        TrackBlock(49, 64, "drop_vocal_accents", 0.68, 0.74),
        TrackBlock(65, 72, "peak_vocal_accents", 0.76, 0.70),
    ),
    "fx_risers": (
        TrackBlock(15, 16, "build_reverse_swell", 0.70, 0.98),
        TrackBlock(39, 40, "drop_reverse_swell", 0.72, 1.00),
        TrackBlock(64, 64, "peak_reverse_swell", 0.76, 0.94),
    ),
}

# Mixing bus levels
STEM_BUS_GAINS: dict[str, float] = {
    "drums": 0.94,
    "sub_bass": 0.92,
    "neuro_bass": 0.78,
    "c7_piano": 0.76,
    "horn_open": 0.66,
    "horn_stopped": 0.62,
    "vocal_chops": 0.52,
    "fx_risers": 0.60,
}


def _section_for_bar(bar_num: int) -> SectionSpec:
    for sec in SECTIONS:
        if sec.start_bar <= bar_num <= sec.end_bar:
            return sec
    return SECTIONS[-1]


def _block_for_bar(track_name: str, bar_num: int) -> Optional[TrackBlock]:
    for blk in ARRANGEMENT_GRID.get(track_name, ()):
        if blk.start_bar <= bar_num <= blk.end_bar:
            return blk
    return None


def build_arrangement_map() -> dict:
    """Build arrangement_map.json with exact bar/section markers for player & visualizer."""
    sections_json = [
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

    bars_json: list[dict] = []
    for bar_idx in range(TOTAL_BARS):
        bar_num = bar_idx + 1
        sec = _section_for_bar(bar_num)
        tracks_state: dict[str, dict] = {}
        for tname in TRACK_NAMES:
            blk = _block_for_bar(tname, bar_num)
            if blk is None:
                tracks_state[tname] = {
                    "active": False,
                    "clip": None,
                    "gain": 0.0,
                    "gain_start": 0.0,
                    "gain_end": 0.0,
                    "lp_cutoff_hz": None,
                }
            else:
                span = max(1, blk.end_bar - blk.start_bar)
                frac = (bar_num - blk.start_bar) / float(span)
                gain_now = blk.gain_start + (blk.gain_end - blk.gain_start) * frac
                tracks_state[tname] = {
                    "active": True,
                    "clip": blk.clip,
                    "gain": round(gain_now, 4),
                    "gain_start": blk.gain_start,
                    "gain_end": blk.gain_end,
                    "lp_cutoff_hz": blk.lp_cutoff_hz,
                }

        bars_json.append(
            {
                "bar": bar_num,
                "section": sec.name,
                "start_sample": bar_to_sample(bar_idx),
                "end_sample": bar_to_sample(bar_idx + 1),
                "start_sec": round(bar_to_seconds(bar_idx), 4),
                "end_sec": round(bar_to_seconds(bar_idx + 1), 4),
                "tracks": tracks_state,
            }
        )

    return {
        "track_name": TRACK_NAME,
        "title": TRACK_TITLE,
        "audio_file": "master.ogg",
        "bpm": BPM,
        "bpm_display": f"{BPM} BPM",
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
        "key": "D minor / Phrygian",
        "tracks": list(TRACK_NAMES),
        "sections": sections_json,
        "knob_automations": [
            {
                "start_bar": 47,
                "end_bar": 48,
                "start_sec": round(bar_to_seconds(46), 4),
                "end_sec": round(bar_to_seconds(48), 4),
                "track": "drums",
                "param": "highpass_sweep",
                "label": "Looper HPF + C7 Beat-Repeat",
                "from_val": "110 Hz",
                "to_val": "2100 Hz",
            },
            {
                "start_bar": 55,
                "end_bar": 56,
                "start_sec": round(bar_to_seconds(54), 4),
                "end_sec": round(bar_to_seconds(56), 4),
                "track": "drums",
                "param": "lowpass_sweep",
                "label": "Looper LPF + Vocal/C7 Stutter",
                "from_val": "12 kHz",
                "to_val": "620 Hz",
            },
        ],
        "bars": bars_json,
    }


def _guard_stem(buf: np.ndarray) -> np.ndarray:
    """Prevent clipping on individual stems (soft_clip(drive=1.1) * 0.95 if peak > 0.98)."""
    peak = float(np.max(np.abs(buf)))
    if peak > 0.98:
        return (soft_clip(buf, drive=1.1) * np.float32(0.95)).astype(np.float32)
    return buf.astype(np.float32)


def _normalize_dbfs(audio: np.ndarray, target_dbfs: float = MASTER_PEAK_DBFS) -> np.ndarray:
    """Normalize stereo audio peak to target_dbfs."""
    peak = float(np.max(np.abs(audio)))
    if peak <= 1e-8:
        return audio.astype(np.float32)
    target_amp = 10.0 ** (float(target_dbfs) / 20.0)
    return (audio * np.float32(target_amp / peak)).astype(np.float32)


def render_stems() -> dict[str, np.ndarray]:
    """Render all 8 stems with SidechainPumpMatrix pumping and stem clip guards."""
    bank = build_drum_bank()
    drums, kick_trig, snare_trig = render_drums_timeline(bank)
    raw_stems: dict[str, np.ndarray] = {
        "drums": drums,
        "sub_bass": render_sub_bass_timeline(),
        "neuro_bass": render_neuro_bass_timeline(),
        "c7_piano": render_c7_piano_timeline(),
        "horn_open": render_horn_open_timeline(),
        "horn_stopped": render_horn_stopped_timeline(),
        "vocal_chops": render_vocal_chops_timeline(),
        "fx_risers": render_fx_risers_timeline(bank),
    }

    # Multi-stem SidechainPumpMatrix driven by kick + snare
    pump_matrix = SidechainPumpMatrix(
        targets=(
            PumpTarget("sub_bass", depth=0.62, release_ms=95.0, slope=1.1, band_mode="full"),
            PumpTarget("neuro_bass", depth=0.58, release_ms=105.0, slope=1.15, band_mode="full"),
            PumpTarget("c7_piano", depth=0.28, release_ms=90.0, slope=1.0, band_mode="mid_high"),
            PumpTarget("horn_open", depth=0.34, release_ms=120.0, slope=1.0, band_mode="full"),
            PumpTarget("vocal_chops", depth=0.32, release_ms=85.0, slope=1.0, band_mode="full"),
        ),
        kick_weight=1.0,
        snare_weight=0.55,
        sample_rate=SAMPLE_RATE,
    )
    pumped, _ = pump_matrix.process_stems(raw_stems, kick_trig, snare_trig)

    # Apply bus gains and stem clip protection
    final_stems: dict[str, np.ndarray] = {}
    for name in TRACK_NAMES:
        scaled = pumped[name] * np.float32(STEM_BUS_GAINS[name])
        final_stems[name] = _guard_stem(scaled)
    return final_stems


def build_shouldered_fade_curve(
    total_samples: int = TOTAL_SAMPLES,
    fade_start_sample: int | None = None,
    shoulder_sample: int | None = None,
    shoulder_gain: float = 0.72,
) -> np.ndarray:
    """Build 4-bar shouldered fade-out: Bars 74-76 mild (1.0 -> 0.72), Bars 76-78 steep (-> 0.0)."""
    s_start = bar_to_sample(74) if fade_start_sample is None else int(fade_start_sample)
    s_mid = bar_to_sample(76) if shoulder_sample is None else int(shoulder_sample)
    s_start = max(0, min(total_samples, s_start))
    s_mid = max(s_start, min(total_samples, s_mid))

    env = np.ones(total_samples, dtype=np.float32)
    n1 = s_mid - s_start
    if n1 > 0:
        u1 = np.linspace(0.0, 1.0, n1, dtype=np.float32)
        env[s_start:s_mid] = (1.0 - (1.0 - shoulder_gain) * (u1 ** 1.15)).astype(np.float32)
    n2 = total_samples - s_mid
    if n2 > 0:
        u2 = np.linspace(0.0, 1.0, n2, dtype=np.float32)
        env[s_mid:total_samples] = (shoulder_gain * ((1.0 - u2) ** 1.35)).astype(np.float32)
        env[-1] = np.float32(0.0)
    return env


def mix_master(stems: dict[str, np.ndarray]) -> np.ndarray:
    """Glue sub_bass against mids_and_highs via bus_soft_clip, apply shouldered fade & normalize."""
    sub_bus = stems["sub_bass"]
    mids_and_highs = np.zeros_like(sub_bus)
    for name in TRACK_NAMES:
        if name != "sub_bass":
            mids_and_highs += stems[name]

    glued = bus_soft_clip(
        sub_bus,
        mids_and_highs,
        sub_gain=1.22,
        mid_gain=0.92,
        drive=1.36,
    )
    # 4-bar shouldered master fade-out over final 4 bars (Bars 74-76 mild, Bars 76-78 steep -> 0.0)
    fade_env = build_shouldered_fade_curve(glued.shape[0])
    glued = (glued * fade_env[:, np.newaxis]).astype(np.float32)

    return _normalize_dbfs(glued, target_dbfs=MASTER_PEAK_DBFS)


def print_arrangement_summary(amap: dict) -> None:
    """Print concise CLI arrangement table."""
    print(f"\n=== {amap['title']} ===")
    print(
        f"BPM: {amap['bpm']} | Bars: {amap['total_bars']} | "
        f"Duration: {amap['duration_formatted']} ({amap['duration_seconds']:.2f}s) | "
        f"Key: {amap['key']}"
    )
    print(f"{'Section':<30} {'Bars':<9} {'Time':<15} Focus")
    print("-" * 88)
    for sec in amap["sections"]:
        t0 = format_timestamp(sec["start_sec"])
        t1 = format_timestamp(sec["end_sec"])
        bars_str = f"{sec['start_bar']}-{sec['end_bar']}"
        print(f"{sec['name']:<30} {bars_str:<9} {t0}-{t1:<9} {sec['knob_focus']}")


def render_track(
    output_dir: Path | None = None,
    export_stems: bool = False,
    quiet: bool = False,
) -> dict:
    """Render master.ogg, optional stem_*.ogg files, and arrangement_map.json."""
    out_dir = Path(output_dir) if output_dir is not None else OUTPUT_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    stems = render_stems()
    master = mix_master(stems)
    amap = build_arrangement_map()

    master_path = out_dir / "master.ogg"
    map_path = out_dir / "arrangement_map.json"
    write_ogg(master_path, master, sample_rate=SAMPLE_RATE)

    if export_stems:
        for name in TRACK_NAMES:
            write_ogg(out_dir / f"stem_{name}.ogg", stems[name], sample_rate=SAMPLE_RATE)

    map_path.write_text(json.dumps(amap, indent=2), encoding="utf-8")

    if not quiet:
        print_arrangement_summary(amap)
        print(f"Wrote master: {master_path}")
        if export_stems:
            print(f"Wrote {len(TRACK_NAMES)} stems in {out_dir}")
        print(f"Wrote map:    {map_path}")

    return amap


def main() -> int:
    """Standalone CLI entrypoint."""
    parser = argparse.ArgumentParser(description="Render Serra Breaker (136 BPM)")
    parser.add_argument("--stems", action="store_true", help="Also export stem_*.ogg")
    parser.add_argument("--quiet", action="store_true", help="Suppress table output")
    args = parser.parse_args()
    render_track(export_stems=args.stems, quiet=args.quiet)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
