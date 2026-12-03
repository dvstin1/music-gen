# SPDX-License-Identifier: CC-BY-SA-4.0
# Copyright 2026 Dustin Massop
"""Carioca Bounce shared renderer for Normal, Slowed, Ultra Slowed & Extended variants."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Optional

import numpy as np

from audio_io import write_ogg
from groovebox import (
    LockState,
    PercussionBreakBuilder,
    apply_state_morph,
)
from synth import (
    bus_soft_clip,
    compute_sidechain_envelope,
    dj_varispeed_render,
    effect_beat_repeat,
    effect_tape_stop,
    highpass_sweep,
    lowpass_sweep,
    make_stereo_buffer,
    soft_clip,
    stereo_reverb_swell,
    stereo_width_sculpt,
)
from tracks.carioca_bounce.config import (
    BEATS_PER_BAR,
    EXTENDED_CONFIG,
    NORMAL_CONFIG,
    ROOT_NOTE,
    SAMPLE_RATE,
    SCALE,
    SLOWED_CONFIG,
    TRACK_NAMES,
    ULTRA_SLOWED_CONFIG,
    VARIANTS,
    VariantConfig,
    build_harmony_track,
    format_timestamp,
    freq_of,
)
from tracks.carioca_bounce.patterns import (
    bass_glide_pair_4bars,
    drums_carioca_loop,
    funk_keys_loop,
    perc_funk_loop,
    vocal_chops_loop,
)


@dataclass(frozen=True)
class SectionSpec:
    """Named structural section spanning 1-based inclusive bars [start_bar, end_bar]."""

    name: str
    start_bar: int
    end_bar: int
    drive_range: tuple[float, float]
    knob_focus: str
    scene_morph: str
    description: str


@dataclass(frozen=True)
class TrackBlock:
    """Declarative clip placement & automation over 1-based inclusive bars."""

    start_bar: int
    end_bar: int
    clip: str
    gain_start: float = 1.0
    gain_end: float = 1.0
    lp_sweep: Optional[tuple[float, float]] = None


# ---------------------------------------------------------------------------
# Section Plans (48-bar Compact for Normal/Slowed/Ultra Slowed; 144-bar Extended)
# ---------------------------------------------------------------------------

SECTIONS_COMPACT: tuple[SectionSpec, ...] = (
    SectionSpec(
        "Radio Funk Launch",
        1,
        8,
        (1.38, 1.44),
        "Radio -> Open LockState",
        "radio_intro -> full_bounce",
        "Vintage radio-filtered funk keys & tamborzao morphing wide open as gliding 808 enters",
    ),
    SectionSpec(
        "Drop I: Carioca Bounce",
        9,
        24,
        (1.44, 1.52),
        "Glide 808 + Vocal Chops",
        "full_bounce",
        "Full upbeat G Dorian funk drop with rubbery octave-scoop 808s, cuica & vocal chops",
    ),
    SectionSpec(
        "Tamborzao & Cuica Break",
        25,
        32,
        (1.38, 1.48),
        "4-Bar Perc Break + Swell",
        "perc_break -> riser_lift",
        "PercussionBreakBuilder strips bass/keys to tamborzao + cuica + chops before reverb swell",
    ),
    SectionSpec(
        "Drop II: Carnival Climax",
        33,
        48,
        (1.50, 1.58),
        "Max Bounce -> Warm LPF",
        "carnival_peak -> warm_outro",
        "Peak bus_soft_clip warmth, octave-lifted vocal hooks & double-scoop 808 closing smoothly",
    ),
)

SECTIONS_EXTENDED: tuple[SectionSpec, ...] = (
    SectionSpec(
        "Radio Funk Intro",
        1,
        16,
        (1.38, 1.42),
        "Radio LockState Open",
        "radio_intro -> groove_lock",
        "Radio-filtered funk clav stabs, sparse vocal chops & asymmetric Carioca drums opening wide",
    ),
    SectionSpec(
        "Bounce Groove Lock",
        17,
        32,
        (1.42, 1.48),
        "808 Glide + 2-Bar Break",
        "groove_lock -> pre_drop",
        "Rubbery gliding 808 & cuica/agogo pocket locks in, hitting a 2-bar DJ break at Bars 31-32",
    ),
    SectionSpec(
        "Drop I: Carioca Bounce",
        33,
        64,
        (1.46, 1.54),
        "Full Bounce + Beat Repeat",
        "drop_one",
        "Main 32-bar G Dorian funk drop with Bar 48 beat-repeat stutter & Bars 63-64 perc cutout",
    ),
    SectionSpec(
        "Tamborzao & Cuica DJ Break",
        65,
        80,
        (1.38, 1.46),
        "4-Bar Break + Tape Stop",
        "perc_break -> tape_stop",
        "4-bar tamborzao/cuica/chop spotlight, lush funk-keys reverb swell & Bar 80 vinyl tape stop",
    ),
    SectionSpec(
        "Drop II: Double Bounce",
        81,
        112,
        (1.50, 1.56),
        "Double Drop + Stutter",
        "double_drop",
        "High-energy double drop with climax octave vocal chops, extra 808 scoops & Bar 96 repeat",
    ),
    SectionSpec(
        "Carnival Climax & Cuica Jam",
        113,
        128,
        (1.54, 1.58),
        "Peak 1.58x + Cuica Jam",
        "carnival_peak",
        "Maximum funky drive, full cuica/agogo & vocal callouts, Bar 127-128 break into DJ outro",
    ),
    SectionSpec(
        "DJ Fade & Vinyl Outro",
        129,
        144,
        (1.42, 1.38),
        "DJ Peel-Out -> LPF",
        "dj_outro",
        "Club-friendly DJ outro peeling keys & vocal chops down to tamborzao + gliding 808 fade",
    ),
)

# ---------------------------------------------------------------------------
# Declarative Arrangement Grids
# ---------------------------------------------------------------------------

ARRANGEMENT_GRID_COMPACT: dict[str, tuple[TrackBlock, ...]] = {
    "drums_carioca": (
        TrackBlock(1, 8, "drums_intro", 0.85, 1.00),
        TrackBlock(9, 24, "drums_main", 1.00, 1.00),
        TrackBlock(25, 32, "drums_main", 0.95, 1.00),
        TrackBlock(33, 44, "drums_climax", 1.00, 1.00),
        TrackBlock(45, 48, "drums_outro", 0.96, 0.72, lp_sweep=(12000.0, 2600.0)),
    ),
    "perc_funk": (
        TrackBlock(1, 8, "perc_intro", 0.72, 0.96),
        TrackBlock(9, 24, "perc_main", 0.96, 1.00),
        TrackBlock(25, 32, "perc_main", 1.00, 1.00),
        TrackBlock(33, 44, "perc_climax", 1.00, 1.00),
        TrackBlock(45, 48, "perc_main", 0.92, 0.52),
    ),
    "sub_glide": (
        TrackBlock(5, 8, "sub_main", 0.88, 1.00),
        TrackBlock(9, 24, "sub_main", 1.00, 1.00),
        TrackBlock(29, 32, "sub_main", 0.85, 1.00),
        TrackBlock(33, 44, "sub_climax", 1.00, 1.00),
        TrackBlock(45, 48, "sub_main", 0.96, 0.45),
    ),
    "mid_growl": (
        TrackBlock(5, 8, "mid_main", 0.78, 0.96),
        TrackBlock(9, 24, "mid_main", 0.96, 1.00),
        TrackBlock(29, 32, "mid_main", 0.82, 0.98),
        TrackBlock(33, 44, "mid_climax", 1.00, 1.00),
        TrackBlock(45, 48, "mid_main", 0.90, 0.35),
    ),
    "vocal_chops": (
        TrackBlock(1, 8, "vocal_sparse", 0.76, 0.96),
        TrackBlock(9, 24, "vocal_main", 0.96, 1.00),
        TrackBlock(25, 32, "vocal_sparse", 0.90, 1.00),
        TrackBlock(33, 44, "vocal_climax", 1.00, 1.00),
        TrackBlock(45, 48, "vocal_sparse", 0.88, 0.25),
    ),
    "funk_keys": (
        TrackBlock(1, 8, "keys_stabs", 0.82, 0.96),
        TrackBlock(9, 24, "keys_stabs", 0.94, 0.98),
        TrackBlock(29, 32, "keys_swell", 0.92, 1.05),
        TrackBlock(33, 44, "keys_climax", 0.98, 1.00),
        TrackBlock(45, 48, "keys_swell", 0.90, 0.30, lp_sweep=(4200.0, 900.0)),
    ),
}

ARRANGEMENT_GRID_EXTENDED: dict[str, tuple[TrackBlock, ...]] = {
    "drums_carioca": (
        TrackBlock(1, 16, "drums_intro", 0.78, 0.96),
        TrackBlock(17, 32, "drums_main", 0.96, 1.00),
        TrackBlock(33, 64, "drums_main", 1.00, 1.00),
        TrackBlock(65, 80, "drums_intro", 0.92, 0.96),
        TrackBlock(81, 112, "drums_climax", 1.00, 1.00),
        TrackBlock(113, 128, "drums_climax", 1.00, 1.00),
        TrackBlock(129, 144, "drums_outro", 0.96, 0.55, lp_sweep=(13000.0, 2200.0)),
    ),
    "perc_funk": (
        TrackBlock(5, 16, "perc_intro", 0.72, 0.94),
        TrackBlock(17, 32, "perc_main", 0.94, 1.00),
        TrackBlock(33, 64, "perc_main", 1.00, 1.00),
        TrackBlock(65, 80, "perc_main", 1.00, 0.94),
        TrackBlock(81, 112, "perc_climax", 1.00, 1.00),
        TrackBlock(113, 128, "perc_climax", 1.00, 1.00),
        TrackBlock(129, 144, "perc_main", 0.92, 0.35),
    ),
    "sub_glide": (
        TrackBlock(17, 32, "sub_main", 0.92, 1.00),
        TrackBlock(33, 64, "sub_main", 1.00, 1.00),
        TrackBlock(73, 79, "sub_main", 0.80, 0.96),
        TrackBlock(81, 112, "sub_climax", 1.00, 1.00),
        TrackBlock(113, 128, "sub_climax", 1.00, 1.00),
        TrackBlock(129, 140, "sub_main", 0.95, 0.48),
    ),
    "mid_growl": (
        TrackBlock(17, 32, "mid_main", 0.86, 0.98),
        TrackBlock(33, 64, "mid_main", 0.98, 1.00),
        TrackBlock(73, 79, "mid_main", 0.74, 0.94),
        TrackBlock(81, 112, "mid_climax", 1.00, 1.00),
        TrackBlock(113, 128, "mid_climax", 1.00, 1.00),
        TrackBlock(129, 138, "mid_main", 0.88, 0.32),
    ),
    "vocal_chops": (
        TrackBlock(1, 16, "vocal_sparse", 0.72, 0.94),
        TrackBlock(17, 32, "vocal_main", 0.92, 0.98),
        TrackBlock(33, 64, "vocal_main", 0.98, 1.00),
        TrackBlock(65, 80, "vocal_sparse", 0.92, 0.96),
        TrackBlock(81, 112, "vocal_climax", 1.00, 1.00),
        TrackBlock(113, 128, "vocal_climax", 1.00, 1.00),
        TrackBlock(129, 136, "vocal_sparse", 0.86, 0.25),
    ),
    "funk_keys": (
        TrackBlock(1, 16, "keys_stabs", 0.84, 0.96),
        TrackBlock(17, 32, "keys_stabs", 0.92, 0.96),
        TrackBlock(33, 64, "keys_stabs", 0.96, 1.00),
        TrackBlock(69, 80, "keys_swell", 0.95, 1.06),
        TrackBlock(81, 112, "keys_climax", 0.98, 1.00),
        TrackBlock(113, 128, "keys_climax", 1.00, 1.00),
        TrackBlock(129, 136, "keys_swell", 0.85, 0.28, lp_sweep=(4600.0, 950.0)),
    ),
}

# Mixing balance before bus_soft_clip & master glue
TRACK_MIX_GAINS: dict[str, float] = {
    "drums_carioca": 0.96,
    "perc_funk": 0.80,
    "sub_glide": 1.00,
    "mid_growl": 0.88,
    "vocal_chops": 0.84,
    "funk_keys": 0.76,
}


def _sections_for(cfg: VariantConfig) -> tuple[SectionSpec, ...]:
    return SECTIONS_EXTENDED if cfg.variant_key == "extended" else SECTIONS_COMPACT


def _grid_for(cfg: VariantConfig) -> dict[str, tuple[TrackBlock, ...]]:
    return ARRANGEMENT_GRID_EXTENDED if cfg.variant_key == "extended" else ARRANGEMENT_GRID_COMPACT


def _section_for_bar(bar_num: int, cfg: VariantConfig) -> SectionSpec:
    sections = _sections_for(cfg)
    for sec in sections:
        if sec.start_bar <= bar_num <= sec.end_bar:
            return sec
    return sections[-1]


def _telemetry_for(cfg: VariantConfig) -> tuple[list[dict], list[dict], list[dict]]:
    """Return (knob_automations, cutouts, turnarounds) telemetry lists for player.py."""
    if cfg.variant_key == "extended":
        knobs = [
            {"start_bar": 1, "end_bar": 16, "param": "LockState Radio -> Open", "range": "radio -> full"},
            {"start_bar": 65, "end_bar": 68, "param": "PercussionBreakBuilder", "range": "4-bar DJ break"},
            {"start_bar": 69, "end_bar": 79, "param": "Funk Keys Reverb Swell", "range": "24% -> 52% wet"},
            {"start_bar": 80, "end_bar": 80, "param": "Vinyl Tape Stop", "range": "2.0 beats brake"},
            {"start_bar": 129, "end_bar": 144, "param": "DJ Outro LPF Sweep", "range": "13k -> 2.2k Hz"},
        ]
        cutouts = [
            {"start_bar": 31, "end_bar": 32, "kind": "carioca_perc_break_2bar"},
            {"start_bar": 63, "end_bar": 64, "kind": "carioca_perc_break_2bar"},
            {"start_bar": 65, "end_bar": 68, "kind": "carioca_perc_break_4bar"},
            {"start_bar": 127, "end_bar": 128, "kind": "carioca_perc_break_2bar"},
        ]
        turnarounds = [
            {"bar": 32, "kind": "tamborzao_cuica_drop_fill"},
            {"bar": 48, "kind": "effect_beat_repeat_16th"},
            {"bar": 64, "kind": "perc_break_into_dj_spotlight"},
            {"bar": 80, "kind": "effect_tape_stop_2beat"},
            {"bar": 96, "kind": "effect_beat_repeat_16th"},
            {"bar": 128, "kind": "cuica_break_to_outro"},
        ]
    else:
        knobs = [
            {"start_bar": 1, "end_bar": 8, "param": "LockState Radio -> Open", "range": "radio -> full"},
            {"start_bar": 25, "end_bar": 28, "param": "PercussionBreakBuilder", "range": "4-bar DJ break"},
            {"start_bar": 29, "end_bar": 32, "param": "HPF Riser + Keys Swell", "range": "90 -> 620 Hz"},
            {"start_bar": 45, "end_bar": 48, "param": "Warm Outro LPF", "range": "12k -> 2.6k Hz"},
        ]
        if cfg.speed_ratio < 1.0:
            knobs.append(
                {
                    "start_bar": 1,
                    "end_bar": cfg.total_bars,
                    "param": "DJ Turntable Varispeed",
                    "range": f"{cfg.speed_ratio:.2f}x ({cfg.pitch_shift_semitones:+.2f} st) + reverb",
                }
            )
        cutouts = [
            {"start_bar": 25, "end_bar": 28, "kind": "carioca_perc_break_4bar"},
        ]
        turnarounds = [
            {"bar": 24, "kind": "effect_beat_repeat_16th"},
            {"bar": 28, "kind": "tamborzao_cuica_drop_fill"},
            {"bar": 32, "kind": "hpf_riser_to_climax"},
        ]
    return knobs, cutouts, turnarounds


# ---------------------------------------------------------------------------
# Clip Synthesis, Placement & Bus Mixing
# ---------------------------------------------------------------------------


def _build_clip_library(cfg: VariantConfig) -> dict[str, np.ndarray]:
    harmony = build_harmony_track(cfg.total_bars)
    sub_main, mid_main = bass_glide_pair_4bars(cfg, climax=False)
    sub_climax, mid_climax = bass_glide_pair_4bars(cfg, climax=True)
    return {
        "drums_intro": drums_carioca_loop(cfg, bars=4, mode="intro", seed=9101),
        "drums_main": drums_carioca_loop(cfg, bars=4, mode="main", seed=9102),
        "drums_climax": drums_carioca_loop(cfg, bars=4, mode="climax", seed=9103),
        "drums_outro": drums_carioca_loop(cfg, bars=4, mode="outro", seed=9104),
        "perc_intro": perc_funk_loop(cfg, harmony, bars=4, mode="intro", seed=9201),
        "perc_main": perc_funk_loop(cfg, harmony, bars=4, mode="main", seed=9202),
        "perc_climax": perc_funk_loop(cfg, harmony, bars=4, mode="climax", seed=9203),
        "sub_main": sub_main,
        "sub_climax": sub_climax,
        "mid_main": mid_main,
        "mid_climax": mid_climax,
        "vocal_sparse": vocal_chops_loop(cfg, harmony, bars=4, mode="sparse", seed=9301),
        "vocal_main": vocal_chops_loop(cfg, harmony, bars=4, mode="main", seed=9302),
        "vocal_climax": vocal_chops_loop(cfg, harmony, bars=4, mode="climax", seed=9303),
        "keys_stabs": funk_keys_loop(cfg, bars=4, mode="stabs", seed=9401),
        "keys_climax": funk_keys_loop(cfg, bars=4, mode="climax", seed=9402),
        "keys_swell": funk_keys_loop(cfg, bars=4, mode="swell", seed=9403),
    }


def _place_block(
    dest: np.ndarray,
    clip: np.ndarray,
    blk: TrackBlock,
    cfg: VariantConfig,
) -> None:
    """Tile a clip cleanly across blk.start_bar..blk.end_bar on the 132 BPM base grid."""
    s0 = cfg.base_bar_to_sample(blk.start_bar - 1)
    s1 = cfg.base_bar_to_sample(blk.end_bar)
    seg_len = max(0, s1 - s0)
    if seg_len == 0 or clip.shape[0] == 0:
        return

    reps = (seg_len + clip.shape[0] - 1) // clip.shape[0]
    tiled = np.tile(clip, (reps, 1))[:seg_len].copy()

    if blk.lp_sweep is not None:
        tiled = lowpass_sweep(tiled, blk.lp_sweep[0], blk.lp_sweep[1], order=3, sample_rate=SAMPLE_RATE)

    if abs(blk.gain_start - blk.gain_end) > 1e-4:
        gain_env = np.linspace(blk.gain_start, blk.gain_end, seg_len, dtype=np.float32)[:, np.newaxis]
        tiled *= gain_env
    else:
        tiled *= np.float32(blk.gain_start)

    # 8 ms cosine boundary fades avoid seam clicks between consecutive clip blocks
    fade_n = min(seg_len // 8, int(0.008 * SAMPLE_RATE))
    if fade_n > 2:
        ramp = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, fade_n, dtype=np.float32)))
        tiled[:fade_n] *= ramp[:, np.newaxis]
        tiled[-fade_n:] *= ramp[::-1, np.newaxis]

    dest[s0:s1] += tiled


def _apply_beat_repeat_bar(
    tracks: dict[str, np.ndarray],
    bar_num: int,
    cfg: VariantConfig,
    target_names: tuple[str, ...] = ("drums_carioca", "perc_funk", "vocal_chops"),
) -> None:
    """Apply a crisp 16th-note beat-repeat stutter on the final 2 beats of bar_num."""
    b_start = cfg.base_bar_to_sample(bar_num - 1)
    b_end = cfg.base_bar_to_sample(bar_num)
    half_bar = (b_end - b_start) // 2
    r_start = b_start + half_bar
    repeat_len = max(64, cfg.base_samples_per_beat // 2)  # 8th-note funky stutter slice
    for name in target_names:
        seg = tracks[name][r_start:b_end]
        stuttered = effect_beat_repeat(
            seg, repeat_samples=repeat_len, num_repeats=4, filter_rise=True, sample_rate=SAMPLE_RATE
        )
        n_copy = min(seg.shape[0], stuttered.shape[0])
        tracks[name][r_start : r_start + n_copy] = stuttered[:n_copy]


def _apply_tape_stop_bar(
    tracks: dict[str, np.ndarray],
    bar_num: int,
    cfg: VariantConfig,
    stop_beats: float = 2.0,
) -> None:
    """Apply a smooth DJ vinyl tape-stop brake over the final beats of bar_num."""
    b_start = cfg.base_bar_to_sample(bar_num - 1)
    b_end = cfg.base_bar_to_sample(bar_num)
    for name in TRACK_NAMES:
        seg = tracks[name][b_start:b_end]
        if float(np.max(np.abs(seg))) > 1e-5:
            tracks[name][b_start:b_end] = effect_tape_stop(
                seg, stop_beats=stop_beats, bpm=float(cfg.base_bpm), curve=2.1, sample_rate=SAMPLE_RATE
            )


def _apply_structural_fx(
    tracks: dict[str, np.ndarray],
    cfg: VariantConfig,
) -> None:
    """Apply LockState radio intro, PercussionBreakBuilder cutouts, beat repeats & tape stop."""
    harmony = build_harmony_track(cfg.total_bars)
    break_builder = PercussionBreakBuilder(
        cfg.base_samples_per_bar,
        root_hz=freq_of("G4"),
        harmony=harmony,
        fade_ms=12.0,
        seed=5701,
        sample_rate=SAMPLE_RATE,
    )

    # 1) Radio-filtered LockState intro morphing open smoothly
    intro_end_bar = 16 if cfg.variant_key == "extended" else 8
    intro_end_s = cfg.base_bar_to_sample(intro_end_bar)
    state_radio = LockState(
        name="radio_intro",
        track_gains={t: 0.90 for t in TRACK_NAMES},
        lpf_hz=4200.0,
        hpf_hz=180.0,
        reverb_wet=0.14,
        drive=1.18,
        speaker_mode="radio",
    )
    state_open = LockState(
        name="full_bounce",
        track_gains={t: 1.00 for t in TRACK_NAMES},
        lpf_hz=18000.0,
        hpf_hz=25.0,
        reverb_wet=0.0,
        drive=1.00,
        speaker_mode=None,
    )
    # Morph radio speaker coloration onto keys & vocal_chops cleanly during intro
    for layer_name in ("funk_keys", "vocal_chops", "drums_carioca"):
        morphed = apply_state_morph(
            {layer_name: tracks[layer_name]},
            state_radio,
            state_open,
            0,
            intro_end_s,
            curve="cosine",
            bus_tracks=(layer_name,),
            sample_rate=SAMPLE_RATE,
        )
        tracks[layer_name][:intro_end_s] = morphed

    # 2) Automated PercussionBreakBuilder cutouts + DJ transitions
    if cfg.variant_key == "extended":
        # 2-bar pre-drop break Bars 31-32
        break_builder.apply_break(tracks, 31, 32)
        # Bar 48 funky beat-repeat turnaround
        _apply_beat_repeat_bar(tracks, 48, cfg)
        # 2-bar break Bars 63-64 leading into 4-bar DJ percussion spotlight Bars 65-68
        break_builder.apply_break(tracks, 63, 64)
        break_builder.apply_break(tracks, 65, 68, keep_drums_duck=0.14, fill_gain=0.98)
        # Bar 80 vinyl tape-stop brake right before Drop II
        _apply_tape_stop_bar(tracks, 80, cfg, stop_beats=2.0)
        # Bar 96 beat-repeat stutter in Drop II
        _apply_beat_repeat_bar(tracks, 96, cfg)
        # 2-bar carnival break Bars 127-128 into DJ outro
        break_builder.apply_break(tracks, 127, 128)
    else:
        # Bar 24 beat-repeat turnaround into the 4-bar percussion break
        _apply_beat_repeat_bar(tracks, 24, cfg)
        # 4-bar automated PercussionBreakBuilder (Bars 25-28)
        break_builder.apply_break(tracks, 25, 28, keep_drums_duck=0.16, fill_gain=0.96)
        # Bars 29-32 subtle HPF lift on drums/perc right before Drop II slams in
        s_riser = cfg.base_bar_to_sample(28)
        e_riser = cfg.base_bar_to_sample(32)
        n_r = e_riser - s_riser
        hpf_curve = np.geomspace(45.0, 520.0, n_r, dtype=np.float32)
        tracks["drums_carioca"][s_riser:e_riser] = highpass_sweep(
            tracks["drums_carioca"][s_riser:e_riser], hpf_curve, order=2, sample_rate=SAMPLE_RATE
        )


def _build_drive_curve(cfg: VariantConfig) -> np.ndarray:
    """Build smooth per-sample bus_soft_clip drive automation (1.38..1.58) across base grid."""
    curve = np.full(cfg.base_total_samples, 1.44, dtype=np.float32)
    for sec in _sections_for(cfg):
        s0 = cfg.base_bar_to_sample(sec.start_bar - 1)
        s1 = cfg.base_bar_to_sample(sec.end_bar)
        if s1 > s0:
            curve[s0:s1] = np.linspace(sec.drive_range[0], sec.drive_range[1], s1 - s0, dtype=np.float32)
    return curve


def _mix_base_master(  # pylint: disable=too-many-locals
    tracks: dict[str, np.ndarray],
    cfg: VariantConfig,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Sidechain-duck, glue sub_glide + mid_growl via bus_soft_clip & stereo_width_sculpt."""
    # Kick-focused sidechain envelope from drums_carioca (< 150 Hz)
    sc_env = compute_sidechain_envelope(
        tracks["drums_carioca"],
        duck_depth=cfg.sidechain_depth,
        release_ms=cfg.sidechain_release_ms,
        lowpass_hz=150.0,
        sample_rate=SAMPLE_RATE,
    )
    sc_2d = sc_env[:, np.newaxis]
    soft_sc_2d = (0.35 + 0.65 * sc_env)[:, np.newaxis]

    sub_ducked = tracks["sub_glide"] * np.float32(TRACK_MIX_GAINS["sub_glide"]) * sc_2d
    mid_ducked = tracks["mid_growl"] * np.float32(TRACK_MIX_GAINS["mid_growl"]) * sc_2d

    drive_curve = _build_drive_curve(cfg)
    # Core Carioca bass bus: sub_glide + mid_growl through bus_soft_clip + stereo_width_sculpt
    bass_bus_raw = bus_soft_clip(
        sub_ducked,
        mid_ducked,
        sub_gain=1.48,
        mid_gain=0.50,
        drive=drive_curve,
    )
    bass_bus = stereo_width_sculpt(
        bass_bus_raw,
        sub_mono_hz=115.0,
        mid_width=1.20,
        high_width=1.34,
        high_hz=2600.0,
        sample_rate=SAMPLE_RATE,
    )

    drums_bus = (
        tracks["drums_carioca"] * np.float32(TRACK_MIX_GAINS["drums_carioca"])
        + tracks["perc_funk"] * np.float32(TRACK_MIX_GAINS["perc_funk"])
    )
    melodic_bus = (
        tracks["vocal_chops"] * np.float32(TRACK_MIX_GAINS["vocal_chops"]) * soft_sc_2d
        + tracks["funk_keys"] * np.float32(TRACK_MIX_GAINS["funk_keys"]) * sc_2d
    )

    # Subtle overall stereo reverb air on melodic bus (kept tight so groove snaps!)
    melodic_bus = stereo_reverb_swell(
        melodic_bus, wet_curve=0.11, feedback=0.72, damp=0.45, sample_rate=SAMPLE_RATE
    )

    master_raw = drums_bus + bass_bus * np.float32(0.86) + melodic_bus * np.float32(0.92)
    master_sculpted = stereo_width_sculpt(
        master_raw,
        sub_mono_hz=115.0,
        mid_width=1.12,
        high_width=1.26,
        high_hz=2800.0,
        sample_rate=SAMPLE_RATE,
    )
    glued = soft_clip(master_sculpted, drive=1.18)

    # Smooth closing 35 ms master fade-out on base grid
    fade_n = min(glued.shape[0] // 8, int(0.035 * SAMPLE_RATE))
    if fade_n > 2:
        glued[-fade_n:] *= np.linspace(1.0, 0.0, fade_n, dtype=np.float32)[:, np.newaxis]

    # Normalize to -0.8 dBFS (~0.912) for punchy modern phonk loudness
    target_peak = 0.912
    peak = float(np.max(np.abs(glued)))
    norm_scale = target_peak / peak if peak > 1e-9 else 1.0
    return (glued * np.float32(norm_scale)).astype(np.float32), bass_bus.astype(np.float32), norm_scale


def _apply_variant_varispeed(audio: np.ndarray, cfg: VariantConfig, normalize_peak: Optional[float]) -> np.ndarray:
    """Apply linked DJ turntable varispeed + reverb bloom for Slowed / Ultra Slowed variants."""
    if abs(cfg.speed_ratio - 1.0) < 1e-6 and cfg.tail_seconds <= 0.0:
        return audio
    return dj_varispeed_render(
        audio,
        speed_ratio=cfg.speed_ratio,
        reverb_wet=cfg.reverb_wet,
        reverb_feedback=cfg.reverb_feedback,
        reverb_damp=cfg.reverb_damp,
        wobble_depth=cfg.wobble_depth,
        flutter_depth=cfg.flutter_depth,
        tail_seconds=cfg.tail_seconds,
        lowpass_hz=cfg.varispeed_lowpass_hz,
        normalize_peak=normalize_peak,
        sample_rate=SAMPLE_RATE,
    )


# ---------------------------------------------------------------------------
# Arrangement Map & CLI Summary Table
# ---------------------------------------------------------------------------


def build_arrangement_map(cfg: VariantConfig = NORMAL_CONFIG) -> dict:  # pylint: disable=too-many-locals
    """Build full arrangement_map.json telemetry dict for player.py & tests."""
    sections = _sections_for(cfg)
    grid = _grid_for(cfg)
    knobs, cutouts, turnarounds = _telemetry_for(cfg)

    sections_meta = [
        {
            "name": sec.name,
            "start_bar": sec.start_bar,
            "end_bar": sec.end_bar,
            "start_sec": round(cfg.bar_to_seconds(sec.start_bar - 1), 4),
            "end_sec": round(cfg.bar_to_seconds(sec.end_bar), 4),
            "start_time": format_timestamp(cfg.bar_to_seconds(sec.start_bar - 1)),
            "end_time": format_timestamp(cfg.bar_to_seconds(sec.end_bar)),
            "drive_range": list(sec.drive_range),
            "knob_focus": sec.knob_focus,
            "scene_morph": sec.scene_morph,
            "description": sec.description,
        }
        for sec in sections
    ]

    bars_meta: list[dict] = []
    for bar_num in range(1, cfg.total_bars + 1):
        sec = _section_for_bar(bar_num, cfg)
        s0 = cfg.bar_to_sample(bar_num - 1)
        s1 = cfg.bar_to_sample(bar_num)
        t0 = s0 / float(SAMPLE_RATE)
        t1 = s1 / float(SAMPLE_RATE)

        track_states: dict[str, dict] = {}
        for t_name in TRACK_NAMES:
            blk = next((c for c in grid[t_name] if c.start_bar <= bar_num <= c.end_bar), None)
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
                lp_hz: Optional[float] = None
                if blk.lp_sweep is not None:
                    c0, c1 = blk.lp_sweep
                    lp_hz = round(c0 * ((c1 / c0) ** ((idx + 0.5) / float(span))), 1)
                track_states[t_name] = {
                    "active": True,
                    "clip": blk.clip,
                    "gain": round(0.5 * (g0 + g1), 3),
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

    bpm_display = (
        f"{cfg.base_bpm} BPM"
        if abs(cfg.speed_ratio - 1.0) < 1e-6
        else f"{cfg.effective_bpm:.1f} BPM ({cfg.speed_ratio:.2f}x, {cfg.pitch_shift_semitones:+.1f}st)"
    )

    return {
        "track_name": cfg.track_id,
        "title": cfg.title,
        "variant": cfg.variant_key,
        "audio_file": cfg.master_ogg_path.name,
        "unit_label": "BAR",
        "bpm_display": bpm_display,
        "sample_rate": SAMPLE_RATE,
        "bpm": cfg.effective_bpm,
        "base_bpm": cfg.base_bpm,
        "speed_ratio": cfg.speed_ratio,
        "pitch_shift_semitones": cfg.pitch_shift_semitones,
        "beats_per_bar": BEATS_PER_BAR,
        "total_bars": cfg.total_bars,
        "samples_per_beat": cfg.samples_per_beat,
        "samples_per_bar": cfg.samples_per_bar,
        "total_samples": cfg.total_samples,
        "duration_seconds": round(cfg.total_duration_seconds, 4),
        "duration_formatted": format_timestamp(cfg.total_duration_seconds),
        "root_note": ROOT_NOTE,
        "scale": SCALE,
        "tracks": list(TRACK_NAMES),
        "knob_automations": knobs,
        "cutouts": cutouts,
        "turnarounds": turnarounds,
        "sections": sections_meta,
        "bars": bars_meta,
    }


def print_summary_table(arrangement_map: dict) -> None:
    """Print a concise Bar-to-Timestamp summary table to stdout."""
    print()
    print("=" * 108)
    print(
        f"  {arrangement_map['title'].upper()} RENDER COMPLETE  |  "
        f"{arrangement_map['bpm_display']}  |  G Dorian / Minor  |  "
        f"{arrangement_map['total_bars']} Bars ({arrangement_map['duration_formatted']} / "
        f"{arrangement_map['duration_seconds']:.2f}s)"
    )
    print("=" * 108)
    print(f"  {'Bars':<10} {'Time':<13} {'Section':<30} {'Drive':<12} {'Active Tracks'}")
    print("-" * 108)
    bars = arrangement_map["bars"]
    for sec in arrangement_map["sections"]:
        sb, eb = sec["start_bar"], sec["end_bar"]
        active = [
            t
            for t in TRACK_NAMES
            if any(bars[b - 1]["tracks"][t]["active"] for b in range(sb, eb + 1))
        ]
        d0, d1 = sec["drive_range"]
        drive_lbl = f"{d0:.2f}->{d1:.2f}x"
        print(
            f"  {sb:03d}-{eb:03d}    {sec['start_time']}-{sec['end_time']:<7} "
            f"{sec['name']:<30} {drive_lbl:<12} {', '.join(active)}"
        )
    print("=" * 108)
    print()


# ---------------------------------------------------------------------------
# Main Variant Renderer & Stem Exporter
# ---------------------------------------------------------------------------


def _export_stems(  # pylint: disable=too-many-arguments,too-many-positional-arguments
    output_dir: Path,
    tracks: dict[str, np.ndarray],
    bass_bus: np.ndarray,
    norm_scale: float,
    cfg: VariantConfig,
    quiet: bool,
) -> None:
    """Export all 6 individual stems plus combined bus_soft_clip stem_bass.ogg."""
    stem_scale = np.float32(0.56 * norm_scale)
    for t_name in TRACK_NAMES:
        stem_path = output_dir / f"stem_{t_name}.ogg"
        stem_audio = tracks[t_name] * np.float32(TRACK_MIX_GAINS[t_name]) * stem_scale
        stem_audio = _apply_variant_varispeed(stem_audio, cfg, normalize_peak=None)
        if float(np.max(np.abs(stem_audio))) > 0.98:
            stem_audio = soft_clip(stem_audio, drive=1.1) * np.float32(0.95)
        write_ogg(stem_path, stem_audio, sample_rate=SAMPLE_RATE)
        if not quiet:
            print(f"Wrote stem OGG:   {stem_path}")

    bass_stem_path = output_dir / "stem_bass.ogg"
    bass_stem = bass_bus * np.float32(0.92) * stem_scale
    bass_stem = _apply_variant_varispeed(bass_stem, cfg, normalize_peak=None)
    if float(np.max(np.abs(bass_stem))) > 0.98:
        bass_stem = soft_clip(bass_stem, drive=1.1) * np.float32(0.95)
    write_ogg(bass_stem_path, bass_stem, sample_rate=SAMPLE_RATE)
    if not quiet:
        print(f"Wrote stem OGG:   {bass_stem_path}")


def render_variant(  # pylint: disable=too-many-locals
    cfg: VariantConfig,
    output_dir: Path | None = None,
    export_stems: bool = False,
    quiet: bool = False,
) -> dict:
    """Render master.ogg, optional stems (+ stem_bass.ogg), and arrangement_map.json."""
    target_dir = output_dir if output_dir is not None else cfg.output_dir
    target_dir.mkdir(parents=True, exist_ok=True)

    if not quiet:
        print(
            f"Rendering {cfg.title} ({cfg.total_bars} bars, "
            f"{cfg.total_duration_seconds:.2f}s / {format_timestamp(cfg.total_duration_seconds)})..."
        )
    clip_lib = _build_clip_library(cfg)
    grid = _grid_for(cfg)
    tracks: dict[str, np.ndarray] = {
        name: make_stereo_buffer(cfg.base_total_samples) for name in TRACK_NAMES
    }

    for t_name, blocks in grid.items():
        for blk in blocks:
            _place_block(tracks[t_name], clip_lib[blk.clip], blk, cfg)

    _apply_structural_fx(tracks, cfg)
    base_master, bass_bus, norm_scale = _mix_base_master(tracks, cfg)
    master = _apply_variant_varispeed(base_master, cfg, normalize_peak=0.912)

    master_path = target_dir / "master.ogg"
    write_ogg(master_path, master, sample_rate=SAMPLE_RATE)
    if not quiet:
        print(f"Wrote master OGG: {master_path}")

    if export_stems:
        _export_stems(target_dir, tracks, bass_bus, norm_scale, cfg, quiet=quiet)

    arr_map = build_arrangement_map(cfg)
    map_path = target_dir / "arrangement_map.json"
    map_path.write_text(json.dumps(arr_map, indent=2) + "\n", encoding="utf-8")
    if not quiet:
        print(f"Wrote map JSON:   {map_path}")
        print_summary_table(arr_map)

    return arr_map


def render_track(
    output_dir: Path | None = None,
    export_stems: bool = False,
    quiet: bool = False,
) -> dict:
    """Render the Normal 48-bar (132 BPM, 87.27s) Carioca Bounce variant."""
    return render_variant(
        NORMAL_CONFIG, output_dir=output_dir, export_stems=export_stems, quiet=quiet
    )


def _cli_main() -> None:
    parser = argparse.ArgumentParser(description="Render a Carioca Bounce variant.")
    parser.add_argument(
        "--variant",
        choices=tuple(VARIANTS.keys()),
        default="carioca_bounce",
    )
    parser.add_argument("--stems", action="store_true")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()
    render_variant(VARIANTS[args.variant], export_stems=args.stems, quiet=args.quiet)


if __name__ == "__main__":
    _cli_main()

__all__ = [
    "ARRANGEMENT_GRID_COMPACT",
    "ARRANGEMENT_GRID_EXTENDED",
    "EXTENDED_CONFIG",
    "NORMAL_CONFIG",
    "SECTIONS_COMPACT",
    "SECTIONS_EXTENDED",
    "SLOWED_CONFIG",
    "SectionSpec",
    "TRACK_MIX_GAINS",
    "TrackBlock",
    "ULTRA_SLOWED_CONFIG",
    "build_arrangement_map",
    "print_summary_table",
    "render_track",
    "render_variant",
]
