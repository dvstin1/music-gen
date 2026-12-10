# SPDX-License-Identifier: CC-BY-SA-4.0
# Copyright 2026 Dustin Massop
"""Thunder Surge shared renderer for Normal, Slowed & Ultra Slowed Agro Phonk variants."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Optional

import numpy as np

from audio_io import write_ogg
from groovebox import (
    AccentFlangerDriveMacro,
    LockState,
    PumpTarget,
    SidechainPumpMatrix,
    apply_state_morph,
)
from synth import (
    bus_soft_clip,
    dj_varispeed_render,
    effect_beat_repeat,
    effect_tape_stop,
    highpass_sweep,
    lowpass_sweep,
    make_stereo_buffer,
    soft_clip,
    stereo_width_sculpt,
)
from tracks.thunder_surge.config import (
    BEATS_PER_BAR,
    MASTER_PEAK_DBFS,
    MASTER_PEAK_LINEAR,
    NORMAL_CONFIG,
    ROOT_NOTE,
    SAMPLE_RATE,
    SCALE,
    SLOWED_CONFIG,
    TRACK_NAMES,
    ULTRA_SLOWED_CONFIG,
    VARIANTS,
    VariantConfig,
    format_timestamp,
)
from tracks.thunder_surge.patterns import (
    build_bass_cutouts_for_section,
    dark_choir_synth_loop,
    drums_agro_block,
    melody_and_cowbell_pair_loop,
    perc_industrial_loop,
    render_sub_and_reese_block,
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
# 52-Bar High-Energy Agro Phonk Structure (86.67s @ 144 BPM)
# ---------------------------------------------------------------------------

SECTIONS: tuple[SectionSpec, ...] = (
    SectionSpec(
        "Storm Front Surge",
        1,
        8,
        (1.38, 1.40),
        "Radio LockState -> Bar 5 Anchor",
        "radio_launch -> surge_lock",
        "Radio-filtered carrying melody & steady 8th hats morphing into Bar 5 kick/sub anchor",
    ),
    SectionSpec(
        "High-Voltage Drop I",
        9,
        24,
        (1.40, 1.43),
        "Carrying Lead + Cowbell Pockets + Chorus I",
        "drop_one -> chorus_one",
        "Steady Beat 1/3 kick & 2/4 snare groove, D Phrygian lead, sparse cowbell & Chorus I",
    ),
    SectionSpec(
        "Eye of the Squall — Half-Time Tension",
        25,
        32,
        (1.38, 1.41),
        "Bass Dropout + Singing Lead + Turnaround Roll",
        "halftime_eye -> riser_surge",
        "Stripped bass dropout spotlighting the carrying melody, half-time snare & Bar 32 riser",
    ),
    SectionSpec(
        "Overload Drop II",
        33,
        48,
        (1.42, 1.45),
        "1.45x Punch Drive + Octave Lead + Chorus II",
        "overload_peak -> chorus_two",
        "Clean punchy 1.45x bus clip, octave-lifted carrying lead, turnaround rolls & Chorus II",
    ),
    SectionSpec(
        "Dissipating Surge Outro",
        49,
        52,
        (1.41, 1.38),
        "High-Impact Cadence -> Vinyl Halt",
        "outro_cadence -> tape_stop",
        "Final 4-bar high-impact cadence closing with Bar 52 effect_tape_stop vinyl halt",
    ),
)

# Declarative arrangement grid across all 7 tracks (1-based inclusive bar spans)
ARRANGEMENT_GRID: dict[str, tuple[TrackBlock, ...]] = {
    "drums_agro": (
        TrackBlock(1, 8, "drums_intro", 0.90, 1.00),
        TrackBlock(9, 24, "drums_drop1", 1.00, 1.02),
        TrackBlock(25, 32, "drums_halftime", 0.94, 1.02),
        TrackBlock(33, 48, "drums_drop2", 1.02, 1.05),
        TrackBlock(49, 52, "drums_outro", 1.00, 0.92),
    ),
    "perc_industrial": (
        TrackBlock(5, 8, "perc_main", 0.72, 0.88),
        TrackBlock(9, 24, "perc_main", 0.88, 0.92),
        TrackBlock(25, 32, "perc_main", 0.64, 0.84),
        TrackBlock(33, 48, "perc_intense", 0.92, 0.98),
        TrackBlock(49, 52, "perc_main", 0.88, 0.78),
    ),
    "sub_bass": (
        TrackBlock(5, 8, "sub_intro", 0.96, 1.02),
        TrackBlock(9, 24, "sub_drop1", 1.02, 1.05),
        # Bars 25-32: Complete stripped bass dropout in Eye of the Squall!
        TrackBlock(33, 48, "sub_drop2", 1.06, 1.10),
        TrackBlock(49, 52, "sub_outro", 1.02, 0.92),
    ),
    "reese_mid": (
        TrackBlock(5, 8, "reese_intro", 0.86, 0.96),
        TrackBlock(9, 24, "reese_drop1", 0.96, 1.00),
        # Bars 25-32: Complete stripped Reese dropout in Eye of the Squall!
        TrackBlock(33, 48, "reese_drop2", 1.02, 1.08),
        TrackBlock(49, 52, "reese_outro", 0.96, 0.86),
    ),
    "lead_melody": (
        TrackBlock(1, 8, "lead_intro", 0.84, 0.98),
        TrackBlock(9, 24, "lead_drop1", 1.00, 1.04),
        TrackBlock(25, 32, "lead_eye", 0.92, 1.02, lp_sweep=(1800.0, 3500.0)),
        TrackBlock(33, 48, "lead_drop2", 1.04, 1.08),
        TrackBlock(49, 52, "lead_outro", 0.98, 0.88),
    ),
    "cowbell_lead": (
        TrackBlock(1, 8, "cowbell_intro", 0.74, 0.86),
        TrackBlock(9, 24, "cowbell_drop1", 0.86, 0.92),
        TrackBlock(25, 32, "cowbell_eye", 0.72, 0.88, lp_sweep=(1600.0, 7200.0)),
        TrackBlock(33, 48, "cowbell_drop2", 0.92, 0.98),
        TrackBlock(49, 52, "cowbell_outro", 0.88, 0.78),
    ),
    "dark_choir_synth": (
        TrackBlock(1, 8, "choir_bed", 0.60, 0.82),
        TrackBlock(9, 20, "choir_drop", 0.80, 0.88),
        TrackBlock(21, 24, "choir_chorus", 0.96, 1.02),
        TrackBlock(25, 32, "choir_bed", 0.82, 0.94),
        TrackBlock(33, 44, "choir_drop", 0.88, 0.96),
        TrackBlock(45, 48, "choir_chorus", 1.00, 1.06),
        TrackBlock(49, 52, "choir_bed", 0.86, 0.72),
    ),
}

TRACK_MIX_GAINS: dict[str, float] = {
    "drums_agro": 1.02,
    "perc_industrial": 0.44,
    "sub_bass": 1.06,
    "reese_mid": 0.76,
    "lead_melody": 0.86,
    "cowbell_lead": 0.64,
    "dark_choir_synth": 0.58,
}


def _section_for_bar(bar_num: int) -> SectionSpec:
    for sec in SECTIONS:
        if sec.start_bar <= bar_num <= sec.end_bar:
            return sec
    return SECTIONS[-1]


def _build_macro_specs(
    cfg: VariantConfig,
) -> tuple[tuple[int, int, str, AccentFlangerDriveMacro], ...]:
    """Create the tempo-synced AccentFlangerDriveMacro performance FX spans."""
    spb = cfg.base_samples_per_bar
    macro_drop1 = AccentFlangerDriveMacro(
        spb,
        rate_schedule=((4.0, "1/4"), (4.0, "1/8"), (4.0, "1/16")),
        lfo_shape="triangle",
        flanger_base_ms=1.8,
        flanger_depth_ms=4.8,
        flanger_feedback=0.46,
        flanger_mix=0.58,
        bp_low_hz=360.0,
        bp_high_hz=4200.0,
        bp_mix=0.38,
        drive_start=1.8,
        drive_end=4.6,
        drive_curve="exp",
        stutter_division="1/16",
        stutter_bars=(7,),  # Bar 16 turnaround
        stutter_reverse=False,
        seed=8701,
        sample_rate=SAMPLE_RATE,
    )
    macro_drop2 = AccentFlangerDriveMacro(
        spb,
        rate_schedule=((4.0, "1/8"), (4.0, "1/16"), (4.0, "1/32")),
        lfo_shape="saw_down",
        flanger_base_ms=1.6,
        flanger_depth_ms=5.4,
        flanger_feedback=0.52,
        flanger_mix=0.64,
        bp_low_hz=420.0,
        bp_high_hz=5200.0,
        bp_mix=0.42,
        drive_start=2.4,
        drive_end=5.8,
        drive_curve="exp",
        stutter_division="1/32",
        stutter_bars=(11,),  # Bar 44 turnaround
        stutter_reverse=True,
        seed=8702,
        sample_rate=SAMPLE_RATE,
    )
    return (
        (9, 20, "Drop I Comb-Flange & Drive Macro", macro_drop1),
        (33, 44, "Overload Drop II Max Comb-Flange Macro", macro_drop2),
    )


def _render_base_stems(  # pylint: disable=too-many-locals
    cfg: VariantConfig,
) -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray]:
    """Render all 6 base 144 BPM stems plus kick/snare triggers before varispeed."""
    total = cfg.base_total_samples
    tracks: dict[str, np.ndarray] = {name: make_stereo_buffer(total) for name in TRACK_NAMES}
    kick_trig = make_stereo_buffer(total)
    snare_trig = make_stereo_buffer(total)

    # 1) Drums + separate kick & snare triggers
    drum_blocks = (
        (1, 8, "intro", 8101),
        (9, 24, "drop1", 8111),
        (25, 32, "halftime", 8121),
        (33, 48, "drop2", 8131),
        (49, 52, "outro", 8141),
    )
    for sb, eb, d_mode, d_seed in drum_blocks:
        n_b = eb - sb + 1
        s0 = cfg.base_bar_to_sample(sb - 1)
        s1 = cfg.base_bar_to_sample(eb)
        d_buf, k_buf, s_buf = drums_agro_block(n_b, mode=d_mode, bar_offset=sb - 1, seed=d_seed)
        tracks["drums_agro"][s0:s1] = d_buf
        kick_trig[s0:s1] = k_buf
        snare_trig[s0:s1] = s_buf

    # 2) Industrial percussion
    perc_main_4 = perc_industrial_loop(4, intense=False, seed=8201)
    perc_hot_4 = perc_industrial_loop(4, intense=True, seed=8211)
    for blk in ARRANGEMENT_GRID["perc_industrial"]:
        _place_tiled(
            tracks["perc_industrial"],
            perc_hot_4 if blk.clip == "perc_intense" else perc_main_4,
            blk,
            cfg,
        )

    # 3 & 4) Mono <115 Hz sub_bass + saturated 120-700 Hz reese_mid (Bars 25-32 stay exact 0.0)
    bass_spans = (
        (5, 8, 4.4, False, 8301),
        (9, 24, 5.1, False, 8311),
        (33, 48, 5.8, True, 8321),
        (49, 52, 5.2, False, 8331),
    )
    for sb, eb, drv, is_climax, b_seed in bass_spans:
        n_b = eb - sb + 1
        s0 = cfg.base_bar_to_sample(sb - 1)
        s1 = cfg.base_bar_to_sample(eb)
        sub_b, reese_b, _ = render_sub_and_reese_block(
            n_b, drive=drv, climax=is_climax, section_start_bar=sb, seed=b_seed
        )
        tracks["sub_bass"][s0:s1] = sub_b
        tracks["reese_mid"][s0:s1] = reese_b

    # 5 & 6) Carrying D Phrygian lead_melody + non-overlapping sparse cowbell_lead counter-stabs
    pair_intro = melody_and_cowbell_pair_loop(
        4, octave_lift=False, cowbell_drive=4.6, phaser_warp=False, seed=8401
    )
    pair_drop1 = melody_and_cowbell_pair_loop(
        4, octave_lift=False, cowbell_drive=5.0, phaser_warp=True, seed=8411
    )
    pair_eye = melody_and_cowbell_pair_loop(
        4, octave_lift=False, cowbell_drive=4.4, phaser_warp=True, seed=8421
    )
    pair_drop2 = melody_and_cowbell_pair_loop(
        4, octave_lift=True, cowbell_drive=5.3, phaser_warp=True, seed=8431
    )
    pair_outro = melody_and_cowbell_pair_loop(
        4, octave_lift=False, cowbell_drive=4.8, phaser_warp=False, seed=8441
    )
    lead_clips: dict[str, np.ndarray] = {
        "lead_intro": pair_intro[0],
        "lead_drop1": pair_drop1[0],
        "lead_eye": pair_eye[0],
        "lead_drop2": pair_drop2[0],
        "lead_outro": pair_outro[0],
    }
    cb_clips: dict[str, np.ndarray] = {
        "cowbell_intro": pair_intro[1],
        "cowbell_drop1": pair_drop1[1],
        "cowbell_eye": pair_eye[1],
        "cowbell_drop2": pair_drop2[1],
        "cowbell_outro": pair_outro[1],
    }
    for blk in ARRANGEMENT_GRID["lead_melody"]:
        _place_tiled(tracks["lead_melody"], lead_clips[blk.clip], blk, cfg)
    for blk in ARRANGEMENT_GRID["cowbell_lead"]:
        _place_tiled(tracks["cowbell_lead"], cb_clips[blk.clip], blk, cfg)

    # 6) Dark choir / brass chop synth (+4 st chorus hooks on Bars 21-24 and 45-48)
    choir_clips: dict[str, np.ndarray] = {
        "choir_bed": dark_choir_synth_loop(
            4, include_chorus_hook=False, formant_sweep=False, seed=8501
        ),
        "choir_drop": dark_choir_synth_loop(
            4, include_chorus_hook=False, formant_sweep=True, seed=8511
        ),
        "choir_chorus": dark_choir_synth_loop(
            4, include_chorus_hook=True, formant_sweep=True, seed=8521
        ),
    }
    for blk in ARRANGEMENT_GRID["dark_choir_synth"]:
        _place_tiled(tracks["dark_choir_synth"], choir_clips[blk.clip], blk, cfg)

    return tracks, kick_trig, snare_trig


def _place_tiled(
    dest: np.ndarray,
    clip: np.ndarray,
    blk: TrackBlock,
    cfg: VariantConfig,
) -> None:
    """Tile a loop clip into dest over blk's exact bar span with gain ramp & optional LPF sweep."""
    s0 = cfg.base_bar_to_sample(blk.start_bar - 1)
    s1 = cfg.base_bar_to_sample(blk.end_bar)
    span = s1 - s0
    if span <= 0:
        return
    reps = (span + clip.shape[0] - 1) // clip.shape[0]
    seg = np.tile(clip, (reps, 1))[:span].copy()
    if blk.lp_sweep is not None:
        seg = lowpass_sweep(seg, blk.lp_sweep[0], blk.lp_sweep[1], order=3, sample_rate=SAMPLE_RATE)
    if abs(blk.gain_start - blk.gain_end) > 1e-4 or abs(blk.gain_start - 1.0) > 1e-4:
        env = np.linspace(blk.gain_start, blk.gain_end, span, dtype=np.float32)[:, np.newaxis]
        seg *= env
    dest[s0:s1] += seg.astype(np.float32)


def _apply_structural_fx(  # pylint: disable=too-many-locals
    tracks: dict[str, np.ndarray],
    cfg: VariantConfig,
) -> None:
    """Apply LockState radio intro, AccentFlangerDriveMacro, beat-repeats, HPF riser & tape stop."""
    spb = cfg.base_samples_per_bar

    # 1) Storm Front Surge (Bars 1-4): Radio-filtered LockState launch morphing into Bar 5 slam
    radio_state = LockState(
        name="radio_launch",
        track_gains={
            "drums_agro": 0.90,
            "lead_melody": 1.02,
            "cowbell_lead": 0.96,
            "dark_choir_synth": 0.78,
        },
        lpf_hz=4200.0,
        hpf_hz=320.0,
        drive=1.45,
        speaker_mode="radio",
    )
    open_state = LockState(
        name="surge_open",
        track_gains={
            "drums_agro": 1.00,
            "lead_melody": 1.00,
            "cowbell_lead": 1.00,
            "dark_choir_synth": 0.90,
        },
        lpf_hz=17500.0,
        hpf_hz=32.0,
        drive=1.18,
        speaker_mode=None,
    )
    s_intro_end = cfg.base_bar_to_sample(4)
    for t_name in ("drums_agro", "lead_melody", "cowbell_lead", "dark_choir_synth"):
        morphed = apply_state_morph(
            {t_name: tracks[t_name]},
            radio_state,
            open_state,
            0,
            s_intro_end,
            curve="exp",
            sample_rate=SAMPLE_RATE,
        )
        tracks[t_name][:s_intro_end] = morphed

    # 2) Exaggerated AccentFlangerDriveMacro sweeps on cowbell_lead & dark_choir_synth
    #    (keep carrying lead_melody clean & singing above the swirl!)
    for sb, eb, _label, macro in _build_macro_specs(cfg):
        m0 = cfg.base_bar_to_sample(sb - 1)
        m1 = cfg.base_bar_to_sample(eb)
        tracks["cowbell_lead"][m0:m1] = macro.apply(tracks["cowbell_lead"][m0:m1], wet=0.60)
        tracks["dark_choir_synth"][m0:m1] = macro.apply(tracks["dark_choir_synth"][m0:m1], wet=0.48)

    # 3) Bar 16, Bar 32, Bar 44 exaggerated 1/16th & 1/32nd effect_beat_repeat turnarounds
    for bar_num, div_n, target_tracks in (
        (16, 16, ("drums_agro", "cowbell_lead", "dark_choir_synth")),
        (
            32,
            32,
            ("drums_agro", "perc_industrial", "lead_melody", "cowbell_lead", "dark_choir_synth"),
        ),
        (44, 32, ("drums_agro", "cowbell_lead", "dark_choir_synth")),
    ):
        b0 = cfg.base_bar_to_sample(bar_num - 1)
        b1 = cfg.base_bar_to_sample(bar_num)
        half_off = (b1 - b0) // 2
        rep_len = max(64, spb // div_n)
        n_reps = max(2, ((b1 - b0) - half_off) // rep_len)
        for t_name in target_tracks:
            seg = tracks[t_name][b0:b1]
            stut = effect_beat_repeat(
                seg[half_off : half_off + rep_len],
                repeat_samples=rep_len,
                num_repeats=n_reps,
                filter_rise=True,
                sample_rate=SAMPLE_RATE,
            )
            copy_n = min((b1 - b0) - half_off, stut.shape[0])
            tracks[t_name][b0 + half_off : b0 + half_off + copy_n] = stut[:copy_n]

    # 4) Bar 31-32 Eye of the Squall highpass_sweep riser before Overload Drop II (Bar 33)
    r0 = cfg.base_bar_to_sample(30)
    r1 = cfg.base_bar_to_sample(32)
    r_len = r1 - r0
    hp_curve = (65.0 * ((1900.0 / 65.0) ** np.linspace(0.0, 1.0, r_len, dtype=np.float64))).astype(
        np.float32
    )
    for t_name in (
        "drums_agro",
        "perc_industrial",
        "lead_melody",
        "cowbell_lead",
        "dark_choir_synth",
    ):
        tracks[t_name][r0:r1] = highpass_sweep(
            tracks[t_name][r0:r1], hp_curve, order=3, sample_rate=SAMPLE_RATE
        )

    # 5) Bar 52 Dissipating Surge Outro vinyl tape stop halt
    o0 = cfg.base_bar_to_sample(50)
    o1 = cfg.base_bar_to_sample(52)
    for t_name in TRACK_NAMES:
        tracks[t_name][o0:o1] = effect_tape_stop(
            tracks[t_name][o0:o1],
            stop_beats=2.5,
            bpm=float(cfg.base_bpm),
            curve=2.2,
            sample_rate=SAMPLE_RATE,
        )


def _mix_base_master(  # pylint: disable=too-many-locals
    tracks: dict[str, np.ndarray],
    kick_trig: np.ndarray,
    snare_trig: np.ndarray,
    cfg: VariantConfig,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Apply SidechainPumpMatrix, sub-driven bus_soft_clip saturation, and stereo_width_sculpt."""
    total = cfg.base_total_samples

    # 1) Multi-band / multi-stem SidechainPumpMatrix triggered by combined kick + snare
    pump_matrix = SidechainPumpMatrix(
        targets=(
            PumpTarget(
                "reese_mid",
                depth=0.78,
                release_ms=95.0,
                slope=1.15,
                band_mode="mid_high",
                crossover_hz=120.0,
            ),
            PumpTarget(
                "sub_bass",
                depth=0.55,
                release_ms=72.0,
                slope=0.85,
                band_mode="sub_only",
                crossover_hz=118.0,
                trigger_lowpass_hz=160.0,
            ),
            PumpTarget(
                "lead_melody",
                depth=0.34,
                release_ms=82.0,
                slope=0.95,
                band_mode="full",
            ),
            PumpTarget(
                "cowbell_lead",
                depth=0.38,
                release_ms=88.0,
                slope=1.0,
                band_mode="full",
            ),
            PumpTarget(
                "dark_choir_synth",
                depth=0.44,
                release_ms=115.0,
                slope=1.1,
                band_mode="full",
            ),
        ),
        kick_weight=1.0,
        snare_weight=0.68,
        sample_rate=SAMPLE_RATE,
    )
    pumped, _ = pump_matrix.process_stems(tracks, kick_trig, snare_trig)

    # Guarantee exact zero silence across Bars 25-32 Eye of the Squall bass dropout
    drop_s0 = cfg.base_bar_to_sample(24)
    drop_s1 = cfg.base_bar_to_sample(32)
    pumped["sub_bass"][drop_s0:drop_s1] = 0.0
    pumped["reese_mid"][drop_s0:drop_s1] = 0.0

    # 2) Build per-sample master drive curve (dialed back to 1.38 -> 1.45 for punchy negative space)
    drive_curve = np.full(total, 1.40, dtype=np.float32)
    for sec in SECTIONS:
        s0 = cfg.base_bar_to_sample(sec.start_bar - 1)
        s1 = cfg.base_bar_to_sample(sec.end_bar)
        drive_curve[s0:s1] = np.linspace(
            sec.drive_range[0], sec.drive_range[1], s1 - s0, dtype=np.float32
        )

    # 3) Combined bass bus (sub_bass + reese_mid -> bus_soft_clip + stereo_width_sculpt)
    sub_scaled = pumped["sub_bass"] * np.float32(TRACK_MIX_GAINS["sub_bass"])
    reese_scaled = pumped["reese_mid"] * np.float32(TRACK_MIX_GAINS["reese_mid"])
    bass_bus = bus_soft_clip(
        sub_scaled,
        reese_scaled,
        sub_gain=1.42,
        mid_gain=0.52,
        drive=drive_curve,
    )
    bass_bus = stereo_width_sculpt(
        bass_bus,
        sub_mono_hz=115.0,
        mid_width=1.20,
        high_width=1.32,
        high_hz=2600.0,
        sample_rate=SAMPLE_RATE,
    )

    # 4) Mids + highs bus driven against mono sub via disciplined bus_soft_clip (drive 1.38..1.45)
    mids_and_highs = (
        pumped["drums_agro"] * np.float32(TRACK_MIX_GAINS["drums_agro"])
        + pumped["perc_industrial"] * np.float32(TRACK_MIX_GAINS["perc_industrial"])
        + reese_scaled
        + pumped["lead_melody"] * np.float32(TRACK_MIX_GAINS["lead_melody"])
        + pumped["cowbell_lead"] * np.float32(TRACK_MIX_GAINS["cowbell_lead"])
        + pumped["dark_choir_synth"] * np.float32(TRACK_MIX_GAINS["dark_choir_synth"])
    )
    master_raw = bus_soft_clip(
        sub_scaled,
        mids_and_highs,
        sub_gain=1.42,
        mid_gain=0.54,
        drive=drive_curve,
    )
    master_sculpted = stereo_width_sculpt(
        master_raw,
        sub_mono_hz=115.0,
        mid_width=1.18,
        high_width=1.34,
        high_hz=2800.0,
        sample_rate=SAMPLE_RATE,
    )

    peak = float(np.max(np.abs(master_sculpted)))
    norm_scale = MASTER_PEAK_LINEAR / max(1e-6, peak)
    master = (master_sculpted * np.float32(norm_scale)).astype(np.float32)
    return master, bass_bus.astype(np.float32), norm_scale


def _apply_variant_varispeed(
    audio: np.ndarray,
    cfg: VariantConfig,
    *,
    normalize_peak: Optional[float] = None,
) -> np.ndarray:
    """Apply DJ varispeed resampling + reverb/wobble/tail for Slowed & Ultra Slowed variants."""
    if abs(cfg.speed_ratio - 1.0) < 1e-6 and cfg.tail_seconds <= 0.0:
        if normalize_peak is not None:
            peak = float(np.max(np.abs(audio)))
            if peak > 1e-6:
                return (audio * np.float32(normalize_peak / peak)).astype(np.float32)
        return audio.astype(np.float32)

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


def build_arrangement_map(cfg: VariantConfig = NORMAL_CONFIG) -> dict:  # pylint: disable=too-many-locals
    """Build arrangement_map.json telemetry including varispeed_ratio, macros, cutouts & bars."""
    # Knob automations including AccentFlangerDriveMacro.render_automation() telemetry
    knobs: list[dict] = [
        {
            "start_bar": 1,
            "end_bar": 4,
            "start_sec": round(cfg.bar_to_seconds(0), 4),
            "end_sec": round(cfg.bar_to_seconds(4), 4),
            "track": "master",
            "param": "lock_state",
            "label": "Radio Launch -> Surge Open",
            "from_val": "radio",
            "to_val": "open",
        },
        {
            "start_bar": 31,
            "end_bar": 32,
            "start_sec": round(cfg.bar_to_seconds(30), 4),
            "end_sec": round(cfg.bar_to_seconds(32), 4),
            "track": "master",
            "param": "hpf_hz",
            "label": "Pre-Drop II HPF Riser",
            "from_val": "65 Hz",
            "to_val": "1900 Hz",
        },
    ]
    for sb, eb, lbl, macro in _build_macro_specs(cfg):
        span_samples = (eb - sb + 1) * cfg.base_samples_per_bar
        auto = macro.render_automation(
            span_samples,
            start_bar=sb,
            start_sec=cfg.bar_to_seconds(sb - 1),
            label=lbl,
            track="cowbell_lead",
        )
        auto["end_sec"] = round(cfg.bar_to_seconds(eb), 4)
        knobs.append(auto)

    # Cutouts: Eye of the Squall 8-bar bass dropout + pre-impact Reese micro-cutouts
    cutouts: list[dict] = [
        {
            "bar": 25,
            "end_bar": 32,
            "start_sec": round(cfg.bar_to_seconds(24), 4),
            "end_sec": round(cfg.bar_to_seconds(32), 4),
            "kind": "bass_dropout",
            "label": "Eye of the Squall 8-Bar Bass Dropout",
        }
    ]
    for sec_sb, sec_len in ((9, 16), (33, 16)):
        for c0, c1 in build_bass_cutouts_for_section(sec_sb, sec_len):
            t0 = (c0 / float(cfg.speed_ratio)) / float(SAMPLE_RATE)
            t1 = (c1 / float(cfg.speed_ratio)) / float(SAMPLE_RATE)
            bar_n = min(cfg.total_bars, (c0 // cfg.base_samples_per_bar) + 1)
            cutouts.append(
                {
                    "bar": bar_n,
                    "start_sec": round(t0, 4),
                    "end_sec": round(t1, 4),
                    "duration_ms": round((t1 - t0) * 1000.0, 1),
                    "kind": "micro_cutout",
                    "label": f"Bar {bar_n} Pre-Impact Cutout",
                }
            )

    turnarounds: list[dict] = [
        {
            "bar": 16,
            "start_sec": round(cfg.bar_to_seconds(15), 4),
            "end_sec": round(cfg.bar_to_seconds(16), 4),
            "label": "Bar 16 1/16 Beat-Repeat Turnaround",
        },
        {
            "bar": 32,
            "start_sec": round(cfg.bar_to_seconds(31), 4),
            "end_sec": round(cfg.bar_to_seconds(32), 4),
            "label": "Bar 32 1/32 Beat-Repeat + HPF Riser",
        },
        {
            "bar": 44,
            "start_sec": round(cfg.bar_to_seconds(43), 4),
            "end_sec": round(cfg.bar_to_seconds(44), 4),
            "label": "Bar 44 1/32 Reverse Stutter -> Chorus II",
        },
        {
            "bar": 52,
            "start_sec": round(cfg.bar_to_seconds(51), 4),
            "end_sec": round(cfg.bar_to_seconds(52), 4),
            "label": "Bar 52 Vinyl Tape-Stop Halt",
        },
    ]

    sections_meta = [
        {
            "name": sec.name,
            "start_bar": sec.start_bar,
            "end_bar": sec.end_bar,
            "start_sample": cfg.bar_to_sample(sec.start_bar - 1),
            "end_sample": cfg.bar_to_sample(sec.end_bar),
            "start_sec": round(cfg.bar_to_seconds(sec.start_bar - 1), 4),
            "end_sec": round(cfg.bar_to_seconds(sec.end_bar), 4),
            "start_time": format_timestamp(cfg.bar_to_seconds(sec.start_bar - 1)),
            "end_time": format_timestamp(cfg.bar_to_seconds(sec.end_bar)),
            "drive_range": list(sec.drive_range),
            "knob_focus": sec.knob_focus,
            "scene_morph": sec.scene_morph,
            "description": sec.description,
        }
        for sec in SECTIONS
    ]

    bars_meta: list[dict] = []
    for bar_num in range(1, cfg.total_bars + 1):
        sec = _section_for_bar(bar_num)
        s0 = cfg.bar_to_sample(bar_num - 1)
        s1 = cfg.bar_to_sample(bar_num)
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
        else (
            f"{cfg.effective_bpm:.1f} BPM "
            f"({cfg.speed_ratio:.2f}x, {cfg.pitch_shift_semitones:+.2f}st)"
        )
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
        "varispeed_ratio": cfg.speed_ratio,
        "pitch_shift_semitones": cfg.pitch_shift_semitones,
        "master_peak_dbfs": MASTER_PEAK_DBFS,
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
    print("=" * 110)
    print(
        f"  {arrangement_map['title'].upper()} RENDER COMPLETE  |  "
        f"{arrangement_map['bpm_display']}  |  D Phrygian  |  "
        f"{arrangement_map['total_bars']} Bars ({arrangement_map['duration_formatted']} / "
        f"{arrangement_map['duration_seconds']:.2f}s)"
    )
    print("=" * 110)
    print(f"  {'Bars':<10} {'Time':<13} {'Section':<38} {'Drive':<12} {'Active Tracks'}")
    print("-" * 110)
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
            f"{sec['name']:<38} {drive_lbl:<12} {', '.join(active)}"
        )
    print("=" * 110)
    print()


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
            f"{cfg.total_duration_seconds:.2f}s / "
            f"{format_timestamp(cfg.total_duration_seconds)})..."
        )
    tracks, kick_trig, snare_trig = _render_base_stems(cfg)
    _apply_structural_fx(tracks, cfg)
    base_master, bass_bus, norm_scale = _mix_base_master(tracks, kick_trig, snare_trig, cfg)
    master = _apply_variant_varispeed(base_master, cfg, normalize_peak=MASTER_PEAK_LINEAR)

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
    """Render the Normal 52-bar (144 BPM, 86.67s) Thunder Surge variant."""
    return render_variant(
        NORMAL_CONFIG, output_dir=output_dir, export_stems=export_stems, quiet=quiet
    )


def _cli_main() -> None:
    parser = argparse.ArgumentParser(description="Render a Thunder Surge variant.")
    parser.add_argument(
        "--variant",
        choices=tuple(VARIANTS.keys()),
        default="thunder_surge",
    )
    parser.add_argument("--stems", action="store_true")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()
    render_variant(VARIANTS[args.variant], export_stems=args.stems, quiet=args.quiet)


if __name__ == "__main__":
    _cli_main()

__all__ = [
    "ARRANGEMENT_GRID",
    "NORMAL_CONFIG",
    "SECTIONS",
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
