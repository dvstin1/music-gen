# SPDX-License-Identifier: CC-BY-SA-4.0
# Copyright 2026 Dustin Massop
"""Smelting Atrium patterns: dark cinematic / IDM-hybrid pacing with 8-bar sub-phases."""
# pylint: disable=too-many-lines

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Callable, Sequence

import numpy as np

from groovebox import (
    AccentFlangerDriveMacro,
    ChainSlot,
    ConsonantFlutterWindGenerator,
    GateArticulationRampSequencer,
    IDMPolyrhythmEngine,
    PatternChainSequencer,
    ProbabilityFillGrid,
    StepEvent,
    VelocityRoundRobinVoice,
    render_choke_group,
    render_step_sequence,
)
from synth import (
    bandpass_filter,
    effect_reverse_swell,
    formant_filter_morph,
    highpass_filter,
    highpass_sweep,
    lowpass_filter,
    lowpass_sweep,
    make_stereo_buffer,
    mix_into,
    parallel_drum_glue,
    soft_clip,
    stereo_width_sculpt,
    synth_agro_kick,
    synth_agro_snare,
    synth_cello_legato,
    synth_clarinet_chalumeau,
    synth_close_guitar_note,
    synth_eerie_stab,
    synth_fm_bass,
    synth_kalimba_tine,
    synth_pwm_bass,
    synth_soft_bell_pluck,
    synth_sub_bass,
    synth_supersaw_pad,
    synth_trap_hihat,
    synth_vocal_pad_choir,
    synth_warm_minor_pad,
    synth_wood_xylophone,
    to_stereo,
    transient_shaper,
)
from tracks.smelting_atrium.config import (
    BASS_ROOTS_PHRYGIAN,
    CHORD_VOICINGS_BREAKDOWN,
    CHORD_VOICINGS_PHRYGIAN,
    HARMONY_TRACK,
    SAMPLE_RATE,
    SAMPLES_PER_BAR,
    SAMPLES_PER_BEAT,
    TOTAL_BARS,
    TOTAL_SAMPLES,
    bar_to_sample,
    freq_of,
    is_bass_dropout_bar,
    step_duration_s,
    step_to_sample,
)


# ---------------------------------------------------------------------------
# 0. Explicit 8-Bar Sub-Phase Architecture (Bars 20-44, 65-96, 121-144)
# ---------------------------------------------------------------------------

SUB_PHASE_SPECS: tuple[dict[str, object], ...] = (
    # Drive I (Bars 20-44)
    {
        "id": "1A",
        "start_bar": 20,
        "end_bar": 27,
        "melody": "mid_ostinato_d4_eb4_a3",
        "secondary_voice": "idm_5_8_mineral_clicks + harp_plucks",
        "cutoff_trajectory": "LPF open 700 -> 2400 Hz (pads & mid-bass)",
        "drum_mode": "two_step_idm_with_bar27_dropout",
    },
    {
        "id": "1B",
        "start_bar": 28,
        "end_bar": 35,
        "melody": "descending_b_contour_f4_eb4_d4_c4",
        "secondary_voice": "bowed_cello_legato_counter",
        "cutoff_trajectory": "LPF darken 2400 -> 900 Hz",
        "drum_mode": "half_time_cinematic_stripped_hats",
    },
    {
        "id": "1C",
        "start_bar": 36,
        "end_bar": 44,
        "melody": "upper_lift_a4_bb4_g4_f4_d4",
        "secondary_voice": "oboe_staccato_answers + flutter_winds",
        "cutoff_trajectory": "LPF brighten 950 -> 3400 Hz + HPF 40 -> 640 Hz (41-44)",
        "drum_mode": "dense_idm_5_8_7_8_to_strip_taper",
    },
    # Drop II / Surge (Bars 65-96)
    {
        "id": "2A",
        "start_bar": 65,
        "end_bar": 72,
        "melody": "syncopated_surge_d4_f4_eb4_a3",
        "secondary_voice": "idm_wood_xylophone + harp_plucks",
        "cutoff_trajectory": "LPF open 680 -> 2900 Hz",
        "drum_mode": "syncopated_idm_two_step_bar72_cut",
    },
    {
        "id": "2B",
        "start_bar": 73,
        "end_bar": 80,
        "melody": "low_octave_chalumeau_d3_eb3_f3_a3",
        "secondary_voice": "bowed_cello_legato + flutter_echoes",
        "cutoff_trajectory": "LPF darken 2800 -> 850 Hz",
        "drum_mode": "half_time_sub_cinematic_sparse_hats",
    },
    {
        "id": "2C",
        "start_bar": 81,
        "end_bar": 88,
        "melody": "rising_arch_a3_d4_eb4_f4_g4",
        "secondary_voice": "oboe_counter_ramp + bright_harp_arp",
        "cutoff_trajectory": "LPF brighten 880 -> 3800 Hz + light flanger",
        "drum_mode": "kinetic_idm_7_8_hats_bar88_cutout",
    },
    {
        "id": "2D",
        "start_bar": 89,
        "end_bar": 96,
        "melody": "octave_alternating_d5_a4_d4_a3",
        "secondary_voice": "bowed_cello_sustain + high_flutters",
        "cutoff_trajectory": "HPF spiral 35 -> 780 Hz + LPF 3400 -> 920 Hz",
        "drum_mode": "progressive_kick_dropout_to_rims",
    },
    # Iron Atrium Climax (Bars 121-144)
    {
        "id": "3A",
        "start_bar": 121,
        "end_bar": 128,
        "melody": "bold_mid_upper_d4_eb4_f4_a4",
        "secondary_voice": "soaring_cello_legato + idm_5_8_7_8",
        "cutoff_trajectory": "LPF wide lift 1350 -> 4200 Hz",
        "drum_mode": "peak_idm_polyrhythm_bar128_cutout",
    },
    {
        "id": "3B",
        "start_bar": 129,
        "end_bar": 136,
        "melody": "octave_summit_d5_eb5_c5_bb4_a4",
        "secondary_voice": "oboe_staccato_pulses + flutter_bursts",
        "cutoff_trajectory": "LPF arch 4000 -> 1700 -> 3600 Hz + drive macro",
        "drum_mode": "driving_cinematic_stomp_ghost_snares",
    },
    {
        "id": "3C",
        "start_bar": 137,
        "end_bar": 144,
        "melody": "descending_resolution_f4_eb4_d4_a3",
        "secondary_voice": "warm_cello_farewell + sparse_harp",
        "cutoff_trajectory": "LPF close 3600 -> 820 Hz + drum HPF 40 -> 680 Hz",
        "drum_mode": "half_time_to_deconstructed_strip",
    },
)


# ---------------------------------------------------------------------------
# 1. Deterministic Industrial / IDM Percussion Sample Bank
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class IndustrialDrumBank:  # pylint: disable=too-many-instance-attributes
    """Deterministic cinematic-IDM percussion sample bank for Smelting Atrium."""

    kick_heavy: np.ndarray
    kick_ghost: np.ndarray
    snare_anvil: np.ndarray
    snare_rim: np.ndarray
    hat_closed: np.ndarray
    hat_open: np.ndarray
    clang_metal: np.ndarray
    shaker_tick: np.ndarray
    wood_click_a: np.ndarray
    wood_click_b: np.ndarray


def _synth_metal_anvil(duration: float = 0.22, *, seed: int = 6401) -> np.ndarray:  # pylint: disable=too-many-locals
    """Tight inharmonic cold steel anvil strike tuned around D (293.66 Hz)."""
    n = max(64, int(round(duration * float(SAMPLE_RATE))))
    t = np.arange(n, dtype=np.float64) / float(SAMPLE_RATE)
    rng = np.random.default_rng(int(seed))

    partials = (
        (293.66, 0.44, 0.082),
        (587.33 * 1.19, 0.32, 0.064),
        (293.66 * 2.76, 0.26, 0.052),
        (293.66 * 4.18, 0.20, 0.038),
        (293.66 * 6.31, 0.12, 0.026),
    )
    body = np.zeros(n, dtype=np.float64)
    for hz, amp, tau in partials:
        body += amp * np.sin(2.0 * np.pi * hz * t) * np.exp(-t / tau)

    noise = rng.standard_normal(n).astype(np.float32)
    clank = bandpass_filter(noise, 1450.0, 5600.0, order=2, sample_rate=SAMPLE_RATE)
    clank_env = np.exp(-t / 0.028) * np.minimum(1.0, t / 0.0012)
    raw = (body + clank.astype(np.float64) * 0.38 * clank_env).astype(np.float32)
    shaped = highpass_filter(raw, cutoff_hz=195.0, order=2, sample_rate=SAMPLE_RATE)
    shaped = soft_clip(shaped * np.float32(0.90), drive=1.75)
    peak = float(np.max(np.abs(shaped)))
    return (shaped * np.float32(0.88 / max(1e-6, peak))).astype(np.float32)


def build_industrial_drum_bank(seed: int = 6411) -> IndustrialDrumBank:  # pylint: disable=too-many-locals
    """Build deterministic cinematic kick, anvil snare, metallic clang & IDM wood/hat clicks."""
    k_heavy = synth_agro_kick(
        duration=0.31, punch_hz=174.0, tail_hz=44.0, drive=2.6, sample_rate=SAMPLE_RATE
    )
    k_ghost = lowpass_filter(
        synth_agro_kick(
            duration=0.20, punch_hz=134.0, tail_hz=48.0, drive=1.7, sample_rate=SAMPLE_RATE
        ),
        cutoff_hz=2300.0,
        order=2,
        sample_rate=SAMPLE_RATE,
    ) * np.float32(0.58)

    s_core = synth_agro_snare(
        duration=0.22, tone_hz=212.0, drive=2.3, sample_rate=SAMPLE_RATE
    )
    anvil = _synth_metal_anvil(duration=0.22, seed=seed + 3)
    s_len = min(s_core.shape[0], anvil.shape[0])
    s_anvil = s_core.copy()
    s_anvil[:s_len] = (
        s_core[:s_len] * np.float32(0.78) + anvil[:s_len] * np.float32(0.32)
    ).astype(np.float32)
    s_anvil = soft_clip(s_anvil, drive=1.28)

    s_rim = highpass_filter(
        _synth_metal_anvil(duration=0.10, seed=seed + 7),
        cutoff_hz=760.0,
        order=2,
        sample_rate=SAMPLE_RATE,
    ) * np.float32(0.64)

    h_closed = synth_trap_hihat(
        duration=0.046, pitch_scale=1.08, open_hat=False, seed=seed + 11, sample_rate=SAMPLE_RATE
    )
    h_open = synth_trap_hihat(
        duration=0.18, pitch_scale=0.98, open_hat=True, seed=seed + 13, sample_rate=SAMPLE_RATE
    )
    clang = _synth_metal_anvil(duration=0.30, seed=seed + 19)
    shaker = highpass_filter(
        synth_trap_hihat(
            duration=0.032,
            pitch_scale=1.34,
            open_hat=False,
            seed=seed + 23,
            sample_rate=SAMPLE_RATE,
        ),
        cutoff_hz=6000.0,
        order=2,
        sample_rate=SAMPLE_RATE,
    ) * np.float32(0.42)
    wood_a = synth_wood_xylophone(
        freq_of("D5"), duration=0.14, velocity=0.76, mallet_hardness=0.72, decay_s=0.042,
        seed=seed + 29, sample_rate=SAMPLE_RATE,
    )
    wood_b = synth_wood_xylophone(
        freq_of("A5"), duration=0.12, velocity=0.70, mallet_hardness=0.76, decay_s=0.036,
        seed=seed + 31, sample_rate=SAMPLE_RATE,
    )

    return IndustrialDrumBank(
        kick_heavy=k_heavy.astype(np.float32),
        kick_ghost=k_ghost.astype(np.float32),
        snare_anvil=s_anvil.astype(np.float32),
        snare_rim=s_rim.astype(np.float32),
        hat_closed=h_closed.astype(np.float32),
        hat_open=h_open.astype(np.float32),
        clang_metal=clang.astype(np.float32),
        shaker_tick=shaker.astype(np.float32),
        wood_click_a=wood_a.astype(np.float32),
        wood_click_b=wood_b.astype(np.float32),
    )


# ---------------------------------------------------------------------------
# 2. Dark Cinematic / IDM-Hybrid Drums (8-Bar Sub-Phase Density & Dropouts)
# ---------------------------------------------------------------------------


def _build_drum_templates() -> dict[str, list[StepEvent]]:
    """Build distinct cinematic & IDM-hybrid 1-bar percussion templates."""
    intro_pulse = [
        StepEvent(0, "kick_g", velocity=0.64),
        StepEvent(8, "kick_g", velocity=0.56),
        StepEvent(12, "rim", velocity=0.34, pan=0.14),
    ]
    intro_anvil = [
        StepEvent(0, "kick_g", velocity=0.58),
        StepEvent(4, "rim", velocity=0.44, pan=-0.16),
        StepEvent(8, "kick_g", velocity=0.54),
        StepEvent(10, "tick", velocity=0.38, pan=0.22),
        StepEvent(12, "rim", velocity=0.48, pan=0.16),
        StepEvent(14, "clang", velocity=0.34, pan=-0.20, condition="2:2"),
    ]
    intro_pat = [
        StepEvent(0, "kick", velocity=0.80),
        StepEvent(4, "snare", velocity=0.72),
        StepEvent(8, "kick", velocity=0.78),
        StepEvent(12, "snare", velocity=0.78),
    ]
    drive_entry = [
        StepEvent(0, "kick", velocity=1.00),
        StepEvent(4, "snare", velocity=0.94),
        StepEvent(8, "kick", velocity=0.96),
        StepEvent(12, "snare", velocity=0.98),
        StepEvent(14, "rim", velocity=0.44, pan=0.18),
    ]
    idm_twostep = [
        StepEvent(0, "kick", velocity=1.00),
        StepEvent(4, "snare", velocity=0.96),
        StepEvent(7, "kick_g", velocity=0.64),
        StepEvent(10, "kick", velocity=0.92),
        StepEvent(12, "snare", velocity=1.00),
        StepEvent(15, "rim", velocity=0.46, pan=-0.20, condition="2:2"),
    ]
    cinematic_half = [
        StepEvent(0, "kick", velocity=1.02),
        StepEvent(6, "rim", velocity=0.38, pan=-0.22),
        StepEvent(8, "snare", velocity=1.00),
        StepEvent(13, "kick_g", velocity=0.56, condition="2:2"),
        StepEvent(14, "clang", velocity=0.42, pan=0.24, condition="2:2"),
    ]
    idm_dense = [
        StepEvent(0, "kick", velocity=1.02),
        StepEvent(3, "kick_g", velocity=0.62),
        StepEvent(4, "snare", velocity=0.98),
        StepEvent(6, "kick", velocity=0.84),
        StepEvent(9, "rim", velocity=0.52, pan=-0.24),
        StepEvent(10, "kick", velocity=0.94),
        StepEvent(12, "snare", velocity=1.02),
        StepEvent(14, "clang", velocity=0.50, pan=0.24),
        StepEvent(15, "snare", velocity=0.46, pan=-0.12, condition="2:2"),
    ]
    climax_stomp = [
        StepEvent(0, "kick", velocity=1.04),
        StepEvent(4, "snare", velocity=1.02),
        StepEvent(6, "kick_g", velocity=0.70),
        StepEvent(8, "kick", velocity=1.02),
        StepEvent(11, "snare", velocity=0.54, pan=-0.18),
        StepEvent(12, "snare", velocity=1.04),
        StepEvent(14, "kick", velocity=0.86),
        StepEvent(15, "rim", velocity=0.52, pan=0.20),
    ]
    strip_rim = [
        StepEvent(0, "rim", velocity=0.52, pan=-0.18),
        StepEvent(4, "tick", velocity=0.42, pan=0.22),
        StepEvent(8, "clang", velocity=0.46, pan=0.14),
        StepEvent(12, "rim", velocity=0.48, pan=-0.16),
    ]
    break_tick = [
        StepEvent(0, "rim", velocity=0.30, pan=-0.12),
        StepEvent(8, "rim", velocity=0.26, pan=0.12),
    ]
    fill_pat = [
        StepEvent(0, "kick", velocity=0.96),
        StepEvent(4, "snare", velocity=0.92),
        StepEvent(8, "kick", velocity=0.88),
        StepEvent(12, "snare", velocity=0.94),
        StepEvent(14, "snare", velocity=0.96, ratchet=2),
        StepEvent(15, "clang", velocity=0.72, pan=0.18),
    ]
    outro_taper = [
        StepEvent(0, "kick_g", velocity=0.54),
        StepEvent(8, "rim", velocity=0.32, pan=-0.10),
    ]
    return {
        "INTRO_PULSE": intro_pulse,
        "INTRO_ANVIL": intro_anvil,
        "INTRO": intro_pat,
        "DRIVE_ENTRY": drive_entry,
        "IDM_TWOSTEP": idm_twostep,
        "CINEMATIC_HALF": cinematic_half,
        "IDM_DENSE": idm_dense,
        "CLIMAX": climax_stomp,
        "STRIP_RIM": strip_rim,
        "BREAK_TICK": break_tick,
        "FILL": fill_pat,
        "OUTRO": outro_taper,
    }


def _apply_micro_dropout(buf: np.ndarray, bar_1based: int, beats: float = 2.0) -> None:
    """Carve a crisp 2-beat end-of-bar micro-dropout with 8 ms anti-click ramps."""
    s1 = bar_to_sample(bar_1based)
    cut_len = int(round(float(beats) * float(SAMPLES_PER_BEAT)))
    s0 = max(0, s1 - cut_len)
    fade_n = min(cut_len // 6, int(round(0.008 * float(SAMPLE_RATE))))
    if s0 >= fade_n:
        ramp = 0.5 * (1.0 + np.cos(np.linspace(0.0, math.pi, fade_n, dtype=np.float32)))
        buf[s0 - fade_n : s0] *= ramp[:, np.newaxis]
    buf[s0:s1] = np.float32(0.0)


def render_drums_ind_timeline(  # pylint: disable=too-many-locals,too-many-statements
    bank: IndustrialDrumBank,
    *,
    seed: int = 6421,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Render 155-bar dark cinematic / IDM-hybrid drums with 8-bar density shifts & cutouts."""
    rr_kick = VelocityRoundRobinVoice(
        bank.kick_heavy, layers=4, pitch_cents=4.0, lpf_min_hz=4800.0, lpf_max_hz=15500.0, seed=seed
    )
    rr_snare = VelocityRoundRobinVoice(
        bank.snare_anvil,
        layers=4,
        pitch_cents=6.0,
        lpf_min_hz=4200.0,
        lpf_max_hz=15000.0,
        seed=seed + 1,
    )
    rr_rim = VelocityRoundRobinVoice(
        bank.snare_rim,
        layers=4,
        pitch_cents=8.0,
        lpf_min_hz=3600.0,
        lpf_max_hz=14000.0,
        seed=seed + 2,
    )
    rr_clang = VelocityRoundRobinVoice(
        bank.clang_metal,
        layers=3,
        pitch_cents=10.0,
        lpf_min_hz=4000.0,
        lpf_max_hz=14500.0,
        seed=seed + 3,
    )
    rr_hat = VelocityRoundRobinVoice(
        bank.hat_closed,
        layers=4,
        pitch_cents=8.0,
        lpf_min_hz=5800.0,
        lpf_max_hz=16500.0,
        seed=seed + 4,
    )

    def _voice_fn(tag: str, velocity: float, _dur: float) -> np.ndarray:  # pylint: disable=too-many-return-statements
        if tag == "kick":
            return rr_kick.hit(velocity=velocity)
        if tag == "kick_g":
            return bank.kick_ghost * np.float32(velocity)
        if tag == "snare":
            return rr_snare.hit(velocity=velocity)
        if tag == "rim":
            return rr_rim.hit(velocity=velocity)
        if tag == "clang":
            return rr_clang.hit(velocity=velocity)
        if tag == "hat":
            return rr_hat.hit(velocity=velocity)
        if tag == "wood_a":
            return bank.wood_click_a * np.float32(velocity)
        if tag == "wood_b":
            return bank.wood_click_b * np.float32(velocity)
        return bank.shaker_tick * np.float32(velocity)

    def _kick_only_fn(tag: str, velocity: float, _dur: float) -> np.ndarray:
        if tag == "kick":
            return bank.kick_heavy * np.float32(velocity)
        if tag == "kick_g":
            return bank.kick_ghost * np.float32(velocity * 0.65)
        return np.zeros(16, dtype=np.float32)

    def _snare_only_fn(tag: str, velocity: float, _dur: float) -> np.ndarray:
        if tag == "snare":
            return bank.snare_anvil * np.float32(velocity)
        return np.zeros(16, dtype=np.float32)

    templates = _build_drum_templates()

    # Exact 155-bar cinematic / IDM-hybrid chain with distinct 8-bar sub-phases:
    #   Intro (1-16): 4 + 4 + 4 + 3 + 1 = 16
    #   Drive I (17-44): 3 + 1A(7+1) + 1B(8) + 1C(7+2) = 28
    #   BD I (45-60): 6 + 10 = 16
    #   Drop II (61-96): 4 + 2A(7+1) + 2B(8) + 2C(7+1) + 2D(4+4) = 36
    #   BD II (97-116): 4 + 12 + 3 + 1 = 20
    #   Climax (117-144): 4 + 3A(7+1) + 3B(8) + 3C(4+4) = 28
    #   Coda/Outro (145-155): 3 + 1 + 7 = 11  -> Total = 155
    chain: tuple[ChainSlot, ...] = (
        ChainSlot("CUTOUT", repeats=4, fill_every=0),
        ChainSlot("INTRO_PULSE", repeats=4, gain=0.56, fill_every=0),
        ChainSlot("INTRO_ANVIL", repeats=4, gain=0.72, fill_every=0),
        ChainSlot("INTRO", repeats=3, gain=0.86, fill_every=0),
        ChainSlot("FILL", repeats=1, gain=0.94, fill_every=0),
        ChainSlot("DRIVE_ENTRY", repeats=3, gain=0.96, fill_every=0),
        ChainSlot("IDM_TWOSTEP", repeats=7, gain=0.98, fill_every=0),
        ChainSlot("FILL", repeats=1, gain=0.96, fill_every=0),
        ChainSlot("CINEMATIC_HALF", repeats=8, gain=0.98, fill_every=0),
        ChainSlot("IDM_DENSE", repeats=7, gain=1.02, fill_every=0),
        ChainSlot("STRIP_RIM", repeats=2, gain=0.74, fill_every=0),
        ChainSlot("BREAK_TICK", repeats=6, gain=0.40, fill_every=0),
        ChainSlot("CUTOUT", repeats=9, fill_every=0),
        ChainSlot("INTRO_PULSE", repeats=1, gain=0.44, fill_every=0),   # Bar 60 pre-inherited ramp
        ChainSlot("INTRO_ANVIL", repeats=1, gain=0.80, fill_every=0),   # Bar 61 staggered entry
        ChainSlot("DRIVE_ENTRY", repeats=3, gain=1.00, fill_every=0),   # Bars 62-64 full lock
        ChainSlot("IDM_TWOSTEP", repeats=7, gain=1.02, fill_every=0),
        ChainSlot("FILL", repeats=1, gain=0.98, fill_every=0),
        ChainSlot("CINEMATIC_HALF", repeats=8, gain=1.00, fill_every=0),
        ChainSlot("IDM_DENSE", repeats=7, gain=1.04, fill_every=0),
        ChainSlot("FILL", repeats=1, gain=1.00, fill_every=0),
        ChainSlot("DRIVE_ENTRY", repeats=4, gain=0.92, fill_every=0),
        ChainSlot("STRIP_RIM", repeats=4, gain=0.66, fill_every=0),
        ChainSlot("BREAK_TICK", repeats=4, gain=0.38, fill_every=0),
        ChainSlot("CUTOUT", repeats=12, fill_every=0),
        ChainSlot("INTRO", repeats=3, gain=0.58, fill_every=0),
        ChainSlot("FILL", repeats=1, gain=0.96, fill_every=0),
        ChainSlot("DRIVE_ENTRY", repeats=4, gain=1.04, fill_every=0),
        ChainSlot("IDM_DENSE", repeats=7, gain=1.06, fill_every=0),
        ChainSlot("FILL", repeats=1, gain=1.02, fill_every=0),
        ChainSlot("CLIMAX", repeats=8, gain=1.06, fill_every=0),
        ChainSlot("CINEMATIC_HALF", repeats=4, gain=0.94, fill_every=0),
        ChainSlot("STRIP_RIM", repeats=4, gain=0.62, fill_every=0),
        ChainSlot("CUTOUT", repeats=3, fill_every=0),
        ChainSlot("OUTRO", repeats=1, gain=0.52, fill_every=0),
        ChainSlot("CUTOUT", repeats=7, fill_every=0),
    )

    seq = PatternChainSequencer(
        SAMPLES_PER_BAR,
        steps_per_bar=16,
        fill_every=0,
        fill_pattern_id="FILL",
        harmony=HARMONY_TRACK,
        swing=0.50,
        jitter_ms=0.0,
        seed=seed + 10,
        sample_rate=SAMPLE_RATE,
    )

    drums_core = seq.render_chain(chain, templates, voice_fn=_voice_fn)
    kick_trig = seq.render_chain(chain, templates, voice_fn=_kick_only_fn)
    snare_trig = seq.render_chain(chain, templates, voice_fn=_snare_only_fn)
    assert drums_core.shape[0] == TOTAL_SAMPLES

    # Layer IDMPolyrhythmEngine interlocking 5/8 & 7/8 mineral/metallic clicks on IDM sub-phases
    idm_eng = IDMPolyrhythmEngine(
        SAMPLES_PER_BAR,
        rush_ms=4.5,
        drag_ms=6.5,
        ratchet_prob=0.14,
        seed=seed + 71,
        sample_rate=SAMPLE_RATE,
    )
    idm_layer = make_stereo_buffer(TOTAL_SAMPLES)
    idm_spans: tuple[tuple[int, int, float, bool], ...] = (
        (2, 4, 0.24, False),     # Intro Stage 1 subtle staggered micro-taps
        (7, 8, 0.28, False),     # Intro Stage 2 subtle 5/8 rim taps
        (20, 27, 0.44, False),   # Sub-Phase 1A: 5/8 mineral clicks
        (36, 42, 0.56, True),    # Sub-Phase 1C: 5/8 + 7/8 dense IDM clicks
        (65, 72, 0.48, False),   # Sub-Phase 2A: syncopated wood/mineral IDM
        (81, 88, 0.58, True),    # Sub-Phase 2C: kinetic 7/8 metallic percussion
        (121, 128, 0.60, True),  # Sub-Phase 3A: peak 5/8 + 7/8 IDM polyrhythm
    )
    idm_voices: dict[str, Callable[[float, float], np.ndarray]] = {
        "wood_a": lambda dur, vel: _voice_fn("wood_a", dur, vel),
        "wood_b": lambda dur, vel: _voice_fn("wood_b", dur, vel),
        "tick": lambda dur, vel: _voice_fn("tick", dur, vel),
    }
    for b0, b1, g_idm, dense_7 in idm_spans:
        n_b = b1 - b0 + 1
        ev_5 = idm_eng.generate_polyrhythm_steps(
            bars=n_b,
            cycle_steps=5,
            base_subdiv=8,
            pulses=3,
            rotation=0,
            voice="wood_a",
            base_velocity=0.78 if dense_7 else 0.66,
            prob=0.76 if dense_7 else 0.58,
            ratchet_prob=0.14 if dense_7 else 0.08,
            ratchet_subdiv=64,
            pan_spread=0.38,
            seed_offset=b0 * 7,
        )
        ev_7 = idm_eng.generate_polyrhythm_steps(
            bars=n_b,
            cycle_steps=7,
            base_subdiv=8,
            pulses=4 if dense_7 else 3,
            rotation=1,
            voice="wood_b" if dense_7 else "tick",
            base_velocity=0.72 if dense_7 else 0.58,
            prob=0.68 if dense_7 else 0.44,
            ratchet_prob=0.12 if dense_7 else 0.05,
            ratchet_subdiv=32,
            pan_spread=0.52,
            seed_offset=b0 * 7 + 101,
        )
        ev_idm = sorted(ev_5 + ev_7, key=lambda ev: ev.sample)
        seg_idm = idm_eng.render_events(ev_idm, bars=n_b, voices=idm_voices)
        s0, s1 = bar_to_sample(b0 - 1), bar_to_sample(b1)
        idm_layer[s0:s1] += seg_idm * np.float32(g_idm)

    # Restrained ProbabilityFillGrid hats (deliberately quieted in half-time sub-phases 1B, 2B, 3C)
    fill_grid = ProbabilityFillGrid(
        SAMPLES_PER_BAR,
        steps_per_bar=16,
        swing=0.50,
        jitter_ms=0.0,
        seed=seed + 30,
        sample_rate=SAMPLE_RATE,
    )
    hat_grid_events = fill_grid.build_bar_grid(
        hat_pulses=8,
        snare_pulses=3,
        hat_note="hat",
        snare_note="rim",
        ramp_beats=1.0,
        fill_condition="fill",
    )
    pre_drop_fill_bars = {15, 59, 115}

    hat_active_spans: tuple[tuple[int, int, float], ...] = (
        (9, 12, 0.34),
        (13, 16, 0.52),
        (17, 27, 0.58),
        (28, 35, 0.22),   # Sub-Phase 1B half-time: hats stripped back
        (36, 42, 0.68),   # Sub-Phase 1C dense lift
        (59, 60, 0.36),
        (61, 61, 0.42),   # Staggered Bar 61 entry before full Drive II hats on Bar 62
        (62, 72, 0.64),
        (73, 80, 0.20),   # Sub-Phase 2B half-time: hats stripped back
        (81, 88, 0.76),   # Sub-Phase 2C kinetic double-time hats
        (89, 92, 0.40),   # Sub-Phase 2D dissolving
        (113, 116, 0.60),
        (117, 136, 0.72),
        (137, 140, 0.26), # Sub-Phase 3C deconstruction
    )
    hat_layer = make_stereo_buffer(TOTAL_SAMPLES)
    for b0, b1, gain_span in hat_active_spans:
        n_b = b1 - b0 + 1
        local_fills = {fb - (b0 - 1) for fb in pre_drop_fill_bars if b0 - 1 <= fb < b1}
        seg_hats = render_step_sequence(
            hat_grid_events,
            SAMPLES_PER_BAR,
            bars=n_b,
            steps_per_bar=16,
            swing=0.50,
            jitter_ms=0.0,
            voice_fn=_voice_fn,
            fill_bars=local_fills,
            bar_offset=b0 - 1,
            seed=seed + 50 + b0,
            sample_rate=SAMPLE_RATE,
        )
        if b0 == 9 and b1 == 12:
            seg_hats = lowpass_filter(seg_hats, cutoff_hz=6200.0, order=2, sample_rate=SAMPLE_RATE)
        elif b0 == 59 and b1 == 60:
            # Low-volume filtered Bar 59-60 pre-ramp into staggered Bar 61 entry
            seg_hats = lowpass_sweep(
                seg_hats, start_hz=1200.0, end_hz=4800.0, order=2, sample_rate=SAMPLE_RATE
            )
            ramp_h = np.linspace(0.28, 0.85, seg_hats.shape[0], dtype=np.float32)[:, np.newaxis]
            seg_hats = (seg_hats * ramp_h).astype(np.float32)
        s0, s1 = bar_to_sample(b0 - 1), bar_to_sample(b1)
        hat_layer[s0:s1] += seg_hats * np.float32(gain_span)

    # Offbeat choked metallic hats only on active driving sub-phases (skipped in half-time/strip)
    choke_events: list[tuple[int, np.ndarray, float, float]] = []
    for bar_num in range(17, 141):
        if is_bass_dropout_bar(bar_num) or bar_num == 61:
            continue
        if (28 <= bar_num <= 35) or (73 <= bar_num <= 80) or (93 <= bar_num <= 96):
            continue
        if bar_num >= 137:
            continue
        b_s0 = bar_to_sample(bar_num - 1)
        choke_events.append((b_s0 + step_to_sample(2), bank.hat_open, 0.24, 0.16))
        choke_events.append((b_s0 + step_to_sample(4), bank.hat_closed, 0.28, -0.14))
        choke_events.append((b_s0 + step_to_sample(10), bank.hat_open, 0.26, -0.16))
        choke_events.append((b_s0 + step_to_sample(12), bank.hat_closed, 0.28, 0.14))
    choked_hats = render_choke_group(choke_events, TOTAL_SAMPLES, choke_fade_ms=4.0)

    drums_raw = (
        drums_core
        + idm_layer * np.float32(0.55)
        + hat_layer * np.float32(0.36)
        + choked_hats * np.float32(0.28)
    ).astype(np.float32)

    # Intro Stage 2 muted pulse & Stage 4 pre-lock LPF sweep into Bar 17
    s_st2_a, s_st2_b = bar_to_sample(4), bar_to_sample(8)
    drums_raw[s_st2_a:s_st2_b] = lowpass_filter(
        drums_raw[s_st2_a:s_st2_b], cutoff_hz=1100.0, order=2, sample_rate=SAMPLE_RATE
    )
    s_st4_a, s_st4_b = bar_to_sample(12), bar_to_sample(16)
    drums_raw[s_st4_a:s_st4_b] = lowpass_sweep(
        drums_raw[s_st4_a:s_st4_b],
        start_hz=900.0,
        end_hz=14500.0,
        order=3,
        sample_rate=SAMPLE_RATE,
    )

    # Smooth Bar 60 -> 61 transition: low-volume filtered Bar 60 pre-ramp + opening Bar 61 entry
    s_b60_a, s_b60_b = bar_to_sample(59), bar_to_sample(60)
    drums_raw[s_b60_a:s_b60_b] = lowpass_sweep(
        drums_raw[s_b60_a:s_b60_b], start_hz=420.0, end_hz=3200.0, order=2, sample_rate=SAMPLE_RATE
    )
    b60_env = np.linspace(0.28, 0.72, s_b60_b - s_b60_a, dtype=np.float32)[:, np.newaxis]
    drums_raw[s_b60_a:s_b60_b] = (drums_raw[s_b60_a:s_b60_b] * b60_env).astype(np.float32)

    s_b61_a, s_b61_b = bar_to_sample(60), bar_to_sample(61)
    drums_raw[s_b61_a:s_b61_b] = lowpass_sweep(
        drums_raw[s_b61_a:s_b61_b],
        start_hz=2200.0,
        end_hz=14500.0,
        order=2,
        sample_rate=SAMPLE_RATE,
    )
    b61_env = np.linspace(0.76, 1.00, s_b61_b - s_b61_a, dtype=np.float32)[:, np.newaxis]
    drums_raw[s_b61_a:s_b61_b] = (drums_raw[s_b61_a:s_b61_b] * b61_env).astype(np.float32)

    # Sub-phase HPF cutoff trajectories on pre-breakdown/pre-coda builds (1C, 2D, 3C)
    for b0, b1, hz_lo, hz_hi in (
        (41, 44, 40.0, 640.0),
        (89, 96, 35.0, 780.0),
        (141, 144, 40.0, 680.0),
    ):
        sa, sb = bar_to_sample(b0 - 1), bar_to_sample(b1)
        curve = np.geomspace(hz_lo, hz_hi, sb - sa).astype(np.float32)
        drums_raw[sa:sb] = highpass_sweep(drums_raw[sa:sb], curve, order=2, sample_rate=SAMPLE_RATE)

    # Crisp 2-beat end-of-sub-phase micro-dropouts on Bars 27, 72, 88 & 128
    for cut_bar in (27, 72, 88, 128):
        _apply_micro_dropout(drums_raw, cut_bar, beats=2.0)

    drums_shaped = transient_shaper(
        drums_raw, attack_boost=0.28, sustain_cut=0.20, sample_rate=SAMPLE_RATE
    )
    drums_glued = parallel_drum_glue(
        drums_shaped, threshold_db=-17.5, ratio=4.0, wet=0.26, sample_rate=SAMPLE_RATE
    )
    return (
        drums_glued.astype(np.float32),
        kick_trig.astype(np.float32),
        snare_trig.astype(np.float32),
    )


# ---------------------------------------------------------------------------
# 3. Pure D Phrygian Sub + Sub-Phase Swept Mid Bass (`bass_synth`)
# ---------------------------------------------------------------------------


def _bass_pattern_for_section(bar_num: int) -> tuple[tuple[int, float, int, float], ...]:
    """Return grid-locked (step, dur_steps, semi_shift, velocity) pure D Phrygian bass pulse."""
    # Staggered Bar 61 entry: avoids abrupt downbeat slam after Breakdown I (strictly 0.0 on 45-60)
    if bar_num == 61:
        return (
            (4, 3.2, 0, 0.72),
            (8, 3.2, 0, 0.86),
            (12, 2.2, 0, 0.94),
            (14, 1.6, 7, 0.80),
        )
    # Half-time cinematic sub-phases (1B: 28-35, 2B: 73-80, 3C: 137-144) breathe with long weight
    if (28 <= bar_num <= 35) or (73 <= bar_num <= 80) or (137 <= bar_num <= 144):
        return (
            (0, 6.5, 0, 1.00),
            (8, 5.5, 0, 0.88),
            (14, 1.8, 7, 0.72),
        )
    if bar_num <= 44:
        return (
            (0, 2.8, 0, 1.00),
            (4, 1.8, 0, 0.82),
            (6, 1.8, 12, 0.74),
            (8, 2.8, 0, 0.98),
            (12, 1.8, 0, 0.84),
            (14, 1.6, 7, 0.72),
        )
    if bar_num <= 96:
        return (
            (0, 2.6, 0, 1.04),
            (3, 1.4, 0, 0.78),
            (6, 1.8, 12, 0.78),
            (8, 2.6, 0, 1.02),
            (10, 1.8, 0, 0.84),
            (12, 1.8, 0, 0.88),
            (14, 1.6, 7, 0.76),
        )
    if bar_num <= 144:
        return (
            (0, 2.6, 0, 1.06),
            (3, 1.4, 0, 0.82),
            (6, 1.8, 12, 0.82),
            (8, 2.6, 0, 1.04),
            (10, 1.8, 7, 0.82),
            (12, 1.8, 0, 0.90),
            (14, 1.6, 12, 0.80),
        )
    return ((0, 6.0, 0, 0.54),)


def render_bass_synth_timeline(  # pylint: disable=too-many-locals
    *,
    seed: int = 6451,
) -> tuple[np.ndarray, list[dict]]:
    """Render 155-bar pure D Phrygian bass_synth with strict 0.0 dropouts & sub-phase sweeps."""
    sub_buf = make_stereo_buffer(TOTAL_SAMPLES)
    mid_buf = make_stereo_buffer(TOTAL_SAMPLES)

    for bar_num in range(1, TOTAL_BARS + 1):
        # Strictly zero in Intro (1-16), Breakdown I (45-60), Breakdown II (97-116),
        # Guitar Coda (145-147), and Late Outro (149-155)
        if (145 <= bar_num <= 147) or is_bass_dropout_bar(bar_num):
            continue

        b_s0 = bar_to_sample(bar_num - 1)
        root_note = BASS_ROOTS_PHRYGIAN[(bar_num - 1) % len(BASS_ROOTS_PHRYGIAN)]
        base_hz = freq_of(root_note)

        pat = _bass_pattern_for_section(bar_num)
        for idx, (st, d_st, semi_off, vel) in enumerate(pat):
            start_s = b_s0 + step_to_sample(st)
            dur_s = step_duration_s(d_st)
            sub_hz = base_hz
            mid_hz = base_hz * 2.0 * (2.0 ** (semi_off / 12.0))

            sub_note = synth_sub_bass(
                sub_hz,
                duration=dur_s,
                attack_s=0.005,
                punch_start_hz=sub_hz * 1.90,
                punch_ms=16.0,
                sample_rate=SAMPLE_RATE,
            )
            mix_into(sub_buf, sub_note, start_s, gain=0.94 * vel, pan=0.0)

            cutoff = 820.0 if bar_num <= 44 else (1050.0 if bar_num <= 96 else 1240.0)
            pwm_note = synth_pwm_bass(
                mid_hz,
                duration=dur_s * 0.92,
                cutoff_hz=cutoff,
                resonance=0.34,
                pulse_width=0.30,
                sample_rate=SAMPLE_RATE,
            )
            fm_note = synth_fm_bass(
                mid_hz,
                duration=dur_s * 0.90,
                mod_ratio=1.0,
                mod_index=2.4 if bar_num <= 44 else 3.0,
                mod_decay_s=0.040,
                cutoff_hz=cutoff * 2.0,
                sub_mix=0.0,
                velocity=vel,
                seed=seed + bar_num * 17 + idx,
                sample_rate=SAMPLE_RATE,
            )
            m_len = min(pwm_note.shape[0], fm_note.shape[0])
            mid_note = (
                pwm_note[:m_len] * np.float32(0.58) + fm_note[:m_len] * np.float32(0.42)
            ).astype(np.float32)
            mix_into(mid_buf, mid_note, start_s, gain=0.48 * vel, pan=0.0)

    sub_clean = lowpass_filter(sub_buf, cutoff_hz=118.0, order=4, sample_rate=SAMPLE_RATE)
    sub_m = 0.5 * (sub_clean[:, 0] + sub_clean[:, 1])
    sub_clean = np.stack((sub_m, sub_m), axis=1).astype(np.float32)

    mid_clean = highpass_filter(mid_buf, cutoff_hz=122.0, order=3, sample_rate=SAMPLE_RATE)
    mid_clean = lowpass_filter(mid_clean, cutoff_hz=2600.0, order=2, sample_rate=SAMPLE_RATE)

    # Distinct 8-bar sub-phase LPF cutoff trajectories on mid-bass (>122 Hz only)
    for b0, b1, lp_a, lp_b in (
        (20, 27, 680.0, 2100.0),   # 1A open
        (28, 35, 1950.0, 740.0),   # 1B darken for cello
        (36, 44, 780.0, 2400.0),   # 1C lift
        (61, 62, 360.0, 1450.0),   # Staggered Bar 61->62 warm bass bloom
        (65, 72, 660.0, 2400.0),   # 2A open
        (73, 80, 2300.0, 720.0),   # 2B darken for cello
        (81, 88, 800.0, 2600.0),   # 2C brighten
        (89, 96, 2200.0, 680.0),   # 2D dissolve
        (121, 128, 1050.0, 2600.0),# 3A climax open
        (137, 144, 2400.0, 650.0), # 3C taper into coda
    ):
        sa, sb = bar_to_sample(b0 - 1), bar_to_sample(b1)
        mid_clean[sa:sb] = lowpass_sweep(
            mid_clean[sa:sb], start_hz=lp_a, end_hz=lp_b, order=2, sample_rate=SAMPLE_RATE
        )

    # Restrained AccentFlangerDriveMacro strictly on mid-bass peak sub-phases
    flanger_windows: tuple[tuple[int, int, str, float, float], ...] = (
        (36, 44, "Sub-Phase 1C Flanger Lift", 1.15, 1.55),
        (81, 88, "Sub-Phase 2C Kinetic Flanger", 1.20, 1.65),
        (129, 136, "Sub-Phase 3B Climax Drive Macro", 1.22, 1.75),
    )
    macro_telemetry: list[dict] = []
    for idx, (b0, b1, label, d_start, d_end) in enumerate(flanger_windows):
        s0 = bar_to_sample(b0 - 1)
        s1 = bar_to_sample(b1)
        macro = AccentFlangerDriveMacro(
            SAMPLES_PER_BAR,
            rate_schedule="1/2",
            lfo_shape="triangle",
            flanger_base_ms=1.6,
            flanger_depth_ms=2.2,
            flanger_feedback=0.20,
            flanger_mix=0.24,
            bp_low_hz=360.0,
            bp_high_hz=1950.0,
            bp_mix=0.14,
            drive_start=d_start,
            drive_end=d_end,
            drive_curve="linear",
            seed=seed + 100 + idx * 13,
            sample_rate=SAMPLE_RATE,
        )
        mid_clean[s0:s1] = macro.apply(mid_clean[s0:s1], wet=0.34)
        macro_telemetry.append(
            macro.render_automation(s1 - s0, start_bar=b0, label=label, track="bass_synth")
        )

    combined = (sub_clean + mid_clean * np.float32(0.84)).astype(np.float32)
    combined = stereo_width_sculpt(
        combined, sub_mono_hz=120.0, mid_width=1.12, high_width=1.18, sample_rate=SAMPLE_RATE
    )

    fade_n = int(round(0.014 * float(SAMPLE_RATE)))
    for pre_bar in (44, 96, 148):
        end_s = bar_to_sample(pre_bar)
        if end_s >= fade_n:
            ramp = 0.5 * (1.0 + np.cos(np.linspace(0.0, math.pi, fade_n, dtype=np.float32)))
            combined[end_s - fade_n : end_s] *= ramp[:, np.newaxis]

    return combined.astype(np.float32), macro_telemetry


# ---------------------------------------------------------------------------
# 4. Evolving Pure D Phrygian Clarinet, Oboe & Cello Counter-Lines (`clarinet_lead`)
# ---------------------------------------------------------------------------

# 1A / Core Ostinato (D4-Eb4-A3-F4) — trimmed ~10% for extra breathing rests
CLARINET_OSTINATO_4BAR: tuple[tuple[int, int, str, float, float, str | None], ...] = (
    (0, 0, "D4", 3.2, 0.84, None),
    (0, 8, "Eb4", 2.2, 0.80, "D4"),
    (1, 0, "D4", 3.2, 0.82, None),
    (1, 6, "A3", 3.6, 0.80, "D4"),
    (2, 8, "Eb4", 2.8, 0.82, None),
    (3, 0, "D4", 3.2, 0.84, None),
    (3, 6, "A3", 3.8, 0.80, "D4"),
)

# 1B / 3C Descending B-Contour (F4 -> Eb4 -> D4 -> C4 -> A3)
CLARINET_DESC_B_4BAR: tuple[tuple[int, int, str, float, float, str | None], ...] = (
    (0, 0, "F4", 4.5, 0.84, None),
    (0, 8, "Eb4", 3.5, 0.80, "F4"),
    (1, 0, "D4", 5.0, 0.84, "Eb4"),
    (1, 8, "C4", 3.5, 0.78, None),
    (2, 0, "Bb3", 4.5, 0.82, "C4"),
    (2, 8, "G3", 4.0, 0.78, "Bb3"),
    (3, 0, "A3", 6.5, 0.86, None),
)

# 1C / 3A Upper-Lift Contour (A4 -> Bb4 -> G4 -> F4 -> D4)
CLARINET_UPPER_LIFT_4BAR: tuple[tuple[int, int, str, float, float, str | None], ...] = (
    (0, 0, "A4", 4.0, 0.88, None),
    (0, 8, "Bb4", 3.0, 0.84, "A4"),
    (1, 0, "A4", 3.5, 0.86, None),
    (1, 6, "F4", 4.5, 0.84, "A4"),
    (2, 4, "G4", 3.5, 0.86, None),
    (2, 10, "Eb4", 4.0, 0.82, "G4"),
    (3, 0, "D4", 5.5, 0.88, None),
)

# 2A Syncopated Surge Contour (D4 -> F4 -> Eb4 -> D4 -> A3, extra Bar 4 rest)
CLARINET_SURGE_A_4BAR: tuple[tuple[int, int, str, float, float, str | None], ...] = (
    (0, 0, "D4", 2.8, 0.86, None),
    (0, 6, "F4", 3.2, 0.84, "D4"),
    (1, 2, "Eb4", 3.0, 0.82, None),
    (1, 8, "D4", 3.6, 0.84, "Eb4"),
    (2, 0, "G4", 3.2, 0.86, None),
    (2, 6, "Eb4", 3.2, 0.82, "G4"),
    (3, 0, "A3", 4.8, 0.84, None),
)

# 2C Rising Arch Contour (A3 -> D4 -> Eb4 -> F4 -> G4 -> F4 -> D4)
CLARINET_ARCH_C_4BAR: tuple[tuple[int, int, str, float, float, str | None], ...] = (
    (0, 0, "A3", 3.5, 0.84, None),
    (0, 6, "D4", 4.0, 0.88, "A3"),
    (1, 0, "Eb4", 3.5, 0.86, None),
    (1, 6, "F4", 4.5, 0.90, "Eb4"),
    (2, 0, "G4", 4.5, 0.90, None),
    (2, 8, "F4", 3.5, 0.84, "G4"),
    (3, 0, "D4", 5.5, 0.88, None),
)

# 2D Octave-Alternating Sparse Contour (D5 -> A4 -> D4 -> A3)
CLARINET_OCTAVE_ALT_4BAR: tuple[tuple[int, int, str, float, float, str | None], ...] = (
    (0, 0, "D5", 4.0, 0.84, None),
    (0, 10, "A4", 3.5, 0.78, None),
    (1, 0, "D4", 4.5, 0.82, None),
    (2, 4, "Eb5", 3.5, 0.82, None),
    (2, 10, "Bb4", 3.5, 0.76, None),
    (3, 0, "A3", 6.0, 0.80, None),
)

# 3B Octave Summit Contour (D5 -> Eb5 -> C5 -> Bb4 -> A4 -> D5)
CLARINET_CLIMAX_4BAR: tuple[tuple[int, int, str, float, float, str | None], ...] = (
    (0, 0, "D5", 3.5, 0.90, None),
    (0, 8, "Eb5", 2.8, 0.88, "D5"),
    (1, 0, "C5", 3.5, 0.88, None),
    (1, 6, "A4", 4.2, 0.86, "C5"),
    (2, 4, "Bb4", 3.5, 0.88, None),
    (2, 10, "G4", 3.2, 0.84, "Bb4"),
    (3, 0, "A4", 4.0, 0.90, None),
    (3, 8, "D5", 4.2, 0.88, "A4"),
)

# Low-Chalumeau Chamber Ostinato (Breakdowns, Sub-Phase 2B & Late Outro)
CLARINET_CHAMBER_4BAR: tuple[tuple[int, int, str, float, float, str | None], ...] = (
    (0, 0, "D3", 5.5, 0.82, None),
    (1, 0, "Eb3", 4.0, 0.78, "D3"),
    (1, 6, "D3", 4.5, 0.80, "Eb3"),
    (2, 8, "Eb3", 4.5, 0.80, None),
    (3, 0, "A3", 6.0, 0.84, None),
)

# Rare, tight pickup doublets inserted on every 2nd 4-bar pass (1-2 per 8-bar span)
CLARINET_PICKUP_DOUBLETS: tuple[tuple[int, float, str, float, float], ...] = (
    (3, 14.0, "C4", 1.0, 0.72),
    (3, 15.0, "D4", 0.9, 0.80),
)

# Stage 2 (Bars 5-8) oboe sustained-to-detached articulation ramp notes (pure D Phrygian)
OBOE_INTRO_RAMP_EVENTS: tuple[tuple[int, float, str, float, float], ...] = (
    (0, 0.0, "D4", 7.5, -0.08),
    (0, 8.0, "A4", 7.0, 0.08),
    (1, 0.0, "F4", 5.5, -0.06),
    (1, 6.0, "D4", 5.0, 0.06),
    (1, 12.0, "A3", 3.8, -0.04),
    (2, 0.0, "Eb4", 3.5, 0.08),
    (2, 4.0, "G4", 3.2, -0.08),
    (2, 8.0, "F4", 3.0, 0.06),
    (2, 12.0, "D4", 3.0, -0.06),
    (3, 0.0, "D4", 2.2, -0.08),
    (3, 4.0, "A4", 2.0, 0.08),
    (3, 8.0, "F4", 2.0, -0.06),
    (3, 12.0, "D4", 2.0, 0.06),
)

# Stage 4 (Bars 13-16) pre-lock detached oboe anticipation leading cleanly into Bar 17
OBOE_PRELOCK_EVENTS: tuple[tuple[int, float, str, float, float], ...] = (
    (0, 0.0, "D4", 3.0, -0.06),
    (0, 8.0, "A4", 2.5, 0.06),
    (1, 0.0, "F4", 2.4, -0.04),
    (1, 8.0, "D4", 2.2, 0.04),
    (2, 0.0, "Eb4", 2.2, 0.06),
    (2, 8.0, "G4", 2.0, -0.06),
    (3, 0.0, "A4", 2.0, 0.04),
    (3, 8.0, "D4", 1.8, -0.04),
    (3, 14.0, "C4", 1.0, 0.0),
    (3, 15.0, "D4", 0.9, 0.0),
)

# Dark cinematic bowed cello counter-voice (4-bar D Phrygian bass/baritone arc)
CELLO_COUNTER_4BAR: tuple[tuple[int, int, str, float, float, str | None], ...] = (
    (0, 0, "D3", 12.0, 0.84, None),
    (1, 0, "F3", 10.0, 0.82, "D3"),
    (2, 0, "Eb3", 12.0, 0.84, "F3"),
    (3, 0, "A2", 12.0, 0.86, "Eb3"),
)


def _render_cello_counter(  # pylint: disable=too-many-arguments,too-many-locals
    buf: np.ndarray,
    start_bar_1based: int,
    end_bar_1based: int,
    *,
    gain: float = 0.64,
    pan: float = 0.24,
    seed: int = 6571,
) -> None:
    """Layer bowed dark cinematic synth_cello_legato across an 8-bar sub-phase."""
    for bar_num in range(start_bar_1based, end_bar_1based + 1):
        cycle_bar = (bar_num - 1) % 4
        b_s0 = bar_to_sample(bar_num - 1)
        for idx, (m_bar, st, note_name, d_st, vel, slide_note) in enumerate(CELLO_COUNTER_4BAR):
            if m_bar != cycle_bar:
                continue
            start_s = b_s0 + step_to_sample(st)
            dur_s = step_duration_s(d_st)
            cello = synth_cello_legato(
                freq_of(note_name),
                duration=dur_s,
                bow_pressure=0.52,
                slide_from_freq=freq_of(slide_note) if slide_note else None,
                glide_ms=85.0,
                vibrato_hz=4.9,
                vibrato_depth=0.0072,
                vibrato_delay_s=0.22,
                attack_s=0.14,
                release_s=0.18,
                warmth=0.74,
                velocity=vel,
                seed=seed + bar_num * 19 + idx,
                sample_rate=SAMPLE_RATE,
            )
            mix_into(buf, cello, start_s, gain=gain, pan=pan)


def _render_clarinet_phrase(  # pylint: disable=too-many-arguments,too-many-locals
    buf: np.ndarray,
    motif: Sequence[tuple[int, int, str, float, float, str | None]],
    start_bar_1based: int,
    end_bar_1based: int,
    *,
    reed_pressure: float = 0.56,
    breathiness: float = 0.14,
    gain: float = 0.86,
    pan: float = -0.06,
    allow_pickups: bool = True,
    seed: int = 6501,
) -> None:
    """Place a spacious D Phrygian clarinet line with micro-gate breathing & rare pickups."""
    rng = np.random.default_rng(int(seed) + 41)
    for bar_num in range(start_bar_1based, end_bar_1based + 1):
        cycle_bar = (bar_num - 1) % 4
        eight_bar_pos = (bar_num - start_bar_1based) % 8
        b_s0 = bar_to_sample(bar_num - 1)
        for idx, (m_bar, st, note_name, d_st, vel, slide_note) in enumerate(motif):
            if m_bar != cycle_bar:
                continue
            start_s = b_s0 + step_to_sample(st)
            gate_mult = float(rng.uniform(0.82, 0.98))
            vel_mult = float(rng.uniform(0.94, 1.02))
            dur_s = max(0.08, step_duration_s(d_st * gate_mult))
            f0 = freq_of(note_name)
            slide_f = freq_of(slide_note) if slide_note is not None else None
            note_audio = synth_clarinet_chalumeau(
                f0,
                duration=dur_s,
                reed_pressure=reed_pressure,
                breathiness=breathiness,
                chiff_amount=0.16,
                even_leak=0.05,
                slide_from_freq=slide_f,
                glide_ms=38.0,
                vibrato_hz=4.8,
                vibrato_depth=0.0034,
                vibrato_delay_s=0.15,
                attack_s=0.026,
                release_s=0.050,
                formant_start=None,
                formant_end=None,
                velocity=vel * vel_mult,
                seed=seed + bar_num * 31 + idx,
                sample_rate=SAMPLE_RATE,
            )
            mix_into(buf, note_audio, start_s, gain=gain, pan=pan)

        if allow_pickups and eight_bar_pos == 7 and bar_num < end_bar_1based:
            for p_idx, (_pb, p_st, p_note, p_dur, p_vel) in enumerate(CLARINET_PICKUP_DOUBLETS):
                p_start = b_s0 + int(round((p_st * SAMPLES_PER_BAR) / 16.0))
                p_audio = synth_clarinet_chalumeau(
                    freq_of(p_note),
                    duration=max(0.06, step_duration_s(p_dur)),
                    reed_pressure=reed_pressure * 1.04,
                    breathiness=breathiness,
                    chiff_amount=0.20,
                    even_leak=0.05,
                    vibrato_depth=0.0012,
                    attack_s=0.014,
                    release_s=0.028,
                    velocity=p_vel,
                    seed=seed + bar_num * 53 + p_idx,
                    sample_rate=SAMPLE_RATE,
                )
                mix_into(buf, p_audio, p_start, gain=gain * 0.88, pan=pan)


def render_clarinet_lead_timeline(*, seed: int = 6511) -> np.ndarray:  # pylint: disable=too-many-locals,too-many-statements
    """Render evolving woodwind/cello lead across all 8-bar sub-phases & 4-stage intro."""
    buf = make_stereo_buffer(TOTAL_SAMPLES)

    # Intro Stage 2 (Bars 5-8): Oboe sustained-to-detached gate/articulation ramp
    oboe_ramp = GateArticulationRampSequencer(
        SAMPLES_PER_BAR,
        steps_per_bar=16,
        gate_start=0.94,
        gate_end=0.26,
        attack_start_s=0.048,
        attack_end_s=0.011,
        release_start_s=0.076,
        release_end_s=0.022,
        vel_start=0.76,
        vel_end=0.92,
        curve="cosine",
        seed=seed + 5,
        sample_rate=SAMPLE_RATE,
    )
    buf[bar_to_sample(4) : bar_to_sample(8)] += oboe_ramp.render_ramp(
        OBOE_INTRO_RAMP_EVENTS, bars=4, gain=0.84, seed_offset=0
    )

    # Intro Stage 3 (Bars 9-12): Subtle warm cello undertone beneath dry guitar plucks
    _render_cello_counter(buf, 9, 12, gain=0.40, pan=0.22, seed=seed + 9)

    # Intro Stage 4 (Bars 13-16): Detached oboe pre-lock anticipation into Bar 17
    prelock_ramp = GateArticulationRampSequencer(
        SAMPLES_PER_BAR,
        steps_per_bar=16,
        gate_start=0.46,
        gate_end=0.24,
        attack_start_s=0.018,
        attack_end_s=0.010,
        release_start_s=0.036,
        release_end_s=0.020,
        vel_start=0.78,
        vel_end=0.94,
        curve="linear",
        seed=seed + 13,
        sample_rate=SAMPLE_RATE,
    )
    buf[bar_to_sample(12) : bar_to_sample(16)] += prelock_ramp.render_ramp(
        OBOE_PRELOCK_EVENTS, bars=4, gain=0.82, seed_offset=17
    )

    # Drive I: Entry (17-19) + 3 distinct 8-bar sub-phases (1A: 20-27, 1B: 28-35, 1C: 36-44)
    _render_clarinet_phrase(
        buf, CLARINET_OSTINATO_4BAR, 17, 27,
        reed_pressure=0.58, breathiness=0.14, gain=0.86, allow_pickups=True, seed=seed + 100,
    )
    _render_clarinet_phrase(
        buf, CLARINET_DESC_B_4BAR, 28, 35,
        reed_pressure=0.54, breathiness=0.16, gain=0.82, pan=-0.16, allow_pickups=True,
        seed=seed + 140,
    )
    _render_cello_counter(buf, 28, 35, gain=0.68, pan=0.26, seed=seed + 145)

    _render_clarinet_phrase(
        buf, CLARINET_UPPER_LIFT_4BAR, 36, 44,
        reed_pressure=0.62, breathiness=0.14, gain=0.84, pan=-0.12, allow_pickups=True,
        seed=seed + 180,
    )
    oboe_1c = GateArticulationRampSequencer(
        SAMPLES_PER_BAR, gate_start=0.52, gate_end=0.24, vel_start=0.64, vel_end=0.80,
        seed=seed + 188, sample_rate=SAMPLE_RATE,
    )
    buf[bar_to_sample(35) : bar_to_sample(39)] += oboe_1c.render_ramp(
        OBOE_PRELOCK_EVENTS, bars=4, gain=0.46, seed_offset=11
    )
    buf[bar_to_sample(39) : bar_to_sample(43)] += oboe_1c.render_ramp(
        OBOE_INTRO_RAMP_EVENTS, bars=4, gain=0.44, seed_offset=23
    )

    # Breakdown I first half (Bars 45-52): low chalumeau spotlight (silent 53-60 for guitar)
    _render_clarinet_phrase(
        buf, CLARINET_CHAMBER_4BAR, 45, 52,
        reed_pressure=0.48, breathiness=0.18, gain=0.88, pan=-0.04, allow_pickups=False,
        seed=seed + 200,
    )

    # Drop II / Surge: Staggered Entry (clarinet enters Bar 62, rests 69-70 for quiet guitar)
    _render_clarinet_phrase(
        buf, CLARINET_OSTINATO_4BAR, 62, 64,
        reed_pressure=0.58, breathiness=0.14, gain=0.80, allow_pickups=False, seed=seed + 280,
    )
    _render_clarinet_phrase(
        buf, CLARINET_SURGE_A_4BAR, 65, 68,
        reed_pressure=0.58, breathiness=0.14, gain=0.80, allow_pickups=False, seed=seed + 300,
    )
    _render_clarinet_phrase(
        buf, CLARINET_SURGE_A_4BAR, 71, 72,
        reed_pressure=0.56, breathiness=0.15, gain=0.76, allow_pickups=True, seed=seed + 312,
    )
    _render_clarinet_phrase(
        buf, CLARINET_CHAMBER_4BAR, 73, 80,
        reed_pressure=0.52, breathiness=0.18, gain=0.82, pan=-0.16, allow_pickups=False,
        seed=seed + 340,
    )
    _render_cello_counter(buf, 73, 80, gain=0.72, pan=0.26, seed=seed + 345)

    _render_clarinet_phrase(
        buf, CLARINET_ARCH_C_4BAR, 81, 88,
        reed_pressure=0.64, breathiness=0.14, gain=0.86, pan=-0.12, allow_pickups=True,
        seed=seed + 380,
    )
    oboe_2c = GateArticulationRampSequencer(
        SAMPLES_PER_BAR, gate_start=0.34, gate_end=0.78, vel_start=0.66, vel_end=0.82,
        seed=seed + 388, sample_rate=SAMPLE_RATE,
    )
    buf[bar_to_sample(80) : bar_to_sample(84)] += oboe_2c.render_ramp(
        OBOE_INTRO_RAMP_EVENTS, bars=4, gain=0.48, seed_offset=41
    )
    buf[bar_to_sample(84) : bar_to_sample(88)] += oboe_2c.render_ramp(
        OBOE_PRELOCK_EVENTS, bars=4, gain=0.50, seed_offset=53
    )

    _render_clarinet_phrase(
        buf, CLARINET_OCTAVE_ALT_4BAR, 89, 96,
        reed_pressure=0.56, breathiness=0.16, gain=0.80, pan=-0.10, allow_pickups=False,
        seed=seed + 420,
    )
    _render_cello_counter(buf, 89, 96, gain=0.56, pan=0.22, seed=seed + 425)

    # Breakdown II first half (Bars 97-104): low chalumeau echo (silent 105-112 for guitar)
    _render_clarinet_phrase(
        buf, CLARINET_CHAMBER_4BAR, 97, 104,
        reed_pressure=0.46, breathiness=0.18, gain=0.86, pan=-0.04, allow_pickups=False,
        seed=seed + 460,
    )

    # Iron Atrium Climax: Launch (117-120) + 3 sub-phases (rest pockets 125-126, 139-140)
    _render_clarinet_phrase(
        buf, CLARINET_OSTINATO_4BAR, 117, 120,
        reed_pressure=0.60, breathiness=0.14, gain=0.82, allow_pickups=False, seed=seed + 490,
    )
    _render_clarinet_phrase(
        buf, CLARINET_UPPER_LIFT_4BAR, 121, 124,
        reed_pressure=0.62, breathiness=0.14, gain=0.82, pan=-0.12, allow_pickups=False,
        seed=seed + 500,
    )
    _render_clarinet_phrase(
        buf, CLARINET_UPPER_LIFT_4BAR, 127, 128,
        reed_pressure=0.62, breathiness=0.14, gain=0.80, pan=-0.12, allow_pickups=True,
        seed=seed + 516,
    )
    _render_cello_counter(buf, 121, 128, gain=0.72, pan=0.26, seed=seed + 505)

    _render_clarinet_phrase(
        buf, CLARINET_CLIMAX_4BAR, 129, 136,
        reed_pressure=0.64, breathiness=0.14, gain=0.82, pan=-0.10, allow_pickups=True,
        seed=seed + 540,
    )
    oboe_3b = GateArticulationRampSequencer(
        SAMPLES_PER_BAR, gate_start=0.58, gate_end=0.26, vel_start=0.66, vel_end=0.78,
        seed=seed + 548, sample_rate=SAMPLE_RATE,
    )
    buf[bar_to_sample(128) : bar_to_sample(132)] += oboe_3b.render_ramp(
        OBOE_INTRO_RAMP_EVENTS, bars=4, gain=0.44, seed_offset=61
    )
    buf[bar_to_sample(132) : bar_to_sample(136)] += oboe_3b.render_ramp(
        OBOE_PRELOCK_EVENTS, bars=4, gain=0.42, seed_offset=73
    )

    _render_clarinet_phrase(
        buf, CLARINET_DESC_B_4BAR, 137, 138,
        reed_pressure=0.52, breathiness=0.16, gain=0.74, pan=-0.12, allow_pickups=False,
        seed=seed + 580,
    )
    _render_clarinet_phrase(
        buf, CLARINET_DESC_B_4BAR, 141, 144,
        reed_pressure=0.50, breathiness=0.16, gain=0.74, pan=-0.12, allow_pickups=False,
        seed=seed + 592,
    )
    _render_cello_counter(buf, 137, 144, gain=0.66, pan=0.24, seed=seed + 585)

    # Late Outro (Bars 149-153): fading solitary low chalumeau farewell
    _render_clarinet_phrase(
        buf, CLARINET_CHAMBER_4BAR, 149, 153,
        reed_pressure=0.44, breathiness=0.18, gain=0.64, pan=0.0, allow_pickups=False,
        seed=seed + 600,
    )

    # Subtle formant_filter_morph breath strictly on Breakdown I/II reed solo spans
    for b0, b1 in ((45, 52), (97, 104)):
        sa, sb = bar_to_sample(b0 - 1), bar_to_sample(b1)
        buf[sa:sb] = formant_filter_morph(
            buf[sa:sb],
            start_state="hollow",
            end_state="oo",
            q_factor=3.2,
            mix=0.14,
            curve="cosine",
            dry_highpass_hz=120.0,
            sample_rate=SAMPLE_RATE,
        )

    # Modest presence softening (<3.6 kHz) curbs reed fatigue across the 5-minute arc
    buf = lowpass_filter(buf, cutoff_hz=3600.0, order=2, sample_rate=SAMPLE_RATE)
    return buf.astype(np.float32)


# ---------------------------------------------------------------------------
# 5. Grid-Locked Dry Plucked Guitar (`guitar_interlude` — Zero Slides, Subtle Phrasing)
# ---------------------------------------------------------------------------

GUITAR_INTRO_NOTES: tuple[tuple[int, int, str, float, float], ...] = (
    (0, 0, "D3", 5.5, 0.80),
    (0, 8, "A3", 4.8, 0.74),
    (1, 0, "D3", 5.5, 0.78),
    (1, 8, "F4", 4.8, 0.76),
    (2, 0, "Eb3", 5.5, 0.80),
    (2, 8, "Bb3", 4.6, 0.74),
    (3, 0, "A2", 6.0, 0.80),
    (3, 8, "D4", 4.2, 0.76),
    (3, 14, "C4", 1.2, 0.68),
    (3, 15, "D4", 1.2, 0.74),
)

# Breakdown I Guitar Interlude (Bars 53-60): richer than 2 notes/bar with uneven rests
GUITAR_INTERLUDE_1_NOTES: tuple[tuple[int, int, str, float, float], ...] = (
    # Bar 53 (D5): syncopated 4-note cluster + trailing rest
    (0, 0, "D3", 5.5, 0.82),
    (0, 3, "A3", 3.0, 0.74),
    (0, 6, "D4", 3.5, 0.78),
    (0, 10, "F4", 4.0, 0.76),
    # Bar 54 (Dm): sparse uneven answer with open beats 3-4
    (1, 0, "D3", 5.5, 0.80),
    (1, 5, "C4", 3.2, 0.74),
    (1, 8, "A3", 4.5, 0.76),
    # Bar 55 (Eb5): Phrygian b2 lift with uneven syncopation
    (2, 0, "Eb3", 5.5, 0.82),
    (2, 3, "Bb3", 2.8, 0.76),
    (2, 7, "Eb4", 3.2, 0.78),
    (2, 11, "G4", 2.8, 0.78),
    (2, 14, "F4", 1.8, 0.70),
    # Bar 56 (A5(D)): long resting suspension + gentle pickup
    (3, 0, "A2", 6.5, 0.82),
    (3, 6, "D4", 4.2, 0.76),
    (3, 14, "C4", 1.3, 0.66),
    (3, 15, "D4", 1.3, 0.72),
    # Bar 57 (D5): warmer arpeggio cluster + rest
    (4, 0, "D3", 5.5, 0.82),
    (4, 4, "A3", 3.2, 0.76),
    (4, 7, "F4", 3.4, 0.80),
    (4, 12, "D4", 3.2, 0.74),
    # Bar 58 (Dm): breathing descending phrase
    (5, 0, "F3", 5.5, 0.80),
    (5, 5, "D4", 3.6, 0.78),
    (5, 10, "C4", 3.0, 0.72),
    (5, 13, "A3", 2.6, 0.72),
    # Bar 59 (Eb5): lingering Phrygian color with space
    (6, 0, "Eb3", 6.0, 0.82),
    (6, 4, "G3", 3.4, 0.74),
    (6, 9, "Bb3", 4.2, 0.76),
    # Bar 60 (A5(D)): tapering quietly into the Bar 60->61 pre-ramp
    (7, 0, "A2", 6.5, 0.80),
    (7, 6, "D3", 4.5, 0.72),
    (7, 12, "A3", 3.4, 0.66),
)

# Quiet Drop II Sub-Phase 2A Guitar Entrance (Bars 69-72): understated, breathing Phrygian motif
GUITAR_DROP2_QUIET_NOTES: tuple[tuple[int, int, str, float, float], ...] = (
    (0, 0, "D3", 5.0, 0.72),
    (0, 6, "A3", 3.5, 0.68),
    (0, 10, "F4", 3.2, 0.70),
    (1, 0, "D3", 5.0, 0.70),
    (1, 4, "D4", 3.6, 0.68),
    (1, 11, "C4", 2.8, 0.64),
    (2, 0, "Eb3", 5.2, 0.72),
    (2, 6, "Bb3", 3.4, 0.68),
    (2, 10, "G4", 3.2, 0.70),
    (3, 0, "A2", 5.5, 0.72),
    (3, 6, "D4", 4.0, 0.68),
    (3, 12, "A3", 3.0, 0.62),
)

# Breakdown II Multi-String Phrygian Solo (Bars 105-112):
# Reshaped for expressive negative space — fast multi-string flurries alternating with open rests,
# locked strictly to CHORD_VOICINGS_BREAKDOWN (D5 -> Dm -> Eb5 -> A5(D)) & {D,Eb,F,G,A,Bb,C}.
GUITAR_INTERLUDE_2_NOTES: tuple[tuple[int, int, str, float, float], ...] = (
    # Bar 105 (rel 0, D5): quick 4-note ascent then open breathing sustain
    (0, 0, "D3", 6.0, 0.86),
    (0, 2, "A3", 2.4, 0.78),
    (0, 4, "D4", 2.4, 0.82),
    (0, 6, "F4", 2.2, 0.84),
    (0, 8, "A4", 5.5, 0.88),
    # Bar 106 (rel 1, Dm): rest on beat 1.5, then crisp mid-bar 16th filigree + rest
    (1, 0, "D3", 5.0, 0.84),
    (1, 6, "F4", 1.8, 0.82),
    (1, 7, "G4", 1.6, 0.84),
    (1, 8, "A4", 2.0, 0.88),
    (1, 10, "Bb4", 1.8, 0.86),
    (1, 12, "A4", 3.2, 0.82),
    # Bar 107 (rel 2, Eb5): Phrygian b2 arpeggio burst + open tail
    (2, 0, "Eb3", 6.0, 0.86),
    (2, 3, "Bb3", 2.4, 0.80),
    (2, 5, "Eb4", 2.2, 0.84),
    (2, 7, "G4", 2.2, 0.86),
    (2, 9, "Bb4", 4.8, 0.90),
    # Bar 108 (rel 3, A5(D)): rapid 16th turnaround into Bar 109 peak (beats 1-2 open!)
    (3, 0, "A2", 6.0, 0.86),
    (3, 8, "D4", 1.6, 0.82),
    (3, 9, "F4", 1.5, 0.84),
    (3, 10, "G4", 1.5, 0.86),
    (3, 11, "A4", 1.8, 0.88),
    (3, 13, "C5", 1.6, 0.86),
    (3, 14, "Bb4", 1.5, 0.82),
    (3, 15, "A4", 1.4, 0.80),
    # Bar 109 (rel 4, D5): high D5->Eb5 peak dyad, then generous 2-beat space
    (4, 0, "D3", 6.0, 0.88),
    (4, 0, "D5", 4.2, 0.92),
    (4, 4, "Eb5", 2.4, 0.90),
    (4, 6, "D5", 2.6, 0.86),
    (4, 10, "A4", 4.5, 0.84),
    # Bar 110 (rel 5, Dm): cross-string pedal alternation with breathing gap on beats 3-4
    (5, 0, "D3", 5.5, 0.86),
    (5, 2, "F5", 2.2, 0.90),
    (5, 4, "D4", 1.6, 0.76),
    (5, 5, "D5", 2.0, 0.88),
    (5, 7, "C5", 2.0, 0.86),
    (5, 9, "Bb4", 2.2, 0.84),
    (5, 12, "A4", 3.6, 0.82),
    # Bar 111 (rel 6, Eb5): sweeping Phrygian Eb5 climax + lingering ring
    (6, 0, "Eb3", 6.0, 0.88),
    (6, 2, "Bb3", 2.4, 0.80),
    (6, 4, "G4", 2.0, 0.84),
    (6, 6, "Bb4", 2.0, 0.88),
    (6, 8, "Eb5", 3.6, 0.92),
    (6, 12, "D5", 2.0, 0.84),
    (6, 14, "Bb4", 2.2, 0.82),
    # Bar 112 (rel 7, A5(D)): unhurried multi-string resolution feeding into Bar 113 riser
    (7, 0, "A2", 7.0, 0.88),
    (7, 0, "A3", 4.2, 0.82),
    (7, 4, "F4", 2.6, 0.84),
    (7, 7, "Eb4", 2.4, 0.82),
    (7, 10, "D4", 5.2, 0.86),
)

# Short Climax Guitar Spot I (Bars 125-128, back half of Sub-Phase 3A into 3B)
GUITAR_SPOT_1_NOTES: tuple[tuple[int, int, str, float, float], ...] = (
    (0, 0, "D3", 4.0, 0.84),
    (0, 2, "A3", 2.0, 0.78),
    (0, 4, "D4", 2.0, 0.84),
    (0, 6, "F4", 2.2, 0.86),
    (0, 10, "A4", 2.4, 0.88),
    (0, 12, "F4", 2.0, 0.82),
    (1, 0, "D3", 4.0, 0.84),
    (1, 4, "C4", 2.2, 0.82),
    (1, 6, "F4", 2.0, 0.84),
    (1, 8, "A4", 2.4, 0.88),
    (1, 11, "G4", 1.8, 0.82),
    (1, 13, "F4", 2.0, 0.82),
    (2, 0, "Eb3", 4.5, 0.86),
    (2, 2, "Bb3", 2.0, 0.80),
    (2, 4, "Eb4", 2.2, 0.84),
    (2, 6, "G4", 2.2, 0.86),
    (2, 10, "Bb4", 2.4, 0.88),
    (2, 14, "G4", 2.0, 0.82),
    (3, 0, "A2", 4.5, 0.86),
    (3, 4, "D4", 2.0, 0.84),
    (3, 6, "F4", 1.8, 0.84),
    (3, 8, "A4", 2.2, 0.88),
    (3, 12, "G4", 1.8, 0.82),
    (3, 14, "F4", 1.6, 0.80),
    (3, 15, "Eb4", 1.5, 0.78),
)

# Short Climax Taper Guitar Spot II (Bars 137-143, Sub-Phase 3C descent into Guitar Coda)
GUITAR_SPOT_2_NOTES: tuple[tuple[int, int, str, float, float], ...] = (
    (0, 0, "D3", 5.0, 0.84),
    (0, 4, "A3", 2.5, 0.78),
    (0, 8, "D4", 2.5, 0.84),
    (0, 10, "F4", 2.0, 0.84),
    (0, 12, "A4", 2.8, 0.86),
    (1, 0, "D3", 5.0, 0.82),
    (1, 4, "F4", 2.4, 0.84),
    (1, 6, "G4", 2.0, 0.82),
    (1, 8, "A4", 2.5, 0.86),
    (1, 12, "F4", 2.5, 0.80),
    (2, 0, "Eb3", 5.0, 0.84),
    (2, 4, "Bb3", 2.4, 0.80),
    (2, 8, "Eb4", 2.4, 0.84),
    (2, 10, "G4", 2.2, 0.86),
    (2, 12, "Bb4", 2.6, 0.86),
    (3, 0, "A2", 5.5, 0.84),
    (3, 4, "D4", 2.4, 0.82),
    (3, 8, "A4", 2.4, 0.86),
    (3, 11, "G4", 1.8, 0.82),
    (3, 13, "F4", 1.8, 0.80),
    (3, 15, "Eb4", 1.6, 0.78),
    (4, 0, "D3", 5.5, 0.84),
    (4, 4, "A3", 2.6, 0.78),
    (4, 8, "F4", 2.8, 0.84),
    (4, 12, "D4", 3.0, 0.82),
    (5, 0, "D3", 5.5, 0.82),
    (5, 4, "C4", 2.6, 0.80),
    (5, 8, "F4", 2.6, 0.82),
    (5, 12, "A3", 3.2, 0.78),
    (6, 0, "Eb3", 6.0, 0.84),
    (6, 4, "Bb3", 3.0, 0.78),
    (6, 8, "G3", 3.0, 0.80),
    (6, 12, "Eb4", 3.4, 0.82),
)

GUITAR_CODA_NOTES: tuple[tuple[int, int, str, float, float], ...] = (
    (0, 0, "D3", 7.0, 0.82),
    (0, 8, "A3", 6.0, 0.76),
    (1, 0, "Eb3", 7.0, 0.80),
    (1, 8, "Bb3", 6.0, 0.74),
    (2, 0, "D3", 12.0, 0.82),
    (2, 8, "A3", 8.0, 0.74),
)


def _place_grid_guitar_segment(  # pylint: disable=too-many-arguments,too-many-locals
    dest: np.ndarray,
    notes: Sequence[tuple[int, int, str, float, float]],
    start_bar_1based: int,
    *,
    gain: float = 0.90,
    pick_contact: float = 0.26,
    seed: int = 6611,
) -> None:
    """Render dry grid-locked multi-string plucks with subtle micro-gate phrasing (zero slides)."""
    rng = np.random.default_rng(int(seed) + 7)
    for idx, (rel_bar, step_i, note_name, dur_steps, vel) in enumerate(notes):
        start_s = bar_to_sample((start_bar_1based - 1) + rel_bar) + step_to_sample(step_i)
        gate_mult = float(rng.uniform(0.90, 1.06))
        vel_mult = float(rng.uniform(0.96, 1.04))
        dur_s = max(0.08, step_duration_s(dur_steps * gate_mult))
        f0 = freq_of(note_name)
        # Subtle multi-string register spread: bass strings slightly left, treble slightly right
        reg_u = float(np.clip((math.log2(max(80.0, f0)) - 6.8) / 2.6, 0.0, 1.0))
        pick_pos = 0.25 - 0.07 * reg_u
        note_audio = synth_close_guitar_note(
            f0,
            duration=dur_s,
            velocity=vel * vel_mult,
            pick_contact=pick_contact + 0.06 * reg_u,
            pick_position=pick_pos,
            slide_from_freq=None,
            fret_buzz=0.05,
            warmth=0.66 - 0.08 * reg_u,
            body_resonance=0.34,
            seed=seed + idx * 17,
            sample_rate=SAMPLE_RATE,
        )
        pan = -0.14 + 0.30 * reg_u
        mix_into(dest, note_audio, start_s, gain=gain, pan=pan)


def render_guitar_interlude_timeline(*, seed: int = 6611) -> np.ndarray:
    """Render dry grid-locked D Phrygian guitar interludes, quiet 69-72 entry, solo & spots."""
    buf = make_stereo_buffer(TOTAL_SAMPLES)
    _place_grid_guitar_segment(buf, GUITAR_INTRO_NOTES, 9, gain=0.84, seed=seed + 53)
    _place_grid_guitar_segment(buf, GUITAR_INTERLUDE_1_NOTES, 53, gain=0.88, seed=seed)
    _place_grid_guitar_segment(
        buf, GUITAR_DROP2_QUIET_NOTES, 69, gain=0.62, pick_contact=0.20, seed=seed + 79
    )
    _place_grid_guitar_segment(
        buf, GUITAR_INTERLUDE_2_NOTES, 105, gain=0.92, pick_contact=0.30, seed=seed + 101
    )
    _place_grid_guitar_segment(
        buf, GUITAR_SPOT_1_NOTES, 125, gain=0.88, pick_contact=0.30, seed=seed + 149
    )
    _place_grid_guitar_segment(
        buf, GUITAR_SPOT_2_NOTES, 137, gain=0.86, pick_contact=0.28, seed=seed + 179
    )
    _place_grid_guitar_segment(buf, GUITAR_CODA_NOTES, 145, gain=0.86, seed=seed + 211)
    return buf.astype(np.float32)


# ---------------------------------------------------------------------------
# 6. Staggered Harp Plucks (`harp_plucks`) & Audible Wide Atrium Pads (`atrium_pads`)
# ---------------------------------------------------------------------------

_HARP_DRONE_NOTES: tuple[tuple[str, str, str], ...] = (
    ("D4", "A4", "D5"),
    ("D4", "F4", "A4"),
    ("Eb4", "Bb4", "Eb5"),
    ("A4", "D5", "A4"),
)


def render_harp_plucks_timeline(  # pylint: disable=too-many-locals,too-many-branches
    *, seed: int = 6711
) -> np.ndarray:
    """Render staggered D Phrygian harp/kalimba plucks shifting density by 8-bar sub-phase."""
    buf = make_stereo_buffer(TOTAL_SAMPLES)

    for bar_num in range(1, TOTAL_BARS + 1):
        if (
            (9 <= bar_num <= 12)
            or (53 <= bar_num <= 60)
            or (105 <= bar_num <= 112)
            or (145 <= bar_num <= 147)
        ):
            continue
        if bar_num >= 154:
            continue

        # Vary harp density across Intro stages and 8-bar sub-phases
        if bar_num <= 4:
            steps, gain = ((0, 10) if bar_num % 2 == 1 else (4,)), 0.50
        elif bar_num <= 8:
            steps, gain = (0, 8), 0.46
        elif bar_num <= 16:
            steps, gain = (0, 6, 12), 0.56
        elif 28 <= bar_num <= 35 or 73 <= bar_num <= 80:
            # Half-time cello sub-phases (1B, 2B): ultra-sparse chime on beat 1
            steps, gain = (0,), 0.40
        elif 81 <= bar_num <= 88 or 121 <= bar_num <= 128:
            # Kinetic IDM / climax sub-phases (2C, 3A): crisp 4-point arpeggio
            steps, gain = (0, 4, 8, 12), 0.68
        elif bar_num <= 44 or (61 <= bar_num <= 96) or (117 <= bar_num <= 144):
            steps, gain = (0, 6, 12), 0.60
        elif (45 <= bar_num <= 52) or (97 <= bar_num <= 104):
            steps, gain = (0,), 0.46
        elif 113 <= bar_num <= 116:
            steps, gain = (0, 8), 0.52
        else:
            steps, gain = (0,), 0.40

        notes_bar = _HARP_DRONE_NOTES[(bar_num - 1) % len(_HARP_DRONE_NOTES)]
        b_s0 = bar_to_sample(bar_num - 1)

        for idx, st in enumerate(steps):
            f0 = freq_of(notes_bar[idx % len(notes_bar)])
            pan = -0.28 if (idx % 2 == 0) else 0.28
            tine = synth_kalimba_tine(
                f0,
                duration=0.58,
                velocity=0.76,
                brightness=0.56,
                body_resonance=0.32,
                thumb_buzz=0.12,
                seed=seed + bar_num * 23 + idx,
                sample_rate=SAMPLE_RATE,
            )
            bell = synth_soft_bell_pluck(f0 * 2.0, duration=0.32, sample_rate=SAMPLE_RATE)
            n_len = min(tine.shape[0], bell.shape[0])
            pluck = tine.copy()
            pluck[:n_len] = (
                tine[:n_len] * np.float32(0.78) + bell[:n_len] * np.float32(0.22)
            ).astype(np.float32)
            mix_into(buf, pluck, b_s0 + step_to_sample(st), gain=gain, pan=pan)

    buf = highpass_filter(buf, cutoff_hz=240.0, order=2, sample_rate=SAMPLE_RATE)
    return buf.astype(np.float32)


def render_atrium_pads_timeline(*, seed: int = 6811) -> np.ndarray:  # pylint: disable=too-many-locals
    """Render audible, wide-stereo (>135 Hz) dark cinematic Phrygian pads w/ slow movement."""
    buf = make_stereo_buffer(TOTAL_SAMPLES)

    for bar_num in range(1, TOTAL_BARS + 1):
        # Overlapping 2-bar harmonic swells with slow 8-bar voicing movement
        if bar_num % 2 == 0 and bar_num < TOTAL_BARS:
            continue
        b_s0 = bar_to_sample(bar_num - 1)
        span_bars = min(2, TOTAL_BARS - bar_num + 1)
        dur_s = (span_bars * SAMPLES_PER_BAR) / float(SAMPLE_RATE) + 0.14

        is_chamber = (45 <= bar_num <= 60) or (97 <= bar_num <= 116)
        is_guitar = (
            (9 <= bar_num <= 12)
            or (53 <= bar_num <= 60)
            or (105 <= bar_num <= 112)
            or (145 <= bar_num <= 147)
        )
        prog = CHORD_VOICINGS_BREAKDOWN if is_chamber else CHORD_VOICINGS_PHRYGIAN
        _, chord_notes = prog[(bar_num - 1) % len(prog)]
        chord_freqs = [freq_of(n) * (2.0 if freq_of(n) < 140.0 else 1.0) for n in chord_notes]
        # Slow harmonic inversion shift on odd 8-bar blocks adds cinematic movement
        if ((bar_num - 1) // 8) % 2 == 1 and len(chord_freqs) >= 3:
            chord_freqs = chord_freqs + [chord_freqs[1] * 2.0]

        saw_pad = synth_supersaw_pad(
            chord_freqs,
            duration=dur_s,
            detune_cents=16.0,
            stereo_spread=0.86,
            start_cutoff_hz=580.0,
            peak_cutoff_hz=2600.0 if not is_guitar else 1400.0,
            end_cutoff_hz=1150.0,
            filter_attack_s=0.85,
            attack_s=0.32,
            release_s=0.45,
            sub_mix=0.0,
            velocity=0.86,
            seed=seed + bar_num * 11,
            sample_rate=SAMPLE_RATE,
        )
        warm = synth_warm_minor_pad(
            chord_freqs,
            duration=dur_s,
            start_cutoff_hz=520.0,
            end_cutoff_hz=1450.0,
            sample_rate=SAMPLE_RATE,
        )
        w_len = min(saw_pad.shape[0], warm.shape[0])
        pad = (
            saw_pad[:w_len] * np.float32(0.62) + warm[:w_len] * np.float32(0.50)
        ).astype(np.float32)

        # Layer airy vaulted choir formant swell during Intro Stage 1, Breakdowns & Climax
        use_choir = (
            (bar_num <= 4)
            or (45 <= bar_num <= 52)
            or (97 <= bar_num <= 104)
            or (117 <= bar_num <= 136)
        )
        if use_choir:
            choir = synth_vocal_pad_choir(
                chord_freqs[:3],
                duration=dur_s,
                vowel="oo",
                end_vowel="hollow",
                breathiness=0.06 if bar_num <= 16 else 0.16,
                chorus_mix=0.46,
                velocity=0.72,
                seed=seed + bar_num,
                sample_rate=SAMPLE_RATE,
            )
            c_len = min(pad.shape[0], choir.shape[0])
            pad[:c_len] = (
                pad[:c_len] * np.float32(0.76) + choir[:c_len] * np.float32(0.38)
            ).astype(np.float32)

        # Normalize pad clip consistently so atrium_pads reads clearly in full mix (never buried!)
        p_peak = float(np.max(np.abs(pad)))
        if p_peak > 1e-6:
            pad = (pad * np.float32(0.46 / p_peak)).astype(np.float32)

        if is_guitar:
            gain = 0.56
        elif is_chamber or bar_num <= 4:
            gain = 0.88
        else:
            gain = 0.82
        mix_into(buf, pad, b_s0, gain=gain)

    # Distinct 8-bar sub-phase LPF cutoff trajectories on atrium_pads
    for b0, b1, lp_a, lp_b in (
        (20, 27, 700.0, 2400.0),    # 1A open
        (28, 35, 2400.0, 900.0),    # 1B darken
        (36, 44, 950.0, 3400.0),    # 1C brighten
        (65, 72, 680.0, 2900.0),    # 2A open
        (73, 80, 2800.0, 850.0),    # 2B darken
        (81, 88, 880.0, 3800.0),    # 2C brighten
        (89, 96, 3400.0, 920.0),    # 2D dissolve
        (121, 128, 1350.0, 4200.0), # 3A climax wide
        (129, 132, 4000.0, 1700.0), # 3B arch dip
        (133, 136, 1700.0, 3600.0), # 3B arch lift
        (137, 144, 3600.0, 820.0),  # 3C taper
    ):
        sa, sb = bar_to_sample(b0 - 1), bar_to_sample(b1)
        buf[sa:sb] = lowpass_sweep(
            buf[sa:sb], start_hz=lp_a, end_hz=lp_b, order=2, sample_rate=SAMPLE_RATE
        )

    # Strictly clean above 135 Hz + lush wide stereo field (>135 Hz)
    buf = highpass_filter(buf, cutoff_hz=135.0, order=3, sample_rate=SAMPLE_RATE)
    buf = stereo_width_sculpt(
        buf, sub_mono_hz=135.0, mid_width=1.42, high_width=1.65, sample_rate=SAMPLE_RATE
    )
    return buf.astype(np.float32)


# ---------------------------------------------------------------------------
# 7. Consonant Flutter Accents, Swells & Structural Metallic Stabs (`fx_cuts`)
# ---------------------------------------------------------------------------


def render_fx_cuts_timeline(  # pylint: disable=too-many-locals
    bank: IndustrialDrumBank,
    clarinet_stem: np.ndarray,
    *,
    seed: int = 6911,
) -> np.ndarray:
    """Render wind-free Bars 1-16 stabs/swells, sub-phase flutter cues & D-A impacts."""
    del clarinet_stem
    buf = make_stereo_buffer(TOTAL_SAMPLES)

    # 1) Isolated consonant D Phrygian flutter cues strictly AFTER Intro (zero wind in Bars 1-16)
    flutter_gen = ConsonantFlutterWindGenerator(
        SAMPLES_PER_BAR,
        harmony=HARMONY_TRACK,
        safe_anchor_pcs=(2, 5, 7, 9, 0),  # D, F, G, A, C
        min_midi=62,
        max_midi=79,
        flutter_hz=16.5,
        breathiness=0.34,
        seed=seed + 77,
        sample_rate=SAMPLE_RATE,
    )
    flutter_bars = (38, 42, 46, 74, 78, 90, 94, 98, 130, 134, 150)
    for f_idx, g_bar in enumerate(flutter_bars):
        fl_one, _ = flutter_gen.render_flutters(
            1,
            trigger_bars=(0,),
            burst_steps=(9.0, 10.5, 12.0),
            start_bar_global=g_bar,
            gain=0.56,
            seed_offset=20 + f_idx * 13,
        )
        buf[bar_to_sample(g_bar - 1) : bar_to_sample(g_bar)] += fl_one

    # 2) Pre-drop reverse metallic suction swells (restrained on Bar 61 for smooth 60->61 entry)
    swell_dur = SAMPLES_PER_BEAT * 4
    for target_bar, src, gain in (
        (17, bank.clang_metal, 0.56),
        (61, bank.clang_metal, 0.36),
        (117, bank.clang_metal, 0.64),
    ):
        swell = effect_reverse_swell(
            src,
            duration_samples=swell_dur,
            curve=2.3,
            reverb_tail=True,
            sample_rate=SAMPLE_RATE,
        )
        pos = max(0, bar_to_sample(target_bar - 1) - swell_dur)
        mix_into(buf, swell, pos, gain=gain)

    # 3) Sparse consonant D3-A3 metallic structural downbeat stabs (omitted on Bar 61)
    impact_bars = (1, 17, 45, 97, 117, 149)
    stab_freqs = (freq_of("D3"), freq_of("A3"), freq_of("D4"))
    for idx, bar_num in enumerate(impact_bars):
        stab = synth_eerie_stab(
            stab_freqs,
            duration=0.58,
            fm_ratio=2.0,
            fm_index=2.8,
            sample_rate=SAMPLE_RATE,
        )
        stab_st = to_stereo(stab, pan=-0.14 if idx % 2 == 0 else 0.14)
        g_imp = 0.36 if bar_num in (45, 97, 149) else 0.46
        mix_into(buf, stab_st, bar_to_sample(bar_num - 1), gain=g_imp)

    buf = highpass_filter(buf, cutoff_hz=160.0, order=2, sample_rate=SAMPLE_RATE)
    return buf.astype(np.float32)


__all__ = [
    "CELLO_COUNTER_4BAR",
    "CLARINET_ARCH_C_4BAR",
    "CLARINET_CHAMBER_4BAR",
    "CLARINET_CLIMAX_4BAR",
    "CLARINET_DESC_B_4BAR",
    "CLARINET_OCTAVE_ALT_4BAR",
    "CLARINET_OSTINATO_4BAR",
    "CLARINET_PICKUP_DOUBLETS",
    "CLARINET_SURGE_A_4BAR",
    "CLARINET_UPPER_LIFT_4BAR",
    "GUITAR_CODA_NOTES",
    "GUITAR_DROP2_QUIET_NOTES",
    "GUITAR_INTERLUDE_1_NOTES",
    "GUITAR_INTERLUDE_2_NOTES",
    "GUITAR_INTRO_NOTES",
    "GUITAR_SPOT_1_NOTES",
    "GUITAR_SPOT_2_NOTES",
    "IndustrialDrumBank",
    "OBOE_INTRO_RAMP_EVENTS",
    "OBOE_PRELOCK_EVENTS",
    "SUB_PHASE_SPECS",
    "build_industrial_drum_bank",
    "render_atrium_pads_timeline",
    "render_bass_synth_timeline",
    "render_clarinet_lead_timeline",
    "render_drums_ind_timeline",
    "render_fx_cuts_timeline",
    "render_guitar_interlude_timeline",
    "render_harp_plucks_timeline",
]
