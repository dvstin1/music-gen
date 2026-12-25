# SPDX-License-Identifier: CC-BY-SA-4.0
# Copyright 2026 Dustin Massop
"""Cobalt Atrium pattern generators: industrial drums, mono sub/flanged bass, clarinet & guitar."""
# pylint: disable=too-many-lines

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence

import numpy as np

from groovebox import (
    AccentFlangerDriveMacro,
    ChainSlot,
    CloseGuitarEvent,
    CloseGuitarInterludeHelper,
    PatternChainSequencer,
    ProbabilityFillGrid,
    StepEvent,
    VelocityRoundRobinVoice,
    render_choke_group,
    render_step_sequence,
)
from synth import (
    FormantGrainMutator,
    GranularMicroDelay,
    bandpass_filter,
    biquad_bandpass,
    effect_reverse_swell,
    formant_filter_morph,
    highpass_filter,
    lowpass_filter,
    make_stereo_buffer,
    mix_into,
    parallel_drum_glue,
    soft_clip,
    stereo_width_sculpt,
    synth_agro_kick,
    synth_agro_snare,
    synth_clarinet_chalumeau,
    synth_dark_drone_pad,
    synth_eerie_stab,
    synth_fm_bass,
    synth_kalimba_tine,
    synth_pwm_bass,
    synth_soft_bell_pluck,
    synth_sub_bass,
    synth_trap_hihat,
    synth_vocal_pad_choir,
    synth_warm_minor_pad,
    to_stereo,
    transient_shaper,
)
from tracks.cobalt_atrium.config import (
    BASS_ROOTS_DORIAN,
    BASS_ROOTS_PHRYGIAN,
    CHORD_VOICINGS_BREAKDOWN,
    CHORD_VOICINGS_DORIAN,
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
    midi_to_freq,
    step_duration_s,
    step_to_sample,
)


# ---------------------------------------------------------------------------
# 1. Deterministic Industrial Sample Bank
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class IndustrialDrumBank:  # pylint: disable=too-many-instance-attributes
    """Deterministic industrial percussion sample bank for Cobalt Atrium."""

    kick_heavy: np.ndarray
    kick_ghost: np.ndarray
    snare_anvil: np.ndarray
    snare_rim: np.ndarray
    hat_closed: np.ndarray
    hat_open: np.ndarray
    clang_metal: np.ndarray
    shaker_tick: np.ndarray


def _synth_metal_anvil(duration: float = 0.24, *, seed: int = 6401) -> np.ndarray:  # pylint: disable=too-many-locals
    """Inharmonic cold steel anvil / piston strike for industrial backbeats."""
    n = max(64, int(round(duration * float(SAMPLE_RATE))))
    t = np.arange(n, dtype=np.float64) / float(SAMPLE_RATE)
    rng = np.random.default_rng(int(seed))

    # Inharmonic metallic partial ratios tuned around D (293.66 Hz)
    partials = (
        (293.66, 0.44, 0.095),
        (587.33 * 1.19, 0.34, 0.075),
        (293.66 * 2.76, 0.28, 0.060),
        (293.66 * 4.18, 0.22, 0.045),
        (293.66 * 6.31, 0.14, 0.032),
    )
    body = np.zeros(n, dtype=np.float64)
    for hz, amp, tau in partials:
        body += amp * np.sin(2.0 * np.pi * hz * t) * np.exp(-t / tau)

    noise = rng.standard_normal(n).astype(np.float32)
    clank = bandpass_filter(noise, 1450.0, 5800.0, order=2, sample_rate=SAMPLE_RATE)
    clank_env = np.exp(-t / 0.032) * np.minimum(1.0, t / 0.0012)
    raw = (body + clank.astype(np.float64) * 0.42 * clank_env).astype(np.float32)
    shaped = highpass_filter(raw, cutoff_hz=185.0, order=2, sample_rate=SAMPLE_RATE)
    shaped = soft_clip(shaped * np.float32(0.90), drive=1.85)
    peak = float(np.max(np.abs(shaped)))
    return (shaped * np.float32(0.88 / max(1e-6, peak))).astype(np.float32)


def build_industrial_drum_bank(seed: int = 6411) -> IndustrialDrumBank:  # pylint: disable=too-many-locals
    """Build deterministic industrial kick, anvil snare, metallic clang & hat samples."""
    k_heavy = synth_agro_kick(
        duration=0.31, punch_hz=178.0, tail_hz=45.0, drive=2.9, sample_rate=SAMPLE_RATE
    )
    k_ghost = lowpass_filter(
        synth_agro_kick(
            duration=0.22, punch_hz=138.0, tail_hz=48.0, drive=1.9, sample_rate=SAMPLE_RATE
        ),
        cutoff_hz=2600.0,
        order=2,
        sample_rate=SAMPLE_RATE,
    ) * np.float32(0.62)

    s_core = synth_agro_snare(
        duration=0.23, tone_hz=215.0, drive=2.5, sample_rate=SAMPLE_RATE
    )
    anvil = _synth_metal_anvil(duration=0.23, seed=seed + 3)
    s_len = min(s_core.shape[0], anvil.shape[0])
    s_anvil = s_core.copy()
    s_anvil[:s_len] = (
        s_core[:s_len] * np.float32(0.76) + anvil[:s_len] * np.float32(0.38)
    ).astype(np.float32)
    s_anvil = soft_clip(s_anvil, drive=1.35)

    s_rim = highpass_filter(
        _synth_metal_anvil(duration=0.11, seed=seed + 7),
        cutoff_hz=720.0,
        order=2,
        sample_rate=SAMPLE_RATE,
    ) * np.float32(0.68)

    h_closed = synth_trap_hihat(
        duration=0.052, pitch_scale=1.08, open_hat=False, seed=seed + 11, sample_rate=SAMPLE_RATE
    )
    h_open = synth_trap_hihat(
        duration=0.22, pitch_scale=0.96, open_hat=True, seed=seed + 13, sample_rate=SAMPLE_RATE
    )
    clang = _synth_metal_anvil(duration=0.34, seed=seed + 19)
    shaker = highpass_filter(
        synth_trap_hihat(
            duration=0.036,
            pitch_scale=1.34,
            open_hat=False,
            seed=seed + 23,
            sample_rate=SAMPLE_RATE,
        ),
        cutoff_hz=5800.0,
        order=2,
        sample_rate=SAMPLE_RATE,
    ) * np.float32(0.45)

    return IndustrialDrumBank(
        kick_heavy=k_heavy.astype(np.float32),
        kick_ghost=k_ghost.astype(np.float32),
        snare_anvil=s_anvil.astype(np.float32),
        snare_rim=s_rim.astype(np.float32),
        hat_closed=h_closed.astype(np.float32),
        hat_open=h_open.astype(np.float32),
        clang_metal=clang.astype(np.float32),
        shaker_tick=shaker.astype(np.float32),
    )


# ---------------------------------------------------------------------------
# 2. Industrial Drums (`PatternChainSequencer` + `ProbabilityFillGrid`)
# ---------------------------------------------------------------------------


def _build_drum_templates() -> dict[str, list[StepEvent]]:
    """Build reusable 1-bar industrial percussion StepEvent templates."""
    intro_pat = [
        StepEvent(0, "kick", velocity=0.72),
        StepEvent(8, "kick_g", velocity=0.58),
        StepEvent(4, "rim", velocity=0.46, pan=-0.16),
        StepEvent(12, "rim", velocity=0.52, pan=0.18),
        StepEvent(14, "tick", velocity=0.42, prob=0.75, pan=0.24),
    ]
    drive_a = [
        StepEvent(0, "kick", velocity=1.00),
        StepEvent(4, "snare", velocity=0.94),
        StepEvent(7, "kick_g", velocity=0.62, prob=0.88),
        StepEvent(8, "kick", velocity=0.96),
        StepEvent(10, "clang", velocity=0.50, pan=0.28, condition="2:2"),
        StepEvent(12, "snare", velocity=0.98),
        StepEvent(14, "kick_g", velocity=0.56, prob=0.72),
        StepEvent(15, "rim", velocity=0.44, prob=0.65, pan=-0.22),
    ]
    drive_b = [
        StepEvent(0, "kick", velocity=1.00),
        StepEvent(3, "kick_g", velocity=0.58),
        StepEvent(4, "snare", velocity=0.96),
        StepEvent(6, "clang", velocity=0.56, pan=-0.26),
        StepEvent(8, "kick", velocity=0.98),
        StepEvent(10, "kick", velocity=0.84),
        StepEvent(12, "snare", velocity=1.00),
        StepEvent(14, "rim", velocity=0.54, pan=0.20),
    ]
    surge_a = [
        StepEvent(0, "kick", velocity=1.02),
        StepEvent(2, "tick", velocity=0.52, pan=-0.18),
        StepEvent(4, "snare", velocity=0.98),
        StepEvent(6, "kick", velocity=0.88),
        StepEvent(8, "kick", velocity=1.00),
        StepEvent(11, "clang", velocity=0.62, pan=0.30),
        StepEvent(12, "snare", velocity=1.02),
        StepEvent(14, "kick", velocity=0.82),
    ]
    climax_a = [
        StepEvent(0, "kick", velocity=1.04),
        StepEvent(3, "kick_g", velocity=0.68),
        StepEvent(4, "snare", velocity=1.02),
        StepEvent(6, "kick", velocity=0.90),
        StepEvent(8, "kick", velocity=1.02),
        StepEvent(10, "clang", velocity=0.66, pan=-0.28),
        StepEvent(12, "snare", velocity=1.04),
        StepEvent(14, "kick", velocity=0.86),
        StepEvent(15, "snare", velocity=0.54, prob=0.70, pan=0.14),
    ]
    break_tick = [
        StepEvent(0, "rim", velocity=0.34, pan=-0.18),
        StepEvent(6, "tick", velocity=0.32, prob=0.72, pan=0.22),
        StepEvent(12, "rim", velocity=0.30, prob=0.82, pan=0.16),
    ]
    fill_pat = [
        StepEvent(0, "kick", velocity=0.98),
        StepEvent(4, "snare", velocity=0.94),
        StepEvent(8, "kick", velocity=0.92),
        StepEvent(10, "snare", velocity=0.76, pan=-0.16),
        StepEvent(12, "snare", velocity=0.92, ratchet=2, pan=0.12),
        StepEvent(14, "snare", velocity=0.98, ratchet=2, pan=-0.08),
        StepEvent(15, "clang", velocity=0.84, pan=0.22),
    ]
    outro_taper = [
        StepEvent(0, "kick_g", velocity=0.58),
        StepEvent(8, "rim", velocity=0.36, pan=-0.14),
    ]
    return {
        "INTRO": intro_pat,
        "DRIVE_A": drive_a,
        "DRIVE_B": drive_b,
        "SURGE_A": surge_a,
        "CLIMAX": climax_a,
        "BREAK_TICK": break_tick,
        "FILL": fill_pat,
        "OUTRO": outro_taper,
    }


def render_drums_ind_timeline(  # pylint: disable=too-many-locals,too-many-statements
    bank: IndustrialDrumBank,
    *,
    seed: int = 6421,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Render 155-bar industrial drums & kick/snare triggers via PatternChainSequencer."""
    rr_kick = VelocityRoundRobinVoice(
        bank.kick_heavy,
        layers=4,
        pitch_cents=6.0,
        lpf_min_hz=4200.0,
        lpf_max_hz=15500.0,
        seed=seed,
    )
    rr_snare = VelocityRoundRobinVoice(
        bank.snare_anvil,
        layers=4,
        pitch_cents=9.0,
        lpf_min_hz=3600.0,
        lpf_max_hz=15000.0,
        seed=seed + 1,
    )
    rr_rim = VelocityRoundRobinVoice(
        bank.snare_rim,
        layers=4,
        pitch_cents=12.0,
        lpf_min_hz=3200.0,
        lpf_max_hz=14000.0,
        seed=seed + 2,
    )
    rr_clang = VelocityRoundRobinVoice(
        bank.clang_metal,
        layers=3,
        pitch_cents=14.0,
        lpf_min_hz=3800.0,
        lpf_max_hz=14500.0,
        seed=seed + 3,
    )
    rr_hat = VelocityRoundRobinVoice(
        bank.hat_closed,
        layers=4,
        pitch_cents=11.0,
        lpf_min_hz=5200.0,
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

    # Exact 155-bar declarative hardware pattern chain:
    #   1-8:   CUTOUT (4) + INTRO (4)
    #   9-16:  INTRO (7) + FILL (1)
    #   17-44: DRIVE_A (16) + DRIVE_B (12)  [28 bars]
    #   45-60: Breakdown I — BREAK_TICK (6) + CUTOUT (10)  [quiet for clarinet/guitar]
    #   61-96: Turbine Surge — SURGE_A (20) + DRIVE_B (16) [36 bars]
    #   97-116: Breakdown II — BREAK_TICK (4) + CUTOUT (12) + INTRO (3) + FILL (1) [20 bars]
    #   117-144: Iron Atrium Climax — CLIMAX (28) [28 bars]
    #   145-148: Guitar Coda — CUTOUT (3) + OUTRO (1) [4 bars]
    #   149-155: Late Outro — CUTOUT (7) [7 bars]
    chain: tuple[ChainSlot, ...] = (
        ChainSlot("CUTOUT", repeats=4, fill_every=0),
        ChainSlot("INTRO", repeats=4, gain=0.62, fill_every=0),
        ChainSlot("INTRO", repeats=7, gain=0.84, fill_every=0),
        ChainSlot("FILL", repeats=1, gain=0.92, fill_every=0),
        ChainSlot(
            "DRIVE_A",
            repeats=16,
            gain=0.98,
            mutate_on_repeat=True,
            mutation_mode="syncopate",
            fill_every=8,
        ),
        ChainSlot(
            "DRIVE_B",
            repeats=12,
            gain=1.02,
            mutate_on_repeat=True,
            mutation_mode="evolve",
            fill_every=4,
        ),
        ChainSlot("BREAK_TICK", repeats=6, gain=0.48, fill_every=0),
        ChainSlot("CUTOUT", repeats=10, fill_every=0),
        ChainSlot(
            "SURGE_A",
            repeats=20,
            gain=1.04,
            mutate_on_repeat=True,
            mutation_mode="syncopate",
            fill_every=8,
        ),
        ChainSlot(
            "DRIVE_B",
            repeats=16,
            gain=1.06,
            mutate_on_repeat=True,
            mutation_mode="evolve",
            fill_every=4,
        ),
        ChainSlot("BREAK_TICK", repeats=4, gain=0.42, fill_every=0),
        ChainSlot("CUTOUT", repeats=12, fill_every=0),
        ChainSlot("INTRO", repeats=3, gain=0.58, fill_every=0),
        ChainSlot("FILL", repeats=1, gain=0.96, fill_every=0),
        ChainSlot(
            "CLIMAX",
            repeats=28,
            gain=1.08,
            mutate_on_repeat=True,
            mutation_mode="evolve",
            fill_every=8,
        ),
        ChainSlot("CUTOUT", repeats=3, fill_every=0),
        ChainSlot("OUTRO", repeats=1, gain=0.54, fill_every=0),
        ChainSlot("CUTOUT", repeats=7, fill_every=0),
    )

    seq = PatternChainSequencer(
        SAMPLES_PER_BAR,
        steps_per_bar=16,
        fill_every=8,
        fill_pattern_id="FILL",
        harmony=HARMONY_TRACK,
        swing=0.515,
        jitter_ms=1.1,
        seed=seed + 10,
        sample_rate=SAMPLE_RATE,
    )

    drums_core = seq.render_chain(chain, templates, voice_fn=_voice_fn)
    kick_trig = seq.render_chain(chain, templates, voice_fn=_kick_only_fn)
    snare_trig = seq.render_chain(chain, templates, voice_fn=_snare_only_fn)

    assert drums_core.shape[0] == TOTAL_SAMPLES

    # Layer ProbabilityFillGrid conditional Euclidean hats & pre-drop 16th->32nd pressure ramps
    fill_grid = ProbabilityFillGrid(
        SAMPLES_PER_BAR,
        steps_per_bar=16,
        swing=0.515,
        jitter_ms=0.9,
        seed=seed + 30,
        sample_rate=SAMPLE_RATE,
    )
    hat_grid_events = fill_grid.build_bar_grid(
        hat_pulses=11,
        snare_pulses=5,
        hat_note="hat",
        snare_note="rim",
        ramp_beats=1.5,
        fill_condition="fill",
    )
    pre_drop_fill_bars = {15, 31, 43, 59, 75, 95, 115, 131, 143}

    # Render Euclidean hat/pressure grid only over active drive/surge/climax + Bar 60/116 risers
    hat_active_spans: tuple[tuple[int, int, float], ...] = (
        (9, 16, 0.56),
        (17, 44, 0.78),
        (59, 60, 0.62),   # Tension ramp out of Breakdown I into Drop II
        (61, 96, 0.86),
        (113, 116, 0.72), # Tension ramp out of Breakdown II into Climax
        (117, 144, 0.92),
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
            swing=0.515,
            jitter_ms=0.9,
            voice_fn=_voice_fn,
            fill_bars=local_fills,
            bar_offset=b0 - 1,
            seed=seed + 50 + b0,
            sample_rate=SAMPLE_RATE,
        )
        s0 = bar_to_sample(b0 - 1)
        s1 = bar_to_sample(b1)
        hat_layer[s0:s1] += seg_hats * np.float32(gain_span)

    # Add choked metallic open/closed hat accents on offbeats during Drive, Surge & Climax
    choke_events: list[tuple[int, np.ndarray, float, float]] = []
    for bar_num in range(17, 145):
        if is_bass_dropout_bar(bar_num):
            continue
        b_s0 = bar_to_sample(bar_num - 1)
        choke_events.append((b_s0 + step_to_sample(2), bank.hat_open, 0.34, 0.22))
        choke_events.append((b_s0 + step_to_sample(4), bank.hat_closed, 0.38, -0.18))
        choke_events.append((b_s0 + step_to_sample(10), bank.hat_open, 0.36, -0.24))
        choke_events.append((b_s0 + step_to_sample(12), bank.hat_closed, 0.40, 0.20))
    choked_hats = render_choke_group(choke_events, TOTAL_SAMPLES, choke_fade_ms=4.5)

    drums_raw = (drums_core + hat_layer * np.float32(0.55) + choked_hats * np.float32(0.45)).astype(
        np.float32
    )
    # Punchy industrial transient sculpting + New York parallel drum glue
    drums_shaped = transient_shaper(
        drums_raw, attack_boost=0.28, sustain_cut=0.18, sample_rate=SAMPLE_RATE
    )
    drums_glued = parallel_drum_glue(
        drums_shaped, threshold_db=-17.5, ratio=4.2, wet=0.28, sample_rate=SAMPLE_RATE
    )
    return (
        drums_glued.astype(np.float32),
        kick_trig.astype(np.float32),
        snare_trig.astype(np.float32),
    )


# ---------------------------------------------------------------------------
# 3. Industrial Sub + Flanged Mid Bass (`bass_synth`)
# ---------------------------------------------------------------------------


def _bass_pattern_for_section(bar_num: int) -> tuple[tuple[int, float, int, float], ...]:
    """Return (step, dur_steps, octave_shift, velocity) industrial bass rhythm for bar_num."""
    if bar_num <= 16:
        # Bar 9-16 Intro pulse
        return (
            (0, 3.5, 0, 0.86),
            (6, 2.0, 0, 0.72),
            (8, 3.5, 0, 0.88),
            (14, 1.8, 12, 0.62),
        )
    if bar_num <= 44:
        # Drive I: relentless mechanical 16th-locked industrial bass
        return (
            (0, 2.8, 0, 1.00),
            (3, 1.5, 0, 0.78),
            (6, 1.8, 12, 0.76),
            (8, 2.8, 0, 0.98),
            (11, 1.5, 0, 0.80),
            (14, 1.8, 7, 0.74),
        )
    if bar_num <= 96:
        # Turbine Surge (Drop II): heavier D Phrygian syncopation
        return (
            (0, 2.5, 0, 1.04),
            (3, 1.5, 1, 0.82),
            (6, 1.8, 0, 0.88),
            (8, 2.5, 0, 1.02),
            (10, 1.8, 12, 0.84),
            (13, 1.5, 0, 0.80),
            (15, 0.9, 1, 0.68),
        )
    if bar_num <= 144:
        # Iron Atrium Climax: maximum industrial weight
        return (
            (0, 2.5, 0, 1.06),
            (3, 1.4, 0, 0.86),
            (5, 1.4, 12, 0.80),
            (8, 2.6, 0, 1.04),
            (10, 1.8, 7, 0.84),
            (12, 1.6, 0, 0.92),
            (14, 1.8, 12, 0.82),
        )
    # Bar 148 gentle final bass exhale (bars 145-147 are silent for guitar coda; 149-155 strict 0.0)
    return ((0, 6.0, 0, 0.56),)


def render_bass_synth_timeline(  # pylint: disable=too-many-locals
    *,
    seed: int = 6451,
) -> tuple[np.ndarray, list[dict]]:
    """Render 155-bar bass_synth with strict 0.0 dropouts & AccentFlangerDriveMacro sweeps."""
    sub_buf = make_stereo_buffer(TOTAL_SAMPLES)
    mid_buf = make_stereo_buffer(TOTAL_SAMPLES)

    for bar_num in range(1, TOTAL_BARS + 1):
        # Strictly skip intro bars 1-8, guitar coda bars 145-147, and all bass dropout bars
        if bar_num <= 8 or (145 <= bar_num <= 147) or is_bass_dropout_bar(bar_num):
            continue

        b_s0 = bar_to_sample(bar_num - 1)
        is_phryg = (61 <= bar_num <= 96) or (117 <= bar_num <= 144)
        roots = BASS_ROOTS_PHRYGIAN if is_phryg else BASS_ROOTS_DORIAN
        root_note = roots[(bar_num - 1) % len(roots)]
        base_hz = freq_of(root_note)

        pat = _bass_pattern_for_section(bar_num)
        for idx, (st, d_st, semi_off, vel) in enumerate(pat):
            start_s = b_s0 + step_to_sample(st)
            dur_s = step_duration_s(d_st)
            # Keep sub fundamental strictly in D1..C2 range (< 120 Hz)
            sub_hz = base_hz * (2.0 ** ((semi_off % 12) / 12.0)) if semi_off in (0, 1) else base_hz
            mid_hz = base_hz * 2.0 * (2.0 ** (semi_off / 12.0))

            sub_note = synth_sub_bass(
                sub_hz,
                duration=dur_s,
                attack_s=0.006,
                punch_start_hz=sub_hz * 1.95,
                punch_ms=18.0,
                sample_rate=SAMPLE_RATE,
            )
            mix_into(sub_buf, sub_note, start_s, gain=0.92 * vel, pan=0.0)

            cutoff = 720.0 if bar_num <= 44 else (940.0 if bar_num <= 96 else 1120.0)
            pwm_note = synth_pwm_bass(
                mid_hz,
                duration=dur_s * 0.95,
                cutoff_hz=cutoff,
                resonance=0.38,
                pulse_width=0.30,
                sample_rate=SAMPLE_RATE,
            )
            fm_note = synth_fm_bass(
                mid_hz,
                duration=dur_s * 0.92,
                mod_ratio=1.0,
                mod_index=2.8 if bar_num <= 44 else 3.6,
                mod_decay_s=0.044,
                cutoff_hz=cutoff * 2.2,
                sub_mix=0.0,
                velocity=vel,
                seed=seed + bar_num * 17 + idx,
                sample_rate=SAMPLE_RATE,
            )
            m_len = min(pwm_note.shape[0], fm_note.shape[0])
            mid_note = (
                pwm_note[:m_len] * np.float32(0.58) + fm_note[:m_len] * np.float32(0.42)
            ).astype(np.float32)
            mix_into(mid_buf, mid_note, start_s, gain=0.52 * vel, pan=0.0)

    # Keep sub core strictly mono < 118 Hz and mid-bass strictly > 122 Hz
    sub_clean = lowpass_filter(sub_buf, cutoff_hz=118.0, order=4, sample_rate=SAMPLE_RATE)
    sub_m = 0.5 * (sub_clean[:, 0] + sub_clean[:, 1])
    sub_clean = np.stack((sub_m, sub_m), axis=1).astype(np.float32)

    mid_clean = highpass_filter(mid_buf, cutoff_hz=122.0, order=3, sample_rate=SAMPLE_RATE)
    mid_clean = lowpass_filter(mid_clean, cutoff_hz=2600.0, order=2, sample_rate=SAMPLE_RATE)

    # Apply AccentFlangerDriveMacro sweeps on industrial mid-bass peak windows (> 122 Hz only!)
    flanger_windows: tuple[tuple[int, int, str, float, float], ...] = (
        (37, 44, "Drive I Flanger Pressure Build", 1.45, 2.85),
        (73, 80, "Turbine Surge Flanger Accent I", 1.60, 3.25),
        (89, 96, "Turbine Surge Pre-Breakdown Sweep", 1.55, 3.40),
        (129, 144, "Iron Atrium Climax Overdrive Macro", 1.70, 3.65),
    )
    macro_telemetry: list[dict] = []
    for idx, (b0, b1, label, d_start, d_end) in enumerate(flanger_windows):
        s0 = bar_to_sample(b0 - 1)
        s1 = bar_to_sample(b1)
        macro = AccentFlangerDriveMacro(
            SAMPLES_PER_BAR,
            rate_schedule=((4.0, "1/4"), (4.0, "1/8")),
            lfo_shape="triangle",
            flanger_base_ms=1.8,
            flanger_depth_ms=3.6,
            flanger_feedback=0.38,
            flanger_mix=0.46,
            bp_low_hz=320.0,
            bp_high_hz=2400.0,
            bp_mix=0.26,
            drive_start=d_start,
            drive_end=d_end,
            drive_curve="exp",
            seed=seed + 100 + idx * 13,
            sample_rate=SAMPLE_RATE,
        )
        mid_clean[s0:s1] = macro.apply(mid_clean[s0:s1], wet=0.68)
        macro_telemetry.append(
            macro.render_automation(
                s1 - s0,
                start_bar=b0,
                label=label,
                track="bass_synth",
            )
        )

    combined = (sub_clean + mid_clean * np.float32(0.86)).astype(np.float32)
    combined = stereo_width_sculpt(
        combined, sub_mono_hz=120.0, mid_width=1.18, high_width=1.24, sample_rate=SAMPLE_RATE
    )

    # Clean 14 ms fade-out at end of Bar 44, Bar 96, and Bar 148 right before strict 0.0 windows
    fade_n = int(round(0.014 * float(SAMPLE_RATE)))
    for pre_bar in (44, 96, 148):
        end_s = bar_to_sample(pre_bar)
        if end_s >= fade_n:
            ramp = 0.5 * (1.0 + np.cos(np.linspace(0.0, math.pi, fade_n, dtype=np.float32)))
            combined[end_s - fade_n : end_s] *= ramp[:, np.newaxis]

    return combined.astype(np.float32), macro_telemetry


# ---------------------------------------------------------------------------
# 4. Chalumeau Clarinet Lead (`clarinet_lead`)
# ---------------------------------------------------------------------------

# 4-bar D Dorian chalumeau motif (rich lower register D3..C4..F4 with generous space)
CLARINET_DORIAN_4BAR: tuple[tuple[int, int, str, float, float, str | None], ...] = (
    (0, 0, "D4", 5.5, 0.86, None),
    (0, 8, "F4", 3.5, 0.82, "D4"),
    (0, 12, "E4", 3.5, 0.78, "F4"),
    (1, 0, "B3", 5.0, 0.80, "E4"),
    (1, 8, "D4", 4.5, 0.84, "B3"),
    (2, 0, "C4", 5.5, 0.82, None),
    (2, 8, "A3", 4.0, 0.78, "C4"),
    (2, 13, "G3", 2.5, 0.74, None),
    (3, 0, "A3", 7.0, 0.86, "G3"),
    (3, 10, "C4", 4.0, 0.76, "A3"),
)

# 4-bar D Phrygian industrial surge motif (Eb4 tension + brooding low chalumeau falls)
CLARINET_PHRYGIAN_4BAR: tuple[tuple[int, int, str, float, float, str | None], ...] = (
    (0, 0, "D4", 4.5, 0.92, None),
    (0, 6, "Eb4", 4.5, 0.90, "D4"),
    (0, 12, "C4", 3.2, 0.84, "Eb4"),
    (1, 0, "Bb3", 5.5, 0.86, "C4"),
    (1, 8, "G3", 4.5, 0.82, "Bb3"),
    (2, 0, "F4", 4.5, 0.92, None),
    (2, 6, "Eb4", 3.5, 0.88, "F4"),
    (2, 10, "D4", 4.5, 0.86, "Eb4"),
    (3, 0, "A3", 6.5, 0.90, "D4"),
    (3, 10, "C4", 4.0, 0.82, "A3"),
)

# Sparse haunting breakdown clarinet lament (Bars 45-52 and 97-104)
CLARINET_CHAMBER_4BAR: tuple[tuple[int, int, str, float, float, str | None], ...] = (
    (0, 0, "D3", 7.5, 0.84, None),
    (0, 10, "A3", 5.0, 0.80, "D3"),
    (1, 0, "Bb3", 6.5, 0.82, "A3"),
    (1, 10, "G3", 4.5, 0.76, "Bb3"),
    (2, 0, "F3", 7.5, 0.84, None),
    (2, 10, "E3", 4.5, 0.74, "F3"),
    (3, 0, "A3", 9.0, 0.86, "E3"),
)

# Climax octave-lifted reed statement (Bars 117-144)
CLARINET_CLIMAX_4BAR: tuple[tuple[int, int, str, float, float, str | None], ...] = (
    (0, 0, "D5", 4.5, 0.94, None),
    (0, 6, "Eb5", 4.5, 0.92, "D5"),
    (0, 12, "C5", 3.2, 0.86, "Eb5"),
    (1, 0, "Bb4", 5.5, 0.88, "C5"),
    (1, 8, "G4", 4.5, 0.84, "Bb4"),
    (2, 0, "F5", 4.5, 0.94, None),
    (2, 6, "Eb5", 3.5, 0.90, "F5"),
    (2, 10, "D5", 4.5, 0.88, "Eb5"),
    (3, 0, "A4", 6.5, 0.90, "D5"),
    (3, 10, "C5", 4.0, 0.84, "A4"),
)


def _render_clarinet_phrase(  # pylint: disable=too-many-arguments,too-many-locals
    buf: np.ndarray,
    motif: Sequence[tuple[int, int, str, float, float, str | None]],
    start_bar_1based: int,
    end_bar_1based: int,
    *,
    reed_pressure: float = 0.60,
    breathiness: float = 0.17,
    formant_pair: tuple[str, str] | None = None,
    gain: float = 0.88,
    pan: float = -0.08,
    seed: int = 6501,
) -> None:
    """Place a 4-bar chalumeau clarinet motif repeatedly across [start_bar, end_bar]."""
    for bar_num in range(start_bar_1based, end_bar_1based + 1):
        cycle_bar = (bar_num - 1) % 4
        b_s0 = bar_to_sample(bar_num - 1)
        for idx, (m_bar, st, note_name, d_st, vel, slide_note) in enumerate(motif):
            if m_bar != cycle_bar:
                continue
            start_s = b_s0 + step_to_sample(st)
            dur_s = step_duration_s(d_st)
            f0 = freq_of(note_name)
            slide_f = freq_of(slide_note) if slide_note is not None else None
            note_audio = synth_clarinet_chalumeau(
                f0,
                duration=dur_s,
                reed_pressure=reed_pressure,
                breathiness=breathiness,
                chiff_amount=0.22,
                even_leak=0.06,
                slide_from_freq=slide_f,
                glide_ms=52.0,
                vibrato_hz=5.0,
                vibrato_depth=0.0048,
                vibrato_delay_s=0.14,
                attack_s=0.034,
                release_s=0.058,
                formant_start=formant_pair[0] if formant_pair else None,
                formant_end=formant_pair[1] if formant_pair else None,
                formant_mix=0.38,
                velocity=vel,
                seed=seed + bar_num * 31 + idx,
                sample_rate=SAMPLE_RATE,
            )
            mix_into(buf, note_audio, start_s, gain=gain, pan=pan)


def render_clarinet_lead_timeline(*, seed: int = 6511) -> np.ndarray:
    """Render 155-bar chalumeau clarinet lead with formant morphs & FormantGrainMutator accents."""
    buf = make_stereo_buffer(TOTAL_SAMPLES)

    # Intro (Bars 5-16): solitary chalumeau melody emerging in the atrium
    _render_clarinet_phrase(
        buf,
        CLARINET_CHAMBER_4BAR,
        5,
        16,
        reed_pressure=0.52,
        breathiness=0.20,
        formant_pair=("hollow", "oo"),
        gain=0.78,
        seed=seed,
    )
    # Drive I (Bars 17-44): D Dorian clarinet melody
    _render_clarinet_phrase(
        buf,
        CLARINET_DORIAN_4BAR,
        17,
        44,
        reed_pressure=0.62,
        breathiness=0.16,
        formant_pair=("hollow", "eh"),
        gain=0.86,
        seed=seed + 100,
    )
    # Breakdown I first half (Bars 45-52): hollow chalumeau (resting 53-60 for guitar)
    _render_clarinet_phrase(
        buf,
        CLARINET_CHAMBER_4BAR,
        45,
        52,
        reed_pressure=0.54,
        breathiness=0.22,
        formant_pair=("oo", "hollow"),
        gain=0.90,
        pan=-0.04,
        seed=seed + 200,
    )
    # Turbine Surge (Bars 61-96): D Phrygian industrial reed
    _render_clarinet_phrase(
        buf,
        CLARINET_PHRYGIAN_4BAR,
        61,
        96,
        reed_pressure=0.68,
        breathiness=0.16,
        formant_pair=("hollow", "metal"),
        gain=0.88,
        seed=seed + 300,
    )
    # Breakdown II first half (Bars 97-104): haunting chamber clarinet (resting 105-112)
    _render_clarinet_phrase(
        buf,
        CLARINET_CHAMBER_4BAR,
        97,
        104,
        reed_pressure=0.50,
        breathiness=0.24,
        formant_pair=("dark", "oo"),
        gain=0.88,
        pan=-0.06,
        seed=seed + 400,
    )
    # Iron Atrium Climax (Bars 117-144): soaring octave-lifted reed lead
    _render_clarinet_phrase(
        buf,
        CLARINET_CLIMAX_4BAR,
        117,
        144,
        reed_pressure=0.72,
        breathiness=0.15,
        formant_pair=("eh", "hollow"),
        gain=0.86,
        seed=seed + 500,
    )
    # Late Outro (Bars 149-153): fading solitary chalumeau (resting 145-147 for guitar coda)
    _render_clarinet_phrase(
        buf,
        CLARINET_CHAMBER_4BAR,
        149,
        153,
        reed_pressure=0.46,
        breathiness=0.24,
        formant_pair=("oo", "dark"),
        gain=0.66,
        pan=0.0,
        seed=seed + 600,
    )

    # Apply FormantGrainMutator accents during Surge B (Bars 77-92) and Climax B (Bars 129-144)
    mutator_a = FormantGrainMutator(
        samples_per_bar=SAMPLES_PER_BAR,
        cell_subdiv=8,
        mutation_prob=0.28,
        glide_semitones=(-5.0, -2.0, 2.0, 5.0, 7.0),
        formant_states=("hollow", "oo", "eh", "metal", "dark"),
        reverse_prob=0.18,
        glide_prob=0.36,
        formant_q=3.8,
        stereo_split_hz=150.0,
        pan_spread=0.42,
        mix=0.34,
        seed=seed + 701,
        sample_rate=SAMPLE_RATE,
    )
    s_m0, s_m1 = bar_to_sample(76), bar_to_sample(92)
    buf[s_m0:s_m1] = mutator_a.process(buf[s_m0:s_m1])

    mutator_b = FormantGrainMutator(
        samples_per_bar=SAMPLES_PER_BAR,
        cell_subdiv=8,
        mutation_prob=0.34,
        glide_semitones=(-5.0, 2.0, 5.0, 7.0, 12.0),
        formant_states=("hollow", "eh", "glass", "metal"),
        reverse_prob=0.22,
        glide_prob=0.38,
        formant_q=4.0,
        stereo_split_hz=150.0,
        pan_spread=0.48,
        mix=0.40,
        seed=seed + 709,
        sample_rate=SAMPLE_RATE,
    )
    s_c0, s_c1 = bar_to_sample(128), bar_to_sample(144)
    buf[s_c0:s_c1] = mutator_b.process(buf[s_c0:s_c1])

    # Gentle formant_filter_morph breath over Breakdown I & II clarinet phrases
    for b0, b1, f_a, f_b in ((45, 52, "oo", "hollow"), (97, 104, "dark", "eh")):
        sa, sb = bar_to_sample(b0 - 1), bar_to_sample(b1)
        buf[sa:sb] = formant_filter_morph(
            buf[sa:sb],
            start_state=f_a,
            end_state=f_b,
            q_factor=3.6,
            mix=0.28,
            curve="cosine",
            dry_highpass_hz=120.0,
            sample_rate=SAMPLE_RATE,
        )

    return buf.astype(np.float32)


# ---------------------------------------------------------------------------
# 5. Close-Miked Guitar Interlude (`guitar_interlude`)
# ---------------------------------------------------------------------------

# Breakdown I (Bars 53-60, 8 bars): dry intimate D Dorian/Phrygian acoustic picking + finger slides
GUITAR_INTERLUDE_1_EVENTS: tuple[CloseGuitarEvent, ...] = (
    # Bar 0 (Bar 53): Dm9
    CloseGuitarEvent(0, 0.0, "D3", 5.0, 0.84, 0.56, slide_in=False),
    CloseGuitarEvent(0, 3.0, "A3", 4.0, 0.76, 0.52),
    CloseGuitarEvent(0, 6.0, "F4", 5.0, 0.82, 0.58, slide_in=True),
    CloseGuitarEvent(0, 10.0, "E4", 3.5, 0.74, 0.50),
    CloseGuitarEvent(0, 13.0, "C4", 3.0, 0.72, 0.48),
    # Bar 1 (Bar 54): Ebmaj7
    CloseGuitarEvent(1, 0.0, "Eb3", 5.5, 0.82, 0.54, slide_in=True),
    CloseGuitarEvent(1, 4.0, "Bb3", 4.0, 0.74, 0.50),
    CloseGuitarEvent(1, 7.0, "G4", 5.0, 0.84, 0.60, slide_from_note="F4"),
    CloseGuitarEvent(1, 12.0, "D4", 4.0, 0.76, 0.50),
    # Bar 2 (Bar 55): Fmaj7
    CloseGuitarEvent(2, 0.0, "F3", 5.0, 0.82, 0.54, slide_in=True),
    CloseGuitarEvent(2, 3.0, "C4", 4.0, 0.75, 0.50),
    CloseGuitarEvent(2, 6.0, "A4", 5.0, 0.84, 0.58, slide_in=True),
    CloseGuitarEvent(2, 11.0, "E4", 4.5, 0.74, 0.48),
    # Bar 3 (Bar 56): Am7
    CloseGuitarEvent(3, 0.0, "A2", 6.0, 0.84, 0.52, slide_in=True),
    CloseGuitarEvent(3, 4.0, "E3", 4.5, 0.74, 0.48),
    CloseGuitarEvent(3, 8.0, "G4", 4.5, 0.80, 0.56, slide_from_note="E4"),
    CloseGuitarEvent(3, 12.0, "E4", 4.0, 0.72, 0.46),
    # Bar 4 (Bar 57): Dm9 answer
    CloseGuitarEvent(4, 0.0, "D3", 5.0, 0.85, 0.58, slide_in=True),
    CloseGuitarEvent(4, 4.0, "A3", 4.0, 0.76, 0.52),
    CloseGuitarEvent(4, 8.0, "F4", 4.0, 0.82, 0.56, slide_in=True),
    CloseGuitarEvent(4, 11.0, "G4", 3.0, 0.78, 0.54),
    CloseGuitarEvent(4, 14.0, "E4", 2.5, 0.70, 0.46),
    # Bar 5 (Bar 58): Ebmaj7
    CloseGuitarEvent(5, 0.0, "Eb3", 5.5, 0.82, 0.56, slide_in=True),
    CloseGuitarEvent(5, 4.0, "Bb3", 4.0, 0.76, 0.50),
    CloseGuitarEvent(5, 8.0, "D4", 5.0, 0.80, 0.54, slide_in=True),
    CloseGuitarEvent(5, 13.0, "G4", 3.5, 0.76, 0.52),
    # Bar 6 (Bar 59): Fmaj7
    CloseGuitarEvent(6, 0.0, "F3", 5.0, 0.82, 0.54, slide_in=True),
    CloseGuitarEvent(6, 4.0, "C4", 4.5, 0.76, 0.50),
    CloseGuitarEvent(6, 8.0, "E4", 4.5, 0.80, 0.56, slide_from_note="D4"),
    CloseGuitarEvent(6, 12.0, "A4", 4.0, 0.78, 0.54),
    # Bar 7 (Bar 60): Am7 suspended exit into Drop II
    CloseGuitarEvent(7, 0.0, "A2", 6.5, 0.84, 0.54, slide_in=True),
    CloseGuitarEvent(7, 4.0, "E4", 5.0, 0.78, 0.52),
    CloseGuitarEvent(7, 9.0, "C4", 5.5, 0.72, 0.46),
)

# Breakdown II (Bars 105-112, 8 bars): darker D Phrygian intimate picking + expressive fret slides
GUITAR_INTERLUDE_2_EVENTS: tuple[CloseGuitarEvent, ...] = (
    # Bar 0 (Bar 105): Dm9
    CloseGuitarEvent(0, 0.0, "D3", 5.5, 0.84, 0.56, slide_in=False),
    CloseGuitarEvent(0, 4.0, "A3", 4.5, 0.76, 0.52),
    CloseGuitarEvent(0, 8.0, "F4", 4.5, 0.82, 0.58, slide_from_note="D4"),
    CloseGuitarEvent(0, 12.0, "E4", 4.0, 0.74, 0.50),
    # Bar 1 (Bar 106): Ebmaj7
    CloseGuitarEvent(1, 0.0, "Eb3", 5.5, 0.84, 0.56, slide_in=True),
    CloseGuitarEvent(1, 3.0, "Bb3", 4.5, 0.76, 0.50),
    CloseGuitarEvent(1, 7.0, "D4", 5.0, 0.80, 0.54, slide_in=True),
    CloseGuitarEvent(1, 12.0, "G4", 4.0, 0.78, 0.56),
    # Bar 2 (Bar 107): Fmaj7
    CloseGuitarEvent(2, 0.0, "F3", 5.5, 0.82, 0.54, slide_in=True),
    CloseGuitarEvent(2, 4.0, "C4", 4.5, 0.76, 0.52),
    CloseGuitarEvent(2, 8.0, "A4", 4.5, 0.84, 0.58, slide_from_note="G4"),
    CloseGuitarEvent(2, 13.0, "F4", 3.5, 0.74, 0.48),
    # Bar 3 (Bar 108): Am7
    CloseGuitarEvent(3, 0.0, "A2", 6.0, 0.84, 0.54, slide_in=True),
    CloseGuitarEvent(3, 4.0, "E3", 4.5, 0.74, 0.48),
    CloseGuitarEvent(3, 8.0, "C4", 5.0, 0.78, 0.54, slide_in=True),
    CloseGuitarEvent(3, 12.0, "E4", 4.0, 0.74, 0.48),
    # Bar 4 (Bar 109): Dm9 climb
    CloseGuitarEvent(4, 0.0, "D3", 5.0, 0.86, 0.58, slide_in=True),
    CloseGuitarEvent(4, 3.0, "F3", 4.0, 0.76, 0.50),
    CloseGuitarEvent(4, 6.0, "A3", 4.5, 0.80, 0.54),
    CloseGuitarEvent(4, 10.0, "D4", 5.0, 0.84, 0.58, slide_from_note="C4"),
    # Bar 5 (Bar 110): Ebmaj7
    CloseGuitarEvent(5, 0.0, "Eb3", 5.5, 0.84, 0.56, slide_in=True),
    CloseGuitarEvent(5, 4.0, "G3", 4.5, 0.76, 0.50),
    CloseGuitarEvent(5, 8.0, "Bb3", 4.5, 0.80, 0.54),
    CloseGuitarEvent(5, 12.0, "Eb4", 4.5, 0.82, 0.58, slide_from_note="D4"),
    # Bar 6 (Bar 111): Fmaj7
    CloseGuitarEvent(6, 0.0, "F3", 5.5, 0.82, 0.54, slide_in=True),
    CloseGuitarEvent(6, 4.0, "C4", 4.5, 0.76, 0.50),
    CloseGuitarEvent(6, 8.0, "E4", 5.0, 0.80, 0.56, slide_in=True),
    CloseGuitarEvent(6, 13.0, "C4", 3.5, 0.72, 0.48),
    # Bar 7 (Bar 112): Am7 lingering into pre-climax build
    CloseGuitarEvent(7, 0.0, "A2", 7.0, 0.84, 0.54, slide_in=True),
    CloseGuitarEvent(7, 5.0, "E4", 5.5, 0.78, 0.52),
    CloseGuitarEvent(7, 10.0, "D4", 5.5, 0.74, 0.46),
)

# Brief Guitar Coda (Bars 145-147, 3 bars): intimate resonant farewell
GUITAR_CODA_EVENTS: tuple[CloseGuitarEvent, ...] = (
    CloseGuitarEvent(0, 0.0, "D3", 6.0, 0.84, 0.56, slide_in=False),
    CloseGuitarEvent(0, 4.0, "A3", 5.0, 0.76, 0.52),
    CloseGuitarEvent(0, 8.0, "F4", 5.5, 0.82, 0.58, slide_from_note="E4"),
    CloseGuitarEvent(0, 13.0, "E4", 3.5, 0.72, 0.48),
    CloseGuitarEvent(1, 0.0, "G2", 6.0, 0.80, 0.52, slide_in=True),
    CloseGuitarEvent(1, 4.0, "D3", 5.0, 0.74, 0.48),
    CloseGuitarEvent(1, 8.0, "B3", 5.5, 0.78, 0.54, slide_in=True),
    CloseGuitarEvent(1, 13.0, "A3", 3.5, 0.70, 0.46),
    CloseGuitarEvent(2, 0.0, "D3", 10.0, 0.82, 0.54, slide_in=True),
    CloseGuitarEvent(2, 3.0, "A3", 9.0, 0.76, 0.50),
    CloseGuitarEvent(2, 6.0, "D4", 9.0, 0.80, 0.52, slide_from_note="C4"),
)


def render_guitar_interlude_timeline(*, seed: int = 6611) -> np.ndarray:
    """Render dry/intimate close-miked guitar interludes at Bars 53-60, 105-112 & 145-147."""
    buf = make_stereo_buffer(TOTAL_SAMPLES)
    helper = CloseGuitarInterludeHelper(
        SAMPLES_PER_BAR,
        steps_per_bar=16,
        slide_threshold_st=2,
        slide_gain=0.46,
        slide_dur_ms=118.0,
        pick_contact=0.56,
        warmth=0.56,
        body_resonance=0.36,
        jitter_ms=3.0,
        stereo_width=0.22,
        seed=seed,
        sample_rate=SAMPLE_RATE,
    )

    seg_1 = helper.render_interlude(GUITAR_INTERLUDE_1_EVENTS, bars=8, seed_offset=0)
    seg_2 = helper.render_interlude(GUITAR_INTERLUDE_2_EVENTS, bars=8, seed_offset=101)
    seg_coda = helper.render_interlude(GUITAR_CODA_EVENTS, bars=3, seed_offset=211)

    # Exact placement: Bars 53-60, Bars 105-112, Bars 145-147
    s1_a, s1_b = bar_to_sample(52), bar_to_sample(60)
    s2_a, s2_b = bar_to_sample(104), bar_to_sample(112)
    sc_a, sc_b = bar_to_sample(144), bar_to_sample(147)

    buf[s1_a:s1_b] += seg_1 * np.float32(0.96)
    buf[s2_a:s2_b] += seg_2 * np.float32(0.98)
    buf[sc_a:sc_b] += seg_coda * np.float32(0.92)
    return buf.astype(np.float32)


# ---------------------------------------------------------------------------
# 6. Crystalline Harp Plucks (`harp_plucks`) & Atrium Pads (`atrium_pads`)
# ---------------------------------------------------------------------------


def render_harp_plucks_timeline(  # pylint: disable=too-many-locals,too-many-branches
    *, seed: int = 6711
) -> np.ndarray:
    """Render HarmonyTrack-locked cold harp / kalimba-tine plucks across the 155-bar arc."""
    buf = make_stereo_buffer(TOTAL_SAMPLES)
    step_patterns = {
        "sparse": (0, 6, 12),
        "drive": (0, 3, 6, 10, 14),
        "surge": (0, 2, 6, 8, 11, 14),
        "breakdown": (0, 8),
        "outro": (0, 10),
    }

    for bar_num in range(1, TOTAL_BARS + 1):
        # Leave Bars 145-147 completely open for the brief dry guitar coda
        if 145 <= bar_num <= 147:
            continue
        if bar_num >= 154:
            continue

        if bar_num <= 16:
            mode, gain = "sparse", 0.56
        elif bar_num <= 44:
            mode, gain = "drive", 0.72
        elif bar_num <= 52:
            mode, gain = "breakdown", 0.52
        elif bar_num <= 60:
            # Very light shimmering upper harmonics behind Breakdown I guitar
            mode, gain = "outro", 0.28
        elif bar_num <= 96:
            mode, gain = "surge", 0.78
        elif bar_num <= 104:
            mode, gain = "breakdown", 0.48
        elif bar_num <= 112:
            mode, gain = "outro", 0.24
        elif bar_num <= 116:
            mode, gain = "drive", 0.64
        elif bar_num <= 144:
            mode, gain = "surge", 0.84
        else:
            mode, gain = "outro", 0.46

        chord_span = HARMONY_TRACK.chord_at(bar_num)
        chord_pcs = chord_span.chord_tones
        b_s0 = bar_to_sample(bar_num - 1)
        steps = step_patterns[mode]

        for idx, st in enumerate(steps):
            pc = chord_pcs[(idx + bar_num) % len(chord_pcs)]
            # Lift harp plucks into crystalline C4..A5 atrium register
            midi_val = 60 + int(pc) + (12 if (idx % 3 == 2) else 0)
            f0 = midi_to_freq(midi_val)

            pan = -0.34 if (idx % 2 == 0) else 0.34
            tine = synth_kalimba_tine(
                f0,
                duration=0.62,
                velocity=0.78,
                brightness=0.60,
                body_resonance=0.34,
                thumb_buzz=0.16,
                seed=seed + bar_num * 23 + idx,
                sample_rate=SAMPLE_RATE,
            )
            bell = synth_soft_bell_pluck(f0 * 2.0, duration=0.36, sample_rate=SAMPLE_RATE)
            n_len = min(tine.shape[0], bell.shape[0])
            pluck = tine.copy()
            pluck[:n_len] = (
                tine[:n_len] * np.float32(0.76) + bell[:n_len] * np.float32(0.24)
            ).astype(np.float32)
            mix_into(buf, pluck, b_s0 + step_to_sample(st), gain=gain, pan=pan)

    buf = highpass_filter(buf, cutoff_hz=210.0, order=2, sample_rate=SAMPLE_RATE)
    return buf.astype(np.float32)


def render_atrium_pads_timeline(*, seed: int = 6811) -> np.ndarray:  # pylint: disable=too-many-locals
    """Render vaulted cobalt architectural pads aligned to the 4-bar chord cycle."""
    buf = make_stereo_buffer(TOTAL_SAMPLES)

    for bar_num in range(1, TOTAL_BARS + 1):
        # Render sustained 2-bar overlapping pad swells starting on odd bars
        if bar_num % 2 == 0 and bar_num < TOTAL_BARS:
            continue
        b_s0 = bar_to_sample(bar_num - 1)
        span_bars = min(2, TOTAL_BARS - bar_num + 1)
        dur_s = (span_bars * SAMPLES_PER_BAR) / float(SAMPLE_RATE) + 0.12

        if (45 <= bar_num <= 60) or (97 <= bar_num <= 116):
            prog = CHORD_VOICINGS_BREAKDOWN
            gain = 0.82 if not ((53 <= bar_num <= 60) or (105 <= bar_num <= 112)) else 0.42
            lp_start, lp_end = 520.0, 1280.0
        elif (61 <= bar_num <= 96) or (117 <= bar_num <= 144):
            prog = CHORD_VOICINGS_PHRYGIAN
            gain = 0.72 if bar_num <= 96 else 0.80
            lp_start, lp_end = 620.0, 1650.0
        else:
            prog = CHORD_VOICINGS_DORIAN
            gain = 0.56 if bar_num <= 16 else (0.64 if bar_num <= 44 else 0.52)
            lp_start, lp_end = 480.0, 1180.0

        _, chord_notes = prog[(bar_num - 1) % len(prog)]
        chord_freqs = [freq_of(n) * (2.0 if freq_of(n) < 130.0 else 1.0) for n in chord_notes]

        drone = synth_dark_drone_pad(
            chord_freqs[:4],
            duration=dur_s,
            start_cutoff_hz=lp_start * 0.72,
            end_cutoff_hz=lp_end * 0.82,
            sample_rate=SAMPLE_RATE,
        )
        warm = synth_warm_minor_pad(
            chord_freqs,
            duration=dur_s,
            start_cutoff_hz=lp_start,
            end_cutoff_hz=lp_end,
            sample_rate=SAMPLE_RATE,
        )
        pad = (drone * np.float32(0.46) + warm * np.float32(0.54)).astype(np.float32)

        # Layer airy vaulted choir formant swell during Breakdowns & Climax
        if (45 <= bar_num <= 52) or (97 <= bar_num <= 104) or (117 <= bar_num <= 144):
            choir = synth_vocal_pad_choir(
                chord_freqs[1:4],
                duration=dur_s,
                vowel="oo",
                end_vowel="hollow",
                breathiness=0.22,
                chorus_mix=0.44,
                velocity=0.68,
                seed=seed + bar_num,
                sample_rate=SAMPLE_RATE,
            )
            c_len = min(pad.shape[0], choir.shape[0])
            pad[:c_len] = (
                pad[:c_len] * np.float32(0.76) + choir[:c_len] * np.float32(0.32)
            ).astype(np.float32)

        mix_into(buf, pad, b_s0, gain=gain)

    # Keep atrium pads clean above 130 Hz so sub-bass has total headroom
    buf = highpass_filter(buf, cutoff_hz=130.0, order=3, sample_rate=SAMPLE_RATE)
    return buf.astype(np.float32)


# ---------------------------------------------------------------------------
# 7. Industrial FX Cuts, Reverse Swells & Granular Shards (`fx_cuts`)
# ---------------------------------------------------------------------------


def render_fx_cuts_timeline(  # pylint: disable=too-many-locals
    bank: IndustrialDrumBank,
    clarinet_stem: np.ndarray,
    *,
    seed: int = 6911,
) -> np.ndarray:
    """Render industrial atrium metallic sweeps, reverse suction swells & granular shards."""
    buf = make_stereo_buffer(TOTAL_SAMPLES)

    # Pre-section reverse suction swells leading cleanly into Drops & Climax
    swell_dur = SAMPLES_PER_BEAT * 4  # 1 full bar suction
    for target_bar, src, gain in (
        (17, bank.clang_metal, 0.62),
        (45, bank.snare_anvil, 0.44),
        (61, bank.clang_metal, 0.72),
        (97, bank.snare_anvil, 0.46),
        (117, bank.clang_metal, 0.78),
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

    # Metallic cobalt atrium stab impacts on structural downbeats
    impact_bars = (1, 17, 33, 45, 61, 77, 97, 117, 133, 149)
    for idx, bar_num in enumerate(impact_bars):
        stab_freqs = (freq_of("D3"), freq_of("A3"), freq_of("F4"))
        stab = synth_eerie_stab(
            stab_freqs,
            duration=0.68,
            fm_ratio=2.73,
            fm_index=3.6,
            sample_rate=SAMPLE_RATE,
        )
        stab_st = to_stereo(stab, pan=-0.18 if idx % 2 == 0 else 0.18)
        g_imp = 0.42 if bar_num in (45, 97, 149) else 0.56
        mix_into(buf, stab_st, bar_to_sample(bar_num - 1), gain=g_imp)

    # Subtle industrial flanger-swept air texture during Turbine Surge & Climax
    rng = np.random.default_rng(int(seed))
    for w_idx, (b0, b1, g_air) in enumerate(((61, 76, 0.20), (117, 132, 0.24))):
        s0, s1 = bar_to_sample(b0 - 1), bar_to_sample(b1)
        seg_n = s1 - s0
        raw_n = rng.standard_normal((seg_n, 2)).astype(np.float32)
        air_bp = biquad_bandpass(raw_n, center_hz=1180.0, q_factor=3.8, sample_rate=SAMPLE_RATE)
        macro = AccentFlangerDriveMacro(
            SAMPLES_PER_BAR,
            rate_schedule="1/2",
            lfo_shape="sine",
            flanger_base_ms=2.4,
            flanger_depth_ms=4.8,
            flanger_feedback=0.44,
            flanger_mix=0.58,
            bp_low_hz=420.0,
            bp_high_hz=3200.0,
            bp_mix=0.40,
            drive_start=1.25,
            drive_end=1.85,
            drive_curve="arch",
            seed=seed + 30 + w_idx,
            sample_rate=SAMPLE_RATE,
        )
        swept = macro.apply(air_bp, wet=0.82)
        env = np.sin(np.pi * np.linspace(0.0, 1.0, seg_n, dtype=np.float32))
        buf[s0:s1] += swept * (env[:, np.newaxis] * np.float32(g_air))

    # GranularMicroDelay crystalline clouds fed from clarinet echoes during Breakdowns & Outro
    grain_fx = GranularMicroDelay(
        grain_min_ms=34.0,
        grain_max_ms=92.0,
        density=14.0,
        delay_min_ms=65.0,
        delay_max_ms=340.0,
        pitch_ratios=(0.5, 1.0, 1.5, 2.0),
        stereo_drift=0.68,
        drift_rate_hz=0.18,
        feedback=0.22,
        mix=0.50,
        highpass_hz=260.0,
        lowpass_hz=7600.0,
        seed=seed + 91,
        sample_rate=SAMPLE_RATE,
    )
    for b0, b1, g_cloud in ((45, 52, 0.34), (97, 104, 0.36), (149, 155, 0.42)):
        s0, s1 = bar_to_sample(b0 - 1), bar_to_sample(b1)
        wet_cloud = grain_fx.process(clarinet_stem[s0:s1], wet_only=True)
        buf[s0:s1] += wet_cloud * np.float32(g_cloud)

    buf = highpass_filter(buf, cutoff_hz=160.0, order=2, sample_rate=SAMPLE_RATE)
    return buf.astype(np.float32)


__all__ = [
    "CLARINET_CHAMBER_4BAR",
    "CLARINET_CLIMAX_4BAR",
    "CLARINET_DORIAN_4BAR",
    "CLARINET_PHRYGIAN_4BAR",
    "GUITAR_CODA_EVENTS",
    "GUITAR_INTERLUDE_1_EVENTS",
    "GUITAR_INTERLUDE_2_EVENTS",
    "IndustrialDrumBank",
    "build_industrial_drum_bank",
    "render_atrium_pads_timeline",
    "render_bass_synth_timeline",
    "render_clarinet_lead_timeline",
    "render_drums_ind_timeline",
    "render_fx_cuts_timeline",
    "render_guitar_interlude_timeline",
    "render_harp_plucks_timeline",
]
