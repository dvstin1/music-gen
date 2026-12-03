# SPDX-License-Identifier: CC-BY-SA-4.0
# Copyright 2026 Dustin Massop
"""Remastered 130 BPM F-minor Drift/Brazilian phonk patterns using groovebox & synth DSP."""
# pylint: disable=too-many-lines

from __future__ import annotations

from typing import Sequence

import numpy as np

from groovebox import (
    PatternMutator,
    StepEvent,
    VelocityRoundRobinVoice,
    euclidean_pattern,
    humanize_grid,
    render_choke_group,
    render_step_sequence,
)
from synth import (
    adsr_envelope,
    bandpass_filter,
    biquad_bandpass,
    effect_12bit_sampler,
    effect_stereo_chorus,
    effect_tape_wobble,
    highpass_filter,
    lowpass_filter,
    lowpass_sweep,
    make_stereo_buffer,
    mix_into,
    resonant_lowpass,
    soft_clip,
    synth_agro_kick,
    synth_agro_reese_bass,
    synth_agro_snare,
    synth_analog_strings,
    synth_atabaque_tom,
    synth_baile_kick,
    synth_beepy_glitch_lead,
    synth_buzzy_portamento,
    synth_groovy_mid_bass,
    synth_grungy_cowbell_saw,
    synth_pad_arp,
    synth_pancadao_snare,
    synth_phonk_hat,
    synth_sub_bass,
    synth_tamborzao_perc,
    synth_trap_hihat,
    synth_warm_minor_pad,
)
from tracks.sunset_remastered.config import (
    CHORD_VOICINGS,
    CHORD_VOICINGS_CLIMAX,
    HARMONY_TRACK,
    SAMPLE_RATE,
    SAMPLES_PER_BAR,
    SAMPLES_PER_BEAT,
    bar_to_sample,
    freq_of,
    midi_to_freq,
    note_to_midi,
    step_duration_s,
    step_to_sample,
)

# MPC / Brazilian pocket swing & micro-timing constants
GROOVE_SWING: float = 0.54
GROOVE_JITTER_MS: float = 2.5

# 16th-note pocket velocity accent template for humanized Brazilian/Drift groove
POCKET_ACCENTS: tuple[float, ...] = (
    1.00,
    0.74,
    0.86,
    0.82,
    0.96,
    0.72,
    0.90,
    0.76,
    0.96,
    0.74,
    0.88,
    0.80,
    0.98,
    0.72,
    0.88,
    0.82,
)

# ---------------------------------------------------------------------------
# Harmonic DNA: Exact Original `sunset` Cowbell Melodies
# Anchored 1:1 to tracks/sunset/patterns.py (`melody_cowbell_main` / `melody_cowbell_high`)
# ---------------------------------------------------------------------------

# Exact 31-note 4-bar main cowbell hook from tracks/sunset/patterns.py
# Tuple: (bar_in_4, step16, note_name, step_len, velocity)
COWBELL_HOOK_MAIN: tuple[tuple[int, int, str, float, float], ...] = (
    # Bar 0 (Fm)
    (0, 0, "F4", 1.8, 1.00),
    (0, 2, "Ab4", 1.0, 0.84),
    (0, 3, "C5", 2.5, 0.96),
    (0, 6, "F4", 1.8, 0.90),
    (0, 8, "Ab4", 1.8, 0.92),
    (0, 10, "Bb4", 1.8, 0.88),
    (0, 12, "C5", 1.8, 0.98),
    (0, 14, "Ab4", 1.8, 0.86),
    # Bar 1 (Db -> C)
    (1, 0, "Db5", 2.6, 1.00),
    (1, 3, "C5", 2.4, 0.94),
    (1, 6, "Ab4", 1.8, 0.86),
    (1, 8, "G4", 1.8, 0.90),
    (1, 10, "Ab4", 1.8, 0.88),
    (1, 12, "C5", 1.8, 0.95),
    (1, 14, "Bb4", 1.8, 0.84),
    # Bar 2 (Fm push upward)
    (2, 0, "F4", 1.8, 1.00),
    (2, 2, "Ab4", 1.0, 0.84),
    (2, 3, "C5", 2.5, 0.96),
    (2, 6, "Eb5", 1.8, 0.98),
    (2, 8, "Db5", 1.8, 0.94),
    (2, 10, "C5", 1.8, 0.92),
    (2, 12, "Ab4", 1.8, 0.90),
    (2, 14, "F4", 1.8, 0.85),
    # Bar 3 (Driving F minor turnaround)
    (3, 0, "G4", 2.4, 0.92),
    (3, 3, "Bb4", 2.4, 0.94),
    (3, 6, "C5", 1.8, 0.96),
    (3, 8, "Db5", 1.8, 0.98),
    (3, 10, "C5", 1.8, 0.92),
    (3, 12, "Bb4", 1.8, 0.90),
    (3, 14, "Ab4", 1.0, 0.86),
    (3, 15, "G4", 1.0, 0.84),
)

# Exact 33-note 4-bar high cowbell hook from tracks/sunset/patterns.py
# Tuple: (bar_in_4, step16, note_name, step_len, velocity, pan)
COWBELL_HOOK_HIGH: tuple[tuple[int, int, str, float, float, float], ...] = (
    # Bar 0
    (0, 0, "F5", 1.8, 0.96, -0.20),
    (0, 2, "Ab5", 1.2, 0.84, 0.22),
    (0, 3, "C6", 2.4, 0.94, -0.18),
    (0, 5, "C5", 1.2, 0.58, 0.34),
    (0, 6, "F5", 1.8, 0.88, -0.15),
    (0, 8, "Ab5", 1.8, 0.92, 0.20),
    (0, 10, "Bb5", 1.8, 0.90, -0.22),
    (0, 12, "C6", 1.8, 0.98, 0.18),
    (0, 14, "Ab5", 1.8, 0.86, -0.20),
    # Bar 1
    (1, 0, "Db5", 2.4, 0.96, 0.18),
    (1, 3, "C5", 2.2, 0.90, -0.18),
    (1, 5, "F5", 1.2, 0.62, -0.35),
    (1, 6, "Ab5", 1.8, 0.90, 0.22),
    (1, 8, "G5", 1.8, 0.92, -0.20),
    (1, 10, "Ab5", 1.8, 0.88, 0.20),
    (1, 12, "C6", 1.8, 0.95, -0.22),
    (1, 14, "Bb5", 1.8, 0.86, 0.24),
    # Bar 2
    (2, 0, "F5", 1.8, 0.98, -0.18),
    (2, 2, "Ab5", 1.2, 0.85, 0.22),
    (2, 3, "C6", 2.4, 0.96, -0.20),
    (2, 6, "Eb5", 1.8, 0.90, 0.28),
    (2, 8, "Db5", 1.8, 0.92, -0.26),
    (2, 10, "C5", 1.8, 0.88, 0.24),
    (2, 12, "Ab5", 1.8, 0.94, -0.20),
    (2, 14, "F5", 1.8, 0.86, 0.18),
    # Bar 3
    (3, 0, "G5", 2.2, 0.92, 0.20),
    (3, 3, "Bb5", 2.2, 0.94, -0.20),
    (3, 6, "C6", 1.8, 0.98, 0.22),
    (3, 8, "Db5", 1.6, 0.72, -0.34),
    (3, 9, "C6", 1.4, 0.92, 0.26),
    (3, 11, "Bb5", 1.6, 0.90, -0.22),
    (3, 13, "Ab5", 1.4, 0.88, 0.20),
    (3, 15, "G5", 1.2, 0.85, -0.18),
)


def compute_hook_negative_space(
    hook: Sequence[tuple[int, int, str, float, float] | tuple[int, int, str, float, float, float]],
    total_bars: int = 4,
    steps_per_bar: int = 16,
) -> float:
    """Compute exact fractional rhythmic negative space in [0, 1] across a hook phrase."""
    total_steps = float(total_bars * steps_per_bar)
    if total_steps <= 0.0:
        return 1.0
    occupied = sum(float(ev[3]) for ev in hook)
    return float(np.clip(1.0 - (occupied / total_steps), 0.0, 1.0))


# ---------------------------------------------------------------------------
# 1. Kick & Snare Backbone (`kick_snare`)
# ---------------------------------------------------------------------------


def kick_snare_intro(bars: int = 4, seed: int = 6101) -> np.ndarray:
    """Sparse baile kick pickups & pancadao snare/ghosts for Intro & Outro."""
    kick = synth_baile_kick(duration=0.28, drive=2.0, seed=seed)
    snare = synth_pancadao_snare(duration=0.20, drive=1.85, seed=seed + 1)
    ghost_rr = VelocityRoundRobinVoice(
        synth_pancadao_snare(duration=0.13, drive=1.55, seed=seed + 2),
        layers=4,
        pitch_cents=10.0,
        lpf_min_hz=2400.0,
        lpf_max_hz=11000.0,
        transient_snap=0.20,
        seed=seed + 3,
    )

    events = [
        StepEvent(0, kick, velocity=0.84, pan=0.0, condition="1:2"),
        StepEvent(0, kick, velocity=0.88, pan=0.0, condition="2:2"),
        StepEvent(10, kick, velocity=0.76, pan=0.0, condition="2:2"),
        StepEvent(8, snare, velocity=0.84, pan=0.03),
        StepEvent(14, ghost_rr, velocity=0.46, pan=-0.12, condition="2:2"),
        StepEvent(15, ghost_rr, velocity=0.52, ratchet=2, pan=0.10, condition="4:4"),
    ]
    return render_step_sequence(
        events,
        samples_per_bar=SAMPLES_PER_BAR,
        bars=bars,
        swing=GROOVE_SWING,
        jitter_ms=GROOVE_JITTER_MS,
        velocity_accents=POCKET_ACCENTS,
        fill_bars=(bars - 1,),
        seed=seed + 10,
    )


def kick_snare_groove(bars: int = 4, seed: int = 6111) -> np.ndarray:
    """Punchy Brazilian/Drift kick & pancadao snare with ghost round-robin & fills."""
    kick = synth_baile_kick(duration=0.29, drive=2.3, seed=seed)
    snare = synth_pancadao_snare(duration=0.22, drive=2.05, seed=seed + 1)
    ghost_rr = VelocityRoundRobinVoice(
        synth_pancadao_snare(duration=0.14, drive=1.65, seed=seed + 2),
        layers=4,
        pitch_cents=10.0,
        lpf_min_hz=2600.0,
        lpf_max_hz=12500.0,
        transient_snap=0.24,
        seed=seed + 3,
    )

    events = [
        # Classic syncopated tamborzao/phonk kick bounce
        StepEvent(0, kick, velocity=1.00, pan=0.0),
        StepEvent(6, kick, velocity=0.94, pan=0.0),
        StepEvent(10, kick, velocity=0.90, pan=0.0),
        StepEvent(14, kick, velocity=0.82, pan=0.0, condition="2:2"),
        # Pancadao snare cracks on beats 2 & 4
        StepEvent(4, snare, velocity=0.94, pan=0.03),
        StepEvent(12, snare, velocity=0.98, pan=-0.03),
        # Humanized ghost snares & 4th-bar fill ratchet
        StepEvent(7, ghost_rr, velocity=0.40, prob=0.85, pan=-0.14, condition="2:2"),
        StepEvent(15, ghost_rr, velocity=0.48, pan=0.12, condition="2:2"),
        StepEvent(14, ghost_rr, velocity=0.68, ratchet=2, pan=-0.06, condition="fill"),
        StepEvent(15, snare, velocity=0.88, ratchet=2, pan=0.04, condition="fill"),
    ]
    return render_step_sequence(
        events,
        samples_per_bar=SAMPLES_PER_BAR,
        bars=bars,
        swing=GROOVE_SWING,
        jitter_ms=GROOVE_JITTER_MS,
        velocity_accents=POCKET_ACCENTS,
        fill_bars=tuple(b for b in range(bars) if (b + 1) % 4 == 0),
        seed=seed + 11,
    )


def kick_snare_agro_drop(
    bars: int = 8,
    climax: bool = False,
    seed: int = 6121,
) -> np.ndarray:
    """High-drive agro kick & snare for Drop 1 & Climax with PatternMutator fills."""
    k_drive = 4.2 if climax else 3.7
    s_drive = 3.5 if climax else 3.1
    agro_kick = synth_agro_kick(duration=0.28, punch_hz=195.0, tail_hz=45.0, drive=k_drive)
    agro_snare = synth_agro_snare(duration=0.22, tone_hz=222.0, drive=s_drive)
    ghost_rr = VelocityRoundRobinVoice(
        synth_pancadao_snare(duration=0.13, drive=2.1, seed=seed + 1),
        layers=4,
        pitch_cents=12.0,
        lpf_min_hz=2800.0,
        lpf_max_hz=13500.0,
        transient_snap=0.30,
        seed=seed + 2,
    )

    # Core 1-bar aggressive drift backbone + conditional ghost/fill events
    base_events = [
        StepEvent(0, agro_kick, velocity=1.00, pan=0.0),
        StepEvent(3, agro_kick, velocity=0.84, pan=0.0, condition="1:2"),
        StepEvent(6, agro_kick, velocity=0.96, pan=0.0),
        StepEvent(10, agro_kick, velocity=0.92, pan=0.0),
        StepEvent(14, agro_kick, velocity=0.86, pan=0.0, condition="2:2"),
        StepEvent(4, agro_snare, velocity=0.96, pan=0.02),
        StepEvent(12, agro_snare, velocity=1.00, pan=-0.02),
        StepEvent(7, ghost_rr, velocity=0.44, prob=0.85, pan=-0.14, condition="2:2"),
        StepEvent(15, ghost_rr, velocity=0.52, pan=0.14, condition="not_fill"),
        StepEvent(13, ghost_rr, velocity=0.62, ratchet=2, pan=-0.08, condition="4:4"),
        StepEvent(14, agro_snare, velocity=0.82, ratchet=2, pan=0.06, condition="fill"),
        StepEvent(
            15, agro_snare, velocity=0.96, ratchet=3 if climax else 2, pan=0.0, condition="fill"
        ),
    ]

    # Evolve across 4th and 8th bars with PatternMutator (preserving beat-1 kick anchor)
    mutator = PatternMutator(steps_per_bar=16, seed=seed + 30)
    evolved = mutator.evolve_pattern(
        base_events,
        total_bars=bars,
        fill_every=4,
        mutations=("invert_tail",),
        turnaround_bars=tuple(b for b in range(bars) if (b + 1) % 8 == 0),
    )

    return render_step_sequence(
        evolved,
        samples_per_bar=SAMPLES_PER_BAR,
        bars=bars,
        swing=GROOVE_SWING,
        jitter_ms=GROOVE_JITTER_MS,
        velocity_accents=POCKET_ACCENTS,
        fill_bars=tuple(b for b in range(bars) if (b + 1) % 4 == 0),
        seed=seed + 40,
    )


# ---------------------------------------------------------------------------
# 2. Afro-Brazilian Percussion, Euclidean Woodblocks & Choked Hats (`perc_hats`)
# ---------------------------------------------------------------------------


def _apply_subtle_12bit_grit(buf: np.ndarray, wet: float = 0.24) -> np.ndarray:
    """Blend subtle 12-bit hardware sampler warmth without losing crisp hat air."""
    if wet <= 0.0:
        return buf
    grit = effect_12bit_sampler(buf, bits=12, downsample=2, sample_rate=SAMPLE_RATE)
    w = float(np.clip(wet, 0.0, 0.65))
    return (buf * np.float32(1.0 - w) + grit * np.float32(w)).astype(np.float32)


def _render_choked_hats(  # pylint: disable=too-many-arguments,too-many-locals
    bars: int,
    *,
    mode: str = "groove",
    seed: int = 6200,
) -> np.ndarray:
    """Render round-robin open/closed phonk + trap hats through render_choke_group."""
    total_samples = SAMPLES_PER_BAR * bars
    closed_rr = VelocityRoundRobinVoice(
        synth_phonk_hat(duration=0.058, open_hat=False, seed=seed),
        layers=4,
        pitch_cents=11.0,
        lpf_min_hz=5200.0,
        lpf_max_hz=17000.0,
        transient_snap=0.28,
        seed=seed + 1,
    )
    trap_rr = VelocityRoundRobinVoice(
        synth_trap_hihat(duration=0.048, pitch_scale=1.04, open_hat=False, seed=seed + 2),
        layers=4,
        pitch_cents=12.0,
        lpf_min_hz=5800.0,
        lpf_max_hz=17500.0,
        transient_snap=0.30,
        seed=seed + 3,
    )
    open_rr = VelocityRoundRobinVoice(
        synth_phonk_hat(duration=0.22, open_hat=True, seed=seed + 4),
        layers=3,
        pitch_cents=8.0,
        lpf_min_hz=6800.0,
        lpf_max_hz=16500.0,
        transient_snap=0.20,
        seed=seed + 5,
    )
    open_trap = synth_trap_hihat(duration=0.20, pitch_scale=0.96, open_hat=True, seed=seed + 6)

    step_list: list[int] = []
    meta_list: list[tuple[int, int]] = []
    for bar_idx in range(bars):
        if mode == "intro":
            active_steps = (0, 2, 4, 6, 8, 10, 12, 14)
        else:
            active_steps = tuple(range(16))
        for st in active_steps:
            step_list.append(bar_idx * 16 + st)
            meta_list.append((bar_idx, st))

    humanized = humanize_grid(
        step_list,
        samples_per_bar=SAMPLES_PER_BAR,
        steps_per_bar=16,
        swing=GROOVE_SWING,
        jitter_ms=GROOVE_JITTER_MS,
        velocity_accents=POCKET_ACCENTS,
        seed=seed + 15,
    )

    choke_events: list[tuple[int, np.ndarray, float, float]] = []
    for (pos, vel_mult), (bar_idx, st) in zip(humanized, meta_list):
        is_alt = bar_idx % 2 == 1
        if mode == "intro":
            is_open = st == 14 and is_alt
            vel = (0.58 if st % 4 == 0 else 0.40) * vel_mult
            pan = -0.18 if st % 4 == 0 else 0.20
            voice = open_rr.hit(vel) if is_open else closed_rr.hit(vel)
            choke_events.append((pos, voice, vel, pan))
        elif mode == "groove":
            is_open = (st == 14 and not is_alt) or (st == 6 and is_alt)
            vel = (0.68 if st % 2 == 0 else 0.44) * vel_mult
            pan = -0.16 if st % 4 < 2 else 0.18
            voice = open_rr.hit(vel) if is_open else closed_rr.hit(vel)
            choke_events.append((pos, voice, vel, pan))
        else:
            # Drop / Climax: blend phonk closed hat with snappy trap closed/open hats
            is_open = (st in (2, 10) and not is_alt) or (st == 14 and is_alt)
            vel = (0.76 if st % 2 == 0 else 0.48) * vel_mult
            pan = -0.20 if st % 4 < 2 else 0.22
            if is_open:
                voice = open_trap if st == 10 else open_rr.hit(vel)
            else:
                voice = trap_rr.hit(vel) if st % 2 == 1 else closed_rr.hit(vel)
            choke_events.append((pos, voice, vel, pan))

    return render_choke_group(choke_events, total_samples, choke_fade_ms=4.5)


def perc_hats_intro(bars: int = 4, seed: int = 6201) -> np.ndarray:
    """Choked hats + sparse Euclidean E(5, 16) woodblocks for Intro & Breakdown."""
    buf = _render_choked_hats(bars, mode="intro", seed=seed)
    wood_hi = VelocityRoundRobinVoice(
        synth_tamborzao_perc(pitch_hz=freq_of("F5"), duration=0.075, style="wood"),
        layers=4,
        pitch_cents=10.0,
        lpf_min_hz=3200.0,
        lpf_max_hz=12500.0,
        seed=seed + 20,
    )
    euc5_events = euclidean_pattern(
        5,
        16,
        rotation=1,
        note_or_fn=wood_hi,
        velocity=0.40,
        accent_first=1.18,
        pan=0.28,
        condition="2:2",
    )
    wood_buf = render_step_sequence(
        euc5_events,
        samples_per_bar=SAMPLES_PER_BAR,
        bars=bars,
        swing=GROOVE_SWING,
        jitter_ms=GROOVE_JITTER_MS,
        velocity_accents=POCKET_ACCENTS,
        seed=seed + 25,
    )
    buf += wood_buf
    return _apply_subtle_12bit_grit(buf, wet=0.22)


def perc_hats_groove(
    bars: int = 4,
    spotlight: bool = False,
    seed: int = 6211,
) -> np.ndarray:
    """Atabaque (98 & 142 Hz) + Euclidean woodblocks E(5,16)/E(7,16) + choked hats."""
    buf = _render_choked_hats(bars, mode="groove", seed=seed)

    atab_lo_rr = VelocityRoundRobinVoice(
        synth_atabaque_tom(pitch_hz=98.0, duration=0.25, drive=1.65, seed=seed + 31),
        layers=4,
        pitch_cents=9.0,
        lpf_min_hz=1800.0,
        lpf_max_hz=9500.0,
        transient_snap=0.24,
        seed=seed + 32,
    )
    atab_mid_rr = VelocityRoundRobinVoice(
        synth_atabaque_tom(pitch_hz=142.0, duration=0.21, drive=1.60, seed=seed + 33),
        layers=4,
        pitch_cents=10.0,
        lpf_min_hz=2200.0,
        lpf_max_hz=10500.0,
        transient_snap=0.26,
        seed=seed + 34,
    )
    wood_lo_rr = VelocityRoundRobinVoice(
        synth_tamborzao_perc(pitch_hz=freq_of("C5"), duration=0.085, style="wood"),
        layers=4,
        pitch_cents=10.0,
        lpf_min_hz=2800.0,
        lpf_max_hz=11500.0,
        seed=seed + 35,
    )
    wood_hi_rr = VelocityRoundRobinVoice(
        synth_tamborzao_perc(pitch_hz=freq_of("F5"), duration=0.070, style="wood"),
        layers=4,
        pitch_cents=10.0,
        lpf_min_hz=3200.0,
        lpf_max_hz=12500.0,
        seed=seed + 36,
    )

    gain_m = 1.12 if spotlight else 0.94
    atabaque_events = [
        StepEvent(0, atab_lo_rr, velocity=0.82 * gain_m, pan=-0.08),
        StepEvent(3, atab_mid_rr, velocity=0.88 * gain_m, pan=-0.26),
        StepEvent(6, atab_lo_rr, velocity=0.86 * gain_m, pan=0.16),
        StepEvent(8, atab_mid_rr, velocity=0.74 * gain_m, pan=-0.20),
        StepEvent(11, atab_mid_rr, velocity=0.76 * gain_m, pan=0.26),
        StepEvent(12, atab_lo_rr, velocity=0.78 * gain_m, pan=0.08),
        StepEvent(14, atab_mid_rr, velocity=0.70 * gain_m, pan=-0.28),
        StepEvent(2, atab_mid_rr, velocity=0.56 * gain_m, pan=0.24, condition="2:2"),
        StepEvent(15, atab_mid_rr, velocity=0.76 * gain_m, ratchet=2, pan=0.28, condition="4:4"),
    ]
    if spotlight:
        atabaque_events.extend(
            [
                StepEvent(5, atab_mid_rr, velocity=0.66, pan=-0.34),
                StepEvent(9, atab_lo_rr, velocity=0.80, pan=0.22),
                StepEvent(13, atab_mid_rr, velocity=0.74, ratchet=2, pan=-0.24, condition="fill"),
            ]
        )

    # Interlocking Euclidean woodblock polyrhythms: E(5, 16) + E(7, 16)
    euc5 = euclidean_pattern(
        5,
        16,
        rotation=2,
        note_or_fn=wood_lo_rr,
        velocity=0.44 * gain_m,
        accent_first=1.18,
        pan=0.34,
    )
    euc7 = euclidean_pattern(
        7,
        16,
        rotation=1,
        note_or_fn=wood_hi_rr,
        velocity=(0.42 if spotlight else 0.30) * gain_m,
        accent_first=1.15,
        pan=-0.34,
        condition="always" if spotlight else "2:2",
    )

    perc_buf = render_step_sequence(
        [*atabaque_events, *euc5, *euc7],
        samples_per_bar=SAMPLES_PER_BAR,
        bars=bars,
        swing=GROOVE_SWING,
        jitter_ms=GROOVE_JITTER_MS,
        velocity_accents=POCKET_ACCENTS,
        fill_bars=tuple(b for b in range(bars) if (b + 1) % 4 == 0),
        seed=seed + 40,
    )
    buf += perc_buf
    return _apply_subtle_12bit_grit(buf, wet=0.24)


def perc_hats_drift_drop(
    bars: int = 8,
    climax: bool = False,
    seed: int = 6221,
) -> np.ndarray:
    """Drop/Climax choked hats + 32nd trap hat ratchets + atabaque + Euclidean woodblocks."""
    buf = _render_choked_hats(bars, mode="drop", seed=seed)

    roll_hat_rr = VelocityRoundRobinVoice(
        synth_trap_hihat(duration=0.034, pitch_scale=1.14, open_hat=False, seed=seed + 11),
        layers=4,
        pitch_cents=12.0,
        lpf_min_hz=6200.0,
        lpf_max_hz=17500.0,
        transient_snap=0.32,
        seed=seed + 12,
    )
    atab_lo_rr = VelocityRoundRobinVoice(
        synth_atabaque_tom(pitch_hz=98.0, duration=0.24, drive=1.75, seed=seed + 13),
        layers=4,
        pitch_cents=9.0,
        lpf_min_hz=2000.0,
        lpf_max_hz=10000.0,
        seed=seed + 14,
    )
    atab_mid_rr = VelocityRoundRobinVoice(
        synth_atabaque_tom(pitch_hz=142.0, duration=0.20, drive=1.70, seed=seed + 15),
        layers=4,
        pitch_cents=10.0,
        lpf_min_hz=2400.0,
        lpf_max_hz=11000.0,
        seed=seed + 16,
    )
    wood_hi_rr = VelocityRoundRobinVoice(
        synth_tamborzao_perc(pitch_hz=freq_of("F5"), duration=0.072, style="wood"),
        layers=4,
        pitch_cents=10.0,
        lpf_min_hz=3400.0,
        lpf_max_hz=13000.0,
        seed=seed + 17,
    )

    base_events = [
        # Syncopated atabaque accents punching underneath the drift kit
        StepEvent(3, atab_mid_rr, velocity=0.72, pan=-0.26),
        StepEvent(9, atab_lo_rr, velocity=0.76, pan=0.18),
        StepEvent(11, atab_mid_rr, velocity=0.68, pan=0.28),
        StepEvent(15, atab_lo_rr, velocity=0.78, pan=-0.20, condition="2:2"),
        # Trap hat ratchet rolls (16th->32nd / 64th bursts on alternating & fill bars)
        StepEvent(6, roll_hat_rr, velocity=0.66, ratchet=2, pan=-0.28, condition="2:2"),
        StepEvent(13, roll_hat_rr, velocity=0.74, ratchet=3, pan=0.26, condition="2:2"),
        StepEvent(
            14, roll_hat_rr, velocity=0.80, ratchet=4 if climax else 3, pan=-0.22, condition="4:4"
        ),
        StepEvent(15, roll_hat_rr, velocity=0.86, ratchet=4, pan=0.30, condition="fill"),
    ]
    euc5 = euclidean_pattern(
        5,
        16,
        rotation=3,
        note_or_fn=wood_hi_rr,
        velocity=0.40 if not climax else 0.48,
        accent_first=1.18,
        pan=0.32,
    )
    if climax:
        euc7 = euclidean_pattern(
            7,
            16,
            rotation=0,
            note_or_fn=wood_hi_rr,
            velocity=0.34,
            accent_first=1.12,
            pan=-0.34,
            condition="2:2",
        )
        base_events.extend(euc7)

    mutator = PatternMutator(steps_per_bar=16, seed=seed + 50)
    evolved = mutator.evolve_pattern(
        [*base_events, *euc5],
        total_bars=bars,
        fill_every=4,
        mutations=("syncopate_shift", "invert_tail"),
        turnaround_bars=tuple(b for b in range(bars) if (b + 1) % 8 == 0),
    )

    buf += render_step_sequence(
        evolved,
        samples_per_bar=SAMPLES_PER_BAR,
        bars=bars,
        swing=GROOVE_SWING,
        jitter_ms=GROOVE_JITTER_MS,
        velocity_accents=POCKET_ACCENTS,
        fill_bars=tuple(b for b in range(bars) if (b + 1) % 4 == 0),
        seed=seed + 60,
    )
    return _apply_subtle_12bit_grit(buf, wet=0.26)


def make_timestretch_fill_1bar(seed: int = 6261) -> np.ndarray:
    """1-bar 0.75x time-stretched atabaque/snare drag -> 16th/32nd burst."""
    n_bar = SAMPLES_PER_BAR
    buf = make_stereo_buffer(n_bar)
    atab_lo = synth_atabaque_tom(pitch_hz=98.0, duration=0.27, drive=1.75, seed=seed)
    atab_mid = synth_atabaque_tom(pitch_hz=142.0, duration=0.20, drive=1.70, seed=seed + 1)
    snare = synth_pancadao_snare(duration=0.20, drive=2.2, seed=seed + 2)
    hat_r = synth_trap_hihat(duration=0.036, pitch_scale=1.12, open_hat=False, seed=seed + 3)

    # First half: 0.75x stretched drag (1 / 0.75 = 1.333x beat spacing)
    for b_pos, smp, gain, pan in (
        (0.0, atab_lo, 0.96, -0.14),
        (0.5 / 0.75, snare, 0.88, 0.16),
        (1.0 / 0.75, atab_mid, 0.92, -0.26),
    ):
        pos = int(round(b_pos * SAMPLES_PER_BEAT))
        if pos < n_bar // 2:
            mix_into(buf, smp, pos, gain=gain, pan=pan)

    # Second half: accelerating 8th -> 16th -> 32nd cascade
    for frac, smp, gain, pan in (
        (0.500, snare, 0.76, -0.18),
        (0.625, atab_mid, 0.82, 0.22),
        (0.750, snare, 0.86, -0.24),
        (0.8125, atab_mid, 0.88, 0.26),
        (0.875, snare, 0.92, -0.16),
        (0.90625, hat_r, 0.76, 0.30),
        (0.9375, atab_lo, 0.96, 0.12),
        (0.96875, snare, 1.00, 0.0),
    ):
        mix_into(buf, smp, int(round(frac * n_bar)), gain=gain, pan=pan)
    return buf


def make_timestretch_fill_2bar(seed: int = 6251) -> np.ndarray:  # pylint: disable=too-many-locals
    """2-bar cutout fill: Bar 1 0.75x stretched atabaque/snare -> Bar 2 16th/32nd surge."""
    n_bar = SAMPLES_PER_BAR
    buf = make_stereo_buffer(2 * n_bar)
    atab_lo = synth_atabaque_tom(pitch_hz=98.0, duration=0.28, drive=1.75, seed=seed)
    atab_mid = synth_atabaque_tom(pitch_hz=142.0, duration=0.21, drive=1.70, seed=seed + 1)
    wood = synth_tamborzao_perc(pitch_hz=freq_of("F5"), duration=0.08, style="wood")
    snare = synth_pancadao_snare(duration=0.20, drive=2.25, seed=seed + 2)
    hat_r = synth_trap_hihat(duration=0.036, pitch_scale=1.15, open_hat=False, seed=seed + 3)

    # Bar 1: 0.75x time-stretched atabaque + snare drag
    for b_pos, smp, gain, pan in (
        (0.0, atab_lo, 0.96, -0.14),
        (0.75 / 0.75, atab_mid, 0.92, 0.28),
        (1.50 / 0.75, snare, 0.94, -0.22),
        (2.00 / 0.75, wood, 0.60, 0.38),
        (2.25 / 0.75, atab_mid, 0.90, 0.22),
    ):
        pos = int(round(b_pos * SAMPLES_PER_BEAT))
        if pos < n_bar:
            mix_into(buf, smp, pos, gain=gain, pan=pan)

    # Bar 2: Accelerating quarter -> 8th -> 16th -> 32nd snare/tom burst
    for frac, smp, gain, pan in (
        (0.000, snare, 0.80, 0.0),
        (0.000, atab_lo, 0.78, -0.16),
        (0.250, snare, 0.84, 0.0),
        (0.250, atab_mid, 0.82, 0.18),
        (0.500, snare, 0.88, -0.14),
        (0.625, atab_mid, 0.90, 0.24),
        (0.750, snare, 0.92, -0.22),
        (0.8125, atab_mid, 0.94, 0.26),
        (0.875, snare, 0.96, -0.18),
        (0.90625, hat_r, 0.80, 0.34),
        (0.9375, snare, 0.98, 0.14),
        (0.96875, atab_lo, 1.00, 0.0),
    ):
        mix_into(buf, smp, n_bar + int(round(frac * n_bar)), gain=gain, pan=pan)

    # Rising filtered stereo noise sweep over Bar 2 into the drop
    rng = np.random.default_rng(seed + 19)
    noise = rng.standard_normal((n_bar, 2)).astype(np.float32)
    swept = lowpass_sweep(noise, start_hz=360.0, end_hz=8600.0, order=3, sample_rate=SAMPLE_RATE)
    swept = highpass_filter(swept, 320.0, order=2, sample_rate=SAMPLE_RATE)
    env = (np.linspace(0.0, 1.0, n_bar, dtype=np.float32) ** 2.0)[:, np.newaxis]
    buf[n_bar:] += swept * env * np.float32(0.18)
    return buf


def make_tamborzao_turnaround_1beat(seed: int = 6271) -> np.ndarray:
    """Exact 1-beat syncopated atabaque + pancadao turnaround across beat 4."""
    n = SAMPLES_PER_BEAT
    buf = make_stereo_buffer(n)
    atab_mid = synth_atabaque_tom(pitch_hz=142.0, duration=0.18, drive=1.7, seed=seed)
    atab_lo = synth_atabaque_tom(pitch_hz=98.0, duration=0.22, drive=1.75, seed=seed + 1)
    wood = synth_tamborzao_perc(pitch_hz=freq_of("F5"), duration=0.07, style="wood")
    snare = synth_pancadao_snare(duration=0.16, drive=2.0, seed=seed + 2)

    for frac, smp, gain, pan in (
        (0.00, snare, 0.92, 0.0),
        (0.25, atab_mid, 0.90, -0.30),
        (0.50, atab_mid, 0.94, 0.28),
        (0.625, wood, 0.58, -0.40),
        (0.75, atab_lo, 0.98, 0.0),
    ):
        mix_into(buf, smp, int(round(frac * n)), gain=gain, pan=pan)
    return buf


# ---------------------------------------------------------------------------
# 3. Strictly Mono Punchy Sub-Bass (`sub_bass`, < 115 Hz)
# ---------------------------------------------------------------------------

SUB_PATTERN_GROOVE: tuple[tuple[int, int, str, float, float], ...] = (
    # Bar 0 (Fm9)
    (0, 0, "F1", 5.6, 1.00),
    (0, 6, "F1", 3.6, 0.94),
    (0, 10, "Ab1", 5.4, 0.92),
    # Bar 1 (Dbmaj7)
    (1, 0, "Db1", 5.6, 1.00),
    (1, 6, "Db1", 3.6, 0.94),
    (1, 10, "Ab1", 5.4, 0.92),
    # Bar 2 (Bbm7)
    (2, 0, "Bb1", 5.6, 1.00),
    (2, 6, "Bb1", 3.6, 0.94),
    (2, 10, "F1", 5.4, 0.96),
    # Bar 3 (Eb/C)
    (3, 0, "Eb1", 5.6, 1.00),
    (3, 6, "C2", 3.6, 0.92),
    (3, 10, "Eb1", 5.4, 0.95),
)

SUB_PATTERN_DROP: tuple[tuple[int, int, str, float, float], ...] = (
    # Bar 0 (Fm9)
    (0, 0, "F1", 5.2, 1.00),
    (0, 6, "F1", 3.6, 0.96),
    (0, 10, "F1", 3.6, 0.96),
    (0, 14, "Ab1", 1.8, 0.90),
    # Bar 1 (Dbmaj7)
    (1, 0, "Db1", 5.2, 1.00),
    (1, 6, "Db1", 3.6, 0.96),
    (1, 10, "Ab1", 3.6, 0.94),
    (1, 14, "C2", 1.8, 0.90),
    # Bar 2 (Bbm7)
    (2, 0, "Bb1", 2.8, 1.00),
    (2, 3, "Bb1", 2.8, 0.92),
    (2, 6, "Bb1", 3.6, 0.96),
    (2, 10, "F1", 5.4, 0.98),
    # Bar 3 (Eb/C)
    (3, 0, "Eb1", 5.2, 1.00),
    (3, 6, "C2", 3.6, 0.94),
    (3, 10, "Eb1", 3.6, 0.95),
    (3, 14, "G1", 1.8, 0.90),
)


def sub_bass_loop(bars: int = 4, mode: str = "groove") -> np.ndarray:  # pylint: disable=too-many-locals
    """Strictly mono (< 115 Hz) punchy sub-bass with 4 ms attack & 95 Hz / 22 ms punch drop."""
    buf = make_stereo_buffer(SAMPLES_PER_BAR * bars)
    pattern = SUB_PATTERN_DROP if mode in ("drop", "switch") else SUB_PATTERN_GROOVE
    cache: dict[tuple[str, float], np.ndarray] = {}

    for bar_idx in range(bars):
        p_bar = bar_idx % 4
        bar_off = bar_idx * SAMPLES_PER_BAR
        for ev_bar, st, note_name, st_len, gain in pattern:
            if ev_bar != p_bar:
                continue
            key = (note_name, st_len)
            if key not in cache:
                cache[key] = synth_sub_bass(
                    freq_of(note_name),
                    duration=step_duration_s(st_len, 16),
                    attack_s=0.004,
                    punch_start_hz=95.0,
                    punch_ms=22.0,
                    sample_rate=SAMPLE_RATE,
                )
            mix_into(buf, cache[key], bar_off + step_to_sample(st, 16), gain=gain, pan=0.0)

    # Strictly mono (< 115 Hz) calibrated for bus_soft_clip(1.48, 0.50, drive) saturation
    mono = 0.5 * (buf[:, 0] + buf[:, 1])
    clean = lowpass_filter(mono, cutoff_hz=115.0, order=4, sample_rate=SAMPLE_RATE)
    peak = float(np.max(np.abs(clean)))
    if peak > 1e-5:
        clean = (clean * np.float32(0.78 / peak)).astype(np.float32)
    return np.column_stack((clean, clean)).astype(np.float32)


# ---------------------------------------------------------------------------
# 4. Saturated 120-550 Hz Mid-Bass (`mid_bass`: Groovy + Agro Reese w/ Cutouts)
# ---------------------------------------------------------------------------

MID_BASS_GROOVE: tuple[tuple[int, int, str, float, float], ...] = (
    # Bar 0 (Fm9)
    (0, 0, "F2", 5.4, 0.98),
    (0, 6, "F2", 3.6, 0.92),
    (0, 10, "C2", 3.6, 0.90),
    (0, 14, "Ab2", 1.8, 0.88),
    # Bar 1 (Dbmaj7)
    (1, 0, "Db2", 5.4, 0.98),
    (1, 6, "Ab2", 3.6, 0.92),
    (1, 10, "Db2", 5.2, 0.94),
    # Bar 2 (Bbm7)
    (2, 0, "Bb1", 5.4, 0.98),
    (2, 6, "F2", 3.6, 0.92),
    (2, 10, "Bb2", 5.2, 0.94),
    # Bar 3 (Eb/C)
    (3, 0, "Eb2", 5.4, 0.98),
    (3, 6, "C2", 3.6, 0.92),
    (3, 10, "G2", 3.6, 0.90),
    (3, 14, "C2", 1.8, 0.88),
)


def mid_bass_groovy_loop(  # pylint: disable=too-many-locals
    bars: int = 4, cutoff_hz: float = 520.0
) -> np.ndarray:
    """Saturated 120-550 Hz groovy mid-bass for Groove Lock, Switch-Up & Outro."""
    buf = make_stereo_buffer(SAMPLES_PER_BAR * bars)
    safe_cut = float(np.clip(cutoff_hz, 260.0, 550.0))
    cache: dict[tuple[str, float], np.ndarray] = {}

    for bar_idx in range(bars):
        p_bar = bar_idx % 4
        bar_off = bar_idx * SAMPLES_PER_BAR
        for ev_bar, st, note_name, st_len, gain in MID_BASS_GROOVE:
            if ev_bar != p_bar:
                continue
            key = (note_name, st_len)
            if key not in cache:
                cache[key] = synth_groovy_mid_bass(
                    freq_of(note_name),
                    duration=step_duration_s(st_len, 16),
                    cutoff_hz=safe_cut,
                    sample_rate=SAMPLE_RATE,
                )
            mix_into(buf, cache[key], bar_off + step_to_sample(st, 16), gain=gain, pan=0.0)

    band = bandpass_filter(buf, low_hz=120.0, high_hz=550.0, order=3, sample_rate=SAMPLE_RATE)
    driven = soft_clip(band, drive=1.28)
    peak = float(np.max(np.abs(driven)))
    if peak > 1e-5:
        driven = (driven * np.float32(0.74 / peak)).astype(np.float32)
    return driven


def build_drop_micro_cutouts(
    start_bar: int,
    end_bar: int,
    *,
    climax: bool = False,
) -> list[tuple[int, int]]:
    """Build deterministic 165-240 ms pre-impact micro-cutout windows (relative to span start).

    Returns list of `(cut_start_sample, cut_end_sample)` strictly within `165-240 ms`
    positioned right before key 4-bar / 8-bar impact downbeats.
    """
    num_bars = end_bar - start_bar + 1
    total_n = num_bars * SAMPLES_PER_BAR
    durations_ms = (185.0, 215.0, 175.0, 230.0) if not climax else (195.0, 225.0, 180.0, 235.0)
    cutouts: list[tuple[int, int]] = []

    # Place pre-impact micro-cutouts right before every 4th bar impact (bars +4, +8, +12, ...)
    for rel_bar in range(4, num_bars, 4):
        impact = rel_bar * SAMPLES_PER_BAR
        dur_ms = durations_ms[(rel_bar // 4 - 1) % len(durations_ms)]
        cut_len = int(round((dur_ms / 1000.0) * SAMPLE_RATE))
        c0 = max(0, impact - cut_len)
        c1 = min(total_n, impact)
        if c1 > c0:
            cutouts.append((c0, c1))
    return cutouts


def render_reese_mid_bass_span(  # pylint: disable=too-many-locals
    start_bar: int,
    end_bar: int,
    *,
    climax: bool = False,
) -> tuple[np.ndarray, list[tuple[int, int]]]:
    """Render 120-550 Hz agro Reese + groovy mid-bass with 165-240 ms pre-impact cutouts."""
    num_bars = end_bar - start_bar + 1
    total_n = num_bars * SAMPLES_PER_BAR

    # Continuous F-minor Reese note sequence locked to Fm9 -> Dbmaj7 -> Bbm7 -> Eb/C
    bar_notes = (
        (("F1", 0, 10), ("Ab1", 10, 16)),
        (("Db1", 0, 10), ("C2", 10, 16)),
        (("Bb1", 0, 10), ("F1", 10, 16)),
        (("Eb1", 0, 10), ("C2", 10, 14), ("G1", 14, 16)),
    )
    note_events: list[tuple[int, int, float]] = []
    for rel_bar in range(num_bars):
        bar_off = rel_bar * SAMPLES_PER_BAR
        for note_name, st0, st1 in bar_notes[rel_bar % 4]:
            s0 = bar_off + step_to_sample(st0, 16)
            s1 = bar_off + step_to_sample(st1, 16)
            note_events.append((s0, s1, freq_of(note_name)))

    cutouts_rel = build_drop_micro_cutouts(start_bar, end_bar, climax=climax)
    reese_raw = synth_agro_reese_bass(
        note_events,
        total_samples=total_n,
        cutouts_samples=cutouts_rel,
        drive=4.9 if climax else 4.2,
        glide_ms=30.0,
        sample_rate=SAMPLE_RATE,
    )

    # Layer groovy mid-bass punch underneath & band-limit cleanly to 120-550 Hz
    groovy_tile = np.tile(mid_bass_groovy_loop(bars=4, cutoff_hz=540.0), ((num_bars + 3) // 4, 1))[
        :total_n
    ]
    reese_mid = bandpass_filter(
        reese_raw, low_hz=120.0, high_hz=550.0, order=3, sample_rate=SAMPLE_RATE
    )
    blended = (reese_mid * np.float32(0.72) + groovy_tile * np.float32(0.46)).astype(np.float32)
    blended = soft_clip(blended, drive=1.32)

    # Re-apply razor-sharp cutout envelope post-filter so filter ringing never bleeds into cutouts
    fade_out_n = max(1, int(0.004 * SAMPLE_RATE))
    fade_in_n = max(1, int(0.003 * SAMPLE_RATE))
    cut_env = np.ones(total_n, dtype=np.float32)
    for c0, c1 in cutouts_rel:
        cut_env[c0:c1] = 0.0
        fo0 = max(0, c0 - fade_out_n)
        if c0 > fo0:
            cut_env[fo0:c0] *= np.linspace(1.0, 0.0, c0 - fo0, dtype=np.float32)
        fi1 = min(total_n, c1 + fade_in_n)
        if fi1 > c1:
            cut_env[c1:fi1] *= np.linspace(0.0, 1.0, fi1 - c1, dtype=np.float32)
    blended *= cut_env[:, np.newaxis]

    peak = float(np.max(np.abs(blended)))
    if peak > 1e-5:
        blended = (blended * np.float32(0.76 / peak)).astype(np.float32)

    # Return absolute song-sample cutouts alongside the rendered stereo buffer
    span_offset = bar_to_sample(start_bar - 1)
    cutouts_abs = [(span_offset + c0, span_offset + c1) for c0, c1 in cutouts_rel]
    return blended, cutouts_abs


# ---------------------------------------------------------------------------
# 5. Remastered Spacious F-Minor Cowbell Lead (`cowbell_lead`)
# ---------------------------------------------------------------------------


def synth_remastered_cowbell(  # pylint: disable=too-many-locals
    freq: float,
    duration: float = 0.24,
    drive: float = 3.8,
) -> np.ndarray:
    """Grungy cowbell saw + transient +14 st 18 ms pitch-drop punch + 210 Hz HPF."""
    n = max(16, int(duration * SAMPLE_RATE))
    t = np.arange(n, dtype=np.float64) / float(SAMPLE_RATE)

    # 1) Core distorted cowbell + octave-down saw bite from synth.py
    cb_core = synth_grungy_cowbell_saw(
        freq, duration=duration, drive=drive, sample_rate=SAMPLE_RATE
    )
    if cb_core.shape[0] < n:
        cb_core = np.pad(cb_core, (0, n - cb_core.shape[0]))
    else:
        cb_core = cb_core[:n]

    # 2) Crisp transient +14 st -> target pitch drop over 18 ms for Brazilian/Drift bite
    drop_s = 0.018
    start_f = float(freq) * (2.0 ** (14.0 / 12.0))
    prog = np.clip(t / drop_s, 0.0, 1.0)
    f_curve = float(freq) + (start_f - float(freq)) * np.exp(-5.4 * prog)
    f_curve = np.where(t >= drop_s, float(freq), f_curve)
    phase = np.cumsum(f_curve / float(SAMPLE_RATE))

    sq_a = np.sign(np.sin(2.0 * np.pi * phase))
    sq_b = np.sign(np.sin(2.0 * np.pi * (phase * 1.481)))
    punch_raw = (0.56 * sq_a + 0.44 * sq_b).astype(np.float32)
    bp_center = 950.0 if freq <= 560.0 else min(2100.0, 950.0 + (freq - 560.0) * 1.05)
    punch_bp = biquad_bandpass(
        punch_raw, center_hz=bp_center, q_factor=2.9, sample_rate=SAMPLE_RATE
    )
    punch_env = (np.exp(-t / 0.022) * np.minimum(1.0, t / 0.0010)).astype(np.float32)

    mixed = cb_core * np.float32(0.76) + punch_bp * punch_env * np.float32(0.62)
    fade_n = min(n, int(0.012 * SAMPLE_RATE))
    if fade_n > 1:
        mixed[-fade_n:] *= np.linspace(1.0, 0.0, fade_n, dtype=np.float32)

    cleaned = highpass_filter(mixed, cutoff_hz=210.0, order=2, sample_rate=SAMPLE_RATE)
    return (soft_clip(cleaned * np.float32(1.15), drive=1.45) * np.float32(0.88)).astype(np.float32)


def build_cowbell_step_events(  # pylint: disable=too-many-locals
    bars: int = 8,
    *,
    variant: str = "main",
    mutate: bool = False,
    start_bar_global: int = 1,
    seed: int = 6501,
) -> list[StepEvent]:
    """Build exact original `sunset` cowbell StepEvents with restrained 8th-bar turnaround.

    - Bars 1-7 of every 8-bar phrase remain 100% faithful (exact pitches, step positions,
      and note count from `tracks/sunset/patterns.py`, zero `syncopate_shift`, zero extra hits).
    - When `mutate=True`, only the final 2 notes of Bar 8 of each 8-bar phrase receive a
      restrained `PatternMutator` / `HarmonyTrack`-locked turnaround variation:
      penultimate hit resolves to the HarmonyTrack-locked 5th (C5/C6 on Eb/C) and the final
      hit lifts +12 st via `PatternMutator.octave_scatter(..., prob=1.0, shifts=(12,))`.
    """
    is_high = variant == "high"
    hook = COWBELL_HOOK_HIGH if is_high else COWBELL_HOOK_MAIN

    # Expand the exact 4-bar original sunset cowbell melody across all requested bars
    events: list[StepEvent] = []
    for rep_start in range(0, bars, 4):
        for idx, item in enumerate(hook):
            bar_in_4 = item[0]
            abs_bar = rep_start + bar_in_4
            if abs_bar >= bars:
                continue
            st, note_name, st_len, vel = item[1], item[2], item[3], item[4]
            pan = float(item[5]) if is_high else (-0.14 if idx % 2 == 0 else 0.14)
            events.append(
                StepEvent(
                    step=abs_bar * 16 + st,
                    note_or_fn=note_to_midi(note_name),
                    velocity=float(vel),
                    pan=pan,
                    duration_steps=float(st_len),
                )
            )

    if not mutate or bars < 8:
        return events

    mutator = PatternMutator(steps_per_bar=16, harmony=HARMONY_TRACK, seed=seed + 29)
    mutated: list[StepEvent] = []

    for bar_idx in range(bars):
        b_start = bar_idx * 16
        b_end = b_start + 16
        bar_evs = [ev for ev in events if b_start <= ev.step < b_end]
        if (bar_idx + 1) % 8 != 0 or len(bar_evs) < 2:
            mutated.extend(bar_evs)
            continue

        # Bar 8 of each 8-bar phrase: keep all earlier hits untouched; mutate ONLY final 2 notes
        g_bar = int(start_bar_global) + bar_idx
        mutated.extend(bar_evs[:-2])

        penult_ev = bar_evs[-2]
        final_ev = bar_evs[-1]

        # Penultimate hit: HarmonyTrack-locked 5th resolution (F->C on Eb/C, same octave register)
        fifth_base = note_to_midi("F5") if is_high else note_to_midi("F4")
        fifth_midi = HARMONY_TRACK.harmonize_interval(
            fifth_base, bar=g_bar, semitones=7, mode="chord"
        )
        resolved_penult = StepEvent(
            step=penult_ev.step,
            note_or_fn=fifth_midi,
            velocity=penult_ev.velocity,
            prob=penult_ev.prob,
            ratchet=penult_ev.ratchet,
            pan=penult_ev.pan,
            duration_steps=penult_ev.duration_steps,
            condition=penult_ev.condition,
        )

        # Final turnaround hit: subtle +12 st octave lift via PatternMutator.octave_scatter
        lifted_final = mutator.octave_scatter(
            [final_ev], prob=1.0, shifts=(12,), bar_number=g_bar
        )[0]
        mutated.extend((resolved_penult, lifted_final))

    return mutated


def cowbell_lead_loop(  # pylint: disable=too-many-locals
    bars: int = 8,
    *,
    variant: str = "main",
    mutate: bool = False,
    start_bar_global: int = 1,
    seed: int = 6501,
) -> np.ndarray:
    """Render exact `sunset` cowbell hook (+ optional Bar-8 turnaround) w/ RR, chorus & HPF."""
    lead_drive = 4.2 if variant == "high" else 3.7

    # Wrap each (midi_note, duration_steps) hit in VelocityRoundRobinVoice
    rr_cache: dict[tuple[int, float], VelocityRoundRobinVoice] = {}

    def _voice_fn(midi_note: int, dur_s: float, vel: float) -> np.ndarray:
        dur_key = round(max(0.13 if variant == "high" else 0.14, dur_s), 3)
        key = (int(midi_note), dur_key)
        if key not in rr_cache:
            base = synth_remastered_cowbell(
                midi_to_freq(int(midi_note)), duration=dur_key, drive=lead_drive
            )
            rr_cache[key] = VelocityRoundRobinVoice(
                base,
                layers=4,
                pitch_cents=8.0,
                lpf_min_hz=3200.0,
                lpf_max_hz=14500.0,
                transient_snap=0.22,
                seed=seed + int(midi_note) * 7,
            )
        return rr_cache[key].hit(velocity=vel)

    events = build_cowbell_step_events(
        bars=bars,
        variant=variant,
        mutate=mutate,
        start_bar_global=start_bar_global,
        seed=seed,
    )

    # Straight 16th grid (swing=0.50, jitter_ms=0.0) to stay 100% faithful to original step timing
    raw = render_step_sequence(
        events,
        samples_per_bar=SAMPLES_PER_BAR,
        bars=bars,
        swing=0.50,
        jitter_ms=0.0,
        velocity_accents=(1.0,) * 16,
        voice_fn=_voice_fn,
        seed=seed + 41,
    )
    chorused = effect_stereo_chorus(raw, rate=0.55, depth_ms=3.0, mix=0.26, sample_rate=SAMPLE_RATE)
    return highpass_filter(chorused, cutoff_hz=210.0, order=2, sample_rate=SAMPLE_RATE)


# ---------------------------------------------------------------------------
# 6. Counter-Melody & Atmospheric Harmony Bed (`counter_atmo`)
# ---------------------------------------------------------------------------


def _synth_dark_formant_stab(  # pylint: disable=too-many-locals
    freq: float,
    duration: float,
    cutoff_hz: float = 2150.0,
) -> np.ndarray:
    """Contrasting +12 st dark resonant formant/brass accent stab for phrase peaks."""
    n = max(16, int(duration * SAMPLE_RATE))
    t = np.arange(n, dtype=np.float64) / float(SAMPLE_RATE)
    stereo = make_stereo_buffer(n)

    for ratio, pan, gain in (
        (0.993, -0.44, 0.34),
        (1.000, 0.00, 0.38),
        (1.007, 0.44, 0.34),
        (0.500, 0.00, 0.30),
    ):
        frac = (float(freq) * ratio * t) % 1.0
        saw = (2.0 * frac - 1.0).astype(np.float32)
        mix_into(stereo, saw, 0, gain=gain, pan=pan)

    form_lo = biquad_bandpass(stereo, center_hz=640.0, q_factor=2.4, sample_rate=SAMPLE_RATE)
    form_hi = biquad_bandpass(stereo, center_hz=1480.0, q_factor=2.8, sample_rate=SAMPLE_RATE)
    lpf_body = resonant_lowpass(
        stereo, cutoff_hz=cutoff_hz, resonance=0.40, sample_rate=SAMPLE_RATE
    )
    voiced = lpf_body * np.float32(0.46) + form_lo * np.float32(0.50) + form_hi * np.float32(0.44)

    env = adsr_envelope(
        n,
        attack_s=0.008,
        decay_s=min(0.11, duration * 0.42),
        sustain=0.58,
        release_s=min(0.065, duration * 0.30),
        sample_rate=SAMPLE_RATE,
    )
    shaped = highpass_filter(voiced * env[:, np.newaxis], 220.0, order=2, sample_rate=SAMPLE_RATE)
    return (soft_clip(shaped * np.float32(1.22), drive=2.0) * np.float32(0.84)).astype(np.float32)


def _render_harmonic_bed(  # pylint: disable=too-many-locals
    bars: int,
    *,
    octave_lift: bool = False,
    tape_arp: bool = True,
) -> np.ndarray:
    """Render warm minor pad + analog strings + pad arp locked to Fm9->Dbmaj7->Bbm7->Eb/C."""
    total_n = SAMPLES_PER_BAR * bars
    pad_buf = make_stereo_buffer(total_n)
    arp_buf = make_stereo_buffer(total_n)
    voicings = CHORD_VOICINGS_CLIMAX if octave_lift else CHORD_VOICINGS
    bar_dur = SAMPLES_PER_BAR / float(SAMPLE_RATE)

    arp_cache: dict[str, np.ndarray] = {}
    arp_note_dur = step_duration_s(2.4, 16)

    for bar_idx in range(bars):
        bar_off = bar_idx * SAMPLES_PER_BAR
        _c_name, notes = voicings[bar_idx % len(voicings)]
        chord_freqs = [freq_of(n) for n in notes]

        # Warm minor pad + lush analog strings layered softly
        pad = synth_warm_minor_pad(
            chord_freqs,
            duration=bar_dur * 1.04,
            start_cutoff_hz=720.0 if not octave_lift else 960.0,
            end_cutoff_hz=1750.0 if not octave_lift else 2550.0,
            sample_rate=SAMPLE_RATE,
        )
        strings = synth_analog_strings(
            chord_freqs,
            duration=bar_dur * 1.04,
            cutoff_hz=2100.0 if not octave_lift else 2850.0,
            sample_rate=SAMPLE_RATE,
        )
        mix_into(pad_buf, pad, bar_off, gain=0.66)
        mix_into(pad_buf, strings, bar_off, gain=0.52)

        # Up-and-down chord-locked 8th-note pad arp
        arp_seq = list(notes) + list(reversed(notes[1:-1]))
        for idx in range(8):
            note_name = arp_seq[idx % len(arp_seq)]
            if note_name not in arp_cache:
                arp_cache[note_name] = synth_pad_arp(
                    freq_of(note_name), duration=arp_note_dur, sample_rate=SAMPLE_RATE
                )
            vel = 0.78 if idx in (0, 4) else 0.58
            mix_into(arp_buf, arp_cache[note_name], bar_off + step_to_sample(idx * 2, 16), gain=vel)

    if tape_arp:
        arp_buf = effect_tape_wobble(
            arp_buf,
            wow_rate=0.42,
            wow_depth=0.0022,
            flutter_rate=5.2,
            flutter_depth=0.0006,
            sample_rate=SAMPLE_RATE,
        )

    combined = pad_buf * np.float32(0.76) + arp_buf * np.float32(0.68)
    return highpass_filter(combined, cutoff_hz=185.0, order=2, sample_rate=SAMPLE_RATE)


def counter_drop_interplay(  # pylint: disable=too-many-locals,too-many-branches
    bars: int = 8,
    *,
    start_bar_global: int = 33,
    climax: bool = False,
) -> np.ndarray:
    """HarmonyTrack-locked portamento glides, glitch chirps, +12 st formant stabs & climax lift."""
    total_n = SAMPLES_PER_BAR * bars
    buf = make_stereo_buffer(total_n)

    # 1) HarmonyTrack-locked buzzy portamento octave/fifth glides in phrase spaces
    porta_specs = (
        # (bar_in_4, st0, st1, raw_midi, vel)
        (0, 8, 12, note_to_midi("C5"), 0.76),
        (0, 12, 16, note_to_midi("F5"), 0.84),
        (1, 10, 14, note_to_midi("Ab5"), 0.80),
        (1, 14, 16, note_to_midi("F5"), 0.72),
        (2, 8, 12, note_to_midi("Db5"), 0.78),
        (2, 12, 16, note_to_midi("Bb5"), 0.86),
        (3, 8, 12, note_to_midi("G5"), 0.82),
        (3, 12, 16, note_to_midi("Eb5"), 0.78),
    )
    porta_events: list[tuple[int, int, float, float]] = []
    for bar_idx in range(bars):
        g_bar = start_bar_global + bar_idx
        bar_off = bar_idx * SAMPLES_PER_BAR
        p_bar = bar_idx % 4
        # In Drop 1, play portamento on second half of 8-bar phrase; in Climax, full 8 bars
        if not climax and (bar_idx % 8) < 4:
            continue
        for ev_bar, st0, st1, raw_midi, vel in porta_specs:
            if ev_bar != p_bar:
                continue
            snapped = HARMONY_TRACK.snap_to_harmony(raw_midi, bar=g_bar, mode="chord_or_scale")
            porta_events.append(
                (
                    bar_off + step_to_sample(st0, 16),
                    bar_off + step_to_sample(st1, 16),
                    midi_to_freq(snapped),
                    vel,
                )
            )
    if porta_events:
        porta_buf = synth_buzzy_portamento(
            porta_events,
            total_samples=total_n,
            glide_ms=92.0,
            drive=2.6 if climax else 2.2,
            sample_rate=SAMPLE_RATE,
        )
        buf += porta_buf * np.float32(0.56 if climax else 0.48)

    # 2) HarmonyTrack-locked beepy glitch call-and-response chirps answering in cowbell rests
    glitch_specs = (
        # (bar_in_4, step16, note_name, step_len, glitch_st, pan)
        (1, 12, "Ab5", 1.5, 7.0, -0.34),
        (1, 14, "C6", 1.5, 12.0, 0.34),
        (3, 14, "Bb5", 1.5, 7.0, -0.32),
        (0, 14, "Eb5", 1.2, 12.0, 0.36),
    )
    for bar_idx in range(bars):
        g_bar = start_bar_global + bar_idx
        bar_off = bar_idx * SAMPLES_PER_BAR
        p_bar = bar_idx % 4
        for ev_bar, st, note_name, st_len, g_st, pan in glitch_specs:
            if ev_bar != p_bar:
                continue
            if not climax and ev_bar == 0:
                continue
            snapped = HARMONY_TRACK.snap_to_harmony(
                note_to_midi(note_name), bar=g_bar, mode="chord_or_scale"
            )
            chirp = synth_beepy_glitch_lead(
                midi_to_freq(snapped),
                duration=step_duration_s(st_len, 16),
                glitch_semitones=g_st,
                glitch_at=0.44,
                sample_rate=SAMPLE_RATE,
            )
            mix_into(
                buf,
                chirp,
                bar_off + step_to_sample(st, 16),
                gain=0.44 if climax else 0.38,
                pan=pan,
            )

    # 3) +12 st dark formant accent stabs strictly on the 3 key phrase peaks
    formant_peaks = (
        (0, 6, "C5", 2.4, 0.82),
        (2, 6, "F5", 2.4, 0.86),
        (3, 0, "Eb5", 2.6, 0.88),
    )
    stab_cache: dict[tuple[int, float], np.ndarray] = {}
    for bar_idx in range(bars):
        g_bar = start_bar_global + bar_idx
        bar_off = bar_idx * SAMPLES_PER_BAR
        p_bar = bar_idx % 4
        for ev_bar, st, src_note, st_len, vel in formant_peaks:
            if ev_bar != p_bar:
                continue
            target_midi = HARMONY_TRACK.harmonize_interval(
                note_to_midi(src_note), bar=g_bar, semitones=12, mode="chord_or_scale"
            )
            key = (target_midi, st_len)
            if key not in stab_cache:
                stab_cache[key] = _synth_dark_formant_stab(
                    midi_to_freq(target_midi),
                    duration=step_duration_s(st_len, 16),
                    cutoff_hz=2350.0 if climax else 1950.0,
                )
            mix_into(buf, stab_cache[key], bar_off + step_to_sample(st, 16), gain=vel * 0.62)

    # 4) In Sunset Overdrive Climax, add octave-lifted lush harmonic bed
    if climax:
        bed = _render_harmonic_bed(bars, octave_lift=True, tape_arp=False)
        buf += bed * np.float32(0.56)

    return highpass_filter(buf, cutoff_hz=190.0, order=2, sample_rate=SAMPLE_RATE)


def counter_breakdown_lush(  # pylint: disable=too-many-locals
    bars: int = 8,
    *,
    start_bar_global: int = 65,
    octave_lift: bool = False,
) -> np.ndarray:
    """Golden Hour Breakdown & Outro bed: warm pad + analog strings + tape-wobble arp."""
    total_n = SAMPLES_PER_BAR * bars
    buf = _render_harmonic_bed(bars, octave_lift=octave_lift, tape_arp=True)

    # Add gentle HarmonyTrack-locked portamento shimmer on bars 5-8 of the breakdown
    if bars >= 4:
        porta_events: list[tuple[int, int, float, float]] = []
        shimmer = (
            (0, 0, 8, "C5", 0.52),
            (1, 0, 8, "Ab4", 0.50),
            (2, 0, 8, "Db5", 0.54),
            (3, 0, 12, "Eb5", 0.56),
        )
        for bar_idx in range(bars):
            g_bar = start_bar_global + bar_idx
            bar_off = bar_idx * SAMPLES_PER_BAR
            for ev_bar, st0, st1, n_name, vel in shimmer:
                if ev_bar == (bar_idx % 4):
                    snapped = HARMONY_TRACK.snap_to_harmony(
                        note_to_midi(n_name), bar=g_bar, mode="chord"
                    )
                    porta_events.append(
                        (
                            bar_off + step_to_sample(st0, 16),
                            bar_off + step_to_sample(st1, 16),
                            midi_to_freq(snapped),
                            vel,
                        )
                    )
        if porta_events:
            porta = synth_buzzy_portamento(
                porta_events,
                total_samples=total_n,
                glide_ms=135.0,
                drive=1.45,
                sample_rate=SAMPLE_RATE,
            )
            porta = lowpass_filter(porta, cutoff_hz=1850.0, order=2, sample_rate=SAMPLE_RATE)
            buf += porta * np.float32(0.32)

    return buf


def counter_switchup_accent(  # pylint: disable=too-many-locals
    bars: int = 8,
    *,
    start_bar_global: int = 81,
) -> np.ndarray:
    """Brazilian Switch-Up counter layer: +12 st formant accents + sparse glitch chirps."""
    total_n = SAMPLES_PER_BAR * bars
    buf = make_stereo_buffer(total_n)

    # Sparse +12 st dark formant peaks locked to HarmonyTrack
    for bar_idx in range(bars):
        g_bar = start_bar_global + bar_idx
        bar_off = bar_idx * SAMPLES_PER_BAR
        p_bar = bar_idx % 4
        if p_bar in (0, 2, 3):
            src_note = "C5" if p_bar == 0 else ("F5" if p_bar == 2 else "Eb5")
            st = 6 if p_bar in (0, 2) else 0
            target_midi = HARMONY_TRACK.harmonize_interval(
                note_to_midi(src_note), bar=g_bar, semitones=12, mode="chord_or_scale"
            )
            stab = _synth_dark_formant_stab(
                midi_to_freq(target_midi),
                duration=step_duration_s(2.4, 16),
                cutoff_hz=2050.0,
            )
            mix_into(buf, stab, bar_off + step_to_sample(st, 16), gain=0.60)
        if p_bar == 1:
            snapped = HARMONY_TRACK.snap_to_harmony(
                note_to_midi("C6"), bar=g_bar, mode="chord_or_scale"
            )
            chirp = synth_beepy_glitch_lead(
                midi_to_freq(snapped),
                duration=step_duration_s(1.6, 16),
                glitch_semitones=12.0,
                glitch_at=0.42,
                sample_rate=SAMPLE_RATE,
            )
            mix_into(buf, chirp, bar_off + step_to_sample(12, 16), gain=0.38, pan=0.32)

    # Light atmospheric arp shimmer in second half of 8-bar switch-up phrase
    bed = _render_harmonic_bed(bars, octave_lift=False, tape_arp=True)
    bed_mask = np.linspace(0.18, 0.42, total_n, dtype=np.float32)[:, np.newaxis]
    buf += bed * bed_mask
    return highpass_filter(buf, cutoff_hz=195.0, order=2, sample_rate=SAMPLE_RATE)


__all__ = [
    "COWBELL_HOOK_HIGH",
    "COWBELL_HOOK_MAIN",
    "GROOVE_JITTER_MS",
    "GROOVE_SWING",
    "MID_BASS_GROOVE",
    "POCKET_ACCENTS",
    "SUB_PATTERN_DROP",
    "SUB_PATTERN_GROOVE",
    "build_cowbell_step_events",
    "build_drop_micro_cutouts",
    "compute_hook_negative_space",
    "counter_breakdown_lush",
    "counter_drop_interplay",
    "counter_switchup_accent",
    "cowbell_lead_loop",
    "kick_snare_agro_drop",
    "kick_snare_groove",
    "kick_snare_intro",
    "make_tamborzao_turnaround_1beat",
    "make_timestretch_fill_1bar",
    "make_timestretch_fill_2bar",
    "mid_bass_groovy_loop",
    "perc_hats_drift_drop",
    "perc_hats_groove",
    "perc_hats_intro",
    "render_reese_mid_bass_span",
    "sub_bass_loop",
    "synth_remastered_cowbell",
]
