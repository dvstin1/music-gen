# SPDX-License-Identifier: CC-BY-SA-4.0
# Copyright 2026 Dustin Massop
"""Submerged Signal patterns: 174 BPM two-step DnB breaks, neuro Reese, dub stabs & liquid arp."""

from __future__ import annotations

import math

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
    effect_stereo_chorus,
    highpass_filter,
    lowpass_filter,
    lowpass_sweep,
    make_stereo_buffer,
    mix_into,
    parallel_drum_glue,
    soft_clip,
    stereo_reverb_swell,
    synth_analog_strings,
    synth_pluck_counter,
    synth_soft_bell_pluck,
    synth_sub_bass,
    transient_shaper,
)
from tracks.submerged_signal.config import (
    BASS_ROOTS,
    CHORD_VOICINGS,
    HARMONY_TRACK,
    SAMPLE_RATE,
    SAMPLES_PER_BAR,
    freq_of,
    midi_to_freq,
    note_to_midi,
    step_duration_s,
    step_to_sample,
)

# ---------------------------------------------------------------------------
# 1. Dedicated 174 BPM Liquid-Tech DnB Drum Voices
# ---------------------------------------------------------------------------


def synth_dnb_kick(
    duration: float = 0.145,
    drive: float = 1.9,
    seed: int = 8101,
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    """Tight, punchy 174 BPM DnB kick: fast 178->52 Hz drop clearing room for sub-bass."""
    n = max(1, int(duration * sample_rate))
    t = np.arange(n, dtype=np.float64) / float(sample_rate)
    rng = np.random.default_rng(seed)

    sweep_s = 0.022
    prog = np.clip(t / sweep_s, 0.0, 1.0)
    f_env = 52.0 + (178.0 - 52.0) * np.exp(-5.6 * prog)
    f_env = np.where(t >= sweep_s, 52.0, f_env)
    phase = 2.0 * np.pi * np.cumsum(f_env) / float(sample_rate)
    body = np.sin(phase)

    # Crisp transient beater tick
    click = np.sin(2.0 * np.pi * 2350.0 * t) * np.exp(-t / 0.0020) * 0.34
    snap = highpass_filter(
        rng.standard_normal(n).astype(np.float32), 2600.0, order=2, sample_rate=sample_rate
    )
    snap = snap * np.exp(-t / 0.0024).astype(np.float32) * np.float32(0.14)

    amp = np.exp(-t / 0.048) * np.minimum(1.0, t / 0.0008)
    fade_len = min(n, int(0.012 * sample_rate))
    if fade_len > 0:
        amp[-fade_len:] *= np.linspace(1.0, 0.0, fade_len)

    raw = ((body * 0.96 + click) * amp).astype(np.float32) + snap
    return (soft_clip(raw, drive=drive) * np.float32(0.95)).astype(np.float32)


def synth_dnb_snare(
    duration: float = 0.165,
    tone_hz: float = 200.0,
    ghost: bool = False,
    seed: int = 8201,
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    """Crisp high-tuned 200 Hz DnB breakbeat snare (or light wire ghost snare)."""
    actual_dur = 0.088 if ghost else duration
    n = max(1, int(actual_dur * sample_rate))
    t = np.arange(n, dtype=np.float64) / float(sample_rate)
    rng = np.random.default_rng(seed)

    base_f = tone_hz * (1.08 if ghost else 1.0)
    f_body = base_f * (1.0 + 0.24 * np.exp(-t / 0.010))
    phase = 2.0 * np.pi * np.cumsum(f_body) / float(sample_rate)
    body_tau = 0.020 if ghost else 0.036
    shell = (
        np.sin(phase) * np.exp(-t / body_tau)
        + 0.26 * np.sin(phase * 1.98) * np.exp(-t / (body_tau * 0.55))
    ).astype(np.float32)

    noise = rng.standard_normal(n).astype(np.float32)
    wire = bandpass_filter(noise, 1850.0, 11200.0, order=2, sample_rate=sample_rate)
    crack = biquad_bandpass(noise, center_hz=3100.0, q_factor=1.6, sample_rate=sample_rate)

    noise_tau = 0.028 if ghost else 0.056
    noise_env = np.exp(-t / noise_tau).astype(np.float32)
    attack = np.minimum(1.0, t / (0.0014 if ghost else 0.0005)).astype(np.float32)

    if ghost:
        combined = shell * np.float32(0.42) + wire * noise_env * np.float32(0.68)
    else:
        combined = (
            shell * np.float32(0.78)
            + wire * noise_env * np.float32(0.82)
            + crack * np.exp(-t / 0.014).astype(np.float32) * np.float32(0.42)
        )

    fade_len = min(n, int(0.010 * sample_rate))
    if fade_len > 0:
        attack[-fade_len:] *= np.linspace(1.0, 0.0, fade_len, dtype=np.float32)

    driven = soft_clip(combined * attack, drive=1.35 if ghost else 1.85)
    return (driven * np.float32(0.78 if ghost else 0.90)).astype(np.float32)


def synth_dnb_hat(
    duration: float = 0.048,
    is_open: bool = False,
    seed: int = 8301,
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    """Crisp bright DnB metallic hi-hat / ride tick (> 7 kHz) built for choke-group shuffles."""
    actual_dur = max(0.21, duration) if is_open else max(0.028, duration)
    n = max(1, int(actual_dur * sample_rate))
    t = np.arange(n, dtype=np.float64) / float(sample_rate)
    rng = np.random.default_rng(seed)

    metal = np.zeros(n, dtype=np.float64)
    for mf in (317.4, 471.2, 628.9, 845.6, 1138.0, 1521.4):
        metal += np.sign(np.sin(2.0 * np.pi * mf * t))
    metal /= 6.0

    noise = rng.standard_normal(n)
    raw = (0.42 * metal + 0.58 * noise).astype(np.float32)
    crisp = highpass_filter(raw, 7100.0, order=3, sample_rate=sample_rate)
    crisp = lowpass_filter(crisp, 16800.0, order=2, sample_rate=sample_rate)

    tau = 0.095 if is_open else min(0.018, actual_dur * 0.36)
    env = np.exp(-t / tau) * np.minimum(1.0, t / 0.0005)
    fade_len = min(n, int(0.006 * sample_rate))
    if fade_len > 0:
        env[-fade_len:] *= np.linspace(1.0, 0.0, fade_len)

    return (crisp * env.astype(np.float32) * np.float32(0.58)).astype(np.float32)


def _synth_dnb_rim_perc(
    pitch_hz: float = 1320.0,
    duration: float = 0.055,
    kind: str = "rim",
    seed: int = 8401,
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    """Dry woody DnB rimshot, tick shaker, or muted bongo knock for Euclidean polyrhythms."""
    n = max(1, int(duration * sample_rate))
    t = np.arange(n, dtype=np.float64) / float(sample_rate)
    rng = np.random.default_rng(seed)

    if kind == "shaker":
        noise = rng.standard_normal(n).astype(np.float32)
        bp = bandpass_filter(noise, 5400.0, 13800.0, order=2, sample_rate=sample_rate)
        env = np.sin(np.pi * np.clip(t / max(1e-4, duration), 0.0, 1.0)) ** 1.4
        return (bp * env.astype(np.float32) * np.float32(0.42)).astype(np.float32)

    if kind == "bongo":
        f_env = pitch_hz * (1.0 + 0.55 * np.exp(-t / 0.009))
        ph = 2.0 * np.pi * np.cumsum(f_env) / float(sample_rate)
        sig = (np.sin(ph) + 0.28 * np.sin(ph * 2.18) * np.exp(-t / 0.016)) * np.exp(-t / 0.032)
        return (soft_clip(sig.astype(np.float32), drive=1.45) * np.float32(0.56)).astype(np.float32)

    # Dry woody rimshot / sidestick
    f_env = pitch_hz * (1.0 + 0.45 * np.exp(-t / 0.004))
    ph = 2.0 * np.pi * np.cumsum(f_env) / float(sample_rate)
    wood = (np.sin(ph) + 0.55 * np.sin(2.0 * np.pi * pitch_hz * 1.72 * t)) * np.exp(-t / 0.011)
    tick = bandpass_filter(
        rng.standard_normal(n).astype(np.float32), 2200.0, 6500.0, order=2, sample_rate=sample_rate
    )
    raw = wood.astype(np.float32) * np.float32(0.75) + tick * np.exp(-t / 0.006).astype(np.float32) * np.float32(0.40)
    return (soft_clip(raw, drive=1.5) * np.float32(0.60)).astype(np.float32)


# ---------------------------------------------------------------------------
# 2. Layer 1: `drums_dnb` (Two-Step, Ghost Snares, Choke Hats, Glue)
# ---------------------------------------------------------------------------


def _render_choked_dnb_hats(
    bars: int,
    *,
    open_steps_even: tuple[int, ...] = (2, 10),
    open_steps_odd: tuple[int, ...] = (6, 14),
    density: str = "full",
    seed: int = 8310,
) -> np.ndarray:
    """Render rolling 16th DnB hi-hat shuffles using VelocityRoundRobinVoice + choke group."""
    total_n = SAMPLES_PER_BAR * bars
    hat_c_rr = VelocityRoundRobinVoice(
        synth_dnb_hat(duration=0.044, is_open=False, seed=seed),
        layers=6,
        pitch_cents=10.0,
        lpf_min_hz=4200.0,
        lpf_max_hz=16500.0,
        transient_snap=0.26,
        seed=seed + 11,
    )
    hat_o_rr = VelocityRoundRobinVoice(
        synth_dnb_hat(duration=0.22, is_open=True, seed=seed + 1),
        layers=4,
        pitch_cents=8.0,
        lpf_min_hz=5800.0,
        lpf_max_hz=16500.0,
        transient_snap=0.20,
        seed=seed + 12,
    )

    step_list: list[int] = []
    meta: list[tuple[bool, float, float]] = []
    for bar_idx in range(bars):
        open_set = open_steps_even if (bar_idx % 2 == 0) else open_steps_odd
        for st in range(16):
            if density == "intro" and (st % 2 == 1) and st not in (7, 15):
                continue
            is_open = st in open_set
            if is_open:
                vel = 0.72 if density != "intro" else 0.56
                pan = 0.22 if (st % 8 < 4) else -0.20
            else:
                vel = 0.86 if (st % 4 == 2) else (0.68 if st % 2 == 0 else 0.42)
                pan = -0.16 if (st % 4 < 2) else 0.16
            step_list.append(bar_idx * 16 + st)
            meta.append((is_open, vel, pan))

    humanized = humanize_grid(
        step_list,
        samples_per_bar=SAMPLES_PER_BAR,
        steps_per_bar=16,
        swing=0.52,
        jitter_ms=1.8,
        seed=seed + 29,
    )
    choke_events: list[tuple[int, np.ndarray, float, float]] = []
    for (pos, vel_mult), (is_open, base_vel, pan) in zip(humanized, meta):
        v = float(base_vel * vel_mult)
        smp = hat_o_rr.hit(velocity=v) if is_open else hat_c_rr.hit(velocity=v)
        choke_events.append((pos, smp, v, pan))

    return render_choke_group(choke_events, total_samples=total_n, choke_fade_ms=4.5)


def drums_intro_hats_loop(bars: int = 4, seed: int = 8110) -> np.ndarray:
    """Atmospheric filtered rolling DnB hats + feather-light ghost ticks for Deep Current intro."""
    hats = _render_choked_dnb_hats(
        bars=bars,
        open_steps_even=(2, 14),
        open_steps_odd=(6, 14),
        density="intro",
        seed=seed,
    )
    ghost_rr = VelocityRoundRobinVoice(
        synth_dnb_snare(tone_hz=210.0, ghost=True, seed=seed + 3),
        layers=4,
        pitch_cents=10.0,
        lpf_min_hz=2600.0,
        lpf_max_hz=11500.0,
        seed=seed + 4,
    )
    ghost_events = [
        StepEvent(7, ghost_rr, velocity=0.34, prob=0.78, pan=-0.15, condition="1:2"),
        StepEvent(9, ghost_rr, velocity=0.38, prob=0.82, pan=0.14),
        StepEvent(15, ghost_rr, velocity=0.42, prob=0.85, pan=-0.12, condition="2:2"),
    ]
    ghosts = render_step_sequence(
        ghost_events,
        samples_per_bar=SAMPLES_PER_BAR,
        bars=bars,
        swing=0.52,
        jitter_ms=2.0,
        seed=seed + 40,
    )
    glued = transient_shaper(hats + ghosts * np.float32(0.75), attack_boost=0.25, sustain_cut=0.20)
    return glued


def drums_dnb_twostep_loop(
    bars: int = 8,
    neuro: bool = False,
    seed: int = 8120,
) -> np.ndarray:
    """Authentic 174 BPM DnB two-step & chopped breakbeat w/ round-robin ghosts & bus glue."""
    kick = synth_dnb_kick(drive=2.15 if neuro else 1.85, seed=seed)
    snare = synth_dnb_snare(tone_hz=204.0 if neuro else 198.0, ghost=False, seed=seed + 1)
    ghost_rr = VelocityRoundRobinVoice(
        synth_dnb_snare(tone_hz=216.0, ghost=True, seed=seed + 2),
        layers=6,
        pitch_cents=10.0,
        lpf_min_hz=2400.0,
        lpf_max_hz=14500.0,
        transient_snap=0.28,
        seed=seed + 3,
    )

    # 1) Core 2-bar two-step kick + 200 Hz snare pattern with Elektron conditions
    core_events: list[StepEvent] = [
        # Bar 1 of 2: iconic DnB two-step kick on beat 1 (step 0) & beat 3.5 (step 10)
        StepEvent(0, kick, velocity=1.00),
        StepEvent(4, snare, velocity=0.96),
        StepEvent(10, kick, velocity=0.94),
        StepEvent(12, snare, velocity=0.98),
        # Bar 2 of 2: syncopated variation + 4th-bar turnaround kick pickup
        StepEvent(16 + 0, kick, velocity=1.00),
        StepEvent(16 + 4, snare, velocity=0.96),
        StepEvent(16 + 10, kick, velocity=0.92, condition="not_fill"),
        StepEvent(16 + 11, kick, velocity=0.88, condition="fill"),
        StepEvent(16 + 12, snare, velocity=1.00),
        StepEvent(16 + 14, kick, velocity=0.78, condition="4:4"),
    ]
    if neuro:
        core_events.append(StepEvent(16 + 2, kick, velocity=0.72, prob=0.65, condition="2:2"))

    # 2) Syncopated 2-bar ghost-snare riff evolved automatically into 4th-bar fills via PatternMutator!
    ghost_base: list[StepEvent] = [
        StepEvent(7, ghost_rr, velocity=0.46, pan=-0.16),
        StepEvent(9, ghost_rr, velocity=0.52, pan=0.14),
        StepEvent(15, ghost_rr, velocity=0.50, prob=0.88, pan=-0.12),
        StepEvent(16 + 7, ghost_rr, velocity=0.48, pan=-0.14),
        StepEvent(16 + 9, ghost_rr, velocity=0.56, pan=0.16),
        StepEvent(16 + 14, ghost_rr, velocity=0.58, pan=-0.10, condition="fill"),
        StepEvent(16 + 15, ghost_rr, velocity=0.62, ratchet=2, pan=0.12, condition="4:4"),
    ]

    mutator = PatternMutator(steps_per_bar=16, seed=seed + 50)
    fill_bars = [b for b in range(bars) if (b + 1) % 4 == 0]
    evolved_ghosts = mutator.evolve_pattern(
        ghost_base,
        total_bars=bars,
        fill_every=4,
        mutations=("syncopate_shift", "invert_tail") if neuro else ("invert_tail",),
    )

    core_buf = render_step_sequence(
        core_events,
        samples_per_bar=SAMPLES_PER_BAR,
        bars=bars,
        swing=0.51,
        jitter_ms=1.1,
        fill_bars=fill_bars,
        seed=seed + 60,
    )
    ghost_buf = render_step_sequence(
        evolved_ghosts,
        samples_per_bar=SAMPLES_PER_BAR,
        bars=bars,
        swing=0.52,
        jitter_ms=1.8,
        seed=seed + 70,
    )
    hat_buf = _render_choked_dnb_hats(
        bars=bars,
        open_steps_even=(2, 10) if neuro else (2, 14),
        open_steps_odd=(6, 14),
        density="full",
        seed=seed + 80,
    )

    kit = core_buf + ghost_buf * np.float32(0.84) + hat_buf * np.float32(0.68)
    # Apply Batch 2 Drum Bus Dynamics: Transient Shaper + New York Parallel Compression Glue!
    shaped = transient_shaper(kit, attack_boost=0.38 if neuro else 0.34, sustain_cut=0.26)
    glued = parallel_drum_glue(shaped, threshold_db=-18.0, ratio=4.5, wet=0.34 if neuro else 0.30)
    return glued


def drums_tension_roll_8bars(seed: int = 8160) -> np.ndarray:
    """Bars 25-32: Rising StepEvent snare/hat ratchets (25-30) -> 2-bar DnB fakeout cutout (31-32)."""
    snare = synth_dnb_snare(tone_hz=206.0, ghost=False, seed=seed)
    hat_rr = VelocityRoundRobinVoice(
        synth_dnb_hat(duration=0.045, is_open=False, seed=seed + 1),
        layers=4,
        pitch_cents=10.0,
        lpf_min_hz=4500.0,
        lpf_max_hz=16500.0,
        seed=seed + 2,
    )
    events: list[StepEvent] = []
    # Bars 25-30 (local 0..5): accelerating quarter -> 8th -> 16th -> ratcheted 32nd snare build
    for b_idx in range(6):
        off = b_idx * 16
        prog = b_idx / 5.0
        if b_idx < 2:
            sn_steps, ratch = (4, 12), 1
        elif b_idx < 4:
            sn_steps, ratch = (0, 4, 8, 12), 1 if b_idx == 2 else 2
        elif b_idx == 4:
            sn_steps, ratch = (0, 2, 4, 6, 8, 10, 12, 14), 2
        else:
            sn_steps, ratch = (0, 2, 4, 6, 8, 10, 12, 14), 3

        vel = 0.56 + 0.42 * prog
        for idx, st in enumerate(sn_steps):
            pan = -0.18 if idx % 2 == 0 else 0.18
            events.append(StepEvent(off + st, snare, velocity=vel, ratchet=ratch, pan=pan))
        for h_st in range(0, 16, 2):
            events.append(StepEvent(off + h_st, hat_rr, velocity=0.48 + 0.30 * prog, pan=0.14))

    # Bars 31-32 (local 6..7): CLASSIC 2-BAR DNB FAKEOUT CUTOUT!
    # Complete drum silence across Bar 31 and beats 1-3 of Bar 32, then a crisp single snare
    # pickup on step 14-15 of Bar 32 right before Drop 1 slams at Bar 33!
    events.append(StepEvent(7 * 16 + 14, snare, velocity=0.72, pan=-0.10))
    events.append(StepEvent(7 * 16 + 15, snare, velocity=0.92, ratchet=2, pan=0.10))

    raw = render_step_sequence(
        events,
        samples_per_bar=SAMPLES_PER_BAR,
        bars=8,
        swing=0.51,
        jitter_ms=1.2,
        seed=seed + 30,
    )
    # Sweep HPF slightly across Bars 25-30 for crisp rising tension
    n_build = 6 * SAMPLES_PER_BAR
    raw[:n_build] = highpass_filter(raw[:n_build], cutoff_hz=180.0, order=2)
    return transient_shaper(raw, attack_boost=0.35, sustain_cut=0.25)


# ---------------------------------------------------------------------------
# 3. Layer 2: `perc_breaks` (Interlocking Euclidean Polyrhythms)
# ---------------------------------------------------------------------------


def perc_breaks_loop(
    bars: int = 8,
    mode: str = "drop1",
    seed: int = 8410,
) -> np.ndarray:
    """Interlocking Euclidean polyrhythmic percussion (E(5,16), E(7,16), E(3,8)) via humanize_grid."""
    rim_rr = VelocityRoundRobinVoice(
        _synth_dnb_rim_perc(pitch_hz=1340.0, duration=0.052, kind="rim", seed=seed),
        layers=5,
        pitch_cents=10.0,
        lpf_min_hz=3200.0,
        lpf_max_hz=15000.0,
        seed=seed + 1,
    )
    shaker_rr = VelocityRoundRobinVoice(
        _synth_dnb_rim_perc(duration=0.055, kind="shaker", seed=seed + 2),
        layers=5,
        pitch_cents=9.0,
        lpf_min_hz=5000.0,
        lpf_max_hz=16000.0,
        seed=seed + 3,
    )
    bongo_rr = VelocityRoundRobinVoice(
        _synth_dnb_rim_perc(pitch_hz=235.0, duration=0.095, kind="bongo", seed=seed + 4),
        layers=4,
        pitch_cents=10.0,
        lpf_min_hz=1400.0,
        lpf_max_hz=6800.0,
        seed=seed + 5,
    )

    total_n = SAMPLES_PER_BAR * bars
    buf = make_stereo_buffer(total_n)

    # Interlocking Euclidean pulse grids
    e5_16 = euclidean_pattern(5, 16, rotation=0)
    e7_16 = euclidean_pattern(7, 16, rotation=1)
    e3_8 = euclidean_pattern(3, 8, rotation=0)

    def _schedule_layer(
        bar_steps: list[int],
        voice: VelocityRoundRobinVoice,
        gain: float,
        pan_l: float,
        pan_r: float,
        layer_seed: int,
    ) -> None:
        if not bar_steps:
            return
        hum = humanize_grid(
            bar_steps,
            samples_per_bar=SAMPLES_PER_BAR,
            steps_per_bar=16,
            swing=0.53,
            jitter_ms=2.2,
            seed=layer_seed,
        )
        for idx, (pos, vel_mult) in enumerate(hum):
            pan = pan_l if (idx % 2 == 0) else pan_r
            smp = voice.hit(velocity=float(gain * vel_mult))
            mix_into(buf, smp, pos, gain=float(gain * vel_mult), pan=pan)

    rim_steps: list[int] = []
    shaker_steps: list[int] = []
    bongo_steps: list[int] = []

    for b_idx in range(bars):
        off = b_idx * 16
        if mode == "breakdown":
            # Half-time spacious Euclidean percussion in Submerged Breakdown
            if b_idx % 2 == 0:
                rim_steps.extend(off + (st * 2) for st in e3_8)
            else:
                bongo_steps.extend(off + (st * 2) for st in e3_8)
            shaker_steps.extend(off + st for st in e5_16)
        elif mode == "drop2":
            # Extra dense Drop 2 interlocking polyrhythms: E(5,16) + E(7,16) + E(3,8)
            rim_steps.extend(off + st for st in e5_16)
            shaker_steps.extend(off + st for st in e7_16)
            bongo_steps.extend(off + (st * 2 + (b_idx % 2)) % 16 for st in e3_8)
        else:
            # Drop 1 & intro rolling polyrhythm: E(5,16) rim + E(7,16) shaker
            rim_steps.extend(off + st for st in e5_16)
            shaker_steps.extend(off + st for st in e7_16)

    _schedule_layer(rim_steps, rim_rr, 0.56 if mode != "breakdown" else 0.48, -0.34, 0.30, seed + 20)
    _schedule_layer(shaker_steps, shaker_rr, 0.62 if mode != "breakdown" else 0.42, 0.38, -0.36, seed + 30)
    _schedule_layer(bongo_steps, bongo_rr, 0.58 if mode == "drop2" else 0.46, -0.24, 0.28, seed + 40)

    return highpass_filter(buf, cutoff_hz=170.0, order=2)


# ---------------------------------------------------------------------------
# 4. Layer 3: `sub_bass` (Clean Mono < 105 Hz Rolling Sub + Fakeout Swell)
# ---------------------------------------------------------------------------


def sub_bass_loop(bars: int = 8, style: str = "rolling") -> np.ndarray:
    """Clean, deep mono sine/triangle sub-bass (< 105 Hz) locked to Dm9->Bbmaj7->Gm9->Am7."""
    buf = make_stereo_buffer(SAMPLES_PER_BAR * bars)
    cache: dict[tuple[str, str | None, float], np.ndarray] = {}

    for bar_idx in range(bars):
        chord_idx = (bar_idx // 2) % len(BASS_ROOTS)
        next_chord_idx = ((bar_idx + 1) // 2) % len(BASS_ROOTS)
        root = BASS_ROOTS[chord_idx]
        next_root = BASS_ROOTS[next_chord_idx]
        bar_off = bar_idx * SAMPLES_PER_BAR
        is_second_bar = (bar_idx % 2 == 1)

        if style == "outro":
            notes = ((0, 9.5, None, 0.96), (10, 5.5, None, 0.88))
        elif is_second_bar:
            # Rolling DnB turnaround glide into the next chord's sub fundamental
            notes = ((0, 9.5, None, 1.00), (10, 5.6, next_root, 0.94))
        else:
            notes = ((0, 9.5, None, 1.00), (10, 5.8, None, 0.92))

        for st, st_len, slide_name, gain in notes:
            key = (root, slide_name, st_len)
            if key not in cache:
                slide_hz = freq_of(slide_name) if slide_name is not None else None
                cache[key] = synth_sub_bass(
                    freq_of(root),
                    duration=step_duration_s(st_len),
                    slide_to_freq=slide_hz,
                    attack_s=0.006,
                    punch_start_hz=None,
                )
            mix_into(buf, cache[key], bar_off + step_to_sample(st), gain=gain, pan=0.0)

    mono = 0.5 * (buf[:, 0] + buf[:, 1])
    clean = lowpass_filter(mono, cutoff_hz=105.0, order=4, sample_rate=SAMPLE_RATE)
    peak = float(np.max(np.abs(clean)))
    if peak > 1e-5:
        clean = (clean * np.float32(0.84 / peak)).astype(np.float32)
    return np.column_stack((clean, clean)).astype(np.float32)


def sub_bass_fakeout_swell_2bars() -> np.ndarray:
    """2-bar deep submerged D2 sub swell for the Bars 31-32 fakeout cutout before Drop 1."""
    n = 2 * SAMPLES_PER_BAR
    # Subtle downward dive on the final half-beat before Drop 1 hits!
    f_curve = np.full(n, freq_of("D2"), dtype=np.float64)
    dive_start = int(n * 0.72)
    dive_u = np.linspace(0.0, 1.0, n - dive_start, dtype=np.float64)
    f_curve[dive_start:] = freq_of("D2") * np.power(freq_of("A1") / freq_of("D2"), dive_u)
    phase = 2.0 * np.pi * np.cumsum(f_curve) / float(SAMPLE_RATE)
    wave = np.sin(phase)
    # Smooth swell peaking at 92% then clean anti-click release before Bar 33 impact
    env = np.power(np.linspace(0.08, 1.0, n, dtype=np.float64), 1.4)
    fade_end = max(16, int(0.045 * SAMPLE_RATE))
    env[-fade_end:] *= np.linspace(1.0, 0.0, fade_end)
    mono = lowpass_filter((wave * env).astype(np.float32), cutoff_hz=105.0, order=4)
    mono = (mono * np.float32(0.82)).astype(np.float32)
    return np.column_stack((mono, mono)).astype(np.float32)


# ---------------------------------------------------------------------------
# 5. Layer 4: `neuro_bass` (Moving-Notch / Bandpass-Swept Reese 110-1400 Hz)
# ---------------------------------------------------------------------------


def _moving_notch_bandpass_sweep(
    audio: np.ndarray,
    rate_hz: float = 0.72,
    low_hz: float = 240.0,
    high_hz: float = 1180.0,
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    """Chunked moving-notch + resonant bandpass formant sweep giving liquid-neuro talk."""
    arr = np.asarray(audio, dtype=np.float32)
    n = arr.shape[0]
    if n < 64:
        return arr.copy()

    # Vectorized 50% overlap-add Hann-windowed resonant formant & moving-notch filter
    frame = 1024
    hop = frame // 2
    win = (0.5 * (1.0 - np.cos(2.0 * np.pi * np.arange(frame) / float(frame)))).astype(np.float32)
    out = np.zeros_like(arr, dtype=np.float32)

    pos = 0
    while pos < n:
        end = min(n, pos + frame)
        seg = arr[pos:end]
        seg_len = seg.shape[0]
        w = win[:seg_len]
        if seg.ndim == 2:
            w_seg = seg * w[:, np.newaxis]
        else:
            w_seg = seg * w

        t_mid = (pos + 0.5 * seg_len) / float(sample_rate)
        lfo_a = 0.5 * (1.0 + math.sin(2.0 * math.pi * rate_hz * t_mid))
        lfo_b = 0.5 * (1.0 + math.cos(2.0 * math.pi * (rate_hz * 1.35) * t_mid + 0.6))
        notch_hz = low_hz * ((high_hz / low_hz) ** lfo_a)
        peak_hz = (low_hz * 1.15) * (((high_hz * 0.92) / (low_hz * 1.15)) ** lfo_b)

        # Notch = signal - narrow bandpass; add complementary moving resonant peak
        notch_band = biquad_bandpass(w_seg, center_hz=notch_hz, q_factor=3.0, sample_rate=sample_rate)
        peak_band = biquad_bandpass(w_seg, center_hz=peak_hz, q_factor=2.1, sample_rate=sample_rate)
        shaped = (w_seg - notch_band * np.float32(0.72) + peak_band * np.float32(0.46)).astype(np.float32)
        out[pos:end] += shaped
        pos += hop

    return out


def _synth_neuro_reese_note(
    freq_hz: float,
    duration_s: float,
    *,
    slide_to_hz: float | None = None,
    aggressive: bool = False,
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    """Detuned unison Reese/neuro mid-bass voice (110-1400 Hz) with smooth pitch bend."""
    n = max(16, int(round(duration_s * sample_rate)))
    t = np.arange(n, dtype=np.float64) / float(sample_rate)

    if slide_to_hz is not None and abs(slide_to_hz - freq_hz) > 0.2:
        g_start = duration_s * 0.22
        g_span = max(0.03, duration_s * 0.58)
        prog = np.clip((t - g_start) / g_span, 0.0, 1.0)
        f_curve = freq_hz * np.power(slide_to_hz / freq_hz, prog)
    else:
        f_curve = np.full(n, float(freq_hz), dtype=np.float64)

    # 4 detuned stereo saws + harmonic grit layer
    detunes = (0.9915, 0.9968, 1.0032, 1.0085) if aggressive else (0.9935, 0.9978, 1.0022, 1.0065)
    pans = (-0.62, -0.22, 0.22, 0.62)
    stereo = make_stereo_buffer(n)

    for ratio, pan in zip(detunes, pans):
        phase = np.cumsum((f_curve * ratio) / float(sample_rate))
        frac = phase % 1.0
        saw = 2.0 * frac - 1.0
        # Subtle pulse-width bite for neuro mid-range presence
        pwm = np.where(frac < 0.34, 1.0, -1.0)
        voice = (0.72 * saw + 0.28 * pwm).astype(np.float32)
        mix_into(stereo, voice, 0, gain=0.30, pan=pan)

    env = adsr_envelope(
        n,
        attack_s=min(0.022, duration_s * 0.14),
        decay_s=min(0.14, duration_s * 0.30),
        sustain=0.74,
        release_s=min(0.045, duration_s * 0.22),
        sample_rate=sample_rate,
    )
    driven = soft_clip(stereo * env[:, np.newaxis], drive=2.9 if aggressive else 2.2)
    return driven


def neuro_bass_loop(
    bars: int = 8,
    mutated: bool = False,
    start_bar_global: int = 33,
    seed: int = 8510,
) -> np.ndarray:
    """Moving-notch / bandpass-swept neuro mid-bass (110-1400 Hz) w/ PatternMutator switchups."""
    total_n = SAMPLES_PER_BAR * bars
    buf = make_stereo_buffer(total_n)

    if not mutated:
        # Drop 1: Smooth rolling liquid-tech Reese phrases locked to Dm9->Bbmaj7->Gm9->Am7
        for bar_idx in range(bars):
            chord_idx = (bar_idx // 2) % len(BASS_ROOTS)
            next_idx = ((bar_idx + 1) // 2) % len(BASS_ROOTS)
            root_hz = freq_of(BASS_ROOTS[chord_idx]) * 2.0  # D3/Bb2/G2/A2 mid-Reese core
            next_hz = freq_of(BASS_ROOTS[next_idx]) * 2.0
            bar_off = bar_idx * SAMPLES_PER_BAR
            if bar_idx % 2 == 0:
                n1 = _synth_neuro_reese_note(root_hz, step_duration_s(9.5), aggressive=False)
                n2 = _synth_neuro_reese_note(
                    root_hz, step_duration_s(5.8), slide_to_hz=root_hz * 1.189, aggressive=False
                )
                mix_into(buf, n1, bar_off, gain=0.92)
                mix_into(buf, n2, bar_off + step_to_sample(10), gain=0.88)
            else:
                n1 = _synth_neuro_reese_note(root_hz, step_duration_s(7.5), aggressive=False)
                n2 = _synth_neuro_reese_note(
                    root_hz * 1.498, step_duration_s(7.8), slide_to_hz=next_hz, aggressive=False
                )
                mix_into(buf, n1, bar_off, gain=0.90)
                mix_into(buf, n2, bar_off + step_to_sample(8), gain=0.94)
    else:
        # Drop 2: PatternMutator-evolved Neuro Switchup with octave scatter & syncopated bends!
        mutator = PatternMutator(steps_per_bar=16, harmony=HARMONY_TRACK, seed=seed)
        # 2-bar base MIDI riff in D2-A3 range (MIDI 50..57)
        base_riff: list[StepEvent] = [
            StepEvent(0, note_to_midi("D3"), velocity=1.00, duration_steps=5.5),
            StepEvent(6, note_to_midi("F3"), velocity=0.90, duration_steps=3.5),
            StepEvent(10, note_to_midi("A3"), velocity=0.96, duration_steps=5.2),
            StepEvent(16 + 0, note_to_midi("D3"), velocity=0.98, duration_steps=5.5),
            StepEvent(16 + 7, note_to_midi("C3"), velocity=0.92, duration_steps=2.8, condition="not_fill"),
            StepEvent(16 + 10, note_to_midi("E3"), velocity=0.98, duration_steps=5.2),
            StepEvent(16 + 14, note_to_midi("A3"), velocity=1.02, duration_steps=2.0, condition="fill"),
        ]
        evolved = mutator.evolve_pattern(
            base_riff,
            total_bars=bars,
            fill_every=4,
            mutations=("syncopate_shift", "octave_scatter", "invert_tail"),
            start_bar_global=start_bar_global,
        )
        cache: dict[tuple[int, int, float], np.ndarray] = {}
        for idx, ev in enumerate(evolved):
            b_idx, st_in_bar = divmod(ev.step, 16)
            global_bar = start_bar_global + b_idx
            chord_root = note_to_midi(BASS_ROOTS[(b_idx // 2) % len(BASS_ROOTS)]) + 12
            # Transpose base riff relative to D3 (50) onto the active chord root, then lock to harmony
            shifted_midi = int(ev.note_or_fn) - 50 + chord_root
            clamped_midi = int(np.clip(shifted_midi, 43, 64))
            snapped = HARMONY_TRACK.snap_to_harmony(clamped_midi, bar=global_bar, mode="chord_or_scale")
            # Pitch bend upward into fifth on fill/offbeat accents
            target_midi = (
                HARMONY_TRACK.harmonize_interval(snapped, bar=global_bar, semitones=5)
                if (st_in_bar >= 10 and idx % 2 == 1)
                else snapped
            )
            key = (snapped, target_midi, ev.duration_steps)
            if key not in cache:
                slide_hz = midi_to_freq(target_midi) if target_midi != snapped else None
                cache[key] = _synth_neuro_reese_note(
                    midi_to_freq(snapped),
                    step_duration_s(ev.duration_steps),
                    slide_to_hz=slide_hz,
                    aggressive=True,
                )
            pos = b_idx * SAMPLES_PER_BAR + step_to_sample(st_in_bar)
            mix_into(buf, cache[key], pos, gain=ev.velocity)

    # Apply moving-notch / bandpass sweep and carve strictly into 110-1400 Hz band
    swept = _moving_notch_bandpass_sweep(
        buf,
        rate_hz=1.08 if mutated else 0.68,
        low_hz=230.0,
        high_hz=1240.0 if mutated else 1020.0,
    )
    carved = highpass_filter(swept, cutoff_hz=115.0, order=3, sample_rate=SAMPLE_RATE)
    carved = lowpass_filter(carved, cutoff_hz=1380.0, order=3, sample_rate=SAMPLE_RATE)
    peak = float(np.max(np.abs(carved)))
    if peak > 1e-5:
        carved = (carved * np.float32(0.80 / peak)).astype(np.float32)
    return carved


# ---------------------------------------------------------------------------
# 6. Layer 5: `atmo_pads` (Lush Wide DnB Strings + Underwater Air Texture)
# ---------------------------------------------------------------------------


def atmo_pads_loop(bars: int = 8, lush: bool = False, seed: int = 8610) -> np.ndarray:
    """Lush wide atmospheric DnB pads (synth_analog_strings + warm air texture)."""
    total_n = SAMPLES_PER_BAR * bars
    buf = make_stereo_buffer(total_n)
    cache: dict[str, np.ndarray] = {}
    chord_dur_s = (2.04 * SAMPLES_PER_BAR) / float(SAMPLE_RATE)

    for chord_step in range(0, bars, 2):
        chord_idx = (chord_step // 2) % len(CHORD_VOICINGS)
        name, notes = CHORD_VOICINGS[chord_idx]
        if name not in cache:
            freqs = [freq_of(n) for n in notes]
            cache[name] = synth_analog_strings(
                freqs,
                duration=chord_dur_s,
                cutoff_hz=2350.0 if lush else 1850.0,
            )
        mix_into(buf, cache[name], chord_step * SAMPLES_PER_BAR, gain=0.86)

    # Warm underwater air shimmer bed (gently LFO-breathed filtered stereo noise)
    rng = np.random.default_rng(seed)
    air_raw = rng.standard_normal((total_n, 2)).astype(np.float32)
    air_bp = bandpass_filter(air_raw, 420.0, 2600.0, order=2, sample_rate=SAMPLE_RATE)
    t = np.arange(total_n, dtype=np.float64) / float(SAMPLE_RATE)
    lfo = (0.55 + 0.45 * np.sin(2.0 * np.pi * 0.14 * t)).astype(np.float32)[:, np.newaxis]
    combined = buf + air_bp * lfo * np.float32(0.055 if lush else 0.038)

    cleaned = highpass_filter(combined, cutoff_hz=190.0, order=2, sample_rate=SAMPLE_RATE)
    return stereo_reverb_swell(cleaned, wet_curve=0.38 if lush else 0.24, feedback=0.82, damp=0.45)


# ---------------------------------------------------------------------------
# 7. Layer 6: `dub_stabs` (Sparse Choked Bandpass Minor Chord Dub Stabs)
# ---------------------------------------------------------------------------


def _synth_dub_stab(chord_notes: tuple[str, ...], duration_s: float = 0.26) -> np.ndarray:
    """Hypnotic UK dub-techno / liquid-DnB bandpass-filtered minor chord stab."""
    n = max(16, int(round(duration_s * SAMPLE_RATE)))
    t = np.arange(n, dtype=np.float64) / float(SAMPLE_RATE)
    stereo = make_stereo_buffer(n)

    # Voice upper chord tones (+1 octave) for crisp mid-band dub resonance
    for idx, n_name in enumerate(chord_notes):
        f_hz = freq_of(n_name) * 2.0
        for det, pan_off in ((0.996, -0.28), (1.004, 0.28)):
            frac = (f_hz * det * t) % 1.0
            saw = 2.0 * frac - 1.0
            tri = 4.0 * np.abs(frac - 0.5) - 1.0
            voice = (0.62 * saw + 0.38 * tri).astype(np.float32)
            pan = float(np.clip(pan_off + (-0.12 if idx % 2 == 0 else 0.12), -0.7, 0.7))
            mix_into(stereo, voice, 0, gain=0.22 / max(1.0, math.sqrt(len(chord_notes))), pan=pan)

    # Fast snappy dub filter sweep (2600 Hz -> 580 Hz) + hypnotic resonant bandpass
    swept = lowpass_sweep(stereo, start_hz=2650.0, end_hz=580.0, order=3, sample_rate=SAMPLE_RATE)
    bp = bandpass_filter(swept, low_hz=480.0, high_hz=2100.0, order=2, sample_rate=SAMPLE_RATE)
    env = np.exp(-t / 0.082) * np.minimum(1.0, t / 0.0025)
    fade = min(n, int(0.015 * SAMPLE_RATE))
    if fade > 0:
        env[-fade:] *= np.linspace(1.0, 0.0, fade)
    shaped = soft_clip(bp * env.astype(np.float32)[:, np.newaxis], drive=1.45)
    return (shaped * np.float32(0.88)).astype(np.float32)


def dub_stabs_loop(bars: int = 8, start_bar_global: int = 1) -> np.ndarray:
    """Sparse hypnotic bandpass-filtered minor chord dub stabs rendered via render_choke_group."""
    total_n = SAMPLES_PER_BAR * bars
    cache: dict[str, np.ndarray] = {}
    choke_events: list[tuple[int, np.ndarray, float, float]] = []

    # Deliberately sparse dub placement (2-3 hits per 2 bars) so dotted-delay echoes breathe!
    for bar_idx in range(bars):
        global_bar = start_bar_global + bar_idx
        chord_idx = ((global_bar - 1) // 2) % len(CHORD_VOICINGS)
        c_name, c_notes = CHORD_VOICINGS[chord_idx]
        if c_name not in cache:
            cache[c_name] = _synth_dub_stab(c_notes, duration_s=0.32)

        bar_off = bar_idx * SAMPLES_PER_BAR
        if bar_idx % 2 == 0:
            hits = ((2, 0.92, -0.24), (11, 0.74, 0.28))
        else:
            hits = ((6, 0.84, 0.22),)
        for st, gain, pan in hits:
            choke_events.append((bar_off + step_to_sample(st), cache[c_name], gain, pan))

    return render_choke_group(choke_events, total_samples=total_n, choke_fade_ms=5.0)


def dub_stabs_fakeout_2bars() -> np.ndarray:
    """Isolated hypnotic dub stabs ringing across the Bars 31-32 2-bar DnB fakeout cutout."""
    dm9_stab = _synth_dub_stab(CHORD_VOICINGS[0][1], duration_s=0.34)
    am7_stab = _synth_dub_stab(CHORD_VOICINGS[3][1], duration_s=0.34)
    events = (
        (step_to_sample(0), dm9_stab, 1.00, -0.22),
        (step_to_sample(6), dm9_stab, 0.80, 0.26),
        (SAMPLES_PER_BAR + step_to_sample(2), am7_stab, 0.92, -0.24),
        (SAMPLES_PER_BAR + step_to_sample(9), am7_stab, 0.78, 0.28),
    )
    return render_choke_group(events, total_samples=2 * SAMPLES_PER_BAR, choke_fade_ms=5.0)


# ---------------------------------------------------------------------------
# 8. Layer 7: `liquid_arp` (Delicate HarmonyTrack-Locked Glassy Rolling Arp)
# ---------------------------------------------------------------------------


def liquid_arp_loop(
    bars: int = 8,
    start_bar_global: int = 49,
    airy: bool = False,
    seed: int = 8710,
) -> np.ndarray:
    """Delicate HarmonyTrack-locked glassy rolling arpeggio evolved with PatternMutator."""
    note_cache: dict[tuple[int, bool], np.ndarray] = {}

    def _glassy_voice(midi_note: int, dur_s: float, _vel: float) -> np.ndarray:
        key = (int(midi_note), airy)
        if key not in note_cache:
            f_hz = midi_to_freq(int(midi_note))
            bell = synth_soft_bell_pluck(f_hz, duration=max(0.24, dur_s * 2.1))
            pluck = synth_pluck_counter(f_hz, duration=max(0.18, dur_s * 1.5), fm_ratio=2.0, fm_index=1.8)
            n = max(bell.shape[0], pluck.shape[0])
            mix_mono = np.zeros(n, dtype=np.float32)
            mix_mono[: bell.shape[0]] += bell * np.float32(0.76 if airy else 0.64)
            mix_mono[: pluck.shape[0]] += pluck * np.float32(0.24 if airy else 0.36)
            note_cache[key] = mix_mono
        return note_cache[key]

    # Delicate 2-bar liquid-DnB motif around D5-A5 (lots of breathing 8th/dotted-8th space)
    base_arp: list[StepEvent] = [
        StepEvent(0, note_to_midi("D5"), velocity=0.88, pan=-0.30, duration_steps=2.0),
        StepEvent(3, note_to_midi("F5"), velocity=0.72, pan=-0.10, duration_steps=1.5),
        StepEvent(6, note_to_midi("A5"), velocity=0.84, pan=0.22, duration_steps=2.0),
        StepEvent(10, note_to_midi("E5"), velocity=0.76, pan=0.34, duration_steps=2.0),
        StepEvent(14, note_to_midi("C5"), velocity=0.68, prob=0.90, pan=-0.18, duration_steps=1.5),
        StepEvent(16 + 0, note_to_midi("A5"), velocity=0.86, pan=0.28, duration_steps=2.0),
        StepEvent(16 + 4, note_to_midi("F5"), velocity=0.74, pan=-0.24, duration_steps=1.5),
        StepEvent(16 + 8, note_to_midi("E5"), velocity=0.80, pan=0.12, duration_steps=2.0),
        StepEvent(16 + 12, note_to_midi("D5"), velocity=0.72, pan=-0.28, duration_steps=1.8, condition="not_fill"),
        StepEvent(16 + 12, note_to_midi("A5"), velocity=0.88, pan=0.26, duration_steps=1.5, condition="fill"),
        StepEvent(16 + 14, note_to_midi("C6"), velocity=0.82, pan=-0.22, duration_steps=1.5, condition="fill"),
    ]

    mutator = PatternMutator(steps_per_bar=16, harmony=HARMONY_TRACK, seed=seed)
    evolved = mutator.evolve_pattern(
        base_arp,
        total_bars=bars,
        fill_every=4,
        mutations=("invert_tail", "octave_scatter") if airy else ("invert_tail",),
        start_bar_global=start_bar_global,
    )

    # Strictly snap every single evolved MIDI note to the active bar's chord tones!
    locked: list[StepEvent] = []
    for ev in evolved:
        b_idx = ev.step // 16
        global_bar = start_bar_global + b_idx
        snapped = HARMONY_TRACK.snap_to_harmony(
            int(np.clip(int(ev.note_or_fn), 62, 86)),
            bar=global_bar,
            mode="chord",
        )
        locked.append(
            StepEvent(
                step=ev.step,
                note_or_fn=snapped,
                velocity=ev.velocity,
                prob=ev.prob,
                ratchet=ev.ratchet,
                pan=ev.pan,
                duration_steps=ev.duration_steps,
            )
        )

    rendered = render_step_sequence(
        locked,
        samples_per_bar=SAMPLES_PER_BAR,
        bars=bars,
        swing=0.51,
        jitter_ms=1.2,
        voice_fn=_glassy_voice,
        seed=seed + 25,
    )
    chorused = effect_stereo_chorus(rendered, rate=0.48, depth_ms=3.0, mix=0.32, sample_rate=SAMPLE_RATE)
    return bandpass_filter(chorused, low_hz=320.0, high_hz=6800.0, order=2, sample_rate=SAMPLE_RATE)


__all__ = [
    "atmo_pads_loop",
    "drums_dnb_twostep_loop",
    "drums_intro_hats_loop",
    "drums_tension_roll_8bars",
    "dub_stabs_fakeout_2bars",
    "dub_stabs_loop",
    "liquid_arp_loop",
    "neuro_bass_loop",
    "perc_breaks_loop",
    "sub_bass_fakeout_swell_2bars",
    "sub_bass_loop",
    "synth_dnb_hat",
    "synth_dnb_kick",
    "synth_dnb_snare",
]
