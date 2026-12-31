# SPDX-License-Identifier: CC-BY-SA-4.0
# Copyright 2026 Dustin Massop
"""Hornstrandir Drift v2 DSP voices & lush Future Bass pattern generators.

All generators are 100% deterministic via explicit np.random.default_rng(seed) seeds
and pure NumPy (SciPy optional). Dry buffers are rendered cleanly before time-based FX.
"""
# pylint: disable=too-many-lines

from __future__ import annotations

import numpy as np

from synth import (
    GranularMicroDelay,
    adsr_envelope,
    bandpass_filter,
    effect_stereo_chorus,
    exp_decay,
    highpass_filter,
    lowpass_filter,
    make_mono_buffer,
    make_stereo_buffer,
    mix_into,
    parallel_drum_glue,
    ping_pong_delay,
    soft_clip,
    stereo_reverb_swell,
    synth_fm_bass,
    synth_opl_fm_bell,
    synth_supersaw_pad,
    synth_vocal_pad_choir,
    to_stereo,
    transient_shaper,
)
from tracks.hornstrandir_drift.config import (
    BASS_ROOTS_4BAR,
    CHORD_PROGRESSION_4BAR,
    SAMPLE_RATE,
    SAMPLES_PER_BAR,
    SAMPLES_PER_BEAT,
    bar_to_sample,
    freq_of,
    step_to_sample,
)

# ---------------------------------------------------------------------------
# Studio Future Bass Drum, Foley & Organic Percussion One-Shots
# ---------------------------------------------------------------------------


def synth_fb_kick(  # pylint: disable=too-many-arguments,too-many-positional-arguments,too-many-locals
    duration: float = 0.34,
    start_freq: float = 152.0,
    end_freq: float = 44.0,
    sweep_ms: float = 36.0,
    drive: float = 1.65,
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    """Punchy, warm Future Bass kick with tight transient and controlled sub weight."""
    n = max(1, int(round(duration * sample_rate)))
    t = np.arange(n, dtype=np.float32) / float(sample_rate)
    tau = max(0.008, sweep_ms * 0.001)
    freq = end_freq + (start_freq - end_freq) * np.exp(-t / tau)
    phase = 2.0 * np.pi * np.cumsum(freq) / float(sample_rate)
    body = np.sin(phase) * exp_decay(n, 0.120, sample_rate)
    click = np.sin(2.0 * np.pi * 1850.0 * t) * exp_decay(n, 0.0040, sample_rate) * 0.28
    raw = body + click
    fade_in = min(n, int(0.0012 * sample_rate))
    if fade_in > 1:
        raw[:fade_in] *= np.linspace(0.0, 1.0, fade_in, dtype=np.float32)
    out = soft_clip(raw, drive=drive)
    out = lowpass_filter(out, 4600.0, order=2, sample_rate=sample_rate)
    return out.astype(np.float32)


def synth_fb_snare_clap(  # pylint: disable=too-many-locals
    duration: float = 0.28,
    seed: int = 14101,
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    """Layered Future Bass half-time snare/clap with warm body and crisp wide snap."""
    rng = np.random.default_rng(seed)
    n = max(1, int(round(duration * sample_rate)))
    t = np.arange(n, dtype=np.float32) / float(sample_rate)

    f_body = 160.0 + 82.0 * np.exp(-t / 0.016)
    body = np.sin(2.0 * np.pi * np.cumsum(f_body) / float(sample_rate))
    body *= exp_decay(n, 0.058, sample_rate) * 0.68

    clap_l = make_mono_buffer(n)
    clap_r = make_mono_buffer(n)
    for idx, tap_ms in enumerate((0.0, 8.5, 17.5, 25.0)):
        start = int(round(tap_ms * 0.001 * sample_rate))
        rem = n - start
        if rem <= 8:
            continue
        noise_l = rng.standard_normal(rem).astype(np.float32)
        noise_r = rng.standard_normal(rem).astype(np.float32)
        env = exp_decay(rem, 0.013 if idx < 3 else 0.082, sample_rate)
        gain = 0.36 if idx < 3 else 0.72
        clap_l[start:] += noise_l * env * gain
        clap_r[start:] += noise_r * env * gain

    stereo = np.column_stack((clap_l, clap_r)).astype(np.float32)
    stereo = bandpass_filter(stereo, 1050.0, 10800.0, order=2, sample_rate=sample_rate)
    out = stereo * np.float32(0.82) + to_stereo(body, pan=0.0)
    out = soft_clip(out, drive=1.42)
    return out.astype(np.float32)


def synth_fb_rim(
    duration: float = 0.085,
    seed: int = 14109,
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    """Crisp organic finger-snap / coastal rim click."""
    rng = np.random.default_rng(seed)
    n = max(1, int(round(duration * sample_rate)))
    t = np.arange(n, dtype=np.float32) / float(sample_rate)
    tone = (
        0.58 * np.sin(2.0 * np.pi * 720.0 * t)
        + 0.42 * np.sin(2.0 * np.pi * 1780.0 * t)
    ) * exp_decay(n, 0.013, sample_rate)
    click = rng.standard_normal(n).astype(np.float32) * exp_decay(n, 0.009, sample_rate) * 0.40
    click = bandpass_filter(click, 1600.0, 5800.0, order=2, sample_rate=sample_rate)
    return soft_clip(tone + click, drive=1.2).astype(np.float32)


def synth_fb_hat(
    duration: float = 0.055,
    open_hat: bool = False,
    seed: int = 14117,
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    """Silky metallic high-passed hat tick."""
    rng = np.random.default_rng(seed)
    dur = 0.18 if open_hat else duration
    n = max(1, int(round(dur * sample_rate)))
    noise = rng.standard_normal(n).astype(np.float32)
    filtered = highpass_filter(noise, 7200.0, order=3, sample_rate=sample_rate)
    env = exp_decay(n, 0.068 if open_hat else 0.017, sample_rate)
    fade = min(n, int(0.0012 * sample_rate))
    if fade > 1:
        env[:fade] *= np.linspace(0.0, 1.0, fade, dtype=np.float32)
    return (filtered * env * np.float32(0.56)).astype(np.float32)


def synth_fb_tom_foley(
    pitch_hz: float = 165.0,
    duration: float = 0.18,
    seed: int = 14123,
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    """Bouncy pitched tom/pebble foley accent for phrase turnarounds."""
    rng = np.random.default_rng(seed)
    n = max(1, int(round(duration * sample_rate)))
    t = np.arange(n, dtype=np.float32) / float(sample_rate)
    freq = pitch_hz * (1.0 + 0.65 * np.exp(-t / 0.022))
    phase = 2.0 * np.pi * np.cumsum(freq) / float(sample_rate)
    body = np.sin(phase) * exp_decay(n, 0.060, sample_rate)
    wood = rng.standard_normal(n).astype(np.float32) * exp_decay(n, 0.008, sample_rate)
    wood = bandpass_filter(wood, 1200.0, 4400.0, order=2, sample_rate=sample_rate) * 0.28
    return soft_clip(body + wood, drive=1.28).astype(np.float32)


def synth_snow_foley_click(
    style: str = "crunch",
    seed: int = 14131,
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    """Subtle organic snow-crunch, pebble clack, or crisp snap foley accent."""
    rng = np.random.default_rng(seed)
    dur = 0.095 if style == "crunch" else 0.055
    n = max(1, int(round(dur * sample_rate)))
    raw = rng.standard_normal(n).astype(np.float32)
    if style == "crunch":
        # Multi-grain snow-step micro-bursts
        env = np.zeros(n, dtype=np.float32)
        for off_ms in (0.0, 14.0, 29.0, 46.0):
            s = int(round(off_ms * 0.001 * sample_rate))
            rem = n - s
            if rem > 8:
                env[s:] += exp_decay(rem, 0.011, sample_rate) * float(rng.uniform(0.5, 1.0))
        sig = bandpass_filter(raw * env, 2200.0, 7800.0, order=2, sample_rate=sample_rate)
        return (sig * np.float32(0.42)).astype(np.float32)
    # Pebble / organic wood-snap
    t = np.arange(n, dtype=np.float32) / float(sample_rate)
    ping = np.sin(2.0 * np.pi * 2450.0 * t) * exp_decay(n, 0.006, sample_rate) * 0.55
    dust = bandpass_filter(raw * exp_decay(n, 0.010, sample_rate), 1800.0, 6200.0, order=2)
    return (ping + dust * 0.35).astype(np.float32)


def synth_fb_fm_pluck(
    freq: float,
    duration: float = 0.52,
    velocity: float = 0.85,
    seed: int = 14141,
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    """Bright, wide detuned Future Bass FM pluck / glassy mallet hybrid (replaces kalimba)."""
    bell = synth_opl_fm_bell(
        freq,
        duration=duration,
        mod_ratio=2.0,
        mod_index=2.5,
        mod_decay_s=0.050,
        brightness_hz=6800.0,
        attack_s=0.004,
        decay_s=0.16,
        sustain=0.22,
        release_s=0.09,
        velocity=velocity,
        seed=seed,
        sample_rate=sample_rate,
    )
    # Slightly detuned stereo companion voice (+7 / -7 cents) for lush Future Bass width
    det_up = synth_opl_fm_bell(
        freq * (2.0 ** (7.0 / 1200.0)),
        duration=duration,
        mod_ratio=1.0,
        mod_index=1.9,
        mod_decay_s=0.045,
        brightness_hz=5800.0,
        attack_s=0.005,
        decay_s=0.14,
        sustain=0.18,
        release_s=0.08,
        velocity=velocity * 0.65,
        seed=seed + 7,
        sample_rate=sample_rate,
    )
    det_dn = synth_opl_fm_bell(
        freq * (2.0 ** (-7.0 / 1200.0)),
        duration=duration,
        mod_ratio=1.0,
        mod_index=1.9,
        mod_decay_s=0.045,
        brightness_hz=5800.0,
        attack_s=0.005,
        decay_s=0.14,
        sustain=0.18,
        release_s=0.08,
        velocity=velocity * 0.65,
        seed=seed + 13,
        sample_rate=sample_rate,
    )
    left = bell * 0.68 + det_up * 0.55
    right = bell * 0.68 + det_dn * 0.55
    out = np.column_stack((left, right)).astype(np.float32)
    return soft_clip(out, drive=1.12).astype(np.float32)


# ---------------------------------------------------------------------------
# Continuous Layer Renderers (Dry First, Sample-Accurate Integer Timing)
# ---------------------------------------------------------------------------


def render_drums_layer(  # pylint: disable=too-many-locals,too-many-branches,too-many-statements
    total_samples: int,
    seed: int = 14201,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Render punchy 120-bar drums with dedicated plate/hall reverb, splash delay & foley."""
    kick_bus = make_stereo_buffer(total_samples)
    snare_perc_bus = make_stereo_buffer(total_samples)
    snare_splash_src = make_stereo_buffer(total_samples)
    kick_trig = make_mono_buffer(total_samples)
    snare_trig = make_mono_buffer(total_samples)

    kick_soft = synth_fb_kick(duration=0.31, start_freq=138.0, end_freq=45.0, drive=1.40)
    kick_drop = synth_fb_kick(duration=0.36, start_freq=156.0, end_freq=44.0, drive=1.72)
    snare_clap = synth_fb_snare_clap(seed=seed + 11)
    rim = synth_fb_rim(seed=seed + 19)
    hat_closed = synth_fb_hat(open_hat=False, seed=seed + 29)
    hat_open = synth_fb_hat(open_hat=True, seed=seed + 37)
    tom_hi = synth_fb_tom_foley(pitch_hz=233.08, seed=seed + 41)
    tom_mid = synth_fb_tom_foley(pitch_hz=196.00, seed=seed + 43)
    tom_lo = synth_fb_tom_foley(pitch_hz=155.56, seed=seed + 47)
    foley_crunch = synth_snow_foley_click("crunch", seed=seed + 53)
    foley_pebble = synth_snow_foley_click("pebble", seed=seed + 59)

    def _hit_kick(pos: int, voice: np.ndarray, gain: float) -> None:
        mix_into(kick_bus, voice, pos, gain=gain, pan=0.0)
        mix_into(kick_trig, voice, pos, gain=gain)

    def _hit_snare(pos: int, voice: np.ndarray, gain: float, splash: bool = True) -> None:
        mix_into(snare_perc_bus, voice, pos, gain=gain, pan=0.0)
        if splash:
            mix_into(snare_splash_src, voice, pos, gain=gain * 0.45, pan=0.0)
        mono = voice.mean(axis=1) if voice.ndim == 2 else voice
        mix_into(snare_trig, mono, pos, gain=gain)

    # Verse A (bars 16..31): half-time pocket + organic foley snow-crunch/pebble clicks
    for b in range(16, 32):
        b0 = bar_to_sample(b)
        rel = b - 16
        _hit_kick(b0 + step_to_sample(0), kick_soft, 0.84)
        if rel % 2 == 1:
            _hit_kick(b0 + step_to_sample(10), kick_soft, 0.68)
        if rel % 4 != 3:
            mix_into(snare_perc_bus, rim, b0 + step_to_sample(8), gain=0.60, pan=0.08)
            mix_into(snare_perc_bus, foley_crunch, b0 + step_to_sample(4), gain=0.38, pan=-0.26)
        else:
            mix_into(snare_perc_bus, rim, b0 + step_to_sample(8), gain=0.58, pan=0.08)
            mix_into(snare_perc_bus, rim, b0 + step_to_sample(11), gain=0.40, pan=-0.16)
            mix_into(snare_perc_bus, foley_pebble, b0 + step_to_sample(14), gain=0.42, pan=0.28)
        if b >= 24:
            for st in (2, 6, 10, 14):
                mix_into(snare_perc_bus, hat_closed, b0 + step_to_sample(st), gain=0.19, pan=-0.14)

    # Pre-Drop (bars 32..37 active, bars 38..39 silent for breathing room)
    for b in range(32, 38):
        b0 = bar_to_sample(b)
        _hit_kick(b0 + step_to_sample(0), kick_soft, 0.78)
        mix_into(snare_perc_bus, rim, b0 + step_to_sample(8), gain=0.52, pan=0.06)
        mix_into(snare_perc_bus, foley_pebble, b0 + step_to_sample(12), gain=0.36, pan=-0.24)
        if b >= 36:
            _hit_kick(b0 + step_to_sample(8), kick_soft, 0.64)

    # Drop A (bars 40..55): spacious half-time Future Bass pocket with deep snare splash
    for b in range(40, 56):
        b0 = bar_to_sample(b)
        rel = b - 40
        _hit_kick(b0 + step_to_sample(0), kick_drop, 1.00)
        if rel % 2 == 0:
            _hit_kick(b0 + step_to_sample(6), kick_drop, 0.80)
        else:
            _hit_kick(b0 + step_to_sample(10), kick_drop, 0.84)
        _hit_snare(b0 + step_to_sample(8), snare_clap, 0.92, splash=True)
        for st in (2, 10, 14):
            mix_into(snare_perc_bus, hat_closed, b0 + step_to_sample(st), gain=0.24, pan=0.16)
        if rel % 4 == 2:
            mix_into(snare_perc_bus, hat_open, b0 + step_to_sample(14), gain=0.28, pan=-0.22)
        if rel % 4 == 3:
            mix_into(snare_perc_bus, foley_crunch, b0 + step_to_sample(12), gain=0.40, pan=-0.28)
            mix_into(snare_perc_bus, foley_pebble, b0 + step_to_sample(14), gain=0.36, pan=0.26)

    # Build (bars 72..79): subtle filtered off-beat hat ticks + organic foley clicks
    build_hats = make_stereo_buffer(8 * SAMPLES_PER_BAR)
    for idx in range(8):
        b0 = idx * SAMPLES_PER_BAR
        vel = 0.16 + 0.18 * (idx / 7.0)
        for st in (2, 6, 10, 14):
            if idx == 7 and st >= 12:
                continue
            mix_into(build_hats, hat_closed, b0 + step_to_sample(st), gain=vel, pan=0.15)
        if idx % 2 == 1 and idx < 7:
            mix_into(build_hats, foley_pebble, b0 + step_to_sample(12), gain=0.30, pan=-0.24)
    build_hats = lowpass_filter(build_hats, 5600.0, order=2, sample_rate=SAMPLE_RATE)
    mix_into(snare_perc_bus, build_hats, bar_to_sample(72), gain=1.0)

    # Drop B (bars 80..103): energetic half-time drop + 4th-bar tom/foley turnarounds
    silence_beat4_bars = {87, 95}
    for b in range(80, 104):
        b0 = bar_to_sample(b)
        rel = b - 80
        _hit_kick(b0 + step_to_sample(0), kick_drop, 1.04)
        if rel % 2 == 0:
            _hit_kick(b0 + step_to_sample(6), kick_drop, 0.84)
        else:
            _hit_kick(b0 + step_to_sample(10), kick_drop, 0.88)
        _hit_snare(b0 + step_to_sample(8), snare_clap, 0.96, splash=True)

        hat_steps = (2, 6, 10) if b in silence_beat4_bars else (2, 6, 10, 14)
        for st in hat_steps:
            mix_into(snare_perc_bus, hat_closed, b0 + step_to_sample(st), gain=0.26, pan=0.18)
        if rel % 4 == 1:
            mix_into(snare_perc_bus, hat_open, b0 + step_to_sample(14), gain=0.28, pan=-0.22)
        if rel % 4 == 3 and b not in silence_beat4_bars:
            mix_into(snare_perc_bus, foley_crunch, b0 + step_to_sample(10), gain=0.36, pan=-0.30)
            mix_into(snare_perc_bus, tom_hi, b0 + step_to_sample(11), gain=0.50, pan=-0.28)
            mix_into(snare_perc_bus, tom_mid, b0 + step_to_sample(13), gain=0.54, pan=0.10)
            mix_into(snare_perc_bus, tom_lo, b0 + step_to_sample(15), gain=0.58, pan=0.30)

    # Dedicated stereo plate/hall reverb bus on snare & perc (18 ms pre-delay, ~1.6s tail)
    pre_delay = int(0.018 * SAMPLE_RATE)
    perc_delayed = make_stereo_buffer(total_samples)
    if total_samples > pre_delay:
        perc_delayed[pre_delay:] = snare_perc_bus[:-pre_delay]
    perc_wet = stereo_reverb_swell(
        perc_delayed, wet_curve=1.0, feedback=0.84, damp=0.38, sample_rate=SAMPLE_RATE
    )
    perc_wet = highpass_filter(perc_wet, 240.0, order=2, sample_rate=SAMPLE_RATE)

    # Dynamic snare splash ping-pong delay (3/16 dotted eighth)
    splash_delay_samp = int(round(0.75 * SAMPLES_PER_BEAT))
    snare_splash = ping_pong_delay(
        snare_splash_src,
        delay_samples=splash_delay_samp,
        feedback=0.32,
        mix=1.0,
        damp_hz=3200.0,
        num_taps=4,
        sample_rate=SAMPLE_RATE,
    )
    snare_splash = highpass_filter(snare_splash, 320.0, order=2, sample_rate=SAMPLE_RATE)

    # Combine dry kick + spacious snare/perc + reverb + splash, silence breakdown/outro cleanly
    buf = kick_bus + snare_perc_bus + perc_wet * np.float32(0.28) + snare_splash * np.float32(0.22)
    # Keep Intro (0..16), Breakdown (57..71), and Outro (105..120) clean of stray reverb tails
    buf[: bar_to_sample(16)] = 0.0
    # Smooth 0.6s fade-out into Breakdown (bar 56..57) and Outro (bar 104..105)
    fade_n = int(0.6 * SAMPLE_RATE)
    for cut_bar in (56, 104):
        c0 = bar_to_sample(cut_bar)
        end_c = min(total_samples, c0 + fade_n)
        ramp = np.linspace(1.0, 0.0, end_c - c0, dtype=np.float32)[:, None]
        buf[c0:end_c] *= ramp
    buf[bar_to_sample(56) + fade_n : bar_to_sample(72)] = 0.0
    buf[bar_to_sample(104) + fade_n :] = 0.0

    # Warm transient shaping & parallel drum glue
    buf = transient_shaper(buf, attack_boost=0.28, sustain_cut=0.10, sample_rate=SAMPLE_RATE)
    buf = parallel_drum_glue(buf, threshold_db=-17.0, ratio=4.2, wet=0.30, sample_rate=SAMPLE_RATE)
    return buf.astype(np.float32), kick_trig.astype(np.float32), snare_trig.astype(np.float32)


def render_sub_bass_layer(total_samples: int, seed: int = 14251) -> np.ndarray:
    """Render warm, gliding, boosted < 100 Hz FM sub-bass with physical weight."""
    mono = make_mono_buffer(total_samples)
    bar_sec = SAMPLES_PER_BAR / float(SAMPLE_RATE)

    def _gliding_sub(
        freq: float, dur: float, slide_from: float | None, idx: int, vel: float = 1.0
    ) -> np.ndarray:
        return synth_fm_bass(
            freq,
            duration=dur,
            mod_ratio=1.0,
            mod_index=1.35,
            mod_decay_s=0.055,
            slide_from_freq=slide_from,
            glide_ms=42.0,
            cutoff_hz=260.0,
            sub_mix=0.78,
            velocity=vel,
            seed=seed + idx,
            sample_rate=SAMPLE_RATE,
        )

    # 1) Intro (bars 0..15): soft warm sub-bass pulses right from bar 1
    for b in range(0, 16, 2):
        root = freq_of(BASS_ROOTS_4BAR[b % 4])
        prev = freq_of(BASS_ROOTS_4BAR[(b - 2) % 4]) if b > 0 else None
        note = _gliding_sub(root, bar_sec * 1.65, prev, b, vel=0.58)
        mix_into(mono, note, bar_to_sample(b), gain=0.62)

    # 2) Verse A (bars 16..31): warm gliding sub-bass locked to chord cycle
    for b in range(16, 32):
        root = freq_of(BASS_ROOTS_4BAR[b % 4])
        prev = freq_of(BASS_ROOTS_4BAR[(b - 1) % 4]) if b > 16 else None
        note = _gliding_sub(root, bar_sec * 0.88, prev, 100 + b, vel=0.84)
        mix_into(mono, note, bar_to_sample(b), gain=0.82)

    # 3) Pre-Drop (bars 32..37): warm anchor dropping out on bars 38..39
    for b in range(32, 38):
        root = freq_of(BASS_ROOTS_4BAR[b % 4])
        prev = freq_of(BASS_ROOTS_4BAR[(b - 1) % 4])
        note = _gliding_sub(root, bar_sec * 0.78, prev, 200 + b, vel=0.72)
        mix_into(mono, note, bar_to_sample(b), gain=0.74)

    # 4) Drop A (bars 40..55): heavy, warm gliding sub following kick syncopation
    for b in range(40, 56):
        b0 = bar_to_sample(b)
        root = freq_of(BASS_ROOTS_4BAR[b % 4])
        prev = freq_of(BASS_ROOTS_4BAR[(b - 1) % 4]) if b > 40 else None
        rel = b - 40
        if rel % 2 == 0:
            n1 = _gliding_sub(root, (6.0 * SAMPLES_PER_BEAT / 4.0) / SAMPLE_RATE, prev, 300 + b)
            n2 = _gliding_sub(root, (9.5 * SAMPLES_PER_BEAT / 4.0) / SAMPLE_RATE, None, 350 + b)
            mix_into(mono, n1, b0, gain=1.0)
            mix_into(mono, n2, b0 + step_to_sample(6), gain=0.95)
        else:
            n1 = _gliding_sub(root, (9.8 * SAMPLES_PER_BEAT / 4.0) / SAMPLE_RATE, prev, 300 + b)
            n2 = _gliding_sub(root, (5.8 * SAMPLES_PER_BEAT / 4.0) / SAMPLE_RATE, None, 350 + b)
            mix_into(mono, n1, b0, gain=1.0)
            mix_into(mono, n2, b0 + step_to_sample(10), gain=0.94)

    # 5) Drop B (bars 80..103): full driving sub with 1-beat silence on beat 4 of bars 87 & 95
    silence_beat4_bars = {87, 95}
    for b in range(80, 104):
        b0 = bar_to_sample(b)
        root = freq_of(BASS_ROOTS_4BAR[b % 4])
        prev = freq_of(BASS_ROOTS_4BAR[(b - 1) % 4]) if b > 80 else None
        rel = b - 80
        if b in silence_beat4_bars:
            n1 = _gliding_sub(root, (2.88 * SAMPLES_PER_BEAT) / SAMPLE_RATE, prev, 400 + b)
            mix_into(mono, n1, b0, gain=1.04)
        elif rel % 2 == 0:
            n1 = _gliding_sub(root, (6.0 * SAMPLES_PER_BEAT / 4.0) / SAMPLE_RATE, prev, 400 + b)
            n2 = _gliding_sub(root, (9.5 * SAMPLES_PER_BEAT / 4.0) / SAMPLE_RATE, None, 450 + b)
            mix_into(mono, n1, b0, gain=1.04)
            mix_into(mono, n2, b0 + step_to_sample(6), gain=0.98)
        else:
            n1 = _gliding_sub(root, (9.8 * SAMPLES_PER_BEAT / 4.0) / SAMPLE_RATE, prev, 400 + b)
            n2 = _gliding_sub(root, (5.8 * SAMPLES_PER_BEAT / 4.0) / SAMPLE_RATE, None, 450 + b)
            mix_into(mono, n1, b0, gain=1.04)
            mix_into(mono, n2, b0 + step_to_sample(10), gain=0.96)

    # Clean warm low-pass saturation strictly mono under 100 Hz
    mono = soft_clip(mono * np.float32(1.18), drive=1.45)
    mono = lowpass_filter(mono, 100.0, order=4, sample_rate=SAMPLE_RATE)
    return to_stereo(mono, pan=0.0).astype(np.float32)


def render_supersaws_layer(total_samples: int, seed: int = 14301) -> np.ndarray:
    """Render continuous dry supersaw chords & lush Future Bass swells across 120 bars."""
    buf = make_stereo_buffer(total_samples)
    bar_sec = SAMPLES_PER_BAR / float(SAMPLE_RATE)

    def _chord_freqs(b: int) -> list[float]:
        _, notes = CHORD_PROGRESSION_4BAR[b % 4]
        return [freq_of(n) for n in notes]

    # 1) Intro (bars 0..15): rich evolving filtered pad swells right from bar 1
    for b in range(0, 16, 2):
        freqs = _chord_freqs(b)
        pad = synth_supersaw_pad(
            freqs,
            duration=bar_sec * 1.94,
            detune_cents=17.0,
            stereo_spread=0.82,
            start_cutoff_hz=420.0,
            peak_cutoff_hz=1750.0 + 110.0 * b,
            end_cutoff_hz=640.0,
            filter_attack_s=0.95,
            attack_s=0.35,
            release_s=0.60,
            sub_mix=0.0,
            seed=seed + b,
        )
        mix_into(buf, pad, bar_to_sample(b), gain=0.50)

    # 2) Verse A (bars 16..31): warm harmonic bed leaving space for FM plucks
    for b in range(16, 32, 2):
        freqs = _chord_freqs(b)
        pad = synth_supersaw_pad(
            freqs,
            duration=bar_sec * 1.85,
            detune_cents=15.0,
            stereo_spread=0.74,
            start_cutoff_hz=460.0,
            peak_cutoff_hz=1750.0,
            end_cutoff_hz=640.0,
            filter_attack_s=0.78,
            attack_s=0.28,
            release_s=0.45,
            sub_mix=0.0,
            seed=seed + 100 + b,
        )
        mix_into(buf, pad, bar_to_sample(b), gain=0.38)

    # 3) Pre-Drop (bars 32..38): rising supersaw swells opening toward Drop A
    for b in range(32, 39):
        prog = (b - 32) / 6.0
        freqs = _chord_freqs(b)
        pad = synth_supersaw_pad(
            freqs,
            duration=bar_sec * 0.96,
            detune_cents=19.0,
            stereo_spread=0.86,
            start_cutoff_hz=600.0 + 950.0 * prog,
            peak_cutoff_hz=2400.0 + 3800.0 * prog,
            end_cutoff_hz=1300.0 + 1800.0 * prog,
            filter_attack_s=0.34,
            attack_s=0.12,
            release_s=0.22,
            sub_mix=0.0,
            seed=seed + 200 + b,
        )
        mix_into(buf, pad, bar_to_sample(b), gain=0.48 + 0.20 * prog)

    # 4) Drop A (bars 40..55): lush Future Bass supersaw chord swells
    for b in range(40, 56):
        freqs = _chord_freqs(b)
        pad = synth_supersaw_pad(
            freqs,
            duration=bar_sec * 0.96,
            detune_cents=22.0,
            stereo_spread=0.90,
            start_cutoff_hz=880.0,
            peak_cutoff_hz=6000.0,
            end_cutoff_hz=2200.0,
            filter_attack_s=0.22,
            attack_s=0.055,
            release_s=0.24,
            sub_mix=0.0,
            seed=seed + 300 + b,
        )
        mix_into(buf, pad, bar_to_sample(b), gain=0.86)

    # 5) Breakdown (bars 56..71): warm intimate muffled chords
    for b in range(56, 72, 2):
        freqs = _chord_freqs(b)
        pad = synth_supersaw_pad(
            freqs,
            duration=bar_sec * 1.92,
            detune_cents=14.0,
            stereo_spread=0.68,
            start_cutoff_hz=340.0,
            peak_cutoff_hz=1150.0,
            end_cutoff_hz=450.0,
            filter_attack_s=0.92,
            attack_s=0.38,
            release_s=0.58,
            sub_mix=0.0,
            seed=seed + 400 + b,
        )
        mix_into(buf, pad, bar_to_sample(b), gain=0.42)

    # 6) Build (bars 72..78): harmonic lift opening back into Drop B
    for b in range(72, 79):
        prog = (b - 72) / 6.0
        freqs = _chord_freqs(b)
        pad = synth_supersaw_pad(
            freqs,
            duration=bar_sec * 0.95,
            detune_cents=20.0,
            stereo_spread=0.88,
            start_cutoff_hz=640.0 + 1150.0 * prog,
            peak_cutoff_hz=2800.0 + 4400.0 * prog,
            end_cutoff_hz=1500.0 + 1900.0 * prog,
            filter_attack_s=0.30,
            attack_s=0.11,
            release_s=0.20,
            sub_mix=0.0,
            seed=seed + 500 + b,
        )
        mix_into(buf, pad, bar_to_sample(b), gain=0.50 + 0.24 * prog)

    # 7) Drop B (bars 80..103): brighter, wider supersaws with 1-beat silence on bars 87 & 95
    silence_beat4_bars = {87, 95}
    for b in range(80, 104):
        freqs = _chord_freqs(b)
        dur = (
            (2.82 * SAMPLES_PER_BEAT / SAMPLE_RATE)
            if b in silence_beat4_bars
            else (bar_sec * 0.97)
        )
        pad = synth_supersaw_pad(
            freqs,
            duration=dur,
            detune_cents=24.0,
            stereo_spread=0.95,
            start_cutoff_hz=1100.0,
            peak_cutoff_hz=7600.0,
            end_cutoff_hz=2700.0,
            filter_attack_s=0.19,
            attack_s=0.042,
            release_s=0.18 if b in silence_beat4_bars else 0.24,
            sub_mix=0.0,
            seed=seed + 600 + b,
        )
        mix_into(buf, pad, bar_to_sample(b), gain=0.92)

    # 8) Outro (bars 104..119): airy fading horizon pads
    for b in range(104, 120, 2):
        prog = (b - 104) / 14.0
        freqs = _chord_freqs(b)
        pad = synth_supersaw_pad(
            freqs,
            duration=bar_sec * 1.92,
            detune_cents=15.0,
            stereo_spread=0.78,
            start_cutoff_hz=max(290.0, 980.0 * (1.0 - 0.58 * prog)),
            peak_cutoff_hz=max(560.0, 2500.0 * (1.0 - 0.62 * prog)),
            end_cutoff_hz=380.0,
            filter_attack_s=0.85,
            attack_s=0.36,
            release_s=0.65,
            sub_mix=0.0,
            seed=seed + 700 + b,
        )
        mix_into(buf, pad, bar_to_sample(b), gain=0.48 * (1.0 - 0.35 * prog))

    buf = highpass_filter(buf, 130.0, order=3, sample_rate=SAMPLE_RATE)
    return buf.astype(np.float32)


def render_plucks_layer(  # pylint: disable=too-many-locals,too-many-branches
    total_samples: int, seed: int = 14401
) -> np.ndarray:
    """Render spacious, warm-tamed FM plucks with true rest windows in Breakdown & late Outro."""
    buf = make_stereo_buffer(total_samples)

    # Delicate chime arpeggio locked to Abmaj9 -> Bb6 -> Cm9 -> Ebmaj7
    arp_notes_4bar: tuple[tuple[str, ...], ...] = (
        ("Eb5", "G5", "Bb5", "C6", "Eb6", "Bb5", "G5", "C6"),
        ("F5", "Bb5", "D6", "F6", "D6", "Bb5", "G5", "D6"),
        ("G5", "Bb5", "D6", "Eb6", "G6", "Eb6", "D6", "Bb5"),
        ("Eb5", "G5", "Bb5", "D6", "Eb6", "Bb5", "G5", "Eb5"),
    )

    # 1) Intro (bars 0..15): light, spaced chime phrases with 4th-bar breathing rests
    for b in range(0, 16):
        if b % 4 == 3:
            continue  # Open negative space every 4th bar
        b0 = bar_to_sample(b)
        seq = arp_notes_4bar[b % 4]
        ramp = 0.55 + 0.35 * (b / 15.0)
        for idx in (0, 2, 4, 6):
            st = idx * 2
            pan = -0.30 if idx % 4 == 0 else 0.30
            bell = synth_opl_fm_bell(
                freq_of(seq[idx]),
                duration=0.44,
                mod_ratio=2.0,
                mod_index=2.0,
                mod_decay_s=0.042,
                brightness_hz=6200.0,
                attack_s=0.004,
                velocity=0.60 * ramp,
                seed=seed + b * 16 + idx,
            )
            mix_into(buf, bell, b0 + step_to_sample(st), gain=0.36, pan=pan)

    # 2) Verse A (bars 16..31): spaced wide detuned Future Bass FM plucks with phrase rests
    verse_plucks: tuple[tuple[tuple[int, str, float], ...], ...] = (
        ((0, "Eb4", -0.22), (4, "G4", 0.20), (10, "Bb4", -0.16)),
        ((0, "F4", -0.20), (6, "Bb4", 0.22), (12, "D5", -0.18)),
        ((0, "G4", -0.24), (4, "Bb4", 0.18), (10, "Eb5", 0.24)),
        ((0, "Bb4", -0.18), (8, "G4", 0.20)),
    )
    for b in range(16, 32):
        b0 = bar_to_sample(b)
        for idx, (st, note_name, pan) in enumerate(verse_plucks[b % 4]):
            plk = synth_fb_fm_pluck(
                freq_of(note_name), duration=0.48, velocity=0.76, seed=seed + 200 + b * 8 + idx
            )
            mix_into(buf, plk, b0 + step_to_sample(st), gain=0.52, pan=pan)

    # 3) Pre-Drop (bars 32..38) & Build (bars 72..78): breathing 8th-note lift (zero 16th wall)
    for span_start in (32, 72):
        for off in range(7):
            b = span_start + off
            b0 = bar_to_sample(b)
            seq = arp_notes_4bar[b % 4]
            vel = 0.48 + 0.40 * (off / 6.0)
            steps = (0, 2, 4, 6, 8, 10, 12, 14) if off % 2 == 0 else (8, 10, 12, 14)
            for idx, st in enumerate(steps):
                note_name = seq[idx % len(seq)]
                bell = synth_opl_fm_bell(
                    freq_of(note_name),
                    duration=0.28,
                    mod_ratio=2.0,
                    mod_index=2.1,
                    mod_decay_s=0.036,
                    brightness_hz=6600.0,
                    attack_s=0.004,
                    velocity=vel,
                    seed=seed + 400 + b * 16 + idx,
                )
                mix_into(buf, bell, b0 + step_to_sample(st), gain=0.30, pan=-0.28 + 0.08 * idx)

    # 4) Breakdown (bars 56..71): COMPLETE PLUCK REST — zero transient plucks for ear relief

    # 5) Drop A & Drop B: spacious call-and-response plucks on even bars only (wide rests)
    for drop_start, drop_end, gain_s in ((40, 56, 0.30), (80, 104, 0.36)):
        for b in range(drop_start, drop_end):
            if b % 2 == 1 or b in (87, 95):
                continue  # Leave odd bars & 1-beat gaps completely open
            b0 = bar_to_sample(b)
            seq = arp_notes_4bar[b % 4]
            for k, st in enumerate((8, 10, 12, 14)):
                bell = synth_opl_fm_bell(
                    freq_of(seq[k % len(seq)]),
                    duration=0.30,
                    mod_ratio=2.0,
                    mod_index=2.2,
                    mod_decay_s=0.040,
                    brightness_hz=6800.0,
                    attack_s=0.004,
                    velocity=0.72,
                    seed=seed + 800 + b * 8 + k,
                )
                mix_into(buf, bell, b0 + step_to_sample(st), gain=gain_s, pan=-0.30 + 0.20 * k)

    # 6) Outro (bars 104..109): gentle fading plucks for first 6 bars, full rest (110..119)
    for b in range(104, 110):
        b0 = bar_to_sample(b)
        seq = arp_notes_4bar[b % 4]
        fade = 1.0 - 0.72 * ((b - 104) / 6.0)
        for idx in (0, 4):
            bell = synth_opl_fm_bell(
                freq_of(seq[idx]),
                duration=0.56,
                mod_ratio=2.0,
                mod_index=1.9,
                mod_decay_s=0.045,
                brightness_hz=6000.0,
                attack_s=0.005,
                velocity=0.58 * fade,
                seed=seed + 1000 + b * 8 + idx,
            )
            mix_into(buf, bell, b0 + step_to_sample(idx * 2), gain=0.34, pan=-0.24 + 0.12 * idx)

    # Wide stereo ping-pong delay + chorus + warm high-frequency taming (6.8 kHz LPF)
    pp_samp = int(round(0.75 * SAMPLES_PER_BEAT))
    buf = ping_pong_delay(
        buf, delay_samples=pp_samp, feedback=0.32, mix=0.26, damp_hz=3200.0, num_taps=5
    )
    buf = effect_stereo_chorus(buf, rate=0.42, depth_ms=2.8, mix=0.24, sample_rate=SAMPLE_RATE)
    buf = lowpass_filter(buf, 6800.0, order=2, sample_rate=SAMPLE_RATE)
    buf = highpass_filter(buf, 180.0, order=2, sample_rate=SAMPLE_RATE)

    # Cleanly gate delay tails entering Breakdown (56..72) and late Outro (110..120)
    tail_fade = int(0.55 * SAMPLE_RATE)
    for rest_start, rest_end in ((56, 72), (110, 120)):
        s0 = bar_to_sample(rest_start)
        s1 = bar_to_sample(rest_end)
        f_end = min(s1, s0 + tail_fade)
        if f_end > s0:
            buf[s0:f_end] *= np.linspace(1.0, 0.0, f_end - s0, dtype=np.float32)[:, None]
        if s1 > f_end:
            buf[f_end:s1] = 0.0
    return buf.astype(np.float32)


def _synth_dreamy_high_counter(
    freq: float,
    duration: float,
    velocity: float = 0.72,
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    """Sustained, dreamy high-register pad/chime counter-melody."""
    n = max(1, int(round(duration * sample_rate)))
    t = np.arange(n, dtype=np.float32) / float(sample_rate)
    vib = 1.0 + 0.004 * np.sin(2.0 * np.pi * 4.8 * t) * np.minimum(1.0, t / 0.25)
    phase = 2.0 * np.pi * np.cumsum(freq * vib) / float(sample_rate)
    sig = 0.68 * np.sin(phase) + 0.24 * np.sin(2.0 * phase) + 0.08 * np.sin(3.0 * phase)
    env = adsr_envelope(
        n, attack_s=0.09, decay_s=0.22, sustain=0.72, release_s=0.24, sample_rate=sample_rate
    )
    return lowpass_filter(sig * env * np.float32(velocity), 5400.0, order=2).astype(np.float32)


def synth_warm_fb_lead(  # pylint: disable=too-many-arguments,too-many-positional-arguments,too-many-locals
    freq: float,
    duration: float,
    velocity: float = 0.85,
    *,
    cutoff_hz: float = 4900.0,
    detune_cents: float = 9.0,
    upper_breath_mix: float = 0.22,
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    """Warm, full layered Future Bass synth lead (dual detuned saw + triangle + flute breath).

    Carries the melody in a warm mid-high fundamental register (0.5 * freq) with a soft
    upper-octave flute/breath layer, 18 ms attack, gentle vibrato, and smooth LPF roll-off.
    """
    n = max(1, int(round(duration * sample_rate)))
    t = np.arange(n, dtype=np.float32) / float(sample_rate)
    vib = 1.0 + 0.0035 * np.sin(2.0 * np.pi * 4.8 * t) * np.minimum(1.0, t / 0.18)

    # Warm mid-high fundamental (one octave below raw squeaky register)
    f_fund = float(freq) * 0.5
    det_up = 2.0 ** (detune_cents / 1200.0)
    det_dn = 2.0 ** (-detune_cents / 1200.0)

    def _band_limited_saw(f_hz: float) -> np.ndarray:
        ph = 2.0 * np.pi * np.cumsum(f_hz * vib) / float(sample_rate)
        out = np.zeros(n, dtype=np.float32)
        for h in range(1, 9):
            if f_hz * h < sample_rate * 0.42:
                out += (np.sin(h * ph) / float(h)).astype(np.float32)
        return out * np.float32(0.62)

    saw_l = _band_limited_saw(f_fund * det_up)
    saw_r = _band_limited_saw(f_fund * det_dn)

    # Warm triangle + sine fundamental anchor for solid body over supersaw chords
    ph_c = 2.0 * np.pi * np.cumsum(f_fund * vib) / float(sample_rate)
    tri_core = (
        0.74 * np.sin(ph_c)
        - 0.14 * np.sin(3.0 * ph_c) / 9.0
        + 0.22 * np.sin(2.0 * ph_c)
    ).astype(np.float32)

    # Subtle soft upper-octave flute-breath shimmer in the original register
    ph_hi = 2.0 * np.pi * np.cumsum(float(freq) * vib) / float(sample_rate)
    flute_hi = (0.78 * np.sin(ph_hi) + 0.22 * np.sin(2.0 * ph_hi)).astype(np.float32)

    left = 0.48 * tri_core + 0.44 * saw_l + 0.14 * saw_r + upper_breath_mix * flute_hi
    right = 0.48 * tri_core + 0.44 * saw_r + 0.14 * saw_l + upper_breath_mix * flute_hi

    env = adsr_envelope(
        n,
        attack_s=0.018,
        decay_s=0.14,
        sustain=0.78,
        release_s=0.11,
        sample_rate=sample_rate,
    )
    stereo = np.column_stack((left, right)).astype(np.float32) * env[:, None] * np.float32(velocity)
    stereo = lowpass_filter(stereo, cutoff_hz, order=2, sample_rate=sample_rate)
    stereo = soft_clip(stereo, drive=1.14)
    return stereo.astype(np.float32)


def render_lead_layer(  # pylint: disable=too-many-locals
    total_samples: int, seed: int = 14451
) -> np.ndarray:
    """Render untouched Intro flute lead (bar 5+) & warm layered synth leads in Drops A & B."""
    del seed  # Deterministic pure-oscillator synthesis (seed kept for API compatibility)
    buf = make_stereo_buffer(total_samples)
    drop_a_bus = make_stereo_buffer(total_samples)
    drop_b_bus = make_stereo_buffer(total_samples)

    # 1) Intro plain flute melody entering at Bar 5 (0-based bars 4..15) — UNTOUCHED
    intro_lead: tuple[tuple[int, int, str, float, float], ...] = (
        (0, 0, "G5", 1.5, 0.70),
        (0, 8, "Bb5", 1.5, 0.74),
        (1, 4, "F5", 2.0, 0.68),
        (2, 0, "G5", 1.5, 0.72),
        (2, 6, "Eb6", 1.5, 0.76),
        (3, 2, "D6", 1.5, 0.70),
        (3, 10, "Bb5", 1.5, 0.66),
    )
    for cyc in (4, 8, 12):
        for boff, st, note_name, dur_b, vel in intro_lead:
            pos = bar_to_sample(cyc + boff) + step_to_sample(st)
            dur_s = (dur_b * SAMPLES_PER_BEAT) / float(SAMPLE_RATE)
            v = _synth_dreamy_high_counter(freq_of(note_name), dur_s, velocity=vel)
            mix_into(buf, v, pos, gain=0.58, pan=-0.12 if boff % 2 == 0 else 0.14)

    # 2) Drop A (40..55) & Drop B (80..103): EXACT same note sequence & phrasing, warm lead voice
    # Format: (bar_off_in_4, step, note_name, dur_beats, vel, pan)
    drop_a_melody: tuple[tuple[int, int, str, float, float, float], ...] = (
        (0, 0, "G5", 0.75, 0.88, -0.14),
        (0, 3, "Bb5", 0.50, 0.82, 0.16),
        (0, 6, "C6", 0.75, 0.86, -0.12),
        (0, 10, "Bb5", 0.75, 0.78, 0.14),
        (1, 2, "F5", 0.75, 0.80, -0.16),
        (1, 6, "D5", 1.00, 0.76, 0.12),
        (2, 0, "Eb5", 0.75, 0.84, -0.14),
        (2, 4, "G5", 0.50, 0.86, 0.16),
        (2, 7, "Bb5", 0.75, 0.90, -0.10),
        (2, 12, "Eb6", 0.75, 0.84, 0.18),
        (3, 2, "D6", 0.75, 0.78, -0.12),
        (3, 6, "Bb5", 1.00, 0.74, 0.12),
    )

    drop_b_melody: tuple[tuple[int, int, str, float, float, float], ...] = (
        (0, 0, "G5", 0.75, 0.92, -0.18),
        (0, 3, "Bb5", 0.50, 0.86, 0.20),
        (0, 6, "Eb6", 0.75, 0.90, -0.14),
        (0, 10, "C6", 0.50, 0.84, 0.18),
        (0, 13, "Bb5", 0.50, 0.80, -0.12),
        (1, 2, "F5", 0.75, 0.84, 0.16),
        (1, 6, "G5", 0.50, 0.82, -0.18),
        (1, 10, "D5", 0.75, 0.78, 0.14),
        (2, 0, "Eb5", 0.50, 0.86, -0.16),
        (2, 3, "G5", 0.50, 0.88, 0.18),
        (2, 6, "Bb5", 0.75, 0.92, -0.12),
        (2, 10, "D6", 0.50, 0.88, 0.20),
        (2, 13, "Eb6", 0.75, 0.90, -0.18),
        (3, 2, "Bb5", 0.75, 0.82, 0.16),
        (3, 6, "G5", 1.00, 0.78, -0.12),
    )

    def _place_drop_lead(  # pylint: disable=too-many-arguments
        target_bus: np.ndarray,
        start_b: int,
        end_b: int,
        phrase: tuple[tuple[int, int, str, float, float, float], ...],
        *,
        cutoff_hz: float,
        detune_cents: float,
        upper_breath_mix: float,
        bus_gain: float,
    ) -> None:
        for cyc in range(start_b, end_b, 4):
            for boff, st, note_name, dur_b, vel, pan in phrase:
                b = cyc + boff
                if b in (87, 95) and st >= 10:
                    continue
                pos = bar_to_sample(b) + step_to_sample(st)
                # Slightly legated duration (+55 ms) for smooth Future Bass singing phrasing
                dur_s = max(0.18, (dur_b * SAMPLES_PER_BEAT) / float(SAMPLE_RATE) + 0.055)
                voice = synth_warm_fb_lead(
                    freq_of(note_name),
                    duration=dur_s,
                    velocity=vel,
                    cutoff_hz=cutoff_hz,
                    detune_cents=detune_cents,
                    upper_breath_mix=upper_breath_mix,
                )
                mix_into(target_bus, voice, pos, gain=bus_gain, pan=pan)

    # Drop A: warm, smooth layered lead (4.8 kHz LPF, 9c detune)
    _place_drop_lead(
        drop_a_bus, 40, 56, drop_a_melody,
        cutoff_hz=4800.0, detune_cents=9.0, upper_breath_mix=0.22, bus_gain=0.66,
    )
    # Drop B: touch more presence & stereo width (5.6 kHz LPF, 12c detune) without piercing
    _place_drop_lead(
        drop_b_bus, 80, 104, drop_b_melody,
        cutoff_hz=5600.0, detune_cents=12.0, upper_breath_mix=0.28, bus_gain=0.72,
    )

    # Subtle stereo chorus + warm ping-pong delay on Drop leads (leaving Intro flute pure)
    drop_a_bus = effect_stereo_chorus(
        drop_a_bus, rate=0.38, depth_ms=3.0, mix=0.26, sample_rate=SAMPLE_RATE
    )
    drop_b_bus = effect_stereo_chorus(
        drop_b_bus, rate=0.44, depth_ms=3.6, mix=0.32, sample_rate=SAMPLE_RATE
    )
    drop_leads = drop_a_bus + drop_b_bus
    pp_samp = int(round(0.75 * SAMPLES_PER_BEAT))
    drop_leads = ping_pong_delay(
        drop_leads, delay_samples=pp_samp, feedback=0.26, mix=0.18, damp_hz=3600.0, num_taps=4
    )
    buf += drop_leads

    # 3) Warm mid-register sustained counter-pad weaving through chord gaps in Drops
    counter_notes = ("Bb4", "D5", "Eb5", "G4")
    for drop_start, drop_end in ((40, 56), (80, 104)):
        for b in range(drop_start, drop_end):
            if b in (87, 95):
                continue
            note_name = counter_notes[b % 4]
            dur_s = (2.2 * SAMPLES_PER_BEAT) / float(SAMPLE_RATE)
            voice = _synth_dreamy_high_counter(freq_of(note_name), dur_s, velocity=0.52)
            mix_into(buf, voice, bar_to_sample(b) + step_to_sample(4), gain=0.34, pan=0.0)

    buf = highpass_filter(buf, 200.0, order=2, sample_rate=SAMPLE_RATE)
    return buf.astype(np.float32)


def render_ambience_layer(  # pylint: disable=too-many-locals
    total_samples: int, seed: int = 14501
) -> np.ndarray:
    """Render purely sustained, non-percussive vocal-pad choir & soft icy pad shimmer.

    Zero white noise and zero sharp high-pitched chimes: uses slow-attack synth_vocal_pad_choir
    and a low-passed (3.8 kHz) sustained harmonic granular swell gated cleanly out during
    Breakdown (56-72), Outro (104-120), and drop rest windows.
    """
    buf = make_stereo_buffer(total_samples)
    shimmer_src = make_stereo_buffer(total_samples)
    bar_sec = SAMPLES_PER_BAR / float(SAMPLE_RATE)

    # 1) Slow-attack airy vocal-pad choir (calm, non-percussive bed across all 8 sections)
    choir_sections = (
        (0, 16, 0.62, "oo", "ah"),
        (16, 32, 0.34, "oo", "oo"),
        (32, 40, 0.48, "oo", "ah"),
        (40, 56, 0.30, "ah", "oo"),
        (56, 72, 0.64, "oo", "ah"),
        (72, 80, 0.50, "oo", "ah"),
        (80, 104, 0.34, "ah", "oo"),
        (104, 120, 0.58, "oo", "oo"),
    )
    for b0, b1, gain_c, v_start, v_end in choir_sections:
        for b in range(b0, b1, 2):
            _, notes = CHORD_PROGRESSION_4BAR[b % 4]
            freqs = [freq_of(n) for n in notes[-4:]]
            choir = synth_vocal_pad_choir(
                freqs,
                duration=bar_sec * 1.98,
                vowel=v_start,
                end_vowel=v_end,
                breathiness=0.22,
                vibrato_hz=4.4,
                vibrato_depth=0.0040,
                detune_cents=12.0,
                chorus_mix=0.58,
                attack_s=0.65,
                release_s=0.75,
                velocity=0.82,
                seed=seed + b * 7,
                sample_rate=SAMPLE_RATE,
            )
            mix_into(buf, choir, bar_to_sample(b), gain=gain_c)

    # 2) Subtle slow-attack sustained icy pad swell (zero sharp pluck/chime attacks,
    # gated completely out during Breakdown 56-72, Outro 104-120 & drop gaps 87/95)
    swell_notes = ("Eb5", "F5", "G5", "Bb5")
    for b in range(0, 104, 2):
        if 56 <= b < 72 or b in (86, 94):
            continue
        in_drop = (40 <= b < 56) or (80 <= b < 104)
        gain_sw = 0.14 if in_drop else 0.22
        dur_s = bar_sec * 1.90
        n_s = max(1, int(round(dur_s * SAMPLE_RATE)))
        t_arr = np.arange(n_s, dtype=np.float32) / float(SAMPLE_RATE)
        f0 = freq_of(swell_notes[b % len(swell_notes)])
        tone = 0.78 * np.sin(2.0 * np.pi * f0 * t_arr) + 0.22 * np.sin(4.0 * np.pi * f0 * t_arr)
        env = adsr_envelope(
            n_s, attack_s=0.85, decay_s=0.35, sustain=0.72, release_s=0.90, sample_rate=SAMPLE_RATE
        )
        mix_into(shimmer_src, tone * env, bar_to_sample(b), gain=gain_sw, pan=0.0)

    granular = GranularMicroDelay(
        grain_min_ms=55.0,
        grain_max_ms=115.0,
        density=10.0,
        delay_min_ms=65.0,
        delay_max_ms=260.0,
        pitch_ratios=(1.0, 1.5),
        stereo_drift=0.72,
        feedback=0.18,
        mix=0.45,
        highpass_hz=320.0,
        lowpass_hz=3600.0,
        seed=seed + 900,
        sample_rate=SAMPLE_RATE,
    )
    shimmer = granular.process(shimmer_src)
    # Keep Breakdown (56..72) & Outro (104..120) pure sustained choir (no shimmer tails)
    shimmer[bar_to_sample(56) : bar_to_sample(72)] = 0.0
    shimmer[bar_to_sample(104) :] = 0.0
    buf += shimmer

    # 3) Slow evolving chorus + gentle 3.8 kHz LPF + clean > 160 Hz HPF for calm sustained bed
    buf = effect_stereo_chorus(buf, rate=0.30, depth_ms=4.0, mix=0.34, sample_rate=SAMPLE_RATE)
    buf = lowpass_filter(buf, 3800.0, order=2, sample_rate=SAMPLE_RATE)
    buf = highpass_filter(buf, 160.0, order=2, sample_rate=SAMPLE_RATE)
    return buf.astype(np.float32)
