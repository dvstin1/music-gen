# SPDX-License-Identifier: CC-BY-SA-4.0
# Copyright 2026 Dustin Massop
"""Hornstrandir Drift DSP voices & spacious Arctic Future Bass pattern generators.

All generators are 100% deterministic via explicit np.random.default_rng(seed) seeds
and pure NumPy (SciPy optional). Dry buffers are rendered cleanly before time-based FX.
"""

from __future__ import annotations

import numpy as np

from synth import (
    adsr_envelope,
    bandpass_filter,
    exp_decay,
    highpass_filter,
    lowpass_filter,
    make_mono_buffer,
    make_stereo_buffer,
    mix_into,
    parallel_drum_glue,
    soft_clip,
    synth_kalimba_tine,
    synth_soft_bell_pluck,
    synth_sub_bass,
    synth_supersaw_pad,
    synth_upright_piano,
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
# Dedicated Future Bass Drum & Foley One-Shots (Deterministic Pure NumPy)
# ---------------------------------------------------------------------------


def synth_fb_kick(  # pylint: disable=too-many-arguments,too-many-positional-arguments,too-many-locals
    duration: float = 0.34,
    start_freq: float = 148.0,
    end_freq: float = 44.0,
    sweep_ms: float = 38.0,
    drive: float = 1.55,
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    """Clean, round Future Bass kick with tight punch and controlled sub tail."""
    n = max(1, int(round(duration * sample_rate)))
    t = np.arange(n, dtype=np.float32) / float(sample_rate)
    tau = max(0.008, sweep_ms * 0.001)
    freq = end_freq + (start_freq - end_freq) * np.exp(-t / tau)
    phase = 2.0 * np.pi * np.cumsum(freq) / float(sample_rate)
    body = np.sin(phase) * exp_decay(n, 0.125, sample_rate)
    # Soft beater click
    click = np.sin(2.0 * np.pi * 1650.0 * t) * exp_decay(n, 0.0045, sample_rate) * 0.24
    raw = body + click
    # Micro 1.5 ms fade-in for click-free onset
    fade_in = min(n, int(0.0015 * sample_rate))
    if fade_in > 1:
        raw[:fade_in] *= np.linspace(0.0, 1.0, fade_in, dtype=np.float32)
    out = soft_clip(raw, drive=drive)
    out = lowpass_filter(out, 4200.0, order=2, sample_rate=sample_rate)
    return out.astype(np.float32)


def synth_fb_snare_clap(  # pylint: disable=too-many-locals
    duration: float = 0.26,
    seed: int = 14101,
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    """Crisp, airy Future Bass half-time snare/clap layered with wide stereo noise."""
    rng = np.random.default_rng(seed)
    n = max(1, int(round(duration * sample_rate)))
    t = np.arange(n, dtype=np.float32) / float(sample_rate)

    # Snappy tonal body (225 -> 155 Hz)
    f_body = 155.0 + 70.0 * np.exp(-t / 0.018)
    body = np.sin(2.0 * np.pi * np.cumsum(f_body) / float(sample_rate))
    body *= exp_decay(n, 0.055, sample_rate) * 0.62

    # Multi-tap stereo clap bursts (0 ms, 9 ms, 19 ms) + airy tail
    clap_l = make_mono_buffer(n)
    clap_r = make_mono_buffer(n)
    for idx, tap_ms in enumerate((0.0, 9.0, 19.0)):
        start = int(round(tap_ms * 0.001 * sample_rate))
        rem = n - start
        if rem <= 8:
            continue
        noise_l = rng.standard_normal(rem).astype(np.float32)
        noise_r = rng.standard_normal(rem).astype(np.float32)
        env = exp_decay(rem, 0.014 if idx < 2 else 0.072, sample_rate)
        gain = 0.42 if idx < 2 else 0.68
        clap_l[start:] += noise_l * env * gain
        clap_r[start:] += noise_r * env * gain

    stereo = np.column_stack((clap_l, clap_r)).astype(np.float32)
    stereo = bandpass_filter(stereo, 1150.0, 9800.0, order=2, sample_rate=sample_rate)
    out = stereo * np.float32(0.78) + to_stereo(body, pan=0.0)
    out = soft_clip(out, drive=1.35)
    return out.astype(np.float32)


def synth_fb_rim(
    duration: float = 0.085,
    seed: int = 14109,
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    """Delicate woody coastal rim click for sparse verse pockets."""
    rng = np.random.default_rng(seed)
    n = max(1, int(round(duration * sample_rate)))
    t = np.arange(n, dtype=np.float32) / float(sample_rate)
    tone = (
        0.65 * np.sin(2.0 * np.pi * 640.0 * t)
        + 0.35 * np.sin(2.0 * np.pi * 1580.0 * t)
    ) * exp_decay(n, 0.014, sample_rate)
    click = rng.standard_normal(n).astype(np.float32) * exp_decay(n, 0.008, sample_rate) * 0.35
    click = bandpass_filter(click, 1400.0, 4800.0, order=2, sample_rate=sample_rate)
    return (tone + click).astype(np.float32)


def synth_fb_hat(
    duration: float = 0.055,
    open_hat: bool = False,
    seed: int = 14117,
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    """Light crystalline high-passed hat tick for off-beat air."""
    rng = np.random.default_rng(seed)
    dur = 0.17 if open_hat else duration
    n = max(1, int(round(dur * sample_rate)))
    noise = rng.standard_normal(n).astype(np.float32)
    filtered = highpass_filter(noise, 7400.0, order=3, sample_rate=sample_rate)
    env = exp_decay(n, 0.062 if open_hat else 0.016, sample_rate)
    fade = min(n, int(0.0012 * sample_rate))
    if fade > 1:
        env[:fade] *= np.linspace(0.0, 1.0, fade, dtype=np.float32)
    return (filtered * env * np.float32(0.55)).astype(np.float32)


def synth_fb_tom_foley(
    pitch_hz: float = 165.0,
    duration: float = 0.18,
    seed: int = 14123,
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    """Bouncy pitched tom/pebble foley accent for Drop B phrase turnarounds."""
    rng = np.random.default_rng(seed)
    n = max(1, int(round(duration * sample_rate)))
    t = np.arange(n, dtype=np.float32) / float(sample_rate)
    freq = pitch_hz * (1.0 + 0.65 * np.exp(-t / 0.022))
    phase = 2.0 * np.pi * np.cumsum(freq) / float(sample_rate)
    body = np.sin(phase) * exp_decay(n, 0.058, sample_rate)
    wood = rng.standard_normal(n).astype(np.float32) * exp_decay(n, 0.007, sample_rate)
    wood = bandpass_filter(wood, 1200.0, 4200.0, order=2, sample_rate=sample_rate) * 0.25
    return soft_clip(body + wood, drive=1.25).astype(np.float32)


# ---------------------------------------------------------------------------
# Continuous Layer Renderers (Dry First, Sample-Accurate Integer Timing)
# ---------------------------------------------------------------------------


def render_drums_layer(  # pylint: disable=too-many-locals,too-many-branches,too-many-statements
    total_samples: int,
    seed: int = 14201,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Render full 120-bar drums stem + kick and snare sidechain trigger buffers.

    Arrangement:
      - Intro (bars 0-15): silent
      - Verse A (bars 16-31): light half-time kick/rim pocket with open rests
      - Pre-Drop (bars 32-39): stripped kicks/rims on 32-37, complete drop-out on 38-39
      - Drop A (bars 40-55): half-time kick + crisp beat-3 snare/clap + light off-beat hats
      - Breakdown (bars 56-71): complete beat drop-out (silent)
      - Build (bars 72-79): subtle filtered off-beat hat ticks only
      - Drop B (bars 80-103): energetic half-time drop + 4th-bar tom/foley turnarounds
        and 1-beat silence before big chord hits (beat 4 of bars 87 & 95)
      - Outro (bars 104-119): silent
    """
    buf = make_stereo_buffer(total_samples)
    kick_trig = make_mono_buffer(total_samples)
    snare_trig = make_mono_buffer(total_samples)

    kick_soft = synth_fb_kick(duration=0.30, start_freq=136.0, end_freq=45.0, drive=1.30)
    kick_drop = synth_fb_kick(duration=0.35, start_freq=152.0, end_freq=44.0, drive=1.65)
    snare_clap = synth_fb_snare_clap(seed=seed + 11)
    rim = synth_fb_rim(seed=seed + 19)
    hat_closed = synth_fb_hat(open_hat=False, seed=seed + 29)
    hat_open = synth_fb_hat(open_hat=True, seed=seed + 37)
    tom_hi = synth_fb_tom_foley(pitch_hz=233.08, seed=seed + 41)  # Bb3
    tom_mid = synth_fb_tom_foley(pitch_hz=196.00, seed=seed + 43)  # G3
    tom_lo = synth_fb_tom_foley(pitch_hz=155.56, seed=seed + 47)  # Eb3

    def _hit_kick(pos: int, voice: np.ndarray, gain: float) -> None:
        mix_into(buf, voice, pos, gain=gain, pan=0.0)
        mix_into(kick_trig, voice, pos, gain=gain)

    def _hit_snare(pos: int, voice: np.ndarray, gain: float) -> None:
        mix_into(buf, voice, pos, gain=gain, pan=0.0)
        mono = voice.mean(axis=1) if voice.ndim == 2 else voice
        mix_into(snare_trig, mono, pos, gain=gain)

    # Verse A (bars 16..31): sparse half-time pocket with open breathing space
    for b in range(16, 32):
        b0 = bar_to_sample(b)
        rel = b - 16
        _hit_kick(b0 + step_to_sample(0), kick_soft, 0.78)
        if rel % 2 == 1:
            _hit_kick(b0 + step_to_sample(10), kick_soft, 0.62)
        if rel % 4 != 3:
            mix_into(buf, rim, b0 + step_to_sample(8), gain=0.52, pan=0.08)
        else:
            # Gentle bar-4 double rim breath
            mix_into(buf, rim, b0 + step_to_sample(8), gain=0.50, pan=0.08)
            mix_into(buf, rim, b0 + step_to_sample(11), gain=0.34, pan=-0.12)
        # Very light off-beat hat only in second half of verse (bars 24..31)
        if b >= 24:
            for st in (2, 6, 10, 14):
                mix_into(buf, hat_closed, b0 + step_to_sample(st), gain=0.16, pan=-0.14)

    # Pre-Drop (bars 32..37 active, bars 38..39 silent for breathing room)
    for b in range(32, 38):
        b0 = bar_to_sample(b)
        _hit_kick(b0 + step_to_sample(0), kick_soft, 0.72)
        mix_into(buf, rim, b0 + step_to_sample(8), gain=0.44, pan=0.06)
        if b >= 36:
            _hit_kick(b0 + step_to_sample(8), kick_soft, 0.58)

    # Drop A (bars 40..55): spacious half-time Future Bass pocket
    for b in range(40, 56):
        b0 = bar_to_sample(b)
        rel = b - 40
        _hit_kick(b0 + step_to_sample(0), kick_drop, 0.96)
        if rel % 2 == 0:
            _hit_kick(b0 + step_to_sample(6), kick_drop, 0.76)
        else:
            _hit_kick(b0 + step_to_sample(10), kick_drop, 0.80)
        # Snappy half-time snare/clap on beat 3 (step 8)
        _hit_snare(b0 + step_to_sample(8), snare_clap, 0.88)
        # Spacious off-beat hats (leaving gaps, not constant 16ths)
        for st in (2, 10, 14):
            mix_into(buf, hat_closed, b0 + step_to_sample(st), gain=0.22, pan=0.16)
        if rel % 4 == 2:
            mix_into(buf, hat_open, b0 + step_to_sample(14), gain=0.24, pan=-0.22)

    # Build (bars 72..79): subtle filtered off-beat hat ticks only, ramping gently
    build_hats = make_stereo_buffer(8 * SAMPLES_PER_BAR)
    for idx in range(8):
        b0 = idx * SAMPLES_PER_BAR
        vel = 0.14 + 0.16 * (idx / 7.0)
        for st in (2, 6, 10, 14):
            if idx == 7 and st >= 12:
                continue  # 1-beat breath before Drop B
            mix_into(build_hats, hat_closed, b0 + step_to_sample(st), gain=vel, pan=0.15)
    build_hats = lowpass_filter(build_hats, 5200.0, order=2, sample_rate=SAMPLE_RATE)
    mix_into(buf, build_hats, bar_to_sample(72), gain=1.0)

    # Drop B (bars 80..103): brighter drop + turnaround tom/foley + 1-beat silence before big hits
    silence_beat4_bars = {87, 95}  # 0-based bars with 1-beat silence on beat 4 (steps 12..15)
    for b in range(80, 104):
        b0 = bar_to_sample(b)
        rel = b - 80
        _hit_kick(b0 + step_to_sample(0), kick_drop, 1.0)
        if rel % 2 == 0:
            _hit_kick(b0 + step_to_sample(6), kick_drop, 0.80)
        else:
            _hit_kick(b0 + step_to_sample(10), kick_drop, 0.84)
        _hit_snare(b0 + step_to_sample(8), snare_clap, 0.92)

        # Light hats with breathing space
        hat_steps = (2, 6, 10) if b in silence_beat4_bars else (2, 6, 10, 14)
        for st in hat_steps:
            mix_into(buf, hat_closed, b0 + step_to_sample(st), gain=0.25, pan=0.18)
        if rel % 4 == 1:
            mix_into(buf, hat_open, b0 + step_to_sample(14), gain=0.26, pan=-0.22)

        # Bouncy syncopated tom/foley accents ONLY on 4th-bar phrase turnarounds
        if rel % 4 == 3 and b not in silence_beat4_bars:
            mix_into(buf, tom_hi, b0 + step_to_sample(11), gain=0.46, pan=-0.28)
            mix_into(buf, tom_mid, b0 + step_to_sample(13), gain=0.50, pan=0.10)
            mix_into(buf, tom_lo, b0 + step_to_sample(15), gain=0.54, pan=0.30)

    # Gentle transient punch + parallel glue on drums
    buf = transient_shaper(buf, attack_boost=0.22, sustain_cut=0.12, sample_rate=SAMPLE_RATE)
    buf = parallel_drum_glue(buf, threshold_db=-19.0, ratio=3.5, wet=0.22, sample_rate=SAMPLE_RATE)
    return buf.astype(np.float32), kick_trig.astype(np.float32), snare_trig.astype(np.float32)


def render_sub_bass_layer(total_samples: int) -> np.ndarray:
    """Render strictly mono < 120 Hz sub-bass locked to the 4-bar chord cycle."""
    mono = make_mono_buffer(total_samples)

    # Verse A (bars 16..31): warm sustained sub with gentle breathing gaps
    for b in range(16, 32):
        b0 = bar_to_sample(b)
        root = freq_of(BASS_ROOTS_4BAR[b % 4])
        dur = (SAMPLES_PER_BAR * 0.84) / float(SAMPLE_RATE)
        note = synth_sub_bass(root, dur, attack_s=0.018, sample_rate=SAMPLE_RATE)
        mix_into(mono, note, b0, gain=0.72)

    # Pre-Drop (bars 32..37): soft anchor dropping out on bars 38..39
    for b in range(32, 38):
        b0 = bar_to_sample(b)
        root = freq_of(BASS_ROOTS_4BAR[b % 4])
        dur = (SAMPLES_PER_BAR * 0.72) / float(SAMPLE_RATE)
        note = synth_sub_bass(root, dur, attack_s=0.022, sample_rate=SAMPLE_RATE)
        mix_into(mono, note, b0, gain=0.60)

    # Drop A (bars 40..55): full lush Future Bass sub following kick syncopation
    for b in range(40, 56):
        b0 = bar_to_sample(b)
        root = freq_of(BASS_ROOTS_4BAR[b % 4])
        rel = b - 40
        if rel % 2 == 0:
            n1 = synth_sub_bass(
                root, (6 * SAMPLES_PER_BEAT / 4.0) / SAMPLE_RATE,
                attack_s=0.012, punch_start_hz=root * 1.6, punch_ms=16.0,
            )
            n2 = synth_sub_bass(
                root, (9 * SAMPLES_PER_BEAT / 4.0) / SAMPLE_RATE, attack_s=0.014,
            )
            mix_into(mono, n1, b0, gain=0.92)
            mix_into(mono, n2, b0 + step_to_sample(6), gain=0.86)
        else:
            n1 = synth_sub_bass(
                root, (9.5 * SAMPLES_PER_BEAT / 4.0) / SAMPLE_RATE,
                attack_s=0.012, punch_start_hz=root * 1.5, punch_ms=16.0,
            )
            n2 = synth_sub_bass(
                root, (5.5 * SAMPLES_PER_BEAT / 4.0) / SAMPLE_RATE, attack_s=0.014,
            )
            mix_into(mono, n1, b0, gain=0.92)
            mix_into(mono, n2, b0 + step_to_sample(10), gain=0.84)

    # Drop B (bars 80..103): full sub with 1-beat silence on beat 4 of bars 87 & 95
    silence_beat4_bars = {87, 95}
    for b in range(80, 104):
        b0 = bar_to_sample(b)
        root = freq_of(BASS_ROOTS_4BAR[b % 4])
        rel = b - 80
        if b in silence_beat4_bars:
            # Clean 3-beat sub, exact 1-beat silence before the next bar's big chord hit
            n1 = synth_sub_bass(
                root, (2.85 * SAMPLES_PER_BEAT) / SAMPLE_RATE,
                attack_s=0.012, punch_start_hz=root * 1.6, punch_ms=16.0,
            )
            mix_into(mono, n1, b0, gain=0.96)
        elif rel % 2 == 0:
            n1 = synth_sub_bass(
                root, (6 * SAMPLES_PER_BEAT / 4.0) / SAMPLE_RATE,
                attack_s=0.010, punch_start_hz=root * 1.65, punch_ms=16.0,
            )
            n2 = synth_sub_bass(
                root, (9 * SAMPLES_PER_BEAT / 4.0) / SAMPLE_RATE, attack_s=0.012,
            )
            mix_into(mono, n1, b0, gain=0.96)
            mix_into(mono, n2, b0 + step_to_sample(6), gain=0.90)
        else:
            n1 = synth_sub_bass(
                root, (9.5 * SAMPLES_PER_BEAT / 4.0) / SAMPLE_RATE,
                attack_s=0.010, punch_start_hz=root * 1.55, punch_ms=16.0,
            )
            n2 = synth_sub_bass(
                root, (5.5 * SAMPLES_PER_BEAT / 4.0) / SAMPLE_RATE, attack_s=0.012,
            )
            mix_into(mono, n1, b0, gain=0.96)
            mix_into(mono, n2, b0 + step_to_sample(10), gain=0.88)

    # Strictly mono and clean below 115 Hz
    mono = lowpass_filter(mono, 115.0, order=4, sample_rate=SAMPLE_RATE)
    return to_stereo(mono, pan=0.0).astype(np.float32)


def render_supersaws_layer(total_samples: int, seed: int = 14301) -> np.ndarray:
    """Render continuous dry supersaw chords & pads across all 120 bars."""
    buf = make_stereo_buffer(total_samples)
    bar_sec = SAMPLES_PER_BAR / float(SAMPLE_RATE)

    # Helper to get chord frequencies for 0-based bar b
    def _chord_freqs(b: int) -> list[float]:
        _, notes = CHORD_PROGRESSION_4BAR[b % 4]
        return [freq_of(n) for n in notes]

    # 1) Intro (bars 0..15): sparse filtered pad swells (every 2 bars)
    for b in range(0, 16, 2):
        freqs = _chord_freqs(b)
        pad = synth_supersaw_pad(
            freqs,
            duration=bar_sec * 1.92,
            detune_cents=16.0,
            stereo_spread=0.78,
            start_cutoff_hz=320.0,
            peak_cutoff_hz=1450.0 + 90.0 * b,
            end_cutoff_hz=480.0,
            filter_attack_s=1.1,
            attack_s=0.45,
            release_s=0.65,
            sub_mix=0.0,
            seed=seed + b,
        )
        mix_into(buf, pad, bar_to_sample(b), gain=0.44)

    # 2) Verse A (bars 16..31): light warm pad swells leaving room for plucks
    for b in range(16, 32, 2):
        freqs = _chord_freqs(b)
        pad = synth_supersaw_pad(
            freqs,
            duration=bar_sec * 1.85,
            detune_cents=15.0,
            stereo_spread=0.72,
            start_cutoff_hz=420.0,
            peak_cutoff_hz=1650.0,
            end_cutoff_hz=620.0,
            filter_attack_s=0.80,
            attack_s=0.30,
            release_s=0.48,
            sub_mix=0.0,
            seed=seed + 100 + b,
        )
        mix_into(buf, pad, bar_to_sample(b), gain=0.36)

    # 3) Pre-Drop (bars 32..39): rising supersaw swells opening toward Drop A
    for b in range(32, 39):
        prog = (b - 32) / 6.0
        freqs = _chord_freqs(b)
        pad = synth_supersaw_pad(
            freqs,
            duration=bar_sec * 0.96,
            detune_cents=18.0,
            stereo_spread=0.84,
            start_cutoff_hz=550.0 + 900.0 * prog,
            peak_cutoff_hz=2200.0 + 3600.0 * prog,
            end_cutoff_hz=1200.0 + 1800.0 * prog,
            filter_attack_s=0.35,
            attack_s=0.14,
            release_s=0.22,
            sub_mix=0.0,
            seed=seed + 200 + b,
        )
        mix_into(buf, pad, bar_to_sample(b), gain=0.46 + 0.18 * prog)

    # 4) Drop A (bars 40..55): lush Future Bass supersaw chord swells
    for b in range(40, 56):
        freqs = _chord_freqs(b)
        pad = synth_supersaw_pad(
            freqs,
            duration=bar_sec * 0.96,
            detune_cents=21.0,
            stereo_spread=0.88,
            start_cutoff_hz=820.0,
            peak_cutoff_hz=5600.0,
            end_cutoff_hz=2100.0,
            filter_attack_s=0.24,
            attack_s=0.06,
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
            start_cutoff_hz=320.0,
            peak_cutoff_hz=1050.0,
            end_cutoff_hz=420.0,
            filter_attack_s=0.95,
            attack_s=0.40,
            release_s=0.60,
            sub_mix=0.0,
            seed=seed + 400 + b,
        )
        mix_into(buf, pad, bar_to_sample(b), gain=0.40)

    # 6) Build (bars 72..79): harmonic lift opening back into Drop B
    for b in range(72, 79):
        prog = (b - 72) / 6.0
        freqs = _chord_freqs(b)
        pad = synth_supersaw_pad(
            freqs,
            duration=bar_sec * 0.95,
            detune_cents=19.0,
            stereo_spread=0.86,
            start_cutoff_hz=620.0 + 1100.0 * prog,
            peak_cutoff_hz=2600.0 + 4200.0 * prog,
            end_cutoff_hz=1400.0 + 1800.0 * prog,
            filter_attack_s=0.32,
            attack_s=0.12,
            release_s=0.20,
            sub_mix=0.0,
            seed=seed + 500 + b,
        )
        mix_into(buf, pad, bar_to_sample(b), gain=0.48 + 0.24 * prog)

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
            stereo_spread=0.94,
            start_cutoff_hz=1050.0,
            peak_cutoff_hz=7200.0,
            end_cutoff_hz=2600.0,
            filter_attack_s=0.20,
            attack_s=0.045,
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
            stereo_spread=0.76,
            start_cutoff_hz=max(280.0, 950.0 * (1.0 - 0.6 * prog)),
            peak_cutoff_hz=max(520.0, 2400.0 * (1.0 - 0.65 * prog)),
            end_cutoff_hz=360.0,
            filter_attack_s=0.85,
            attack_s=0.38,
            release_s=0.65,
            sub_mix=0.0,
            seed=seed + 700 + b,
        )
        mix_into(buf, pad, bar_to_sample(b), gain=0.46 * (1.0 - 0.35 * prog))

    # Keep supersaws strictly above 130 Hz so sub_bass owns the low end cleanly
    buf = highpass_filter(buf, 130.0, order=3, sample_rate=SAMPLE_RATE)
    return buf.astype(np.float32)


def render_plucks_layer(  # pylint: disable=too-many-locals,too-many-branches
    total_samples: int, seed: int = 14401
) -> np.ndarray:
    """Render sparse bell motifs, kalimba arps, upright piano breakdown & Drop B shimmer."""
    buf = make_stereo_buffer(total_samples)

    # Intro (bars 0..15): sparse crystalline bell motif with generous negative space
    intro_motif: tuple[tuple[int, str, float, float], ...] = (
        (0, "Eb5", 0.72, -0.22),
        (6, "Bb4", 0.58, 0.24),
        (12, "G4", 0.52, -0.10),
    )
    for b in range(0, 16):
        if b % 2 == 1:
            continue  # Every other bar open air
        b0 = bar_to_sample(b)
        for st, note_name, vel, pan in intro_motif:
            bell = synth_soft_bell_pluck(freq_of(note_name), duration=0.85, sample_rate=SAMPLE_RATE)
            mix_into(buf, bell, b0 + step_to_sample(st), gain=vel * 0.52, pan=pan)

    # Verse A (bars 16..31): delicate kalimba plucks locked to active chord tones
    verse_chord_arps: tuple[tuple[tuple[int, str, float], ...], ...] = (
        ((0, "Eb4", -0.25), (3, "G4", 0.18), (6, "Bb4", -0.12), (10, "C5", 0.25)),
        ((0, "F4", -0.20), (3, "Bb4", 0.22), (6, "D5", -0.15)),
        ((0, "G4", -0.25), (3, "Bb4", 0.18), (6, "Eb5", 0.25), (12, "D5", -0.18)),
        ((0, "Bb4", -0.20), (6, "G4", 0.20), (10, "Eb4", -0.10)),
    )
    for b in range(16, 32):
        b0 = bar_to_sample(b)
        arp = verse_chord_arps[b % 4]
        for idx, (st, note_name, pan) in enumerate(arp):
            tine = synth_kalimba_tine(
                freq_of(note_name),
                duration=0.68,
                velocity=0.78,
                brightness=0.52,
                seed=seed + b * 16 + idx,
            )
            mix_into(buf, tine, b0 + step_to_sample(st), gain=0.50, pan=pan)

    # Breakdown (bars 56..71): warm intimate upright piano + delicate kalimba resonance
    breakdown_piano: tuple[tuple[tuple[int, str, float], ...], ...] = (
        ((0, "Ab3", 0.72), (0, "Eb4", 0.68), (4, "G4", 0.64), (10, "Bb4", 0.62)),
        ((0, "Bb3", 0.72), (0, "F4", 0.66), (6, "D4", 0.60)),
        ((0, "C4", 0.72), (0, "G4", 0.66), (4, "Bb4", 0.64), (10, "Eb5", 0.60)),
        ((0, "Eb4", 0.72), (0, "Bb4", 0.64), (8, "G4", 0.56)),
    )
    for b in range(56, 72):
        b0 = bar_to_sample(b)
        phrase = breakdown_piano[b % 4]
        for idx, (st, note_name, vel) in enumerate(phrase):
            pn = synth_upright_piano(
                freq_of(note_name),
                duration=1.35,
                velocity=vel,
                felt_softness=0.74,
                warmth=0.78,
                seed=seed + 300 + b * 8 + idx,
            )
            mix_into(buf, pn, b0 + step_to_sample(st), gain=0.58, pan=-0.12 + 0.08 * (idx % 3))
        if b >= 64 and b % 2 == 0:
            # Gentle kalimba echo on bar 2nd half
            echo_note = "C5" if b % 4 == 0 else "Eb5"
            tine = synth_kalimba_tine(
                freq_of(echo_note),
                duration=0.82,
                velocity=0.65,
                brightness=0.48,
                seed=seed + 500 + b,
            )
            mix_into(buf, tine, b0 + step_to_sample(12), gain=0.38, pan=0.28)

    # Drop B (bars 80..103): octave-shimmer bell counter-melody in wide gaps
    shimmer_bars: tuple[tuple[tuple[int, str, float], ...], ...] = (
        ((4, "Eb5", -0.34), (12, "G5", 0.34)),
        ((6, "F5", 0.30),),
        ((4, "G5", -0.32), (10, "Bb5", 0.32)),
        ((6, "Eb5", -0.26),),
    )
    for b in range(80, 104):
        if b in (87, 95):
            continue  # Respect 1-beat silence turnarounds
        b0 = bar_to_sample(b)
        for st, note_name, pan in shimmer_bars[b % 4]:
            bell = synth_soft_bell_pluck(freq_of(note_name), duration=0.62, sample_rate=SAMPLE_RATE)
            mix_into(buf, bell, b0 + step_to_sample(st), gain=0.44, pan=pan)

    # Outro (bars 104..119): single recurring bell motif fading into the horizon
    for b in range(104, 118, 2):
        b0 = bar_to_sample(b)
        fade = 1.0 - 0.55 * ((b - 104) / 14.0)
        for st, note_name, vel, pan in intro_motif:
            bell = synth_soft_bell_pluck(freq_of(note_name), duration=0.92, sample_rate=SAMPLE_RATE)
            mix_into(buf, bell, b0 + step_to_sample(st), gain=vel * 0.48 * fade, pan=pan)

    buf = highpass_filter(buf, 180.0, order=2, sample_rate=SAMPLE_RATE)
    return buf.astype(np.float32)


def _synth_chime_lead_note(
    freq: float,
    duration: float,
    velocity: float = 0.85,
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    """Airy, luminous pitched chime/lead voice for Future Bass call-and-response."""
    n = max(1, int(round(duration * sample_rate)))
    t = np.arange(n, dtype=np.float32) / float(sample_rate)
    # Soft pitch scoop (+12 cents settle) for organic vocal-chime sheen
    f_inst = freq * (1.0 + 0.007 * np.exp(-t / 0.024))
    phase = 2.0 * np.pi * np.cumsum(f_inst) / float(sample_rate)
    # Fundamental + soft 2nd harmonic + crystalline 3rd partial
    sig = (
        0.62 * np.sin(phase)
        + 0.26 * np.sin(2.0 * phase) * exp_decay(n, 0.28, sample_rate)
        + 0.14 * np.sin(3.0 * phase) * exp_decay(n, 0.12, sample_rate)
    )
    env = adsr_envelope(
        n, attack_s=0.012, decay_s=0.18, sustain=0.52, release_s=0.16, sample_rate=sample_rate
    )
    out = sig * env * np.float32(velocity)
    out = lowpass_filter(out, 6400.0, order=2, sample_rate=sample_rate)
    return out.astype(np.float32)


def render_lead_layer(total_samples: int) -> np.ndarray:
    """Render playful pitched chime/lead call-and-response with wide breathing gaps.

    Strictly stays inside Eb Major / C Natural Minor chord tones & safe tensions
    (zero minor-2nd rubs across reverb/delay tails).
    """
    buf = make_stereo_buffer(total_samples)

    # 4-bar call-and-response phrase (bars 0 & 2 call, bars 1 & 3 light answer / rest)
    # Format: (bar_offset_in_4, step, note_name, dur_beats, vel, pan)
    drop_a_phrase: tuple[tuple[int, int, str, float, float, float], ...] = (
        (0, 0, "G5", 1.25, 0.84, -0.14),
        (0, 6, "Eb5", 1.00, 0.78, 0.16),
        (0, 10, "C5", 1.25, 0.74, -0.08),
        (1, 4, "D5", 1.50, 0.76, 0.14),
        # Bar 2: open response leaving wide space
        (2, 0, "Eb5", 1.25, 0.82, -0.12),
        (2, 6, "G5", 1.25, 0.86, 0.18),
        (2, 12, "Bb5", 1.00, 0.78, -0.16),
        # Bar 3: single gentle landing note + 2.5 beats of open space
        (3, 2, "G5", 1.50, 0.72, 0.10),
    )

    # Drop A (bars 40..55)
    for cycle_start in range(40, 56, 4):
        for boff, st, note_name, dur_b, vel, pan in drop_a_phrase:
            b = cycle_start + boff
            pos = bar_to_sample(b) + step_to_sample(st)
            dur_s = (dur_b * SAMPLES_PER_BEAT) / float(SAMPLE_RATE)
            voice = _synth_chime_lead_note(freq_of(note_name), dur_s, velocity=vel)
            mix_into(buf, voice, pos, gain=0.68, pan=pan)

    # Drop B (bars 80..103): slightly brighter call-and-response with octave lift on bar 2
    drop_b_phrase: tuple[tuple[int, int, str, float, float, float], ...] = (
        (0, 0, "G5", 1.25, 0.88, -0.16),
        (0, 6, "Bb5", 1.00, 0.82, 0.18),
        (0, 10, "G5", 1.00, 0.76, -0.10),
        (1, 4, "F5", 1.25, 0.78, 0.16),
        (1, 10, "D5", 1.00, 0.72, -0.12),
        (2, 0, "Eb5", 1.00, 0.84, -0.14),
        (2, 4, "G5", 1.25, 0.88, 0.16),
        (2, 10, "Bb5", 1.50, 0.86, -0.18),
        (3, 2, "G5", 1.25, 0.76, 0.12),
    )
    for cycle_start in range(80, 104, 4):
        for boff, st, note_name, dur_b, vel, pan in drop_b_phrase:
            b = cycle_start + boff
            if b in (87, 95) and st >= 10:
                continue  # Respect 1-beat silence before big chord hit
            pos = bar_to_sample(b) + step_to_sample(st)
            dur_s = (dur_b * SAMPLES_PER_BEAT) / float(SAMPLE_RATE)
            voice = _synth_chime_lead_note(freq_of(note_name), dur_s, velocity=vel)
            mix_into(buf, voice, pos, gain=0.72, pan=pan)

    buf = highpass_filter(buf, 220.0, order=2, sample_rate=SAMPLE_RATE)
    return buf.astype(np.float32)


def render_ambience_layer(  # pylint: disable=too-many-locals
    total_samples: int, seed: int = 14501
) -> np.ndarray:
    """Render very subtle Arctic coastal wind / cliffside mist ambience."""
    rng = np.random.default_rng(seed)
    n = int(total_samples)
    noise_l = rng.standard_normal(n).astype(np.float32)
    noise_r = rng.standard_normal(n).astype(np.float32)
    stereo = np.column_stack((noise_l, noise_r)).astype(np.float32)
    # Soft band-limited wind & distant surf whisper
    wind = bandpass_filter(stereo, 260.0, 1950.0, order=2, sample_rate=SAMPLE_RATE)
    t = np.arange(n, dtype=np.float32) / float(SAMPLE_RATE)
    # Slow coastal breeze swell modulation
    breeze = (
        0.55
        + 0.25 * np.sin(2.0 * np.pi * 0.055 * t)
        + 0.20 * np.sin(2.0 * np.pi * 0.023 * t + 1.1)
    ).astype(np.float32)

    # Dynamic section contour: audible in Intro, Breakdown, Outro; tucked very low in Drops
    env = np.full(n, 0.04, dtype=np.float32)
    sections_amp = (
        (0, 16, 0.14),     # Intro — Cliffside Mist
        (16, 32, 0.07),    # Verse A
        (32, 40, 0.06),    # Pre-Drop
        (40, 56, 0.03),    # Drop A (tucked)
        (56, 72, 0.11),    # Breakdown — Into the Den
        (72, 80, 0.08),    # Build
        (80, 104, 0.03),   # Drop B (tucked)
        (104, 120, 0.14),  # Outro — Sea Horizon
    )
    for b0, b1, amp in sections_amp:
        s0, s1 = bar_to_sample(b0), min(n, bar_to_sample(b1))
        env[s0:s1] = amp
    # Smooth section transitions with a 1-second moving average via lowpass
    env = lowpass_filter(env, 0.35, order=2, sample_rate=SAMPLE_RATE)
    out = wind * (breeze * env)[:, None]
    return out.astype(np.float32)
