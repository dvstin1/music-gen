# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright 2026 Dustin Massop
"""DSP utilities, filters, effects, and procedural drift/Brazilian phonk instruments."""

from __future__ import annotations

import math
from typing import Optional, Sequence

import numpy as np

from config import SAMPLE_RATE

try:
    from scipy import signal as scipy_signal
except ImportError:  # pragma: no cover - fallback active only when scipy is absent
    scipy_signal = None


# ---------------------------------------------------------------------------
# Buffer & panning utilities
# ---------------------------------------------------------------------------


def make_mono_buffer(num_samples: int) -> np.ndarray:
    """Create a zero-initialized float32 mono buffer."""
    return np.zeros(max(0, int(num_samples)), dtype=np.float32)


def make_stereo_buffer(num_samples: int) -> np.ndarray:
    """Create a zero-initialized float32 stereo buffer of shape (num_samples, 2)."""
    return np.zeros((max(0, int(num_samples)), 2), dtype=np.float32)


def to_stereo(audio: np.ndarray, pan: float = 0.0) -> np.ndarray:
    """Convert mono or stereo audio to stereo with constant-power panning in [-1, 1]."""
    arr = np.asarray(audio, dtype=np.float32)
    clamped_pan = float(np.clip(pan, -1.0, 1.0))
    angle = (clamped_pan + 1.0) * (math.pi / 4.0)
    left_gain = math.cos(angle)
    right_gain = math.sin(angle)

    if arr.ndim == 1:
        out = np.empty((arr.shape[0], 2), dtype=np.float32)
        out[:, 0] = arr * left_gain
        out[:, 1] = arr * right_gain
        return out

    if arr.ndim == 2 and arr.shape[1] == 2:
        out = arr.copy()
        out[:, 0] *= left_gain * math.sqrt(2.0)
        out[:, 1] *= right_gain * math.sqrt(2.0)
        return out

    raise ValueError(f"Expected 1D mono or (N, 2) stereo array, got shape {arr.shape}")


def mix_into(
    dest: np.ndarray,
    src: np.ndarray,
    start_sample: int,
    gain: float = 1.0,
    pan: float = 0.0,
) -> None:
    """Add src into dest at exact integer start_sample with bounds checking."""
    if dest.size == 0 or src.size == 0 or gain == 0.0:
        return

    src_arr = np.asarray(src, dtype=np.float32)
    if dest.ndim == 2 and src_arr.ndim == 1:
        src_arr = to_stereo(src_arr, pan=pan)
    elif dest.ndim == 1 and src_arr.ndim == 2:
        src_arr = np.mean(src_arr, axis=1, dtype=np.float32)

    dest_len = dest.shape[0]
    src_len = src_arr.shape[0]
    start = int(start_sample)

    if start >= dest_len or start + src_len <= 0:
        return

    src_start = max(0, -start)
    dest_start = max(0, start)
    copy_len = min(dest_len - dest_start, src_len - src_start)
    if copy_len <= 0:
        return

    dest[dest_start : dest_start + copy_len] += (
        src_arr[src_start : src_start + copy_len] * np.float32(gain)
    )


# ---------------------------------------------------------------------------
# Envelopes
# ---------------------------------------------------------------------------


def adsr_envelope(
    num_samples: int,
    attack_s: float = 0.005,
    decay_s: float = 0.08,
    sustain: float = 0.6,
    release_s: float = 0.05,
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    """Generate a smooth float32 ADSR envelope of exact length num_samples."""
    n = max(0, int(num_samples))
    if n == 0:
        return make_mono_buffer(0)

    a_len = max(1, int(attack_s * sample_rate))
    d_len = max(1, int(decay_s * sample_rate))
    r_len = max(1, int(release_s * sample_rate))

    if a_len + d_len + r_len > n:
        scale = n / float(a_len + d_len + r_len)
        a_len = max(1, int(a_len * scale))
        d_len = max(1, int(d_len * scale))
        r_len = max(1, n - a_len - d_len)
        s_len = 0
    else:
        s_len = n - a_len - d_len - r_len

    env = np.empty(n, dtype=np.float32)
    idx = 0

    end_a = min(n, idx + a_len)
    if end_a > idx:
        env[idx:end_a] = np.linspace(0.0, 1.0, end_a - idx, endpoint=False)
        idx = end_a

    end_d = min(n, idx + d_len)
    if end_d > idx:
        env[idx:end_d] = np.linspace(1.0, sustain, end_d - idx, endpoint=False)
        idx = end_d

    end_s = min(n, idx + s_len)
    if end_s > idx:
        env[idx:end_s] = sustain
        idx = end_s

    if idx < n:
        start_val = env[idx - 1] if idx > 0 else sustain
        env[idx:n] = np.linspace(start_val, 0.0, n - idx, endpoint=True)

    return env


def exp_decay(
    num_samples: int,
    tau_s: float,
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    """Generate an exponential decay curve with time constant tau_s."""
    n = max(0, int(num_samples))
    if n == 0:
        return make_mono_buffer(0)
    t = np.arange(n, dtype=np.float64) / float(sample_rate)
    safe_tau = max(1e-5, float(tau_s))
    return np.exp(-t / safe_tau).astype(np.float32)


# ---------------------------------------------------------------------------
# Filters (Butterworth / Biquad via scipy.signal with exact NumPy fallback)
# ---------------------------------------------------------------------------


def _butter_freq_response(
    freqs: np.ndarray,
    cutoff_hz: float,
    order: int,
    btype: str,
    sample_rate: int,
) -> np.ndarray:
    """Compute exact bilinear-transformed digital Butterworth frequency response."""
    omega = 2.0 * np.pi * freqs / float(sample_rate)
    z_inv = np.exp(-1j * omega)
    k_warp = math.tan(math.pi * cutoff_hz / float(sample_rate))

    one_minus_z = 1.0 - z_inv
    one_plus_z = 1.0 + z_inv

    h_resp = np.ones_like(z_inv, dtype=np.complex128)
    for k in range(order):
        theta = math.pi * (2 * k + order + 1) / (2.0 * order)
        pole = complex(math.cos(theta), math.sin(theta))
        if btype == "low":
            num = k_warp * one_plus_z
            den = one_minus_z - pole * k_warp * one_plus_z
        else:
            num = one_minus_z
            den = k_warp * one_plus_z - pole * one_minus_z
        h_resp *= num / den
    return h_resp


def _fft_apply_response(
    audio: np.ndarray,
    response_fn,
    sample_rate: int,
) -> np.ndarray:
    """Apply a frequency-domain filter response cleanly with zero-padding."""
    arr = np.asarray(audio, dtype=np.float64)
    n = arr.shape[0]
    if n == 0:
        return arr.astype(np.float32)

    pad = min(4096, max(256, n))
    n_fft = 1 << int(math.ceil(math.log2(n + pad)))
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / float(sample_rate))
    h_resp = response_fn(freqs)

    if arr.ndim == 1:
        spec = np.fft.rfft(arr, n=n_fft)
        filtered = np.fft.irfft(spec * h_resp, n=n_fft)[:n]
        return filtered.astype(np.float32)

    spec = np.fft.rfft(arr, n=n_fft, axis=0)
    filtered = np.fft.irfft(spec * h_resp[:, np.newaxis], n=n_fft, axis=0)[:n]
    return filtered.astype(np.float32)


def lowpass_filter(
    audio: np.ndarray,
    cutoff_hz: float,
    order: int = 4,
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    """Apply a Butterworth low-pass filter to mono or stereo audio."""
    nyquist = 0.5 * sample_rate
    safe_cutoff = float(np.clip(cutoff_hz, 20.0, nyquist * 0.98))
    if audio.shape[0] == 0:
        return np.asarray(audio, dtype=np.float32)

    if scipy_signal is not None:
        sos = scipy_signal.butter(
            order, safe_cutoff / nyquist, btype="low", output="sos"
        )
        return scipy_signal.sosfilt(sos, audio, axis=0).astype(np.float32)

    return _fft_apply_response(
        audio,
        lambda f: _butter_freq_response(f, safe_cutoff, order, "low", sample_rate),
        sample_rate,
    )


def highpass_filter(
    audio: np.ndarray,
    cutoff_hz: float,
    order: int = 4,
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    """Apply a Butterworth high-pass filter to mono or stereo audio."""
    nyquist = 0.5 * sample_rate
    safe_cutoff = float(np.clip(cutoff_hz, 20.0, nyquist * 0.98))
    if audio.shape[0] == 0:
        return np.asarray(audio, dtype=np.float32)

    if scipy_signal is not None:
        sos = scipy_signal.butter(
            order, safe_cutoff / nyquist, btype="high", output="sos"
        )
        return scipy_signal.sosfilt(sos, audio, axis=0).astype(np.float32)

    return _fft_apply_response(
        audio,
        lambda f: _butter_freq_response(f, safe_cutoff, order, "high", sample_rate),
        sample_rate,
    )


def bandpass_filter(
    audio: np.ndarray,
    low_hz: float,
    high_hz: float,
    order: int = 2,
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    """Apply a Butterworth band-pass filter to mono or stereo audio."""
    nyquist = 0.5 * sample_rate
    safe_low = float(np.clip(low_hz, 20.0, nyquist * 0.95))
    safe_high = float(np.clip(high_hz, safe_low + 10.0, nyquist * 0.98))
    if audio.shape[0] == 0:
        return np.asarray(audio, dtype=np.float32)

    if scipy_signal is not None:
        sos = scipy_signal.butter(
            order,
            [safe_low / nyquist, safe_high / nyquist],
            btype="band",
            output="sos",
        )
        return scipy_signal.sosfilt(sos, audio, axis=0).astype(np.float32)

    return _fft_apply_response(
        audio,
        lambda f: (
            _butter_freq_response(f, safe_low, order, "high", sample_rate)
            * _butter_freq_response(f, safe_high, order, "low", sample_rate)
        ),
        sample_rate,
    )


def biquad_bandpass(
    audio: np.ndarray,
    center_hz: float,
    q_factor: float = 3.5,
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    """Apply a constant-0dB-peak RBJ biquad band-pass filter."""
    nyquist = 0.5 * sample_rate
    fc = float(np.clip(center_hz, 30.0, nyquist * 0.95))
    q = max(0.3, float(q_factor))
    w0 = 2.0 * math.pi * fc / float(sample_rate)
    alpha = math.sin(w0) / (2.0 * q)

    b0 = alpha
    b1 = 0.0
    b2 = -alpha
    a0 = 1.0 + alpha
    a1 = -2.0 * math.cos(w0)
    a2 = 1.0 - alpha

    b = np.array([b0 / a0, b1 / a0, b2 / a0], dtype=np.float64)
    a = np.array([1.0, a1 / a0, a2 / a0], dtype=np.float64)

    if scipy_signal is not None:
        return scipy_signal.lfilter(b, a, audio, axis=0).astype(np.float32)

    def _biquad_resp(freqs: np.ndarray) -> np.ndarray:
        z_inv = np.exp(-1j * 2.0 * np.pi * freqs / float(sample_rate))
        z_inv2 = z_inv * z_inv
        return (b[0] + b[1] * z_inv + b[2] * z_inv2) / (
            a[0] + a[1] * z_inv + a[2] * z_inv2
        )

    return _fft_apply_response(audio, _biquad_resp, sample_rate)


def lowpass_sweep(
    audio: np.ndarray,
    start_hz: float,
    end_hz: float,
    order: int = 4,
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    """Smoothly sweep a low-pass filter cutoff exponentially from start_hz to end_hz."""
    arr = np.asarray(audio, dtype=np.float32)
    n = arr.shape[0]
    if n == 0:
        return arr.copy()

    nyquist = 0.5 * sample_rate
    f0 = float(np.clip(start_hz, 40.0, nyquist * 0.95))
    f1 = float(np.clip(end_hz, 40.0, nyquist * 0.95))

    if abs(f0 - f1) < 1.0:
        return lowpass_filter(arr, f0, order=order, sample_rate=sample_rate)

    if scipy_signal is not None:
        chunk_size = 512
        out = np.empty_like(arr, dtype=np.float32)
        num_chunks = max(1, (n + chunk_size - 1) // chunk_size)
        cutoffs = np.geomspace(f0, f1, num_chunks)
        zi = None
        for idx in range(num_chunks):
            s0 = idx * chunk_size
            s1 = min(n, s0 + chunk_size)
            sos = scipy_signal.butter(
                order, cutoffs[idx] / nyquist, btype="low", output="sos"
            )
            if zi is None:
                if arr.ndim == 2:
                    zi = np.zeros((sos.shape[0], 2, arr.shape[1]), dtype=np.float64)
                else:
                    zi = np.zeros((sos.shape[0], 2), dtype=np.float64)
            filtered, zi = scipy_signal.sosfilt(sos, arr[s0:s1], axis=0, zi=zi)
            out[s0:s1] = filtered.astype(np.float32)
        return out

    # Pure-NumPy 50% overlap-add Hann-windowed FFT sweep (click-free & vectorized)
    frame_size = 2048 if n >= 4096 else 512
    hop = frame_size // 2
    n_fft = frame_size * 2
    window = (
        0.5 * (1.0 - np.cos(2.0 * np.pi * np.arange(frame_size) / float(frame_size)))
    ).astype(np.float64)
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / float(sample_rate))

    pad_left = hop
    pad_right = frame_size
    if arr.ndim == 1:
        padded = np.pad(arr.astype(np.float64), (pad_left, pad_right))
        out_acc = np.zeros(padded.shape[0] + frame_size, dtype=np.float64)
    else:
        padded = np.pad(arr.astype(np.float64), ((pad_left, pad_right), (0, 0)))
        out_acc = np.zeros(
            (padded.shape[0] + frame_size, arr.shape[1]), dtype=np.float64
        )

    num_frames = (padded.shape[0] - frame_size) // hop + 1
    for frame_idx in range(num_frames):
        pos = frame_idx * hop
        center = pos + hop - pad_left
        progress = float(np.clip(center / max(1.0, float(n - 1)), 0.0, 1.0))
        cutoff = f0 * ((f1 / f0) ** progress)
        h_resp = _butter_freq_response(freqs, cutoff, order, "low", sample_rate)

        if arr.ndim == 1:
            chunk = padded[pos : pos + frame_size] * window
            filt = np.fft.irfft(np.fft.rfft(chunk, n=n_fft) * h_resp, n=n_fft)
            out_acc[pos : pos + n_fft] += filt
        else:
            chunk = padded[pos : pos + frame_size] * window[:, np.newaxis]
            filt = np.fft.irfft(
                np.fft.rfft(chunk, n=n_fft, axis=0) * h_resp[:, np.newaxis],
                n=n_fft,
                axis=0,
            )
            out_acc[pos : pos + n_fft] += filt

    return out_acc[pad_left : pad_left + n].astype(np.float32)


# ---------------------------------------------------------------------------
# Effects: Saturation & Stereo Ping-Pong Delay
# ---------------------------------------------------------------------------


def soft_clip(audio: np.ndarray, drive: float = 1.5) -> np.ndarray:
    """Apply smooth tanh soft-clipping normalized to preserve unity small-signal level."""
    arr = np.asarray(audio, dtype=np.float32)
    safe_drive = max(0.05, float(drive))
    norm = math.tanh(safe_drive)
    return (np.tanh(arr * safe_drive) / norm).astype(np.float32)


def ping_pong_delay(
    audio: np.ndarray,
    delay_samples: int,
    feedback: float = 0.42,
    mix: float = 0.35,
    damp_hz: float = 3600.0,
    num_taps: int = 6,
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    """Apply a sample-accurate stereo ping-pong delay with damped feedback taps."""
    stereo = to_stereo(audio) if audio.ndim == 1 else np.asarray(audio, dtype=np.float32)
    n = stereo.shape[0]
    d = max(1, int(delay_samples))
    if n == 0 or mix <= 0.0:
        return stereo.copy()

    wet = make_stereo_buffer(n)
    tap_signal = lowpass_filter(stereo, damp_hz, order=2, sample_rate=sample_rate)
    mono_feed = 0.5 * (tap_signal[:, 0] + tap_signal[:, 1])

    gain = float(np.clip(feedback, 0.0, 0.85))
    current_gain = gain
    for tap_idx in range(1, num_taps + 1):
        offset = tap_idx * d
        if offset >= n or current_gain < 0.01:
            break
        channel = 0 if tap_idx % 2 == 1 else 1
        wet[offset:, channel] += mono_feed[: n - offset] * np.float32(current_gain)
        current_gain *= gain

    dry_mix = 1.0 - float(np.clip(mix, 0.0, 1.0)) * 0.35
    return (stereo * np.float32(dry_mix) + wet * np.float32(mix)).astype(np.float32)


# ---------------------------------------------------------------------------
# Procedural Drift & Brazilian Phonk Instruments
# ---------------------------------------------------------------------------


def synth_kick(
    duration: float = 0.32,
    start_freq: float = 150.0,
    end_freq: float = 45.0,
    sweep_ms: float = 45.0,
    drive: float = 2.4,
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    """Synthesize a punchy phonk sub kick with 150 Hz -> 45 Hz sweep over 45 ms."""
    n = max(1, int(duration * sample_rate))
    t = np.arange(n, dtype=np.float64) / float(sample_rate)
    sweep_s = max(0.005, sweep_ms / 1000.0)

    # Fast exponential pitch sweep 150 Hz -> 45 Hz over 45 ms
    sweep_progress = np.clip(t / sweep_s, 0.0, 1.0)
    freq_env = end_freq + (start_freq - end_freq) * np.exp(-5.0 * sweep_progress)
    freq_env = np.where(t >= sweep_s, end_freq, freq_env)

    phase = 2.0 * np.pi * np.cumsum(freq_env) / float(sample_rate)
    body = np.sin(phase)

    # Crisp transient beater click
    click_env = np.exp(-t / 0.0035)
    click = np.sin(2.0 * np.pi * 2200.0 * t) * click_env * 0.28

    amp_env = np.exp(-t / 0.115) * np.minimum(1.0, t / 0.0015)
    # Short fade-out tail to avoid any click at buffer end
    fade_len = min(n, int(0.015 * sample_rate))
    if fade_len > 0:
        amp_env[-fade_len:] *= np.linspace(1.0, 0.0, fade_len)

    raw = ((body * 0.95 + click) * amp_env).astype(np.float32)
    saturated = soft_clip(raw, drive=drive)
    return (saturated * np.float32(0.92)).astype(np.float32)


def synth_snare_rim(
    duration: float = 0.19,
    tone_freq: float = 210.0,
    rim_freq: float = 880.0,
    seed: int = 101,
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    """Synthesize a crisp metallic snare/rimshot hybrid with noise burst + pitched body."""
    n = max(1, int(duration * sample_rate))
    t = np.arange(n, dtype=np.float64) / float(sample_rate)
    rng = np.random.default_rng(seed)

    # Pitched body with fast downward chirp
    body_freq = tone_freq * (1.0 + 0.55 * np.exp(-t / 0.012))
    body_phase = 2.0 * np.pi * np.cumsum(body_freq) / float(sample_rate)
    body = np.sin(body_phase) * np.exp(-t / 0.048)

    # Metallic rimshot crack (inharmonic pair)
    rim = (
        np.sin(2.0 * np.pi * rim_freq * t)
        + 0.65 * np.sin(2.0 * np.pi * (rim_freq * 1.63) * t)
    ) * np.exp(-t / 0.014)

    # Snappy noise burst
    noise = rng.standard_normal(n).astype(np.float32)
    noise_bp = bandpass_filter(noise, 1400.0, 9500.0, order=2, sample_rate=sample_rate)
    noise_burst = noise_bp * np.exp(-t / 0.062).astype(np.float32)

    combined = (
        body.astype(np.float32) * 0.55
        + rim.astype(np.float32) * 0.42
        + noise_burst * 0.85
    )
    attack = np.minimum(1.0, t / 0.0008).astype(np.float32)
    out = soft_clip(combined * attack, drive=2.0)
    return (out * np.float32(0.82)).astype(np.float32)


def synth_tamborzao_perc(
    pitch_hz: float = 220.0,
    duration: float = 0.14,
    style: str = "tom",
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    """Synthesize pitched Afro-Brazilian tamborzao tom/woodblock hits."""
    n = max(1, int(duration * sample_rate))
    t = np.arange(n, dtype=np.float64) / float(sample_rate)

    if style == "wood":
        # Resonant woodblock / agogo knock with rapid downward chirp
        f_env = pitch_hz * (1.0 + 0.65 * np.exp(-t / 0.007))
        phase = 2.0 * np.pi * np.cumsum(f_env) / float(sample_rate)
        overtone = np.sin(2.0 * np.pi * (pitch_hz * 2.41) * t) * 0.45
        sig = (np.sin(phase) + overtone) * np.exp(-t / 0.032)
        filtered = biquad_bandpass(
            sig.astype(np.float32),
            center_hz=min(pitch_hz * 1.4, 3200.0),
            q_factor=2.4,
            sample_rate=sample_rate,
        )
        return (soft_clip(filtered, drive=1.8) * np.float32(0.75)).astype(np.float32)

    # Classic baile funk / tamborzao punchy pitched tom
    f_env = pitch_hz * (1.0 + 1.15 * np.exp(-t / 0.018))
    phase = 2.0 * np.pi * np.cumsum(f_env) / float(sample_rate)
    tone = np.sin(phase) + 0.25 * np.sin(2.0 * phase)
    slap = np.sin(2.0 * np.pi * (pitch_hz * 3.1) * t) * np.exp(-t / 0.005) * 0.3
    env = np.exp(-t / 0.055) * np.minimum(1.0, t / 0.0012)
    raw = ((tone + slap) * env).astype(np.float32)
    return (soft_clip(raw, drive=2.2) * np.float32(0.8)).astype(np.float32)


def synth_hihat(
    duration: float = 0.055,
    is_open: bool = False,
    velocity: float = 1.0,
    seed: int = 202,
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    """Synthesize metallic filtered hi-hat (closed or open)."""
    actual_dur = max(duration, 0.22) if is_open else duration
    n = max(1, int(actual_dur * sample_rate))
    t = np.arange(n, dtype=np.float64) / float(sample_rate)
    rng = np.random.default_rng(seed)

    # Classic TR-808 6-oscillator metallic square cluster
    metal_freqs = (205.3, 304.4, 369.6, 522.7, 540.0, 800.0)
    metallic = np.zeros(n, dtype=np.float64)
    for mf in metal_freqs:
        metallic += np.sign(np.sin(2.0 * np.pi * mf * t))
    metallic /= float(len(metal_freqs))

    noise = rng.standard_normal(n)
    raw = (0.45 * metallic + 0.55 * noise).astype(np.float32)

    filtered = highpass_filter(raw, 6500.0, order=3, sample_rate=sample_rate)
    filtered = lowpass_filter(filtered, 15500.0, order=2, sample_rate=sample_rate)

    tau = 0.095 if is_open else max(0.012, actual_dur * 0.38)
    env = np.exp(-t / tau) * np.minimum(1.0, t / 0.0008)
    fade_len = min(n, int(0.008 * sample_rate))
    if fade_len > 0:
        env[-fade_len:] *= np.linspace(1.0, 0.0, fade_len)

    return (filtered * env.astype(np.float32) * np.float32(0.45 * velocity)).astype(
        np.float32
    )


def synth_cowbell(
    freq: float,
    duration: float = 0.24,
    drive: float = 1.8,
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    """Synthesize classic TR-808 phonk cowbell with 1:1.48 detuned squares & ~950 Hz BP."""
    n = max(1, int(duration * sample_rate))
    t = np.arange(n, dtype=np.float64) / float(sample_rate)

    # Classic TR-808 1 : 1.48 dual detuned square oscillators
    osc1 = np.sign(np.sin(2.0 * np.pi * freq * t))
    osc2 = np.sign(np.sin(2.0 * np.pi * (freq * 1.48) * t))
    osc3 = np.sign(np.sin(2.0 * np.pi * (freq * 1.003) * t)) * 0.25
    raw = (0.55 * osc1 + 0.45 * osc2 + osc3).astype(np.float32)

    # Tight ~950 Hz bandpass body (gently tracking upward for high-octave variations)
    if freq <= 560.0:
        bp_center = 950.0
    else:
        bp_center = min(2100.0, 950.0 + (freq - 560.0) * 1.15)
    body = biquad_bandpass(raw, center_hz=bp_center, q_factor=3.2, sample_rate=sample_rate)
    # Blend a touch of wider bandpass so note pitch stays crystal clear in F minor
    pitch_focus = bandpass_filter(
        raw, max(220.0, freq * 0.85), min(6000.0, freq * 3.4), order=2, sample_rate=sample_rate
    )
    shaped = body * np.float32(0.75) + pitch_focus * np.float32(0.35)

    # Snappy dual-stage exponential decay (punchy knock + singing tail)
    env = (0.55 * np.exp(-t / 0.024) + 0.45 * np.exp(-t / max(0.055, duration * 0.45)))
    env *= np.minimum(1.0, t / 0.0012)
    fade_len = min(n, int(0.012 * sample_rate))
    if fade_len > 0:
        env[-fade_len:] *= np.linspace(1.0, 0.0, fade_len)

    driven = soft_clip(shaped * env.astype(np.float32) * np.float32(1.4), drive=drive)
    return (driven * np.float32(0.72)).astype(np.float32)


def synth_grungy_808(
    freq: float,
    duration: float,
    slide_to_freq: Optional[float] = None,
    grit: float = 5.0,
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    """Synthesize split-band drift phonk 808: clean <100 Hz sub + heavily saturated >120 Hz."""
    n = max(1, int(duration * sample_rate))
    t = np.arange(n, dtype=np.float64) / float(sample_rate)

    if slide_to_freq is not None and abs(slide_to_freq - freq) > 0.1:
        # Hold base pitch briefly, then glide smoothly exponentially to target pitch
        glide_start = duration * 0.25
        glide_len = max(0.03, duration * 0.55)
        progress = np.clip((t - glide_start) / glide_len, 0.0, 1.0)
        freq_curve = freq * ((slide_to_freq / freq) ** progress)
    else:
        freq_curve = np.full(n, float(freq), dtype=np.float64)

    # Subtle initial pitch punch for 808 attack
    freq_curve = freq_curve * (1.0 + 0.35 * np.exp(-t / 0.014))
    phase = 2.0 * np.pi * np.cumsum(freq_curve) / float(sample_rate)

    # Fundamental sine + touch of 2nd harmonic for harmonic excitation
    base_sine = np.sin(phase)
    env = np.exp(-t / max(0.22, duration * 1.15)) * np.minimum(1.0, t / 0.003)
    fade_len = min(n, int(0.018 * sample_rate))
    if fade_len > 0:
        env[-fade_len:] *= np.linspace(1.0, 0.0, fade_len)

    clean_wave = (base_sine * env).astype(np.float32)

    # Split-band processing:
    # 1) Clean low sub (< 100 Hz)
    sub_clean = lowpass_filter(clean_wave, 100.0, order=4, sample_rate=sample_rate)

    # 2) Heavily saturated/clipped upper harmonics (> 120 Hz)
    exciter = ((base_sine + 0.25 * np.sin(2.0 * phase + 0.3)) * env).astype(np.float32)
    distorted = np.tanh(exciter * np.float32(grit) + np.float32(0.18)) - np.tanh(
        np.float32(0.18)
    )
    distorted = np.clip(distorted * np.float32(1.45), -0.85, 0.85).astype(np.float32)
    grit_high = highpass_filter(distorted, 120.0, order=4, sample_rate=sample_rate)
    grit_high = lowpass_filter(grit_high, 2400.0, order=3, sample_rate=sample_rate)

    mixed = sub_clean * np.float32(0.95) + grit_high * np.float32(0.42)
    return soft_clip(mixed, drive=1.25)


def synth_pad_arp(
    freq: float,
    duration: float,
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    """Synthesize a lush stereo detuned saw/triangle pad-arp with warm LP filter sweep."""
    n = max(1, int(duration * sample_rate))
    t = np.arange(n, dtype=np.float64) / float(sample_rate)

    detune_ratios = (0.9945, 1.0, 1.0055)
    pans = (-0.55, 0.0, 0.55)
    stereo = make_stereo_buffer(n)

    for ratio, pan in zip(detune_ratios, pans):
        f = freq * ratio
        # Sawtooth via fractional phase + warm triangle blend
        frac = (f * t) % 1.0
        saw = 2.0 * frac - 1.0
        tri = 4.0 * np.abs(frac - 0.5) - 1.0
        voice = (0.55 * saw + 0.45 * tri).astype(np.float32)
        mix_into(stereo, voice, 0, gain=0.33, pan=pan)

    # Warm downward low-pass filter sweep per note
    swept = lowpass_sweep(
        stereo,
        start_hz=min(3400.0, max(1200.0, freq * 5.0)),
        end_hz=max(420.0, min(1100.0, freq * 1.8)),
        order=3,
        sample_rate=sample_rate,
    )

    env = adsr_envelope(
        n,
        attack_s=min(0.035, duration * 0.15),
        decay_s=min(0.18, duration * 0.35),
        sustain=0.52,
        release_s=min(0.12, duration * 0.3),
        sample_rate=sample_rate,
    )
    return (swept * env[:, np.newaxis] * np.float32(0.75)).astype(np.float32)


# ---------------------------------------------------------------------------
# Extended DSP FX: Bit-Crusher, Resonant Low-Pass, Stereo Chorus/Phaser
# ---------------------------------------------------------------------------


def bitcrush(
    audio: np.ndarray,
    bits: int = 5,
    decimate: int = 1,
) -> np.ndarray:
    """Apply bit-depth quantization (e.g. 4-6 bits) and sample-rate decimation."""
    arr = np.asarray(audio, dtype=np.float32)
    if arr.size == 0:
        return arr.copy()

    dec = max(1, int(decimate))
    if dec > 1:
        idx = (np.arange(arr.shape[0]) // dec) * dec
        idx = np.minimum(idx, arr.shape[0] - 1)
        crushed = arr[idx].copy()
    else:
        crushed = arr.copy()

    levels = float(max(2, (1 << max(2, int(bits))) - 1))
    half = levels / 2.0
    quantized = np.round(np.clip(crushed, -1.0, 1.0) * half) / half
    return quantized.astype(np.float32)


def resonant_lowpass(
    audio: np.ndarray,
    cutoff_hz: float,
    resonance: float = 0.4,
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    """Apply an RBJ biquad resonant low-pass filter (resonance in [0, 0.92])."""
    nyquist = 0.5 * sample_rate
    fc = float(np.clip(cutoff_hz, 35.0, nyquist * 0.92))
    res = float(np.clip(resonance, 0.0, 0.92))
    q = 0.707 + res * 6.5
    w0 = 2.0 * math.pi * fc / float(sample_rate)
    cos_w0 = math.cos(w0)
    alpha = math.sin(w0) / (2.0 * q)

    b0 = (1.0 - cos_w0) * 0.5
    b1 = 1.0 - cos_w0
    b2 = (1.0 - cos_w0) * 0.5
    a0 = 1.0 + alpha
    a1 = -2.0 * cos_w0
    a2 = 1.0 - alpha

    b = np.array([b0 / a0, b1 / a0, b2 / a0], dtype=np.float64)
    a = np.array([1.0, a1 / a0, a2 / a0], dtype=np.float64)

    if scipy_signal is not None:
        return scipy_signal.lfilter(b, a, audio, axis=0).astype(np.float32)

    def _lpf_resp(freqs: np.ndarray) -> np.ndarray:
        z_inv = np.exp(-1j * 2.0 * np.pi * freqs / float(sample_rate))
        z_inv2 = z_inv * z_inv
        return (b[0] + b[1] * z_inv + b[2] * z_inv2) / (
            a[0] + a[1] * z_inv + a[2] * z_inv2
        )

    return _fft_apply_response(audio, _lpf_resp, sample_rate)


def stereo_chorus_phaser(
    audio: np.ndarray,
    rate_hz: float = 0.28,
    depth_ms: float = 3.8,
    base_delay_ms: float = 8.0,
    mix: float = 0.45,
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    """Apply slow stereo LFO chorus + subtle phase-shifted comb shimmer."""
    stereo = to_stereo(audio) if audio.ndim == 1 else np.asarray(audio, dtype=np.float32)
    n = stereo.shape[0]
    if n == 0 or mix <= 0.0:
        return stereo.copy()

    t = np.arange(n, dtype=np.float64) / float(sample_rate)
    idx_base = np.arange(n, dtype=np.float64)
    base_samp = base_delay_ms * 0.001 * sample_rate
    depth_samp = depth_ms * 0.001 * sample_rate

    # Quadrature stereo LFOs for wide, lush movement
    lfo_l = np.sin(2.0 * np.pi * rate_hz * t)
    lfo_r = np.cos(2.0 * np.pi * rate_hz * t)
    # Secondary faster phaser notch sweep
    phase_l = np.sin(2.0 * np.pi * (rate_hz * 1.73) * t + 0.7)
    phase_r = np.sin(2.0 * np.pi * (rate_hz * 1.73) * t + 2.3)

    wet = make_stereo_buffer(n)
    for ch, (lfo, ph) in enumerate(((lfo_l, phase_l), (lfo_r, phase_r))):
        src = stereo[:, ch].astype(np.float64)
        # Chorus tap (interpolated fractional delay)
        delay_c = np.clip(idx_base - (base_samp + depth_samp * lfo), 0.0, float(n - 1))
        chorus_sig = np.interp(delay_c, idx_base, src)
        # Short phaser/comb tap (0.6 ms - 2.4 ms sweep)
        phaser_d = (1.5 + 0.9 * ph) * 0.001 * sample_rate
        delay_p = np.clip(idx_base - phaser_d, 0.0, float(n - 1))
        phaser_sig = 0.5 * (src - np.interp(delay_p, idx_base, src))
        wet[:, ch] = (0.72 * chorus_sig + 0.28 * phaser_sig).astype(np.float32)

    m = float(np.clip(mix, 0.0, 1.0))
    return (stereo * np.float32(1.0 - 0.35 * m) + wet * np.float32(m)).astype(np.float32)


def _lfsr_noise(num_samples: int, step_samples: int = 1, seed: int = 0x5A3D) -> np.ndarray:
    """Generate authentic 15-bit NES/chiptune LFSR pseudo-random noise in [-1, 1]."""
    n = max(1, int(num_samples))
    hold = max(1, int(step_samples))
    num_steps = (n + hold - 1) // hold
    reg = max(1, int(seed) & 0x7FFF)
    bits = np.empty(num_steps, dtype=np.float32)
    for i in range(num_steps):
        feedback = (reg ^ (reg >> 1)) & 1
        reg = (reg >> 1) | (feedback << 14)
        bits[i] = 1.0 if (reg & 1) else -1.0
    if hold > 1:
        bits = np.repeat(bits, hold)[:n]
    return bits[:n]


# ---------------------------------------------------------------------------
# Glitchy 8-Bit Drums, Heavy Synth Bass, & 3 Melodic/Harmonic Synth Layers
# ---------------------------------------------------------------------------


def synth_8bit_kick(
    duration: float = 0.27,
    start_freq: float = 175.0,
    end_freq: float = 42.0,
    sweep_ms: float = 42.0,
    bits: int = 5,
    decimate: int = 4,
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    """Synthesize a crunchy bit-crushed 8-bit chiptune kick with deep sub weight."""
    n = max(1, int(duration * sample_rate))
    t = np.arange(n, dtype=np.float64) / float(sample_rate)
    sweep_s = max(0.005, sweep_ms / 1000.0)

    sweep_prog = np.clip(t / sweep_s, 0.0, 1.0)
    freq_env = end_freq + (start_freq - end_freq) * np.exp(-5.4 * sweep_prog)
    freq_env = np.where(t >= sweep_s, end_freq, freq_env)

    phase = np.cumsum(freq_env) / float(sample_rate)
    frac = phase % 1.0
    tri = 4.0 * np.abs(frac - 0.5) - 1.0
    sine = np.sin(2.0 * np.pi * phase)

    # Crunchy triangle/sine core passed through 4-6 bit crusher + sample-rate decimation
    amp_env = np.exp(-t / 0.095) * np.minimum(1.0, t / 0.0012)
    fade_len = min(n, int(0.014 * sample_rate))
    if fade_len > 0:
        amp_env[-fade_len:] *= np.linspace(1.0, 0.0, fade_len)

    crunch_core = ((0.65 * tri + 0.35 * sine) * amp_env).astype(np.float32)
    crushed = bitcrush(crunch_core, bits=bits, decimate=decimate)
    # Keep tight clean sub-anchor below 90 Hz so bass drum hits hard on speakers
    sub_anchor = lowpass_filter(
        (sine * amp_env).astype(np.float32), 95.0, order=3, sample_rate=sample_rate
    )
    mixed = crushed * np.float32(0.72) + sub_anchor * np.float32(0.55)
    return (soft_clip(mixed, drive=1.9) * np.float32(0.95)).astype(np.float32)


def synth_glitch_snare_hat(
    duration: float = 0.14,
    style: str = "snare",
    stutter_rate_hz: float = 0.0,
    bits: int = 5,
    decimate: int = 3,
    sweep_hz: Optional[tuple[float, float]] = None,
    seed: int = 0x4E21,
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    """Synthesize LFSR 8-bit glitch snare or metallic hat with optional micro-stutters."""
    n = max(1, int(duration * sample_rate))
    t = np.arange(n, dtype=np.float64) / float(sample_rate)

    if style == "hat":
        noise = _lfsr_noise(n, step_samples=2, seed=seed)
        metal = (
            np.sign(np.sin(2.0 * np.pi * 620.0 * t))
            + np.sign(np.sin(2.0 * np.pi * 917.0 * t))
            + np.sign(np.sin(2.0 * np.pi * 1381.0 * t))
        ).astype(np.float32) / 3.0
        raw = 0.72 * noise + 0.28 * metal
        shaped = highpass_filter(raw, 4800.0, order=3, sample_rate=sample_rate)
        env = np.exp(-t / max(0.015, duration * 0.36)).astype(np.float32)
    else:
        noise = _lfsr_noise(n, step_samples=3, seed=seed)
        body_f = 225.0 * (1.0 + 0.9 * np.exp(-t / 0.010))
        body_phase = 2.0 * np.pi * np.cumsum(body_f) / float(sample_rate)
        body = (np.sign(np.sin(body_phase)) * np.exp(-t / 0.032)).astype(np.float32)
        if sweep_hz is not None:
            noise_filt = lowpass_sweep(
                noise, sweep_hz[0], sweep_hz[1], order=3, sample_rate=sample_rate
            )
            noise_filt = highpass_filter(noise_filt, 900.0, order=2, sample_rate=sample_rate)
        else:
            noise_filt = bandpass_filter(
                noise, 1100.0, 8200.0, order=2, sample_rate=sample_rate
            )
        shaped = 0.75 * noise_filt + 0.45 * body
        env = np.exp(-t / max(0.028, duration * 0.44)).astype(np.float32)

    # Optional 1/32nd or 1/64th bit-crushed micro-stutter re-triggering
    if stutter_rate_hz > 0.0:
        period = max(1, int(sample_rate / stutter_rate_hz))
        sub_pos = (np.arange(n) % period) / float(period)
        stutter_gate = np.exp(-sub_pos * 3.2).astype(np.float32)
        env = env * (0.20 + 0.80 * stutter_gate)

    attack = np.minimum(1.0, t / 0.0007).astype(np.float32)
    fade_len = min(n, int(0.006 * sample_rate))
    if fade_len > 0:
        env[-fade_len:] *= np.linspace(1.0, 0.0, fade_len, dtype=np.float32)

    crushed = bitcrush(shaped * env * attack, bits=bits, decimate=decimate)
    gain = 0.55 if style == "hat" else 0.80
    return (soft_clip(crushed, drive=1.6) * np.float32(gain)).astype(np.float32)


def synth_8bit_click(
    pitch_hz: float = 1100.0,
    duration: float = 0.045,
    bits: int = 5,
    decimate: int = 3,
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    """Synthesize a crisp bit-crushed chiptune wood/pulse tick for Risset layers."""
    n = max(1, int(duration * sample_rate))
    t = np.arange(n, dtype=np.float64) / float(sample_rate)
    f_env = pitch_hz * (1.0 + 0.85 * np.exp(-t / 0.004))
    phase = np.cumsum(f_env) / float(sample_rate)
    pulse = np.where((phase % 1.0) < 0.25, 1.0, -1.0)
    env = np.exp(-t / max(0.008, duration * 0.30)) * np.minimum(1.0, t / 0.0005)
    raw = (pulse * env).astype(np.float32)
    crushed = bitcrush(raw, bits=bits, decimate=decimate)
    return (crushed * np.float32(0.65)).astype(np.float32)


def synth_pwm_bass(
    freq: float,
    duration: float,
    cutoff_hz: float = 950.0,
    resonance: float = 0.42,
    pulse_width: float = 0.32,
    slide_to_freq: Optional[float] = None,
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    """Synthesize a heavy PWM square/saw + sub bass through a resonant low-pass filter."""
    n = max(1, int(duration * sample_rate))
    t = np.arange(n, dtype=np.float64) / float(sample_rate)

    if slide_to_freq is not None and abs(slide_to_freq - freq) > 0.1:
        prog = np.clip((t - duration * 0.30) / max(0.025, duration * 0.50), 0.0, 1.0)
        f_curve = freq * ((slide_to_freq / freq) ** prog)
    else:
        f_curve = np.full(n, float(freq), dtype=np.float64)

    phase = np.cumsum(f_curve) / float(sample_rate)
    frac = phase % 1.0

    # Animated PWM square + gritty saw + clean sub sine
    pw = float(np.clip(pulse_width, 0.12, 0.5)) + 0.06 * np.sin(2.0 * np.pi * 2.2 * t)
    pwm_sq = np.where(frac < pw, 1.0, -1.0)
    saw = 2.0 * frac - 1.0
    sub = np.sin(2.0 * np.pi * phase)

    upper = (0.55 * pwm_sq + 0.45 * saw).astype(np.float32)
    filt_upper = resonant_lowpass(
        upper, cutoff_hz=cutoff_hz, resonance=resonance, sample_rate=sample_rate
    )
    # Bright transient pluck on note onset
    bright = bandpass_filter(upper, 400.0, 2600.0, order=2, sample_rate=sample_rate)
    pluck_env = np.exp(-t / 0.038).astype(np.float32)

    amp = adsr_envelope(
        n,
        attack_s=0.004,
        decay_s=min(0.11, duration * 0.35),
        sustain=0.72,
        release_s=min(0.035, duration * 0.20),
        sample_rate=sample_rate,
    )
    combined = (
        sub.astype(np.float32) * 0.62
        + filt_upper * 0.58
        + bright * pluck_env * 0.24
    ) * amp
    return (soft_clip(combined, drive=1.85) * np.float32(0.88)).astype(np.float32)


def synth_chip_lead(
    freq: float,
    duration: float,
    slide_from_freq: Optional[float] = None,
    vibrato_hz: float = 5.6,
    vibrato_depth: float = 0.0085,
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    """Layer 1 Lead Synth: 25% pulse + triangle sub-oscillator with vibrato & portamento."""
    n = max(1, int(duration * sample_rate))
    t = np.arange(n, dtype=np.float64) / float(sample_rate)

    if slide_from_freq is not None and abs(slide_from_freq - freq) > 0.1:
        glide_s = min(0.075, duration * 0.32)
        prog = np.clip(t / max(0.008, glide_s), 0.0, 1.0)
        base_f = slide_from_freq * ((freq / slide_from_freq) ** prog)
    else:
        base_f = np.full(n, float(freq), dtype=np.float64)

    # Delayed expressive vibrato
    vib_onset = np.clip((t - 0.07) / 0.14, 0.0, 1.0)
    vib = 1.0 + vibrato_depth * vib_onset * np.sin(2.0 * np.pi * vibrato_hz * t)
    f_inst = base_f * vib

    phase = np.cumsum(f_inst) / float(sample_rate)
    pulse25 = np.where((phase % 1.0) < 0.25, 1.0, -1.0)
    # Slightly detuned companion pulse for analog/chip warmth
    phase2 = np.cumsum(f_inst * 1.0035) / float(sample_rate)
    pulse25_b = np.where((phase2 % 1.0) < 0.25, 1.0, -1.0)
    # Octave-down triangle sub-oscillator
    sub_frac = (0.5 * phase) % 1.0
    tri_sub = 4.0 * np.abs(sub_frac - 0.5) - 1.0

    raw = (0.52 * pulse25 + 0.28 * pulse25_b + 0.34 * tri_sub).astype(np.float32)
    warmed = lowpass_filter(raw, min(6800.0, max(2400.0, freq * 7.5)), order=2, sample_rate=sample_rate)

    env = adsr_envelope(
        n,
        attack_s=0.008,
        decay_s=min(0.10, duration * 0.30),
        sustain=0.70,
        release_s=min(0.055, duration * 0.25),
        sample_rate=sample_rate,
    )
    return (soft_clip(warmed * env, drive=1.45) * np.float32(0.70)).astype(np.float32)


def synth_pluck_counter(
    freq: float,
    duration: float = 0.22,
    fm_ratio: float = 2.0,
    fm_index: float = 3.2,
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    """Layer 2 Counter-Melody Pluck: bell-like FM + bandpass square pluck."""
    n = max(1, int(duration * sample_rate))
    t = np.arange(n, dtype=np.float64) / float(sample_rate)

    # 2-operator bell FM with snappy modulation index decay
    mod_env = fm_index * np.exp(-t / 0.042)
    modulator = np.sin(2.0 * np.pi * (freq * fm_ratio) * t)
    fm_bell = np.sin(2.0 * np.pi * freq * t + mod_env * modulator)

    # Bandpass-filtered square transient for chiptune sparkle
    sq = np.sign(np.sin(2.0 * np.pi * freq * t)).astype(np.float32)
    sq_bp = biquad_bandpass(
        sq, center_hz=min(4800.0, max(600.0, freq * 2.2)), q_factor=2.2, sample_rate=sample_rate
    )

    amp = (0.55 * np.exp(-t / 0.032) + 0.45 * np.exp(-t / max(0.065, duration * 0.45)))
    amp *= np.minimum(1.0, t / 0.001)
    fade_len = min(n, int(0.010 * sample_rate))
    if fade_len > 0:
        amp[-fade_len:] *= np.linspace(1.0, 0.0, fade_len)

    combined = (0.68 * fm_bell.astype(np.float32) + 0.38 * sq_bp) * amp.astype(np.float32)
    return (soft_clip(combined, drive=1.3) * np.float32(0.72)).astype(np.float32)


def synth_harmony_pad(
    chord_freqs: tuple[float, ...] | list[float],
    duration: float,
    cutoff_hz: float = 1900.0,
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    """Layer 3 Harmonic Pad: warm detuned saw/PWM chord bed with stereo chorus/phaser."""
    n = max(1, int(duration * sample_rate))
    t = np.arange(n, dtype=np.float64) / float(sample_rate)
    stereo = make_stereo_buffer(n)

    if not chord_freqs:
        return stereo

    num_notes = len(chord_freqs)
    per_voice_gain = 0.42 / math.sqrt(float(num_notes))

    for idx, freq in enumerate(chord_freqs):
        base_pan = -0.45 + 0.90 * (idx / max(1.0, float(num_notes - 1)))
        for detune, pan_off in ((0.996, -0.18), (1.004, 0.18)):
            f = float(freq) * detune
            frac = (f * t) % 1.0
            saw = 2.0 * frac - 1.0
            pw = 0.5 + 0.22 * np.sin(2.0 * np.pi * (0.22 + 0.05 * idx) * t + idx)
            pwm = np.where(frac < pw, 1.0, -1.0)
            voice = (0.55 * saw + 0.45 * pwm).astype(np.float32)
            mix_into(stereo, voice, 0, gain=per_voice_gain * 0.55, pan=base_pan + pan_off)

    filtered = resonant_lowpass(
        stereo, cutoff_hz=cutoff_hz, resonance=0.22, sample_rate=sample_rate
    )
    chorused = stereo_chorus_phaser(
        filtered, rate_hz=0.26, depth_ms=3.8, mix=0.52, sample_rate=sample_rate
    )

    env = adsr_envelope(
        n,
        attack_s=min(0.45, duration * 0.22),
        decay_s=min(0.55, duration * 0.22),
        sustain=0.80,
        release_s=min(0.65, duration * 0.25),
        sample_rate=sample_rate,
    )
    return (chorused * env[:, np.newaxis] * np.float32(0.72)).astype(np.float32)


# ---------------------------------------------------------------------------
# Dark / Unsettling Synth Voices (Tape-Warble Lead, Metallic Stabs, Drone Pad)
# ---------------------------------------------------------------------------


def synth_dark_warble_lead(
    freq: float,
    duration: float,
    bend_semitones: float = 0.0,
    warble_hz: float = 1.35,
    warble_depth: float = 0.011,
    cutoff_hz: float = 1650.0,
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    """Dark pulse/triangle lead with slow tape-warble LFO, slow attack, & downward bend."""
    n = max(1, int(duration * sample_rate))
    t = np.arange(n, dtype=np.float64) / float(sample_rate)

    drift = (
        0.65 * np.sin(2.0 * np.pi * warble_hz * t + 0.4)
        + 0.35 * np.sin(2.0 * np.pi * (warble_hz * 0.41) * t + 1.9)
    )
    f_curve = freq * (1.0 + warble_depth * drift)

    if abs(bend_semitones) > 1e-4:
        bend_start = duration * 0.55
        bend_span = max(0.05, duration * 0.45)
        prog = np.clip((t - bend_start) / bend_span, 0.0, 1.0)
        f_curve = f_curve * (2.0 ** ((bend_semitones * (prog * prog)) / 12.0))

    phase = np.cumsum(f_curve) / float(sample_rate)
    frac = phase % 1.0
    pulse = np.where(frac < 0.38, 1.0, -1.0)
    tri = 4.0 * np.abs(frac - 0.5) - 1.0
    phase2 = np.cumsum(f_curve * 0.9965) / float(sample_rate)
    tri2 = 4.0 * np.abs((phase2 % 1.0) - 0.5) - 1.0

    raw = (0.40 * pulse + 0.38 * tri + 0.22 * tri2).astype(np.float32)
    filtered = lowpass_sweep(
        raw,
        start_hz=min(2400.0, cutoff_hz * 1.25),
        end_hz=max(320.0, cutoff_hz * 0.55),
        order=3,
        sample_rate=sample_rate,
    )

    env = adsr_envelope(
        n,
        attack_s=min(0.24, duration * 0.22),
        decay_s=min(0.30, duration * 0.22),
        sustain=0.68,
        release_s=min(0.32, duration * 0.28),
        sample_rate=sample_rate,
    )
    return (soft_clip(filtered * env, drive=1.35) * np.float32(0.64)).astype(np.float32)


def synth_eerie_stab(
    freqs: float | tuple[float, ...] | list[float],
    duration: float = 0.42,
    fm_ratio: float = 2.73,
    fm_index: float = 4.2,
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    """Hollow metallic FM + bandpass square stab for dissonant dyads."""
    freq_list = [float(freqs)] if isinstance(freqs, (int, float)) else [float(f) for f in freqs]
    n = max(1, int(duration * sample_rate))
    t = np.arange(n, dtype=np.float64) / float(sample_rate)
    stereo = make_stereo_buffer(n)

    if not freq_list:
        return stereo

    norm = 1.0 / math.sqrt(float(len(freq_list)))
    for idx, f in enumerate(freq_list):
        mod_env = fm_index * np.exp(-t / max(0.05, duration * 0.25))
        fm_sig = np.sin(
            2.0 * np.pi * f * t + mod_env * np.sin(2.0 * np.pi * (f * fm_ratio) * t)
        )
        sq = np.sign(np.sin(2.0 * np.pi * f * t)).astype(np.float32)
        sq_bp = biquad_bandpass(
            sq,
            center_hz=min(3600.0, max(450.0, f * 1.95)),
            q_factor=3.8,
            sample_rate=sample_rate,
        )
        amp = (
            (0.45 * np.exp(-t / 0.045) + 0.55 * np.exp(-t / max(0.09, duration * 0.42)))
            * np.minimum(1.0, t / 0.004)
        )
        fade_len = min(n, int(0.015 * sample_rate))
        if fade_len > 0:
            amp[-fade_len:] *= np.linspace(1.0, 0.0, fade_len)

        voice = (
            (0.62 * fm_sig.astype(np.float32) + 0.44 * sq_bp)
            * amp.astype(np.float32)
            * np.float32(norm)
        )
        pan = 0.0 if len(freq_list) == 1 else (-0.38 if idx % 2 == 0 else 0.38)
        mix_into(stereo, voice, 0, gain=0.68, pan=pan)

    return soft_clip(stereo, drive=1.4)


def synth_dark_drone_pad(
    chord_freqs: tuple[float, ...] | list[float],
    duration: float,
    start_cutoff_hz: float = 360.0,
    end_cutoff_hz: float = 820.0,
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    """Brooding low-passed sub-atmospheric drone/pad with slow filter modulation."""
    n = max(1, int(duration * sample_rate))
    t = np.arange(n, dtype=np.float64) / float(sample_rate)
    stereo = make_stereo_buffer(n)

    if not chord_freqs:
        return stereo

    num_notes = len(chord_freqs)
    per_voice = 0.42 / math.sqrt(float(num_notes))

    for idx, freq in enumerate(chord_freqs):
        base_pan = -0.40 + 0.80 * (idx / max(1.0, float(num_notes - 1)))
        for detune, pan_off in ((0.994, -0.15), (1.006, 0.15)):
            f_inst = float(freq) * detune * (
                1.0 + 0.003 * np.sin(2.0 * np.pi * (0.14 + 0.03 * idx) * t)
            )
            phase = np.cumsum(f_inst) / float(sample_rate)
            frac = phase % 1.0
            saw = 2.0 * frac - 1.0
            tri = 4.0 * np.abs(frac - 0.5) - 1.0
            voice = (0.48 * saw + 0.52 * tri).astype(np.float32)
            mix_into(stereo, voice, 0, gain=per_voice * 0.52, pan=base_pan + pan_off)

    swept = lowpass_sweep(
        stereo,
        start_hz=start_cutoff_hz,
        end_hz=end_cutoff_hz,
        order=4,
        sample_rate=sample_rate,
    )
    chorused = stereo_chorus_phaser(
        swept, rate_hz=0.14, depth_ms=4.5, base_delay_ms=11.0, mix=0.42, sample_rate=sample_rate
    )

    env = adsr_envelope(
        n,
        attack_s=min(1.6, duration * 0.24),
        decay_s=min(1.4, duration * 0.20),
        sustain=0.78,
        release_s=min(2.0, duration * 0.28),
        sample_rate=sample_rate,
    )
    return (chorused * env[:, np.newaxis] * np.float32(0.68)).astype(np.float32)


# ---------------------------------------------------------------------------
# Wistful / Warm Minor Synth Voices (Gentle Lead, Soft Bell Pluck, Warm Pad)
# ---------------------------------------------------------------------------


def synth_wistful_lead(
    freq: float,
    duration: float,
    slide_from_freq: Optional[float] = None,
    vibrato_hz: float = 4.8,
    vibrato_depth: float = 0.0055,
    cutoff_hz: float = 1800.0,
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    """Warm, wistful lead: soft triangle + filtered pulse, 40 ms attack & subtle vibrato."""
    n = max(1, int(duration * sample_rate))
    t = np.arange(n, dtype=np.float64) / float(sample_rate)

    if slide_from_freq is not None and abs(slide_from_freq - freq) > 0.1:
        glide_s = min(0.065, duration * 0.22)
        prog = np.clip(t / max(0.01, glide_s), 0.0, 1.0)
        base_f = slide_from_freq * ((freq / slide_from_freq) ** prog)
    else:
        base_f = np.full(n, float(freq), dtype=np.float64)

    # Gentle delayed pitch vibrato
    vib_onset = np.clip((t - 0.10) / 0.18, 0.0, 1.0)
    f_inst = base_f * (1.0 + vibrato_depth * vib_onset * np.sin(2.0 * np.pi * vibrato_hz * t))

    phase = np.cumsum(f_inst) / float(sample_rate)
    frac = phase % 1.0
    tri = 4.0 * np.abs(frac - 0.5) - 1.0
    pulse = np.where(frac < 0.34, 1.0, -1.0)
    phase2 = np.cumsum(f_inst * 1.0025) / float(sample_rate)
    tri2 = 4.0 * np.abs((phase2 % 1.0) - 0.5) - 1.0

    raw = (0.48 * tri + 0.30 * pulse + 0.22 * tri2).astype(np.float32)
    warm = lowpass_filter(raw, cutoff_hz=cutoff_hz, order=3, sample_rate=sample_rate)

    env = adsr_envelope(
        n,
        attack_s=min(0.040, duration * 0.20),
        decay_s=min(0.18, duration * 0.28),
        sustain=0.72,
        release_s=min(0.14, duration * 0.28),
        sample_rate=sample_rate,
    )
    return (soft_clip(warm * env, drive=1.2) * np.float32(0.76)).astype(np.float32)


def synth_soft_bell_pluck(
    freq: float,
    duration: float = 0.38,
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    """Gentle, muted sine/bell pluck for sparse consonant fifths & thirds."""
    n = max(1, int(duration * sample_rate))
    t = np.arange(n, dtype=np.float64) / float(sample_rate)

    mod = 0.85 * np.exp(-t / 0.035) * np.sin(2.0 * np.pi * (freq * 2.0) * t)
    bell = (
        0.72 * np.sin(2.0 * np.pi * freq * t + mod)
        + 0.20 * np.sin(2.0 * np.pi * (freq * 2.0) * t) * np.exp(-t / 0.055)
        + 0.08 * np.sin(2.0 * np.pi * (freq * 3.0) * t) * np.exp(-t / 0.025)
    )

    env = (
        (0.45 * np.exp(-t / 0.055) + 0.55 * np.exp(-t / max(0.09, duration * 0.45)))
        * np.minimum(1.0, t / 0.008)
    )
    fade_len = min(n, int(0.015 * sample_rate))
    if fade_len > 0:
        env[-fade_len:] *= np.linspace(1.0, 0.0, fade_len)

    warm = lowpass_filter((bell * env).astype(np.float32), 2600.0, order=2, sample_rate=sample_rate)
    return (warm * np.float32(0.66)).astype(np.float32)


def synth_warm_minor_pad(
    chord_freqs: tuple[float, ...] | list[float],
    duration: float,
    start_cutoff_hz: float = 550.0,
    end_cutoff_hz: float = 1350.0,
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    """Warm, lush minor 7th / sus4 chord pad with slow low-pass sweep & soft chorus."""
    n = max(1, int(duration * sample_rate))
    t = np.arange(n, dtype=np.float64) / float(sample_rate)
    stereo = make_stereo_buffer(n)

    if not chord_freqs:
        return stereo

    num_notes = len(chord_freqs)
    per_voice = 0.46 / math.sqrt(float(num_notes))

    for idx, freq in enumerate(chord_freqs):
        base_pan = -0.42 + 0.84 * (idx / max(1.0, float(num_notes - 1)))
        for detune, pan_off in ((0.9965, -0.14), (1.0035, 0.14)):
            f = float(freq) * detune
            frac = (f * t) % 1.0
            saw = 2.0 * frac - 1.0
            tri = 4.0 * np.abs(frac - 0.5) - 1.0
            voice = (0.38 * saw + 0.62 * tri).astype(np.float32)
            mix_into(stereo, voice, 0, gain=per_voice * 0.55, pan=base_pan + pan_off)

    swept = lowpass_sweep(
        stereo,
        start_hz=start_cutoff_hz,
        end_hz=end_cutoff_hz,
        order=3,
        sample_rate=sample_rate,
    )
    chorused = stereo_chorus_phaser(
        swept, rate_hz=0.22, depth_ms=3.2, base_delay_ms=9.0, mix=0.38, sample_rate=sample_rate
    )

    env = adsr_envelope(
        n,
        attack_s=min(0.45, duration * 0.22),
        decay_s=min(0.40, duration * 0.20),
        sustain=0.80,
        release_s=min(0.55, duration * 0.26),
        sample_rate=sample_rate,
    )
    return (chorused * env[:, np.newaxis] * np.float32(0.75)).astype(np.float32)


def synth_warm_sub_bass(
    freq: float,
    duration: float,
    cutoff_hz: float = 480.0,
    slide_to_freq: Optional[float] = None,
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    """Warm sub/mid minor bass with clean low weight and gentle saturation (no harsh buzz)."""
    n = max(1, int(duration * sample_rate))
    t = np.arange(n, dtype=np.float64) / float(sample_rate)

    if slide_to_freq is not None and abs(slide_to_freq - freq) > 0.1:
        prog = np.clip((t - duration * 0.35) / max(0.03, duration * 0.48), 0.0, 1.0)
        f_curve = freq * ((slide_to_freq / freq) ** prog)
    else:
        f_curve = np.full(n, float(freq), dtype=np.float64)

    phase = np.cumsum(f_curve) / float(sample_rate)
    frac = phase % 1.0

    # Deep sine fundamental + warm 2nd harmonic + gentle triangle body (helps Bb0 translate)
    sub_sine = np.sin(2.0 * np.pi * phase)
    warm_oct = np.sin(4.0 * np.pi * phase)
    tri = 4.0 * np.abs(frac - 0.5) - 1.0
    body = (0.58 * sub_sine + 0.26 * warm_oct + 0.16 * tri).astype(np.float32)

    filtered = lowpass_filter(body, cutoff_hz=cutoff_hz, order=3, sample_rate=sample_rate)
    env = adsr_envelope(
        n,
        attack_s=0.008,
        decay_s=min(0.14, duration * 0.30),
        sustain=0.78,
        release_s=min(0.05, duration * 0.22),
        sample_rate=sample_rate,
    )
    return (soft_clip(filtered * env, drive=1.35) * np.float32(0.92)).astype(np.float32)


# ---------------------------------------------------------------------------
# Live-Looper Knob-Turn Automation FX (HPF Sweep, Stereo Reverb Swell, Drive Ramp)
# ---------------------------------------------------------------------------


def highpass_sweep(
    audio: np.ndarray,
    cutoff_curve: np.ndarray,
    order: int = 3,
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    """Apply a time-varying Butterworth high-pass filter following cutoff_curve (Hz per sample)."""
    arr = np.asarray(audio, dtype=np.float32)
    n = arr.shape[0]
    if n == 0:
        return arr.copy()

    nyquist = 0.5 * sample_rate
    cutoffs = np.clip(np.asarray(cutoff_curve, dtype=np.float64), 25.0, nyquist * 0.92)
    if cutoffs.shape[0] != n:
        cutoffs = np.interp(
            np.linspace(0.0, 1.0, n),
            np.linspace(0.0, 1.0, cutoffs.shape[0]),
            cutoffs,
        )

    if scipy_signal is not None:
        chunk_size = 512
        out = np.empty_like(arr, dtype=np.float32)
        num_chunks = max(1, (n + chunk_size - 1) // chunk_size)
        zi = None
        for idx in range(num_chunks):
            s0 = idx * chunk_size
            s1 = min(n, s0 + chunk_size)
            fc = float(cutoffs[(s0 + s1) // 2])
            sos = scipy_signal.butter(order, fc / nyquist, btype="high", output="sos")
            if zi is None:
                if arr.ndim == 2:
                    zi = np.zeros((sos.shape[0], 2, arr.shape[1]), dtype=np.float64)
                else:
                    zi = np.zeros((sos.shape[0], 2), dtype=np.float64)
            filtered, zi = scipy_signal.sosfilt(sos, arr[s0:s1], axis=0, zi=zi)
            out[s0:s1] = filtered.astype(np.float32)
        return out

    # Vectorized 50% overlap-add Hann-windowed FFT high-pass sweep (click-free)
    frame_size = 2048 if n >= 4096 else 512
    hop = frame_size // 2
    n_fft = frame_size * 2
    window = (
        0.5 * (1.0 - np.cos(2.0 * np.pi * np.arange(frame_size) / float(frame_size)))
    ).astype(np.float64)
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / float(sample_rate))

    pad_left = hop
    pad_right = frame_size
    if arr.ndim == 1:
        padded = np.pad(arr.astype(np.float64), (pad_left, pad_right))
        out_acc = np.zeros(padded.shape[0] + frame_size, dtype=np.float64)
    else:
        padded = np.pad(arr.astype(np.float64), ((pad_left, pad_right), (0, 0)))
        out_acc = np.zeros((padded.shape[0] + frame_size, arr.shape[1]), dtype=np.float64)

    num_frames = (padded.shape[0] - frame_size) // hop + 1
    for frame_idx in range(num_frames):
        pos = frame_idx * hop
        center = int(np.clip(pos + hop - pad_left, 0, n - 1))
        fc = float(cutoffs[center])
        h_resp = _butter_freq_response(freqs, fc, order, "high", sample_rate)

        if arr.ndim == 1:
            chunk = padded[pos : pos + frame_size] * window
            filt = np.fft.irfft(np.fft.rfft(chunk, n=n_fft) * h_resp, n=n_fft)
            out_acc[pos : pos + n_fft] += filt
        else:
            chunk = padded[pos : pos + frame_size] * window[:, np.newaxis]
            filt = np.fft.irfft(
                np.fft.rfft(chunk, n=n_fft, axis=0) * h_resp[:, np.newaxis],
                n=n_fft,
                axis=0,
            )
            out_acc[pos : pos + n_fft] += filt

    return out_acc[pad_left : pad_left + n].astype(np.float32)


def _schroeder_reverb_channel(
    mono: np.ndarray,
    comb_delays_ms: tuple[float, ...],
    allpass_delays_ms: tuple[float, ...],
    feedback: float,
    damp: float,
    sample_rate: int,
) -> np.ndarray:
    """Apply parallel low-pass-damped comb bank + series allpass diffusers via exact FFT."""
    n = mono.shape[0]
    if n == 0:
        return mono.astype(np.float32)

    # Zero-pad enough for ~3.5 s natural reverb tail without circular wrap-around
    tail_pad = int(3.5 * sample_rate)
    n_fft = 1 << int(math.ceil(math.log2(n + tail_pad)))
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / float(sample_rate))
    omega = 2.0 * np.pi * freqs / float(sample_rate)
    z_inv = np.exp(-1j * omega)

    # 1-pole low-pass damping inside comb feedback loops
    d = float(np.clip(damp, 0.05, 0.85))
    h_damp = (1.0 - d) / (1.0 - d * z_inv)

    # 4 parallel damped comb filters
    h_comb_sum = np.zeros_like(z_inv, dtype=np.complex128)
    g_comb = float(np.clip(feedback, 0.2, 0.88))
    for delay_ms in comb_delays_ms:
        d_samp = max(16, int(round(delay_ms * 0.001 * sample_rate)))
        z_d = np.exp(-1j * omega * d_samp)
        h_comb_sum += 1.0 / (1.0 - g_comb * h_damp * z_d)
    h_total = h_comb_sum / float(len(comb_delays_ms))

    # 2 series Schroeder allpass diffusers (unity magnitude, lush phase dispersion)
    g_ap = 0.62
    for ap_ms in allpass_delays_ms:
        d_ap = max(8, int(round(ap_ms * 0.001 * sample_rate)))
        z_ap = np.exp(-1j * omega * d_ap)
        h_total *= (-g_ap + z_ap) / (1.0 - g_ap * z_ap)

    spec = np.fft.rfft(mono.astype(np.float64), n=n_fft)
    wet = np.fft.irfft(spec * h_total, n=n_fft)[:n]
    return wet.astype(np.float32)


def stereo_reverb_swell(
    audio: np.ndarray,
    wet_curve: np.ndarray | float = 0.25,
    feedback: float = 0.80,
    damp: float = 0.42,
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    """Lush stereo parallel-comb + allpass reverb with continuous wet/dry knob automation."""
    stereo = to_stereo(audio) if audio.ndim == 1 else np.asarray(audio, dtype=np.float32)
    n = stereo.shape[0]
    if n == 0:
        return stereo.copy()

    # Cross-fed stereo input with slightly offset mutually prime L/R comb & allpass times
    feed_l = 0.72 * stereo[:, 0] + 0.28 * stereo[:, 1]
    feed_r = 0.72 * stereo[:, 1] + 0.28 * stereo[:, 0]

    wet_l = _schroeder_reverb_channel(
        feed_l,
        comb_delays_ms=(29.7, 37.1, 41.1, 43.7),
        allpass_delays_ms=(5.0, 1.7),
        feedback=feedback,
        damp=damp,
        sample_rate=sample_rate,
    )
    wet_r = _schroeder_reverb_channel(
        feed_r,
        comb_delays_ms=(31.3, 38.9, 42.7, 45.7),
        allpass_delays_ms=(5.4, 1.9),
        feedback=feedback,
        damp=damp,
        sample_rate=sample_rate,
    )

    wet = np.stack((wet_l, wet_r), axis=1)
    # Remove sub-rumble below 140 Hz from reverb tail so low-end stays tight
    wet = highpass_filter(wet, 140.0, order=2, sample_rate=sample_rate)
    # Normalize wet bus energy gently to prevent build-up clipping on high wet swells
    dry_rms = float(np.sqrt(np.mean(stereo * stereo) + 1e-9))
    wet_rms = float(np.sqrt(np.mean(wet * wet) + 1e-9))
    if wet_rms > 1e-5 and dry_rms > 1e-5:
        wet *= np.float32(min(1.0, (dry_rms / wet_rms) * 0.92))

    if isinstance(wet_curve, (int, float)):
        w = np.full(n, float(np.clip(wet_curve, 0.0, 1.0)), dtype=np.float32)
    else:
        w_arr = np.clip(np.asarray(wet_curve, dtype=np.float32), 0.0, 1.0)
        if w_arr.shape[0] != n:
            w = np.interp(
                np.linspace(0.0, 1.0, n),
                np.linspace(0.0, 1.0, w_arr.shape[0]),
                w_arr,
            ).astype(np.float32)
        else:
            w = w_arr

    # Equal-power-like dry/wet blend for smooth headroom during large ambient swells
    dry_gain = np.sqrt(np.clip(1.0 - 0.55 * w, 0.15, 1.0)).astype(np.float32)
    wet_gain = w
    out = stereo * dry_gain[:, np.newaxis] + wet * wet_gain[:, np.newaxis]
    return out.astype(np.float32)


def drive_ramp(
    audio: np.ndarray,
    drive_curve: np.ndarray,
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    """Continuously ramp tanh saturation drive with automatic RMS gain compensation."""
    arr = np.asarray(audio, dtype=np.float32)
    n = arr.shape[0]
    if n == 0:
        return arr.copy()

    drives = np.clip(np.asarray(drive_curve, dtype=np.float32), 0.5, 6.0)
    if drives.shape[0] != n:
        drives = np.interp(
            np.linspace(0.0, 1.0, n),
            np.linspace(0.0, 1.0, drives.shape[0]),
            drives,
        ).astype(np.float32)

    d_col = drives[:, np.newaxis] if arr.ndim == 2 else drives
    driven = np.tanh(arr * d_col) / np.tanh(d_col)

    # Smooth block-wise RMS auto-gain compensation so perceived loudness stays controlled
    # while warm harmonic grit rises smoothly across the drive ramp
    block = max(128, int(0.025 * sample_rate))
    num_blocks = max(1, (n + block - 1) // block)
    comp_blocks = np.ones(num_blocks, dtype=np.float32)
    for b_idx in range(num_blocks):
        s0 = b_idx * block
        s1 = min(n, s0 + block)
        rms_in = float(np.sqrt(np.mean(arr[s0:s1] * arr[s0:s1]) + 1e-10))
        rms_out = float(np.sqrt(np.mean(driven[s0:s1] * driven[s0:s1]) + 1e-10))
        if rms_in > 1e-4 and rms_out > 1e-4:
            # Allow a gentle +1.2 dB warmth lift at peak drive while keeping headroom clean
            d_mid = float(drives[(s0 + s1) // 2])
            presence_lift = 1.0 + 0.06 * max(0.0, d_mid - 1.0)
            comp_blocks[b_idx] = min(1.15, (rms_in / rms_out) * presence_lift)

    # Smooth the compensation curve across sample indices to prevent zipper noise
    centers = np.linspace(0.0, float(n - 1), num_blocks)
    comp_curve = np.interp(np.arange(n, dtype=np.float64), centers, comp_blocks).astype(np.float32)
    comp_col = comp_curve[:, np.newaxis] if arr.ndim == 2 else comp_curve
    return (driven * comp_col).astype(np.float32)


# ---------------------------------------------------------------------------
# Chill Electronic DSP: Sub-Driven Soft Clip, Chorus, Tape Wobble, Dotted Delay, 12-Bit
# ---------------------------------------------------------------------------


def bus_soft_clip(
    sub_bass: np.ndarray,
    mids_and_highs: np.ndarray,
    sub_gain: float = 1.2,
    mid_gain: float = 0.4,
    drive: float | np.ndarray = 1.5,
) -> np.ndarray:
    """Sum sub-bass with mid/high layers and push into tanh soft-clipping saturation."""
    sub = to_stereo(sub_bass) if sub_bass.ndim == 1 else np.asarray(sub_bass, dtype=np.float32)
    mids = (
        to_stereo(mids_and_highs)
        if mids_and_highs.ndim == 1
        else np.asarray(mids_and_highs, dtype=np.float32)
    )
    n = min(sub.shape[0], mids.shape[0])
    combined = (
        sub[:n] * np.float32(sub_gain) + mids[:n] * np.float32(mid_gain)
    ).astype(np.float32)

    if isinstance(drive, np.ndarray):
        d_arr = np.clip(np.asarray(drive, dtype=np.float32), 0.1, 6.0)
        if d_arr.shape[0] != n:
            d_arr = np.interp(
                np.linspace(0.0, 1.0, n),
                np.linspace(0.0, 1.0, d_arr.shape[0]),
                d_arr,
            ).astype(np.float32)
        d_col = d_arr[:, np.newaxis]
        return (np.tanh(combined * d_col) / np.tanh(d_col)).astype(np.float32)

    safe_drive = max(0.1, float(drive))
    return (np.tanh(combined * np.float32(safe_drive)) / np.float32(math.tanh(safe_drive))).astype(
        np.float32
    )


def effect_stereo_chorus(
    audio: np.ndarray,
    rate: float = 0.6,
    depth_ms: float = 3.5,
    mix: float = 0.45,
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    """Modulated dual-tap stereo delay chorus for lush, wide pads and electric piano."""
    stereo = to_stereo(audio) if audio.ndim == 1 else np.asarray(audio, dtype=np.float32)
    n = stereo.shape[0]
    if n == 0 or mix <= 0.0:
        return stereo.copy()

    t = np.arange(n, dtype=np.float64) / float(sample_rate)
    idx_base = np.arange(n, dtype=np.float64)
    depth_s = float(depth_ms) * 0.001 * sample_rate

    # Dual taps per channel with quadrature LFO phases for rich width without comb resonance
    tap1_base = 0.0075 * sample_rate
    tap2_base = 0.0135 * sample_rate

    lfo_l1 = np.sin(2.0 * np.pi * rate * t)
    lfo_l2 = np.sin(2.0 * np.pi * (rate * 1.17) * t + 1.57)
    lfo_r1 = np.cos(2.0 * np.pi * rate * t)
    lfo_r2 = np.cos(2.0 * np.pi * (rate * 1.17) * t + 1.57)

    wet = make_stereo_buffer(n)
    for ch, (m1, m2) in enumerate(((lfo_l1, lfo_l2), (lfo_r1, lfo_r2))):
        src = stereo[:, ch].astype(np.float64)
        d1 = np.clip(idx_base - (tap1_base + depth_s * m1), 0.0, float(n - 1))
        d2 = np.clip(idx_base - (tap2_base + depth_s * 0.78 * m2), 0.0, float(n - 1))
        wet[:, ch] = (0.55 * np.interp(d1, idx_base, src) + 0.45 * np.interp(d2, idx_base, src)).astype(
            np.float32
        )

    m = float(np.clip(mix, 0.0, 1.0))
    dry_g = math.sqrt(max(0.15, 1.0 - 0.45 * m))
    return (stereo * np.float32(dry_g) + wet * np.float32(m)).astype(np.float32)


def effect_tape_wobble(
    audio: np.ndarray,
    wow_rate: float = 0.45,
    wow_depth: float = 0.002,
    flutter_rate: float = 5.5,
    flutter_depth: float = 0.0006,
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    """Continuous fractional-delay pitch drift simulating warm analog tape wow & flutter."""
    arr = np.asarray(audio, dtype=np.float32)
    n = arr.shape[0]
    if n == 0:
        return arr.copy()

    t = np.arange(n, dtype=np.float64) / float(sample_rate)
    idx_base = np.arange(n, dtype=np.float64)

    # Integral of instantaneous pitch deviation yields exact fractional delay modulation
    wow_amp_s = float(wow_depth) / max(1e-4, 2.0 * math.pi * float(wow_rate))
    flut_amp_s = float(flutter_depth) / max(1e-4, 2.0 * math.pi * float(flutter_rate))
    delay_s = (
        0.003
        + wow_amp_s * (1.0 - np.cos(2.0 * np.pi * wow_rate * t))
        + flut_amp_s * (1.0 - np.cos(2.0 * np.pi * flutter_rate * t + 0.6))
    )
    read_pos = np.clip(idx_base - delay_s * float(sample_rate), 0.0, float(n - 1))

    if arr.ndim == 1:
        return np.interp(read_pos, idx_base, arr.astype(np.float64)).astype(np.float32)

    out = make_stereo_buffer(n)
    for ch in range(arr.shape[1]):
        # Subtle stereo azimuth offset (~0.25 ms) adds natural analog tape width
        ch_read = np.clip(read_pos - (ch * 0.00025 * sample_rate), 0.0, float(n - 1))
        out[:, ch] = np.interp(ch_read, idx_base, arr[:, ch].astype(np.float64)).astype(np.float32)
    return out


def effect_dotted_delay(
    audio: np.ndarray,
    bpm: float,
    mix: float = 0.3,
    feedback: float = 0.42,
    cutoff_hz: float = 2200.0,
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    """Stereo dotted-eighth (3/16 note) echo with progressive low-pass filtered tails."""
    stereo = to_stereo(audio) if audio.ndim == 1 else np.asarray(audio, dtype=np.float32)
    n = stereo.shape[0]
    if n == 0 or mix <= 0.0:
        return stereo.copy()

    delay_samples = max(1, int(round((sample_rate * 60.0 / float(bpm)) * 0.75)))
    wet = make_stereo_buffer(n)
    fb = float(np.clip(feedback, 0.0, 0.85))
    cur_sig = lowpass_filter(stereo, cutoff_hz=cutoff_hz, order=2, sample_rate=sample_rate)
    cur_gain = fb

    for tap_idx in range(1, 9):
        offset = tap_idx * delay_samples
        if offset >= n or cur_gain < 0.01:
            break
        # Ping-pong swap L/R on alternating dotted-eighth taps
        if tap_idx % 2 == 1:
            wet[offset:, 0] += cur_sig[: n - offset, 1] * np.float32(cur_gain)
            wet[offset:, 1] += cur_sig[: n - offset, 0] * np.float32(cur_gain * 0.65)
        else:
            wet[offset:, 0] += cur_sig[: n - offset, 0] * np.float32(cur_gain * 0.65)
            wet[offset:, 1] += cur_sig[: n - offset, 1] * np.float32(cur_gain)
        # Progressively darken subsequent feedback echoes like analog BBD/tape delay
        cur_sig = lowpass_filter(
            cur_sig, cutoff_hz=max(700.0, cutoff_hz * 0.86), order=1, sample_rate=sample_rate
        )
        cur_gain *= fb

    m = float(np.clip(mix, 0.0, 1.0))
    return (stereo * np.float32(1.0 - 0.25 * m) + wet * np.float32(m)).astype(np.float32)


def effect_12bit_sampler(
    audio: np.ndarray,
    bits: int = 12,
    downsample: int = 2,
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    """Vintage 12-bit hardware sampler warmth (anti-aliased decimation + quantization)."""
    arr = np.asarray(audio, dtype=np.float32)
    if arr.size == 0:
        return arr.copy()

    dec = max(1, int(downsample))
    nyq_eff = (sample_rate / float(2 * dec)) * 0.88
    # Gentle pre-decimation anti-aliasing filter keeps warmth without harsh metallic fizz
    pre = lowpass_filter(arr, cutoff_hz=nyq_eff, order=3, sample_rate=sample_rate)
    crushed = bitcrush(pre, bits=bits, decimate=dec)
    # Subtle analog output DAC reconstruction filter
    post = lowpass_filter(crushed, cutoff_hz=min(14500.0, nyq_eff * 1.15), order=2, sample_rate=sample_rate)
    return soft_clip(post, drive=1.15)


# ---------------------------------------------------------------------------
# Chill Melodic Electronic Instruments (Dusty Drums, Dual Bass, Epiano, Lead)
# ---------------------------------------------------------------------------


def synth_dusty_kick(
    duration: float = 0.30,
    start_freq: float = 122.0,
    end_freq: float = 44.0,
    sweep_ms: float = 52.0,
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    """Warm, punchy boom-bap / downtempo electronic kick."""
    n = max(1, int(duration * sample_rate))
    t = np.arange(n, dtype=np.float64) / float(sample_rate)
    sweep_s = max(0.008, sweep_ms / 1000.0)
    prog = np.clip(t / sweep_s, 0.0, 1.0)
    f_env = end_freq + (start_freq - end_freq) * np.exp(-4.6 * prog)
    phase = 2.0 * np.pi * np.cumsum(f_env) / float(sample_rate)

    body = np.sin(phase) + 0.14 * np.sin(2.0 * phase)
    thump_click = np.sin(2.0 * np.pi * 1150.0 * t) * np.exp(-t / 0.0045) * 0.22
    env = np.exp(-t / 0.105) * np.minimum(1.0, t / 0.002)
    fade = min(n, int(0.015 * sample_rate))
    if fade > 0:
        env[-fade:] *= np.linspace(1.0, 0.0, fade)

    raw = ((body * 0.94 + thump_click) * env).astype(np.float32)
    return (soft_clip(lowpass_filter(raw, 4200.0, order=2, sample_rate=sample_rate), drive=1.65) * np.float32(0.95)).astype(
        np.float32
    )


def synth_room_snare_rim(
    duration: float = 0.24,
    seed: int = 808,
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    """Crisp downtempo snare/rimshot with subtle gated stereo room ambience."""
    n = max(1, int(duration * sample_rate))
    t = np.arange(n, dtype=np.float64) / float(sample_rate)
    rng = np.random.default_rng(seed)

    # Warm snare body + crisp wooden rim knock
    f_body = 195.0 * (1.0 + 0.45 * np.exp(-t / 0.014))
    body = np.sin(2.0 * np.pi * np.cumsum(f_body) / float(sample_rate)) * np.exp(-t / 0.045)
    rim = (
        np.sin(2.0 * np.pi * 780.0 * t) + 0.55 * np.sin(2.0 * np.pi * 1340.0 * t)
    ) * np.exp(-t / 0.012)

    noise = rng.standard_normal(n).astype(np.float32)
    snare_snap = bandpass_filter(noise, 1200.0, 7800.0, order=2, sample_rate=sample_rate)
    snap_env = np.exp(-t / 0.055).astype(np.float32)

    # Subtle gated stereo room ambience (decorrelated L/R filtered bursts gated cleanly)
    room_l = bandpass_filter(rng.standard_normal(n).astype(np.float32), 450.0, 4200.0, order=2, sample_rate=sample_rate)
    room_r = bandpass_filter(rng.standard_normal(n).astype(np.float32), 450.0, 4200.0, order=2, sample_rate=sample_rate)
    gate_end = min(n, int(0.145 * sample_rate))
    room_env = np.zeros(n, dtype=np.float32)
    room_env[:gate_end] = np.exp(-t[:gate_end] / 0.075).astype(np.float32)
    g_fade = min(gate_end, int(0.020 * sample_rate))
    if g_fade > 0:
        room_env[gate_end - g_fade : gate_end] *= np.linspace(1.0, 0.0, g_fade, dtype=np.float32)

    dry = body.astype(np.float32) * 0.52 + rim.astype(np.float32) * 0.44 + snare_snap * snap_env * 0.78
    attack = np.minimum(1.0, t / 0.001).astype(np.float32)
    stereo = make_stereo_buffer(n)
    stereo[:, 0] = (dry * attack) + room_l * room_env * np.float32(0.24)
    stereo[:, 1] = (dry * attack) + room_r * room_env * np.float32(0.24)
    return (soft_clip(stereo, drive=1.55) * np.float32(0.84)).astype(np.float32)


def synth_shaker(
    duration: float = 0.065,
    velocity: float = 1.0,
    seed: int = 909,
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    """Soft downtempo shaker hit with gentle attack envelope."""
    n = max(1, int(duration * sample_rate))
    t = np.arange(n, dtype=np.float64) / float(sample_rate)
    rng = np.random.default_rng(seed)
    noise = rng.standard_normal(n).astype(np.float32)
    filtered = bandpass_filter(noise, 4800.0, 12500.0, order=2, sample_rate=sample_rate)
    # Soft swishing envelope (12 ms rise + smooth decay)
    rise = np.minimum(1.0, t / 0.012)
    env = (rise * np.exp(-t / max(0.016, duration * 0.35))).astype(np.float32)
    return (filtered * env * np.float32(0.32 * velocity)).astype(np.float32)


def synth_gated_snare(
    duration: float = 0.28,
    body_hz: float = 195.0,
    gate_ms: float = 180.0,
    seed: int = 1984,
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    """Classic 80s synthwave gated snare: 195 Hz body, 180 ms gated noise tail & 12-bit sheen."""
    n = max(1, int(duration * sample_rate))
    t = np.arange(n, dtype=np.float64) / float(sample_rate)
    rng = np.random.default_rng(seed)

    # Punchy 195 Hz snare shell body with crisp pitch snap + stick attack click
    f_body = float(body_hz) * (1.0 + 0.58 * np.exp(-t / 0.011))
    body_phase = 2.0 * np.pi * np.cumsum(f_body) / float(sample_rate)
    body = (
        np.sin(body_phase) * np.exp(-t / 0.052)
        + 0.26 * np.sin(2.0 * np.pi * (float(body_hz) * 2.02) * t) * np.exp(-t / 0.022)
    )
    stick = np.sin(2.0 * np.pi * 1650.0 * t) * np.exp(-t / 0.0032) * 0.24
    dry_center = ((body * 0.72 + stick) * np.minimum(1.0, t / 0.0008)).astype(np.float32)

    # Bright stereo gated noise tail (180 ms burst cut cleanly at the gate threshold)
    gate_s = max(0.03, float(gate_ms) / 1000.0)
    gate_end = min(n, max(1, int(round(gate_s * sample_rate))))
    gate_env = np.zeros(n, dtype=np.float32)
    t_gate = t[:gate_end]
    # Sustained bright burst that holds energy into the gate close, then drops cleanly to zero
    hold_curve = np.minimum(1.0, t_gate / 0.0018) * (
        0.48 + 0.52 * np.exp(-t_gate / max(0.045, gate_s * 0.78))
    )
    gate_env[:gate_end] = hold_curve.astype(np.float32)
    close_n = min(gate_end // 3, max(4, int(0.010 * sample_rate)))
    if close_n > 1:
        gate_env[gate_end - close_n : gate_end] *= np.linspace(
            1.0, 0.0, close_n, dtype=np.float32
        )

    noise_l = rng.standard_normal(n).astype(np.float32)
    noise_r = rng.standard_normal(n).astype(np.float32)
    tail_l = bandpass_filter(noise_l, 900.0, 11800.0, order=2, sample_rate=sample_rate)
    tail_r = bandpass_filter(noise_r, 900.0, 11800.0, order=2, sample_rate=sample_rate)
    air_l = highpass_filter(noise_l, 4500.0, order=2, sample_rate=sample_rate)
    air_r = highpass_filter(noise_r, 4500.0, order=2, sample_rate=sample_rate)

    # Dense early-reflection shimmer blended into the gated stereo burst
    burst_l = (tail_l * np.float32(0.76) + air_l * np.float32(0.28)) * gate_env
    burst_r = (tail_r * np.float32(0.76) + air_r * np.float32(0.28)) * gate_env
    refl_l = burst_l.copy()
    refl_r = burst_r.copy()
    for d_ms, g_tap in ((9.0, 0.32), (21.0, 0.24), (37.0, 0.18)):
        d_samp = int(round((d_ms / 1000.0) * sample_rate))
        if 0 < d_samp < gate_end:
            refl_l[d_samp:gate_end] += burst_r[: gate_end - d_samp] * np.float32(g_tap)
            refl_r[d_samp:gate_end] += burst_l[: gate_end - d_samp] * np.float32(g_tap)
    # Re-apply hard gate envelope so early-reflection taps also cut cleanly at gate_ms
    refl_l *= (gate_env > 0.0).astype(np.float32)
    refl_r *= (gate_env > 0.0).astype(np.float32)
    if close_n > 1 and gate_end >= close_n:
        ramp_close = np.linspace(1.0, 0.0, close_n, dtype=np.float32)
        refl_l[gate_end - close_n : gate_end] *= ramp_close
        refl_r[gate_end - close_n : gate_end] *= ramp_close

    stereo = make_stereo_buffer(n)
    stereo[:, 0] = dry_center + refl_l * np.float32(0.72)
    stereo[:, 1] = dry_center + refl_r * np.float32(0.72)

    # Subtle 12-bit hardware sampler sheen blended with crisp full-bandwidth top end
    sampled = effect_12bit_sampler(stereo, bits=12, downsample=2, sample_rate=sample_rate)
    blended = stereo * np.float32(0.60) + sampled * np.float32(0.40)
    out = soft_clip(blended, drive=1.65) * np.float32(0.88)

    # Ensure strictly clean post-gate silence tail beyond body decay
    if gate_end < n:
        body_tail_mask = (np.exp(-t[gate_end:] / 0.025)).astype(np.float32)
        out[gate_end:] *= body_tail_mask[:, np.newaxis]
    fade = min(n, int(0.008 * sample_rate))
    if fade > 0:
        out[-fade:] *= np.linspace(1.0, 0.0, fade, dtype=np.float32)[:, np.newaxis]
    return out.astype(np.float32)


def synth_sub_bass(
    freq: float,
    duration: float,
    slide_to_freq: Optional[float] = None,
    attack_s: float = 0.010,
    punch_start_hz: Optional[float] = None,
    punch_ms: float = 22.0,
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    """Deep sine/triangle sub-bass fundamental (D1-A1) with optional punch pitch-drop & glide."""
    n = max(1, int(duration * sample_rate))
    t = np.arange(n, dtype=np.float64) / float(sample_rate)

    if slide_to_freq is not None and abs(slide_to_freq - freq) > 0.1:
        prog = np.clip((t - duration * 0.40) / max(0.03, duration * 0.48), 0.0, 1.0)
        smooth_p = prog * prog * (3.0 - 2.0 * prog)
        f_curve = freq * ((slide_to_freq / freq) ** smooth_p)
    else:
        f_curve = np.full(n, float(freq), dtype=np.float64)

    # Optional initial physical pitch drop (e.g. 95 Hz -> root over 22 ms)
    if punch_start_hz is not None and punch_start_hz > freq:
        p_s = max(0.004, float(punch_ms) / 1000.0)
        p_prog = np.clip(t / p_s, 0.0, 1.0)
        pitch_bump = (float(punch_start_hz) - float(freq)) * np.exp(-5.0 * p_prog)
        f_curve = f_curve + np.where(t < p_s, pitch_bump, 0.0)

    phase = np.cumsum(f_curve) / float(sample_rate)
    sine = np.sin(2.0 * np.pi * phase)
    tri = 4.0 * np.abs((phase % 1.0) - 0.5) - 1.0
    wave_sig = (0.82 * sine + 0.18 * tri).astype(np.float32)
    clean_sub = lowpass_filter(wave_sig, 135.0, order=3, sample_rate=sample_rate)

    env = adsr_envelope(
        n,
        attack_s=max(0.001, float(attack_s)),
        decay_s=min(0.14, duration * 0.25),
        sustain=0.84,
        release_s=min(0.055, duration * 0.22),
        sample_rate=sample_rate,
    )
    return (clean_sub * env * np.float32(0.95)).astype(np.float32)


def synth_groovy_mid_bass(
    freq: float,
    duration: float,
    slide_to_freq: Optional[float] = None,
    cutoff_hz: float = 680.0,
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    """Punchy filtered saw/PWM mid-range groovy bass (110-700 Hz) for fills & octave pops."""
    n = max(1, int(duration * sample_rate))
    t = np.arange(n, dtype=np.float64) / float(sample_rate)

    if slide_to_freq is not None and abs(slide_to_freq - freq) > 0.1:
        prog = np.clip((t - duration * 0.28) / max(0.025, duration * 0.52), 0.0, 1.0)
        f_curve = freq * ((slide_to_freq / freq) ** prog)
    else:
        f_curve = np.full(n, float(freq), dtype=np.float64)

    phase = np.cumsum(f_curve) / float(sample_rate)
    frac = phase % 1.0
    saw = 2.0 * frac - 1.0
    pwm = np.where(frac < 0.34, 1.0, -1.0)
    raw = (0.55 * saw + 0.45 * pwm).astype(np.float32)

    # Focus cleanly into 110 Hz - 700 Hz mid-bass pocket so sub_bass stays unclogged
    band = highpass_filter(raw, 110.0, order=3, sample_rate=sample_rate)
    band = resonant_lowpass(band, cutoff_hz=cutoff_hz, resonance=0.38, sample_rate=sample_rate)

    env = adsr_envelope(
        n,
        attack_s=0.006,
        decay_s=min(0.12, duration * 0.35),
        sustain=0.66,
        release_s=min(0.045, duration * 0.22),
        sample_rate=sample_rate,
    )
    return (soft_clip(band * env, drive=1.45) * np.float32(0.86)).astype(np.float32)


def synth_epiano_chord(
    chord_freqs: tuple[float, ...] | list[float],
    duration: float,
    cutoff_hz: float = 2400.0,
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    """Warm Rhodes-style electric piano / chord pad (bell tine attack + mellow FM body)."""
    n = max(1, int(duration * sample_rate))
    t = np.arange(n, dtype=np.float64) / float(sample_rate)
    stereo = make_stereo_buffer(n)

    if not chord_freqs:
        return stereo

    norm = 0.55 / math.sqrt(float(len(chord_freqs)))
    for idx, freq in enumerate(chord_freqs):
        f = float(freq)
        # Warm electric-piano FM fundamental + gentle Rhodes bell tine transient
        tine = 0.45 * np.exp(-t / 0.045) * np.sin(2.0 * np.pi * (f * 3.0) * t)
        body = np.sin(2.0 * np.pi * f * t + tine) + 0.16 * np.sin(4.0 * np.pi * f * t) * np.exp(-t / 0.35)
        # Subtle warm pad triangle sustain underneath
        tri = (4.0 * np.abs(((f * 1.002 * t) % 1.0) - 0.5) - 1.0) * 0.22
        note_env = (
            np.minimum(1.0, t / 0.016)
            * (0.35 * np.exp(-t / 0.45) + 0.65 * np.exp(-t / max(0.8, duration * 0.85)))
        )
        fade = min(n, int(0.18 * sample_rate))
        if fade > 0:
            note_env[-fade:] *= np.linspace(1.0, 0.0, fade)
        voice = ((body + tri) * note_env).astype(np.float32)
        pan = -0.36 + 0.72 * (idx / max(1.0, float(len(chord_freqs) - 1)))
        mix_into(stereo, voice, 0, gain=norm, pan=pan)

    warm = lowpass_filter(stereo, cutoff_hz=cutoff_hz, order=2, sample_rate=sample_rate)
    return (soft_clip(warm, drive=1.15) * np.float32(0.82)).astype(np.float32)


def synth_chill_lead(
    freq: float,
    duration: float,
    slide_from_freq: Optional[float] = None,
    vibrato_hz: float = 4.6,
    vibrato_depth: float = 0.005,
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    """Smooth, expressive sine-triangle lead with gentle portamento glide & soft vibrato."""
    n = max(1, int(duration * sample_rate))
    t = np.arange(n, dtype=np.float64) / float(sample_rate)

    if slide_from_freq is not None and abs(slide_from_freq - freq) > 0.1:
        glide_s = min(0.085, duration * 0.28)
        prog = np.clip(t / max(0.012, glide_s), 0.0, 1.0)
        smooth_p = prog * prog * (3.0 - 2.0 * prog)
        base_f = slide_from_freq * ((freq / slide_from_freq) ** smooth_p)
    else:
        base_f = np.full(n, float(freq), dtype=np.float64)

    vib_onset = np.clip((t - 0.12) / 0.22, 0.0, 1.0)
    f_inst = base_f * (1.0 + vibrato_depth * vib_onset * np.sin(2.0 * np.pi * vibrato_hz * t))

    phase = np.cumsum(f_inst) / float(sample_rate)
    sine = np.sin(2.0 * np.pi * phase)
    tri = 4.0 * np.abs((phase % 1.0) - 0.5) - 1.0
    # Warm 2nd-harmonic shimmer blended subtly
    raw = (0.54 * sine + 0.38 * tri + 0.08 * np.sin(4.0 * np.pi * phase)).astype(np.float32)
    smooth = lowpass_filter(raw, cutoff_hz=2600.0, order=2, sample_rate=sample_rate)

    env = adsr_envelope(
        n,
        attack_s=min(0.032, duration * 0.18),
        decay_s=min(0.18, duration * 0.28),
        sustain=0.72,
        release_s=min(0.16, duration * 0.28),
        sample_rate=sample_rate,
    )
    return (soft_clip(smooth * env, drive=1.18) * np.float32(0.76)).astype(np.float32)


# ---------------------------------------------------------------------------
# Swappable Polyphonic Chord Textures (Analog Strings, Marimba/Xylo, 80s Poly)
# ---------------------------------------------------------------------------


def synth_analog_strings(
    freqs: tuple[float, ...] | list[float],
    duration: float,
    cutoff_hz: float = 2000.0,
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    """4-voice detuned sawtooth string ensemble with 110ms attack, 250ms release & chorus."""
    n = max(1, int(duration * sample_rate))
    t = np.arange(n, dtype=np.float64) / float(sample_rate)
    stereo = make_stereo_buffer(n)

    if not freqs:
        return stereo

    detune_ratios = (0.994, 0.9982, 1.0018, 1.006)
    voice_pans = (-0.62, -0.22, 0.22, 0.62)
    norm = 0.44 / math.sqrt(float(len(freqs)))

    for note_idx, freq in enumerate(freqs):
        f_base = float(freq)
        for v_idx, (ratio, pan) in enumerate(zip(detune_ratios, voice_pans)):
            # Distinct initial phase per oscillator avoids transient DC/phase spikes
            phase_off = (note_idx * 0.29 + v_idx * 0.23) % 1.0
            frac = (f_base * ratio * t + phase_off) % 1.0
            saw = (2.0 * frac - 1.0).astype(np.float32)
            mix_into(stereo, saw, 0, gain=norm * 0.30, pan=pan)

    warm = lowpass_filter(stereo, cutoff_hz=cutoff_hz, order=3, sample_rate=sample_rate)
    env = adsr_envelope(
        n,
        attack_s=min(0.110, duration * 0.25),
        decay_s=min(0.22, duration * 0.20),
        sustain=0.82,
        release_s=min(0.250, duration * 0.30),
        sample_rate=sample_rate,
    )
    shaped = warm * env[:, np.newaxis]
    chorused = effect_stereo_chorus(shaped, rate=0.55, depth_ms=3.8, mix=0.48, sample_rate=sample_rate)
    return (soft_clip(chorused, drive=1.15) * np.float32(0.84)).astype(np.float32)


def synth_marimba_xylophone(
    freq: float,
    duration: float = 0.45,
    brightness: float = 0.35,
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    """Percussive wooden mallet pluck: sine fundamental, 4:1/3:1 overtones & 4ms mallet knock."""
    n = max(1, int(duration * sample_rate))
    t = np.arange(n, dtype=np.float64) / float(sample_rate)
    br = float(np.clip(brightness, 0.0, 1.0))

    # Warm sine fundamental with 280 ms exponential decay
    fund = np.sin(2.0 * np.pi * freq * t) * np.exp(-t / 0.280)
    # Tuned 4:1 marimba overtone + 3:1 xylophone harmonic blended by brightness
    overtone_4 = np.sin(2.0 * np.pi * (freq * 4.0) * t) * np.exp(-t / 0.055) * (0.28 + 0.22 * (1.0 - br))
    overtone_3 = np.sin(2.0 * np.pi * (freq * 3.0) * t) * np.exp(-t / 0.042) * (0.12 + 0.34 * br)

    # Crisp 4 ms wooden mallet transient knock
    rng = np.random.default_rng(int(round(freq * 10)) & 0xFFFF)
    mallet_noise = bandpass_filter(
        rng.standard_normal(n).astype(np.float32),
        max(600.0, min(2200.0, freq * 2.0)),
        min(7500.0, max(2800.0, freq * 6.0)),
        order=2,
        sample_rate=sample_rate,
    )
    mallet_env = np.exp(-t / 0.004).astype(np.float32)
    wood_tap = (np.sin(2.0 * np.pi * (freq * 2.55) * t) * np.exp(-t / 0.0045)).astype(np.float32)

    combined = (
        (fund + overtone_4 + overtone_3).astype(np.float32)
        + mallet_noise * mallet_env * np.float32(0.32 + 0.25 * br)
        + wood_tap * np.float32(0.18)
    )
    attack = np.minimum(1.0, t / 0.0012).astype(np.float32)
    fade = min(n, int(0.015 * sample_rate))
    if fade > 0:
        attack[-fade:] *= np.linspace(1.0, 0.0, fade, dtype=np.float32)

    return (soft_clip(combined * attack, drive=1.18) * np.float32(0.78)).astype(np.float32)


def synth_80s_polysynth(
    freqs: tuple[float, ...] | list[float],
    duration: float,
    velocity: float = 0.88,
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    """Classic Juno/Oberheim PWM + sub-osc polysynth with velocity LP filter bloom & chorus."""
    n = max(1, int(duration * sample_rate))
    t = np.arange(n, dtype=np.float64) / float(sample_rate)
    stereo = make_stereo_buffer(n)

    if not freqs:
        return stereo

    vel = float(np.clip(velocity, 0.2, 1.0))
    norm = 0.46 / math.sqrt(float(len(freqs)))
    sorted_freqs = sorted(float(f) for f in freqs)

    for idx, f in enumerate(sorted_freqs):
        pan = -0.34 + 0.68 * (idx / max(1.0, float(len(sorted_freqs) - 1)))
        # Animated Juno-style PWM LFO + subtle Oberheim detuned companion
        pw = 0.36 + 0.14 * np.sin(2.0 * np.pi * (0.48 + 0.04 * idx) * t + idx * 1.1)
        frac_a = (f * t + idx * 0.17) % 1.0
        frac_b = (f * 1.0038 * t + idx * 0.41) % 1.0
        pwm_a = np.where(frac_a < pw, 1.0, -1.0)
        saw_b = 2.0 * frac_b - 1.0
        voice = 0.56 * pwm_a + 0.34 * saw_b
        # Add classic octave-down sub-oscillator on bottom two chord tones for lush weight
        if idx < 2:
            sub_sq = np.where(((0.5 * f * t) % 1.0) < 0.5, 1.0, -1.0)
            voice = voice + 0.26 * sub_sq
        mix_into(stereo, voice.astype(np.float32), 0, gain=norm * 0.55, pan=pan)

    # Velocity-sensitive brassy low-pass filter bloom settling into warm pad sustain
    bloom_len = min(n, int(0.32 * sample_rate))
    peak_hz = 1350.0 + 2650.0 * vel
    sustain_hz = 780.0 + 480.0 * vel

    # Smooth filter envelope: fast warm bloom across onset, settling gently to sustain_hz
    bloom_seg = lowpass_sweep(
        stereo[:bloom_len], start_hz=peak_hz, end_hz=sustain_hz, order=3, sample_rate=sample_rate
    )
    if n > bloom_len:
        tail_seg = lowpass_filter(
            stereo[bloom_len:], cutoff_hz=sustain_hz, order=3, sample_rate=sample_rate
        )
        # 12 ms seamless crossfade at bloom->sustain boundary
        xf = min(bloom_len // 4, n - bloom_len, int(0.012 * sample_rate))
        filtered = np.concatenate((bloom_seg, tail_seg), axis=0)
        if xf > 1:
            overlap_ref = lowpass_filter(
                stereo[bloom_len - xf : bloom_len], cutoff_hz=sustain_hz, order=3, sample_rate=sample_rate
            )
            w = np.linspace(0.0, 1.0, xf, dtype=np.float32)[:, np.newaxis]
            filtered[bloom_len - xf : bloom_len] = (
                filtered[bloom_len - xf : bloom_len] * (1.0 - w) + overlap_ref * w
            )
    else:
        filtered = bloom_seg

    env = adsr_envelope(
        n,
        attack_s=min(0.022, duration * 0.12),
        decay_s=min(0.30, duration * 0.28),
        sustain=0.76,
        release_s=min(0.22, duration * 0.24),
        sample_rate=sample_rate,
    )
    shaped = filtered * env[:, np.newaxis] * np.float32(0.75 + 0.25 * vel)
    chorused = effect_stereo_chorus(shaped, rate=0.62, depth_ms=3.5, mix=0.45, sample_rate=sample_rate)
    return (soft_clip(chorused, drive=1.22) * np.float32(0.84)).astype(np.float32)


# =============================================================================
# Aggressive Phonk Synthesis Voices & Resampling (agro_phonk)
# =============================================================================


def synth_agro_kick(
    duration: float = 0.28,
    punch_hz: float = 195.0,
    tail_hz: float = 46.0,
    drive: float = 3.8,
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    """Hard-clipping aggressive phonk kick with rapid pitch slam and sub punch."""
    n = max(1, int(duration * sample_rate))
    t = np.arange(n, dtype=np.float64) / float(sample_rate)

    # Aggressive pitch drop from punch_hz -> tail_hz in ~24 ms
    freq = tail_hz + (punch_hz - tail_hz) * np.exp(-t / 0.019)
    phase = 2.0 * np.pi * np.cumsum(freq) / float(sample_rate)
    body = np.sin(phase) * np.exp(-t / 0.095)

    # Crisp click transient for cut-through on distorted phonk mixes
    click = np.sin(2.0 * np.pi * 1650.0 * t) * np.exp(-t / 0.0022)
    rng = np.random.default_rng(1401)
    snap_noise = highpass_filter(
        rng.standard_normal(n).astype(np.float32), 1800.0, order=2, sample_rate=sample_rate
    ) * np.exp(-t / 0.003).astype(np.float32)

    raw = (body + 0.35 * click).astype(np.float32) + snap_noise * np.float32(0.18)
    # Asymmetric soft-to-hard clipping for blown-out phonk trunk knock
    driven = np.tanh((raw * np.float32(drive)) + np.float32(0.08)) - np.float32(math.tanh(0.08))
    clipped = np.clip(driven * np.float32(1.25), -0.96, 0.96).astype(np.float32)

    fade = min(n, int(0.014 * sample_rate))
    if fade > 0:
        clipped[-fade:] *= np.linspace(1.0, 0.0, fade, dtype=np.float32)
    return clipped


def synth_agro_snare(
    duration: float = 0.22,
    tone_hz: float = 225.0,
    drive: float = 3.2,
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    """Snapping distorted phonk snare with tight shell knock and crunchy clipped wires."""
    n = max(1, int(duration * sample_rate))
    t = np.arange(n, dtype=np.float64) / float(sample_rate)

    # Pitch-dropping snappy shell
    f_shell = tone_hz + 140.0 * np.exp(-t / 0.011)
    shell = np.sin(2.0 * np.pi * np.cumsum(f_shell) / float(sample_rate)) * np.exp(-t / 0.042)

    # Distorted noisy crack (bandpass + high sizzle)
    rng = np.random.default_rng(1402)
    noise = rng.standard_normal(n).astype(np.float32)
    crack = bandpass_filter(noise, 1100.0, 6800.0, order=2, sample_rate=sample_rate)
    air = highpass_filter(noise, 5500.0, order=2, sample_rate=sample_rate)
    noise_env = np.exp(-t / 0.068).astype(np.float32)
    clap_burst = (
        np.exp(-np.maximum(0.0, t - 0.006) / 0.012) * (t >= 0.006)
        + np.exp(-np.maximum(0.0, t - 0.014) / 0.016) * (t >= 0.014)
    ).astype(np.float32)

    raw = (
        shell.astype(np.float32) * np.float32(0.85)
        + crack * (noise_env * np.float32(0.85) + clap_burst * np.float32(0.45))
        + air * noise_env * np.float32(0.28)
    )
    driven = np.clip(soft_clip(raw, drive=drive) * np.float32(1.18), -0.95, 0.95).astype(np.float32)
    fade = min(n, int(0.012 * sample_rate))
    if fade > 0:
        driven[-fade:] *= np.linspace(1.0, 0.0, fade, dtype=np.float32)
    return driven


def synth_trap_hihat(
    duration: float = 0.055,
    pitch_scale: float = 1.0,
    open_hat: bool = False,
    seed: int = 1403,
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    """Crisp metallic trap hi-hat supporting pitched rapid 16th/32nd-note rolls."""
    dur = max(duration, 0.16 if open_hat else 0.032)
    n = max(1, int(dur * sample_rate))
    t = np.arange(n, dtype=np.float64) / float(sample_rate)

    rng = np.random.default_rng(seed)
    noise = rng.standard_normal(n).astype(np.float32)

    # Classic 808 metallic square cluster scaled by pitch_scale for pitched trap rolls
    metal = np.zeros(n, dtype=np.float64)
    for f0 in (315.0, 468.0, 610.0, 812.0, 1085.0, 1445.0):
        metal += np.sign(np.sin(2.0 * np.pi * (f0 * pitch_scale) * t))
    metal = (metal / 6.0).astype(np.float32)

    hp_cut = float(np.clip(6200.0 * pitch_scale, 3600.0, 11000.0))
    bright = highpass_filter(
        0.55 * noise + 0.45 * metal, hp_cut, order=3, sample_rate=sample_rate
    )
    decay_s = 0.088 if open_hat else max(0.016, dur * 0.42)
    env = np.exp(-t / decay_s).astype(np.float32)
    env *= np.minimum(1.0, t / 0.0008).astype(np.float32)
    out = soft_clip(bright * env, drive=1.45) * np.float32(0.75)
    fade = min(n, int(0.005 * sample_rate))
    if fade > 0:
        out[-fade:] *= np.linspace(1.0, 0.0, fade, dtype=np.float32)
    return out.astype(np.float32)


def synth_agro_reese_bass(
    note_events: list[tuple[int, int, float]],
    total_samples: int,
    cutouts_samples: list[tuple[int, int]] | None = None,
    drive: float = 4.6,
    glide_ms: float = 28.0,
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    """Continuous heavily saturated 808/Reese bass with micro-cutouts and mono sub core.

    Parameters
    ----------
    note_events:
        List of (start_sample, end_sample, freq_hz) sustained bass notes.
    total_samples:
        Total length of the output stereo buffer.
    cutouts_samples:
        Optional list of (cut_start, cut_end) sharp total-silence micro-cutout windows
        (e.g. 150-250 ms right before key impacts).
    """
    stereo = make_stereo_buffer(total_samples)
    if not note_events or total_samples <= 0:
        return stereo

    freq_curve = np.zeros(total_samples, dtype=np.float64)
    gate = np.zeros(total_samples, dtype=np.float32)

    # Populate continuous frequency & gate tracks
    ordered = sorted(note_events, key=lambda e: e[0])
    last_freq = float(ordered[0][2])
    glide_n = max(1, int((glide_ms / 1000.0) * sample_rate))
    atk_n = max(1, int(0.005 * sample_rate))
    rel_n = max(1, int(0.012 * sample_rate))

    for idx, (s0_raw, s1_raw, f_hz) in enumerate(ordered):
        s0 = max(0, min(total_samples, int(s0_raw)))
        s1 = max(s0, min(total_samples, int(s1_raw)))
        if s1 <= s0:
            continue
        seg_len = s1 - s0
        target_f = float(f_hz)
        freq_curve[s0:s1] = target_f

        # Smooth exponential portamento when immediately following another sustained note
        if idx > 0 and s0 - ordered[idx - 1][1] <= int(0.04 * sample_rate) and abs(target_f - last_freq) > 0.1:
            g_len = min(glide_n, seg_len)
            u = np.linspace(0.0, 1.0, g_len, dtype=np.float64)
            freq_curve[s0 : s0 + g_len] = last_freq * ((target_f / max(1e-3, last_freq)) ** u)

        # Gate envelope (only apply attack/release at true starts/ends of continuous regions)
        g_seg = np.ones(seg_len, dtype=np.float32)
        prev_gap = s0 - ordered[idx - 1][1] if idx > 0 else total_samples
        next_gap = ordered[idx + 1][0] - s1 if idx + 1 < len(ordered) else total_samples
        if prev_gap > int(0.03 * sample_rate):
            a = min(atk_n, seg_len)
            g_seg[:a] *= np.linspace(0.0, 1.0, a, dtype=np.float32)
        if next_gap > int(0.03 * sample_rate):
            r = min(rel_n, seg_len)
            g_seg[-r:] *= np.linspace(1.0, 0.0, r, dtype=np.float32)

        gate[s0:s1] = np.maximum(gate[s0:s1], g_seg)
        last_freq = target_f

    # Fill zero-frequency gaps with last valid frequency so phase stays smooth
    valid_mask = freq_curve > 0.0
    if not np.any(valid_mask):
        return stereo
    first_valid = int(np.argmax(valid_mask))
    freq_curve[:first_valid] = freq_curve[first_valid]
    zero_idx = np.where(freq_curve <= 0.0)[0]
    if zero_idx.size > 0:
        # Forward-fill non-zero frequencies
        nz_idx = np.where(freq_curve > 0.0)[0]
        pos = np.searchsorted(nz_idx, zero_idx, side="right") - 1
        pos = np.clip(pos, 0, nz_idx.size - 1)
        freq_curve[zero_idx] = freq_curve[nz_idx[pos]]

    # Phase-continuous sub-808 core + 3-voice detuned Reese upper stack
    t = np.arange(total_samples, dtype=np.float64) / float(sample_rate)
    phase_core = np.cumsum(freq_curve / float(sample_rate))
    phase_l = np.cumsum((freq_curve * 0.9922) / float(sample_rate))
    phase_r = np.cumsum((freq_curve * 1.0079) / float(sample_rate))

    sub_sine = np.sin(2.0 * np.pi * phase_core)
    sub_2nd = np.sin(4.0 * np.pi * phase_core) * 0.24
    sub_mono = np.tanh((sub_sine + sub_2nd) * (1.35 + 0.18 * drive)).astype(np.float32)

    saw_c = 2.0 * (phase_core % 1.0) - 1.0
    saw_l = 2.0 * (phase_l % 1.0) - 1.0
    saw_r = 2.0 * (phase_r % 1.0) - 1.0
    pulse_c = np.where((phase_core % 1.0) < 0.38, 1.0, -1.0)

    # Mid-bass Reese growl with subtle stereo spread above 130 Hz
    reese_l = (0.45 * saw_c + 0.40 * saw_l + 0.15 * saw_r + 0.22 * pulse_c).astype(np.float32)
    reese_r = (0.45 * saw_c + 0.15 * saw_l + 0.40 * saw_r + 0.22 * pulse_c).astype(np.float32)
    reese_st = np.column_stack((reese_l, reese_r))

    # Heavy asymmetric distortion + warm low-pass grit (520-760 Hz breathing)
    lfo = (0.86 + 0.14 * np.sin(2.0 * np.pi * 0.65 * t)).astype(np.float32)[:, np.newaxis]
    reese_driven = np.tanh(reese_st * np.float32(drive) * lfo + np.float32(0.12)) - np.float32(0.119)
    reese_filt = lowpass_filter(reese_driven, cutoff_hz=680.0, order=3, sample_rate=sample_rate)
    reese_mid = highpass_filter(reese_filt, cutoff_hz=115.0, order=2, sample_rate=sample_rate)

    # Combine rock-solid mono sub (<120 Hz) with ferocious wide Reese buzz
    sub_clean = lowpass_filter(sub_mono, cutoff_hz=135.0, order=3, sample_rate=sample_rate)
    stereo[:, 0] = sub_clean * np.float32(0.84) + reese_mid[:, 0] * np.float32(0.66)
    stereo[:, 1] = sub_clean * np.float32(0.84) + reese_mid[:, 1] * np.float32(0.66)
    stereo *= gate[:, np.newaxis]

    # Carve razor-sharp micro-cutouts (150-250 ms dead silences before key impacts!)
    if cutouts_samples:
        fade_out_n = max(1, int(0.004 * sample_rate))
        fade_in_n = max(1, int(0.003 * sample_rate))
        cut_env = np.ones(total_samples, dtype=np.float32)
        for c0_raw, c1_raw in cutouts_samples:
            c0 = max(0, min(total_samples, int(c0_raw)))
            c1 = max(c0, min(total_samples, int(c1_raw)))
            if c1 <= c0:
                continue
            cut_env[c0:c1] = 0.0
            fo_start = max(0, c0 - fade_out_n)
            if c0 > fo_start:
                cut_env[fo_start:c0] *= np.linspace(1.0, 0.0, c0 - fo_start, dtype=np.float32)
            fi_end = min(total_samples, c1 + fade_in_n)
            if fi_end > c1:
                cut_env[c1:fi_end] *= np.linspace(0.0, 1.0, fi_end - c1, dtype=np.float32)
        stereo *= cut_env[:, np.newaxis]

    return np.clip(soft_clip(stereo, drive=1.25), -0.98, 0.98).astype(np.float32)


def synth_grungy_cowbell_saw(
    freq: float,
    duration: float = 0.24,
    drive: float = 5.2,
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    """Layer 1: Heavily distorted bandpass-grit 808 cowbell + octave-down saw phonk riff."""
    n = max(1, int(duration * sample_rate))
    t = np.arange(n, dtype=np.float64) / float(sample_rate)

    # Classic 808 metallic dual-square cowbell partials (1.0x & 1.481x) + gritty low-mid saw
    sq1 = np.sign(np.sin(2.0 * np.pi * freq * t))
    sq2 = np.sign(np.sin(2.0 * np.pi * (freq * 1.481) * t))
    saw_low = 2.0 * (((freq * 0.5 * t) % 1.0)) - 1.0
    saw_mid = 2.0 * (((freq * 1.004 * t) % 1.0)) - 1.0

    # Fast punchy cowbell transient + grungy sustained saw bite
    cb_env = np.exp(-t / max(0.045, duration * 0.42))
    saw_env = np.exp(-t / max(0.09, duration * 0.78))
    raw = (
        (0.56 * sq1 + 0.44 * sq2) * cb_env
        + (0.48 * saw_low + 0.34 * saw_mid) * saw_env
    ).astype(np.float32)

    # Bandpass grit + brutal saturation -> re-shape so low-mid bite cuts aggressively
    grit = bandpass_filter(raw, 280.0, 2500.0, order=2, sample_rate=sample_rate)
    distorted = np.tanh(grit * np.float32(drive) + np.float32(0.14)) - np.float32(math.tanh(0.14))
    shaped = bandpass_filter(distorted, 320.0, 3100.0, order=2, sample_rate=sample_rate)

    atk = np.minimum(1.0, t / 0.0025).astype(np.float32)
    fade = min(n, int(0.012 * sample_rate))
    if fade > 0:
        atk[-fade:] *= np.linspace(1.0, 0.0, fade, dtype=np.float32)
    return (shaped * atk * np.float32(0.90)).astype(np.float32)


def synth_beepy_glitch_lead(
    freq: float,
    duration: float = 0.18,
    glitch_semitones: float = 0.0,
    glitch_at: float = 0.42,
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    """Layer 2: High-pitch sharp pulse/square beepy lead with mid-note upward pitch-shift glitches."""
    n = max(1, int(duration * sample_rate))

    freq_curve = np.full(n, float(freq), dtype=np.float64)
    if glitch_semitones > 0.0 and n > 32:
        g_idx = int(np.clip(glitch_at, 0.18, 0.78) * n)
        chirp_n = max(8, min(n - g_idx, int(0.014 * sample_rate)))
        target_f = float(freq) * (2.0 ** (float(glitch_semitones) / 12.0))
        # Rapid 14 ms upward snap/chirp into upper octave/fifth + micro-stutter notch
        u = np.linspace(0.0, 1.0, chirp_n, dtype=np.float64)
        freq_curve[g_idx : g_idx + chirp_n] = float(freq) * ((target_f / float(freq)) ** u)
        freq_curve[g_idx + chirp_n :] = target_f

    phase = np.cumsum(freq_curve / float(sample_rate))
    # Sharp high-octave narrow pulse (22%) + bright square harmonic
    pulse = np.where((phase % 1.0) < 0.22, 1.0, -1.0)
    sq = np.where((phase % 1.0) < 0.50, 1.0, -1.0)
    ring = np.sin(2.0 * np.pi * phase * 2.0) * 0.22
    raw = (0.58 * pulse + 0.30 * sq + ring).astype(np.float32)

    # Crisp high-pass + bright top end so it cuts right above the grungy low-mid riff
    bright = highpass_filter(raw, 650.0, order=2, sample_rate=sample_rate)
    bright = lowpass_filter(bright, 6800.0, order=2, sample_rate=sample_rate)

    env = adsr_envelope(
        n,
        attack_s=0.002,
        decay_s=min(0.06, duration * 0.35),
        sustain=0.72,
        release_s=min(0.025, duration * 0.20),
        sample_rate=sample_rate,
    )
    # Add crisp rhythmic glitch re-attack micro-chop right at the pitch jump
    if glitch_semitones > 0.0 and n > 64:
        g_idx = int(np.clip(glitch_at, 0.18, 0.78) * n)
        dip = min(g_idx, int(0.006 * sample_rate))
        if dip > 2:
            env[g_idx - dip : g_idx] *= np.linspace(1.0, 0.15, dip, dtype=np.float32)
        boost_end = min(n, g_idx + int(0.025 * sample_rate))
        env[g_idx:boost_end] *= np.float32(1.18)

    return (soft_clip(bright * env, drive=1.9) * np.float32(0.72)).astype(np.float32)


def synth_buzzy_portamento(
    note_events: list[tuple[int, int, float, float]],
    total_samples: int,
    glide_ms: float = 88.0,
    drive: float = 2.7,
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    """Layer 3: Thick multi-sound unison (detuned saw + buzzy square + sub) with smooth portamento.

    Parameters
    ----------
    note_events:
        List of (start_sample, end_sample, freq_hz, velocity) events.
    """
    stereo = make_stereo_buffer(total_samples)
    if not note_events or total_samples <= 0:
        return stereo

    ordered = sorted(note_events, key=lambda e: e[0])
    freq_curve = np.zeros(total_samples, dtype=np.float64)
    env_curve = np.zeros(total_samples, dtype=np.float32)

    glide_n = max(1, int((glide_ms / 1000.0) * sample_rate))
    atk_n = max(1, int(0.012 * sample_rate))
    rel_n = max(1, int(0.028 * sample_rate))
    prev_f = float(ordered[0][2])

    for idx, (s0_raw, s1_raw, f_hz, vel) in enumerate(ordered):
        s0 = max(0, min(total_samples, int(s0_raw)))
        s1 = max(s0, min(total_samples, int(s1_raw)))
        if s1 <= s0:
            continue
        seg_len = s1 - s0
        target_f = float(f_hz)
        freq_curve[s0:s1] = target_f

        # Smooth S-curve exponential portamento pitch glide from previous note
        if idx > 0 and abs(target_f - prev_f) > 0.1:
            g_len = min(glide_n, seg_len)
            u = np.linspace(0.0, 1.0, g_len, dtype=np.float64)
            smooth_u = 0.5 * (1.0 - np.cos(np.pi * u))
            freq_curve[s0 : s0 + g_len] = prev_f * ((target_f / max(1e-3, prev_f)) ** smooth_u)

        e_seg = np.full(seg_len, float(vel), dtype=np.float32)
        prev_gap = s0 - ordered[idx - 1][1] if idx > 0 else total_samples
        next_gap = ordered[idx + 1][0] - s1 if idx + 1 < len(ordered) else total_samples
        if prev_gap > int(0.025 * sample_rate):
            a = min(atk_n, seg_len)
            e_seg[:a] *= np.linspace(0.0, 1.0, a, dtype=np.float32)
        if next_gap > int(0.025 * sample_rate):
            r = min(rel_n, seg_len)
            e_seg[-r:] *= np.linspace(1.0, 0.0, r, dtype=np.float32)

        env_curve[s0:s1] = np.maximum(env_curve[s0:s1], e_seg)
        prev_f = target_f

    valid_mask = freq_curve > 0.0
    if not np.any(valid_mask):
        return stereo
    first_v = int(np.argmax(valid_mask))
    freq_curve[:first_v] = freq_curve[first_v]
    zero_idx = np.where(freq_curve <= 0.0)[0]
    if zero_idx.size > 0:
        nz_idx = np.where(freq_curve > 0.0)[0]
        pos = np.clip(np.searchsorted(nz_idx, zero_idx, side="right") - 1, 0, nz_idx.size - 1)
        freq_curve[zero_idx] = freq_curve[nz_idx[pos]]

    # Thick multi-sound unison stack: detuned saws + buzzy PWM square + octave-down sub-harmonic
    t = np.arange(total_samples, dtype=np.float64) / float(sample_rate)
    p_l = np.cumsum((freq_curve * 0.9936) / float(sample_rate))
    p_c = np.cumsum(freq_curve / float(sample_rate))
    p_r = np.cumsum((freq_curve * 1.0064) / float(sample_rate))
    p_sq = np.cumsum((freq_curve * 1.0028) / float(sample_rate))
    p_sub = np.cumsum((freq_curve * 0.5) / float(sample_rate))

    pwm = 0.28 + 0.09 * np.sin(2.0 * np.pi * 3.2 * t)
    saw_l = 2.0 * (p_l % 1.0) - 1.0
    saw_c = 2.0 * (p_c % 1.0) - 1.0
    saw_r = 2.0 * (p_r % 1.0) - 1.0
    buzzy_sq = np.where((p_sq % 1.0) < pwm, 1.0, -1.0)
    sub_harm = np.where((p_sub % 1.0) < 0.5, 1.0, -1.0) * 0.34

    left = (0.42 * saw_l + 0.28 * saw_c + 0.14 * saw_r + 0.36 * buzzy_sq + sub_harm).astype(np.float32)
    right = (0.14 * saw_l + 0.28 * saw_c + 0.42 * saw_r + 0.36 * buzzy_sq + sub_harm).astype(np.float32)
    raw = np.column_stack((left, right))

    shaped = highpass_filter(raw, 190.0, order=2, sample_rate=sample_rate)
    shaped = lowpass_filter(shaped, 3400.0, order=3, sample_rate=sample_rate)
    driven = soft_clip(shaped, drive=drive) * env_curve[:, np.newaxis]
    return (driven * np.float32(0.76)).astype(np.float32)


def synth_chorus_chop_voice(
    freq: float,
    duration: float,
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    """Brassy/formant synth-chop voice designed to shine when pitched up & time-compressed."""
    n = max(1, int(duration * sample_rate))
    t = np.arange(n, dtype=np.float64) / float(sample_rate)

    # Rich harmonic stack (detuned saws + 5th harmonic + vowel-like formant resonance)
    saw_a = 2.0 * ((freq * 0.996 * t) % 1.0) - 1.0
    saw_b = 2.0 * ((freq * 1.004 * t) % 1.0) - 1.0
    sq_oct = np.where(((freq * 2.0 * t) % 1.0) < 0.42, 1.0, -1.0)
    raw = (0.45 * saw_a + 0.45 * saw_b + 0.26 * sq_oct).astype(np.float32)

    # Two vocal/phonk formant bands that pitch up cleanly into bright hook shimmer
    form1 = bandpass_filter(raw, 480.0, 1250.0, order=2, sample_rate=sample_rate)
    form2 = bandpass_filter(raw, 1650.0, 3200.0, order=2, sample_rate=sample_rate)
    voiced = raw * np.float32(0.32) + form1 * np.float32(0.85) + form2 * np.float32(0.62)

    env = adsr_envelope(
        n,
        attack_s=min(0.008, duration * 0.10),
        decay_s=min(0.09, duration * 0.30),
        sustain=0.78,
        release_s=min(0.035, duration * 0.22),
        sample_rate=sample_rate,
    )
    return (soft_clip(voiced * env, drive=1.85) * np.float32(0.82)).astype(np.float32)


def resample_pitch_time_compress(
    audio: np.ndarray,
    speed_factor: float = 1.2599210498948732,
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    """Resample audio by speed_factor (>1 = pitched higher AND time-compressed).

    For speed_factor = 2**(semitones/12):
      - 2**(4/12) ~= 1.2599 -> +4 semitones higher & 1.26x faster (time-compressed).
      - 2**(5/12) ~= 1.3348 -> +5 semitones higher & 1.33x faster.
    """
    arr = np.asarray(audio, dtype=np.float32)
    if arr.shape[0] < 2 or speed_factor <= 0.0:
        return arr.copy()

    # Anti-alias lowpass before down-stepping (speed_factor > 1)
    if speed_factor > 1.0:
        cutoff = min(0.45 * sample_rate / float(speed_factor), 0.46 * sample_rate)
        arr = lowpass_filter(arr, cutoff_hz=cutoff, order=4, sample_rate=sample_rate)

    n_in = arr.shape[0]
    n_out = max(1, int(round(n_in / float(speed_factor))))
    pos = np.linspace(0.0, float(n_in - 1), n_out, dtype=np.float64)
    idx0 = np.floor(pos).astype(np.int64)
    idx1 = np.minimum(n_in - 1, idx0 + 1)
    frac = (pos - idx0).astype(np.float32)

    if arr.ndim == 1:
        return (arr[idx0] * (1.0 - frac) + arr[idx1] * frac).astype(np.float32)

    frac_2d = frac[:, np.newaxis]
    return (arr[idx0] * (1.0 - frac_2d) + arr[idx1] * frac_2d).astype(np.float32)


def compute_sidechain_envelope(
    trigger_track: np.ndarray,
    duck_depth: float = 0.55,
    release_ms: float = 110.0,
    lowpass_hz: float | None = None,
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    """Compute a smooth kick/snare-triggered sidechain ducking gain envelope in [1-duck, 1]."""
    arr = np.asarray(trigger_track, dtype=np.float32)
    n = arr.shape[0]
    if n == 0:
        return np.ones(0, dtype=np.float32)

    mono = 0.5 * (arr[:, 0] + arr[:, 1]) if arr.ndim == 2 else arr
    sig = (
        lowpass_filter(mono, lowpass_hz, order=4, sample_rate=sample_rate)
        if lowpass_hz is not None
        else mono
    )

    block_size = max(1, int(0.002 * sample_rate))
    num_blocks = n // block_size
    if num_blocks == 0:
        return np.ones(n, dtype=np.float32)

    peaks = np.abs(sig[: num_blocks * block_size]).reshape(num_blocks, block_size).max(axis=1)
    max_lvl = float(peaks.max())
    if max_lvl < 1e-4:
        return np.ones(n, dtype=np.float32)

    threshold = max_lvl * 0.25
    min_gap = max(1, int(0.065 * sample_rate / block_size))
    onsets: list[int] = []
    last_blk = -min_gap
    for blk in np.flatnonzero(peaks >= threshold):
        blk_i = int(blk)
        if blk_i - last_blk >= min_gap:
            onsets.append(blk_i * block_size)
            last_blk = blk_i

    env = np.ones(n, dtype=np.float32)
    atk_n = max(1, int(0.0025 * sample_rate))
    rel_n = max(1, int((release_ms / 1000.0) * sample_rate))
    floor = float(np.clip(1.0 - duck_depth, 0.05, 1.0))

    atk_ramp = np.linspace(1.0, floor, atk_n, dtype=np.float32)
    t_rel = np.linspace(0.0, 1.0, rel_n, dtype=np.float32)
    rel_curve = floor + (1.0 - floor) * (1.0 - np.exp(-3.8 * t_rel)) / (1.0 - math.exp(-3.8))
    duck_shape = np.concatenate((atk_ramp, rel_curve))
    d_len = duck_shape.shape[0]

    for start in onsets:
        end = min(n, start + d_len)
        seg = duck_shape[: end - start]
        env[start:end] = np.minimum(env[start:end], seg)
    return env


# =============================================================================
# Genre-Authentic Brazilian Phonk Drums (Baile Kick, Pancadao Snare, Atabaque, Hat)
# =============================================================================


def synth_baile_kick(
    duration: float = 0.28,
    drive: float = 2.2,
    seed: int = 5101,
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    """Tight, punchy Brazilian phonk kick: 165->44 Hz drop over 35 ms + asymmetric tanh."""
    n = max(1, int(duration * sample_rate))
    t = np.arange(n, dtype=np.float64) / float(sample_rate)
    rng = np.random.default_rng(seed)

    # Fast exponential pitch drop 165 Hz -> 44 Hz over 35 ms into clean sub sustain
    sweep_s = 0.035
    prog = np.clip(t / sweep_s, 0.0, 1.0)
    f_env = 44.0 + (165.0 - 44.0) * np.exp(-5.4 * prog)
    f_env = np.where(t >= sweep_s, 44.0, f_env)
    phase = 2.0 * np.pi * np.cumsum(f_env) / float(sample_rate)
    body = np.sin(phase)

    # Crisp punchy beater transient (sine click + micro noise snap)
    click = np.sin(2.0 * np.pi * 1950.0 * t) * np.exp(-t / 0.0026) * 0.30
    snap_noise = highpass_filter(
        rng.standard_normal(n).astype(np.float32), 2100.0, order=2, sample_rate=sample_rate
    )
    snap = snap_noise * (np.exp(-t / 0.0022).astype(np.float32)) * np.float32(0.16)

    # Tight punchy decay so sub sustain hits cleanly without muddying sub-bass
    amp_env = np.exp(-t / 0.105) * np.minimum(1.0, t / 0.0012)
    fade_len = min(n, int(0.014 * sample_rate))
    if fade_len > 0:
        amp_env[-fade_len:] *= np.linspace(1.0, 0.0, fade_len)

    raw = ((body * 0.96 + click) * amp_env).astype(np.float32) + snap
    # Asymmetric tanh soft-clipping for warm 2nd-harmonic knock
    safe_drive = max(0.2, float(drive))
    bias = 0.12
    driven = np.tanh(raw * np.float32(safe_drive) + np.float32(bias)) - np.float32(math.tanh(bias))
    norm = max(0.25, float(math.tanh(safe_drive + bias) - math.tanh(bias)))
    return np.clip((driven / np.float32(norm)) * np.float32(0.95), -0.98, 0.98).astype(np.float32)


def synth_pancadao_snare(
    duration: float = 0.22,
    drive: float = 2.0,
    seed: int = 5201,
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    """Heavy Brazilian pancadao snare/clap: 215->145 Hz body, 0/11/23 ms clap taps & BP noise."""
    n = max(1, int(duration * sample_rate))
    t = np.arange(n, dtype=np.float64) / float(sample_rate)
    rng = np.random.default_rng(seed)

    # Snappy pitched body dropping 215 Hz -> 145 Hz
    f_body = 145.0 + (215.0 - 145.0) * np.exp(-t / 0.016)
    body_phase = 2.0 * np.pi * np.cumsum(f_body) / float(sample_rate)
    body = (
        np.sin(body_phase) * np.exp(-t / 0.048)
        + 0.22 * np.sin(2.0 * body_phase) * np.exp(-t / 0.018)
    ).astype(np.float32)

    # Layered multi-tap clap transients at 0 ms, 11 ms, and 23 ms
    clap_env = np.zeros(n, dtype=np.float64)
    for delay_ms, amp_w, tau_s in ((0.0, 0.95, 0.009), (11.0, 0.85, 0.010), (23.0, 1.00, 0.016)):
        dt = t - (delay_ms / 1000.0)
        clap_env += np.where(dt >= 0.0, amp_w * np.exp(-np.maximum(0.0, dt) / tau_s), 0.0)

    noise = rng.standard_normal(n).astype(np.float32)
    bp_noise = bandpass_filter(noise, 1100.0, 4500.0, order=2, sample_rate=sample_rate)
    air_noise = bandpass_filter(noise, 4500.0, 9200.0, order=2, sample_rate=sample_rate)

    tail_env = np.exp(-t / 0.068).astype(np.float32)
    clap_burst = bp_noise * clap_env.astype(np.float32)
    snare_body = body * np.float32(0.76)
    snare_tail = bp_noise * tail_env * np.float32(0.62) + air_noise * tail_env * np.float32(0.20)

    combined = snare_body + clap_burst * np.float32(0.72) + snare_tail
    attack = np.minimum(1.0, t / 0.0007).astype(np.float32)
    fade_len = min(n, int(0.012 * sample_rate))
    if fade_len > 0:
        attack[-fade_len:] *= np.linspace(1.0, 0.0, fade_len, dtype=np.float32)

    out = soft_clip(combined * attack, drive=drive)
    return (out * np.float32(0.90)).astype(np.float32)


def synth_atabaque_tom(
    pitch_hz: float = 115.0,
    duration: float = 0.26,
    drive: float = 1.6,
    seed: int = 5301,
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    """Deep Afro-Brazilian tamborzao/atabaque drum: 1.9x->1.0x skin sweep over 28 ms."""
    n = max(1, int(duration * sample_rate))
    t = np.arange(n, dtype=np.float64) / float(sample_rate)
    rng = np.random.default_rng(seed)

    # Pitch-swept resonant skin attack (1.9x pitch_hz -> pitch_hz over 28 ms)
    base_f = max(45.0, float(pitch_hz))
    sweep_s = 0.028
    prog = np.clip(t / sweep_s, 0.0, 1.0)
    f_env = base_f * (1.0 + 0.90 * np.exp(-4.8 * prog))
    f_env = np.where(t >= sweep_s, base_f, f_env)
    phase = 2.0 * np.pi * np.cumsum(f_env) / float(sample_rate)

    # Resonant drumhead fundamental + warm woody harmonic overtones
    fund = np.sin(phase)
    membrane = np.sin(phase * 1.58) * np.exp(-t / 0.036) * 0.28
    woody = np.sin(phase * 2.15) * np.exp(-t / 0.020) * 0.16

    # Crisp hand-slap transient on drumhead impact
    slap_raw = bandpass_filter(
        rng.standard_normal(n).astype(np.float32), 680.0, 2900.0, order=2, sample_rate=sample_rate
    )
    slap = slap_raw * (np.exp(-t / 0.0045).astype(np.float32)) * np.float32(0.24)

    amp_env = np.exp(-t / max(0.055, duration * 0.38)) * np.minimum(1.0, t / 0.0012)
    fade_len = min(n, int(0.015 * sample_rate))
    if fade_len > 0:
        amp_env[-fade_len:] *= np.linspace(1.0, 0.0, fade_len)

    raw = ((fund + membrane + woody) * amp_env).astype(np.float32) + slap
    return (soft_clip(raw, drive=drive) * np.float32(0.92)).astype(np.float32)


def synth_phonk_hat(
    duration: float = 0.07,
    open_hat: bool = False,
    seed: int = 5401,
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    """Crisp metallic high-passed phonk hat/shaker (> 6.5 kHz) with tight roll envelope."""
    actual_dur = max(duration, 0.20) if open_hat else max(0.025, duration)
    n = max(1, int(actual_dur * sample_rate))
    t = np.arange(n, dtype=np.float64) / float(sample_rate)
    rng = np.random.default_rng(seed)

    # Sharp 6-oscillator inharmonic metallic cluster + crisp noise
    metal = np.zeros(n, dtype=np.float64)
    for mf in (298.5, 442.0, 586.3, 795.4, 1054.0, 1412.7):
        metal += np.sign(np.sin(2.0 * np.pi * mf * t))
    metal /= 6.0

    noise = rng.standard_normal(n)
    raw = (0.48 * metal + 0.52 * noise).astype(np.float32)

    # Strictly high-passed above 6.5 kHz so 16th/32nd rolls cut sharply without wash
    crisp = highpass_filter(raw, 6500.0, order=3, sample_rate=sample_rate)
    crisp = lowpass_filter(crisp, 16200.0, order=2, sample_rate=sample_rate)

    tau = 0.085 if open_hat else min(0.024, actual_dur * 0.34)
    env = np.exp(-t / tau) * np.minimum(1.0, t / 0.0006)
    fade_len = min(n, int(0.006 * sample_rate))
    if fade_len > 0:
        env[-fade_len:] *= np.linspace(1.0, 0.0, fade_len)

    return (soft_clip(crisp * env.astype(np.float32), drive=1.35) * np.float32(0.62)).astype(
        np.float32
    )


# =============================================================================
# Groovebox Perform FX & Transition Macros (Tape Stop, Beat Repeat, Speaker Flavor)
# =============================================================================


def _catmull_rom_resample(src: np.ndarray, positions: np.ndarray) -> np.ndarray:
    """Evaluate 1D float64 signal at fractional sample positions using Catmull-Rom cubic."""
    n = src.shape[0]
    pos = np.clip(positions, 0.0, float(max(0, n - 1)))
    i1 = np.floor(pos).astype(np.int64)
    frac = pos - i1
    i0 = np.clip(i1 - 1, 0, n - 1)
    i2 = np.clip(i1 + 1, 0, n - 1)
    i3 = np.clip(i1 + 2, 0, n - 1)

    p0 = src[i0]
    p1 = src[i1]
    p2 = src[i2]
    p3 = src[i3]
    f2 = frac * frac
    f3 = f2 * frac
    out = 0.5 * (
        (2.0 * p1)
        + (-p0 + p2) * frac
        + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * f2
        + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * f3
    )
    return out.astype(np.float32)


def effect_tape_stop(
    audio: np.ndarray,
    stop_beats: float,
    bpm: float,
    curve: float = 2.2,
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    """Decelerate playback to a vinyl/tape halt over the final stop_beats with clean fade."""
    arr = np.asarray(audio, dtype=np.float32)
    n = arr.shape[0]
    if n < 8 or stop_beats <= 0.0 or bpm <= 0.0:
        return arr.copy()

    stop_n = min(n, max(16, int(round(float(stop_beats) * (60.0 / float(bpm)) * sample_rate))))
    stop_start = n - stop_n
    safe_curve = max(0.5, float(curve))

    u = np.linspace(0.0, 1.0, stop_n, dtype=np.float64)
    speed = np.power(np.maximum(0.0, 1.0 - u), safe_curve)
    offsets = np.cumsum(speed) - speed[0]
    read_pos = float(stop_start) + offsets

    # Smooth fade-out over the final 18% as tape speed reaches zero (zero DC click)
    fade_len = max(8, int(stop_n * 0.18))
    tail_env = np.ones(stop_n, dtype=np.float32)
    tail_env[-fade_len:] = (
        0.5 * (1.0 + np.cos(np.linspace(0.0, np.pi, fade_len, dtype=np.float32)))
    )

    out = arr.copy()
    if arr.ndim == 1:
        stopped = _catmull_rom_resample(arr.astype(np.float64), read_pos)
        out[stop_start:] = stopped * tail_env
        return out

    for ch in range(arr.shape[1]):
        stopped = _catmull_rom_resample(arr[:, ch].astype(np.float64), read_pos)
        out[stop_start:, ch] = stopped * tail_env
    return out


def effect_beat_repeat(
    audio: np.ndarray,
    repeat_samples: int,
    num_repeats: int = 4,
    filter_rise: bool = True,
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    """Capture a click-free Hann-windowed slice and repeat it with optional rising filter."""
    arr = np.asarray(audio, dtype=np.float32)
    n = arr.shape[0]
    r_len = max(16, min(n, int(repeat_samples)))
    reps = max(1, int(num_repeats))
    if n == 0:
        return arr.copy()

    total_rep = min(n, r_len * reps)
    win_start = max(0, n - total_rep)
    chunk = arr[win_start : win_start + r_len].copy()

    # Apply 3 ms Hann fade edges on captured slice so every repeat boundary is 100% click-free
    xf = min(r_len // 4, max(2, int(round(0.003 * sample_rate))))
    if xf > 1:
        edge = (0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, xf, dtype=np.float32))))
        if arr.ndim == 2:
            chunk[:xf] *= edge[:, np.newaxis]
            chunk[-xf:] *= edge[::-1, np.newaxis]
        else:
            chunk[:xf] *= edge
            chunk[-xf:] *= edge[::-1]

    repeated = np.tile(chunk, (reps, 1)) if arr.ndim == 2 else np.tile(chunk, reps)
    repeated = repeated[:total_rep].astype(np.float32, copy=True)

    if filter_rise and total_rep >= 32:
        # Rising resonant filter sweep + subtle HPF lift across the repeat stutter
        repeated = lowpass_sweep(
            repeated, start_hz=950.0, end_hz=10500.0, order=3, sample_rate=sample_rate
        )
        hp_curve = np.geomspace(110.0, 780.0, total_rep)
        repeated = highpass_sweep(repeated, hp_curve, order=2, sample_rate=sample_rate)

    out = arr.copy()
    out[win_start : win_start + total_rep] = repeated
    return out


def effect_speaker_flavor(
    audio: np.ndarray,
    mode: str = "radio",
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    """Vintage speaker coloration ('radio', 'boombox', or 'cassette') for breakdowns/intros."""
    arr = np.asarray(audio, dtype=np.float32)
    if arr.size == 0:
        return arr.copy()

    flavor = mode.strip().lower()
    if flavor == "radio":
        colored = bandpass_filter(arr, 520.0, 3200.0, order=3, sample_rate=sample_rate)
        colored = biquad_bandpass(colored, center_hz=1550.0, q_factor=0.95, sample_rate=sample_rate)
        # Narrow stereo field slightly for authentic vintage radio speaker focus
        if colored.ndim == 2:
            mid = 0.5 * (colored[:, 0] + colored[:, 1])
            side = 0.5 * (colored[:, 0] - colored[:, 1]) * np.float32(0.35)
            colored = np.column_stack((mid + side, mid - side)).astype(np.float32)
        return (soft_clip(colored * np.float32(1.45), drive=2.1) * np.float32(0.92)).astype(
            np.float32
        )

    if flavor == "boombox":
        colored = bandpass_filter(arr, 135.0, 7600.0, order=2, sample_rate=sample_rate)
        bump = biquad_bandpass(colored, center_hz=240.0, q_factor=1.2, sample_rate=sample_rate)
        mixed = colored * np.float32(0.84) + bump * np.float32(0.30)
        return (soft_clip(mixed * np.float32(1.25), drive=1.8) * np.float32(0.94)).astype(
            np.float32
        )

    if flavor == "cassette":
        colored = highpass_filter(arr, 85.0, order=2, sample_rate=sample_rate)
        colored = lowpass_filter(colored, 6200.0, order=3, sample_rate=sample_rate)
        wobbled = effect_tape_wobble(
            colored,
            wow_rate=0.55,
            wow_depth=0.0022,
            flutter_rate=6.2,
            flutter_depth=0.0007,
            sample_rate=sample_rate,
        )
        return (soft_clip(wobbled * np.float32(1.20), drive=1.65) * np.float32(0.94)).astype(
            np.float32
        )

    raise ValueError(f"Unknown speaker flavor {mode!r}; expected 'radio', 'boombox', or 'cassette'")


# =============================================================================
# Drum Bus Dynamics: Dual-Envelope Transient Shaper & Parallel Drum Glue
# =============================================================================


def _one_pole_envelope(
    signal_1d: np.ndarray,
    tau_s: float,
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    """Causal 1-pole exponential envelope smoother (SciPy lfilter w/ vectorized FFT fallback)."""
    x = np.asarray(signal_1d, dtype=np.float64)
    n = x.shape[0]
    if n == 0:
        return np.zeros(0, dtype=np.float64)

    safe_tau = max(1e-5, float(tau_s))
    alpha = math.exp(-1.0 / (safe_tau * float(sample_rate)))
    b_gain = 1.0 - alpha

    if scipy_signal is not None:
        return scipy_signal.lfilter([b_gain], [1.0, -alpha], x)

    # Pure-NumPy causal exponential kernel convolution via FFT (zero Python loops)
    k_len = min(n, max(16, int(math.ceil(6.0 * safe_tau * float(sample_rate)))))
    kernel = b_gain * np.power(alpha, np.arange(k_len, dtype=np.float64))
    n_fft = 1 << int(math.ceil(math.log2(n + k_len)))
    conv = np.fft.irfft(
        np.fft.rfft(x, n=n_fft) * np.fft.rfft(kernel, n=n_fft),
        n=n_fft,
    )[:n]
    return np.maximum(0.0, conv)


def transient_shaper(
    audio: np.ndarray,
    attack_boost: float = 0.35,
    sustain_cut: float = 0.25,
    fast_ms: float = 3.2,
    slow_ms: float = 38.0,
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    """Dual fast/slow envelope transient shaper accentuating attack and tightening tails.

    Uses stereo-linked fast and slow exponential followers so transient onsets
    (`env_fast > env_slow`) receive crisp punch while boxy room/sustain tails
    (`env_slow > env_fast`) are cleanly tightened without increasing peak clipping.
    """
    arr = np.asarray(audio, dtype=np.float32)
    n = arr.shape[0]
    if n == 0 or (abs(attack_boost) < 1e-6 and abs(sustain_cut) < 1e-6):
        return arr.copy()

    in_peak = float(np.max(np.abs(arr)))
    if in_peak < 1e-7:
        return arr.copy()

    rect = (
        np.max(np.abs(arr), axis=1).astype(np.float64)
        if arr.ndim == 2
        else np.abs(arr).astype(np.float64)
    )

    f_ms = max(0.4, float(fast_ms))
    s_ms = max(f_ms * 2.5, float(slow_ms))
    env_fast = _one_pole_envelope(rect, f_ms * 0.001, sample_rate=sample_rate)
    env_slow = _one_pole_envelope(rect, s_ms * 0.001, sample_rate=sample_rate)

    denom = np.maximum(env_fast, env_slow) + 1e-4
    diff_norm = (env_fast - env_slow) / denom
    attack_env = np.maximum(0.0, diff_norm)
    sustain_env = np.maximum(0.0, -diff_norm)

    # Smooth exponential gain curve: positive attack_boost lifts stick/beater snap;
    # positive sustain_cut tightens decaying room tails cleanly.
    atk_clamped = float(np.clip(attack_boost, -0.85, 1.5))
    sus_clamped = float(np.clip(sustain_cut, -0.85, 1.5))
    raw_gain = np.exp(atk_clamped * 1.15 * attack_env - sus_clamped * 1.45 * sustain_env)
    gain = _one_pole_envelope(raw_gain, 0.001, sample_rate=sample_rate).astype(np.float32)

    shaped = arr * (gain[:, np.newaxis] if arr.ndim == 2 else gain)

    # Transparent soft peak-ceiling guard so shaping never raises peak clipping
    ceiling = min(0.985, max(in_peak, 1e-5))
    out_peak = float(np.max(np.abs(shaped)))
    if out_peak > ceiling:
        knee = ceiling * 0.86
        head = max(1e-5, ceiling - knee)
        abs_s = np.abs(shaped)
        over = np.maximum(0.0, abs_s - knee)
        limited_mag = np.where(
            abs_s > knee,
            knee + head * np.tanh(over / np.float32(head)),
            abs_s,
        )
        shaped = np.sign(shaped) * limited_mag

    return shaped.astype(np.float32)


def parallel_drum_glue(
    audio: np.ndarray,
    threshold_db: float = -18.0,
    ratio: float = 4.5,
    wet: float = 0.32,
    attack_ms: float = 5.0,
    release_ms: float = 65.0,
    knee_db: float = 6.0,
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    """'New York' parallel drum bus compression blending a punchy soft-knee wet bus."""
    arr = np.asarray(audio, dtype=np.float32)
    n = arr.shape[0]
    w = float(np.clip(wet, 0.0, 1.0))
    if n == 0 or w <= 0.0:
        return arr.copy()

    in_peak = float(np.max(np.abs(arr)))
    if in_peak < 1e-7:
        return arr.copy()

    rect = (
        np.max(np.abs(arr), axis=1).astype(np.float64)
        if arr.ndim == 2
        else np.abs(arr).astype(np.float64)
    )
    e_att = _one_pole_envelope(rect, max(0.5, float(attack_ms)) * 0.001, sample_rate=sample_rate)
    e_rel = _one_pole_envelope(rect, max(8.0, float(release_ms)) * 0.001, sample_rate=sample_rate)
    env = _one_pole_envelope(
        np.maximum(e_att, e_rel * 0.96),
        max(0.5, float(attack_ms)) * 0.001,
        sample_rate=sample_rate,
    )

    # Quadratic soft-knee gain reduction computer
    env_db = 20.0 * np.log10(np.maximum(env, 1e-6))
    safe_ratio = max(1.0, float(ratio))
    slope = 1.0 - (1.0 / safe_ratio)
    k_db = max(0.5, float(knee_db))
    half_k = 0.5 * k_db
    over = env_db - float(threshold_db)

    gr_db = np.where(
        over <= -half_k,
        0.0,
        np.where(
            over < half_k,
            -slope * np.square(over + half_k) / (2.0 * k_db),
            -slope * over,
        ),
    )

    # Automatic makeup gain so the compressed bus sits thickly beneath the dry kit
    makeup_db = max(0.0, -float(threshold_db) * slope * 0.48)
    comp_gain = np.power(10.0, (gr_db + makeup_db) / 20.0).astype(np.float32)

    wet_raw = arr * (comp_gain[:, np.newaxis] if arr.ndim == 2 else comp_gain)
    wet_bus = soft_clip(wet_raw, drive=1.22)

    # Classic NY parallel blend: preserve dry punch while folding compressed glue underneath
    dry_scale = np.float32(1.0 - 0.25 * w)
    mixed = arr * dry_scale + wet_bus * np.float32(w)

    # Prevent unintended peak overflow while preserving glued RMS lift
    ceiling = min(0.985, max(in_peak * 1.04, 0.92))
    out_peak = float(np.max(np.abs(mixed)))
    if out_peak > ceiling:
        mixed = (mixed * np.float32(ceiling / out_peak)).astype(np.float32)
    return mixed.astype(np.float32)


# =============================================================================
# Batch 3 DSP: Slice & Reverse, Reverse-Swell Suction, Multiband & Stereo Sculpt
# =============================================================================


def slice_and_reverse(
    audio: np.ndarray,
    slices: int = 16,
    reverse_indices: Optional[Sequence[int]] = None,
    fade_ms: float = 3.0,
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    """Split audio into equal rhythmic slices and reverse chosen slices w/ 3 ms Hann edges."""
    arr = np.asarray(audio, dtype=np.float32)
    n = arr.shape[0]
    n_slices = max(1, int(slices))
    if n < 4 or n_slices <= 0:
        return arr.copy()

    if reverse_indices is None:
        if n_slices >= 4:
            rev_set = {n_slices - 4, n_slices - 2, n_slices - 1}
        else:
            rev_set = {n_slices - 1}
    else:
        rev_set = set()
        for raw_idx in reverse_indices:
            idx = int(raw_idx)
            if idx < 0:
                idx = n_slices + idx
            if 0 <= idx < n_slices:
                rev_set.add(idx)

    if not rev_set:
        return arr.copy()

    bounds = [int(round(i * n / float(n_slices))) for i in range(n_slices + 1)]
    out = arr.copy()
    xf_target = max(2, int(round(max(0.5, float(fade_ms)) * 0.001 * float(sample_rate))))

    for s_idx in sorted(rev_set):
        s0 = bounds[s_idx]
        s1 = bounds[s_idx + 1]
        seg_len = s1 - s0
        if seg_len < 4:
            continue

        rev = arr[s0:s1][::-1].copy()
        xf = min(seg_len // 3, xf_target)
        if xf >= 2:
            edge = (0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, xf, dtype=np.float32))))
            edge_w = edge[:, np.newaxis] if arr.ndim == 2 else edge
            inv_w = np.float32(1.0) - edge_w

            # Smooth Hann crossfade with unreversed neighbor, or fade-to-zero if adjacent
            if (s_idx - 1) not in rev_set and s_idx > 0:
                rev[:xf] = arr[s0 : s0 + xf] * inv_w + rev[:xf] * edge_w
            else:
                rev[:xf] *= edge_w

            if (s_idx + 1) not in rev_set and s_idx < n_slices - 1:
                rev[-xf:] = rev[-xf:] * inv_w + arr[s1 - xf : s1] * edge_w
            else:
                rev[-xf:] *= edge_w[::-1]

        out[s0:s1] = rev

    return out.astype(np.float32)


def effect_reverse_swell(
    source_hit: np.ndarray,
    duration_samples: int,
    curve: float = 2.4,
    reverb_tail: bool = True,
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    """Reverse a snare or chord transient into an exponential suction swell into a drop."""
    arr = np.asarray(source_hit, dtype=np.float32)
    dur = max(1, int(duration_samples))
    was_mono = arr.ndim == 1
    if arr.size == 0:
        return make_mono_buffer(dur) if was_mono else make_stereo_buffer(dur)

    in_peak = float(np.max(np.abs(arr)))
    if in_peak < 1e-7:
        return make_mono_buffer(dur) if was_mono else make_stereo_buffer(dur)

    # Fit source hit at the start of a dur-length buffer so its decay/reverb tail fills dur
    stereo_src = to_stereo(arr) if was_mono else arr
    padded = make_stereo_buffer(dur)
    n_copy = min(dur, stereo_src.shape[0])
    padded[:n_copy] = stereo_src[:n_copy]

    if reverb_tail and dur >= 64:
        tailed = stereo_reverb_swell(
            padded,
            wet_curve=0.68,
            feedback=0.84,
            damp=0.35,
            sample_rate=sample_rate,
        )
    else:
        tailed = padded

    # Reverse in time so reverb tail grows from silence into the reversed transient snap
    reversed_buf = tailed[::-1].copy()

    u = np.linspace(0.0, 1.0, dur, dtype=np.float64)
    safe_curve = max(0.3, float(curve))
    suction_env = np.power(u, safe_curve).astype(np.float32)

    # Tiny anti-click release right at the drop boundary so Beat 1 hits cleanly
    end_fade = min(dur // 10, max(2, int(round(0.003 * float(sample_rate)))))
    if end_fade >= 2:
        suction_env[-end_fade:] *= (
            0.5 * (1.0 + np.cos(np.linspace(0.0, np.pi, end_fade, dtype=np.float32)))
        )

    swelled = reversed_buf * suction_env[:, np.newaxis]
    out_peak = float(np.max(np.abs(swelled)))
    target_peak = min(0.95, in_peak)
    if out_peak > 1e-7:
        swelled = (swelled * np.float32(target_peak / out_peak)).astype(np.float32)

    if was_mono:
        return (0.5 * (swelled[:, 0] + swelled[:, 1])).astype(np.float32)
    return swelled.astype(np.float32)


def _zero_phase_lowpass(
    audio: np.ndarray,
    cutoff_hz: float,
    order: int = 3,
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    """Zero-phase Linkwitz-Riley-style low-pass filter (SciPy sosfiltfilt w/ exact NumPy FFT)."""
    arr = np.asarray(audio, dtype=np.float64)
    n = arr.shape[0]
    if n == 0:
        return arr.astype(np.float32)

    nyquist = 0.5 * float(sample_rate)
    fc = float(np.clip(cutoff_hz, 20.0, nyquist * 0.96))
    safe_order = max(1, int(order))

    if scipy_signal is not None:
        sos = scipy_signal.butter(safe_order, fc / nyquist, btype="low", output="sos")
        padlen = 3 * (2 * sos.shape[0] + 1)
        if n > padlen:
            return scipy_signal.sosfiltfilt(sos, arr, axis=0).astype(np.float32)

    # Pure-NumPy exact zero-phase squared Butterworth magnitude response (LR2*order)
    pad = min(4096, max(256, n))
    n_fft = 1 << int(math.ceil(math.log2(n + pad)))
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / float(sample_rate))
    h_sq = 1.0 / (1.0 + np.power(freqs / fc, 2 * safe_order))
    if arr.ndim == 1:
        spec = np.fft.rfft(arr, n=n_fft)
        return np.fft.irfft(spec * h_sq, n=n_fft)[:n].astype(np.float32)

    spec = np.fft.rfft(arr, n=n_fft, axis=0)
    return np.fft.irfft(spec * h_sq[:, np.newaxis], n=n_fft, axis=0)[:n].astype(np.float32)


def multiband_split(
    audio: np.ndarray,
    low_hz: float = 120.0,
    high_hz: float = 2800.0,
    order: int = 3,
    sample_rate: int = SAMPLE_RATE,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Phase-coherent zero-phase 3-band crossover returning (low, mid, high) summing cleanly."""
    arr = np.asarray(audio, dtype=np.float32)
    if arr.shape[0] == 0:
        empty = arr.copy()
        return empty, empty.copy(), empty.copy()

    nyquist = 0.5 * float(sample_rate)
    lo = float(np.clip(low_hz, 25.0, nyquist * 0.85))
    hi = float(np.clip(high_hz, lo + 40.0, nyquist * 0.95))

    low = _zero_phase_lowpass(arr, cutoff_hz=lo, order=order, sample_rate=sample_rate)
    rest = (arr - low).astype(np.float32)
    mid = _zero_phase_lowpass(rest, cutoff_hz=hi, order=order, sample_rate=sample_rate)
    high = (rest - mid).astype(np.float32)
    return low, mid, high


def stereo_width_sculpt(
    audio: np.ndarray,
    sub_mono_hz: float = 120.0,
    mid_width: float = 1.18,
    high_width: float = 1.40,
    high_hz: float = 2800.0,
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    """Enforce pure mono below sub_mono_hz while widening mid & high stereo cleanly (M/S)."""
    arr = np.asarray(audio, dtype=np.float32)
    if arr.shape[0] == 0:
        return make_stereo_buffer(0)
    stereo = to_stereo(arr) if arr.ndim == 1 else arr
    in_peak = float(np.max(np.abs(stereo)))

    low, mid, high = multiband_split(
        stereo,
        low_hz=sub_mono_hz,
        high_hz=high_hz,
        order=3,
        sample_rate=sample_rate,
    )

    # 1) Pure mono sub (< sub_mono_hz): zero L-R side content
    low_m = np.float32(0.5) * (low[:, 0] + low[:, 1])
    low_mono = np.column_stack((low_m, low_m)).astype(np.float32)

    def _scale_ms(band: np.ndarray, width: float) -> np.ndarray:
        w = float(np.clip(width, 0.0, 2.5))
        m_sig = np.float32(0.5) * (band[:, 0] + band[:, 1])
        s_sig = np.float32(0.5) * (band[:, 0] - band[:, 1]) * np.float32(w)
        return np.column_stack((m_sig + s_sig, m_sig - s_sig)).astype(np.float32)

    # 2) Preserve Mid identically (100% mono-sum phase-safe) while scaling Side cleanly
    mid_wide = _scale_ms(mid, mid_width)
    high_wide = _scale_ms(high, high_width)
    out = (low_mono + mid_wide + high_wide).astype(np.float32)

    # Gentle ceiling guard if extreme widening pushes peaks past headroom
    ceiling = min(0.99, max(in_peak * 1.15, 0.96))
    out_peak = float(np.max(np.abs(out)))
    if out_peak > ceiling and in_peak > 1e-6:
        out = (out * np.float32(ceiling / out_peak)).astype(np.float32)
    return out.astype(np.float32)


# =============================================================================
# Batch 4 Organic Rock / Metal DSP: Physical Guitar, Tube Amp/Cab & Drum Room
# =============================================================================


def _karplus_strong_string(  # pylint: disable=too-many-arguments,too-many-locals
    freq: float,
    num_samples: int,
    *,
    tau_s: float = 0.85,
    damping: float = 0.20,
    brightness: float = 0.82,
    pick_pos: float = 0.16,
    rng: np.random.Generator,
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    """Fast period-vectorized Karplus-Strong physical waveguide string oscillator."""
    n = max(1, int(num_samples))
    safe_f = float(np.clip(freq, 28.0, float(sample_rate) * 0.24))
    exact_period = float(sample_rate) / safe_f
    delay_n = max(4, int(math.floor(exact_period)))
    frac = exact_period - float(delay_n)

    # Initial plucked-string excitation: triangular string displacement (rich fundamental/low
    # harmonics) blended with bridge-position comb-filtered plectrum noise burst.
    br = float(np.clip(brightness, 0.1, 1.0))
    phase_exc = np.linspace(0.0, 1.0, delay_n, endpoint=False, dtype=np.float64)
    # Physical triangular string pluck shape at pick_pos (natural 1/k^2 harmonic rolloff)
    p_pos = float(np.clip(pick_pos, 0.06, 0.45))
    tri_disp = np.where(
        phase_exc < p_pos,
        phase_exc / p_pos,
        (1.0 - phase_exc) / max(1e-4, 1.0 - p_pos),
    )
    tri_disp = 2.0 * tri_disp - 1.0

    noise_exc = rng.standard_normal(delay_n).astype(np.float64)
    smooth_passes = 2 if br >= 0.85 else (3 if br >= 0.65 else 4)
    alpha_exc = 0.28 + 0.34 * (1.0 - br)
    for _ in range(smooth_passes):
        if delay_n >= 4:
            noise_exc = (1.0 - alpha_exc) * noise_exc + alpha_exc * np.roll(noise_exc, 1)
    comb_lag = max(1, min(delay_n - 1, int(round(p_pos * delay_n))))
    noise_exc = noise_exc - 0.58 * np.roll(noise_exc, comb_lag)
    n_pk = float(np.max(np.abs(noise_exc)))
    if n_pk > 1e-9:
        noise_exc /= n_pk

    exc = 0.64 * tri_disp + (0.24 + 0.22 * br) * noise_exc
    exc -= float(np.mean(exc))
    peak = float(np.max(np.abs(exc)))
    if peak > 1e-9:
        exc /= peak

    # Pitch-independent per-period exponential decay & first-order string damping
    damp = float(np.clip(damping, 0.04, 0.78))
    loop_gain = math.exp(-float(delay_n) / max(1e-4, float(tau_s) * float(sample_rate)))

    out = np.empty(n, dtype=np.float64)
    ring = exc.copy()
    last_val = 0.0
    pos = 0

    while pos < n:
        take = min(delay_n, n - pos)
        out[pos : pos + take] = ring[:take]
        pos += take
        if pos >= n:
            break

        # Fractional-delay linear interpolation + one-pole string loss filter (vectorized)
        prev = np.empty(delay_n, dtype=np.float64)
        prev[0] = last_val
        prev[1:] = ring[:-1]
        delayed = (1.0 - frac) * ring + frac * prev

        prev_d = np.empty(delay_n, dtype=np.float64)
        prev_d[0] = last_val
        prev_d[1:] = delayed[:-1]
        ring = ((1.0 - damp) * delayed + damp * prev_d) * loop_gain
        last_val = float(delayed[-1])

    return out.astype(np.float32)


def synth_metal_guitar(  # pylint: disable=too-many-arguments,too-many-locals
    freq: float,
    duration: float = 0.28,
    articulation: str = "open",
    *,
    pick_direction: str = "down",
    velocity: float = 1.0,
    chord_mode: str = "power",
    slide_to_freq: Optional[float] = None,
    slide_semitones: float = -2.0,
    bend_semitones: float = 0.0,
    vibrato_hz: float = 5.8,
    vibrato_depth: float = 0.0,
    harmonic_mult: float = 3.0,
    seed: int = 4101,
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    """Keyswitch-driven Karplus-Strong metal guitar & power-chord physical voice.

    Articulations:
    - ``"mute"``: Tight palm-muted chug with heavy damping & woody bridge thump.
    - ``"open"``: Ringing power chord (root + 5th + octave) or lead sustain.
    - ``"accent"``: Hard down-pick attack transient with string-deflection pitch settle.
    - ``"pinch"``: Squealing harmonic overtone with expressive metal vibrato.
    - ``"slide"``: Continuous pitch slide with fret-wire friction noise.
    """
    n = max(16, int(round(max(0.015, float(duration)) * float(sample_rate))))
    art = articulation.strip().lower()
    if art not in ("mute", "open", "accent", "pinch", "slide"):
        raise ValueError(
            f"Unknown guitar articulation {articulation!r}; "
            "expected 'mute', 'open', 'accent', 'pinch', or 'slide'"
        )
    pick_dir = pick_direction.strip().lower()
    if pick_dir not in ("down", "up"):
        raise ValueError(f"Unknown pick_direction {pick_direction!r}; expected 'down' or 'up'")

    vel = float(np.clip(velocity, 0.15, 1.35))
    rng = np.random.default_rng(int(seed))
    t = np.arange(n, dtype=np.float64) / float(sample_rate)

    # Chord interval voicing: power (root+5th+oct), fifth, octave, or single string
    mode = chord_mode.strip().lower()
    if art == "pinch" or mode == "single":
        intervals = ((1.0, 1.00),)
    elif mode == "fifth":
        intervals = ((1.0, 0.72), (1.498307, 0.52))
    elif mode == "octave":
        intervals = ((1.0, 0.74), (2.0, 0.56))
    elif art == "mute":
        # Tight palm mutes emphasize root + 5th with restrained octave
        intervals = ((1.0, 0.78), (1.498307, 0.54), (2.0, 0.24))
    else:
        intervals = ((1.0, 0.72), (1.498307, 0.56), (2.0, 0.44))

    # Down-pick vs up-pick micro-timbre & string rake ordering
    is_down = pick_dir == "down"
    pick_pos_base = 0.14 if is_down else 0.19
    pick_gain = 1.04 if is_down else 0.95
    rake_ms = 0.0028 if art == "mute" else 0.0042

    # Instantaneous pitch ratio curve for accent settle, slide, bend, or pinch vibrato
    ratio_curve = np.ones(n, dtype=np.float64)
    has_pitch_mod = False

    if art == "accent":
        # Heavy pick deflection starts ~18 cents sharp and settles within ~18 ms
        cents_deflect = (16.0 + 6.0 * vel) * np.exp(-t / 0.012)
        ratio_curve *= np.power(2.0, cents_deflect / 1200.0)
        has_pitch_mod = True

    if art == "slide":
        if slide_to_freq is not None and slide_to_freq > 20.0:
            target_ratio = float(slide_to_freq) / max(20.0, float(freq))
        else:
            target_ratio = 2.0 ** (float(slide_semitones) / 12.0)
        prog = np.clip((t - float(duration) * 0.14) / max(0.025, float(duration) * 0.68), 0.0, 1.0)
        smooth_p = prog * prog * (3.0 - 2.0 * prog)
        ratio_curve *= np.power(target_ratio, smooth_p)
        has_pitch_mod = True

    if abs(bend_semitones) > 1e-4:
        prog = np.clip((t - float(duration) * 0.10) / max(0.03, float(duration) * 0.45), 0.0, 1.0)
        smooth_p = prog * prog * (3.0 - 2.0 * prog)
        ratio_curve *= np.power(2.0, (float(bend_semitones) * smooth_p) / 12.0)
        has_pitch_mod = True

    eff_vib_depth = float(vibrato_depth)
    if art == "pinch" and eff_vib_depth <= 0.0:
        eff_vib_depth = 0.42  # Classic wide pinch-harmonic squeal vibrato (semitones)
    if eff_vib_depth > 1e-4:
        vib_delay = 0.045 if art == "pinch" else min(0.09, float(duration) * 0.25)
        vib_onset = np.clip((t - vib_delay) / max(0.03, min(0.10, float(duration) * 0.28)), 0.0, 1.0)
        vib_st = eff_vib_depth * vib_onset * np.sin(2.0 * np.pi * float(vibrato_hz) * t)
        ratio_curve *= np.power(2.0, vib_st / 12.0)
        has_pitch_mod = True

    # Configure waveguide physics per articulation
    if art == "mute":
        tau_s = 0.072
        damping = 0.48
        brightness = 0.62 + 0.18 * min(1.0, vel)
    elif art == "accent":
        tau_s = max(0.65, float(duration) * 1.65)
        damping = 0.15
        brightness = 0.96
    elif art == "pinch":
        tau_s = max(0.95, float(duration) * 2.2)
        damping = 0.10
        brightness = 0.98
    elif art == "slide":
        tau_s = max(0.55, float(duration) * 1.4)
        damping = 0.20
        brightness = 0.84
    else:  # "open"
        tau_s = max(0.85, float(duration) * 1.9)
        damping = 0.17
        brightness = 0.88

    if has_pitch_mod:
        read_pos = np.cumsum(ratio_curve) - ratio_curve[0]
        synth_n = max(n + 8, int(math.ceil(float(read_pos[-1]))) + 12)
    else:
        read_pos = None
        synth_n = n

    mix = np.zeros(n, dtype=np.float64)
    num_strings = len(intervals)
    for idx, (int_ratio, weight) in enumerate(intervals):
        # Slight natural string detuning (+/- 3.5 cents) prevents sterile phase lock
        detune = 2.0 ** (float(rng.uniform(-3.5, 3.5)) / 1200.0) if idx > 0 else 1.0
        str_freq = float(freq) * int_ratio * detune
        str_pick = float(np.clip(pick_pos_base + 0.02 * idx, 0.08, 0.36))

        if art == "pinch":
            # Squealing pinch harmonic node lifted into the singing metal squeal register (> 520 Hz)
            h_mult = max(2.0, float(harmonic_mult))
            while str_freq * h_mult < 520.0 and h_mult < 12.0:
                h_mult *= 2.0
            squeal_hz = str_freq * h_mult
            squeal = _karplus_strong_string(
                squeal_hz,
                synth_n,
                tau_s=tau_s,
                damping=0.07,
                brightness=0.98,
                pick_pos=0.10,
                rng=rng,
                sample_rate=sample_rate,
            ).astype(np.float64)
            squeal_oct = _karplus_strong_string(
                min(float(sample_rate) * 0.20, squeal_hz * 2.0),
                synth_n,
                tau_s=tau_s * 0.85,
                damping=0.09,
                brightness=0.96,
                pick_pos=0.12,
                rng=rng,
                sample_rate=sample_rate,
            ).astype(np.float64)
            under = _karplus_strong_string(
                str_freq,
                synth_n,
                tau_s=0.12,
                damping=0.44,
                brightness=0.55,
                pick_pos=0.20,
                rng=rng,
                sample_rate=sample_rate,
            ).astype(np.float64)
            # Singing resonant sustain harmonic core for unmistakable metal pinch squeal
            t_ext = np.arange(synth_n, dtype=np.float64) / float(sample_rate)
            ring_core = (
                0.38 * np.sin(2.0 * np.pi * squeal_hz * t_ext)
                + 0.24 * np.sin(2.0 * np.pi * (squeal_hz * 2.0) * t_ext)
            ) * np.exp(-t_ext / max(0.35, tau_s * 0.85))
            raw_str = 0.72 * squeal + 0.34 * squeal_oct + 0.12 * under + ring_core
        else:
            raw_str = _karplus_strong_string(
                str_freq,
                synth_n,
                tau_s=tau_s * (1.0 - 0.12 * idx),
                damping=damping + 0.03 * idx,
                brightness=brightness,
                pick_pos=str_pick,
                rng=rng,
                sample_rate=sample_rate,
            ).astype(np.float64)

        if read_pos is not None:
            pitched = _catmull_rom_resample(raw_str, read_pos).astype(np.float64)
        else:
            pitched = raw_str[:n]

        # Authentic down-stroke (low->high) vs up-stroke (high->low) string rake micro-stagger
        rake_order = idx if is_down else (num_strings - 1 - idx)
        delay_samp = int(round(rake_order * rake_ms * float(sample_rate)))
        if 0 < delay_samp < n:
            mix[delay_samp:] += pitched[: n - delay_samp] * weight
        else:
            mix += pitched * weight

    # Crisp plectrum attack transient (sharper on down-pick & accent; thumb-chirp on pinch)
    pick_noise = rng.standard_normal(n).astype(np.float32)
    pick_bp = bandpass_filter(
        pick_noise,
        1400.0 if is_down else 1850.0,
        5800.0 if art == "accent" else 4600.0,
        order=2,
        sample_rate=sample_rate,
    ).astype(np.float64)
    pick_tau = 0.0042 if art == "accent" else (0.0028 if art == "mute" else 0.0034)
    pick_amt = 0.56 if art == "accent" else (0.34 if art == "mute" else 0.28)
    mix += pick_bp * np.exp(-t / pick_tau) * pick_amt * vel

    if art == "mute":
        # Woody palm-damped low-mid bridge thump (115-260 Hz) + tight rhythmic gate
        thump_f = max(90.0, min(210.0, float(freq) * 1.95))
        thump = np.sin(2.0 * np.pi * thump_f * t) * np.exp(-t / 0.028) * 0.36
        mute_env = np.exp(-t / max(0.042, min(0.095, float(duration) * 0.55)))
        mix = mix * (0.32 + 0.68 * mute_env) + thump
    elif art == "slide":
        # Subtle wound-string fret slide friction during pitch glide
        scrape = bandpass_filter(
            rng.standard_normal(n).astype(np.float32),
            1200.0,
            4400.0,
            order=2,
            sample_rate=sample_rate,
        ).astype(np.float64)
        scrape_env = np.sin(np.pi * np.clip(t / max(0.02, float(duration)), 0.0, 1.0)) * 0.14
        mix += scrape * scrape_env
    elif art == "pinch":
        # Sharp thumb-harmonic chirp at onset
        chirp_f = float(freq) * max(2.0, float(harmonic_mult)) * 1.02
        chirp = np.sin(2.0 * np.pi * chirp_f * t) * np.exp(-t / 0.018) * 0.32
        mix += chirp

    # Bridge humbucker resonant peak (~2.1 kHz), natural pickup inductance rolloff & DC removal
    sig = highpass_filter(mix.astype(np.float32), 55.0, order=2, sample_rate=sample_rate)
    sig = lowpass_filter(
        sig, 6400.0 if art == "pinch" else 4800.0, order=2, sample_rate=sample_rate
    )
    hb_bite = biquad_bandpass(sig, center_hz=2100.0, q_factor=1.5, sample_rate=sample_rate)
    sig = (sig * np.float32(0.86) + hb_bite * np.float32(0.32)).astype(np.float32)

    # Anti-click attack & release shaping
    att_n = max(2, int(round(0.0008 * float(sample_rate))))
    rel_s = 0.012 if art == "mute" else min(0.032, float(duration) * 0.22)
    rel_n = min(n // 2, max(4, int(round(rel_s * float(sample_rate)))))
    env = np.ones(n, dtype=np.float32)
    env[:att_n] = np.linspace(0.0, 1.0, att_n, dtype=np.float32)
    env[-rel_n:] = np.linspace(1.0, 0.0, rel_n, dtype=np.float32)

    out = sig * env * np.float32(vel * pick_gain)
    peak = float(np.max(np.abs(out)))
    if peak > 1e-7:
        target = min(0.95, 0.68 * vel * pick_gain)
        out = (out * np.float32(target / peak)).astype(np.float32)
    return out.astype(np.float32)


def _tube_triode_stage(audio: np.ndarray, drive: float, bias: float) -> np.ndarray:
    """Asymmetric 12AX7 triode waveshaper generating rich even and odd tube harmonics."""
    x = np.asarray(audio, dtype=np.float64)
    driven = x * float(drive) + float(bias)
    pos = np.tanh(driven * 1.15)
    neg = np.tanh(driven * 0.86)
    shaped = np.where(driven >= 0.0, pos, neg)
    zero_val = math.tanh(float(bias) * 1.15) if bias >= 0.0 else math.tanh(float(bias) * 0.86)
    return (shaped - zero_val).astype(np.float32)


def amp_cab_sim(  # pylint: disable=too-many-arguments,too-many-locals
    audio: np.ndarray,
    gain: float = 6.0,
    *,
    tight_hz: float = 140.0,
    sag: float = 0.35,
    presence: float = 0.55,
    mid_scoop: float = 0.25,
    cab_hpf_hz: float = 75.0,
    cab_lpf_hz: float = 5800.0,
    output_gain: float = 0.85,
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    """Multi-stage asymmetric tube amp, power-amp sag & resonant 4x12 cabinet simulator."""
    arr = np.asarray(audio, dtype=np.float32)
    if arr.shape[0] == 0:
        return arr.copy()
    if float(np.max(np.abs(arr))) < 1e-7:
        return np.zeros_like(arr, dtype=np.float32)

    g = float(np.clip(gain, 0.8, 18.0))
    tight = float(np.clip(tight_hz, 50.0, 380.0))

    # 1) Pre-preamp overdrive tightening (Tube Screamer style HPF + upper-mid push)
    pre = highpass_filter(arr, tight, order=2, sample_rate=sample_rate)
    mid_push = biquad_bandpass(pre, center_hz=1250.0, q_factor=1.1, sample_rate=sample_rate)
    pre = (pre * np.float32(0.82) + mid_push * np.float32(0.35)).astype(np.float32)

    # 2) Cascaded 3-stage asymmetric 12AX7 tube preamp with inter-stage HPF tightening
    st1 = _tube_triode_stage(pre, drive=g * 0.58, bias=0.14)
    st1 = highpass_filter(st1, max(75.0, tight * 0.85), order=2, sample_rate=sample_rate)
    st1 = lowpass_filter(st1, 8600.0, order=1, sample_rate=sample_rate)

    st2 = _tube_triode_stage(st1, drive=g * 0.74, bias=-0.18)
    st2 = highpass_filter(st2, max(65.0, tight * 0.72), order=2, sample_rate=sample_rate)
    st2 = lowpass_filter(st2, 7400.0, order=1, sample_rate=sample_rate)

    st3 = _tube_triode_stage(st2, drive=g * 0.62, bias=0.12)
    st3 = highpass_filter(st3, 48.0, order=2, sample_rate=sample_rate)

    # 3) Power-amp dynamic sag compression (rectified supply voltage droop + EL34 warmth)
    sag_amt = float(np.clip(sag, 0.0, 1.0))
    if sag_amt > 1e-4:
        rect = (
            np.max(np.abs(st3), axis=1).astype(np.float64)
            if st3.ndim == 2
            else np.abs(st3).astype(np.float64)
        )
        e_att = _one_pole_envelope(rect, 0.012, sample_rate=sample_rate)
        e_rel = _one_pole_envelope(rect, 0.095, sample_rate=sample_rate)
        env = np.maximum(e_att, e_rel * 0.92)
        sag_gain = (1.0 / (1.0 + sag_amt * 1.95 * env)).astype(np.float32)
        pwr = st3 * (sag_gain[:, np.newaxis] if st3.ndim == 2 else sag_gain)
    else:
        pwr = st3
    pwr = soft_clip(pwr * np.float32(1.22), drive=1.55)

    # 4) Tone stack (mid scoop around 520 Hz + 2.4 kHz presence bite)
    scoop = float(np.clip(mid_scoop, 0.0, 0.85))
    pres = float(np.clip(presence, 0.0, 1.2))
    mid_band = biquad_bandpass(pwr, center_hz=520.0, q_factor=1.15, sample_rate=sample_rate)
    pres_band = biquad_bandpass(pwr, center_hz=2400.0, q_factor=1.45, sample_rate=sample_rate)
    toned = (
        pwr
        - mid_band * np.float32(scoop * 0.42)
        + pres_band * np.float32(pres * 0.48)
    ).astype(np.float32)

    # 5) Resonant 4x12 closed-back speaker cabinet filter
    #    ~75 Hz HPF -> woody 125 Hz cab body -> 2.4 kHz bite -> steep 5.8 kHz cone rolloff
    cab = highpass_filter(toned, float(np.clip(cab_hpf_hz, 40.0, 140.0)), order=3, sample_rate=sample_rate)
    cab_body = biquad_bandpass(cab, center_hz=125.0, q_factor=2.1, sample_rate=sample_rate)
    cab_bite = biquad_bandpass(cab, center_hz=2400.0, q_factor=1.9, sample_rate=sample_rate)
    cab = (
        cab * np.float32(0.84)
        + cab_body * np.float32(0.36)
        + cab_bite * np.float32(0.24)
    ).astype(np.float32)
    cab = lowpass_filter(cab, float(np.clip(cab_lpf_hz, 2400.0, 9500.0)), order=4, sample_rate=sample_rate)

    # Controlled output level with safe peak ceiling
    peak = float(np.max(np.abs(cab)))
    out = cab
    if peak > 1e-6:
        scale = min(1.35, float(output_gain) / peak) if peak > float(output_gain) else float(output_gain) / max(peak, 0.55)
        out = (cab * np.float32(scale)).astype(np.float32)
    return soft_clip(out, drive=1.08).astype(np.float32)


def _align_stereo_stem(audio: Optional[np.ndarray], target_len: int) -> np.ndarray:
    """Align an optional mono or stereo array to (target_len, 2) float32."""
    out = make_stereo_buffer(target_len)
    if audio is None or audio.size == 0 or target_len == 0:
        return out
    st = to_stereo(audio) if audio.ndim == 1 else np.asarray(audio, dtype=np.float32)
    n_copy = min(target_len, st.shape[0])
    if n_copy > 0:
        out[:n_copy] = st[:n_copy]
    return out


def acoustic_drum_kit_mix(  # pylint: disable=too-many-arguments,too-many-locals
    kick: np.ndarray,
    snare: np.ndarray,
    toms: Optional[np.ndarray] = None,
    cymbals: Optional[np.ndarray] = None,
    *,
    overhead_mix: float = 0.32,
    room_mix: float = 0.22,
    snare_bleed: float = 0.14,
    room_size_ms: float = 18.0,
    seed: int = 4201,
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    """Blend close-mic drums with phase-coherent stereo overheads, room & snare-wire bleed."""
    lengths = [arr.shape[0] for arr in (kick, snare, toms, cymbals) if arr is not None]
    n = max(lengths) if lengths else 0
    if n == 0:
        return make_stereo_buffer(0)

    k_st = _align_stereo_stem(kick, n)
    s_st = _align_stereo_stem(snare, n)
    t_st = _align_stereo_stem(toms, n)
    c_st = _align_stereo_stem(cymbals, n)

    # 1) Close-mic sum
    close = (k_st + s_st + t_st + c_st).astype(np.float32)

    # 2) Phase-coherent stereo overhead pair (~4 ms transit delay, 220 Hz HPF)
    oh_w = float(np.clip(overhead_mix, 0.0, 1.0))
    if oh_w > 1e-4:
        oh_src = (
            k_st * np.float32(0.28)
            + s_st * np.float32(0.82)
            + t_st * np.float32(0.74)
            + c_st * np.float32(1.00)
        )
        oh_hp = highpass_filter(oh_src, 220.0, order=2, sample_rate=sample_rate)
        d_l = max(1, int(round(0.0038 * float(sample_rate))))
        d_r = max(1, int(round(0.0043 * float(sample_rate))))
        oh_bus = make_stereo_buffer(n)
        if d_l < n:
            oh_bus[d_l:, 0] = (
                oh_hp[: n - d_l, 0] * np.float32(0.84) + oh_hp[: n - d_l, 1] * np.float32(0.16)
            )
        if d_r < n:
            oh_bus[d_r:, 1] = (
                oh_hp[: n - d_r, 1] * np.float32(0.84) + oh_hp[: n - d_r, 0] * np.float32(0.16)
            )
    else:
        oh_bus = make_stereo_buffer(n)

    # 3) Live tracking-room early reflections + short tight room body
    rm_w = float(np.clip(room_mix, 0.0, 1.0))
    if rm_w > 1e-4:
        room_src = (
            k_st * np.float32(0.55)
            + s_st * np.float32(1.00)
            + t_st * np.float32(0.86)
            + c_st * np.float32(0.62)
        )
        room_bp = highpass_filter(room_src, 150.0, order=2, sample_rate=sample_rate)
        room_bp = lowpass_filter(room_bp, 6200.0, order=2, sample_rate=sample_rate)
        size_scale = float(np.clip(room_size_ms, 6.0, 50.0)) / 18.0

        early = make_stereo_buffer(n)
        l_taps = ((9.5, 0.34, 0), (17.3, -0.26, 1), (27.1, 0.20, 0), (38.4, -0.15, 1))
        r_taps = ((11.2, 0.34, 1), (19.7, -0.26, 0), (30.5, 0.20, 1), (42.1, -0.15, 0))
        for d_ms, g_tap, src_ch in l_taps:
            d_s = int(round((d_ms * size_scale) * 0.001 * float(sample_rate)))
            if 0 < d_s < n:
                early[d_s:, 0] += room_bp[: n - d_s, src_ch] * np.float32(g_tap)
        for d_ms, g_tap, src_ch in r_taps:
            d_s = int(round((d_ms * size_scale) * 0.001 * float(sample_rate)))
            if 0 < d_s < n:
                early[d_s:, 1] += room_bp[: n - d_s, src_ch] * np.float32(g_tap)

        # Short damped Schroeder room ambience folded smoothly behind early reflections
        tail_l = _schroeder_reverb_channel(
            room_bp[:, 0],
            comb_delays_ms=(19.3 * size_scale, 23.7 * size_scale, 29.1 * size_scale),
            allpass_delays_ms=(4.1, 1.9),
            feedback=0.52,
            damp=0.58,
            sample_rate=sample_rate,
        )
        tail_r = _schroeder_reverb_channel(
            room_bp[:, 1],
            comb_delays_ms=(20.7 * size_scale, 25.3 * size_scale, 31.1 * size_scale),
            allpass_delays_ms=(4.5, 2.1),
            feedback=0.52,
            damp=0.58,
            sample_rate=sample_rate,
        )
        room_bus = (
            early * np.float32(0.72)
            + np.column_stack((tail_l, tail_r)).astype(np.float32) * np.float32(0.28)
        )
    else:
        room_bus = make_stereo_buffer(n)

    # 4) Sympathetic snare-wire buzz triggered by heavy kick & tom low-end impacts
    bleed_w = float(np.clip(snare_bleed, 0.0, 0.85))
    if bleed_w > 1e-4:
        impact_mono = (
            0.5 * (k_st[:, 0] + k_st[:, 1]) + 0.45 * (t_st[:, 0] + t_st[:, 1])
        ).astype(np.float32)
        impact_low = lowpass_filter(impact_mono, 260.0, order=2, sample_rate=sample_rate)
        rect_imp = np.abs(impact_low).astype(np.float64)
        e_fast = _one_pole_envelope(rect_imp, 0.004, sample_rate=sample_rate)
        e_decay = _one_pole_envelope(rect_imp, 0.048, sample_rate=sample_rate)
        imp_env = np.maximum(e_fast, e_decay * 0.92)
        # Soft gate so only genuine heavy impacts rattle the bottom snare wires
        gate = np.clip((imp_env - 0.03) * 2.4, 0.0, 1.0).astype(np.float32)

        rng = np.random.default_rng(int(seed))
        wire_l = bandpass_filter(
            rng.standard_normal(n).astype(np.float32), 1450.0, 6200.0, order=2, sample_rate=sample_rate
        )
        wire_r = bandpass_filter(
            rng.standard_normal(n).astype(np.float32), 1450.0, 6200.0, order=2, sample_rate=sample_rate
        )
        t_arr = np.arange(n, dtype=np.float64) / float(sample_rate)
        shell_hum = (np.sin(2.0 * np.pi * 212.0 * t_arr) * 0.16).astype(np.float32)

        bleed_bus = make_stereo_buffer(n)
        bleed_bus[:, 0] = (wire_l * np.float32(0.84) + wire_r * np.float32(0.16) + shell_hum) * gate
        bleed_bus[:, 1] = (wire_r * np.float32(0.84) + wire_l * np.float32(0.16) + shell_hum) * gate
    else:
        bleed_bus = make_stereo_buffer(n)

    mixed = (
        close
        + oh_bus * np.float32(oh_w)
        + room_bus * np.float32(rm_w)
        + bleed_bus * np.float32(bleed_w)
    ).astype(np.float32)

    out_peak = float(np.max(np.abs(mixed)))
    if out_peak > 0.985:
        mixed = (soft_clip(mixed, drive=1.12) * np.float32(0.96 / max(0.96, out_peak))).astype(
            np.float32
        )
    return mixed.astype(np.float32)


# =============================================================================
# Batch 5: Funky Brazilian Phonk Voices & DJ Turntable Varispeed
# =============================================================================

# Parallel F1/F2/F3 vocal-formant targets: (F1_hz, F2_hz, F3_hz, g1, g2, g3, q1, q2, q3)
_BAILE_VOWEL_FORMANTS: dict[str, tuple[float, float, float, float, float, float, float, float, float]] = {
    "ah": (730.0, 1090.0, 2440.0, 1.00, 0.88, 0.56, 5.2, 6.4, 7.8),
    "eh": (530.0, 1840.0, 2480.0, 0.95, 0.96, 0.62, 5.0, 7.2, 8.2),
    "oh": (570.0, 840.0, 2410.0, 1.05, 0.86, 0.44, 5.5, 6.8, 7.6),
    "ee": (290.0, 2290.0, 3010.0, 0.84, 1.00, 0.68, 4.8, 7.8, 8.8),
}


def synth_baile_vocal_chop(  # pylint: disable=too-many-arguments,too-many-locals
    freq: float,
    duration: float = 0.22,
    vowel: str = "ah",
    *,
    pitch_scoop_st: float = -3.0,
    scoop_ms: float = 28.0,
    vibrato_hz: float = 5.4,
    vibrato_depth: float = 0.004,
    breathiness: float = 0.14,
    drive: float = 1.65,
    seed: int = 5501,
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    """Parallel F1/F2/F3 vowel-formant vocal chop synth with glottal excitation & pitch scoop.

    Parameters
    ----------
    freq:
        Target vocal fundamental pitch in Hz.
    duration:
        Clip duration in seconds.
    vowel:
        Vowel formant target: ``"ah"``, ``"eh"``, ``"oh"``, or ``"ee"``.
    pitch_scoop_st:
        Attack pitch-scoop offset in semitones (negative scoops up into ``freq``).
    scoop_ms:
        Pitch-scoop transition time in milliseconds.
    """
    v_key = str(vowel).strip().lower()
    if v_key not in _BAILE_VOWEL_FORMANTS:
        valid = ", ".join(sorted(_BAILE_VOWEL_FORMANTS))
        raise ValueError(f"Unknown vowel {vowel!r}; expected one of: {valid}")

    n = max(1, int(round(max(0.015, float(duration)) * float(sample_rate))))
    t = np.arange(n, dtype=np.float64) / float(sample_rate)
    f_target = max(65.0, float(freq))

    # Smooth attack pitch-scoop from (freq * 2**(pitch_scoop_st/12)) into f_target
    scoop_s = max(0.004, float(scoop_ms) / 1000.0)
    u_scoop = np.clip(t / scoop_s, 0.0, 1.0)
    smooth_scoop = u_scoop * u_scoop * (3.0 - 2.0 * u_scoop)
    start_ratio = 2.0 ** (float(pitch_scoop_st) / 12.0)
    f_curve = f_target * (start_ratio ** (1.0 - smooth_scoop))

    # Gentle delayed vocal vibrato on held chops
    vib_env = np.clip((t - 0.045) / 0.06, 0.0, 1.0)
    if vibrato_depth > 0.0:
        f_curve = f_curve * (
            1.0 + float(vibrato_depth) * vib_env * np.sin(2.0 * np.pi * float(vibrato_hz) * t)
        )

    # Glottal excitation: harmonic-rich vocal fold pulse (band-shaped saw + double-pulse + chest)
    phase = np.cumsum(f_curve) / float(sample_rate)
    frac = phase % 1.0
    glottal_saw = 2.0 * frac - 1.0
    glottal_pulse = np.where(frac < 0.24, np.sin(np.pi * frac / 0.24), -0.22 * np.exp(-(frac - 0.24) * 5.0))
    chest = np.sin(2.0 * np.pi * phase) * 0.42
    detuned = (2.0 * ((np.cumsum(f_curve * 1.0035) / float(sample_rate)) % 1.0) - 1.0) * 0.22

    rng = np.random.default_rng(int(seed))
    breath_noise = bandpass_filter(
        rng.standard_normal(n).astype(np.float32), 1400.0, 5400.0, order=2, sample_rate=sample_rate
    )
    breath_w = float(np.clip(breathiness, 0.0, 0.5))
    exc = (
        (0.46 * glottal_saw + 0.54 * glottal_pulse + chest + detuned).astype(np.float32)
        + breath_noise * np.float32(breath_w)
    )

    # Parallel F1 / F2 / F3 resonant vocal-formant filter bank
    f1, f2, f3, g1, g2, g3, q1, q2, q3 = _BAILE_VOWEL_FORMANTS[v_key]
    band_1 = biquad_bandpass(exc, center_hz=f1, q_factor=q1, sample_rate=sample_rate)
    band_2 = biquad_bandpass(exc, center_hz=f2, q_factor=q2, sample_rate=sample_rate)
    band_3 = biquad_bandpass(exc, center_hz=f3, q_factor=q3, sample_rate=sample_rate)

    formant_sum = (
        band_1 * np.float32(g1 * 1.25)
        + band_2 * np.float32(g2 * 1.15)
        + band_3 * np.float32(g3 * 0.85)
        + exc * np.float32(0.14)
    )
    voiced = highpass_filter(formant_sum, 175.0, order=2, sample_rate=sample_rate)

    env = adsr_envelope(
        n,
        attack_s=min(0.008, float(duration) * 0.12),
        decay_s=min(0.075, float(duration) * 0.32),
        sustain=0.76,
        release_s=min(0.032, float(duration) * 0.22),
        sample_rate=sample_rate,
    )
    shaped = soft_clip(voiced * env, drive=max(0.5, float(drive)))
    peak = float(np.max(np.abs(shaped)))
    if peak > 1e-6:
        shaped = shaped * np.float32(0.84 / max(0.84, peak))
    return shaped.astype(np.float32)


def _catmull_rom_resample(arr: np.ndarray, positions: np.ndarray) -> np.ndarray:
    """Vectorized Catmull-Rom cubic interpolation for 1D or 2D float32 audio arrays."""
    n_in = arr.shape[0]
    i1 = np.floor(positions).astype(np.int64)
    frac = (positions - i1).astype(np.float32)
    i0 = np.clip(i1 - 1, 0, n_in - 1)
    i1c = np.clip(i1, 0, n_in - 1)
    i2 = np.clip(i1 + 1, 0, n_in - 1)
    i3 = np.clip(i1 + 2, 0, n_in - 1)

    if arr.ndim == 2:
        t = frac[:, np.newaxis]
    else:
        t = frac
    t2 = t * t
    t3 = t2 * t
    p0, p1, p2, p3 = arr[i0], arr[i1c], arr[i2], arr[i3]
    out = 0.5 * (
        (2.0 * p1)
        + (-p0 + p2) * t
        + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t2
        + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * t3
    )
    return out.astype(np.float32)


def dj_varispeed_render(  # pylint: disable=too-many-arguments,too-many-locals
    audio: np.ndarray,
    speed_ratio: float = 0.85,
    *,
    reverb_wet: float = 0.24,
    reverb_feedback: float = 0.84,
    reverb_damp: float = 0.44,
    wobble_depth: float = 0.0,
    wow_rate: float = 0.42,
    flutter_depth: float = 0.0,
    tail_seconds: float = 0.0,
    lowpass_hz: Optional[float] = None,
    normalize_peak: Optional[float] = None,
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    """Linked pitch-and-time DJ turntable varispeed resampler with reverb bloom & tape wobble.

    When ``speed_ratio < 1.0`` (e.g. ``0.85`` for Slowed or ``0.72`` for Ultra Slowed), pitch
    drops by ``12 * log2(speed_ratio)`` semitones and duration stretches by ``1 / speed_ratio``
    using cubic Catmull-Rom interpolation, followed by optional tape-wobble warmth and stereo
    Schroeder reverb bloom. Always returns a stereo ``(N_out, 2)`` float32 buffer.
    """
    if speed_ratio <= 0.05:
        raise ValueError(f"speed_ratio must be > 0.05, got {speed_ratio!r}")

    stereo = to_stereo(np.asarray(audio, dtype=np.float32))
    n_in = stereo.shape[0]
    if n_in < 2:
        return stereo.copy()

    # Anti-alias pre-filter when pitching up (speed_ratio > 1.0)
    work = stereo
    if speed_ratio > 1.0:
        aa_cut = min(0.45 * float(sample_rate) / float(speed_ratio), 0.46 * float(sample_rate))
        work = lowpass_filter(work, cutoff_hz=aa_cut, order=4, sample_rate=sample_rate)

    # Linked pitch-and-time varispeed resampling via Catmull-Rom cubic interpolation
    n_stretched = max(1, int(round(n_in / float(speed_ratio))))
    positions = np.linspace(0.0, float(n_in - 1), n_stretched, dtype=np.float64)
    stretched = _catmull_rom_resample(work, positions)

    # Optional zero-padded outro tail so slowed reverb bloom decays naturally
    tail_n = max(0, int(round(max(0.0, float(tail_seconds)) * float(sample_rate))))
    if tail_n > 0:
        padded = make_stereo_buffer(n_stretched + tail_n)
        padded[:n_stretched] = stretched
        # Gentle 25 ms fade on dry source end before entering tail silence
        end_fade = min(n_stretched // 6, int(0.025 * sample_rate))
        if end_fade > 1:
            padded[n_stretched - end_fade : n_stretched] *= np.linspace(
                1.0, 0.0, end_fade, dtype=np.float32
            )[:, np.newaxis]
        out = padded
    else:
        out = stretched

    # Optional subtle analog turntable/tape wobble warmth
    if wobble_depth > 1e-6 or flutter_depth > 1e-6:
        out = effect_tape_wobble(
            out,
            wow_rate=float(wow_rate),
            wow_depth=max(0.0, float(wobble_depth)),
            flutter_rate=5.2,
            flutter_depth=max(0.0, float(flutter_depth)),
            sample_rate=sample_rate,
        )

    # Optional warm analog low-pass shelving
    if lowpass_hz is not None and lowpass_hz > 120.0:
        out = lowpass_filter(out, cutoff_hz=float(lowpass_hz), order=2, sample_rate=sample_rate)

    # Lush stereo reverb bloom
    wet = float(np.clip(reverb_wet, 0.0, 0.95))
    if wet > 1e-4:
        out = stereo_reverb_swell(
            out,
            wet_curve=wet,
            feedback=float(np.clip(reverb_feedback, 0.1, 0.95)),
            damp=float(np.clip(reverb_damp, 0.05, 0.92)),
            sample_rate=sample_rate,
        )

    # Clean fade-out at the end of an extended reverb tail
    if tail_n > 0:
        fade_n = min(tail_n, max(8, int(0.35 * sample_rate)))
        out[-fade_n:] *= np.linspace(1.0, 0.0, fade_n, dtype=np.float32)[:, np.newaxis]

    peak = float(np.max(np.abs(out)))
    if normalize_peak is not None and peak > 1e-8:
        out = (out * np.float32(float(normalize_peak) / peak)).astype(np.float32)
    elif peak > 0.985:
        out = (soft_clip(out, drive=1.10) * np.float32(0.96 / max(0.96, peak))).astype(np.float32)

    return out.astype(np.float32)


def synth_cuica_perc(  # pylint: disable=too-many-arguments,too-many-locals
    pitch_hz: float = 392.0,
    duration: float = 0.16,
    *,
    style: str = "cuica_whoop",
    bend_semitones: float = 5.0,
    agogo_interval_st: float = 5.0,
    drive: float = 1.45,
    seed: int = 5601,
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    """Expressive Brazilian cuica friction-drum whoops/squeaks & two-tone agogo bells.

    Parameters
    ----------
    pitch_hz:
        Base tuned pitch in Hz (locked to track harmony).
    duration:
        Clip duration in seconds.
    style:
        One of ``"cuica_whoop"``, ``"cuica_squeak"``, ``"agogo_high"``, ``"agogo_low"``,
        or ``"agogo_pair"``.
    bend_semitones:
        Pitch bend excursion in semitones for cuica styles.
    agogo_interval_st:
        Interval in semitones between low and high agogo bells (default perfect 4th = 5 st).
    """
    mode = str(style).strip().lower()
    valid_styles = {"cuica_whoop", "cuica_squeak", "agogo_high", "agogo_low", "agogo_pair"}
    if mode not in valid_styles:
        raise ValueError(f"Unknown cuica/agogo style {style!r}; expected one of {sorted(valid_styles)}")

    n = max(1, int(round(max(0.02, float(duration)) * float(sample_rate))))
    t = np.arange(n, dtype=np.float64) / float(sample_rate)
    u = t / max(1e-6, float(duration))
    f0 = max(90.0, float(pitch_hz))
    rng = np.random.default_rng(int(seed))

    if mode in ("cuica_whoop", "cuica_squeak"):
        bend_ratio = 2.0 ** (float(bend_semitones) / 12.0)
        if mode == "cuica_whoop":
            # Smooth upward friction-rod whoop (e.g. G4 -> C5) with nasal vocal-skin bloom
            glide = np.sin(0.5 * np.pi * np.clip(u / 0.78, 0.0, 1.0)) ** 1.3
            f_curve = f0 * (bend_ratio ** glide)
            env = np.minimum(1.0, t / 0.012) * np.exp(-np.maximum(0.0, u - 0.35) * 3.4)
        else:
            # High comedic squeak arching quickly upward then dipping slightly
            arch = np.sin(np.pi * np.clip(u, 0.0, 1.0)) ** 0.85
            f_curve = (f0 * 1.25) * (bend_ratio ** arch)
            env = np.minimum(1.0, t / 0.008) * np.exp(-u * 3.8)

        phase = np.cumsum(f_curve) / float(sample_rate)
        # Nasal bamboo-rod stick-slip membrane partials + resonant nasal formant
        skin = (
            np.sin(2.0 * np.pi * phase) * 0.78
            + np.sin(4.0 * np.pi * phase + 0.35) * 0.44
            + np.sin(6.0 * np.pi * phase + 0.90) * 0.24
            + np.sin(8.0 * np.pi * phase) * 0.10
        ).astype(np.float32)

        # Subtle wet-cloth / bamboo-rod friction rub texture
        rub = bandpass_filter(
            rng.standard_normal(n).astype(np.float32), 1100.0, 3800.0, order=2, sample_rate=sample_rate
        )
        raw = skin + rub * np.float32(0.11)
        nasal = biquad_bandpass(
            raw, center_hz=float(np.clip(f0 * 2.6, 700.0, 2600.0)), q_factor=3.6, sample_rate=sample_rate
        )
        voiced = (raw * np.float32(0.45) + nasal * np.float32(0.85)) * env.astype(np.float32)
        out = soft_clip(voiced, drive=max(0.5, float(drive)))
        fade = min(n // 4, max(4, int(0.008 * sample_rate)))
        if fade > 1:
            out[-fade:] *= np.linspace(1.0, 0.0, fade, dtype=np.float32)
        peak = float(np.max(np.abs(out)))
        if peak > 1e-6:
            out = out * np.float32(0.86 / max(0.86, peak))
        return out.astype(np.float32)

    def _render_agogo_bell(bell_hz: float, length_n: int, bell_seed: int) -> np.ndarray:
        tb = np.arange(length_n, dtype=np.float64) / float(sample_rate)
        # Bright metallic agogo bell inharmonic overtone series
        partials = ((1.0, 1.00, 0.115), (2.015, 0.56, 0.068), (2.76, 0.34, 0.042), (4.06, 0.20, 0.022))
        bell = np.zeros(length_n, dtype=np.float64)
        for ratio, amp, tau in partials:
            f_p = bell_hz * ratio
            if f_p < 0.45 * sample_rate:
                bell += amp * np.sin(2.0 * np.pi * f_p * tb) * np.exp(-tb / tau)
        # Crisp wooden stick tap
        brng = np.random.default_rng(bell_seed)
        tap = bandpass_filter(
            brng.standard_normal(length_n).astype(np.float32),
            1800.0,
            6800.0,
            order=2,
            sample_rate=sample_rate,
        ) * (np.exp(-tb / 0.0032).astype(np.float32))
        sig = (bell.astype(np.float32) * np.minimum(1.0, tb / 0.0007).astype(np.float32)) + tap * np.float32(
            0.22
        )
        sig = highpass_filter(sig, 260.0, order=2, sample_rate=sample_rate)
        sig = soft_clip(sig, drive=max(0.5, float(drive) * 0.92))
        fd = min(length_n // 4, max(4, int(0.006 * sample_rate)))
        if fd > 1:
            sig[-fd:] *= np.linspace(1.0, 0.0, fd, dtype=np.float32)
        return sig.astype(np.float32)

    high_ratio = 2.0 ** (float(agogo_interval_st) / 12.0)
    if mode == "agogo_low":
        out = _render_agogo_bell(f0, n, int(seed))
    elif mode == "agogo_high":
        out = _render_agogo_bell(f0 * high_ratio, n, int(seed) + 17)
    else:
        # Two-tone agogo pair: low bell at 0, high bell at 50% duration
        out = make_mono_buffer(n)
        half = max(1, n // 2)
        low_bell = _render_agogo_bell(f0, n, int(seed))
        high_bell = _render_agogo_bell(f0 * high_ratio, n - half, int(seed) + 31)
        out += low_bell * np.float32(0.85)
        out[half:] += high_bell * np.float32(0.95)
        out = soft_clip(out, drive=1.15)

    peak = float(np.max(np.abs(out)))
    if peak > 1e-6:
        out = out * np.float32(0.85 / max(0.85, peak))
    return out.astype(np.float32)


# =============================================================================
# Metal Vocal Processing Chain (Gate, De-Esser, 5:1 Comp, Tube Grit & Doubler)
# =============================================================================


def _vocal_noise_gate(
    mono: np.ndarray,
    sample_rate: int,
    *,
    threshold_db: float = -38.0,
    attack_ms: float = 8.0,
    release_ms: float = 85.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Smooth downward vocal noise gate returning ``(gated_audio, gate_envelope)``."""
    abs_x = np.abs(mono).astype(np.float64)
    det_fast = _one_pole_envelope(abs_x, 0.004, sample_rate=sample_rate)
    det_slow = _one_pole_envelope(abs_x, 0.045, sample_rate=sample_rate)
    det = np.maximum(det_fast, det_slow)

    thresh = 10.0 ** (float(threshold_db) / 20.0)
    floor_thresh = thresh * 0.55
    u = np.clip((det - floor_thresh) / max(1e-9, thresh - floor_thresh), 0.0, 1.0)
    raw_gate = np.power(u, 4.0)

    g_att = _one_pole_envelope(
        raw_gate, max(0.5, float(attack_ms)) * 0.001, sample_rate=sample_rate
    )
    g_rel = _one_pole_envelope(
        raw_gate, max(5.0, float(release_ms)) * 0.001, sample_rate=sample_rate
    )
    gate = np.where(raw_gate >= g_rel, g_att, g_rel)
    gate = np.where(gate < 1e-4, 0.0, gate).astype(np.float32)
    return (mono * gate).astype(np.float32), gate


def _vocal_deesser(mono: np.ndarray, sample_rate: int) -> np.ndarray:
    """Gentle dynamic 4.5-7.5 kHz sibilance controller preserving consonant crispness."""
    sib = bandpass_filter(mono, 4500.0, 7500.0, order=2, sample_rate=sample_rate)
    sib_env = _one_pole_envelope(np.abs(sib).astype(np.float64), 0.005, sample_rate=sample_rate)
    vox_env = _one_pole_envelope(np.abs(mono).astype(np.float64), 0.015, sample_rate=sample_rate)
    sib_thresh = np.maximum(0.032, 0.26 * vox_env)
    excess = np.maximum(0.0, sib_env - sib_thresh)
    cut = np.clip(excess / (sib_env + 1e-5), 0.0, 0.55).astype(np.float32)
    return (mono - sib * cut).astype(np.float32)


def _vocal_compress(
    mono: np.ndarray,
    sample_rate: int,
    *,
    threshold_db: float = -20.0,
    ratio: float = 5.0,
) -> np.ndarray:
    """Tight 5:1 hybrid RMS/peak metal vocal compressor with soft knee & makeup gain."""
    x64 = mono.astype(np.float64)
    rms_env = np.sqrt(
        np.maximum(0.0, _one_pole_envelope(x64 * x64, 0.022, sample_rate=sample_rate))
    )
    peak_att = _one_pole_envelope(np.abs(x64), 0.006, sample_rate=sample_rate)
    peak_rel = _one_pole_envelope(np.abs(x64), 0.065, sample_rate=sample_rate)
    det = 0.60 * rms_env + 0.40 * np.maximum(peak_att, peak_rel * 0.94)

    env_db = 20.0 * np.log10(np.maximum(det, 1e-6))
    slope = 1.0 - (1.0 / max(1.0, float(ratio)))
    knee_db = 4.0
    half_k = 0.5 * knee_db
    over = env_db - float(threshold_db)
    gr_db = np.where(
        over <= -half_k,
        0.0,
        np.where(
            over < half_k,
            -slope * np.square(over + half_k) / (2.0 * knee_db),
            -slope * over,
        ),
    )
    makeup_db = max(0.0, -float(threshold_db) * slope * 0.52)
    gain = np.power(10.0, (gr_db + makeup_db) / 20.0).astype(np.float32)
    return (mono * gain).astype(np.float32)


def _micro_pitch_shift_channel(
    mono_f64: np.ndarray,
    cents: float,
    base_delay_ms: float,
    sample_rate: int,
) -> np.ndarray:
    """Dual-grain Hann-crossfaded micro-pitch shifter (Eventide-style stereo vocal double)."""
    n = mono_f64.shape[0]
    idx = np.arange(n, dtype=np.float64)
    win = max(64.0, 0.036 * float(sample_rate))
    base_d = max(1.0, float(base_delay_ms) * 0.001 * float(sample_rate))
    rate_delta = (2.0 ** (float(cents) / 1200.0)) - 1.0

    phase_step = abs(rate_delta) / win
    p1 = (idx * phase_step) % 1.0
    p2 = (p1 + 0.5) % 1.0
    w1 = np.sin(np.pi * p1) ** 2
    w2 = np.sin(np.pi * p2) ** 2

    if rate_delta >= 0.0:
        d1 = base_d + (1.0 - p1) * win
        d2 = base_d + (1.0 - p2) * win
    else:
        d1 = base_d + p1 * win
        d2 = base_d + p2 * win

    y1 = np.interp(np.clip(idx - d1, 0.0, float(n - 1)), idx, mono_f64)
    y2 = np.interp(np.clip(idx - d2, 0.0, float(n - 1)), idx, mono_f64)
    return (w1 * y1 + w2 * y2).astype(np.float32)


def _resolve_width_curve(
    double_width_curve: Optional[np.ndarray | float],
    num_samples: int,
) -> np.ndarray:
    """Resolve scalar, None, or array double_width_curve into float32 [0, 1] of length n."""
    if double_width_curve is None:
        return np.full(num_samples, 0.35, dtype=np.float32)
    if np.ndim(double_width_curve) == 0:
        return np.full(
            num_samples, float(np.clip(float(double_width_curve), 0.0, 1.0)), dtype=np.float32
        )
    arr = np.asarray(double_width_curve, dtype=np.float64).ravel()
    if arr.size == 0:
        return np.full(num_samples, 0.35, dtype=np.float32)
    if arr.size != num_samples:
        x_dst = np.linspace(0.0, float(arr.size - 1), num_samples, dtype=np.float64)
        arr = np.interp(x_dst, np.arange(arr.size, dtype=np.float64), arr)
    return np.clip(arr, 0.0, 1.0).astype(np.float32)


def process_metal_vocals(  # pylint: disable=too-many-locals
    vocal_audio: np.ndarray,
    sr: int = SAMPLE_RATE,
    bpm: float = 172.0,
    double_width_curve: Optional[np.ndarray | float] = None,
) -> np.ndarray:
    """Process raw lead vocals through an aggressive studio metal vocal chain.

    Stages
    ------
    1. Cleanup & Dynamic Noise Gate: 95 Hz 4th-order HPF, smooth -38 dBFS downward gate
       (8 ms attack / 85 ms release), and dynamic 4.5-7.5 kHz de-esser.
    2. Aggressive Metal Compression & Presence: 5:1 hybrid RMS/peak compressor, subtle
       280 Hz low-mid cleanup, and 2.5-3.2 kHz presence clarity boost.
    3. Tube Grit & Chorus Thickening: Asymmetric 12AX7 tube saturation + micro-pitch
       stereo doubling (+/-9 cents, ~14 ms stereo spread) & stereo chorus modulated by
       ``double_width_curve`` (tighter in verses, wide in choruses/breakdowns).
    4. Space & Throws: Tight short room ambience + tempo-synced dotted-eighth delay tail
       gently tucked under active phrases so consonants stay sharp.
    """
    arr = np.asarray(vocal_audio, dtype=np.float32)
    if arr.ndim == 2:
        mono = (0.5 * (arr[:, 0] + arr[:, 1])).astype(np.float32)
    elif arr.ndim == 1:
        mono = arr.astype(np.float32, copy=True)
    else:
        raise ValueError(f"Expected 1D mono or (N, 2) stereo vocal array, got shape {arr.shape}")

    n = mono.shape[0]
    if n == 0 or float(np.max(np.abs(mono))) < 1e-7:
        return make_stereo_buffer(n)

    sample_rate = max(8000, int(sr))

    # 1) Cleanup: steep 95 Hz HPF, -38 dBFS smooth noise gate (8 ms / 85 ms), 4.5-7.5 kHz de-esser
    cleaned = highpass_filter(mono, 95.0, order=4, sample_rate=sample_rate)
    gated, gate_env = _vocal_noise_gate(
        cleaned, sample_rate, threshold_db=-38.0, attack_ms=8.0, release_ms=85.0
    )
    if float(np.max(np.abs(gated))) < 1e-7:
        return make_stereo_buffer(n)
    deessed = _vocal_deesser(gated, sample_rate)

    # 2) Aggressive 5:1 metal compression + 2.5-3.2 kHz presence clarity & low-mid mud trim
    compressed = _vocal_compress(deessed, sample_rate, threshold_db=-20.0, ratio=5.0)
    presence = biquad_bandpass(compressed, center_hz=2850.0, q_factor=1.35, sample_rate=sample_rate)
    mud_cut = biquad_bandpass(compressed, center_hz=280.0, q_factor=1.2, sample_rate=sample_rate)
    present = (
        compressed + np.float32(0.46) * presence - np.float32(0.15) * mud_cut
    ).astype(np.float32)

    # 3) Warm asymmetric tube grit + width-modulated +/-9 cents / 14 ms stereo doubling & chorus
    tube_wet = _tube_triode_stage(present, drive=1.55, bias=0.14)
    gritty = (present * np.float32(0.66) + tube_wet * np.float32(0.34)).astype(np.float32)

    width = _resolve_width_curve(double_width_curve, n)
    gritty_f64 = gritty.astype(np.float64)
    dbl_l = _micro_pitch_shift_channel(
        gritty_f64, cents=+9.0, base_delay_ms=11.0, sample_rate=sample_rate
    )
    dbl_r = _micro_pitch_shift_channel(
        gritty_f64, cents=-9.0, base_delay_ms=17.0, sample_rate=sample_rate
    )
    doubler = highpass_filter(
        np.column_stack((dbl_l, dbl_r)).astype(np.float32),
        220.0,
        order=2,
        sample_rate=sample_rate,
    )
    chorused = effect_stereo_chorus(
        doubler, rate=0.55, depth_ms=2.4, mix=0.38, sample_rate=sample_rate
    )
    center = np.column_stack((gritty, gritty)).astype(np.float32)
    widened = (center + chorused * (width[:, np.newaxis] * np.float32(0.56))).astype(np.float32)

    # 4) Subtle short room ambience + tempo-synced dotted-eighth delay throw tucked under phrases
    room_wet = stereo_reverb_swell(
        widened, wet_curve=1.0, feedback=0.58, damp=0.58, sample_rate=sample_rate
    )
    room_wet = lowpass_filter(
        highpass_filter(room_wet, 280.0, order=2, sample_rate=sample_rate),
        4800.0,
        order=2,
        sample_rate=sample_rate,
    )
    delayed_full = effect_dotted_delay(
        center, bpm=float(bpm), mix=1.0, feedback=0.34, cutoff_hz=2600.0, sample_rate=sample_rate
    )
    delay_wet = (delayed_full - center * np.float32(0.75)).astype(np.float32)
    tail_duck = (1.0 - 0.55 * gate_env).astype(np.float32)[:, np.newaxis]

    # Blend subtle room & ducked delay throw scaled gently with width so narrow mode stays tight
    space_scale = (np.float32(0.45) + np.float32(0.55) * width)[:, np.newaxis]
    combined = (
        widened
        + room_wet * np.float32(0.11) * space_scale
        + delay_wet * np.float32(0.16) * tail_duck * space_scale
    ).astype(np.float32)

    # Transparent soft peak ceiling guard (< 0.94) preventing clipping without coloring quiet tails
    peak = float(np.max(np.abs(combined)))
    if peak > 0.92:
        clipped = soft_clip(combined * np.float32(0.92 / peak), drive=1.25)
        c_peak = float(np.max(np.abs(clipped)))
        combined = (
            clipped * np.float32(0.92 / c_peak) if c_peak > 0.92 else clipped
        ).astype(np.float32)
    return combined.astype(np.float32)


def synth_nylon_guitar(  # pylint: disable=too-many-arguments,too-many-locals
    freq: float,
    duration: float = 1.1,
    *,
    velocity: float = 0.85,
    pluck_pos: float = 0.24,
    warmth: float = 0.72,
    body_resonance: float = 0.45,
    seed: int = 7301,
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    """Warm classical nylon-string guitar voice with finger pluck & hollow body resonance.

    Combines a mellow soundhole-plucked Karplus-Strong string waveguide with a damped
    nylon harmonic overtone model (rapid high-partial rolloff), soft fingertip attack
    transient, and parallel classical guitar body cavity resonances (112 Hz Helmholtz air
    mode + 205 Hz / 420 Hz cedar top-plate modes). Deterministic and pure NumPy.
    """
    n = max(32, int(round(max(0.04, float(duration)) * float(sample_rate))))
    vel = float(np.clip(velocity, 0.15, 1.25))
    warm = float(np.clip(warmth, 0.0, 1.0))
    body_amt = float(np.clip(body_resonance, 0.0, 1.0))
    p_pos = float(np.clip(pluck_pos, 0.12, 0.42))
    rng = np.random.default_rng(int(seed))

    t = np.arange(n, dtype=np.float64) / float(sample_rate)
    f0 = max(55.0, float(freq))

    # 1) Mellow Karplus-Strong nylon string core (softer excitation, faster high-freq damping)
    tau_s = max(0.55, float(duration) * (1.28 + 0.32 * warm))
    ks_damp = 0.28 + 0.16 * warm
    ks_bright = 0.50 - 0.18 * warm + 0.10 * min(1.0, vel)
    ks_raw = _karplus_strong_string(
        f0,
        n,
        tau_s=tau_s,
        damping=ks_damp,
        brightness=float(np.clip(ks_bright, 0.22, 0.65)),
        pick_pos=p_pos,
        rng=rng,
        sample_rate=sample_rate,
    ).astype(np.float64)

    # 2) Pure nylon harmonic modal model (gentle +5.5 cent finger-release settle, warm decays)
    cents_settle = (4.5 + 2.0 * vel) * np.exp(-t / 0.014)
    f_inst = f0 * np.power(2.0, cents_settle / 1200.0)
    phase = 2.0 * np.pi * np.cumsum(f_inst) / float(sample_rate)

    # Nylon strings favor warm fundamental + 2nd/3rd harmonics with fast upper damping
    harm_weights = (
        (1.0, 1.00, tau_s * 1.05),
        (2.0, 0.56 * math.sin(math.pi * 2.0 * p_pos), tau_s * 0.62),
        (3.0, 0.30 * math.sin(math.pi * 3.0 * p_pos), tau_s * 0.36),
        (4.0, 0.15 * math.sin(math.pi * 4.0 * p_pos), tau_s * 0.22),
        (5.0, 0.07 * math.sin(math.pi * 5.0 * p_pos), tau_s * 0.14),
    )
    modal = np.zeros(n, dtype=np.float64)
    nyq = float(sample_rate) * 0.44
    for h_idx, amp, h_tau in harm_weights:
        if f0 * h_idx < nyq and abs(amp) > 1e-4:
            # Slight authentic string inharmonicity (B ~ 4e-5)
            inharm = math.sqrt(1.0 + 4.5e-5 * (h_idx * h_idx))
            modal += abs(amp) * np.sin(phase * h_idx * inharm) * np.exp(-t / max(0.05, h_tau))

    # 3) Soft fingertip flesh + subtle fingernail pluck transient (no harsh metallic pick buzz)
    noise = rng.standard_normal(n).astype(np.float32)
    flesh_noise = lowpass_filter(noise, 1850.0 + 700.0 * vel, order=2, sample_rate=sample_rate)
    nail_click = bandpass_filter(noise, 1400.0, 3600.0, order=2, sample_rate=sample_rate)
    pluck_env = np.exp(-t / 0.0042) * np.minimum(1.0, t / 0.0008)
    wood_thump = np.sin(2.0 * np.pi * 145.0 * t) * np.exp(-t / 0.011) * 0.14
    transient = (
        flesh_noise.astype(np.float64) * 0.24
        + nail_click.astype(np.float64) * (0.09 * vel)
    ) * pluck_env + wood_thump

    # Blend waveguide + modal nylon core + finger attack
    atk_env = np.minimum(1.0, t / 0.0038)
    raw = (0.48 * ks_raw + 0.52 * modal) * atk_env + transient * (0.75 + 0.25 * vel)
    raw_f32 = raw.astype(np.float32)

    # 4) Classical guitar hollow body cavity resonance (100-220 Hz air/top modes + 420 Hz bloom)
    air_mode = biquad_bandpass(raw_f32, center_hz=112.0, q_factor=2.5, sample_rate=sample_rate)
    top_mode = biquad_bandpass(raw_f32, center_hz=205.0, q_factor=2.8, sample_rate=sample_rate)
    warm_mode = biquad_bandpass(raw_f32, center_hz=420.0, q_factor=2.0, sample_rate=sample_rate)
    bodied = (
        raw_f32
        + np.float32(body_amt * 0.42) * air_mode
        + np.float32(body_amt * 0.34) * top_mode
        + np.float32(body_amt * 0.18) * warm_mode
    ).astype(np.float32)

    # Gentle nylon acoustic rolloff & sub-rumble cleanup
    lpf_hz = float(np.clip(3900.0 - 1150.0 * warm + 650.0 * vel, 2100.0, 4800.0))
    shaped = lowpass_filter(
        highpass_filter(bodied, 68.0, order=2, sample_rate=sample_rate),
        lpf_hz,
        order=2,
        sample_rate=sample_rate,
    )

    # Click-free natural decay release at buffer end
    rel_n = min(n // 3, int(round(0.045 * float(sample_rate))))
    if rel_n > 1:
        shaped = shaped.copy()
        fade = 0.5 * (1.0 + np.cos(np.linspace(0.0, math.pi, rel_n, dtype=np.float32)))
        shaped[-rel_n:] *= fade

    peak = float(np.max(np.abs(shaped)))
    if peak > 1e-6:
        shaped = shaped * np.float32((0.88 * vel) / peak)
    return soft_clip(shaped, drive=1.08).astype(np.float32)


# =============================================================================
# Batch 6: Rapid-Fire Gating & Continuous Sound-Morphing DSP
# =============================================================================

_GATE_DIVISIONS_PER_BAR: dict[str, int] = {
    "1/4": 4,
    "1/8": 8,
    "1/8T": 12,
    "1/16": 16,
    "1/16T": 24,
    "1/32": 32,
}

# Parallel F1/F2/F3 resonant cavity formant presets (Hz) for formant_filter_morph
_FORMANT_MORPH_PRESETS: dict[str, tuple[float, float, float]] = {
    "ah": (730.0, 1090.0, 2440.0),
    "eh": (530.0, 1840.0, 2480.0),
    "ee": (290.0, 2290.0, 3010.0),
    "oh": (570.0, 840.0, 2410.0),
    "oo": (310.0, 870.0, 2240.0),
    "uh": (480.0, 1180.0, 2380.0),
    "hollow": (340.0, 1120.0, 2680.0),
    "dark": (260.0, 740.0, 1980.0),
    "metal": (460.0, 1620.0, 3180.0),
    "throat": (620.0, 1280.0, 2520.0),
    "glass": (380.0, 2140.0, 3420.0),
}


def _parse_trance_gate_mask(step_mask: Optional[str | Sequence[int | float]]) -> list[float]:
    """Parse a trance-gate step mask string ('x.xx.x..') or numeric sequence into [0, 1]."""
    if step_mask is None:
        return [1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0, 1.0, 1.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0]
    if isinstance(step_mask, str):
        parsed: list[float] = []
        for ch in step_mask.strip():
            if ch in (" ", "|", "_"):
                continue
            if ch in ("x", "X", "1"):
                parsed.append(1.0)
            elif ch in ("o", "O"):
                parsed.append(0.65)
            else:
                parsed.append(0.0)
        return parsed or [1.0]
    vals = [float(np.clip(v, 0.0, 1.0)) for v in step_mask]
    return vals or [1.0]


def trance_gate_chopper(  # pylint: disable=too-many-arguments,too-many-locals
    audio: np.ndarray,
    samples_per_bar: int,
    *,
    division: str | int = "1/16",
    step_mask: Optional[str | Sequence[int | float]] = None,
    duty_cycle: float = 0.55,
    fade_ms: float = 2.5,
    pan_spread: float = 0.0,
    depth: float = 1.0,
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    """Apply sample-accurate, click-free rapid-fire rhythmic gating to pads, chords, or bass tails.

    Parameters
    ----------
    audio:
        Mono ``(N,)`` or stereo ``(N, 2)`` input audio array.
    samples_per_bar:
        Exact integer sample length of one 4/4 bar.
    division:
        Rhythmic grid division (``"1/16"``, ``"1/32"``, ``"1/16T"``, ``"1/8"``, ``"1/8T"``,
        ``"1/4"``) or positive integer steps per bar.
    step_mask:
        Repeating gate mask as string (e.g. ``"x.xx.x.x"``) or sequence of weights in ``[0, 1]``.
    duty_cycle:
        Fraction of each step window kept open (clamped to ``[0.20, 0.85]``).
    fade_ms:
        Click-free Hann crossfade edge width in milliseconds (default ``2.5 ms``).
    pan_spread:
        Optional alternating stereo pan spread in ``[-1.0, 1.0]`` across active bursts.
    depth:
        Gate modulation depth in ``[0.0, 1.0]`` (``1.0`` chops completely to silence between hits).
    """
    stereo = to_stereo(np.asarray(audio, dtype=np.float32))
    n = stereo.shape[0]
    if n == 0:
        return make_stereo_buffer(0)

    spb = max(1, int(samples_per_bar))
    if isinstance(division, int):
        steps_per_bar = max(1, division)
    else:
        key = str(division).strip().upper()
        if key not in _GATE_DIVISIONS_PER_BAR:
            valid = ", ".join(sorted(_GATE_DIVISIONS_PER_BAR))
            raise ValueError(f"Unknown gate division {division!r}; expected one of: {valid}")
        steps_per_bar = _GATE_DIVISIONS_PER_BAR[key]

    mask = _parse_trance_gate_mask(step_mask)
    duty = float(np.clip(duty_cycle, 0.20, 0.85))
    dep = float(np.clip(depth, 0.0, 1.0))
    spread = float(np.clip(pan_spread, -1.0, 1.0))
    fade_n_target = max(2, int(round(max(0.5, float(fade_ms)) * 0.001 * float(sample_rate))))

    gate_l = np.full(n, 1.0 - dep, dtype=np.float32)
    gate_r = np.full(n, 1.0 - dep, dtype=np.float32)

    n_bars = (n + spb - 1) // spb
    total_steps = n_bars * steps_per_bar
    active_idx = 0

    for st in range(total_steps):
        s0 = (st * spb) // steps_per_bar
        if s0 >= n:
            break
        s1_grid = ((st + 1) * spb) // steps_per_bar
        step_len = max(4, s1_grid - s0)
        weight = mask[st % len(mask)]
        if weight <= 1e-4:
            continue

        open_len = min(n - s0, max(4, int(round(step_len * duty))))
        if open_len < 4:
            continue

        win = np.full(open_len, weight, dtype=np.float32)
        fn = min(fade_n_target, open_len // 2)
        if fn >= 2:
            hann_up = (0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, fn, dtype=np.float32))))
            win[:fn] *= hann_up
            win[-fn:] *= hann_up[::-1]

        if abs(spread) > 1e-4:
            step_pan = spread if (active_idx % 2 == 1) else -spread
            ang = (step_pan + 1.0) * (math.pi / 4.0)
            g_l = float(math.cos(ang) * math.sqrt(2.0))
            g_r = float(math.sin(ang) * math.sqrt(2.0))
        else:
            g_l = 1.0
            g_r = 1.0
        active_idx += 1

        env_l = (1.0 - dep) + dep * win * np.float32(g_l)
        env_r = (1.0 - dep) + dep * win * np.float32(g_r)
        gate_l[s0 : s0 + open_len] = np.maximum(gate_l[s0 : s0 + open_len], env_l)
        gate_r[s0 : s0 + open_len] = np.maximum(gate_r[s0 : s0 + open_len], env_r)

    out = make_stereo_buffer(n)
    out[:, 0] = stereo[:, 0] * gate_l
    out[:, 1] = stereo[:, 1] * gate_r
    return out.astype(np.float32)


def _resolve_formant_triple(state: str | Sequence[float]) -> tuple[float, float, float]:
    """Resolve a named formant vowel/cavity preset or 3-tuple of Hz frequencies."""
    if isinstance(state, str):
        key = state.strip().lower()
        if key not in _FORMANT_MORPH_PRESETS:
            valid = ", ".join(sorted(_FORMANT_MORPH_PRESETS))
            raise ValueError(f"Unknown formant state {state!r}; expected one of: {valid}")
        return _FORMANT_MORPH_PRESETS[key]
    vals = tuple(float(v) for v in state)
    if len(vals) != 3:
        raise ValueError(
            f"Formant state sequence must contain 3 Hz values (F1, F2, F3), got {vals!r}"
        )
    return (
        max(120.0, vals[0]),
        max(300.0, vals[1]),
        max(800.0, vals[2]),
    )


def _biquad_bandpass_coeffs(
    center_hz: float,
    q_factor: float,
    sample_rate: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Return normalized RBJ constant-0dB-peak biquad bandpass (b, a) arrays."""
    nyq = 0.5 * float(sample_rate)
    fc = float(np.clip(center_hz, 40.0, nyq * 0.94))
    q = max(0.4, float(q_factor))
    w0 = 2.0 * math.pi * fc / float(sample_rate)
    alpha = math.sin(w0) / (2.0 * q)
    a0 = 1.0 + alpha
    b = np.array([alpha / a0, 0.0, -alpha / a0], dtype=np.float64)
    a = np.array([1.0, (-2.0 * math.cos(w0)) / a0, (1.0 - alpha) / a0], dtype=np.float64)
    return b, a


def formant_filter_morph(  # pylint: disable=too-many-arguments,too-many-locals
    audio: np.ndarray,
    start_state: str | Sequence[float] = "oo",
    end_state: str | Sequence[float] = "eh",
    *,
    q_factor: float = 4.6,
    mix: float = 0.85,
    curve: str = "cosine",
    dry_highpass_hz: float = 120.0,
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    """Time-varying parallel F1/F2/F3 resonant cavity filter morphing across a note or phrase.

    Sweeps three parallel RBJ bandpass formant cavities exponentially from ``start_state`` to
    ``end_state`` (named vowel/cavity presets like ``"oo"``, ``"ah"``, ``"eh"``, ``"ee"``,
    ``"hollow"``, ``"dark"``, ``"metal"``, ``"glass"``, or explicit ``(F1, F2, F3)`` Hz tuples).
    Works seamlessly with or without SciPy.
    """
    arr = np.asarray(audio, dtype=np.float32)
    n = arr.shape[0]
    if n == 0:
        return arr.copy()

    f_start = _resolve_formant_triple(start_state)
    f_end = _resolve_formant_triple(end_state)
    q_base = max(0.8, float(q_factor))
    q_bands = (q_base * 0.90, q_base * 1.12, q_base * 1.30)
    band_gains = (1.15, 1.05, 0.78)
    wet_m = float(np.clip(mix, 0.0, 1.0))

    def _eval_morph_u(progress: float) -> float:
        p = float(np.clip(progress, 0.0, 1.0))
        c_key = str(curve).strip().lower()
        if c_key == "cosine":
            return 0.5 * (1.0 - math.cos(math.pi * p))
        if c_key == "linear":
            return p
        if c_key == "exp":
            return p * p
        if c_key == "arch":
            return math.sin(math.pi * p)
        raise ValueError(
            f"Unknown morph curve {curve!r}; expected 'cosine', 'linear', 'exp', or 'arch'"
        )

    if scipy_signal is not None:
        chunk_size = 512
        num_chunks = max(1, (n + chunk_size - 1) // chunk_size)
        wet = np.zeros_like(arr, dtype=np.float32)
        zi_states: list[Optional[np.ndarray]] = [None, None, None]

        for c_idx in range(num_chunks):
            s0 = c_idx * chunk_size
            s1 = min(n, s0 + chunk_size)
            u = _eval_morph_u((s0 + 0.5 * (s1 - s0)) / max(1.0, float(n)))
            seg = arr[s0:s1]
            acc = np.zeros_like(seg, dtype=np.float64)
            for b_i in range(3):
                fc = f_start[b_i] * ((f_end[b_i] / f_start[b_i]) ** u)
                b_c, a_c = _biquad_bandpass_coeffs(fc, q_bands[b_i], sample_rate)
                if zi_states[b_i] is None:
                    zi_states[b_i] = (
                        np.zeros((2, arr.shape[1]), dtype=np.float64)
                        if arr.ndim == 2
                        else np.zeros(2, dtype=np.float64)
                    )
                filt_seg, zi_next = scipy_signal.lfilter(b_c, a_c, seg, axis=0, zi=zi_states[b_i])
                zi_states[b_i] = zi_next
                acc += filt_seg * band_gains[b_i]
            wet[s0:s1] = acc.astype(np.float32)
    else:
        # Pure-NumPy 50% overlap-add Hann-windowed parallel biquad response sweep
        frame_size = 2048 if n >= 4096 else 512
        hop = frame_size // 2
        n_fft = frame_size * 2
        window = (
            0.5 * (1.0 - np.cos(2.0 * np.pi * np.arange(frame_size) / float(frame_size)))
        ).astype(np.float64)
        freqs = np.fft.rfftfreq(n_fft, d=1.0 / float(sample_rate))
        z_inv = np.exp(-1j * 2.0 * np.pi * freqs / float(sample_rate))
        z_inv2 = z_inv * z_inv

        pad_left = hop
        pad_right = frame_size
        if arr.ndim == 1:
            padded = np.pad(arr.astype(np.float64), (pad_left, pad_right))
            out_acc = np.zeros(padded.shape[0] + frame_size, dtype=np.float64)
        else:
            padded = np.pad(arr.astype(np.float64), ((pad_left, pad_right), (0, 0)))
            out_acc = np.zeros((padded.shape[0] + frame_size, arr.shape[1]), dtype=np.float64)

        num_frames = (padded.shape[0] - frame_size) // hop + 1
        for f_idx in range(num_frames):
            pos = f_idx * hop
            center = pos + hop - pad_left
            u = _eval_morph_u(center / max(1.0, float(n - 1)))
            h_sum = np.zeros_like(z_inv, dtype=np.complex128)
            for b_i in range(3):
                fc = f_start[b_i] * ((f_end[b_i] / f_start[b_i]) ** u)
                b_c, a_c = _biquad_bandpass_coeffs(fc, q_bands[b_i], sample_rate)
                h_band = (b_c[0] + b_c[1] * z_inv + b_c[2] * z_inv2) / (
                    a_c[0] + a_c[1] * z_inv + a_c[2] * z_inv2
                )
                h_sum += h_band * band_gains[b_i]

            if arr.ndim == 1:
                chunk = padded[pos : pos + frame_size] * window
                out_acc[pos : pos + n_fft] += np.fft.irfft(
                    np.fft.rfft(chunk, n=n_fft) * h_sum, n=n_fft
                )
            else:
                chunk = padded[pos : pos + frame_size] * window[:, np.newaxis]
                out_acc[pos : pos + n_fft] += np.fft.irfft(
                    np.fft.rfft(chunk, n=n_fft, axis=0) * h_sum[:, np.newaxis],
                    n=n_fft,
                    axis=0,
                )

        wet = out_acc[pad_left : pad_left + n].astype(np.float32)

    if dry_highpass_hz > 20.0:
        wet = highpass_filter(
            wet, cutoff_hz=float(dry_highpass_hz), order=2, sample_rate=sample_rate
        )

    # Preserve input loudness smoothly while letting formant cavities color the timbre
    in_rms = float(np.sqrt(np.mean(arr.astype(np.float64) ** 2)))
    wet_rms = float(np.sqrt(np.mean(wet.astype(np.float64) ** 2)))
    if in_rms > 1e-6 and wet_rms > 1e-6:
        wet = wet * np.float32(min(2.4, in_rms / wet_rms))

    out = arr * np.float32(1.0 - wet_m) + wet * np.float32(wet_m)
    return out.astype(np.float32)


def morphing_synth_voice(  # pylint: disable=too-many-arguments,too-many-locals
    freq: float,
    duration: float = 0.65,
    *,
    pitch_bend_st: float = -1.5,
    bend_curve: float = 1.6,
    start_cutoff_hz: float = 3400.0,
    end_cutoff_hz: float = 920.0,
    resonance_q: float = 3.2,
    end_drive: float = 2.8,
    end_bitcrush_bits: int = 6,
    end_decimate: int = 3,
    bitcrush_mix: float = 0.42,
    morph_curve: float = 1.35,
    attack_s: float = 0.008,
    release_s: float = 0.065,
    seed: int = 6101,
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    """Synthesize a note whose timbre & pitch continuously morph from attack to release.

    Morphs smoothly across each note's duration from a thin glassy sine/bell ping attack
    into a saturated resonant bandpass-swept saw/PWM rasp with optional downward pitch bend
    (e.g. ``-1`` to ``-3 st``) and a bitcrushed grit tail. Deterministic via ``seed``.
    """
    dur = max(0.03, float(duration))
    n = max(32, int(round(dur * float(sample_rate))))
    t = np.arange(n, dtype=np.float64) / float(sample_rate)
    u = np.linspace(0.0, 1.0, n, dtype=np.float64)
    f0 = max(40.0, float(freq))

    # 1) Continuous pitch curve with optional downward bend (-1 to -3 st) + micro-drift
    rng = np.random.default_rng(int(seed))
    drift_cents = float(rng.uniform(-3.0, 3.0))
    bend_u = np.power(u, max(0.35, float(bend_curve)))
    f_curve = f0 * np.power(2.0, (float(pitch_bend_st) * bend_u + drift_cents / 100.0) / 12.0)
    phase = np.cumsum(f_curve) / float(sample_rate)
    frac = phase % 1.0

    # 2) Start voice: thin glassy sine/bell ping attack
    fm_ping = 0.65 * np.exp(-t / max(0.025, dur * 0.22)) * np.sin(2.0 * np.pi * (phase * 3.01))
    glass_core = (
        0.66 * np.sin(2.0 * np.pi * phase + fm_ping)
        + 0.24 * np.sin(2.0 * np.pi * (phase * 2.0)) * np.exp(-t / max(0.06, dur * 0.45))
        + 0.14 * np.sin(2.0 * np.pi * (phase * 4.03)) * np.exp(-t / max(0.03, dur * 0.20))
    ).astype(np.float32)

    # 3) End voice: saturated resonant bandpass-swept saw/PWM rasp + bitcrush grit tail
    pw = 0.28 + 0.14 * np.sin(2.0 * np.pi * 2.4 * t + float(rng.uniform(0.0, 2.0 * math.pi)))
    saw = 2.0 * frac - 1.0
    pwm = np.where(frac < pw, 1.0, -1.0)
    det_phase = np.cumsum((f_curve * 1.0045) / float(sample_rate))
    saw_det = 2.0 * (det_phase % 1.0) - 1.0
    rasp_raw = (0.48 * saw + 0.34 * pwm + 0.18 * saw_det).astype(np.float32)

    # Swept resonant bandpass + lowpass cavity sculpting the rasp tail
    c0 = float(np.clip(start_cutoff_hz, 160.0, sample_rate * 0.44))
    c1 = float(np.clip(end_cutoff_hz, 160.0, sample_rate * 0.44))
    rasp_bp = formant_filter_morph(
        rasp_raw,
        start_state=(max(200.0, c0 * 0.45), c0, min(sample_rate * 0.43, c0 * 1.65)),
        end_state=(max(180.0, c1 * 0.45), c1, min(sample_rate * 0.43, c1 * 1.85)),
        q_factor=max(1.2, float(resonance_q)),
        mix=0.78,
        curve="linear",
        dry_highpass_hz=180.0,
        sample_rate=sample_rate,
    )
    rasp_lp = lowpass_sweep(
        rasp_bp,
        start_hz=max(c0 * 1.2, 1200.0),
        end_hz=max(c1 * 1.35, 650.0),
        order=2,
        sample_rate=sample_rate,
    )

    morph_w = np.power(u, max(0.25, float(morph_curve))).astype(np.float32)
    drive_curve = (1.0 + (max(1.0, float(end_drive)) - 1.0) * morph_w).astype(np.float32)
    rasp_sat = drive_ramp(rasp_lp, drive_curve, sample_rate=sample_rate)

    # Bitcrush grit blooming progressively into the tail
    grit_m = float(np.clip(bitcrush_mix, 0.0, 0.95))
    if grit_m > 1e-4:
        crushed = bitcrush(
            rasp_sat,
            bits=max(3, int(end_bitcrush_bits)),
            decimate=max(1, int(end_decimate)),
        )
        crushed = lowpass_filter(crushed, cutoff_hz=5400.0, order=2, sample_rate=sample_rate)
        tail_grit = np.power(morph_w, 1.45) * np.float32(grit_m)
        rasp_final = (
            rasp_sat * (np.float32(1.0) - tail_grit * np.float32(0.55)) + crushed * tail_grit
        )
    else:
        rasp_final = rasp_sat

    # 4) Continuous glassy -> saturated-rasp timbre morph
    morphed = glass_core * (np.float32(1.0) - morph_w) + rasp_final * morph_w
    morphed = highpass_filter(morphed, cutoff_hz=175.0, order=2, sample_rate=sample_rate)

    env = adsr_envelope(
        n,
        attack_s=min(float(attack_s), dur * 0.22),
        decay_s=min(0.16, dur * 0.35),
        sustain=0.74,
        release_s=min(float(release_s), dur * 0.30),
        sample_rate=sample_rate,
    )
    shaped = soft_clip(morphed * env, drive=1.18)
    peak = float(np.max(np.abs(shaped)))
    if peak > 1e-6:
        shaped = shaped * np.float32(0.84 / max(0.84, peak))
    return shaped.astype(np.float32)


# =============================================================================
# Batch 7 Chiptune & Hybrid Polish DSP: Variable-Duty Pulse & NES Triangle Bass
# =============================================================================

_VALID_CHIP_DUTIES: tuple[float, ...] = (0.125, 0.25, 0.50)


def _coerce_duty_value(val: float | str) -> float:
    """Parse a chiptune duty cycle (0.125, 0.25, 0.50 or '12.5%', '25%', '50%')."""
    if isinstance(val, str):
        cleaned = val.strip().rstrip("%")
        num = float(cleaned)
        if num > 1.0:
            num *= 0.01
        return float(np.clip(num, 0.06, 0.94))
    num = float(val)
    if num > 1.0:
        num *= 0.01
    return float(np.clip(num, 0.06, 0.94))


def _polyblep_residual(frac: np.ndarray, dt: np.ndarray) -> np.ndarray:
    """Vectorized 2-sample PolyBLEP residual reducing high-frequency pulse aliasing."""
    safe_dt = np.maximum(1e-7, dt)
    out = np.zeros_like(frac, dtype=np.float64)
    m_start = frac < safe_dt
    if np.any(m_start):
        t = frac[m_start] / safe_dt[m_start]
        out[m_start] = t + t - t * t - 1.0
    m_end = frac > (1.0 - safe_dt)
    if np.any(m_end):
        t = (frac[m_end] - 1.0) / safe_dt[m_end]
        out[m_end] = t * t + t + t + 1.0
    return out


def _build_duty_curve(
    num_samples: int,
    duty: float | str | Sequence[float | str],
    duty_end: Optional[float | str],
    duty_switch_at: float,
    duty_smooth_ms: float,
    sample_rate: int,
) -> np.ndarray:
    """Build a smooth per-sample duty-cycle curve supporting 12.5%, 25%, and 50% switches."""
    n = max(1, int(num_samples))
    smooth_n = max(1, int(round(max(0.2, float(duty_smooth_ms)) * 0.001 * float(sample_rate))))

    if isinstance(duty, (list, tuple)) and len(duty) > 0:
        stages = [_coerce_duty_value(d) for d in duty]
        if len(stages) == 1:
            return np.full(n, stages[0], dtype=np.float64)
        curve = np.empty(n, dtype=np.float64)
        k_stages = len(stages)
        for idx, d_val in enumerate(stages):
            s0 = (idx * n) // k_stages
            s1 = ((idx + 1) * n) // k_stages
            curve[s0:s1] = d_val
        for idx in range(1, k_stages):
            b_pos = (idx * n) // k_stages
            half = min(smooth_n // 2, max(1, (n // k_stages) // 3))
            a0 = max(0, b_pos - half)
            a1 = min(n, b_pos + half)
            if a1 > a0:
                u = np.linspace(0.0, 1.0, a1 - a0, dtype=np.float64)
                w = 0.5 * (1.0 - np.cos(np.pi * u))
                curve[a0:a1] = stages[idx - 1] * (1.0 - w) + stages[idx] * w
        return curve

    d_start = _coerce_duty_value(duty)  # type: ignore[arg-type]
    if duty_end is None:
        return np.full(n, d_start, dtype=np.float64)

    d_stop = _coerce_duty_value(duty_end)
    if abs(d_stop - d_start) < 1e-5:
        return np.full(n, d_start, dtype=np.float64)

    sw_pos = int(round(float(np.clip(duty_switch_at, 0.05, 0.95)) * n))
    half = min(smooth_n // 2, max(1, min(sw_pos, n - sw_pos)))
    curve = np.empty(n, dtype=np.float64)
    curve[:sw_pos] = d_start
    curve[sw_pos:] = d_stop
    a0 = max(0, sw_pos - half)
    a1 = min(n, sw_pos + half)
    if a1 > a0:
        u = np.linspace(0.0, 1.0, a1 - a0, dtype=np.float64)
        w = 0.5 * (1.0 - np.cos(np.pi * u))
        curve[a0:a1] = d_start * (1.0 - w) + d_stop * w
    return curve


def synth_pulse_duty_lead(  # pylint: disable=too-many-arguments,too-many-locals
    freq: float,
    duration: float = 0.25,
    *,
    duty: float | str | Sequence[float | str] = 0.25,
    duty_end: Optional[float | str] = None,
    duty_switch_at: float = 0.45,
    duty_smooth_ms: float = 5.0,
    slide_from_freq: Optional[float] = None,
    glide_ms: float = 28.0,
    vibrato_hz: float = 5.8,
    vibrato_depth: float = 0.006,
    vibrato_delay_s: float = 0.065,
    attack_s: float = 0.0025,
    decay_s: float = 0.075,
    sustain: float = 0.74,
    release_s: float = 0.022,
    brightness_hz: float = 11500.0,
    velocity: float = 1.0,
    seed: int = 7101,
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    """Authentic 8-bit/16-bit variable duty-cycle pulse oscillator (12.5%, 25%, 50%).

    Supports smooth mid-note or multi-step duty switching (e.g., ``duty=0.125, duty_end=0.25``
    or ``duty=(0.125, 0.25, 0.50)``), subtle delayed vibrato, optional portamento glide,
    PolyBLEP alias-reduced crisp edges, and DC-free duty transitions.
    """
    dur = max(0.015, float(duration))
    n = max(16, int(round(dur * float(sample_rate))))
    t = np.arange(n, dtype=np.float64) / float(sample_rate)
    f0 = max(28.0, float(freq))
    vel = float(np.clip(velocity, 0.08, 1.35))

    rng = np.random.default_rng(int(seed))
    micro_cents = float(rng.uniform(-1.5, 1.5))
    f_target = f0 * (2.0 ** (micro_cents / 1200.0))

    if slide_from_freq is not None and abs(float(slide_from_freq) - f0) > 0.1:
        f_from = max(28.0, float(slide_from_freq))
        glide_s = min(max(0.006, float(glide_ms) * 0.001), dur * 0.45)
        prog = np.clip(t / glide_s, 0.0, 1.0)
        smooth_p = prog * prog * (3.0 - 2.0 * prog)
        base_f = f_from * np.power(f_target / f_from, smooth_p)
    else:
        base_f = np.full(n, f_target, dtype=np.float64)

    vib_d = max(0.0, float(vibrato_depth))
    if vib_d > 1e-6:
        v_del = min(float(vibrato_delay_s), dur * 0.45)
        vib_onset = np.clip((t - v_del) / max(0.025, min(0.11, dur * 0.35)), 0.0, 1.0)
        vib_mod = 1.0 + vib_d * vib_onset * np.sin(2.0 * np.pi * float(vibrato_hz) * t)
        f_inst = base_f * vib_mod
    else:
        f_inst = base_f

    dt = np.clip(f_inst / float(sample_rate), 1e-6, 0.45)
    phase = np.cumsum(dt)
    frac = phase % 1.0

    duty_curve = _build_duty_curve(
        n,
        duty=duty,
        duty_end=duty_end,
        duty_switch_at=duty_switch_at,
        duty_smooth_ms=duty_smooth_ms,
        sample_rate=sample_rate,
    )

    # Crisp PolyBLEP pulse with zero-DC offset compensation across duty switches
    raw_pulse = np.where(frac < duty_curve, 1.0, -1.0)
    raw_pulse += _polyblep_residual(frac, dt)
    shifted_frac = (frac - duty_curve) % 1.0
    raw_pulse -= _polyblep_residual(shifted_frac, dt)
    dc_bias = 2.0 * duty_curve - 1.0
    zero_mean_pulse = raw_pulse - dc_bias

    # Gentle RMS compensation so 12.5% duty stays lively alongside 50% square
    rms_comp = 0.78 + 0.22 / np.sqrt(np.maximum(0.32, 4.0 * duty_curve * (1.0 - duty_curve)))
    sig = (zero_mean_pulse * rms_comp).astype(np.float32)

    # Crisp 8-bit/16-bit DAC bandwidth guard (keeps bright pulse harmonics without harsh fizz)
    bright_lim = float(np.clip(brightness_hz, 1200.0, float(sample_rate) * 0.44))
    sig = lowpass_filter(sig, cutoff_hz=bright_lim, order=2, sample_rate=sample_rate)
    sig = highpass_filter(sig, cutoff_hz=55.0, order=1, sample_rate=sample_rate)

    env = adsr_envelope(
        n,
        attack_s=min(float(attack_s), dur * 0.20),
        decay_s=min(float(decay_s), dur * 0.45),
        sustain=float(np.clip(sustain, 0.05, 1.0)),
        release_s=min(float(release_s), dur * 0.30),
        sample_rate=sample_rate,
    )
    out = sig * env * np.float32(0.76 * vel)
    peak = float(np.max(np.abs(out)))
    if peak > 0.96:
        out = (out * np.float32(0.96 / peak)).astype(np.float32)
    return out.astype(np.float32)

def synth_nes_triangle_bass(  # pylint: disable=too-many-arguments,too-many-locals
    freq: float,
    duration: float = 0.25,
    *,
    retro_mix: float = 0.80,
    punch_semitones: float = 7.0,
    punch_ms: float = 16.0,
    slide_to_freq: Optional[float] = None,
    cutoff_hz: float = 4200.0,
    sub_cutoff_hz: float = 120.0,
    attack_s: float = 0.002,
    release_s: float = 0.016,
    velocity: float = 1.0,
    seed: int = 7201,
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    """16-step quantized 4-bit NES triangle bass (80%) + clean mono sub fundamental (20%).

    Reproduces the authentic NES 2A03 32-step / 16-level quantized triangle staircase crunch
    blended with a clean mono sub-fundamental and a crisp pitch-drop attack punch.
    """
    dur = max(0.015, float(duration))
    n = max(16, int(round(dur * float(sample_rate))))
    t = np.arange(n, dtype=np.float64) / float(sample_rate)
    f0 = max(24.0, float(freq))
    vel = float(np.clip(velocity, 0.08, 1.35))
    r_mix = float(np.clip(retro_mix, 0.0, 1.0))
    sub_mix = 1.0 - r_mix

    rng = np.random.default_rng(int(seed))
    phase_init = float(rng.uniform(0.0, 0.02))

    # Optional glide to next bass note
    if slide_to_freq is not None and abs(float(slide_to_freq) - f0) > 0.1:
        f_end = max(24.0, float(slide_to_freq))
        prog = np.clip((t - dur * 0.40) / max(0.018, dur * 0.45), 0.0, 1.0)
        base_f = f0 * np.power(f_end / f0, prog)
    else:
        base_f = np.full(n, f0, dtype=np.float64)

    # Pitch-drop attack punch (gives crisp NES bass definition without losing low weight)
    p_st = max(0.0, float(punch_semitones))
    p_s = max(0.0, float(punch_ms)) * 0.001
    if p_st > 1e-4 and p_s > 1e-4:
        punch_env = np.exp(-t / max(0.0018, p_s * 0.28))
        f_curve = base_f * np.power(2.0, (p_st * punch_env) / 12.0)
    else:
        f_curve = base_f

    phase = phase_init + np.cumsum(f_curve) / float(sample_rate)
    frac = phase % 1.0

    # Exact NES 2A03 32-step / 16-level 4-bit quantized triangle wave (values 0..15 -> [-1, +1])
    step32 = np.floor(frac * 32.0).astype(np.int32)
    nes_lvl = np.where(step32 < 16, 15 - step32, step32 - 16).astype(np.float64)
    nes_tri = ((nes_lvl / 7.5) - 1.0).astype(np.float32)

    # Gentle DAC lowpass preserves authentic 4-bit staircase crunch without ugly Nyquist hash
    nes_filt = lowpass_filter(
        nes_tri,
        cutoff_hz=float(np.clip(cutoff_hz, 800.0, float(sample_rate) * 0.42)),
        order=2,
        sample_rate=sample_rate,
    )

    # Clean mono modern sub-fundamental (20% weight by default)
    sub_sine = np.sin(2.0 * np.pi * phase).astype(np.float32)
    sub_clean = lowpass_filter(
        sub_sine,
        cutoff_hz=float(np.clip(sub_cutoff_hz, 60.0, 220.0)),
        order=3,
        sample_rate=sample_rate,
    )

    combined = (nes_filt * np.float32(r_mix) + sub_clean * np.float32(sub_mix * 1.15)).astype(
        np.float32
    )

    # Crisp NES-style punchy gate envelope with smooth anti-click attack & release
    att_n = min(n // 4, max(2, int(round(max(0.0008, float(attack_s)) * float(sample_rate)))))
    rel_n = min(n // 2, max(4, int(round(max(0.004, float(release_s)) * float(sample_rate)))))
    env = np.ones(n, dtype=np.float32)
    # Slight natural sustain sag keeps bouncing bass lines tight
    env *= (0.86 + 0.14 * np.exp(-t / max(0.045, dur * 0.55))).astype(np.float32)
    if att_n >= 2:
        env[:att_n] *= np.linspace(0.0, 1.0, att_n, dtype=np.float32)
    if rel_n >= 2:
        env[-rel_n:] *= 0.5 * (1.0 + np.cos(np.linspace(0.0, np.pi, rel_n, dtype=np.float32)))

    out = soft_clip(combined * env * np.float32(0.92 * vel), drive=1.18)
    peak = float(np.max(np.abs(out)))
    if peak > 0.96:
        out = (out * np.float32(0.96 / peak)).astype(np.float32)
    return out.astype(np.float32)


# =============================================================================
# Batch 8 Late-90s Keygen / .XM Tracker DSP: Orch Hit, OPL3 FM Bell & FM Bass
# =============================================================================

_ORCH_HIT_INTERVALS: dict[str, tuple[int, ...]] = {
    "minor": (-12, 0, 3, 7, 12),
    "major": (-12, 0, 4, 7, 12),
    "power": (-12, 0, 7, 12),
    "dim": (-12, 0, 3, 6, 12),
    "sus4": (-12, 0, 5, 7, 12),
}


def synth_tracker_orch_hit(  # pylint: disable=too-many-arguments,too-many-locals
    freq: float,
    duration: float = 0.16,
    *,
    chord_quality: str = "minor",
    sample_hold_hz: float = 11025.0,
    bits: int = 8,
    brightness_hz: float = 7800.0,
    velocity: float = 1.0,
    seed: int = 8101,
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    """Late-90s .XM tracker orchestra/synth chord stab with 11025 Hz ZOH aliasing crunch.

    Combines layered brassy sawtooth/string harmonics (root + minor/major 3rd + 5th + octave
    + brass sub anchor), a crisp brass/timpani onset punch, true zero-order-hold sample-and-hold
    aliasing at ``sample_hold_hz`` (default ``11025 Hz``), and a punchy 130-180 ms stab envelope.
    """
    dur = max(0.06, float(duration))
    n = max(32, int(round(dur * float(sample_rate))))
    t = np.arange(n, dtype=np.float64) / float(sample_rate)
    f0 = max(55.0, float(freq))
    vel = float(np.clip(velocity, 0.1, 1.35))

    q_key = str(chord_quality).strip().lower()
    if q_key not in _ORCH_HIT_INTERVALS:
        valid = ", ".join(sorted(_ORCH_HIT_INTERVALS))
        raise ValueError(f"Unknown chord_quality {chord_quality!r}; expected one of: {valid}")

    rng = np.random.default_rng(int(seed))
    intervals = _ORCH_HIT_INTERVALS[q_key]
    voice_weights = (0.48, 0.92, 0.74, 0.84, 0.66)

    # Slight brassy onset pitch bend-up settle (~+18 cents -> 0 over 14 ms) for classic sampler slam
    pitch_flare = np.power(2.0, (18.0 * np.exp(-t / 0.014)) / 1200.0)
    mix = np.zeros(n, dtype=np.float64)

    for idx, semi in enumerate(intervals):
        w = voice_weights[idx] if idx < len(voice_weights) else 0.65
        base_hz = f0 * (2.0 ** (semi / 12.0))
        # Detuned brass saw + lush string companion pair per chord tone
        for det_cents, v_gain in ((-9.0, 0.42), (0.0, 0.56), (9.5, 0.42)):
            f_v = base_hz * (2.0 ** (det_cents / 1200.0)) * pitch_flare
            ph = float(rng.uniform(0.0, 1.0)) + np.cumsum(f_v) / float(sample_rate)
            frac = ph % 1.0
            saw = 2.0 * frac - 1.0
            brass_pw = np.where(frac < 0.30, 1.0, -1.0)
            mix += w * v_gain * (0.68 * saw + 0.32 * brass_pw)

    # Crisp timpani/brass-blat punch + orchestral snare-burst attack sheen
    timp_f = max(65.0, f0 * 0.5) * (1.0 + 0.85 * np.exp(-t / 0.009))
    timp = np.sin(2.0 * np.pi * np.cumsum(timp_f) / float(sample_rate)) * np.exp(-t / 0.032)
    burst_raw = rng.standard_normal(n).astype(np.float32)
    burst = bandpass_filter(burst_raw, 1600.0, 7200.0, order=2, sample_rate=sample_rate).astype(
        np.float64
    )
    mix = mix / max(1.0, math.sqrt(float(len(intervals)))) + 0.48 * timp + 0.28 * burst * np.exp(
        -t / 0.018
    )

    # Punchy 130-180 ms tracker stab envelope (snappy 2.5 ms attack, taut brassy hold & crisp tail)
    att_s = min(0.0025, dur * 0.08)
    rel_s = min(0.028, dur * 0.24)
    stab_tau = float(np.clip(dur * 0.58, 0.065, 0.14))
    env = np.minimum(1.0, t / max(0.0005, att_s)) * (0.28 + 0.72 * np.exp(-t / stab_tau))
    rel_n = min(n // 2, max(4, int(round(rel_s * float(sample_rate)))))
    if rel_n >= 2:
        env[-rel_n:] *= 0.5 * (1.0 + np.cos(np.linspace(0.0, np.pi, rel_n, dtype=np.float64)))

    pre_hold = (mix * env).astype(np.float32)
    pre_hold = highpass_filter(pre_hold, cutoff_hz=85.0, order=2, sample_rate=sample_rate)
    pk_pre = float(np.max(np.abs(pre_hold)))
    if pk_pre > 1e-6:
        pre_hold = (pre_hold * np.float32(0.92 / pk_pre)).astype(np.float32)

    # True 11025 Hz zero-order-hold sample-and-hold aliasing crunch (no pre-AA filter!)
    hold_hz = float(np.clip(sample_hold_hz, 4000.0, float(sample_rate)))
    dec_step = max(1, int(round(float(sample_rate) / hold_hz)))
    if dec_step > 1:
        hold_idx = (np.arange(n, dtype=np.int64) // dec_step) * dec_step
        zoh = pre_hold[np.minimum(hold_idx, n - 1)]
    else:
        zoh = pre_hold.copy()

    # 8-bit/10-bit tracker sample quantization
    q_bits = max(4, min(16, int(bits)))
    levels = float((1 << q_bits) - 1)
    half_lvl = levels * 0.5
    quant_zoh = (np.round(np.clip(zoh, -1.0, 1.0) * half_lvl) / half_lvl).astype(np.float32)

    # Keep authentic metallic ZOH crunch dominant while sculpting extreme Nyquist harshness
    blended = quant_zoh * np.float32(0.84) + pre_hold * np.float32(0.16)
    bright_lim = float(np.clip(brightness_hz, 2400.0, float(sample_rate) * 0.45))
    shaped = lowpass_filter(blended, cutoff_hz=bright_lim, order=2, sample_rate=sample_rate)
    out = soft_clip(shaped * np.float32(vel * 1.15), drive=1.55)
    peak = float(np.max(np.abs(out)))
    if peak > 0.96:
        out = (out * np.float32(0.96 / peak)).astype(np.float32)
    return out.astype(np.float32)


def synth_opl_fm_bell(  # pylint: disable=too-many-arguments,too-many-locals
    freq: float,
    duration: float = 0.28,
    *,
    mod_ratio: float = 2.0,
    mod_index: float = 4.2,
    mod_decay_s: float = 0.065,
    feedback: float = 0.14,
    brightness_hz: float = 12800.0,
    slide_from_freq: Optional[float] = None,
    glide_ms: float = 24.0,
    vibrato_hz: float = 5.5,
    vibrato_depth: float = 0.004,
    vibrato_delay_s: float = 0.075,
    attack_s: float = 0.0018,
    decay_s: float = 0.14,
    sustain: float = 0.34,
    release_s: float = 0.045,
    velocity: float = 1.0,
    seed: int = 8201,
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    """SoundBlaster OPL3 / AdLib 2-operator FM voice with decaying modulation index.

    Produces bright, glassy late-90s PC demoscene leads, crystalline plucks, and sparkling
    bell chords with optional portamento glide and delayed vibrato.
    """
    dur = max(0.018, float(duration))
    n = max(16, int(round(dur * float(sample_rate))))
    t = np.arange(n, dtype=np.float64) / float(sample_rate)
    f0 = max(32.0, float(freq))
    vel = float(np.clip(velocity, 0.08, 1.35))

    rng = np.random.default_rng(int(seed))
    micro_cents = float(rng.uniform(-1.2, 1.2))
    f_target = f0 * (2.0 ** (micro_cents / 1200.0))

    if slide_from_freq is not None and abs(float(slide_from_freq) - f0) > 0.1:
        f_from = max(32.0, float(slide_from_freq))
        glide_s = min(max(0.006, float(glide_ms) * 0.001), dur * 0.55)
        prog = np.clip(t / glide_s, 0.0, 1.0)
        smooth_p = prog * prog * (3.0 - 2.0 * prog)
        base_f = f_from * np.power(f_target / f_from, smooth_p)
    else:
        base_f = np.full(n, f_target, dtype=np.float64)

    vib_d = max(0.0, float(vibrato_depth))
    if vib_d > 1e-6:
        v_del = min(float(vibrato_delay_s), dur * 0.45)
        vib_onset = np.clip((t - v_del) / max(0.025, min(0.11, dur * 0.35)), 0.0, 1.0)
        f_inst = base_f * (1.0 + vib_d * vib_onset * np.sin(2.0 * np.pi * float(vibrato_hz) * t))
    else:
        f_inst = base_f

    car_phase = 2.0 * np.pi * np.cumsum(f_inst) / float(sample_rate)
    mod_phase = car_phase * max(0.5, float(mod_ratio))

    # Decaying modulation index shapes the glassy OPL3 bell/pluck transient into a pure tail
    m_tau = max(0.008, float(mod_decay_s))
    idx_env = float(np.clip(mod_index, 0.0, 14.0)) * (
        0.16 + 0.84 * np.exp(-t / m_tau)
    )
    fb = float(np.clip(feedback, 0.0, 0.65))
    mod_sig = np.sin(mod_phase + fb * np.sin(mod_phase))
    carrier = np.sin(car_phase + idx_env * mod_sig)

    # Subtle OPL3 half-sine crystal overtone shimmer on attack
    tine_env = np.exp(-t / max(0.014, m_tau * 0.45))
    crystal = np.sin(car_phase * 3.0 + 0.4 * mod_sig) * tine_env * 0.18
    raw = (0.86 * carrier + crystal).astype(np.float32)

    raw = highpass_filter(raw, cutoff_hz=65.0, order=1, sample_rate=sample_rate)
    bright_lim = float(np.clip(brightness_hz, 1600.0, float(sample_rate) * 0.45))
    raw = lowpass_filter(raw, cutoff_hz=bright_lim, order=2, sample_rate=sample_rate)

    env = adsr_envelope(
        n,
        attack_s=min(float(attack_s), dur * 0.15),
        decay_s=min(float(decay_s), dur * 0.55),
        sustain=float(np.clip(sustain, 0.02, 1.0)),
        release_s=min(float(release_s), dur * 0.30),
        sample_rate=sample_rate,
    )
    out = soft_clip(raw * env * np.float32(0.84 * vel), drive=1.18)
    peak = float(np.max(np.abs(out)))
    if peak > 0.96:
        out = (out * np.float32(0.96 / peak)).astype(np.float32)
    return out.astype(np.float32)


def synth_fm_bass(  # pylint: disable=too-many-arguments,too-many-locals
    freq: float,
    duration: float = 0.22,
    *,
    mod_ratio: float = 1.0,
    mod_index: float = 3.4,
    mod_decay_s: float = 0.048,
    slide_from_freq: Optional[float] = None,
    glide_ms: float = 26.0,
    cutoff_hz: float = 3200.0,
    sub_mix: float = 0.32,
    velocity: float = 1.0,
    seed: int = 8301,
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    """Punchy late-90s 2-operator OPL3/YM FM slap bass blended with clean < 120 Hz mono sub."""
    dur = max(0.018, float(duration))
    n = max(16, int(round(dur * float(sample_rate))))
    t = np.arange(n, dtype=np.float64) / float(sample_rate)
    f0 = max(26.0, float(freq))
    vel = float(np.clip(velocity, 0.08, 1.35))

    rng = np.random.default_rng(int(seed))
    phase_init = float(rng.uniform(0.0, 0.02))

    if slide_from_freq is not None and abs(float(slide_from_freq) - f0) > 0.1:
        f_from = max(26.0, float(slide_from_freq))
        glide_s = min(max(0.008, float(glide_ms) * 0.001), dur * 0.65)
        prog = np.clip(t / glide_s, 0.0, 1.0)
        smooth_p = prog * prog * (3.0 - 2.0 * prog)
        f_curve = f_from * np.power(f0 / f_from, smooth_p)
    else:
        f_curve = np.full(n, f0, dtype=np.float64)

    # Snappy FM bass pluck transient
    phase = phase_init + np.cumsum(f_curve) / float(sample_rate)
    car_ph = 2.0 * np.pi * phase
    mod_ph = car_ph * max(0.5, float(mod_ratio))
    idx_env = float(np.clip(mod_index, 0.0, 10.0)) * (
        0.18 + 0.82 * np.exp(-t / max(0.010, float(mod_decay_s)))
    )
    fm_body = np.sin(car_ph + idx_env * np.sin(mod_ph + 0.20 * np.sin(mod_ph))).astype(np.float32)
    fm_body = lowpass_filter(
        fm_body,
        cutoff_hz=float(np.clip(cutoff_hz, 400.0, float(sample_rate) * 0.42)),
        order=2,
        sample_rate=sample_rate,
    )

    sub_w = float(np.clip(sub_mix, 0.0, 0.85))
    sub_clean = lowpass_filter(
        np.sin(car_ph).astype(np.float32), cutoff_hz=120.0, order=3, sample_rate=sample_rate
    )
    combined = (fm_body * np.float32(1.0 - sub_w) + sub_clean * np.float32(sub_w * 1.18)).astype(
        np.float32
    )

    env = adsr_envelope(
        n,
        attack_s=min(0.0022, dur * 0.12),
        decay_s=min(0.095, dur * 0.45),
        sustain=0.68,
        release_s=min(0.022, dur * 0.25),
        sample_rate=sample_rate,
    )
    out = soft_clip(combined * env * np.float32(0.92 * vel), drive=1.28)
    peak = float(np.max(np.abs(out)))
    if peak > 0.96:
        out = (out * np.float32(0.96 / peak)).astype(np.float32)
    return out.astype(np.float32)


# =============================================================================
# Batch 9 World & Ambient-Industrial / IDM DSP: Didgeridoo, Kalimba, Xylophone,
# and Granular Micro-Delay
# =============================================================================


def _sweep_parallel_formants(  # pylint: disable=too-many-arguments,too-many-positional-arguments,too-many-locals
    mono: np.ndarray,
    f1_curve: np.ndarray,
    f2_curve: np.ndarray,
    q1: float,
    q2: float,
    sample_rate: int,
) -> np.ndarray:
    """Apply time-varying parallel F1/F2 vocal-tract bandpass cavities (SciPy + NumPy fallback)."""
    arr = np.asarray(mono, dtype=np.float32)
    n = arr.shape[0]
    if n == 0:
        return arr.copy()

    if scipy_signal is not None:
        chunk_size = 512
        num_chunks = max(1, (n + chunk_size - 1) // chunk_size)
        out = np.zeros(n, dtype=np.float32)
        zi_1 = np.zeros(2, dtype=np.float64)
        zi_2 = np.zeros(2, dtype=np.float64)
        for c_idx in range(num_chunks):
            s0 = c_idx * chunk_size
            s1 = min(n, s0 + chunk_size)
            mid = min(n - 1, (s0 + s1) // 2)
            seg = arr[s0:s1]
            b1, a1 = _biquad_bandpass_coeffs(float(f1_curve[mid]), q1, sample_rate)
            b2, a2 = _biquad_bandpass_coeffs(float(f2_curve[mid]), q2, sample_rate)
            y1, zi_1 = scipy_signal.lfilter(b1, a1, seg, zi=zi_1)
            y2, zi_2 = scipy_signal.lfilter(b2, a2, seg, zi=zi_2)
            out[s0:s1] = (y1 * 1.15 + y2 * 0.95).astype(np.float32)
        return out

    # Pure-NumPy 50% overlap-add Hann-windowed parallel biquad sweep
    frame_size = 2048 if n >= 4096 else 512
    hop = frame_size // 2
    n_fft = frame_size * 2
    window = (
        0.5 * (1.0 - np.cos(2.0 * np.pi * np.arange(frame_size) / float(frame_size)))
    ).astype(np.float64)
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / float(sample_rate))
    z_inv = np.exp(-1j * 2.0 * np.pi * freqs / float(sample_rate))
    z_inv2 = z_inv * z_inv

    pad_left = hop
    pad_right = frame_size
    padded = np.pad(arr.astype(np.float64), (pad_left, pad_right))
    out_acc = np.zeros(padded.shape[0] + frame_size, dtype=np.float64)
    num_frames = (padded.shape[0] - frame_size) // hop + 1
    for f_idx in range(num_frames):
        pos = f_idx * hop
        center = int(np.clip(pos + hop - pad_left, 0, n - 1))
        b1, a1 = _biquad_bandpass_coeffs(float(f1_curve[center]), q1, sample_rate)
        b2, a2 = _biquad_bandpass_coeffs(float(f2_curve[center]), q2, sample_rate)
        h1 = (b1[0] + b1[1] * z_inv + b1[2] * z_inv2) / (
            a1[0] + a1[1] * z_inv + a1[2] * z_inv2
        )
        h2 = (b2[0] + b2[1] * z_inv + b2[2] * z_inv2) / (
            a2[0] + a2[1] * z_inv + a2[2] * z_inv2
        )
        chunk = padded[pos : pos + frame_size] * window
        out_acc[pos : pos + n_fft] += np.fft.irfft(
            np.fft.rfft(chunk, n=n_fft) * (1.15 * h1 + 0.95 * h2), n=n_fft
        )
    return out_acc[pad_left : pad_left + n].astype(np.float32)


def synth_didgeridoo_drone(  # pylint: disable=too-many-arguments,too-many-locals,too-many-statements
    freq: float = 73.42,
    duration: float = 2.0,
    *,
    f1_range: tuple[float, float] = (280.0, 620.0),
    f2_range: tuple[float, float] = (860.0, 1850.0),
    formant_rate_hz: float = 0.45,
    breath_rate_hz: float = 1.933,
    breath_depth: float = 0.34,
    formant_q: float = 4.2,
    bore_drive: float = 1.75,
    sub_weight: float = 0.52,
    attack_s: float = 0.045,
    release_s: float = 0.085,
    velocity: float = 1.0,
    seed: int = 9101,
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    """Lip-buzzed didgeridoo drone (45-110 Hz) with vocal-tract F1/F2 sweeps & circular breathing.

    Synthesizes an asymmetric lip-reed buzz around ``freq`` (clamped to ``[45, 110] Hz`` bore
    fundamentals), shapes upper harmonics through continuously moving vocal-tract ``F1/F2``
    formant cavities, modulates amplitude and cheek-squeeze overtones with periodic
    circular-breathing diaphragm pulses, and applies subtle wooden-bore saturation while
    preserving a clean fundamental anchor.
    """
    dur = max(0.05, float(duration))
    n = max(32, int(round(dur * float(sample_rate))))
    t = np.arange(n, dtype=np.float64) / float(sample_rate)
    f0 = float(np.clip(freq, 45.0, 110.0))
    vel = float(np.clip(velocity, 0.08, 1.35))
    rng = np.random.default_rng(int(seed))

    # Subtle organic lip pitch micro-drift & diaphragm push pitch nuance
    b_rate = max(0.05, float(breath_rate_hz))
    b_phase = 2.0 * np.pi * b_rate * t + float(rng.uniform(0.0, 0.4))
    diaphragm_pulse = 0.5 * (1.0 + np.sin(b_phase - 0.5 * np.pi))
    cheek_push = np.power(np.clip(np.sin(b_phase), 0.0, 1.0), 3.0)

    pitch_drift = (
        1.0
        + 0.0032 * np.sin(2.0 * np.pi * 0.27 * t + 0.5)
        + 0.0045 * cheek_push
    )
    f_inst = f0 * pitch_drift
    phase = 2.0 * np.pi * np.cumsum(f_inst) / float(sample_rate)
    frac = (phase / (2.0 * np.pi)) % 1.0

    # Lip-buzz excitation: asymmetric saw-pulse buzz rich in odd/even bore harmonics
    saw = 2.0 * frac - 1.0
    lip_pulse = np.tanh(3.2 * np.sin(phase) + 1.45 * np.sin(2.0 * phase + 0.45))
    buzz = (
        0.48 * lip_pulse
        + 0.34 * saw
        + 0.18 * np.sin(3.0 * phase + 0.2) * (0.7 + 0.5 * cheek_push)
    )

    # Subtle airy bore turbulence noise (cheek/lip breath texture)
    air_noise = rng.standard_normal(n).astype(np.float32)
    air_bp = bandpass_filter(air_noise, 450.0, 2600.0, order=2, sample_rate=sample_rate).astype(
        np.float64
    )
    excitation = (buzz + 0.09 * (0.55 + 0.75 * cheek_push) * air_bp).astype(np.float32)

    # Vocal-tract F1/F2 cavity sweeps combining slow vowel drift and circular-breath articulation
    f_rate = max(0.05, float(formant_rate_hz))
    u_slow = 0.5 * (1.0 - np.cos(2.0 * np.pi * f_rate * t + float(rng.uniform(0.0, 1.2))))
    u_f1 = np.clip(0.68 * u_slow + 0.32 * diaphragm_pulse, 0.0, 1.0)
    u_f2 = np.clip(0.55 * u_slow + 0.45 * cheek_push, 0.0, 1.0)

    f1_lo = max(160.0, float(min(f1_range)))
    f1_hi = max(f1_lo + 20.0, float(max(f1_range)))
    f2_lo = max(480.0, float(min(f2_range)))
    f2_hi = max(f2_lo + 40.0, float(max(f2_range)))

    f1_curve = f1_lo * np.power(f1_hi / f1_lo, u_f1)
    f2_curve = f2_lo * np.power(f2_hi / f2_lo, u_f2)

    q_base = max(1.2, float(formant_q))
    upper_src = highpass_filter(excitation, cutoff_hz=125.0, order=2, sample_rate=sample_rate)
    formant_body = _sweep_parallel_formants(
        upper_src, f1_curve, f2_curve, q_base * 0.92, q_base * 1.18, sample_rate
    )

    # Wooden-bore asymmetric saturation on the formant-shaped harmonic bore
    drive = float(np.clip(bore_drive, 1.0, 4.5))
    wood_sat = (
        np.tanh(formant_body * np.float32(drive) + np.float32(0.09))
        - np.tanh(np.float32(0.09))
    ).astype(np.float32)
    wood_sat = lowpass_filter(wood_sat, cutoff_hz=3200.0, order=2, sample_rate=sample_rate)

    # Clean <120 Hz fundamental bore anchor
    sub_core = lowpass_filter(
        (np.sin(phase) + 0.18 * np.sin(2.0 * phase)).astype(np.float32),
        cutoff_hz=125.0,
        order=3,
        sample_rate=sample_rate,
    )

    # Circular-breathing diaphragm volume & overtone timbre pulse
    b_depth = float(np.clip(breath_depth, 0.0, 0.80))
    amp_breath = (1.0 - b_depth + b_depth * diaphragm_pulse).astype(np.float32)
    timbre_breath = (0.72 + 0.42 * diaphragm_pulse + 0.28 * cheek_push).astype(np.float32)

    sub_w = float(np.clip(sub_weight, 0.15, 0.85))
    combined = (
        sub_core * np.float32(sub_w) * amp_breath
        + wood_sat * np.float32((1.0 - sub_w) * 1.35) * timbre_breath
    ).astype(np.float32)

    # Smooth click-free onset & release envelope
    att_n = min(n // 3, max(4, int(round(max(0.004, float(attack_s)) * float(sample_rate)))))
    rel_n = min(n // 3, max(4, int(round(max(0.008, float(release_s)) * float(sample_rate)))))
    env = np.ones(n, dtype=np.float32)
    if att_n >= 2:
        env[:att_n] = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, att_n, dtype=np.float32)))
    if rel_n >= 2:
        env[-rel_n:] *= 0.5 * (1.0 + np.cos(np.linspace(0.0, np.pi, rel_n, dtype=np.float32)))

    out = soft_clip(combined * env * np.float32(vel), drive=1.18)
    peak = float(np.max(np.abs(out)))
    if peak > 0.94:
        out = (out * np.float32(0.94 / peak)).astype(np.float32)
    return out.astype(np.float32)


def synth_kalimba_tine(  # pylint: disable=too-many-arguments,too-many-locals,too-many-statements
    freq: float,
    duration: float = 0.72,
    *,
    velocity: float = 0.85,
    brightness: float = 0.55,
    body_resonance: float = 0.42,
    thumb_buzz: float = 0.24,
    seed: int = 9201,
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    """Plucked spring-steel kalimba tine (1.0f, 2.78f, 5.35f) + wooden soundboard & thumb buzz.

    Models a clamped-free steel tine's characteristic cantilever overtones (``1.0f``, ``2.78f``,
    ``5.35f``), sympathetic hollow hardwood box resonance, and a delicate thumbnail-pluck buzz
    transient.
    """
    dur = max(0.04, float(duration))
    n = max(32, int(round(dur * float(sample_rate))))
    t = np.arange(n, dtype=np.float64) / float(sample_rate)
    f0 = max(110.0, float(freq))
    vel = float(np.clip(velocity, 0.08, 1.35))
    br = float(np.clip(brightness, 0.1, 1.0))
    body_w = float(np.clip(body_resonance, 0.0, 1.0))
    buzz_w = float(np.clip(thumb_buzz, 0.0, 1.0))
    rng = np.random.default_rng(int(seed))

    # Subtle thumb-release pitch settle (+6.5 cents -> 0 over 10 ms) & micro-detune
    micro_cents = float(rng.uniform(-2.2, 2.2))
    f_base = f0 * (2.0 ** (micro_cents / 1200.0))
    f_curve = f_base * np.power(2.0, (6.5 * np.exp(-t / 0.010)) / 1200.0)
    phase1 = 2.0 * np.pi * np.cumsum(f_curve) / float(sample_rate)

    # Clamped-free spring-steel cantilever modes: 1.0f, 2.78f, 5.35f
    tau_1 = min(dur * 0.55, max(0.14, 0.46 * (440.0 / max(220.0, f0)) ** 0.35))
    tau_2 = max(0.024, tau_1 * 0.24)
    tau_3 = max(0.010, tau_1 * 0.085)

    p1 = np.sin(phase1) * np.exp(-t / tau_1)
    p2 = (
        np.sin(2.78 * phase1 + float(rng.uniform(0.0, 0.4)))
        * np.exp(-t / tau_2)
        * (0.20 + 0.24 * br)
    )
    p3 = (
        np.sin(5.35 * phase1 + float(rng.uniform(0.0, 0.8)))
        * np.exp(-t / tau_3)
        * (0.08 + 0.16 * br)
    )
    # Gentle warm 2nd harmonic from tine coupling to bridge bar
    p_symp = np.sin(2.0 * phase1 + 0.15) * np.exp(-t / (tau_1 * 0.42)) * 0.12

    tine = (p1 + p2 + p3 + p_symp).astype(np.float32)

    # Subtle thumb-pluck fingernail click & micro tine-buzz sizzle
    if buzz_w > 1e-4:
        noise = rng.standard_normal(n).astype(np.float32)
        nail_click = bandpass_filter(
            noise, 1800.0, 7200.0, order=2, sample_rate=sample_rate
        ) * np.exp(-t / 0.0045).astype(np.float32)
        # Tiny nonlinear metallic sizzle from steel tine brushing thumbtip/bridge
        sizzle = np.tanh(
            (np.sin(phase1 * 4.15) + 0.6 * noise) * np.float32(2.4)
        ).astype(np.float32)
        sizzle = bandpass_filter(sizzle, 2400.0, 8600.0, order=2, sample_rate=sample_rate)
        sizzle *= np.exp(-t / 0.016).astype(np.float32)
        buzz_sig = (nail_click * np.float32(0.32) + sizzle * np.float32(0.18)) * np.float32(
            buzz_w * (0.65 + 0.55 * vel)
        )
    else:
        buzz_sig = np.zeros(n, dtype=np.float32)

    raw = (tine + buzz_sig).astype(np.float32)

    # Warm hollow wooden soundboard resonance (Helmholtz air cavity + hardwood top plate)
    if body_w > 1e-4:
        cav_lo = biquad_bandpass(raw, center_hz=215.0, q_factor=2.2, sample_rate=sample_rate)
        cav_mid = biquad_bandpass(raw, center_hz=480.0, q_factor=2.6, sample_rate=sample_rate)
        wood_body = (cav_lo * np.float32(0.58) + cav_mid * np.float32(0.42)) * np.float32(
            body_w * 0.85
        )
        shaped = raw + wood_body
    else:
        shaped = raw

    shaped = highpass_filter(shaped, cutoff_hz=110.0, order=2, sample_rate=sample_rate)
    shaped = lowpass_filter(
        shaped,
        cutoff_hz=float(np.clip(3800.0 + 7200.0 * br, 2400.0, float(sample_rate) * 0.44)),
        order=2,
        sample_rate=sample_rate,
    )

    # Crisp 1.8 ms pluck attack & clean tail fade
    att_n = min(n // 4, max(2, int(round(0.0018 * float(sample_rate)))))
    rel_n = min(n // 3, max(4, int(round(min(0.028, dur * 0.22) * float(sample_rate)))))
    env = np.ones(n, dtype=np.float32)
    if att_n >= 2:
        env[:att_n] = np.linspace(0.0, 1.0, att_n, dtype=np.float32)
    if rel_n >= 2:
        env[-rel_n:] *= 0.5 * (1.0 + np.cos(np.linspace(0.0, np.pi, rel_n, dtype=np.float32)))

    out = soft_clip(shaped * env * np.float32(0.86 * vel), drive=1.14)
    peak = float(np.max(np.abs(out)))
    if peak > 0.94:
        out = (out * np.float32(0.94 / peak)).astype(np.float32)
    return out.astype(np.float32)


def synth_wood_xylophone(  # pylint: disable=too-many-arguments,too-many-locals
    freq: float,
    duration: float = 0.22,
    *,
    velocity: float = 0.85,
    mallet_hardness: float = 0.65,
    decay_s: float = 0.058,
    seed: int = 9301,
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    """Crisp, short-decay rosewood xylophone bar strike (1.0f + 3.0f / 3.93f overtones).

    Designed for understated IDM polyrhythmic wooden accents and mineral clicks with a tight
    rosewood mallet impact transient and clean acoustic decay.
    """
    dur = max(0.03, float(duration))
    n = max(24, int(round(dur * float(sample_rate))))
    t = np.arange(n, dtype=np.float64) / float(sample_rate)
    f0 = max(180.0, float(freq))
    vel = float(np.clip(velocity, 0.08, 1.35))
    hard = float(np.clip(mallet_hardness, 0.1, 1.0))
    rng = np.random.default_rng(int(seed))

    micro_cents = float(rng.uniform(-3.0, 3.0))
    f_bar = f0 * (2.0 ** (micro_cents / 1200.0))

    # Crisp rosewood bar modes: 1.0f fundamental, 3.0f arch-tuned twelfth, 3.93f upper edge mode
    tau_1 = float(np.clip(decay_s, 0.018, dur * 0.65))
    tau_2 = max(0.008, tau_1 * 0.34)
    tau_3 = max(0.005, tau_1 * 0.18)

    # Slight initial mallet impact pitch drop (+9 cents over 4 ms)
    f_inst = f_bar * np.power(2.0, (9.0 * np.exp(-t / 0.004)) / 1200.0)
    ph = 2.0 * np.pi * np.cumsum(f_inst) / float(sample_rate)

    m1 = np.sin(ph) * np.exp(-t / tau_1)
    m2 = np.sin(3.0 * ph + 0.25) * np.exp(-t / tau_2) * (0.28 + 0.30 * hard)
    m3 = np.sin(3.93 * ph + 0.65) * np.exp(-t / tau_3) * (0.14 + 0.22 * hard)
    bar_body = (m1 + m2 + m3).astype(np.float32)

    # Hard rosewood mallet knock transient (2-4 ms)
    noise = rng.standard_normal(n).astype(np.float32)
    knock_bp = bandpass_filter(noise, 1900.0, 7600.0, order=2, sample_rate=sample_rate)
    knock = knock_bp * np.exp(-t / (0.0022 + 0.0018 * (1.0 - hard))).astype(np.float32)
    knock_tone = np.sin(2.0 * np.pi * min(6200.0, f_bar * 5.8) * t).astype(np.float32) * np.exp(
        -t / 0.0025
    ).astype(np.float32)

    raw = (
        bar_body
        + knock * np.float32(0.32 * hard)
        + knock_tone * np.float32(0.16 * hard)
    ).astype(np.float32)

    # Focused wooden resonance body & clean bottom rolloff
    wood_res = biquad_bandpass(
        raw, center_hz=min(4200.0, max(550.0, f_bar * 1.05)), q_factor=2.0, sample_rate=sample_rate
    )
    shaped = raw * np.float32(0.76) + wood_res * np.float32(0.34)
    shaped = highpass_filter(shaped, cutoff_hz=150.0, order=2, sample_rate=sample_rate)

    att_n = min(n // 5, max(2, int(round(0.0009 * float(sample_rate)))))
    rel_n = min(n // 3, max(4, int(round(min(0.014, dur * 0.22) * float(sample_rate)))))
    env = np.ones(n, dtype=np.float32)
    if att_n >= 2:
        env[:att_n] = np.linspace(0.0, 1.0, att_n, dtype=np.float32)
    if rel_n >= 2:
        env[-rel_n:] *= 0.5 * (1.0 + np.cos(np.linspace(0.0, np.pi, rel_n, dtype=np.float32)))

    out = soft_clip(shaped * env * np.float32(0.88 * vel), drive=1.18)
    peak = float(np.max(np.abs(out)))
    if peak > 0.94:
        out = (out * np.float32(0.94 / peak)).astype(np.float32)
    return out.astype(np.float32)


class GranularMicroDelay:  # pylint: disable=too-many-instance-attributes
    """Overlapping Hann-windowed micro-grain delay (25-90 ms) with pitch scatter & stereo drift.

    Scatters micro-grains from an input mono/stereo audio buffer across configurable delay taps,
    resampling each grain by a pitch ratio from ``pitch_ratios`` (default ``0.5x``, ``1.0x``,
    ``1.5x``, ``2.0x``) with smooth Hann windowing and drifting stereo placement for ambient-
    industrial spatial grain clouds.
    """

    def __init__(  # pylint: disable=too-many-arguments,too-many-locals
        self,
        *,
        grain_min_ms: float = 25.0,
        grain_max_ms: float = 90.0,
        density: float = 18.0,
        delay_min_ms: float = 35.0,
        delay_max_ms: float = 320.0,
        pitch_ratios: Sequence[float] = (0.5, 1.0, 1.5, 2.0),
        pitch_weights: Optional[Sequence[float]] = None,
        stereo_drift: float = 0.72,
        drift_rate_hz: float = 0.22,
        feedback: float = 0.26,
        mix: float = 0.45,
        highpass_hz: float = 190.0,
        lowpass_hz: float = 9200.0,
        seed: int = 9401,
        sample_rate: int = SAMPLE_RATE,
    ) -> None:
        self.grain_min_ms = float(np.clip(grain_min_ms, 15.0, 180.0))
        self.grain_max_ms = float(np.clip(max(self.grain_min_ms, grain_max_ms), 15.0, 220.0))
        self.density = float(np.clip(density, 2.0, 60.0))
        self.delay_min_ms = float(np.clip(delay_min_ms, 5.0, 1200.0))
        self.delay_max_ms = float(np.clip(max(self.delay_min_ms, delay_max_ms), 5.0, 1800.0))
        ratios = tuple(float(np.clip(r, 0.25, 4.0)) for r in pitch_ratios)
        if not ratios:
            raise ValueError("GranularMicroDelay requires at least one pitch_ratio")
        self.pitch_ratios: tuple[float, ...] = ratios
        if pitch_weights is not None:
            w_arr = np.asarray(pitch_weights, dtype=np.float64)
            if w_arr.shape != (len(ratios),) or float(np.sum(w_arr)) <= 0.0:
                raise ValueError("pitch_weights must match pitch_ratios length with positive sum")
            self.pitch_probs: np.ndarray = w_arr / float(np.sum(w_arr))
        else:
            self.pitch_probs = np.full(len(ratios), 1.0 / float(len(ratios)), dtype=np.float64)
        self.stereo_drift = float(np.clip(stereo_drift, 0.0, 1.0))
        self.drift_rate_hz = max(0.02, float(drift_rate_hz))
        self.feedback = float(np.clip(feedback, 0.0, 0.72))
        self.mix = float(np.clip(mix, 0.0, 1.0))
        self.highpass_hz = float(np.clip(highpass_hz, 20.0, 4000.0))
        self.lowpass_hz = float(np.clip(lowpass_hz, 800.0, float(sample_rate) * 0.45))
        self.seed = int(seed)
        self.sample_rate = int(sample_rate)

    def _scatter_pass(  # pylint: disable=too-many-locals
        self,
        src: np.ndarray,
        rng: np.random.Generator,
        gain_scale: float,
    ) -> np.ndarray:
        """Scatter overlapping Hann-windowed pitch-shifted grains from stereo src."""
        n = src.shape[0]
        wet = make_stereo_buffer(n)
        if n < 64:
            return wet

        hop_mean = max(64.0, float(self.sample_rate) / self.density)
        min_g = max(32, int(round(self.grain_min_ms * 0.001 * float(self.sample_rate))))
        max_g = max(min_g + 1, int(round(self.grain_max_ms * 0.001 * float(self.sample_rate))))
        min_d = max(1, int(round(self.delay_min_ms * 0.001 * float(self.sample_rate))))
        max_d = max(min_d + 1, int(round(self.delay_max_ms * 0.001 * float(self.sample_rate))))

        pos = 0.0
        while pos < float(n - min_g):
            src_idx = int(pos)
            g_len = int(rng.integers(min_g, max_g + 1))
            ratio_i = int(rng.choice(len(self.pitch_ratios), p=self.pitch_probs))
            ratio = self.pitch_ratios[ratio_i]
            read_len = max(16, int(round(g_len * ratio)))

            if src_idx + read_len >= n:
                read_len = n - src_idx
                if read_len < 16:
                    break
                g_len = max(16, int(round(read_len / ratio)))

            seg = src[src_idx : src_idx + read_len]
            # Skip strictly silent regions so clouds bloom only from musical material
            if float(np.max(np.abs(seg))) > 1e-4:
                mono_seg = 0.5 * (seg[:, 0] + seg[:, 1])
                if read_len != g_len:
                    xp = np.arange(read_len, dtype=np.float64)
                    xq = np.linspace(0.0, float(read_len - 1), g_len, dtype=np.float64)
                    grain = np.interp(xq, xp, mono_seg.astype(np.float64)).astype(np.float32)
                else:
                    grain = mono_seg.astype(np.float32)

                win = (
                    0.5 * (1.0 - np.cos(2.0 * np.pi * np.arange(g_len) / max(1, g_len - 1)))
                ).astype(np.float32)
                grain = grain * win

                # Smooth slow stereo drift + randomized micro-grain stereo scatter
                t_sec = src_idx / float(self.sample_rate)
                drift = math.sin(2.0 * math.pi * self.drift_rate_hz * t_sec)
                pan = float(
                    np.clip(
                        self.stereo_drift * (0.48 * drift + 0.52 * float(rng.uniform(-1.0, 1.0))),
                        -0.96,
                        0.96,
                    )
                )
                d_off = int(rng.integers(min_d, max_d + 1))
                # Compensate overlap density & slightly tame 2.0x upper octave shimmer
                oct_trim = 0.78 if ratio >= 1.8 else (0.92 if ratio <= 0.6 else 1.0)
                g_gain = gain_scale * oct_trim * float(rng.uniform(0.72, 1.08))
                mix_into(wet, grain, src_idx + d_off, gain=g_gain, pan=pan)

            pos += hop_mean * float(rng.uniform(0.62, 1.38))

        return wet

    def process(  # pylint: disable=too-many-locals
        self,
        audio: np.ndarray,
        *,
        mix: Optional[float] = None,
        wet_only: bool = False,
        seed_offset: int = 0,
    ) -> np.ndarray:
        """Apply granular micro-delay to mono or stereo audio, returning stereo float32."""
        stereo = to_stereo(audio) if audio.ndim == 1 else np.asarray(audio, dtype=np.float32)
        n = stereo.shape[0]
        if n == 0:
            return make_stereo_buffer(0)

        rng = np.random.default_rng(self.seed + int(seed_offset))
        # Normalize density overlap gain so higher densities do not clip
        avg_g_s = 0.5 * (self.grain_min_ms + self.grain_max_ms) * 0.001
        overlap = max(1.0, self.density * avg_g_s)
        base_gain = 1.15 / math.sqrt(overlap)

        wet = self._scatter_pass(stereo, rng, gain_scale=base_gain)
        if self.feedback > 0.02:
            fb_in = lowpass_filter(
                wet, cutoff_hz=min(self.lowpass_hz, 6200.0), order=2, sample_rate=self.sample_rate
            )
            wet2 = self._scatter_pass(fb_in, rng, gain_scale=base_gain * self.feedback)
            wet = (wet + wet2).astype(np.float32)

        if self.highpass_hz > 25.0:
            wet = highpass_filter(
                wet, cutoff_hz=self.highpass_hz, order=2, sample_rate=self.sample_rate
            )
        wet = lowpass_filter(
            wet, cutoff_hz=self.lowpass_hz, order=2, sample_rate=self.sample_rate
        )
        wet = soft_clip(wet, drive=1.12)

        if wet_only:
            return wet.astype(np.float32)

        w_mix = self.mix if mix is None else float(np.clip(mix, 0.0, 1.0))
        out = stereo * np.float32(1.0 - w_mix * 0.35) + wet * np.float32(w_mix)
        return out.astype(np.float32)

    def __call__(
        self,
        audio: np.ndarray,
        *,
        mix: Optional[float] = None,
        wet_only: bool = False,
        seed_offset: int = 0,
    ) -> np.ndarray:
        """Callable alias for ``process``."""
        return self.process(audio, mix=mix, wet_only=wet_only, seed_offset=seed_offset)


# ---------------------------------------------------------------------------
# Modern-Hybrid Acoustic & Cinematic Voices (Upright Piano, Supersaw, Cello, Choir)
# ---------------------------------------------------------------------------


def synth_upright_piano(  # pylint: disable=too-many-arguments,too-many-locals
    freq: float,
    duration: float = 1.2,
    *,
    velocity: float = 0.85,
    felt_softness: float = 0.62,
    inharmonicity: float = 0.00035,
    warmth: float = 0.72,
    body_resonance: float = 0.36,
    detune_cents: float = 2.2,
    seed: int = 9601,
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    """Intimate upright / felt piano with velocity-scaled harmonics, felt hammer & inharmonicity.

    Models stiff-string piano inharmonicity (``f_k = k * f0 * sqrt(1 + B * k^2)``), subtle
    unison string beating, a soft felt-hammer impact noise transient, and hollow spruce
    soundboard cavity resonances suited to modern electronic chords and solo felt passages.
    """
    dur = max(0.05, float(duration))
    n = max(32, int(round(dur * float(sample_rate))))
    t = np.arange(n, dtype=np.float64) / float(sample_rate)
    f0 = max(27.5, float(freq))
    vel = float(np.clip(velocity, 0.08, 1.35))
    felt = float(np.clip(felt_softness, 0.0, 1.0))
    w_warm = float(np.clip(warmth, 0.0, 1.0))
    body_w = float(np.clip(body_resonance, 0.0, 1.0))
    rng = np.random.default_rng(int(seed))

    # Stiff-string inharmonicity coefficient B scales gently with register
    b_coeff = max(0.0, float(inharmonicity)) * ((f0 / 261.63) ** 0.75)
    nyq_limit = 0.45 * float(sample_rate)

    # Register-dependent natural string decay time constant (slower in bass, faster in treble)
    base_tau = float(np.clip(2.4 * ((261.63 / max(55.0, f0)) ** 0.48), 0.38, 4.6))
    # Brightness index couples velocity and felt damping
    bright = float(np.clip(0.32 + 0.68 * vel - 0.38 * felt, 0.14, 1.0))
    rolloff_exp = 1.15 + 1.25 * (1.0 - bright) + 0.45 * felt

    det_ratio = 2.0 ** (float(detune_cents) / 1200.0)
    harmonics = np.zeros(n, dtype=np.float64)
    n_partials = 11
    for k in range(1, n_partials + 1):
        fk = f0 * float(k) * math.sqrt(1.0 + b_coeff * float(k * k))
        if fk >= nyq_limit:
            break
        amp = (1.0 / (float(k) ** rolloff_exp)) * (1.0 if k <= 3 else (0.55 + 0.55 * bright))
        tau_k = max(0.045, base_tau / (float(k) ** (0.82 + 0.28 * felt)))
        env_k = 0.78 * np.exp(-t / tau_k) + 0.22 * np.exp(-t / (tau_k * 2.15))
        ph0 = float(rng.uniform(0.0, 2.0 * math.pi))
        s1 = np.sin(2.0 * math.pi * fk * t + ph0)
        if k <= 5 and abs(detune_cents) > 0.05:
            ph1 = ph0 + float(rng.uniform(0.15, 0.85))
            s2 = np.sin(2.0 * math.pi * (fk * det_ratio) * t + ph1)
            partial = (0.62 * s1 + 0.38 * s2) * env_k
        else:
            partial = s1 * env_k
        harmonics += amp * partial

    body_sig = harmonics.astype(np.float32)

    # Soft felt-hammer impact noise + subtle wooden key-action thump
    noise = rng.standard_normal(n).astype(np.float32)
    felt_thump = bandpass_filter(noise, 180.0, 1550.0, order=2, sample_rate=sample_rate)
    felt_env = np.exp(-t / (0.008 + 0.011 * felt)).astype(np.float32)
    wood_click = bandpass_filter(noise, 1800.0, 4400.0, order=2, sample_rate=sample_rate)
    click_env = np.exp(-t / 0.0038).astype(np.float32)
    hammer_sig = (
        felt_thump * felt_env * np.float32(0.18 + 0.16 * felt)
        + wood_click * click_env * np.float32(0.09 * (1.0 - 0.65 * felt))
    ) * np.float32(0.55 + 0.65 * vel)

    raw = (body_sig + hammer_sig).astype(np.float32)

    # Upright spruce soundboard & cabinet cavity resonances
    if body_w > 1e-4:
        cab_lo = biquad_bandpass(raw, center_hz=138.0, q_factor=2.1, sample_rate=sample_rate)
        board_mid = biquad_bandpass(raw, center_hz=315.0, q_factor=2.4, sample_rate=sample_rate)
        bridge_hi = biquad_bandpass(raw, center_hz=790.0, q_factor=2.8, sample_rate=sample_rate)
        wood = (
            cab_lo * np.float32(0.42)
            + board_mid * np.float32(0.38)
            + bridge_hi * np.float32(0.20)
        ) * np.float32(body_w * 0.65)
        shaped = raw + wood
    else:
        shaped = raw

    lp_hz = float(
        np.clip(
            1900.0 + 4600.0 * bright * (1.0 - 0.35 * w_warm),
            1200.0,
            float(sample_rate) * 0.44,
        )
    )
    shaped = lowpass_filter(shaped, cutoff_hz=lp_hz, order=2, sample_rate=sample_rate)
    shaped = highpass_filter(shaped, cutoff_hz=38.0, order=2, sample_rate=sample_rate)

    # Smooth hammer attack (2.5-6 ms) and damper release
    att_s = 0.0028 + 0.0042 * felt
    att_n = min(n // 5, max(2, int(round(att_s * float(sample_rate)))))
    rel_n = min(n // 3, max(8, int(round(min(0.065, dur * 0.20) * float(sample_rate)))))
    env = np.ones(n, dtype=np.float32)
    if att_n >= 2:
        env[:att_n] = np.linspace(0.0, 1.0, att_n, dtype=np.float32)
    if rel_n >= 2:
        env[-rel_n:] *= 0.5 * (1.0 + np.cos(np.linspace(0.0, np.pi, rel_n, dtype=np.float32)))

    out = soft_clip(shaped * env * np.float32(0.72 * vel), drive=1.14)
    peak = float(np.max(np.abs(out)))
    if peak > 0.94:
        out = (out * np.float32(0.94 / peak)).astype(np.float32)
    return out.astype(np.float32)


def synth_supersaw_pad(  # pylint: disable=too-many-arguments,too-many-locals
    freqs: float | Sequence[float],
    duration: float = 2.0,
    detune_cents: float = 18.0,
    *,
    stereo_spread: float = 0.82,
    start_cutoff_hz: float = 650.0,
    peak_cutoff_hz: float = 5200.0,
    end_cutoff_hz: float = 1800.0,
    filter_attack_s: float = 0.45,
    attack_s: float = 0.22,
    release_s: float = 0.35,
    sub_mix: float = 0.16,
    velocity: float = 0.90,
    seed: int = 9701,
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    """7-voice detuned PolyBLEP supersaw pad with wide stereo spread & slow filter envelope.

    Accepts a single frequency or a chord sequence and returns a lush stereo float32 buffer.
    """
    dur = max(0.08, float(duration))
    n = max(48, int(round(dur * float(sample_rate))))
    freq_list = [float(freqs)] if isinstance(freqs, (int, float)) else [float(f) for f in freqs]
    freq_list = [max(32.0, f) for f in freq_list if float(f) > 0.0]
    if not freq_list:
        return make_stereo_buffer(n)

    vel = float(np.clip(velocity, 0.08, 1.35))
    spread = float(np.clip(stereo_spread, 0.0, 1.0))
    det = float(np.clip(detune_cents, 0.0, 65.0))
    rng = np.random.default_rng(int(seed))

    # Classic 7-voice supersaw detune ratios, pan positions & voice weights
    detune_offsets = (-1.0, -0.62, -0.28, 0.0, 0.28, 0.62, 1.0)
    pan_positions = (-1.0, 0.72, -0.44, 0.0, 0.44, -0.72, 1.0)
    voice_weights = (0.64, 0.76, 0.86, 1.00, 0.86, 0.76, 0.64)

    t_idx = np.arange(n, dtype=np.float64)
    buf_l = np.zeros(n, dtype=np.float64)
    buf_r = np.zeros(n, dtype=np.float64)

    norm_chord = 1.0 / math.sqrt(float(len(freq_list)))
    for f0 in freq_list:
        for d_off, p_pos, v_w in zip(detune_offsets, pan_positions, voice_weights):
            f_v = f0 * (2.0 ** ((d_off * det) / 1200.0))
            dt = f_v / float(sample_rate)
            dt_arr = np.full(n, dt, dtype=np.float64)
            ph0 = float(rng.uniform(0.0, 1.0))
            frac = np.mod(ph0 + t_idx * dt, 1.0)
            saw = (2.0 * frac - 1.0) - _polyblep_residual(frac, dt_arr)

            pan = float(np.clip(p_pos * spread, -0.96, 0.96))
            ang = (pan + 1.0) * (math.pi / 4.0)
            w_scale = v_w * norm_chord * 0.24
            buf_l += saw * (w_scale * math.cos(ang))
            buf_r += saw * (w_scale * math.sin(ang))

    # Optional centered warm sub reinforcement on lowest chord tone (strictly mono)
    if sub_mix > 1e-4:
        f_sub = max(36.0, min(freq_list) * 0.5)
        sub_sig = np.sin(2.0 * math.pi * f_sub * (t_idx / float(sample_rate))) * (
            float(np.clip(sub_mix, 0.0, 0.55)) * 0.42
        )
        buf_l += sub_sig
        buf_r += sub_sig

    stereo = np.stack((buf_l, buf_r), axis=1).astype(np.float32)

    # Slow 2-stage filter envelope (start_cutoff -> peak_cutoff -> end_cutoff)
    att_f_n = int(np.clip(round(float(filter_attack_s) * float(sample_rate)), 16, max(16, n - 16)))
    f_start = float(np.clip(start_cutoff_hz, 120.0, float(sample_rate) * 0.44))
    f_peak = float(np.clip(peak_cutoff_hz, 160.0, float(sample_rate) * 0.44))
    f_end = float(np.clip(end_cutoff_hz, 120.0, float(sample_rate) * 0.44))

    # Smooth 3-tap cutoff crossfade driven by exact filter envelope (click-free w/ or w/o SciPy)
    lp_start = lowpass_filter(stereo, cutoff_hz=f_start, order=3, sample_rate=sample_rate)
    lp_peak = lowpass_filter(stereo, cutoff_hz=f_peak, order=3, sample_rate=sample_rate)
    lp_end = lowpass_filter(stereo, cutoff_hz=f_end, order=3, sample_rate=sample_rate)

    w_peak = np.zeros(n, dtype=np.float32)
    w_end = np.zeros(n, dtype=np.float32)
    u_att = np.linspace(0.0, 1.0, att_f_n, dtype=np.float32)
    w_peak[:att_f_n] = 0.5 * (1.0 - np.cos(np.pi * u_att))
    rem = n - att_f_n
    if rem > 0:
        u_dec = np.linspace(0.0, 1.0, rem, dtype=np.float32)
        dec_curve = 0.5 * (1.0 - np.cos(np.pi * u_dec))
        w_peak[att_f_n:] = 1.0 - dec_curve
        w_end[att_f_n:] = dec_curve
    w_start = np.clip(1.0 - w_peak - w_end, 0.0, 1.0)

    filtered = (
        lp_start * w_start[:, np.newaxis]
        + lp_peak * w_peak[:, np.newaxis]
        + lp_end * w_end[:, np.newaxis]
    ).astype(np.float32)

    # Keep sub-120 Hz strictly mono while preserving lush upper stereo width
    filtered = stereo_width_sculpt(
        filtered, sub_mono_hz=120.0, mid_width=1.08, high_width=1.22, sample_rate=sample_rate
    )

    env = adsr_envelope(
        n,
        attack_s=min(float(attack_s), dur * 0.45),
        decay_s=min(0.35, dur * 0.25),
        sustain=0.84,
        release_s=min(float(release_s), dur * 0.40),
        sample_rate=sample_rate,
    )
    out = soft_clip(filtered * env[:, np.newaxis] * np.float32(0.88 * vel), drive=1.18)
    peak = float(np.max(np.abs(out)))
    if peak > 0.94:
        out = (out * np.float32(0.94 / peak)).astype(np.float32)
    return out.astype(np.float32)


def synth_cello_legato(  # pylint: disable=too-many-arguments,too-many-locals
    freq: float,
    duration: float = 1.6,
    bow_pressure: float = 0.5,
    *,
    slide_from_freq: Optional[float] = None,
    glide_ms: float = 75.0,
    vibrato_hz: float = 5.1,
    vibrato_depth: float = 0.0085,
    vibrato_delay_s: float = 0.22,
    attack_s: float = 0.16,
    release_s: float = 0.18,
    warmth: float = 0.72,
    velocity: float = 0.90,
    seed: int = 9801,
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    """Expressive legato solo cello with formant wood body, rosin bow noise & delayed vibrato.

    Blends a Helmholtz PolyBLEP sawtooth string with cello cavity resonances (``105 Hz`` air,
    ``195 Hz`` main wood, ``430 Hz`` upper body, ``1150 Hz`` bridge hill), filtered rosin bow
    friction noise, slow bow attack, optional portamento glide, and delayed vibrato.
    """
    dur = max(0.08, float(duration))
    n = max(48, int(round(dur * float(sample_rate))))
    t = np.arange(n, dtype=np.float64) / float(sample_rate)
    f_target = max(55.0, float(freq))
    bp = float(np.clip(bow_pressure, 0.10, 1.0))
    vel = float(np.clip(velocity, 0.08, 1.35))
    w_warm = float(np.clip(warmth, 0.0, 1.0))
    rng = np.random.default_rng(int(seed))

    # Instantaneous pitch trajectory: optional legato glide + delayed string vibrato
    f_curve = np.full(n, f_target, dtype=np.float64)
    if slide_from_freq is not None and float(slide_from_freq) > 20.0:
        f_from = float(slide_from_freq)
        g_n = min(n, max(8, int(round(max(8.0, float(glide_ms)) * 0.001 * float(sample_rate)))))
        u_g = np.linspace(0.0, 1.0, g_n, dtype=np.float64)
        s_g = 0.5 * (1.0 - np.cos(np.pi * u_g))
        f_curve[:g_n] = f_from * ((f_target / f_from) ** s_g)

    if vibrato_depth > 1e-5 and vibrato_hz > 0.1:
        vib_delay = max(0.0, float(vibrato_delay_s))
        vib_ramp = np.clip((t - vib_delay) / max(0.14, dur * 0.25), 0.0, 1.0)
        vib_ramp = 0.5 * (1.0 - np.cos(np.pi * vib_ramp))
        vib_ph0 = float(rng.uniform(0.0, 2.0 * math.pi))
        vib_lfo = np.sin(2.0 * math.pi * float(vibrato_hz) * t + vib_ph0)
        f_curve *= 1.0 + float(vibrato_depth) * vib_ramp * vib_lfo

    dt = f_curve / float(sample_rate)
    frac = np.mod(np.cumsum(dt), 1.0)
    saw = (2.0 * frac - 1.0) - _polyblep_residual(frac, dt)
    # Soft warm fundamental/2nd-harmonic body underpinning the Helmholtz sawtooth
    ph_rad = 2.0 * math.pi * np.cumsum(dt)
    warm_core = 0.55 * np.sin(ph_rad) + 0.22 * np.sin(2.0 * ph_rad + 0.25)
    string_exc = (
        saw * (0.58 + 0.42 * bp) + warm_core * (0.48 - 0.18 * bp)
    ).astype(np.float32)

    # Filtered rosin bow friction noise (stronger during bow catch, silky during sustain)
    noise = rng.standard_normal(n).astype(np.float32)
    rosin = bandpass_filter(noise, 1450.0, 5200.0, order=2, sample_rate=sample_rate)
    bow_catch = (1.0 + 1.4 * np.exp(-t / max(0.035, float(attack_s) * 0.55))).astype(np.float32)
    rosin_sig = rosin * bow_catch * np.float32((0.055 + 0.095 * bp) * (0.7 + 0.3 * vel))

    exc = (string_exc + rosin_sig).astype(np.float32)

    # Parallel cello wooden body formant cavities (A0 air, B1- wood, B1+ body, bridge hill)
    c_air = biquad_bandpass(exc, center_hz=108.0, q_factor=2.4, sample_rate=sample_rate)
    c_wood = biquad_bandpass(exc, center_hz=198.0, q_factor=2.6, sample_rate=sample_rate)
    c_body = biquad_bandpass(exc, center_hz=435.0, q_factor=2.9, sample_rate=sample_rate)
    c_bridge = biquad_bandpass(exc, center_hz=1180.0, q_factor=3.1, sample_rate=sample_rate)
    formant_body = (
        c_air * np.float32(0.40)
        + c_wood * np.float32(0.48)
        + c_body * np.float32(0.36)
        + c_bridge * np.float32(0.18 + 0.16 * bp)
    )

    body_mix = exc * np.float32(0.46) + formant_body * np.float32(0.72)
    lp_hz = float(
        np.clip(1450.0 + 2800.0 * bp * (1.0 - 0.32 * w_warm), 900.0, float(sample_rate) * 0.42)
    )
    shaped = lowpass_filter(body_mix, cutoff_hz=lp_hz, order=3, sample_rate=sample_rate)
    shaped = highpass_filter(shaped, cutoff_hz=55.0, order=2, sample_rate=sample_rate)

    # Slow expressive bow attack, subtle mid-phrase swell, smooth release
    att_s = min(float(attack_s), dur * 0.42)
    rel_s = min(float(release_s), dur * 0.38)
    env = adsr_envelope(
        n,
        attack_s=att_s,
        decay_s=min(0.24, dur * 0.22),
        sustain=0.86,
        release_s=rel_s,
        sample_rate=sample_rate,
    )
    bow_arch = (0.90 + 0.14 * np.sin(np.pi * np.linspace(0.0, 1.0, n, dtype=np.float32)))
    out = soft_clip(shaped * env * bow_arch * np.float32(0.84 * vel), drive=1.18 + 0.25 * bp)
    peak = float(np.max(np.abs(out)))
    if peak > 0.94:
        out = (out * np.float32(0.94 / peak)).astype(np.float32)
    return out.astype(np.float32)


def synth_vocal_pad_choir(  # pylint: disable=too-many-arguments,too-many-locals
    freqs: float | Sequence[float],
    duration: float = 2.4,
    vowel: str = "oo",
    *,
    end_vowel: Optional[str] = None,
    breathiness: float = 0.22,
    vibrato_hz: float = 4.9,
    vibrato_depth: float = 0.0055,
    detune_cents: float = 11.0,
    formant_q: float = 4.6,
    chorus_mix: float = 0.50,
    attack_s: float = 0.32,
    release_s: float = 0.38,
    velocity: float = 0.88,
    seed: int = 9901,
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    """Airy choir vocal pad: sustained glottal pulses through ``formant_filter_morph`` + chorus.

    Synthesizes a 3-singer-per-note detuned glottal pulse ensemble with gentle breath aspiration,
    shapes it through F1/F2/F3 vowel cavities via :func:`formant_filter_morph`, and widens it
    with :func:`effect_stereo_chorus` for cinematic "ooh"/"aah" vocal pads.
    """
    dur = max(0.10, float(duration))
    n = max(64, int(round(dur * float(sample_rate))))
    freq_list = [float(freqs)] if isinstance(freqs, (int, float)) else [float(f) for f in freqs]
    freq_list = [max(65.0, f) for f in freq_list if float(f) > 0.0]
    if not freq_list:
        return make_stereo_buffer(n)

    vel = float(np.clip(velocity, 0.08, 1.35))
    breath = float(np.clip(breathiness, 0.0, 0.85))
    det = float(np.clip(detune_cents, 0.0, 40.0))
    rng = np.random.default_rng(int(seed))

    t = np.arange(n, dtype=np.float64) / float(sample_rate)
    buf_l = np.zeros(n, dtype=np.float64)
    buf_r = np.zeros(n, dtype=np.float64)

    singer_offsets = (-1.0, 0.0, 1.0)
    singer_pans = (-0.62, 0.0, 0.62)
    norm_chord = 1.0 / math.sqrt(float(len(freq_list)))

    # Smooth vibrato onset envelope
    vib_ramp = np.clip((t - 0.18) / max(0.20, dur * 0.25), 0.0, 1.0)
    vib_ramp = 0.5 * (1.0 - np.cos(np.pi * vib_ramp))

    for f0 in freq_list:
        for s_off, s_pan in zip(singer_offsets, singer_pans):
            f_base = f0 * (2.0 ** ((s_off * det) / 1200.0))
            v_rate = float(vibrato_hz) * float(rng.uniform(0.92, 1.08))
            v_ph = float(rng.uniform(0.0, 2.0 * math.pi))
            f_inst = f_base * (
                1.0 + float(vibrato_depth) * vib_ramp * np.sin(2.0 * math.pi * v_rate * t + v_ph)
            )
            dt = f_inst / float(sample_rate)
            ph0 = float(rng.uniform(0.0, 1.0))
            frac = np.mod(ph0 + np.cumsum(dt), 1.0)

            # Soft Rosenberg-style glottal pulse (rich odd/even harmonic rolloff w/ zero DC)
            open_q = 0.44
            phase_open = np.clip(frac / open_q, 0.0, 1.0)
            glottal = np.where(
                frac < open_q,
                np.power(np.maximum(0.0, np.sin(math.pi * phase_open)), 1.65),
                0.0,
            )
            glottal -= np.mean(glottal)
            # Blend slight filtered sawtooth edge for consonant formant excitation
            saw = (2.0 * frac - 1.0) - _polyblep_residual(frac, dt)
            voice = glottal * 0.72 + saw * 0.28

            ang = (s_pan + 1.0) * (math.pi / 4.0)
            gain_v = norm_chord * 0.42
            buf_l += voice * (gain_v * math.cos(ang))
            buf_r += voice * (gain_v * math.sin(ang))

    # Airy choir breath aspiration noise (gentle stereo whisper)
    if breath > 1e-4:
        n_l = rng.standard_normal(n).astype(np.float32)
        n_r = rng.standard_normal(n).astype(np.float32)
        air = bandpass_filter(
            np.stack((n_l, n_r), axis=1), 950.0, 5800.0, order=2, sample_rate=sample_rate
        )
        buf_l += air[:, 0].astype(np.float64) * (breath * 0.16)
        buf_r += air[:, 1].astype(np.float64) * (breath * 0.16)

    raw = np.stack((buf_l, buf_r), axis=1).astype(np.float32)

    # Shape through F1/F2/F3 vocal tract cavities using formant_filter_morph
    v_start = str(vowel)
    v_end = str(end_vowel) if end_vowel is not None else v_start
    voiced = formant_filter_morph(
        raw,
        start_state=v_start,
        end_state=v_end,
        q_factor=float(formant_q),
        mix=0.88,
        curve="cosine",
        dry_highpass_hz=140.0,
        sample_rate=sample_rate,
    )

    # Stereo chorus shimmer & clean band limits (keep < 125 Hz out of vocal pads)
    if chorus_mix > 1e-4:
        voiced = effect_stereo_chorus(
            voiced,
            rate=0.42,
            depth_ms=3.8,
            mix=float(np.clip(chorus_mix, 0.0, 0.90)),
            sample_rate=sample_rate,
        )

    voiced = highpass_filter(voiced, cutoff_hz=125.0, order=2, sample_rate=sample_rate)
    voiced = lowpass_filter(voiced, cutoff_hz=7600.0, order=2, sample_rate=sample_rate)

    env = adsr_envelope(
        n,
        attack_s=min(float(attack_s), dur * 0.45),
        decay_s=min(0.32, dur * 0.22),
        sustain=0.86,
        release_s=min(float(release_s), dur * 0.42),
        sample_rate=sample_rate,
    )
    out = soft_clip(voiced * env[:, np.newaxis] * np.float32(0.95 * vel), drive=1.10)
    peak = float(np.max(np.abs(out)))
    if peak > 0.92:
        out = (out * np.float32(0.92 / peak)).astype(np.float32)
    return out.astype(np.float32)


# ---------------------------------------------------------------------------
# Voice Mutation Filter & Formant Grain Mutator
# ---------------------------------------------------------------------------


def _pitch_glide_slice(
    seg: np.ndarray,
    semitones: float,
) -> np.ndarray:
    """Apply a smooth cosine pitch-quantized micro-glide across a stereo slice."""
    n = seg.shape[0]
    if n < 16 or abs(semitones) < 1e-4:
        return seg.copy()

    end_ratio = float(2.0 ** (float(semitones) / 12.0))
    u = np.linspace(0.0, 1.0, n, dtype=np.float64)
    # Smooth cosine ramp from 1.0 -> end_ratio so onset connects seamlessly
    curve = 0.5 * (1.0 - np.cos(np.pi * u))
    inst_ratio = 1.0 + (end_ratio - 1.0) * curve
    read_pos = np.cumsum(inst_ratio) - inst_ratio[0]

    # Mirror-reflect read indices cleanly inside [0, n - 1] so upward glides never run dry
    max_idx = float(n - 1)
    period = max(1.0, 2.0 * max_idx)
    wrapped = np.mod(read_pos, period)
    idx = np.where(wrapped <= max_idx, wrapped, period - wrapped)

    base_x = np.arange(n, dtype=np.float64)
    out = np.empty_like(seg, dtype=np.float32)
    out[:, 0] = np.interp(idx, base_x, seg[:, 0].astype(np.float64)).astype(np.float32)
    out[:, 1] = np.interp(idx, base_x, seg[:, 1].astype(np.float64)).astype(np.float32)
    return out


class FormantGrainMutator:  # pylint: disable=too-many-instance-attributes
    """Deterministic voice mutation processor for pitch glides, formant hops & reverse swells.

    Divides melodic or vocaloid-like synth stems into rhythmic micro-cells and selectively
    applies click-free Hann-windowed mutations:
    1. Pitch-quantized micro-glides (e.g. ``-5, -2, +2, +5, +7, +12`` semitones).
    2. Formant / bandpass cavity cell hops via :func:`formant_filter_morph`.
    3. Reverse-swell micro-slices with exponential suction envelopes.

    Keeps low frequencies below ``stereo_split_hz`` (default ``135 Hz``) phase-clean and
    centered while spreading mutated upper partials in stereo. Pure NumPy (SciPy optional).
    """

    def __init__(  # pylint: disable=too-many-arguments
        self,
        *,
        samples_per_bar: int = 69628,
        cell_subdiv: int = 8,
        mutation_prob: float = 0.34,
        glide_semitones: Sequence[float] = (-5.0, -2.0, 2.0, 5.0, 7.0, 12.0),
        formant_states: Sequence[str] = ("oo", "eh", "ee", "glass", "metal", "ah"),
        reverse_prob: float = 0.24,
        glide_prob: float = 0.38,
        formant_q: float = 4.2,
        stereo_split_hz: float = 135.0,
        pan_spread: float = 0.52,
        mix: float = 0.56,
        seed: int = 9941,
        sample_rate: int = SAMPLE_RATE,
    ) -> None:
        self.samples_per_bar = max(2048, int(samples_per_bar))
        self.cell_subdiv = max(2, min(32, int(cell_subdiv)))
        self.mutation_prob = float(np.clip(mutation_prob, 0.0, 1.0))
        self.glide_semitones = tuple(float(s) for s in glide_semitones) or (5.0, 7.0, 12.0)
        self.formant_states = tuple(str(v) for v in formant_states) or ("oo", "eh", "ee")
        self.reverse_prob = float(np.clip(reverse_prob, 0.0, 1.0))
        self.glide_prob = float(np.clip(glide_prob, 0.0, 1.0))
        self.formant_q = max(1.2, float(formant_q))
        self.stereo_split_hz = max(80.0, float(stereo_split_hz))
        self.pan_spread = float(np.clip(pan_spread, 0.0, 0.92))
        self.mix = float(np.clip(mix, 0.0, 1.0))
        self.seed = int(seed)
        self.sample_rate = int(sample_rate)

    def process(  # pylint: disable=too-many-locals
        self,
        audio: np.ndarray,
        *,
        wet_only: bool = False,
    ) -> np.ndarray:
        """Process mono or stereo audio through deterministic voice mutations."""
        arr = np.asarray(audio, dtype=np.float32)
        if arr.size == 0:
            return make_stereo_buffer(0)

        dry = to_stereo(arr)
        n = dry.shape[0]
        cell_len = max(512, self.samples_per_bar // self.cell_subdiv)
        fade_n = max(16, min(cell_len // 6, int(round(0.005 * float(self.sample_rate)))))

        # Split dry into clean low anchor (< stereo_split_hz) and mutable upper band
        low_band = lowpass_filter(
            dry, cutoff_hz=self.stereo_split_hz, order=2, sample_rate=self.sample_rate
        )
        # Keep low band strictly mono
        low_mono = 0.5 * (low_band[:, 0] + low_band[:, 1])
        low_clean = np.stack((low_mono, low_mono), axis=1).astype(np.float32)
        upper_band = (dry - low_band).astype(np.float32)

        mutated_upper = upper_band.copy()
        rng = np.random.default_rng(self.seed)

        num_cells = max(1, (n + cell_len - 1) // cell_len)
        for c_idx in range(num_cells):
            s0 = c_idx * cell_len
            s1 = min(n, s0 + cell_len)
            seg_len = s1 - s0
            if seg_len < 64:
                continue

            seg = upper_band[s0:s1]
            # Skip quiet/silent cells to preserve clean pauses and negative space
            rms = float(np.sqrt(np.mean(seg * seg)))
            if rms < 1.5e-4:
                continue

            if float(rng.random()) > self.mutation_prob:
                continue

            roll = float(rng.random())
            f_a = self.formant_states[int(rng.integers(0, len(self.formant_states)))]
            f_b = self.formant_states[int(rng.integers(0, len(self.formant_states)))]
            if f_b == f_a and len(self.formant_states) > 1:
                next_i = (self.formant_states.index(f_a) + 1) % len(self.formant_states)
                f_b = self.formant_states[next_i]

            if roll < self.reverse_prob:
                # Reverse-swell micro-slice with exponential rise + glassy formant color
                rev = seg[::-1].copy()
                u = np.linspace(0.0, 1.0, seg_len, dtype=np.float32)
                swell = np.power(u, 1.65, dtype=np.float32)
                proc = rev * swell[:, np.newaxis]
                proc = formant_filter_morph(
                    proc,
                    start_state=f_a,
                    end_state=f_b,
                    q_factor=self.formant_q * 0.9,
                    mix=0.78,
                    curve="cosine",
                    dry_highpass_hz=self.stereo_split_hz,
                    sample_rate=self.sample_rate,
                )
            elif roll < min(0.95, self.reverse_prob + self.glide_prob):
                # Pitch-quantized micro-glide + subtle formant resonance
                st = self.glide_semitones[int(rng.integers(0, len(self.glide_semitones)))]
                proc = _pitch_glide_slice(seg, st)
                proc = formant_filter_morph(
                    proc,
                    start_state=f_a,
                    end_state=f_b,
                    q_factor=self.formant_q * 0.85,
                    mix=0.55,
                    curve="linear",
                    dry_highpass_hz=self.stereo_split_hz,
                    sample_rate=self.sample_rate,
                )
            else:
                # Pure formant / bandpass cell hop
                proc = formant_filter_morph(
                    seg,
                    start_state=f_a,
                    end_state=f_b,
                    q_factor=self.formant_q,
                    mix=0.92,
                    curve="cosine",
                    dry_highpass_hz=self.stereo_split_hz,
                    sample_rate=self.sample_rate,
                )

            # Apply alternating stereo pan tint strictly above stereo_split_hz
            pan = float(rng.uniform(-self.pan_spread, self.pan_spread))
            ang = (pan + 1.0) * (math.pi / 4.0)
            proc[:, 0] *= np.float32(math.cos(ang) * math.sqrt(2.0))
            proc[:, 1] *= np.float32(math.sin(ang) * math.sqrt(2.0))

            # Match local RMS gently so formant hops never vanish or spike harshly
            proc_rms = float(np.sqrt(np.mean(proc * proc)))
            if proc_rms > 1e-6:
                gain_match = float(np.clip(rms / proc_rms, 0.45, 1.75))
                proc = (proc * np.float32(gain_match)).astype(np.float32)

            # Smooth raised-cosine crossfade window to eliminate slice boundary clicks
            win = np.ones(seg_len, dtype=np.float32)
            edge = min(fade_n, seg_len // 3)
            if edge > 1:
                ramp = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, edge, dtype=np.float32)))
                win[:edge] = ramp
                win[-edge:] = ramp[::-1]

            mutated_upper[s0:s1] = (
                seg * (1.0 - win)[:, np.newaxis] + proc * win[:, np.newaxis]
            ).astype(np.float32)

        wet = (low_clean + mutated_upper).astype(np.float32)
        if wet_only:
            out = (mutated_upper - upper_band * np.float32(0.35)).astype(np.float32)
        else:
            m = np.float32(self.mix)
            out = (dry * (np.float32(1.0) - m) + wet * m).astype(np.float32)

        peak = float(np.max(np.abs(out)))
        if peak > 0.96:
            out = (soft_clip(out, drive=1.12) * np.float32(0.94)).astype(np.float32)
        return out.astype(np.float32)

    def __call__(self, audio: np.ndarray, *, wet_only: bool = False) -> np.ndarray:
        """Callable alias for :meth:`process`."""
        return self.process(audio, wet_only=wet_only)


def voice_mutation_filter(  # pylint: disable=too-many-arguments
    audio: np.ndarray,
    *,
    samples_per_bar: int = 69628,
    cell_subdiv: int = 8,
    mutation_prob: float = 0.34,
    glide_semitones: Sequence[float] = (-5.0, -2.0, 2.0, 5.0, 7.0, 12.0),
    formant_states: Sequence[str] = ("oo", "eh", "ee", "glass", "metal", "ah"),
    reverse_prob: float = 0.24,
    glide_prob: float = 0.38,
    formant_q: float = 4.2,
    stereo_split_hz: float = 135.0,
    pan_spread: float = 0.52,
    mix: float = 0.56,
    wet_only: bool = False,
    seed: int = 9941,
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    """Apply deterministic pitch-quantized micro-glides, formant hops & reverse micro-slices.

    Functional wrapper around :class:`FormantGrainMutator`. Pure NumPy (SciPy optional).
    """
    mutator = FormantGrainMutator(
        samples_per_bar=samples_per_bar,
        cell_subdiv=cell_subdiv,
        mutation_prob=mutation_prob,
        glide_semitones=glide_semitones,
        formant_states=formant_states,
        reverse_prob=reverse_prob,
        glide_prob=glide_prob,
        formant_q=formant_q,
        stereo_split_hz=stereo_split_hz,
        pan_spread=pan_spread,
        mix=mix,
        seed=seed,
        sample_rate=sample_rate,
    )
    return mutator.process(audio, wet_only=wet_only)


# ---------------------------------------------------------------------------
# Chalumeau Clarinet & Close-Miked Acoustic Guitar Interlude Voices
# ---------------------------------------------------------------------------


def synth_clarinet_chalumeau(  # pylint: disable=too-many-arguments,too-many-locals
    freq: float,
    duration: float = 0.85,
    *,
    reed_pressure: float = 0.58,
    breathiness: float = 0.16,
    chiff_amount: float = 0.22,
    even_leak: float = 0.06,
    slide_from_freq: Optional[float] = None,
    glide_ms: float = 48.0,
    vibrato_hz: float = 5.1,
    vibrato_depth: float = 0.0045,
    vibrato_delay_s: float = 0.14,
    attack_s: float = 0.032,
    release_s: float = 0.055,
    formant_start: Optional[str | Sequence[float]] = None,
    formant_end: Optional[str | Sequence[float]] = None,
    formant_mix: float = 0.42,
    velocity: float = 0.88,
    seed: int = 9951,
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    """Clarinet / chalumeau voice with odd-harmonic reed excitation & subtle breath noise.

    Models a stopped cylindrical grenadilla wood bore whose reed nonlinearity produces
    strongly dominant odd harmonics (1st, 3rd, 5th, 7th, 9th) with minimal even-partial
    leakage, onset reed-chiff, airy breath turbulence, and woody bore formants. Returns
    mono ``np.float32`` directly compatible with :func:`formant_filter_morph` and
    :class:`FormantGrainMutator`. Pure NumPy (SciPy optional) & deterministic RNG.
    """
    dur = max(0.05, float(duration))
    n = max(64, int(round(dur * float(sample_rate))))
    f0 = max(95.0, float(freq))
    vel = float(np.clip(velocity, 0.10, 1.30))
    rp = float(np.clip(reed_pressure, 0.18, 1.0))
    breath = float(np.clip(breathiness, 0.0, 0.65))
    chiff = float(np.clip(chiff_amount, 0.0, 0.70))
    e_leak = float(np.clip(even_leak, 0.0, 0.22))
    rng = np.random.default_rng(int(seed))

    t = np.arange(n, dtype=np.float64) / float(sample_rate)

    # Pitch contour: smooth optional portamento glide + subtle delayed vibrato
    f_curve = np.full(n, f0, dtype=np.float64)
    if slide_from_freq is not None and float(slide_from_freq) > 40.0:
        g_n = max(8, min(n // 2, int(round(max(8.0, float(glide_ms)) * 0.001 * sample_rate))))
        u = np.linspace(0.0, 1.0, g_n, dtype=np.float64)
        w = 0.5 * (1.0 - np.cos(np.pi * u))
        f_curve[:g_n] = float(slide_from_freq) * np.power(f0 / float(slide_from_freq), w)

    vib_ramp = np.clip((t - float(vibrato_delay_s)) / max(0.10, dur * 0.25), 0.0, 1.0)
    vib_ramp = 0.5 * (1.0 - np.cos(np.pi * vib_ramp))
    vib_ph = float(rng.uniform(0.0, 2.0 * math.pi))
    vib_lfo = np.sin(2.0 * math.pi * float(vibrato_hz) * t + vib_ph)
    f_inst = f_curve * (1.0 + float(vibrato_depth) * vib_ramp * vib_lfo)
    phase = 2.0 * np.pi * np.cumsum(f_inst) / float(sample_rate)

    # Breath-pressure contour swells softly after onset to open upper odd partials
    att_s = min(float(attack_s), dur * 0.35)
    rel_s = min(float(release_s), dur * 0.35)
    env = adsr_envelope(
        n,
        attack_s=att_s,
        decay_s=min(0.14, dur * 0.22),
        sustain=0.84,
        release_s=rel_s,
        sample_rate=sample_rate,
    ).astype(np.float64)
    breath_contour = np.clip(0.68 + 0.32 * env, 0.25, 1.15)

    # Odd-harmonic reed excitation: symmetric tanh(drive * sin(phase)) yields pure odd harmonics
    reed_drive = (1.65 + 2.15 * rp * vel) * breath_contour
    reed_core = np.tanh(reed_drive * np.sin(phase))

    # Explicit chalumeau odd-harmonic additive reinforcement (1, 3, 5, 7, 9) + tiny even leak
    nyq = float(sample_rate) * 0.44
    odd_partials = (
        (1.0, 0.92),
        (3.0, 0.44 * (0.65 + 0.55 * rp)),
        (5.0, 0.24 * (0.50 + 0.70 * rp)),
        (7.0, 0.13 * rp),
        (9.0, 0.065 * rp),
    )
    harmonic_sum = np.zeros(n, dtype=np.float64)
    for k, amp in odd_partials:
        if f0 * k < nyq:
            harmonic_sum += amp * np.sin(k * phase)
    if e_leak > 1e-4 and f0 * 2.0 < nyq:
        harmonic_sum += e_leak * 0.35 * np.sin(2.0 * phase + 0.25)
    if e_leak > 1e-4 and f0 * 4.0 < nyq:
        harmonic_sum += e_leak * 0.14 * np.sin(4.0 * phase + 0.4)

    bore_raw = (0.54 * reed_core + 0.46 * harmonic_sum) * env

    # Subtle continuous mouthpiece air & short onset reed chiff
    noise = rng.standard_normal(n).astype(np.float32)
    air_band = bandpass_filter(noise, 1450.0, 5200.0, order=2, sample_rate=sample_rate)
    chiff_band = bandpass_filter(noise, 2100.0, 6200.0, order=2, sample_rate=sample_rate)
    chiff_env = np.exp(-t / 0.011) * np.minimum(1.0, t / 0.0015)
    air_sig = (
        air_band.astype(np.float64) * (breath * 0.14 * env)
        + chiff_band.astype(np.float64) * (chiff * 0.18 * chiff_env)
    )

    sig = (bore_raw + air_sig).astype(np.float32)

    # Grenadilla cylindrical wood-bore formant cavities (hollow 340 Hz, warm 1080 Hz, reed 2450 Hz)
    hollow_mode = biquad_bandpass(sig, center_hz=340.0, q_factor=2.4, sample_rate=sample_rate)
    wood_mode = biquad_bandpass(sig, center_hz=1080.0, q_factor=2.8, sample_rate=sample_rate)
    reed_mode = biquad_bandpass(sig, center_hz=2450.0, q_factor=3.1, sample_rate=sample_rate)
    bodied = (
        sig * np.float32(0.76)
        + hollow_mode * np.float32(0.24)
        + wood_mode * np.float32(0.28)
        + reed_mode * np.float32(0.14 * rp)
    ).astype(np.float32)

    # Optional built-in formant_filter_morph shaping (compatible with external morphs too)
    if formant_start is not None:
        f_end = formant_end if formant_end is not None else formant_start
        morphed = formant_filter_morph(
            bodied,
            start_state=formant_start,
            end_state=f_end,
            q_factor=4.0,
            mix=float(np.clip(formant_mix, 0.0, 1.0)),
            curve="cosine",
            dry_highpass_hz=110.0,
            sample_rate=sample_rate,
        )
        if morphed.ndim == 2:
            bodied = (0.5 * (morphed[:, 0] + morphed[:, 1])).astype(np.float32)
        else:
            bodied = morphed.astype(np.float32)

    # Keep bore warm & free of sub rumble or harsh fizz
    lp_hz = float(np.clip(2600.0 + 2800.0 * rp * vel, 1800.0, float(sample_rate) * 0.42))
    shaped = lowpass_filter(
        highpass_filter(bodied, cutoff_hz=110.0, order=2, sample_rate=sample_rate),
        cutoff_hz=lp_hz,
        order=3,
        sample_rate=sample_rate,
    )
    out = soft_clip(shaped * np.float32(0.88 * vel), drive=1.14)
    peak = float(np.max(np.abs(out)))
    if peak > 0.94:
        out = (out * np.float32(0.94 / peak)).astype(np.float32)
    return out.astype(np.float32)


def synth_guitar_finger_slide(  # pylint: disable=too-many-arguments,too-many-locals
    start_freq: float,
    end_freq: float,
    duration: float = 0.14,
    *,
    velocity: float = 0.48,
    wound_grit: float = 0.62,
    brightness_hz: float = 4600.0,
    seed: int = 9967,
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    """Synthesize a realistic light wound-string finger-slide scrape between guitar frets.

    Models fingertip friction skimming across bronze/nickel string windings via a
    velocity-coupled 3-band sweeping formant noise resonator, winding-ridge micro-modulation,
    and a faint damped string-slide undertone. Pure NumPy (SciPy optional) & deterministic.
    """
    dur = max(0.035, float(duration))
    n = max(48, int(round(dur * float(sample_rate))))
    f_a = max(65.0, float(start_freq))
    f_b = max(65.0, float(end_freq))
    vel = float(np.clip(velocity, 0.08, 1.15))
    grit = float(np.clip(wound_grit, 0.10, 1.0))
    rng = np.random.default_rng(int(seed))

    t = np.arange(n, dtype=np.float64) / float(sample_rate)
    u = np.linspace(0.0, 1.0, n, dtype=np.float64)

    # Smooth finger-slide velocity profile (rises gently, peaks mid-slide, lifts cleanly)
    speed_env = np.power(np.sin(np.pi * u), 1.25)
    # Direction-aware spectral sweep across winding ridges (1.6 kHz <-> 4.2 kHz)
    upward = f_b >= f_a
    sweep_u = u if upward else (1.0 - u)

    noise = rng.standard_normal(n).astype(np.float32)
    bp_lo = biquad_bandpass(noise, center_hz=1650.0, q_factor=4.8, sample_rate=sample_rate)
    bp_md = biquad_bandpass(noise, center_hz=2850.0, q_factor=5.2, sample_rate=sample_rate)
    bp_hi = biquad_bandpass(
        noise,
        center_hz=float(np.clip(brightness_hz, 3200.0, 6200.0)),
        q_factor=4.6,
        sample_rate=sample_rate,
    )

    w_lo = np.clip(1.0 - 2.0 * sweep_u, 0.0, 1.0)
    w_md = np.clip(1.0 - np.abs(2.0 * sweep_u - 1.0), 0.0, 1.0)
    w_hi = np.clip(2.0 * sweep_u - 1.0, 0.0, 1.0)
    swept_noise = (
        bp_lo.astype(np.float64) * w_lo
        + bp_md.astype(np.float64) * w_md
        + bp_hi.astype(np.float64) * w_hi
    )

    # Wound-string ridge periodicity modulation (~380-780 Hz scaled by fret jump speed)
    semitone_span = abs(12.0 * math.log2(max(1e-3, f_b / f_a)))
    ridge_hz = float(np.clip(360.0 + 34.0 * semitone_span / max(0.06, dur), 340.0, 920.0))
    ridge_phase = 2.0 * np.pi * np.cumsum(ridge_hz * (0.45 + 0.85 * speed_env)) / float(sample_rate)
    ridge_mod = (1.0 - 0.36 * grit) + (0.36 * grit) * (0.5 + 0.5 * np.sin(ridge_phase))

    scrape = swept_noise * ridge_mod * speed_env * (0.52 + 0.48 * grit)

    # Faint damped string-body glide undertone (so the slide feels anchored to the string)
    glide_w = 0.5 * (1.0 - np.cos(np.pi * u))
    f_inst = f_a * np.power(f_b / f_a, glide_w)
    ph = 2.0 * np.pi * np.cumsum(f_inst) / float(sample_rate)
    undertone = (0.72 * np.sin(ph) + 0.28 * np.sin(2.0 * ph)) * speed_env * 0.14

    raw = (scrape + undertone).astype(np.float32)
    shaped = highpass_filter(raw, cutoff_hz=320.0, order=2, sample_rate=sample_rate)
    shaped = lowpass_filter(
        shaped,
        cutoff_hz=float(np.clip(brightness_hz * 1.25, 3800.0, 7400.0)),
        order=2,
        sample_rate=sample_rate,
    )

    # Soft click-free raised-cosine fade edges
    edge = min(n // 4, int(round(0.008 * float(sample_rate))))
    if edge > 1:
        ramp = 0.5 * (1.0 - np.cos(np.linspace(0.0, math.pi, edge, dtype=np.float32)))
        shaped = shaped.copy()
        shaped[:edge] *= ramp
        shaped[-edge:] *= ramp[::-1]

    peak = float(np.max(np.abs(shaped)))
    if peak > 1e-6:
        shaped = shaped * np.float32((0.46 * vel) / peak)
    return shaped.astype(np.float32)


def synth_close_guitar_note(  # pylint: disable=too-many-arguments,too-many-locals
    freq: float,
    duration: float = 0.90,
    *,
    velocity: float = 0.82,
    pick_contact: float = 0.48,
    pick_position: float = 0.22,
    slide_from_freq: Optional[float] = None,
    slide_ms: float = 46.0,
    fret_buzz: float = 0.14,
    warmth: float = 0.58,
    body_resonance: float = 0.36,
    seed: int = 9961,
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    """Close-miked dry/intimate guitar note with faint pick-on-string contact & optional slide.

    Combines a clean Karplus-Strong plucked bronze/steel string waveguide and inharmonic
    modal partials with a realistic two-stage close-miked plectrum contact transient
    (winding brush + soft celluloid click), subtle acoustic body cavity modes, and optional
    coupled wound-string fret slide. Completely dry/clean (no heavy distortion). Pure NumPy.
    """
    dur = max(0.05, float(duration))
    n = max(64, int(round(dur * float(sample_rate))))
    f0 = max(65.0, float(freq))
    vel = float(np.clip(velocity, 0.12, 1.25))
    pick_amt = float(np.clip(pick_contact, 0.0, 1.0))
    p_pos = float(np.clip(pick_position, 0.10, 0.42))
    warm = float(np.clip(warmth, 0.0, 1.0))
    body_amt = float(np.clip(body_resonance, 0.0, 1.0))
    buzz = float(np.clip(fret_buzz, 0.0, 0.55))
    rng = np.random.default_rng(int(seed))

    t = np.arange(n, dtype=np.float64) / float(sample_rate)

    # 1) Clean close-miked Karplus-Strong plucked string waveguide
    tau_s = max(0.42, dur * (1.18 + 0.30 * warm))
    ks_damp = 0.18 + 0.16 * warm
    ks_bright = float(np.clip(0.64 - 0.18 * warm + 0.12 * min(1.0, vel), 0.28, 0.78))
    ks_raw = _karplus_strong_string(
        f0,
        n,
        tau_s=tau_s,
        damping=ks_damp,
        brightness=ks_bright,
        pick_pos=p_pos,
        rng=rng,
        sample_rate=sample_rate,
    ).astype(np.float64)

    # 2) Modal bronze/steel string harmonics with slight pluck tension settle & optional fret slide
    cents_settle = (3.8 + 2.2 * vel) * np.exp(-t / 0.013)
    f_curve = np.full(n, f0, dtype=np.float64)
    slide_scrape = np.zeros(n, dtype=np.float64)
    if slide_from_freq is not None and abs(float(slide_from_freq) - f0) > 0.5:
        s_len = max(24, min(n // 2, int(round(max(18.0, float(slide_ms)) * 0.001 * sample_rate))))
        u_s = np.linspace(0.0, 1.0, s_len, dtype=np.float64)
        w_s = 0.5 * (1.0 - np.cos(np.pi * u_s))
        f_curve[:s_len] = float(slide_from_freq) * np.power(f0 / float(slide_from_freq), w_s)
        scrape_buf = synth_guitar_finger_slide(
            float(slide_from_freq),
            f0,
            duration=s_len / float(sample_rate),
            velocity=0.52 * vel,
            wound_grit=0.64,
            seed=int(seed) + 19,
            sample_rate=sample_rate,
        )
        copy_n = min(n, scrape_buf.shape[0])
        slide_scrape[:copy_n] = scrape_buf[:copy_n].astype(np.float64) * 0.42

    f_inst = f_curve * np.power(2.0, cents_settle / 1200.0)
    phase = 2.0 * np.pi * np.cumsum(f_inst) / float(sample_rate)

    modal = np.zeros(n, dtype=np.float64)
    nyq = float(sample_rate) * 0.44
    harm_specs = (
        (1.0, 1.00, tau_s * 1.05),
        (2.0, 0.62 * abs(math.sin(math.pi * 2.0 * p_pos)), tau_s * 0.72),
        (3.0, 0.40 * abs(math.sin(math.pi * 3.0 * p_pos)), tau_s * 0.48),
        (4.0, 0.25 * abs(math.sin(math.pi * 4.0 * p_pos)), tau_s * 0.32),
        (5.0, 0.16 * abs(math.sin(math.pi * 5.0 * p_pos)), tau_s * 0.22),
        (6.0, 0.10 * abs(math.sin(math.pi * 6.0 * p_pos)), tau_s * 0.15),
        (7.0, 0.06 * abs(math.sin(math.pi * 7.0 * p_pos)), tau_s * 0.10),
    )
    for k, amp, h_tau in harm_specs:
        if f0 * k < nyq and amp > 1e-4:
            inharm = math.sqrt(1.0 + 8.5e-5 * (k * k))
            modal += amp * np.sin(phase * k * inharm) * np.exp(-t / max(0.04, h_tau))

    # 3) Close-miked faint pick-on-string contact transient (winding brush + plectrum click)
    noise = rng.standard_normal(n).astype(np.float32)
    pick_brush = bandpass_filter(noise, 2900.0, 7200.0, order=2, sample_rate=sample_rate)
    pick_click = bandpass_filter(noise, 1850.0, 4900.0, order=2, sample_rate=sample_rate)
    brush_env = np.exp(-t / 0.0022) * np.minimum(1.0, t / 0.0004)
    click_env = np.exp(-np.maximum(0.0, t - 0.0012) / 0.0030) * (t >= 0.0010)
    saddle_thump = np.sin(2.0 * np.pi * 158.0 * t) * np.exp(-t / 0.009) * 0.11

    pick_transient = (
        pick_brush.astype(np.float64) * (0.34 * pick_amt) * brush_env
        + pick_click.astype(np.float64) * (0.26 * pick_amt * vel) * click_env
        + saddle_thump * (0.55 + 0.45 * pick_amt)
    )

    # Very subtle close-miked fret-wire micro-buzz on initial ring
    if buzz > 1e-4:
        buzz_noise = bandpass_filter(noise, 2400.0, 5600.0, order=2, sample_rate=sample_rate)
        buzz_env = np.exp(-t / 0.022) * np.minimum(1.0, t / 0.003)
        pick_transient += buzz_noise.astype(np.float64) * (buzz * 0.09 * vel) * buzz_env

    # Blend string core + pick contact + optional finger slide
    atk_env = np.minimum(1.0, t / 0.0024)
    if slide_from_freq is not None:
        raw = (0.36 * ks_raw + 0.64 * modal) * atk_env + pick_transient + slide_scrape
    else:
        raw = (0.52 * ks_raw + 0.48 * modal) * atk_env + pick_transient

    raw_f32 = raw.astype(np.float32)

    # 4) Intimate close-miked wood body resonance (no heavy distortion, clean acoustic bloom)
    air_mode = biquad_bandpass(raw_f32, center_hz=108.0, q_factor=2.4, sample_rate=sample_rate)
    top_mode = biquad_bandpass(raw_f32, center_hz=212.0, q_factor=2.8, sample_rate=sample_rate)
    wood_mode = biquad_bandpass(raw_f32, center_hz=445.0, q_factor=2.1, sample_rate=sample_rate)
    bodied = (
        raw_f32
        + np.float32(body_amt * 0.34) * air_mode
        + np.float32(body_amt * 0.30) * top_mode
        + np.float32(body_amt * 0.16) * wood_mode
    ).astype(np.float32)

    # Natural close-mic bandwidth (clear pick air up to ~6.6 kHz, clean low-cut at 72 Hz)
    lp_hz = float(np.clip(6900.0 - 1850.0 * warm + 750.0 * vel, 3600.0, 8200.0))
    shaped = lowpass_filter(
        highpass_filter(bodied, cutoff_hz=72.0, order=2, sample_rate=sample_rate),
        cutoff_hz=lp_hz,
        order=2,
        sample_rate=sample_rate,
    )

    rel_n = min(n // 3, int(round(0.040 * float(sample_rate))))
    if rel_n > 1:
        shaped = shaped.copy()
        fade = 0.5 * (1.0 + np.cos(np.linspace(0.0, math.pi, rel_n, dtype=np.float32)))
        shaped[-rel_n:] *= fade

    peak = float(np.max(np.abs(shaped)))
    if peak > 1e-6:
        shaped = shaped * np.float32((0.86 * vel) / peak)
    # Barely-there 1.03 headroom guard only (preserves 100% dry/clean acoustic transients)
    return soft_clip(shaped, drive=1.03).astype(np.float32)


def synth_oboe(  # pylint: disable=too-many-arguments,too-many-locals
    freq: float,
    duration: float = 0.75,
    *,
    reed_bite: float = 0.62,
    breathiness: float = 0.12,
    nasal_focus: float = 0.58,
    slide_from_freq: Optional[float] = None,
    glide_ms: float = 42.0,
    vibrato_hz: float = 5.4,
    vibrato_depth: float = 0.0050,
    vibrato_delay_s: float = 0.14,
    attack_s: float = 0.026,
    release_s: float = 0.045,
    velocity: float = 0.86,
    seed: int = 9981,
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    """Conical-bore double-reed oboe voice with even+odd harmonics & focused singing formants.

    Models a narrow double-reed conical woodwind whose asymmetric pulse excitation feeds both
    even and odd partials (1..9) through characteristic oboe bore formants (~1150 Hz nasal
    core, ~2650 Hz singing presence, ~3850 Hz reed brilliance) with subtle onset reed crow,
    expressive delayed vibrato, and crisp attack/release scaling for sustained-to-staccato
    articulation ramps. Pure NumPy (SciPy optional) & deterministic RNG.
    """
    dur = max(0.04, float(duration))
    n = max(64, int(round(dur * float(sample_rate))))
    f0 = max(180.0, float(freq))
    vel = float(np.clip(velocity, 0.10, 1.30))
    bite = float(np.clip(reed_bite, 0.15, 1.0))
    breath = float(np.clip(breathiness, 0.0, 0.55))
    nasal = float(np.clip(nasal_focus, 0.10, 1.0))
    rng = np.random.default_rng(int(seed))

    t = np.arange(n, dtype=np.float64) / float(sample_rate)

    # Pitch contour: optional smooth legato glide + expressive delayed vibrato
    f_curve = np.full(n, f0, dtype=np.float64)
    if slide_from_freq is not None and float(slide_from_freq) > 60.0:
        g_n = max(8, min(n // 2, int(round(max(8.0, float(glide_ms)) * 0.001 * sample_rate))))
        u = np.linspace(0.0, 1.0, g_n, dtype=np.float64)
        w = 0.5 * (1.0 - np.cos(np.pi * u))
        f_curve[:g_n] = float(slide_from_freq) * np.power(f0 / float(slide_from_freq), w)

    vib_ramp = np.clip((t - float(vibrato_delay_s)) / max(0.08, dur * 0.25), 0.0, 1.0)
    vib_ramp = 0.5 * (1.0 - np.cos(np.pi * vib_ramp))
    vib_ph = float(rng.uniform(0.0, 2.0 * math.pi))
    vib_lfo = np.sin(2.0 * math.pi * float(vibrato_hz) * t + vib_ph)
    f_inst = f_curve * (1.0 + float(vibrato_depth) * vib_ramp * vib_lfo)
    phase = 2.0 * np.pi * np.cumsum(f_inst) / float(sample_rate)

    # Envelope adapts cleanly to both sustained legato and crisp detached/staccato pulses
    att_s = min(float(attack_s), dur * 0.38)
    rel_s = min(float(release_s), dur * 0.38)
    env = adsr_envelope(
        n,
        attack_s=att_s,
        decay_s=min(0.11, dur * 0.24),
        sustain=0.82,
        release_s=rel_s,
        sample_rate=sample_rate,
    ).astype(np.float64)

    # Conical double-reed spectrum: strong 2nd, 3rd, 4th partials (both even + odd!)
    nyq = float(sample_rate) * 0.44
    harmonic_weights = (
        (1.0, 0.68),
        (2.0, 0.88 * (0.72 + 0.35 * nasal)),
        (3.0, 0.76 * (0.68 + 0.42 * bite)),
        (4.0, 0.54 * (0.58 + 0.48 * bite)),
        (5.0, 0.36 * bite),
        (6.0, 0.24 * bite),
        (7.0, 0.15 * bite),
        (8.0, 0.09 * bite),
    )
    harm_sum = np.zeros(n, dtype=np.float64)
    for k, amp in harmonic_weights:
        if f0 * k < nyq:
            harm_sum += amp * np.sin(k * phase + 0.18 * (k - 1.0))

    # Asymmetric double-reed pressure saturation adds natural even+odd reed edge
    reed_ex = np.tanh((1.35 + 1.45 * bite * vel) * (harm_sum + 0.16)) - math.tanh(
        (1.35 + 1.45 * bite * vel) * 0.16
    )

    # Subtle double-reed onset crow/chiff + delicate breath whisper
    noise = rng.standard_normal(n).astype(np.float32)
    crow_bp = bandpass_filter(noise, 1800.0, 4800.0, order=2, sample_rate=sample_rate)
    air_bp = bandpass_filter(noise, 2400.0, 6200.0, order=2, sample_rate=sample_rate)
    crow_env = np.exp(-t / 0.0085) * np.minimum(1.0, t / 0.0012)
    raw = (
        reed_ex * env
        + crow_bp.astype(np.float64) * (0.14 * bite * crow_env)
        + air_bp.astype(np.float64) * (0.09 * breath * env)
    ).astype(np.float32)

    # Characteristic oboe conical-bore formant resonances (1150 Hz nasal, 2650 Hz sing, 3850 Hz)
    f_nasal = biquad_bandpass(raw, center_hz=1150.0, q_factor=3.4, sample_rate=sample_rate)
    f_sing = biquad_bandpass(raw, center_hz=2650.0, q_factor=3.6, sample_rate=sample_rate)
    f_reed = biquad_bandpass(raw, center_hz=3850.0, q_factor=3.8, sample_rate=sample_rate)
    bodied = (
        raw * np.float32(0.56)
        + f_nasal * np.float32(0.46 * nasal)
        + f_sing * np.float32(0.34 * (0.5 + 0.5 * bite))
        + f_reed * np.float32(0.16 * bite)
    ).astype(np.float32)

    lp_hz = float(np.clip(3800.0 + 3200.0 * bite * vel, 2600.0, float(sample_rate) * 0.42))
    shaped = lowpass_filter(
        highpass_filter(bodied, cutoff_hz=190.0, order=2, sample_rate=sample_rate),
        cutoff_hz=lp_hz,
        order=3,
        sample_rate=sample_rate,
    )
    out = soft_clip(shaped * np.float32(0.90 * vel), drive=1.12)
    peak = float(np.max(np.abs(out)))
    if peak > 0.94:
        out = (out * np.float32(0.94 / peak)).astype(np.float32)
    return out.astype(np.float32)


def synth_c7_grand_piano(  # pylint: disable=too-many-arguments,too-many-positional-arguments,too-many-locals,too-many-statements
    freq: float,
    duration: float,
    velocity: float = 0.85,
    brightness: float = 1.0,
    sample_rate: int = SAMPLE_RATE,
    seed: int = 0,
) -> np.ndarray:
    """Yamaha C7 concert grand piano with stiff-string inharmonicity & stereo unison detune.

    Brighter, punchier, and more percussive than ``synth_upright_piano``: models stiff-string
    partials (``f_k = k * f0 * sqrt(1 + B * k^2)``), a crisp felt-hammer transient burst in
    the first ~12 ms, velocity-scaled upper harmonic brilliance, subtle ``±1.5``-cent stereo
    dual-string detuning, and a clear percussive attack with natural sympathetic decay.
    Returns a stereo ``(N, 2)`` ``np.float32`` buffer.
    """
    dur = max(0.05, float(duration))
    n = max(32, int(round(dur * float(sample_rate))))
    t = np.arange(n, dtype=np.float64) / float(sample_rate)
    f0 = max(27.5, float(freq))
    vel = float(np.clip(velocity, 0.08, 1.35))
    bright_ctrl = float(np.clip(brightness, 0.15, 1.60))
    rng = np.random.default_rng(int(seed))

    # Concert grand stiff-string inharmonicity B (slightly tighter/stiffer than upright)
    b_coeff = 0.00042 * ((f0 / 261.63) ** 0.80)
    nyq_limit = 0.45 * float(sample_rate)

    # Register-dependent concert grand sustain with dual-stage decay (prompt + sympathetic tail)
    base_tau = float(np.clip(2.65 * ((261.63 / max(55.0, f0)) ** 0.46), 0.34, 5.2))
    bright_idx = float(np.clip((0.38 + 0.62 * vel) * bright_ctrl, 0.18, 1.45))
    rolloff_exp = float(np.clip(1.42 - 0.50 * min(1.2, bright_idx), 0.78, 1.75))

    # ±1.5 cents stereo dual-string detuning
    det_up = 2.0 ** (1.5 / 1200.0)
    det_dn = 2.0 ** (-1.5 / 1200.0)

    left_h = np.zeros(n, dtype=np.float64)
    right_h = np.zeros(n, dtype=np.float64)
    n_partials = 16
    for k in range(1, n_partials + 1):
        fk = f0 * float(k) * math.sqrt(1.0 + b_coeff * float(k * k))
        if fk >= nyq_limit:
            break
        # Velocity-scaled upper harmonic brilliance (k >= 4 blooms strongly on hard strikes)
        upper_scale = 1.0 if k <= 3 else (0.42 + 0.72 * min(1.35, bright_idx))
        amp = (1.0 / (float(k) ** rolloff_exp)) * upper_scale
        tau_k = max(0.032, base_tau / (float(k) ** 0.76))
        # Percussive prompt decay + longer sympathetic string bloom
        env_k = 0.72 * np.exp(-t / tau_k) + 0.28 * np.exp(-t / (tau_k * 2.35))

        ph0 = float(rng.uniform(0.0, 2.0 * math.pi))
        ph_l = ph0 + float(rng.uniform(-0.22, 0.22))
        ph_r = ph0 + float(rng.uniform(-0.22, 0.22))

        s_center = np.sin(2.0 * math.pi * fk * t + ph0)
        if k <= 8:
            s_lo = np.sin(2.0 * math.pi * (fk * det_dn) * t + ph_l)
            s_hi = np.sin(2.0 * math.pi * (fk * det_up) * t + ph_r)
            left_h += amp * (0.48 * s_center + 0.36 * s_lo + 0.16 * s_hi) * env_k
            right_h += amp * (0.48 * s_center + 0.16 * s_lo + 0.36 * s_hi) * env_k
        else:
            pan_bias = 0.5 + 0.14 * (1.0 if (k % 2 == 0) else -1.0)
            sig_k = amp * s_center * env_k
            left_h += sig_k * pan_bias * 2.0 * 0.5
            right_h += sig_k * (1.0 - pan_bias) * 2.0 * 0.5

    # Subtle sympathetic octave/fifth shimmer ring from open grand harp
    symp_f = f0 * 2.0 * math.sqrt(1.0 + b_coeff * 4.0)
    if symp_f < nyq_limit:
        symp_env = (1.0 - np.exp(-t / 0.035)) * np.exp(-t / max(0.35, base_tau * 1.45))
        symp_ph = float(rng.uniform(0.0, 2.0 * math.pi))
        symp_wave = 0.055 * symp_env * np.sin(2.0 * math.pi * symp_f * t + symp_ph)
        left_h += symp_wave * 0.95
        right_h += symp_wave * 1.05

    stereo_body = np.column_stack((left_h, right_h)).astype(np.float32)

    # Crisp felt-hammer transient noise burst in the first ~12 ms
    noise_l = rng.standard_normal(n).astype(np.float32)
    noise_r = rng.standard_normal(n).astype(np.float32)
    noise_st = np.column_stack((noise_l, noise_r))
    hammer_body = bandpass_filter(noise_st, 650.0, 3200.0, order=2, sample_rate=sample_rate)
    hammer_snap = bandpass_filter(noise_st, 2800.0, 8200.0, order=2, sample_rate=sample_rate)
    env_12ms = np.exp(-t / 0.0042).astype(np.float32)
    env_snap = np.exp(-t / 0.0020).astype(np.float32)
    # Gate noise cleanly after ~15 ms so tail remains crystal-clear
    gate_win = np.where(t < 0.015, 1.0, np.exp(-(t - 0.015) / 0.003)).astype(np.float32)
    hammer_sig = (
        hammer_body * (env_12ms * gate_win)[:, np.newaxis] * np.float32(0.24)
        + hammer_snap * (env_snap * gate_win)[:, np.newaxis] * np.float32(0.18 * bright_idx)
    ) * np.float32(0.55 + 0.65 * vel)

    raw = (stereo_body + hammer_sig).astype(np.float32)

    # Concert grand spruce soundboard & cast-iron harp brilliance resonances
    board_lo = biquad_bandpass(raw, center_hz=165.0, q_factor=2.0, sample_rate=sample_rate)
    board_mid = biquad_bandpass(raw, center_hz=440.0, q_factor=2.4, sample_rate=sample_rate)
    harp_hi = biquad_bandpass(raw, center_hz=2350.0, q_factor=2.8, sample_rate=sample_rate)
    shaped = (
        raw
        + board_lo * np.float32(0.16)
        + board_mid * np.float32(0.14)
        + harp_hi * np.float32(0.12 * min(1.3, bright_idx))
    ).astype(np.float32)

    lp_hz = float(
        np.clip(3200.0 + 7800.0 * min(1.35, bright_idx), 2200.0, float(sample_rate) * 0.45)
    )
    shaped = lowpass_filter(shaped, cutoff_hz=lp_hz, order=2, sample_rate=sample_rate)
    shaped = highpass_filter(shaped, cutoff_hz=32.0, order=2, sample_rate=sample_rate)

    # Crisp percussive attack (~1.8 ms) and smooth damper release
    att_n = min(n // 8, max(2, int(round(0.0018 * float(sample_rate)))))
    rel_n = min(n // 3, max(8, int(round(min(0.055, dur * 0.18) * float(sample_rate)))))
    env = np.ones(n, dtype=np.float32)
    if att_n >= 2:
        env[:att_n] = np.linspace(0.0, 1.0, att_n, dtype=np.float32)
    if rel_n >= 2:
        env[-rel_n:] *= 0.5 * (1.0 + np.cos(np.linspace(0.0, np.pi, rel_n, dtype=np.float32)))

    out = soft_clip(shaped * env[:, np.newaxis] * np.float32(0.76 * vel), drive=1.18)
    peak = float(np.max(np.abs(out)))
    if peak > 0.94:
        out = (out * np.float32(0.94 / peak)).astype(np.float32)
    return out.astype(np.float32)


def synth_french_horn(  # pylint: disable=too-many-arguments,too-many-positional-arguments,too-many-locals,too-many-statements
    freq: float,
    duration: float,
    velocity: float = 0.8,
    stopped: bool = False,
    vibrato_depth: float = 0.004,
    sample_rate: int = SAMPLE_RATE,
    seed: int = 0,
) -> np.ndarray:
    """French horn voice supporting warm open swells and nasal hand-stopped stabs.

    - ``stopped=False`` (Open): Warm brass harmonic stack with a soft lip-chiff attack blip,
      gentle delayed lip-vibrato, and a velocity-controlled low-pass envelope opening smoothly
      during swells.
    - ``stopped=True`` (Stopped / "stuffed"): Hand-muted nasal, metallic timbre with a tight
      resonant bandpass/formant peak around ``1.2–2.2 kHz``, low-end rolloff below ``~250 Hz``,
      sharper attack transient, and subtle ``soft_clip`` saturation so stabs cut cleanly
      through heavy drums.
    Returns a mono ``(N,)`` ``np.float32`` buffer.
    """
    dur = max(0.04, float(duration))
    n = max(64, int(round(dur * float(sample_rate))))
    f0 = max(65.0, float(freq))
    vel = float(np.clip(velocity, 0.10, 1.35))
    vib_d = float(np.clip(vibrato_depth, 0.0, 0.03))
    rng = np.random.default_rng(int(seed))
    t = np.arange(n, dtype=np.float64) / float(sample_rate)

    # Subtle onset lip-slur settle (+18 cents settling to pitch in ~22 ms)
    slur_cents = 24.0 if stopped else 16.0
    slur_tau = 0.012 if stopped else 0.022
    slur_mult = np.power(2.0, (slur_cents * np.exp(-t / slur_tau)) / 1200.0)

    # Gentle delayed lip-vibrato (less vibrato on tight stopped stabs)
    vib_delay = 0.09 if stopped else 0.16
    vib_ramp = np.clip((t - vib_delay) / max(0.08, dur * 0.28), 0.0, 1.0)
    vib_ramp = 0.5 * (1.0 - np.cos(np.pi * vib_ramp))
    vib_hz = 5.6 if stopped else 4.9
    vib_ph = float(rng.uniform(0.0, 2.0 * math.pi))
    eff_vib = vib_d * (0.45 if stopped else 1.0)
    f_inst = f0 * slur_mult * (1.0 + eff_vib * vib_ramp * np.sin(2.0 * np.pi * vib_hz * t + vib_ph))
    phase = 2.0 * np.pi * np.cumsum(f_inst) / float(sample_rate)

    # Amplitude envelope: sharper percussive brass bite when stopped, smooth swell when open
    if stopped:
        att_s = min(0.012, dur * 0.20)
        dec_s = min(0.09, dur * 0.30)
        sus = 0.72
        rel_s = min(0.045, dur * 0.28)
    else:
        att_s = min(0.068, dur * 0.30)
        dec_s = min(0.14, dur * 0.25)
        sus = 0.86
        rel_s = min(0.095, dur * 0.32)
    env = adsr_envelope(
        n,
        attack_s=att_s,
        decay_s=dec_s,
        sustain=sus,
        release_s=rel_s,
        sample_rate=sample_rate,
    ).astype(np.float64)

    # Brass lip-reed harmonic stack with velocity-controlled upper partial bloom
    nyq = float(sample_rate) * 0.44
    n_harm = 14 if stopped else 12
    # Swell brightness curve opens smoothly across open horn notes
    swell_bloom = (1.0 - np.exp(-t / max(0.06, min(0.28, dur * 0.42)))) if not stopped else np.ones(
        n, dtype=np.float64
    )
    brass = np.zeros(n, dtype=np.float64)
    for k in range(1, n_harm + 1):
        if f0 * float(k) >= nyq:
            break
        if stopped:
            # Stopped horn suppresses fundamental slightly and pushes metallic upper partials
            k_weight = (0.58 if k == 1 else (1.0 / (float(k) ** 0.78))) * (0.75 + 0.45 * vel)
            harm_env = 1.0
        else:
            # Warm French horn conical bell: rich 1st-4th harmonics, smooth high bloom
            k_weight = (1.0 / (float(k) ** (1.08 - 0.22 * min(1.0, vel)))) * (
                1.0 if k <= 3 else (0.55 + 0.55 * vel)
            )
            harm_env = 1.0 if k <= 2 else (0.35 + 0.65 * swell_bloom)
        ph_k = 0.14 * float(k - 1)
        brass += k_weight * harm_env * np.sin(float(k) * phase + ph_k)

    # Soft lip-chiff / brass-tonguing attack blip
    noise = rng.standard_normal(n).astype(np.float32)
    chiff_lo, chiff_hi = (1100.0, 4200.0) if stopped else (450.0, 2200.0)
    chiff_bp = bandpass_filter(noise, chiff_lo, chiff_hi, order=2, sample_rate=sample_rate)
    chiff_tau = 0.008 if stopped else 0.016
    chiff_env = np.exp(-t / chiff_tau) * np.minimum(1.0, t / 0.0015)
    chiff_gain = 0.20 if stopped else 0.13

    raw = (brass * env + chiff_bp.astype(np.float64) * (chiff_gain * vel * chiff_env)).astype(
        np.float32
    )

    if stopped:
        # Hand-muted nasal, metallic timbre: roll off < ~250 Hz & boost 1.2-2.2 kHz formants
        hp = highpass_filter(raw, cutoff_hz=255.0, order=3, sample_rate=sample_rate)
        f_nasal1 = biquad_bandpass(hp, center_hz=1380.0, q_factor=3.6, sample_rate=sample_rate)
        f_nasal2 = biquad_bandpass(hp, center_hz=2050.0, q_factor=4.2, sample_rate=sample_rate)
        muted = (
            hp * np.float32(0.38)
            + f_nasal1 * np.float32(0.64)
            + f_nasal2 * np.float32(0.52)
        ).astype(np.float32)
        shaped = lowpass_filter(muted, cutoff_hz=4400.0, order=3, sample_rate=sample_rate)
        out = soft_clip(shaped * np.float32(1.05 * vel), drive=1.85)
        out = highpass_filter(out, cutoff_hz=250.0, order=2, sample_rate=sample_rate)
    else:
        # Warm open French horn bell resonance + velocity-controlled smooth LP swell opening
        hp = highpass_filter(raw, cutoff_hz=72.0, order=2, sample_rate=sample_rate)
        bell_warm = biquad_bandpass(hp, center_hz=340.0, q_factor=1.8, sample_rate=sample_rate)
        bell_sing = biquad_bandpass(hp, center_hz=920.0, q_factor=2.4, sample_rate=sample_rate)
        bodied = (
            hp * np.float32(0.76)
            + bell_warm * np.float32(0.30)
            + bell_sing * np.float32(0.22 * vel)
        ).astype(np.float32)
        start_lp = float(np.clip(780.0 + 620.0 * vel, 650.0, 2200.0))
        end_lp = float(np.clip(1750.0 + 2100.0 * vel, 1500.0, 5200.0))
        shaped = lowpass_sweep(
            bodied, start_hz=start_lp, end_hz=end_lp, order=3, sample_rate=sample_rate
        )
        out = soft_clip(shaped * np.float32(0.88 * vel), drive=1.16)

    peak = float(np.max(np.abs(out)))
    if peak > 0.94:
        out = (out * np.float32(0.94 / peak)).astype(np.float32)
    return out.astype(np.float32)





