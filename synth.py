# copyright 2026 Dustin Massop, License: GPLv2
"""DSP utilities, filters, effects, and procedural drift/Brazilian phonk instruments."""

from __future__ import annotations

import math
from typing import Optional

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
