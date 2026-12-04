# SPDX-License-Identifier: CC-BY-SA-4.0
# Copyright 2026 Dustin Massop
"""Lead vocal loading, stereo-widening automation & processing for When The SSH Drops (Vocal)."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from audio_io import load_audio_stereo_and_mono
from synth import make_mono_buffer, make_stereo_buffer, process_metal_vocals
from tracks.when_the_ssh_drops_vocal.config import (
    BPM,
    SAMPLE_RATE,
    TOTAL_SAMPLES,
    VOCAL_INPUT_PATH,
    bar_to_sample,
)

# Section-scheduled stereo micro-doubler width curve across 1-based inclusive bars:
# tight/centered in intro & verses, wide and massive in choruses & breakdown callouts.
VOCAL_DOUBLE_WIDTH_SECTIONS: tuple[tuple[int, int, float], ...] = (
    (1, 16, 0.16),    # Cold Steel Intro
    (17, 48, 0.22),   # Thrash Assault (Verses 1A & 1B - tight & focused)
    (49, 72, 0.92),   # Iron Chorus (wide massive stereo double)
    (73, 96, 0.35),   # Guitar Solo & Shred Bridge
    (97, 112, 0.74),  # Crushing Half-Time Breakdown Part I
    (113, 128, 0.96), # Crushing Half-Time Breakdown Part II (massive callouts)
    (129, 144, 1.00), # Final Blitz Climax Chorus (maximum width)
    (145, 152, 0.20), # Feedback Outro
)


def build_vocal_double_width_curve(
    total_samples: int = TOTAL_SAMPLES,
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    """Build a smooth per-sample stereo doubling width curve in [0, 1] across all 152 bars."""
    n = max(0, int(total_samples))
    if n == 0:
        return make_mono_buffer(0)

    curve = np.full(n, 0.22, dtype=np.float32)
    ramp_n = max(1, int(0.22 * float(sample_rate)))

    prev_val = VOCAL_DOUBLE_WIDTH_SECTIONS[0][2]
    for idx, (start_bar, end_bar, target_width) in enumerate(VOCAL_DOUBLE_WIDTH_SECTIONS):
        s0 = min(n, max(0, bar_to_sample(start_bar - 1)))
        s1 = min(n, max(s0, bar_to_sample(end_bar)))
        if s1 <= s0:
            prev_val = target_width
            continue
        curve[s0:s1] = np.float32(target_width)
        if idx > 0 and abs(target_width - prev_val) > 1e-4:
            r_len = min(ramp_n, s1 - s0)
            curve[s0 : s0 + r_len] = np.linspace(
                prev_val, target_width, r_len, dtype=np.float32
            )
        prev_val = target_width

    return np.clip(curve, 0.0, 1.0).astype(np.float32)


def load_lead_vocals_mono(
    vocal_path: Path = VOCAL_INPUT_PATH,
    total_samples: int = TOTAL_SAMPLES,
    sample_rate: int = SAMPLE_RATE,
) -> tuple[np.ndarray, bool]:
    """Load raw lead vocals resampled & padded/trimmed to exact total_samples.

    Returns ``(mono_float32, loaded_from_file)``. If ``vocal_path`` is missing,
    gracefully returns an all-zero buffer and ``False`` so fresh clones / CI never fail.
    """
    n = max(0, int(total_samples))
    path = Path(vocal_path)
    if not path.is_file():
        return make_mono_buffer(n), False

    _, mono, _ = load_audio_stereo_and_mono(path, sample_rate=sample_rate)
    out = make_mono_buffer(n)
    copy_len = min(n, mono.shape[0])
    if copy_len > 0:
        out[:copy_len] = mono[:copy_len].astype(np.float32)
        if mono.shape[0] > n:
            fade = min(n // 8, max(8, int(0.010 * float(sample_rate))))
            out[-fade:] *= np.linspace(1.0, 0.0, fade, dtype=np.float32)
    return out, True


def render_processed_lead_vocals(
    vocal_path: Path = VOCAL_INPUT_PATH,
    total_samples: int = TOTAL_SAMPLES,
    sample_rate: int = SAMPLE_RATE,
) -> tuple[np.ndarray, bool]:
    """Load and process lead_vocals through synth.process_metal_vocals.

    Returns ``(stereo_float32, loaded_from_file)``.
    """
    raw_mono, loaded = load_lead_vocals_mono(
        vocal_path=vocal_path,
        total_samples=total_samples,
        sample_rate=sample_rate,
    )
    if not loaded or float(np.max(np.abs(raw_mono))) < 1e-7:
        return make_stereo_buffer(total_samples), loaded

    width_curve = build_vocal_double_width_curve(
        total_samples=total_samples,
        sample_rate=sample_rate,
    )
    processed = process_metal_vocals(
        raw_mono,
        sr=sample_rate,
        bpm=float(BPM),
        double_width_curve=width_curve,
    )
    return processed.astype(np.float32), True
