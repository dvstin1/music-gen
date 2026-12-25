# SPDX-License-Identifier: CC-BY-SA-4.0
# Copyright 2026 Dustin Massop
"""Voronoi Prism patterns: procedural sample bank, Voronoi-warped IDM drums, bass, lead & voices."""
# pylint: disable=too-many-lines

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from groovebox import (
    IDMPolyrhythmEngine,
    ProbabilityFillGrid,
    StepEvent,
    VelocityRoundRobinVoice,
    VoronoiWarpSequencer,
    render_choke_group,
)
from synth import (
    FormantGrainMutator,
    GranularMicroDelay,
    bandpass_filter,
    exp_decay,
    highpass_filter,
    lowpass_filter,
    make_mono_buffer,
    make_stereo_buffer,
    mix_into,
    morphing_synth_voice,
    parallel_drum_glue,
    slice_and_reverse,
    soft_clip,
    stereo_width_sculpt,
    synth_fm_bass,
    synth_kalimba_tine,
    synth_opl_fm_bell,
    synth_pulse_duty_lead,
    synth_sub_bass,
    synth_supersaw_pad,
    synth_vocal_pad_choir,
    synth_wood_xylophone,
    to_stereo,
    transient_shaper,
    voice_mutation_filter,
)
from tracks.voronoi_prism.config import (
    BASS_ROOTS_A,
    BASS_ROOTS_B,
    CHORD_VOICINGS_A,
    CHORD_VOICINGS_B,
    SAMPLE_RATE,
    SAMPLES_PER_BAR,
    VORONOI_BLEND_BREAKDOWN,
    VORONOI_BLEND_FRACTURE,
    VORONOI_BLEND_GROOVE,
    VORONOI_NUM_SITES,
    VORONOI_SEED,
    freq_of,
    step_duration_s,
    step_to_sample,
)


# ---------------------------------------------------------------------------
# 1. Deterministic Self-Synthesized Procedural Sample Bank
# ---------------------------------------------------------------------------


def _synth_membrane_thud(  # pylint: disable=too-many-arguments,too-many-locals
    *,
    duration: float = 0.24,
    start_hz: float = 172.0,
    end_hz: float = 43.0,
    sweep_ms: float = 28.0,
    drive: float = 2.3,
    click_gain: float = 0.24,
    seed: int = 9811,
) -> np.ndarray:
    """Tight procedural IDM membrane thud kick with punchy beater transient."""
    n = max(128, int(round(duration * SAMPLE_RATE)))
    t = np.arange(n, dtype=np.float64) / float(SAMPLE_RATE)
    tau = max(0.004, sweep_ms * 0.001)
    freq = end_hz + (start_hz - end_hz) * np.exp(-t / tau)
    phase = 2.0 * np.pi * np.cumsum(freq / float(SAMPLE_RATE))
    body = np.sin(phase) * exp_decay(n, tau_s=duration * 0.42, sample_rate=SAMPLE_RATE)

    rng = np.random.default_rng(seed)
    click_noise = rng.standard_normal(n).astype(np.float32)
    click_bp = bandpass_filter(click_noise, 1800.0, 6200.0, order=2, sample_rate=SAMPLE_RATE)
    click = click_bp * exp_decay(n, tau_s=0.0045, sample_rate=SAMPLE_RATE) * np.float32(click_gain)

    raw = (body.astype(np.float32) * np.float32(0.95) + click).astype(np.float32)
    # Keep sub tail ultra-clean while saturating attack punch gently
    sub = lowpass_filter(raw, 110.0, order=3, sample_rate=SAMPLE_RATE)
    hi = highpass_filter(raw, 110.0, order=2, sample_rate=SAMPLE_RATE)
    out = sub * np.float32(0.92) + soft_clip(hi, drive=drive) * np.float32(0.75)
    fade = min(n // 8, int(0.008 * SAMPLE_RATE))
    if fade > 1:
        out[-fade:] *= np.linspace(1.0, 0.0, fade, dtype=np.float32)
    peak = float(np.max(np.abs(out)))
    if peak > 1e-6:
        out = (out / np.float32(peak) * np.float32(0.94)).astype(np.float32)
    return out


def _synth_fm_metallic_click(
    *,
    carrier_hz: float = 920.0,
    mod_ratio: float = 2.73,
    mod_index: float = 6.5,
    duration: float = 0.048,
    seed: int = 9812,
) -> np.ndarray:
    """Inharmonic 2-op FM metallic click / micro-rim transient."""
    n = max(64, int(round(duration * SAMPLE_RATE)))
    t = np.arange(n, dtype=np.float64) / float(SAMPLE_RATE)
    mod_env = np.exp(-t / max(0.003, duration * 0.24))
    amp_env = np.exp(-t / max(0.004, duration * 0.30))
    mod = np.sin(2.0 * np.pi * carrier_hz * mod_ratio * t) * (mod_index * mod_env)
    sig = np.sin(2.0 * np.pi * carrier_hz * t + mod) * amp_env

    rng = np.random.default_rng(seed)
    snap = rng.standard_normal(n) * np.exp(-t / 0.0022) * 0.28
    out = highpass_filter(
        (sig + snap).astype(np.float32), cutoff_hz=420.0, order=2, sample_rate=SAMPLE_RATE
    )
    out = soft_clip(out, drive=1.45)
    peak = float(np.max(np.abs(out)))
    if peak > 1e-6:
        out = (out / np.float32(peak) * np.float32(0.88)).astype(np.float32)
    return out


def _synth_filtered_noise_burst(  # pylint: disable=too-many-arguments,too-many-locals
    *,
    duration: float = 0.13,
    low_hz: float = 1600.0,
    high_hz: float = 9500.0,
    tone_hz: Optional[float] = 228.0,
    decay_s: float = 0.036,
    seed: int = 9813,
) -> np.ndarray:
    """Crisp IDM filtered noise burst snare-snap or high-passed micro-hat."""
    n = max(64, int(round(duration * SAMPLE_RATE)))
    rng = np.random.default_rng(seed)
    noise = rng.standard_normal(n).astype(np.float32)
    filt = bandpass_filter(noise, low_hz, high_hz, order=2, sample_rate=SAMPLE_RATE)
    env = exp_decay(n, tau_s=decay_s, sample_rate=SAMPLE_RATE)
    out = filt * env

    if tone_hz is not None and tone_hz > 60.0:
        t = np.arange(n, dtype=np.float64) / float(SAMPLE_RATE)
        f_env = tone_hz * (1.0 + 0.48 * np.exp(-t / 0.011))
        body = np.sin(2.0 * np.pi * np.cumsum(f_env / float(SAMPLE_RATE)))
        body_env = np.exp(-t / max(0.014, decay_s * 0.72))
        out = out * np.float32(0.82) + (body * body_env).astype(np.float32) * np.float32(0.68)

    out = soft_clip(out, drive=1.65)
    peak = float(np.max(np.abs(out)))
    if peak > 1e-6:
        out = (out / np.float32(peak) * np.float32(0.90)).astype(np.float32)
    return out


def _synth_granular_micro_slice(
    source: np.ndarray,
    *,
    duration: float = 0.075,
    reverse: bool = True,
    seed: int = 9814,
) -> np.ndarray:
    """Build a Hann-windowed granular percussion micro-slice from synthesized transients."""
    n = max(128, int(round(duration * SAMPLE_RATE)))
    pad = make_stereo_buffer(max(n * 2, source.shape[0] + n))
    mix_into(pad, source, 0, gain=1.0)
    gran = GranularMicroDelay(
        grain_min_ms=16.0,
        grain_max_ms=42.0,
        density=32.0,
        delay_min_ms=10.0,
        delay_max_ms=65.0,
        pitch_ratios=(0.75, 1.0, 1.5, 2.0),
        stereo_drift=0.68,
        feedback=0.14,
        mix=0.90,
        highpass_hz=680.0,
        lowpass_hz=11500.0,
        seed=seed,
    )
    wet = gran.process(pad, wet_only=True)[:n]
    if reverse:
        wet = wet[::-1].copy()
    win = (0.5 * (1.0 - np.cos(2.0 * np.pi * np.arange(n) / float(n)))).astype(np.float32)
    out = (wet * win[:, np.newaxis]).astype(np.float32)
    peak = float(np.max(np.abs(out)))
    if peak > 1e-6:
        out = (out / np.float32(peak) * np.float32(0.82)).astype(np.float32)
    return out


@dataclass(frozen=True)
class VoronoiSampleBank:  # pylint: disable=too-many-instance-attributes
    """Deterministic procedural sample bank synthesized once at track init."""

    kick_deep: np.ndarray
    kick_ghost: np.ndarray
    snare_snap: np.ndarray
    snare_ghost: np.ndarray
    hat_closed: np.ndarray
    hat_open: np.ndarray
    fm_click_hi: np.ndarray
    fm_click_mid: np.ndarray
    fm_rim: np.ndarray
    wood_e4: np.ndarray
    wood_b4: np.ndarray
    kalimba_g4: np.ndarray
    kalimba_f5: np.ndarray
    noise_tick: np.ndarray
    grain_slice_a: np.ndarray
    grain_slice_b: np.ndarray


def build_voronoi_sample_bank(seed: int = 9811) -> VoronoiSampleBank:  # pylint: disable=too-many-locals
    """Deterministically synthesize the complete procedural IDM drum & percussion sample bank."""
    kick_deep = _synth_membrane_thud(
        duration=0.25, start_hz=175.0, end_hz=42.5, sweep_ms=26.0, drive=2.4, seed=seed
    )
    kick_ghost = _synth_membrane_thud(
        duration=0.14, start_hz=140.0, end_hz=50.0, sweep_ms=20.0, drive=1.7,
        click_gain=0.16, seed=seed + 1,
    )
    snare_snap = _synth_filtered_noise_burst(
        duration=0.15, low_hz=1350.0, high_hz=9200.0, tone_hz=232.0, decay_s=0.044, seed=seed + 2
    )
    snare_ghost = _synth_filtered_noise_burst(
        duration=0.075, low_hz=1850.0, high_hz=8600.0, tone_hz=268.0, decay_s=0.022, seed=seed + 3
    )
    hat_closed = _synth_filtered_noise_burst(
        duration=0.045, low_hz=6400.0, high_hz=15500.0, tone_hz=None, decay_s=0.012, seed=seed + 4
    )
    hat_open = _synth_filtered_noise_burst(
        duration=0.18, low_hz=5800.0, high_hz=15200.0, tone_hz=None, decay_s=0.068, seed=seed + 5
    )
    fm_click_hi = _synth_fm_metallic_click(
        carrier_hz=1480.0, mod_ratio=3.14, mod_index=7.2, duration=0.036, seed=seed + 6
    )
    fm_click_mid = _synth_fm_metallic_click(
        carrier_hz=680.0, mod_ratio=2.41, mod_index=5.4, duration=0.052, seed=seed + 7
    )
    fm_rim = _synth_fm_metallic_click(
        carrier_hz=960.0, mod_ratio=1.73, mod_index=4.2, duration=0.046, seed=seed + 8
    )
    wood_e4 = synth_wood_xylophone(
        freq_of("E4"), duration=0.13, velocity=0.92, mallet_hardness=0.76, decay_s=0.038,
        seed=seed + 9,
    )
    wood_b4 = synth_wood_xylophone(
        freq_of("B4"), duration=0.12, velocity=0.88, mallet_hardness=0.80, decay_s=0.034,
        seed=seed + 10,
    )
    kalimba_g4 = synth_kalimba_tine(
        freq_of("G4"), duration=0.28, velocity=0.86, brightness=0.68, body_resonance=0.38,
        thumb_buzz=0.30, seed=seed + 11,
    )
    kalimba_f5 = synth_kalimba_tine(
        freq_of("F#5"), duration=0.24, velocity=0.82, brightness=0.74, body_resonance=0.34,
        thumb_buzz=0.28, seed=seed + 12,
    )
    noise_tick = _synth_filtered_noise_burst(
        duration=0.028, low_hz=3800.0, high_hz=12400.0, tone_hz=None, decay_s=0.008, seed=seed + 13
    )
    grain_slice_a = _synth_granular_micro_slice(
        fm_click_hi, duration=0.072, reverse=True, seed=seed + 14
    )
    grain_slice_b = _synth_granular_micro_slice(
        kalimba_f5, duration=0.088, reverse=False, seed=seed + 15
    )

    return VoronoiSampleBank(
        kick_deep=kick_deep,
        kick_ghost=kick_ghost,
        snare_snap=snare_snap,
        snare_ghost=snare_ghost,
        hat_closed=hat_closed,
        hat_open=hat_open,
        fm_click_hi=fm_click_hi,
        fm_click_mid=fm_click_mid,
        fm_rim=fm_rim,
        wood_e4=wood_e4,
        wood_b4=wood_b4,
        kalimba_g4=kalimba_g4,
        kalimba_f5=kalimba_f5,
        noise_tick=noise_tick,
        grain_slice_a=grain_slice_a,
        grain_slice_b=grain_slice_b,
    )


# ---------------------------------------------------------------------------
# 2. Drum & Percussion Patterns (Busy Hybrid IDM + Voronoi Time-Warp)
# ---------------------------------------------------------------------------


def _build_rr_voices(bank: VoronoiSampleBank, seed: int) -> dict[str, VelocityRoundRobinVoice]:
    """Wrap procedural sample bank entries in deterministic VelocityRoundRobinVoice players."""
    return {
        "kick": VelocityRoundRobinVoice(
            bank.kick_deep, layers=3, pitch_cents=4.0, lpf_min_hz=7200.0, lpf_max_hz=16500.0,
            transient_snap=0.18, seed=seed + 1,
        ),
        "kick_g": VelocityRoundRobinVoice(
            bank.kick_ghost, layers=4, pitch_cents=9.0, lpf_min_hz=4500.0, lpf_max_hz=13500.0,
            transient_snap=0.22, seed=seed + 2,
        ),
        "snare": VelocityRoundRobinVoice(
            bank.snare_snap, layers=4, pitch_cents=12.0, lpf_min_hz=6800.0, lpf_max_hz=16000.0,
            transient_snap=0.30, seed=seed + 3,
        ),
        "snare_g": VelocityRoundRobinVoice(
            bank.snare_ghost, layers=4, pitch_cents=18.0, lpf_min_hz=4200.0, lpf_max_hz=13000.0,
            transient_snap=0.26, seed=seed + 4,
        ),
        "hat_c": VelocityRoundRobinVoice(
            bank.hat_closed, layers=5, pitch_cents=16.0, lpf_min_hz=8500.0, lpf_max_hz=17500.0,
            transient_snap=0.24, seed=seed + 5,
        ),
        "hat_o": VelocityRoundRobinVoice(
            bank.hat_open, layers=3, pitch_cents=10.0, lpf_min_hz=8200.0, lpf_max_hz=17000.0,
            transient_snap=0.20, seed=seed + 6,
        ),
        "fm_hi": VelocityRoundRobinVoice(
            bank.fm_click_hi, layers=4, pitch_cents=22.0, lpf_min_hz=5500.0, lpf_max_hz=17000.0,
            transient_snap=0.30, seed=seed + 7,
        ),
        "fm_mid": VelocityRoundRobinVoice(
            bank.fm_click_mid, layers=4, pitch_cents=20.0, lpf_min_hz=3600.0, lpf_max_hz=14000.0,
            transient_snap=0.28, seed=seed + 8,
        ),
        "rim": VelocityRoundRobinVoice(
            bank.fm_rim, layers=4, pitch_cents=15.0, lpf_min_hz=5000.0, lpf_max_hz=15500.0,
            transient_snap=0.26, seed=seed + 9,
        ),
        "wood_lo": VelocityRoundRobinVoice(
            bank.wood_e4, layers=4, pitch_cents=14.0, lpf_min_hz=4800.0, lpf_max_hz=15000.0,
            transient_snap=0.22, seed=seed + 10,
        ),
        "wood_hi": VelocityRoundRobinVoice(
            bank.wood_b4, layers=4, pitch_cents=14.0, lpf_min_hz=5400.0, lpf_max_hz=15500.0,
            transient_snap=0.22, seed=seed + 11,
        ),
        "kal_lo": VelocityRoundRobinVoice(
            bank.kalimba_g4, layers=3, pitch_cents=10.0, lpf_min_hz=4500.0, lpf_max_hz=14500.0,
            transient_snap=0.16, seed=seed + 12,
        ),
        "kal_hi": VelocityRoundRobinVoice(
            bank.kalimba_f5, layers=3, pitch_cents=10.0, lpf_min_hz=5200.0, lpf_max_hz=15500.0,
            transient_snap=0.16, seed=seed + 13,
        ),
        "tick": VelocityRoundRobinVoice(
            bank.noise_tick, layers=5, pitch_cents=24.0, lpf_min_hz=6200.0, lpf_max_hz=17200.0,
            transient_snap=0.28, seed=seed + 14,
        ),
    }


def render_drums_loop(  # pylint: disable=too-many-arguments,too-many-locals,too-many-statements,too-many-branches
    bank: VoronoiSampleBank,
    bars: int = 4,
    *,
    mode: str = "dense_a",
    seed: int = 9821,
) -> tuple[np.ndarray, np.ndarray]:
    """Render a multi-layered Voronoi-warped hybrid IDM drum loop + kick sidechain trigger.

    Modes: ``"intro"``, ``"dense_a"``, ``"fracture"``, ``"peak_b"``, ``"breakdown"``, ``"outro"``.
    Returns ``(drums_stereo, sidechain_trigger_stereo)``.
    """
    n_bars = max(1, int(bars))
    total_samples = n_bars * SAMPLES_PER_BAR
    rr = _build_rr_voices(bank, seed=seed)

    blend_map = {
        "intro": VORONOI_BLEND_BREAKDOWN,
        "dense_a": VORONOI_BLEND_GROOVE,
        "fracture": VORONOI_BLEND_FRACTURE,
        "peak_b": 0.36,
        "breakdown": VORONOI_BLEND_BREAKDOWN,
        "outro": 0.30,
    }
    blend = blend_map.get(mode, VORONOI_BLEND_GROOVE)

    warp_seq = VoronoiWarpSequencer(
        SAMPLES_PER_BAR,
        num_sites=VORONOI_NUM_SITES,
        blend=blend,
        warp_strength_ms=13.5 if mode != "fracture" else 16.5,
        dimensions=2,
        seed=VORONOI_SEED + (seed % 37),
        sample_rate=SAMPLE_RATE,
    )

    drums = make_stereo_buffer(total_samples)
    sc_trig = make_stereo_buffer(total_samples)

    # 1) Core recognizable IDM kick & snare pocket (Voronoi-warped with anchored downbeats)
    if mode == "intro":
        kick_steps = [
            StepEvent(0, "kick", velocity=0.78, condition="1:2"),
            StepEvent(10, "kick_g", velocity=0.52, prob=0.80, condition="2:2"),
        ]
        snare_steps = [
            StepEvent(4, "rim", velocity=0.62, pan=-0.12),
            StepEvent(12, "snare_g", velocity=0.58, pan=0.10, condition="2:2"),
        ]
    elif mode == "breakdown":
        kick_steps = [
            StepEvent(0, "kick", velocity=0.82),
            StepEvent(7, "kick_g", velocity=0.48, prob=0.75),
            StepEvent(11, "kick_g", velocity=0.54, condition="2:2"),
        ]
        snare_steps = [
            StepEvent(8, "snare", velocity=0.72, pan=0.04),
            StepEvent(14, "rim", velocity=0.56, pan=-0.18, ratchet=2, condition="4:4"),
        ]
    elif mode == "fracture":
        kick_steps = [
            StepEvent(0, "kick", velocity=0.96),
            StepEvent(3, "kick_g", velocity=0.66, prob=0.85),
            StepEvent(6, "kick", velocity=0.86, condition="1:2"),
            StepEvent(9, "kick_g", velocity=0.72, condition="2:2"),
            StepEvent(10, "kick", velocity=0.90),
            StepEvent(14, "kick_g", velocity=0.68, ratchet=2, condition="4:4"),
        ]
        snare_steps = [
            StepEvent(4, "snare", velocity=0.92, pan=-0.04),
            StepEvent(7, "snare_g", velocity=0.56, pan=0.16, prob=0.85),
            StepEvent(12, "snare", velocity=0.95, pan=0.05),
            StepEvent(13, "snare_g", velocity=0.58, pan=-0.18, ratchet=2, condition="2:2"),
            StepEvent(15, "snare_g", velocity=0.64, pan=0.22, ratchet=3, condition="4:4"),
        ]
    elif mode == "peak_b":
        kick_steps = [
            StepEvent(0, "kick", velocity=1.00),
            StepEvent(3, "kick_g", velocity=0.66, prob=0.88),
            StepEvent(6, "kick", velocity=0.84, condition="2:2"),
            StepEvent(10, "kick", velocity=0.94),
            StepEvent(11, "kick_g", velocity=0.62, condition="1:2"),
            StepEvent(14, "kick_g", velocity=0.74, condition="4:4"),
        ]
        snare_steps = [
            StepEvent(4, "snare", velocity=0.96, pan=-0.03),
            StepEvent(7, "snare_g", velocity=0.58, pan=0.14),
            StepEvent(9, "snare_g", velocity=0.52, pan=-0.16, prob=0.84),
            StepEvent(12, "snare", velocity=0.98, pan=0.04),
            StepEvent(14, "snare_g", velocity=0.60, pan=-0.20, ratchet=2, condition="2:2"),
            StepEvent(15, "snare_g", velocity=0.68, pan=0.18, ratchet=3, condition="4:4"),
        ]
    elif mode == "outro":
        kick_steps = [
            StepEvent(0, "kick", velocity=0.86),
            StepEvent(10, "kick_g", velocity=0.64, condition="1:2"),
        ]
        snare_steps = [
            StepEvent(4, "snare", velocity=0.76, pan=-0.04),
            StepEvent(12, "rim", velocity=0.64, pan=0.08),
        ]
    else:  # dense_a
        kick_steps = [
            StepEvent(0, "kick", velocity=0.96),
            StepEvent(3, "kick_g", velocity=0.58, prob=0.82),
            StepEvent(10, "kick", velocity=0.92),
            StepEvent(13, "kick_g", velocity=0.64, condition="2:2"),
        ]
        snare_steps = [
            StepEvent(4, "snare", velocity=0.92, pan=-0.04),
            StepEvent(7, "snare_g", velocity=0.54, pan=0.16, prob=0.85),
            StepEvent(12, "snare", velocity=0.94, pan=0.04),
            StepEvent(15, "snare_g", velocity=0.62, pan=-0.18, ratchet=2, condition="4:4"),
        ]

    def _voice_dispatch(name: str, *, velocity: float = 1.0, duration: float = 0.1) -> np.ndarray:
        _ = duration
        if name == "grain_a":
            return bank.grain_slice_a * np.float32(velocity)
        if name == "grain_b":
            return bank.grain_slice_b * np.float32(velocity)
        return rr[name].hit(velocity=velocity)

    fill_bars = {n_bars - 1} if n_bars >= 4 else set()
    kick_buf = warp_seq.render_warped_pattern(
        kick_steps,
        bars=n_bars,
        steps_per_bar=16,
        voice_fn=_voice_dispatch,
        fill_bars=fill_bars,
        anchor_downbeats=True,
        seed_offset=11,
    )
    snare_buf = warp_seq.render_warped_pattern(
        snare_steps,
        bars=n_bars,
        steps_per_bar=16,
        voice_fn=_voice_dispatch,
        fill_bars=fill_bars,
        anchor_downbeats=False,
        seed_offset=23,
    )
    drums += kick_buf * np.float32(0.98) + snare_buf * np.float32(0.86)
    sc_trig += kick_buf * np.float32(1.0) + snare_buf * np.float32(0.32)

    # 2) Choke-group open/closed hats & metallic ticks warped through Voronoi timing
    hat_choke_events: list[tuple[int, np.ndarray, float, float]] = []
    if mode in ("dense_a", "fracture", "peak_b"):
        hat_grid = list(range(16))
        warped_hats = warp_seq.warp_steps(
            hat_grid, bars=n_bars, steps_per_bar=16, anchor_downbeats=True
        )
        rng_h = np.random.default_rng(seed + 41)
        for wt in warped_hats:
            is_open = (wt.step in (2, 14) and wt.bar % 2 == 1) or (
                mode == "peak_b" and wt.step == 6 and wt.edge_proximity > 0.55
            )
            if mode == "dense_a" and wt.step % 2 == 1 and float(rng_h.random()) < 0.18:
                continue
            v_key = "hat_o" if is_open else ("tick" if wt.edge_proximity > 0.68 else "hat_c")
            vel = float(0.42 + 0.34 * wt.cutoff_norm + (0.14 if wt.step % 4 == 2 else 0.0))
            pan = float(np.clip(-0.34 + 0.68 * wt.warped_phase, -0.58, 0.58))
            hat_choke_events.append((wt.sample, rr[v_key].hit(velocity=vel), vel * 0.54, pan))
    else:
        sparse_steps = (0, 2, 4, 6, 8, 10, 12, 14) if mode != "intro" else (0, 4, 6, 10, 14)
        warped_hats = warp_seq.warp_steps(
            sparse_steps, bars=n_bars, steps_per_bar=16, anchor_downbeats=True
        )
        for wt in warped_hats:
            v_key = "hat_o" if wt.step == 14 and wt.bar % 2 == 1 else "hat_c"
            vel = float(0.36 + 0.28 * wt.cutoff_norm)
            pan = float(-0.24 if wt.step % 4 == 0 else 0.24)
            hat_choke_events.append((wt.sample, rr[v_key].hit(velocity=vel), vel * 0.44, pan))

    choked_hats = render_choke_group(
        hat_choke_events, total_samples=total_samples, choke_fade_ms=3.8, sample_rate=SAMPLE_RATE
    )
    drums += choked_hats * np.float32(0.84)

    # 3) IDMPolyrhythmEngine 5/8 & 7/8 interlocking wood/kalimba/FM-click/grain-slice cascades
    poly_engine = IDMPolyrhythmEngine(
        SAMPLES_PER_BAR,
        rush_ms=9.5,
        drag_ms=14.0,
        ratchet_prob=0.22 if mode in ("fracture", "peak_b") else 0.14,
        seed=seed + 101,
        sample_rate=SAMPLE_RATE,
    )
    poly_density = {
        "intro": (5, 2, 0.55),
        "dense_a": (5, 3, 0.86),
        "fracture": (7, 5, 0.92),
        "peak_b": (7, 5, 0.95),
        "breakdown": (5, 2, 0.64),
        "outro": (5, 2, 0.52),
    }.get(mode, (5, 3, 0.84))

    poly_5 = poly_engine.generate_polyrhythm_steps(
        n_bars,
        cycle_steps=poly_density[0],
        base_subdiv=16,
        pulses=poly_density[1],
        rotation=1,
        voice="wood_lo",
        base_velocity=0.72,
        prob=poly_density[2],
        ratchet_subdiv=32,
        pan_spread=0.56,
        seed_offset=17,
    )
    poly_7 = poly_engine.generate_polyrhythm_steps(
        n_bars,
        cycle_steps=7,
        base_subdiv=16,
        pulses=4 if mode in ("dense_a", "fracture", "peak_b") else 2,
        rotation=2,
        voice="fm_hi",
        base_velocity=0.66,
        prob=0.82 if mode in ("fracture", "peak_b") else 0.62,
        ratchet_subdiv=64,
        pan_spread=0.68,
        seed_offset=39,
    )

    poly_buf = make_stereo_buffer(total_samples)
    wood_cycle = ("wood_lo", "wood_hi", "kal_lo", "kal_hi", "rim")
    fm_cycle = ("fm_hi", "fm_mid", "grain_a", "grain_b", "tick")
    for idx, ev in enumerate(poly_5):
        v_name = wood_cycle[(idx + ev.step_in_cycle) % len(wood_cycle)]
        r_step = max(32, SAMPLES_PER_BAR // max(16, ev.ratchet_subdiv))
        for r_i in range(ev.ratchet_count):
            r_vel = ev.velocity * (1.0 - 0.38 * (r_i / float(max(1, ev.ratchet_count))))
            hit = _voice_dispatch(v_name, velocity=r_vel)
            mix_into(poly_buf, hit, ev.sample + r_i * r_step, gain=r_vel * 0.44, pan=ev.pan)

    for idx, ev in enumerate(poly_7):
        v_name = fm_cycle[(idx + ev.step_in_cycle) % len(fm_cycle)]
        r_step = max(32, SAMPLES_PER_BAR // max(32, ev.ratchet_subdiv))
        for r_i in range(ev.ratchet_count):
            r_vel = ev.velocity * (1.0 - 0.42 * (r_i / float(max(1, ev.ratchet_count))))
            hit = _voice_dispatch(v_name, velocity=r_vel)
            mix_into(poly_buf, hit, ev.sample + r_i * r_step, gain=r_vel * 0.36, pan=ev.pan)

    drums += poly_buf

    # 4) ProbabilityFillGrid conditional Euclidean fills & pre-turnaround pressure ramps
    if mode in ("dense_a", "fracture", "peak_b", "breakdown"):
        pfill = ProbabilityFillGrid(
            SAMPLES_PER_BAR,
            steps_per_bar=16,
            swing=0.52,
            jitter_ms=1.4,
            seed=seed + 207,
            sample_rate=SAMPLE_RATE,
        )
        grid_ev = pfill.build_bar_grid(
            hat_pulses=9 if mode == "breakdown" else 11,
            snare_pulses=5,
            hat_note="tick",
            snare_note="snare_g",
            ramp_beats=1.5 if mode != "fracture" else 2.0,
            fill_condition="fill",
        )
        fill_buf = warp_seq.render_warped_pattern(
            grid_ev,
            bars=n_bars,
            steps_per_bar=16,
            voice_fn=_voice_dispatch,
            fill_bars=fill_bars,
            anchor_downbeats=True,
            blend=blend * 0.85,
            seed_offset=91,
        )
        drums += fill_buf * np.float32(0.42 if mode != "breakdown" else 0.32)

    # 5) Subtle granular percussion scatter + fracture micro-reverses on final bar
    if mode in ("fracture", "peak_b"):
        gran_perc = GranularMicroDelay(
            grain_min_ms=22.0,
            grain_max_ms=58.0,
            density=20.0,
            delay_min_ms=28.0,
            delay_max_ms=180.0,
            pitch_ratios=(0.5, 1.0, 1.5, 2.0),
            stereo_drift=0.72,
            feedback=0.18,
            mix=0.22,
            highpass_hz=920.0,
            lowpass_hz=11800.0,
            seed=seed + 313,
        )
        drums = drums + gran_perc.process(poly_buf, wet_only=True) * np.float32(0.28)

        # Slice-and-reverse final half-bar micro-cut in fracture mode
        if mode == "fracture" and n_bars >= 2:
            bar_last = drums[-SAMPLES_PER_BAR:].copy()
            sliced = slice_and_reverse(
                bar_last, slices=16, reverse_indices=(11, 13, 15), fade_ms=3.5
            )
            drums[-SAMPLES_PER_BAR:] = (
                bar_last * np.float32(0.32) + sliced * np.float32(0.68)
            ).astype(np.float32)

    # 6) Punchy transient shaping + New York parallel drum glue
    drums = transient_shaper(
        drums, attack_boost=0.32, sustain_cut=0.18, fast_ms=2.8, slow_ms=32.0
    )
    drums = parallel_drum_glue(
        drums, threshold_db=-17.5, ratio=4.2, wet=0.30, attack_ms=4.5, release_ms=58.0
    )
    # Keep drum low-end centered (< 120 Hz mono) while letting metallic clicks dance wide
    drums = stereo_width_sculpt(drums, sub_mono_hz=120.0, mid_width=1.10, high_width=1.28)
    return drums.astype(np.float32), sc_trig.astype(np.float32)


# ---------------------------------------------------------------------------
# 3. Bass Layer: Strictly Mono < 120 Hz Sub + Voronoi-Modulated FM Mid-Bass
# ---------------------------------------------------------------------------


def render_bass_loop(  # pylint: disable=too-many-locals
    bars: int = 4,
    *,
    progression: str = "A",
    mode: str = "groove",
    seed: int = 9841,
) -> np.ndarray:
    """Render clean mono < 120 Hz sub-bass + stereo-textured FM mid-bass with Voronoi warp."""
    n_bars = max(1, int(bars))
    total_samples = n_bars * SAMPLES_PER_BAR
    roots = BASS_ROOTS_B if progression.upper() == "B" else BASS_ROOTS_A

    sub_buf = make_mono_buffer(total_samples)
    mid_buf = make_stereo_buffer(total_samples)

    warp_seq = VoronoiWarpSequencer(
        SAMPLES_PER_BAR,
        num_sites=VORONOI_NUM_SITES,
        blend=VORONOI_BLEND_GROOVE if mode != "fracture" else VORONOI_BLEND_FRACTURE,
        warp_strength_ms=11.0,
        dimensions=2,
        seed=VORONOI_SEED + 50,
        sample_rate=SAMPLE_RATE,
    )

    if mode == "intro":
        step_pattern = ((0, 6.0, 0.78, 0), (10, 4.0, 0.62, 7))
    elif mode == "breakdown":
        step_pattern = ((0, 8.0, 0.72, 0), (8, 6.0, 0.60, 0))
    elif mode == "peak":
        step_pattern = (
            (0, 3.0, 1.00, 0),
            (3, 2.5, 0.76, 12),
            (6, 3.0, 0.88, 7),
            (10, 3.5, 0.96, 0),
            (14, 1.8, 0.78, 10),
        )
    elif mode == "fracture":
        step_pattern = (
            (0, 2.8, 0.94, 0),
            (4, 2.2, 0.72, 12),
            (7, 2.4, 0.82, 7),
            (10, 3.2, 0.92, 0),
            (14, 1.6, 0.74, 5),
        )
    else:  # groove
        step_pattern = (
            (0, 3.5, 0.96, 0),
            (6, 3.0, 0.82, 7),
            (10, 3.5, 0.94, 0),
            (14, 1.8, 0.72, 12),
        )

    steps_only = [s[0] for s in step_pattern]
    warped = warp_seq.warp_steps(steps_only, bars=n_bars, steps_per_bar=16, anchor_downbeats=True)
    n_pat = len(step_pattern)

    for b_idx in range(n_bars):
        root_hz = freq_of(roots[b_idx % len(roots)])
        for p_idx, (st, dur_st, vel, mid_semi) in enumerate(step_pattern):
            wt = warped[b_idx * n_pat + p_idx]
            dur_s = max(0.06, step_duration_s(dur_st * float(np.clip(wt.gate_scale, 0.68, 1.15))))
            # Strictly mono clean sub fundamental (< 115 Hz)
            sub_note = synth_sub_bass(
                root_hz,
                duration=dur_s,
                attack_s=0.005,
                punch_start_hz=root_hz * 1.85 if st == 0 else None,
                punch_ms=20.0,
                sample_rate=SAMPLE_RATE,
            )
            mix_into(sub_buf, sub_note, wt.sample, gain=vel * 0.92)

            # FM mid-bass texture strictly above 125 Hz with Voronoi cutoff/mod variation
            if mode != "breakdown" or st == 0:
                mid_hz = root_hz * 2.0 * (2.0 ** (mid_semi / 12.0))
                cutoff = 900.0 + 2600.0 * wt.cutoff_norm
                fm_note = synth_fm_bass(
                    mid_hz,
                    duration=dur_s * 0.92,
                    mod_ratio=1.0 if p_idx % 2 == 0 else 2.0,
                    mod_index=2.6 + 2.2 * wt.edge_proximity,
                    mod_decay_s=0.042 + 0.03 * wt.gate_scale,
                    cutoff_hz=cutoff,
                    sub_mix=0.0,
                    velocity=vel,
                    seed=seed + b_idx * 17 + p_idx,
                    sample_rate=SAMPLE_RATE,
                )
                pan = float(np.clip((wt.warped_phase - 0.5) * 0.45, -0.32, 0.32))
                mix_into(mid_buf, fm_note, wt.sample, gain=vel * 0.54, pan=pan)

    # Enforce strictly clean mono < 115 Hz sub & > 145 Hz post-clip FM mid-bass separation
    sub_clean = lowpass_filter(sub_buf, cutoff_hz=115.0, order=4, sample_rate=SAMPLE_RATE)
    sub_stereo = np.stack((sub_clean, sub_clean), axis=1).astype(np.float32)

    mid_hp = highpass_filter(mid_buf, cutoff_hz=135.0, order=3, sample_rate=SAMPLE_RATE)
    mid_hp = soft_clip(mid_hp * np.float32(1.15), drive=1.55)
    mid_hp = highpass_filter(mid_hp, cutoff_hz=145.0, order=4, sample_rate=SAMPLE_RATE)
    mid_hp = stereo_width_sculpt(mid_hp, sub_mono_hz=145.0, mid_width=1.22, high_width=1.36)

    combined = (sub_stereo * np.float32(0.84) + mid_hp * np.float32(0.52)).astype(np.float32)
    combined = stereo_width_sculpt(combined, sub_mono_hz=135.0, mid_width=1.0, high_width=1.0)
    return combined


# ---------------------------------------------------------------------------
# 4. Primary IDM Lead (Pulse-Duty + Morphing Synth Voice + Voronoi Warp)
# ---------------------------------------------------------------------------

# 4-bar E Dorian melodic motifs (bars 0..3): (bar, step, note_name, dur_steps, vel, voice_type)
LEAD_MOTIF_A: tuple[tuple[int, int, str, float, float, str], ...] = (
    (0, 0, "E5", 2.0, 0.90, "pulse"),
    (0, 3, "G5", 1.5, 0.78, "pulse"),
    (0, 6, "F#5", 2.0, 0.84, "pulse"),
    (0, 10, "D5", 2.5, 0.88, "morph"),
    (0, 14, "B4", 1.5, 0.74, "pulse"),
    (1, 0, "D5", 2.0, 0.86, "pulse"),
    (1, 4, "F#5", 2.5, 0.92, "morph"),
    (1, 8, "G5", 1.5, 0.80, "pulse"),
    (1, 11, "A5", 2.0, 0.88, "pulse"),
    (1, 14, "F#5", 1.5, 0.72, "pulse"),
    (2, 0, "E5", 2.0, 0.88, "pulse"),
    (2, 3, "C5", 1.5, 0.76, "pulse"),
    (2, 6, "B4", 2.0, 0.84, "morph"),
    (2, 10, "G4", 2.0, 0.82, "pulse"),
    (2, 13, "A4", 2.0, 0.80, "pulse"),
    (3, 0, "B4", 2.5, 0.90, "morph"),
    (3, 4, "D5", 1.5, 0.82, "pulse"),
    (3, 7, "F#5", 2.0, 0.86, "pulse"),
    (3, 10, "E5", 3.0, 0.92, "pulse"),
)

LEAD_MOTIF_B: tuple[tuple[int, int, str, float, float, str], ...] = (
    (0, 0, "G5", 2.0, 0.94, "morph"),
    (0, 3, "E5", 1.5, 0.82, "pulse"),
    (0, 6, "B5", 2.0, 0.92, "pulse"),
    (0, 9, "A5", 1.5, 0.84, "pulse"),
    (0, 12, "G5", 2.0, 0.88, "morph"),
    (1, 0, "A5", 2.0, 0.94, "pulse"),
    (1, 3, "G5", 1.5, 0.82, "pulse"),
    (1, 6, "E5", 2.0, 0.86, "pulse"),
    (1, 10, "D5", 2.0, 0.88, "morph"),
    (1, 13, "E5", 2.0, 0.84, "pulse"),
    (2, 0, "F#5", 2.0, 0.92, "morph"),
    (2, 4, "A5", 1.5, 0.86, "pulse"),
    (2, 7, "C#6", 2.0, 0.90, "pulse"),
    (2, 10, "B5", 2.5, 0.92, "pulse"),
    (2, 14, "A5", 1.5, 0.80, "pulse"),
    (3, 0, "F#5", 2.5, 0.92, "morph"),
    (3, 4, "E5", 2.0, 0.86, "pulse"),
    (3, 8, "D5", 2.0, 0.84, "pulse"),
    (3, 11, "B4", 3.5, 0.90, "morph"),
)


def render_lead_loop(  # pylint: disable=too-many-locals
    bars: int = 4,
    *,
    variant: str = "A",
    mutate: bool = False,
    seed: int = 9861,
) -> np.ndarray:
    """Render dry-first Voronoi-warped IDM lead (pulse-duty + morphing voice)."""
    n_bars = max(1, int(bars))
    total_samples = n_bars * SAMPLES_PER_BAR
    buf = make_stereo_buffer(total_samples)
    motif = LEAD_MOTIF_B if variant.upper() == "B" else LEAD_MOTIF_A

    warp_seq = VoronoiWarpSequencer(
        SAMPLES_PER_BAR,
        num_sites=VORONOI_NUM_SITES,
        blend=0.30 if not mutate else 0.38,
        warp_strength_ms=10.5,
        dimensions=2,
        seed=VORONOI_SEED + 111,
        sample_rate=SAMPLE_RATE,
    )

    prev_freq: Optional[float] = None
    duty_cycle_seq = (0.25, 0.125, 0.50, 0.25)

    for b_idx in range(n_bars):
        bar_notes = [m for m in motif if m[0] == (b_idx % 4)]
        if not bar_notes:
            continue
        phases = [float(m[1]) / 16.0 for m in bar_notes]
        py = np.full(len(phases), ((b_idx * 0.23) + 0.17) % 1.0, dtype=np.float64)
        w_out = warp_seq.evaluate_phases(phases, phase_y=py)

        for n_i, (_, st, note_name, dur_st, vel, v_type) in enumerate(bar_notes):
            f_hz = freq_of(note_name)
            off_samp = int(w_out["timing_offset_samples"][n_i])
            if st == 0:
                off_samp = int(off_samp * 0.25)
            start_s = int(
                np.clip(
                    b_idx * SAMPLES_PER_BAR + step_to_sample(st) + off_samp,
                    0,
                    total_samples - 1,
                )
            )
            gate_s = float(w_out["gate_scale"][n_i])
            cut_n = float(w_out["cutoff_norm"][n_i])
            dur_s = max(0.055, step_duration_s(dur_st * float(np.clip(gate_s, 0.65, 1.18))))

            if v_type == "morph":
                clip = morphing_synth_voice(
                    f_hz,
                    duration=dur_s,
                    pitch_bend_st=-1.0 if (n_i % 2 == 0) else 0.5,
                    start_cutoff_hz=2600.0 + 2800.0 * cut_n,
                    end_cutoff_hz=920.0 + 700.0 * cut_n,
                    resonance_q=2.8,
                    end_drive=2.1,
                    end_bitcrush_bits=7,
                    end_decimate=2,
                    bitcrush_mix=0.26,
                    attack_s=0.005,
                    release_s=0.035,
                    seed=seed + b_idx * 31 + n_i,
                    sample_rate=SAMPLE_RATE,
                )
            else:
                d_start = duty_cycle_seq[(b_idx + n_i) % len(duty_cycle_seq)]
                d_end = duty_cycle_seq[(b_idx + n_i + 1) % len(duty_cycle_seq)]
                clip = synth_pulse_duty_lead(
                    f_hz,
                    duration=dur_s,
                    duty=d_start,
                    duty_end=d_end,
                    slide_from_freq=prev_freq if (n_i > 0 and n_i % 3 == 0) else None,
                    glide_ms=22.0,
                    vibrato_hz=5.6,
                    vibrato_depth=0.0045,
                    brightness_hz=4200.0 + 5800.0 * cut_n,
                    velocity=vel,
                    seed=seed + b_idx * 29 + n_i,
                    sample_rate=SAMPLE_RATE,
                )
            prev_freq = f_hz
            pan = float(np.clip((float(w_out["warped_phase"][n_i]) - 0.5) * 0.58, -0.42, 0.42))
            mix_into(buf, clip, start_s, gain=vel * 0.58, pan=pan)

    buf = highpass_filter(buf, cutoff_hz=185.0, order=2, sample_rate=SAMPLE_RATE)
    if mutate:
        buf = voice_mutation_filter(
            buf,
            samples_per_bar=SAMPLES_PER_BAR,
            cell_subdiv=8,
            mutation_prob=0.38,
            glide_semitones=(-5.0, -2.0, 2.0, 5.0, 7.0, 12.0),
            formant_states=("eh", "ee", "glass", "metal", "oo"),
            reverse_prob=0.26,
            glide_prob=0.40,
            stereo_split_hz=150.0,
            mix=0.52,
            seed=seed + 501,
        )
    return buf.astype(np.float32)


# ---------------------------------------------------------------------------
# 5. Counter-Voice & Mutated Vocaloid/Supersaw Harmonic Layer (`voices`)
# ---------------------------------------------------------------------------


def render_voices_loop(  # pylint: disable=too-many-locals
    bars: int = 4,
    *,
    progression: str = "A",
    mode: str = "counter",
    seed: int = 9881,
) -> np.ndarray:
    """Render OPL FM bell counter-voice + filtered supersaw/choir bed with FormantGrainMutator."""
    n_bars = max(1, int(bars))
    total_samples = n_bars * SAMPLES_PER_BAR
    prog = CHORD_VOICINGS_B if progression.upper() == "B" else CHORD_VOICINGS_A
    buf = make_stereo_buffer(total_samples)

    warp_seq = VoronoiWarpSequencer(
        SAMPLES_PER_BAR,
        num_sites=VORONOI_NUM_SITES,
        blend=0.34,
        warp_strength_ms=12.0,
        dimensions=2,
        seed=VORONOI_SEED + 211,
        sample_rate=SAMPLE_RATE,
    )

    bell_steps = (2, 5, 9, 12, 15) if mode != "breakdown" else (0, 6, 11)
    warped_bells = warp_seq.warp_steps(
        bell_steps, bars=n_bars, steps_per_bar=16, anchor_downbeats=False
    )
    n_bs = len(bell_steps)

    for b_idx in range(n_bars):
        _, chord_notes = prog[b_idx % len(prog)]
        chord_freqs = [freq_of(n) for n in chord_notes]
        bar_s0 = b_idx * SAMPLES_PER_BAR
        bar_dur = SAMPLES_PER_BAR / float(SAMPLE_RATE)

        # Filtered supersaw prism pad bed (warm, wide above 140 Hz)
        if mode in ("counter", "peak", "breakdown", "intro"):
            pad_peak_hz = 2600.0 if mode == "intro" else (4600.0 if mode == "peak" else 3400.0)
            pad_clip = synth_supersaw_pad(
                chord_freqs[1:],
                duration=bar_dur * 1.02,
                detune_cents=15.0,
                stereo_spread=0.84,
                start_cutoff_hz=520.0,
                peak_cutoff_hz=pad_peak_hz,
                end_cutoff_hz=1450.0,
                filter_attack_s=0.35,
                attack_s=0.14,
                release_s=0.22,
                sub_mix=0.0,
                velocity=0.68 if mode != "breakdown" else 0.78,
                seed=seed + b_idx * 13,
                sample_rate=SAMPLE_RATE,
            )
            mix_into(buf, pad_clip, bar_s0, gain=0.34 if mode != "breakdown" else 0.44)

        # Vocaloid-like choir formant layer in fracture / peak / breakdown
        if mode in ("fracture", "peak", "breakdown"):
            vowels = ("oo", "eh", "ee", "ah")
            v_a = vowels[b_idx % len(vowels)]
            v_b = vowels[(b_idx + 1) % len(vowels)]
            choir_freqs = [f * 2.0 for f in chord_freqs[1:4]]
            choir_clip = synth_vocal_pad_choir(
                choir_freqs,
                duration=bar_dur * 0.98,
                vowel=v_a,
                end_vowel=v_b,
                breathiness=0.18,
                vibrato_hz=5.2,
                vibrato_depth=0.005,
                detune_cents=9.0,
                formant_q=4.8,
                chorus_mix=0.45,
                attack_s=0.16,
                release_s=0.24,
                velocity=0.72,
                seed=seed + b_idx * 19 + 7,
                sample_rate=SAMPLE_RATE,
            )
            mix_into(buf, choir_clip, bar_s0, gain=0.42 if mode == "breakdown" else 0.30)

        # Sparkling OPL FM bell counter-melody hits
        for s_i in range(n_bs):
            wt = warped_bells[b_idx * n_bs + s_i]
            note_hz = chord_freqs[(b_idx + s_i + 1) % len(chord_freqs)] * 2.0
            if wt.edge_proximity > 0.65 and mode in ("fracture", "peak"):
                note_hz *= 2.0  # Occasional Voronoi-ridge octave hop
            bell_clip = synth_opl_fm_bell(
                note_hz,
                duration=max(0.14, step_duration_s(2.4 * wt.gate_scale)),
                mod_ratio=2.0 if s_i % 2 == 0 else 3.0,
                mod_index=3.4 + 2.0 * wt.cutoff_norm,
                mod_decay_s=0.055,
                feedback=0.16,
                brightness_hz=9800.0,
                velocity=0.74,
                seed=seed + b_idx * 37 + s_i,
                sample_rate=SAMPLE_RATE,
            )
            pan = float(
                np.clip(-0.55 + 1.10 * ((s_i % 2) * 0.7 + wt.warped_phase * 0.3), -0.68, 0.68)
            )
            mix_into(buf, bell_clip, wt.sample, gain=0.38 if mode != "intro" else 0.30, pan=pan)

    buf = highpass_filter(buf, cutoff_hz=145.0, order=2, sample_rate=SAMPLE_RATE)

    # Apply FormantGrainMutator for periodic vocaloid glides, formant hops & reverse swells
    mut_prob = {
        "intro": 0.20,
        "counter": 0.30,
        "fracture": 0.48,
        "peak": 0.36,
        "breakdown": 0.52,
    }.get(mode, 0.34)
    mutator = FormantGrainMutator(
        samples_per_bar=SAMPLES_PER_BAR,
        cell_subdiv=8 if mode != "breakdown" else 4,
        mutation_prob=mut_prob,
        glide_semitones=(-5.0, -2.0, 2.0, 5.0, 7.0, 12.0),
        formant_states=("oo", "eh", "ee", "glass", "metal", "ah"),
        reverse_prob=0.28 if mode in ("fracture", "breakdown") else 0.18,
        glide_prob=0.38,
        formant_q=4.4,
        stereo_split_hz=140.0,
        pan_spread=0.62,
        mix=0.60 if mode in ("fracture", "breakdown") else 0.44,
        seed=seed + 701,
        sample_rate=SAMPLE_RATE,
    )
    mutated = mutator.process(buf)
    mutated = stereo_width_sculpt(mutated, sub_mono_hz=135.0, mid_width=1.24, high_width=1.42)
    return mutated.astype(np.float32)


# ---------------------------------------------------------------------------
# 6. Prism FX Cloud Helper (Granular Scatter from Lead + Voices)
# ---------------------------------------------------------------------------


def build_prism_fx_clouds(
    lead_stem: np.ndarray,
    voices_stem: np.ndarray,
    *,
    seed: int = 9901,
) -> np.ndarray:
    """Generate pitch-scattered stereo Voronoi prism grain clouds from lead + voices stems."""
    source = (
        to_stereo(lead_stem) * np.float32(0.55) + to_stereo(voices_stem) * np.float32(0.55)
    ).astype(np.float32)
    gran = GranularMicroDelay(
        grain_min_ms=26.0,
        grain_max_ms=82.0,
        density=19.0,
        delay_min_ms=42.0,
        delay_max_ms=290.0,
        pitch_ratios=(0.5, 1.0, 1.5, 2.0),
        pitch_weights=(0.14, 0.44, 0.24, 0.18),
        stereo_drift=0.78,
        drift_rate_hz=0.26,
        feedback=0.26,
        mix=0.78,
        highpass_hz=260.0,
        lowpass_hz=9600.0,
        seed=seed,
        sample_rate=SAMPLE_RATE,
    )
    clouds = gran.process(source, wet_only=True)
    clouds = stereo_width_sculpt(clouds, sub_mono_hz=140.0, mid_width=1.28, high_width=1.46)
    return clouds.astype(np.float32)


__all__ = [
    "LEAD_MOTIF_A",
    "LEAD_MOTIF_B",
    "VoronoiSampleBank",
    "build_prism_fx_clouds",
    "build_voronoi_sample_bank",
    "render_bass_loop",
    "render_drums_loop",
    "render_lead_loop",
    "render_voices_loop",
]
