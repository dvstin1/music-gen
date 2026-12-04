# SPDX-License-Identifier: CC-BY-SA-4.0
# Copyright 2026 Dustin Massop
"""When The SSH Drops organic Thrash/Groove Metal voices, riffs, double-kick drums & amp ambience."""
# pylint: disable=too-many-lines

from __future__ import annotations

import math
from typing import Sequence

import numpy as np

from groovebox import (
    ArticulationVoice,
    DoubleKickEngine,
    OddMeterSequencer,
    StepEvent,
    VelocityRoundRobinVoice,
    render_choke_group,
)
from synth import (
    acoustic_drum_kit_mix,
    amp_cab_sim,
    bandpass_filter,
    biquad_bandpass,
    bus_soft_clip,
    highpass_filter,
    lowpass_filter,
    make_mono_buffer,
    make_stereo_buffer,
    mix_into,
    multiband_split,
    parallel_drum_glue,
    soft_clip,
    stereo_reverb_swell,
    stereo_width_sculpt,
    synth_metal_guitar,
    transient_shaper,
)
from tracks.when_the_ssh_drops.config import (
    HARMONY_TRACK,
    SAMPLE_RATE,
    SAMPLES_PER_BAR,
    SAMPLES_PER_BEAT,
    freq_of,
    midi_to_freq,
    note_to_midi,
    step_duration_s,
    step_to_sample,
)

# ---------------------------------------------------------------------------
# 1. Pure Acoustic Metal Drum Voices (Zero Electronic Percussion)
# ---------------------------------------------------------------------------


def synth_metal_kick(
    duration: float = 0.22,
    beater_click: float = 1.0,
    seed: int = 8101,
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    """Acoustic metal kick drum: tight 56 Hz maple shell thump + sharp 3.8 kHz beater click."""
    n = max(16, int(round(duration * sample_rate)))
    t = np.arange(n, dtype=np.float64) / float(sample_rate)
    rng = np.random.default_rng(seed)

    # Fast batter-head tension drop (185 Hz -> 56 Hz in ~16 ms) for punchy metal definition
    f_skin = 56.0 + 132.0 * np.exp(-t / 0.011)
    phase = 2.0 * np.pi * np.cumsum(f_skin) / float(sample_rate)
    shell = (
        np.sin(phase) * np.exp(-t / 0.068)
        + 0.24 * np.sin(2.0 * np.pi * 112.0 * t) * np.exp(-t / 0.032)
    )

    # Hard wooden/plastic beater click transient (cuts cleanly at 172 BPM double-kick speeds)
    noise = rng.standard_normal(n).astype(np.float32)
    click_bp = bandpass_filter(noise, 2600.0, 6200.0, order=2, sample_rate=sample_rate).astype(
        np.float64
    )
    click_tone = np.sin(2.0 * np.pi * 3800.0 * t) * 0.45
    beater = (click_bp * 0.72 + click_tone) * np.exp(-t / 0.0026) * float(beater_click)

    raw = (shell * 0.88 + beater * 0.62) * np.minimum(1.0, t / 0.0005)
    fade = min(n, int(0.012 * sample_rate))
    if fade > 0:
        raw[-fade:] *= np.linspace(1.0, 0.0, fade)

    out = highpass_filter(raw.astype(np.float32), 34.0, order=2, sample_rate=sample_rate)
    return (soft_clip(out, drive=1.45) * np.float32(0.94)).astype(np.float32)


def synth_metal_snare(
    duration: float = 0.24,
    tone_hz: float = 208.0,
    seed: int = 8102,
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    """Cracking acoustic steel-shell metal snare with rimshot ring and crisp bottom wires."""
    n = max(16, int(round(duration * sample_rate)))
    t = np.arange(n, dtype=np.float64) / float(sample_rate)
    rng = np.random.default_rng(seed)

    # Taut steel shell fundamental + metallic rim overtone ring
    f_shell = float(tone_hz) + 125.0 * np.exp(-t / 0.009)
    shell = np.sin(2.0 * np.pi * np.cumsum(f_shell) / float(sample_rate)) * np.exp(-t / 0.052)
    rim_ring = (
        0.34 * np.sin(2.0 * np.pi * (float(tone_hz) * 1.88) * t) * np.exp(-t / 0.036)
        + 0.20 * np.sin(2.0 * np.pi * 1120.0 * t) * np.exp(-t / 0.014)
    )
    stick_crack = np.sin(2.0 * np.pi * 2450.0 * t) * np.exp(-t / 0.0024) * 0.30

    noise = rng.standard_normal(n).astype(np.float32)
    wires_mid = bandpass_filter(noise, 1300.0, 6800.0, order=2, sample_rate=sample_rate)
    wires_air = bandpass_filter(noise, 5500.0, 12500.0, order=2, sample_rate=sample_rate)
    wire_env = (np.exp(-t / 0.072) * np.minimum(1.0, t / 0.0012)).astype(np.float32)

    raw = (
        (shell * 0.82 + rim_ring + stick_crack).astype(np.float32)
        + wires_mid * wire_env * np.float32(0.86)
        + wires_air * wire_env * np.float32(0.32)
    )
    fade = min(n, int(0.015 * sample_rate))
    if fade > 0:
        raw[-fade:] *= np.linspace(1.0, 0.0, fade, dtype=np.float32)
    return (soft_clip(raw, drive=1.65) * np.float32(0.92)).astype(np.float32)


def synth_metal_tom(
    pitch_hz: float = 122.0,
    duration: float = 0.28,
    seed: int = 8103,
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    """Resonant acoustic metal rack/floor tom with woody stick attack and shell pitch drop."""
    n = max(16, int(round(duration * sample_rate)))
    t = np.arange(n, dtype=np.float64) / float(sample_rate)
    rng = np.random.default_rng(seed)

    f_tom = float(pitch_hz) * (1.0 + 0.56 * np.exp(-t / 0.022))
    phase = 2.0 * np.pi * np.cumsum(f_tom) / float(sample_rate)
    body = (
        0.82 * np.sin(phase) * np.exp(-t / 0.115)
        + 0.24 * np.sin(phase * 1.58) * np.exp(-t / 0.048)
    )
    stick = bandpass_filter(
        rng.standard_normal(n).astype(np.float32), 1800.0, 5600.0, order=2, sample_rate=sample_rate
    )
    raw = body.astype(np.float32) + stick * np.exp(-t / 0.0045).astype(np.float32) * np.float32(0.36)
    fade = min(n, int(0.016 * sample_rate))
    if fade > 0:
        raw[-fade:] *= np.linspace(1.0, 0.0, fade, dtype=np.float32)
    return (soft_clip(raw, drive=1.35) * np.float32(0.88)).astype(np.float32)


def synth_china_cymbal(
    duration: float = 0.54,
    seed: int = 8104,
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    """Trashy, explosive acoustic china cymbal with dark inharmonic bronze modes & gritty wash."""
    n = max(16, int(round(duration * sample_rate)))
    t = np.arange(n, dtype=np.float64) / float(sample_rate)
    rng = np.random.default_rng(seed)

    # Dark, clangorous inharmonic upturned-lip bronze modes
    modes = np.zeros(n, dtype=np.float64)
    for idx, mf in enumerate((312.0, 468.5, 673.2, 918.7, 1284.0, 1742.3, 2410.5)):
        ph = float(rng.uniform(0.0, 2.0 * math.pi))
        modes += np.sin(2.0 * np.pi * mf * t + ph) * (0.95 ** idx)
    modes /= 5.2

    noise = rng.standard_normal(n).astype(np.float32)
    trash_mid = bandpass_filter(noise, 1850.0, 6800.0, order=2, sample_rate=sample_rate)
    sizzle_hi = bandpass_filter(noise, 5800.0, 13800.0, order=2, sample_rate=sample_rate)

    # Fast explosive swell -> short trashy choke-like decay
    env_mode = np.exp(-t / 0.145) * np.minimum(1.0, t / 0.0015)
    env_wash = np.exp(-t / 0.215) * np.minimum(1.0, t / 0.0025)
    raw = (
        modes.astype(np.float32) * env_mode.astype(np.float32) * np.float32(0.46)
        + trash_mid * env_wash.astype(np.float32) * np.float32(0.72)
        + sizzle_hi * env_wash.astype(np.float32) * np.float32(0.42)
    )
    raw = highpass_filter(raw, 420.0, order=2, sample_rate=sample_rate)
    fade = min(n, int(0.030 * sample_rate))
    if fade > 0:
        raw[-fade:] *= np.linspace(1.0, 0.0, fade, dtype=np.float32)
    return (soft_clip(raw, drive=1.55) * np.float32(0.72)).astype(np.float32)


def synth_metal_crash(
    duration: float = 0.85,
    seed: int = 8105,
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    """Wide acoustic rock/metal bronze crash cymbal."""
    n = max(16, int(round(duration * sample_rate)))
    t = np.arange(n, dtype=np.float64) / float(sample_rate)
    rng = np.random.default_rng(seed)

    shimmer = np.zeros(n, dtype=np.float64)
    for mf in (520.0, 815.0, 1190.0, 1860.0, 2940.0, 4120.0):
        shimmer += np.sin(2.0 * np.pi * mf * t + float(rng.uniform(0.0, 6.28)))
    shimmer /= 6.0

    noise = rng.standard_normal(n).astype(np.float32)
    wash = bandpass_filter(noise, 3000.0, 14800.0, order=2, sample_rate=sample_rate)
    env = (np.exp(-t / 0.34) * np.minimum(1.0, t / 0.003)).astype(np.float32)
    raw = (shimmer.astype(np.float32) * np.float32(0.24) + wash * np.float32(0.84)) * env
    raw = highpass_filter(raw, 900.0, order=2, sample_rate=sample_rate)
    fade = min(n, int(0.045 * sample_rate))
    if fade > 0:
        raw[-fade:] *= np.linspace(1.0, 0.0, fade, dtype=np.float32)
    return (soft_clip(raw, drive=1.25) * np.float32(0.64)).astype(np.float32)


def synth_metal_hat(
    duration: float = 0.075,
    is_open: bool = False,
    seed: int = 8106,
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    """Acoustic bronze hi-hat (tight closed or sloshy semi-open metal hat)."""
    dur = max(duration, 0.24 if is_open else 0.055)
    n = max(16, int(round(dur * sample_rate)))
    t = np.arange(n, dtype=np.float64) / float(sample_rate)
    rng = np.random.default_rng(seed)

    bronze = np.zeros(n, dtype=np.float64)
    for mf in (418.0, 634.0, 912.0, 1488.0, 2310.0, 3690.0):
        bronze += np.sin(2.0 * np.pi * mf * t + float(rng.uniform(0.0, 6.28)))
    bronze /= 6.0

    noise = rng.standard_normal(n).astype(np.float32)
    body = bandpass_filter(noise, 4800.0, 15200.0, order=2, sample_rate=sample_rate)
    tau = 0.115 if is_open else 0.022
    env = (np.exp(-t / tau) * np.minimum(1.0, t / 0.0008)).astype(np.float32)
    raw = (bronze.astype(np.float32) * np.float32(0.28) + body * np.float32(0.82)) * env
    raw = highpass_filter(raw, 3600.0, order=2, sample_rate=sample_rate)
    fade = min(n, int(0.008 * sample_rate))
    if fade > 0:
        raw[-fade:] *= np.linspace(1.0, 0.0, fade, dtype=np.float32)
    return (raw * np.float32(0.56)).astype(np.float32)


# ---------------------------------------------------------------------------
# 2. Clanky Picked Drop-C Bass Guitar Voice
# ---------------------------------------------------------------------------


def synth_picked_metal_bass(
    freq: float,
    duration: float = 0.24,
    articulation: str = "mute",
    *,
    velocity: float = 1.0,
    seed: int = 8201,
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    """Clanky, aggressive picked Drop-C metal bass: mono sub weight + stainless fret grit."""
    n = max(16, int(round(max(0.02, float(duration)) * float(sample_rate))))
    t = np.arange(n, dtype=np.float64) / float(sample_rate)
    vel = float(np.clip(velocity, 0.2, 1.3))
    art = articulation.strip().lower()

    # Physical waveguide bass string for authentic steel-string overtones & clank
    raw_str = synth_metal_guitar(
        freq,
        duration=duration,
        articulation="mute" if art == "mute" else ("accent" if art == "accent" else "open"),
        chord_mode="single",
        velocity=vel,
        seed=seed,
        sample_rate=sample_rate,
    )

    # Clean, rock-solid sub fundamental (< 115 Hz) locked in phase with the bass note
    phase = 2.0 * np.pi * float(freq) * t
    sub_tau = 0.085 if art == "mute" else max(0.32, float(duration) * 1.15)
    sub_env = np.minimum(1.0, t / 0.0035) * np.exp(-t / sub_tau)
    rel_n = min(n // 3, int(0.015 * sample_rate))
    if rel_n > 1:
        sub_env[-rel_n:] *= np.linspace(1.0, 0.0, rel_n)
    sub_core = (
        (0.84 * np.sin(phase) + 0.16 * np.sin(2.0 * phase)) * sub_env * 0.78
    ).astype(np.float32)
    sub_core = lowpass_filter(sub_core, 115.0, order=3, sample_rate=sample_rate)

    # Aggressive SansAmp / Darkglass-style picked mid/high fret clank (> 125 Hz)
    grit_src = highpass_filter(raw_str, 125.0, order=2, sample_rate=sample_rate)
    clank_band = biquad_bandpass(grit_src, center_hz=1450.0, q_factor=1.35, sample_rate=sample_rate)
    grit = soft_clip(
        grit_src * np.float32(0.85) + clank_band * np.float32(0.75),
        drive=3.4 if art == "accent" else 2.6,
    )
    grit = lowpass_filter(grit, 4200.0, order=3, sample_rate=sample_rate)

    # Combine clean sub + gritty picked fret clank
    combined = (sub_core * np.float32(0.92) + grit * np.float32(0.56)) * np.float32(vel)
    return soft_clip(combined, drive=1.18).astype(np.float32)


# ---------------------------------------------------------------------------
# 3. Declarative Drop-C Thrash / Groove Metal Riff Definitions
# ---------------------------------------------------------------------------

# Cold Steel Intro Riff (4 bars, 4/4): ominous Drop-C pedal + Phrygian Db2/E2/F2 stabs
INTRO_RIFF_4BAR: tuple[StepEvent, ...] = (
    # Bar 1: C2 gallop -> ominous Db2 accent
    StepEvent(0, ("C2", "accent"), velocity=1.02, duration_steps=1.8),
    StepEvent(2, ("C2", "mute"), velocity=0.88, duration_steps=0.9),
    StepEvent(3, ("C2", "mute"), velocity=0.84, duration_steps=0.9),
    StepEvent(4, ("C2", "mute"), velocity=0.92, duration_steps=1.0),
    StepEvent(6, ("Db2", "accent"), velocity=1.04, duration_steps=2.0),
    StepEvent(8, ("C2", "mute"), velocity=0.90, duration_steps=0.9),
    StepEvent(10, ("C2", "mute"), velocity=0.86, duration_steps=0.9),
    StepEvent(11, ("C2", "mute"), velocity=0.84, duration_steps=0.9),
    StepEvent(12, ("G2", "open"), velocity=0.98, duration_steps=2.0),
    StepEvent(14, ("F2", "open"), velocity=0.94, duration_steps=1.8),
    # Bar 2: C2 pedal -> E2 Phrygian-dominant bite -> Db2 crunch
    StepEvent(16, ("C2", "accent"), velocity=1.02, duration_steps=1.8),
    StepEvent(18, ("C2", "mute"), velocity=0.88, duration_steps=0.9),
    StepEvent(19, ("C2", "mute"), velocity=0.84, duration_steps=0.9),
    StepEvent(20, ("C2", "mute"), velocity=0.92, duration_steps=1.0),
    StepEvent(22, ("E2", "accent"), velocity=1.04, duration_steps=2.0),
    StepEvent(24, ("C2", "mute"), velocity=0.90, duration_steps=1.0),
    StepEvent(26, ("Db2", "open"), velocity=0.98, duration_steps=2.0),
    StepEvent(28, ("C2", "mute"), velocity=0.90, duration_steps=1.0),
    StepEvent(30, ("Bb2", "open"), velocity=0.96, duration_steps=1.9),
    # Bar 3: Rising thrash tension
    StepEvent(32, ("C2", "accent"), velocity=1.04, duration_steps=1.8),
    StepEvent(34, ("C2", "mute"), velocity=0.90, duration_steps=0.9),
    StepEvent(35, ("C2", "mute"), velocity=0.86, duration_steps=0.9),
    StepEvent(36, ("C2", "mute"), velocity=0.92, duration_steps=1.0),
    StepEvent(38, ("F2", "accent"), velocity=1.02, duration_steps=2.0),
    StepEvent(40, ("C2", "mute"), velocity=0.90, duration_steps=0.9),
    StepEvent(42, ("Gb2", "accent"), velocity=1.04, duration_steps=2.0),
    StepEvent(44, ("G2", "open"), velocity=1.00, duration_steps=2.0),
    StepEvent(46, ("Ab2", "accent"), velocity=1.06, duration_steps=1.9),
    # Bar 4: Chromatic turnaround slide & menacing pinch harmonic
    StepEvent(48, ("C2", "mute"), velocity=0.94, duration_steps=1.0),
    StepEvent(50, ("C2", "mute"), velocity=0.90, duration_steps=0.9),
    StepEvent(51, ("C2", "mute"), velocity=0.88, duration_steps=0.9),
    StepEvent(52, ("G2", "slide", {"slide_to": "F2"}), velocity=1.02, duration_steps=3.5),
    StepEvent(56, ("E2", "accent"), velocity=1.04, duration_steps=2.0),
    StepEvent(58, ("Db2", "accent"), velocity=1.06, duration_steps=2.0),
    StepEvent(60, ("C3", "pinch", {"harmonic_mult": 3.0}), velocity=1.04, duration_steps=3.6),
)

# Thrash Assault Mixed-Meter Riff: 3 bars of 4/4 (48 steps) + 1 bar of 7/8 turnaround (14 steps) = 62 steps
THRASH_ODD_METER_CYCLE: tuple[tuple[int, int], ...] = ((4, 4), (4, 4), (4, 4), (7, 8))

THRASH_ASSAULT_RIFF: tuple[StepEvent, ...] = (
    # Bar 1 (4/4, steps 0..15): High-speed Drop-C thrash gallop
    StepEvent(0, ("C2", "accent"), velocity=1.06, duration_steps=1.0),
    StepEvent(1, ("C2", "mute"), velocity=0.88, duration_steps=0.85),
    StepEvent(2, ("C2", "mute"), velocity=0.92, duration_steps=0.85),
    StepEvent(3, ("C2", "mute"), velocity=0.86, duration_steps=0.85),
    StepEvent(4, ("Db2", "accent"), velocity=1.04, duration_steps=1.6),
    StepEvent(6, ("C2", "mute"), velocity=0.90, duration_steps=0.85),
    StepEvent(7, ("C2", "mute"), velocity=0.86, duration_steps=0.85),
    StepEvent(8, ("C2", "mute"), velocity=0.94, duration_steps=0.85),
    StepEvent(9, ("C2", "mute"), velocity=0.86, duration_steps=0.85),
    StepEvent(10, ("E2", "accent"), velocity=1.04, duration_steps=1.6),
    StepEvent(12, ("C2", "mute"), velocity=0.92, duration_steps=0.85),
    StepEvent(13, ("C2", "mute"), velocity=0.88, duration_steps=0.85),
    StepEvent(14, ("F2", "open"), velocity=1.00, duration_steps=1.8),
    # Bar 2 (4/4, steps 16..31): Gallop -> tritone Gb2/G2 crunch
    StepEvent(16, ("C2", "accent"), velocity=1.06, duration_steps=1.0),
    StepEvent(17, ("C2", "mute"), velocity=0.88, duration_steps=0.85),
    StepEvent(18, ("C2", "mute"), velocity=0.92, duration_steps=0.85),
    StepEvent(19, ("C2", "mute"), velocity=0.86, duration_steps=0.85),
    StepEvent(20, ("G2", "accent"), velocity=1.05, duration_steps=1.6),
    StepEvent(22, ("C2", "mute"), velocity=0.90, duration_steps=0.85),
    StepEvent(23, ("C2", "mute"), velocity=0.86, duration_steps=0.85),
    StepEvent(24, ("Gb2", "slide", {"slide_to": "F2"}), velocity=1.04, duration_steps=2.0),
    StepEvent(26, ("E2", "accent"), velocity=1.02, duration_steps=1.6),
    StepEvent(28, ("C2", "mute"), velocity=0.92, duration_steps=0.85),
    StepEvent(29, ("C2", "mute"), velocity=0.88, duration_steps=0.85),
    StepEvent(30, ("Db2", "open"), velocity=1.02, duration_steps=1.8),
    # Bar 3 (4/4, steps 32..47): Syncopated palm-mute assault + pinch squeal
    StepEvent(32, ("C2", "accent"), velocity=1.06, duration_steps=1.0),
    StepEvent(33, ("C2", "mute"), velocity=0.88, duration_steps=0.85),
    StepEvent(34, ("C2", "mute"), velocity=0.92, duration_steps=0.85),
    StepEvent(35, ("C2", "mute"), velocity=0.86, duration_steps=0.85),
    StepEvent(36, ("Ab2", "accent"), velocity=1.06, duration_steps=1.6),
    StepEvent(38, ("G2", "open"), velocity=1.00, duration_steps=1.6),
    StepEvent(40, ("C2", "mute"), velocity=0.94, duration_steps=0.85),
    StepEvent(41, ("C2", "mute"), velocity=0.88, duration_steps=0.85),
    StepEvent(42, ("C2", "mute"), velocity=0.92, duration_steps=0.85),
    StepEvent(43, ("C2", "mute"), velocity=0.86, duration_steps=0.85),
    StepEvent(44, ("F2", "accent"), velocity=1.04, duration_steps=1.6),
    StepEvent(46, ("G2", "pinch", {"harmonic_mult": 3.0}), velocity=1.04, duration_steps=1.9),
    # Bar 4 (7/8 turnaround, steps 48..61 — 14 sixteenth-notes!): Jagged 3+3+3+3+2 thrash turn
    StepEvent(48, ("C2", "accent"), velocity=1.08, duration_steps=1.0),
    StepEvent(49, ("C2", "mute"), velocity=0.90, duration_steps=0.85),
    StepEvent(50, ("C2", "mute"), velocity=0.88, duration_steps=0.85),
    StepEvent(51, ("Db2", "accent"), velocity=1.06, duration_steps=1.2),
    StepEvent(52, ("C2", "mute"), velocity=0.90, duration_steps=0.85),
    StepEvent(53, ("C2", "mute"), velocity=0.88, duration_steps=0.85),
    StepEvent(54, ("E2", "accent"), velocity=1.06, duration_steps=1.2),
    StepEvent(55, ("C2", "mute"), velocity=0.90, duration_steps=0.85),
    StepEvent(56, ("C2", "mute"), velocity=0.88, duration_steps=0.85),
    StepEvent(57, ("F2", "accent"), velocity=1.08, duration_steps=1.5),
    StepEvent(59, ("Gb2", "accent"), velocity=1.08, duration_steps=1.4),
    StepEvent(60, ("Db2", "accent"), velocity=1.10, duration_steps=1.8),
)

# Iron Chorus Anthem Riff (4 bars, 4/4): C5 -> Ab5 -> Bb5 -> Db5/G5 driving power-chord walls
CHORUS_RIFF_4BAR: tuple[StepEvent, ...] = (
    # Bar 1: C5 open power-chord slam + tight 16th pickup chugs
    StepEvent(0, ("C2", "open"), velocity=1.08, duration_steps=5.5),
    StepEvent(6, ("C2", "mute"), velocity=0.92, duration_steps=0.9),
    StepEvent(7, ("C2", "mute"), velocity=0.90, duration_steps=0.9),
    StepEvent(8, ("C2", "accent"), velocity=1.06, duration_steps=3.6),
    StepEvent(12, ("G2", "open"), velocity=1.02, duration_steps=2.0),
    StepEvent(14, ("F2", "accent"), velocity=1.04, duration_steps=1.8),
    # Bar 2: Ab5 soaring lift
    StepEvent(16, ("Ab2", "open"), velocity=1.08, duration_steps=5.5),
    StepEvent(22, ("Ab2", "mute"), velocity=0.92, duration_steps=0.9),
    StepEvent(23, ("Ab2", "mute"), velocity=0.90, duration_steps=0.9),
    StepEvent(24, ("Ab2", "accent"), velocity=1.06, duration_steps=3.6),
    StepEvent(28, ("G2", "open"), velocity=1.02, duration_steps=3.6),
    # Bar 3: Bb5 drive
    StepEvent(32, ("Bb2", "open"), velocity=1.08, duration_steps=5.5),
    StepEvent(38, ("Bb2", "mute"), velocity=0.92, duration_steps=0.9),
    StepEvent(39, ("Bb2", "mute"), velocity=0.90, duration_steps=0.9),
    StepEvent(40, ("Bb2", "accent"), velocity=1.06, duration_steps=3.6),
    StepEvent(44, ("Ab2", "open"), velocity=1.02, duration_steps=2.0),
    StepEvent(46, ("G2", "accent"), velocity=1.04, duration_steps=1.8),
    # Bar 4: Phrygian Db5 -> E5 -> C5 turnaround slam
    StepEvent(48, ("Db2", "open"), velocity=1.10, duration_steps=4.0),
    StepEvent(52, ("E2", "accent"), velocity=1.06, duration_steps=3.5),
    StepEvent(56, ("F2", "accent"), velocity=1.06, duration_steps=2.0),
    StepEvent(58, ("E2", "slide", {"slide_to": "Db2"}), velocity=1.06, duration_steps=2.8),
    StepEvent(61, ("C2", "mute"), velocity=0.94, duration_steps=0.9),
    StepEvent(62, ("C2", "mute"), velocity=0.96, duration_steps=0.9),
    StepEvent(63, ("C2", "mute"), velocity=0.98, duration_steps=0.9),
)

# Shred Bridge Rhythm (4 bars, 4/4): Syncopated chug platform leaving midrange room for solo
BRIDGE_RHYTHM_4BAR: tuple[StepEvent, ...] = (
    StepEvent(0, ("C2", "accent"), velocity=1.04, duration_steps=1.8),
    StepEvent(2, ("C2", "mute"), velocity=0.88, duration_steps=0.9),
    StepEvent(3, ("C2", "mute"), velocity=0.86, duration_steps=0.9),
    StepEvent(4, ("C2", "mute"), velocity=0.90, duration_steps=0.9),
    StepEvent(6, ("C2", "accent"), velocity=1.02, duration_steps=1.8),
    StepEvent(8, ("C2", "mute"), velocity=0.90, duration_steps=0.9),
    StepEvent(10, ("Db2", "open"), velocity=1.02, duration_steps=2.5),
    StepEvent(13, ("C2", "mute"), velocity=0.88, duration_steps=0.9),
    StepEvent(14, ("C2", "mute"), velocity=0.90, duration_steps=0.9),
    StepEvent(16, ("C2", "accent"), velocity=1.04, duration_steps=1.8),
    StepEvent(18, ("C2", "mute"), velocity=0.88, duration_steps=0.9),
    StepEvent(20, ("E2", "open"), velocity=1.02, duration_steps=2.2),
    StepEvent(23, ("C2", "mute"), velocity=0.88, duration_steps=0.9),
    StepEvent(24, ("F2", "open"), velocity=1.04, duration_steps=2.8),
    StepEvent(28, ("E2", "accent"), velocity=1.02, duration_steps=2.0),
    StepEvent(30, ("Db2", "open"), velocity=1.02, duration_steps=1.8),
    StepEvent(32, ("Ab2", "open"), velocity=1.06, duration_steps=3.6),
    StepEvent(36, ("C2", "mute"), velocity=0.90, duration_steps=0.9),
    StepEvent(37, ("C2", "mute"), velocity=0.88, duration_steps=0.9),
    StepEvent(38, ("Ab2", "accent"), velocity=1.04, duration_steps=2.0),
    StepEvent(40, ("G2", "open"), velocity=1.04, duration_steps=3.6),
    StepEvent(44, ("C2", "mute"), velocity=0.90, duration_steps=0.9),
    StepEvent(46, ("Gb2", "accent"), velocity=1.04, duration_steps=1.8),
    StepEvent(48, ("F2", "open"), velocity=1.04, duration_steps=3.6),
    StepEvent(52, ("E2", "accent"), velocity=1.04, duration_steps=2.0),
    StepEvent(54, ("Db2", "open"), velocity=1.06, duration_steps=2.2),
    StepEvent(57, ("C2", "mute"), velocity=0.92, duration_steps=0.9),
    StepEvent(58, ("C2", "mute"), velocity=0.92, duration_steps=0.9),
    StepEvent(60, ("G2", "accent"), velocity=1.06, duration_steps=3.5),
)

# Crushing Half-Time Breakdown Riff: designed for OddMeterSequencer(..., half_time=True)
# Each step is doubled in half_time mode -> 32 steps span 4 full bars of 4/4 (64 real 16ths)!
BREAKDOWN_HALFTIME_RIFF: tuple[StepEvent, ...] = (
    # Bar 1-2 (steps 0..15 in half-time == 32 real 16ths): Syncopated Drop-C chugs + pinch squeal
    StepEvent(0, ("C2", "accent"), velocity=1.10, duration_steps=0.9),
    StepEvent(1, ("C2", "mute"), velocity=0.96, duration_steps=0.75),
    StepEvent(2, ("C2", "mute"), velocity=0.98, duration_steps=0.75),
    StepEvent(4, ("Db2", "accent"), velocity=1.08, duration_steps=1.2),
    StepEvent(6, ("C2", "mute"), velocity=0.96, duration_steps=0.75),
    StepEvent(7, ("C2", "mute"), velocity=0.94, duration_steps=0.75),
    StepEvent(8, ("C2", "accent"), velocity=1.12, duration_steps=0.9),
    StepEvent(9, ("C2", "mute"), velocity=0.96, duration_steps=0.75),
    StepEvent(11, ("C2", "mute"), velocity=0.98, duration_steps=0.75),
    StepEvent(12, ("C2", "accent"), velocity=1.10, duration_steps=1.0),
    StepEvent(14, ("Db2", "pinch", {"harmonic_mult": 3.0}), velocity=1.10, duration_steps=1.8),
    # Bar 3-4 (steps 16..31 in half-time == 32 real 16ths): Heavier chug + dissonant Db2/Gb2 + squeal
    StepEvent(16, ("C2", "accent"), velocity=1.10, duration_steps=0.9),
    StepEvent(17, ("C2", "mute"), velocity=0.96, duration_steps=0.75),
    StepEvent(18, ("C2", "mute"), velocity=0.98, duration_steps=0.75),
    StepEvent(19, ("C2", "mute"), velocity=0.94, duration_steps=0.75),
    StepEvent(20, ("Gb2", "slide", {"slide_to": "F2"}), velocity=1.08, duration_steps=1.5),
    StepEvent(22, ("C2", "mute"), velocity=0.96, duration_steps=0.75),
    StepEvent(24, ("C2", "accent"), velocity=1.12, duration_steps=0.9),
    StepEvent(25, ("C2", "mute"), velocity=0.96, duration_steps=0.75),
    StepEvent(26, ("C2", "mute"), velocity=0.98, duration_steps=0.75),
    StepEvent(28, ("Db2", "open"), velocity=1.12, duration_steps=1.6),
    StepEvent(30, ("G2", "pinch", {"harmonic_mult": 4.0}), velocity=1.10, duration_steps=1.8),
)


# ---------------------------------------------------------------------------
# 4. Rhythm Guitar & Bass Renderers (Double-Tracked L/R + Clanky Bass)
# ---------------------------------------------------------------------------


def _make_rhythm_amp_rig(audio: np.ndarray, side: str = "left", heavy: bool = False) -> np.ndarray:
    """Route raw DI guitar through distinct Left/Right high-gain tube amp + 4x12 cab stacks."""
    if side == "left":
        return amp_cab_sim(
            audio,
            gain=7.2 if heavy else 6.4,
            tight_hz=155.0 if heavy else 142.0,
            sag=0.34,
            presence=0.64,
            mid_scoop=0.28,
            cab_hpf_hz=78.0,
            cab_lpf_hz=5800.0,
            output_gain=0.86,
            sample_rate=SAMPLE_RATE,
        )
    # Right rig: subtly warmer 4x12 mic placement & presence offset for huge organic stereo wall
    return amp_cab_sim(
        audio,
        gain=7.0 if heavy else 6.2,
        tight_hz=148.0 if heavy else 138.0,
        sag=0.38,
        presence=0.54,
        mid_scoop=0.22,
        cab_hpf_hz=76.0,
        cab_lpf_hz=5550.0,
        output_gain=0.86,
        sample_rate=SAMPLE_RATE,
    )


def _render_standard_guitar_4bar(
    events: Sequence[StepEvent],
    *,
    side: str = "left",
    heavy: bool = False,
    seed: int = 4101,
) -> np.ndarray:
    """Render a 4-bar 4/4 rhythm guitar clip panned hard left (-0.88) or right (+0.88)."""
    pan = -0.88 if side == "left" else 0.88
    tuning = -4.5 if side == "left" else 4.5
    jitter = 2.6 if side == "left" else 3.8
    seq = OddMeterSequencer(
        SAMPLES_PER_BEAT,
        meter_cycle=((4, 4), (4, 4), (4, 4), (4, 4)),
        half_time=False,
        sample_rate=SAMPLE_RATE,
    )
    voice = ArticulationVoice(
        synth_metal_guitar,
        chord_mode="power",
        alternate_picking=True,
        force_down_on_accent=True,
        tuning_cents=tuning,
        micro_detune_cents=2.2,
        seed=seed,
        sample_rate=SAMPLE_RATE,
    )
    di_stereo = seq.render_riff(
        events,
        voice,
        cycles=1,
        total_samples=4 * SAMPLES_PER_BAR,
        jitter_ms=jitter,
        pan=0.0,
        seed=seed + 19,
    )
    di_mono = (0.5 * (di_stereo[:, 0] + di_stereo[:, 1])).astype(np.float32)
    amped = _make_rhythm_amp_rig(di_mono, side=side, heavy=heavy)
    out = make_stereo_buffer(4 * SAMPLES_PER_BAR)
    mix_into(out, amped, 0, gain=1.0, pan=pan)
    return out


def guitar_intro_4bars(side: str = "left", seed: int = 4110) -> np.ndarray:
    """4-bar Cold Steel Intro rhythm guitar clip."""
    return _render_standard_guitar_4bar(INTRO_RIFF_4BAR, side=side, heavy=False, seed=seed)


def guitar_thrash_oddmeter_4bars(side: str = "left", seed: int = 4120) -> np.ndarray:
    """4-bar Thrash Assault clip using OddMeterSequencer (3x 4/4 + 7/8 turnaround + 1/8 slam)."""
    pan = -0.88 if side == "left" else 0.88
    tuning = -4.5 if side == "left" else 4.5
    jitter = 2.4 if side == "left" else 3.6
    seq = OddMeterSequencer(
        SAMPLES_PER_BEAT,
        meter_cycle=THRASH_ODD_METER_CYCLE,
        half_time=False,
        sample_rate=SAMPLE_RATE,
    )
    voice = ArticulationVoice(
        synth_metal_guitar,
        chord_mode="power",
        alternate_picking=True,
        force_down_on_accent=True,
        tuning_cents=tuning,
        micro_detune_cents=2.2,
        seed=seed,
        sample_rate=SAMPLE_RATE,
    )
    # Render exact 3x 4/4 + 7/8 cycle (62 steps = 238,436 samples) inside 4-bar slot (246,128 samples);
    # the final 1/8-note (7,692 samples) forms a razor-sharp turnaround breath before Bar 1 slams!
    di_stereo = seq.render_riff(
        THRASH_ASSAULT_RIFF,
        voice,
        cycles=1,
        total_samples=4 * SAMPLES_PER_BAR,
        jitter_ms=jitter,
        pan=0.0,
        seed=seed + 23,
    )
    # Cleanly gate the final 1/8-note dead-stop turnaround right after the 7/8 bar ends
    turn_end = seq.cycle_samples
    gate_fade = min(220, max(16, (4 * SAMPLES_PER_BAR) - turn_end))
    if turn_end + gate_fade <= 4 * SAMPLES_PER_BAR:
        di_stereo[turn_end : turn_end + gate_fade] *= np.linspace(
            1.0, 0.0, gate_fade, dtype=np.float32
        )[:, np.newaxis]
        di_stereo[turn_end + gate_fade :] = 0.0

    di_mono = (0.5 * (di_stereo[:, 0] + di_stereo[:, 1])).astype(np.float32)
    amped = _make_rhythm_amp_rig(di_mono, side=side, heavy=True)
    out = make_stereo_buffer(4 * SAMPLES_PER_BAR)
    mix_into(out, amped, 0, gain=1.0, pan=pan)
    return out


def guitar_chorus_4bars(side: str = "left", seed: int = 4130) -> np.ndarray:
    """4-bar Iron Chorus driving power-chord anthem clip."""
    return _render_standard_guitar_4bar(CHORUS_RIFF_4BAR, side=side, heavy=True, seed=seed)


def guitar_bridge_4bars(side: str = "left", seed: int = 4140) -> np.ndarray:
    """4-bar Shred Bridge syncopated rhythm backing clip."""
    return _render_standard_guitar_4bar(BRIDGE_RHYTHM_4BAR, side=side, heavy=True, seed=seed)


def guitar_breakdown_halftime_4bars(side: str = "left", seed: int = 4150) -> np.ndarray:
    """4-bar Crushing Half-Time Breakdown clip via OddMeterSequencer(half_time=True)."""
    pan = -0.88 if side == "left" else 0.88
    tuning = -5.0 if side == "left" else 5.0
    jitter = 2.5 if side == "left" else 3.9
    seq = OddMeterSequencer(
        SAMPLES_PER_BEAT,
        meter_cycle=((4, 4), (4, 4), (4, 4), (4, 4)),
        half_time=True,
        sample_rate=SAMPLE_RATE,
    )
    voice = ArticulationVoice(
        synth_metal_guitar,
        chord_mode="power",
        alternate_picking=True,
        force_down_on_accent=True,
        tuning_cents=tuning,
        micro_detune_cents=2.4,
        seed=seed,
        sample_rate=SAMPLE_RATE,
    )
    di_stereo = seq.render_riff(
        BREAKDOWN_HALFTIME_RIFF,
        voice,
        cycles=1,
        total_samples=4 * SAMPLES_PER_BAR,
        jitter_ms=jitter,
        pan=0.0,
        half_time=True,
        seed=seed + 31,
    )
    di_mono = (0.5 * (di_stereo[:, 0] + di_stereo[:, 1])).astype(np.float32)
    amped = _make_rhythm_amp_rig(di_mono, side=side, heavy=True)
    out = make_stereo_buffer(4 * SAMPLES_PER_BAR)
    mix_into(out, amped, 0, gain=1.0, pan=pan)
    return out


def guitar_outro_chord_8bars(side: str = "left", seed: int = 4160) -> np.ndarray:
    """8-bar sustained Drop-C open power chord ringing into natural tube decay."""
    n = 8 * SAMPLES_PER_BAR
    pan = -0.88 if side == "left" else 0.88
    tuning = -4.5 if side == "left" else 4.5
    c2_hz = freq_of("C2") * (2.0 ** (tuning / 1200.0))

    di = synth_metal_guitar(
        c2_hz,
        duration=n / float(SAMPLE_RATE),
        articulation="open",
        pick_direction="down",
        velocity=1.12,
        chord_mode="power",
        seed=seed,
        sample_rate=SAMPLE_RATE,
    )[:n]
    # Natural slow string-sustain decay handing off to raw tube-amp feedback over bars 145-152
    t = np.arange(di.shape[0], dtype=np.float64) / float(SAMPLE_RATE)
    decay_env = np.exp(-t / 4.2).astype(np.float32)
    fade_end = min(di.shape[0] // 2, int(2.2 * SAMPLE_RATE))
    decay_env[-fade_end:] *= np.linspace(1.0, 0.0, fade_end, dtype=np.float32)

    amped = _make_rhythm_amp_rig((di * decay_env).astype(np.float32), side=side, heavy=True)
    amped *= decay_env[: amped.shape[0]]
    out = make_stereo_buffer(n)
    mix_into(out, amped, 0, gain=0.96, pan=pan)
    return out


def _render_bass_from_riff(
    events: Sequence[StepEvent],
    *,
    meter_cycle: Sequence[tuple[int, int]] = ((4, 4), (4, 4), (4, 4), (4, 4)),
    half_time: bool = False,
    gate_after_cycle: bool = False,
    seed: int = 8301,
) -> np.ndarray:
    """Render 4 bars of clanky picked Drop-C bass guitar locked tightly to a rhythm riff."""
    n_tot = 4 * SAMPLES_PER_BAR
    seq = OddMeterSequencer(
        SAMPLES_PER_BEAT,
        meter_cycle=meter_cycle,
        half_time=half_time,
        sample_rate=SAMPLE_RATE,
    )
    rng = np.random.default_rng(seed)
    mono = make_mono_buffer(n_tot)

    for ev in events:
        pos = seq.step_to_sample(ev.step, half_time=half_time)
        if pos >= n_tot:
            continue
        dur_s = seq.step_duration_s(ev.duration_steps, half_time=half_time)
        if isinstance(ev.note_or_fn, tuple):
            note_name, art = ev.note_or_fn[0], str(ev.note_or_fn[1])
        else:
            note_name, art = str(ev.note_or_fn), "mute"
        # Drop 1 octave below guitar (C1 = 32.7 Hz -> clamp >= 41 Hz E1 or keep Drop C1/C2 weight)
        midi_val = note_to_midi(note_name) - 12
        # Keep lowest bass fundamental in golden 45-100 Hz punch register (C1=32.7Hz blends sub+2nd)
        bass_hz = midi_to_freq(max(36, midi_val)) if midi_val < 33 else midi_to_freq(midi_val)
        hit = synth_picked_metal_bass(
            bass_hz,
            duration=max(0.055, dur_s),
            articulation="mute" if art == "mute" else "accent",
            velocity=ev.velocity,
            seed=int(rng.integers(1, 2_000_000_000)),
            sample_rate=SAMPLE_RATE,
        )
        mix_into(mono, hit, pos, gain=1.0)

    if gate_after_cycle and seq.cycle_samples < n_tot:
        cut = seq.cycle_samples
        fade = min(220, n_tot - cut)
        mono[cut : cut + fade] *= np.linspace(1.0, 0.0, fade, dtype=np.float32)
        mono[cut + fade :] = 0.0

    # Multiband split + bus_soft_clip + stereo_width_sculpt enforcing pure mono < 115 Hz
    lo, mid, hi = multiband_split(mono, low_hz=115.0, high_hz=2200.0, order=3, sample_rate=SAMPLE_RATE)
    grit_top = (mid * np.float32(0.95) + hi * np.float32(0.75)).astype(np.float32)
    glued = bus_soft_clip(lo, grit_top, sub_gain=1.18, mid_gain=0.68, drive=1.55)
    return stereo_width_sculpt(
        glued,
        sub_mono_hz=115.0,
        mid_width=0.35,
        high_width=0.55,
        high_hz=2200.0,
        sample_rate=SAMPLE_RATE,
    )


def bass_intro_4bars(seed: int = 8310) -> np.ndarray:
    """4-bar picked Drop-C bass clip for Cold Steel Intro slam (Bars 9-16)."""
    return _render_bass_from_riff(INTRO_RIFF_4BAR, seed=seed)


def bass_thrash_oddmeter_4bars(seed: int = 8320) -> np.ndarray:
    """4-bar picked Drop-C bass clip locked to 3x 4/4 + 7/8 Thrash Assault turnaround."""
    return _render_bass_from_riff(
        THRASH_ASSAULT_RIFF,
        meter_cycle=THRASH_ODD_METER_CYCLE,
        gate_after_cycle=True,
        seed=seed,
    )


def bass_chorus_4bars(seed: int = 8330) -> np.ndarray:
    """4-bar picked Drop-C bass clip driving the Iron Chorus."""
    return _render_bass_from_riff(CHORUS_RIFF_4BAR, seed=seed)


def bass_bridge_4bars(seed: int = 8340) -> np.ndarray:
    """4-bar picked Drop-C bass clip locking the Shred Bridge."""
    return _render_bass_from_riff(BRIDGE_RHYTHM_4BAR, seed=seed)


def bass_breakdown_halftime_4bars(seed: int = 8350) -> np.ndarray:
    """4-bar crushing half-time picked Drop-C bass clip locked to breakdown chugs."""
    return _render_bass_from_riff(
        BREAKDOWN_HALFTIME_RIFF,
        half_time=True,
        seed=seed,
    )


def bass_outro_chord_8bars(seed: int = 8360) -> np.ndarray:
    """8-bar sustained Drop-C bass ring decaying smoothly under the final power chord."""
    n = 8 * SAMPLES_PER_BAR
    raw = synth_picked_metal_bass(
        freq_of("C2"),
        duration=n / float(SAMPLE_RATE),
        articulation="open",
        velocity=1.10,
        seed=seed,
        sample_rate=SAMPLE_RATE,
    )[:n]
    t = np.arange(raw.shape[0], dtype=np.float64) / float(SAMPLE_RATE)
    env = np.exp(-t / 3.8).astype(np.float32)
    fade_end = min(raw.shape[0] // 2, int(2.0 * SAMPLE_RATE))
    env[-fade_end:] *= np.linspace(1.0, 0.0, fade_end, dtype=np.float32)
    shaped = (raw * env).astype(np.float32)
    lo, mid, hi = multiband_split(shaped, low_hz=115.0, high_hz=2200.0, order=3, sample_rate=SAMPLE_RATE)
    glued = bus_soft_clip(lo, (mid + hi * np.float32(0.7)), sub_gain=1.15, mid_gain=0.60, drive=1.40)
    return stereo_width_sculpt(glued, sub_mono_hz=115.0, mid_width=0.25, high_width=0.40, sample_rate=SAMPLE_RATE)


# ---------------------------------------------------------------------------
# 5. Acoustic Metal Drum Kit Loops (DoubleKickEngine + acoustic_drum_kit_mix)
# ---------------------------------------------------------------------------


def _finish_acoustic_drum_kit(
    kick: np.ndarray,
    snare: np.ndarray,
    toms: np.ndarray,
    cymbals: np.ndarray,
    *,
    overhead_mix: float = 0.32,
    room_mix: float = 0.24,
    snare_bleed: float = 0.16,
    seed: int = 8401,
) -> np.ndarray:
    """Mix close mics via acoustic_drum_kit_mix + transient_shaper + parallel_drum_glue."""
    kit = acoustic_drum_kit_mix(
        kick,
        snare,
        toms=toms,
        cymbals=cymbals,
        overhead_mix=overhead_mix,
        room_mix=room_mix,
        snare_bleed=snare_bleed,
        room_size_ms=19.0,
        seed=seed,
        sample_rate=SAMPLE_RATE,
    )
    shaped = transient_shaper(kit, attack_boost=0.38, sustain_cut=0.22, fast_ms=2.8, slow_ms=34.0)
    return parallel_drum_glue(
        shaped, threshold_db=-16.0, ratio=4.5, wet=0.34, attack_ms=4.5, release_ms=58.0
    )


def drums_intro_slam_8bars(seed: int = 8410) -> np.ndarray:
    """Bars 9-16: Massive china/snare intro slams building into a double-kick & tom blitz."""
    n = 8 * SAMPLES_PER_BAR
    kick_src = synth_metal_kick(seed=seed)
    snare_rr = VelocityRoundRobinVoice(synth_metal_snare(seed=seed + 1), layers=4, seed=seed + 2)
    tom_hi = synth_metal_tom(158.0, seed=seed + 3)
    tom_mid = synth_metal_tom(122.0, seed=seed + 4)
    tom_lo = synth_metal_tom(86.0, seed=seed + 5)
    china = synth_china_cymbal(seed=seed + 6)
    crash = synth_metal_crash(seed=seed + 7)

    dk = DoubleKickEngine(kick_src, seed=seed + 8, sample_rate=SAMPLE_RATE)
    kick_triggers: list[int] = []
    kick_vels: list[float] = []
    snare_buf = make_stereo_buffer(n)
    toms_buf = make_stereo_buffer(n)
    cym_buf = make_stereo_buffer(n)

    for b in range(8):
        b_off = b * SAMPLES_PER_BAR
        # Slamming china + kick accents on beats 1 and 3 in Bars 1-6, then accelerating in Bars 7-8
        if b < 6:
            for st, v in ((0, 1.05), (6, 0.96), (8, 1.02), (12, 0.98)):
                kick_triggers.append(b_off + step_to_sample(st))
                kick_vels.append(v)
            mix_into(snare_buf, snare_rr.hit(1.02), b_off + step_to_sample(8), gain=1.02, pan=-0.04)
            if b % 2 == 1:
                mix_into(snare_buf, snare_rr.hit(0.95), b_off + step_to_sample(14), gain=0.92, pan=-0.04)
            mix_into(cym_buf, china, b_off + step_to_sample(0), gain=0.88, pan=0.42)
            mix_into(cym_buf, crash, b_off + step_to_sample(8), gain=0.72, pan=-0.46)
        elif b == 6:
            # Bar 15: rapid 16th double-kick surge + half-time snare crack
            for st in range(16):
                kick_triggers.append(b_off + step_to_sample(st))
                kick_vels.append(0.94 + 0.08 * (st / 15.0))
            mix_into(snare_buf, snare_rr.hit(1.04), b_off + step_to_sample(4), gain=1.00, pan=-0.04)
            mix_into(snare_buf, snare_rr.hit(1.06), b_off + step_to_sample(12), gain=1.04, pan=-0.04)
            mix_into(cym_buf, china, b_off + step_to_sample(0), gain=0.92, pan=0.42)
        else:
            # Bar 16: Descending acoustic tom cascade + double-kick burst launching Thrash Assault!
            for st in range(12):
                kick_triggers.append(b_off + step_to_sample(st))
                kick_vels.append(1.00)
            mix_into(snare_buf, snare_rr.hit(1.08), b_off + step_to_sample(0), gain=1.05, pan=-0.04)
            mix_into(snare_buf, snare_rr.hit(1.08), b_off + step_to_sample(2), gain=1.05, pan=-0.04)
            mix_into(toms_buf, tom_hi, b_off + step_to_sample(4), gain=0.98, pan=-0.38)
            mix_into(toms_buf, tom_hi, b_off + step_to_sample(6), gain=0.96, pan=-0.32)
            mix_into(toms_buf, tom_mid, b_off + step_to_sample(8), gain=1.00, pan=0.05)
            mix_into(toms_buf, tom_mid, b_off + step_to_sample(10), gain=0.98, pan=0.14)
            mix_into(toms_buf, tom_lo, b_off + step_to_sample(12), gain=1.04, pan=0.44)
            mix_into(toms_buf, tom_lo, b_off + step_to_sample(13), gain=1.02, pan=0.46)
            mix_into(snare_buf, snare_rr.hit(1.12), b_off + step_to_sample(14), gain=1.10, pan=-0.04)
            mix_into(cym_buf, china, b_off + step_to_sample(14), gain=0.96, pan=0.40)

    kick_buf = dk.render_hits(kick_triggers, n, velocities=kick_vels)
    return _finish_acoustic_drum_kit(kick_buf, snare_buf, toms_buf, cym_buf, seed=seed + 9)


def drums_thrash_oddmeter_4bars(intense: bool = False, seed: int = 8420) -> np.ndarray:
    """4-bar Thrash Assault drums locked to 3x 4/4 + 7/8 turnaround with DoubleKickEngine."""
    n = 4 * SAMPLES_PER_BAR
    seq = OddMeterSequencer(
        SAMPLES_PER_BEAT,
        meter_cycle=THRASH_ODD_METER_CYCLE,
        half_time=False,
        sample_rate=SAMPLE_RATE,
    )
    kick_src = synth_metal_kick(seed=seed)
    snare_rr = VelocityRoundRobinVoice(synth_metal_snare(seed=seed + 1), layers=4, seed=seed + 2)
    hat_c = VelocityRoundRobinVoice(synth_metal_hat(is_open=False, seed=seed + 3), layers=4, seed=seed + 4)
    hat_o = synth_metal_hat(is_open=True, seed=seed + 5)
    tom_hi = synth_metal_tom(158.0, seed=seed + 6)
    tom_lo = synth_metal_tom(86.0, seed=seed + 7)
    china = synth_china_cymbal(seed=seed + 8)
    crash = synth_metal_crash(seed=seed + 9)

    # Lock double kicks directly to the mixed-meter guitar riff (with double-kick fills when intense)
    kick_triggers, kick_vels = seq.lock_kick_to_riff(
        THRASH_ASSAULT_RIFF,
        cycles=1,
        lock_articulations=("mute", "accent", "open"),
        double_kick_gaps=intense,
        gap_subdivision=1,
    )
    # Add blistering 32nd-note double-kick flourish at the end of Bar 3 (steps 44..47) when intense
    if intense:
        s_start = seq.step_to_sample(44)
        s_end = seq.step_to_sample(48)
        for k_i in range(8):
            pos32 = s_start + (k_i * (s_end - s_start)) // 8
            kick_triggers.append(pos32)
            kick_vels.append(0.96)

    dk = DoubleKickEngine(kick_src, seed=seed + 10, sample_rate=SAMPLE_RATE)
    kick_buf = dk.render_hits(kick_triggers, n, velocities=kick_vels)

    snare_buf = make_stereo_buffer(n)
    toms_buf = make_stereo_buffer(n)
    cym_buf = make_stereo_buffer(n)

    # Backbeat snares aligned to the mixed-meter 3x 4/4 + 7/8 bars via OddMeterSequencer
    for s_pos in seq.half_time_backbeat_samples(cycles=1, half_time=False):
        mix_into(snare_buf, snare_rr.hit(1.06), s_pos, gain=1.06, pan=-0.04)

    # Sharp 7/8 turnaround snare/tom/china accents on steps 57, 59, 60
    mix_into(toms_buf, tom_hi, seq.step_to_sample(57), gain=0.96, pan=-0.34)
    mix_into(toms_buf, tom_lo, seq.step_to_sample(59), gain=1.00, pan=0.40)
    mix_into(snare_buf, snare_rr.hit(1.12), seq.step_to_sample(60), gain=1.10, pan=-0.04)
    mix_into(cym_buf, china, seq.step_to_sample(60), gain=0.96, pan=0.42)

    # Choked sloshy thrash hi-hats across Bars 1-3 + crashes on downbeats
    hat_events: list[tuple[int, np.ndarray, float, float]] = []
    for st in range(0, 48, 2):
        pos = seq.step_to_sample(st)
        is_acc = (st % 8 == 0) or (intense and st % 4 == 2)
        smp = hat_o if is_acc else hat_c.hit(0.92 if st % 4 == 0 else 0.78)
        hat_events.append((pos, smp, 0.76 if is_acc else 0.66, -0.30))
    hat_layer = render_choke_group(hat_events, n, choke_fade_ms=4.5, sample_rate=SAMPLE_RATE)
    cym_buf += hat_layer
    mix_into(cym_buf, crash, 0, gain=0.82, pan=-0.48)
    mix_into(cym_buf, china if intense else crash, seq.step_to_sample(32), gain=0.80, pan=0.46)

    return _finish_acoustic_drum_kit(kick_buf, snare_buf, toms_buf, cym_buf, seed=seed + 11)


def drums_chorus_drive_4bars(climax: bool = False, seed: int = 8430) -> np.ndarray:
    """4-bar Iron Chorus & Final Blitz: relentless 16th/32nd DoubleKickEngine drive & crashes."""
    n = 4 * SAMPLES_PER_BAR
    kick_src = synth_metal_kick(seed=seed)
    snare_rr = VelocityRoundRobinVoice(synth_metal_snare(seed=seed + 1), layers=4, seed=seed + 2)
    tom_hi = synth_metal_tom(158.0, seed=seed + 3)
    tom_mid = synth_metal_tom(122.0, seed=seed + 4)
    tom_lo = synth_metal_tom(86.0, seed=seed + 5)
    china = synth_china_cymbal(seed=seed + 6)
    crash_l = synth_metal_crash(seed=seed + 7)
    crash_r = synth_metal_crash(seed=seed + 8)

    # Relentless continuous 16th-note double-kick runs (plus 32nd-note climax burst on Bar 4!)
    kick_triggers: list[int] = []
    kick_vels: list[float] = []
    for b in range(4):
        b_off = b * SAMPLES_PER_BAR
        for st in range(16):
            kick_triggers.append(b_off + step_to_sample(st))
            kick_vels.append(1.04 if st % 4 == 0 else 0.94)
            if climax and b == 3 and st >= 12:
                # 32nd-note double-kick blitz at climax turnaround
                half_step = step_to_sample(1) // 2
                kick_triggers.append(b_off + step_to_sample(st) + half_step)
                kick_vels.append(0.95)

    dk = DoubleKickEngine(kick_src, seed=seed + 9, sample_rate=SAMPLE_RATE)
    kick_buf = dk.render_hits(kick_triggers, n, velocities=kick_vels)

    snare_buf = make_stereo_buffer(n)
    toms_buf = make_stereo_buffer(n)
    cym_buf = make_stereo_buffer(n)

    for b in range(4):
        b_off = b * SAMPLES_PER_BAR
        mix_into(snare_buf, snare_rr.hit(1.08), b_off + step_to_sample(4), gain=1.08, pan=-0.04)
        mix_into(snare_buf, snare_rr.hit(1.10), b_off + step_to_sample(12), gain=1.10, pan=-0.04)
        # Driving 8th-note open crash/china wash alternating left & right overheads
        for st in range(0, 16, 4):
            cym = crash_l if (st % 8 == 0) else (china if climax else crash_r)
            c_pan = -0.46 if (st % 8 == 0) else 0.46
            mix_into(cym_buf, cym, b_off + step_to_sample(st), gain=0.72 if st == 0 else 0.56, pan=c_pan)
        if b == 3:
            # Bar 4 turnaround tom & snare fill
            mix_into(toms_buf, tom_hi, b_off + step_to_sample(10), gain=0.98, pan=-0.36)
            mix_into(toms_buf, tom_mid, b_off + step_to_sample(11), gain=1.00, pan=0.06)
            mix_into(toms_buf, tom_lo, b_off + step_to_sample(13), gain=1.04, pan=0.42)
            mix_into(snare_buf, snare_rr.hit(1.12), b_off + step_to_sample(14), gain=1.08, pan=-0.04)
            mix_into(snare_buf, snare_rr.hit(1.14), b_off + step_to_sample(15), gain=1.10, pan=-0.04)

    return _finish_acoustic_drum_kit(
        kick_buf, snare_buf, toms_buf, cym_buf, overhead_mix=0.34, room_mix=0.25, seed=seed + 10
    )


def drums_bridge_toms_4bars(seed: int = 8440) -> np.ndarray:
    """4-bar Shred Bridge groove with aggressive tom-heavy fills and tight double-kick runs."""
    n = 4 * SAMPLES_PER_BAR
    seq = OddMeterSequencer(
        SAMPLES_PER_BEAT, meter_cycle=((4, 4), (4, 4), (4, 4), (4, 4)), sample_rate=SAMPLE_RATE
    )
    kick_src = synth_metal_kick(seed=seed)
    snare_rr = VelocityRoundRobinVoice(synth_metal_snare(seed=seed + 1), layers=4, seed=seed + 2)
    tom_hi = synth_metal_tom(158.0, seed=seed + 3)
    tom_mid = synth_metal_tom(122.0, seed=seed + 4)
    tom_lo = synth_metal_tom(86.0, seed=seed + 5)
    hat_o = synth_metal_hat(is_open=True, seed=seed + 6)
    hat_c = VelocityRoundRobinVoice(synth_metal_hat(is_open=False, seed=seed + 7), layers=4, seed=seed + 8)
    crash = synth_metal_crash(seed=seed + 9)
    china = synth_china_cymbal(seed=seed + 10)

    kick_triggers, kick_vels = seq.lock_kick_to_riff(
        BRIDGE_RHYTHM_4BAR, cycles=1, double_kick_gaps=True, gap_subdivision=2
    )
    dk = DoubleKickEngine(kick_src, seed=seed + 11, sample_rate=SAMPLE_RATE)
    kick_buf = dk.render_hits(kick_triggers, n, velocities=kick_vels)

    snare_buf = make_stereo_buffer(n)
    toms_buf = make_stereo_buffer(n)
    cym_buf = make_stereo_buffer(n)

    hat_events: list[tuple[int, np.ndarray, float, float]] = []
    for b in range(4):
        b_off = b * SAMPLES_PER_BAR
        mix_into(snare_buf, snare_rr.hit(1.06), b_off + step_to_sample(4), gain=1.06, pan=-0.04)
        mix_into(snare_buf, snare_rr.hit(1.08), b_off + step_to_sample(12), gain=1.08, pan=-0.04)
        for st in range(0, 16, 2):
            smp = hat_o if (st % 8 == 0) else hat_c.hit(0.84)
            hat_events.append((b_off + step_to_sample(st), smp, 0.68, -0.32))
        if b in (1, 3):
            # Rolling acoustic tom-heavy fill on Bars 2 and 4
            fill_hits = (
                (8, tom_hi, -0.38),
                (10, tom_hi, -0.28),
                (11, tom_mid, 0.04),
                (13, tom_mid, 0.14),
                (14, tom_lo, 0.42),
                (15, tom_lo, 0.48),
            )
            for st, tom_smp, t_pan in fill_hits:
                mix_into(toms_buf, tom_smp, b_off + step_to_sample(st), gain=1.04, pan=t_pan)
        if b == 0:
            mix_into(cym_buf, crash, b_off, gain=0.80, pan=-0.46)
        elif b == 2:
            mix_into(cym_buf, china, b_off, gain=0.82, pan=0.46)

    cym_buf += render_choke_group(hat_events, n, choke_fade_ms=4.5, sample_rate=SAMPLE_RATE)
    return _finish_acoustic_drum_kit(
        kick_buf, snare_buf, toms_buf, cym_buf, snare_bleed=0.18, seed=seed + 12
    )


def drums_breakdown_halftime_4bars(heavy_china: bool = True, seed: int = 8450) -> np.ndarray:
    """4-bar Crushing Half-Time Breakdown: snare on Beat 3, china crashes & double-kick triplets."""
    n = 4 * SAMPLES_PER_BAR
    seq = OddMeterSequencer(
        SAMPLES_PER_BEAT,
        meter_cycle=((4, 4), (4, 4), (4, 4), (4, 4)),
        half_time=True,
        sample_rate=SAMPLE_RATE,
    )
    kick_src = synth_metal_kick(beater_click=1.12, seed=seed)
    snare_rr = VelocityRoundRobinVoice(synth_metal_snare(seed=seed + 1), layers=4, seed=seed + 2)
    tom_lo = synth_metal_tom(84.0, seed=seed + 3)
    china = synth_china_cymbal(seed=seed + 4)
    crash = synth_metal_crash(seed=seed + 5)

    # Lock kicks 1:1 to half-time breakdown chugs + add punishing double-kick triplet bursts!
    kick_triggers, kick_vels = seq.lock_kick_to_riff(
        BREAKDOWN_HALFTIME_RIFF,
        cycles=1,
        lock_articulations=("mute", "accent", "open"),
        half_time=True,
    )
    # Inject tight double-kick 16th-triplet bursts right before Beat 3 snare slams & Bar 4 turn
    for b in range(4):
        b_off = b * SAMPLES_PER_BAR
        for beat_idx in (1, 3):
            if b % 2 == 0 and beat_idx == 3:
                continue
            trip_start = b_off + beat_idx * SAMPLES_PER_BEAT + SAMPLES_PER_BEAT // 2
            trip_span = SAMPLES_PER_BEAT // 2
            for k_i in range(3):
                pos_t = trip_start + (k_i * trip_span) // 3
                kick_triggers.append(pos_t)
                kick_vels.append(0.98)

    dk = DoubleKickEngine(kick_src, seed=seed + 6, sample_rate=SAMPLE_RATE)
    kick_buf = dk.render_hits(kick_triggers, n, velocities=kick_vels)

    snare_buf = make_stereo_buffer(n)
    toms_buf = make_stereo_buffer(n)
    cym_buf = make_stereo_buffer(n)

    # Crushing half-time snare strictly on Beat 3 via OddMeterSequencer.half_time_backbeat_samples
    for s_pos in seq.half_time_backbeat_samples(cycles=1, half_time=True):
        mix_into(snare_buf, snare_rr.hit(1.14), s_pos, gain=1.14, pan=-0.03)

    # Trashy china cymbal crashes pulsing every half-note (Beats 1 & 3) across the breakdown!
    for b in range(4):
        b_off = b * SAMPLES_PER_BAR
        mix_into(cym_buf, china, b_off, gain=0.94 if heavy_china else 0.78, pan=0.44)
        mix_into(cym_buf, china if heavy_china else crash, b_off + step_to_sample(8), gain=0.86, pan=-0.44)
        if b == 3:
            # Massive floor-tom + snare slam on Bar 4 beat 4
            mix_into(toms_buf, tom_lo, b_off + step_to_sample(12), gain=1.06, pan=0.40)
            mix_into(toms_buf, tom_lo, b_off + step_to_sample(14), gain=1.08, pan=0.44)

    return _finish_acoustic_drum_kit(
        kick_buf, snare_buf, toms_buf, cym_buf, overhead_mix=0.36, room_mix=0.28, snare_bleed=0.20, seed=seed + 7
    )


def drums_outro_impact_8bars(seed: int = 8460) -> np.ndarray:
    """Bars 145-152: Massive final downbeat china/crash/kick/snare slam decaying naturally."""
    n = 8 * SAMPLES_PER_BAR
    kick_buf = make_stereo_buffer(n)
    snare_buf = make_stereo_buffer(n)
    toms_buf = make_stereo_buffer(n)
    cym_buf = make_stereo_buffer(n)

    mix_into(kick_buf, synth_metal_kick(duration=0.28, seed=seed), 0, gain=1.12, pan=0.0)
    mix_into(snare_buf, synth_metal_snare(duration=0.30, seed=seed + 1), 0, gain=1.08, pan=-0.03)
    mix_into(cym_buf, synth_china_cymbal(duration=0.95, seed=seed + 2), 0, gain=0.96, pan=0.46)
    mix_into(cym_buf, synth_metal_crash(duration=1.35, seed=seed + 3), 0, gain=0.92, pan=-0.46)
    return _finish_acoustic_drum_kit(
        kick_buf, snare_buf, toms_buf, cym_buf, overhead_mix=0.40, room_mix=0.34, snare_bleed=0.20, seed=seed + 4
    )


# ---------------------------------------------------------------------------
# 6. Expressive High-Gain Lead Guitar (Chorus Harmony & 24-Bar Shred Solo)
# ---------------------------------------------------------------------------


def _apply_lead_amp_rig(di_mono: np.ndarray, stereo_room: float = 0.20) -> np.ndarray:
    """Singing high-gain lead tube amp + 4x12 cab with natural tracking-room depth."""
    amped = amp_cab_sim(
        di_mono,
        gain=7.8,
        tight_hz=175.0,
        sag=0.44,
        presence=0.72,
        mid_scoop=0.14,
        cab_hpf_hz=110.0,
        cab_lpf_hz=6200.0,
        output_gain=0.84,
        sample_rate=SAMPLE_RATE,
    )
    stereo = make_stereo_buffer(amped.shape[0])
    mix_into(stereo, amped, 0, gain=1.0, pan=0.04)
    return stereo_reverb_swell(
        stereo, wet_curve=stereo_room, feedback=0.68, damp=0.48, sample_rate=SAMPLE_RATE
    )


def lead_chorus_harmony_4bars(octave_climax: bool = False, seed: int = 8510) -> np.ndarray:
    """4-bar Iron Chorus & Final Blitz octave/harmony lead counter-hook."""
    n = 4 * SAMPLES_PER_BAR
    voice = ArticulationVoice(
        synth_metal_guitar,
        chord_mode="octave" if octave_climax else "single",
        alternate_picking=True,
        force_down_on_accent=True,
        micro_detune_cents=1.8,
        seed=seed,
        sample_rate=SAMPLE_RATE,
    )
    # Soaring C Phrygian Dominant anthem hook trading space cleanly with rhythm slams
    notes: tuple[tuple[int, str, str, float, float, dict], ...] = (
        (0, "C4", "accent", 3.5, 1.04, {"vibrato_depth": 0.24}),
        (4, "G4", "open", 2.5, 1.00, {"vibrato_depth": 0.22}),
        (8, "Ab4", "open", 3.5, 1.04, {"bend_semitones": 1.0, "vibrato_depth": 0.28}),
        (12, "G4", "open", 1.8, 0.96, {}),
        (14, "F4", "open", 1.8, 0.96, {}),
        (16, "Eb4", "accent", 3.6, 1.04, {"vibrato_depth": 0.25}),
        (20, "Ab4", "open", 3.5, 1.02, {"vibrato_depth": 0.26}),
        (24, "G4", "slide", 3.5, 1.00, {"slide_to": "F4"}),
        (28, "E4", "open", 3.6, 1.02, {"vibrato_depth": 0.28}),
        (32, "F4", "accent", 3.5, 1.04, {"vibrato_depth": 0.25}),
        (36, "Bb4", "open", 3.5, 1.06, {"vibrato_depth": 0.28}),
        (40, "Ab4", "open", 2.0, 1.00, {}),
        (42, "G4", "open", 2.0, 1.00, {}),
        (44, "F4", "open", 3.5, 1.00, {"vibrato_depth": 0.24}),
        (48, "E4", "accent", 3.8, 1.06, {"vibrato_depth": 0.30}),
        (52, "Db4", "open", 3.5, 1.04, {"vibrato_depth": 0.28}),
        (56, "G4", "pinch", 4.5, 1.08, {"harmonic_mult": 2.0, "vibrato_depth": 0.45}),
        (61, "C4", "accent", 2.6, 1.02, {}),
    )
    di = make_mono_buffer(n)
    for st, note_name, art, dur_st, vel, extras in notes:
        bar_i, step_in_bar = divmod(st, 16)
        midi_n = note_to_midi(note_name) + (12 if octave_climax else 0)
        snapped = HARMONY_TRACK.snap_to_harmony(midi_n, bar=49 + bar_i, mode="chord_or_scale")
        pos = bar_i * SAMPLES_PER_BAR + step_to_sample(step_in_bar)
        hit = voice.play(
            snapped,
            duration_s=step_duration_s(dur_st),
            articulation=art,
            velocity=vel,
            **extras,
        )
        mix_into(di, hit, pos, gain=1.0)
    return _apply_lead_amp_rig(di, stereo_room=0.22)


def lead_solo_24bars(seed: int = 8520) -> np.ndarray:
    """Bars 73-96: Fast 24-bar C Phrygian-Dominant / Melodic-Minor shred solo."""
    n = 24 * SAMPLES_PER_BAR
    voice = ArticulationVoice(
        synth_metal_guitar,
        chord_mode="single",
        alternate_picking=True,
        force_down_on_accent=False,
        micro_detune_cents=1.6,
        seed=seed,
        sample_rate=SAMPLE_RATE,
    )
    di = make_mono_buffer(n)

    def _place(bar_0: int, step_in_bar: int, note_name: str, art: str, dur_st: float, vel: float = 1.0, **kw) -> None:
        pos = bar_0 * SAMPLES_PER_BAR + step_to_sample(step_in_bar)
        hit = voice.play(
            note_name,
            duration_s=step_duration_s(dur_st),
            articulation=art,
            velocity=vel,
            **kw,
        )
        mix_into(di, hit, pos, gain=1.0)

    # Movement I (Bars 73-80, local bars 0..7): Expressive Phrygian-dominant bends & pinch squeals
    mov1: tuple[tuple[int, int, str, str, float, float, dict], ...] = (
        (0, 0, "C4", "accent", 3.5, 1.04, {"vibrato_depth": 0.28}),
        (0, 4, "E4", "open", 2.0, 1.00, {}),
        (0, 6, "G4", "open", 2.0, 1.02, {}),
        (0, 8, "Ab4", "open", 4.0, 1.06, {"bend_semitones": 1.0, "vibrato_depth": 0.34}),
        (0, 12, "G4", "open", 2.0, 0.98, {}),
        (0, 14, "F4", "open", 2.0, 0.98, {}),
        (1, 0, "E4", "open", 3.5, 1.02, {"vibrato_depth": 0.28}),
        (1, 4, "Db4", "slide", 3.5, 1.00, {"slide_to": "C4"}),
        (1, 8, "G4", "pinch", 5.5, 1.08, {"harmonic_mult": 2.0, "vibrato_depth": 0.48}),
        (1, 14, "F4", "open", 1.8, 0.96, {}),
        (2, 0, "G4", "accent", 2.0, 1.04, {}),
        (2, 2, "Ab4", "open", 2.0, 1.02, {}),
        (2, 4, "Bb4", "open", 3.5, 1.06, {"bend_semitones": 2.0, "vibrato_depth": 0.36}),
        (2, 8, "C5", "accent", 4.0, 1.08, {"vibrato_depth": 0.34}),
        (2, 12, "Bb4", "open", 2.0, 1.00, {}),
        (2, 14, "Ab4", "open", 2.0, 1.00, {}),
        (3, 0, "G4", "open", 6.0, 1.06, {"vibrato_depth": 0.38}),
        (3, 8, "E4", "open", 2.0, 1.00, {}),
        (3, 10, "F4", "open", 2.0, 1.02, {}),
        (3, 12, "G4", "open", 2.0, 1.04, {}),
        (3, 14, "Ab4", "accent", 2.0, 1.06, {}),
        (4, 0, "C5", "accent", 4.5, 1.10, {"bend_semitones": 1.0, "vibrato_depth": 0.36}),
        (4, 6, "Bb4", "open", 2.0, 1.02, {}),
        (4, 8, "Ab4", "open", 2.0, 1.02, {}),
        (4, 10, "G4", "open", 2.0, 1.02, {}),
        (4, 12, "F4", "open", 2.0, 1.00, {}),
        (4, 14, "E4", "open", 2.0, 1.00, {}),
        (5, 0, "F4", "accent", 3.5, 1.04, {"vibrato_depth": 0.30}),
        (5, 4, "G4", "open", 3.5, 1.06, {"bend_semitones": 2.0}),
        (5, 8, "Ab4", "pinch", 6.5, 1.10, {"harmonic_mult": 2.0, "vibrato_depth": 0.50}),
        (6, 0, "E4", "open", 1.8, 1.00, {}),
        (6, 2, "G4", "open", 1.8, 1.02, {}),
        (6, 4, "Bb4", "open", 1.8, 1.04, {}),
        (6, 6, "Db5", "accent", 2.2, 1.08, {}),
        (6, 8, "C5", "open", 3.5, 1.06, {"vibrato_depth": 0.34}),
        (6, 12, "Bb4", "slide", 3.8, 1.02, {"slide_to": "Ab4"}),
        (7, 0, "G4", "accent", 5.5, 1.08, {"vibrato_depth": 0.36}),
        (7, 8, "F4", "open", 2.0, 1.00, {}),
        (7, 10, "E4", "open", 2.0, 1.02, {}),
        (7, 12, "Db4", "open", 2.0, 1.04, {}),
        (7, 14, "E4", "accent", 2.0, 1.06, {}),
    )
    for bar_0, st, note_name, art, dur_st, vel, kw in mov1:
        _place(bar_0, st, note_name, art, dur_st, vel, **kw)

    # Movement II (Bars 81-88, local bars 8..15): Blistering 16th-note Phrygian-dominant & melodic-minor shred!
    shred_bars: tuple[tuple[str, ...], ...] = (
        ("C4", "Db4", "E4", "F4", "G4", "Ab4", "Bb4", "C5", "Bb4", "Ab4", "G4", "F4", "E4", "F4", "G4", "Ab4"),
        ("G4", "Ab4", "Bb4", "C5", "Db5", "E5", "F5", "G5", "F5", "E5", "Db5", "C5", "Bb4", "Ab4", "G4", "F4"),
        # C Melodic Minor switchup (C, D, Eb, F, G, A, B) ascending shred sequence
        ("C4", "D4", "Eb4", "F4", "G4", "A4", "B4", "C5", "D5", "Eb5", "F5", "G5", "F5", "Eb5", "D5", "C5"),
        ("G4", "A4", "B4", "C5", "D5", "Eb5", "F5", "G5", "A5", "B5", "C6", "B5", "A5", "G5", "F5", "Eb5"),
        # Pedal-tone alternate-picked thrash shred (high E5/F5/G5 pedaling against C5)
        ("C5", "E5", "C5", "F5", "C5", "G5", "C5", "Ab5", "C5", "G5", "C5", "F5", "C5", "E5", "Db5", "C5"),
        ("Db5", "F5", "Db5", "G5", "Db5", "Ab5", "Db5", "Bb5", "Db5", "Ab5", "Db5", "G5", "Db5", "F5", "E5", "Db5"),
        # Sweeping Phrygian arpeggio bursts
        ("C4", "E4", "G4", "Bb4", "C5", "E5", "G5", "Bb5", "Ab5", "F5", "Db5", "Ab4", "F4", "Db4", "E4", "G4"),
        ("C5", "Db5", "E5", "F5", "G5", "Ab5", "Bb5", "C6", "Bb5", "Ab5", "G5", "Ab5", "Bb5", "C6", "Db6", "C6"),
    )
    for b_idx, run in enumerate(shred_bars):
        bar_0 = 8 + b_idx
        for st, note_name in enumerate(run):
            art = "accent" if (st % 4 == 0) else "open"
            vel = 1.04 if (st % 4 == 0) else 0.94
            _place(bar_0, st, note_name, art, 1.05, vel)

    # Movement III (Bars 89-96, local bars 16..23): Climactic soaring peak, pinch harmonics & dive slide
    mov3: tuple[tuple[int, int, str, str, float, float, dict], ...] = (
        (16, 0, "C6", "accent", 6.0, 1.12, {"vibrato_depth": 0.40}),
        (16, 6, "Bb5", "open", 2.0, 1.04, {}),
        (16, 8, "Ab5", "open", 4.0, 1.08, {"vibrato_depth": 0.36}),
        (16, 12, "G5", "open", 4.0, 1.06, {"vibrato_depth": 0.32}),
        (17, 0, "Bb5", "accent", 4.0, 1.10, {"bend_semitones": 2.0, "vibrato_depth": 0.42}),
        (17, 4, "Ab5", "open", 2.0, 1.04, {}),
        (17, 6, "G5", "open", 2.0, 1.04, {}),
        (17, 8, "F5", "open", 4.0, 1.06, {"vibrato_depth": 0.34}),
        (17, 12, "E5", "open", 4.0, 1.04, {"vibrato_depth": 0.32}),
        (18, 0, "F5", "open", 2.0, 1.04, {}),
        (18, 2, "G5", "open", 2.0, 1.06, {}),
        (18, 4, "Ab5", "open", 2.0, 1.08, {}),
        (18, 6, "Bb5", "open", 2.0, 1.08, {}),
        (18, 8, "C6", "accent", 6.5, 1.14, {"bend_semitones": 1.0, "vibrato_depth": 0.45}),
        (19, 0, "G5", "pinch", 6.0, 1.12, {"harmonic_mult": 2.0, "vibrato_depth": 0.50}),
        (19, 8, "Ab5", "open", 2.0, 1.04, {}),
        (19, 10, "G5", "open", 2.0, 1.04, {}),
        (19, 12, "F5", "open", 2.0, 1.04, {}),
        (19, 14, "E5", "open", 2.0, 1.04, {}),
        (20, 0, "Db5", "accent", 4.0, 1.08, {"vibrato_depth": 0.36}),
        (20, 4, "E5", "open", 4.0, 1.08, {"vibrato_depth": 0.36}),
        (20, 8, "G5", "open", 4.0, 1.10, {"bend_semitones": 1.0, "vibrato_depth": 0.38}),
        (20, 12, "C6", "accent", 4.0, 1.12, {"vibrato_depth": 0.40}),
        (21, 0, "C6", "open", 2.0, 1.08, {}),
        (21, 2, "Bb5", "open", 2.0, 1.06, {}),
        (21, 4, "Ab5", "open", 2.0, 1.06, {}),
        (21, 6, "G5", "open", 2.0, 1.06, {}),
        (21, 8, "F5", "open", 2.0, 1.04, {}),
        (21, 10, "E5", "open", 2.0, 1.04, {}),
        (21, 12, "Db5", "open", 2.0, 1.04, {}),
        (21, 14, "C5", "open", 2.0, 1.04, {}),
        (22, 0, "C5", "pinch", 8.0, 1.12, {"harmonic_mult": 2.0, "vibrato_depth": 0.52}),
        (22, 8, "G4", "open", 4.0, 1.04, {"vibrato_depth": 0.36}),
        (22, 12, "Db4", "accent", 4.0, 1.06, {}),
        (23, 0, "C5", "slide", 10.0, 1.08, {"slide_to": "C3"}),
    )
    for bar_0, st, note_name, art, dur_st, vel, kw in mov3:
        _place(bar_0, st, note_name, art, dur_st, vel, **kw)

    return _apply_lead_amp_rig(di, stereo_room=0.24)


# ---------------------------------------------------------------------------
# 7. Rage Ambience (100% Organic Tube-Amp Feedback, Pick Scrapes & Cab Roar)
# ---------------------------------------------------------------------------


def rage_amp_feedback_swell(
    bars: int = 8,
    base_note: str = "C3",
    swell_in: bool = True,
    seed: int = 8610,
) -> np.ndarray:
    """Raw tube-amp harmonic feedback bloom (guitar-to-cab acoustic resonance, zero synth pads)."""
    n = max(1, int(bars)) * SAMPLES_PER_BAR
    t = np.arange(n, dtype=np.float64) / float(SAMPLE_RATE)
    rng = np.random.default_rng(seed)

    f0 = freq_of(base_note)
    # Slowly drifting guitar-string acoustic feedback overtones (fundamental, 5th, 2nd & 3rd oct)
    wobble = 1.0 + 0.0025 * np.sin(2.0 * np.pi * 0.42 * t) + 0.0012 * np.sin(2.0 * np.pi * 5.6 * t)
    ph = np.cumsum(f0 * wobble) / float(SAMPLE_RATE)

    u = np.linspace(0.0, 1.0, n, dtype=np.float64)
    if swell_in:
        env_lo = np.power(u, 1.35)
        env_hi = np.power(np.clip((u - 0.25) / 0.75, 0.0, 1.0), 1.9)
    else:
        env_lo = np.exp(-u * 2.2)
        env_hi = np.sin(np.pi * np.clip(u, 0.0, 1.0)) * np.exp(-u * 1.1)

    # Tube heater / humbucker microphonic air hiss feeding into the preamp
    hiss = bandpass_filter(
        rng.standard_normal(n).astype(np.float32), 600.0, 4800.0, order=2, sample_rate=SAMPLE_RATE
    ).astype(np.float64)

    di_fb = (
        0.48 * np.sin(2.0 * np.pi * ph) * env_lo
        + 0.36 * np.sin(2.0 * np.pi * ph * 1.4983) * env_lo
        + 0.42 * np.sin(2.0 * np.pi * ph * 2.0) * env_hi
        + 0.30 * np.sin(2.0 * np.pi * ph * 3.0) * (env_hi * env_hi)
        + 0.055 * hiss * (0.25 + 0.75 * env_lo)
    ).astype(np.float32)

    amped = amp_cab_sim(
        di_fb,
        gain=8.4,
        tight_hz=180.0,
        sag=0.52,
        presence=0.68,
        mid_scoop=0.15,
        cab_hpf_hz=110.0,
        cab_lpf_hz=5400.0,
        output_gain=0.72,
        sample_rate=SAMPLE_RATE,
    )
    fade_edge = min(n // 8, int(0.08 * SAMPLE_RATE))
    if fade_edge > 1:
        amped[:fade_edge] *= np.linspace(0.0, 1.0, fade_edge, dtype=np.float32)
        amped[-fade_edge:] *= np.linspace(1.0, 0.0, fade_edge, dtype=np.float32)

    stereo = make_stereo_buffer(n)
    mix_into(stereo, amped, 0, gain=0.88, pan=-0.18 if swell_in else 0.14)
    return stereo_reverb_swell(
        stereo, wet_curve=0.38, feedback=0.76, damp=0.45, sample_rate=SAMPLE_RATE
    )


def rage_pick_scrape_1bar(seed: int = 8620) -> np.ndarray:
    """1-bar aggressive wound-string pick scrape dragged down low C through high-gain amp."""
    n = SAMPLES_PER_BAR
    rng = np.random.default_rng(seed)

    # Active over the final 2.5 beats of the bar leading right into the next section slam
    start = int(n * 0.36)
    span = n - start
    ts = np.arange(span, dtype=np.float64) / float(SAMPLE_RATE)
    u = np.linspace(0.0, 1.0, span, dtype=np.float64)

    # Wound-string ridges buzzing as pick edge slides down from bridge to nut (950 -> 210 Hz)
    f_ridge = 950.0 * np.power(210.0 / 950.0, u)
    ph = 2.0 * np.pi * np.cumsum(f_ridge) / float(SAMPLE_RATE)
    saw_ridge = 2.0 * ((ph / (2.0 * np.pi)) % 1.0) - 1.0
    grit = bandpass_filter(
        rng.standard_normal(span).astype(np.float32), 900.0, 4600.0, order=2, sample_rate=SAMPLE_RATE
    ).astype(np.float64)

    env = np.power(u, 0.85) * np.minimum(1.0, ts / 0.025)
    rel = min(span // 6, int(0.012 * SAMPLE_RATE))
    if rel > 1:
        env[-rel:] *= np.linspace(1.0, 0.0, rel)

    raw_seg = ((0.55 * saw_ridge + 0.45 * grit) * env).astype(np.float32)
    amped_seg = amp_cab_sim(
        raw_seg,
        gain=7.6,
        tight_hz=185.0,
        sag=0.30,
        presence=0.76,
        mid_scoop=0.18,
        cab_hpf_hz=140.0,
        cab_lpf_hz=5600.0,
        output_gain=0.82,
        sample_rate=SAMPLE_RATE,
    )

    di_full = make_mono_buffer(n)
    di_full[start : start + amped_seg.shape[0]] = amped_seg
    stereo = make_stereo_buffer(n)
    # Pan sweep subtly across center as pick rips down the neck
    pan_l = np.linspace(0.85, 0.55, n, dtype=np.float32)
    pan_r = np.linspace(0.55, 0.85, n, dtype=np.float32)
    stereo[:, 0] = di_full * pan_l
    stereo[:, 1] = di_full * pan_r
    return stereo_reverb_swell(
        stereo, wet_curve=0.22, feedback=0.65, damp=0.45, sample_rate=SAMPLE_RATE
    )


def rage_power_roar_4bars(seed: int = 8630) -> np.ndarray:
    """4-bar low-slung 4x12 cab room roar & sympathetic Drop-C resonance for breakdown rage."""
    n = 4 * SAMPLES_PER_BAR
    c2_ring = synth_metal_guitar(
        freq_of("C2"),
        duration=n / float(SAMPLE_RATE),
        articulation="open",
        chord_mode="power",
        velocity=0.90,
        seed=seed,
        sample_rate=SAMPLE_RATE,
    )[:n]
    amped = amp_cab_sim(
        c2_ring,
        gain=7.5,
        tight_hz=160.0,
        sag=0.50,
        presence=0.42,
        mid_scoop=0.35,
        cab_hpf_hz=110.0,
        cab_lpf_hz=3800.0,
        output_gain=0.62,
        sample_rate=SAMPLE_RATE,
    )
    # Gentle breathing swell peaking into Bars 3-4 without cluttering chug transients
    u = np.linspace(0.0, 1.0, n, dtype=np.float32)
    swell = (0.35 + 0.65 * np.sin(np.pi * u)).astype(np.float32)
    stereo = make_stereo_buffer(n)
    mix_into(stereo, amped * swell, 0, gain=0.72, pan=0.0)
    return stereo_reverb_swell(
        stereo, wet_curve=0.48, feedback=0.78, damp=0.50, sample_rate=SAMPLE_RATE
    )


def rage_outro_feedback_decay_8bars(seed: int = 8640) -> np.ndarray:
    """Bars 145-152: Sustained open Drop-C roar blooming into howling tube feedback & dying out."""
    n = 8 * SAMPLES_PER_BAR
    t = np.arange(n, dtype=np.float64) / float(SAMPLE_RATE)
    u = np.linspace(0.0, 1.0, n, dtype=np.float64)
    rng = np.random.default_rng(seed)

    # Bloom from low C3/G3 chord roar into screaming G4/C5 harmonic tube feedback, then fade out
    f_c3 = freq_of("C3")
    drift = 1.0 + 0.003 * np.sin(2.0 * np.pi * 0.35 * t) + 0.0018 * np.sin(2.0 * np.pi * 5.2 * t)
    ph = np.cumsum(f_c3 * drift) / float(SAMPLE_RATE)

    bloom_mid = np.sin(np.pi * np.clip(u / 0.85, 0.0, 1.0)) * np.exp(-u * 0.95)
    bloom_hi = np.power(np.clip((u - 0.14) / 0.50, 0.0, 1.0), 1.6) * np.exp(-np.maximum(0.0, u - 0.35) * 2.6)
    hiss = bandpass_filter(
        rng.standard_normal(n).astype(np.float32), 700.0, 5200.0, order=2, sample_rate=SAMPLE_RATE
    ).astype(np.float64)

    di = (
        0.44 * np.sin(2.0 * np.pi * ph) * bloom_mid
        + 0.42 * np.sin(2.0 * np.pi * ph * 1.4983) * bloom_mid
        + 0.56 * np.sin(2.0 * np.pi * ph * 3.0) * bloom_hi
        + 0.36 * np.sin(2.0 * np.pi * ph * 4.0) * (bloom_hi * bloom_hi)
        + 0.045 * hiss * bloom_mid
    ).astype(np.float32)

    amped = amp_cab_sim(
        di,
        gain=8.6,
        tight_hz=165.0,
        sag=0.55,
        presence=0.66,
        mid_scoop=0.16,
        cab_hpf_hz=95.0,
        cab_lpf_hz=5400.0,
        output_gain=0.80,
        sample_rate=SAMPLE_RATE,
    )
    # Clean organic decay to silence by Bar 152 end
    tail_fade = min(n // 2, int(3.0 * SAMPLE_RATE))
    amped[-tail_fade:] *= (
        0.5 * (1.0 + np.cos(np.linspace(0.0, np.pi, tail_fade, dtype=np.float32)))
    )

    stereo = make_stereo_buffer(n)
    mix_into(stereo, amped, 0, gain=0.92, pan=0.06)
    return stereo_reverb_swell(
        stereo,
        wet_curve=np.linspace(0.28, 0.58, n, dtype=np.float32),
        feedback=0.80,
        damp=0.46,
        sample_rate=SAMPLE_RATE,
    )
