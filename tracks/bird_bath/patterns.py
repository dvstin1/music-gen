# SPDX-License-Identifier: CC-BY-SA-4.0
# Copyright 2026 Dustin Massop
"""Phase-locked Risset voices, G-minor/Dorian motifs & 5-voice percussion kit for Bird Bath.

Every melodic, harmonic, and percussive element rides directly on analytical
descending Risset phase streams (0.5x, 1x, 2x, 4x) via ``time_for_phase(...)``:
- ``synth_phase_breathing_bass``: 1x phase-locked <240 Hz breathing bass pulses.
- ``synth_phase_chord_swell``: 0.5x phase-pulsed harmonic swells & broken-chord blooms.
- ``generate_raindrop_events``: 2x phase-locked mod-3/div-3 raindrop triad plucks.
- 5-voice G-minor percussion ensemble: pillowy low kick (65-82 Hz), tuned melodic
  hand-drums/toms (G2=98.0 Hz, D3=146.8 Hz, F3=174.6 Hz with 1.45x->1.0x 22 ms skin
  drop), muted rimshot/clave (950-1450 Hz), soft brushed closed hi-hat, and subtle
  filtered shaker/brush swells arranged in a syncopated multi-bar phase groove.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Optional

import numpy as np

from config import SAMPLE_RATE, midi_to_freq, note_to_midi
from synth import (
    bandpass_filter,
    highpass_filter,
    lowpass_filter,
    lowpass_sweep,
    make_stereo_buffer,
    mix_into,
    soft_clip,
    stereo_chorus_phaser,
    synth_hihat,
    synth_shaker,
)

# ---------------------------------------------------------------------------
# Harmonic Progression: G Minor / Dorian (Gm7 -> Dm7 -> Fmaj7 -> Cadd9)
# ---------------------------------------------------------------------------

BASS_PROGRESSION: tuple[str, ...] = ("G2", "D2", "F2", "C2")
BASS_LPF_HZ: float = 220.0  # Strictly < 240 Hz warm breathing bass

CHORD_PROGRESSION: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("Gm7", ("G2", "D3", "F3", "Bb3")),
    ("Dm7", ("D2", "A2", "C3", "F3")),
    ("Fmaj7", ("F2", "C3", "E3", "A3")),
    ("Cadd9", ("C2", "G2", "D3", "E3")),
)

# Consonant chord triad specs per bar % 4: (base_root_note, (0, 3|4, 7))
CHORD_TRIAD_SPECS: tuple[tuple[str, tuple[int, int, int]], ...] = (
    ("G3", (0, 3, 7)),  # Gm triad
    ("D3", (0, 3, 7)),  # Dm triad
    ("F3", (0, 4, 7)),  # F major triad
    ("C3", (0, 4, 7)),  # C major triad
)

# ---------------------------------------------------------------------------
# Risset Water-Droplet Thinning & Raindrop Pluck Constants
# ---------------------------------------------------------------------------

RISSET_4X_GAIN_SCALE: float = 0.60  # ~40% softer overall mix gain on 4x layer
RISSET_ATTACK_RANGE_S: tuple[float, float] = (0.012, 0.018)
RISSET_LPF_HZ: float = 3100.0  # Strict rolloff below ~3.2 kHz

RAINDROP_SEED: int = 40503
RAINDROP_REST_PROB: float = 0.50  # Generous open rests on 2x descending beats

# G Minor / Dorian call-and-response lead phrases locked to 1x descending beats
# Tuple: (beat_offset_1x, note_name, duration_beats_1x, slide_from_note)
LEAD_CALL_A: tuple[tuple[float, str, float, Optional[str]], ...] = (
    (0.0, "D5", 1.8, None),
    (4.5, "A4", 1.7, "C5"),
    (8.0, "C5", 2.0, None),
    (12.5, "G4", 1.9, "A4"),
)

LEAD_CALL_B: tuple[tuple[float, str, float, Optional[str]], ...] = (
    (0.0, "Bb4", 1.7, None),
    (2.0, "D5", 1.1, None),
    (4.5, "C5", 1.8, "D5"),
    (8.5, "A4", 1.9, None),
    (12.0, "G4", 2.0, "A4"),
)

LEAD_CALL_BREAKDOWN: tuple[tuple[float, str, float, Optional[str]], ...] = (
    (0.0, "D5", 2.4, None),
    (8.0, "C5", 2.4, "D5"),
)

LEAD_CALL_OUTRO: tuple[tuple[float, str, float, Optional[str]], ...] = (
    (0.0, "D5", 2.5, None),
    (8.0, "G4", 2.5, "A4"),
)


# ---------------------------------------------------------------------------
# 1. Phase-Offset Risset Water-Droplet Layer Gate & Voice
# ---------------------------------------------------------------------------


def risset_layer_phase_gate(oct_idx: int, tick: int, u: float) -> float:
    """Return Fold4Wrap5-inspired phase-shifted envelope gate in [0, 1] for Risset layers."""
    u_clamped = max(0.0, min(1.0, float(u)))
    if oct_idx <= 0:
        return 1.0

    if oct_idx == 1:
        threshold = 2 if u_clamped < 0.45 else 1
        if (tick + 2) % 6 <= threshold:
            return 0.0
        slow_ease = 0.55 + 0.45 * (0.5 * (1.0 - math.cos(math.pi * u_clamped)))
        return float(slow_ease)

    if u_clamped < 0.50:
        return 0.0
    if (tick + 3) % 8 <= 3:
        return 0.0
    ramp_frac = min(1.0, (u_clamped - 0.50) / 0.18)
    fade_in = 0.5 * (1.0 - math.cos(math.pi * ramp_frac))
    return float(fade_in * RISSET_4X_GAIN_SCALE)


def synth_water_droplet_voice(
    freq: float,
    duration: float = 0.24,
    attack_s: float = 0.015,
    brightness: float = 0.20,
    cutoff_hz: float = RISSET_LPF_HZ,
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    """Synthesize a calm Risset water-droplet voice (12-18 ms attack, <3.2 kHz LP)."""
    n = max(1, int(round(duration * sample_rate)))
    t = np.arange(n, dtype=np.float64) / float(sample_rate)

    f_curve = float(freq) * (1.0 + 0.055 * np.exp(-t / 0.018))
    phase = 2.0 * np.pi * np.cumsum(f_curve) / float(sample_rate)
    frac = (phase / (2.0 * np.pi)) % 1.0
    tri = 4.0 * np.abs(frac - 0.5) - 1.0

    overtone = float(np.clip(brightness, 0.0, 0.45))
    wave = (
        0.70 * np.sin(phase)
        + 0.20 * tri
        + overtone * 0.55 * np.sin(2.0 * phase) * np.exp(-t / max(0.035, duration * 0.28))
    )

    att_s = float(np.clip(attack_s, RISSET_ATTACK_RANGE_S[0], RISSET_ATTACK_RANGE_S[1]))
    att_n = max(1, min(n // 2, int(round(att_s * sample_rate))))
    attack = np.ones(n, dtype=np.float64)
    attack[:att_n] = 0.5 * (1.0 - np.cos(np.pi * np.linspace(0.0, 1.0, att_n)))

    decay = 0.45 * np.exp(-t / max(0.035, duration * 0.24)) + 0.55 * np.exp(
        -t / max(0.070, duration * 0.48)
    )
    env = attack * decay
    fade_len = min(n // 4, int(round(0.018 * sample_rate)))
    if fade_len > 1:
        env[-fade_len:] *= np.linspace(1.0, 0.0, fade_len)

    raw = (wave * env).astype(np.float32)
    warm = lowpass_filter(
        raw,
        cutoff_hz=min(float(cutoff_hz), 3150.0),
        order=4,
        sample_rate=sample_rate,
    )
    return (warm * np.float32(0.68)).astype(np.float32)


# ---------------------------------------------------------------------------
# 2. Phase-Locked Breathing Bass (1x) & Harmonic Swells (0.5x)
# ---------------------------------------------------------------------------


def synth_phase_breathing_bass(
    freq: float,
    duration: float,
    cutoff_hz: float = BASS_LPF_HZ,
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    """Warm, low-passed (< 240 Hz) bass pulse whose attack/release stretch with duration."""
    n = max(1, int(round(duration * sample_rate)))
    t = np.arange(n, dtype=np.float64) / float(sample_rate)

    phase = 2.0 * np.pi * float(freq) * t
    frac = (float(freq) * t) % 1.0
    tri = 4.0 * np.abs(frac - 0.5) - 1.0

    body = (
        0.74 * np.sin(phase)
        + 0.17 * np.sin(2.0 * phase)
        + 0.09 * tri
    ).astype(np.float32)

    filtered = lowpass_filter(
        body,
        cutoff_hz=min(float(cutoff_hz), 235.0),
        order=4,
        sample_rate=sample_rate,
    )

    # Phase-proportional breathing envelope: attack (~14%) + smooth release (~38%)
    att_n = max(8, min(n // 3, int(round(duration * 0.14 * sample_rate))))
    rel_n = max(16, min(n // 2, int(round(duration * 0.38 * sample_rate))))
    env = np.ones(n, dtype=np.float64)
    env[:att_n] = 0.5 * (1.0 - np.cos(np.pi * np.linspace(0.0, 1.0, att_n)))
    env[-rel_n:] *= 0.5 * (1.0 + np.cos(np.pi * np.linspace(0.0, 1.0, rel_n)))

    return (soft_clip(filtered * env.astype(np.float32), drive=1.14) * np.float32(0.42)).astype(
        np.float32
    )


def synth_phase_chord_swell(
    chord_freqs: tuple[float, ...] | list[float],
    duration: float,
    start_cutoff_hz: float = 420.0,
    end_cutoff_hz: float = 1120.0,
    broken_stagger_s: float = 0.0,
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    """Risset-phase-synced chord swell / broken-chord pulse blooming cleanly over duration."""
    n = max(1, int(round(duration * sample_rate)))
    t = np.arange(n, dtype=np.float64) / float(sample_rate)
    stereo = make_stereo_buffer(n)

    if not chord_freqs:
        return stereo

    num_notes = len(chord_freqs)
    per_voice = 0.50 / math.sqrt(float(num_notes))
    stagger_step = max(0.0, float(broken_stagger_s))

    for idx, freq in enumerate(chord_freqs):
        base_pan = -0.44 + 0.88 * (idx / max(1.0, float(num_notes - 1)))
        note_delay_n = min(n // 3, int(round(idx * stagger_step * sample_rate)))
        rem_n = n - note_delay_n
        if rem_n < 16:
            continue

        t_loc = t[:rem_n]
        u_loc = np.linspace(0.0, 1.0, rem_n, dtype=np.float64)
        # Organic breathing bloom-and-fade bell envelope (zero flat static sustain)
        swell_env = (np.sin(np.pi * u_loc) ** 1.35).astype(np.float32)

        for detune, pan_off in ((0.9968, -0.12), (1.0032, 0.12)):
            frac = (float(freq) * detune * t_loc) % 1.0
            saw = 2.0 * frac - 1.0
            tri = 4.0 * np.abs(frac - 0.5) - 1.0
            voice = (0.34 * saw + 0.66 * tri).astype(np.float32) * swell_env
            mix_into(stereo, voice, note_delay_n, gain=per_voice * 0.56, pan=base_pan + pan_off)

    swept = lowpass_sweep(
        stereo,
        start_hz=start_cutoff_hz,
        end_hz=end_cutoff_hz,
        order=3,
        sample_rate=sample_rate,
    )
    chorused = stereo_chorus_phaser(
        swept, rate_hz=0.26, depth_ms=3.0, base_delay_ms=8.5, mix=0.34, sample_rate=sample_rate
    )
    return (chorused * np.float32(0.84)).astype(np.float32)


# ---------------------------------------------------------------------------
# 3. 2x Descending Phase Raindrop Plucks (n % 3 & n // 3)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RaindropEvent:
    """Single deterministic raindrop pluck placed on a 2x descending Risset beat."""

    phi_beats: float       # Base 1x phase coordinate (phi_2x / 2.0)
    span_beats: float      # Phase-proportional note length in base 1x beats
    midi_note: int
    freq_hz: float
    velocity: float
    pan: float
    n_val: int


def map_raindrop_n_to_midi(
    n_val: int,
    root_midi: int,
    triad_intervals: tuple[int, int, int],
) -> int:
    """Map integer ``n_val in 0..11`` via ``n % 3`` (triad) and ``((n // 3) % 3) * 12``."""
    n_int = int(n_val)
    interval = triad_intervals[n_int % 3]
    octave_shift = ((n_int // 3) % 3) * 12
    return int(root_midi + interval + octave_shift)


def generate_raindrop_events(
    max_phi_beats: float,
    rest_prob: float = RAINDROP_REST_PROB,
    seed: int = RAINDROP_SEED,
) -> list[RaindropEvent]:
    """Generate sparse mod-3/div-3 raindrop plucks locked strictly to 2x descending beats."""
    rng = np.random.default_rng(seed)
    num_2x_beats = int(math.ceil(max(0.0, float(max_phi_beats)) * 2.0))
    events: list[RaindropEvent] = []

    for beat_2x in range(num_2x_beats):
        if float(rng.random()) < rest_prob:
            continue

        phi = beat_2x * 0.5  # Exact 2x stream beat coordinate in base 1x phase
        bar_idx = int(phi // 4.0)
        root_name, triad_intervals = CHORD_TRIAD_SPECS[bar_idx % len(CHORD_TRIAD_SPECS)]
        n_val = int(rng.integers(0, 12))
        midi_note = map_raindrop_n_to_midi(n_val, note_to_midi(root_name), triad_intervals)
        oct_tier = (n_val // 3) % 3

        base_vel = float(rng.uniform(0.46, 0.72))
        vel = base_vel * (0.76 if oct_tier == 2 else (0.90 if oct_tier == 1 else 1.0))
        span_beats = float(rng.uniform(0.70, 1.15))
        pan = float(rng.uniform(-0.46, 0.46))

        events.append(
            RaindropEvent(
                phi_beats=phi,
                span_beats=span_beats,
                midi_note=midi_note,
                freq_hz=midi_to_freq(midi_note),
                velocity=vel,
                pan=pan,
                n_val=n_val,
            )
        )

    return events


def synth_raindrop_bell(
    freq: float,
    duration: float = 0.72,
    attack_s: float = 0.015,
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    """Soft bell-like sine/triangle raindrop pluck with phase-proportional decay."""
    n = max(1, int(round(duration * sample_rate)))
    t = np.arange(n, dtype=np.float64) / float(sample_rate)

    phase = 2.0 * np.pi * float(freq) * t
    frac = (float(freq) * t) % 1.0
    tri = 4.0 * np.abs(frac - 0.5) - 1.0

    bell = (
        0.64 * np.sin(phase)
        + 0.22 * tri
        + 0.10 * np.sin(2.0 * phase) * np.exp(-t / 0.11)
        + 0.04 * np.sin(3.0 * phase) * np.exp(-t / 0.045)
    )

    att_s = float(np.clip(attack_s, RISSET_ATTACK_RANGE_S[0], RISSET_ATTACK_RANGE_S[1]))
    att_n = max(1, min(n // 2, int(round(att_s * sample_rate))))
    attack = np.ones(n, dtype=np.float64)
    attack[:att_n] = 0.5 * (1.0 - np.cos(np.pi * np.linspace(0.0, 1.0, att_n)))

    decay = 0.38 * np.exp(-t / max(0.09, duration * 0.18)) + 0.62 * np.exp(
        -t / max(0.16, duration * 0.48)
    )
    env = attack * decay
    fade_len = min(n // 4, int(round(0.025 * sample_rate)))
    if fade_len > 1:
        env[-fade_len:] *= np.linspace(1.0, 0.0, fade_len)

    warm = lowpass_filter(
        (bell * env).astype(np.float32),
        cutoff_hz=2750.0,
        order=3,
        sample_rate=sample_rate,
    )
    return (warm * np.float32(0.58)).astype(np.float32)


# ---------------------------------------------------------------------------
# 4. 5-Voice G-Minor Percussion Ensemble & Multi-Bar Syncopated Phase Groove
# ---------------------------------------------------------------------------

PERC_KIT_SEED: int = 7201
PERC_STREAM_RATE: float = 1.0  # Syncopated groove locked to primary 1x Risset stream

# G Minor melodic hand-drum / tom tuning (Hz)
TOM_TUNING_HZ: dict[str, float] = {
    "G2": 98.0,
    "D3": 146.8,
    "F3": 174.6,
}

# Velocity accent template passed to groovebox.humanize_grid()
PERC_VELOCITY_ACCENTS: tuple[float, ...] = (
    0.96,
    0.58,
    0.76,
    0.66,
    0.84,
    0.60,
    0.80,
    0.64,
    0.92,
    0.58,
    0.84,
    0.66,
    0.86,
    0.62,
    0.78,
    0.64,
)

# Multi-bar syncopated 1x phase groove across Bars 0, 1, 2 of each 4-bar (16-beat) Risset
# cycle; Bar 3 (beats 12..16, slowest tail of cycle) stays open for breathing room.
# Entry tuple: (step_16th, voice_id, base_gain, prob, pan)
PERC_SYNCOPATED_BARS: tuple[tuple[tuple[int, str, float, float, float], ...], ...] = (
    # Bar 0 — Grounded Call Groove (Kick + G2/D3 Toms + Off-Beat Clave + Brushed Hat)
    (
        (0, "kick_lo", 0.96, 1.00, 0.00),
        (2, "hat_acc", 0.34, 0.84, 0.18),
        (4, "rim_hi", 0.44, 0.82, -0.22),
        (6, "tom_g2", 0.78, 0.88, -0.14),
        (7, "hat_soft", 0.26, 0.56, 0.22),
        (10, "kick_lo", 0.84, 0.90, 0.00),
        (10, "hat_acc", 0.32, 0.82, -0.18),
        (12, "tom_d3", 0.74, 0.84, 0.16),
        (14, "rim_lo", 0.38, 0.74, 0.24),
        (15, "hat_soft", 0.24, 0.58, -0.20),
    ),
    # Bar 1 — Melodic Tom Dialogue (G2 -> D3 -> F3 -> G2 + Syncopated Clave + Swell)
    (
        (0, "kick_lo", 0.94, 1.00, 0.00),
        (2, "hat_acc", 0.32, 0.82, 0.16),
        (3, "rim_lo", 0.36, 0.70, -0.24),
        (4, "tom_d3", 0.74, 0.86, 0.14),
        (6, "hat_soft", 0.26, 0.62, -0.18),
        (7, "tom_f3", 0.70, 0.78, 0.22),
        (8, "swell", 0.34, 0.85, 0.00),
        (10, "hat_acc", 0.32, 0.80, 0.20),
        (11, "kick_hi", 0.76, 0.76, 0.00),
        (12, "rim_hi", 0.42, 0.82, -0.20),
        (14, "tom_g2", 0.80, 0.90, -0.14),
        (14, "hat_soft", 0.24, 0.60, 0.18),
    ),
    # Bar 2 — Spacious Decelerating Resolution (Double-Kick Anchor + Tom Answer + Swell)
    (
        (0, "kick_lo", 0.98, 1.00, 0.00),
        (2, "hat_acc", 0.30, 0.78, 0.18),
        (4, "rim_hi", 0.40, 0.76, -0.22),
        (5, "tom_f3", 0.68, 0.74, 0.20),
        (6, "hat_soft", 0.24, 0.56, -0.18),
        (8, "kick_lo", 0.88, 0.92, 0.00),
        (8, "swell", 0.38, 0.90, 0.00),
        (10, "kick_hi", 0.74, 0.78, 0.00),
        (10, "hat_acc", 0.28, 0.72, 0.20),
        (12, "tom_d3", 0.72, 0.82, 0.14),
        (14, "tom_g2", 0.78, 0.86, -0.16),
    ),
    # Bar 3 — Open Negative-Space Rest (beats 12..16 breathe wide open at cycle bottom)
    (
        (0, "swell", 0.26, 0.55, 0.00),
    ),
)


def percussion_cycle_is_active(cycle_idx: int) -> bool:
    """Return False on every 4th cycle to preserve macro breathing space across the arc."""
    return (int(cycle_idx) % 4) != 1


def synth_soft_low_kick(
    body_hz: float = 74.0,
    duration: float = 0.40,
    attack_s: float = 0.010,
    cutoff_hz: float = 260.0,
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    """Voice 1: Pillowy soft low kick drum (~65-82 Hz, gentle 10 ms attack)."""
    n = max(1, int(round(duration * sample_rate)))
    t = np.arange(n, dtype=np.float64) / float(sample_rate)

    base_f = float(np.clip(body_hz, 64.0, 84.0))
    f_curve = base_f * (1.0 + 0.72 * np.exp(-t / 0.028))
    phase = 2.0 * np.pi * np.cumsum(f_curve) / float(sample_rate)

    core = (0.84 * np.sin(phase) + 0.16 * np.sin(2.0 * phase) * np.exp(-t / 0.045)).astype(
        np.float32
    )
    att_s = float(np.clip(attack_s, 0.008, 0.015))
    att_n = max(1, min(n // 3, int(round(att_s * sample_rate))))
    attack = np.ones(n, dtype=np.float64)
    attack[:att_n] = 0.5 * (1.0 - np.cos(np.pi * np.linspace(0.0, 1.0, att_n)))

    decay = 0.36 * np.exp(-t / 0.090) + 0.64 * np.exp(-t / max(0.15, duration * 0.56))
    env = (attack * decay).astype(np.float32)
    fade_len = min(n // 4, int(round(0.032 * sample_rate)))
    if fade_len > 1:
        env[-fade_len:] *= np.linspace(1.0, 0.0, fade_len, dtype=np.float32)

    warm = lowpass_filter(
        core * env,
        cutoff_hz=min(float(cutoff_hz), 280.0),
        order=4,
        sample_rate=sample_rate,
    )
    return (soft_clip(warm * np.float32(1.18), drive=1.42) * np.float32(0.90)).astype(np.float32)


def synth_tuned_hand_tom(
    body_hz: float = 98.0,
    duration: float = 0.32,
    attack_s: float = 0.010,
    cutoff_hz: float = 1050.0,
    seed: int = PERC_KIT_SEED,
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    """Voice 2: Tuned G-minor melodic hand-drum/tom with 1.45x->1.0x 22 ms skin pitch-drop."""
    n = max(1, int(round(duration * sample_rate)))
    t = np.arange(n, dtype=np.float64) / float(sample_rate)
    rng = np.random.default_rng(seed)

    base_f = float(np.clip(body_hz, 85.0, 200.0))
    # Physical drumhead tension drop: 1.45x -> 1.0x settling smoothly over 22 ms
    drop_prog = np.clip(t / 0.022, 0.0, 1.0)
    f_curve = base_f * (1.0 + 0.45 * np.exp(-4.2 * drop_prog) * (1.0 - drop_prog))
    phase = 2.0 * np.pi * np.cumsum(f_curve) / float(sample_rate)

    shell = (
        0.76 * np.sin(phase)
        + 0.16 * np.sin(1.58 * phase) * np.exp(-t / 0.045)
        + 0.08 * np.sin(2.0 * phase) * np.exp(-t / 0.032)
    ).astype(np.float32)
    palm_noise = bandpass_filter(
        rng.standard_normal(n).astype(np.float32),
        220.0,
        880.0,
        order=2,
        sample_rate=sample_rate,
    ) * np.exp(-t / 0.016).astype(np.float32)

    att_n = max(1, min(n // 3, int(round(float(np.clip(attack_s, 0.006, 0.014)) * sample_rate))))
    attack = np.ones(n, dtype=np.float64)
    attack[:att_n] = 0.5 * (1.0 - np.cos(np.pi * np.linspace(0.0, 1.0, att_n)))
    decay = 0.36 * np.exp(-t / 0.075) + 0.64 * np.exp(-t / max(0.12, duration * 0.54))
    env = (attack * decay).astype(np.float32)
    fade_len = min(n // 4, int(round(0.024 * sample_rate)))
    if fade_len > 1:
        env[-fade_len:] *= np.linspace(1.0, 0.0, fade_len, dtype=np.float32)

    raw = (shell + palm_noise * np.float32(0.14)) * env
    warm = lowpass_filter(raw, cutoff_hz=float(cutoff_hz), order=4, sample_rate=sample_rate)
    return (soft_clip(warm * np.float32(1.18), drive=1.45) * np.float32(0.84)).astype(np.float32)


def synth_muted_rim_clave(
    pitch_hz: float = 1180.0,
    duration: float = 0.046,
    seed: int = 7501,
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    """Voice 3: Crisp, short woody muted rimshot / clave tap (~950-1450 Hz)."""
    n = max(1, int(round(duration * sample_rate)))
    t = np.arange(n, dtype=np.float64) / float(sample_rate)
    rng = np.random.default_rng(seed)

    f0 = float(np.clip(pitch_hz, 950.0, 1450.0))
    wood = (
        0.66 * np.sin(2.0 * np.pi * f0 * t)
        + 0.34 * np.sin(2.0 * np.pi * (f0 * 1.54) * t) * np.exp(-t / 0.008)
    ).astype(np.float32)
    stick = bandpass_filter(
        rng.standard_normal(n).astype(np.float32),
        1050.0,
        3400.0,
        order=2,
        sample_rate=sample_rate,
    )
    raw = wood * np.float32(0.72) + stick * np.float32(0.28)

    att_n = max(1, min(n // 3, int(round(0.0025 * sample_rate))))
    attack = np.ones(n, dtype=np.float64)
    attack[:att_n] = 0.5 * (1.0 - np.cos(np.pi * np.linspace(0.0, 1.0, att_n)))
    env = (attack * np.exp(-t / 0.013)).astype(np.float32)
    fade_n = min(n // 4, int(round(0.008 * sample_rate)))
    if fade_n > 1:
        env[-fade_n:] *= np.linspace(1.0, 0.0, fade_n, dtype=np.float32)

    shaped = bandpass_filter(raw * env, 750.0, 3400.0, order=2, sample_rate=sample_rate)
    return (shaped * np.float32(0.56)).astype(np.float32)


def synth_soft_brushed_hat(
    duration: float = 0.068,
    velocity: float = 1.0,
    is_accent: bool = False,
    seed: int = 7301,
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    """Voice 4: Soft, warmly damped brushed closed hi-hat for off-beat shimmer."""
    shaker = synth_shaker(duration=duration, velocity=1.0, seed=seed, sample_rate=sample_rate)
    hat = synth_hihat(
        duration=max(0.038, duration * 0.85),
        is_open=False,
        velocity=1.0,
        seed=seed + 17,
        sample_rate=sample_rate,
    )
    n = max(shaker.shape[0], hat.shape[0])
    mix = np.zeros(n, dtype=np.float32)
    mix[: shaker.shape[0]] += shaker * np.float32(0.74)
    mix[: hat.shape[0]] += hat * np.float32(0.26)

    damped = highpass_filter(mix, cutoff_hz=3600.0, order=3, sample_rate=sample_rate)
    damped = lowpass_filter(damped, cutoff_hz=8600.0, order=3, sample_rate=sample_rate)

    att_ms = 5.0 if is_accent else 8.0
    att_n = max(1, min(n // 2, int(round((att_ms / 1000.0) * sample_rate))))
    if att_n > 1:
        ramp = 0.5 * (1.0 - np.cos(np.pi * np.linspace(0.0, 1.0, att_n)))
        damped[:att_n] *= ramp.astype(np.float32)
    fade_n = min(n // 4, int(round(0.012 * sample_rate)))
    if fade_n > 1:
        damped[-fade_n:] *= np.linspace(1.0, 0.0, fade_n, dtype=np.float32)

    gain = (0.52 if is_accent else 0.38) * float(np.clip(velocity, 0.1, 1.2))
    return (damped * np.float32(gain)).astype(np.float32)


def synth_brush_shaker_swell(
    duration: float = 0.45,
    velocity: float = 1.0,
    seed: int = 7601,
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    """Voice 5: Subtle filtered shaker / brush swell for wider decelerating intervals."""
    n = max(16, int(round(duration * sample_rate)))
    rng = np.random.default_rng(seed)
    noise = rng.standard_normal(n).astype(np.float32)
    filtered = bandpass_filter(noise, 2800.0, 7600.0, order=2, sample_rate=sample_rate)

    u = np.linspace(0.0, 1.0, n, dtype=np.float64)
    # Soft diamond brush swell peaking around 45% of the decelerating interval
    rise = np.clip(u / 0.45, 0.0, 1.0)
    fall = np.clip((1.0 - u) / 0.55, 0.0, 1.0)
    env = np.where(
        u <= 0.45,
        0.5 * (1.0 - np.cos(np.pi * rise)),
        0.5 * (1.0 - np.cos(np.pi * fall)),
    ).astype(np.float32)
    return (filtered * env * np.float32(0.18 * float(np.clip(velocity, 0.1, 1.2)))).astype(
        np.float32
    )


__all__ = [
    "BASS_LPF_HZ",
    "BASS_PROGRESSION",
    "CHORD_PROGRESSION",
    "CHORD_TRIAD_SPECS",
    "LEAD_CALL_A",
    "LEAD_CALL_B",
    "LEAD_CALL_BREAKDOWN",
    "LEAD_CALL_OUTRO",
    "PERC_KIT_SEED",
    "PERC_STREAM_RATE",
    "PERC_SYNCOPATED_BARS",
    "PERC_VELOCITY_ACCENTS",
    "RAINDROP_REST_PROB",
    "RAINDROP_SEED",
    "RISSET_4X_GAIN_SCALE",
    "RISSET_ATTACK_RANGE_S",
    "RISSET_LPF_HZ",
    "RaindropEvent",
    "TOM_TUNING_HZ",
    "generate_raindrop_events",
    "map_raindrop_n_to_midi",
    "percussion_cycle_is_active",
    "risset_layer_phase_gate",
    "synth_brush_shaker_swell",
    "synth_muted_rim_clave",
    "synth_phase_breathing_bass",
    "synth_phase_chord_swell",
    "synth_raindrop_bell",
    "synth_soft_brushed_hat",
    "synth_soft_low_kick",
    "synth_tuned_hand_tom",
    "synth_water_droplet_voice",
]
