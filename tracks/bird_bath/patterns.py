# SPDX-License-Identifier: CC-BY-SA-4.0
# Copyright 2026 Dustin Massop
"""Calm, spacious Fold4Wrap5-inspired pattern & voice generators for Bird Bath.

Provides:
- Phase-offset Risset layer thinning gates (`2x` and `4x`) that fade out `4x`
  completely during the faster half of each Risset cycle and keep its overall
  mix gain ~40% softer, preventing high-speed swarming.
- Soft water-droplet / bell voices with gentle 12-18 ms attack ramps and
  strict low-pass rolloff below 3.2 kHz.
- Deterministic modulo-3 / div-3 (`n % 3` & `n // 3`) sparse octave raindrop
  triad generator (`n in 0..11` on `8n` steps, ~45% rest probability).
- Warm low-passed (< 240 Hz) whole-note (`1n`) bass anchor (`G2 -> D2 -> F2 -> C2`).
- Minimal 4-slice soft percussion (`[0, 2, 4, 5]`) stepping down from `16n` to
  `8n` via a phase-offset threshold during slower passages.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Optional

import numpy as np

from config import SAMPLE_RATE, midi_to_freq, note_to_midi
from synth import (
    adsr_envelope,
    bandpass_filter,
    highpass_filter,
    lowpass_filter,
    soft_clip,
    synth_hihat,
    synth_shaker,
)

# ---------------------------------------------------------------------------
# Harmonic Progression: G2 -> D2 -> F2 -> C2 (Gm7 -> Dm7 -> Fmaj7 -> Cadd9)
# ---------------------------------------------------------------------------

# Sustained whole-note (1n) bass anchor progression
BASS_PROGRESSION: tuple[str, ...] = ("G2", "D2", "F2", "C2")

# Matching calm 4-bar chord pad voicing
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
# Risset Thinning, Raindrop & 4-Slice Percussion Constants
# ---------------------------------------------------------------------------

RISSET_4X_GAIN_SCALE: float = 0.60  # ~40% softer overall mix gain on 4x layer
RISSET_ATTACK_RANGE_S: tuple[float, float] = (0.012, 0.018)
RISSET_LPF_HZ: float = 3100.0  # Strict rolloff below ~3.2 kHz

RAINDROP_SEED: int = 40503
RAINDROP_REST_PROB: float = 0.45  # ~45% open silence on 8n steps

BASS_LPF_HZ: float = 220.0  # Strictly < 240 Hz warm whole-note bass anchor

PERC_PATTERN_STEPS: tuple[int, ...] = (0, 2, 4, 5)
PERC_RELATIVE_DB: float = -12.0  # Quiet -12 dB relative to bass/pad (~0.251x)

# Calm, spacious 16-beat wistful lead phrases harmonized with Gm7 -> Dm7 -> Fmaj7 -> Cadd9
# Tuple format: (beat_offset, note_name, duration_beats, slide_from_note)
LEAD_CALM_A: tuple[tuple[float, str, float, Optional[str]], ...] = (
    (0.0, "D5", 2.4, None),
    (4.5, "A4", 2.2, "C5"),
    (8.0, "C5", 2.6, None),
    (12.5, "G4", 2.4, "A4"),
)

LEAD_CALM_B: tuple[tuple[float, str, float, Optional[str]], ...] = (
    (0.0, "Bb4", 2.2, None),
    (2.5, "D5", 1.2, None),
    (4.0, "C5", 2.4, "D5"),
    (8.5, "A4", 2.5, None),
    (12.0, "G4", 2.6, "A4"),
)

LEAD_CALM_BREAKDOWN: tuple[tuple[float, str, float, Optional[str]], ...] = (
    (0.0, "D5", 3.0, None),
    (8.0, "C5", 3.0, "D5"),
)

LEAD_CALM_OUTRO: tuple[tuple[float, str, float, Optional[str]], ...] = (
    (0.0, "D5", 3.2, None),
    (8.0, "G4", 3.2, "A4"),
)


# ---------------------------------------------------------------------------
# 1. Phase-Offset Risset Layer Gate & Soft Water-Droplet Voices
# ---------------------------------------------------------------------------


def risset_layer_phase_gate(oct_idx: int, tick: int, u: float) -> float:
    """Return Fold4Wrap5-inspired phase-shifted envelope gate in [0, 1] for Risset layers.

    - ``0.5x`` (``oct_idx == -1``) & ``1x`` (``oct_idx == 0``): always ``1.0`` to preserve
      the calm structural Risset anchor.
    - ``2x`` (``oct_idx == 1``): gated via ``(tick + offset) % cycle > threshold`` with
      gentle cycle-progress shading so faster passages stay airy and open.
    - ``4x`` (``oct_idx == 2``): completely faded out (``0.0``) during the faster half
      of each Risset cycle (``u < 0.5``), smoothly ramped into the slower half, thinned
      by ``(tick + 3) % 8 > 3``, and scaled by ``RISSET_4X_GAIN_SCALE`` (~40% softer).
    """
    u_clamped = max(0.0, min(1.0, float(u)))
    if oct_idx <= 0:
        return 1.0

    if oct_idx == 1:
        threshold = 2 if u_clamped < 0.45 else 1
        if (tick + 2) % 6 <= threshold:
            return 0.0
        # Gentle cosine lift as the cycle slows from fast -> calm
        slow_ease = 0.55 + 0.45 * (0.5 * (1.0 - math.cos(math.pi * u_clamped)))
        return float(slow_ease)

    # 4x layer (oct_idx >= 2): completely silent during faster half of each Risset cycle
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
    """Synthesize a calm Risset water-droplet / soft bell voice.

    Uses a gentle 12-18 ms raised-cosine attack ramp to eliminate sharp clicks and
    strictly rolls off high frequencies above ~3.2 kHz.
    """
    n = max(1, int(round(duration * sample_rate)))
    t = np.arange(n, dtype=np.float64) / float(sample_rate)

    # Subtle upward water-bubble pitch inflection at onset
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

    # Gentle 12-18 ms raised-cosine attack ramp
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
# 2. Modulo-3 / Div-3 Sparse Octave Raindrop Voice (n % 3 & n // 3)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RaindropEvent:
    """Single deterministic raindrop note placed on an 8n Risset phase step."""

    phi_beats: float
    midi_note: int
    freq_hz: float
    duration_s: float
    velocity: float
    pan: float
    n_val: int


def map_raindrop_n_to_midi(
    n_val: int,
    root_midi: int,
    triad_intervals: tuple[int, int, int],
) -> int:
    """Map integer ``n_val in 0..11`` via ``n % 3`` (triad tone) and ``n // 3`` (octave).

    Maps ``n % 3`` to consonant chord intervals (``0, 4, 7`` or ``0, 3, 7``) and
    ``((n // 3) % 3) * 12`` to octave shifts in ``{0, +12, +24}`` semitones.
    """
    n_int = int(n_val)
    interval = triad_intervals[n_int % 3]
    octave_shift = ((n_int // 3) % 3) * 12
    return int(root_midi + interval + octave_shift)


def generate_raindrop_events(
    max_phi_beats: float,
    rest_prob: float = RAINDROP_REST_PROB,
    seed: int = RAINDROP_SEED,
) -> list[RaindropEvent]:
    """Generate calm Fold4Wrap5-style sparse triad raindrop notes on 8n steps.

    Draws integers ``n in 0..11`` from a seeded ``np.random.default_rng`` with
    ~45% rest probability so ample open silence remains between shimmering ripples.
    """
    rng = np.random.default_rng(seed)
    num_steps = int(math.ceil(max(0.0, float(max_phi_beats)) / 0.5))
    events: list[RaindropEvent] = []

    for step_idx in range(num_steps):
        if float(rng.random()) < rest_prob:
            continue

        phi = step_idx * 0.5
        bar_idx = int(phi // 4.0)
        root_name, triad_intervals = CHORD_TRIAD_SPECS[bar_idx % len(CHORD_TRIAD_SPECS)]
        n_val = int(rng.integers(0, 12))
        midi_note = map_raindrop_n_to_midi(n_val, note_to_midi(root_name), triad_intervals)
        oct_tier = (n_val // 3) % 3

        # Gently taper velocity on +24 octave notes so upper ripples shimmer softly
        base_vel = float(rng.uniform(0.46, 0.72))
        vel = base_vel * (0.76 if oct_tier == 2 else (0.90 if oct_tier == 1 else 1.0))
        dur_s = float(rng.uniform(0.58, 0.92))
        pan = float(rng.uniform(-0.46, 0.46))

        events.append(
            RaindropEvent(
                phi_beats=phi,
                midi_note=midi_note,
                freq_hz=midi_to_freq(midi_note),
                duration_s=dur_s,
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
    """Soft bell-like sine/triangle raindrop voice that shimmers without poking out."""
    n = max(1, int(round(duration * sample_rate)))
    t = np.arange(n, dtype=np.float64) / float(sample_rate)

    phase = 2.0 * np.pi * float(freq) * t
    frac = (float(freq) * t) % 1.0
    tri = 4.0 * np.abs(frac - 0.5) - 1.0

    # Pure sine + warm triangle + soft decaying octave & 12th bell harmonics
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

    decay = 0.38 * np.exp(-t / 0.12) + 0.62 * np.exp(-t / max(0.16, duration * 0.48))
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
# 3. Sustained Whole-Note (1n) Bass Anchor & Minimal 4-Slice Soft Percussion
# ---------------------------------------------------------------------------


def synth_whole_note_bass(
    freq: float,
    duration: float,
    cutoff_hz: float = BASS_LPF_HZ,
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    """Warm, strictly low-passed (< 240 Hz) sustained whole-note bass anchor."""
    n = max(1, int(round(duration * sample_rate)))
    t = np.arange(n, dtype=np.float64) / float(sample_rate)

    phase = 2.0 * np.pi * float(freq) * t
    frac = (float(freq) * t) % 1.0
    tri = 4.0 * np.abs(frac - 0.5) - 1.0

    body = (
        0.72 * np.sin(phase)
        + 0.18 * np.sin(2.0 * phase)
        + 0.10 * tri
    ).astype(np.float32)

    filtered = lowpass_filter(
        body,
        cutoff_hz=min(float(cutoff_hz), 235.0),
        order=4,
        sample_rate=sample_rate,
    )
    env = adsr_envelope(
        n,
        attack_s=min(0.040, duration * 0.12),
        decay_s=min(0.20, duration * 0.22),
        sustain=0.88,
        release_s=min(0.075, duration * 0.18),
        sample_rate=sample_rate,
    )
    return (soft_clip(filtered * env, drive=1.12) * np.float32(0.36)).astype(np.float32)


def percussion_step_beats(bar_idx: int, u: float) -> float:
    """Step down minimal 4-slice percussion from 16n (0.25) to 8n (0.50) when slower.

    Uses both the continuous Risset cycle progress ``u`` (slower half ``u >= 0.48``)
    and a phase-offset bar threshold ``(bar_idx + 1) % 4 >= 2`` so slower passages
    automatically open up to half-density 8th-note spacing.
    """
    u_clamped = max(0.0, min(1.0, float(u)))
    if u_clamped >= 0.48 or ((bar_idx + 1) % 4) >= 2:
        return 0.50  # 8n spacing during slower passages
    return 0.25  # 16n spacing during faster passages


def synth_water_tap(
    style: str = "tap",
    pitch_hz: float = 340.0,
    duration: float = 0.085,
    seed: int = 9101,
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    """Synthesize a quiet, muted water-tap or soft wood-rim transient (< 2.4 kHz)."""
    n = max(1, int(round(duration * sample_rate)))
    t = np.arange(n, dtype=np.float64) / float(sample_rate)

    if style == "pulse":
        # Gentle, round low water-thump for step 0 grounding (zero harsh click)
        f_env = 88.0 * np.exp(-t / 0.032) + 56.0
        phase = 2.0 * np.pi * np.cumsum(f_env) / float(sample_rate)
        att = 0.5 * (1.0 - np.cos(np.pi * np.minimum(1.0, t / 0.010)))
        env = att * np.exp(-t / max(0.035, duration * 0.45))
        raw = (np.sin(phase) * env).astype(np.float32)
        shaped = lowpass_filter(raw, cutoff_hz=190.0, order=3, sample_rate=sample_rate)
        return (shaped * np.float32(0.75)).astype(np.float32)

    if style == "rim":
        # Soft muted wood-rim brush
        rng = np.random.default_rng(seed)
        noise = rng.standard_normal(n).astype(np.float32)
        brush = bandpass_filter(noise, 650.0, 2000.0, order=2, sample_rate=sample_rate)
        tone = np.sin(2.0 * np.pi * float(pitch_hz) * t).astype(np.float32)
        att = 0.5 * (1.0 - np.cos(np.pi * np.minimum(1.0, t / 0.006))).astype(np.float32)
        env = att * np.exp(-t / max(0.018, duration * 0.28)).astype(np.float32)
        raw = (0.58 * tone + 0.42 * brush) * env
        shaped = lowpass_filter(raw, cutoff_hz=2300.0, order=3, sample_rate=sample_rate)
        return (shaped * np.float32(0.55)).astype(np.float32)

    # Default "tap": gentle water-droplet tap with soft upward bubble resonance
    f_env = float(pitch_hz) * (1.0 + 0.14 * np.exp(-t / 0.014))
    phase = 2.0 * np.pi * np.cumsum(f_env) / float(sample_rate)
    att = 0.5 * (1.0 - np.cos(np.pi * np.minimum(1.0, t / 0.008)))
    env = att * np.exp(-t / max(0.020, duration * 0.30))
    raw = (np.sin(phase) * env).astype(np.float32)
    shaped = lowpass_filter(raw, cutoff_hz=2100.0, order=3, sample_rate=sample_rate)
    return (shaped * np.float32(0.62)).astype(np.float32)


# ---------------------------------------------------------------------------
# 4. Gentle Percussion Kit & Smooth Crossfade Risset Cascade (Hat -> Hand -> Kick)
# ---------------------------------------------------------------------------

PERC_HAND_DRUM_ATTACK_S: tuple[float, float] = (0.010, 0.014)
PERC_HAND_DRUM_LPF_HZ: float = 950.0
PERC_KIT_SEED: int = 7201
PERC_STREAM_RATE: float = 1.0  # Locked strictly to a single decelerating Risset stream

# Repeating ~9.0s phrase window: ~6.0s Stream A cascade + ~3.0s gap (Stream B bridge)
PERC_PHRASE_ACTIVE_S: float = 6.0
PERC_PHRASE_REST_S: float = 3.0
PERC_PHRASE_PERIOD_S: float = PERC_PHRASE_ACTIVE_S + PERC_PHRASE_REST_S

# Stream B bridge timing inside the ~3.0s gap:
#   ~0.60s clean leading silence + ~1.80s Stream B bridge + ~0.60s clean trailing silence
PERC_BRIDGE_STREAM_RATE: float = 2.0  # Adjacent 2x Risset octave stream (separate from Stream A)
PERC_BRIDGE_LEAD_SILENCE_S: float = 0.60
PERC_BRIDGE_TRAIL_SILENCE_S: float = 0.60
PERC_BRIDGE_SKIP_EVERY: int = 3  # Omit Stream B bridge on every 3rd gap for macro breathing room

# Sparse syncopated 8-step Stream B pattern with intentional rests on steps 1, 4, 6
# Tuple: (step_mod_8, voice_kind, velocity, pan) — ~6-8 dB quieter than Stream A hand-drum/kick
PERC_BRIDGE_PATTERN: dict[int, tuple[str, float, float]] = {
    0: ("wood_click", 0.30, -0.22),
    2: ("airy_hat", 0.22, 0.24),
    3: ("rim_tick", 0.26, 0.16),
    5: ("wood_click", 0.27, -0.18),
    7: ("airy_hat", 0.20, -0.24),
}

# Single-stream exponential Risset deceleration across each 6.0s phrase:
# rate(t) = r0 * 2^(-octaves * t / T_active) -> dt widens smoothly from ~0.14s to ~0.60s
PERC_CASCADE_START_HZ: float = 7.2
PERC_CASCADE_OCTAVES: float = 2.2

# Whisper-quiet brushed hi-hat cascade ceiling (~6-9 dB softer than earlier 0.34 peak)
PERC_HAT_CASCADE_GAIN: float = 0.14

# Warm descending muted hand-drum pitches (~110-145 Hz) across mid-phrase blend
PERC_TOM_FREQS_HZ: tuple[float, ...] = (142.0, 134.0, 126.0, 118.0, 112.0)

# Restrained velocity-accent curve kept for humanized micro-feel compatibility
PERC_HAT_VELOCITY_ACCENTS: tuple[float, ...] = (
    0.82,
    0.46,
    0.76,
    0.50,
    0.78,
    0.44,
    0.70,
    0.52,
    0.80,
    0.46,
    0.76,
    0.48,
    0.74,
    0.44,
    0.68,
    0.50,
)


@dataclass(frozen=True)
class CascadeHit:
    """Single phase-locked percussion hit carrying smooth crossfade weights (hat, hand, kick)."""

    offset_s: float
    dt_s: float
    u: float
    w_hat: float
    w_hand: float
    w_kick: float
    hand_hz: float
    kick_hz: float
    pan_hat: float
    pan_hand: float


def _raised_cosine_ramp(edge0: float, edge1: float, val: float) -> float:
    """Smooth raised-cosine ramp from 0.0 (<= edge0) to 1.0 (>= edge1)."""
    if edge1 <= edge0:
        return 1.0 if val >= edge1 else 0.0
    t = max(0.0, min(1.0, (float(val) - float(edge0)) / (float(edge1) - float(edge0))))
    return 0.5 * (1.0 - math.cos(math.pi * t))


def cascade_blend_weights(u: float) -> tuple[float, float, float]:
    """Compute overlapping raised-cosine crossfade weights (w_hat, w_hand, w_kick) for u in [0, 1].

    - Early phrase (u: 0.00 -> 0.55): quiet soft hi-hat starts gently, swells, then tapers
      smoothly over u = 0.25 -> 0.55.
    - Mid phrase (u: 0.20 -> 0.80): muted hand-drum fades in over u = 0.20 -> 0.45 while
      the hi-hat is still present, peaks around u = 0.50, and tapers over u = 0.55 -> 0.80.
    - Late phrase (u: 0.45 -> 1.00): pillowy low kick fades in early at u = 0.45 so it is
      already clearly audible before the hi-hat finishes dying off at u = 0.55, rising to
      1.0 to carry the final 2-3 wide beats and gentle double-kick tail.
    """
    uc = max(0.0, min(1.0, float(u)))

    hat_in = 0.48 + 0.52 * _raised_cosine_ramp(0.00, 0.14, uc)
    hat_out = 1.0 - _raised_cosine_ramp(0.25, 0.55, uc)
    w_hat = hat_in * hat_out

    hand_in = _raised_cosine_ramp(0.20, 0.45, uc)
    hand_out = 1.0 - _raised_cosine_ramp(0.55, 0.80, uc)
    w_hand = hand_in * hand_out

    w_kick = _raised_cosine_ramp(0.45, 0.72, uc)
    return (float(w_hat), float(w_hand), float(w_kick))


def cascade_time_for_step(
    step_idx: float,
    active_s: float = PERC_PHRASE_ACTIVE_S,
    start_hz: float = PERC_CASCADE_START_HZ,
    octaves: float = PERC_CASCADE_OCTAVES,
) -> Optional[float]:
    """Analytical inverse time t(k) for single-stream exponential Risset deceleration."""
    ln2_oct = float(octaves) * math.log(2.0)
    max_steps = (float(start_hz) * float(active_s) / ln2_oct) * (1.0 - (2.0 ** (-float(octaves))))
    if step_idx < 0.0 or step_idx >= max_steps:
        return None
    arg = 1.0 - (float(step_idx) * ln2_oct) / (float(start_hz) * float(active_s))
    if arg <= 1e-9:
        return None
    return float(-(float(active_s) / float(octaves)) * math.log2(arg))


def generate_cascade_phrase_hits(
    phrase_idx: int = 0,
    active_s: float = PERC_PHRASE_ACTIVE_S,
) -> list[CascadeHit]:
    """Generate one ~6.0s single-stream crossfaded cascade (hat -> hand-drum -> soft kick).

    All three voices share exact identical single-stream timestamps scaled by continuous
    raised-cosine blend weights (w_hat, w_hand, w_kick), ending with a gentle double-kick.
    """
    times: list[float] = []
    k = 0
    while True:
        t_val = cascade_time_for_step(float(k), active_s=active_s)
        if t_val is None or t_val > active_s - 0.30:
            break
        times.append(t_val)
        k += 1

    if len(times) < 4:
        return []

    hits: list[CascadeHit] = []
    n_toms = len(PERC_TOM_FREQS_HZ)
    for idx, t_cur in enumerate(times):
        if idx + 1 < len(times):
            dt_val = times[idx + 1] - t_cur
        else:
            dt_val = t_cur - times[idx - 1]
        u = max(0.0, min(1.0, t_cur / max(1e-6, float(active_s))))
        w_hat, w_hand, w_kick = cascade_blend_weights(u)

        # Gentle descending hand-drum pitch across mid phrase & warm kick pitch settling
        tom_pos = int(round(max(0.0, min(1.0, (u - 0.20) / 0.60)) * (n_toms - 1)))
        hand_hz = PERC_TOM_FREQS_HZ[tom_pos]
        kick_hz = 78.0 if u < 0.78 else 72.0
        alt = 1 if (idx + phrase_idx) % 2 == 0 else -1

        hits.append(
            CascadeHit(
                offset_s=t_cur,
                dt_s=dt_val,
                u=u,
                w_hat=w_hat,
                w_hand=w_hand,
                w_kick=w_kick,
                hand_hz=hand_hz,
                kick_hz=kick_hz,
                pan_hat=0.14 * alt,
                pan_hand=-0.08 * alt,
            )
        )

    # Finish the 6-second phrase cleanly with a subtle double-kick right before the rest
    last_t = times[-1]
    double_t = min(active_s - 0.08, last_t + 0.22)
    hits.append(
        CascadeHit(
            offset_s=double_t,
            dt_s=double_t - last_t,
            u=min(1.0, double_t / max(1e-6, float(active_s))),
            w_hat=0.0,
            w_hand=0.0,
            w_kick=0.80,
            hand_hz=PERC_TOM_FREQS_HZ[-1],
            kick_hz=68.0,
            pan_hat=0.0,
            pan_hand=0.0,
        )
    )
    return hits


@dataclass(frozen=True)
class BridgeHit:
    """Single delicate Stream B bridge hit placed inside the ~3.0s inter-cascade gap."""

    time_s: float
    stream_b_step: int
    kind: str  # "wood_click", "rim_tick", or "airy_hat"
    velocity: float
    pan: float


def should_play_stream_b_bridge(phrase_idx: int) -> bool:
    """Return True if the gap after phrase_idx plays the Stream B bridge (every 3rd skipped)."""
    return ((int(phrase_idx) + 1) % PERC_BRIDGE_SKIP_EVERY) != 0


def generate_stream_b_bridge_hits(
    gap_start_s: float,
    gap_end_s: float,
    phase_at_fn,
    time_for_phase_fn,
    phrase_idx: int = 0,
) -> list[BridgeHit]:
    """Generate a ~1.6-2.0s Stream B bridge with ~0.6s leading & trailing clean silence.

    Locked strictly to Stream B (the adjacent 2x Risset octave stream) on half-beat
    subdivisions using a sparse syncopated pattern with intentional rests. Returns an
    empty list on every 3rd gap (macro breathing room) or if the gap is too narrow.
    """
    if not should_play_stream_b_bridge(phrase_idx):
        return []

    win_start = float(gap_start_s) + PERC_BRIDGE_LEAD_SILENCE_S
    win_end = float(gap_end_s) - PERC_BRIDGE_TRAIL_SILENCE_S
    if win_end - win_start < 0.8:
        return []
    # Cap bridge span cleanly around ~1.8s so it never crowds the trailing reset silence
    win_end = min(win_end, win_start + 1.85)

    # Stream B (2x) half-beat index: 1 step = 0.5 Stream B beats = 0.25 base 1x beats
    step_scale = 2.0 * PERC_BRIDGE_STREAM_RATE  # 4 steps per base 1x beat
    step_idx = int(math.ceil(float(phase_at_fn(win_start)) * step_scale))
    hits: list[BridgeHit] = []
    local_idx = 0

    while True:
        t_hit = float(time_for_phase_fn(step_idx / step_scale))
        if t_hit > win_end:
            break
        if t_hit >= win_start:
            spec = PERC_BRIDGE_PATTERN.get(local_idx % 8)
            if spec is not None:
                kind, vel, pan = spec
                # Subtle organic velocity shading toward bridge edges
                edge_u = (t_hit - win_start) / max(1e-6, win_end - win_start)
                edge_env = 0.80 + 0.20 * math.sin(math.pi * edge_u)
                hits.append(
                    BridgeHit(
                        time_s=t_hit,
                        stream_b_step=step_idx,
                        kind=kind,
                        velocity=vel * edge_env,
                        pan=pan,
                    )
                )
            local_idx += 1
        step_idx += 1

    return hits


def synth_woody_click(
    style: str = "click",
    pitch_hz: float = 780.0,
    duration: float = 0.048,
    seed: int = 7501,
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    """Synthesize a soft woody micro-click or muted rim tick for the Stream B bridge."""
    n = max(1, int(round(duration * sample_rate)))
    t = np.arange(n, dtype=np.float64) / float(sample_rate)
    rng = np.random.default_rng(seed)

    if style == "rim":
        f0 = float(np.clip(pitch_hz, 850.0, 1450.0))
        tone = (
            0.62 * np.sin(2.0 * np.pi * f0 * t)
            + 0.38 * np.sin(2.0 * np.pi * (f0 * 1.62) * t) * np.exp(-t / 0.009)
        ).astype(np.float32)
        brush = bandpass_filter(
            rng.standard_normal(n).astype(np.float32),
            1200.0,
            3400.0,
            order=2,
            sample_rate=sample_rate,
        )
        raw = tone * np.float32(0.68) + brush * np.float32(0.32)
        att_s = 0.003
        tau_s = 0.014
    else:
        f0 = float(np.clip(pitch_hz, 580.0, 1050.0))
        f_env = f0 * (1.0 + 0.24 * np.exp(-t / 0.005))
        phase = 2.0 * np.pi * np.cumsum(f_env) / float(sample_rate)
        tone = (
            0.74 * np.sin(phase)
            + 0.26 * np.sin(2.32 * phase) * np.exp(-t / 0.007)
        ).astype(np.float32)
        raw = tone
        att_s = 0.0035
        tau_s = 0.013

    att_n = max(1, min(n // 3, int(round(att_s * sample_rate))))
    attack = np.ones(n, dtype=np.float64)
    attack[:att_n] = 0.5 * (1.0 - np.cos(np.pi * np.linspace(0.0, 1.0, att_n)))
    env = (attack * np.exp(-t / tau_s)).astype(np.float32)
    fade_n = min(n // 4, int(round(0.008 * sample_rate)))
    if fade_n > 1:
        env[-fade_n:] *= np.linspace(1.0, 0.0, fade_n, dtype=np.float32)

    shaped = bandpass_filter(raw * env, 480.0, 3200.0, order=2, sample_rate=sample_rate)
    return (shaped * np.float32(0.48)).astype(np.float32)


def synth_soft_low_kick(
    body_hz: float = 74.0,
    duration: float = 0.40,
    attack_s: float = 0.010,
    cutoff_hz: float = 260.0,
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    """Synthesize a warm, pillowy soft low kick drum (~65-85 Hz, gentle 10 ms attack)."""
    n = max(1, int(round(duration * sample_rate)))
    t = np.arange(n, dtype=np.float64) / float(sample_rate)

    base_f = float(np.clip(body_hz, 62.0, 88.0))
    f_curve = base_f * (1.0 + 0.72 * np.exp(-t / 0.028))
    phase = 2.0 * np.pi * np.cumsum(f_curve) / float(sample_rate)

    core = (0.84 * np.sin(phase) + 0.16 * np.sin(2.0 * phase) * np.exp(-t / 0.045)).astype(
        np.float32
    )
    att_s = float(np.clip(attack_s, 0.008, 0.016))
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
    return (soft_clip(warm * np.float32(1.18), drive=1.45) * np.float32(0.92)).astype(np.float32)


def synth_mild_hand_drum(
    body_hz: float = 92.0,
    duration: float = 0.26,
    attack_s: float = 0.012,
    cutoff_hz: float = PERC_HAND_DRUM_LPF_HZ,
    seed: int = PERC_KIT_SEED,
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    """Synthesize a soft, resonant muted hand-drum / felt kick (~75-125 Hz body).

    Uses a gentle 10-14 ms raised-cosine attack ramp and a 950 Hz low-pass rolloff
    so hits feel round, warm, and tactile rather than punchy or aggressive.
    """
    n = max(1, int(round(duration * sample_rate)))
    t = np.arange(n, dtype=np.float64) / float(sample_rate)
    rng = np.random.default_rng(seed)

    base_f = float(np.clip(body_hz, 70.0, 155.0))
    f_curve = base_f * (1.0 + 0.36 * np.exp(-t / 0.022))
    phase = 2.0 * np.pi * np.cumsum(f_curve) / float(sample_rate)

    # Warm resonant shell fundamental + soft modal overtone + subtle felt-palm touch
    shell = (
        0.76 * np.sin(phase)
        + 0.16 * np.sin(1.58 * phase) * np.exp(-t / 0.045)
    ).astype(np.float32)
    felt_noise = bandpass_filter(
        rng.standard_normal(n).astype(np.float32),
        180.0,
        740.0,
        order=2,
        sample_rate=sample_rate,
    )
    felt = felt_noise * np.exp(-t / 0.018).astype(np.float32)

    att_s = float(np.clip(attack_s, PERC_HAND_DRUM_ATTACK_S[0], PERC_HAND_DRUM_ATTACK_S[1]))
    att_n = max(1, min(n // 2, int(round(att_s * sample_rate))))
    attack = np.ones(n, dtype=np.float64)
    attack[:att_n] = 0.5 * (1.0 - np.cos(np.pi * np.linspace(0.0, 1.0, att_n)))

    decay = 0.35 * np.exp(-t / 0.080) + 0.65 * np.exp(-t / max(0.145, duration * 0.62))
    env = (attack * decay).astype(np.float32)
    fade_len = min(n // 4, int(round(0.028 * sample_rate)))
    if fade_len > 1:
        env[-fade_len:] *= np.linspace(1.0, 0.0, fade_len, dtype=np.float32)

    raw = (shell + felt * np.float32(0.14)) * env
    warm = lowpass_filter(
        raw,
        cutoff_hz=min(float(cutoff_hz), 960.0),
        order=4,
        sample_rate=sample_rate,
    )
    return (soft_clip(warm * np.float32(1.25), drive=1.65) * np.float32(0.84)).astype(np.float32)


def synth_soft_brushed_hat(
    duration: float = 0.068,
    velocity: float = 1.0,
    is_accent: bool = False,
    seed: int = 7301,
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    """Synthesize a whisper-quiet, warmly damped brushed closed hi-hat."""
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
    mix[: shaker.shape[0]] += shaker * np.float32(0.76)
    mix[: hat.shape[0]] += hat * np.float32(0.24)

    # Warm high-frequency damping (< 8.2 kHz) so rapid opening hits whisper smoothly
    damped = highpass_filter(mix, cutoff_hz=3600.0, order=3, sample_rate=sample_rate)
    damped = lowpass_filter(damped, cutoff_hz=8200.0, order=3, sample_rate=sample_rate)

    # Soft 6-9 ms raised-cosine onset aligns cleanly with hand-drum & kick attack phase
    att_ms = 6.0 if is_accent else 9.0
    att_n = max(1, min(n // 2, int(round((att_ms / 1000.0) * sample_rate))))
    if att_n > 1:
        ramp = 0.5 * (1.0 - np.cos(np.pi * np.linspace(0.0, 1.0, att_n)))
        damped[:att_n] *= ramp.astype(np.float32)
    fade_n = min(n // 4, int(round(0.012 * sample_rate)))
    if fade_n > 1:
        damped[-fade_n:] *= np.linspace(1.0, 0.0, fade_n, dtype=np.float32)

    # ~6-9 dB softer overall output so brushed hats never sound sharp or loud
    gain = (0.48 if is_accent else 0.36) * float(np.clip(velocity, 0.1, 1.2))
    return (damped * np.float32(gain)).astype(np.float32)


__all__ = [
    "BASS_LPF_HZ",
    "BASS_PROGRESSION",
    "BridgeHit",
    "CHORD_PROGRESSION",
    "CHORD_TRIAD_SPECS",
    "CascadeHit",
    "LEAD_CALM_A",
    "LEAD_CALM_B",
    "LEAD_CALM_BREAKDOWN",
    "LEAD_CALM_OUTRO",
    "PERC_BRIDGE_LEAD_SILENCE_S",
    "PERC_BRIDGE_PATTERN",
    "PERC_BRIDGE_SKIP_EVERY",
    "PERC_BRIDGE_STREAM_RATE",
    "PERC_BRIDGE_TRAIL_SILENCE_S",
    "PERC_CASCADE_OCTAVES",
    "PERC_CASCADE_START_HZ",
    "PERC_HAND_DRUM_ATTACK_S",
    "PERC_HAND_DRUM_LPF_HZ",
    "PERC_HAT_CASCADE_GAIN",
    "PERC_HAT_VELOCITY_ACCENTS",
    "PERC_KIT_SEED",
    "PERC_PATTERN_STEPS",
    "PERC_PHRASE_ACTIVE_S",
    "PERC_PHRASE_PERIOD_S",
    "PERC_PHRASE_REST_S",
    "PERC_RELATIVE_DB",
    "PERC_STREAM_RATE",
    "PERC_TOM_FREQS_HZ",
    "RAINDROP_REST_PROB",
    "RAINDROP_SEED",
    "RISSET_4X_GAIN_SCALE",
    "RISSET_ATTACK_RANGE_S",
    "RISSET_LPF_HZ",
    "RaindropEvent",
    "cascade_blend_weights",
    "cascade_time_for_step",
    "generate_cascade_phrase_hits",
    "generate_raindrop_events",
    "generate_stream_b_bridge_hits",
    "map_raindrop_n_to_midi",
    "percussion_step_beats",
    "should_play_stream_b_bridge",
    "synth_mild_hand_drum",
    "synth_raindrop_bell",
    "synth_soft_brushed_hat",
    "synth_soft_low_kick",
    "synth_water_droplet_voice",
    "synth_water_tap",
    "synth_whole_note_bass",
    "synth_woody_click",
    "risset_layer_phase_gate",
]
