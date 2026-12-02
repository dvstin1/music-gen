# SPDX-License-Identifier: CC-BY-SA-4.0
# Copyright 2026 Dustin Massop
"""Spacious phase-locked Risset voices, G-minor motifs & macro-wave percussion for Bird Bath.

Every melodic, harmonic, and percussive element rides directly on analytical
descending Risset phase streams (0.5x, 1x, 2x, 4x) via ``time_for_phase(...)``:
- ``synth_phase_breathing_bass``: 1x phase-locked <240 Hz breathing bass pulses.
- ``synth_phase_chord_swell``: sparse 0.5x phase-pulsed harmonic swells & broken-chord blooms.
- ``generate_raindrop_events``: ultra-sparse 2x phase-locked mod-3/div-3 raindrop plucks.
- Clean 4-voice G-minor percussion palette (zero papery/shaker scratching): pillowy low kick
  (65-82 Hz), tight tuned hand-drums/toms (G2=98.0 Hz, D3=146.8 Hz, F3=174.6 Hz with
  1.45x->1.0x 22 ms pitch-drop & <=140 ms decay), dry muted rim/clave (950-1450 Hz), and
  ultra-short 35-55 ms gentle closed hi-hat ticks arranged in 4- or 8-tick tapered phrases
  and organic 14-24 s macro waves separated by 4-7 s quiet recovery windows.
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
# Risset Water-Droplet Thinning & Ultra-Sparse Raindrop Pluck Constants
# ---------------------------------------------------------------------------

RISSET_4X_GAIN_SCALE: float = 0.60  # ~40% softer overall mix gain on 4x layer
RISSET_ATTACK_RANGE_S: tuple[float, float] = (0.012, 0.018)
RISSET_LPF_HZ: float = 3100.0  # Strict rolloff below ~3.2 kHz

RAINDROP_SEED: int = 40503
RAINDROP_REST_PROB: float = 0.78  # Abundant negative space on 2x descending beats
RAINDROP_MIN_GAP_BEATS: float = 1.5  # Minimum base-1x beat separation between plucks

# Sparse 2-to-3 note G Minor / Dorian call phrases locked to 1x descending beats
# Tuple: (beat_offset_1x, note_name, duration_beats_1x, slide_from_note)
LEAD_CALL_A: tuple[tuple[float, str, float, Optional[str]], ...] = (
    (0.0, "D5", 1.45, None),
    (6.0, "A4", 1.35, "C5"),
)

LEAD_CALL_B: tuple[tuple[float, str, float, Optional[str]], ...] = (
    (1.0, "Bb4", 1.35, None),
    (5.5, "C5", 1.40, "D5"),
    (11.0, "G4", 1.45, "A4"),
)

LEAD_CALL_BREAKDOWN: tuple[tuple[float, str, float, Optional[str]], ...] = (
    (1.0, "D5", 1.65, None),
    (9.5, "C5", 1.60, "D5"),
)

LEAD_CALL_OUTRO: tuple[tuple[float, str, float, Optional[str]], ...] = (
    (0.5, "D5", 1.70, None),
    (9.0, "G4", 1.65, "A4"),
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
# 2. Phase-Locked Breathing Bass (1x) & Sparse Harmonic Swells (0.5x)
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
        swell_env = (np.sin(np.pi * u_loc) ** 1.45).astype(np.float32)

        for detune, pan_off in ((0.9968, -0.12), (1.0032, 0.12)):
            frac = (float(freq) * detune * t_loc) % 1.0
            saw = 2.0 * frac - 1.0
            tri = 4.0 * np.abs(frac - 0.5) - 1.0
            voice = (0.32 * saw + 0.68 * tri).astype(np.float32) * swell_env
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
# 3. Ultra-Sparse 2x Descending Phase Raindrop Plucks (n % 3 & n // 3)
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
    min_gap_beats: float = RAINDROP_MIN_GAP_BEATS,
    seed: int = RAINDROP_SEED,
) -> list[RaindropEvent]:
    """Generate sparse mod-3/div-3 raindrop plucks on 2x beats with wide open rests."""
    rng = np.random.default_rng(seed)
    num_2x_beats = int(math.ceil(max(0.0, float(max_phi_beats)) * 2.0))
    events: list[RaindropEvent] = []
    last_phi = -1e9

    for beat_2x in range(num_2x_beats):
        if float(rng.random()) < rest_prob:
            continue

        phi = beat_2x * 0.5  # Exact 2x stream beat coordinate in base 1x phase
        if (phi - last_phi) < float(min_gap_beats):
            continue
        last_phi = phi

        bar_idx = int(phi // 4.0)
        root_name, triad_intervals = CHORD_TRIAD_SPECS[bar_idx % len(CHORD_TRIAD_SPECS)]
        n_val = int(rng.integers(0, 12))
        midi_note = map_raindrop_n_to_midi(n_val, note_to_midi(root_name), triad_intervals)
        oct_tier = (n_val // 3) % 3

        base_vel = float(rng.uniform(0.44, 0.70))
        vel = base_vel * (0.76 if oct_tier == 2 else (0.90 if oct_tier == 1 else 1.0))
        span_beats = float(rng.uniform(0.45, 0.78))
        pan = float(rng.uniform(-0.48, 0.48))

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
    duration: float = 0.62,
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
        0.66 * np.sin(phase)
        + 0.22 * tri
        + 0.09 * np.sin(2.0 * phase) * np.exp(-t / 0.10)
        + 0.03 * np.sin(3.0 * phase) * np.exp(-t / 0.04)
    )

    att_s = float(np.clip(attack_s, RISSET_ATTACK_RANGE_S[0], RISSET_ATTACK_RANGE_S[1]))
    att_n = max(1, min(n // 2, int(round(att_s * sample_rate))))
    attack = np.ones(n, dtype=np.float64)
    attack[:att_n] = 0.5 * (1.0 - np.cos(np.pi * np.linspace(0.0, 1.0, att_n)))

    decay = 0.42 * np.exp(-t / max(0.08, duration * 0.16)) + 0.58 * np.exp(
        -t / max(0.14, duration * 0.42)
    )
    env = attack * decay
    fade_len = min(n // 4, int(round(0.024 * sample_rate)))
    if fade_len > 1:
        env[-fade_len:] *= np.linspace(1.0, 0.0, fade_len)

    warm = lowpass_filter(
        (bell * env).astype(np.float32),
        cutoff_hz=2700.0,
        order=3,
        sample_rate=sample_rate,
    )
    return (warm * np.float32(0.56)).astype(np.float32)


# ---------------------------------------------------------------------------
# 4. Macro Waves (14-24 s) + Quiet Recovery Windows (4-7 s)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class MacroWaveSpec:
    """Organic percussion macro wave (14-24 s) with entry/exit 4- or 8-tick hat phrases."""

    wave_id: int
    start_sec: float
    end_sec: float
    entry_ticks: int  # 4 or 8 sequential gentle closed hi-hat ticks
    exit_ticks: int   # 4 or 8 sequential gentle closed hi-hat ticks
    peak_gain: float

    @property
    def duration_sec(self) -> float:
        """Total duration of this macro wave in seconds."""
        return self.end_sec - self.start_sec


# Varying 14-24 s macro waves separated by 4-7 s quiet recovery windows
# (plus the 30 s Half-Time Breakdown breath between Wave 3 and Wave 4)
MACRO_WAVES: tuple[MacroWaveSpec, ...] = (
    MacroWaveSpec(1, 30.0, 47.5, entry_ticks=4, exit_ticks=4, peak_gain=0.88),    # 17.5 s
    MacroWaveSpec(2, 53.0, 75.0, entry_ticks=8, exit_ticks=4, peak_gain=0.96),    # 22.0 s
    MacroWaveSpec(3, 81.5, 100.5, entry_ticks=4, exit_ticks=8, peak_gain=0.94),   # 19.0 s
    MacroWaveSpec(4, 135.0, 153.5, entry_ticks=8, exit_ticks=4, peak_gain=0.98),  # 18.5 s
    MacroWaveSpec(5, 159.5, 181.0, entry_ticks=4, exit_ticks=8, peak_gain=1.00),  # 21.5 s
)

# Explicit quiet recovery windows (4-7 s) where percussion is strictly 0.0 and
# accompaniment softens into spacious bass/bell echoes
RECOVERY_WINDOWS: tuple[tuple[float, float], ...] = (
    (47.5, 53.0),   # 5.5 s
    (75.0, 81.5),   # 6.5 s
    (100.5, 105.0), # 4.5 s (gliding into Breakdown)
    (153.5, 159.5), # 6.0 s
    (181.0, 185.0), # 4.0 s (penultimate glide into Deconstruction Outro)
)


def macro_wave_at(t_sec: float) -> tuple[Optional[MacroWaveSpec], float, float]:
    """Return ``(wave, u_wave, env_gain)`` if ``t_sec`` lies in an active macro wave."""
    t_val = float(t_sec)
    for wave in MACRO_WAVES:
        if wave.start_sec <= t_val < wave.end_sec:
            u = (t_val - wave.start_sec) / max(1e-6, wave.duration_sec)
            if u < 0.24:
                ramp = 0.5 * (1.0 - math.cos(math.pi * (u / 0.24)))
                env = 0.36 + 0.64 * ramp
            elif u > 0.78:
                ramp = 0.5 * (1.0 + math.cos(math.pi * ((u - 0.78) / 0.22)))
                env = max(0.0, ramp)
            else:
                env = 1.0
            return wave, float(u), float(env * wave.peak_gain)
    return None, 0.0, 0.0


def recovery_quiet_factor(t_sec: float, floor: float = 0.42) -> float:
    """Smooth raised-cosine ducking factor during 4-7 s quiet recovery windows."""
    t_val = float(t_sec)
    floor_c = float(np.clip(floor, 0.15, 1.0))
    for w0, w1 in RECOVERY_WINDOWS:
        if w0 <= t_val <= w1:
            u = (t_val - w0) / max(1e-6, w1 - w0)
            dip = 0.5 * (1.0 - math.cos(2.0 * math.pi * u))
            return float(1.0 - (1.0 - floor_c) * dip)
    return 1.0


def hat_phrase_velocities(tick_count: int = 4, shape: str = "fade_out") -> tuple[float, ...]:
    """Return smooth tapered velocities for a clean 4- or 8-tick closed hi-hat phrase."""
    if tick_count not in (4, 8):
        raise ValueError(f"tick_count must be 4 or 8, got {tick_count}")
    out: list[float] = []
    for idx in range(tick_count):
        u = idx / float(tick_count - 1)
        if shape == "fade_in":
            # Gentle rise peaking softly at tick N-2 and landing cleanly
            vel = 0.34 + 0.54 * math.sin(math.pi * (0.18 + 0.68 * u))
        elif shape == "arch":
            vel = 0.32 + 0.56 * math.sin(math.pi * u)
        else:
            # Smooth cosine taper into open quiet recovery air
            vel = 0.24 + 0.60 * (0.5 * (1.0 + math.cos(math.pi * u)))
        out.append(round(float(vel), 4))
    return tuple(out)


# ---------------------------------------------------------------------------
# 5. Clean, Gentle, Strictly Non-Overlapping 4-Voice G-Minor Percussion Kit
# ---------------------------------------------------------------------------

PERC_KIT_SEED: int = 7201
PERC_STREAM_RATE: float = 1.0  # Locked strictly to primary 1x Risset stream

# G Minor melodic hand-drum / tom tuning (Hz)
TOM_TUNING_HZ: dict[str, float] = {
    "G2": 98.0,
    "D3": 146.8,
    "F3": 174.6,
}

# Tight decay caps (seconds)
TOM_MAX_DECAY_S: float = 0.140
HAT_DURATION_RANGE_S: tuple[float, float] = (0.035, 0.055)

# Velocity accent template passed to groovebox.humanize_grid()
PERC_VELOCITY_ACCENTS: tuple[float, ...] = (
    0.94,
    0.60,
    0.74,
    0.64,
    0.82,
    0.62,
    0.78,
    0.62,
    0.90,
    0.60,
    0.80,
    0.64,
    0.84,
    0.60,
    0.76,
    0.62,
)

# Strictly non-overlapping 1x phase bar templates (at most ONE voice per step_16th,
# minimum 2-step clearance between tonal hits, zero sand/shaker swells).
# Entry tuple: (step_16th, voice_id, base_gain, prob, pan, min_wave_stage)
#   min_wave_stage: 0 = hat ticks, 1 = tuned hand-drums/toms + rim, 2 = low kick
PERC_SYNCOPATED_BARS: tuple[tuple[tuple[int, str, float, float, float, int], ...], ...] = (
    # Bar 0 — Interleaved Call (Kick -> Rim -> G2 Tom -> Kick -> D3 Tom -> Soft Hat)
    (
        (0, "kick_lo", 0.86, 1.00, 0.00, 2),
        (4, "rim_hi", 0.40, 0.80, -0.22, 1),
        (6, "tom_g2", 0.74, 0.88, -0.14, 1),
        (10, "kick_lo", 0.76, 0.86, 0.00, 2),
        (12, "tom_d3", 0.68, 0.84, 0.16, 1),
        (14, "hat_soft", 0.34, 0.74, 0.20, 0),
    ),
    # Bar 1 — Melodic Tom Dialogue (Kick -> Hat -> D3 Tom -> Rim -> F3 Tom -> G2 Tom)
    (
        (0, "kick_lo", 0.84, 0.96, 0.00, 2),
        (3, "hat_soft", 0.32, 0.72, 0.18, 0),
        (5, "tom_d3", 0.70, 0.86, 0.14, 1),
        (8, "rim_lo", 0.36, 0.76, -0.24, 1),
        (10, "tom_f3", 0.66, 0.80, 0.22, 1),
        (14, "tom_g2", 0.74, 0.88, -0.14, 1),
    ),
    # Bar 2 — Spacious Resolution (Kick -> Rim -> F3 Tom -> Soft Kick -> D3 Tom -> Hat)
    (
        (0, "kick_lo", 0.88, 1.00, 0.00, 2),
        (4, "rim_hi", 0.38, 0.76, -0.20, 1),
        (6, "tom_f3", 0.64, 0.74, 0.20, 1),
        (10, "kick_hi", 0.70, 0.80, 0.00, 2),
        (12, "tom_d3", 0.68, 0.82, 0.14, 1),
        (15, "hat_soft", 0.30, 0.68, -0.18, 0),
    ),
    # Bar 3 — Completely Open Negative-Space Rest (beats 12..16 breathe wide open)
    (),
)


def synth_soft_low_kick(
    body_hz: float = 74.0,
    duration: float = 0.26,
    attack_s: float = 0.010,
    cutoff_hz: float = 250.0,
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    """Voice 1: Pillowy soft low kick drum (~65-82 Hz, 10 ms attack, clean tight tail)."""
    dur = float(np.clip(duration, 0.16, 0.32))
    n = max(1, int(round(dur * sample_rate)))
    t = np.arange(n, dtype=np.float64) / float(sample_rate)

    base_f = float(np.clip(body_hz, 64.0, 84.0))
    f_curve = base_f * (1.0 + 0.68 * np.exp(-t / 0.025))
    phase = 2.0 * np.pi * np.cumsum(f_curve) / float(sample_rate)

    core = (0.86 * np.sin(phase) + 0.14 * np.sin(2.0 * phase) * np.exp(-t / 0.038)).astype(
        np.float32
    )
    att_s = float(np.clip(attack_s, 0.008, 0.015))
    att_n = max(1, min(n // 3, int(round(att_s * sample_rate))))
    attack = np.ones(n, dtype=np.float64)
    attack[:att_n] = 0.5 * (1.0 - np.cos(np.pi * np.linspace(0.0, 1.0, att_n)))

    decay = 0.42 * np.exp(-t / 0.062) + 0.58 * np.exp(-t / max(0.085, dur * 0.42))
    env = (attack * decay).astype(np.float32)
    fade_len = min(n // 3, int(round(0.028 * sample_rate)))
    if fade_len > 1:
        env[-fade_len:] *= np.linspace(1.0, 0.0, fade_len, dtype=np.float32)

    warm = lowpass_filter(
        core * env,
        cutoff_hz=min(float(cutoff_hz), 265.0),
        order=4,
        sample_rate=sample_rate,
    )
    return (soft_clip(warm * np.float32(1.12), drive=1.32) * np.float32(0.84)).astype(np.float32)


def synth_tuned_hand_tom(
    body_hz: float = 98.0,
    duration: float = 0.135,
    attack_s: float = 0.008,
    cutoff_hz: float = 980.0,
    seed: int = PERC_KIT_SEED,
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    """Voice 2: Tight G-minor hand-drum/tom (1.45x->1.0x 22 ms drop, <=140 ms decay)."""
    dur = float(np.clip(duration, 0.085, TOM_MAX_DECAY_S))
    n = max(1, int(round(dur * sample_rate)))
    t = np.arange(n, dtype=np.float64) / float(sample_rate)
    rng = np.random.default_rng(seed)

    base_f = float(np.clip(body_hz, 85.0, 200.0))
    drop_prog = np.clip(t / 0.022, 0.0, 1.0)
    f_curve = base_f * (1.0 + 0.45 * np.exp(-4.2 * drop_prog) * (1.0 - drop_prog))
    phase = 2.0 * np.pi * np.cumsum(f_curve) / float(sample_rate)

    shell = (
        0.78 * np.sin(phase)
        + 0.15 * np.sin(1.58 * phase) * np.exp(-t / 0.030)
        + 0.07 * np.sin(2.0 * phase) * np.exp(-t / 0.022)
    ).astype(np.float32)
    palm_noise = bandpass_filter(
        rng.standard_normal(n).astype(np.float32),
        260.0,
        780.0,
        order=2,
        sample_rate=sample_rate,
    ) * np.exp(-t / 0.011).astype(np.float32)

    att_n = max(1, min(n // 3, int(round(float(np.clip(attack_s, 0.005, 0.012)) * sample_rate))))
    attack = np.ones(n, dtype=np.float64)
    attack[:att_n] = 0.5 * (1.0 - np.cos(np.pi * np.linspace(0.0, 1.0, att_n)))
    decay = 0.45 * np.exp(-t / 0.032) + 0.55 * np.exp(-t / max(0.042, dur * 0.36))
    env = (attack * decay).astype(np.float32)
    fade_len = min(n // 3, int(round(0.020 * sample_rate)))
    if fade_len > 1:
        env[-fade_len:] *= np.linspace(1.0, 0.0, fade_len, dtype=np.float32)

    raw = (shell + palm_noise * np.float32(0.07)) * env
    warm = lowpass_filter(raw, cutoff_hz=float(cutoff_hz), order=4, sample_rate=sample_rate)
    return (soft_clip(warm * np.float32(1.10), drive=1.32) * np.float32(0.76)).astype(np.float32)


def synth_muted_rim_clave(
    pitch_hz: float = 1180.0,
    duration: float = 0.042,
    seed: int = 7501,
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    """Voice 3: Clean, dry woody muted rimshot / clave tap (~950-1450 Hz, <=55 ms)."""
    dur = float(np.clip(duration, 0.028, 0.055))
    n = max(1, int(round(dur * sample_rate)))
    t = np.arange(n, dtype=np.float64) / float(sample_rate)
    rng = np.random.default_rng(seed)

    f0 = float(np.clip(pitch_hz, 950.0, 1450.0))
    wood = (
        0.72 * np.sin(2.0 * np.pi * f0 * t)
        + 0.28 * np.sin(2.0 * np.pi * (f0 * 1.54) * t) * np.exp(-t / 0.007)
    ).astype(np.float32)
    stick = bandpass_filter(
        rng.standard_normal(n).astype(np.float32),
        1200.0,
        3000.0,
        order=2,
        sample_rate=sample_rate,
    )
    raw = wood * np.float32(0.86) + stick * np.float32(0.14)

    att_n = max(1, min(n // 3, int(round(0.0025 * sample_rate))))
    attack = np.ones(n, dtype=np.float64)
    attack[:att_n] = 0.5 * (1.0 - np.cos(np.pi * np.linspace(0.0, 1.0, att_n)))
    env = (attack * np.exp(-t / 0.011)).astype(np.float32)
    fade_n = min(n // 4, int(round(0.008 * sample_rate)))
    if fade_n > 1:
        env[-fade_n:] *= np.linspace(1.0, 0.0, fade_n, dtype=np.float32)

    shaped = bandpass_filter(raw * env, 800.0, 3200.0, order=2, sample_rate=sample_rate)
    return (shaped * np.float32(0.48)).astype(np.float32)


def synth_gentle_closed_hat(
    duration: float = 0.044,
    velocity: float = 1.0,
    seed: int = 7301,
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    """Voice 4: Clean, ultra-short (35-55 ms) high-passed gentle closed hi-hat tick."""
    dur = float(np.clip(duration, HAT_DURATION_RANGE_S[0], HAT_DURATION_RANGE_S[1]))
    raw_hat = synth_hihat(
        duration=dur,
        is_open=False,
        velocity=1.0,
        seed=seed,
        sample_rate=sample_rate,
    )
    n = raw_hat.shape[0]
    t = np.arange(n, dtype=np.float64) / float(sample_rate)

    # Clean high-pass removes any mid-band sand/papery hiss; upper LP keeps it silky
    clean = highpass_filter(raw_hat, cutoff_hz=5600.0, order=4, sample_rate=sample_rate)
    clean = lowpass_filter(clean, cutoff_hz=10400.0, order=3, sample_rate=sample_rate)

    att_n = max(1, min(n // 3, int(round(0.003 * sample_rate))))
    env = np.exp(-t / max(0.010, dur * 0.28))
    env[:att_n] *= 0.5 * (1.0 - np.cos(np.pi * np.linspace(0.0, 1.0, att_n)))
    fade_n = min(n // 4, int(round(0.008 * sample_rate)))
    if fade_n > 1:
        env[-fade_n:] *= np.linspace(1.0, 0.0, fade_n)

    gain = 0.34 * float(np.clip(velocity, 0.1, 1.2))
    return (clean * env.astype(np.float32) * np.float32(gain)).astype(np.float32)


__all__ = [
    "BASS_LPF_HZ",
    "BASS_PROGRESSION",
    "CHORD_PROGRESSION",
    "CHORD_TRIAD_SPECS",
    "HAT_DURATION_RANGE_S",
    "LEAD_CALL_A",
    "LEAD_CALL_B",
    "LEAD_CALL_BREAKDOWN",
    "LEAD_CALL_OUTRO",
    "MACRO_WAVES",
    "MacroWaveSpec",
    "PERC_KIT_SEED",
    "PERC_STREAM_RATE",
    "PERC_SYNCOPATED_BARS",
    "PERC_VELOCITY_ACCENTS",
    "RAINDROP_MIN_GAP_BEATS",
    "RAINDROP_REST_PROB",
    "RAINDROP_SEED",
    "RECOVERY_WINDOWS",
    "RISSET_4X_GAIN_SCALE",
    "RISSET_ATTACK_RANGE_S",
    "RISSET_LPF_HZ",
    "RaindropEvent",
    "TOM_MAX_DECAY_S",
    "TOM_TUNING_HZ",
    "generate_raindrop_events",
    "hat_phrase_velocities",
    "macro_wave_at",
    "map_raindrop_n_to_midi",
    "recovery_quiet_factor",
    "risset_layer_phase_gate",
    "synth_gentle_closed_hat",
    "synth_muted_rim_clave",
    "synth_phase_breathing_bass",
    "synth_phase_chord_swell",
    "synth_raindrop_bell",
    "synth_soft_low_kick",
    "synth_tuned_hand_tom",
    "synth_water_droplet_voice",
]
