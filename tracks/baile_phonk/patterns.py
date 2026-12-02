# SPDX-License-Identifier: CC-BY-SA-4.0
# Copyright 2026 Dustin Massop
"""Sample-accurate procedural patterns for Baile Phonk (regular, slow & extended)."""

from __future__ import annotations

import numpy as np

from synth import (
    adsr_envelope,
    bandpass_filter,
    biquad_bandpass,
    effect_stereo_chorus,
    highpass_filter,
    lowpass_filter,
    lowpass_sweep,
    make_stereo_buffer,
    mix_into,
    resonant_lowpass,
    soft_clip,
    synth_atabaque_tom,
    synth_baile_kick,
    synth_groovy_mid_bass,
    synth_pancadao_snare,
    synth_phonk_hat,
    synth_sub_bass,
    synth_tamborzao_perc,
    synth_warm_minor_pad,
)
from tracks.baile_phonk.config import (
    REGULAR_CONFIG,
    SAMPLE_RATE,
    VariantConfig,
    freq_of,
    midi_to_freq,
    note_to_midi,
)

# ---------------------------------------------------------------------------
# Harmonic DNA: Sparse 5-Note Call-and-Response Hook (G4, Bb4, C5, D5 + Bar-4 Eb5)
# ---------------------------------------------------------------------------

# Sparse sustained root/fifth/7th (and sus4) chord voicings for sustain_bed
SUSTAIN_CHORDS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("Gm7", ("G3", "D4", "F4")),
    ("Ebmaj7", ("Eb3", "Bb3", "D4")),
    ("Cm7", ("C3", "G3", "Bb3")),
    ("Dsus4", ("D3", "G3", "A3")),
)

# Sparse, heavy-hitting 4-bar call-and-response riff using only 5 notes total
# (G4, Bb4, C5, D5, plus a single Eb5 tension strike on Bar 4).
# Bars 1 & 3 (Call): 4 spaced hits; Bars 2 & 4 (Response): 3 resolved hits + full beats 3-4 rest.
# Over 60% of the 4-bar phrase is clean negative space so drums & bass hit in open air!
# Tuple: (bar_in_4, step16, note_name, step_len, velocity)
MAIN_HOOK_A: tuple[tuple[int, int, str, float, float], ...] = (
    # Bar 0 (Call 1: 4 bold spaced strikes + beat-4 rest)
    (0, 0, "G4", 1.6, 1.00),
    (0, 3, "Bb4", 1.6, 0.96),
    (0, 6, "D5", 1.8, 1.00),
    (0, 10, "C5", 1.4, 0.94),
    # Bar 1 (Response 1: 3 resolved hits -> full half-bar rest on beats 3-4 [steps 8-15])
    (1, 0, "D5", 1.8, 1.00),
    (1, 3, "Bb4", 1.6, 0.95),
    (1, 6, "G4", 1.6, 0.98),
    # Bar 2 (Call 2: 4 bold spaced strikes + beat-4 rest)
    (2, 0, "G4", 1.6, 1.00),
    (2, 3, "Bb4", 1.6, 0.96),
    (2, 6, "D5", 1.8, 1.00),
    (2, 10, "C5", 1.4, 0.94),
    # Bar 3 (Response 2: single Eb5 tension -> D5 -> G4 + full half-bar rest [steps 8-15])
    (3, 0, "Eb5", 1.8, 1.00),
    (3, 3, "D5", 1.6, 0.98),
    (3, 6, "G4", 1.6, 0.98),
)

# Hook B: Drop variation using the same 5 sparse notes with doubled D5 peak on Bar 3 Call
MAIN_HOOK_B: tuple[tuple[int, int, str, float, float], ...] = (
    # Bar 0 (Call 1)
    (0, 0, "G4", 1.6, 1.00),
    (0, 3, "Bb4", 1.6, 0.96),
    (0, 6, "D5", 1.8, 1.00),
    (0, 10, "C5", 1.4, 0.94),
    # Bar 1 (Response 1 + full half-bar rest on beats 3-4)
    (1, 0, "D5", 1.8, 1.00),
    (1, 3, "C5", 1.5, 0.95),
    (1, 6, "G4", 1.6, 0.98),
    # Bar 2 (Call 2: stronger D5 peak hang + beat-4 rest)
    (2, 0, "G4", 1.6, 1.00),
    (2, 3, "Bb4", 1.6, 0.96),
    (2, 6, "D5", 1.8, 1.00),
    (2, 10, "D5", 1.4, 0.96),
    # Bar 3 (Response 2: single Eb5 tension -> D5 -> G4 + full half-bar rest)
    (3, 0, "Eb5", 1.8, 1.00),
    (3, 3, "D5", 1.6, 0.98),
    (3, 6, "G4", 1.6, 0.98),
)

# Steady grounded sub-bass (< 115 Hz): root/fifth anchor locked to kick pulse
# Tuple: (bar_in_4, step16, note_name, step_len, gain)
SUB_BASS_STEADY: tuple[tuple[int, int, str, float, float], ...] = (
    (0, 0, "G1", 5.8, 1.00),
    (0, 6, "G1", 3.8, 0.96),
    (0, 10, "G1", 5.6, 0.98),
    (1, 0, "Eb1", 5.8, 1.00),
    (1, 6, "Eb1", 3.8, 0.96),
    (1, 10, "Bb1", 5.6, 0.97),
    (2, 0, "C2", 5.8, 1.00),
    (2, 6, "C2", 3.8, 0.96),
    (2, 10, "G1", 5.6, 0.98),
    (3, 0, "D2", 5.8, 1.00),
    (3, 6, "D2", 3.8, 0.96),
    (3, 10, "D2", 5.6, 0.98),
)

SUB_BASS_HALFTIME: tuple[tuple[int, int, str, float, float], ...] = (
    (0, 0, "G1", 15.4, 1.00),
    (1, 0, "Eb1", 15.4, 1.00),
    (2, 0, "C2", 15.4, 1.00),
    (3, 0, "D2", 15.4, 1.00),
)

# Steady present mid-bass (120-550 Hz): root/fifth/octave presence without frantic jumping
MID_BASS_STEADY: tuple[tuple[int, int, str, float, float], ...] = (
    (0, 0, "G2", 5.6, 0.98),
    (0, 6, "G2", 3.6, 0.92),
    (0, 10, "D2", 3.6, 0.90),
    (0, 14, "G2", 1.8, 0.88),
    (1, 0, "Eb2", 5.6, 0.98),
    (1, 6, "Eb2", 3.6, 0.92),
    (1, 10, "Bb2", 5.4, 0.92),
    (2, 0, "C2", 5.6, 0.98),
    (2, 6, "C2", 3.6, 0.92),
    (2, 10, "G2", 5.4, 0.92),
    (3, 0, "D2", 5.6, 0.98),
    (3, 6, "A2", 3.6, 0.90),
    (3, 10, "D2", 5.4, 0.94),
)

MID_BASS_HALFTIME: tuple[tuple[int, int, str, float, float], ...] = (
    (0, 0, "G2", 7.6, 0.94),
    (0, 8, "D2", 7.4, 0.88),
    (1, 0, "Eb2", 7.6, 0.94),
    (1, 8, "Bb2", 7.4, 0.88),
    (2, 0, "C2", 7.6, 0.94),
    (2, 8, "G2", 7.4, 0.88),
    (3, 0, "D2", 7.6, 0.94),
    (3, 8, "A2", 7.4, 0.88),
)


# ---------------------------------------------------------------------------
# Strict Accent Stab Derivation (+12 st on Only the 3 Strongest Phrase Accents)
# ---------------------------------------------------------------------------


def derive_octave_backup_events(
    hook_events: tuple[tuple[int, int, str, float, float], ...],
    include_two_octaves: bool = False,
) -> tuple[tuple[int, int, str, int, int, float, float], ...]:
    """Derive +12 st contrasting accent stabs strictly from main_melody's 3 key accents.

    Triggers only on the 3 strongest rhythmic peaks across the 4-bar phrase:
      - Bar 0 step 6 (Call 1 peak)
      - Bar 2 step 6 (Call 2 peak)
      - Bar 3 step 0 (Bar-4 tension stab)

    Returns tuples of:
      (bar_in_4, step16, source_note, semitone_shift, target_midi, step_len, velocity)
    """
    derived: list[tuple[int, int, str, int, int, float, float]] = []
    key_accents = {(0, 6), (2, 6), (3, 0)}
    for bar_idx, step16, note_name, step_len, vel in hook_events:
        if (bar_idx, step16) not in key_accents:
            continue
        base_midi = note_to_midi(note_name)
        derived.append((bar_idx, step16, note_name, 12, base_midi + 12, step_len * 1.2, vel * 0.96))
        if include_two_octaves and (base_midi + 24) <= 96:
            derived.append((bar_idx, step16, note_name, 24, base_midi + 24, step_len, vel * 0.42))
    return tuple(derived)


# ---------------------------------------------------------------------------
# Genre-Authentic Drum Patterns (`drums_baile`: Baile Kick, Pancadao Snare, Phonk Hat)
# ---------------------------------------------------------------------------


def _post_filter_drums(buf: np.ndarray, cfg: VariantConfig) -> np.ndarray:
    """Apply variant-appropriate top-end shaping so slow variant stays dark and heavy."""
    if cfg.drum_lp_hz < 14000.0:
        return lowpass_filter(buf, cutoff_hz=cfg.drum_lp_hz, order=2, sample_rate=SAMPLE_RATE)
    return buf


def drums_baile_intro(bars: int = 4, cfg: VariantConfig = REGULAR_CONFIG) -> np.ndarray:
    """Intro groove with baile kick pickup, pancadao snare/clap & crisp phonk hats."""
    buf = make_stereo_buffer(cfg.samples_per_bar * bars)
    kick_dur = 0.34 if cfg.variant_key == "slow" else 0.28
    kick = synth_baile_kick(duration=kick_dur, drive=2.0, seed=5111)
    snare = synth_pancadao_snare(duration=0.20, drive=1.85, seed=5211)
    hat_c = synth_phonk_hat(duration=0.065, open_hat=False, seed=5411)
    hat_o = synth_phonk_hat(duration=0.20, open_hat=True, seed=5412)

    for bar_idx in range(bars):
        bar_off = bar_idx * cfg.samples_per_bar
        mix_into(buf, kick, bar_off + cfg.step_to_sample(0, 16), gain=0.84, pan=0.0)
        if bar_idx >= 2:
            mix_into(buf, kick, bar_off + cfg.step_to_sample(6, 16), gain=0.78, pan=0.0)
            mix_into(buf, kick, bar_off + cfg.step_to_sample(10, 16), gain=0.82, pan=0.0)

        mix_into(buf, snare, bar_off + cfg.step_to_sample(4, 16), gain=0.82, pan=0.02)
        mix_into(buf, snare, bar_off + cfg.step_to_sample(12, 16), gain=0.88, pan=-0.02)

        for st in range(16):
            pos = bar_off + cfg.step_to_sample(st, 16, swing=cfg.swing_ratio)
            if st == 14 and bar_idx % 2 == 1:
                mix_into(buf, hat_o, pos, gain=0.52, pan=0.22)
            elif st % 2 == 0 or st in (3, 7, 11, 15):
                vel = 0.64 if st % 2 == 0 else 0.38
                pan = -0.16 if st % 4 < 2 else 0.18
                mix_into(buf, hat_c, pos, gain=vel, pan=pan)

    return _post_filter_drums(buf, cfg)


def drums_baile_main(
    bars: int = 4,
    climax: bool = False,
    cfg: VariantConfig = REGULAR_CONFIG,
) -> np.ndarray:
    """Hard-hitting baile kick, pancadao snare/clap, crisp phonk hats & tight 32nd rolls."""
    buf = make_stereo_buffer(cfg.samples_per_bar * bars)
    is_slow = cfg.variant_key == "slow"
    kick_dur = 0.34 if is_slow else 0.28
    kick = synth_baile_kick(duration=kick_dur, drive=2.45 if climax else 2.2, seed=5121)
    snare = synth_pancadao_snare(duration=0.22, drive=2.2 if climax else 2.0, seed=5221)
    snare_ghost = synth_pancadao_snare(duration=0.14, drive=1.7, seed=5222)
    hat_c = synth_phonk_hat(duration=0.065, open_hat=False, seed=5421)
    hat_roll = synth_phonk_hat(duration=0.036, open_hat=False, seed=5422)
    hat_o = synth_phonk_hat(duration=0.21, open_hat=True, seed=5423)

    kick_patterns = (
        (0, 6, 10),
        (0, 6, 10, 14),
        (0, 3, 6, 10),
        (0, 6, 10),
    )

    for bar_idx in range(bars):
        bar_off = bar_idx * cfg.samples_per_bar
        p_idx = bar_idx % 4

        for st in kick_patterns[p_idx]:
            vel = 1.00 if st in (0, 6) else 0.90
            mix_into(buf, kick, bar_off + cfg.step_to_sample(st, 16), gain=vel, pan=0.0)

        mix_into(buf, snare, bar_off + cfg.step_to_sample(4, 16), gain=0.96, pan=0.02)
        mix_into(buf, snare, bar_off + cfg.step_to_sample(12, 16), gain=1.00, pan=-0.02)
        if p_idx in (1, 3):
            pos_g = bar_off + cfg.step_to_sample(15, 16, swing=cfg.swing_ratio)
            mix_into(buf, snare_ghost, pos_g, gain=0.44, pan=0.12)

        for st in range(16):
            pos = bar_off + cfg.step_to_sample(st, 16, swing=cfg.swing_ratio)
            if st in (2, 10) and p_idx % 2 == 0:
                mix_into(buf, hat_o, pos, gain=0.58, pan=0.22)
            else:
                vel = 0.78 if st % 2 == 0 else 0.46
                pan = -0.18 if st % 4 < 2 else 0.20
                mix_into(buf, hat_c, pos, gain=vel, pan=pan)

        roll_windows = [(28, 32)] if p_idx in (1, 3) else []
        if climax and p_idx in (0, 2):
            roll_windows.append((12, 16))
        for r_start, r_end in roll_windows:
            span = max(1, r_end - r_start)
            for idx, st32 in enumerate(range(r_start, r_end)):
                ramp = 0.50 + 0.50 * (idx / float(span))
                pan = -0.32 + 0.64 * (idx / float(span))
                pos32 = bar_off + cfg.step_to_sample(st32, 32)
                mix_into(buf, hat_roll, pos32, gain=0.72 * ramp, pan=pan)

    return _post_filter_drums(buf, cfg)


def drums_baile_halftime(bars: int = 4, cfg: VariantConfig = REGULAR_CONFIG) -> np.ndarray:
    """Half-time sub-bridge drums (heavy beat-1 baile kick, beat-3 pancadao clap & hats)."""
    buf = make_stereo_buffer(cfg.samples_per_bar * bars)
    kick = synth_baile_kick(duration=0.34, drive=2.15, seed=5131)
    snare = synth_pancadao_snare(duration=0.24, drive=2.0, seed=5231)
    hat_c = synth_phonk_hat(duration=0.068, open_hat=False, seed=5431)
    hat_o = synth_phonk_hat(duration=0.22, open_hat=True, seed=5432)

    for bar_idx in range(bars):
        bar_off = bar_idx * cfg.samples_per_bar
        mix_into(buf, kick, bar_off + cfg.step_to_sample(0, 16), gain=1.00, pan=0.0)
        if bar_idx % 2 == 1:
            mix_into(buf, kick, bar_off + cfg.step_to_sample(10, 16), gain=0.82, pan=0.0)
        mix_into(buf, snare, bar_off + cfg.step_to_sample(8, 16), gain=0.98, pan=0.0)

        for st in (0, 2, 4, 6, 8, 10, 12, 14):
            pos = bar_off + cfg.step_to_sample(st, 16, swing=cfg.swing_ratio)
            if st == 14 and bar_idx % 2 == 1:
                mix_into(buf, hat_o, pos, gain=0.52, pan=-0.22)
            else:
                vel = 0.60 if st % 4 == 0 else 0.38
                mix_into(buf, hat_c, pos, gain=vel, pan=0.16 if st % 4 == 0 else -0.16)

    return _post_filter_drums(buf, cfg)


def drums_baile_build(bars: int = 4, cfg: VariantConfig = REGULAR_CONFIG) -> np.ndarray:
    """Accelerating knob-twist riser drums building pancadao snare & hat tension."""
    buf = make_stereo_buffer(cfg.samples_per_bar * bars)
    kick = synth_baile_kick(duration=0.28, drive=2.3, seed=5141)
    snare = synth_pancadao_snare(duration=0.20, drive=2.1, seed=5241)
    hat_c = synth_phonk_hat(duration=0.055, open_hat=False, seed=5441)

    for bar_idx in range(bars):
        bar_off = bar_idx * cfg.samples_per_bar
        if bar_idx < 3:
            for st in (0, 4, 8, 12):
                mix_into(buf, kick, bar_off + cfg.step_to_sample(st, 16), gain=0.90, pan=0.0)
        else:
            for st in (0, 2, 4, 6, 8, 10):
                vel = 0.58 + 0.07 * (st / 2.0)
                mix_into(buf, snare, bar_off + cfg.step_to_sample(st, 16), gain=vel, pan=0.0)

        snare_steps = (4, 12) if bar_idx < 2 else (4, 8, 12, 14) if bar_idx == 2 else ()
        for st in snare_steps:
            mix_into(buf, snare, bar_off + cfg.step_to_sample(st, 16), gain=0.90, pan=0.0)

        for st in range(16):
            if bar_idx == 3 and st >= 12:
                continue
            pos = bar_off + cfg.step_to_sample(st, 16, swing=cfg.swing_ratio)
            vel = 0.70 if st % 2 == 0 else 0.46
            pan = -0.16 if st % 2 == 0 else 0.16
            mix_into(buf, hat_c, pos, gain=vel, pan=pan)

    return _post_filter_drums(buf, cfg)


# ---------------------------------------------------------------------------
# Afro-Brazilian Tamborzao / Atabaque Percussion (`perc_tamborzao`: 98 Hz & 142 Hz)
# ---------------------------------------------------------------------------


def perc_tamborzao_groove(
    bars: int = 4,
    spotlight: bool = False,
    sparse: bool = False,
    cfg: VariantConfig = REGULAR_CONFIG,
) -> np.ndarray:
    """Authentic syncopated atabaque bounce (98 Hz low & 142 Hz mid: 1, 1-and-a, 2-and, 3, 4)."""
    buf = make_stereo_buffer(cfg.samples_per_bar * bars)
    atab_lo = synth_atabaque_tom(pitch_hz=98.0, duration=0.26, drive=1.65, seed=5311)
    atab_mid = synth_atabaque_tom(pitch_hz=142.0, duration=0.22, drive=1.60, seed=5312)
    wood_lo = synth_tamborzao_perc(pitch_hz=freq_of("D5"), duration=0.08, style="wood")
    wood_hi = synth_tamborzao_perc(pitch_hz=freq_of("G5"), duration=0.07, style="wood")

    for bar_idx in range(bars):
        bar_off = bar_idx * cfg.samples_per_bar
        is_alt = bar_idx % 2 == 1

        if sparse:
            hits = (
                (0, atab_lo, 0.70, -0.08),
                (3, atab_mid, 0.72, -0.26),
                (6, atab_lo, 0.68, 0.18),
                (12, atab_mid, 0.62, 0.24),
                (14, wood_lo, 0.42, -0.34),
            )
            for st, smp, gain, pan in hits:
                pos = bar_off + cfg.step_to_sample(st, 16, swing=cfg.swing_ratio)
                mix_into(buf, smp, pos, gain=gain, pan=pan)
            if is_alt:
                mix_into(buf, wood_hi, bar_off + cfg.step_to_sample(11, 16), gain=0.40, pan=0.34)
            continue

        atabaque_hits = [
            (0, atab_lo, 0.86, -0.06),
            (3, atab_mid, 0.92, -0.26),
            (6, atab_lo, 0.90, 0.16),
            (8, atab_mid, 0.78, -0.20),
            (11, atab_mid, 0.76, 0.28),
            (12, atab_lo, 0.80, 0.08),
            (14, atab_mid, 0.72, -0.30),
        ]
        if is_alt:
            atabaque_hits.extend([
                (2, atab_mid, 0.56, 0.26),
                (15, atab_mid, 0.78, 0.30),
            ])
        if spotlight:
            atabaque_hits.extend([
                (5, atab_mid, 0.66, -0.36),
                (9, atab_lo, 0.82, 0.22),
                (13, atab_mid, 0.74, -0.28),
            ])

        for st, smp, gain, pan in atabaque_hits:
            pos = bar_off + cfg.step_to_sample(st, 16, swing=cfg.swing_ratio)
            mix_into(buf, smp, pos, gain=gain, pan=pan)

        wood_hits = (
            (2, wood_lo, 0.42, 0.36),
            (8, wood_hi, 0.40, -0.34),
            (14, wood_lo, 0.44, 0.34),
        )
        for st, smp, gain, pan in wood_hits:
            mult = 1.25 if spotlight else 1.0
            pos = bar_off + cfg.step_to_sample(st, 16, swing=cfg.swing_ratio)
            mix_into(buf, smp, pos, gain=gain * mult, pan=pan)

    return _post_filter_drums(buf, cfg)


# ---------------------------------------------------------------------------
# 1-Beat Turnarounds & 1-Bar / 2-Bar Strategic Time-Stretched Cutout Fills
# ---------------------------------------------------------------------------


def make_tamborzao_turnaround_1beat(cfg: VariantConfig = REGULAR_CONFIG) -> np.ndarray:
    """Exact 1-beat syncopated atabaque + pancadao turnaround fill across beat 4."""
    n = cfg.samples_per_beat
    buf = make_stereo_buffer(n)
    atab_mid = synth_atabaque_tom(pitch_hz=142.0, duration=0.18, drive=1.7, seed=5351)
    atab_lo = synth_atabaque_tom(pitch_hz=98.0, duration=0.22, drive=1.75, seed=5352)
    wood = synth_tamborzao_perc(pitch_hz=freq_of("G5"), duration=0.07, style="wood")
    snare = synth_pancadao_snare(duration=0.16, drive=2.0, seed=5251)

    hits = (
        (0.00, snare, 0.92, 0.0),
        (0.25, atab_mid, 0.90, -0.30),
        (0.50, atab_mid, 0.94, 0.28),
        (0.625, wood, 0.56, -0.40),
        (0.75, atab_lo, 0.98, 0.0),
    )
    for frac, smp, gain, pan in hits:
        mix_into(buf, smp, int(round(frac * n)), gain=gain, pan=pan)
    return _post_filter_drums(buf, cfg)


def make_hat_roll_riser_1beat(
    cfg: VariantConfig = REGULAR_CONFIG,
    seed: int = 4601,
) -> np.ndarray:
    """Exact 1-beat accelerating 32nd phonk hat roll + filtered stereo riser into next bar."""
    n = cfg.samples_per_beat
    buf = make_stereo_buffer(n)
    hat_roll = synth_phonk_hat(duration=0.038, open_hat=False, seed=seed)

    for idx in range(8):
        pos = (idx * n) // 8
        ramp = 0.45 + 0.55 * (idx / 7.0)
        pan = -0.42 + 0.84 * (idx / 7.0)
        mix_into(buf, hat_roll, pos, gain=0.80 * ramp, pan=pan)

    rng = np.random.default_rng(seed + 7)
    noise = rng.standard_normal((n, 2)).astype(np.float32)
    swept = lowpass_sweep(noise, start_hz=500.0, end_hz=min(7500.0, cfg.drum_lp_hz), order=3)
    swept = highpass_filter(swept, 400.0, order=2, sample_rate=SAMPLE_RATE)
    env = (np.linspace(0.0, 1.0, n, dtype=np.float32) ** 1.8)[:, np.newaxis]
    buf += swept * env * np.float32(0.16)
    return buf


def make_timestretch_fill_1bar(
    cfg: VariantConfig = REGULAR_CONFIG,
    seed: int = 5601,
) -> np.ndarray:
    """1-bar strategic percussion time-stretch: 0.75x slow drag -> accelerating 8th/16th/32nd."""
    n_bar = cfg.samples_per_bar
    buf = make_stereo_buffer(n_bar)
    atab_lo = synth_atabaque_tom(pitch_hz=98.0, duration=0.28, drive=1.75, seed=seed)
    atab_mid = synth_atabaque_tom(pitch_hz=142.0, duration=0.20, drive=1.70, seed=seed + 1)
    snare = synth_pancadao_snare(duration=0.20, drive=2.15, seed=seed + 2)
    hat_r = synth_phonk_hat(duration=0.036, open_hat=False, seed=seed + 3)

    # First half (beats 1-2): stretched 0.75x heavy percussion drag (1/0.75 = 1.333x slower grid)
    stretched_beats = (
        (0.0, atab_lo, 0.96, -0.14),
        (0.5 / 0.75, snare, 0.88, 0.16),
        (1.0 / 0.75, atab_mid, 0.92, -0.26),
    )
    for b_pos, smp, gain, pan in stretched_beats:
        pos = int(round(b_pos * cfg.samples_per_beat))
        if pos < n_bar // 2:
            mix_into(buf, smp, pos, gain=gain, pan=pan)

    # Second half (beats 3-4): accelerating 8th -> 16th -> 32nd pancadao + atabaque cascade
    accel_fracs = (
        (0.500, snare, 0.74, -0.18),
        (0.625, atab_mid, 0.80, 0.22),
        (0.750, snare, 0.84, -0.24),
        (0.8125, atab_mid, 0.86, 0.26),
        (0.875, snare, 0.92, -0.16),
        (0.90625, hat_r, 0.75, 0.30),
        (0.9375, atab_lo, 0.96, 0.12),
        (0.96875, snare, 1.00, 0.0),
    )
    for frac, smp, gain, pan in accel_fracs:
        mix_into(buf, smp, int(round(frac * n_bar)), gain=gain, pan=pan)

    return _post_filter_drums(buf, cfg)


def make_timestretch_fill_2bar(
    cfg: VariantConfig = REGULAR_CONFIG,
    seed: int = 5701,
) -> np.ndarray:
    """2-bar cutout break: Bar 1 0.75x solo atabaque -> Bar 2 quarter/8th/16th/32nd burst."""
    n_bar = cfg.samples_per_bar
    n_tot = 2 * n_bar
    buf = make_stereo_buffer(n_tot)
    atab_lo = synth_atabaque_tom(pitch_hz=98.0, duration=0.28, drive=1.75, seed=seed)
    atab_mid = synth_atabaque_tom(pitch_hz=142.0, duration=0.20, drive=1.70, seed=seed + 1)
    wood = synth_tamborzao_perc(pitch_hz=freq_of("G5"), duration=0.08, style="wood")
    snare = synth_pancadao_snare(duration=0.20, drive=2.2, seed=seed + 2)
    hat_r = synth_phonk_hat(duration=0.036, open_hat=False, seed=seed + 3)

    # Bar 1: Solo 0.75x time-stretched atabaque + woodblock break (kick & bass muted!)
    bar1_hits = (
        (0.0, atab_lo, 0.96, -0.12),
        (0.75 / 0.75, atab_mid, 0.92, 0.28),
        (1.50 / 0.75, atab_lo, 0.94, -0.24),
        (2.00 / 0.75, wood, 0.56, 0.40),
        (2.25 / 0.75, atab_mid, 0.90, 0.22),
    )
    for b_pos, smp, gain, pan in bar1_hits:
        pos = int(round(b_pos * cfg.samples_per_beat))
        if pos < n_bar:
            mix_into(buf, smp, pos, gain=gain, pan=pan)

    # Bar 2: Accelerating quarter (beats 1-2) -> 8th (beat 3) -> 16th -> 32nd (beat 4) burst
    bar2_events = (
        # Quarter-note heavy hits (beats 1 & 2)
        (0.000, snare, 0.80, 0.0),
        (0.000, atab_lo, 0.78, -0.16),
        (0.250, snare, 0.84, 0.0),
        (0.250, atab_mid, 0.80, 0.18),
        # 8th-note acceleration (beat 3)
        (0.500, snare, 0.86, -0.14),
        (0.625, atab_mid, 0.88, 0.24),
        # 16th-note -> 32nd-note burst (beat 4)
        (0.750, snare, 0.90, -0.22),
        (0.8125, atab_mid, 0.92, 0.26),
        (0.875, snare, 0.95, -0.18),
        (0.90625, hat_r, 0.78, 0.34),
        (0.9375, snare, 0.98, 0.14),
        (0.96875, atab_lo, 1.00, 0.0),
    )
    for frac, smp, gain, pan in bar2_events:
        mix_into(buf, smp, n_bar + int(round(frac * n_bar)), gain=gain, pan=pan)

    # Rising filtered stereo sweep across Bar 2 lifting cleanly into the drop
    rng = np.random.default_rng(seed + 11)
    noise = rng.standard_normal((n_bar, 2)).astype(np.float32)
    swept = lowpass_sweep(noise, start_hz=350.0, end_hz=min(8200.0, cfg.drum_lp_hz), order=3)
    swept = highpass_filter(swept, 320.0, order=2, sample_rate=SAMPLE_RATE)
    env = (np.linspace(0.0, 1.0, n_bar, dtype=np.float32) ** 2.0)[:, np.newaxis]
    buf[n_bar:] += swept * env * np.float32(0.18)

    return _post_filter_drums(buf, cfg)


def make_stereo_fx_accent_loop(bars: int = 4, cfg: VariantConfig = REGULAR_CONFIG) -> np.ndarray:
    """Subtle stereo percussion/fx ear-candy accents at phrase transitions."""
    buf = make_stereo_buffer(cfg.samples_per_bar * bars)
    wood_hi = synth_tamborzao_perc(pitch_hz=freq_of("G5"), duration=0.08, style="wood")
    wood_lo = synth_tamborzao_perc(pitch_hz=freq_of("D5"), duration=0.09, style="wood")

    for bar_idx in range(bars):
        if bar_idx % 4 != 3:
            continue
        bar_off = bar_idx * cfg.samples_per_bar
        mix_into(buf, wood_hi, bar_off + cfg.step_to_sample(10, 16), gain=0.42, pan=-0.48)
        mix_into(buf, wood_lo, bar_off + cfg.step_to_sample(11, 16), gain=0.34, pan=0.48)
        mix_into(buf, wood_hi, bar_off + cfg.step_to_sample(14, 16), gain=0.38, pan=-0.36)
        mix_into(buf, wood_lo, bar_off + cfg.step_to_sample(15, 16), gain=0.30, pan=0.36)
    return buf


# ---------------------------------------------------------------------------
# Full-Level Punchy Dual-Band Bass (`sub_bass` < 115 Hz + `mid_bass` 120-550 Hz)
# ---------------------------------------------------------------------------


def sub_bass_loop(
    bars: int = 4,
    mode: str = "steady",
    cfg: VariantConfig = REGULAR_CONFIG,
) -> np.ndarray:
    """Full-level mono <115 Hz sub core with 4 ms attack & 95 Hz->root punch drop."""
    buf = make_stereo_buffer(cfg.samples_per_bar * bars)
    pattern = SUB_BASS_HALFTIME if mode == "halftime" else SUB_BASS_STEADY
    cache: dict[tuple[str, float], np.ndarray] = {}

    for bar_idx in range(bars):
        p_bar = bar_idx % 4
        bar_off = bar_idx * cfg.samples_per_bar
        for ev_bar, st, note_name, st_len, gain in pattern:
            if ev_bar != p_bar:
                continue
            key = (note_name, st_len)
            if key not in cache:
                dur = cfg.step_duration_s(st_len, 16)
                cache[key] = synth_sub_bass(
                    freq_of(note_name),
                    duration=dur,
                    attack_s=0.004,
                    punch_start_hz=95.0,
                    punch_ms=22.0,
                )
            mix_into(buf, cache[key], bar_off + cfg.step_to_sample(st, 16), gain=gain, pan=0.0)

    # Strictly mono < 115 Hz sub core calibrated so sub*1.50 + mid*0.52 hits ~1.40-1.55 pre-tanh
    mono = 0.5 * (buf[:, 0] + buf[:, 1])
    clean = lowpass_filter(mono, cutoff_hz=115.0, order=4, sample_rate=SAMPLE_RATE)
    peak = float(np.max(np.abs(clean)))
    if peak > 1e-5:
        clean = (clean * np.float32(0.78 / peak)).astype(np.float32)
    return np.column_stack((clean, clean)).astype(np.float32)


def mid_bass_loop(
    bars: int = 4,
    mode: str = "steady",
    cfg: VariantConfig = REGULAR_CONFIG,
) -> np.ndarray:
    """Full-level steady mid-bass (120-550 Hz) calibrated to drive bus_soft_clip cleanly."""
    buf = make_stereo_buffer(cfg.samples_per_bar * bars)
    pattern = MID_BASS_HALFTIME if mode == "halftime" else MID_BASS_STEADY
    cutoff = min(550.0, cfg.mid_bass_cutoff_hz)
    cache: dict[tuple[str, float], np.ndarray] = {}

    for bar_idx in range(bars):
        p_bar = bar_idx % 4
        bar_off = bar_idx * cfg.samples_per_bar
        for ev_bar, st, note_name, st_len, gain in pattern:
            if ev_bar != p_bar:
                continue
            key = (note_name, st_len)
            if key not in cache:
                dur = cfg.step_duration_s(st_len, 16)
                cache[key] = synth_groovy_mid_bass(
                    freq_of(note_name), duration=dur, cutoff_hz=cutoff
                )
            mix_into(buf, cache[key], bar_off + cfg.step_to_sample(st, 16), gain=gain, pan=0.0)

    band = bandpass_filter(buf, low_hz=120.0, high_hz=min(550.0, cutoff + 30.0), order=3)
    driven = soft_clip(band, drive=1.22)
    peak = float(np.max(np.abs(driven)))
    if peak > 1e-5:
        driven = (driven * np.float32(0.74 / peak)).astype(np.float32)
    return driven


# ---------------------------------------------------------------------------
# Upgraded Primary Lead (+14 st Pitch-Drop Cowbell/Body) & Contrasting Formant Stab
# ---------------------------------------------------------------------------


def _synth_baile_primary_lead(freq: float, duration: float, drive: float) -> np.ndarray:
    """Primary phonk lead: +14 st 18 ms pitch drop + gritty BP 808 cowbell + warm tri/saw."""
    n = max(16, int(duration * SAMPLE_RATE))
    t = np.arange(n, dtype=np.float64) / float(SAMPLE_RATE)

    # 1) Crisp transient pitch-drop punch (+14 semitones -> target pitch over 18 ms)
    drop_s = 0.018
    start_f = float(freq) * (2.0 ** (14.0 / 12.0))
    prog = np.clip(t / drop_s, 0.0, 1.0)
    f_curve = float(freq) + (start_f - float(freq)) * np.exp(-5.2 * prog)
    f_curve = np.where(t >= drop_s, float(freq), f_curve)
    phase = np.cumsum(f_curve / float(SAMPLE_RATE))

    # 2) Hollow metallic 808 cowbell dual-square core (1.0x & 1.48x)
    sq_a = np.sign(np.sin(2.0 * np.pi * phase))
    sq_b = np.sign(np.sin(2.0 * np.pi * (phase * 1.48)))
    cb_raw = (0.56 * sq_a + 0.44 * sq_b).astype(np.float32)
    bp_center = 950.0 if freq <= 560.0 else min(1950.0, 950.0 + (freq - 560.0) * 1.05)
    cb_body = biquad_bandpass(cb_raw, center_hz=bp_center, q_factor=3.0, sample_rate=SAMPLE_RATE)

    # 3) Warm saturated triangle + sawtooth body for weight and bite
    frac = phase % 1.0
    tri = 4.0 * np.abs(frac - 0.5) - 1.0
    saw = 2.0 * frac - 1.0
    warm_core = (0.54 * tri + 0.46 * saw).astype(np.float32)
    warm_bp = bandpass_filter(warm_core, 260.0, 3400.0, order=2, sample_rate=SAMPLE_RATE)

    # Snappy dual-stage percussive envelope so sparse hits pop and leave clean silence
    amp = (0.50 * np.exp(-t / 0.026) + 0.50 * np.exp(-t / max(0.065, duration * 0.48)))
    amp *= np.minimum(1.0, t / 0.0012)
    fade_n = min(n, int(0.014 * SAMPLE_RATE))
    if fade_n > 0:
        amp[-fade_n:] *= np.linspace(1.0, 0.0, fade_n)

    mixed = (cb_body * np.float32(0.82) + warm_bp * np.float32(0.54)) * amp.astype(np.float32)
    driven = soft_clip(mixed * np.float32(1.35), drive=drive)
    return (highpass_filter(driven, 210.0, order=2, sample_rate=SAMPLE_RATE) * np.float32(0.88)).astype(
        np.float32
    )


def _synth_dark_formant_stab(
    freq: float,
    duration: float,
    cutoff_hz: float = 2100.0,
) -> np.ndarray:
    """Dark, resonant formant/brass synth stab (+12 st accent voice for key phrase hits)."""
    n = max(16, int(duration * SAMPLE_RATE))
    t = np.arange(n, dtype=np.float64) / float(SAMPLE_RATE)
    stereo = make_stereo_buffer(n)

    # Thick detuned brassy saw unison + octave-down dark body
    for ratio, pan, gain in (
        (0.993, -0.42, 0.34),
        (1.000, 0.00, 0.38),
        (1.007, 0.42, 0.34),
        (0.500, 0.00, 0.32),
    ):
        frac = (float(freq) * ratio * t) % 1.0
        saw = (2.0 * frac - 1.0).astype(np.float32)
        mix_into(stereo, saw, 0, gain=gain, pan=pan)

    # Two dark resonant formant/brass bands blended with warm resonant LPF
    form_lo = biquad_bandpass(stereo, center_hz=640.0, q_factor=2.4, sample_rate=SAMPLE_RATE)
    form_hi = biquad_bandpass(stereo, center_hz=1480.0, q_factor=2.8, sample_rate=SAMPLE_RATE)
    lpf_body = resonant_lowpass(stereo, cutoff_hz=cutoff_hz, resonance=0.42, sample_rate=SAMPLE_RATE)
    voiced = (
        lpf_body * np.float32(0.46)
        + form_lo * np.float32(0.52)
        + form_hi * np.float32(0.44)
    )

    env = adsr_envelope(
        n,
        attack_s=0.008,
        decay_s=min(0.11, duration * 0.42),
        sustain=0.58,
        release_s=min(0.065, duration * 0.30),
        sample_rate=SAMPLE_RATE,
    )
    shaped = highpass_filter(voiced * env[:, np.newaxis], 220.0, order=2, sample_rate=SAMPLE_RATE)
    return (soft_clip(shaped * np.float32(1.25), drive=2.1) * np.float32(0.86)).astype(np.float32)


def main_melody_loop(
    bars: int = 4,
    variant: str = "a",
    cfg: VariantConfig = REGULAR_CONFIG,
) -> np.ndarray:
    """Sparse 5-note call-and-response hook with +14 st pitch-drop lead & subtle chorus."""
    buf = make_stereo_buffer(cfg.samples_per_bar * bars)
    hook = MAIN_HOOK_B if variant == "b" else MAIN_HOOK_A
    lead_drive = 1.90 if cfg.variant_key == "slow" else 2.20
    note_cache: dict[tuple[str, float], np.ndarray] = {}

    for bar_idx in range(bars):
        p_bar = bar_idx % 4
        bar_off = bar_idx * cfg.samples_per_bar
        for idx, (ev_bar, st, note_name, st_len, vel) in enumerate(hook):
            if ev_bar != p_bar:
                continue
            key = (note_name, st_len)
            if key not in note_cache:
                dur = max(0.13, cfg.step_duration_s(st_len, 16))
                note_cache[key] = _synth_baile_primary_lead(freq_of(note_name), dur, lead_drive)
            pan = -0.10 if idx % 2 == 0 else 0.10
            mix_into(buf, note_cache[key], bar_off + cfg.step_to_sample(st, 16), gain=vel, pan=pan)

    # Subtle stereo chorus above 180 Hz so sparse notes linger naturally into open rests
    chorused = effect_stereo_chorus(buf, rate=0.55, depth_ms=2.8, mix=0.22, sample_rate=SAMPLE_RATE)
    cleaned = highpass_filter(chorused, cutoff_hz=185.0, order=2, sample_rate=SAMPLE_RATE)
    if cfg.variant_key == "slow":
        return resonant_lowpass(
            cleaned, cutoff_hz=cfg.melody_lp_hz, resonance=0.34, sample_rate=SAMPLE_RATE
        )
    return lowpass_filter(cleaned, cutoff_hz=cfg.melody_lp_hz, order=2, sample_rate=SAMPLE_RATE)


def octave_backup_loop(
    bars: int = 4,
    variant: str = "a",
    mode: str = "full",
    cfg: VariantConfig = REGULAR_CONFIG,
) -> np.ndarray:
    """Contrasting dark formant/brass +12 st stab triggered only on 3 key phrase accents."""
    buf = make_stereo_buffer(cfg.samples_per_bar * bars)
    hook = MAIN_HOOK_B if variant == "b" else MAIN_HOOK_A
    events = derive_octave_backup_events(hook, include_two_octaves=False)
    cutoff = 1550.0 if (mode == "soft" or cfg.variant_key == "slow") else 2150.0
    cache: dict[tuple[int, float], np.ndarray] = {}

    for bar_idx in range(bars):
        p_bar = bar_idx % 4
        bar_off = bar_idx * cfg.samples_per_bar
        for ev_bar, st, _src, _shift, target_midi, st_len, vel in events:
            if ev_bar != p_bar:
                continue
            key = (target_midi, st_len)
            if key not in cache:
                dur = max(0.18, cfg.step_duration_s(st_len, 16))
                cache[key] = _synth_dark_formant_stab(midi_to_freq(target_midi), dur, cutoff)
            mix_into(buf, cache[key], bar_off + cfg.step_to_sample(st, 16), gain=vel)

    cleaned = highpass_filter(buf, cutoff_hz=240.0, order=2, sample_rate=SAMPLE_RATE)
    ceiling = cfg.melody_lp_hz * 1.25 if cfg.variant_key == "slow" else 4800.0
    return lowpass_filter(cleaned, cutoff_hz=ceiling, order=2, sample_rate=SAMPLE_RATE)


def sustain_bed_loop(
    bars: int = 4,
    sparse: bool = True,
    cfg: VariantConfig = REGULAR_CONFIG,
) -> np.ndarray:
    """Low-volume sparsely placed sustained chord pad (Gm7, Ebmaj7, Cm7, Dsus4)."""
    buf = make_stereo_buffer(cfg.samples_per_bar * bars)
    start_cut = 420.0 if cfg.variant_key == "slow" else 520.0
    end_cut = 920.0 if cfg.variant_key == "slow" else 1320.0
    cache: dict[str, np.ndarray] = {}

    for bar_idx in range(bars):
        p_bar = bar_idx % 4
        chord_name, note_names = SUSTAIN_CHORDS[p_bar]
        # On Bar 3 (Dsus4), enter cleanly on beat 3 (step 8) inside the melody's half-bar rest
        # so it never clashes with the Bar-4 Eb5 tension strike on step 0!
        is_bar3 = p_bar == 3
        dur_bars = 0.48 if is_bar3 else (0.78 if sparse else 0.86)
        if chord_name not in cache:
            chord_freqs = [freq_of(n) for n in note_names]
            cache[chord_name] = synth_warm_minor_pad(
                chord_freqs,
                duration=(cfg.samples_per_bar * dur_bars) / float(SAMPLE_RATE),
                start_cutoff_hz=start_cut,
                end_cutoff_hz=end_cut,
            )
        bar_off = bar_idx * cfg.samples_per_bar
        onset_off = cfg.step_to_sample(8, 16) if is_bar3 else (cfg.step_to_sample(1, 16) if sparse else 0)
        mix_into(buf, cache[chord_name], bar_off + onset_off, gain=0.72)

    return highpass_filter(buf, cutoff_hz=185.0, order=2, sample_rate=SAMPLE_RATE)
