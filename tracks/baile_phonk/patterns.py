# SPDX-License-Identifier: CC-BY-SA-4.0
# Copyright 2026 Dustin Massop
"""Sample-accurate procedural patterns for Baile Phonk (regular, slow & extended)."""

from __future__ import annotations

import numpy as np

from synth import (
    adsr_envelope,
    bandpass_filter,
    highpass_filter,
    lowpass_filter,
    lowpass_sweep,
    make_stereo_buffer,
    mix_into,
    resonant_lowpass,
    soft_clip,
    synth_atabaque_tom,
    synth_baile_kick,
    synth_chip_lead,
    synth_cowbell,
    synth_groovy_mid_bass,
    synth_pancadao_snare,
    synth_phonk_hat,
    synth_pluck_counter,
    synth_soft_bell_pluck,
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
# Harmonic DNA: G Minor / Phrygian Dominant (Zero Clashing Notes)
# ---------------------------------------------------------------------------

# Sparse sustained root/fifth/7th (and sus4) chord voicings for sustain_bed
SUSTAIN_CHORDS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("Gm7", ("G3", "D4", "F4")),
    ("Ebmaj7", ("Eb3", "Bb3", "D4")),
    ("Cm7", ("C3", "G3", "Bb3")),
    ("Dsus4", ("D3", "G3", "A3")),
)

# Bold, catchy 4-bar call-and-response Brazilian phonk hook (Hook A: G Natural Minor)
# 2-bar Call (G4, Bb4, C5, D5, Eb5) + 2-bar Response with deliberate breathing rests
# Tuple: (bar_in_4, step16, note_name, step_len, velocity)
MAIN_HOOK_A: tuple[tuple[int, int, str, float, float], ...] = (
    # Bar 0 (Gm7 — Call 1: bold syncopated phonk stamp + beat-4 rest)
    (0, 0, "G4", 1.6, 1.00),
    (0, 2, "G4", 0.9, 0.88),
    (0, 3, "Bb4", 2.4, 0.98),
    (0, 6, "D5", 1.8, 1.00),
    (0, 8, "C5", 1.4, 0.92),
    (0, 10, "Bb4", 2.0, 0.96),
    # Bar 1 (Ebmaj7 — Call 2: soaring minor-6th peak + breath + 16th pickup)
    (1, 0, "Eb5", 2.2, 1.00),
    (1, 3, "D5", 2.0, 0.96),
    (1, 6, "Bb4", 1.6, 0.92),
    (1, 8, "G4", 2.0, 0.90),
    (1, 14, "Bb4", 1.0, 0.88),
    (1, 15, "C5", 0.9, 0.94),
    # Bar 2 (Cm7 — Response 1: echoing rhythmic stamp climbed higher + beat-4 rest)
    (2, 0, "C5", 1.6, 1.00),
    (2, 2, "C5", 0.9, 0.88),
    (2, 3, "Eb5", 2.4, 1.00),
    (2, 6, "D5", 1.8, 0.96),
    (2, 8, "C5", 1.4, 0.90),
    (2, 10, "Bb4", 2.0, 0.94),
    # Bar 3 (Dsus4 — Response 2: tight resolution + breath + dominant flick)
    (3, 0, "D5", 2.2, 1.00),
    (3, 3, "C5", 1.6, 0.92),
    (3, 6, "A4", 2.0, 0.95),
    (3, 8, "G4", 2.0, 0.96),
    (3, 14, "D5", 1.5, 0.94),
)

# Hook B: high-energy Phrygian drop variation (used only when sustain_bed is muted!)
MAIN_HOOK_B: tuple[tuple[int, int, str, float, float], ...] = (
    # Bar 0 (Gm — Call 1: identical rhythmic stamp for instant hook recognition)
    (0, 0, "G4", 1.6, 1.00),
    (0, 2, "G4", 0.9, 0.88),
    (0, 3, "Bb4", 2.4, 0.98),
    (0, 6, "D5", 1.8, 1.00),
    (0, 8, "C5", 1.4, 0.92),
    (0, 10, "Bb4", 2.0, 0.96),
    # Bar 1 (Eb — Call 2)
    (1, 0, "Eb5", 2.2, 1.00),
    (1, 3, "D5", 2.0, 0.96),
    (1, 6, "Bb4", 1.6, 0.92),
    (1, 8, "G4", 2.0, 0.90),
    (1, 14, "Bb4", 1.0, 0.88),
    (1, 15, "C5", 0.9, 0.94),
    # Bar 2 (Cm — Response 1 lifted to F5 peak)
    (2, 0, "C5", 1.6, 1.00),
    (2, 2, "C5", 0.9, 0.88),
    (2, 3, "Eb5", 2.4, 1.00),
    (2, 6, "F5", 1.8, 1.00),
    (2, 8, "Eb5", 1.4, 0.94),
    (2, 10, "D5", 2.0, 0.96),
    # Bar 3 (Phrygian b2 snap: Ab4 -> G4 resolution + breath + Phrygian pickup)
    (3, 0, "D5", 2.2, 1.00),
    (3, 3, "Bb4", 1.6, 0.94),
    (3, 6, "Ab4", 2.0, 1.00),
    (3, 8, "G4", 2.2, 0.98),
    (3, 14, "Ab4", 0.9, 0.92),
    (3, 15, "G4", 0.9, 0.96),
)

# Steady grounded sub-bass (< 115 Hz): root/fifth anchor locked to kick pulse
# Tuple: (bar_in_4, step16, note_name, step_len, gain)
SUB_BASS_STEADY: tuple[tuple[int, int, str, float, float], ...] = (
    (0, 0, "G1", 5.8, 1.00),
    (0, 6, "G1", 3.8, 0.94),
    (0, 10, "G1", 5.6, 0.96),
    (1, 0, "Eb1", 5.8, 1.00),
    (1, 6, "Eb1", 3.8, 0.94),
    (1, 10, "Bb1", 5.6, 0.95),
    (2, 0, "C2", 5.8, 1.00),
    (2, 6, "C2", 3.8, 0.94),
    (2, 10, "G1", 5.6, 0.96),
    (3, 0, "D2", 5.8, 1.00),
    (3, 6, "D2", 3.8, 0.94),
    (3, 10, "D2", 5.6, 0.96),
)

SUB_BASS_HALFTIME: tuple[tuple[int, int, str, float, float], ...] = (
    (0, 0, "G1", 15.4, 1.00),
    (1, 0, "Eb1", 15.4, 1.00),
    (2, 0, "C2", 15.4, 1.00),
    (3, 0, "D2", 15.4, 1.00),
)

# Steady present mid-bass (120-550 Hz): root/fifth/octave presence without frantic jumping
MID_BASS_STEADY: tuple[tuple[int, int, str, float, float], ...] = (
    (0, 0, "G2", 5.6, 0.96),
    (0, 6, "G2", 3.6, 0.90),
    (0, 10, "D2", 3.6, 0.88),
    (0, 14, "G2", 1.8, 0.86),
    (1, 0, "Eb2", 5.6, 0.96),
    (1, 6, "Eb2", 3.6, 0.90),
    (1, 10, "Bb2", 5.4, 0.90),
    (2, 0, "C2", 5.6, 0.96),
    (2, 6, "C2", 3.6, 0.90),
    (2, 10, "G2", 5.4, 0.90),
    (3, 0, "D2", 5.6, 0.96),
    (3, 6, "A2", 3.6, 0.88),
    (3, 10, "D2", 5.4, 0.92),
)

MID_BASS_HALFTIME: tuple[tuple[int, int, str, float, float], ...] = (
    (0, 0, "G2", 7.6, 0.92),
    (0, 8, "D2", 7.4, 0.86),
    (1, 0, "Eb2", 7.6, 0.92),
    (1, 8, "Bb2", 7.4, 0.86),
    (2, 0, "C2", 7.6, 0.92),
    (2, 8, "G2", 7.4, 0.86),
    (3, 0, "D2", 7.6, 0.92),
    (3, 8, "A2", 7.4, 0.86),
)


# ---------------------------------------------------------------------------
# Strict Octave Derivation Helper (+12 st & +24 st Directly From main_melody)
# ---------------------------------------------------------------------------


def derive_octave_backup_events(
    hook_events: tuple[tuple[int, int, str, float, float], ...],
    include_two_octaves: bool = True,
) -> tuple[tuple[int, int, str, int, int, float, float], ...]:
    """Derive +12 st and +24 st key-accent backup notes strictly from main_melody.

    Returns tuples of:
      (bar_in_4, step16, source_note, semitone_shift, target_midi, step_len, velocity)
    """
    derived: list[tuple[int, int, str, int, int, float, float]] = []
    accent_steps = {0, 3, 6, 10, 14}
    for bar_idx, step16, note_name, step_len, vel in hook_events:
        if step16 not in accent_steps:
            continue
        base_midi = note_to_midi(note_name)
        # +1 octave (+12 st) reinforces every selected phrase accent
        derived.append((bar_idx, step16, note_name, 12, base_midi + 12, step_len, vel * 0.88))
        # +2 octaves (+24 st) sparkles on downbeat / peak call accents within sweet bell range
        if include_two_octaves and step16 in (0, 6) and (base_midi + 24) <= 96:
            derived.append((bar_idx, step16, note_name, 24, base_midi + 24, step_len, vel * 0.56))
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

        # Tight driving baile kick locked to atabaque boom & steady bass
        for st in kick_patterns[p_idx]:
            vel = 1.00 if st in (0, 6) else 0.90
            mix_into(buf, kick, bar_off + cfg.step_to_sample(st, 16), gain=vel, pan=0.0)

        # Heavy pancadao snare/clap on beats 2 & 4 + crisp syncopated ghost pickup
        mix_into(buf, snare, bar_off + cfg.step_to_sample(4, 16), gain=0.96, pan=0.02)
        mix_into(buf, snare, bar_off + cfg.step_to_sample(12, 16), gain=1.00, pan=-0.02)
        if p_idx in (1, 3):
            pos_g = bar_off + cfg.step_to_sample(15, 16, swing=cfg.swing_ratio)
            mix_into(buf, snare_ghost, pos_g, gain=0.44, pan=0.12)

        # Sharp > 6.5 kHz 16th-note phonk hats
        for st in range(16):
            pos = bar_off + cfg.step_to_sample(st, 16, swing=cfg.swing_ratio)
            if st in (2, 10) and p_idx % 2 == 0:
                mix_into(buf, hat_o, pos, gain=0.58, pan=0.22)
            else:
                vel = 0.78 if st % 2 == 0 else 0.46
                pan = -0.18 if st % 4 < 2 else 0.20
                mix_into(buf, hat_c, pos, gain=vel, pan=pan)

        # Tight 32nd-note trap hat rolls at phrase endings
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

        # Classic Brazilian phonk syncopation: 1 (0), 1-and-a (3), 2-and (6), 3 (8), 4 (12)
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

        # Stereo woodblock / agogo clave syncopation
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
# 1-Beat Turnarounds & Stereo Percussion Ear Candy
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
# Steady, Present Dual-Band Bass (`sub_bass` < 115 Hz + `mid_bass` 120-550 Hz)
# ---------------------------------------------------------------------------


def sub_bass_loop(
    bars: int = 4,
    mode: str = "steady",
    cfg: VariantConfig = REGULAR_CONFIG,
) -> np.ndarray:
    """Clean mono sub-bass core strictly below 115 Hz via synth_sub_bass."""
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
                cache[key] = synth_sub_bass(freq_of(note_name), duration=dur)
            mix_into(buf, cache[key], bar_off + cfg.step_to_sample(st, 16), gain=gain, pan=0.0)

    mono = 0.5 * (buf[:, 0] + buf[:, 1])
    clean = lowpass_filter(mono, cutoff_hz=115.0, order=4, sample_rate=SAMPLE_RATE)
    return np.column_stack((clean, clean)).astype(np.float32)


def mid_bass_loop(
    bars: int = 4,
    mode: str = "steady",
    cfg: VariantConfig = REGULAR_CONFIG,
) -> np.ndarray:
    """Present steady mid-bass (120-550 Hz) via synth_groovy_mid_bass."""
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
    return soft_clip(band, drive=1.22)


# ---------------------------------------------------------------------------
# Strictly Harmonized Melodic Layers (Zero Clashing Notes)
# ---------------------------------------------------------------------------


def _synth_bold_baile_lead_note(freq: float, duration: float, drive: float) -> np.ndarray:
    """Layered detuned cowbell + stereo saw/chip lead with crisp bite & >130 Hz stereo width."""
    cb = synth_cowbell(freq, duration=duration, drive=drive)
    chip = synth_chip_lead(freq, duration=duration, vibrato_hz=5.2, vibrato_depth=0.004)
    n = min(cb.shape[0], chip.shape[0])
    t = np.arange(n, dtype=np.float64) / float(SAMPLE_RATE)

    # Detuned stereo saw pair (0.994x / 1.006x) with crisp percussive transient bite
    saw_l = 2.0 * ((freq * 0.994 * t) % 1.0) - 1.0
    saw_r = 2.0 * ((freq * 1.006 * t) % 1.0) - 1.0
    saw_env = adsr_envelope(
        n,
        attack_s=0.0025,
        decay_s=min(0.085, duration * 0.35),
        sustain=0.58,
        release_s=min(0.040, duration * 0.24),
        sample_rate=SAMPLE_RATE,
    )
    bite_env = np.exp(-t / 0.022).astype(np.float32)
    center = cb[:n] * np.float32(0.86) + chip[:n] * np.float32(0.24)

    stereo = make_stereo_buffer(n)
    stereo[:, 0] = center + saw_l.astype(np.float32) * (saw_env * np.float32(0.32) + bite_env * np.float32(0.14))
    stereo[:, 1] = center + saw_r.astype(np.float32) * (saw_env * np.float32(0.32) + bite_env * np.float32(0.14))

    # Keep stereo energy strictly above 150 Hz (> 130 Hz) so low-end stays spotless
    cleaned = highpass_filter(stereo, cutoff_hz=160.0, order=2, sample_rate=SAMPLE_RATE)
    return soft_clip(cleaned, drive=1.45)


def main_melody_loop(
    bars: int = 4,
    variant: str = "a",
    cfg: VariantConfig = REGULAR_CONFIG,
) -> np.ndarray:
    """Catchy, bold 4-bar Brazilian phonk hook with detuned cowbell/saw presence."""
    buf = make_stereo_buffer(cfg.samples_per_bar * bars)
    hook = MAIN_HOOK_B if variant == "b" else MAIN_HOOK_A
    cb_drive = 1.85 if cfg.variant_key == "slow" else 2.15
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
                note_cache[key] = _synth_bold_baile_lead_note(freq_of(note_name), dur, cb_drive)
            pan = -0.10 if idx % 2 == 0 else 0.10
            mix_into(buf, note_cache[key], bar_off + cfg.step_to_sample(st, 16), gain=vel, pan=pan)

    cleaned = highpass_filter(buf, cutoff_hz=180.0, order=2, sample_rate=SAMPLE_RATE)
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
    """+12 st and +24 st octave backup derived strictly from main_melody's exact notes."""
    buf = make_stereo_buffer(cfg.samples_per_bar * bars)
    hook = MAIN_HOOK_B if variant == "b" else MAIN_HOOK_A
    events = derive_octave_backup_events(hook, include_two_octaves=mode != "oct1_only")
    use_soft_only = mode == "soft" or cfg.variant_key == "slow"
    cache: dict[tuple[int, int, float], np.ndarray] = {}

    for bar_idx in range(bars):
        p_bar = bar_idx % 4
        bar_off = bar_idx * cfg.samples_per_bar
        for idx, (ev_bar, st, _src, shift_st, target_midi, st_len, vel) in enumerate(events):
            if ev_bar != p_bar:
                continue
            key = (target_midi, shift_st, st_len)
            if key not in cache:
                dur = max(0.16, cfg.step_duration_s(st_len * 1.1, 16))
                f_hz = midi_to_freq(target_midi)
                if shift_st == 24 or use_soft_only:
                    cache[key] = synth_soft_bell_pluck(f_hz, duration=dur)
                else:
                    cache[key] = synth_pluck_counter(f_hz, duration=dur, fm_ratio=2.0, fm_index=2.4)
            pan = (
                (-0.28 if idx % 2 == 0 else 0.28)
                if shift_st == 12
                else (0.36 if idx % 2 == 0 else -0.36)
            )
            mix_into(buf, cache[key], bar_off + cfg.step_to_sample(st, 16), gain=vel, pan=pan)

    cleaned = highpass_filter(buf, cutoff_hz=420.0, order=2, sample_rate=SAMPLE_RATE)
    ceiling = cfg.melody_lp_hz * 1.35 if cfg.variant_key == "slow" else 6800.0
    return lowpass_filter(cleaned, cutoff_hz=ceiling, order=2, sample_rate=SAMPLE_RATE)


def sustain_bed_loop(
    bars: int = 4,
    sparse: bool = True,
    cfg: VariantConfig = REGULAR_CONFIG,
) -> np.ndarray:
    """Low-volume sparsely placed sustained root/5th/7th chord pad (Gm7, Ebmaj7, Cm7, Dsus4)."""
    buf = make_stereo_buffer(cfg.samples_per_bar * bars)
    start_cut = 420.0 if cfg.variant_key == "slow" else 520.0
    end_cut = 920.0 if cfg.variant_key == "slow" else 1320.0
    cache: dict[str, np.ndarray] = {}

    for bar_idx in range(bars):
        chord_name, note_names = SUSTAIN_CHORDS[bar_idx % len(SUSTAIN_CHORDS)]
        dur_bars = 0.88 if sparse else 0.98
        if chord_name not in cache:
            chord_freqs = [freq_of(n) for n in note_names]
            cache[chord_name] = synth_warm_minor_pad(
                chord_freqs,
                duration=(cfg.samples_per_bar * dur_bars) / float(SAMPLE_RATE),
                start_cutoff_hz=start_cut,
                end_cutoff_hz=end_cut,
            )
        bar_off = bar_idx * cfg.samples_per_bar
        onset_off = cfg.step_to_sample(1, 16) if sparse else 0
        mix_into(buf, cache[chord_name], bar_off + onset_off, gain=0.72)

    return highpass_filter(buf, cutoff_hz=185.0, order=2, sample_rate=SAMPLE_RATE)
