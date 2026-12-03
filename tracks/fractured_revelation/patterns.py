# SPDX-License-Identifier: CC-BY-SA-4.0
# Copyright 2026 Dustin Massop
"""Fractured Revelation voices and 5-act retro-RPG / modern-hybrid pattern generators."""
# pylint: disable=too-many-lines

from __future__ import annotations

import numpy as np

from groovebox import (
    CallResponseSequencer,
    VelocityRoundRobinVoice,
    euclidean_pattern,
    humanize_grid,
    sync_lfo,
)
from synth import (
    adsr_envelope,
    bandpass_filter,
    effect_dotted_delay,
    effect_reverse_swell,
    effect_stereo_chorus,
    highpass_filter,
    lowpass_filter,
    make_stereo_buffer,
    mix_into,
    multiband_split,
    slice_and_reverse,
    soft_clip,
    stereo_reverb_swell,
    stereo_width_sculpt,
    synth_80s_polysynth,
    synth_analog_strings,
    synth_pluck_counter,
    synth_soft_bell_pluck,
    synth_sub_bass,
    transient_shaper,
)
from tracks.fractured_revelation.config import (
    BPM,
    HARMONY_TRACK,
    SAMPLE_RATE,
    SAMPLES_PER_BAR,
    bass_root_for_bar,
    chord_spec_for_bar,
    freq_of,
    midi_to_freq,
    note_to_midi,
    step_duration_s,
    step_to_sample,
)

# ---------------------------------------------------------------------------
# Primary 4-Bar Rising-and-Dipping Suspense Melody (Climbs 3 Bars, Dips Bar 4)
# Tuple format: (bar_0idx, step_0_15, note_name, dur_steps, velocity, slide_from_or_None)
# ---------------------------------------------------------------------------

RISING_SUSPENSE_MOTIF: tuple[tuple[int, int, str, float, float, str | None], ...] = (
    # Bar 1 (Climb I — hesitant ascent from F#4 to A4/C#5)
    (0, 2, "F#4", 3.4, 0.80, None),
    (0, 6, "G#4", 2.4, 0.84, "F#4"),
    (0, 10, "A4", 4.6, 0.88, "G#4"),
    # Bar 2 (Climb II — pushing upward across Lydian #11 color to E5)
    (1, 0, "C#5", 3.8, 0.90, "A4"),
    (1, 6, "D5", 2.8, 0.92, None),
    (1, 10, "E5", 4.6, 0.96, "D5"),
    # Bar 3 (Climb III — peak suspense ascent to G#5 / A5)
    (2, 0, "F#5", 4.2, 0.98, "E5"),
    (2, 6, "G#5", 3.6, 1.02, "F#5"),
    (2, 11, "A5", 4.0, 1.04, "G#5"),
    # Bar 4 (Downward dip onto an unresolved suspension G#4 — never settling on F#4)
    (3, 0, "G5", 2.6, 0.94, "A5"),
    (3, 4, "F#5", 2.4, 0.88, "G5"),
    (3, 8, "C#5", 2.4, 0.84, "F#5"),
    (3, 12, "G#4", 3.6, 0.82, "C#5"),
)

# Act 1 (Bars 1-10, 160 steps): isolated rising-and-dipping shakuhachi phrases with ~45% open space
ACT1_SHAKUHACHI_PHRASES: tuple[tuple[int, int, str, float, float, str | None], ...] = (
    # Bar 1 (idx 0): open shock silence for reverse swell + lone celesta
    # Bars 2-4 (idx 1-3): first hesitant rising climb + unresolved dip
    (1, 4, "F#4", 3.4, 0.78, None),
    (1, 8, "G#4", 2.8, 0.82, "F#4"),
    (1, 12, "A4", 3.4, 0.86, "G#4"),
    (2, 0, "C#5", 3.8, 0.90, "A4"),
    (2, 6, "D5", 3.2, 0.92, None),
    (2, 10, "E5", 4.4, 0.96, "D5"),
    (3, 0, "G5", 3.2, 0.90, "E5"),
    (3, 4, "D5", 3.4, 0.84, "G5"),
    (3, 10, "G#4", 4.4, 0.80, "D5"),
    # Bar 5 (idx 4): tense open rest (silence)
    # Bars 6-10 (idx 5-9): second climbing statement peaking on A5 & dipping onto C#7sus4
    (5, 4, "A4", 3.8, 0.82, None),
    (5, 10, "C#5", 4.6, 0.88, "A4"),
    (6, 0, "D5", 3.8, 0.92, "C#5"),
    (6, 6, "F#5", 4.0, 0.96, "D5"),
    (6, 12, "G#5", 3.8, 1.00, "F#5"),
    (7, 0, "A5", 4.2, 1.02, "G#5"),
    (7, 6, "F#5", 3.4, 0.92, "A5"),
    (7, 12, "D5", 3.4, 0.86, "F#5"),
    (8, 0, "C#5", 3.6, 0.86, "D5"),
    (8, 6, "B4", 3.8, 0.82, "C#5"),
    (8, 12, "G#4", 4.0, 0.80, "B4"),
    (9, 0, "F#4", 3.8, 0.80, None),
    (9, 6, "G#4", 4.4, 0.84, "F#4"),
    (9, 12, "B4", 3.8, 0.82, "G#4"),
)

# Act 2 (Bars 11-20): shakuhachi call phrases (odd bars 0,2,4,6,8 inside CallResponseSequencer)
ACT2_SHAKUHACHI_CALLS: tuple[tuple[int, int, str, float, float, str | None], ...] = (
    (0, 0, "F#4", 3.2, 0.84, None),
    (0, 4, "G#4", 2.8, 0.88, "F#4"),
    (0, 8, "A4", 4.4, 0.92, "G#4"),
    (2, 0, "C#5", 3.6, 0.92, "A4"),
    (2, 4, "D5", 3.0, 0.96, "C#5"),
    (2, 8, "E5", 4.6, 0.98, "D5"),
    (4, 0, "F#5", 4.0, 1.00, "E5"),
    (4, 5, "G#5", 3.6, 1.02, "F#5"),
    (4, 9, "F#5", 4.0, 0.94, "G#5"),
    (6, 0, "D5", 3.4, 0.92, "F#5"),
    (6, 4, "E5", 3.2, 0.96, "D5"),
    (6, 8, "G#5", 4.6, 1.00, "E5"),
    (8, 0, "G5", 3.0, 0.94, "G#5"),
    (8, 4, "D5", 3.4, 0.90, "G5"),
    (8, 8, "C#5", 4.4, 0.88, "D5"),
)

# Act 2 (Bars 11-20): celesta off-kilter answering phrases (even bars 1,3,5,7,9)
ACT2_CELESTA_RESPONSES: tuple[tuple[int, int, str, float, float], ...] = (
    (1, 0, "G#5", 2.6, 0.84),
    (1, 3, "F#5", 2.4, 0.78),
    (1, 6, "C#5", 3.0, 0.82),
    (1, 10, "A5", 2.6, 0.76),
    (3, 0, "G5", 2.6, 0.86),
    (3, 3, "D5", 2.4, 0.80),
    (3, 6, "B5", 2.8, 0.84),
    (3, 10, "F#5", 2.8, 0.78),
    (5, 0, "G#5", 2.4, 0.86),
    (5, 3, "C#6", 2.6, 0.82),
    (5, 6, "A5", 2.8, 0.80),
    (5, 10, "G#5", 2.6, 0.76),
    (7, 0, "D6", 2.4, 0.86),
    (7, 3, "A5", 2.6, 0.82),
    (7, 6, "F#5", 2.8, 0.80),
    (7, 10, "C#5", 2.6, 0.78),
    (9, 0, "B5", 2.6, 0.88),
    (9, 3, "G#5", 2.4, 0.84),
    (9, 6, "F#5", 2.6, 0.82),
    (9, 10, "C#5", 2.8, 0.80),
)

# Act 3 (Bars 21-32, 12 bars): full 3-part interwoven counterpoint lead statements
ACT3_SHAKUHACHI_CONVERGENCE: tuple[tuple[int, int, str, float, float, str | None], ...] = (
    # Cycle A (Bars 21-24: full rising-and-dipping core statement)
    *RISING_SUSPENSE_MOTIF,
    # Bridge Pivot (Bars 25-26: Dorian D# / augmented F tension climbing into Cycle B)
    (4, 0, "B4", 3.8, 0.90, "G#4"),
    (4, 6, "C#5", 3.4, 0.94, "B4"),
    (4, 10, "F#5", 4.6, 0.98, "C#5"),
    (5, 0, "G#5", 5.2, 1.02, "F#5"),
    (5, 8, "F5", 3.4, 0.92, "G#5"),
    (5, 12, "C#5", 3.2, 0.86, "F5"),
    # Cycle B (Bars 27-30: intensified climb reaching B5 peak + dramatic Phrygian dip)
    (6, 2, "A4", 3.4, 0.88, "C#5"),
    (6, 6, "C#5", 2.8, 0.94, "A4"),
    (6, 10, "E5", 4.4, 0.98, "C#5"),
    (7, 0, "F#5", 3.8, 1.00, "E5"),
    (7, 6, "G#5", 3.2, 1.04, "F#5"),
    (7, 10, "A5", 4.6, 1.06, "G#5"),
    (8, 0, "B5", 4.6, 1.08, "A5"),
    (8, 6, "A5", 3.2, 1.02, "B5"),
    (8, 10, "F#5", 4.4, 0.98, "A5"),
    (9, 0, "G5", 3.0, 0.96, "F#5"),
    (9, 4, "D5", 3.2, 0.92, "G5"),
    (9, 8, "B4", 3.2, 0.88, "D5"),
    (9, 12, "G#4", 3.6, 0.86, "B4"),
    # Bars 31-32: soaring Dorian-inflected ascent hanging over C#7sus4 -> F#m(add9)
    (10, 0, "C#5", 4.2, 0.94, "G#4"),
    (10, 6, "D#5", 3.6, 0.98, "C#5"),
    (10, 10, "F#5", 4.8, 1.02, "D#5"),
    (11, 0, "G#5", 6.8, 1.00, "F#5"),
    (11, 8, "C#5", 5.2, 0.88, "G#5"),
)

# Act 3 (Bars 21-32): third thematic answering line for muted French horn (mid-register)
ACT3_HORN_COUNTERLINE: tuple[tuple[int, int, str, float, float], ...] = (
    (0, 6, "C#4", 6.2, 0.78),
    (1, 2, "G#3", 5.8, 0.82),
    (1, 10, "A3", 5.4, 0.84),
    (2, 4, "D4", 6.4, 0.88),
    (2, 12, "C#4", 4.0, 0.84),
    (3, 2, "B3", 6.0, 0.86),
    (3, 10, "G3", 5.6, 0.80),
    (4, 0, "G#3", 6.8, 0.86),
    (4, 8, "B3", 6.4, 0.88),
    (5, 2, "A3", 6.6, 0.84),
    (5, 10, "G#3", 5.8, 0.80),
    (6, 4, "C#4", 6.4, 0.88),
    (7, 2, "G#3", 6.0, 0.90),
    (7, 10, "D4", 5.6, 0.92),
    (8, 2, "F#4", 6.6, 0.96),
    (8, 10, "D4", 5.4, 0.90),
    (9, 2, "D4", 5.8, 0.88),
    (9, 10, "B3", 5.6, 0.84),
    (10, 0, "C#4", 7.2, 0.92),
    (10, 8, "B3", 6.4, 0.88),
    (11, 0, "G#3", 10.0, 0.86),
)

# Act 4 (Bars 33-40): staggered questioning echoes (shakuhachi on Bars 33, 36, 38)
ACT4_SHAKUHACHI_ECHOES: tuple[tuple[int, int, str, float, float, str | None], ...] = (
    (0, 2, "F#4", 3.4, 0.78, None),
    (0, 7, "A4", 4.2, 0.84, "F#4"),
    (3, 2, "G5", 3.2, 0.86, None),
    (3, 6, "D5", 3.6, 0.82, "G5"),
    (3, 11, "B4", 3.8, 0.76, "D5"),
    (5, 4, "C#5", 3.8, 0.84, None),
    (5, 10, "G#4", 4.6, 0.78, "C#5"),
)

# Act 5 (Bars 41-46, 6 bars): final rising 3-bar statement dipping onto unresolved C#7sus4/F#m(add9)
ACT5_FINAL_SUSPENSION: tuple[tuple[int, int, str, float, float, str | None], ...] = (
    # Bar 41 (idx 0, F#m9): Climb I
    (0, 2, "F#4", 3.6, 0.82, None),
    (0, 6, "G#4", 2.8, 0.86, "F#4"),
    (0, 10, "A4", 4.8, 0.90, "G#4"),
    # Bar 42 (idx 1, Dmaj7#11): Climb II
    (1, 0, "C#5", 4.0, 0.92, "A4"),
    (1, 6, "D5", 3.2, 0.94, None),
    (1, 10, "E5", 4.8, 0.98, "D5"),
    # Bar 43 (idx 2, Bm9): Climb III peak
    (2, 0, "F#5", 4.6, 1.00, "E5"),
    (2, 6, "G#5", 4.0, 1.02, "F#5"),
    (2, 11, "A5", 4.2, 1.00, "G#5"),
    # Bar 44 (idx 3, Gmaj7/B): Downward dip starts
    (3, 0, "G5", 3.4, 0.90, "A5"),
    (3, 5, "D5", 3.8, 0.84, "G5"),
    (3, 10, "B4", 4.4, 0.80, "D5"),
    # Bar 45 (idx 4, C#7sus4): Dips onto unresolved suspension B4 -> G#4
    (4, 0, "C#5", 4.2, 0.80, "B4"),
    (4, 6, "B4", 3.8, 0.74, "C#5"),
    (4, 11, "G#4", 5.4, 0.72, "B4"),
    # Bar 46 (idx 5, F#m(add9)): Lingering unresolved G#4 (9th) suspension — NO tonic resolution
    (5, 2, "G#4", 8.6, 0.62, None),
)


def act1_negative_space_ratio() -> float:
    """Return the exact fraction of rest space in Act 1 shakuhachi_lead (10 bars = 160 steps)."""
    active_steps = sum(dur for _, _, _, dur, _, _ in ACT1_SHAKUHACHI_PHRASES)
    return 1.0 - (active_steps / 160.0)


# ---------------------------------------------------------------------------
# Custom Console-RPG + Modern-Hybrid Voices
# ---------------------------------------------------------------------------


def synth_shakuhachi_note(  # pylint: disable=too-many-arguments,too-many-positional-arguments,too-many-locals
    freq: float,
    duration: float,
    slide_from_freq: float | None = None,
    vibrato_hz: float = 5.0,
    vibrato_depth: float = 0.0068,
    seed: int = 7101,
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    """Breathy 1995-2005 console RPG shakuhachi / solo bamboo woodwind with meri bend & chiff."""
    n = max(1, int(round(duration * sample_rate)))
    t = np.arange(n, dtype=np.float64) / float(sample_rate)

    if slide_from_freq is not None and abs(slide_from_freq - freq) > 0.1:
        glide_s = min(0.095, duration * 0.28)
        prog = np.clip(t / max(0.012, glide_s), 0.0, 1.0)
        smooth_p = prog * prog * (3.0 - 2.0 * prog)
        base_f = slide_from_freq * ((freq / slide_from_freq) ** smooth_p)
    else:
        # Authentic shakuhachi slight upward breath scoop (-25 cents -> 0 over 42 ms)
        scoop = 2.0 ** (-0.25 / 12.0 * np.exp(-t / 0.022))
        base_f = float(freq) * scoop

    # Expressive delayed bamboo vibrato + subtle breath-pressure tail sag
    vib_onset = np.clip((t - 0.135) / 0.22, 0.0, 1.0)
    vib = 1.0 + vibrato_depth * vib_onset * np.sin(2.0 * np.pi * vibrato_hz * t)
    f_inst = base_f * vib

    phase = np.cumsum(f_inst) / float(sample_rate)
    # Bamboo bore harmonic recipe: clear fundamental, airy octave, hollow 3rd, gentle 4th
    h1 = 0.58 * np.sin(2.0 * np.pi * phase)
    h2 = (0.20 + 0.06 * np.exp(-t / 0.18)) * np.sin(4.0 * np.pi * phase)
    h3 = 0.11 * np.sin(6.0 * np.pi * phase)
    h4 = 0.035 * np.sin(8.0 * np.pi * phase)
    bore = (h1 + h2 + h3 + h4).astype(np.float32)

    # Signature muraiki breath chiff transient + sustained bamboo air halo
    rng = np.random.default_rng(int(seed) + int(round(freq * 10)))
    noise = rng.standard_normal(n).astype(np.float32)
    chiff = bandpass_filter(
        noise,
        max(850.0, freq * 1.35),
        min(5200.0, max(2600.0, freq * 4.6)),
        order=2,
        sample_rate=sample_rate,
    )
    chiff_env = (
        np.minimum(1.0, t / 0.011) * np.exp(-t / 0.048) * 0.30
        + np.minimum(1.0, t / 0.040) * 0.058
    ).astype(np.float32)

    combined = bore + chiff * chiff_env
    warm = lowpass_filter(
        combined,
        cutoff_hz=min(3800.0, max(1650.0, freq * 3.9)),
        order=2,
        sample_rate=sample_rate,
    )
    env = adsr_envelope(
        n,
        attack_s=min(0.058, duration * 0.18),
        decay_s=min(0.18, duration * 0.24),
        sustain=0.76,
        release_s=min(0.16, duration * 0.28),
        sample_rate=sample_rate,
    )
    breath_arc = (0.88 + 0.12 * np.sin(np.pi * np.linspace(0.0, 1.0, n))).astype(np.float32)
    return (soft_clip(warm * env * breath_arc, drive=1.12) * np.float32(0.80)).astype(np.float32)


def synth_celesta_harp_note(
    freq: float,
    duration: float = 0.78,
    velocity: float = 0.85,
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    """Crystalline celesta / harp counter-voice combining bell pluck & FM harp pluck."""
    bell = synth_soft_bell_pluck(freq, duration=duration, sample_rate=sample_rate)
    harp = synth_pluck_counter(
        freq,
        duration=duration,
        fm_ratio=2.0,
        fm_index=1.6 + 0.8 * velocity,
        sample_rate=sample_rate,
    )
    n = min(bell.shape[0], harp.shape[0])
    t = np.arange(n, dtype=np.float64) / float(sample_rate)
    tine = (
        np.sin(2.0 * np.pi * (freq * 3.0) * t) * np.exp(-t / 0.11) * 0.12
        + np.sin(2.0 * np.pi * (freq * 4.0) * t) * np.exp(-t / 0.055) * 0.06
    ).astype(np.float32)
    blended = (
        bell[:n] * np.float32(0.58)
        + harp[:n] * np.float32(0.36)
        + tine * np.float32(velocity)
    )
    shaped = lowpass_filter(
        blended,
        cutoff_hz=min(6200.0, max(2000.0, freq * 5.8)),
        order=2,
        sample_rate=sample_rate,
    )
    return (shaped * np.float32(0.84)).astype(np.float32)


def synth_muted_horn_note(
    freq: float,
    duration: float,
    velocity: float = 0.82,
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    """Console-era muted French horn swell built from brass-shaped synth_80s_polysynth."""
    raw = synth_80s_polysynth(
        [freq, freq * 1.0024],
        duration=duration,
        velocity=velocity * 0.74,
        sample_rate=sample_rate,
    )
    # Warm muted-bell formant body + low-cutoff console brass sheen
    body = lowpass_filter(raw, cutoff_hz=1180.0, order=3, sample_rate=sample_rate)
    nasal = bandpass_filter(raw, 480.0, 1280.0, order=2, sample_rate=sample_rate)
    combined = (body * np.float32(0.76) + nasal * np.float32(0.28)).astype(np.float32)
    n = combined.shape[0]
    env = adsr_envelope(
        n,
        attack_s=min(0.16, duration * 0.28),
        decay_s=min(0.22, duration * 0.24),
        sustain=0.80,
        release_s=min(0.26, duration * 0.30),
        sample_rate=sample_rate,
    )
    return (combined * env[:, np.newaxis] * np.float32(0.76)).astype(np.float32)


def synth_bowed_cello_pedal(  # pylint: disable=too-many-locals
    freq: float,
    duration: float,
    velocity: float = 0.85,
    seed: int = 7501,
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    """Dark bowed low-cello harmonic layer (for layering above mono synth_sub_bass)."""
    n = max(1, int(round(duration * sample_rate)))
    t = np.arange(n, dtype=np.float64) / float(sample_rate)

    # Slow dark cello bow vibrato blooming gently after 220 ms
    vib_env = np.clip((t - 0.22) / 0.32, 0.0, 1.0)
    vib = 1.0 + 0.0042 * vib_env * np.sin(2.0 * np.pi * 4.4 * t)

    # Stereo bowed pair slightly detuned (+3.5 / -3.5 cents) for wide dark upper harmonics
    left_acc = np.zeros(n, dtype=np.float64)
    right_acc = np.zeros(n, dtype=np.float64)
    for det_cents, pan_l, pan_r in ((-3.5, 0.72, 0.28), (3.5, 0.28, 0.72)):
        ratio = 2.0 ** (det_cents / 1200.0)
        ph = np.cumsum(freq * 2.0 * ratio * vib) / float(sample_rate)
        saw = 2.0 * (ph % 1.0) - 1.0
        tri = 4.0 * np.abs((ph % 1.0) - 0.5) - 1.0
        tone = 0.62 * saw + 0.38 * tri
        left_acc += tone * pan_l
        right_acc += tone * pan_r

    stereo = np.column_stack((left_acc, right_acc)).astype(np.float32)
    # Rosin bow friction texture
    rng = np.random.default_rng(int(seed) + int(round(freq * 10)))
    rosin = bandpass_filter(
        rng.standard_normal((n, 2)).astype(np.float32),
        620.0,
        2400.0,
        order=2,
        sample_rate=sample_rate,
    )
    stereo = stereo + rosin * np.float32(0.055)
    # Keep sub territory (< 120 Hz) strictly mono for synth_sub_bass; sculpt cello chest + bite
    mid_cello = highpass_filter(stereo, cutoff_hz=175.0, order=4, sample_rate=sample_rate)
    mid_cello = lowpass_filter(mid_cello, cutoff_hz=1650.0, order=3, sample_rate=sample_rate)

    env = adsr_envelope(
        n,
        attack_s=min(0.18, duration * 0.22),
        decay_s=min(0.28, duration * 0.22),
        sustain=0.82,
        release_s=min(0.24, duration * 0.25),
        sample_rate=sample_rate,
    )
    return (
        soft_clip(mid_cello * env[:, np.newaxis], drive=1.18) * np.float32(0.54 * velocity)
    ).astype(np.float32)


def synth_suspense_timpani(  # pylint: disable=too-many-locals
    pitch_hz: float = 92.5,
    duration: float = 1.65,
    seed: int = 7601,
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    """Console orchestral muffled timpani swell tuned to F# Minor suspense roots."""
    n = max(1, int(round(duration * sample_rate)))
    t = np.arange(n, dtype=np.float64) / float(sample_rate)
    rng = np.random.default_rng(seed)

    f_env = pitch_hz * (1.0 - 0.05 * np.exp(-t / 0.042))
    phase = 2.0 * np.pi * np.cumsum(f_env) / float(sample_rate)
    kettle = (
        0.74 * np.sin(phase)
        + 0.22 * np.sin(1.50 * phase) * np.exp(-t / 0.45)
        + 0.10 * np.sin(2.01 * phase) * np.exp(-t / 0.22)
    )
    felt = lowpass_filter(
        rng.standard_normal(n).astype(np.float32),
        cutoff_hz=360.0,
        order=2,
        sample_rate=sample_rate,
    )
    raw = (kettle * np.exp(-t / 0.68)).astype(np.float32) + felt * (
        np.exp(-t / 0.036) * 0.22
    ).astype(np.float32)

    att = np.minimum(1.0, t / 0.014).astype(np.float32)
    fade = min(n, int(0.07 * sample_rate))
    if fade > 0:
        att[-fade:] *= np.linspace(1.0, 0.0, fade, dtype=np.float32)
    warm = lowpass_filter(raw * att, cutoff_hz=560.0, order=3, sample_rate=sample_rate)
    return (soft_clip(warm, drive=1.15) * np.float32(0.86)).astype(np.float32)


def synth_muted_rim_tick(
    pitch_hz: float = 1120.0,
    duration: float = 0.068,
    seed: int = 7651,
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    """Tight nervous muted snare-rim / clockwork wood click shaped via transient_shaper."""
    n = max(1, int(round(duration * sample_rate)))
    t = np.arange(n, dtype=np.float64) / float(sample_rate)
    rng = np.random.default_rng(seed)

    shell = (
        0.58 * np.sin(2.0 * np.pi * pitch_hz * t) * np.exp(-t / 0.011)
        + 0.30 * np.sin(2.0 * np.pi * (pitch_hz * 1.62) * t) * np.exp(-t / 0.007)
        + 0.16 * np.sin(2.0 * np.pi * 245.0 * t) * np.exp(-t / 0.018)
    ).astype(np.float32)
    wire = bandpass_filter(
        rng.standard_normal(n).astype(np.float32),
        1600.0,
        6200.0,
        order=2,
        sample_rate=sample_rate,
    ) * (np.exp(-t / 0.016) * 0.34).astype(np.float32)

    raw = (shell + wire) * np.minimum(1.0, t / 0.0012).astype(np.float32)
    crisp = transient_shaper(
        raw,
        attack_boost=0.42,
        sustain_cut=0.38,
        fast_ms=2.4,
        slow_ms=26.0,
        sample_rate=sample_rate,
    )
    return (crisp * np.float32(0.82)).astype(np.float32)


# ---------------------------------------------------------------------------
# Internal Helpers
# ---------------------------------------------------------------------------


def _hit_celesta_rr(
    cache: dict[int, VelocityRoundRobinVoice],
    midi_val: int,
    velocity: float,
    seed: int,
) -> np.ndarray:
    """Trigger a round-robin celesta/harp note, lazily initializing the 4-layer voice."""
    if midi_val not in cache:
        base_note = synth_celesta_harp_note(midi_to_freq(midi_val), duration=0.84, velocity=0.90)
        cache[midi_val] = VelocityRoundRobinVoice(
            base_note,
            layers=4,
            pitch_cents=8.5,
            lpf_min_hz=2100.0,
            lpf_max_hz=7200.0,
            transient_snap=0.22,
            scale_amplitude=False,
            seed=seed + midi_val * 17,
        )
    return cache[midi_val].hit(velocity=velocity)


def _render_shakuhachi_events(  # pylint: disable=too-many-locals
    events: tuple[tuple[int, int, str, float, float, str | None], ...],
    bars: int,
    start_bar_global: int,
    seed: int,
    pan_center: float = -0.08,
) -> np.ndarray:
    """Render shakuhachi event tuples snapped cleanly to HARMONY_TRACK."""
    total_n = bars * SAMPLES_PER_BAR
    buf = make_stereo_buffer(total_n)
    for b_off, step, note_name, dur_steps, vel, slide_from in events:
        if b_off >= bars:
            continue
        g_bar = start_bar_global + b_off
        snapped = HARMONY_TRACK.snap_to_harmony(
            note_to_midi(note_name), bar=g_bar, mode="chord_or_scale"
        )
        f_note = midi_to_freq(snapped)
        f_slide = freq_of(slide_from) if slide_from is not None else None
        dur_s = step_duration_s(dur_steps + 0.35)
        pos = b_off * SAMPLES_PER_BAR + step_to_sample(step)
        tone = synth_shakuhachi_note(
            f_note,
            duration=dur_s,
            slide_from_freq=f_slide,
            vibrato_hz=5.0,
            vibrato_depth=0.0066,
            seed=seed + b_off * 23 + step,
        )
        pan = pan_center + 0.08 * float(np.sin(b_off * 0.8 + step * 0.2))
        mix_into(buf, tone, pos, gain=vel * 0.90, pan=pan)
    return buf


# ---------------------------------------------------------------------------
# Act-Specific & Interlocking Melodic Pattern Generators
# ---------------------------------------------------------------------------


def shakuhachi_act1_10bars(start_bar_global: int = 1, seed: int = 7101) -> np.ndarray:
    """Act 1 (Bars 1-10): isolated rising-and-dipping shakuhachi phrases with ~45% open space."""
    dry = _render_shakuhachi_events(
        ACT1_SHAKUHACHI_PHRASES, bars=10, start_bar_global=start_bar_global, seed=seed
    )
    return stereo_reverb_swell(dry, wet_curve=0.36, feedback=0.82, damp=0.42)


def celesta_act1_10bars(  # pylint: disable=too-many-locals
    start_bar_global: int = 1,
    seed: int = 7201,
) -> np.ndarray:
    """Act 1 (Bars 1-10): lonely crystalline celesta fragments breathing in shakuhachi rests."""
    total_n = 10 * SAMPLES_PER_BAR
    buf = make_stereo_buffer(total_n)
    rr_cache: dict[int, VelocityRoundRobinVoice] = {}

    # Sparse fragments placed primarily in Bar 1, Bar 5, and sparse phrase tails
    frag_events = (
        (0, 4, "G#5", 0.76, 0.24),
        (0, 9, "C#6", 0.72, -0.22),
        (0, 14, "A5", 0.68, 0.18),
        (3, 14, "G5", 0.70, 0.28),
        (4, 0, "F#5", 0.78, -0.26),
        (4, 3, "B5", 0.74, 0.26),
        (4, 7, "G#5", 0.72, -0.18),
        (4, 12, "C#6", 0.68, 0.22),
        (7, 14, "A5", 0.70, -0.24),
        (9, 8, "G#5", 0.72, 0.26),
        (9, 13, "B5", 0.74, -0.20),
    )
    for b_off, step, note_name, vel, pan in frag_events:
        g_bar = start_bar_global + b_off
        snapped = HARMONY_TRACK.snap_to_harmony(
            note_to_midi(note_name), bar=g_bar, mode="chord_or_scale"
        )
        hit = _hit_celesta_rr(rr_cache, snapped, vel, seed)
        pos = b_off * SAMPLES_PER_BAR + step_to_sample(step)
        mix_into(buf, hit, pos, gain=vel * 0.78, pan=pan)

    delayed = effect_dotted_delay(buf, bpm=BPM, mix=0.28, feedback=0.36, cutoff_hz=3800.0)
    return stereo_reverb_swell(delayed, wet_curve=0.38, feedback=0.82, damp=0.40)


def render_act2_call_response(  # pylint: disable=too-many-locals
    bars: int = 10,
    start_bar_global: int = 11,
    seed: int = 7301,
    apply_reverb: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Act 2 (Bars 11-20): CallResponseSequencer trading shakuhachi & celesta without overlap."""
    total_n = bars * SAMPLES_PER_BAR
    raw_shaku = _render_shakuhachi_events(
        ACT2_SHAKUHACHI_CALLS,
        bars=bars,
        start_bar_global=start_bar_global,
        seed=seed,
        pan_center=-0.16,
    )

    raw_celesta = make_stereo_buffer(total_n)
    rr_cache: dict[int, VelocityRoundRobinVoice] = {}
    for b_off, step, note_name, _, vel in ACT2_CELESTA_RESPONSES:
        if b_off >= bars:
            continue
        g_bar = start_bar_global + b_off
        snapped = HARMONY_TRACK.snap_to_harmony(
            note_to_midi(note_name), bar=g_bar, mode="chord_or_scale"
        )
        hit = _hit_celesta_rr(rr_cache, snapped, vel, seed + 40)
        pos = b_off * SAMPLES_PER_BAR + step_to_sample(step)
        pan = 0.24 if (step % 4 == 0) else 0.14
        mix_into(raw_celesta, hit, pos, gain=vel * 0.84, pan=pan)

    # Strict non-overlapping alternation: 3.5-beat call -> 0.5 rest -> 3.5 answer -> 0.5 rest
    seq = CallResponseSequencer(
        SAMPLES_PER_BAR,
        call_beats=3.5,
        rest_after_call_beats=0.5,
        response_beats=3.5,
        rest_after_response_beats=0.5,
        crossfade_ms=12.0,
        sample_rate=SAMPLE_RATE,
    )
    shaku_dry, celesta_dry, _ = seq.render_alternation(raw_shaku, raw_celesta, bars=bars)

    if not apply_reverb:
        return shaku_dry, celesta_dry

    shaku_wet = stereo_reverb_swell(shaku_dry, wet_curve=0.34, feedback=0.80, damp=0.44)
    celesta_wet = stereo_reverb_swell(celesta_dry, wet_curve=0.36, feedback=0.80, damp=0.42)
    return shaku_wet, celesta_wet


def shakuhachi_act3_convergence_12bars(start_bar_global: int = 21, seed: int = 7401) -> np.ndarray:
    """Act 3 (Bars 21-32): soaring shakuhachi theme weaving in 3-part interwoven counterpoint."""
    dry = _render_shakuhachi_events(
        ACT3_SHAKUHACHI_CONVERGENCE,
        bars=12,
        start_bar_global=start_bar_global,
        seed=seed,
        pan_center=-0.10,
    )
    return stereo_reverb_swell(dry, wet_curve=0.38, feedback=0.83, damp=0.40)


def celesta_act3_counterpoint_12bars(  # pylint: disable=too-many-locals
    start_bar_global: int = 21,
    seed: int = 7441,
) -> np.ndarray:
    """Act 3 (Bars 21-32): off-kilter crystalline celesta weaving around shakuhachi & horn."""
    bars = 12
    total_n = bars * SAMPLES_PER_BAR
    buf = make_stereo_buffer(total_n)
    rr_cache: dict[int, VelocityRoundRobinVoice] = {}

    # Off-kilter 3+3+2+3+5 counter-arp steps leaving room for shakuhachi attacks
    bar_steps = (0, 3, 6, 8, 11, 14)
    idx_pattern = (4, 2, 3, 4, 1, 3)

    all_steps: list[int] = []
    meta: list[tuple[int, int, int]] = []
    for b_idx in range(bars):
        for pat_i, st in enumerate(bar_steps):
            all_steps.append(b_idx * 16 + st)
            meta.append((b_idx, pat_i, st))

    humanized = humanize_grid(
        all_steps,
        samples_per_bar=SAMPLES_PER_BAR,
        steps_per_bar=16,
        swing=0.52,
        jitter_ms=2.4,
        seed=seed + 19,
    )
    for (pos, vel_mult), (b_idx, pat_i, st) in zip(humanized, meta):
        g_bar = start_bar_global + b_idx
        _, chord_notes = chord_spec_for_bar(g_bar)
        note_str = chord_notes[idx_pattern[pat_i % len(idx_pattern)] % len(chord_notes)]
        midi_val = note_to_midi(note_str) + 24  # Crystalline upper celesta register
        snapped = HARMONY_TRACK.snap_to_harmony(midi_val, bar=g_bar, mode="chord")
        vel = (0.86 if st in (3, 11) else 0.72) * vel_mult
        hit = _hit_celesta_rr(rr_cache, snapped, vel, seed)
        pan = 0.22 + 0.16 * float(np.sin(b_idx * 1.1 + pat_i * 0.9))
        mix_into(buf, hit, pos, gain=vel * 0.64, pan=pan)

    delayed = effect_dotted_delay(buf, bpm=BPM, mix=0.26, feedback=0.38, cutoff_hz=4200.0)
    return stereo_reverb_swell(delayed, wet_curve=0.34, feedback=0.80, damp=0.40)


def horn_strings_act3_12bars(  # pylint: disable=too-many-locals
    start_bar_global: int = 21,
) -> np.ndarray:
    """Act 3 (Bars 21-32): warm console muted French horn counter-line + swelling analog strings."""
    bars = 12
    total_n = bars * SAMPLES_PER_BAR
    buf = make_stereo_buffer(total_n)

    # 1) Swelling dark console RPG strings locked to the 6-chord modal progression
    for b_idx in range(bars):
        g_bar = start_bar_global + b_idx
        _, chord_notes = chord_spec_for_bar(g_bar)
        freqs = [midi_to_freq(note_to_midi(n) + 12) for n in chord_notes[:4]]
        dur_s = step_duration_s(17.0)
        strings = synth_analog_strings(
            freqs,
            duration=dur_s,
            cutoff_hz=1720.0 if b_idx < 6 else 2240.0,
        )
        strings = highpass_filter(strings, cutoff_hz=190.0, order=2)
        swell_gain = 0.48 + 0.24 * (b_idx / float(max(1, bars - 1)))
        mix_into(buf, strings, b_idx * SAMPLES_PER_BAR, gain=swell_gain, pan=0.0)

    # 2) Third thematic answering line: muted French horn weaving in mid-register
    for b_off, st, note_name, dur_st, vel in ACT3_HORN_COUNTERLINE:
        if b_off >= bars:
            continue
        g_bar = start_bar_global + b_off
        snapped = HARMONY_TRACK.snap_to_harmony(
            note_to_midi(note_name), bar=g_bar, mode="chord_or_scale"
        )
        horn = synth_muted_horn_note(
            midi_to_freq(snapped), duration=step_duration_s(dur_st), velocity=vel
        )
        pos = b_off * SAMPLES_PER_BAR + step_to_sample(st)
        mix_into(buf, horn, pos, gain=vel * 0.72, pan=-0.22)

    wet_curve = np.linspace(0.30, 0.46, total_n, dtype=np.float32)
    return stereo_reverb_swell(buf, wet_curve=wet_curve, feedback=0.84, damp=0.42)


def shakuhachi_act4_echoes_8bars(start_bar_global: int = 33, seed: int = 7501) -> np.ndarray:
    """Act 4 (Bars 33-40): separated questioning shakuhachi echoes in staggered bars."""
    dry = _render_shakuhachi_events(
        ACT4_SHAKUHACHI_ECHOES,
        bars=8,
        start_bar_global=start_bar_global,
        seed=seed,
        pan_center=-0.22,
    )
    return stereo_reverb_swell(dry, wet_curve=0.46, feedback=0.84, damp=0.42)


def celesta_act4_fractured_8bars(  # pylint: disable=too-many-locals
    start_bar_global: int = 33,
    seed: int = 7541,
) -> np.ndarray:
    """Act 4 (Bars 33-40): staggered celesta echoes punctuated by slice_and_reverse shimmers."""
    bars = 8
    total_n = bars * SAMPLES_PER_BAR
    buf = make_stereo_buffer(total_n)
    rr_cache: dict[int, VelocityRoundRobinVoice] = {}

    # Staggered on Bars 34 (idx 1), 37 (idx 4), 40 (idx 7) — separate from shakuhachi & horn
    echo_events = (
        (1, 0, "G#5", 0.80, 0.28),
        (1, 3, "F#5", 0.76, -0.24),
        (1, 7, "C#6", 0.74, 0.24),
        (1, 11, "A5", 0.70, -0.20),
        (4, 2, "B5", 0.80, 0.26),
        (4, 5, "F#5", 0.76, -0.26),
        (4, 9, "G#5", 0.74, 0.22),
        (7, 0, "C#6", 0.82, -0.24),
        (7, 4, "B5", 0.78, 0.26),
        (7, 8, "G#5", 0.74, -0.20),
        (7, 12, "F#5", 0.72, 0.20),
    )
    for b_off, st, note_name, vel, pan in echo_events:
        g_bar = start_bar_global + b_off
        snapped = HARMONY_TRACK.snap_to_harmony(
            note_to_midi(note_name), bar=g_bar, mode="chord_or_scale"
        )
        hit = _hit_celesta_rr(rr_cache, snapped, vel, seed)
        pos = b_off * SAMPLES_PER_BAR + step_to_sample(st)
        mix_into(buf, hit, pos, gain=vel * 0.78, pan=pan)

    # Apply slice_and_reverse ghostly harmonic shimmers on Bars 34 (idx 1) and 40 (idx 7)
    for rev_bar in (1, 7):
        s0 = rev_bar * SAMPLES_PER_BAR
        s1 = s0 + SAMPLES_PER_BAR
        buf[s0:s1] = slice_and_reverse(
            buf[s0:s1], slices=16, reverse_indices=(6, 7, 13, 14, 15), fade_ms=4.0
        )

    delayed = effect_dotted_delay(buf, bpm=BPM, mix=0.34, feedback=0.40, cutoff_hz=3600.0)
    return stereo_reverb_swell(delayed, wet_curve=0.44, feedback=0.84, damp=0.40)


def horn_strings_act4_echoes_8bars(start_bar_global: int = 33) -> np.ndarray:
    """Act 4 (Bars 33-40): solitary muted French horn sighs in staggered Bars 35 & 39."""
    bars = 8
    total_n = bars * SAMPLES_PER_BAR
    buf = make_stereo_buffer(total_n)

    horn_sighs = (
        (2, 2, "D4", 6.2, 0.78),
        (2, 9, "A3", 5.8, 0.72),
        (6, 2, "G3", 6.0, 0.76),
        (6, 9, "F#3", 5.8, 0.72),
    )
    for b_off, st, note_name, dur_st, vel in horn_sighs:
        g_bar = start_bar_global + b_off
        snapped = HARMONY_TRACK.snap_to_harmony(
            note_to_midi(note_name), bar=g_bar, mode="chord_or_scale"
        )
        horn = synth_muted_horn_note(
            midi_to_freq(snapped), duration=step_duration_s(dur_st), velocity=vel
        )
        pos = b_off * SAMPLES_PER_BAR + step_to_sample(st)
        mix_into(buf, horn, pos, gain=vel * 0.74, pan=0.18)

    return stereo_reverb_swell(buf, wet_curve=0.48, feedback=0.84, damp=0.44)


def shakuhachi_act5_outro_6bars(start_bar_global: int = 41, seed: int = 7601) -> np.ndarray:
    """Act 5 (Bars 41-46): final rising statement dipping onto unresolved C#7sus4/F#m(add9)."""
    bars = 6
    total_n = bars * SAMPLES_PER_BAR
    dry = _render_shakuhachi_events(
        ACT5_FINAL_SUSPENSION,
        bars=bars,
        start_bar_global=start_bar_global,
        seed=seed,
        pan_center=-0.06,
    )
    wet_curve = np.linspace(0.34, 0.62, total_n, dtype=np.float32)
    return stereo_reverb_swell(dry, wet_curve=wet_curve, feedback=0.86, damp=0.40)


def celesta_act5_outro_6bars(  # pylint: disable=too-many-locals
    start_bar_global: int = 41,
    seed: int = 7641,
) -> np.ndarray:
    """Act 5 (Bars 41-46): fragile celesta chimes trailing into unresolved G#5 / C#6 air."""
    bars = 6
    total_n = bars * SAMPLES_PER_BAR
    buf = make_stereo_buffer(total_n)
    rr_cache: dict[int, VelocityRoundRobinVoice] = {}

    outro_notes = (
        (0, 12, "G#5", 0.74, 0.24),
        (1, 12, "C#6", 0.72, -0.22),
        (2, 12, "A5", 0.76, 0.26),
        (3, 8, "G5", 0.72, -0.24),
        (4, 4, "B5", 0.70, 0.22),
        (4, 12, "G#5", 0.68, -0.20),
        (5, 4, "G#5", 0.62, 0.16),
        (5, 10, "C#6", 0.52, -0.16),
    )
    for b_off, st, note_name, vel, pan in outro_notes:
        g_bar = start_bar_global + b_off
        snapped = HARMONY_TRACK.snap_to_harmony(
            note_to_midi(note_name), bar=g_bar, mode="chord_or_scale"
        )
        hit = _hit_celesta_rr(rr_cache, snapped, vel, seed)
        pos = b_off * SAMPLES_PER_BAR + step_to_sample(st)
        mix_into(buf, hit, pos, gain=vel * 0.72, pan=pan)

    delayed = effect_dotted_delay(buf, bpm=BPM, mix=0.34, feedback=0.42, cutoff_hz=3400.0)
    wet_curve = np.linspace(0.36, 0.64, total_n, dtype=np.float32)
    return stereo_reverb_swell(delayed, wet_curve=wet_curve, feedback=0.86, damp=0.42)


def horn_strings_act5_outro_6bars(start_bar_global: int = 41) -> np.ndarray:
    """Act 5 (Bars 41-46): dark strings & final unresolved C#7sus4 -> F#m(add9) halo."""
    bars = 6
    total_n = bars * SAMPLES_PER_BAR
    buf = make_stereo_buffer(total_n)

    for b_idx in range(bars):
        g_bar = start_bar_global + b_idx
        _, chord_notes = chord_spec_for_bar(g_bar)
        freqs = [midi_to_freq(note_to_midi(n) + 12) for n in chord_notes[:4]]
        dur_s = step_duration_s(17.2)
        strings = synth_analog_strings(
            freqs,
            duration=dur_s,
            cutoff_hz=1650.0 if b_idx < 4 else 1280.0,
        )
        strings = highpass_filter(strings, cutoff_hz=185.0, order=2)
        g_bar_gain = 0.56 if b_idx < 4 else (0.50 if b_idx == 4 else 0.42)
        mix_into(buf, strings, b_idx * SAMPLES_PER_BAR, gain=g_bar_gain, pan=0.0)

    # Solitary horn sustaining the final C#7sus4 suspension into Bar 46
    horn_sus = synth_muted_horn_note(freq_of("G#3"), duration=step_duration_s(18.0), velocity=0.72)
    mix_into(buf, horn_sus, 4 * SAMPLES_PER_BAR + step_to_sample(4), gain=0.62, pan=-0.16)

    wet_curve = np.linspace(0.34, 0.62, total_n, dtype=np.float32)
    return stereo_reverb_swell(buf, wet_curve=wet_curve, feedback=0.86, damp=0.44)


# ---------------------------------------------------------------------------
# Modern-Hybrid Pulse, Sub-Cello Anchor & Suspense Perc/FX Generators
# ---------------------------------------------------------------------------


def modern_pulse_arp_loop(  # pylint: disable=too-many-locals
    bars: int = 10,
    mode: str = "pulse",
    start_bar_global: int = 11,
    seed: int = 7701,
) -> np.ndarray:
    """50%-modern pulsing polysynth ostinato with sync_lfo filter movement & dotted delay."""
    total_n = bars * SAMPLES_PER_BAR
    buf = make_stereo_buffer(total_n)

    if mode == "convergence":
        arp_steps = (0, 2, 4, 6, 8, 10, 12, 14)
        idx_order = (0, 2, 4, 3, 1, 2, 4, 3)
        rate_sched: str | list[tuple[float, str]] = [
            (0.0, "1/8"),
            (4.0, "1/8T"),
            (8.0, "1/16"),
            (10.0, "1/8"),
        ]
    elif mode == "fractured":
        arp_steps = (0, 6, 10, 14)
        idx_order = (0, 4, 2, 3)
        rate_sched = [(0.0, "1/4"), (4.0, "1/8.")]
    else:
        arp_steps = (0, 2, 4, 6, 8, 10, 12, 14)
        idx_order = (0, 2, 3, 2, 4, 2, 3, 1)
        rate_sched = [(0.0, "1/8"), (6.0, "1/8T")]

    for b_idx in range(bars):
        g_bar = start_bar_global + b_idx
        _, chord_notes = chord_spec_for_bar(g_bar)
        for pat_i, st in enumerate(arp_steps):
            note_str = chord_notes[idx_order[pat_i % len(idx_order)] % len(chord_notes)]
            midi_val = note_to_midi(note_str) + 12
            snapped = HARMONY_TRACK.snap_to_harmony(midi_val, bar=g_bar, mode="chord")
            f_hz = midi_to_freq(snapped)
            vel = 0.84 if st in (0, 8) else (0.70 if st in (4, 12) else 0.58)
            dur_s = step_duration_s(1.65 if mode != "fractured" else 2.2)
            pulse = synth_80s_polysynth(
                [f_hz, f_hz * 1.003],
                duration=dur_s,
                velocity=vel * 0.78,
                sample_rate=SAMPLE_RATE,
            )
            pos = b_idx * SAMPLES_PER_BAR + step_to_sample(st)
            pan = -0.32 + 0.64 * ((pat_i % 4) / 3.0)
            mix_into(buf, pulse, pos, gain=vel * 0.42, pan=pan)

    # Full-bandwidth modern LFO-modulated filter movement via sync_lfo
    lfo = sync_lfo(
        total_n,
        SAMPLES_PER_BAR,
        rate_schedule=rate_sched,
        shape="triangle" if mode == "convergence" else "sine",
        bipolar=False,
        seed=seed,
    )
    dark_path = lowpass_filter(buf, cutoff_hz=680.0, order=3)
    bright_hz = 4200.0 if mode == "convergence" else 3100.0
    bright_path = lowpass_filter(buf, cutoff_hz=bright_hz, order=2)
    mod_w = (0.18 + 0.72 * lfo)[:, np.newaxis]
    modulated = (
        dark_path * (np.float32(1.0) - mod_w) + bright_path * mod_w
    ).astype(np.float32)
    modulated = highpass_filter(modulated, cutoff_hz=155.0, order=2)

    delayed = effect_dotted_delay(
        modulated,
        bpm=BPM,
        mix=0.34 if mode != "fractured" else 0.42,
        feedback=0.44,
        cutoff_hz=3200.0,
    )
    return effect_stereo_chorus(delayed, rate=0.38, depth_ms=2.4, mix=0.22)


def sub_cello_anchor_loop(  # pylint: disable=too-many-locals
    bars: int = 10,
    mode: str = "pedal",
    start_bar_global: int = 1,
    seed: int = 7801,
) -> np.ndarray:
    """Hybrid modern synth_sub_bass + wide bowed low cello sculpted via multiband & stereo width."""
    total_n = bars * SAMPLES_PER_BAR
    buf = make_stereo_buffer(total_n)

    for b_idx in range(bars):
        g_bar = start_bar_global + b_idx
        root_name = bass_root_for_bar(g_bar)
        next_name = bass_root_for_bar(min(46, g_bar + 1))
        f_root = freq_of(root_name)
        f_next = freq_of(next_name)

        if mode == "heartbeat" and b_idx >= bars - 2:
            # Faint sub heartbeat pulse on Bars 45-46 (unresolved breath)
            beat_steps = (0, 3, 8, 11) if b_idx == bars - 2 else (0, 3, 8)
            for idx_h, st in enumerate(beat_steps):
                vel = (0.64 if idx_h % 2 == 0 else 0.42) * (1.0 if b_idx == bars - 2 else 0.72)
                sub_hb = synth_sub_bass(
                    f_root,
                    duration=step_duration_s(2.4),
                    attack_s=0.024,
                )
                pos = b_idx * SAMPLES_PER_BAR + step_to_sample(st)
                mix_into(buf, sub_hb, pos, gain=vel * 0.85, pan=0.0)
            cello_fade = synth_bowed_cello_pedal(
                f_root,
                duration=step_duration_s(15.0 if b_idx == bars - 2 else 11.0),
                velocity=0.52 if b_idx == bars - 2 else 0.36,
                seed=seed + b_idx,
            )
            mix_into(buf, cello_fade, b_idx * SAMPLES_PER_BAR, gain=0.65, pan=0.0)
            continue

        if mode == "whisper":
            # Act 1 subtle low anchor entering gently
            dur_s = step_duration_s(15.8)
            sub = synth_sub_bass(f_root, duration=dur_s, attack_s=0.055)
            cello = synth_bowed_cello_pedal(
                f_root, duration=dur_s, velocity=0.62, seed=seed + b_idx
            )
            mix_into(buf, sub, b_idx * SAMPLES_PER_BAR, gain=0.68, pan=0.0)
            mix_into(buf, cello, b_idx * SAMPLES_PER_BAR, gain=0.62, pan=0.0)
        elif mode == "convergence":
            # Act 3 swelling hybrid sub + rich bowed cello with smooth bar-end portamento
            dur_a = step_duration_s(12.2)
            dur_b = step_duration_s(4.2)
            sub_a = synth_sub_bass(f_root, duration=dur_a, attack_s=0.018)
            sub_b = synth_sub_bass(f_root, duration=dur_b, slide_to_freq=f_next, attack_s=0.016)
            cello = synth_bowed_cello_pedal(
                f_root, duration=step_duration_s(16.4), velocity=0.96, seed=seed + b_idx
            )
            mix_into(buf, sub_a, b_idx * SAMPLES_PER_BAR, gain=0.96, pan=0.0)
            mix_into(buf, sub_b, b_idx * SAMPLES_PER_BAR + step_to_sample(12), gain=0.88, pan=0.0)
            mix_into(buf, cello, b_idx * SAMPLES_PER_BAR, gain=0.92, pan=0.0)
        else:
            # Act 2 / Act 4 / Act 5 Bars 41-44 steady brooding pedal
            dur_s = step_duration_s(16.2)
            sub = synth_sub_bass(f_root, duration=dur_s, attack_s=0.025)
            cello = synth_bowed_cello_pedal(
                f_root, duration=dur_s, velocity=0.78, seed=seed + b_idx
            )
            mix_into(buf, sub, b_idx * SAMPLES_PER_BAR, gain=0.84, pan=0.0)
            mix_into(buf, cello, b_idx * SAMPLES_PER_BAR, gain=0.76, pan=0.0)

    # Rock-solid mono sub < 120 Hz + wide stereo upper bowed cello harmonics
    lo_b, mid_b, hi_b = multiband_split(buf, low_hz=135.0, high_hz=1800.0)
    shaped = (
        lo_b * np.float32(1.06)
        + soft_clip(mid_b, drive=1.22) * np.float32(0.96)
        + hi_b * np.float32(0.86)
    ).astype(np.float32)
    return stereo_width_sculpt(
        shaped,
        sub_mono_hz=135.0,
        mid_width=1.24,
        high_width=1.44,
        high_hz=1800.0,
        sample_rate=SAMPLE_RATE,
    )


def suspense_perc_fx_loop(  # pylint: disable=too-many-locals,too-many-branches,too-many-statements
    bars: int = 10,
    mode: str = "act2",
    start_bar_global: int = 11,
    seed: int = 7901,
) -> np.ndarray:
    """Hybrid timpani, Euclidean(5,16) muted rim ticks, reverse swells & slice-reverse FX."""
    total_n = bars * SAMPLES_PER_BAR
    buf = make_stereo_buffer(total_n)

    rim_rr = VelocityRoundRobinVoice(
        synth_muted_rim_tick(pitch_hz=1120.0, duration=0.068, seed=seed + 1),
        layers=4,
        pitch_cents=11.0,
        lpf_min_hz=2400.0,
        lpf_max_hz=7600.0,
        transient_snap=0.30,
        seed=seed + 2,
    )
    rim_low_rr = VelocityRoundRobinVoice(
        synth_muted_rim_tick(pitch_hz=760.0, duration=0.074, seed=seed + 3),
        layers=4,
        pitch_cents=9.0,
        lpf_min_hz=1800.0,
        lpf_max_hz=5200.0,
        transient_snap=0.22,
        seed=seed + 4,
    )

    # Reusable ghostly breath chord transient for effect_reverse_swell
    breath_hit = synth_analog_strings(
        [freq_of("F#3"), freq_of("C#4"), freq_of("G#4")],
        duration=0.42,
        cutoff_hz=2600.0,
    )
    tick_snap = synth_muted_rim_tick(pitch_hz=960.0, duration=0.065, seed=seed + 9)
    mix_into(breath_hit, tick_snap, 0, gain=0.48, pan=0.0)

    if mode == "act1":
        # Sparse ghostly reverse swells (Bars 1, 5, 10) + isolated distant timpani downbeats
        for rev_bar, swell_beats, gain_sw in ((0, 3.0, 0.56), (4, 3.5, 0.62), (9, 4.0, 0.74)):
            if rev_bar < bars:
                sw_len = int(round((swell_beats / 4.0) * SAMPLES_PER_BAR))
                swell = effect_reverse_swell(breath_hit, sw_len, curve=2.3, reverb_tail=True)
                pos = (rev_bar + 1) * SAMPLES_PER_BAR - sw_len
                mix_into(buf, swell, max(0, pos), gain=gain_sw, pan=0.0)
        for t_bar, note_n in ((0, "F#1"), (4, "C#2"), (8, "B1")):
            if t_bar < bars:
                timp = synth_suspense_timpani(
                    freq_of(note_n) * 2.0, duration=1.7, seed=seed + t_bar
                )
                mix_into(buf, timp, t_bar * SAMPLES_PER_BAR, gain=0.48, pan=-0.06)
        return stereo_reverb_swell(buf, wet_curve=0.38, feedback=0.82, damp=0.46)

    if mode in ("act2", "act3"):
        # Nervous euclidean_pattern(5, 16) muted snare-rim tick pulse (no heavy dance beat!)
        euc_steps = euclidean_pattern(5, 16, rotation=0 if mode == "act2" else 2)
        all_steps: list[int] = []
        meta_bar: list[tuple[int, int]] = []
        for b_idx in range(bars):
            for i_st, st in enumerate(euc_steps):
                all_steps.append(b_idx * 16 + int(st))
                meta_bar.append((b_idx, i_st))

        hum = humanize_grid(
            all_steps,
            samples_per_bar=SAMPLES_PER_BAR,
            steps_per_bar=16,
            swing=0.52,
            jitter_ms=2.2,
            seed=seed + 31,
        )
        tick_gain = 0.42 if mode == "act2" else 0.54
        for (pos, vel_mult), (b_idx, i_st) in zip(hum, meta_bar):
            vel = (0.88 if i_st == 0 else 0.62) * vel_mult
            hit = rim_rr.hit(velocity=vel) if (i_st % 2 == 0) else rim_low_rr.hit(velocity=vel)
            pan = -0.26 if (i_st % 2 == 0) else 0.28
            mix_into(buf, hit, pos, gain=tick_gain * vel, pan=pan)

        # Console timpani weighting major harmonic pivots (every 2 bars)
        for b_idx in range(0, bars, 2):
            g_bar = start_bar_global + b_idx
            f_timp = freq_of(bass_root_for_bar(g_bar)) * 2.0
            timp = synth_suspense_timpani(f_timp, duration=1.65, seed=seed + 60 + b_idx)
            mix_into(
                buf,
                timp,
                b_idx * SAMPLES_PER_BAR,
                gain=0.56 if mode == "act2" else 0.72,
                pan=-0.08,
            )
            if mode == "act3" and b_idx + 1 < bars:
                # Subtle anticipation timpani heartbeat on Beat 4-and
                timp_soft = synth_suspense_timpani(f_timp, duration=0.85, seed=seed + 90 + b_idx)
                mix_into(
                    buf,
                    timp_soft,
                    (b_idx + 1) * SAMPLES_PER_BAR + step_to_sample(14),
                    gain=0.40,
                    pan=0.08,
                )

        # Final-bar ghostly effect_reverse_swell pulling into the next Act
        sw_len = SAMPLES_PER_BAR
        swell = effect_reverse_swell(breath_hit, sw_len, curve=2.5, reverb_tail=True)
        mix_into(buf, swell, total_n - sw_len, gain=0.72, pan=0.0)
        return stereo_reverb_swell(buf, wet_curve=0.26, feedback=0.78, damp=0.46)

    if mode == "act4":
        # Fractured Uncertainty: sparse ticks + slice_and_reverse ghostly shimmers + Bar 40 swell
        euc_steps = euclidean_pattern(5, 16, rotation=1)
        for b_idx in range(bars):
            if b_idx in (0, 2, 4, 6):
                for i_st, st in enumerate(euc_steps[:3]):
                    hit = rim_low_rr.hit(velocity=0.64)
                    pos = b_idx * SAMPLES_PER_BAR + step_to_sample(int(st))
                    mix_into(buf, hit, pos, gain=0.34, pan=-0.22 if i_st % 2 == 0 else 0.24)
            if b_idx in (1, 3, 5):
                # Ghostly harmonic shimmer burst sliced & reversed
                g_bar = start_bar_global + b_idx
                _, chord_notes = chord_spec_for_bar(g_bar)
                shimmer = synth_analog_strings(
                    [midi_to_freq(note_to_midi(n) + 24) for n in chord_notes[:3]],
                    duration=step_duration_s(16.0),
                    cutoff_hz=2800.0,
                )
                shimmer = highpass_filter(shimmer, cutoff_hz=520.0, order=2)
                sliced = slice_and_reverse(
                    shimmer, slices=16, reverse_indices=(2, 3, 7, 10, 11, 14, 15), fade_ms=4.5
                )
                mix_into(buf, sliced, b_idx * SAMPLES_PER_BAR, gain=0.38, pan=0.0)

        swell = effect_reverse_swell(breath_hit, SAMPLES_PER_BAR, curve=2.2, reverb_tail=True)
        mix_into(buf, swell, total_n - SAMPLES_PER_BAR, gain=0.66, pan=0.0)
        return stereo_reverb_swell(buf, wet_curve=0.40, feedback=0.84, damp=0.42)

    # Act 5 ("act5", 6 bars): faint distant timpani & single ghostly breath swell before edge hang
    for t_bar, note_n, g_t in ((0, "F#1", 0.50), (2, "B1", 0.44), (4, "C#2", 0.40)):
        if t_bar < bars:
            timp = synth_suspense_timpani(
                freq_of(note_n) * 2.0, duration=1.8, seed=seed + 120 + t_bar
            )
            mix_into(buf, timp, t_bar * SAMPLES_PER_BAR, gain=g_t, pan=-0.05)
    sw_len = int(round(0.75 * SAMPLES_PER_BAR))
    swell = effect_reverse_swell(breath_hit, sw_len, curve=2.2, reverb_tail=True)
    mix_into(buf, swell, 4 * SAMPLES_PER_BAR - sw_len, gain=0.52, pan=0.0)
    return stereo_reverb_swell(buf, wet_curve=0.44, feedback=0.84, damp=0.44)
