# SPDX-License-Identifier: CC-BY-SA-4.0
# Copyright 2026 Dustin Massop
"""Hearthvale Ashes (Act II) voices and tragic G Minor/Phrygian pattern generators."""

from __future__ import annotations

import numpy as np

from groovebox import CallResponseSequencer
from synth import (
    adsr_envelope,
    bandpass_filter,
    effect_dotted_delay,
    effect_speaker_flavor,
    effect_tape_wobble,
    highpass_filter,
    lowpass_filter,
    make_stereo_buffer,
    mix_into,
    soft_clip,
    stereo_reverb_swell,
    stereo_width_sculpt,
    synth_analog_strings,
    synth_soft_bell_pluck,
    synth_sub_bass,
    synth_warm_minor_pad,
    transient_shaper,
)
from tracks.hearthvale_ashes.config import (
    BASS_ROOTS,
    BPM,
    CHORD_VOICINGS,
    HARMONY_TRACK,
    SAMPLE_RATE,
    SAMPLES_PER_BAR,
    freq_of,
    midi_to_freq,
    note_to_midi,
    step_duration_s,
    step_to_sample,
)

# ---------------------------------------------------------------------------
# Shared Core 8-Bar Hearthvale Melody Transformed to G Minor / Phrygian (Act II)
# Exact contour of Act I CORE_MOTIF_MAJOR with B->Bb, E->Eb, F#->F, & Phrygian Ab,
# spaced with sorrowful pauses totaling exactly 50.0% negative space (64 / 128 steps).
# Tuple format: (bar_0idx, step_0_15, note_name, dur_steps, velocity)
# ---------------------------------------------------------------------------

CORE_MOTIF_MINOR: tuple[tuple[int, int, str, float, float], ...] = (
    # Bar 1 (Gm9): Iconic rising call flattened to minor 3rd (D5 -> G5 -> A5 -> Bb5)
    (0, 0, "D5", 2.6, 0.80),
    (0, 4, "G5", 3.4, 0.90),
    (0, 10, "A5", 1.6, 0.82),
    (0, 12, "Bb5", 2.8, 0.94),
    # Bar 2 (Gm9): Broken descent stopping short on F5 (A5 -> G5 -> F5, long silence)
    (1, 0, "A5", 3.2, 0.86),
    (1, 6, "G5", 1.6, 0.78),
    (1, 8, "F5", 3.2, 0.82),
    # Bar 3 (Ebmaj7): Tragic bVI climb (Eb5 -> G5 -> Bb5, trailing into silence)
    (2, 0, "Eb5", 2.6, 0.80),
    (2, 4, "G5", 2.8, 0.86),
    (2, 8, "Bb5", 3.4, 0.92),
    # Bar 4 (Cm7): Hollow grieving sigh (G5 -> Eb5, wide empty breath)
    (3, 0, "G5", 4.2, 0.86),
    (3, 8, "Eb5", 2.8, 0.76),
    # Bar 5 (Abmaj7): Heartbreaking Phrygian Ab peak (C5 -> Eb5 -> G5 -> Ab5)
    (4, 0, "C5", 2.6, 0.78),
    (4, 4, "Eb5", 3.4, 0.86),
    (4, 10, "G5", 1.6, 0.84),
    (4, 12, "Ab5", 3.2, 0.96),
    # Bar 6 (D7sus4): Bleak Phrygian descent (G5 -> F5 -> Eb5 -> D5)
    (5, 0, "G5", 3.2, 0.90),
    (5, 6, "F5", 1.6, 0.82),
    (5, 8, "Eb5", 2.6, 0.80),
    (5, 12, "D5", 2.6, 0.78),
    # Bar 7 (Gm): Cold ruined hearth resolution (Bb4 -> D5 -> G5)
    (6, 0, "Bb4", 2.4, 0.76),
    (6, 4, "D5", 2.6, 0.82),
    (6, 8, "G5", 4.0, 0.88),
    # Bar 8 (Gm): Full bar of ash silence (16 steps negative space)
)

# Fragile dying memory fragment for Fading Embers Outro (Bars 34-38, 5 bars)
OUTRO_MEMORY_FRAGMENT: tuple[tuple[int, int, str, float, float], ...] = (
    (0, 0, "D5", 2.8, 0.76),
    (0, 4, "G5", 3.6, 0.82),
    (0, 12, "Bb5", 2.8, 0.84),
    (1, 0, "A5", 3.2, 0.74),
    (1, 8, "F5", 3.2, 0.68),
    (2, 0, "Eb5", 3.4, 0.72),
    (2, 8, "Ab5", 3.6, 0.76),
    (3, 0, "G5", 4.2, 0.68),
    (3, 8, "D5", 3.2, 0.56),
    (4, 0, "G4", 6.0, 0.54),
)

# Lonely solo reed / hollow woodwind lament phrases answering the music box
WOODWIND_LAMENT_ANSWERS: tuple[tuple[int, int, str, float, float, str | None], ...] = (
    (1, 0, "D4", 4.5, 0.78, "F4"),
    (1, 6, "Bb4", 5.5, 0.82, "A4"),
    (3, 0, "G4", 5.0, 0.80, "Bb4"),
    (3, 6, "Eb4", 6.2, 0.76, "G4"),
    (5, 0, "Ab4", 5.2, 0.88, "G4"),
    (5, 6, "G4", 5.6, 0.80, "Ab4"),
    (7, 0, "F4", 4.8, 0.76, "G4"),
    (7, 6, "D4", 6.8, 0.72, "Eb4"),
)

# Emotional Memory of Harvest climax lament soaring over strings (Bars 17-26)
WOODWIND_CLIMAX_LAMENT: tuple[tuple[int, int, str, float, float, str | None], ...] = (
    (1, 2, "Bb4", 6.0, 0.84, "A4"),
    (1, 8, "G4", 5.8, 0.78, "Bb4"),
    (3, 2, "G4", 5.6, 0.86, "Eb4"),
    (3, 8, "C5", 6.0, 0.84, "Bb4"),
    (5, 0, "Ab4", 6.8, 0.94, "G4"),
    (5, 8, "G4", 5.6, 0.86, "Ab4"),
    (7, 0, "D5", 6.0, 0.90, "C5"),
    (7, 8, "Bb4", 6.5, 0.82, "A4"),
    (8, 0, "Ab4", 7.8, 0.96, "G4"),
    (8, 8, "Eb5", 6.2, 0.90, "C5"),
    (9, 0, "D5", 8.0, 0.88, "Eb5"),
    (9, 8, "G4", 6.5, 0.74, "A4"),
)


def motif_negative_space_ratio() -> float:
    """Return the exact fraction of rest space across the 8-bar (128-step) minor motif."""
    active_steps = sum(dur for _, _, _, dur, _ in CORE_MOTIF_MINOR)
    return 1.0 - (active_steps / 128.0)


# ---------------------------------------------------------------------------
# Custom Haunting Act II Voices
# ---------------------------------------------------------------------------


def synth_music_box_note(
    freq: float,
    duration: float = 1.15,
    velocity: float = 0.85,
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    """Fragile music-box / celesta voice: synth_soft_bell_pluck + delicate tine harmonics."""
    base = synth_soft_bell_pluck(freq, duration=duration, sample_rate=sample_rate)
    n = base.shape[0]
    t = np.arange(n, dtype=np.float64) / float(sample_rate)

    # Delicate metal comb tine overtones (3.0x and 4.02x crystalline shimmer + tiny pluck pin)
    overtone3 = np.sin(2.0 * np.pi * (freq * 3.0) * t) * np.exp(-t / 0.14) * 0.16
    overtone4 = np.sin(2.0 * np.pi * (freq * 4.02) * t) * np.exp(-t / 0.065) * 0.09
    pin_click = (
        np.sin(2.0 * np.pi * min(7200.0, freq * 5.2) * t)
        * np.exp(-t / 0.0045)
        * np.minimum(1.0, t / 0.0006)
        * 0.11
    )
    combined = base + (overtone3 + overtone4 + pin_click).astype(np.float32) * np.float32(velocity)
    warm = lowpass_filter(combined, cutoff_hz=5200.0, order=2, sample_rate=sample_rate)
    return (warm * np.float32(0.86)).astype(np.float32)


def synth_mournful_reed(  # pylint: disable=too-many-locals
    freq: float,
    duration: float,
    slide_from_freq: float | None = None,
    seed: int = 3101,
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    """Lonely solo reed / hollow flute lament with odd harmonics, air & slow grieving vibrato."""
    n = max(1, int(round(duration * sample_rate)))
    t = np.arange(n, dtype=np.float64) / float(sample_rate)

    if slide_from_freq is not None and abs(slide_from_freq - freq) > 0.1:
        glide_s = min(0.14, duration * 0.25)
        prog = np.clip(t / max(0.015, glide_s), 0.0, 1.0)
        smooth_p = prog * prog * (3.0 - 2.0 * prog)
        base_f = slide_from_freq * ((freq / slide_from_freq) ** smooth_p)
    else:
        base_f = np.full(n, float(freq), dtype=np.float64)

    # Slow tragic vibrato + subtle dying pitch droop in the tail
    vib_onset = np.clip((t - 0.22) / 0.30, 0.0, 1.0)
    droop = 1.0 - 0.0035 * np.power(np.clip(t / max(0.1, duration), 0.0, 1.0), 2.5)
    f_inst = base_f * droop * (1.0 + 0.0052 * vib_onset * np.sin(2.0 * np.pi * 4.2 * t))

    phase = np.cumsum(f_inst) / float(sample_rate)
    # Hollow clarinet/bamboo odd-harmonic focus (1st, 3rd, 5th) + whisper of 2nd
    hollow = (
        0.64 * np.sin(2.0 * np.pi * phase)
        + 0.08 * np.sin(4.0 * np.pi * phase)
        + 0.22 * np.sin(6.0 * np.pi * phase)
        + 0.06 * np.sin(10.0 * np.pi * phase)
    ).astype(np.float32)

    rng = np.random.default_rng(int(seed) + int(round(freq * 10)))
    air = bandpass_filter(
        rng.standard_normal(n).astype(np.float32),
        max(600.0, freq * 1.2),
        min(4200.0, max(2200.0, freq * 4.5)),
        order=2,
        sample_rate=sample_rate,
    )
    air_env = (np.minimum(1.0, t / 0.04) * 0.055).astype(np.float32)

    raw = hollow + air * air_env
    mellow = lowpass_filter(
        raw, cutoff_hz=min(2400.0, max(1150.0, freq * 3.4)), order=3, sample_rate=sample_rate
    )
    env = adsr_envelope(
        n,
        attack_s=min(0.12, duration * 0.22),
        decay_s=min(0.28, duration * 0.22),
        sustain=0.74,
        release_s=min(0.32, duration * 0.30),
        sample_rate=sample_rate,
    )
    return (soft_clip(mellow * env, drive=1.10) * np.float32(0.72)).astype(np.float32)


def synth_muffled_timpani(  # pylint: disable=too-many-locals
    pitch_hz: float = 98.0,
    duration: float = 1.85,
    hollow_beam: bool = False,
    seed: int = 3501,
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    """Distant muffled orchestral timpani or hollow charred wood-beam thud."""
    n = max(1, int(round(duration * sample_rate)))
    t = np.arange(n, dtype=np.float64) / float(sample_rate)
    rng = np.random.default_rng(seed)

    if hollow_beam:
        # Hollow charred timber thud resonating in empty ruins
        f_env = pitch_hz * (1.0 + 0.16 * np.exp(-t / 0.035))
        phase = 2.0 * np.pi * np.cumsum(f_env) / float(sample_rate)
        body = (
            0.65 * np.sin(phase)
            + 0.28 * np.sin(2.38 * phase) * np.exp(-t / 0.18)
            + 0.14 * np.sin(3.91 * phase) * np.exp(-t / 0.09)
        )
        wood_thump = bandpass_filter(
            rng.standard_normal(n).astype(np.float32),
            140.0,
            580.0,
            order=2,
            sample_rate=sample_rate,
        )
        raw = (body * np.exp(-t / 0.42)).astype(np.float32) + wood_thump * (
            np.exp(-t / 0.07) * 0.26
        ).astype(np.float32)
    else:
        # Deep kettle timpani with slight upward pitch swell on felt-mallet strike
        f_env = pitch_hz * (1.0 - 0.06 * np.exp(-t / 0.045))
        phase = 2.0 * np.pi * np.cumsum(f_env) / float(sample_rate)
        kettle = (
            0.74 * np.sin(phase)
            + 0.22 * np.sin(1.50 * phase) * np.exp(-t / 0.48)
            + 0.10 * np.sin(1.98 * phase) * np.exp(-t / 0.24)
        )
        felt = lowpass_filter(
            rng.standard_normal(n).astype(np.float32),
            cutoff_hz=320.0,
            order=2,
            sample_rate=sample_rate,
        )
        raw = (kettle * np.exp(-t / 0.72)).astype(np.float32) + felt * (
            np.exp(-t / 0.04) * 0.24
        ).astype(np.float32)

    att = np.minimum(1.0, t / 0.018).astype(np.float32)
    fade = min(n, int(0.08 * sample_rate))
    if fade > 0:
        att[-fade:] *= np.linspace(1.0, 0.0, fade, dtype=np.float32)
    shaped = raw * att
    # Soften attack cleanly via transient_shaper so hits feel distant and mournful
    muffled = transient_shaper(
        shaped,
        attack_boost=-0.48,
        sustain_cut=-0.18,
        fast_ms=6.0,
        slow_ms=65.0,
        sample_rate=sample_rate,
    )
    warm = lowpass_filter(muffled, cutoff_hz=520.0, order=3, sample_rate=sample_rate)
    return (warm * np.float32(0.88)).astype(np.float32)


# ---------------------------------------------------------------------------
# 6 Haunting Act II Pattern Generators
# ---------------------------------------------------------------------------


def music_box_lead_loop(  # pylint: disable=too-many-locals
    bars: int = 8,
    mode: str = "solitary",
    start_bar_global: int = 1,
) -> np.ndarray:
    """Fragile music-box / celesta playing the G-minor/Phrygian Hearthvale theme."""
    total_n = bars * SAMPLES_PER_BAR
    buf = make_stereo_buffer(total_n)

    motif = OUTRO_MEMORY_FRAGMENT if mode == "outro" else CORE_MOTIF_MINOR
    cycle_len = 5 if mode == "outro" else 8

    for rep_bar in range(0, bars, cycle_len):
        for b_off, step, note_name, dur_steps, vel in motif:
            bar_idx = rep_bar + b_off
            if bar_idx >= bars:
                continue
            g_bar = start_bar_global + bar_idx
            snapped = HARMONY_TRACK.snap_to_harmony(
                note_to_midi(note_name), bar=g_bar, mode="chord_or_scale"
            )
            dur_s = max(0.75, step_duration_s(dur_steps + 1.4))
            note = synth_music_box_note(midi_to_freq(snapped), duration=dur_s, velocity=vel)
            pos = bar_idx * SAMPLES_PER_BAR + step_to_sample(step)
            pan = -0.10 + 0.20 * float(np.sin(bar_idx * 0.9 + step * 0.2))
            mix_into(buf, note, pos, gain=vel * 0.86, pan=pan)

    # Subtle vintage pitch instability (effect_tape_wobble) + cavernous ruin echo
    wobbled = effect_tape_wobble(
        buf,
        wow_rate=0.38,
        wow_depth=0.0024,
        flutter_rate=4.8,
        flutter_depth=0.00055,
        sample_rate=SAMPLE_RATE,
    )
    return stereo_reverb_swell(wobbled, wet_curve=0.38, feedback=0.82, damp=0.46)


def render_call_response_lament(  # pylint: disable=too-many-locals
    bars: int = 8,
    start_bar_global: int = 9,
    seed: int = 3201,
) -> tuple[np.ndarray, np.ndarray]:
    """CallResponseSequencer alternating fragile music_box calls & mournful_woodwind answers."""
    total_n = bars * SAMPLES_PER_BAR
    raw_box = make_stereo_buffer(total_n)
    raw_wind = make_stereo_buffer(total_n)

    # Voice A (Call): Music box plays odd-indexed call bars (Bars 1, 3, 5, 7 of the 8-bar motif)
    for rep_bar in range(0, bars, 8):
        for b_off, step, note_name, dur_steps, vel in CORE_MOTIF_MINOR:
            bar_idx = rep_bar + b_off
            if bar_idx >= bars:
                continue
            g_bar = start_bar_global + bar_idx
            snapped = HARMONY_TRACK.snap_to_harmony(
                note_to_midi(note_name), bar=g_bar, mode="chord_or_scale"
            )
            dur_s = max(0.70, step_duration_s(dur_steps + 1.0))
            note = synth_music_box_note(midi_to_freq(snapped), duration=dur_s, velocity=vel)
            pos = bar_idx * SAMPLES_PER_BAR + step_to_sample(step)
            mix_into(raw_box, note, pos, gain=vel * 0.86, pan=-0.14)

    # Voice B (Response): Lonely solo reed answers in the even-bar response slots
    for rep_bar in range(0, bars, 8):
        for b_off, step, note_name, dur_steps, vel, slide_from in WOODWIND_LAMENT_ANSWERS:
            bar_idx = rep_bar + b_off
            if bar_idx >= bars:
                continue
            g_bar = start_bar_global + bar_idx
            snapped = HARMONY_TRACK.snap_to_harmony(
                note_to_midi(note_name), bar=g_bar, mode="chord_or_scale"
            )
            f_slide = freq_of(slide_from) if slide_from is not None else None
            reed = synth_mournful_reed(
                midi_to_freq(snapped),
                duration=step_duration_s(dur_steps),
                slide_from_freq=f_slide,
                seed=seed + bar_idx * 19 + step,
            )
            pos = bar_idx * SAMPLES_PER_BAR + step_to_sample(step)
            mix_into(raw_wind, reed, pos, gain=vel * 0.88, pan=0.18)

    # Enforce strict non-overlapping call -> breath -> response -> breath alternation
    seq = CallResponseSequencer(
        SAMPLES_PER_BAR,
        call_beats=3.5,
        rest_after_call_beats=0.5,
        response_beats=3.5,
        rest_after_response_beats=0.5,
        crossfade_ms=14.0,
        sample_rate=SAMPLE_RATE,
    )
    box_dry, wind_dry, _ = seq.render_alternation(raw_box, raw_wind, bars=bars)

    box_wobbled = effect_tape_wobble(
        box_dry, wow_rate=0.38, wow_depth=0.0024, flutter_rate=4.8, flutter_depth=0.00055
    )
    box_wet = stereo_reverb_swell(box_wobbled, wet_curve=0.40, feedback=0.82, damp=0.46)
    wind_wet = stereo_reverb_swell(wind_dry, wet_curve=0.50, feedback=0.85, damp=0.44)
    return box_wet, wind_wet


def mournful_woodwind_climax_10bars(start_bar_global: int = 17, seed: int = 3301) -> np.ndarray:
    """Soaring lonely woodwind lament for Memory of Harvest (10-bar emotional climax)."""
    total_n = 10 * SAMPLES_PER_BAR
    buf = make_stereo_buffer(total_n)

    for b_off, step, note_name, dur_steps, vel, slide_from in WOODWIND_CLIMAX_LAMENT:
        g_bar = start_bar_global + b_off
        snapped = HARMONY_TRACK.snap_to_harmony(
            note_to_midi(note_name), bar=g_bar, mode="chord_or_scale"
        )
        f_slide = freq_of(slide_from) if slide_from is not None else None
        reed = synth_mournful_reed(
            midi_to_freq(snapped),
            duration=step_duration_s(dur_steps),
            slide_from_freq=f_slide,
            seed=seed + b_off * 23 + step,
        )
        pos = b_off * SAMPLES_PER_BAR + step_to_sample(step)
        mix_into(buf, reed, pos, gain=vel * 0.88, pan=0.14)

    return stereo_reverb_swell(buf, wet_curve=0.52, feedback=0.86, damp=0.42)


def ash_strings_loop(
    bars: int = 8,
    intensity: str = "grieving",
    start_bar_global: int = 1,
) -> np.ndarray:
    """Cold grieving slow string ensemble (synth_analog_strings + synth_warm_minor_pad)."""
    total_n = bars * SAMPLES_PER_BAR
    buf = make_stereo_buffer(total_n)

    for b_idx in range(bars):
        g_bar = start_bar_global + b_idx
        _, chord_notes = CHORD_VOICINGS[(g_bar - 1) % len(CHORD_VOICINGS)]
        low_freqs = [freq_of(n) for n in chord_notes[:4]]
        high_freqs = [midi_to_freq(note_to_midi(n) + 12) for n in chord_notes[:4]]
        dur_s = step_duration_s(17.2)

        pad = synth_warm_minor_pad(
            low_freqs,
            duration=dur_s,
            start_cutoff_hz=420.0 if intensity != "climax" else 580.0,
            end_cutoff_hz=1050.0 if intensity != "climax" else 1680.0,
        )
        strings = synth_analog_strings(
            high_freqs,
            duration=dur_s,
            cutoff_hz=1380.0 if intensity != "climax" else 2050.0,
        )
        layer = (
            pad * np.float32(0.56)
            + strings * np.float32(0.68 if intensity == "climax" else 0.42)
        )
        layer = highpass_filter(layer, cutoff_hz=155.0, order=2)
        mix_into(
            buf,
            layer,
            b_idx * SAMPLES_PER_BAR,
            gain=0.86 if intensity == "climax" else 0.66,
            pan=0.0,
        )

    return stereo_reverb_swell(buf, wet_curve=0.44, feedback=0.84, damp=0.48)


def ember_bass_loop(  # pylint: disable=too-many-locals
    bars: int = 8,
    intensity: str = "pedal",
    start_bar_global: int = 1,
) -> np.ndarray:
    """Deep, somber low cello / sub pedal tones anchoring grief without rhythmic bounce."""
    total_n = bars * SAMPLES_PER_BAR
    buf = make_stereo_buffer(total_n)

    for b_idx in range(bars):
        g_bar = start_bar_global + b_idx
        root_note = BASS_ROOTS[(g_bar - 1) % len(BASS_ROOTS)]
        f_root = freq_of(root_note)
        dur_s = step_duration_s(16.6)

        sub = synth_sub_bass(f_root, duration=dur_s, attack_s=0.14)
        # Dark bowed low-cello body (octave above sub, heavily low-passed, slow bow swell)
        n_s = sub.shape[0]
        t_c = np.arange(n_s, dtype=np.float64) / float(SAMPLE_RATE)
        f_cello = f_root * 2.0
        frac = (f_cello * t_c) % 1.0
        saw = (2.0 * frac - 1.0).astype(np.float32)
        cello_body = lowpass_filter(
            saw, cutoff_hz=340.0 if intensity == "climax" else 260.0, order=3
        )
        bow_env = adsr_envelope(
            n_s,
            attack_s=min(0.45, dur_s * 0.22),
            decay_s=min(0.40, dur_s * 0.20),
            sustain=0.76,
            release_s=min(0.48, dur_s * 0.24),
        )
        cello = cello_body * bow_env * np.float32(0.32 if intensity == "climax" else 0.22)
        combined = sub * np.float32(0.86) + cello
        mix_into(
            buf,
            combined,
            b_idx * SAMPLES_PER_BAR,
            gain=0.92 if intensity == "climax" else 0.78,
            pan=0.0,
        )

    return stereo_width_sculpt(
        buf, sub_mono_hz=125.0, mid_width=0.35, high_width=0.20, high_hz=900.0
    )


def ruin_timpani_loop(
    bars: int = 8,
    mode: str = "sparse",
    start_bar_global: int = 1,
    seed: int = 3501,
) -> np.ndarray:
    """Sparse distant muffled timpani & hollow wood-beam thuds on major emotional downbeats."""
    total_n = bars * SAMPLES_PER_BAR
    buf = make_stereo_buffer(total_n)

    # Strictly downbeat emotional punctuation — ZERO upbeat percussion
    if mode == "climax":
        hit_bars = (0, 2, 4, 5, 6, 8)
    elif mode == "ruins":
        hit_bars = (0, 4)
    else:
        hit_bars = (0, 4, 6)

    for b_idx in range(bars):
        if (b_idx % 10 if mode == "climax" else b_idx % 8) not in hit_bars:
            continue
        g_bar = start_bar_global + b_idx
        root_midi = note_to_midi(BASS_ROOTS[(g_bar - 1) % len(BASS_ROOTS)])
        # Place timpani in rich orchestral 60-115 Hz kettle register
        timp_hz = midi_to_freq(root_midi + (12 if root_midi < 36 else 0))
        is_beam = (mode == "ruins") and (b_idx % 8 == 4)
        hit = synth_muffled_timpani(
            pitch_hz=timp_hz,
            duration=2.1,
            hollow_beam=is_beam,
            seed=seed + b_idx * 13,
        )
        vel = 0.88 if mode == "climax" else 0.68
        pan = -0.18 if (b_idx % 2 == 0) else 0.18
        mix_into(buf, hit, b_idx * SAMPLES_PER_BAR, gain=vel, pan=pan)

    return stereo_reverb_swell(buf, wet_curve=0.54, feedback=0.85, damp=0.52)


def wind_embers_loop(  # pylint: disable=too-many-locals
    bars: int = 8,
    start_bar_global: int = 1,
    seed: int = 3601,
) -> np.ndarray:
    """Desolate filtered wind (effect_speaker_flavor + bandpass air) & sparse harp harmonics."""
    total_n = bars * SAMPLES_PER_BAR
    rng = np.random.default_rng(seed)
    t = np.arange(total_n, dtype=np.float64) / float(SAMPLE_RATE)

    # 1) Cold drifting ash wind across burned fields
    raw_l = rng.standard_normal(total_n).astype(np.float32)
    raw_r = rng.standard_normal(total_n).astype(np.float32)
    wind_l = bandpass_filter(raw_l, 240.0, 1450.0, order=2, sample_rate=SAMPLE_RATE)
    wind_r = bandpass_filter(raw_r, 280.0, 1620.0, order=2, sample_rate=SAMPLE_RATE)
    gust_l = (0.45 + 0.55 * (0.5 + 0.5 * np.sin(2.0 * np.pi * 0.085 * t + 0.3))).astype(np.float32)
    gust_r = (0.45 + 0.55 * (0.5 + 0.5 * np.sin(2.0 * np.pi * 0.072 * t + 1.9))).astype(np.float32)

    wind_bed = np.column_stack((wind_l * gust_l, wind_r * gust_r)).astype(np.float32)
    wind_colored = effect_speaker_flavor(wind_bed, mode="cassette", sample_rate=SAMPLE_RATE)
    wind_soft = lowpass_filter(wind_colored, cutoff_hz=1850.0, order=2) * np.float32(0.11)

    # 2) Isolated single-note ghostly harp harmonic echoes drifting in the distance
    harp_buf = make_stereo_buffer(total_n)
    harp_events = (
        (0, 12, "D5", 0.52, -0.58),
        (2, 10, "G5", 0.56, 0.54),
        (4, 8, "Eb5", 0.58, -0.46),
        (5, 12, "Ab5", 0.54, 0.62),
        (7, 6, "G5", 0.50, -0.34),
    )
    for rep_bar in range(0, bars, 8):
        for b_off, st, note_name, vel, pan in harp_events:
            bar_idx = rep_bar + b_off
            if bar_idx >= bars:
                continue
            g_bar = start_bar_global + bar_idx
            snapped = HARMONY_TRACK.snap_to_harmony(
                note_to_midi(note_name), bar=g_bar, mode="chord_or_scale"
            )
            f_hz = midi_to_freq(snapped)
            harm = synth_soft_bell_pluck(f_hz, duration=1.35)
            pos = bar_idx * SAMPLES_PER_BAR + step_to_sample(st)
            mix_into(harp_buf, harm, pos, gain=vel * 0.52, pan=pan)

    harp_echo = effect_dotted_delay(harp_buf, bpm=BPM, mix=0.40, feedback=0.44, cutoff_hz=2100.0)
    combined = (wind_soft + harp_echo).astype(np.float32)
    return stereo_reverb_swell(combined, wet_curve=0.46, feedback=0.84, damp=0.50)
