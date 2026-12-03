# SPDX-License-Identifier: CC-BY-SA-4.0
# Copyright 2026 Dustin Massop
"""Hearthvale Village (Act I) voices and 8-bar RPG town pattern generators."""

from __future__ import annotations

import numpy as np

from groovebox import VelocityRoundRobinVoice, euclidean_pattern, humanize_grid
from synth import (
    adsr_envelope,
    bandpass_filter,
    effect_dotted_delay,
    effect_stereo_chorus,
    highpass_filter,
    lowpass_filter,
    make_stereo_buffer,
    mix_into,
    multiband_split,
    soft_clip,
    stereo_reverb_swell,
    stereo_width_sculpt,
    synth_80s_polysynth,
    synth_analog_strings,
    synth_marimba_xylophone,
    synth_pluck_counter,
    synth_shaker,
    synth_soft_bell_pluck,
    synth_sub_bass,
)
from tracks.hearthvale_village.config import (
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
# Shared Core 8-Bar Hearthvale Town Melody Motif (Act I: G Major / Mixolydian)
# Tuple format: (bar_0idx, step_0_15, note_name, dur_steps, velocity, slide_from_or_None)
# ---------------------------------------------------------------------------

CORE_MOTIF_MAJOR: tuple[tuple[int, int, str, float, float, str | None], ...] = (
    # Bar 1 (G): Iconic rising Hearthvale village call (D5 -> G5 -> A5 -> B5)
    (0, 0, "D5", 4.0, 0.86, None),
    (0, 4, "G5", 5.8, 0.96, "D5"),
    (0, 10, "A5", 2.0, 0.90, None),
    (0, 12, "B5", 3.8, 1.00, "A5"),
    # Bar 2 (D/F#): Warm descending pastoral turn (A5 -> G5 -> F#5 -> D5)
    (1, 0, "A5", 5.6, 0.94, "B5"),
    (1, 6, "G5", 2.0, 0.86, None),
    (1, 8, "F#5", 5.4, 0.90, "G5"),
    (1, 14, "D5", 2.0, 0.80, None),
    # Bar 3 (Em7): Singing nostalgic climb (E5 -> G5 -> B5 -> A5)
    (2, 0, "E5", 4.0, 0.88, "D5"),
    (2, 4, "G5", 4.0, 0.92, None),
    (2, 8, "B5", 4.0, 0.98, "G5"),
    (2, 12, "A5", 3.8, 0.90, None),
    # Bar 4 (Cmaj7): Radiant sunlit breath (G5 -> E5, open rest for chimes)
    (3, 0, "G5", 7.6, 0.94, "A5"),
    (3, 8, "E5", 4.2, 0.84, "G5"),
    # Bar 5 (Am7): Warm answering phrase (C5 -> E5 -> G5 -> A5)
    (4, 0, "C5", 3.8, 0.84, None),
    (4, 4, "E5", 5.8, 0.92, "C5"),
    (4, 10, "G5", 2.0, 0.88, None),
    (4, 12, "A5", 3.8, 0.96, "G5"),
    # Bar 6 (Dsus4): Hopeful suspension resolving downward (G5 -> F#5 -> E5 -> D5)
    (5, 0, "G5", 5.6, 0.95, "A5"),
    (5, 6, "F#5", 2.0, 0.88, None),
    (5, 8, "E5", 3.8, 0.86, "F#5"),
    (5, 12, "D5", 3.8, 0.88, None),
    # Bar 7 (G): Heartwarming home resolution (B4 -> D5 -> G5)
    (6, 0, "B4", 3.8, 0.84, "D5"),
    (6, 4, "D5", 3.8, 0.90, None),
    (6, 8, "G5", 8.2, 0.98, "D5"),
    # Bar 8 (G): Gentle Mixolydian sunset pickup back into the village loop
    (7, 10, "F5", 2.0, 0.78, None),
    (7, 12, "E5", 3.5, 0.80, "F5"),
)

# Joyful Market Stroll variation (grace ornaments & playful skips keeping core contour)
MARKET_MOTIF_MAJOR: tuple[tuple[int, int, str, float, float, str | None], ...] = (
    (0, 0, "D5", 3.8, 0.88, None),
    (0, 4, "G5", 4.0, 0.96, "D5"),
    (0, 8, "B5", 2.0, 0.92, None),
    (0, 10, "A5", 2.0, 0.90, None),
    (0, 12, "B5", 3.8, 1.00, "A5"),
    (1, 0, "D6", 2.0, 0.94, "B5"),
    (1, 2, "A5", 4.0, 0.92, None),
    (1, 6, "G5", 2.0, 0.86, None),
    (1, 8, "F#5", 5.2, 0.92, "G5"),
    (1, 14, "D5", 2.0, 0.82, None),
    (2, 0, "E5", 3.8, 0.88, "D5"),
    (2, 4, "G5", 3.8, 0.94, None),
    (2, 8, "B5", 3.8, 1.00, "G5"),
    (2, 12, "C6", 2.0, 0.94, None),
    (2, 14, "A5", 2.0, 0.88, None),
    (3, 0, "G5", 7.4, 0.96, "A5"),
    (3, 8, "E5", 3.8, 0.86, "G5"),
    (3, 12, "D5", 2.8, 0.78, None),
    (4, 0, "C5", 3.8, 0.86, None),
    (4, 4, "E5", 5.4, 0.94, "C5"),
    (4, 10, "G5", 2.0, 0.90, None),
    (4, 12, "A5", 3.8, 0.98, "G5"),
    (5, 0, "B5", 2.0, 0.94, "A5"),
    (5, 2, "G5", 4.0, 0.92, None),
    (5, 6, "F#5", 2.0, 0.88, None),
    (5, 8, "E5", 3.8, 0.86, "F#5"),
    (5, 12, "D5", 3.8, 0.88, None),
    (6, 0, "B4", 3.8, 0.86, "D5"),
    (6, 4, "D5", 3.8, 0.92, None),
    (6, 8, "G5", 7.8, 1.00, "D5"),
    (7, 8, "A5", 2.0, 0.84, "G5"),
    (7, 10, "G5", 2.0, 0.82, None),
    (7, 12, "F5", 2.0, 0.80, None),
    (7, 14, "D5", 2.0, 0.82, None),
)

# B-Section Festival Square chorus melody (soaring town-square joy with Mixolydian sparkle)
FESTIVAL_MOTIF_MAJOR: tuple[tuple[int, int, str, float, float, str | None], ...] = (
    (0, 0, "G5", 4.0, 0.96, None),
    (0, 4, "B5", 5.6, 1.02, "G5"),
    (0, 10, "C6", 2.0, 0.96, None),
    (0, 12, "D6", 4.0, 1.04, "C6"),
    (1, 0, "C6", 2.0, 0.96, "D6"),
    (1, 2, "A5", 5.6, 0.94, None),
    (1, 8, "F#5", 4.0, 0.90, "A5"),
    (1, 12, "A5", 3.8, 0.92, None),
    (2, 0, "B5", 5.6, 1.00, "A5"),
    (2, 6, "A5", 2.0, 0.92, None),
    (2, 8, "G5", 4.0, 0.94, "A5"),
    (2, 12, "E5", 3.8, 0.88, None),
    (3, 0, "G5", 6.0, 0.96, "E5"),
    (3, 6, "B5", 2.0, 0.92, None),
    (3, 8, "A5", 4.6, 0.90, "B5"),
    (4, 0, "E5", 4.0, 0.90, None),
    (4, 4, "G5", 4.0, 0.95, "E5"),
    (4, 8, "C6", 5.6, 1.02, "G5"),
    (4, 14, "B5", 2.0, 0.94, None),
    (5, 0, "A5", 5.6, 0.98, "B5"),
    (5, 6, "G5", 2.0, 0.90, None),
    (5, 8, "F#5", 4.0, 0.92, "G5"),
    (5, 12, "D5", 3.8, 0.90, None),
    (6, 0, "G5", 4.0, 0.96, "D5"),
    (6, 4, "B5", 4.0, 1.00, None),
    (6, 8, "D6", 6.0, 1.04, "B5"),
    (6, 14, "B5", 2.0, 0.94, None),
    (7, 0, "G5", 8.0, 0.96, "B5"),
    (7, 10, "F5", 2.0, 0.84, None),
    (7, 12, "E5", 3.5, 0.84, "F5"),
)

# Warm French horn counter-melody answering the flute during Festival Square & Riverbank
HORN_COUNTER_EVENTS: tuple[tuple[int, int, str, float, float], ...] = (
    (0, 8, "B3", 7.2, 0.72),
    (1, 4, "A3", 6.0, 0.76),
    (1, 10, "D4", 5.2, 0.78),
    (2, 4, "E4", 6.0, 0.80),
    (2, 10, "D4", 5.5, 0.76),
    (3, 0, "C4", 7.0, 0.78),
    (3, 8, "B3", 7.0, 0.72),
    (4, 0, "A3", 7.2, 0.74),
    (4, 8, "C4", 7.0, 0.80),
    (5, 0, "D4", 7.4, 0.82),
    (5, 8, "A3", 7.0, 0.76),
    (6, 0, "G3", 7.4, 0.78),
    (6, 8, "B3", 7.4, 0.82),
    (7, 0, "D4", 9.0, 0.76),
)


# ---------------------------------------------------------------------------
# Custom Classic RPG Acoustic Voices
# ---------------------------------------------------------------------------


def synth_wooden_flute(  # pylint: disable=too-many-arguments,too-many-positional-arguments,too-many-locals
    freq: float,
    duration: float,
    slide_from_freq: float | None = None,
    vibrato_hz: float = 5.2,
    vibrato_depth: float = 0.0062,
    seed: int = 1998,
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    """Expressive wooden flute / ocarina lead: breathy sine+triangle, 5.2 Hz delayed vibrato."""
    n = max(1, int(round(duration * sample_rate)))
    t = np.arange(n, dtype=np.float64) / float(sample_rate)

    if slide_from_freq is not None and abs(slide_from_freq - freq) > 0.1:
        glide_s = min(0.068, duration * 0.24)
        prog = np.clip(t / max(0.010, glide_s), 0.0, 1.0)
        smooth_p = prog * prog * (3.0 - 2.0 * prog)
        base_f = slide_from_freq * ((freq / slide_from_freq) ** smooth_p)
    else:
        base_f = np.full(n, float(freq), dtype=np.float64)

    # Natural woodwind delayed vibrato (blooms gently after 110 ms)
    vib_onset = np.clip((t - 0.105) / 0.18, 0.0, 1.0)
    vib = 1.0 + vibrato_depth * vib_onset * np.sin(2.0 * np.pi * vibrato_hz * t)
    f_inst = base_f * vib

    phase = np.cumsum(f_inst) / float(sample_rate)
    sine = np.sin(2.0 * np.pi * phase)
    tri = 4.0 * np.abs((phase % 1.0) - 0.5) - 1.0
    harm2 = np.sin(4.0 * np.pi * phase) * (0.14 + 0.04 * vib_onset)
    harm3 = np.sin(6.0 * np.pi * phase) * 0.045

    # Soft breathy chiff on onset + airy flute halo
    rng = np.random.default_rng(int(seed) + int(round(freq * 10)))
    breath_raw = rng.standard_normal(n).astype(np.float32)
    chiff = bandpass_filter(
        breath_raw,
        max(1100.0, freq * 1.4),
        min(6200.0, max(2800.0, freq * 4.8)),
        order=2,
        sample_rate=sample_rate,
    )
    chiff_env = (np.minimum(1.0, t / 0.008) * np.exp(-t / 0.032) * 0.20 + 0.035).astype(np.float32)

    body = (0.60 * sine + 0.28 * tri + harm2 + harm3).astype(np.float32)
    combined = body + chiff * chiff_env

    # Warm wooden bore lowpass & gentle breathy ADSR
    warm = lowpass_filter(
        combined,
        cutoff_hz=min(4200.0, max(1900.0, freq * 4.2)),
        order=2,
        sample_rate=sample_rate,
    )
    env = adsr_envelope(
        n,
        attack_s=min(0.036, duration * 0.16),
        decay_s=min(0.14, duration * 0.24),
        sustain=0.78,
        release_s=min(0.11, duration * 0.24),
        sample_rate=sample_rate,
    )
    # Subtle natural breath swell over longer notes
    swell = (0.92 + 0.08 * np.sin(np.pi * np.linspace(0.0, 1.0, n))).astype(np.float32)
    return (soft_clip(warm * env * swell, drive=1.12) * np.float32(0.76)).astype(np.float32)


def synth_lute_harp_note(
    freq: float,
    duration: float = 0.42,
    velocity: float = 0.85,
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    """Blended plucked lute/harp voice combining synth_pluck_counter + synth_marimba_xylophone."""
    pluck = synth_pluck_counter(
        freq,
        duration=duration,
        fm_ratio=2.0,
        fm_index=1.8 + 0.9 * velocity,
        sample_rate=sample_rate,
    )
    wood = synth_marimba_xylophone(
        freq,
        duration=duration,
        brightness=0.18 + 0.14 * velocity,
        sample_rate=sample_rate,
    )
    n = min(pluck.shape[0], wood.shape[0])
    blended = pluck[:n] * np.float32(0.54) + wood[:n] * np.float32(0.46)
    warm = lowpass_filter(
        blended,
        cutoff_hz=min(4200.0, max(1450.0, freq * 5.2)),
        order=2,
        sample_rate=sample_rate,
    )
    return (warm * np.float32(0.84)).astype(np.float32)


def synth_frame_drum(  # pylint: disable=too-many-locals
    pitch_hz: float = 112.0,
    duration: float = 0.22,
    muted: bool = False,
    seed: int = 1995,
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    """Soft acoustic hand frame-drum / bodhran pulse (never heavy electronic kick/snare)."""
    n = max(1, int(round(duration * sample_rate)))
    t = np.arange(n, dtype=np.float64) / float(sample_rate)
    rng = np.random.default_rng(seed)

    # Gentle warm skin pitch drop (1.28x -> 1.0x over 24 ms)
    f_env = pitch_hz * (1.0 + 0.28 * np.exp(-t / 0.022))
    phase = 2.0 * np.pi * np.cumsum(f_env) / float(sample_rate)
    skin = np.sin(phase) + 0.24 * np.sin(2.0 * phase) + 0.08 * np.sin(3.0 * phase)

    # Soft palm brush transient
    palm_noise = bandpass_filter(
        rng.standard_normal(n).astype(np.float32),
        320.0,
        2200.0,
        order=2,
        sample_rate=sample_rate,
    )
    palm_env = (np.minimum(1.0, t / 0.004) * np.exp(-t / 0.018)).astype(np.float32)

    tau = 0.048 if muted else 0.095
    env = (np.minimum(1.0, t / 0.0045) * np.exp(-t / tau)).astype(np.float32)
    fade = min(n, int(0.015 * sample_rate))
    if fade > 0:
        env[-fade:] *= np.linspace(1.0, 0.0, fade, dtype=np.float32)

    raw = (
        skin.astype(np.float32) * env * np.float32(0.84)
        + palm_noise * palm_env * np.float32(0.18)
    )
    warm = lowpass_filter(
        raw, cutoff_hz=1250.0 if muted else 920.0, order=2, sample_rate=sample_rate
    )
    return (soft_clip(warm, drive=1.18) * np.float32(0.82)).astype(np.float32)


def synth_tambourine_jingle(
    duration: float = 0.085,
    velocity: float = 0.8,
    seed: int = 1996,
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    """Light sunlit tambourine / shaker tap combining synth_shaker + delicate jingle shimmer."""
    shaker = synth_shaker(duration=duration, velocity=velocity, seed=seed, sample_rate=sample_rate)
    n = shaker.shape[0]
    t = np.arange(n, dtype=np.float64) / float(sample_rate)
    jingle = (
        0.45 * np.sin(2.0 * np.pi * 6420.0 * t)
        + 0.35 * np.sin(2.0 * np.pi * 8740.0 * t)
        + 0.20 * np.sin(2.0 * np.pi * 10920.0 * t)
    ) * np.exp(-t / max(0.018, duration * 0.36)) * np.minimum(1.0, t / 0.003)
    out = shaker * np.float32(0.82) + jingle.astype(np.float32) * np.float32(0.10 * velocity)
    return lowpass_filter(out, cutoff_hz=12500.0, order=2, sample_rate=sample_rate)


def synth_french_horn_note(
    freq: float,
    duration: float,
    velocity: float = 0.78,
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    """Warm RPG ensemble French horn built from low-cutoff softened synth_80s_polysynth."""
    raw = synth_80s_polysynth(
        [freq, freq * 1.002],
        duration=duration,
        velocity=velocity * 0.72,
        sample_rate=sample_rate,
    )
    mellow = lowpass_filter(raw, cutoff_hz=1080.0, order=3, sample_rate=sample_rate)
    n = mellow.shape[0]
    env = adsr_envelope(
        n,
        attack_s=min(0.11, duration * 0.22),
        decay_s=min(0.20, duration * 0.22),
        sustain=0.80,
        release_s=min(0.20, duration * 0.25),
        sample_rate=sample_rate,
    )
    return (mellow * env[:, np.newaxis] * np.float32(0.72)).astype(np.float32)


# ---------------------------------------------------------------------------
# 6 Reusable RPG Town Pattern Generators
# ---------------------------------------------------------------------------


def flute_lead_loop(  # pylint: disable=too-many-locals
    bars: int = 8,
    mode: str = "core",
    start_bar_global: int = 1,
    seed: int = 2101,
) -> np.ndarray:
    """Render expressive wooden flute / ocarina melody locked to HARMONY_TRACK."""
    total_n = bars * SAMPLES_PER_BAR
    buf = make_stereo_buffer(total_n)

    if mode == "market":
        motif = MARKET_MOTIF_MAJOR
    elif mode == "festival":
        motif = FESTIVAL_MOTIF_MAJOR
    elif mode == "gentle":
        motif = tuple(ev for ev in CORE_MOTIF_MAJOR if ev[0] < 7)
    else:
        motif = CORE_MOTIF_MAJOR

    for rep_bar in range(0, bars, 8):
        for b_off, step, note_name, dur_steps, vel, slide_from in motif:
            bar_idx = rep_bar + b_off
            if bar_idx >= bars:
                continue
            g_bar = start_bar_global + bar_idx
            snapped_midi = HARMONY_TRACK.snap_to_harmony(
                note_to_midi(note_name), bar=g_bar, mode="chord_or_scale"
            )
            f_note = midi_to_freq(snapped_midi)
            f_slide = freq_of(slide_from) if slide_from is not None else None
            dur_s = step_duration_s(dur_steps + 0.35)
            pos = bar_idx * SAMPLES_PER_BAR + step_to_sample(step)
            tone = synth_wooden_flute(
                f_note,
                duration=dur_s,
                slide_from_freq=f_slide,
                vibrato_hz=5.2,
                vibrato_depth=0.0064 if mode == "festival" else 0.0056,
                seed=seed + bar_idx * 17 + step,
            )
            # Subtle breeze pan drift around center
            pan = 0.06 * float(np.sin(bar_idx * 0.7 + step * 0.15))
            mix_into(buf, tone, pos, gain=vel * (0.98 if mode == "festival" else 0.90), pan=pan)

    reverb_wet = 0.24 if mode in ("gentle", "festival") else 0.19
    return stereo_reverb_swell(buf, wet_curve=reverb_wet, feedback=0.72, damp=0.46)


def lute_harp_loop(  # pylint: disable=too-many-locals
    bars: int = 8,
    style: str = "rolling",
    start_bar_global: int = 1,
    seed: int = 2201,
) -> np.ndarray:
    """Rolling acoustic lute/harp arpeggios via VelocityRoundRobinVoice + humanize_grid."""
    total_n = bars * SAMPLES_PER_BAR
    buf = make_stereo_buffer(total_n)

    # Distinct arpeggio step patterns (16th grid)
    if style == "morning":
        arp_steps = (0, 2, 4, 6, 8, 10, 12, 14)
        idx_order = (0, 2, 3, 4, 2, 3, 4, 3)
    elif style == "festival":
        arp_steps = (0, 2, 3, 4, 6, 8, 10, 11, 12, 14)
        idx_order = (0, 1, 2, 3, 4, 2, 3, 4, 3, 2)
    else:
        arp_steps = (0, 2, 4, 6, 8, 10, 12, 14)
        idx_order = (0, 1, 2, 4, 3, 2, 4, 3)

    # Build round-robin caches per MIDI note so repeated arpeggio plucks never sound robotic
    rr_voices: dict[int, VelocityRoundRobinVoice] = {}

    def _get_rr(midi_val: int) -> VelocityRoundRobinVoice:
        if midi_val not in rr_voices:
            f_hz = midi_to_freq(midi_val)
            base_note = synth_lute_harp_note(f_hz, duration=0.46, velocity=0.88)
            rr_voices[midi_val] = VelocityRoundRobinVoice(
                base_note,
                layers=4,
                pitch_cents=7.5,
                lpf_min_hz=1850.0,
                lpf_max_hz=5600.0,
                transient_snap=0.18,
                scale_amplitude=False,
                seed=seed + midi_val * 13,
            )
        return rr_voices[midi_val]

    all_steps: list[int] = []
    meta: list[tuple[int, int, int]] = []
    for b_idx in range(bars):
        for pat_i, st in enumerate(arp_steps):
            all_steps.append(b_idx * 16 + st)
            meta.append((b_idx, pat_i, st))

    humanized = humanize_grid(
        all_steps,
        samples_per_bar=SAMPLES_PER_BAR,
        steps_per_bar=16,
        swing=0.54,
        jitter_ms=2.8,
        seed=seed + 53,
    )

    for (pos, vel_mult), (b_idx, pat_i, st) in zip(humanized, meta):
        g_bar = start_bar_global + b_idx
        _, chord_notes = CHORD_VOICINGS[(g_bar - 1) % len(CHORD_VOICINGS)]
        note_str = chord_notes[idx_order[pat_i % len(idx_order)] % len(chord_notes)]
        midi_val = note_to_midi(note_str) + 12  # Lift into clear warm lute/harp middle octave
        snapped = HARMONY_TRACK.snap_to_harmony(midi_val, bar=g_bar, mode="chord")
        vel = (0.86 if st in (0, 8) else 0.72) * vel_mult
        if style == "morning":
            vel *= 0.84
        hit = _get_rr(snapped).hit(velocity=vel)
        pan = -0.34 + 0.68 * ((pat_i % 4) / 3.0)
        mix_into(buf, hit, pos, gain=vel * 0.56, pan=pan)

    chorused = effect_stereo_chorus(buf, rate=0.42, depth_ms=2.2, mix=0.22)
    return stereo_reverb_swell(chorused, wet_curve=0.18, feedback=0.68, damp=0.48)


def village_bass_loop(  # pylint: disable=too-many-locals
    bars: int = 8,
    style: str = "walk",
    start_bar_global: int = 1,
) -> np.ndarray:
    """Warm fretless/acoustic bass shaped via multiband_split + stereo_width_sculpt."""
    total_n = bars * SAMPLES_PER_BAR
    buf = make_stereo_buffer(total_n)

    for b_idx in range(bars):
        g_bar = start_bar_global + b_idx
        c_idx = (g_bar - 1) % len(BASS_ROOTS)
        next_idx = g_bar % len(BASS_ROOTS)
        root_midi = note_to_midi(BASS_ROOTS[c_idx])
        next_midi = note_to_midi(BASS_ROOTS[next_idx])
        fifth_midi = HARMONY_TRACK.harmonize_interval(
            root_midi, bar=g_bar, semitones=7, mode="chord"
        )

        if style == "gentle":
            notes = ((0, root_midi, 11.5, 0.90, None), (12, fifth_midi, 3.8, 0.68, root_midi))
        elif style == "festival":
            notes = (
                (0, root_midi, 5.8, 0.96, None),
                (6, fifth_midi, 2.0, 0.74, None),
                (8, root_midi + 12, 3.8, 0.78, None),
                (12, fifth_midi, 3.8, 0.82, next_midi),
            )
        else:
            notes = (
                (0, root_midi, 7.6, 0.94, None),
                (8, fifth_midi, 5.6, 0.78, None),
                (14, root_midi, 2.0, 0.72, next_midi),
            )

        for st, m_val, dur_st, vel, slide_m in notes:
            f_root = midi_to_freq(m_val)
            f_slide = midi_to_freq(slide_m) if slide_m is not None else None
            dur_s = step_duration_s(dur_st)
            # Clean sub fundamental + warm acoustic octave body (fretless roundness)
            sub_core = synth_sub_bass(
                f_root, duration=dur_s, slide_to_freq=f_slide, attack_s=0.018
            )
            oct_body = synth_sub_bass(
                f_root * 2.0,
                duration=dur_s,
                slide_to_freq=(f_slide * 2.0 if f_slide is not None else None),
                attack_s=0.022,
            )
            n_min = min(sub_core.shape[0], oct_body.shape[0])
            # Add gentle woody warmth around 180-450 Hz
            t_b = np.arange(n_min, dtype=np.float64) / float(SAMPLE_RATE)
            wood_harm = (
                np.sin(2.0 * np.pi * (f_root * 2.0) * t_b) * np.exp(-t_b / 0.24) * 0.22
                + np.sin(2.0 * np.pi * (f_root * 3.0) * t_b) * np.exp(-t_b / 0.12) * 0.08
            ).astype(np.float32)
            combined = (
                sub_core[:n_min] * np.float32(0.84)
                + oct_body[:n_min] * np.float32(0.28)
                + wood_harm
            )
            combined = lowpass_filter(combined, cutoff_hz=520.0, order=3)
            pos = b_idx * SAMPLES_PER_BAR + step_to_sample(st)
            mix_into(buf, combined, pos, gain=vel * 0.88, pan=0.0)

    # Shape via multiband_split + stereo_width_sculpt so lows stay pure mono, warm & cozy
    lo_b, mid_b, hi_b = multiband_split(buf, low_hz=130.0, high_hz=1200.0)
    shaped = (
        lo_b * np.float32(1.04)
        + soft_clip(mid_b, drive=1.16) * np.float32(0.92)
        + hi_b * np.float32(0.42)
    ).astype(np.float32)
    return stereo_width_sculpt(
        shaped, sub_mono_hz=130.0, mid_width=0.55, high_width=0.30, high_hz=1200.0
    )


def strings_horn_loop(  # pylint: disable=too-many-locals
    bars: int = 8,
    include_horn: bool = True,
    start_bar_global: int = 1,
) -> np.ndarray:
    """Lush RPG ensemble strings & softened French horn counter-melody."""
    total_n = bars * SAMPLES_PER_BAR
    buf = make_stereo_buffer(total_n)

    # 1) Warm RPG string ensemble chords
    for b_idx in range(bars):
        g_bar = start_bar_global + b_idx
        _, chord_notes = CHORD_VOICINGS[(g_bar - 1) % len(CHORD_VOICINGS)]
        # Voicing lifted into lush warm orchestral mid-register
        freqs = [midi_to_freq(note_to_midi(n) + 12) for n in chord_notes[:4]]
        dur_s = step_duration_s(16.6)
        pad = synth_analog_strings(freqs, duration=dur_s, cutoff_hz=1850.0)
        pad = highpass_filter(pad, cutoff_hz=180.0, order=2)
        mix_into(buf, pad, b_idx * SAMPLES_PER_BAR, gain=0.56 if include_horn else 0.44, pan=0.0)

    # 2) French horn counter-melody (softened synth_80s_polysynth at low cutoff)
    if include_horn:
        for rep_bar in range(0, bars, 8):
            for b_off, st, note_name, dur_st, vel in HORN_COUNTER_EVENTS:
                bar_idx = rep_bar + b_off
                if bar_idx >= bars:
                    continue
                g_bar = start_bar_global + bar_idx
                snapped = HARMONY_TRACK.snap_to_harmony(
                    note_to_midi(note_name), bar=g_bar, mode="chord_or_scale"
                )
                horn = synth_french_horn_note(
                    midi_to_freq(snapped), duration=step_duration_s(dur_st), velocity=vel
                )
                pos = bar_idx * SAMPLES_PER_BAR + step_to_sample(st)
                mix_into(buf, horn, pos, gain=vel * 0.62, pan=-0.16)

    return stereo_reverb_swell(buf, wet_curve=0.28, feedback=0.76, damp=0.45)


def town_perc_loop(  # pylint: disable=too-many-locals
    bars: int = 8,
    intensity: str = "stroll",
    seed: int = 2401,
) -> np.ndarray:
    """Light, buoyant hand-percussion: frame drum + euclidean_pattern(5, 8) tambourine/shaker."""
    total_n = bars * SAMPLES_PER_BAR
    buf = make_stereo_buffer(total_n)

    frame_open = VelocityRoundRobinVoice(
        synth_frame_drum(pitch_hz=112.0, duration=0.22, muted=False, seed=seed + 1),
        layers=4,
        pitch_cents=9.0,
        lpf_min_hz=720.0,
        lpf_max_hz=1400.0,
        transient_snap=0.14,
        seed=seed + 2,
    )
    frame_muted = VelocityRoundRobinVoice(
        synth_frame_drum(pitch_hz=152.0, duration=0.12, muted=True, seed=seed + 3),
        layers=4,
        pitch_cents=10.0,
        lpf_min_hz=850.0,
        lpf_max_hz=1800.0,
        transient_snap=0.18,
        seed=seed + 4,
    )
    shaker_rr = VelocityRoundRobinVoice(
        synth_tambourine_jingle(duration=0.075, velocity=0.85, seed=seed + 5),
        layers=4,
        pitch_cents=12.0,
        lpf_min_hz=5800.0,
        lpf_max_hz=12500.0,
        transient_snap=0.12,
        seed=seed + 6,
    )

    # Euclidean(5, 8) buoyant tambourine/shaker groove mapped onto 8th-note steps (0, 2, ..., 14)
    euc_8 = euclidean_pattern(5, 8, rotation=0)
    shaker_bar_steps = [int(i) * 2 for i in euc_8]

    shaker_all: list[int] = []
    for b_idx in range(bars):
        for st in shaker_bar_steps:
            shaker_all.append(b_idx * 16 + st)
        if intensity == "festival":
            # Gentle upbeat tambourine sparkle on beat 2-and & 4-and
            shaker_all.extend([b_idx * 16 + 6, b_idx * 16 + 14])

    shaker_hum = humanize_grid(
        shaker_all,
        samples_per_bar=SAMPLES_PER_BAR,
        steps_per_bar=16,
        swing=0.55,
        jitter_ms=3.0,
        seed=seed + 19,
    )
    shaker_gain = 0.28 if intensity == "breeze" else (0.42 if intensity == "festival" else 0.34)
    for idx, (pos, vel_mult) in enumerate(shaker_hum):
        pan = 0.24 if (idx % 2 == 0) else -0.18
        hit = shaker_rr.hit(velocity=0.82 * vel_mult)
        mix_into(buf, hit, pos, gain=shaker_gain * vel_mult, pan=pan)

    # Soft buoyant frame-drum pulse (no heavy electronic kick/snare!)
    frame_steps: list[int] = []
    frame_types: list[str] = []
    for b_idx in range(bars):
        if intensity == "breeze":
            bar_pat = ((0, "open"), (10, "muted"))
        elif intensity == "festival":
            bar_pat = (
                (0, "open"),
                (4, "muted"),
                (6, "open"),
                (8, "open"),
                (12, "muted"),
                (14, "muted"),
            )
        else:
            bar_pat = ((0, "open"), (6, "muted"), (8, "open"), (12, "muted"))
        for st, kind in bar_pat:
            frame_steps.append(b_idx * 16 + st)
            frame_types.append(kind)

    frame_hum = humanize_grid(
        frame_steps,
        samples_per_bar=SAMPLES_PER_BAR,
        steps_per_bar=16,
        swing=0.54,
        jitter_ms=2.4,
        seed=seed + 41,
    )
    frame_gain = 0.44 if intensity == "breeze" else (0.64 if intensity == "festival" else 0.56)
    for (pos, vel_mult), kind in zip(frame_hum, frame_types):
        if kind == "open":
            hit = frame_open.hit(velocity=0.88 * vel_mult)
            mix_into(buf, hit, pos, gain=frame_gain * vel_mult, pan=-0.06)
        else:
            hit = frame_muted.hit(velocity=0.72 * vel_mult)
            mix_into(buf, hit, pos, gain=frame_gain * 0.72 * vel_mult, pan=0.10)

    return stereo_reverb_swell(buf, wet_curve=0.14, feedback=0.62, damp=0.52)


def chime_bells_loop(  # pylint: disable=too-many-locals
    bars: int = 8,
    density: str = "phrase_ends",
    start_bar_global: int = 1,
) -> np.ndarray:
    """Delicate sunlit glockenspiel / village bell accents with effect_dotted_delay."""
    total_n = bars * SAMPLES_PER_BAR
    buf = make_stereo_buffer(total_n)

    # Phrase-ending sparkling accents (Bars 2, 4, 6, 8)
    if density == "festival":
        chime_events = (
            (1, 12, "D6", 0.74, -0.32),
            (1, 14, "A5", 0.62, 0.28),
            (3, 12, "B5", 0.78, 0.34),
            (3, 14, "G6", 0.68, -0.26),
            (5, 12, "A5", 0.74, -0.30),
            (5, 14, "D6", 0.70, 0.30),
            (7, 4, "B5", 0.76, -0.24),
            (7, 8, "D6", 0.80, 0.24),
            (7, 12, "G6", 0.72, 0.0),
        )
    else:
        chime_events = (
            (1, 12, "A5", 0.68, -0.28),
            (3, 12, "B5", 0.74, 0.30),
            (3, 14, "G6", 0.62, -0.22),
            (5, 12, "D6", 0.70, 0.26),
            (7, 8, "D6", 0.74, -0.24),
            (7, 12, "G6", 0.68, 0.24),
        )

    for rep_bar in range(0, bars, 8):
        for b_off, st, note_name, vel, pan in chime_events:
            bar_idx = rep_bar + b_off
            if bar_idx >= bars:
                continue
            g_bar = start_bar_global + bar_idx
            snapped = HARMONY_TRACK.snap_to_harmony(
                note_to_midi(note_name), bar=g_bar, mode="chord_or_scale"
            )
            f_hz = midi_to_freq(snapped)
            bell = synth_soft_bell_pluck(f_hz, duration=0.62)
            # Gentle glockenspiel 2x crystalline shimmer
            t_b = np.arange(bell.shape[0], dtype=np.float64) / float(SAMPLE_RATE)
            glock = (
                np.sin(2.0 * np.pi * (f_hz * 2.0) * t_b) * np.exp(-t_b / 0.14) * 0.16
            ).astype(np.float32)
            tone = (bell + glock) * np.float32(0.82)
            pos = bar_idx * SAMPLES_PER_BAR + step_to_sample(st)
            mix_into(buf, tone, pos, gain=vel * 0.66, pan=pan)

    delayed = effect_dotted_delay(buf, bpm=BPM, mix=0.34, feedback=0.38, cutoff_hz=3200.0)
    return stereo_reverb_swell(delayed, wet_curve=0.22, feedback=0.72, damp=0.44)
