# SPDX-License-Identifier: CC-BY-SA-4.0
# Copyright 2026 Dustin Massop
"""Reusable 2- to 4-bar stereo loops for Chill Groove (96 BPM, 58% swing, D Minor/Dorian)."""

from __future__ import annotations

from typing import Optional

import numpy as np

from synth import (
    effect_12bit_sampler,
    make_stereo_buffer,
    mix_into,
    synth_80s_polysynth,
    synth_analog_strings,
    synth_chill_lead,
    synth_dusty_kick,
    synth_epiano_chord,
    synth_groovy_mid_bass,
    synth_hihat,
    synth_marimba_xylophone,
    synth_room_snare_rim,
    synth_shaker,
    synth_soft_bell_pluck,
    synth_sub_bass,
)
from tracks.evening_bike_ride.config import (
    SAMPLE_RATE,
    SAMPLES_PER_BAR,
    SWING_RATIO,
    freq_of,
    step_to_sample,
)


def _step_dur(steps: float, steps_per_bar: int = 16) -> float:
    """Convert a step span into exact duration in seconds at 96 BPM."""
    return (steps * SAMPLES_PER_BAR) / float(steps_per_bar * SAMPLE_RATE)


# ---------------------------------------------------------------------------
# Chill Drums & Swung 58% Percussion (processed through effect_12bit_sampler)
# ---------------------------------------------------------------------------


def drums_intro_hats(bars: int = 2) -> np.ndarray:
    """Warm swung 58% hi-hats & soft shakers for the tape intro and breakdown."""
    buf = make_stereo_buffer(SAMPLES_PER_BAR * bars)
    hat_c = synth_hihat(duration=0.048, is_open=False, velocity=0.82, seed=401)
    hat_o = synth_hihat(duration=0.22, is_open=True, velocity=0.68, seed=402)
    shaker = synth_shaker(duration=0.068, velocity=0.95, seed=403)
    rim_soft = synth_room_snare_rim(duration=0.18, seed=404)

    for b_idx in range(bars):
        off = b_idx * SAMPLES_PER_BAR
        for st in range(16):
            pos = off + step_to_sample(st, 16, swing=SWING_RATIO)
            if st == 14 and b_idx % 2 == 1:
                mix_into(buf, hat_o, pos, gain=0.42, pan=0.24)
            elif st % 2 == 0:
                mix_into(buf, hat_c, pos, gain=0.46 if st % 4 == 0 else 0.34, pan=-0.16)
            else:
                mix_into(buf, shaker, pos, gain=0.58 if st % 4 == 3 else 0.40, pan=0.28)
        # Gentle ghostly rim tick on bar 2 beat 4
        if b_idx % 2 == 1:
            mix_into(buf, rim_soft, off + step_to_sample(12, 16), gain=0.35, pan=-0.06)

    return effect_12bit_sampler(buf, bits=12, downsample=2)


def drums_pocket_groove(bars: int = 4, climax: bool = False) -> np.ndarray:
    """Dusty boom-bap / downtempo electronic groove with 58% swing & 12-bit warmth."""
    buf = make_stereo_buffer(SAMPLES_PER_BAR * bars)
    kick = synth_dusty_kick(duration=0.31, start_freq=122.0, end_freq=44.0, sweep_ms=52.0)
    kick_ghost = synth_dusty_kick(duration=0.20, start_freq=112.0, end_freq=48.0, sweep_ms=40.0)
    snare = synth_room_snare_rim(duration=0.24, seed=501)
    snare_ghost = synth_room_snare_rim(duration=0.14, seed=502)
    hat_c = synth_hihat(duration=0.046, is_open=False, velocity=0.90, seed=503)
    hat_o = synth_hihat(duration=0.24, is_open=True, velocity=0.76, seed=504)
    shaker = synth_shaker(duration=0.065, velocity=1.0, seed=505)

    for b_idx in range(bars):
        off = b_idx * SAMPLES_PER_BAR
        # Laid-back head-nodding boom-bap kick pocket
        if b_idx % 4 == 0:
            k_steps = ((0, 1.00), (7, 0.78), (10, 0.94))
        elif b_idx % 4 == 1:
            k_steps = ((0, 1.00), (3, 0.72), (10, 0.92), (14, 0.74))
        elif b_idx % 4 == 2:
            k_steps = ((0, 1.00), (7, 0.80), (10, 0.96))
        else:
            k_steps = ((0, 1.00), (3, 0.76), (8, 0.86), (11, 0.78), (14, 0.84))

        for st, vel in k_steps:
            k_snd = kick if vel >= 0.85 else kick_ghost
            # Apply 58% swing to odd kick anticipations for authentic pocket bounce
            mix_into(buf, k_snd, off + step_to_sample(st, 16, swing=SWING_RATIO), gain=vel, pan=0.0)

        # Snare/rim backbeat on beats 2 & 4 + swung ghost snare notes
        mix_into(buf, snare, off + step_to_sample(4, 16), gain=0.94, pan=0.03)
        mix_into(buf, snare, off + step_to_sample(12, 16), gain=0.98, pan=-0.03)
        if b_idx % 2 == 0:
            mix_into(buf, snare_ghost, off + step_to_sample(9, 16, swing=SWING_RATIO), gain=0.32, pan=0.14)
        else:
            mix_into(buf, snare_ghost, off + step_to_sample(15, 16, swing=SWING_RATIO), gain=0.38, pan=-0.12)

        # Swung 58% 16th-note hi-hats + soft stereo shaker groove
        for st in range(16):
            pos = off + step_to_sample(st, 16, swing=SWING_RATIO)
            if st in (6, 14) and (climax or b_idx % 2 == 1):
                mix_into(buf, hat_o, pos, gain=0.52 if climax else 0.42, pan=0.24)
            else:
                vel = 0.62 if st % 4 == 0 else (0.46 if st % 2 == 0 else 0.34)
                pan = -0.20 if st % 2 == 0 else 0.22
                mix_into(buf, hat_c, pos, gain=vel * (1.12 if climax else 1.0), pan=pan)

            if st % 2 == 1 or (climax and st % 4 == 2):
                sh_vel = 0.68 if st % 4 == 3 else 0.46
                mix_into(buf, shaker, pos, gain=sh_vel, pan=-0.30 if st % 4 == 1 else 0.30)

    return effect_12bit_sampler(buf, bits=12, downsample=2)


# ---------------------------------------------------------------------------
# Groovy Dual-Band Bass: sub_bass (D1-A1) + mid_bass (110-700 Hz)
# ---------------------------------------------------------------------------


def sub_bass_groove(bars: int = 4) -> np.ndarray:
    """Deep sine/triangle sub fundamental (D1-A1) with smooth slides & pocket rests."""
    buf = make_stereo_buffer(SAMPLES_PER_BAR * bars)

    # Aligned to Dm9 -> G13 -> Bbmaj7 -> Am7
    # (bar_in_4, step16, note_name, slide_to_note, step_len, vel)
    events: tuple[tuple[int, int, str, Optional[str], float, float], ...] = (
        # Bar 0 (Dm9): deep D1 anchor + syncopated anticipation
        (0, 0, "D1", None, 6.2, 1.00),
        (0, 7, "D1", "F1", 2.8, 0.88),
        (0, 10, "A1", "G1", 4.2, 0.92),
        # Bar 1 (G13): warm G1 pocket + slide up to A1
        (1, 0, "G1", None, 5.8, 0.98),
        (1, 10, "G1", "A1", 3.6, 0.90),
        (1, 14, "A1", None, 1.8, 0.86),
        # Bar 2 (Bbmaj7): deep Bb1/F1 drop + laid-back rest
        (2, 0, "Bb1", None, 6.0, 0.98),
        (2, 7, "F1", None, 2.6, 0.88),
        (2, 10, "G1", "A1", 4.2, 0.90),
        # Bar 3 (Am7): A1 groove + turnaround slide down to D1
        (3, 0, "A1", None, 5.5, 0.98),
        (3, 8, "G1", None, 2.8, 0.90),
        (3, 11, "E1", "D1", 3.6, 0.92),
    )

    for b_idx in range(bars):
        p_bar = b_idx % 4
        off = b_idx * SAMPLES_PER_BAR
        for ev_bar, st, note, slide_note, st_len, vel in events:
            if ev_bar != p_bar:
                continue
            dur = _step_dur(st_len, 16)
            slide_f = freq_of(slide_note) if slide_note is not None else None
            tone = synth_sub_bass(freq_of(note), duration=dur, slide_to_freq=slide_f)
            pos = off + step_to_sample(st, 16, swing=SWING_RATIO)
            mix_into(buf, tone, pos, gain=vel, pan=0.0)

    return buf


def mid_bass_groove(bars: int = 4, climax: bool = False) -> np.ndarray:
    """Punchy filtered saw/PWM mid-bass (110-700 Hz) with melodic fills & octave pops."""
    buf = make_stereo_buffer(SAMPLES_PER_BAR * bars)

    # (bar_in_4, step16, note_name, slide_to_note, step_len, vel)
    fills_main: tuple[tuple[int, int, str, Optional[str], float, float], ...] = (
        # Bar 0 (Dm9): root lock + funky D3 octave pop & C3->A2 fill
        (0, 0, "D2", None, 2.2, 0.88),
        (0, 6, "C3", "D3", 1.8, 0.82),
        (0, 10, "A2", None, 2.0, 0.84),
        (0, 14, "C3", "D3", 1.8, 0.86),
        # Bar 1 (G13): Dorian B2 pop + G2->B2 slide
        (1, 0, "G2", None, 2.2, 0.88),
        (1, 5, "B2", None, 1.4, 0.80),
        (1, 10, "D3", "E3", 2.0, 0.85),
        (1, 14, "D3", "C3", 1.8, 0.82),
        # Bar 2 (Bbmaj7): warm octave pop + A2 answer
        (2, 0, "Bb2", None, 2.4, 0.88),
        (2, 7, "F3", "D3", 2.0, 0.84),
        (2, 10, "C3", None, 1.8, 0.80),
        (2, 13, "D3", None, 1.8, 0.84),
        # Bar 3 (Am7): groovy cascading turnaround fill
        (3, 0, "A2", None, 2.2, 0.88),
        (3, 6, "G2", "A2", 1.8, 0.82),
        (3, 10, "C3", None, 1.6, 0.84),
        (3, 12, "E3", "D3", 1.8, 0.88),
        (3, 14, "C3", "A2", 1.8, 0.84),
    )

    cutoff = 720.0 if climax else 580.0
    for b_idx in range(bars):
        p_bar = b_idx % 4
        off = b_idx * SAMPLES_PER_BAR
        for ev_bar, st, note, slide_note, st_len, vel in fills_main:
            if ev_bar != p_bar:
                continue
            dur = _step_dur(st_len, 16)
            slide_f = freq_of(slide_note) if slide_note is not None else None
            tone = synth_groovy_mid_bass(
                freq_of(note), duration=dur, slide_to_freq=slide_f, cutoff_hz=cutoff
            )
            pos = off + step_to_sample(st, 16, swing=SWING_RATIO)
            mix_into(buf, tone, pos, gain=vel * (1.12 if climax else 1.0), pan=0.0)

    return buf


# ---------------------------------------------------------------------------
# Melodic Layers: Electric Piano Chords, Sine-Tri Lead, High Bell Arp
# ---------------------------------------------------------------------------


CHORD_VOICINGS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("Dm9", ("D3", "F3", "A3", "C4", "E4")),
    ("G13", ("G2", "F3", "A3", "B3", "E4")),
    ("Bbmaj7", ("Bb2", "F3", "A3", "D4", "F4")),
    ("Am7", ("A2", "E3", "G3", "C4", "E4")),
)


def chords_epiano_main(bars: int = 4) -> np.ndarray:
    """Lush Dm9 -> G13 -> Bbmaj7 -> Am7 electric piano / warm chord pad loop."""
    buf = make_stereo_buffer(SAMPLES_PER_BAR * bars)
    chord_cache: dict[tuple[str, float], np.ndarray] = {}
    for b_idx in range(bars):
        c_name, notes = CHORD_VOICINGS[b_idx % len(CHORD_VOICINGS)]
        off = b_idx * SAMPLES_PER_BAR
        main_dur = _step_dur(13.8, 16)
        push_dur = _step_dur(3.2, 16)
        for st, dur, vel in ((0, main_dur, 0.92), (14, push_dur, 0.52)):
            key = (c_name, round(dur, 3))
            if key not in chord_cache:
                chord_cache[key] = synth_epiano_chord(
                    [freq_of(n) for n in notes], duration=dur, cutoff_hz=2350.0
                )
            pos = off + step_to_sample(st, 16, swing=SWING_RATIO)
            mix_into(buf, chord_cache[key], pos, gain=vel)
    return buf


def chords_80s_polysynth(bars: int = 4) -> np.ndarray:
    """Juno/Oberheim PWM polysynth chords with velocity-sensitive filter-envelope bloom."""
    buf = make_stereo_buffer(SAMPLES_PER_BAR * bars)
    chord_cache: dict[tuple[str, float, float], np.ndarray] = {}
    for b_idx in range(bars):
        c_name, notes = CHORD_VOICINGS[b_idx % len(CHORD_VOICINGS)]
        off = b_idx * SAMPLES_PER_BAR
        # Warm brassy downbeat bloom + softer swung neo-soul stab on step 14
        main_dur = _step_dur(13.8, 16)
        push_dur = _step_dur(3.2, 16)
        for st, dur, vel, gain in ((0, main_dur, 0.92, 0.92), (14, push_dur, 0.58, 0.56)):
            key = (c_name, round(dur, 3), vel)
            if key not in chord_cache:
                chord_cache[key] = synth_80s_polysynth(
                    [freq_of(n) for n in notes], duration=dur, velocity=vel
                )
            pos = off + step_to_sample(st, 16, swing=SWING_RATIO)
            mix_into(buf, chord_cache[key], pos, gain=gain)
    return buf


def chords_analog_strings(bars: int = 4) -> np.ndarray:
    """Wide, cinematic 4-voice detuned sawtooth string ensemble for breakdown & outro."""
    buf = make_stereo_buffer(SAMPLES_PER_BAR * bars)
    chord_cache: dict[str, np.ndarray] = {}
    hold_dur = _step_dur(16.6, 16)  # gentle overlap across bar lines for lush legato bloom
    for b_idx in range(bars):
        c_name, notes = CHORD_VOICINGS[b_idx % len(CHORD_VOICINGS)]
        off = b_idx * SAMPLES_PER_BAR
        if c_name not in chord_cache:
            chord_cache[c_name] = synth_analog_strings(
                [freq_of(n) for n in notes], duration=hold_dur, cutoff_hz=2000.0
            )
        mix_into(buf, chord_cache[c_name], off, gain=0.90)
    return buf


def chords_marimba_broken(bars: int = 4, accent_only: bool = False) -> np.ndarray:
    """Wooden marimba/xylophone broken-chord groove or syncopated climax accents."""
    buf = make_stereo_buffer(SAMPLES_PER_BAR * bars)
    note_cache: dict[tuple[str, float], np.ndarray] = {}

    # Broken chord note subsets (shifted up an octave where helpful for wooden sparkle)
    broken_sets: tuple[tuple[str, ...], ...] = (
        ("D4", "F4", "A4", "C5", "E5"),
        ("G4", "B4", "D5", "F4", "E5"),
        ("Bb4", "D5", "F4", "A4", "D5"),
        ("A4", "C5", "E5", "G4", "C5"),
    )

    if accent_only:
        # Subtle syncopated swung accents for Bars 65-84 feeding into effect_dotted_delay
        hits = ((2, 0, 0.72, -0.35), (6, 2, 0.80, 0.38), (11, 3, 0.76, -0.28), (14, 4, 0.84, 0.42))
    else:
        # Full broken-chord marimba groove when CHORD_STYLE == "marimba"
        hits = (
            (0, 0, 0.90, -0.30),
            (2, 1, 0.72, 0.25),
            (4, 2, 0.82, -0.22),
            (6, 3, 0.78, 0.34),
            (8, 1, 0.84, -0.36),
            (11, 4, 0.76, 0.30),
            (13, 2, 0.70, -0.26),
            (15, 3, 0.74, 0.28),
        )

    br = 0.42 if accent_only else 0.32
    for b_idx in range(bars):
        notes = broken_sets[b_idx % len(broken_sets)]
        off = b_idx * SAMPLES_PER_BAR
        for st, n_idx, vel, pan in hits:
            n_name = notes[n_idx % len(notes)]
            key = (n_name, br)
            if key not in note_cache:
                note_cache[key] = synth_marimba_xylophone(
                    freq_of(n_name), duration=0.45, brightness=br
                )
            pos = off + step_to_sample(st, 16, swing=SWING_RATIO)
            mix_into(buf, note_cache[key], pos, gain=vel, pan=pan)

    return buf


def lead_chill_main(bars: int = 4, climax: bool = False) -> np.ndarray:
    """Smooth, expressive D Dorian sine-triangle lead hook with gentle portamento glides."""
    buf = make_stereo_buffer(SAMPLES_PER_BAR * bars)

    # (bar_in_4, step16, note_name, slide_from_note, step_len, vel)
    hook_a: tuple[tuple[int, int, str, Optional[str], float, float], ...] = (
        # Bar 0 (Dm9): unhurried nocturnal opening sigh
        (0, 2, "A4", None, 3.0, 0.88),
        (0, 6, "C5", "A4", 2.8, 0.94),
        (0, 10, "D5", None, 4.2, 0.96),
        # Bar 1 (G13): Dorian B4 glow & gentle descent
        (1, 0, "E5", "D5", 2.6, 0.94),
        (1, 4, "B4", None, 3.2, 0.90),
        (1, 10, "A4", "B4", 3.5, 0.86),
        # Bar 2 (Bbmaj7): warm climb
        (2, 2, "F4", None, 2.8, 0.86),
        (2, 6, "A4", None, 2.8, 0.90),
        (2, 10, "C5", "A4", 2.6, 0.94),
        (2, 13, "D5", None, 2.6, 0.92),
        # Bar 3 (Am7): lingering nocturnal resolution
        (3, 0, "E5", None, 3.4, 0.96),
        (3, 4, "C5", "D5", 3.2, 0.90),
        (3, 10, "A4", None, 4.4, 0.86),
    )

    for b_idx in range(bars):
        p_bar = b_idx % 4
        off = b_idx * SAMPLES_PER_BAR
        for ev_bar, st, note, slide_from, st_len, vel in hook_a:
            if ev_bar != p_bar:
                continue
            dur = _step_dur(st_len, 16)
            f0 = freq_of(note)
            sf = freq_of(slide_from) if slide_from is not None else None
            voice = synth_chill_lead(f0, duration=dur, slide_from_freq=sf)
            pos = off + step_to_sample(st, 16, swing=SWING_RATIO)
            mix_into(buf, voice, pos, gain=vel, pan=-0.06)

            if climax:
                # Subtle silky upper-octave layer in Climax
                hi = synth_chill_lead(
                    f0 * 2.0,
                    duration=dur * 0.92,
                    slide_from_freq=(sf * 2.0 if sf is not None else None),
                    vibrato_depth=0.004,
                )
                mix_into(buf, hi, pos, gain=vel * 0.28, pan=0.18)

    return buf


def bell_arp_texture(bars: int = 4, octave_harmony: bool = False) -> np.ndarray:
    """Delicate high-register plucked bell arpeggio for builds, breakdown, & climax."""
    buf = make_stereo_buffer(SAMPLES_PER_BAR * bars)

    chords_high: tuple[tuple[str, ...], ...] = (
        ("D5", "F5", "A5", "E5", "C6", "A5"),
        ("B4", "E5", "G5", "D5", "B5", "G5"),
        ("D5", "F5", "A5", "D6", "A5", "F5"),
        ("C5", "E5", "G5", "C6", "A5", "E5"),
    )
    steps = (0, 3, 6, 8, 11, 14)

    bell_cache: dict[str, np.ndarray] = {}
    for b_idx in range(bars):
        notes = chords_high[b_idx % len(chords_high)]
        off = b_idx * SAMPLES_PER_BAR
        for idx, (st, note) in enumerate(zip(steps, notes)):
            if note not in bell_cache:
                bell_cache[note] = synth_soft_bell_pluck(freq_of(note), duration=0.45)
            pos = off + step_to_sample(st, 16, swing=SWING_RATIO)
            pan = -0.42 if idx % 2 == 0 else 0.42
            vel = 0.78 if idx in (0, 3) else 0.62
            mix_into(buf, bell_cache[note], pos, gain=vel, pan=pan)

            if octave_harmony and idx in (0, 3):
                hi_f = freq_of(note) * 2.0
                hi_key = f"{note}_8va"
                if hi_key not in bell_cache:
                    bell_cache[hi_key] = synth_soft_bell_pluck(hi_f, duration=0.38)
                mix_into(buf, bell_cache[hi_key], pos, gain=vel * 0.42, pan=-pan)

    return buf
