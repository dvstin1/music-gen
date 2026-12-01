# SPDX-License-Identifier: CC-BY-SA-4.0
# Copyright 2026 Dustin Massop
"""Reusable sample-accurate 1- to 4-bar procedural loops for drift & Brazilian phonk."""

from __future__ import annotations

from typing import Optional

import numpy as np

from tracks.sunset.config import (
    F_MINOR_SCALE,
    SAMPLE_RATE,
    SAMPLES_PER_BAR,
    note_to_freq,
    step_to_sample,
)
from synth import (
    lowpass_filter,
    make_stereo_buffer,
    mix_into,
    ping_pong_delay,
    synth_cowbell,
    synth_grungy_808,
    synth_hihat,
    synth_kick,
    synth_pad_arp,
    synth_snare_rim,
    synth_tamborzao_perc,
)


def _freq(note_name: str) -> float:
    """Resolve note frequency from F minor table or general pitch helper."""
    if note_name in F_MINOR_SCALE:
        return F_MINOR_SCALE[note_name]
    return note_to_freq(note_name)


def _step_duration_s(steps: float, steps_per_bar: int = 16) -> float:
    """Convert a step span into duration in seconds matching exact sample timing."""
    return (steps * SAMPLES_PER_BAR) / float(steps_per_bar * SAMPLE_RATE)


# ---------------------------------------------------------------------------
# Drum patterns (all support layer='all' | 'kick_snare' | 'perc_hats')
# ---------------------------------------------------------------------------


def drums_intro_sparse(bars: int = 2, layer: str = "all") -> np.ndarray:
    """Sparse atmospheric intro percussion with rimshots, soft hats, and woodblock."""
    total_samples = SAMPLES_PER_BAR * bars
    buf = make_stereo_buffer(total_samples)

    rim = synth_snare_rim(duration=0.14, tone_freq=240.0, rim_freq=920.0, seed=11)
    rim_ghost = synth_snare_rim(duration=0.10, tone_freq=260.0, rim_freq=980.0, seed=12)
    hat_closed = synth_hihat(duration=0.045, is_open=False, velocity=0.75, seed=13)
    wood_hi = synth_tamborzao_perc(pitch_hz=680.0, duration=0.09, style="wood")
    wood_lo = synth_tamborzao_perc(pitch_hz=480.0, duration=0.10, style="wood")

    include_ks = layer in ("all", "kick_snare")
    include_ph = layer in ("all", "perc_hats")

    for bar_idx in range(bars):
        bar_off = bar_idx * SAMPLES_PER_BAR
        if include_ks:
            # Sparse crisp rimshots on beat 3 (step 8) and ghost pickup
            mix_into(buf, rim, bar_off + step_to_sample(8, 16), gain=0.72, pan=0.05)
            if bar_idx % 2 == 1:
                mix_into(
                    buf, rim_ghost, bar_off + step_to_sample(14, 16), gain=0.45, pan=-0.12
                )

        if include_ph:
            for step in (0, 4, 6, 8, 12, 14):
                vel = 0.55 if step in (0, 8) else 0.35
                pan = -0.18 if step % 4 == 0 else 0.22
                mix_into(buf, hat_closed, bar_off + step_to_sample(step, 16), gain=vel, pan=pan)
            # Subtle Brazilian woodblock anticipation at end of bar
            if bar_idx % 2 == 1:
                mix_into(buf, wood_hi, bar_off + step_to_sample(11, 16), gain=0.42, pan=0.28)
                mix_into(buf, wood_lo, bar_off + step_to_sample(15, 16), gain=0.48, pan=-0.24)

    return buf


def drums_brazilian_groove(
    bars: int = 2,
    layer: str = "all",
    intensity: float = 1.0,
) -> np.ndarray:
    """Syncopated Afro-Brazilian tamborzao bounce with pitched toms, woodblocks & kicks."""
    total_samples = SAMPLES_PER_BAR * bars
    buf = make_stereo_buffer(total_samples)

    kick = synth_kick(duration=0.30, start_freq=150.0, end_freq=46.0, sweep_ms=45.0, drive=2.3)
    rim = synth_snare_rim(duration=0.17, tone_freq=215.0, rim_freq=880.0, seed=21)
    tom_lo = synth_tamborzao_perc(pitch_hz=155.0, duration=0.15, style="tom")
    tom_mid = synth_tamborzao_perc(pitch_hz=235.0, duration=0.13, style="tom")
    tom_hi = synth_tamborzao_perc(pitch_hz=325.0, duration=0.11, style="tom")
    wood = synth_tamborzao_perc(pitch_hz=720.0, duration=0.085, style="wood")
    hat_c = synth_hihat(duration=0.048, is_open=False, velocity=0.9, seed=22)
    hat_o = synth_hihat(duration=0.20, is_open=True, velocity=0.75, seed=23)

    include_ks = layer in ("all", "kick_snare")
    include_ph = layer in ("all", "perc_hats")
    scale_i = float(np.clip(intensity, 0.5, 1.35))

    for bar_idx in range(bars):
        bar_off = bar_idx * SAMPLES_PER_BAR
        is_alt = bar_idx % 2 == 1

        if include_ks:
            # Classic Brazilian funk syncopated kick lock (3-3-2 / tamborzao pulse)
            kick_steps = (0, 6, 10) if not is_alt else (0, 6, 10, 14)
            for st in kick_steps:
                g = 0.95 if st in (0, 6) else 0.82
                mix_into(buf, kick, bar_off + step_to_sample(st, 16), gain=g, pan=0.0)

            # Snare/rim cracks on beats 2 & 4 + syncopated tamborzao accent
            mix_into(buf, rim, bar_off + step_to_sample(4, 16), gain=0.78, pan=0.04)
            mix_into(buf, rim, bar_off + step_to_sample(12, 16), gain=0.84, pan=-0.04)

        if include_ph:
            # Pitched tamborzao tom bounce
            tom_hits = [
                (3, tom_mid, 0.78, -0.28),
                (7, tom_hi, 0.62, 0.30),
                (9, tom_lo, 0.85, -0.18),
                (11, tom_mid, 0.72, 0.25),
                (15, tom_hi, 0.68, -0.32),
            ]
            if is_alt:
                tom_hits.extend([
                    (2, tom_lo, 0.55, 0.20),
                    (13, tom_mid, 0.74, -0.22),
                ])

            for st, sample, gain, pan in tom_hits:
                mix_into(
                    buf, sample, bar_off + step_to_sample(st, 16), gain=gain * scale_i, pan=pan
                )

            # Woodblock clave syncopation
            for st, pan in ((2, 0.35), (8, -0.30), (14, 0.32)):
                mix_into(
                    buf, wood, bar_off + step_to_sample(st, 16), gain=0.45 * scale_i, pan=pan
                )

            # Crisp 16th hats + open hat accent
            for st in range(16):
                if st == 14 and not is_alt:
                    mix_into(
                        buf, hat_o, bar_off + step_to_sample(st, 16), gain=0.52 * scale_i, pan=0.24
                    )
                else:
                    vel = (0.62 if st % 2 == 0 else 0.36) * scale_i
                    pan = -0.15 if st % 2 == 0 else 0.18
                    mix_into(buf, hat_c, bar_off + step_to_sample(st, 16), gain=vel, pan=pan)

    return buf


def drums_full_drift(
    bars: int = 4,
    layer: str = "all",
    fill: bool = False,
) -> np.ndarray:
    """Hard-hitting drift phonk drums with kick, snare, rapid 16th/32nd hat rolls, & fills."""
    total_samples = SAMPLES_PER_BAR * bars
    buf = make_stereo_buffer(total_samples)

    kick = synth_kick(duration=0.33, start_freq=150.0, end_freq=45.0, sweep_ms=45.0, drive=2.6)
    snare = synth_snare_rim(duration=0.20, tone_freq=205.0, rim_freq=870.0, seed=31)
    hat_c = synth_hihat(duration=0.045, is_open=False, velocity=1.0, seed=32)
    hat_roll = synth_hihat(duration=0.028, is_open=False, velocity=0.88, seed=33)
    hat_o = synth_hihat(duration=0.24, is_open=True, velocity=0.82, seed=34)
    tom_hi = synth_tamborzao_perc(pitch_hz=310.0, duration=0.11, style="tom")
    tom_mid = synth_tamborzao_perc(pitch_hz=220.0, duration=0.13, style="tom")
    tom_lo = synth_tamborzao_perc(pitch_hz=145.0, duration=0.15, style="tom")
    wood = synth_tamborzao_perc(pitch_hz=760.0, duration=0.08, style="wood")

    include_ks = layer in ("all", "kick_snare")
    include_ph = layer in ("all", "perc_hats")

    for bar_idx in range(bars):
        bar_off = bar_idx * SAMPLES_PER_BAR
        is_last = bar_idx == bars - 1

        if include_ks:
            # Driving drift kick patterns with 4-bar variation
            if bar_idx % 4 == 0:
                kick_steps = (0, 3, 6, 10)
            elif bar_idx % 4 == 1:
                kick_steps = (0, 6, 10, 14)
            elif bar_idx % 4 == 2:
                kick_steps = (0, 3, 6, 10, 15)
            else:
                kick_steps = (0, 6, 8, 11, 14) if fill else (0, 3, 6, 10)

            for st in kick_steps:
                vel = 1.0 if st in (0, 6, 10) else 0.85
                mix_into(buf, kick, bar_off + step_to_sample(st, 16), gain=vel, pan=0.0)

            # Snare/rim hits on beats 2 & 4 + bar-end fill roll
            mix_into(buf, snare, bar_off + step_to_sample(4, 16), gain=0.92, pan=0.03)
            mix_into(buf, snare, bar_off + step_to_sample(12, 16), gain=0.96, pan=-0.03)
            if is_last and fill:
                for st, vel in ((13, 0.55), (14, 0.72), (15, 0.90)):
                    mix_into(buf, snare, bar_off + step_to_sample(st, 16), gain=vel, pan=0.0)
            elif bar_idx % 2 == 1:
                mix_into(buf, snare, bar_off + step_to_sample(15, 16), gain=0.42, pan=0.08)

        if include_ph:
            # Base 16th-note hats
            for st in range(16):
                if st in (2, 10) and bar_idx % 2 == 0:
                    mix_into(buf, hat_o, bar_off + step_to_sample(st, 16), gain=0.58, pan=0.22)
                else:
                    vel = 0.72 if st % 2 == 0 else 0.44
                    pan = -0.18 if st % 4 < 2 else 0.20
                    mix_into(buf, hat_c, bar_off + step_to_sample(st, 16), gain=vel, pan=pan)

            # Rapid 32nd-note trap/drift hat rolls
            roll_windows = [(12, 16)] if bar_idx % 2 == 0 else [(6, 10), (26, 32)]
            if is_last and fill:
                roll_windows.append((24, 32))
            for r_start, r_end in roll_windows:
                span = max(1, r_end - r_start)
                for idx, st32 in enumerate(range(r_start, r_end)):
                    ramp = 0.45 + 0.55 * (idx / float(span))
                    pan = -0.35 + 0.70 * (idx / float(span))
                    mix_into(
                        buf,
                        hat_roll,
                        bar_off + step_to_sample(st32, 32),
                        gain=0.68 * ramp,
                        pan=pan,
                    )

            # Syncopated Brazilian perc fills & accents
            mix_into(buf, wood, bar_off + step_to_sample(3, 16), gain=0.42, pan=-0.32)
            mix_into(buf, tom_mid, bar_off + step_to_sample(11, 16), gain=0.55, pan=0.28)
            if is_last:
                # 4-bar fill cascade
                fill_hits = [
                    (10, tom_hi, 0.72, -0.35),
                    (12, tom_hi, 0.78, -0.15),
                    (13, tom_mid, 0.82, 0.10),
                    (14, tom_mid, 0.86, 0.25),
                    (15, tom_lo, 0.92, 0.0),
                ]
                for st, sample, vel, pan in fill_hits:
                    gain_mult = 1.0 if fill else 0.65
                    mix_into(
                        buf,
                        sample,
                        bar_off + step_to_sample(st, 16),
                        gain=vel * gain_mult,
                        pan=pan,
                    )

    return buf


# ---------------------------------------------------------------------------
# Bass patterns (F natural minor: F, G, Ab, Bb, C, Db, Eb)
# ---------------------------------------------------------------------------


def bass_sub_pulse(bars: int = 2) -> np.ndarray:
    """Clean pulsing F minor sub bass for the Groove Lock section."""
    total_samples = SAMPLES_PER_BAR * bars
    buf = make_stereo_buffer(total_samples)

    # (bar_idx, step16, note_name, step_len, gain)
    events = [
        (0, 0, "F1", 5.5, 0.92),
        (0, 6, "F1", 3.5, 0.84),
        (0, 10, "Ab1", 2.0, 0.82),
        (0, 12, "Bb1", 3.5, 0.86),
        (1, 0, "F1", 5.5, 0.92),
        (1, 6, "Db1", 3.5, 0.85),
        (1, 10, "Eb1", 2.5, 0.84),
        (1, 13, "C2", 2.5, 0.78),
    ]

    for bar_idx in range(bars):
        pattern_bar = bar_idx % 2
        bar_off = bar_idx * SAMPLES_PER_BAR
        for ev_bar, st, note_name, st_len, gain in events:
            if ev_bar != pattern_bar:
                continue
            dur = _step_duration_s(st_len, 16)
            tone = synth_grungy_808(_freq(note_name), duration=dur, grit=1.6)
            clean_sub = lowpass_filter(tone, 240.0, order=3, sample_rate=SAMPLE_RATE)
            mix_into(buf, clean_sub, bar_off + step_to_sample(st, 16), gain=gain, pan=0.0)

    return buf


def bass_grungy_drop(bars: int = 4, variant: str = "main") -> np.ndarray:
    """Syncopated grungy split-band 808 pattern with octave jumps and pitch slides."""
    total_samples = SAMPLES_PER_BAR * bars
    buf = make_stereo_buffer(total_samples)

    # Each event: (bar_in_4, step16, start_note, slide_to_note, step_len, grit, gain)
    if variant == "slide":
        events: list[tuple[int, int, str, Optional[str], float, float, float]] = [
            # Bar 0: F1 punch -> F2 octave slide
            (0, 0, "F1", None, 4.5, 5.2, 0.96),
            (0, 6, "F1", "F2", 3.5, 5.8, 0.92),
            (0, 10, "Ab1", "C2", 3.0, 5.5, 0.88),
            (0, 14, "G1", None, 1.8, 5.0, 0.82),
            # Bar 1: Db1 drop -> Db2 octave pop -> Eb2 slide
            (1, 0, "Db1", None, 4.5, 5.4, 0.96),
            (1, 6, "Db2", "Ab1", 3.5, 5.8, 0.90),
            (1, 10, "Eb1", "Eb2", 3.5, 6.0, 0.92),
            (1, 14, "C2", "F1", 1.8, 5.6, 0.85),
            # Bar 2: F1 heavy -> Bb1 -> C2 slide
            (2, 0, "F1", None, 3.0, 5.5, 0.96),
            (2, 3, "F2", "F1", 2.8, 5.8, 0.88),
            (2, 6, "Ab1", None, 3.5, 5.2, 0.90),
            (2, 10, "Bb1", "Db2", 4.5, 6.0, 0.92),
            # Bar 3: Turnaround slides back to F1
            (3, 0, "Eb1", None, 4.0, 5.4, 0.94),
            (3, 6, "C2", "G1", 3.5, 5.8, 0.90),
            (3, 10, "Db1", "F2", 3.5, 6.2, 0.92),
            (3, 14, "C2", None, 1.8, 5.5, 0.86),
        ]
    else:
        events = [
            # Bar 0: Iconic Fm drift 808 bounce
            (0, 0, "F1", None, 5.0, 4.8, 0.96),
            (0, 6, "F1", None, 3.5, 4.8, 0.90),
            (0, 10, "F2", "F1", 3.5, 5.4, 0.88),
            (0, 14, "Ab1", None, 1.8, 4.8, 0.84),
            # Bar 1: Db1 -> Eb1 -> C2 jump
            (1, 0, "Db1", None, 5.0, 5.0, 0.96),
            (1, 6, "Db1", "Db2", 3.5, 5.5, 0.90),
            (1, 10, "Eb1", None, 3.5, 5.0, 0.88),
            (1, 14, "C2", None, 1.8, 5.2, 0.85),
            # Bar 2: Syncopated Fm double kick lock
            (2, 0, "F1", None, 2.8, 5.0, 0.96),
            (2, 3, "F1", None, 2.8, 4.8, 0.86),
            (2, 6, "Ab1", "Bb1", 3.5, 5.4, 0.90),
            (2, 10, "C2", "F1", 4.5, 5.6, 0.90),
            # Bar 3: Tension & octave fill
            (3, 0, "Db1", None, 4.5, 5.2, 0.95),
            (3, 6, "Eb1", None, 3.5, 5.2, 0.90),
            (3, 10, "C2", "Eb2", 3.0, 5.8, 0.90),
            (3, 14, "G1", "F1", 1.8, 5.4, 0.86),
        ]

    grit_boost = 1.12 if variant == "climax" else 1.0
    for bar_idx in range(bars):
        pattern_bar = bar_idx % 4
        bar_off = bar_idx * SAMPLES_PER_BAR
        for ev_bar, st, start_note, slide_note, st_len, grit, gain in events:
            if ev_bar != pattern_bar:
                continue
            dur = _step_duration_s(st_len, 16)
            slide_f = _freq(slide_note) if slide_note is not None else None
            hit = synth_grungy_808(
                _freq(start_note),
                duration=dur,
                slide_to_freq=slide_f,
                grit=grit * grit_boost,
            )
            mix_into(buf, hit, bar_off + step_to_sample(st, 16), gain=gain, pan=0.0)

    return buf


# ---------------------------------------------------------------------------
# Melody patterns (F natural minor cowbell hooks & breakdown arpeggio)
# ---------------------------------------------------------------------------


def melody_cowbell_main(bars: int = 4) -> np.ndarray:
    """Catchy, driving F natural minor drift phonk cowbell lead hook."""
    total_samples = SAMPLES_PER_BAR * bars
    buf = make_stereo_buffer(total_samples)

    # (bar_in_4, step16, note_name, step_len, vel)
    hook = [
        # Bar 0 (Fm)
        (0, 0, "F4", 1.8, 1.00),
        (0, 2, "Ab4", 1.0, 0.84),
        (0, 3, "C5", 2.5, 0.96),
        (0, 6, "F4", 1.8, 0.90),
        (0, 8, "Ab4", 1.8, 0.92),
        (0, 10, "Bb4", 1.8, 0.88),
        (0, 12, "C5", 1.8, 0.98),
        (0, 14, "Ab4", 1.8, 0.86),
        # Bar 1 (Db -> C)
        (1, 0, "Db5", 2.6, 1.00),
        (1, 3, "C5", 2.4, 0.94),
        (1, 6, "Ab4", 1.8, 0.86),
        (1, 8, "G4", 1.8, 0.90),
        (1, 10, "Ab4", 1.8, 0.88),
        (1, 12, "C5", 1.8, 0.95),
        (1, 14, "Bb4", 1.8, 0.84),
        # Bar 2 (Fm push upward)
        (2, 0, "F4", 1.8, 1.00),
        (2, 2, "Ab4", 1.0, 0.84),
        (2, 3, "C5", 2.5, 0.96),
        (2, 6, "Eb5", 1.8, 0.98),
        (2, 8, "Db5", 1.8, 0.94),
        (2, 10, "C5", 1.8, 0.92),
        (2, 12, "Ab4", 1.8, 0.90),
        (2, 14, "F4", 1.8, 0.85),
        # Bar 3 (Driving F minor turnaround)
        (3, 0, "G4", 2.4, 0.92),
        (3, 3, "Bb4", 2.4, 0.94),
        (3, 6, "C5", 1.8, 0.96),
        (3, 8, "Db5", 1.8, 0.98),
        (3, 10, "C5", 1.8, 0.92),
        (3, 12, "Bb4", 1.8, 0.90),
        (3, 14, "Ab4", 1.0, 0.86),
        (3, 15, "G4", 1.0, 0.84),
    ]

    note_cache: dict[tuple[str, float], np.ndarray] = {}
    for bar_idx in range(bars):
        p_bar = bar_idx % 4
        bar_off = bar_idx * SAMPLES_PER_BAR
        for idx, (ev_bar, st, note_name, st_len, vel) in enumerate(hook):
            if ev_bar != p_bar:
                continue
            cache_key = (note_name, st_len)
            if cache_key not in note_cache:
                dur = max(0.14, _step_duration_s(st_len, 16))
                note_cache[cache_key] = synth_cowbell(_freq(note_name), duration=dur, drive=1.9)
            pan = -0.14 if idx % 2 == 0 else 0.14
            mix_into(buf, note_cache[cache_key], bar_off + step_to_sample(st, 16), gain=vel, pan=pan)

    # Subtle dotted-16th / 8th stereo ping-pong space
    return ping_pong_delay(
        buf,
        delay_samples=step_to_sample(3, 16),
        feedback=0.26,
        mix=0.20,
        damp_hz=3200.0,
    )


def melody_cowbell_high(bars: int = 4) -> np.ndarray:
    """Octave-up cowbell variation with rhythmic counter-notes for Switch-Up & Climax."""
    total_samples = SAMPLES_PER_BAR * bars
    buf = make_stereo_buffer(total_samples)

    # High octave lead + rhythmic lower counter-notes
    high_notes = [
        # Bar 0
        (0, 0, "F5", 1.8, 0.96, -0.20),
        (0, 2, "Ab5", 1.2, 0.84, 0.22),
        (0, 3, "C6", 2.4, 0.94, -0.18),
        (0, 5, "C5", 1.2, 0.58, 0.34),
        (0, 6, "F5", 1.8, 0.88, -0.15),
        (0, 8, "Ab5", 1.8, 0.92, 0.20),
        (0, 10, "Bb5", 1.8, 0.90, -0.22),
        (0, 12, "C6", 1.8, 0.98, 0.18),
        (0, 14, "Ab5", 1.8, 0.86, -0.20),
        # Bar 1
        (1, 0, "Db5", 2.4, 0.96, 0.18),
        (1, 3, "C5", 2.2, 0.90, -0.18),
        (1, 5, "F5", 1.2, 0.62, -0.35),
        (1, 6, "Ab5", 1.8, 0.90, 0.22),
        (1, 8, "G5", 1.8, 0.92, -0.20),
        (1, 10, "Ab5", 1.8, 0.88, 0.20),
        (1, 12, "C6", 1.8, 0.95, -0.22),
        (1, 14, "Bb5", 1.8, 0.86, 0.24),
        # Bar 2
        (2, 0, "F5", 1.8, 0.98, -0.18),
        (2, 2, "Ab5", 1.2, 0.85, 0.22),
        (2, 3, "C6", 2.4, 0.96, -0.20),
        (2, 6, "Eb5", 1.8, 0.90, 0.28),
        (2, 8, "Db5", 1.8, 0.92, -0.26),
        (2, 10, "C5", 1.8, 0.88, 0.24),
        (2, 12, "Ab5", 1.8, 0.94, -0.20),
        (2, 14, "F5", 1.8, 0.86, 0.18),
        # Bar 3
        (3, 0, "G5", 2.2, 0.92, 0.20),
        (3, 3, "Bb5", 2.2, 0.94, -0.20),
        (3, 6, "C6", 1.8, 0.98, 0.22),
        (3, 8, "Db5", 1.6, 0.72, -0.34),
        (3, 9, "C6", 1.4, 0.92, 0.26),
        (3, 11, "Bb5", 1.6, 0.90, -0.22),
        (3, 13, "Ab5", 1.4, 0.88, 0.20),
        (3, 15, "G5", 1.2, 0.85, -0.18),
    ]

    note_cache: dict[tuple[str, float], np.ndarray] = {}
    for bar_idx in range(bars):
        p_bar = bar_idx % 4
        bar_off = bar_idx * SAMPLES_PER_BAR
        for ev_bar, st, note_name, st_len, vel, pan in high_notes:
            if ev_bar != p_bar:
                continue
            cache_key = (note_name, st_len)
            if cache_key not in note_cache:
                dur = max(0.13, _step_duration_s(st_len, 16))
                note_cache[cache_key] = synth_cowbell(_freq(note_name), duration=dur, drive=2.0)
            mix_into(buf, note_cache[cache_key], bar_off + step_to_sample(st, 16), gain=vel, pan=pan)

    return ping_pong_delay(
        buf,
        delay_samples=step_to_sample(3, 16),
        feedback=0.34,
        mix=0.28,
        damp_hz=4200.0,
    )


def melody_breakdown_arp(bars: int = 4) -> np.ndarray:
    """Atmospheric melodic F natural minor arpeggio for breakdowns and climax layering."""
    total_samples = SAMPLES_PER_BAR * bars
    buf = make_stereo_buffer(total_samples)

    # Lush 4-bar progression: Fm9 -> DbMaj7 -> Bbm7 -> Eb/C
    chords = (
        ("F3", "Ab3", "C4", "Eb4", "G4", "Eb4", "C4", "Ab3"),
        ("Db3", "F3", "Ab3", "C4", "F4", "C4", "Ab3", "F3"),
        ("Bb2", "Db3", "F3", "Ab3", "C4", "Ab3", "F3", "Db3"),
        ("Eb3", "G3", "Bb3", "Eb4", "C4", "Bb3", "G3", "Eb3"),
    )

    note_dur = _step_duration_s(2.4, 16)
    arp_cache: dict[str, np.ndarray] = {}

    for bar_idx in range(bars):
        chord = chords[bar_idx % len(chords)]
        bar_off = bar_idx * SAMPLES_PER_BAR
        for idx, note_name in enumerate(chord):
            if note_name not in arp_cache:
                arp_cache[note_name] = synth_pad_arp(_freq(note_name), duration=note_dur)
            step16 = idx * 2
            vel = 0.85 if idx in (0, 4) else 0.68
            mix_into(buf, arp_cache[note_name], bar_off + step_to_sample(step16, 16), gain=vel)

    return ping_pong_delay(
        buf,
        delay_samples=step_to_sample(3, 16),
        feedback=0.46,
        mix=0.38,
        damp_hz=2800.0,
    )
