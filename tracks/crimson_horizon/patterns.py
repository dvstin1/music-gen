# SPDX-License-Identifier: CC-BY-SA-4.0
# Copyright 2026 Dustin Massop
"""Crimson Horizon patterns: groovebox Big Beat breakbeats, acid/reese bass & anthem hooks."""

from __future__ import annotations

import numpy as np

from groovebox import StepEvent, render_step_sequence
from synth import (
    bandpass_filter,
    effect_stereo_chorus,
    highpass_filter,
    lowpass_filter,
    lowpass_sweep,
    make_stereo_buffer,
    mix_into,
    soft_clip,
    synth_80s_polysynth,
    synth_agro_reese_bass,
    synth_analog_strings,
    synth_atabaque_tom,
    synth_baile_kick,
    synth_chill_lead,
    synth_gated_snare,
    synth_marimba_xylophone,
    synth_pancadao_snare,
    synth_phonk_hat,
    synth_pluck_counter,
    synth_pwm_bass,
    synth_shaker,
    synth_sub_bass,
)
from tracks.crimson_horizon.config import (
    CHORD_VOICINGS_A,
    CHORD_VOICINGS_B,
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
# 1. Big Beat Breakbeat Drums & Probability Ratchet Fills (`groovebox.py`)
# ---------------------------------------------------------------------------


def drums_breakbeat_loop(
    bars: int = 4,
    climax: bool = False,
    seed: int = 7101,
) -> np.ndarray:
    """Heavy chest-thumping Big Beat breakbeat using humanize_grid, prob ghosts & ratchets."""
    kick = synth_baile_kick(duration=0.30, drive=2.45 if climax else 2.15, seed=seed)
    snare_gate = synth_gated_snare(duration=0.26, body_hz=192.0, gate_ms=165.0, seed=seed + 1)
    snare_punch = synth_pancadao_snare(duration=0.20, drive=2.0, seed=seed + 2)
    ghost_sn = synth_pancadao_snare(duration=0.11, drive=1.5, seed=seed + 3)
    hat_c = synth_phonk_hat(duration=0.062, open_hat=False, seed=seed + 4)
    hat_o = synth_phonk_hat(duration=0.22, open_hat=True, seed=seed + 5)
    shaker = synth_shaker(duration=0.06, velocity=0.85, seed=seed + 6)

    # Classic Big Beat breakbeat: slamming 1, syncopated 2-and/3-and kick, massive 2 & 4 snare
    events: list[StepEvent] = []
    for b_idx in range(4):
        off = b_idx * 16
        # Heavy breakbeat kick pattern with 4-bar momentum variation
        kick_steps = (0, 6, 10) if b_idx % 2 == 0 else (0, 3, 10, 14)
        for st in kick_steps:
            events.append(StepEvent(off + st, kick, velocity=1.00 if st in (0, 10) else 0.86))

        # Massive layered Big Beat snare on beats 2 & 4
        for st in (4, 12):
            events.append(StepEvent(off + st, snare_gate, velocity=0.82))
            events.append(StepEvent(off + st, snare_punch, velocity=0.72))

        # Step-probability ghost snares giving living breakbeat swagger
        events.append(StepEvent(off + 7, ghost_sn, velocity=0.44, prob=0.72, pan=-0.16))
        events.append(StepEvent(off + 9, ghost_sn, velocity=0.48, prob=0.68, pan=0.14))
        events.append(StepEvent(off + 15, ghost_sn, velocity=0.52, prob=0.78, ratchet=2, pan=-0.12))

        # Driving breakbeat hats + velocity-decayed ratchets on phrase accents
        for st in range(16):
            if st in (2, 10) and b_idx % 2 == 0:
                events.append(StepEvent(off + st, hat_o, velocity=0.58, pan=0.22))
            elif st == 14 and b_idx in (1, 3):
                r_cnt = 4 if climax else 3
                events.append(StepEvent(off + st, hat_c, velocity=0.74, ratchet=r_cnt, pan=0.24))
            else:
                vel = 0.72 if st % 2 == 0 else 0.44
                pan = -0.18 if st % 4 < 2 else 0.18
                events.append(StepEvent(off + st, hat_c, velocity=vel, pan=pan))

        # Syncopated breakbeat shaker pocket
        for st in (1, 5, 9, 13):
            events.append(StepEvent(off + st, shaker, velocity=0.50, prob=0.85, pan=0.30 if st % 4 == 1 else -0.30))

    raw = render_step_sequence(
        events,
        samples_per_bar=SAMPLES_PER_BAR,
        bars=bars,
        swing=0.55,
        jitter_ms=3.2,
        seed=seed + 100,
    )
    return soft_clip(raw, drive=1.18)


def perc_fills_groove(
    bars: int = 4,
    intensity: float = 0.7,
    seed: int = 7201,
) -> np.ndarray:
    """Big Beat tom/break percussion fills with probability-driven snare ratchets."""
    tom_lo = synth_atabaque_tom(pitch_hz=108.0, duration=0.24, drive=1.75, seed=seed)
    tom_mid = synth_atabaque_tom(pitch_hz=162.0, duration=0.20, drive=1.70, seed=seed + 1)
    snare = synth_pancadao_snare(duration=0.18, drive=2.1, seed=seed + 2)
    hat_c = synth_phonk_hat(duration=0.055, open_hat=False, seed=seed + 3)

    events: list[StepEvent] = []
    p_scale = float(np.clip(intensity, 0.25, 1.0))
    for b_idx in range(4):
        off = b_idx * 16
        events.append(StepEvent(off + 3, tom_mid, velocity=0.66, prob=0.65 * p_scale, pan=-0.28))
        events.append(StepEvent(off + 11, tom_lo, velocity=0.72, prob=0.75 * p_scale, pan=0.26))
        if b_idx == 3:
            # 4-bar breakbeat turnaround ratchet cascade
            events.append(StepEvent(off + 12, snare, velocity=0.82, prob=0.90, ratchet=2, pan=-0.16))
            events.append(StepEvent(off + 13, tom_mid, velocity=0.80, prob=0.85, pan=0.24))
            events.append(StepEvent(off + 14, snare, velocity=0.88, prob=0.95, ratchet=3, pan=-0.20))
            events.append(StepEvent(off + 15, tom_lo, velocity=0.94, prob=1.00, pan=0.0))
        else:
            events.append(StepEvent(off + 14, hat_c, velocity=0.64, prob=0.60 * p_scale, ratchet=2, pan=0.32))

    return render_step_sequence(
        events,
        samples_per_bar=SAMPLES_PER_BAR,
        bars=bars,
        swing=0.54,
        jitter_ms=2.6,
        seed=seed + 50,
    )


def perc_relentless_build_16bars(seed: int = 7301) -> np.ndarray:
    """16-bar escalating snare-ratchet & breakbeat tension build (Bars 73-88)."""
    snare = synth_pancadao_snare(duration=0.18, drive=2.2, seed=seed)
    tom_lo = synth_atabaque_tom(pitch_hz=110.0, duration=0.22, drive=1.8, seed=seed + 1)
    hat_c = synth_phonk_hat(duration=0.048, open_hat=False, seed=seed + 2)

    events: list[StepEvent] = []
    for bar_idx in range(16):
        off = bar_idx * 16
        progress = bar_idx / 15.0
        # Escalating probability-driven snare ratchets: quarter -> 8th -> 16th -> 32nd bursts!
        if bar_idx < 8:
            steps = (4, 12)
            ratchet = 1 if bar_idx < 4 else 2
            prob = 0.65 + 0.30 * (bar_idx / 7.0)
        elif bar_idx < 12:
            steps = (0, 4, 8, 12)
            ratchet = 2
            prob = 0.82 + 0.15 * ((bar_idx - 8) / 3.0)
        elif bar_idx < 15:
            steps = (0, 2, 4, 6, 8, 10, 12, 14)
            ratchet = 2 if bar_idx < 14 else 3
            prob = 0.92
        else:
            # Final bar (Bar 88): furious 16th/32nd ratchet climb then beat-4 breath before climax!
            steps = (0, 2, 4, 6, 8, 10)
            ratchet = 4
            prob = 1.0

        vel = 0.52 + 0.48 * progress
        for idx, st in enumerate(steps):
            pan = -0.22 if idx % 2 == 0 else 0.22
            events.append(StepEvent(off + st, snare, velocity=vel, prob=prob, ratchet=ratchet, pan=pan))
        if bar_idx < 15:
            events.append(StepEvent(off + 14, tom_lo, velocity=0.65 + 0.25 * progress, prob=0.75, pan=0.0))
            for h_st in range(0, 16, 2):
                events.append(StepEvent(off + h_st, hat_c, velocity=0.45 + 0.30 * progress, prob=0.80))

    raw = render_step_sequence(
        events,
        samples_per_bar=SAMPLES_PER_BAR,
        bars=16,
        swing=0.52,
        jitter_ms=1.8,
        seed=seed + 77,
    )
    # Add rising filtered stereo noise riser across the final 8 bars
    n_tot = raw.shape[0]
    n_half = n_tot // 2
    rng = np.random.default_rng(seed + 99)
    noise = rng.standard_normal((n_half, 2)).astype(np.float32)
    swept = lowpass_sweep(noise, start_hz=320.0, end_hz=9200.0, order=3, sample_rate=SAMPLE_RATE)
    swept = highpass_filter(swept, 280.0, order=2, sample_rate=SAMPLE_RATE)
    env = (np.linspace(0.0, 1.0, n_half, dtype=np.float32) ** 2.2)[:, np.newaxis]
    raw[n_half:] += swept * env * np.float32(0.20)
    return raw


def perc_storm_reentry_10bars(seed: int = 7281) -> np.ndarray:
    """10-bar Eye-of-the-Storm re-entry (Bars 63-72): 16th hats Bar 63+, snare Bars 71-72."""
    hat_c = synth_phonk_hat(duration=0.058, open_hat=False, seed=seed)
    hat_o = synth_phonk_hat(duration=0.20, open_hat=True, seed=seed + 1)
    shaker = synth_shaker(duration=0.055, velocity=0.80, seed=seed + 2)
    snare_gate = synth_gated_snare(duration=0.24, body_hz=195.0, gate_ms=155.0, seed=seed + 3)
    snare_punch = synth_pancadao_snare(duration=0.19, drive=2.05, seed=seed + 4)
    ghost_sn = synth_pancadao_snare(duration=0.11, drive=1.55, seed=seed + 5)

    events: list[StepEvent] = []
    for bar_idx in range(10):
        off = bar_idx * 16
        # Smooth energy rise across Bars 63-70, locking into snare bars 71-72
        prog = bar_idx / 9.0
        hat_scale = 0.58 + 0.40 * prog

        # Crisp driving 16th-note hi-hat groove with velocity accents & probability ghost hits
        for st in range(16):
            if st in (2, 10) and bar_idx % 2 == 1 and bar_idx < 9:
                events.append(StepEvent(off + st, hat_o, velocity=0.52 * hat_scale, pan=0.22))
            else:
                is_strong = st % 2 == 0
                vel = (0.76 if is_strong else 0.44) * hat_scale
                prob = 1.0 if is_strong else (0.72 + 0.22 * prog)
                pan = -0.18 if st % 4 < 2 else 0.18
                events.append(StepEvent(off + st, hat_c, velocity=vel, prob=prob, pan=pan))
            if st in (1, 5, 9, 13):
                events.append(
                    StepEvent(
                        off + st,
                        shaker,
                        velocity=0.42 * hat_scale,
                        prob=0.70,
                        pan=0.28 if st % 4 == 1 else -0.28,
                    )
                )

        # Bar 71 (bar_idx == 8): tight Big Beat snare backbeat locks in before final fill
        if bar_idx == 8:
            for st in (4, 12):
                events.append(StepEvent(off + st, snare_gate, velocity=0.84))
                events.append(StepEvent(off + st, snare_punch, velocity=0.76))
            events.append(StepEvent(off + 15, ghost_sn, velocity=0.52, prob=0.85, pan=-0.12))

        # Bar 72 (bar_idx == 9): rising snare fill launching into Bar 72 effect_tape_stop!
        if bar_idx == 9:
            for idx, (st, vel, ratch) in enumerate(
                ((0, 0.70, 1), (2, 0.76, 1), (4, 0.84, 1), (6, 0.90, 2), (8, 0.98, 2), (10, 1.00, 3))
            ):
                pan = -0.16 if idx % 2 == 0 else 0.16
                events.append(StepEvent(off + st, snare_punch, velocity=vel, ratchet=ratch, pan=pan))
            events.append(StepEvent(off + 4, snare_gate, velocity=0.80))
            events.append(StepEvent(off + 8, snare_gate, velocity=0.92))

    return render_step_sequence(
        events,
        samples_per_bar=SAMPLES_PER_BAR,
        bars=10,
        swing=0.55,
        jitter_ms=2.4,
        seed=seed + 44,
    )


# ---------------------------------------------------------------------------
# 2. Dual-Band Big Beat Bass (`sub_bass` < 115 Hz + `acid_reese_bass`)
# ---------------------------------------------------------------------------


def sub_bass_loop(bars: int = 4, prog: str = "a") -> np.ndarray:
    """Clean mono < 115 Hz sub-bass fundamental locked to Fm9 -> Dbmaj7 -> Abmaj7 -> Eb6/Csus4."""
    buf = make_stereo_buffer(SAMPLES_PER_BAR * bars)
    roots = ("F1", "Db1", "Ab1", "C2") if prog == "b" else ("F1", "Db1", "Ab1", "Eb1")
    cache: dict[tuple[str, float], np.ndarray] = {}

    for bar_idx in range(bars):
        root = roots[bar_idx % 4]
        bar_off = bar_idx * SAMPLES_PER_BAR
        # Driving Big Beat sub pulse locking cleanly to kick hits (0, 6, 10)
        for st, st_len, gain in ((0, 5.8, 1.00), (6, 3.8, 0.94), (10, 5.6, 0.98)):
            key = (root, st_len)
            if key not in cache:
                cache[key] = synth_sub_bass(
                    freq_of(root),
                    duration=step_duration_s(st_len),
                    attack_s=0.004,
                    punch_start_hz=92.0,
                    punch_ms=22.0,
                )
            mix_into(buf, cache[key], bar_off + step_to_sample(st), gain=gain, pan=0.0)

    mono = 0.5 * (buf[:, 0] + buf[:, 1])
    clean = lowpass_filter(mono, cutoff_hz=115.0, order=4, sample_rate=SAMPLE_RATE)
    peak = float(np.max(np.abs(clean)))
    if peak > 1e-5:
        clean = (clean * np.float32(0.80 / peak)).astype(np.float32)
    return np.column_stack((clean, clean)).astype(np.float32)


def acid_reese_bass_loop(bars: int = 4, prog: str = "a", aggressive: bool = False) -> np.ndarray:
    """Growling, wide distorted acid/reese mid-bass (>120 Hz) driving bus_soft_clip."""
    total_n = SAMPLES_PER_BAR * bars
    roots = ("F1", "Db1", "Ab1", "C2") if prog == "b" else ("F1", "Db1", "Ab1", "Eb1")
    acid_notes = ("F2", "Db2", "Ab2", "C3") if prog == "b" else ("F2", "Db2", "Ab2", "Eb2")

    # 1) Wide stereo growling Reese bed
    reese_events: list[tuple[int, int, float]] = []
    for bar_idx in range(bars):
        b0 = bar_idx * SAMPLES_PER_BAR
        r_hz = freq_of(roots[bar_idx % 4])
        reese_events.append((b0, b0 + step_to_sample(6), r_hz))
        reese_events.append((b0 + step_to_sample(6), b0 + step_to_sample(10), r_hz))
        reese_events.append((b0 + step_to_sample(10), b0 + SAMPLES_PER_BAR - 220, r_hz))
    reese = synth_agro_reese_bass(
        reese_events,
        total_samples=total_n,
        drive=4.4 if aggressive else 3.4,
        glide_ms=24.0,
    )

    # 2) Resonant acid PWM squelch accents on Big Beat offbeats
    acid_buf = make_stereo_buffer(total_n)
    cutoff = 1350.0 if aggressive else 980.0
    for bar_idx in range(bars):
        b0 = bar_idx * SAMPLES_PER_BAR
        a_hz = freq_of(acid_notes[bar_idx % 4])
        a_oct = a_hz * 2.0
        for st, f_hz, st_len, pan in (
            (0, a_hz, 2.5, -0.22),
            (6, a_hz, 2.2, 0.24),
            (10, a_oct, 1.8, -0.28),
            (14, a_hz, 1.6, 0.26),
        ):
            hit = synth_pwm_bass(
                f_hz,
                duration=step_duration_s(st_len),
                cutoff_hz=cutoff,
                resonance=0.58 if aggressive else 0.48,
                pulse_width=0.28,
            )
            mix_into(acid_buf, hit, b0 + step_to_sample(st), gain=0.68, pan=pan)

    combined = reese * np.float32(0.72) + acid_buf * np.float32(0.62)
    # Carve cleanly above 120 Hz so mono sub_bass carries the sub foundation spotless
    carved = highpass_filter(combined, cutoff_hz=120.0, order=3, sample_rate=SAMPLE_RATE)
    carved = lowpass_filter(carved, cutoff_hz=2600.0, order=2, sample_rate=SAMPLE_RATE)
    peak = float(np.max(np.abs(carved)))
    if peak > 1e-5:
        carved = (carved * np.float32(0.78 / peak)).astype(np.float32)
    return carved


# ---------------------------------------------------------------------------
# 3. Emotional Melodic Layers (Strictly HarmonyTrack-Locked!)
# ---------------------------------------------------------------------------


def string_anthem_loop(bars: int = 4, prog: str = "a") -> np.ndarray:
    """Sweeping, emotional analog string ensemble carrying minor-9th anthem chords."""
    buf = make_stereo_buffer(SAMPLES_PER_BAR * bars)
    chords = CHORD_VOICINGS_B if prog == "b" else CHORD_VOICINGS_A
    cache: dict[str, np.ndarray] = {}
    dur_s = (SAMPLES_PER_BAR * 1.02) / float(SAMPLE_RATE)

    for bar_idx in range(bars):
        name, notes = chords[bar_idx % 4]
        if name not in cache:
            freqs = [freq_of(n) for n in notes]
            cache[name] = synth_analog_strings(freqs, duration=dur_s, cutoff_hz=2350.0)
        mix_into(buf, cache[name], bar_idx * SAMPLES_PER_BAR, gain=0.88)

    return highpass_filter(buf, cutoff_hz=185.0, order=2, sample_rate=SAMPLE_RATE)


# Bold, expressive 8-bar Big Beat anthem hook locked to HarmonyTrack:
# - Bars 0-1: Syncopated Call with expressive 5th/m3 leaps + punchy beats 3-4 pause on Bar 1
# - Bars 2-3: Contrasting rhythmic answer with double-hit 4th leap & 5th drop
# - Bars 4-5: Unmistakable Call repeat lifting upward via Ab5 launchpad
# - Bars 6-7: Soaring sustained high-register C6 climax on Bar 7 -> clean resolution on Bar 8
# Tuple: (bar_in_8, step16, note_name, step_len, velocity)
ANTHEM_HOOK_8BAR: tuple[tuple[int, int, str, float, float], ...] = (
    # Bar 0 (Fm9 — Call 1: bold syncopated 5th + m3 + 5th leap)
    (0, 0, "F4", 1.5, 1.00),
    (0, 3, "C5", 1.8, 1.00),
    (0, 6, "Eb5", 1.6, 0.98),
    (0, 8, "C5", 1.4, 0.94),
    (0, 10, "G5", 2.6, 1.00),
    # Bar 1 (Dbmaj7 — Call 2: singing landing + punchy beats 3-4 rhythmic pause)
    (1, 0, "F5", 2.8, 1.00),
    (1, 4, "C5", 2.0, 0.94),
    (1, 6, "Ab4", 2.8, 0.92),
    # Bar 2 (Abmaj7 — Contrasting Answer 1: syncopated double-hit + soaring 4th leap)
    (2, 0, "Eb5", 1.6, 0.98),
    (2, 2, "Eb5", 1.0, 0.90),
    (2, 3, "Ab5", 2.6, 1.00),
    (2, 6, "G5", 2.0, 0.98),
    (2, 10, "Eb5", 2.2, 0.94),
    # Bar 3 (Eb6 / Csus4 — Contrasting Answer 2: expressive 5th drop + pickup)
    (3, 0, "G5", 2.4, 0.98),
    (3, 3, "C5", 2.2, 0.95),
    (3, 6, "Bb4", 3.2, 0.94),
    (3, 14, "C5", 1.6, 0.92),
    # Bar 4 (Fm9 — Opening Call repeat for instant catchiness)
    (4, 0, "F4", 1.5, 1.00),
    (4, 3, "C5", 1.8, 1.00),
    (4, 6, "Eb5", 1.6, 0.98),
    (4, 8, "C5", 1.4, 0.94),
    (4, 10, "G5", 2.6, 1.00),
    # Bar 5 (Dbmaj7 — Upward tension lift launching into Climax Bar 7)
    (5, 0, "F5", 2.8, 1.00),
    (5, 4, "C5", 2.0, 0.94),
    (5, 6, "F5", 2.6, 0.98),
    (5, 12, "Ab5", 3.2, 1.00),
    # Bar 6 (Abmaj7 — Bar 7 Passionate High-Register Sustained Climax!)
    (6, 0, "C6", 6.8, 1.04),
    (6, 8, "Ab5", 2.6, 0.98),
    (6, 11, "G5", 2.2, 0.96),
    (6, 14, "Eb5", 1.8, 0.94),
    # Bar 7 (Eb6 / Csus4 — Bar 8 Clean Cathartic Resolution + beat-4 breath)
    (7, 0, "G5", 2.4, 1.00),
    (7, 3, "F5", 2.2, 0.96),
    (7, 6, "C5", 4.4, 0.98),
)


def _synth_anthem_brass_note(
    midi_note: int,
    duration_s: float,
    octave_double: bool = False,
) -> np.ndarray:
    """Passionate analog brass/saw lead: synth_80s_polysynth + synth_chill_lead unison stack."""
    f_main = midi_to_freq(midi_note)
    chord_fs = [f_main, f_main * 0.5]
    # Keep high climax C6 sweet when octave-doubling by reinforcing lower octave + fifth warmth
    if octave_double and midi_note <= 81:
        chord_fs.append(f_main * 2.0)

    brass = synth_80s_polysynth(chord_fs, duration=duration_s, velocity=0.94)
    lead = synth_chill_lead(f_main, duration=duration_s, vibrato_hz=5.2, vibrato_depth=0.006)
    n = min(brass.shape[0], lead.shape[0])
    out = brass[:n] * np.float32(0.76) + np.column_stack((lead[:n], lead[:n])) * np.float32(0.54)
    if octave_double:
        hi_f = f_main * 2.0 if midi_note <= 81 else f_main * 0.5
        hi = synth_chill_lead(hi_f, duration=duration_s, vibrato_hz=5.4, vibrato_depth=0.005)
        nh = min(n, hi.shape[0])
        out[:nh] += np.column_stack((hi[:nh], hi[:nh])) * np.float32(0.28)
    cleaned = highpass_filter(out, cutoff_hz=190.0, order=2, sample_rate=SAMPLE_RATE)
    return soft_clip(cleaned, drive=1.35)


def lead_brass_hook_loop(
    bars: int = 8,
    start_bar_global: int = 33,
    octave_double: bool = False,
) -> np.ndarray:
    """Soaring passionate 8-bar analog brass/saw anthem hook locked to HarmonyTrack."""
    buf = make_stereo_buffer(SAMPLES_PER_BAR * bars)
    cache: dict[tuple[int, float, bool], np.ndarray] = {}

    for bar_idx in range(bars):
        p_bar = bar_idx % 8
        global_bar = start_bar_global + bar_idx
        bar_off = bar_idx * SAMPLES_PER_BAR
        for ev_bar, st, note_name, st_len, vel in ANTHEM_HOOK_8BAR:
            if ev_bar != p_bar:
                continue
            snapped = HARMONY_TRACK.snap_to_harmony(
                note_to_midi(note_name), bar=global_bar, mode="chord_or_scale"
            )
            key = (snapped, st_len, octave_double)
            if key not in cache:
                cache[key] = _synth_anthem_brass_note(
                    snapped, step_duration_s(st_len), octave_double=octave_double
                )
            mix_into(buf, cache[key], bar_off + step_to_sample(st), gain=vel)

    chorused = effect_stereo_chorus(buf, rate=0.58, depth_ms=3.2, mix=0.28, sample_rate=SAMPLE_RATE)
    return lowpass_filter(chorused, cutoff_hz=5400.0, order=2, sample_rate=SAMPLE_RATE)


def breakdown_piano_bell_motif(bars: int = 4, start_bar_global: int = 57) -> np.ndarray:
    """Intimate Eye-of-the-Storm piano/bell motif via synth_marimba_xylophone locked to harmony."""
    buf = make_stereo_buffer(SAMPLES_PER_BAR * bars)
    motif = (
        (0, 0, "C5", 0.90, -0.22),
        (0, 4, "G5", 0.96, 0.24),
        (0, 10, "Eb5", 0.86, -0.18),
        (1, 0, "F5", 0.94, 0.22),
        (1, 6, "C5", 0.88, -0.24),
        (1, 12, "Ab4", 0.84, 0.18),
        (2, 0, "Eb5", 0.92, -0.22),
        (2, 4, "Ab5", 0.98, 0.26),
        (2, 10, "G5", 0.90, -0.18),
        (3, 0, "F5", 0.92, 0.20),
        (3, 6, "C5", 0.88, -0.22),
        (3, 12, "G4", 0.84, 0.18),
    )
    cache: dict[int, np.ndarray] = {}
    for bar_idx in range(bars):
        p_bar = bar_idx % 4
        global_bar = start_bar_global + bar_idx
        bar_off = bar_idx * SAMPLES_PER_BAR
        for ev_bar, st, note_name, vel, pan in motif:
            if ev_bar != p_bar:
                continue
            snapped = HARMONY_TRACK.snap_to_harmony(
                note_to_midi(note_name), bar=global_bar, mode="chord"
            )
            if snapped not in cache:
                cache[snapped] = synth_marimba_xylophone(
                    midi_to_freq(snapped), duration=0.62, brightness=0.42
                )
            mix_into(buf, cache[snapped], bar_off + step_to_sample(st), gain=vel, pan=pan)

    return highpass_filter(buf, cutoff_hz=220.0, order=2, sample_rate=SAMPLE_RATE)


def arp_pulse_loop(
    bars: int = 4,
    start_bar_global: int = 17,
    seed: int = 7401,
) -> np.ndarray:
    """Driving 16th-note synth arpeggio strictly snapped via HarmonyTrack.snap_to_harmony()."""
    # Raw contour template (MIDI offsets around F4) snapped per bar to exact chord tones!
    raw_contour = (65, 68, 72, 75, 77, 75, 72, 68, 65, 72, 75, 79, 77, 75, 72, 70)
    note_cache: dict[int, np.ndarray] = {}

    def _arp_voice(midi_note: int, dur_s: float, _vel: float) -> np.ndarray:
        if midi_note not in note_cache:
            note_cache[midi_note] = synth_pluck_counter(
                midi_to_freq(midi_note), duration=max(0.14, dur_s * 1.4), fm_ratio=2.0, fm_index=2.6
            )
        return note_cache[midi_note]

    events: list[StepEvent] = []
    for bar_idx in range(bars):
        global_bar = start_bar_global + bar_idx
        off = bar_idx * 16
        for st, raw_midi in enumerate(raw_contour):
            snapped = HARMONY_TRACK.snap_to_harmony(raw_midi, bar=global_bar, mode="chord")
            pan = -0.34 + 0.68 * ((st % 4) / 3.0)
            vel = 0.90 if st % 4 == 0 else 0.66
            events.append(StepEvent(off + st, snapped, velocity=vel, prob=0.95, pan=pan))

    rendered = render_step_sequence(
        events,
        samples_per_bar=SAMPLES_PER_BAR,
        bars=bars,
        swing=0.52,
        jitter_ms=1.4,
        voice_fn=_arp_voice,
        seed=seed,
    )
    return bandpass_filter(rendered, low_hz=260.0, high_hz=5800.0, order=2, sample_rate=SAMPLE_RATE)
