# SPDX-License-Identifier: CC-BY-SA-4.0
# Copyright 2026 Dustin Massop
"""Reusable 4-bar stereo loops for Sunlit Cruise (112 BPM F Major/Lydian synthwave)."""

from __future__ import annotations

from typing import Optional

import numpy as np

from synth import (
    effect_stereo_chorus,
    make_stereo_buffer,
    mix_into,
    synth_80s_polysynth,
    synth_analog_strings,
    synth_chill_lead,
    synth_gated_snare,
    synth_groovy_mid_bass,
    synth_hihat,
    synth_kick,
    synth_marimba_xylophone,
    synth_pad_arp,
    synth_shaker,
    synth_soft_bell_pluck,
    synth_sub_bass,
    synth_tamborzao_perc,
)
from tracks.sunlit_cruise.config import (
    SAMPLE_RATE,
    SAMPLES_PER_BAR,
    freq_of,
    step_to_sample,
)


def _step_dur(steps: float, steps_per_bar: int = 16) -> float:
    """Convert a step span into exact duration in seconds at 112 BPM."""
    return (steps * SAMPLES_PER_BAR) / float(steps_per_bar * SAMPLE_RATE)


# ---------------------------------------------------------------------------
# Harmonic Progressions in Bright F Major / Lydian
# ---------------------------------------------------------------------------

# Progression A (Sunlit Launch, Verse 1, Relay, Outro): Fmaj9 -> Em7 -> Dm9 -> Bbmaj7
CHORDS_PROG_A: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("Fmaj9", ("F3", "A3", "C4", "E4", "G4")),
    ("Em7", ("E3", "G3", "B3", "D4", "G4")),
    ("Dm9", ("D3", "F3", "A3", "C4", "E4")),
    ("Bbmaj7", ("Bb2", "F3", "A3", "C4", "D4")),
)

# Progression B (Choruses, Knob Twist, Golden Hour Bridge): Fmaj9 -> G6/F -> Am7 -> Bbmaj7
CHORDS_PROG_B: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("Fmaj9", ("F3", "A3", "C4", "E4", "G4")),
    ("G6/F", ("F3", "G3", "B3", "D4", "E4")),
    ("Am7", ("A2", "E3", "G3", "C4", "E4")),
    ("Bbmaj7", ("Bb2", "F3", "A3", "D4", "F4")),
)


def _chords_for_prog(prog: str) -> tuple[tuple[str, tuple[str, ...]], ...]:
    """Select chord progression A or B."""
    return CHORDS_PROG_B if prog == "b" else CHORDS_PROG_A


# ---------------------------------------------------------------------------
# Percussion-Forward Synthwave Drum Kit (Kick, Gated Snare, 16th Hats, Shakers, 80s Toms)
# ---------------------------------------------------------------------------


def _build_drum_kit() -> dict[str, np.ndarray]:
    """Build deterministic 80s synthwave percussion kit voices."""
    return {
        "kick": synth_kick(
            duration=0.29, start_freq=145.0, end_freq=48.0, sweep_ms=38.0, drive=1.9
        ),
        "kick_soft": synth_kick(
            duration=0.21, start_freq=132.0, end_freq=52.0, sweep_ms=32.0, drive=1.5
        ),
        "snare": synth_gated_snare(
            duration=0.28, body_hz=195.0, gate_ms=180.0, seed=1984
        ),
        "snare_tight": synth_gated_snare(
            duration=0.19, body_hz=205.0, gate_ms=125.0, seed=1985
        ),
        "hat_c": synth_hihat(duration=0.044, is_open=False, velocity=0.92, seed=1986),
        "hat_o": synth_hihat(duration=0.20, is_open=True, velocity=0.76, seed=1987),
        "shaker_a": synth_shaker(duration=0.060, velocity=1.00, seed=1988),
        "shaker_b": synth_shaker(duration=0.052, velocity=0.82, seed=1989),
        # Melodic 80s toms tuned to F Major pentatonic (D4, C4, A3, G3, F3, C3)
        "tom_hi": synth_tamborzao_perc(pitch_hz=293.66, duration=0.16, style="tom"),
        "tom_m1": synth_tamborzao_perc(pitch_hz=261.63, duration=0.17, style="tom"),
        "tom_m2": synth_tamborzao_perc(pitch_hz=220.00, duration=0.18, style="tom"),
        "tom_lo": synth_tamborzao_perc(pitch_hz=174.61, duration=0.20, style="tom"),
        "tom_fl": synth_tamborzao_perc(pitch_hz=130.81, duration=0.22, style="tom"),
        "wood_hi": synth_tamborzao_perc(pitch_hz=784.0, duration=0.09, style="wood"),
        "wood_lo": synth_tamborzao_perc(pitch_hz=587.3, duration=0.10, style="wood"),
    }


def _add_16th_hats_and_shakers(
    buf: np.ndarray,
    kit: dict[str, np.ndarray],
    off: int,
    bar_idx: int,
    energetic: bool = False,
    soft: bool = False,
) -> None:
    """Layer crisp driving 16th-note hi-hats and syncopated stereo shakers into a bar."""
    hat_scale = 0.65 if soft else (1.08 if energetic else 0.94)
    shk_scale = 0.85 if soft else (1.05 if energetic else 0.92)
    for st in range(16):
        pos = off + step_to_sample(st, 16)
        open_hit = (st == 14 and (energetic or bar_idx % 2 == 1)) or (
            energetic and st == 6 and bar_idx % 2 == 1
        )
        if open_hit:
            mix_into(buf, kit["hat_o"], pos, gain=0.52 * hat_scale, pan=0.26)
        else:
            vel = 0.68 if st % 4 == 0 else (0.50 if st % 2 == 0 else 0.36)
            pan = -0.22 if st % 2 == 0 else 0.22
            mix_into(buf, kit["hat_c"], pos, gain=vel * hat_scale, pan=pan)

        # Syncopated shakers driving forward on off-beats and upbeat 16ths
        if st in (1, 3, 6, 7, 9, 11, 13, 15):
            shk = kit["shaker_a"] if st in (3, 7, 11, 15) else kit["shaker_b"]
            s_vel = 0.72 if st in (3, 11, 15) else 0.50
            s_pan = -0.34 if st % 4 == 1 else 0.34
            mix_into(buf, shk, pos, gain=s_vel * shk_scale, pan=s_pan)


def drums_cruise_groove(bars: int = 4) -> np.ndarray:
    """Energetic upbeat synthwave beat with punchy kick, gated snare & 4-bar 80s tom fills."""
    buf = make_stereo_buffer(SAMPLES_PER_BAR * bars)
    kit = _build_drum_kit()

    for b_idx in range(bars):
        off = b_idx * SAMPLES_PER_BAR
        # Upbeat driving synthwave kick pattern with playful syncopated bounce
        if b_idx % 2 == 0:
            k_hits = ((0, 1.00), (4, 0.72), (8, 0.96), (10, 0.68), (12, 0.74))
        else:
            k_hits = ((0, 1.00), (4, 0.72), (7, 0.66), (8, 0.96), (12, 0.74), (14, 0.62))

        for st, vel in k_hits:
            snd = kit["kick"] if vel >= 0.85 else kit["kick_soft"]
            mix_into(buf, snd, off + step_to_sample(st, 16), gain=vel, pan=0.0)

        # Iconic 80s gated snare cracking on beats 2 & 4
        mix_into(buf, kit["snare"], off + step_to_sample(4, 16), gain=0.94)
        mix_into(buf, kit["snare"], off + step_to_sample(12, 16), gain=0.98)

        _add_16th_hats_and_shakers(buf, kit, off, b_idx, energetic=False, soft=False)

        # Light melodic woodblock accent on bar 2
        if b_idx % 4 == 1:
            mix_into(buf, kit["wood_hi"], off + step_to_sample(11, 16), gain=0.38, pan=-0.38)
            mix_into(buf, kit["wood_lo"], off + step_to_sample(14, 16), gain=0.34, pan=0.38)

        # Classic melodic 80s descending tom fill at the end of every 4th bar
        if b_idx % 4 == 3:
            fill_hits = (
                (11, "tom_hi", 0.70, -0.45),
                (12, "tom_m1", 0.76, -0.20),
                (13, "tom_m2", 0.80, 0.10),
                (14, "tom_lo", 0.84, 0.35),
                (15, "tom_fl", 0.88, 0.50),
            )
            for st, t_key, vel, pan in fill_hits:
                mix_into(buf, kit[t_key], off + step_to_sample(st, 16), gain=vel, pan=pan)

    return buf


def drums_chorus_drive(bars: int = 4) -> np.ndarray:
    """High-energy chorus synthwave drums with open-hat lifts, snare pushes & rich 80s toms."""
    buf = make_stereo_buffer(SAMPLES_PER_BAR * bars)
    kit = _build_drum_kit()

    for b_idx in range(bars):
        off = b_idx * SAMPLES_PER_BAR
        k_hits = (
            ((0, 1.02), (4, 0.82), (8, 1.00), (10, 0.78), (12, 0.82))
            if b_idx % 2 == 0
            else ((0, 1.02), (3, 0.64), (4, 0.82), (8, 1.00), (11, 0.70), (12, 0.82), (14, 0.72))
        )
        for st, vel in k_hits:
            snd = kit["kick"] if vel >= 0.80 else kit["kick_soft"]
            mix_into(buf, snd, off + step_to_sample(st, 16), gain=vel, pan=0.0)

        mix_into(buf, kit["snare"], off + step_to_sample(4, 16), gain=0.98)
        mix_into(buf, kit["snare"], off + step_to_sample(12, 16), gain=1.02)
        if b_idx % 2 == 1:
            mix_into(buf, kit["snare_tight"], off + step_to_sample(15, 16), gain=0.46)

        _add_16th_hats_and_shakers(buf, kit, off, b_idx, energetic=True, soft=False)

        # Mid-phrase stereo tom bounce on bar 2
        if b_idx % 4 == 1:
            mix_into(buf, kit["tom_hi"], off + step_to_sample(13, 16), gain=0.58, pan=-0.42)
            mix_into(buf, kit["tom_m2"], off + step_to_sample(15, 16), gain=0.64, pan=0.42)

        # Big melodic 80s tom cascade on bar 4
        if b_idx % 4 == 3:
            fill_hits = (
                (9, "tom_hi", 0.64, -0.52),
                (10, "tom_hi", 0.70, -0.40),
                (11, "tom_m1", 0.76, -0.18),
                (13, "tom_m2", 0.82, 0.14),
                (14, "tom_lo", 0.86, 0.36),
                (15, "tom_fl", 0.90, 0.54),
            )
            for st, t_key, vel, pan in fill_hits:
                mix_into(buf, kit[t_key], off + step_to_sample(st, 16), gain=vel, pan=pan)

    return buf


def drums_perc_spotlight(bars: int = 4) -> np.ndarray:
    """Percussion-forward groove with syncopated stereo toms, woodblocks & driving gated snare."""
    buf = make_stereo_buffer(SAMPLES_PER_BAR * bars)
    kit = _build_drum_kit()

    for b_idx in range(bars):
        off = b_idx * SAMPLES_PER_BAR
        k_hits = ((0, 1.00), (6, 0.72), (8, 0.96), (10, 0.76), (14, 0.68))
        for st, vel in k_hits:
            snd = kit["kick"] if vel >= 0.85 else kit["kick_soft"]
            mix_into(buf, snd, off + step_to_sample(st, 16), gain=vel, pan=0.0)

        mix_into(buf, kit["snare"], off + step_to_sample(4, 16), gain=0.96)
        mix_into(buf, kit["snare"], off + step_to_sample(12, 16), gain=1.00)
        if b_idx % 2 == 0:
            mix_into(buf, kit["snare_tight"], off + step_to_sample(9, 16), gain=0.38)

        _add_16th_hats_and_shakers(buf, kit, off, b_idx, energetic=True, soft=False)

        # Melodic tom & woodblock conversation every bar so percussion leads the spotlight
        if b_idx % 4 in (0, 2):
            perc_hits = (
                (2, "wood_hi", 0.44, -0.45),
                (7, "tom_hi", 0.62, -0.36),
                (11, "tom_m2", 0.66, 0.36),
                (15, "wood_lo", 0.48, 0.45),
            )
        elif b_idx % 4 == 1:
            perc_hits = (
                (3, "tom_m1", 0.58, -0.32),
                (6, "wood_hi", 0.46, 0.42),
                (10, "tom_hi", 0.66, -0.40),
                (13, "tom_m2", 0.70, 0.16),
                (15, "tom_lo", 0.74, 0.44),
            )
        else:
            perc_hits = (
                (8, "tom_hi", 0.66, -0.50),
                (10, "tom_m1", 0.72, -0.25),
                (11, "tom_m2", 0.76, 0.00),
                (13, "tom_lo", 0.82, 0.28),
                (14, "tom_lo", 0.80, 0.40),
                (15, "tom_fl", 0.90, 0.54),
            )

        for st, key, vel, pan in perc_hits:
            mix_into(buf, kit[key], off + step_to_sample(st, 16), gain=vel, pan=pan)

    return buf


def drums_bridge_perc(bars: int = 4) -> np.ndarray:
    """Kick-free Golden Hour Bridge percussion: warm shakers, light hats & melodic tom pulses."""
    buf = make_stereo_buffer(SAMPLES_PER_BAR * bars)
    kit = _build_drum_kit()

    for b_idx in range(bars):
        off = b_idx * SAMPLES_PER_BAR
        _add_16th_hats_and_shakers(buf, kit, off, b_idx, energetic=False, soft=True)

        # Gentle melodic tom & woodblock groove (strictly zero kick!)
        bridge_hits = (
            (0, "tom_lo", 0.48, -0.28),
            (3, "wood_hi", 0.34, 0.40),
            (6, "tom_m2", 0.46, 0.24),
            (10, "tom_m1", 0.50, -0.34),
            (14, "wood_lo", 0.36, -0.40),
        )
        for st, key, vel, pan in bridge_hits:
            mix_into(buf, kit[key], off + step_to_sample(st, 16), gain=vel, pan=pan)

        if b_idx % 4 == 3:
            mix_into(buf, kit["tom_hi"], off + step_to_sample(12, 16), gain=0.52, pan=-0.38)
            mix_into(buf, kit["tom_m2"], off + step_to_sample(14, 16), gain=0.56, pan=0.08)
            mix_into(buf, kit["tom_fl"], off + step_to_sample(15, 16), gain=0.60, pan=0.42)

    return buf


def drums_bridge_build(bars: int = 4) -> np.ndarray:
    """Escalating 4-bar gated-snare & cascading 80s tom fill launching back into Chorus 2."""
    buf = make_stereo_buffer(SAMPLES_PER_BAR * bars)
    kit = _build_drum_kit()

    for b_idx in range(bars):
        off = b_idx * SAMPLES_PER_BAR
        _add_16th_hats_and_shakers(buf, kit, off, b_idx, energetic=(b_idx >= 2), soft=False)

        if b_idx == 0:
            # Quarter-note rising gated snare taps + warm floor tom pulse
            for st in (0, 4, 8, 12):
                pos = off + step_to_sample(st, 16)
                mix_into(buf, kit["snare_tight"], pos, gain=0.52 + 0.02 * st)
                mix_into(buf, kit["tom_fl"], pos, gain=0.46, pan=0.0)
        elif b_idx == 1:
            # Eighth-note snare build with stereo tom accents
            for st in range(0, 16, 2):
                pos = off + step_to_sample(st, 16)
                mix_into(buf, kit["snare_tight"], pos, gain=0.56 + 0.02 * st)
            mix_into(buf, kit["tom_m1"], off + step_to_sample(6, 16), gain=0.60, pan=-0.35)
            mix_into(buf, kit["tom_lo"], off + step_to_sample(14, 16), gain=0.68, pan=0.35)
        elif b_idx == 2:
            # Driving 8th-to-16th gated snare push + kick reinforcement
            for st in (0, 4, 8, 12):
                mix_into(buf, kit["kick_soft"], off + step_to_sample(st, 16), gain=0.72, pan=0.0)
            for st in (0, 2, 4, 6, 8, 10, 12, 13, 14, 15):
                pos = off + step_to_sample(st, 16)
                mix_into(buf, kit["snare_tight"], pos, gain=0.64 + 0.018 * st)
        else:
            # Iconic 80s synthwave 16th-note gated snare + descending melodic tom avalanche
            for st in range(0, 8):
                mix_into(buf, kit["snare"], off + step_to_sample(st, 16), gain=0.72 + 0.03 * st)
            cascade = (
                (8, "tom_hi", 0.84, -0.55),
                (9, "tom_hi", 0.86, -0.42),
                (10, "tom_m1", 0.88, -0.22),
                (11, "tom_m1", 0.90, -0.08),
                (12, "tom_m2", 0.92, 0.12),
                (13, "tom_lo", 0.94, 0.30),
                (14, "tom_fl", 0.96, 0.45),
                (15, "tom_fl", 1.00, 0.55),
            )
            for st, t_key, vel, pan in cascade:
                mix_into(buf, kit[t_key], off + step_to_sample(st, 16), gain=vel, pan=pan)
            mix_into(buf, kit["snare"], off + step_to_sample(12, 16), gain=0.92)
            mix_into(buf, kit["snare"], off + step_to_sample(15, 16), gain=0.96)

    return buf


# ---------------------------------------------------------------------------
# Groovy Octave Synthwave Bass (sub_bass + mid_bass -> bus_soft_clip in song.py)
# ---------------------------------------------------------------------------


def sub_bass_octave(bars: int = 4, prog: str = "a") -> np.ndarray:
    """Clean mono sub-bass fundamental (F1-C2) anchoring the rolling synthwave octave groove."""
    buf = make_stereo_buffer(SAMPLES_PER_BAR * bars)

    if prog == "b":
        # Fmaj9 -> G6/F (pedal F1!) -> Am7 -> Bbmaj7 (walkup C2)
        roots = (
            ("F1", "F1", None),
            ("F1", "G1", "A1"),
            ("A1", "A1", None),
            ("Bb1", "C2", None),
        )
    else:
        # Fmaj9 -> Em7 -> Dm9 -> Bbmaj7 (walkup C2)
        roots = (
            ("F1", "F1", None),
            ("E1", "E1", None),
            ("D1", "D1", None),
            ("Bb1", "C2", None),
        )

    cache: dict[tuple[str, Optional[str], float], np.ndarray] = {}
    for b_idx in range(bars):
        root_a, root_b, slide_end = roots[b_idx % 4]
        off = b_idx * SAMPLES_PER_BAR
        # Driving rolling 8th-note sub pulse with clean breath between hits
        pattern = (
            (0, root_a, None, 1.8, 1.00),
            (2, root_a, None, 1.7, 0.88),
            (4, root_a, None, 1.8, 0.96),
            (6, root_a, None, 1.7, 0.88),
            (8, root_a, None, 1.8, 0.98),
            (10, root_a, None, 1.7, 0.90),
            (12, root_b, None, 1.8, 0.96),
            (14, root_b, slide_end, 1.8, 0.92),
        )
        for st, note, s_to, st_len, vel in pattern:
            dur = _step_dur(st_len, 16)
            key = (note, s_to, round(dur, 4))
            if key not in cache:
                sf = freq_of(s_to) if s_to is not None else None
                cache[key] = synth_sub_bass(freq_of(note), duration=dur, slide_to_freq=sf)
            mix_into(buf, cache[key], off + step_to_sample(st, 16), gain=vel, pan=0.0)

    return buf


def mid_bass_octave(bars: int = 4, prog: str = "a", groovy: bool = False) -> np.ndarray:
    """Cheerful rolling 8th/16th-note octave synthwave mid-bass (110-800 Hz)."""
    buf = make_stereo_buffer(SAMPLES_PER_BAR * bars)

    if prog == "b":
        # (low_oct, hi_oct, fifth_accent, turnaround_note)
        bar_notes = (
            ("F2", "F3", "C3", "G2"),
            ("G2", "G3", "D3", "B2"),
            ("A2", "A3", "E3", "G2"),
            ("Bb2", "Bb3", "F3", "C3"),
        )
    else:
        bar_notes = (
            ("F2", "F3", "C3", "E2"),
            ("E2", "E3", "B2", "D2"),
            ("D2", "D3", "A2", "C3"),
            ("Bb2", "Bb3", "F3", "C3"),
        )

    cutoff = 820.0 if groovy else 720.0
    cache: dict[tuple[str, Optional[str], float, float], np.ndarray] = {}

    for b_idx in range(bars):
        lo, hi, fifth, turn = bar_notes[b_idx % 4]
        off = b_idx * SAMPLES_PER_BAR

        # Classic rolling synthwave octave bounce (lo - hi - lo - hi) + cheerful 16th anticipations
        events: list[tuple[int, str, Optional[str], float, float]] = [
            (0, lo, None, 1.6, 0.94),
            (2, hi, None, 1.5, 0.88),
            (4, lo, None, 1.6, 0.92),
            (6, hi, None, 1.4, 0.86),
            (7, fifth, None, 0.9, 0.72),
            (8, lo, None, 1.6, 0.96),
            (10, hi, None, 1.5, 0.90),
            (12, lo, None, 1.5, 0.92),
            (14, turn, hi if groovy else None, 1.6, 0.88),
        ]
        if groovy:
            events.append((11, fifth, None, 0.9, 0.76))
            if b_idx % 2 == 1:
                events.append((3, fifth, None, 0.85, 0.70))

        for st, note, s_to, st_len, vel in events:
            dur = _step_dur(st_len, 16)
            key = (note, s_to, round(dur, 4), cutoff)
            if key not in cache:
                sf = freq_of(s_to) if s_to is not None else None
                cache[key] = synth_groovy_mid_bass(
                    freq_of(note), duration=dur, slide_to_freq=sf, cutoff_hz=cutoff
                )
            mix_into(buf, cache[key], off + step_to_sample(st, 16), gain=vel, pan=0.0)

    return buf


# ---------------------------------------------------------------------------
# Melodic Layer 1: poly_chords (80s Juno Polysynth + Stereo Chorus)
# ---------------------------------------------------------------------------


def poly_chords_loop(bars: int = 4, prog: str = "a", stabs: bool = True) -> np.ndarray:
    """Warm, bright 80s Juno-style polysynth laying down sunlit F Major/Lydian major-9th chords."""
    buf = make_stereo_buffer(SAMPLES_PER_BAR * bars)
    chords = _chords_for_prog(prog)
    cache: dict[tuple[str, float, float], np.ndarray] = {}

    for b_idx in range(bars):
        c_name, notes = chords[b_idx % len(chords)]
        off = b_idx * SAMPLES_PER_BAR

        if stabs:
            # Bright sunlit downbeat bloom + buoyant rhythmic synthwave syncopated pushes
            hits = (
                (0, _step_dur(9.5, 16), 0.90, 0.90),
                (10, _step_dur(3.5, 16), 0.72, 0.56),
                (14, _step_dur(2.2, 16), 0.78, 0.62),
            )
        else:
            hits = ((0, _step_dur(15.6, 16), 0.84, 0.92),)

        for st, dur, vel, gain in hits:
            key = (c_name, round(dur, 3), vel)
            if key not in cache:
                cache[key] = synth_80s_polysynth(
                    [freq_of(n) for n in notes], duration=dur, velocity=vel
                )
            mix_into(buf, cache[key], off + step_to_sample(st, 16), gain=gain)

    return effect_stereo_chorus(buf, rate=0.52, depth_ms=3.2, mix=0.34, sample_rate=SAMPLE_RATE)


# ---------------------------------------------------------------------------
# Melodic Layer 2: arp_runner (Sparkling 16th-Note Synthwave Arpeggiator)
# ---------------------------------------------------------------------------


def arp_runner_loop(bars: int = 4, prog: str = "a", mode: str = "full") -> np.ndarray:
    """Sparkling 16th-note synthwave arpeggiator weaving across F Major / Lydian chord tones."""
    buf = make_stereo_buffer(SAMPLES_PER_BAR * bars)

    if prog == "b":
        arp_sets = (
            ("F4", "A4", "C5", "E5", "G5", "E5", "C5", "A4"),
            ("G4", "B4", "D5", "E5", "G5", "E5", "D5", "B4"),
            ("A4", "C5", "E5", "G5", "A5", "G5", "E5", "C5"),
            ("Bb4", "D5", "F5", "A5", "F5", "D5", "C5", "A4"),
        )
    else:
        arp_sets = (
            ("F4", "A4", "C5", "E5", "G5", "E5", "C5", "A4"),
            ("E4", "G4", "B4", "D5", "G5", "D5", "B4", "G4"),
            ("D4", "F4", "A4", "C5", "E5", "C5", "A4", "F4"),
            ("Bb4", "D5", "F5", "A5", "G5", "F5", "D5", "C5"),
        )

    arp_cache: dict[tuple[str, float], np.ndarray] = {}
    sparkle_cache: dict[str, np.ndarray] = {}
    note_dur = _step_dur(1.35, 16)

    for b_idx in range(bars):
        seq = arp_sets[b_idx % len(arp_sets)]
        off = b_idx * SAMPLES_PER_BAR

        # In "trade" mode, arp takes front seat on bars 0 & 2 and steps back on bars 1 & 3
        if mode == "trade" and b_idx % 2 == 1:
            active_steps = (0, 4, 8, 12)
            bar_gain = 0.48
        else:
            active_steps = tuple(range(16))
            bar_gain = 1.06 if mode == "relay" else 0.92

        for st in active_steps:
            idx = (st + (2 if mode == "relay" and st >= 8 else 0)) % len(seq)
            note = seq[idx]
            key = (note, round(note_dur, 4))
            if key not in arp_cache:
                arp_cache[key] = synth_pad_arp(freq_of(note), duration=note_dur)
            pos = off + step_to_sample(st, 16)
            vel = (0.86 if st % 4 == 0 else (0.72 if st % 2 == 0 else 0.60)) * bar_gain
            pan = -0.38 + 0.76 * ((st % 4) / 3.0)
            mix_into(buf, arp_cache[key], pos, gain=vel, pan=pan)

            # Subtle crystalline bell sparkle on top accented 16ths
            if st in (4, 12) or (mode == "relay" and st in (0, 6, 10, 14)):
                if note not in sparkle_cache:
                    sparkle_cache[note] = synth_soft_bell_pluck(freq_of(note), duration=0.22)
                mix_into(buf, sparkle_cache[note], pos, gain=vel * 0.30, pan=-pan * 0.8)

    return buf


# ---------------------------------------------------------------------------
# Melodic Layer 3: lead_melody (Joyful Singing Lead w/ Portamento)
# ---------------------------------------------------------------------------


def lead_melody_loop(bars: int = 4, variant: str = "verse") -> np.ndarray:
    """Expressive, joyful F Major/Lydian singing lead with portamento & breathing gaps."""
    buf = make_stereo_buffer(SAMPLES_PER_BAR * bars)

    # (bar_in_4, step16, note_name, slide_from_note, step_len, vel)
    if variant == "verse":
        # Cheerful Coastal Cruise hook (Prog A) with clear gaps on Bar 1 & Bar 3 beats 3-4
        phrase: tuple[tuple[int, int, str, Optional[str], float, float], ...] = (
            # Bar 0 (Fmaj9): sunlit rising melody
            (0, 0, "A4", None, 2.8, 0.92),
            (0, 3, "C5", "A4", 2.6, 0.96),
            (0, 6, "E5", None, 3.4, 1.00),
            (0, 10, "D5", "E5", 2.6, 0.94),
            (0, 13, "C5", None, 2.5, 0.90),
            # Bar 1 (Em7): Lydian B4 glow, then steps back on beats 3-4 for bell_counter!
            (1, 0, "B4", "C5", 3.4, 0.96),
            (1, 4, "G4", None, 3.6, 0.88),
            # Bar 2 (Dm9): playful sunlit leap
            (2, 0, "A4", None, 2.6, 0.92),
            (2, 3, "C5", None, 2.6, 0.94),
            (2, 6, "F5", "D5", 3.8, 1.00),
            (2, 11, "E5", None, 2.2, 0.94),
            (2, 14, "D5", None, 2.0, 0.92),
            # Bar 3 (Bbmaj7): warm resolution, then leaves steps 8-15 open for bell_counter!
            (3, 0, "C5", "D5", 3.4, 0.96),
            (3, 4, "A4", None, 3.6, 0.90),
        )
    elif variant in ("chorus", "chorus_octave"):
        # Radiant Horizon Lift / Peak Daylight Chorus hook (Prog B: Fmaj9 -> G6/F -> Am7 -> Bbmaj7)
        phrase = (
            # Bar 0 (Fmaj9): triumphant sunny opening
            (0, 0, "C5", None, 2.8, 0.96),
            (0, 3, "E5", "C5", 2.8, 1.00),
            (0, 6, "G5", "E5", 4.2, 1.02),
            (0, 11, "E5", None, 2.4, 0.94),
            (0, 14, "D5", None, 2.0, 0.92),
            # Bar 1 (G6/F): radiant Lydian B4 -> D5 -> E5 bloom
            (1, 0, "B4", None, 2.8, 0.96),
            (1, 3, "D5", "B4", 2.8, 0.98),
            (1, 6, "E5", None, 4.4, 1.00),
            (1, 12, "D5", "E5", 3.2, 0.92),
            # Bar 2 (Am7): soaring high sunshine peak
            (2, 0, "C5", None, 2.6, 0.96),
            (2, 3, "E5", None, 2.6, 0.98),
            (2, 6, "A5", "G5", 4.4, 1.04),
            (2, 11, "G5", None, 2.4, 0.98),
            (2, 14, "E5", None, 2.0, 0.94),
            # Bar 3 (Bbmaj7): joyful gliding resolution back to F
            (3, 0, "F5", "E5", 3.6, 1.02),
            (3, 4, "D5", None, 3.0, 0.96),
            (3, 8, "C5", "D5", 3.4, 0.94),
            (3, 12, "A4", None, 3.4, 0.90),
        )
    elif variant == "bridge_echo":
        # Dreamy Golden Hour Bridge echoing lead fragments (spacious for ping-pong delay)
        phrase = (
            (0, 2, "E5", "C5", 4.4, 0.88),
            (1, 4, "D5", "B4", 4.8, 0.86),
            (2, 2, "G5", "E5", 4.4, 0.92),
            (3, 4, "F5", "D5", 5.2, 0.88),
        )
    else:  # "relay_solo"
        # Expressive upbeat 4-bar solo showcase for Live-Looper Relay (Prog A)
        phrase = (
            (0, 0, "C5", None, 2.0, 0.96),
            (0, 2, "E5", "C5", 2.2, 1.00),
            (0, 5, "G5", None, 2.8, 1.02),
            (0, 8, "A5", "G5", 3.2, 1.04),
            (0, 12, "G5", None, 3.2, 0.96),
            (1, 0, "E5", "G5", 2.4, 0.96),
            (1, 3, "D5", None, 2.4, 0.94),
            (1, 6, "B4", None, 3.4, 0.98),
            (1, 10, "D5", "B4", 2.8, 0.96),
            (1, 14, "E5", None, 2.0, 0.94),
            (2, 0, "F5", "E5", 3.2, 1.02),
            (2, 4, "E5", None, 2.4, 0.96),
            (2, 7, "C5", None, 2.6, 0.94),
            (2, 10, "A4", None, 2.4, 0.92),
            (2, 13, "C5", "A4", 2.6, 0.96),
            (3, 0, "D5", None, 3.0, 0.98),
            (3, 4, "F5", "D5", 3.4, 1.02),
            (3, 8, "E5", None, 3.0, 0.98),
            (3, 12, "C5", None, 3.4, 0.94),
        )

    add_octave = variant == "chorus_octave"
    for b_idx in range(bars):
        p_bar = b_idx % 4
        off = b_idx * SAMPLES_PER_BAR
        for ev_bar, st, note, slide_from, st_len, vel in phrase:
            if ev_bar != p_bar:
                continue
            dur = _step_dur(st_len, 16)
            f0 = freq_of(note)
            sf = freq_of(slide_from) if slide_from is not None else None
            voice = synth_chill_lead(
                f0, duration=dur, slide_from_freq=sf, vibrato_hz=5.0, vibrato_depth=0.0052
            )
            pos = off + step_to_sample(st, 16)
            mix_into(buf, voice, pos, gain=vel, pan=-0.08 if add_octave else 0.0)

            if add_octave:
                # Silky octave-lifted harmony in Peak Daylight Chorus (Chorus 2)
                hi_voice = synth_chill_lead(
                    f0 * 2.0,
                    duration=dur * 0.94,
                    slide_from_freq=(sf * 2.0 if sf is not None else None),
                    vibrato_hz=5.2,
                    vibrato_depth=0.0042,
                )
                mix_into(buf, hi_voice, pos, gain=vel * 0.34, pan=0.22)

    return buf


# ---------------------------------------------------------------------------
# Melodic Layer 4: bell_counter (Marimba/Xylophone Call-and-Response)
# ---------------------------------------------------------------------------


def bell_counter_loop(bars: int = 4, prog: str = "a", mode: str = "answer") -> np.ndarray:
    """Crisp, playful mallet/bell counter-melody stepping into phrase gaps & relay solos."""
    buf = make_stereo_buffer(SAMPLES_PER_BAR * bars)

    if mode == "answer":
        # Steps brightly into the exact phrase gaps of lead_melody (Bar 1 & Bar 3 beats 3-4)
        events: tuple[tuple[int, int, str, float, float], ...] = (
            # Subtle warm accent on bar 0 end
            (0, 14, "G5", 0.56, 0.36),
            # Bar 1 (Em7): playful answering sparkle while lead rests
            (1, 8, "B5", 0.86, -0.34),
            (1, 10, "G5", 0.82, 0.28),
            (1, 12, "D5", 0.84, -0.26),
            (1, 14, "E5", 0.88, 0.34),
            (1, 15, "G5", 0.76, -0.18),
            # Light rhythmic answer on bar 2
            (2, 13, "A5", 0.58, 0.32),
            # Bar 3 (Bbmaj7): cheerful cascading answer into next phrase
            (3, 8, "F5", 0.86, -0.32),
            (3, 10, "A5", 0.90, 0.32),
            (3, 12, "G5", 0.84, -0.24),
            (3, 13, "F5", 0.82, 0.24),
            (3, 14, "D5", 0.86, -0.30),
            (3, 15, "C5", 0.80, 0.20),
        )
    elif mode == "trade":
        # Trades phrases with arp_runner in Knob Twist 1 (prominent on bars 1 & 3, Prog B)
        events = (
            (0, 6, "G5", 0.62, 0.35),
            (0, 14, "E5", 0.66, -0.35),
            # Bar 1 (G6/F): sparkling Lydian mallet melody
            (1, 0, "B5", 0.92, -0.34),
            (1, 2, "G5", 0.84, 0.28),
            (1, 4, "D5", 0.86, -0.24),
            (1, 6, "E5", 0.90, 0.34),
            (1, 8, "G5", 0.92, -0.30),
            (1, 10, "B5", 0.94, 0.36),
            (1, 12, "A5", 0.86, -0.20),
            (1, 14, "G5", 0.84, 0.26),
            (2, 6, "A5", 0.64, -0.34),
            (2, 14, "E5", 0.66, 0.34),
            # Bar 3 (Bbmaj7): upbeat rhythmic turnaround
            (3, 0, "F5", 0.92, -0.32),
            (3, 2, "A5", 0.90, 0.32),
            (3, 4, "D6", 0.94, -0.28),
            (3, 6, "C6", 0.88, 0.28),
            (3, 8, "A5", 0.86, -0.34),
            (3, 10, "F5", 0.88, 0.24),
            (3, 12, "G5", 0.90, -0.20),
            (3, 14, "A5", 0.92, 0.34),
        )
    elif mode == "bridge":
        # Peaceful golden-hour bell patterns dancing over lush analog strings (Prog B)
        events = (
            (0, 0, "F5", 0.80, -0.36),
            (0, 6, "A5", 0.84, 0.36),
            (0, 10, "C6", 0.82, -0.26),
            (0, 14, "G5", 0.76, 0.30),
            (1, 0, "B5", 0.86, -0.34),
            (1, 6, "D6", 0.84, 0.34),
            (1, 10, "B5", 0.80, -0.24),
            (1, 14, "G5", 0.76, 0.28),
            (2, 0, "A5", 0.82, -0.36),
            (2, 6, "E5", 0.80, 0.36),
            (2, 10, "C6", 0.86, -0.28),
            (2, 14, "A5", 0.78, 0.30),
            (3, 0, "F5", 0.84, -0.34),
            (3, 6, "A5", 0.88, 0.34),
            (3, 10, "D6", 0.86, -0.24),
            (3, 14, "C6", 0.80, 0.28),
        )
    else:  # "relay"
        # Bright solo mallet showcase for Live-Looper Relay (Prog A)
        events = (
            (0, 0, "C5", 0.92, -0.34),
            (0, 2, "E5", 0.88, 0.26),
            (0, 4, "G5", 0.94, -0.28),
            (0, 6, "A5", 0.96, 0.34),
            (0, 8, "C6", 0.98, -0.20),
            (0, 11, "A5", 0.88, 0.28),
            (0, 14, "G5", 0.86, -0.32),
            (1, 0, "B5", 0.96, 0.34),
            (1, 3, "G5", 0.90, -0.30),
            (1, 6, "E5", 0.88, 0.24),
            (1, 8, "D5", 0.86, -0.28),
            (1, 10, "G5", 0.92, 0.32),
            (1, 12, "B5", 0.94, -0.22),
            (1, 14, "A5", 0.88, 0.30),
            (2, 0, "F5", 0.92, -0.34),
            (2, 2, "A5", 0.94, 0.30),
            (2, 4, "C6", 0.96, -0.26),
            (2, 6, "A5", 0.90, 0.28),
            (2, 8, "E5", 0.88, -0.30),
            (2, 11, "F5", 0.92, 0.26),
            (2, 14, "A5", 0.94, -0.22),
            (3, 0, "D6", 0.98, 0.34),
            (3, 3, "C6", 0.92, -0.30),
            (3, 6, "A5", 0.90, 0.26),
            (3, 8, "F5", 0.88, -0.28),
            (3, 10, "G5", 0.92, 0.30),
            (3, 12, "A5", 0.94, -0.24),
            (3, 14, "C6", 0.96, 0.34),
        )

    br = 0.56 if mode in ("relay", "trade") else 0.48
    if prog == "b" and mode == "answer":
        # Subtle lift on bright Chorus 2 accent pass
        br = 0.54

    cache: dict[tuple[str, float], np.ndarray] = {}
    for b_idx in range(bars):
        p_bar = b_idx % 4
        off = b_idx * SAMPLES_PER_BAR
        for ev_bar, st, note, vel, pan in events:
            if ev_bar != p_bar:
                continue
            key = (note, br)
            if key not in cache:
                cache[key] = synth_marimba_xylophone(
                    freq_of(note), duration=0.42, brightness=br
                )
            mix_into(buf, cache[key], off + step_to_sample(st, 16), gain=vel, pan=pan)

    return buf


# ---------------------------------------------------------------------------
# Melodic Layer 5: string_swell (Lush Analog String Ensemble)
# ---------------------------------------------------------------------------


def string_swell_loop(bars: int = 4, prog: str = "b") -> np.ndarray:
    """Lush analog string ensemble swelling smoothly underneath choruses and bridge."""
    buf = make_stereo_buffer(SAMPLES_PER_BAR * bars)
    chords = _chords_for_prog(prog)
    cache: dict[str, np.ndarray] = {}
    hold_dur = _step_dur(16.5, 16)  # gentle legato overlap across bar lines

    for b_idx in range(bars):
        c_name, notes = chords[b_idx % len(chords)]
        # Voiced slightly higher & wider for luminous sunlit string bloom
        upper_notes = tuple(notes[1:]) + (f"{notes[0][:-1]}{int(notes[0][-1]) + 1}",)
        off = b_idx * SAMPLES_PER_BAR
        if c_name not in cache:
            cache[c_name] = synth_analog_strings(
                [freq_of(n) for n in upper_notes], duration=hold_dur, cutoff_hz=2350.0
            )
        mix_into(buf, cache[c_name], off, gain=0.90)

    return buf
