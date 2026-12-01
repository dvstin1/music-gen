# SPDX-License-Identifier: CC-BY-SA-4.0
# Copyright 2026 Dustin Massop
"""Reusable 4-bar stereo loops for Sunlit Cruise (112 BPM F Major / D Minor synthwave)."""

from __future__ import annotations

from typing import Optional

import numpy as np

from synth import (
    effect_stereo_chorus,
    lowpass_filter,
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
# Warm, Grounded F Major / D Minor Relative Chord Progressions
# ---------------------------------------------------------------------------

# Progression A (Launch, Coastal Cruise, Relay, Outro): Fmaj9 -> Am7 -> Dm9 -> Bbmaj7
CHORDS_PROG_A: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("Fmaj9", ("F3", "A3", "C4", "E4", "G4")),
    ("Am7", ("A2", "E3", "G3", "C4", "E4")),
    ("Dm9", ("D3", "F3", "A3", "C4", "E4")),
    ("Bbmaj7", ("Bb2", "F3", "A3", "C4", "D4")),
)

# Progression B (Choruses, Knob Twist, Golden Hour Bridge): Dm9 -> Bbmaj7 -> Fmaj9 -> Csus4
CHORDS_PROG_B: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("Dm9", ("D3", "F3", "A3", "C4", "E4")),
    ("Bbmaj7", ("Bb2", "F3", "A3", "C4", "D4")),
    ("Fmaj9", ("F3", "A3", "C4", "E4", "G4")),
    ("Csus4", ("C3", "F3", "G3", "C4", "D4")),
)


def _chords_for_prog(prog: str) -> tuple[tuple[str, tuple[str, ...]], ...]:
    """Select warm relative progression A or B."""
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
        # Melodic 80s toms tuned to F Major / D Minor (D4, C4, A3, F3, D3)
        "tom_hi": synth_tamborzao_perc(pitch_hz=293.66, duration=0.16, style="tom"),
        "tom_m1": synth_tamborzao_perc(pitch_hz=261.63, duration=0.17, style="tom"),
        "tom_m2": synth_tamborzao_perc(pitch_hz=220.00, duration=0.18, style="tom"),
        "tom_lo": synth_tamborzao_perc(pitch_hz=174.61, duration=0.20, style="tom"),
        "tom_fl": synth_tamborzao_perc(pitch_hz=146.83, duration=0.23, style="tom"),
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
        if b_idx % 2 == 0:
            k_hits = ((0, 1.00), (4, 0.72), (8, 0.96), (10, 0.68), (12, 0.74))
        else:
            k_hits = ((0, 1.00), (4, 0.72), (7, 0.66), (8, 0.96), (12, 0.74), (14, 0.62))

        for st, vel in k_hits:
            snd = kit["kick"] if vel >= 0.85 else kit["kick_soft"]
            mix_into(buf, snd, off + step_to_sample(st, 16), gain=vel, pan=0.0)

        mix_into(buf, kit["snare"], off + step_to_sample(4, 16), gain=0.94)
        mix_into(buf, kit["snare"], off + step_to_sample(12, 16), gain=0.98)

        _add_16th_hats_and_shakers(buf, kit, off, b_idx, energetic=False, soft=False)

        if b_idx % 4 == 1:
            mix_into(buf, kit["wood_hi"], off + step_to_sample(11, 16), gain=0.38, pan=-0.38)
            mix_into(buf, kit["wood_lo"], off + step_to_sample(14, 16), gain=0.34, pan=0.38)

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

        if b_idx % 4 == 1:
            mix_into(buf, kit["tom_hi"], off + step_to_sample(13, 16), gain=0.58, pan=-0.42)
            mix_into(buf, kit["tom_m2"], off + step_to_sample(15, 16), gain=0.64, pan=0.42)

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

        # Gentle steady tom pulse & light wood accents (strictly zero kick!)
        bridge_hits = (
            (0, "tom_lo", 0.48, -0.28),
            (4, "wood_hi", 0.30, 0.36),
            (8, "tom_m2", 0.46, 0.24),
            (12, "wood_lo", 0.32, -0.36),
        )
        for st, key, vel, pan in bridge_hits:
            mix_into(buf, kit[key], off + step_to_sample(st, 16), gain=vel, pan=pan)

        if b_idx % 4 == 3:
            mix_into(buf, kit["tom_hi"], off + step_to_sample(12, 16), gain=0.50, pan=-0.35)
            mix_into(buf, kit["tom_m2"], off + step_to_sample(14, 16), gain=0.54, pan=0.05)
            mix_into(buf, kit["tom_fl"], off + step_to_sample(15, 16), gain=0.58, pan=0.40)

    return buf


def drums_bridge_build(bars: int = 4) -> np.ndarray:
    """Bridge ending build: rising pulse (Bars 93-95) + classic 80s descending tom fill (Bar 96)."""
    buf = make_stereo_buffer(SAMPLES_PER_BAR * bars)
    kit = _build_drum_kit()

    for b_idx in range(bars):
        off = b_idx * SAMPLES_PER_BAR
        # Keep hats/shakers crisp on Bars 93-95, then open space for the pure Bar 96 tom cascade
        if b_idx < 3:
            _add_16th_hats_and_shakers(buf, kit, off, b_idx, energetic=(b_idx == 2), soft=False)

        if b_idx == 0:
            # Bar 93: warm quarter-note floor tom pulse (zero gated-snare clutter)
            for st in (0, 4, 8, 12):
                pos = off + step_to_sample(st, 16)
                mix_into(buf, kit["tom_fl"], pos, gain=0.54 + 0.015 * st, pan=0.0)
        elif b_idx == 1:
            # Bar 94: steady pulse with warm mid/low tom accents
            for st in (0, 4, 8, 12):
                pos = off + step_to_sample(st, 16)
                mix_into(buf, kit["tom_fl"], pos, gain=0.64, pan=-0.12)
                mix_into(buf, kit["kick_soft"], pos, gain=0.56, pan=0.0)
            mix_into(buf, kit["tom_m2"], off + step_to_sample(14, 16), gain=0.62, pan=0.28)
        elif b_idx == 2:
            # Bar 95: driving four-on-the-floor kick build + clean high-tom pickup into Bar 96
            for st in (0, 4, 8, 12):
                mix_into(buf, kit["kick"], off + step_to_sample(st, 16), gain=0.82, pan=0.0)
            mix_into(buf, kit["tom_hi"], off + step_to_sample(14, 16), gain=0.68, pan=-0.46)
            mix_into(buf, kit["tom_hi"], off + step_to_sample(15, 16), gain=0.74, pan=-0.38)
        else:
            # Bar 96: classic 80s descending tom fill across beats 1-4 (high -> mid -> low -> floor)
            mix_into(buf, kit["kick"], off + step_to_sample(0, 16), gain=0.86, pan=0.0)
            descending_toms = (
                # Beat 1: High tom (left)
                (0, "tom_hi", 0.84, -0.56),
                (2, "tom_hi", 0.82, -0.44),
                (3, "tom_hi", 0.86, -0.34),
                # Beat 2: Mid-high tom (center-left)
                (4, "tom_m1", 0.88, -0.22),
                (6, "tom_m1", 0.86, -0.10),
                (7, "tom_m1", 0.90, -0.02),
                # Beat 3: Mid-low tom (center-right)
                (8, "tom_m2", 0.92, 0.12),
                (10, "tom_m2", 0.90, 0.24),
                (11, "tom_m2", 0.94, 0.32),
                # Beat 4: Low tom -> Floor tom landing into Peak Daylight Chorus!
                (12, "tom_lo", 0.96, 0.42),
                (13, "tom_lo", 0.94, 0.48),
                (14, "tom_fl", 0.98, 0.54),
                (15, "tom_fl", 1.02, 0.58),
            )
            for st, t_key, vel, pan in descending_toms:
                mix_into(buf, kit[t_key], off + step_to_sample(st, 16), gain=vel, pan=pan)

    return buf


# ---------------------------------------------------------------------------
# Groovy Octave Synthwave Bass (sub_bass + mid_bass -> bus_soft_clip in song.py)
# ---------------------------------------------------------------------------


def sub_bass_octave(bars: int = 4, prog: str = "a") -> np.ndarray:
    """Clean mono sub-bass fundamental (D1-C2) anchoring the rolling synthwave octave groove."""
    buf = make_stereo_buffer(SAMPLES_PER_BAR * bars)

    if prog == "b":
        # Dm9 -> Bbmaj7 -> Fmaj9 -> Csus4
        roots = (
            ("D1", "D1", None),
            ("Bb1", "Bb1", None),
            ("F1", "F1", None),
            ("C2", "C2", "D1"),
        )
    else:
        # Fmaj9 -> Am7 -> Dm9 -> Bbmaj7 (walkup C2)
        roots = (
            ("F1", "F1", None),
            ("A1", "A1", None),
            ("D1", "D1", None),
            ("Bb1", "C2", None),
        )

    cache: dict[tuple[str, Optional[str], float], np.ndarray] = {}
    for b_idx in range(bars):
        root_a, root_b, slide_end = roots[b_idx % 4]
        off = b_idx * SAMPLES_PER_BAR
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
    """Rolling 8th/16th-note octave synthwave mid-bass locked to F Major / D Minor harmony."""
    buf = make_stereo_buffer(SAMPLES_PER_BAR * bars)

    if prog == "b":
        # Dm9 -> Bbmaj7 -> Fmaj9 -> Csus4: (low_oct, hi_oct, fifth_accent, turnaround)
        bar_notes = (
            ("D2", "D3", "A2", "C3"),
            ("Bb2", "Bb3", "F3", "A2"),
            ("F2", "F3", "C3", "G2"),
            ("C2", "C3", "G2", "C3"),
        )
    else:
        # Fmaj9 -> Am7 -> Dm9 -> Bbmaj7
        bar_notes = (
            ("F2", "F3", "C3", "G2"),
            ("A2", "A3", "E3", "G2"),
            ("D2", "D3", "A2", "C3"),
            ("Bb2", "Bb3", "F3", "C3"),
        )

    cutoff = 800.0 if groovy else 700.0
    cache: dict[tuple[str, Optional[str], float, float], np.ndarray] = {}

    for b_idx in range(bars):
        lo, hi, fifth, turn = bar_notes[b_idx % 4]
        off = b_idx * SAMPLES_PER_BAR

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
# Melodic Layer 1: poly_chords (Smooth Sustained 80s Juno Polysynth Bed)
# ---------------------------------------------------------------------------


def poly_chords_loop(bars: int = 4, prog: str = "a", stabs: bool = False) -> np.ndarray:
    """Warm 80s Juno polysynth holding smooth, sustained harmonic beds underneath the core motif."""
    buf = make_stereo_buffer(SAMPLES_PER_BAR * bars)
    chords = _chords_for_prog(prog)
    cache: dict[tuple[str, float, float], np.ndarray] = {}

    for b_idx in range(bars):
        c_name, notes = chords[b_idx % len(chords)]
        off = b_idx * SAMPLES_PER_BAR

        if stabs:
            # Gentle sustained bar hold + single soft bar-end harmonic push (used in Launch/Outro)
            hits = (
                (0, _step_dur(13.8, 16), 0.84, 0.92),
                (14, _step_dur(2.2, 16), 0.64, 0.48),
            )
        else:
            # Smooth, unbroken full-bar harmonic bed that never competes with lead_melody
            hits = ((0, _step_dur(15.8, 16), 0.82, 0.94),)

        for st, dur, vel, gain in hits:
            key = (c_name, round(dur, 3), vel)
            if key not in cache:
                cache[key] = synth_80s_polysynth(
                    [freq_of(n) for n in notes], duration=dur, velocity=vel
                )
            mix_into(buf, cache[key], off + step_to_sample(st, 16), gain=gain)

    chorused = effect_stereo_chorus(
        buf, rate=0.50, depth_ms=3.2, mix=0.36, sample_rate=SAMPLE_RATE
    )
    return lowpass_filter(chorused, cutoff_hz=3000.0, order=2, sample_rate=SAMPLE_RATE)


# ---------------------------------------------------------------------------
# Melodic Layer 2: arp_runner (Chord-Locked 16th-Note Arpeggiator: Root-5th-Oct-3rd)
# ---------------------------------------------------------------------------


def arp_runner_loop(bars: int = 4, prog: str = "a", mode: str = "full") -> np.ndarray:
    """Strictly chord-locked 16th-note arpeggiator (root-5th-octave-3rd) for clean shimmer."""
    buf = make_stereo_buffer(SAMPLES_PER_BAR * bars)

    if prog == "b":
        # Dm9 -> Bbmaj7 -> Fmaj9 -> Csus4: exact (root, 5th, octave, 3rd/4th)
        arp_sets = (
            ("D4", "A4", "D5", "F4"),
            ("Bb3", "F4", "Bb4", "D5"),
            ("F4", "C5", "F5", "A4"),
            ("C4", "G4", "C5", "F4"),
        )
    else:
        # Fmaj9 -> Am7 -> Dm9 -> Bbmaj7: exact (root, 5th, octave, 3rd)
        arp_sets = (
            ("F4", "C5", "F5", "A4"),
            ("A3", "E4", "A4", "C5"),
            ("D4", "A4", "D5", "F4"),
            ("Bb3", "F4", "Bb4", "D5"),
        )

    arp_cache: dict[tuple[str, float], np.ndarray] = {}
    note_dur = _step_dur(1.25, 16)

    for b_idx in range(bars):
        cell = arp_sets[b_idx % len(arp_sets)]
        off = b_idx * SAMPLES_PER_BAR

        # In "trade" mode, arp leads bars 0 & 2 and breathes quietly on bars 1 & 3
        if mode == "trade" and b_idx % 2 == 1:
            active_steps = (0, 4, 8, 12)
            bar_gain = 0.42
        else:
            active_steps = tuple(range(16))
            bar_gain = 1.00 if mode == "relay" else 0.90

        for st in active_steps:
            note = cell[st % 4]
            key = (note, round(note_dur, 4))
            if key not in arp_cache:
                arp_cache[key] = synth_pad_arp(freq_of(note), duration=note_dur)
            pos = off + step_to_sample(st, 16)
            vel = (0.86 if st % 4 == 0 else (0.72 if st % 2 == 0 else 0.60)) * bar_gain
            pan = -0.34 + 0.68 * ((st % 4) / 3.0)
            mix_into(buf, arp_cache[key], pos, gain=vel, pan=pan)

    return lowpass_filter(buf, cutoff_hz=3100.0, order=2, sample_rate=SAMPLE_RATE)


# ---------------------------------------------------------------------------
# Melodic Layer 3: lead_melody (One Unified, Catchy 4-Bar Core Hook in D4-D5)
# ---------------------------------------------------------------------------

# Unified 4-bar Core Motif A (Prog A: Fmaj9 -> Am7 -> Dm9 -> Bbmaj7)
# Rhythmically grounded call (Bars 1-2) & resolution (Bars 3-4), strictly in warm E4-D5,
# leaving steps 8-15 of Bar 2 & Bar 4 open for bell_counter's 2-3 note answers!
CORE_MOTIF_A: tuple[tuple[int, int, str, Optional[str], float, float], ...] = (
    # Bar 0 (Fmaj9): confident, singable opening call
    (0, 0, "A4", None, 2.8, 0.96),
    (0, 3, "G4", None, 2.2, 0.90),
    (0, 6, "A4", "G4", 3.2, 0.96),
    (0, 10, "C5", "A4", 3.6, 1.00),
    (0, 14, "A4", None, 1.8, 0.92),
    # Bar 1 (Am7): warm stepwise landing, then REST (steps 8-15) for bell_counter answer
    (1, 0, "G4", "A4", 3.8, 0.96),
    (1, 4, "E4", None, 3.8, 0.90),
    # Bar 2 (Dm9): mirroring upward call reaching soulful D5 peak
    (2, 0, "F4", None, 2.8, 0.94),
    (2, 3, "G4", None, 2.2, 0.92),
    (2, 6, "A4", "G4", 3.2, 0.98),
    (2, 10, "D5", "C5", 3.6, 1.02),
    (2, 14, "C5", None, 1.8, 0.94),
    # Bar 3 (Bbmaj7): warm chord-tone resolution, then REST (steps 8-15) for bell_counter answer
    (3, 0, "A4", "C5", 3.8, 0.98),
    (3, 4, "F4", None, 3.8, 0.92),
)

# Unified 4-bar Core Motif B (Prog B: Dm9 -> Bbmaj7 -> Fmaj9 -> Csus4)
# Identical rhythmic silhouette & stepwise DNA adapted to warm mid-register D4-D5!
CORE_MOTIF_B: tuple[tuple[int, int, str, Optional[str], float, float], ...] = (
    # Bar 0 (Dm9): soulful core call
    (0, 0, "A4", None, 2.8, 0.98),
    (0, 3, "G4", None, 2.2, 0.92),
    (0, 6, "A4", "G4", 3.2, 0.98),
    (0, 10, "C5", "A4", 3.6, 1.02),
    (0, 14, "A4", None, 1.8, 0.94),
    # Bar 1 (Bbmaj7): warm D5 crest -> A4 landing, then REST (steps 8-15)
    (1, 0, "D5", "C5", 3.8, 1.02),
    (1, 4, "A4", None, 3.8, 0.94),
    # Bar 2 (Fmaj9): echoing core call on tonic major-9th
    (2, 0, "A4", None, 2.8, 0.98),
    (2, 3, "G4", None, 2.2, 0.92),
    (2, 6, "A4", "G4", 3.2, 0.98),
    (2, 10, "C5", "A4", 3.6, 1.02),
    (2, 14, "A4", None, 1.8, 0.94),
    # Bar 3 (Csus4): grounded warm suspension resolution, then REST (steps 8-15)
    (3, 0, "G4", "A4", 3.8, 0.98),
    (3, 4, "F4", None, 3.8, 0.92),
)

# Warm lower-harmony shadow inside D4-D5 for Peak Daylight Chorus richness (no sugary high octaves)
_CHORUS_WARM_HARMONY: dict[str, str] = {
    "D5": "Bb4",
    "C5": "A4",
    "A4": "F4",
    "G4": "E4",
    "F4": "D4",
}


def lead_melody_loop(bars: int = 4, variant: str = "verse") -> np.ndarray:
    """Unified, rhythmically grounded 4-bar core hook in warm soulful D4-D5 register."""
    buf = make_stereo_buffer(SAMPLES_PER_BAR * bars)

    if variant == "verse":
        phrase = CORE_MOTIF_A
    elif variant in ("chorus", "chorus_warm", "chorus_octave"):
        phrase = CORE_MOTIF_B
    elif variant == "bridge_echo":
        # Sparse, spacious echoes of Core Motif B's exact signature landings
        phrase = (
            (0, 2, "A4", None, 3.4, 0.88),
            (0, 6, "C5", "A4", 4.2, 0.92),
            (1, 0, "D5", "C5", 4.6, 0.90),
            (2, 2, "A4", None, 3.4, 0.88),
            (2, 6, "C5", "A4", 4.2, 0.92),
            (3, 0, "G4", "A4", 4.0, 0.88),
            (3, 4, "F4", None, 4.4, 0.84),
        )
    else:  # "relay_solo"
        # Expressive solo showcase built directly from Core Motif A with connecting pickups
        phrase = (
            *CORE_MOTIF_A,
            (1, 12, "G4", None, 1.8, 0.86),
            (1, 14, "A4", None, 1.8, 0.90),
            (3, 12, "G4", None, 1.8, 0.88),
            (3, 14, "A4", "G4", 1.8, 0.92),
        )

    add_warm_harmony = variant in ("chorus_warm", "chorus_octave")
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
                f0, duration=dur, slide_from_freq=sf, vibrato_hz=4.7, vibrato_depth=0.0046
            )
            pos = off + step_to_sample(st, 16)
            mix_into(buf, voice, pos, gain=vel, pan=-0.06 if add_warm_harmony else 0.0)

            if add_warm_harmony:
                # Soulful warm third/fourth harmony shadow inside D4-D5 (never overly bright!)
                harm_note = _CHORUS_WARM_HARMONY.get(note, "F4")
                h_voice = synth_chill_lead(
                    freq_of(harm_note),
                    duration=dur * 0.96,
                    vibrato_hz=4.5,
                    vibrato_depth=0.0038,
                )
                mix_into(buf, h_voice, pos, gain=vel * 0.46, pan=0.18)

    # Mellow warm low-pass ceiling (~2.75 kHz) keeps choruses & lead rich rather than sugary
    warm_variants = ("chorus", "chorus_warm", "chorus_octave", "bridge_echo")
    cutoff = 2750.0 if variant in warm_variants else 3100.0
    return lowpass_filter(buf, cutoff_hz=cutoff, order=2, sample_rate=SAMPLE_RATE)


# ---------------------------------------------------------------------------
# Melodic Layer 4: bell_counter (Structured 2-3 Note Answers & Bridge Ostinato)
# ---------------------------------------------------------------------------


def bell_counter_loop(bars: int = 4, prog: str = "a", mode: str = "answer") -> np.ndarray:
    """Disciplined mallet counter: crisp 2-3 note rest answers & steady bridge ostinato."""
    buf = make_stereo_buffer(SAMPLES_PER_BAR * bars)

    if mode == "answer":
        # Strictly simple 2- or 3-note rhythmic answering motifs ONLY in Bar 2 & Bar 4 rests!
        if prog == "b":
            # Prog B (Dm9 -> Bbmaj7 -> Fmaj9 -> Csus4)
            events: tuple[tuple[int, int, str, float, float], ...] = (
                # Bar 1 (Bbmaj7) rest: clean 3-note chord-tone lift
                (1, 10, "F4", 0.84, -0.28),
                (1, 12, "A4", 0.88, 0.24),
                (1, 14, "C5", 0.90, -0.18),
                # Bar 3 (Csus4) rest: clean 2-note warm suspension answer
                (3, 10, "G4", 0.86, 0.26),
                (3, 12, "F4", 0.84, -0.22),
            )
        else:
            # Prog A (Fmaj9 -> Am7 -> Dm9 -> Bbmaj7)
            events = (
                # Bar 1 (Am7) rest: clean 3-note lift back into Dm9
                (1, 10, "G4", 0.84, -0.28),
                (1, 12, "A4", 0.88, 0.24),
                (1, 14, "C5", 0.90, -0.18),
                # Bar 3 (Bbmaj7) rest: clean 3-note peaceful resolution to Fmaj9
                (3, 10, "A4", 0.88, 0.26),
                (3, 12, "G4", 0.84, -0.22),
                (3, 14, "F4", 0.86, 0.16),
            )
    elif mode == "bridge":
        # Clean, predictable chord-tone ostinato pulses across Dm9 -> Bbmaj7 -> Fmaj9 -> Csus4
        events = (
            # Bar 0 (Dm9): steady quarter-note D4-A4-F4-A4 pulse
            (0, 0, "D4", 0.78, -0.24),
            (0, 4, "A4", 0.74, 0.24),
            (0, 8, "F4", 0.76, -0.24),
            (0, 12, "A4", 0.74, 0.24),
            # Bar 1 (Bbmaj7): steady Bb4-F4-D5-F4 pulse
            (1, 0, "Bb4", 0.78, -0.24),
            (1, 4, "F4", 0.74, 0.24),
            (1, 8, "D5", 0.78, -0.24),
            (1, 12, "F4", 0.74, 0.24),
            # Bar 2 (Fmaj9): steady F4-C5-A4-C5 pulse
            (2, 0, "F4", 0.78, -0.24),
            (2, 4, "C5", 0.76, 0.24),
            (2, 8, "A4", 0.76, -0.24),
            (2, 12, "C5", 0.74, 0.24),
            # Bar 3 (Csus4): steady G4-C5-F4-C5 pulse
            (3, 0, "G4", 0.78, -0.24),
            (3, 4, "C5", 0.74, 0.24),
            (3, 8, "F4", 0.76, -0.24),
            (3, 12, "C5", 0.74, 0.24),
        )
    elif mode == "trade":
        # Knob Twist 1: echoes the Core Motif rhythm cleanly in bars 1 & 3 while arp leads 0 & 2
        events = (
            (1, 0, "D5", 0.90, -0.26),
            (1, 4, "A4", 0.86, 0.26),
            (1, 10, "F4", 0.82, -0.22),
            (1, 12, "A4", 0.86, 0.22),
            (1, 14, "C5", 0.88, -0.18),
            (3, 0, "G4", 0.90, -0.26),
            (3, 4, "F4", 0.86, 0.26),
            (3, 10, "G4", 0.84, -0.22),
            (3, 12, "F4", 0.82, 0.22),
        )
    else:  # "relay"
        # Live-Looper Relay solo: plays the unified Core Motif A directly on warm marimba!
        events = (
            (0, 0, "A4", 0.92, -0.24),
            (0, 3, "G4", 0.86, 0.22),
            (0, 6, "A4", 0.90, -0.20),
            (0, 10, "C5", 0.94, 0.24),
            (0, 14, "A4", 0.88, -0.18),
            (1, 0, "G4", 0.90, 0.22),
            (1, 4, "E4", 0.86, -0.22),
            (1, 10, "G4", 0.84, 0.20),
            (1, 12, "A4", 0.88, -0.20),
            (1, 14, "C5", 0.90, 0.24),
            (2, 0, "F4", 0.90, -0.24),
            (2, 3, "G4", 0.86, 0.22),
            (2, 6, "A4", 0.92, -0.20),
            (2, 10, "D5", 0.96, 0.24),
            (2, 14, "C5", 0.90, -0.18),
            (3, 0, "A4", 0.92, 0.22),
            (3, 4, "F4", 0.88, -0.22),
            (3, 10, "A4", 0.86, 0.20),
            (3, 12, "G4", 0.84, -0.20),
            (3, 14, "F4", 0.86, 0.16),
        )

    br = 0.36 if mode in ("bridge", "answer") else 0.40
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
                    freq_of(note), duration=0.40, brightness=br
                )
            mix_into(buf, cache[key], off + step_to_sample(st, 16), gain=vel, pan=pan)

    return lowpass_filter(buf, cutoff_hz=3000.0, order=2, sample_rate=SAMPLE_RATE)


# ---------------------------------------------------------------------------
# Melodic Layer 5: string_swell (Warm Soulful Mid-Register Analog Strings)
# ---------------------------------------------------------------------------


def string_swell_loop(bars: int = 4, prog: str = "b") -> np.ndarray:
    """Warm, soulful mid-register analog string ensemble (D3-D5, mellow LP ceiling)."""
    buf = make_stereo_buffer(SAMPLES_PER_BAR * bars)
    if prog == "b":
        # Grounded mid-register voicings inside D3-D5 (never bright or sugary)
        voicings: tuple[tuple[str, tuple[str, ...]], ...] = (
            ("Dm9", ("D3", "A3", "C4", "E4", "A4")),
            ("Bbmaj7", ("Bb2", "F3", "A3", "D4", "F4")),
            ("Fmaj9", ("F3", "C4", "E4", "G4", "A4")),
            ("Csus4", ("C3", "G3", "C4", "F4", "G4")),
        )
    else:
        voicings = (
            ("Fmaj9", ("F3", "C4", "E4", "G4", "A4")),
            ("Am7", ("A2", "E3", "G3", "C4", "E4")),
            ("Dm9", ("D3", "A3", "C4", "E4", "A4")),
            ("Bbmaj7", ("Bb2", "F3", "A3", "D4", "F4")),
        )

    cache: dict[str, np.ndarray] = {}
    hold_dur = _step_dur(16.5, 16)

    for b_idx in range(bars):
        c_name, notes = voicings[b_idx % len(voicings)]
        off = b_idx * SAMPLES_PER_BAR
        if c_name not in cache:
            cache[c_name] = synth_analog_strings(
                [freq_of(n) for n in notes], duration=hold_dur, cutoff_hz=1950.0
            )
        mix_into(buf, cache[c_name], off, gain=0.90)

    return lowpass_filter(buf, cutoff_hz=2650.0, order=2, sample_rate=SAMPLE_RATE)
