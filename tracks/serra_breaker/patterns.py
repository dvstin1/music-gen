# SPDX-License-Identifier: CC-BY-SA-4.0
# Copyright 2026 Dustin Massop
"""Serra Breaker pattern & stem generators: drums, neuro bass, C7 piano, horns, vocals, FX."""
# pylint: disable=too-many-lines

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

from groovebox import (
    AccentFlangerDriveMacro,
    PatternMutator,
    StepEvent,
    VelocityRoundRobinVoice,
    carioca_groove_pocket,
    euclidean_pattern,
    render_choke_group,
    sync_lfo,
)
from synth import (
    GranularMicroDelay,
    biquad_bandpass,
    effect_beat_repeat,
    effect_dotted_delay,
    effect_reverse_swell,
    effect_stereo_chorus,
    formant_filter_morph,
    highpass_filter,
    highpass_sweep,
    lowpass_filter,
    lowpass_sweep,
    make_stereo_buffer,
    mix_into,
    morphing_synth_voice,
    multiband_split,
    parallel_drum_glue,
    soft_clip,
    stereo_reverb_swell,
    stereo_width_sculpt,
    synth_atabaque_tom,
    synth_baile_kick,
    synth_baile_vocal_chop,
    synth_c7_grand_piano,
    synth_cuica_perc,
    synth_french_horn,
    synth_pancadao_snare,
    synth_phonk_hat,
    synth_sub_bass,
    to_stereo,
    transient_shaper,
)
from tracks.serra_breaker.config import (
    BASS_ROOTS_MAIN,
    BASS_ROOTS_PHRYGIAN,
    BPM,
    CHORD_PROGRESSION_MAIN,
    CHORD_PROGRESSION_PHRYGIAN,
    HARMONY_TRACK,
    SAMPLES_PER_BAR,
    TOTAL_BARS,
    TOTAL_SAMPLES,
    bar_to_sample,
    freq_of,
    is_phrygian_bar,
    step_duration_s,
    step_to_sample,
)

# ---------------------------------------------------------------------------
# Melodic Motifs (Early-Hint -> Secondary Verse -> Full Reveal)
# ---------------------------------------------------------------------------

# Phrase 1 of the Main Melody (2 bars): hinted sparsely in Intro (Bars 0-8)
MAIN_MELODY_HINT: tuple[tuple[int, int, str, float, float], ...] = (
    # (bar_in_4, step, note, dur_steps, velocity)
    (0, 0, "D5", 6.0, 0.62),
    (0, 6, "F5", 6.0, 0.58),
    (1, 0, "A5", 8.0, 0.64),
    (2, 0, "G5", 6.0, 0.56),
    (2, 6, "F5", 6.0, 0.54),
    (3, 0, "E5", 8.0, 0.52),
)

# Complete 4-bar Main Melody unleashed in Full Reveal (Bars 40-64) & Peak (64-72)
MAIN_MELODY_FULL: tuple[tuple[int, int, str, float, float], ...] = (
    # Bar 0 (Dm9): heroic ascending leap + breath
    (0, 0, "D5", 3.0, 0.96),
    (0, 3, "F5", 3.0, 0.90),
    (0, 6, "A5", 4.0, 1.00),
    (0, 10, "G5", 2.0, 0.86),
    (0, 12, "F5", 3.5, 0.90),
    # Bar 1 (Bbmaj7): descending answer
    (1, 0, "F5", 3.0, 0.94),
    (1, 3, "E5", 2.5, 0.86),
    (1, 6, "D5", 4.0, 0.92),
    (1, 10, "C5", 3.0, 0.84),
    (1, 14, "D5", 2.0, 0.82),
    # Bar 2 (Gm7): soaring peak
    (2, 0, "G5", 3.0, 0.96),
    (2, 3, "Bb5", 3.0, 1.00),
    (2, 6, "A5", 3.5, 0.94),
    (2, 10, "G5", 2.5, 0.86),
    (2, 12, "F5", 3.5, 0.88),
    # Bar 3 (A7b9 / Phrygian turnaround): tension lift back to D5
    (3, 0, "E5", 3.0, 0.92),
    (3, 3, "F5", 2.5, 0.88),
    (3, 6, "G5", 2.5, 0.92),
    (3, 9, "A5", 3.5, 0.98),
    (3, 13, "F5", 2.5, 0.86),
)

# Secondary/Backup melody for Verse A (Bars 16-32) -- hides Main Melody completely
VERSE_SECONDARY_CHORDS: tuple[tuple[int, int, float, float], ...] = (
    # (step, chord_voicing_slice_mode, dur_steps, velocity)
    (0, 0, 2.0, 0.86),
    (3, 1, 1.5, 0.78),
    (6, 0, 2.0, 0.84),
    (10, 1, 1.5, 0.76),
    (12, 0, 2.5, 0.88),
)

# Rhythmic stopped-horn call-and-response stabs (cuts through drums)
STOPPED_HORN_VERSE_STABS: tuple[tuple[int, int, str, float, float], ...] = (
    (0, 3, "A4", 1.8, 0.88),
    (0, 11, "F4", 1.6, 0.82),
    (1, 6, "D4", 2.0, 0.86),
    (1, 14, "F4", 1.5, 0.80),
    (2, 3, "G4", 1.8, 0.90),
    (2, 11, "Bb4", 1.8, 0.88),
    (3, 6, "Eb4", 2.2, 0.92),
    (3, 14, "A4", 1.6, 0.86),
)

STOPPED_HORN_DROP_CALLS: tuple[tuple[int, int, str, float, float], ...] = (
    (0, 14, "A4", 1.5, 0.88),
    (1, 12, "F4", 1.8, 0.86),
    (2, 14, "Bb4", 1.5, 0.92),
    (3, 12, "Eb4", 1.6, 0.90),
    (3, 14, "A4", 1.6, 0.94),
)

# Consonant D-minor stopped-horn answer stabs for Peak Variation (Bars 64-72)
# Strictly locked to chord tones (root, m3, 5th, m7) in rests between C7 piano hits
STOPPED_HORN_PEAK_STABS: tuple[tuple[int, int, str, float, float], ...] = (
    # Bar 0 (Dm7, bass D1): C7 hits at 0,3,6,10,12 -> horn answers at 4, 8, 14
    (0, 4, "A4", 1.1, 0.90),
    (0, 8, "F4", 1.1, 0.88),
    (0, 14, "D4", 1.3, 0.94),
    # Bar 1 (Fmaj7/Dm7, bass F1): C7 hits at 0,3,6,10,14 -> horn answers at 5, 8, 12
    (1, 5, "A4", 1.1, 0.88),
    (1, 8, "F4", 1.1, 0.90),
    (1, 12, "C5", 1.2, 0.92),
    # Bar 2 (Gm7, bass G1): C7 hits at 0,3,6,10,12 -> horn answers at 5, 8, 14
    (2, 5, "D4", 1.1, 0.90),
    (2, 8, "Bb4", 1.1, 0.92),
    (2, 14, "G4", 1.3, 0.94),
    # Bar 3 (Am7/Dm, bass A1): C7 hits at 0,3,6,9,13 -> horn answers at 5, 11, 15
    (3, 5, "A4", 1.1, 0.92),
    (3, 11, "C5", 1.1, 0.90),
    (3, 15, "A4", 1.0, 0.94),
)

# Rising D-minor inverted Peak Variation bass roots (zero Eb clashes against E5/A5)
BASS_ROOTS_PEAK: tuple[str, ...] = ("D1", "F1", "G1", "A1")

# Outro Final Variation (Bars 72-78): relaxed chord-tone interplay distinct from Drop & Peak
# C7 piano hits on steps 0, 4, 10; open horn answers at step 6; stopped horn punctuates 2, 14
OUTRO_C7_VARIATION: tuple[tuple[int, int, str, float, float], ...] = (
    # Bar 0 (Dm9)
    (0, 0, "A4", 2.5, 0.80),
    (0, 4, "F4", 2.5, 0.74),
    (0, 10, "D4", 3.0, 0.78),
    # Bar 1 (Bbmaj7)
    (1, 0, "F4", 2.5, 0.78),
    (1, 4, "D4", 2.5, 0.74),
    (1, 10, "A4", 3.0, 0.80),
    # Bar 2 (Gm7)
    (2, 0, "G4", 2.5, 0.80),
    (2, 4, "Bb4", 2.5, 0.76),
    (2, 10, "F4", 3.0, 0.74),
    # Bar 3 (Am7 / Dm)
    (3, 0, "E4", 2.5, 0.78),
    (3, 4, "G4", 2.5, 0.74),
    (3, 10, "A4", 3.0, 0.80),
)

OUTRO_HORN_OPEN_PHRASES: tuple[tuple[int, int, str, float, float], ...] = (
    (0, 6, "D4", 6.0, 0.70),
    (1, 6, "F4", 6.0, 0.68),
    (2, 6, "D4", 6.0, 0.70),
    (3, 6, "E4", 5.5, 0.68),
)

STOPPED_HORN_OUTRO_STABS: tuple[tuple[int, int, str, float, float], ...] = (
    # Strictly chord-tone nasal stabs in rests (steps 2, 14) between C7 (0, 4, 10) & open horn (6)
    (0, 2, "F4", 1.4, 0.72),
    (0, 14, "C5", 1.4, 0.74),
    (1, 2, "D4", 1.4, 0.72),
    (1, 14, "F4", 1.4, 0.74),
    (2, 2, "Bb4", 1.4, 0.74),
    (2, 14, "D4", 1.4, 0.72),
    (3, 2, "C5", 1.4, 0.74),
    (3, 14, "E4", 1.4, 0.72),
)

# Subtle Intro vocal chops (Bars 0-8) — ducked whenever distant stopped-horn blasts hit
VOCAL_CHOP_INTRO_HOOK: tuple[tuple[int, int, str, str, float, float], ...] = (
    (0, 2, "D4", "ah", 1.8, 0.56),
    (0, 12, "A4", "oh", 2.0, 0.54),
    (1, 4, "F4", "ah", 1.8, 0.54),
    (1, 10, "D4", "eh", 2.0, 0.52),
    (2, 2, "G4", "ah", 1.8, 0.56),
    (2, 13, "F4", "oh", 2.0, 0.54),
    (3, 4, "D4", "ah", 1.8, 0.54),
    (3, 10, "A4", "oh", 2.0, 0.52),
)

# Intro closed hi-hat pattern (Bars 0-12): sparse 2-3 very light taps per bar
# (32nd_step_index, is_accent, even_bars_only)
INTRO_HAT_32ND_STEPS: tuple[tuple[int, bool, bool], ...] = (
    (6, True, False),    # Gentle accent tap (~0.36-0.40)
    (18, False, False),  # Soft ghost tap (~0.16-0.20)
    (28, False, True),   # Occasional 3rd airy tap on even bars (~0.15-0.18)
)

# Baile vocal chop secondary hook (Verse A & Drop accents)
VOCAL_CHOP_VERSE_HOOK: tuple[tuple[int, int, str, str, float, float], ...] = (
    # (bar_in_4, step, note, vowel, dur_steps, velocity)
    (0, 2, "D4", "ah", 1.8, 0.82),
    (0, 8, "F4", "eh", 1.6, 0.78),
    (0, 13, "A4", "oh", 2.0, 0.84),
    (1, 4, "F4", "ah", 1.8, 0.80),
    (1, 10, "D4", "eh", 2.0, 0.78),
    (2, 2, "G4", "ah", 1.8, 0.84),
    (2, 8, "Bb4", "ee", 1.6, 0.82),
    (2, 13, "G4", "oh", 2.0, 0.80),
    (3, 2, "Eb4", "eh", 1.8, 0.88),
    (3, 6, "D4", "ah", 1.8, 0.82),
    (3, 12, "A4", "oh", 2.2, 0.86),
)


@dataclass(frozen=True)
class SerraDrumBank:  # pylint: disable=too-many-instance-attributes
    """Cached deterministic Brazilian phonk x big-beat drum voices."""

    kick_heavy: np.ndarray
    kick_tight: np.ndarray
    snare_main: np.ndarray
    snare_ghost: np.ndarray
    tom_low: np.ndarray
    tom_mid: np.ndarray
    hat_closed: np.ndarray
    hat_open: np.ndarray
    cuica_whoop: np.ndarray
    rr_snare: VelocityRoundRobinVoice
    rr_hat: VelocityRoundRobinVoice
    rr_tom: VelocityRoundRobinVoice


def build_drum_bank() -> SerraDrumBank:
    """Pre-render cached drum hits and VelocityRoundRobinVoice wrappers."""
    kick_heavy = synth_baile_kick(duration=0.29, drive=2.45, seed=6101)
    kick_tight = synth_baile_kick(duration=0.22, drive=2.05, seed=6102)
    snare_main = synth_pancadao_snare(duration=0.23, drive=2.15, seed=6201)
    snare_ghost = synth_pancadao_snare(duration=0.14, drive=1.45, seed=6202)
    tom_low = synth_atabaque_tom(pitch_hz=110.0, duration=0.25, drive=1.65, seed=6301)
    tom_mid = synth_atabaque_tom(pitch_hz=155.0, duration=0.21, drive=1.55, seed=6302)
    hat_closed = synth_phonk_hat(duration=0.055, open_hat=False, seed=6401)
    hat_open = synth_phonk_hat(duration=0.19, open_hat=True, seed=6402)
    cuica_whoop = synth_cuica_perc(
        pitch_hz=392.0, duration=0.16, style="cuica_whoop", bend_semitones=5.0, seed=6501
    )

    rr_snare = VelocityRoundRobinVoice(
        snare_ghost, layers=4, pitch_cents=11.0, lpf_min_hz=2800.0, lpf_max_hz=12500.0, seed=6601
    )
    rr_hat = VelocityRoundRobinVoice(
        hat_closed, layers=4, pitch_cents=14.0, lpf_min_hz=5500.0, lpf_max_hz=16500.0, seed=6602
    )
    rr_tom = VelocityRoundRobinVoice(
        tom_mid, layers=4, pitch_cents=12.0, lpf_min_hz=2400.0, lpf_max_hz=9500.0, seed=6603
    )
    return SerraDrumBank(
        kick_heavy=kick_heavy,
        kick_tight=kick_tight,
        snare_main=snare_main,
        snare_ghost=snare_ghost,
        tom_low=tom_low,
        tom_mid=tom_mid,
        hat_closed=hat_closed,
        hat_open=hat_open,
        cuica_whoop=cuica_whoop,
        rr_snare=rr_snare,
        rr_hat=rr_hat,
        rr_tom=rr_tom,
    )


# ---------------------------------------------------------------------------
# 1. Drums Stem (Big-Beat x Brazilian Phonk + Carioca Pocket + PatternMutator)
# ---------------------------------------------------------------------------


def render_drums_timeline(  # pylint: disable=too-many-locals,too-many-branches,too-many-statements
    bank: SerraDrumBank,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Render full 78-bar stereo drums plus kick & snare sidechain trigger stems."""
    drums = make_stereo_buffer(TOTAL_SAMPLES)
    kick_trig = make_stereo_buffer(TOTAL_SAMPLES)
    snare_trig = make_stereo_buffer(TOTAL_SAMPLES)

    mutator = PatternMutator(steps_per_bar=16, harmony=HARMONY_TRACK, seed=6701)
    euc_perc = euclidean_pattern(5, 16, rotation=1)
    hat_choke_events: list[tuple[int, np.ndarray, float, float]] = []

    # Base big-beat x Brazilian phonk kick/snare step templates
    kick_steps_build = (0, 6, 10)
    kick_steps_verse = (0, 3, 6, 10, 14)
    kick_steps_drop = (0, 3, 6, 10, 12)
    snare_steps_std = (4, 12)
    ghost_steps_std = (7, 9, 15)

    for bar_idx in range(TOTAL_BARS):
        bar_start = bar_to_sample(bar_idx)

        # Intro (Bars 0-7): sparse 2-3 light closed hi-hats + subtle LPF kick/snare pulse anchor
        if bar_idx < 8:
            for st32, is_acc, even_only in INTRO_HAT_32ND_STEPS:
                if even_only and (bar_idx % 2 == 1):
                    continue
                pos = bar_start + step_to_sample(st32, steps_per_bar=32)
                vel = 0.38 if is_acc else (0.16 + 0.04 * ((bar_idx + st32) % 2))
                h_hit = bank.rr_hat.hit(vel)
                h_pan = -0.16 if (st32 < 16) else 0.16
                hat_choke_events.append((pos, h_hit, vel * 0.42, h_pan))

            # Subtle low-passed intro pulse anchor + quiet syncopated perc tick into Build-Up
            intro_bar = make_stereo_buffer(SAMPLES_PER_BAR)
            mix_into(intro_bar, bank.kick_tight, 0, gain=0.38)
            if bar_idx % 2 == 1:
                mix_into(intro_bar, bank.kick_tight, step_to_sample(10), gain=0.22)
            mix_into(intro_bar, bank.rr_snare.hit(0.24), step_to_sample(8), gain=0.22, pan=0.10)
            # Quiet filtered syncopated percussion tick on step 14 carrying momentum to Bar 8
            mix_into(
                intro_bar,
                bank.rr_tom.hit(0.30),
                step_to_sample(14),
                gain=0.16,
                pan=0.20 if (bar_idx % 2 == 0) else -0.20,
            )
            if bar_idx >= 6:
                for st in (6, 12):
                    mix_into(
                        intro_bar,
                        bank.rr_tom.hit(0.42),
                        step_to_sample(st),
                        gain=0.18,
                        pan=-0.16 if st == 6 else 0.14,
                    )
            if bar_idx < 4:
                intro_bar = lowpass_filter(intro_bar, cutoff_hz=260.0, order=3)
            else:
                # Gently open LPF across Bars 4-7 so intro flows naturally into Bar 8 Build-Up
                u_open = (bar_idx - 4) / 4.0
                c0 = 260.0 * ((1450.0 / 260.0) ** u_open)
                c1 = 260.0 * ((1450.0 / 260.0) ** (u_open + 0.25))
                intro_bar = lowpass_sweep(intro_bar, start_hz=c0, end_hz=c1, order=3)
            mix_into(drums, intro_bar, bar_start, gain=1.0)
            continue

        # Breakdown (Bars 32-39): Bars 32-33 strip out via LPF sweep; 34-38 silent; 39 pickup
        if 32 <= bar_idx < 40:
            if bar_idx < 34:
                seg_bar = make_stereo_buffer(SAMPLES_PER_BAR)
                for st in (0, 6, 10):
                    mix_into(seg_bar, bank.kick_tight, step_to_sample(st), gain=0.72)
                for st in snare_steps_std:
                    mix_into(seg_bar, bank.snare_main, step_to_sample(st), gain=0.66)
                start_hz = 2800.0 if bar_idx == 32 else 950.0
                end_hz = 950.0 if bar_idx == 32 else 220.0
                swept = lowpass_sweep(seg_bar, start_hz=start_hz, end_hz=end_hz, order=3)
                fade = np.linspace(
                    1.0 if bar_idx == 32 else 0.55,
                    0.55 if bar_idx == 32 else 0.0,
                    SAMPLES_PER_BAR,
                    dtype=np.float32,
                )
                mix_into(drums, swept * fade[:, np.newaxis], bar_start, gain=0.90)
            elif bar_idx == 39:
                # Tight 4-beat snare/tom pickup into Bar 40 Full Reveal Drop
                pickup = (
                    (8, 0.62), (10, 0.72), (12, 0.84),
                    (13, 0.80), (14, 0.92), (15, 1.0),
                )
                for st, vel in pickup:
                    pos = bar_start + step_to_sample(st)
                    mix_into(drums, bank.snare_main, pos, gain=0.78 * vel)
                    mix_into(snare_trig, bank.snare_main, pos, gain=0.80 * vel)
            continue

        # Active groove: Build (8-15), Verse (16-31), Drop (40-63), Peak (64-71), Outro (72-77)
        is_build = 8 <= bar_idx < 16
        is_verse = 16 <= bar_idx < 32
        is_peak = 64 <= bar_idx < 72
        is_outro = bar_idx >= 72
        is_fill_bar = (
            ((bar_idx % 8 == 7) or (is_peak and bar_idx % 2 == 1))
            and not is_outro
        )

        # Live-looper drop mute windows: Bar 47 (1-based 48) & Bar 55 (1-based 56)
        mute_kick_full = bar_idx == 47
        mute_kick_late = bar_idx in (55, 63)  # Bar 56 looper pullback & Bar 64 1-beat cue

        if is_build:
            k_steps = kick_steps_build
            s_steps = snare_steps_std
            pocket_int = 0.85
            k_gain = 0.76
            s_gain = 0.70
        elif is_verse:
            k_steps = kick_steps_verse
            s_steps = snare_steps_std
            pocket_int = 1.05
            k_gain = 0.98
            s_gain = 0.88
        elif is_peak:
            # Tighter double-time syncopated break groove distinct from Main Drop
            k_steps = (0, 2, 6, 8, 11, 14)
            s_steps = (4, 7, 10, 12)
            pocket_int = 0.92
            k_gain = 1.02
            s_gain = 0.98
        elif is_outro:
            # Final Variation (Bars 72-77): leaner, lighter groovebox pocket (~20% wound down)
            k_steps = (0, 6, 10, 14)
            s_steps = snare_steps_std
            pocket_int = 0.88
            k_gain = 0.78
            s_gain = 0.70
        else:
            k_steps = kick_steps_drop
            s_steps = snare_steps_std
            pocket_int = 1.00
            k_gain = 1.02
            s_gain = 0.92

        # Kick hits (respecting live-looper mutes & 1-beat Bar 63 pullback cue)
        k_voice = bank.kick_tight if (is_build or is_peak or is_outro) else bank.kick_heavy
        if not mute_kick_full:
            for st in k_steps:
                if mute_kick_late and st >= 12:
                    continue
                pos = bar_start + step_to_sample(st)
                vel = 1.0 if st == 0 else (0.86 if st in (6, 10) else 0.78)
                mix_into(drums, k_voice, pos, gain=k_gain * vel)
                mix_into(kick_trig, k_voice, pos, gain=k_gain * vel)

        # Snare backbeat / Peak double-time syncopated snares
        for st in s_steps:
            if bar_idx == 63 and st >= 12:
                continue
            pos = bar_start + step_to_sample(st)
            s_vel = 1.0 if st in (4, 12) else 0.74
            mix_into(drums, bank.snare_main, pos, gain=s_gain * s_vel)
            mix_into(snare_trig, bank.snare_main, pos, gain=s_gain * s_vel)

        # Ghost snares with Carioca pocket timing
        ghost_steps = (7, 15) if is_outro else ghost_steps_std
        ghost_pocket = carioca_groove_pocket(
            ghost_steps,
            SAMPLES_PER_BAR,
            intensity=pocket_int,
            jitter_ms=1.6,
            seed=6800 + bar_idx,
        )
        ghost_gain = 0.28 if is_outro else 0.40
        for offset, vel_m in ghost_pocket:
            g_hit = bank.rr_snare.hit(0.65 * vel_m)
            mix_into(drums, g_hit, bar_start + offset, gain=ghost_gain * vel_m, pan=0.12)

        # Afro-Brazilian tamborzao atabaque + Euclidean percussion via carioca_groove_pocket
        perc_steps = list(euclidean_pattern(3, 16, rotation=2)) if is_outro else list(euc_perc)
        if is_peak:
            # PatternMutator syncopated percussion fills in Peak Variation (Bars 64-71)
            base_events = [StepEvent(s, "tom", velocity=0.82) for s in perc_steps]
            mutated = (
                mutator.invert_tail(base_events, pattern_steps=16)
                if is_fill_bar
                else mutator.syncopate_shift(base_events, shift_steps=-1, pattern_steps=16)
            )
            perc_steps = sorted({ev.step % 16 for ev in mutated})

        perc_pocket = carioca_groove_pocket(
            perc_steps,
            SAMPLES_PER_BAR,
            intensity=pocket_int,
            jitter_ms=1.8,
            seed=6900 + bar_idx,
        )
        tom_scale = 0.70 if is_outro else 1.0
        for idx_p, (offset, vel_m) in enumerate(perc_pocket):
            if idx_p % 2 == 0:
                mix_into(
                    drums,
                    bank.tom_low,
                    bar_start + offset,
                    gain=0.38 * tom_scale * vel_m,
                    pan=-0.28,
                )
            else:
                tom_hit = bank.rr_tom.hit(0.75 * vel_m)
                mix_into(
                    drums, tom_hit, bar_start + offset, gain=0.34 * tom_scale * vel_m, pan=0.26
                )

        # Expressive cuica whoop accents on syncopated bars in Verse & Peak
        if (is_verse or is_peak) and bar_idx % 2 == 1:
            mix_into(
                drums,
                bank.cuica_whoop,
                bar_start + step_to_sample(14),
                gain=0.28 if is_verse else 0.34,
                pan=0.32,
            )

        # Choked hi-hat groove:
        # Bars 8-11 smoothly crossfade sparse Intro taps into full Build-Up 8th hats
        if 8 <= bar_idx < 12:
            blend = (bar_idx - 8) / 4.0  # 0.0 -> 0.75
            intro_scale = (1.0 - 0.75 * blend) * 0.44
            for st32, is_acc, even_only in INTRO_HAT_32ND_STEPS:
                if even_only and (bar_idx % 2 == 1):
                    continue
                pos = bar_start + step_to_sample(st32, steps_per_bar=32)
                vel = 0.38 if is_acc else 0.18
                hat_choke_events.append(
                    (pos, bank.rr_hat.hit(vel), vel * intro_scale, -0.16 if st32 < 16 else 0.16)
                )
            hat_steps = list(range(0, 16, 2))
            build_hat_scale = 0.30 + 0.70 * blend
        elif is_outro:
            hat_steps = list(range(0, 16, 2))
            build_hat_scale = 0.72
        else:
            hat_steps = list(range(0, 16, 2 if is_build else 1))
            build_hat_scale = 1.0

        hat_pocket = carioca_groove_pocket(
            hat_steps,
            SAMPLES_PER_BAR,
            intensity=pocket_int * 0.9,
            jitter_ms=1.2,
            seed=7000 + bar_idx,
        )
        for st_val, (offset, vel_m) in zip(hat_steps, hat_pocket):
            is_open = (st_val == (14 if is_outro else 10)) and not is_build
            h_audio = bank.hat_open if is_open else bank.rr_hat.hit(0.72 * vel_m)
            h_gain = (0.30 if is_open else 0.22) * vel_m * build_hat_scale
            h_pan = -0.22 if (st_val % 2 == 0) else 0.22
            hat_choke_events.append((bar_start + offset, h_audio, h_gain, h_pan))

        # PatternMutator snare-roll fills (every 2 bars in Peak Variation, every 8 bars in Drop)
        if is_fill_bar and not is_build and bar_idx != 63:
            fill_base = [
                StepEvent(10, "snare", velocity=0.72),
                StepEvent(11, "tom", velocity=0.74),
                StepEvent(12, "snare", velocity=0.82),
                StepEvent(13, "snare", velocity=0.86),
                StepEvent(14, "snare", velocity=0.92),
                StepEvent(15, "snare", velocity=1.00),
            ]
            mut_fill = mutator.syncopate_shift(fill_base) if is_peak else fill_base[2:]
            for ev in mut_fill:
                f_pos = bar_start + step_to_sample(ev.step % 16)
                voice = (
                    bank.rr_tom.hit(ev.velocity)
                    if ev.note_or_fn == "tom"
                    else bank.rr_snare.hit(ev.velocity)
                )
                f_pan = -0.15 if ev.step % 2 else 0.15
                mix_into(drums, voice, f_pos, gain=0.66 * ev.velocity, pan=f_pan)
            if is_peak:
                # 32nd-note snare roll burst on final beat into next 2-bar Peak phrase
                for sub_i, st32 in enumerate((28, 29, 30, 31)):
                    r_pos = bar_start + step_to_sample(st32, steps_per_bar=32)
                    r_vel = 0.72 + 0.09 * sub_i
                    mix_into(drums, bank.rr_snare.hit(r_vel), r_pos, gain=0.58 * r_vel)

    # Render mutual-exclusion hi-hat choke group and blend into drums
    hats_buf = render_choke_group(hat_choke_events, TOTAL_SAMPLES, choke_fade_ms=4.0)
    drums += hats_buf

    # Filter Build-Up drums (Bars 8-16) with rising low-pass sweep into Verse A
    b8 = bar_to_sample(8)
    b16 = bar_to_sample(16)
    drums[b8:b16] = lowpass_sweep(drums[b8:b16], start_hz=680.0, end_hz=11500.0, order=3)

    # Live-looper knob-turning sweeps in Main Drop:
    # Moment 1 (Bars 47-48, idx 46-47): resonant HPF sweep up before Bar 49 slam
    b46, b48 = bar_to_sample(46), bar_to_sample(48)
    hp_curve_47 = np.geomspace(110.0, 2100.0, b48 - b46, dtype=np.float32)
    drums[b46:b48] = highpass_sweep(drums[b46:b48], hp_curve_47, order=3)
    # Moment 2 (Bars 55-56, idx 54-55): warm LPF dive before Bar 57 slam
    b54, b56 = bar_to_sample(54), bar_to_sample(56)
    drums[b54:b56] = lowpass_sweep(drums[b54:b56], start_hz=12000.0, end_hz=620.0, order=3)

    # 1-beat pullback cue at end of Bar 63 right before Peak Variation (Bar 64)
    b63_end_start = bar_to_sample(63) + step_to_sample(12)
    b64 = bar_to_sample(64)
    drums[b63_end_start:b64] *= np.float32(0.12)

    # Soften upper-mid/high presence on Final Variation Outro drums (Bars 72-78)
    b72 = bar_to_sample(72)
    drums[b72:] = lowpass_filter(drums[b72:], cutoff_hz=6800.0, order=2)

    # Punch & glue on full drum bus
    drums = transient_shaper(drums, attack_boost=0.28, sustain_cut=0.16)
    drums = parallel_drum_glue(drums, threshold_db=-16.0, ratio=4.2, wet=0.28)
    return drums.astype(np.float32), kick_trig.astype(np.float32), snare_trig.astype(np.float32)


# ---------------------------------------------------------------------------
# 2. Sub Bass (< 120 Hz Strictly Mono) & Growl / Neuro Bass Pipeline
# ---------------------------------------------------------------------------


def render_sub_bass_timeline() -> np.ndarray:  # pylint: disable=too-many-branches
    """Render strictly mono (< 120 Hz) sub-bass foundation across all 78 bars."""
    sub = make_stereo_buffer(TOTAL_SAMPLES)

    for bar_idx in range(TOTAL_BARS):
        # Silent in Build early (8-11), Breakdown (32-39), Bar 47 looper mute
        if (8 <= bar_idx < 12) or (32 <= bar_idx < 40) or bar_idx == 47:
            continue

        if 64 <= bar_idx < 72:
            roots = BASS_ROOTS_PEAK
        elif is_phrygian_bar(bar_idx):
            roots = BASS_ROOTS_PHRYGIAN
        else:
            roots = BASS_ROOTS_MAIN
        root_note = roots[bar_idx % 4]
        f_root = freq_of(root_note)
        bar_start = bar_to_sample(bar_idx)

        if bar_idx < 8:
            # Soft, warm sub-bass root drone anchoring the Intro (Bars 0-7)
            drone = synth_sub_bass(f_root, step_duration_s(15.5), attack_s=0.065)
            mix_into(sub, drone, bar_start, gain=0.36)
        elif 12 <= bar_idx < 16:
            # Gentle sub pulse entering in second half of Build-Up
            note = synth_sub_bass(
                f_root,
                step_duration_s(14.0),
                attack_s=0.014,
                punch_start_hz=f_root * 1.6,
                punch_ms=18.0,
            )
            mix_into(sub, note, bar_start, gain=0.62)
        elif bar_idx >= 72:
            # Final Variation Outro (Bars 72-77): relaxed but still driving sub pocket (~20% down)
            outro_hits = ((0, 6.0, 0.92), (10, 4.5, 0.82))
            for step, dur_st, vel in outro_hits:
                note = synth_sub_bass(
                    f_root,
                    step_duration_s(dur_st),
                    attack_s=0.010,
                    punch_start_hz=f_root * 1.65,
                    punch_ms=16.0,
                )
                mix_into(sub, note, bar_start + step_to_sample(step), gain=0.78 * vel)
        elif 64 <= bar_idx < 72:
            # Tighter syncopated Peak Variation sub pattern on inverted roots
            hits = ((0, 3.2, 1.0), (6, 2.5, 0.90), (8, 3.0, 0.94), (11, 2.4, 0.88))
            for step, dur_st, vel in hits:
                note = synth_sub_bass(
                    f_root,
                    step_duration_s(dur_st),
                    attack_s=0.005,
                    punch_start_hz=f_root * 2.1,
                    punch_ms=18.0,
                )
                mix_into(sub, note, bar_start + step_to_sample(step), gain=0.96 * vel)
        else:
            # Punchy rhythmic phonk sub pattern locked to kick pocket
            hits = ((0, 5.5, 1.0), (6, 3.8, 0.90), (10, 5.5, 0.94))
            for step, dur_st, vel in hits:
                # Bar 55 looper pullback (mute final 2 beats) & Bar 63 1-beat cue
                if bar_idx in (55, 63) and step >= 10:
                    continue
                note = synth_sub_bass(
                    f_root,
                    step_duration_s(dur_st),
                    attack_s=0.006,
                    punch_start_hz=f_root * 2.0,
                    punch_ms=20.0,
                )
                mix_into(sub, note, bar_start + step_to_sample(step), gain=0.95 * vel)

    # Enforce strictly clean mono < 120 Hz
    sub = lowpass_filter(sub, cutoff_hz=115.0, order=4)
    mono_sub = 0.5 * (sub[:, 0] + sub[:, 1])
    return np.column_stack((mono_sub, mono_sub)).astype(np.float32)


def render_neuro_bass_timeline() -> np.ndarray:  # pylint: disable=too-many-locals
    """Growl / Neuro Bass pipeline: morphing voice -> multiband split -> formant -> LFO -> drive."""
    raw_neuro = make_stereo_buffer(TOTAL_SAMPLES)

    for bar_idx in range(TOTAL_BARS):
        # Active in Verse A (16-31), Full Reveal Drop (40-63), Peak (64-71), Outro (72-77)
        if not ((16 <= bar_idx < 32) or (40 <= bar_idx < 78)):
            continue

        if 64 <= bar_idx < 72:
            roots = BASS_ROOTS_PEAK
        elif is_phrygian_bar(bar_idx):
            roots = BASS_ROOTS_PHRYGIAN
        else:
            roots = BASS_ROOTS_MAIN
        root_note = roots[bar_idx % 4]
        # Octave above sub fundamental so mid-bass lives richly in 120 Hz - 4 kHz
        f_mid = freq_of(root_note) * 2.0
        bar_start = bar_to_sample(bar_idx)
        is_verse = 16 <= bar_idx < 32
        is_peak = 64 <= bar_idx < 72
        is_outro = bar_idx >= 72

        if is_verse:
            # Rhythmic Growl/Neuro fills leaving space for secondary chords & vocals
            phrases = (
                (0, 3.5, 0.0, 2200.0, 620.0, 0.68),
                (10, 4.5, -2.0, 2900.0, 740.0, 0.82),
            )
        elif is_peak:
            # Tighter staccato 8th-note snarl stabs on inverted Peak roots
            phrases = (
                (0, 2.2, -1.5, 3800.0, 920.0, 0.98),
                (4, 2.0, 2.0, 3400.0, 1050.0, 0.92),
                (8, 2.2, -2.0, 3900.0, 880.0, 1.00),
                (12, 2.0, -3.0, 3600.0, 760.0, 0.96),
            )
        elif is_outro:
            # Final Variation Outro: warm, relaxed driving neuro pocket with softened upper mids
            phrases = (
                (0, 4.5, -1.0, 1850.0, 540.0, 0.62),
                (10, 4.0, 0.0, 1650.0, 480.0, 0.56),
            )
        else:
            # Full Reveal Drop: full-throttle Neuro bass snarls
            phrases = (
                (0, 5.5, -1.5, 3400.0, 760.0, 0.94),
                (6, 3.5, 0.0, 2800.0, 880.0, 0.86),
                (10, 5.2, -2.0, 3600.0, 700.0, 0.96),
            )

        for idx_p, (step, dur_st, bend_st, c_start, c_end, gain_p) in enumerate(phrases):
            voice = morphing_synth_voice(
                f_mid,
                duration=step_duration_s(dur_st),
                pitch_bend_st=bend_st,
                start_cutoff_hz=c_start,
                end_cutoff_hz=c_end,
                resonance_q=3.2 if is_outro else 3.6,
                end_drive=2.1 if is_outro else (2.6 if is_verse else 3.4),
                end_bitcrush_bits=7,
                end_decimate=2,
                bitcrush_mix=0.14 if is_outro else 0.28,
                seed=7200 + bar_idx * 7 + idx_p,
            )
            # Formant morph across each snarl phrase
            vowel_a = "oo" if (bar_idx + idx_p) % 2 == 0 else "dark"
            vowel_b = "eh" if (bar_idx + idx_p) % 2 == 0 else "metal"
            morphed = formant_filter_morph(
                voice,
                start_state=vowel_a,
                end_state=vowel_b,
                q_factor=4.4,
                mix=0.72,
                dry_highpass_hz=125.0,
            )
            mix_into(raw_neuro, morphed, bar_start + step_to_sample(step), gain=gain_p)

    # Split bands: strip < 120 Hz completely (sub_bass owns < 120 Hz cleanly in mono)
    _, mid_band, high_band = multiband_split(raw_neuro, low_hz=120.0, high_hz=3800.0)
    neuro_mid = (mid_band + high_band * np.float32(0.45)).astype(np.float32)

    # Tempo-synced LFO wobble/snarl modulation across active sections
    lfo_schedule = (
        (16.0, "1/4"),
        (16.0, "1/8"),
        (8.0, "1/4"),
        (16.0, "1/8"),
        (8.0, "1/8T"),
        (8.0, "1/16"),
        (6.0, "1/4"),
    )
    wobble_lfo = sync_lfo(
        TOTAL_SAMPLES,
        SAMPLES_PER_BAR,
        rate_schedule=lfo_schedule,
        shape="triangle",
        bipolar=False,
        seed=7301,
    )
    wobble_gain = (0.58 + 0.42 * wobble_lfo).astype(np.float32)
    neuro_mid = (neuro_mid * wobble_gain[:, np.newaxis]).astype(np.float32)

    # Subtle stereo width sculpting above 120 Hz + AccentFlangerDriveMacro saturation
    neuro_mid = stereo_width_sculpt(
        neuro_mid, sub_mono_hz=120.0, mid_width=1.26, high_width=1.40, high_hz=2800.0
    )
    macro = AccentFlangerDriveMacro(
        SAMPLES_PER_BAR,
        rate_schedule="1/8",
        lfo_shape="triangle",
        flanger_base_ms=1.8,
        flanger_depth_ms=3.2,
        flanger_feedback=0.34,
        flanger_mix=0.36,
        bp_low_hz=320.0,
        bp_high_hz=3200.0,
        bp_mix=0.22,
        drive_start=1.6,
        drive_end=2.8,
        seed=7401,
    )
    # Apply flanger/drive macro to Full Reveal Drop & Peak (Bars 40-72)
    b40, b72 = bar_to_sample(40), bar_to_sample(72)
    neuro_mid[b40:b72] = macro.apply(neuro_mid[b40:b72])

    # Live-looper filter sweeps matching drums on Bars 47-48 & 55-56 + Bar 63 1-beat cue
    b46, b48 = bar_to_sample(46), bar_to_sample(48)
    neuro_mid[b46:b48] = highpass_sweep(
        neuro_mid[b46:b48], np.geomspace(140.0, 1900.0, b48 - b46, dtype=np.float32), order=3
    )
    b54, b56 = bar_to_sample(54), bar_to_sample(56)
    neuro_mid[b54:b56] = lowpass_sweep(
        neuro_mid[b54:b56], start_hz=4000.0, end_hz=480.0, order=3
    )
    neuro_mid[bar_to_sample(63) + step_to_sample(12) : bar_to_sample(64)] *= np.float32(0.08)

    neuro_mid = highpass_filter(neuro_mid, cutoff_hz=122.0, order=3)
    neuro_mid = lowpass_filter(neuro_mid, cutoff_hz=4200.0, order=3)
    # Soften upper-mid presence in Final Variation Outro (Bars 72-78)
    neuro_mid[b72:] = lowpass_filter(neuro_mid[b72:], cutoff_hz=2000.0, order=2)
    # Subtle upper-mid growl presence bump around 600 Hz - 1.8 kHz (reduced on Outro)
    growl_presence = biquad_bandpass(neuro_mid, center_hz=1150.0, q_factor=1.15)
    growl_presence[b72:] *= np.float32(0.35)
    neuro_mid = (neuro_mid + growl_presence * np.float32(0.28)).astype(np.float32)
    return soft_clip(neuro_mid, drive=1.72).astype(np.float32)


# ---------------------------------------------------------------------------
# 3. Yamaha C7 Concert Grand Piano Stem
# ---------------------------------------------------------------------------


def render_c7_piano_timeline() -> np.ndarray:  # pylint: disable=too-many-locals,too-many-branches,too-many-statements
    """Render dry C7 grand piano across all sections, then apply section-appropriate FX."""
    dry_intro = make_stereo_buffer(TOTAL_SAMPLES)
    dry_main = make_stereo_buffer(TOTAL_SAMPLES)

    for bar_idx in range(TOTAL_BARS):
        bar_start = bar_to_sample(bar_idx)
        bar_in_4 = bar_idx % 4
        prog = CHORD_PROGRESSION_PHRYGIAN if is_phrygian_bar(bar_idx) else CHORD_PROGRESSION_MAIN
        _, chord_notes = prog[bar_in_4]

        # Intro — Early Hint (Bars 0-7): sparse first motif phrase only, half-time
        if bar_idx < 8:
            for m_bar, step, note_name, dur_st, vel in MAIN_MELODY_HINT:
                if m_bar == bar_in_4:
                    p_note = synth_c7_grand_piano(
                        freq_of(note_name),
                        duration=step_duration_s(dur_st),
                        velocity=vel,
                        brightness=0.72,
                        seed=7500 + bar_idx * 17 + step,
                    )
                    mix_into(dry_intro, p_note, bar_start + step_to_sample(step), gain=0.82)
            # Soft sparse bass root pedal on Bar 0 & 4
            if bar_in_4 == 0:
                root_p = synth_c7_grand_piano(
                    freq_of("D3"),
                    duration=step_duration_s(14.0),
                    velocity=0.55,
                    brightness=0.58,
                    seed=7550 + bar_idx,
                )
                mix_into(dry_intro, root_p, bar_start, gain=0.45)

        # Build-Up (Bars 8-15): rhythmic C7 pulse chords teasing Verse A
        elif bar_idx < 16:
            vel_scale = 0.65 + 0.30 * ((bar_idx - 8) / 7.0)
            for step in (0, 6, 12):
                for n_idx, note_name in enumerate(chord_notes[:4]):
                    p_note = synth_c7_grand_piano(
                        freq_of(note_name),
                        duration=step_duration_s(3.2),
                        velocity=0.72 * vel_scale,
                        brightness=0.85,
                        seed=7600 + bar_idx * 31 + step * 5 + n_idx,
                    )
                    mix_into(dry_main, p_note, bar_start + step_to_sample(step), gain=0.34)

        # Verse A — Secondary Melody (Bars 16-31): syncopated C7 chords (NO main melody)
        elif bar_idx < 32:
            for step, mode, dur_st, vel in VERSE_SECONDARY_CHORDS:
                voicing = chord_notes[:4] if mode == 0 else chord_notes[1:]
                for n_idx, note_name in enumerate(voicing):
                    p_note = synth_c7_grand_piano(
                        freq_of(note_name),
                        duration=step_duration_s(dur_st),
                        velocity=vel,
                        brightness=1.08,
                        seed=7700 + bar_idx * 37 + step * 5 + n_idx,
                    )
                    mix_into(dry_main, p_note, bar_start + step_to_sample(step), gain=0.36)

        # Breakdown — Tension & Space (Bars 32-39): slow-breathing C7 arpeggio
        elif bar_idx < 40:
            arp_notes = list(chord_notes) + [chord_notes[0][:-1] + str(int(chord_notes[0][-1]) + 1)]
            arp_steps = (0, 3, 6, 9, 12, 14)
            for a_idx, step in enumerate(arp_steps):
                n_name = arp_notes[a_idx % len(arp_notes)]
                p_note = synth_c7_grand_piano(
                    freq_of(n_name),
                    duration=step_duration_s(5.0),
                    velocity=0.66 + 0.04 * (a_idx % 3),
                    brightness=0.86,
                    seed=7800 + bar_idx * 29 + a_idx,
                )
                mix_into(dry_intro, p_note, bar_start + step_to_sample(step), gain=0.64)

        # Full Reveal / Main Drop (Bars 40-63): FULL Main Melody (softened upper harshness)
        elif bar_idx < 64:
            for m_bar, step, note_name, dur_st, vel in MAIN_MELODY_FULL:
                if m_bar != bar_in_4:
                    continue
                f_hi = freq_of(note_name)
                p_hi = synth_c7_grand_piano(
                    f_hi,
                    duration=step_duration_s(dur_st),
                    velocity=min(1.08, vel),
                    brightness=0.92,
                    seed=7900 + bar_idx * 41 + step,
                )
                p_lo = synth_c7_grand_piano(
                    f_hi * 0.5,
                    duration=step_duration_s(dur_st),
                    velocity=vel * 0.88,
                    brightness=0.90,
                    seed=8000 + bar_idx * 41 + step,
                )
                pos = bar_start + step_to_sample(step)
                mix_into(dry_main, p_hi, pos, gain=0.70)
                mix_into(dry_main, p_lo, pos, gain=0.54)

            for n_idx, note_name in enumerate(chord_notes[:3]):
                c_note = synth_c7_grand_piano(
                    freq_of(note_name),
                    duration=step_duration_s(4.0),
                    velocity=0.76,
                    brightness=0.88,
                    seed=8100 + bar_idx * 19 + n_idx,
                )
                mix_into(dry_main, c_note, bar_start, gain=0.26)

        # Peak Variation (Bars 64-71): split-octave power voicing
        # Anchor main motif one octave lower (full power, warm) + subtle octave-up edge on accents
        elif bar_idx < 72:
            for m_bar, step, note_name, dur_st, vel in MAIN_MELODY_FULL:
                if m_bar != bar_in_4:
                    continue
                f_base = freq_of(note_name)
                stac_dur = step_duration_s(max(1.2, dur_st * 0.72))
                # Low-mid power anchor (one octave lower than main melody)
                p_anchor = synth_c7_grand_piano(
                    f_base * 0.5,
                    duration=stac_dur,
                    velocity=min(1.05, vel),
                    brightness=0.94,
                    seed=8050 + bar_idx * 41 + step,
                )
                # Mid unison body
                p_mid = synth_c7_grand_piano(
                    f_base,
                    duration=stac_dur,
                    velocity=vel * 0.72,
                    brightness=0.96,
                    seed=7950 + bar_idx * 41 + step,
                )
                pos = bar_start + step_to_sample(step)
                mix_into(dry_main, p_anchor, pos, gain=0.72)
                mix_into(dry_main, p_mid, pos, gain=0.40)
                # Subtle octave-higher shimmer ONLY on key accented hits (~0.38x velocity, soft)
                if vel >= 0.94:
                    p_hi = synth_c7_grand_piano(
                        f_base * 2.0,
                        duration=step_duration_s(max(0.9, dur_st * 0.45)),
                        velocity=vel * 0.38,
                        brightness=0.80,
                        seed=8150 + bar_idx * 41 + step,
                    )
                    mix_into(dry_main, p_hi, pos, gain=0.28)

        # Final Variation Outro (Bars 72-77): fresh chord-tone rhythmic interplay
        else:
            for m_bar, step, note_name, dur_st, vel in OUTRO_C7_VARIATION:
                if m_bar == bar_in_4:
                    p_note = synth_c7_grand_piano(
                        freq_of(note_name),
                        duration=step_duration_s(dur_st),
                        velocity=vel,
                        brightness=0.78,
                        seed=8200 + bar_idx * 23 + step,
                    )
                    mix_into(dry_main, p_note, bar_start + step_to_sample(step), gain=0.72)
            # Warm chord foundation on downbeat supporting open & stopped horn responses
            for n_idx, note_name in enumerate(chord_notes[:3]):
                c_note = synth_c7_grand_piano(
                    freq_of(note_name),
                    duration=step_duration_s(5.0),
                    velocity=0.64,
                    brightness=0.72,
                    seed=8220 + bar_idx * 17 + n_idx,
                )
                mix_into(dry_main, c_note, bar_start, gain=0.28)

    # Dry First, Effects Last:
    # Filter & echo the Intro/Breakdown buffer; add light stereo delay + room to Main buffer
    b8 = bar_to_sample(8)
    dry_intro[:b8] = lowpass_sweep(dry_intro[:b8], start_hz=920.0, end_hz=2300.0, order=3)
    intro_wet = effect_dotted_delay(dry_intro, bpm=BPM, mix=0.38, feedback=0.44, cutoff_hz=2200.0)
    intro_wet = stereo_reverb_swell(intro_wet, wet_curve=0.34, feedback=0.80, damp=0.46)

    main_wet = effect_dotted_delay(dry_main, bpm=BPM, mix=0.18, feedback=0.30, cutoff_hz=3000.0)
    main_wet = stereo_reverb_swell(main_wet, wet_curve=0.18, feedback=0.74, damp=0.44)

    # Sustained 24-bar C7 tone modulation & fatigue reduction on Full Reveal (Bars 40-64):
    # 1) Soften 3.5-6 kHz transient harshness while keeping attack crisp
    # 2) Slow 8-bar resonant formant/wah breathing arcs + slow LPF/open crossfade
    # 3) Subtle GranularMicroDelay stereo shimmer evolution
    b40, b64 = bar_to_sample(40), bar_to_sample(64)
    drop_piano = lowpass_filter(main_wet[b40:b64], cutoff_hz=3900.0, order=2)
    drop_warm = lowpass_filter(drop_piano, cutoff_hz=1550.0, order=2)
    n_drop = b64 - b40
    # Slow 8-bar cosine breathing LFO across the 24-bar drop (3 full smooth macro arcs)
    arc_lfo = (
        0.5 - 0.5 * np.cos(2.0 * np.pi * 3.0 * np.linspace(0.0, 1.0, n_drop, dtype=np.float32))
    )
    blended = (
        drop_warm * (1.0 - 0.65 * arc_lfo)[:, np.newaxis]
        + drop_piano * (0.65 * arc_lfo + 0.35)[:, np.newaxis]
    ).astype(np.float32)

    # 3 x 8-bar slow formant/wah morph arcs ("oo"->"ah", "ah"->"eh", "eh"->"oo")
    arc_len = SAMPLES_PER_BAR * 8
    arc_vowels = (("oo", "ah"), ("ah", "eh"), ("eh", "oo"))
    for a_i, (v_start, v_end) in enumerate(arc_vowels):
        a0 = a_i * arc_len
        a1 = min(n_drop, (a_i + 1) * arc_len)
        blended[a0:a1] = formant_filter_morph(
            blended[a0:a1],
            start_state=v_start,
            end_state=v_end,
            q_factor=2.4,
            mix=0.30,
            dry_highpass_hz=110.0,
        )

    gran = GranularMicroDelay(
        grain_min_ms=35.0,
        grain_max_ms=85.0,
        density=12.0,
        delay_min_ms=55.0,
        delay_max_ms=260.0,
        pitch_ratios=(1.0, 1.0, 1.5, 2.0),
        stereo_drift=0.65,
        feedback=0.18,
        mix=0.14,
        highpass_hz=320.0,
        lowpass_hz=3400.0,
        seed=8240,
    )
    main_wet[b40:b64] = gran.process(blended)

    # Live-looper beat-repeat micro-stutter on C7 piano into Bar 49 & Bar 57
    rep_step = step_to_sample(2)  # 8th-note stutter slice
    for looper_bar in (47, 55):
        s_start = bar_to_sample(looper_bar) + step_to_sample(8)
        s_end = bar_to_sample(looper_bar + 1)
        stut = effect_beat_repeat(
            main_wet[s_start:s_end], repeat_samples=rep_step, num_repeats=4, filter_rise=True
        )
        n_copy = min(s_end - s_start, stut.shape[0])
        main_wet[s_start : s_start + n_copy] = stut[:n_copy]

    # Slightly trim Peak Variation C7 level so it sits tightly with drums & bass
    main_wet[bar_to_sample(64) : bar_to_sample(72)] *= np.float32(0.88)
    # Soften upper-mid sheen on Final Variation Outro C7 (Bars 72-78)
    b72 = bar_to_sample(72)
    main_wet[b72:] = lowpass_filter(main_wet[b72:], cutoff_hz=3200.0, order=2) * np.float32(0.86)

    combined = (intro_wet + main_wet).astype(np.float32)
    return highpass_filter(combined, cutoff_hz=95.0, order=2).astype(np.float32)


# ---------------------------------------------------------------------------
# 4. French Horn Stems (Open Cinematic Swells/Lead & Stopped Nasal Stabs)
# ---------------------------------------------------------------------------


def render_horn_open_timeline() -> np.ndarray:  # pylint: disable=too-many-locals
    """Render wide open French horn swells (Breakdown/Outro) and heroic Drop lead."""
    dry_horn = make_stereo_buffer(TOTAL_SAMPLES)
    swell_roots = ("D4", "Bb3", "G3", "A3")
    swell_fifths = ("A3", "F3", "D3", "E3")

    for bar_idx in range(TOTAL_BARS):
        bar_start = bar_to_sample(bar_idx)
        bar_in_4 = bar_idx % 4

        # Intro (Bars 0-7): soft, warm low-passed open-horn root/fifth breath under C7 hint
        if bar_idx < 8:
            if bar_idx % 2 == 0:
                intro_idx = (bar_idx // 2) % 4
                dur_i = step_duration_s(30.0)
                h_root = synth_french_horn(
                    freq_of(swell_roots[intro_idx]) * 0.5,
                    duration=dur_i,
                    velocity=0.52,
                    stopped=False,
                    vibrato_depth=0.0025,
                    seed=8260 + bar_idx,
                )
                h_fifth = synth_french_horn(
                    freq_of(swell_fifths[intro_idx]),
                    duration=dur_i,
                    velocity=0.44,
                    stopped=False,
                    vibrato_depth=0.0020,
                    seed=8280 + bar_idx,
                )
                h_root = lowpass_filter(h_root, cutoff_hz=920.0, order=3)
                h_fifth = lowpass_filter(h_fifth, cutoff_hz=920.0, order=3)
                mix_into(dry_horn, h_root, bar_start, gain=0.34, pan=-0.18)
                mix_into(dry_horn, h_fifth, bar_start, gain=0.26, pan=0.18)

        # Breakdown (Bars 32-39): wide cinematic open horn swells
        elif 32 <= bar_idx < 40:
            dur_s = step_duration_s(15.5)
            h_top = synth_french_horn(
                freq_of(swell_roots[bar_in_4]),
                duration=dur_s,
                velocity=0.84,
                stopped=False,
                vibrato_depth=0.0045,
                seed=8300 + bar_idx,
            )
            h_bot = synth_french_horn(
                freq_of(swell_fifths[bar_in_4]),
                duration=dur_s,
                velocity=0.72,
                stopped=False,
                vibrato_depth=0.0038,
                seed=8350 + bar_idx,
            )
            mix_into(dry_horn, h_top, bar_start, gain=0.76, pan=-0.24)
            mix_into(dry_horn, h_bot, bar_start, gain=0.62, pan=0.24)

        # Full Reveal Drop (Bars 40-63): heroic open French horn main melody
        # (Rests during Peak Variation 64-71 so stopped-horn stabs take center stage)
        elif 40 <= bar_idx < 64:
            for m_bar, step, note_name, dur_st, vel in MAIN_MELODY_FULL:
                if m_bar != bar_in_4:
                    continue
                # Rich brass register (one octave below C7 top line: D4-Bb4)
                f_brass = freq_of(note_name) * 0.5
                h_lead = synth_french_horn(
                    f_brass,
                    duration=step_duration_s(dur_st * 1.05),
                    velocity=min(1.12, vel * 0.96),
                    stopped=False,
                    vibrato_depth=0.0042,
                    seed=8400 + bar_idx * 23 + step,
                )
                mix_into(dry_horn, h_lead, bar_start + step_to_sample(step), gain=0.78, pan=-0.10)

        # Peak Variation (Bars 64-71): low-register open horn downbeat hits matching D minor roots
        elif 64 <= bar_idx < 72:
            peak_horn_notes = ("D3", "F3", "G3", "A3")
            h_low = synth_french_horn(
                freq_of(peak_horn_notes[bar_in_4]),
                duration=step_duration_s(6.0),
                velocity=0.74,
                stopped=False,
                vibrato_depth=0.0030,
                seed=8480 + bar_idx,
            )
            mix_into(dry_horn, h_low, bar_start, gain=0.58, pan=-0.12)

        # Final Variation Outro (Bars 72-77): warm chord-tone open horn answers on step 6
        elif bar_idx >= 72:
            for m_bar, step, note_name, dur_st, vel in OUTRO_HORN_OPEN_PHRASES:
                if m_bar != bar_in_4:
                    continue
                h_ans = synth_french_horn(
                    freq_of(note_name),
                    duration=step_duration_s(dur_st),
                    velocity=vel,
                    stopped=False,
                    vibrato_depth=0.0038,
                    seed=8500 + bar_idx * 13 + step,
                )
                mix_into(dry_horn, h_ans, bar_start + step_to_sample(step), gain=0.66, pan=-0.16)

    # Dry First, Effects Last: wide stereo chorus + cinematic hall reverb swell
    widened = effect_stereo_chorus(dry_horn, rate=0.42, depth_ms=3.2, mix=0.32)
    wet_curve = np.full(TOTAL_SAMPLES, 0.24, dtype=np.float32)
    wet_curve[bar_to_sample(32) : bar_to_sample(40)] = 0.44
    wet_curve[bar_to_sample(72) :] = 0.34
    out = stereo_reverb_swell(widened, wet_curve=wet_curve, feedback=0.82, damp=0.40)
    b72 = bar_to_sample(72)
    out[b72:] = lowpass_filter(out[b72:], cutoff_hz=3100.0, order=2)
    return highpass_filter(out, cutoff_hz=110.0, order=2).astype(np.float32)


def render_horn_stopped_timeline() -> np.ndarray:  # pylint: disable=too-many-branches
    """Render distant Intro stabs, punchy Verse A stabs, Drop & Outro call-and-response."""
    dry_stopped = make_stereo_buffer(TOTAL_SAMPLES)

    for bar_idx in range(TOTAL_BARS):
        bar_start = bar_to_sample(bar_idx)
        bar_in_4 = bar_idx % 4

        # Intro (Bars 0-7): distant stopped-horn stabs
        if bar_idx < 8:
            if bar_in_4 in (1, 3):
                note_name = "A4" if bar_in_4 == 1 else "Eb4"
                h_stab = synth_french_horn(
                    freq_of(note_name),
                    duration=step_duration_s(2.4),
                    velocity=0.68,
                    stopped=True,
                    vibrato_depth=0.002,
                    seed=8600 + bar_idx,
                )
                mix_into(
                    dry_stopped,
                    h_stab,
                    bar_start + step_to_sample(10),
                    gain=0.42,
                    pan=0.35 if bar_in_4 == 1 else -0.35,
                )

        # Verse A (Bars 16-31): punchy rhythmic stopped-horn stabs
        elif 16 <= bar_idx < 32:
            for m_bar, step, note_name, dur_st, vel in STOPPED_HORN_VERSE_STABS:
                if m_bar != bar_in_4:
                    continue
                h_stab = synth_french_horn(
                    freq_of(note_name),
                    duration=step_duration_s(dur_st),
                    velocity=vel,
                    stopped=True,
                    vibrato_depth=0.0025,
                    seed=8700 + bar_idx * 19 + step,
                )
                pan = 0.28 if step < 8 else -0.28
                mix_into(dry_stopped, h_stab, bar_start + step_to_sample(step), gain=0.78, pan=pan)

        # Full Reveal Drop (40-63): call-and-response brass stabs
        elif 40 <= bar_idx < 64:
            for m_bar, step, note_name, dur_st, vel in STOPPED_HORN_DROP_CALLS:
                if m_bar != bar_in_4:
                    continue
                h_stab = synth_french_horn(
                    freq_of(note_name),
                    duration=step_duration_s(dur_st),
                    velocity=vel,
                    stopped=True,
                    vibrato_depth=0.0025,
                    seed=8800 + bar_idx * 19 + step,
                )
                mix_into(dry_stopped, h_stab, bar_start + step_to_sample(step), gain=0.80, pan=0.26)

        # Peak Variation (64-71): aggressive stopped-horn stabs trading space w/ octave-up C7
        elif 64 <= bar_idx < 72:
            for m_bar, step, note_name, dur_st, vel in STOPPED_HORN_PEAK_STABS:
                if m_bar != bar_in_4:
                    continue
                h_stab = synth_french_horn(
                    freq_of(note_name),
                    duration=step_duration_s(dur_st),
                    velocity=min(1.15, vel * 1.06),
                    stopped=True,
                    vibrato_depth=0.0020,
                    seed=8850 + bar_idx * 19 + step,
                )
                pan = -0.24 if (step % 4 < 2) else 0.24
                mix_into(dry_stopped, h_stab, bar_start + step_to_sample(step), gain=0.92, pan=pan)

        # Final Variation Outro (72-77): relaxed chord-tone nasal punctuations in C7/open-horn rests
        elif bar_idx >= 72:
            for m_bar, step, note_name, dur_st, vel in STOPPED_HORN_OUTRO_STABS:
                if m_bar != bar_in_4:
                    continue
                h_stab = synth_french_horn(
                    freq_of(note_name),
                    duration=step_duration_s(dur_st),
                    velocity=vel,
                    stopped=True,
                    vibrato_depth=0.0022,
                    seed=8880 + bar_idx * 19 + step,
                )
                pan = -0.26 if step < 8 else 0.26
                mix_into(dry_stopped, h_stab, bar_start + step_to_sample(step), gain=0.62, pan=pan)

    # Subtle dotted echo on Intro & tight room on Verse/Drop/Outro
    b8 = bar_to_sample(8)
    b72 = bar_to_sample(72)
    out = dry_stopped.copy()
    out[:b8] = effect_dotted_delay(
        dry_stopped[:b8], bpm=BPM, mix=0.42, feedback=0.46, cutoff_hz=2000.0
    )
    out[b8:] = stereo_reverb_swell(dry_stopped[b8:], wet_curve=0.14, feedback=0.70, damp=0.48)
    out[b72:] = lowpass_filter(out[b72:], cutoff_hz=3400.0, order=2)
    return out.astype(np.float32)


# ---------------------------------------------------------------------------
# 5. Baile Vocal Chops Stem
# ---------------------------------------------------------------------------


def build_intro_vocal_duck_envelope(
    num_samples: int,
    duck_db: float = -5.0,
) -> np.ndarray:
    """Build smooth -5 dB ducking envelope over Intro Bars 0-8 where stopped-horn blasts hit."""
    env = np.ones(num_samples, dtype=np.float32)
    duck_gain = float(10.0 ** (duck_db / 20.0))  # ~0.562 at -5 dB
    atk_n = max(1, int(round(0.015 * 44100)))
    rel_n = max(1, int(round(0.120 * 44100)))
    # Distant intro horn_stopped blasts hit on bars 1, 3, 5, 7 at step 10 (dur ~2.4 steps)
    for bar_idx in (1, 3, 5, 7):
        s0 = bar_to_sample(bar_idx) + step_to_sample(10)
        s1 = min(num_samples, s0 + int(round(step_duration_s(3.0) * 44100)))
        if s0 >= num_samples or s1 <= s0:
            continue
        atk_end = min(s1, s0 + atk_n)
        if atk_end > s0:
            u = np.linspace(0.0, 1.0, atk_end - s0, dtype=np.float32)
            ramp = 1.0 - (1.0 - duck_gain) * (0.5 - 0.5 * np.cos(np.pi * u))
            env[s0:atk_end] = np.minimum(env[s0:atk_end], ramp)
        env[atk_end:s1] = np.minimum(env[atk_end:s1], np.float32(duck_gain))
        rel_end = min(num_samples, s1 + rel_n)
        if rel_end > s1:
            u = np.linspace(0.0, 1.0, rel_end - s1, dtype=np.float32)
            ramp = duck_gain + (1.0 - duck_gain) * (0.5 - 0.5 * np.cos(np.pi * u))
            env[s1:rel_end] = np.minimum(env[s1:rel_end], ramp)
    return env


def render_vocal_chops_timeline() -> np.ndarray:  # pylint: disable=too-many-locals
    """Render subtle Intro chops (ducked on horn_stopped) plus Verse A & Drop/Peak hooks."""
    dry_intro = make_stereo_buffer(TOTAL_SAMPLES)
    dry_vox = make_stereo_buffer(TOTAL_SAMPLES)

    for bar_idx in range(TOTAL_BARS):
        bar_start = bar_to_sample(bar_idx)
        bar_in_4 = bar_idx % 4

        # Intro (Bars 0-7): subtle vocal chop texture for continuity
        if bar_idx < 8:
            for m_bar, step, note_name, vowel, dur_st, vel in VOCAL_CHOP_INTRO_HOOK:
                if m_bar != bar_in_4:
                    continue
                chop = synth_baile_vocal_chop(
                    freq_of(note_name),
                    duration=step_duration_s(dur_st),
                    vowel=vowel,
                    pitch_scoop_st=-2.0,
                    scoop_ms=26.0,
                    drive=1.35,
                    seed=8890 + bar_idx * 17 + step,
                )
                pan = -0.26 if (step < 8) else 0.26
                mix_into(
                    dry_intro,
                    chop,
                    bar_start + step_to_sample(step),
                    gain=0.36 * vel,
                    pan=pan,
                )
            continue

        if not ((16 <= bar_idx < 32) or (48 <= bar_idx < 72)):
            continue
        is_verse = 16 <= bar_idx < 32

        for m_bar, step, note_name, vowel, dur_st, vel in VOCAL_CHOP_VERSE_HOOK:
            if m_bar != bar_in_4:
                continue
            # Keep vocal chops sparser during Drop/Peak so Main Melody stays hero
            if not is_verse and step not in (2, 13):
                continue
            chop = synth_baile_vocal_chop(
                freq_of(note_name),
                duration=step_duration_s(dur_st),
                vowel=vowel,
                pitch_scoop_st=-2.5,
                scoop_ms=24.0,
                drive=1.65,
                seed=8900 + bar_idx * 17 + step,
            )
            pan = -0.30 if (step % 4 == 2) else 0.30
            mix_into(
                dry_vox,
                chop,
                bar_start + step_to_sample(step),
                gain=(0.68 if is_verse else 0.48) * vel,
                pan=pan,
            )

    # Dry First, Effects Last: misty dotted delay + warm LPF on Intro chops, then -5 dB horn duck
    b8 = bar_to_sample(8)
    intro_wet = effect_dotted_delay(dry_intro, bpm=BPM, mix=0.36, feedback=0.40, cutoff_hz=2100.0)
    intro_wet[:b8] = lowpass_filter(intro_wet[:b8], cutoff_hz=2200.0, order=2)
    duck_env = build_intro_vocal_duck_envelope(b8, duck_db=-5.0)
    intro_wet[:b8] *= duck_env[:, np.newaxis]

    wet = effect_dotted_delay(dry_vox, bpm=BPM, mix=0.28, feedback=0.36, cutoff_hz=2800.0)
    # Live-looper micro-stutter on vocal chops into Bar 57
    v_start = bar_to_sample(55) + step_to_sample(8)
    v_end = bar_to_sample(56)
    v_stut = effect_beat_repeat(
        wet[v_start:v_end], repeat_samples=step_to_sample(2), num_repeats=4, filter_rise=True
    )
    n_vc = min(v_end - v_start, v_stut.shape[0])
    wet[v_start : v_start + n_vc] = v_stut[:n_vc]
    combined = (intro_wet + wet).astype(np.float32)
    return highpass_filter(combined, cutoff_hz=240.0, order=2).astype(np.float32)


# ---------------------------------------------------------------------------
# 6. Musical FX Risers & Reverse Swells (Zero Water/Rain/Mist Noise)
# ---------------------------------------------------------------------------


def render_fx_risers_timeline(bank: SerraDrumBank) -> np.ndarray:
    """Render purely musical effect_reverse_swell risers (no water/rain/mist noise)."""
    fx = make_stereo_buffer(TOTAL_SAMPLES)

    # Reverse swells leading into Verse A (Bar 14-16), Drop (Bar 38-40), and Peak (Bar 63-64)
    swell_source = to_stereo(bank.snare_main) * np.float32(0.7)
    piano_hit = synth_c7_grand_piano(freq_of("D5"), duration=0.9, velocity=0.95, seed=9010)

    sw_build = effect_reverse_swell(swell_source, duration_samples=SAMPLES_PER_BAR * 2, curve=2.3)
    mix_into(fx, sw_build, bar_to_sample(14), gain=0.62)

    sw_drop = effect_reverse_swell(piano_hit, duration_samples=SAMPLES_PER_BAR * 2, curve=2.5)
    mix_into(fx, sw_drop, bar_to_sample(38), gain=0.78)

    sw_peak = effect_reverse_swell(swell_source, duration_samples=SAMPLES_PER_BAR, curve=2.2)
    mix_into(fx, sw_peak, bar_to_sample(63), gain=0.68)

    # Crisp musical crash/impact cue right on Bar 64 downbeat marking Peak Variation
    peak_crash = synth_phonk_hat(duration=0.45, open_hat=True, seed=9064)
    mix_into(fx, peak_crash, bar_to_sample(64), gain=0.52)

    return highpass_filter(fx, cutoff_hz=180.0, order=2).astype(np.float32)


def get_stem_renderers(
    bank: SerraDrumBank,
) -> dict[str, Callable[[], np.ndarray]]:
    """Return mapping of non-drum stem names to their render callables."""
    return {
        "sub_bass": render_sub_bass_timeline,
        "neuro_bass": render_neuro_bass_timeline,
        "c7_piano": render_c7_piano_timeline,
        "horn_open": render_horn_open_timeline,
        "horn_stopped": render_horn_stopped_timeline,
        "vocal_chops": render_vocal_chops_timeline,
        "fx_risers": lambda: render_fx_risers_timeline(bank),
    }


__all__ = [
    "BASS_ROOTS_PEAK",
    "INTRO_HAT_32ND_STEPS",
    "MAIN_MELODY_FULL",
    "MAIN_MELODY_HINT",
    "OUTRO_C7_VARIATION",
    "OUTRO_HORN_OPEN_PHRASES",
    "STOPPED_HORN_DROP_CALLS",
    "STOPPED_HORN_OUTRO_STABS",
    "STOPPED_HORN_PEAK_STABS",
    "STOPPED_HORN_VERSE_STABS",
    "SerraDrumBank",
    "VERSE_SECONDARY_CHORDS",
    "VOCAL_CHOP_INTRO_HOOK",
    "VOCAL_CHOP_VERSE_HOOK",
    "build_drum_bank",
    "build_intro_vocal_duck_envelope",
    "get_stem_renderers",
    "render_c7_piano_timeline",
    "render_drums_timeline",
    "render_fx_risers_timeline",
    "render_horn_open_timeline",
    "render_horn_stopped_timeline",
    "render_neuro_bass_timeline",
    "render_sub_bass_timeline",
    "render_vocal_chops_timeline",
]
