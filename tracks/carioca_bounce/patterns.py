# SPDX-License-Identifier: CC-BY-SA-4.0
# Copyright 2026 Dustin Massop
"""Funky Carioca Bounce pattern generators exercising all Batch 5 groovebox & DSP features."""

from __future__ import annotations

import numpy as np

from groovebox import (
    CARIOCA_TIMING_OFFSETS_MS,
    GlideBassNote,
    GlideBassSequencer,
    HarmonyTrack,
    VelocityRoundRobinVoice,
    carioca_groove_pocket,
    chop_gate_pattern,
    euclidean_pattern,
    render_choke_group,
)
from synth import (
    effect_dotted_delay,
    effect_stereo_chorus,
    highpass_filter,
    lowpass_filter,
    make_stereo_buffer,
    mix_into,
    parallel_drum_glue,
    soft_clip,
    stereo_reverb_swell,
    synth_80s_polysynth,
    synth_atabaque_tom,
    synth_baile_kick,
    synth_cuica_perc,
    synth_epiano_chord,
    synth_pancadao_snare,
    synth_phonk_hat,
    synth_tamborzao_perc,
    transient_shaper,
)
from tracks.carioca_bounce.config import (
    BASE_BPM,
    CHORD_PROGRESSION,
    SAMPLE_RATE,
    VariantConfig,
    freq_of,
)

# ---------------------------------------------------------------------------
# 1. Drums (`drums_carioca`): Baile kick + pancadao snare + tamborzao rim/tom
#    shaped by carioca_groove_pocket, VelocityRoundRobinVoice, transient_shaper,
#    and parallel_drum_glue.
# ---------------------------------------------------------------------------


def drums_carioca_loop(  # pylint: disable=too-many-locals,too-many-branches,too-many-statements
    cfg: VariantConfig,
    *,
    bars: int = 4,
    mode: str = "main",
    seed: int = 9101,
) -> np.ndarray:
    """Render funky 4-bar Carioca bounce drum kit with asymmetric micro-swing pocket."""
    spb = cfg.base_samples_per_bar
    total_samples = bars * spb
    buf = make_stereo_buffer(total_samples)

    kick_base = synth_baile_kick(duration=0.27, drive=2.15, seed=seed + 1, sample_rate=SAMPLE_RATE)
    snare_base = synth_pancadao_snare(duration=0.21, drive=1.95, seed=seed + 2, sample_rate=SAMPLE_RATE)
    rim_base = synth_tamborzao_perc(pitch_hz=265.0, duration=0.11, style="rim", sample_rate=SAMPLE_RATE)
    tom_hi = synth_atabaque_tom(pitch_hz=146.8, duration=0.18, drive=1.50, seed=seed + 3, sample_rate=SAMPLE_RATE)

    rr_kick = VelocityRoundRobinVoice(
        kick_base, layers=4, pitch_cents=7.0, lpf_min_hz=4800.0, lpf_max_hz=16500.0, seed=seed + 11
    )
    rr_snare = VelocityRoundRobinVoice(
        snare_base, layers=4, pitch_cents=12.0, lpf_min_hz=4200.0, lpf_max_hz=15500.0, seed=seed + 12
    )
    rr_rim = VelocityRoundRobinVoice(
        rim_base, layers=4, pitch_cents=14.0, lpf_min_hz=3200.0, lpf_max_hz=14000.0, seed=seed + 13
    )
    rr_tom = VelocityRoundRobinVoice(
        tom_hi, layers=3, pitch_cents=10.0, lpf_min_hz=2800.0, lpf_max_hz=12500.0, seed=seed + 14
    )

    for b in range(bars):
        base_step = b * 16
        is_turnaround = (b % 4 == 3) and mode in ("main", "climax")

        if mode == "intro":
            kick_steps = (0, 6, 10)
            snare_steps = (4, 12)
            rim_steps = (3, 7, 11, 14)
            tom_steps = (3, 14)
        elif mode == "outro":
            kick_steps = (0, 6, 8)
            snare_steps = (12,)
            rim_steps = (3, 6, 11, 14)
            tom_steps = (3, 14)
        elif mode == "climax":
            # Driving Carioca tamborzao + double-bounce syncopation
            kick_steps = (0, 3, 6, 8, 10, 14) if not is_turnaround else (0, 3, 6, 8, 10, 12, 14)
            snare_steps = (4, 12) if not is_turnaround else (4, 11, 12, 14, 15)
            rim_steps = (2, 3, 7, 9, 11, 14, 15)
            tom_steps = (3, 6, 11, 14)
        else:
            # Upbeat bouncy Carioca groove ("main" / "groove")
            kick_steps = (0, 3, 6, 10, 14) if (b % 2 == 0) else (0, 3, 6, 8, 10)
            snare_steps = (4, 12) if not is_turnaround else (4, 12, 14, 15)
            rim_steps = (3, 7, 11, 14)
            tom_steps = (3, 14) if (b % 2 == 0) else (3, 11, 14)

        k_pocket = carioca_groove_pocket(
            [base_step + s for s in kick_steps], spb, intensity=0.95, jitter_ms=1.2, seed=seed + 100 + b
        )
        for pos, vel_m in k_pocket:
            if pos < total_samples:
                hit = rr_kick.hit(velocity=min(1.0, vel_m))
                mix_into(buf, hit, pos, gain=0.96 * vel_m, pan=0.0)

        s_pocket = carioca_groove_pocket(
            [base_step + s for s in snare_steps], spb, intensity=0.92, jitter_ms=1.4, seed=seed + 200 + b
        )
        for s_idx, (pos, vel_m) in enumerate(s_pocket):
            if pos < total_samples:
                vel_scale = 0.88 if (is_turnaround and s_idx >= 2) else 1.0
                hit = rr_snare.hit(velocity=min(1.0, vel_m * vel_scale))
                mix_into(buf, hit, pos, gain=0.84 * vel_m * vel_scale, pan=0.03 if s_idx % 2 else -0.03)

        r_pocket = carioca_groove_pocket(
            [base_step + s for s in rim_steps], spb, intensity=1.05, jitter_ms=1.6, seed=seed + 300 + b
        )
        for r_idx, (pos, vel_m) in enumerate(r_pocket):
            if pos < total_samples:
                hit = rr_rim.hit(velocity=min(1.0, vel_m * 0.85))
                mix_into(buf, hit, pos, gain=0.52 * vel_m, pan=-0.22 if r_idx % 2 == 0 else 0.24)

        t_pocket = carioca_groove_pocket(
            [base_step + s for s in tom_steps], spb, intensity=1.00, jitter_ms=1.3, seed=seed + 400 + b
        )
        for t_idx, (pos, vel_m) in enumerate(t_pocket):
            if pos < total_samples:
                hit = rr_tom.hit(velocity=min(1.0, vel_m * 0.90))
                mix_into(buf, hit, pos, gain=0.46 * vel_m, pan=0.18 if t_idx % 2 == 0 else -0.16)

    shaped = transient_shaper(buf, attack_boost=0.34, sustain_cut=0.18, sample_rate=SAMPLE_RATE)
    glued = parallel_drum_glue(shaped, threshold_db=-17.0, ratio=4.2, wet=0.30, sample_rate=SAMPLE_RATE)
    return glued.astype(np.float32)


# ---------------------------------------------------------------------------
# 2. Funk Percussion (`perc_funk`): Syncopated atabaque toms, expressive cuica
#    whoops/squeaks, Euclidean two-tone agogo bells & choked hi-hats.
# ---------------------------------------------------------------------------


def perc_funk_loop(  # pylint: disable=too-many-arguments,too-many-locals,too-many-branches
    cfg: VariantConfig,
    harmony: HarmonyTrack,
    *,
    bars: int = 4,
    bar_offset: int = 0,
    mode: str = "main",
    seed: int = 9201,
) -> np.ndarray:
    """Render Afro-Brazilian street-funk percussion: atabaque, cuica, agogo & choked hats."""
    spb = cfg.base_samples_per_bar
    total_samples = bars * spb
    buf = make_stereo_buffer(total_samples)

    atab_lo = synth_atabaque_tom(pitch_hz=98.0, duration=0.25, drive=1.55, seed=seed + 1, sample_rate=SAMPLE_RATE)
    atab_hi = synth_atabaque_tom(pitch_hz=146.8, duration=0.20, drive=1.50, seed=seed + 2, sample_rate=SAMPLE_RATE)
    hat_closed = synth_phonk_hat(duration=0.052, open_hat=False, seed=seed + 3, sample_rate=SAMPLE_RATE)
    hat_open = synth_phonk_hat(duration=0.20, open_hat=True, seed=seed + 4, sample_rate=SAMPLE_RATE)

    rr_atab_lo = VelocityRoundRobinVoice(atab_lo, layers=3, pitch_cents=11.0, seed=seed + 11)
    rr_atab_hi = VelocityRoundRobinVoice(atab_hi, layers=3, pitch_cents=12.0, seed=seed + 12)
    rr_hat_c = VelocityRoundRobinVoice(
        hat_closed, layers=4, pitch_cents=10.0, lpf_min_hz=7200.0, lpf_max_hz=17500.0, seed=seed + 13
    )

    hat_events: list[tuple[int, np.ndarray, float, float]] = []
    agogo_steps = euclidean_pattern(5 if mode != "climax" else 7, 16, rotation=1)

    for b in range(bars):
        base_step = b * 16
        bar_num = bar_offset + b + 1

        # 1) Syncopated atabaque tamborzao bounce (1, 1a, 2&, 3, 4&)
        atab_pattern = (
            (0, "lo", 0.72, -0.22),
            (3, "hi", 0.90, 0.26),
            (6, "lo", 0.86, -0.24),
            (11, "hi", 0.80, 0.28),
            (14, "hi", 0.92, 0.20),
        )
        a_pocket = carioca_groove_pocket(
            [base_step + s for s, *_ in atab_pattern], spb, intensity=1.05, jitter_ms=1.4, seed=seed + 100 + b
        )
        for (pos, vel_m), (_, kind, g_val, pan) in zip(a_pocket, atab_pattern):
            if pos < total_samples:
                hit = (rr_atab_lo if kind == "lo" else rr_atab_hi).hit(velocity=min(1.0, vel_m))
                mix_into(buf, hit, pos, gain=0.66 * g_val * vel_m, pan=pan)

        # 2) Two-tone agogo bells via Euclidean E(5,16) / E(7,16) locked to track harmony
        if mode in ("main", "climax", "break"):
            ag_pocket = carioca_groove_pocket(
                [base_step + int(s) for s in agogo_steps], spb, intensity=0.95, jitter_ms=1.0, seed=seed + 200 + b
            )
            root_ag = freq_of("G5")
            for a_idx, (pos, vel_m) in enumerate(ag_pocket):
                if pos < total_samples:
                    style = "agogo_high" if (a_idx % 2 == 1) else "agogo_low"
                    ag_hit = synth_cuica_perc(
                        root_ag,
                        duration=0.125,
                        style=style,
                        agogo_interval_st=5.0,
                        drive=1.35,
                        seed=seed + 300 + b * 19 + a_idx,
                        sample_rate=SAMPLE_RATE,
                    )
                    mix_into(
                        buf,
                        ag_hit,
                        pos,
                        gain=(0.42 if mode == "climax" else 0.34) * vel_m,
                        pan=0.38 if style == "agogo_high" else -0.34,
                    )

        # 3) Expressive cuica friction-drum whoops & squeaks (call-and-response funk smile!)
        if mode in ("main", "climax", "break"):
            cuica_plan = (
                ((2, "cuica_whoop", 67, 5.0, 0.17, -0.32), (10, "cuica_squeak", 70, 4.0, 0.12, 0.34))
                if (b % 2 == 0)
                else ((6, "cuica_whoop", 72, 5.0, 0.16, 0.30), (14, "cuica_squeak", 74, 3.5, 0.12, -0.28))
            )
            c_pocket = carioca_groove_pocket(
                [base_step + s for s, *_ in cuica_plan], spb, intensity=0.90, jitter_ms=1.1, seed=seed + 400 + b
            )
            for c_idx, ((pos, vel_m), (_, c_style, midi_hint, bend, dur_s, pan)) in enumerate(
                zip(c_pocket, cuica_plan)
            ):
                if pos < total_samples:
                    snapped = harmony.snap_to_harmony(midi_hint, bar_num, mode="chord_or_scale")
                    c_hz = float(440.0 * (2.0 ** ((snapped - 69) / 12.0)))
                    c_hit = synth_cuica_perc(
                        c_hz,
                        duration=dur_s,
                        style=c_style,
                        bend_semitones=bend,
                        drive=1.42,
                        seed=seed + 500 + b * 23 + c_idx,
                        sample_rate=SAMPLE_RATE,
                    )
                    mix_into(buf, c_hit, pos, gain=(0.56 if mode == "climax" else 0.46) * vel_m, pan=pan)

        # 4) Choked hi-hat groove (open hats on & of 2 and & of 4, choked cleanly by next closed hat)
        hat_grid = list(range(0, 16, 1 if mode == "climax" else 2))
        if mode != "climax":
            # Add bouncy 16th pickup ghosts
            hat_grid = sorted(set(hat_grid + [3, 7, 11, 15]))
        open_set = {6, 14} if mode != "intro" else {14}
        h_pocket = carioca_groove_pocket(
            [base_step + s for s in hat_grid], spb, intensity=0.92, jitter_ms=1.3, seed=seed + 600 + b
        )
        for s_in_bar, (pos, vel_m) in zip(hat_grid, h_pocket):
            if pos >= total_samples:
                continue
            if s_in_bar in open_set:
                hat_events.append((pos, hat_open, 0.42 * vel_m, 0.24))
            else:
                hh = rr_hat_c.hit(velocity=min(1.0, vel_m * 0.85))
                hat_events.append((pos, hh, 0.34 * vel_m, -0.20 if (s_in_bar % 4 == 0) else 0.18))

    choked_hats = render_choke_group(hat_events, total_samples, choke_fade_ms=4.5, sample_rate=SAMPLE_RATE)
    buf += choked_hats
    return buf.astype(np.float32)


# ---------------------------------------------------------------------------
# 3 & 4. Rubbery Pitch-Gliding 808 Sub (`sub_glide`) & Harmonic Mid-Growl
#        (`mid_growl`) via GlideBassSequencer
# ---------------------------------------------------------------------------

# 4-bar funky G Dorian / Minor gliding 808 patterns (Gm9 -> C9 -> Ebmaj7 -> D7#9)
# Each bar has rubbery portamento slides and +12 st / +7 st funk octave bounce scoops!
BASS_LINE_MAIN: tuple[GlideBassNote, ...] = (
    # Bar 1: Gm9 (G1 -> upward +12st funk bounce scoop -> glide to Bb1 -> G1)
    GlideBassNote(0.0, "G1", 3.0, 1.00, 0.0, 0.0),
    GlideBassNote(3.0, "G1", 3.0, 0.96, 26.0, 12.0, 52.0, 0.0),
    GlideBassNote(6.0, "Bb1", 4.0, 0.94, 42.0, 0.0),
    GlideBassNote(10.0, "G1", 4.0, 0.98, 36.0, 7.0, 48.0, 0.58),
    GlideBassNote(14.0, "F1", 2.0, 0.92, 34.0, 0.0),
    # Bar 2: C9 (C2 -> funky glide to G1 -> C2 octave bounce -> Bb1 pickup)
    GlideBassNote(16.0, "C2", 3.0, 1.00, 38.0, 0.0),
    GlideBassNote(19.0, "G1", 3.0, 0.95, 40.0, 12.0, 46.0, 0.0),
    GlideBassNote(22.0, "C2", 4.0, 0.96, 34.0, 0.0),
    GlideBassNote(26.0, "Bb1", 4.0, 0.92, 44.0, 7.0, 45.0, 0.60),
    GlideBassNote(30.0, "C2", 2.0, 0.94, 30.0, 0.0),
    # Bar 3: Ebmaj7 (Eb2 -> glide down to Bb1 -> Eb2 scoop bounce -> D2)
    GlideBassNote(32.0, "Eb2", 3.0, 1.00, 36.0, 0.0),
    GlideBassNote(35.0, "Bb1", 3.0, 0.95, 44.0, 7.0, 48.0, 0.0),
    GlideBassNote(38.0, "Eb2", 4.0, 0.96, 36.0, 0.0),
    GlideBassNote(42.0, "D2", 4.0, 0.92, 38.0, -7.0, 46.0, 0.62),
    GlideBassNote(46.0, "C2", 2.0, 0.94, 32.0, 0.0),
    # Bar 4: D7#9 (D2 -> funky +12st drop-back scoop -> A1 -> F1 glide up to G1)
    GlideBassNote(48.0, "D2", 3.0, 1.00, 32.0, 0.0),
    GlideBassNote(51.0, "A1", 3.0, 0.96, 42.0, 12.0, 50.0, 0.0),
    GlideBassNote(54.0, "D2", 4.0, 0.95, 38.0, 0.0),
    GlideBassNote(58.0, "F1", 4.0, 0.94, 48.0, 7.0, 54.0, 0.55),
    GlideBassNote(62.0, "F#1", 2.0, 0.96, 36.0, 0.0),
)

BASS_LINE_BOUNCE_CLIMAX: tuple[GlideBassNote, ...] = (
    # Extra bouncy double-scoop climax variation
    GlideBassNote(0.0, "G1", 3.0, 1.00, 0.0, 0.0),
    GlideBassNote(3.0, "G1", 2.0, 0.98, 24.0, 12.0, 44.0, 0.0),
    GlideBassNote(5.0, "D2", 1.0, 0.92, 28.0, 0.0),
    GlideBassNote(6.0, "Bb1", 4.0, 0.96, 38.0, 7.0, 46.0, 0.56),
    GlideBassNote(10.0, "G1", 4.0, 0.98, 34.0, 12.0, 52.0, 0.58),
    GlideBassNote(14.0, "A1", 2.0, 0.94, 30.0, 0.0),
    GlideBassNote(16.0, "C2", 3.0, 1.00, 36.0, 0.0),
    GlideBassNote(19.0, "G1", 3.0, 0.96, 40.0, 12.0, 48.0, 0.0),
    GlideBassNote(22.0, "C2", 4.0, 0.98, 34.0, 7.0, 44.0, 0.55),
    GlideBassNote(26.0, "Bb1", 4.0, 0.94, 44.0, 0.0),
    GlideBassNote(30.0, "D2", 2.0, 0.95, 34.0, 0.0),
    GlideBassNote(32.0, "Eb2", 3.0, 1.00, 38.0, 0.0),
    GlideBassNote(35.0, "Bb1", 3.0, 0.96, 44.0, 12.0, 48.0, 0.0),
    GlideBassNote(38.0, "Eb2", 4.0, 0.98, 36.0, 0.0),
    GlideBassNote(42.0, "D2", 4.0, 0.95, 36.0, 7.0, 44.0, 0.58),
    GlideBassNote(46.0, "C2", 2.0, 0.94, 32.0, 0.0),
    GlideBassNote(48.0, "D2", 3.0, 1.00, 32.0, 0.0),
    GlideBassNote(51.0, "A1", 3.0, 0.96, 40.0, 12.0, 50.0, 0.0),
    GlideBassNote(54.0, "F1", 4.0, 0.96, 46.0, 7.0, 52.0, 0.52),
    GlideBassNote(58.0, "D2", 4.0, 0.98, 42.0, 12.0, 48.0, 0.58),
    GlideBassNote(62.0, "F#1", 2.0, 0.98, 36.0, 0.0),
)


def bass_glide_pair_4bars(
    cfg: VariantConfig,
    *,
    climax: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Render phase-locked (sub_glide < 115 Hz mono, mid_growl 120-550 Hz) 4-bar clips."""
    seq = GlideBassSequencer(
        cfg.base_samples_per_bar,
        steps_per_bar=16,
        default_glide_ms=36.0,
        punch_hz=92.0,
        punch_ms=18.0,
        sub_cutoff_hz=114.0,
        harmonics_mix=0.14,
        drive=1.26,
        sample_rate=SAMPLE_RATE,
    )
    notes = BASS_LINE_BOUNCE_CLIMAX if climax else BASS_LINE_MAIN
    sub = seq.render_sub(
        notes,
        bars=4,
        mono_stereo=True,
        timing_offsets_ms=CARIOCA_TIMING_OFFSETS_MS,
        groove_intensity=0.72,
    )
    mid = seq.render_mid_growl(
        notes,
        bars=4,
        hp_hz=122.0,
        lp_hz=545.0,
        drive=2.75 if climax else 2.40,
        detune_cents=8.0,
        timing_offsets_ms=CARIOCA_TIMING_OFFSETS_MS,
        groove_intensity=0.72,
    )
    return sub.astype(np.float32), mid.astype(np.float32)


# ---------------------------------------------------------------------------
# 5. Vocal-Formant Chops (`vocal_chops`): HarmonyTrack-locked percussive hooks
#    via synth_baile_vocal_chop + chop_gate_pattern + effect_dotted_delay
# ---------------------------------------------------------------------------


def vocal_chops_loop(  # pylint: disable=too-many-arguments,too-many-locals
    cfg: VariantConfig,
    harmony: HarmonyTrack,
    *,
    bars: int = 4,
    bar_offset: int = 0,
    mode: str = "main",
    seed: int = 9301,
) -> np.ndarray:
    """Render catchy, syncopated HarmonyTrack-locked vocal-formant chops with dotted delay."""
    spb = cfg.base_samples_per_bar
    # Upbeat, singable 4-bar G Dorian funk hook (step, midi_note, vowel, vel, dur_steps, pan)
    if mode == "climax":
        raw_events = (
            # Bar 1 (Gm9): upbeat syncopated "ah-eh-oh-ee!" bounce
            (0, 74, "ah", 0.98, 1.5, -0.22),
            (3, 77, "eh", 0.94, 1.2, 0.24),
            (6, 79, "oh", 1.00, 1.8, -0.18),
            (10, 77, "ah", 0.90, 1.2, 0.20),
            (14, 79, "ee", 0.96, 1.4, 0.0),
            # Bar 2 (C9): bright Dorian E5 sparkle!
            (16, 76, "eh", 0.96, 1.5, 0.24),
            (19, 79, "ah", 0.95, 1.4, -0.24),
            (22, 81, "ee", 1.00, 1.8, 0.16),
            (27, 79, "oh", 0.92, 1.4, -0.20),
            # Bar 3 (Ebmaj7): buoyant callout
            (32, 74, "oh", 0.96, 1.6, -0.26),
            (35, 77, "ah", 0.94, 1.3, 0.22),
            (38, 79, "eh", 0.98, 1.8, -0.14),
            (43, 82, "ee", 0.96, 1.5, 0.26),
            # Bar 4 (D7#9): crisp hype turnaround with breathing room on beat 4
            (48, 81, "ah", 0.98, 1.4, -0.18),
            (51, 79, "eh", 0.94, 1.2, 0.22),
            (54, 77, "oh", 0.96, 1.5, -0.16),
            (58, 74, "ee", 0.98, 1.8, 0.0),
        )
        gate = "x.xx.xx.x.xx.xx."
    elif mode == "sparse":
        raw_events = (
            (0, 67, "ah", 0.90, 1.6, -0.20),
            (6, 70, "eh", 0.88, 1.4, 0.22),
            (19, 72, "oh", 0.92, 1.6, -0.18),
            (26, 74, "ee", 0.90, 1.5, 0.20),
            (35, 70, "ah", 0.88, 1.6, -0.22),
            (42, 74, "oh", 0.92, 1.5, 0.22),
            (51, 72, "eh", 0.90, 1.4, -0.16),
            (58, 74, "ee", 0.94, 1.6, 0.0),
        )
        gate = (1,) * 16
    else:
        # Main catchy funky hook (~55% breathing space so groove shines)
        raw_events = (
            # Bar 1 (Gm9)
            (0, 67, "ah", 0.95, 1.5, -0.20),
            (3, 70, "eh", 0.92, 1.2, 0.22),
            (6, 74, "oh", 0.98, 1.8, -0.16),
            (11, 72, "ee", 0.90, 1.2, 0.24),
            # Bar 2 (C9 - Dorian E4!)
            (16, 76, "eh", 0.94, 1.6, 0.20),
            (19, 74, "ah", 0.92, 1.2, -0.22),
            (22, 72, "oh", 0.96, 1.6, 0.16),
            # Bar 3 (Ebmaj7)
            (32, 70, "oh", 0.94, 1.5, -0.22),
            (35, 74, "ah", 0.94, 1.4, 0.24),
            (38, 77, "ee", 0.98, 1.8, -0.14),
            # Bar 4 (D7#9)
            (48, 74, "ah", 0.96, 1.4, -0.18),
            (51, 72, "eh", 0.92, 1.2, 0.20),
            (54, 70, "oh", 0.94, 1.5, -0.12),
            (58, 74, "ee", 0.96, 1.6, 0.0),
        )
        gate = "x.xx.xx.x.xx.xx."

    # Lock every chop pitch via HarmonyTrack
    locked_events = []
    for step, midi_note, vowel, vel, dur_steps, pan in raw_events:
        if step >= bars * 16:
            continue
        bar_num = bar_offset + (step // 16) + 1
        snapped = harmony.snap_to_harmony(midi_note, bar_num, mode="chord_or_scale")
        locked_events.append((step, snapped, vowel, vel, dur_steps, pan))

    dry_chops = chop_gate_pattern(
        locked_events,
        spb,
        gate_steps=gate,
        bars=bars,
        duty_cycle=0.76,
        attack_ms=3.0,
        release_ms=9.0,
        swing_intensity=0.88,
        pitch_scoop_st=-3.0,
        drive=1.68,
        seed=seed,
        sample_rate=SAMPLE_RATE,
    )
    # Dotted-eighth stereo throw echoes for infectious Rio street-dance space
    wet = effect_dotted_delay(
        dry_chops,
        bpm=float(BASE_BPM),
        mix=0.28 if mode != "sparse" else 0.36,
        feedback=0.38,
        cutoff_hz=2600.0,
        sample_rate=SAMPLE_RATE,
    )
    return (soft_clip(wet, drive=1.12) * np.float32(0.86)).astype(np.float32)


# ---------------------------------------------------------------------------
# 6. Funk Keys (`funk_keys`): Groovy electric-piano / clav-style chord stabs
#    (synth_80s_polysynth + synth_epiano_chord + effect_stereo_chorus) & swells
# ---------------------------------------------------------------------------


def funk_keys_loop(  # pylint: disable=too-many-locals
    cfg: VariantConfig,
    *,
    bars: int = 4,
    mode: str = "stabs",
    seed: int = 9401,
) -> np.ndarray:
    """Render warm funky EP / clav chord stabs or lush breakdown reverb swells."""
    spb = cfg.base_samples_per_bar
    total_samples = bars * spb
    buf = make_stereo_buffer(total_samples)

    if mode == "swell":
        # Lush breakdown pad chords blooming through stereo_reverb_swell
        for b in range(bars):
            _, tones, _ = CHORD_PROGRESSION[b % len(CHORD_PROGRESSION)]
            freqs = tuple(freq_of(n) for n in tones)
            dur_s = cfg.base_step_duration_s(15.5)
            ep = synth_epiano_chord(freqs, duration=dur_s, cutoff_hz=2300.0, sample_rate=SAMPLE_RATE)
            poly = synth_80s_polysynth(freqs, duration=dur_s, velocity=0.72, sample_rate=SAMPLE_RATE)
            blend = ep * np.float32(0.58) + poly * np.float32(0.46)
            mix_into(buf, blend, b * spb, gain=0.82, pan=0.0)
        chorused = effect_stereo_chorus(buf, rate=0.58, depth_ms=3.6, mix=0.42, sample_rate=SAMPLE_RATE)
        wet_curve = np.linspace(0.24, 0.52, total_samples, dtype=np.float32)
        swelled = stereo_reverb_swell(
            chorused, wet_curve=wet_curve, feedback=0.82, damp=0.40, sample_rate=SAMPLE_RATE
        )
        return highpass_filter(swelled, 200.0, order=2, sample_rate=SAMPLE_RATE).astype(np.float32)

    # Groovy syncopated clav/EP funk stabs aligned to Carioca micro-swing
    stab_plan = (
        ((0, 2.2, 0.94), (3, 1.3, 0.82), (6, 2.0, 0.90), (11, 1.4, 0.84), (14, 1.5, 0.88))
        if mode == "climax"
        else ((0, 2.4, 0.92), (6, 2.0, 0.88), (11, 1.4, 0.82), (14, 1.4, 0.84))
    )

    for b in range(bars):
        _, tones, _ = CHORD_PROGRESSION[b % len(CHORD_PROGRESSION)]
        freqs = tuple(freq_of(n) for n in tones)
        base_step = b * 16
        pocket = carioca_groove_pocket(
            [base_step + s for s, _, _ in stab_plan],
            spb,
            intensity=0.86,
            jitter_ms=1.0,
            seed=seed + 100 + b,
        )
        for st_idx, ((pos, vel_m), (_, dur_steps, vel)) in enumerate(zip(pocket, stab_plan)):
            if pos >= total_samples:
                continue
            dur_s = max(0.09, cfg.base_step_duration_s(dur_steps))
            ep = synth_epiano_chord(freqs, duration=dur_s, cutoff_hz=2800.0, sample_rate=SAMPLE_RATE)
            poly = synth_80s_polysynth(
                freqs, duration=dur_s, velocity=float(np.clip(vel * vel_m, 0.45, 0.98)), sample_rate=SAMPLE_RATE
            )
            stab = ep * np.float32(0.56) + poly * np.float32(0.52)
            # Crisp clav-like snappy decay taper
            n_st = stab.shape[0]
            t_st = np.arange(n_st, dtype=np.float32) / float(SAMPLE_RATE)
            clav_env = np.minimum(1.0, t_st / 0.004) * np.exp(-t_st / max(0.08, dur_s * 0.65))
            fade = min(n_st // 4, int(0.014 * SAMPLE_RATE))
            if fade > 1:
                clav_env[-fade:] *= np.linspace(1.0, 0.0, fade, dtype=np.float32)
            stab = stab * clav_env[:, np.newaxis]
            pan = -0.18 if (st_idx % 2 == 0) else 0.18
            mix_into(buf, stab, pos, gain=0.80 * vel * vel_m, pan=pan)

    chorused = effect_stereo_chorus(buf, rate=0.68, depth_ms=3.2, mix=0.40, sample_rate=SAMPLE_RATE)
    clean = highpass_filter(chorused, 220.0, order=2, sample_rate=SAMPLE_RATE)
    clean = lowpass_filter(clean, 5600.0, order=2, sample_rate=SAMPLE_RATE)
    return (soft_clip(clean, drive=1.18) * np.float32(0.86)).astype(np.float32)


__all__ = [
    "BASS_LINE_BOUNCE_CLIMAX",
    "BASS_LINE_MAIN",
    "bass_glide_pair_4bars",
    "drums_carioca_loop",
    "funk_keys_loop",
    "perc_funk_loop",
    "vocal_chops_loop",
]
