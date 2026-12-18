# SPDX-License-Identifier: CC-BY-SA-4.0
# Copyright 2026 Dustin Massop
"""Canopy Glitch patterns: 140 BPM dubstep/chip drums, wobble+retro bass, tracker lead & arps."""
# pylint: disable=too-many-lines,too-many-locals,too-many-arguments,line-too-long,too-many-statements,too-many-branches

from __future__ import annotations

import numpy as np

from groovebox import (
    CallResponseSequencer,
    ChipArpSequencer,
    PatternMutator,
    PhraseSlot,
    StepEvent,
    TrackerEffectSequencer,
    TrackerStepEvent,
    VelocityRoundRobinVoice,
    euclidean_pattern,
    humanize_grid,
    render_choke_group,
    render_note_repeat,
    render_step_sequence,
    sync_lfo,
)
from synth import (
    adsr_envelope,
    bandpass_filter,
    biquad_bandpass,
    bus_soft_clip,
    effect_dotted_delay,
    effect_reverse_swell,
    effect_stereo_chorus,
    formant_filter_morph,
    highpass_filter,
    highpass_sweep,
    lowpass_filter,
    make_stereo_buffer,
    mix_into,
    multiband_split,
    parallel_drum_glue,
    resonant_lowpass,
    slice_and_reverse,
    soft_clip,
    stereo_reverb_swell,
    stereo_width_sculpt,
    synth_8bit_click,
    synth_8bit_kick,
    synth_fm_bass,
    synth_glitch_snare_hat,
    synth_harmony_pad,
    synth_kalimba_tine,
    synth_nes_triangle_bass,
    synth_opl_fm_bell,
    synth_pulse_duty_lead,
    synth_sub_bass,
    synth_trap_hihat,
    synth_warm_minor_pad,
    synth_wood_xylophone,
    to_stereo,
    transient_shaper,
)
from tracks.canopy_glitch.config import (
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
# Melodic Lead Motifs (`retro_lead`: 1980-1995 F Minor / Phrygian Jungle Stage)
# Format: (step, note, duration_steps, velocity, tracker_effect, duty)
# Deliberate breathing rests at ends of phrases leave open air for `chip_arp_sparkle`.
# ---------------------------------------------------------------------------

LeadRow = tuple[float, str, float, float, str | None, float]

# Core urgent, catchy 4-bar minor/Phrygian jungle stage motif
RETRO_STAGE_MOTIF_4BAR: tuple[LeadRow, ...] = (
    # Bar 1 (Fm9): urgent F5 -> Ab5 -> C6 leap dipping into Phrygian Gb5
    (0.0, "F5", 2.0, 1.00, None, 0.25),
    (2.0, "Ab5", 2.0, 1.02, None, 0.25),
    (4.0, "C6", 3.6, 1.08, None, 0.125),
    (8.0, "Gb5", 2.0, 1.04, None, 0.125),
    (10.0, "F5", 2.0, 0.98, None, 0.25),
    (12.0, "Eb5", 2.0, 0.94, None, 0.25),
    # Bar 2 (Dbmaj7): answering climb + 4-step breathing gap [28..32] for chip_arp_sparkle
    (16.0, "Db5", 2.0, 0.98, None, 0.25),
    (18.0, "F5", 2.0, 1.02, None, 0.25),
    (20.0, "Ab5", 3.8, 1.06, None, 0.125),
    (24.0, "C6", 2.0, 1.06, "324", 0.125),
    (26.0, "Bb5", 2.0, 0.96, None, 0.25),
    # Bar 3 (Bbm7): descending syncopated tension across the canopy
    (32.0, "Bb5", 3.0, 1.04, None, 0.125),
    (35.0, "Ab5", 1.0, 0.96, None, 0.25),
    (36.0, "Gb5", 2.0, 1.02, None, 0.125),
    (38.0, "F5", 2.0, 1.00, None, 0.25),
    (40.0, "Db5", 3.6, 0.98, None, 0.25),
    (44.0, "F5", 2.0, 1.02, None, 0.25),
    # Bar 4 (C7sus4): urgent 16-bit turnaround w/ 3xx slide, E92 retrigger & 037 arp blur
    (48.0, "G5", 2.0, 1.02, None, 0.25),
    (50.0, "C6", 2.0, 1.06, "328", 0.125),
    (52.0, "Bb5", 2.0, 1.00, None, 0.25),
    (54.0, "G5", 2.0, 1.00, None, 0.25),
    (56.0, "F5", 2.4, 1.06, "E92", 0.125),
    (60.0, "Gb5", 2.6, 1.08, "037", 0.125),
)

# Drop I (8 bars): 4-bar stage motif + responsive Bar 5-8 call-and-response variation
RETRO_DROP1_8BAR: tuple[LeadRow, ...] = (
    *RETRO_STAGE_MOTIF_4BAR,
    # Bar 5 (Fm9): punchy high C6 hook w/ 037 tracker chord blur
    (64.0, "C6", 2.0, 1.08, "037", 0.125),
    (66.0, "Ab5", 2.0, 1.00, None, 0.25),
    (68.0, "F5", 3.6, 1.04, None, 0.25),
    (72.0, "Gb5", 2.0, 1.06, "324", 0.125),
    (74.0, "Ab5", 2.4, 1.02, None, 0.25),
    # Bar 6 (Dbmaj7): singing Db6 peak + breathing gap [90..96]
    (80.0, "Db6", 3.8, 1.10, None, 0.125),
    (84.0, "C6", 2.0, 1.04, None, 0.25),
    (86.0, "Ab5", 3.6, 1.02, None, 0.25),
    # Bar 7 (Bbm7): agile 16-bit stairstep
    (96.0, "Bb5", 2.0, 1.04, None, 0.125),
    (98.0, "Db6", 2.0, 1.08, None, 0.125),
    (100.0, "C6", 2.0, 1.04, None, 0.25),
    (102.0, "Bb5", 2.0, 1.02, None, 0.25),
    (104.0, "Ab5", 3.6, 1.04, None, 0.25),
    # Bar 8 (C7sus4): boss-stage turnaround w/ 330 glide & E92 32nd retrigger
    (112.0, "G5", 2.0, 1.04, None, 0.25),
    (114.0, "Bb5", 2.0, 1.06, None, 0.125),
    (116.0, "C6", 3.6, 1.10, "330", 0.125),
    (120.0, "G5", 2.0, 1.04, None, 0.25),
    (122.0, "C6", 3.6, 1.12, "E92", 0.125),
)

# Drop II (8 bars): Octave-lifted Retro Boss Climax (urgent upper-register motif + E92/037 bursts)
RETRO_DROP2_CLIMAX_8BAR: tuple[LeadRow, ...] = (
    # Bar 1 (Fm9)
    (0.0, "F6", 2.0, 1.10, None, 0.125),
    (2.0, "Ab6", 2.0, 1.12, None, 0.125),
    (4.0, "C6", 2.0, 1.06, None, 0.25),
    (6.0, "F6", 2.0, 1.12, "037", 0.125),
    (8.0, "Gb6", 2.0, 1.10, "324", 0.125),
    (10.0, "F6", 2.0, 1.08, None, 0.125),
    (12.0, "Eb6", 2.2, 1.04, None, 0.25),
    # Bar 2 (Dbmaj7) + breathing gap [27..32]
    (16.0, "Db6", 2.0, 1.08, None, 0.125),
    (18.0, "F6", 2.0, 1.12, None, 0.125),
    (20.0, "Ab6", 4.0, 1.14, None, 0.125),
    (24.0, "F6", 2.8, 1.08, None, 0.25),
    # Bar 3 (Bbm7)
    (32.0, "Bb5", 2.0, 1.06, None, 0.125),
    (34.0, "Db6", 2.0, 1.10, None, 0.125),
    (36.0, "F6", 3.6, 1.14, "328", 0.125),
    (40.0, "Eb6", 2.0, 1.06, None, 0.25),
    (42.0, "Db6", 3.6, 1.06, None, 0.25),
    # Bar 4 (C7sus4): boss turnaround
    (48.0, "C6", 2.0, 1.08, None, 0.125),
    (50.0, "G6", 2.0, 1.14, "330", 0.125),
    (52.0, "F6", 2.0, 1.10, None, 0.125),
    (54.0, "Eb6", 2.0, 1.06, None, 0.25),
    (56.0, "C6", 2.6, 1.10, "E92", 0.125),
    (60.0, "Gb6", 2.6, 1.12, "037", 0.125),
    # Bar 5 (Fm9)
    (64.0, "F6", 3.6, 1.14, "037", 0.125),
    (68.0, "Eb6", 2.0, 1.08, None, 0.25),
    (70.0, "C6", 2.0, 1.06, None, 0.25),
    (72.0, "Ab5", 2.0, 1.04, None, 0.25),
    (74.0, "F6", 3.6, 1.14, "328", 0.125),
    # Bar 6 (Dbmaj7) + breathing gap [90..96]
    (80.0, "Db6", 2.0, 1.10, None, 0.125),
    (82.0, "F6", 2.0, 1.12, None, 0.125),
    (84.0, "Ab6", 3.6, 1.14, None, 0.125),
    (88.0, "G6", 2.0, 1.08, None, 0.125),
    # Bar 7 (Bbm7)
    (96.0, "Bb5", 2.0, 1.08, None, 0.125),
    (98.0, "F6", 2.0, 1.12, None, 0.125),
    (100.0, "Db6", 3.6, 1.12, None, 0.125),
    (104.0, "Bb5", 2.0, 1.06, None, 0.25),
    (106.0, "Ab5", 3.0, 1.04, None, 0.25),
    # Bar 8 (C7sus4): intense E92 climax launch
    (112.0, "G5", 2.0, 1.06, None, 0.25),
    (114.0, "C6", 2.0, 1.10, None, 0.125),
    (116.0, "F6", 3.6, 1.14, "330", 0.125),
    (120.0, "G6", 2.0, 1.12, None, 0.125),
    (122.0, "C6", 3.6, 1.16, "E92", 0.125),
)

# Sparse eerie Intro/Outro echo of the 4-bar stage motif
RETRO_INTRO_4BAR: tuple[LeadRow, ...] = (
    (0.0, "F5", 3.6, 0.86, None, 0.25),
    (4.0, "Ab5", 3.6, 0.90, None, 0.25),
    (8.0, "Gb5", 3.2, 0.88, None, 0.125),
    (16.0, "Db5", 3.6, 0.86, None, 0.25),
    (20.0, "Ab5", 4.0, 0.92, "324", 0.125),
    (32.0, "Bb5", 3.6, 0.88, None, 0.25),
    (36.0, "F5", 4.0, 0.86, None, 0.25),
    (48.0, "G5", 3.6, 0.90, None, 0.25),
    (54.0, "C6", 4.0, 0.94, "037", 0.125),
)


def lead_breathing_gaps(
    rows: tuple[LeadRow, ...],
    bars: int,
    *,
    min_gap_steps: float = 2.0,
) -> list[tuple[int, float, float]]:
    """Return ``(bar_idx, gap_start_in_bar, gap_end_in_bar)`` open rest windows in ``rows``."""
    gaps: list[tuple[int, float, float]] = []
    for b_idx in range(max(1, int(bars))):
        b0 = float(b_idx * 16)
        b1 = b0 + 16.0
        intervals: list[tuple[float, float]] = []
        for st, _, dur, _, _, _ in rows:
            s0 = max(b0, float(st))
            s1 = min(b1, float(st) + float(dur))
            if s1 > s0:
                intervals.append((s0 - b0, s1 - b0))
        intervals.sort()
        cursor = 0.0
        for s0, s1 in intervals:
            if s0 - cursor >= min_gap_steps:
                gaps.append((b_idx, cursor, s0))
            cursor = max(cursor, s1)
        if 16.0 - cursor >= min_gap_steps:
            gaps.append((b_idx, cursor, 16.0))
    return gaps


# ---------------------------------------------------------------------------
# 1. Layer 1: `drums_dubstep_chip` (Half-Time Dubstep + 8-Bit/16-Bit Retro Perc)
# ---------------------------------------------------------------------------


def synth_canopy_dubstep_kick(
    duration: float = 0.27,
    drive: float = 2.35,
    seed: int = 12101,
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    """Half-time dubstep sub kick (F1 43.65 Hz) layered with crisp 8-bit retro transient."""
    n = max(1, int(duration * sample_rate))
    t = np.arange(n, dtype=np.float64) / float(sample_rate)
    rng = np.random.default_rng(seed)

    sweep_s = 0.036
    prog = np.clip(t / sweep_s, 0.0, 1.0)
    f_env = 43.65 + (164.0 - 43.65) * np.exp(-5.4 * prog)
    f_env = np.where(t >= sweep_s, 43.65, f_env)
    phase = 2.0 * np.pi * np.cumsum(f_env) / float(sample_rate)
    body = np.sin(phase) * np.exp(-t / 0.098) * np.minimum(1.0, t / 0.0008)

    # Layer bitcrushed 8-bit kick punch into upper-mid transient
    chip_k = synth_8bit_kick(
        duration=min(duration, 0.16),
        start_freq=188.0,
        end_freq=52.0,
        sweep_ms=34.0,
        bits=6,
        decimate=3,
        sample_rate=sample_rate,
    )
    chip_hp = highpass_filter(chip_k, cutoff_hz=150.0, order=2, sample_rate=sample_rate)
    snap_raw = highpass_filter(
        rng.standard_normal(n).astype(np.float32), 2600.0, order=2, sample_rate=sample_rate
    )
    snap = snap_raw * np.exp(-t / 0.0022).astype(np.float32) * np.float32(0.16)

    raw = (body * 0.94).astype(np.float32) + snap
    m = min(n, chip_hp.shape[0])
    raw[:m] += chip_hp[:m] * np.float32(0.32)

    fade_len = min(n, int(0.014 * sample_rate))
    if fade_len > 0:
        raw[-fade_len:] *= np.linspace(1.0, 0.0, fade_len, dtype=np.float32)
    return (soft_clip(raw, drive=drive) * np.float32(0.95)).astype(np.float32)


def synth_canopy_dubstep_snare(
    duration: float = 0.35,
    tone_hz: float = 208.0,
    cavernous: bool = True,
    seed: int = 12201,
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    """Cavernous beat-3 half-time snare layered with bitcrushed glitch-snare snap."""
    actual_dur = duration if cavernous else min(duration, 0.16)
    n = max(1, int(actual_dur * sample_rate))
    t = np.arange(n, dtype=np.float64) / float(sample_rate)
    rng = np.random.default_rng(seed)

    f_body = 144.0 + (tone_hz - 144.0) * np.exp(-t / 0.015)
    phase = 2.0 * np.pi * np.cumsum(f_body) / float(sample_rate)
    body = (
        np.sin(phase) * np.exp(-t / 0.052)
        + 0.26 * np.sin(2.0 * phase) * np.exp(-t / 0.022)
    ).astype(np.float32)

    noise = rng.standard_normal(n).astype(np.float32)
    crack = biquad_bandpass(noise, center_hz=2400.0, q_factor=1.35, sample_rate=sample_rate)
    wire = bandpass_filter(noise, 1450.0, 10800.0, order=2, sample_rate=sample_rate)
    chip_sn = synth_glitch_snare_hat(
        duration=min(actual_dur, 0.13),
        style="snare",
        bits=5,
        decimate=3,
        seed=seed + 7,
        sample_rate=sample_rate,
    )

    core = (
        body * np.float32(0.84)
        + crack * np.exp(-t / 0.025).astype(np.float32) * np.float32(0.62)
        + wire * np.exp(-t / 0.068).astype(np.float32) * np.float32(0.66)
    )
    m = min(n, chip_sn.shape[0])
    core[:m] += chip_sn[:m] * np.float32(0.36)

    attack = np.minimum(1.0, t / 0.0005).astype(np.float32)
    dry_mono = soft_clip(core * attack, drive=2.2)

    if not cavernous:
        fade_len = min(n, int(0.012 * sample_rate))
        if fade_len > 0:
            dry_mono[-fade_len:] *= np.linspace(1.0, 0.0, fade_len, dtype=np.float32)
        return (dry_mono * np.float32(0.88)).astype(np.float32)

    stereo = to_stereo(dry_mono, pan=0.0)
    tail = stereo_reverb_swell(
        stereo, wet_curve=0.38, feedback=0.75, damp=0.48, sample_rate=sample_rate
    )
    tail = highpass_filter(tail, cutoff_hz=145.0, order=2, sample_rate=sample_rate)
    out = stereo * np.float32(0.84) + tail * np.float32(0.46)
    fade_len = min(n, int(0.026 * sample_rate))
    if fade_len > 0:
        out[-fade_len:] *= np.linspace(1.0, 0.0, fade_len, dtype=np.float32)[:, np.newaxis]
    return (soft_clip(out, drive=1.38) * np.float32(0.92)).astype(np.float32)


def _render_choked_retro_hats(
    bars: int,
    *,
    density: str = "drop",
    seed: int = 12310,
) -> np.ndarray:
    """Render swung trap & glitch hats via humanize_grid + VelocityRoundRobinVoice + render_choke_group."""
    total_n = SAMPLES_PER_BAR * bars
    hat_c_rr = VelocityRoundRobinVoice(
        synth_trap_hihat(duration=0.048, pitch_scale=1.08, open_hat=False, seed=seed),
        layers=5,
        pitch_cents=10.0,
        lpf_min_hz=4200.0,
        lpf_max_hz=16200.0,
        transient_snap=0.28,
        seed=seed + 11,
    )
    hat_o_rr = VelocityRoundRobinVoice(
        synth_trap_hihat(duration=0.22, pitch_scale=1.0, open_hat=True, seed=seed + 1),
        layers=4,
        pitch_cents=8.0,
        lpf_min_hz=5600.0,
        lpf_max_hz=16200.0,
        transient_snap=0.22,
        seed=seed + 12,
    )
    chip_hat_rr = VelocityRoundRobinVoice(
        synth_glitch_snare_hat(duration=0.042, style="hat", bits=5, decimate=3, seed=seed + 2),
        layers=4,
        pitch_cents=12.0,
        lpf_min_hz=4800.0,
        lpf_max_hz=15500.0,
        transient_snap=0.30,
        seed=seed + 13,
    )

    step_list: list[int] = []
    meta: list[tuple[str, float, float]] = []
    for bar_idx in range(bars):
        open_set = (6, 14) if (bar_idx % 2 == 0) else (10, 14)
        for st in range(16):
            if density == "intro" and st not in (0, 2, 4, 6, 8, 10, 12, 14):
                continue
            if density == "drop" and st in (1, 9):
                continue
            if st in open_set and (density != "intro" or st == 14):
                kind = "open"
                vel = 0.72 if density != "intro" else 0.48
                pan = 0.24 if st < 8 else -0.24
            elif st in (3, 7, 11, 15) and density != "intro":
                kind = "chip"
                vel = 0.54 if density == "heavy" else 0.44
                pan = -0.26 if (st % 8 < 4) else 0.26
            else:
                kind = "closed"
                vel = 0.82 if (st % 4 == 2) else (0.66 if st % 2 == 0 else 0.42)
                pan = -0.18 if (st % 4 < 2) else 0.18
            step_list.append(bar_idx * 16 + st)
            meta.append((kind, vel, pan))

    humanized = humanize_grid(
        step_list,
        samples_per_bar=SAMPLES_PER_BAR,
        steps_per_bar=16,
        swing=0.55,
        jitter_ms=2.0,
        seed=seed + 29,
    )
    choke_events: list[tuple[int, np.ndarray, float, float]] = []
    for (pos, vel_mult), (kind, base_vel, pan) in zip(humanized, meta):
        vel = float(base_vel * vel_mult)
        if kind == "open":
            smp = hat_o_rr.hit(velocity=vel)
        elif kind == "chip":
            smp = chip_hat_rr.hit(velocity=vel)
        else:
            smp = hat_c_rr.hit(velocity=vel)
        choke_events.append((pos, smp, vel, pan))

    return render_choke_group(choke_events, total_samples=total_n, choke_fade_ms=4.5)


def drums_intro_loop(bars: int = 8, seed: int = 12110) -> np.ndarray:
    """Rainforest Boot-Up (Bars 1-16): filtered retro-chip pulse fading into half-time pocket."""
    kick = synth_canopy_dubstep_kick(drive=1.75, seed=seed)
    snare = synth_canopy_dubstep_snare(tone_hz=232.0, cavernous=False, seed=seed + 1)
    click_rr = VelocityRoundRobinVoice(
        synth_8bit_click(pitch_hz=1180.0, duration=0.040, bits=5, decimate=3),
        layers=4,
        pitch_cents=14.0,
        seed=seed + 2,
    )
    core_events = [
        StepEvent(0, kick, velocity=0.76),
        StepEvent(8, snare, velocity=0.64, pan=0.04),
        StepEvent(16 + 0, kick, velocity=0.74),
        StepEvent(16 + 8, snare, velocity=0.68, pan=-0.04),
        StepEvent(16 + 14, click_rr, velocity=0.46, pan=0.20, condition="2:2"),
    ]
    euclid_clicks = euclidean_pattern(
        5, 16, rotation=1, note_or_fn=click_rr, velocity=0.38, pan=-0.22
    )
    core = render_step_sequence(
        core_events,
        samples_per_bar=SAMPLES_PER_BAR,
        bars=bars,
        swing=0.54,
        jitter_ms=1.6,
        seed=seed + 20,
    )
    clicks = render_step_sequence(
        euclid_clicks,
        samples_per_bar=SAMPLES_PER_BAR,
        bars=bars,
        swing=0.55,
        jitter_ms=2.2,
        seed=seed + 25,
    )
    hats = _render_choked_retro_hats(bars=bars, density="intro", seed=seed + 40)
    kit = core * np.float32(0.82) + clicks * np.float32(0.45) + hats * np.float32(0.68)
    return transient_shaper(kit, attack_boost=0.26, sustain_cut=0.20)


def drums_canopy_build_8bars(seed: int = 12160) -> np.ndarray:
    """Canopy Descent (Bars 17-24): render_note_repeat snare/chip roll (1/4->1/32) + Bar 24 cutout."""
    total_n = 8 * SAMPLES_PER_BAR
    buf = make_stereo_buffer(total_n)

    snare_rr = VelocityRoundRobinVoice(
        synth_canopy_dubstep_snare(tone_hz=216.0, cavernous=False, seed=seed),
        layers=5,
        pitch_cents=9.0,
        lpf_min_hz=2600.0,
        lpf_max_hz=15500.0,
        transient_snap=0.30,
        seed=seed + 2,
    )
    chip_rr = VelocityRoundRobinVoice(
        synth_8bit_click(pitch_hz=1320.0, duration=0.042, bits=5, decimate=3),
        layers=5,
        pitch_cents=14.0,
        lpf_min_hz=3400.0,
        lpf_max_hz=15800.0,
        seed=seed + 3,
    )

    snare_ramp = render_note_repeat(
        snare_rr,
        samples_per_bar=SAMPLES_PER_BAR,
        rate_stages=(
            (8.0, "1/4"),
            (8.0, "1/8"),
            (4.0, "1/8T"),
            (4.0, "1/16"),
            (4.0, "1/32"),
        ),
        velocity_start=0.44,
        velocity_end=1.04,
        velocity_curve="exp",
        pan=0.0,
        pan_spread=0.22,
        fade_in_ms=1.0,
        fade_out_ms=2.2,
    )
    chip_ramp = render_note_repeat(
        chip_rr,
        samples_per_bar=SAMPLES_PER_BAR,
        rate_stages=(
            (8.0, "1/4"),
            (8.0, "1/8"),
            (4.0, "1/8T"),
            (4.0, "1/16"),
            (4.0, "1/32"),
        ),
        velocity_start=0.36,
        velocity_end=0.88,
        velocity_curve="exp",
        pan=0.08,
        pan_spread=0.28,
    )

    build_len = 7 * SAMPLES_PER_BAR
    combined = snare_ramp[:build_len] * np.float32(0.94) + chip_ramp[:build_len] * np.float32(0.46)
    hp_curve = np.geomspace(115.0, 1340.0, build_len)
    combined = highpass_sweep(combined, hp_curve, order=2, sample_rate=SAMPLE_RATE)
    buf[:build_len] = transient_shaper(combined, attack_boost=0.38, sustain_cut=0.24)
    # Bar 24 remains strictly silent 0.0 for the dramatic pre-drop cutout & reverse swell!
    return buf


def drums_drop_loop(
    bars: int = 8,
    heavy: bool = False,
    seed: int = 12120,
) -> np.ndarray:
    """Heavy half-time dubstep kick (beat 1) + snare (beat 3) blended w/ 8-bit/16-bit percussion."""
    kick = synth_canopy_dubstep_kick(drive=2.60 if heavy else 2.30, seed=seed)
    snare = synth_canopy_dubstep_snare(tone_hz=212.0 if heavy else 204.0, cavernous=True, seed=seed + 1)
    ghost_rr = VelocityRoundRobinVoice(
        synth_glitch_snare_hat(duration=0.11, style="snare", bits=5, decimate=3, seed=seed + 2),
        layers=5,
        pitch_cents=12.0,
        lpf_min_hz=2400.0,
        lpf_max_hz=13500.0,
        transient_snap=0.28,
        seed=seed + 3,
    )
    click_rr = VelocityRoundRobinVoice(
        synth_8bit_click(pitch_hz=1240.0 if heavy else 1080.0, duration=0.040, bits=5, decimate=3),
        layers=4,
        pitch_cents=14.0,
        seed=seed + 4,
    )

    core_events: list[StepEvent] = [
        # Bar 1: heavy beat-1 kick + beat-3 cavernous snare
        StepEvent(0, kick, velocity=1.02),
        StepEvent(8, snare, velocity=1.00),
        StepEvent(14, kick, velocity=0.72, prob=0.72, condition="2:2"),
        # Bar 2: synced pickup kicks into beat-3 impact
        StepEvent(16 + 0, kick, velocity=1.02),
        StepEvent(16 + 3, kick, velocity=0.74, condition="not_fill"),
        StepEvent(16 + 8, snare, velocity=1.02),
        StepEvent(16 + 10, kick, velocity=0.86),
        StepEvent(16 + 15, kick, velocity=0.78, condition="fill"),
    ]
    if heavy:
        core_events.append(StepEvent(6, kick, velocity=0.78, condition="2:2"))

    ghost_base: list[StepEvent] = [
        StepEvent(5, ghost_rr, velocity=0.34, prob=0.78, pan=-0.20),
        StepEvent(11, click_rr, velocity=0.40, prob=0.84, pan=0.22),
        StepEvent(15, ghost_rr, velocity=0.46, prob=0.82, pan=-0.16, condition="2:2"),
        StepEvent(16 + 5, click_rr, velocity=0.38, pan=-0.18),
        StepEvent(16 + 13, ghost_rr, velocity=0.48, pan=0.18, condition="fill"),
        StepEvent(16 + 15, click_rr, velocity=0.52, ratchet=2, pan=-0.16, condition="4:4"),
    ]

    mutator = PatternMutator(steps_per_bar=16, seed=seed + 50)
    fill_bars = [b for b in range(bars) if (b + 1) % 4 == 0]
    evolved_ghosts = mutator.evolve_pattern(
        ghost_base,
        total_bars=bars,
        fill_every=4,
        mutations=("syncopate_shift", "invert_tail") if heavy else ("invert_tail",),
    )

    core_buf = render_step_sequence(
        core_events,
        samples_per_bar=SAMPLES_PER_BAR,
        bars=bars,
        swing=0.51,
        jitter_ms=0.9,
        fill_bars=fill_bars,
        seed=seed + 60,
    )
    ghost_buf = render_step_sequence(
        evolved_ghosts,
        samples_per_bar=SAMPLES_PER_BAR,
        bars=bars,
        swing=0.55,
        jitter_ms=1.9,
        seed=seed + 70,
    )
    hat_buf = _render_choked_retro_hats(
        bars=bars, density="heavy" if heavy else "drop", seed=seed + 80
    )

    kit = core_buf + ghost_buf * np.float32(0.70) + hat_buf * np.float32(0.66)
    shaped = transient_shaper(kit, attack_boost=0.38 if heavy else 0.34, sustain_cut=0.22)
    return parallel_drum_glue(shaped, threshold_db=-18.0, ratio=4.5, wet=0.35 if heavy else 0.31)


def drums_breakdown_woodpecker_loop(bars: int = 8, seed: int = 12190) -> np.ndarray:
    """Mist & Canopy Breakdown (Bars 57-72): ultra-sparse woodpecker / 8-bit click polyrhythms."""
    click_rr = VelocityRoundRobinVoice(
        synth_8bit_click(pitch_hz=1460.0, duration=0.032, bits=6, decimate=2),
        layers=4,
        pitch_cents=16.0,
        seed=seed,
    )
    events = euclidean_pattern(5, 16, rotation=2, note_or_fn=click_rr, velocity=0.34, pan=0.24)
    buf = render_step_sequence(
        events,
        samples_per_bar=SAMPLES_PER_BAR,
        bars=bars,
        swing=0.55,
        jitter_ms=2.4,
        seed=seed + 15,
    )
    return highpass_filter(buf, cutoff_hz=320.0, order=2, sample_rate=SAMPLE_RATE)


def apply_drum_slice_turnaround(bar_audio: np.ndarray) -> np.ndarray:
    """Apply Bar 40 slice_and_reverse glitch turnaround on a 1-bar drum slice."""
    return slice_and_reverse(
        bar_audio,
        slices=16,
        reverse_indices=(10, 12, 14, 15),
        fade_ms=3.0,
        sample_rate=SAMPLE_RATE,
    )


# ---------------------------------------------------------------------------
# 2. Layer 2: `sub_bass` (Strictly Mono < 115 Hz Half-Time Wobble Sub)
# ---------------------------------------------------------------------------


def sub_bass_loop(bars: int = 8, style: str = "drop1") -> np.ndarray:
    """Strictly mono (< 115 Hz) synth_sub_bass following half-time wobble envelope."""
    total_n = SAMPLES_PER_BAR * bars
    buf = make_stereo_buffer(total_n)
    cache: dict[tuple[str, str | None, float], np.ndarray] = {}

    for bar_idx in range(bars):
        chord_idx = bar_idx % len(BASS_ROOTS)
        next_idx = (bar_idx + 1) % len(BASS_ROOTS)
        root = BASS_ROOTS[chord_idx]
        next_root = BASS_ROOTS[next_idx]
        bar_off = bar_idx * SAMPLES_PER_BAR

        if style == "outro":
            notes = ((0, 11.5, None, 0.90),)
        elif bar_idx % 2 == 1:
            notes = ((0, 7.5, None, 0.98), (8, 7.2, next_root, 0.94))
        else:
            notes = ((0, 7.5, None, 1.00), (8, 7.5, None, 0.92))

        for st, st_len, slide_name, gain in notes:
            key = (root, slide_name, st_len)
            if key not in cache:
                slide_hz = freq_of(slide_name) if slide_name is not None else None
                cache[key] = synth_sub_bass(
                    freq_of(root),
                    duration=step_duration_s(st_len),
                    slide_to_freq=slide_hz,
                    attack_s=0.008,
                    punch_start_hz=None,
                )
            mix_into(buf, cache[key], bar_off + step_to_sample(st), gain=gain, pan=0.0)

    mono = 0.5 * (buf[:, 0] + buf[:, 1])

    if style in ("drop1", "drop2"):
        sched = (
            ((0.0, "1/4"), (2.0, "1/8T"), (4.0, "1/16"), (6.0, "1/2"))
            if style == "drop1"
            else ((0.0, "1/8T"), (2.0, "1/2"), (4.0, "1/8T"), (6.0, "1/4"))
        )
        lfo = sync_lfo(
            total_n, SAMPLES_PER_BAR, sched, shape="sine", bipolar=False, phase_offset=-0.25
        )
        wobble_env = (np.float32(0.72) + np.float32(0.28) * lfo).astype(np.float32)
        mono = (mono * wobble_env).astype(np.float32)

    clean = lowpass_filter(mono, cutoff_hz=110.0, order=4, sample_rate=SAMPLE_RATE)
    peak = float(np.max(np.abs(clean)))
    if peak > 1e-5:
        clean = (clean * np.float32(0.86 / peak)).astype(np.float32)
    return np.column_stack((clean, clean)).astype(np.float32)


def sub_bass_pre_drop_1bar() -> np.ndarray:
    """Bar 24 downward F2 -> D1 sub-drop before Drop I impact."""
    n = SAMPLES_PER_BAR
    t = np.arange(n, dtype=np.float64) / float(SAMPLE_RATE)
    dur_s = n / float(SAMPLE_RATE)
    dive_n = int(n * 0.74)
    u = np.linspace(0.0, 1.0, dive_n, dtype=np.float64)
    f_curve = 87.31 * np.power(36.71 / 87.31, np.power(u, 0.85))
    phase = 2.0 * np.pi * np.cumsum(f_curve) / float(SAMPLE_RATE)
    env = np.exp(-t[:dive_n] / (dur_s * 0.42)) * np.minimum(1.0, t[:dive_n] / 0.006)
    fade = min(dive_n // 4, int(0.035 * SAMPLE_RATE))
    if fade > 1:
        env[-fade:] *= np.linspace(1.0, 0.0, fade)

    mono = np.zeros(n, dtype=np.float32)
    mono[:dive_n] = (np.sin(phase) * env).astype(np.float32)
    mono = lowpass_filter(mono, cutoff_hz=112.0, order=4, sample_rate=SAMPLE_RATE)
    mono = (mono * np.float32(0.84)).astype(np.float32)
    return np.column_stack((mono, mono)).astype(np.float32)


# ---------------------------------------------------------------------------
# 3. Layer 3: `wobble_retro_bass` (sync_lfo Wobble <-> NES Triangle / FM Stabs + Formant Growls)
# ---------------------------------------------------------------------------


def _apply_lfo_wobble_filter(
    audio: np.ndarray,
    lfo_curve: np.ndarray,
    *,
    lp_min_hz: float = 210.0,
    lp_max_hz: float = 2400.0,
    resonance: float = 0.58,
    vowel_mix: float = 0.48,
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    """50% overlap-add Hann-windowed LFO-driven resonant LPF + dual vowel-formant wobble."""
    arr = np.asarray(audio, dtype=np.float32)
    n = arr.shape[0]
    if n < 64:
        return arr.copy()

    frame = 1024
    hop = frame // 2
    win = (0.5 * (1.0 - np.cos(2.0 * np.pi * np.arange(frame) / float(frame)))).astype(np.float32)
    out = np.zeros_like(arr, dtype=np.float32)

    pos = 0
    while pos < n:
        end = min(n, pos + frame)
        seg = arr[pos:end]
        seg_len = seg.shape[0]
        w = win[:seg_len]
        w_seg = seg * w[:, np.newaxis] if seg.ndim == 2 else seg * w

        mid_idx = min(n - 1, pos + seg_len // 2)
        mod = float(np.clip(lfo_curve[mid_idx], 0.0, 1.0))

        lp_hz = lp_min_hz * ((lp_max_hz / lp_min_hz) ** mod)
        lp_sig = resonant_lowpass(w_seg, cutoff_hz=lp_hz, resonance=resonance, sample_rate=sample_rate)

        f1_hz = 280.0 * ((880.0 / 280.0) ** mod)
        f2_hz = 820.0 * ((2350.0 / 820.0) ** mod)
        form1 = biquad_bandpass(w_seg, center_hz=f1_hz, q_factor=3.2, sample_rate=sample_rate)
        form2 = biquad_bandpass(w_seg, center_hz=f2_hz, q_factor=3.8, sample_rate=sample_rate)
        vowel = form1 * np.float32(0.62) + form2 * np.float32(0.45)

        amp_mod = np.float32(0.32 + 0.68 * (mod**0.75))
        shaped = (
            lp_sig * np.float32(1.0 - 0.35 * vowel_mix) + vowel * np.float32(vowel_mix)
        ) * amp_mod
        out[pos:end] += shaped.astype(np.float32)
        pos += hop

    return out


def _synth_wobble_carrier_note(
    freq_hz: float,
    duration_s: float,
    *,
    slide_to_hz: float | None = None,
    aggressive: bool = False,
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    """Saw + PWM + FM-grit stereo carrier feeding the sync_lfo wobble filter."""
    n = max(16, int(round(duration_s * sample_rate)))
    t = np.arange(n, dtype=np.float64) / float(sample_rate)

    if slide_to_hz is not None and abs(slide_to_hz - freq_hz) > 0.2:
        prog = np.clip((t - duration_s * 0.20) / max(0.03, duration_s * 0.55), 0.0, 1.0)
        f_curve = freq_hz * np.power(slide_to_hz / freq_hz, prog)
    else:
        f_curve = np.full(n, float(freq_hz), dtype=np.float64)

    detunes = (0.992, 0.9975, 1.0025, 1.008) if aggressive else (0.994, 0.998, 1.002, 1.006)
    pans = (-0.64, -0.22, 0.22, 0.64)
    stereo = make_stereo_buffer(n)

    for ratio, pan in zip(detunes, pans):
        phase = np.cumsum((f_curve * ratio) / float(sample_rate))
        frac = phase % 1.0
        saw = 2.0 * frac - 1.0
        pwm = np.where(frac < 0.30, 1.0, -1.0)
        fm_grit = np.sin(2.0 * np.pi * phase + 1.7 * np.sin(4.0 * np.pi * phase))
        voice = (0.48 * saw + 0.30 * pwm + 0.22 * fm_grit).astype(np.float32)
        mix_into(stereo, voice, 0, gain=0.30, pan=pan)

    env = adsr_envelope(
        n,
        attack_s=min(0.012, duration_s * 0.10),
        decay_s=min(0.12, duration_s * 0.25),
        sustain=0.84,
        release_s=min(0.024, duration_s * 0.15),
        sample_rate=sample_rate,
    )
    return soft_clip(stereo * env[:, np.newaxis], drive=2.65 if aggressive else 2.15)


def _sculpt_mid_bass(
    audio: np.ndarray,
    *,
    mid_width: float = 1.20,
    high_width: float = 1.42,
    aggressive: bool = False,
) -> np.ndarray:
    """High-pass >120 Hz, saturate mid/high bands via multiband_split & widen via stereo_width_sculpt."""
    carved = highpass_filter(audio, cutoff_hz=120.0, order=3, sample_rate=SAMPLE_RATE)
    _, mid_b, high_b = multiband_split(carved, low_hz=125.0, high_hz=2800.0, sample_rate=SAMPLE_RATE)
    if aggressive:
        shaped = soft_clip(mid_b * np.float32(1.30), drive=2.45) + soft_clip(
            high_b * np.float32(1.34), drive=2.05
        )
    else:
        shaped = mid_b * np.float32(1.08) + soft_clip(high_b * np.float32(1.18), drive=1.65)

    widened = stereo_width_sculpt(
        shaped,
        sub_mono_hz=120.0,
        mid_width=mid_width,
        high_width=high_width,
        high_hz=2800.0,
        sample_rate=SAMPLE_RATE,
    )
    peak = float(np.max(np.abs(widened)))
    if peak > 1e-5:
        widened = (widened * np.float32(0.84 / peak)).astype(np.float32)
    return widened


def wobble_retro_bass_loop(
    bars: int = 8,
    *,
    drop_stage: int = 1,
    start_bar_global: int = 25,
    seed: int = 12510,
) -> np.ndarray:
    """sync_lfo wobble (1/4->1/8T->1/16->1/2) alternating via CallResponseSequencer w/ NES/FM stabs & formant growls."""
    total_n = bars * SAMPLES_PER_BAR
    aggressive = drop_stage >= 2
    raw_wobble = make_stereo_buffer(total_n)

    # Voice A: Wobble carrier locked to Fm9 -> Dbmaj7 -> Bbm7 -> C7sus4
    for bar_idx in range(bars):
        chord_idx = bar_idx % len(BASS_ROOTS)
        root_hz = freq_of(BASS_ROOTS[chord_idx]) * 2.0
        bar_off = bar_idx * SAMPLES_PER_BAR
        if aggressive and bar_idx % 4 == 3:
            # Drop II boss turnaround glide up a minor 3rd
            n1 = _synth_wobble_carrier_note(
                root_hz, step_duration_s(7.8), slide_to_hz=root_hz * 1.189, aggressive=True
            )
            n2 = _synth_wobble_carrier_note(
                root_hz * 1.189, step_duration_s(7.6), slide_to_hz=root_hz, aggressive=True
            )
        else:
            n1 = _synth_wobble_carrier_note(root_hz, step_duration_s(8.0), aggressive=aggressive)
            n2 = _synth_wobble_carrier_note(
                root_hz,
                step_duration_s(7.5),
                slide_to_hz=root_hz * (1.0595 if bar_idx % 2 == 0 else 1.0),
                aggressive=aggressive,
            )
        mix_into(raw_wobble, n1, bar_off, gain=0.95)
        mix_into(raw_wobble, n2, bar_off + step_to_sample(8), gain=0.92)

    if drop_stage == 1:
        lfo_sched = (
            (0.0, "1/4"),
            (0.5, "1/8T"),
            (2.0, "1/16"),
            (2.5, "1/8T"),
            (4.0, "1/2"),
            (4.5, "1/16"),
            (6.0, "1/4"),
            (6.5, "1/8T"),
        )
    else:
        # Heavier 1/8T & 1/2 wobble switchups in Drop II
        lfo_sched = (
            (0.0, "1/8T"),
            (1.0, "1/2"),
            (2.0, "1/8T"),
            (3.0, "1/16"),
            (4.0, "1/2"),
            (5.0, "1/8T"),
            (6.0, "1/8T"),
            (7.0, "1/16"),
        )

    lfo_curve = sync_lfo(
        total_n,
        SAMPLES_PER_BAR,
        rate_schedule=lfo_sched,
        shape="sine" if drop_stage == 1 else "triangle",
        bipolar=False,
        phase_offset=-0.25,
        seed=seed,
    )
    wobble_a = _apply_lfo_wobble_filter(
        raw_wobble,
        lfo_curve,
        lp_min_hz=200.0 if drop_stage == 1 else 220.0,
        lp_max_hz=2350.0 if drop_stage == 1 else 2850.0,
        resonance=0.58 if drop_stage == 1 else 0.64,
        vowel_mix=0.50 if drop_stage == 1 else 0.58,
    )
    wobble_a = _sculpt_mid_bass(
        wobble_a,
        mid_width=1.18 if drop_stage == 1 else 1.28,
        high_width=1.40 if drop_stage == 1 else 1.50,
        aggressive=aggressive,
    )

    # Voice B: Gritty 16-bit NES triangle + OPL/YM FM bass stabs mutated via PatternMutator
    #          and sculpted through formant_filter_morph growls
    mutator = PatternMutator(steps_per_bar=16, harmony=HARMONY_TRACK, seed=seed + 77)
    base_stab_steps: list[StepEvent] = [
        StepEvent(0, note_to_midi("F2"), velocity=1.00, duration_steps=2.5),
        StepEvent(3, note_to_midi("Gb2"), velocity=0.92, duration_steps=1.8),
        StepEvent(6, note_to_midi("Ab2"), velocity=0.96, duration_steps=2.2),
        StepEvent(10, note_to_midi("C3"), velocity=1.04, duration_steps=2.5),
    ]
    evolved_stabs = mutator.evolve_pattern(
        base_stab_steps,
        total_bars=bars,
        fill_every=4 if drop_stage == 1 else 2,
        mutations=("octave_scatter", "invert_tail") if aggressive else ("invert_tail",),
        start_bar_global=start_bar_global,
    )

    def _voice_b_retro_stabs(slot: PhraseSlot) -> np.ndarray:
        seg_len = slot.end_sample - slot.start_sample
        out = make_stereo_buffer(seg_len)
        bar_idx = int(slot.start_beat // 4.0) % max(1, bars)
        global_bar = start_bar_global + bar_idx
        chord_idx = bar_idx % len(BASS_ROOTS)
        root_midi = note_to_midi(BASS_ROOTS[chord_idx]) + 12

        bar_events = [
            ev
            for ev in evolved_stabs
            if bar_idx * 16 <= int(ev.step) < (bar_idx + 1) * 16
        ]
        if not bar_events:
            bar_events = base_stab_steps

        for idx_ev, ev in enumerate(bar_events):
            local_step = int(ev.step) % 16
            offset = step_to_sample(local_step)
            if offset >= seg_len:
                continue
            # Snap interval relative to current chord root via HarmonyTrack
            midi_raw = root_midi + (int(ev.note_or_fn) - note_to_midi("F2"))
            snapped = HARMONY_TRACK.snap_to_harmony(midi_raw, global_bar, mode="chord_or_scale")
            hz = midi_to_freq(snapped)
            dur_s = step_duration_s(max(1.5, float(ev.duration_steps)))

            nes_b = synth_nes_triangle_bass(
                hz,
                duration=dur_s,
                retro_mix=0.86,
                punch_semitones=7.0,
                cutoff_hz=4400.0,
                velocity=float(ev.velocity),
                seed=seed + bar_idx * 19 + idx_ev,
            )
            fm_b = synth_fm_bass(
                hz,
                duration=dur_s,
                mod_ratio=1.0 if idx_ev % 2 == 0 else 2.0,
                mod_index=4.2 if aggressive else 3.4,
                mod_decay_s=0.055,
                cutoff_hz=3600.0,
                sub_mix=0.18,
                velocity=float(ev.velocity),
                seed=seed + 200 + bar_idx * 19 + idx_ev,
            )
            m = min(nes_b.shape[0], fm_b.shape[0])
            stab = soft_clip(
                nes_b[:m] * np.float32(0.56) + fm_b[:m] * np.float32(0.68),
                drive=2.2 if aggressive else 1.8,
            )
            pan = -0.18 if idx_ev % 2 == 0 else 0.18
            mix_into(out, stab, offset, gain=0.92, pan=pan)

        # Morph gritty retro stabs through resonant formant growl cavities
        v_start = "oo" if (slot.cycle_index % 2 == 0) else "dark"
        v_end = "eh" if (slot.cycle_index % 2 == 0) else "metal"
        morphed = formant_filter_morph(
            out,
            start_state=v_start,
            end_state=v_end,
            q_factor=4.4 if aggressive else 3.8,
            mix=0.68 if aggressive else 0.56,
            curve="cosine",
            dry_highpass_hz=125.0,
            sample_rate=SAMPLE_RATE,
        )
        return _sculpt_mid_bass(
            morphed,
            mid_width=1.24 if aggressive else 1.18,
            high_width=1.46 if aggressive else 1.38,
            aggressive=aggressive,
        )

    # Non-overlapping CallResponse alternation (1-bar calls in Drop I, punchy half-bar in Drop II)
    if drop_stage == 1:
        seq = CallResponseSequencer(
            SAMPLES_PER_BAR,
            call_beats=3.5,
            rest_after_call_beats=0.5,
            response_beats=3.5,
            rest_after_response_beats=0.5,
            crossfade_ms=5.0,
        )
    else:
        seq = CallResponseSequencer(
            SAMPLES_PER_BAR,
            call_beats=1.75,
            rest_after_call_beats=0.25,
            response_beats=1.75,
            rest_after_response_beats=0.25,
            crossfade_ms=4.5,
        )

    _, _, combined_mid = seq.render_alternation(
        wobble_a, _voice_b_retro_stabs, bars=bars, voice_a_gain=1.00, voice_b_gain=0.98
    )
    return combined_mid.astype(np.float32)


def combine_bass_bus(
    sub_bass: np.ndarray,
    wobble_retro_bass: np.ndarray,
    drive: float | np.ndarray = 1.48,
) -> np.ndarray:
    """Combine mono sub_bass + wobble_retro_bass via bus_soft_clip & stereo_width_sculpt."""
    glued = bus_soft_clip(
        sub_bass,
        wobble_retro_bass,
        sub_gain=1.46,
        mid_gain=0.52,
        drive=drive,
    )
    return stereo_width_sculpt(
        glued,
        sub_mono_hz=115.0,
        mid_width=1.18,
        high_width=1.36,
        high_hz=2600.0,
        sample_rate=SAMPLE_RATE,
    )


# ---------------------------------------------------------------------------
# 4. Layer 4: `retro_lead` (Pulse Duty Lead + OPL FM Bell + TrackerEffectSequencer)
# ---------------------------------------------------------------------------


def _to_tracker_events(rows: tuple[LeadRow, ...]) -> list[TrackerStepEvent]:
    """Convert raw LeadRow tuples into TrackerStepEvent objects."""
    return [
        TrackerStepEvent(
            step=st,
            note=note,
            duration_steps=dur,
            velocity=vel,
            effect=eff,
            duty=duty,
        )
        for st, note, dur, vel, eff, duty in rows
    ]


def retro_lead_loop(
    bars: int = 8,
    *,
    variant: str = "drop1",
    start_bar_global: int = 25,
    seed: int = 12401,
) -> np.ndarray:
    """1980-1995 game lead combining synth_pulse_duty_lead, synth_opl_fm_bell & TrackerEffectSequencer."""
    if variant == "intro":
        base_rows = RETRO_INTRO_4BAR
        pattern_bars = 4
    elif variant == "drop2":
        base_rows = RETRO_DROP2_CLIMAX_8BAR
        pattern_bars = 8
    elif variant == "outro":
        base_rows = RETRO_INTRO_4BAR
        pattern_bars = 4
    else:
        base_rows = RETRO_DROP1_8BAR
        pattern_bars = 8

    # Tile rows to cover requested bars
    tiled_rows: list[LeadRow] = []
    reps = max(1, (bars + pattern_bars - 1) // pattern_bars)
    for rep in range(reps):
        step_off = float(rep * pattern_bars * 16)
        for st, note, dur, vel, eff, duty in base_rows:
            if st + step_off < float(bars * 16):
                tiled_rows.append((st + step_off, note, dur, vel, eff, duty))
    events = _to_tracker_events(tuple(tiled_rows))

    # Hybrid voice: crisp variable-duty pulse oscillator layered w/ OPL3 FM bell shimmer
    def _hybrid_retro_voice(
        freq: float,
        duration: float,
        velocity: float = 1.0,
        *,
        duty: float = 0.25,
        slide_from_hz: float | None = None,
        glide_ms: float = 28.0,
        seed: int = 12401,
        sample_rate: int = SAMPLE_RATE,
        **_kwargs: object,
    ) -> np.ndarray:
        alt_duty = 0.125 if duty >= 0.20 else 0.25
        pulse = synth_pulse_duty_lead(
            freq,
            duration=duration,
            duty=duty,
            duty_end=alt_duty if duration > 0.16 else None,
            duty_switch_at=0.45,
            slide_from_freq=slide_from_hz,
            glide_ms=glide_ms,
            vibrato_hz=5.8,
            vibrato_depth=0.0055,
            vibrato_delay_s=0.060,
            attack_s=0.0022,
            decay_s=0.085,
            sustain=0.76,
            release_s=0.022,
            brightness_hz=11200.0 if variant != "intro" else 6800.0,
            velocity=velocity,
            seed=seed,
            sample_rate=sample_rate,
        )
        bell = synth_opl_fm_bell(
            freq,
            duration=duration,
            mod_ratio=2.0,
            mod_index=3.6 if variant == "drop2" else 2.8,
            mod_decay_s=0.055,
            slide_from_freq=slide_from_hz,
            glide_ms=glide_ms,
            velocity=velocity * (0.48 if variant == "drop2" else 0.36),
            seed=seed + 17,
            sample_rate=sample_rate,
        )
        m = min(pulse.shape[0], bell.shape[0])
        out = pulse.copy()
        out[:m] = (pulse[:m] * np.float32(0.76) + bell[:m] * np.float32(0.42)).astype(np.float32)
        return out

    seq = TrackerEffectSequencer(
        SAMPLES_PER_BAR,
        steps_per_bar=16,
        tick_hz=50.0,
        voice="pulse",
        duty=0.25 if variant != "drop2" else 0.125,
        default_glide_ms=34.0,
        pan=-0.06,
        seed=seed,
        sample_rate=SAMPLE_RATE,
    )
    rendered = seq.render(
        events,
        bars=bars,
        voice_fn=_hybrid_retro_voice,
        gain=0.92,
        start_bar=start_bar_global,
        harmony=HARMONY_TRACK,
    )
    rendered = highpass_filter(rendered, cutoff_hz=210.0, order=2, sample_rate=SAMPLE_RATE)
    if variant == "intro":
        rendered = lowpass_filter(rendered, cutoff_hz=2900.0, order=3, sample_rate=SAMPLE_RATE)
        rendered = effect_dotted_delay(rendered, bpm=BPM, mix=0.28, feedback=0.40, cutoff_hz=2600.0)
    elif variant == "outro":
        rendered = effect_dotted_delay(rendered, bpm=BPM, mix=0.34, feedback=0.46, cutoff_hz=2400.0)
    else:
        rendered = effect_stereo_chorus(rendered, rate=0.55, depth_ms=2.4, mix=0.24)
        rendered = effect_dotted_delay(rendered, bpm=BPM, mix=0.22, feedback=0.34, cutoff_hz=3600.0)

    peak = float(np.max(np.abs(rendered)))
    if peak > 1e-5:
        rendered = (rendered * np.float32(0.84 / peak)).astype(np.float32)
    return rendered.astype(np.float32)


# ---------------------------------------------------------------------------
# 5. Layer 5: `chip_arp_sparkle` (ChipArpSequencer + Kalimba/Wood Xylophone Accents)
# ---------------------------------------------------------------------------


def chip_arp_sparkle_loop(
    bars: int = 8,
    *,
    mode: str = "drop1",
    start_bar_global: int = 25,
    seed: int = 12601,
) -> np.ndarray:
    """Rapid ChipArpSequencer (45-55 Hz / 1/32) + kalimba/xylophone rainforest accents."""
    total_n = bars * SAMPLES_PER_BAR
    buf = make_stereo_buffer(total_n)

    # 1) Rapid hardware-style chip chord arpeggios locked to HarmonyTrack
    arp_seq = ChipArpSequencer(
        SAMPLES_PER_BAR,
        rate_hz=50.0 if mode != "breakdown" else 48.0,
        division="1/32" if mode == "drop2" else None,
        duty=0.125 if mode in ("drop1", "drop2") else 0.25,
        pattern="up_down" if mode == "breakdown" else "up",
        octave_span=2 if mode in ("breakdown", "drop2") else 1,
        cutoff_hz=8600.0 if mode != "intro" else 5200.0,
        seed=seed,
        sample_rate=SAMPLE_RATE,
    )

    if mode in ("drop1", "drop2"):
        # Tuck arp bursts cleanly into retro_lead breathing gaps so lead & arp never clash
        ref_rows = RETRO_DROP2_CLIMAX_8BAR if mode == "drop2" else RETRO_DROP1_8BAR
        gaps = lead_breathing_gaps(ref_rows, bars=8, min_gap_steps=2.0)
        for bar_idx in range(bars):
            global_bar = start_bar_global + bar_idx
            chord = HARMONY_TRACK.chord_at(global_bar)
            chord_midis = tuple(12 * 6 + pc for pc in chord.chord_tones)
            bar_gaps = [g for g in gaps if g[0] == (bar_idx % 8)]
            for _, g0, g1 in bar_gaps:
                s0 = bar_idx * SAMPLES_PER_BAR + step_to_sample(int(round(g0)))
                dur_n = max(64, step_to_sample(int(round(g1 - g0))))
                chord_arp = arp_seq.render_chord(
                    chord_midis,
                    dur_n,
                    velocity=0.82 if mode == "drop2" else 0.72,
                    pan=0.28 if (bar_idx % 2 == 0) else -0.28,
                    seed_offset=bar_idx * 7,
                )
                mix_into(buf, chord_arp, s0, gain=0.76)
    elif mode == "breakdown":
        # Sparkling full-bar chord arps front-and-center in Mist & Canopy Breakdown
        gate = (1, 1, 0, 1, 1, 0, 1, 1, 1, 0, 1, 1, 0, 1, 1, 0)
        prog_arp = arp_seq.render_progression(
            HARMONY_TRACK,
            bars=bars,
            start_bar=start_bar_global,
            octave=5,
            gate_mask=gate,
            velocity=0.78,
            pan_spread=0.34,
        )
        buf += prog_arp * np.float32(0.74)
    elif mode == "outro":
        gate = (1, 0, 0, 1, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0)
        prog_arp = arp_seq.render_progression(
            HARMONY_TRACK,
            bars=bars,
            start_bar=start_bar_global,
            octave=5,
            gate_mask=gate,
            velocity=0.64,
            pan_spread=0.28,
        )
        buf += prog_arp * np.float32(0.60)

    # 2) Organic rainforest kalimba tines & wood xylophone taps locked to HarmonyTrack
    kalimba_notes_cycle = ("F4", "Ab4", "C5", "Db5", "Eb5", "F5", "G5")
    xylo_notes_cycle = ("C5", "F5", "Gb5", "Ab5", "Bb5")

    if mode == "breakdown":
        # Sparse kalimba / woodpecker polyrhythms (5-over-16 & 7-over-16)
        kal_steps = euclidean_pattern(5, 16, rotation=0)
        xyl_steps = euclidean_pattern(7, 16, rotation=3)
    elif mode == "intro":
        kal_steps = (0, 6, 10, 14)
        xyl_steps = (3, 11)
    elif mode == "outro":
        kal_steps = (0, 8)
        xyl_steps = (12,)
    else:
        # Rainforest percussive glints nestled into off-beats
        kal_steps = (6, 14)
        xyl_steps = (11, 15)

    for bar_idx in range(bars):
        global_bar = start_bar_global + bar_idx
        bar_off = bar_idx * SAMPLES_PER_BAR
        for k_i, st in enumerate(kal_steps):
            raw_midi = note_to_midi(kalimba_notes_cycle[(bar_idx * 3 + k_i) % len(kalimba_notes_cycle)])
            snapped = HARMONY_TRACK.snap_to_harmony(raw_midi, global_bar, mode="chord_or_scale")
            tine = synth_kalimba_tine(
                midi_to_freq(snapped),
                duration=0.62 if mode == "breakdown" else 0.42,
                velocity=0.84 if mode in ("intro", "breakdown") else 0.64,
                brightness=0.58,
                seed=seed + 100 + bar_idx * 13 + k_i,
            )
            pan = -0.34 if (k_i % 2 == 0) else 0.34
            mix_into(buf, tine, bar_off + step_to_sample(st), gain=0.62, pan=pan)

        for x_i, st in enumerate(xyl_steps):
            raw_midi = note_to_midi(xylo_notes_cycle[(bar_idx * 2 + x_i) % len(xylo_notes_cycle)])
            snapped = HARMONY_TRACK.snap_to_harmony(raw_midi, global_bar, mode="chord_or_scale")
            bar_hit = synth_wood_xylophone(
                midi_to_freq(snapped),
                duration=0.18,
                velocity=0.78 if mode in ("intro", "breakdown") else 0.56,
                mallet_hardness=0.68,
                seed=seed + 300 + bar_idx * 17 + x_i,
            )
            pan = 0.40 if (x_i % 2 == 0) else -0.40
            mix_into(buf, bar_hit, bar_off + step_to_sample(st), gain=0.48, pan=pan)

    buf = highpass_filter(buf, cutoff_hz=260.0, order=2, sample_rate=SAMPLE_RATE)
    buf = effect_dotted_delay(
        buf,
        bpm=BPM,
        mix=0.34 if mode in ("intro", "breakdown", "outro") else 0.22,
        feedback=0.44 if mode in ("breakdown", "outro") else 0.32,
        cutoff_hz=4200.0,
    )
    peak = float(np.max(np.abs(buf)))
    if peak > 1e-5:
        buf = (buf * np.float32(0.82 / peak)).astype(np.float32)
    return buf.astype(np.float32)


def chime_outro_unresolved_tail_4bars(seed: int = 12690) -> np.ndarray:
    """Final unresolved C7sus4 -> Fm9(addb2) rainforest kalimba + OPL bell chime tail."""
    total_n = 4 * SAMPLES_PER_BAR
    buf = make_stereo_buffer(total_n)
    hits = (
        (0, "F5", 0.80, -0.22),
        (6, "C6", 0.72, 0.24),
        (16, "Ab5", 0.68, -0.18),
        (24, "G5", 0.74, 0.22),  # Unresolved suspended 9th / 4th hang
        (36, "C6", 0.60, 0.00),
    )
    for idx, (st, note, vel, pan) in enumerate(hits):
        bell = synth_opl_fm_bell(
            freq_of(note),
            duration=1.45,
            mod_ratio=2.0,
            mod_index=2.2,
            mod_decay_s=0.14,
            sustain=0.22,
            release_s=0.55,
            velocity=vel,
            seed=seed + idx,
        )
        tine = synth_kalimba_tine(
            freq_of(note) * 0.5,
            duration=1.10,
            velocity=vel * 0.75,
            seed=seed + 30 + idx,
        )
        pos = step_to_sample(st)
        mix_into(buf, bell, pos, gain=0.66, pan=pan)
        mix_into(buf, tine, pos, gain=0.52, pan=-pan * 0.6)

    wet = stereo_reverb_swell(buf, wet_curve=0.56, feedback=0.84, damp=0.40, sample_rate=SAMPLE_RATE)
    tail_fade = min(total_n // 3, int(1.6 * SAMPLE_RATE))
    if tail_fade > 1:
        w = (0.5 * (1.0 + np.cos(np.linspace(0.0, np.pi, tail_fade, dtype=np.float32))))[:, np.newaxis]
        wet[-tail_fade:] *= w
    return (wet * np.float32(0.84)).astype(np.float32)


# ---------------------------------------------------------------------------
# 6. Layer 6: `canopy_pad` (Warm Minor Pad + Harmony Pad + Reverse Swell Suction)
# ---------------------------------------------------------------------------


def canopy_pad_loop(bars: int = 8, *, lush: bool = False) -> np.ndarray:
    """Dark lush F Minor / Phrygian canopy bed blending synth_warm_minor_pad & synth_harmony_pad."""
    total_n = bars * SAMPLES_PER_BAR
    buf = make_stereo_buffer(total_n)
    bar_dur_s = SAMPLES_PER_BAR / float(SAMPLE_RATE)

    for bar_idx in range(bars):
        _, chord_notes = CHORD_VOICINGS[bar_idx % len(CHORD_VOICINGS)]
        freqs = tuple(freq_of(n) for n in chord_notes)
        warm = synth_warm_minor_pad(
            freqs,
            duration=bar_dur_s * 1.04,
            start_cutoff_hz=520.0 if not lush else 720.0,
            end_cutoff_hz=1280.0 if not lush else 2100.0,
        )
        harm = synth_harmony_pad(
            freqs,
            duration=bar_dur_s * 1.04,
            cutoff_hz=1450.0 if not lush else 2350.0,
        )
        m = min(warm.shape[0], harm.shape[0])
        pad = warm[:m] * np.float32(0.68) + harm[:m] * np.float32(0.36 if lush else 0.26)
        mix_into(buf, pad, bar_idx * SAMPLES_PER_BAR, gain=0.92)

    buf = highpass_filter(buf, cutoff_hz=145.0, order=2, sample_rate=SAMPLE_RATE)
    if lush:
        buf = stereo_reverb_swell(buf, wet_curve=0.42, feedback=0.82, damp=0.42, sample_rate=SAMPLE_RATE)
    else:
        buf = stereo_reverb_swell(buf, wet_curve=0.22, feedback=0.72, damp=0.48, sample_rate=SAMPLE_RATE)
    buf = stereo_width_sculpt(
        buf, sub_mono_hz=150.0, mid_width=1.22, high_width=1.42, sample_rate=SAMPLE_RATE
    )
    peak = float(np.max(np.abs(buf)))
    if peak > 1e-5:
        buf = (buf * np.float32(0.76 / peak)).astype(np.float32)
    return buf.astype(np.float32)


def canopy_reverse_suction_1bar(seed: int = 12650) -> np.ndarray:
    """Bar 24 / Bar 72 exponential effect_reverse_swell suction pulling directly into the Drop."""
    snare_src = synth_canopy_dubstep_snare(duration=0.30, tone_hz=215.0, cavernous=True, seed=seed)
    chime_src = synth_opl_fm_bell(freq_of("F5"), duration=0.45, mod_index=3.2, seed=seed + 1)
    src = make_stereo_buffer(max(snare_src.shape[0], chime_src.shape[0]))
    mix_into(src, snare_src, 0, gain=0.80)
    mix_into(src, chime_src, 0, gain=0.45, pan=0.15)
    swell = effect_reverse_swell(
        src,
        duration_samples=SAMPLES_PER_BAR,
        curve=2.45,
        reverb_tail=True,
        sample_rate=SAMPLE_RATE,
    )
    swell = highpass_filter(swell, cutoff_hz=185.0, order=2, sample_rate=SAMPLE_RATE)
    return (swell * np.float32(0.88)).astype(np.float32)


__all__ = [
    "LeadRow",
    "RETRO_DROP1_8BAR",
    "RETRO_DROP2_CLIMAX_8BAR",
    "RETRO_INTRO_4BAR",
    "RETRO_STAGE_MOTIF_4BAR",
    "apply_drum_slice_turnaround",
    "canopy_pad_loop",
    "canopy_reverse_suction_1bar",
    "chime_outro_unresolved_tail_4bars",
    "chip_arp_sparkle_loop",
    "combine_bass_bus",
    "drums_breakdown_woodpecker_loop",
    "drums_canopy_build_8bars",
    "drums_drop_loop",
    "drums_intro_loop",
    "lead_breathing_gaps",
    "retro_lead_loop",
    "sub_bass_loop",
    "sub_bass_pre_drop_1bar",
    "synth_canopy_dubstep_kick",
    "synth_canopy_dubstep_snare",
    "wobble_retro_bass_loop",
]
