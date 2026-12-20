# SPDX-License-Identifier: CC-BY-SA-4.0
# Copyright 2026 Dustin Massop
"""Per-act procedural synthesis & groovebox pattern engines for Meridian Odyssey (9:00)."""
# pylint: disable=too-many-lines,line-too-long,too-many-statements,too-many-branches

from __future__ import annotations

from typing import Any

import numpy as np

from groovebox import (
    AccentFlangerDriveMacro,
    CallResponseSequencer,
    ChopBassNote,
    ChopBassSequencer,
    CrossfadeStemBus,
    IDMPolyrhythmEngine,
    LockState,
    ProbabilityFillGrid,
    PumpTarget,
    SidechainPumpMatrix,
    StepEvent,
    TempoBridgeRamp,
    VelocityRoundRobinVoice,
    apply_state_morph,
    humanize_grid,
    render_choke_group,
    render_step_sequence,
    sync_lfo,
)
from synth import (
    bandpass_filter,
    bus_soft_clip,
    effect_beat_repeat,
    effect_dotted_delay,
    effect_reverse_swell,
    effect_stereo_chorus,
    effect_tape_stop,
    formant_filter_morph,
    highpass_filter,
    lowpass_filter,
    lowpass_sweep,
    make_stereo_buffer,
    mix_into,
    parallel_drum_glue,
    soft_clip,
    stereo_reverb_swell,
    stereo_width_sculpt,
    synth_80s_polysynth,
    synth_agro_kick,
    synth_agro_reese_bass,
    synth_agro_snare,
    synth_atabaque_tom,
    synth_baile_kick,
    synth_baile_vocal_chop,
    synth_cello_legato,
    synth_cuica_perc,
    synth_didgeridoo_drone,
    synth_dusty_kick,
    synth_fm_bass,
    synth_gated_snare,
    synth_groovy_mid_bass,
    synth_grungy_cowbell_saw,
    synth_hihat,
    synth_kalimba_tine,
    synth_kick,
    synth_nylon_guitar,
    synth_opl_fm_bell,
    synth_phonk_hat,
    synth_pulse_duty_lead,
    synth_pwm_bass,
    synth_room_snare_rim,
    synth_shaker,
    synth_snare_rim,
    synth_sub_bass,
    synth_supersaw_pad,
    synth_trap_hihat,
    synth_upright_piano,
    synth_vocal_pad_choir,
    synth_wood_xylophone,
    to_stereo,
    trance_gate_chopper,
    transient_shaper,
)
from tracks.meridian_odyssey.config import (
    ACTS,
    CORE_BASS_ROOTS,
    CORE_CHORD_VOICINGS,
    HARMONY_TRACK,
    LYDIAN_CHORD_VOICINGS,
    PHRYGIAN_BASS_ROOTS,
    PHRYGIAN_CHORD_VOICINGS,
    SAMPLE_RATE,
    TRACK_NAMES,
    freq_of,
    midi_to_freq,
    note_to_midi,
    samples_per_bar_for_bpm,
)

# Unifying 4-bar Meridian Motif in D Minor / Dorian: (bar_offset, step_16, note, dur_steps, vel)
MERIDIAN_MOTIF_EVENTS: tuple[tuple[int, int, str, float, float], ...] = (
    (0, 0, "D5", 3.0, 0.88),
    (0, 4, "F5", 3.0, 0.84),
    (0, 8, "A5", 4.0, 0.92),
    (0, 14, "G5", 2.0, 0.78),
    (1, 0, "F5", 4.0, 0.86),
    (1, 6, "E5", 3.0, 0.80),
    (1, 10, "D5", 4.0, 0.84),
    (2, 0, "C5", 3.0, 0.84),
    (2, 4, "E5", 3.0, 0.86),
    (2, 8, "G5", 4.0, 0.90),
    (2, 14, "F5", 2.0, 0.80),
    (3, 0, "G5", 3.5, 0.86),
    (3, 6, "F5", 3.0, 0.82),
    (3, 10, "E5", 4.0, 0.78),
)


# Catchy Act I / Act VIII 4-bar rhythmic hook strictly in D Natural Minor {D, E, F, G, A, Bb, C}:
# (bar_offset_0_to_3, step_16, note_name, dur_steps, velocity)
ACT1_HOOK_4BAR: tuple[tuple[int, int, str, float, float], ...] = (
    (0, 0, "D5", 2.0, 0.94),
    (0, 3, "F5", 2.0, 0.88),
    (0, 6, "A5", 2.5, 0.96),
    (0, 10, "G5", 2.0, 0.86),
    (0, 14, "F5", 1.5, 0.82),
    (1, 0, "F5", 2.0, 0.90),
    (1, 4, "D5", 2.0, 0.86),
    (1, 6, "A4", 2.5, 0.88),
    (1, 10, "C5", 2.5, 0.90),
    (2, 0, "C5", 2.0, 0.92),
    (2, 3, "F5", 2.0, 0.88),
    (2, 6, "A5", 2.5, 0.96),
    (2, 10, "G5", 2.5, 0.90),
    (3, 0, "G5", 2.0, 0.92),
    (3, 4, "F5", 2.0, 0.88),
    (3, 8, "E5", 2.5, 0.84),
    (3, 12, "C5", 2.0, 0.86),
)

# Act III 8-bar punchy call-and-response lead strictly in D Natural Minor {D, E, F, G, A, Bb, C}
# Emphasizes chord tones (D, F, A, C) on downbeats with 1-2 beat breathing rests every bar:
ACT3_LEAD_MELODY_8BAR: tuple[tuple[int, int, str, float, float], ...] = (
    # Bar 0 (Dm9): punchy 3-note call -> Beat 4 rest
    (0, 0, "D5", 2.5, 0.96),
    (0, 6, "F5", 1.8, 0.88),
    (0, 8, "A5", 3.2, 0.98),
    # Bar 1 (Bbmaj7): Beats 1-2 rest (dotted delay breathes) -> 2-note response
    (1, 8, "F5", 2.8, 0.92),
    (1, 12, "D5", 2.5, 0.88),
    # Bar 2 (Fmaj9): chord-tone climb -> Beat 4 rest
    (2, 0, "C5", 2.5, 0.92),
    (2, 4, "F5", 2.5, 0.90),
    (2, 8, "A5", 3.2, 0.96),
    # Bar 3 (Csus4): Beat 1 rest -> concise answer -> Beat 4 rest
    (3, 4, "G5", 2.8, 0.92),
    (3, 8, "F5", 2.8, 0.88),
    # Bar 4 (Dm9): high chord-tone call -> Beat 4 rest
    (4, 0, "A5", 2.5, 0.98),
    (4, 6, "G5", 1.8, 0.88),
    (4, 8, "F5", 3.2, 0.94),
    # Bar 5 (Bbmaj7): Beats 1-2 rest -> expressive Bb5 -> A5 lift
    (5, 8, "Bb5", 2.8, 0.96),
    (5, 12, "A5", 2.5, 0.90),
    # Bar 6 (Fmaj9): peak C6 call -> Beat 4 rest
    (6, 0, "C6", 2.8, 1.00),
    (6, 6, "A5", 1.8, 0.90),
    (6, 8, "G5", 3.2, 0.94),
    # Bar 7 (Csus4): Beats 1-2 rest -> clean D-minor turnaround
    (7, 8, "G5", 2.2, 0.92),
    (7, 11, "F5", 2.2, 0.88),
    (7, 14, "D5", 1.8, 0.90),
)


def _empty_act_stems(num_samples: int) -> dict[str, np.ndarray]:
    """Allocate zeroed stereo buffers for all 7 track layers."""
    return {name: make_stereo_buffer(num_samples) for name in TRACK_NAMES}


def _tile_to_length(loop: np.ndarray, total_samples: int) -> np.ndarray:
    """Tile a stereo loop cleanly to exact length ``total_samples``."""
    n_loop = loop.shape[0]
    if n_loop <= 0 or total_samples <= 0:
        return make_stereo_buffer(max(0, total_samples))
    reps = (total_samples + n_loop - 1) // n_loop
    return np.tile(loop, (reps, 1))[:total_samples].astype(np.float32)


def _chord_freqs(voicings: tuple[tuple[str, tuple[str, ...]], ...], bar_idx: int) -> list[float]:
    """Return Hz frequency list for a 0-based bar index."""
    _, notes = voicings[bar_idx % len(voicings)]
    return [freq_of(n) for n in notes]


def _fit_buffer(buf: np.ndarray, target_len: int) -> np.ndarray:
    """Trim or zero-pad stereo buffer to exact length ``target_len``."""
    st = to_stereo(buf)
    if st.shape[0] == target_len:
        return st.astype(np.float32)
    if st.shape[0] > target_len:
        return st[:target_len].astype(np.float32)
    out = make_stereo_buffer(target_len)
    out[: st.shape[0]] = st
    return out


def _apply_fade_edges(buf: np.ndarray, fade_in_s: float = 0.015, fade_out_s: float = 0.025) -> np.ndarray:
    """Apply click-free cosine fade-in / fade-out edges."""
    out = buf.copy()
    n = out.shape[0]
    fi = min(n // 4, max(0, int(round(fade_in_s * SAMPLE_RATE))))
    fo = min(n // 4, max(0, int(round(fade_out_s * SAMPLE_RATE))))
    if fi >= 2:
        env = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, fi, dtype=np.float32)))
        out[:fi] *= env[:, np.newaxis]
    if fo >= 2:
        env = 0.5 * (1.0 + np.cos(np.linspace(0.0, np.pi, fo, dtype=np.float32)))
        out[-fo:] *= env[:, np.newaxis]
    return out


# ---------------------------------------------------------------------------
# Act I — Meridian Pulse Opening (0:00–1:06, 116 BPM, Medium-High Energy)
# ---------------------------------------------------------------------------


def render_act1_mist_piano() -> dict[str, np.ndarray]:  # pylint: disable=too-many-locals
    """Act I: immediate 116 BPM medium-high groove, FM bass, upright piano/FM bell hook & stabs."""
    act = ACTS[0]
    total_n = act.end_sample - act.start_sample
    spb = samples_per_bar_for_bpm(act.bpm)
    stems = _empty_act_stems(total_n)

    # 1) Punchy rhythmic drum foundation (kick + snare/rim + VelocityRoundRobinVoice choked hats)
    k_tight = synth_kick(duration=0.25, start_freq=156.0, end_freq=45.0, drive=2.2)
    k_body = synth_dusty_kick(duration=0.26, start_freq=124.0, end_freq=44.0)
    k_combo = (k_tight * np.float32(0.72) + k_body[: k_tight.shape[0]] * np.float32(0.36)).astype(np.float32)
    sn_crisp = synth_snare_rim(duration=0.19, tone_freq=212.0, rim_freq=910.0, seed=11101)
    hat_c_rr = VelocityRoundRobinVoice(
        synth_hihat(duration=0.052, is_open=False, velocity=0.92, seed=11102),
        layers=4,
        pitch_cents=9.0,
        seed=11102,
    )
    hat_o = synth_hihat(duration=0.18, is_open=True, velocity=0.88, seed=11103)
    shk_rr = VelocityRoundRobinVoice(
        synth_shaker(duration=0.06, velocity=0.82, seed=11104),
        layers=4,
        seed=11104,
    )

    drums_4b = make_stereo_buffer(4 * spb)
    hat_events: list[tuple[int, np.ndarray, float, float]] = []
    for b_i in range(4):
        b0 = b_i * spb
        # Driving syncopated electronic groove: kicks on 0, 6, 10 (+ pickup 14 on even bars)
        mix_into(drums_4b, k_combo, b0, gain=1.00)
        mix_into(drums_4b, k_combo, b0 + (6 * spb) // 16, gain=0.80)
        mix_into(drums_4b, k_combo, b0 + (10 * spb) // 16, gain=0.94)
        if b_i % 2 == 1:
            mix_into(drums_4b, k_combo, b0 + (14 * spb) // 16, gain=0.70)
        # Crisp backbeat snare on 2 & 4 + light ghost snare on 15 (bar 4 turnaround)
        mix_into(drums_4b, sn_crisp, b0 + (4 * spb) // 16, gain=0.88, pan=-0.05)
        mix_into(drums_4b, sn_crisp, b0 + (12 * spb) // 16, gain=0.94, pan=0.05)
        if b_i == 3:
            mix_into(drums_4b, sn_crisp, b0 + (15 * spb) // 16, gain=0.58, pan=0.10)

        grid = humanize_grid(list(range(16)), spb, swing=0.54, jitter_ms=1.6, seed=11110 + b_i)
        for st_idx, (off_s, vel) in enumerate(grid):
            if st_idx in (6, 14):
                hat_events.append((b0 + off_s, hat_o, vel * 0.56, 0.22))
            else:
                hat_events.append(
                    (b0 + off_s, hat_c_rr.hit(vel), vel * (0.52 if st_idx % 2 == 0 else 0.36), -0.18 if st_idx % 2 == 0 else 0.18)
                )
            if st_idx % 2 == 1:
                mix_into(drums_4b, shk_rr.hit(vel * 0.65), b0 + off_s, gain=0.28, pan=0.24 if st_idx % 4 == 1 else -0.24)

    drums_4b += render_choke_group(hat_events, 4 * spb, choke_fade_ms=4.0)
    drums_4b = transient_shaper(drums_4b, attack_boost=0.32, sustain_cut=0.20)
    drums_4b = parallel_drum_glue(drums_4b, threshold_db=-17.0, ratio=4.2, wet=0.34)
    drums_full = _tile_to_length(drums_4b, total_n)

    # Bar 1-2 brisk pickup: kick + crisp hats launch immediately, opening cleanly into full Bar 3 drop
    pickup_n = min(total_n, 2 * spb)
    if pickup_n > 0:
        drums_full[:pickup_n] = lowpass_sweep(drums_full[:pickup_n], start_hz=1100.0, end_hz=14000.0, order=2)

    # 2) Active melodic bassline (strict mono <120 Hz sub + punchy synth_fm_bass) starting at Bar 2
    sub_4b = make_stereo_buffer(4 * spb)
    fm_4b = make_stereo_buffer(4 * spb)
    # Melodic D Minor FM bass riff: (step_16, semitone_offset_from_root_oct2, dur_steps, vel)
    fm_riff = (
        (0, 0, 2.0, 1.00),
        (3, 7, 1.5, 0.84),
        (6, 12, 2.0, 0.90),
        (8, 10, 1.5, 0.82),
        (10, 0, 2.0, 0.94),
        (13, 7, 1.5, 0.84),
        (15, 10, 1.0, 0.78),
    )
    sub_steps = ((0, 3.0, 1.0), (6, 2.5, 0.84), (10, 3.0, 0.94), (14, 1.5, 0.78))
    for b_i in range(4):
        f_sub = freq_of(CORE_BASS_ROOTS[b_i])
        root_midi = note_to_midi(CORE_BASS_ROOTS[b_i]) + 12
        for st, d_st, vel in sub_steps:
            s0 = b_i * spb + (st * spb) // 16
            dur_s = (d_st * spb) / (16.0 * SAMPLE_RATE)
            s_sig = synth_sub_bass(f_sub, duration=dur_s, attack_s=0.006, punch_start_hz=f_sub * 1.8, punch_ms=16.0)
            s_sig = lowpass_filter(s_sig, cutoff_hz=112.0, order=4)
            mix_into(sub_4b, s_sig, s0, gain=0.90 * vel, pan=0.0)

        for idx_f, (st, semi_off, d_st, vel) in enumerate(fm_riff):
            s0 = b_i * spb + (st * spb) // 16
            dur_s = max(0.14, (d_st * spb) / (16.0 * SAMPLE_RATE))
            # Snap strictly to D natural minor pitch classes {D=2, E=4, F=5, G=7, A=9, Bb=10, C=0}
            cand_m = root_midi + semi_off
            if cand_m % 12 not in (0, 2, 4, 5, 7, 9, 10):
                cand_m -= 1
            fm_sig = synth_fm_bass(
                midi_to_freq(cand_m),
                duration=dur_s,
                mod_index=3.1,
                cutoff_hz=2400.0,
                sub_mix=0.06,
                velocity=vel,
                seed=11200 + b_i * 19 + idx_f,
            )
            fm_sig = highpass_filter(fm_sig, cutoff_hz=118.0, order=2)
            mix_into(fm_4b, fm_sig, s0, gain=0.72, pan=0.0)

    sub_full = make_stereo_buffer(total_n)
    fm_full = make_stereo_buffer(total_n)
    bass_enter = min(total_n, 2 * spb)
    if total_n > bass_enter:
        sub_full[bass_enter:] = _tile_to_length(sub_4b, total_n - bass_enter)
        fm_full[bass_enter:] = _tile_to_length(fm_4b, total_n - bass_enter)

    # 3) Catchy rhythmic upright piano motif layered with sparkling synth_opl_fm_bell & supersaw stabs
    piano_4b = make_stereo_buffer(4 * spb)
    bell_4b = make_stereo_buffer(4 * spb)
    stab_4b = make_stereo_buffer(4 * spb)
    # Bright rhythmic upright piano chord stabs underneath the melody hook
    chord_rhythm = ((0, 0.88), (3, 0.72), (6, 0.84), (10, 0.80), (14, 0.74))
    for b_i in range(4):
        _, c_notes = CORE_CHORD_VOICINGS[b_i]
        for st, vel in chord_rhythm:
            s0 = b_i * spb + (st * spb) // 16
            for n_i, n_name in enumerate(c_notes[:4]):
                p_ch = synth_upright_piano(
                    freq_of(n_name),
                    duration=0.42,
                    velocity=vel * 0.84,
                    felt_softness=0.28,
                    warmth=0.62,
                    seed=11300 + b_i * 23 + st + n_i,
                )
                mix_into(piano_4b, p_ch, s0, gain=0.30, pan=-0.24 + 0.16 * n_i)
        # Punchy rhythmic supersaw stabs on beat 1 & beat 3-and (zero sleepy sustained drones)
        for st, d_beats, vel in ((0, 1.0, 0.86), (10, 0.75, 0.76)):
            s0 = b_i * spb + (st * spb) // 16
            dur_s = (d_beats * spb) / (4.0 * SAMPLE_RATE)
            ss = synth_supersaw_pad(
                _chord_freqs(CORE_CHORD_VOICINGS, b_i),
                duration=dur_s,
                detune_cents=16.0,
                start_cutoff_hz=1200.0,
                peak_cutoff_hz=4200.0,
                end_cutoff_hz=1400.0,
                filter_attack_s=0.06,
                attack_s=0.015,
                release_s=0.12,
                sub_mix=0.0,
                velocity=vel,
                seed=11400 + b_i * 7 + st,
            )
            mix_into(stab_4b, ss, s0, gain=0.46)

    # Catchy rhythmic ACT1_HOOK_4BAR on bright upright piano + sparkling OPL FM bell accents
    for idx_h, (b_off, st, n_name, d_st, vel) in enumerate(ACT1_HOOK_4BAR):
        s0 = b_off * spb + (st * spb) // 16
        dur_s = max(0.22, (d_st * spb) / (16.0 * SAMPLE_RATE) * 1.15)
        p_hook = synth_upright_piano(
            freq_of(n_name),
            duration=dur_s,
            velocity=vel,
            felt_softness=0.22,
            warmth=0.58,
            seed=11500 + idx_h,
        )
        mix_into(piano_4b, p_hook, s0, gain=0.70, pan=-0.10 if idx_h % 2 == 0 else 0.10)
        b_hook = synth_opl_fm_bell(
            freq_of(n_name),
            duration=min(0.32, dur_s),
            mod_index=3.2,
            velocity=vel * 0.80,
            seed=11560 + idx_h,
        )
        mix_into(bell_4b, b_hook, s0, gain=0.44, pan=0.22 if idx_h % 2 == 0 else -0.22)

    bell_4b = effect_dotted_delay(bell_4b, bpm=float(act.bpm), mix=0.24, feedback=0.34, cutoff_hz=3400.0)
    keys_full = _tile_to_length(piano_4b, total_n)
    lead_full = make_stereo_buffer(total_n)
    # Bells enter full on Bar 3 for immediate lift
    if total_n > bass_enter:
        lead_full[bass_enter:] = _tile_to_length(bell_4b, total_n - bass_enter)
    stabs_full = make_stereo_buffer(total_n)
    if total_n > bass_enter:
        stabs_full[bass_enter:] = _tile_to_length(stab_4b, total_n - bass_enter)

    # 4) Punchy counter-accents ONLY on cello & vocal choir (turnaround bars 4, 8, 12, ... — no sleepy drones!)
    cello_full = make_stereo_buffer(total_n)
    for b_turn in range(3, act.const_bars, 4):
        b0 = b_turn * spb
        for idx_c, (st, n_name, prev_n) in enumerate(((0, "G3", None), (6, "F3", "G3"), (10, "A3", "F3"))):
            s0 = b0 + (st * spb) // 16
            c_acc = synth_cello_legato(
                freq_of(n_name),
                duration=0.45,
                bow_pressure=0.72,
                slide_from_freq=freq_of(prev_n) if prev_n else None,
                glide_ms=45.0,
                attack_s=0.06,
                release_s=0.10,
                velocity=0.86,
                seed=11700 + b_turn * 11 + idx_c,
            )
            mix_into(cello_full, c_acc, s0, gain=0.58, pan=-0.16)

    # Short 1-bar vocal choir uplift swells only on bars 8, 16, 24, 32 (zero breathy wind!)
    for b_sw in (7, 15, 23, 31):
        if b_sw < act.const_bars:
            b0 = b_sw * spb
            sw_pad = synth_vocal_pad_choir(
                _chord_freqs(CORE_CHORD_VOICINGS, 3),
                duration=spb / float(SAMPLE_RATE),
                vowel="ah",
                end_vowel="oo",
                breathiness=0.02,
                attack_s=0.22,
                release_s=0.24,
                velocity=0.80,
                seed=11800 + b_sw,
            )
            mix_into(stabs_full, sw_pad, b0, gain=0.52)

    # Subtle bridge smoothing on final 2 bars into Act II (same 116 BPM — instant seamless handoff)
    stems["drums_hybrid"] = drums_full
    stems["sub_bass"] = sub_full
    stems["mid_bass"] = fm_full
    stems["keys_plucks"] = keys_full
    stems["strings_cello"] = cello_full
    stems["lead_hooks"] = lead_full
    stems["choir_pads"] = stabs_full

    return stems


# ---------------------------------------------------------------------------
# Act II — Deep Desert Pulse (1:05–2:15, 116 BPM -> 128 BPM Bridge, Medium-Chill)
# ---------------------------------------------------------------------------


def render_act2_desert_pulse() -> dict[str, np.ndarray]:  # pylint: disable=too-many-locals
    """Act II: 5/8+7/8 IDM polyrhythm, didgeridoo sub, kalimba, xylophone, FM bass & crossfade."""
    act = ACTS[1]
    total_n = act.end_sample - act.start_sample
    const_n = act.ramp_start_sample - act.start_sample
    ramp_n = act.end_sample - act.ramp_start_sample
    spb = samples_per_bar_for_bpm(act.bpm)

    stems = _empty_act_stems(total_n)

    # 1) IDMPolyrhythmEngine (5/8 + 7/8 over 4/4) driving desert kick/rim + wood xylophone
    idm = IDMPolyrhythmEngine(spb, rush_ms=10.0, drag_ms=14.0, ratchet_prob=0.14, seed=12101)
    poly_events = idm.generate_interlocking_pattern(bars=4, mode="groove")
    k_desert = synth_dusty_kick(duration=0.30, start_freq=126.0, end_freq=44.0)
    sn_rim = synth_room_snare_rim(duration=0.22, seed=12120)
    wood_hi_clip = synth_wood_xylophone(freq_of("A5"), duration=0.18, mallet_hardness=0.70, seed=12110)
    wood_lo_clip = synth_wood_xylophone(freq_of("D5"), duration=0.20, mallet_hardness=0.58, seed=12111)
    poly_4b = idm.render_events(
        poly_events,
        bars=4,
        voices={
            "kick": k_desert,
            "snare": sn_rim,
            "rim": wood_lo_clip,
            "tick": wood_hi_clip,
        },
        gain=0.72,
    )

    # Grounding 116 BPM desert pulse drums (dusty kick + room snare rim + shaker)
    shk_rr = VelocityRoundRobinVoice(
        synth_shaker(duration=0.065, velocity=0.95, seed=12125),
        layers=4,
        seed=12125,
    )
    drum_events = [
        StepEvent(0, k_desert, velocity=0.96),
        StepEvent(6, k_desert, velocity=0.70, prob=0.92),
        StepEvent(10, k_desert, velocity=0.84),
        StepEvent(4, sn_rim, velocity=0.78, pan=-0.08),
        StepEvent(12, sn_rim, velocity=0.88, pan=0.08),
        StepEvent(15, sn_rim, velocity=0.44, prob=0.75, condition="2:2", pan=-0.12),
    ] + [
        StepEvent(st, shk_rr, velocity=0.45 if st % 2 == 1 else 0.62, pan=(-0.22 if st % 4 == 0 else 0.22))
        for st in range(0, 16, 2)
    ]
    drums_4b = render_step_sequence(drum_events, spb, bars=4, swing=0.55, jitter_ms=2.2, seed=12130)
    drums_4b = (drums_4b + poly_4b * np.float32(0.55)).astype(np.float32)
    stems["drums_hybrid"][:const_n] = _tile_to_length(drums_4b, const_n)

    # 2) Didgeridoo drone strictly mono < 120 Hz sub anchor
    didge_4b = make_stereo_buffer(4 * spb)
    bar_s = spb / float(SAMPLE_RATE)
    for b_i in range(4):
        root_hz = freq_of(CORE_BASS_ROOTS[b_i]) * 2.0  # D2=73.42, Bb1=58.27, F1*2=87.31, C2=65.41
        if root_hz > 92.0:
            root_hz *= 0.5
        d_sig = synth_didgeridoo_drone(
            freq=root_hz,
            duration=bar_s + 0.08,
            formant_rate_hz=0.52,
            breath_rate_hz=116.0 / 60.0,
            breath_depth=0.32,
            bore_drive=1.65,
            sub_weight=0.62,
            seed=12200 + b_i,
        )
        mix_into(didge_4b, d_sig, b_i * spb, gain=0.84)
    # Keep < 120 Hz strictly mono
    didge_4b = stereo_width_sculpt(didge_4b, sub_mono_hz=120.0, mid_width=0.95, high_width=1.05)
    stems["sub_bass"][:const_n] = _tile_to_length(didge_4b, const_n)

    # 3) Punchy synth_fm_bass desert pocket
    fm_4b = make_stereo_buffer(4 * spb)
    fm_steps = (0, 3, 6, 8, 11, 14)
    for b_i in range(4):
        root_midi = note_to_midi(CORE_BASS_ROOTS[b_i]) + 12
        for idx, st in enumerate(fm_steps):
            s0 = b_i * spb + (st * spb) // 16
            note_m = root_midi + (7 if idx in (2, 5) else (12 if idx == 4 else 0))
            note_m = HARMONY_TRACK.snap_to_harmony(note_m, bar=act.start_bar + b_i)
            fm_sig = synth_fm_bass(
                midi_to_freq(note_m),
                duration=0.22,
                mod_index=2.8,
                cutoff_hz=1900.0,
                sub_mix=0.08,  # Let didgeridoo own < 120 Hz sub
                velocity=0.86 if idx in (0, 3) else 0.70,
                seed=12300 + b_i * 13 + idx,
            )
            fm_sig = highpass_filter(fm_sig, cutoff_hz=115.0, order=2)
            mix_into(fm_4b, fm_sig, s0, gain=0.64, pan=0.0)
    stems["mid_bass"][:const_n] = _tile_to_length(fm_4b, const_n)

    # 4) Kalimba tine + wood xylophone weaving Meridian motif
    kalimba_4b = make_stereo_buffer(4 * spb)
    for b_off, st, n_name, d_st, vel in MERIDIAN_MOTIF_EVENTS:
        s0 = b_off * spb + (st * spb) // 16
        k_sig = synth_kalimba_tine(
            freq_of(n_name) * 0.5,  # Warm D4-A4 register
            duration=min(0.85, (d_st * spb) / (16.0 * SAMPLE_RATE) * 1.35),
            velocity=vel,
            brightness=0.58,
            seed=12400 + b_off * 19 + st,
        )
        mix_into(kalimba_4b, k_sig, s0, gain=0.72, pan=-0.24 if st < 8 else 0.24)
    # Subtle xylophone sparkles answering rests
    for b_i in range(4):
        _, c_notes = CORE_CHORD_VOICINGS[b_i]
        for st in (2, 7, 13):
            s0 = b_i * spb + (st * spb) // 16
            x_sig = synth_wood_xylophone(
                freq_of(c_notes[(b_i + st) % len(c_notes)]) * 2.0,
                duration=0.18,
                velocity=0.64,
                seed=12460 + b_i * 7 + st,
            )
            mix_into(kalimba_4b, x_sig, s0, gain=0.44, pan=0.32 if st == 2 else -0.28)
    kalimba_4b = effect_dotted_delay(kalimba_4b, bpm=float(act.bpm), mix=0.26, feedback=0.38, cutoff_hz=2600.0)
    stems["keys_plucks"][:const_n] = _tile_to_length(kalimba_4b, const_n)

    # Subtle choir breath hover in second half of Act II
    if const_n > 12 * spb:
        ch_4b = make_stereo_buffer(4 * spb)
        for b_i in range(4):
            pad = synth_vocal_pad_choir(
                _chord_freqs(CORE_CHORD_VOICINGS, b_i),
                duration=bar_s + 0.2,
                vowel="oh",
                end_vowel="ah",
                velocity=0.64,
                seed=12500 + b_i,
            )
            mix_into(ch_4b, pad, b_i * spb, gain=0.36)
        stems["choir_pads"][12 * spb : const_n] = _tile_to_length(ch_4b, const_n - 12 * spb)

    # 5) 4-Bar Transition: TempoBridgeRamp 116 -> 128 + CrossfadeStemBus + LockState HPF sweep + effect_reverse_swell
    ramp = TempoBridgeRamp(act.ramp_start_bpm, act.ramp_end_bpm, act.ramp_bars, curve="cosine")
    # Palette A: desert IDM drums; Palette B: 4-on-the-floor house kick + snare lift
    desert_ramp = ramp.render_events(drum_events, steps_per_bar=16, swing=0.53, seed=12601)
    house_kick = synth_kick(duration=0.28, start_freq=156.0, end_freq=46.0, drive=2.3)
    house_clap = synth_snare_rim(duration=0.18, tone_freq=220.0, rim_freq=920.0, seed=12610)
    house_events = [
        StepEvent(0, house_kick, velocity=1.0),
        StepEvent(4, house_kick, velocity=0.96),
        StepEvent(4, house_clap, velocity=0.78),
        StepEvent(8, house_kick, velocity=0.98),
        StepEvent(12, house_kick, velocity=0.96),
        StepEvent(12, house_clap, velocity=0.84),
    ]
    house_ramp = ramp.render_events(house_events, steps_per_bar=16, seed=12620)

    xfade = CrossfadeStemBus(["desert"], ["house"], curve="cosine", sub_mono_hz=120.0)
    st_a, st_b = xfade.build_lock_states(
        "desert_out",
        "house_snap",
        state_a_kwargs={"hpf_hz": 35.0, "reverb_wet": 0.04},
        state_b_kwargs={"hpf_hz": 780.0, "reverb_wet": 0.24},
    )
    bridged_drums = xfade.crossfade_stems(
        {"desert": desert_ramp, "house": house_ramp},
        0,
        ramp.total_samples,
        state_a=st_a,
        state_b=st_b,
    )
    # Final beat crisp snap into 4-on-the-floor clarity
    snap_len = min(bridged_drums.shape[0] // 4, int(0.45 * SAMPLE_RATE))
    if snap_len > 16:
        bridged_drums[-snap_len:] = house_ramp[-snap_len:]

    # 4-bar reverse swell built from a rich chord stab
    stab_src = synth_80s_polysynth(_chord_freqs(CORE_CHORD_VOICINGS, 0), duration=0.85, velocity=0.95)
    rev_swell = effect_reverse_swell(stab_src, duration_samples=ramp_n, curve=2.4, reverb_tail=True)

    stems["drums_hybrid"][const_n:] = _fit_buffer(bridged_drums, ramp_n)
    stems["choir_pads"][const_n:] = _fit_buffer(rev_swell * np.float32(0.74), ramp_n)
    # Fade desert didgeridoo out gently over first half of bridge so HPF tension hits cleanly
    fade_sub = _tile_to_length(didge_4b, ramp_n)
    fade_sub *= np.linspace(0.85, 0.0, ramp_n, dtype=np.float32)[:, np.newaxis]
    stems["sub_bass"][const_n:] = fade_sub

    return stems


# ---------------------------------------------------------------------------
# Act III — Kinetic House / Big Beat Lift (2:15–3:20, 128 BPM, Hard)
# ---------------------------------------------------------------------------


def render_act3_kinetic_house() -> dict[str, np.ndarray]:  # pylint: disable=too-many-locals
    """Act III: supersaw pad, 80s polysynth, transient/parallel glue drums, SidechainPumpMatrix."""
    act = ACTS[2]
    total_n = act.end_sample - act.start_sample
    spb = samples_per_bar_for_bpm(act.bpm)
    bar_s = spb / float(SAMPLE_RATE)
    stems = _empty_act_stems(total_n)

    # 1) Punchy 128 BPM 4-on-the-floor + Big Beat drums w/ transient_shaper & parallel_drum_glue
    k_house = synth_kick(duration=0.28, start_freq=162.0, end_freq=45.0, drive=2.6)
    sn_house = synth_snare_rim(duration=0.20, tone_freq=215.0, rim_freq=900.0, seed=13101)
    hat_c = synth_hihat(duration=0.05, is_open=False, velocity=0.85, seed=13102)
    hat_o = synth_hihat(duration=0.20, is_open=True, velocity=0.90, seed=13103)

    kick_4b = make_stereo_buffer(4 * spb)
    snare_4b = make_stereo_buffer(4 * spb)
    hat_events: list[tuple[int, np.ndarray, float, float]] = []
    for b_i in range(4):
        b0 = b_i * spb
        for beat in range(4):
            mix_into(kick_4b, k_house, b0 + (beat * spb) // 4, gain=1.0)
        mix_into(snare_4b, sn_house, b0 + (4 * spb) // 16, gain=0.92)
        mix_into(snare_4b, sn_house, b0 + (12 * spb) // 16, gain=0.96)
        # Big-beat syncopated ghost snare & pickup kick on bars 2/4
        if b_i % 2 == 1:
            mix_into(snare_4b, sn_house, b0 + (7 * spb) // 16, gain=0.48, pan=-0.12)
            mix_into(kick_4b, k_house, b0 + (14 * spb) // 16, gain=0.72)

        grid = humanize_grid(list(range(16)), spb, swing=0.54, jitter_ms=1.8, seed=13110 + b_i)
        for st_idx, (off_s, vel) in enumerate(grid):
            is_open = st_idx in (2, 6, 10, 14)
            clip = hat_o if is_open else hat_c
            hat_events.append((b0 + off_s, clip, vel * (0.62 if is_open else 0.44), 0.16 if is_open else -0.14))

    hats_4b = render_choke_group(hat_events, 4 * spb, choke_fade_ms=4.5)
    drums_4b = (kick_4b + snare_4b + hats_4b).astype(np.float32)
    drums_4b = transient_shaper(drums_4b, attack_boost=0.38, sustain_cut=0.22)
    drums_4b = parallel_drum_glue(drums_4b, threshold_db=-16.0, ratio=4.5, wet=0.36)

    drums_full = _tile_to_length(drums_4b, total_n)
    kick_trig_full = _tile_to_length(kick_4b, total_n)
    snare_trig_full = _tile_to_length(snare_4b, total_n)

    # 2) Clean mono < 115 Hz sub_bass + punchy groovy mid_bass
    sub_4b = make_stereo_buffer(4 * spb)
    mid_4b = make_stereo_buffer(4 * spb)
    bass_pattern = ((0, 3.0), (4, 2.5), (7, 1.5), (8, 3.0), (12, 2.5), (15, 1.0))
    for b_i in range(4):
        f_sub = freq_of(CORE_BASS_ROOTS[b_i])
        for st, d_st in bass_pattern:
            s0 = b_i * spb + (st * spb) // 16
            dur_s = (d_st * spb) / (16.0 * SAMPLE_RATE)
            s_sig = synth_sub_bass(f_sub, duration=dur_s, attack_s=0.005, punch_start_hz=f_sub * 1.9, punch_ms=18.0)
            s_sig = lowpass_filter(s_sig, cutoff_hz=112.0, order=4)
            mix_into(sub_4b, s_sig, s0, gain=0.92, pan=0.0)

            f_mid = f_sub * (4.0 if st in (7, 15) else 2.0)
            m_sig = synth_groovy_mid_bass(f_mid, duration=dur_s, cutoff_hz=920.0)
            m_sig = highpass_filter(m_sig, cutoff_hz=120.0, order=2)
            mix_into(mid_4b, m_sig, s0, gain=0.70, pan=0.0)

    sub_full = _tile_to_length(sub_4b, total_n)
    mid_full = _tile_to_length(mid_4b, total_n)

    # 3) Carved, warmer 7-voice synth_supersaw_pad strictly in pure D Minor (no jazzy #11 clashes)
    pad_8b = make_stereo_buffer(8 * spb)
    for b_i in range(8):
        pad = synth_supersaw_pad(
            _chord_freqs(CORE_CHORD_VOICINGS, b_i),
            duration=bar_s + 0.14,
            detune_cents=17.0,
            start_cutoff_hz=580.0,
            peak_cutoff_hz=3100.0,
            end_cutoff_hz=1500.0,
            filter_attack_s=0.40,
            attack_s=0.14,
            release_s=0.24,
            sub_mix=0.0,
            velocity=0.82,
            seed=13300 + b_i,
        )
        mix_into(pad_8b, pad, b_i * spb, gain=0.42)
    # Gentle mid-band pocket carve (~850-2200 Hz) so the Act III lead cuts through cleanly
    mid_dip = bandpass_filter(pad_8b, 850.0, 2200.0, order=2)
    pad_8b = (pad_8b - mid_dip * np.float32(0.34)).astype(np.float32)

    # Sparser off-beat synth_80s_polysynth rhythmic backing accents strictly in D Minor
    stab_steps = ((3, 1.5, 0.78), (10, 1.5, 0.82), (14, 1.25, 0.76))
    for b_i in range(8):
        freqs = [f * 2.0 for f in _chord_freqs(CORE_CHORD_VOICINGS, b_i)[:3]]
        for st, d_st, vel in stab_steps:
            s0 = b_i * spb + (st * spb) // 16
            dur_s = (d_st * spb) / (16.0 * SAMPLE_RATE)
            stab = synth_80s_polysynth(freqs, duration=dur_s, velocity=vel * 0.78)
            stab = lowpass_filter(highpass_filter(stab, cutoff_hz=260.0, order=2), cutoff_hz=2300.0, order=2)
            mix_into(pad_8b, stab, s0, gain=0.26)
    pad_full = _tile_to_length(pad_8b, total_n)

    # 4) Expressive, Modern Diatonic Act III Lead w/ 40-50% Negative Space:
    #    Detuned dual-oscillator synth_80s_polysynth (+/-7 cents stereo shimmer + gentle filter
    #    bloom + light soft_clip saturation) + subtle synth_pulse_duty_lead octave harmonic,
    #    with tempo-synced effect_dotted_delay glowing inside the 1-2 beat rests.
    lead_8b = make_stereo_buffer(8 * spb)
    cello_8b = make_stereo_buffer(8 * spb)
    det_up = 2.0 ** (7.0 / 1200.0)
    det_dn = 2.0 ** (-7.0 / 1200.0)
    prev_cello_hz: float | None = None
    for idx_l, (b_off, st, n_name, d_st, vel) in enumerate(ACT3_LEAD_MELODY_8BAR):
        s0 = b_off * spb + (st * spb) // 16
        dur_s = max(0.18, (d_st * spb) / (16.0 * SAMPLE_RATE))
        f_lead = freq_of(n_name)

        # Dual detuned synth_80s_polysynth voices for lush modern electronic lead body
        osc_l = synth_80s_polysynth([f_lead * det_dn, f_lead * 0.5], duration=dur_s, velocity=vel * 0.94)
        osc_r = synth_80s_polysynth([f_lead * det_up, f_lead * 0.5], duration=dur_s, velocity=vel * 0.94)
        dual = make_stereo_buffer(min(osc_l.shape[0], osc_r.shape[0]))
        dual[:, 0] = osc_l[: dual.shape[0], 0] * np.float32(0.76) + osc_r[: dual.shape[0], 1] * np.float32(0.24)
        dual[:, 1] = osc_r[: dual.shape[0], 1] * np.float32(0.76) + osc_l[: dual.shape[0], 0] * np.float32(0.24)
        # Dynamic filter bloom across each phrase hit + warm light saturation
        dual = lowpass_sweep(dual, start_hz=1500.0, end_hz=6400.0, order=2)
        dual = highpass_filter(dual, cutoff_hz=260.0, order=2)
        dual = soft_clip(dual, drive=1.42)
        mix_into(lead_8b, dual, s0, gain=0.72)

        # Subtle upper-octave synth_pulse_duty_lead harmonic shimmer tucked softly behind body
        l_oct = synth_pulse_duty_lead(
            f_lead * 2.0,
            duration=dur_s * 0.92,
            duty=0.25,
            duty_end=0.125,
            vibrato_hz=5.4,
            vibrato_depth=0.0045,
            brightness_hz=7200.0,
            velocity=vel * 0.72,
            seed=13400 + idx_l,
        )
        l_oct = highpass_filter(l_oct, cutoff_hz=680.0, order=2)
        mix_into(lead_8b, l_oct, s0, gain=0.22, pan=0.14 if idx_l % 2 == 0 else -0.14)

        # Light cello support ONLY on strong beat-1 downbeat anchors so rests stay spacious
        if st == 0:
            f_cello = f_lead * 0.5
            c_sig = synth_cello_legato(
                f_cello,
                duration=dur_s * 1.15,
                bow_pressure=0.58,
                slide_from_freq=prev_cello_hz,
                glide_ms=65.0,
                attack_s=0.08,
                release_s=0.16,
                velocity=vel * 0.80,
                seed=13500 + idx_l,
            )
            mix_into(cello_8b, c_sig, s0, gain=0.50, pan=-0.12)
            prev_cello_hz = f_cello

    lead_8b = effect_dotted_delay(lead_8b, bpm=float(act.bpm), mix=0.30, feedback=0.42, cutoff_hz=3100.0)
    lead_full = _tile_to_length(lead_8b, total_n)
    cello_full = _tile_to_length(cello_8b, total_n)

    # Subtle rhythmic kalimba/upright piano handoff across Bars 1..8 gluing Act II -> Act III
    handoff_4b = make_stereo_buffer(4 * spb)
    for b_i in range(4):
        _, c_notes = CORE_CHORD_VOICINGS[b_i]
        for st in (2, 6, 10, 14):
            s0 = b_i * spb + (st * spb) // 16
            k_sig = synth_kalimba_tine(
                freq_of(c_notes[(b_i + st) % len(c_notes)]) * 2.0,
                duration=0.32,
                velocity=0.62,
                seed=13560 + b_i * 11 + st,
            )
            mix_into(handoff_4b, k_sig, s0, gain=0.36, pan=-0.28 if st in (2, 10) else 0.28)
    handoff_n = min(total_n, 8 * spb)
    if handoff_n > 0:
        handoff_seg = _tile_to_length(handoff_4b, handoff_n)
        handoff_seg *= np.linspace(0.90, 0.0, handoff_n, dtype=np.float32)[:, np.newaxis]
        stems["keys_plucks"][:handoff_n] = handoff_seg

    # 5) SidechainPumpMatrix pumping sub, mid_bass, carved pads & gently breathing lead/cello
    pump = SidechainPumpMatrix(
        targets=(
            PumpTarget("sub_bass", depth=0.62, release_ms=95.0, band_mode="full"),
            PumpTarget("mid_bass", depth=0.52, release_ms=95.0, band_mode="full"),
            PumpTarget("choir_pads", depth=0.60, release_ms=130.0, band_mode="mid_high", crossover_hz=120.0),
            PumpTarget("lead_hooks", depth=0.20, release_ms=85.0, band_mode="full"),
            PumpTarget("strings_cello", depth=0.24, release_ms=95.0, band_mode="full"),
        ),
        kick_weight=1.0,
        snare_weight=0.45,
    )
    pumped, _ = pump.process_stems(
        {
            "sub_bass": sub_full,
            "mid_bass": mid_full,
            "choir_pads": pad_full,
            "lead_hooks": lead_full,
            "strings_cello": cello_full,
        },
        kick_trigger=kick_trig_full,
        snare_trigger=snare_trig_full,
    )

    # 6) Transition at Act III end (Bars 33-34): bar-end effect_beat_repeat + effect_tape_stop -> silence
    stems["drums_hybrid"] = drums_full
    stems["sub_bass"] = pumped["sub_bass"]
    stems["mid_bass"] = pumped["mid_bass"]
    stems["strings_cello"] = pumped["strings_cello"]
    stems["lead_hooks"] = pumped["lead_hooks"]
    stems["choir_pads"] = pumped["choir_pads"]

    # Bar 33 (index 32): final-half beat repeat stutter on drums, lead, cello & pads
    b33_s0 = 32 * spb
    b33_mid = b33_s0 + spb // 2
    rep_len = spb // 16
    for t_name in ("drums_hybrid", "lead_hooks", "strings_cello", "choir_pads"):
        if b33_mid + rep_len * 8 <= total_n:
            stut = effect_beat_repeat(
                stems[t_name][b33_mid : b33_mid + rep_len],
                repeat_samples=rep_len,
                num_repeats=8,
                filter_rise=True,
            )
            copy_n = min(total_n - b33_mid, stut.shape[0])
            stems[t_name][b33_mid : b33_mid + copy_n] = stut[:copy_n]

    # Bar 34 (index 33): vinyl effect_tape_stop over first 2.5 beats, then clean silence into Act IV
    b34_s0 = 33 * spb
    stop_len = int(round(spb * 0.65))
    if b34_s0 + stop_len <= total_n:
        for t_name in TRACK_NAMES:
            seg = stems[t_name][b34_s0 : b34_s0 + stop_len]
            if float(np.max(np.abs(seg))) > 1e-4:
                stopped = effect_tape_stop(seg, stop_beats=2.4, bpm=float(act.bpm), curve=2.2)
                stems[t_name][b34_s0 : b34_s0 + stop_len] = stopped
            stems[t_name][b34_s0 + stop_len :] = 0.0

    return stems


# ---------------------------------------------------------------------------
# Act IV — Glass Cathedral Breakdown (3:20–4:25, 104 BPM -> 140 BPM, Very Soft)
# ---------------------------------------------------------------------------


def render_act4_glass_cathedral() -> dict[str, np.ndarray]:  # pylint: disable=too-many-locals
    """Act IV: solo nylon guitar, legato cello, choir 'ah' formant/reverb & ProbabilityFillGrid ramp."""
    act = ACTS[3]
    total_n = act.end_sample - act.start_sample
    const_n = act.ramp_start_sample - act.start_sample
    ramp_n = act.end_sample - act.ramp_start_sample
    spb = samples_per_bar_for_bpm(act.bpm)
    bar_s = spb / float(SAMPLE_RATE)
    stems = _empty_act_stems(total_n)

    # 1) Intimate solo synth_nylon_guitar fingerpicking across Dm9 -> Bbmaj7 -> Fmaj9 -> Csus4
    guitar_4b = make_stereo_buffer(4 * spb)
    arp_idx = (0, 2, 3, 4, 2, 3, 1, 2)
    for b_i in range(4):
        _, c_notes = CORE_CHORD_VOICINGS[b_i]
        for idx, t_i in enumerate(arp_idx):
            s0 = b_i * spb + (idx * spb) // 8
            g_sig = synth_nylon_guitar(
                freq_of(c_notes[t_i % len(c_notes)]),
                duration=1.15,
                velocity=0.78 if idx in (0, 4) else 0.64,
                warmth=0.76,
                body_resonance=0.52,
                seed=14100 + b_i * 19 + idx,
            )
            mix_into(guitar_4b, g_sig, s0, gain=0.76, pan=-0.18 + 0.05 * idx)
    guitar_const = _tile_to_length(guitar_4b, const_n)
    stems["keys_plucks"][:const_n] = guitar_const

    # 2) Expressive legato solo cello (entering at Bar 5 of Act IV)
    cello_4b = make_stereo_buffer(4 * spb)
    cello_phrase = (
        (0, "A3", None, 2.25),
        (1, "F3", "A3", 2.25),
        (2, "G3", "F3", 2.25),
        (3, "E3", "G3", 2.25),
    )
    for b_i, note_n, prev_n, dur_s in cello_phrase:
        c_sig = synth_cello_legato(
            freq_of(note_n),
            duration=dur_s,
            bow_pressure=0.54,
            slide_from_freq=freq_of(prev_n) if prev_n else None,
            glide_ms=90.0,
            attack_s=0.22,
            release_s=0.26,
            velocity=0.84,
            seed=14200 + b_i,
        )
        mix_into(cello_4b, c_sig, b_i * spb, gain=0.68, pan=0.14)
    if const_n > 4 * spb:
        stems["strings_cello"][4 * spb : const_n] = _tile_to_length(cello_4b, const_n - 4 * spb)

    # 3) Choir "ah" through formant_filter_morph into lush stereo_reverb_swell
    choir_4b = make_stereo_buffer(4 * spb)
    for b_i in range(4):
        pad = synth_vocal_pad_choir(
            _chord_freqs(CORE_CHORD_VOICINGS, b_i),
            duration=bar_s + 0.30,
            vowel="ah",
            end_vowel="oh",
            breathiness=0.26,
            attack_s=0.38,
            release_s=0.42,
            velocity=0.82,
            seed=14300 + b_i,
        )
        mix_into(choir_4b, pad, b_i * spb, gain=0.62)
    choir_const = _tile_to_length(choir_4b, const_n)
    choir_const = formant_filter_morph(
        choir_const, start_state="oo", end_state="ah", q_factor=4.2, mix=0.55, curve="arch"
    )
    wet_arch = (0.28 + 0.30 * np.sin(np.pi * np.linspace(0.0, 1.0, const_n, dtype=np.float32))).astype(
        np.float32
    )
    choir_const = stereo_reverb_swell(choir_const, wet_curve=wet_arch, feedback=0.84, damp=0.44)
    stems["choir_pads"][:const_n] = choir_const

    # 4) Final 8-bar Transition: ProbabilityFillGrid 1/16 -> 1/32 fill + TempoBridgeRamp 104 -> 140 BPM
    ramp = TempoBridgeRamp(act.ramp_start_bpm, act.ramp_end_bpm, act.ramp_bars, curve="cosine")
    pfg = ProbabilityFillGrid(spb, seed=14501)
    hat_voice = synth_trap_hihat(duration=0.055, seed=14510)
    snare_voice = synth_agro_snare(duration=0.18, tone_hz=230.0, drive=2.6)
    kick_voice = synth_agro_kick(duration=0.24, punch_hz=185.0, tail_hz=48.0, drive=2.8)

    # Combine conditional Euclidean groove + escalating 1/16 -> 1/32 pressure ramp on TempoBridgeRamp
    fill_events = pfg.build_bar_grid(
        hat_pulses=11,
        snare_pulses=5,
        hat_note="hat",
        snare_note="snare",
        ramp_beats=2.0,
        fill_condition="fill",
    )
    fill_events.extend(
        [
            StepEvent(0, "kick", velocity=0.88),
            StepEvent(8, "kick", velocity=0.82, condition="2:2"),
        ]
    )

    def _fill_dispatch(tag: Any, _dur: float, vel: float) -> np.ndarray:
        if tag == "kick":
            return (kick_voice * np.float32(vel)).astype(np.float32)
        if tag == "snare":
            return (snare_voice * np.float32(vel)).astype(np.float32)
        return (hat_voice * np.float32(vel)).astype(np.float32)

    ramp_drums = ramp.render_events(
        fill_events,
        steps_per_bar=16,
        voice_fn=_fill_dispatch,
        fill_bars=(4, 5, 6, 7),
        seed=14520,
    )
    # Rising velocity swell & subtle HPF build into Act V drop
    swell_env = np.linspace(0.32, 1.0, ramp_drums.shape[0], dtype=np.float32)
    ramp_drums *= swell_env[:, np.newaxis]

    # Swirling choir riser beneath the fill
    choir_ramp = _fit_buffer(_tile_to_length(choir_4b, ramp_n), ramp_n)
    choir_ramp = formant_filter_morph(choir_ramp, start_state="ah", end_state="ee", q_factor=4.4, mix=0.68)
    stems["drums_hybrid"][const_n:] = _fit_buffer(ramp_drums, ramp_n)
    stems["choir_pads"][const_n:] = choir_ramp * np.linspace(0.75, 0.25, ramp_n, dtype=np.float32)[:, np.newaxis]

    return stems


# ---------------------------------------------------------------------------
# Act V — Abyssal Bass & Phonk Surge (4:25–5:40, 140 BPM -> 172 BPM, Very Hard)
# ---------------------------------------------------------------------------


def render_act5_abyssal_phonk() -> dict[str, np.ndarray]:  # pylint: disable=too-many-locals
    """Act V: ChopBass, Reese w/ 180ms cutouts, CallResponse wobble vs vocal/cowbell & perc ramp."""
    act = ACTS[4]
    total_n = act.end_sample - act.start_sample
    const_n = act.ramp_start_sample - act.start_sample
    ramp_n = act.end_sample - act.ramp_start_sample
    spb = samples_per_bar_for_bpm(act.bpm)
    stems = _empty_act_stems(total_n)

    # 1) Aggressive 140 BPM Phonk drums
    k_agro = synth_agro_kick(duration=0.26, punch_hz=198.0, tail_hz=45.0, drive=3.6)
    sn_agro = synth_agro_snare(duration=0.20, tone_hz=225.0, drive=3.2)
    hat_rr = VelocityRoundRobinVoice(
        lambda vel: synth_trap_hihat(duration=0.052, open_hat=(vel > 0.92), seed=15101),
        layers=4,
        seed=15101,
    )
    phonk_drum_ev = [
        StepEvent(0, k_agro, velocity=1.0),
        StepEvent(3, k_agro, velocity=0.78, condition="2:2"),
        StepEvent(6, k_agro, velocity=0.86),
        StepEvent(10, k_agro, velocity=0.94),
        StepEvent(4, sn_agro, velocity=0.92),
        StepEvent(12, sn_agro, velocity=0.98),
        StepEvent(15, sn_agro, velocity=0.64, ratchet=2, condition="4:4"),
    ] + [
        StepEvent(st, hat_rr, velocity=0.95 if st in (2, 10) else 0.62, ratchet=(2 if st == 14 else 1), condition=("2:2" if st == 14 else None), pan=(-0.18 if st % 2 == 0 else 0.18))
        for st in range(16)
    ]
    drums_4b = render_step_sequence(phonk_drum_ev, spb, bars=4, swing=0.52, jitter_ms=1.2, seed=15110)
    drums_4b = transient_shaper(drums_4b, attack_boost=0.40, sustain_cut=0.26)
    drums_4b = parallel_drum_glue(drums_4b, threshold_db=-16.0, ratio=5.0, wet=0.38)
    drums_const = _tile_to_length(drums_4b, const_n)
    stems["drums_hybrid"][:const_n] = drums_const

    # 2) ChopBassSequencer (strict mono < 115 Hz sub + choppy mid stabs)
    chop_seq = ChopBassSequencer(spb, default_gate_gap_ms=26.0, sub_cutoff_hz=115.0, base_drive=3.0, seed=15201)
    chop_notes: list[ChopBassNote] = []
    for b_i in range(4):
        root_n = PHRYGIAN_BASS_ROOTS[b_i]
        chop_notes.extend(
            [
                ChopBassNote(b_i * 16 + 0, root_n, duration_steps=2.5, velocity=1.0),
                ChopBassNote(b_i * 16 + 6, root_n, duration_steps=2.0, velocity=0.90, drive_end=4.2),
                ChopBassNote(b_i * 16 + 10, root_n, duration_steps=2.5, velocity=0.95, pitch_snarl_st=-2.0),
                ChopBassNote(b_i * 16 + 14, root_n, duration_steps=1.5, velocity=0.84),
            ]
        )
    chop_sub_4b = chop_seq.render(chop_notes, bars=4, mode="sub")
    chop_mid_4b = chop_seq.render(chop_notes, bars=4, mode="mid")
    chop_sub_const = _tile_to_length(to_stereo(chop_sub_4b), const_n)

    # 3) Continuous synth_agro_reese_bass with razor-sharp 180 ms pre-impact cutouts
    cutout_len = int(round(0.180 * SAMPLE_RATE))  # Exact 180 ms = 7938 samples
    reese_events: list[tuple[int, int, float]] = []
    reese_cutouts: list[tuple[int, int]] = []
    for b_i in range(4):
        b0 = b_i * spb
        f_root = freq_of(PHRYGIAN_BASS_ROOTS[b_i])
        reese_events.append((b0, b0 + spb, f_root))
        # Pre-impact 180 ms cutout before bar 2 & bar 4 downbeats
        if b_i in (1, 3):
            c0 = max(0, b0 - cutout_len)
            reese_cutouts.append((c0, b0))
    reese_4b = synth_agro_reese_bass(
        reese_events, total_samples=4 * spb, cutouts_samples=reese_cutouts, drive=4.6, glide_ms=32.0
    )
    # Apply matching 180 ms cutouts to chop_sub and drums before impacts for massive impact feel
    reese_mid_4b = highpass_filter(reese_4b, cutoff_hz=118.0, order=3)

    # 4) CallResponseSequencer: sync_lfo wobble bass (Call) vs baile vocal chop + cowbell (Response)
    lfo_wobble = sync_lfo(
        4 * spb,
        spb,
        rate_schedule=((0.0, "1/8"), (1.0, "1/8T"), (2.0, "1/16"), (3.0, "1/8")),
        shape="sine",
        seed=15301,
    )
    wobble_4b = (
        reese_mid_4b * (0.28 + 0.72 * lfo_wobble)[:, np.newaxis]
        + chop_mid_4b * np.float32(0.55)
    ).astype(np.float32)

    response_4b = make_stereo_buffer(4 * spb)
    # D Phrygian cowbell + vocal chop answering hook
    cowbell_riff = (
        (0, 8, "D5", 0.94),
        (0, 10, "Eb5", 0.86),
        (0, 12, "F5", 0.92),
        (0, 14, "D5", 0.84),
        (1, 8, "Eb5", 0.92),
        (1, 11, "D5", 0.86),
        (1, 14, "A4", 0.88),
        (2, 8, "F5", 0.96),
        (2, 10, "Eb5", 0.88),
        (2, 12, "D5", 0.90),
        (3, 8, "A5", 0.96),
        (3, 11, "G5", 0.88),
        (3, 14, "F5", 0.86),
    )
    vowels = ("ah", "eh", "oh", "ee")
    for idx, (b_i, st, n_name, vel) in enumerate(cowbell_riff):
        s0 = b_i * spb + (st * spb) // 16
        cb = synth_grungy_cowbell_saw(freq_of(n_name), duration=0.22, drive=4.8)
        vc = synth_baile_vocal_chop(
            freq_of(n_name) * 0.5,
            duration=0.20,
            vowel=vowels[idx % len(vowels)],
            pitch_scoop_st=-3.0,
            drive=1.8,
            seed=15400 + idx,
        )
        mix_into(response_4b, cb, s0, gain=0.66 * vel, pan=-0.16 if idx % 2 == 0 else 0.16)
        mix_into(response_4b, vc, s0, gain=0.58 * vel, pan=0.22 if idx % 2 == 0 else -0.22)

    call_resp = CallResponseSequencer(
        spb, call_beats=2.0, rest_after_call_beats=0.0, response_beats=2.0, rest_after_response_beats=0.0
    )
    _, wobble_alt_4b, resp_alt_4b = call_resp.render_alternation(wobble_4b, response_4b, bars=4)

    mid_const = _tile_to_length(wobble_alt_4b, const_n)
    lead_const = _tile_to_length(resp_alt_4b, const_n)

    # Apply AccentFlangerDriveMacro across the climactic second half (Bars 17..32 of Act V)
    macro_s0 = min(const_n, 16 * spb)
    macro_s1 = min(const_n, 32 * spb)
    if macro_s1 > macro_s0:
        flanger_macro = AccentFlangerDriveMacro(
            spb,
            rate_schedule=((0.0, "1/8"), (8.0, "1/16")),
            flanger_depth_ms=4.2,
            flanger_mix=0.46,
            drive_start=1.5,
            drive_end=3.4,
            stutter_division="1/16",
            stutter_bars=(7, 15),
            seed=15501,
        )
        lead_const[macro_s0:macro_s1] = flanger_macro.apply(lead_const[macro_s0:macro_s1], wet=0.68)

    # Enforce strict 180 ms pre-impact cutouts on sub_bass as well
    for b_i in range(4, act.const_bars, 8):
        c1 = b_i * spb
        c0 = max(0, c1 - cutout_len)
        chop_sub_const[c0:c1] = 0.0
        mid_const[c0:c1] = 0.0

    stems["sub_bass"][:const_n] = chop_sub_const
    stems["mid_bass"][:const_n] = mid_const
    stems["lead_hooks"][:const_n] = lead_const

    # Subtle dark Phrygian choir drone underneath Act V
    dark_pad = make_stereo_buffer(4 * spb)
    for b_i in range(4):
        p = synth_vocal_pad_choir(
            _chord_freqs(PHRYGIAN_CHORD_VOICINGS, b_i),
            duration=spb / float(SAMPLE_RATE) + 0.16,
            vowel="oo",
            end_vowel="uh",
            velocity=0.60,
            seed=15600 + b_i,
        )
        mix_into(dark_pad, p, b_i * spb, gain=0.34)
    stems["choir_pads"][:const_n] = _tile_to_length(dark_pad, const_n)

    # 5) Final 8-bar Transition (140 -> 172 BPM): layered continuous bridge into Act VI Liquid Sky DnB
    #    Filtered Reese bass drone + atmospheric choir "oo" + CrossfadeStemBus drum morph
    #    (LP-swept Act V heavy beat -> rising DnB snare/hat roll w/ subtle tucked atabaque fills)
    #    + filtered upright piano previewing Act VI's motif + effect_reverse_swell suction.
    ramp = TempoBridgeRamp(act.ramp_start_bpm, act.ramp_end_bpm, act.ramp_bars, curve="cosine")
    bar_bounds = ramp.bar_sample_boundaries()

    # Palette A: Act V heavy phonk groove rendered on the ramp, smoothly LP-swept down
    phonk_ramp = ramp.render_events(phonk_drum_ev, steps_per_bar=16, swing=0.52, jitter_ms=1.0, seed=15705)
    phonk_ramp_lp = lowpass_sweep(phonk_ramp, start_hz=9200.0, end_hz=320.0, order=3)

    # Palette B: Tight rising DnB snare/hat roll + subtle secondary atabaque/cuica fills
    sn_dnb_rise = synth_snare_rim(duration=0.15, tone_freq=215.0, rim_freq=950.0, seed=15710)
    hat_dnb_rise = synth_phonk_hat(duration=0.045, open_hat=False, seed=15711)
    k_dnb_rise = synth_baile_kick(duration=0.20, drive=1.9, seed=15712)
    atab_lo = synth_atabaque_tom(pitch_hz=104.0, duration=0.20, drive=1.45, seed=15713)
    cuica_sub = synth_cuica_perc(pitch_hz=freq_of("D4"), duration=0.14, style="cuica_whoop", seed=15714)

    dnb_riser_events = [
        StepEvent(0, k_dnb_rise, velocity=0.92),
        StepEvent(10, k_dnb_rise, velocity=0.80),
        StepEvent(4, sn_dnb_rise, velocity=0.86),
        StepEvent(12, sn_dnb_rise, velocity=0.94),
        # Subtle secondary percussion color tucked in bars 2..5 (never bare/dry)
        StepEvent(6, atab_lo, velocity=0.42, condition="2:2", pan=-0.16),
        StepEvent(14, cuica_sub, velocity=0.30, condition="4:4", pan=0.22),
    ] + [
        StepEvent(st, hat_dnb_rise, velocity=0.66 if st % 2 == 0 else 0.46, pan=(-0.18 if st % 2 == 0 else 0.18))
        for st in range(16)
    ] + [
        # Accelerating snare tension build on final 2 fill bars (bars 6 & 7 of ramp)
        StepEvent(st, sn_dnb_rise, velocity=0.52 + 0.04 * (st - 8), ratchet=(2 if st >= 12 else 1), condition="fill")
        for st in range(8, 16)
    ]
    dnb_riser_ramp = ramp.render_events(
        dnb_riser_events, steps_per_bar=16, fill_bars=(6, 7), seed=15720
    )

    # Gradual equal-power CrossfadeStemBus (phonk_heavy -> dnb_riser) with LockState morph
    xf_bridge = CrossfadeStemBus(["phonk_heavy"], ["dnb_riser"], curve="cosine", sub_mono_hz=120.0)
    st_a5, st_b6 = xf_bridge.build_lock_states(
        "act5_phonk_out",
        "act6_dnb_in",
        state_a_kwargs={"lpf_hz": 16000.0, "reverb_wet": 0.04},
        state_b_kwargs={"lpf_hz": 17500.0, "reverb_wet": 0.14},
    )
    bridged_drums = xf_bridge.crossfade_stems(
        {"phonk_heavy": phonk_ramp_lp, "dnb_riser": dnb_riser_ramp},
        0,
        ramp.total_samples,
        state_a=st_a5,
        state_b=st_b6,
    )

    # Continuous filtered synth_agro_reese_bass drone carrying low-mid energy cleanly out of Act V
    drone_events: list[tuple[int, int, float]] = []
    for b_i in range(act.ramp_bars):
        b0 = bar_bounds[b_i]
        b1 = bar_bounds[b_i + 1]
        drone_events.append((b0, b1, freq_of(CORE_BASS_ROOTS[b_i % 4])))
    reese_bridge = synth_agro_reese_bass(
        drone_events, total_samples=ramp.total_samples, cutouts_samples=None, drive=3.2, glide_ms=55.0
    )
    reese_sub_bridge = lowpass_filter(reese_bridge, cutoff_hz=112.0, order=4)
    reese_sub_bridge = stereo_width_sculpt(reese_sub_bridge, sub_mono_hz=120.0, mid_width=0.0, high_width=0.0)
    reese_mid_bridge = highpass_filter(reese_bridge, cutoff_hz=118.0, order=3)
    reese_mid_bridge = lowpass_sweep(reese_mid_bridge, start_hz=1550.0, end_hz=280.0, order=3)
    reese_mid_bridge *= np.linspace(0.85, 0.24, ramp.total_samples, dtype=np.float32)[:, np.newaxis]

    # Atmospheric choir "oo" pad + filtered upright piano chords previewing Act VI's motif
    bridge_choir = make_stereo_buffer(ramp.total_samples)
    bridge_piano = make_stereo_buffer(ramp.total_samples)
    for b_i in range(act.ramp_bars):
        b0 = bar_bounds[b_i]
        b1 = bar_bounds[b_i + 1]
        b_dur = max(0.3, (b1 - b0) / float(SAMPLE_RATE))
        pad_b = synth_vocal_pad_choir(
            _chord_freqs(CORE_CHORD_VOICINGS, b_i),
            duration=b_dur + 0.30,
            vowel="oo",
            end_vowel="ah",
            breathiness=0.04,
            attack_s=0.22,
            release_s=0.30,
            velocity=0.78,
            seed=15740 + b_i,
        )
        mix_into(bridge_choir, pad_b, b0, gain=0.62)

        # Filtered upright piano chord hits previewing Act VI Liquid Sky motif
        _, c_notes = CORE_CHORD_VOICINGS[b_i % 4]
        for sub_beat in (0.0, 1.5):
            s_hit = ramp.sample_for_beat(float(b_i * 4) + sub_beat)
            for n_idx, n_name in enumerate(c_notes[:4]):
                p_sig = synth_upright_piano(
                    freq_of(n_name) * 2.0 if n_idx == 3 else freq_of(n_name),
                    duration=min(0.85, b_dur * 0.65),
                    velocity=0.72,
                    felt_softness=0.48,
                    seed=15760 + b_i * 19 + n_idx,
                )
                mix_into(bridge_piano, p_sig, s_hit, gain=0.36, pan=-0.22 + 0.14 * n_idx)

    bridge_piano = effect_dotted_delay(bridge_piano, bpm=156.0, mix=0.30, feedback=0.40, cutoff_hz=2800.0)
    bridge_piano = lowpass_sweep(bridge_piano, start_hz=480.0, end_hz=5400.0, order=3)
    bridge_piano *= np.linspace(0.28, 0.96, ramp.total_samples, dtype=np.float32)[:, np.newaxis]

    # Final 4-bar effect_reverse_swell pulling seamlessly into Act VI's 172 BPM DnB drop
    swell_start = bar_bounds[max(0, act.ramp_bars - 4)]
    swell_len = ramp.total_samples - swell_start
    if swell_len > 64:
        swell_src = synth_vocal_pad_choir(
            _chord_freqs(CORE_CHORD_VOICINGS, 0), duration=0.85, vowel="ah", breathiness=0.05, seed=15790
        )
        rev_sw = effect_reverse_swell(swell_src, duration_samples=swell_len, curve=2.2, reverb_tail=True)
        bridge_choir[swell_start:] += rev_sw * np.float32(0.54)

    stems["drums_hybrid"][const_n:] = _fit_buffer(bridged_drums, ramp_n)
    stems["sub_bass"][const_n:] = _fit_buffer(reese_sub_bridge * np.float32(0.86), ramp_n)
    stems["mid_bass"][const_n:] = _fit_buffer(reese_mid_bridge * np.float32(0.76), ramp_n)
    stems["keys_plucks"][const_n:] = _fit_buffer(bridge_piano, ramp_n)
    stems["choir_pads"][const_n:] = _fit_buffer(bridge_choir, ramp_n)

    return stems


# ---------------------------------------------------------------------------
# Act VI — Liquid Sky DnB (5:40–6:50, 172 BPM -> 86->112 Bridge, Fast & Smooth)
# ---------------------------------------------------------------------------


def render_act6_liquid_dnb() -> dict[str, np.ndarray]:  # pylint: disable=too-many-locals
    """Act VI: two-step DnB break, mono <110Hz sub, OPL FM bell arps, dotted upright piano & LP drop."""
    act = ACTS[5]
    total_n = act.end_sample - act.start_sample
    const_n = act.ramp_start_sample - act.start_sample
    ramp_n = act.end_sample - act.ramp_start_sample
    spb = samples_per_bar_for_bpm(act.bpm)
    bar_s = spb / float(SAMPLE_RATE)
    stems = _empty_act_stems(total_n)

    # 1) Rolling 172 BPM Two-Step DnB break (render_choke_group hats + VelocityRoundRobinVoice)
    k_dnb = synth_baile_kick(duration=0.20, drive=1.9, seed=16101)
    sn_rr = VelocityRoundRobinVoice(
        synth_snare_rim(duration=0.16, tone_freq=210.0, rim_freq=940.0, seed=16105),
        layers=4,
        pitch_cents=8.0,
        seed=16105,
    )
    hat_c_rr = VelocityRoundRobinVoice(
        synth_phonk_hat(duration=0.045, open_hat=False, seed=16110),
        layers=4,
        pitch_cents=10.0,
        seed=16110,
    )
    hat_o = synth_phonk_hat(duration=0.16, open_hat=True, seed=16115)

    dnb_4b = make_stereo_buffer(4 * spb)
    hat_choke_ev: list[tuple[int, np.ndarray, float, float]] = []
    for b_i in range(4):
        b0 = b_i * spb
        # Classic two-step: Kick on 1 (0) and 3-and (10); crisp snare on 2 (4) and 4 (12)
        mix_into(dnb_4b, k_dnb, b0, gain=0.98)
        mix_into(dnb_4b, k_dnb, b0 + (10 * spb) // 16, gain=0.90)
        if b_i == 3:
            mix_into(dnb_4b, k_dnb, b0 + (14 * spb) // 16, gain=0.72)
        mix_into(dnb_4b, sn_rr.hit(0.95), b0 + (4 * spb) // 16, gain=0.94)
        mix_into(dnb_4b, sn_rr.hit(0.98), b0 + (12 * spb) // 16, gain=0.96)
        # Liquid ghost snares on 7, 9, 15
        for g_st, g_vel in ((7, 0.42), (9, 0.36), (15, 0.46)):
            mix_into(dnb_4b, sn_rr.hit(g_vel), b0 + (g_st * spb) // 16, gain=0.45, pan=-0.10 if g_st == 7 else 0.10)
        # Shimmering 16th hats through render_choke_group
        for st in range(16):
            s0 = b0 + (st * spb) // 16
            if st in (6, 14):
                hat_choke_ev.append((s0, hat_o, 0.46, 0.20))
            else:
                hat_choke_ev.append((s0, hat_c_rr.hit(0.68 if st % 2 == 0 else 0.48), 0.42, -0.18 if st % 2 == 0 else 0.18))

    dnb_4b += render_choke_group(hat_choke_ev, 4 * spb, choke_fade_ms=3.5)
    dnb_4b = transient_shaper(dnb_4b, attack_boost=0.34, sustain_cut=0.22)
    dnb_4b = parallel_drum_glue(dnb_4b, threshold_db=-17.0, ratio=4.2, wet=0.32)

    # Half-time 86 BPM feel drum loop for final 8 constant bars (Bars 37..44 of Act VI)
    half_4b = make_stereo_buffer(4 * spb)
    for b_i in range(4):
        b0 = b_i * spb
        if b_i % 2 == 0:
            mix_into(half_4b, k_dnb, b0, gain=0.94)
        else:
            mix_into(half_4b, sn_rr.hit(0.92), b0, gain=0.86)
        for st in range(0, 16, 4):
            mix_into(half_4b, hat_c_rr.hit(0.54), b0 + (st * spb) // 16, gain=0.34, pan=0.14)

    split_s = 36 * spb
    drums_const = make_stereo_buffer(const_n)
    drums_const[:split_s] = _tile_to_length(dnb_4b, split_s)
    drums_const[split_s:] = lowpass_sweep(
        _tile_to_length(half_4b, const_n - split_s), start_hz=12500.0, end_hz=1100.0, order=3
    )
    stems["drums_hybrid"][:const_n] = drums_const

    # 2) Pure mono < 110 Hz synth_sub_bass rolling under DnB
    sub_4b = make_stereo_buffer(4 * spb)
    for b_i in range(4):
        f_cur = freq_of(CORE_BASS_ROOTS[b_i])
        f_nxt = freq_of(CORE_BASS_ROOTS[(b_i + 1) % 4])
        s_sig = synth_sub_bass(f_cur, duration=bar_s, slide_to_freq=f_nxt, attack_s=0.012)
        s_sig = lowpass_filter(s_sig, cutoff_hz=106.0, order=4)
        mix_into(sub_4b, s_sig, b_i * spb, gain=0.94, pan=0.0)
    stems["sub_bass"][:const_n] = _tile_to_length(sub_4b, const_n)

    # 3) Sparkling synth_opl_fm_bell arps + warm synth_upright_piano chords w/ effect_dotted_delay
    keys_4b = make_stereo_buffer(4 * spb)
    arp_4b = make_stereo_buffer(4 * spb)
    for b_i in range(4):
        _, c_notes = CORE_CHORD_VOICINGS[b_i]
        # Upright piano liquid chord hits on beats 1 and 2-and
        for st in (0, 6):
            s0 = b_i * spb + (st * spb) // 16
            for n_idx, n_name in enumerate(c_notes[:4]):
                p_sig = synth_upright_piano(
                    freq_of(n_name) * 2.0 if n_idx == 3 else freq_of(n_name),
                    duration=0.72,
                    velocity=0.74,
                    felt_softness=0.45,
                    seed=16300 + b_i * 23 + st + n_idx,
                )
                mix_into(keys_4b, p_sig, s0, gain=0.34, pan=-0.22 + 0.15 * n_idx)
        # OPL FM bell 8th-note liquid sky arpeggios
        for st_i in range(8):
            s0 = b_i * spb + (st_i * spb) // 8
            n_name = c_notes[(st_i + b_i) % len(c_notes)]
            b_sig = synth_opl_fm_bell(
                freq_of(n_name) * 2.0,
                duration=0.28,
                mod_index=3.4,
                velocity=0.74 if st_i % 2 == 0 else 0.56,
                seed=16400 + b_i * 19 + st_i,
            )
            mix_into(arp_4b, b_sig, s0, gain=0.42, pan=-0.34 + 0.09 * st_i)

    keys_4b = effect_dotted_delay(keys_4b, bpm=float(act.bpm), mix=0.34, feedback=0.44, cutoff_hz=2800.0)
    arp_4b = effect_stereo_chorus(arp_4b, rate=0.55, depth_ms=3.2, mix=0.38)
    keys_const = _tile_to_length(keys_4b, const_n)
    arp_const = _tile_to_length(arp_4b, const_n)
    # Apply lowpass_sweep over final 8 constant bars (half-time transition)
    keys_const[split_s:] = lowpass_sweep(keys_const[split_s:], start_hz=11500.0, end_hz=920.0, order=3)
    arp_const[split_s:] = lowpass_sweep(arp_const[split_s:], start_hz=13000.0, end_hz=1200.0, order=3)
    stems["keys_plucks"][:const_n] = keys_const
    stems["lead_hooks"][:const_n] = arp_const

    # Airy choir pad floating over Liquid Sky DnB
    pad_4b = make_stereo_buffer(4 * spb)
    for b_i in range(4):
        p = synth_vocal_pad_choir(
            _chord_freqs(CORE_CHORD_VOICINGS, b_i),
            duration=bar_s + 0.16,
            vowel="ah",
            end_vowel="oo",
            velocity=0.70,
            seed=16500 + b_i,
        )
        mix_into(pad_4b, p, b_i * spb, gain=0.46)
    stems["choir_pads"][:const_n] = _tile_to_length(pad_4b, const_n)

    # 4) 4-Bar Bridge: TempoBridgeRamp(86 -> 112 BPM) lifting out of half-time into Act VII climax
    ramp = TempoBridgeRamp(act.ramp_start_bpm, act.ramp_end_bpm, act.ramp_bars, curve="cosine")
    sn_gated = synth_gated_snare(duration=0.28, body_hz=195.0, gate_ms=175.0, seed=16601)
    bridge_ev = [
        StepEvent(0, k_dnb, velocity=0.92),
        StepEvent(8, sn_gated, velocity=0.88),
        StepEvent(12, sn_gated, velocity=0.74, condition="4:4"),
        StepEvent(14, sn_gated, velocity=0.84, ratchet=2, condition="4:4"),
    ]
    ramp_d = ramp.render_events(bridge_ev, steps_per_bar=16, seed=16610)
    ramp_pad = _fit_buffer(_tile_to_length(pad_4b, ramp_n), ramp_n)
    ramp_pad = lowpass_sweep(ramp_pad, start_hz=900.0, end_hz=8500.0, order=3)
    stems["drums_hybrid"][const_n:] = _fit_buffer(ramp_d, ramp_n)
    stems["choir_pads"][const_n:] = ramp_pad
    stems["sub_bass"][const_n:] = _fit_buffer(_tile_to_length(sub_4b, ramp_n), ramp_n)

    return stems


# ---------------------------------------------------------------------------
# Act VII — Golden-Hour Synthwave / Future Bass Climax (6:50–8:00, 112->96 BPM)
# ---------------------------------------------------------------------------


def render_act7_golden_climax() -> dict[str, np.ndarray]:  # pylint: disable=too-many-locals
    """Act VII: supersaw + trance gate, cello, octave pulse lead, gated snare & LockState mute-out."""
    act = ACTS[6]
    total_n = act.end_sample - act.start_sample
    const_n = act.ramp_start_sample - act.start_sample
    ramp_n = act.end_sample - act.ramp_start_sample
    spb = samples_per_bar_for_bpm(act.bpm)
    bar_s = spb / float(SAMPLE_RATE)
    stems = _empty_act_stems(total_n)

    # 1) Triumphant 112 BPM Synthwave drums w/ synth_gated_snare
    k_sw = synth_kick(duration=0.30, start_freq=152.0, end_freq=45.0, drive=2.4)
    sn_gated = synth_gated_snare(duration=0.30, body_hz=195.0, gate_ms=190.0, seed=17101)
    hat_c = synth_hihat(duration=0.055, is_open=False, velocity=0.78, seed=17102)
    shk = synth_shaker(duration=0.065, velocity=0.75, seed=17103)

    sw_drum_ev = [
        StepEvent(0, k_sw, velocity=1.0),
        StepEvent(4, sn_gated, velocity=0.96),
        StepEvent(7, k_sw, velocity=0.74, condition="2:2"),
        StepEvent(8, k_sw, velocity=0.96),
        StepEvent(10, k_sw, velocity=0.80),
        StepEvent(12, sn_gated, velocity=0.98),
    ] + [
        StepEvent(st, hat_c if st % 2 == 0 else shk, velocity=0.58 if st % 2 == 0 else 0.44, pan=(-0.20 if st % 2 == 0 else 0.20))
        for st in range(16)
    ]
    drums_4b = render_step_sequence(sw_drum_ev, spb, bars=4, swing=0.52, jitter_ms=1.5, seed=17110)
    drums_4b = parallel_drum_glue(drums_4b, threshold_db=-16.0, ratio=4.2, wet=0.34)
    drums_const = _tile_to_length(drums_4b, const_n)

    # 2) Pure mono sub_bass + driving PWM synthwave octave mid_bass
    sub_4b = make_stereo_buffer(4 * spb)
    mid_4b = make_stereo_buffer(4 * spb)
    for b_i in range(4):
        f_sub = freq_of(CORE_BASS_ROOTS[b_i])
        s_sig = synth_sub_bass(f_sub, duration=bar_s, attack_s=0.008, punch_start_hz=f_sub * 1.8, punch_ms=20.0)
        s_sig = lowpass_filter(s_sig, cutoff_hz=112.0, order=4)
        mix_into(sub_4b, s_sig, b_i * spb, gain=0.94, pan=0.0)
        for st in range(0, 16, 2):
            s0 = b_i * spb + (st * spb) // 16
            f_m = f_sub * (4.0 if st % 4 == 2 else 2.0)
            m_sig = synth_pwm_bass(f_m, duration=0.22, cutoff_hz=1150.0, resonance=0.35)
            m_sig = highpass_filter(m_sig, cutoff_hz=120.0, order=2)
            mix_into(mid_4b, m_sig, s0, gain=0.64, pan=0.0)
    sub_const = _tile_to_length(sub_4b, const_n)
    mid_const = _tile_to_length(mid_4b, const_n)

    # 3) Huge synth_supersaw_pad + trance_gate_chopper future-bass rhythmic chop
    pad_8b = make_stereo_buffer(8 * spb)
    for b_i in range(8):
        voicings = CORE_CHORD_VOICINGS if b_i < 4 else LYDIAN_CHORD_VOICINGS
        pad = synth_supersaw_pad(
            _chord_freqs(voicings, b_i),
            duration=bar_s + 0.18,
            detune_cents=22.0,
            start_cutoff_hz=850.0,
            peak_cutoff_hz=6400.0,
            end_cutoff_hz=3200.0,
            filter_attack_s=0.36,
            attack_s=0.14,
            release_s=0.26,
            sub_mix=0.0,
            velocity=0.94,
            seed=17200 + b_i,
        )
        # Apply trance_gate_chopper on bars 4..7 for dramatic future-bass golden shimmer
        if b_i >= 4:
            gated = trance_gate_chopper(
                pad,
                spb,
                division="1/16",
                step_mask="1011011010110101",
                duty_cycle=0.62,
                pan_spread=0.36,
                depth=0.72,
            )
            pad = (pad * np.float32(0.42) + gated * np.float32(0.68)).astype(np.float32)
        mix_into(pad_8b, pad, b_i * spb, gain=0.72)
    pad_const = _tile_to_length(pad_8b, const_n)

    # 4) Soaring synth_cello_legato + octave-doubled synth_pulse_duty_lead Meridian Anthem
    cello_4b = make_stereo_buffer(4 * spb)
    cello_hi = ((0, "D4", None), (1, "F4", "D4"), (2, "A4", "F4"), (3, "G4", "A4"))
    for b_i, n_name, prev_n in cello_hi:
        c_sig = synth_cello_legato(
            freq_of(n_name),
            duration=bar_s + 0.14,
            bow_pressure=0.68,
            slide_from_freq=freq_of(prev_n) if prev_n else None,
            glide_ms=80.0,
            attack_s=0.16,
            release_s=0.22,
            velocity=0.90,
            seed=17300 + b_i,
        )
        mix_into(cello_4b, c_sig, b_i * spb, gain=0.64, pan=-0.18)
    cello_const = _tile_to_length(cello_4b, const_n)

    lead_4b = make_stereo_buffer(4 * spb)
    for b_off, st, n_name, d_st, vel in MERIDIAN_MOTIF_EVENTS:
        s0 = b_off * spb + (st * spb) // 16
        dur_s = max(0.22, (d_st * spb) / (16.0 * SAMPLE_RATE))
        f_hi = freq_of(n_name)
        l_lo = synth_pulse_duty_lead(
            f_hi * 0.5,
            duration=dur_s,
            duty=0.25,
            duty_end=0.50,
            vibrato_depth=0.0055,
            brightness_hz=7200.0,
            velocity=vel * 0.88,
            seed=17400 + b_off * 17 + st,
        )
        l_hi = synth_pulse_duty_lead(
            f_hi,
            duration=dur_s,
            duty=0.125,
            duty_end=0.25,
            vibrato_depth=0.0065,
            brightness_hz=8400.0,
            velocity=vel * 0.78,
            seed=17460 + b_off * 17 + st,
        )
        mix_into(lead_4b, l_lo, s0, gain=0.52, pan=-0.14)
        mix_into(lead_4b, l_hi, s0, gain=0.44, pan=0.16)
    lead_4b = effect_dotted_delay(lead_4b, bpm=float(act.bpm), mix=0.28, feedback=0.40, cutoff_hz=3200.0)
    lead_const = _tile_to_length(lead_4b, const_n)

    # 5) Progressive LockState mute-out over final 8 bars (Bars 25..28 const + Bars 29..32 ramp 112->96)
    stems["drums_hybrid"][:const_n] = drums_const
    stems["sub_bass"][:const_n] = sub_const
    stems["mid_bass"][:const_n] = mid_const
    stems["strings_cello"][:const_n] = cello_const
    stems["lead_hooks"][:const_n] = lead_const
    stems["choir_pads"][:const_n] = pad_const

    # Bars 25..28 (last 4 constant bars): LockState morphs full climax -> warm twilight pads/cello
    mute_s0 = 24 * spb
    ls_climax = LockState(
        name="golden_climax",
        track_gains={
            "drums_hybrid": 1.0,
            "sub_bass": 1.0,
            "mid_bass": 1.0,
            "strings_cello": 1.0,
            "lead_hooks": 1.0,
            "choir_pads": 1.0,
        },
        lpf_hz=17500.0,
        reverb_wet=0.08,
    )
    ls_twilight = LockState(
        name="twilight_muteout",
        track_gains={
            "drums_hybrid": 0.15,
            "sub_bass": 0.35,
            "mid_bass": 0.10,
            "strings_cello": 0.82,
            "lead_hooks": 0.25,
            "choir_pads": 0.78,
        },
        lpf_hz=2600.0,
        reverb_wet=0.38,
    )
    # Apply per-stem progressive mute-out + reverb morph on the pad bus
    mute_len = const_n - mute_s0
    if mute_len > 0:
        w = 0.5 * (1.0 - np.cos(np.pi * np.linspace(0.0, 1.0, mute_len, dtype=np.float32)))
        for t_name in ("drums_hybrid", "sub_bass", "mid_bass", "strings_cello", "lead_hooks", "choir_pads"):
            g0 = ls_climax.track_gains[t_name]
            g1 = ls_twilight.track_gains[t_name]
            stems[t_name][mute_s0:const_n] *= (g0 + (g1 - g0) * w)[:, np.newaxis]
        # Blend LockState morph bus gently into choir_pads for lush LPF+reverb sunset dissolve
        morph_bus = apply_state_morph(
            stems, ls_climax, ls_twilight, mute_s0, const_n, bus_tracks=("choir_pads", "strings_cello")
        )
        stems["choir_pads"][mute_s0:const_n] = (
            stems["choir_pads"][mute_s0:const_n] * np.float32(0.45) + morph_bus * np.float32(0.55)
        ).astype(np.float32)

    # Final 4 bars: TempoBridgeRamp(112 -> 96 BPM) settling gently into Earth Return Outro
    ramp = TempoBridgeRamp(act.ramp_start_bpm, act.ramp_end_bpm, act.ramp_bars, curve="cosine")
    bar_bounds = ramp.bar_sample_boundaries()
    ramp_pad = make_stereo_buffer(ramp.total_samples)
    ramp_cello = make_stereo_buffer(ramp.total_samples)
    for b_i in range(act.ramp_bars):
        b0 = bar_bounds[b_i]
        b1 = bar_bounds[b_i + 1]
        b_dur = max(0.3, (b1 - b0) / float(SAMPLE_RATE))
        p_sig = synth_supersaw_pad(
            _chord_freqs(CORE_CHORD_VOICINGS, b_i),
            duration=b_dur + 0.20,
            detune_cents=14.0,
            start_cutoff_hz=1800.0,
            peak_cutoff_hz=2200.0,
            end_cutoff_hz=720.0,
            sub_mix=0.0,
            velocity=0.68,
            seed=17600 + b_i,
        )
        mix_into(ramp_pad, p_sig, b0, gain=0.56)
        c_sig = synth_cello_legato(
            freq_of(("D3", "F3", "A3", "G3")[b_i % 4]),
            duration=b_dur + 0.16,
            bow_pressure=0.42,
            velocity=0.72,
            seed=17650 + b_i,
        )
        mix_into(ramp_cello, c_sig, b0, gain=0.52, pan=-0.12)

    fade_ramp = np.linspace(0.82, 0.26, ramp_n, dtype=np.float32)[:, np.newaxis]
    stems["choir_pads"][const_n:] = lowpass_sweep(_fit_buffer(ramp_pad, ramp_n), 2800.0, 900.0, order=3) * fade_ramp
    stems["strings_cello"][const_n:] = _fit_buffer(ramp_cello, ramp_n) * fade_ramp

    return stems


# ---------------------------------------------------------------------------
# Act VIII — Earth Return Finale (8:00–9:00, 116 BPM, Medium-Energy Groove -> Clean Hit)
# ---------------------------------------------------------------------------


def render_act8_earth_return() -> dict[str, np.ndarray]:  # pylint: disable=too-many-locals
    """Act VIII: medium-energy 116 BPM groove finale reprising Act I/VII -> decisive Bar 28 hit."""
    act = ACTS[7]
    total_n = act.end_sample - act.start_sample
    spb = samples_per_bar_for_bpm(act.bpm)
    bar_s = spb / float(SAMPLE_RATE)
    stems = _empty_act_stems(total_n)

    # Active groove spans Bars 1..27; Bar 28 Beat 1 lands the decisive final tonic chord + ~1.8s tail
    groove_bars = min(27, act.const_bars - 1)
    groove_n = min(total_n, groove_bars * spb)

    # 1) Active medium-energy electronic beat (tight kick + crisp snare + VelocityRoundRobinVoice hats)
    k_fin = synth_kick(duration=0.26, start_freq=154.0, end_freq=45.0, drive=2.2)
    sn_fin = synth_snare_rim(duration=0.20, tone_freq=212.0, rim_freq=900.0, seed=18101)
    hat_c_rr = VelocityRoundRobinVoice(
        synth_hihat(duration=0.052, is_open=False, velocity=0.90, seed=18102),
        layers=4,
        pitch_cents=9.0,
        seed=18102,
    )
    hat_o = synth_hihat(duration=0.18, is_open=True, velocity=0.86, seed=18103)

    drums_4b = make_stereo_buffer(4 * spb)
    hat_ev: list[tuple[int, np.ndarray, float, float]] = []
    for b_i in range(4):
        b0 = b_i * spb
        mix_into(drums_4b, k_fin, b0, gain=1.00)
        mix_into(drums_4b, k_fin, b0 + (6 * spb) // 16, gain=0.78)
        mix_into(drums_4b, k_fin, b0 + (10 * spb) // 16, gain=0.94)
        if b_i % 2 == 1:
            mix_into(drums_4b, k_fin, b0 + (14 * spb) // 16, gain=0.68)
        mix_into(drums_4b, sn_fin, b0 + (4 * spb) // 16, gain=0.88)
        mix_into(drums_4b, sn_fin, b0 + (12 * spb) // 16, gain=0.94)

        grid = humanize_grid(list(range(16)), spb, swing=0.54, jitter_ms=1.5, seed=18110 + b_i)
        for st_idx, (off_s, vel) in enumerate(grid):
            if st_idx in (6, 14):
                hat_ev.append((b0 + off_s, hat_o, vel * 0.54, 0.20))
            else:
                hat_ev.append(
                    (b0 + off_s, hat_c_rr.hit(vel), vel * (0.50 if st_idx % 2 == 0 else 0.34), -0.18 if st_idx % 2 == 0 else 0.18)
                )

    drums_4b += render_choke_group(hat_ev, 4 * spb, choke_fade_ms=4.0)
    drums_4b = transient_shaper(drums_4b, attack_boost=0.30, sustain_cut=0.18)
    drums_4b = parallel_drum_glue(drums_4b, threshold_db=-17.0, ratio=4.0, wet=0.32)
    drums_full = make_stereo_buffer(total_n)
    drums_full[:groove_n] = _tile_to_length(drums_4b, groove_n)

    # Tight 2-beat snare turnaround fill at the end of Bar 27 leading straight into Bar 28 resolution hit
    b27_fill0 = max(0, groove_n - spb // 2)
    for f_i, vel_f in enumerate((0.68, 0.78, 0.86, 0.96)):
        mix_into(drums_full, sn_fin, b27_fill0 + (f_i * spb) // 8, gain=vel_f, pan=-0.12 + 0.08 * f_i)

    # 2) Driving bassline (strict mono <115 Hz sub + melodic D-minor synth_fm_bass) through Bar 27
    sub_4b = make_stereo_buffer(4 * spb)
    fm_4b = make_stereo_buffer(4 * spb)
    fm_riff = ((0, 0, 2.0, 1.0), (3, 7, 1.5, 0.84), (6, 12, 2.0, 0.90), (10, 0, 2.0, 0.94), (13, 7, 1.5, 0.84))
    sub_steps = ((0, 3.0, 1.0), (6, 2.5, 0.84), (10, 3.0, 0.94), (14, 1.5, 0.78))
    for b_i in range(4):
        f_sub = freq_of(CORE_BASS_ROOTS[b_i])
        root_m = note_to_midi(CORE_BASS_ROOTS[b_i]) + 12
        for st, d_st, vel in sub_steps:
            s0 = b_i * spb + (st * spb) // 16
            dur_s = (d_st * spb) / (16.0 * SAMPLE_RATE)
            s_sig = synth_sub_bass(f_sub, duration=dur_s, attack_s=0.006, punch_start_hz=f_sub * 1.8, punch_ms=16.0)
            s_sig = lowpass_filter(s_sig, cutoff_hz=112.0, order=4)
            mix_into(sub_4b, s_sig, s0, gain=0.92 * vel, pan=0.0)
        for idx_f, (st, semi_off, d_st, vel) in enumerate(fm_riff):
            s0 = b_i * spb + (st * spb) // 16
            dur_s = max(0.14, (d_st * spb) / (16.0 * SAMPLE_RATE))
            cand_m = root_m + semi_off
            if cand_m % 12 not in (0, 2, 4, 5, 7, 9, 10):
                cand_m -= 1
            fm_sig = synth_fm_bass(
                midi_to_freq(cand_m),
                duration=dur_s,
                mod_index=2.9,
                cutoff_hz=2300.0,
                sub_mix=0.06,
                velocity=vel,
                seed=18200 + b_i * 19 + idx_f,
            )
            fm_sig = highpass_filter(fm_sig, cutoff_hz=118.0, order=2)
            mix_into(fm_4b, fm_sig, s0, gain=0.70, pan=0.0)

    sub_full = make_stereo_buffer(total_n)
    fm_full = make_stereo_buffer(total_n)
    sub_full[:groove_n] = _tile_to_length(sub_4b, groove_n)
    fm_full[:groove_n] = _tile_to_length(fm_4b, groove_n)

    # 3) Reprise of strongest hooks from Act I & Act VII (upright piano + supersaw pad + pulse lead)
    piano_4b = make_stereo_buffer(4 * spb)
    pad_4b = make_stereo_buffer(4 * spb)
    lead_4b = make_stereo_buffer(4 * spb)
    for b_i in range(4):
        _, c_notes = CORE_CHORD_VOICINGS[b_i]
        for st, vel in ((0, 0.86), (3, 0.72), (6, 0.82), (10, 0.78), (14, 0.72)):
            s0 = b_i * spb + (st * spb) // 16
            for n_i, n_name in enumerate(c_notes[:4]):
                p_ch = synth_upright_piano(
                    freq_of(n_name),
                    duration=0.46,
                    velocity=vel * 0.82,
                    felt_softness=0.30,
                    warmth=0.66,
                    seed=18300 + b_i * 23 + st + n_i,
                )
                mix_into(piano_4b, p_ch, s0, gain=0.30, pan=-0.22 + 0.15 * n_i)
        ss = synth_supersaw_pad(
            _chord_freqs(CORE_CHORD_VOICINGS, b_i),
            duration=bar_s + 0.14,
            detune_cents=18.0,
            start_cutoff_hz=760.0,
            peak_cutoff_hz=4400.0,
            end_cutoff_hz=2100.0,
            filter_attack_s=0.34,
            attack_s=0.10,
            release_s=0.20,
            sub_mix=0.0,
            velocity=0.86,
            seed=18400 + b_i,
        )
        mix_into(pad_4b, ss, b_i * spb, gain=0.52)

    # Reprise Act I catchy upright piano hook + Act VII soaring pulse/polysynth Meridian anthem
    for idx_h, (b_off, st, n_name, d_st, vel) in enumerate(ACT1_HOOK_4BAR):
        s0 = b_off * spb + (st * spb) // 16
        dur_s = max(0.22, (d_st * spb) / (16.0 * SAMPLE_RATE) * 1.15)
        p_sig = synth_upright_piano(
            freq_of(n_name),
            duration=dur_s,
            velocity=vel * 0.94,
            felt_softness=0.26,
            warmth=0.62,
            seed=18450 + idx_h,
        )
        mix_into(piano_4b, p_sig, s0, gain=0.64, pan=-0.12 if idx_h % 2 == 0 else 0.12)

    for idx_m, (b_off, st, n_name, d_st, vel) in enumerate(MERIDIAN_MOTIF_EVENTS):
        s0 = b_off * spb + (st * spb) // 16
        dur_s = max(0.22, (d_st * spb) / (16.0 * SAMPLE_RATE))
        f_hi = freq_of(n_name)
        l_pulse = synth_pulse_duty_lead(
            f_hi,
            duration=dur_s,
            duty=0.25,
            duty_end=0.50,
            vibrato_depth=0.0052,
            brightness_hz=7200.0,
            velocity=vel * 0.88,
            seed=18500 + idx_m,
        )
        l_poly = synth_80s_polysynth([f_hi, f_hi * 0.5], duration=dur_s, velocity=vel * 0.72)
        l_poly = highpass_filter(l_poly, cutoff_hz=280.0, order=2)
        mix_into(lead_4b, l_pulse, s0, gain=0.46, pan=0.14)
        mix_into(lead_4b, l_poly, s0, gain=0.42, pan=-0.10)

    lead_4b = effect_dotted_delay(lead_4b, bpm=float(act.bpm), mix=0.26, feedback=0.38, cutoff_hz=3200.0)

    # Soaring cello counterline joining Bars 9..27
    cello_4b = make_stereo_buffer(4 * spb)
    for b_i, (n_name, prev_n) in enumerate((("D3", None), ("F3", "D3"), ("A3", "F3"), ("G3", "A3"))):
        c_sig = synth_cello_legato(
            freq_of(n_name),
            duration=bar_s + 0.12,
            bow_pressure=0.62,
            slide_from_freq=freq_of(prev_n) if prev_n else None,
            glide_ms=75.0,
            attack_s=0.14,
            release_s=0.20,
            velocity=0.84,
            seed=18600 + b_i,
        )
        mix_into(cello_4b, c_sig, b_i * spb, gain=0.58, pan=-0.14)

    keys_full = make_stereo_buffer(total_n)
    pads_full = make_stereo_buffer(total_n)
    lead_full = make_stereo_buffer(total_n)
    cello_full = make_stereo_buffer(total_n)
    keys_full[:groove_n] = _tile_to_length(piano_4b, groove_n)
    pads_full[:groove_n] = _tile_to_length(pad_4b, groove_n)
    lead_full[:groove_n] = _tile_to_length(lead_4b, groove_n)
    cello_enter = min(groove_n, 8 * spb)
    if groove_n > cello_enter:
        cello_full[cello_enter:groove_n] = _tile_to_length(cello_4b, groove_n - cello_enter)

    # 4) Decisive Bar 28 Musical Resolution Hit (NO long fade-out — tight hit + ~1.8s reverb tail)
    hit_s0 = groove_n
    rem_n = total_n - hit_s0
    if rem_n > int(0.4 * SAMPLE_RATE):
        mix_into(drums_full, k_fin, hit_s0, gain=1.05)
        mix_into(drums_full, sn_fin, hit_s0, gain=0.86)
        sub_hit = lowpass_filter(synth_sub_bass(freq_of("D1"), duration=1.35, attack_s=0.006), cutoff_hz=110.0, order=4)
        mix_into(sub_full, sub_hit, hit_s0, gain=0.95, pan=0.0)

        # Bold final Dm(add9) chord hit across upright piano + supersaw + cello, decaying in ~1.8s
        final_chord = ("D3", "A3", "D4", "E4", "F4", "A4", "D5")
        hit_keys = make_stereo_buffer(rem_n)
        for idx_fc, n_name in enumerate(final_chord):
            p_fin = synth_upright_piano(
                freq_of(n_name),
                duration=min(2.2, rem_n / float(SAMPLE_RATE) - 0.15),
                velocity=0.96,
                felt_softness=0.28,
                warmth=0.68,
                seed=18700 + idx_fc,
            )
            mix_into(hit_keys, p_fin, 0, gain=0.38, pan=-0.30 + 0.10 * idx_fc)
        hit_keys = stereo_reverb_swell(hit_keys, wet_curve=0.36, feedback=0.76, damp=0.44)

        hit_pad = synth_supersaw_pad(
            [freq_of(n) for n in ("D3", "F3", "A3", "C4", "E4")],
            duration=1.15,
            detune_cents=18.0,
            start_cutoff_hz=3200.0,
            peak_cutoff_hz=5400.0,
            end_cutoff_hz=1200.0,
            filter_attack_s=0.08,
            attack_s=0.02,
            release_s=0.55,
            sub_mix=0.0,
            velocity=0.94,
            seed=18750,
        )
        hit_pad_buf = make_stereo_buffer(rem_n)
        mix_into(hit_pad_buf, hit_pad, 0, gain=0.66)
        hit_pad_buf = stereo_reverb_swell(hit_pad_buf, wet_curve=0.40, feedback=0.76, damp=0.46)

        c_fin = synth_cello_legato(
            freq_of("D3"),
            duration=1.45,
            bow_pressure=0.66,
            attack_s=0.05,
            release_s=0.55,
            velocity=0.90,
            seed=18760,
        )
        mix_into(cello_full, c_fin, hit_s0, gain=0.66, pan=0.0)

        # Crisp natural ~1.8s tail envelope landing cleanly at digital silence before 9:00.0
        tail_env = np.ones(rem_n, dtype=np.float32)
        t_hold = min(rem_n, int(round(0.95 * SAMPLE_RATE)))
        t_zero = min(rem_n, int(round(0.14 * SAMPLE_RATE)))
        decay_len = max(2, rem_n - t_hold - t_zero)
        u_d = np.linspace(0.0, 1.0, decay_len, dtype=np.float32)
        tail_env[t_hold : t_hold + decay_len] = (0.5 * (1.0 + np.cos(np.pi * u_d))) ** 1.4
        tail_env[-t_zero:] = 0.0

        keys_full[hit_s0:] += hit_keys * tail_env[:, np.newaxis]
        pads_full[hit_s0:] += hit_pad_buf * tail_env[:, np.newaxis]
        cello_full[hit_s0:] *= tail_env[:, np.newaxis]
        sub_full[hit_s0:] *= tail_env[:, np.newaxis]
        drums_full[hit_s0:] *= tail_env[:, np.newaxis]

    # Guarantee exact digital silence over final 120 ms
    zero_tail = min(total_n, int(round(0.12 * SAMPLE_RATE)))
    for buf in (drums_full, sub_full, fm_full, keys_full, cello_full, lead_full, pads_full):
        buf[-zero_tail:] = 0.0

    stems["drums_hybrid"] = drums_full
    stems["sub_bass"] = sub_full
    stems["mid_bass"] = fm_full
    stems["keys_plucks"] = keys_full
    stems["strings_cello"] = cello_full
    stems["lead_hooks"] = lead_full
    stems["choir_pads"] = pads_full

    return stems


def combine_bass_bus(
    sub_bass: np.ndarray,
    mid_bass: np.ndarray,
    drive: float | np.ndarray = 1.42,
) -> np.ndarray:
    """Combine mono <120 Hz sub_bass and mid_bass via bus_soft_clip & stereo_width_sculpt."""
    sub_mono = stereo_width_sculpt(
        to_stereo(sub_bass), sub_mono_hz=120.0, mid_width=0.0, high_width=0.0
    )
    mid_clean = highpass_filter(to_stereo(mid_bass), cutoff_hz=118.0, order=2)
    glued = bus_soft_clip(sub_mono, mid_clean, sub_gain=1.32, mid_gain=0.62, drive=drive)
    return stereo_width_sculpt(glued, sub_mono_hz=120.0, mid_width=1.08, high_width=1.18)


def apply_master_bus(
    raw_mix: np.ndarray,
    target_dbfs: float = -1.0,
) -> tuple[np.ndarray, float]:
    """Master bus glue: strictly mono < 120 Hz, soft_clip glue, normalize to target_dbfs."""
    sculpted = stereo_width_sculpt(
        to_stereo(raw_mix), sub_mono_hz=120.0, mid_width=1.06, high_width=1.14
    )
    glued = soft_clip(sculpted, drive=1.18)
    peak = float(np.max(np.abs(glued)))
    target_lin = 10.0 ** (float(target_dbfs) / 20.0)
    scale = (target_lin / peak) if peak > 1e-6 else 1.0
    master = (glued * np.float32(scale)).astype(np.float32)
    return master, float(scale)


__all__ = [
    "ACT1_HOOK_4BAR",
    "ACT3_LEAD_MELODY_8BAR",
    "MERIDIAN_MOTIF_EVENTS",
    "apply_master_bus",
    "combine_bass_bus",
    "render_act1_mist_piano",
    "render_act2_desert_pulse",
    "render_act3_kinetic_house",
    "render_act4_glass_cathedral",
    "render_act5_abyssal_phonk",
    "render_act6_liquid_dnb",
    "render_act7_golden_climax",
    "render_act8_earth_return",
]
