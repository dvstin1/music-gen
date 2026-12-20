# SPDX-License-Identifier: CC-BY-SA-4.0
# Copyright 2026 Dustin Massop
"""Per-act procedural synthesis & groovebox pattern engines for Meridian Odyssey (9:00)."""
# pylint: disable=too-many-lines,line-too-long,too-many-statements,too-many-branches

from __future__ import annotations

import math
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
    PercussionBreakBuilder,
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
    GranularMicroDelay,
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
# Act I — Mist & Felt Piano (0:00–1:05, ~96 BPM -> 116 BPM Ramp, Soft)
# ---------------------------------------------------------------------------


def render_act1_mist_piano() -> dict[str, np.ndarray]:  # pylint: disable=too-many-locals
    """Act I: upright felt piano, legato cello, choir 'oo' + granular cloud & 96->116 ramp."""
    act = ACTS[0]
    total_n = act.end_sample - act.start_sample
    const_n = act.ramp_start_sample - act.start_sample
    ramp_n = act.end_sample - act.ramp_start_sample
    spb = samples_per_bar_for_bpm(act.bpm)

    stems = _empty_act_stems(total_n)

    # 1) Constant 19 bars @ 96 BPM: intimate upright felt piano arpeggios + Meridian motif
    piano_4b = make_stereo_buffer(4 * spb)
    for b_i in range(4):
        _, c_notes = CORE_CHORD_VOICINGS[b_i]
        # Broken felt chord across 8th-note grid
        arp_pattern = (0, 2, 1, 3, 4, 2, 3, 1)
        for idx, tone_i in enumerate(arp_pattern):
            note_name = c_notes[tone_i % len(c_notes)]
            s0 = b_i * spb + (idx * spb) // 8
            vel = 0.72 if idx % 2 == 0 else 0.56
            note_sig = synth_upright_piano(
                freq_of(note_name),
                duration=1.45,
                velocity=vel,
                felt_softness=0.76,
                warmth=0.78,
                seed=11001 + b_i * 17 + idx,
            )
            pan = -0.28 + 0.08 * idx
            mix_into(piano_4b, note_sig, s0, gain=0.52, pan=pan)

    # Upper felt Meridian motif on bars 5..19
    motif_4b = make_stereo_buffer(4 * spb)
    for b_off, st, n_name, d_st, vel in MERIDIAN_MOTIF_EVENTS:
        s0 = b_off * spb + (st * spb) // 16
        dur_s = max(0.35, (d_st * spb) / (16.0 * SAMPLE_RATE) * 1.45)
        sig = synth_upright_piano(
            freq_of(n_name),
            duration=dur_s,
            velocity=vel * 0.82,
            felt_softness=0.72,
            warmth=0.76,
            seed=11200 + b_off * 31 + st,
        )
        mix_into(motif_4b, sig, s0, gain=0.58, pan=0.14)

    piano_const = _tile_to_length(piano_4b, const_n)
    if const_n > 4 * spb:
        motif_tiled = _tile_to_length(motif_4b, const_n - 4 * spb)
        piano_const[4 * spb :] += motif_tiled * np.float32(0.88)

    # 2) Legato cello counter-line entering softly at Bar 5
    cello_4b = make_stereo_buffer(4 * spb)
    cello_notes = (
        (0, "D3", None, 2.35),
        (1, "F3", "D3", 2.35),
        (2, "A3", "F3", 2.35),
        (3, "G3", "A3", 2.35),
    )
    for b_i, note_n, prev_n, dur_s in cello_notes:
        c_sig = synth_cello_legato(
            freq_of(note_n),
            duration=dur_s,
            bow_pressure=0.42,
            slide_from_freq=freq_of(prev_n) if prev_n else None,
            glide_ms=95.0,
            attack_s=0.28,
            release_s=0.30,
            velocity=0.80,
            seed=11400 + b_i,
        )
        mix_into(cello_4b, c_sig, b_i * spb, gain=0.62, pan=-0.16)
    cello_const = make_stereo_buffer(const_n)
    if const_n > 4 * spb:
        cello_const[4 * spb :] = _tile_to_length(cello_4b, const_n - 4 * spb)

    # 3) Airy choir "oo" pad + GranularMicroDelay mist cloud
    choir_4b = make_stereo_buffer(4 * spb)
    for b_i in range(4):
        pad = synth_vocal_pad_choir(
            _chord_freqs(CORE_CHORD_VOICINGS, b_i),
            duration=spb / float(SAMPLE_RATE) + 0.28,
            vowel="oo",
            end_vowel="oo",
            breathiness=0.28,
            attack_s=0.45,
            release_s=0.48,
            velocity=0.76,
            seed=11600 + b_i,
        )
        mix_into(choir_4b, pad, b_i * spb, gain=0.58)
    choir_const = _tile_to_length(choir_4b, const_n)
    granular = GranularMicroDelay(
        grain_min_ms=32.0,
        grain_max_ms=85.0,
        density=14.0,
        delay_min_ms=65.0,
        delay_max_ms=360.0,
        pitch_ratios=(0.5, 1.0, 1.5, 2.0),
        pitch_weights=(0.20, 0.45, 0.20, 0.15),
        mix=0.42,
        seed=11701,
    )
    mist_cloud = granular.process(piano_const, wet_only=True)
    choir_const = (choir_const + mist_cloud * np.float32(0.46)).astype(np.float32)

    # Soft swell-in over first 2 bars
    sw_n = min(const_n, 2 * spb)
    if sw_n > 2:
        fade_in = (0.25 + 0.75 * np.linspace(0.0, 1.0, sw_n, dtype=np.float32))[:, np.newaxis]
        piano_const[:sw_n] *= fade_in
        choir_const[:sw_n] *= fade_in

    stems["keys_plucks"][:const_n] = piano_const
    stems["strings_cello"][:const_n] = cello_const
    stems["choir_pads"][:const_n] = choir_const

    # 4) Final 8-bar Transition: TempoBridgeRamp 96 -> 116 BPM w/ muffled synth_dusty_kick fade-in
    ramp = TempoBridgeRamp(act.ramp_start_bpm, act.ramp_end_bpm, act.ramp_bars, curve="cosine")
    dusty_kick = lowpass_filter(
        synth_dusty_kick(duration=0.30, start_freq=112.0, end_freq=42.0),
        cutoff_hz=260.0,
        order=3,
    )
    kick_events = [
        StepEvent(0, dusty_kick, velocity=0.90),
        StepEvent(4, dusty_kick, velocity=0.72),
        StepEvent(8, dusty_kick, velocity=0.86),
        StepEvent(12, dusty_kick, velocity=0.76),
    ]
    ramp_drums = ramp.render_events(kick_events, steps_per_bar=16, seed=11801)
    # Fade muffled dusty kick smoothly from 0.08 -> 0.92 while opening LPF subtly
    ramp_env = np.linspace(0.08, 0.92, ramp_drums.shape[0], dtype=np.float32)
    ramp_drums = lowpass_sweep(ramp_drums, start_hz=175.0, end_hz=1450.0, order=3)
    ramp_drums *= ramp_env[:, np.newaxis]

    # Accelerating felt piano pulse + warm choir bridge across the 8-bar ramp
    ramp_piano = make_stereo_buffer(ramp.total_samples)
    ramp_choir = make_stereo_buffer(ramp.total_samples)
    ramp_cello = make_stereo_buffer(ramp.total_samples)
    bar_bounds = ramp.bar_sample_boundaries()
    for b_i in range(act.ramp_bars):
        b0 = bar_bounds[b_i]
        b1 = bar_bounds[b_i + 1]
        bar_dur_s = max(0.3, (b1 - b0) / float(SAMPLE_RATE))
        _, c_notes = CORE_CHORD_VOICINGS[b_i % 4]
        for sub in range(4):
            s_hit = ramp.sample_for_beat(float(b_i * 4 + sub))
            n_sig = synth_upright_piano(
                freq_of(c_notes[sub % len(c_notes)]),
                duration=min(1.1, bar_dur_s * 0.65),
                velocity=0.72 + 0.04 * sub,
                felt_softness=0.64,
                seed=11900 + b_i * 11 + sub,
            )
            mix_into(ramp_piano, n_sig, s_hit, gain=0.56, pan=-0.20 + 0.14 * sub)
        pad_r = synth_vocal_pad_choir(
            _chord_freqs(CORE_CHORD_VOICINGS, b_i),
            duration=bar_dur_s + 0.22,
            vowel="oo",
            end_vowel="oh",
            attack_s=0.26,
            release_s=0.30,
            velocity=0.72,
            seed=11950 + b_i,
        )
        mix_into(ramp_choir, pad_r, b0, gain=0.54)
        c_r = synth_cello_legato(
            freq_of(("D3", "F3", "A3", "G3")[b_i % 4]),
            duration=bar_dur_s + 0.12,
            bow_pressure=0.48,
            attack_s=0.20,
            release_s=0.22,
            velocity=0.76,
            seed=11980 + b_i,
        )
        mix_into(ramp_cello, c_r, b0, gain=0.56, pan=-0.12)

    stems["drums_hybrid"][const_n:] = _fit_buffer(ramp_drums, ramp_n)
    stems["keys_plucks"][const_n:] = _fit_buffer(ramp_piano, ramp_n)
    stems["strings_cello"][const_n:] = _fit_buffer(ramp_cello, ramp_n)
    stems["choir_pads"][const_n:] = _fit_buffer(ramp_choir, ramp_n)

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

    # 3) Wide 7-voice synth_supersaw_pad (alternating Core & F Lydian lifts every 4 bars)
    pad_8b = make_stereo_buffer(8 * spb)
    for b_i in range(8):
        voicings = CORE_CHORD_VOICINGS if b_i < 4 else LYDIAN_CHORD_VOICINGS
        pad = synth_supersaw_pad(
            _chord_freqs(voicings, b_i),
            duration=bar_s + 0.14,
            detune_cents=20.0,
            start_cutoff_hz=720.0,
            peak_cutoff_hz=5800.0,
            end_cutoff_hz=2600.0,
            filter_attack_s=0.38,
            attack_s=0.12,
            release_s=0.22,
            sub_mix=0.0,
            velocity=0.90,
            seed=13300 + b_i,
        )
        mix_into(pad_8b, pad, b_i * spb, gain=0.68)
    pad_full = _tile_to_length(pad_8b, total_n)

    # 4) Driving synth_80s_polysynth Meridian stabs
    poly_8b = make_stereo_buffer(8 * spb)
    stab_steps = ((0, 2.0, 1.0), (3, 1.5, 0.86), (6, 2.0, 0.94), (10, 2.0, 0.90), (14, 1.5, 0.84))
    for b_i in range(8):
        voicings = CORE_CHORD_VOICINGS if b_i < 4 else LYDIAN_CHORD_VOICINGS
        freqs = [f * 2.0 for f in _chord_freqs(voicings, b_i)[:4]]
        for st, d_st, vel in stab_steps:
            s0 = b_i * spb + (st * spb) // 16
            dur_s = (d_st * spb) / (16.0 * SAMPLE_RATE)
            stab = synth_80s_polysynth(freqs, duration=dur_s, velocity=vel * 0.90)
            mix_into(poly_8b, stab, s0, gain=0.58)
    poly_full = _tile_to_length(poly_8b, total_n)

    # 5) SidechainPumpMatrix pumping sub, mid_bass, supersaw & polysynth cleanly off kick+snare
    pump = SidechainPumpMatrix(
        targets=(
            PumpTarget("sub_bass", depth=0.62, release_ms=95.0, band_mode="full"),
            PumpTarget("mid_bass", depth=0.54, release_ms=95.0, band_mode="full"),
            PumpTarget("choir_pads", depth=0.58, release_ms=135.0, band_mode="mid_high", crossover_hz=120.0),
            PumpTarget("lead_hooks", depth=0.38, release_ms=110.0, band_mode="full"),
        ),
        kick_weight=1.0,
        snare_weight=0.45,
    )
    pumped, _ = pump.process_stems(
        {
            "sub_bass": sub_full,
            "mid_bass": mid_full,
            "choir_pads": pad_full,
            "lead_hooks": poly_full,
        },
        kick_trigger=kick_trig_full,
        snare_trigger=snare_trig_full,
    )

    # 6) Transition at Act III end (Bars 33-34): bar-end effect_beat_repeat + effect_tape_stop -> silence
    stems["drums_hybrid"] = drums_full
    stems["sub_bass"] = pumped["sub_bass"]
    stems["mid_bass"] = pumped["mid_bass"]
    stems["lead_hooks"] = pumped["lead_hooks"]
    stems["choir_pads"] = pumped["choir_pads"]

    # Bar 33 (index 32): final-half beat repeat stutter on drums & polysynth
    b33_s0 = 32 * spb
    b33_mid = b33_s0 + spb // 2
    rep_len = spb // 16
    for t_name in ("drums_hybrid", "lead_hooks", "choir_pads"):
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

    # 5) Final 8-bar Transition: dry atabaque + cuica break (PercussionBreakBuilder) ramping 140 -> 172 BPM
    pbb = PercussionBreakBuilder(spb, root_hz=freq_of("D4"), harmony=HARMONY_TRACK, seed=15701)
    # Build a 2-bar signature percussion break sample for dry reference + render ramp directly
    _ = pbb.build_break_fill(
        bars=2,
        include_cuica=True,
        include_agogo=True,
        include_vocal_chops=False,
        bar_offset=act.start_bar + act.const_bars,
    )

    ramp = TempoBridgeRamp(act.ramp_start_bpm, act.ramp_end_bpm, act.ramp_bars, curve="cosine")
    atab_lo = synth_atabaque_tom(pitch_hz=104.0, duration=0.22, drive=1.55, seed=15710)
    atab_hi = synth_atabaque_tom(pitch_hz=152.0, duration=0.18, drive=1.55, seed=15711)
    cuica_up = synth_cuica_perc(pitch_hz=freq_of("D4"), duration=0.16, style="cuica_whoop", seed=15712)
    cuica_hi = synth_cuica_perc(pitch_hz=freq_of("F4"), duration=0.14, style="cuica_squeak", seed=15713)
    perc_ramp_events = [
        StepEvent(0, atab_lo, velocity=0.98, pan=-0.10),
        StepEvent(3, atab_hi, velocity=0.86, pan=0.16),
        StepEvent(6, atab_lo, velocity=0.90, pan=-0.14),
        StepEvent(8, atab_hi, velocity=0.92, pan=0.12),
        StepEvent(10, cuica_up, velocity=0.78, pan=0.28),
        StepEvent(12, atab_lo, velocity=0.95, pan=-0.08),
        StepEvent(14, cuica_hi, velocity=0.82, ratchet=2, condition="2:2", pan=-0.26),
    ]
    ramp_perc = ramp.render_events(perc_ramp_events, steps_per_bar=16, swing=0.53, seed=15720)
    stems["drums_hybrid"][const_n:] = _fit_buffer(ramp_perc, ramp_n)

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
# Act VIII — Earth Return Outro (8:00–9:00, ~96 BPM, Very Soft -> Silence at 9:00.0)
# ---------------------------------------------------------------------------


def render_act8_earth_return() -> dict[str, np.ndarray]:  # pylint: disable=too-many-locals
    """Act VIII: Act I upright piano + nylon guitar reprise over wind/ocean drone -> 9:00.0 silence."""
    act = ACTS[7]
    total_n = act.end_sample - act.start_sample
    spb = samples_per_bar_for_bpm(act.bpm)
    stems = _empty_act_stems(total_n)

    # 1) Reprise of Act I upright piano + Act IV nylon guitar weaving together
    reprise_4b = make_stereo_buffer(4 * spb)
    arp_pat = (0, 2, 1, 3, 4, 2, 3, 1)
    for b_i in range(4):
        _, c_notes = CORE_CHORD_VOICINGS[b_i]
        for idx, t_i in enumerate(arp_pat):
            s0 = b_i * spb + (idx * spb) // 8
            n_name = c_notes[t_i % len(c_notes)]
            p_sig = synth_upright_piano(
                freq_of(n_name),
                duration=1.55,
                velocity=0.66 if idx % 2 == 0 else 0.50,
                felt_softness=0.82,
                warmth=0.84,
                seed=18100 + b_i * 19 + idx,
            )
            mix_into(reprise_4b, p_sig, s0, gain=0.48, pan=-0.22)
            if idx % 2 == 0:
                g_sig = synth_nylon_guitar(
                    freq_of(n_name),
                    duration=1.25,
                    velocity=0.64,
                    warmth=0.82,
                    body_resonance=0.50,
                    seed=18200 + b_i * 17 + idx,
                )
                mix_into(reprise_4b, g_sig, s0 + int(0.018 * SAMPLE_RATE), gain=0.52, pan=0.22)

    # Meridian Motif reprise on upright piano for Bars 1..16 of Act VIII
    motif_4b = make_stereo_buffer(4 * spb)
    for b_off, st, n_name, d_st, vel in MERIDIAN_MOTIF_EVENTS:
        s0 = b_off * spb + (st * spb) // 16
        dur_s = max(0.40, (d_st * spb) / (16.0 * SAMPLE_RATE) * 1.60)
        sig = synth_upright_piano(
            freq_of(n_name),
            duration=dur_s,
            velocity=vel * 0.72,
            felt_softness=0.80,
            warmth=0.84,
            seed=18300 + b_off * 29 + st,
        )
        mix_into(motif_4b, sig, s0, gain=0.50, pan=0.06)

    keys_full = _tile_to_length(reprise_4b, total_n)
    motif_end = min(total_n, 16 * spb)
    keys_full[:motif_end] += _tile_to_length(motif_4b, motif_end) * np.float32(0.82)

    # Stop new note triggers gracefully in final 3 bars so reverb tail resolves cleanly to silence
    tail_cut = min(total_n, 20 * spb)
    if total_n > tail_cut:
        fade_k = 0.5 * (1.0 + np.cos(np.pi * np.linspace(0.0, 1.0, total_n - tail_cut, dtype=np.float32)))
        keys_full[tail_cut:] *= fade_k[:, np.newaxis]

    # 2) Soft wind/ocean formant_filter_morph drone + lush stereo_reverb_swell
    rng = np.random.default_rng(18401)
    t_ax = np.arange(total_n, dtype=np.float64) / float(SAMPLE_RATE)
    # Slow coastal tide swell (period ~11 seconds)
    surf_lfo = (0.55 + 0.45 * np.sin(2.0 * math.pi * 0.092 * t_ax - 0.6)).astype(np.float32)
    noise_l = rng.standard_normal(total_n).astype(np.float32)
    noise_r = rng.standard_normal(total_n).astype(np.float32)
    ocean_raw = bandpass_filter(np.stack((noise_l, noise_r), axis=1), 160.0, 2200.0, order=2)
    ocean_raw *= surf_lfo[:, np.newaxis] * np.float32(0.24)

    # Blend subtle harmonic D-minor pedal resonance into ocean drone before formant morph
    d_drone = (
        0.55 * np.sin(2.0 * math.pi * freq_of("D2") * t_ax)
        + 0.35 * np.sin(2.0 * math.pi * freq_of("A2") * t_ax)
        + 0.22 * np.sin(2.0 * math.pi * freq_of("F3") * t_ax)
    ).astype(np.float32)
    drone_bed = (ocean_raw + to_stereo(d_drone * np.float32(0.10))).astype(np.float32)
    drone_bed = formant_filter_morph(
        drone_bed, start_state="oo", end_state="hollow", q_factor=3.6, mix=0.72, curve="cosine"
    )
    wet_outro = np.linspace(0.32, 0.58, total_n, dtype=np.float32)
    keys_rev = stereo_reverb_swell(keys_full, wet_curve=wet_outro, feedback=0.84, damp=0.48)

    # Gentle warm cello farewell across Bars 5..14
    cello_out = make_stereo_buffer(total_n)
    c_start = 4 * spb
    for idx, n_name in enumerate(("D3", "F3", "A3", "D3")):
        s0 = c_start + idx * 2 * spb
        if s0 < total_n:
            c_sig = synth_cello_legato(
                freq_of(n_name),
                duration=min(4.8, (total_n - s0) / float(SAMPLE_RATE)),
                bow_pressure=0.36,
                attack_s=0.45,
                release_s=0.65,
                velocity=0.68,
                seed=18500 + idx,
            )
            mix_into(cello_out, c_sig, s0, gain=0.48, pan=-0.10)

    # Smooth exponential-cosine fade to exact silence at 9:00.0 (final 8 seconds)
    fade_n = min(total_n, int(round(8.5 * SAMPLE_RATE)))
    fade_env = np.ones(total_n, dtype=np.float32)
    u_f = np.linspace(0.0, 1.0, fade_n, dtype=np.float32)
    fade_env[-fade_n:] = (0.5 * (1.0 + np.cos(np.pi * u_f))) ** 1.6
    # Guarantee exact digital silence over final 120 ms
    zero_tail = min(total_n, int(round(0.12 * SAMPLE_RATE)))
    fade_env[-zero_tail:] = 0.0

    stems["keys_plucks"] = (keys_rev * fade_env[:, np.newaxis]).astype(np.float32)
    stems["strings_cello"] = (cello_out * fade_env[:, np.newaxis]).astype(np.float32)
    stems["choir_pads"] = (drone_bed * np.float32(0.85) * fade_env[:, np.newaxis]).astype(np.float32)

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
