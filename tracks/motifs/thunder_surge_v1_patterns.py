# SPDX-License-Identifier: CC-BY-SA-4.0
# Copyright 2026 Dustin Massop
"""Archived v1 D Phrygian drum, percussion & cowbell patterns from Thunder Surge.

Preserved verbatim before the v2 groove stabilization, negative-space cleanup,
and carrying lead melody upgrade.

Musical Context:
- Scale & Key: D Phrygian (D, Eb, F, G, A, Bb, C; tritone Ab accent).
- Tempo: 144 BPM (SAMPLES_PER_BEAT = 18375, SAMPLES_PER_BAR = 73500), 4/4 time.
"""

from __future__ import annotations

import numpy as np

from groovebox import (
    CallResponseSequencer,
    ChainSlot,
    PatternChainSequencer,
    ProbabilityFillGrid,
    StepEvent,
    VelocityRoundRobinVoice,
    euclidean_pattern,
    parallel_drum_glue,
    render_choke_group,
    render_step_sequence,
    transient_shaper,
)
from synth import (
    bandpass_filter,
    formant_filter_morph,
    highpass_filter,
    make_stereo_buffer,
    mix_into,
    ping_pong_delay,
    soft_clip,
    stereo_chorus_phaser,
    synth_8bit_click,
    synth_agro_kick,
    synth_agro_snare,
    synth_atabaque_tom,
    synth_beepy_glitch_lead,
    synth_buzzy_portamento,
    synth_grungy_cowbell_saw,
    synth_snare_rim,
    synth_trap_hihat,
)
from tracks.thunder_surge.config import (
    SAMPLE_RATE,
    SAMPLES_PER_BAR,
    SAMPLES_PER_BEAT,
    build_harmony_track,
    freq_of,
    note_to_midi,
    step_to_sample,
)

ROOT_NOTE: str = "D"
SCALE: str = "phrygian"
TEMPO_BPM: int = 144

# Archived v1 16th-step kick & snare patterns
KICK_PATTERNS_V1: dict[str, tuple[tuple[int, str, float], ...]] = {
    "A": ((0, "k_main", 1.00), (6, "k_main", 0.88), (10, "k_main", 0.96)),
    "B": (
        (0, "k_main", 1.00),
        (3, "k_ghost", 0.78),
        (6, "k_main", 0.90),
        (10, "k_main", 0.98),
        (14, "k_ghost", 0.82),
    ),
    "MAX_A": (
        (0, "k_main", 1.00),
        (3, "k_main", 0.84),
        (6, "k_main", 0.92),
        (10, "k_main", 1.00),
        (13, "k_ghost", 0.80),
    ),
    "HALF": ((0, "k_main", 0.96), (10, "k_ghost", 0.76)),
    "FILL": (
        (0, "k_main", 1.00),
        (6, "k_main", 0.90),
        (10, "k_main", 0.94),
        (12, "k_ghost", 0.82),
        (14, "k_main", 0.95),
    ),
}

SNARE_PATTERNS_V1: dict[str, tuple[tuple[int, str, float, float, int], ...]] = {
    "A": ((4, "s_main", 0.94, 0.04, 1), (12, "s_main", 0.98, -0.04, 1)),
    "B": (
        (4, "s_main", 0.95, 0.04, 1),
        (7, "s_ghost", 0.42, -0.10, 1),
        (12, "s_main", 0.98, -0.04, 1),
        (15, "s_ghost", 0.46, 0.10, 1),
    ),
    "HALF": ((8, "s_main", 1.00, 0.0, 1), (15, "s_ghost", 0.40, -0.10, 1)),
    "FILL": (
        (4, "s_main", 0.96, 0.04, 1),
        (11, "s_ghost", 0.58, -0.08, 1),
        (12, "s_main", 1.00, 0.0, 1),
        (14, "s_ghost", 0.72, 0.08, 2),
        (15, "s_main", 0.88, -0.08, 2),
    ),
}

# Archived v1 92/138 Hz atabaque tom syncopation (step, tag, vel, pan)
PERC_TOM_STEPS_V1: tuple[tuple[int, str, float, float], ...] = (
    (0, "tom_lo", 0.92, -0.12),
    (3, "tom_hi", 0.86, 0.20),
    (6, "tom_lo", 0.82, -0.18),
    (10, "tom_hi", 0.90, 0.22),
    (14, "tom_lo", 0.85, -0.14),
)

# Archived v1 2-bar cowbell call motif (step_in_2bars, note_name, dur_steps, vel)
COWBELL_STEPS_V1: tuple[tuple[int, str, float, float], ...] = (
    (0, "D5", 1.5, 1.00),
    (3, "Eb5", 1.0, 0.94),
    (6, "F5", 1.5, 0.96),
    (10, "A5", 1.5, 1.00),
    (13, "Eb5", 1.5, 0.92),
    (16, "D5", 1.5, 1.00),
    (19, "G5", 1.0, 0.94),
    (22, "Ab5", 1.5, 0.98),
    (26, "F5", 1.5, 0.95),
    (29, "Eb5", 1.5, 0.92),
)

# Archived v1 portamento slides (bar_offset, beat_start, dur_beats, note_name, gain)
PORTA_SLIDES_V1: tuple[tuple[int, float, float, str, float], ...] = (
    (0, 0.0, 1.5, "D4", 0.78),
    (0, 1.5, 1.5, "Ab4", 0.86),
    (0, 3.0, 1.0, "D5", 0.90),
    (1, 0.0, 2.0, "Eb4", 0.80),
    (1, 2.0, 1.5, "A4", 0.88),
)

# Archived v1 glitch response chirps (step_16, note_name, glitch_semitones, vel)
GLITCH_STEPS_V1: tuple[tuple[int, str, float, float], ...] = (
    (0, "D6", 7.0, 0.85),
    (3, "Eb6", 12.0, 0.90),
    (6, "F6", 5.0, 0.84),
    (10, "A5", 12.0, 0.92),
    (13, "Eb6", 7.0, 0.88),
)


def _punch_cowbell_v1(freq: float, duration: float, drive: float = 5.4) -> np.ndarray:
    """Original v1 cowbell-saw hit with +14 st 18 ms pitch-drop punch."""
    body = synth_grungy_cowbell_saw(
        freq=freq, duration=duration, drive=drive, sample_rate=SAMPLE_RATE
    )
    punch_n = min(body.shape[0], max(64, int(round(0.018 * SAMPLE_RATE))))
    t_p = np.arange(punch_n, dtype=np.float64) / float(SAMPLE_RATE)
    ratio = 2.0 ** (14.0 / 12.0)
    f_inst = freq * (1.0 + (ratio - 1.0) * np.exp(-t_p / 0.0055))
    phase = 2.0 * np.pi * np.cumsum(f_inst) / float(SAMPLE_RATE)
    env_p = np.exp(-t_p / 0.0065) * (1.0 - np.exp(-t_p / 0.0008))
    punch_wave = (np.sign(np.sin(phase)) * 0.55 + np.sin(phase * 1.48) * 0.45) * env_p
    punch_wave = soft_clip(punch_wave.astype(np.float32), drive=min(5.8, drive)) * np.float32(0.42)
    out = body.copy()
    if out.ndim == 2:
        out[:punch_n, 0] += punch_wave
        out[:punch_n, 1] += punch_wave
    else:
        out[:punch_n] += punch_wave
    return out.astype(np.float32)


def drums_agro_v1_block(  # pylint: disable=too-many-locals
    num_bars: int,
    *,
    mode: str = "drop1",
    bar_offset: int = 0,
    seed: int = 8101,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Archived v1 Agro Phonk drum block generator."""
    n_bars = max(1, int(num_bars))
    total = n_bars * SAMPLES_PER_BAR
    m_key = mode.strip().lower()

    kick_main = synth_agro_kick(duration=0.28, punch_hz=196.0, tail_hz=45.0, drive=4.2)
    kick_ghost = synth_agro_kick(duration=0.20, punch_hz=178.0, tail_hz=48.0, drive=3.1)
    snare_main = synth_agro_snare(duration=0.22, tone_hz=232.0, drive=3.3)
    snare_ghost = synth_agro_snare(duration=0.14, tone_hz=252.0, drive=2.6)
    hat_closed_rr = VelocityRoundRobinVoice(
        synth_trap_hihat(duration=0.044, pitch_scale=1.02, open_hat=False, seed=seed + 1),
        layers=4,
        pitch_cents=12.0,
        seed=seed + 2,
    )
    hat_open_raw = synth_trap_hihat(duration=0.17, pitch_scale=0.95, open_hat=True, seed=seed + 3)

    k_pats = {
        k: [StepEvent(st, tag, velocity=vel) for st, tag, vel in rows]
        for k, rows in KICK_PATTERNS_V1.items()
    }
    s_pats = {
        k: [StepEvent(st, tag, velocity=vel, pan=pan, ratchet=r) for st, tag, vel, pan, r in rows]
        for k, rows in SNARE_PATTERNS_V1.items()
    }
    chain = [ChainSlot("HALF" if m_key == "halftime" else "A", repeats=n_bars, fill_every=4)]
    seq = PatternChainSequencer(
        SAMPLES_PER_BAR, steps_per_bar=16, fill_every=4, fill_pattern_id="FILL", seed=seed + 10
    )
    kick_buf = seq.render_chain(
        chain,
        k_pats,
        voice_fn=lambda tag, _d, _v: kick_main if tag == "k_main" else kick_ghost,
        bar_offset=bar_offset,
    )
    snare_buf = seq.render_chain(
        chain,
        s_pats,
        voice_fn=lambda tag, _d, _v: snare_main if tag == "s_main" else snare_ghost,
        bar_offset=bar_offset,
    )
    choke_events = [
        (
            b * SAMPLES_PER_BAR + step_to_sample(st, 16),
            hat_open_raw if (st in (2, 10) and b % 2 == 1) else hat_closed_rr.hit(0.45),
            0.44 if (st in (2, 10) and b % 2 == 1) else (0.58 if st % 4 == 0 else 0.34),
            0.22 if (st in (2, 10) and b % 2 == 1) else (-0.18 if st % 2 == 0 else 0.18),
        )
        for b in range(n_bars)
        for st in range(16)
    ]
    hats = render_choke_group(choke_events, total_samples=total, choke_fade_ms=3.8)
    pfg = ProbabilityFillGrid(SAMPLES_PER_BAR, seed=seed + 25)
    rolls = pfg.render_pressure_fill(
        n_bars,
        hat_voice=lambda _d, v: hat_closed_rr.hit(v),
        snare_voice=lambda _d, _v: snare_ghost,
        fill_bars=[bar_offset + b for b in range(n_bars) if (b + 1) % 4 == 0],
        bar_offset=bar_offset,
    )
    kit = transient_shaper(
        kick_buf + snare_buf + hats * np.float32(0.76) + rolls * np.float32(0.46)
    )
    kit = parallel_drum_glue(kit, threshold_db=-16.5, ratio=5.0, wet=0.38)
    return (soft_clip(kit, drive=1.42) * np.float32(0.92)).astype(np.float32), kick_buf, snare_buf


def perc_industrial_v1_loop(
    num_bars: int, *, intense: bool = False, seed: int = 8201
) -> np.ndarray:
    """Archived v1 industrial atabaque + Euclidean rim/anvil percussion loop."""
    n_bars = max(1, int(num_bars))
    tom_lo = synth_atabaque_tom(pitch_hz=92.0, duration=0.22, drive=2.2, seed=seed + 1)
    tom_hi = synth_atabaque_tom(pitch_hz=138.0, duration=0.18, drive=2.4, seed=seed + 2)
    rim_raw = synth_snare_rim(duration=0.14, tone_freq=265.0, rim_freq=1140.0, seed=seed + 3)
    anvil_hi = synth_8bit_click(pitch_hz=1680.0, duration=0.055, bits=6, decimate=2)
    events: list[StepEvent] = [
        StepEvent(st, tag, velocity=vel, prob=0.95, pan=pan)
        for st, tag, vel, pan in PERC_TOM_STEPS_V1
    ]
    events.extend(
        euclidean_pattern(5, 16, rotation=1, note_or_fn="rim", velocity=0.66, condition="1:2")
    )
    events.extend(
        euclidean_pattern(
            7 if intense else 5, 16, rotation=3, note_or_fn="anvil", velocity=0.60, condition="2:2"
        )
    )
    voices = {"tom_lo": tom_lo, "tom_hi": tom_hi, "rim": rim_raw, "anvil": anvil_hi}
    buf = render_step_sequence(
        events,
        SAMPLES_PER_BAR,
        bars=n_bars,
        voice_fn=lambda tag, _d, _v: voices[tag],
        seed=seed + 11,
    )
    buf = highpass_filter(buf, cutoff_hz=125.0, order=2, sample_rate=SAMPLE_RATE)
    ring = bandpass_filter(buf, low_hz=900.0, high_hz=4400.0, order=2, sample_rate=SAMPLE_RATE)
    return (soft_clip(buf + ring * np.float32(0.32), drive=1.55) * np.float32(0.84)).astype(
        np.float32
    )


def cowbell_lead_v1_loop(  # pylint: disable=too-many-locals
    num_bars: int,
    *,
    drive: float = 5.4,
    phaser_warp: bool = False,
) -> np.ndarray:
    """Archived v1 cowbell + portamento + glitch call-and-response loop."""
    n_bars = max(1, int(num_bars))
    total = n_bars * SAMPLES_PER_BAR
    harmony = build_harmony_track(max(4, n_bars))
    call_buf = make_stereo_buffer(total)
    porta_events: list[tuple[int, int, float, float]] = []

    for rep in range((n_bars + 1) // 2):
        base_b = rep * 2
        for st, n_name, dur_st, vel in COWBELL_STEPS_V1:
            abs_st = base_b * 16 + st
            bar_idx = abs_st // 16
            if bar_idx >= n_bars:
                continue
            s0 = bar_idx * SAMPLES_PER_BAR + step_to_sample(abs_st % 16, 16)
            dur_s = (dur_st * SAMPLES_PER_BAR) / float(16 * SAMPLE_RATE)
            midi_val = note_to_midi(n_name)
            if not n_name.startswith("Ab"):
                midi_val = harmony.snap_to_harmony(midi_val, bar=(bar_idx % 4) + 1)
            hz = 440.0 * (2.0 ** ((midi_val - 69.0) / 12.0))
            hit = _punch_cowbell_v1(hz, duration=max(0.09, dur_s), drive=min(5.8, drive))
            mix_into(call_buf, hit, s0, gain=vel * 0.78, pan=-0.14 if st % 2 == 0 else 0.14)
        for b_off, b_start, b_dur, n_slide, gain_s in PORTA_SLIDES_V1:
            abs_b = base_b + b_off
            if abs_b >= n_bars:
                continue
            p0 = abs_b * SAMPLES_PER_BAR + int(round(b_start * SAMPLES_PER_BEAT))
            p1 = min(total, p0 + int(round(b_dur * SAMPLES_PER_BEAT)))
            if p1 > p0:
                porta_events.append((p0, p1, freq_of(n_slide), gain_s))

    porta_buf = synth_buzzy_portamento(porta_events, total_samples=total, glide_ms=72.0, drive=3.2)
    call_buf = call_buf + porta_buf * np.float32(0.36)
    resp_buf = make_stereo_buffer(total)
    for b_idx in range(n_bars):
        b0 = b_idx * SAMPLES_PER_BAR
        for st, g_note, g_shift, vel in GLITCH_STEPS_V1:
            chirp = synth_beepy_glitch_lead(
                freq=freq_of(g_note), duration=0.14, glitch_semitones=g_shift, glitch_at=0.38
            )
            mix_into(resp_buf, chirp, b0 + step_to_sample(st, 16), gain=vel * 0.52)
    resp_buf = ping_pong_delay(resp_buf, delay_samples=max(1, (SAMPLES_PER_BEAT * 3) // 4))
    cr_seq = CallResponseSequencer(SAMPLES_PER_BAR, call_beats=5.5, rest_after_call_beats=0.5)
    _, _, combined = cr_seq.render_alternation(call_buf, resp_buf, n_bars)
    combined = combined + call_buf * np.float32(0.32)
    if phaser_warp:
        phased = stereo_chorus_phaser(combined, rate_hz=0.95, depth_ms=5.6, mix=0.62)
        warped = formant_filter_morph(phased, start_state="dark", end_state="metal", mix=0.45)
        combined = combined * np.float32(0.45) + warped * np.float32(0.68)
    combined = highpass_filter(combined, cutoff_hz=210.0, order=2, sample_rate=SAMPLE_RATE)
    return (soft_clip(combined, drive=1.45) * np.float32(0.84)).astype(np.float32)


__all__ = [
    "COWBELL_STEPS_V1",
    "GLITCH_STEPS_V1",
    "KICK_PATTERNS_V1",
    "PERC_TOM_STEPS_V1",
    "PORTA_SLIDES_V1",
    "ROOT_NOTE",
    "SCALE",
    "SNARE_PATTERNS_V1",
    "TEMPO_BPM",
    "cowbell_lead_v1_loop",
    "drums_agro_v1_block",
    "perc_industrial_v1_loop",
]
