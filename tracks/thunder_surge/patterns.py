# SPDX-License-Identifier: CC-BY-SA-4.0
# Copyright 2026 Dustin Massop
"""Thunder Surge patterns: Agro Phonk drums, perc, mono sub, Reese/chop, cowbell & choir."""

from __future__ import annotations

import numpy as np

from groovebox import (
    CallResponseSequencer,
    ChainSlot,
    ChopBassNote,
    ChopBassSequencer,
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
    lowpass_filter,
    make_stereo_buffer,
    mix_into,
    ping_pong_delay,
    resample_pitch_time_compress,
    soft_clip,
    stereo_chorus_phaser,
    synth_8bit_click,
    synth_agro_kick,
    synth_agro_reese_bass,
    synth_agro_snare,
    synth_atabaque_tom,
    synth_beepy_glitch_lead,
    synth_buzzy_portamento,
    synth_chorus_chop_voice,
    synth_dark_drone_pad,
    synth_grungy_cowbell_saw,
    synth_snare_rim,
    synth_sub_bass,
    synth_trap_hihat,
)
from tracks.thunder_surge.config import (
    CHORD_PROGRESSION,
    CHORUS_SPEED_FACTOR,
    SAMPLE_RATE,
    SAMPLES_PER_BAR,
    SAMPLES_PER_BEAT,
    build_harmony_track,
    freq_of,
    note_to_midi,
    step_to_sample,
)

# ---------------------------------------------------------------------------
# Internal Helpers
# ---------------------------------------------------------------------------


def _punch_cowbell_hit(freq: float, duration: float, drive: float = 5.4) -> np.ndarray:
    """Grungy cowbell-saw hit with an aggressive +14 st 18 ms pitch-drop transient punch."""
    body = synth_grungy_cowbell_saw(
        freq=freq, duration=duration, drive=drive, sample_rate=SAMPLE_RATE
    )
    punch_n = min(body.shape[0], max(64, int(round(0.018 * SAMPLE_RATE))))
    t_p = np.arange(punch_n, dtype=np.float64) / float(SAMPLE_RATE)
    # +14 semitone exponential pitch drop settling onto freq over 18 ms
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


def _apply_cutouts(audio: np.ndarray, cutouts_samples: list[tuple[int, int]]) -> np.ndarray:
    """Apply click-free 3 ms micro-faded dead-stop silence cutouts to mono/stereo audio."""
    out = audio.copy()
    n = out.shape[0]
    fade_n = max(16, int(round(0.003 * SAMPLE_RATE)))
    for c0, c1 in cutouts_samples:
        s0 = max(0, int(c0))
        s1 = min(n, int(c1))
        if s1 <= s0:
            continue
        f_in = min(fade_n, s0)
        if f_in > 0:
            ramp_down = np.linspace(1.0, 0.0, f_in, dtype=np.float32)
            if out.ndim == 2:
                out[s0 - f_in : s0] *= ramp_down[:, np.newaxis]
            else:
                out[s0 - f_in : s0] *= ramp_down
        out[s0:s1] = 0.0
        f_out = min(fade_n, n - s1)
        if f_out > 0:
            ramp_up = np.linspace(0.0, 1.0, f_out, dtype=np.float32)
            if out.ndim == 2:
                out[s1 : s1 + f_out] *= ramp_up[:, np.newaxis]
            else:
                out[s1 : s1 + f_out] *= ramp_up
    return out.astype(np.float32)


# ---------------------------------------------------------------------------
# 1. Agro Phonk Drums (PatternChainSequencer + ProbabilityFillGrid + Choke Hats)
# ---------------------------------------------------------------------------


def drums_agro_block(  # pylint: disable=too-many-locals,too-many-statements
    num_bars: int,
    *,
    mode: str = "drop1",
    bar_offset: int = 0,
    seed: int = 8101,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Render aggressive 144 BPM Agro Phonk drums + separate kick/snare sidechain triggers.

    Modes: ``"intro"``, ``"drop1"``, ``"halftime"``, ``"drop2"``, ``"outro"``.
    Returns ``(drums_stereo, kick_trigger_stereo, snare_trigger_stereo)``.
    """
    n_bars = max(1, int(num_bars))
    total = n_bars * SAMPLES_PER_BAR
    m_key = mode.strip().lower()

    kick_drive = 4.9 if m_key == "drop2" else (4.2 if m_key in ("drop1", "outro") else 3.8)
    snare_drive = 3.9 if m_key == "drop2" else 3.3
    kick_main = synth_agro_kick(
        duration=0.28, punch_hz=210.0 if m_key == "drop2" else 196.0, tail_hz=45.0, drive=kick_drive
    )
    kick_ghost = synth_agro_kick(duration=0.20, punch_hz=178.0, tail_hz=48.0, drive=3.1)
    snare_main = synth_agro_snare(duration=0.22, tone_hz=232.0, drive=snare_drive)
    snare_ghost = synth_agro_snare(duration=0.14, tone_hz=252.0, drive=2.6)

    hat_closed_rr = VelocityRoundRobinVoice(
        synth_trap_hihat(duration=0.044, pitch_scale=1.02, open_hat=False, seed=seed + 1),
        layers=4,
        pitch_cents=12.0,
        lpf_min_hz=5800.0,
        lpf_max_hz=16800.0,
        transient_snap=0.30,
        seed=seed + 2,
    )
    hat_open_raw = synth_trap_hihat(duration=0.17, pitch_scale=0.95, open_hat=True, seed=seed + 3)
    hat_roll_rr = VelocityRoundRobinVoice(
        synth_trap_hihat(duration=0.032, pitch_scale=1.18, open_hat=False, seed=seed + 4),
        layers=4,
        pitch_cents=16.0,
        lpf_min_hz=7200.0,
        lpf_max_hz=17500.0,
        transient_snap=0.35,
        seed=seed + 5,
    )
    snare_roll_rr = VelocityRoundRobinVoice(
        snare_ghost,
        layers=4,
        pitch_cents=14.0,
        lpf_min_hz=3600.0,
        lpf_max_hz=14500.0,
        transient_snap=0.28,
        seed=seed + 6,
    )

    # Reusable 1-bar kick & snare StepEvent templates chained via PatternChainSequencer
    kick_patterns: dict[str, list[StepEvent]] = {
        "INTRO_EMPTY": [],
        "A": [
            StepEvent(0, "k_main", velocity=1.00),
            StepEvent(6, "k_main", velocity=0.88),
            StepEvent(10, "k_main", velocity=0.96),
        ],
        "B": [
            StepEvent(0, "k_main", velocity=1.00),
            StepEvent(3, "k_ghost", velocity=0.78),
            StepEvent(6, "k_main", velocity=0.90),
            StepEvent(10, "k_main", velocity=0.98),
            StepEvent(14, "k_ghost", velocity=0.82),
        ],
        "MAX_A": [
            StepEvent(0, "k_main", velocity=1.00),
            StepEvent(3, "k_main", velocity=0.84),
            StepEvent(6, "k_main", velocity=0.92),
            StepEvent(10, "k_main", velocity=1.00),
            StepEvent(13, "k_ghost", velocity=0.80),
        ],
        "HALF": [
            StepEvent(0, "k_main", velocity=0.96),
            StepEvent(10, "k_ghost", velocity=0.76),
        ],
        "FILL": [
            StepEvent(0, "k_main", velocity=1.00),
            StepEvent(6, "k_main", velocity=0.90),
            StepEvent(10, "k_main", velocity=0.94),
            StepEvent(12, "k_ghost", velocity=0.82),
            StepEvent(14, "k_main", velocity=0.95),
        ],
        "HALF_FILL": [
            StepEvent(0, "k_main", velocity=0.95),
            StepEvent(6, "k_ghost", velocity=0.72),
        ],
    }

    snare_patterns: dict[str, list[StepEvent]] = {
        "INTRO_SPARSE": [
            StepEvent(4, "s_main", velocity=0.78, pan=0.04),
            StepEvent(12, "s_main", velocity=0.84, pan=-0.04),
        ],
        "A": [
            StepEvent(4, "s_main", velocity=0.94, pan=0.04),
            StepEvent(12, "s_main", velocity=0.98, pan=-0.04),
        ],
        "B": [
            StepEvent(4, "s_main", velocity=0.95, pan=0.04),
            StepEvent(7, "s_ghost", velocity=0.42, pan=-0.10),
            StepEvent(12, "s_main", velocity=0.98, pan=-0.04),
            StepEvent(15, "s_ghost", velocity=0.46, pan=0.10),
        ],
        "HALF": [
            StepEvent(8, "s_main", velocity=1.00, pan=0.0),
            StepEvent(15, "s_ghost", velocity=0.40, pan=-0.10, prob=0.82),
        ],
        "FILL": [
            StepEvent(4, "s_main", velocity=0.96, pan=0.04),
            StepEvent(11, "s_ghost", velocity=0.58, pan=-0.08),
            StepEvent(12, "s_main", velocity=1.00, pan=0.0),
            StepEvent(14, "s_ghost", velocity=0.72, ratchet=2, pan=0.08),
            StepEvent(15, "s_main", velocity=0.88, ratchet=2, pan=-0.08),
        ],
        "HALF_FILL": [
            StepEvent(8, "s_main", velocity=1.00, pan=0.0),
            StepEvent(12, "s_ghost", velocity=0.68, ratchet=2, pan=-0.06),
            StepEvent(14, "s_main", velocity=0.86, ratchet=2, pan=0.06),
        ],
    }

    if m_key == "intro":
        # Bars 1-4: hats + sparse snaps only (no kick); Bars 5-8: kick slams in!
        k_chain: list[ChainSlot] = [
            ChainSlot("INTRO_EMPTY", repeats=min(4, n_bars), fill_every=0),
            ChainSlot("A", repeats=max(0, n_bars - 4), mutate_on_repeat=True, fill_every=4),
        ]
        k_chain = [c for c in k_chain if c.repeats > 0]
        s_chain: list[ChainSlot] = [
            ChainSlot("INTRO_SPARSE", repeats=min(4, n_bars), fill_every=0),
            ChainSlot("A", repeats=max(0, n_bars - 4), mutate_on_repeat=True, fill_every=4),
        ]
        s_chain = [c for c in s_chain if c.repeats > 0]
    elif m_key == "halftime":
        k_chain = [
            ChainSlot(
                "HALF",
                repeats=n_bars,
                mutate_on_repeat=False,
                fill_every=4,
                fill_pattern_id="HALF_FILL",
            )
        ]
        s_chain = [
            ChainSlot(
                "HALF",
                repeats=n_bars,
                mutate_on_repeat=False,
                fill_every=4,
                fill_pattern_id="HALF_FILL",
            )
        ]
    elif m_key == "drop2":
        k_chain = [
            ChainSlot("MAX_A", repeats=2, mutate_on_repeat=True, mutation_mode="syncopate"),
            ChainSlot("B", repeats=2, mutate_on_repeat=True, mutation_mode="evolve"),
        ] * max(1, (n_bars + 3) // 4)
        s_chain = [
            ChainSlot("B", repeats=n_bars, mutate_on_repeat=True, fill_every=4),
        ]
    elif m_key == "outro":
        k_chain = [ChainSlot("A", repeats=n_bars, mutate_on_repeat=False, fill_every=4)]
        s_chain = [ChainSlot("A", repeats=n_bars, mutate_on_repeat=False, fill_every=4)]
    else:  # "drop1"
        k_chain = [
            ChainSlot("A", repeats=2, mutate_on_repeat=True, mutation_mode="syncopate"),
            ChainSlot("B", repeats=2, mutate_on_repeat=True, mutation_mode="evolve"),
        ] * max(1, (n_bars + 3) // 4)
        s_chain = [
            ChainSlot("A", repeats=2, mutate_on_repeat=False),
            ChainSlot("B", repeats=2, mutate_on_repeat=True, mutation_mode="evolve"),
        ] * max(1, (n_bars + 3) // 4)

    # Trim chain to exact n_bars
    def _trim_chain(slots: list[ChainSlot], target_bars: int) -> list[ChainSlot]:
        trimmed: list[ChainSlot] = []
        rem = target_bars
        for sl in slots:
            if rem <= 0:
                break
            take = min(sl.repeats, rem)
            trimmed.append(
                ChainSlot(
                    pattern_id=sl.pattern_id,
                    repeats=take,
                    mutate_on_repeat=sl.mutate_on_repeat,
                    mutation_mode=sl.mutation_mode,
                    fill_every=sl.fill_every,
                    fill_pattern_id=sl.fill_pattern_id,
                    gain=sl.gain,
                )
            )
            rem -= take
        return trimmed

    k_chain = _trim_chain(k_chain, n_bars)
    s_chain = _trim_chain(s_chain, n_bars)

    def _kick_voice(tag: str, _dur: float, _vel: float) -> np.ndarray:
        return kick_main if tag == "k_main" else kick_ghost

    def _snare_voice(tag: str, _dur: float, vel: float) -> np.ndarray:
        return snare_main if tag == "s_main" else snare_roll_rr.hit(vel)

    chain_seq = PatternChainSequencer(
        SAMPLES_PER_BAR,
        steps_per_bar=16,
        fill_every=4,
        fill_pattern_id="FILL",
        swing=0.51,
        jitter_ms=0.6,
        seed=seed + 10,
        sample_rate=SAMPLE_RATE,
    )
    kick_buf = chain_seq.render_chain(
        k_chain, kick_patterns, voice_fn=_kick_voice, bar_offset=bar_offset
    )
    snare_buf = chain_seq.render_chain(
        s_chain, snare_patterns, voice_fn=_snare_voice, bar_offset=bar_offset
    )

    # Choked 16th-note trap hi-hat pocket (render_choke_group prevents open/closed overlap smear)
    choke_events: list[tuple[int, np.ndarray, float, float]] = []
    for b_idx in range(n_bars):
        b0 = b_idx * SAMPLES_PER_BAR
        for st in range(16):
            pos = b0 + step_to_sample(st, 16)
            is_open = (st in (2, 10)) and (b_idx % 2 == 1) and (m_key != "intro")
            if is_open:
                choke_events.append((pos, hat_open_raw, 0.44, 0.22))
            else:
                vel = 0.58 if st % 4 == 0 else (0.44 if st % 2 == 0 else 0.30)
                if m_key == "drop2":
                    vel *= 1.08
                pan = -0.18 if st % 2 == 0 else 0.18
                choke_events.append((pos, hat_closed_rr.hit(vel), vel, pan))
    hats_choked = render_choke_group(
        choke_events, total_samples=total, choke_fade_ms=3.8, sample_rate=SAMPLE_RATE
    )

    # Conditional Euclidean + accelerating 16th/32nd pressure ramps via ProbabilityFillGrid
    fill_bars_local = [
        bar_offset + b_idx
        for b_idx in range(n_bars)
        if ((b_idx + 1) % 4 == 0) or (m_key == "halftime" and b_idx >= n_bars - 2)
    ]
    fill_grid = ProbabilityFillGrid(
        SAMPLES_PER_BAR,
        steps_per_bar=16,
        swing=0.51,
        jitter_ms=0.8,
        seed=seed + 25,
        sample_rate=SAMPLE_RATE,
    )
    pressure_rolls = fill_grid.render_pressure_fill(
        n_bars,
        hat_voice=lambda _dur, v: hat_roll_rr.hit(v),
        snare_voice=lambda _dur, v: snare_roll_rr.hit(v),
        fill_bars=fill_bars_local,
        hat_pulses=11 if m_key != "intro" else 9,
        snare_pulses=5,
        ramp_beats=2.0 if m_key == "halftime" else 1.5,
        bar_offset=bar_offset,
    )

    # Combine kit elements & glue with transient_shaper + parallel_drum_glue
    kit = (
        kick_buf * np.float32(0.98)
        + snare_buf * np.float32(0.94)
        + hats_choked * np.float32(0.76)
        + pressure_rolls * np.float32(0.46 if m_key != "halftime" else 0.62)
    )
    kit = transient_shaper(kit, attack_boost=0.40, sustain_cut=0.22, sample_rate=SAMPLE_RATE)
    kit = parallel_drum_glue(
        kit, threshold_db=-16.5, ratio=5.0, wet=0.38, release_ms=58.0, sample_rate=SAMPLE_RATE
    )
    kit = (soft_clip(kit, drive=1.42) * np.float32(0.92)).astype(np.float32)

    return kit, kick_buf.astype(np.float32), snare_buf.astype(np.float32)


# ---------------------------------------------------------------------------
# 2. Industrial Percussion (Atabaque 92/138 Hz + Euclidean Anvil/Rim Clanks)
# ---------------------------------------------------------------------------


def perc_industrial_loop(  # pylint: disable=too-many-locals
    num_bars: int,
    *,
    intense: bool = False,
    seed: int = 8201,
) -> np.ndarray:
    """Metallic atabaque toms (92/138 Hz) + Euclidean rim/anvil clanks for forward drive."""
    n_bars = max(1, int(num_bars))
    tom_lo = synth_atabaque_tom(pitch_hz=92.0, duration=0.22, drive=2.2, seed=seed + 1)
    tom_hi = synth_atabaque_tom(pitch_hz=138.0, duration=0.18, drive=2.4, seed=seed + 2)
    rim_raw = synth_snare_rim(duration=0.14, tone_freq=265.0, rim_freq=1140.0, seed=seed + 3)
    anvil_hi = synth_8bit_click(pitch_hz=1680.0, duration=0.055, bits=6, decimate=2)
    anvil_lo = synth_8bit_click(pitch_hz=1180.0, duration=0.062, bits=6, decimate=2)

    rim_rr = VelocityRoundRobinVoice(rim_raw, layers=4, pitch_cents=14.0, seed=seed + 4)
    anvil_rr = VelocityRoundRobinVoice(
        (anvil_hi * 0.65 + anvil_lo[: anvil_hi.shape[0]] * 0.45).astype(np.float32),
        layers=4,
        pitch_cents=18.0,
        seed=seed + 5,
    )

    events: list[StepEvent] = []
    # Driving 92/138 Hz industrial atabaque syncopation
    for st, tag, vel, pan in (
        (0, "tom_lo", 0.92, -0.12),
        (3, "tom_hi", 0.86, 0.20),
        (6, "tom_lo", 0.82, -0.18),
        (10, "tom_hi", 0.90, 0.22),
        (14, "tom_lo", 0.85, -0.14),
    ):
        events.append(StepEvent(st, tag, velocity=vel, prob=0.95, pan=pan))

    # Euclidean rim/anvil clanks: E(5,16) + E(7,16) alternating by bar
    events.extend(
        euclidean_pattern(
            5,
            16,
            rotation=1,
            note_or_fn="rim",
            velocity=0.66 if not intense else 0.78,
            accent_first=1.12,
            prob=0.92,
            pan=-0.26,
            condition="1:2",
        )
    )
    events.extend(
        euclidean_pattern(
            7 if intense else 5,
            16,
            rotation=3,
            note_or_fn="anvil",
            velocity=0.60 if not intense else 0.74,
            accent_first=1.15,
            prob=0.88,
            pan=0.28,
            condition="2:2",
        )
    )

    def _dispatch(tag: str, _dur: float, vel: float) -> np.ndarray:
        if tag == "tom_lo":
            return tom_lo
        if tag == "tom_hi":
            return tom_hi
        if tag == "rim":
            return rim_rr.hit(vel)
        return anvil_rr.hit(vel)

    buf = render_step_sequence(
        events,
        SAMPLES_PER_BAR,
        bars=n_bars,
        steps_per_bar=16,
        swing=0.51,
        jitter_ms=0.9,
        voice_fn=_dispatch,
        seed=seed + 11,
        sample_rate=SAMPLE_RATE,
    )
    # Metallic sheen bandpass + highpass so industrial perc sits cleanly above mono sub
    buf = highpass_filter(buf, cutoff_hz=125.0, order=2, sample_rate=SAMPLE_RATE)
    ring = bandpass_filter(buf, low_hz=900.0, high_hz=4400.0, order=2, sample_rate=SAMPLE_RATE)
    out = soft_clip(buf + ring * np.float32(0.32), drive=1.55)
    return (out * np.float32(0.84)).astype(np.float32)


# ---------------------------------------------------------------------------
# 3 & 4. Strictly Mono < 115 Hz Sub-Bass + Saturated 120-700 Hz Reese/Chop Mid
# ---------------------------------------------------------------------------


def build_bass_cutouts_for_section(
    start_bar_1based: int,
    num_bars: int,
) -> list[tuple[int, int]]:
    """Generate surgical 175-235 ms dead-stop cutouts right before downbeats/snare slams."""
    cutouts: list[tuple[int, int]] = []
    for rel_b in range(1, num_bars, 2):
        # Cut right before downbeat of the following bar or beat 4 slam
        dur_ms = 230.0 if (rel_b % 4 == 3) else 185.0
        impact_bar_0 = (start_bar_1based - 1) + rel_b + 1
        impact_samp = impact_bar_0 * SAMPLES_PER_BAR
        dur_samp = int(round((dur_ms / 1000.0) * SAMPLE_RATE))
        cutouts.append((max(0, impact_samp - dur_samp), impact_samp))
    return cutouts


def render_sub_and_reese_block(  # pylint: disable=too-many-locals
    num_bars: int,
    *,
    drive: float = 4.9,
    climax: bool = False,
    section_start_bar: int = 9,
    seed: int = 8301,
) -> tuple[np.ndarray, np.ndarray, list[tuple[int, int]]]:
    """Render matched mono ``sub_bass`` (<115 Hz) and stereo ``reese_mid`` (120-700 Hz).

    Returns ``(sub_stereo_mono, reese_mid_stereo, local_cutouts)``.
    """
    n_bars = max(1, int(num_bars))
    total = n_bars * SAMPLES_PER_BAR

    # 4-bar D Phrygian bass cycle: D1 -> Eb1 -> C1 -> A0/Eb1 slam
    cycle_notes: list[tuple[int, float, float, str]] = [
        (0, 0.0, 3.5, "D1"),
        (0, 3.5, 0.5, "F1"),
        (1, 0.0, 3.0, "Eb1"),
        (1, 3.0, 1.0, "D1"),
        (2, 0.0, 3.5, "C1"),
        (2, 3.5, 0.5, "Eb1"),
        (3, 0.0, 2.5, "A1" if climax else "D1"),
        (3, 2.5, 1.5, "Eb1"),
    ]

    # Local surgical 175-235 ms cutouts ending on downbeats
    global_cuts = build_bass_cutouts_for_section(section_start_bar, n_bars)
    sec_s0 = (section_start_bar - 1) * SAMPLES_PER_BAR
    local_cuts = [
        (max(0, c0 - sec_s0), min(total, c1 - sec_s0))
        for c0, c1 in global_cuts
        if c1 > sec_s0 and c0 < sec_s0 + total
    ]

    # 1) Strictly mono < 115 Hz sub_bass with 105 Hz / 20 ms pitch-drop punch
    sub_mono = np.zeros(total, dtype=np.float32)
    reese_events: list[tuple[int, int, float]] = []
    for rep in range((n_bars + 3) // 4):
        base_b = rep * 4
        for b_off, beat_s, dur_b, note_name in cycle_notes:
            abs_b = base_b + b_off
            if abs_b >= n_bars:
                continue
            s0 = abs_b * SAMPLES_PER_BAR + int(round(beat_s * SAMPLES_PER_BEAT))
            s1 = min(total, s0 + int(round(dur_b * SAMPLES_PER_BEAT)))
            if s1 <= s0:
                continue
            freq = freq_of(note_name)
            dur_s = (s1 - s0) / float(SAMPLE_RATE)
            sub_hit = synth_sub_bass(
                freq=freq,
                duration=dur_s,
                attack_s=0.004,
                punch_start_hz=105.0,
                punch_ms=20.0,
                sample_rate=SAMPLE_RATE,
            )
            copy_n = min(s1 - s0, sub_hit.shape[0])
            sub_mono[s0 : s0 + copy_n] += sub_hit[:copy_n]
            reese_events.append((s0, s1, freq))

    # Strict mono < 115 Hz lowpass + identical L/R channels
    sub_mono = lowpass_filter(sub_mono, cutoff_hz=112.0, order=4, sample_rate=SAMPLE_RATE)
    sub_mono = _apply_cutouts(sub_mono, local_cuts)
    sub_stereo = np.column_stack((sub_mono, sub_mono)).astype(np.float32)

    # 2) Heavily saturated 120-700 Hz Reese + ChopBassSequencer snarls
    reese_raw = synth_agro_reese_bass(
        reese_events,
        total_samples=total,
        cutouts_samples=local_cuts,
        drive=min(5.8, float(drive)),
        glide_ms=26.0,
        sample_rate=SAMPLE_RATE,
    )
    reese_band = highpass_filter(reese_raw, cutoff_hz=122.0, order=3, sample_rate=SAMPLE_RATE)
    reese_band = lowpass_filter(reese_band, cutoff_hz=700.0, order=3, sample_rate=SAMPLE_RATE)

    # Layer surgical ChopBassSequencer snarls for razor-sharp mid growl bite
    chop_seq = ChopBassSequencer(
        SAMPLES_PER_BAR,
        steps_per_bar=16,
        default_gate_gap_ms=24.0,
        sub_cutoff_hz=114.0,
        mid_hp_hz=128.0,
        mid_lp_hz=690.0,
        base_drive=min(5.6, float(drive) * 0.92),
        detune_cents=10.5,
        seed=seed + 7,
        sample_rate=SAMPLE_RATE,
    )
    chop_notes = (
        ChopBassNote(0.0, "D2", duration_steps=3.0, velocity=1.0, pitch_snarl_st=1.0),
        ChopBassNote(6.0, "F2", duration_steps=2.0, velocity=0.90, pitch_snarl_st=0.0),
        ChopBassNote(10.0, "Eb2", duration_steps=3.0, velocity=0.96, pitch_snarl_st=-1.0),
        ChopBassNote(14.0, "D2", duration_steps=1.5, velocity=0.88, pitch_snarl_st=1.0),
    )
    chop_1bar = chop_seq.render_mid_growl(chop_notes, bars=1)
    chop_full = np.tile(chop_1bar, (n_bars, 1))[:total]
    chop_full = _apply_cutouts(chop_full, local_cuts)

    reese_mid = soft_clip(
        reese_band * np.float32(0.86) + chop_full * np.float32(0.42),
        drive=1.65 if climax else 1.42,
    )
    reese_mid = highpass_filter(reese_mid, cutoff_hz=120.0, order=3, sample_rate=SAMPLE_RATE)
    reese_mid = lowpass_filter(reese_mid, cutoff_hz=720.0, order=3, sample_rate=SAMPLE_RATE)
    return sub_stereo, reese_mid.astype(np.float32), local_cuts


# ---------------------------------------------------------------------------
# 5. Cowbell + Portamento + Glitch Call-and-Response Lead (D Phrygian)
# ---------------------------------------------------------------------------


def cowbell_lead_loop(  # pylint: disable=too-many-locals
    num_bars: int,
    *,
    drive: float = 5.4,
    octave_double: bool = False,
    phaser_warp: bool = False,
    seed: int = 8401,
) -> np.ndarray:
    """Menacing syncopated D Phrygian cowbell-saw + portamento + glitch call-and-response."""
    n_bars = max(1, int(num_bars))
    total = n_bars * SAMPLES_PER_BAR
    harmony = build_harmony_track(max(4, n_bars))

    # Voice A (Call): Aggressive syncopated D Phrygian cowbell hook + octave/tritone slides
    call_buf = make_stereo_buffer(total)
    # 2-bar high-energy cowbell call motif locked to Dm -> Ebmaj7 -> Cm7 -> A7sus4(b9)
    cowbell_steps: tuple[tuple[int, str, float, float], ...] = (
        (0, "D5", 1.5, 1.00),
        (3, "Eb5", 1.0, 0.94),
        (6, "F5", 1.5, 0.96),
        (10, "A5", 1.5, 1.00),
        (13, "Eb5", 1.5, 0.92),
        (16, "D5", 1.5, 1.00),
        (19, "G5", 1.0, 0.94),
        (22, "Ab5", 1.5, 0.98),  # Menacing tritone tension!
        (26, "F5", 1.5, 0.95),
        (29, "Eb5", 1.5, 0.92),
    )

    porta_events: list[tuple[int, int, float, float]] = []
    for rep in range((n_bars + 1) // 2):
        base_b = rep * 2
        for st, n_name, dur_st, vel in cowbell_steps:
            abs_st = base_b * 16 + st
            bar_idx = abs_st // 16
            if bar_idx >= n_bars:
                continue
            s0 = bar_idx * SAMPLES_PER_BAR + step_to_sample(abs_st % 16, 16)
            dur_s = (dur_st * SAMPLES_PER_BAR) / float(16 * SAMPLE_RATE)
            # Snap non-tritone tones to HarmonyTrack for clean harmonic cohesion
            midi_val = note_to_midi(n_name)
            if not n_name.startswith("Ab"):
                midi_val = harmony.snap_to_harmony(midi_val, bar=(bar_idx % 4) + 1)
            hz = 440.0 * (2.0 ** ((midi_val - 69.0) / 12.0))
            hit = _punch_cowbell_hit(hz, duration=max(0.09, dur_s), drive=min(5.8, drive))
            pan = -0.14 if (st % 2 == 0) else 0.14
            mix_into(call_buf, hit, s0, gain=vel * 0.78, pan=pan)
            if octave_double:
                hi_hit = _punch_cowbell_hit(
                    hz * 2.0, duration=max(0.08, dur_s * 0.85), drive=min(5.8, drive)
                )
                mix_into(call_buf, hi_hit, s0, gain=vel * 0.34, pan=-pan)

        # Expressive buzzy portamento octave/tritone slides reinforcing the call
        for b_off, b_start, b_dur, n_slide, gain_s in (
            (0, 0.0, 1.5, "D4", 0.78),
            (0, 1.5, 1.5, "Ab4", 0.86),
            (0, 3.0, 1.0, "D5", 0.90),
            (1, 0.0, 2.0, "Eb4", 0.80),
            (1, 2.0, 1.5, "A4", 0.88),
        ):
            abs_b = base_b + b_off
            if abs_b >= n_bars:
                continue
            p0 = abs_b * SAMPLES_PER_BAR + int(round(b_start * SAMPLES_PER_BEAT))
            p1 = min(total, p0 + int(round(b_dur * SAMPLES_PER_BEAT)))
            if p1 > p0:
                porta_events.append((p0, p1, freq_of(n_slide), gain_s))

    porta_buf = synth_buzzy_portamento(
        porta_events, total_samples=total, glide_ms=72.0, drive=3.2, sample_rate=SAMPLE_RATE
    )
    call_buf = call_buf + porta_buf * np.float32(0.46 if octave_double else 0.36)

    # Voice B (Response): High-voltage synth_beepy_glitch_lead answering chirps
    resp_buf = make_stereo_buffer(total)
    glitch_steps: tuple[tuple[int, str, float, float], ...] = (
        (0, "D6", 7.0, 0.85),
        (3, "Eb6", 12.0, 0.90),
        (6, "F6", 5.0, 0.84),
        (10, "A5", 12.0, 0.92),
        (13, "Eb6", 7.0, 0.88),
    )
    for b_idx in range(n_bars):
        b0 = b_idx * SAMPLES_PER_BAR
        for st, g_note, g_shift, vel in glitch_steps:
            pos = b0 + step_to_sample(st, 16)
            chirp = synth_beepy_glitch_lead(
                freq=freq_of(g_note),
                duration=0.14,
                glitch_semitones=g_shift,
                glitch_at=0.38,
                sample_rate=SAMPLE_RATE,
            )
            pan = 0.28 if (st % 2 == 0) else -0.28
            mix_into(resp_buf, chirp, pos, gain=vel * 0.52, pan=pan)
    resp_buf = ping_pong_delay(
        resp_buf,
        delay_samples=max(1, (SAMPLES_PER_BEAT * 3) // 4),
        feedback=0.32,
        mix=0.28,
        damp_hz=4200.0,
        sample_rate=SAMPLE_RATE,
    )

    # Alternate Call (cowbell + portamento) and Response (glitch chirps) via CallResponseSequencer
    cr_seq = CallResponseSequencer(
        SAMPLES_PER_BAR,
        call_beats=5.5,
        rest_after_call_beats=0.5,
        response_beats=1.75,
        rest_after_response_beats=0.25,
        crossfade_ms=5.0,
        sample_rate=SAMPLE_RATE,
    )
    _, _, combined = cr_seq.render_alternation(call_buf, resp_buf, n_bars)
    # Keep a subtle cowbell presence during response bars so the main hook never vanishes
    combined = combined + call_buf * np.float32(0.32)

    # Exaggerated phaser/formant comb-flange warp when enabled
    if phaser_warp:
        phased = stereo_chorus_phaser(
            combined,
            rate_hz=0.95,
            depth_ms=5.6,
            base_delay_ms=5.2,
            mix=0.62,
            sample_rate=SAMPLE_RATE,
        )
        warped = formant_filter_morph(
            phased,
            start_state="dark",
            end_state="metal",
            q_factor=4.8,
            mix=0.45,
            curve="cosine",
            sample_rate=SAMPLE_RATE,
        )
        combined = combined * np.float32(0.45) + warped * np.float32(0.68)

    combined = highpass_filter(combined, cutoff_hz=210.0, order=2, sample_rate=SAMPLE_RATE)
    # Deterministic micro-seed check (keeps signature clean & deterministic)
    _ = seed
    return (soft_clip(combined, drive=1.45) * np.float32(0.84)).astype(np.float32)


# ---------------------------------------------------------------------------
# 6. Dark Choir / Brass Chop Synth (+4 st Resampled Chorus Hook + Drone Bed)
# ---------------------------------------------------------------------------


def dark_choir_synth_loop(  # pylint: disable=too-many-locals
    num_bars: int,
    *,
    include_chorus_hook: bool = False,
    formant_sweep: bool = True,
    seed: int = 8501,
) -> np.ndarray:
    """Brooding D Phrygian dark drone bed + resampled +4 st brass/choir chop hooks."""
    n_bars = max(1, int(num_bars))
    total = n_bars * SAMPLES_PER_BAR
    buf = make_stereo_buffer(total)

    # 1) Brooding synth_dark_drone_pad bed locked to Dm -> Ebmaj7 -> Cm7 -> A7sus4(b9)
    bar_dur_s = SAMPLES_PER_BAR / float(SAMPLE_RATE)
    for b_idx in range(n_bars):
        _, tones = CHORD_PROGRESSION[b_idx % len(CHORD_PROGRESSION)]
        chord_hz = [freq_of(t) for t in tones]
        pad = synth_dark_drone_pad(
            chord_hz,
            duration=bar_dur_s * 1.03,
            start_cutoff_hz=340.0 if not include_chorus_hook else 520.0,
            end_cutoff_hz=920.0 if not include_chorus_hook else 1650.0,
            sample_rate=SAMPLE_RATE,
        )
        mix_into(buf, pad, b_idx * SAMPLES_PER_BAR, gain=0.42, pan=0.0)

    # 2) Aggressive resampled brass/choir chop stabs (+4 st pitch-up / time-compressed)
    chop_buf = make_stereo_buffer(total)
    if include_chorus_hook:
        # High-energy +4 st resampled chorus hook phrase repeating across 4 bars
        hook_notes = (
            (0, "D4", 0.34, 1.00, -0.20),
            (3, "F4", 0.28, 0.94, 0.20),
            (6, "Eb4", 0.32, 0.96, -0.18),
            (10, "A4", 0.38, 1.00, 0.22),
            (14, "G4", 0.28, 0.92, 0.0),
        )
        for b_idx in range(n_bars):
            b0 = b_idx * SAMPLES_PER_BAR
            for st, n_name, dur_s, vel, pan in hook_notes:
                raw_voice = synth_chorus_chop_voice(
                    freq_of(n_name), duration=dur_s, sample_rate=SAMPLE_RATE
                )
                pitched = resample_pitch_time_compress(
                    raw_voice, speed_factor=CHORUS_SPEED_FACTOR, sample_rate=SAMPLE_RATE
                )
                mix_into(chop_buf, pitched, b0 + step_to_sample(st, 16), gain=vel * 0.78, pan=pan)
    else:
        # Punctuating dark choir/brass chord stabs on strong beats
        for b_idx in range(n_bars):
            b0 = b_idx * SAMPLES_PER_BAR
            _, tones = CHORD_PROGRESSION[b_idx % len(CHORD_PROGRESSION)]
            for st, tone_idx, vel in ((0, 0, 0.74), (6, 2, 0.60), (12, 3, 0.68)):
                raw_voice = synth_chorus_chop_voice(
                    freq_of(tones[tone_idx % len(tones)]), duration=0.24, sample_rate=SAMPLE_RATE
                )
                pitched = resample_pitch_time_compress(
                    raw_voice, speed_factor=CHORUS_SPEED_FACTOR, sample_rate=SAMPLE_RATE
                )
                pan = -0.22 if (st == 6) else 0.22
                mix_into(chop_buf, pitched, b0 + step_to_sample(st, 16), gain=vel * 0.56, pan=pan)

    if formant_sweep:
        chop_buf = formant_filter_morph(
            chop_buf,
            start_state="oo",
            end_state="eh",
            q_factor=4.4,
            mix=0.58,
            curve="cosine",
            sample_rate=SAMPLE_RATE,
        )
        chop_buf = stereo_chorus_phaser(
            chop_buf,
            rate_hz=0.65,
            depth_ms=4.6,
            base_delay_ms=6.4,
            mix=0.48,
            sample_rate=SAMPLE_RATE,
        )

    out = buf + chop_buf
    out = highpass_filter(out, cutoff_hz=180.0, order=2, sample_rate=SAMPLE_RATE)
    _ = seed
    return (soft_clip(out, drive=1.35) * np.float32(0.84)).astype(np.float32)


__all__ = [
    "build_bass_cutouts_for_section",
    "cowbell_lead_loop",
    "dark_choir_synth_loop",
    "drums_agro_block",
    "perc_industrial_loop",
    "render_sub_and_reese_block",
]
