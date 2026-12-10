# SPDX-License-Identifier: CC-BY-SA-4.0
# Copyright 2026 Dustin Massop
"""Thunder Surge v2 patterns: steady anchor drums, spacious perc, carrying melody & cowbell."""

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
    morphing_synth_voice,
    ping_pong_delay,
    resample_pitch_time_compress,
    soft_clip,
    stereo_chorus_phaser,
    stereo_width_sculpt,
    synth_8bit_click,
    synth_agro_kick,
    synth_agro_reese_bass,
    synth_agro_snare,
    synth_atabaque_tom,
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
    freq_of,
    step_to_sample,
)

# ---------------------------------------------------------------------------
# Declarative D Phrygian Carrying Lead Melody (Call & Answer Phrases)
# ---------------------------------------------------------------------------

# 8-note D Phrygian Call: D4 - Eb4 - G4 - Ab4 - G4 - Eb4 - D4 - C4
# Spans Beats 0.0 -> 5.5 of each 2-bar half-phrase (leaving Beats 5.75 -> 7.75 open for cowbell)
CARRYING_MELODY_CALL: tuple[tuple[float, float, str, float], ...] = (
    (0.00, 0.75, "D4", 0.96),
    (0.75, 0.75, "Eb4", 0.92),
    (1.50, 0.75, "G4", 0.98),
    (2.25, 0.75, "Ab4", 1.00),
    (3.00, 0.65, "G4", 0.94),
    (3.65, 0.60, "Eb4", 0.90),
    (4.25, 0.60, "D4", 0.92),
    (4.85, 0.65, "C4", 0.88),
)

# 8-note D Phrygian Answer: D4 - F4 - G4 - Bb4 - A4 - G4 - Eb4 - D4
CARRYING_MELODY_ANSWER: tuple[tuple[float, float, str, float], ...] = (
    (0.00, 0.75, "D4", 0.96),
    (0.75, 0.75, "F4", 0.94),
    (1.50, 0.75, "G4", 0.98),
    (2.25, 0.75, "Bb4", 1.00),
    (3.00, 0.65, "A4", 0.96),
    (3.65, 0.60, "G4", 0.92),
    (4.25, 0.60, "Eb4", 0.90),
    (4.85, 0.65, "D4", 0.95),
)

# Sparse cowbell rhythmic counter-stabs sitting strictly inside the 2-beat open pockets
# (offset_beats within 2-bar 8-beat phrase, dur_steps, note_name, vel)
COWBELL_COUNTER_STABS: tuple[tuple[float, float, str, float], ...] = (
    (6.00, 1.25, "D5", 0.94),
    (6.75, 1.00, "Eb5", 0.88),
    (7.25, 1.00, "A4", 0.90),
)


# ---------------------------------------------------------------------------
# Internal Helpers
# ---------------------------------------------------------------------------


def _punch_cowbell_hit(freq: float, duration: float, drive: float = 5.0) -> np.ndarray:
    """Grungy cowbell-saw hit with an aggressive +14 st 18 ms pitch-drop transient punch."""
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
    punch_wave = soft_clip(punch_wave.astype(np.float32), drive=min(5.6, drive)) * np.float32(0.38)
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
# 1. Steadier Agro Phonk Drums (Firm 1 & 3 Kicks, Crisp 2 & 4 Snare, Turnaround Rolls Only)
# ---------------------------------------------------------------------------


def drums_agro_block(  # pylint: disable=too-many-locals,too-many-statements
    num_bars: int,
    *,
    mode: str = "drop1",
    bar_offset: int = 0,
    seed: int = 8101,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Render steady, heavy 144 BPM Agro Phonk drums with clear negative space.

    - Firm kicks anchor Beats 1 & 3 (steps 0 & 8), with at most one disciplined pickup on
      the '&' of 2 (step 6) or '&' of 4 (step 14) on alternate bars.
    - Crisp snare cracks strictly on Beats 2 & 4 (steps 4 & 12), or Beat 3 (step 8) in half-time.
    - 32nd-note ``ProbabilityFillGrid`` hat/snare pressure rolls fire strictly across the final
      2 beats of 4-bar / 8-bar turnaround bars (zero chatter on non-turnaround bars).

    Returns ``(drums_stereo, kick_trigger_stereo, snare_trigger_stereo)``.
    """
    n_bars = max(1, int(num_bars))
    total = n_bars * SAMPLES_PER_BAR
    m_key = mode.strip().lower()

    kick_drive = 4.4 if m_key == "drop2" else (3.9 if m_key in ("drop1", "outro") else 3.6)
    snare_drive = 3.5 if m_key == "drop2" else 3.1
    kick_main = synth_agro_kick(
        duration=0.27, punch_hz=205.0 if m_key == "drop2" else 192.0, tail_hz=45.0, drive=kick_drive
    )
    kick_pickup = synth_agro_kick(duration=0.19, punch_hz=174.0, tail_hz=48.0, drive=2.9)
    snare_main = synth_agro_snare(duration=0.21, tone_hz=232.0, drive=snare_drive)
    snare_ghost = synth_agro_snare(duration=0.13, tone_hz=252.0, drive=2.4)

    hat_closed_rr = VelocityRoundRobinVoice(
        synth_trap_hihat(duration=0.040, pitch_scale=1.02, open_hat=False, seed=seed + 1),
        layers=4,
        pitch_cents=10.0,
        lpf_min_hz=6000.0,
        lpf_max_hz=16400.0,
        transient_snap=0.28,
        seed=seed + 2,
    )
    hat_open_raw = synth_trap_hihat(duration=0.15, pitch_scale=0.96, open_hat=True, seed=seed + 3)
    hat_roll_rr = VelocityRoundRobinVoice(
        synth_trap_hihat(duration=0.030, pitch_scale=1.16, open_hat=False, seed=seed + 4),
        layers=4,
        pitch_cents=14.0,
        lpf_min_hz=7200.0,
        lpf_max_hz=17400.0,
        transient_snap=0.34,
        seed=seed + 5,
    )
    snare_roll_rr = VelocityRoundRobinVoice(
        snare_ghost,
        layers=4,
        pitch_cents=12.0,
        lpf_min_hz=3600.0,
        lpf_max_hz=14000.0,
        transient_snap=0.26,
        seed=seed + 6,
    )

    # Rock-solid 1-bar kick anchor patterns (Beats 1 & 3 + at most 1 pickup on alternate bars)
    kick_patterns: dict[str, list[StepEvent]] = {
        "INTRO_EMPTY": [],
        "A": [
            StepEvent(0, "k_main", velocity=1.00),
            StepEvent(8, "k_main", velocity=0.96),
        ],
        "B_2AND": [
            StepEvent(0, "k_main", velocity=1.00),
            StepEvent(6, "k_pickup", velocity=0.78),
            StepEvent(8, "k_main", velocity=0.96),
        ],
        "B_4AND": [
            StepEvent(0, "k_main", velocity=1.00),
            StepEvent(8, "k_main", velocity=0.96),
            StepEvent(14, "k_pickup", velocity=0.80),
        ],
        "HALF": [
            StepEvent(0, "k_main", velocity=0.98),
        ],
        "HALF_ALT": [
            StepEvent(0, "k_main", velocity=0.98),
            StepEvent(14, "k_pickup", velocity=0.72),
        ],
        "FILL": [
            StepEvent(0, "k_main", velocity=1.00),
            StepEvent(8, "k_main", velocity=0.96),
            StepEvent(14, "k_pickup", velocity=0.86),
        ],
    }

    # Unmistakable Beats 2 & 4 snare anchor (or Beat 3 in half-time)
    snare_patterns: dict[str, list[StepEvent]] = {
        "INTRO_SPARSE": [
            StepEvent(4, "s_main", velocity=0.76, pan=0.03),
            StepEvent(12, "s_main", velocity=0.82, pan=-0.03),
        ],
        "A": [
            StepEvent(4, "s_main", velocity=0.95, pan=0.03),
            StepEvent(12, "s_main", velocity=0.98, pan=-0.03),
        ],
        "HALF": [
            StepEvent(8, "s_main", velocity=1.00, pan=0.0),
        ],
        "FILL": [
            StepEvent(4, "s_main", velocity=0.96, pan=0.03),
            StepEvent(12, "s_main", velocity=1.00, pan=0.0),
            StepEvent(15, "s_ghost", velocity=0.76, pan=0.06),
        ],
        "HALF_FILL": [
            StepEvent(8, "s_main", velocity=1.00, pan=0.0),
            StepEvent(14, "s_ghost", velocity=0.74, ratchet=2, pan=0.05),
        ],
    }

    if m_key == "intro":
        k_chain: list[ChainSlot] = [
            ChainSlot("INTRO_EMPTY", repeats=min(4, n_bars), fill_every=0),
            ChainSlot("A", repeats=1, fill_every=0),
            ChainSlot("B_4AND", repeats=1, fill_every=0),
            ChainSlot("A", repeats=1, fill_every=0),
            ChainSlot("FILL", repeats=1, fill_every=0),
        ]
        s_chain: list[ChainSlot] = [
            ChainSlot("INTRO_SPARSE", repeats=min(4, n_bars), fill_every=0),
            ChainSlot("A", repeats=max(0, n_bars - 4), fill_every=4),
        ]
    elif m_key == "halftime":
        k_chain = [
            ChainSlot("HALF", repeats=1, fill_every=0),
            ChainSlot("HALF_ALT", repeats=1, fill_every=0),
        ] * max(1, (n_bars + 1) // 2)
        s_chain = [
            ChainSlot("HALF", repeats=n_bars, fill_every=4, fill_pattern_id="HALF_FILL"),
        ]
    elif m_key == "outro":
        k_chain = [
            ChainSlot("A", repeats=1, fill_every=0),
            ChainSlot("B_4AND", repeats=1, fill_every=0),
        ] * max(1, (n_bars + 1) // 2)
        s_chain = [ChainSlot("A", repeats=n_bars, fill_every=4)]
    else:  # "drop1" or "drop2": steady 4-bar cycle A -> B_2AND -> A -> B_4AND (or FILL on 4th)
        k_chain = [
            ChainSlot("A", repeats=1, fill_every=4),
            ChainSlot("B_2AND", repeats=1, fill_every=4),
            ChainSlot("A", repeats=1, fill_every=4),
            ChainSlot("B_4AND", repeats=1, fill_every=4),
        ] * max(1, (n_bars + 3) // 4)
        s_chain = [
            ChainSlot("A", repeats=n_bars, fill_every=4, fill_pattern_id="FILL"),
        ]

    def _trim_chain(slots: list[ChainSlot], target_bars: int) -> list[ChainSlot]:
        trimmed: list[ChainSlot] = []
        rem = target_bars
        for sl in slots:
            if rem <= 0:
                break
            take = min(sl.repeats, rem)
            if take <= 0:
                continue
            trimmed.append(
                ChainSlot(
                    pattern_id=sl.pattern_id,
                    repeats=take,
                    mutate_on_repeat=False,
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
        return kick_main if tag == "k_main" else kick_pickup

    def _snare_voice(tag: str, _dur: float, vel: float) -> np.ndarray:
        return snare_main if tag == "s_main" else snare_roll_rr.hit(vel)

    chain_seq = PatternChainSequencer(
        SAMPLES_PER_BAR,
        steps_per_bar=16,
        fill_every=4,
        fill_pattern_id="FILL",
        swing=0.50,
        jitter_ms=0.4,
        seed=seed + 10,
        sample_rate=SAMPLE_RATE,
    )
    kick_buf = chain_seq.render_chain(
        k_chain, kick_patterns, voice_fn=_kick_voice, bar_offset=bar_offset
    )
    snare_buf = chain_seq.render_chain(
        s_chain, snare_patterns, voice_fn=_snare_voice, bar_offset=bar_offset
    )

    # Clean spacious 8th-note closed trap hi-hats (choked) carving clear 16th-note negative space
    choke_events: list[tuple[int, np.ndarray, float, float]] = []
    for b_idx in range(n_bars):
        b0 = b_idx * SAMPLES_PER_BAR
        for st in range(0, 16, 2):  # Crisp steady 8th-note pocket (zero 16th-note clutter!)
            pos = b0 + step_to_sample(st, 16)
            is_open = (st == 10) and (b_idx % 2 == 1) and (m_key not in ("intro", "halftime"))
            if is_open:
                choke_events.append((pos, hat_open_raw, 0.36, 0.20))
            else:
                vel = 0.52 if st % 4 == 0 else 0.34
                if m_key == "drop2":
                    vel *= 1.06
                pan = -0.15 if (st % 4 == 0) else 0.15
                choke_events.append((pos, hat_closed_rr.hit(vel), vel, pan))
    hats_choked = render_choke_group(
        choke_events, total_samples=total, choke_fade_ms=3.8, sample_rate=SAMPLE_RATE
    )

    # Strictly reserve 32nd-note ProbabilityFillGrid pressure rolls for final 2 beats of
    # 4-bar / 8-bar turnarounds ONLY (zero roll chatter on non-turnaround bars)
    turnaround_fill_bars = [
        bar_offset + b_idx
        for b_idx in range(n_bars)
        if ((bar_offset + b_idx + 1) % 4 == 0)
    ]
    fill_grid = ProbabilityFillGrid(
        SAMPLES_PER_BAR,
        steps_per_bar=16,
        swing=0.50,
        jitter_ms=0.5,
        seed=seed + 25,
        sample_rate=SAMPLE_RATE,
    )
    ramp_events: list[StepEvent] = []
    ramp_events.extend(
        fill_grid.build_pressure_ramp_events(
            ramp_beats=2.0,
            note_or_fn="hat",
            condition="fill",
            vel_start=0.38,
            vel_end=0.90,
            prob_start=0.90,
            prob_end=1.0,
            pan_start=-0.26,
            pan_end=0.26,
            max_ratchet=2,
        )
    )
    if m_key in ("halftime", "drop2"):
        ramp_events.extend(
            fill_grid.build_pressure_ramp_events(
                ramp_beats=1.0,
                note_or_fn="snare",
                condition="fill",
                vel_start=0.40,
                vel_end=0.88,
                prob_start=0.92,
                prob_end=1.0,
                pan_start=0.05,
                pan_end=-0.05,
                max_ratchet=2,
            )
        )

    def _ramp_voice(tag: str, _dur: float, vel: float) -> np.ndarray:
        return snare_roll_rr.hit(vel) if tag == "snare" else hat_roll_rr.hit(vel)

    pressure_rolls = render_step_sequence(
        ramp_events,
        SAMPLES_PER_BAR,
        bars=n_bars,
        steps_per_bar=16,
        swing=0.50,
        jitter_ms=0.5,
        voice_fn=_ramp_voice,
        fill_bars=turnaround_fill_bars,
        bar_offset=bar_offset,
        seed=seed + 26,
        sample_rate=SAMPLE_RATE,
    )

    kit = (
        kick_buf * np.float32(1.02)
        + snare_buf * np.float32(0.96)
        + hats_choked * np.float32(0.68)
        + pressure_rolls * np.float32(0.42 if m_key != "halftime" else 0.56)
    )
    kit = transient_shaper(kit, attack_boost=0.42, sustain_cut=0.28, sample_rate=SAMPLE_RATE)
    kit = parallel_drum_glue(
        kit, threshold_db=-17.5, ratio=4.2, wet=0.30, release_ms=52.0, sample_rate=SAMPLE_RATE
    )
    kit = (soft_clip(kit, drive=1.28) * np.float32(0.92)).astype(np.float32)

    return kit, kick_buf.astype(np.float32), snare_buf.astype(np.float32)


# ---------------------------------------------------------------------------
# 2. Spacious Industrial Percussion (~50% Reduced, Open-Pocket Placement Only)
# ---------------------------------------------------------------------------


def perc_industrial_loop(  # pylint: disable=too-many-locals
    num_bars: int,
    *,
    intense: bool = False,
    seed: int = 8201,
) -> np.ndarray:
    """Spacious metallic atabaque (92/138 Hz) + sparse Euclidean anvil accents in open pockets.

    Pulls back overlapping chatter by ~50% so percussive accents only land in open pockets
    between Beat 1/3 kicks (steps 0, 8) and Beat 2/4 snares (steps 4, 12).
    """
    n_bars = max(1, int(num_bars))
    tom_lo = synth_atabaque_tom(pitch_hz=92.0, duration=0.20, drive=2.0, seed=seed + 1)
    tom_hi = synth_atabaque_tom(pitch_hz=138.0, duration=0.16, drive=2.1, seed=seed + 2)
    rim_raw = synth_snare_rim(duration=0.12, tone_freq=265.0, rim_freq=1140.0, seed=seed + 3)
    anvil_hi = synth_8bit_click(pitch_hz=1680.0, duration=0.048, bits=6, decimate=2)

    rim_rr = VelocityRoundRobinVoice(rim_raw, layers=4, pitch_cents=12.0, seed=seed + 4)
    anvil_rr = VelocityRoundRobinVoice(anvil_hi, layers=4, pitch_cents=16.0, seed=seed + 5)

    # Only 2 disciplined open-pocket tom hits per bar (never on kick 0/8 or snare 4/12!)
    events: list[StepEvent] = [
        StepEvent(2, "tom_lo", velocity=0.78, prob=0.92, pan=-0.16, condition="1:2"),
        StepEvent(10, "tom_hi", velocity=0.80, prob=0.92, pan=0.20),
        StepEvent(15, "tom_lo", velocity=0.70, prob=0.84, pan=-0.18, condition="2:2"),
    ]

    # Sparse Euclidean rim/anvil accents filtered strictly to open non-kick/non-snare pockets
    occupied_anchors = {0, 4, 8, 12}
    for st in euclidean_pattern(3, 16, rotation=2):
        if st not in occupied_anchors:
            events.append(
                StepEvent(
                    st,
                    "rim",
                    velocity=0.58 if not intense else 0.68,
                    prob=0.88,
                    pan=-0.26,
                    condition="1:2",
                )
            )
    for st in euclidean_pattern(4 if intense else 3, 16, rotation=3):
        if st not in occupied_anchors:
            events.append(
                StepEvent(
                    st,
                    "anvil",
                    velocity=0.52 if not intense else 0.64,
                    prob=0.86,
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
        swing=0.50,
        jitter_ms=0.6,
        voice_fn=_dispatch,
        seed=seed + 11,
        sample_rate=SAMPLE_RATE,
    )
    buf = highpass_filter(buf, cutoff_hz=135.0, order=2, sample_rate=SAMPLE_RATE)
    ring = bandpass_filter(buf, low_hz=950.0, high_hz=4200.0, order=2, sample_rate=SAMPLE_RATE)
    out = soft_clip(buf + ring * np.float32(0.24), drive=1.35)
    return (out * np.float32(0.76)).astype(np.float32)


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
    """Render matched mono ``sub_bass`` (<115 Hz) and stereo ``reese_mid`` (120-700 Hz)."""
    n_bars = max(1, int(num_bars))
    total = n_bars * SAMPLES_PER_BAR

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

    global_cuts = build_bass_cutouts_for_section(section_start_bar, n_bars)
    sec_s0 = (section_start_bar - 1) * SAMPLES_PER_BAR
    local_cuts = [
        (max(0, c0 - sec_s0), min(total, c1 - sec_s0))
        for c0, c1 in global_cuts
        if c1 > sec_s0 and c0 < sec_s0 + total
    ]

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

    sub_mono = lowpass_filter(sub_mono, cutoff_hz=112.0, order=4, sample_rate=SAMPLE_RATE)
    sub_mono = _apply_cutouts(sub_mono, local_cuts)
    sub_stereo = np.column_stack((sub_mono, sub_mono)).astype(np.float32)

    reese_raw = synth_agro_reese_bass(
        reese_events,
        total_samples=total,
        cutouts_samples=local_cuts,
        drive=min(5.4, float(drive)),
        glide_ms=26.0,
        sample_rate=SAMPLE_RATE,
    )
    reese_band = highpass_filter(reese_raw, cutoff_hz=122.0, order=3, sample_rate=SAMPLE_RATE)
    reese_band = lowpass_filter(reese_band, cutoff_hz=680.0, order=3, sample_rate=SAMPLE_RATE)

    chop_seq = ChopBassSequencer(
        SAMPLES_PER_BAR,
        steps_per_bar=16,
        default_gate_gap_ms=28.0,
        sub_cutoff_hz=114.0,
        mid_hp_hz=128.0,
        mid_lp_hz=660.0,
        base_drive=min(5.0, float(drive) * 0.88),
        detune_cents=9.5,
        seed=seed + 7,
        sample_rate=SAMPLE_RATE,
    )
    chop_notes = (
        ChopBassNote(0.0, "D2", duration_steps=3.0, velocity=0.96, pitch_snarl_st=1.0),
        ChopBassNote(8.0, "Eb2", duration_steps=3.0, velocity=0.94, pitch_snarl_st=-1.0),
        ChopBassNote(14.0, "D2", duration_steps=1.5, velocity=0.84, pitch_snarl_st=0.0),
    )
    chop_1bar = chop_seq.render_mid_growl(chop_notes, bars=1)
    chop_full = np.tile(chop_1bar, (n_bars, 1))[:total]
    chop_full = _apply_cutouts(chop_full, local_cuts)

    reese_mid = soft_clip(
        reese_band * np.float32(0.84) + chop_full * np.float32(0.36),
        drive=1.48 if climax else 1.34,
    )
    reese_mid = highpass_filter(reese_mid, cutoff_hz=120.0, order=3, sample_rate=SAMPLE_RATE)
    reese_mid = lowpass_filter(reese_mid, cutoff_hz=680.0, order=3, sample_rate=SAMPLE_RATE)
    return sub_stereo, reese_mid.astype(np.float32), local_cuts


# ---------------------------------------------------------------------------
# 5 & 6. Carrying D Phrygian Lead Melody + Sparse Cowbell Counter-Stab
#        (Non-Overlapping CallResponseSequencer Alternation)
# ---------------------------------------------------------------------------


def melody_and_cowbell_pair_loop(  # pylint: disable=too-many-locals
    num_bars: int,
    *,
    octave_lift: bool = False,
    cowbell_drive: float = 5.0,
    phaser_warp: bool = False,
    seed: int = 8401,
) -> tuple[np.ndarray, np.ndarray]:
    """Render strictly non-overlapping ``(lead_melody, cowbell_lead)`` via CallResponseSequencer.

    - ``lead_melody`` sings the distinct D Phrygian carrying melody:
      Call: ``D4 - Eb4 - G4 - Ab4 - G4 - Eb4 - D4 - C4``
      Answer: ``D4 - F4 - G4 - Bb4 - A4 - G4 - Eb4 - D4``
      Voiced with dark ``synth_buzzy_portamento`` + ``morphing_synth_voice`` carved cleanly to
      ``280 Hz - 3.5 kHz`` with ``stereo_width_sculpt`` above the mono sub and distorted Reese.
    - ``cowbell_lead`` steps back into sparse rhythmic ``synth_grungy_cowbell_saw`` counter-stabs
      strictly inside the open 2-beat pockets between melody phrases.
    """
    n_bars = max(1, int(num_bars))
    total = n_bars * SAMPLES_PER_BAR

    porta_events: list[tuple[int, int, float, float]] = []
    morph_buf = make_stereo_buffer(total)
    cowbell_raw = make_stereo_buffer(total)

    # 4-bar thematic cycle: Bars 0-1 Call, Bars 2-3 Answer (2-bar sub-phrases of 8 beats each)
    for half_idx in range((n_bars + 1) // 2):
        base_bar = half_idx * 2
        if base_bar >= n_bars:
            break
        phrase = CARRYING_MELODY_CALL if (half_idx % 2 == 0) else CARRYING_MELODY_ANSWER
        base_samp = base_bar * SAMPLES_PER_BAR

        for beat_off, dur_b, note_name, vel in phrase:
            s0 = base_samp + int(round(beat_off * SAMPLES_PER_BEAT))
            s1 = min(total, s0 + int(round(dur_b * SAMPLES_PER_BEAT)))
            if s1 <= s0 or s0 >= total:
                continue
            hz = freq_of(note_name) * (2.0 if octave_lift else 1.0)
            porta_events.append((s0, s1, hz, vel * 0.88))

            dur_s = max(0.08, (s1 - s0) / float(SAMPLE_RATE))
            m_hit = morphing_synth_voice(
                freq=hz,
                duration=dur_s,
                pitch_bend_st=-0.35 if note_name in ("Ab4", "Bb4") else 0.0,
                start_cutoff_hz=2900.0 if octave_lift else 2400.0,
                end_cutoff_hz=1150.0,
                resonance_q=2.6,
                end_drive=2.2,
                end_bitcrush_bits=8,
                end_decimate=2,
                bitcrush_mix=0.22,
                attack_s=0.010,
                release_s=0.045,
                seed=seed + half_idx * 17 + int(beat_off * 10),
                sample_rate=SAMPLE_RATE,
            )
            pan_m = 0.06 if half_idx % 2 == 0 else -0.06
            mix_into(morph_buf, m_hit, s0, gain=vel * 0.56, pan=pan_m)

        # Sparse cowbell counter-stabs placed strictly in the open Beats 6.0..7.75 pocket
        for c_beat, dur_st, c_note, c_vel in COWBELL_COUNTER_STABS:
            cs0 = base_samp + int(round(c_beat * SAMPLES_PER_BEAT))
            if cs0 >= total:
                continue
            dur_s = max(0.08, (dur_st * SAMPLES_PER_BAR) / float(16 * SAMPLE_RATE))
            hz_c = freq_of(c_note) * (1.0 if not octave_lift else 1.0)
            hit = _punch_cowbell_hit(hz_c, duration=dur_s, drive=min(5.4, cowbell_drive))
            pan_c = -0.22 if (c_beat < 6.8) else 0.22
            mix_into(cowbell_raw, hit, cs0, gain=c_vel * 0.82, pan=pan_c)

    porta_buf = synth_buzzy_portamento(
        porta_events,
        total_samples=total,
        glide_ms=54.0,
        drive=2.45 if not octave_lift else 2.85,
        sample_rate=SAMPLE_RATE,
    )
    melody_raw = porta_buf * np.float32(0.68) + morph_buf * np.float32(0.58)
    melody_raw = ping_pong_delay(
        melody_raw,
        delay_samples=max(1, (SAMPLES_PER_BEAT * 3) // 4),
        feedback=0.24,
        mix=0.18,
        damp_hz=2800.0,
        sample_rate=SAMPLE_RATE,
    )

    # Strict non-overlapping Call (5.65 beats carrying melody) -> Rest (0.20) ->
    # Response (1.95 beats sparse cowbell stabs) -> Rest (0.20) via CallResponseSequencer
    cr_seq = CallResponseSequencer(
        SAMPLES_PER_BAR,
        call_beats=5.65,
        rest_after_call_beats=0.20,
        response_beats=1.95,
        rest_after_response_beats=0.20,
        crossfade_ms=5.0,
        sample_rate=SAMPLE_RATE,
    )
    lead_stem, cowbell_stem, _ = cr_seq.render_alternation(melody_raw, cowbell_raw, n_bars)

    # Carve carrying lead cleanly into 280 Hz - 3.5 kHz above mono sub & distorted Reese
    lead_stem = highpass_filter(lead_stem, cutoff_hz=280.0, order=3, sample_rate=SAMPLE_RATE)
    lead_stem = lowpass_filter(lead_stem, cutoff_hz=3500.0, order=3, sample_rate=SAMPLE_RATE)
    lead_stem = stereo_width_sculpt(
        lead_stem,
        sub_mono_hz=260.0,
        mid_width=1.24,
        high_width=1.32,
        high_hz=2200.0,
        sample_rate=SAMPLE_RATE,
    )
    lead_stem = (soft_clip(lead_stem, drive=1.28) * np.float32(0.88)).astype(np.float32)

    # Optional exaggerated phaser/formant sheen on sparse cowbell counter-stabs
    if phaser_warp:
        phased = stereo_chorus_phaser(
            cowbell_stem,
            rate_hz=0.85,
            depth_ms=4.8,
            base_delay_ms=5.2,
            mix=0.52,
            sample_rate=SAMPLE_RATE,
        )
        warped = formant_filter_morph(
            phased,
            start_state="dark",
            end_state="metal",
            q_factor=4.4,
            mix=0.38,
            curve="cosine",
            sample_rate=SAMPLE_RATE,
        )
        cowbell_stem = cowbell_stem * np.float32(0.55) + warped * np.float32(0.58)

    cowbell_stem = highpass_filter(cowbell_stem, cutoff_hz=320.0, order=2, sample_rate=SAMPLE_RATE)
    cowbell_stem = (soft_clip(cowbell_stem, drive=1.35) * np.float32(0.84)).astype(np.float32)
    return lead_stem, cowbell_stem


def lead_melody_loop(
    num_bars: int,
    *,
    octave_lift: bool = False,
    seed: int = 8401,
) -> np.ndarray:
    """Return the carved 280 Hz - 3.5 kHz D Phrygian carrying lead melody loop."""
    lead_stem, _ = melody_and_cowbell_pair_loop(
        num_bars, octave_lift=octave_lift, phaser_warp=False, seed=seed
    )
    return lead_stem


def cowbell_lead_loop(
    num_bars: int,
    *,
    drive: float = 5.0,
    octave_double: bool = False,
    phaser_warp: bool = False,
    seed: int = 8401,
) -> np.ndarray:
    """Return the sparse rhythmic cowbell counter-stab loop sitting in open melody pockets."""
    _, cowbell_stem = melody_and_cowbell_pair_loop(
        num_bars,
        octave_lift=octave_double,
        cowbell_drive=drive,
        phaser_warp=phaser_warp,
        seed=seed,
    )
    return cowbell_stem


# ---------------------------------------------------------------------------
# 7. Dark Choir / Brass Chop Synth (+4 st Resampled Chorus Hook + Drone Bed)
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

    bar_dur_s = SAMPLES_PER_BAR / float(SAMPLE_RATE)
    for b_idx in range(n_bars):
        _, tones = CHORD_PROGRESSION[b_idx % len(CHORD_PROGRESSION)]
        chord_hz = [freq_of(t) for t in tones]
        pad = synth_dark_drone_pad(
            chord_hz,
            duration=bar_dur_s * 1.03,
            start_cutoff_hz=320.0 if not include_chorus_hook else 480.0,
            end_cutoff_hz=860.0 if not include_chorus_hook else 1550.0,
            sample_rate=SAMPLE_RATE,
        )
        mix_into(buf, pad, b_idx * SAMPLES_PER_BAR, gain=0.40, pan=0.0)

    chop_buf = make_stereo_buffer(total)
    if include_chorus_hook:
        hook_notes = (
            (0, "D4", 0.34, 0.96, -0.20),
            (4, "F4", 0.28, 0.90, 0.20),
            (8, "Eb4", 0.32, 0.92, -0.18),
            (12, "A4", 0.36, 0.96, 0.22),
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
                mix_into(chop_buf, pitched, b0 + step_to_sample(st, 16), gain=vel * 0.74, pan=pan)
    else:
        for b_idx in range(n_bars):
            b0 = b_idx * SAMPLES_PER_BAR
            _, tones = CHORD_PROGRESSION[b_idx % len(CHORD_PROGRESSION)]
            for st, tone_idx, vel in ((0, 0, 0.68), (8, 2, 0.56)):
                raw_voice = synth_chorus_chop_voice(
                    freq_of(tones[tone_idx % len(tones)]), duration=0.22, sample_rate=SAMPLE_RATE
                )
                pitched = resample_pitch_time_compress(
                    raw_voice, speed_factor=CHORUS_SPEED_FACTOR, sample_rate=SAMPLE_RATE
                )
                pan = -0.20 if (st == 0) else 0.20
                mix_into(chop_buf, pitched, b0 + step_to_sample(st, 16), gain=vel * 0.48, pan=pan)

    if formant_sweep:
        chop_buf = formant_filter_morph(
            chop_buf,
            start_state="oo",
            end_state="eh",
            q_factor=4.2,
            mix=0.52,
            curve="cosine",
            sample_rate=SAMPLE_RATE,
        )
        chop_buf = stereo_chorus_phaser(
            chop_buf,
            rate_hz=0.62,
            depth_ms=4.2,
            base_delay_ms=6.2,
            mix=0.44,
            sample_rate=SAMPLE_RATE,
        )

    out = buf + chop_buf
    out = highpass_filter(out, cutoff_hz=185.0, order=2, sample_rate=SAMPLE_RATE)
    _ = seed
    return (soft_clip(out, drive=1.28) * np.float32(0.82)).astype(np.float32)


__all__ = [
    "CARRYING_MELODY_ANSWER",
    "CARRYING_MELODY_CALL",
    "COWBELL_COUNTER_STABS",
    "build_bass_cutouts_for_section",
    "cowbell_lead_loop",
    "dark_choir_synth_loop",
    "drums_agro_block",
    "lead_melody_loop",
    "melody_and_cowbell_pair_loop",
    "perc_industrial_loop",
    "render_sub_and_reese_block",
]
