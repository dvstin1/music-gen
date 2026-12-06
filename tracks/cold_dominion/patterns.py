# SPDX-License-Identifier: CC-BY-SA-4.0
# Copyright 2026 Dustin Massop
"""Cold Dominion patterns: surgical drums, industrial perc, chop bass, obsidian lead & gated pad."""

from __future__ import annotations

import numpy as np

from groovebox import (
    ChopBassNote,
    ChopBassSequencer,
    EnvelopeMorphMacro,
    VelocityRoundRobinVoice,
    euclidean_pattern,
    humanize_grid,
    render_choke_group,
)
from synth import (
    bandpass_filter,
    effect_reverse_swell,
    formant_filter_morph,
    highpass_filter,
    lowpass_filter,
    make_stereo_buffer,
    mix_into,
    morphing_synth_voice,
    parallel_drum_glue,
    ping_pong_delay,
    soft_clip,
    synth_agro_kick,
    synth_agro_snare,
    synth_dark_drone_pad,
    synth_trap_hihat,
    trance_gate_chopper,
    transient_shaper,
)
from tracks.cold_dominion.config import (
    CHORD_PROGRESSION_4BAR,
    SAMPLE_RATE,
    SAMPLES_PER_BAR,
    SAMPLES_PER_BEAT,
    freq_of,
    step_to_sample,
)

# Slow-moving, thin D Phrygian/Locrian motif (half-note & dotted-quarter pacing):
# D4 -> Eb4 -> D4 -> Bb3 -> A3 -> Ab3 -> G3 (8-bar phrase with deliberate brooding space)
# Format: (bar_0based, step_16, dur_steps, note_name, pitch_bend_st, velocity)
THIN_OBSIDIAN_MOTIF_A: tuple[tuple[int, int, float, str, float, float], ...] = (
    (0, 0, 8.0, "D4", -1.2, 0.92),      # Half-note glassy ping -> rasp
    (1, 2, 6.0, "Eb4", -1.5, 0.88),     # Dotted-quarter Phrygian b2 resentment
    (2, 0, 8.0, "D4", -1.0, 0.90),      # Half-note cold anchor
    (3, 4, 6.0, "Bb3", -1.6, 0.86),     # Dotted-quarter descent into Bbmaj7
    (4, 0, 8.0, "A3", -1.4, 0.90),      # Half-note brooding dominant pedal
    (5, 2, 6.0, "Ab3", -2.0, 0.88),     # Locrian b5 tritone drop
    (6, 0, 8.0, "G3", -1.5, 0.86),      # Cold low resolution
    (7, 6, 6.0, "A3", -1.0, 0.82),      # Quiet half-step suspension back toward D4
)

# Darker upper-shadow variation retaining the exact 7-note core contour
THIN_OBSIDIAN_MOTIF_B: tuple[tuple[int, int, float, str, float, float], ...] = (
    (0, 0, 6.0, "D4", -1.4, 0.92),
    (0, 10, 6.0, "Eb4", -1.8, 0.86),
    (1, 4, 8.0, "D4", -1.2, 0.90),
    (2, 2, 6.0, "Bb3", -1.6, 0.88),
    (3, 0, 8.0, "A3", -1.5, 0.90),
    (4, 4, 6.0, "Ab3", -2.2, 0.88),
    (5, 0, 8.0, "G3", -1.5, 0.86),
    (6, 4, 6.0, "Eb4", -2.0, 0.84),
    (7, 2, 8.0, "D4", -1.2, 0.88),
)


# ---------------------------------------------------------------------------
# 1. Surgical Drums (`drums_surgical`)
# ---------------------------------------------------------------------------


def drums_surgical_loop(  # pylint: disable=too-many-locals
    bars: int = 4,
    mode: str = "drop1",
    seed: int = 8101,
) -> tuple[np.ndarray, np.ndarray]:
    """Render steady, razor-crisp dark phonk drums with tight +/-0.8 ms humanization.

    Returns ``(drums_stereo, sidechain_trigger_stereo)``.
    """
    n_bars = max(1, int(bars))
    total = n_bars * SAMPLES_PER_BAR
    buf = make_stereo_buffer(total)
    sc_buf = make_stereo_buffer(total)

    kick_base = synth_agro_kick(duration=0.25, punch_hz=205.0, tail_hz=46.0, drive=3.6)
    kick_climax = synth_agro_kick(duration=0.27, punch_hz=218.0, tail_hz=44.0, drive=4.3)
    snare_base = synth_agro_snare(duration=0.20, tone_hz=232.0, drive=3.1)
    snare_ghost = synth_agro_snare(duration=0.12, tone_hz=255.0, drive=2.4)

    kick_rr = VelocityRoundRobinVoice(
        kick_climax if mode == "climax" else kick_base,
        layers=4,
        pitch_cents=5.0,
        lpf_min_hz=5200.0,
        lpf_max_hz=16500.0,
        transient_snap=0.32,
        seed=seed + 11,
    )
    snare_rr = VelocityRoundRobinVoice(
        snare_base,
        layers=4,
        pitch_cents=7.0,
        lpf_min_hz=4600.0,
        lpf_max_hz=16000.0,
        transient_snap=0.34,
        seed=seed + 23,
    )
    ghost_rr = VelocityRoundRobinVoice(
        snare_ghost,
        layers=4,
        pitch_cents=9.0,
        lpf_min_hz=2800.0,
        lpf_max_hz=9500.0,
        transient_snap=0.18,
        seed=seed + 37,
    )

    kick_steps: list[int] = []
    snare_steps: list[int] = []
    ghost_steps: list[int] = []

    for b in range(n_bars):
        base = b * 16
        b4 = b % 4
        if mode == "intro":
            # Minimal cold stomp establishing pulse
            k_pat = (0, 10) if b4 % 2 == 0 else (0, 8, 14)
            s_pat = (8,) if b4 % 2 == 1 else ()
            g_pat = ()
        elif mode == "pulse":
            k_pat = (0, 6, 10) if b4 != 3 else (0, 6, 10, 14)
            s_pat = (4, 12)
            g_pat = (15,) if b4 == 3 else ()
        elif mode == "breakdown":
            # Half-time surgical pressure on beat 1 & beat 3
            k_pat = (0, 10) if b4 % 2 == 0 else (0,)
            s_pat = (8,)
            g_pat = (14,) if b4 == 3 else ()
        elif mode == "drop2":
            k_pat = (0, 3, 6, 10) if b4 in (0, 2) else (0, 6, 10, 14)
            s_pat = (4, 12)
            g_pat = (7, 15) if b4 in (1, 3) else (15,)
        elif mode == "climax":
            k_pat = (0, 3, 6, 10, 14) if b4 in (1, 3) else (0, 3, 6, 10)
            s_pat = (4, 12)
            g_pat = (7, 15) if b4 in (1, 3) else (13,)
        elif mode == "outro":
            k_pat = (0, 10) if b < n_bars - 1 else (0,)
            s_pat = (4, 12) if b < n_bars - 2 else (8,)
            g_pat = ()
        else:  # drop1
            k_pat = (0, 6, 10) if b4 in (0, 2) else (0, 3, 6, 10, 14)
            s_pat = (4, 12)
            g_pat = (15,) if b4 in (1, 3) else ()

        kick_steps.extend(base + s for s in k_pat)
        snare_steps.extend(base + s for s in s_pat)
        ghost_steps.extend(base + s for s in g_pat)

    # Tight +/-0.8 ms surgical jitter (zero sloppy drift)
    k_grid = humanize_grid(
        kick_steps, SAMPLES_PER_BAR, swing=0.50, jitter_ms=0.8, seed=seed + 101
    )
    for st, (pos, vel_m) in zip(kick_steps, k_grid):
        accent = 1.00 if st % 16 in (0, 10) else 0.88
        vel = float(accent * vel_m)
        hit = kick_rr.hit(velocity=vel)
        mix_into(buf, hit, pos, gain=vel * 0.96, pan=0.0)
        mix_into(sc_buf, hit, pos, gain=vel, pan=0.0)

    s_grid = humanize_grid(
        snare_steps, SAMPLES_PER_BAR, swing=0.50, jitter_ms=0.8, seed=seed + 202
    )
    for st, (pos, vel_m) in zip(snare_steps, s_grid):
        vel = float((0.96 if (st % 16) == 12 else 0.92) * vel_m)
        hit = snare_rr.hit(velocity=vel)
        mix_into(buf, hit, pos, gain=vel * 0.92, pan=0.03)
        mix_into(sc_buf, hit, pos, gain=vel * 0.68, pan=0.0)

    if ghost_steps:
        g_grid = humanize_grid(
            ghost_steps, SAMPLES_PER_BAR, swing=0.50, jitter_ms=0.8, seed=seed + 303
        )
        for pos, vel_m in g_grid:
            vel = float(0.36 * vel_m)
            hit = ghost_rr.hit(velocity=vel)
            mix_into(buf, hit, pos, gain=vel, pan=-0.08)

    # Crisp transient sculpting + New York parallel drum glue
    shaped = transient_shaper(buf, attack_boost=0.38, sustain_cut=0.30, fast_ms=2.8, slow_ms=32.0)
    glued = parallel_drum_glue(
        shaped, threshold_db=-16.5, ratio=4.8, wet=0.34, attack_ms=4.5, release_ms=58.0
    )
    return (soft_clip(glued, drive=1.22) * np.float32(0.94)).astype(np.float32), sc_buf


# ---------------------------------------------------------------------------
# 2. Industrial Percussion (`perc_industrial`)
# ---------------------------------------------------------------------------


def _synth_cold_anvil_tick(
    pitch_hz: float = 1180.0,
    duration: float = 0.085,
    seed: int = 8251,
) -> np.ndarray:
    """Cold metallic rim/anvil tick with inharmonic steel partials and razor decay."""
    n = max(16, int(round(duration * SAMPLE_RATE)))
    t = np.arange(n, dtype=np.float64) / float(SAMPLE_RATE)
    rng = np.random.default_rng(seed)

    partials = ((1.0, 1.0, 0.022), (1.47, 0.68, 0.017), (2.31, 0.45, 0.011), (3.62, 0.28, 0.007))
    metal = np.zeros(n, dtype=np.float64)
    for ratio, amp, tau in partials:
        metal += amp * np.sin(2.0 * np.pi * (pitch_hz * ratio) * t) * np.exp(-t / tau)

    click = bandpass_filter(
        rng.standard_normal(n).astype(np.float32), 2600.0, 9200.0, order=2
    ) * np.exp(-t / 0.0035).astype(np.float32)

    raw = (metal.astype(np.float32) * 0.72 + click * 0.44) * np.minimum(1.0, t / 0.0006).astype(
        np.float32
    )
    out = highpass_filter(raw, 520.0, order=2)
    return (soft_clip(out, drive=1.65) * np.float32(0.76)).astype(np.float32)


def perc_industrial_loop(  # pylint: disable=too-many-locals
    bars: int = 4,
    mode: str = "drop1",
    seed: int = 8201,
) -> np.ndarray:
    """Render choked metallic trap hi-hats, Euclidean cold rim/anvil ticks & 1/32 pre-drop rolls."""
    n_bars = max(1, int(bars))
    total = n_bars * SAMPLES_PER_BAR
    buf = make_stereo_buffer(total)

    hat_c = synth_trap_hihat(duration=0.044, pitch_scale=1.06, open_hat=False, seed=seed + 1)
    hat_o = synth_trap_hihat(duration=0.165, pitch_scale=0.94, open_hat=True, seed=seed + 2)
    hat_r1 = synth_trap_hihat(duration=0.032, pitch_scale=1.24, open_hat=False, seed=seed + 3)
    hat_r2 = synth_trap_hihat(duration=0.032, pitch_scale=0.98, open_hat=False, seed=seed + 4)
    hat_r3 = synth_trap_hihat(duration=0.034, pitch_scale=0.76, open_hat=False, seed=seed + 5)

    hat_rr = VelocityRoundRobinVoice(
        hat_c, layers=4, pitch_cents=8.0, lpf_min_hz=5500.0, lpf_max_hz=17000.0, seed=seed + 17
    )
    anvil_lo = _synth_cold_anvil_tick(pitch_hz=1040.0, duration=0.08, seed=seed + 31)
    anvil_hi = _synth_cold_anvil_tick(pitch_hz=1560.0, duration=0.065, seed=seed + 37)

    # 1) Choked metallic hi-hats via render_choke_group
    choke_events: list[tuple[int, np.ndarray, float, float]] = []
    for b in range(n_bars):
        b0 = b * SAMPLES_PER_BAR
        b4 = b % 4

        if mode == "intro":
            hat_steps = [0, 4, 8, 12] if b4 % 2 == 0 else [0, 2, 4, 8, 10, 12, 14]
        elif mode == "breakdown":
            hat_steps = [0, 4, 8, 12, 14]
        elif mode == "outro":
            hat_steps = [0, 4, 8, 12] if b < n_bars - 1 else [0, 8]
        else:
            hat_steps = list(range(16))

        h_grid = humanize_grid(
            [b * 16 + s for s in hat_steps],
            SAMPLES_PER_BAR,
            swing=0.50,
            jitter_ms=0.7,
            seed=seed + 100 + b,
        )
        for st, (pos, vel_m) in zip(hat_steps, h_grid):
            is_open = (mode in ("drop1", "drop2", "climax")) and (st in (2, 10)) and (b4 % 2 == 1)
            if is_open:
                choke_events.append((pos, hat_o, 0.44 * vel_m, 0.22))
            else:
                acc = 0.56 if st % 4 == 0 else (0.42 if st % 2 == 0 else 0.28)
                pan = -0.18 if st % 2 == 0 else 0.20
                choke_events.append((pos, hat_rr.hit(velocity=acc), acc * vel_m, pan))

        # Rapid 1/32 descending metallic hat rolls (especially pre-drop / turnarounds)
        roll_windows: list[tuple[int, int]] = []
        if mode == "pulse" and b == n_bars - 1:
            roll_windows = [(20, 32)]
        elif mode == "drop1":
            roll_windows = [(26, 32)] if b4 in (1, 3) else [(12, 16)]
        elif mode in ("drop2", "climax"):
            roll_windows = [(12, 16), (24, 32)] if b4 in (1, 3) else [(26, 32)]
        elif mode == "breakdown" and b == n_bars - 1:
            roll_windows = [(24, 30)]

        for r0, r1 in roll_windows:
            span = max(1, r1 - r0)
            for idx, st32 in enumerate(range(r0, r1)):
                frac = idx / float(span)
                h_pick = hat_r1 if frac < 0.34 else (hat_r2 if frac < 0.68 else hat_r3)
                pos32 = b0 + step_to_sample(st32, 32)
                vel32 = 0.32 + 0.34 * frac
                pan32 = -0.32 + 0.64 * frac
                choke_events.append((pos32, h_pick, vel32, pan32))

    buf += render_choke_group(choke_events, total, choke_fade_ms=4.0, sample_rate=SAMPLE_RATE)

    # 2) Cold Euclidean rim/anvil ticks (E(5, 16) in pulse/drop1, E(7, 16) in drop2/climax)
    if mode != "outro":
        pulses = 7 if mode in ("drop2", "climax") else (3 if mode == "intro" else 5)
        euc_steps = euclidean_pattern(pulses, 16, rotation=2)
        for b in range(n_bars):
            b_steps = [b * 16 + int(s) for s in euc_steps]
            e_grid = humanize_grid(
                b_steps, SAMPLES_PER_BAR, swing=0.50, jitter_ms=0.8, seed=seed + 400 + b
            )
            for idx, (pos, vel_m) in enumerate(e_grid):
                tick = anvil_hi if (idx % 2 == 1) else anvil_lo
                gain = (0.34 if mode == "intro" else 0.48) * vel_m
                pan = 0.34 if (idx % 2 == 1) else -0.30
                mix_into(buf, tick, pos, gain=gain, pan=pan)

    clean = highpass_filter(buf, cutoff_hz=360.0, order=2)
    return (soft_clip(clean, drive=1.18) * np.float32(0.88)).astype(np.float32)


# ---------------------------------------------------------------------------
# 3 & 4. Surgical Choppy Dark Phonk Bass (`sub_chop` + `synth_chop_bass`)
# ---------------------------------------------------------------------------


def _build_chop_bass_notes_4bars(mode: str = "drop1") -> list[ChopBassNote]:
    """Build 4-bar D Phrygian/Locrian choppy dark phonk bass notes with dead gaps & snarls."""
    # Chord roots per bar: Bar 0 = D1, Bar 1 = Eb1, Bar 2 = Bb0/Bb1, Bar 3 = A0/Ab0 -> D1
    if mode == "pulse":
        return [
            ChopBassNote(0, "D1", 2.0, 0.96, gate_gap_ms=34.0, cutoff_start_hz=380.0, cutoff_end_hz=560.0),
            ChopBassNote(6, "D1", 2.0, 0.92, gate_gap_ms=30.0, pitch_snarl_st=-1.0),
            ChopBassNote(10, "F1", 2.0, 0.90, gate_gap_ms=36.0),
            ChopBassNote(16, "Eb1", 2.0, 0.96, gate_gap_ms=34.0, cutoff_start_hz=420.0, cutoff_end_hz=640.0),
            ChopBassNote(22, "Eb1", 2.0, 0.92, gate_gap_ms=30.0, pitch_snarl_st=-1.2),
            ChopBassNote(26, "D1", 2.0, 0.90, gate_gap_ms=36.0),
            ChopBassNote(32, "Bb0", 2.5, 0.98, gate_gap_ms=36.0),
            ChopBassNote(38, "Bb1", 1.5, 0.88, gate_gap_ms=28.0, pitch_snarl_st=-1.5),
            ChopBassNote(42, "F1", 2.0, 0.90, gate_gap_ms=34.0),
            ChopBassNote(48, "A0", 2.5, 0.98, gate_gap_ms=36.0),
            ChopBassNote(54, "Ab0", 2.0, 0.94, gate_gap_ms=32.0, pitch_snarl_st=-1.8),
            ChopBassNote(58, "Eb1", 2.0, 0.95, gate_gap_ms=38.0, cutoff_start_hz=480.0, cutoff_end_hz=720.0),
        ]

    if mode == "outro":
        return [
            ChopBassNote(0, "D1", 2.5, 0.90, gate_gap_ms=40.0, cutoff_start_hz=440.0, cutoff_end_hz=300.0),
            ChopBassNote(10, "D1", 2.0, 0.84, gate_gap_ms=42.0),
            ChopBassNote(16, "Eb1", 2.5, 0.88, gate_gap_ms=40.0, pitch_snarl_st=-1.0),
            ChopBassNote(32, "Bb0", 2.5, 0.86, gate_gap_ms=42.0),
            ChopBassNote(48, "A0", 2.5, 0.82, gate_gap_ms=44.0, pitch_snarl_st=-1.5),
        ]

    # Aggressive surgical choppy 16th-pocket stabs for Drop I, Drop II & Climax
    snarl_boost = -2.0 if mode in ("drop2", "climax") else -1.4
    notes = [
        # Bar 0: Dm(addb9)
        ChopBassNote(0, "D1", 2.0, 1.00, gate_gap_ms=28.0, cutoff_start_hz=460.0, cutoff_end_hz=680.0),
        ChopBassNote(3, "D1", 1.5, 0.88, gate_gap_ms=24.0, cutoff_start_hz=520.0, cutoff_end_hz=380.0),
        ChopBassNote(6, "F1", 2.0, 0.94, gate_gap_ms=28.0, pitch_snarl_st=snarl_boost),
        ChopBassNote(10, "D1", 2.0, 0.98, gate_gap_ms=26.0, drive_start=2.7, drive_end=3.5),
        ChopBassNote(14, "Eb1", 1.5, 0.92, gate_gap_ms=22.0, pitch_snarl_st=-1.0),
        # Bar 1: Ebmaj7#11
        ChopBassNote(16, "Eb1", 2.0, 1.00, gate_gap_ms=28.0, cutoff_start_hz=480.0, cutoff_end_hz=720.0),
        ChopBassNote(19, "Eb1", 1.5, 0.86, gate_gap_ms=24.0),
        ChopBassNote(22, "G1", 2.0, 0.94, gate_gap_ms=28.0, pitch_snarl_st=snarl_boost),
        ChopBassNote(26, "D1", 2.0, 0.96, gate_gap_ms=26.0, drive_start=2.8, drive_end=3.6),
        ChopBassNote(30, "Eb1", 1.5, 0.90, gate_gap_ms=24.0),
        # Bar 2: Bbmaj7
        ChopBassNote(32, "Bb0", 2.0, 1.00, gate_gap_ms=30.0, cutoff_start_hz=420.0, cutoff_end_hz=660.0),
        ChopBassNote(35, "Bb1", 1.5, 0.90, gate_gap_ms=24.0, pitch_snarl_st=-1.5),
        ChopBassNote(38, "D1", 2.0, 0.94, gate_gap_ms=28.0),
        ChopBassNote(42, "F1", 2.0, 0.96, gate_gap_ms=26.0, drive_start=2.9, drive_end=3.8),
        ChopBassNote(46, "Bb0", 1.5, 0.92, gate_gap_ms=24.0),
        # Bar 3: A7sus4(b9) -> Locrian Ab0 snarl turnaround
        ChopBassNote(48, "A0", 2.0, 1.00, gate_gap_ms=28.0, cutoff_start_hz=460.0, cutoff_end_hz=700.0),
        ChopBassNote(51, "Bb0", 1.5, 0.92, gate_gap_ms=24.0),
        ChopBassNote(54, "Ab0", 2.0, 0.96, gate_gap_ms=28.0, pitch_snarl_st=snarl_boost),
        ChopBassNote(58, "A0", 1.5, 0.94, gate_gap_ms=22.0, drive_start=3.0, drive_end=4.0),
        ChopBassNote(60, "Eb1", 2.0, 0.98, gate_gap_ms=26.0, cutoff_start_hz=540.0, cutoff_end_hz=750.0),
        ChopBassNote(62, "D1", 1.5, 0.96, gate_gap_ms=20.0, pitch_snarl_st=-2.2),
    ]
    if mode == "climax":
        # Add razor octave stab accent on Bar 2 step 37 for maximum synthetic chop menace
        notes.append(
            ChopBassNote(
                56, "D2", 1.5, 0.92, gate_gap_ms=20.0, cutoff_start_hz=580.0, cutoff_end_hz=750.0,
                drive_start=3.2, drive_end=4.2, pitch_snarl_st=-2.0,
            )
        )
    return notes


def chop_bass_pair_bars(
    bars: int = 8,
    mode: str = "drop1",
    macro_shape: str = "tension",
    seed: int = 8301,
) -> tuple[np.ndarray, np.ndarray]:
    """Render synchronized (sub_chop, synth_chop_bass) pair across 4-to-16 bars using ChopBassSequencer."""
    n_bars = max(4, int(bars))
    base_4 = _build_chop_bass_notes_4bars(mode=mode)
    expanded: list[ChopBassNote] = []
    for rep in range(0, n_bars, 4):
        step_off = rep * 16
        for n_ev in base_4:
            if n_ev.step + step_off < n_bars * 16:
                expanded.append(
                    ChopBassNote(
                        step=n_ev.step + step_off,
                        note=n_ev.note,
                        duration_steps=n_ev.duration_steps,
                        velocity=n_ev.velocity,
                        gate_gap_ms=n_ev.gate_gap_ms,
                        cutoff_start_hz=n_ev.cutoff_start_hz,
                        cutoff_end_hz=n_ev.cutoff_end_hz,
                        drive_start=n_ev.drive_start,
                        drive_end=n_ev.drive_end,
                        pitch_snarl_st=n_ev.pitch_snarl_st,
                    )
                )

    seq = ChopBassSequencer(
        SAMPLES_PER_BAR,
        default_gate_gap_ms=28.0,
        punch_hz=96.0,
        punch_ms=16.0,
        sub_cutoff_hz=115.0,
        mid_hp_hz=120.0,
        mid_lp_hz=750.0,
        base_drive=3.1 if mode in ("drop2", "climax") else 2.7,
        detune_cents=9.5 if mode == "climax" else 8.0,
        seed=seed,
    )

    macro = EnvelopeMorphMacro(
        SAMPLES_PER_BAR,
        cutoff_range=(380.0, 740.0) if mode != "outro" else (580.0, 280.0),
        drive_range=(2.3, 3.6) if mode in ("drop2", "climax") else (2.0, 3.1),
        grit_range=(0.06, 0.34) if mode in ("drop2", "climax") else (0.04, 0.22),
        width_range=(0.88, 1.38),
        seed=seed + 55,
    )
    curves = macro.generate(bars=n_bars, shape=macro_shape)

    sub_buf = seq.render_sub(expanded, bars=n_bars, mono_stereo=True)
    mid_buf = seq.render_mid_growl(expanded, bars=n_bars, macro_curves=curves)
    return sub_buf, mid_buf


# ---------------------------------------------------------------------------
# 5. Thin Obsidian Lead (`thin_obsidian_lead`)
# ---------------------------------------------------------------------------


def thin_obsidian_lead_loop(
    bars: int = 8,
    variant: str = "a",
    seed: int = 8401,
) -> np.ndarray:
    """Render the slow, thin D Phrygian morphing motif tucked cleanly inside the mix."""
    n_bars = max(8, int(bars))
    total = n_bars * SAMPLES_PER_BAR
    buf = make_stereo_buffer(total)

    motif = THIN_OBSIDIAN_MOTIF_A if variant == "a" else THIN_OBSIDIAN_MOTIF_B
    step_sec = (SAMPLES_PER_BAR / 16.0) / float(SAMPLE_RATE)

    for rep in range(0, n_bars, 8):
        for idx, (b_off, st16, dur_st, note_name, bend_st, vel) in enumerate(motif):
            abs_bar = rep + b_off
            if abs_bar >= n_bars:
                continue
            pos = abs_bar * SAMPLES_PER_BAR + step_to_sample(st16, 16)
            dur_s = max(0.28, dur_st * step_sec * 0.94)
            voice = morphing_synth_voice(
                freq_of(note_name),
                duration=dur_s,
                pitch_bend_st=bend_st,
                bend_curve=1.75,
                start_cutoff_hz=3100.0,
                end_cutoff_hz=820.0,
                resonance_q=3.4,
                end_drive=2.7,
                end_bitcrush_bits=6,
                end_decimate=3,
                bitcrush_mix=0.44,
                morph_curve=1.30,
                attack_s=0.012,
                release_s=0.085,
                seed=seed + rep * 31 + idx * 7,
            )
            # Keep the lead deliberately thin & tucked inside the mid pocket (320-3400 Hz)
            thin = bandpass_filter(voice, 320.0, 3400.0, order=2)
            pan = -0.24 if (idx % 2 == 0) else 0.26
            mix_into(buf, thin, pos, gain=vel * 0.72, pan=pan)

    # Spacious cold stereo ping-pong delay so the thin motif hovers inside the texture
    delayed = ping_pong_delay(
        buf,
        delay_samples=(SAMPLES_PER_BEAT * 3) // 4,
        feedback=0.38,
        mix=0.34,
        damp_hz=2600.0,
        num_taps=6,
    )
    return (soft_clip(delayed, drive=1.15) * np.float32(0.84)).astype(np.float32)


# ---------------------------------------------------------------------------
# 6. Gated Resin Pad (`gated_resin_pad`) & Reverse Swell Transitions
# ---------------------------------------------------------------------------


def gated_resin_pad_loop(  # pylint: disable=too-many-locals
    bars: int = 8,
    mode: str = "gate16",
    seed: int = 8501,
) -> np.ndarray:
    """Render dark drone pad + formant_filter_morph chopped by trance_gate_chopper."""
    n_bars = max(4, int(bars))
    total = n_bars * SAMPLES_PER_BAR
    raw_pad = make_stereo_buffer(total)
    bar_sec = SAMPLES_PER_BAR / float(SAMPLE_RATE)

    for b in range(n_bars):
        _, chord_notes = CHORD_PROGRESSION_4BAR[b % len(CHORD_PROGRESSION_4BAR)]
        freqs = [freq_of(n) for n in chord_notes]
        c0 = 320.0 if mode in ("intro", "outro") else 460.0
        c1 = 760.0 if mode in ("intro", "outro") else 1380.0
        pad_bar = synth_dark_drone_pad(
            freqs,
            duration=bar_sec * 1.04,
            start_cutoff_hz=c0,
            end_cutoff_hz=c1,
        )
        mix_into(raw_pad, pad_bar, b * SAMPLES_PER_BAR, gain=0.88)

    # Sweep parallel F1/F2/F3 cavities menacingly across the multi-bar phrase
    if mode == "gate32":
        start_f, end_f, curve = "dark", "metal", "arch"
    elif mode == "breakdown":
        start_f, end_f, curve = "oo", "glass", "arch"
    elif mode == "intro":
        start_f, end_f, curve = "dark", "hollow", "cosine"
    else:
        start_f, end_f, curve = "oo", "eh", "arch"

    morphed = formant_filter_morph(
        raw_pad,
        start_state=start_f,
        end_state=end_f,
        q_factor=4.8,
        mix=0.84,
        curve=curve,
        dry_highpass_hz=185.0,
    )

    # Rapid-fire rhythmic gating via trance_gate_chopper
    if mode == "gate32":
        gated = trance_gate_chopper(
            morphed,
            SAMPLES_PER_BAR,
            division="1/32",
            step_mask="x.xx.x.xx.x.xxx.x.xx.x.xx.xxx.x.",
            duty_cycle=0.46,
            fade_ms=2.5,
            pan_spread=0.48,
            depth=1.0,
        )
    elif mode == "breakdown":
        gated = trance_gate_chopper(
            morphed,
            SAMPLES_PER_BAR,
            division="1/16T",
            step_mask="x.xx.xx.x.xx.x.xx.xx.x..",
            duty_cycle=0.52,
            fade_ms=2.5,
            pan_spread=0.55,
            depth=0.94,
        )
    elif mode == "intro":
        gated = trance_gate_chopper(
            morphed,
            SAMPLES_PER_BAR,
            division="1/16",
            step_mask="x..xx..xx..x.x..",
            duty_cycle=0.58,
            fade_ms=2.5,
            pan_spread=0.34,
            depth=0.88,
        )
    elif mode == "outro":
        gated = trance_gate_chopper(
            morphed,
            SAMPLES_PER_BAR,
            division="1/16",
            step_mask="x...x..x....x...",
            duty_cycle=0.62,
            fade_ms=2.5,
            pan_spread=0.28,
            depth=0.82,
        )
    else:  # gate16
        gated = trance_gate_chopper(
            morphed,
            SAMPLES_PER_BAR,
            division="1/16",
            step_mask="x.xx.xx.x.xx.x.x",
            duty_cycle=0.54,
            fade_ms=2.5,
            pan_spread=0.42,
            depth=1.0,
        )

    # Evolving multi-bar filter/drive/width macro on the gated resin pad
    macro = EnvelopeMorphMacro(
        SAMPLES_PER_BAR,
        cutoff_range=(950.0, 4200.0) if mode != "outro" else (2400.0, 620.0),
        drive_range=(1.15, 1.85),
        grit_range=(0.02, 0.20) if mode in ("gate32", "breakdown") else (0.0, 0.10),
        width_range=(1.02, 1.48),
        seed=seed + 9,
    )
    m_curves = macro.generate(bars=n_bars, shape="arch" if mode != "outro" else "decay")
    evolved = macro.apply(gated, m_curves, sub_mono_hz=180.0, crush_bits=7, crush_decimate=2)
    evolved = highpass_filter(evolved, 185.0, order=2)
    return (soft_clip(evolved, drive=1.18) * np.float32(0.86)).astype(np.float32)


def make_reverse_swell_1bar() -> np.ndarray:
    """Create a 1-bar dark metallic suction reverse-swell leading into drop impacts."""
    chord_freqs = [freq_of(n) for n in CHORD_PROGRESSION_4BAR[3][1]]
    src_hit = synth_dark_drone_pad(chord_freqs, duration=0.42, start_cutoff_hz=600.0, end_cutoff_hz=2400.0)
    snare = synth_agro_snare(duration=0.22, tone_hz=232.0, drive=3.0)
    mix_into(src_hit, snare, 0, gain=0.65)
    swell = effect_reverse_swell(src_hit, duration_samples=SAMPLES_PER_BAR, curve=2.5, reverb_tail=True)
    swell = highpass_filter(lowpass_filter(swell, 4200.0, order=2), 200.0, order=2)
    return (soft_clip(swell, drive=1.20) * np.float32(0.78)).astype(np.float32)


__all__ = [
    "THIN_OBSIDIAN_MOTIF_A",
    "THIN_OBSIDIAN_MOTIF_B",
    "chop_bass_pair_bars",
    "drums_surgical_loop",
    "gated_resin_pad_loop",
    "make_reverse_swell_1bar",
    "perc_industrial_loop",
    "thin_obsidian_lead_loop",
]
