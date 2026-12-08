# SPDX-License-Identifier: CC-BY-SA-4.0
# Copyright 2026 Dustin Massop
"""Pattern generators for Obsidian Dune (116 BPM D Dorian Ambient-Industrial / IDM)."""

from __future__ import annotations

import numpy as np

from groovebox import (
    IDMPolyrhythmEngine,
    VelocityRoundRobinVoice,
    humanize_grid,
)
from synth import (
    GranularMicroDelay,
    bandpass_filter,
    effect_dotted_delay,
    formant_filter_morph,
    highpass_filter,
    lowpass_filter,
    make_stereo_buffer,
    mix_into,
    parallel_drum_glue,
    soft_clip,
    stereo_width_sculpt,
    synth_8bit_click,
    synth_dark_drone_pad,
    synth_didgeridoo_drone,
    synth_dusty_kick,
    synth_kalimba_tine,
    synth_shaker,
    synth_snare_rim,
    synth_sub_bass,
    synth_wood_xylophone,
    to_stereo,
    transient_shaper,
)
from tracks.obsidian_dune.config import (
    BPM,
    CHORD_PROGRESSION_4BAR,
    SAMPLE_RATE,
    SAMPLES_PER_BAR,
    SAMPLES_PER_BEAT,
    freq_of,
)

# ---------------------------------------------------------------------------
# Understated, Memorable 4-Bar D Dorian Kalimba Themes
# Tuple format: (step_16th_in_4bars, note_name, duration_beats, velocity, pan)
# ---------------------------------------------------------------------------

KALIMBA_THEME_4BAR: tuple[tuple[int, str, float, float, float], ...] = (
    # Bar 1 (D): contemplative rising fifth and Dorian step-down
    (0, "D4", 1.6, 0.88, -0.18),
    (3, "A4", 1.5, 0.82, 0.14),
    (6, "F4", 1.4, 0.78, -0.10),
    (10, "E4", 1.5, 0.74, 0.12),
    (14, "D4", 1.2, 0.70, -0.06),
    # Bar 2 (C/D): open suspended modal breath
    (18, "C4", 1.6, 0.80, -0.20),
    (22, "G4", 1.6, 0.84, 0.18),
    (26, "E4", 1.4, 0.74, -0.12),
    (30, "A4", 1.3, 0.76, 0.16),
    # Bar 3 (Am7/D): signature D Dorian raised 6th (B4) glow
    (32, "A4", 1.4, 0.86, -0.14),
    (35, "B4", 1.6, 0.88, 0.22),
    (38, "A4", 1.3, 0.76, -0.08),
    (42, "G4", 1.4, 0.78, 0.14),
    (45, "E4", 1.3, 0.70, -0.16),
    # Bar 4 (Gsus2/D): gentle return toward D pedal
    (50, "G4", 1.6, 0.82, -0.12),
    (54, "A4", 1.4, 0.78, 0.16),
    (58, "E4", 1.5, 0.74, -0.10),
    (62, "D4", 1.4, 0.76, 0.04),
)

KALIMBA_ANSWER_4BAR: tuple[tuple[int, str, float, float, float], ...] = (
    # Bar 1 (D): subtle upper-register echo of the main theme
    (0, "D4", 1.6, 0.88, -0.16),
    (3, "A4", 1.4, 0.84, 0.16),
    (6, "C5", 1.5, 0.80, -0.20),
    (10, "A4", 1.4, 0.76, 0.12),
    (14, "F4", 1.2, 0.72, -0.08),
    # Bar 2 (C/D)
    (18, "E4", 1.5, 0.78, -0.18),
    (22, "G4", 1.6, 0.84, 0.20),
    (26, "D5", 1.5, 0.78, -0.14),
    (30, "C5", 1.3, 0.74, 0.14),
    # Bar 3 (Am7/D)
    (32, "A4", 1.5, 0.86, -0.12),
    (35, "B4", 1.6, 0.88, 0.22),
    (38, "G4", 1.4, 0.76, -0.10),
    (42, "E4", 1.5, 0.74, 0.12),
    (46, "F4", 1.1, 0.68, -0.16),
    # Bar 4 (Gsus2/D)
    (50, "G4", 1.6, 0.82, -0.14),
    (54, "A4", 1.4, 0.80, 0.18),
    (58, "F4", 1.4, 0.74, -0.10),
    (62, "D4", 1.5, 0.78, 0.02),
)

KALIMBA_HOLLOW_4BAR: tuple[tuple[int, str, float, float, float], ...] = (
    # Ultra-sparse breakdown motif for Under The Bark (Bars 73-92)
    (0, "D4", 2.0, 0.78, -0.20),
    (6, "A4", 1.8, 0.74, 0.18),
    (20, "E4", 2.0, 0.72, -0.16),
    (26, "G4", 1.8, 0.76, 0.20),
    (34, "B4", 2.0, 0.78, -0.14),
    (42, "A4", 1.8, 0.72, 0.16),
    (52, "G4", 2.0, 0.74, -0.12),
    (60, "D4", 2.0, 0.76, 0.04),
)

# D Dorian pitched rosewood xylophone pool for 5/8 & 7/8 mineral accents
XYLOPHONE_NOTES_5: tuple[str, ...] = ("D5", "A5", "F5", "E5", "G5")
XYLOPHONE_NOTES_7: tuple[str, ...] = ("A5", "B5", "G5", "E5", "D5", "C6", "F5")


# ---------------------------------------------------------------------------
# 1. Surgical IDM Drums (`drums_idm`) via IDMPolyrhythmEngine
# ---------------------------------------------------------------------------


def _build_idm_kit(seed: int) -> dict[str, object]:
    """Construct crisp, understated surgical IDM drum voices."""
    kick_raw = synth_dusty_kick(
        duration=0.22, start_freq=132.0, end_freq=46.0, sweep_ms=34.0, sample_rate=SAMPLE_RATE
    )
    kick_clean = lowpass_filter(kick_raw, cutoff_hz=1900.0, order=2, sample_rate=SAMPLE_RATE)

    snare_raw = synth_snare_rim(
        duration=0.135, tone_freq=215.0, rim_freq=1040.0, seed=seed + 11, sample_rate=SAMPLE_RATE
    )
    snare_dry = highpass_filter(snare_raw, cutoff_hz=175.0, order=2, sample_rate=SAMPLE_RATE)

    rim_raw = synth_8bit_click(
        pitch_hz=1420.0, duration=0.032, bits=9, decimate=2, sample_rate=SAMPLE_RATE
    )
    rim_dry = bandpass_filter(rim_raw, 900.0, 6200.0, order=2, sample_rate=SAMPLE_RATE)

    tick_raw = synth_8bit_click(
        pitch_hz=3100.0, duration=0.022, bits=10, decimate=1, sample_rate=SAMPLE_RATE
    )
    tick_dry = highpass_filter(tick_raw, cutoff_hz=3800.0, order=3, sample_rate=SAMPLE_RATE)

    return {
        "kick": VelocityRoundRobinVoice(
            kick_clean,
            layers=4,
            pitch_cents=6.0,
            lpf_min_hz=950.0,
            lpf_max_hz=2800.0,
            transient_snap=0.22,
            seed=seed + 1,
        ),
        "snare": VelocityRoundRobinVoice(
            snare_dry,
            layers=4,
            pitch_cents=12.0,
            lpf_min_hz=3600.0,
            lpf_max_hz=12500.0,
            transient_snap=0.28,
            seed=seed + 2,
        ),
        "rim": VelocityRoundRobinVoice(
            rim_dry,
            layers=4,
            pitch_cents=16.0,
            lpf_min_hz=2800.0,
            lpf_max_hz=11000.0,
            transient_snap=0.30,
            seed=seed + 3,
        ),
        "tick": VelocityRoundRobinVoice(
            tick_dry,
            layers=4,
            pitch_cents=20.0,
            lpf_min_hz=5200.0,
            lpf_max_hz=16000.0,
            transient_snap=0.20,
            seed=seed + 4,
        ),
    }


def drums_idm_loop(
    bars: int = 4,
    *,
    mode: str = "groove",
    seed: int = 9101,
) -> tuple[np.ndarray, np.ndarray]:
    """Render surgical IDM drums and kick sidechain trigger ``(drums, sc_trigger)``."""
    n_bars = max(1, int(bars))
    total_samples = n_bars * SAMPLES_PER_BAR
    m_key = str(mode).strip().lower()

    ratchet_p = {
        "sparse": 0.12,
        "groove": 0.18,
        "dense": 0.24,
        "breakdown": 0.10,
    }.get(m_key, 0.18)

    engine = IDMPolyrhythmEngine(
        SAMPLES_PER_BAR,
        rush_ms=12.0,
        drag_ms=18.0,
        ratchet_prob=ratchet_p,
        seed=seed,
        sample_rate=SAMPLE_RATE,
    )
    events = engine.generate_interlocking_pattern(n_bars, mode=m_key, seed_offset=17)
    kit = _build_idm_kit(seed)

    drums = engine.render_events(events, n_bars, kit, gain=0.92)  # type: ignore[arg-type]

    # Build clean kick-only sidechain trigger buffer
    sc_trigger = make_stereo_buffer(total_samples)
    kick_env = synth_dusty_kick(
        duration=0.18, start_freq=125.0, end_freq=48.0, sweep_ms=30.0, sample_rate=SAMPLE_RATE
    )
    for ev in events:
        if ev.voice == "kick":
            mix_into(sc_trigger, kick_env, ev.sample, gain=ev.velocity)

    drums = transient_shaper(drums, attack_boost=0.22, sustain_cut=0.18, sample_rate=SAMPLE_RATE)
    drums = parallel_drum_glue(
        drums, threshold_db=-18.0, ratio=3.8, wet=0.24, sample_rate=SAMPLE_RATE
    )
    drums = stereo_width_sculpt(
        drums, sub_mono_hz=120.0, mid_width=1.08, high_width=1.22, sample_rate=SAMPLE_RATE
    )
    return drums.astype(np.float32), sc_trigger.astype(np.float32)


# ---------------------------------------------------------------------------
# 2. Mineral & Rosewood Polyrhythmic Percussion (`perc_mineral`)
# ---------------------------------------------------------------------------


def perc_mineral_loop(  # pylint: disable=too-many-locals
    bars: int = 4,
    *,
    mode: str = "groove",
    seed: int = 9201,
) -> np.ndarray:
    """Render 5/8 & 7/8 rosewood xylophone taps, metallic grain clicks, and dry sand dust."""
    n_bars = max(1, int(bars))
    total_samples = n_bars * SAMPLES_PER_BAR
    buf = make_stereo_buffer(total_samples)
    m_key = str(mode).strip().lower()

    engine = IDMPolyrhythmEngine(
        SAMPLES_PER_BAR,
        rush_ms=11.0,
        drag_ms=16.0,
        ratchet_prob=0.15 if m_key != "breakdown" else 0.08,
        seed=seed,
        sample_rate=SAMPLE_RATE,
    )

    # Pre-synthesize D Dorian rosewood xylophone bars for crisp zero-overhead rendering
    xylo_cache: dict[str, np.ndarray] = {
        n_name: synth_wood_xylophone(
            freq_of(n_name),
            duration=0.18,
            velocity=0.88,
            mallet_hardness=0.66,
            decay_s=0.052,
            seed=seed + idx * 13,
            sample_rate=SAMPLE_RATE,
        )
        for idx, n_name in enumerate(sorted(set(XYLOPHONE_NOTES_5) | set(XYLOPHONE_NOTES_7)))
    }
    grain_click = highpass_filter(
        synth_8bit_click(pitch_hz=2650.0, duration=0.024, bits=10, decimate=1),
        cutoff_hz=2800.0,
        order=2,
        sample_rate=SAMPLE_RATE,
    )
    shaker_rr = VelocityRoundRobinVoice(
        synth_shaker(duration=0.055, velocity=0.95, seed=seed + 91, sample_rate=SAMPLE_RATE),
        layers=4,
        pitch_cents=14.0,
        lpf_min_hz=4500.0,
        lpf_max_hz=12500.0,
        transient_snap=0.15,
        seed=seed + 92,
    )

    # 1) 5/8 rosewood xylophone polyrhythm over 4/4
    x5_prob = 0.62 if m_key in ("sparse", "breakdown") else 0.82
    x5_events = engine.generate_polyrhythm_steps(
        n_bars,
        cycle_steps=5,
        base_subdiv=8,
        pulses=3,
        rotation=1,
        voice="xylo5",
        base_velocity=0.58 if m_key == "breakdown" else 0.72,
        prob=x5_prob,
        ratchet_prob=0.12 if m_key in ("groove", "dense") else 0.04,
        ratchet_subdiv=64,
        pan_spread=0.48,
        seed_offset=31,
    )
    for idx, ev in enumerate(x5_events):
        note_name = XYLOPHONE_NOTES_5[(ev.step_in_cycle + idx) % len(XYLOPHONE_NOTES_5)]
        bar_clip = xylo_cache[note_name]
        if ev.ratchet_count > 1:
            sub_span = max(32, SAMPLES_PER_BAR // ev.ratchet_subdiv)
            for r_i in range(ev.ratchet_count):
                r_vel = ev.velocity * (0.92 - 0.16 * r_i)
                mix_into(buf, bar_clip, ev.sample + r_i * sub_span, gain=r_vel * 0.54, pan=ev.pan)
        else:
            mix_into(buf, bar_clip, ev.sample, gain=ev.velocity * 0.56, pan=ev.pan)

    # 2) 7/8 higher mineral xylophone & metallic grain click layer
    if m_key != "sparse":
        x7_events = engine.generate_polyrhythm_steps(
            n_bars,
            cycle_steps=7,
            base_subdiv=16 if m_key == "dense" else 8,
            pulses=4,
            rotation=2,
            voice="xylo7",
            base_velocity=0.52 if m_key == "breakdown" else 0.64,
            prob=0.72 if m_key == "breakdown" else 0.84,
            ratchet_prob=0.18 if m_key == "dense" else 0.10,
            ratchet_subdiv=32,
            pan_spread=0.62,
            seed_offset=67,
        )
        for idx, ev in enumerate(x7_events):
            if idx % 3 == 0:
                src = grain_click
                g_scale = 0.42
            else:
                src = xylo_cache[XYLOPHONE_NOTES_7[idx % len(XYLOPHONE_NOTES_7)]]
                g_scale = 0.48
            mix_into(buf, src, ev.sample, gain=ev.velocity * g_scale, pan=ev.pan)

    # 3) Dry desert sand shaker dust (16th-note humanized groove)
    shaker_steps = (
        [b * 16 + s for b in range(n_bars) for s in (2, 6, 10, 14)]
        if m_key in ("sparse", "breakdown")
        else [b * 16 + s for b in range(n_bars) for s in (0, 2, 3, 6, 8, 10, 11, 14, 15)]
    )
    shaker_grid = humanize_grid(
        shaker_steps,
        samples_per_bar=SAMPLES_PER_BAR,
        steps_per_bar=16,
        swing=0.55,
        jitter_ms=4.5,
        seed=seed + 141,
    )
    for idx, (pos, vel_m) in enumerate(shaker_grid):
        vel = vel_m * (0.42 if m_key == "breakdown" else 0.52)
        pan = -0.34 if idx % 2 == 0 else 0.34
        mix_into(buf, shaker_rr.hit(vel), pos, gain=vel, pan=pan)

    buf = highpass_filter(buf, cutoff_hz=260.0, order=2, sample_rate=SAMPLE_RATE)
    return soft_clip(buf, drive=1.12).astype(np.float32)


# ---------------------------------------------------------------------------
# 3. Didgeridoo Circular-Breathing Drone & Mono Sub (`didgeridoo_sub`)
# ---------------------------------------------------------------------------


def didgeridoo_sub_loop(  # pylint: disable=too-many-locals
    bars: int = 4,
    *,
    mode: str = "groove",
    seed: int = 9301,
) -> np.ndarray:
    """Render mono <120 Hz sub anchor + formant-sweeping circular-breathing didgeridoo drone."""
    n_bars = max(1, int(bars))
    total_samples = n_bars * SAMPLES_PER_BAR
    dur_s = total_samples / float(SAMPLE_RATE)
    m_key = str(mode).strip().lower()

    beat_hz = float(BPM) / 60.0  # 1.9333 Hz circular breathing lock
    f_d2 = freq_of("D2")  # 73.42 Hz iconic D didgeridoo fundamental

    if m_key == "intro":
        breath_hz = beat_hz * 0.5
        breath_d = 0.28
        f1_r = (260.0, 520.0)
        f2_r = (780.0, 1450.0)
        drive = 1.55
    elif m_key == "breakdown":
        breath_hz = beat_hz * 0.5
        breath_d = 0.24
        f1_r = (240.0, 460.0)
        f2_r = (720.0, 1280.0)
        drive = 1.45
    elif m_key == "dense":
        breath_hz = beat_hz * 1.0
        breath_d = 0.42
        f1_r = (300.0, 680.0)
        f2_r = (900.0, 2050.0)
        drive = 1.95
    else:  # "groove"
        breath_hz = beat_hz * 1.0
        breath_d = 0.36
        f1_r = (280.0, 620.0)
        f2_r = (840.0, 1820.0)
        drive = 1.75

    didge_l = synth_didgeridoo_drone(
        freq=f_d2,
        duration=dur_s,
        f1_range=f1_r,
        f2_range=f2_r,
        formant_rate_hz=0.22 if m_key == "intro" else 0.36,
        breath_rate_hz=breath_hz,
        breath_depth=breath_d,
        formant_q=4.4,
        bore_drive=drive,
        sub_weight=0.50,
        attack_s=0.04,
        release_s=0.06,
        velocity=0.95,
        seed=seed,
        sample_rate=SAMPLE_RATE,
    )
    # Subtle companion cavity phase for natural upper-bore stereo width while keeping <120 Hz mono
    didge_r = synth_didgeridoo_drone(
        freq=f_d2,
        duration=dur_s,
        f1_range=(f1_r[0] * 1.04, f1_r[1] * 0.96),
        f2_range=(f2_r[0] * 0.96, f2_r[1] * 1.04),
        formant_rate_hz=0.25 if m_key == "intro" else 0.41,
        breath_rate_hz=breath_hz,
        breath_depth=breath_d,
        formant_q=4.2,
        bore_drive=drive,
        sub_weight=0.50,
        attack_s=0.04,
        release_s=0.06,
        velocity=0.95,
        seed=seed + 19,
        sample_rate=SAMPLE_RATE,
    )

    n = min(total_samples, didge_l.shape[0], didge_r.shape[0])
    didge_st = make_stereo_buffer(total_samples)
    didge_st[:n, 0] = didge_l[:n]
    didge_st[:n, 1] = didge_r[:n]

    # Clean mono <120 Hz sub anchor following modal root pedal (D2 with gentle G1/C2 weight)
    sub_buf = make_stereo_buffer(total_samples)
    pedal_notes = (
        ("D2", "C2", "D2", "G1")
        if m_key in ("groove", "dense")
        else ("D2", "D2", "D2", "D2")
    )
    for b_idx in range(n_bars):
        note_name = pedal_notes[b_idx % len(pedal_notes)]
        bar_dur_s = SAMPLES_PER_BAR / float(SAMPLE_RATE)
        sub_note = synth_sub_bass(
            freq_of(note_name),
            duration=bar_dur_s * 0.98,
            attack_s=0.025,
            punch_start_hz=freq_of(note_name) * 1.35 if m_key == "dense" else None,
            punch_ms=22.0,
            sample_rate=SAMPLE_RATE,
        )
        sub_note = lowpass_filter(sub_note, cutoff_hz=112.0, order=4, sample_rate=SAMPLE_RATE)
        mix_into(sub_buf, to_stereo(sub_note, pan=0.0), b_idx * SAMPLES_PER_BAR, gain=0.72)

    combined = (didge_st * np.float32(0.76) + sub_buf * np.float32(0.68)).astype(np.float32)
    # Enforce strictly mono <120 Hz while allowing upper vocal-tract formants subtle room breath
    combined = stereo_width_sculpt(
        combined, sub_mono_hz=120.0, mid_width=1.08, high_width=1.18, sample_rate=SAMPLE_RATE
    )
    return soft_clip(combined, drive=1.15).astype(np.float32)


# ---------------------------------------------------------------------------
# 4. Understated D Dorian Kalimba Theme (`kalimba_motif`)
# ---------------------------------------------------------------------------


def kalimba_motif_loop(  # pylint: disable=too-many-locals
    bars: int = 4,
    *,
    variant: str = "theme",
    seed: int = 9401,
) -> np.ndarray:
    """Render sparse, hypnotic D Dorian kalimba melody sitting naturally inside the mix."""
    n_bars = max(1, int(bars))
    total_samples = n_bars * SAMPLES_PER_BAR
    buf = make_stereo_buffer(total_samples)

    v_key = str(variant).strip().lower()
    if v_key == "answer":
        pattern = KALIMBA_ANSWER_4BAR
        brightness = 0.56
    elif v_key == "hollow":
        pattern = KALIMBA_HOLLOW_4BAR
        brightness = 0.44
    else:
        pattern = KALIMBA_THEME_4BAR
        brightness = 0.52

    beat_s = SAMPLES_PER_BEAT / float(SAMPLE_RATE)
    for rep in range(0, n_bars, 4):
        steps = [rep * 16 + row[0] for row in pattern if rep * 16 + row[0] < n_bars * 16]
        if not steps:
            continue
        hum = humanize_grid(
            steps,
            samples_per_bar=SAMPLES_PER_BAR,
            steps_per_bar=16,
            swing=0.52,
            jitter_ms=3.2,
            seed=seed + rep * 17,
        )
        for idx, ((pos, vel_m), row) in enumerate(zip(hum, pattern)):
            _, note_name, dur_beats, vel_base, pan = row
            note_audio = synth_kalimba_tine(
                freq_of(note_name),
                duration=max(0.32, dur_beats * beat_s * 1.12),
                velocity=vel_base * vel_m,
                brightness=brightness,
                body_resonance=0.45,
                thumb_buzz=0.24,
                seed=seed + rep * 101 + idx * 7,
                sample_rate=SAMPLE_RATE,
            )
            mix_into(buf, note_audio, pos, gain=0.72, pan=pan)

    # Light dotted-eighth echo adds spatial depth without muddying the IDM percussion
    delayed = effect_dotted_delay(
        buf,
        bpm=float(BPM),
        mix=0.24 if v_key != "hollow" else 0.32,
        feedback=0.34 if v_key != "hollow" else 0.42,
        cutoff_hz=2600.0,
        sample_rate=SAMPLE_RATE,
    )
    return delayed.astype(np.float32)


# ---------------------------------------------------------------------------
# 5. Granular Micro-Delay Grain Clouds (`granular_clouds`)
# ---------------------------------------------------------------------------


def granular_clouds_from_sources(
    kalimba_buf: np.ndarray,
    perc_buf: np.ndarray,
    *,
    seed: int = 9601,
) -> np.ndarray:
    """Generate pitch-scattered stereo grain clouds directly from kalimba & mineral perc stems."""
    n = max(kalimba_buf.shape[0], perc_buf.shape[0])
    feed = make_stereo_buffer(n)
    if kalimba_buf.shape[0] > 0:
        feed[: kalimba_buf.shape[0]] += kalimba_buf * np.float32(0.85)
    if perc_buf.shape[0] > 0:
        feed[: perc_buf.shape[0]] += perc_buf * np.float32(0.45)

    delay_engine = GranularMicroDelay(
        grain_min_ms=25.0,
        grain_max_ms=90.0,
        density=19.0,
        delay_min_ms=45.0,
        delay_max_ms=360.0,
        pitch_ratios=(0.5, 1.0, 1.5, 2.0),
        pitch_weights=(0.24, 0.34, 0.24, 0.18),
        stereo_drift=0.78,
        drift_rate_hz=0.19,
        feedback=0.30,
        mix=1.0,
        highpass_hz=210.0,
        lowpass_hz=7600.0,
        seed=seed,
        sample_rate=SAMPLE_RATE,
    )
    clouds = delay_engine.process(feed, wet_only=True)
    clouds = stereo_width_sculpt(
        clouds, sub_mono_hz=180.0, mid_width=1.28, high_width=1.45, sample_rate=SAMPLE_RATE
    )
    return clouds.astype(np.float32)


# ---------------------------------------------------------------------------
# 6. Filtered Metallic Wind / Conduit Drone (`industrial_air`)
# ---------------------------------------------------------------------------


def industrial_air_loop(  # pylint: disable=too-many-locals
    bars: int = 4,
    *,
    mode: str = "wind",
    seed: int = 9501,
) -> np.ndarray:
    """Render filtered metallic wind/conduit drone (synth_dark_drone_pad + formant_filter_morph)."""
    n_bars = max(1, int(bars))
    total_samples = n_bars * SAMPLES_PER_BAR
    buf = make_stereo_buffer(total_samples)
    rng = np.random.default_rng(int(seed))
    m_key = str(mode).strip().lower()

    bar_dur_s = SAMPLES_PER_BAR / float(SAMPLE_RATE)
    formant_pairs = {
        "wind": ("dark", "hollow"),
        "conduit": ("hollow", "metal"),
        "hollow": ("oo", "dark"),
        "stream": ("oo", "eh"),
    }
    st_a, st_b = formant_pairs.get(m_key, ("dark", "hollow"))

    # Modal D -> C/D -> Am7/D -> Gsus2/D atmospheric drone bed
    for b_idx in range(n_bars):
        _, chord_notes = CHORD_PROGRESSION_4BAR[b_idx % len(CHORD_PROGRESSION_4BAR)]
        freqs = [freq_of(n) for n in chord_notes]
        pad = synth_dark_drone_pad(
            freqs,
            duration=bar_dur_s * 1.06,
            start_cutoff_hz=320.0 if m_key == "hollow" else 420.0,
            end_cutoff_hz=760.0 if m_key == "hollow" else 1180.0,
            sample_rate=SAMPLE_RATE,
        )
        pad = highpass_filter(pad, cutoff_hz=155.0, order=2, sample_rate=SAMPLE_RATE)
        mix_into(buf, pad, b_idx * SAMPLES_PER_BAR, gain=0.62)

    # Filtered metallic desert wind / resonant conduit hiss
    t = np.arange(total_samples, dtype=np.float64) / float(SAMPLE_RATE)
    gust = (
        0.55
        + 0.30 * np.sin(2.0 * np.pi * 0.14 * t + 0.4)
        + 0.15 * np.sin(2.0 * np.pi * 0.37 * t + 1.9)
    ).astype(np.float32)
    wind_l = bandpass_filter(
        rng.standard_normal(total_samples).astype(np.float32),
        340.0,
        2400.0,
        order=2,
        sample_rate=SAMPLE_RATE,
    )
    wind_r = bandpass_filter(
        rng.standard_normal(total_samples).astype(np.float32),
        390.0,
        2750.0,
        order=2,
        sample_rate=SAMPLE_RATE,
    )
    wind_st = np.column_stack((wind_l * gust, wind_r * gust)).astype(np.float32)

    merged = (buf + wind_st * np.float32(0.18 if m_key != "wind" else 0.24)).astype(np.float32)
    morphed = formant_filter_morph(
        merged,
        start_state=st_a,
        end_state=st_b,
        q_factor=4.2,
        mix=0.72,
        curve="arch",
        dry_highpass_hz=150.0,
        sample_rate=SAMPLE_RATE,
    )
    morphed = stereo_width_sculpt(
        morphed, sub_mono_hz=160.0, mid_width=1.22, high_width=1.36, sample_rate=SAMPLE_RATE
    )
    return soft_clip(morphed, drive=1.10).astype(np.float32)
