# SPDX-License-Identifier: CC-BY-SA-4.0
# Copyright 2026 Dustin Massop
"""Abyssal Pulse patterns: 140 BPM half-time dubstep drums, LFO wobbles, FM growls & sparse motif."""

from __future__ import annotations

import numpy as np

from groovebox import (
    CallResponseSequencer,
    PatternMutator,
    PhraseSlot,
    StepEvent,
    VelocityRoundRobinVoice,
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
    effect_dotted_delay,
    effect_reverse_swell,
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
    synth_soft_bell_pluck,
    synth_sub_bass,
    synth_warm_minor_pad,
    to_stereo,
    transient_shaper,
)
from tracks.abyssal_pulse.config import (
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
# 1. Heavy 140 BPM Half-Time Dubstep Drum Voices
# ---------------------------------------------------------------------------


def synth_dubstep_kick(
    duration: float = 0.26,
    drive: float = 2.3,
    seed: int = 9101,
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    """Chest-thumping 140 BPM dubstep sub kick tuned to F1 (162 -> 43.65 Hz)."""
    n = max(1, int(duration * sample_rate))
    t = np.arange(n, dtype=np.float64) / float(sample_rate)
    rng = np.random.default_rng(seed)

    # Fast punchy exponential drop into deep F1 (43.65 Hz) chest fundamental
    sweep_s = 0.036
    prog = np.clip(t / sweep_s, 0.0, 1.0)
    f_env = 43.65 + (162.0 - 43.65) * np.exp(-5.4 * prog)
    f_env = np.where(t >= sweep_s, 43.65, f_env)
    phase = 2.0 * np.pi * np.cumsum(f_env) / float(sample_rate)
    body = np.sin(phase)

    # Crisp beater attack click + tiny top-end knock
    click = np.sin(2.0 * np.pi * 2100.0 * t) * np.exp(-t / 0.0024) * 0.34
    snap_raw = highpass_filter(
        rng.standard_normal(n).astype(np.float32), 2400.0, order=2, sample_rate=sample_rate
    )
    snap = snap_raw * np.exp(-t / 0.0020).astype(np.float32) * np.float32(0.18)

    amp = np.exp(-t / 0.095) * np.minimum(1.0, t / 0.0009)
    fade_len = min(n, int(0.015 * sample_rate))
    if fade_len > 0:
        amp[-fade_len:] *= np.linspace(1.0, 0.0, fade_len)

    raw = ((body * 0.96 + click) * amp).astype(np.float32) + snap
    return (soft_clip(raw, drive=drive) * np.float32(0.96)).astype(np.float32)


def synth_dubstep_snare(
    duration: float = 0.36,
    tone_hz: float = 205.0,
    cavernous: bool = True,
    seed: int = 9201,
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    """Cavernous, snappy half-time dubstep snare: 205->142 Hz punch + wide dark tail."""
    actual_dur = duration if cavernous else min(duration, 0.17)
    n = max(1, int(actual_dur * sample_rate))
    t = np.arange(n, dtype=np.float64) / float(sample_rate)
    rng = np.random.default_rng(seed)

    # Thick punchy chest shell drop (205 -> 142 Hz)
    f_body = 142.0 + (tone_hz - 142.0) * np.exp(-t / 0.015)
    phase = 2.0 * np.pi * np.cumsum(f_body) / float(sample_rate)
    body = (
        np.sin(phase) * np.exp(-t / 0.052)
        + 0.28 * np.sin(2.0 * phase) * np.exp(-t / 0.022)
    ).astype(np.float32)

    # Crisp metallic crack + gritty noise tail
    noise = rng.standard_normal(n).astype(np.float32)
    crack = biquad_bandpass(noise, center_hz=2350.0, q_factor=1.35, sample_rate=sample_rate)
    wire = bandpass_filter(noise, 1450.0, 10200.0, order=2, sample_rate=sample_rate)

    core = (
        body * np.float32(0.86)
        + crack * np.exp(-t / 0.026).astype(np.float32) * np.float32(0.68)
        + wire * np.exp(-t / 0.072).astype(np.float32) * np.float32(0.76)
    )
    attack = np.minimum(1.0, t / 0.0005).astype(np.float32)
    dry_mono = soft_clip(core * attack, drive=2.25)

    if not cavernous:
        fade_len = min(n, int(0.012 * sample_rate))
        if fade_len > 0:
            dry_mono[-fade_len:] *= np.linspace(1.0, 0.0, fade_len, dtype=np.float32)
        return (dry_mono * np.float32(0.90)).astype(np.float32)

    # Add cavernous dark stereo reverb tail to the beat-3 half-time snare
    stereo = to_stereo(dry_mono, pan=0.0)
    tail = stereo_reverb_swell(
        stereo,
        wet_curve=0.40,
        feedback=0.76,
        damp=0.50,
        sample_rate=sample_rate,
    )
    tail = highpass_filter(tail, cutoff_hz=135.0, order=2, sample_rate=sample_rate)
    out = stereo * np.float32(0.84) + tail * np.float32(0.48)
    fade_len = min(n, int(0.028 * sample_rate))
    if fade_len > 0:
        out[-fade_len:] *= np.linspace(1.0, 0.0, fade_len, dtype=np.float32)[:, np.newaxis]
    return (soft_clip(out, drive=1.4) * np.float32(0.92)).astype(np.float32)


def synth_dubstep_hat(
    duration: float = 0.052,
    is_open: bool = False,
    seed: int = 9301,
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    """Dark, crisp metallic dubstep hi-hat (> 6.2 kHz) for swung shuffles."""
    actual_dur = max(0.24, duration) if is_open else max(0.030, duration)
    n = max(1, int(actual_dur * sample_rate))
    t = np.arange(n, dtype=np.float64) / float(sample_rate)
    rng = np.random.default_rng(seed)

    metal = np.zeros(n, dtype=np.float64)
    for mf in (284.1, 419.7, 563.2, 774.8, 1028.5, 1384.0):
        metal += np.sign(np.sin(2.0 * np.pi * mf * t))
    metal /= 6.0

    noise = rng.standard_normal(n)
    raw = (0.44 * metal + 0.56 * noise).astype(np.float32)
    crisp = highpass_filter(raw, 6200.0, order=3, sample_rate=sample_rate)
    crisp = lowpass_filter(crisp, 15800.0, order=2, sample_rate=sample_rate)

    tau = 0.105 if is_open else min(0.020, actual_dur * 0.36)
    env = np.exp(-t / tau) * np.minimum(1.0, t / 0.0006)
    fade_len = min(n, int(0.008 * sample_rate))
    if fade_len > 0:
        env[-fade_len:] *= np.linspace(1.0, 0.0, fade_len)

    return (crisp * env.astype(np.float32) * np.float32(0.56)).astype(np.float32)


# ---------------------------------------------------------------------------
# 2. Layer 1: `drums_dubstep` (Half-Time, Note-Repeat Build, Slice Turnaround)
# ---------------------------------------------------------------------------


def _render_swung_dubstep_hats(
    bars: int,
    *,
    density: str = "drop",
    seed: int = 9310,
) -> np.ndarray:
    """Render swung shuffled dubstep hats via humanize_grid + VelocityRoundRobinVoice + choke."""
    total_n = SAMPLES_PER_BAR * bars
    hat_c_rr = VelocityRoundRobinVoice(
        synth_dubstep_hat(duration=0.048, is_open=False, seed=seed),
        layers=6,
        pitch_cents=10.0,
        lpf_min_hz=3600.0,
        lpf_max_hz=15800.0,
        transient_snap=0.28,
        seed=seed + 11,
    )
    hat_o_rr = VelocityRoundRobinVoice(
        synth_dubstep_hat(duration=0.24, is_open=True, seed=seed + 1),
        layers=4,
        pitch_cents=8.0,
        lpf_min_hz=5200.0,
        lpf_max_hz=15800.0,
        transient_snap=0.22,
        seed=seed + 12,
    )

    step_list: list[int] = []
    meta: list[tuple[bool, float, float]] = []
    for bar_idx in range(bars):
        open_set = (6, 14) if (bar_idx % 2 == 0) else (10, 14)
        for st in range(16):
            if density == "intro" and st not in (0, 2, 4, 6, 8, 10, 12, 14, 15):
                continue
            if density == "drop" and st in (1, 9):
                continue
            is_open = (st in open_set) and (density != "intro" or st == 14)
            if is_open:
                vel = 0.72 if density != "intro" else 0.50
                pan = 0.24 if st < 8 else -0.24
            else:
                vel = 0.84 if (st % 4 == 2) else (0.68 if st % 2 == 0 else 0.40)
                pan = -0.18 if (st % 4 < 2) else 0.18
            step_list.append(bar_idx * 16 + st)
            meta.append((is_open, vel, pan))

    humanized = humanize_grid(
        step_list,
        samples_per_bar=SAMPLES_PER_BAR,
        steps_per_bar=16,
        swing=0.55,
        jitter_ms=2.2,
        seed=seed + 29,
    )
    choke_events: list[tuple[int, np.ndarray, float, float]] = []
    for (pos, vel_mult), (is_open, base_vel, pan) in zip(humanized, meta):
        vel = float(base_vel * vel_mult)
        smp = hat_o_rr.hit(velocity=vel) if is_open else hat_c_rr.hit(velocity=vel)
        choke_events.append((pos, smp, vel, pan))

    return render_choke_group(choke_events, total_samples=total_n, choke_fade_ms=4.5)


def drums_intro_halftime_loop(bars: int = 8, seed: int = 9110) -> np.ndarray:
    """Filtered sparse half-time dubstep intro percussion (Bars 1-16)."""
    kick = synth_dubstep_kick(drive=1.7, seed=seed)
    rim_snare = synth_dubstep_snare(tone_hz=235.0, cavernous=False, seed=seed + 1)
    core_events = [
        StepEvent(0, kick, velocity=0.78),
        StepEvent(8, rim_snare, velocity=0.66, pan=0.04),
        StepEvent(16 + 0, kick, velocity=0.76),
        StepEvent(16 + 8, rim_snare, velocity=0.70, pan=-0.04),
        StepEvent(16 + 14, rim_snare, velocity=0.40, prob=0.80, pan=0.14, condition="2:2"),
    ]
    core = render_step_sequence(
        core_events,
        samples_per_bar=SAMPLES_PER_BAR,
        bars=bars,
        swing=0.54,
        jitter_ms=1.8,
        seed=seed + 20,
    )
    hats = _render_swung_dubstep_hats(bars=bars, density="intro", seed=seed + 40)
    kit = core * np.float32(0.84) + hats * np.float32(0.72)
    return transient_shaper(kit, attack_boost=0.25, sustain_cut=0.20)


def drums_tension_build_8bars(seed: int = 9160) -> np.ndarray:
    """Bars 17-24: MPC render_note_repeat snare ramp (1/4->1/32, Bars 17-23) + 1-bar cutout (Bar 24)."""
    total_n = 8 * SAMPLES_PER_BAR
    buf = make_stereo_buffer(total_n)

    snare_rr = VelocityRoundRobinVoice(
        synth_dubstep_snare(tone_hz=212.0, cavernous=False, seed=seed),
        layers=5,
        pitch_cents=9.0,
        lpf_min_hz=2600.0,
        lpf_max_hz=15500.0,
        transient_snap=0.30,
        seed=seed + 2,
    )
    hat_rr = VelocityRoundRobinVoice(
        synth_dubstep_hat(duration=0.044, is_open=False, seed=seed + 3),
        layers=4,
        pitch_cents=10.0,
        lpf_min_hz=4200.0,
        lpf_max_hz=16000.0,
        seed=seed + 4,
    )

    # Bars 17-23 (28 beats): accelerating MPC note repeat stepping 1/4 -> 1/8 -> 1/8T -> 1/16 -> 1/32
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
        velocity_start=0.42,
        velocity_end=1.02,
        velocity_curve="exp",
        pan=0.0,
        pan_spread=0.22,
        fade_in_ms=1.0,
        fade_out_ms=2.2,
    )
    hat_ramp = render_note_repeat(
        hat_rr,
        samples_per_bar=SAMPLES_PER_BAR,
        rate_stages=(
            (12.0, "1/8"),
            (8.0, "1/8T"),
            (8.0, "1/16"),
        ),
        velocity_start=0.36,
        velocity_end=0.84,
        velocity_curve="linear",
        pan=0.06,
        pan_spread=0.18,
    )

    build_len = 7 * SAMPLES_PER_BAR
    combined = snare_ramp[:build_len] * np.float32(0.96) + hat_ramp[:build_len] * np.float32(0.55)
    # Sweep high-pass upward across the 7-bar ramp so Beat 1 of Drop 1 hits with maximum weight
    hp_curve = np.geomspace(110.0, 1280.0, build_len)
    combined = highpass_sweep(combined, hp_curve, order=2, sample_rate=SAMPLE_RATE)
    buf[:build_len] = transient_shaper(combined, attack_boost=0.38, sustain_cut=0.24)
    # Bar 24 (buf[build_len:]) remains strictly silent 0.0 for dramatic pre-drop suction breath!
    return buf


def drums_dubstep_halftime_loop(
    bars: int = 8,
    heavy: bool = False,
    seed: int = 9120,
) -> np.ndarray:
    """Heavy 140 BPM Half-Time Dubstep Drums: Beat-1 sub kick, Beat-3 cavernous snare & swung hats."""
    kick = synth_dubstep_kick(drive=2.55 if heavy else 2.25, seed=seed)
    snare = synth_dubstep_snare(tone_hz=206.0 if heavy else 198.0, cavernous=True, seed=seed + 1)
    ghost_rr = VelocityRoundRobinVoice(
        synth_dubstep_snare(tone_hz=224.0, cavernous=False, seed=seed + 2),
        layers=5,
        pitch_cents=10.0,
        lpf_min_hz=2200.0,
        lpf_max_hz=12500.0,
        transient_snap=0.25,
        seed=seed + 3,
    )

    # Classic 2-bar half-time dubstep pocket: heavy kick on beat 1 (step 0), huge snare on beat 3 (step 8)
    core_events: list[StepEvent] = [
        # Bar 1 of 2
        StepEvent(0, kick, velocity=1.02),
        StepEvent(8, snare, velocity=1.00),
        StepEvent(14, kick, velocity=0.72, prob=0.70, condition="2:2"),
        # Bar 2 of 2
        StepEvent(16 + 0, kick, velocity=1.02),
        StepEvent(16 + 3, kick, velocity=0.74, condition="not_fill"),
        StepEvent(16 + 8, snare, velocity=1.02),
        StepEvent(16 + 10, kick, velocity=0.86),
        StepEvent(16 + 15, kick, velocity=0.76, condition="fill"),
    ]
    if heavy:
        core_events.append(StepEvent(6, kick, velocity=0.78, condition="2:2"))

    ghost_base: list[StepEvent] = [
        StepEvent(5, ghost_rr, velocity=0.34, prob=0.78, pan=-0.18),
        StepEvent(11, ghost_rr, velocity=0.38, prob=0.82, pan=0.18),
        StepEvent(15, ghost_rr, velocity=0.44, prob=0.80, pan=-0.14, condition="2:2"),
        StepEvent(16 + 5, ghost_rr, velocity=0.36, pan=-0.16),
        StepEvent(16 + 13, ghost_rr, velocity=0.46, pan=0.16, condition="fill"),
        StepEvent(16 + 15, ghost_rr, velocity=0.52, ratchet=2, pan=-0.12, condition="4:4"),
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
        jitter_ms=2.0,
        seed=seed + 70,
    )
    hat_buf = _render_swung_dubstep_hats(
        bars=bars,
        density="heavy" if heavy else "drop",
        seed=seed + 80,
    )

    kit = core_buf + ghost_buf * np.float32(0.76) + hat_buf * np.float32(0.66)
    shaped = transient_shaper(kit, attack_boost=0.38 if heavy else 0.34, sustain_cut=0.22)
    glued = parallel_drum_glue(shaped, threshold_db=-18.0, ratio=4.5, wet=0.36 if heavy else 0.32)
    return glued


def apply_drum_slice_turnaround(bar_audio: np.ndarray) -> np.ndarray:
    """Apply a glitchy Batch 3 slice_and_reverse turnaround fill on a 1-bar drum slice."""
    return slice_and_reverse(
        bar_audio,
        slices=16,
        reverse_indices=(10, 12, 14, 15),
        fade_ms=3.0,
        sample_rate=SAMPLE_RATE,
    )


# ---------------------------------------------------------------------------
# 3. Layer 2: `sub_bass` (Pure Mono < 115 Hz Weighty Sine/Triangle Sub)
# ---------------------------------------------------------------------------


def sub_bass_loop(bars: int = 8, style: str = "drop1") -> np.ndarray:
    """Pure mono (< 115 Hz) weighty sine/triangle sub-bass following half-time wobble LFO."""
    total_n = SAMPLES_PER_BAR * bars
    buf = make_stereo_buffer(total_n)
    cache: dict[tuple[str, str | None, float], np.ndarray] = {}

    for bar_idx in range(bars):
        chord_idx = (bar_idx // 2) % len(BASS_ROOTS)
        next_idx = ((bar_idx + 1) // 2) % len(BASS_ROOTS)
        root = BASS_ROOTS[chord_idx]
        next_root = BASS_ROOTS[next_idx]
        bar_off = bar_idx * SAMPLES_PER_BAR

        if style == "outro":
            notes = ((0, 11.5, None, 0.92),)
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

    # Follow half-time wobble envelope gently via sync_lfo so sub breathes with wobble_bass
    if style in ("drop1", "drop2"):
        sched = (
            ((0.0, "1/4"), (2.0, "1/8T"), (4.0, "1/2"), (6.0, "1/4"))
            if style == "drop1"
            else ((0.0, "1/8T"), (2.0, "1/2"), (4.0, "1/8T"), (6.0, "1/4"))
        )
        lfo = sync_lfo(total_n, SAMPLES_PER_BAR, sched, shape="sine", bipolar=False, phase_offset=-0.25)
        wobble_env = (np.float32(0.72) + np.float32(0.28) * lfo).astype(np.float32)
        mono = (mono * wobble_env).astype(np.float32)

    clean = lowpass_filter(mono, cutoff_hz=110.0, order=4, sample_rate=SAMPLE_RATE)
    peak = float(np.max(np.abs(clean)))
    if peak > 1e-5:
        clean = (clean * np.float32(0.86 / peak)).astype(np.float32)
    return np.column_stack((clean, clean)).astype(np.float32)


def sub_bass_pre_drop_1bar() -> np.ndarray:
    """Bar 24 dramatic downward F2 -> D1 sub-drop before Drop 1 impact."""
    n = SAMPLES_PER_BAR
    t = np.arange(n, dtype=np.float64) / float(SAMPLE_RATE)
    dur_s = n / float(SAMPLE_RATE)
    # 72% sub-drop dive, then crisp silence breath before Beat 1 of Drop 1!
    dive_n = int(n * 0.76)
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
# 4. Layers 3 & 4: `wobble_bass` (Voice A) + `fm_growl_stab` (Voice B)
#    Alternated cleanly via `CallResponseSequencer` with explicit rests!
# ---------------------------------------------------------------------------


def _apply_lfo_wobble_filter(
    audio: np.ndarray,
    lfo_curve: np.ndarray,
    *,
    lp_min_hz: float = 210.0,
    lp_max_hz: float = 2300.0,
    resonance: float = 0.56,
    vowel_mix: float = 0.48,
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    """50% overlap-add Hann-windowed LFO-driven resonant LPF + dual vowel-formant sweep."""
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

        # Resonant low-pass cutoff sweeps exponentially with sync_lfo
        lp_hz = lp_min_hz * ((lp_max_hz / lp_min_hz) ** mod)
        lp_sig = resonant_lowpass(w_seg, cutoff_hz=lp_hz, resonance=resonance, sample_rate=sample_rate)

        # Complementary dual vowel/formant sweep ("oo" -> "ah" -> "ya")
        f1_hz = 270.0 * ((840.0 / 270.0) ** mod)
        f2_hz = 780.0 * ((2250.0 / 780.0) ** mod)
        form1 = biquad_bandpass(w_seg, center_hz=f1_hz, q_factor=3.2, sample_rate=sample_rate)
        form2 = biquad_bandpass(w_seg, center_hz=f2_hz, q_factor=3.8, sample_rate=sample_rate)
        vowel = form1 * np.float32(0.62) + form2 * np.float32(0.45)

        # Combine resonant LPF + vowel formant + gentle amplitude wobble pocket
        amp_mod = np.float32(0.32 + 0.68 * (mod ** 0.75))
        shaped = (lp_sig * np.float32(1.0 - 0.35 * vowel_mix) + vowel * np.float32(vowel_mix)) * amp_mod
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
    """Rich harmonic saw + PWM + FM-grit carrier feeding the sync_lfo wobble filter."""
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
        pwm = np.where(frac < 0.32, 1.0, -1.0)
        fm_grit = np.sin(2.0 * np.pi * phase + 1.6 * np.sin(4.0 * np.pi * phase))
        voice = (0.50 * saw + 0.28 * pwm + 0.22 * fm_grit).astype(np.float32)
        mix_into(stereo, voice, 0, gain=0.30, pan=pan)

    env = adsr_envelope(
        n,
        attack_s=min(0.014, duration_s * 0.10),
        decay_s=min(0.12, duration_s * 0.25),
        sustain=0.84,
        release_s=min(0.025, duration_s * 0.15),
        sample_rate=sample_rate,
    )
    return soft_clip(stereo * env[:, np.newaxis], drive=2.6 if aggressive else 2.1)


def _synth_fm_growl_hit(
    freq_hz: float,
    duration_s: float,
    *,
    mod_ratio: float = 2.0,
    fm_index_peak: float = 5.2,
    glide_down_st: float = -3.0,
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    """Metallic FM + Reese dubstep growl stab with vowel formant bite & stereo spread."""
    n = max(16, int(round(duration_s * sample_rate)))
    u = np.linspace(0.0, 1.0, n, dtype=np.float64)

    # Subtle menacing downward pitch growl
    pitch_mult = 2.0 ** ((glide_down_st * np.power(u, 1.4)) / 12.0)
    f_curve = freq_hz * pitch_mult
    car_phase = 2.0 * np.pi * np.cumsum(f_curve) / float(sample_rate)
    mod_phase = 2.0 * np.pi * np.cumsum(f_curve * mod_ratio) / float(sample_rate)
    mod2_phase = 2.0 * np.pi * np.cumsum(f_curve * (mod_ratio * 1.5)) / float(sample_rate)

    # FM index blooms then snaps back for vocal "yoi/rah" metallic bite
    idx_env = fm_index_peak * np.sin(np.pi * np.power(u, 0.72)) + 0.9
    fm_l = np.sin(car_phase + idx_env * np.sin(mod_phase) + 0.45 * idx_env * np.sin(mod2_phase))
    fm_r = np.sin(
        car_phase * 1.0035
        + 0.35
        + idx_env * np.sin(mod_phase * 1.002 + 0.22)
        + 0.45 * idx_env * np.sin(mod2_phase * 0.998)
    )
    stereo = np.column_stack((fm_l, fm_r)).astype(np.float32)

    # Dynamic vowel formant + metallic presence via multiband split
    lfo_shape = (np.sin(np.pi * np.power(u, 0.8))).astype(np.float32)
    growl = _apply_lfo_wobble_filter(
        stereo,
        lfo_shape,
        lp_min_hz=320.0,
        lp_max_hz=3200.0,
        resonance=0.62,
        vowel_mix=0.64,
        sample_rate=sample_rate,
    )
    _, mid_b, high_b = multiband_split(growl, low_hz=125.0, high_hz=2600.0, sample_rate=sample_rate)
    rebuilt = soft_clip(mid_b * np.float32(1.35), drive=2.6) + soft_clip(
        high_b * np.float32(1.45), drive=2.2
    )

    env = adsr_envelope(
        n,
        attack_s=min(0.012, duration_s * 0.12),
        decay_s=min(0.14, duration_s * 0.35),
        sustain=0.72,
        release_s=min(0.032, duration_s * 0.22),
        sample_rate=sample_rate,
    )
    return (rebuilt * env[:, np.newaxis] * np.float32(0.88)).astype(np.float32)


def _enhance_mid_bass_multiband_stereo(
    audio: np.ndarray,
    *,
    mid_width: float = 1.18,
    high_width: float = 1.40,
    aggressive: bool = False,
) -> np.ndarray:
    """Carve >120 Hz, excite mid/high bands via multiband_split & widen via stereo_width_sculpt."""
    carved = highpass_filter(audio, cutoff_hz=120.0, order=3, sample_rate=SAMPLE_RATE)
    _, mid_b, high_b = multiband_split(carved, low_hz=125.0, high_hz=2800.0, sample_rate=SAMPLE_RATE)
    if aggressive:
        shaped = soft_clip(mid_b * np.float32(1.28), drive=2.4) + soft_clip(
            high_b * np.float32(1.32), drive=2.0
        )
    else:
        shaped = mid_b * np.float32(1.06) + soft_clip(high_b * np.float32(1.16), drive=1.6)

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


def render_bass_call_response_drop1(
    bars: int = 8,
    seed: int = 9510,
) -> tuple[np.ndarray, np.ndarray]:
    """Drop 1: 1-bar CallResponseSequencer trading LFO wobble_bass (A) & fm_growl_stab (B)."""
    total_n = bars * SAMPLES_PER_BAR
    raw_wobble = make_stereo_buffer(total_n)

    # Voice A carrier: F2 -> F2 -> Db2 -> C2 locked to 8-bar F-minor progression
    for bar_idx in range(bars):
        chord_idx = (bar_idx // 2) % len(BASS_ROOTS)
        root_hz = freq_of(BASS_ROOTS[chord_idx]) * 2.0
        bar_off = bar_idx * SAMPLES_PER_BAR
        n1 = _synth_wobble_carrier_note(root_hz, step_duration_s(8.0), aggressive=False)
        n2 = _synth_wobble_carrier_note(
            root_hz,
            step_duration_s(7.5),
            slide_to_hz=root_hz * (1.189 if bar_idx % 4 == 0 else 1.0),
            aggressive=False,
        )
        mix_into(raw_wobble, n1, bar_off, gain=0.95)
        mix_into(raw_wobble, n2, bar_off + step_to_sample(8), gain=0.92)

    # Tempo-synced LFO switching cleanly at bar/half-bar boundaries: 1/4 -> 1/8T -> 1/16 -> 1/2
    lfo_drop1 = sync_lfo(
        total_n,
        SAMPLES_PER_BAR,
        rate_schedule=(
            (0.0, "1/4"),
            (0.5, "1/8T"),
            (2.0, "1/8"),
            (2.5, "1/16"),
            (4.0, "1/2"),
            (4.5, "1/8T"),
            (6.0, "1/4"),
            (6.5, "1/16"),
        ),
        shape="sine",
        bipolar=False,
        phase_offset=-0.25,
        seed=seed,
    )
    wobble_full = _apply_lfo_wobble_filter(
        raw_wobble,
        lfo_drop1,
        lp_min_hz=200.0,
        lp_max_hz=2250.0,
        resonance=0.58,
        vowel_mix=0.48,
    )
    wobble_full = _enhance_mid_bass_multiband_stereo(
        wobble_full, mid_width=1.18, high_width=1.40, aggressive=False
    )

    # Voice B callable: spacious metallic FM growl stabs inside each response slot
    def _voice_b_growl(slot: PhraseSlot) -> np.ndarray:
        seg_len = slot.end_sample - slot.start_sample
        out = make_stereo_buffer(seg_len)
        bar_idx = int(slot.start_beat // 4.0)
        chord_idx = (bar_idx // 2) % len(BASS_ROOTS)
        root_hz = freq_of(BASS_ROOTS[chord_idx]) * 2.0
        beat_n = SAMPLES_PER_BAR // 4

        # Generous space between stabs: punchy hit on beat 1 + metallic answer on beat 2.5
        h1 = _synth_fm_growl_hit(
            root_hz,
            duration_s=step_duration_s(4.5),
            mod_ratio=2.0 if (slot.cycle_index % 2 == 0) else 3.0,
            fm_index_peak=5.0,
            glide_down_st=-2.5,
        )
        h2 = _synth_fm_growl_hit(
            root_hz * (1.189 if (slot.cycle_index % 2 == 0) else 1.498),
            duration_s=step_duration_s(3.2),
            mod_ratio=1.5,
            fm_index_peak=5.6,
            glide_down_st=-4.0,
        )
        mix_into(out, h1, 0, gain=0.96)
        mix_into(out, h2, int(round(1.75 * beat_n)), gain=0.90)
        return _enhance_mid_bass_multiband_stereo(
            out, mid_width=1.22, high_width=1.44, aggressive=False
        )

    # 1-bar call (3.5 beats) -> 0.5-beat breath -> 1-bar response (3.5 beats) -> 0.5-beat breath
    seq = CallResponseSequencer(
        SAMPLES_PER_BAR,
        call_beats=3.5,
        rest_after_call_beats=0.5,
        response_beats=3.5,
        rest_after_response_beats=0.5,
        crossfade_ms=5.0,
    )
    wobble_stem, growl_stem, _ = seq.render_alternation(wobble_full, _voice_b_growl, bars=bars)
    return wobble_stem, growl_stem


def render_bass_call_response_drop2(  # pylint: disable=too-many-locals
    bars: int = 8,
    start_bar_global: int = 73,
    seed: int = 9540,
) -> tuple[np.ndarray, np.ndarray]:
    """Drop 2: Triplet & half-bar CallResponseSequencer switchup w/ PatternMutator & note repeat."""
    total_n = bars * SAMPLES_PER_BAR
    raw_wobble = make_stereo_buffer(total_n)

    # PatternMutator evolves a 2-bar F-minor bass riff into syncopated Drop 2 switchups
    mutator = PatternMutator(steps_per_bar=16, harmony=HARMONY_TRACK, seed=seed)
    base_riff: list[StepEvent] = [
        StepEvent(0, note_to_midi("F2"), velocity=1.00, duration_steps=6.5),
        StepEvent(8, note_to_midi("Ab2"), velocity=0.94, duration_steps=7.0),
        StepEvent(16 + 0, note_to_midi("F2"), velocity=1.00, duration_steps=6.0),
        StepEvent(16 + 8, note_to_midi("C3"), velocity=0.96, duration_steps=4.5, condition="not_fill"),
        StepEvent(16 + 12, note_to_midi("Eb2"), velocity=1.02, duration_steps=3.5, condition="fill"),
    ]
    evolved = mutator.evolve_pattern(
        base_riff,
        total_bars=bars,
        fill_every=4,
        mutations=("syncopate_shift", "invert_tail"),
        start_bar_global=start_bar_global,
    )
    cache: dict[tuple[int, float], np.ndarray] = {}
    for ev in evolved:
        b_idx, st_in_bar = divmod(ev.step, 16)
        global_bar = start_bar_global + b_idx
        chord_root = note_to_midi(BASS_ROOTS[(b_idx // 2) % len(BASS_ROOTS)]) + 12
        shifted = int(ev.note_or_fn) - note_to_midi("F2") + chord_root
        clamped = int(np.clip(shifted, 36, 55))
        snapped = HARMONY_TRACK.snap_to_harmony(clamped, bar=global_bar, mode="chord_or_scale")
        key = (snapped, ev.duration_steps)
        if key not in cache:
            cache[key] = _synth_wobble_carrier_note(
                midi_to_freq(snapped),
                step_duration_s(ev.duration_steps),
                aggressive=True,
            )
        mix_into(raw_wobble, cache[key], b_idx * SAMPLES_PER_BAR + step_to_sample(st_in_bar), gain=ev.velocity)

    # Heavier Drop 2 LFO: 1/8T triplets & 1/2-bar heavy wobbles with saw_down + sine blend
    lfo_trip = sync_lfo(
        total_n,
        SAMPLES_PER_BAR,
        rate_schedule=(
            (0.0, "1/8T"),
            (1.0, "1/2"),
            (2.0, "1/8T"),
            (3.0, "1/16"),
            (4.0, "1/2"),
            (5.0, "1/8T"),
            (6.0, "1/16"),
            (7.0, "1/8T"),
        ),
        shape="saw_down",
        bipolar=False,
        seed=seed + 5,
    )
    lfo_smooth = sync_lfo(
        total_n,
        SAMPLES_PER_BAR,
        rate_schedule=(
            (0.0, "1/8T"),
            (1.0, "1/2"),
            (2.0, "1/8T"),
            (3.0, "1/16"),
            (4.0, "1/2"),
            (5.0, "1/8T"),
            (6.0, "1/16"),
            (7.0, "1/8T"),
        ),
        shape="sine",
        bipolar=False,
        phase_offset=-0.25,
        seed=seed + 6,
    )
    lfo_drop2 = (np.float32(0.55) * lfo_trip + np.float32(0.45) * lfo_smooth).astype(np.float32)

    wobble_full = _apply_lfo_wobble_filter(
        raw_wobble,
        lfo_drop2,
        lp_min_hz=230.0,
        lp_max_hz=2750.0,
        resonance=0.64,
        vowel_mix=0.58,
    )
    wobble_full = _enhance_mid_bass_multiband_stereo(
        wobble_full, mid_width=1.24, high_width=1.46, aggressive=True
    )

    # Voice B callable: half-bar metallic FM growls + render_note_repeat triplet bass stabs!
    def _voice_b_drop2(slot: PhraseSlot) -> np.ndarray:
        seg_len = slot.end_sample - slot.start_sample
        out = make_stereo_buffer(seg_len)
        bar_idx = int(slot.start_beat // 4.0)
        chord_idx = (bar_idx // 2) % len(BASS_ROOTS)
        root_hz = freq_of(BASS_ROOTS[chord_idx]) * 2.0

        if slot.cycle_index % 2 == 1:
            # Triplet 1/8T metallic stab burst via render_note_repeat!
            stab_hit = _synth_fm_growl_hit(
                root_hz * 1.189,
                duration_s=0.19,
                mod_ratio=3.0,
                fm_index_peak=5.8,
                glide_down_st=-2.0,
            )
            burst = render_note_repeat(
                stab_hit,
                samples_per_bar=SAMPLES_PER_BAR,
                rate_stages=((1.5, "1/8T"),),
                velocity_start=0.86,
                velocity_end=1.02,
                velocity_curve="linear",
                pan_spread=0.20,
            )
            mix_into(out, burst, 0, gain=0.94)
        else:
            hit = _synth_fm_growl_hit(
                root_hz,
                duration_s=step_duration_s(5.5),
                mod_ratio=2.0,
                fm_index_peak=6.2,
                glide_down_st=-4.5,
            )
            mix_into(out, hit, 0, gain=0.98)

        return _enhance_mid_bass_multiband_stereo(
            out, mid_width=1.26, high_width=1.48, aggressive=True
        )

    # Tighter half-bar switchup: 1.75 beats call -> 0.25 beat rest -> 1.75 beats answer -> 0.25 rest
    seq = CallResponseSequencer(
        SAMPLES_PER_BAR,
        call_beats=1.75,
        rest_after_call_beats=0.25,
        response_beats=1.75,
        rest_after_response_beats=0.25,
        crossfade_ms=4.5,
    )
    wobble_stem, growl_stem, _ = seq.render_alternation(wobble_full, _voice_b_drop2, bars=bars)
    return wobble_stem, growl_stem


# ---------------------------------------------------------------------------
# 5. Layer 5: `sparse_motif` (Minimalist 3-Note F-Minor Bell/Pluck Motif)
#    Plays ONLY in Intro, Breakdown & Outro (ZERO melody overkill during Drops!)
# ---------------------------------------------------------------------------

# Strictly minimalist 3-note F-minor motif (F4, Ab4, C5 / G4) across 4-bar phrases!
SPARSE_MOTIF_PHRASE_A: tuple[tuple[int, int, str, float], ...] = (
    (0, 0, "F4", 0.88),
    (1, 8, "Ab4", 0.80),
    (2, 10, "C5", 0.74),
    # Bar 4 is 100% open breathing negative space
)

SPARSE_MOTIF_PHRASE_B: tuple[tuple[int, int, str, float], ...] = (
    (0, 0, "F4", 0.86),
    (1, 8, "Ab4", 0.78),
    (2, 10, "G4", 0.72),
    # Bar 4 is 100% open breathing negative space
)


def sparse_motif_loop(
    bars: int = 8,
    start_bar_global: int = 1,
    outro: bool = False,
) -> np.ndarray:
    """Minimalist, haunting 3-note F-minor bell/pluck motif (F4, Ab4, C5/G4) via HarmonyTrack."""
    total_n = bars * SAMPLES_PER_BAR
    buf = make_stereo_buffer(total_n)
    cache: dict[int, np.ndarray] = {}

    for block_start in range(0, bars, 4):
        phrase = SPARSE_MOTIF_PHRASE_A if ((block_start // 4) % 2 == 0) else SPARSE_MOTIF_PHRASE_B
        for rel_bar, step_in_bar, note_name, vel in phrase:
            b_idx = block_start + rel_bar
            if b_idx >= bars:
                continue
            if outro and b_idx >= bars - 2:
                continue
            global_bar = start_bar_global + b_idx
            midi_raw = note_to_midi(note_name)
            snapped = HARMONY_TRACK.snap_to_harmony(midi_raw, bar=global_bar, mode="chord_or_scale")
            if snapped not in cache:
                bell = synth_soft_bell_pluck(midi_to_freq(snapped), duration=0.72)
                cache[snapped] = lowpass_filter(bell, cutoff_hz=3100.0, order=2, sample_rate=SAMPLE_RATE)
            pan = -0.22 if note_name == "F4" else (0.24 if note_name in ("C5", "G4") else 0.0)
            pos = b_idx * SAMPLES_PER_BAR + step_to_sample(step_in_bar)
            mix_into(buf, cache[snapped], pos, gain=vel, pan=pan)

    echoed = effect_dotted_delay(
        buf,
        bpm=BPM,
        mix=0.40,
        feedback=0.48,
        cutoff_hz=2100.0,
        sample_rate=SAMPLE_RATE,
    )
    carved = highpass_filter(echoed, cutoff_hz=210.0, order=2, sample_rate=SAMPLE_RATE)
    peak = float(np.max(np.abs(carved)))
    if peak > 1e-5:
        carved = (carved * np.float32(0.64 / peak)).astype(np.float32)
    return carved


# ---------------------------------------------------------------------------
# 6. Layer 6: `atmo_pad` (Dark Cinematic Pad + `effect_reverse_swell` Suction)
# ---------------------------------------------------------------------------


def atmo_pad_loop(bars: int = 8, lush: bool = False) -> np.ndarray:
    """Dark cinematic F-minor atmospheric pad (synth_warm_minor_pad + stereo_reverb_swell)."""
    total_n = bars * SAMPLES_PER_BAR
    buf = make_stereo_buffer(total_n)
    chord_dur_s = (2 * SAMPLES_PER_BAR) / float(SAMPLE_RATE)

    for pair_idx in range(0, bars, 2):
        _, chord_notes = CHORD_VOICINGS[(pair_idx // 2) % len(CHORD_VOICINGS)]
        freqs = [freq_of(n_name) for n_name in chord_notes]
        pad = synth_warm_minor_pad(
            freqs,
            duration=chord_dur_s,
            start_cutoff_hz=420.0 if not lush else 540.0,
            end_cutoff_hz=1180.0 if not lush else 1850.0,
        )
        # Subtle breathing amplitude swell
        pad_n = pad.shape[0]
        swell = (0.72 + 0.28 * np.sin(np.pi * np.linspace(0.0, 1.0, pad_n, dtype=np.float32)))
        pad = (pad * swell[:, np.newaxis]).astype(np.float32)
        mix_into(buf, pad, pair_idx * SAMPLES_PER_BAR, gain=0.88 if lush else 0.72)

    washed = stereo_reverb_swell(
        buf,
        wet_curve=0.46 if lush else 0.34,
        feedback=0.82,
        damp=0.44,
        sample_rate=SAMPLE_RATE,
    )
    carved = highpass_filter(washed, cutoff_hz=145.0, order=2, sample_rate=SAMPLE_RATE)
    widened = stereo_width_sculpt(carved, sub_mono_hz=130.0, mid_width=1.15, high_width=1.35)
    target_pk = 0.66 if lush else 0.54
    peak = float(np.max(np.abs(widened)))
    if peak > 1e-5:
        widened = (widened * np.float32(target_pk / peak)).astype(np.float32)
    return widened


def atmo_reverse_suction_1bar(seed: int = 9650) -> np.ndarray:
    """1-bar pre-drop exponential suction swell via effect_reverse_swell(snare + Fm9 chord)."""
    snare_hit = synth_dubstep_snare(duration=0.38, tone_hz=200.0, cavernous=True, seed=seed)
    chord_freqs = [freq_of(n) for n in ("F3", "Ab3", "C4", "G4")]
    chord_hit = synth_warm_minor_pad(
        chord_freqs, duration=0.42, start_cutoff_hz=2600.0, end_cutoff_hz=900.0
    )

    n_src = max(snare_hit.shape[0], chord_hit.shape[0])
    source = make_stereo_buffer(n_src)
    mix_into(source, snare_hit, 0, gain=0.82)
    mix_into(source, chord_hit, 0, gain=0.58)

    swell = effect_reverse_swell(
        source,
        duration_samples=SAMPLES_PER_BAR,
        curve=2.4,
        reverb_tail=True,
        sample_rate=SAMPLE_RATE,
    )
    return highpass_filter(swell, cutoff_hz=130.0, order=2, sample_rate=SAMPLE_RATE)


__all__ = [
    "SPARSE_MOTIF_PHRASE_A",
    "SPARSE_MOTIF_PHRASE_B",
    "apply_drum_slice_turnaround",
    "atmo_pad_loop",
    "atmo_reverse_suction_1bar",
    "drums_dubstep_halftime_loop",
    "drums_intro_halftime_loop",
    "drums_tension_build_8bars",
    "render_bass_call_response_drop1",
    "render_bass_call_response_drop2",
    "sparse_motif_loop",
    "sub_bass_loop",
    "sub_bass_pre_drop_1bar",
    "synth_dubstep_hat",
    "synth_dubstep_kick",
    "synth_dubstep_snare",
]
