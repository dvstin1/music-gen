# SPDX-License-Identifier: CC-BY-SA-4.0
# Copyright 2026 Dustin Massop
"""Pattern generators for Pacific Meadow (112 BPM, F Dorian Bars 1-64 -> F Lydian Bars 65-96)."""
# pylint: disable=too-many-lines

from __future__ import annotations

import math
from typing import Optional

import numpy as np

from groovebox import (
    AccentFlangerDriveMacro,
    CallResponseSequencer,
    PatternMutator,
    StepEvent,
    TrackerEffectSequencer,
    TrackerStepEvent,
    VelocityRoundRobinVoice,
    humanize_grid,
    sync_lfo,
)
from synth import (
    GranularMicroDelay,
    bus_soft_clip,
    effect_dotted_delay,
    effect_stereo_chorus,
    formant_filter_morph,
    highpass_filter,
    lowpass_filter,
    make_stereo_buffer,
    mix_into,
    morphing_synth_voice,
    parallel_drum_glue,
    resonant_lowpass,
    soft_clip,
    stereo_width_sculpt,
    synth_8bit_click,
    synth_analog_strings,
    synth_dusty_kick,
    synth_fm_bass,
    synth_groovy_mid_bass,
    synth_opl_fm_bell,
    synth_pulse_duty_lead,
    synth_room_snare_rim,
    synth_shaker,
    synth_sub_bass,
    synth_warm_minor_pad,
    synth_wood_xylophone,
    transient_shaper,
)
from tracks.pacific_meadow.config import (
    BPM,
    DORIAN_BASS_FIFTHS_4BAR,
    DORIAN_BASS_ROOTS_4BAR,
    DORIAN_HARMONY,
    DORIAN_PROGRESSION_4BAR,
    LYDIAN_BASS_FIFTHS_4BAR,
    LYDIAN_BASS_ROOTS_4BAR,
    LYDIAN_HARMONY,
    LYDIAN_PROGRESSION_4BAR,
    SAMPLE_RATE,
    SAMPLES_PER_BAR,
    SWING,
    freq_of,
)

CYCLE_BARS: int = 8
FLAT_ACCENTS: tuple[float, ...] = (1.0,) * 16

# ---------------------------------------------------------------------------
# Shared Helpers
# ---------------------------------------------------------------------------


def _step_seconds(steps: float) -> float:
    """Duration in seconds of ``steps`` 16th-note steps at 112 BPM."""
    return steps * SAMPLES_PER_BAR / (16.0 * SAMPLE_RATE)


def _fold_tail(buf: np.ndarray, bars: int) -> np.ndarray:
    """Fold trailing tail back onto the loop head for seamless bar-aligned tiling."""
    body = bars * SAMPLES_PER_BAR
    out = buf[:body].copy()
    tail = buf[body:]
    if tail.shape[0] > 0:
        n = min(tail.shape[0], body)
        out[:n] += tail[:n]
    return out


def _to_mono_stereo(audio: np.ndarray) -> np.ndarray:
    """Collapse audio to strictly mono (L == R) stereo float32 buffer."""
    arr = np.asarray(audio, dtype=np.float32)
    mono = arr if arr.ndim == 1 else 0.5 * (arr[:, 0] + arr[:, 1])
    return np.stack((mono, mono), axis=1).astype(np.float32)


def _note_midi(note: str) -> int:
    """Convert a note name to an exact integer MIDI pitch."""
    return int(round(69.0 + 12.0 * math.log2(freq_of(note) / 440.0)))


def _lift_to_band(freq: float, lo: float = 120.0, hi: float = 520.0) -> float:
    """Octave-shift ``freq`` cleanly into the [lo, hi] Hz band."""
    val = float(freq)
    while val < lo:
        val *= 2.0
    while val > hi:
        val *= 0.5
    return val


# ---------------------------------------------------------------------------
# 1. Crisp, Spacious Groove Drums (`drums_groove`)
# ---------------------------------------------------------------------------

_KICK_POCKETS: dict[str, tuple[tuple[int, float], ...]] = {
    "bound_a": ((0, 1.00), (6, 0.72), (10, 0.90)),
    "bound_b": ((0, 1.00), (6, 0.68), (10, 0.88), (14, 0.62)),
    "escape_a": ((0, 1.00), (3, 0.66), (6, 0.78), (10, 0.94), (14, 0.70)),
    "escape_b": ((0, 1.00), (6, 0.80), (8, 0.72), (10, 0.94), (13, 0.64)),
}
_SNARE_HITS: tuple[tuple[int, float], ...] = ((4, 0.88), (12, 0.92))


def _build_groove_kit(seed: int) -> dict[str, VelocityRoundRobinVoice]:
    """Construct round-robin dusty kick & room snare/rim with punchy open character."""
    kick = synth_dusty_kick(
        duration=0.27, start_freq=128.0, end_freq=45.0, sweep_ms=46.0, sample_rate=SAMPLE_RATE
    )
    snare = synth_room_snare_rim(duration=0.20, seed=seed + 11, sample_rate=SAMPLE_RATE)
    rim = highpass_filter(
        synth_room_snare_rim(duration=0.095, seed=seed + 12, sample_rate=SAMPLE_RATE),
        780.0,
        order=2,
        sample_rate=SAMPLE_RATE,
    )
    return {
        "kick": VelocityRoundRobinVoice(
            kick,
            layers=4,
            pitch_cents=5.0,
            lpf_min_hz=1100.0,
            lpf_max_hz=3200.0,
            transient_snap=0.24,
            seed=seed + 1,
        ),
        "snare": VelocityRoundRobinVoice(
            snare,
            layers=4,
            pitch_cents=9.0,
            lpf_min_hz=3200.0,
            lpf_max_hz=10400.0,
            transient_snap=0.22,
            seed=seed + 2,
        ),
        "rim": VelocityRoundRobinVoice(
            rim,
            layers=4,
            pitch_cents=12.0,
            lpf_min_hz=2600.0,
            lpf_max_hz=8400.0,
            transient_snap=0.18,
            seed=seed + 3,
        ),
    }


def drums_groove_loop(  # pylint: disable=too-many-locals,too-many-branches,too-many-statements
    bars: int = 4,
    *,
    mode: str = "bound",
    seed: int = 11201,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Render punchy 0.56-swing drums leaving open air between hits + (kick, snare) triggers.

    Modes: ``intro``, ``bound``, ``foraging``, ``sleep``, ``escape``, ``outro``.
    """
    n_bars = max(1, int(bars))
    total = n_bars * SAMPLES_PER_BAR
    m_key = str(mode).strip().lower()
    kit = _build_groove_kit(seed)

    drums = make_stereo_buffer(total)
    kick_trig = make_stereo_buffer(total)
    snare_trig = make_stereo_buffer(total)

    kick_env = synth_dusty_kick(
        duration=0.18, start_freq=122.0, end_freq=46.0, sweep_ms=34.0, sample_rate=SAMPLE_RATE
    )
    snare_env = synth_room_snare_rim(duration=0.13, seed=seed + 77, sample_rate=SAMPLE_RATE)

    def _place(
        voice: str, entries: list[tuple[int, float]], gain: float, pan: float, seed_off: int
    ) -> None:
        if not entries:
            return
        steps = [row[0] for row in entries]
        timing = humanize_grid(
            steps,
            SAMPLES_PER_BAR,
            steps_per_bar=16,
            swing=SWING,
            jitter_ms=2.2,
            velocity_accents=FLAT_ACCENTS,
            seed=seed + seed_off,
            sample_rate=SAMPLE_RATE,
        )
        for (pos, _), (_, vel) in zip(timing, entries):
            mix_into(drums, kit[voice].hit(vel), pos, gain=gain * vel, pan=pan)
            if voice == "kick":
                mix_into(kick_trig, kick_env, pos, gain=vel)
            elif voice == "snare":
                mix_into(snare_trig, snare_env, pos, gain=vel)

    kicks: list[tuple[int, float]] = []
    snares: list[tuple[int, float]] = []
    rims: list[tuple[int, float]] = []

    for b_idx in range(n_bars):
        base = b_idx * 16
        if m_key == "intro":
            kicks.append((base + 0, 0.72))
            rims.append((base + 12, 0.48))
            if b_idx % 2 == 1:
                kicks.append((base + 10, 0.56))
                rims.append((base + 6, 0.34))
        elif m_key == "sleep":
            kicks.append((base + 0, 0.54))
            if b_idx % 2 == 1:
                rims.append((base + 12, 0.32))
        elif m_key == "outro":
            kicks += [(base + 0, 0.78), (base + 10, 0.54)]
            rims += [(base + 4, 0.44), (base + 12, 0.48)]
        else:
            pat_name = (
                ("escape_a" if b_idx % 2 == 0 else "escape_b")
                if m_key == "escape"
                else ("bound_a" if b_idx % 2 == 0 else "bound_b")
            )
            kicks += [(base + s, v) for s, v in _KICK_POCKETS[pat_name]]
            snares += [(base + s, v) for s, v in _SNARE_HITS]
            if m_key in ("foraging", "escape"):
                rims.append((base + (9 if b_idx % 2 == 0 else 15), 0.36))
                if m_key == "escape" and b_idx % 4 == 3:
                    rims += [(base + 11, 0.40), (base + 14, 0.48)]

    _place("kick", kicks, 0.98, 0.0, 10)
    _place("snare", snares, 0.68, 0.03, 20)
    _place("rim", rims, 0.50, -0.14, 30)

    mode_lift = {"intro": 1.35, "sleep": 1.25, "outro": 1.10}.get(m_key, 1.0)
    drums = drums * np.float32(mode_lift)
    drums = transient_shaper(drums, attack_boost=0.24, sustain_cut=0.18, sample_rate=SAMPLE_RATE)
    drums = parallel_drum_glue(
        drums, threshold_db=-18.5, ratio=3.8, wet=0.26, sample_rate=SAMPLE_RATE
    )
    drums = stereo_width_sculpt(
        drums, sub_mono_hz=115.0, mid_width=1.06, high_width=1.18, sample_rate=SAMPLE_RATE
    )
    return (
        drums.astype(np.float32),
        kick_trig.astype(np.float32),
        snare_trig.astype(np.float32),
    )


# ---------------------------------------------------------------------------
# 2. Granular & Micro-Modulated Ear Candy (`perc_air`)
# ---------------------------------------------------------------------------

_PERC_XYLO_DORIAN: tuple[str, ...] = ("F5", "G5", "Ab5", "C6", "D6")
_PERC_XYLO_LYDIAN: tuple[str, ...] = ("F5", "G5", "A5", "B5", "E6")


def perc_air_loop(  # pylint: disable=too-many-locals
    bars: int = 4,
    *,
    mode: str = "bound",
    harmonic_mode: str = "dorian",
    seed: int = 11301,
) -> np.ndarray:
    """Render sparse high xylophone, shaker & micro-clicks into GranularMicroDelay + wide stereo."""
    n_bars = max(1, int(bars))
    total = n_bars * SAMPLES_PER_BAR
    m_key = str(mode).strip().lower()
    is_lydian = str(harmonic_mode).strip().lower() == "lydian"
    dry = make_stereo_buffer(total)

    xylo_notes = _PERC_XYLO_LYDIAN if is_lydian else _PERC_XYLO_DORIAN
    xylo_rr = [
        VelocityRoundRobinVoice(
            synth_wood_xylophone(
                freq_of(nm),
                duration=0.14,
                velocity=0.80,
                mallet_hardness=0.62,
                decay_s=0.044,
                seed=seed + 40 + idx * 11,
                sample_rate=SAMPLE_RATE,
            ),
            layers=3,
            pitch_cents=10.0,
            lpf_min_hz=3200.0,
            lpf_max_hz=9600.0,
            transient_snap=0.18,
            seed=seed + 60 + idx,
        )
        for idx, nm in enumerate(xylo_notes)
    ]
    shaker_rr = VelocityRoundRobinVoice(
        synth_shaker(duration=0.056, velocity=0.90, seed=seed + 11, sample_rate=SAMPLE_RATE),
        layers=4,
        pitch_cents=14.0,
        lpf_min_hz=4400.0,
        lpf_max_hz=12200.0,
        transient_snap=0.14,
        seed=seed + 1,
    )
    click_rr = VelocityRoundRobinVoice(
        highpass_filter(
            synth_8bit_click(pitch_hz=3400.0, duration=0.022, bits=10, decimate=1),
            cutoff_hz=3200.0,
            order=2,
            sample_rate=SAMPLE_RATE,
        ),
        layers=4,
        pitch_cents=18.0,
        lpf_min_hz=5000.0,
        lpf_max_hz=14500.0,
        transient_snap=0.22,
        seed=seed + 2,
    )

    shaker_entries: list[tuple[int, float]] = []
    click_entries: list[tuple[int, float]] = []
    xylo_entries: list[tuple[int, float]] = []

    for b_idx in range(n_bars):
        base = b_idx * 16
        if m_key == "intro":
            shaker_entries += [(base + s, 0.34) for s in (2, 6, 10, 14)]
            xylo_entries += [(base + 6, 0.42), (base + 14, 0.38)]
        elif m_key == "sleep":
            shaker_entries += [(base + s, 0.22) for s in (6, 14)]
            if b_idx % 2 == 1:
                xylo_entries.append((base + 11, 0.34))
        elif m_key == "escape":
            shaker_entries += [(base + s, 0.48) for s in (2, 6, 10, 14)]
            click_entries += [(base + s, 0.40) for s in (5, 11, 15)]
            xylo_entries += [(base + s, 0.46) for s in (3, 9, 13)]
        elif m_key == "outro":
            shaker_entries += [(base + s, 0.30) for s in (2, 10, 14)]
            xylo_entries.append((base + 11, 0.36))
        else:
            shaker_entries += [(base + s, 0.40) for s in (2, 6, 10, 14)]
            click_entries += [(base + s, 0.34) for s in (7, 15)]
            xylo_entries += [(base + (5 if b_idx % 2 == 0 else 11), 0.44), (base + 14, 0.38)]

    def _scatter(entries: list[tuple[int, float]], kind: str, gain: float, sd: int) -> None:
        if not entries:
            return
        timing = humanize_grid(
            [row[0] for row in entries],
            SAMPLES_PER_BAR,
            steps_per_bar=16,
            swing=SWING,
            jitter_ms=2.6,
            velocity_accents=FLAT_ACCENTS,
            seed=seed + sd,
            sample_rate=SAMPLE_RATE,
        )
        for idx, ((pos, _), (_, vel)) in enumerate(zip(timing, entries)):
            pan = 0.56 if idx % 2 == 0 else -0.56
            if kind == "shaker":
                hit = shaker_rr.hit(vel)
            elif kind == "click":
                hit = click_rr.hit(vel)
            else:
                hit = xylo_rr[idx % len(xylo_rr)].hit(vel)
            mix_into(dry, hit, pos, gain=gain * vel, pan=pan)

    _scatter(shaker_entries, "shaker", 0.54, 21)
    _scatter(click_entries, "click", 0.46, 37)
    _scatter(xylo_entries, "xylo", 0.50, 53)

    # Shimmering 3D granular ear candy leaving the stereo center open for bass & lead
    granular = GranularMicroDelay(
        grain_min_ms=24.0,
        grain_max_ms=74.0,
        density=16.0,
        delay_min_ms=40.0,
        delay_max_ms=270.0,
        pitch_ratios=(0.5, 1.0, 1.5, 2.0),
        pitch_weights=(0.18, 0.38, 0.24, 0.20),
        stereo_drift=0.84,
        drift_rate_hz=0.24,
        feedback=0.22,
        mix=0.35,
        highpass_hz=420.0,
        lowpass_hz=9600.0,
        seed=seed + 89,
        sample_rate=SAMPLE_RATE,
    )
    out = granular.process(dry)
    out = highpass_filter(out, cutoff_hz=360.0, order=2, sample_rate=SAMPLE_RATE)
    out = stereo_width_sculpt(
        out, sub_mono_hz=260.0, mid_width=1.28, high_width=1.48, sample_rate=SAMPLE_RATE
    )
    return soft_clip(out, drive=1.08).astype(np.float32)


# ---------------------------------------------------------------------------
# 3. Effected Groovy Bassline: `sub_bass` (<115 Hz Mono) + `groove_bass`
# ---------------------------------------------------------------------------

_BASS_GROOVE_MAIN: tuple[tuple[int, str, float, float], ...] = (
    (0, "root", 2.4, 0.96),
    (3, "fifth", 1.8, 0.78),
    (6, "octave", 1.8, 0.84),
    (8, "root", 1.8, 0.88),
    (10, "fifth", 2.0, 0.82),
    (13, "octave", 1.5, 0.76),
    (14, "fifth", 1.6, 0.74),
)
_BASS_GROOVE_ESCAPE: tuple[tuple[int, str, float, float], ...] = (
    (0, "root", 2.0, 1.00),
    (2, "octave", 1.5, 0.82),
    (4, "fifth", 1.6, 0.84),
    (6, "octave", 1.8, 0.88),
    (8, "root", 1.8, 0.94),
    (10, "fifth", 1.8, 0.86),
    (12, "octave", 1.6, 0.88),
    (14, "fifth", 1.8, 0.82),
)


def _bass_role_freq(
    b_idx: int, role: str, *, harmonic_mode: str = "dorian", for_mid: bool = False
) -> float:
    """Resolve Root, 5th, or Octave frequency locked to F Dorian or F Lydian progression."""
    is_lydian = str(harmonic_mode).strip().lower() == "lydian"
    roots = LYDIAN_BASS_ROOTS_4BAR if is_lydian else DORIAN_BASS_ROOTS_4BAR
    fifths = LYDIAN_BASS_FIFTHS_4BAR if is_lydian else DORIAN_BASS_FIFTHS_4BAR
    root = freq_of(roots[b_idx % 4])
    fifth = freq_of(fifths[b_idx % 4])
    if role == "root":
        f = root
    elif role == "fifth":
        f = fifth
    else:
        f = root * 2.0
    if for_mid:
        return _lift_to_band(f * 2.0, lo=120.0, hi=520.0)
    while f > 106.0:
        f *= 0.5
    return f


def sub_bass_loop(  # pylint: disable=too-many-locals
    bars: int = 8,
    *,
    mode: str = "main",
    harmonic_mode: str = "dorian",
    seed: int = 11401,
) -> np.ndarray:
    """Render strictly mono <115 Hz bouncy Root-5th-Octave syncopated sub bass."""
    n_bars = max(1, int(bars))
    buf = make_stereo_buffer((n_bars + 1) * SAMPLES_PER_BAR)
    m_key = str(mode).strip().lower()

    for b_idx in range(n_bars):
        if m_key == "sleep":
            entries = ((0, "root", 10.0, 0.80),)
        elif m_key == "escape":
            entries = _BASS_GROOVE_ESCAPE
        else:
            entries = _BASS_GROOVE_MAIN

        timing = humanize_grid(
            [b_idx * 16 + row[0] for row in entries],
            SAMPLES_PER_BAR,
            steps_per_bar=16,
            swing=SWING,
            jitter_ms=1.6,
            velocity_accents=FLAT_ACCENTS,
            seed=seed + b_idx * 11,
            sample_rate=SAMPLE_RATE,
        )
        for (pos, _), (step, role, dur_steps, vel) in zip(timing, entries):
            freq = _bass_role_freq(b_idx, role, harmonic_mode=harmonic_mode, for_mid=False)
            note = synth_sub_bass(
                freq,
                _step_seconds(dur_steps),
                attack_s=0.008 if m_key != "sleep" else 0.016,
                punch_start_hz=freq * 1.45 if step == 0 and m_key != "sleep" else None,
                punch_ms=18.0,
                sample_rate=SAMPLE_RATE,
            )
            mix_into(buf, _to_mono_stereo(note), pos, gain=0.92 * vel)

    folded = _fold_tail(buf, n_bars)
    folded = lowpass_filter(folded, cutoff_hz=112.0, order=4, sample_rate=SAMPLE_RATE)
    return _to_mono_stereo(folded)


def groove_bass_loop(  # pylint: disable=too-many-locals
    bars: int = 8,
    *,
    mode: str = "main",
    harmonic_mode: str = "dorian",
    seed: int = 11402,
) -> np.ndarray:
    """Render active 115-650 Hz FM/groovy mid-bass shaped by AccentFlangerDriveMacro."""
    n_bars = max(1, int(bars))
    buf = make_stereo_buffer((n_bars + 1) * SAMPLES_PER_BAR)
    m_key = str(mode).strip().lower()

    for b_idx in range(n_bars):
        if m_key == "sparse":
            entries = ((0, "root", 2.5, 0.72), (6, "octave", 2.0, 0.68), (10, "fifth", 2.2, 0.70))
        elif m_key == "escape":
            entries = _BASS_GROOVE_ESCAPE
        else:
            entries = _BASS_GROOVE_MAIN

        timing = humanize_grid(
            [b_idx * 16 + row[0] for row in entries],
            SAMPLES_PER_BAR,
            steps_per_bar=16,
            swing=SWING,
            jitter_ms=2.0,
            velocity_accents=FLAT_ACCENTS,
            seed=seed + b_idx * 17,
            sample_rate=SAMPLE_RATE,
        )
        for idx, ((pos, _), (_, role, dur_steps, vel)) in enumerate(zip(timing, entries)):
            f_hz = _bass_role_freq(b_idx, role, harmonic_mode=harmonic_mode, for_mid=True)
            dur_s = _step_seconds(dur_steps)
            fm = synth_fm_bass(
                f_hz,
                duration=dur_s,
                mod_ratio=1.0,
                mod_index=2.6 if m_key != "escape" else 3.2,
                mod_decay_s=0.055,
                cutoff_hz=640.0,
                sub_mix=0.08,
                velocity=vel,
                seed=seed + b_idx * 31 + idx,
                sample_rate=SAMPLE_RATE,
            )
            groovy = synth_groovy_mid_bass(
                f_hz, duration=dur_s, cutoff_hz=620.0, sample_rate=SAMPLE_RATE
            )
            n = min(fm.shape[0], groovy.shape[0])
            blended = (fm[:n] * np.float32(0.56) + groovy[:n] * np.float32(0.44)).astype(np.float32)
            mix_into(buf, blended, pos, gain=0.84 * vel, pan=-0.05 if idx % 2 == 0 else 0.05)

    out = _fold_tail(buf, n_bars)
    out = highpass_filter(out, cutoff_hz=118.0, order=3, sample_rate=SAMPLE_RATE)
    out = lowpass_filter(out, cutoff_hz=650.0, order=3, sample_rate=SAMPLE_RATE)

    macro = AccentFlangerDriveMacro(
        SAMPLES_PER_BAR,
        rate_schedule="1/4" if m_key != "escape" else "1/8",
        lfo_shape="triangle",
        flanger_base_ms=2.6,
        flanger_depth_ms=3.2,
        flanger_feedback=0.30,
        flanger_mix=0.28,
        bp_low_hz=180.0,
        bp_high_hz=640.0,
        bp_mix=0.22,
        drive_start=1.18,
        drive_end=1.42 if m_key != "escape" else 1.65,
        drive_curve="linear",
        seed=seed + 99,
        sample_rate=SAMPLE_RATE,
    )
    out = macro.apply(out, wet=0.45 if m_key != "sparse" else 0.25)
    out = highpass_filter(out, cutoff_hz=115.0, order=2, sample_rate=SAMPLE_RATE)
    out = lowpass_filter(out, cutoff_hz=660.0, order=2, sample_rate=SAMPLE_RATE)
    return out.astype(np.float32)


def bass_bus_process(sub: np.ndarray, groove: np.ndarray) -> np.ndarray:
    """Glue sub_bass and groove_bass via bus_soft_clip and strict <115 Hz mono sculpting."""
    bus = bus_soft_clip(sub, groove, sub_gain=1.30, mid_gain=0.48, drive=1.30)
    return stereo_width_sculpt(
        bus, sub_mono_hz=115.0, mid_width=1.10, high_width=1.16, sample_rate=SAMPLE_RATE
    ).astype(np.float32)


# ---------------------------------------------------------------------------
# 4. Expressive 4-Bar Call-and-Response `synth_lead` & Glassy `arp_synth`
# ---------------------------------------------------------------------------

# Format: (bar_in_4, step_in_bar, note, dur_steps, vel, effect, pan)
# Strong rhythmic contrast: dotted-8th (dur=3) + 16th pickup (step 3) + wide portamento leaps,
# leaving 1.75 beats (steps 9..15) of clean breathing space at the end of every 2-bar phrase.

# F Dorian (Bars 1-64): signature Root -> 5th -> minor 7th -> octave leap (F4->C5->Eb5->F5)
DORIAN_LEAD_HOOK_4BAR: tuple[tuple[int, int, str, float, float, Optional[str], float], ...] = (
    # Phrase A (Call: Fm9 -> Bb13)
    (0, 0, "F4", 2.9, 0.92, None, -0.08),
    (0, 3, "C5", 1.1, 0.84, "328", 0.08),     # 16th pickup glide up a 5th
    (0, 4, "Eb5", 2.9, 0.90, "332", -0.06),   # Signature minor 7th
    (0, 7, "F5", 2.9, 0.96, "324", 0.12),     # Octave leap peak!
    (0, 10, "D5", 2.0, 0.84, None, -0.06),    # Dorian raised-6th glow
    (0, 12, "C5", 2.6, 0.82, "336", 0.06),
    (1, 0, "D5", 2.9, 0.90, "328", -0.08),
    (1, 3, "C5", 1.1, 0.82, None, 0.06),
    (1, 4, "Bb4", 4.6, 0.88, "334", 0.02),    # Sustained phrase-ending vibrato (rest steps 9..15)
    # Phrase B (Response: Dbmaj7 -> Eb6/9)
    (2, 0, "F4", 2.9, 0.90, None, -0.10),
    (2, 3, "C5", 1.1, 0.84, "328", 0.08),
    (2, 4, "Eb5", 2.6, 0.90, "332", -0.06),
    (2, 7, "F5", 2.6, 0.94, "324", 0.10),
    (2, 10, "Ab5", 2.9, 0.96, "322", -0.08),  # Expressive bVI crest
    (2, 13, "G5", 2.0, 0.84, None, 0.08),
    (3, 0, "F5", 2.9, 0.90, "330", -0.06),
    (3, 3, "Eb5", 1.1, 0.82, None, 0.08),
    (3, 4, "C5", 4.6, 0.88, "334", 0.00),     # Sustained phrase-ending vibrato (rest steps 9..15)
)

# F Lydian (Bars 65-96): brightens to Root -> 5th -> major 7th -> #4th (F4->C5->E5->B5)
LYDIAN_LEAD_HOOK_4BAR: tuple[tuple[int, int, str, float, float, Optional[str], float], ...] = (
    # Phrase A (Call: Fmaj9 -> G/F)
    (0, 0, "F4", 2.9, 0.94, None, -0.08),
    (0, 3, "C5", 1.1, 0.86, "328", 0.08),     # 16th pickup glide up a 5th
    (0, 4, "E5", 2.9, 0.92, "330", -0.06),    # Radiant major 7th
    (0, 7, "B5", 2.9, 0.98, "320", 0.12),     # Triumphant #4th (B) Lydian soar!
    (0, 10, "A5", 2.0, 0.86, None, -0.06),
    (0, 12, "G5", 2.6, 0.84, "336", 0.06),
    (1, 0, "B5", 2.9, 0.94, "324", -0.08),    # Floating #4th over G/F pedal
    (1, 3, "A5", 1.1, 0.84, None, 0.06),
    (1, 4, "G5", 4.6, 0.90, "334", 0.02),     # Sustained floating vibrato (rest steps 9..15)
    # Phrase B (Response: Em7 -> Am9)
    (2, 0, "E4", 2.9, 0.92, None, -0.10),
    (2, 3, "B4", 1.1, 0.86, "328", 0.08),     # 5th leap
    (2, 4, "E5", 2.6, 0.92, "330", -0.06),    # Octave lift
    (2, 7, "B5", 2.8, 0.98, "320", 0.12),     # #4th radiant crest
    (2, 10, "A5", 2.6, 0.90, None, -0.08),
    (2, 13, "G5", 2.0, 0.84, None, 0.08),
    (3, 0, "A5", 2.9, 0.92, "328", -0.06),
    (3, 3, "G5", 1.1, 0.84, None, 0.08),
    (3, 4, "E5", 4.6, 0.90, "334", 0.00),     # Sustained triumphant vibrato (rest steps 9..15)
)

# Glassy FM + formant counter-voice chord tones (3rd, 5th, 7th, 9th) for Bars 2 & 4 rests
ARP_DORIAN_4BAR: tuple[tuple[str, str, str, str], ...] = (
    ("Ab4", "C5", "Eb5", "G5"),   # Fm9
    ("D5", "F5", "Ab5", "C6"),    # Bb13
    ("F5", "Ab5", "C6", "Eb6"),   # Dbmaj7
    ("G4", "Bb4", "C5", "F5"),    # Eb6/9
)
ARP_LYDIAN_4BAR: tuple[tuple[str, str, str, str], ...] = (
    ("A4", "C5", "E5", "G5"),     # Fmaj9
    ("B4", "D5", "G5", "A5"),     # G/F
    ("G4", "B4", "D5", "A5"),     # Em7
    ("C5", "E5", "G5", "B5"),     # Am9
)


def melodic_negative_space_ratio(harmonic_mode: str = "dorian") -> float:
    """Fraction of 16th-note steps in the 4-bar synth_lead hook left as breathing air."""
    hook = LYDIAN_LEAD_HOOK_4BAR if harmonic_mode == "lydian" else DORIAN_LEAD_HOOK_4BAR
    covered = np.zeros(4 * 16, dtype=bool)
    for b_idx, step, _, dur, _, _, _ in hook:
        s0 = b_idx * 16 + step
        s1 = min(64, int(math.ceil(s0 + dur)))
        covered[s0:s1] = True
    return float(1.0 - covered.mean())


def _build_tracker_lead_events(  # pylint: disable=too-many-locals
    n_bars: int,
    *,
    variant: str,
    harmonic_mode: str,
    start_bar_global: int,
    seed: int,
) -> list[TrackerStepEvent]:
    """Expand 4-bar modal hook into TrackerStepEvents with 8th-bar-only PatternMutator fills."""
    is_lydian = str(harmonic_mode).strip().lower() == "lydian"
    hook = LYDIAN_LEAD_HOOK_4BAR if is_lydian else DORIAN_LEAD_HOOK_4BAR
    harmony = LYDIAN_HARMONY if is_lydian else DORIAN_HARMONY
    mutator = PatternMutator(steps_per_bar=16, harmony=harmony, seed=seed)
    rng = np.random.default_rng(seed + 29)
    events: list[TrackerStepEvent] = []

    for bar_idx in range(n_bars):
        global_bar = start_bar_global + bar_idx
        hook_bar = bar_idx % 4
        raw_rows = [row for row in hook if row[0] == hook_bar]

        if variant == "sleep":
            # Hushed burrow breath: only key structural anchors & sustained vibrato notes
            raw_rows = [r for r in raw_rows if r[1] in (0, 4, 7)]
        elif variant == "intro":
            raw_rows = [r for r in raw_rows if r[1] in (0, 3, 4, 7)]

        # Apply PatternMutator (invert_tail, octave_scatter) strictly on every 8th bar turnaround
        if variant not in ("intro", "sleep") and (bar_idx + 1) % 8 == 0:
            step_evs = [
                StepEvent(
                    step=r[1],
                    note_or_fn=_note_midi(r[2]),
                    velocity=r[4],
                    pan=r[6],
                    duration_steps=r[3],
                )
                for r in raw_rows
            ]
            mutated = mutator.invert_tail(
                step_evs, tail_steps=5, pattern_steps=9, bar_number=global_bar
            )
            mutated = mutator.octave_scatter(
                mutated, prob=0.45, shifts=(12,), bar_number=global_bar, rng=rng
            )
            for idx, m_ev in enumerate(mutated):
                midi_n = harmony.snap_to_harmony(int(m_ev.note_or_fn), global_bar)
                while midi_n > 85:
                    midi_n -= 12
                while midi_n < 60:
                    midi_n += 12
                eff = "326" if idx > 0 else None
                events.append(
                    TrackerStepEvent(
                        step=float(bar_idx * 16 + min(8, max(0, int(m_ev.step)))),
                        note=midi_n,
                        duration_steps=min(m_ev.duration_steps, max(1.0, 8.8 - m_ev.step)),
                        velocity=m_ev.velocity,
                        effect=eff,
                        pan=m_ev.pan,
                        duty=0.25,
                    )
                )
        else:
            for _, step, note_name, dur, vel, eff, pan in raw_rows:
                scale_v = 0.72 if variant == "sleep" else 1.0
                events.append(
                    TrackerStepEvent(
                        step=float(bar_idx * 16 + step),
                        note=note_name,
                        duration_steps=dur,
                        velocity=vel * scale_v,
                        effect=eff,
                        pan=pan,
                        duty=0.24 if step < 7 else 0.38,
                    )
                )

    return events


def synth_lead_and_arp_pair_loop(  # pylint: disable=too-many-locals
    bars: int = 8,
    *,
    variant: str = "theme",
    harmonic_mode: str = "dorian",
    start_bar_global: int = 1,
    seed: int = 11501,
) -> tuple[np.ndarray, np.ndarray]:
    """Render paired ``(synth_lead, arp_synth)`` conversing cleanly via CallResponseSequencer.

    - ``synth_lead`` blends ``morphing_synth_voice`` + dynamic PWM ``synth_pulse_duty_lead``
      with portamento glides, velocity-linked resonant LPF, and sustained vibrato via
      ``TrackerEffectSequencer``, finished with dotted delay (3000 Hz) + stereo chorus.
    - ``arp_synth`` pairs ``synth_opl_fm_bell`` with ``formant_filter_morph`` vowel sweeps
      strictly inside ``synth_lead``'s 2-bar phrase-ending breathing gaps.
    """
    n_bars = max(1, int(bars))
    total = n_bars * SAMPLES_PER_BAR
    v_key = str(variant).strip().lower()
    is_lydian = str(harmonic_mode).strip().lower() == "lydian"
    harmony = LYDIAN_HARMONY if is_lydian else DORIAN_HARMONY

    # 1) Expressive hybrid synth_lead rendered through TrackerEffectSequencer (3xx glides + vibrato)
    lead_events = _build_tracker_lead_events(
        n_bars,
        variant=v_key,
        harmonic_mode=harmonic_mode,
        start_bar_global=start_bar_global,
        seed=seed,
    )

    def _hybrid_lead_voice(  # pylint: disable=too-many-arguments
        freq_hz: float,
        duration_s: float,
        velocity: float,
        *,
        slide_from_hz: Optional[float] = None,
        glide_ms: float = 36.0,
        seed: int = 11501,
    ) -> np.ndarray:
        note_dur = max(0.14, duration_s * 1.10)
        vel_c = float(np.clip(velocity, 0.2, 1.0))
        # Subtle TrackerEffectSequencer vibrato blooms on sustained phrase-ending notes
        vib_depth = 0.0085 if duration_s >= 0.44 else 0.0020
        pwm = synth_pulse_duty_lead(
            freq_hz,
            duration=note_dur,
            duty=0.22,
            duty_end=0.50,
            duty_switch_at=0.45,
            duty_smooth_ms=18.0,
            slide_from_freq=slide_from_hz,
            glide_ms=glide_ms,
            vibrato_hz=5.4,
            vibrato_depth=vib_depth,
            vibrato_delay_s=0.09,
            attack_s=0.008,
            decay_s=0.11,
            sustain=0.78,
            release_s=0.055,
            brightness_hz=7600.0,
            velocity=vel_c,
            seed=seed,
            sample_rate=SAMPLE_RATE,
        )
        # Velocity-linked resonant lowpass filter on PWM core for warm organic expression
        vel_cutoff = (1250.0 if v_key == "sleep" else 1650.0) + 2150.0 * vel_c
        pwm = resonant_lowpass(pwm, cutoff_hz=vel_cutoff, resonance=0.36, sample_rate=SAMPLE_RATE)

        morph = morphing_synth_voice(
            freq_hz,
            duration=note_dur,
            pitch_bend_st=0.0,
            start_cutoff_hz=1750.0 + 1450.0 * vel_c,
            end_cutoff_hz=920.0 + 520.0 * vel_c,
            resonance_q=1.85,
            end_drive=1.22,
            bitcrush_mix=0.0,
            morph_curve=1.25,
            attack_s=0.014,
            release_s=0.070,
            seed=seed + 13,
            sample_rate=SAMPLE_RATE,
        )
        n = min(pwm.shape[0], morph.shape[0])
        blended = (pwm[:n] * np.float32(0.52) + morph[:n] * np.float32(0.48)).astype(np.float32)
        return blended * np.float32(vel_c)

    tracker = TrackerEffectSequencer(
        SAMPLES_PER_BAR,
        steps_per_bar=16,
        voice="pulse",
        duty=0.25,
        default_glide_ms=36.0,
        seed=seed,
        sample_rate=SAMPLE_RATE,
    )
    dry_lead = tracker.render(
        lead_events,
        bars=n_bars,
        voice_fn=_hybrid_lead_voice,
        gain=0.96,
        start_bar=start_bar_global,
        harmony=harmony,
    )

    # 2) Glassy FM & Formant Counter-Voice (`arp_synth`) inside Bars 2/4/6/8 breathing gaps
    arp_table = ARP_LYDIAN_4BAR if is_lydian else ARP_DORIAN_4BAR
    dry_arp = make_stereo_buffer(total + SAMPLES_PER_BAR)
    for b_idx in range(n_bars):
        # Answer strictly inside the 1.75-beat rest at the end of every 2-bar phrase (odd b_idx)
        if b_idx % 2 == 0:
            continue
        tones = arp_table[b_idx % 4]
        off = b_idx * SAMPLES_PER_BAR
        if v_key == "sleep":
            slots = ((10, 0, 0.56), (13, 2, 0.50))
        elif v_key == "escape":
            slots = ((9, 0, 0.74), (11, 1, 0.78), (13, 2, 0.84), (14, 3, 0.82))
        else:
            slots = ((10, 0, 0.70), (11, 1, 0.68), (13, 2, 0.76), (14, 3, 0.70))
        for step, tone_i, vel in slots:
            freq = freq_of(tones[tone_i])
            dur_s = _step_seconds(2.1)
            bell = synth_opl_fm_bell(
                freq,
                duration=dur_s,
                mod_ratio=2.0,
                mod_index=2.5,
                mod_decay_s=0.060,
                feedback=0.12,
                brightness_hz=5800.0,
                velocity=vel,
                seed=seed + b_idx * 23 + step,
                sample_rate=SAMPLE_RATE,
            )
            pos = off + (step * SAMPLES_PER_BAR) // 16
            pan = 0.30 if tone_i % 2 == 0 else -0.30
            mix_into(dry_arp, bell, pos, gain=0.82 * vel, pan=pan)

    # Formant vowel sweep shapes the glassy FM counter-voice into a vocal-like synth reply
    arp_formant = formant_filter_morph(
        dry_arp[:total],
        start_state="ee" if is_lydian else "oo",
        end_state="ah" if is_lydian else "oh",
        q_factor=3.8,
        mix=0.58,
        curve="cosine",
        dry_highpass_hz=220.0,
        sample_rate=SAMPLE_RATE,
    )

    # 3) 2-Bar CallResponseSequencer: 6.0 beats Call -> 0.25 breath -> 1.50 Arp Reply -> 0.25 breath
    seq = CallResponseSequencer(
        SAMPLES_PER_BAR,
        call_beats=6.0,
        rest_after_call_beats=0.25,
        response_beats=1.50,
        rest_after_response_beats=0.25,
        beats_per_bar=4,
        crossfade_ms=10.0,
        sample_rate=SAMPLE_RATE,
    )
    gated_lead, gated_arp, _ = seq.render_alternation(dry_lead[:total], arp_formant[:total], n_bars)

    # 4) Dotted delay (mix=0.28, cutoff_hz=3000.0) + stereo chorus on lead; airy echo on arp
    lead_fx = effect_dotted_delay(
        gated_lead,
        bpm=float(BPM),
        mix=0.28,
        feedback=0.36,
        cutoff_hz=3000.0,
        sample_rate=SAMPLE_RATE,
    )
    lead_fx = effect_stereo_chorus(
        lead_fx, rate=0.46, depth_ms=3.1, mix=0.34, sample_rate=SAMPLE_RATE
    )
    lead_fx = highpass_filter(lead_fx, 190.0, order=2, sample_rate=SAMPLE_RATE)
    lead_fx = lowpass_filter(lead_fx, 7600.0, order=2, sample_rate=SAMPLE_RATE)

    arp_fx = effect_dotted_delay(
        gated_arp,
        bpm=float(BPM),
        mix=0.24,
        feedback=0.34,
        cutoff_hz=3600.0,
        sample_rate=SAMPLE_RATE,
    )
    arp_fx = highpass_filter(arp_fx, 260.0, order=2, sample_rate=SAMPLE_RATE)
    arp_fx = lowpass_filter(arp_fx, 7200.0, order=2, sample_rate=SAMPLE_RATE)

    return lead_fx.astype(np.float32), arp_fx.astype(np.float32)


# ---------------------------------------------------------------------------
# 5. Lush Evolving Pads (`meadow_pads`): F Dorian -> F Lydian + sync_lfo(1/2)
# ---------------------------------------------------------------------------


def meadow_pads_loop(  # pylint: disable=too-many-locals
    bars: int = 8,
    *,
    mode: str = "lush",
    harmonic_mode: str = "dorian",
    seed: int = 11601,
) -> np.ndarray:
    """Render warm minor pads & analog strings shaped by 1/2 sync_lfo + gentle vowel formant."""
    n_bars = max(1, int(bars))
    total = n_bars * SAMPLES_PER_BAR
    buf = make_stereo_buffer((n_bars + 1) * SAMPLES_PER_BAR)
    m_key = str(mode).strip().lower()
    is_lydian = str(harmonic_mode).strip().lower() == "lydian"
    prog = LYDIAN_PROGRESSION_4BAR if is_lydian else DORIAN_PROGRESSION_4BAR
    bar_s = SAMPLES_PER_BAR / float(SAMPLE_RATE)

    for b_idx in range(n_bars):
        _, chord_notes = prog[b_idx % 4]
        freqs = [freq_of(n) for n in chord_notes]
        off = b_idx * SAMPLES_PER_BAR

        pad = synth_warm_minor_pad(
            freqs,
            duration=bar_s * 1.14,
            start_cutoff_hz=540.0 if m_key == "sleep" else (740.0 if is_lydian else 620.0),
            end_cutoff_hz=1250.0 if m_key == "sleep" else (2050.0 if is_lydian else 1680.0),
            sample_rate=SAMPLE_RATE,
        )
        mix_into(buf, pad, off, gain=0.58)

        str_gain = {"mist": 0.24, "sleep": 0.28, "lush": 0.36, "escape": 0.48, "outro": 0.30}.get(
            m_key, 0.36
        )
        strings = synth_analog_strings(
            freqs[1:],
            duration=bar_s * 1.10,
            cutoff_hz=1700.0 if m_key == "sleep" else (2550.0 if is_lydian else 2150.0),
            sample_rate=SAMPLE_RATE,
        )
        mix_into(buf, strings, off, gain=str_gain)

    folded = _fold_tail(buf, n_bars)

    lfo = sync_lfo(
        total,
        SAMPLES_PER_BAR,
        rate_schedule="1/2",
        shape="sine",
        bipolar=False,
        seed=seed,
    )
    depth = 0.24 if m_key != "escape" else 0.32
    mod_env = (1.0 - depth + depth * lfo).astype(np.float32)

    warm_bed = lowpass_filter(folded, cutoff_hz=860.0, order=2, sample_rate=SAMPLE_RATE)
    air_band = folded - warm_bed
    modulated = (warm_bed * (0.88 + 0.12 * mod_env)[:, None] + air_band * mod_env[:, None]).astype(
        np.float32
    )

    vowel_start, vowel_end = ("oo", "oh") if m_key == "sleep" else (
        ("eh", "ah") if is_lydian else ("oo", "eh")
    )
    warm_formant = formant_filter_morph(
        modulated,
        start_state=vowel_start,
        end_state=vowel_end,
        q_factor=2.8,
        mix=0.40,
        curve="cosine",
        dry_highpass_hz=140.0,
        sample_rate=SAMPLE_RATE,
    )
    chorused = effect_stereo_chorus(
        warm_formant, rate=0.46, depth_ms=3.4, mix=0.40, sample_rate=SAMPLE_RATE
    )
    chorused = highpass_filter(chorused, cutoff_hz=145.0, order=2, sample_rate=SAMPLE_RATE)
    chorused = stereo_width_sculpt(
        chorused, sub_mono_hz=160.0, mid_width=1.18, high_width=1.34, sample_rate=SAMPLE_RATE
    )
    return chorused.astype(np.float32)
