# SPDX-License-Identifier: CC-BY-SA-4.0
# Copyright 2026 Dustin Massop
"""Pattern generators for Pacific Meadow (112 BPM F Lydian / Dorian synth-driven electronica)."""

from __future__ import annotations

import math

import numpy as np

from groovebox import (
    AccentFlangerDriveMacro,
    CallResponseSequencer,
    PatternMutator,
    StepEvent,
    VelocityRoundRobinVoice,
    humanize_grid,
    render_step_sequence,
    sync_lfo,
)
from synth import (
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
    soft_clip,
    stereo_width_sculpt,
    synth_analog_strings,
    synth_dusty_kick,
    synth_fm_bass,
    synth_groovy_mid_bass,
    synth_hihat,
    synth_opl_fm_bell,
    synth_pluck_counter,
    synth_room_snare_rim,
    synth_shaker,
    synth_sub_bass,
    synth_warm_minor_pad,
    synth_wistful_lead,
    transient_shaper,
)
from tracks.pacific_meadow.config import (
    BASS_FIFTHS_8BAR,
    BASS_ROOTS_8BAR,
    BPM,
    CHORD_PROGRESSION_8BAR,
    HARMONY_TRACK,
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


def _midi_freq(midi: int) -> float:
    """Convert a MIDI pitch number to frequency in Hz."""
    return 440.0 * (2.0 ** ((int(midi) - 69) / 12.0))


def _lift_to_band(freq: float, lo: float = 120.0, hi: float = 520.0) -> float:
    """Octave-shift ``freq`` cleanly into the [lo, hi] Hz band."""
    val = float(freq)
    while val < lo:
        val *= 2.0
    while val > hi:
        val *= 0.5
    return val


# ---------------------------------------------------------------------------
# 1. Crisp, Spacious Groove Drums (`drums_groove`) & Off-Beat Air (`perc_air`)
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


def perc_air_loop(  # pylint: disable=too-many-locals
    bars: int = 4,
    *,
    mode: str = "bound",
    seed: int = 11301,
) -> np.ndarray:
    """Render crisp, airy off-beat shakers & closed hi-hats at 0.56 swing with spacious gaps."""
    n_bars = max(1, int(bars))
    total = n_bars * SAMPLES_PER_BAR
    m_key = str(mode).strip().lower()
    buf = make_stereo_buffer(total)

    shaker_rr = VelocityRoundRobinVoice(
        synth_shaker(duration=0.058, velocity=0.92, seed=seed + 11, sample_rate=SAMPLE_RATE),
        layers=4,
        pitch_cents=15.0,
        lpf_min_hz=4200.0,
        lpf_max_hz=11800.0,
        transient_snap=0.14,
        seed=seed + 1,
    )
    hat_rr = VelocityRoundRobinVoice(
        synth_hihat(
            duration=0.048, is_open=False, velocity=0.90, seed=seed + 17, sample_rate=SAMPLE_RATE
        ),
        layers=4,
        pitch_cents=12.0,
        lpf_min_hz=5200.0,
        lpf_max_hz=13600.0,
        transient_snap=0.20,
        seed=seed + 2,
    )

    shaker_entries: list[tuple[int, float]] = []
    hat_entries: list[tuple[int, float]] = []
    for b_idx in range(n_bars):
        base = b_idx * 16
        if m_key == "intro":
            shaker_entries += [(base + s, 0.36) for s in (2, 6, 10, 14)]
        elif m_key == "sleep":
            shaker_entries += [(base + s, 0.24) for s in (6, 14)]
        elif m_key == "escape":
            hat_entries += [(base + s, 0.58 if s % 4 == 2 else 0.34) for s in (2, 5, 6, 10, 13, 14)]
            shaker_entries += [(base + s, 0.48) for s in (2, 6, 10, 14, 15)]
        elif m_key == "outro":
            shaker_entries += [(base + s, 0.32) for s in (2, 10, 14)]
            hat_entries += [(base + s, 0.34) for s in (6, 14)]
        else:
            # Spacious off-beat bounce leaving generous air on downbeats
            hat_entries += [(base + s, 0.50 if s % 4 == 2 else 0.30) for s in (2, 6, 10, 14)]
            shaker_entries += [(base + s, 0.40) for s in (2, 7, 10, 15)]

    for voice_rr, entries, gain, pan, sd in (
        (shaker_rr, shaker_entries, 0.62, 0.28, 21),
        (hat_rr, hat_entries, 0.56, -0.24, 37),
    ):
        if not entries:
            continue
        timing = humanize_grid(
            [row[0] for row in entries],
            SAMPLES_PER_BAR,
            steps_per_bar=16,
            swing=SWING,
            jitter_ms=2.4,
            velocity_accents=FLAT_ACCENTS,
            seed=seed + sd,
            sample_rate=SAMPLE_RATE,
        )
        for (pos, _), (_, vel) in zip(timing, entries):
            mix_into(buf, voice_rr.hit(vel), pos, gain=gain * vel, pan=pan)

    buf = highpass_filter(buf, cutoff_hz=1850.0, order=2, sample_rate=SAMPLE_RATE)
    return soft_clip(buf, drive=1.08).astype(np.float32)


# ---------------------------------------------------------------------------
# 2. Effected Groovy Bassline: `sub_bass` (<115 Hz Mono) + `groove_bass`
# ---------------------------------------------------------------------------

# Active bouncy Root-5th-Octave 8th-note syncopated pattern: (step, role, dur_steps, vel)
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


def _bass_role_freq(b_idx: int, role: str, *, for_mid: bool = False) -> float:
    """Resolve Root, 5th, or Octave frequency for bar ``b_idx``."""
    root = freq_of(BASS_ROOTS_8BAR[b_idx % CYCLE_BARS])
    fifth = freq_of(BASS_FIFTHS_8BAR[b_idx % CYCLE_BARS])
    if role == "root":
        f = root
    elif role == "fifth":
        f = fifth
    else:
        f = root * 2.0
    if for_mid:
        return _lift_to_band(f * 2.0, lo=120.0, hi=520.0)
    # Keep sub_bass cleanly anchored below 110 Hz
    while f > 106.0:
        f *= 0.5
    return f


def sub_bass_loop(  # pylint: disable=too-many-locals
    bars: int = 8, *, mode: str = "main", seed: int = 11401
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
            freq = _bass_role_freq(b_idx, role, for_mid=False)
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
            f_hz = _bass_role_freq(b_idx, role, for_mid=True)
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

    # Subtle resonant comb-flanger & bandpass accent sweep on off-beat bass energy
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
# 3. 100% Original F Lydian / Dorian `synth_lead` & Off-Beat `arp_synth`
# ---------------------------------------------------------------------------

# Brand-new 8-bar F Lydian / Dorian lead motif built around uplifting
# Root -> 5th -> 7th -> 9th 8th-note gestures in beats 1-2 (steps 0, 2, 4, 6),
# leaving 1.75-2.0 beats of breathing space (steps 8..15) so delay & off-beat arp shine.
# Format: (bar_in_8, step_in_bar, note_name, dur_steps, velocity, pan)
ORIGINAL_LEAD_MOTIF_8BAR: tuple[tuple[int, int, str, float, float, float], ...] = (
    # Bar 1 (Fmaj9): F4 -> C5 -> E5 -> G5 (Root -> 5th -> 7th -> 9th)
    (0, 0, "F4", 1.9, 0.90, -0.10),
    (0, 2, "C5", 1.9, 0.86, 0.08),
    (0, 4, "E5", 1.9, 0.90, -0.06),
    (0, 6, "G5", 2.4, 0.94, 0.12),
    # Bar 2 (Em7): E4 -> B4 -> D5 -> G5 (Lydian #4 glow)
    (1, 0, "E4", 1.9, 0.86, -0.08),
    (1, 2, "B4", 1.9, 0.84, 0.10),
    (1, 4, "D5", 1.9, 0.88, -0.08),
    (1, 6, "A5", 2.3, 0.84, 0.10),
    # Bar 3 (Dbmaj7#11): Db4 -> Ab4 -> C5 -> G5 (dreamy bVI #11 soar)
    (2, 0, "Db4", 1.9, 0.88, -0.12),
    (2, 2, "Ab4", 1.9, 0.84, 0.10),
    (2, 4, "C5", 1.9, 0.90, -0.06),
    (2, 6, "G5", 2.4, 0.92, 0.14),
    # Bar 4 (Eb6/9): Eb4 -> Bb4 -> C5 -> F5 (buoyant Dorian bVII lift)
    (3, 0, "Eb4", 1.9, 0.88, -0.10),
    (3, 2, "Bb4", 1.9, 0.86, 0.08),
    (3, 4, "C5", 1.9, 0.88, -0.06),
    (3, 6, "F5", 2.4, 0.90, 0.10),
    # Bar 5 (Bbmaj7): Bb4 -> F5 -> A5 -> G5 (warm upper arch)
    (4, 0, "Bb4", 1.9, 0.90, -0.10),
    (4, 2, "F5", 1.9, 0.88, 0.12),
    (4, 4, "A5", 1.9, 0.92, -0.08),
    (4, 6, "G5", 2.3, 0.86, 0.10),
    # Bar 6 (Am7): A4 -> E5 -> G5 -> D5 (crisp melodic reply)
    (5, 0, "A4", 1.9, 0.88, -0.08),
    (5, 2, "E5", 1.9, 0.84, 0.10),
    (5, 4, "G5", 1.9, 0.88, -0.06),
    (5, 6, "D5", 2.3, 0.82, 0.08),
    # Bar 7 (Gm9): G4 -> D5 -> F5 -> A5 (Root -> 5th -> 7th -> 9th peak)
    (6, 0, "G4", 1.9, 0.90, -0.12),
    (6, 2, "D5", 1.9, 0.86, 0.10),
    (6, 4, "F5", 1.9, 0.90, -0.06),
    (6, 6, "A5", 2.4, 0.94, 0.14),
    # Bar 8 (Csus4): G4 -> C5 -> D5 -> F5 (open suspended return)
    (7, 0, "G4", 1.9, 0.86, -0.08),
    (7, 2, "C5", 1.9, 0.86, 0.08),
    (7, 4, "D5", 1.9, 0.84, -0.06),
    (7, 6, "F5", 2.3, 0.88, 0.06),
)

# Off-beat chord-tone arpeggio pool (3rd, 5th, 7th, 9th) per chord in 8-bar progression
ARP_CHORD_TONES_8BAR: tuple[tuple[str, str, str, str], ...] = (
    ("A4", "C5", "E5", "G5"),   # Fmaj9
    ("G4", "B4", "D5", "A5"),   # Em7
    ("F4", "Ab4", "C5", "G5"),  # Dbmaj7#11
    ("G4", "Bb4", "C5", "F5"),  # Eb6/9
    ("D5", "F5", "A5", "C6"),   # Bbmaj7
    ("C5", "E5", "G5", "D6"),   # Am7
    ("Bb4", "D5", "F5", "A5"),  # Gm9
    ("F5", "G5", "Bb5", "D6"),  # Csus4
)


def melodic_negative_space_ratio() -> float:
    """Fraction of 16th-note steps in the 8-bar synth_lead motif left as open negative space."""
    covered = np.zeros(CYCLE_BARS * 16, dtype=bool)
    for b_idx, step, _, dur, _, _ in ORIGINAL_LEAD_MOTIF_8BAR:
        s0 = b_idx * 16 + step
        s1 = min(CYCLE_BARS * 16, int(math.ceil(s0 + dur)))
        covered[s0:s1] = True
    return float(1.0 - covered.mean())


def _build_lead_step_events(  # pylint: disable=too-many-locals
    n_bars: int,
    *,
    variant: str,
    start_bar_global: int,
    seed: int,
) -> list[StepEvent]:
    """Expand ORIGINAL_LEAD_MOTIF_8BAR with subtle PatternMutator variations every 4 bars."""
    mutator = PatternMutator(steps_per_bar=16, harmony=HARMONY_TRACK, seed=seed)
    rng = np.random.default_rng(seed + 23)
    events: list[StepEvent] = []

    for bar_idx in range(n_bars):
        global_bar = start_bar_global + bar_idx
        cyc_bar = bar_idx % CYCLE_BARS
        bar_events: list[StepEvent] = []
        for row_b, step, note_name, dur, vel, pan in ORIGINAL_LEAD_MOTIF_8BAR:
            if row_b != cyc_bar:
                continue
            midi_val = _note_midi(note_name)
            if variant == "sleep" and step not in (0, 6):
                continue
            if variant == "intro" and step == 4:
                continue
            bar_events.append(
                StepEvent(
                    step=step,
                    note_or_fn=midi_val,
                    velocity=vel * (0.72 if variant == "sleep" else 1.0),
                    prob=1.0 if step in (0, 6) else 0.90,
                    pan=pan,
                    duration_steps=dur,
                )
            )

        # Subtle PatternMutator evolution every 4th / 8th bar while preserving beats 3-4 space
        if variant not in ("intro", "sleep") and (bar_idx + 1) % 8 == 0:
            bar_events = mutator.invert_tail(
                bar_events, tail_steps=5, pattern_steps=9, bar_number=global_bar
            )
        elif variant not in ("intro", "sleep") and (bar_idx + 1) % 4 == 0:
            bar_events = mutator.syncopate_shift(
                bar_events, shift_steps=1, min_step=2, pattern_steps=9
            )
            if variant == "escape":
                bar_events = mutator.octave_scatter(
                    bar_events, prob=0.35, shifts=(12,), bar_number=global_bar, rng=rng
                )

        for ev in bar_events:
            clamped_step = max(0, min(7, int(ev.step)))
            midi_val = HARMONY_TRACK.snap_to_harmony(int(ev.note_or_fn), global_bar)
            while midi_val > 84:
                midi_val -= 12
            while midi_val < 60:
                midi_val += 12
            events.append(
                StepEvent(
                    step=bar_idx * 16 + clamped_step,
                    note_or_fn=midi_val,
                    velocity=ev.velocity,
                    prob=ev.prob,
                    pan=ev.pan,
                    duration_steps=min(ev.duration_steps, max(1.2, 8.6 - clamped_step)),
                )
            )
    return events


def synth_lead_and_arp_pair_loop(  # pylint: disable=too-many-locals
    bars: int = 8,
    *,
    variant: str = "theme",
    start_bar_global: int = 1,
    seed: int = 11501,
) -> tuple[np.ndarray, np.ndarray]:
    """Render paired ``(synth_lead, arp_synth)`` separated cleanly via CallResponseSequencer.

    Variants: ``intro``, ``theme``, ``foraging``, ``sleep``, ``escape``, ``outro``.
    """
    n_bars = max(1, int(bars))
    total = n_bars * SAMPLES_PER_BAR
    v_key = str(variant).strip().lower()

    # 1) Lead dry synthesis: warm morphing_synth_voice layered with retro synth_wistful_lead
    lead_events = _build_lead_step_events(
        n_bars, variant=v_key, start_bar_global=start_bar_global, seed=seed
    )

    def _lead_voice(midi_note: int, dur_s: float, vel: float) -> np.ndarray:
        freq = _midi_freq(int(midi_note))
        note_dur = max(0.24, dur_s * 1.12)
        morph = morphing_synth_voice(
            freq,
            duration=note_dur,
            pitch_bend_st=0.0,
            start_cutoff_hz=2650.0 if v_key != "sleep" else 1650.0,
            end_cutoff_hz=1150.0 if v_key != "sleep" else 760.0,
            resonance_q=1.75,
            end_drive=1.22,
            bitcrush_mix=0.0,
            morph_curve=1.2,
            attack_s=0.012,
            release_s=0.075,
            seed=seed + int(midi_note) * 7,
            sample_rate=SAMPLE_RATE,
        )
        retro = synth_wistful_lead(
            freq,
            duration=note_dur,
            vibrato_hz=4.8,
            vibrato_depth=0.0045,
            cutoff_hz=2400.0 if v_key != "sleep" else 1500.0,
            sample_rate=SAMPLE_RATE,
        )
        n = min(morph.shape[0], retro.shape[0])
        blended = (morph[:n] * np.float32(0.56) + retro[:n] * np.float32(0.44)).astype(np.float32)
        return blended * np.float32(vel)

    dry_lead = render_step_sequence(
        lead_events,
        SAMPLES_PER_BAR,
        bars=n_bars,
        steps_per_bar=16,
        swing=SWING,
        jitter_ms=1.8,
        velocity_accents=FLAT_ACCENTS,
        voice_fn=_lead_voice,
        seed=seed + 31,
        sample_rate=SAMPLE_RATE,
    )

    # 2) Playful off-beat 8th-note chord-tone arp (3rd, 5th, 7th, 9th) inside lead rests
    dry_arp = make_stereo_buffer(total + SAMPLES_PER_BAR)
    for b_idx in range(n_bars):
        cyc = b_idx % CYCLE_BARS
        chord_tones = ARP_CHORD_TONES_8BAR[cyc]
        off = b_idx * SAMPLES_PER_BAR

        if v_key == "sleep":
            arp_slots = ((10, 0, 0.56), (14, 2, 0.48))
        elif v_key == "intro":
            arp_slots = ((11, 0, 0.58), (13, 1, 0.54), (15, 2, 0.50))
        elif v_key == "escape":
            arp_slots = ((9, 0, 0.72), (11, 1, 0.76), (13, 2, 0.80), (15, 3, 0.82))
        else:
            arp_slots = ((10, 0, 0.68), (12, 1, 0.66), (14, 2, 0.72), (15, 3, 0.62))

        for step, tone_i, vel in arp_slots:
            freq = freq_of(chord_tones[tone_i])
            dur_s = _step_seconds(1.8)
            pluck = synth_pluck_counter(
                freq, duration=dur_s, fm_ratio=2.0, fm_index=2.0, sample_rate=SAMPLE_RATE
            )
            bell = synth_opl_fm_bell(
                freq,
                duration=dur_s * 1.15,
                mod_ratio=2.0,
                mod_index=2.1,
                mod_decay_s=0.055,
                brightness_hz=4600.0,
                velocity=vel,
                seed=seed + b_idx * 19 + step,
                sample_rate=SAMPLE_RATE,
            )
            n = min(pluck.shape[0], bell.shape[0])
            layered = (pluck[:n] * np.float32(0.55) + bell[:n] * np.float32(0.45)).astype(
                np.float32
            )
            pos = off + (step * SAMPLES_PER_BAR) // 16
            pan = 0.24 if tone_i % 2 == 0 else -0.24
            mix_into(dry_arp, layered, pos, gain=0.76 * vel, pan=pan)

    # 3) CallResponseSequencer enforces strict non-overlapping call (beats 1-2.25) -> arp answer
    seq = CallResponseSequencer(
        SAMPLES_PER_BAR,
        call_beats=2.25,
        rest_after_call_beats=0.25,
        response_beats=1.35,
        rest_after_response_beats=0.15,
        beats_per_bar=4,
        crossfade_ms=10.0,
        sample_rate=SAMPLE_RATE,
    )
    gated_lead, gated_arp, _ = seq.render_alternation(dry_lead[:total], dry_arp[:total], n_bars)

    # 4) Lush dotted-eighth delay (mix=0.28, 2800 Hz) + stereo chorus on lead
    lead_fx = effect_dotted_delay(
        gated_lead,
        bpm=float(BPM),
        mix=0.28,
        feedback=0.38,
        cutoff_hz=2800.0,
        sample_rate=SAMPLE_RATE,
    )
    lead_fx = effect_stereo_chorus(
        lead_fx, rate=0.45, depth_ms=3.0, mix=0.34, sample_rate=SAMPLE_RATE
    )
    lead_fx = highpass_filter(lead_fx, 190.0, order=2, sample_rate=SAMPLE_RATE)
    lead_fx = lowpass_filter(lead_fx, 6800.0, order=2, sample_rate=SAMPLE_RATE)

    # Airy echo polish on arp_synth
    arp_fx = effect_dotted_delay(
        gated_arp,
        bpm=float(BPM),
        mix=0.22,
        feedback=0.32,
        cutoff_hz=3400.0,
        sample_rate=SAMPLE_RATE,
    )
    arp_fx = highpass_filter(arp_fx, 260.0, order=2, sample_rate=SAMPLE_RATE)
    arp_fx = lowpass_filter(arp_fx, 6200.0, order=2, sample_rate=SAMPLE_RATE)

    return lead_fx.astype(np.float32), arp_fx.astype(np.float32)


# ---------------------------------------------------------------------------
# 4. Lush Evolving Pads (`meadow_pads`): sync_lfo(1/2) + formant_filter_morph
# ---------------------------------------------------------------------------


def meadow_pads_loop(  # pylint: disable=too-many-locals
    bars: int = 8,
    *,
    mode: str = "lush",
    seed: int = 11601,
) -> np.ndarray:
    """Render warm minor pads & analog strings shaped by 1/2 sync_lfo + gentle vowel formant."""
    n_bars = max(1, int(bars))
    total = n_bars * SAMPLES_PER_BAR
    buf = make_stereo_buffer((n_bars + 1) * SAMPLES_PER_BAR)
    m_key = str(mode).strip().lower()
    bar_s = SAMPLES_PER_BAR / float(SAMPLE_RATE)

    for b_idx in range(n_bars):
        _, chord_notes = CHORD_PROGRESSION_8BAR[b_idx % CYCLE_BARS]
        freqs = [freq_of(n) for n in chord_notes]
        off = b_idx * SAMPLES_PER_BAR

        pad = synth_warm_minor_pad(
            freqs,
            duration=bar_s * 1.14,
            start_cutoff_hz=560.0 if m_key == "sleep" else 680.0,
            end_cutoff_hz=1300.0 if m_key == "sleep" else 1850.0,
            sample_rate=SAMPLE_RATE,
        )
        mix_into(buf, pad, off, gain=0.58)

        str_gain = {"mist": 0.24, "sleep": 0.28, "lush": 0.36, "escape": 0.46, "outro": 0.28}.get(
            m_key, 0.36
        )
        strings = synth_analog_strings(
            freqs[1:],
            duration=bar_s * 1.10,
            cutoff_hz=1700.0 if m_key == "sleep" else 2350.0,
            sample_rate=SAMPLE_RATE,
        )
        mix_into(buf, strings, off, gain=str_gain)

    folded = _fold_tail(buf, n_bars)

    # Half-note tempo-synced LFO for organic pulsing warmth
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

    # Gentle vowel warmth via formant_filter_morph
    vowel_start, vowel_end = ("oo", "oh") if m_key == "sleep" else ("oo", "ah")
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
