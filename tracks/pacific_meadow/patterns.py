# SPDX-License-Identifier: CC-BY-SA-4.0
# Copyright 2026 Dustin Massop
"""Pattern generators for Pacific Meadow (102 BPM F Dorian / Mixolydian ambient electronica)."""

from __future__ import annotations

import math

import numpy as np

from groovebox import (
    CallResponseSequencer,
    IDMPolyrhythmEngine,
    PatternMutator,
    StepEvent,
    VelocityRoundRobinVoice,
    euclidean_pattern,
    humanize_grid,
    render_step_sequence,
    sync_lfo,
)
from synth import (
    GranularMicroDelay,
    bus_soft_clip,
    effect_dotted_delay,
    effect_stereo_chorus,
    effect_tape_wobble,
    highpass_filter,
    lowpass_filter,
    make_stereo_buffer,
    mix_into,
    parallel_drum_glue,
    soft_clip,
    stereo_width_sculpt,
    synth_analog_strings,
    synth_chill_lead,
    synth_dusty_kick,
    synth_groovy_mid_bass,
    synth_kalimba_tine,
    synth_pluck_counter,
    synth_room_snare_rim,
    synth_shaker,
    synth_soft_bell_pluck,
    synth_sub_bass,
    synth_warm_minor_pad,
    synth_warm_sub_bass,
    synth_wood_xylophone,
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
    SAMPLES_PER_BEAT,
    SWING,
    freq_of,
)

CYCLE_BARS: int = 8
FLAT_ACCENTS: tuple[float, ...] = (1.0,) * 16

# ---------------------------------------------------------------------------
# Shared Helpers
# ---------------------------------------------------------------------------


def _step_seconds(steps: float) -> float:
    """Duration in seconds of ``steps`` 16th-note steps at 102 BPM."""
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


def _lift_to_mid_bass_band(freq: float, lo: float = 120.0, hi: float = 480.0) -> float:
    """Octave-shift ``freq`` cleanly into the warm mid-bass [lo, hi] Hz band."""
    val = float(freq)
    while val < lo:
        val *= 2.0
    while val > hi:
        val *= 0.5
    return val


# ---------------------------------------------------------------------------
# 1. Warm Ambient Drums (`drums_ambient`)
# ---------------------------------------------------------------------------

_KICK_PATTERNS: dict[str, tuple[tuple[int, float], ...]] = {
    "bound_a": ((0, 1.00), (6, 0.58), (10, 0.88)),
    "bound_b": ((0, 1.00), (7, 0.56), (10, 0.86), (14, 0.54)),
    "bloom_a": ((0, 1.00), (3, 0.52), (6, 0.66), (10, 0.92)),
    "bloom_b": ((0, 1.00), (6, 0.62), (10, 0.90), (13, 0.58)),
}
_SNARE_BACKBEAT: tuple[tuple[int, float], ...] = ((4, 0.82), (12, 0.88))


def _build_ambient_kit(seed: int) -> dict[str, VelocityRoundRobinVoice]:
    """Construct round-robin dusty kick, room snare/rim, and organic shaker voices."""
    kick = synth_dusty_kick(
        duration=0.29, start_freq=118.0, end_freq=45.0, sweep_ms=52.0, sample_rate=SAMPLE_RATE
    )
    snare = synth_room_snare_rim(duration=0.22, seed=seed + 11, sample_rate=SAMPLE_RATE)
    rim = highpass_filter(
        synth_room_snare_rim(duration=0.10, seed=seed + 12, sample_rate=SAMPLE_RATE),
        740.0,
        order=2,
        sample_rate=SAMPLE_RATE,
    )
    shaker = synth_shaker(duration=0.064, velocity=0.92, seed=seed + 13, sample_rate=SAMPLE_RATE)
    return {
        "kick": VelocityRoundRobinVoice(
            kick,
            layers=4,
            pitch_cents=6.0,
            lpf_min_hz=920.0,
            lpf_max_hz=2800.0,
            transient_snap=0.16,
            seed=seed + 1,
        ),
        "snare": VelocityRoundRobinVoice(
            snare,
            layers=4,
            pitch_cents=10.0,
            lpf_min_hz=2900.0,
            lpf_max_hz=9200.0,
            transient_snap=0.18,
            seed=seed + 2,
        ),
        "rim": VelocityRoundRobinVoice(
            rim,
            layers=4,
            pitch_cents=14.0,
            lpf_min_hz=2500.0,
            lpf_max_hz=7600.0,
            transient_snap=0.14,
            seed=seed + 3,
        ),
        "shaker": VelocityRoundRobinVoice(
            shaker,
            layers=4,
            pitch_cents=16.0,
            lpf_min_hz=3800.0,
            lpf_max_hz=10400.0,
            transient_snap=0.10,
            seed=seed + 4,
        ),
    }


def drums_ambient_loop(  # pylint: disable=too-many-locals,too-many-branches,too-many-statements
    bars: int = 4,
    *,
    mode: str = "bound",
    seed: int = 10201,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Render humanized 0.55-swing ambient drums and ``(kick_trig, snare_trig)`` triggers.

    Modes: ``intro``, ``bound``, ``foraging``, ``sleep``, ``bloom``, ``outro``.
    """
    n_bars = max(1, int(bars))
    total = n_bars * SAMPLES_PER_BAR
    m_key = str(mode).strip().lower()
    kit = _build_ambient_kit(seed)

    drums = make_stereo_buffer(total)
    kick_trig = make_stereo_buffer(total)
    snare_trig = make_stereo_buffer(total)

    kick_env = synth_dusty_kick(
        duration=0.19, start_freq=114.0, end_freq=46.0, sweep_ms=38.0, sample_rate=SAMPLE_RATE
    )
    snare_env = synth_room_snare_rim(duration=0.14, seed=seed + 77, sample_rate=SAMPLE_RATE)

    def _place(
        voice: str, entries: list[tuple[int, float]], gain: float, pan: float, seed_off: int
    ) -> None:
        if not entries:
            return
        steps = [item[0] for item in entries]
        timing = humanize_grid(
            steps,
            SAMPLES_PER_BAR,
            steps_per_bar=16,
            swing=SWING,
            jitter_ms=2.8,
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
    shakers: list[tuple[int, float]] = []

    for b_idx in range(n_bars):
        base = b_idx * 16
        if m_key == "intro":
            shakers += [(base + s, 0.28 + 0.10 * (s % 4 == 0)) for s in range(0, 16, 2)]
            rims.append((base + 12, 0.44))
            if b_idx % 2 == 1:
                rims.append((base + 6, 0.28))
        elif m_key == "sleep":
            # Soft underground heartbeat pulse + whisper brushed shaker
            kicks.append((base + 0, 0.56))
            if b_idx % 2 == 1:
                kicks.append((base + 10, 0.36))
            rims.append((base + 12, 0.30))
            shakers += [(base + s, 0.20 + 0.06 * (s % 8 == 0)) for s in (2, 6, 10, 14)]
        elif m_key == "outro":
            kicks += [(base + 0, 0.78), (base + 10, 0.56)]
            rims += [(base + 4, 0.42), (base + 12, 0.48)]
            shakers += [(base + s, 0.26 + 0.08 * (s % 4 == 0)) for s in range(0, 16, 2)]
        else:
            pat_name = (
                ("bloom_a" if b_idx % 2 == 0 else "bloom_b")
                if m_key == "bloom"
                else ("bound_a" if b_idx % 2 == 0 else "bound_b")
            )
            kicks += [(base + s, v) for s, v in _KICK_PATTERNS[pat_name]]
            snares += [(base + s, v) for s, v in _SNARE_BACKBEAT]
            if m_key in ("foraging", "bloom"):
                rims.append((base + (9 if b_idx % 2 == 0 else 15), 0.36))
                if m_key == "bloom" and b_idx % 4 == 3:
                    rims += [(base + 11, 0.34), (base + 14, 0.42)]
            for s in range(0, 16, 2):
                vel_sh = 0.34 + 0.14 * (s % 4 == 2)
                shakers.append((base + s, vel_sh))
            if m_key == "bloom":
                shakers += [(base + 7, 0.24), (base + 15, 0.28)]

    _place("kick", kicks, 0.94, 0.0, 10)
    _place("snare", snares, 0.64, 0.04, 20)
    _place("rim", rims, 0.52, -0.14, 30)
    _place("shaker", shakers, 0.46, 0.24, 40)

    mode_lift = {"intro": 1.85, "sleep": 1.35, "outro": 1.15}.get(m_key, 1.0)
    drums = drums * np.float32(mode_lift)
    drums = transient_shaper(drums, attack_boost=0.16, sustain_cut=0.14, sample_rate=SAMPLE_RATE)
    drums = parallel_drum_glue(
        drums, threshold_db=-19.0, ratio=3.4, wet=0.22, sample_rate=SAMPLE_RATE
    )
    drums = stereo_width_sculpt(
        drums, sub_mono_hz=115.0, mid_width=1.06, high_width=1.20, sample_rate=SAMPLE_RATE
    )
    return (
        drums.astype(np.float32),
        kick_trig.astype(np.float32),
        snare_trig.astype(np.float32),
    )


# ---------------------------------------------------------------------------
# 2. Organic Water-Droplet & Foliage Percussion (`perc_foliage`)
# ---------------------------------------------------------------------------

FOLIAGE_XYLO_NOTES: tuple[str, ...] = ("F5", "G5", "Ab5", "Bb5", "C6", "D6", "Eb6")


def perc_foliage_loop(  # pylint: disable=too-many-locals
    bars: int = 8,
    *,
    mode: str = "meadow",
    seed: int = 10301,
) -> np.ndarray:
    """Render Euclidean E(5,16)/E(7,16) wood xylophone & IDM micro-ratchets via GranularMicroDelay.

    Modes: ``mist``, ``meadow``, ``foraging``, ``sleep``, ``bloom``, ``outro``.
    """
    n_bars = max(1, int(bars))
    total = n_bars * SAMPLES_PER_BAR
    m_key = str(mode).strip().lower()
    dry = make_stereo_buffer(total)

    xylo_bank: dict[str, VelocityRoundRobinVoice] = {
        n_name: VelocityRoundRobinVoice(
            synth_wood_xylophone(
                freq_of(n_name),
                duration=0.17,
                velocity=0.84,
                mallet_hardness=0.58,
                decay_s=0.052,
                seed=seed + idx * 19,
                sample_rate=SAMPLE_RATE,
            ),
            layers=4,
            pitch_cents=12.0,
            lpf_min_hz=2600.0,
            lpf_max_hz=8800.0,
            transient_snap=0.18,
            seed=seed + 100 + idx,
        )
        for idx, n_name in enumerate(FOLIAGE_XYLO_NOTES)
    }

    # 1) Euclidean E(5,16) & E(7,16) rosewood droplet patterns locked to HarmonyTrack
    pulses = {"mist": 5, "sleep": 5, "outro": 5, "meadow": 5, "foraging": 7, "bloom": 7}.get(
        m_key, 5
    )
    euc_events: list[StepEvent] = []
    for b_idx in range(n_bars):
        bar_num = b_idx + 1
        rot = (b_idx * 3) % 16
        steps = euclidean_pattern(pulses, 16, rotation=rot)
        for idx, step in enumerate(steps):
            raw_note = FOLIAGE_XYLO_NOTES[(b_idx * 2 + idx) % len(FOLIAGE_XYLO_NOTES)]
            snapped_midi = HARMONY_TRACK.snap_to_harmony(_note_midi(raw_note), bar_num)
            # Pick nearest note in FOLIAGE_XYLO_NOTES for consistent timber
            note_key = min(
                FOLIAGE_XYLO_NOTES, key=lambda nm, tgt=snapped_midi: abs(_note_midi(nm) - tgt)
            )
            vel = 0.62 if step % 4 == 0 else 0.46
            if m_key in ("mist", "sleep", "outro"):
                vel *= 0.78
            pan = float(0.42 * math.sin(0.95 * (b_idx * 16 + step)))
            euc_events.append(
                StepEvent(
                    step=b_idx * 16 + step,
                    note_or_fn=note_key,
                    velocity=vel,
                    prob=0.82 if m_key in ("mist", "sleep") else 0.92,
                    ratchet=2 if (m_key == "bloom" and step in (11, 15)) else 1,
                    pan=pan,
                    duration_steps=1.0,
                )
            )

    def _xylo_voice(note_key: str, _dur_s: float, vel: float) -> np.ndarray:
        return xylo_bank[str(note_key)].hit(vel)

    dry += render_step_sequence(
        euc_events,
        SAMPLES_PER_BAR,
        bars=n_bars,
        steps_per_bar=16,
        swing=SWING,
        jitter_ms=3.0,
        velocity_accents=FLAT_ACCENTS,
        voice_fn=_xylo_voice,
        seed=seed + 31,
        sample_rate=SAMPLE_RATE,
    ) * np.float32(0.68)

    # 2) IDMPolyrhythmEngine micro-ratchets for organic rustling leaves & stream droplets
    ratchet_p = {
        "mist": 0.10,
        "meadow": 0.16,
        "foraging": 0.22,
        "sleep": 0.06,
        "bloom": 0.26,
        "outro": 0.09,
    }.get(m_key, 0.16)
    engine = IDMPolyrhythmEngine(
        SAMPLES_PER_BAR,
        rush_ms=9.0,
        drag_ms=14.0,
        ratchet_prob=ratchet_p,
        seed=seed + 53,
        sample_rate=SAMPLE_RATE,
    )
    poly_events = engine.generate_polyrhythm_steps(
        n_bars,
        cycle_steps=5 if m_key in ("mist", "meadow", "sleep", "outro") else 7,
        base_subdiv=8 if m_key in ("mist", "sleep", "outro") else 16,
        pulses=3 if m_key in ("mist", "sleep", "outro") else 4,
        rotation=1,
        voice="leaf",
        base_velocity=0.44 if m_key in ("mist", "sleep") else 0.56,
        prob=0.72 if m_key in ("mist", "sleep") else 0.84,
        ratchet_prob=ratchet_p,
        ratchet_subdiv=32,
        pan_spread=0.58,
        seed_offset=19,
    )
    for idx, ev in enumerate(poly_events):
        n_key = FOLIAGE_XYLO_NOTES[(ev.step_in_cycle + idx) % len(FOLIAGE_XYLO_NOTES)]
        hit = xylo_bank[n_key].hit(ev.velocity)
        if ev.ratchet_count > 1:
            sub_span = max(48, SAMPLES_PER_BAR // ev.ratchet_subdiv)
            for r_i in range(ev.ratchet_count):
                r_vel = ev.velocity * (0.88 - 0.18 * r_i)
                mix_into(dry, hit, ev.sample + r_i * sub_span, gain=r_vel * 0.42, pan=ev.pan)
        else:
            mix_into(dry, hit, ev.sample, gain=ev.velocity * 0.44, pan=ev.pan)

    # 3) GranularMicroDelay for water-droplet shimmer & rustling foliage tail
    granular = GranularMicroDelay(
        grain_min_ms=26.0,
        grain_max_ms=78.0,
        density=17.0,
        delay_min_ms=38.0,
        delay_max_ms=290.0,
        pitch_ratios=(0.5, 1.0, 1.5, 2.0),
        pitch_weights=(0.20, 0.38, 0.24, 0.18),
        stereo_drift=0.74,
        drift_rate_hz=0.21,
        feedback=0.24,
        mix=0.38,
        highpass_hz=260.0,
        lowpass_hz=7800.0,
        seed=seed + 79,
        sample_rate=SAMPLE_RATE,
    )
    out = granular.process(dry)
    out = highpass_filter(out, 260.0, order=2, sample_rate=SAMPLE_RATE)
    out = lowpass_filter(out, 8200.0, order=2, sample_rate=SAMPLE_RATE)
    return soft_clip(out, drive=1.10).astype(np.float32)


# ---------------------------------------------------------------------------
# 3. Sub Bass (<115 Hz Mono) & Warm Mid Bass (120-520 Hz)
# ---------------------------------------------------------------------------


def sub_bass_loop(bars: int = 8, *, mode: str = "main", seed: int = 10401) -> np.ndarray:
    """Render strictly mono <115 Hz sub bass with smooth 12 ms attack."""
    del seed
    n_bars = max(1, int(bars))
    buf = make_stereo_buffer((n_bars + 1) * SAMPLES_PER_BAR)
    m_key = str(mode).strip().lower()

    for b_idx in range(n_bars):
        root = freq_of(BASS_ROOTS_8BAR[b_idx % CYCLE_BARS])
        fifth = freq_of(BASS_FIFTHS_8BAR[b_idx % CYCLE_BARS])
        off = b_idx * SAMPLES_PER_BAR

        if m_key == "sleep":
            note_a = synth_sub_bass(
                root, _step_seconds(12.0), attack_s=0.012, sample_rate=SAMPLE_RATE
            )
            mix_into(buf, _to_mono_stereo(note_a), off, gain=0.82)
        else:
            dur_a = 9.0 if m_key != "bloom" else 6.0
            note_a = synth_sub_bass(
                root, _step_seconds(dur_a), attack_s=0.012, sample_rate=SAMPLE_RATE
            )
            mix_into(buf, _to_mono_stereo(note_a), off, gain=0.94)
            if m_key == "bloom":
                note_mid = synth_sub_bass(
                    root, _step_seconds(3.5), attack_s=0.012, sample_rate=SAMPLE_RATE
                )
                mix_into(
                    buf,
                    _to_mono_stereo(note_mid),
                    off + (6 * SAMPLES_PER_BAR) // 16,
                    gain=0.72,
                )
            note_b = synth_sub_bass(
                fifth if b_idx % 2 == 1 else root,
                _step_seconds(4.5),
                attack_s=0.012,
                sample_rate=SAMPLE_RATE,
            )
            mix_into(buf, _to_mono_stereo(note_b), off + (10 * SAMPLES_PER_BAR) // 16, gain=0.76)

    folded = _fold_tail(buf, n_bars)
    # Enforce strictly mono <115 Hz sub foundation
    folded = lowpass_filter(folded, cutoff_hz=112.0, order=4, sample_rate=SAMPLE_RATE)
    return _to_mono_stereo(folded)


def warm_mid_bass_loop(  # pylint: disable=too-many-locals
    bars: int = 8,
    *,
    mode: str = "main",
    seed: int = 10402,
) -> np.ndarray:
    """Render warm 120-520 Hz mid-bass groove blending warm_sub_bass and groovy_mid_bass."""
    n_bars = max(1, int(bars))
    buf = make_stereo_buffer((n_bars + 1) * SAMPLES_PER_BAR)
    m_key = str(mode).strip().lower()

    for b_idx in range(n_bars):
        root_mid = _lift_to_mid_bass_band(freq_of(BASS_ROOTS_8BAR[b_idx % CYCLE_BARS]) * 2.0)
        fifth_mid = _lift_to_mid_bass_band(freq_of(BASS_FIFTHS_8BAR[b_idx % CYCLE_BARS]) * 2.0)

        if m_key == "sparse":
            notes: list[tuple[int, float, float, float]] = [
                (0, root_mid, 4.0, 0.72),
                (10, fifth_mid, 3.0, 0.62),
            ]
        elif m_key == "bloom":
            notes = [
                (0, root_mid, 3.0, 0.84),
                (3, fifth_mid, 2.0, 0.66),
                (6, root_mid, 2.5, 0.78),
                (10, fifth_mid, 2.5, 0.74),
                (14, min(500.0, root_mid * 1.5), 1.5, 0.58),
            ]
        else:
            notes = [
                (0, root_mid, 3.5, 0.80),
                (6, fifth_mid, 2.5, 0.68),
                (10, root_mid, 3.0, 0.76),
            ]

        steps = [b_idx * 16 + row[0] for row in notes]
        timing = humanize_grid(
            steps,
            SAMPLES_PER_BAR,
            steps_per_bar=16,
            swing=SWING,
            jitter_ms=2.6,
            velocity_accents=FLAT_ACCENTS,
            seed=seed + b_idx * 13,
            sample_rate=SAMPLE_RATE,
        )
        for idx, ((pos, _), (_, f_hz, dur_steps, vel)) in enumerate(zip(timing, notes)):
            dur_s = _step_seconds(dur_steps)
            warm = synth_warm_sub_bass(f_hz, dur_s, cutoff_hz=460.0, sample_rate=SAMPLE_RATE)
            groovy = synth_groovy_mid_bass(f_hz, dur_s, cutoff_hz=520.0, sample_rate=SAMPLE_RATE)
            n = min(warm.shape[0], groovy.shape[0])
            blended = (warm[:n] * np.float32(0.55) + groovy[:n] * np.float32(0.45)).astype(
                np.float32
            )
            pan = -0.06 if idx % 2 == 0 else 0.06
            mix_into(buf, blended, pos, gain=0.82 * vel, pan=pan)

    out = _fold_tail(buf, n_bars)
    out = highpass_filter(out, cutoff_hz=120.0, order=3, sample_rate=SAMPLE_RATE)
    out = lowpass_filter(out, cutoff_hz=520.0, order=3, sample_rate=SAMPLE_RATE)
    return out.astype(np.float32)


def bass_bus_process(sub: np.ndarray, mid: np.ndarray) -> np.ndarray:
    """Glue sub_bass and warm_mid_bass via bus_soft_clip and <115 Hz mono sculpting."""
    bus = bus_soft_clip(sub, mid, sub_gain=1.32, mid_gain=0.44, drive=1.28)
    return stereo_width_sculpt(
        bus, sub_mono_hz=115.0, mid_width=1.08, high_width=1.14, sample_rate=SAMPLE_RATE
    ).astype(np.float32)


# ---------------------------------------------------------------------------
# 4. Catchy Evolving Kalimba Lead (`kalimba_lead`) & Crystalline `bell_response`
# ---------------------------------------------------------------------------

# Memorable, singable 4-bar F Dorian hook leaving 1.75-2.0 beat breathing rests
# at the end of every bar (active in steps 0..8, silent across steps 9..15).
# Format: (step_in_4bars, note_name, duration_steps, velocity, prob, pan)
CORE_KALIMBA_HOOK_4BAR: tuple[tuple[int, str, float, float, float, float], ...] = (
    # Bar 1 (Fm9 / Abmaj7): buoyant upward Dorian leap & warm landing
    (0, "F4", 2.0, 0.92, 1.00, -0.14),
    (3, "Ab4", 2.0, 0.84, 0.92, 0.12),
    (5, "C5", 2.0, 0.88, 1.00, -0.08),
    (7, "D5", 1.8, 0.84, 0.86, 0.16),
    # Bar 2 (Bb13 / Gm7): singable stepwise answer with open air beats 3-4
    (16, "C5", 2.0, 0.86, 1.00, -0.10),
    (19, "Bb4", 2.0, 0.82, 0.88, 0.14),
    (22, "G4", 2.2, 0.80, 0.94, -0.12),
    # Bar 3 (Dbmaj7 / Fm9): soaring arch over the bVI / i lift
    (32, "Ab4", 2.0, 0.88, 1.00, -0.16),
    (35, "C5", 2.0, 0.86, 0.90, 0.12),
    (37, "Eb5", 2.0, 0.90, 1.00, -0.06),
    (39, "F5", 1.8, 0.84, 0.82, 0.18),
    # Bar 4 (Eb6/9 / Csus4): graceful cadence settling into breathing space
    (48, "Eb5", 2.0, 0.86, 1.00, -0.12),
    (51, "C5", 2.0, 0.82, 0.86, 0.10),
    (54, "Bb4", 2.2, 0.78, 0.78, 0.04),
)

# Crystalline bell responses placed strictly inside kalimba_lead rests (steps 10..14)
# Format: (bar_in_8bar_cycle, step_in_bar, note_name, duration_steps, velocity, pan)
BELL_RESPONSE_8BAR: tuple[tuple[int, int, str, float, float, float], ...] = (
    (1, 10, "F5", 2.0, 0.74, 0.24),
    (1, 13, "Eb5", 1.8, 0.66, -0.20),
    (3, 10, "G5", 2.0, 0.76, 0.26),
    (3, 12, "F5", 2.0, 0.70, -0.22),
    (5, 10, "D5", 2.0, 0.72, 0.22),
    (5, 13, "C5", 1.8, 0.64, -0.18),
    (7, 10, "G5", 2.0, 0.78, 0.26),
    (7, 13, "F5", 1.8, 0.72, -0.20),
)


def melodic_negative_space_ratio() -> float:
    """Fraction of 16th-note steps in an 8-bar cycle left as open breathing air."""
    covered = np.zeros(CYCLE_BARS * 16, dtype=bool)
    for half in (0, 4):
        for step, _, dur, _, _, _ in CORE_KALIMBA_HOOK_4BAR:
            s0 = half * 16 + step
            s1 = min(CYCLE_BARS * 16, int(math.ceil(s0 + dur)))
            covered[s0:s1] = True
    for b_idx, step, _, dur, _, _ in BELL_RESPONSE_8BAR:
        s0 = b_idx * 16 + step
        s1 = min(CYCLE_BARS * 16, int(math.ceil(s0 + dur)))
        covered[s0:s1] = True
    return float(1.0 - covered.mean())


def _build_mutated_kalimba_events(  # pylint: disable=too-many-locals
    n_bars: int,
    *,
    variant: str,
    start_bar_global: int,
    seed: int,
) -> list[StepEvent]:
    """Expand CORE_KALIMBA_HOOK_4BAR across n_bars using PatternMutator every 4th/8th bar."""
    mutator = PatternMutator(steps_per_bar=16, harmony=HARMONY_TRACK, seed=seed)
    rng = np.random.default_rng(seed + 17)
    events: list[StepEvent] = []

    for bar_idx in range(n_bars):
        global_bar = start_bar_global + bar_idx
        hook_bar = bar_idx % 4

        # Extract the base 1-bar slice from CORE_KALIMBA_HOOK_4BAR
        bar_events: list[StepEvent] = []
        for step_4, note_name, dur, vel, prob, pan in CORE_KALIMBA_HOOK_4BAR:
            if step_4 // 16 != hook_bar:
                continue
            local_step = step_4 % 16
            midi_val = HARMONY_TRACK.snap_to_harmony(_note_midi(note_name), global_bar)
            if variant == "bloom" and hook_bar == 2 and local_step >= 5:
                midi_val = HARMONY_TRACK.harmonize_interval(midi_val, global_bar, semitones=12)
            bar_events.append(
                StepEvent(
                    step=local_step,
                    note_or_fn=midi_val,
                    velocity=vel,
                    prob=max(0.75, min(1.0, prob)),
                    pan=pan,
                    duration_steps=dur,
                )
            )

        if variant == "sleep":
            # Gentle hushed burrow motif: keep core anchor notes only
            bar_events = [ev for ev in bar_events if ev.step in (0, 5, 6)]
        elif variant != "intro":
            # Mutate every 4th & 8th bar for organic unpredictability while preserving core hook
            if (bar_idx + 1) % 8 == 0:
                bar_events = mutator.invert_tail(
                    bar_events, tail_steps=6, pattern_steps=9, bar_number=global_bar
                )
                bar_events = mutator.octave_scatter(
                    bar_events, prob=0.35, shifts=(12,), bar_number=global_bar, rng=rng
                )
            elif (bar_idx + 1) % 4 == 0:
                bar_events = mutator.syncopate_shift(
                    bar_events, shift_steps=-1, min_step=2, pattern_steps=9
                )

        # Keep kalimba strictly inside call window (steps 0..8) so phrase rests stay clean
        for ev in bar_events:
            clamped_step = max(0, min(8, int(ev.step)))
            midi_snapped = HARMONY_TRACK.snap_to_harmony(int(ev.note_or_fn), global_bar)
            # Keep pitch comfortable in singable F4..A5 range
            while midi_snapped > 81:
                midi_snapped -= 12
            while midi_snapped < 63:
                midi_snapped += 12
            events.append(
                StepEvent(
                    step=bar_idx * 16 + clamped_step,
                    note_or_fn=midi_snapped,
                    velocity=ev.velocity,
                    prob=max(0.75, min(1.0, ev.prob)),
                    pan=ev.pan,
                    duration_steps=min(ev.duration_steps, max(1.0, 9.0 - clamped_step)),
                )
            )

    return events


def kalimba_and_bell_pair_loop(  # pylint: disable=too-many-locals
    bars: int = 8,
    *,
    variant: str = "theme",
    start_bar_global: int = 1,
    seed: int = 10501,
) -> tuple[np.ndarray, np.ndarray]:
    """Render paired ``(kalimba_lead, bell_response)`` separated via CallResponseSequencer.

    Variants: ``intro``, ``theme``, ``foraging``, ``sleep``, ``bloom``, ``outro``.
    """
    n_bars = max(1, int(bars))
    total = n_bars * SAMPLES_PER_BAR
    v_key = str(variant).strip().lower()

    # 1) Kalimba lead dry synthesis: synth_kalimba_tine subtly layered with synth_chill_lead
    kal_events = _build_mutated_kalimba_events(
        n_bars, variant=v_key, start_bar_global=start_bar_global, seed=seed
    )

    def _kalimba_voice(midi_note: int, dur_s: float, vel: float) -> np.ndarray:
        freq = _midi_freq(int(midi_note))
        note_dur = max(0.30, dur_s * 1.18)
        tine = synth_kalimba_tine(
            freq,
            duration=note_dur,
            velocity=vel,
            brightness=0.58 if v_key != "sleep" else 0.42,
            body_resonance=0.46,
            thumb_buzz=0.22,
            seed=seed + int(midi_note) * 7,
            sample_rate=SAMPLE_RATE,
        )
        chill = synth_chill_lead(
            freq,
            duration=note_dur * 0.92,
            vibrato_hz=4.4,
            vibrato_depth=0.004,
            sample_rate=SAMPLE_RATE,
        )
        chill = lowpass_filter(chill, 2400.0, order=2, sample_rate=SAMPLE_RATE)
        n = min(tine.shape[0], chill.shape[0])
        blended = (tine[:n] * np.float32(0.76) + chill[:n] * np.float32(0.24)).astype(np.float32)
        return blended

    dry_kalimba = render_step_sequence(
        kal_events,
        SAMPLES_PER_BAR,
        bars=n_bars,
        steps_per_bar=16,
        swing=SWING,
        jitter_ms=2.4,
        velocity_accents=FLAT_ACCENTS,
        voice_fn=_kalimba_voice,
        seed=seed + 41,
        sample_rate=SAMPLE_RATE,
    )

    # 2) Bell response dry synthesis: synth_soft_bell_pluck + synth_pluck_counter inside rests
    dry_bell = make_stereo_buffer(total + SAMPLES_PER_BAR)
    for b_idx in range(n_bars):
        global_bar = start_bar_global + b_idx
        cyc_bar = b_idx % CYCLE_BARS
        off = b_idx * SAMPLES_PER_BAR
        for row_bar, step, note_name, dur_steps, vel, pan in BELL_RESPONSE_8BAR:
            if row_bar != cyc_bar:
                continue
            if v_key == "intro" and cyc_bar not in (3, 7):
                continue
            midi_val = HARMONY_TRACK.snap_to_harmony(_note_midi(note_name), global_bar)
            freq = _midi_freq(midi_val)
            dur_s = _step_seconds(dur_steps + 0.6)
            bell = synth_soft_bell_pluck(freq, duration=dur_s, sample_rate=SAMPLE_RATE)
            pluck = synth_pluck_counter(
                freq, duration=max(0.18, dur_s * 0.72), fm_ratio=2.0, fm_index=2.4,
                sample_rate=SAMPLE_RATE,
            )
            n = min(bell.shape[0], pluck.shape[0])
            layered = (bell[:n] * np.float32(0.72) + pluck[:n] * np.float32(0.28)).astype(
                np.float32
            )
            pos = off + (step * SAMPLES_PER_BAR) // 16
            gain = vel * (0.62 if v_key == "sleep" else 0.80)
            mix_into(dry_bell, layered, pos, gain=gain, pan=pan)
            if v_key == "bloom" and step == 10:
                hi_midi = HARMONY_TRACK.harmonize_interval(midi_val, global_bar, semitones=7)
                shimmer = synth_soft_bell_pluck(
                    _midi_freq(hi_midi), duration=dur_s * 0.9, sample_rate=SAMPLE_RATE
                )
                mix_into(dry_bell, shimmer, pos + SAMPLES_PER_BEAT // 4, gain=gain * 0.44, pan=-pan)

    # 3) CallResponseSequencer guarantees bell_response answers strictly inside kalimba rests
    seq = CallResponseSequencer(
        SAMPLES_PER_BAR,
        call_beats=2.25,
        rest_after_call_beats=0.25,
        response_beats=1.25,
        rest_after_response_beats=0.25,
        beats_per_bar=4,
        crossfade_ms=10.0,
        sample_rate=SAMPLE_RATE,
    )
    gated_kalimba, gated_bell, _ = seq.render_alternation(
        dry_kalimba[:total], dry_bell[:total], n_bars
    )

    # 4) Warm dotted-eighth delay + subtle analog tape wobble on kalimba_lead
    kal_fx = effect_dotted_delay(
        gated_kalimba,
        bpm=float(BPM),
        mix=0.26,
        feedback=0.38,
        cutoff_hz=2400.0,
        sample_rate=SAMPLE_RATE,
    )
    kal_fx = effect_tape_wobble(
        kal_fx,
        wow_rate=0.42,
        wow_depth=0.0014,
        flutter_rate=5.1,
        flutter_depth=0.0004,
        sample_rate=SAMPLE_RATE,
    )
    kal_fx = highpass_filter(kal_fx, 190.0, order=2, sample_rate=SAMPLE_RATE)

    # Crystalline echo polish on bell_response
    bell_fx = effect_dotted_delay(
        gated_bell,
        bpm=float(BPM),
        mix=0.22,
        feedback=0.34,
        cutoff_hz=3200.0,
        sample_rate=SAMPLE_RATE,
    )
    bell_fx = highpass_filter(bell_fx, 280.0, order=2, sample_rate=SAMPLE_RATE)

    return kal_fx.astype(np.float32), bell_fx.astype(np.float32)


# ---------------------------------------------------------------------------
# 5. Lush Meadow Pads (`meadow_pads`) shaped by sync_lfo (1/2 & 1/4T) + Chorus
# ---------------------------------------------------------------------------


def meadow_pads_loop(  # pylint: disable=too-many-locals
    bars: int = 8,
    *,
    mode: str = "lush",
    seed: int = 10601,
) -> np.ndarray:
    """Render warm minor pads & analog strings shaped by 1/2 & 1/4T sync_lfo + stereo chorus."""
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
            start_cutoff_hz=520.0 if m_key == "sleep" else 620.0,
            end_cutoff_hz=1250.0 if m_key == "sleep" else 1680.0,
            sample_rate=SAMPLE_RATE,
        )
        mix_into(buf, pad, off, gain=0.58 if m_key != "bloom" else 0.62)

        str_gain = {
            "mist": 0.24,
            "sleep": 0.30,
            "lush": 0.36,
            "bloom": 0.48,
            "outro": 0.28,
        }.get(m_key, 0.36)
        strings = synth_analog_strings(
            freqs[1:],
            duration=bar_s * 1.10,
            cutoff_hz=1750.0 if m_key == "sleep" else 2250.0,
            sample_rate=SAMPLE_RATE,
        )
        mix_into(buf, strings, off, gain=str_gain)

    folded = _fold_tail(buf, n_bars)

    # Tempo-synced 1/2 and 1/4T LFO modulation for organic wetland breeze shimmer
    rate_schedule = [(0.0, "1/2"), (4.0, "1/4T")] if n_bars >= 8 else [(0.0, "1/2"), (2.0, "1/4T")]
    lfo = sync_lfo(
        total,
        SAMPLES_PER_BAR,
        rate_schedule=rate_schedule,
        shape="sine",
        bipolar=False,
        seed=seed,
    )
    depth = 0.22 if m_key != "bloom" else 0.30
    mod_env = (1.0 - depth + depth * lfo).astype(np.float32)

    # Split into warm bed and upper airy shimmer so LFO gently breathes on the harmonics
    warm_bed = lowpass_filter(folded, cutoff_hz=820.0, order=2, sample_rate=SAMPLE_RATE)
    air_band = folded - warm_bed
    modulated = (warm_bed * (0.90 + 0.10 * mod_env)[:, None] + air_band * mod_env[:, None]).astype(
        np.float32
    )

    chorused = effect_stereo_chorus(
        modulated, rate=0.46, depth_ms=3.5, mix=0.42, sample_rate=SAMPLE_RATE
    )
    chorused = highpass_filter(chorused, cutoff_hz=145.0, order=2, sample_rate=SAMPLE_RATE)
    chorused = stereo_width_sculpt(
        chorused, sub_mono_hz=160.0, mid_width=1.18, high_width=1.34, sample_rate=SAMPLE_RATE
    )
    return chorused.astype(np.float32)
