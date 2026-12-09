# SPDX-License-Identifier: CC-BY-SA-4.0
# Copyright 2026 Dustin Massop
"""Pattern generators for Boreal Night Watch (82 BPM F Dorian late-night lo-fi)."""

from __future__ import annotations

import math

import numpy as np

from groovebox import (
    CallResponseSequencer,
    StepEvent,
    VelocityRoundRobinVoice,
    euclidean_pattern,
    humanize_grid,
    render_step_sequence,
)
from synth import (
    bus_soft_clip,
    effect_12bit_sampler,
    effect_dotted_delay,
    effect_stereo_chorus,
    effect_tape_wobble,
    highpass_filter,
    lowpass_filter,
    make_stereo_buffer,
    mix_into,
    parallel_drum_glue,
    stereo_width_sculpt,
    synth_atabaque_tom,
    synth_dusty_kick,
    synth_epiano_chord,
    synth_groovy_mid_bass,
    synth_kalimba_tine,
    synth_room_snare_rim,
    synth_shaker,
    synth_soft_bell_pluck,
    synth_sub_bass,
    synth_warm_minor_pad,
    synth_warm_sub_bass,
    synth_wistful_lead,
    synth_wood_xylophone,
    transient_shaper,
)
from tracks.boreal_night_watch.config import (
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
# Shared helpers
# ---------------------------------------------------------------------------


def _step_seconds(steps: float) -> float:
    """Duration in seconds of ``steps`` 16th-note steps at 82 BPM."""
    return steps * SAMPLES_PER_BAR / (16.0 * SAMPLE_RATE)


def _fold_tail(buf: np.ndarray, bars: int) -> np.ndarray:
    """Fold a buffer with trailing overflow back onto its head for seamless looping."""
    body = bars * SAMPLES_PER_BAR
    out = buf[:body].copy()
    tail = buf[body:]
    if tail.shape[0] > 0:
        n = min(tail.shape[0], body)
        out[:n] += tail[:n]
    return out


def _to_mono_stereo(audio: np.ndarray) -> np.ndarray:
    """Collapse audio to a strictly mono (L == R) stereo buffer."""
    arr = np.asarray(audio, dtype=np.float32)
    mono = arr if arr.ndim == 1 else 0.5 * (arr[:, 0] + arr[:, 1])
    return np.stack((mono, mono), axis=1).astype(np.float32)


def _note_midi(note: str) -> int:
    """Convert a note name (F Dorian pitch table) to a MIDI note number."""
    return int(round(69.0 + 12.0 * math.log2(freq_of(note) / 440.0)))


def _midi_freq(midi: int) -> float:
    return 440.0 * (2.0 ** ((int(midi) - 69) / 12.0))


def _lift_to_range(freq: float, lo: float = 120.0, hi: float = 480.0) -> float:
    """Octave-shift ``freq`` into the mellow mid-bass [lo, hi] band."""
    f = float(freq)
    while f < lo:
        f *= 2.0
    while f > hi:
        f *= 0.5
    return f


# ---------------------------------------------------------------------------
# 1. Dusty boom-bap pocket (`drums_lofi`)
# ---------------------------------------------------------------------------

_KICK_STEPS: dict[str, tuple[tuple[int, float], ...]] = {
    "pocket_a": ((0, 1.00), (7, 0.70), (10, 0.92)),
    "pocket_b": ((0, 1.00), (3, 0.62), (10, 0.90), (14, 0.66)),
}
_SNARE_STEPS: tuple[tuple[int, float], ...] = ((4, 0.86), (12, 0.90))


def _build_lofi_kit(seed: int) -> dict[str, VelocityRoundRobinVoice]:
    """Warm round-robin kit: dusty kick, room snare/rim, soft shaker."""
    kick = synth_dusty_kick(duration=0.30, start_freq=116.0, end_freq=44.0, sweep_ms=56.0)
    snare = synth_room_snare_rim(duration=0.22, seed=seed + 11)
    rim = highpass_filter(
        synth_room_snare_rim(duration=0.10, seed=seed + 12), 700.0, order=2
    )
    shaker = synth_shaker(duration=0.070, velocity=0.9, seed=seed + 13)
    return {
        "kick": VelocityRoundRobinVoice(
            kick, layers=4, pitch_cents=7.0, lpf_min_hz=900.0, lpf_max_hz=2600.0,
            transient_snap=0.12, seed=seed + 1,
        ),
        "snare": VelocityRoundRobinVoice(
            snare, layers=4, pitch_cents=10.0, lpf_min_hz=2800.0, lpf_max_hz=8500.0,
            transient_snap=0.12, seed=seed + 2,
        ),
        "rim": VelocityRoundRobinVoice(
            rim, layers=4, pitch_cents=14.0, lpf_min_hz=2400.0, lpf_max_hz=7000.0,
            transient_snap=0.10, seed=seed + 3,
        ),
        "shaker": VelocityRoundRobinVoice(
            shaker, layers=4, pitch_cents=18.0, lpf_min_hz=3600.0, lpf_max_hz=9500.0,
            transient_snap=0.08, seed=seed + 4,
        ),
    }


def drums_lofi_loop(  # pylint: disable=too-many-locals,too-many-branches
    bars: int = 4,
    *,
    mode: str = "pocket",
    seed: int = 8201,
) -> tuple[np.ndarray, np.ndarray]:
    """Render swung (0.58) lo-fi drums and a kick-only sidechain trigger ``(drums, sc)``.

    Modes: ``intro`` (shaker + rim pulse), ``pocket`` (full boom-bap), ``groove`` (pocket with
    extra ghost notes), ``breakdown`` (brushed shaker + rims only) and ``outro`` (sparse pocket).
    """
    n_bars = max(1, int(bars))
    total = n_bars * SAMPLES_PER_BAR
    key = str(mode).strip().lower()
    kit = _build_lofi_kit(seed)
    drums = make_stereo_buffer(total)
    sc_trigger = make_stereo_buffer(total)
    kick_env = synth_dusty_kick(duration=0.20, start_freq=112.0, end_freq=46.0, sweep_ms=40.0)

    def place(voice: str, entries: list[tuple[int, float]], gain: float, pan: float, sd: int):
        steps = [e[0] for e in entries]
        if not steps:
            return
        timing = humanize_grid(
            steps, SAMPLES_PER_BAR, 16, swing=SWING, jitter_ms=3.2,
            velocity_accents=FLAT_ACCENTS, seed=seed + sd,
        )
        for (pos, _), (_, vel) in zip(timing, entries):
            mix_into(drums, kit[voice].hit(vel), pos, gain=gain * vel, pan=pan)
            if voice == "kick":
                mix_into(sc_trigger, kick_env, pos, gain=vel)

    kicks: list[tuple[int, float]] = []
    snares: list[tuple[int, float]] = []
    rims: list[tuple[int, float]] = []
    shakers: list[tuple[int, float]] = []
    for b_idx in range(n_bars):
        base = b_idx * 16
        if key in ("pocket", "groove", "outro"):
            pat = _KICK_STEPS["pocket_a" if b_idx % 2 == 0 else "pocket_b"]
            if key == "outro":
                pat = pat[:2]
            kicks += [(base + s, v) for s, v in pat]
            snares += [(base + s, v) for s, v in _SNARE_STEPS]
            if key == "groove":
                rims.append((base + (9 if b_idx % 2 == 0 else 15), 0.34))
            for s in range(2, 16, 2):
                sh_step = base + s + 1 if s % 4 == 2 else base + s
                shakers.append((sh_step, 0.34 + 0.12 * (s % 4 == 0)))
        elif key == "intro":
            shakers += [(base + s, 0.30 + 0.10 * (s % 4 == 0)) for s in range(0, 16, 2)]
            rims.append((base + 12, 0.46))
            if b_idx % 2 == 1:
                rims.append((base + 6, 0.28))
        else:  # breakdown: brushed shaker + sparse rims
            shakers += [(base + s, 0.26 + 0.08 * (s % 8 == 0)) for s in range(0, 16, 2)]
            rims += [(base + 4, 0.34), (base + 12, 0.38)]
    place("kick", kicks, 0.92, 0.0, 10)
    place("snare", snares, 0.62, 0.03, 20)
    place("rim", rims, 0.52, -0.12, 30)
    place("shaker", shakers, 0.50, 0.26, 40)

    # Soft modes are synthesized quietly; lift them so the pulse stays audible in the mix
    drums = drums * np.float32({"intro": 3.0, "breakdown": 2.4}.get(key, 1.0))
    drums = effect_12bit_sampler(drums, bits=12, downsample=2)
    drums = transient_shaper(drums, attack_boost=-0.16, sustain_cut=0.06)
    drums = parallel_drum_glue(drums, threshold_db=-20.0, ratio=3.0, wet=0.16)
    return drums.astype(np.float32), sc_trigger.astype(np.float32)


# ---------------------------------------------------------------------------
# 2. Strictly mono sub bass (`sub_bass`) and mellow mid bass (`mid_bass`)
# ---------------------------------------------------------------------------


def sub_bass_loop(bars: int = 8, *, mode: str = "main", seed: int = 8301) -> np.ndarray:
    """Mono warm sub anchors (root + 5th, ``< 115 Hz``) with a soft 14 ms attack."""
    del seed
    n_bars = max(1, int(bars))
    buf = make_stereo_buffer((n_bars + 1) * SAMPLES_PER_BAR)
    key = str(mode).strip().lower()
    for b_idx in range(n_bars):
        root = freq_of(BASS_ROOTS_8BAR[b_idx % CYCLE_BARS])
        fifth = freq_of(BASS_FIFTHS_8BAR[b_idx % CYCLE_BARS])
        off = b_idx * SAMPLES_PER_BAR
        root_note = synth_sub_bass(root, _step_seconds(9.0), attack_s=0.014)
        mix_into(buf, _to_mono_stereo(root_note), off, gain=0.92)
        if key != "sparse":
            fifth_note = synth_warm_sub_bass(fifth, _step_seconds(3.5), cutoff_hz=220.0)
            pos = off + (10 * SAMPLES_PER_BAR) // 16 + (SAMPLES_PER_BEAT // 8 if b_idx % 2 else 0)
            mix_into(buf, _to_mono_stereo(fifth_note), pos, gain=0.58)
    return _fold_tail(buf, n_bars).astype(np.float32)


def mid_bass_loop(  # pylint: disable=too-many-locals
    bars: int = 8, *, mode: str = "main", seed: int = 8302
) -> np.ndarray:
    """Mellow fingered-bass pocket notes in the 120-480 Hz band, humanized and swung."""
    n_bars = max(1, int(bars))
    buf = make_stereo_buffer((n_bars + 1) * SAMPLES_PER_BAR)
    key = str(mode).strip().lower()
    for b_idx in range(n_bars):
        root = _lift_to_range(freq_of(BASS_ROOTS_8BAR[b_idx % CYCLE_BARS]) * 2.0)
        fifth = _lift_to_range(freq_of(BASS_FIFTHS_8BAR[b_idx % CYCLE_BARS]) * 2.0)
        notes: list[tuple[int, float, float, float]] = [
            (3, root, 2.5, 0.78),
            (7, fifth, 2.0, 0.64),
            (11, root, 2.0, 0.70),
        ]
        if key == "groove" and b_idx % 2 == 1:
            notes.append((14, min(480.0, root * 1.5), 1.5, 0.52))
        steps = [b_idx * 16 + n[0] for n in notes]
        timing = humanize_grid(
            steps, SAMPLES_PER_BAR, 16, swing=SWING, jitter_ms=2.4,
            velocity_accents=FLAT_ACCENTS, seed=seed + b_idx,
        )
        for (pos, _), (_, freq, dur, vel) in zip(timing, notes):
            note = synth_groovy_mid_bass(freq, _step_seconds(dur), cutoff_hz=480.0)
            mix_into(buf, note, pos, gain=0.80 * vel)
    out = _fold_tail(buf, n_bars)
    return out.astype(np.float32)


def bass_bus_loop(sub: np.ndarray, mid: np.ndarray) -> np.ndarray:
    """Route sub + mid bass through the soft-clip bus and width sculptor."""
    bus = bus_soft_clip(sub, mid, sub_gain=1.28, mid_gain=0.42, drive=1.22)
    return stereo_width_sculpt(bus, sub_mono_hz=115.0, mid_width=1.08, high_width=1.10)


# ---------------------------------------------------------------------------
# 3. Tape-warm Rhodes + warm minor pad (`rhodes_chords`)
# ---------------------------------------------------------------------------


def rhodes_chords_loop(  # pylint: disable=too-many-locals
    bars: int = 8, *, mode: str = "main", seed: int = 8401
) -> np.ndarray:
    """Lush mellow Rhodes + warm minor pad (cutoff <= 1750 Hz), tape wow/flutter + chorus."""
    del seed
    n_bars = max(1, int(bars))
    buf = make_stereo_buffer((n_bars + 1) * SAMPLES_PER_BAR)
    key = str(mode).strip().lower()
    bar_s = _step_seconds(16.0)
    for b_idx in range(n_bars):
        _, notes = CHORD_PROGRESSION_8BAR[b_idx % CYCLE_BARS]
        freqs = [freq_of(n) for n in notes]
        off = b_idx * SAMPLES_PER_BAR
        if key != "pad_only":
            ep = synth_epiano_chord(freqs, bar_s * 0.80, cutoff_hz=1700.0)
            mix_into(buf, ep, off, gain=0.54 if key != "soft" else 0.40)
            if b_idx % 2 == 1 and key == "main":
                # Gentle offbeat comp stab leaves the rest of the bar to breathe
                ep2 = synth_epiano_chord(freqs[:3], _step_seconds(3.0), cutoff_hz=1500.0)
                mix_into(buf, ep2, off + (10 * SAMPLES_PER_BAR) // 16, gain=0.28, pan=0.1)
        pad = synth_warm_minor_pad(
            [f * 0.5 if f > 330.0 else f for f in freqs],
            bar_s * 1.12, start_cutoff_hz=620.0, end_cutoff_hz=1650.0,
        )
        mix_into(buf, pad, off, gain=0.30 if key != "pad_only" else 0.46)
    out = _fold_tail(buf, n_bars)
    out = effect_tape_wobble(out, wow_rate=0.38, wow_depth=0.0013, flutter_rate=5.2,
                             flutter_depth=0.0004)
    out = effect_stereo_chorus(out, rate=0.45, depth_ms=3.0, mix=0.30)
    return lowpass_filter(out, 4200.0, order=2, sample_rate=SAMPLE_RATE).astype(np.float32)


# ---------------------------------------------------------------------------
# 4. Wistful lead + soft bell call-and-response (`wistful_lead`)
# ---------------------------------------------------------------------------

# (step_in_bar, note, duration_steps, velocity, pan) per cycle bar index (0-based)
LEAD_CALLS: dict[int, tuple[tuple[int, str, int, float, float], ...]] = {
    0: ((2, "C5", 6, 0.80, -0.10), (9, "Ab4", 3, 0.70, 0.06)),
    2: ((0, "Ab4", 5, 0.74, -0.06), (7, "Eb5", 4, 0.70, 0.10)),
    4: ((2, "Eb5", 6, 0.78, -0.08), (9, "C5", 3, 0.68, 0.06)),
    6: ((0, "Ab4", 4, 0.72, -0.06), (5, "C5", 6, 0.78, 0.08)),
}
BELL_RESPONSES: dict[int, tuple[tuple[int, str, int, float, float], ...]] = {
    1: ((1, "D5", 3, 0.74, 0.20), (7, "F5", 3, 0.68, -0.16)),
    3: ((0, "Db5", 3, 0.72, 0.18), (6, "Ab4", 3, 0.66, -0.14)),
    5: ((2, "D5", 3, 0.72, 0.16), (8, "Bb4", 3, 0.64, -0.12)),
    7: ((0, "G4", 3, 0.70, 0.18), (6, "C5", 3, 0.66, -0.10)),
}


def lead_negative_space_ratio() -> float:
    """Fraction of 16th-note steps in the 8-bar cycle with no lead/bell note sounding."""
    covered = np.zeros(CYCLE_BARS * 16, dtype=bool)
    for table in (LEAD_CALLS, BELL_RESPONSES):
        for b_idx, events in table.items():
            for step, _, dur, _, _ in events:
                s0 = b_idx * 16 + step
                covered[s0 : s0 + dur] = True
    return float(1.0 - covered.mean())


def _snap_freq(note: str, bar_number: int, interval: int = 0) -> float:
    """Resolve a note, optionally shifted by ``interval`` semitones, snapped to harmony."""
    midi = _note_midi(note)
    if interval:
        midi = HARMONY_TRACK.harmonize_interval(midi, bar_number, semitones=interval)
    else:
        midi = HARMONY_TRACK.snap_to_harmony(midi, bar_number)
    return _midi_freq(midi)


def wistful_lead_loop(  # pylint: disable=too-many-locals
    bars: int = 8, *, variant: str = "theme", seed: int = 8501
) -> np.ndarray:
    """Calm call-and-response lead/bell motif with warm dotted delay (~50% negative space).

    Variants: ``theme`` (lead calls + bell answers), ``bells_only`` (breakdown hush) and
    ``counter`` (theme plus octave-lifted bell counter-harmony).
    """
    del seed
    n_bars = max(1, int(bars))
    total = n_bars * SAMPLES_PER_BAR
    key = str(variant).strip().lower()
    lead_arr = make_stereo_buffer(total + SAMPLES_PER_BAR)
    bell_arr = make_stereo_buffer(total + SAMPLES_PER_BAR)
    for b_idx in range(n_bars):
        bar_number = b_idx + 1
        off = b_idx * SAMPLES_PER_BAR
        cyc = b_idx % CYCLE_BARS
        if key != "bells_only":
            for step, note, dur, vel, pan in LEAD_CALLS.get(cyc, ()):
                f = _snap_freq(note, bar_number)
                clip = synth_wistful_lead_note(f, _step_seconds(dur))
                mix_into(
                    lead_arr, clip, off + (step * SAMPLES_PER_BAR) // 16, gain=vel * 0.7, pan=pan
                )
        for step, note, dur, vel, pan in BELL_RESPONSES.get(cyc, ()):
            pos = off + (step * SAMPLES_PER_BAR) // 16
            gain = vel * (0.62 if key == "bells_only" else 0.7)
            bell = synth_soft_bell_pluck(
                _snap_freq(note, bar_number), duration=_step_seconds(dur + 1)
            )
            mix_into(bell_arr, bell, pos, gain=gain, pan=pan)
            if key == "counter":
                hi = synth_soft_bell_pluck(
                    _snap_freq(note, bar_number, 12), duration=_step_seconds(dur + 1)
                )
                mix_into(bell_arr, hi, pos + SAMPLES_PER_BEAT // 4, gain=gain * 0.52, pan=-pan)
                fifth = synth_soft_bell_pluck(
                    _snap_freq(note, bar_number, 7), duration=_step_seconds(dur)
                )
                mix_into(bell_arr, fifth, pos, gain=gain * 0.30, pan=pan * 0.5)
    seq = CallResponseSequencer(
        SAMPLES_PER_BAR, call_beats=3.0, rest_after_call_beats=1.0,
        response_beats=3.0, rest_after_response_beats=1.0, crossfade_ms=12.0,
    )
    _, _, mixed = seq.render_alternation(lead_arr[:total], bell_arr[:total], n_bars)
    out = effect_dotted_delay(mixed, BPM, mix=0.22, feedback=0.36, cutoff_hz=1650.0)
    return lowpass_filter(out, 5200.0, order=2, sample_rate=SAMPLE_RATE).astype(np.float32)


def synth_wistful_lead_note(freq: float, duration: float) -> np.ndarray:
    """Understated wistful lead note (cutoff kept warm at 1600 Hz)."""
    return synth_wistful_lead(freq, duration, vibrato_depth=0.004, cutoff_hz=1600.0)


# ---------------------------------------------------------------------------
# 5. Gentle, rapid, high-pitched hand drum (`hand_drum`)
# ---------------------------------------------------------------------------

# Tuned F Dorian high hand-drum pitches: (pitch_hz, duration_s)
_HAND_DRUM_PITCHES: tuple[tuple[float, float], ...] = (
    (349.23, 0.105),  # F4
    (392.00, 0.095),  # G4
    (523.25, 0.085),  # C5
    (587.33, 0.075),  # D5
)


def _build_hand_drum_voices(seed: int) -> tuple[VelocityRoundRobinVoice, ...]:
    """Build 4 F Dorian high-pitched hand-drum voices with organic finger-tap transients."""
    voices: list[VelocityRoundRobinVoice] = []
    for idx, (pitch_hz, dur_s) in enumerate(_HAND_DRUM_PITCHES):
        skin = synth_atabaque_tom(
            pitch_hz=pitch_hz,
            duration=dur_s,
            drive=1.15,
            seed=seed + idx * 17,
            sample_rate=SAMPLE_RATE,
        )
        # Subtle high-tuned kalimba/xylophone finger-tap transient blended onto the skin
        if idx % 2 == 0:
            tap = synth_kalimba_tine(
                pitch_hz * 2.0,
                duration=dur_s,
                velocity=0.38,
                brightness=0.35,
                body_resonance=0.25,
                thumb_buzz=0.12,
                seed=seed + 100 + idx,
                sample_rate=SAMPLE_RATE,
            )
        else:
            tap = synth_wood_xylophone(
                pitch_hz * 2.0,
                duration=dur_s,
                velocity=0.36,
                mallet_hardness=0.34,
                decay_s=0.028,
                seed=seed + 200 + idx,
                sample_rate=SAMPLE_RATE,
            )
        n = min(skin.shape[0], tap.shape[0])
        blended = (skin[:n] * np.float32(0.76) + tap[:n] * np.float32(0.24)).astype(np.float32)
        blended = highpass_filter(blended, 180.0, order=2, sample_rate=SAMPLE_RATE)
        blended = lowpass_filter(blended, 4600.0, order=2, sample_rate=SAMPLE_RATE)
        voices.append(
            VelocityRoundRobinVoice(
                blended,
                layers=4,
                pitch_cents=12.0,
                lpf_min_hz=2600.0,
                lpf_max_hz=6200.0,
                transient_snap=0.10,
                seed=seed + 300 + idx,
                sample_rate=SAMPLE_RATE,
            )
        )
    return tuple(voices)


def hand_drum_loop(  # pylint: disable=too-many-locals
    bars: int = 8, *, mode: str = "rolling", seed: int = 8601
) -> np.ndarray:
    """Render gentle, rapid, high-pitched F Dorian hand-drum finger patterns.

    Modes: ``sparse`` (Dusk Perch), ``rolling`` (Quiet Canopy / Moonlit Vigil / Deep Focus),
    ``breakdown`` (delicate brushed finger-roll fills), ``taper`` (Pre-Dawn Roost).
    """
    n_bars = max(1, int(bars))
    key = str(mode).strip().lower()
    voices = _build_hand_drum_voices(seed)

    pulses = {"sparse": 5, "rolling": 11, "breakdown": 7, "taper": 4}.get(key, 11)
    events: list[StepEvent] = []
    for b_idx in range(n_bars):
        base = b_idx * 16
        euc_steps = euclidean_pattern(pulses, 16, rotation=(b_idx * 3) % 16)
        euc_set = set(euc_steps)
        for step in range(16):
            is_accent = step in euc_set
            # Add soft rapid ghost-tap fills in rolling and breakdown modes
            if not is_accent:
                if key == "rolling" and step % 2 == 1:
                    vel = 0.24 if (step + b_idx) % 4 else 0.30
                elif key == "breakdown" and b_idx % 2 == 1 and step in (11, 13, 14, 15):
                    vel = 0.26
                else:
                    continue
            else:
                vel = 0.50 if step % 4 == 0 else (0.40 if step % 2 == 0 else 0.32)
                if key in ("sparse", "taper"):
                    vel *= 0.80

            # Rapid 32nd-note / triplet finger rolls on tasteful offbeats & turnarounds
            ratchet = 1
            if key == "rolling" and step in (6, 14) and b_idx % 2 == 1:
                ratchet = 2
            elif key == "rolling" and step == 15 and b_idx % 4 == 3:
                ratchet = 3
            elif key == "breakdown" and step in (12, 14) and b_idx % 2 == 1:
                ratchet = 3
            elif key == "sparse" and step == 14 and b_idx % 2 == 1:
                ratchet = 2

            tone_idx = (step + b_idx * 2 + (1 if ratchet > 1 else 0)) % len(voices)
            pan = float(0.22 * math.sin(0.65 * (base + step)))
            events.append(
                StepEvent(
                    step=base + step,
                    note_or_fn=tone_idx,
                    velocity=vel,
                    prob=1.0,
                    ratchet=ratchet,
                    pan=pan,
                    duration_steps=1.0,
                )
            )

    def _voice_fn(tone_idx: int, _dur_s: float, vel: float) -> np.ndarray:
        return voices[int(tone_idx)].hit(vel)

    buf = render_step_sequence(
        events,
        SAMPLES_PER_BAR,
        bars=n_bars,
        steps_per_bar=16,
        swing=SWING,
        jitter_ms=3.0,
        velocity_accents=FLAT_ACCENTS,
        voice_fn=_voice_fn,
        seed=seed + 50,
        sample_rate=SAMPLE_RATE,
    )
    buf = highpass_filter(buf, 180.0, order=2, sample_rate=SAMPLE_RATE)
    buf = lowpass_filter(buf, 4600.0, order=2, sample_rate=SAMPLE_RATE)
    return buf.astype(np.float32)
