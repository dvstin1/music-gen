# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright 2026 Dustin Massop
"""Hardware-style groovebox engine: probability/ratchets, swing, Perform FX, scenes & harmony."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Optional, Sequence

import numpy as np

from config import SAMPLE_RATE, note_to_midi
from synth import (
    drive_ramp,
    effect_beat_repeat,
    effect_speaker_flavor,
    effect_tape_stop,
    highpass_sweep,
    lowpass_sweep,
    make_stereo_buffer,
    mix_into,
    stereo_reverb_swell,
)

# 16th-note MPC-style pocket velocity accent template (strong beats 1/3, snappy 2/4, soft ghosts)
DEFAULT_VELOCITY_ACCENTS: tuple[float, ...] = (
    1.00,
    0.76,
    0.88,
    0.78,
    0.96,
    0.74,
    0.86,
    0.76,
    0.98,
    0.75,
    0.88,
    0.78,
    0.96,
    0.74,
    0.86,
    0.80,
)

_PITCH_CLASS_MAP: dict[str, int] = {
    "C": 0,
    "C#": 1,
    "Db": 1,
    "D": 2,
    "D#": 3,
    "Eb": 3,
    "E": 4,
    "F": 5,
    "F#": 6,
    "Gb": 6,
    "G": 7,
    "G#": 8,
    "Ab": 8,
    "A": 9,
    "A#": 10,
    "Bb": 10,
    "B": 11,
}


# ---------------------------------------------------------------------------
# 1 & 2. Groove Quantize, Micro-Timing, Probability & Ratcheting
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class StepEvent:
    """Single 16th-note groovebox trigger with probability, ratcheting & stereo pan."""

    step: int
    note_or_fn: Any
    velocity: float = 1.0
    prob: float = 1.0
    ratchet: int = 1
    pan: float = 0.0
    duration_steps: float = 1.0


def humanize_grid(
    steps: Sequence[int],
    samples_per_bar: int,
    steps_per_bar: int = 16,
    swing: float = 0.54,
    jitter_ms: float = 3.5,
    velocity_accents: Optional[Sequence[float]] = None,
    seed: int = 2001,
    sample_rate: int = SAMPLE_RATE,
) -> list[tuple[int, float]]:
    """Compute humanized (sample_offset, velocity_mult) pairs with MPC swing & jitter.

    Parameters
    ----------
    steps:
        Grid step indices (0-based; may span multiple bars).
    samples_per_bar:
        Exact integer sample length of one bar.
    steps_per_bar:
        Number of subdivisions per bar (default 16 for 16th-note grid).
    swing:
        MPC-style 16th swing ratio clamped to [0.50, 0.62].
    jitter_ms:
        Maximum micro-timing jitter (+/- jitter_ms) applied deterministically.
    velocity_accents:
        Optional per-step velocity multiplier template (defaults to 16th-note MPC accents).
    """
    rng = np.random.default_rng(seed)
    safe_swing = float(np.clip(swing, 0.50, 0.62))
    accents = tuple(velocity_accents) if velocity_accents is not None else DEFAULT_VELOCITY_ACCENTS
    max_jitter = max(0.0, float(jitter_ms)) * 0.001 * float(sample_rate)
    out: list[tuple[int, float]] = []

    for step in steps:
        bar_idx, step_in_bar = divmod(int(step), steps_per_bar)
        bar_base = bar_idx * samples_per_bar

        if steps_per_bar == 16 and safe_swing > 0.50 and (step_in_bar % 2 == 1):
            pair_idx = step_in_bar // 2
            raw_off = int(round((pair_idx + safe_swing) * samples_per_bar / 8.0))
        else:
            raw_off = (step_in_bar * samples_per_bar) // steps_per_bar

        if max_jitter > 0.0:
            # Keep beat-1 downbeat slightly tighter while offbeats breathe naturally
            scale = 0.35 if step_in_bar == 0 else 1.0
            jitter = int(round(rng.uniform(-max_jitter * scale, max_jitter * scale)))
        else:
            jitter = 0

        pos = max(0, bar_base + raw_off + jitter)
        vel_mult = float(accents[step_in_bar % len(accents)]) if accents else 1.0
        out.append((pos, vel_mult))
    return out


def _apply_micro_fades(
    audio: np.ndarray,
    fade_in_ms: float = 1.5,
    fade_out_ms: float = 2.5,
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    """Apply short anti-click micro-fades to a ratchet slice."""
    arr = np.asarray(audio, dtype=np.float32).copy()
    n = arr.shape[0]
    if n < 4:
        return arr
    fi = min(n // 3, max(2, int(round(fade_in_ms * 0.001 * sample_rate))))
    fo = min(n // 3, max(2, int(round(fade_out_ms * 0.001 * sample_rate))))
    ramp_in = np.linspace(0.0, 1.0, fi, dtype=np.float32)
    ramp_out = np.linspace(1.0, 0.0, fo, dtype=np.float32)
    if arr.ndim == 2:
        arr[:fi] *= ramp_in[:, np.newaxis]
        arr[-fo:] *= ramp_out[:, np.newaxis]
    else:
        arr[:fi] *= ramp_in
        arr[-fo:] *= ramp_out
    return arr


def _resolve_event_audio(
    note_or_fn: Any,
    duration_s: float,
    velocity: float,
    voice_fn: Optional[Callable[[Any, float, float], np.ndarray]] = None,
) -> np.ndarray:
    """Resolve a StepEvent payload into a float32 NumPy audio buffer."""
    if isinstance(note_or_fn, np.ndarray):
        return note_or_fn
    if callable(note_or_fn):
        try:
            return np.asarray(note_or_fn(duration_s, velocity), dtype=np.float32)
        except TypeError:
            return np.asarray(note_or_fn(), dtype=np.float32)
    if voice_fn is not None:
        return np.asarray(voice_fn(note_or_fn, duration_s, velocity), dtype=np.float32)
    raise TypeError(
        "StepEvent.note_or_fn must be an ndarray, callable, or paired with voice_fn"
    )


def render_step_sequence(
    events: Sequence[StepEvent],
    samples_per_bar: int,
    bars: int = 1,
    steps_per_bar: int = 16,
    *,
    swing: float = 0.50,
    jitter_ms: float = 0.0,
    velocity_accents: Optional[Sequence[float]] = None,
    voice_fn: Optional[Callable[[Any, float, float], np.ndarray]] = None,
    seed: int = 1001,
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    """Render a sequence of StepEvents with probability, ratcheting, swing & humanization."""
    total_samples = max(0, int(samples_per_bar) * max(1, int(bars)))
    buf = make_stereo_buffer(total_samples)
    if not events or total_samples == 0:
        return buf

    rng = np.random.default_rng(seed)
    step_samples = max(1, samples_per_bar // steps_per_bar)

    # Expand pattern events across all bars if events live within 1 bar; otherwise use absolute step
    max_step = max(ev.step for ev in events)
    pattern_bars = (max_step // steps_per_bar) + 1
    expanded: list[tuple[int, StepEvent]] = []
    for rep in range(0, bars, pattern_bars):
        for ev in events:
            abs_step = rep * steps_per_bar + ev.step
            if abs_step < bars * steps_per_bar:
                expanded.append((abs_step, ev))

    humanized = humanize_grid(
        [st for st, _ in expanded],
        samples_per_bar=samples_per_bar,
        steps_per_bar=steps_per_bar,
        swing=swing,
        jitter_ms=jitter_ms,
        velocity_accents=velocity_accents,
        seed=seed + 37,
        sample_rate=sample_rate,
    )

    for (pos, vel_mult), (_, ev) in zip(humanized, expanded):
        if ev.prob < 1.0 and float(rng.random()) > float(ev.prob):
            continue

        ratchets = max(1, int(ev.ratchet))
        step_dur_s = (ev.duration_steps * step_samples) / float(sample_rate)

        if ratchets == 1:
            smp = _resolve_event_audio(
                ev.note_or_fn, step_dur_s, ev.velocity * vel_mult, voice_fn=voice_fn
            )
            mix_into(buf, smp, pos, gain=ev.velocity * vel_mult, pan=ev.pan)
        else:
            sub_span = max(8, int(round((step_samples * ev.duration_steps) / float(ratchets))))
            sub_dur_s = sub_span / float(sample_rate)
            decay_curve = np.linspace(1.0, 0.55, ratchets, dtype=np.float32)
            for r_idx in range(ratchets):
                r_vel = float(ev.velocity * vel_mult * decay_curve[r_idx])
                raw_hit = _resolve_event_audio(ev.note_or_fn, sub_dur_s, r_vel, voice_fn=voice_fn)
                clipped_hit = raw_hit[: min(raw_hit.shape[0], int(sub_span * 1.15))]
                clean_hit = _apply_micro_fades(
                    clipped_hit, fade_in_ms=1.5, fade_out_ms=2.5, sample_rate=sample_rate
                )
                r_pos = pos + r_idx * sub_span
                mix_into(buf, clean_hit, r_pos, gain=r_vel, pan=ev.pan)

    return buf


# ---------------------------------------------------------------------------
# 4. Lock States & Scene Morphing (`LockState`, `morph_states`, `apply_state_morph`)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LockState:
    """Performance scene snapshot: per-track gains/mutes and master/bus FX knobs."""

    name: str
    track_gains: dict[str, float] = field(default_factory=dict)
    lpf_hz: float = 18000.0
    hpf_hz: float = 25.0
    reverb_wet: float = 0.0
    drive: float = 1.0
    delay_wet: float = 0.0
    speaker_mode: Optional[str] = None


def morph_states(
    state_a: LockState,
    state_b: LockState,
    total_samples: int,
    curve: str = "cosine",
) -> dict[str, Any]:
    """Generate sample-accurate scene morph envelopes between LockState A and B."""
    n = max(1, int(total_samples))
    u = np.linspace(0.0, 1.0, n, dtype=np.float64)
    if curve == "cosine":
        w = 0.5 * (1.0 - np.cos(np.pi * u))
    elif curve == "linear":
        w = u
    elif curve == "exp":
        w = u * u
    else:
        raise ValueError(f"Unknown morph curve {curve!r}; expected 'cosine', 'linear', or 'exp'")

    all_tracks = sorted(set(state_a.track_gains) | set(state_b.track_gains))
    track_curves: dict[str, np.ndarray] = {}
    for t_name in all_tracks:
        g0 = float(state_a.track_gains.get(t_name, 0.0))
        g1 = float(state_b.track_gains.get(t_name, 0.0))
        track_curves[t_name] = (g0 + (g1 - g0) * w).astype(np.float32)

    lp0 = max(40.0, float(state_a.lpf_hz))
    lp1 = max(40.0, float(state_b.lpf_hz))
    hp0 = max(20.0, float(state_a.hpf_hz))
    hp1 = max(20.0, float(state_b.hpf_hz))

    return {
        "weight": w.astype(np.float32),
        "track_gains": track_curves,
        "lpf_hz": (lp0 * np.power(lp1 / lp0, w)).astype(np.float32),
        "hpf_hz": (hp0 * np.power(hp1 / hp0, w)).astype(np.float32),
        "reverb_wet": (
            state_a.reverb_wet + (state_b.reverb_wet - state_a.reverb_wet) * w
        ).astype(np.float32),
        "drive": (state_a.drive + (state_b.drive - state_a.drive) * w).astype(np.float32),
        "delay_wet": (
            state_a.delay_wet + (state_b.delay_wet - state_a.delay_wet) * w
        ).astype(np.float32),
    }


def apply_state_morph(
    stems: dict[str, np.ndarray],
    state_a: LockState,
    state_b: LockState,
    start_sample: int,
    end_sample: int,
    *,
    curve: str = "cosine",
    bus_tracks: Optional[Sequence[str]] = None,
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    """Apply a LockState morph across [start_sample:end_sample] and return processed stereo mix."""
    s0 = max(0, int(start_sample))
    s1 = max(s0, int(end_sample))
    seg_len = s1 - s0
    if seg_len <= 0:
        return make_stereo_buffer(0)

    env = morph_states(state_a, state_b, seg_len, curve=curve)
    target_names = tuple(bus_tracks) if bus_tracks is not None else tuple(stems.keys())

    # 1) Apply per-track gain morph envelopes and sum selected tracks into the scene bus
    bus = make_stereo_buffer(seg_len)
    for name in target_names:
        if name not in stems:
            continue
        gain_env = env["track_gains"].get(name)
        if gain_env is None:
            continue
        seg = stems[name][s0:s1]
        n_copy = min(seg_len, seg.shape[0])
        if n_copy > 0:
            bus[:n_copy] += seg[:n_copy] * gain_env[:n_copy, np.newaxis]

    # 2) Optional speaker flavor morph (e.g. 'radio' -> full-spectrum clarity)
    if state_a.speaker_mode is not None and state_b.speaker_mode is None:
        flavored = effect_speaker_flavor(bus, mode=state_a.speaker_mode, sample_rate=sample_rate)
        w = env["weight"][:, np.newaxis]
        bus = (flavored * (np.float32(1.0) - w) + bus * w).astype(np.float32)
    elif state_a.speaker_mode is None and state_b.speaker_mode is not None:
        flavored = effect_speaker_flavor(bus, mode=state_b.speaker_mode, sample_rate=sample_rate)
        w = env["weight"][:, np.newaxis]
        bus = (bus * (np.float32(1.0) - w) + flavored * w).astype(np.float32)
    elif state_a.speaker_mode is not None and state_a.speaker_mode == state_b.speaker_mode:
        bus = effect_speaker_flavor(bus, mode=state_a.speaker_mode, sample_rate=sample_rate)

    # 3) Swept LPF, HPF, drive ramp & stereo reverb swell
    if min(state_a.lpf_hz, state_b.lpf_hz) < 17500.0:
        bus = lowpass_sweep(
            bus, start_hz=state_a.lpf_hz, end_hz=state_b.lpf_hz, order=3, sample_rate=sample_rate
        )
    if max(state_a.hpf_hz, state_b.hpf_hz) > 35.0:
        bus = highpass_sweep(bus, env["hpf_hz"], order=3, sample_rate=sample_rate)
    if max(state_a.drive, state_b.drive) > 1.02:
        bus = drive_ramp(bus, env["drive"], sample_rate=sample_rate)
    if max(state_a.reverb_wet, state_b.reverb_wet) > 0.01:
        bus = stereo_reverb_swell(
            bus, wet_curve=env["reverb_wet"], feedback=0.80, damp=0.42, sample_rate=sample_rate
        )

    return bus.astype(np.float32)


# ---------------------------------------------------------------------------
# 5. Chord/Scale Lock Engine (`ChordSpan`, `HarmonyTrack`)
# ---------------------------------------------------------------------------


def _to_pitch_class(tone: int | str) -> int:
    """Convert an integer pitch class / MIDI note or pitch name ('Ab', 'F4') into [0..11]."""
    if isinstance(tone, int):
        return tone % 12
    cleaned = tone.strip()
    if len(cleaned) >= 2 and cleaned[1] in ("#", "b"):
        key = cleaned[0].upper() + cleaned[1]
    else:
        key = cleaned[0].upper()
    if key in _PITCH_CLASS_MAP:
        return _PITCH_CLASS_MAP[key]
    return note_to_midi(cleaned) % 12


@dataclass(frozen=True)
class ChordSpan:
    """Active harmony span covering 1-based inclusive bars [start_bar, end_bar]."""

    start_bar: int
    end_bar: int
    name: str
    chord_tones: tuple[int, ...]
    scale_tones: tuple[int, ...]


class HarmonyTrack:
    """Bar-indexed chord & scale lock engine preventing clashing notes across boundaries."""

    def __init__(self, spans: Sequence[ChordSpan]) -> None:
        if not spans:
            raise ValueError("HarmonyTrack requires at least one ChordSpan")
        self.spans: tuple[ChordSpan, ...] = tuple(sorted(spans, key=lambda s: s.start_bar))

    @classmethod
    def from_progression(
        cls,
        bar_chords: Sequence[tuple[int, int, str, Sequence[int | str]]],
        scale_tones: Sequence[int | str],
    ) -> "HarmonyTrack":
        """Build a HarmonyTrack from (start_bar, end_bar, chord_name, chord_notes) tuples."""
        scale_pcs = tuple(sorted({_to_pitch_class(t) for t in scale_tones}))
        spans = [
            ChordSpan(
                start_bar=int(sb),
                end_bar=int(eb),
                name=str(name),
                chord_tones=tuple(sorted({_to_pitch_class(n) for n in notes})),
                scale_tones=scale_pcs,
            )
            for sb, eb, name, notes in bar_chords
        ]
        return cls(spans)

    def chord_at(self, bar: int) -> ChordSpan:
        """Return the ChordSpan active on a 1-based bar number."""
        b = int(bar)
        for span in self.spans:
            if span.start_bar <= b <= span.end_bar:
                return span
        return self.spans[0] if b < self.spans[0].start_bar else self.spans[-1]

    def snap_to_harmony(
        self,
        midi_note: int,
        bar: int,
        mode: str = "chord_or_scale",
    ) -> int:
        """Snap a MIDI note to the nearest valid chord or scale pitch for the active bar."""
        span = self.chord_at(bar)
        note = int(midi_note)
        pc = note % 12

        if mode == "chord":
            allowed = span.chord_tones
        elif mode == "scale":
            allowed = span.scale_tones
        elif mode == "chord_or_scale":
            if pc in span.chord_tones or pc in span.scale_tones:
                return note
            allowed = span.chord_tones if span.chord_tones else span.scale_tones
        else:
            raise ValueError(
                f"Unknown harmony snap mode {mode!r}; expected 'chord', 'scale', or 'chord_or_scale'"
            )

        if pc in allowed:
            return note

        # Search minimal semitone displacement (+/- 1..6) preferring chord tones on ties
        best_note = note
        best_dist = 99
        for delta in (1, -1, 2, -2, 3, -3, 4, -4, 5, -5, 6, -6):
            cand = note + delta
            if (cand % 12) in allowed:
                dist = abs(delta)
                if dist < best_dist:
                    best_dist = dist
                    best_note = cand
                    break
        return best_note

    def harmonize_interval(
        self,
        midi_note: int,
        bar: int,
        semitones: int = 7,
        mode: str = "chord_or_scale",
    ) -> int:
        """Transpose midi_note by semitones and snap cleanly to the active bar's harmony."""
        return self.snap_to_harmony(int(midi_note) + int(semitones), bar=bar, mode=mode)


__all__ = [
    "ChordSpan",
    "DEFAULT_VELOCITY_ACCENTS",
    "HarmonyTrack",
    "LockState",
    "StepEvent",
    "apply_state_morph",
    "effect_beat_repeat",
    "effect_speaker_flavor",
    "effect_tape_stop",
    "humanize_grid",
    "morph_states",
    "render_step_sequence",
]
