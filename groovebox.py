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
    lowpass_filter,
    lowpass_sweep,
    make_stereo_buffer,
    mix_into,
    parallel_drum_glue,
    soft_clip,
    stereo_reverb_swell,
    transient_shaper,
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
    """Single 16th-note groovebox trigger with probability, ratcheting, condition & pan."""

    step: int
    note_or_fn: Any
    velocity: float = 1.0
    prob: float = 1.0
    ratchet: int = 1
    pan: float = 0.0
    duration_steps: float = 1.0
    condition: Optional[str] = None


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


def render_step_sequence(  # pylint: disable=too-many-arguments,too-many-locals
    events: Sequence[StepEvent],
    samples_per_bar: int,
    bars: int = 1,
    steps_per_bar: int = 16,
    *,
    swing: float = 0.50,
    jitter_ms: float = 0.0,
    velocity_accents: Optional[Sequence[float]] = None,
    voice_fn: Optional[Callable[[Any, float, float], np.ndarray]] = None,
    fill_bars: Optional[Sequence[int]] = None,
    bar_offset: int = 0,
    seed: int = 1001,
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    """Render a sequence of StepEvents with conditions, probability, ratcheting & swing."""
    total_samples = max(0, int(samples_per_bar) * max(1, int(bars)))
    buf = make_stereo_buffer(total_samples)
    if not events or total_samples == 0:
        return buf

    rng = np.random.default_rng(seed)
    step_samples = max(1, samples_per_bar // steps_per_bar)
    fill_set = set(fill_bars) if fill_bars is not None else set()

    # Expand pattern events across all bars if events live within 1 bar; otherwise use absolute step
    max_step = max(ev.step for ev in events)
    pattern_bars = (max_step // steps_per_bar) + 1
    expanded: list[tuple[int, StepEvent]] = []
    for rep in range(0, bars, pattern_bars):
        for ev in events:
            abs_step = rep * steps_per_bar + ev.step
            if abs_step < bars * steps_per_bar:
                bar_idx = (abs_step // steps_per_bar) + int(bar_offset)
                if ev.condition is not None and not eval_step_condition(
                    ev.condition, bar_idx, is_fill=(bar_idx in fill_set)
                ):
                    continue
                expanded.append((abs_step, ev))

    if not expanded:
        return buf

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


# ---------------------------------------------------------------------------
# 6. Choke Groups / Mutual-Exclusion Voice Allocation (`render_choke_group`)
# ---------------------------------------------------------------------------


def render_choke_group(
    events: Sequence[tuple[int, np.ndarray, float] | tuple[int, np.ndarray, float, float]],
    total_samples: int,
    choke_fade_ms: float = 4.5,
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    """Render mutually exclusive choke-group hits with smooth anti-click crossfades.

    Each event is `(start_sample, audio_array, gain)` or `(start_sample, audio_array, gain, pan)`.
    Whenever a new hit triggers while a previous voice is still ringing, the previous voice is
    cleanly truncated with a smooth cosine ramp of `choke_fade_ms` (default 4.5 ms, 3-6 ms range).
    """
    n_tot = max(0, int(total_samples))
    buf = make_stereo_buffer(n_tot)
    if not events or n_tot == 0:
        return buf

    fade_ms = float(np.clip(choke_fade_ms, 1.0, 20.0))
    fade_n = max(2, int(round(fade_ms * 0.001 * float(sample_rate))))

    # Stable sort by integer start_sample so same-sample events keep caller order
    normalized: list[tuple[int, np.ndarray, float, float]] = []
    for ev in events:
        if len(ev) == 3:
            st, arr, gain = ev
            pan = 0.0
        elif len(ev) == 4:
            st, arr, gain, pan = ev
        else:
            raise ValueError(
                "Choke group event must be (start_sample, audio, gain[, pan])"
            )
        normalized.append((int(st), np.asarray(arr, dtype=np.float32), float(gain), float(pan)))
    normalized.sort(key=lambda item: item[0])

    num_events = len(normalized)
    for idx, (start_i, audio_i, gain_i, pan_i) in enumerate(normalized):
        voice_len = audio_i.shape[0]
        if voice_len == 0 or gain_i == 0.0 or start_i >= n_tot:
            continue

        if idx + 1 < num_events:
            next_start = normalized[idx + 1][0]
            if next_start <= start_i:
                # Immediately superseded by a simultaneous later event in the same choke group
                continue
            gap = next_start - start_i
            if gap < voice_len:
                cut_len = min(voice_len, gap + fade_n)
                trimmed = audio_i[:cut_len].copy()
                f_len = cut_len - gap
                if f_len >= 2:
                    ramp = (
                        0.5
                        * (1.0 + np.cos(np.linspace(0.0, np.pi, f_len, dtype=np.float32)))
                    )
                    if trimmed.ndim == 2:
                        trimmed[gap:cut_len] *= ramp[:, np.newaxis]
                    else:
                        trimmed[gap:cut_len] *= ramp
                elif f_len == 1:
                    trimmed[gap] = 0.0
                mix_into(buf, trimmed, start_i, gain=gain_i, pan=pan_i)
                continue

        mix_into(buf, audio_i, start_i, gain=gain_i, pan=pan_i)

    return buf


# ---------------------------------------------------------------------------
# 7. Velocity-Layered & Round-Robin Sample Kits (`VelocityRoundRobinVoice`)
# ---------------------------------------------------------------------------


def _pitch_shift_resample(audio: np.ndarray, cents: float) -> np.ndarray:
    """Resample mono or stereo audio by subtle micro-cents using linear interpolation."""
    arr = np.asarray(audio, dtype=np.float32)
    n = arr.shape[0]
    if n < 4 or abs(cents) < 1e-4:
        return arr.copy()

    rate = 2.0 ** (float(cents) / 1200.0)
    out_len = max(4, int(round(n / rate)))
    positions = np.linspace(0.0, float(n - 1), out_len, dtype=np.float64)
    src_idx = np.arange(n, dtype=np.float64)

    if arr.ndim == 1:
        shifted = np.interp(positions, src_idx, arr.astype(np.float64)).astype(np.float32)
    else:
        shifted = np.empty((out_len, arr.shape[1]), dtype=np.float32)
        for ch in range(arr.shape[1]):
            shifted[:, ch] = np.interp(
                positions, src_idx, arr[:, ch].astype(np.float64)
            ).astype(np.float32)
    return shifted


class VelocityRoundRobinVoice:  # pylint: disable=too-many-instance-attributes
    """Deterministic round-robin & velocity-layered sample/synth wrapper.

    Eliminates robotic 'machine-gun' repeats on fast hi-hat shuffles and ghost snares by
    cycling through subtle pitch micro-drift (+/- pitch_cents), velocity-coupled low-pass
    brightness (soft hits darker, hard hits brighter), and velocity-scaled transient snap.
    """

    def __init__(  # pylint: disable=too-many-arguments
        self,
        source: np.ndarray | Callable[..., np.ndarray],
        *,
        layers: int = 4,
        pitch_cents: float = 10.0,
        lpf_min_hz: float = 2400.0,
        lpf_max_hz: float = 16500.0,
        transient_snap: float = 0.25,
        scale_amplitude: bool = False,
        seed: int = 3001,
        sample_rate: int = SAMPLE_RATE,
    ) -> None:
        self.source = source
        self.layers = max(2, int(layers))
        self.pitch_cents = float(np.clip(pitch_cents, 0.0, 50.0))
        self.lpf_min_hz = max(120.0, float(lpf_min_hz))
        self.lpf_max_hz = max(self.lpf_min_hz + 200.0, float(lpf_max_hz))
        self.transient_snap = float(np.clip(transient_snap, 0.0, 1.0))
        self.scale_amplitude = bool(scale_amplitude)
        self.seed = int(seed)
        self.sample_rate = int(sample_rate)

        rng = np.random.default_rng(self.seed)
        # Spread round-robin cents evenly across [-pitch_cents, +pitch_cents] and shuffle
        spread = np.linspace(-self.pitch_cents, self.pitch_cents, self.layers, dtype=np.float64)
        jitter = rng.uniform(-0.18 * self.pitch_cents, 0.18 * self.pitch_cents, size=self.layers)
        cents_pool = np.clip(spread + jitter, -self.pitch_cents, self.pitch_cents)
        perm = rng.permutation(self.layers)
        self._slot_cents: tuple[float, ...] = tuple(float(cents_pool[i]) for i in perm)
        self._slot_gains: tuple[float, ...] = tuple(
            float(1.0 + rng.uniform(-0.035, 0.035)) for _ in range(self.layers)
        )
        self._counter: int = 0
        self._static_cache: dict[tuple[int, int, bool], np.ndarray] = {}

    def reset(self) -> None:
        """Reset round-robin cycle counter to slot 0."""
        self._counter = 0

    def _resolve_base(self, duration_s: Optional[float], velocity: float) -> np.ndarray:
        if isinstance(self.source, np.ndarray):
            return self.source
        if callable(self.source):
            if duration_s is not None:
                try:
                    return np.asarray(self.source(duration_s, velocity), dtype=np.float32)
                except TypeError:
                    pass
            try:
                return np.asarray(self.source(velocity), dtype=np.float32)
            except TypeError:
                return np.asarray(self.source(), dtype=np.float32)
        raise TypeError("VelocityRoundRobinVoice source must be an ndarray or callable")

    def hit(
        self,
        velocity: float = 1.0,
        duration_s: Optional[float] = None,
        *,
        scale_amplitude: Optional[bool] = None,
    ) -> np.ndarray:
        """Render the next round-robin hit shaped by velocity brightness & transient snap."""
        slot = self._counter % self.layers
        self._counter += 1

        vel = float(np.clip(velocity, 0.05, 1.35))
        apply_amp = self.scale_amplitude if scale_amplitude is None else bool(scale_amplitude)

        is_static = isinstance(self.source, np.ndarray)
        vel_bucket = int(round(vel * 40.0))
        cache_key = (slot, vel_bucket, apply_amp)
        if is_static and cache_key in self._static_cache:
            return self._static_cache[cache_key]

        base = self._resolve_base(duration_s, vel)
        if base.shape[0] == 0:
            return base.copy()

        # 1) Subtle round-robin pitch micro-drift (+/- pitch_cents)
        shifted = _pitch_shift_resample(base, self._slot_cents[slot])

        # 2) Velocity-coupled low-pass brightness (soft hits darker, hard hits bright)
        v_norm = float(np.clip((vel - 0.15) / 0.85, 0.0, 1.0))
        cutoff = self.lpf_min_hz * ((self.lpf_max_hz / self.lpf_min_hz) ** v_norm)
        if cutoff < float(self.sample_rate) * 0.44:
            shaped = lowpass_filter(shifted, cutoff_hz=cutoff, order=2, sample_rate=self.sample_rate)
        else:
            shaped = shifted

        # 3) Velocity-coupled transient snap (crisp on hard hits, gentle soft-stick on ghosts)
        n = shaped.shape[0]
        t = np.arange(n, dtype=np.float64) / float(self.sample_rate)
        if v_norm > 0.50 and self.transient_snap > 0.0:
            snap_amt = (v_norm - 0.50) * 2.0 * self.transient_snap
            env_mod = (1.0 + snap_amt * np.exp(-t / 0.0045)).astype(np.float32)
            shaped = shaped * (env_mod[:, np.newaxis] if shaped.ndim == 2 else env_mod)
            shaped = soft_clip(shaped, drive=1.0 + 0.18 * snap_amt)
        elif v_norm < 0.45:
            soft_att = 0.001 + (0.45 - v_norm) * 0.0045
            env_mod = np.minimum(1.0, t / soft_att).astype(np.float32)
            shaped = shaped * (env_mod[:, np.newaxis] if shaped.ndim == 2 else env_mod)

        gain_scale = self._slot_gains[slot] * (vel if apply_amp else 1.0)
        out = (shaped * np.float32(gain_scale)).astype(np.float32)
        if is_static:
            self._static_cache[cache_key] = out
        return out

    def __call__(
        self,
        duration_s: Optional[float] = None,
        velocity: float = 1.0,
    ) -> np.ndarray:
        """StepEvent-compatible callable signature `(duration_s, velocity) -> np.ndarray`."""
        return self.hit(velocity=velocity, duration_s=duration_s)


# ---------------------------------------------------------------------------
# 8. Euclidean Rhythm & Polyrhythmic Generator (`euclidean_pattern`)
# ---------------------------------------------------------------------------


def _bjorklund_bits(pulses: int, steps: int) -> list[int]:
    """Compute a maximally-even binary pulse pattern via Bjorklund's algorithm."""
    if steps <= 0 or pulses <= 0:
        return [0] * max(0, steps)
    if pulses >= steps:
        return [1] * steps

    groups: list[list[int]] = [[1] for _ in range(pulses)]
    remainder: list[list[int]] = [[0] for _ in range(steps - pulses)]

    while len(remainder) > 1:
        pair_count = min(len(groups), len(remainder))
        new_groups = [groups[i] + remainder[i] for i in range(pair_count)]
        new_rem = groups[pair_count:] + remainder[pair_count:]
        groups = new_groups
        remainder = new_rem

    flat: list[int] = []
    for chunk in groups + remainder:
        flat.extend(chunk)
    return flat


def euclidean_pattern(  # pylint: disable=too-many-arguments
    pulses: int,
    steps: int = 16,
    rotation: int = 0,
    *,
    note_or_fn: Any = None,
    velocity: float = 1.0,
    accent_first: float = 1.0,
    prob: float = 1.0,
    ratchet: int = 1,
    pan: float = 0.0,
    duration_steps: float = 1.0,
    condition: Optional[str] = None,
) -> list[int] | list[StepEvent]:
    """Generate Bjorklund Euclidean step indices or StepEvent lists for polyrhythms.

    Examples: `euclidean_pattern(3, 8)` -> `[0, 3, 6]`, `euclidean_pattern(5, 16)` ->
    `[0, 3, 6, 9, 12]`, `euclidean_pattern(7, 16)` -> `[0, 3, 5, 7, 10, 12, 14]`.
    """
    n_steps = max(0, int(steps))
    n_pulses = max(0, min(n_steps, int(pulses)))
    if n_steps == 0 or n_pulses == 0:
        return []

    bits = _bjorklund_bits(n_pulses, n_steps)
    rot = int(rotation) % n_steps
    indices = sorted((idx + rot) % n_steps for idx, b in enumerate(bits) if b == 1)

    if note_or_fn is None:
        return indices

    return [
        StepEvent(
            step=st,
            note_or_fn=note_or_fn,
            velocity=float(velocity * (accent_first if i == 0 else 1.0)),
            prob=prob,
            ratchet=ratchet,
            pan=pan,
            duration_steps=duration_steps,
            condition=condition,
        )
        for i, st in enumerate(indices)
    ]


# ---------------------------------------------------------------------------
# 9. Conditional Triggers & Pattern Mutation Engine (`eval_step_condition`, `PatternMutator`)
# ---------------------------------------------------------------------------


def eval_step_condition(
    condition: Optional[str],
    bar_index: int,
    is_fill: bool = False,
) -> bool:
    """Evaluate Elektron/Maschine-style bar trigger conditions on a 0-based bar_index.

    Supported conditions:
    - `None`, `""`, `"always"`: always True
    - `"fill"` / `"not_fill"` / `"!fill"`: fill-bar gating
    - `"A:B"` (1 <= A <= B, e.g. `"1:2"`, `"2:2"`, `"4:4"`): True when `(bar_index % B) == A - 1`
    - `"!A:B"`: negated cycle condition
    """
    if condition is None:
        return True
    cond = condition.strip().lower()
    if cond in ("", "always"):
        return True
    if cond == "fill":
        return bool(is_fill)
    if cond in ("not_fill", "!fill"):
        return not bool(is_fill)

    negated = cond.startswith("!")
    body = cond[1:] if negated else cond
    if ":" in body:
        parts = body.split(":")
        if len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit():
            a_val = int(parts[0])
            b_val = int(parts[1])
            if 1 <= a_val <= b_val:
                matched = (int(bar_index) % b_val) == (a_val - 1)
                return (not matched) if negated else matched

    raise ValueError(
        f"Invalid step condition {condition!r}; expected 'A:B', '!A:B', 'fill', or 'not_fill'"
    )


class PatternMutator:
    """Deterministic motif mutation engine turning 1-2 bar riffs into evolving phrases."""

    def __init__(
        self,
        *,
        steps_per_bar: int = 16,
        harmony: Optional[HarmonyTrack] = None,
        seed: int = 4001,
    ) -> None:
        self.steps_per_bar = max(1, int(steps_per_bar))
        self.harmony = harmony
        self.seed = int(seed)

    def _infer_pattern_steps(
        self,
        events: Sequence[StepEvent],
        pattern_steps: Optional[int],
    ) -> int:
        if pattern_steps is not None:
            return max(self.steps_per_bar, int(pattern_steps))
        if not events:
            return self.steps_per_bar
        max_st = max(ev.step for ev in events)
        bars = (max_st // self.steps_per_bar) + 1
        return bars * self.steps_per_bar

    def invert_tail(
        self,
        events: Sequence[StepEvent],
        *,
        tail_steps: int = 4,
        pattern_steps: Optional[int] = None,
        bar_number: Optional[int] = None,
    ) -> list[StepEvent]:
        """Invert melodic contour and mirror rhythm in the final `tail_steps` of a pattern."""
        if not events:
            return []
        total_st = self._infer_pattern_steps(events, pattern_steps)
        t_len = max(2, min(total_st, int(tail_steps)))
        tail_start = total_st - t_len

        midi_notes = [ev.note_or_fn for ev in events if isinstance(ev.note_or_fn, int)]
        pivot = int(round(float(np.median(midi_notes)))) if midi_notes else None

        mutated: list[StepEvent] = []
        for ev in events:
            if ev.step < tail_start:
                mutated.append(ev)
                continue

            offset = ev.step - tail_start
            mirrored_step = tail_start + (t_len - 1 - offset)
            payload = ev.note_or_fn
            new_ratchet = ev.ratchet
            new_vel = ev.velocity

            if isinstance(payload, int) and pivot is not None:
                inv_note = int(np.clip(2 * pivot - payload, 24, 96))
                if self.harmony is not None and bar_number is not None:
                    inv_note = self.harmony.snap_to_harmony(
                        inv_note, bar=bar_number, mode="chord_or_scale"
                    )
                payload = inv_note
            else:
                # For percussion tails, lift energy & add crisp turnaround ratchet on last 2 steps
                new_vel = min(1.12, ev.velocity * 1.08)
                if mirrored_step >= total_st - 2 and ev.ratchet == 1:
                    new_ratchet = 2

            mutated.append(
                StepEvent(
                    step=mirrored_step,
                    note_or_fn=payload,
                    velocity=new_vel,
                    prob=ev.prob,
                    ratchet=new_ratchet,
                    pan=ev.pan,
                    duration_steps=ev.duration_steps,
                    condition=ev.condition,
                )
            )

        mutated.sort(key=lambda e: e.step)
        return mutated

    def octave_scatter(
        self,
        events: Sequence[StepEvent],
        *,
        prob: float = 0.45,
        shifts: Sequence[int] = (-12, 12),
        bar_number: Optional[int] = None,
        rng: Optional[np.random.Generator] = None,
    ) -> list[StepEvent]:
        """Deterministically scatter MIDI pitches by octaves (or pan/accents for perc)."""
        if not events:
            return []
        gen = rng if rng is not None else np.random.default_rng(self.seed + 17)
        shift_pool = tuple(int(s) for s in shifts) or (12,)
        p = float(np.clip(prob, 0.0, 1.0))

        mutated: list[StepEvent] = []
        for ev in events:
            if float(gen.random()) > p:
                mutated.append(ev)
                continue

            payload = ev.note_or_fn
            new_pan = ev.pan
            new_vel = ev.velocity
            if isinstance(payload, int):
                delta = shift_pool[int(gen.integers(0, len(shift_pool)))]
                cand = int(np.clip(payload + delta, 24, 96))
                if self.harmony is not None and bar_number is not None:
                    cand = self.harmony.snap_to_harmony(
                        cand, bar=bar_number, mode="chord_or_scale"
                    )
                payload = cand
            else:
                new_pan = float(np.clip(ev.pan + float(gen.uniform(-0.22, 0.22)), -0.85, 0.85))
                new_vel = float(np.clip(ev.velocity * float(gen.uniform(0.86, 1.12)), 0.2, 1.15))

            mutated.append(
                StepEvent(
                    step=ev.step,
                    note_or_fn=payload,
                    velocity=new_vel,
                    prob=ev.prob,
                    ratchet=ev.ratchet,
                    pan=new_pan,
                    duration_steps=ev.duration_steps,
                    condition=ev.condition,
                )
            )
        return mutated

    def syncopate_shift(
        self,
        events: Sequence[StepEvent],
        *,
        shift_steps: int = -1,
        min_step: int = 2,
        pattern_steps: Optional[int] = None,
    ) -> list[StepEvent]:
        """Anticipate or delay off-downbeat hits to introduce syncopated drive."""
        if not events or shift_steps == 0:
            return list(events)
        total_st = self._infer_pattern_steps(events, pattern_steps)
        occupied: set[int] = set()
        mutated: list[StepEvent] = []

        for ev in events:
            step_in_bar = ev.step % self.steps_per_bar
            if step_in_bar >= min_step:
                cand = int(np.clip(ev.step + int(shift_steps), 0, total_st - 1))
                new_step = cand if cand not in occupied else ev.step
            else:
                new_step = ev.step
            occupied.add(new_step)
            mutated.append(
                StepEvent(
                    step=new_step,
                    note_or_fn=ev.note_or_fn,
                    velocity=ev.velocity,
                    prob=ev.prob,
                    ratchet=ev.ratchet,
                    pan=ev.pan,
                    duration_steps=ev.duration_steps,
                    condition=ev.condition,
                )
            )

        mutated.sort(key=lambda e: e.step)
        return mutated

    def evolve_pattern(  # pylint: disable=too-many-arguments,too-many-locals
        self,
        base_events: Sequence[StepEvent],
        total_bars: int,
        *,
        fill_every: int = 4,
        mutations: Sequence[str] = ("syncopate_shift", "invert_tail"),
        turnaround_bars: Optional[Sequence[int]] = None,
        start_bar_global: int = 1,
    ) -> list[StepEvent]:
        """Expand a 1-2 bar riff across `total_bars` with conditional fills & mutations."""
        if not base_events or total_bars <= 0:
            return []

        rng = np.random.default_rng(self.seed)
        max_step = max(ev.step for ev in base_events)
        pattern_bars = (max_step // self.steps_per_bar) + 1
        pattern_steps = pattern_bars * self.steps_per_bar
        turnaround_set = set(turnaround_bars) if turnaround_bars is not None else set()
        f_every = max(1, int(fill_every))

        expanded: list[StepEvent] = []
        for rep_start in range(0, int(total_bars), pattern_bars):
            rep_end_bar = min(int(total_bars) - 1, rep_start + pattern_bars - 1)
            cycle_has_fill = any(
                (((b + 1) % f_every == 0) or (b in turnaround_set))
                for b in range(rep_start, rep_end_bar + 1)
            )

            # 1) Filter base events by Elektron/Maschine bar conditions
            active_chunk: list[StepEvent] = []
            for ev in base_events:
                abs_bar = rep_start + (ev.step // self.steps_per_bar)
                if abs_bar >= total_bars:
                    continue
                is_bar_fill = ((abs_bar + 1) % f_every == 0) or (abs_bar in turnaround_set)
                if eval_step_condition(ev.condition, abs_bar, is_fill=is_bar_fill):
                    active_chunk.append(ev)

            # 2) Apply deterministic motif mutations on turnaround cycles (e.g., 4th/8th bar)
            if cycle_has_fill and active_chunk:
                global_bar = int(start_bar_global) + rep_end_bar
                for mut_name in mutations:
                    if mut_name == "invert_tail":
                        active_chunk = self.invert_tail(
                            active_chunk,
                            tail_steps=min(6, self.steps_per_bar // 2),
                            pattern_steps=pattern_steps,
                            bar_number=global_bar,
                        )
                    elif mut_name == "octave_scatter":
                        active_chunk = self.octave_scatter(
                            active_chunk,
                            prob=0.45,
                            bar_number=global_bar,
                            rng=rng,
                        )
                    elif mut_name == "syncopate_shift":
                        active_chunk = self.syncopate_shift(
                            active_chunk,
                            shift_steps=-1,
                            min_step=2,
                            pattern_steps=pattern_steps,
                        )
                    else:
                        raise ValueError(
                            f"Unknown mutation {mut_name!r}; expected "
                            "'invert_tail', 'octave_scatter', or 'syncopate_shift'"
                        )

            # 3) Offset into absolute song steps and clear condition (already evaluated)
            base_step_offset = rep_start * self.steps_per_bar
            for ev in active_chunk:
                abs_step = base_step_offset + ev.step
                if abs_step < total_bars * self.steps_per_bar:
                    expanded.append(
                        StepEvent(
                            step=abs_step,
                            note_or_fn=ev.note_or_fn,
                            velocity=ev.velocity,
                            prob=ev.prob,
                            ratchet=ev.ratchet,
                            pan=ev.pan,
                            duration_steps=ev.duration_steps,
                            condition=None,
                        )
                    )

        expanded.sort(key=lambda e: e.step)
        return expanded


__all__ = [
    "ChordSpan",
    "DEFAULT_VELOCITY_ACCENTS",
    "HarmonyTrack",
    "LockState",
    "PatternMutator",
    "StepEvent",
    "VelocityRoundRobinVoice",
    "apply_state_morph",
    "effect_beat_repeat",
    "effect_speaker_flavor",
    "effect_tape_stop",
    "euclidean_pattern",
    "eval_step_condition",
    "humanize_grid",
    "morph_states",
    "parallel_drum_glue",
    "render_choke_group",
    "render_step_sequence",
    "transient_shaper",
]
