# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright 2026 Dustin Massop
"""Hardware-style groovebox engine: probability/ratchets, swing, Perform FX, scenes & harmony."""
# pylint: disable=too-many-lines

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Callable, Optional, Sequence

import numpy as np

from config import SAMPLE_RATE, midi_to_freq, note_to_freq, note_to_midi
from synth import (
    FormantGrainMutator,
    GranularMicroDelay,
    acoustic_drum_kit_mix,
    adsr_envelope,
    amp_cab_sim,
    bandpass_filter,
    biquad_bandpass,
    bitcrush,
    compute_sidechain_envelope,
    dj_varispeed_render,
    drive_ramp,
    effect_beat_repeat,
    effect_reverse_swell,
    effect_speaker_flavor,
    effect_tape_stop,
    formant_filter_morph,
    highpass_filter,
    highpass_sweep,
    lowpass_filter,
    lowpass_sweep,
    make_stereo_buffer,
    mix_into,
    morphing_synth_voice,
    multiband_split,
    parallel_drum_glue,
    resample_pitch_time_compress,
    resonant_lowpass,
    slice_and_reverse,
    soft_clip,
    stereo_chorus_phaser,
    stereo_reverb_swell,
    stereo_width_sculpt,
    synth_atabaque_tom,
    synth_baile_vocal_chop,
    synth_cello_legato,
    synth_clarinet_chalumeau,
    synth_close_guitar_note,
    synth_cuica_perc,
    synth_didgeridoo_drone,
    synth_fm_bass,
    synth_guitar_finger_slide,
    synth_kalimba_tine,
    synth_metal_guitar,
    synth_nes_triangle_bass,
    synth_oboe,
    synth_opl_fm_bell,
    synth_pancadao_snare,
    synth_pulse_duty_lead,
    synth_supersaw_pad,
    synth_tracker_orch_hit,
    synth_upright_piano,
    synth_vocal_pad_choir,
    synth_wood_xylophone,
    to_stereo,
    trance_gate_chopper,
    transient_shaper,
    voice_mutation_filter,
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


# ---------------------------------------------------------------------------
# 10. Tempo-Synced LFO & Modulation Matrix (`sync_lfo`)
# ---------------------------------------------------------------------------

_MUSICAL_RATE_CYCLES_PER_BAR: dict[str, float] = {
    "2/1": 0.5,
    "1/1": 1.0,
    "1/2": 2.0,
    "1/2.": 4.0 / 3.0,
    "1/2T": 3.0,
    "1/4": 4.0,
    "1/4.": 8.0 / 3.0,
    "1/4T": 6.0,
    "1/8": 8.0,
    "1/8.": 16.0 / 3.0,
    "1/8T": 12.0,
    "1/16": 16.0,
    "1/16.": 32.0 / 3.0,
    "1/16T": 24.0,
    "1/32": 32.0,
    "1/32T": 48.0,
}


def _parse_musical_rate(rate: str | float | int) -> float:
    """Convert a musical division ('1/4', '1/8T', '1/16', ...) to cycles per 4/4 bar."""
    if isinstance(rate, (int, float)):
        val = float(rate)
        if val <= 0.0:
            raise ValueError(f"Numeric LFO rate must be positive, got {rate!r}")
        return val
    key = str(rate).strip().upper()
    if key in _MUSICAL_RATE_CYCLES_PER_BAR:
        return _MUSICAL_RATE_CYCLES_PER_BAR[key]
    valid = ", ".join(sorted(_MUSICAL_RATE_CYCLES_PER_BAR))
    raise ValueError(f"Unknown musical rate {rate!r}; supported rates: {valid}")


def sync_lfo(  # pylint: disable=too-many-arguments,too-many-locals
    total_samples: int,
    samples_per_bar: int,
    rate_schedule: str | Sequence[tuple[float, str]] | Sequence[tuple[float, float, str]] = "1/8",
    *,
    shape: str = "sine",
    bipolar: bool = False,
    phase_offset: float = 0.0,
    seed: int = 5001,
) -> np.ndarray:
    """Generate a sample-accurate, phase-continuous tempo-synced LFO modulation curve.

    Parameters
    ----------
    total_samples:
        Exact output array length in samples.
    samples_per_bar:
        Exact integer sample length of one 4/4 bar.
    rate_schedule:
        Either a single musical rate string (e.g. ``"1/8T"``), a sequence of
        ``(start_bar, rate_str)`` 0-based bar-boundary switches (fractional bars allowed,
        e.g. ``0.5`` = beat 3), or ``(start_bar, end_bar, rate_str)`` spans.
    shape:
        One of ``"sine"``, ``"triangle"``, ``"saw_down"``, or ``"sample_and_hold"``.
    bipolar:
        If ``False`` (default), returns values in ``[0.0, 1.0]``; if ``True``, ``[-1.0, 1.0]``.
    phase_offset:
        Initial LFO cycle phase offset in ``[0.0, 1.0)`` (e.g. ``-0.25`` starts sine at 0).
    """
    n = max(0, int(total_samples))
    if n == 0:
        return np.zeros(0, dtype=np.float32)

    spb = max(1, int(samples_per_bar))
    cycles_per_bar = np.empty(n, dtype=np.float64)

    if isinstance(rate_schedule, (str, int, float)):
        cycles_per_bar.fill(_parse_musical_rate(rate_schedule))
    else:
        entries = list(rate_schedule)
        if not entries:
            cycles_per_bar.fill(_parse_musical_rate("1/8"))
        elif len(entries[0]) == 2:
            sorted_pairs = sorted(
                ((float(bar_pos), _parse_musical_rate(r_val)) for bar_pos, r_val in entries),
                key=lambda item: item[0],
            )
            cycles_per_bar.fill(sorted_pairs[0][1])
            for idx, (bar_pos, rate_cpb) in enumerate(sorted_pairs):
                s0 = max(0, min(n, int(round(bar_pos * spb))))
                if idx + 1 < len(sorted_pairs):
                    s1 = max(s0, min(n, int(round(sorted_pairs[idx + 1][0] * spb))))
                else:
                    s1 = n
                if s1 > s0:
                    cycles_per_bar[s0:s1] = rate_cpb
        elif len(entries[0]) == 3:
            first_rate = _parse_musical_rate(entries[0][2])
            cycles_per_bar.fill(first_rate)
            for start_b, end_b, r_val in entries:
                s0 = max(0, min(n, int(round(float(start_b) * spb))))
                s1 = max(s0, min(n, int(round(float(end_b) * spb))))
                if s1 > s0:
                    cycles_per_bar[s0:s1] = _parse_musical_rate(r_val)
        else:
            raise ValueError(
                "rate_schedule entries must be (start_bar, rate) or (start_bar, end_bar, rate)"
            )

    # Exact phase integration: guaranteed phase-continuous across rate switches & locked to BPM
    inst_inc = cycles_per_bar / float(spb)
    phase = float(phase_offset) + np.cumsum(inst_inc) - inst_inc[0]
    frac = np.mod(phase, 1.0)

    sh = shape.strip().lower()
    if sh == "sine":
        uni = 0.5 * (1.0 + np.sin(2.0 * np.pi * phase))
    elif sh == "triangle":
        uni = 1.0 - 2.0 * np.abs(frac - 0.5)
    elif sh == "saw_down":
        uni = 1.0 - frac
    elif sh == "sample_and_hold":
        step_idx = np.floor(phase).astype(np.int64)
        min_idx = int(step_idx.min())
        max_idx = int(step_idx.max())
        rng = np.random.default_rng(int(seed))
        held_vals = rng.uniform(0.0, 1.0, size=(max_idx - min_idx + 1))
        uni = held_vals[step_idx - min_idx]
    else:
        raise ValueError(
            f"Unknown LFO shape {shape!r}; expected 'sine', 'triangle', 'saw_down', or 'sample_and_hold'"
        )

    if bipolar:
        out = np.clip(2.0 * uni - 1.0, -1.0, 1.0)
    else:
        out = np.clip(uni, 0.0, 1.0)
    return out.astype(np.float32)


# ---------------------------------------------------------------------------
# 11. MPC Note Repeat Rate-Ramp Engine (`render_note_repeat`)
# ---------------------------------------------------------------------------


def _eval_velocity_curve(
    u: np.ndarray,
    velocity_curve: str | float | Callable[[np.ndarray], np.ndarray],
) -> np.ndarray:
    """Evaluate a normalized velocity swell curve over u in [0, 1]."""
    if callable(velocity_curve):
        return np.clip(np.asarray(velocity_curve(u), dtype=np.float64), 0.0, 1.0)
    if isinstance(velocity_curve, (int, float)):
        return np.power(u, max(0.1, float(velocity_curve)))
    mode = str(velocity_curve).strip().lower()
    if mode == "linear":
        return u
    if mode == "exp":
        return np.power(u, 1.8)
    if mode == "cosine":
        return 0.5 * (1.0 - np.cos(np.pi * u))
    if mode == "log":
        return np.sqrt(u)
    raise ValueError(
        f"Unknown velocity_curve {velocity_curve!r}; expected 'linear', 'exp', 'cosine', 'log', "
        "a numeric exponent, or a callable"
    )


def render_note_repeat(  # pylint: disable=too-many-arguments,too-many-locals
    source: Any,
    samples_per_bar: int,
    rate_stages: Sequence[tuple[float, str]] = (
        (4.0, "1/4"),
        (4.0, "1/8"),
        (4.0, "1/8T"),
        (2.0, "1/16"),
        (2.0, "1/32"),
    ),
    *,
    velocity_start: float = 0.48,
    velocity_end: float = 1.0,
    velocity_curve: str | float | Callable[[np.ndarray], np.ndarray] = "exp",
    pan: float = 0.0,
    pan_spread: float = 0.0,
    fade_in_ms: float = 1.2,
    fade_out_ms: float = 2.5,
    voice_fn: Optional[Callable[[Any, float, float], np.ndarray]] = None,
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    """Render accelerating or decelerating MPC note-repeat bursts across multi-beat spans.

    Parameters
    ----------
    source:
        Audio ndarray, callable / ``VelocityRoundRobinVoice``, or note paired with ``voice_fn``.
    samples_per_bar:
        Exact integer sample length of one 4/4 bar.
    rate_stages:
        Ordered sequence of ``(span_beats, rate_str)`` tuples, e.g.
        ``[(4.0, "1/4"), (4.0, "1/8"), (4.0, "1/8T"), (2.0, "1/16"), (2.0, "1/32")]``.
    velocity_start / velocity_end / velocity_curve:
        Velocity swell endpoints and curve shape (``"exp"``, ``"linear"``, ``"cosine"``,
        ``"log"``, numeric exponent, or callable).
    """
    stages = [(max(0.0, float(beats)), str(rate)) for beats, rate in rate_stages if float(beats) > 0.0]
    total_beats = sum(beats for beats, _ in stages)
    spb = max(1, int(samples_per_bar))
    total_samples = int(round(total_beats * spb / 4.0))
    buf = make_stereo_buffer(total_samples)
    if not stages or total_samples == 0:
        return buf

    # Collect exact integer trigger positions and inter-hit spans across all stages
    triggers: list[tuple[int, int]] = []
    cur_beat = 0.0
    for stage_beats, rate_str in stages:
        cpb = _parse_musical_rate(rate_str)
        hits_per_beat = cpb / 4.0
        n_hits = max(1, int(round(stage_beats * hits_per_beat)))
        hit_span = max(8, int(round(spb / cpb)))
        for k in range(n_hits):
            beat_pos = cur_beat + (k / hits_per_beat)
            if beat_pos >= cur_beat + stage_beats - 1e-6:
                break
            pos = int(round(beat_pos * spb / 4.0))
            if pos < total_samples:
                triggers.append((pos, hit_span))
        cur_beat += stage_beats

    if not triggers:
        return buf

    norm_pos = np.array([pos / max(1.0, float(total_samples)) for pos, _ in triggers], dtype=np.float64)
    curve_w = _eval_velocity_curve(norm_pos, velocity_curve)
    spread = float(np.clip(pan_spread, -1.0, 1.0))

    for hit_idx, ((pos, hit_span), w_val) in enumerate(zip(triggers, curve_w)):
        vel = float(velocity_start + (velocity_end - velocity_start) * w_val)
        dur_s = hit_span / float(sample_rate)
        raw_hit = _resolve_event_audio(source, dur_s, vel, voice_fn=voice_fn)
        max_len = min(raw_hit.shape[0], max(hit_span, int(hit_span * 1.15)))
        clipped_hit = raw_hit[:max_len]
        clean_hit = _apply_micro_fades(
            clipped_hit,
            fade_in_ms=fade_in_ms,
            fade_out_ms=fade_out_ms,
            sample_rate=sample_rate,
        )
        hit_pan = float(np.clip(pan + (spread if (hit_idx % 2 == 1) else -spread), -1.0, 1.0))
        mix_into(buf, clean_hit, pos, gain=vel, pan=hit_pan)

    return buf


# ---------------------------------------------------------------------------
# 12. Call-and-Response Phrase Alternator (`PhraseSlot`, `CallResponseSequencer`)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PhraseSlot:
    """Single non-overlapping call, response, or rest window in exact integer samples."""

    role: str
    start_beat: float
    end_beat: float
    start_sample: int
    end_sample: int
    cycle_index: int


class CallResponseSequencer:  # pylint: disable=too-many-instance-attributes
    """Schedules non-overlapping A/B phrase alternation: Voice A call -> rest -> Voice B answer."""

    def __init__(  # pylint: disable=too-many-arguments
        self,
        samples_per_bar: int,
        *,
        call_beats: float = 3.5,
        rest_after_call_beats: float = 0.5,
        response_beats: float = 3.5,
        rest_after_response_beats: float = 0.5,
        beats_per_bar: int = 4,
        crossfade_ms: float = 4.0,
        sample_rate: int = SAMPLE_RATE,
    ) -> None:
        if call_beats <= 0.0 or response_beats <= 0.0:
            raise ValueError("call_beats and response_beats must be strictly positive")
        if rest_after_call_beats < 0.0 or rest_after_response_beats < 0.0:
            raise ValueError("rest durations must be non-negative")

        self.samples_per_bar = max(1, int(samples_per_bar))
        self.call_beats = float(call_beats)
        self.rest_after_call_beats = float(rest_after_call_beats)
        self.response_beats = float(response_beats)
        self.rest_after_response_beats = float(rest_after_response_beats)
        self.beats_per_bar = max(1, int(beats_per_bar))
        self.crossfade_ms = float(np.clip(crossfade_ms, 0.5, 30.0))
        self.sample_rate = int(sample_rate)

    @property
    def cycle_beats(self) -> float:
        """Total duration in beats of one full call + rest + response + rest cycle."""
        return (
            self.call_beats
            + self.rest_after_call_beats
            + self.response_beats
            + self.rest_after_response_beats
        )

    def _beat_to_sample(self, beat: float, total_samples: int) -> int:
        raw = int(round((beat / float(self.beats_per_bar)) * self.samples_per_bar))
        return max(0, min(total_samples, raw))

    def build_schedule(self, bars: int) -> list[PhraseSlot]:
        """Build exact non-overlapping call, response & rest slots spanning `bars`."""
        n_bars = max(0, int(bars))
        total_samples = n_bars * self.samples_per_bar
        total_beats = float(n_bars * self.beats_per_bar)
        if total_samples == 0:
            return []

        slots: list[PhraseSlot] = []
        pattern = (
            ("call", self.call_beats),
            ("rest", self.rest_after_call_beats),
            ("response", self.response_beats),
            ("rest", self.rest_after_response_beats),
        )
        cur_beat = 0.0
        cycle_idx = 0
        while cur_beat < total_beats - 1e-6:
            for role, span in pattern:
                if span <= 0.0 or cur_beat >= total_beats - 1e-6:
                    continue
                end_beat = min(total_beats, cur_beat + span)
                s0 = self._beat_to_sample(cur_beat, total_samples)
                s1 = self._beat_to_sample(end_beat, total_samples)
                if s1 > s0:
                    slots.append(
                        PhraseSlot(
                            role=role,
                            start_beat=cur_beat,
                            end_beat=end_beat,
                            start_sample=s0,
                            end_sample=s1,
                            cycle_index=cycle_idx,
                        )
                    )
                cur_beat = end_beat
            cycle_idx += 1
        return slots

    def build_masks(self, bars: int) -> tuple[np.ndarray, np.ndarray]:
        """Return strictly non-overlapping (mask_a, mask_b) float32 gate envelopes."""
        total_samples = max(0, int(bars)) * self.samples_per_bar
        mask_a = np.zeros(total_samples, dtype=np.float32)
        mask_b = np.zeros(total_samples, dtype=np.float32)
        if total_samples == 0:
            return mask_a, mask_b

        xf_target = max(2, int(round(self.crossfade_ms * 0.001 * float(self.sample_rate))))
        for slot in self.build_schedule(bars):
            if slot.role not in ("call", "response"):
                continue
            seg_len = slot.end_sample - slot.start_sample
            if seg_len <= 0:
                continue
            env = np.ones(seg_len, dtype=np.float32)
            xf = min(seg_len // 3, xf_target)
            if xf >= 2:
                edge = (0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, xf, dtype=np.float32))))
                env[:xf] = edge
                env[-xf:] = edge[::-1]
            target = mask_a if slot.role == "call" else mask_b
            target[slot.start_sample : slot.end_sample] = env

        return mask_a, mask_b

    def render_alternation(
        self,
        voice_a: np.ndarray | Callable[..., np.ndarray],
        voice_b: np.ndarray | Callable[..., np.ndarray],
        bars: int,
        *,
        voice_a_gain: float = 1.0,
        voice_b_gain: float = 1.0,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Render strictly non-overlapping (stem_a, stem_b, combined) stereo buffers."""
        total_samples = max(0, int(bars)) * self.samples_per_bar
        stem_a = make_stereo_buffer(total_samples)
        stem_b = make_stereo_buffer(total_samples)
        if total_samples == 0:
            return stem_a, stem_b, make_stereo_buffer(0)

        mask_a, mask_b = self.build_masks(bars)
        slots = self.build_schedule(bars)

        def _fill_stem(
            voice: np.ndarray | Callable[..., np.ndarray],
            role: str,
            mask: np.ndarray,
            gain: float,
            dest: np.ndarray,
        ) -> None:
            if isinstance(voice, np.ndarray):
                arr = np.asarray(voice, dtype=np.float32)
                n_copy = min(total_samples, arr.shape[0])
                if n_copy <= 0:
                    return
                if arr.ndim == 1:
                    gated = arr[:n_copy] * mask[:n_copy] * np.float32(gain)
                    dest[:n_copy, 0] += gated
                    dest[:n_copy, 1] += gated
                else:
                    dest[:n_copy] += arr[:n_copy] * mask[:n_copy, np.newaxis] * np.float32(gain)
                return

            if not callable(voice):
                raise TypeError("Voice must be a NumPy array or callable")

            for slot in slots:
                if slot.role != role:
                    continue
                seg_len = slot.end_sample - slot.start_sample
                try:
                    raw = np.asarray(voice(slot), dtype=np.float32)
                except TypeError:
                    raw = np.asarray(voice(seg_len, slot.cycle_index), dtype=np.float32)
                n_copy = min(seg_len, raw.shape[0])
                if n_copy <= 0:
                    continue
                sub_mask = mask[slot.start_sample : slot.start_sample + n_copy]
                if raw.ndim == 1:
                    gated = raw[:n_copy] * sub_mask * np.float32(gain)
                    dest[slot.start_sample : slot.start_sample + n_copy, 0] += gated
                    dest[slot.start_sample : slot.start_sample + n_copy, 1] += gated
                else:
                    dest[slot.start_sample : slot.start_sample + n_copy] += (
                        raw[:n_copy] * sub_mask[:, np.newaxis] * np.float32(gain)
                    )

        _fill_stem(voice_a, "call", mask_a, voice_a_gain, stem_a)
        _fill_stem(voice_b, "response", mask_b, voice_b_gain, stem_b)
        combined = (stem_a + stem_b).astype(np.float32)
        return stem_a, stem_b, combined


# ---------------------------------------------------------------------------
# 13. Keyswitch-Driven Articulation Voice (`ArticulationVoice`)
# ---------------------------------------------------------------------------


def _resolve_pitch_hz(note_or_freq: Any) -> float:
    """Resolve a note string ('C2'), MIDI int (36), or Hz float into frequency in Hz."""
    if isinstance(note_or_freq, str):
        return note_to_freq(note_or_freq)
    if isinstance(note_or_freq, (int, np.integer)):
        val = int(note_or_freq)
        if 0 <= val <= 127:
            return midi_to_freq(val)
        return float(val)
    if isinstance(note_or_freq, (float, np.floating)):
        return float(note_or_freq)
    raise TypeError(f"Expected note name, MIDI int, or Hz float; got {type(note_or_freq).__name__}")


class ArticulationVoice:  # pylint: disable=too-many-instance-attributes
    """Keyswitch-driven guitar voice with per-step articulations & alternating pick tracking.

    Wraps :func:`synth.synth_metal_guitar` (or a custom articulation-aware synth callable) so
    patterns can trigger ``"mute"``, ``"open"``, ``"accent"``, ``"pinch"``, and ``"slide"``
    per step with deterministic alternating down-pick / up-pick micro-timbre variation.
    """

    VALID_ARTICULATIONS: tuple[str, ...] = ("mute", "open", "accent", "pinch", "slide")

    def __init__(  # pylint: disable=too-many-arguments
        self,
        voice_fn: Callable[..., np.ndarray] = synth_metal_guitar,
        *,
        default_articulation: str = "open",
        chord_mode: str = "power",
        alternate_picking: bool = True,
        force_down_on_accent: bool = True,
        tuning_cents: float = 0.0,
        micro_detune_cents: float = 2.0,
        seed: int = 4101,
        sample_rate: int = SAMPLE_RATE,
    ) -> None:
        if default_articulation not in self.VALID_ARTICULATIONS:
            raise ValueError(
                f"Invalid default_articulation {default_articulation!r}; "
                f"expected one of {self.VALID_ARTICULATIONS}"
            )
        self.voice_fn = voice_fn
        self.default_articulation = default_articulation
        self.chord_mode = chord_mode
        self.alternate_picking = bool(alternate_picking)
        self.force_down_on_accent = bool(force_down_on_accent)
        self.tuning_cents = float(tuning_cents)
        self.micro_detune_cents = float(np.clip(micro_detune_cents, 0.0, 15.0))
        self.seed = int(seed)
        self.sample_rate = int(sample_rate)
        self._stroke_index: int = 0
        self._rng = np.random.default_rng(self.seed)
        self.stroke_history: list[tuple[str, str]] = []

    def reset(self) -> None:
        """Reset pick-stroke counter, RNG state, and history for deterministic replay."""
        self._stroke_index = 0
        self._rng = np.random.default_rng(self.seed)
        self.stroke_history.clear()

    def _next_pick_direction(self, articulation: str, explicit: Optional[str] = None) -> str:
        if explicit is not None:
            direction = explicit.strip().lower()
        elif self.force_down_on_accent and articulation == "accent":
            direction = "down"
        elif self.alternate_picking:
            direction = "down" if (self._stroke_index % 2 == 0) else "up"
        else:
            direction = "down"
        self._stroke_index += 1
        return direction

    def play(  # pylint: disable=too-many-arguments
        self,
        note_or_freq: Any,
        duration_s: float = 0.28,
        articulation: Optional[str] = None,
        *,
        velocity: float = 1.0,
        pick_direction: Optional[str] = None,
        chord_mode: Optional[str] = None,
        slide_to: Any = None,
        slide_semitones: float = -2.0,
        bend_semitones: float = 0.0,
        vibrato_hz: float = 5.8,
        vibrato_depth: float = 0.0,
        harmonic_mult: float = 3.0,
    ) -> np.ndarray:
        """Render a single keyswitched metal guitar note with deterministic pick variation."""
        art = (articulation or self.default_articulation).strip().lower()
        if art not in self.VALID_ARTICULATIONS:
            raise ValueError(
                f"Unknown articulation {art!r}; expected one of {self.VALID_ARTICULATIONS}"
            )

        direction = self._next_pick_direction(art, explicit=pick_direction)
        base_hz = _resolve_pitch_hz(note_or_freq)
        jitter_c = (
            float(self._rng.uniform(-self.micro_detune_cents, self.micro_detune_cents))
            if self.micro_detune_cents > 0.0
            else 0.0
        )
        tuned_hz = base_hz * (2.0 ** ((self.tuning_cents + jitter_c) / 1200.0))

        slide_hz: Optional[float] = None
        if slide_to is not None:
            slide_hz = _resolve_pitch_hz(slide_to) * (2.0 ** (self.tuning_cents / 1200.0))

        hit_seed = int(self._rng.integers(1, 2_000_000_000))
        self.stroke_history.append((art, direction))

        return np.asarray(
            self.voice_fn(
                tuned_hz,
                duration=max(0.018, float(duration_s)),
                articulation=art,
                pick_direction=direction,
                velocity=float(velocity),
                chord_mode=chord_mode or self.chord_mode,
                slide_to_freq=slide_hz,
                slide_semitones=slide_semitones,
                bend_semitones=bend_semitones,
                vibrato_hz=vibrato_hz,
                vibrato_depth=vibrato_depth,
                harmonic_mult=harmonic_mult,
                seed=hit_seed,
                sample_rate=self.sample_rate,
            ),
            dtype=np.float32,
        )

    def __call__(
        self,
        payload: Any,
        duration_s: float = 0.28,
        velocity: float = 1.0,
    ) -> np.ndarray:
        """StepEvent-compatible voice_fn accepting note, (note, art[, kwargs]) or dict."""
        if isinstance(payload, dict):
            note = payload["note"]
            art = payload.get("articulation", self.default_articulation)
            extras = {k: v for k, v in payload.items() if k not in ("note", "articulation")}
            return self.play(note, duration_s=duration_s, articulation=art, velocity=velocity, **extras)
        if isinstance(payload, tuple):
            if len(payload) == 2:
                note, art = payload
                return self.play(note, duration_s=duration_s, articulation=str(art), velocity=velocity)
            if len(payload) == 3 and isinstance(payload[2], dict):
                note, art, extras = payload
                return self.play(
                    note, duration_s=duration_s, articulation=str(art), velocity=velocity, **extras
                )
        return self.play(payload, duration_s=duration_s, articulation=self.default_articulation, velocity=velocity)


# ---------------------------------------------------------------------------
# 14. Alternating-Foot Double-Bass Pedal Engine (`DoubleKickEngine`)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DoubleKickHit:
    """Planned single double-bass hit with foot assignment, velocity, pitch & stamina state."""

    sample: int
    foot: str
    velocity: float
    pitch_cents: float
    fatigue: float


class DoubleKickEngine:  # pylint: disable=too-many-instance-attributes
    """Alternating Right/Left double-bass pedal model with stamina drift & tail self-ducking.

    Models dominant right-foot vs weaker left-foot beater asymmetry (velocity, pitch offset,
    beater brightness), cumulative stamina micro-timing drift during sustained 16th/32nd
    bursts, and low-end tail self-ducking so rapid runs stay crisp instead of blurring.
    """

    def __init__(  # pylint: disable=too-many-arguments
        self,
        kick_source: np.ndarray | Callable[..., np.ndarray],
        *,
        left_vel_ratio: float = 0.91,
        left_pitch_cents: float = -14.0,
        left_lpf_hz: float = 10800.0,
        rapid_threshold_ms: float = 135.0,
        stamina_drift_ms: float = 2.4,
        stamina_vel_drop: float = 0.08,
        duck_fade_ms: float = 7.5,
        duck_low_hz: float = 160.0,
        seed: int = 6101,
        sample_rate: int = SAMPLE_RATE,
    ) -> None:
        self.kick_source = kick_source
        self.left_vel_ratio = float(np.clip(left_vel_ratio, 0.65, 1.0))
        self.left_pitch_cents = float(np.clip(left_pitch_cents, -60.0, 60.0))
        self.left_lpf_hz = float(np.clip(left_lpf_hz, 2500.0, 20000.0))
        self.rapid_threshold_ms = max(25.0, float(rapid_threshold_ms))
        self.stamina_drift_ms = max(0.0, float(stamina_drift_ms))
        self.stamina_vel_drop = float(np.clip(stamina_vel_drop, 0.0, 0.35))
        self.duck_fade_ms = float(np.clip(duck_fade_ms, 2.0, 35.0))
        self.duck_low_hz = float(np.clip(duck_low_hz, 70.0, 320.0))
        self.seed = int(seed)
        self.sample_rate = int(sample_rate)
        self.last_hits: list[DoubleKickHit] = []

    def _resolve_kick(self, velocity: float) -> np.ndarray:
        if isinstance(self.kick_source, np.ndarray):
            return np.asarray(self.kick_source, dtype=np.float32)
        if callable(self.kick_source):
            try:
                return np.asarray(self.kick_source(velocity), dtype=np.float32)
            except TypeError:
                return np.asarray(self.kick_source(), dtype=np.float32)
        raise TypeError("DoubleKickEngine kick_source must be a NumPy array or callable")

    def plan_hits(
        self,
        trigger_samples: Sequence[int],
        velocities: Optional[Sequence[float]] = None,
    ) -> list[DoubleKickHit]:
        """Assign R/L feet, velocity asymmetry, pitch offsets, and stamina timing drift."""
        if not trigger_samples:
            return []
        if velocities is not None and len(velocities) != len(trigger_samples):
            raise ValueError("velocities length must match trigger_samples length")

        pairs = sorted(
            (
                int(pos),
                float(velocities[idx]) if velocities is not None else 1.0,
            )
            for idx, pos in enumerate(trigger_samples)
        )

        rng = np.random.default_rng(self.seed)
        rapid_thresh_s = self.rapid_threshold_ms * 0.001 * float(self.sample_rate)
        max_drift_s = self.stamina_drift_ms * 0.001 * float(self.sample_rate)

        planned: list[DoubleKickHit] = []
        fatigue = 0.0
        next_foot = "R"
        prev_raw = -10_000_000

        for idx, (raw_pos, base_vel) in enumerate(pairs):
            gap = raw_pos - prev_raw
            if idx == 0 or gap > rapid_thresh_s:
                # Fresh phrase or rest: dominant right foot leads and legs recover stamina
                foot = "R"
                next_foot = "L"
                if idx > 0:
                    rest_ratio = min(1.0, float(gap) / max(1.0, rapid_thresh_s * 3.0))
                    fatigue = max(0.0, fatigue - 0.65 * rest_ratio)
            else:
                foot = next_foot
                next_foot = "L" if foot == "R" else "R"
                fatigue = min(1.0, fatigue + 0.085)

            # Micro-timing drift scales with stamina fatigue; keep first downbeat anchored
            if idx > 0 and max_drift_s > 0.0 and gap <= rapid_thresh_s * 1.4:
                drift_scale = 0.22 + 0.78 * fatigue
                left_bias = (0.28 * max_drift_s * fatigue) if foot == "L" else 0.0
                jitter = int(
                    round(
                        float(rng.uniform(-max_drift_s * drift_scale, max_drift_s * drift_scale))
                        + left_bias
                    )
                )
            else:
                jitter = 0

            pos = max(0, raw_pos + jitter)
            if planned and pos <= planned[-1].sample:
                pos = planned[-1].sample + max(1, min(16, gap))

            vel = float(np.clip(base_vel, 0.1, 1.35))
            if foot == "L":
                vel *= self.left_vel_ratio
            vel *= 1.0 - self.stamina_vel_drop * fatigue
            vel *= float(1.0 + rng.uniform(-0.025, 0.025))

            if foot == "R":
                cents = float(rng.uniform(-3.0, 5.0))
            else:
                cents = self.left_pitch_cents + float(rng.uniform(-4.5, 4.5))

            planned.append(
                DoubleKickHit(
                    sample=pos,
                    foot=foot,
                    velocity=float(vel),
                    pitch_cents=cents,
                    fatigue=float(fatigue),
                )
            )
            prev_raw = raw_pos

        return planned

    def _duck_kick_tail(self, hit_audio: np.ndarray, gap_samples: int) -> np.ndarray:
        """Duck overlapping sub/low-end tail when the next kick arrives before decay finishes."""
        n = hit_audio.shape[0]
        if gap_samples >= n or gap_samples <= 0:
            return hit_audio

        fade_n = max(4, int(round(self.duck_fade_ms * 0.001 * float(self.sample_rate))))
        cut_len = min(n, gap_samples + fade_n)
        trimmed = hit_audio[:cut_len].copy()

        # Split sub body vs beater top so sub-bass clears completely without losing click clarity
        low_body = lowpass_filter(
            trimmed, cutoff_hz=self.duck_low_hz, order=2, sample_rate=self.sample_rate
        )
        top_click = (trimmed - low_body).astype(np.float32)

        f_len = cut_len - gap_samples
        if f_len >= 2:
            ramp = (0.5 * (1.0 + np.cos(np.linspace(0.0, np.pi, f_len, dtype=np.float32))))
            top_ramp = np.float32(0.22) + np.float32(0.78) * ramp
            if trimmed.ndim == 2:
                low_body[gap_samples:cut_len] *= ramp[:, np.newaxis]
                top_click[gap_samples:cut_len] *= top_ramp[:, np.newaxis]
            else:
                low_body[gap_samples:cut_len] *= ramp
                top_click[gap_samples:cut_len] *= top_ramp
        elif f_len == 1:
            low_body[gap_samples] = 0.0

        return (low_body + top_click).astype(np.float32)

    def render_hits(
        self,
        trigger_samples: Sequence[int],
        total_samples: int,
        *,
        velocities: Optional[Sequence[float]] = None,
        pan: float = 0.0,
    ) -> np.ndarray:
        """Render alternating-foot double-kick hits with stamina drift & low-end self-ducking."""
        n_tot = max(0, int(total_samples))
        buf = make_stereo_buffer(n_tot)
        if not trigger_samples or n_tot == 0:
            self.last_hits = []
            return buf

        hits = self.plan_hits(trigger_samples, velocities=velocities)
        self.last_hits = hits
        n_hits = len(hits)

        for idx, hit in enumerate(hits):
            if hit.sample >= n_tot:
                continue
            raw = self._resolve_kick(hit.velocity)
            if raw.size == 0:
                continue

            shaped = _pitch_shift_resample(raw, hit.pitch_cents)
            if hit.foot == "L" and self.left_lpf_hz < float(self.sample_rate) * 0.44:
                shaped = lowpass_filter(
                    shaped, cutoff_hz=self.left_lpf_hz, order=2, sample_rate=self.sample_rate
                )

            if idx + 1 < n_hits:
                gap = hits[idx + 1].sample - hit.sample
                if 0 < gap < shaped.shape[0]:
                    shaped = self._duck_kick_tail(shaped, gap)

            # Subtle physical dual-beater stereo spread (+/- 0.05) keeps kicks huge yet centered
            foot_pan = float(np.clip(pan + (0.04 if hit.foot == "R" else -0.04), -1.0, 1.0))
            mix_into(buf, shaped, hit.sample, gain=hit.velocity, pan=foot_pan)

        return buf

    def render_grid(  # pylint: disable=too-many-arguments
        self,
        steps: Sequence[int],
        samples_per_bar: int,
        bars: int = 1,
        steps_per_bar: int = 16,
        *,
        velocities: Optional[Sequence[float]] = None,
        pan: float = 0.0,
    ) -> np.ndarray:
        """Convenience wrapper rendering grid step indices through the double-kick engine."""
        total_samples = max(0, int(samples_per_bar) * max(1, int(bars)))
        triggers = [
            (int(st) // steps_per_bar) * int(samples_per_bar)
            + ((int(st) % steps_per_bar) * int(samples_per_bar)) // int(steps_per_bar)
            for st in steps
        ]
        return self.render_hits(triggers, total_samples, velocities=velocities, pan=pan)


# ---------------------------------------------------------------------------
# 15. Odd-Meter & Half-Time Riff Sequencer (`MeterBar`, `OddMeterSequencer`)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class MeterBar:
    """Single bar inside a mixed-meter cycle with exact integer step & sample bounds."""

    bar_index: int
    numerator: int
    denominator: int
    steps: int
    start_sample: int
    end_sample: int
    start_step: int
    end_step: int


def _extract_event_articulation(payload: Any) -> Optional[str]:
    """Return articulation tag from a StepEvent payload if present."""
    if isinstance(payload, dict):
        val = payload.get("articulation")
        return str(val).strip().lower() if val is not None else None
    if isinstance(payload, tuple) and len(payload) >= 2 and isinstance(payload[1], str):
        return payload[1].strip().lower()
    return None


class OddMeterSequencer:
    """Mixed-meter riff sequencer with guitar-to-kick lock & instant half-time switching.

    Example: ``meter_cycle=((4, 4), (4, 4), (4, 4), (7, 8))`` schedules 3 bars of 4/4
    followed by a 7/8 turnaround bar using exact integer sample math. Setting
    ``half_time=True`` instantly halves the rhythmic feel (stretching steps 2x and shifting
    backbeat snares to beat 3) for crushing breakdowns without altering BPM.
    """

    def __init__(
        self,
        samples_per_beat: int,
        meter_cycle: Sequence[tuple[int, int]] = ((4, 4), (4, 4), (4, 4), (7, 8)),
        *,
        half_time: bool = False,
        sample_rate: int = SAMPLE_RATE,
    ) -> None:
        if not meter_cycle:
            raise ValueError("meter_cycle must contain at least one (numerator, denominator) tuple")
        self.samples_per_beat = max(16, int(samples_per_beat))
        self.half_time = bool(half_time)
        self.sample_rate = int(sample_rate)

        parsed_cycle: list[tuple[int, int]] = []
        bars: list[MeterBar] = []
        cur_sample = 0
        cur_step = 0
        for idx, (num, den) in enumerate(meter_cycle):
            n_val = int(num)
            d_val = int(den)
            if n_val < 1 or d_val not in (2, 4, 8, 16):
                raise ValueError(
                    f"Unsupported time signature ({n_val}, {d_val}); "
                    "numerator >= 1 and denominator in (2, 4, 8, 16)"
                )
            bar_steps = (n_val * 16) // d_val
            bar_samples = (self.samples_per_beat * 4 * n_val) // d_val
            parsed_cycle.append((n_val, d_val))
            bars.append(
                MeterBar(
                    bar_index=idx,
                    numerator=n_val,
                    denominator=d_val,
                    steps=bar_steps,
                    start_sample=cur_sample,
                    end_sample=cur_sample + bar_samples,
                    start_step=cur_step,
                    end_step=cur_step + bar_steps,
                )
            )
            cur_sample += bar_samples
            cur_step += bar_steps

        self.meter_cycle: tuple[tuple[int, int], ...] = tuple(parsed_cycle)
        self.cycle_bars: tuple[MeterBar, ...] = tuple(bars)
        self.cycle_steps: int = cur_step
        self.cycle_samples: int = cur_sample

    def set_half_time(self, enabled: bool) -> None:
        """Toggle instant half-time breakdown mode in place."""
        self.half_time = bool(enabled)

    def with_half_time(self, enabled: bool = True) -> "OddMeterSequencer":
        """Return a new OddMeterSequencer sharing meter_cycle with half_time toggled."""
        return OddMeterSequencer(
            self.samples_per_beat,
            meter_cycle=self.meter_cycle,
            half_time=enabled,
            sample_rate=self.sample_rate,
        )

    def schedule_bars(self, num_cycles: int = 1) -> list[MeterBar]:
        """Expand the mixed-meter bar schedule across ``num_cycles`` with exact sample bounds."""
        out: list[MeterBar] = []
        bar_counter = 0
        for cyc in range(max(0, int(num_cycles))):
            s_off = cyc * self.cycle_samples
            st_off = cyc * self.cycle_steps
            for mbar in self.cycle_bars:
                out.append(
                    MeterBar(
                        bar_index=bar_counter,
                        numerator=mbar.numerator,
                        denominator=mbar.denominator,
                        steps=mbar.steps,
                        start_sample=s_off + mbar.start_sample,
                        end_sample=s_off + mbar.end_sample,
                        start_step=st_off + mbar.start_step,
                        end_step=st_off + mbar.end_step,
                    )
                )
                bar_counter += 1
        return out

    def step_to_sample(self, step: int, *, half_time: Optional[bool] = None) -> int:
        """Map a 0-based 16th step index into an exact integer sample offset."""
        ht = self.half_time if half_time is None else bool(half_time)
        eff_step = int(step) * (2 if ht else 1)
        cyc_idx, step_in_cycle = divmod(eff_step, self.cycle_steps)
        base_s = cyc_idx * self.cycle_samples
        for mbar in self.cycle_bars:
            if mbar.start_step <= step_in_cycle < mbar.end_step:
                local_st = step_in_cycle - mbar.start_step
                bar_len = mbar.end_sample - mbar.start_sample
                return base_s + mbar.start_sample + (local_st * bar_len) // mbar.steps
        return base_s + self.cycle_samples

    def step_duration_s(self, duration_steps: float, *, half_time: Optional[bool] = None) -> float:
        """Convert step duration into seconds (automatically doubled in half-time mode)."""
        ht = self.half_time if half_time is None else bool(half_time)
        scale = 2.0 if ht else 1.0
        sixteenth_samples = float(self.samples_per_beat) / 4.0
        return (float(duration_steps) * scale * sixteenth_samples) / float(self.sample_rate)

    def half_time_backbeat_samples(
        self,
        cycles: int = 1,
        *,
        half_time: Optional[bool] = None,
    ) -> list[int]:
        """Return exact snare backbeat samples (beats 2&4 normal; beat 3 in half-time)."""
        ht = self.half_time if half_time is None else bool(half_time)
        snare_samples: list[int] = []
        for mbar in self.schedule_bars(cycles):
            bar_len = mbar.end_sample - mbar.start_sample
            if ht:
                if mbar.steps >= 10:
                    snare_steps = (8,)  # Crushing half-time snare on Beat 3
                else:
                    snare_steps = (mbar.steps // 2,)
            else:
                if mbar.steps >= 14:
                    snare_steps = (4, 12) if mbar.steps >= 16 else (4, 10)
                elif mbar.steps >= 8:
                    snare_steps = (4,)
                else:
                    snare_steps = (mbar.steps // 2,)
            for st in snare_steps:
                if st < mbar.steps:
                    snare_samples.append(mbar.start_sample + (st * bar_len) // mbar.steps)
        return snare_samples

    def lock_kick_to_riff(  # pylint: disable=too-many-arguments,too-many-locals
        self,
        riff_events: Sequence[StepEvent],
        *,
        cycles: int = 1,
        lock_articulations: Sequence[str] = ("mute", "accent", "open"),
        double_kick_gaps: bool = False,
        gap_subdivision: int = 1,
        half_time: Optional[bool] = None,
    ) -> tuple[list[int], list[float]]:
        """Extract exact (trigger_samples, velocities) locking double kicks to guitar riff hits."""
        ht = self.half_time if half_time is None else bool(half_time)
        allowed = {a.strip().lower() for a in lock_articulations}
        sub = max(1, int(gap_subdivision))
        n_cycles = max(1, int(cycles))
        step_span_per_cycle = self.cycle_steps // (2 if ht else 1)

        triggers: list[int] = []
        vels: list[float] = []
        sorted_evs = sorted(riff_events, key=lambda e: e.step)

        for cyc in range(n_cycles):
            cyc_step_off = cyc * step_span_per_cycle
            locked_steps: list[tuple[int, float]] = []
            for ev in sorted_evs:
                art = _extract_event_articulation(ev.note_or_fn)
                if art is not None and art not in allowed:
                    continue
                abs_st = cyc_step_off + int(ev.step)
                locked_steps.append((abs_st, float(ev.velocity)))

            for idx, (st, vel) in enumerate(locked_steps):
                s_pos = self.step_to_sample(st, half_time=ht)
                triggers.append(s_pos)
                vels.append(vel)
                if double_kick_gaps and idx + 1 < len(locked_steps):
                    next_st = locked_steps[idx + 1][0]
                    gap_steps = next_st - st
                    if gap_steps >= 2 * sub:
                        for fill_st in range(st + sub, next_st, sub):
                            triggers.append(self.step_to_sample(fill_st, half_time=ht))
                            vels.append(vel * 0.90)

        return triggers, vels

    def render_riff(  # pylint: disable=too-many-arguments,too-many-locals
        self,
        events: Sequence[StepEvent],
        voice_fn: Callable[[Any, float, float], np.ndarray],
        *,
        cycles: int = 1,
        total_samples: Optional[int] = None,
        jitter_ms: float = 0.0,
        pan: float = 0.0,
        half_time: Optional[bool] = None,
        seed: int = 7101,
    ) -> np.ndarray:
        """Render a mixed-meter or half-time riff across ``cycles`` into a stereo buffer."""
        ht = self.half_time if half_time is None else bool(half_time)
        n_cycles = max(1, int(cycles))
        out_samples = (
            int(total_samples)
            if total_samples is not None
            else (n_cycles * self.cycle_samples * (2 if ht else 1))
        )
        buf = make_stereo_buffer(max(0, out_samples))
        if not events or out_samples <= 0:
            return buf

        rng = np.random.default_rng(int(seed))
        max_jitter = max(0.0, float(jitter_ms)) * 0.001 * float(self.sample_rate)
        step_span_per_cycle = self.cycle_steps

        for cyc in range(n_cycles):
            cyc_step_off = cyc * step_span_per_cycle
            for ev in events:
                if ev.prob < 1.0 and float(rng.random()) > float(ev.prob):
                    continue
                pos = self.step_to_sample(cyc_step_off + int(ev.step), half_time=ht)
                if max_jitter > 0.0:
                    scale = 0.30 if ev.step == 0 else 1.0
                    pos = max(0, pos + int(round(rng.uniform(-max_jitter * scale, max_jitter * scale))))
                if pos >= out_samples:
                    continue
                dur_s = self.step_duration_s(ev.duration_steps, half_time=ht)
                smp = _resolve_event_audio(ev.note_or_fn, dur_s, ev.velocity, voice_fn=voice_fn)
                ev_pan = ev.pan if abs(ev.pan) > 1e-6 else pan
                mix_into(buf, smp, pos, gain=ev.velocity, pan=ev_pan)

        return buf


# ---------------------------------------------------------------------------
# 16. Asymmetric Carioca Micro-Swing Groove Pocket (`carioca_groove_pocket`)
# ---------------------------------------------------------------------------

# Authentic non-uniform 16th-note Brazilian funk micro-timing shifts in milliseconds:
# negative values anticipate/push syncopated tamborzao hits forward; positive values lay
# back ghost & bounce subdivisions so the beat bounces rather than marching mechanically.
CARIOCA_TIMING_OFFSETS_MS: tuple[float, ...] = (
    0.0,    # 0:  1     (anchored downbeat)
    9.5,    # 1:  1e    (laid-back bounce)
    4.0,    # 2:  1&    (gentle lilt)
    -6.5,   # 3:  1a    (pushed syncopated tamborzao hit)
    1.5,    # 4:  2     (pocket settle)
    10.5,   # 5:  2e    (swung ghost)
    -5.5,   # 6:  2&    (pushed Brazilian funk bounce)
    8.5,    # 7:  2a    (elastic anticipation)
    0.0,    # 8:  3     (anchored half-bar slap)
    9.0,    # 9:  3e    (laid-back ghost)
    4.5,    # 10: 3&    (lilt)
    -6.0,   # 11: 3a    (pushed syncopated pickup)
    -1.5,   # 12: 4     (tight snare/tamborzao snap)
    10.0,   # 13: 4e    (deep funk swing)
    -4.5,   # 14: 4&    (pushed bounce into bar turn)
    7.5,    # 15: 4a    (rubbery turnaround breath)
)

CARIOCA_VELOCITY_ACCENTS: tuple[float, ...] = (
    1.00, 0.72, 0.84, 0.96,
    0.94, 0.70, 0.95, 0.78,
    0.98, 0.72, 0.85, 0.92,
    0.97, 0.72, 0.93, 0.82,
)


def carioca_groove_pocket(  # pylint: disable=too-many-arguments,too-many-locals
    steps: Sequence[int],
    samples_per_bar: int,
    *,
    steps_per_bar: int = 16,
    intensity: float = 1.0,
    jitter_ms: float = 1.8,
    timing_offsets_ms: Optional[Sequence[float]] = None,
    velocity_accents: Optional[Sequence[float]] = None,
    seed: int = 2501,
    sample_rate: int = SAMPLE_RATE,
) -> list[tuple[int, float]]:
    """Apply asymmetric Carioca 16th-note micro-timing shifts and funk velocity accents.

    Parameters
    ----------
    steps:
        0-based grid step indices (may span multiple bars).
    samples_per_bar:
        Exact integer sample length of one 4/4 bar.
    steps_per_bar:
        Grid subdivisions per bar (default 16).
    intensity:
        Micro-swing intensity multiplier clamped to ``[0.0, 1.5]`` (``0.0`` = straight grid).
    jitter_ms:
        Deterministic subtle micro-humanization jitter in milliseconds.
    """
    rng = np.random.default_rng(int(seed))
    scale_int = float(np.clip(intensity, 0.0, 1.5))
    offsets = (
        tuple(float(v) for v in timing_offsets_ms)
        if timing_offsets_ms is not None
        else CARIOCA_TIMING_OFFSETS_MS
    )
    accents = (
        tuple(float(v) for v in velocity_accents)
        if velocity_accents is not None
        else CARIOCA_VELOCITY_ACCENTS
    )
    max_jitter = max(0.0, float(jitter_ms)) * 0.001 * float(sample_rate)
    out: list[tuple[int, float]] = []

    for step in steps:
        bar_idx, step_in_bar = divmod(int(step), max(1, int(steps_per_bar)))
        bar_base = bar_idx * int(samples_per_bar)
        straight_off = (step_in_bar * int(samples_per_bar)) // max(1, int(steps_per_bar))

        ms_shift = offsets[step_in_bar % len(offsets)] * scale_int if offsets else 0.0
        shift_samples = int(round(ms_shift * 0.001 * float(sample_rate)))

        if max_jitter > 0.0:
            j_scale = 0.25 if step_in_bar == 0 else 1.0
            jitter = int(round(rng.uniform(-max_jitter * j_scale, max_jitter * j_scale)))
        else:
            jitter = 0

        pos = max(0, bar_base + straight_off + shift_samples + jitter)
        raw_vel = accents[step_in_bar % len(accents)] if accents else 1.0
        # Blend velocity curve smoothly with intensity (at 0.0 intensity, flatter dynamics)
        vel_mult = 1.0 + (raw_vel - 1.0) * min(1.0, max(0.25, scale_int))
        out.append((pos, float(vel_mult)))

    return out


# ---------------------------------------------------------------------------
# 17. Pitched 808 / Funk Sub Glide Sequencer (`GlideBassNote`, `GlideBassSequencer`)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class GlideBassNote:
    """Single note in a continuous phase-accurate 808 / funk sub glide sequence."""

    step: float
    note: Any
    duration_steps: float = 2.0
    velocity: float = 1.0
    glide_ms: float = 32.0
    scoop_st: float = 0.0
    scoop_ms: float = 42.0
    scoop_at: float = 0.0


def _coerce_glide_note(item: Any, default_glide_ms: float) -> GlideBassNote:
    """Normalize a GlideBassNote, dict, or tuple into a GlideBassNote."""
    if isinstance(item, GlideBassNote):
        return item
    if isinstance(item, dict):
        return GlideBassNote(
            step=float(item["step"]),
            note=item["note"],
            duration_steps=float(item.get("duration_steps", 2.0)),
            velocity=float(item.get("velocity", 1.0)),
            glide_ms=float(item.get("glide_ms", default_glide_ms)),
            scoop_st=float(item.get("scoop_st", 0.0)),
            scoop_ms=float(item.get("scoop_ms", 42.0)),
            scoop_at=float(item.get("scoop_at", 0.0)),
        )
    if isinstance(item, (tuple, list)) and len(item) >= 2:
        step = float(item[0])
        note = item[1]
        dur = float(item[2]) if len(item) > 2 else 2.0
        vel = float(item[3]) if len(item) > 3 else 1.0
        g_ms = float(item[4]) if len(item) > 4 else float(default_glide_ms)
        sc_st = float(item[5]) if len(item) > 5 else 0.0
        sc_ms = float(item[6]) if len(item) > 6 else 42.0
        sc_at = float(item[7]) if len(item) > 7 else 0.0
        return GlideBassNote(
            step=step,
            note=note,
            duration_steps=dur,
            velocity=vel,
            glide_ms=g_ms,
            scoop_st=sc_st,
            scoop_ms=sc_ms,
            scoop_at=sc_at,
        )
    raise TypeError(f"Unsupported GlideBassNote item: {item!r}")


class GlideBassSequencer:  # pylint: disable=too-many-instance-attributes
    """Continuous phase-accurate pitch-gliding 808 & funk sub-bass sequencer.

    Integrates instantaneous frequency across the entire multi-bar buffer so portamento
    glides and upward/downward octave/fifth scoop bounces (``+12 st`` / ``+7 st`` / ``-12 st``)
    stay 100% phase-continuous with zero inter-note clicks.
    """

    def __init__(  # pylint: disable=too-many-arguments
        self,
        samples_per_bar: int,
        *,
        steps_per_bar: int = 16,
        default_glide_ms: float = 32.0,
        punch_hz: float = 92.0,
        punch_ms: float = 18.0,
        sub_cutoff_hz: float = 115.0,
        harmonics_mix: float = 0.14,
        drive: float = 1.25,
        sample_rate: int = SAMPLE_RATE,
    ) -> None:
        self.samples_per_bar = max(1, int(samples_per_bar))
        self.steps_per_bar = max(1, int(steps_per_bar))
        self.default_glide_ms = max(0.0, float(default_glide_ms))
        self.punch_hz = max(0.0, float(punch_hz))
        self.punch_ms = max(0.0, float(punch_ms))
        self.sub_cutoff_hz = float(sub_cutoff_hz)
        self.harmonics_mix = float(np.clip(harmonics_mix, 0.0, 0.45))
        self.drive = max(0.5, float(drive))
        self.sample_rate = int(sample_rate)

    def _step_to_sample(
        self,
        step: float,
        timing_offsets_ms: Optional[Sequence[float]] = None,
        groove_intensity: float = 0.0,
    ) -> int:
        raw = int(round((float(step) / float(self.steps_per_bar)) * float(self.samples_per_bar)))
        if timing_offsets_ms is not None and groove_intensity > 0.0:
            idx = int(round(step)) % len(timing_offsets_ms)
            shift = int(
                round(float(timing_offsets_ms[idx]) * float(groove_intensity) * 0.001 * float(self.sample_rate))
            )
            return max(0, raw + shift)
        return max(0, raw)

    def build_pitch_and_env(  # pylint: disable=too-many-locals,too-many-branches,too-many-statements
        self,
        notes: Sequence[Any],
        bars: int = 1,
        *,
        timing_offsets_ms: Optional[Sequence[float]] = None,
        groove_intensity: float = 0.0,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Build continuous ``(freq_curve_hz, amp_env)`` arrays across ``bars``."""
        total_samples = max(0, int(bars)) * self.samples_per_bar
        freq_curve = np.zeros(total_samples, dtype=np.float64)
        amp_env = np.zeros(total_samples, dtype=np.float32)
        if total_samples == 0 or not notes:
            return freq_curve, amp_env

        parsed = sorted(
            (_coerce_glide_note(item, self.default_glide_ms) for item in notes),
            key=lambda n: n.step,
        )
        spans: list[tuple[int, int, GlideBassNote, float]] = []
        for note_obj in parsed:
            s0 = self._step_to_sample(
                note_obj.step, timing_offsets_ms=timing_offsets_ms, groove_intensity=groove_intensity
            )
            dur_n = max(
                8,
                int(round((max(0.125, note_obj.duration_steps) / float(self.steps_per_bar)) * self.samples_per_bar)),
            )
            s1 = min(total_samples, s0 + dur_n)
            if s0 >= total_samples or s1 <= s0:
                continue
            spans.append((s0, s1, note_obj, _resolve_pitch_hz(note_obj.note)))

        if not spans:
            return freq_curve, amp_env

        atk_n = max(4, int(round(0.0045 * float(self.sample_rate))))
        rel_n = max(6, int(round(0.014 * float(self.sample_rate))))
        legato_gap = int(round(0.025 * float(self.sample_rate)))
        punch_n = int(round(self.punch_ms * 0.001 * float(self.sample_rate)))

        prev_freq = spans[0][3]
        prev_end = -legato_gap * 4

        for idx, (s0, s1_raw, note_obj, f_hz) in enumerate(spans):
            # Truncate cleanly at next note start so monophonic phase never fights itself
            next_s0 = spans[idx + 1][0] if idx + 1 < len(spans) else total_samples
            s1 = min(s1_raw, next_s0) if next_s0 > s0 else s1_raw
            seg_len = s1 - s0
            if seg_len <= 1:
                continue

            seg_freq = np.full(seg_len, f_hz, dtype=np.float64)

            # 1) Per-step portamento glide from previous pitch
            is_legato = idx > 0 and (s0 - prev_end) <= legato_gap
            glide_samples = int(round(max(0.0, note_obj.glide_ms) * 0.001 * float(self.sample_rate)))
            if idx > 0 and glide_samples >= 2 and abs(f_hz - prev_freq) > 0.05:
                g_len = min(glide_samples, max(2, seg_len - 1))
                u = np.linspace(0.0, 1.0, g_len, dtype=np.float64)
                smooth_u = u * u * (3.0 - 2.0 * u)
                seg_freq[:g_len] = prev_freq * ((f_hz / max(1e-3, prev_freq)) ** smooth_u)
            elif not is_legato and self.punch_hz > f_hz and punch_n >= 4:
                # Subtle 808 beater pitch punch on detached attacks
                p_len = min(punch_n, seg_len)
                p_u = np.linspace(0.0, 1.0, p_len, dtype=np.float64)
                seg_freq[:p_len] += (self.punch_hz - f_hz) * np.exp(-5.0 * p_u)

            # 2) Upward / downward octave or fifth funk scoop envelope
            if abs(note_obj.scoop_st) > 1e-3:
                sc_ratio = 2.0 ** (float(note_obj.scoop_st) / 12.0)
                sc_len = min(
                    seg_len,
                    max(8, int(round(max(8.0, note_obj.scoop_ms) * 0.001 * float(self.sample_rate)))),
                )
                if note_obj.scoop_at > 0.05:
                    # Tail / bounce slide scoop (e.g. rising +12 st or +7 st at note end)
                    sc_start = min(seg_len - sc_len, max(0, int(round(note_obj.scoop_at * seg_len))))
                    u_sc = np.linspace(0.0, 1.0, sc_len, dtype=np.float64)
                    smooth_sc = u_sc * u_sc * (3.0 - 2.0 * u_sc)
                    seg_freq[sc_start : sc_start + sc_len] *= sc_ratio ** smooth_sc
                    if sc_start + sc_len < seg_len:
                        seg_freq[sc_start + sc_len :] *= sc_ratio
                else:
                    # Rubbery attack funk scoop arching smoothly up/down and settling onto f_hz
                    u_sc = np.linspace(0.0, 1.0, sc_len, dtype=np.float64)
                    arch = np.sin(np.pi * u_sc) ** 1.25
                    seg_freq[:sc_len] *= sc_ratio ** arch

            freq_curve[s0:s1] = seg_freq

            # 3) Click-free amplitude envelope (smooth attack/release at detached ends,
            # smooth cosine cross-level at legato transitions)
            vel = float(np.clip(note_obj.velocity, 0.05, 1.25))
            # Natural 808 decay taper over held note
            t_seg = np.arange(seg_len, dtype=np.float64) / float(self.sample_rate)
            decay_body = (0.76 + 0.24 * np.exp(-t_seg / 0.24)).astype(np.float32)
            env_seg = decay_body * np.float32(vel)

            if not is_legato:
                a_len = min(atk_n, seg_len // 2)
                if a_len >= 2:
                    env_seg[:a_len] *= (
                        0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, a_len, dtype=np.float32)))
                    )
            else:
                # Subtle legato amplitude blend from previous sample to eliminate any step jump
                prev_amp = float(amp_env[s0 - 1]) if s0 > 0 else 0.0
                b_len = min(max(4, atk_n // 2), seg_len // 3)
                if b_len >= 2:
                    w = np.linspace(0.0, 1.0, b_len, dtype=np.float32)
                    env_seg[:b_len] = np.float32(prev_amp) * (1.0 - w) + env_seg[:b_len] * w

            next_is_legato = (idx + 1 < len(spans)) and ((spans[idx + 1][0] - s1) <= legato_gap)
            if not next_is_legato:
                r_len = min(rel_n, seg_len // 2)
                if r_len >= 2:
                    env_seg[-r_len:] *= (
                        0.5 * (1.0 + np.cos(np.linspace(0.0, np.pi, r_len, dtype=np.float32)))
                    )

            amp_env[s0:s1] = env_seg
            prev_freq = float(seg_freq[-1])
            prev_end = s1

        # Forward-fill silent gaps in freq_curve so oscillator phase remains 100% continuous
        nz = np.flatnonzero(freq_curve > 0.0)
        if nz.size == 0:
            return freq_curve, amp_env
        freq_curve[: nz[0]] = freq_curve[nz[0]]
        zeros = np.flatnonzero(freq_curve <= 0.0)
        if zeros.size > 0:
            pos = np.clip(np.searchsorted(nz, zeros, side="right") - 1, 0, nz.size - 1)
            freq_curve[zeros] = freq_curve[nz[pos]]

        return freq_curve, amp_env

    def render_sub(
        self,
        notes: Sequence[Any],
        bars: int = 1,
        *,
        mono_stereo: bool = True,
        timing_offsets_ms: Optional[Sequence[float]] = None,
        groove_intensity: float = 0.0,
    ) -> np.ndarray:
        """Render strictly mono (< ``sub_cutoff_hz``) phase-continuous gliding 808 sub-bass."""
        freq_curve, amp_env = self.build_pitch_and_env(
            notes,
            bars=bars,
            timing_offsets_ms=timing_offsets_ms,
            groove_intensity=groove_intensity,
        )
        n = freq_curve.shape[0]
        if n == 0 or not np.any(amp_env > 0.0):
            return make_stereo_buffer(n) if mono_stereo else np.zeros(n, dtype=np.float32)

        phase = np.cumsum(freq_curve) / float(self.sample_rate)
        sine = np.sin(2.0 * np.pi * phase)
        tri = 4.0 * np.abs((phase % 1.0) - 0.5) - 1.0
        raw = ((1.0 - self.harmonics_mix) * sine + self.harmonics_mix * tri).astype(np.float32)

        # Keep sub fundamental clean & mono below sub_cutoff_hz (e.g. 115 Hz)
        sub_clean = lowpass_filter(raw * amp_env, cutoff_hz=self.sub_cutoff_hz, order=4, sample_rate=self.sample_rate)
        sub_clean = soft_clip(sub_clean, drive=self.drive) * np.float32(0.94)
        if not mono_stereo:
            return sub_clean.astype(np.float32)
        return np.column_stack((sub_clean, sub_clean)).astype(np.float32)

    def render_mid_growl(  # pylint: disable=too-many-arguments,too-many-locals
        self,
        notes: Sequence[Any],
        bars: int = 1,
        *,
        hp_hz: float = 120.0,
        lp_hz: float = 550.0,
        drive: float = 2.6,
        detune_cents: float = 7.0,
        timing_offsets_ms: Optional[Sequence[float]] = None,
        groove_intensity: float = 0.0,
    ) -> np.ndarray:
        """Render saturated 120-550 Hz harmonic mid-bass phase-locked to the glide sub curve."""
        freq_curve, amp_env = self.build_pitch_and_env(
            notes,
            bars=bars,
            timing_offsets_ms=timing_offsets_ms,
            groove_intensity=groove_intensity,
        )
        n = freq_curve.shape[0]
        if n == 0 or not np.any(amp_env > 0.0):
            return make_stereo_buffer(n)

        det = 2.0 ** (float(detune_cents) / 1200.0)
        p_l = np.cumsum((freq_curve * (1.0 / det)) / float(self.sample_rate))
        p_r = np.cumsum((freq_curve * det) / float(self.sample_rate))
        p_oct = np.cumsum((freq_curve * 2.0) / float(self.sample_rate))

        saw_l = 2.0 * (p_l % 1.0) - 1.0
        saw_r = 2.0 * (p_r % 1.0) - 1.0
        pwm_oct = np.where((p_oct % 1.0) < 0.36, 1.0, -1.0) * 0.42

        raw = np.column_stack(
            ((0.68 * saw_l + pwm_oct).astype(np.float32), (0.68 * saw_r + pwm_oct).astype(np.float32))
        )
        band = highpass_filter(raw, cutoff_hz=float(hp_hz), order=3, sample_rate=self.sample_rate)
        band = resonant_lowpass(band, cutoff_hz=float(lp_hz), resonance=0.38, sample_rate=self.sample_rate)
        driven = soft_clip(band * amp_env[:, np.newaxis], drive=max(0.8, float(drive)))
        # Re-assert strict HPF after saturation so no sub-115 Hz leakage competes with sub_glide
        clean_mid = highpass_filter(driven, cutoff_hz=float(hp_hz), order=2, sample_rate=self.sample_rate)
        return (clean_mid * np.float32(0.84)).astype(np.float32)

    def render(
        self,
        notes: Sequence[Any],
        bars: int = 1,
        *,
        mode: str = "sub",
        timing_offsets_ms: Optional[Sequence[float]] = None,
        groove_intensity: float = 0.0,
    ) -> np.ndarray:
        """Render ``'sub'`` or ``'mid'`` gliding 808 bass buffer."""
        if mode == "mid":
            return self.render_mid_growl(
                notes, bars=bars, timing_offsets_ms=timing_offsets_ms, groove_intensity=groove_intensity
            )
        return self.render_sub(
            notes, bars=bars, timing_offsets_ms=timing_offsets_ms, groove_intensity=groove_intensity
        )


# ---------------------------------------------------------------------------
# 18. Rhythmic Vocal-Formant Chop & Gate Slicer (`chop_gate_pattern`)
# ---------------------------------------------------------------------------


def _parse_gate_steps(gate_steps: str | Sequence[int | float]) -> list[float]:
    """Parse a gate pattern sequence or string ('x.xx.x..') into float gate weights in [0, 1]."""
    if isinstance(gate_steps, str):
        parsed: list[float] = []
        for ch in gate_steps.strip():
            if ch in (" ", "|", "_"):
                continue
            if ch in ("x", "X", "1"):
                parsed.append(1.0)
            elif ch in ("o", "O"):
                parsed.append(0.65)
            else:
                parsed.append(0.0)
        return parsed or [1.0]
    return [float(np.clip(v, 0.0, 1.0)) for v in gate_steps] or [1.0]


def chop_gate_pattern(  # pylint: disable=too-many-arguments,too-many-locals,too-many-branches
    audio_or_notes: np.ndarray | Sequence[Any],
    samples_per_bar: int,
    gate_steps: str | Sequence[int | float] = (1, 0, 1, 1, 0, 1, 1, 0, 1, 0, 1, 1, 0, 1, 0, 1),
    *,
    bars: int = 1,
    steps_per_bar: int = 16,
    duty_cycle: float = 0.74,
    attack_ms: float = 3.0,
    release_ms: float = 8.0,
    swing_intensity: float = 0.75,
    vowel_cycle: Sequence[str] = ("ah", "eh", "oh", "ee"),
    pitch_scoop_st: float = -3.0,
    drive: float = 1.6,
    seed: int = 5501,
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    """Rhythmic gate slicer & vocal-formant chop generator for Brazilian phonk hooks.

    Supports two modes:
    1. **Audio buffer gating:** Pass a NumPy mono/stereo audio array to slice and gate it
       rhythmically across ``gate_steps`` with Carioca micro-swing and click-free ramps.
    2. **Formant vocal chop synthesis:** Pass a sequence of note events
       ``(step, note_or_hz[, vowel[, velocity[, duration_steps[, pan]]]])`` or ``StepEvent``
       objects to synthesize percussive ``synth_baile_vocal_chop`` hooks aligned to
       ``carioca_groove_pocket``.
    """
    spb = max(1, int(samples_per_bar))
    sp_bar = max(1, int(steps_per_bar))
    gates = _parse_gate_steps(gate_steps)
    duty = float(np.clip(duty_cycle, 0.15, 0.98))
    atk_n = max(2, int(round(max(0.5, float(attack_ms)) * 0.001 * float(sample_rate))))
    rel_n = max(2, int(round(max(1.0, float(release_ms)) * 0.001 * float(sample_rate))))

    # Mode 1: Rhythmic gating/slicing of an existing audio buffer
    if isinstance(audio_or_notes, np.ndarray):
        stereo = to_stereo(np.asarray(audio_or_notes, dtype=np.float32))
        n_total = stereo.shape[0]
        if n_total == 0:
            return make_stereo_buffer(0)
        n_bars = max(1, int(np.ceil(n_total / float(spb))))
        total_steps = n_bars * sp_bar
        grid = carioca_groove_pocket(
            range(total_steps),
            spb,
            steps_per_bar=sp_bar,
            intensity=swing_intensity,
            jitter_ms=0.0,
            seed=seed,
            sample_rate=sample_rate,
        )
        step_len = max(8, spb // sp_bar)
        gate_env = np.zeros(n_total, dtype=np.float32)

        for step_idx, (pos, vel_m) in enumerate(grid):
            g_val = gates[step_idx % len(gates)]
            if g_val <= 1e-4 or pos >= n_total:
                continue
            win_len = min(n_total - pos, max(6, int(round(step_len * duty))))
            if win_len <= 2:
                continue
            win = np.full(win_len, g_val * vel_m, dtype=np.float32)
            a = min(atk_n, win_len // 3)
            r = min(rel_n, win_len // 3)
            if a >= 2:
                win[:a] *= 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, a, dtype=np.float32)))
            if r >= 2:
                win[-r:] *= 0.5 * (1.0 + np.cos(np.linspace(0.0, np.pi, r, dtype=np.float32)))
            gate_env[pos : pos + win_len] = np.maximum(gate_env[pos : pos + win_len], win)

        return (stereo * gate_env[:, np.newaxis]).astype(np.float32)

    # Mode 2: Synthesize gated vocal-formant chop phrases from note events
    n_bars = max(1, int(bars))
    total_samples = n_bars * spb
    buf = make_stereo_buffer(total_samples)
    events = list(audio_or_notes)
    if not events or total_samples == 0:
        return buf

    vowels = tuple(vowel_cycle) if vowel_cycle else ("ah",)
    step_s = (spb / float(sp_bar)) / float(sample_rate)

    for idx, ev in enumerate(events):
        if isinstance(ev, StepEvent):
            step = int(ev.step)
            note_val = ev.note_or_fn
            vowel = vowels[idx % len(vowels)]
            vel = float(ev.velocity)
            dur_steps = float(ev.duration_steps)
            pan = float(ev.pan)
        else:
            step = int(ev[0])
            note_val = ev[1]
            vowel = str(ev[2]) if len(ev) > 2 and ev[2] is not None else vowels[idx % len(vowels)]
            vel = float(ev[3]) if len(ev) > 3 else 1.0
            dur_steps = float(ev[4]) if len(ev) > 4 else 1.0
            pan = float(ev[5]) if len(ev) > 5 else (0.18 if idx % 2 else -0.18)

        g_val = gates[step % len(gates)]
        if g_val <= 1e-4:
            continue

        pos, pocket_vel = carioca_groove_pocket(
            [step],
            spb,
            steps_per_bar=sp_bar,
            intensity=swing_intensity,
            jitter_ms=1.0,
            seed=int(seed) + idx * 13,
            sample_rate=sample_rate,
        )[0]
        if pos >= total_samples:
            continue

        dur_s = max(0.045, dur_steps * step_s * duty)
        freq_hz = _resolve_pitch_hz(note_val)
        chop = synth_baile_vocal_chop(
            freq_hz,
            duration=dur_s,
            vowel=vowel,
            pitch_scoop_st=pitch_scoop_st,
            drive=drive,
            seed=int(seed) + idx * 37,
            sample_rate=sample_rate,
        )
        # Apply crisp gate micro-fades
        chop = _apply_micro_fades(
            chop,
            fade_in_ms=max(1.5, float(attack_ms)),
            fade_out_ms=max(3.0, float(release_ms)),
            sample_rate=sample_rate,
        )
        mix_into(buf, chop, pos, gain=vel * pocket_vel * g_val, pan=pan)

    return buf


# ---------------------------------------------------------------------------
# 19. Automated DJ Percussion Break Builder (`PercussionBreakSpec`, `PercussionBreakBuilder`)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PercussionBreakSpec:
    """Telemetry metadata for an automated 2-to-4 bar DJ percussion break cutout."""

    start_bar: int
    end_bar: int
    duration_bars: int
    start_sample: int
    end_sample: int
    stripped_tracks: tuple[str, ...]
    kind: str = "carioca_perc_break"


class PercussionBreakBuilder:  # pylint: disable=too-many-instance-attributes
    """Automated 2-to-4 bar DJ drum-break cutouts stripping bass/chords to tamborzao + cuica + chops."""

    def __init__(  # pylint: disable=too-many-arguments
        self,
        samples_per_bar: int,
        *,
        root_hz: float = 392.0,
        harmony: Optional[HarmonyTrack] = None,
        fade_ms: float = 12.0,
        seed: int = 5701,
        sample_rate: int = SAMPLE_RATE,
    ) -> None:
        self.samples_per_bar = max(1, int(samples_per_bar))
        self.root_hz = max(80.0, float(root_hz))
        self.harmony = harmony
        self.fade_ms = float(np.clip(fade_ms, 2.0, 50.0))
        self.seed = int(seed)
        self.sample_rate = int(sample_rate)

    def _tuned_pitch(self, semitone_offset: int, bar_number: int) -> float:
        base_midi = int(round(69.0 + 12.0 * np.log2(self.root_hz / 440.0))) + int(semitone_offset)
        if self.harmony is not None:
            base_midi = self.harmony.snap_to_harmony(base_midi, bar_number, mode="chord_or_scale")
        return midi_to_freq(base_midi)

    def build_break_fill(  # pylint: disable=too-many-arguments,too-many-locals
        self,
        bars: int = 2,
        *,
        include_cuica: bool = True,
        include_agogo: bool = True,
        include_vocal_chops: bool = True,
        bar_offset: int = 0,
    ) -> dict[str, np.ndarray]:
        """Synthesize a 2-to-4 bar pure tamborzao + cuica/agogo + vocal-chop DJ break fill."""
        n_bars = max(1, int(bars))
        total_samples = n_bars * self.samples_per_bar
        tamb_buf = make_stereo_buffer(total_samples)
        cuica_buf = make_stereo_buffer(total_samples)
        vocal_buf = make_stereo_buffer(total_samples)

        low_tom = synth_atabaque_tom(
            pitch_hz=98.0, duration=0.24, drive=1.65, seed=self.seed + 1, sample_rate=self.sample_rate
        )
        mid_tom = synth_atabaque_tom(
            pitch_hz=146.8, duration=0.20, drive=1.55, seed=self.seed + 2, sample_rate=self.sample_rate
        )
        snare_hit = synth_pancadao_snare(
            duration=0.19, drive=1.95, seed=self.seed + 3, sample_rate=self.sample_rate
        )

        # Classic syncopated tamborzao pattern (steps 0, 3, 6, 8, 12, 14) + final-bar roll
        for b in range(n_bars):
            bar_base_step = b * 16
            is_last_bar = b == (n_bars - 1)
            bar_num = bar_offset + b + 1

            # 1) Tamborzao + pancadao percussion core
            if not is_last_bar:
                tamb_steps = (
                    (0, low_tom, 1.00, -0.10),
                    (3, mid_tom, 0.94, 0.14),
                    (6, low_tom, 0.90, -0.12),
                    (8, snare_hit, 0.86, 0.04),
                    (11, mid_tom, 0.88, 0.18),
                    (12, low_tom, 0.96, -0.08),
                    (14, mid_tom, 0.92, 0.16),
                )
            else:
                # Final bar: driving 16th-note buildup stopping on step 14 (step 15 breath before drop!)
                tamb_steps = (
                    (0, low_tom, 1.00, -0.12),
                    (3, mid_tom, 0.94, 0.15),
                    (6, snare_hit, 0.88, 0.0),
                    (8, low_tom, 0.96, -0.10),
                    (9, mid_tom, 0.80, 0.12),
                    (10, snare_hit, 0.88, -0.06),
                    (11, mid_tom, 0.90, 0.16),
                    (12, snare_hit, 0.98, 0.0),
                    (13, snare_hit, 0.96, -0.08),
                    (14, snare_hit, 1.04, 0.08),
                )

            step_indices = [bar_base_step + s for s, _, _, _ in tamb_steps]
            pocket = carioca_groove_pocket(
                step_indices,
                self.samples_per_bar,
                intensity=0.95,
                jitter_ms=1.2,
                seed=self.seed + 100 + b,
                sample_rate=self.sample_rate,
            )
            for (pos, vel_m), (_, smp, g_val, pan) in zip(pocket, tamb_steps):
                if pos < total_samples:
                    mix_into(tamb_buf, smp, pos, gain=g_val * vel_m * 0.88, pan=pan)

            # 2) Cuica friction whoops/squeaks + two-tone Euclidean agogo bells
            if include_cuica:
                cuica_hits = (
                    (2, "cuica_whoop", 0, 5.0, 0.18, -0.28),
                    (7, "cuica_squeak", 3, 4.0, 0.12, 0.30),
                    (10, "cuica_whoop", 5, 5.0, 0.16, -0.22),
                )
                if is_last_bar:
                    cuica_hits = (
                        (2, "cuica_whoop", 0, 5.0, 0.16, -0.26),
                        (6, "cuica_squeak", 5, 7.0, 0.13, 0.28),
                        (12, "cuica_whoop", 7, 5.0, 0.18, 0.0),
                    )
                c_pocket = carioca_groove_pocket(
                    [bar_base_step + s for s, *_ in cuica_hits],
                    self.samples_per_bar,
                    intensity=0.85,
                    jitter_ms=1.0,
                    seed=self.seed + 200 + b,
                    sample_rate=self.sample_rate,
                )
                for c_idx, ((pos, vel_m), (_, c_style, semi, bend, dur_s, pan)) in enumerate(
                    zip(c_pocket, cuica_hits)
                ):
                    if pos < total_samples:
                        c_sig = synth_cuica_perc(
                            self._tuned_pitch(semi, bar_num),
                            duration=dur_s,
                            style=c_style,
                            bend_semitones=bend,
                            seed=self.seed + 300 + b * 17 + c_idx,
                            sample_rate=self.sample_rate,
                        )
                        mix_into(cuica_buf, c_sig, pos, gain=0.68 * vel_m, pan=pan)

            if include_agogo:
                agogo_steps = euclidean_pattern(5, 16, rotation=1)
                a_pocket = carioca_groove_pocket(
                    [bar_base_step + int(s) for s in agogo_steps if not (is_last_bar and int(s) >= 14)],
                    self.samples_per_bar,
                    intensity=0.90,
                    jitter_ms=0.8,
                    seed=self.seed + 400 + b,
                    sample_rate=self.sample_rate,
                )
                for a_idx, (pos, vel_m) in enumerate(a_pocket):
                    if pos < total_samples:
                        a_style = "agogo_high" if (a_idx % 2 == 1) else "agogo_low"
                        a_sig = synth_cuica_perc(
                            self._tuned_pitch(12, bar_num),
                            duration=0.13,
                            style=a_style,
                            agogo_interval_st=5.0,
                            seed=self.seed + 500 + b * 23 + a_idx,
                            sample_rate=self.sample_rate,
                        )
                        mix_into(
                            cuica_buf,
                            a_sig,
                            pos,
                            gain=0.46 * vel_m,
                            pan=0.34 if a_style == "agogo_high" else -0.30,
                        )

            # 3) Rhythmic hype vocal-formant chop fills
            if include_vocal_chops:
                if not is_last_bar:
                    v_events = [
                        (bar_base_step + 0, self._tuned_pitch(0, bar_num), "ah", 0.92, 1.5, -0.24),
                        (bar_base_step + 6, self._tuned_pitch(3, bar_num), "eh", 0.88, 1.2, 0.24),
                        (bar_base_step + 12, self._tuned_pitch(5, bar_num), "oh", 0.95, 1.5, -0.16),
                    ]
                else:
                    v_events = [
                        (bar_base_step + 0, self._tuned_pitch(3, bar_num), "eh", 0.92, 1.2, -0.22),
                        (bar_base_step + 4, self._tuned_pitch(5, bar_num), "oh", 0.94, 1.2, 0.22),
                        (bar_base_step + 8, self._tuned_pitch(7, bar_num), "ah", 0.98, 1.4, -0.15),
                        (bar_base_step + 12, self._tuned_pitch(10, bar_num), "ee", 1.02, 2.0, 0.0),
                    ]
                bar_voc = chop_gate_pattern(
                    v_events,
                    self.samples_per_bar,
                    gate_steps=(1,) * 16,
                    bars=n_bars,
                    duty_cycle=0.78,
                    swing_intensity=0.80,
                    pitch_scoop_st=-2.5,
                    drive=1.7,
                    seed=self.seed + 600 + b * 29,
                    sample_rate=self.sample_rate,
                )
                vocal_buf += bar_voc * np.float32(0.76)

        combined = soft_clip(
            tamb_buf * np.float32(0.88) + cuica_buf * np.float32(0.78) + vocal_buf * np.float32(0.80),
            drive=1.18,
        )
        return {
            "tamborzao": tamb_buf.astype(np.float32),
            "cuica_agogo": cuica_buf.astype(np.float32),
            "vocal_chops": vocal_buf.astype(np.float32),
            "combined": combined.astype(np.float32),
        }

    def apply_break(  # pylint: disable=too-many-arguments,too-many-locals
        self,
        stems: dict[str, np.ndarray],
        start_bar: int,
        end_bar: int,
        *,
        strip_tracks: Sequence[str] = ("sub_glide", "mid_growl", "funk_keys"),
        drum_target: str = "drums_carioca",
        perc_target: str = "perc_funk",
        vocal_target: str = "vocal_chops",
        strip_floor: float = 0.0,
        fill_gain: float = 0.92,
        keep_drums_duck: float = 0.24,
    ) -> PercussionBreakSpec:
        """Strip bass/chords across ``[start_bar, end_bar]`` (1-based) and inject pure DJ break fills."""
        sb = max(1, int(start_bar))
        eb = max(sb, int(end_bar))
        dur_bars = eb - sb + 1
        s0 = (sb - 1) * self.samples_per_bar
        s1 = eb * self.samples_per_bar
        seg_len = max(0, s1 - s0)

        fade_n = min(seg_len // 6, max(4, int(round(self.fade_ms * 0.001 * float(self.sample_rate)))))
        floor = float(np.clip(strip_floor, 0.0, 1.0))

        def _duck_mask(length: int, floor_val: float) -> np.ndarray:
            mask = np.full(length, floor_val, dtype=np.float32)
            if fade_n >= 2 and length >= 2 * fade_n:
                down = 1.0 - (1.0 - floor_val) * (
                    0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, fade_n, dtype=np.float32)))
                )
                mask[:fade_n] = down
                mask[-fade_n:] = down[::-1]
            return mask

        stripped: list[str] = []
        for t_name in strip_tracks:
            if t_name not in stems:
                continue
            arr = stems[t_name]
            c0 = min(arr.shape[0], s0)
            c1 = min(arr.shape[0], s1)
            if c1 > c0:
                m = _duck_mask(c1 - c0, floor)
                if arr.ndim == 2:
                    arr[c0:c1] *= m[:, np.newaxis]
                else:
                    arr[c0:c1] *= m
                stripped.append(t_name)

        fills = self.build_break_fill(bars=dur_bars, bar_offset=sb - 1)
        fg = np.float32(fill_gain)

        if drum_target in stems:
            arr = stems[drum_target]
            c0 = min(arr.shape[0], s0)
            c1 = min(arr.shape[0], s1)
            if c1 > c0:
                dm = _duck_mask(c1 - c0, float(np.clip(keep_drums_duck, 0.0, 1.0)))
                arr[c0:c1] *= dm[:, np.newaxis] if arr.ndim == 2 else dm
                arr[c0:c1] += fills["tamborzao"][: c1 - c0] * fg

        if perc_target in stems:
            arr = stems[perc_target]
            c0 = min(arr.shape[0], s0)
            c1 = min(arr.shape[0], s1)
            if c1 > c0:
                pm = _duck_mask(c1 - c0, 0.20)
                arr[c0:c1] *= pm[:, np.newaxis] if arr.ndim == 2 else pm
                arr[c0:c1] += fills["cuica_agogo"][: c1 - c0] * fg

        if vocal_target in stems:
            arr = stems[vocal_target]
            c0 = min(arr.shape[0], s0)
            c1 = min(arr.shape[0], s1)
            if c1 > c0:
                vm = _duck_mask(c1 - c0, 0.15)
                arr[c0:c1] *= vm[:, np.newaxis] if arr.ndim == 2 else vm
                arr[c0:c1] += fills["vocal_chops"][: c1 - c0] * fg

        return PercussionBreakSpec(
            start_bar=sb,
            end_bar=eb,
            duration_bars=dur_bars,
            start_sample=s0,
            end_sample=s1,
            stripped_tracks=tuple(stripped),
        )


# ---------------------------------------------------------------------------
# 20. Synchronized Multi-Parameter Macro Automation (`EnvelopeMorphMacro`)
# ---------------------------------------------------------------------------


class EnvelopeMorphMacro:  # pylint: disable=too-many-instance-attributes
    """Synchronized 4-to-16 bar multi-parameter automation macro for dark evolving patterns.

    Generates phase-aligned per-sample automation curves for filter cutoff (Hz), saturation
    drive, bitcrush grit, and stereo width so repeating synth-bass and pad patterns evolve
    menacingly across multi-bar phrases.
    """

    def __init__(  # pylint: disable=too-many-arguments
        self,
        samples_per_bar: int,
        *,
        cutoff_range: tuple[float, float] = (320.0, 920.0),
        drive_range: tuple[float, float] = (1.45, 3.25),
        grit_range: tuple[float, float] = (0.04, 0.42),
        width_range: tuple[float, float] = (0.85, 1.42),
        seed: int = 6301,
        sample_rate: int = SAMPLE_RATE,
    ) -> None:
        self.samples_per_bar = max(1, int(samples_per_bar))
        self.cutoff_range = (max(60.0, float(cutoff_range[0])), max(60.0, float(cutoff_range[1])))
        self.drive_range = (max(0.5, float(drive_range[0])), max(0.5, float(drive_range[1])))
        self.grit_range = (
            float(np.clip(grit_range[0], 0.0, 1.0)),
            float(np.clip(grit_range[1], 0.0, 1.0)),
        )
        self.width_range = (
            float(np.clip(width_range[0], 0.0, 2.0)),
            float(np.clip(width_range[1], 0.0, 2.0)),
        )
        self.seed = int(seed)
        self.sample_rate = int(sample_rate)

    def generate(
        self,
        bars: int = 8,
        *,
        shape: str = "tension",
        cycles: float = 1.0,
        phase_offset: float = 0.0,
    ) -> dict[str, np.ndarray]:
        """Generate synchronized multi-parameter automation curves across ``bars``."""
        n = max(1, int(bars)) * self.samples_per_bar
        u = np.linspace(0.0, 1.0, n, dtype=np.float64)
        mode = str(shape).strip().lower()
        cyc = max(0.25, float(cycles))

        if mode == "ramp":
            w = 0.5 * (1.0 - np.cos(np.pi * u))
        elif mode == "tension":
            # Sinister slow-burn acceleration culminating at phrase end
            w = np.power(u, 1.65)
        elif mode == "arch":
            w = np.sin(np.pi * np.mod(u * cyc + float(phase_offset), 1.0)) ** 1.2
        elif mode == "pulse":
            macro = 0.5 * (1.0 - np.cos(np.pi * u))
            bar_ripple = 0.5 * (1.0 - np.cos(2.0 * np.pi * u * max(1.0, float(bars) * 0.5)))
            w = np.clip(0.74 * macro + 0.26 * bar_ripple, 0.0, 1.0)
        elif mode == "decay":
            w = 1.0 - 0.5 * (1.0 - np.cos(np.pi * u))
        else:
            raise ValueError(
                f"Unknown macro shape {shape!r}; expected 'tension', 'ramp', 'arch', 'pulse', or 'decay'"
            )

        c0, c1 = self.cutoff_range
        d0, d1 = self.drive_range
        g0, g1 = self.grit_range
        w0, w1 = self.width_range

        cutoff_hz = (c0 * np.power(c1 / c0, w)).astype(np.float32)
        drive = (d0 + (d1 - d0) * w).astype(np.float32)
        grit = (g0 + (g1 - g0) * np.power(w, 1.25)).astype(np.float32)
        width = (w0 + (w1 - w0) * w).astype(np.float32)

        return {
            "progress": w.astype(np.float32),
            "cutoff_hz": cutoff_hz,
            "drive": drive,
            "bitcrush_grit": grit,
            "stereo_width": width,
        }

    def apply(  # pylint: disable=too-many-arguments,too-many-locals
        self,
        audio: np.ndarray,
        curves: dict[str, np.ndarray],
        *,
        sub_mono_hz: float = 120.0,
        crush_bits: int = 6,
        crush_decimate: int = 3,
        sample_rate: Optional[int] = None,
    ) -> np.ndarray:
        """Apply synchronized cutoff, drive, bitcrush grit & stereo-width curves to stereo audio."""
        sr = int(sample_rate) if sample_rate is not None else self.sample_rate
        stereo = to_stereo(np.asarray(audio, dtype=np.float32))
        n = stereo.shape[0]
        if n == 0:
            return make_stereo_buffer(0)

        def _align(arr: Optional[np.ndarray], default_val: float) -> np.ndarray:
            if arr is None or arr.size == 0:
                return np.full(n, default_val, dtype=np.float32)
            flat = np.asarray(arr, dtype=np.float32).ravel()
            if flat.shape[0] == n:
                return flat
            x_dst = np.linspace(0.0, float(flat.shape[0] - 1), n, dtype=np.float64)
            return np.interp(x_dst, np.arange(flat.shape[0], dtype=np.float64), flat).astype(np.float32)

        cutoff_c = _align(curves.get("cutoff_hz"), self.cutoff_range[1])
        drive_c = _align(curves.get("drive"), self.drive_range[0])
        grit_c = np.clip(_align(curves.get("bitcrush_grit"), 0.0), 0.0, 1.0)
        width_c = np.clip(_align(curves.get("stereo_width"), 1.0), 0.0, 2.0)

        # 1) Time-varying lowpass filter following cutoff_c in smooth 4-bar or 1-bar segments
        c_min = float(np.min(cutoff_c))
        c_max = float(np.max(cutoff_c))
        work = stereo.copy()
        if c_min < sr * 0.42:
            seg_step = max(2048, self.samples_per_bar // 4)
            for s0 in range(0, n, seg_step):
                s1 = min(n, s0 + seg_step)
                f_start = float(cutoff_c[s0])
                f_end = float(cutoff_c[s1 - 1])
                if abs(f_end - f_start) < 2.0:
                    work[s0:s1] = lowpass_filter(work[s0:s1], f_start, order=2, sample_rate=sr)
                else:
                    work[s0:s1] = lowpass_sweep(work[s0:s1], f_start, f_end, order=2, sample_rate=sr)

        # 2) Continuous drive ramp saturation
        if float(np.max(drive_c)) > 1.02:
            work = drive_ramp(work, drive_c, sample_rate=sr)

        # 3) Blended bitcrush grit automation
        if float(np.max(grit_c)) > 1e-4:
            crushed = bitcrush(
                work, bits=max(3, int(crush_bits)), decimate=max(1, int(crush_decimate))
            )
            crushed = lowpass_filter(
                crushed, cutoff_hz=min(6200.0, max(1800.0, c_max * 2.4)), order=2, sample_rate=sr
            )
            gm = grit_c[:, np.newaxis]
            work = (work * (np.float32(1.0) - gm * np.float32(0.45)) + crushed * gm).astype(np.float32)

        # 4) Phase-safe Mid/Side stereo width automation keeping < sub_mono_hz strictly mono
        if float(np.max(np.abs(width_c - 1.0))) > 1e-3:
            low, mid, high = multiband_split(
                work, low_hz=max(40.0, float(sub_mono_hz)), high_hz=2600.0, order=2, sample_rate=sr
            )
            low_mono = (0.5 * (low[:, 0] + low[:, 1])).astype(np.float32)
            low_st = np.column_stack((low_mono, low_mono))
            upper = (mid + high).astype(np.float32)
            u_mid = 0.5 * (upper[:, 0] + upper[:, 1])
            u_side = 0.5 * (upper[:, 0] - upper[:, 1]) * width_c
            upper_st = np.column_stack((u_mid + u_side, u_mid - u_side)).astype(np.float32)
            work = (low_st + upper_st).astype(np.float32)

        return work.astype(np.float32)


# ---------------------------------------------------------------------------
# 21. Surgical Choppy Dark Phonk Bass Sequencer (`ChopBassNote`, `ChopBassSequencer`)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ChopBassNote:
    """Single surgical dark-phonk chop bass event with explicit silence gap & end-of-note morph."""

    step: float
    note: Any
    duration_steps: float = 1.5
    velocity: float = 1.0
    gate_gap_ms: Optional[float] = None
    cutoff_start_hz: Optional[float] = None
    cutoff_end_hz: Optional[float] = None
    drive_start: Optional[float] = None
    drive_end: Optional[float] = None
    pitch_snarl_st: float = 0.0


def _coerce_chop_note(item: Any) -> ChopBassNote:
    """Coerce a ChopBassNote or compact tuple into a ChopBassNote instance."""
    if isinstance(item, ChopBassNote):
        return item
    if isinstance(item, (tuple, list)) and len(item) >= 2:
        step = float(item[0])
        note = item[1]
        dur = float(item[2]) if len(item) > 2 else 1.5
        vel = float(item[3]) if len(item) > 3 else 1.0
        gap_ms = float(item[4]) if len(item) > 4 and item[4] is not None else None
        snarl_st = float(item[5]) if len(item) > 5 and item[5] is not None else 0.0
        return ChopBassNote(
            step=step,
            note=note,
            duration_steps=dur,
            velocity=vel,
            gate_gap_ms=gap_ms,
            pitch_snarl_st=snarl_st,
        )
    raise TypeError(f"Unsupported ChopBassNote item: {item!r}")


class ChopBassSequencer:  # pylint: disable=too-many-instance-attributes
    """Surgical, choppy dark phonk synth bass engine with razor silence gaps & per-step morphs.

    Renders strictly mono ``< 115 Hz`` sub punches (``render_sub``) and heavily synthetic
    saturated ``120-750 Hz`` synth-bass stabs (``render_mid_growl``) with explicit inter-note
    ``gate_gap_ms`` (15-45 ms) dead-stop silence windows and per-step end-of-note cutoff,
    saturation drive, and downward pitch-snarl morphs.
    """

    def __init__(  # pylint: disable=too-many-arguments
        self,
        samples_per_bar: int,
        *,
        steps_per_bar: int = 16,
        default_gate_gap_ms: float = 28.0,
        punch_hz: float = 96.0,
        punch_ms: float = 16.0,
        sub_cutoff_hz: float = 115.0,
        mid_hp_hz: float = 120.0,
        mid_lp_hz: float = 750.0,
        base_drive: float = 2.8,
        detune_cents: float = 8.5,
        seed: int = 6201,
        sample_rate: int = SAMPLE_RATE,
    ) -> None:
        self.samples_per_bar = max(1, int(samples_per_bar))
        self.steps_per_bar = max(1, int(steps_per_bar))
        self.default_gate_gap_ms = float(np.clip(default_gate_gap_ms, 15.0, 45.0))
        self.punch_hz = max(0.0, float(punch_hz))
        self.punch_ms = max(0.0, float(punch_ms))
        self.sub_cutoff_hz = float(sub_cutoff_hz)
        self.mid_hp_hz = max(60.0, float(mid_hp_hz))
        self.mid_lp_hz = max(self.mid_hp_hz + 80.0, float(mid_lp_hz))
        self.base_drive = max(0.6, float(base_drive))
        self.detune_cents = max(0.0, float(detune_cents))
        self.seed = int(seed)
        self.sample_rate = int(sample_rate)

    def _plan_spans(
        self,
        notes: Sequence[Any],
        total_samples: int,
    ) -> list[tuple[int, int, ChopBassNote, float]]:
        """Plan exact non-overlapping active note spans enforcing inter-note gate_gap_ms."""
        if total_samples <= 0 or not notes:
            return []
        parsed = sorted((_coerce_chop_note(item) for item in notes), key=lambda n: n.step)
        raw_spans: list[tuple[int, int, ChopBassNote, float]] = []
        for note_obj in parsed:
            s0 = max(
                0,
                int(round((note_obj.step / float(self.steps_per_bar)) * float(self.samples_per_bar))),
            )
            dur_n = max(
                16,
                int(
                    round(
                        (max(0.125, note_obj.duration_steps) / float(self.steps_per_bar))
                        * float(self.samples_per_bar)
                    )
                ),
            )
            s1 = min(total_samples, s0 + dur_n)
            if s0 < total_samples and s1 > s0:
                raw_spans.append((s0, s1, note_obj, _resolve_pitch_hz(note_obj.note)))

        min_active = max(16, int(round(0.020 * float(self.sample_rate))))
        planned: list[tuple[int, int, ChopBassNote, float]] = []
        for idx, (s0, s1_raw, note_obj, f_hz) in enumerate(raw_spans):
            next_s0 = raw_spans[idx + 1][0] if idx + 1 < len(raw_spans) else total_samples
            slot_end = min(s1_raw, next_s0) if next_s0 > s0 else s1_raw
            gap_ms = (
                self.default_gate_gap_ms
                if note_obj.gate_gap_ms is None
                else float(np.clip(note_obj.gate_gap_ms, 0.0, 120.0))
            )
            gap_n = int(round(gap_ms * 0.001 * float(self.sample_rate)))
            # Carve explicit dead-stop silence gap at the end of every note slot
            if slot_end - s0 > min_active + gap_n:
                s_active_end = slot_end - gap_n
            else:
                s_active_end = max(s0 + min(min_active, slot_end - s0), slot_end - gap_n // 2)
            s_active_end = max(s0 + 8, min(slot_end, s_active_end))
            planned.append((s0, s_active_end, note_obj, f_hz))
        return planned

    def _apply_cutouts(
        self,
        buf: np.ndarray,
        cutouts_samples: Optional[Sequence[tuple[int, int]]],
    ) -> None:
        """Apply click-free dead-stop structural cutouts in-place."""
        if not cutouts_samples:
            return
        n = buf.shape[0]
        fade_n = max(4, int(round(0.003 * float(self.sample_rate))))
        for c0_raw, c1_raw in cutouts_samples:
            c0 = max(0, min(n, int(c0_raw)))
            c1 = max(c0, min(n, int(c1_raw)))
            if c1 <= c0:
                continue
            pre_f = min(c0, fade_n)
            if pre_f >= 2:
                ramp_dn = 0.5 * (1.0 + np.cos(np.linspace(0.0, np.pi, pre_f, dtype=np.float32)))
                if buf.ndim == 2:
                    buf[c0 - pre_f : c0] *= ramp_dn[:, np.newaxis]
                else:
                    buf[c0 - pre_f : c0] *= ramp_dn
            buf[c0:c1] = 0.0
            post_f = min(n - c1, fade_n)
            if post_f >= 2:
                ramp_up = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, post_f, dtype=np.float32)))
                if buf.ndim == 2:
                    buf[c1 : c1 + post_f] *= ramp_up[:, np.newaxis]
                else:
                    buf[c1 : c1 + post_f] *= ramp_up

    def _note_gate_envelope(self, seg_len: int, velocity: float) -> np.ndarray:
        """Build a tight punchy gate envelope with 2.5 ms Hann edges so notes stop dead."""
        vel = float(np.clip(velocity, 0.08, 1.30))
        env = np.full(seg_len, vel, dtype=np.float32)
        atk_n = min(seg_len // 3, max(4, int(round(0.0028 * float(self.sample_rate)))))
        rel_n = min(seg_len // 3, max(4, int(round(0.0032 * float(self.sample_rate)))))
        if atk_n >= 2:
            env[:atk_n] *= 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, atk_n, dtype=np.float32)))
        if rel_n >= 2:
            env[-rel_n:] *= 0.5 * (1.0 + np.cos(np.linspace(0.0, np.pi, rel_n, dtype=np.float32)))
        return env

    def _build_note_freq_curve(
        self,
        f_hz: float,
        seg_len: int,
        pitch_snarl_st: float,
    ) -> np.ndarray:
        """Build instantaneous frequency curve with beater punch & optional end-of-note pitch snarl."""
        t = np.arange(seg_len, dtype=np.float64) / float(self.sample_rate)
        f_curve = np.full(seg_len, float(f_hz), dtype=np.float64)

        if self.punch_hz > f_hz and self.punch_ms > 0.5:
            p_s = self.punch_ms * 0.001
            f_curve += (self.punch_hz - f_hz) * np.exp(-t / max(0.002, p_s * 0.28))

        if abs(pitch_snarl_st) > 1e-3 and seg_len >= 16:
            # Snarl engages cleanly across the final 38% of each note for aggressive chop tail
            u = np.linspace(0.0, 1.0, seg_len, dtype=np.float64)
            tail_u = np.clip((u - 0.62) / 0.38, 0.0, 1.0)
            snarl_shape = tail_u * tail_u * (3.0 - 2.0 * tail_u)
            f_curve *= np.power(2.0, (float(pitch_snarl_st) * snarl_shape) / 12.0)

        return f_curve

    def render_sub(  # pylint: disable=too-many-locals
        self,
        notes: Sequence[Any],
        bars: int = 1,
        *,
        mono_stereo: bool = True,
        cutouts_samples: Optional[Sequence[tuple[int, int]]] = None,
    ) -> np.ndarray:
        """Render strictly mono (< ``sub_cutoff_hz``) surgical sub-bass punches with dead gaps."""
        total_samples = max(0, int(bars)) * self.samples_per_bar
        if total_samples == 0:
            return make_stereo_buffer(0) if mono_stereo else np.zeros(0, dtype=np.float32)

        spans = self._plan_spans(notes, total_samples)
        sub_mono = np.zeros(total_samples, dtype=np.float32)
        if not spans:
            return make_stereo_buffer(total_samples) if mono_stereo else sub_mono

        for s0, s1, note_obj, f_hz in spans:
            seg_len = s1 - s0
            f_curve = self._build_note_freq_curve(f_hz, seg_len, note_obj.pitch_snarl_st)
            phase = np.cumsum(f_curve) / float(self.sample_rate)
            sine = np.sin(2.0 * np.pi * phase)
            tri = 4.0 * np.abs((phase % 1.0) - 0.5) - 1.0
            raw = (0.86 * sine + 0.14 * tri).astype(np.float32)
            # Filter inside the note span, then apply razor gate envelope so inter-note gap is 0.0
            sub_filt = lowpass_filter(
                raw, cutoff_hz=self.sub_cutoff_hz, order=4, sample_rate=self.sample_rate
            )
            env = self._note_gate_envelope(seg_len, note_obj.velocity)
            note_sig = soft_clip(sub_filt * env, drive=1.22) * np.float32(0.95)
            # Re-zero final sample edges cleanly after soft_clip
            sub_mono[s0:s1] = note_sig * (env > 0.0).astype(np.float32)

        self._apply_cutouts(sub_mono, cutouts_samples)
        if not mono_stereo:
            return sub_mono.astype(np.float32)
        return np.column_stack((sub_mono, sub_mono)).astype(np.float32)

    def render_mid_growl(  # pylint: disable=too-many-arguments,too-many-locals
        self,
        notes: Sequence[Any],
        bars: int = 1,
        *,
        hp_hz: Optional[float] = None,
        lp_hz: Optional[float] = None,
        base_drive: Optional[float] = None,
        detune_cents: Optional[float] = None,
        macro_curves: Optional[dict[str, np.ndarray]] = None,
        cutouts_samples: Optional[Sequence[tuple[int, int]]] = None,
    ) -> np.ndarray:
        """Render heavily synthetic, choppy 120-750 Hz dark phonk synth bass with step morphs."""
        total_samples = max(0, int(bars)) * self.samples_per_bar
        buf = make_stereo_buffer(total_samples)
        if total_samples == 0:
            return buf

        spans = self._plan_spans(notes, total_samples)
        if not spans:
            return buf

        hp = float(hp_hz) if hp_hz is not None else self.mid_hp_hz
        lp = float(lp_hz) if lp_hz is not None else self.mid_lp_hz
        drv_default = float(base_drive) if base_drive is not None else self.base_drive
        det_cents = float(detune_cents) if detune_cents is not None else self.detune_cents
        det_ratio = 2.0 ** (det_cents / 1200.0)
        rng = np.random.default_rng(self.seed)

        # Track exact active mask so macro automation never bleeds reverb/filter ring into gaps
        gap_mask = np.zeros(total_samples, dtype=np.float32)

        for idx, (s0, s1, note_obj, f_hz) in enumerate(spans):
            seg_len = s1 - s0
            f_curve = self._build_note_freq_curve(f_hz, seg_len, note_obj.pitch_snarl_st)
            u = np.linspace(0.0, 1.0, seg_len, dtype=np.float64)

            p_off = float(rng.uniform(0.0, 0.25)) if idx > 0 else 0.0
            p_l = p_off + np.cumsum((f_curve * (1.0 / det_ratio)) / float(self.sample_rate))
            p_r = p_off + np.cumsum((f_curve * det_ratio) / float(self.sample_rate))
            p_oct = np.cumsum((f_curve * 2.0) / float(self.sample_rate))

            # Synthetic dark phonk waveform: biting saw + morphing narrow PWM + FM fold grit
            pw_curve = 0.24 + 0.16 * u
            saw_l = 2.0 * (p_l % 1.0) - 1.0
            saw_r = 2.0 * (p_r % 1.0) - 1.0
            pwm_l = np.where((p_l % 1.0) < pw_curve, 1.0, -1.0)
            pwm_r = np.where((p_r % 1.0) < pw_curve, 1.0, -1.0)
            oct_rasp = np.sin(2.0 * np.pi * p_oct + 1.4 * np.sin(4.0 * np.pi * p_oct)) * 0.34

            raw_st = np.column_stack(
                (
                    (0.48 * saw_l + 0.34 * pwm_l + oct_rasp).astype(np.float32),
                    (0.48 * saw_r + 0.34 * pwm_r + oct_rasp).astype(np.float32),
                )
            )

            # Per-step cutoff morph (start_hz -> end_hz, modulated by optional macro_curves)
            macro_c_scale = 1.0
            macro_d_scale = 1.0
            if macro_curves is not None:
                c_arr = macro_curves.get("cutoff_hz")
                if c_arr is not None and c_arr.size > 0:
                    c_idx = min(c_arr.size - 1, s0)
                    macro_c_scale = float(c_arr[c_idx]) / max(100.0, lp)
                d_arr = macro_curves.get("drive")
                if d_arr is not None and d_arr.size > 0:
                    d_idx = min(d_arr.size - 1, s0)
                    macro_d_scale = float(d_arr[d_idx]) / max(0.5, drv_default)

            c0 = float(
                note_obj.cutoff_start_hz
                if note_obj.cutoff_start_hz is not None
                else lp * 0.72 * np.clip(macro_c_scale, 0.55, 1.35)
            )
            c1 = float(
                note_obj.cutoff_end_hz
                if note_obj.cutoff_end_hz is not None
                else lp * 1.05 * np.clip(macro_c_scale, 0.55, 1.35)
            )
            c0 = float(np.clip(c0, hp + 60.0, min(1600.0, lp * 1.45)))
            c1 = float(np.clip(c1, hp + 60.0, min(1800.0, lp * 1.65)))

            band = highpass_filter(raw_st, cutoff_hz=hp, order=3, sample_rate=self.sample_rate)
            band = lowpass_sweep(band, start_hz=c0, end_hz=c1, order=2, sample_rate=self.sample_rate)
            band = resonant_lowpass(
                band, cutoff_hz=min(lp * 1.15, max(c0, c1)), resonance=0.38, sample_rate=self.sample_rate
            )

            # Per-step end-of-note saturation drive morph
            d0 = float(
                note_obj.drive_start
                if note_obj.drive_start is not None
                else drv_default * np.clip(macro_d_scale, 0.65, 1.45)
            )
            d1 = float(
                note_obj.drive_end
                if note_obj.drive_end is not None
                else (d0 * 1.32 if abs(note_obj.pitch_snarl_st) > 1e-3 else d0 * 1.12)
            )
            d_curve = np.linspace(max(0.6, d0), max(0.6, d1), seg_len, dtype=np.float32)
            driven = drive_ramp(band, d_curve, sample_rate=self.sample_rate)
            # Re-assert strict HPF after saturation so sub_chop (<115 Hz) stays clean
            clean_mid = highpass_filter(driven, cutoff_hz=hp, order=2, sample_rate=self.sample_rate)

            env = self._note_gate_envelope(seg_len, note_obj.velocity)
            buf[s0:s1] = (clean_mid * env[:, np.newaxis] * np.float32(0.86)).astype(np.float32)
            gap_mask[s0:s1] = np.where(env > 0.0, 1.0, 0.0).astype(np.float32)

        # Optional EnvelopeMorphMacro grit & stereo-width evolution while preserving dead gaps
        if macro_curves is not None:
            grit_c = macro_curves.get("bitcrush_grit")
            if grit_c is not None and grit_c.size > 0 and float(np.max(grit_c)) > 1e-4:
                x_dst = np.linspace(0.0, float(grit_c.size - 1), total_samples, dtype=np.float64)
                grit_aligned = np.interp(
                    x_dst, np.arange(grit_c.size, dtype=np.float64), grit_c.ravel()
                ).astype(np.float32)
                crushed = bitcrush(buf, bits=6, decimate=3)
                crushed = highpass_filter(
                    lowpass_filter(crushed, cutoff_hz=min(1400.0, lp * 1.8), order=2, sample_rate=self.sample_rate),
                    cutoff_hz=hp,
                    order=2,
                    sample_rate=self.sample_rate,
                )
                gm = np.clip(grit_aligned, 0.0, 0.65)[:, np.newaxis]
                buf = (buf * (np.float32(1.0) - gm * np.float32(0.35)) + crushed * gm).astype(
                    np.float32
                )
            width_c = macro_curves.get("stereo_width")
            if width_c is not None and width_c.size > 0:
                x_dst = np.linspace(0.0, float(width_c.size - 1), total_samples, dtype=np.float64)
                w_aligned = np.clip(
                    np.interp(x_dst, np.arange(width_c.size, dtype=np.float64), width_c.ravel()),
                    0.3,
                    1.8,
                ).astype(np.float32)
                mid_sig = 0.5 * (buf[:, 0] + buf[:, 1])
                side_sig = 0.5 * (buf[:, 0] - buf[:, 1]) * w_aligned
                buf = np.column_stack((mid_sig + side_sig, mid_sig - side_sig)).astype(np.float32)

        # Re-enforce exact 0.0 dead-stop silence in inter-note gaps
        buf *= gap_mask[:, np.newaxis]
        self._apply_cutouts(buf, cutouts_samples)
        return buf.astype(np.float32)

    def render(
        self,
        notes: Sequence[Any],
        bars: int = 1,
        *,
        mode: str = "sub",
        macro_curves: Optional[dict[str, np.ndarray]] = None,
        cutouts_samples: Optional[Sequence[tuple[int, int]]] = None,
    ) -> np.ndarray:
        """Render ``'sub'`` or ``'mid'`` choppy dark phonk bass buffer."""
        if mode == "mid":
            return self.render_mid_growl(
                notes, bars=bars, macro_curves=macro_curves, cutouts_samples=cutouts_samples
            )
        return self.render_sub(notes, bars=bars, cutouts_samples=cutouts_samples)


# ---------------------------------------------------------------------------
# 22. Hardware-Style Rapid Chiptune Arpeggiator (`ChipArpSequencer`)
# ---------------------------------------------------------------------------

_ARP_DIVISIONS_PER_BAR: dict[str, int] = {
    "1/16": 16,
    "1/16T": 24,
    "1/32": 32,
    "1/32T": 48,
    "1/64": 64,
}


def _resolve_midi_note(note: Any) -> int:
    """Resolve a MIDI int or note string ('D5') into an integer MIDI number."""
    if isinstance(note, (int, np.integer)):
        return int(note)
    if isinstance(note, str):
        return note_to_midi(note)
    raise TypeError(f"Expected MIDI int or note name string; got {type(note).__name__}")


def _chord_span_to_midi_notes(span: ChordSpan, octave: int = 5) -> tuple[int, ...]:
    """Expand a ChordSpan's pitch classes into an ascending chord voicing around ``octave``."""
    base_c = (int(octave) + 1) * 12
    pcs = span.chord_tones if span.chord_tones else span.scale_tones[:3]
    if not pcs:
        return (base_c, base_c + 4, base_c + 7)
    notes = sorted(base_c + int(pc) for pc in pcs)
    return tuple(notes)


def _chip_polyblep(frac: np.ndarray, dt: np.ndarray) -> np.ndarray:
    """Lightweight vectorized 2-sample PolyBLEP residual for click-free rapid chip arps."""
    safe_dt = np.maximum(1e-7, dt)
    out = np.zeros_like(frac, dtype=np.float64)
    m0 = frac < safe_dt
    if np.any(m0):
        t = frac[m0] / safe_dt[m0]
        out[m0] = t + t - t * t - 1.0
    m1 = frac > (1.0 - safe_dt)
    if np.any(m1):
        t = (frac[m1] - 1.0) / safe_dt[m1]
        out[m1] = t * t + t + t + 1.0
    return out


class ChipArpSequencer:  # pylint: disable=too-many-instance-attributes
    """Hardware-style rapid chord arpeggiator (30-60 Hz or 1/32-1/64 synced) with continuous phase.

    Cycles chord intervals cleanly through a single phase-continuous variable-duty pulse
    oscillator (12.5%, 25%, or 50% duty) for classic 8-bit/16-bit broken-chord sparkle.
    """

    def __init__(  # pylint: disable=too-many-arguments
        self,
        samples_per_bar: int,
        *,
        rate_hz: Optional[float] = 45.0,
        division: Optional[str] = None,
        duty: float = 0.25,
        pattern: str = "up",
        octave_span: int = 1,
        attack_s: float = 0.003,
        release_s: float = 0.022,
        cutoff_hz: float = 9800.0,
        seed: int = 7301,
        sample_rate: int = SAMPLE_RATE,
    ) -> None:
        self.samples_per_bar = max(32, int(samples_per_bar))
        self.rate_hz = float(np.clip(rate_hz, 8.0, 120.0)) if rate_hz is not None else None
        self.division = division
        self.duty = float(np.clip(duty, 0.08, 0.92))
        self.pattern = str(pattern).strip().lower()
        self.octave_span = max(1, min(2, int(octave_span)))
        self.attack_s = max(0.0008, float(attack_s))
        self.release_s = max(0.004, float(release_s))
        self.cutoff_hz = float(np.clip(cutoff_hz, 1200.0, float(sample_rate) * 0.44))
        self.seed = int(seed)
        self.sample_rate = int(sample_rate)

    def _resolve_tick_samples(
        self,
        rate_hz: Optional[float],
        division: Optional[str],
    ) -> int:
        """Compute exact integer sample length of one hardware arp tick."""
        div = division if division is not None else self.division
        if div is not None:
            key = str(div).strip().upper()
            if key not in _ARP_DIVISIONS_PER_BAR:
                valid = ", ".join(sorted(_ARP_DIVISIONS_PER_BAR))
                raise ValueError(f"Unknown arp division {div!r}; expected one of: {valid}")
            return max(16, self.samples_per_bar // _ARP_DIVISIONS_PER_BAR[key])
        hz = float(rate_hz) if rate_hz is not None else (self.rate_hz or 45.0)
        hz = float(np.clip(hz, 8.0, 120.0))
        return max(16, int(round(float(self.sample_rate) / hz)))

    def _order_freqs(
        self,
        chord_notes: Sequence[Any],
        pattern: str,
        octave_span: int,
        rng: np.random.Generator,
    ) -> list[float]:
        """Build ordered arpeggio frequency cycle from chord notes."""
        base_freqs = sorted({_resolve_pitch_hz(n) for n in chord_notes if n is not None})
        if not base_freqs:
            return []
        expanded = list(base_freqs)
        if octave_span >= 2:
            expanded.extend(f * 2.0 for f in base_freqs)

        pat = pattern.strip().lower()
        if pat == "up":
            return expanded
        if pat == "down":
            return list(reversed(expanded))
        if pat in ("up_down", "ping_pong"):
            if len(expanded) <= 2:
                return expanded
            return expanded + list(reversed(expanded[1:-1]))
        if pat == "random":
            idx = rng.permutation(len(expanded))
            return [expanded[int(i)] for i in idx]
        raise ValueError(
            f"Unknown arp pattern {pattern!r}; expected 'up', 'down', 'up_down', 'ping_pong', or 'random'"
        )

    def render_chord(  # pylint: disable=too-many-arguments,too-many-locals
        self,
        chord_notes: Sequence[Any],
        duration_samples: int,
        *,
        pattern: Optional[str] = None,
        duty: Optional[float] = None,
        rate_hz: Optional[float] = None,
        division: Optional[str] = None,
        velocity: float = 1.0,
        pan: float = 0.0,
        octave_span: Optional[int] = None,
        seed_offset: int = 0,
    ) -> np.ndarray:
        """Render a phase-continuous rapid chiptune chord arpeggio into a stereo buffer."""
        n = max(0, int(duration_samples))
        if n == 0 or not chord_notes:
            return make_stereo_buffer(n)

        pat = pattern if pattern is not None else self.pattern
        oct_span = max(1, min(2, int(octave_span))) if octave_span is not None else self.octave_span
        d_val = float(np.clip(duty if duty is not None else self.duty, 0.08, 0.92))
        vel = float(np.clip(velocity, 0.05, 1.35))
        tick_n = self._resolve_tick_samples(rate_hz=rate_hz, division=division)

        rng = np.random.default_rng(self.seed + int(seed_offset))
        cycle = self._order_freqs(chord_notes, pat, oct_span, rng)
        if not cycle:
            return make_stereo_buffer(n)

        # Build exact per-sample instantaneous frequency schedule and integrate continuously
        step_indices = (np.arange(n, dtype=np.int64) // tick_n) % len(cycle)
        cycle_arr = np.asarray(cycle, dtype=np.float64)
        f_inst = cycle_arr[step_indices]

        dt = np.clip(f_inst / float(self.sample_rate), 1e-6, 0.45)
        phase = np.cumsum(dt)
        frac = phase % 1.0

        # Zero-DC PolyBLEP pulse wave across continuous phase transitions
        pulse = np.where(frac < d_val, 1.0, -1.0)
        pulse += _chip_polyblep(frac, dt)
        pulse -= _chip_polyblep((frac - d_val) % 1.0, dt)
        pulse -= 2.0 * d_val - 1.0

        # Subtle hardware tick shimmer (tiny micro-envelope accent per arp step)
        tick_pos = (np.arange(n, dtype=np.float64) % float(tick_n)) / float(tick_n)
        shimmer = 0.88 + 0.12 * np.exp(-tick_pos * 2.5)

        sig = (pulse * shimmer).astype(np.float32)
        sig = lowpass_filter(sig, cutoff_hz=self.cutoff_hz, order=2, sample_rate=self.sample_rate)
        sig = highpass_filter(sig, cutoff_hz=140.0, order=1, sample_rate=self.sample_rate)

        dur_s = n / float(self.sample_rate)
        env = adsr_envelope(
            n,
            attack_s=min(self.attack_s, dur_s * 0.20),
            decay_s=min(0.08, dur_s * 0.35),
            sustain=0.78,
            release_s=min(self.release_s, dur_s * 0.30),
            sample_rate=self.sample_rate,
        )
        mono = (sig * env * np.float32(0.68 * vel)).astype(np.float32)
        return to_stereo(mono, pan=float(np.clip(pan, -1.0, 1.0)))

    def render_progression(  # pylint: disable=too-many-arguments,too-many-locals
        self,
        harmony: HarmonyTrack,
        bars: int,
        *,
        start_bar: int = 1,
        octave: int = 5,
        pattern: Optional[str] = None,
        duty: Optional[float] = None,
        rate_hz: Optional[float] = None,
        division: Optional[str] = None,
        gate_mask: Optional[Sequence[int | float]] = None,
        steps_per_bar: int = 16,
        velocity: float = 0.85,
        pan: float = 0.0,
        pan_spread: float = 0.22,
    ) -> np.ndarray:
        """Render ``bars`` of HarmonyTrack-locked rapid chip arpeggios into a stereo buffer."""
        n_bars = max(0, int(bars))
        total_samples = n_bars * self.samples_per_bar
        buf = make_stereo_buffer(total_samples)
        if n_bars == 0:
            return buf

        spread = float(np.clip(pan_spread, -0.85, 0.85))
        for b_idx in range(n_bars):
            global_bar = int(start_bar) + b_idx
            span = harmony.chord_at(global_bar)
            chord_midi = _chord_span_to_midi_notes(span, octave=octave)
            bar_s0 = b_idx * self.samples_per_bar
            bar_pan = float(np.clip(pan + (spread if (b_idx % 2 == 1) else -spread), -0.9, 0.9))

            if gate_mask is None:
                chunk = self.render_chord(
                    chord_midi,
                    self.samples_per_bar,
                    pattern=pattern,
                    duty=duty,
                    rate_hz=rate_hz,
                    division=division,
                    velocity=velocity,
                    pan=bar_pan,
                    seed_offset=global_bar * 13,
                )
                mix_into(buf, chunk, bar_s0, gain=1.0)
            else:
                mask = [float(v) for v in gate_mask] if len(gate_mask) > 0 else [1.0]
                st_idx = 0
                while st_idx < steps_per_bar:
                    w = mask[st_idx % len(mask)]
                    if w <= 1e-4:
                        st_idx += 1
                        continue
                    run_start = st_idx
                    while st_idx < steps_per_bar and mask[st_idx % len(mask)] > 1e-4:
                        st_idx += 1
                    s0 = (run_start * self.samples_per_bar) // steps_per_bar
                    s1 = (st_idx * self.samples_per_bar) // steps_per_bar
                    seg_pan = float(
                        np.clip(
                            pan + (spread if ((run_start // 2 + b_idx) % 2 == 1) else -spread),
                            -0.9,
                            0.9,
                        )
                    )
                    chunk = self.render_chord(
                        chord_midi,
                        s1 - s0,
                        pattern=pattern,
                        duty=duty,
                        rate_hz=rate_hz,
                        division=division,
                        velocity=velocity * w,
                        pan=seg_pan,
                        seed_offset=global_bar * 31 + run_start,
                    )
                    mix_into(buf, chunk, bar_s0 + s0, gain=1.0)

        return buf.astype(np.float32)


# ---------------------------------------------------------------------------
# 23. 3-Voice Chiptune Counterpoint Engine (`ChipNoteEvent`, `ChiptuneCounterpointEngine`)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ChipNoteEvent:
    """Single chiptune melodic event with variable duty cycle and optional slide."""

    step: float
    note: int | str
    duration_steps: float = 1.0
    velocity: float = 1.0
    duty: float | str | tuple[float, ...] = 0.25
    slide_from: Optional[int | str] = None


def _coerce_chip_note(item: Any, default_duty: float = 0.25) -> ChipNoteEvent:
    """Normalize a ChipNoteEvent, dict, or tuple into a ChipNoteEvent."""
    if isinstance(item, ChipNoteEvent):
        return item
    if isinstance(item, dict):
        return ChipNoteEvent(
            step=float(item["step"]),
            note=item["note"],
            duration_steps=float(item.get("duration_steps", 1.0)),
            velocity=float(item.get("velocity", 1.0)),
            duty=item.get("duty", default_duty),
            slide_from=item.get("slide_from"),
        )
    if isinstance(item, (tuple, list)) and len(item) >= 2:
        step = float(item[0])
        note = item[1]
        dur = float(item[2]) if len(item) > 2 else 1.0
        vel = float(item[3]) if len(item) > 3 else 1.0
        duty = item[4] if len(item) > 4 else default_duty
        slide_from = item[5] if len(item) > 5 else None
        return ChipNoteEvent(
            step=step,
            note=note,
            duration_steps=dur,
            velocity=vel,
            duty=duty,
            slide_from=slide_from,
        )
    raise TypeError(
        "ChiptuneCounterpointEngine expects ChipNoteEvent, dict, or "
        "(step, note[, dur, vel, duty, slide_from]) tuples"
    )


class ChiptuneCounterpointEngine:  # pylint: disable=too-many-instance-attributes
    """Coordinates Lead Pulse, Counter-Harmony Square, and Rapid Chip Arp on a HarmonyTrack.

    Counter-melodies harmonize lead sustains in diatonic 3rds/6ths (strictly avoiding semitone
    clashes) and weave chord-locked answering figures during lead rests.
    """

    def __init__(  # pylint: disable=too-many-arguments
        self,
        samples_per_bar: int,
        harmony: HarmonyTrack,
        *,
        steps_per_bar: int = 16,
        lead_duty: float = 0.25,
        counter_duty: float = 0.50,
        arp_duty: float = 0.125,
        arp_rate_hz: Optional[float] = 45.0,
        arp_division: Optional[str] = None,
        lead_pan: float = -0.10,
        counter_pan: float = 0.28,
        arp_pan: float = -0.24,
        seed: int = 7401,
        sample_rate: int = SAMPLE_RATE,
    ) -> None:
        self.samples_per_bar = max(32, int(samples_per_bar))
        self.harmony = harmony
        self.steps_per_bar = max(4, int(steps_per_bar))
        self.lead_duty = float(np.clip(lead_duty, 0.08, 0.92))
        self.counter_duty = float(np.clip(counter_duty, 0.08, 0.92))
        self.arp_duty = float(np.clip(arp_duty, 0.08, 0.92))
        self.arp_rate_hz = arp_rate_hz
        self.arp_division = arp_division
        self.lead_pan = float(np.clip(lead_pan, -0.85, 0.85))
        self.counter_pan = float(np.clip(counter_pan, -0.85, 0.85))
        self.arp_pan = float(np.clip(arp_pan, -0.85, 0.85))
        self.seed = int(seed)
        self.sample_rate = int(sample_rate)
        self.arp_sequencer = ChipArpSequencer(
            samples_per_bar=self.samples_per_bar,
            rate_hz=arp_rate_hz,
            division=arp_division,
            duty=self.arp_duty,
            pattern="up",
            seed=self.seed + 19,
            sample_rate=self.sample_rate,
        )

    def harmonize_note(  # pylint: disable=too-many-locals
        self,
        lead_midi: int,
        bar: int,  # pylint: disable=disallowed-name
        *,
        prefer_interval: str = "third_below",
    ) -> int:
        """Choose a diatonic 3rd or 6th locked to ``HarmonyTrack`` with zero semitone clash."""
        span = self.harmony.chord_at(bar)
        scale_pcs = set(span.scale_tones) | set(span.chord_tones)
        chord_pcs = set(span.chord_tones)
        lead_m = int(lead_midi)

        # Build sorted diatonic MIDI ladder around lead_midi
        ladder = [
            m
            for m in range(max(36, lead_m - 15), min(96, lead_m + 15))
            if m % 12 in scale_pcs
        ]
        if not ladder:
            return lead_m - 4

        # Locate lead position on ladder (or nearest scale tone)
        idx = min(range(len(ladder)), key=lambda i: abs(ladder[i] - lead_m))
        pref = prefer_interval.strip().lower()
        if pref == "third_above":
            degree_offsets = (2, 5, -2, -5)
        elif pref == "sixth_below":
            degree_offsets = (-5, -2, 2, -4)
        elif pref == "sixth_above":
            degree_offsets = (5, 2, -2, -5)
        else:  # "third_below" default
            degree_offsets = (-2, -5, 2, -4)

        candidates: list[tuple[int, int]] = []
        for rank, deg_off in enumerate(degree_offsets):
            c_idx = idx + deg_off
            if 0 <= c_idx < len(ladder):
                cand = ladder[c_idx]
                iv = abs(cand - lead_m) % 12
                # Strictly forbid unison (0), minor 2nd (1), major 7th (11), and tritone (6)
                if iv in (0, 1, 6, 11):
                    continue
                is_chord = cand % 12 in chord_pcs
                # Prefer 3rds/6ths (iv in 3,4,8,9) & chord tones
                consonant_bonus = 0 if iv in (3, 4, 8, 9) else 3
                chord_bonus = 0 if is_chord else 1
                candidates.append((rank + consonant_bonus + chord_bonus, cand))

        if candidates:
            candidates.sort(key=lambda pair: pair[0])
            return candidates[0][1]

        # Safe fallback: minor/major 3rd below snapped to harmony without clashing
        for delta in (-3, -4, -8, -9, 3, 4):
            cand = lead_m + delta
            if cand % 12 in scale_pcs and abs(cand - lead_m) % 12 not in (0, 1, 6, 11):
                return cand
        return lead_m - 4

    def plan_voices(  # pylint: disable=too-many-arguments,too-many-locals,too-many-branches,too-many-statements
        self,
        lead_events: Sequence[Any],
        bars: int,
        *,
        start_bar: int = 1,
        answer_in_rests: bool = True,
        harmonize_lead: bool = True,
        prefer_interval: str = "third_below",
    ) -> dict[str, list[ChipNoteEvent]]:
        """Plan snapped lead events and non-clashing 3rd/6th counter-harmony + rest answers."""
        n_bars = max(1, int(bars))
        total_steps = n_bars * self.steps_per_bar
        parsed = sorted(
            (_coerce_chip_note(ev, default_duty=self.lead_duty) for ev in lead_events),
            key=lambda e: e.step,
        )

        snapped_lead: list[ChipNoteEvent] = []
        occupied = np.zeros(total_steps, dtype=bool)
        for ev in parsed:
            if ev.step < 0.0 or ev.step >= float(total_steps):
                continue
            bar_idx = int(ev.step) // self.steps_per_bar
            global_bar = int(start_bar) + bar_idx
            raw_midi = _resolve_midi_note(ev.note)
            locked_midi = self.harmony.snap_to_harmony(raw_midi, bar=global_bar, mode="chord_or_scale")
            s_from = (
                self.harmony.snap_to_harmony(
                    _resolve_midi_note(ev.slide_from), bar=global_bar, mode="chord_or_scale"
                )
                if ev.slide_from is not None
                else None
            )
            snapped_lead.append(
                ChipNoteEvent(
                    step=ev.step,
                    note=locked_midi,
                    duration_steps=ev.duration_steps,
                    velocity=ev.velocity,
                    duty=ev.duty,
                    slide_from=s_from,
                )
            )
            st0 = max(0, int(math.floor(ev.step)))
            st1 = min(total_steps, max(st0 + 1, int(math.ceil(ev.step + ev.duration_steps))))
            occupied[st0:st1] = True

        counter_events: list[ChipNoteEvent] = []

        # 1) Diatonic 3rd/6th harmony shadowing lead phrases cleanly
        if harmonize_lead:
            for idx, ev in enumerate(snapped_lead):
                # Shadow sustained notes (>= 1.5 steps) or accented phrase peaks for rich counterpoint
                if ev.duration_steps >= 1.5 or (idx % 3 == 0 and ev.velocity >= 0.85):
                    bar_idx = int(ev.step) // self.steps_per_bar
                    global_bar = int(start_bar) + bar_idx
                    pref = prefer_interval if (idx % 4 != 3) else "sixth_below"
                    h_midi = self.harmonize_note(int(ev.note), global_bar, prefer_interval=pref)
                    counter_events.append(
                        ChipNoteEvent(
                            step=ev.step,
                            note=h_midi,
                            duration_steps=max(0.75, ev.duration_steps * 0.92),
                            velocity=ev.velocity * 0.72,
                            duty=self.counter_duty,
                        )
                    )

        # 2) Lively chord-locked answering arpeggio/pickup figures inside lead rest windows (>= 2 steps)
        if answer_in_rests:
            st = 0
            while st < total_steps:
                if occupied[st]:
                    st += 1
                    continue
                gap_start = st
                while st < total_steps and not occupied[st]:
                    st += 1
                gap_len = st - gap_start
                if gap_len < 2:
                    continue

                # Leave 1-step breathing space after a lead note when gap is wide enough
                ans_start = gap_start + 1 if gap_len >= 4 else gap_start
                ans_end = st
                n_notes = min(4, max(1, (ans_end - ans_start) // 2))
                for k in range(n_notes):
                    n_step = ans_start + k * 2
                    if n_step >= ans_end:
                        break
                    bar_idx = n_step // self.steps_per_bar
                    global_bar = int(start_bar) + bar_idx
                    span = self.harmony.chord_at(global_bar)
                    chord_midi = _chord_span_to_midi_notes(span, octave=4)
                    # Ascending/arch chord-tone answer in octave 4-5
                    pick_idx = (k + bar_idx) % len(chord_midi)
                    note_m = chord_midi[pick_idx]
                    if k == n_notes - 1 and note_m < 64:
                        note_m += 12
                    counter_events.append(
                        ChipNoteEvent(
                            step=float(n_step),
                            note=int(note_m),
                            duration_steps=min(1.5, float(ans_end - n_step)),
                            velocity=0.78 if k == 0 else 0.70,
                            duty=self.counter_duty,
                        )
                    )

        counter_events.sort(key=lambda e: e.step)
        return {"lead": snapped_lead, "counter": counter_events}

    def render(  # pylint: disable=too-many-arguments,too-many-locals
        self,
        lead_events: Sequence[Any],
        bars: int,
        *,
        start_bar: int = 1,
        answer_in_rests: bool = True,
        harmonize_lead: bool = True,
        prefer_interval: str = "third_below",
        arp_octave: int = 5,
        arp_pattern: str = "up",
        arp_active: bool = True,
        arp_gate_mask: Optional[Sequence[int | float]] = None,
        lead_vibrato_depth: float = 0.0055,
        lead_gain: float = 0.88,
        counter_gain: float = 0.64,
        arp_gain: float = 0.52,
    ) -> dict[str, np.ndarray]:
        """Render interlocking ``lead``, ``counter``, ``arp``, and ``mix`` stereo buffers."""
        n_bars = max(1, int(bars))
        total_samples = n_bars * self.samples_per_bar
        lead_buf = make_stereo_buffer(total_samples)
        counter_buf = make_stereo_buffer(total_samples)

        planned = self.plan_voices(
            lead_events,
            bars=n_bars,
            start_bar=start_bar,
            answer_in_rests=answer_in_rests,
            harmonize_lead=harmonize_lead,
            prefer_interval=prefer_interval,
        )

        step_samples = self.samples_per_bar / float(self.steps_per_bar)

        for idx, ev in enumerate(planned["lead"]):
            pos = int(round(ev.step * step_samples))
            if pos >= total_samples:
                continue
            dur_s = max(0.03, (ev.duration_steps * step_samples) / float(self.sample_rate))
            f_hz = midi_to_freq(int(ev.note))
            slide_hz = midi_to_freq(int(ev.slide_from)) if ev.slide_from is not None else None
            smp = synth_pulse_duty_lead(
                f_hz,
                duration=dur_s,
                duty=ev.duty,
                slide_from_freq=slide_hz,
                vibrato_hz=5.8,
                vibrato_depth=lead_vibrato_depth if ev.duration_steps >= 1.5 else 0.0025,
                velocity=ev.velocity,
                seed=self.seed + idx * 7,
                sample_rate=self.sample_rate,
            )
            mix_into(lead_buf, smp, pos, gain=lead_gain, pan=self.lead_pan)

        for idx, ev in enumerate(planned["counter"]):
            pos = int(round(ev.step * step_samples))
            if pos >= total_samples:
                continue
            dur_s = max(0.03, (ev.duration_steps * step_samples) / float(self.sample_rate))
            f_hz = midi_to_freq(int(ev.note))
            smp = synth_pulse_duty_lead(
                f_hz,
                duration=dur_s,
                duty=ev.duty,
                vibrato_hz=5.2,
                vibrato_depth=0.003,
                brightness_hz=8600.0,
                velocity=ev.velocity,
                seed=self.seed + 900 + idx * 11,
                sample_rate=self.sample_rate,
            )
            mix_into(counter_buf, smp, pos, gain=counter_gain, pan=self.counter_pan)

        if arp_active:
            arp_buf = self.arp_sequencer.render_progression(
                self.harmony,
                bars=n_bars,
                start_bar=start_bar,
                octave=arp_octave,
                pattern=arp_pattern,
                duty=self.arp_duty,
                gate_mask=arp_gate_mask,
                steps_per_bar=self.steps_per_bar,
                velocity=0.85,
                pan=self.arp_pan,
                pan_spread=0.18,
            )
            arp_buf = (arp_buf * np.float32(arp_gain)).astype(np.float32)
        else:
            arp_buf = make_stereo_buffer(total_samples)

        mix_buf = (lead_buf + counter_buf + arp_buf).astype(np.float32)
        return {
            "lead": lead_buf.astype(np.float32),
            "counter": counter_buf.astype(np.float32),
            "arp": arp_buf.astype(np.float32),
            "mix": mix_buf,
        }


# ---------------------------------------------------------------------------
# 24. Late-90s .XM / .IT Tracker Effect Sequencer (`TrackerStepEvent`, `TrackerEffectSequencer`)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TrackerStepEvent:
    """Single .XM/.IT tracker row supporting 0xy arpeggio, 3xx portamento & E9x retrigger."""

    step: float
    note: int | str
    duration_steps: float = 1.0
    velocity: float = 1.0
    effect: Optional[str] = None
    pan: float = 0.0
    duty: Optional[float] = None


def _coerce_tracker_event(item: Any) -> TrackerStepEvent:
    """Normalize a TrackerStepEvent, dict, or tuple into a TrackerStepEvent."""
    if isinstance(item, TrackerStepEvent):
        return item
    if isinstance(item, dict):
        return TrackerStepEvent(
            step=float(item["step"]),
            note=item["note"],
            duration_steps=float(item.get("duration_steps", 1.0)),
            velocity=float(item.get("velocity", 1.0)),
            effect=item.get("effect"),
            pan=float(item.get("pan", 0.0)),
            duty=item.get("duty"),
        )
    if isinstance(item, (tuple, list)) and len(item) >= 2:
        step = float(item[0])
        note = item[1]
        dur = float(item[2]) if len(item) > 2 else 1.0
        vel = float(item[3]) if len(item) > 3 else 1.0
        eff = item[4] if len(item) > 4 else None
        pan = float(item[5]) if len(item) > 5 else 0.0
        duty = item[6] if len(item) > 6 else None
        return TrackerStepEvent(
            step=step,
            note=note,
            duration_steps=dur,
            velocity=vel,
            effect=str(eff) if eff is not None else None,
            pan=pan,
            duty=float(duty) if duty is not None else None,
        )
    raise TypeError(
        "TrackerEffectSequencer expects TrackerStepEvent, dict, or "
        "(step, note[, dur, vel, effect, pan, duty]) tuples"
    )


def _midi_to_note_label(midi_note: int) -> str:
    """Convert MIDI integer to canonical sharp note name (e.g., 78 -> 'F#5')."""
    names = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")
    m = int(midi_note)
    return f"{names[m % 12]}{(m // 12) - 1}"


class TrackerEffectSequencer:  # pylint: disable=too-many-instance-attributes
    """Renders .XM/.IT step sequences with 0xy arpeggio blurs, 3xx glides & E9x retriggers.

    Supported classic tracker effect column codes (case-insensitive):
    - ``0xy`` (e.g. ``"037"``, ``"047"``, ``"07C"``): Rapid 50 Hz tick arpeggio blur cycling
      ``(0, x, y)`` semitones above the row's base pitch with phase-continuous transitions.
    - ``3xx`` (e.g. ``"318"``, ``"330"``, ``"360"``): Tone portamento gliding smoothly from
      the previous note's pitch into the current note (larger hex ``xx`` = snappier glide).
    - ``E9x`` (e.g. ``"E91"``, ``"E92"``, ``"E93"``): Rapid 32nd-note / sub-tick retrigger
      stutter repeating crisp micro-faded note bursts across the row's duration.
    """

    def __init__(  # pylint: disable=too-many-arguments
        self,
        samples_per_bar: int,
        *,
        steps_per_bar: int = 16,
        tick_hz: float = 50.0,
        voice: str = "pulse",
        duty: float = 0.25,
        default_glide_ms: float = 38.0,
        pan: float = 0.0,
        seed: int = 8401,
        sample_rate: int = SAMPLE_RATE,
    ) -> None:
        self.samples_per_bar = max(32, int(samples_per_bar))
        self.steps_per_bar = max(4, int(steps_per_bar))
        self.tick_hz = float(np.clip(tick_hz, 20.0, 120.0))
        self.voice = str(voice).strip().lower()
        self.duty = float(np.clip(duty, 0.08, 0.92))
        self.default_glide_ms = float(np.clip(default_glide_ms, 8.0, 220.0))
        self.pan = float(np.clip(pan, -0.9, 0.9))
        self.seed = int(seed)
        self.sample_rate = int(sample_rate)

    @staticmethod
    def parse_effect(effect: Optional[str]) -> tuple[str, int, int]:
        """Parse an .XM/.IT effect token into ``(kind, param_a, param_b)``.

        Returns ``("none", 0, 0)``, ``("arp", x, y)``, ``("porta", xx, 0)``, or
        ``("retrig", x, 0)``.
        """
        if effect is None:
            return ("none", 0, 0)
        tok = str(effect).strip().upper()
        if not tok or tok in ("...", "000", "NONE"):
            return ("none", 0, 0)
        if len(tok) == 3 and tok[0] == "0":
            x_val = int(tok[1], 16)
            y_val = int(tok[2], 16)
            if x_val == 0 and y_val == 0:
                return ("none", 0, 0)
            return ("arp", x_val, y_val)
        if len(tok) == 3 and tok[0] == "3":
            speed = int(tok[1:3], 16)
            return ("porta", max(1, speed), 0)
        if len(tok) == 3 and tok.startswith("E9"):
            interval = int(tok[2], 16)
            return ("retrig", max(1, interval), 0)
        raise ValueError(
            f"Unsupported tracker effect {effect!r}; expected '0xy', '3xx', 'E9x', or None"
        )

    def _render_single_note(  # pylint: disable=too-many-arguments
        self,
        freq_hz: float,
        duration_s: float,
        velocity: float,
        *,
        slide_from_hz: Optional[float],
        glide_ms: float,
        duty: float,
        voice_fn: Optional[Callable[..., np.ndarray]],
        hit_seed: int,
    ) -> np.ndarray:
        """Render a single note using the configured tracker voice or custom callable."""
        if voice_fn is not None:
            try:
                return np.asarray(
                    voice_fn(
                        freq_hz,
                        duration_s,
                        velocity,
                        slide_from_hz=slide_from_hz,
                        glide_ms=glide_ms,
                        seed=hit_seed,
                    ),
                    dtype=np.float32,
                )
            except TypeError:
                return np.asarray(voice_fn(freq_hz, duration_s, velocity), dtype=np.float32)

        if self.voice == "opl_bell":
            return synth_opl_fm_bell(
                freq_hz,
                duration=duration_s,
                slide_from_freq=slide_from_hz,
                glide_ms=glide_ms,
                velocity=velocity,
                seed=hit_seed,
                sample_rate=self.sample_rate,
            )
        if self.voice == "fm_bass":
            return synth_fm_bass(
                freq_hz,
                duration=duration_s,
                slide_from_freq=slide_from_hz,
                glide_ms=glide_ms,
                velocity=velocity,
                seed=hit_seed,
                sample_rate=self.sample_rate,
            )
        if self.voice == "triangle_bass":
            # For 3xx portamento on NES triangle bass, render continuous pitch glide smoothly
            if slide_from_hz is not None and abs(slide_from_hz - freq_hz) > 0.1:
                dur = max(0.02, float(duration_s))
                n = max(16, int(round(dur * float(self.sample_rate))))
                t = np.arange(n, dtype=np.float64) / float(self.sample_rate)
                g_s = min(max(0.008, float(glide_ms) * 0.001), dur * 0.72)
                prog = np.clip(t / g_s, 0.0, 1.0)
                smooth_p = prog * prog * (3.0 - 2.0 * prog)
                f_curve = slide_from_hz * np.power(freq_hz / slide_from_hz, smooth_p)
                phase = np.cumsum(f_curve) / float(self.sample_rate)
                frac = phase % 1.0
                step32 = np.floor(frac * 32.0).astype(np.int32)
                nes_lvl = np.where(step32 < 16, 15 - step32, step32 - 16).astype(np.float64)
                nes_tri = lowpass_filter(
                    ((nes_lvl / 7.5) - 1.0).astype(np.float32),
                    cutoff_hz=4200.0,
                    order=2,
                    sample_rate=self.sample_rate,
                )
                sub_clean = lowpass_filter(
                    np.sin(2.0 * np.pi * phase).astype(np.float32),
                    cutoff_hz=120.0,
                    order=3,
                    sample_rate=self.sample_rate,
                )
                env = adsr_envelope(
                    n,
                    attack_s=0.002,
                    decay_s=min(0.07, dur * 0.35),
                    sustain=0.84,
                    release_s=min(0.018, dur * 0.25),
                    sample_rate=self.sample_rate,
                )
                out = soft_clip(
                    (nes_tri * np.float32(0.78) + sub_clean * np.float32(0.28))
                    * env
                    * np.float32(0.92 * velocity),
                    drive=1.18,
                )
                return out.astype(np.float32)
            return synth_nes_triangle_bass(
                freq_hz,
                duration=duration_s,
                velocity=velocity,
                seed=hit_seed,
                sample_rate=self.sample_rate,
            )
        return synth_pulse_duty_lead(
            freq_hz,
            duration=duration_s,
            duty=duty,
            slide_from_freq=slide_from_hz,
            glide_ms=glide_ms,
            vibrato_hz=5.8,
            vibrato_depth=0.005 if duration_s >= 0.14 else 0.002,
            velocity=velocity,
            seed=hit_seed,
            sample_rate=self.sample_rate,
        )

    def _render_0xy_arp(  # pylint: disable=too-many-arguments,too-many-locals
        self,
        base_hz: float,
        x_semi: int,
        y_semi: int,
        duration_samples: int,
        velocity: float,
        duty: float,
    ) -> np.ndarray:
        """Render a phase-continuous 50 Hz .XM 0xy arpeggio blur cycling (0, x, y) semitones."""
        n = max(16, int(duration_samples))
        tick_n = max(16, int(round(float(self.sample_rate) / self.tick_hz)))
        offsets = (0, int(x_semi), int(y_semi))
        cycle_hz = np.array(
            [base_hz * (2.0 ** (semi / 12.0)) for semi in offsets], dtype=np.float64
        )
        step_idx = (np.arange(n, dtype=np.int64) // tick_n) % 3
        f_inst = cycle_hz[step_idx]

        dt = np.clip(f_inst / float(self.sample_rate), 1e-6, 0.45)
        phase = np.cumsum(dt)
        frac = phase % 1.0

        if self.voice == "opl_bell":
            car_ph = 2.0 * np.pi * phase
            t = np.arange(n, dtype=np.float64) / float(self.sample_rate)
            idx_env = 3.2 * (0.28 + 0.72 * np.exp(-t / 0.09))
            raw = np.sin(car_ph + idx_env * np.sin(car_ph * 2.0))
        else:
            raw = np.where(frac < duty, 1.0, -1.0)
            raw += _chip_polyblep(frac, dt)
            raw -= _chip_polyblep((frac - duty) % 1.0, dt)
            raw -= 2.0 * duty - 1.0

        tick_pos = (np.arange(n, dtype=np.float64) % float(tick_n)) / float(tick_n)
        shimmer = 0.86 + 0.14 * np.exp(-tick_pos * 2.8)
        sig = (raw * shimmer).astype(np.float32)
        sig = lowpass_filter(sig, cutoff_hz=10400.0, order=2, sample_rate=self.sample_rate)
        sig = highpass_filter(sig, cutoff_hz=110.0, order=1, sample_rate=self.sample_rate)

        dur_s = n / float(self.sample_rate)
        env = adsr_envelope(
            n,
            attack_s=min(0.0025, dur_s * 0.15),
            decay_s=min(0.08, dur_s * 0.35),
            sustain=0.76,
            release_s=min(0.024, dur_s * 0.25),
            sample_rate=self.sample_rate,
        )
        return soft_clip(sig * env * np.float32(0.76 * velocity), drive=1.18).astype(np.float32)

    def render(  # pylint: disable=too-many-arguments,too-many-locals
        self,
        events: Sequence[Any],
        bars: int = 1,
        *,
        voice_fn: Optional[Callable[..., np.ndarray]] = None,
        gain: float = 1.0,
        start_bar: int = 1,
        harmony: Optional[HarmonyTrack] = None,
    ) -> np.ndarray:
        """Render a tracker event sequence into a sample-accurate stereo buffer."""
        n_bars = max(1, int(bars))
        total_samples = n_bars * self.samples_per_bar
        buf = make_stereo_buffer(total_samples)
        if not events:
            return buf

        parsed = sorted((_coerce_tracker_event(ev) for ev in events), key=lambda e: e.step)
        step_samples = self.samples_per_bar / float(self.steps_per_bar)
        thirty_second_samples = max(64, int(round(self.samples_per_bar / 32.0)))

        prev_freq: Optional[float] = None
        for idx, ev in enumerate(parsed):
            pos = int(round(ev.step * step_samples))
            if pos < 0 or pos >= total_samples:
                continue
            dur_samples = max(32, int(round(max(0.25, ev.duration_steps) * step_samples)))
            dur_s = dur_samples / float(self.sample_rate)

            midi_n = _resolve_midi_note(ev.note)
            if harmony is not None:
                g_bar = int(start_bar) + (int(ev.step) // self.steps_per_bar)
                midi_n = harmony.snap_to_harmony(midi_n, bar=g_bar, mode="chord_or_scale")
            freq_hz = midi_to_freq(midi_n)

            eff_kind, param_a, param_b = self.parse_effect(ev.effect)
            ev_duty = float(np.clip(ev.duty if ev.duty is not None else self.duty, 0.08, 0.92))
            ev_pan = float(np.clip(ev.pan if abs(ev.pan) > 1e-6 else self.pan, -1.0, 1.0))
            hit_seed = self.seed + idx * 17

            if eff_kind == "arp":
                audio = self._render_0xy_arp(
                    freq_hz,
                    param_a,
                    param_b,
                    dur_samples,
                    velocity=ev.velocity,
                    duty=ev_duty,
                )
                mix_into(buf, audio, pos, gain=gain, pan=ev_pan)
            elif eff_kind == "retrig":
                # Rapid 32nd-note (or tick-scaled) tracker E9x retrigger stutter
                # E91 -> ultra-fast 1/64-like burst, E92 -> classic 1/32, E93 -> dotted/triplet 1/32
                retrig_span = max(
                    48, int(round(thirty_second_samples * (float(param_a) / 2.0)))
                )
                retrig_span = min(retrig_span, max(64, dur_samples // 2))
                n_hits = max(2, int(math.ceil(dur_samples / float(retrig_span))))
                vel_ramp = np.linspace(1.0, 0.78, n_hits, dtype=np.float32)
                for r_i in range(n_hits):
                    r_off = r_i * retrig_span
                    if r_off >= dur_samples:
                        break
                    slice_n = min(retrig_span, dur_samples - r_off)
                    slice_s = max(0.018, (slice_n / float(self.sample_rate)) * 1.12)
                    raw_hit = self._render_single_note(
                        freq_hz,
                        slice_s,
                        ev.velocity * float(vel_ramp[r_i]),
                        slide_from_hz=None,
                        glide_ms=self.default_glide_ms,
                        duty=ev_duty,
                        voice_fn=voice_fn,
                        hit_seed=hit_seed + r_i * 5,
                    )
                    clipped = raw_hit[: min(raw_hit.shape[0], int(slice_n * 1.08))]
                    clean = _apply_micro_fades(
                        clipped, fade_in_ms=1.0, fade_out_ms=2.2, sample_rate=self.sample_rate
                    )
                    mix_into(buf, clean, pos + r_off, gain=gain, pan=ev_pan)
            else:
                slide_from: Optional[float] = None
                glide_ms = self.default_glide_ms
                if eff_kind == "porta" and prev_freq is not None:
                    slide_from = prev_freq
                    # Higher hex 3xx speed -> faster glide; 320 -> ~45 ms, 340 -> ~24 ms, 310 -> ~85 ms
                    glide_ms = float(np.clip(1440.0 / max(4.0, float(param_a)), 10.0, 180.0))
                audio = self._render_single_note(
                    freq_hz,
                    dur_s,
                    ev.velocity,
                    slide_from_hz=slide_from,
                    glide_ms=glide_ms,
                    duty=ev_duty,
                    voice_fn=voice_fn,
                    hit_seed=hit_seed,
                )
                mix_into(buf, audio, pos, gain=gain, pan=ev_pan)

            prev_freq = freq_hz

        return buf.astype(np.float32)

    def extract_note_events(
        self,
        events: Sequence[Any],
        *,
        start_bar: int = 1,
        layer: str = "lead_opl_fm",
    ) -> list[dict[str, Any]]:
        """Extract deterministic timestamped note metadata for visualizers & arrangement maps."""
        parsed = sorted((_coerce_tracker_event(ev) for ev in events), key=lambda e: e.step)
        step_samples = self.samples_per_bar / float(self.steps_per_bar)
        base_sample = (int(start_bar) - 1) * self.samples_per_bar
        out: list[dict[str, Any]] = []
        for ev in parsed:
            sample_pos = base_sample + int(round(ev.step * step_samples))
            midi_n = _resolve_midi_note(ev.note)
            label = ev.note if isinstance(ev.note, str) else _midi_to_note_label(midi_n)
            bar_num = int(start_bar) + (int(ev.step) // self.steps_per_bar)
            out.append(
                {
                    "time_sec": round(sample_pos / float(self.sample_rate), 4),
                    "sample": int(sample_pos),
                    "bar": int(bar_num),
                    "step": round(float(ev.step % self.steps_per_bar), 3),
                    "note": str(label),
                    "midi": int(midi_n),
                    "layer": str(layer),
                    "velocity": round(float(ev.velocity), 3),
                    "effect": ev.effect,
                }
            )
        return out


# ---------------------------------------------------------------------------
# 25. Late-90s Keygen Breakbeat Slicer (`KeygenBreakLoopSlicer`)
# ---------------------------------------------------------------------------


class KeygenBreakLoopSlicer:  # pylint: disable=too-many-instance-attributes
    """Generates pitched-up late-90s tracker breakbeats & 16th-note shaker/snare ghost rolls.

    Synthesizes crisp pitched-up tracker drum slices (kick, break snare, ghost snare, high-passed
    16th shaker/hat) and arranges them onto exact integer sample grids built for fast 150+ BPM
    cracktro / keygen tempos.
    """

    def __init__(  # pylint: disable=too-many-arguments
        self,
        samples_per_bar: int,
        *,
        pitch_semitones: float = 4.0,
        sample_hold_hz: float = 22050.0,
        shaker_hp_hz: float = 6400.0,
        ghost_density: float = 0.75,
        seed: int = 8501,
        sample_rate: int = SAMPLE_RATE,
    ) -> None:
        self.samples_per_bar = max(64, int(samples_per_bar))
        self.pitch_semitones = float(np.clip(pitch_semitones, -4.0, 12.0))
        self.sample_hold_hz = float(np.clip(sample_hold_hz, 11025.0, float(sample_rate)))
        self.shaker_hp_hz = float(np.clip(shaker_hp_hz, 3500.0, 11000.0))
        self.ghost_density = float(np.clip(ghost_density, 0.0, 1.0))
        self.seed = int(seed)
        self.sample_rate = int(sample_rate)

        self._speed_factor = 2.0 ** (self.pitch_semitones / 12.0)
        self._kick = self._build_kick(self.seed + 11)
        self._snare = self._build_pitched_snare(self.seed + 23, ghost=False)
        self._ghost = self._build_pitched_snare(self.seed + 37, ghost=True)
        self._shaker_c = self._build_shaker(self.seed + 53, open_hat=False)
        self._shaker_o = self._build_shaker(self.seed + 71, open_hat=True)

    def _apply_tracker_crunch(self, sig: np.ndarray, bits: int = 10) -> np.ndarray:
        """Apply light tracker ZOH crunch at sample_hold_hz without dulling crisp transients."""
        dec = max(1, int(round(float(self.sample_rate) / self.sample_hold_hz)))
        if dec <= 1:
            return sig.astype(np.float32)
        crushed = bitcrush(sig, bits=bits, decimate=dec)
        return (sig * np.float32(0.42) + crushed * np.float32(0.58)).astype(np.float32)

    def _build_kick(self, seed: int) -> np.ndarray:
        """Tight late-90s tracker punch kick that stays clean and snappy at 150+ BPM."""
        dur = 0.21
        n = max(32, int(round(dur * float(self.sample_rate))))
        t = np.arange(n, dtype=np.float64) / float(self.sample_rate)
        rng = np.random.default_rng(int(seed))

        f_env = 48.0 + 148.0 * np.exp(-t / 0.015)
        phase = 2.0 * np.pi * np.cumsum(f_env) / float(self.sample_rate)
        body = np.sin(phase) * np.exp(-t / 0.068)
        click = np.sin(2.0 * np.pi * 1950.0 * t) * np.exp(-t / 0.0024) * 0.34
        snap = highpass_filter(
            rng.standard_normal(n).astype(np.float32), 2600.0, order=2, sample_rate=self.sample_rate
        ) * np.exp(-t / 0.003).astype(np.float32)

        raw = (body + click).astype(np.float32) * np.minimum(1.0, t / 0.0008).astype(np.float32)
        raw = raw + snap * np.float32(0.16)
        fade = min(n // 4, max(4, int(0.012 * self.sample_rate)))
        raw[-fade:] *= np.linspace(1.0, 0.0, fade, dtype=np.float32)
        return soft_clip(raw, drive=2.1).astype(np.float32)

    def _build_pitched_snare(self, seed: int, *, ghost: bool = False) -> np.ndarray:
        """Crisp pitched-up tracker breakbeat snare / ghost slice."""
        base_dur = 0.14 if ghost else 0.22
        n = max(32, int(round(base_dur * float(self.sample_rate))))
        t = np.arange(n, dtype=np.float64) / float(self.sample_rate)
        rng = np.random.default_rng(int(seed))

        shell_hz = 225.0 if ghost else 205.0
        f_shell = shell_hz * (1.0 + 0.65 * np.exp(-t / 0.010))
        shell = np.sin(2.0 * np.pi * np.cumsum(f_shell) / float(self.sample_rate)) * np.exp(
            -t / (0.022 if ghost else 0.036)
        )

        noise = rng.standard_normal(n).astype(np.float32)
        wires = bandpass_filter(noise, 1300.0, 8600.0, order=2, sample_rate=self.sample_rate)
        air = highpass_filter(noise, 5200.0, order=2, sample_rate=self.sample_rate)
        w_env = np.exp(-t / (0.026 if ghost else 0.052)).astype(np.float32)

        raw = (
            shell.astype(np.float32) * np.float32(0.55 if ghost else 0.72)
            + wires * w_env * np.float32(0.75 if ghost else 0.92)
            + air * w_env * np.float32(0.30)
        )
        raw *= np.minimum(1.0, t / 0.0007).astype(np.float32)
        fade = min(n // 4, max(4, int(0.008 * self.sample_rate)))
        raw[-fade:] *= np.linspace(1.0, 0.0, fade, dtype=np.float32)

        # Pitch up and time-compress like a classic pitched-up Amen/Think tracker break slice
        pitched = resample_pitch_time_compress(
            raw, speed_factor=self._speed_factor, sample_rate=self.sample_rate
        )
        crunched = self._apply_tracker_crunch(pitched, bits=9 if ghost else 10)
        crunched = highpass_filter(crunched, cutoff_hz=175.0, order=2, sample_rate=self.sample_rate)
        return soft_clip(crunched, drive=1.55 if ghost else 1.85).astype(np.float32)

    def _build_shaker(self, seed: int, *, open_hat: bool = False) -> np.ndarray:
        """High-passed 16th-note tracker shaker / choked hat slice."""
        dur = 0.125 if open_hat else 0.044
        n = max(24, int(round(dur * float(self.sample_rate))))
        t = np.arange(n, dtype=np.float64) / float(self.sample_rate)
        rng = np.random.default_rng(int(seed))

        noise = rng.standard_normal(n).astype(np.float32)
        metal = (
            np.sign(np.sin(2.0 * np.pi * 782.0 * t))
            + np.sign(np.sin(2.0 * np.pi * 1164.0 * t))
            + np.sign(np.sin(2.0 * np.pi * 1693.0 * t))
        ).astype(np.float32) / np.float32(3.0)
        raw = noise * np.float32(0.78) + metal * np.float32(0.22)
        hp = highpass_filter(raw, cutoff_hz=self.shaker_hp_hz, order=3, sample_rate=self.sample_rate)
        env = (
            np.minimum(1.0, t / (0.0025 if open_hat else 0.0014))
            * np.exp(-t / (0.052 if open_hat else 0.015))
        ).astype(np.float32)
        fade = min(n // 4, max(4, int(0.005 * self.sample_rate)))
        env[-fade:] *= np.linspace(1.0, 0.0, fade, dtype=np.float32)
        crunched = self._apply_tracker_crunch(hp * env, bits=9)
        return (crunched * np.float32(0.62 if open_hat else 0.56)).astype(np.float32)

    def render_break(  # pylint: disable=too-many-arguments,too-many-locals,too-many-branches
        self,
        bars: int = 4,
        *,
        mode: str = "launch",
        fill_every: int = 4,
        include_kick: bool = True,
        ghost_rolls: bool = True,
        seed_offset: int = 0,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Render pitched-up tracker breakbeat drums and sidechain trigger ``(drums, sc_trigger)``."""
        n_bars = max(1, int(bars))
        total_samples = n_bars * self.samples_per_bar
        drums = make_stereo_buffer(total_samples)
        sc_trigger = make_stereo_buffer(total_samples)

        rng = np.random.default_rng(self.seed + int(seed_offset))
        snare_rr = VelocityRoundRobinVoice(
            self._snare,
            layers=4,
            pitch_cents=10.0,
            lpf_min_hz=7200.0,
            lpf_max_hz=16500.0,
            seed=self.seed + 101 + int(seed_offset),
            sample_rate=self.sample_rate,
        )
        ghost_rr = VelocityRoundRobinVoice(
            self._ghost,
            layers=4,
            pitch_cents=14.0,
            lpf_min_hz=5600.0,
            lpf_max_hz=14500.0,
            seed=self.seed + 203 + int(seed_offset),
            sample_rate=self.sample_rate,
        )
        shaker_rr = VelocityRoundRobinVoice(
            self._shaker_c,
            layers=4,
            pitch_cents=12.0,
            lpf_min_hz=9200.0,
            lpf_max_hz=17500.0,
            seed=self.seed + 307 + int(seed_offset),
            sample_rate=self.sample_rate,
        )

        m_key = str(mode).strip().lower()
        is_breakdown = m_key == "breakdown"
        use_kick = include_kick and not is_breakdown
        step_32 = max(32, self.samples_per_bar // 32)
        shaker_choke: list[tuple[int, np.ndarray, float, float]] = []

        for b_idx in range(n_bars):
            bar_off = b_idx * self.samples_per_bar
            is_fill = fill_every > 0 and ((b_idx + 1) % int(fill_every) == 0)

            def _st(step_i: int, off: int = bar_off) -> int:
                return off + (int(step_i) * self.samples_per_bar) // 16

            # 1) Driving 150+ BPM tracker breakbeat kicks
            if use_kick:
                if m_key == "climax" and b_idx == n_bars - 1:
                    kick_plan = ((0, 1.06), (3, 0.88), (6, 0.96), (8, 1.08), (12, 1.02))
                elif m_key in ("overdrive", "copper_return", "climax"):
                    kick_plan = (
                        ((0, 1.02), (3, 0.82), (6, 0.92), (10, 0.98), (14, 0.86))
                        if (b_idx % 2 == 1)
                        else ((0, 1.02), (6, 0.90), (10, 0.96))
                    )
                else:  # "launch"
                    kick_plan = (
                        ((0, 1.00), (6, 0.88), (10, 0.96), (14, 0.80))
                        if (b_idx % 2 == 1)
                        else ((0, 1.00), (6, 0.86), (10, 0.95))
                    )
                for st_i, vel in kick_plan:
                    pos = _st(st_i)
                    mix_into(drums, self._kick, pos, gain=vel * 0.98)
                    mix_into(sc_trigger, self._kick, pos, gain=vel)

            # 2) Crisp pitched-up breakbeat main snares (backbeat 4 & 12) + turnaround slices
            if not is_breakdown:
                snare_steps = ((4, 0.98), (12, 1.02))
                if is_fill and m_key != "climax":
                    snare_steps = ((4, 0.98), (12, 1.00), (14, 0.90))
                for st_i, vel in snare_steps:
                    mix_into(drums, snare_rr.hit(vel), _st(st_i), gain=vel * 0.90, pan=0.04)

                # Rapid 32nd-note sliced breakbeat fill on every 4th bar tail
                if is_fill:
                    fill_base = _st(13)
                    n_slices = 6 if m_key in ("overdrive", "climax", "copper_return") else 4
                    for s_i in range(n_slices):
                        s_pos = fill_base + s_i * step_32
                        if s_pos < bar_off + self.samples_per_bar:
                            f_vel = 0.62 + 0.08 * s_i
                            hit_src = snare_rr.hit(f_vel) if s_i % 2 == 1 else ghost_rr.hit(f_vel)
                            s_pan = -0.18 + 0.08 * s_i
                            mix_into(drums, hit_src, s_pos, gain=f_vel * 0.78, pan=s_pan)

            # 3) Syncopated tracker ghost snare rolls (Amen/Think 16th ghost bounce)
            if ghost_rolls:
                ghost_plan = (
                    ((2, 0.42), (4, 0.56), (7, 0.48), (9, 0.54), (11, 0.44), (12, 0.62), (14, 0.48), (15, 0.52))
                    if is_breakdown
                    else ((7, 0.44), (9, 0.50), (11, 0.36), (15, 0.46))
                )
                for st_i, vel in ghost_plan:
                    if float(rng.random()) <= max(0.35, self.ghost_density):
                        mix_into(
                            drums,
                            ghost_rr.hit(vel),
                            _st(st_i),
                            gain=vel * (0.76 if is_breakdown else 0.66),
                            pan=-0.08 if (st_i % 2 == 0) else 0.10,
                        )
                # Breakdown end-of-phrase 32nd ghost-snare flurry
                if is_breakdown and is_fill:
                    flurry_start = _st(12)
                    for k_i in range(8):
                        f_pos = flurry_start + k_i * step_32
                        g_v = 0.46 + 0.07 * k_i
                        mix_into(
                            drums,
                            ghost_rr.hit(g_v),
                            f_pos,
                            gain=g_v * 0.74,
                            pan=-0.20 + 0.06 * k_i,
                        )

            # 4) Locked high-passed 16th-note shaker/hat groove (choke-grouped)
            for st_i in range(16):
                pos = _st(st_i)
                is_open = (st_i in (6, 14)) and not is_breakdown and (b_idx % 2 == 1)
                if is_open:
                    vel = 0.64
                    shaker_choke.append((pos, self._shaker_o, vel, 0.14))
                else:
                    vel = 0.72 if (st_i % 4 == 2) else (0.62 if (st_i % 2 == 0) else 0.44)
                    pan = -0.14 if (st_i % 2 == 0) else 0.14
                    shaker_choke.append((pos, shaker_rr.hit(vel), vel, pan))

        shaker_bus = render_choke_group(
            shaker_choke, total_samples=total_samples, choke_fade_ms=3.5, sample_rate=self.sample_rate
        )
        drums += shaker_bus * np.float32(0.86)

        # Crisp transient snap + parallel glue for authentic punchy tracker breakbeat
        drums = transient_shaper(
            drums, attack_boost=0.26, sustain_cut=0.16, sample_rate=self.sample_rate
        )
        drums = parallel_drum_glue(
            drums, threshold_db=-16.0, ratio=4.2, wet=0.28, sample_rate=self.sample_rate
        )
        return drums.astype(np.float32), sc_trigger.astype(np.float32)

    def render_loop(
        self,
        bars: int = 4,
        *,
        mode: str = "launch",
        fill_every: int = 4,
        include_kick: bool = True,
        ghost_rolls: bool = True,
        seed_offset: int = 0,
    ) -> np.ndarray:
        """Convenience wrapper returning only the stereo breakbeat drum buffer."""
        drums, _ = self.render_break(
            bars=bars,
            mode=mode,
            fill_every=fill_every,
            include_kick=include_kick,
            ghost_rolls=ghost_rolls,
            seed_offset=seed_offset,
        )
        return drums


# ---------------------------------------------------------------------------
# 26. Batch 9 World / IDM Polyrhythm Engine (`IDMPolyEvent`, `IDMPolyrhythmEngine`)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class IDMPolyEvent:  # pylint: disable=too-many-instance-attributes
    """Single polyrhythmic IDM trigger with rush/drag micro-timing & 32nd/64th micro-ratchets."""

    sample: int
    bar: int
    step_in_cycle: int
    cycle_len: int
    voice: str
    velocity: float = 0.85
    pan: float = 0.0
    jitter_ms: float = 0.0
    ratchet_subdiv: int = 1
    ratchet_count: int = 1


class IDMPolyrhythmEngine:  # pylint: disable=too-many-instance-attributes
    """Interlocking 5/8 and 7/8 polyrhythm sequencer over 4/4 with micro-timing & ratchets.

    Advances odd-length cycles (5/8, 7/8, etc.) continuously across 4/4 barlines, applies
    asymmetric rush/drag micro-timing jitter (default ``-12 ms`` to ``+18 ms``), evaluates
    per-step trigger probabilities, and injects crisp 32nd- or 64th-note micro-ratchet bursts.
    """

    def __init__(  # pylint: disable=too-many-arguments
        self,
        samples_per_bar: int,
        *,
        rush_ms: float = 12.0,
        drag_ms: float = 18.0,
        ratchet_prob: float = 0.16,
        seed: int = 9501,
        sample_rate: int = SAMPLE_RATE,
    ) -> None:
        self.samples_per_bar = max(64, int(samples_per_bar))
        self.rush_ms = float(np.clip(abs(rush_ms), 0.0, 35.0))
        self.drag_ms = float(np.clip(abs(drag_ms), 0.0, 45.0))
        self.ratchet_prob = float(np.clip(ratchet_prob, 0.0, 1.0))
        self.seed = int(seed)
        self.sample_rate = int(sample_rate)

    def generate_polyrhythm_steps(  # pylint: disable=too-many-arguments,too-many-locals
        self,
        bars: int,
        *,
        cycle_steps: int = 5,
        base_subdiv: int = 8,
        pulses: Optional[int] = None,
        rotation: int = 0,
        voice: str = "perc",
        base_velocity: float = 0.85,
        prob: float = 0.90,
        ratchet_prob: Optional[float] = None,
        ratchet_subdiv: int = 64,
        pan_spread: float = 0.35,
        jitter_scale: float = 1.0,
        seed_offset: int = 0,
    ) -> list[IDMPolyEvent]:
        """Generate continuous odd-meter (e.g. 5/8 or 7/8) step events across a 4/4 grid."""
        n_bars = max(1, int(bars))
        subdiv = max(4, int(base_subdiv))
        cyc = max(2, int(cycle_steps))
        total_ticks = n_bars * subdiv
        total_samples = n_bars * self.samples_per_bar

        default_pulses = {5: 3, 7: 4, 3: 2, 9: 5}.get(cyc, max(1, cyc // 2 + 1))
        n_pulses = max(1, min(cyc, int(pulses if pulses is not None else default_pulses)))
        active_set = set(euclidean_pattern(n_pulses, cyc, rotation=rotation))

        r_prob = (
            self.ratchet_prob
            if ratchet_prob is None
            else float(np.clip(ratchet_prob, 0.0, 1.0))
        )
        r_sub = 32 if int(ratchet_subdiv) <= 32 else 64
        j_scale = float(np.clip(jitter_scale, 0.0, 1.5))
        rng = np.random.default_rng(self.seed + int(seed_offset))
        events: list[IDMPolyEvent] = []

        for tick in range(total_ticks):
            step_c = tick % cyc
            if step_c not in active_set:
                continue
            # Cycle head (step 0) is slightly more reliable; interior hits use step probability
            step_p = min(1.0, float(prob) + (0.08 if step_c == 0 else 0.0))
            if step_p < 1.0 and float(rng.random()) > step_p:
                continue

            base_sample = (tick * self.samples_per_bar) // subdiv
            # Asymmetric rush/drag micro-timing jitter in [-rush_ms, +drag_ms]
            if j_scale > 1e-4 and (self.rush_ms > 0.0 or self.drag_ms > 0.0):
                # Keep cycle heads tighter while interior syncopations rush/drag more expressively
                s_mult = (0.45 if step_c == 0 else 1.0) * j_scale
                jit_ms = float(rng.uniform(-self.rush_ms * s_mult, self.drag_ms * s_mult))
            else:
                jit_ms = 0.0
            jit_samples = int(round(jit_ms * 0.001 * float(self.sample_rate)))
            sample_pos = int(np.clip(base_sample + jit_samples, 0, max(0, total_samples - 1)))
            bar_idx = min(n_bars - 1, sample_pos // self.samples_per_bar)

            # Organic cycle-accent velocity contour
            vel_accent = 1.06 if step_c == 0 else (0.90 if step_c % 2 == 0 else 0.78)
            vel = float(
                np.clip(base_velocity * vel_accent * float(rng.uniform(0.90, 1.08)), 0.12, 1.20)
            )

            # Trigger probabilistic 32nd/64th-note micro-ratchet bursts on non-downbeat accents
            do_ratchet = r_prob > 0.0 and float(rng.random()) < r_prob
            if do_ratchet:
                r_count = int(rng.integers(2, 5)) if r_sub == 32 else int(rng.integers(3, 6))
                r_sub_used = r_sub
            else:
                r_count = 1
                r_sub_used = 1

            pan = float(np.clip(rng.uniform(-pan_spread, pan_spread), -0.95, 0.95))
            events.append(
                IDMPolyEvent(
                    sample=sample_pos,
                    bar=bar_idx,
                    step_in_cycle=step_c,
                    cycle_len=cyc,
                    voice=str(voice),
                    velocity=vel,
                    pan=pan,
                    jitter_ms=jit_ms,
                    ratchet_subdiv=r_sub_used,
                    ratchet_count=r_count,
                )
            )

        return events

    def generate_interlocking_pattern(  # pylint: disable=too-many-arguments,too-many-locals
        self,
        bars: int,
        *,
        mode: str = "groove",
        seed_offset: int = 0,
    ) -> list[IDMPolyEvent]:
        """Build a complete interlocking 5/8 + 7/8 over 4/4 IDM pattern."""
        n_bars = max(1, int(bars))
        m_key = str(mode).strip().lower()
        events: list[IDMPolyEvent] = []
        rng = np.random.default_rng(self.seed + 700 + int(seed_offset))

        # 1) Grounding 4/4 IDM kick & rim/snare skeleton with subtle micro-timing
        for b_idx in range(n_bars):
            bar_base = b_idx * self.samples_per_bar
            if m_key == "sparse":
                k_steps = ((0, 0.92, 0.95), (10, 0.72, 0.72))
                s_steps = ((12, 0.68, 0.75),)
            elif m_key == "breakdown":
                k_steps = ((0, 0.62, 0.65),)
                s_steps = ((6, 0.52, 0.62), (14, 0.56, 0.68))
            elif m_key == "dense":
                k_steps = ((0, 1.00, 1.0), (5, 0.76, 0.78), (10, 0.92, 0.92), (14, 0.68, 0.64))
                s_steps = ((4, 0.88, 0.94), (11, 0.62, 0.68), (12, 0.94, 0.96))
            else:  # "groove"
                k_steps = ((0, 0.98, 1.0), (6, 0.74, 0.72), (10, 0.90, 0.88))
                s_steps = ((4, 0.84, 0.92), (12, 0.90, 0.95), (15, 0.54, 0.58))

            for st, vel, p_hit in k_steps:
                if float(rng.random()) > p_hit:
                    continue
                jit_ms = (
                    float(rng.uniform(-self.rush_ms * 0.28, self.drag_ms * 0.35))
                    if st > 0
                    else 0.0
                )
                jit_s = int(round(jit_ms * 0.001 * self.sample_rate))
                pos = max(0, bar_base + (st * self.samples_per_bar) // 16 + jit_s)
                events.append(
                    IDMPolyEvent(
                        sample=pos,
                        bar=b_idx,
                        step_in_cycle=st,
                        cycle_len=16,
                        voice="kick",
                        velocity=vel,
                        pan=0.0,
                        jitter_ms=jit_ms,
                    )
                )

            for st, vel, p_hit in s_steps:
                if float(rng.random()) > p_hit:
                    continue
                jit_ms = float(rng.uniform(-self.rush_ms * 0.65, self.drag_ms * 0.75))
                jit_s = int(round(jit_ms * 0.001 * self.sample_rate))
                pos = max(0, bar_base + (st * self.samples_per_bar) // 16 + jit_s)
                is_ratch = (m_key in ("groove", "dense")) and float(rng.random()) < (
                    self.ratchet_prob * (1.25 if m_key == "dense" else 0.85)
                )
                events.append(
                    IDMPolyEvent(
                        sample=pos,
                        bar=b_idx,
                        step_in_cycle=st,
                        cycle_len=16,
                        voice="snare" if st in (4, 12) else "rim",
                        velocity=vel,
                        pan=float(rng.uniform(-0.18, 0.18)),
                        jitter_ms=jit_ms,
                        ratchet_subdiv=64 if is_ratch else 1,
                        ratchet_count=int(rng.integers(3, 5)) if is_ratch else 1,
                    )
                )

        # 2) Interlocking 5/8 polyrhythm layer (rim / ghost clicks wrapping continuously across 4/4)
        poly5_prob = 0.70 if m_key in ("sparse", "breakdown") else 0.88
        poly5_ratch = self.ratchet_prob * (0.55 if m_key == "breakdown" else 1.15)
        events.extend(
            self.generate_polyrhythm_steps(
                n_bars,
                cycle_steps=5,
                base_subdiv=8,
                pulses=3,
                rotation=0,
                voice="rim",
                base_velocity=0.68 if m_key == "breakdown" else 0.78,
                prob=poly5_prob,
                ratchet_prob=poly5_ratch,
                ratchet_subdiv=64,
                pan_spread=0.38,
                seed_offset=seed_offset + 101,
            )
        )

        # 3) Interlocking 7/8 polyrhythm layer (micro-hat / glitch ticks wrapping across 4/4)
        poly7_prob = 0.62 if m_key == "sparse" else (0.76 if m_key == "breakdown" else 0.90)
        poly7_ratch = self.ratchet_prob * (1.35 if m_key == "dense" else 0.95)
        events.extend(
            self.generate_polyrhythm_steps(
                n_bars,
                cycle_steps=7,
                base_subdiv=8,
                pulses=4,
                rotation=1,
                voice="tick",
                base_velocity=0.58 if m_key == "breakdown" else 0.70,
                prob=poly7_prob,
                ratchet_prob=poly7_ratch,
                ratchet_subdiv=32,
                pan_spread=0.52,
                seed_offset=seed_offset + 211,
            )
        )

        events.sort(key=lambda e: e.sample)
        return events

    def render_events(  # pylint: disable=too-many-locals
        self,
        events: Sequence[IDMPolyEvent],
        bars: int,
        voices: dict[str, np.ndarray | Callable[..., np.ndarray]],
        *,
        gain: float = 1.0,
    ) -> np.ndarray:
        """Render IDMPolyEvents into a stereo buffer, expanding 32nd/64th micro-ratchets cleanly."""
        total_samples = max(0, int(bars) * self.samples_per_bar)
        buf = make_stereo_buffer(total_samples)
        if not events or total_samples == 0:
            return buf

        for ev in events:
            src = voices.get(ev.voice)
            if src is None:
                continue

            if ev.ratchet_count <= 1 or ev.ratchet_subdiv <= 1:
                dur_s = (self.samples_per_bar / 16.0) / float(self.sample_rate)
                smp = _resolve_event_audio(src, dur_s, ev.velocity)
                mix_into(buf, smp, ev.sample, gain=ev.velocity * gain, pan=ev.pan)
                continue

            # Crisp 32nd/64th micro-ratchet burst with tapered velocities & subtle stereo drift
            sub_span = max(32, self.samples_per_bar // int(ev.ratchet_subdiv))
            sub_dur_s = max(0.012, sub_span / float(self.sample_rate))
            n_hits = max(2, int(ev.ratchet_count))
            vel_ramp = np.linspace(0.95, 0.42, n_hits, dtype=np.float32)
            for r_i in range(n_hits):
                r_pos = ev.sample + r_i * sub_span
                if r_pos >= total_samples:
                    break
                r_vel = float(ev.velocity * vel_ramp[r_i])
                raw = _resolve_event_audio(src, sub_dur_s, r_vel)
                clipped = raw[: min(raw.shape[0], int(sub_span * 1.12))]
                clean = _apply_micro_fades(
                    clipped, fade_in_ms=0.8, fade_out_ms=2.0, sample_rate=self.sample_rate
                )
                r_pan = float(np.clip(ev.pan + (r_i - 0.5 * (n_hits - 1)) * 0.14, -0.95, 0.95))
                mix_into(buf, clean, r_pos, gain=r_vel * gain, pan=r_pan)

        return buf.astype(np.float32)


# ---------------------------------------------------------------------------
# 23. Pattern-Chain Arranger (`ChainSlot`, `PatternChainSequencer`)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ChainSlot:
    """Single reusable pattern-chain block for Elektron/SP-404 style arrangement."""

    pattern_id: str
    repeats: int = 1
    mutate_on_repeat: bool = False
    mutation_mode: str = "evolve"
    fill_every: Optional[int] = None
    fill_pattern_id: Optional[str] = None
    gain: float = 1.0


class PatternChainSequencer:  # pylint: disable=too-many-instance-attributes
    """Hardware-style pattern-chain arranger with auto turnaround fills & mutations.

    Chains reusable 1-bar pattern templates (``A``, ``B``, ``A'``, ``FILL``, ``CUTOUT``),
    automatically swaps in turnaround fills every ``N``th bar, and applies deterministic
    :class:`PatternMutator` variations on repeat passes without hand-unrolling long bar
    arrays.
    """

    def __init__(  # pylint: disable=too-many-arguments
        self,
        samples_per_bar: int,
        *,
        steps_per_bar: int = 16,
        fill_every: int = 4,
        fill_pattern_id: str = "FILL",
        harmony: Optional[HarmonyTrack] = None,
        swing: float = 0.50,
        jitter_ms: float = 0.0,
        seed: int = 7601,
        sample_rate: int = SAMPLE_RATE,
    ) -> None:
        self.samples_per_bar = max(1, int(samples_per_bar))
        self.steps_per_bar = max(1, int(steps_per_bar))
        self.fill_every = max(0, int(fill_every))
        self.fill_pattern_id = str(fill_pattern_id)
        self.harmony = harmony
        self.swing = float(np.clip(swing, 0.50, 0.62))
        self.jitter_ms = max(0.0, float(jitter_ms))
        self.seed = int(seed)
        self.sample_rate = int(sample_rate)

    def _mutate_events(
        self,
        events: Sequence[StepEvent],
        mode: str,
        pass_index: int,
        bar_number: int,
    ) -> list[StepEvent]:
        """Apply a deterministic PatternMutator transformation for a repeat pass."""
        mutator = PatternMutator(
            steps_per_bar=self.steps_per_bar,
            harmony=self.harmony,
            seed=self.seed + pass_index * 97 + bar_number * 13,
        )
        m_key = str(mode).strip().lower()
        if m_key == "invert_tail":
            return mutator.invert_tail(
                events,
                tail_steps=max(2, self.steps_per_bar // 4),
                pattern_steps=self.steps_per_bar,
                bar_number=bar_number,
            )
        if m_key == "octave_scatter":
            return mutator.octave_scatter(
                events,
                prob=min(0.55, 0.22 + 0.10 * pass_index),
                bar_number=bar_number,
            )
        if m_key in ("syncopate", "syncopate_shift"):
            return mutator.syncopate_shift(
                events,
                shift_steps=-1 if (pass_index % 2 == 1) else 1,
                pattern_steps=self.steps_per_bar,
            )
        # Default "evolve": apply deterministic PatternMutator progression on repeat passes
        if pass_index % 2 == 1:
            return mutator.syncopate_shift(
                events,
                shift_steps=-1,
                pattern_steps=self.steps_per_bar,
            )
        return mutator.evolve_pattern(
            events,
            total_bars=1,
            fill_every=1,
            mutations=("invert_tail", "octave_scatter"),
            start_bar_global=bar_number,
        )

    def plan_chain(  # pylint: disable=too-many-locals
        self,
        chain: Sequence[ChainSlot | str],
        patterns: dict[str, Sequence[StepEvent] | np.ndarray | None],
        *,
        start_bar: int = 0,
    ) -> list[dict[str, Any]]:
        """Expand a chain of pattern IDs / ChainSlots into a bar-by-bar schedule."""
        schedule: list[dict[str, Any]] = []
        seen_passes: dict[str, int] = {}
        bar_cursor = int(start_bar)

        for item in chain:
            slot = (
                item
                if isinstance(item, ChainSlot)
                else ChainSlot(pattern_id=str(item), repeats=1)
            )
            reps = max(1, int(slot.repeats))
            fill_n = self.fill_every if slot.fill_every is None else max(0, int(slot.fill_every))
            fill_id = (
                self.fill_pattern_id
                if slot.fill_pattern_id is None
                else str(slot.fill_pattern_id)
            )

            for _ in range(reps):
                pass_idx = seen_passes.get(slot.pattern_id, 0)
                seen_passes[slot.pattern_id] = pass_idx + 1

                is_cutout = slot.pattern_id.upper() == "CUTOUT"
                is_fill_bar = (
                    (not is_cutout)
                    and fill_n > 0
                    and ((bar_cursor + 1) % fill_n == 0)
                    and (fill_id in patterns)
                )
                resolved_id = fill_id if is_fill_bar else slot.pattern_id
                raw_pat = None if is_cutout else patterns.get(resolved_id)

                is_mutated = False
                resolved_payload: Any = raw_pat
                is_step_list = (
                    isinstance(raw_pat, (list, tuple))
                    and bool(raw_pat)
                    and isinstance(raw_pat[0], StepEvent)
                )
                if (not is_fill_bar) and slot.mutate_on_repeat and pass_idx > 0 and is_step_list:
                    resolved_payload = self._mutate_events(
                        raw_pat,
                        mode=slot.mutation_mode,
                        pass_index=pass_idx,
                        bar_number=bar_cursor + 1,
                    )
                    is_mutated = True

                schedule.append(
                    {
                        "bar_index": bar_cursor,
                        "slot_id": slot.pattern_id,
                        "resolved_id": resolved_id,
                        "is_fill": is_fill_bar,
                        "is_cutout": is_cutout,
                        "is_mutated": is_mutated,
                        "pass_index": pass_idx,
                        "gain": float(slot.gain),
                        "payload": resolved_payload,
                    }
                )
                bar_cursor += 1

        return schedule

    def render_chain(  # pylint: disable=too-many-arguments,too-many-locals
        self,
        chain: Sequence[ChainSlot | str],
        patterns: dict[str, Sequence[StepEvent] | np.ndarray | None],
        *,
        voice_fn: Optional[Callable[[Any, float, float], np.ndarray]] = None,
        start_bar: int = 0,
        bar_offset: int = 0,
    ) -> np.ndarray:
        """Render a full pattern chain into an exact ``(bars * samples_per_bar, 2)`` buffer."""
        schedule = self.plan_chain(chain, patterns, start_bar=start_bar)
        n_bars = len(schedule)
        out = make_stereo_buffer(n_bars * self.samples_per_bar)
        if n_bars == 0:
            return out

        for idx, entry in enumerate(schedule):
            s0 = idx * self.samples_per_bar
            s1 = s0 + self.samples_per_bar
            payload = entry["payload"]
            gain = np.float32(entry["gain"])
            if payload is None or entry["is_cutout"] or gain <= 0.0:
                continue

            if isinstance(payload, np.ndarray):
                clip = to_stereo(payload)
                copy_len = min(self.samples_per_bar, clip.shape[0])
                out[s0 : s0 + copy_len] += clip[:copy_len] * gain
            else:
                ev_list = list(payload)
                if not ev_list:
                    continue
                abs_bar = int(entry["bar_index"]) + int(bar_offset)
                fill_bars = (abs_bar,) if entry["is_fill"] else ()
                bar_audio = render_step_sequence(
                    ev_list,
                    self.samples_per_bar,
                    bars=1,
                    steps_per_bar=self.steps_per_bar,
                    swing=self.swing,
                    jitter_ms=self.jitter_ms,
                    voice_fn=voice_fn,
                    fill_bars=fill_bars,
                    bar_offset=abs_bar,
                    seed=self.seed + idx * 31 + 17,
                    sample_rate=self.sample_rate,
                )
                out[s0:s1] += bar_audio * gain

        return out.astype(np.float32)


# ---------------------------------------------------------------------------
# 24. Multi-Band / Multi-Stem Sidechain Router (`PumpTarget`, `SidechainPumpMatrix`)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PumpTarget:  # pylint: disable=too-many-instance-attributes
    """Per-stem ducking specification for :class:`SidechainPumpMatrix`."""

    stem_name: str
    depth: float = 0.55
    release_ms: float = 110.0
    slope: float = 1.0
    band_mode: str = "full"  # "full", "sub_only", "mid_high", "split"
    crossover_hz: float = 120.0
    low_depth: Optional[float] = None
    high_depth: Optional[float] = None
    trigger_lowpass_hz: Optional[float] = None


class SidechainPumpMatrix:
    """Multi-band / multi-stem groovebox pumping router driven by kick + snare transients."""

    def __init__(
        self,
        targets: Sequence[PumpTarget] = (),
        *,
        kick_weight: float = 1.0,
        snare_weight: float = 0.65,
        sample_rate: int = SAMPLE_RATE,
    ) -> None:
        self.targets: dict[str, PumpTarget] = {t.stem_name: t for t in targets}
        self.kick_weight = max(0.0, float(kick_weight))
        self.snare_weight = max(0.0, float(snare_weight))
        self.sample_rate = int(sample_rate)

    def build_trigger(
        self,
        kick_trigger: np.ndarray,
        snare_trigger: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Combine kick and optional snare trigger stems into a unified sidechain key."""
        k_st = to_stereo(kick_trigger)
        n = k_st.shape[0]
        combined = k_st * np.float32(self.kick_weight)
        if snare_trigger is not None and self.snare_weight > 0.0:
            s_st = to_stereo(snare_trigger)
            copy_n = min(n, s_st.shape[0])
            combined[:copy_n] += s_st[:copy_n] * np.float32(self.snare_weight)
        return combined.astype(np.float32)

    def compute_envelope(
        self,
        trigger: np.ndarray,
        target: PumpTarget,
        *,
        depth_override: Optional[float] = None,
    ) -> np.ndarray:
        """Compute shaped ducking gain curve in ``[1 - depth, 1.0]`` for a target."""
        depth = float(
            np.clip(
                target.depth if depth_override is None else depth_override,
                0.0,
                0.96,
            )
        )
        if depth <= 1e-6 or trigger.shape[0] == 0:
            return np.ones(trigger.shape[0], dtype=np.float32)

        rel_ms = float(np.clip(target.release_ms, 12.0, 600.0))
        base_env = compute_sidechain_envelope(
            trigger,
            duck_depth=depth,
            release_ms=rel_ms,
            lowpass_hz=target.trigger_lowpass_hz,
            sample_rate=self.sample_rate,
        )
        slope = float(np.clip(target.slope, 0.35, 3.0))
        if abs(slope - 1.0) > 1e-4:
            norm_duck = np.clip((1.0 - base_env) / max(1e-6, depth), 0.0, 1.0)
            shaped = 1.0 - depth * (norm_duck ** slope)
            return np.clip(shaped, 1.0 - depth, 1.0).astype(np.float32)
        return base_env.astype(np.float32)

    def apply_target(  # pylint: disable=too-many-locals
        self,
        stem_audio: np.ndarray,
        trigger: np.ndarray,
        target: PumpTarget,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Apply single- or split-band sidechain pumping to one stereo stem."""
        st = to_stereo(stem_audio)
        n = st.shape[0]
        if n == 0:
            return st.copy(), np.zeros(0, dtype=np.float32)

        trig = trigger[:n] if trigger.shape[0] >= n else np.pad(
            to_stereo(trigger), ((0, n - trigger.shape[0]), (0, 0))
        )
        mode = str(target.band_mode).strip().lower()
        xover = float(np.clip(target.crossover_hz, 60.0, 2000.0))

        if mode == "full":
            env = self.compute_envelope(trig, target)
            return (st * env[:, np.newaxis]).astype(np.float32), env

        low_b, mid_b, high_b = multiband_split(
            st, low_hz=xover, high_hz=max(xover * 2.5, 2400.0), sample_rate=self.sample_rate
        )
        upper = mid_b + high_b

        if mode == "sub_only":
            env = self.compute_envelope(trig, target)
            out = (low_b * env[:, np.newaxis]) + upper
            return out.astype(np.float32), env
        if mode == "mid_high":
            env = self.compute_envelope(trig, target)
            out = low_b + (upper * env[:, np.newaxis])
            return out.astype(np.float32), env
        if mode == "split":
            lo_d = target.depth if target.low_depth is None else target.low_depth
            hi_d = target.depth if target.high_depth is None else target.high_depth
            env_lo = self.compute_envelope(trig, target, depth_override=lo_d)
            env_hi = self.compute_envelope(trig, target, depth_override=hi_d)
            out = (low_b * env_lo[:, np.newaxis]) + (upper * env_hi[:, np.newaxis])
            return out.astype(np.float32), env_lo

        raise ValueError(
            f"Unsupported PumpTarget.band_mode {target.band_mode!r}; "
            "expected 'full', 'sub_only', 'mid_high', or 'split'"
        )

    def process_stems(
        self,
        stems: dict[str, np.ndarray],
        kick_trigger: np.ndarray,
        snare_trigger: Optional[np.ndarray] = None,
    ) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
        """Process a dictionary of stems using configured PumpTargets."""
        trigger = self.build_trigger(kick_trigger, snare_trigger)
        processed: dict[str, np.ndarray] = {}
        envelopes: dict[str, np.ndarray] = {}

        for name, audio in stems.items():
            target = self.targets.get(name)
            if target is None:
                processed[name] = to_stereo(audio)
                envelopes[name] = np.ones(processed[name].shape[0], dtype=np.float32)
            else:
                out_audio, env = self.apply_target(audio, trigger, target)
                processed[name] = out_audio
                envelopes[name] = env

        return processed, envelopes


# ---------------------------------------------------------------------------
# 25. Exaggerated Performance FX Macro (`AccentFlangerDriveMacro`)
# ---------------------------------------------------------------------------


class AccentFlangerDriveMacro:  # pylint: disable=too-many-instance-attributes
    """Tempo-synced phonk FX macro: comb-flanger sweep + drive ramp + stutter bursts."""

    def __init__(  # pylint: disable=too-many-arguments
        self,
        samples_per_bar: int,
        *,
        rate_schedule: str | Sequence[tuple[float, str]] = "1/8",
        lfo_shape: str = "triangle",
        flanger_base_ms: float = 2.2,
        flanger_depth_ms: float = 4.4,
        flanger_feedback: float = 0.42,
        flanger_mix: float = 0.52,
        bp_low_hz: float = 340.0,
        bp_high_hz: float = 3800.0,
        bp_mix: float = 0.34,
        drive_start: float = 1.6,
        drive_end: float = 4.8,
        drive_curve: str = "exp",
        stutter_division: Optional[str] = None,
        stutter_bars: Sequence[int] = (),
        stutter_reverse: bool = False,
        seed: int = 7701,
        sample_rate: int = SAMPLE_RATE,
    ) -> None:
        self.samples_per_bar = max(1, int(samples_per_bar))
        self.rate_schedule = rate_schedule
        self.lfo_shape = str(lfo_shape)
        self.flanger_base_ms = float(np.clip(flanger_base_ms, 0.3, 18.0))
        self.flanger_depth_ms = float(np.clip(flanger_depth_ms, 0.0, 16.0))
        self.flanger_feedback = float(np.clip(flanger_feedback, 0.0, 0.78))
        self.flanger_mix = float(np.clip(flanger_mix, 0.0, 1.0))
        self.bp_low_hz = float(np.clip(bp_low_hz, 80.0, 8000.0))
        self.bp_high_hz = float(np.clip(bp_high_hz, self.bp_low_hz + 40.0, 14000.0))
        self.bp_mix = float(np.clip(bp_mix, 0.0, 1.0))
        self.drive_start = float(np.clip(drive_start, 1.0, 10.0))
        self.drive_end = float(np.clip(drive_end, 1.0, 10.0))
        self.drive_curve = str(drive_curve)
        self.stutter_division = stutter_division
        self.stutter_bars = tuple(int(b) for b in stutter_bars)
        self.stutter_reverse = bool(stutter_reverse)
        self.seed = int(seed)
        self.sample_rate = int(sample_rate)

    def compute_curves(self, total_samples: int) -> dict[str, np.ndarray]:
        """Compute exact per-sample LFO, comb-delay, bandpass center, and drive curves."""
        n = max(0, int(total_samples))
        if n == 0:
            empty = np.zeros(0, dtype=np.float32)
            return {"lfo": empty, "delay_ms": empty, "center_hz": empty, "drive": empty}

        lfo = sync_lfo(
            n,
            self.samples_per_bar,
            rate_schedule=self.rate_schedule,
            shape=self.lfo_shape,
            bipolar=False,
            seed=self.seed,
        )
        delay_ms = (self.flanger_base_ms + self.flanger_depth_ms * lfo).astype(np.float32)
        center_hz = (
            self.bp_low_hz * ((self.bp_high_hz / self.bp_low_hz) ** lfo)
        ).astype(np.float32)

        u = np.linspace(0.0, 1.0, n, dtype=np.float64)
        c_key = self.drive_curve.strip().lower()
        if c_key == "cosine":
            w = 0.5 - 0.5 * np.cos(np.pi * u)
        elif c_key == "arch":
            w = np.sin(np.pi * u)
        elif c_key == "linear":
            w = u
        else:  # "exp"
            w = u ** 1.65
        drive = (self.drive_start + (self.drive_end - self.drive_start) * w).astype(np.float32)
        return {
            "lfo": lfo.astype(np.float32),
            "delay_ms": delay_ms,
            "center_hz": center_hz,
            "drive": drive,
        }

    def render_automation(  # pylint: disable=too-many-arguments
        self,
        total_samples: int,
        *,
        start_bar: int = 1,
        start_sec: Optional[float] = None,
        label: str = "AccentFlangerDriveMacro",
        track: str = "master",
    ) -> dict[str, Any]:
        """Return JSON-serializable telemetry for ``arrangement_map.json``."""
        n = max(1, int(total_samples))
        curves = self.compute_curves(n)
        bars_span = max(1, int(round(n / float(self.samples_per_bar))))
        end_bar = int(start_bar) + bars_span - 1
        t0 = (
            float(start_sec)
            if start_sec is not None
            else ((int(start_bar) - 1) * self.samples_per_bar) / float(self.sample_rate)
        )
        t1 = t0 + (n / float(self.sample_rate))
        rate_desc = (
            self.rate_schedule
            if isinstance(self.rate_schedule, str)
            else " -> ".join(str(r) for _, r in self.rate_schedule)
        )
        return {
            "start_bar": int(start_bar),
            "end_bar": int(end_bar),
            "start_sec": round(t0, 4),
            "end_sec": round(t1, 4),
            "track": str(track),
            "param": "flanger_drive_macro",
            "label": str(label),
            "from_val": f"{self.drive_start:.2f}x",
            "to_val": f"{self.drive_end:.2f}x",
            "drive_range": [round(self.drive_start, 3), round(self.drive_end, 3)],
            "peak_drive": round(float(np.max(curves["drive"])), 3),
            "mean_drive": round(float(np.mean(curves["drive"])), 3),
            "flanger_range_ms": [
                round(self.flanger_base_ms, 2),
                round(self.flanger_base_ms + self.flanger_depth_ms, 2),
            ],
            "bp_range_hz": [round(self.bp_low_hz, 1), round(self.bp_high_hz, 1)],
            "rate_schedule": rate_desc,
            "stutter_division": self.stutter_division,
            "stutter_bars": list(self.stutter_bars),
        }

    def apply(  # pylint: disable=too-many-locals,too-many-statements
        self,
        audio: np.ndarray,
        *,
        wet: float = 1.0,
    ) -> np.ndarray:
        """Apply comb-flanger sweep, resonant bandpass, drive ramp, and optional stutter."""
        dry = to_stereo(audio)
        n = dry.shape[0]
        if n == 0:
            return dry.copy()

        curves = self.compute_curves(n)
        idx = np.arange(n, dtype=np.float64)

        # 1) Stereo quadrature comb-flanger modulated by sync_lfo
        lfo_l = curves["lfo"].astype(np.float64)
        lfo_r = sync_lfo(
            n,
            self.samples_per_bar,
            rate_schedule=self.rate_schedule,
            shape=self.lfo_shape,
            bipolar=False,
            phase_offset=0.25,
            seed=self.seed + 11,
        ).astype(np.float64)
        d_samp_l = (self.flanger_base_ms + self.flanger_depth_ms * lfo_l) * (
            self.sample_rate / 1000.0
        )
        d_samp_r = (self.flanger_base_ms + self.flanger_depth_ms * lfo_r) * (
            self.sample_rate / 1000.0
        )
        read_l = np.clip(idx - d_samp_l, 0.0, float(n - 1))
        read_r = np.clip(idx - d_samp_r, 0.0, float(n - 1))
        tap1_l = np.interp(read_l, idx, dry[:, 0].astype(np.float64))
        tap1_r = np.interp(read_r, idx, dry[:, 1].astype(np.float64))
        # Second harmonic comb feedback tap for metallic jet-flanger resonance
        read2_l = np.clip(idx - 2.0 * d_samp_l, 0.0, float(n - 1))
        read2_r = np.clip(idx - 2.0 * d_samp_r, 0.0, float(n - 1))
        tap2_l = np.interp(read2_l, idx, dry[:, 0].astype(np.float64))
        tap2_r = np.interp(read2_r, idx, dry[:, 1].astype(np.float64))

        flanged = np.empty_like(dry)
        fb = self.flanger_feedback
        flanged[:, 0] = (
            dry[:, 0] * (1.0 - self.flanger_mix)
            + (tap1_l + fb * tap2_l) * (self.flanger_mix / (1.0 + fb))
        ).astype(np.float32)
        flanged[:, 1] = (
            dry[:, 1] * (1.0 - self.flanger_mix)
            + (tap1_r + fb * tap2_r) * (self.flanger_mix / (1.0 + fb))
        ).astype(np.float32)

        # 2) Sweeping resonant bandpass morph (low/mid/high 3-point crossfade for speed & zero clicks)
        if self.bp_mix > 1e-4:
            mid_hz = math.sqrt(self.bp_low_hz * self.bp_high_hz)
            bp_lo = biquad_bandpass(
                flanged, self.bp_low_hz, q_factor=3.2, sample_rate=self.sample_rate
            )
            bp_md = biquad_bandpass(
                flanged, mid_hz, q_factor=3.4, sample_rate=self.sample_rate
            )
            bp_hi = biquad_bandpass(
                flanged, self.bp_high_hz, q_factor=3.2, sample_rate=self.sample_rate
            )
            lfo_f = curves["lfo"]
            w_lo = np.clip(1.0 - 2.0 * lfo_f, 0.0, 1.0)[:, np.newaxis]
            w_md = np.clip(1.0 - np.abs(2.0 * lfo_f - 1.0), 0.0, 1.0)[:, np.newaxis]
            w_hi = np.clip(2.0 * lfo_f - 1.0, 0.0, 1.0)[:, np.newaxis]
            bp_swept = (bp_lo * w_lo + bp_md * w_md + bp_hi * w_hi).astype(np.float32)
            shaped = (
                flanged * (1.0 - self.bp_mix) + bp_swept * self.bp_mix
            ).astype(np.float32)
        else:
            shaped = flanged

        # 3) Progressive drive_ramp saturation
        driven = drive_ramp(shaped, curves["drive"], sample_rate=self.sample_rate)

        # 4) Optional gated stutter / beat-repeat / reverse slice bursts on specified 0-based bars
        if self.stutter_division and self.stutter_bars:
            div_map = {"1/4": 4, "1/8": 8, "1/16": 16, "1/32": 32}
            div_n = div_map.get(str(self.stutter_division).strip(), 16)
            rep_len = max(64, self.samples_per_bar // div_n)
            for b_idx in self.stutter_bars:
                s0 = int(b_idx) * self.samples_per_bar
                s1 = min(n, s0 + self.samples_per_bar)
                if s0 < 0 or s0 >= n or (s1 - s0) < rep_len * 2:
                    continue
                seg = driven[s0:s1]
                # Apply beat-repeat stutter across the final half of the bar
                half_off = (s1 - s0) // 2
                tail_len = (s1 - s0) - half_off
                n_reps = max(2, tail_len // rep_len)
                stut = effect_beat_repeat(
                    seg[half_off : half_off + rep_len],
                    repeat_samples=rep_len,
                    num_repeats=n_reps,
                    filter_rise=True,
                    sample_rate=self.sample_rate,
                )
                if self.stutter_reverse:
                    stut = slice_and_reverse(
                        stut,
                        slices=max(4, n_reps),
                        reverse_indices=tuple(range(1, max(4, n_reps), 2)),
                        sample_rate=self.sample_rate,
                    )
                copy_n = min(tail_len, stut.shape[0])
                seg = seg.copy()
                seg[half_off : half_off + copy_n] = stut[:copy_n]
                driven[s0:s1] = seg

        wet_c = float(np.clip(wet, 0.0, 1.0))
        out = dry * np.float32(1.0 - wet_c) + driven * np.float32(wet_c)
        return out.astype(np.float32)


# ---------------------------------------------------------------------------
# 26. Conditional Euclidean & Pre-Drop Pressure Fill Grid (`ProbabilityFillGrid`)
# ---------------------------------------------------------------------------


class ProbabilityFillGrid:
    """Bridges ``euclidean_pattern`` and ``StepEvent`` bar conditions for pressure fills.

    Auto-generates conditional Euclidean hi-hat/snare grooves (``"1:2"``, ``"2:2"``,
    ``"4:4"``, ``"fill"``) and accelerating 16th/32nd hi-hat & snare-roll pressure ramps
    across the final 1-2 beats before drops.
    """

    def __init__(  # pylint: disable=too-many-arguments
        self,
        samples_per_bar: int,
        *,
        steps_per_bar: int = 16,
        swing: float = 0.50,
        jitter_ms: float = 1.0,
        seed: int = 7801,
        sample_rate: int = SAMPLE_RATE,
    ) -> None:
        self.samples_per_bar = max(1, int(samples_per_bar))
        self.steps_per_bar = max(4, int(steps_per_bar))
        self.swing = float(np.clip(swing, 0.50, 0.62))
        self.jitter_ms = max(0.0, float(jitter_ms))
        self.seed = int(seed)
        self.sample_rate = int(sample_rate)

    def build_base_events(  # pylint: disable=too-many-arguments
        self,
        *,
        pulses: int = 11,
        steps: Optional[int] = None,
        rotation: int = 0,
        note_or_fn: Any = "hat",
        velocity: float = 0.78,
        accent_first: float = 1.12,
        prob: float = 0.92,
        condition: Optional[str] = "1:2",
        pan: float = 0.0,
    ) -> list[StepEvent]:
        """Create a conditional Euclidean StepEvent layer."""
        n_steps = self.steps_per_bar if steps is None else max(2, int(steps))
        events = euclidean_pattern(
            pulses,
            n_steps,
            rotation=rotation,
            note_or_fn=note_or_fn,
            velocity=velocity,
            accent_first=accent_first,
            prob=prob,
            pan=pan,
            condition=condition,
        )
        return list(events) if isinstance(events, list) else []

    def build_pressure_ramp_events(  # pylint: disable=too-many-arguments,too-many-locals
        self,
        *,
        ramp_beats: float = 1.5,
        note_or_fn: Any = "hat",
        condition: str = "fill",
        vel_start: float = 0.45,
        vel_end: float = 1.0,
        prob_start: float = 0.78,
        prob_end: float = 1.0,
        pan_start: float = -0.24,
        pan_end: float = 0.24,
        max_ratchet: int = 2,
    ) -> list[StepEvent]:
        """Generate accelerating 16th -> 32nd pressure-ramp StepEvents over final 1-2 beats."""
        clamped_beats = float(np.clip(ramp_beats, 0.5, 2.5))
        steps_per_beat = self.steps_per_bar / 4.0
        n_ramp_steps = max(2, min(self.steps_per_bar, int(round(clamped_beats * steps_per_beat))))
        start_step = self.steps_per_bar - n_ramp_steps
        top_ratchet = max(2, min(4, int(max_ratchet)))

        events: list[StepEvent] = []
        for idx in range(n_ramp_steps):
            step = start_step + idx
            frac = idx / float(max(1, n_ramp_steps - 1))
            # Accelerate subdivision from straight 16ths -> 32nds (ratchet=2) -> final burst
            if frac < 0.35:
                ratch = 1
            elif frac < 0.80:
                ratch = 2
            else:
                ratch = top_ratchet
            vel = float(vel_start + (vel_end - vel_start) * (frac ** 1.35))
            prob = float(np.clip(prob_start + (prob_end - prob_start) * frac, 0.05, 1.0))
            pan = float(np.clip(pan_start + (pan_end - pan_start) * frac, -0.95, 0.95))
            events.append(
                StepEvent(
                    step=step,
                    note_or_fn=note_or_fn,
                    velocity=vel,
                    prob=prob,
                    ratchet=ratch,
                    pan=pan,
                    duration_steps=1.0,
                    condition=condition,
                )
            )
        return events

    def build_bar_grid(  # pylint: disable=too-many-arguments
        self,
        *,
        hat_pulses: int = 11,
        snare_pulses: int = 5,
        hat_note: Any = "hat",
        snare_note: Any = "snare",
        ramp_beats: float = 1.5,
        fill_condition: str = "fill",
    ) -> list[StepEvent]:
        """Build a combined conditional Euclidean + pre-drop pressure-fill StepEvent grid."""
        events: list[StepEvent] = []
        # Odd bars ("1:2"): tight Euclidean hat pocket
        events.extend(
            self.build_base_events(
                pulses=hat_pulses,
                rotation=0,
                note_or_fn=hat_note,
                velocity=0.72,
                prob=0.94,
                condition="1:2",
                pan=-0.12,
            )
        )
        # Even bars ("2:2"): rotated slightly denser hat pocket with extra bounce
        events.extend(
            self.build_base_events(
                pulses=min(self.steps_per_bar, hat_pulses + 2),
                rotation=1,
                note_or_fn=hat_note,
                velocity=0.78,
                prob=0.90,
                condition="2:2",
                pan=0.14,
            )
        )
        # 4th bars ("4:4"): Euclidean ghost snare syncopation
        events.extend(
            self.build_base_events(
                pulses=snare_pulses,
                rotation=2,
                note_or_fn=snare_note,
                velocity=0.58,
                prob=0.82,
                condition="4:4",
                pan=-0.06,
            )
        )
        # Fill bars ("fill"): accelerating 16th/32nd hat + snare pressure ramps across final beats
        events.extend(
            self.build_pressure_ramp_events(
                ramp_beats=ramp_beats,
                note_or_fn=hat_note,
                condition=fill_condition,
                vel_start=0.48,
                vel_end=0.98,
                prob_start=0.85,
                prob_end=1.0,
                pan_start=-0.28,
                pan_end=0.28,
                max_ratchet=2,
            )
        )
        events.extend(
            self.build_pressure_ramp_events(
                ramp_beats=max(1.0, ramp_beats - 0.5),
                note_or_fn=snare_note,
                condition=fill_condition,
                vel_start=0.42,
                vel_end=1.0,
                prob_start=0.88,
                prob_end=1.0,
                pan_start=0.06,
                pan_end=-0.06,
                max_ratchet=2,
            )
        )
        return events

    def render_pressure_fill(  # pylint: disable=too-many-arguments
        self,
        bars: int,
        *,
        hat_voice: np.ndarray | Callable[..., np.ndarray],
        snare_voice: Optional[np.ndarray | Callable[..., np.ndarray]] = None,
        fill_bars: Optional[Sequence[int]] = None,
        hat_pulses: int = 11,
        snare_pulses: int = 5,
        ramp_beats: float = 1.5,
        bar_offset: int = 0,
    ) -> np.ndarray:
        """Render the conditional Euclidean + pressure-ramp fill grid into stereo audio."""
        n_bars = max(1, int(bars))
        resolved_fills = (
            tuple(fill_bars)
            if fill_bars is not None
            else (int(bar_offset) + n_bars - 1,)
        )
        grid = self.build_bar_grid(
            hat_pulses=hat_pulses,
            snare_pulses=snare_pulses,
            hat_note="hat",
            snare_note="snare",
            ramp_beats=ramp_beats,
            fill_condition="fill",
        )
        s_voice = snare_voice if snare_voice is not None else hat_voice

        def _dispatch(tag: Any, dur_s: float, vel: float) -> np.ndarray:
            src = s_voice if tag == "snare" else hat_voice
            return _resolve_event_audio(src, dur_s, vel)

        return render_step_sequence(
            grid,
            self.samples_per_bar,
            bars=n_bars,
            steps_per_bar=self.steps_per_bar,
            swing=self.swing,
            jitter_ms=self.jitter_ms,
            voice_fn=_dispatch,
            fill_bars=resolved_fills,
            bar_offset=bar_offset,
            seed=self.seed,
            sample_rate=self.sample_rate,
        )


# ---------------------------------------------------------------------------
# 27. Cross-Tempo Bridge Phase Integral Helper (`TempoBridgeRamp`)
# ---------------------------------------------------------------------------


class TempoBridgeRamp:  # pylint: disable=too-many-instance-attributes
    """Analytical piecewise-linear / cosine phase integral for smooth cross-tempo bridges.

    Computes exact beat-phase trajectories ``phase_at(t)`` and inverse trigger timestamps
    ``time_for_phase(beat)`` across multi-bar tempo ramps (e.g. 96 -> 116 BPM over 8 bars)
    so drums, bass, and melodic hits accelerate or decelerate smoothly without pitch-shifting.
    """

    def __init__(  # pylint: disable=too-many-arguments
        self,
        start_bpm: float,
        end_bpm: float,
        bars: int,
        *,
        beats_per_bar: int = 4,
        curve: str = "cosine",
        sample_rate: int = SAMPLE_RATE,
    ) -> None:
        b0 = float(start_bpm)
        b1 = float(end_bpm)
        if b0 <= 0.0 or b1 <= 0.0:
            raise ValueError(f"BPM values must be positive, got ({start_bpm}, {end_bpm})")
        n_bars = int(bars)
        if n_bars < 1:
            raise ValueError(f"bars must be >= 1, got {bars}")
        bpb = max(1, int(beats_per_bar))
        c_key = str(curve).strip().lower()
        if c_key not in ("linear", "cosine"):
            raise ValueError(f"Unknown curve {curve!r}; expected 'linear' or 'cosine'")

        self.start_bpm: float = b0
        self.end_bpm: float = b1
        self.bars: int = n_bars
        self.beats_per_bar: int = bpb
        self.curve: str = c_key
        self.sample_rate: int = int(sample_rate)

        self._total_beats: float = float(n_bars * bpb)
        # Exact total duration T such that integral_0^T (BPM(t)/60) dt == total_beats
        # holds analytically for both linear and raised-cosine S-curve BPM ramps.
        self._duration_seconds: float = (120.0 * self._total_beats) / (b0 + b1)
        self._total_samples: int = max(1, int(round(self._duration_seconds * float(self.sample_rate))))

    @property
    def total_beats(self) -> float:
        """Total beat span across the bridge (``bars * beats_per_bar``)."""
        return self._total_beats

    @property
    def duration_seconds(self) -> float:
        """Exact analytical duration in seconds for the full tempo ramp."""
        return self._duration_seconds

    @property
    def total_samples(self) -> int:
        """Integer sample length of the full tempo ramp."""
        return self._total_samples

    def bpm_at(self, t_sec: float) -> float:
        """Return instantaneous BPM at time ``t_sec`` (clamped to ``[0, duration_seconds]``)."""
        t = float(np.clip(t_sec, 0.0, self._duration_seconds))
        u = t / max(1e-12, self._duration_seconds)
        if self.curve == "linear":
            return self.start_bpm + (self.end_bpm - self.start_bpm) * u
        return self.start_bpm + (self.end_bpm - self.start_bpm) * 0.5 * (1.0 - math.cos(math.pi * u))

    def phase_at(self, t_sec: float) -> float:
        """Exact analytical beat phase ``phi(t) = integral_0^t (BPM(tau) / 60) dtau``."""
        t = float(np.clip(t_sec, 0.0, self._duration_seconds))
        b0 = self.start_bpm
        b1 = self.end_bpm
        dur = self._duration_seconds
        if self.curve == "linear":
            return (b0 * t + 0.5 * (b1 - b0) * (t * t) / max(1e-12, dur)) / 60.0
        avg_b = 0.5 * (b0 + b1)
        return (
            avg_b * t - ((b1 - b0) * dur / (2.0 * math.pi)) * math.sin(math.pi * t / max(1e-12, dur))
        ) / 60.0

    def time_for_phase(self, beat_phase: float) -> float:
        """Exact inverse ``t(phi)`` in seconds for ``beat_phase`` in ``[0, total_beats]``."""
        phi = float(np.clip(beat_phase, 0.0, self._total_beats))
        if phi <= 0.0:
            return 0.0
        if phi >= self._total_beats:
            return self._duration_seconds

        b0 = self.start_bpm
        b1 = self.end_bpm
        dur = self._duration_seconds
        if abs(b1 - b0) < 1e-9:
            return (60.0 * phi) / b0

        if self.curve == "linear":
            # Solve 0.5*(b1-b0)/dur * t^2 + b0 * t - 60*phi = 0
            a = 0.5 * (b1 - b0) / dur
            disc = max(0.0, b0 * b0 + 4.0 * a * 60.0 * phi)
            t_val = (-b0 + math.sqrt(disc)) / (2.0 * a)
            return float(np.clip(t_val, 0.0, dur))

        # Monotonic C1-smooth cosine ramp: Newton-Raphson converges to <1e-13 s in <= 8 iterations
        t_cur = dur * (phi / self._total_beats)
        for _ in range(10):
            err = self.phase_at(t_cur) - phi
            if abs(err) < 1e-12:
                break
            deriv = self.bpm_at(t_cur) / 60.0
            t_cur = float(np.clip(t_cur - err / max(1e-9, deriv), 0.0, dur))
        return t_cur

    def sample_for_beat(self, beat_phase: float) -> int:
        """Convert beat phase in ``[0, total_beats]`` to an exact integer sample offset."""
        return int(np.clip(round(self.time_for_phase(beat_phase) * float(self.sample_rate)), 0, self._total_samples))

    def bar_sample_boundaries(self) -> list[int]:
        """Return integer sample indices for bar boundaries ``0..bars`` (length ``bars + 1``)."""
        bounds = [self.sample_for_beat(float(b * self.beats_per_bar)) for b in range(self.bars)]
        bounds.append(self._total_samples)
        return bounds

    def step_samples(self, steps_per_bar: int = 16) -> list[int]:
        """Return integer sample start index for every step across the entire ramp."""
        spb = max(1, int(steps_per_bar))
        total_steps = self.bars * spb
        beats_per_step = float(self.beats_per_bar) / float(spb)
        return [self.sample_for_beat(float(st) * beats_per_step) for st in range(total_steps)]

    def step_duration_s(self, step_index: int, steps_per_bar: int = 16) -> float:
        """Return exact local duration in seconds for ``step_index`` (pitch-preserving)."""
        spb = max(1, int(steps_per_bar))
        beats_per_step = float(self.beats_per_bar) / float(spb)
        b0 = float(step_index) * beats_per_step
        b1 = float(step_index + 1) * beats_per_step
        t0 = self.time_for_phase(min(b0, self._total_beats))
        t1 = self.time_for_phase(min(b1, self._total_beats))
        if t1 > t0:
            return t1 - t0
        return (60.0 * beats_per_step) / self.end_bpm

    def bpm_curve(self, num_samples: Optional[int] = None) -> np.ndarray:
        """Return per-sample instantaneous BPM array across the ramp."""
        n = self._total_samples if num_samples is None else max(1, int(num_samples))
        u = np.linspace(0.0, 1.0, n, dtype=np.float64)
        if self.curve == "linear":
            vals = self.start_bpm + (self.end_bpm - self.start_bpm) * u
        else:
            vals = self.start_bpm + (self.end_bpm - self.start_bpm) * 0.5 * (1.0 - np.cos(np.pi * u))
        return vals.astype(np.float32)

    def render_events(  # pylint: disable=too-many-arguments,too-many-locals
        self,
        events: Sequence[StepEvent],
        *,
        steps_per_bar: int = 16,
        voice_fn: Optional[Callable[[Any, float, float], np.ndarray]] = None,
        swing: float = 0.50,
        jitter_ms: float = 0.0,
        fill_bars: Optional[Sequence[int]] = None,
        bar_offset: int = 0,
        seed: int = 7901,
    ) -> np.ndarray:
        """Render ``StepEvent`` triggers along the analytical tempo ramp without pitch-shifting."""
        spb = max(1, int(steps_per_bar))
        beats_per_step = float(self.beats_per_bar) / float(spb)
        out = make_stereo_buffer(self._total_samples)
        if not events:
            return out

        rng = np.random.default_rng(int(seed))
        fill_set = set(int(b) for b in (fill_bars or ()))
        sw = float(np.clip(swing, 0.50, 0.62))
        jitter_samps = max(0.0, float(jitter_ms)) * 0.001 * float(self.sample_rate)

        for bar_i in range(self.bars):
            global_bar = int(bar_offset) + bar_i
            is_fill = global_bar in fill_set
            for ev in events:
                if not eval_step_condition(ev.condition, global_bar, is_fill=is_fill):
                    continue
                if ev.prob < 1.0 and float(rng.random()) > ev.prob:
                    continue

                step_in_bar = int(ev.step) % spb
                # Optional MPC swing on odd 16th steps
                swing_shift = (sw - 0.50) * 2.0 * beats_per_step if (step_in_bar % 2 == 1) else 0.0
                base_beat = float(bar_i * self.beats_per_bar) + float(step_in_bar) * beats_per_step + swing_shift
                if base_beat >= self._total_beats:
                    continue

                ratchet = max(1, int(ev.ratchet))
                span_beats = max(0.05, float(ev.duration_steps)) * beats_per_step
                sub_beats = span_beats / float(ratchet)
                for r_idx in range(ratchet):
                    hit_beat = base_beat + float(r_idx) * sub_beats
                    if hit_beat >= self._total_beats:
                        break
                    t0 = self.time_for_phase(hit_beat)
                    t1 = self.time_for_phase(min(self._total_beats, hit_beat + sub_beats))
                    dur_s = max(0.015, t1 - t0) if t1 > t0 else (60.0 * sub_beats / self.end_bpm)
                    jit = int(round(float(rng.uniform(-jitter_samps, jitter_samps)))) if jitter_samps > 0.0 else 0
                    start_samp = int(
                        np.clip(round(t0 * float(self.sample_rate)) + jit, 0, self._total_samples - 1)
                    )
                    r_vel = float(ev.velocity) * (1.0 - 0.45 * (r_idx / float(max(1, ratchet - 1))) if ratchet > 1 else 1.0)
                    clip = _resolve_event_audio(ev.note_or_fn, dur_s, r_vel, voice_fn=voice_fn)
                    if ratchet > 1:
                        max_sub_n = max(16, int(round(dur_s * float(self.sample_rate))))
                        clip = _apply_micro_fades(clip[:max_sub_n], sample_rate=self.sample_rate)
                    mix_into(out, clip, start_samp, gain=1.0, pan=ev.pan)

        return out.astype(np.float32)


# ---------------------------------------------------------------------------
# 28. Equal-Power Crossfade Stem Bus (`CrossfadeStemBus`)
# ---------------------------------------------------------------------------


class CrossfadeStemBus:  # pylint: disable=too-many-instance-attributes
    """Equal-power crossfade automation between two genre drum/bass palettes.

    Maintains constant acoustic power (``cos^2(theta) + sin^2(theta) == 1``) across multi-bar
    transitions while keeping sub-bass ``< sub_mono_hz`` strictly mono, and integrates directly
    with :class:`LockState` and :func:`morph_states`.
    """

    def __init__(  # pylint: disable=too-many-arguments
        self,
        palette_a_tracks: Sequence[str] = (),
        palette_b_tracks: Sequence[str] = (),
        *,
        curve: str = "cosine",
        sub_mono_hz: float = 120.0,
        sample_rate: int = SAMPLE_RATE,
    ) -> None:
        c_key = str(curve).strip().lower()
        if c_key not in ("cosine", "linear", "exp"):
            raise ValueError(f"Unknown crossfade curve {curve!r}; expected 'cosine', 'linear', or 'exp'")
        self.palette_a_tracks: tuple[str, ...] = tuple(str(t) for t in palette_a_tracks)
        self.palette_b_tracks: tuple[str, ...] = tuple(str(t) for t in palette_b_tracks)
        self.curve: str = c_key
        self.sub_mono_hz: float = float(np.clip(sub_mono_hz, 60.0, 220.0))
        self.sample_rate: int = int(sample_rate)

    def equal_power_gains(
        self,
        total_samples: int,
        *,
        curve: Optional[str] = None,
        weight_curve: Optional[np.ndarray] = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return equal-power ``(gain_a, gain_b)`` curves satisfying ``gain_a^2 + gain_b^2 == 1``."""
        n = max(1, int(total_samples))
        if weight_curve is not None:
            w = np.clip(np.asarray(weight_curve, dtype=np.float64), 0.0, 1.0)
            if w.shape[0] != n:
                xp = np.linspace(0.0, 1.0, max(1, w.shape[0]), dtype=np.float64)
                xq = np.linspace(0.0, 1.0, n, dtype=np.float64)
                w = np.interp(xq, xp, w)
        else:
            c_key = self.curve if curve is None else str(curve).strip().lower()
            u = np.linspace(0.0, 1.0, n, dtype=np.float64)
            if c_key == "cosine":
                w = 0.5 * (1.0 - np.cos(np.pi * u))
            elif c_key == "linear":
                w = u
            elif c_key == "exp":
                w = u * u
            else:
                raise ValueError(
                    f"Unknown crossfade curve {c_key!r}; expected 'cosine', 'linear', or 'exp'"
                )
        theta = w * (0.5 * np.pi)
        gain_a = np.cos(theta).astype(np.float32)
        gain_b = np.sin(theta).astype(np.float32)
        return gain_a, gain_b

    def build_lock_states(  # pylint: disable=too-many-arguments
        self,
        name_a: str,
        name_b: str,
        *,
        extra_gains_a: Optional[dict[str, float]] = None,
        extra_gains_b: Optional[dict[str, float]] = None,
        state_a_kwargs: Optional[dict[str, Any]] = None,
        state_b_kwargs: Optional[dict[str, Any]] = None,
    ) -> tuple[LockState, LockState]:
        """Construct compatible ``(LockState_A, LockState_B)`` pairs for ``morph_states()``."""
        gains_a: dict[str, float] = {t: 1.0 for t in self.palette_a_tracks}
        gains_a.update({t: 0.0 for t in self.palette_b_tracks if t not in gains_a})
        if extra_gains_a:
            gains_a.update({str(k): float(v) for k, v in extra_gains_a.items()})

        gains_b: dict[str, float] = {t: 0.0 for t in self.palette_a_tracks}
        gains_b.update({t: 1.0 for t in self.palette_b_tracks})
        if extra_gains_b:
            gains_b.update({str(k): float(v) for k, v in extra_gains_b.items()})

        kw_a = dict(state_a_kwargs or {})
        kw_b = dict(state_b_kwargs or {})
        return (
            LockState(name=name_a, track_gains=gains_a, **kw_a),
            LockState(name=name_b, track_gains=gains_b, **kw_b),
        )

    def crossfade_buffers(  # pylint: disable=too-many-arguments
        self,
        buf_a: np.ndarray,
        buf_b: np.ndarray,
        *,
        curve: Optional[str] = None,
        weight_curve: Optional[np.ndarray] = None,
        enforce_mono_sub: bool = True,
    ) -> np.ndarray:
        """Equal-power crossfade two stereo/mono buffers with optional mono sub-bass guard."""
        st_a = to_stereo(buf_a)
        st_b = to_stereo(buf_b)
        n = max(st_a.shape[0], st_b.shape[0])
        if n == 0:
            return make_stereo_buffer(0)

        a_pad = st_a if st_a.shape[0] == n else np.pad(st_a, ((0, n - st_a.shape[0]), (0, 0)))
        b_pad = st_b if st_b.shape[0] == n else np.pad(st_b, ((0, n - st_b.shape[0]), (0, 0)))
        g_a, g_b = self.equal_power_gains(n, curve=curve, weight_curve=weight_curve)
        mixed = (a_pad * g_a[:, np.newaxis] + b_pad * g_b[:, np.newaxis]).astype(np.float32)

        if enforce_mono_sub and n >= 32:
            mixed = stereo_width_sculpt(
                mixed,
                sub_mono_hz=self.sub_mono_hz,
                mid_width=1.0,
                high_width=1.0,
                sample_rate=self.sample_rate,
            )
        return mixed.astype(np.float32)

    def crossfade_stems(  # pylint: disable=too-many-arguments,too-many-locals
        self,
        stems: dict[str, np.ndarray],
        start_sample: int,
        end_sample: int,
        *,
        state_a: Optional[LockState] = None,
        state_b: Optional[LockState] = None,
        curve: Optional[str] = None,
        enforce_mono_sub: bool = True,
    ) -> np.ndarray:
        """Crossfade palette A -> palette B over ``[start_sample:end_sample]`` with LockState FX."""
        s0 = max(0, int(start_sample))
        s1 = max(s0, int(end_sample))
        seg_len = s1 - s0
        if seg_len <= 0:
            return make_stereo_buffer(0)

        c_key = self.curve if curve is None else str(curve).strip().lower()
        morph_env: Optional[dict[str, Any]] = None
        weight_curve: Optional[np.ndarray] = None
        if state_a is not None and state_b is not None:
            morph_env = morph_states(state_a, state_b, seg_len, curve=c_key)
            weight_curve = morph_env["weight"]

        def _sum_palette(track_names: Sequence[str], ref_state: Optional[LockState]) -> np.ndarray:
            acc = make_stereo_buffer(seg_len)
            for name in track_names:
                if name not in stems:
                    continue
                seg = to_stereo(stems[name][s0:s1])
                copy_n = min(seg_len, seg.shape[0])
                if copy_n <= 0:
                    continue
                g_mul = (
                    float(ref_state.track_gains.get(name, 1.0))
                    if ref_state is not None
                    else 1.0
                )
                acc[:copy_n] += seg[:copy_n] * np.float32(g_mul)
            return acc

        buf_a = _sum_palette(self.palette_a_tracks, state_a)
        buf_b = _sum_palette(self.palette_b_tracks, state_b)
        bus = self.crossfade_buffers(
            buf_a,
            buf_b,
            curve=c_key,
            weight_curve=weight_curve,
            enforce_mono_sub=enforce_mono_sub,
        )

        # Blend any shared non-palette tracks driven by LockState track_gains
        if morph_env is not None:
            palette_union = set(self.palette_a_tracks) | set(self.palette_b_tracks)
            for name, gain_env in morph_env["track_gains"].items():
                if name in palette_union or name not in stems:
                    continue
                seg = to_stereo(stems[name][s0:s1])
                copy_n = min(seg_len, seg.shape[0])
                if copy_n > 0:
                    bus[:copy_n] += seg[:copy_n] * gain_env[:copy_n, np.newaxis]

            assert state_a is not None and state_b is not None
            if min(state_a.lpf_hz, state_b.lpf_hz) < 17500.0:
                bus = lowpass_sweep(
                    bus,
                    start_hz=state_a.lpf_hz,
                    end_hz=state_b.lpf_hz,
                    order=3,
                    sample_rate=self.sample_rate,
                )
            if max(state_a.hpf_hz, state_b.hpf_hz) > 35.0:
                bus = highpass_sweep(
                    bus, morph_env["hpf_hz"], order=3, sample_rate=self.sample_rate
                )
            if max(state_a.drive, state_b.drive) > 1.02:
                bus = drive_ramp(bus, morph_env["drive"], sample_rate=self.sample_rate)
            if max(state_a.reverb_wet, state_b.reverb_wet) > 0.01:
                bus = stereo_reverb_swell(
                    bus,
                    wet_curve=morph_env["reverb_wet"],
                    feedback=0.80,
                    damp=0.42,
                    sample_rate=self.sample_rate,
                )

        return bus.astype(np.float32)


# ---------------------------------------------------------------------------
# Voronoi Time-Warp / Phase-Fold Modulator & Sequencer
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class VoronoiStepTiming:  # pylint: disable=too-many-instance-attributes
    """Single grid step warped through a deterministic Voronoi cell-distance field."""

    step: int
    bar: int
    sample: int
    offset_ms: float
    gate_scale: float
    cutoff_norm: float
    cell_id: int
    edge_proximity: float
    warped_phase: float


def _generate_voronoi_sites(
    num_sites: int,
    dimensions: int,
    seed: int,
) -> np.ndarray:
    """Generate deterministic stratified Voronoi seed sites in periodic [0, 1)^D space."""
    m = max(3, int(num_sites))
    dim = 1 if int(dimensions) <= 1 else 2
    rng = np.random.default_rng(int(seed))

    if dim == 1:
        # Stratified 1D sites prevent giant gaps while remaining organic
        base = (np.arange(m, dtype=np.float64) + rng.uniform(0.15, 0.85, size=m)) / float(m)
        return np.mod(base, 1.0).reshape(m, 1)

    # Stratified 2D jittered grid so cell sizes stay musical and well-distributed
    cols = max(2, int(round(math.sqrt(float(m)))))
    rows = max(2, int(math.ceil(float(m) / float(cols))))
    pts = np.empty((rows * cols, 2), dtype=np.float64)
    idx = 0
    for r in range(rows):
        for c in range(cols):
            pts[idx, 0] = (c + float(rng.uniform(0.16, 0.84))) / float(cols)
            pts[idx, 1] = (r + float(rng.uniform(0.16, 0.84))) / float(rows)
            idx += 1
    perm = rng.permutation(pts.shape[0])
    return np.mod(pts[perm[:m]], 1.0)


def voronoi_time_warp(  # pylint: disable=too-many-arguments,too-many-locals
    phases: float | Sequence[float] | np.ndarray,
    *,
    num_sites: int = 12,
    blend: float = 0.34,
    warp_strength_ms: float = 14.0,
    dimensions: int = 2,
    phase_y: float | Sequence[float] | np.ndarray = 0.5,
    seed: int = 9801,
    samples_per_bar: int = 69628,
    sample_rate: int = SAMPLE_RATE,
) -> dict[str, np.ndarray]:
    """Map normalized bar/step phases through a deterministic periodic Voronoi cell field.

    Pure-NumPy (SciPy-optional) Voronoi time-warp & phase-fold modulator. Generates
    deterministic 1D or 2D seed sites and computes nearest/second-nearest periodic cell
    distances ``(d1, d2)`` and ridge edge proximity ``exp(-10 * (d2 - d1))``.

    Blends the non-linear warp against the straight grid via ``blend`` (recommended
    ``0.28..0.42`` for a noticeable yet anchored groove pocket) and returns:
    ``warped_phase``, ``timing_offset_ms``, ``timing_offset_samples``, ``gate_scale``,
    ``cutoff_norm``, ``cell_id``, ``edge_proximity``, and ``sites``.
    """
    p_arr = np.atleast_1d(np.asarray(phases, dtype=np.float64))
    p_wrapped = np.mod(p_arr, 1.0)
    n_pts = p_wrapped.shape[0]
    b = float(np.clip(blend, 0.0, 1.0))
    max_ms = max(0.0, float(warp_strength_ms))
    dim = 1 if int(dimensions) <= 1 else 2

    sites = _generate_voronoi_sites(num_sites=num_sites, dimensions=dim, seed=seed)

    # Periodic toroidal signed delta in [-0.5, 0.5)
    dx = np.mod(sites[np.newaxis, :, 0] - p_wrapped[:, np.newaxis] + 0.5, 1.0) - 0.5
    if dim == 2:
        py_arr = np.broadcast_to(
            np.atleast_1d(np.asarray(phase_y, dtype=np.float64)), (n_pts,)
        )
        py_wrapped = np.mod(py_arr, 1.0)
        dy = np.mod(sites[np.newaxis, :, 1] - py_wrapped[:, np.newaxis] + 0.5, 1.0) - 0.5
        dists = np.sqrt(dx * dx + dy * dy)
    else:
        dists = np.abs(dx)

    # Nearest (d1) and second-nearest (d2) Voronoi site distances
    order = np.argsort(dists, axis=1)
    row_idx = np.arange(n_pts)
    cell_id = order[:, 0].astype(np.int64)
    d1 = dists[row_idx, order[:, 0]]
    d2 = dists[row_idx, order[:, 1]]
    dx_nearest = dx[row_idx, order[:, 0]]

    # Edge proximity peaks at 1.0 along Voronoi cell boundaries and drops near cell centers
    edge_prox = np.exp(-10.0 * np.maximum(0.0, d2 - d1))

    # Non-linear phase-fold displacement combining cell-center pull and ridge ripple
    bar_ms = (float(max(1, int(samples_per_bar))) / float(max(1, int(sample_rate)))) * 1000.0
    raw_fold = 0.55 * dx_nearest + 0.045 * np.sin(2.0 * np.pi * (d1 * 3.0 + edge_prox))
    warped_phase = np.mod(p_wrapped + b * raw_fold, 1.0)

    # Micro-timing offset bounded to [-warp_strength_ms, +warp_strength_ms]
    raw_offset_ms = (2.4 * dx_nearest + 0.42 * (edge_prox - 0.5)) * max_ms
    offset_ms = np.clip(b * raw_offset_ms, -max_ms, max_ms)
    # Also ensure offset never exceeds 22% of a bar for safety
    offset_ms = np.clip(offset_ms, -0.22 * bar_ms, 0.22 * bar_ms)
    offset_samples = np.round(offset_ms * 0.001 * float(sample_rate)).astype(np.int64)

    # Gate duration multiplier tightens crisply near Voronoi ridges and opens inside cells
    cell_phase = np.cos(cell_id.astype(np.float64) * 1.73 + 0.3)
    gate_scale = np.clip(
        1.0 + b * (0.62 * (0.5 - edge_prox) + 0.24 * cell_phase),
        0.42,
        1.38,
    )

    # Cutoff modulation normalized to [0.05, 0.98]
    cell_tone = np.sin(cell_id.astype(np.float64) * 2.17 + 0.45)
    cutoff_norm = np.clip(
        0.52 + b * (0.68 * (edge_prox - 0.38) + 0.44 * cell_tone),
        0.05,
        0.98,
    )

    return {
        "warped_phase": warped_phase.astype(np.float32),
        "timing_offset_ms": offset_ms.astype(np.float32),
        "timing_offset_samples": offset_samples,
        "gate_scale": gate_scale.astype(np.float32),
        "cutoff_norm": cutoff_norm.astype(np.float32),
        "cell_id": cell_id,
        "edge_proximity": edge_prox.astype(np.float32),
        "sites": sites.astype(np.float32),
    }


class VoronoiWarpSequencer:  # pylint: disable=too-many-instance-attributes
    """Deterministic Voronoi Time-Warp sequencer blending warped micro-timing with a straight grid.

    Maps 16th/32nd grid steps and continuous automation curves through a periodic 2D/1D
    Voronoi cell field (:func:`voronoi_time_warp`) at a controlled ``blend`` level
    (default ``0.34``) so grooves retain an anchored IDM pocket while bending timing,
    gate lengths, and filter cutoffs organically across Voronoi boundaries.
    """

    def __init__(  # pylint: disable=too-many-arguments
        self,
        samples_per_bar: int,
        *,
        num_sites: int = 12,
        blend: float = 0.34,
        warp_strength_ms: float = 14.0,
        dimensions: int = 2,
        seed: int = 9801,
        sample_rate: int = SAMPLE_RATE,
    ) -> None:
        self.samples_per_bar = max(64, int(samples_per_bar))
        self.num_sites = max(3, int(num_sites))
        self.blend = float(np.clip(blend, 0.0, 1.0))
        self.warp_strength_ms = max(0.0, float(warp_strength_ms))
        self.dimensions = 1 if int(dimensions) <= 1 else 2
        self.seed = int(seed)
        self.sample_rate = int(sample_rate)

    def evaluate_phases(
        self,
        phases: float | Sequence[float] | np.ndarray,
        *,
        phase_y: float | Sequence[float] | np.ndarray = 0.5,
        blend: Optional[float] = None,
    ) -> dict[str, np.ndarray]:
        """Evaluate the Voronoi warp field at normalized phase positions."""
        return voronoi_time_warp(
            phases,
            num_sites=self.num_sites,
            blend=self.blend if blend is None else float(np.clip(blend, 0.0, 1.0)),
            warp_strength_ms=self.warp_strength_ms,
            dimensions=self.dimensions,
            phase_y=phase_y,
            seed=self.seed,
            samples_per_bar=self.samples_per_bar,
            sample_rate=self.sample_rate,
        )

    def warp_steps(  # pylint: disable=too-many-arguments,too-many-locals
        self,
        steps: Sequence[int],
        *,
        bars: int = 1,
        steps_per_bar: int = 16,
        anchor_downbeats: bool = True,
        bar_offset: int = 0,
        blend: Optional[float] = None,
    ) -> list[VoronoiStepTiming]:
        """Compute Voronoi-warped integer sample positions, gate scales & cutoff values."""
        n_bars = max(1, int(bars))
        n_steps = max(4, int(steps_per_bar))
        total_samples = n_bars * self.samples_per_bar
        step_list = [int(s) % n_steps for s in steps]
        if not step_list:
            return []

        phases: list[float] = []
        y_coords: list[float] = []
        bar_step_pairs: list[tuple[int, int]] = []
        for b_idx in range(n_bars):
            global_bar = int(bar_offset) + b_idx
            py = ((global_bar * 0.19) + 0.13) % 1.0
            for st in step_list:
                phases.append(float(st) / float(n_steps))
                y_coords.append(py)
                bar_step_pairs.append((b_idx, st))

        field_out = self.evaluate_phases(phases, phase_y=y_coords, blend=blend)
        results: list[VoronoiStepTiming] = []
        for idx, (b_idx, st) in enumerate(bar_step_pairs):
            base_sample = b_idx * self.samples_per_bar + (st * self.samples_per_bar) // n_steps
            off_ms = float(field_out["timing_offset_ms"][idx])
            if anchor_downbeats and st == 0:
                off_ms *= 0.18
            off_samp = int(round(off_ms * 0.001 * float(self.sample_rate)))
            sample_pos = int(np.clip(base_sample + off_samp, 0, max(0, total_samples - 1)))
            results.append(
                VoronoiStepTiming(
                    step=st,
                    bar=b_idx,
                    sample=sample_pos,
                    offset_ms=off_ms,
                    gate_scale=float(field_out["gate_scale"][idx]),
                    cutoff_norm=float(field_out["cutoff_norm"][idx]),
                    cell_id=int(field_out["cell_id"][idx]),
                    edge_proximity=float(field_out["edge_proximity"][idx]),
                    warped_phase=float(field_out["warped_phase"][idx]),
                )
            )
        return results

    def cutoff_curve(  # pylint: disable=too-many-arguments,too-many-locals
        self,
        total_samples: int,
        *,
        min_hz: float = 550.0,
        max_hz: float = 7600.0,
        bars_per_cycle: float = 2.0,
        blend: Optional[float] = None,
    ) -> np.ndarray:
        """Generate a smooth per-sample exponential filter-cutoff curve driven by Voronoi cells."""
        n = max(1, int(total_samples))
        lo = max(40.0, float(min_hz))
        hi = max(lo + 20.0, float(max_hz))
        cycle_samps = max(64.0, float(self.samples_per_bar) * max(0.25, float(bars_per_cycle)))

        # Sample control points at ~64 Hz / bar resolution and smoothly interpolate
        ctrl_n = max(16, int(math.ceil(n / 256.0)) + 1)
        ctrl_x = np.linspace(0.0, float(n - 1), ctrl_n, dtype=np.float64)
        px = np.mod(ctrl_x / cycle_samps, 1.0)
        py = np.mod(ctrl_x / (cycle_samps * 3.17) + 0.21, 1.0)
        field_out = self.evaluate_phases(px, phase_y=py, blend=blend)
        norm_ctrl = field_out["cutoff_norm"].astype(np.float64)

        # Light 5-point moving average removes cell-boundary zipper jumps while keeping ridges crisp
        if norm_ctrl.size >= 5:
            kernel = np.array([0.15, 0.20, 0.30, 0.20, 0.15], dtype=np.float64)
            norm_ctrl = np.convolve(np.pad(norm_ctrl, 2, mode="edge"), kernel, mode="valid")

        full_x = np.arange(n, dtype=np.float64)
        norm_full = np.interp(full_x, ctrl_x, norm_ctrl)
        hz = lo * np.power(hi / lo, np.clip(norm_full, 0.0, 1.0))
        return hz.astype(np.float32)

    def render_warped_pattern(  # pylint: disable=too-many-arguments,too-many-locals,too-many-branches
        self,
        events: Sequence[StepEvent],
        bars: int = 1,
        *,
        steps_per_bar: int = 16,
        voice_fn: Optional[Callable[..., np.ndarray]] = None,
        fill_bars: Optional[set[int] | Sequence[int]] = None,
        bar_offset: int = 0,
        anchor_downbeats: bool = True,
        blend: Optional[float] = None,
        seed_offset: int = 0,
    ) -> np.ndarray:
        """Render StepEvents with Voronoi micro-timing offsets, gate scaling & condition logic."""
        n_bars = max(1, int(bars))
        n_steps = max(4, int(steps_per_bar))
        total_samples = n_bars * self.samples_per_bar
        out = make_stereo_buffer(total_samples)
        if not events:
            return out

        fill_set = set(fill_bars) if fill_bars is not None else set()
        rng = np.random.default_rng(self.seed + int(seed_offset) + 77)
        step_dur_s = float(self.samples_per_bar) / float(n_steps * self.sample_rate)

        for b_idx in range(n_bars):
            global_bar = int(bar_offset) + b_idx
            is_fill = (global_bar in fill_set) or (b_idx in fill_set)
            py = ((global_bar * 0.19) + 0.13) % 1.0

            ev_steps = [int(ev.step) % n_steps for ev in events]
            phases = [float(st) / float(n_steps) for st in ev_steps]
            field_out = self.evaluate_phases(
                phases, phase_y=np.full(len(phases), py, dtype=np.float64), blend=blend
            )

            for idx, ev in enumerate(events):
                if not eval_step_condition(ev.condition, global_bar, is_fill=is_fill):
                    continue
                if ev.prob < 1.0 and float(rng.random()) > ev.prob:
                    continue

                st = ev_steps[idx]
                base_sample = b_idx * self.samples_per_bar + (st * self.samples_per_bar) // n_steps
                off_ms = float(field_out["timing_offset_ms"][idx])
                if anchor_downbeats and st == 0:
                    off_ms *= 0.18
                off_samp = int(round(off_ms * 0.001 * float(self.sample_rate)))
                start_sample = int(np.clip(base_sample + off_samp, 0, max(0, total_samples - 1)))

                gate_s = float(field_out["gate_scale"][idx])
                cut_n = float(field_out["cutoff_norm"][idx])
                dur_s = max(0.012, float(ev.duration_steps) * step_dur_s * gate_s)
                vel = float(np.clip(ev.velocity * (0.86 + 0.24 * cut_n), 0.10, 1.25))

                ratch = max(1, int(ev.ratchet))
                ratch_step_samp = max(
                    32, int(round((self.samples_per_bar / float(n_steps)) / float(ratch)))
                )
                for r_i in range(ratch):
                    r_vel = vel * (1.0 - 0.42 * (r_i / float(max(1, ratch))))
                    if callable(ev.note_or_fn):
                        clip = ev.note_or_fn(velocity=r_vel, duration=dur_s)
                    elif voice_fn is not None:
                        clip = voice_fn(ev.note_or_fn, velocity=r_vel, duration=dur_s)
                    elif isinstance(ev.note_or_fn, np.ndarray):
                        clip = ev.note_or_fn.copy()
                    else:
                        continue

                    clip_st = to_stereo(np.asarray(clip, dtype=np.float32), pan=ev.pan)
                    # Apply Voronoi gate length truncation with smooth 3 ms fade-out
                    target_len = max(64, int(round(dur_s * float(self.sample_rate))))
                    if gate_s < 0.96 and clip_st.shape[0] > target_len:
                        clip_st = clip_st[:target_len].copy()
                        fade_n = min(clip_st.shape[0] // 3, int(round(0.003 * self.sample_rate)))
                        if fade_n > 1:
                            fade = 0.5 * (
                                1.0 + np.cos(np.linspace(0.0, np.pi, fade_n, dtype=np.float32))
                            )
                            clip_st[-fade_n:] *= fade[:, np.newaxis]

                    mix_into(out, clip_st, start_sample + r_i * ratch_step_samp, gain=r_vel)

        return out.astype(np.float32)


# ---------------------------------------------------------------------------
# Close-Miked Guitar Interlude Helper (Wound-String Slides + Pick Contact)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CloseGuitarEvent:  # pylint: disable=too-many-instance-attributes
    """Single plucked event inside a close-miked dry acoustic guitar interlude."""

    bar: int
    step: float
    note: str
    duration_steps: float = 4.0
    velocity: float = 0.80
    pick_contact: float = 0.52
    slide_in: Optional[bool] = None
    slide_from_note: Optional[str] = None
    pan: float = 0.0


class CloseGuitarInterludeHelper:  # pylint: disable=too-many-instance-attributes,too-few-public-methods
    """Deterministic close-miked guitar interlude sequencer with finger slides & pick clicks.

    Renders dry, intimate plucked phrases via :func:`synth_close_guitar_note` while
    automatically inserting light wound-string finger-slide scrapes
    (:func:`synth_guitar_finger_slide`) before fret position shifts and adding subtle
    close-mic micro-timing humanization and pick-angle variation. Pure NumPy.
    """

    def __init__(  # pylint: disable=too-many-arguments
        self,
        samples_per_bar: int,
        *,
        steps_per_bar: int = 16,
        slide_threshold_st: int = 2,
        slide_gain: float = 0.42,
        slide_dur_ms: float = 115.0,
        pick_contact: float = 0.52,
        warmth: float = 0.58,
        body_resonance: float = 0.36,
        jitter_ms: float = 3.2,
        stereo_width: float = 0.24,
        seed: int = 9971,
        sample_rate: int = SAMPLE_RATE,
    ) -> None:
        self.samples_per_bar = max(64, int(samples_per_bar))
        self.steps_per_bar = max(4, int(steps_per_bar))
        self.slide_threshold_st = max(1, int(slide_threshold_st))
        self.slide_gain = float(np.clip(slide_gain, 0.0, 1.0))
        self.slide_dur_ms = float(np.clip(slide_dur_ms, 45.0, 240.0))
        self.pick_contact = float(np.clip(pick_contact, 0.0, 1.0))
        self.warmth = float(np.clip(warmth, 0.0, 1.0))
        self.body_resonance = float(np.clip(body_resonance, 0.0, 1.0))
        self.jitter_ms = max(0.0, float(jitter_ms))
        self.stereo_width = float(np.clip(stereo_width, 0.0, 0.65))
        self.seed = int(seed)
        self.sample_rate = int(sample_rate)

    def render_interlude(  # pylint: disable=too-many-locals
        self,
        events: Sequence[CloseGuitarEvent],
        bars: int,
        *,
        seed_offset: int = 0,
    ) -> np.ndarray:
        """Render ``events`` over ``bars`` bars into a dry, intimate stereo float32 buffer."""
        n_bars = max(1, int(bars))
        total_samples = n_bars * self.samples_per_bar
        out = make_stereo_buffer(total_samples)
        if not events:
            return out

        rng = np.random.default_rng(self.seed + int(seed_offset))
        step_dur_s = float(self.samples_per_bar) / float(self.steps_per_bar * self.sample_rate)
        ordered = sorted(events, key=lambda ev: (int(ev.bar), float(ev.step)))

        prev_midi: Optional[int] = None
        prev_sample: int = -self.samples_per_bar
        for idx, ev in enumerate(ordered):
            if ev.bar < 0 or ev.bar >= n_bars:
                continue
            midi_val = note_to_midi(ev.note)
            freq_hz = midi_to_freq(midi_val)
            base_s = (
                int(ev.bar) * self.samples_per_bar
                + int(round((float(ev.step) * self.samples_per_bar) / float(self.steps_per_bar)))
            )
            jitter_ms_val = float(rng.uniform(-self.jitter_ms, self.jitter_ms))
            jitter_samp = (
                int(round(jitter_ms_val * 0.001 * self.sample_rate))
                if self.jitter_ms > 0.0
                else 0
            )
            start_s = int(np.clip(base_s + jitter_samp, 0, max(0, total_samples - 1)))
            note_dur_s = max(0.14, float(ev.duration_steps) * step_dur_s * 1.12)

            # Subtle close-mic pan tilt: lower strings slightly left, upper strings slightly right
            pitch_pan = float(np.clip((midi_val - 55.0) / 24.0, -1.0, 1.0)) * self.stereo_width
            note_pan = float(np.clip(ev.pan + pitch_pan, -0.75, 0.75))

            # Optional explicit fret-slide or automatic wound-string finger scrape before fret jump
            do_slide = ev.slide_in
            slide_from_hz: Optional[float] = None
            if ev.slide_from_note is not None:
                slide_from_hz = note_to_freq(ev.slide_from_note)
                if do_slide is None:
                    do_slide = True
            elif prev_midi is not None:
                gap_s = (start_s - prev_sample) / float(self.sample_rate)
                jump_st = abs(midi_val - prev_midi)
                if do_slide is None and jump_st >= self.slide_threshold_st and 0.14 <= gap_s <= 1.8:
                    do_slide = True
                if do_slide:
                    slide_from_hz = midi_to_freq(prev_midi)

            if do_slide and slide_from_hz is not None and self.slide_gain > 1e-4:
                s_dur = (self.slide_dur_ms * float(rng.uniform(0.84, 1.16))) * 0.001
                scrape = synth_guitar_finger_slide(
                    slide_from_hz,
                    freq_hz,
                    duration=s_dur,
                    velocity=float(np.clip(ev.velocity * 0.78, 0.20, 0.95)),
                    wound_grit=float(rng.uniform(0.52, 0.74)),
                    seed=self.seed + int(seed_offset) + idx * 29 + 7,
                    sample_rate=self.sample_rate,
                )
                # Tuck finger-slide scrape right ahead of the plucked note onset
                lead_in = int(round(scrape.shape[0] * 0.86))
                scrape_pos = max(0, start_s - lead_in)
                mix_into(
                    out,
                    scrape,
                    scrape_pos,
                    gain=self.slide_gain * float(rng.uniform(0.82, 1.12)),
                    pan=note_pan * 0.85,
                )

            pick_pos = float(np.clip(0.21 + rng.uniform(-0.04, 0.04), 0.14, 0.30))
            pick_c = float(np.clip(ev.pick_contact * (0.55 + 0.45 * self.pick_contact), 0.0, 1.0))
            note_audio = synth_close_guitar_note(
                freq_hz,
                duration=note_dur_s,
                velocity=float(np.clip(ev.velocity * rng.uniform(0.95, 1.05), 0.15, 1.15)),
                pick_contact=pick_c,
                pick_position=pick_pos,
                slide_from_freq=note_to_freq(ev.slide_from_note) if ev.slide_from_note else None,
                slide_ms=42.0,
                fret_buzz=0.14,
                warmth=self.warmth,
                body_resonance=self.body_resonance,
                seed=self.seed + int(seed_offset) + idx * 43 + 11,
                sample_rate=self.sample_rate,
            )
            mix_into(out, note_audio, start_s, gain=0.92, pan=note_pan)

            prev_midi = midi_val
            prev_sample = start_s

        # Gentle 12 ms tail fade at buffer boundary so interlude exits cleanly
        fade_n = min(total_samples // 10, int(round(0.012 * float(self.sample_rate))))
        if fade_n > 2:
            ramp = 0.5 * (1.0 + np.cos(np.linspace(0.0, math.pi, fade_n, dtype=np.float32)))
            out[-fade_n:] *= ramp[:, np.newaxis]
        return out.astype(np.float32)


# ---------------------------------------------------------------------------
# Gate / Articulation Ramp Helper & Consonant Flutter-Wind Generator
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ArticulationRampStep:  # pylint: disable=too-many-instance-attributes
    """Resolved event inside a sustained-to-detached gate/articulation ramp."""

    bar: int
    step: float
    note: str
    sample_pos: int
    progress: float
    gate_ratio: float
    duration_s: float
    attack_s: float
    release_s: float
    velocity: float
    pan: float = 0.0


class GateArticulationRampSequencer:  # pylint: disable=too-many-instance-attributes
    """Transitions sustained notes into shorter detached/staccato pulses over a bar span.

    Interpolates per-note gate length (``gate_start -> gate_end``), envelope attack/release
    tightness, and velocity contour across ``bars`` bars so a sustained woodwind or string
    line can smoothly tighten into crisp staccato industrial pulses. Pure NumPy.
    """

    def __init__(  # pylint: disable=too-many-arguments
        self,
        samples_per_bar: int,
        *,
        steps_per_bar: int = 16,
        gate_start: float = 0.94,
        gate_end: float = 0.26,
        attack_start_s: float = 0.046,
        attack_end_s: float = 0.011,
        release_start_s: float = 0.075,
        release_end_s: float = 0.022,
        vel_start: float = 0.76,
        vel_end: float = 0.94,
        curve: str = "cosine",
        seed: int = 9983,
        sample_rate: int = SAMPLE_RATE,
    ) -> None:
        self.samples_per_bar = max(64, int(samples_per_bar))
        self.steps_per_bar = max(4, int(steps_per_bar))
        self.gate_start = float(np.clip(gate_start, 0.08, 1.15))
        self.gate_end = float(np.clip(gate_end, 0.08, 1.15))
        self.attack_start_s = max(0.002, float(attack_start_s))
        self.attack_end_s = max(0.002, float(attack_end_s))
        self.release_start_s = max(0.006, float(release_start_s))
        self.release_end_s = max(0.006, float(release_end_s))
        self.vel_start = float(np.clip(vel_start, 0.15, 1.25))
        self.vel_end = float(np.clip(vel_end, 0.15, 1.25))
        self.curve = str(curve).strip().lower()
        self.seed = int(seed)
        self.sample_rate = int(sample_rate)

    def _shape_progress(self, u: float) -> float:
        uc = float(np.clip(u, 0.0, 1.0))
        if self.curve == "linear":
            return uc
        if self.curve == "exp":
            return uc ** 1.65
        return 0.5 * (1.0 - math.cos(math.pi * uc))

    def plan_ramp(  # pylint: disable=too-many-locals
        self,
        events: Sequence[tuple[int, float, str, float] | tuple[int, float, str, float, float]],
        bars: int,
    ) -> list[ArticulationRampStep]:
        """Resolve per-note gate ratios, durations & attack/release envelopes across ``bars``."""
        n_bars = max(1, int(bars))
        total_steps = float(n_bars * self.steps_per_bar)
        step_dur_s = float(self.samples_per_bar) / float(self.steps_per_bar * self.sample_rate)

        resolved: list[ArticulationRampStep] = []
        ordered = sorted(events, key=lambda e: (int(e[0]), float(e[1])))
        for item in ordered:
            rel_bar = int(item[0])
            step_val = float(item[1])
            note_name = str(item[2])
            base_steps = max(0.25, float(item[3]))
            pan_val = float(item[4]) if len(item) >= 5 else 0.0
            if rel_bar < 0 or rel_bar >= n_bars:
                continue

            abs_step = float(rel_bar * self.steps_per_bar) + step_val
            u_raw = abs_step / max(1.0, total_steps - 1.0)
            w = self._shape_progress(u_raw)

            gate = self.gate_start + (self.gate_end - self.gate_start) * w
            att = self.attack_start_s + (self.attack_end_s - self.attack_start_s) * w
            rel = self.release_start_s + (self.release_end_s - self.release_start_s) * w
            vel = self.vel_start + (self.vel_end - self.vel_start) * w
            dur_s = max(0.055, base_steps * step_dur_s * gate)
            sample_pos = (
                rel_bar * self.samples_per_bar
                + int(round((step_val * self.samples_per_bar) / float(self.steps_per_bar)))
            )

            resolved.append(
                ArticulationRampStep(
                    bar=rel_bar,
                    step=step_val,
                    note=note_name,
                    sample_pos=sample_pos,
                    progress=w,
                    gate_ratio=gate,
                    duration_s=dur_s,
                    attack_s=att,
                    release_s=rel,
                    velocity=vel,
                    pan=pan_val,
                )
            )
        return resolved

    def render_ramp(  # pylint: disable=too-many-arguments,too-many-locals
        self,
        events: Sequence[tuple[int, float, str, float] | tuple[int, float, str, float, float]],
        bars: int,
        *,
        voice_fn: Optional[Callable[..., np.ndarray]] = None,
        gain: float = 0.88,
        seed_offset: int = 0,
    ) -> np.ndarray:
        """Render the sustained-to-detached articulation ramp into a stereo float32 buffer."""
        n_bars = max(1, int(bars))
        total_samples = n_bars * self.samples_per_bar
        out = make_stereo_buffer(total_samples)
        plan = self.plan_ramp(events, n_bars)
        if not plan:
            return out

        for idx, st in enumerate(plan):
            f0 = note_to_freq(st.note)
            if voice_fn is not None:
                clip = voice_fn(
                    f0,
                    duration=st.duration_s,
                    attack_s=st.attack_s,
                    release_s=st.release_s,
                    velocity=st.velocity,
                    seed=self.seed + int(seed_offset) + idx * 19,
                    sample_rate=self.sample_rate,
                )
            else:
                # Default: expressive oboe sharpening reed bite as gate shortens
                clip = synth_oboe(
                    f0,
                    duration=st.duration_s,
                    reed_bite=0.50 + 0.24 * st.progress,
                    breathiness=0.14 - 0.04 * st.progress,
                    vibrato_depth=0.0048 * (1.0 - 0.65 * st.progress),
                    attack_s=st.attack_s,
                    release_s=st.release_s,
                    velocity=st.velocity,
                    seed=self.seed + int(seed_offset) + idx * 19,
                    sample_rate=self.sample_rate,
                )
            mix_into(out, clip, st.sample_pos, gain=gain, pan=st.pan)

        return out.astype(np.float32)


@dataclass(frozen=True)
class FlutterWindEvent:  # pylint: disable=too-many-instance-attributes
    """Single consonant flutter-wind accent note constrained to safe anchor degrees."""

    bar: int
    step: float
    midi_note: int
    pitch_class: int
    sample_pos: int
    duration_s: float
    velocity: float
    pan: float = 0.0


class ConsonantFlutterWindGenerator:  # pylint: disable=too-many-instance-attributes
    """Deterministic consonant flutter-wind accent generator avoiding fast b2 rubs.

    Constrains rapid airy woodwind flutter bursts strictly to active :class:`HarmonyTrack`
    chord tones intersected with safe anchor pitch classes (default D Phrygian anchors
    ``{D, F, G, A, C}`` plus chord-locked ``Eb/Bb`` only when ``Eb`` is the active chord
    root), guaranteeing zero minor-2nd (``±1`` semitone) clashes on adjacent fast steps.
    """

    def __init__(  # pylint: disable=too-many-arguments
        self,
        samples_per_bar: int,
        harmony: Optional[HarmonyTrack] = None,
        *,
        safe_anchor_pcs: Sequence[int] = (2, 5, 7, 9, 0),  # D, F, G, A, C
        min_midi: int = 62,  # D4
        max_midi: int = 79,  # G5
        flutter_hz: float = 16.5,
        breathiness: float = 0.34,
        seed: int = 9989,
        sample_rate: int = SAMPLE_RATE,
    ) -> None:
        self.samples_per_bar = max(64, int(samples_per_bar))
        self.harmony = harmony
        self.safe_anchor_pcs = tuple(int(pc) % 12 for pc in safe_anchor_pcs) or (2, 5, 7, 9, 0)
        self.min_midi = int(min_midi)
        self.max_midi = max(self.min_midi + 5, int(max_midi))
        self.flutter_hz = float(np.clip(flutter_hz, 8.0, 28.0))
        self.breathiness = float(np.clip(breathiness, 0.05, 0.75))
        self.seed = int(seed)
        self.sample_rate = int(sample_rate)

    def safe_pitch_classes_for_bar(self, bar_number: int) -> tuple[int, ...]:
        """Return consonant pitch classes for ``bar_number`` free of b2 clashes vs chord root."""
        if self.harmony is None:
            return self.safe_anchor_pcs

        span = self.harmony.chord_at(bar_number)
        chord_pcs = tuple(int(pc) % 12 for pc in span.chord_tones)
        if not chord_pcs:
            return self.safe_anchor_pcs

        root_pc = chord_pcs[0]
        # Candidate pool: chord tones + safe anchors that are NOT +/-1 semitone from root_pc
        candidates: list[int] = []
        for pc in chord_pcs:
            if pc not in candidates:
                candidates.append(pc)
        for pc in self.safe_anchor_pcs:
            if pc not in candidates and ((pc - root_pc) % 12) not in (1, 11):
                # Also avoid b2 rub against any chord tone
                if all(((pc - c_pc) % 12) not in (1, 11) for c_pc in chord_pcs):
                    candidates.append(pc)
        return tuple(candidates) if candidates else chord_pcs

    def _build_midi_pool(self, pcs: Sequence[int]) -> list[int]:
        pc_set = set(int(p) % 12 for p in pcs)
        return [m for m in range(self.min_midi, self.max_midi + 1) if (m % 12) in pc_set]

    def plan_flutters(  # pylint: disable=too-many-arguments,too-many-locals
        self,
        bars: int,
        *,
        trigger_bars: Optional[Sequence[int]] = None,
        burst_steps: Sequence[float] = (10.0, 11.0, 12.0),
        start_bar_global: int = 1,
        steps_per_bar: int = 16,
        step_dur_mult: float = 0.92,
        seed_offset: int = 0,
    ) -> list[FlutterWindEvent]:
        """Plan deterministic consonant flutter-wind events with zero semitone step rubs."""
        n_bars = max(1, int(bars))
        n_steps = max(4, int(steps_per_bar))
        step_dur_s = float(self.samples_per_bar) / float(n_steps * self.sample_rate)
        rng = np.random.default_rng(self.seed + int(seed_offset))
        active_bars = (
            set(int(b) for b in trigger_bars)
            if trigger_bars is not None
            else set(range(n_bars))
        )

        events: list[FlutterWindEvent] = []
        for rel_bar in range(n_bars):
            if rel_bar not in active_bars:
                continue
            g_bar = int(start_bar_global) + rel_bar
            safe_pcs = self.safe_pitch_classes_for_bar(g_bar)
            midi_pool = self._build_midi_pool(safe_pcs)
            if not midi_pool:
                continue

            prev_midi: Optional[int] = None
            base_pan = -0.24 if (rel_bar % 2 == 0) else 0.24
            for b_idx, st_val in enumerate(burst_steps):
                # Enforce zero minor-2nd (+/-1 st) clash against immediately preceding flutter note
                valid = (
                    [
                        m
                        for m in midi_pool
                        if abs(m - prev_midi) not in (1, 11) and abs(m - prev_midi) <= 9
                    ]
                    if prev_midi is not None
                    else midi_pool
                )
                if not valid:
                    valid = midi_pool
                chosen = int(valid[int(rng.integers(0, len(valid)))])
                prev_midi = chosen

                s_pos = (
                    rel_bar * self.samples_per_bar
                    + int(round((float(st_val) * self.samples_per_bar) / float(n_steps)))
                )
                tail_mult = 1.25 if b_idx == len(burst_steps) - 1 else 0.85
                dur_s = max(0.06, step_dur_s * float(step_dur_mult) * tail_mult)
                vel = float(0.54 + 0.14 * (b_idx / float(max(1, len(burst_steps) - 1))))
                pan = float(np.clip(base_pan + (b_idx - 1) * 0.08, -0.65, 0.65))
                events.append(
                    FlutterWindEvent(
                        bar=rel_bar,
                        step=float(st_val),
                        midi_note=chosen,
                        pitch_class=chosen % 12,
                        sample_pos=s_pos,
                        duration_s=dur_s,
                        velocity=vel,
                        pan=pan,
                    )
                )
        return events

    def _synth_flutter_note(
        self, freq_hz: float, duration_s: float, vel: float, seed: int
    ) -> np.ndarray:
        """Synthesize a single airy flutter-tongued woodwind breath accent."""
        n = max(64, int(round(max(0.04, duration_s) * float(self.sample_rate))))
        t = np.arange(n, dtype=np.float64) / float(self.sample_rate)
        rng = np.random.default_rng(int(seed))

        ph = 2.0 * np.pi * float(freq_hz) * t
        # Soft breathy flute/reed blend with gentle flutter-tongue amplitude ripple
        flutter_mod = 0.78 + 0.22 * np.sin(2.0 * math.pi * self.flutter_hz * t)
        tone = (0.76 * np.sin(ph) + 0.16 * np.sin(2.0 * ph) + 0.08 * np.sin(3.0 * ph)) * flutter_mod

        noise = rng.standard_normal(n).astype(np.float32)
        air = bandpass_filter(noise, 1500.0, 5200.0, order=2, sample_rate=self.sample_rate)
        sig = (tone + air.astype(np.float64) * (self.breathiness * 0.42 * flutter_mod)).astype(
            np.float32
        )

        env = adsr_envelope(
            n,
            attack_s=min(0.018, duration_s * 0.28),
            decay_s=min(0.055, duration_s * 0.25),
            sustain=0.72,
            release_s=min(0.045, duration_s * 0.35),
            sample_rate=self.sample_rate,
        )
        shaped = highpass_filter(sig * env, cutoff_hz=240.0, order=2, sample_rate=self.sample_rate)
        shaped = lowpass_filter(shaped, cutoff_hz=5800.0, order=2, sample_rate=self.sample_rate)
        return (shaped * np.float32(0.76 * vel)).astype(np.float32)

    def render_flutters(  # pylint: disable=too-many-arguments
        self,
        bars: int,
        *,
        trigger_bars: Optional[Sequence[int]] = None,
        burst_steps: Sequence[float] = (10.0, 11.0, 12.0),
        start_bar_global: int = 1,
        steps_per_bar: int = 16,
        gain: float = 0.72,
        seed_offset: int = 0,
    ) -> tuple[np.ndarray, list[FlutterWindEvent]]:
        """Render consonant flutter-wind accents over ``bars`` bars; return ``(buf, events)``."""
        n_bars = max(1, int(bars))
        out = make_stereo_buffer(n_bars * self.samples_per_bar)
        events = self.plan_flutters(
            n_bars,
            trigger_bars=trigger_bars,
            burst_steps=burst_steps,
            start_bar_global=start_bar_global,
            steps_per_bar=steps_per_bar,
            seed_offset=seed_offset,
        )
        for idx, ev in enumerate(events):
            clip = self._synth_flutter_note(
                midi_to_freq(ev.midi_note),
                ev.duration_s,
                ev.velocity,
                seed=self.seed + int(seed_offset) + idx * 29 + 3,
            )
            mix_into(out, clip, ev.sample_pos, gain=gain, pan=ev.pan)
        return out.astype(np.float32), events


__all__ = [
    "AccentFlangerDriveMacro",
    "ArticulationRampStep",
    "ArticulationVoice",
    "CARIOCA_TIMING_OFFSETS_MS",
    "CARIOCA_VELOCITY_ACCENTS",
    "CallResponseSequencer",
    "ChainSlot",
    "ChipArpSequencer",
    "ChipNoteEvent",
    "ChiptuneCounterpointEngine",
    "ChopBassNote",
    "ChopBassSequencer",
    "ChordSpan",
    "CloseGuitarEvent",
    "CloseGuitarInterludeHelper",
    "ConsonantFlutterWindGenerator",
    "CrossfadeStemBus",
    "DEFAULT_VELOCITY_ACCENTS",
    "DoubleKickEngine",
    "DoubleKickHit",
    "EnvelopeMorphMacro",
    "FlutterWindEvent",
    "FormantGrainMutator",
    "GateArticulationRampSequencer",
    "GlideBassNote",
    "GlideBassSequencer",
    "GranularMicroDelay",
    "HarmonyTrack",
    "IDMPolyEvent",
    "IDMPolyrhythmEngine",
    "KeygenBreakLoopSlicer",
    "LockState",
    "MeterBar",
    "OddMeterSequencer",
    "PatternChainSequencer",
    "PatternMutator",
    "PercussionBreakBuilder",
    "PercussionBreakSpec",
    "PhraseSlot",
    "ProbabilityFillGrid",
    "PumpTarget",
    "SidechainPumpMatrix",
    "StepEvent",
    "TempoBridgeRamp",
    "TrackerEffectSequencer",
    "TrackerStepEvent",
    "VelocityRoundRobinVoice",
    "VoronoiStepTiming",
    "VoronoiWarpSequencer",
    "acoustic_drum_kit_mix",
    "amp_cab_sim",
    "apply_state_morph",
    "carioca_groove_pocket",
    "chop_gate_pattern",
    "dj_varispeed_render",
    "effect_beat_repeat",
    "effect_reverse_swell",
    "effect_speaker_flavor",
    "effect_tape_stop",
    "euclidean_pattern",
    "eval_step_condition",
    "formant_filter_morph",
    "humanize_grid",
    "morph_states",
    "morphing_synth_voice",
    "multiband_split",
    "parallel_drum_glue",
    "render_choke_group",
    "render_note_repeat",
    "render_step_sequence",
    "slice_and_reverse",
    "stereo_chorus_phaser",
    "stereo_width_sculpt",
    "sync_lfo",
    "synth_baile_vocal_chop",
    "synth_cello_legato",
    "synth_clarinet_chalumeau",
    "synth_close_guitar_note",
    "synth_cuica_perc",
    "synth_didgeridoo_drone",
    "synth_fm_bass",
    "synth_guitar_finger_slide",
    "synth_kalimba_tine",
    "synth_metal_guitar",
    "synth_nes_triangle_bass",
    "synth_oboe",
    "synth_opl_fm_bell",
    "synth_pulse_duty_lead",
    "synth_supersaw_pad",
    "synth_tracker_orch_hit",
    "synth_upright_piano",
    "synth_vocal_pad_choir",
    "synth_wood_xylophone",
    "trance_gate_chopper",
    "transient_shaper",
    "voice_mutation_filter",
    "voronoi_time_warp",
]
