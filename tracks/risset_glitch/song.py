# copyright 2026 Dustin Massop, License: GPLv2
"""Risset Glitch: 3:30 perpetual-acceleration Risset rhythm & chiptune synth renderer."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Optional
import wave

import numpy as np

from synth import (
    lowpass_filter,
    lowpass_sweep,
    make_stereo_buffer,
    mix_into,
    ping_pong_delay,
    soft_clip,
    synth_8bit_click,
    synth_8bit_kick,
    synth_chip_lead,
    synth_glitch_snare_hat,
    synth_harmony_pad,
    synth_pluck_counter,
    synth_pwm_bass,
)
from tracks.risset_glitch.config import (
    ARRANGEMENT_MAP_PATH,
    BASE_BPM,
    CYCLE_BEATS,
    MASTER_WAV_PATH,
    MAX_BPM,
    OUTPUT_DIR,
    RISSET_OCTAVE_INDICES,
    ROOT_NOTE,
    SAMPLE_RATE,
    SCALE,
    T_CYCLE,
    TOTAL_CYCLES,
    TOTAL_DURATION_SECONDS,
    TOTAL_SAMPLES,
    TRACK_ID,
    TRACK_NAMES,
    TRACK_TITLE,
    bpm_at,
    cycle_progress,
    format_timestamp,
    freq_of,
    phase_at,
    risset_octave_weight,
    time_for_phase,
)


@dataclass(frozen=True)
class SectionSpec:
    """Named structural section spanning [start_sec, end_sec] in seconds."""

    name: str
    start_sec: float
    end_sec: float
    description: str


# Exact 3 min 30 sec (210 s) arrangement arc
SECTIONS: tuple[SectionSpec, ...] = (
    SectionSpec(
        "Awakening Pulse",
        0.0,
        30.0,
        "Lush harmonic pad fades in + bare 4-layer Risset 8-bit click/hat rhythm",
    ),
    SectionSpec(
        "Bass & Glitch Lock",
        30.0,
        60.0,
        "8-bit bass drum & gritty PWM synth bass lock to 1x pulse; glitch snares ramp",
    ),
    SectionSpec(
        "Melodic Convergence - Drop 1",
        60.0,
        105.0,
        "Lead synth & FM pluck counter-melody enter over full Risset stack + heavy bass",
    ),
    SectionSpec(
        "Half-Time Glitch Breakdown",
        105.0,
        135.0,
        "Bass drum & bass drop out; swirling Risset glitch + delayed high Lead & Pad",
    ),
    SectionSpec(
        "Climax / Overdrive",
        135.0,
        185.0,
        "All 3 synth layers, heavy bass, 8-bit kick & 4-layer Risset at max intensity",
    ),
    SectionSpec(
        "Deconstruction Outro",
        185.0,
        210.0,
        "Strip bass & pluck; echoing lead over Risset pulse with closing LP sweep",
    ),
)

# Per-section gain envelopes (gain_start, gain_end) and metadata for each track
# Tracks: risset_drums, bass_drum, synth_bass, lead_synth, pluck_counter, harmony_pad
SECTION_TRACK_PLAN: dict[str, dict[str, tuple[float, float, Optional[tuple[float, float]]]]] = {
    "Awakening Pulse": {
        "risset_drums": (0.60, 1.00, (1600.0, 12000.0)),
        "bass_drum": (0.0, 0.0, None),
        "synth_bass": (0.0, 0.0, None),
        "lead_synth": (0.0, 0.0, None),
        "pluck_counter": (0.0, 0.0, None),
        "harmony_pad": (0.48, 1.05, (850.0, 3000.0)),
    },
    "Bass & Glitch Lock": {
        "risset_drums": (0.95, 1.05, None),
        "bass_drum": (0.90, 1.00, None),
        "synth_bass": (0.82, 1.00, (550.0, 1800.0)),
        "lead_synth": (0.0, 0.0, None),
        "pluck_counter": (0.0, 0.0, None),
        "harmony_pad": (0.72, 0.84, None),
    },
    "Melodic Convergence - Drop 1": {
        "risset_drums": (1.02, 1.08, None),
        "bass_drum": (1.00, 1.00, None),
        "synth_bass": (1.00, 1.02, None),
        "lead_synth": (0.95, 1.02, None),
        "pluck_counter": (0.88, 1.00, None),
        "harmony_pad": (0.75, 0.88, None),
    },
    "Half-Time Glitch Breakdown": {
        "risset_drums": (0.95, 1.08, None),
        "bass_drum": (0.0, 0.0, None),
        "synth_bass": (0.0, 0.0, None),
        "lead_synth": (0.92, 1.00, None),
        "pluck_counter": (0.35, 0.65, (1400.0, 4800.0)),
        "harmony_pad": (1.00, 1.12, (1200.0, 4000.0)),
    },
    "Climax / Overdrive": {
        "risset_drums": (1.08, 1.15, None),
        "bass_drum": (1.05, 1.08, None),
        "synth_bass": (1.05, 1.08, None),
        "lead_synth": (1.04, 1.10, None),
        "pluck_counter": (1.00, 1.08, None),
        "harmony_pad": (0.92, 1.04, (1800.0, 4600.0)),
    },
    "Deconstruction Outro": {
        "risset_drums": (1.00, 0.16, (8500.0, 260.0)),
        "bass_drum": (0.0, 0.0, None),
        "synth_bass": (0.0, 0.0, None),
        "lead_synth": (0.92, 0.08, (6200.0, 240.0)),
        "pluck_counter": (0.0, 0.0, None),
        "harmony_pad": (0.68, 0.0, (2400.0, 300.0)),
    },
}

TRACK_MIX_GAINS: dict[str, float] = {
    "risset_drums": 1.05,
    "bass_drum": 0.96,
    "synth_bass": 0.86,
    "lead_synth": 0.78,
    "pluck_counter": 0.68,
    "harmony_pad": 1.15,
}

# Grounded D Dorian 4-chord progression (Dm9 -> G9 -> Fmaj7 -> Am9)
CHORD_PROGRESSION: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("Dm9", ("D3", "F3", "A3", "C4", "E4")),
    ("G9", ("G2", "B2", "D3", "F3", "A3")),
    ("Fmaj7", ("F2", "A2", "C3", "E3", "G3")),
    ("Am9", ("A2", "C3", "E3", "G3", "B3")),
)
CHORD_ROOT_BASS: tuple[tuple[str, str, str], ...] = (
    ("D1", "A1", "D2"),
    ("G1", "D2", "G2"),
    ("F1", "C2", "F2"),
    ("A1", "E2", "C2"),
)


def section_at_time(t_sec: float) -> SectionSpec:
    """Return the SectionSpec covering timestamp t_sec."""
    for sec in SECTIONS:
        if sec.start_sec <= t_sec < sec.end_sec:
            return sec
    return SECTIONS[-1]


def _chord_index_at_time(t_sec: float) -> int:
    """Steady harmonic anchor changing chord every half-cycle (~4.44 s)."""
    chord_dur = T_CYCLE * 0.5
    return int(math.floor(max(0.0, t_sec) / chord_dur)) % len(CHORD_PROGRESSION)


def _track_gain_at(track_name: str, t_sec: float) -> float:
    """Return linearly interpolated section gain for track_name at t_sec."""
    sec = section_at_time(t_sec)
    g0, g1, _ = SECTION_TRACK_PLAN[sec.name][track_name]
    span = max(1e-6, sec.end_sec - sec.start_sec)
    frac = float(np.clip((t_sec - sec.start_sec) / span, 0.0, 1.0))
    return g0 + (g1 - g0) * frac


def _apply_section_automation(
    track_buf: np.ndarray,
    track_name: str,
) -> np.ndarray:
    """Apply per-section gain ramps and low-pass sweeps across the 210s track."""
    out = make_stereo_buffer(TOTAL_SAMPLES)
    for sec in SECTIONS:
        g0, g1, sweep = SECTION_TRACK_PLAN[sec.name][track_name]
        if g0 <= 0.0 and g1 <= 0.0:
            continue
        s0 = int(round(sec.start_sec * SAMPLE_RATE))
        s1 = min(TOTAL_SAMPLES, int(round(sec.end_sec * SAMPLE_RATE)))
        seg = track_buf[s0:s1].copy()
        if seg.shape[0] == 0:
            continue
        if sweep is not None:
            seg = lowpass_sweep(seg, sweep[0], sweep[1], order=4, sample_rate=SAMPLE_RATE)
        if abs(g0 - g1) > 1e-6:
            ramp = np.linspace(g0, g1, seg.shape[0], dtype=np.float32)[:, np.newaxis]
            seg *= ramp
        elif abs(g0 - 1.0) > 1e-6:
            seg *= np.float32(g0)
        # Tiny 5 ms crossfade at section edges to avoid clicks
        edge = min(seg.shape[0] // 4, int(0.005 * SAMPLE_RATE))
        if edge > 1:
            fade = np.linspace(0.0, 1.0, edge, dtype=np.float32)[:, np.newaxis]
            seg[:edge] *= fade
            seg[-edge:] *= fade[::-1]
        out[s0:s1] += seg
    return out


# ---------------------------------------------------------------------------
# 1. Risset 4-Octave Percussion Stack (risset_drums)
# ---------------------------------------------------------------------------


def _render_risset_drums() -> np.ndarray:
    """Render the 4 octave-spaced (0.5x, 1x, 2x, 4x) Risset 8-bit percussion stack."""
    buf = make_stereo_buffer(TOTAL_SAMPLES)
    rng = np.random.default_rng(2026)

    # Pre-synthesize crisp bit-crushed 8-bit drum hits for each octave register
    click_lo = synth_8bit_click(pitch_hz=640.0, duration=0.055, bits=5, decimate=4)
    click_mid = synth_8bit_click(pitch_hz=1180.0, duration=0.042, bits=5, decimate=3)
    click_hi = synth_8bit_click(pitch_hz=1950.0, duration=0.032, bits=5, decimate=2)
    hat_short = synth_glitch_snare_hat(duration=0.045, style="hat", bits=5, decimate=3, seed=0x1123)
    hat_crisp = synth_glitch_snare_hat(duration=0.030, style="hat", bits=4, decimate=2, seed=0x2345)
    snare_clean = synth_glitch_snare_hat(duration=0.115, style="snare", bits=5, decimate=3, seed=0x3456)
    snare_stut32 = synth_glitch_snare_hat(
        duration=0.15,
        style="snare",
        stutter_rate_hz=44.0,
        bits=4,
        decimate=4,
        sweep_hz=(5200.0, 1400.0),
        seed=0x4567,
    )
    snare_stut64 = synth_glitch_snare_hat(
        duration=0.17,
        style="snare",
        stutter_rate_hz=86.0,
        bits=4,
        decimate=5,
        sweep_hz=(1800.0, 7200.0),
        seed=0x5678,
    )
    kick_pulse = synth_8bit_kick(duration=0.14, start_freq=155.0, end_freq=68.0, sweep_ms=28.0, bits=5, decimate=4)

    max_base_phi = phase_at(TOTAL_DURATION_SECONDS)

    # Self-similar 2-beat rhythmic cell (8 quarter-beat subdivisions per 2 beats)
    # (sub_offset_in_beats, hit_kind, rel_vel, pan_bias)
    cell = (
        (0.00, "pulse", 1.00, 0.00),
        (0.50, "hat", 0.58, -0.22),
        (0.75, "click", 0.42, 0.28),
        (1.00, "snare", 0.92, 0.06),
        (1.50, "hat", 0.62, 0.24),
        (1.75, "click", 0.50, -0.26),
    )

    for oct_idx in RISSET_OCTAVE_INDICES:
        rate_mult = 2.0 ** oct_idx  # 0.5, 1.0, 2.0, 4.0
        max_layer_beats = max_base_phi * rate_mult
        num_cells = int(math.ceil(max_layer_beats / 2.0)) + 1
        layer_pan = oct_idx * 0.14  # gentle stereo spread across the 4 octaves

        for cell_idx in range(num_cells):
            cell_beat0 = cell_idx * 2.0
            for sub_off, kind, vel, pan_bias in cell:
                layer_phi = cell_beat0 + sub_off
                base_phi = layer_phi / rate_mult
                t_hit = time_for_phase(base_phi)
                if t_hit >= TOTAL_DURATION_SECONDS:
                    continue

                _, u = cycle_progress(t_hit)
                w = risset_octave_weight(oct_idx, u)
                if w < 0.01:
                    continue

                sec_name = section_at_time(t_hit).name
                in_intro = sec_name == "Awakening Pulse"
                in_glitch = sec_name in (
                    "Bass & Glitch Lock",
                    "Half-Time Glitch Breakdown",
                    "Climax / Overdrive",
                )

                if kind == "pulse":
                    if in_intro:
                        sample = click_lo if oct_idx <= 0 else click_mid
                        gain = 0.68
                    else:
                        sample = kick_pulse if oct_idx <= 0 else click_mid
                        gain = 0.72
                elif kind == "hat":
                    sample = hat_crisp if oct_idx >= 1 else hat_short
                    gain = 0.56
                elif kind == "click":
                    sample = click_hi if oct_idx >= 1 else click_mid
                    gain = 0.52
                else:  # snare
                    if in_intro:
                        sample = click_mid
                        gain = 0.48
                    elif in_glitch and rng.random() < (0.42 if sec_name == "Climax / Overdrive" else 0.28):
                        sample = snare_stut64 if rng.random() < 0.45 else snare_stut32
                        gain = 0.85
                    else:
                        sample = snare_clean
                        gain = 0.76

                start_samp = int(round(t_hit * SAMPLE_RATE))
                pan = float(np.clip(layer_pan + pan_bias, -0.75, 0.75))
                mix_into(buf, sample, start_samp, gain=vel * gain * w * 0.62, pan=pan)

    # Extra bit-crushed 1/32nd & 1/64th glitch transition fills before major drops
    fill_times = (28.5, 58.5, 103.5, 133.5, 152.0, 168.0, 183.5)
    for ft in fill_times:
        n_hits = 8
        cur_bpm = bpm_at(ft)
        step_s = (60.0 / cur_bpm) / 8.0  # 1/32nd note at instantaneous tempo
        for i in range(n_hits):
            t_ev = ft + i * step_s
            if t_ev >= TOTAL_DURATION_SECONDS:
                break
            stut = snare_stut64 if i >= 4 else snare_stut32
            pan = -0.6 + 1.2 * (i / float(max(1, n_hits - 1)))
            ramp = 0.45 + 0.55 * (i / float(n_hits))
            mix_into(buf, stut, int(round(t_ev * SAMPLE_RATE)), gain=0.62 * ramp, pan=pan)

    return _apply_section_automation(buf, "risset_drums")


# ---------------------------------------------------------------------------
# 2. Primary 1x 8-Bit Bass Drum (bass_drum)
# ---------------------------------------------------------------------------


def _render_bass_drum() -> np.ndarray:
    """Render crunchy bit-crushed 8-bit kick locked to the primary 1x accelerating pulse."""
    buf = make_stereo_buffer(TOTAL_SAMPLES)
    kick_main = synth_8bit_kick(duration=0.27, start_freq=175.0, end_freq=42.0, sweep_ms=42.0, bits=5, decimate=4)
    kick_hard = synth_8bit_kick(duration=0.25, start_freq=195.0, end_freq=40.0, sweep_ms=36.0, bits=4, decimate=5)
    kick_ghost = synth_8bit_kick(duration=0.16, start_freq=160.0, end_freq=48.0, sweep_ms=32.0, bits=5, decimate=4)

    max_phi = phase_at(TOTAL_DURATION_SECONDS)
    num_beats = int(math.ceil(max_phi))

    for beat_idx in range(num_beats):
        t_hit = time_for_phase(float(beat_idx))
        if t_hit >= TOTAL_DURATION_SECONDS:
            break
        sec_name = section_at_time(t_hit).name
        if sec_name not in ("Bass & Glitch Lock", "Melodic Convergence - Drop 1", "Climax / Overdrive"):
            continue

        kick = kick_hard if sec_name == "Climax / Overdrive" else kick_main
        vel = 1.0 if beat_idx % 4 == 0 else 0.90
        mix_into(buf, kick, int(round(t_hit * SAMPLE_RATE)), gain=vel, pan=0.0)

        # Syncopated offbeat push kick on beat 2.5 & 3.75 during Drop / Climax
        if sec_name in ("Melodic Convergence - Drop 1", "Climax / Overdrive") and beat_idx % 4 == 2:
            t_sync = time_for_phase(float(beat_idx) + 0.5)
            if t_sync < TOTAL_DURATION_SECONDS:
                mix_into(buf, kick_ghost, int(round(t_sync * SAMPLE_RATE)), gain=0.72, pan=0.0)
        if sec_name == "Climax / Overdrive" and beat_idx % 4 == 3:
            t_push = time_for_phase(float(beat_idx) + 0.75)
            if t_push < TOTAL_DURATION_SECONDS:
                mix_into(buf, kick_ghost, int(round(t_push * SAMPLE_RATE)), gain=0.64, pan=0.0)

    return _apply_section_automation(buf, "bass_drum")


# ---------------------------------------------------------------------------
# 3. Heavy PWM / Sub Synth Bass (synth_bass)
# ---------------------------------------------------------------------------


def _render_synth_bass() -> np.ndarray:
    """Render driving root/fifth/octave PWM synth bass locked to the 1x accelerating pulse."""
    buf = make_stereo_buffer(TOTAL_SAMPLES)
    max_phi = phase_at(TOTAL_DURATION_SECONDS)
    num_bars = int(math.ceil(max_phi / 4.0))

    # 4-beat riff pattern in beat offsets: (offset, degree_slot 0=root/1=fifth/2=octave, len_beats, slide_slot)
    riff_main = (
        (0.0, 0, 0.85, None),
        (1.0, 0, 0.45, None),
        (1.5, 2, 0.45, 0),
        (2.0, 1, 0.85, None),
        (3.0, 0, 0.45, None),
        (3.5, 2, 0.45, 1),
    )
    riff_overdrive = (
        (0.0, 0, 0.65, None),
        (0.75, 2, 0.25, None),
        (1.0, 0, 0.45, None),
        (1.5, 1, 0.45, 2),
        (2.0, 0, 0.65, None),
        (2.75, 2, 0.25, 0),
        (3.0, 1, 0.45, None),
        (3.5, 2, 0.45, 0),
    )

    for bar_idx in range(num_bars):
        bar_phi0 = bar_idx * 4.0
        t_bar = time_for_phase(bar_phi0)
        if t_bar >= TOTAL_DURATION_SECONDS:
            break
        sec_name = section_at_time(t_bar).name
        if sec_name not in ("Bass & Glitch Lock", "Melodic Convergence - Drop 1", "Climax / Overdrive"):
            continue

        riff = riff_overdrive if sec_name == "Climax / Overdrive" else riff_main
        cutoff = 1350.0 if sec_name == "Climax / Overdrive" else 980.0

        for off, slot, beat_len, slide_slot in riff:
            phi_start = bar_phi0 + off
            phi_end = phi_start + beat_len
            t0 = time_for_phase(phi_start)
            t1 = time_for_phase(phi_end)
            if t0 >= TOTAL_DURATION_SECONDS:
                continue

            chord_idx = _chord_index_at_time(t0)
            notes = CHORD_ROOT_BASS[chord_idx]
            dur = max(0.075, min(0.75, t1 - t0))
            freq = freq_of(notes[slot])
            slide_f = freq_of(notes[slide_slot]) if slide_slot is not None else None
            tone = synth_pwm_bass(
                freq=freq,
                duration=dur,
                cutoff_hz=cutoff,
                resonance=0.44,
                pulse_width=0.30,
                slide_to_freq=slide_f,
            )
            vel = 1.0 if off in (0.0, 2.0) else 0.86
            mix_into(buf, tone, int(round(t0 * SAMPLE_RATE)), gain=vel, pan=0.0)

    return _apply_section_automation(buf, "synth_bass")


# ---------------------------------------------------------------------------
# 4. Synth Layer 1: Expressive Chiptune/Analog Lead (lead_synth)
# ---------------------------------------------------------------------------


def _render_lead_synth() -> np.ndarray:
    """Render Layer 1 Lead Synth (25% pulse + tri sub, vibrato & portamento) in D Dorian."""
    buf = make_stereo_buffer(TOTAL_SAMPLES)
    max_phi = phase_at(TOTAL_DURATION_SECONDS)
    num_phrases = int(math.ceil(max_phi / 16.0))

    # Memorable 16-beat D Dorian melodic hook: (beat_off, note, beat_len, slide_from_note)
    melody_a = (
        (0.0, "D5", 1.4, None),
        (1.5, "F5", 0.9, "E5"),
        (2.5, "A5", 1.3, None),
        (4.0, "G5", 1.4, "A5"),
        (5.5, "F5", 0.9, None),
        (6.5, "E5", 1.3, None),
        (8.0, "F5", 1.4, "D5"),
        (9.5, "A5", 0.9, None),
        (10.5, "C6", 1.4, "B5"),
        (12.0, "B5", 1.4, None),
        (13.5, "A5", 0.9, None),
        (14.5, "G5", 0.7, None),
        (15.25, "E5", 0.7, None),
    )
    # Variation B: soaring Dorian B-natural lift & heroic cadence
    melody_b = (
        (0.0, "A5", 1.4, "F5"),
        (1.5, "B5", 0.9, None),
        (2.5, "C6", 1.3, None),
        (4.0, "D6", 1.8, "C6"),
        (6.0, "C6", 0.9, None),
        (7.0, "A5", 0.9, None),
        (8.0, "G5", 1.4, "A5"),
        (9.5, "F5", 0.9, None),
        (10.5, "E5", 1.3, None),
        (12.0, "F5", 1.0, None),
        (13.0, "G5", 0.9, None),
        (14.0, "A5", 1.8, "G5"),
    )
    # Sparse echoing breakdown / outro phrase
    melody_sparse = (
        (0.0, "A5", 2.8, "F5"),
        (4.0, "B5", 2.6, "A5"),
        (8.0, "C6", 2.8, None),
        (12.0, "D6", 3.2, "C6"),
    )

    for phrase_idx in range(num_phrases):
        p_phi0 = phrase_idx * 16.0
        t_phrase = time_for_phase(p_phi0)
        if t_phrase >= TOTAL_DURATION_SECONDS:
            break
        sec_name = section_at_time(t_phrase).name
        if sec_name in ("Awakening Pulse", "Bass & Glitch Lock"):
            continue

        if sec_name in ("Half-Time Glitch Breakdown", "Deconstruction Outro"):
            phrase = melody_sparse
            oct_mult = 1.0
        elif sec_name == "Climax / Overdrive":
            phrase = melody_b if phrase_idx % 2 == 1 else melody_a
            oct_mult = 1.0
        else:
            phrase = melody_a if phrase_idx % 2 == 0 else melody_b
            oct_mult = 1.0

        for off, note_name, beat_len, slide_from in phrase:
            t0 = time_for_phase(p_phi0 + off)
            t1 = time_for_phase(p_phi0 + off + beat_len)
            if t0 >= TOTAL_DURATION_SECONDS:
                continue

            dur = max(0.09, min(1.8, t1 - t0))
            f0 = freq_of(note_name) * oct_mult
            sf = freq_of(slide_from) * oct_mult if slide_from is not None else None
            voice = synth_chip_lead(f0, duration=dur, slide_from_freq=sf)
            mix_into(buf, voice, int(round(t0 * SAMPLE_RATE)), gain=0.90, pan=-0.06)

            # Harmonic octave lift during second half of Climax
            if sec_name == "Climax / Overdrive" and t0 >= 158.0:
                hi_voice = synth_chip_lead(
                    min(3200.0, f0 * 2.0),
                    duration=dur * 0.9,
                    slide_from_freq=(min(3200.0, sf * 2.0) if sf is not None else None),
                    vibrato_depth=0.006,
                )
                mix_into(buf, hi_voice, int(round(t0 * SAMPLE_RATE)), gain=0.34, pan=0.18)

    # Stereo ping-pong delay (extra lush in Breakdown and Outro)
    delayed = ping_pong_delay(
        buf,
        delay_samples=int(0.32 * SAMPLE_RATE),
        feedback=0.44,
        mix=0.34,
        damp_hz=3600.0,
    )
    return _apply_section_automation(delayed, "lead_synth")


# ---------------------------------------------------------------------------
# 5. Synth Layer 2: Bell FM / Bandpass Square Pluck Counter-Melody
# ---------------------------------------------------------------------------


def _render_pluck_counter() -> np.ndarray:
    """Render Layer 2 syncopated FM/square pluck weaving in the gaps of the main lead."""
    buf = make_stereo_buffer(TOTAL_SAMPLES)
    max_phi = phase_at(TOTAL_DURATION_SECONDS)
    num_bars = int(math.ceil(max_phi / 4.0))

    # Syncopated offbeat counter-arp placements (offset, scale_note_idx, pan)
    d_dorian_mid = ("D4", "E4", "F4", "G4", "A4", "B4", "C5", "D5", "E5", "F5")
    pattern = (
        (0.50, 4, -0.45),
        (1.00, 6, 0.45),
        (2.00, 7, -0.35),
        (2.50, 5, 0.35),
        (3.25, 8, -0.48),
        (3.75, 4, 0.48),
    )

    pluck_cache: dict[tuple[str, float], np.ndarray] = {}
    for bar_idx in range(num_bars):
        bar_phi0 = bar_idx * 4.0
        t_bar = time_for_phase(bar_phi0)
        if t_bar >= TOTAL_DURATION_SECONDS:
            break
        sec_name = section_at_time(t_bar).name
        if sec_name not in (
            "Melodic Convergence - Drop 1",
            "Half-Time Glitch Breakdown",
            "Climax / Overdrive",
        ):
            continue

        shift = bar_idx % 4
        for off, idx, pan in pattern:
            t0 = time_for_phase(bar_phi0 + off)
            if t0 >= TOTAL_DURATION_SECONDS:
                continue
            note_name = d_dorian_mid[(idx + shift) % len(d_dorian_mid)]
            fm_idx = 3.6 if sec_name == "Climax / Overdrive" else 2.8
            key = (note_name, fm_idx)
            if key not in pluck_cache:
                pluck_cache[key] = synth_pluck_counter(
                    freq_of(note_name), duration=0.22, fm_ratio=2.0, fm_index=fm_idx
                )
            vel = 0.88 if off in (0.50, 2.00) else 0.72
            mix_into(buf, pluck_cache[key], int(round(t0 * SAMPLE_RATE)), gain=vel, pan=pan)

    delayed = ping_pong_delay(
        buf,
        delay_samples=int(0.24 * SAMPLE_RATE),
        feedback=0.38,
        mix=0.30,
        damp_hz=4400.0,
    )
    return _apply_section_automation(delayed, "pluck_counter")


# ---------------------------------------------------------------------------
# 6. Synth Layer 3: Lush Harmonic Pad / Chord Bed (Stable Harmonic Anchor)
# ---------------------------------------------------------------------------


def _render_harmony_pad() -> np.ndarray:
    """Render Layer 3 warm detuned saw/PWM pad with slow stereo chorus/phaser movement."""
    buf = make_stereo_buffer(TOTAL_SAMPLES)
    chord_dur = T_CYCLE * 0.5  # ~4.436 s steady harmonic anchor per chord
    overlap = 0.75  # crossfade tail between sustained chords
    num_chords = int(math.ceil(TOTAL_DURATION_SECONDS / chord_dur))

    pad_cache: dict[tuple[str, float], np.ndarray] = {}
    for idx in range(num_chords):
        t0 = idx * chord_dur
        if t0 >= TOTAL_DURATION_SECONDS:
            break
        sec_name = section_at_time(t0).name
        cutoff = 2400.0 if sec_name in ("Half-Time Glitch Breakdown", "Climax / Overdrive") else 1750.0
        chord_name, note_names = CHORD_PROGRESSION[idx % len(CHORD_PROGRESSION)]
        cache_key = (chord_name, cutoff)
        if cache_key not in pad_cache:
            freqs = [freq_of(n) for n in note_names]
            pad_cache[cache_key] = synth_harmony_pad(
                freqs, duration=chord_dur + overlap, cutoff_hz=cutoff
            )
        mix_into(buf, pad_cache[cache_key], int(round(t0 * SAMPLE_RATE)), gain=0.92)

    return _apply_section_automation(buf, "harmony_pad")


# ---------------------------------------------------------------------------
# Sidechain Ducking, Master Bus, WAV Export, & Arrangement Map
# ---------------------------------------------------------------------------


def compute_sidechain_envelope(
    kick_track: np.ndarray,
    duck_depth: float = 0.52,
    release_ms: float = 125.0,
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    """Generate a gain envelope from kick transients on bass_drum."""
    n = kick_track.shape[0]
    if n == 0:
        return np.ones(0, dtype=np.float32)

    mono = 0.5 * (kick_track[:, 0] + kick_track[:, 1])
    sub = lowpass_filter(mono, 130.0, order=4, sample_rate=sample_rate)

    block_size = max(1, int(0.002 * sample_rate))
    num_blocks = n // block_size
    if num_blocks == 0:
        return np.ones(n, dtype=np.float32)

    peaks = np.abs(sub[: num_blocks * block_size]).reshape(num_blocks, block_size).max(axis=1)
    max_lvl = float(peaks.max())
    if max_lvl < 1e-4:
        return np.ones(n, dtype=np.float32)

    threshold = max_lvl * 0.22
    min_gap = max(1, int(0.070 * sample_rate / block_size))
    onsets: list[int] = []
    last_blk = -min_gap
    for blk in np.flatnonzero(peaks >= threshold):
        blk_i = int(blk)
        if blk_i - last_blk >= min_gap:
            onsets.append(blk_i * block_size)
            last_blk = blk_i

    env = np.ones(n, dtype=np.float32)
    attack_len = max(1, int(0.0025 * sample_rate))
    release_len = max(1, int((release_ms / 1000.0) * sample_rate))
    depth = float(np.clip(duck_depth, 0.0, 0.95))

    attack_curve = np.linspace(1.0, 1.0 - depth, attack_len, dtype=np.float32)
    t_rel = np.linspace(0.0, 1.0, release_len, dtype=np.float32)
    release_curve = (1.0 - depth * np.exp(-3.8 * t_rel)).astype(np.float32)
    release_curve[-1] = 1.0
    duck_shape = np.concatenate((attack_curve, release_curve))
    shape_len = duck_shape.shape[0]

    for onset in onsets:
        end = min(n, onset + shape_len)
        env[onset:end] = np.minimum(env[onset:end], duck_shape[: end - onset])

    return env


def apply_master_bus(
    tracks: dict[str, np.ndarray],
    target_dbfs: float = -1.0,
) -> tuple[np.ndarray, float]:
    """Sum all 6 tracks with headroom, glue compression, soft-clipping, & -1 dBFS norm."""
    mix = make_stereo_buffer(TOTAL_SAMPLES)
    for name in TRACK_NAMES:
        mix += tracks[name] * np.float32(TRACK_MIX_GAINS[name])

    headroom = mix * np.float32(0.56)

    block = 1024
    num_blocks = max(1, headroom.shape[0] // block)
    trimmed = headroom[: num_blocks * block].reshape(num_blocks, block, 2)
    rms = np.sqrt(np.mean(trimmed * trimmed, axis=(1, 2)) + 1e-9)
    threshold = 0.27
    ratio = 2.3
    comp_gain = np.where(
        rms > threshold,
        (threshold + (rms - threshold) / ratio) / rms,
        1.0,
    ).astype(np.float32)
    gain_curve = np.repeat(comp_gain, block)
    if gain_curve.shape[0] < headroom.shape[0]:
        pad = headroom.shape[0] - gain_curve.shape[0]
        gain_curve = np.concatenate((gain_curve, np.full(pad, comp_gain[-1], dtype=np.float32)))

    glued = soft_clip(headroom * gain_curve[:, np.newaxis], drive=1.32)
    target_peak = 10.0 ** (target_dbfs / 20.0)
    peak = float(np.max(np.abs(glued)))
    norm_scale = target_peak / peak if peak > 1e-9 else 1.0
    return (glued * np.float32(norm_scale)).astype(np.float32), norm_scale


def write_wav_16bit(path: Path, audio: np.ndarray, sample_rate: int = SAMPLE_RATE) -> None:
    """Write a float32 stereo/mono array in [-1, 1] to 16-bit PCM WAV."""
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.asarray(audio, dtype=np.float32)
    channels = 1 if arr.ndim == 1 else arr.shape[1]
    pcm = (np.clip(arr, -1.0, 1.0) * 32767.0).astype("<i2")
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())


def build_arrangement_map() -> dict:
    """Build time-, cycle-, and section-indexed arrangement_map.json for player.py."""
    sections_meta = []
    for sec in SECTIONS:
        c0, _ = cycle_progress(sec.start_sec)
        c1, _ = cycle_progress(max(sec.start_sec, sec.end_sec - 1e-4))
        sections_meta.append(
            {
                "name": sec.name,
                "start_sec": round(sec.start_sec, 4),
                "end_sec": round(sec.end_sec, 4),
                "start_time": format_timestamp(sec.start_sec),
                "end_time": format_timestamp(sec.end_sec),
                "start_cycle": c0 + 1,
                "end_cycle": c1 + 1,
                "start_bar": int(sec.start_sec) + 1,
                "end_bar": int(sec.end_sec),
                "description": sec.description,
            }
        )

    # 1-second timeline frames (210 entries) for smooth live BPM, cycle & track meters
    num_frames = int(round(TOTAL_DURATION_SECONDS))
    frames_meta: list[dict] = []
    for sec_idx in range(num_frames):
        t0 = float(sec_idx)
        t1 = min(TOTAL_DURATION_SECONDS, float(sec_idx + 1))
        t_mid = 0.5 * (t0 + t1)
        sec = section_at_time(t_mid)
        cyc_0, _ = cycle_progress(t_mid)
        inst_bpm = round(bpm_at(t_mid), 1)
        span = max(1e-6, sec.end_sec - sec.start_sec)
        sec_frac = float(np.clip((t_mid - sec.start_sec) / span, 0.0, 1.0))

        track_states: dict[str, dict] = {}
        for t_name in TRACK_NAMES:
            g0, g1, sweep = SECTION_TRACK_PLAN[sec.name][t_name]
            active = (g0 > 0.0) or (g1 > 0.0)
            gain = round(_track_gain_at(t_name, t_mid), 3) if active else 0.0
            lp_hz: Optional[float] = None
            if active and sweep is not None:
                f0, f1 = sweep
                lp_hz = round(f0 * ((f1 / f0) ** sec_frac), 1)
            track_states[t_name] = {
                "active": active and gain > 0.005,
                "clip": sec.name if active else None,
                "gain": gain,
                "lp_cutoff_hz": lp_hz,
            }

        frames_meta.append(
            {
                "bar": sec_idx + 1,
                "cycle": cyc_0 + 1,
                "bpm": inst_bpm,
                "section": sec.name,
                "start_sample": int(round(t0 * SAMPLE_RATE)),
                "end_sample": min(TOTAL_SAMPLES, int(round(t1 * SAMPLE_RATE))),
                "start_sec": round(t0, 4),
                "end_sec": round(t1, 4),
                "start_time": format_timestamp(t0),
                "tracks": track_states,
            }
        )

    return {
        "track_name": TRACK_ID,
        "title": TRACK_TITLE,
        "unit_label": "CYCLE",
        "bpm_display": f"{int(BASE_BPM)}-{int(MAX_BPM)} BPM (Risset)",
        "sample_rate": SAMPLE_RATE,
        "base_bpm": BASE_BPM,
        "max_bpm": MAX_BPM,
        "cycle_beats": CYCLE_BEATS,
        "cycle_seconds": round(T_CYCLE, 6),
        "total_cycles": TOTAL_CYCLES,
        "total_bars": num_frames,
        "total_samples": TOTAL_SAMPLES,
        "duration_seconds": round(TOTAL_DURATION_SECONDS, 4),
        "duration_formatted": format_timestamp(TOTAL_DURATION_SECONDS),
        "root_note": ROOT_NOTE,
        "scale": SCALE,
        "tracks": list(TRACK_NAMES),
        "sections": sections_meta,
        "bars": frames_meta,
    }


def print_summary_table(arrangement_map: dict) -> None:
    """Print a concise Section-to-Timestamp summary table to stdout."""
    print()
    print("=" * 94)
    print(
        f"  RISSET GLITCH RENDER COMPLETE  |  "
        f"{int(BASE_BPM)}->{int(MAX_BPM)} BPM Risset ({T_CYCLE:.2f}s / {int(CYCLE_BEATS)}-beat cycle)  |  "
        f"{ROOT_NOTE} {SCALE.title()}  |  {arrangement_map['duration_formatted']}"
    )
    print("=" * 94)
    print(f"  {'Time':<13} {'Cycles':<9} {'Section':<30} {'Active Tracks'}")
    print("-" * 94)
    for sec in arrangement_map["sections"]:
        plan = SECTION_TRACK_PLAN[sec["name"]]
        active_set = [t for t in TRACK_NAMES if plan[t][0] > 0.0 or plan[t][1] > 0.0]
        time_span = f"{sec['start_time']}-{sec['end_time']}"
        cyc_span = f"{sec['start_cycle']:02d}-{sec['end_cycle']:02d}"
        print(
            f"  {time_span:<13} {cyc_span:<9} {sec['name']:<30} {', '.join(active_set)}"
        )
    print("=" * 94)
    print()


def render_track(
    output_dir: Path = OUTPUT_DIR,
    export_stems: bool = False,
    quiet: bool = False,
) -> dict:
    """Render the full 3:30 Risset Glitch track, export WAV(s) + arrangement_map.json."""
    output_dir.mkdir(parents=True, exist_ok=True)

    if not quiet:
        print(
            f"Rendering {TRACK_TITLE} ({TOTAL_DURATION_SECONDS:.0f}s, "
            f"{TOTAL_CYCLES} Risset cycles @ {BASE_BPM:.0f}->{MAX_BPM:.0f} BPM)..."
        )
        print("  [1/6] 4-octave Risset 8-bit percussion stack (risset_drums)...")
    risset_drums = _render_risset_drums()

    if not quiet:
        print("  [2/6] Bit-crushed 8-bit bass drum (bass_drum)...")
    bass_drum = _render_bass_drum()

    if not quiet:
        print("  [3/6] Resonant PWM synth bass (synth_bass)...")
    synth_bass = _render_synth_bass()

    if not quiet:
        print("  [4/6] Layer 1: Chiptune/analog lead synth (lead_synth)...")
    lead_synth = _render_lead_synth()

    if not quiet:
        print("  [5/6] Layer 2: Bell FM / square pluck counter-melody (pluck_counter)...")
    pluck_counter = _render_pluck_counter()

    if not quiet:
        print("  [6/6] Layer 3: Stereo chorus/phaser harmonic pad (harmony_pad)...")
    harmony_pad = _render_harmony_pad()

    # Kick-triggered sidechain ducking on synth_bass (52%) and gently on harmony_pad (24%)
    if not quiet:
        print("Applying 8-bit kick sidechain ducking to synth_bass & harmony_pad...")
    sc_bass = compute_sidechain_envelope(bass_drum, duck_depth=0.52, release_ms=125.0)
    sc_pad = compute_sidechain_envelope(bass_drum, duck_depth=0.24, release_ms=145.0)
    synth_bass *= sc_bass[:, np.newaxis]
    harmony_pad *= sc_pad[:, np.newaxis]

    tracks: dict[str, np.ndarray] = {
        "risset_drums": risset_drums,
        "bass_drum": bass_drum,
        "synth_bass": synth_bass,
        "lead_synth": lead_synth,
        "pluck_counter": pluck_counter,
        "harmony_pad": harmony_pad,
    }

    if not quiet:
        print("Mixing master bus (glue compression + -1.0 dBFS normalization)...")
    master_audio, norm_scale = apply_master_bus(tracks, target_dbfs=-1.0)

    master_path = output_dir / MASTER_WAV_PATH.name
    map_path = output_dir / ARRANGEMENT_MAP_PATH.name
    write_wav_16bit(master_path, master_audio, sample_rate=SAMPLE_RATE)
    if not quiet:
        print(f"Wrote master WAV: {master_path}")

    if export_stems:
        stem_scale = np.float32(0.56 * norm_scale)
        for t_name in TRACK_NAMES:
            stem_path = output_dir / f"stem_{t_name}.wav"
            stem_audio = (
                tracks[t_name] * np.float32(TRACK_MIX_GAINS[t_name]) * stem_scale
            )
            if float(np.max(np.abs(stem_audio))) > 0.98:
                stem_audio = soft_clip(stem_audio, drive=1.1) * np.float32(0.95)
            write_wav_16bit(stem_path, stem_audio, sample_rate=SAMPLE_RATE)
            if not quiet:
                print(f"Wrote stem WAV:   {stem_path}")

    arrangement_map = build_arrangement_map()
    with map_path.open("w", encoding="utf-8") as fh:
        json.dump(arrangement_map, fh, indent=2)
    if not quiet:
        print(f"Wrote timeline:   {map_path}")
        print_summary_table(arrangement_map)

    return arrangement_map


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Render the 3:30 Risset Glitch procedural track."
    )
    parser.add_argument(
        "--stems",
        action="store_true",
        help="Also export individual stem WAVs (output/risset_glitch/stem_*.wav).",
    )
    return parser.parse_args()


def main() -> None:
    """CLI entrypoint when running tracks/risset_glitch/song.py directly."""
    args = _parse_args()
    render_track(output_dir=OUTPUT_DIR, export_stems=args.stems, quiet=False)


if __name__ == "__main__":
    main()
