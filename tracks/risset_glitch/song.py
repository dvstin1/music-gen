# copyright 2026 Dustin Massop, License: GPLv2
"""Risset Glitch: 3:30 deep decelerating Risset, call-and-response melody & knob automation."""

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
    drive_ramp,
    highpass_sweep,
    lowpass_filter,
    lowpass_sweep,
    make_stereo_buffer,
    mix_into,
    ping_pong_delay,
    soft_clip,
    stereo_reverb_swell,
    synth_8bit_click,
    synth_8bit_kick,
    synth_glitch_snare_hat,
    synth_soft_bell_pluck,
    synth_warm_minor_pad,
    synth_warm_sub_bass,
    synth_wistful_lead,
)
from tracks.risset_glitch.config import (
    ARRANGEMENT_MAP_PATH,
    BPM_HIGH,
    BPM_LOW,
    CYCLE_BEATS,
    MASTER_WAV_PATH,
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


@dataclass(frozen=True)
class KnobAutomationSpec:
    """Declarative live-looper knob-turn automation window."""

    name: str
    start_sec: float
    end_sec: float
    target: str
    curve_label: str


# Exact 3 min 30 sec (210 s) decelerating arrangement arc
SECTIONS: tuple[SectionSpec, ...] = (
    SectionSpec(
        "Awakening Pulse",
        0.0,
        30.0,
        "Soft Fm7/Dbmaj7 pad + dry 4-layer decelerating 8-bit Risset pulse; quiet bell teaser",
    ),
    SectionSpec(
        "Bass & Glitch Lock",
        30.0,
        60.0,
        "8-bit kick & warm F1->Db1->Bb0->C1 bass lock; secondary bell carries understated contour",
    ),
    SectionSpec(
        "Melodic Convergence - Drop 1",
        60.0,
        105.0,
        "Wistful F minor lead hook + call-and-response bell answers over Risset drums & bass",
    ),
    SectionSpec(
        "Half-Time Glitch Breakdown",
        105.0,
        135.0,
        "Kick/bass drop; lead/bell relay + HPF sweep (120->1500->120 Hz) & reverb swell build",
    ),
    SectionSpec(
        "Climax / Wistful Overdrive",
        135.0,
        185.0,
        "Reverb swell resolves into full 6-layer climax + warm saturation drive ramp (2:35-3:00)",
    ),
    SectionSpec(
        "Deconstruction Outro",
        185.0,
        210.0,
        "Strip bass; clean lead & fading bell whispers over slowing Risset pulse into LP close",
    ),
)

# Declarative live-looper knob-turn automations (applied during render & printed in summary)
KNOB_AUTOMATIONS: tuple[KnobAutomationSpec, ...] = (
    KnobAutomationSpec(
        "LPF Open",
        0.0,
        30.0,
        "risset_drums, harmony_pad",
        "2.2k->14k Hz / 480->1.2k Hz",
    ),
    KnobAutomationSpec(
        "HPF Sweep",
        105.0,
        135.0,
        "lead_synth, pluck_counter",
        "120 -> 1500 -> 120 Hz",
    ),
    KnobAutomationSpec(
        "Reverb Swell",
        120.0,
        145.0,
        "lead_synth, pluck_counter",
        "Wet 15% -> 65% -> 15%",
    ),
    KnobAutomationSpec(
        "Warm Drive Ramp",
        155.0,
        180.0,
        "lead_synth, pluck_counter",
        "Drive 1.0x -> 3.2x -> 1.0x (auto-gain)",
    ),
    KnobAutomationSpec(
        "LPF Close",
        185.0,
        210.0,
        "risset_drums, lead_synth, harmony_pad",
        "9k -> 260 Hz / 2.6k -> 240 Hz",
    ),
)

# Per-section gain envelopes (gain_start, gain_end, lp_sweep) for all 6 tracks
SECTION_TRACK_PLAN: dict[str, dict[str, tuple[float, float, Optional[tuple[float, float]]]]] = {
    "Awakening Pulse": {
        "risset_drums": (0.72, 1.04, (2200.0, 14000.0)),
        "bass_drum": (0.0, 0.0, None),
        "synth_bass": (0.0, 0.0, None),
        "lead_synth": (0.0, 0.0, None),
        "pluck_counter": (0.08, 0.58, (900.0, 2200.0)),
        "harmony_pad": (0.45, 0.90, (480.0, 1200.0)),
    },
    "Bass & Glitch Lock": {
        "risset_drums": (1.02, 1.12, None),
        "bass_drum": (0.94, 1.04, None),
        "synth_bass": (0.86, 1.02, (360.0, 620.0)),
        "lead_synth": (0.0, 0.0, None),
        "pluck_counter": (0.68, 0.84, None),
        "harmony_pad": (0.70, 0.85, None),
    },
    "Melodic Convergence - Drop 1": {
        "risset_drums": (1.06, 1.12, None),
        "bass_drum": (1.02, 1.06, None),
        "synth_bass": (1.00, 1.04, None),
        "lead_synth": (0.92, 1.00, None),
        "pluck_counter": (0.78, 0.88, None),
        "harmony_pad": (0.75, 0.88, None),
    },
    "Half-Time Glitch Breakdown": {
        "risset_drums": (1.02, 1.12, None),
        "bass_drum": (0.0, 0.0, None),
        "synth_bass": (0.0, 0.0, None),
        "lead_synth": (0.92, 1.00, None),
        "pluck_counter": (0.82, 0.94, None),
        "harmony_pad": (0.92, 1.02, (600.0, 1500.0)),
    },
    "Climax / Wistful Overdrive": {
        "risset_drums": (1.12, 1.20, None),
        "bass_drum": (1.06, 1.10, None),
        "synth_bass": (1.04, 1.08, None),
        "lead_synth": (0.96, 1.04, None),
        "pluck_counter": (0.84, 0.94, None),
        "harmony_pad": (0.85, 0.96, (700.0, 1650.0)),
    },
    "Deconstruction Outro": {
        "risset_drums": (1.06, 0.14, (9000.0, 260.0)),
        "bass_drum": (0.0, 0.0, None),
        "synth_bass": (0.0, 0.0, None),
        "lead_synth": (0.88, 0.06, (2600.0, 240.0)),
        "pluck_counter": (0.64, 0.04, (2200.0, 320.0)),
        "harmony_pad": (0.75, 0.0, (1100.0, 240.0)),
    },
}

# Rhythm-forward balance: crisp Risset drums & 8-bit kick lead; wistful lead floats clearly;
# secondary bell melody sits softer than lead; warm pad grounds quietly (~0.15-0.18).
TRACK_MIX_GAINS: dict[str, float] = {
    "risset_drums": 1.28,
    "bass_drum": 1.05,
    "synth_bass": 0.92,
    "lead_synth": 0.68,
    "pluck_counter": 0.46,
    "harmony_pad": 0.22,
}

# Clean, lush F Natural Minor 4-bar chord cycle: Fm7 -> Dbmaj7 -> Bbm7 -> Csus4
CHORD_PROGRESSION: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("Fm7", ("F2", "C3", "Eb3", "Ab3")),
    ("Dbmaj7", ("Db2", "Ab2", "C3", "F3")),
    ("Bbm7", ("Bb2", "F3", "Ab3", "Db4")),
    ("Csus4", ("C2", "G2", "C3", "F3")),
)

# Matching bass roots: F1 -> Db1 -> Bb0 -> C1
BASS_PROGRESSION: tuple[tuple[str, str], ...] = (
    ("F1", "C2"),
    ("Db1", "Ab1"),
    ("Bb0", "F1"),
    ("C1", "G1"),
)


def section_at_time(t_sec: float) -> SectionSpec:
    """Return the SectionSpec covering timestamp t_sec."""
    for sec in SECTIONS:
        if sec.start_sec <= t_sec < sec.end_sec:
            return sec
    return SECTIONS[-1]


def _track_gain_at(track_name: str, t_sec: float) -> float:
    """Return linearly interpolated section gain for track_name at t_sec."""
    sec = section_at_time(t_sec)
    g0, g1, _ = SECTION_TRACK_PLAN[sec.name][track_name]
    span = max(1e-6, sec.end_sec - sec.start_sec)
    frac = float(np.clip((t_sec - sec.start_sec) / span, 0.0, 1.0))
    return g0 + (g1 - g0) * frac


def _apply_section_automation(track_buf: np.ndarray, track_name: str) -> np.ndarray:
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
        edge = min(seg.shape[0] // 4, int(0.005 * SAMPLE_RATE))
        if edge > 1:
            fade = np.linspace(0.0, 1.0, edge, dtype=np.float32)[:, np.newaxis]
            seg[:edge] *= fade
            seg[-edge:] *= fade[::-1]
        out[s0:s1] += seg
    return out


def _apply_melody_knob_automations(track_buf: np.ndarray) -> np.ndarray:
    """Apply the 3 live-looper knob-turn automations to a melody stem cleanly."""
    out = track_buf.copy()

    # 1) High-Pass Filter Sweep during Breakdown (1:45 - 2:15): 120 Hz -> 1500 Hz -> 120 Hz
    hp_s0 = int(round(105.0 * SAMPLE_RATE))
    hp_s1 = min(TOTAL_SAMPLES, int(round(135.0 * SAMPLE_RATE)))
    hp_len = hp_s1 - hp_s0
    if hp_len > 0:
        u = np.linspace(0.0, 1.0, hp_len, dtype=np.float64)
        arch = 0.5 * (1.0 - np.cos(2.0 * np.pi * u))  # smooth 0 -> 1 -> 0 arch
        cutoff_curve = 120.0 * ((1500.0 / 120.0) ** arch)
        swept = highpass_sweep(out[hp_s0:hp_s1], cutoff_curve, order=3, sample_rate=SAMPLE_RATE)
        # 50 ms boundary crossfade into/out of HPF window so transition is click-free
        xfade = min(hp_len // 4, int(0.050 * SAMPLE_RATE))
        blend = np.ones(hp_len, dtype=np.float32)
        if xfade > 1:
            ramp = np.linspace(0.0, 1.0, xfade, dtype=np.float32)
            blend[:xfade] = ramp
            blend[-xfade:] = ramp[::-1]
        out[hp_s0:hp_s1] = (
            out[hp_s0:hp_s1] * (1.0 - blend[:, np.newaxis])
            + swept * blend[:, np.newaxis]
        )

    # 2) Reverb Wet-Mix Swell across Pre-Climax Transition (2:00 - 2:25): 15% -> 65% -> 15%
    wet_curve = np.full(TOTAL_SAMPLES, 0.15, dtype=np.float32)
    rv_s0 = int(round(120.0 * SAMPLE_RATE))
    rv_s1 = min(TOTAL_SAMPLES, int(round(145.0 * SAMPLE_RATE)))
    if rv_s1 > rv_s0:
        u_rv = np.linspace(0.0, 1.0, rv_s1 - rv_s0, dtype=np.float64)
        # Peak right around 2:14 (just before the 2:15 Climax drop), then ease back to 15%
        arch_rv = 0.5 * (1.0 - np.cos(2.0 * np.pi * u_rv))
        wet_curve[rv_s0:rv_s1] = (0.15 + 0.50 * arch_rv).astype(np.float32)
    out = stereo_reverb_swell(
        out,
        wet_curve=wet_curve,
        feedback=0.80,
        damp=0.42,
        sample_rate=SAMPLE_RATE,
    )

    # 3) Warm Saturation / Drive Ramp during Climax Peak (2:35 - 3:00): 1.0x -> 3.2x -> 1.0x
    dr_s0 = int(round(155.0 * SAMPLE_RATE))
    dr_s1 = min(TOTAL_SAMPLES, int(round(180.0 * SAMPLE_RATE)))
    dr_len = dr_s1 - dr_s0
    if dr_len > 0:
        u_dr = np.linspace(0.0, 1.0, dr_len, dtype=np.float64)
        arch_dr = 0.5 * (1.0 - np.cos(2.0 * np.pi * u_dr))
        drive_curve = (1.0 + 2.2 * arch_dr).astype(np.float32)
        out[dr_s0:dr_s1] = drive_ramp(out[dr_s0:dr_s1], drive_curve, sample_rate=SAMPLE_RATE)

    return out


# ---------------------------------------------------------------------------
# 1. Dry, Prominent 4-Octave Decelerating Risset 8-Bit Percussion Stack
# ---------------------------------------------------------------------------


def _render_risset_drums() -> np.ndarray:
    """Render the crisp, dry 4-octave (0.5x, 1x, 2x, 4x) decelerating Risset drum stack."""
    buf = make_stereo_buffer(TOTAL_SAMPLES)
    rng = np.random.default_rng(7713)

    click_lo = synth_8bit_click(pitch_hz=580.0, duration=0.048, bits=5, decimate=4)
    click_mid = synth_8bit_click(pitch_hz=1160.0, duration=0.036, bits=5, decimate=3)
    click_hi = synth_8bit_click(pitch_hz=2050.0, duration=0.026, bits=4, decimate=2)
    hat_short = synth_glitch_snare_hat(duration=0.040, style="hat", bits=5, decimate=3, seed=0x19A1)
    hat_crisp = synth_glitch_snare_hat(duration=0.025, style="hat", bits=4, decimate=2, seed=0x2B43)
    snare_dry = synth_glitch_snare_hat(duration=0.105, style="snare", bits=5, decimate=3, seed=0x3C85)
    snare_stut32 = synth_glitch_snare_hat(
        duration=0.145,
        style="snare",
        stutter_rate_hz=46.0,
        bits=4,
        decimate=4,
        sweep_hz=(5600.0, 1200.0),
        seed=0x4D97,
    )
    snare_stut64 = synth_glitch_snare_hat(
        duration=0.165,
        style="snare",
        stutter_rate_hz=88.0,
        bits=4,
        decimate=5,
        sweep_hz=(6800.0, 900.0),
        seed=0x5EA9,
    )
    kick_tick = synth_8bit_kick(
        duration=0.125, start_freq=165.0, end_freq=62.0, sweep_ms=26.0, bits=5, decimate=4
    )

    max_base_phi = phase_at(TOTAL_DURATION_SECONDS)

    cell = (
        (0.00, "pulse", 1.00, 0.00),
        (0.50, "hat", 0.64, -0.24),
        (0.75, "click", 0.48, 0.30),
        (1.00, "snare", 0.96, 0.06),
        (1.50, "hat", 0.66, 0.24),
        (1.75, "click", 0.54, -0.28),
    )

    for oct_idx in RISSET_OCTAVE_INDICES:
        rate_mult = 2.0 ** oct_idx
        max_layer_beats = max_base_phi * rate_mult
        num_cells = int(math.ceil(max_layer_beats / 2.0)) + 1
        layer_pan = oct_idx * 0.13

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
                    "Climax / Wistful Overdrive",
                )

                if kind == "pulse":
                    if in_intro:
                        sample = click_lo if oct_idx <= 0 else click_mid
                        gain = 0.78
                    else:
                        sample = kick_tick if oct_idx <= 0 else click_mid
                        gain = 0.80
                elif kind == "hat":
                    sample = hat_crisp if oct_idx >= 1 else hat_short
                    gain = 0.62
                elif kind == "click":
                    sample = click_hi if oct_idx >= 1 else click_mid
                    gain = 0.60
                else:
                    if in_intro:
                        sample = click_mid
                        gain = 0.56
                    elif in_glitch and rng.random() < (
                        0.42 if sec_name == "Climax / Wistful Overdrive" else 0.28
                    ):
                        sample = snare_stut64 if rng.random() < 0.45 else snare_stut32
                        gain = 0.88
                    else:
                        sample = snare_dry
                        gain = 0.84

                start_samp = int(round(t_hit * SAMPLE_RATE))
                pan = float(np.clip(layer_pan + pan_bias, -0.78, 0.78))
                mix_into(buf, sample, start_samp, gain=vel * gain * w * 0.66, pan=pan)

    # Bit-crushed micro-stutter transition fills
    fill_times = (28.4, 58.4, 103.4, 133.4, 152.0, 169.0, 183.4)
    for ft in fill_times:
        n_hits = 8
        cur_bpm = bpm_at(ft)
        base_step_s = (60.0 / cur_bpm) / 8.0
        t_cur = ft
        for i in range(n_hits):
            if t_cur >= TOTAL_DURATION_SECONDS:
                break
            stut = snare_stut64 if i < 4 else snare_stut32
            pan = -0.60 + 1.20 * (i / float(max(1, n_hits - 1)))
            ramp = 0.50 + 0.50 * (i / float(n_hits))
            mix_into(buf, stut, int(round(t_cur * SAMPLE_RATE)), gain=0.66 * ramp, pan=pan)
            t_cur += base_step_s * (1.0 + 0.08 * i)

    return _apply_section_automation(buf, "risset_drums")


# ---------------------------------------------------------------------------
# 2. Primary 1x Decelerating Bit-Crushed 8-Bit Bass Drum
# ---------------------------------------------------------------------------


def _render_bass_drum() -> np.ndarray:
    """Render punchy bit-crushed 8-bit kick locked to the primary 1x decelerating pulse."""
    buf = make_stereo_buffer(TOTAL_SAMPLES)
    kick_main = synth_8bit_kick(
        duration=0.28, start_freq=175.0, end_freq=40.0, sweep_ms=44.0, bits=5, decimate=4
    )
    kick_overdrive = synth_8bit_kick(
        duration=0.26, start_freq=195.0, end_freq=38.0, sweep_ms=38.0, bits=4, decimate=5
    )
    kick_ghost = synth_8bit_kick(
        duration=0.16, start_freq=155.0, end_freq=46.0, sweep_ms=30.0, bits=5, decimate=4
    )

    max_phi = phase_at(TOTAL_DURATION_SECONDS)
    num_beats = int(math.ceil(max_phi))

    for beat_idx in range(num_beats):
        t_hit = time_for_phase(float(beat_idx))
        if t_hit >= TOTAL_DURATION_SECONDS:
            break
        sec_name = section_at_time(t_hit).name
        if sec_name not in (
            "Bass & Glitch Lock",
            "Melodic Convergence - Drop 1",
            "Climax / Wistful Overdrive",
        ):
            continue

        kick = kick_overdrive if sec_name == "Climax / Wistful Overdrive" else kick_main
        vel = 1.0 if beat_idx % 4 == 0 else 0.90
        mix_into(buf, kick, int(round(t_hit * SAMPLE_RATE)), gain=vel, pan=0.0)

        if sec_name in ("Melodic Convergence - Drop 1", "Climax / Wistful Overdrive") and beat_idx % 4 == 2:
            t_sync = time_for_phase(float(beat_idx) + 0.5)
            if t_sync < TOTAL_DURATION_SECONDS:
                mix_into(buf, kick_ghost, int(round(t_sync * SAMPLE_RATE)), gain=0.70, pan=0.0)
        if sec_name == "Climax / Wistful Overdrive" and beat_idx % 4 == 3:
            t_push = time_for_phase(float(beat_idx) + 0.75)
            if t_push < TOTAL_DURATION_SECONDS:
                mix_into(buf, kick_ghost, int(round(t_push * SAMPLE_RATE)), gain=0.62, pan=0.0)

    return _apply_section_automation(buf, "bass_drum")


# ---------------------------------------------------------------------------
# 3. Warm F Minor Sub/Mid Synth Bass (F1 -> Db1 -> Bb0 -> C1)
# ---------------------------------------------------------------------------


def _render_synth_bass() -> np.ndarray:
    """Render warm, gently saturated F1 -> Db1 -> Bb0 -> C1 bass locked to 1x pulse."""
    buf = make_stereo_buffer(TOTAL_SAMPLES)
    max_phi = phase_at(TOTAL_DURATION_SECONDS)
    num_bars = int(math.ceil(max_phi / 4.0))

    pattern_main = (
        (0.0, 0, 2.5),
        (2.5, 0, 1.3),
    )
    pattern_climax = (
        (0.0, 0, 1.8),
        (2.0, 0, 1.0),
        (3.0, 1, 0.9),
    )

    for bar_idx in range(num_bars):
        bar_phi0 = bar_idx * 4.0
        t_bar = time_for_phase(bar_phi0)
        if t_bar >= TOTAL_DURATION_SECONDS:
            break
        sec_name = section_at_time(t_bar).name
        if sec_name not in (
            "Bass & Glitch Lock",
            "Melodic Convergence - Drop 1",
            "Climax / Wistful Overdrive",
        ):
            continue

        pattern = pattern_climax if sec_name == "Climax / Wistful Overdrive" else pattern_main
        cutoff = 540.0 if sec_name == "Climax / Wistful Overdrive" else 440.0
        chord_roots = BASS_PROGRESSION[bar_idx % len(BASS_PROGRESSION)]

        for off, slot, beat_len in pattern:
            t0 = time_for_phase(bar_phi0 + off)
            t1 = time_for_phase(bar_phi0 + off + beat_len)
            if t0 >= TOTAL_DURATION_SECONDS:
                continue

            dur = max(0.20, min(2.8, t1 - t0))
            tone = synth_warm_sub_bass(
                freq=freq_of(chord_roots[slot]),
                duration=dur,
                cutoff_hz=cutoff,
            )
            vel = 1.0 if off == 0.0 else 0.86
            mix_into(buf, tone, int(round(t0 * SAMPLE_RATE)), gain=vel, pan=0.0)

    return _apply_section_automation(buf, "synth_bass")


# ---------------------------------------------------------------------------
# 4. Synth Layer 1: Gentle, Wistful F Minor Lead (Call Phrase)
# ---------------------------------------------------------------------------


def _render_lead_synth() -> np.ndarray:
    """Render wistful 4-bar F minor lead hook with clean rests for call-and-response."""
    buf = make_stereo_buffer(TOTAL_SAMPLES)
    max_phi = phase_at(TOTAL_DURATION_SECONDS)
    num_phrases = int(math.ceil(max_phi / 16.0))

    # Call phrases leaving generous breathing rests for pluck_counter to answer:
    motif_a = (
        # Bar 1 (Fm7): call -> rest 3.5..4.0
        (0.0, "C5", 1.4, None),
        (1.5, "Ab4", 0.9, None),
        (2.5, "Bb4", 0.9, None),
        # Bar 2 (Dbmaj7): call -> rest 6.5..8.0 (bell answers!)
        (4.0, "Ab4", 1.3, "Bb4"),
        (5.5, "F4", 1.1, None),
        # Bar 3 (Bbm7): call -> rest 11.2..12.0
        (8.0, "Bb4", 0.9, None),
        (9.0, "C5", 1.3, None),
        (10.5, "Eb5", 0.8, None),
        # Bar 4 (Csus4): call -> rest 14.2..16.0 (bell answers!)
        (12.0, "C5", 1.8, "Eb5"),
    )

    motif_b = (
        # Bar 1 (Fm7)
        (0.0, "C5", 1.4, None),
        (1.5, "Eb5", 0.9, None),
        (2.5, "F5", 1.0, "Eb5"),
        # Bar 2 (Dbmaj7) -> rest 6.5..8.0
        (4.0, "Eb5", 1.3, None),
        (5.5, "C5", 1.1, None),
        # Bar 3 (Bbm7)
        (8.0, "Bb4", 1.3, None),
        (9.5, "Ab4", 0.9, None),
        (10.5, "G4", 0.8, None),
        # Bar 4 (Csus4) -> rest 14.2..16.0
        (12.0, "F4", 2.0, "G4"),
    )

    # Breakdown relay: lead sings first half (beats 0..7.5), rests beats 8..16 for bell relay!
    motif_breakdown_call = (
        (0.0, "C5", 2.0, None),
        (2.5, "Eb5", 1.2, None),
        (4.0, "Ab4", 2.2, "Bb4"),
    )

    motif_outro = (
        (0.0, "C5", 2.4, None),
        (4.0, "Ab4", 2.4, "Bb4"),
        (8.0, "Eb5", 2.2, "C5"),
    )

    for phrase_idx in range(num_phrases):
        p_phi0 = phrase_idx * 16.0
        t_phrase = time_for_phase(p_phi0)
        if t_phrase >= TOTAL_DURATION_SECONDS:
            break
        sec_name = section_at_time(t_phrase).name
        if sec_name in ("Awakening Pulse", "Bass & Glitch Lock"):
            continue

        if sec_name == "Half-Time Glitch Breakdown":
            motif = motif_breakdown_call
        elif sec_name == "Deconstruction Outro":
            motif = motif_outro
        else:
            motif = motif_a if phrase_idx % 2 == 0 else motif_b

        for off, note_name, beat_len, slide_from in motif:
            t0 = time_for_phase(p_phi0 + off)
            t1 = time_for_phase(p_phi0 + off + beat_len)
            if t0 >= TOTAL_DURATION_SECONDS:
                continue

            dur = max(0.30, min(2.6, t1 - t0))
            f0 = freq_of(note_name)
            sf = freq_of(slide_from) if slide_from is not None else None
            voice = synth_wistful_lead(
                f0,
                duration=dur,
                slide_from_freq=sf,
                vibrato_hz=4.8,
                vibrato_depth=0.0055,
                cutoff_hz=1800.0,
            )
            mix_into(buf, voice, int(round(t0 * SAMPLE_RATE)), gain=0.90, pan=-0.08)

            # Warm octave shimmer in Climax
            if sec_name == "Climax / Wistful Overdrive" and t0 >= 152.0:
                hi_voice = synth_wistful_lead(
                    f0 * 2.0,
                    duration=dur * 0.92,
                    slide_from_freq=(sf * 2.0 if sf is not None else None),
                    vibrato_hz=4.8,
                    vibrato_depth=0.0045,
                    cutoff_hz=2200.0,
                )
                mix_into(buf, hi_voice, int(round(t0 * SAMPLE_RATE)), gain=0.26, pan=0.18)

    delayed = ping_pong_delay(
        buf,
        delay_samples=int(0.38 * SAMPLE_RATE),
        feedback=0.34,
        mix=0.24,
        damp_hz=2400.0,
    )
    automated = _apply_section_automation(delayed, "lead_synth")
    return _apply_melody_knob_automations(automated)


# ---------------------------------------------------------------------------
# 5. Synth Layer 2: Call-and-Response Answering Secondary Melody (pluck_counter)
# ---------------------------------------------------------------------------


def _render_pluck_counter() -> np.ndarray:
    """Render subdued secondary bell melody: answers lead in rests, carries contour solo."""
    buf = make_stereo_buffer(TOTAL_SAMPLES)
    max_phi = phase_at(TOTAL_DURATION_SECONDS)
    num_phrases = int(math.ceil(max_phi / 16.0))

    # A) Answering phrases tucked cleanly into lead_synth's rests (Drop 1 & Climax)
    # (beat_offset_in_16, note_name, duration_s, vel, pan)
    call_response_answers = (
        # Answers end of Bar 1 (Fm7)
        (3.25, "F5", 0.42, 0.72, 0.36),
        (3.75, "Eb5", 0.38, 0.64, -0.32),
        # Answers Bar 2 rest (Dbmaj7)
        (6.75, "C5", 0.44, 0.78, 0.40),
        (7.25, "Ab4", 0.44, 0.70, -0.38),
        (7.75, "Bb4", 0.36, 0.66, 0.28),
        # Answers end of Bar 3 (Bbm7)
        (11.25, "F5", 0.42, 0.74, -0.40),
        (11.75, "C5", 0.38, 0.68, 0.34),
        # Answers Bar 4 rest (Csus4 -> leads back to Fm7)
        (14.50, "G4", 0.46, 0.76, -0.36),
        (15.00, "Bb4", 0.44, 0.72, 0.38),
        (15.50, "C5", 0.48, 0.78, -0.26),
    )

    # B) Understated solo contour when lead_synth is muted (Awakening Pulse & Bass Lock)
    understated_contour = (
        (0.0, "C5", 0.55, 0.74, 0.22),
        (2.0, "Ab4", 0.50, 0.66, -0.26),
        (4.0, "Ab4", 0.55, 0.70, 0.26),
        (6.0, "F4", 0.55, 0.64, -0.22),
        (8.0, "Bb4", 0.52, 0.72, 0.28),
        (10.0, "Eb5", 0.56, 0.76, -0.30),
        (12.0, "C5", 0.60, 0.74, 0.24),
        (14.5, "G4", 0.52, 0.66, -0.24),
    )

    # C) Breakdown relay: answers across beats 8..16 while lead_synth rests!
    breakdown_relay_answer = (
        (6.75, "F5", 0.46, 0.68, 0.38),
        (8.00, "Bb4", 0.58, 0.80, -0.28),
        (9.50, "C5", 0.54, 0.78, 0.30),
        (11.00, "Eb5", 0.62, 0.84, -0.34),
        (12.50, "C5", 0.60, 0.78, 0.32),
        (14.50, "G4", 0.58, 0.72, -0.26),
    )

    # D) Outro whisper echoes
    outro_whisper = (
        (6.75, "F5", 0.52, 0.66, 0.36),
        (11.50, "C5", 0.60, 0.62, -0.36),
        (14.50, "Ab4", 0.64, 0.56, 0.28),
    )

    bell_cache: dict[tuple[str, float], np.ndarray] = {}
    for phrase_idx in range(num_phrases):
        p_phi0 = phrase_idx * 16.0
        t_phrase = time_for_phase(p_phi0)
        if t_phrase >= TOTAL_DURATION_SECONDS:
            break
        sec_name = section_at_time(t_phrase).name

        if sec_name in ("Awakening Pulse", "Bass & Glitch Lock"):
            events = understated_contour
        elif sec_name == "Half-Time Glitch Breakdown":
            events = breakdown_relay_answer
        elif sec_name == "Deconstruction Outro":
            events = outro_whisper
        else:
            events = call_response_answers

        for off, note_name, dur_s, vel, pan in events:
            t0 = time_for_phase(p_phi0 + off)
            if t0 >= TOTAL_DURATION_SECONDS:
                continue
            # Keep first 12 seconds of Awakening Pulse bare Risset + pad before bell teaser
            if t0 < 12.0:
                continue
            key = (note_name, dur_s)
            if key not in bell_cache:
                bell_cache[key] = synth_soft_bell_pluck(freq_of(note_name), duration=dur_s)
            mix_into(buf, bell_cache[key], int(round(t0 * SAMPLE_RATE)), gain=vel, pan=pan)

    delayed = ping_pong_delay(
        buf,
        delay_samples=int(0.32 * SAMPLE_RATE),
        feedback=0.30,
        mix=0.22,
        damp_hz=2500.0,
    )
    automated = _apply_section_automation(delayed, "pluck_counter")
    return _apply_melody_knob_automations(automated)


# ---------------------------------------------------------------------------
# 6. Synth Layer 3: Warm Grounding Minor 7th / Sus4 Pad
# ---------------------------------------------------------------------------


def _render_harmony_pad() -> np.ndarray:
    """Render warm Fm7 -> Dbmaj7 -> Bbm7 -> Csus4 pad locked cleanly to each 4-beat bar."""
    buf = make_stereo_buffer(TOTAL_SAMPLES)
    max_phi = phase_at(TOTAL_DURATION_SECONDS)
    num_bars = int(math.ceil(max_phi / 4.0))

    pad_cache: dict[tuple[str, int, bool], np.ndarray] = {}
    for bar_idx in range(num_bars):
        t0 = time_for_phase(bar_idx * 4.0)
        t1 = time_for_phase((bar_idx + 1) * 4.0)
        if t0 >= TOTAL_DURATION_SECONDS:
            break

        chord_name, note_names = CHORD_PROGRESSION[bar_idx % len(CHORD_PROGRESSION)]
        dur = max(0.9, (t1 - t0) + 0.65)
        dur_bucket = int(round(dur * 20))
        rising = (bar_idx % 2) == 0
        key = (chord_name, dur_bucket, rising)

        if key not in pad_cache:
            f_start, f_end = (520.0, 1280.0) if rising else (1220.0, 500.0)
            pad_cache[key] = synth_warm_minor_pad(
                [freq_of(n) for n in note_names],
                duration=dur_bucket / 20.0,
                start_cutoff_hz=f_start,
                end_cutoff_hz=f_end,
            )
        mix_into(buf, pad_cache[key], int(round(t0 * SAMPLE_RATE)), gain=0.90)

    return _apply_section_automation(buf, "harmony_pad")


# ---------------------------------------------------------------------------
# Sidechain Ducking, Master Bus, WAV Export, & Arrangement Map
# ---------------------------------------------------------------------------


def compute_sidechain_envelope(
    kick_track: np.ndarray,
    duck_depth: float = 0.52,
    release_ms: float = 130.0,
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

    # Generous headroom before glue/limiter so drive & reverb swells never clip
    headroom = mix * np.float32(0.52)

    block = 1024
    num_blocks = max(1, headroom.shape[0] // block)
    trimmed = headroom[: num_blocks * block].reshape(num_blocks, block, 2)
    rms = np.sqrt(np.mean(trimmed * trimmed, axis=(1, 2)) + 1e-9)
    threshold = 0.26
    ratio = 2.2
    comp_gain = np.where(
        rms > threshold,
        (threshold + (rms - threshold) / ratio) / rms,
        1.0,
    ).astype(np.float32)
    gain_curve = np.repeat(comp_gain, block)
    if gain_curve.shape[0] < headroom.shape[0]:
        pad = headroom.shape[0] - gain_curve.shape[0]
        gain_curve = np.concatenate((gain_curve, np.full(pad, comp_gain[-1], dtype=np.float32)))

    glued = soft_clip(headroom * gain_curve[:, np.newaxis], drive=1.25)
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


def _active_knobs_for_span(start_sec: float, end_sec: float) -> list[str]:
    """Return human-readable knob-turn labels overlapping [start_sec, end_sec]."""
    labels: list[str] = []
    for k in KNOB_AUTOMATIONS:
        if k.start_sec < end_sec and k.end_sec > start_sec:
            labels.append(f"{k.name} ({format_timestamp(k.start_sec)}-{format_timestamp(k.end_sec)})")
    return labels


def build_arrangement_map() -> dict:
    """Build time-, cycle-, section-, and knob-indexed arrangement_map.json for player.py."""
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
                "knob_automations": _active_knobs_for_span(sec.start_sec, sec.end_sec),
                "description": sec.description,
            }
        )

    knobs_meta = [
        {
            "name": k.name,
            "start_sec": k.start_sec,
            "end_sec": k.end_sec,
            "start_time": format_timestamp(k.start_sec),
            "end_time": format_timestamp(k.end_sec),
            "target": k.target,
            "curve": k.curve_label,
        }
        for k in KNOB_AUTOMATIONS
    ]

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
            if t_name == "pluck_counter" and t_mid < 12.0:
                active = False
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
        "bpm_display": f"{int(BPM_HIGH)}->{int(BPM_LOW)} BPM (Deep Risset Decel)",
        "sample_rate": SAMPLE_RATE,
        "bpm_high": BPM_HIGH,
        "bpm_low": BPM_LOW,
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
        "knob_automations": knobs_meta,
        "sections": sections_meta,
        "bars": frames_meta,
    }


def print_summary_table(arrangement_map: dict) -> None:
    """Print Section-to-Timestamp and Live-Looper Knob Automation summary tables."""
    print()
    print("=" * 108)
    print(
        f"  RISSET GLITCH RENDER COMPLETE  |  "
        f"{int(BPM_HIGH)}->{int(BPM_LOW)} BPM Deep Decelerating Risset ({T_CYCLE:.2f}s / {int(CYCLE_BEATS)}-beat cycle)  |  "
        f"{ROOT_NOTE} Natural Minor  |  {arrangement_map['duration_formatted']}"
    )
    print("=" * 108)
    print(f"  {'Time':<13} {'Cycles':<8} {'Section':<30} {'Active Tracks / Knob Automations'}")
    print("-" * 108)
    for sec in arrangement_map["sections"]:
        plan = SECTION_TRACK_PLAN[sec["name"]]
        active_set = [t for t in TRACK_NAMES if plan[t][0] > 0.0 or plan[t][1] > 0.0]
        time_span = f"{sec['start_time']}-{sec['end_time']}"
        cyc_span = f"{sec['start_cycle']:02d}-{sec['end_cycle']:02d}"
        knobs = sec.get("knob_automations", [])
        knob_suffix = f"  |  KNOBS: {'; '.join(knobs)}" if knobs else ""
        print(
            f"  {time_span:<13} {cyc_span:<8} {sec['name']:<30} {', '.join(active_set)}{knob_suffix}"
        )
    print("-" * 108)
    print("  LIVE-LOOPER KNOB AUTOMATIONS:")
    for k in arrangement_map["knob_automations"]:
        t_span = f"{k['start_time']}-{k['end_time']}"
        print(f"    {t_span:<13} {k['name']:<18} [{k['target']}]  {k['curve']}")
    print("=" * 108)
    print()


def render_track(
    output_dir: Path = OUTPUT_DIR,
    export_stems: bool = False,
    quiet: bool = False,
) -> dict:
    """Render the full 3:30 deep decelerating Risset Glitch track + map."""
    output_dir.mkdir(parents=True, exist_ok=True)

    if not quiet:
        print(
            f"Rendering {TRACK_TITLE} ({TOTAL_DURATION_SECONDS:.0f}s, "
            f"{TOTAL_CYCLES} Risset cycles @ {BPM_HIGH:.0f}->{BPM_LOW:.0f} BPM)..."
        )
        print("  [1/6] Dry 4-octave deep decelerating Risset 8-bit drums (risset_drums)...")
    risset_drums = _render_risset_drums()

    if not quiet:
        print("  [2/6] Bit-crushed 8-bit bass drum (bass_drum)...")
    bass_drum = _render_bass_drum()

    if not quiet:
        print("  [3/6] Warm F1->Db1->Bb0->C1 minor synth bass (synth_bass)...")
    synth_bass = _render_synth_bass()

    if not quiet:
        print("  [4/6] Layer 1: Wistful F minor lead + HPF/Reverb/Drive knobs (lead_synth)...")
    lead_synth = _render_lead_synth()

    if not quiet:
        print("  [5/6] Layer 2: Call-and-response secondary bell + knobs (pluck_counter)...")
    pluck_counter = _render_pluck_counter()

    if not quiet:
        print("  [6/6] Layer 3: Warm Fm7/Dbmaj7/Bbm7/Csus4 grounding pad (harmony_pad)...")
    harmony_pad = _render_harmony_pad()

    if not quiet:
        print("Applying 8-bit kick sidechain ducking to synth_bass & harmony_pad...")
    sc_bass = compute_sidechain_envelope(bass_drum, duck_depth=0.52, release_ms=130.0)
    sc_pad = compute_sidechain_envelope(bass_drum, duck_depth=0.22, release_ms=150.0)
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
        stem_scale = np.float32(0.52 * norm_scale)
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
        description="Render the 3:30 deep decelerating Risset Glitch track."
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
