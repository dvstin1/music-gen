# SPDX-License-Identifier: CC-BY-SA-4.0
# Copyright 2026 Dustin Massop
"""Bird Bath: 3:30 spacious phase-locked Risset composition with macro-wave percussion."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Optional

import numpy as np

from audio_io import write_ogg
from config import midi_to_freq, note_to_midi
from groovebox import humanize_grid
from synth import (
    drive_ramp,
    effect_dotted_delay,
    highpass_sweep,
    lowpass_filter,
    lowpass_sweep,
    make_stereo_buffer,
    mix_into,
    soft_clip,
    stereo_reverb_swell,
    synth_wistful_lead,
)
from tracks.bird_bath.config import (
    ARRANGEMENT_MAP_PATH,
    BPM_HIGH,
    BPM_LOW,
    CYCLE_BEATS,
    MASTER_OGG_PATH,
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
from tracks.bird_bath.patterns import (
    BASS_LPF_HZ,
    BASS_PROGRESSION,
    CHORD_PROGRESSION,
    CHORD_TRIAD_SPECS,
    LEAD_CALL_A,
    LEAD_CALL_B,
    LEAD_CALL_BREAKDOWN,
    LEAD_CALL_OUTRO,
    MACRO_WAVES,
    PERC_KIT_SEED,
    PERC_SYNCOPATED_BARS,
    PERC_VELOCITY_ACCENTS,
    RECOVERY_WINDOWS,
    RISSET_LPF_HZ,
    TOM_TUNING_HZ,
    generate_raindrop_events,
    hat_phrase_velocities,
    macro_wave_at,
    recovery_quiet_factor,
    risset_layer_phase_gate,
    synth_gentle_closed_hat,
    synth_muted_rim_clave,
    synth_phase_breathing_bass,
    synth_phase_chord_swell,
    synth_raindrop_bell,
    synth_soft_low_kick,
    synth_tuned_hand_tom,
    synth_water_droplet_voice,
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


@dataclass(frozen=True)
class PercHit:
    """Single strictly non-overlapping percussion event on the 1x Risset stream."""

    t_start: float
    t_end: float
    voice_id: str
    gain: float
    pan: float
    wave_id: int


# Exact 3 min 30 sec (210 s) spacious phase-locked decelerating Risset arrangement arc
SECTIONS: tuple[SectionSpec, ...] = (
    SectionSpec(
        "Awakening Pulse",
        0.0,
        30.0,
        "Sparse 0.5x Gm7/Dm7/Fmaj7/Cadd9 swells + Risset droplets; 2x raindrop teaser",
    ),
    SectionSpec(
        "Bass & Glitch Lock",
        30.0,
        60.0,
        "1x breathing bass (<240 Hz) + organic 14-24 s macro-wave 4-voice percussion & recovery",
    ),
    SectionSpec(
        "Melodic Convergence - Drop 1",
        60.0,
        105.0,
        "Spacious 2-3 note 1x lead & ultra-sparse 2x raindrops over Waves 2-3 & quiet recoveries",
    ),
    SectionSpec(
        "Half-Time Glitch Breakdown",
        105.0,
        135.0,
        "Bass & kit rest; wide open 0.5x swells + airy 1x/2x echoes via HPF arch & reverb",
    ),
    SectionSpec(
        "Climax / Wistful Overdrive",
        135.0,
        185.0,
        "Waves 4-5 layered bloom with 6 s mid-recovery & 4 s smooth penultimate reverb glide",
    ),
    SectionSpec(
        "Deconstruction Outro",
        185.0,
        210.0,
        "Seamless tail wash into quiet slowing 0.5x swells, 2-note lead & faint raindrop echoes",
    ),
)

# Declarative live-looper knob-turn automations (applied during render & printed in summary)
KNOB_AUTOMATIONS: tuple[KnobAutomationSpec, ...] = (
    KnobAutomationSpec(
        "LPF Open",
        0.0,
        30.0,
        "risset_drums, harmony_pad",
        "1.2k->3.0k Hz / 420->1.0k Hz",
    ),
    KnobAutomationSpec(
        "HPF Sweep",
        105.0,
        135.0,
        "lead_synth, pluck_counter",
        "90 -> 950 -> 90 Hz",
    ),
    KnobAutomationSpec(
        "Reverb Swell",
        120.0,
        145.0,
        "lead_synth, pluck_counter",
        "Wet 22% -> 60% -> 22% (+ 180-192s outro glide)",
    ),
    KnobAutomationSpec(
        "Warm Tape Glow",
        155.0,
        180.0,
        "lead_synth, pluck_counter",
        "Drive 1.0x -> 1.40x -> 1.0x (auto-gain)",
    ),
    KnobAutomationSpec(
        "LPF Close",
        185.0,
        210.0,
        "risset_drums, lead_synth, harmony_pad",
        "2.8k -> 260 Hz / 1.5k -> 240 Hz / 1.1k -> 240 Hz",
    ),
)

# Per-section gain envelopes (gain_start, gain_end, lp_sweep) matched continuously across
# boundaries so there is never an abrupt gain or filter jump into the Outro at 185.0 s.
SECTION_TRACK_PLAN: dict[str, dict[str, tuple[float, float, Optional[tuple[float, float]]]]] = {
    "Awakening Pulse": {
        "risset_drums": (0.52, 0.80, (1200.0, 2900.0)),
        "bass_drum": (0.0, 0.0, None),
        "synth_bass": (0.0, 0.0, None),
        "lead_synth": (0.0, 0.0, None),
        "pluck_counter": (0.14, 0.58, (1000.0, 2400.0)),
        "harmony_pad": (0.46, 0.82, (420.0, 1000.0)),
    },
    "Bass & Glitch Lock": {
        "risset_drums": (0.80, 0.86, None),
        "bass_drum": (0.85, 0.92, None),
        "synth_bass": (0.86, 0.96, (175.0, 225.0)),
        "lead_synth": (0.0, 0.0, None),
        "pluck_counter": (0.58, 0.74, None),
        "harmony_pad": (0.82, 0.84, None),
    },
    "Melodic Convergence - Drop 1": {
        "risset_drums": (0.86, 0.84, None),
        "bass_drum": (0.92, 0.94, None),
        "synth_bass": (0.96, 0.98, None),
        "lead_synth": (0.80, 0.86, None),
        "pluck_counter": (0.74, 0.80, None),
        "harmony_pad": (0.84, 0.86, None),
    },
    "Half-Time Glitch Breakdown": {
        "risset_drums": (0.84, 0.86, None),
        "bass_drum": (0.0, 0.0, None),
        "synth_bass": (0.0, 0.0, None),
        "lead_synth": (0.86, 0.88, None),
        "pluck_counter": (0.80, 0.84, None),
        "harmony_pad": (0.86, 0.90, (540.0, 1100.0)),
    },
    "Climax / Wistful Overdrive": {
        "risset_drums": (0.86, 0.84, None),
        "bass_drum": (0.92, 0.92, None),
        "synth_bass": (0.96, 0.98, None),
        "lead_synth": (0.88, 0.82, None),
        "pluck_counter": (0.84, 0.76, None),
        "harmony_pad": (0.90, 0.84, (580.0, 1100.0)),
    },
    "Deconstruction Outro": {
        "risset_drums": (0.84, 0.10, (2800.0, 260.0)),
        "bass_drum": (0.0, 0.0, None),
        "synth_bass": (0.0, 0.0, None),
        "lead_synth": (0.82, 0.04, (1500.0, 240.0)),
        "pluck_counter": (0.76, 0.04, (2400.0, 320.0)),
        "harmony_pad": (0.84, 0.0, (1100.0, 240.0)),
    },
}

# Spacious, gentle mix balance (~3.5-4 dB softer percussion than prior revision)
TRACK_MIX_GAINS: dict[str, float] = {
    "risset_drums": 1.12,
    "bass_drum": 0.48,
    "synth_bass": 0.86,
    "lead_synth": 0.56,
    "pluck_counter": 1.32,
    "harmony_pad": 1.56,
}

# Smooth fade-out durations (seconds) when a track exits into a quiet section
PENULTIMATE_FADE_SEC: float = 4.0  # 181.0 -> 185.0 s raised-cosine fade into Outro
BREAKDOWN_FADE_SEC: float = 3.0    # 102.0 -> 105.0 s raised-cosine fade into Breakdown

# Voice decay lengths (seconds) for strict non-overlapping percussion scheduling
PERC_VOICE_DURATIONS: dict[str, float] = {
    "kick_lo": 0.26,
    "kick_hi": 0.22,
    "tom_g2": 0.135,
    "tom_d3": 0.125,
    "tom_f3": 0.118,
    "rim_lo": 0.044,
    "rim_hi": 0.040,
    "hat_soft": 0.044,
    "hat_tick": 0.042,
}


def section_at_time(t_sec: float) -> SectionSpec:
    """Return the SectionSpec covering timestamp t_sec."""
    for sec in SECTIONS:
        if sec.start_sec <= t_sec < sec.end_sec:
            return sec
    return SECTIONS[-1]


def _in_recovery_window(t_sec: float) -> bool:
    """Return True if t_sec lies inside one of the 4-7 s quiet recovery windows."""
    return any(w0 <= t_sec < w1 for w0, w1 in RECOVERY_WINDOWS)


def _track_gain_at(track_name: str, t_sec: float) -> float:
    """Return smoothly interpolated section gain for track_name at t_sec."""
    sec = section_at_time(t_sec)
    g0, g1, _ = SECTION_TRACK_PLAN[sec.name][track_name]
    span = max(1e-6, sec.end_sec - sec.start_sec)
    frac = float(np.clip((t_sec - sec.start_sec) / span, 0.0, 1.0))
    gain = g0 + (g1 - g0) * frac

    # Apply smooth penultimate / breakdown raised-cosine fade-out for exiting layers
    if sec.name == "Climax / Wistful Overdrive" and track_name in ("bass_drum", "synth_bass"):
        fade_start = sec.end_sec - PENULTIMATE_FADE_SEC
        if t_sec >= fade_start:
            u = float(np.clip((t_sec - fade_start) / PENULTIMATE_FADE_SEC, 0.0, 1.0))
            gain *= 0.5 * (1.0 + math.cos(math.pi * u))
    elif sec.name == "Melodic Convergence - Drop 1" and track_name in ("bass_drum", "synth_bass"):
        fade_start = sec.end_sec - BREAKDOWN_FADE_SEC
        if t_sec >= fade_start:
            u = float(np.clip((t_sec - fade_start) / BREAKDOWN_FADE_SEC, 0.0, 1.0))
            gain *= 0.5 * (1.0 + math.cos(math.pi * u))
    return gain


def _apply_section_automation(track_buf: np.ndarray, track_name: str) -> np.ndarray:
    """Apply continuous gain ramps, smooth boundary fades, and crossfaded LP sweeps."""
    # 1) Apply any per-section low-pass sweeps with generous 1.5 s boundary crossfades
    filtered = track_buf.copy()
    xfade_n = int(round(1.5 * SAMPLE_RATE))
    for sec in SECTIONS:
        g0, g1, sweep = SECTION_TRACK_PLAN[sec.name][track_name]
        if sweep is None or (g0 <= 0.0 and g1 <= 0.0):
            continue
        s0 = int(round(sec.start_sec * SAMPLE_RATE))
        s1 = min(TOTAL_SAMPLES, int(round(sec.end_sec * SAMPLE_RATE)))
        seg_len = s1 - s0
        if seg_len <= 0:
            continue
        swept = lowpass_sweep(
            track_buf[s0:s1], sweep[0], sweep[1], order=4, sample_rate=SAMPLE_RATE
        )
        blend = np.ones(seg_len, dtype=np.float32)
        if s0 > 0:
            fade_in = min(seg_len // 3, xfade_n)
            if fade_in > 1:
                u_in = np.linspace(0.0, 1.0, fade_in, dtype=np.float64)
                blend[:fade_in] = (0.5 * (1.0 - np.cos(np.pi * u_in))).astype(np.float32)
        if s1 < TOTAL_SAMPLES:
            fade_out = min(seg_len // 3, xfade_n)
            if fade_out > 1:
                u_out = np.linspace(0.0, 1.0, fade_out, dtype=np.float64)
                blend[-fade_out:] *= (0.5 * (1.0 + np.cos(np.pi * u_out))).astype(np.float32)
        filtered[s0:s1] = (
            filtered[s0:s1] * (1.0 - blend[:, np.newaxis]) + swept * blend[:, np.newaxis]
        )

    # 2) Build a continuous sample-accurate gain curve with zero abrupt boundary chops
    gain_curve = np.zeros(TOTAL_SAMPLES, dtype=np.float32)
    for idx, sec in enumerate(SECTIONS):
        g0, g1, _ = SECTION_TRACK_PLAN[sec.name][track_name]
        s0 = int(round(sec.start_sec * SAMPLE_RATE))
        s1 = min(TOTAL_SAMPLES, int(round(sec.end_sec * SAMPLE_RATE)))
        seg_len = s1 - s0
        if seg_len <= 0 or (g0 <= 0.0 and g1 <= 0.0):
            continue

        seg_gain = np.linspace(g0, g1, seg_len, dtype=np.float32)

        # Gentle fade-in only if the preceding section had this track muted
        prev_active = idx > 0 and (
            SECTION_TRACK_PLAN[SECTIONS[idx - 1].name][track_name][1] > 0.0
        )
        if idx > 0 and not prev_active:
            fi_n = min(seg_len // 4, int(round(0.35 * SAMPLE_RATE)))
            if fi_n > 1:
                u_fi = np.linspace(0.0, 1.0, fi_n, dtype=np.float64)
                seg_gain[:fi_n] *= (0.5 * (1.0 - np.cos(np.pi * u_fi))).astype(np.float32)

        # Smooth 3-4 s raised-cosine fade-out whenever the next section drops this track
        next_active = (idx + 1 < len(SECTIONS)) and (
            SECTION_TRACK_PLAN[SECTIONS[idx + 1].name][track_name][0] > 0.0
        )
        if (idx + 1 < len(SECTIONS)) and not next_active:
            fade_sec = (
                PENULTIMATE_FADE_SEC
                if sec.name == "Climax / Wistful Overdrive"
                else BREAKDOWN_FADE_SEC
            )
            fo_n = min(seg_len // 2, int(round(fade_sec * SAMPLE_RATE)))
            if fo_n > 1:
                u_fo = np.linspace(0.0, 1.0, fo_n, dtype=np.float64)
                seg_gain[-fo_n:] *= (0.5 * (1.0 + np.cos(np.pi * u_fo))).astype(np.float32)

        gain_curve[s0:s1] = seg_gain

    # Soft final 1.2 s tail taper at the very end of the 210 s piece
    end_n = min(TOTAL_SAMPLES // 8, int(round(1.2 * SAMPLE_RATE)))
    if end_n > 1:
        u_end = np.linspace(0.0, 1.0, end_n, dtype=np.float64)
        gain_curve[-end_n:] *= (0.5 * (1.0 + np.cos(np.pi * u_end))).astype(np.float32)

    return (filtered * gain_curve[:, np.newaxis]).astype(np.float32)


def _apply_penultimate_reverb_glide(
    track_buf: np.ndarray,
    base_wet: float = 0.08,
    peak_wet: float = 0.52,
) -> np.ndarray:
    """Add a lingering stereo_reverb_swell across 179-192 s for a seamless outro glide."""
    wet_curve = np.full(TOTAL_SAMPLES, base_wet, dtype=np.float32)
    s0 = int(round(179.0 * SAMPLE_RATE))
    s1 = min(TOTAL_SAMPLES, int(round(192.0 * SAMPLE_RATE)))
    if s1 > s0:
        u = np.linspace(0.0, 1.0, s1 - s0, dtype=np.float64)
        arch = 0.5 * (1.0 - np.cos(2.0 * np.pi * u))
        wet_curve[s0:s1] = (base_wet + (peak_wet - base_wet) * arch).astype(np.float32)
    return stereo_reverb_swell(
        track_buf,
        wet_curve=wet_curve,
        feedback=0.89,
        damp=0.42,
        sample_rate=SAMPLE_RATE,
    )


def _apply_melody_knob_automations(track_buf: np.ndarray) -> np.ndarray:
    """Apply live-looper HPF arch, dual reverb swells (breakdown + 180-192 s glide), & glow."""
    out = track_buf.copy()

    hp_s0 = int(round(105.0 * SAMPLE_RATE))
    hp_s1 = min(TOTAL_SAMPLES, int(round(135.0 * SAMPLE_RATE)))
    hp_len = hp_s1 - hp_s0
    if hp_len > 0:
        u = np.linspace(0.0, 1.0, hp_len, dtype=np.float64)
        arch = 0.5 * (1.0 - np.cos(2.0 * np.pi * u))
        cutoff_curve = 90.0 * ((950.0 / 90.0) ** arch)
        swept = highpass_sweep(out[hp_s0:hp_s1], cutoff_curve, order=3, sample_rate=SAMPLE_RATE)
        xfade = min(hp_len // 4, int(0.080 * SAMPLE_RATE))
        blend = np.ones(hp_len, dtype=np.float32)
        if xfade > 1:
            ramp = np.linspace(0.0, 1.0, xfade, dtype=np.float32)
            blend[:xfade] = ramp
            blend[-xfade:] = ramp[::-1]
        out[hp_s0:hp_s1] = (
            out[hp_s0:hp_s1] * (1.0 - blend[:, np.newaxis])
            + swept * blend[:, np.newaxis]
        )

    # Reverb swell #1: Breakdown wash (120-145 s) + #2: Penultimate outro glide (180-192 s)
    wet_curve = np.full(TOTAL_SAMPLES, 0.22, dtype=np.float32)
    for w_start, w_end, delta in ((120.0, 145.0, 0.38), (180.0, 192.0, 0.36)):
        rv_s0 = int(round(w_start * SAMPLE_RATE))
        rv_s1 = min(TOTAL_SAMPLES, int(round(w_end * SAMPLE_RATE)))
        if rv_s1 > rv_s0:
            u_rv = np.linspace(0.0, 1.0, rv_s1 - rv_s0, dtype=np.float64)
            arch_rv = 0.5 * (1.0 - np.cos(2.0 * np.pi * u_rv))
            wet_curve[rv_s0:rv_s1] = np.maximum(
                wet_curve[rv_s0:rv_s1],
                (0.22 + delta * arch_rv).astype(np.float32),
            )
    out = stereo_reverb_swell(
        out,
        wet_curve=wet_curve,
        feedback=0.83,
        damp=0.46,
        sample_rate=SAMPLE_RATE,
    )

    dr_s0 = int(round(155.0 * SAMPLE_RATE))
    dr_s1 = min(TOTAL_SAMPLES, int(round(180.0 * SAMPLE_RATE)))
    dr_len = dr_s1 - dr_s0
    if dr_len > 0:
        u_dr = np.linspace(0.0, 1.0, dr_len, dtype=np.float64)
        arch_dr = 0.5 * (1.0 - np.cos(2.0 * np.pi * u_dr))
        drive_curve = (1.0 + 0.40 * arch_dr).astype(np.float32)
        out[dr_s0:dr_s1] = drive_ramp(out[dr_s0:dr_s1], drive_curve, sample_rate=SAMPLE_RATE)

    return out


# ---------------------------------------------------------------------------
# 1. Phase-Offset Thinned 4-Octave Risset Water-Droplet Pulse
# ---------------------------------------------------------------------------


def _render_risset_drums() -> np.ndarray:
    """Render calm 4-octave Risset water droplets breathing softly across recovery windows."""
    buf = make_stereo_buffer(TOTAL_SAMPLES)
    max_base_phi = phase_at(TOTAL_DURATION_SECONDS)

    cell: tuple[tuple[float, int, float, float], ...] = (
        (0.00, 0, 0.84, 0.00),
        (0.50, 2, 0.48, -0.22),
        (1.00, 1, 0.68, 0.16),
        (1.50, 2, 0.44, 0.24),
    )

    octave_profile: dict[int, tuple[int, float, float, float]] = {
        -1: (-12, 0.26, 0.016, 0.14),
        0: (0, 0.22, 0.015, 0.18),
        1: (12, 0.19, 0.014, 0.18),
        2: (12, 0.16, 0.016, 0.14),
    }

    voice_cache: dict[tuple[int, int], np.ndarray] = {}

    for oct_idx in RISSET_OCTAVE_INDICES:
        rate_mult = 2.0 ** oct_idx
        max_layer_beats = max_base_phi * rate_mult
        num_cells = int(math.ceil(max_layer_beats / 2.0)) + 1
        layer_pan = oct_idx * 0.11
        semi_off, dur_s, att_s, bright = octave_profile[oct_idx]
        tick_idx = 0

        for cell_idx in range(num_cells):
            cell_beat0 = cell_idx * 2.0
            for sub_off, slot, vel, pan_bias in cell:
                cur_tick = tick_idx
                tick_idx += 1

                layer_phi = cell_beat0 + sub_off
                base_phi = layer_phi / rate_mult
                t_hit = time_for_phase(base_phi)
                if t_hit >= TOTAL_DURATION_SECONDS:
                    continue

                _, u = cycle_progress(t_hit)
                w = risset_octave_weight(oct_idx, u)
                if w < 0.01:
                    continue

                gate = risset_layer_phase_gate(oct_idx, cur_tick, u)
                if gate <= 1e-4:
                    continue

                rec_scale = recovery_quiet_factor(t_hit, floor=0.45)
                bar_idx = int(base_phi // 4.0)
                root_name, triad = CHORD_TRIAD_SPECS[bar_idx % len(CHORD_TRIAD_SPECS)]
                midi_note = note_to_midi(root_name) + triad[slot] + semi_off
                cache_key = (oct_idx, midi_note)
                if cache_key not in voice_cache:
                    voice_cache[cache_key] = synth_water_droplet_voice(
                        freq=midi_to_freq(midi_note),
                        duration=dur_s,
                        attack_s=att_s,
                        brightness=bright,
                        cutoff_hz=RISSET_LPF_HZ,
                    )

                start_samp = int(round(t_hit * SAMPLE_RATE))
                pan = float(np.clip(layer_pan + pan_bias, -0.68, 0.68))
                mix_into(
                    buf,
                    voice_cache[cache_key],
                    start_samp,
                    gain=vel * w * gate * rec_scale * 0.52,
                    pan=pan,
                )

    soft_bus = lowpass_filter(buf, cutoff_hz=RISSET_LPF_HZ, order=4, sample_rate=SAMPLE_RATE)
    automated = _apply_section_automation(soft_bus, "risset_drums")
    return _apply_penultimate_reverb_glide(automated, base_wet=0.06, peak_wet=0.34)


# ---------------------------------------------------------------------------
# 2. Macro-Wave, Strictly Non-Overlapping 4-Voice G-Minor Percussion
# ---------------------------------------------------------------------------


def build_percussion_schedule() -> list[PercHit]:
    """Build deterministic, strictly non-overlapping macro-wave percussion hits."""
    rng = np.random.default_rng(PERC_KIT_SEED + 41)
    candidates: list[PercHit] = []

    # A) 4- or 8-tick gentle closed hi-hat entry and exit phrases locked to 1x phase
    for wave in MACRO_WAVES:
        entry_phi0 = math.ceil(phase_at(wave.start_sec) * 2.0) / 2.0
        entry_vels = hat_phrase_velocities(wave.entry_ticks, shape="fade_in")
        for idx, vel in enumerate(entry_vels):
            hit_phi = entry_phi0 + idx * 0.5
            t_hit = time_for_phase(hit_phi)
            if t_hit >= wave.end_sec - 1.5 or t_hit >= TOTAL_DURATION_SECONDS:
                break
            dur = PERC_VOICE_DURATIONS["hat_tick"]
            pan = -0.16 if (idx % 2 == 0) else 0.16
            candidates.append(
                PercHit(
                    t_start=t_hit,
                    t_end=t_hit + dur,
                    voice_id="hat_tick",
                    gain=vel * 0.62 * wave.peak_gain,
                    pan=pan,
                    wave_id=wave.wave_id,
                )
            )

        # Exit phrase: 4 or 8 clean descending hi-hat ticks tapering into quiet recovery
        exit_end_phi = math.floor(phase_at(wave.end_sec - 0.12) * 2.0) / 2.0
        exit_start_phi = exit_end_phi - (wave.exit_ticks - 1) * 0.5
        exit_vels = hat_phrase_velocities(wave.exit_ticks, shape="fade_out")
        for idx, vel in enumerate(exit_vels):
            hit_phi = exit_start_phi + idx * 0.5
            t_hit = time_for_phase(hit_phi)
            if t_hit < wave.start_sec + 2.0 or t_hit >= wave.end_sec:
                continue
            dur = PERC_VOICE_DURATIONS["hat_tick"]
            pan = 0.18 if (idx % 2 == 0) else -0.18
            candidates.append(
                PercHit(
                    t_start=t_hit,
                    t_end=t_hit + dur,
                    voice_id="hat_tick",
                    gain=vel * 0.60 * wave.peak_gain,
                    pan=pan,
                    wave_id=wave.wave_id,
                )
            )

    # B) Main macro-wave layered groove (toms+rim -> low kick -> gentle calm-down)
    for cycle_idx in range(TOTAL_CYCLES):
        cycle_phi0 = cycle_idx * CYCLE_BEATS
        for local_bar, bar_spec in enumerate(PERC_SYNCOPATED_BARS):
            if not bar_spec:
                continue
            bar_phi0 = cycle_phi0 + local_bar * 4.0
            t_bar0 = time_for_phase(bar_phi0)
            t_bar1 = time_for_phase(bar_phi0 + 4.0)
            if t_bar0 >= TOTAL_DURATION_SECONDS:
                break

            bar_samples = max(16, int(round((t_bar1 - t_bar0) * SAMPLE_RATE)))
            dt_16th = (t_bar1 - t_bar0) / 16.0
            steps_only = [ev[0] for ev in bar_spec]
            humanized = humanize_grid(
                steps_only,
                samples_per_bar=bar_samples,
                steps_per_bar=16,
                swing=0.55,
                jitter_ms=2.0,
                velocity_accents=PERC_VELOCITY_ACCENTS,
                seed=PERC_KIT_SEED + cycle_idx * 29 + local_bar,
                sample_rate=SAMPLE_RATE,
            )

            for (pos_in_bar, vel_mult), (step, voice_id, base_gain, prob, pan, min_stage) in zip(
                humanized, bar_spec
            ):
                # Thin out odd 16th subdivisions during faster cycle starts to prevent smear
                if dt_16th < 0.145 and (step % 2) == 1:
                    continue
                if prob < 1.0 and float(rng.random()) > prob:
                    continue

                beat_frac = 4.0 * (pos_in_bar / float(bar_samples))
                t_hit = time_for_phase(bar_phi0 + beat_frac)
                if t_hit >= TOTAL_DURATION_SECONDS:
                    continue

                wave, u_wave, env_gain = macro_wave_at(t_hit)
                if wave is None or env_gain <= 0.02:
                    continue

                # Reserve first ~18% and last ~18% of each wave exclusively for hat tick phrases
                if u_wave < 0.18 or u_wave > 0.82:
                    continue

                # Gradual wave layering: toms+rim first, then warm low kick at gentle peak
                if u_wave < 0.36:
                    allowed_stage = 1
                elif u_wave < 0.76:
                    allowed_stage = 2
                else:
                    allowed_stage = 1
                if min_stage > allowed_stage:
                    continue

                dur = PERC_VOICE_DURATIONS[voice_id]
                if t_hit + dur > wave.end_sec:
                    continue

                candidates.append(
                    PercHit(
                        t_start=t_hit,
                        t_end=t_hit + dur,
                        voice_id=voice_id,
                        gain=base_gain * vel_mult * env_gain,
                        pan=pan,
                        wave_id=wave.wave_id,
                    )
                )

    # C) Strict non-overlapping serialization: every hit's tail finishes + 8 ms cushion
    #    before the next hit enters (prioritizing hat_tick transition phrases on ties).
    candidates.sort(key=lambda h: (h.t_start, 0 if h.voice_id == "hat_tick" else 1))
    scheduled: list[PercHit] = []
    last_end_t = -1.0
    clearance_s = 0.008

    for hit in candidates:
        if hit.t_start >= last_end_t + clearance_s:
            scheduled.append(hit)
            last_end_t = hit.t_end

    return scheduled


def _render_bass_drum() -> np.ndarray:
    """Render gentle, strictly non-overlapping 4-voice macro-wave percussion."""
    buf = make_stereo_buffer(TOTAL_SAMPLES)
    voices: dict[str, np.ndarray] = {
        "kick_lo": synth_soft_low_kick(body_hz=72.0, duration=0.26, attack_s=0.010),
        "kick_hi": synth_soft_low_kick(body_hz=78.0, duration=0.22, attack_s=0.010),
        "tom_g2": synth_tuned_hand_tom(
            body_hz=TOM_TUNING_HZ["G2"], duration=0.135, seed=PERC_KIT_SEED
        ),
        "tom_d3": synth_tuned_hand_tom(
            body_hz=TOM_TUNING_HZ["D3"], duration=0.125, seed=PERC_KIT_SEED + 7
        ),
        "tom_f3": synth_tuned_hand_tom(
            body_hz=TOM_TUNING_HZ["F3"], duration=0.118, seed=PERC_KIT_SEED + 13
        ),
        "rim_lo": synth_muted_rim_clave(pitch_hz=1020.0, duration=0.044, seed=7501),
        "rim_hi": synth_muted_rim_clave(pitch_hz=1280.0, duration=0.040, seed=7517),
        "hat_soft": synth_gentle_closed_hat(duration=0.044, velocity=0.90, seed=7301),
        "hat_tick": synth_gentle_closed_hat(duration=0.042, velocity=1.00, seed=7319),
    }

    for hit in build_percussion_schedule():
        mix_into(
            buf,
            voices[hit.voice_id],
            int(round(hit.t_start * SAMPLE_RATE)),
            gain=hit.gain,
            pan=hit.pan,
        )

    glued = soft_clip(buf, drive=1.10)
    return _apply_section_automation(glued, "bass_drum")


# ---------------------------------------------------------------------------
# 3. Phase-Locked Breathing Bass (1x Descending Stream, < 240 Hz)
# ---------------------------------------------------------------------------


def _render_synth_bass() -> np.ndarray:
    """Render warm 1x phase-locked breathing G2->D2->F2->C2 bass pulses (<240 Hz)."""
    buf = make_stereo_buffer(TOTAL_SAMPLES)
    max_phi = phase_at(TOTAL_DURATION_SECONDS)
    num_bars = int(math.ceil(max_phi / 4.0))
    active_sections = (
        "Bass & Glitch Lock",
        "Melodic Convergence - Drop 1",
        "Climax / Wistful Overdrive",
    )

    bass_cache: dict[tuple[str, int], np.ndarray] = {}

    for bar_idx in range(num_bars):
        bar_phi0 = bar_idx * 4.0
        t_bar = time_for_phase(bar_phi0)
        if t_bar >= 180.8 or t_bar >= TOTAL_DURATION_SECONDS:
            break
        sec_name = section_at_time(t_bar).name
        if sec_name not in active_sections:
            continue

        note_name = BASS_PROGRESSION[bar_idx % len(BASS_PROGRESSION)]
        in_rec = _in_recovery_window(t_bar)
        # Spacious single breathing pulse per bar (softer faint echo in recovery windows)
        if in_rec:
            pulses = ((0.0, 1.35, 0.44),)
        elif sec_name == "Bass & Glitch Lock":
            pulses = ((0.0, 1.85, 0.90),)
        else:
            pulses = ((0.0, 1.95, 0.94),)

        for off_b, span_b, gain in pulses:
            t0 = time_for_phase(bar_phi0 + off_b)
            t1 = time_for_phase(bar_phi0 + off_b + span_b)
            if t0 >= 181.2 or t0 >= TOTAL_DURATION_SECONDS:
                continue
            dur = max(0.28, t1 - t0)
            dur_bucket = int(round(dur * 25))
            key = (note_name, dur_bucket)
            if key not in bass_cache:
                bass_cache[key] = synth_phase_breathing_bass(
                    freq=freq_of(note_name),
                    duration=dur_bucket / 25.0,
                    cutoff_hz=BASS_LPF_HZ,
                )
            mix_into(buf, bass_cache[key], int(round(t0 * SAMPLE_RATE)), gain=gain, pan=0.0)

    automated = _apply_section_automation(buf, "synth_bass")
    return lowpass_filter(automated, cutoff_hz=235.0, order=4, sample_rate=SAMPLE_RATE)


# ---------------------------------------------------------------------------
# 4. Ultra-Spacious 1x Descending Phase Lead (2-3 Note G-Minor/Dorian Phrases)
# ---------------------------------------------------------------------------


def _render_lead_synth() -> np.ndarray:
    """Render sparse 2-3 note G-minor/Dorian lead phrases locked to 1x phase beats."""
    buf = make_stereo_buffer(TOTAL_SAMPLES)
    max_phi = phase_at(TOTAL_DURATION_SECONDS)
    num_phrases = int(math.ceil(max_phi / 16.0))

    for phrase_idx in range(num_phrases):
        p_phi0 = phrase_idx * 16.0
        t_phrase = time_for_phase(p_phi0)
        if t_phrase >= TOTAL_DURATION_SECONDS:
            break
        sec_name = section_at_time(t_phrase).name
        if sec_name in ("Awakening Pulse", "Bass & Glitch Lock"):
            continue

        # Leave every alternate phrase completely open for abundant melodic negative space
        if sec_name in ("Melodic Convergence - Drop 1", "Climax / Wistful Overdrive"):
            if phrase_idx % 2 == 1:
                continue
            motif = LEAD_CALL_A if (phrase_idx // 2) % 2 == 0 else LEAD_CALL_B
        elif sec_name == "Half-Time Glitch Breakdown":
            if phrase_idx % 2 == 0:
                continue
            motif = LEAD_CALL_BREAKDOWN
        else:
            if phrase_idx % 2 == 1:
                continue
            motif = LEAD_CALL_OUTRO

        for off, note_name, beat_len, slide_from in motif:
            t0 = time_for_phase(p_phi0 + off)
            t1 = time_for_phase(p_phi0 + off + beat_len)
            if t0 >= TOTAL_DURATION_SECONDS or _in_recovery_window(t0):
                continue

            dur = max(0.32, t1 - t0)
            f0 = freq_of(note_name)
            sf = freq_of(slide_from) if slide_from is not None else None
            voice = synth_wistful_lead(
                f0,
                duration=dur,
                slide_from_freq=sf,
                vibrato_hz=4.0,
                vibrato_depth=0.0038,
                cutoff_hz=1500.0,
            )
            mix_into(buf, voice, int(round(t0 * SAMPLE_RATE)), gain=0.78, pan=-0.06)

    delayed = effect_dotted_delay(
        buf,
        bpm=82.0,
        mix=0.18,
        feedback=0.24,
        cutoff_hz=1850.0,
        sample_rate=SAMPLE_RATE,
    )
    automated = _apply_section_automation(delayed, "lead_synth")
    return _apply_melody_knob_automations(automated)


# ---------------------------------------------------------------------------
# 5. Ultra-Sparse 2x Descending Phase Raindrop Plucks (n % 3 & n // 3)
# ---------------------------------------------------------------------------


def _render_pluck_counter() -> np.ndarray:
    """Render ultra-sparse mod-3/div-3 raindrop plucks on 2x descending phase beats."""
    buf = make_stereo_buffer(TOTAL_SAMPLES)
    max_phi = phase_at(TOTAL_DURATION_SECONDS)
    events = generate_raindrop_events(max_phi_beats=max_phi)

    bell_cache: dict[tuple[int, int], np.ndarray] = {}
    for ev_idx, ev in enumerate(events):
        t0 = time_for_phase(ev.phi_beats)
        if t0 >= TOTAL_DURATION_SECONDS or t0 < 12.0:
            continue

        # During quiet recovery windows, leave only occasional whisper-soft bell echoes
        gain_mult = 1.0
        if _in_recovery_window(t0):
            if ev_idx % 2 == 1:
                continue
            gain_mult = 0.52

        t1 = time_for_phase(ev.phi_beats + ev.span_beats)
        dur = max(0.28, min(1.35, t1 - t0))
        dur_bucket = int(round(dur * 20))
        key = (ev.midi_note, dur_bucket)
        if key not in bell_cache:
            bell_cache[key] = synth_raindrop_bell(
                freq=ev.freq_hz,
                duration=dur_bucket / 20.0,
                attack_s=0.015,
            )
        mix_into(
            buf,
            bell_cache[key],
            int(round(t0 * SAMPLE_RATE)),
            gain=ev.velocity * gain_mult,
            pan=ev.pan,
        )

    delayed = effect_dotted_delay(
        buf,
        bpm=82.0,
        mix=0.22,
        feedback=0.26,
        cutoff_hz=1950.0,
        sample_rate=SAMPLE_RATE,
    )
    automated = _apply_section_automation(delayed, "pluck_counter")
    return _apply_melody_knob_automations(automated)


# ---------------------------------------------------------------------------
# 6. Spacious 0.5x Descending Phase Harmonic Swells & Broken-Chord Pulses
# ---------------------------------------------------------------------------


def _render_harmony_pad() -> np.ndarray:
    """Render sparse 0.5x phase-pulsed Gm7->Dm7->Fmaj7->Cadd9 swells with wide open air."""
    buf = make_stereo_buffer(TOTAL_SAMPLES)
    max_phi = phase_at(TOTAL_DURATION_SECONDS)
    num_bars = int(math.ceil(max_phi / 4.0))

    swell_cache: dict[tuple[str, int, bool], np.ndarray] = {}
    for bar_idx in range(num_bars):
        # Rest every 3rd bar so harmonic pads leave abundant uncrowded air across the timeline
        if bar_idx % 3 == 2:
            continue

        base_phi0 = bar_idx * 4.0
        t0 = time_for_phase(base_phi0)
        # Concise 1.45-beat bloom leaves >63% of even active bars as open breathing air
        t1 = time_for_phase(base_phi0 + 1.45)
        if t0 >= TOTAL_DURATION_SECONDS:
            break

        is_broken = (bar_idx % 2) == 1
        chord_name, note_names = CHORD_PROGRESSION[bar_idx % len(CHORD_PROGRESSION)]
        active_notes = note_names[1:] if is_broken else note_names

        dur = max(0.50, t1 - t0)
        dur_bucket = int(round(dur * 20))
        key = (chord_name, dur_bucket, is_broken)

        if key not in swell_cache:
            if is_broken:
                f_start, f_end = (940.0, 420.0)
                stagger_s = (dur_bucket / 20.0) * 0.055
            else:
                f_start, f_end = (420.0, 1080.0)
                stagger_s = 0.0
            swell_cache[key] = synth_phase_chord_swell(
                [freq_of(n) for n in active_notes],
                duration=dur_bucket / 20.0,
                start_cutoff_hz=f_start,
                end_cutoff_hz=f_end,
                broken_stagger_s=stagger_s,
            )

        rec_scale = recovery_quiet_factor(t0, floor=0.35)
        gain = (0.72 if is_broken else 0.88) * rec_scale
        mix_into(buf, swell_cache[key], int(round(t0 * SAMPLE_RATE)), gain=gain)

    automated = _apply_section_automation(buf, "harmony_pad")
    return _apply_penultimate_reverb_glide(automated, base_wet=0.06, peak_wet=0.44)


# ---------------------------------------------------------------------------
# Gentle Sidechain, Master Bus, OGG Export, & Arrangement Map
# ---------------------------------------------------------------------------


def compute_sidechain_envelope(
    kick_track: np.ndarray,
    duck_depth: float = 0.06,
    release_ms: float = 150.0,
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    """Generate a subtle gain envelope from soft percussion transients on bass_drum."""
    n = kick_track.shape[0]
    if n == 0:
        return np.ones(0, dtype=np.float32)

    mono = 0.5 * (kick_track[:, 0] + kick_track[:, 1])
    sub = lowpass_filter(mono, 140.0, order=4, sample_rate=sample_rate)

    block_size = max(1, int(0.002 * sample_rate))
    num_blocks = n // block_size
    if num_blocks == 0:
        return np.ones(n, dtype=np.float32)

    peaks = np.abs(sub[: num_blocks * block_size]).reshape(num_blocks, block_size).max(axis=1)
    max_lvl = float(peaks.max())
    if max_lvl < 1e-4:
        return np.ones(n, dtype=np.float32)

    threshold = max_lvl * 0.25
    min_gap = max(1, int(0.090 * sample_rate / block_size))
    onsets: list[int] = []
    last_blk = -min_gap
    for blk in np.flatnonzero(peaks >= threshold):
        blk_i = int(blk)
        if blk_i - last_blk >= min_gap:
            onsets.append(blk_i * block_size)
            last_blk = blk_i

    env = np.ones(n, dtype=np.float32)
    attack_len = max(1, int(0.005 * sample_rate))
    release_len = max(1, int((release_ms / 1000.0) * sample_rate))
    depth = float(np.clip(duck_depth, 0.0, 0.95))

    attack_curve = np.linspace(1.0, 1.0 - depth, attack_len, dtype=np.float32)
    t_rel = np.linspace(0.0, 1.0, release_len, dtype=np.float32)
    release_curve = (1.0 - depth * np.exp(-3.6 * t_rel)).astype(np.float32)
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
    """Sum all 6 tracks with headroom, gentle glue compression, soft-clip, & -1 dBFS norm."""
    mix = make_stereo_buffer(TOTAL_SAMPLES)
    for name in TRACK_NAMES:
        mix += tracks[name] * np.float32(TRACK_MIX_GAINS[name])

    headroom = mix * np.float32(0.55)

    block = 1024
    num_blocks = max(1, headroom.shape[0] // block)
    trimmed = headroom[: num_blocks * block].reshape(num_blocks, block, 2)
    rms = np.sqrt(np.mean(trimmed * trimmed, axis=(1, 2)) + 1e-9)
    threshold = 0.28
    ratio = 1.8
    comp_gain = np.where(
        rms > threshold,
        (threshold + (rms - threshold) / ratio) / rms,
        1.0,
    ).astype(np.float32)
    gain_curve = np.repeat(comp_gain, block)
    if gain_curve.shape[0] < headroom.shape[0]:
        pad = headroom.shape[0] - gain_curve.shape[0]
        gain_curve = np.concatenate((gain_curve, np.full(pad, comp_gain[-1], dtype=np.float32)))

    glued = soft_clip(headroom * gain_curve[:, np.newaxis], drive=1.12)
    target_peak = 10.0 ** (target_dbfs / 20.0)
    peak = float(np.max(np.abs(glued)))
    norm_scale = target_peak / peak if peak > 1e-9 else 1.0
    return (glued * np.float32(norm_scale)).astype(np.float32), norm_scale


def _active_knobs_for_span(start_sec: float, end_sec: float) -> list[str]:
    """Return human-readable knob-turn labels overlapping [start_sec, end_sec]."""
    labels: list[str] = []
    for k in KNOB_AUTOMATIONS:
        if k.start_sec < end_sec and k.end_sec > start_sec:
            t_range = f"{format_timestamp(k.start_sec)}-{format_timestamp(k.end_sec)}"
            labels.append(f"{k.name} ({t_range})")
    return labels


def build_arrangement_map() -> dict:
    """Build time-, cycle-, section-, and knob-indexed arrangement_map.json."""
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
            if t_name == "bass_drum" and macro_wave_at(t_mid)[0] is None:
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
        "audio_file": MASTER_OGG_PATH.name,
        "unit_label": "CYCLE",
        "bpm_display": f"{int(BPM_HIGH)}->{int(BPM_LOW)} BPM (Phase-Locked Risset)",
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
        f"  BIRD BATH RENDER COMPLETE  |  "
        f"{int(BPM_HIGH)}->{int(BPM_LOW)} BPM Phase-Locked Risset "
        f"({T_CYCLE:.2f}s / {int(CYCLE_BEATS)}-beat cycle)  |  "
        f"G Minor / Dorian  |  {arrangement_map['duration_formatted']}"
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
        active_str = ", ".join(active_set)
        print(
            f"  {time_span:<13} {cyc_span:<8} {sec['name']:<30} {active_str}{knob_suffix}"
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
    """Render the full 3:30 spacious macro-wave decelerating Risset Bird Bath track + map."""
    output_dir.mkdir(parents=True, exist_ok=True)

    if not quiet:
        print(
            f"Rendering {TRACK_TITLE} ({TOTAL_DURATION_SECONDS:.0f}s, "
            f"{TOTAL_CYCLES} Risset cycles @ {BPM_HIGH:.0f}->{BPM_LOW:.0f} BPM)..."
        )
        print("  [1/6] Phase-thinned 4-octave Risset water droplets (risset_drums)...")
    risset_drums = _render_risset_drums()

    if not quiet:
        print("  [2/6] Non-overlapping macro-wave 4-voice percussion (bass_drum)...")
    bass_drum = _render_bass_drum()

    if not quiet:
        print("  [3/6] 1x phase-locked breathing G2->D2->F2->C2 bass <240 Hz (synth_bass)...")
    synth_bass = _render_synth_bass()

    if not quiet:
        print("  [4/6] Sparse 2-3 note 1x G-minor/Dorian lead (lead_synth)...")
    lead_synth = _render_lead_synth()

    if not quiet:
        print("  [5/6] Ultra-sparse 2x mod-3/div-3 raindrop plucks (pluck_counter)...")
    pluck_counter = _render_pluck_counter()

    if not quiet:
        print("  [6/6] Spacious 0.5x phase-pulsed chord swells (harmony_pad)...")
    harmony_pad = _render_harmony_pad()

    if not quiet:
        print("Applying subtle pad breathing around gentle percussion...")
    sc_pad = compute_sidechain_envelope(bass_drum, duck_depth=0.06, release_ms=150.0)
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
        print("Mixing master bus (gentle glue + -1.0 dBFS normalization)...")
    master_audio, norm_scale = apply_master_bus(tracks, target_dbfs=-1.0)

    master_path = output_dir / MASTER_OGG_PATH.name
    map_path = output_dir / ARRANGEMENT_MAP_PATH.name
    write_ogg(master_path, master_audio, sample_rate=SAMPLE_RATE)
    if not quiet:
        print(f"Wrote master OGG: {master_path}")

    if export_stems:
        stem_scale = np.float32(0.55 * norm_scale)
        for t_name in TRACK_NAMES:
            stem_path = output_dir / f"stem_{t_name}.ogg"
            stem_audio = (
                tracks[t_name] * np.float32(TRACK_MIX_GAINS[t_name]) * stem_scale
            )
            if float(np.max(np.abs(stem_audio))) > 0.98:
                stem_audio = soft_clip(stem_audio, drive=1.1) * np.float32(0.95)
            write_ogg(stem_path, stem_audio, sample_rate=SAMPLE_RATE)
            if not quiet:
                print(f"Wrote stem OGG:   {stem_path}")

        bass_stem_path = output_dir / "stem_bass.ogg"
        bass_stem = tracks["synth_bass"] * np.float32(TRACK_MIX_GAINS["synth_bass"]) * stem_scale
        if float(np.max(np.abs(bass_stem))) > 0.98:
            bass_stem = soft_clip(bass_stem, drive=1.1) * np.float32(0.95)
        write_ogg(bass_stem_path, bass_stem, sample_rate=SAMPLE_RATE)
        if not quiet:
            print(f"Wrote stem OGG:   {bass_stem_path}")

    arrangement_map = build_arrangement_map()
    with map_path.open("w", encoding="utf-8") as fh:
        json.dump(arrangement_map, fh, indent=2)
    if not quiet:
        print(f"Wrote timeline:   {map_path}")
        print_summary_table(arrangement_map)

    return arrangement_map


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Render the 3:30 Bird Bath phase-locked decelerating Risset track."
    )
    parser.add_argument(
        "--stems",
        action="store_true",
        help="Also export individual stem OGGs including output/bird_bath/stem_bass.ogg.",
    )
    return parser.parse_args()


def main() -> None:
    """CLI entrypoint when running tracks/bird_bath/song.py directly."""
    args = _parse_args()
    render_track(output_dir=OUTPUT_DIR, export_stems=args.stems, quiet=False)


if __name__ == "__main__":
    main()
