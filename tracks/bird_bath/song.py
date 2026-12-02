# SPDX-License-Identifier: CC-BY-SA-4.0
# Copyright 2026 Dustin Massop
"""Bird Bath: 3:30 calm, spacious decelerating Risset with Fold4Wrap5 structural math."""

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
    synth_warm_minor_pad,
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
    LEAD_CALM_A,
    LEAD_CALM_B,
    LEAD_CALM_BREAKDOWN,
    LEAD_CALM_OUTRO,
    PERC_HAT_CASCADE_GAIN,
    PERC_KIT_SEED,
    PERC_PHRASE_ACTIVE_S,
    PERC_PHRASE_PERIOD_S,
    RISSET_LPF_HZ,
    generate_cascade_phrase_hits,
    generate_raindrop_events,
    generate_stream_b_bridge_hits,
    risset_layer_phase_gate,
    synth_mild_hand_drum,
    synth_raindrop_bell,
    synth_soft_brushed_hat,
    synth_soft_low_kick,
    synth_water_droplet_voice,
    synth_whole_note_bass,
    synth_woody_click,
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


# Exact 3 min 30 sec (210 s) calm, spacious decelerating arrangement arc
SECTIONS: tuple[SectionSpec, ...] = (
    SectionSpec(
        "Awakening Pulse",
        0.0,
        30.0,
        "Warm Gm7/Dm7/Fmaj7/Cadd9 pad + thinned Risset water droplets; sparse raindrop teaser",
    ),
    SectionSpec(
        "Bass & Glitch Lock",
        30.0,
        60.0,
        "Sustained 1n G2->D2->F2->C2 bass (<240 Hz), 1x warm hand-drum/brushed hat & raindrops",
    ),
    SectionSpec(
        "Melodic Convergence - Drop 1",
        60.0,
        105.0,
        "Spacious wistful lead + mod-3/div-3 raindrop ripples over thinned Risset & 1n bass",
    ),
    SectionSpec(
        "Half-Time Glitch Breakdown",
        105.0,
        135.0,
        "Bass & perc drop; floating lead/raindrops through gentle HPF arch & reverb swell",
    ),
    SectionSpec(
        "Climax / Wistful Overdrive",
        135.0,
        185.0,
        "Lush 6-layer calm bloom with phase-gated Risset droplets & subtle warm tape glow",
    ),
    SectionSpec(
        "Deconstruction Outro",
        185.0,
        210.0,
        "Strip bass & perc; soft raindrop echoes and slowing droplets fade into LP close",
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
        "Wet 22% -> 62% -> 22%",
    ),
    KnobAutomationSpec(
        "Warm Tape Glow",
        155.0,
        180.0,
        "lead_synth, pluck_counter",
        "Drive 1.0x -> 1.45x -> 1.0x (auto-gain)",
    ),
    KnobAutomationSpec(
        "LPF Close",
        185.0,
        210.0,
        "risset_drums, lead_synth, harmony_pad",
        "2.8k -> 260 Hz / 1.8k -> 240 Hz",
    ),
)

# Per-section gain envelopes (gain_start, gain_end, lp_sweep) for all 6 tracks
SECTION_TRACK_PLAN: dict[str, dict[str, tuple[float, float, Optional[tuple[float, float]]]]] = {
    "Awakening Pulse": {
        "risset_drums": (0.55, 0.85, (1200.0, 3000.0)),
        "bass_drum": (0.0, 0.0, None),
        "synth_bass": (0.0, 0.0, None),
        "lead_synth": (0.0, 0.0, None),
        "pluck_counter": (0.14, 0.60, (1000.0, 2400.0)),
        "harmony_pad": (0.48, 0.88, (420.0, 1000.0)),
    },
    "Bass & Glitch Lock": {
        "risset_drums": (0.82, 0.92, None),
        "bass_drum": (0.85, 0.95, None),
        "synth_bass": (0.88, 1.00, (175.0, 230.0)),
        "lead_synth": (0.0, 0.0, None),
        "pluck_counter": (0.68, 0.82, None),
        "harmony_pad": (0.78, 0.88, None),
    },
    "Melodic Convergence - Drop 1": {
        "risset_drums": (0.88, 0.94, None),
        "bass_drum": (0.92, 0.98, None),
        "synth_bass": (0.98, 1.02, None),
        "lead_synth": (0.84, 0.94, None),
        "pluck_counter": (0.76, 0.86, None),
        "harmony_pad": (0.82, 0.92, None),
    },
    "Half-Time Glitch Breakdown": {
        "risset_drums": (0.78, 0.88, None),
        "bass_drum": (0.0, 0.0, None),
        "synth_bass": (0.0, 0.0, None),
        "lead_synth": (0.86, 0.94, None),
        "pluck_counter": (0.82, 0.92, None),
        "harmony_pad": (0.90, 1.00, (520.0, 1200.0)),
    },
    "Climax / Wistful Overdrive": {
        "risset_drums": (0.92, 0.98, None),
        "bass_drum": (0.94, 1.00, None),
        "synth_bass": (1.00, 1.04, None),
        "lead_synth": (0.90, 0.96, None),
        "pluck_counter": (0.84, 0.92, None),
        "harmony_pad": (0.88, 0.96, (580.0, 1300.0)),
    },
    "Deconstruction Outro": {
        "risset_drums": (0.84, 0.12, (2800.0, 260.0)),
        "bass_drum": (0.0, 0.0, None),
        "synth_bass": (0.0, 0.0, None),
        "lead_synth": (0.80, 0.05, (1800.0, 240.0)),
        "pluck_counter": (0.68, 0.04, (2000.0, 320.0)),
        "harmony_pad": (0.82, 0.0, (980.0, 240.0)),
    },
}

# Calm, spacious balance: warm 1n bass anchor & harmony pad ground the stereo field;
# brief 1x-locked punctuation bursts (bass_drum) land warmly (~-27..-24 dBFS RMS);
# phase-thinned droplets, raindrops & lead float gently on top.
TRACK_MIX_GAINS: dict[str, float] = {
    "risset_drums": 1.28,
    "bass_drum": 0.72,
    "synth_bass": 0.92,
    "lead_synth": 0.64,
    "pluck_counter": 1.35,
    "harmony_pad": 1.45,
}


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
        edge = min(seg.shape[0] // 4, int(0.008 * SAMPLE_RATE))
        if edge > 1:
            fade = np.linspace(0.0, 1.0, edge, dtype=np.float32)[:, np.newaxis]
            seg[:edge] *= fade
            seg[-edge:] *= fade[::-1]
        out[s0:s1] += seg
    return out


def _apply_melody_knob_automations(track_buf: np.ndarray) -> np.ndarray:
    """Apply calm live-looper knob automations (HPF arch, reverb swell, gentle glow)."""
    out = track_buf.copy()

    # 1) Gentle High-Pass Filter Sweep during Breakdown (1:45 - 2:15): 90 -> 950 -> 90 Hz
    hp_s0 = int(round(105.0 * SAMPLE_RATE))
    hp_s1 = min(TOTAL_SAMPLES, int(round(135.0 * SAMPLE_RATE)))
    hp_len = hp_s1 - hp_s0
    if hp_len > 0:
        u = np.linspace(0.0, 1.0, hp_len, dtype=np.float64)
        arch = 0.5 * (1.0 - np.cos(2.0 * np.pi * u))
        cutoff_curve = 90.0 * ((950.0 / 90.0) ** arch)
        swept = highpass_sweep(out[hp_s0:hp_s1], cutoff_curve, order=3, sample_rate=SAMPLE_RATE)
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

    # 2) Lush Stereo Reverb Tail Swell (2:00 - 2:25): Wet 22% -> 62% -> 22%
    wet_curve = np.full(TOTAL_SAMPLES, 0.22, dtype=np.float32)
    rv_s0 = int(round(120.0 * SAMPLE_RATE))
    rv_s1 = min(TOTAL_SAMPLES, int(round(145.0 * SAMPLE_RATE)))
    if rv_s1 > rv_s0:
        u_rv = np.linspace(0.0, 1.0, rv_s1 - rv_s0, dtype=np.float64)
        arch_rv = 0.5 * (1.0 - np.cos(2.0 * np.pi * u_rv))
        wet_curve[rv_s0:rv_s1] = (0.22 + 0.40 * arch_rv).astype(np.float32)
    out = stereo_reverb_swell(
        out,
        wet_curve=wet_curve,
        feedback=0.82,
        damp=0.48,
        sample_rate=SAMPLE_RATE,
    )

    # 3) Subtle Warm Tape Glow during Climax Peak (2:35 - 3:00): 1.0x -> 1.45x -> 1.0x
    dr_s0 = int(round(155.0 * SAMPLE_RATE))
    dr_s1 = min(TOTAL_SAMPLES, int(round(180.0 * SAMPLE_RATE)))
    dr_len = dr_s1 - dr_s0
    if dr_len > 0:
        u_dr = np.linspace(0.0, 1.0, dr_len, dtype=np.float64)
        arch_dr = 0.5 * (1.0 - np.cos(2.0 * np.pi * u_dr))
        drive_curve = (1.0 + 0.45 * arch_dr).astype(np.float32)
        out[dr_s0:dr_s1] = drive_ramp(out[dr_s0:dr_s1], drive_curve, sample_rate=SAMPLE_RATE)

    return out


# ---------------------------------------------------------------------------
# 1. Phase-Offset Thinned 4-Octave Risset Water-Droplet / Bell Pulse
# ---------------------------------------------------------------------------


def _render_risset_drums() -> np.ndarray:
    """Render calm 4-octave Risset water droplets with phase-shifted gating on 2x/4x."""
    buf = make_stereo_buffer(TOTAL_SAMPLES)
    max_base_phi = phase_at(TOTAL_DURATION_SECONDS)

    # Sparse 4-hit water-droplet cell per 2 beats: (sub_beat, interval_slot, vel, pan_bias)
    cell: tuple[tuple[float, int, float, float], ...] = (
        (0.00, 0, 0.86, 0.00),
        (0.50, 2, 0.52, -0.22),
        (1.00, 1, 0.72, 0.16),
        (1.50, 2, 0.48, 0.24),
    )

    # Octave base offset & gentle 12-18 ms attack ramp per Risset stream
    octave_profile: dict[int, tuple[int, float, float, float]] = {
        -1: (-12, 0.28, 0.016, 0.14),  # 0.5x warm low droplet
        0: (0, 0.24, 0.015, 0.18),     # 1x center water bell
        1: (12, 0.20, 0.014, 0.20),    # 2x mid-upper ripple
        2: (12, 0.17, 0.016, 0.16),    # 4x soft upper shimmer (kept smooth, never shrill)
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
                    gain=vel * w * gate * 0.56,
                    pan=pan,
                )

    # Strict bus rolloff below ~3.2 kHz so harsh highs never accumulate
    soft_bus = lowpass_filter(buf, cutoff_hz=RISSET_LPF_HZ, order=4, sample_rate=SAMPLE_RATE)
    return _apply_section_automation(soft_bus, "risset_drums")


# ---------------------------------------------------------------------------
# 2. Dual-Phase Risset Percussion: Stream A (~6s Cascade) + Stream B Bridge
# ---------------------------------------------------------------------------


def _render_bass_drum() -> np.ndarray:
    """Render Stream A (~6s hat->hand->kick cascade) & Stream B (~1.8s click/hat bridge)."""
    buf = make_stereo_buffer(TOTAL_SAMPLES)
    active_sections = (
        "Bass & Glitch Lock",
        "Melodic Convergence - Drop 1",
        "Climax / Wistful Overdrive",
    )

    tom_cache: dict[int, np.ndarray] = {}
    kick_cache: dict[int, np.ndarray] = {}
    hat_acc = synth_soft_brushed_hat(duration=0.070, velocity=0.95, is_accent=True, seed=7301)
    hat_soft = synth_soft_brushed_hat(duration=0.062, velocity=0.72, is_accent=False, seed=7319)

    # Stream B delicate bridge voices (woody micro-click, muted rim tick, airy closed hat)
    bridge_voices: dict[str, np.ndarray] = {
        "wood_click": synth_woody_click(style="click", pitch_hz=780.0, duration=0.048, seed=7501),
        "rim_tick": synth_woody_click(style="rim", pitch_hz=1120.0, duration=0.044, seed=7517),
        "airy_hat": synth_soft_brushed_hat(
            duration=0.046, velocity=0.68, is_accent=False, seed=7341
        ),
    }

    # Anchor each ~9.0s phrase cleanly to the nearest primary 1x Risset beat
    t_cursor = 30.0
    phrase_idx = 0
    while t_cursor + PERC_PHRASE_ACTIVE_S < TOTAL_DURATION_SECONDS:
        phi_anchor = math.ceil(phase_at(t_cursor))
        t_start = time_for_phase(float(phi_anchor))
        t_end = t_start + PERC_PHRASE_ACTIVE_S
        if t_end >= TOTAL_DURATION_SECONDS:
            break

        sec_start = section_at_time(t_start).name
        sec_end = section_at_time(t_end).name
        if sec_start in active_sections and sec_end in active_sections:
            phrase_hits = generate_cascade_phrase_hits(
                phrase_idx=phrase_idx, active_s=PERC_PHRASE_ACTIVE_S
            )
            for hit_i, hit in enumerate(phrase_hits):
                t_hit = t_start + hit.offset_s
                if t_hit >= TOTAL_DURATION_SECONDS:
                    continue
                # Strict Stream A single-stream phase lock: exact shared start_samp
                start_samp = int(round(t_hit * SAMPLE_RATE))

                if hit.w_hat > 1e-4:
                    hat_smp = hat_acc if hit_i % 2 == 0 else hat_soft
                    mix_into(
                        buf,
                        hat_smp,
                        start_samp,
                        gain=PERC_HAT_CASCADE_GAIN * hit.w_hat,
                        pan=hit.pan_hat,
                    )

                if hit.w_hand > 1e-4:
                    t_key = int(round(hit.hand_hz))
                    if t_key not in tom_cache:
                        tom_cache[t_key] = synth_mild_hand_drum(
                            body_hz=hit.hand_hz,
                            duration=0.30,
                            attack_s=0.011,
                            cutoff_hz=920.0,
                            seed=PERC_KIT_SEED + t_key % 31,
                        )
                    mix_into(
                        buf,
                        tom_cache[t_key],
                        start_samp,
                        gain=0.74 * hit.w_hand,
                        pan=hit.pan_hand,
                    )

                if hit.w_kick > 1e-4:
                    k_key = int(round(hit.kick_hz))
                    if k_key not in kick_cache:
                        kick_cache[k_key] = synth_soft_low_kick(
                            body_hz=hit.kick_hz,
                            duration=0.40,
                            attack_s=0.010,
                            cutoff_hz=260.0,
                        )
                    mix_into(
                        buf,
                        kick_cache[k_key],
                        start_samp,
                        gain=0.92 * hit.w_kick,
                        pan=0.0,
                    )

            # Stream B phase-separated bridge inside the ~3.0s gap (~0.6s lead/trail silence,
            # skipped completely on every 3rd gap and outside active sections)
            t_next = time_for_phase(float(math.ceil(phase_at(t_start + PERC_PHRASE_PERIOD_S))))
            gap_end = min(t_next, TOTAL_DURATION_SECONDS)
            if (
                gap_end - t_end >= 2.2
                and section_at_time(t_end + 0.6).name in active_sections
                and section_at_time(gap_end - 0.6).name in active_sections
            ):
                bridge_hits = generate_stream_b_bridge_hits(
                    gap_start_s=t_end,
                    gap_end_s=gap_end,
                    phase_at_fn=phase_at,
                    time_for_phase_fn=time_for_phase,
                    phrase_idx=phrase_idx,
                )
                for b_hit in bridge_hits:
                    if b_hit.time_s >= TOTAL_DURATION_SECONDS:
                        continue
                    mix_into(
                        buf,
                        bridge_voices[b_hit.kind],
                        int(round(b_hit.time_s * SAMPLE_RATE)),
                        gain=b_hit.velocity,
                        pan=b_hit.pan,
                    )

            phrase_idx += 1
            t_cursor = t_start + PERC_PHRASE_PERIOD_S
        else:
            t_cursor += 1.0

    glued = soft_clip(buf, drive=1.20)
    return _apply_section_automation(glued, "bass_drum")


# ---------------------------------------------------------------------------
# 3. Sustained Whole-Note (1n) Bass Anchor (G2 -> D2 -> F2 -> C2, < 240 Hz)
# ---------------------------------------------------------------------------


def _render_synth_bass() -> np.ndarray:
    """Render warm, low-passed (< 240 Hz) whole-note 1n bass stretching with the curve."""
    buf = make_stereo_buffer(TOTAL_SAMPLES)
    max_phi = phase_at(TOTAL_DURATION_SECONDS)
    num_bars = int(math.ceil(max_phi / 4.0))

    for bar_idx in range(num_bars):
        bar_phi0 = bar_idx * 4.0
        t0 = time_for_phase(bar_phi0)
        t1 = time_for_phase(bar_phi0 + 4.0)
        if t0 >= TOTAL_DURATION_SECONDS:
            break
        sec_name = section_at_time(t0).name
        if sec_name not in (
            "Bass & Glitch Lock",
            "Melodic Convergence - Drop 1",
            "Climax / Wistful Overdrive",
        ):
            continue

        note_name = BASS_PROGRESSION[bar_idx % len(BASS_PROGRESSION)]
        # Full whole-note (1n) duration stretches naturally with the decelerating curve
        dur = max(0.35, t1 - t0)
        tone = synth_whole_note_bass(
            freq=freq_of(note_name),
            duration=dur,
            cutoff_hz=BASS_LPF_HZ,
        )
        mix_into(buf, tone, int(round(t0 * SAMPLE_RATE)), gain=0.95, pan=0.0)

    automated = _apply_section_automation(buf, "synth_bass")
    return lowpass_filter(automated, cutoff_hz=235.0, order=4, sample_rate=SAMPLE_RATE)


# ---------------------------------------------------------------------------
# 4. Spacious Calm Lead Voice (Harmonized with Gm7 -> Dm7 -> Fmaj7 -> Cadd9)
# ---------------------------------------------------------------------------


def _render_lead_synth() -> np.ndarray:
    """Render spacious, unhurried wistful lead phrases with generous open silences."""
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

        if sec_name == "Half-Time Glitch Breakdown":
            motif = LEAD_CALM_BREAKDOWN
        elif sec_name == "Deconstruction Outro":
            motif = LEAD_CALM_OUTRO
        else:
            motif = LEAD_CALM_A if phrase_idx % 2 == 0 else LEAD_CALM_B

        for off, note_name, beat_len, slide_from in motif:
            t0 = time_for_phase(p_phi0 + off)
            t1 = time_for_phase(p_phi0 + off + beat_len)
            if t0 >= TOTAL_DURATION_SECONDS:
                continue

            dur = max(0.45, min(3.2, t1 - t0))
            f0 = freq_of(note_name)
            sf = freq_of(slide_from) if slide_from is not None else None
            voice = synth_wistful_lead(
                f0,
                duration=dur,
                slide_from_freq=sf,
                vibrato_hz=4.2,
                vibrato_depth=0.0042,
                cutoff_hz=1500.0,
            )
            mix_into(buf, voice, int(round(t0 * SAMPLE_RATE)), gain=0.82, pan=-0.06)

    delayed = effect_dotted_delay(
        buf,
        bpm=82.0,
        mix=0.24,
        feedback=0.34,
        cutoff_hz=1900.0,
        sample_rate=SAMPLE_RATE,
    )
    automated = _apply_section_automation(delayed, "lead_synth")
    return _apply_melody_knob_automations(automated)


# ---------------------------------------------------------------------------
# 5. Modulo-3 / Div-3 Sparse Octave Raindrop Voice (pluck_counter)
# ---------------------------------------------------------------------------


def _render_pluck_counter() -> np.ndarray:
    """Render Fold4Wrap5-style sparse mod-3/div-3 raindrop triads with gentle delay/reverb."""
    buf = make_stereo_buffer(TOTAL_SAMPLES)
    max_phi = phase_at(TOTAL_DURATION_SECONDS)
    events = generate_raindrop_events(max_phi_beats=max_phi)

    bell_cache: dict[tuple[int, int], np.ndarray] = {}
    for ev in events:
        t0 = time_for_phase(ev.phi_beats)
        if t0 >= TOTAL_DURATION_SECONDS:
            continue
        # Keep first 12 seconds of Awakening Pulse bare Risset droplets + pad
        if t0 < 12.0:
            continue

        dur_bucket = int(round(ev.duration_s * 20))
        key = (ev.midi_note, dur_bucket)
        if key not in bell_cache:
            bell_cache[key] = synth_raindrop_bell(
                freq=ev.freq_hz,
                duration=dur_bucket / 20.0,
                attack_s=0.015,
            )
        mix_into(buf, bell_cache[key], int(round(t0 * SAMPLE_RATE)), gain=ev.velocity, pan=ev.pan)

    delayed = effect_dotted_delay(
        buf,
        bpm=82.0,
        mix=0.28,
        feedback=0.38,
        cutoff_hz=2000.0,
        sample_rate=SAMPLE_RATE,
    )
    automated = _apply_section_automation(delayed, "pluck_counter")
    return _apply_melody_knob_automations(automated)


# ---------------------------------------------------------------------------
# 6. Warm Grounding Harmony Pad (Gm7 -> Dm7 -> Fmaj7 -> Cadd9)
# ---------------------------------------------------------------------------


def _render_harmony_pad() -> np.ndarray:
    """Render warm Gm7 -> Dm7 -> Fmaj7 -> Cadd9 pad locked cleanly to each 4-beat bar."""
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
        dur = max(1.0, (t1 - t0) + 0.75)
        dur_bucket = int(round(dur * 20))
        rising = (bar_idx % 2) == 0
        key = (chord_name, dur_bucket, rising)

        if key not in pad_cache:
            f_start, f_end = (440.0, 980.0) if rising else (940.0, 420.0)
            pad_cache[key] = synth_warm_minor_pad(
                [freq_of(n) for n in note_names],
                duration=dur_bucket / 20.0,
                start_cutoff_hz=f_start,
                end_cutoff_hz=f_end,
            )
        mix_into(buf, pad_cache[key], int(round(t0 * SAMPLE_RATE)), gain=0.88)

    return _apply_section_automation(buf, "harmony_pad")


# ---------------------------------------------------------------------------
# Gentle Sidechain, Master Bus, OGG Export, & Arrangement Map
# ---------------------------------------------------------------------------


def compute_sidechain_envelope(
    kick_track: np.ndarray,
    duck_depth: float = 0.08,
    release_ms: float = 160.0,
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

    glued = soft_clip(headroom * gain_curve[:, np.newaxis], drive=1.15)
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
        "bpm_display": f"{int(BPM_HIGH)}->{int(BPM_LOW)} BPM (Calm Risset Decel)",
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
        f"{int(BPM_HIGH)}->{int(BPM_LOW)} BPM Calm Decelerating Risset "
        f"({T_CYCLE:.2f}s / {int(CYCLE_BEATS)}-beat cycle)  |  "
        f"G2->D2->F2->C2  |  {arrangement_map['duration_formatted']}"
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
    """Render the full 3:30 calm, spacious decelerating Risset Bird Bath track + map."""
    output_dir.mkdir(parents=True, exist_ok=True)

    if not quiet:
        print(
            f"Rendering {TRACK_TITLE} ({TOTAL_DURATION_SECONDS:.0f}s, "
            f"{TOTAL_CYCLES} Risset cycles @ {BPM_HIGH:.0f}->{BPM_LOW:.0f} BPM)..."
        )
        print("  [1/6] Phase-thinned 4-octave Risset water droplets (risset_drums)...")
    risset_drums = _render_risset_drums()

    if not quiet:
        print("  [2/6] Dual-phase Risset perc: Stream A ~6s cascade + Stream B bridge (bass_drum)...")
    bass_drum = _render_bass_drum()

    if not quiet:
        print("  [3/6] Sustained 1n G2->D2->F2->C2 bass anchor <240 Hz (synth_bass)...")
    synth_bass = _render_synth_bass()

    if not quiet:
        print("  [4/6] Spacious wistful lead + dotted delay/reverb (lead_synth)...")
    lead_synth = _render_lead_synth()

    if not quiet:
        print("  [5/6] Mod-3/div-3 sparse octave raindrop triads (pluck_counter)...")
    pluck_counter = _render_pluck_counter()

    if not quiet:
        print("  [6/6] Warm Gm7/Dm7/Fmaj7/Cadd9 grounding pad (harmony_pad)...")
    harmony_pad = _render_harmony_pad()

    if not quiet:
        print("Applying subtle pad breathing around soft percussion (un-agitated 1n bass)...")
    sc_pad = compute_sidechain_envelope(bass_drum, duck_depth=0.08, release_ms=160.0)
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

        # Export dedicated stem_bass.ogg alias for visualizer / bass-RMS compatibility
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
        description="Render the 3:30 Bird Bath calm decelerating Risset track."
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
