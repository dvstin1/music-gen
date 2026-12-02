# SPDX-License-Identifier: CC-BY-SA-4.0
# Copyright 2026 Dustin Massop
"""Bird Bath: 3:30 full phase-locked decelerating Risset composition & 5-voice G-minor kit."""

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
    PERC_KIT_SEED,
    PERC_SYNCOPATED_BARS,
    PERC_VELOCITY_ACCENTS,
    RISSET_LPF_HZ,
    TOM_TUNING_HZ,
    generate_raindrop_events,
    percussion_cycle_is_active,
    risset_layer_phase_gate,
    synth_brush_shaker_swell,
    synth_muted_rim_clave,
    synth_phase_breathing_bass,
    synth_phase_chord_swell,
    synth_raindrop_bell,
    synth_soft_brushed_hat,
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


# Exact 3 min 30 sec (210 s) phase-locked decelerating Risset arrangement arc
SECTIONS: tuple[SectionSpec, ...] = (
    SectionSpec(
        "Awakening Pulse",
        0.0,
        30.0,
        "0.5x phase-pulsed Gm7/Dm7/Fmaj7/Cadd9 swells + Risset droplets; 2x raindrop teaser",
    ),
    SectionSpec(
        "Bass & Glitch Lock",
        30.0,
        60.0,
        "1x phase-breathing G2->D2->F2->C2 bass (<240 Hz) + 5-voice G-minor syncopated kit",
    ),
    SectionSpec(
        "Melodic Convergence - Drop 1",
        60.0,
        105.0,
        "1x G-minor/Dorian lead & 2x mod-3 raindrop call-response over 5-voice phase groove",
    ),
    SectionSpec(
        "Half-Time Glitch Breakdown",
        105.0,
        135.0,
        "Bass & kit drop; 0.5x harmonic swells + 1x/2x call-response via HPF arch & reverb",
    ),
    SectionSpec(
        "Climax / Wistful Overdrive",
        135.0,
        185.0,
        "Full 6-layer phase-locked bloom: 0.5x swells, 1x bass/kit/lead, 2x raindrops & glow",
    ),
    SectionSpec(
        "Deconstruction Outro",
        185.0,
        210.0,
        "Strip bass & kit; slowing 0.5x broken chords, 1x lead & 2x raindrops fade into LP",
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

# Balanced phase-locked mix: 1x breathing bass & 0.5x harmonic swells ground the stereo
# image; 5-voice G-minor percussion sits warmly; droplets, raindrops & lead float clearly.
TRACK_MIX_GAINS: dict[str, float] = {
    "risset_drums": 1.24,
    "bass_drum": 0.68,
    "synth_bass": 1.05,
    "lead_synth": 0.66,
    "pluck_counter": 1.38,
    "harmony_pad": 1.55,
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
# 1. Phase-Offset Thinned 4-Octave Risset Water-Droplet Pulse
# ---------------------------------------------------------------------------


def _render_risset_drums() -> np.ndarray:
    """Render calm 4-octave Risset water droplets with phase-shifted gating on 2x/4x."""
    buf = make_stereo_buffer(TOTAL_SAMPLES)
    max_base_phi = phase_at(TOTAL_DURATION_SECONDS)

    cell: tuple[tuple[float, int, float, float], ...] = (
        (0.00, 0, 0.86, 0.00),
        (0.50, 2, 0.52, -0.22),
        (1.00, 1, 0.72, 0.16),
        (1.50, 2, 0.48, 0.24),
    )

    octave_profile: dict[int, tuple[int, float, float, float]] = {
        -1: (-12, 0.28, 0.016, 0.14),
        0: (0, 0.24, 0.015, 0.18),
        1: (12, 0.20, 0.014, 0.20),
        2: (12, 0.17, 0.016, 0.16),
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

    soft_bus = lowpass_filter(buf, cutoff_hz=RISSET_LPF_HZ, order=4, sample_rate=SAMPLE_RATE)
    return _apply_section_automation(soft_bus, "risset_drums")


# ---------------------------------------------------------------------------
# 2. 5-Voice G-Minor Syncopated Percussion Ensemble (1x Descending Phase)
# ---------------------------------------------------------------------------


def _render_bass_drum() -> np.ndarray:
    """Render 5-voice G-minor syncopated percussion locked to the 1x Risset stream."""
    buf = make_stereo_buffer(TOTAL_SAMPLES)
    rng = np.random.default_rng(PERC_KIT_SEED + 41)
    active_sections = (
        "Bass & Glitch Lock",
        "Melodic Convergence - Drop 1",
        "Climax / Wistful Overdrive",
    )

    voices: dict[str, np.ndarray] = {
        "kick_lo": synth_soft_low_kick(body_hz=72.0, duration=0.40, attack_s=0.010),
        "kick_hi": synth_soft_low_kick(body_hz=78.0, duration=0.34, attack_s=0.010),
        "tom_g2": synth_tuned_hand_tom(
            body_hz=TOM_TUNING_HZ["G2"], duration=0.34, seed=PERC_KIT_SEED
        ),
        "tom_d3": synth_tuned_hand_tom(
            body_hz=TOM_TUNING_HZ["D3"], duration=0.29, seed=PERC_KIT_SEED + 7
        ),
        "tom_f3": synth_tuned_hand_tom(
            body_hz=TOM_TUNING_HZ["F3"], duration=0.26, seed=PERC_KIT_SEED + 13
        ),
        "rim_lo": synth_muted_rim_clave(pitch_hz=1020.0, duration=0.048, seed=7501),
        "rim_hi": synth_muted_rim_clave(pitch_hz=1280.0, duration=0.044, seed=7517),
        "hat_acc": synth_soft_brushed_hat(duration=0.070, velocity=0.95, is_accent=True, seed=7301),
        "hat_soft": synth_soft_brushed_hat(
            duration=0.060, velocity=0.72, is_accent=False, seed=7319
        ),
    }
    swell_cache: dict[int, np.ndarray] = {}

    for cycle_idx in range(TOTAL_CYCLES):
        if not percussion_cycle_is_active(cycle_idx):
            continue

        cycle_phi0 = cycle_idx * CYCLE_BEATS
        for local_bar, bar_spec in enumerate(PERC_SYNCOPATED_BARS):
            bar_phi0 = cycle_phi0 + local_bar * 4.0
            t_bar0 = time_for_phase(bar_phi0)
            t_bar1 = time_for_phase(bar_phi0 + 4.0)
            if t_bar0 >= TOTAL_DURATION_SECONDS:
                break
            if section_at_time(t_bar0).name not in active_sections:
                continue

            bar_samples = max(16, int(round((t_bar1 - t_bar0) * SAMPLE_RATE)))
            steps_only = [ev[0] for ev in bar_spec]
            humanized = humanize_grid(
                steps_only,
                samples_per_bar=bar_samples,
                steps_per_bar=16,
                swing=0.56,
                jitter_ms=3.0,
                velocity_accents=PERC_VELOCITY_ACCENTS,
                seed=PERC_KIT_SEED + cycle_idx * 29 + local_bar,
                sample_rate=SAMPLE_RATE,
            )

            for (pos_in_bar, vel_mult), (_, voice_id, base_gain, prob, pan) in zip(
                humanized, bar_spec
            ):
                if prob < 1.0 and float(rng.random()) > prob:
                    continue
                beat_frac = 4.0 * (pos_in_bar / float(bar_samples))
                hit_phi = bar_phi0 + beat_frac
                t_hit = time_for_phase(hit_phi)
                if t_hit >= TOTAL_DURATION_SECONDS:
                    continue

                if voice_id == "swell":
                    # Filtered shaker/brush swell stretches across the local decelerating interval
                    sw_dur = max(0.35, min(1.8, time_for_phase(hit_phi + 1.8) - t_hit))
                    sw_key = int(round(sw_dur * 20))
                    if sw_key not in swell_cache:
                        swell_cache[sw_key] = synth_brush_shaker_swell(
                            duration=sw_key / 20.0,
                            velocity=1.0,
                            seed=7601 + sw_key,
                        )
                    sample = swell_cache[sw_key]
                else:
                    sample = voices[voice_id]

                mix_into(
                    buf,
                    sample,
                    int(round(t_hit * SAMPLE_RATE)),
                    gain=base_gain * vel_mult,
                    pan=pan,
                )

    glued = soft_clip(buf, drive=1.18)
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
        if t_bar >= TOTAL_DURATION_SECONDS:
            break
        sec_name = section_at_time(t_bar).name
        if sec_name not in active_sections:
            continue

        note_name = BASS_PROGRESSION[bar_idx % len(BASS_PROGRESSION)]
        # Phase-locked pulses leaving clean breathing space between notes
        if sec_name == "Bass & Glitch Lock":
            pulses = ((0.0, 2.25, 0.96),)
        else:
            pulses = ((0.0, 2.00, 0.98), (2.50, 1.05, 0.78))

        for off_b, span_b, gain in pulses:
            t0 = time_for_phase(bar_phi0 + off_b)
            t1 = time_for_phase(bar_phi0 + off_b + span_b)
            if t0 >= TOTAL_DURATION_SECONDS:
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
# 4. 1x Descending Phase Lead (G Minor / Dorian Call Phrases)
# ---------------------------------------------------------------------------


def _render_lead_synth() -> np.ndarray:
    """Render G-minor/Dorian lead phrases locked to 1x phase beats with proportional lengths."""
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
            motif = LEAD_CALL_BREAKDOWN
        elif sec_name == "Deconstruction Outro":
            motif = LEAD_CALL_OUTRO
        else:
            motif = LEAD_CALL_A if phrase_idx % 2 == 0 else LEAD_CALL_B

        for off, note_name, beat_len, slide_from in motif:
            t0 = time_for_phase(p_phi0 + off)
            t1 = time_for_phase(p_phi0 + off + beat_len)
            if t0 >= TOTAL_DURATION_SECONDS:
                continue

            # Exact phase-proportional note duration stretching with the 1x Risset curve
            dur = max(0.35, t1 - t0)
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
# 5. 2x Descending Phase Raindrop Plucks (n % 3 & n // 3 Answering Voice)
# ---------------------------------------------------------------------------


def _render_pluck_counter() -> np.ndarray:
    """Render sparse mod-3/div-3 raindrop plucks on exact 2x descending phase beats."""
    buf = make_stereo_buffer(TOTAL_SAMPLES)
    max_phi = phase_at(TOTAL_DURATION_SECONDS)
    events = generate_raindrop_events(max_phi_beats=max_phi)

    bell_cache: dict[tuple[int, int], np.ndarray] = {}
    for ev in events:
        t0 = time_for_phase(ev.phi_beats)
        if t0 >= TOTAL_DURATION_SECONDS or t0 < 12.0:
            continue

        # Phase-proportional decay stretching naturally with the 2x descending stream
        t1 = time_for_phase(ev.phi_beats + ev.span_beats)
        dur = max(0.32, min(1.85, t1 - t0))
        dur_bucket = int(round(dur * 20))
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
# 6. 0.5x Descending Phase Harmonic Swells & Broken-Chord Pulses
# ---------------------------------------------------------------------------


def _render_harmony_pad() -> np.ndarray:
    """Render 0.5x Risset-phase-pulsed Gm7->Dm7->Fmaj7->Cadd9 swells & broken chords."""
    buf = make_stereo_buffer(TOTAL_SAMPLES)
    max_phi = phase_at(TOTAL_DURATION_SECONDS)
    # 0.5x stream beat = 2.0 base 1x beats (two 0.5x swells per 4-beat chord bar)
    num_05x_beats = int(math.ceil(max_phi / 2.0))

    swell_cache: dict[tuple[str, int, bool], np.ndarray] = {}
    for beat_05x in range(num_05x_beats):
        base_phi0 = beat_05x * 2.0
        t0 = time_for_phase(base_phi0)
        # Leave 0.16-beat breathing gap before next 0.5x beat so swells pulse cleanly
        t1 = time_for_phase(base_phi0 + 1.84)
        if t0 >= TOTAL_DURATION_SECONDS:
            break

        bar_idx = beat_05x // 2
        is_broken = (beat_05x % 2) == 1
        chord_name, note_names = CHORD_PROGRESSION[bar_idx % len(CHORD_PROGRESSION)]
        active_notes = note_names[1:] if is_broken else note_names

        dur = max(0.55, t1 - t0)
        dur_bucket = int(round(dur * 20))
        key = (chord_name, dur_bucket, is_broken)

        if key not in swell_cache:
            if is_broken:
                f_start, f_end = (980.0, 420.0)
                stagger_s = (dur_bucket / 20.0) * 0.055
            else:
                f_start, f_end = (420.0, 1120.0)
                stagger_s = 0.0
            swell_cache[key] = synth_phase_chord_swell(
                [freq_of(n) for n in active_notes],
                duration=dur_bucket / 20.0,
                start_cutoff_hz=f_start,
                end_cutoff_hz=f_end,
                broken_stagger_s=stagger_s,
            )

        gain = 0.72 if is_broken else 0.90
        mix_into(buf, swell_cache[key], int(round(t0 * SAMPLE_RATE)), gain=gain)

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
    """Render the full 3:30 phase-locked decelerating Risset Bird Bath track + map."""
    output_dir.mkdir(parents=True, exist_ok=True)

    if not quiet:
        print(
            f"Rendering {TRACK_TITLE} ({TOTAL_DURATION_SECONDS:.0f}s, "
            f"{TOTAL_CYCLES} Risset cycles @ {BPM_HIGH:.0f}->{BPM_LOW:.0f} BPM)..."
        )
        print("  [1/6] Phase-thinned 4-octave Risset water droplets (risset_drums)...")
    risset_drums = _render_risset_drums()

    if not quiet:
        print("  [2/6] 5-voice G-minor syncopated percussion on 1x phase (bass_drum)...")
    bass_drum = _render_bass_drum()

    if not quiet:
        print("  [3/6] 1x phase-locked breathing G2->D2->F2->C2 bass <240 Hz (synth_bass)...")
    synth_bass = _render_synth_bass()

    if not quiet:
        print("  [4/6] 1x descending G-minor/Dorian call lead (lead_synth)...")
    lead_synth = _render_lead_synth()

    if not quiet:
        print("  [5/6] 2x descending mod-3/div-3 raindrop plucks (pluck_counter)...")
    pluck_counter = _render_pluck_counter()

    if not quiet:
        print("  [6/6] 0.5x phase-pulsed Gm7/Dm7/Fmaj7/Cadd9 swells (harmony_pad)...")
    harmony_pad = _render_harmony_pad()

    if not quiet:
        print("Applying subtle pad breathing around 5-voice percussion...")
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
