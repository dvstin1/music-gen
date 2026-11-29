# copyright 2026 Dustin Massop, License: GPLv2
"""Risset Glitch: 3:30 decelerating Risset rhythm & dark F Phrygian/Locrian synth renderer."""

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
    synth_dark_drone_pad,
    synth_dark_warble_lead,
    synth_eerie_stab,
    synth_glitch_snare_hat,
    synth_pwm_bass,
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


# Exact 3 min 30 sec (210 s) decelerating arrangement arc
SECTIONS: tuple[SectionSpec, ...] = (
    SectionSpec(
        "Awakening Pulse",
        0.0,
        30.0,
        "Brooding sub-drone pad fades in beneath dry 4-layer decelerating 8-bit Risset pulse",
    ),
    SectionSpec(
        "Bass & Glitch Lock",
        30.0,
        60.0,
        "Bit-crushed 8-bit kick & drawn-out F1->Gb1 bass lock to slowing 1x pulse; glitch snares",
    ),
    SectionSpec(
        "Dissonant Convergence - Drop 1",
        60.0,
        105.0,
        "Sparse warble lead & eerie m2/tritone metallic stabs enter over prominent Risset drums",
    ),
    SectionSpec(
        "Half-Time Glitch Breakdown",
        105.0,
        135.0,
        "Kick & bass drop out; hypnotic decelerating 8-bit percussion + dark echoing bends & drone",
    ),
    SectionSpec(
        "Climax / Sinking Overdrive",
        135.0,
        185.0,
        "All 6 layers at peak tension: rapid 8-bit glitch fills, heavy F1/Gb1/B1 bass, dark synths",
    ),
    SectionSpec(
        "Deconstruction Outro",
        185.0,
        210.0,
        "Strip bass & stabs; downward-bending lead echoes over slowing Risset pulse into LP fade",
    ),
)

# Per-section gain envelopes (gain_start, gain_end, lp_sweep) for all 6 tracks
SECTION_TRACK_PLAN: dict[str, dict[str, tuple[float, float, Optional[tuple[float, float]]]]] = {
    "Awakening Pulse": {
        "risset_drums": (0.72, 1.05, (2200.0, 14000.0)),
        "bass_drum": (0.0, 0.0, None),
        "synth_bass": (0.0, 0.0, None),
        "lead_synth": (0.0, 0.0, None),
        "pluck_counter": (0.0, 0.0, None),
        "harmony_pad": (0.35, 0.85, (320.0, 760.0)),
    },
    "Bass & Glitch Lock": {
        "risset_drums": (1.02, 1.12, None),
        "bass_drum": (0.94, 1.04, None),
        "synth_bass": (0.85, 1.02, (420.0, 1250.0)),
        "lead_synth": (0.0, 0.0, None),
        "pluck_counter": (0.0, 0.0, None),
        "harmony_pad": (0.62, 0.72, None),
    },
    "Dissonant Convergence - Drop 1": {
        "risset_drums": (1.08, 1.14, None),
        "bass_drum": (1.02, 1.06, None),
        "synth_bass": (1.00, 1.04, None),
        "lead_synth": (0.82, 0.92, None),
        "pluck_counter": (0.78, 0.90, None),
        "harmony_pad": (0.60, 0.72, None),
    },
    "Half-Time Glitch Breakdown": {
        "risset_drums": (1.04, 1.16, None),
        "bass_drum": (0.0, 0.0, None),
        "synth_bass": (0.0, 0.0, None),
        "lead_synth": (0.88, 0.98, None),
        "pluck_counter": (0.50, 0.72, (900.0, 3200.0)),
        "harmony_pad": (0.78, 0.92, (360.0, 950.0)),
    },
    "Climax / Sinking Overdrive": {
        "risset_drums": (1.14, 1.22, None),
        "bass_drum": (1.08, 1.12, None),
        "synth_bass": (1.06, 1.10, None),
        "lead_synth": (0.94, 1.02, None),
        "pluck_counter": (0.90, 1.00, None),
        "harmony_pad": (0.70, 0.82, (480.0, 1150.0)),
    },
    "Deconstruction Outro": {
        "risset_drums": (1.10, 0.14, (9000.0, 240.0)),
        "bass_drum": (0.0, 0.0, None),
        "synth_bass": (0.0, 0.0, None),
        "lead_synth": (0.82, 0.05, (2800.0, 200.0)),
        "pluck_counter": (0.0, 0.0, None),
        "harmony_pad": (0.58, 0.0, (680.0, 180.0)),
    },
}

# Rhythm-forward mix balance: dry 8-bit Risset drums & kick lead; dark synths create tension
TRACK_MIX_GAINS: dict[str, float] = {
    "risset_drums": 1.32,
    "bass_drum": 1.06,
    "synth_bass": 0.90,
    "lead_synth": 0.50,
    "pluck_counter": 0.44,
    "harmony_pad": 0.52,
}

# Slow, brooding F Phrygian / Locrian drone voicings (shifted every ~13.3 s)
DARK_CHORD_PROGRESSION: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("Fm(b2)", ("F2", "Gb2", "C3", "Ab3")),
    ("Fdim(b6)", ("F2", "B2", "Db3", "Ab3")),
    ("Gbsus2(#4)", ("Gb2", "Bb2", "C3", "F3")),
    ("F5(b6,b2)", ("F2", "C3", "Db3", "Gb3")),
)
# Heavy drawn-out root & flat-2nd bass anchors per chord region
DARK_BASS_ROOTS: tuple[tuple[str, str], ...] = (
    ("F1", "Gb1"),
    ("F1", "B1"),
    ("Gb1", "F1"),
    ("Db1", "F1"),
)


def section_at_time(t_sec: float) -> SectionSpec:
    """Return the SectionSpec covering timestamp t_sec."""
    for sec in SECTIONS:
        if sec.start_sec <= t_sec < sec.end_sec:
            return sec
    return SECTIONS[-1]


def _chord_index_at_time(t_sec: float) -> int:
    """Slow harmonic shift every 1.5 Risset cycles (~13.31 s) for brooding dread."""
    chord_dur = T_CYCLE * 1.5
    return int(math.floor(max(0.0, t_sec) / chord_dur)) % len(DARK_CHORD_PROGRESSION)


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


# ---------------------------------------------------------------------------
# 1. Dry, Prominent 4-Octave Decelerating Risset Percussion Stack
# ---------------------------------------------------------------------------


def _render_risset_drums() -> np.ndarray:
    """Render the crisp, dry 4-octave (0.5x, 1x, 2x, 4x) decelerating Risset drum stack."""
    buf = make_stereo_buffer(TOTAL_SAMPLES)
    rng = np.random.default_rng(7713)

    # Dry, razor-sharp bit-crushed 8-bit percussion kit so the slowing illusion leads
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

    # Self-similar 2-beat cell locking identically across all 4 octave streams
    cell = (
        (0.00, "pulse", 1.00, 0.00),
        (0.50, "hat", 0.64, -0.24),
        (0.75, "click", 0.48, 0.30),
        (1.00, "snare", 0.96, 0.06),
        (1.50, "hat", 0.66, 0.24),
        (1.75, "click", 0.54, -0.28),
    )

    for oct_idx in RISSET_OCTAVE_INDICES:
        rate_mult = 2.0 ** oct_idx  # 0.5, 1.0, 2.0, 4.0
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
                    "Climax / Sinking Overdrive",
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
                else:  # snare
                    if in_intro:
                        sample = click_mid
                        gain = 0.56
                    elif in_glitch and rng.random() < (
                        0.44 if sec_name == "Climax / Sinking Overdrive" else 0.30
                    ):
                        sample = snare_stut64 if rng.random() < 0.48 else snare_stut32
                        gain = 0.90
                    else:
                        sample = snare_dry
                        gain = 0.84

                start_samp = int(round(t_hit * SAMPLE_RATE))
                pan = float(np.clip(layer_pan + pan_bias, -0.78, 0.78))
                mix_into(buf, sample, start_samp, gain=vel * gain * w * 0.66, pan=pan)

    # Crisp bit-crushed micro-stutter transition fills (slowing slightly across each fill!)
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
            pan = -0.62 + 1.24 * (i / float(max(1, n_hits - 1)))
            ramp = 0.52 + 0.48 * (i / float(n_hits))
            mix_into(buf, stut, int(round(t_cur * SAMPLE_RATE)), gain=0.68 * ramp, pan=pan)
            # Slightly drag each micro-stutter hit to echo the deceleration feel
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
            "Dissonant Convergence - Drop 1",
            "Climax / Sinking Overdrive",
        ):
            continue

        kick = kick_overdrive if sec_name == "Climax / Sinking Overdrive" else kick_main
        vel = 1.0 if beat_idx % 4 == 0 else 0.90
        mix_into(buf, kick, int(round(t_hit * SAMPLE_RATE)), gain=vel, pan=0.0)

        # Heavy offbeat syncopation in Drop & Climax
        if sec_name in ("Dissonant Convergence - Drop 1", "Climax / Sinking Overdrive") and beat_idx % 4 == 2:
            t_sync = time_for_phase(float(beat_idx) + 0.5)
            if t_sync < TOTAL_DURATION_SECONDS:
                mix_into(buf, kick_ghost, int(round(t_sync * SAMPLE_RATE)), gain=0.70, pan=0.0)
        if sec_name == "Climax / Sinking Overdrive" and beat_idx % 4 == 3:
            t_push = time_for_phase(float(beat_idx) + 0.75)
            if t_push < TOTAL_DURATION_SECONDS:
                mix_into(buf, kick_ghost, int(round(t_push * SAMPLE_RATE)), gain=0.62, pan=0.0)

    return _apply_section_automation(buf, "bass_drum")


# ---------------------------------------------------------------------------
# 3. Heavy Drawn-Out Root & Flat-2nd Synth Bass (F1 -> Gb1)
# ---------------------------------------------------------------------------


def _render_synth_bass() -> np.ndarray:
    """Render simplified heavy, drawn-out F1 -> Gb1 sub/mid bass locked to 1x deceleration."""
    buf = make_stereo_buffer(TOTAL_SAMPLES)
    max_phi = phase_at(TOTAL_DURATION_SECONDS)
    num_bars = int(math.ceil(max_phi / 4.0))

    # Sparse, heavy, ominous bass notes: (offset_beats, slot 0=root/1=tension, len_beats, slide_slot)
    # Leaves wide space for the decelerating Risset drums to breathe
    pattern_main = (
        (0.0, 0, 2.75, None),  # Long, heavy root (F1)
        (3.0, 1, 0.95, 0),     # Tense Phrygian flat-2nd (Gb1) sliding back into F1
    )
    pattern_climax = (
        (0.0, 0, 1.85, None),
        (2.0, 0, 0.85, 1),     # Heavy push into flat-2nd / tritone
        (3.0, 1, 0.95, 0),
    )

    for bar_idx in range(num_bars):
        bar_phi0 = bar_idx * 4.0
        t_bar = time_for_phase(bar_phi0)
        if t_bar >= TOTAL_DURATION_SECONDS:
            break
        sec_name = section_at_time(t_bar).name
        if sec_name not in (
            "Bass & Glitch Lock",
            "Dissonant Convergence - Drop 1",
            "Climax / Sinking Overdrive",
        ):
            continue

        pattern = pattern_climax if sec_name == "Climax / Sinking Overdrive" else pattern_main
        cutoff = 820.0 if sec_name == "Climax / Sinking Overdrive" else 620.0

        for off, slot, beat_len, slide_slot in pattern:
            t0 = time_for_phase(bar_phi0 + off)
            t1 = time_for_phase(bar_phi0 + off + beat_len)
            if t0 >= TOTAL_DURATION_SECONDS:
                continue

            chord_idx = _chord_index_at_time(t0)
            roots = DARK_BASS_ROOTS[chord_idx]
            dur = max(0.18, min(2.2, t1 - t0))
            freq = freq_of(roots[slot])
            slide_f = freq_of(roots[slide_slot]) if slide_slot is not None else None
            tone = synth_pwm_bass(
                freq=freq,
                duration=dur,
                cutoff_hz=cutoff,
                resonance=0.36,
                pulse_width=0.26,
                slide_to_freq=slide_f,
            )
            vel = 1.0 if slot == 0 else 0.92
            mix_into(buf, tone, int(round(t0 * SAMPLE_RATE)), gain=vel, pan=0.0)

    return _apply_section_automation(buf, "synth_bass")


# ---------------------------------------------------------------------------
# 4. Synth Layer 1: Sparse, Unsettling Tape-Warble Lead (F Phrygian / Locrian)
# ---------------------------------------------------------------------------


def _render_lead_synth() -> np.ndarray:
    """Render sparse (~60% lower density) dark warble lead with downward phrase-end bends."""
    buf = make_stereo_buffer(TOTAL_SAMPLES)
    max_phi = phase_at(TOTAL_DURATION_SECONDS)
    num_phrases = int(math.ceil(max_phi / 16.0))

    # Only 4-5 long sustained notes per 16-beat phrase with long rests between them.
    # Tuple: (beat_offset, note_name, beat_len, downward_bend_semitones)
    phrase_a = (
        (0.0, "F4", 3.5, 0.0),
        (5.5, "Gb4", 3.2, -1.0),   # Phrygian minor 2nd sagging back to F4
        (11.0, "Db5", 3.8, -1.5),  # Haunting minor 6th bending downward into rest
    )
    phrase_b = (
        (0.5, "B4", 3.2, -1.0),    # Unsettling Locrian tritone (F-B) sagging toward Bb4
        (6.0, "Ab4", 2.8, 0.0),
        (10.5, "Gb4", 4.2, -1.2),  # Drawn-out minor 2nd downward sag
    )
    phrase_sparse = (
        (1.0, "Db5", 4.5, -1.0),
        (9.5, "Gb4", 5.0, -1.5),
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
            phrase = phrase_sparse
        else:
            phrase = phrase_a if phrase_idx % 2 == 0 else phrase_b

        for off, note_name, beat_len, bend_st in phrase:
            t0 = time_for_phase(p_phi0 + off)
            t1 = time_for_phase(p_phi0 + off + beat_len)
            if t0 >= TOTAL_DURATION_SECONDS:
                continue

            dur = max(0.65, min(3.4, t1 - t0))
            f0 = freq_of(note_name)
            voice = synth_dark_warble_lead(
                f0,
                duration=dur,
                bend_semitones=bend_st,
                warble_hz=1.30,
                warble_depth=0.011,
                cutoff_hz=1550.0,
            )
            mix_into(buf, voice, int(round(t0 * SAMPLE_RATE)), gain=0.88, pan=-0.10)

            # Eerie high-octave ghost shadow during second half of Climax
            if sec_name == "Climax / Sinking Overdrive" and t0 >= 158.0:
                shadow = synth_dark_warble_lead(
                    f0 * 2.0,
                    duration=dur * 0.92,
                    bend_semitones=bend_st - 0.5,
                    warble_hz=1.65,
                    warble_depth=0.014,
                    cutoff_hz=1900.0,
                )
                mix_into(buf, shadow, int(round(t0 * SAMPLE_RATE)), gain=0.28, pan=0.26)

    # Dark, heavily damped ping-pong delay so echoes fade into shadow
    delayed = ping_pong_delay(
        buf,
        delay_samples=int(0.46 * SAMPLE_RATE),
        feedback=0.46,
        mix=0.38,
        damp_hz=1650.0,
    )
    return _apply_section_automation(delayed, "lead_synth")


# ---------------------------------------------------------------------------
# 5. Synth Layer 2: Eerie Metallic FM / Bandpass Dissonant Stabs
# ---------------------------------------------------------------------------


def _render_pluck_counter() -> np.ndarray:
    """Render sparse off-kilter metallic FM stabs (minor 2nd & tritone dyads) in drum gaps."""
    buf = make_stereo_buffer(TOTAL_SAMPLES)
    max_phi = phase_at(TOTAL_DURATION_SECONDS)
    num_8beat_blocks = int(math.ceil(max_phi / 8.0))

    # Sparse dissonant dyads in F Phrygian / Locrian:
    # (beat_offset_in_8, note_pair, pan, duration_s)
    dyad_sets = (
        (
            (2.75, ("F4", "Gb4"), -0.52, 0.36),   # Minor 2nd stab
            (6.50, ("F4", "B4"), 0.54, 0.44),     # Tritone stab
        ),
        (
            (1.75, ("C5", "Db5"), 0.48, 0.34),    # Minor 2nd high
            (5.25, ("Gb4", "C5"), -0.50, 0.42),   # Tritone (Gb-C)
            (7.50, ("F4", "Db5"), 0.40, 0.36),    # Minor 6th
        ),
    )

    stab_cache: dict[tuple[tuple[str, ...], float, float], np.ndarray] = {}
    for blk_idx in range(num_8beat_blocks):
        blk_phi0 = blk_idx * 8.0
        t_blk = time_for_phase(blk_phi0)
        if t_blk >= TOTAL_DURATION_SECONDS:
            break
        sec_name = section_at_time(t_blk).name
        if sec_name not in (
            "Dissonant Convergence - Drop 1",
            "Half-Time Glitch Breakdown",
            "Climax / Sinking Overdrive",
        ):
            continue

        # In Breakdown, only trigger every second block to preserve eerie spaciousness
        if sec_name == "Half-Time Glitch Breakdown" and blk_idx % 2 == 1:
            continue

        stabs = dyad_sets[blk_idx % len(dyad_sets)]
        fm_idx = 4.8 if sec_name == "Climax / Sinking Overdrive" else 3.8
        for off, notes, pan, dur_s in stabs:
            t0 = time_for_phase(blk_phi0 + off)
            if t0 >= TOTAL_DURATION_SECONDS:
                continue
            key = (notes, dur_s, fm_idx)
            if key not in stab_cache:
                stab_cache[key] = synth_eerie_stab(
                    [freq_of(n) for n in notes],
                    duration=dur_s,
                    fm_ratio=2.73,
                    fm_index=fm_idx,
                )
            mix_into(buf, stab_cache[key], int(round(t0 * SAMPLE_RATE)), gain=0.82, pan=pan)

    delayed = ping_pong_delay(
        buf,
        delay_samples=int(0.39 * SAMPLE_RATE),
        feedback=0.38,
        mix=0.32,
        damp_hz=2100.0,
    )
    return _apply_section_automation(delayed, "pluck_counter")


# ---------------------------------------------------------------------------
# 6. Synth Layer 3: Brooding Low-Passed Sub-Atmospheric Drone Pad
# ---------------------------------------------------------------------------


def _render_harmony_pad() -> np.ndarray:
    """Render brooding dark drone pad shifting tense voicings every ~13.3 seconds."""
    buf = make_stereo_buffer(TOTAL_SAMPLES)
    chord_dur = T_CYCLE * 1.5  # ~13.31 s per chord (within 8-16 s slow harmonic drift)
    overlap = 2.4              # long dark crossfade between suspended/diminished voicings
    num_chords = int(math.ceil(TOTAL_DURATION_SECONDS / chord_dur))

    pad_cache: dict[tuple[str, float, float], np.ndarray] = {}
    for idx in range(num_chords):
        t0 = idx * chord_dur
        if t0 >= TOTAL_DURATION_SECONDS:
            break
        chord_name, note_names = DARK_CHORD_PROGRESSION[idx % len(DARK_CHORD_PROGRESSION)]
        # Alternate slow opening & closing low-pass filter modulation per chord
        if idx % 2 == 0:
            f_start, f_end = 340.0, 780.0
        else:
            f_start, f_end = 740.0, 310.0

        cache_key = (chord_name, f_start, f_end)
        if cache_key not in pad_cache:
            freqs = [freq_of(n) for n in note_names]
            pad_cache[cache_key] = synth_dark_drone_pad(
                freqs,
                duration=chord_dur + overlap,
                start_cutoff_hz=f_start,
                end_cutoff_hz=f_end,
            )
        mix_into(buf, pad_cache[cache_key], int(round(t0 * SAMPLE_RATE)), gain=0.90)

    return _apply_section_automation(buf, "harmony_pad")


# ---------------------------------------------------------------------------
# Sidechain Ducking, Master Bus, WAV Export, & Arrangement Map
# ---------------------------------------------------------------------------


def compute_sidechain_envelope(
    kick_track: np.ndarray,
    duck_depth: float = 0.56,
    release_ms: float = 135.0,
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
        "bpm_display": f"{int(BPM_HIGH)}->{int(BPM_LOW)} BPM (Risset Decel)",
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
        "sections": sections_meta,
        "bars": frames_meta,
    }


def print_summary_table(arrangement_map: dict) -> None:
    """Print a concise Section-to-Timestamp summary table to stdout."""
    print()
    print("=" * 98)
    print(
        f"  RISSET GLITCH RENDER COMPLETE  |  "
        f"{int(BPM_HIGH)}->{int(BPM_LOW)} BPM Decelerating Risset ({T_CYCLE:.2f}s / {int(CYCLE_BEATS)}-beat cycle)  |  "
        f"{ROOT_NOTE} Phrygian/Locrian  |  {arrangement_map['duration_formatted']}"
    )
    print("=" * 98)
    print(f"  {'Time':<13} {'Cycles':<9} {'Section':<32} {'Active Tracks'}")
    print("-" * 98)
    for sec in arrangement_map["sections"]:
        plan = SECTION_TRACK_PLAN[sec["name"]]
        active_set = [t for t in TRACK_NAMES if plan[t][0] > 0.0 or plan[t][1] > 0.0]
        time_span = f"{sec['start_time']}-{sec['end_time']}"
        cyc_span = f"{sec['start_cycle']:02d}-{sec['end_cycle']:02d}"
        print(
            f"  {time_span:<13} {cyc_span:<9} {sec['name']:<32} {', '.join(active_set)}"
        )
    print("=" * 98)
    print()


def render_track(
    output_dir: Path = OUTPUT_DIR,
    export_stems: bool = False,
    quiet: bool = False,
) -> dict:
    """Render the full 3:30 decelerating Risset Glitch track + arrangement_map.json."""
    output_dir.mkdir(parents=True, exist_ok=True)

    if not quiet:
        print(
            f"Rendering {TRACK_TITLE} ({TOTAL_DURATION_SECONDS:.0f}s, "
            f"{TOTAL_CYCLES} Risset cycles @ {BPM_HIGH:.0f}->{BPM_LOW:.0f} BPM)..."
        )
        print("  [1/6] Dry 4-octave decelerating Risset 8-bit drums (risset_drums)...")
    risset_drums = _render_risset_drums()

    if not quiet:
        print("  [2/6] Bit-crushed 8-bit bass drum (bass_drum)...")
    bass_drum = _render_bass_drum()

    if not quiet:
        print("  [3/6] Drawn-out F1->Gb1 saturated synth bass (synth_bass)...")
    synth_bass = _render_synth_bass()

    if not quiet:
        print("  [4/6] Layer 1: Sparse dark warble lead with downward bends (lead_synth)...")
    lead_synth = _render_lead_synth()

    if not quiet:
        print("  [5/6] Layer 2: Eerie metallic FM m2/tritone stabs (pluck_counter)...")
    pluck_counter = _render_pluck_counter()

    if not quiet:
        print("  [6/6] Layer 3: Brooding low-passed sub-atmospheric drone (harmony_pad)...")
    harmony_pad = _render_harmony_pad()

    if not quiet:
        print("Applying 8-bit kick sidechain ducking to synth_bass & harmony_pad...")
    sc_bass = compute_sidechain_envelope(bass_drum, duck_depth=0.56, release_ms=135.0)
    sc_pad = compute_sidechain_envelope(bass_drum, duck_depth=0.28, release_ms=160.0)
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
        description="Render the 3:30 decelerating Risset Glitch procedural track."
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
