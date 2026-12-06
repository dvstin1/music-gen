# SPDX-License-Identifier: CC-BY-SA-4.0
# Copyright 2026 Dustin Massop
"""Trackside Farewell musical patterns: 70s Bob James fusion, SRV Texas blues & nylon outro."""
# pylint: disable=too-many-lines

from __future__ import annotations

import numpy as np

from groovebox import (
    ArticulationVoice,
    DoubleKickEngine,
    GlideBassNote,
    GlideBassSequencer,
    VelocityRoundRobinVoice,
    humanize_grid,
    render_choke_group,
    render_note_repeat,
)
from synth import (
    amp_cab_sim,
    effect_dotted_delay,
    effect_stereo_chorus,
    effect_tape_wobble,
    highpass_filter,
    lowpass_filter,
    make_mono_buffer,
    make_stereo_buffer,
    mix_into,
    parallel_drum_glue,
    soft_clip,
    stereo_reverb_swell,
    synth_80s_polysynth,
    synth_analog_strings,
    synth_atabaque_tom,
    synth_dusty_kick,
    synth_epiano_chord,
    synth_groovy_mid_bass,
    synth_hihat,
    synth_metal_guitar,
    synth_nylon_guitar,
    synth_room_snare_rim,
    synth_shaker,
    synth_sub_bass,
    transient_shaper,
)
from tracks.trackside_farewell.config import (
    BPM,
    HARMONY_TRACK,
    SAMPLE_RATE,
    SAMPLES_PER_BAR,
    TOTAL_BARS,
    TOTAL_SAMPLES,
    bar_to_sample,
    bass_root_at,
    chord_notes_at,
    freq_of,
    midi_to_freq,
    note_to_midi,
    step_duration_s,
    step_to_sample,
)

# ---------------------------------------------------------------------------
# 1. Drums & Groove Layer (Intro brushed hats -> Fusion pocket -> Toms -> Blues shuffle)
# ---------------------------------------------------------------------------


def _make_rock_kick(velocity: float = 1.0) -> np.ndarray:
    """Punchy Texas blues-rock acoustic kick drum."""
    base = synth_dusty_kick(
        duration=0.28,
        start_freq=145.0,
        end_freq=48.0,
        sweep_ms=38.0,
        sample_rate=SAMPLE_RATE,
    )
    return soft_clip(base * np.float32(0.95 + 0.12 * velocity), drive=1.55).astype(np.float32)


def _make_blues_snare(seed: int = 7102) -> np.ndarray:
    """Cracking Texas blues-rock snare with crisp snap and warm wood body."""
    raw = synth_room_snare_rim(duration=0.24, seed=seed, sample_rate=SAMPLE_RATE)
    return soft_clip(raw * np.float32(1.15), drive=1.65).astype(np.float32)


def render_drums_track() -> tuple[np.ndarray, np.ndarray]:
    """Render full 81-bar drums_groove stereo track and mono kick-trigger bus for sidechain."""
    # pylint: disable=too-many-locals,too-many-branches,too-many-statements
    drums = make_stereo_buffer(TOTAL_SAMPLES)
    kick_trigger = make_mono_buffer(TOTAL_SAMPLES)

    # Pre-built round-robin voices for organic human feel (zero machine-gun repeats)
    shaker_rr = VelocityRoundRobinVoice(
        synth_shaker(duration=0.068, velocity=0.92, seed=7001, sample_rate=SAMPLE_RATE),
        layers=4,
        pitch_cents=12.0,
        lpf_min_hz=4200.0,
        lpf_max_hz=14500.0,
        transient_snap=0.18,
        seed=7002,
        sample_rate=SAMPLE_RATE,
    )
    closed_hat_rr = VelocityRoundRobinVoice(
        synth_hihat(duration=0.052, is_open=False, velocity=0.88, seed=7003, sample_rate=SAMPLE_RATE),
        layers=4,
        pitch_cents=9.0,
        lpf_min_hz=5800.0,
        lpf_max_hz=15500.0,
        transient_snap=0.22,
        seed=7004,
        sample_rate=SAMPLE_RATE,
    )
    open_hat_raw = synth_hihat(
        duration=0.21, is_open=True, velocity=0.84, seed=7005, sample_rate=SAMPLE_RATE
    )
    fusion_kick = synth_dusty_kick(
        duration=0.30, start_freq=124.0, end_freq=45.0, sweep_ms=48.0, sample_rate=SAMPLE_RATE
    )
    fusion_snare = synth_room_snare_rim(duration=0.23, seed=7006, sample_rate=SAMPLE_RATE)
    snare_rr = VelocityRoundRobinVoice(
        fusion_snare,
        layers=4,
        pitch_cents=8.0,
        lpf_min_hz=3200.0,
        lpf_max_hz=12500.0,
        transient_snap=0.26,
        seed=7007,
        sample_rate=SAMPLE_RATE,
    )
    blues_snare_rr = VelocityRoundRobinVoice(
        _make_blues_snare(seed=7008),
        layers=4,
        pitch_cents=9.0,
        lpf_min_hz=4200.0,
        lpf_max_hz=14800.0,
        transient_snap=0.32,
        seed=7009,
        sample_rate=SAMPLE_RATE,
    )
    tom_low = synth_atabaque_tom(pitch_hz=104.0, duration=0.25, drive=1.45, seed=7010)
    tom_mid = synth_atabaque_tom(pitch_hz=142.0, duration=0.22, drive=1.45, seed=7011)
    tom_high = synth_atabaque_tom(pitch_hz=188.0, duration=0.20, drive=1.45, seed=7012)

    dk_engine = DoubleKickEngine(
        _make_rock_kick,
        left_vel_ratio=0.90,
        left_pitch_cents=-11.0,
        left_lpf_hz=10500.0,
        rapid_threshold_ms=165.0,
        stamina_drift_ms=2.0,
        stamina_vel_drop=0.05,
        seed=7020,
        sample_rate=SAMPLE_RATE,
    )

    hat_events: list[tuple[int, np.ndarray, float, float]] = []
    rock_kick_samples: list[int] = []
    rock_kick_vels: list[float] = []

    for bar_num in range(1, TOTAL_BARS + 1):
        b_idx = bar_num - 1
        b_start = bar_to_sample(b_idx)

        # ---- INTRO (Bars 1-11): Soft brushed hi-hats & shaker sunrise pulse ----
        if 1 <= bar_num <= 11:
            intro_gain = min(1.0, 0.30 + 0.08 * b_idx)
            brush_steps = (0, 2, 4, 6, 8, 10, 12, 14) if bar_num >= 3 else (0, 4, 8, 12)
            hum = humanize_grid(
                brush_steps,
                SAMPLES_PER_BAR,
                steps_per_bar=16,
                swing=0.55,
                jitter_ms=3.2,
                seed=7100 + bar_num,
                sample_rate=SAMPLE_RATE,
            )
            for idx_s, (off, vel_m) in enumerate(hum):
                hit = shaker_rr.hit(velocity=0.58 * vel_m)
                pan = 0.24 if (idx_s % 2 == 0) else 0.14
                mix_into(drums, hit, b_start + off, gain=0.26 * intro_gain * vel_m, pan=pan)
                if bar_num >= 5 and idx_s % 2 == 0:
                    hat_events.append(
                        (
                            b_start + off,
                            closed_hat_rr.hit(velocity=0.45 * vel_m),
                            0.18 * intro_gain * vel_m,
                            -0.20,
                        )
                    )
            # Soft pickup rim taps at Bar 11 leading into Section A1 pocket
            if bar_num == 11:
                for step_p, vel_p in ((10, 0.42), (12, 0.56), (14, 0.70)):
                    pos = b_start + step_to_sample(step_p)
                    mix_into(drums, snare_rr.hit(velocity=vel_p), pos, gain=0.42 * vel_p, pan=-0.06)

        # ---- SECTION A1 (Bars 12-25) & A2 (Bars 60-72): Bob James 70s Jazz-Fusion Pocket ----
        elif (12 <= bar_num <= 25) or (60 <= bar_num <= 72):
            is_a2 = bar_num >= 60
            sec_boost = 1.06 if is_a2 else 1.0
            rel_bar = (bar_num - 60) if is_a2 else (bar_num - 12)

            # Syncopated 70s fusion kick pattern (warm pocket, never mechanical 4-on-floor)
            kick_steps = [0, 7, 10] if (rel_bar % 2 == 0) else [0, 6, 10, 14]
            if rel_bar % 4 == 3:
                kick_steps = [0, 6, 10]
            k_hum = humanize_grid(
                kick_steps,
                SAMPLES_PER_BAR,
                steps_per_bar=16,
                swing=0.55,
                jitter_ms=2.2,
                seed=7200 + bar_num,
                sample_rate=SAMPLE_RATE,
            )
            for k_i, (off, vel_m) in enumerate(k_hum):
                g_k = (0.86 if k_i == 0 else 0.72) * vel_m * sec_boost
                mix_into(drums, fusion_kick, b_start + off, gain=g_k, pan=0.0)
                mix_into(kick_trigger, fusion_kick, b_start + off, gain=g_k)

            # Crisp rim-snare backbeat (beats 2 & 4) + subtle jazz-funk ghost notes
            snare_spec = [(4, 0.88), (7, 0.24), (9, 0.26), (12, 0.92), (15, 0.22)]
            s_hum = humanize_grid(
                [s for s, _ in snare_spec],
                SAMPLES_PER_BAR,
                steps_per_bar=16,
                swing=0.55,
                jitter_ms=2.8,
                seed=7300 + bar_num,
                sample_rate=SAMPLE_RATE,
            )
            for (off, vel_m), (_, base_v) in zip(s_hum, snare_spec):
                g_s = base_v * vel_m * 0.78 * sec_boost
                mix_into(drums, snare_rr.hit(velocity=base_v), b_start + off, gain=g_s, pan=-0.05)

            # Swung 16th/8th hi-hat + shaker groove with open-hat lift on step 14
            hat_steps = (0, 2, 4, 6, 8, 10, 12, 14)
            h_hum = humanize_grid(
                hat_steps,
                SAMPLES_PER_BAR,
                steps_per_bar=16,
                swing=0.55,
                jitter_ms=2.6,
                seed=7400 + bar_num,
                sample_rate=SAMPLE_RATE,
            )
            for idx_h, (off, vel_m) in enumerate(h_hum):
                st = hat_steps[idx_h]
                is_open = st == 14 and (rel_bar % 2 == 1)
                if is_open:
                    hat_events.append((b_start + off, open_hat_raw, 0.34 * vel_m * sec_boost, 0.24))
                else:
                    accent = 0.42 if (st % 4 == 0) else 0.28
                    hat_events.append(
                        (
                            b_start + off,
                            closed_hat_rr.hit(velocity=0.75 * vel_m),
                            accent * vel_m * sec_boost,
                            0.22,
                        )
                    )
                if idx_h % 2 == 1:
                    mix_into(
                        drums,
                        shaker_rr.hit(velocity=0.65 * vel_m),
                        b_start + off,
                        gain=0.22 * vel_m,
                        pan=-0.26,
                    )

            # Taste-ful 4-bar fusion tom turnaround fill on last 2 beats
            if rel_bar % 4 == 3:
                for st_t, tom_s, pan_t, g_t in (
                    (12, tom_high, -0.22, 0.48),
                    (13, tom_mid, 0.05, 0.50),
                    (14, tom_low, 0.26, 0.56),
                    (15, tom_low, 0.30, 0.62),
                ):
                    mix_into(drums, tom_s, b_start + step_to_sample(st_t), gain=g_t, pan=pan_t)

        # ---- BRIDGE (Bars 26-38): Driving Highway Groove & Rising Tom Fills ----
        elif 26 <= bar_num <= 38:
            br_rel = bar_num - 26
            energy = 0.85 + 0.25 * (br_rel / 12.0)

            # Driving 4-beat kick push as van accelerates toward the circuit
            kick_steps = [0, 4, 8, 10, 12] if br_rel >= 6 else [0, 6, 8, 14]
            k_hum = humanize_grid(
                kick_steps,
                SAMPLES_PER_BAR,
                steps_per_bar=16,
                swing=0.53,
                jitter_ms=2.0,
                seed=7500 + bar_num,
                sample_rate=SAMPLE_RATE,
            )
            for off, vel_m in k_hum:
                g_k = 0.84 * vel_m * energy
                mix_into(drums, fusion_kick, b_start + off, gain=g_k, pan=0.0)
                mix_into(kick_trigger, fusion_kick, b_start + off, gain=g_k)

            # Snare on 2 & 4 (with building density into Bar 38)
            for st_s in (4, 12):
                pos = b_start + step_to_sample(st_s)
                mix_into(drums, snare_rr.hit(velocity=0.92), pos, gain=0.76 * energy, pan=-0.04)

            # Driving 8th hats
            h_hum = humanize_grid(
                (0, 2, 4, 6, 8, 10, 12, 14),
                SAMPLES_PER_BAR,
                steps_per_bar=16,
                swing=0.53,
                jitter_ms=2.2,
                seed=7550 + bar_num,
                sample_rate=SAMPLE_RATE,
            )
            for off, vel_m in h_hum:
                hat_events.append(
                    (
                        b_start + off,
                        closed_hat_rr.hit(velocity=0.82 * vel_m),
                        0.34 * vel_m * energy,
                        0.22,
                    )
                )

            # Rising melodic tom fills every 2 bars + accelerating note-repeat build on Bars 37-38
            if br_rel in (3, 7, 9):
                for st_t, tom_s, pan_t, g_t in (
                    (8, tom_low, 0.28, 0.56),
                    (10, tom_low, 0.24, 0.62),
                    (12, tom_mid, 0.0, 0.68),
                    (13, tom_mid, -0.08, 0.72),
                    (14, tom_high, -0.22, 0.78),
                    (15, tom_high, -0.26, 0.84),
                ):
                    mix_into(drums, tom_s, b_start + step_to_sample(st_t), gain=g_t, pan=pan_t)

            if bar_num == 37:
                # 2-bar accelerating note-repeat tom/snare riser across Bars 37-38 into Trackside!
                riser_toms = render_note_repeat(
                    tom_mid,
                    SAMPLES_PER_BAR,
                    rate_stages=((2.0, "1/4"), (2.0, "1/8"), (2.0, "1/8T"), (1.5, "1/16")),
                    velocity_start=0.46,
                    velocity_end=1.05,
                    velocity_curve="exp",
                    pan=0.0,
                    pan_spread=0.35,
                    sample_rate=SAMPLE_RATE,
                )
                mix_into(drums, riser_toms, b_start, gain=0.76)
                riser_snare = render_note_repeat(
                    blues_snare_rr.hit(velocity=0.95),
                    SAMPLES_PER_BAR,
                    rate_stages=((2.0, "1/8"), (1.5, "1/16")),
                    velocity_start=0.52,
                    velocity_end=1.08,
                    velocity_curve="exp",
                    pan=-0.04,
                    sample_rate=SAMPLE_RATE,
                )
                mix_into(drums, riser_snare, bar_to_sample(37), gain=0.62)

        # ---- SECTION B (Bars 39-59): Driving Texas Blues-Rock Shuffle Groove ----
        elif 39 <= bar_num <= 59:
            b_rel = bar_num - 39
            # Shuffle kick placements routed through DoubleKickEngine
            k_grid = (0, 3, 6, 8, 11, 14) if (b_rel % 2 == 1) else (0, 6, 8, 10, 14)
            if b_rel in (11, 20):
                k_grid = (0, 4, 8, 10, 12, 14)
            k_hum = humanize_grid(
                k_grid,
                SAMPLES_PER_BAR,
                steps_per_bar=16,
                swing=0.58,
                jitter_ms=1.8,
                seed=7600 + bar_num,
                sample_rate=SAMPLE_RATE,
            )
            for idx_k, (off, vel_m) in enumerate(k_hum):
                pos = b_start + off
                vel_k = (0.98 if idx_k == 0 else 0.84) * vel_m
                rock_kick_samples.append(pos)
                rock_kick_vels.append(vel_k)

            # Heavy cracking Texas shuffle snare on beats 2 & 4 + swung ghost bounce
            s_spec = [(4, 1.02), (7, 0.30), (12, 1.05), (15, 0.34)]
            s_hum = humanize_grid(
                [s for s, _ in s_spec],
                SAMPLES_PER_BAR,
                steps_per_bar=16,
                swing=0.58,
                jitter_ms=2.2,
                seed=7650 + bar_num,
                sample_rate=SAMPLE_RATE,
            )
            for (off, vel_m), (_, base_v) in zip(s_hum, s_spec):
                mix_into(
                    drums,
                    blues_snare_rr.hit(velocity=base_v),
                    b_start + off,
                    gain=0.88 * base_v * vel_m,
                    pan=-0.04,
                )

            # Driving Texas shuffle hats (accented on beats, open lift on offbeat)
            shuf_steps = (0, 2, 3, 4, 6, 7, 8, 10, 11, 12, 14, 15)
            h_hum = humanize_grid(
                shuf_steps,
                SAMPLES_PER_BAR,
                steps_per_bar=16,
                swing=0.58,
                jitter_ms=2.0,
                seed=7700 + bar_num,
                sample_rate=SAMPLE_RATE,
            )
            for idx_h, (off, vel_m) in enumerate(h_hum):
                st = shuf_steps[idx_h]
                if st in (6, 14) and (b_rel % 2 == 0):
                    hat_events.append((b_start + off, open_hat_raw, 0.38 * vel_m, 0.26))
                else:
                    g_h = 0.44 if (st % 4 == 0) else 0.26
                    hat_events.append(
                        (
                            b_start + off,
                            closed_hat_rr.hit(velocity=0.85 * vel_m),
                            g_h * vel_m,
                            0.24,
                        )
                    )

            # Energetic blues-rock tom fills every 4 bars & climax Bar 59
            if b_rel in (3, 7, 11, 15, 20):
                fill_notes = (
                    (10, tom_high, -0.24, 0.62),
                    (12, tom_mid, 0.0, 0.70),
                    (13, tom_mid, 0.08, 0.68),
                    (14, tom_low, 0.24, 0.78),
                    (15, tom_low, 0.28, 0.84),
                )
                for st_t, tom_s, pan_t, g_t in fill_notes:
                    mix_into(drums, tom_s, b_start + step_to_sample(st_t), gain=g_t, pan=pan_t)

        # ---- SECTION C (Bars 73-74): Gentle final groove tail faded by LockState ----
        elif bar_num in (73, 74):
            tail_g = 0.65 if bar_num == 73 else 0.32
            mix_into(drums, fusion_kick, b_start, gain=0.68 * tail_g, pan=0.0)
            mix_into(kick_trigger, fusion_kick, b_start, gain=0.68 * tail_g)
            mix_into(
                drums,
                snare_rr.hit(velocity=0.62),
                b_start + step_to_sample(4),
                gain=0.45 * tail_g,
                pan=-0.05,
            )
            for st_h in (0, 2, 4, 6, 8, 10, 12, 14):
                mix_into(
                    drums,
                    shaker_rr.hit(velocity=0.5),
                    b_start + step_to_sample(st_h),
                    gain=0.18 * tail_g,
                    pan=0.18,
                )

    # Render Section B DoubleKickEngine hits into both drums and kick_trigger
    if rock_kick_samples:
        dk_buf = dk_engine.render_hits(
            rock_kick_samples, TOTAL_SAMPLES, velocities=rock_kick_vels, pan=0.0
        )
        drums += dk_buf * np.float32(0.95)
        kick_trigger += (0.5 * (dk_buf[:, 0] + dk_buf[:, 1])) * np.float32(0.95)

    # Choke-group open/closed hi-hats cleanly so closed hats clamp open-hat shimmer
    if hat_events:
        choked_hats = render_choke_group(
            hat_events, TOTAL_SAMPLES, choke_fade_ms=4.5, sample_rate=SAMPLE_RATE
        )
        drums += choked_hats

    # Studio drum bus processing: transient snap + New York parallel compression glue
    drums = transient_shaper(
        drums, attack_boost=0.28, sustain_cut=0.16, fast_ms=3.2, slow_ms=38.0, sample_rate=SAMPLE_RATE
    )
    drums = parallel_drum_glue(
        drums,
        threshold_db=-17.5,
        ratio=4.0,
        wet=0.28,
        attack_ms=6.0,
        release_ms=72.0,
        sample_rate=SAMPLE_RATE,
    )
    return drums.astype(np.float32), kick_trigger.astype(np.float32)


# ---------------------------------------------------------------------------
# 2. Sub-Bass (<120 Hz Mono) & Syncopated Fusion / Texas Blues Mid-Bass
# ---------------------------------------------------------------------------


def render_bass_tracks() -> tuple[np.ndarray, np.ndarray]:
    """Render strictly-mono sub_bass (<120 Hz) and groovy mid_bass (120-650 Hz)."""
    # pylint: disable=too-many-locals,too-many-branches,too-many-statements
    sub_notes: list[GlideBassNote] = []
    mid_buf = make_stereo_buffer(TOTAL_SAMPLES)
    sub_direct = make_mono_buffer(TOTAL_SAMPLES)

    for bar_num in range(1, TOTAL_BARS + 1):
        b_idx = bar_num - 1
        b_start = bar_to_sample(b_idx)
        base_step = b_idx * 16
        root_name = bass_root_at(bar_num)
        root_midi = note_to_midi(root_name)
        fifth_midi = root_midi + 7
        oct_midi = root_midi + 12
        flat7_midi = root_midi + 10
        maj3_midi = root_midi + 4
        min3_midi = root_midi + 3

        # Intro Bars 1-7: silent (Rhodes + brushed hats only); Bars 8-11: soft warm root swells
        if 1 <= bar_num <= 7:
            continue
        if 8 <= bar_num <= 11:
            swell_v = 0.42 + 0.14 * (bar_num - 8)
            sub_notes.append(
                GlideBassNote(
                    step=base_step + 0.0,
                    note=midi_to_freq(root_midi),
                    duration_steps=14.0,
                    velocity=swell_v,
                    glide_ms=42.0,
                )
            )
            mid_sig = synth_groovy_mid_bass(
                midi_to_freq(oct_midi),
                duration=step_duration_s(12.0),
                cutoff_hz=440.0,
                sample_rate=SAMPLE_RATE,
            )
            mix_into(mid_buf, mid_sig, b_start, gain=0.22 * swell_v)
            continue

        # Section C Bars 75-81: completely silent for solo classical nylon guitar
        if bar_num >= 75:
            continue

        # Section C Bars 73-74: gentle sustained root fade-out (shaped by LockState)
        if bar_num in (73, 74):
            fade_v = 0.64 if bar_num == 73 else 0.34
            sub_notes.append(
                GlideBassNote(
                    step=base_step + 0.0,
                    note=midi_to_freq(root_midi),
                    duration_steps=14.0,
                    velocity=fade_v,
                    glide_ms=35.0,
                )
            )
            mid_sig = synth_groovy_mid_bass(
                midi_to_freq(oct_midi),
                duration=step_duration_s(10.0),
                cutoff_hz=480.0,
                sample_rate=SAMPLE_RATE,
            )
            mix_into(mid_buf, mid_sig, b_start, gain=0.28 * fade_v)
            continue

        # ---- SECTION B (Bars 39-59): Driving Texas Blues-Rock Shuffle Walking/Octave Bass ----
        if 39 <= bar_num <= 59:
            # Classic SRV-style driving shuffle bassline: root -> 3rd -> 5th -> 6th -> b7 -> 5th
            sixth_midi = root_midi + 9
            blues_pattern = (
                (0, root_midi, 2.2, 1.00, 18.0, 0.0),
                (3, root_midi, 1.4, 0.78, 12.0, 0.0),
                (4, maj3_midi, 2.0, 0.88, 22.0, 0.0),
                (6, fifth_midi, 1.8, 0.92, 18.0, 0.0),
                (8, sixth_midi, 2.0, 0.90, 20.0, 0.0),
                (10, flat7_midi, 1.8, 0.94, 20.0, 0.0),
                (12, fifth_midi, 2.0, 0.88, 18.0, 0.0),
                (14, oct_midi - 12 if (bar_num % 2 == 0) else min3_midi, 1.8, 0.85, 24.0, 0.0),
            )
            for st_b, m_note, dur_st, vel_b, g_ms, sc_st in blues_pattern:
                # Keep sub-bass in deep fundamental register (D1-C2: MIDI 26..40)
                sub_m = m_note
                while sub_m > 43:
                    sub_m -= 12
                sub_notes.append(
                    GlideBassNote(
                        step=base_step + float(st_b),
                        note=midi_to_freq(sub_m),
                        duration_steps=dur_st,
                        velocity=vel_b * 0.95,
                        glide_ms=g_ms,
                        scoop_st=sc_st,
                    )
                )
                mid_m = sub_m + 12
                pos = b_start + step_to_sample(st_b)
                mid_sig = synth_groovy_mid_bass(
                    midi_to_freq(mid_m),
                    duration=step_duration_s(dur_st),
                    cutoff_hz=760.0,
                    sample_rate=SAMPLE_RATE,
                )
                mix_into(mid_buf, mid_sig, pos, gain=0.58 * vel_b)
            continue

        # ---- SECTION A1 (12-25), BRIDGE (26-38), SECTION A2 (60-72): Bob James Fusion Bass ----
        is_bridge = 26 <= bar_num <= 38
        is_a2 = bar_num >= 60
        pop_boost = 1.08 if is_a2 else (1.02 if is_bridge else 1.0)

        # Syncopated 70s jazz-fusion slap/fingered bassline with octave pops & slides
        if is_bridge:
            fusion_steps = (
                (0, root_midi, 3.2, 0.96, 28.0, 0.0),
                (4, fifth_midi, 2.2, 0.82, 24.0, 0.0),
                (6, oct_midi, 1.8, 0.90, 22.0, 5.0),
                (8, root_midi, 2.4, 0.92, 26.0, 0.0),
                (11, flat7_midi, 2.0, 0.84, 24.0, 0.0),
                (14, fifth_midi, 1.8, 0.88, 22.0, 0.0),
            )
        elif bar_num % 2 == 0:
            fusion_steps = (
                (0, root_midi, 3.5, 0.96, 26.0, 0.0),
                (6, oct_midi, 1.5, 0.92, 20.0, 7.0),
                (8, fifth_midi, 2.2, 0.84, 24.0, 0.0),
                (10, root_midi, 2.6, 0.94, 22.0, 0.0),
                (14, oct_midi, 1.6, 0.90, 28.0, 0.0),
            )
        else:
            fusion_steps = (
                (0, root_midi, 2.8, 0.96, 26.0, 0.0),
                (3, fifth_midi, 2.0, 0.78, 22.0, 0.0),
                (7, root_midi, 2.4, 0.90, 24.0, 0.0),
                (10, oct_midi, 1.8, 0.94, 20.0, 5.0),
                (13, flat7_midi, 2.4, 0.84, 30.0, 0.0),
            )

        for st_b, m_note, dur_st, vel_b, g_ms, sc_st in fusion_steps:
            # Sub fundamental strictly anchored in low octave (<= 98 Hz)
            sub_m = root_midi if (m_note - root_midi) >= 10 else m_note
            while sub_m > 43:
                sub_m -= 12
            sub_notes.append(
                GlideBassNote(
                    step=base_step + float(st_b),
                    note=midi_to_freq(sub_m),
                    duration_steps=dur_st,
                    velocity=vel_b * 0.92 * pop_boost,
                    glide_ms=g_ms,
                    scoop_st=sc_st if m_note == oct_midi else 0.0,
                    scoop_ms=36.0,
                )
            )
            # Direct clean sub anchor on bar downbeats for solid weight
            if st_b == 0:
                sub_hit = synth_sub_bass(
                    midi_to_freq(sub_m),
                    duration=step_duration_s(dur_st),
                    attack_s=0.008,
                    punch_start_hz=88.0,
                    punch_ms=20.0,
                    sample_rate=SAMPLE_RATE,
                )
                mix_into(sub_direct, sub_hit, b_start, gain=0.34 * pop_boost)

            # Slap/fingered mid-bass articulation (120-650 Hz) with crisp octave pops
            is_pop = m_note >= oct_midi
            mid_m = m_note + 12 if m_note < 40 else m_note
            slide_to = midi_to_freq(mid_m + 2) if (st_b == 14 and bar_num % 4 == 0) else None
            mid_sig = synth_groovy_mid_bass(
                midi_to_freq(mid_m),
                duration=step_duration_s(dur_st),
                slide_to_freq=slide_to,
                cutoff_hz=720.0 if is_pop else 560.0,
                sample_rate=SAMPLE_RATE,
            )
            mix_into(
                mid_buf,
                mid_sig,
                b_start + step_to_sample(st_b),
                gain=(0.56 if is_pop else 0.46) * vel_b * pop_boost,
            )

    # Render continuous phase-accurate gliding sub-bass via GlideBassSequencer
    glide_seq = GlideBassSequencer(
        SAMPLES_PER_BAR,
        steps_per_bar=16,
        default_glide_ms=28.0,
        punch_hz=88.0,
        punch_ms=18.0,
        sub_cutoff_hz=115.0,
        harmonics_mix=0.06,
        drive=1.18,
        sample_rate=SAMPLE_RATE,
    )
    sub_glided_stereo = glide_seq.render_sub(sub_notes, bars=TOTAL_BARS)
    # Enforce 100% strict mono below 118 Hz on sub_bass
    sub_mono = (
        0.5 * (sub_glided_stereo[:, 0] + sub_glided_stereo[:, 1]) * np.float32(0.82)
        + sub_direct * np.float32(0.55)
    ).astype(np.float32)
    sub_mono = lowpass_filter(
        highpass_filter(sub_mono, 28.0, order=2, sample_rate=SAMPLE_RATE),
        116.0,
        order=4,
        sample_rate=SAMPLE_RATE,
    )
    sub_stereo = np.column_stack((sub_mono, sub_mono)).astype(np.float32)

    # Carve mid_bass cleanly above 120 Hz and below 680 Hz so sub stays spotless
    mid_clean = lowpass_filter(
        highpass_filter(mid_buf, 122.0, order=3, sample_rate=SAMPLE_RATE),
        680.0,
        order=3,
        sample_rate=SAMPLE_RATE,
    )
    mid_clean = soft_clip(mid_clean, drive=1.22).astype(np.float32)
    return sub_stereo, mid_clean


# ---------------------------------------------------------------------------
# Shared Catchy 4-Bar F Major Pentatonic Yacht-Soul Hook (F, G, A, C, D Only)
# ---------------------------------------------------------------------------

F_MAJOR_PENTATONIC_CLASSES: frozenset[str] = frozenset({"F", "G", "A", "C", "D"})

# Core 4-bar call-and-response melody over Fmaj7 -> Dm7 -> Bbmaj7 -> Csus4 / C:
#   Tuple format: (bar_in_4, step, note_name, dur_steps, gain)
#   Strictly consonant F Major Pentatonic intervals (stepwise warmth + uplifting 5th/6th leaps)
#   with open breathing space on Bars 1 & 3 for the brass/synth response.
CORE_PENTATONIC_HOOK: tuple[tuple[int, float, str, float, float], ...] = (
    # Bar 0 (Fmaj7): Bright singing call ascending A4 -> C5 -> D5 -> C5
    (0, 0.0, "A4", 3.0, 0.48),
    (0, 3.0, "C5", 3.0, 0.52),
    (0, 6.0, "D5", 4.0, 0.56),
    (0, 10.0, "C5", 3.2, 0.48),
    # Bar 1 (Dm7): Warm stepwise settle A4 -> G4 -> F4 (open space steps 10..16 for brass answer)
    (1, 0.0, "A4", 3.8, 0.50),
    (1, 4.0, "G4", 2.0, 0.44),
    (1, 6.0, "F4", 4.0, 0.50),
    # Bar 2 (Bbmaj7): Uplifting major-6th leap F4 -> D5 -> C5 -> A4
    (2, 0.0, "F4", 2.4, 0.46),
    (2, 2.5, "D5", 4.5, 0.56),
    (2, 7.0, "C5", 3.0, 0.50),
    (2, 10.0, "A4", 3.8, 0.50),
    # Bar 3 (Csus4 / C): Singing dominant lift G4 -> A4 -> C5 (open space steps 11..16 for answer)
    (3, 0.0, "G4", 3.8, 0.48),
    (3, 4.0, "A4", 2.4, 0.46),
    (3, 6.5, "C5", 4.5, 0.54),
)

# Warm brass/synth call-and-response answers sitting cleanly inside the Bar 1 & Bar 3 pockets
BRASS_RESPONSE_HOOK: tuple[tuple[int, float, str, float, float], ...] = (
    (1, 10.0, "A4", 2.0, 0.34),
    (1, 12.0, "C5", 3.4, 0.38),
    (3, 11.0, "G4", 1.8, 0.34),
    (3, 13.0, "A4", 1.4, 0.36),
    (3, 14.5, "C5", 1.5, 0.40),
)

# Bridge (Bars 26-38) clean rising F Major Pentatonic anticipation: C -> D -> F -> G -> A
BRIDGE_PENTATONIC_CLIMB: dict[int, tuple[tuple[float, str, float, float], ...]] = {
    26: ((0.0, "C5", 5.0, 0.44), (8.0, "D5", 4.5, 0.46)),
    27: ((0.0, "C5", 4.5, 0.44), (8.0, "G4", 4.0, 0.42), (12.0, "C5", 3.5, 0.46)),
    28: ((0.0, "D5", 5.0, 0.48), (8.0, "C5", 3.5, 0.44), (12.0, "D5", 3.5, 0.48)),
    29: ((0.0, "F5", 5.5, 0.50), (8.0, "C5", 4.5, 0.46)),
    30: ((0.0, "D5", 4.5, 0.48), (6.0, "F5", 5.5, 0.52)),
    31: ((0.0, "G5", 5.5, 0.52), (8.0, "F5", 4.5, 0.48)),
    32: ((0.0, "G5", 4.5, 0.50), (6.0, "F5", 4.0, 0.48), (10.0, "D5", 4.5, 0.48)),
    33: ((0.0, "F5", 5.5, 0.52), (8.0, "G5", 5.5, 0.54)),
    34: ((0.0, "F5", 4.5, 0.50), (6.0, "G5", 6.0, 0.54)),
    35: ((0.0, "G5", 4.5, 0.52), (6.0, "A5", 6.0, 0.56)),
    36: ((0.0, "F5", 3.5, 0.52), (4.0, "G5", 4.0, 0.54), (8.0, "A5", 6.0, 0.58)),
    37: ((0.0, "G5", 4.5, 0.56), (6.0, "A5", 8.0, 0.60)),
    38: ((0.0, "A5", 8.0, 0.60),),
}

# ---------------------------------------------------------------------------
# 3. Warm 1970s Yacht-Soul Fender Rhodes Electric Piano
# ---------------------------------------------------------------------------


def _hook_notes_for_bar_in_4(
    bar_in_4: int,
) -> tuple[tuple[float, str, float, float], ...]:
    """Return the Rhodes F Major Pentatonic hook events for cycle bar_in_4 in 0..3."""
    return tuple(
        (st, note_n, dur_st, g_n)
        for b4, st, note_n, dur_st, g_n in CORE_PENTATONIC_HOOK
        if b4 == bar_in_4
    )


def render_rhodes_track() -> np.ndarray:
    """Render warm Yacht-Soul Fender Rhodes chords, 4-bar pentatonic hook & sunrise voicings."""
    # pylint: disable=too-many-locals,too-many-branches,too-many-statements
    buf = make_stereo_buffer(TOTAL_SAMPLES)

    # Gentle sunrise lift phrase for Intro Bars 9-11 leading cleanly into Section A1 downbeat
    intro_lift_notes: dict[int, tuple[tuple[float, str, float, float], ...]] = {
        9: ((0.0, "A4", 4.0, 0.46), (4.0, "C5", 4.0, 0.50), (8.0, "D5", 5.0, 0.52)),
        10: ((0.0, "D5", 4.5, 0.50), (6.0, "C5", 4.0, 0.48), (10.0, "A4", 4.5, 0.46)),
        11: ((0.0, "G4", 4.5, 0.48), (6.0, "A4", 3.5, 0.50), (10.0, "C5", 5.0, 0.54)),
    }

    for bar_num in range(1, TOTAL_BARS + 1):
        if bar_num >= 75:
            continue
        b_idx = bar_num - 1
        b_start = bar_to_sample(b_idx)
        c_freqs = [freq_of(n) for n in chord_notes_at(bar_num)]

        if 1 <= bar_num <= 11:
            # Intro: Warm sustained Yacht-Soul Rhodes chords + singable 4-bar F Major Pentatonic hook
            chord_sig = synth_epiano_chord(
                c_freqs, duration=step_duration_s(15.5), cutoff_hz=2350.0, sample_rate=SAMPLE_RATE
            )
            mix_into(buf, chord_sig, b_start, gain=0.64)
            mel_events = (
                _hook_notes_for_bar_in_4((bar_num - 1) % 4)
                if bar_num <= 8
                else intro_lift_notes[bar_num]
            )
            for st_m, note_m, dur_m, g_m in mel_events:
                bell = synth_epiano_chord(
                    (freq_of(note_m),),
                    duration=step_duration_s(dur_m),
                    cutoff_hz=2950.0,
                    sample_rate=SAMPLE_RATE,
                )
                pos = b_start + int(round((st_m / 16.0) * SAMPLES_PER_BAR))
                mix_into(buf, bell, pos, gain=g_m * 0.92, pan=0.14)

        elif (12 <= bar_num <= 25) or (60 <= bar_num <= 72):
            # Section A1 & A2: Warm syncopated Yacht-Soul Rhodes comping + memorable 4-bar hook!
            is_a2 = bar_num >= 60
            rel_bar = (bar_num - 60) if is_a2 else (bar_num - 12)
            g_scale = 1.06 if is_a2 else 1.0
            comp_hits = (
                ((0, 5.4, 0.58), (6, 3.6, 0.48), (10, 4.8, 0.54))
                if (rel_bar % 2 == 0)
                else ((0, 4.6, 0.56), (6, 3.0, 0.46), (10, 3.4, 0.50))
            )
            c_hum = humanize_grid(
                [st for st, _, _ in comp_hits],
                SAMPLES_PER_BAR,
                steps_per_bar=16,
                swing=0.55,
                jitter_ms=3.0,
                seed=7800 + bar_num,
                sample_rate=SAMPLE_RATE,
            )
            for (off, vel_m), (_, dur_st, g_c) in zip(c_hum, comp_hits):
                sig = synth_epiano_chord(
                    c_freqs,
                    duration=step_duration_s(dur_st),
                    cutoff_hz=2600.0 if is_a2 else 2420.0,
                    sample_rate=SAMPLE_RATE,
                )
                mix_into(buf, sig, b_start + off, gain=g_c * vel_m * g_scale)

            # Repeating 4-bar F Major Pentatonic Rhodes call motif (Bars 12-23 & Bars 60-71)
            if rel_bar < 12:
                bar_in_4 = rel_bar % 4
                for st_m, note_m, dur_m, g_m in _hook_notes_for_bar_in_4(bar_in_4):
                    hz = freq_of(note_m)
                    # Gentle octave sparkle on the golden-hour A2 reprise
                    mel_freqs = (hz, hz * 2.0) if (is_a2 and hz < 520.0) else (hz,)
                    mel = synth_epiano_chord(
                        mel_freqs,
                        duration=step_duration_s(dur_m),
                        cutoff_hz=3150.0 if is_a2 else 2900.0,
                        sample_rate=SAMPLE_RATE,
                    )
                    pos = b_start + int(round((st_m / 16.0) * SAMPLES_PER_BAR))
                    mix_into(buf, mel, pos, gain=g_m * (0.94 if is_a2 else 0.86), pan=-0.12)
            elif bar_num in (24, 25, 72):
                # Warm soulful turnaround tag into Bridge (24-25) or Section C (72)
                tag = (
                    ((0.0, "A4", 4.0, 0.48), (6.0, "C5", 4.5, 0.50), (11.0, "A4", 4.0, 0.46))
                    if bar_num == 24
                    else ((0.0, "G4", 4.5, 0.48), (6.0, "A4", 4.0, 0.50), (10.5, "C5", 4.5, 0.52))
                )
                for st_m, note_m, dur_m, g_m in tag:
                    mel = synth_epiano_chord(
                        (freq_of(note_m),),
                        duration=step_duration_s(dur_m),
                        cutoff_hz=2950.0,
                        sample_rate=SAMPLE_RATE,
                    )
                    pos = b_start + int(round((st_m / 16.0) * SAMPLES_PER_BAR))
                    mix_into(buf, mel, pos, gain=g_m * 0.88, pan=-0.10)

        elif 26 <= bar_num <= 38:
            # Bridge: Clean rising Rhodes chords + F Major Pentatonic climb (C -> D -> F -> G -> A)
            cut = 2250.0 + 950.0 * ((bar_num - 26) / 12.0)
            sig1 = synth_epiano_chord(
                c_freqs, duration=step_duration_s(9.5), cutoff_hz=cut, sample_rate=SAMPLE_RATE
            )
            sig2 = synth_epiano_chord(
                c_freqs, duration=step_duration_s(6.0), cutoff_hz=cut * 1.08, sample_rate=SAMPLE_RATE
            )
            mix_into(buf, sig1, b_start, gain=0.56)
            mix_into(buf, sig2, b_start + step_to_sample(10), gain=0.46)
            for st_m, note_m, dur_m, g_m in BRIDGE_PENTATONIC_CLIMB.get(bar_num, ()):
                mel = synth_epiano_chord(
                    (freq_of(note_m),),
                    duration=step_duration_s(dur_m),
                    cutoff_hz=min(3400.0, cut + 650.0),
                    sample_rate=SAMPLE_RATE,
                )
                pos = b_start + int(round((st_m / 16.0) * SAMPLES_PER_BAR))
                mix_into(buf, mel, pos, gain=g_m * 0.82, pan=0.12)

        elif 39 <= bar_num <= 59:
            # Section B: Tucked-back warm gritty electric-piano/organ shuffle chops under SRV solo
            for st_b, dur_b, g_b in ((0, 3.0, 0.36), (6, 2.5, 0.30), (10, 3.2, 0.34)):
                sig = synth_epiano_chord(
                    c_freqs[:4],
                    duration=step_duration_s(dur_b),
                    cutoff_hz=2100.0,
                    sample_rate=SAMPLE_RATE,
                )
                mix_into(buf, sig, b_start + step_to_sample(st_b), gain=g_b, pan=-0.18)

        elif bar_num in (73, 74):
            # Section C fade-out bars (shaped cleanly by LockState)
            g_tail = 0.58 if bar_num == 73 else 0.34
            sig = synth_epiano_chord(
                c_freqs, duration=step_duration_s(15.0), cutoff_hz=2050.0, sample_rate=SAMPLE_RATE
            )
            mix_into(buf, sig, b_start, gain=g_tail)

    # Signature 1970s Rhodes stereo chorus + gentle vintage analog tape wobble
    buf = effect_stereo_chorus(buf, rate=0.52, depth_ms=3.2, mix=0.42, sample_rate=SAMPLE_RATE)
    buf = effect_tape_wobble(
        buf, wow_rate=0.38, wow_depth=0.0014, flutter_rate=4.8, flutter_depth=0.00035, sample_rate=SAMPLE_RATE
    )
    buf = highpass_filter(buf, 135.0, order=2, sample_rate=SAMPLE_RATE)
    return buf.astype(np.float32)


# ---------------------------------------------------------------------------
# 4. Warm Yacht-Soul Brass Call-and-Response & Bridge Analog String Swells
# ---------------------------------------------------------------------------


def _mix_horn_notes(  # pylint: disable=too-many-arguments
    buf: np.ndarray,
    b_start: int,
    events: tuple[tuple[float, str, float, float], ...],
    *,
    velocity: float,
    cutoff_hz: float,
    gain_scale: float,
    pan: float,
) -> None:
    """Mix warm octave-doubled pentatonic horn/synth notes into stereo buffer."""
    for st_s, note_s, dur_s, g_s in events:
        hz = freq_of(note_s)
        horn = synth_80s_polysynth(
            (hz * 0.5, hz),
            duration=step_duration_s(dur_s),
            velocity=velocity,
            sample_rate=SAMPLE_RATE,
        )
        horn = lowpass_filter(horn, cutoff_hz, order=2, sample_rate=SAMPLE_RATE)
        pos = b_start + int(round((st_s / 16.0) * SAMPLES_PER_BAR))
        mix_into(buf, horn, pos, gain=g_s * gain_scale, pan=pan)


def render_brass_strings_track() -> np.ndarray:
    """Render F Major Pentatonic brass call-and-response hooks (A1/A2) & rising strings (Bridge)."""
    # pylint: disable=too-many-locals
    buf = make_stereo_buffer(TOTAL_SAMPLES)
    resp_by_bar: dict[int, tuple[tuple[float, str, float, float], ...]] = {
        b4: tuple((st, n, d, g) for bb, st, n, d, g in BRASS_RESPONSE_HOOK if bb == b4)
        for b4 in range(4)
    }

    for bar_num in range(1, TOTAL_BARS + 1):
        b_idx = bar_num - 1
        b_start = bar_to_sample(b_idx)
        c_freqs = [freq_of(n) for n in chord_notes_at(bar_num)]

        # Section A1 (Bars 12-25): Warm 4-bar call-and-response brass answers in the open spaces!
        if 12 <= bar_num <= 25:
            rel = bar_num - 12
            if rel < 12:
                _mix_horn_notes(
                    buf, b_start, resp_by_bar[rel % 4],
                    velocity=0.80, cutoff_hz=2450.0, gain_scale=1.0, pan=0.20,
                )
            elif bar_num == 25:
                _mix_horn_notes(
                    buf, b_start, ((8.0, "G4", 2.4, 0.34), (11.0, "A4", 2.0, 0.36), (13.5, "C5", 2.2, 0.40)),
                    velocity=0.84, cutoff_hz=2600.0, gain_scale=1.0, pan=0.18,
                )

        # Bridge (Bars 26-38): Lush consonant analog strings + rising F Major Pentatonic brass lift
        elif 26 <= bar_num <= 38:
            br_u = (bar_num - 26) / 12.0
            str_sig = synth_analog_strings(
                c_freqs[:3],
                duration=step_duration_s(16.2),
                cutoff_hz=1400.0 + 1650.0 * br_u,
                sample_rate=SAMPLE_RATE,
            )
            mix_into(buf, str_sig, b_start, gain=0.34 + 0.30 * br_u)
            if bar_num >= 34:
                _mix_horn_notes(
                    buf, b_start, BRIDGE_PENTATONIC_CLIMB.get(bar_num, ()),
                    velocity=0.86, cutoff_hz=2850.0, gain_scale=0.64, pan=-0.18,
                )

        # Section A2 (Bars 60-72): Golden-hour triumphant strings bloom + joyful call-and-response brass
        elif 60 <= bar_num <= 72:
            rel = bar_num - 60
            str_sig = synth_analog_strings(
                c_freqs[:3],
                duration=step_duration_s(16.2),
                cutoff_hz=2250.0,
                sample_rate=SAMPLE_RATE,
            )
            mix_into(buf, str_sig, b_start, gain=0.36)
            if rel < 12:
                _mix_horn_notes(
                    buf, b_start, resp_by_bar[rel % 4],
                    velocity=0.84, cutoff_hz=2750.0, gain_scale=1.06, pan=0.22,
                )
            elif bar_num == 72:
                horn = synth_80s_polysynth(
                    (freq_of("G4") * 0.5, freq_of("G4"), freq_of("C5")),
                    duration=step_duration_s(6.0),
                    velocity=0.76,
                    sample_rate=SAMPLE_RATE,
                )
                horn = lowpass_filter(horn, 2350.0, order=2, sample_rate=SAMPLE_RATE)
                mix_into(buf, horn, b_start + step_to_sample(8), gain=0.34, pan=0.16)

    buf = highpass_filter(buf, 170.0, order=2, sample_rate=SAMPLE_RATE)
    buf = stereo_reverb_swell(buf, wet_curve=0.20, feedback=0.72, damp=0.48, sample_rate=SAMPLE_RATE)
    return buf.astype(np.float32)


# ---------------------------------------------------------------------------
# 5. Stevie Ray Vaughan-Inspired Texas Blues-Rock Overdriven Lead Guitar
# ---------------------------------------------------------------------------


def render_srv_lead_guitar_track() -> np.ndarray:
    """Render Section B (Bars 39-59) Texas blues-rock SRV lead solo with bends & tube amp."""
    # pylint: disable=too-many-locals
    dry = make_mono_buffer(TOTAL_SAMPLES)

    lead_voice = ArticulationVoice(
        synth_metal_guitar,
        default_articulation="open",
        chord_mode="single",
        alternate_picking=True,
        force_down_on_accent=True,
        tuning_cents=0.0,
        micro_detune_cents=2.4,
        seed=7901,
        sample_rate=SAMPLE_RATE,
    )
    double_stop_voice = ArticulationVoice(
        synth_metal_guitar,
        default_articulation="accent",
        chord_mode="fifth",
        alternate_picking=True,
        force_down_on_accent=True,
        tuning_cents=0.0,
        micro_detune_cents=3.0,
        seed=7902,
        sample_rate=SAMPLE_RATE,
    )

    # Expressive 21-bar SRV-style D Blues / Mixolydian solo phrases:
    #   Tuple format: (bar_num, step, note, dur_steps, articulation, vel, bend_st, vib_depth, double_stop)
    solo_phrases: tuple[tuple[int, float, str, float, str, float, float, float, bool], ...] = (
        # Bar 38 beat 4 pickup lick slamming into Trackside Adrenaline
        (38, 12.0, "A3", 1.5, "accent", 0.92, 0.0, 0.0, False),
        (38, 13.5, "C4", 1.2, "open", 0.95, 0.5, 0.0, False),
        (38, 14.8, "D4", 1.5, "accent", 1.02, 0.0, 0.0, False),
        # Phrase 1 (Bars 39-42, D7#9 -> D7): Bold Texas opener with whole-step G4->A4 bend
        (39, 0.0, "F4", 2.0, "accent", 1.05, 0.5, 0.16, False),
        (39, 2.2, "G4", 4.2, "open", 1.08, 2.0, 0.34, False),
        (39, 7.0, "F4", 1.6, "open", 0.92, 0.4, 0.0, False),
        (39, 9.0, "D4", 3.5, "accent", 1.00, 0.0, 0.28, False),
        (40, 2.0, "C4", 1.4, "open", 0.88, 0.0, 0.0, False),
        (40, 3.6, "D4", 2.2, "accent", 1.02, 0.0, 0.22, True),
        (40, 6.5, "F4", 1.8, "open", 0.96, 0.5, 0.0, False),
        (40, 8.8, "Ab4", 1.6, "slide", 0.98, 0.0, 0.0, False),
        (40, 10.6, "G4", 2.0, "open", 0.94, 0.0, 0.20, False),
        (40, 13.0, "F4", 2.6, "open", 0.92, 0.4, 0.22, False),
        (41, 0.0, "D4", 4.5, "accent", 1.06, 0.0, 0.32, False),
        (41, 8.0, "A4", 2.0, "accent", 1.04, 0.0, 0.18, True),
        (41, 10.5, "C5", 2.2, "open", 1.02, 1.0, 0.22, False),
        (41, 13.2, "A4", 2.5, "open", 0.96, 0.0, 0.24, False),
        (42, 0.0, "G4", 3.8, "open", 1.04, 2.0, 0.36, False),
        (42, 4.5, "F4", 1.8, "open", 0.92, 0.5, 0.0, False),
        (42, 6.8, "D4", 3.8, "accent", 1.00, 0.0, 0.28, False),
        # Phrase 2 (Bars 43-46, G9 -> G9 -> D7#9 -> D7): Singing IV-chord double-stops & bends
        (43, 0.0, "G4", 2.2, "accent", 1.06, 0.0, 0.18, True),
        (43, 2.5, "Bb4", 2.0, "open", 1.00, 1.0, 0.20, False),
        (43, 5.0, "C5", 4.2, "accent", 1.10, 2.0, 0.38, False),
        (43, 10.0, "Bb4", 1.8, "open", 0.94, 0.5, 0.0, False),
        (43, 12.2, "G4", 3.2, "open", 0.98, 0.0, 0.30, False),
        (44, 2.0, "F4", 1.8, "open", 0.92, 0.0, 0.0, False),
        (44, 4.0, "G4", 2.4, "accent", 1.04, 0.0, 0.24, True),
        (44, 7.2, "B4", 2.2, "open", 1.00, 0.0, 0.22, False),
        (44, 10.0, "A4", 3.2, "open", 0.96, 0.0, 0.28, False),
        (45, 0.0, "D5", 3.5, "accent", 1.08, 0.0, 0.34, False),
        (45, 4.2, "C5", 1.8, "open", 0.96, 0.0, 0.0, False),
        (45, 6.4, "A4", 2.0, "open", 0.98, 0.0, 0.20, False),
        (45, 9.0, "G4", 3.0, "open", 1.02, 2.0, 0.34, False),
        (45, 12.5, "F4", 2.5, "open", 0.94, 0.5, 0.22, False),
        (46, 0.0, "D4", 4.8, "accent", 1.04, 0.0, 0.32, False),
        (46, 10.0, "A4", 1.6, "accent", 1.00, 0.0, 0.0, True),
        (46, 12.0, "C5", 1.8, "accent", 1.04, 0.0, 0.0, True),
        (46, 14.0, "D5", 1.8, "accent", 1.08, 0.0, 0.20, False),
        # Phrase 3 (Bars 47-50, A7#9 -> G9 -> D7#9 -> A7#9): High-energy V-IV-I turnaround
        (47, 0.0, "E5", 3.2, "accent", 1.12, 0.0, 0.34, False),
        (47, 3.8, "D5", 1.8, "open", 1.00, 0.0, 0.0, False),
        (47, 6.0, "C5", 2.4, "open", 1.04, 1.0, 0.24, False),
        (47, 9.0, "A4", 3.8, "accent", 1.04, 0.0, 0.32, False),
        (48, 0.0, "G4", 2.2, "accent", 1.06, 2.0, 0.30, False),
        (48, 2.8, "A4", 1.8, "open", 0.98, 0.0, 0.0, False),
        (48, 5.0, "C5", 3.2, "accent", 1.08, 2.0, 0.36, False),
        (48, 9.2, "A4", 2.0, "open", 0.96, 0.0, 0.20, False),
        (48, 12.0, "G4", 3.2, "open", 0.96, 0.0, 0.26, False),
        (49, 0.0, "F4", 2.0, "accent", 1.02, 0.6, 0.0, False),
        (49, 2.4, "D4", 3.4, "accent", 1.04, 0.0, 0.30, True),
        (49, 7.0, "A4", 1.8, "open", 0.98, 0.0, 0.0, False),
        (49, 9.2, "C5", 2.0, "open", 1.02, 0.0, 0.18, False),
        (49, 11.8, "D5", 3.6, "accent", 1.10, 0.0, 0.36, False),
        (50, 0.0, "E5", 2.8, "accent", 1.10, 0.0, 0.32, False),
        (50, 3.4, "C#5", 2.4, "open", 1.04, 0.0, 0.24, False),
        (50, 6.4, "A4", 2.6, "accent", 1.02, 0.0, 0.24, True),
        (50, 10.0, "G4", 2.2, "open", 1.00, 1.0, 0.20, False),
        (50, 12.6, "A4", 3.0, "accent", 1.08, 0.0, 0.30, False),
        # Phrase 4 (Bars 51-54, Peak SRV Shred & Double-Stop Fire!)
        (51, 0.0, "D5", 2.4, "accent", 1.12, 2.0, 0.36, False),
        (51, 3.0, "D5", 1.6, "accent", 1.06, 0.0, 0.0, True),
        (51, 5.0, "C5", 1.6, "open", 1.02, 0.0, 0.0, False),
        (51, 7.0, "A4", 1.8, "open", 1.00, 0.0, 0.0, False),
        (51, 9.2, "C5", 2.4, "accent", 1.08, 2.0, 0.34, False),
        (51, 12.2, "D5", 3.2, "accent", 1.12, 0.0, 0.38, False),
        (52, 0.0, "F5", 3.0, "accent", 1.12, 0.6, 0.34, False),
        (52, 3.6, "D5", 2.0, "open", 1.04, 0.0, 0.20, False),
        (52, 6.2, "C5", 1.8, "open", 1.00, 0.0, 0.0, False),
        (52, 8.4, "A4", 2.4, "accent", 1.04, 0.0, 0.24, True),
        (52, 11.4, "G4", 2.0, "open", 0.98, 2.0, 0.28, False),
        (52, 13.8, "F4", 1.8, "open", 0.96, 0.5, 0.0, False),
        (53, 0.0, "G4", 3.2, "accent", 1.08, 0.0, 0.30, True),
        (53, 3.8, "Bb4", 2.0, "open", 1.02, 1.0, 0.22, False),
        (53, 6.4, "D5", 3.6, "accent", 1.10, 0.0, 0.34, False),
        (53, 10.8, "C5", 2.0, "open", 1.00, 0.0, 0.20, False),
        (53, 13.2, "Bb4", 2.4, "open", 0.98, 0.5, 0.24, False),
        (54, 0.0, "G4", 4.0, "accent", 1.08, 2.0, 0.38, False),
        (54, 5.0, "F4", 2.0, "open", 0.96, 0.5, 0.0, False),
        (54, 7.6, "G4", 2.2, "accent", 1.04, 0.0, 0.24, True),
        (54, 10.6, "A4", 4.2, "accent", 1.06, 0.0, 0.34, False),
        # Phrase 5 (Bars 55-59, Heroic Trackside Climax -> Pure Chord-Tone Resolve into Fmaj7 A2)
        (55, 0.0, "D5", 2.2, "accent", 1.12, 0.0, 0.22, True),
        (55, 2.6, "C5", 1.6, "open", 1.02, 0.0, 0.0, False),
        (55, 4.6, "D5", 2.2, "accent", 1.10, 2.0, 0.34, False),
        (55, 7.4, "F5", 3.2, "accent", 1.14, 0.5, 0.38, False),
        (55, 11.2, "D5", 3.8, "open", 1.06, 0.0, 0.34, False),
        # Bar 56 (A7 = A, C#, E, G): Every held tone & double-stop strictly on A7 chord tones
        (56, 0.0, "E5", 2.8, "accent", 1.10, 0.0, 0.34, False),
        (56, 3.4, "C#5", 2.2, "open", 1.04, 0.0, 0.22, False),
        (56, 6.2, "A4", 2.4, "accent", 1.06, 0.0, 0.26, True),
        (56, 9.4, "G4", 2.0, "open", 1.00, 0.0, 0.20, False),
        (56, 12.0, "A4", 3.2, "accent", 1.06, 0.0, 0.30, False),
        # Bar 57 (G9 = G, B, D, F, A): Clean G9 chord tones & whole-step bend A4->B4
        (57, 0.0, "G4", 2.4, "accent", 1.06, 0.0, 0.24, True),
        (57, 3.0, "A4", 2.2, "open", 1.04, 2.0, 0.26, False),
        (57, 5.8, "D5", 3.2, "accent", 1.08, 0.0, 0.34, False),
        (57, 9.6, "B4", 2.2, "open", 1.02, 0.0, 0.24, False),
        (57, 12.4, "A4", 2.6, "open", 1.00, 0.0, 0.24, False),
        # Bar 58 (D7 = D, F#, A, C): Triumphant singing climb bending cleanly onto tonic D5
        (58, 0.0, "F#4", 2.2, "accent", 1.04, 0.0, 0.20, False),
        (58, 2.6, "D4", 2.4, "accent", 1.06, 0.0, 0.26, True),
        (58, 5.6, "C5", 3.8, "accent", 1.10, 2.0, 0.36, False),
        (58, 10.0, "A4", 2.0, "open", 1.02, 0.0, 0.22, False),
        (58, 12.6, "C5", 2.8, "accent", 1.08, 2.0, 0.32, False),
        # Bar 59 (D7): Soaring tonic D5 -> octave D6 bend (C6 +2st -> D6) with 2-beat decay tail
        # handing off cleanly on pure D into Fmaj7 at Bar 60 with zero pitch clash!
        (59, 0.0, "D5", 3.4, "accent", 1.12, 0.0, 0.34, False),
        (59, 3.8, "C6", 4.4, "accent", 1.08, 2.0, 0.38, False),
    )

    for b_num, st_f, note_s, dur_st, art, vel, bend_st, vib_d, is_ds in solo_phrases:
        pos = bar_to_sample(b_num - 1) + int(round((st_f / 16.0) * SAMPLES_PER_BAR))
        # Ensure lead pitch sits cleanly in HarmonyTrack scale/chord
        snapped_midi = HARMONY_TRACK.snap_to_harmony(
            note_to_midi(note_s), b_num, mode="chord_or_scale"
        )
        hz = midi_to_freq(snapped_midi)
        voice = double_stop_voice if is_ds else lead_voice
        dur_s = step_duration_s(dur_st)
        sig = voice.play(
            hz,
            duration_s=dur_s,
            articulation=art,
            velocity=vel,
            bend_semitones=bend_st,
            vibrato_hz=5.8,
            vibrato_depth=vib_d,
            slide_semitones=-2.0 if art == "slide" else 0.0,
        )
        mix_into(dry, sig, pos, gain=0.92)

    # Cranked Texas blues tube amp + warm 12" speaker cabinet + dotted-eighth slap echo + spring reverb
    amped = amp_cab_sim(
        dry,
        gain=4.9,
        tight_hz=125.0,
        sag=0.44,
        presence=0.60,
        mid_scoop=0.06,
        cab_hpf_hz=110.0,
        cab_lpf_hz=4750.0,
        output_gain=0.84,
        sample_rate=SAMPLE_RATE,
    )
    stereo_lead = np.column_stack((amped * np.float32(0.96), amped * np.float32(1.04))).astype(
        np.float32
    )
    stereo_lead = effect_dotted_delay(
        stereo_lead, bpm=BPM, mix=0.22, feedback=0.28, cutoff_hz=2350.0, sample_rate=SAMPLE_RATE
    )
    stereo_lead = stereo_reverb_swell(
        stereo_lead, wet_curve=0.22, feedback=0.72, damp=0.46, sample_rate=SAMPLE_RATE
    )
    return stereo_lead.astype(np.float32)


# ---------------------------------------------------------------------------
# 6. Solo Classical Nylon-String Guitar Arpeggio (Section C: Bars 73-81)
# ---------------------------------------------------------------------------


def render_nylon_guitar_track() -> np.ndarray:
    """Render solo classical nylon outro echoing the 4-bar pentatonic hook & open F-C-A-F home."""
    # pylint: disable=too-many-locals
    buf = make_stereo_buffer(TOTAL_SAMPLES)
    rng = np.random.default_rng(7950)

    # Fingerpicked classical nylon guitar arpeggio patterns across Bars 73-81:
    #   (bar_num, tuple of (step_float, note_name, dur_steps, vel, pan))
    outro_bars: tuple[tuple[int, tuple[tuple[float, str, float, float, float], ...]], ...] = (
        # Bar 73 (Fmaj7): Gentle classical entry emerging as electric band fades out
        (
            73,
            (
                (0.0, "F2", 9.0, 0.72, -0.06),
                (2.0, "C3", 6.5, 0.60, -0.04),
                (4.0, "A3", 6.5, 0.66, 0.04),
                (6.0, "C4", 6.0, 0.68, 0.06),
                (8.0, "F4", 7.0, 0.74, 0.10),
                (10.0, "C4", 5.5, 0.62, 0.06),
                (12.0, "A3", 5.0, 0.60, 0.02),
                (14.0, "C4", 4.5, 0.58, 0.04),
            ),
        ),
        # Bar 74 (Bbmaj7): Warm plagal warmth as drums/bass finish fading
        (
            74,
            (
                (0.0, "Bb2", 9.0, 0.76, -0.06),
                (2.0, "F3", 6.5, 0.64, -0.02),
                (4.0, "D4", 6.5, 0.72, 0.06),
                (6.0, "F4", 6.5, 0.76, 0.08),
                (8.0, "A4", 7.5, 0.80, 0.10),
                (10.0, "F4", 5.5, 0.68, 0.06),
                (12.0, "D4", 5.0, 0.64, 0.02),
                (14.0, "F3", 4.5, 0.60, -0.02),
            ),
        ),
        # Bar 75 (Fmaj7): Pure solo spotlight echoing Bar 0 of the F Major Pentatonic hook (A4-C5-D5-C5)
        (
            75,
            (
                (0.0, "F2", 11.0, 0.86, -0.08),
                (0.15, "A4", 4.5, 0.86, 0.10),
                (1.5, "C3", 7.0, 0.66, -0.04),
                (3.0, "C5", 4.5, 0.88, 0.12),
                (4.5, "A3", 6.5, 0.68, 0.02),
                (6.0, "D5", 5.5, 0.90, 0.14),
                (8.0, "C4", 6.0, 0.68, 0.04),
                (10.0, "C5", 5.5, 0.84, 0.12),
                (12.5, "A3", 5.0, 0.64, 0.02),
            ),
        ),
        # Bar 76 (Dm7): Echoing Bar 1 of the hook (A4-G4-F4 + gentle answer A4-C5)
        (
            76,
            (
                (0.0, "D2", 11.0, 0.86, -0.08),
                (0.15, "A4", 5.0, 0.86, 0.10),
                (2.0, "A2", 7.0, 0.66, -0.04),
                (4.0, "G4", 3.5, 0.80, 0.08),
                (4.2, "F3", 6.5, 0.66, 0.00),
                (6.0, "F4", 5.5, 0.86, 0.08),
                (8.0, "C4", 6.0, 0.68, 0.04),
                (10.0, "A4", 3.5, 0.82, 0.10),
                (12.5, "C5", 4.5, 0.86, 0.12),
            ),
        ),
        # Bar 77 (Bbmaj7): Echoing Bar 2 of the hook (F4 -> uplifting 6th D5 -> C5 -> A4)
        (
            77,
            (
                (0.0, "Bb2", 11.0, 0.88, -0.08),
                (0.15, "F4", 3.8, 0.82, 0.08),
                (1.5, "F3", 7.0, 0.68, -0.04),
                (2.5, "D5", 5.8, 0.92, 0.14),
                (4.8, "D4", 6.5, 0.70, 0.04),
                (7.0, "C5", 4.5, 0.86, 0.12),
                (8.5, "F3", 6.0, 0.66, -0.02),
                (10.0, "A4", 5.8, 0.86, 0.10),
                (13.0, "D4", 5.0, 0.66, 0.02),
            ),
        ),
        # Bar 78 (Csus4): Echoing Bar 3 of the hook (G4 -> A4 -> C5, tender suspension)
        (
            78,
            (
                (0.0, "C2", 11.0, 0.84, -0.08),
                (0.15, "G4", 5.0, 0.84, 0.08),
                (2.0, "G2", 7.0, 0.66, -0.04),
                (4.0, "A4", 3.8, 0.84, 0.10),
                (4.2, "F3", 6.5, 0.68, 0.00),
                (6.5, "C5", 6.0, 0.88, 0.12),
                (9.0, "G3", 6.0, 0.66, 0.02),
                (11.5, "A4", 4.0, 0.78, 0.10),
                (14.0, "G4", 4.0, 0.74, 0.08),
            ),
        ),
        # Bar 79 (Fmaj7): Gentle ritardando — progressively wider note spacing echoing the hook
        (
            79,
            (
                (0.0, "F2", 12.0, 0.86, -0.08),
                (0.2, "A4", 5.5, 0.84, 0.10),
                (2.6, "C3", 8.0, 0.66, -0.04),
                (5.4, "C5", 6.0, 0.84, 0.12),
                (8.4, "D5", 6.5, 0.86, 0.14),
                (11.8, "C5", 6.5, 0.80, 0.10),
                (14.6, "A3", 6.0, 0.68, 0.04),
            ),
        ),
        # Bar 80 (Bbmaj7): Deeper ritardando — warm unhurried plagal sigh stepping home
        (
            80,
            (
                (0.0, "Bb2", 12.0, 0.84, -0.08),
                (3.2, "F3", 9.0, 0.68, -0.02),
                (6.8, "D4", 8.5, 0.76, 0.04),
                (10.6, "A4", 7.5, 0.82, 0.10),
                (13.8, "G4", 5.5, 0.74, 0.08),
            ),
        ),
        # Bar 81 (F): Pure, warm, open F - C - A - F home chord (zero dissonant upper extensions!)
        (
            81,
            (
                (0.00, "F2", 15.8, 0.88, -0.10),
                (0.35, "C3", 15.4, 0.76, -0.06),
                (0.70, "F3", 15.0, 0.76, -0.02),
                (1.05, "A3", 14.6, 0.80, 0.04),
                (1.40, "C4", 14.2, 0.78, 0.08),
                (1.80, "F4", 13.8, 0.86, 0.12),
            ),
        ),
    )

    seed_counter = 7960
    for b_num, events in outro_bars:
        b_start = bar_to_sample(b_num - 1)
        for st_f, note_s, dur_st, vel, pan in events:
            jitter_s = int(round(float(rng.uniform(-0.006, 0.006)) * SAMPLE_RATE))
            pos = max(0, b_start + int(round((st_f / 16.0) * SAMPLES_PER_BAR)) + jitter_s)
            dur_s = step_duration_s(dur_st)
            sig = synth_nylon_guitar(
                freq_of(note_s),
                duration=dur_s,
                velocity=vel,
                pluck_pos=0.25 + float(rng.uniform(-0.02, 0.02)),
                warmth=0.74,
                body_resonance=0.48,
                seed=seed_counter,
                sample_rate=SAMPLE_RATE,
            )
            seed_counter += 1
            mix_into(buf, sig, pos, gain=0.74, pan=pan)

    # Intimate warm room reverb bloom for classical guitar resonance
    buf = stereo_reverb_swell(
        buf, wet_curve=0.30, feedback=0.78, damp=0.44, sample_rate=SAMPLE_RATE
    )

    # Natural smooth tail taper over the final 1.2s so track resolves cleanly by 3:00.0 (Bar 81 end)
    tail_n = int(round(1.2 * SAMPLE_RATE))
    if 1 < tail_n < TOTAL_SAMPLES:
        taper = 0.5 * (1.0 + np.cos(np.linspace(0.0, np.pi, tail_n, dtype=np.float32)))
        buf[-tail_n:] *= taper[:, np.newaxis]

    return buf.astype(np.float32)


__all__ = [
    "BRASS_RESPONSE_HOOK",
    "BRIDGE_PENTATONIC_CLIMB",
    "CORE_PENTATONIC_HOOK",
    "F_MAJOR_PENTATONIC_CLASSES",
    "render_bass_tracks",
    "render_brass_strings_track",
    "render_drums_track",
    "render_nylon_guitar_track",
    "render_rhodes_track",
    "render_srv_lead_guitar_track",
]
