# SPDX-License-Identifier: CC-BY-SA-4.0
# Copyright 2026 Dustin Massop
"""Skeleton patterns: drums, sustained Reese bass w/ cutouts, 4 melodic & hook layers."""

from __future__ import annotations

import numpy as np

from synth import (
    bandpass_filter,
    highpass_filter,
    make_stereo_buffer,
    mix_into,
    ping_pong_delay,
    resample_pitch_time_compress,
    soft_clip,
    synth_agro_kick,
    synth_agro_reese_bass,
    synth_agro_snare,
    synth_beepy_glitch_lead,
    synth_buzzy_portamento,
    synth_chorus_chop_voice,
    synth_grungy_cowbell_saw,
    synth_trap_hihat,
)
from tracks.skeleton.config import (
    CHORUS_SPEED_FACTOR,
    SAMPLE_RATE,
    SAMPLES_PER_BAR,
    SAMPLES_PER_BEAT,
    bar_to_sample,
    freq_of,
    step_to_sample,
)


# ---------------------------------------------------------------------------
# 1. Aggressive Phonk Drums (Hard Kick, Distorted Snare, 16th/32nd Trap Hats)
# ---------------------------------------------------------------------------


def render_drums_block(
    num_bars: int,
    mode: str = "main",
    end_riser: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Render a multi-bar phonk drum block.

    Returns
    -------
    (full_drums_stereo, sidechain_trigger_stereo)
        sidechain_trigger_stereo contains isolated kicks + strong snare hits to drive
        aggressive sidechain pumping on the sustained bass and buzzy portamento synth.
    """
    total = num_bars * SAMPLES_PER_BAR
    buf = make_stereo_buffer(total)
    sc_buf = make_stereo_buffer(total)

    kick_heavy = synth_agro_kick(duration=0.28, punch_hz=195.0, tail_hz=45.0, drive=3.9)
    kick_max = synth_agro_kick(duration=0.30, punch_hz=215.0, tail_hz=43.0, drive=4.8)
    snare_snap = synth_agro_snare(duration=0.22, tone_hz=228.0, drive=3.4)
    snare_ghost = synth_agro_snare(duration=0.14, tone_hz=245.0, drive=2.6)

    hat_closed = synth_trap_hihat(duration=0.048, pitch_scale=1.0, open_hat=False, seed=401)
    hat_open = synth_trap_hihat(duration=0.18, pitch_scale=0.96, open_hat=True, seed=402)
    hat_roll_hi = synth_trap_hihat(duration=0.036, pitch_scale=1.18, open_hat=False, seed=403)
    hat_roll_mid = synth_trap_hihat(duration=0.036, pitch_scale=0.92, open_hat=False, seed=404)
    hat_roll_lo = synth_trap_hihat(duration=0.038, pitch_scale=0.72, open_hat=False, seed=405)

    kick_sample = kick_max if mode == "max" else kick_heavy

    for b in range(num_bars):
        b0 = b * SAMPLES_PER_BAR
        bar_in_4 = b % 4

        # Kick placement (syncopated aggressive 140 BPM phonk pocket)
        if mode == "breakdown":
            kick_steps = [0, 6, 10] if bar_in_4 != 3 else [0, 6, 10, 14]
        elif mode == "max":
            kick_steps = [0, 3, 6, 10, 14] if bar_in_4 in (1, 3) else [0, 6, 10, 13]
        else:
            kick_steps = [0, 6, 10] if bar_in_4 in (0, 2) else [0, 3, 6, 10, 14]

        for st in kick_steps:
            pos = b0 + step_to_sample(st, 16)
            vel = 1.0 if st in (0, 10) else 0.86
            mix_into(buf, kick_sample, pos, gain=vel * 0.96, pan=0.0)
            mix_into(sc_buf, kick_sample, pos, gain=vel * 1.0, pan=0.0)

        # Snapping distorted snare on beats 2 & 4 (steps 4 & 12) + aggressive syncopation
        for st, vel in ((4, 0.92), (12, 0.96)):
            pos = b0 + step_to_sample(st, 16)
            mix_into(buf, snare_snap, pos, gain=vel, pan=0.04)
            mix_into(sc_buf, snare_snap, pos, gain=vel * 0.72, pan=0.0)

        if bar_in_4 in (1, 3):
            for gst in (7, 15):
                mix_into(buf, snare_ghost, b0 + step_to_sample(gst, 16), gain=0.38, pan=-0.08)

        # Rapid 16th-note trap hi-hat base + 32nd-note pitched trap rolls
        for st16 in range(16):
            pos = b0 + step_to_sample(st16, 16)
            if st16 in (2, 10) and bar_in_4 % 2 == 1:
                mix_into(buf, hat_open, pos, gain=0.42, pan=0.18)
                continue
            accent = 0.56 if st16 % 4 == 0 else (0.44 if st16 % 2 == 0 else 0.30)
            pan = -0.14 if st16 % 2 == 0 else 0.16
            mix_into(buf, hat_closed, pos, gain=accent, pan=pan)

        # Signature 32nd-note descending-pitch trap hi-hat rolls!
        roll_windows = [(12, 16)] if bar_in_4 in (0, 2) else [(6, 10), (26, 32)]
        if mode in ("breakdown", "max"):
            roll_windows.append((20, 24))

        for r_start, r_end in roll_windows:
            span = max(1, r_end - r_start)
            for idx, st32 in enumerate(range(r_start, r_end)):
                frac = idx / float(span)
                hat_pick = hat_roll_hi if frac < 0.34 else (hat_roll_mid if frac < 0.68 else hat_roll_lo)
                vel = 0.34 + 0.28 * frac
                pan = -0.26 + 0.52 * frac
                mix_into(buf, hat_pick, b0 + step_to_sample(st32, 32), gain=vel, pan=pan)

        # Escalating snare/hat buildup on final 2 bars of breakdown (Bars 31-32 -> Bar 33 drop!)
        if end_riser and b >= num_bars - 2:
            if b == num_bars - 2:
                for st in range(0, 16, 2):
                    vel = 0.42 + 0.48 * (st / 16.0)
                    mix_into(buf, snare_ghost, b0 + step_to_sample(st, 16), gain=vel, pan=0.0)
            else:
                # Final bar: relentless 16th->32nd snare roll stopping 180 ms before bar end for drama!
                for st in range(0, 14):
                    vel = 0.50 + 0.48 * (st / 14.0)
                    mix_into(buf, snare_snap, b0 + step_to_sample(st, 16), gain=vel * 0.82, pan=0.0)
                for st32 in range(24, 29):
                    mix_into(buf, snare_ghost, b0 + step_to_sample(st32, 32), gain=0.88, pan=0.0)

    return (soft_clip(buf, drive=1.35) * np.float32(0.92)).astype(np.float32), sc_buf


# ---------------------------------------------------------------------------
# 2. Heavy Sustained 808/Reese Bass with Micro-Cutouts & 16-Bar Dropout
# ---------------------------------------------------------------------------


def build_bass_notes_and_cutouts() -> tuple[
    list[tuple[int, int, float]],
    list[tuple[int, int]],
    list[tuple[int, int, float]],
    list[tuple[int, int]],
]:
    """Return sustained note lists & 150-250 ms micro-cutouts for Block 1 (Bars 1-16) & Block 3 (33-48).

    Note: Block 2 (Bars 17-32) has ZERO bass notes (complete 16-bar bass dropout!).
    """
    # 4-bar sustained C# Phrygian/Minor bass cycle (long notes running continuously!)
    # Format: (bar_offset_0based, start_beat, duration_beats, note_name)
    four_bar_cycle = [
        (0, 0.0, 4.0, "C#1"),   # Full bar sustained sub rumble
        (1, 0.0, 3.0, "C#1"),   # Continuous sustain into Phrygian D1 tension
        (1, 3.0, 1.0, "D1"),
        (2, 0.0, 4.0, "A0"),    # Deep dark VI sub sustain (27.5 Hz + saturated Reese harmonics)
        (3, 0.0, 2.5, "G#0"),   # Dominant pull
        (3, 2.5, 1.5, "D1"),    # Phrygian half-step slam back into C#1!
    ]

    # Variation for climax bars (octave jump kicks in on bar 3 for maximum aggression)
    four_bar_max = [
        (0, 0.0, 3.5, "C#1"),
        (0, 3.5, 0.5, "E1"),
        (1, 0.0, 2.5, "C#1"),
        (1, 2.5, 1.5, "D1"),
        (2, 0.0, 2.0, "A0"),
        (2, 2.0, 2.0, "F#1"),
        (3, 0.0, 2.0, "G#0"),
        (3, 2.0, 1.0, "D1"),
        (3, 3.0, 1.0, "C#2"),   # High-drive octave stab before slam!
    ]

    def _expand_16_bars(start_bar_0: int, use_max_var: bool) -> list[tuple[int, int, float]]:
        events: list[tuple[int, int, float]] = []
        for rep in range(4):
            pat = four_bar_max if (use_max_var and rep in (1, 3)) else four_bar_cycle
            base_bar = start_bar_0 + rep * 4
            for b_off, beat_s, dur_b, note in pat:
                s0 = bar_to_sample(base_bar + b_off) + int(round(beat_s * SAMPLES_PER_BEAT))
                s1 = s0 + int(round(dur_b * SAMPLES_PER_BEAT))
                events.append((s0, s1, freq_of(note)))
        return events

    def _cutout_before(bar_1based: int, beat_1based: float, dur_ms: float) -> tuple[int, int]:
        """Create a razor-sharp micro-silence ending right on a key snare/kick impact."""
        impact = bar_to_sample(bar_1based - 1) + int(round((beat_1based - 1.0) * SAMPLES_PER_BEAT))
        dur_samp = int(round((dur_ms / 1000.0) * SAMPLE_RATE))
        return max(0, impact - dur_samp), impact

    # Block 1 (Bars 1-16): Heavy sustained bass with sharp 160-240 ms pre-impact cutouts
    b1_notes = _expand_16_bars(0, use_max_var=False)
    b1_cutouts = [
        _cutout_before(2, 4.0, 175.0),   # Cut right before Bar 2 beat 4 snare
        _cutout_before(4, 4.0, 210.0),   # Cut right before Bar 4 beat 4 snare
        _cutout_before(6, 3.5, 165.0),   # Syncopated kick cutout
        _cutout_before(8, 4.0, 235.0),   # Big 235 ms cutout before Bar 8 beat 4 slam
        _cutout_before(10, 4.0, 180.0),
        _cutout_before(12, 4.0, 225.0),  # Right before Chorus Hook entry (Bar 13)!
        _cutout_before(14, 3.5, 170.0),
        _cutout_before(16, 4.0, 240.0),  # Dramatic 240 ms breath before 16-bar dropout
    ]

    # Block 3 (Bars 33-48): Full-power return at max drive with punchier micro-cutouts
    b3_notes = _expand_16_bars(32, use_max_var=True)
    b3_cutouts = [
        _cutout_before(34, 4.0, 185.0),
        _cutout_before(36, 4.0, 220.0),
        _cutout_before(38, 3.5, 175.0),
        _cutout_before(40, 4.0, 240.0),
        _cutout_before(42, 4.0, 190.0),
        _cutout_before(44, 4.0, 230.0),  # Pre-Chorus-3 slam!
        _cutout_before(46, 3.5, 180.0),
        _cutout_before(48, 4.0, 245.0),  # Final bar slam-cutout
    ]

    return b1_notes, b1_cutouts, b3_notes, b3_cutouts


def render_sustained_reese_track(total_samples: int) -> np.ndarray:
    """Render the full 48-bar bass track: Bars 1-16 active, Bars 17-32 ZERO, Bars 33-48 max drive."""
    b1_notes, b1_cutouts, b3_notes, b3_cutouts = build_bass_notes_and_cutouts()

    # Render Block 1 (Bars 1-16) and Block 3 (Bars 33-48) with distinct drive settings
    s_b1_end = bar_to_sample(16)
    s_b3_start = bar_to_sample(32)
    s_b3_len = total_samples - s_b3_start

    bass_full = make_stereo_buffer(total_samples)

    b1_audio = synth_agro_reese_bass(
        b1_notes,
        total_samples=s_b1_end,
        cutouts_samples=b1_cutouts,
        drive=4.6,
        glide_ms=30.0,
        sample_rate=SAMPLE_RATE,
    )
    bass_full[:s_b1_end] = b1_audio

    # Shift Block 3 events into local [0, s_b3_len) buffer and render at MAXIMUM drive (6.2)!
    b3_notes_local = [(s0 - s_b3_start, s1 - s_b3_start, f) for s0, s1, f in b3_notes]
    b3_cuts_local = [(c0 - s_b3_start, c1 - s_b3_start) for c0, c1 in b3_cutouts]
    b3_audio = synth_agro_reese_bass(
        b3_notes_local,
        total_samples=s_b3_len,
        cutouts_samples=b3_cuts_local,
        drive=6.2,
        glide_ms=26.0,
        sample_rate=SAMPLE_RATE,
    )
    bass_full[s_b3_start:] = b3_audio * np.float32(1.08)

    # Guarantee exact silence across the entire 16-bar dropout (Bars 17-32)
    bass_full[s_b1_end:s_b3_start] = 0.0
    return np.clip(bass_full, -0.99, 0.99).astype(np.float32)


# ---------------------------------------------------------------------------
# 3. Layer 1: Grungy Low-Mid Melody (Distorted 808 Cowbell + Saw Riff)
# ---------------------------------------------------------------------------


def render_grunge_cowbell_clip(variant: str = "a") -> np.ndarray:
    """Render a bold, catchy 4-bar C# Phrygian syncopated cowbell/saw hook (2-bar motifs)."""
    buf = make_stereo_buffer(4 * SAMPLES_PER_BAR)

    # (bar_0based, step_16, dur_steps, note_name, vel)
    # Deliberate call-and-response rhythmic pockets on steps 10-15 let beepy_glitch answer cleanly!
    if variant == "a":
        notes = [
            # Phrase 1 (Bars 1-2): Iconic driving C# Phrygian bounce motif
            (0, 0, 2, "C#4", 0.98),
            (0, 3, 2, "C#4", 0.88),
            (0, 6, 2, "E4", 0.95),
            (0, 8, 2, "D4", 0.98),    # Signature Phrygian b2 slam (leaves steps 10-13 open!)
            (0, 14, 2, "G#3", 0.88),  # Syncopated pickup into Bar 2
            (1, 0, 2, "C#4", 0.98),
            (1, 3, 2, "E4", 0.92),
            (1, 6, 2, "G#4", 0.98),   # High fifth hook apex
            (1, 8, 2, "F#4", 0.92),
            (1, 10, 2, "D4", 0.96),   # Leaves steps 12-15 open for high-lead answer!
            # Phrase 2 (Bars 3-4): Same catchy syncopated rhythm shifted to dark A3 -> G#3 turnaround
            (2, 0, 2, "A3", 0.98),
            (2, 3, 2, "A3", 0.88),
            (2, 6, 2, "C#4", 0.94),
            (2, 8, 2, "D4", 0.98),    # Leaves steps 10-13 open for beepy_glitch answer!
            (2, 14, 2, "C#4", 0.90),
            (3, 0, 3, "G#3", 0.98),
            (3, 3, 2, "D4", 0.96),
            (3, 6, 2, "C#4", 0.92),
            (3, 8, 2, "D4", 0.98),
            (3, 11, 2, "E4", 0.94),
            (3, 14, 2, "D4", 0.96),   # Phrygian tension resolves straight back to C#4!
        ]
    else:
        # Variant B: Same unforgettable 2-bar hook rhythm with double-tap punch & upper-fifth bite
        notes = [
            # Phrase 1 (Bars 1-2)
            (0, 0, 2, "C#4", 1.00),
            (0, 2, 1, "C#4", 0.82),
            (0, 3, 2, "E4", 0.94),
            (0, 6, 2, "G#4", 0.98),
            (0, 8, 2, "D4", 1.00),
            (0, 14, 2, "G#3", 0.90),
            (1, 0, 2, "C#4", 1.00),
            (1, 3, 2, "E4", 0.94),
            (1, 6, 2, "A4", 0.98),    # Dramatic b6 peak over C# Phrygian
            (1, 8, 2, "G#4", 0.96),
            (1, 10, 2, "D4", 0.98),
            # Phrase 2 (Bars 3-4)
            (2, 0, 2, "A3", 1.00),
            (2, 2, 1, "A3", 0.82),
            (2, 3, 2, "C#4", 0.94),
            (2, 6, 2, "E4", 0.96),
            (2, 8, 2, "D4", 1.00),
            (2, 14, 2, "C#4", 0.92),
            (3, 0, 2, "G#3", 1.00),
            (3, 3, 2, "D4", 0.98),
            (3, 6, 2, "E4", 0.95),
            (3, 8, 2, "G#4", 0.98),
            (3, 11, 2, "F#4", 0.94),
            (3, 14, 2, "D4", 1.00),
        ]

    step_sec = (SAMPLES_PER_BAR / 16.0) / float(SAMPLE_RATE)
    for idx, (bar_i, step_i, dur_st, note_name, vel) in enumerate(notes):
        pos = bar_i * SAMPLES_PER_BAR + step_to_sample(step_i, 16)
        dur = max(0.08, dur_st * step_sec * 1.12)
        sig = synth_grungy_cowbell_saw(freq_of(note_name), duration=dur, drive=5.4)
        pan = -0.22 if idx % 2 == 0 else 0.22
        mix_into(buf, sig, pos, gain=vel * 0.80, pan=pan)

    # Subtle tight 16th-note slapback for wide grungy garage presence
    return ping_pong_delay(
        buf, delay_samples=SAMPLES_PER_BEAT // 4, feedback=0.22, mix=0.18, sample_rate=SAMPLE_RATE
    )


# ---------------------------------------------------------------------------
# 4. Layer 2: High-Pitch Beepy Melody with Upward Pitch-Shift Glitches
# ---------------------------------------------------------------------------


def render_beepy_glitch_clip(variant: str = "a") -> np.ndarray:
    """Render crisp high-register answering motifs in the cowbell gaps w/ +7/+12st glitch chirps."""
    buf = make_stereo_buffer(4 * SAMPLES_PER_BAR)

    # (bar_0based, step_16, dur_steps, note_name, glitch_semitones, glitch_at, vel)
    # Placed intentionally inside the rhythmic gaps of grunge_cowbell for tight call-and-response!
    if variant == "a":
        notes = [
            # Bar 1 Answer (steps 10-13 pocket after cowbell D4 slam)
            (0, 10, 2, "E5", 0.0, 0.45, 0.88),
            (0, 12, 2, "D5", 12.0, 0.36, 0.98),    # +12st octave glitch chirp on phrase accent!
            # Bar 2 Answer (steps 12-15 pocket after cowbell G#4->F#4->D4)
            (1, 12, 2, "C#5", 0.0, 0.45, 0.86),
            (1, 14, 2, "E5", 7.0, 0.38, 0.96),     # +7st fifth chirp leading into Bar 3!
            # Bar 3 Answer (steps 10-13 pocket echoing Bar 1 motif higher)
            (2, 10, 2, "F#5", 0.0, 0.45, 0.90),
            (2, 12, 2, "E5", 12.0, 0.35, 0.98),    # +12st octave glitch snap!
            # Bar 4 Tag Answer (clean offbeat syncopated stabs)
            (3, 4, 2, "G#5", 0.0, 0.45, 0.88),
            (3, 12, 2, "D5", 0.0, 0.45, 0.90),
            (3, 14, 2, "C#5", 12.0, 0.38, 1.00),   # Crisp +12st octave turnaround chirp!
        ]
    else:
        # Variant B: tighter call-and-response with extra high-energy +7/+12st accents
        notes = [
            # Bar 1: quick pickup + main pocket answer
            (0, 4, 2, "C#5", 7.0, 0.40, 0.86),
            (0, 10, 2, "G#5", 0.0, 0.45, 0.90),
            (0, 12, 2, "E5", 12.0, 0.35, 0.98),    # +12st accent snap
            # Bar 2: crisp answer on steps 12-15
            (1, 4, 2, "F#5", 0.0, 0.45, 0.84),
            (1, 12, 1, "E5", 0.0, 0.45, 0.88),
            (1, 13, 1, "D5", 0.0, 0.45, 0.90),
            (1, 14, 2, "C#5", 7.0, 0.36, 0.98),    # +7st fifth glitch lift
            # Bar 3: soaring high-octave answer
            (2, 4, 2, "E5", 7.0, 0.38, 0.88),
            (2, 10, 2, "A5", 0.0, 0.45, 0.92),
            (2, 12, 2, "G#5", 12.0, 0.35, 0.98),   # +12st peak glitch
            # Bar 4: explosive call-and-response turnaround
            (3, 4, 2, "F#5", 0.0, 0.45, 0.88),
            (3, 10, 2, "E5", 7.0, 0.38, 0.94),
            (3, 12, 2, "D5", 0.0, 0.45, 0.90),
            (3, 14, 2, "C#5", 12.0, 0.35, 1.00),   # +12st slam into next 4 bars
        ]

    step_sec = (SAMPLES_PER_BAR / 16.0) / float(SAMPLE_RATE)
    for idx, (bar_i, step_i, dur_st, note_name, g_semi, g_at, vel) in enumerate(notes):
        pos = bar_i * SAMPLES_PER_BAR + step_to_sample(step_i, 16)
        dur = max(0.085, dur_st * step_sec * 0.96)
        sig = synth_beepy_glitch_lead(
            freq_of(note_name),
            duration=dur,
            glitch_semitones=g_semi,
            glitch_at=g_at,
            sample_rate=SAMPLE_RATE,
        )
        pan = 0.30 if idx % 2 == 0 else -0.30
        mix_into(buf, sig, pos, gain=vel * 0.72, pan=pan)

    return ping_pong_delay(
        buf, delay_samples=SAMPLES_PER_BEAT // 2, feedback=0.28, mix=0.22, sample_rate=SAMPLE_RATE
    )


# ---------------------------------------------------------------------------
# 5. Layer 3: Buzzy Multi-Sound Portamento Synth
# ---------------------------------------------------------------------------


def render_buzzy_portamento_clip(variant: str = "a") -> np.ndarray:
    """Render an 8-bar expressive octave & fifth portamento counter-melody."""
    total = 8 * SAMPLES_PER_BAR

    # (bar_0based, start_beat, dur_beats, note_name, vel)
    # Expressive octave & fifth glides swelling into chorus transitions & lifting bass dropout!
    if variant == "a":
        phrase = [
            # Bars 1-4: Smooth octave & fifth rising swells under pre-chorus build
            (0, 0.0, 2.0, "C#3", 0.86),
            (0, 2.0, 2.0, "C#4", 0.96),   # Expressive +12st octave glide up!
            (1, 0.0, 2.0, "G#4", 0.98),   # +7st fifth glide apex
            (1, 2.0, 2.0, "D4", 0.92),    # Dark Phrygian resolve down
            (2, 0.0, 2.0, "A3", 0.88),
            (2, 2.0, 2.0, "E4", 0.96),    # +7st fifth glide up
            (3, 0.0, 2.0, "G#3", 0.90),
            (3, 2.0, 2.0, "G#4", 0.98),   # Big +12st octave swell into Bars 5-8!
            # Bars 5-8: Wide harmonic anchor swelling seamlessly under the Chorus Hook
            (4, 0.0, 2.0, "C#4", 0.92),
            (4, 2.0, 2.0, "G#4", 0.98),   # +7st fifth lift
            (5, 0.0, 2.0, "A4", 0.96),
            (5, 2.0, 2.0, "E4", 0.90),
            (6, 0.0, 2.0, "D4", 0.92),
            (6, 2.0, 2.0, "A4", 0.98),    # +7st fifth dramatic tension swell
            (7, 0.0, 2.0, "G#4", 0.96),
            (7, 2.0, 2.0, "C#4", 0.94),   # Smooth fifth drop back to tonic
        ]
    else:
        # Variant B: High-energy soaring octave/fifth glides lifting Bars 17-32 bass dropout & climax
        phrase = [
            (0, 0.0, 2.0, "C#4", 0.92),
            (0, 2.0, 2.0, "C#5", 1.00),   # Massive +12st octave soar!
            (1, 0.0, 2.0, "G#4", 0.96),   # Smooth down a 4th
            (1, 2.0, 2.0, "D5", 0.98),    # Dramatic Phrygian b2 high glide
            (2, 0.0, 2.0, "A3", 0.90),
            (2, 2.0, 2.0, "A4", 0.98),    # +12st octave leap
            (3, 0.0, 2.0, "E4", 0.92),
            (3, 2.0, 2.0, "G#4", 0.96),
            (4, 0.0, 2.0, "G#3", 0.90),
            (4, 2.0, 2.0, "G#4", 0.98),   # +12st octave surge
            (5, 0.0, 2.0, "C#5", 1.00),   # Climactic tonic peak
            (5, 2.0, 2.0, "F#4", 0.92),   # Sweeping fifth drop
            (6, 0.0, 2.0, "D4", 0.94),
            (6, 2.0, 2.0, "A4", 0.98),    # +7st fifth lift into turnaround
            (7, 0.0, 2.0, "G#4", 0.96),
            (7, 2.0, 2.0, "C#4", 0.98),
        ]

    events: list[tuple[int, int, float, float]] = []
    for bar_i, b_start, b_dur, note_name, vel in phrase:
        s0 = bar_i * SAMPLES_PER_BAR + int(round(b_start * SAMPLES_PER_BEAT))
        s1 = min(total, s0 + int(round(b_dur * SAMPLES_PER_BEAT)))
        events.append((s0, s1, freq_of(note_name), vel))

    return synth_buzzy_portamento(
        events,
        total_samples=total,
        glide_ms=105.0,
        drive=2.8,
        sample_rate=SAMPLE_RATE,
    )


# ---------------------------------------------------------------------------
# 6. Layer 4: 16-Bar Repeating Pitch-Shifted / Time-Compressed Chorus Hook
# ---------------------------------------------------------------------------


def render_chorus_hook_4bars() -> np.ndarray:
    """Render the catchy 4-bar chorus hook pitched up (+4st) & time-compressed (~1.26x).

    To lock sample-accurately onto 4 bars at 140 BPM in C# minor after resampling by
    CHORUS_SPEED_FACTOR = 2**(4/12) ~= 1.25992:
      1. Synthesize the source phrase in A minor (-4 semitones) over length
         src_len = round(4 * SAMPLES_PER_BAR * CHORUS_SPEED_FACTOR).
      2. Resample via resample_pitch_time_compress(..., speed_factor=CHORUS_SPEED_FACTOR).
      3. Result is pitched UP +4 semitones (exact C# minor!) AND time-compressed 1.26x,
         fitting 4 * SAMPLES_PER_BAR exactly to the sample!
    """
    target_len = 4 * SAMPLES_PER_BAR
    src_len = int(round(target_len * CHORUS_SPEED_FACTOR))
    src_bar = src_len / 4.0
    src_step_16 = src_bar / 16.0
    src_buf = make_stereo_buffer(src_len)

    # Catchy anthemic synth-chop chorus melody in SOURCE key A minor (pitches up +4st -> C# minor!)
    # (bar_0based, step_16, dur_steps, lead_note, harmony_note, vel)
    hook_notes = [
        # Bar 1: Anthem call ("C#5 - E5 - G#5 - F#5 - E5" after +4st shift!)
        (0, 0, 3, "A4", "E4", 0.96),
        (0, 3, 3, "C5", "A4", 0.92),
        (0, 6, 2, "E5", "C5", 1.00),
        (0, 8, 2, "D5", "A4", 0.94),
        (0, 10, 2, "C5", "A4", 0.92),
        (0, 12, 4, "B4", "G4", 0.90),
        # Bar 2: Syncopated chop answer
        (1, 0, 2, "A4", "E4", 0.96),
        (1, 2, 2, "C5", "A4", 0.92),
        (1, 4, 2, "D5", "A4", 0.95),
        (1, 6, 4, "E5", "C5", 1.00),
        (1, 10, 2, "D5", "B4", 0.92),
        (1, 12, 2, "C5", "A4", 0.94),
        (1, 14, 2, "A4", "E4", 0.92),
        # Bar 3: High peak lift (soars to A5 after +4st shift!)
        (2, 0, 3, "F4", "C4", 0.96),
        (2, 3, 3, "A4", "F4", 0.94),
        (2, 6, 2, "C5", "A4", 0.98),
        (2, 8, 2, "F5", "C5", 1.00),
        (2, 10, 2, "E5", "C5", 0.96),
        (2, 12, 4, "D5", "A4", 0.94),
        # Bar 4: Rapid phonk-chop turnaround back into C# minor!
        (3, 0, 2, "E5", "B4", 0.98),
        (3, 2, 2, "D5", "A4", 0.94),
        (3, 4, 2, "C5", "G4", 0.94),
        (3, 6, 2, "B4", "E4", 0.92),
        (3, 8, 2, "C5", "A4", 0.96),
        (3, 10, 2, "B4", "G4", 0.92),
        (3, 12, 4, "A4", "E4", 1.00),
    ]

    for idx, (bar_i, step_i, dur_st, lead_n, harm_n, vel) in enumerate(hook_notes):
        pos = int(round(bar_i * src_bar + step_i * src_step_16))
        dur = max(0.08, (dur_st * src_step_16 / float(SAMPLE_RATE)) * 0.92)
        v_lead = synth_chorus_chop_voice(freq_of(lead_n), duration=dur, sample_rate=SAMPLE_RATE)
        v_harm = synth_chorus_chop_voice(freq_of(harm_n), duration=dur, sample_rate=SAMPLE_RATE)
        pan_l = -0.26 if idx % 2 == 0 else 0.26
        mix_into(src_buf, v_lead, pos, gain=vel * 0.68, pan=pan_l)
        mix_into(src_buf, v_harm, pos, gain=vel * 0.42, pan=-pan_l)

    # Resample to pitch UP +4 semitones AND time-compress ~1.26x onto the 140 BPM grid!
    shifted = resample_pitch_time_compress(
        src_buf, speed_factor=CHORUS_SPEED_FACTOR, sample_rate=SAMPLE_RATE
    )

    # Exact sample alignment to 4 * SAMPLES_PER_BAR
    aligned = make_stereo_buffer(target_len)
    copy_n = min(target_len, shifted.shape[0])
    aligned[:copy_n] = shifted[:copy_n]

    # Add glossy phonk chorus sheen: high-pass below 280 Hz + bright crisp stereo delay
    clean = highpass_filter(aligned, cutoff_hz=280.0, order=2, sample_rate=SAMPLE_RATE)
    presence = bandpass_filter(clean, 1400.0, 5800.0, order=2, sample_rate=SAMPLE_RATE)
    gloss = soft_clip(clean + presence * np.float32(0.35), drive=1.45)
    return ping_pong_delay(
        gloss, delay_samples=SAMPLES_PER_BEAT // 2, feedback=0.30, mix=0.24, sample_rate=SAMPLE_RATE
    )
