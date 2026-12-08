# SPDX-License-Identifier: CC-BY-SA-4.0
# Copyright 2026 Dustin Massop
"""Forest Sprint pattern generators: 80/20 retro-modern chiptune drums, NES bass & 3-voice counterpoint."""

from __future__ import annotations

import numpy as np

from config import note_to_midi
from groovebox import (
    ChipArpSequencer,
    ChipNoteEvent,
    ChiptuneCounterpointEngine,
    StepEvent,
    VelocityRoundRobinVoice,
    euclidean_pattern,
    humanize_grid,
    render_choke_group,
    render_note_repeat,
    render_step_sequence,
)
from synth import (
    effect_dotted_delay,
    highpass_filter,
    lowpass_filter,
    make_stereo_buffer,
    mix_into,
    parallel_drum_glue,
    soft_clip,
    stereo_reverb_swell,
    stereo_width_sculpt,
    synth_8bit_click,
    synth_8bit_kick,
    synth_glitch_snare_hat,
    synth_harmony_pad,
    synth_nes_triangle_bass,
    synth_pulse_duty_lead,
    transient_shaper,
)
from tracks.forest_sprint.config import (
    BASS_ROOT_8BAR,
    BPM,
    CHORD_PROGRESSION_8BAR,
    HARMONY_TRACK,
    SAMPLE_RATE,
    SAMPLES_PER_BAR,
    freq_of,
    step_to_sample,
)

# ---------------------------------------------------------------------------
# Catchy 8-Bar Chiptune Hooks (D Major / Mixolydian, 128 16th-note steps)
# Format: (step, note, duration_steps, velocity, duty, slide_from)
# ---------------------------------------------------------------------------

MAIN_HOOK_A: tuple[tuple[float, str, float, float, float | tuple[float, ...], str | None], ...] = (
    # Bar 1 (D): bright leaping trailhead sprint motif
    (0.0, "D5", 1.5, 0.98, 0.25, None),
    (2.0, "F#5", 1.5, 0.95, 0.25, None),
    (4.0, "A5", 2.0, 1.00, (0.25, 0.50), None),
    (6.0, "F#5", 1.5, 0.90, 0.25, None),
    (8.0, "D5", 1.5, 0.92, 0.125, None),
    (10.0, "E5", 1.5, 0.94, 0.25, None),
    (12.0, "F#5", 2.5, 0.98, (0.25, 0.50), None),
    # Bar 2 (A/C#): energetic forward answer
    (16.0, "E5", 2.0, 0.96, 0.25, None),
    (18.0, "C#5", 1.5, 0.90, 0.125, None),
    (20.0, "E5", 2.0, 0.95, 0.25, None),
    (22.0, "A5", 2.5, 1.02, (0.125, 0.25), "E5"),
    (26.0, "G5", 1.5, 0.92, 0.25, None),
    (28.0, "F#5", 1.5, 0.92, 0.25, None),
    (30.0, "E5", 1.5, 0.90, 0.25, None),
    # Bar 3 (Bm7): playful bounce leaving tail space
    (32.0, "F#5", 2.0, 0.98, 0.25, None),
    (34.0, "D5", 1.5, 0.90, 0.125, None),
    (36.0, "B4", 1.5, 0.88, 0.25, None),
    (38.0, "D5", 2.0, 0.94, 0.25, None),
    (40.0, "F#5", 2.5, 0.98, (0.25, 0.50), None),
    (44.0, "A5", 2.0, 1.00, 0.25, None),
    # Bar 4 (Gmaj7): melodic peak + 6-step rest pocket for counter_harmony answer
    (48.0, "G5", 2.5, 1.00, (0.25, 0.50), None),
    (51.0, "F#5", 1.5, 0.92, 0.25, None),
    (53.0, "E5", 1.5, 0.90, 0.25, None),
    (55.0, "D5", 2.5, 0.95, 0.50, None),
    # Bar 5 (Em7): climbing forest breeze
    (64.0, "E5", 1.5, 0.94, 0.25, None),
    (66.0, "G5", 1.5, 0.96, 0.25, None),
    (68.0, "B5", 2.5, 1.02, (0.125, 0.25), "G5"),
    (71.0, "A5", 1.5, 0.94, 0.25, None),
    (74.0, "G5", 1.5, 0.92, 0.25, None),
    (76.0, "F#5", 1.5, 0.92, 0.25, None),
    (78.0, "E5", 1.5, 0.90, 0.125, None),
    # Bar 6 (A7sus4): suspension + 4-step counter pocket
    (80.0, "A5", 2.0, 0.98, 0.25, None),
    (82.0, "G5", 1.5, 0.92, 0.25, None),
    (84.0, "E5", 2.0, 0.94, 0.25, None),
    (86.0, "D5", 2.0, 0.92, 0.25, None),
    (88.0, "E5", 3.0, 0.96, (0.25, 0.50), None),
    # Bar 7 (D Mixolydian lift): high D6 -> C6 sparkle
    (96.0, "F#5", 1.5, 0.96, 0.25, None),
    (98.0, "A5", 1.5, 0.98, 0.25, None),
    (100.0, "D6", 3.0, 1.04, (0.125, 0.25, 0.50), "A5"),
    (104.0, "C6", 1.5, 0.98, 0.125, None),
    (106.0, "B5", 1.5, 0.96, 0.25, None),
    (108.0, "A5", 2.0, 0.98, 0.25, None),
    (110.0, "F#5", 1.5, 0.94, 0.25, None),
    # Bar 8 (A7sus4): crisp turnaround leaving steps 120..127 open for counter/arp
    (112.0, "E5", 2.5, 0.96, 0.25, None),
    (115.0, "G5", 1.5, 0.94, 0.125, None),
    (117.0, "A5", 2.5, 1.00, (0.25, 0.50), None),
)

CANOPY_HOOK_B: tuple[tuple[float, str, float, float, float | tuple[float, ...], str | None], ...] = (
    # Bar 1 (D): playful canopy leaping runs
    (0.0, "A5", 1.5, 1.00, 0.25, None),
    (2.0, "F#5", 1.0, 0.94, 0.125, None),
    (3.0, "D5", 1.0, 0.92, 0.125, None),
    (4.0, "F#5", 1.5, 0.96, 0.25, None),
    (6.0, "A5", 2.0, 1.00, 0.25, None),
    (8.0, "D6", 2.0, 1.04, (0.125, 0.25), "A5"),
    (10.0, "A5", 1.5, 0.96, 0.25, None),
    (12.0, "F#5", 2.5, 0.96, 0.50, None),
    # Bar 2 (A/C#): nimble 16th-note chip flourish
    (16.0, "E5", 1.5, 0.96, 0.25, None),
    (18.0, "A5", 1.5, 0.98, 0.25, None),
    (20.0, "C#6", 2.0, 1.02, (0.25, 0.50), "A5"),
    (22.0, "B5", 1.0, 0.94, 0.125, None),
    (23.0, "A5", 1.0, 0.94, 0.125, None),
    (24.0, "G5", 2.0, 0.94, 0.25, None),
    (26.0, "E5", 2.0, 0.92, 0.25, None),
    # Bar 3 (Bm7): syncopated jump
    (32.0, "B5", 2.0, 1.00, 0.25, None),
    (34.0, "A5", 1.5, 0.94, 0.25, None),
    (36.0, "F#5", 2.0, 0.96, 0.25, None),
    (38.0, "D5", 1.5, 0.90, 0.125, None),
    (40.0, "F#5", 1.5, 0.94, 0.25, None),
    (42.0, "A5", 2.0, 0.98, 0.25, None),
    (44.0, "B5", 2.5, 1.02, (0.25, 0.50), None),
    # Bar 4 (Gmaj7): sunlit plateau + counter rest pocket
    (48.0, "B5", 2.0, 1.00, 0.25, None),
    (50.0, "A5", 1.5, 0.94, 0.25, None),
    (52.0, "G5", 2.0, 0.96, 0.25, None),
    (54.0, "F#5", 2.5, 0.96, 0.50, None),
    # Bar 5 (Em7): sparkling climb
    (64.0, "G5", 1.5, 0.96, 0.25, None),
    (66.0, "B5", 1.5, 0.98, 0.25, None),
    (68.0, "D6", 2.0, 1.04, (0.125, 0.25), "B5"),
    (70.0, "B5", 1.5, 0.94, 0.25, None),
    (72.0, "G5", 1.5, 0.92, 0.125, None),
    (74.0, "A5", 1.5, 0.94, 0.25, None),
    (76.0, "B5", 2.5, 0.98, 0.25, None),
    # Bar 6 (A7sus4): bright answer + breath
    (80.0, "A5", 2.5, 1.00, (0.25, 0.50), None),
    (83.0, "G5", 1.5, 0.94, 0.25, None),
    (85.0, "E5", 2.0, 0.94, 0.25, None),
    (88.0, "G5", 2.5, 0.96, 0.25, None),
    # Bar 7 (D Mixolydian): triumphant leap
    (96.0, "D6", 2.0, 1.04, (0.125, 0.25), None),
    (98.0, "C6", 1.5, 0.98, 0.125, None),
    (100.0, "B5", 1.5, 0.96, 0.25, None),
    (102.0, "A5", 1.5, 0.96, 0.25, None),
    (104.0, "F#5", 1.5, 0.94, 0.25, None),
    (106.0, "A5", 1.5, 0.98, 0.25, None),
    (108.0, "D6", 2.5, 1.04, (0.25, 0.50), "A5"),
    # Bar 8 (A7sus4): crisp 16th-note turnaround pickup
    (112.0, "A5", 2.0, 0.98, 0.25, None),
    (114.0, "G5", 1.5, 0.94, 0.25, None),
    (116.0, "E5", 2.0, 0.96, 0.25, None),
    (124.0, "G5", 1.0, 0.92, 0.125, None),
    (125.0, "A5", 1.0, 0.96, 0.125, None),
    (126.0, "B5", 1.0, 0.98, 0.125, None),
    (127.0, "C#6", 1.0, 1.00, 0.125, None),
)

BREAKDOWN_ECHO_HOOK: tuple[
    tuple[float, str, float, float, float | tuple[float, ...], str | None], ...
] = (
    # Sunlit Clearing Breakdown: gentle, spacious 50% square echoes over shimmering chimes
    (0.0, "D5", 3.0, 0.72, 0.50, None),
    (6.0, "F#5", 2.5, 0.68, 0.50, None),
    (10.0, "A5", 3.5, 0.74, (0.50, 0.25), None),
    (16.0, "E5", 3.0, 0.70, 0.50, None),
    (24.0, "A5", 3.5, 0.72, 0.50, None),
    (32.0, "F#5", 3.0, 0.70, 0.50, None),
    (40.0, "D5", 3.5, 0.68, 0.50, None),
    (48.0, "G5", 3.5, 0.74, (0.50, 0.25), None),
    (56.0, "F#5", 3.0, 0.68, 0.50, None),
    (64.0, "E5", 3.0, 0.70, 0.50, None),
    (70.0, "B5", 3.5, 0.76, 0.50, "G5"),
    (80.0, "A5", 3.5, 0.72, 0.50, None),
    (88.0, "E5", 3.0, 0.68, 0.50, None),
    (96.0, "F#5", 2.5, 0.74, 0.50, None),
    (100.0, "D6", 4.0, 0.78, (0.25, 0.50), "A5"),
    (112.0, "A5", 3.5, 0.74, 0.50, None),
)

OVERDRIVE_CADENCE_8BAR: tuple[
    tuple[float, str, float, float, float | tuple[float, ...], str | None], ...
] = (
    # Bars 137-140: high-velocity summit sprints with rapid 16th-note chip runs
    (0.0, "D6", 1.5, 1.04, 0.125, None),
    (2.0, "A5", 1.0, 0.96, 0.125, None),
    (3.0, "F#5", 1.0, 0.96, 0.25, None),
    (4.0, "A5", 1.5, 1.00, 0.25, None),
    (6.0, "D6", 2.0, 1.04, (0.125, 0.25), None),
    (8.0, "C#6", 1.0, 0.98, 0.125, None),
    (9.0, "B5", 1.0, 0.96, 0.125, None),
    (10.0, "A5", 1.5, 0.98, 0.25, None),
    (12.0, "F#5", 1.0, 0.94, 0.125, None),
    (13.0, "G5", 1.0, 0.96, 0.125, None),
    (14.0, "A5", 1.5, 1.00, 0.25, None),
    # Bar 138 (A/C#)
    (16.0, "C#6", 2.0, 1.02, (0.125, 0.25), None),
    (18.0, "A5", 1.5, 0.96, 0.25, None),
    (20.0, "E5", 1.5, 0.94, 0.25, None),
    (22.0, "A5", 1.5, 0.98, 0.25, None),
    (24.0, "C#6", 1.0, 1.00, 0.125, None),
    (25.0, "B5", 1.0, 0.96, 0.125, None),
    (26.0, "A5", 1.0, 0.96, 0.125, None),
    (27.0, "G5", 1.0, 0.94, 0.125, None),
    (28.0, "F#5", 2.0, 0.98, 0.25, None),
    (30.0, "E5", 1.5, 0.94, 0.25, None),
    # Bar 139 (Bm7)
    (32.0, "B5", 2.0, 1.02, 0.25, None),
    (34.0, "F#5", 1.5, 0.96, 0.25, None),
    (36.0, "D5", 1.5, 0.92, 0.25, None),
    (38.0, "F#5", 1.5, 0.96, 0.25, None),
    (40.0, "B5", 2.5, 1.02, (0.25, 0.50), None),
    (44.0, "D6", 2.0, 1.04, 0.125, "B5"),
    # Bar 140 (Gmaj7)
    (48.0, "G5", 1.5, 0.98, 0.25, None),
    (50.0, "B5", 1.5, 1.00, 0.25, None),
    (52.0, "D6", 2.5, 1.04, (0.125, 0.25), None),
    (56.0, "B5", 2.0, 0.98, 0.25, None),
    (58.0, "A5", 2.0, 0.98, 0.25, None),
    (60.0, "G5", 2.0, 0.96, 0.25, None),
    # Bar 141 (Em7)
    (64.0, "E5", 1.0, 0.96, 0.125, None),
    (65.0, "F#5", 1.0, 0.96, 0.125, None),
    (66.0, "G5", 1.0, 0.98, 0.125, None),
    (67.0, "A5", 1.0, 1.00, 0.125, None),
    (68.0, "B5", 2.5, 1.04, (0.25, 0.50), None),
    (72.0, "G5", 1.5, 0.96, 0.25, None),
    (74.0, "B5", 2.0, 1.00, 0.25, None),
    (76.0, "D6", 2.5, 1.04, 0.25, None),
    # Bar 142 (A7sus4)
    (80.0, "A5", 2.0, 1.02, 0.25, None),
    (82.0, "G5", 1.5, 0.96, 0.25, None),
    (84.0, "E5", 1.5, 0.96, 0.25, None),
    (86.0, "G5", 1.5, 0.98, 0.25, None),
    (88.0, "A5", 1.0, 1.00, 0.125, None),
    (89.0, "B5", 1.0, 1.02, 0.125, None),
    (90.0, "C#6", 1.0, 1.04, 0.125, None),
    (91.0, "D6", 2.5, 1.06, (0.125, 0.25), None),
    # Bar 143 (A7sus4 -> ascending triumphant fanfare build)
    (96.0, "E5", 1.5, 1.00, 0.25, None),
    (98.0, "G5", 1.5, 1.02, 0.25, None),
    (100.0, "A5", 2.0, 1.04, 0.25, None),
    (104.0, "B5", 2.0, 1.06, (0.25, 0.50), None),
    (108.0, "C#6", 3.0, 1.08, (0.125, 0.25, 0.50), None),
    # Bar 144 (D): decisive triumphant D-major cadence!
    (112.0, "D6", 2.0, 1.10, (0.125, 0.25), None),
    (114.0, "A5", 1.5, 1.04, 0.25, None),
    (116.0, "F#5", 1.5, 1.04, 0.25, None),
    (118.0, "A5", 1.5, 1.06, 0.25, None),
    (120.0, "D6", 6.0, 1.12, (0.125, 0.25, 0.50), "A5"),
)


def _to_chip_events(
    raw_pattern: tuple[tuple[float, str, float, float, float | tuple[float, ...], str | None], ...],
) -> list[ChipNoteEvent]:
    """Convert raw pattern tuple rows into ChipNoteEvent instances."""
    return [
        ChipNoteEvent(
            step=st,
            note=note,
            duration_steps=dur,
            velocity=vel,
            duty=duty,
            slide_from=s_from,
        )
        for st, note, dur, vel, duty, s_from in raw_pattern
    ]


# ---------------------------------------------------------------------------
# 1. Crisp 8-Bit / 16-Bit Chiptune Drums + Light Modern Glue (`drums_chip`)
# ---------------------------------------------------------------------------


def drums_chip_loop(  # pylint: disable=too-many-locals,too-many-branches,too-many-statements
    bars: int = 8,
    *,
    mode: str = "sprint",
    seed: int = 7501,
) -> tuple[np.ndarray, np.ndarray]:
    """Render upbeat 8-bit chiptune drums with light parallel_drum_glue (returns drums, sc_trigger).

    Modes:
    - ``"sprint"``: Immediate Bar 1 full-speed 148 BPM bouncy kick + crisp LFSR snare & hats.
    - ``"canopy"``: Driving syncopated kicks + lively 16th choked hats & woodblock clicks.
    - ``"breakdown"``: Heavy kicks drop out completely (0 kicks); soft ticks & gentle air hats only.
    - ``"return"``: Slams back to full speed with punchy kick/snare & double-time 16th energy.
    - ``"overdrive"``: Peak driving drums + rapid 16th-note chip fills at phrase ends.
    - ``"cadence"``: Final 8 bars ending in a decisive triumphant Bar 144 D-major cadence hit.
    """
    n_bars = max(1, int(bars))
    total_samples = n_bars * SAMPLES_PER_BAR
    drums = make_stereo_buffer(total_samples)
    sc_trigger = make_stereo_buffer(total_samples)

    kick_base = synth_8bit_kick(
        duration=0.22, start_freq=185.0, end_freq=48.0, sweep_ms=34.0, bits=5, decimate=3
    )
    snare_base = synth_glitch_snare_hat(
        duration=0.14, style="snare", bits=5, decimate=3, seed=seed + 11
    )
    hat_closed = synth_glitch_snare_hat(
        duration=0.048, style="hat", bits=5, decimate=2, seed=seed + 23
    )
    hat_open = synth_glitch_snare_hat(
        duration=0.135, style="hat", bits=5, decimate=2, seed=seed + 37
    )
    click_hi = synth_8bit_click(pitch_hz=1240.0, duration=0.036, bits=5, decimate=2)
    click_lo = synth_8bit_click(pitch_hz=820.0, duration=0.042, bits=5, decimate=2)

    snare_rr = VelocityRoundRobinVoice(
        snare_base, layers=4, pitch_cents=8.0, lpf_min_hz=5200.0, lpf_max_hz=15500.0, seed=seed + 41
    )
    hat_c_rr = VelocityRoundRobinVoice(
        hat_closed, layers=4, pitch_cents=12.0, lpf_min_hz=7200.0, lpf_max_hz=16500.0, seed=seed + 53
    )
    hat_o_rr = VelocityRoundRobinVoice(
        hat_open, layers=3, pitch_cents=9.0, lpf_min_hz=8000.0, lpf_max_hz=16500.0, seed=seed + 67
    )

    # 1) Kick & Snare layer (zero heavy kicks in breakdown!)
    if mode != "breakdown":
        for b_idx in range(n_bars):
            bar_off = b_idx * SAMPLES_PER_BAR
            is_final_bar = mode == "cadence" and b_idx == n_bars - 1
            if is_final_bar:
                # Decisive triumphant cadence hits on Bar 144 (beat 1, beat 2&, beat 3 hold)
                for st, vel in ((0, 1.08), (6, 0.94), (8, 1.12)):
                    pos = bar_off + step_to_sample(st)
                    mix_into(drums, kick_base, pos, gain=vel * 0.95)
                    mix_into(sc_trigger, kick_base, pos, gain=vel)
                for st, vel in ((4, 0.96), (8, 1.05)):
                    pos = bar_off + step_to_sample(st)
                    mix_into(drums, snare_rr.hit(vel), pos, gain=vel * 0.85, pan=0.05)
                continue

            if mode in ("overdrive", "return", "cadence"):
                kick_steps = [0, 3, 6, 8, 10, 14] if (b_idx % 2 == 1) else [0, 6, 8, 11, 14]
            elif mode == "canopy":
                kick_steps = [0, 6, 8, 14] if (b_idx % 2 == 0) else [0, 3, 8, 10, 14]
            else:  # "sprint"
                kick_steps = [0, 6, 8, 14] if (b_idx % 2 == 0) else [0, 6, 8, 11]

            k_hum = humanize_grid(
                kick_steps, SAMPLES_PER_BAR, swing=0.50, jitter_ms=0.6, seed=seed + b_idx * 17
            )
            for pos_in_bar, vel_m in k_hum:
                pos = bar_off + pos_in_bar
                mix_into(drums, kick_base, pos, gain=0.92 * vel_m)
                mix_into(sc_trigger, kick_base, pos, gain=0.95 * vel_m)

            # Snare on beats 2 & 4 + playful chiptune turnaround fills on every 4th/8th bar
            snare_events = [(4, 0.96), (12, 1.00)]
            if b_idx % 4 == 3:
                if mode in ("overdrive", "cadence"):
                    snare_events.extend([(13, 0.72), (14, 0.86), (15, 0.98)])
                else:
                    snare_events.extend([(14, 0.78), (15, 0.90)])
            elif b_idx % 2 == 1 and mode in ("canopy", "return", "overdrive"):
                snare_events.append((15, 0.62))

            for st, vel in snare_events:
                pos = bar_off + step_to_sample(st)
                s_hit = snare_rr.hit(vel)
                mix_into(drums, s_hit, pos, gain=vel * 0.84, pan=0.04)
                if st in (4, 12):
                    mix_into(sc_trigger, s_hit, pos, gain=vel * 0.55)

            # Rapid 16th-note chip tom/click fill on bar 8 (or bar 7 of cadence)
            if (b_idx == n_bars - 1 and mode != "cadence") or (
                mode == "cadence" and b_idx == n_bars - 2
            ):
                fill_steps = [8, 9, 10, 11, 12, 13, 14, 15]
                fill_pitches = [1320.0, 1180.0, 1040.0, 920.0, 820.0, 740.0, 660.0, 580.0]
                for f_st, f_hz in zip(fill_steps, fill_pitches):
                    f_click = synth_8bit_click(pitch_hz=f_hz, duration=0.044, bits=5, decimate=2)
                    f_pan = -0.35 + 0.70 * ((f_st - 8) / 7.0)
                    mix_into(drums, f_click, bar_off + step_to_sample(f_st), gain=0.68, pan=f_pan)

    # 2) Choked 8-bit Hi-Hats (`render_choke_group`) + Euclidean chip ticks
    hat_events: list[tuple[int, np.ndarray, float, float]] = []
    for b_idx in range(n_bars):
        if mode == "cadence" and b_idx == n_bars - 1:
            hat_events.append((b_idx * SAMPLES_PER_BAR + step_to_sample(8), hat_o_rr.hit(0.95), 0.72, 0.22))
            continue
        bar_off = b_idx * SAMPLES_PER_BAR
        if mode == "breakdown":
            # Soft sparse offbeat air ticks during Sunlit Clearing Breakdown
            steps_hat = [2, 6, 10, 14]
        elif mode in ("canopy", "return", "overdrive", "cadence"):
            steps_hat = list(range(16))
        else:
            steps_hat = [0, 2, 4, 6, 8, 10, 12, 14, 15]

        h_hum = humanize_grid(
            steps_hat, SAMPLES_PER_BAR, swing=0.51, jitter_ms=0.8, seed=seed + 200 + b_idx * 13
        )
        for st, (pos_in_bar, vel_m) in zip(steps_hat, h_hum):
            is_open = (mode != "breakdown") and (st in (6, 14) and b_idx % 2 == 1)
            base_g = 0.28 if mode == "breakdown" else (0.58 if is_open else 0.44)
            smp = hat_o_rr.hit(vel_m) if is_open else hat_c_rr.hit(vel_m)
            h_pan = -0.18 if (st % 2 == 0) else 0.20
            hat_events.append((bar_off + pos_in_bar, smp, base_g * vel_m, h_pan))

    hats_buf = render_choke_group(hat_events, total_samples, choke_fade_ms=3.5, sample_rate=SAMPLE_RATE)
    drums += hats_buf

    # Playful Euclidean 8-bit woodblock clicks (`E(5, 16)`) adding retro platformer bounce
    if mode in ("canopy", "return", "overdrive", "breakdown"):
        eu_steps = euclidean_pattern(5, 16, rotation=2 if mode != "breakdown" else 1)
        click_evs = [
            StepEvent(
                step=int(st),
                note_or_fn=click_hi if (i % 2 == 0) else click_lo,
                velocity=(0.24 if mode == "breakdown" else 0.36),
                pan=(-0.28 if (i % 2 == 0) else 0.28),
            )
            for i, st in enumerate(eu_steps)
        ]
        click_bars = n_bars - 1 if mode == "cadence" else n_bars
        clicks_buf = render_step_sequence(
            click_evs,
            SAMPLES_PER_BAR,
            bars=max(1, click_bars),
            swing=0.50,
            jitter_ms=0.5,
            seed=seed + 313,
        )
        mix_into(drums, clicks_buf, 0, gain=1.0)

    # 80/20 Retro-Modern polish: subtle transient snap & light New York parallel drum glue (20% wet)
    if mode != "breakdown":
        drums = transient_shaper(drums, attack_boost=0.22, sustain_cut=0.14, sample_rate=SAMPLE_RATE)
        drums = parallel_drum_glue(
            drums,
            threshold_db=-17.0,
            ratio=4.0,
            wet=0.22,
            attack_ms=4.5,
            release_ms=55.0,
            sample_rate=SAMPLE_RATE,
        )
    return drums.astype(np.float32), sc_trigger.astype(np.float32)


def make_breakdown_exit_fill_1bar(seed: int = 7599) -> np.ndarray:
    """Crisp Bar 80 snare + 8-bit chip note-repeat buildup slamming back into Stage 4."""
    snare = synth_glitch_snare_hat(duration=0.14, style="snare", bits=5, decimate=3, seed=seed)
    fill = render_note_repeat(
        snare,
        samples_per_bar=SAMPLES_PER_BAR,
        rate_stages=((1.0, "1/4"), (1.0, "1/8"), (1.0, "1/16"), (1.0, "1/32")),
        velocity_start=0.52,
        velocity_end=1.04,
        velocity_curve="exp",
        pan_spread=0.24,
        sample_rate=SAMPLE_RATE,
    )
    # Add ascending 8-bit chip pickup blips on final beat into D5
    pickup_notes = ("A4", "B4", "C#5", "D5")
    for idx, n_name in enumerate(pickup_notes):
        blip = synth_pulse_duty_lead(
            freq_of(n_name),
            duration=0.075,
            duty=0.125,
            vibrato_depth=0.0,
            velocity=0.85 + 0.05 * idx,
            seed=seed + 10 + idx,
        )
        pos = step_to_sample(12 + idx)
        mix_into(fill, blip, pos, gain=0.65, pan=-0.20 + 0.14 * idx)
    return fill[:SAMPLES_PER_BAR].astype(np.float32)


# ---------------------------------------------------------------------------
# 2. Bouncy NES Triangle Bass (`triangle_bass`) — Strictly Mono < 120 Hz
# ---------------------------------------------------------------------------


def triangle_bass_loop(  # pylint: disable=too-many-locals
    bars: int = 8,
    *,
    mode: str = "sprint",
    seed: int = 7601,
) -> np.ndarray:
    """Render 16-step 4-bit NES triangle bass (80% crunch + 20% mono sub) locked to D Major."""
    n_bars = max(1, int(bars))
    total_samples = n_bars * SAMPLES_PER_BAR
    mono_buf = np.zeros(total_samples, dtype=np.float32)

    for b_idx in range(n_bars):
        bar_off = b_idx * SAMPLES_PER_BAR
        is_final_bar = mode == "cadence" and b_idx == n_bars - 1
        if is_final_bar:
            # Triumphant D2 -> D3 -> D2 decisive cadence
            notes_bar = (
                (0, "D2", 2.0, 1.06),
                (2, "D3", 1.5, 0.96),
                (4, "A2", 2.0, 1.00),
                (6, "A2", 1.5, 0.96),
                (8, "D2", 6.5, 1.12),
            )
        else:
            root_name = BASS_ROOT_8BAR[b_idx % len(BASS_ROOT_8BAR)]
            root_midi = note_to_midi(root_name)
            oct_midi = root_midi + 12
            fifth_midi = root_midi + 7
            next_root_midi = note_to_midi(BASS_ROOT_8BAR[(b_idx + 1) % len(BASS_ROOT_8BAR)])
            lead_in_midi = (
                next_root_midi - 2 if (next_root_midi - root_midi) > 0 else next_root_midi + 2
            )
            lead_in_midi = HARMONY_TRACK.snap_to_harmony(
                lead_in_midi, bar=(b_idx % 8) + 1, mode="scale"
            )

            if mode == "breakdown":
                # Soft breathing triangle bass during Sunlit Clearing Breakdown
                notes_bar = (
                    (0, root_midi, 6.0, 0.68),
                    (8, fifth_midi, 5.5, 0.62),
                )
            elif mode in ("overdrive", "return", "cadence"):
                # Driving octave-bouncing 8th/16th NES adventure bass
                notes_bar = (
                    (0, root_midi, 1.8, 1.02),
                    (2, oct_midi, 1.4, 0.92),
                    (4, root_midi, 1.8, 0.98),
                    (6, fifth_midi, 1.6, 0.94),
                    (8, root_midi, 1.8, 1.02),
                    (10, oct_midi, 1.4, 0.94),
                    (12, fifth_midi, 1.8, 0.96),
                    (14, lead_in_midi, 1.8, 0.98),
                )
            else:  # "sprint" or "canopy"
                notes_bar = (
                    (0, root_midi, 2.0, 1.00),
                    (2, oct_midi, 1.6, 0.90),
                    (4, root_midi, 1.8, 0.94),
                    (6, fifth_midi, 1.8, 0.92),
                    (8, root_midi, 2.0, 1.00),
                    (10, oct_midi, 1.6, 0.90),
                    (12, fifth_midi, 1.8, 0.94),
                    (14, lead_in_midi, 1.8, 0.96),
                )

        for idx, (st, pitch, dur_st, vel) in enumerate(notes_bar):
            f_hz = freq_of(pitch) if isinstance(pitch, str) else float(440.0 * (2.0 ** ((pitch - 69) / 12.0)))
            dur_s = (dur_st * (SAMPLES_PER_BAR / 16.0)) / float(SAMPLE_RATE)
            note_sig = synth_nes_triangle_bass(
                f_hz,
                duration=dur_s,
                retro_mix=0.80,
                punch_semitones=4.0 if mode == "breakdown" else 7.0,
                punch_ms=12.0 if mode == "breakdown" else 16.0,
                cutoff_hz=2400.0 if mode == "breakdown" else 4200.0,
                velocity=vel,
                seed=seed + b_idx * 29 + idx,
                sample_rate=SAMPLE_RATE,
            )
            pos = bar_off + step_to_sample(st)
            end = min(total_samples, pos + note_sig.shape[0])
            if end > pos:
                mono_buf[pos:end] += note_sig[: end - pos]

    # Strictly mono stereo pair (L == R) keeping < 120 Hz rock solid
    mono_buf = soft_clip(mono_buf, drive=1.12)
    return np.column_stack((mono_buf, mono_buf)).astype(np.float32)


# ---------------------------------------------------------------------------
# 3. 3-Voice Chiptune Counterpoint (`lead_pulse`, `counter_harmony`, `chip_arp_sparkle`)
# ---------------------------------------------------------------------------


def render_counterpoint_8bars(  # pylint: disable=too-many-arguments,too-many-locals,too-many-statements
    *,
    variant: str = "sprint",
    start_bar: int = 1,
    seed: int = 7701,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Render interlocking (lead_pulse, counter_harmony, chip_arp_sparkle) 8-bar stereo clips."""
    bars = 8
    if variant == "canopy":
        raw_hook = CANOPY_HOOK_B
        prefer_iv = "third_below"
        arp_rate_hz: float | None = 48.0
        arp_div: str | None = None
        arp_pat = "up_down"
        arp_oct = 5
        arp_mask = (1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 1)
        lead_gain, counter_gain, arp_gain = 0.90, 0.70, 0.54
    elif variant == "breakdown":
        raw_hook = BREAKDOWN_ECHO_HOOK
        prefer_iv = "sixth_below"
        arp_rate_hz = None
        arp_div = "1/32"
        arp_pat = "ping_pong"
        arp_oct = 5
        arp_mask = (1, 1, 1, 1, 1, 1, 0, 0, 1, 1, 1, 1, 1, 1, 0, 0)
        lead_gain, counter_gain, arp_gain = 0.66, 0.46, 0.64
    elif variant == "return":
        raw_hook = MAIN_HOOK_A
        prefer_iv = "third_above"
        arp_rate_hz = 54.0
        arp_div = None
        arp_pat = "up"
        arp_oct = 5
        arp_mask = None
        lead_gain, counter_gain, arp_gain = 0.92, 0.74, 0.56
    elif variant == "overdrive":
        raw_hook = CANOPY_HOOK_B
        prefer_iv = "third_above"
        arp_rate_hz = 60.0
        arp_div = None
        arp_pat = "up_down"
        arp_oct = 5
        arp_mask = None
        lead_gain, counter_gain, arp_gain = 0.94, 0.76, 0.58
    elif variant == "cadence":
        raw_hook = OVERDRIVE_CADENCE_8BAR
        prefer_iv = "third_below"
        arp_rate_hz = 50.0
        arp_div = None
        arp_pat = "up"
        arp_oct = 5
        arp_mask = None
        lead_gain, counter_gain, arp_gain = 0.96, 0.78, 0.56
    else:  # "sprint" (Stage 1: immediate catchy main hook + answering counter-harmony)
        raw_hook = MAIN_HOOK_A
        prefer_iv = "third_below"
        arp_rate_hz = 45.0
        arp_div = None
        arp_pat = "up"
        arp_oct = 5
        arp_mask = (1, 1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0)
        lead_gain, counter_gain, arp_gain = 0.90, 0.66, 0.46

    engine = ChiptuneCounterpointEngine(
        samples_per_bar=SAMPLES_PER_BAR,
        harmony=HARMONY_TRACK,
        steps_per_bar=16,
        lead_duty=0.50 if variant == "breakdown" else 0.25,
        counter_duty=0.50,
        arp_duty=0.25 if variant == "breakdown" else 0.125,
        arp_rate_hz=arp_rate_hz,
        arp_division=arp_div,
        lead_pan=-0.08,
        counter_pan=0.28,
        arp_pan=-0.26,
        seed=seed,
        sample_rate=SAMPLE_RATE,
    )

    voices = engine.render(
        _to_chip_events(raw_hook),
        bars=bars,
        start_bar=start_bar,
        answer_in_rests=True,
        harmonize_lead=True,
        prefer_interval=prefer_iv,
        arp_octave=arp_oct,
        arp_pattern=arp_pat,
        arp_active=True,
        arp_gate_mask=arp_mask,
        lead_vibrato_depth=0.0065 if variant != "breakdown" else 0.0045,
        lead_gain=lead_gain,
        counter_gain=counter_gain,
        arp_gain=arp_gain,
    )

    lead = voices["lead"]
    counter = voices["counter"]
    arp = voices["arp"]

    # Trim final Bar 144 tail cleanly in cadence mode so the final D-major hit rings crisp and ends
    if variant == "cadence":
        arp_seq = ChipArpSequencer(
            SAMPLES_PER_BAR,
            rate_hz=50.0,
            duty=0.25,
            pattern="up",
            octave_span=2,
            seed=seed + 77,
        )
        bar8_s0 = 7 * SAMPLES_PER_BAR
        arp[bar8_s0:] = 0.0
        final_chord_arp = arp_seq.render_chord(
            ("D5", "F#5", "A5", "D6"),
            duration_samples=int(SAMPLES_PER_BAR * 0.88),
            velocity=0.88,
            pan=-0.18,
        )
        mix_into(arp, final_chord_arp, bar8_s0, gain=0.62)

    # 80/20 Retro-Modern polish: light dotted-eighth echo (16% wet normal, 24% wet in breakdown)
    delay_mix = 0.24 if variant == "breakdown" else 0.15
    lead = effect_dotted_delay(
        lead, bpm=float(BPM), mix=delay_mix, feedback=0.34, cutoff_hz=3800.0, sample_rate=SAMPLE_RATE
    )
    arp = effect_dotted_delay(
        arp,
        bpm=float(BPM),
        mix=0.26 if variant == "breakdown" else 0.14,
        feedback=0.38 if variant == "breakdown" else 0.28,
        cutoff_hz=4600.0,
        sample_rate=SAMPLE_RATE,
    )

    if variant == "breakdown":
        arp = stereo_reverb_swell(
            arp, wet_curve=0.26, feedback=0.72, damp=0.40, sample_rate=SAMPLE_RATE
        )
        lead = stereo_reverb_swell(
            lead, wet_curve=0.20, feedback=0.68, damp=0.42, sample_rate=SAMPLE_RATE
        )

    # Gentle stereo sculpting keeping lows clean and widening upper chiptune sparkle slightly
    counter = stereo_width_sculpt(counter, sub_mono_hz=140.0, mid_width=1.12, high_width=1.22)
    arp = stereo_width_sculpt(arp, sub_mono_hz=160.0, mid_width=1.18, high_width=1.32)

    return lead.astype(np.float32), counter.astype(np.float32), arp.astype(np.float32)


# ---------------------------------------------------------------------------
# 4. Subtle Warm Modern Stereo Pad Bed (`modern_pad_glow`) — 20% Modern Polish
# ---------------------------------------------------------------------------


def modern_pad_glow_loop(
    bars: int = 8,
    *,
    mode: str = "warm",
) -> np.ndarray:
    """Render subtle warm stereo D Major / Mixolydian pad bed tucked cleanly behind chip voices."""
    n_bars = max(1, int(bars))
    total_samples = n_bars * SAMPLES_PER_BAR
    buf = make_stereo_buffer(total_samples)

    cutoff = 2300.0 if mode == "overdrive" else (2100.0 if mode == "breakdown" else 1750.0)
    bar_dur_s = SAMPLES_PER_BAR / float(SAMPLE_RATE)

    for b_idx in range(n_bars):
        if mode == "cadence" and b_idx == n_bars - 1:
            ch_notes = ("D3", "A3", "D4", "F#4", "A4")
            dur_s = bar_dur_s * 0.92
        elif mode == "cadence" and b_idx == n_bars - 2:
            ch_notes = ("A2", "E3", "G3", "A3", "D4")
            dur_s = bar_dur_s * 1.02
        else:
            _, base_notes = CHORD_PROGRESSION_8BAR[b_idx % len(CHORD_PROGRESSION_8BAR)]
            ch_notes = base_notes
            dur_s = bar_dur_s * 1.04

        freqs = [freq_of(n) for n in ch_notes]
        pad_clip = synth_harmony_pad(
            freqs, duration=dur_s, cutoff_hz=cutoff, sample_rate=SAMPLE_RATE
        )
        mix_into(buf, pad_clip, b_idx * SAMPLES_PER_BAR, gain=0.68)

    buf = highpass_filter(buf, cutoff_hz=150.0, order=2, sample_rate=SAMPLE_RATE)
    buf = lowpass_filter(buf, cutoff_hz=cutoff + 900.0, order=2, sample_rate=SAMPLE_RATE)
    buf = stereo_width_sculpt(buf, sub_mono_hz=160.0, mid_width=1.22, high_width=1.35)
    return buf.astype(np.float32)


__all__ = [
    "BREAKDOWN_ECHO_HOOK",
    "CANOPY_HOOK_B",
    "MAIN_HOOK_A",
    "OVERDRIVE_CADENCE_8BAR",
    "drums_chip_loop",
    "make_breakdown_exit_fill_1bar",
    "modern_pad_glow_loop",
    "render_counterpoint_8bars",
    "triangle_bass_loop",
]
