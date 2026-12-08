# SPDX-License-Identifier: CC-BY-SA-4.0
# Copyright 2026 Dustin Massop
"""Keygen Horizon patterns: .XM tracker drums, FM/NES bass, OPL3 lead & 50 Hz 0xy arps."""
# pylint: disable=too-many-lines,too-many-locals,too-many-arguments,line-too-long

from __future__ import annotations

from typing import Any

import numpy as np

from config import note_to_midi
from groovebox import (
    KeygenBreakLoopSlicer,
    TrackerEffectSequencer,
    TrackerStepEvent,
    render_note_repeat,
)
from synth import (
    effect_dotted_delay,
    highpass_filter,
    lowpass_filter,
    make_stereo_buffer,
    mix_into,
    multiband_split,
    soft_clip,
    stereo_width_sculpt,
    synth_fm_bass,
    synth_nes_triangle_bass,
    synth_opl_fm_bell,
    synth_tracker_orch_hit,
)
from tracks.keygen_horizon.config import (
    ARP_CODES_8BAR,
    BASS_ROOT_8BAR,
    BPM,
    CHORD_PROGRESSION_8BAR,
    HARMONY_TRACK,
    ORCH_STAB_8BAR,
    SAMPLE_RATE,
    SAMPLES_PER_BAR,
    freq_of,
    step_to_sample,
)

# ---------------------------------------------------------------------------
# Melodic Lead Patterns (`lead_opl_fm`: TrackerStepEvent tuples)
# Format: (step, note, duration_steps, velocity, effect, duty)
# ---------------------------------------------------------------------------

LeadRow = tuple[float, str, float, float, str | None, float]

# Section 1 (Bars 1-16): Cracktro Launch — fast, catchy late-90s F# Minor / Dorian hook
MAIN_LEAD_8BAR: tuple[LeadRow, ...] = (
    # Bar 1 (F#m7)
    (0.0, "F#5", 1.8, 1.00, None, 0.25),
    (2.0, "A5", 1.8, 0.98, None, 0.25),
    (4.0, "C#6", 2.8, 1.06, "338", 0.125),
    (7.0, "B5", 1.8, 0.96, None, 0.25),
    (9.0, "A5", 1.8, 0.98, None, 0.25),
    (11.0, "F#5", 1.8, 0.96, None, 0.25),
    (13.0, "E5", 1.4, 0.92, None, 0.25),
    (14.5, "F#5", 1.4, 0.98, "340", 0.25),
    # Bar 2 (Dmaj7)
    (16.0, "A5", 1.8, 1.02, None, 0.25),
    (18.0, "F#5", 1.8, 0.96, None, 0.25),
    (20.0, "D5", 1.8, 0.94, None, 0.25),
    (22.0, "F#5", 1.8, 0.98, None, 0.25),
    (24.0, "A5", 2.8, 1.04, "330", 0.125),
    (27.0, "C#6", 2.8, 1.06, "338", 0.125),
    (30.0, "A5", 1.8, 0.96, None, 0.25),
    # Bar 3 (E6)
    (32.0, "B5", 1.8, 1.02, None, 0.25),
    (34.0, "G#5", 1.8, 0.96, None, 0.25),
    (36.0, "E5", 1.8, 0.94, None, 0.25),
    (38.0, "G#5", 1.8, 0.98, None, 0.25),
    (40.0, "B5", 2.8, 1.05, "338", 0.125),
    (43.0, "C#6", 2.8, 1.06, "330", 0.125),
    (46.0, "B5", 1.8, 0.96, None, 0.25),
    # Bar 4 (C#m7): end-of-phrase E92 32nd-note tracker retrigger!
    (48.0, "G#5", 1.8, 1.00, None, 0.25),
    (50.0, "E5", 1.8, 0.95, None, 0.25),
    (52.0, "G#5", 1.8, 0.98, None, 0.25),
    (54.0, "B5", 1.8, 1.02, None, 0.25),
    (56.0, "C#6", 3.5, 1.08, "330", 0.125),
    (60.0, "B5", 3.5, 1.04, "E92", 0.125),
    # Bar 5 (F#m7): high-energy answering phrase lifting to E6
    (64.0, "C#6", 1.8, 1.04, None, 0.125),
    (66.0, "B5", 1.8, 0.98, None, 0.25),
    (68.0, "A5", 1.8, 0.98, None, 0.25),
    (70.0, "F#5", 1.8, 0.96, None, 0.25),
    (72.0, "A5", 2.8, 1.04, "338", 0.125),
    (75.0, "C#6", 2.8, 1.08, "330", 0.125),
    (78.0, "E6", 1.8, 1.08, "338", 0.125),
    # Bar 6 (Dmaj7)
    (80.0, "D6", 2.8, 1.06, "330", 0.125),
    (83.0, "C#6", 1.8, 1.00, None, 0.25),
    (85.0, "A5", 2.8, 0.98, None, 0.25),
    (88.0, "F#5", 1.8, 0.96, None, 0.25),
    (90.0, "A5", 1.8, 1.00, None, 0.25),
    (92.0, "D6", 3.5, 1.06, "338", 0.125),
    # Bar 7 (Bm7)
    (96.0, "B5", 1.8, 1.02, None, 0.25),
    (98.0, "A5", 1.8, 0.98, None, 0.25),
    (100.0, "F#5", 1.8, 0.96, None, 0.25),
    (102.0, "D5", 1.8, 0.94, None, 0.25),
    (104.0, "F#5", 1.8, 0.98, None, 0.25),
    (106.0, "B5", 2.8, 1.04, "338", 0.125),
    (109.0, "D6", 2.8, 1.06, "330", 0.125),
    # Bar 8 (C#7): classic dominant retrigger turnaround
    (112.0, "C#6", 1.8, 1.04, None, 0.125),
    (114.0, "B5", 1.8, 1.00, None, 0.25),
    (116.0, "G#5", 1.8, 0.98, None, 0.25),
    (118.0, "F5", 1.8, 0.96, None, 0.25),
    (120.0, "G#5", 1.8, 1.00, None, 0.25),
    (122.0, "C#6", 5.5, 1.10, "E92", 0.125),
)

# Section 2 (Bars 17-32): Keygen Overdrive — soaring upper-register 12.5% + OPL3 riff
OVERDRIVE_LEAD_8BAR: tuple[LeadRow, ...] = (
    # Bar 1 (F#m7): euphoric leap onto F#6
    (0.0, "F#5", 1.4, 1.02, None, 0.125),
    (1.5, "A5", 1.4, 1.02, None, 0.125),
    (3.0, "C#6", 1.8, 1.06, "338", 0.125),
    (5.0, "F#6", 3.5, 1.12, "328", 0.125),
    (9.0, "E6", 1.8, 1.06, None, 0.125),
    (11.0, "C#6", 1.8, 1.04, None, 0.25),
    (13.0, "A5", 1.4, 1.00, None, 0.25),
    (14.5, "C#6", 1.4, 1.04, "340", 0.125),
    # Bar 2 (Dmaj7)
    (16.0, "D6", 2.8, 1.08, "330", 0.125),
    (19.0, "C#6", 1.8, 1.04, None, 0.25),
    (21.0, "A5", 1.8, 1.00, None, 0.25),
    (23.0, "F#5", 1.8, 0.98, None, 0.25),
    (25.0, "A5", 1.8, 1.02, None, 0.125),
    (27.0, "D6", 2.8, 1.08, "338", 0.125),
    (30.0, "C#6", 1.8, 1.04, None, 0.125),
    # Bar 3 (E6)
    (32.0, "E6", 2.8, 1.10, "328", 0.125),
    (35.0, "C#6", 1.8, 1.04, None, 0.25),
    (37.0, "B5", 1.8, 1.02, None, 0.25),
    (39.0, "G#5", 1.8, 0.98, None, 0.25),
    (41.0, "B5", 1.8, 1.04, None, 0.125),
    (43.0, "E6", 2.8, 1.10, "338", 0.125),
    (46.0, "C#6", 1.8, 1.04, None, 0.125),
    # Bar 4 (C#m7): syncopated cascade + E92 stutter
    (48.0, "G#5", 1.8, 1.02, None, 0.25),
    (50.0, "B5", 1.8, 1.04, None, 0.125),
    (52.0, "C#6", 1.8, 1.06, None, 0.125),
    (54.0, "E6", 2.5, 1.10, "330", 0.125),
    (57.0, "C#6", 2.5, 1.06, None, 0.125),
    (60.0, "G#5", 3.5, 1.08, "E92", 0.125),
    # Bar 5 (F#m7): blazing Dorian sprint
    (64.0, "F#6", 2.5, 1.12, "328", 0.125),
    (67.0, "E6", 1.8, 1.06, None, 0.125),
    (69.0, "C#6", 1.8, 1.04, None, 0.25),
    (71.0, "A5", 1.8, 1.00, None, 0.25),
    (73.0, "B5", 1.8, 1.04, None, 0.125),
    (75.0, "C#6", 2.2, 1.08, "338", 0.125),
    (77.5, "E6", 2.2, 1.10, "330", 0.125),
    # Bar 6 (Dmaj7)
    (80.0, "F#6", 2.5, 1.12, "328", 0.125),
    (83.0, "D6", 2.0, 1.06, None, 0.125),
    (85.5, "A5", 2.0, 1.02, None, 0.25),
    (88.0, "D6", 2.0, 1.06, None, 0.125),
    (90.5, "C#6", 1.8, 1.04, None, 0.125),
    (92.5, "A5", 3.0, 1.04, None, 0.25),
    # Bar 7 (Bm7)
    (96.0, "B5", 1.8, 1.04, None, 0.125),
    (98.0, "D6", 2.2, 1.08, "338", 0.125),
    (100.5, "F#6", 2.5, 1.12, "328", 0.125),
    (103.5, "D6", 1.8, 1.06, None, 0.25),
    (105.5, "B5", 2.0, 1.04, None, 0.25),
    (108.0, "A5", 1.8, 1.02, None, 0.25),
    (110.0, "B5", 1.8, 1.06, "340", 0.125),
    # Bar 8 (C#7): soaring dominant E92 retrigger
    (112.0, "C#6", 2.0, 1.08, None, 0.125),
    (114.0, "F6", 2.5, 1.10, "330", 0.125),
    (117.0, "C#6", 1.8, 1.06, None, 0.125),
    (119.0, "G#5", 1.8, 1.02, None, 0.25),
    (121.0, "B5", 1.8, 1.06, None, 0.125),
    (123.0, "C#6", 4.5, 1.12, "E92", 0.125),
)

# Section 3 (Bars 33-48): Tracker Arp Breakdown — sparkling glassy OPL3 bell phrases
BREAKDOWN_BELL_8BAR: tuple[LeadRow, ...] = (
    # Bars 1-4 (Bars 33-36 / 41-44): spacious crystalline bell call answering the 50 Hz 0xy arps
    (0.0, "F#5", 3.0, 0.88, None, 0.25),
    (4.0, "C#6", 4.0, 0.94, "328", 0.25),
    (10.0, "A5", 3.5, 0.86, None, 0.25),
    (16.0, "D6", 3.5, 0.92, None, 0.25),
    (20.0, "A5", 3.5, 0.88, None, 0.25),
    (26.0, "F#5", 4.0, 0.86, None, 0.25),
    (32.0, "E6", 3.5, 0.94, "330", 0.25),
    (36.0, "B5", 3.5, 0.88, None, 0.25),
    (42.0, "G#5", 4.0, 0.86, None, 0.25),
    (48.0, "C#6", 4.0, 0.96, None, 0.25),
    (54.0, "G#5", 3.5, 0.88, None, 0.25),
    (60.0, "B5", 3.5, 0.94, "E92", 0.125),
    # Bars 5-8 (Bars 37-40 / 45-48): ascending crystal climb rebuilding into Copper-Wave Return
    (64.0, "A5", 2.5, 0.92, None, 0.25),
    (68.0, "C#6", 3.0, 0.96, "330", 0.125),
    (72.0, "E6", 3.5, 1.00, "328", 0.125),
    (76.0, "F#6", 3.5, 1.02, None, 0.125),
    (80.0, "D6", 3.0, 0.96, None, 0.125),
    (84.0, "F#6", 3.5, 1.02, "328", 0.125),
    (88.0, "E6", 3.5, 0.98, None, 0.125),
    (92.0, "C#6", 3.5, 0.96, None, 0.25),
    (96.0, "B5", 2.5, 0.96, None, 0.25),
    (100.0, "D6", 2.5, 1.00, "338", 0.125),
    (104.0, "F#6", 3.5, 1.04, "328", 0.125),
    (108.0, "D6", 3.0, 0.98, None, 0.125),
    (112.0, "C#6", 2.0, 1.02, None, 0.125),
    (115.0, "E6", 2.5, 1.06, "330", 0.125),
    (118.0, "F6", 2.5, 1.08, None, 0.125),
    (121.0, "C#6", 6.0, 1.12, "E92", 0.125),
)

# Section 4 (Bars 49-60, 12 bars): Copper-Wave Return — bold call-and-response + octave leaps
COPPER_RETURN_12BAR: tuple[LeadRow, ...] = (
    *MAIN_LEAD_8BAR,
    # Bars 9-12 of section (Bars 57-60): rising copper-wave turbo climb into Final Scene Climax
    # Bar 57 (F#m7)
    (128.0, "F#5", 1.5, 1.04, None, 0.125),
    (130.0, "C#6", 2.0, 1.08, "328", 0.125),
    (132.5, "A5", 1.8, 1.02, None, 0.25),
    (134.5, "E6", 2.8, 1.10, "328", 0.125),
    (138.0, "C#6", 2.0, 1.06, None, 0.125),
    (140.5, "F#6", 3.2, 1.12, "328", 0.125),
    # Bar 58 (Dmaj7)
    (144.0, "D6", 2.5, 1.08, None, 0.125),
    (147.0, "A5", 1.8, 1.02, None, 0.25),
    (149.0, "D6", 2.0, 1.06, None, 0.125),
    (151.5, "F#6", 3.0, 1.12, "330", 0.125),
    (155.0, "E6", 2.0, 1.06, None, 0.125),
    (157.5, "D6", 2.2, 1.06, None, 0.125),
    # Bar 59 (E6)
    (160.0, "E6", 2.5, 1.10, None, 0.125),
    (163.0, "B5", 1.8, 1.04, None, 0.25),
    (165.0, "E6", 2.2, 1.10, "338", 0.125),
    (168.0, "G#6", 3.0, 1.12, "328", 0.125),
    (171.5, "E6", 2.0, 1.08, None, 0.125),
    (174.0, "C#6", 1.8, 1.04, None, 0.125),
    # Bar 60 (C#m7 -> climax launch): blazing E92 retrigger stutter!
    (176.0, "C#6", 2.0, 1.08, None, 0.125),
    (178.0, "E6", 2.0, 1.10, "330", 0.125),
    (180.0, "G#6", 3.0, 1.14, "328", 0.125),
    (184.0, "E6", 2.0, 1.08, None, 0.125),
    (186.5, "C#6", 5.2, 1.14, "E92", 0.125),
)

# Section 5 (Bars 61-68, 8 bars): Final Scene Climax & Decisive F# Cadence
CLIMAX_FINALE_8BAR: tuple[LeadRow, ...] = (
    # Bar 61 (F#m7)
    (0.0, "F#6", 2.5, 1.14, None, 0.125),
    (3.0, "E6", 1.8, 1.08, None, 0.125),
    (5.0, "C#6", 2.0, 1.08, None, 0.125),
    (7.5, "A5", 1.8, 1.04, None, 0.25),
    (9.5, "C#6", 2.2, 1.08, "338", 0.125),
    (12.0, "F#6", 3.5, 1.14, "328", 0.125),
    # Bar 62 (Dmaj7)
    (16.0, "D6", 2.2, 1.08, None, 0.125),
    (18.5, "F#6", 2.8, 1.12, "330", 0.125),
    (22.0, "E6", 1.8, 1.06, None, 0.125),
    (24.0, "D6", 2.0, 1.06, None, 0.125),
    (26.5, "C#6", 2.0, 1.06, None, 0.125),
    (29.0, "A5", 2.8, 1.04, None, 0.25),
    # Bar 63 (E6)
    (32.0, "E6", 2.5, 1.12, None, 0.125),
    (35.0, "C#6", 1.8, 1.06, None, 0.125),
    (37.0, "B5", 2.0, 1.04, None, 0.25),
    (39.5, "E6", 2.5, 1.10, "330", 0.125),
    (42.5, "G#6", 3.0, 1.14, "328", 0.125),
    (46.0, "E6", 1.8, 1.08, None, 0.125),
    # Bar 64 (C#m7)
    (48.0, "C#6", 2.5, 1.10, None, 0.125),
    (51.0, "B5", 1.8, 1.06, None, 0.25),
    (53.0, "G#5", 1.8, 1.02, None, 0.25),
    (55.0, "B5", 2.2, 1.06, None, 0.125),
    (57.5, "C#6", 2.2, 1.10, "338", 0.125),
    (60.0, "E6", 3.5, 1.14, "E92", 0.125),
    # Bar 65 (F#m7)
    (64.0, "F#6", 2.8, 1.14, "328", 0.125),
    (67.0, "E6", 1.8, 1.08, None, 0.125),
    (69.0, "C#6", 2.2, 1.08, None, 0.125),
    (71.5, "F#6", 3.0, 1.14, "328", 0.125),
    (75.0, "E6", 2.2, 1.08, None, 0.125),
    (77.5, "C#6", 2.2, 1.08, None, 0.125),
    # Bar 66 (Dmaj7)
    (80.0, "D6", 2.5, 1.10, None, 0.125),
    (83.0, "A5", 1.8, 1.04, None, 0.25),
    (85.0, "D6", 2.2, 1.08, None, 0.125),
    (87.5, "E6", 2.5, 1.12, "330", 0.125),
    (90.5, "F#6", 5.0, 1.14, "328", 0.125),
    # Bar 67 (C#7): heroic ascending dominant fanfare + E92 burst into Bar 68 cadence
    (96.0, "G#5", 1.8, 1.06, None, 0.125),
    (98.0, "B5", 1.8, 1.08, None, 0.125),
    (100.0, "C#6", 2.2, 1.10, "338", 0.125),
    (102.5, "F6", 2.5, 1.12, "330", 0.125),
    (105.5, "G#6", 2.5, 1.14, "328", 0.125),
    (108.0, "C#6", 3.8, 1.14, "E92", 0.125),
    # Bar 68 (F#m7): decisive late-90s cracktro tonic cadence!
    (112.0, "F#6", 2.0, 1.16, None, 0.125),
    (114.0, "C#6", 2.0, 1.10, None, 0.125),
    (116.0, "A5", 2.0, 1.08, None, 0.25),
    (118.0, "C#6", 2.0, 1.12, None, 0.125),
    (120.0, "F#6", 7.6, 1.16, "328", 0.125),
)


def _to_tracker_events(rows: tuple[LeadRow, ...]) -> list[TrackerStepEvent]:
    """Convert raw LeadRow tuples into TrackerStepEvent instances."""
    return [
        TrackerStepEvent(
            step=st,
            note=note,
            duration_steps=dur,
            velocity=vel,
            effect=eff,
            duty=duty,
        )
        for st, note, dur, vel, eff, duty in rows
    ]


# ---------------------------------------------------------------------------
# 1. Drums (`drums_tracker`): KeygenBreakLoopSlicer + Breakdown Snare Rush
# ---------------------------------------------------------------------------


def drums_tracker_loop(
    bars: int = 8,
    *,
    mode: str = "launch",
    seed: int = 8601,
) -> tuple[np.ndarray, np.ndarray]:
    """Render pitched-up late-90s tracker breakbeat drums and sidechain trigger."""
    n_bars = max(1, int(bars))
    slicer = KeygenBreakLoopSlicer(
        SAMPLES_PER_BAR,
        pitch_semitones=4.2 if mode in ("overdrive", "climax") else 3.8,
        sample_hold_hz=22050.0,
        shaker_hp_hz=6400.0,
        ghost_density=0.82 if mode in ("overdrive", "breakdown", "climax") else 0.72,
        seed=seed,
        sample_rate=SAMPLE_RATE,
    )

    if mode == "breakdown_build" and n_bars >= 4:
        # Bars 41-48: light filtered kick + shaker/ghost rolls -> accelerating Bar 47-48 snare rush
        drums, sc_trigger = slicer.render_break(
            n_bars,
            mode="breakdown",
            fill_every=4,
            include_kick=False,
            ghost_rolls=True,
            seed_offset=29,
        )
        # Light low-passed kick pulse on Bars 1..n-2 of build
        kick_soft = lowpass_filter(slicer._kick, cutoff_hz=280.0, order=2, sample_rate=SAMPLE_RATE)  # pylint: disable=protected-access
        for b_idx in range(n_bars - 2):
            bar_off = b_idx * SAMPLES_PER_BAR
            prog = b_idx / max(1.0, float(n_bars - 2))
            for st_i in (0, 6, 10):
                pos = bar_off + step_to_sample(st_i)
                g_k = 0.56 + 0.24 * prog
                mix_into(drums, kick_soft, pos, gain=g_k)
                mix_into(sc_trigger, kick_soft, pos, gain=g_k * 0.55)

        # Accelerating 1/8 -> 1/16 -> 1/32 pitched snare roll on final 2 bars (Bars 47-48)
        roll_2bars = render_note_repeat(
            slicer._snare,  # pylint: disable=protected-access
            samples_per_bar=SAMPLES_PER_BAR,
            rate_stages=((2.0, "1/8"), (3.0, "1/16"), (3.0, "1/32")),
            velocity_start=0.48,
            velocity_end=1.08,
            velocity_curve="exp",
            pan_spread=0.28,
            sample_rate=SAMPLE_RATE,
        )
        mix_into(drums, roll_2bars, (n_bars - 2) * SAMPLES_PER_BAR, gain=0.92)
        return drums.astype(np.float32), sc_trigger.astype(np.float32)

    return slicer.render_break(
        n_bars,
        mode=mode,
        fill_every=4,
        include_kick=(mode != "breakdown"),
        ghost_rolls=True,
        seed_offset=13,
    )


# ---------------------------------------------------------------------------
# 2. Bass (`bass_tracker_bounce`): NES Triangle + FM Bass Hybrid w/ 3xx Glides
# ---------------------------------------------------------------------------


def _build_bass_events(bars: int, *, mode: str = "launch", start_bar: int = 1) -> list[TrackerStepEvent]:
    """Build bouncy octave-jumping F# Dorian tracker bass sequence with 3xx portamento slides."""
    events: list[TrackerStepEvent] = []
    for b_idx in range(max(1, int(bars))):
        g_bar = int(start_bar) + b_idx
        bar_step = float(b_idx * 16)
        if g_bar == 68:
            root = "F#2"
        elif g_bar == 67:
            root = "C#2"
        else:
            root = BASS_ROOT_8BAR[(g_bar - 1) % len(BASS_ROOT_8BAR)]
        root_midi = note_to_midi(root)
        oct_midi = root_midi + 12
        fifth_midi = root_midi + 7
        flat7_midi = root_midi + 10

        if mode == "climax" and b_idx == bars - 1:
            # Final Bar 68 cadence punch
            rows = (
                (0.0, root_midi, 2.0, 1.06, None),
                (2.0, oct_midi, 1.8, 0.96, "338"),
                (4.0, root_midi, 2.0, 1.04, None),
                (6.0, fifth_midi, 1.8, 0.98, None),
                (8.0, root_midi, 7.6, 1.10, None),
            )
        elif mode == "breakdown":
            # Playful bouncy stripped tracker bass leaving room for 50 Hz 0xy arps
            rows = (
                (0.0, root_midi, 2.5, 0.88, None),
                (4.0, oct_midi, 1.8, 0.82, "330"),
                (6.0, root_midi, 2.0, 0.86, None),
                (10.0, fifth_midi, 1.8, 0.84, "338"),
                (12.0, oct_midi, 1.8, 0.86, "330"),
                (14.0, root_midi, 1.8, 0.84, None),
            )
        elif mode in ("overdrive", "copper_return", "climax"):
            # Driving 16th-octave keygen bounce with expressive 3xx glides
            rows = (
                (0.0, root_midi, 1.8, 1.04, None),
                (2.0, oct_midi, 1.6, 0.96, "338"),
                (4.0, root_midi, 1.6, 0.98, None),
                (6.0, flat7_midi, 1.6, 0.94, "340"),
                (8.0, oct_midi, 1.8, 1.00, "330"),
                (10.0, root_midi, 1.8, 1.02, None),
                (12.0, fifth_midi, 1.6, 0.96, None),
                (14.0, oct_midi, 1.8, 0.98, "338"),
            )
        else:  # "launch"
            rows = (
                (0.0, root_midi, 1.8, 1.02, None),
                (2.0, oct_midi, 1.6, 0.92, "338"),
                (4.0, root_midi, 1.8, 0.96, None),
                (6.0, root_midi, 1.8, 0.94, None),
                (8.0, oct_midi, 1.8, 0.96, "330"),
                (10.0, root_midi, 1.8, 1.00, None),
                (12.0, fifth_midi, 1.8, 0.94, None),
                (14.0, oct_midi, 1.8, 0.96, "338"),
            )

        for st, m_n, dur, vel, eff in rows:
            events.append(
                TrackerStepEvent(
                    step=bar_step + st,
                    note=m_n,
                    duration_steps=dur,
                    velocity=vel,
                    effect=eff,
                )
            )
    return events


def bass_tracker_bounce_loop(
    bars: int = 8,
    *,
    mode: str = "launch",
    start_bar: int = 1,
    seed: int = 8701,
) -> np.ndarray:
    """Render octave-jumping NES triangle + FM bass hybrid with 3xx slides & mono < 120 Hz sub."""
    n_bars = max(1, int(bars))
    events = _build_bass_events(n_bars, mode=mode, start_bar=start_bar)

    def _hybrid_bass_voice(
        freq_hz: float,
        duration_s: float,
        velocity: float,
        *,
        slide_from_hz: float | None = None,
        glide_ms: float = 30.0,
        seed: int = 8701,
    ) -> np.ndarray:
        fm_part = synth_fm_bass(
            freq_hz,
            duration=duration_s,
            mod_ratio=1.0,
            mod_index=3.2 if mode != "breakdown" else 2.4,
            mod_decay_s=0.044,
            slide_from_freq=slide_from_hz,
            glide_ms=glide_ms,
            cutoff_hz=2800.0 if mode != "breakdown" else 2100.0,
            sub_mix=0.28,
            velocity=velocity,
            seed=seed + 13,
            sample_rate=SAMPLE_RATE,
        )
        if slide_from_hz is not None and abs(slide_from_hz - freq_hz) > 0.1:
            # Smooth glided NES staircase triangle matching FM bass glide identically
            n = fm_part.shape[0]
            t = np.arange(n, dtype=np.float64) / float(SAMPLE_RATE)
            g_s = min(max(0.008, glide_ms * 0.001), duration_s * 0.65)
            prog = np.clip(t / g_s, 0.0, 1.0)
            smooth_p = prog * prog * (3.0 - 2.0 * prog)
            f_curve = slide_from_hz * np.power(freq_hz / slide_from_hz, smooth_p)
            ph = np.cumsum(f_curve) / float(SAMPLE_RATE)
            step32 = np.floor((ph % 1.0) * 32.0).astype(np.int32)
            nes_lvl = np.where(step32 < 16, 15 - step32, step32 - 16).astype(np.float64)
            tri_raw = lowpass_filter(
                ((nes_lvl / 7.5) - 1.0).astype(np.float32),
                cutoff_hz=3800.0,
                order=2,
                sample_rate=SAMPLE_RATE,
            )
            env = np.minimum(1.0, t / 0.002).astype(np.float32)
            rel_n = min(n // 2, max(4, int(0.016 * SAMPLE_RATE)))
            env[-rel_n:] *= np.linspace(1.0, 0.0, rel_n, dtype=np.float32)
            nes_part = (tri_raw * env * np.float32(0.85 * velocity)).astype(np.float32)
        else:
            nes_part = synth_nes_triangle_bass(
                freq_hz,
                duration=duration_s,
                retro_mix=0.76,
                punch_semitones=6.0,
                punch_ms=14.0,
                velocity=velocity,
                seed=seed,
                sample_rate=SAMPLE_RATE,
            )
        m_len = min(fm_part.shape[0], nes_part.shape[0])
        return soft_clip(
            nes_part[:m_len] * np.float32(0.56) + fm_part[:m_len] * np.float32(0.52),
            drive=1.22,
        )

    seq = TrackerEffectSequencer(
        SAMPLES_PER_BAR,
        steps_per_bar=16,
        voice="fm_bass",
        default_glide_ms=30.0,
        pan=0.0,
        seed=seed,
        sample_rate=SAMPLE_RATE,
    )
    rendered = seq.render(events, bars=n_bars, voice_fn=_hybrid_bass_voice, gain=1.0)

    # Enforce strict mono below 120 Hz while keeping crisp centered tracker punch
    low, mid, high = multiband_split(rendered, low_hz=120.0, high_hz=2600.0, sample_rate=SAMPLE_RATE)
    low_m = np.float32(0.5) * (low[:, 0] + low[:, 1])
    low_mono = np.column_stack((low_m, low_m)).astype(np.float32)
    out = low_mono + mid + high
    mono_sum = np.float32(0.5) * (out[:, 0] + out[:, 1])
    return np.column_stack((mono_sum, mono_sum)).astype(np.float32)


# ---------------------------------------------------------------------------
# 3. Lead (`lead_opl_fm`): OPL3 FM Bell + Variable-Duty Pulse w/ 3xx & E9x
# ---------------------------------------------------------------------------


def lead_opl_fm_loop(
    rows: tuple[LeadRow, ...],
    bars: int = 8,
    *,
    mode: str = "launch",
    seed: int = 8801,
) -> np.ndarray:
    """Render soaring late-90s keygen lead blending synth_opl_fm_bell + synth_pulse_duty_lead."""
    n_bars = max(1, int(bars))
    events = _to_tracker_events(rows)
    is_bd = mode == "breakdown"

    opl_seq = TrackerEffectSequencer(
        SAMPLES_PER_BAR,
        steps_per_bar=16,
        voice="opl_bell",
        default_glide_ms=26.0,
        pan=-0.10,
        seed=seed,
        sample_rate=SAMPLE_RATE,
    )
    pulse_seq = TrackerEffectSequencer(
        SAMPLES_PER_BAR,
        steps_per_bar=16,
        voice="pulse",
        duty=0.125 if mode in ("overdrive", "climax") else 0.25,
        default_glide_ms=26.0,
        pan=0.10,
        seed=seed + 31,
        sample_rate=SAMPLE_RATE,
    )

    def _opl_lead_voice(
        freq_hz: float,
        duration_s: float,
        velocity: float,
        *,
        slide_from_hz: float | None = None,
        glide_ms: float = 26.0,
        seed: int = 8801,
    ) -> np.ndarray:
        return synth_opl_fm_bell(
            freq_hz,
            duration=duration_s,
            mod_ratio=2.0 if not is_bd else 3.0,
            mod_index=4.4 if not is_bd else 5.0,
            mod_decay_s=0.055 if not is_bd else 0.085,
            feedback=0.16,
            slide_from_freq=slide_from_hz,
            glide_ms=glide_ms,
            vibrato_hz=5.8,
            vibrato_depth=0.0045 if duration_s >= 0.14 else 0.0015,
            sustain=0.46 if not is_bd else 0.28,
            velocity=velocity,
            seed=seed,
            sample_rate=SAMPLE_RATE,
        )

    opl_buf = opl_seq.render(events, bars=n_bars, voice_fn=_opl_lead_voice, gain=1.0)
    if is_bd:
        pulse_buf = pulse_seq.render(events, bars=n_bars, gain=0.24)
        mixed = opl_buf * np.float32(0.88) + pulse_buf
    else:
        pulse_buf = pulse_seq.render(events, bars=n_bars, gain=0.58)
        mixed = opl_buf * np.float32(0.68) + pulse_buf

    # Subtle dotted-eighth echo for late-90s PC scene spatial sheen without muddying 32nd retrigs
    delayed = effect_dotted_delay(
        mixed,
        bpm=float(BPM),
        mix=0.26 if is_bd else 0.16,
        feedback=0.34 if is_bd else 0.24,
        cutoff_hz=4400.0,
        sample_rate=SAMPLE_RATE,
    )
    return soft_clip(delayed, drive=1.15).astype(np.float32)


# ---------------------------------------------------------------------------
# 4. Counter Chip Arp (`counter_chip_arp`): 50 Hz 0xy Blurs + Answering Hooks
# ---------------------------------------------------------------------------


def counter_chip_arp_loop(
    bars: int = 8,
    *,
    mode: str = "launch",
    start_bar: int = 1,
    seed: int = 8901,
) -> np.ndarray:
    """Render rapid 50 Hz TrackerEffectSequencer (0xy) chord blurs & answering counter-melody."""
    n_bars = max(1, int(bars))
    arp_events: list[TrackerStepEvent] = []
    answer_events: list[TrackerStepEvent] = []

    for b_idx in range(n_bars):
        g_bar = int(start_bar) + b_idx
        bar_step = float(b_idx * 16)
        if g_bar == 68:
            arp_root, arp_code = ("F#4", "037")
        elif g_bar == 67:
            arp_root, arp_code = ("C#4", "04A")
        else:
            arp_root, arp_code = ARP_CODES_8BAR[(g_bar - 1) % len(ARP_CODES_8BAR)]

        pan_dir = -0.26 if (b_idx % 2 == 0) else 0.26
        if mode == "breakdown":
            # Full shimmering 50 Hz 0xy chord arpeggio bursts taking center stage
            for st_off, dur_st, vel in (
                (0.0, 3.6, 0.94),
                (4.0, 3.6, 0.90),
                (8.0, 3.6, 0.96),
                (12.0, 3.6, 0.92),
            ):
                arp_events.append(
                    TrackerStepEvent(
                        step=bar_step + st_off,
                        note=arp_root,
                        duration_steps=dur_st,
                        velocity=vel,
                        effect=arp_code,
                        pan=pan_dir if (st_off < 8.0) else -pan_dir,
                        duty=0.25 if (st_off < 8.0) else 0.125,
                    )
                )
        else:
            # Driving syncopated 50 Hz 0xy keygen chord blurs
            for st_off, dur_st, vel in (
                (0.0, 2.8, 0.86),
                (3.0, 2.6, 0.80),
                (6.0, 2.6, 0.84),
                (9.0, 2.6, 0.82),
                (12.0, 3.4, 0.88),
            ):
                arp_events.append(
                    TrackerStepEvent(
                        step=bar_step + st_off,
                        note=arp_root,
                        duration_steps=dur_st,
                        velocity=vel,
                        effect=arp_code,
                        pan=pan_dir,
                        duty=0.125,
                    )
                )

        # Answering counter-melody hook locked cleanly to active chord tones
        chord_notes = CHORD_PROGRESSION_8BAR[(g_bar - 1) % len(CHORD_PROGRESSION_8BAR)][1]
        if g_bar == 68:
            chord_notes = ("F#4", "A4", "C#5", "E5")
        elif g_bar == 67:
            chord_notes = ("C#4", "F4", "G#4", "B4")
        for k_i, st_off in enumerate((2.0, 6.0, 10.0, 14.0)):
            n_pick = chord_notes[(k_i + b_idx) % len(chord_notes)]
            answer_events.append(
                TrackerStepEvent(
                    step=bar_step + st_off,
                    note=n_pick,
                    duration_steps=1.4,
                    velocity=0.72 if mode != "breakdown" else 0.80,
                    effect=None,
                    pan=-pan_dir,
                    duty=0.50,
                )
            )

    arp_seq = TrackerEffectSequencer(
        SAMPLES_PER_BAR,
        steps_per_bar=16,
        tick_hz=50.0,
        voice="pulse",
        duty=0.125,
        pan=0.0,
        seed=seed,
        sample_rate=SAMPLE_RATE,
    )
    ans_seq = TrackerEffectSequencer(
        SAMPLES_PER_BAR,
        steps_per_bar=16,
        voice="pulse",
        duty=0.50,
        pan=0.0,
        seed=seed + 19,
        sample_rate=SAMPLE_RATE,
    )
    arp_buf = arp_seq.render(arp_events, bars=n_bars, gain=0.84, start_bar=start_bar, harmony=HARMONY_TRACK)
    ans_buf = ans_seq.render(answer_events, bars=n_bars, gain=0.46, start_bar=start_bar, harmony=HARMONY_TRACK)
    combined = arp_buf + ans_buf
    return effect_dotted_delay(
        combined,
        bpm=float(BPM),
        mix=0.22 if mode == "breakdown" else 0.14,
        feedback=0.30,
        cutoff_hz=5200.0,
        sample_rate=SAMPLE_RATE,
    ).astype(np.float32)


# ---------------------------------------------------------------------------
# 5. Orchestra Stabs (`orch_stab_hits`): 11025 Hz Aliased .XM Tracker Hits
# ---------------------------------------------------------------------------


def _orch_stab_schedule(
    bars: int,
    *,
    mode: str = "launch",
    start_bar: int = 1,
) -> list[tuple[int, float, str, str, float, float]]:
    """Return (global_bar, step_in_bar, note_name, quality, velocity, pan) stab triggers."""
    hits: list[tuple[int, float, str, str, float, float]] = []
    for b_idx in range(max(1, int(bars))):
        g_bar = int(start_bar) + b_idx
        if g_bar == 68:
            root_n, qual = ("F#4", "minor")
        elif g_bar == 67:
            root_n, qual = ("C#4", "major")
        else:
            root_n, qual = ORCH_STAB_8BAR[(g_bar - 1) % len(ORCH_STAB_8BAR)]

        if mode == "climax" and b_idx == bars - 1:
            # Final decisive Bar 68 cadence stabs
            bar_hits = ((0.0, 1.08, -0.10), (4.0, 0.96, 0.14), (8.0, 1.14, 0.0))
        elif mode == "breakdown":
            # Sparse dramatic section punctuation on Bars 1 and 5 only
            bar_hits = ((0.0, 0.90, 0.0),) if (b_idx % 4 == 0) else ()
        elif mode in ("overdrive", "copper_return", "climax"):
            # Classic late-90s syncopated keygen orchestra stab hits
            if b_idx % 2 == 0:
                bar_hits = ((0.0, 1.04, -0.16), (6.0, 0.90, 0.18), (14.0, 0.94, -0.14))
            else:
                bar_hits = ((0.0, 1.00, 0.16), (10.0, 0.92, -0.18), (14.0, 0.98, 0.14))
        else:  # "launch"
            if b_idx % 2 == 0:
                bar_hits = ((0.0, 1.02, -0.14), (10.0, 0.88, 0.16))
            else:
                bar_hits = ((0.0, 0.96, 0.14), (14.0, 0.94, -0.16))

        for st_in_bar, vel, pan in bar_hits:
            hits.append((g_bar, st_in_bar, root_n, qual, vel, pan))
    return hits


def orch_stab_hits_loop(
    bars: int = 8,
    *,
    mode: str = "launch",
    start_bar: int = 1,
    seed: int = 9001,
) -> np.ndarray:
    """Render 11025 Hz zero-order-hold aliased tracker orchestra hits punctuating accents."""
    n_bars = max(1, int(bars))
    buf = make_stereo_buffer(n_bars * SAMPLES_PER_BAR)
    hits = _orch_stab_schedule(n_bars, mode=mode, start_bar=start_bar)

    for idx, (g_bar, st_in_bar, root_n, qual, vel, pan) in enumerate(hits):
        b_idx = g_bar - int(start_bar)
        pos = b_idx * SAMPLES_PER_BAR + int(round((st_in_bar / 16.0) * SAMPLES_PER_BAR))
        stab_dur = 0.175 if (st_in_bar == 0.0 or (mode == "climax" and g_bar == 68)) else 0.145
        stab = synth_tracker_orch_hit(
            freq_of(root_n),
            duration=stab_dur,
            chord_quality=qual,
            sample_hold_hz=11025.0,
            bits=8,
            brightness_hz=7900.0,
            velocity=vel,
            seed=seed + idx * 11,
            sample_rate=SAMPLE_RATE,
        )
        mix_into(buf, stab, pos, gain=0.92, pan=pan)

    return soft_clip(buf, drive=1.18).astype(np.float32)


# ---------------------------------------------------------------------------
# 6. Pad (`pad_democrystal`): Wide Stereo OPL/Chime Pad + Dotted Delay
# ---------------------------------------------------------------------------


def pad_democrystal_loop(
    bars: int = 8,
    *,
    mode: str = "launch",
    start_bar: int = 1,
    seed: int = 9101,
) -> np.ndarray:
    """Render wide stereo OPL3/chime demoscene crystal pad via stereo_width_sculpt & dotted delay."""
    n_bars = max(1, int(bars))
    buf = make_stereo_buffer(n_bars * SAMPLES_PER_BAR)
    bar_dur_s = SAMPLES_PER_BAR / float(SAMPLE_RATE)

    for b_idx in range(n_bars):
        g_bar = int(start_bar) + b_idx
        if g_bar == 68:
            chord_notes = ("F#4", "A4", "C#5", "E5")
        elif g_bar == 67:
            chord_notes = ("C#4", "F4", "G#4", "B4")
        else:
            chord_notes = CHORD_PROGRESSION_8BAR[(g_bar - 1) % len(CHORD_PROGRESSION_8BAR)][1]

        bar_off = b_idx * SAMPLES_PER_BAR
        n_tones = len(chord_notes)
        for v_idx, n_name in enumerate(chord_notes):
            pan = -0.58 + 1.16 * (v_idx / max(1.0, float(n_tones - 1)))
            voice = synth_opl_fm_bell(
                freq_of(n_name),
                duration=bar_dur_s * 1.02,
                mod_ratio=2.0 if v_idx % 2 == 0 else 1.5,
                mod_index=2.6 if mode == "breakdown" else 2.0,
                mod_decay_s=0.22,
                feedback=0.10,
                brightness_hz=7600.0 if mode == "breakdown" else 6400.0,
                vibrato_hz=3.8,
                vibrato_depth=0.003,
                attack_s=0.14 if mode == "breakdown" else 0.08,
                decay_s=0.35,
                sustain=0.72,
                release_s=0.24,
                velocity=0.74,
                seed=seed + b_idx * 17 + v_idx * 5,
                sample_rate=SAMPLE_RATE,
            )
            mix_into(buf, voice, bar_off, gain=0.44 / float(np.sqrt(n_tones)), pan=pan)

    buf = highpass_filter(buf, cutoff_hz=180.0, order=2, sample_rate=SAMPLE_RATE)
    delayed = effect_dotted_delay(
        buf,
        bpm=float(BPM),
        mix=0.38 if mode == "breakdown" else 0.28,
        feedback=0.44 if mode == "breakdown" else 0.34,
        cutoff_hz=4200.0,
        sample_rate=SAMPLE_RATE,
    )
    wide = stereo_width_sculpt(
        delayed,
        sub_mono_hz=120.0,
        mid_width=1.28,
        high_width=1.48,
        sample_rate=SAMPLE_RATE,
    )
    return soft_clip(wide, drive=1.10).astype(np.float32)


# ---------------------------------------------------------------------------
# Deterministic Live Note-Event Exporter for Visualizer Barrier Bounce
# ---------------------------------------------------------------------------


def collect_arrangement_note_events() -> list[dict[str, Any]]:
    """Collect exact timestamped note events for lead_opl_fm & orch_stab_hits across 68 bars."""
    seq = TrackerEffectSequencer(SAMPLES_PER_BAR, steps_per_bar=16, sample_rate=SAMPLE_RATE)
    all_events: list[dict[str, Any]] = []

    lead_sections: tuple[tuple[int, tuple[LeadRow, ...]], ...] = (
        (1, MAIN_LEAD_8BAR),
        (9, MAIN_LEAD_8BAR),
        (17, OVERDRIVE_LEAD_8BAR),
        (25, OVERDRIVE_LEAD_8BAR),
        (33, BREAKDOWN_BELL_8BAR),
        (41, BREAKDOWN_BELL_8BAR),
        (49, COPPER_RETURN_12BAR),
        (61, CLIMAX_FINALE_8BAR),
    )
    for sb, rows in lead_sections:
        all_events.extend(
            seq.extract_note_events(_to_tracker_events(rows), start_bar=sb, layer="lead_opl_fm")
        )

    orch_sections: tuple[tuple[int, int, str], ...] = (
        (1, 8, "launch"),
        (9, 8, "launch"),
        (17, 8, "overdrive"),
        (25, 8, "overdrive"),
        (33, 8, "breakdown"),
        (41, 8, "breakdown"),
        (49, 12, "copper_return"),
        (61, 8, "climax"),
    )
    for sb, n_b, m_name in orch_sections:
        for g_bar, st_in_bar, root_n, qual, vel, _ in _orch_stab_schedule(
            n_b, mode=m_name, start_bar=sb
        ):
            s_pos = (g_bar - 1) * SAMPLES_PER_BAR + int(round((st_in_bar / 16.0) * SAMPLES_PER_BAR))
            all_events.append(
                {
                    "time_sec": round(s_pos / float(SAMPLE_RATE), 4),
                    "sample": int(s_pos),
                    "bar": int(g_bar),
                    "step": round(float(st_in_bar), 3),
                    "note": str(root_n),
                    "midi": int(note_to_midi(root_n)),
                    "layer": "orch_stab_hits",
                    "velocity": round(float(vel), 3),
                    "effect": f"ORCH:{qual}",
                }
            )

    all_events.sort(key=lambda item: (item["sample"], 0 if item["layer"] == "lead_opl_fm" else 1))
    return all_events


__all__ = [
    "BREAKDOWN_BELL_8BAR",
    "CLIMAX_FINALE_8BAR",
    "COPPER_RETURN_12BAR",
    "MAIN_LEAD_8BAR",
    "OVERDRIVE_LEAD_8BAR",
    "bass_tracker_bounce_loop",
    "collect_arrangement_note_events",
    "counter_chip_arp_loop",
    "drums_tracker_loop",
    "lead_opl_fm_loop",
    "orch_stab_hits_loop",
    "pad_democrystal_loop",
]
