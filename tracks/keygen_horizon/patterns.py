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
# Melodic Lead Patterns (`lead_opl_fm`: v2 Decluttered Breathing Phrasing)
# Format: (step, note, duration_steps, velocity, effect, duty)
# - ~45% fewer notes than v1 (archived in tracks/motifs/keygen_horizon_v1_melody.py)
# - Quarter (4.0) & dotted-quarter (5.5-6.0) core motif notes ring clearly
# - Deliberate 1.0-1.5 beat rests at ends of 2-bar call phrases (Bars 2, 6, etc.)
# - 3xx portamento & E92 retriggers reserved strictly for Bar 4/8 & pre-drop turnarounds
# ---------------------------------------------------------------------------

LeadRow = tuple[float, str, float, float, str | None, float]

# Section 1 (Bars 1-16): Cracktro Launch — bold, breathing F# Minor / Dorian hook (31 notes)
MAIN_LEAD_8BAR: tuple[LeadRow, ...] = (
    # Bar 1 (F#m7 — Call Phrase 1): crisp pickup into singing dotted-quarter C#6
    (0.0, "F#5", 2.0, 1.00, None, 0.25),
    (2.0, "A5", 2.0, 0.98, None, 0.25),
    (4.0, "C#6", 5.5, 1.06, None, 0.125),
    (10.0, "B5", 2.0, 0.96, None, 0.25),
    (12.0, "A5", 3.6, 0.98, None, 0.25),
    # Bar 2 (Dmaj7 — Call Landing + 1.5-beat rest [25.5..32.0] for 50 Hz 0xy arp answer)
    (16.0, "F#5", 4.0, 1.00, None, 0.25),
    (20.0, "A5", 5.5, 1.04, None, 0.125),
    # Bar 3 (E6 — Response Phrase 1)
    (32.0, "B5", 4.0, 1.02, None, 0.25),
    (36.0, "G#5", 2.0, 0.96, None, 0.25),
    (38.0, "B5", 2.0, 0.98, None, 0.25),
    (40.0, "C#6", 5.5, 1.06, None, 0.125),
    (46.0, "B5", 1.8, 0.96, None, 0.25),
    # Bar 4 (C#m7 — Bar-4 Turnaround: select 330 glide & E92 retrigger flourish)
    (48.0, "G#5", 4.0, 1.00, None, 0.25),
    (52.0, "B5", 2.0, 1.02, None, 0.25),
    (54.0, "C#6", 4.0, 1.08, "330", 0.125),
    (60.0, "B5", 3.6, 1.04, "E92", 0.125),
    # Bar 5 (F#m7 — Call Phrase 2 soaring to dotted-quarter E6)
    (64.0, "C#6", 4.0, 1.04, None, 0.125),
    (68.0, "A5", 2.0, 0.98, None, 0.25),
    (70.0, "C#6", 2.0, 1.02, None, 0.125),
    (72.0, "E6", 6.0, 1.08, None, 0.125),
    # Bar 6 (Dmaj7 — Call Landing + ~1.4-beat rest [90.5..96.0] for 50 Hz 0xy arp answer)
    (80.0, "D6", 4.0, 1.06, None, 0.125),
    (84.0, "C#6", 2.0, 1.00, None, 0.25),
    (86.0, "A5", 4.5, 1.02, None, 0.25),
    # Bar 7 (Bm7 — Response Phrase 2 climbing to dotted-quarter D6)
    (96.0, "B5", 4.0, 1.02, None, 0.25),
    (100.0, "F#5", 2.0, 0.96, None, 0.25),
    (102.0, "B5", 2.0, 1.00, None, 0.25),
    (104.0, "D6", 6.0, 1.06, None, 0.125),
    # Bar 8 (C#7 — Bar-8 Dominant Turnaround: crisp E92 retrigger into Bar 1)
    (112.0, "C#6", 4.0, 1.04, None, 0.125),
    (116.0, "G#5", 2.0, 0.98, None, 0.25),
    (118.0, "B5", 2.0, 1.02, None, 0.25),
    (122.0, "C#6", 4.0, 1.10, "E92", 0.125),
)

# Section 2 (Bars 17-32): Keygen Overdrive — soaring upper-register breathing hook (30 notes)
OVERDRIVE_LEAD_8BAR: tuple[LeadRow, ...] = (
    # Bar 1 (F#m7): bold leap onto ringing dotted-quarter F#6
    (0.0, "F#5", 2.0, 1.02, None, 0.125),
    (2.0, "C#6", 2.0, 1.06, None, 0.125),
    (4.0, "F#6", 6.0, 1.12, None, 0.125),
    (10.0, "E6", 2.0, 1.06, None, 0.125),
    (12.0, "C#6", 3.5, 1.04, None, 0.25),
    # Bar 2 (Dmaj7 — Call Landing + 1.5-beat rest [26.0..32.0] for 0xy arp answer)
    (16.0, "D6", 4.0, 1.08, None, 0.125),
    (20.0, "A5", 2.0, 1.02, None, 0.25),
    (22.0, "D6", 4.0, 1.08, None, 0.125),
    # Bar 3 (E6)
    (32.0, "E6", 4.0, 1.10, None, 0.125),
    (36.0, "B5", 2.0, 1.02, None, 0.25),
    (38.0, "C#6", 2.0, 1.04, None, 0.125),
    (40.0, "E6", 6.0, 1.10, None, 0.125),
    # Bar 4 (C#m7 — Bar-4 Turnaround: select 328 portamento & E92 retrigger)
    (48.0, "C#6", 4.0, 1.06, None, 0.125),
    (52.0, "B5", 2.0, 1.04, None, 0.25),
    (54.0, "E6", 4.0, 1.10, "328", 0.125),
    (60.0, "C#6", 3.8, 1.08, "E92", 0.125),
    # Bar 5 (F#m7): ringing Dorian crest
    (64.0, "F#6", 5.5, 1.12, None, 0.125),
    (70.0, "E6", 2.0, 1.06, None, 0.125),
    (72.0, "C#6", 2.0, 1.04, None, 0.25),
    (74.0, "E6", 5.5, 1.10, None, 0.125),
    # Bar 6 (Dmaj7 — Call Landing + 1.5-beat rest [90.0..96.0] for 0xy arp answer)
    (80.0, "F#6", 4.0, 1.12, None, 0.125),
    (84.0, "D6", 2.0, 1.06, None, 0.125),
    (86.0, "A5", 4.0, 1.04, None, 0.25),
    # Bar 7 (Bm7)
    (96.0, "B5", 2.0, 1.04, None, 0.125),
    (98.0, "D6", 2.0, 1.08, None, 0.125),
    (100.0, "F#6", 6.0, 1.12, None, 0.125),
    (106.0, "D6", 4.0, 1.06, None, 0.25),
    # Bar 8 (C#7 — Bar-8 Turnaround: 330 climb & E92 dominant retrigger)
    (112.0, "C#6", 4.0, 1.08, None, 0.125),
    (116.0, "F6", 4.0, 1.10, "330", 0.125),
    (122.0, "C#6", 4.0, 1.12, "E92", 0.125),
)

# Section 3 (Bars 33-48): Tracker Arp Breakdown — spacious crystal OPL3 bells (16 notes)
BREAKDOWN_BELL_8BAR: tuple[LeadRow, ...] = (
    # Bars 1-4: wide open air so the 50 Hz 0xy tracker arps shine front-and-center
    (0.0, "F#5", 4.0, 0.88, None, 0.25),
    (4.0, "C#6", 6.0, 0.94, None, 0.25),
    (16.0, "D6", 4.0, 0.92, None, 0.25),
    (20.0, "A5", 5.5, 0.88, None, 0.25),
    (32.0, "E6", 4.0, 0.94, None, 0.25),
    (36.0, "B5", 6.0, 0.88, None, 0.25),
    (48.0, "C#6", 6.0, 0.96, None, 0.25),
    (56.0, "B5", 4.0, 0.94, "330", 0.25),
    # Bars 5-8: ascending crystal climb into Bar-8 E92 pre-drop launch
    (64.0, "A5", 4.0, 0.92, None, 0.25),
    (68.0, "E6", 6.0, 1.00, None, 0.125),
    (80.0, "F#6", 4.0, 1.02, None, 0.125),
    (84.0, "D6", 5.5, 0.96, None, 0.25),
    (96.0, "B5", 4.0, 0.96, None, 0.25),
    (100.0, "F#6", 6.0, 1.04, None, 0.125),
    (112.0, "F6", 4.0, 1.08, None, 0.125),
    (118.0, "C#6", 6.0, 1.12, "E92", 0.125),
)

# Section 4 (Bars 49-60, 12 bars): Copper-Wave Return — clean hook + 4-bar climax build (44 notes)
COPPER_RETURN_12BAR: tuple[LeadRow, ...] = (
    *MAIN_LEAD_8BAR,
    # Bar 57 (F#m7): bold octave climb
    (128.0, "F#5", 2.0, 1.04, None, 0.125),
    (130.0, "C#6", 4.0, 1.08, None, 0.125),
    (134.0, "E6", 4.0, 1.10, None, 0.125),
    (138.0, "F#6", 5.0, 1.12, None, 0.125),
    # Bar 58 (Dmaj7 — Call Landing + ~1.4-beat rest [154.5..160.0] for 0xy arp answer)
    (144.0, "D6", 4.0, 1.08, None, 0.125),
    (148.0, "F#6", 4.0, 1.12, None, 0.125),
    (152.0, "D6", 2.5, 1.06, None, 0.25),
    # Bar 59 (E6): soaring G#6 peak
    (160.0, "E6", 4.0, 1.10, None, 0.125),
    (164.0, "B5", 2.0, 1.04, None, 0.25),
    (166.0, "G#6", 6.0, 1.14, None, 0.125),
    # Bar 60 (C#m7 — Pre-Climax Turnaround: 328 slide & E92 retrigger burst)
    (176.0, "E6", 4.0, 1.10, None, 0.125),
    (180.0, "G#6", 4.0, 1.14, "328", 0.125),
    (186.0, "C#6", 4.5, 1.14, "E92", 0.125),
)

# Section 5 (Bars 61-68, 8 bars): Final Scene Climax & Decisive F# Cadence (29 notes)
CLIMAX_FINALE_8BAR: tuple[LeadRow, ...] = (
    # Bar 61 (F#m7)
    (0.0, "F#6", 4.0, 1.14, None, 0.125),
    (4.0, "E6", 2.0, 1.08, None, 0.125),
    (6.0, "C#6", 4.0, 1.08, None, 0.125),
    (10.0, "F#6", 5.5, 1.14, None, 0.125),
    # Bar 62 (Dmaj7 — Call Landing + ~1.4-beat rest [26.5..32.0] for 0xy arp answer)
    (16.0, "D6", 4.0, 1.08, None, 0.125),
    (20.0, "F#6", 4.0, 1.12, None, 0.125),
    (24.0, "A5", 2.5, 1.04, None, 0.25),
    # Bar 63 (E6)
    (32.0, "E6", 4.0, 1.12, None, 0.125),
    (36.0, "B5", 2.0, 1.04, None, 0.25),
    (38.0, "E6", 2.0, 1.10, None, 0.125),
    (40.0, "G#6", 6.0, 1.14, None, 0.125),
    # Bar 64 (C#m7 — Bar-4 Turnaround: 328 portamento & E92 retrigger)
    (48.0, "C#6", 4.0, 1.10, None, 0.125),
    (52.0, "E6", 4.0, 1.12, "328", 0.125),
    (58.0, "E6", 4.5, 1.14, "E92", 0.125),
    # Bar 65 (F#m7)
    (64.0, "F#6", 6.0, 1.14, None, 0.125),
    (70.0, "E6", 2.0, 1.08, None, 0.125),
    (72.0, "C#6", 2.0, 1.08, None, 0.125),
    (74.0, "F#6", 5.5, 1.14, None, 0.125),
    # Bar 66 (Dmaj7 — Call Landing + ~1.4-beat rest [90.5..96.0] for 0xy arp answer)
    (80.0, "D6", 4.0, 1.10, None, 0.125),
    (84.0, "E6", 2.0, 1.10, None, 0.125),
    (86.0, "F#6", 4.5, 1.14, None, 0.125),
    # Bar 67 (C#7 — Dominant Cadence Turnaround: 330 climb & E92 burst into Bar 68)
    (96.0, "C#6", 4.0, 1.10, None, 0.125),
    (100.0, "F6", 4.0, 1.12, "330", 0.125),
    (104.0, "G#6", 3.0, 1.14, None, 0.125),
    (108.0, "C#6", 3.8, 1.14, "E92", 0.125),
    # Bar 68 (F#m7 — Decisive late-90s cracktro tonic cadence!)
    (112.0, "F#6", 2.0, 1.16, None, 0.125),
    (114.0, "C#6", 2.0, 1.10, None, 0.125),
    (116.0, "A5", 4.0, 1.08, None, 0.25),
    (120.0, "F#6", 7.6, 1.16, None, 0.125),
)


def lead_breathing_gaps(
    rows: tuple[LeadRow, ...],
    bars: int,
    *,
    min_gap_steps: float = 2.0,
) -> list[tuple[int, float, float]]:
    """Return ``(bar_idx, gap_start_in_bar, gap_end_in_bar)`` open rest windows in ``rows``."""
    gaps: list[tuple[int, float, float]] = []
    for b_idx in range(max(1, int(bars))):
        b0 = float(b_idx * 16)
        b1 = b0 + 16.0
        intervals: list[tuple[float, float]] = []
        for st, _, dur, _, _, _ in rows:
            s0 = max(b0, float(st))
            s1 = min(b1, float(st) + float(dur))
            if s1 > s0:
                intervals.append((s0 - b0, s1 - b0))
        intervals.sort()
        cursor = 0.0
        for s0, s1 in intervals:
            if s0 - cursor >= min_gap_steps:
                gaps.append((b_idx, cursor, s0))
            cursor = max(cursor, s1)
        if 16.0 - cursor >= min_gap_steps:
            gaps.append((b_idx, cursor, 16.0))
    return gaps


def lead_negative_space_ratio(rows: tuple[LeadRow, ...], bars: int) -> float:
    """Return fraction of 16th steps across ``bars`` left open (resting) in ``rows``."""
    total_steps = max(1, int(bars) * 16)
    grid = np.zeros(total_steps * 4, dtype=bool)  # quarter-step resolution
    for st, _, dur, _, _, _ in rows:
        i0 = max(0, int(round(float(st) * 4.0)))
        i1 = min(grid.size, int(round((float(st) + float(dur)) * 4.0)))
        if i1 > i0:
            grid[i0:i1] = True
    return float(1.0 - np.mean(grid))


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


_MODE_LEAD_PATTERNS: dict[str, tuple[tuple[LeadRow, ...], int]] = {
    "launch": (MAIN_LEAD_8BAR, 8),
    "overdrive": (OVERDRIVE_LEAD_8BAR, 8),
    "breakdown": (BREAKDOWN_BELL_8BAR, 8),
    "copper_return": (COPPER_RETURN_12BAR, 12),
    "climax": (CLIMAX_FINALE_8BAR, 8),
}


def _append_breakdown_arp_bar(
    arp_events: list[TrackerStepEvent],
    answer_events: list[TrackerStepEvent],
    *,
    b_idx: int,
    bar_step: float,
    arp_root: str,
    arp_code: str,
    chord_notes: tuple[str, ...],
    pan_dir: float,
    bar_gaps: list[tuple[float, float]],
) -> None:
    """Append full shimmering 50 Hz 0xy arps + gap-tucked plucks for Breakdown bars."""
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
    for g_start, g_end in bar_gaps:
        if (g_end - g_start) < 3.0:
            continue
        for k_i, rel_off in enumerate((0.5, 2.5)):
            if g_start + rel_off + 1.2 <= g_end:
                answer_events.append(
                    TrackerStepEvent(
                        step=bar_step + g_start + rel_off,
                        note=chord_notes[(k_i + b_idx) % len(chord_notes)],
                        duration_steps=1.3,
                        velocity=0.72,
                        effect=None,
                        pan=-pan_dir if k_i == 0 else pan_dir,
                        duty=0.50,
                    )
                )


def _append_active_gap_arp_bar(
    arp_events: list[TrackerStepEvent],
    answer_events: list[TrackerStepEvent],
    *,
    b_idx: int,
    bar_step: float,
    arp_root: str,
    arp_code: str,
    chord_notes: tuple[str, ...],
    pan_dir: float,
    bar_gaps: list[tuple[float, float]],
) -> None:
    """Step forward with 50 Hz 0xy bursts inside lead breathing gaps; step back otherwise."""
    if not bar_gaps:
        # Lead is actively playing its main hook across this bar: step back to a single
        # gentle offbeat chord pluck on beat 4-and (leaving beats 1-3.5 completely clear)
        answer_events.append(
            TrackerStepEvent(
                step=bar_step + 14.0,
                note=chord_notes[(b_idx + 2) % len(chord_notes)],
                duration_steps=0.9,
                velocity=0.30,
                effect=None,
                pan=-pan_dir,
                duty=0.50,
            )
        )
        return

    for g_start, g_end in bar_gaps:
        g_len = g_end - g_start
        if g_len < 4.0:
            # Short 0.5-beat breath gap: single tight 50 Hz 0xy sparkle accent
            arp_events.append(
                TrackerStepEvent(
                    step=bar_step + g_start + 0.15,
                    note=arp_root,
                    duration_steps=max(1.3, g_len - 0.30),
                    velocity=0.86,
                    effect=arp_code,
                    pan=pan_dir,
                    duty=0.125,
                )
            )
            continue

        # Wide 1.0-1.6 beat phrase-landing gap (Bars 2, 6, 58, 59, 62, 66)
        burst_start = g_start + 0.35
        usable = max(2.2, g_end - burst_start - 0.20)
        half_u = usable * 0.50
        arp_events.append(
            TrackerStepEvent(
                step=bar_step + burst_start,
                note=arp_root,
                duration_steps=max(1.4, half_u - 0.10),
                velocity=0.92,
                effect=arp_code,
                pan=pan_dir,
                duty=0.125,
            )
        )
        arp_events.append(
            TrackerStepEvent(
                step=bar_step + burst_start + half_u,
                note=arp_root,
                duration_steps=max(1.4, half_u - 0.15),
                velocity=0.96,
                effect=arp_code,
                pan=-pan_dir,
                duty=0.125,
            )
        )
        for k_i, rel_off in enumerate((0.5, 2.5)):
            if burst_start + rel_off + 1.0 <= g_end:
                answer_events.append(
                    TrackerStepEvent(
                        step=bar_step + burst_start + rel_off,
                        note=chord_notes[(k_i + b_idx + 1) % len(chord_notes)],
                        duration_steps=1.1,
                        velocity=0.68,
                        effect=None,
                        pan=-pan_dir if k_i == 0 else pan_dir,
                        duty=0.50,
                    )
                )


def counter_chip_arp_loop(
    bars: int = 8,
    *,
    mode: str = "launch",
    start_bar: int = 1,
    seed: int = 8901,
) -> np.ndarray:
    """Render call-and-response 50 Hz (0xy) chord blurs stepping forward in lead breathing gaps."""
    n_bars = max(1, int(bars))
    arp_events: list[TrackerStepEvent] = []
    answer_events: list[TrackerStepEvent] = []

    lead_rows, pat_bars = _MODE_LEAD_PATTERNS.get(mode, (MAIN_LEAD_8BAR, 8))
    gaps_by_pat_bar: dict[int, list[tuple[float, float]]] = {}
    for pat_b_idx, g_start, g_end in lead_breathing_gaps(lead_rows, pat_bars, min_gap_steps=2.0):
        gaps_by_pat_bar.setdefault(pat_b_idx, []).append((g_start, g_end))

    for b_idx in range(n_bars):
        g_bar = int(start_bar) + b_idx
        bar_step = float(b_idx * 16)
        if g_bar == 68:
            arp_root, arp_code = ("F#4", "037")
            chord_notes: tuple[str, ...] = ("F#4", "A4", "C#5", "E5")
        elif g_bar == 67:
            arp_root, arp_code = ("C#4", "04A")
            chord_notes = ("C#4", "F4", "G#4", "B4")
        else:
            arp_root, arp_code = ARP_CODES_8BAR[(g_bar - 1) % len(ARP_CODES_8BAR)]
            chord_notes = CHORD_PROGRESSION_8BAR[(g_bar - 1) % len(CHORD_PROGRESSION_8BAR)][1]

        pan_dir = -0.26 if (b_idx % 2 == 0) else 0.26
        bar_gaps = gaps_by_pat_bar.get(b_idx % pat_bars, [])

        if mode == "breakdown":
            _append_breakdown_arp_bar(
                arp_events,
                answer_events,
                b_idx=b_idx,
                bar_step=bar_step,
                arp_root=arp_root,
                arp_code=arp_code,
                chord_notes=chord_notes,
                pan_dir=pan_dir,
                bar_gaps=bar_gaps,
            )
        elif g_bar == 68:
            # Final Bar 68 cadence: celebratory tonic 0xy shimmer under the sustained F#6
            arp_events.append(
                TrackerStepEvent(
                    step=bar_step + 8.0,
                    note=arp_root,
                    duration_steps=7.2,
                    velocity=0.84,
                    effect=arp_code,
                    pan=0.0,
                    duty=0.25,
                )
            )
        else:
            _append_active_gap_arp_bar(
                arp_events,
                answer_events,
                b_idx=b_idx,
                bar_step=bar_step,
                arp_root=arp_root,
                arp_code=arp_code,
                chord_notes=chord_notes,
                pan_dir=pan_dir,
                bar_gaps=bar_gaps,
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
    ans_buf = ans_seq.render(answer_events, bars=n_bars, gain=0.44, start_bar=start_bar, harmony=HARMONY_TRACK)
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
    "lead_breathing_gaps",
    "lead_negative_space_ratio",
    "lead_opl_fm_loop",
    "orch_stab_hits_loop",
    "pad_democrystal_loop",
]
