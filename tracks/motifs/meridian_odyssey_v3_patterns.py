# SPDX-License-Identifier: CC-BY-SA-4.0
# Copyright 2026 Dustin Massop
"""Archived v3 patterns for Meridian Odyssey prior to Act I/VII/VIII 808 & clarity upgrade.

Preserves the v3 Act I / Act VIII upright-piano chord rhythm, 17-note Act I hook, FM bass
riff, and Act VII 112->96 BPM mute-out bridge parameters saved prior to replacing the
Act I/VIII upright piano with clean single-voice synth leads, adding D-Minor sunset-style
synth_grungy_808 grooves, fixing the Act I 2-bar phase offset, and smoothing Act VII->VIII
to 112->116 BPM.
"""

from __future__ import annotations

# v3 Act I / Act VIII 17-note rhythmic upright-piano/bell hook
ACT1_HOOK_V3_4BAR: tuple[tuple[int, int, str, float, float], ...] = (
    (0, 0, "D5", 2.0, 0.94),
    (0, 3, "F5", 2.0, 0.88),
    (0, 6, "A5", 2.5, 0.96),
    (0, 10, "G5", 2.0, 0.86),
    (0, 14, "F5", 1.5, 0.82),
    (1, 0, "F5", 2.0, 0.90),
    (1, 4, "D5", 2.0, 0.86),
    (1, 6, "A4", 2.5, 0.88),
    (1, 10, "C5", 2.5, 0.90),
    (2, 0, "C5", 2.0, 0.92),
    (2, 3, "F5", 2.0, 0.88),
    (2, 6, "A5", 2.5, 0.96),
    (2, 10, "G5", 2.5, 0.90),
    (3, 0, "G5", 2.0, 0.92),
    (3, 4, "F5", 2.0, 0.88),
    (3, 8, "E5", 2.5, 0.84),
    (3, 12, "C5", 2.0, 0.86),
)

# v3 Act I / Act VIII upright-piano rhythmic chord-stab steps
ACT1_PIANO_CHORD_RHYTHM_V3: tuple[tuple[int, float], ...] = (
    (0, 0.88),
    (3, 0.72),
    (6, 0.84),
    (10, 0.80),
    (14, 0.74),
)

# v3 Act I FM bass riff: (step_16, semitone_offset_from_root_oct2, dur_steps, vel)
ACT1_FM_RIFF_V3: tuple[tuple[int, int, float, float], ...] = (
    (0, 0, 2.0, 1.00),
    (3, 7, 1.5, 0.84),
    (6, 12, 2.0, 0.90),
    (8, 10, 1.5, 0.82),
    (10, 0, 2.0, 0.94),
    (13, 7, 1.5, 0.84),
    (15, 10, 1.0, 0.78),
)

# v3 Act VII twilight mute-out & 112->96 BPM ramp snapshot
ACT7_BRIDGE_V3_META: dict[str, object] = {
    "ramp_start_bpm": 112,
    "ramp_end_bpm": 96,
    "twilight_drums_gain": 0.15,
    "twilight_sub_gain": 0.35,
    "twilight_lpf_hz": 2600.0,
}

__all__ = [
    "ACT1_FM_RIFF_V3",
    "ACT1_HOOK_V3_4BAR",
    "ACT1_PIANO_CHORD_RHYTHM_V3",
    "ACT7_BRIDGE_V3_META",
]
