# SPDX-License-Identifier: CC-BY-SA-4.0
# Copyright 2026 Dustin Massop
"""Forest Sprint pattern generators: 80/20 retro-modern chiptune drums, NES bass & 3-voice counterpoint."""

from __future__ import annotations

import numpy as np

from config import midi_to_freq, note_to_midi
from groovebox import (
    ChipArpSequencer,
    ChipNoteEvent,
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
# Strictly Diatonic D-Major 8-Bar Platformer Hooks (D, E, F#, G, A, B, C#)
# Format: (step, note, duration_steps, velocity, duty, slide_from)
# ---------------------------------------------------------------------------

PURE_D_MAJOR_PCS: frozenset[int] = frozenset({2, 4, 6, 7, 9, 11, 1})

# Strict chord-tone voicing tables (root, 3rd, 5th, octave ONLY) per active bar chord
CHORD_COUNTER_VOICINGS: dict[str, tuple[str, ...]] = {
    "D": ("A3", "D4", "F#4", "A4", "D5", "F#5", "A5"),
    "A/C#": ("A3", "C#4", "E4", "A4", "C#5", "E5", "A5"),
    "Bm7": ("B3", "D4", "F#4", "B4", "D5", "F#5", "B5"),
    "Gmaj7": ("G3", "B3", "D4", "G4", "B4", "D5", "G5"),
    "Em7": ("E4", "G4", "B4", "E5", "G5"),
    "A7sus4": ("A3", "E4", "A4", "E5", "A5"),
}

# v3 "Breezy Sunlit Stage" Pure D-Major Platformer Theme (D, E, F#, G, A, B, C#)
MAIN_HOOK_A: tuple[
    tuple[float, str, float, float, float | tuple[float, ...], str | None], ...
] = (
    # Bars 1-2 (2-Bar Call): A4 -> D5 -> F#5 -> E5 -> D5 -> B4 -> D5 (bouncy 8ths + held dotted-qtr)
    # Bar 1 (D): buoyant upbeat leap into expressive singing F#5 with warm vibrato
    (0.0, "A4", 1.8, 0.94, 0.25, None),
    (2.0, "D5", 2.0, 0.98, 0.25, None),
    (4.0, "F#5", 5.5, 1.03, (0.25, 0.50), None),
    (10.0, "E5", 1.8, 0.96, 0.25, None),
    (12.0, "D5", 3.5, 0.98, 0.25, None),
    # Bar 2 (A/C#): playful dip to B4 -> D5, landing on C#5 w/ open tail for 3-note counter echo
    (16.0, "B4", 2.0, 0.94, 0.25, None),
    (18.0, "D5", 4.5, 0.99, (0.25, 0.50), None),
    (23.5, "C#5", 3.5, 0.96, 0.25, None),
    # Bars 3-4 (2-Bar Response): E5 -> F#5 -> A5 -> F#5 -> E5 -> D5
    # Bar 3 (Bm7): brisk pickup soaring to singing A5 apex then breezing downward
    (32.0, "E5", 1.8, 0.96, 0.25, None),
    (34.0, "F#5", 2.0, 0.98, 0.25, None),
    (36.0, "A5", 5.5, 1.04, (0.25, 0.50), "F#5"),
    (42.0, "F#5", 2.0, 0.98, 0.25, None),
    (44.0, "E5", 3.5, 0.96, 0.25, None),
    # Bar 4 (Gmaj7): warm held D5 resolution leaving open gap for 3-note staccato counter echo
    (48.0, "D5", 7.0, 1.02, (0.25, 0.50), None),
    # Bars 5-8 (Uplifting Second Half): B4 -> D5 -> G5 -> F#5 -> E5 -> C#5 -> D5 + tonic resolve
    # Bar 5 (Em7): radiant climb onto singing G5 (m3 of Em7) stepping back down
    (64.0, "B4", 1.8, 0.95, 0.25, None),
    (66.0, "D5", 2.0, 0.98, 0.25, None),
    (68.0, "G5", 5.5, 1.04, (0.25, 0.50), "D5"),
    (74.0, "F#5", 2.0, 0.98, 0.25, None),
    (76.0, "E5", 3.5, 0.96, 0.25, None),
    # Bar 6 (A7sus4): classic C#5 -> D5 resolution over sus4 lift w/ breathing gap
    (80.0, "C#5", 2.5, 0.96, 0.25, None),
    (82.5, "D5", 5.0, 1.01, (0.25, 0.50), None),
    (88.0, "E5", 3.5, 0.96, 0.25, None),
    # Bar 7 (D): joyful tonic cadence singing warmly on D5 with vibrato
    (96.0, "F#5", 2.0, 1.00, 0.25, None),
    (98.0, "A5", 2.0, 1.01, 0.25, None),
    (100.0, "F#5", 2.0, 0.98, 0.25, None),
    (102.0, "E5", 2.0, 0.96, 0.25, None),
    (104.0, "D5", 7.0, 1.04, (0.25, 0.50), None),
    # Bar 8 (A7sus4): bright dominant turnaround leaving open tail for 3-note counter pickup
    (112.0, "E5", 3.0, 0.96, 0.25, None),
    (115.0, "A5", 5.0, 1.02, (0.25, 0.50), None),
)

CANOPY_HOOK_B: tuple[
    tuple[float, str, float, float, float | tuple[float, ...], str | None], ...
] = (
    # Chorus / Canopy Lift (12.5% sparkle):
    # D5 -> F#5 -> A5 -> B5 -> A5 -> F#5 -> G5 -> A5 -> B5 -> A5 -> F#5 -> E5 -> F#5 -> D5
    # Bar 1 (D): triumphant upper-register launch
    (0.0, "D5", 1.8, 1.00, 0.125, None),
    (2.0, "F#5", 2.0, 1.02, 0.125, None),
    (4.0, "A5", 4.5, 1.06, (0.125, 0.25), "F#5"),
    (9.0, "B5", 2.5, 1.06, 0.125, None),
    (12.0, "A5", 3.5, 1.04, 0.125, None),
    # Bar 2 (A/C#): sunlit step F#5 -> G5 -> sustained A5 w/ open tail for 3-note staccato echo
    (16.0, "F#5", 2.0, 1.00, 0.125, None),
    (18.0, "G5", 2.0, 1.00, 0.125, None),
    (20.0, "A5", 6.5, 1.06, (0.125, 0.25), None),
    # Bar 3 (Bm7): joyful crest B5 -> A5 -> F#5 -> E5 -> F#5
    (32.0, "B5", 3.5, 1.06, (0.125, 0.25), None),
    (36.0, "A5", 2.0, 1.02, 0.125, None),
    (38.0, "F#5", 2.0, 1.02, 0.125, None),
    (40.0, "E5", 2.0, 0.98, 0.125, None),
    (42.0, "F#5", 4.5, 1.04, (0.125, 0.25), None),
    # Bar 4 (Gmaj7): radiant held D5 landing w/ open gap for 3-note staccato counter fill
    (48.0, "D5", 7.0, 1.04, (0.125, 0.25), None),
    # Bar 5 (Em7): breezy canopy soar G5 -> A5 -> B5 -> D6 -> B5
    (64.0, "G5", 1.8, 1.01, 0.125, None),
    (66.0, "A5", 2.0, 1.02, 0.125, None),
    (68.0, "B5", 4.5, 1.07, (0.125, 0.25), "G5"),
    (73.0, "D6", 2.5, 1.08, 0.125, "B5"),
    (76.0, "B5", 3.5, 1.04, 0.125, None),
    # Bar 6 (A7sus4): poised sunlit lift A5 -> G5 -> E5 -> sustained A5
    (80.0, "A5", 3.5, 1.04, 0.125, None),
    (84.0, "G5", 2.0, 1.00, 0.125, None),
    (86.0, "E5", 2.0, 0.98, 0.125, None),
    (88.0, "A5", 5.5, 1.06, (0.125, 0.25), None),
    # Bar 7 (D): celebratory descending sparkle resolving cleanly on singing D5
    (96.0, "F#5", 2.0, 1.02, 0.125, None),
    (98.0, "A5", 2.0, 1.04, 0.125, None),
    (100.0, "B5", 2.0, 1.06, 0.125, None),
    (102.0, "A5", 2.0, 1.02, 0.125, None),
    (104.0, "F#5", 2.0, 1.02, 0.125, None),
    (106.0, "D5", 5.5, 1.06, (0.125, 0.25), None),
    # Bar 8 (A7sus4): joyful turnaround w/ open pickup space
    (112.0, "E5", 2.5, 1.00, 0.125, None),
    (115.0, "A5", 5.0, 1.04, (0.125, 0.25), None),
)

# Stage 3C (Bars 49-56): sequential rising climb of the new hook into Bar 56 turnaround & Bar 57 drop
BREAKDOWN_ECHO_HOOK: tuple[
    tuple[float, str, float, float, float | tuple[float, ...], str | None], ...
] = (
    # Bar 49 (D): gentle mid-register awakening (A4 -> D5 -> F#5)
    (0.0, "A4", 2.0, 0.78, 0.50, None),
    (2.0, "D5", 2.0, 0.80, 0.50, None),
    (4.0, "F#5", 6.0, 0.84, (0.50, 0.25), None),
    # Bar 50 (A/C#): stepping brighter (E5 -> C#5 -> E5 -> A5)
    (16.0, "E5", 2.5, 0.80, 0.50, None),
    (19.0, "C#5", 2.0, 0.78, 0.50, None),
    (21.5, "E5", 5.0, 0.84, (0.50, 0.25), None),
    # Bar 51 (Bm7): sequential step up (E5 -> F#5 -> A5)
    (32.0, "E5", 2.0, 0.82, 0.25, None),
    (34.0, "F#5", 2.0, 0.85, 0.25, None),
    (36.0, "A5", 6.5, 0.90, (0.25, 0.50), "F#5"),
    # Bar 52 (Gmaj7): glowing plateau (G5 -> B5)
    (48.0, "G5", 3.0, 0.86, 0.25, None),
    (51.5, "B5", 6.5, 0.92, (0.25, 0.50), "G5"),
    # Bar 53 (Em7): climbing sequence (G5 -> A5 -> B5)
    (64.0, "G5", 2.0, 0.88, 0.25, None),
    (66.0, "A5", 2.0, 0.90, 0.25, None),
    (68.0, "B5", 6.5, 0.94, (0.25, 0.125), None),
    # Bar 54 (A7sus4): energized dominant climb (A5 -> B5 -> A5)
    (80.0, "A5", 3.0, 0.92, 0.25, None),
    (83.5, "B5", 3.0, 0.94, 0.25, None),
    (87.0, "A5", 5.5, 0.96, (0.25, 0.125), None),
    # Bar 55 (D): exhilarating fanfare surge (F#5 -> A5 -> B5 -> D6)
    (96.0, "F#5", 2.0, 0.96, 0.125, None),
    (98.0, "A5", 2.0, 0.98, 0.125, None),
    (100.0, "B5", 2.5, 1.00, 0.125, None),
    (103.0, "D6", 7.0, 1.04, (0.125, 0.25), "B5"),
    # Bar 56 (A7sus4 -> pre-drop launch): bright E5 -> A5 -> B5 -> C#6 into Bar 57 drop!
    (112.0, "E5", 2.0, 0.98, 0.125, None),
    (114.0, "A5", 2.0, 1.00, 0.125, None),
    (116.0, "B5", 2.0, 1.02, 0.125, None),
    (118.0, "C#6", 5.5, 1.06, (0.125, 0.25), "B5"),
)

# Stage 3B (Bars 41-48): warm, lyrical lower-octave chord-tone preview of the new hook
BREAKDOWN_3B_LYRICAL_PREVIEW: tuple[tuple[float, str, float, float], ...] = (
    # Bar 41 (D): warm lower-octave call A3 -> D4 -> F#4 -> D4
    (0.0, "A3", 2.0, 0.78),
    (2.0, "D4", 2.0, 0.82),
    (4.0, "F#4", 6.0, 0.86),
    (11.0, "D4", 4.0, 0.80),
    # Bar 42 (A/C#): gentle chord-tone answer E4 -> C#4 -> E4 -> A4
    (16.0, "E4", 2.5, 0.80),
    (19.0, "C#4", 2.5, 0.78),
    (22.0, "E4", 2.5, 0.82),
    (25.0, "A4", 5.5, 0.86),
    # Bar 43 (Bm7): lyrical contour F#4 -> B4 -> F#4 -> D4
    (32.0, "F#4", 2.5, 0.82),
    (35.0, "B4", 5.0, 0.88),
    (41.0, "F#4", 2.5, 0.82),
    (44.0, "D4", 3.5, 0.80),
    # Bar 44 (Gmaj7): warm sunlit rest B3 -> D4 -> G4 -> D4
    (48.0, "B3", 2.0, 0.78),
    (50.0, "D4", 2.5, 0.82),
    (53.0, "G4", 5.5, 0.86),
    (59.5, "D4", 3.5, 0.80),
    # Bar 45 (Em7): ascending lyrical swell E4 -> G4 -> B4 -> G4
    (64.0, "E4", 2.0, 0.80),
    (66.0, "G4", 2.0, 0.84),
    (68.0, "B4", 6.0, 0.88),
    (75.0, "G4", 3.5, 0.82),
    # Bar 46 (A7sus4): open fifth hover E4 -> A4 -> E5
    (80.0, "E4", 3.5, 0.82),
    (84.0, "A4", 4.0, 0.86),
    (88.5, "E5", 5.5, 0.88),
    # Bar 47 (D): warm tonic bloom F#4 -> A4 -> D5 -> A4
    (96.0, "F#4", 2.5, 0.84),
    (99.0, "A4", 2.5, 0.86),
    (102.0, "D5", 6.0, 0.90),
    (108.5, "A4", 3.0, 0.84),
    # Bar 48 (A7sus4): buoyant lift E4 -> A4 into Stage 3C
    (112.0, "E4", 3.5, 0.84),
    (116.0, "A4", 6.5, 0.90),
)

OVERDRIVE_CADENCE_8BAR: tuple[
    tuple[float, str, float, float, float | tuple[float, ...], str | None], ...
] = (
    # Bars 69-76: triumphant Breezy Sunlit Stage Canopy Finale ending on a resounding Bar 76 D6!
    # Bar 69 (D)
    (0.0, "D5", 1.8, 1.02, 0.125, None),
    (2.0, "F#5", 2.0, 1.04, 0.125, None),
    (4.0, "A5", 4.5, 1.08, (0.125, 0.25), "F#5"),
    (9.0, "B5", 2.5, 1.08, 0.125, None),
    (12.0, "A5", 3.5, 1.06, 0.125, None),
    # Bar 70 (A/C#)
    (16.0, "F#5", 2.0, 1.02, 0.125, None),
    (18.0, "G5", 2.0, 1.02, 0.125, None),
    (20.0, "A5", 6.5, 1.08, (0.125, 0.25), None),
    # Bar 71 (Bm7)
    (32.0, "B5", 3.5, 1.08, (0.125, 0.25), None),
    (36.0, "A5", 2.0, 1.04, 0.125, None),
    (38.0, "F#5", 2.0, 1.04, 0.125, None),
    (40.0, "E5", 2.0, 1.00, 0.125, None),
    (42.0, "F#5", 4.5, 1.06, (0.125, 0.25), None),
    # Bar 72 (Gmaj7)
    (48.0, "D5", 7.0, 1.06, (0.125, 0.25), None),
    # Bar 73 (Em7)
    (64.0, "G5", 1.8, 1.02, 0.125, None),
    (66.0, "A5", 2.0, 1.04, 0.125, None),
    (68.0, "B5", 4.5, 1.08, (0.125, 0.25), "G5"),
    (73.0, "D6", 2.5, 1.10, 0.125, "B5"),
    (76.0, "B5", 3.5, 1.06, 0.125, None),
    # Bar 74 (A7sus4)
    (80.0, "A5", 3.5, 1.06, 0.125, None),
    (84.0, "G5", 2.0, 1.02, 0.125, None),
    (86.0, "E5", 2.0, 1.00, 0.125, None),
    (88.0, "A5", 5.5, 1.08, (0.125, 0.25), None),
    # Bar 75 (A7sus4 -> ascending pure D-major fanfare build)
    (96.0, "E5", 2.5, 1.04, 0.125, None),
    (98.5, "A5", 2.5, 1.06, 0.125, None),
    (101.0, "B5", 3.0, 1.08, 0.125, None),
    (104.0, "C#6", 7.0, 1.10, (0.125, 0.25), "B5"),
    # Bar 76 (D): decisive triumphant D-major cadence!
    (112.0, "D6", 2.0, 1.10, 0.125, None),
    (114.0, "A5", 2.0, 1.06, 0.125, None),
    (116.0, "F#5", 2.0, 1.06, 0.125, None),
    (118.0, "A5", 2.0, 1.08, 0.125, None),
    (120.0, "D6", 7.0, 1.12, (0.125, 0.25, 0.50), "A5"),
)

# ---------------------------------------------------------------------------
# Dedicated Bars 65-76 Finale Variation & Victory Fanfare (Pure D Major)
# Bars 65-72: High-Energy Summit Variation (12.5% pulse, B5/D6 peaks + 16th turnarounds)
# Bars 73-76: Victory Fanfare & Shimmering D-Major Resolution (G5->A5->B5->C#6->D6)
# ---------------------------------------------------------------------------

SUMMIT_FINALE_8BAR: tuple[
    tuple[float, str, float, float, float | tuple[float, ...], str | None], ...
] = (
    # Bar 65 (D): soaring summit launch climbing to D6 w/ expressive vibrato
    (0.0, "F#5", 2.0, 1.04, 0.125, None),
    (2.0, "A5", 2.0, 1.06, 0.125, None),
    (4.0, "D6", 5.5, 1.10, (0.125, 0.25), "A5"),
    (10.0, "B5", 2.0, 1.04, 0.125, None),
    # Bar 66 (A/C#): radiant C#6 peak + snappy 16th-note chiptune ornamental turnaround (28-31)
    (16.0, "C#6", 4.0, 1.08, (0.125, 0.25), None),
    (20.0, "A5", 3.5, 1.04, 0.125, None),
    (24.0, "E5", 3.5, 1.00, 0.125, None),
    (28.0, "A5", 1.0, 1.02, 0.125, None),
    (29.0, "B5", 1.0, 1.04, 0.125, None),
    (30.0, "C#6", 1.0, 1.06, 0.125, None),
    (31.0, "B5", 1.0, 1.04, 0.125, None),
    # Bar 67 (Bm7): soaring D6 -> B5 -> F#5 call leaving beat 4 open for counter answer
    (32.0, "D6", 4.5, 1.10, (0.125, 0.25), "B5"),
    (37.0, "B5", 2.5, 1.06, 0.125, None),
    (40.0, "F#5", 4.0, 1.04, (0.125, 0.25), None),
    # Bar 68 (Gmaj7): sunlit B5 hold + snappy 16th-note ornamental turnaround (60-63)
    (48.0, "G5", 2.0, 1.04, 0.125, None),
    (50.0, "B5", 5.5, 1.08, (0.125, 0.25), "G5"),
    (56.0, "G5", 3.5, 1.02, 0.125, None),
    (60.0, "G5", 1.0, 1.02, 0.125, None),
    (61.0, "A5", 1.0, 1.04, 0.125, None),
    (62.0, "B5", 1.0, 1.06, 0.125, None),
    (63.0, "C#6", 1.0, 1.08, 0.125, None),
    # Bar 69 (D): blazing second summit peak on held D6 + call gap for counter trade
    (64.0, "D6", 5.5, 1.12, (0.125, 0.25), None),
    (70.0, "A5", 2.0, 1.04, 0.125, None),
    (72.0, "F#5", 3.5, 1.04, 0.125, None),
    # Bar 70 (A/C#): sparkling climb to C#6 + snappy 16th-note ornamental turnaround (92-95)
    (80.0, "E5", 2.0, 1.02, 0.125, None),
    (82.0, "A5", 2.0, 1.04, 0.125, None),
    (84.0, "C#6", 5.0, 1.10, (0.125, 0.25), "A5"),
    (89.5, "A5", 2.0, 1.04, 0.125, None),
    (92.0, "A5", 1.0, 1.04, 0.125, None),
    (93.0, "B5", 1.0, 1.06, 0.125, None),
    (94.0, "C#6", 1.0, 1.08, 0.125, None),
    (95.0, "D6", 1.0, 1.10, 0.125, None),
    # Bar 71 (Bm7): high-energy crest B5 -> D6 -> B5 -> F#5 leaving beat 4 for counter trade
    (96.0, "B5", 2.0, 1.06, 0.125, None),
    (98.0, "D6", 4.5, 1.12, (0.125, 0.25), "B5"),
    (103.0, "B5", 2.0, 1.06, 0.125, None),
    (105.0, "F#5", 3.0, 1.04, 0.125, None),
    # Bar 72 (Gmaj7): broad singing B5 + snappy 16th-note ornamental turnaround into Bar 73 (124-127)
    (112.0, "G5", 2.0, 1.04, 0.125, None),
    (114.0, "A5", 2.0, 1.06, 0.125, None),
    (116.0, "B5", 5.5, 1.10, (0.125, 0.25), "A5"),
    (124.0, "D5", 1.0, 1.04, 0.125, None),
    (125.0, "E5", 1.0, 1.06, 0.125, None),
    (126.0, "F#5", 1.0, 1.08, 0.125, None),
    (127.0, "G5", 1.0, 1.10, 0.125, None),
)

# Bars 65-72 lively call-and-response counter-melody trading diatonic 3rds/6ths w/ lead_pulse
SUMMIT_FINALE_COUNTER_8BAR: tuple[tuple[float, str, float, float], ...] = (
    # Bar 65 (D): 6th below D6 -> 3rd below B5 -> rapid 16th answering climb A4->B4->C#5->D5
    (4.0, "F#5", 5.0, 0.88),
    (10.0, "G5", 1.8, 0.84),
    (12.0, "A4", 1.0, 0.84),
    (13.0, "B4", 1.0, 0.86),
    (14.0, "C#5", 1.0, 0.88),
    (15.0, "D5", 1.0, 0.90),
    # Bar 66 (A/C#): 3rd below C#6 -> answering arpeggio -> twin-3rd 16th turnaround
    (16.0, "A5", 3.8, 0.88),
    (20.0, "E5", 3.2, 0.84),
    (24.0, "A4", 1.2, 0.82),
    (25.5, "C#5", 1.2, 0.84),
    (27.0, "E5", 1.0, 0.86),
    (28.0, "E5", 1.0, 0.86),
    (29.0, "G5", 1.0, 0.88),
    (30.0, "A5", 1.0, 0.90),
    (31.0, "G5", 1.0, 0.88),
    # Bar 67 (Bm7): 3rd below D6 -> 3rd below F#5 -> rapid answering run D5->E5->F#5->A5
    (32.0, "B5", 4.2, 0.90),
    (37.0, "F#5", 2.2, 0.86),
    (40.0, "D5", 3.5, 0.84),
    (44.0, "D5", 1.0, 0.84),
    (45.0, "E5", 1.0, 0.86),
    (46.0, "F#5", 1.0, 0.88),
    (47.0, "A5", 1.0, 0.92),
    # Bar 68 (Gmaj7): 3rd below B5 -> playful trade -> twin-3rd 16th turnaround
    (50.0, "G5", 5.0, 0.88),
    (56.0, "D5", 1.2, 0.84),
    (57.5, "B4", 1.2, 0.82),
    (59.0, "D5", 1.0, 0.86),
    (60.0, "D5", 1.0, 0.86),
    (61.0, "F#5", 1.0, 0.88),
    (62.0, "G5", 1.0, 0.90),
    (63.0, "A5", 1.0, 0.92),
    # Bar 69 (D): 6th below D6 -> 3rd below A5/F#5 -> rapid answering run D5->E5->F#5->A5
    (64.0, "F#5", 5.0, 0.92),
    (70.0, "F#5", 1.8, 0.86),
    (72.0, "D5", 3.2, 0.86),
    (76.0, "D5", 1.0, 0.86),
    (77.0, "E5", 1.0, 0.88),
    (78.0, "F#5", 1.0, 0.90),
    (79.0, "A5", 1.0, 0.92),
    # Bar 70 (A/C#): 3rd below C#6 -> twin-3rd 16th turnaround
    (84.0, "A5", 4.8, 0.90),
    (89.5, "E5", 2.0, 0.86),
    (92.0, "F#5", 1.0, 0.88),
    (93.0, "G5", 1.0, 0.90),
    (94.0, "A5", 1.0, 0.92),
    (95.0, "B5", 1.0, 0.94),
    # Bar 71 (Bm7): 3rd below D6 -> 3rd below B5/F#5 -> rapid descending answer F#5->E5->D5->E5
    (98.0, "B5", 4.2, 0.92),
    (103.0, "G5", 1.8, 0.88),
    (105.0, "D5", 2.8, 0.86),
    (108.0, "F#5", 1.0, 0.86),
    (109.0, "E5", 1.0, 0.86),
    (110.0, "D5", 1.0, 0.88),
    (111.0, "E5", 1.0, 0.90),
    # Bar 72 (Gmaj7): 3rd below B5 -> twin-3rd 16th turnaround into Victory Fanfare
    (116.0, "G5", 5.2, 0.90),
    (122.0, "D5", 1.8, 0.86),
    (124.0, "B4", 1.0, 0.88),
    (125.0, "C#5", 1.0, 0.90),
    (126.0, "D5", 1.0, 0.92),
    (127.0, "E5", 1.0, 0.94),
)

# Bars 73-76: Heroic 4-bar Victory Fanfare (G5 -> A5 -> B5 -> C#6 -> D6) & Bar 76 Victory Chord
VICTORY_FANFARE_4BAR: tuple[
    tuple[float, str, float, float, float | tuple[float, ...], str | None], ...
] = (
    # Bar 73 (Em7): heroic G5 fanfare + driving 16th chip fill
    (0.0, "G5", 4.0, 1.06, 0.125, None),
    (4.0, "E5", 2.0, 1.02, 0.125, None),
    (6.0, "G5", 2.0, 1.06, 0.125, None),
    (8.0, "B5", 4.0, 1.08, (0.125, 0.25), "G5"),
    (12.0, "G5", 1.0, 1.04, 0.125, None),
    (13.0, "A5", 1.0, 1.06, 0.125, None),
    (14.0, "B5", 1.0, 1.08, 0.125, None),
    (15.0, "G5", 1.0, 1.06, 0.125, None),
    # Bar 74 (A7sus4): ascending step onto A5 + driving 16th chip fill
    (16.0, "A5", 4.0, 1.08, 0.125, None),
    (20.0, "E5", 2.0, 1.04, 0.125, None),
    (22.0, "A5", 2.0, 1.08, 0.125, None),
    (24.0, "B5", 4.0, 1.10, (0.125, 0.25), "A5"),
    (28.0, "A5", 1.0, 1.06, 0.125, None),
    (29.0, "G5", 1.0, 1.04, 0.125, None),
    (30.0, "A5", 1.0, 1.08, 0.125, None),
    (31.0, "B5", 1.0, 1.10, 0.125, None),
    # Bar 75 (A7sus4): heroic B5 -> C#6 peak push + driving 16th fanfare pickup
    (32.0, "B5", 3.5, 1.10, (0.125, 0.25), None),
    (36.0, "A5", 2.0, 1.06, 0.125, None),
    (38.0, "B5", 2.0, 1.10, 0.125, None),
    (40.0, "C#6", 4.0, 1.12, (0.125, 0.25), "B5"),
    (44.0, "A5", 1.0, 1.08, 0.125, None),
    (45.0, "B5", 1.0, 1.10, 0.125, None),
    (46.0, "C#6", 1.0, 1.12, 0.125, None),
    (47.0, "C#6", 1.0, 1.14, 0.125, None),
    # Bar 76 (D): triumphant D6 arrival & sustained shimmering D-major victory resolution!
    (48.0, "D6", 2.0, 1.12, 0.125, None),
    (50.0, "A5", 2.0, 1.08, 0.125, None),
    (52.0, "F#5", 2.0, 1.08, 0.125, None),
    (54.0, "A5", 2.0, 1.10, 0.125, None),
    (56.0, "D6", 7.8, 1.14, (0.125, 0.25, 0.50), "A5"),
)

# Bars 73-76 twin-pulse 3rd/octave harmony & sustained shimmering Bar 76 D-major victory chord
VICTORY_FANFARE_COUNTER_4BAR: tuple[tuple[float, str, float, float], ...] = (
    # Bar 73 (Em7): twin-pulse 3rds below G5 -> B5
    (0.0, "E5", 4.0, 0.90),
    (4.0, "B4", 2.0, 0.86),
    (6.0, "E5", 2.0, 0.90),
    (8.0, "G5", 4.0, 0.94),
    (12.0, "E5", 1.0, 0.88),
    (13.0, "F#5", 1.0, 0.90),
    (14.0, "G5", 1.0, 0.92),
    (15.0, "E5", 1.0, 0.90),
    # Bar 74 (A7sus4): twin-pulse 3rds/4ths below A5 -> B5
    (16.0, "E5", 4.0, 0.92),
    (20.0, "C#5", 2.0, 0.88),
    (22.0, "E5", 2.0, 0.92),
    (24.0, "G5", 4.0, 0.96),
    (28.0, "F#5", 1.0, 0.90),
    (29.0, "E5", 1.0, 0.88),
    (30.0, "F#5", 1.0, 0.92),
    (31.0, "G5", 1.0, 0.94),
    # Bar 75 (A7sus4): twin-pulse 3rds below B5 -> C#6
    (32.0, "G5", 3.5, 0.94),
    (36.0, "E5", 2.0, 0.90),
    (38.0, "G5", 2.0, 0.94),
    (40.0, "A5", 4.0, 0.98),
    (44.0, "E5", 1.0, 0.92),
    (45.0, "G5", 1.0, 0.94),
    (46.0, "A5", 1.0, 0.96),
    (47.0, "A5", 1.0, 0.98),
    # Bar 76 (D): twin-pulse D-major fanfare resolving into sustained F#5 + A5 victory chord!
    (48.0, "F#5", 2.0, 0.96),
    (50.0, "D5", 2.0, 0.92),
    (52.0, "A4", 2.0, 0.92),
    (54.0, "D5", 2.0, 0.94),
    (56.0, "F#5", 7.8, 0.96),
    (56.0, "A5", 7.8, 0.98),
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


def _pick_consonant_chord_tone(
    chord_name: str,
    target_midi: int,
    active_lead_midis: list[int],
    *,
    prefer_third_sixth: bool = False,
) -> str:
    """Pick a strict chord tone near target_midi preferring 3rds/6ths with zero half-step rub."""
    pool = CHORD_COUNTER_VOICINGS.get(chord_name, ("D4", "F#4", "A4", "D5"))
    best_note = pool[0]
    best_score = 10_000
    for cand in pool:
        c_midi = note_to_midi(cand)
        # Strictly forbid minor 2nd / major 7th half-step rubs against any simultaneous lead note
        if any(abs(c_midi - lm) % 12 in (1, 11) for lm in active_lead_midis):
            continue
        unison_pen = 10 if any(c_midi == lm for lm in active_lead_midis) else 0
        # Reward clean consonant 3rds (3, 4 st) and 6ths (8, 9 st) below sustained lead notes
        harmony_bonus = 0
        if prefer_third_sixth and active_lead_midis:
            iv = (active_lead_midis[0] - c_midi) % 12
            if iv in (3, 4, 8, 9):
                harmony_bonus = -5
            elif iv in (5, 7):
                harmony_bonus = -1
        dist = abs(c_midi - target_midi)
        score = dist + unison_pen + harmony_bonus
        if score < best_score:
            best_score = score
            best_note = cand
    return best_note


def build_counter_harmony_events(  # pylint: disable=too-many-locals
    raw_hook: tuple[tuple[float, str, float, float, float | tuple[float, ...], str | None], ...],
    *,
    variant: str = "sprint",
    start_bar: int = 1,
) -> list[ChipNoteEvent]:
    """Build interlocking chord-tone 3rd/6th harmonies & 3-note staccato echoing fills.

    - In ``breakdown_3b`` (Bars 41-48), renders the warm lyrical lower-octave preview of the
      new Breezy Sunlit Stage melody strictly on active chord tones.
    - In all other stages, harmonizes sustained lead notes cleanly in 3rds/6ths and plays
      playful 3-note staccato echoing fills in the open gaps between lead phrases.
    """
    if variant == "breakdown_3b":
        return [
            ChipNoteEvent(
                step=st,
                note=n_name,
                duration_steps=dur_st,
                velocity=vel,
                duty=0.50,
            )
            for st, n_name, dur_st, vel in BREAKDOWN_3B_LYRICAL_PREVIEW
        ]

    lead_spans: list[tuple[float, float, int]] = [
        (st, st + dur, note_to_midi(note)) for st, note, dur, _, _, _ in raw_hook
    ]

    def _active_leads(step_pos: float, dur_st: float) -> list[int]:
        s1 = step_pos + dur_st
        return [lm for a0, a1, lm in lead_spans if a0 < s1 - 1e-4 and a1 > step_pos + 1e-4]

    is_chorus_lift = variant in ("canopy", "return", "overdrive", "cadence")
    is_bd = variant in ("breakdown", "breakdown_3a", "breakdown_3c")
    events: list[ChipNoteEvent] = []

    for b_idx in range(8):
        global_bar = int(start_bar) + b_idx
        chord_name = HARMONY_TRACK.chord_at(global_bar).name
        bar_step = float(b_idx * 16)
        voicing = CHORD_COUNTER_VOICINGS.get(chord_name, ("D4", "F#4", "A4", "D5"))
        # Upper-mid chord tones for bright staccato echoing fills
        echo_pool = [n for n in voicing if note_to_midi(n) >= 62] or list(voicing)

        if variant == "cadence" and b_idx == 7:
            # Triumphant Bar 76 D-major cadence twin-harmony chord answer
            for off_st, n_name, dur_st, vel in (
                (0.0, "F#5", 2.0, 0.92),
                (2.0, "D5", 2.0, 0.88),
                (4.0, "A4", 2.0, 0.88),
                (6.0, "D5", 2.0, 0.90),
                (8.0, "A5", 7.0, 0.98),
            ):
                events.append(
                    ChipNoteEvent(
                        step=bar_step + off_st,
                        note=n_name,
                        duration_steps=dur_st,
                        velocity=vel,
                        duty=0.50,
                    )
                )
            continue

        # 1) Clean 3rd / 6th chord-tone harmony beneath sustained lead notes (dur >= 3.5 steps)
        bar_leads = [
            (st, note, dur, vel)
            for st, note, dur, vel, _, _ in raw_hook
            if bar_step <= st < bar_step + 16.0
        ]
        for st, note, dur, vel in bar_leads:
            if dur >= 3.5:
                lead_m = note_to_midi(note)
                h_dur = min(dur, 5.5)
                active_lm = _active_leads(st, h_dur)
                # Aim 4 semitones (3rd) or 8-9 semitones (6th) below lead note
                target_m = lead_m - (4 if is_chorus_lift else 8)
                h_note = _pick_consonant_chord_tone(
                    chord_name, target_m, active_lm, prefer_third_sixth=True
                )
                events.append(
                    ChipNoteEvent(
                        step=st,
                        note=h_note,
                        duration_steps=h_dur,
                        velocity=vel * (0.78 if is_chorus_lift else 0.72),
                        duty=0.50,
                    )
                )

        # 2) Playful 3-note staccato echoing fills in empty phrase gaps (beats 3-4 tail)
        last_lead_end = max((st + dur for st, _, dur, _ in bar_leads), default=bar_step + 8.0)
        if last_lead_end <= bar_step + 12.2:
            gap_start = max(bar_step + 10.0, float(int(last_lead_end + 0.75)))
            step_inc = min(1.5, max(1.0, (bar_step + 15.6 - gap_start) / 3.0))
            echo_offsets = (
                gap_start - bar_step,
                gap_start - bar_step + step_inc,
                gap_start - bar_step + 2.0 * step_inc,
            )
            staccato_dur = 0.85
            fill_vel = 0.72 if is_bd else (0.84 if is_chorus_lift else 0.80)
        else:
            # Sustained bar: light 3-note staccato sparkle tucked softly on off-beats
            echo_offsets = (10.0, 12.0, 14.0)
            staccato_dur = 0.90
            fill_vel = 0.66 if is_bd else (0.76 if is_chorus_lift else 0.72)

        for k, off_st in enumerate(echo_offsets):
            abs_st = bar_step + off_st
            if abs_st >= bar_step + 15.8:
                continue
            active_lm = _active_leads(abs_st, staccato_dur)
            pat_idx = (k + (b_idx % 2)) % len(echo_pool)
            desired_midi = note_to_midi(echo_pool[pat_idx])
            chosen = _pick_consonant_chord_tone(
                chord_name, desired_midi, active_lm, prefer_third_sixth=True
            )
            events.append(
                ChipNoteEvent(
                    step=abs_st,
                    note=chosen,
                    duration_steps=staccato_dur,
                    velocity=fill_vel * (1.04 if k == 2 else 0.94),
                    duty=0.50,
                )
            )

    events.sort(key=lambda ev: ev.step)
    return events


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
    - ``"breakdown_3a"`` / ``"breakdown"``: Heavy kick/snare drop out (0 kicks); crisp closed
      hi-hats & bouncy rim-click tick pattern.
    - ``"breakdown_3b"``: Light low-passed kick pulse + crisp closed hats & playful rim clicks.
    - ``"breakdown_3c"``: Rising filtered kicks + accelerating 1/16 -> 1/32 8-bit snare/noise build.
    - ``"return"`` / ``"overdrive"``: Peak driving drums + rapid 16th-note chip fills.
    - ``"cadence"``: Final 8 bars ending in a decisive triumphant Bar 76 D-major cadence hit.
    """
    n_bars = max(1, int(bars))
    total_samples = n_bars * SAMPLES_PER_BAR
    drums = make_stereo_buffer(total_samples)
    sc_trigger = make_stereo_buffer(total_samples)

    kick_base = synth_8bit_kick(
        duration=0.22, start_freq=185.0, end_freq=48.0, sweep_ms=34.0, bits=5, decimate=3
    )
    kick_light = lowpass_filter(kick_base, cutoff_hz=260.0, order=2, sample_rate=SAMPLE_RATE)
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

    is_bd_3a = mode in ("breakdown", "breakdown_3a")
    is_bd_3b = mode == "breakdown_3b"
    is_bd_3c = mode == "breakdown_3c"
    is_any_bd = is_bd_3a or is_bd_3b or is_bd_3c

    # 1) Kick & Snare layer (zero heavy kicks in 3A; light filtered kicks in 3B; rising build in 3C)
    if is_bd_3b:
        for b_idx in range(n_bars):
            bar_off = b_idx * SAMPLES_PER_BAR
            for st, vel in ((0, 0.56), (6, 0.42), (8, 0.52), (14, 0.40)):
                pos = bar_off + step_to_sample(st)
                mix_into(drums, kick_light, pos, gain=vel)
                mix_into(sc_trigger, kick_light, pos, gain=vel * 0.45)
    elif is_bd_3c:
        for b_idx in range(n_bars):
            bar_off = b_idx * SAMPLES_PER_BAR
            if b_idx < n_bars - 2:
                # Bars 49-54: rising filtered kicks + snappy 8th/16th snare build
                prog = b_idx / max(1.0, float(n_bars - 2))
                for st in (0, 4, 8, 12):
                    pos = bar_off + step_to_sample(st)
                    g_k = 0.58 + 0.24 * prog
                    mix_into(drums, kick_light, pos, gain=g_k)
                    mix_into(sc_trigger, kick_light, pos, gain=g_k * 0.55)
                sn_steps = (4, 12) if b_idx < 2 else (4, 10, 12, 14)
                for st in sn_steps:
                    pos = bar_off + step_to_sample(st)
                    mix_into(drums, snare_rr.hit(0.66 + 0.24 * prog), pos, gain=0.62 + 0.22 * prog)
        # Bars 55-56 (final 2 bars of 3C): accelerating 1/8 -> 1/16 -> 1/32 8-bit snare/noise build
        if n_bars >= 2:
            roll_2bars = render_note_repeat(
                snare_base,
                samples_per_bar=SAMPLES_PER_BAR,
                rate_stages=((2.0, "1/8"), (3.0, "1/16"), (3.0, "1/32")),
                velocity_start=0.50,
                velocity_end=1.06,
                velocity_curve="exp",
                pan_spread=0.26,
                sample_rate=SAMPLE_RATE,
            )
            roll_start = (n_bars - 2) * SAMPLES_PER_BAR
            mix_into(drums, roll_2bars, roll_start, gain=0.92)
            # Ascending 8-bit chip pickup blips on Bar 56 beat 4 into Bar 57 summit return
            for idx, n_name in enumerate(("A4", "B4", "C#5", "D5")):
                blip = synth_pulse_duty_lead(
                    freq_of(n_name),
                    duration=0.075,
                    duty=0.125,
                    vibrato_depth=0.0,
                    velocity=0.88 + 0.05 * idx,
                    seed=seed + 510 + idx,
                )
                pos = (n_bars - 1) * SAMPLES_PER_BAR + step_to_sample(12 + idx)
                mix_into(drums, blip, pos, gain=0.62, pan=-0.22 + 0.15 * idx)
    elif not is_bd_3a:
        for b_idx in range(n_bars):
            bar_off = b_idx * SAMPLES_PER_BAR
            is_final_bar = mode == "cadence" and b_idx == n_bars - 1
            if is_final_bar:
                # Decisive triumphant cadence hits on final bar (beat 1, beat 2&, beat 3 hold)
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

    # 2) Choked 8-bit Hi-Hats (`render_choke_group`) + Euclidean rim-click ticks
    hat_events: list[tuple[int, np.ndarray, float, float]] = []
    for b_idx in range(n_bars):
        if mode == "cadence" and b_idx == n_bars - 1:
            hat_events.append((b_idx * SAMPLES_PER_BAR + step_to_sample(8), hat_o_rr.hit(0.95), 0.72, 0.22))
            continue
        bar_off = b_idx * SAMPLES_PER_BAR
        if is_bd_3a:
            # Crisp bouncy closed hi-hat offbeat & 16th tick pattern
            steps_hat = [0, 2, 4, 6, 8, 10, 12, 14]
        elif is_bd_3b:
            steps_hat = [0, 2, 3, 4, 6, 8, 10, 11, 12, 14, 15]
        elif is_bd_3c:
            steps_hat = list(range(16)) if b_idx < n_bars - 1 else [0, 2, 4, 6, 8, 10, 12, 14]
        elif mode in ("canopy", "return", "overdrive", "cadence"):
            steps_hat = list(range(16))
        else:
            steps_hat = [0, 2, 4, 6, 8, 10, 12, 14, 15]

        h_hum = humanize_grid(
            steps_hat, SAMPLES_PER_BAR, swing=0.51, jitter_ms=0.8, seed=seed + 200 + b_idx * 13
        )
        for st, (pos_in_bar, vel_m) in zip(steps_hat, h_hum):
            is_open = (not is_any_bd) and (st in (6, 14) and b_idx % 2 == 1)
            base_g = 0.36 if is_bd_3a else (0.40 if is_bd_3b else (0.58 if is_open else 0.44))
            smp = hat_o_rr.hit(vel_m) if is_open else hat_c_rr.hit(vel_m)
            h_pan = -0.18 if (st % 2 == 0) else 0.20
            hat_events.append((bar_off + pos_in_bar, smp, base_g * vel_m, h_pan))

    hats_buf = render_choke_group(hat_events, total_samples, choke_fade_ms=3.5, sample_rate=SAMPLE_RATE)
    drums += hats_buf

    # Playful Euclidean 8-bit woodblock / rim-click ticks (`E(5, 16)`) adding retro platformer bounce
    if mode in ("canopy", "return", "overdrive", "breakdown", "breakdown_3a", "breakdown_3b", "breakdown_3c"):
        eu_steps = euclidean_pattern(5, 16, rotation=2 if not is_bd_3a else 1)
        click_vel = 0.42 if is_bd_3a else (0.38 if is_bd_3b else 0.36)
        click_evs = [
            StepEvent(
                step=int(st),
                note_or_fn=click_hi if (i % 2 == 0) else click_lo,
                velocity=click_vel,
                pan=(-0.28 if (i % 2 == 0) else 0.28),
            )
            for i, st in enumerate(eu_steps)
        ]
        click_bars = n_bars - 1 if mode in ("cadence", "breakdown_3c") else n_bars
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
    if not is_bd_3a:
        drums = transient_shaper(drums, attack_boost=0.22, sustain_cut=0.14, sample_rate=SAMPLE_RATE)
        drums = parallel_drum_glue(
            drums,
            threshold_db=-17.0,
            ratio=4.0,
            wet=0.22 if not is_bd_3b else 0.14,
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

            if mode in ("breakdown", "breakdown_3a"):
                # Stage 3A: fun, bouncy stripped-back NES triangle groove
                notes_bar = (
                    (0, root_midi, 1.8, 0.86),
                    (6, fifth_midi, 1.6, 0.78),
                    (8, root_midi, 1.8, 0.84),
                    (14, oct_midi, 1.5, 0.76),
                )
            elif mode == "breakdown_3b":
                # Stage 3B: warmer octave-bouncing triangle bass lifting energy
                notes_bar = (
                    (0, root_midi, 2.0, 0.94),
                    (2, oct_midi, 1.6, 0.84),
                    (4, root_midi, 1.8, 0.88),
                    (6, fifth_midi, 1.8, 0.86),
                    (8, root_midi, 2.0, 0.94),
                    (10, oct_midi, 1.6, 0.86),
                    (12, fifth_midi, 1.8, 0.88),
                    (14, lead_in_midi, 1.8, 0.90),
                )
            elif mode == "breakdown_3c":
                # Stage 3C: rising bass build dropping cleanly on Bar 56 beats 3-4 before drop
                if b_idx == n_bars - 1:
                    notes_bar = (
                        (0, root_midi, 2.0, 0.98),
                        (2, oct_midi, 1.6, 0.92),
                        (4, root_midi, 2.0, 0.98),
                        (6, fifth_midi, 1.5, 0.94),
                    )
                else:
                    notes_bar = (
                        (0, root_midi, 1.8, 0.98),
                        (2, oct_midi, 1.5, 0.90),
                        (4, root_midi, 1.8, 0.94),
                        (6, fifth_midi, 1.6, 0.92),
                        (8, root_midi, 1.8, 0.98),
                        (10, oct_midi, 1.5, 0.92),
                        (12, fifth_midi, 1.8, 0.94),
                        (14, lead_in_midi, 1.8, 0.96),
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
            is_soft_bd = mode in ("breakdown", "breakdown_3a")
            note_sig = synth_nes_triangle_bass(
                f_hz,
                duration=dur_s,
                retro_mix=0.80,
                punch_semitones=5.5 if is_soft_bd else 7.0,
                punch_ms=14.0 if is_soft_bd else 16.0,
                cutoff_hz=3000.0 if is_soft_bd else 4200.0,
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
    """Render pure D-Major lead_pulse, chord-tone counter_harmony & preserved chip_arp_sparkle."""
    bars = 8
    total_samples = bars * SAMPLES_PER_BAR
    step_samples = SAMPLES_PER_BAR / 16.0

    if variant == "canopy":
        raw_hook = CANOPY_HOOK_B
        octave_double = True
        arp_rate_hz: float | None = 48.0
        arp_div: str | None = None
        arp_pat = "up_down"
        arp_oct = 5
        arp_mask = (1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 1)
        lead_gain, counter_gain, arp_gain = 0.92, 0.72, 0.54
    elif variant == "breakdown_3a":
        # Stage 3A: sparse music-box-like 12.5% pulse chimes (lead & counter rest in grid)
        raw_hook = BREAKDOWN_ECHO_HOOK
        octave_double = False
        arp_rate_hz = None
        arp_div = "1/32"
        arp_pat = "up"
        arp_oct = 5
        arp_mask = (1, 0, 1, 0, 0, 1, 0, 0, 1, 0, 1, 0, 0, 1, 0, 0)
        lead_gain, counter_gain, arp_gain = 0.68, 0.64, 0.66
    elif variant == "breakdown_3b":
        # Stage 3B: playful counter_harmony answering motif over sparkling chimes
        raw_hook = BREAKDOWN_ECHO_HOOK
        octave_double = False
        arp_rate_hz = None
        arp_div = "1/32"
        arp_pat = "ping_pong"
        arp_oct = 5
        arp_mask = (1, 1, 0, 1, 1, 0, 0, 0, 1, 1, 0, 1, 1, 0, 0, 0)
        lead_gain, counter_gain, arp_gain = 0.72, 0.74, 0.64
    elif variant in ("breakdown", "breakdown_3c"):
        # Stage 3C: rising lead_pulse + answering counter_harmony + energized arp build
        raw_hook = BREAKDOWN_ECHO_HOOK
        octave_double = False
        arp_rate_hz = 52.0
        arp_div = None
        arp_pat = "up_down"
        arp_oct = 5
        arp_mask = (1, 1, 1, 1, 1, 1, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1)
        lead_gain, counter_gain, arp_gain = 0.84, 0.74, 0.62
    elif variant == "return":
        raw_hook = CANOPY_HOOK_B
        octave_double = True
        arp_rate_hz = 54.0
        arp_div = None
        arp_pat = "up"
        arp_oct = 5
        arp_mask = None
        lead_gain, counter_gain, arp_gain = 0.94, 0.76, 0.56
    elif variant == "overdrive":
        raw_hook = CANOPY_HOOK_B
        octave_double = True
        arp_rate_hz = 60.0
        arp_div = None
        arp_pat = "up_down"
        arp_oct = 5
        arp_mask = None
        lead_gain, counter_gain, arp_gain = 0.96, 0.78, 0.58
    elif variant == "cadence":
        raw_hook = OVERDRIVE_CADENCE_8BAR
        octave_double = True
        arp_rate_hz = 50.0
        arp_div = None
        arp_pat = "up"
        arp_oct = 5
        arp_mask = None
        lead_gain, counter_gain, arp_gain = 0.98, 0.80, 0.56
    else:  # "sprint" (Stage 1: catchy 25% verse call-and-response + chord-tone counter fills)
        raw_hook = MAIN_HOOK_A
        octave_double = False
        arp_rate_hz = 45.0
        arp_div = None
        arp_pat = "up"
        arp_oct = 5
        arp_mask = (1, 1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0)
        lead_gain, counter_gain, arp_gain = 0.92, 0.68, 0.46

    is_bd_var = variant in ("breakdown", "breakdown_3a", "breakdown_3b", "breakdown_3c")
    # 1) Lead Pulse: pure D-Major singable theme with warm sustained envelopes & chorus octave lift
    lead = make_stereo_buffer(total_samples)
    lead_events = _to_chip_events(raw_hook)
    vib_depth = 0.0052 if is_bd_var else 0.0068

    for idx, ev in enumerate(lead_events):
        pos = int(round(ev.step * step_samples))
        if pos >= total_samples:
            continue
        dur_s = max(0.05, (ev.duration_steps * step_samples) / float(SAMPLE_RATE))
        midi_val = note_to_midi(str(ev.note))
        f_hz = midi_to_freq(midi_val)
        slide_hz = midi_to_freq(note_to_midi(str(ev.slide_from))) if ev.slide_from else None

        smp = synth_pulse_duty_lead(
            f_hz,
            duration=dur_s,
            duty=ev.duty,
            slide_from_freq=slide_hz,
            vibrato_hz=5.4,
            vibrato_depth=vib_depth if ev.duration_steps >= 2.0 else 0.0032,
            vibrato_delay_s=0.075,
            attack_s=0.004,
            decay_s=0.14,
            sustain=0.86,
            release_s=0.045,
            brightness_hz=9600.0 if is_bd_var else 11800.0,
            velocity=ev.velocity,
            seed=seed + idx * 7,
            sample_rate=SAMPLE_RATE,
        )
        mix_into(lead, smp, pos, gain=lead_gain, pan=-0.08)

        # Chorus / Stage 2 & Stage 4 & Stage 5 subtle octave-down doubling (-12 st, 25% duty)
        if octave_double:
            oct_smp = synth_pulse_duty_lead(
                f_hz * 0.5,
                duration=dur_s,
                duty=0.25,
                slide_from_freq=(slide_hz * 0.5) if slide_hz else None,
                vibrato_hz=5.4,
                vibrato_depth=vib_depth * 0.80 if ev.duration_steps >= 2.0 else 0.0025,
                vibrato_delay_s=0.080,
                attack_s=0.005,
                decay_s=0.14,
                sustain=0.84,
                release_s=0.045,
                brightness_hz=7600.0,
                velocity=ev.velocity,
                seed=seed + 400 + idx * 7,
                sample_rate=SAMPLE_RATE,
            )
            mix_into(lead, oct_smp, pos, gain=lead_gain * 0.34, pan=0.06)

    # 2) Counter-Harmony Square: strictly chord-tone (3rd, 5th, octave) answering fills & twin voice
    counter = make_stereo_buffer(total_samples)
    counter_events = build_counter_harmony_events(raw_hook, variant=variant, start_bar=start_bar)
    for idx, ev in enumerate(counter_events):
        pos = int(round(ev.step * step_samples))
        if pos >= total_samples:
            continue
        dur_s = max(0.05, (ev.duration_steps * step_samples) / float(SAMPLE_RATE))
        f_hz = midi_to_freq(note_to_midi(str(ev.note)))
        smp = synth_pulse_duty_lead(
            f_hz,
            duration=dur_s,
            duty=ev.duty,
            vibrato_hz=5.1,
            vibrato_depth=0.0038 if ev.duration_steps >= 2.5 else 0.0020,
            vibrato_delay_s=0.08,
            attack_s=0.005,
            decay_s=0.12,
            sustain=0.82,
            release_s=0.040,
            brightness_hz=8400.0,
            velocity=ev.velocity,
            seed=seed + 900 + idx * 11,
            sample_rate=SAMPLE_RATE,
        )
        mix_into(counter, smp, pos, gain=counter_gain, pan=0.28)

    # 3) Rapid Chip Arp Sparkle: crisp 12.5% music-box chimes in 3A, 25% in 3B/3C, 12.5% full speed
    arp_duty = 0.25 if variant in ("breakdown", "breakdown_3b", "breakdown_3c") else 0.125
    arp_sequencer = ChipArpSequencer(
        samples_per_bar=SAMPLES_PER_BAR,
        rate_hz=arp_rate_hz,
        division=arp_div,
        duty=arp_duty,
        pattern="up",
        seed=seed + 19,
        sample_rate=SAMPLE_RATE,
    )
    arp = arp_sequencer.render_progression(
        HARMONY_TRACK,
        bars=bars,
        start_bar=start_bar,
        octave=arp_oct,
        pattern=arp_pat,
        duty=arp_duty,
        gate_mask=arp_mask,
        steps_per_bar=16,
        velocity=0.85,
        pan=-0.26,
        pan_spread=0.18,
    )
    arp = (arp * np.float32(arp_gain)).astype(np.float32)

    # Trim final cadence bar tail cleanly so the final D-major hit rings crisp and ends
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

    # 80/20 Retro-Modern polish: light dotted-eighth echo (15% wet normal, 24% wet in breakdown)
    delay_mix = 0.24 if is_bd_var else 0.15
    lead = effect_dotted_delay(
        lead, bpm=float(BPM), mix=delay_mix, feedback=0.34, cutoff_hz=3800.0, sample_rate=SAMPLE_RATE
    )
    arp = effect_dotted_delay(
        arp,
        bpm=float(BPM),
        mix=0.26 if is_bd_var else 0.14,
        feedback=0.38 if is_bd_var else 0.28,
        cutoff_hz=4600.0,
        sample_rate=SAMPLE_RATE,
    )

    if is_bd_var:
        arp = stereo_reverb_swell(
            arp, wet_curve=0.24, feedback=0.72, damp=0.40, sample_rate=SAMPLE_RATE
        )
        lead = stereo_reverb_swell(
            lead, wet_curve=0.20, feedback=0.68, damp=0.42, sample_rate=SAMPLE_RATE
        )

    # Gentle stereo sculpting keeping lows clean and widening upper chiptune sparkle slightly
    counter = stereo_width_sculpt(counter, sub_mono_hz=140.0, mid_width=1.12, high_width=1.22)
    arp = stereo_width_sculpt(arp, sub_mono_hz=160.0, mid_width=1.18, high_width=1.32)

    return lead.astype(np.float32), counter.astype(np.float32), arp.astype(np.float32)


def render_summit_finale_8bars(  # pylint: disable=too-many-locals
    *,
    start_bar: int = 65,
    seed: int = 7765,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Render Bars 65-72 High-Energy Summit Variation (lead_pulse, counter_harmony, chip_arp)."""
    bars = 8
    total_samples = bars * SAMPLES_PER_BAR
    step_samples = SAMPLES_PER_BAR / 16.0

    lead = make_stereo_buffer(total_samples)
    lead_events = _to_chip_events(SUMMIT_FINALE_8BAR)
    for idx, ev in enumerate(lead_events):
        pos = int(round(ev.step * step_samples))
        if pos >= total_samples:
            continue
        dur_s = max(0.045, (ev.duration_steps * step_samples) / float(SAMPLE_RATE))
        f_hz = midi_to_freq(note_to_midi(str(ev.note)))
        slide_hz = midi_to_freq(note_to_midi(str(ev.slide_from))) if ev.slide_from else None

        smp = synth_pulse_duty_lead(
            f_hz,
            duration=dur_s,
            duty=ev.duty,
            slide_from_freq=slide_hz,
            vibrato_hz=5.6,
            vibrato_depth=0.0078 if ev.duration_steps >= 3.0 else 0.0028,
            vibrato_delay_s=0.065,
            attack_s=0.003,
            decay_s=0.14,
            sustain=0.88,
            release_s=0.040,
            brightness_hz=12400.0,
            velocity=ev.velocity,
            seed=seed + idx * 7,
            sample_rate=SAMPLE_RATE,
        )
        mix_into(lead, smp, pos, gain=0.98, pan=-0.08)

        # Warm octave-down twin-pulse reinforcement on soaring notes (dur >= 2.0)
        if ev.duration_steps >= 2.0:
            oct_smp = synth_pulse_duty_lead(
                f_hz * 0.5,
                duration=dur_s,
                duty=0.25,
                slide_from_freq=(slide_hz * 0.5) if slide_hz else None,
                vibrato_hz=5.6,
                vibrato_depth=0.0062 if ev.duration_steps >= 3.0 else 0.0022,
                vibrato_delay_s=0.070,
                attack_s=0.004,
                decay_s=0.14,
                sustain=0.84,
                release_s=0.040,
                brightness_hz=7800.0,
                velocity=ev.velocity,
                seed=seed + 400 + idx * 7,
                sample_rate=SAMPLE_RATE,
            )
            mix_into(lead, oct_smp, pos, gain=0.34, pan=0.06)

    # Lively call-and-response counter-melody trading diatonic 3rds/6ths w/ lead_pulse
    counter = make_stereo_buffer(total_samples)
    for idx, (st, note_name, dur_st, vel) in enumerate(SUMMIT_FINALE_COUNTER_8BAR):
        pos = int(round(st * step_samples))
        if pos >= total_samples:
            continue
        dur_s = max(0.045, (dur_st * step_samples) / float(SAMPLE_RATE))
        f_hz = midi_to_freq(note_to_midi(note_name))
        smp = synth_pulse_duty_lead(
            f_hz,
            duration=dur_s,
            duty=0.25 if dur_st <= 1.25 else 0.50,
            vibrato_hz=5.2,
            vibrato_depth=0.0042 if dur_st >= 2.5 else 0.0018,
            vibrato_delay_s=0.070,
            attack_s=0.004,
            decay_s=0.12,
            sustain=0.84,
            release_s=0.036,
            brightness_hz=9200.0,
            velocity=vel,
            seed=seed + 900 + idx * 11,
            sample_rate=SAMPLE_RATE,
        )
        mix_into(counter, smp, pos, gain=0.82, pan=0.28)

    arp_seq = ChipArpSequencer(
        samples_per_bar=SAMPLES_PER_BAR,
        rate_hz=60.0,
        duty=0.125,
        pattern="up_down",
        seed=seed + 19,
        sample_rate=SAMPLE_RATE,
    )
    arp = arp_seq.render_progression(
        HARMONY_TRACK,
        bars=bars,
        start_bar=start_bar,
        octave=5,
        pattern="up_down",
        duty=0.125,
        steps_per_bar=16,
        velocity=0.86,
        pan=-0.26,
        pan_spread=0.20,
    )
    arp = (arp * np.float32(0.58)).astype(np.float32)

    lead = effect_dotted_delay(
        lead, bpm=float(BPM), mix=0.15, feedback=0.34, cutoff_hz=3900.0, sample_rate=SAMPLE_RATE
    )
    arp = effect_dotted_delay(
        arp, bpm=float(BPM), mix=0.14, feedback=0.28, cutoff_hz=4600.0, sample_rate=SAMPLE_RATE
    )
    counter = stereo_width_sculpt(counter, sub_mono_hz=140.0, mid_width=1.14, high_width=1.24)
    arp = stereo_width_sculpt(arp, sub_mono_hz=160.0, mid_width=1.18, high_width=1.32)
    return lead.astype(np.float32), counter.astype(np.float32), arp.astype(np.float32)


def render_victory_fanfare_4bars(  # pylint: disable=too-many-locals
    *,
    start_bar: int = 73,
    seed: int = 7773,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Render Bars 73-76 Victory Fanfare & Sustained Shimmering D-Major Resolution."""
    bars = 4
    total_samples = bars * SAMPLES_PER_BAR
    step_samples = SAMPLES_PER_BAR / 16.0

    lead = make_stereo_buffer(total_samples)
    lead_events = _to_chip_events(VICTORY_FANFARE_4BAR)
    for idx, ev in enumerate(lead_events):
        pos = int(round(ev.step * step_samples))
        if pos >= total_samples:
            continue
        dur_s = max(0.045, (ev.duration_steps * step_samples) / float(SAMPLE_RATE))
        f_hz = midi_to_freq(note_to_midi(str(ev.note)))
        slide_hz = midi_to_freq(note_to_midi(str(ev.slide_from))) if ev.slide_from else None

        smp = synth_pulse_duty_lead(
            f_hz,
            duration=dur_s,
            duty=ev.duty,
            slide_from_freq=slide_hz,
            vibrato_hz=5.6,
            vibrato_depth=0.0080 if ev.duration_steps >= 3.0 else 0.0028,
            vibrato_delay_s=0.065,
            attack_s=0.003,
            decay_s=0.15,
            sustain=0.88,
            release_s=0.055 if ev.step >= 56.0 else 0.040,
            brightness_hz=12400.0,
            velocity=ev.velocity,
            seed=seed + idx * 7,
            sample_rate=SAMPLE_RATE,
        )
        mix_into(lead, smp, pos, gain=1.00, pan=-0.08)

        # Twin-pulse octave-down doubling across the heroic Victory Fanfare
        oct_smp = synth_pulse_duty_lead(
            f_hz * 0.5,
            duration=dur_s,
            duty=0.25,
            slide_from_freq=(slide_hz * 0.5) if slide_hz else None,
            vibrato_hz=5.6,
            vibrato_depth=0.0064 if ev.duration_steps >= 3.0 else 0.0022,
            vibrato_delay_s=0.070,
            attack_s=0.004,
            decay_s=0.15,
            sustain=0.86,
            release_s=0.055 if ev.step >= 56.0 else 0.040,
            brightness_hz=8000.0,
            velocity=ev.velocity,
            seed=seed + 400 + idx * 7,
            sample_rate=SAMPLE_RATE,
        )
        mix_into(lead, oct_smp, pos, gain=0.38, pan=0.06)

    # Twin-pulse 3rd/octave fanfare harmony + sustained Bar 76 D-major victory chord
    counter = make_stereo_buffer(total_samples)
    for idx, (st, note_name, dur_st, vel) in enumerate(VICTORY_FANFARE_COUNTER_4BAR):
        pos = int(round(st * step_samples))
        if pos >= total_samples:
            continue
        dur_s = max(0.045, (dur_st * step_samples) / float(SAMPLE_RATE))
        f_hz = midi_to_freq(note_to_midi(note_name))
        smp = synth_pulse_duty_lead(
            f_hz,
            duration=dur_s,
            duty=0.25 if dur_st <= 1.25 else 0.50,
            vibrato_hz=5.3,
            vibrato_depth=0.0048 if dur_st >= 3.0 else 0.0020,
            vibrato_delay_s=0.070,
            attack_s=0.004,
            decay_s=0.14,
            sustain=0.86,
            release_s=0.060 if st >= 56.0 else 0.038,
            brightness_hz=9400.0,
            velocity=vel,
            seed=seed + 900 + idx * 11,
            sample_rate=SAMPLE_RATE,
        )
        pan_c = 0.24 if idx % 2 == 0 else 0.32
        mix_into(counter, smp, pos, gain=0.82, pan=pan_c)

    # Driving 16th-note chip arp shimmer on Bars 73-75 -> shimmering octave D-major chord on Bar 76
    arp_seq = ChipArpSequencer(
        samples_per_bar=SAMPLES_PER_BAR,
        rate_hz=56.0,
        duty=0.125,
        pattern="up_down",
        seed=seed + 19,
        sample_rate=SAMPLE_RATE,
    )
    arp = arp_seq.render_progression(
        HARMONY_TRACK,
        bars=bars,
        start_bar=start_bar,
        octave=5,
        pattern="up_down",
        duty=0.125,
        steps_per_bar=16,
        velocity=0.88,
        pan=-0.24,
        pan_spread=0.22,
    )
    arp = (arp * np.float32(0.58)).astype(np.float32)

    # Bar 76 (bar index 3): replace with sustained shimmering 2-octave D-major victory chord!
    bar4_s0 = 3 * SAMPLES_PER_BAR
    arp[bar4_s0:] = 0.0
    victory_arp_seq = ChipArpSequencer(
        SAMPLES_PER_BAR,
        rate_hz=54.0,
        duty=0.25,
        pattern="up_down",
        octave_span=2,
        seed=seed + 77,
    )
    victory_chord_arp = victory_arp_seq.render_chord(
        ("D5", "F#5", "A5", "D6"),
        duration_samples=int(SAMPLES_PER_BAR * 0.94),
        velocity=0.92,
        pan=-0.16,
    )
    mix_into(arp, victory_chord_arp, bar4_s0, gain=0.66)

    lead = effect_dotted_delay(
        lead, bpm=float(BPM), mix=0.16, feedback=0.35, cutoff_hz=4000.0, sample_rate=SAMPLE_RATE
    )
    arp = effect_dotted_delay(
        arp, bpm=float(BPM), mix=0.18, feedback=0.32, cutoff_hz=4800.0, sample_rate=SAMPLE_RATE
    )
    # Subtle shimmering stereo reverb bloom on the Bar 76 victory chord
    bar4_tail_lead = stereo_reverb_swell(
        lead[bar4_s0:], wet_curve=0.22, feedback=0.72, damp=0.38, sample_rate=SAMPLE_RATE
    )
    bar4_tail_arp = stereo_reverb_swell(
        arp[bar4_s0:], wet_curve=0.26, feedback=0.74, damp=0.36, sample_rate=SAMPLE_RATE
    )
    lead[bar4_s0:] = bar4_tail_lead
    arp[bar4_s0:] = bar4_tail_arp

    counter = stereo_width_sculpt(counter, sub_mono_hz=140.0, mid_width=1.16, high_width=1.26)
    arp = stereo_width_sculpt(arp, sub_mono_hz=160.0, mid_width=1.20, high_width=1.35)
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
    "BREAKDOWN_3B_LYRICAL_PREVIEW",
    "BREAKDOWN_ECHO_HOOK",
    "CANOPY_HOOK_B",
    "CHORD_COUNTER_VOICINGS",
    "MAIN_HOOK_A",
    "OVERDRIVE_CADENCE_8BAR",
    "PURE_D_MAJOR_PCS",
    "SUMMIT_FINALE_8BAR",
    "SUMMIT_FINALE_COUNTER_8BAR",
    "VICTORY_FANFARE_4BAR",
    "VICTORY_FANFARE_COUNTER_4BAR",
    "build_counter_harmony_events",
    "drums_chip_loop",
    "make_breakdown_exit_fill_1bar",
    "modern_pad_glow_loop",
    "render_counterpoint_8bars",
    "render_summit_finale_8bars",
    "render_victory_fanfare_4bars",
    "triangle_bass_loop",
]
