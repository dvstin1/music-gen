# SPDX-License-Identifier: CC-BY-SA-4.0
# Copyright 2026 Dustin Massop
"""Per-act procedural synthesis & groovebox pattern engines for Meridian Odyssey (9:00)."""
# pylint: disable=too-many-lines,line-too-long,too-many-statements,too-many-branches

from __future__ import annotations

from typing import Any, Optional

import numpy as np

from groovebox import (
    AccentFlangerDriveMacro,
    CallResponseSequencer,
    ChopBassNote,
    ChopBassSequencer,
    CrossfadeStemBus,
    IDMPolyrhythmEngine,
    LockState,
    ProbabilityFillGrid,
    PumpTarget,
    SidechainPumpMatrix,
    StepEvent,
    TempoBridgeRamp,
    VelocityRoundRobinVoice,
    apply_state_morph,
    humanize_grid,
    render_choke_group,
    render_step_sequence,
    sync_lfo,
)
from synth import (
    bandpass_filter,
    bus_soft_clip,
    effect_beat_repeat,
    effect_dotted_delay,
    effect_reverse_swell,
    effect_stereo_chorus,
    effect_tape_stop,
    formant_filter_morph,
    highpass_filter,
    lowpass_filter,
    lowpass_sweep,
    make_stereo_buffer,
    mix_into,
    parallel_drum_glue,
    soft_clip,
    stereo_reverb_swell,
    stereo_width_sculpt,
    synth_80s_polysynth,
    synth_agro_kick,
    synth_agro_reese_bass,
    synth_agro_snare,
    synth_atabaque_tom,
    synth_baile_kick,
    synth_baile_vocal_chop,
    synth_cello_legato,
    synth_cuica_perc,
    synth_didgeridoo_drone,
    synth_dusty_kick,
    synth_fm_bass,
    synth_gated_snare,
    synth_groovy_mid_bass,
    synth_grungy_808,
    synth_grungy_cowbell_saw,
    synth_hihat,
    synth_kalimba_tine,
    synth_kick,
    synth_nylon_guitar,
    synth_opl_fm_bell,
    synth_phonk_hat,
    synth_pulse_duty_lead,
    synth_pwm_bass,
    synth_room_snare_rim,
    synth_shaker,
    synth_snare_rim,
    synth_sub_bass,
    synth_supersaw_pad,
    synth_trap_hihat,
    synth_upright_piano,
    synth_vocal_pad_choir,
    synth_wood_xylophone,
    to_stereo,
    trance_gate_chopper,
    transient_shaper,
)
from tracks.meridian_odyssey.config import (
    ACTS,
    CORE_BASS_ROOTS,
    CORE_CHORD_VOICINGS,
    HARMONY_TRACK,
    LYDIAN_CHORD_VOICINGS,
    PHRYGIAN_BASS_ROOTS,
    PHRYGIAN_CHORD_VOICINGS,
    SAMPLE_RATE,
    TRACK_NAMES,
    freq_of,
    midi_to_freq,
    note_to_midi,
    samples_per_bar_for_bpm,
)

# Unifying 4-bar Meridian Motif in D Minor / Dorian: (bar_offset, step_16, note, dur_steps, vel)
MERIDIAN_MOTIF_EVENTS: tuple[tuple[int, int, str, float, float], ...] = (
    (0, 0, "D5", 3.0, 0.88),
    (0, 4, "F5", 3.0, 0.84),
    (0, 8, "A5", 4.0, 0.92),
    (0, 14, "G5", 2.0, 0.78),
    (1, 0, "F5", 4.0, 0.86),
    (1, 6, "E5", 3.0, 0.80),
    (1, 10, "D5", 4.0, 0.84),
    (2, 0, "C5", 3.0, 0.84),
    (2, 4, "E5", 3.0, 0.86),
    (2, 8, "G5", 4.0, 0.90),
    (2, 14, "F5", 2.0, 0.80),
    (3, 0, "G5", 3.5, 0.86),
    (3, 6, "F5", 3.0, 0.82),
    (3, 10, "E5", 4.0, 0.78),
)


# Catchy Act I 4-bar rhythmic hook strictly in D Natural Minor {D, E, F, G, A, Bb, C}:
# Bar 3 rests on steps 6..15 so cello turnarounds (Bars 4,12,20,28) & choir swells (8,16,24,32) breathe.
# (bar_offset_0_to_3, step_16, note_name, dur_steps, velocity)
ACT1_HOOK_4BAR: tuple[tuple[int, int, str, float, float], ...] = (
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
    (3, 3, "F5", 2.0, 0.86),
)

# Act I Bars 9-24 crisp upper-octave counter-arp strictly in D Natural Minor (carved >520 Hz so
# the heavy dirty Reese bass remains prominent; rests on Bar 3 steps 6..15 for turnaround accents):
ACT1_COUNTER_ARP_4BAR: tuple[tuple[int, int, str, float, float], ...] = (
    (0, 2, "A5", 1.2, 0.72),
    (0, 5, "D6", 1.2, 0.78),
    (0, 8, "F6", 1.5, 0.80),
    (0, 12, "E6", 1.2, 0.74),
    (1, 2, "D6", 1.2, 0.76),
    (1, 5, "F6", 1.2, 0.74),
    (1, 8, "C6", 1.5, 0.80),
    (1, 13, "A5", 1.2, 0.72),
    (2, 2, "E6", 1.2, 0.74),
    (2, 5, "C6", 1.2, 0.76),
    (2, 8, "F6", 1.5, 0.82),
    (2, 13, "E6", 1.2, 0.74),
    (3, 2, "D6", 1.2, 0.76),
    (3, 5, "C6", 1.2, 0.72),
)

# Act I Bars 17-24 B-section hook variation strictly in D Natural Minor (lifted contour & shifted
# phrasing; preserves Bar 3 steps 6..15 rest for Bar 20 cello turnaround & Bar 24 choir swell):
ACT1_HOOK_B_4BAR: tuple[tuple[int, int, str, float, float], ...] = (
    (0, 0, "F5", 2.0, 0.94),
    (0, 3, "A5", 2.0, 0.92),
    (0, 6, "C6", 2.5, 0.98),
    (0, 10, "A5", 2.0, 0.88),
    (0, 14, "G5", 1.5, 0.84),
    (1, 0, "Bb5", 2.0, 0.94),
    (1, 4, "A5", 2.0, 0.90),
    (1, 6, "F5", 2.5, 0.88),
    (1, 10, "G5", 2.5, 0.92),
    (2, 0, "A5", 2.0, 0.94),
    (2, 3, "C6", 2.0, 0.96),
    (2, 6, "Bb5", 2.5, 0.94),
    (2, 10, "A5", 2.5, 0.90),
    (3, 0, "G5", 2.0, 0.92),
    (3, 3, "A5", 2.0, 0.88),
)

# Heavy, sustained split-band dirty Reese bass for Act I (8-bar cycle in D Minor / Dorian):
# Locked to Dm9 -> Bbmaj7 -> Fmaj9 -> Csus4 roots (D1/D2, Bb1, F1/F2, C2, G1).
# Every note sustains 1.50..3.00 beats (6.0..12.0 steps) with >=0.50..1.50 beat gaps between hits
# plus full half-bar+ dropouts on Bars 3 & 7 (steps 8..15 / 7..15) before the 4-bar turnarounds:
# (bar_in_8, step_16, note_name, dur_steps, gain)
ACT1_DIRTY_BASS_EVENTS_8BAR: tuple[tuple[int, int, str, float, float], ...] = (
    # Bar 0 (Dm9): 2.50-beat D1 sustain -> 1.50-beat empty space
    (0, 0, "D1", 10.0, 1.00),
    # Bar 1 (Bbmaj7): 1.50-beat Bb1 -> 0.50-beat gap -> 1.50-beat D2 -> 0.50-beat gap
    (1, 0, "Bb1", 6.0, 0.96),
    (1, 8, "D2", 6.0, 0.90),
    # Bar 2 (Fmaj9 — global Bar 3 drop entry): 2.75-beat F1 sustain -> 1.25-beat empty space
    (2, 0, "F1", 11.0, 1.00),
    # Bar 3 (Csus4): 2.00-beat C2 sustain -> full half-bar (2.00-beat) turnaround dropout
    (3, 0, "C2", 8.0, 0.95),
    # Bar 4 (Dm9): 3.00-beat D1 sustain -> 1.00-beat empty space
    (4, 0, "D1", 12.0, 1.00),
    # Bar 5 (Bbmaj7): 2.50-beat Bb1 sustain -> 1.50-beat empty space
    (5, 0, "Bb1", 10.0, 0.96),
    # Bar 6 (Fmaj9): 1.50-beat F1 -> 0.50-beat gap -> 1.50-beat F2 -> 0.50-beat gap
    (6, 0, "F1", 6.0, 0.98),
    (6, 8, "F2", 6.0, 0.90),
    # Bar 7 (Csus4): 1.75-beat G1 sustain -> 2.25-beat turnaround dropout back into D1
    (7, 0, "G1", 7.0, 0.94),
)

# Sunset-style groovy D-Minor split-band 808 (Act VIII finale, rich grit 4.0..5.0):
ACT8_808_EVENTS_4BAR: tuple[tuple[int, int, str, Optional[str], float, float, float], ...] = (
    # Bar 0 (Dm9)
    (0, 0, "D1", None, 5.2, 4.0, 0.98),
    (0, 6, "D1", "D2", 3.6, 4.6, 0.92),
    (0, 10, "A2", "D2", 3.4, 4.8, 0.90),
    (0, 14, "F1", "Bb1", 1.8, 4.2, 0.84),
    # Bar 1 (Bbmaj7)
    (1, 0, "Bb1", None, 5.0, 4.1, 0.96),
    (1, 6, "Bb2", "F1", 3.6, 4.8, 0.90),
    (1, 10, "F1", "F2", 3.4, 4.7, 0.90),
    (1, 14, "A1", None, 1.8, 4.0, 0.84),
    # Bar 2 (Fmaj9 — syncopated 0, 3, 6, 10 bar variation)
    (2, 0, "F1", None, 2.9, 4.2, 0.98),
    (2, 3, "F2", "F1", 2.8, 4.8, 0.88),
    (2, 6, "G1", "G2", 3.6, 4.7, 0.90),
    (2, 10, "C2", "F1", 5.2, 5.0, 0.92),
    # Bar 3 (Csus4 deep octave dive & turnaround into D1)
    (3, 0, "C2", "C1", 4.6, 4.2, 0.95),
    (3, 6, "G2", "G1", 3.6, 4.8, 0.90),
    (3, 10, "F1", "A2", 3.5, 5.0, 0.92),
    (3, 14, "A1", "D1", 1.8, 4.4, 0.86),
)

# Act VIII sparse rest-aligned bell counter-line in C4..A4 (strictly in MERIDIAN_MOTIF_EVENTS gaps):
ACT8_COUNTER_BELL_4BAR: tuple[tuple[int, int, str, float, float], ...] = (
    (0, 12, "A4", 1.5, 0.72),
    (1, 4, "D4", 1.5, 0.70),
    (1, 14, "F4", 1.5, 0.72),
    (2, 12, "E4", 1.5, 0.70),
    (3, 4, "D4", 1.5, 0.70),
    (3, 14, "C4", 1.5, 0.72),
)

# Act II Bars 41-62 warm cello counter-melody weaving in open rests (D Minor / Dorian):
# (bar_in_4, step_16, note_name, prev_slide_note, dur_steps, velocity)
ACT2_CELLO_COUNTER_4BAR: tuple[tuple[int, int, str, Optional[str], float, float], ...] = (
    (0, 6, "A3", None, 6.0, 0.78),
    (0, 12, "G3", "A3", 4.0, 0.74),
    (1, 4, "F3", "G3", 6.0, 0.80),
    (1, 12, "D3", "F3", 4.0, 0.74),
    (2, 6, "G3", "D3", 6.0, 0.78),
    (2, 12, "E3", "G3", 4.0, 0.74),
    (3, 4, "F3", "E3", 6.0, 0.80),
    (3, 10, "A3", "F3", 5.0, 0.78),
)

# Act II Bars 41-48 & 57-62 delicate high kalimba octave-echo answering rests (D Minor / Dorian):
ACT2_KALIMBA_ECHO_4BAR: tuple[tuple[int, int, str, float, float], ...] = (
    (0, 12, "A5", 2.0, 0.68),
    (1, 4, "D6", 2.0, 0.72),
    (1, 14, "A5", 1.8, 0.66),
    (2, 12, "G5", 2.0, 0.70),
    (3, 4, "C6", 2.0, 0.72),
    (3, 14, "A5", 1.8, 0.66),
)

# Act II Bars 49-56 varied B-section kalimba motif (octave shifts, call-and-response rhythm &
# D Dorian harmonic color inside {D, E, F, G, A, Bb, B, C}):
ACT2_KALIMBA_B_4BAR: tuple[tuple[int, int, str, float, float], ...] = (
    (0, 0, "D5", 2.5, 0.90),
    (0, 3, "A5", 2.5, 0.92),
    (0, 8, "F5", 3.0, 0.86),
    (0, 12, "E5", 2.5, 0.82),
    (1, 0, "F5", 3.0, 0.88),
    (1, 5, "D5", 2.5, 0.84),
    (1, 10, "A4", 3.5, 0.86),
    (2, 0, "E5", 2.5, 0.88),
    (2, 4, "G5", 2.5, 0.90),
    (2, 8, "B5", 3.0, 0.92),
    (2, 13, "A5", 2.0, 0.84),
    (3, 0, "G5", 3.0, 0.88),
    (3, 6, "E5", 2.5, 0.84),
    (3, 10, "D5", 3.5, 0.82),
)

# Act III 8-bar punchy call-and-response lead strictly in D Natural Minor {D, E, F, G, A, Bb, C}
# Emphasizes chord tones (D, F, A, C) on downbeats with 1-2 beat breathing rests every bar:
ACT3_LEAD_MELODY_8BAR: tuple[tuple[int, int, str, float, float], ...] = (
    # Bar 0 (Dm9): punchy 3-note call -> Beat 4 rest
    (0, 0, "D5", 2.5, 0.96),
    (0, 6, "F5", 1.8, 0.88),
    (0, 8, "A5", 3.2, 0.98),
    # Bar 1 (Bbmaj7): Beats 1-2 rest (dotted delay breathes) -> 2-note response
    (1, 8, "F5", 2.8, 0.92),
    (1, 12, "D5", 2.5, 0.88),
    # Bar 2 (Fmaj9): chord-tone climb -> Beat 4 rest
    (2, 0, "C5", 2.5, 0.92),
    (2, 4, "F5", 2.5, 0.90),
    (2, 8, "A5", 3.2, 0.96),
    # Bar 3 (Csus4): Beat 1 rest -> concise answer -> Beat 4 rest
    (3, 4, "G5", 2.8, 0.92),
    (3, 8, "F5", 2.8, 0.88),
    # Bar 4 (Dm9): high chord-tone call -> Beat 4 rest
    (4, 0, "A5", 2.5, 0.98),
    (4, 6, "G5", 1.8, 0.88),
    (4, 8, "F5", 3.2, 0.94),
    # Bar 5 (Bbmaj7): Beats 1-2 rest -> expressive Bb5 -> A5 lift
    (5, 8, "Bb5", 2.8, 0.96),
    (5, 12, "A5", 2.5, 0.90),
    # Bar 6 (Fmaj9): peak C6 call -> Beat 4 rest
    (6, 0, "C6", 2.8, 1.00),
    (6, 6, "A5", 1.8, 0.90),
    (6, 8, "G5", 3.2, 0.94),
    # Bar 7 (Csus4): Beats 1-2 rest -> clean D-minor turnaround
    (7, 8, "G5", 2.2, 0.92),
    (7, 11, "F5", 2.2, 0.88),
    (7, 14, "D5", 1.8, 0.90),
)


# Act III Bars 9-16 & 25-32 B-section lead variation strictly in D Natural Minor {D, E, F, G, A, Bb, C}:
# Preserves spacious 1-2 beat breathing rests & chord tones {D, F, A, C} on downbeats with lifted peak:
ACT3_LEAD_MELODY_B_8BAR: tuple[tuple[int, int, str, float, float], ...] = (
    # Bar 0 (Dm9): lifted F5 -> A5 -> C6 call -> Beat 4 rest
    (0, 0, "F5", 2.5, 0.96),
    (0, 6, "A5", 1.8, 0.90),
    (0, 8, "C6", 3.2, 0.98),
    # Bar 1 (Bbmaj7): Beats 1-2 rest -> A5 -> F5 answer
    (1, 8, "A5", 2.8, 0.94),
    (1, 12, "F5", 2.5, 0.88),
    # Bar 2 (Fmaj9): airy A5 -> G5 -> C6 climb -> Beat 4 rest
    (2, 0, "A5", 2.5, 0.94),
    (2, 4, "G5", 2.5, 0.90),
    (2, 8, "C6", 3.2, 0.98),
    # Bar 3 (Csus4): Beat 1 rest -> Bb5 -> G5 answer -> Beat 4 rest
    (3, 4, "Bb5", 2.6, 0.92),
    (3, 8, "G5", 2.8, 0.90),
    # Bar 4 (Dm9): soaring D6 peak call -> Beat 4 rest
    (4, 0, "D6", 2.5, 1.00),
    (4, 6, "C6", 1.8, 0.92),
    (4, 8, "A5", 3.2, 0.96),
    # Bar 5 (Bbmaj7): Beats 1-2 rest -> C6 -> Bb5 lift
    (5, 8, "C6", 2.8, 0.96),
    (5, 12, "Bb5", 2.5, 0.90),
    # Bar 6 (Fmaj9): bright C6 -> D6 -> A5 crest -> Beat 4 rest
    (6, 0, "C6", 2.6, 0.98),
    (6, 6, "D6", 2.0, 0.96),
    (6, 8, "A5", 3.2, 0.94),
    # Bar 7 (Csus4): Beats 1-2 rest -> crisp turnaround back to D5
    (7, 8, "A5", 2.2, 0.92),
    (7, 11, "G5", 2.2, 0.88),
    (7, 14, "F5", 1.8, 0.90),
)

# Act V single tight pre-peak cutout (final 1/8 bar = 214 ms of Bar 16 right before Bar 17 peak):
# (0-based bar_idx, start_step, silence_ms, style)
ACT5_MICRO_BREAKDOWNS: tuple[tuple[int, int, float, str], ...] = (
    (15, 14, 214.0, "pre_peak_snap_cutout"),
)

# Act V Bars 9-16 & 25-32 chord-locked D Phrygian cowbell + vocal chop response riff:
# Strictly consonant against Dm(b9) -> Ebmaj7 -> Bbmaj7 -> Asus4 (zero Bb5/Eb5 tritone or
# minor-2nd clashes over Bbmaj7/Asus4 and zero step-15 barline bleed into the next chord):
# (bar_in_4, step_16, note_name, velocity)
ACT5_COWBELL_B_4BAR: tuple[tuple[int, int, str, float], ...] = (
    # Bar 0 (Dm(b9): D, Eb, F, A, C)
    (0, 8, "F5", 0.94),
    (0, 10, "D5", 0.88),
    (0, 12, "Eb5", 0.90),
    (0, 14, "D5", 0.86),
    # Bar 1 (Ebmaj7: Eb, G, Bb, D, F)
    (1, 8, "G5", 0.94),
    (1, 10, "F5", 0.88),
    (1, 12, "Eb5", 0.92),
    (1, 14, "D5", 0.86),
    # Bar 2 (Bbmaj7: Bb, D, F, A, C)
    (2, 8, "F5", 0.94),
    (2, 10, "G5", 0.88),
    (2, 12, "F5", 0.92),
    (2, 14, "D5", 0.86),
    # Bar 3 (Asus4: A, D, E, G, A — strictly D Phrygian A5->G5->F5->D5 resolving to Dm downbeat)
    (3, 8, "A5", 0.92),
    (3, 10, "G5", 0.90),
    (3, 12, "F5", 0.88),
    (3, 14, "D5", 0.86),
)

# Act VI Bars 9-36 sparse high-register OPL FM bell chimes answering strictly in open topline rests
# (100% pure D Natural Minor chord tones of Dm9 / Bbmaj7 / Fmaj9 / Csus4; zero E-over-Csus4 or F-over-Fmaj9 clashes):
ACT6_BELL_COUNTER_4BAR: tuple[tuple[int, int, str, float, float], ...] = (
    (0, 12, "D6", 2.0, 0.72),
    (1, 10, "D6", 2.5, 0.74),
    (2, 12, "A5", 2.0, 0.74),
    (3, 10, "D6", 2.5, 0.74),
)

# Act VI Bars 17-36 spacious liquid DnB topline strictly locked to triad chord tones of
# Dm9 / Bbmaj7 / Fmaj9 / Csus4 with generous 2-beat rests for ACT6_BELL_COUNTER_4BAR to answer:
ACT6_LIQUID_TOPLINE_4BAR: tuple[tuple[int, int, str, float, float], ...] = (
    (0, 0, "A5", 4.0, 0.86),
    (0, 6, "F5", 3.5, 0.82),
    (1, 0, "F5", 5.5, 0.84),
    (2, 0, "A5", 4.0, 0.88),
    (2, 6, "C6", 3.5, 0.90),
    (3, 0, "G5", 5.5, 0.86),
)

# Act VII Bars 9-16 soaring alternate B-phrase in D Minor / Dorian (w/ F Lydian lift on bars 4..7):
ACT7_MELODY_B_8BAR: tuple[tuple[int, int, str, float, float], ...] = (
    (0, 0, "A5", 3.0, 0.92),
    (0, 4, "G5", 2.5, 0.86),
    (0, 8, "F5", 3.5, 0.90),
    (0, 14, "E5", 2.0, 0.82),
    (1, 0, "F5", 4.0, 0.90),
    (1, 6, "A5", 3.0, 0.92),
    (1, 10, "D5", 4.0, 0.86),
    (2, 0, "E5", 3.0, 0.88),
    (2, 4, "G5", 3.0, 0.90),
    (2, 8, "C6", 4.0, 0.96),
    (2, 14, "A5", 2.0, 0.84),
    (3, 0, "G5", 3.5, 0.90),
    (3, 6, "A5", 3.0, 0.88),
    (3, 10, "G5", 4.0, 0.84),
    # Bars 4-7 (Global Bars 235-238 & 243-246): strictly pure D Natural Minor chord tones,
    # zero B-natural tritone/minor-2nd clashes, resolving G5 -> F5 -> E5 cleanly back into D5
    (4, 0, "A5", 3.0, 0.94),
    (4, 4, "C6", 3.0, 0.96),
    (4, 8, "D6", 3.5, 0.96),
    (4, 14, "C6", 2.0, 0.88),
    (5, 0, "Bb5", 4.0, 0.94),
    (5, 6, "A5", 3.0, 0.88),
    (5, 10, "F5", 4.0, 0.90),
    (6, 0, "F5", 3.0, 0.90),
    (6, 4, "A5", 3.0, 0.94),
    (6, 8, "G5", 3.5, 0.94),
    (6, 14, "A5", 2.0, 0.88),
    (7, 0, "G5", 3.5, 0.92),
    (7, 6, "F5", 3.0, 0.88),
    (7, 10, "E5", 4.0, 0.86),
)

# Act VII Bars 9-16 (0-based 8..16 excl.) dry acoustic/clap-rim snare contrast window
ACT7_SNARE_SWAP_BARS: tuple[int, int] = (8, 16)


def _empty_act_stems(num_samples: int) -> dict[str, np.ndarray]:
    """Allocate zeroed stereo buffers for all 7 track layers."""
    return {name: make_stereo_buffer(num_samples) for name in TRACK_NAMES}


def _tile_to_length(loop: np.ndarray, total_samples: int) -> np.ndarray:
    """Tile a stereo loop cleanly to exact length ``total_samples``."""
    n_loop = loop.shape[0]
    if n_loop <= 0 or total_samples <= 0:
        return make_stereo_buffer(max(0, total_samples))
    reps = (total_samples + n_loop - 1) // n_loop
    return np.tile(loop, (reps, 1))[:total_samples].astype(np.float32)


def _tile_aligned_from(loop: np.ndarray, total_samples: int, start_sample: int) -> np.ndarray:
    """Tile ``loop`` phase-locked to global bar 0, entering cleanly at ``start_sample``."""
    n_loop = loop.shape[0]
    out = make_stereo_buffer(max(0, total_samples))
    if n_loop <= 0 or total_samples <= 0 or start_sample >= total_samples:
        return out
    s0 = max(0, int(start_sample))
    offset = s0 % n_loop
    rolled = np.concatenate((loop[offset:], loop[:offset]), axis=0) if offset > 0 else loop
    out[s0:] = _tile_to_length(rolled, total_samples - s0)
    return out


def render_act1_dirty_reese_8bar(  # pylint: disable=too-many-locals
    spb: int,
    events: tuple[tuple[int, int, str, float, float], ...],
) -> tuple[np.ndarray, np.ndarray]:
    """Render Act I split-band heavy sustained dirty Reese bass across an 8-bar loop.

    Returns ``(sub_8b, mid_8b)`` stereo float32 buffers:
    - ``sub_8b``: strictly mono clean sine/triangle fundamental low-passed below 120 Hz.
    - ``mid_8b``: dirty 120–2200 Hz detuned sawtooth pair + ``synth_agro_reese_bass`` core
      driven through asymmetric ``np.tanh`` / ``soft_clip`` saturation with subtle stereo spread
      and clean silence in every inter-note gap.
    """
    total_8b = 8 * spb
    sub_8b = make_stereo_buffer(total_8b)
    saw_8b = make_stereo_buffer(total_8b)
    gate_mask = np.zeros(total_8b, dtype=np.float32)
    gain_mask = np.zeros(total_8b, dtype=np.float32)
    reese_events: list[tuple[int, int, float]] = []

    atk_n = max(1, int(round(0.008 * SAMPLE_RATE)))
    rel_n = max(1, int(round(0.024 * SAMPLE_RATE)))
    punch_n = max(1, int(round(0.024 * SAMPLE_RATE)))

    for bar_idx, step_16, note_name, dur_steps, gain in events:
        s0 = bar_idx * spb + (step_16 * spb) // 16
        seg_len = max(16, int(round((dur_steps * spb) / 16.0)))
        s1 = min(total_8b, s0 + seg_len)
        seg_len = s1 - s0
        if seg_len <= 16:
            continue

        f_hz = freq_of(note_name)
        reese_events.append((s0, s1, f_hz))
        t = np.arange(seg_len, dtype=np.float64) / float(SAMPLE_RATE)

        # Clean cosine attack/release envelope guaranteeing zero-click dead-silent rest gaps
        env = np.ones(seg_len, dtype=np.float32)
        a = min(atk_n, seg_len // 3)
        r = min(rel_n, seg_len // 3)
        if a >= 2:
            env[:a] = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, a, dtype=np.float32)))
        if r >= 2:
            env[-r:] *= 0.5 * (1.0 + np.cos(np.linspace(0.0, np.pi, r, dtype=np.float32)))

        # 1) Sub band (<120 Hz): strictly mono clean sine + warm triangle fundamental
        sub_phase = (f_hz * t) % 1.0
        sub_sine = np.sin(2.0 * np.pi * sub_phase)
        sub_tri = 2.0 * np.abs(2.0 * sub_phase - 1.0) - 1.0
        sub_raw = (0.84 * sub_sine + 0.16 * sub_tri).astype(np.float32)
        # Subtle initial weight bloom on attack without clicking
        p_n = min(punch_n, seg_len)
        sub_punch = np.ones(seg_len, dtype=np.float32)
        sub_punch[:p_n] = np.linspace(1.06, 1.00, p_n, dtype=np.float32)
        sub_filt = lowpass_filter(sub_raw, cutoff_hz=120.0, order=4, sample_rate=SAMPLE_RATE)
        sub_note = (sub_filt * env * sub_punch * np.float32(0.92 * gain)).astype(np.float32)
        sub_8b[s0:s1, 0] += sub_note
        sub_8b[s0:s1, 1] += sub_note

        # 2) Dirty upper band (120–2200 Hz): detuned sawtooth pair + octave harmonic bite.
        #    High-pass BEFORE asymmetric tanh saturation so 120–2200 Hz saturates densely
        #    without sub-fundamental dominance, then low-pass at 2150 Hz to prevent >2.5 kHz fizz.
        f_l = f_hz * (2.0 ** (-14.5 / 1200.0))
        f_r = f_hz * (2.0 ** (15.5 / 1200.0))
        f_hi_l = (f_hz * 2.0) * (2.0 ** (-9.0 / 1200.0))
        f_hi_r = (f_hz * 2.0) * (2.0 ** (9.5 / 1200.0))

        saw_l = (2.0 * ((f_l * t + 0.19) % 1.0) - 1.0) + 0.34 * (2.0 * ((f_hi_l * t + 0.43) % 1.0) - 1.0)
        saw_r = (2.0 * ((f_r * t + 0.61) % 1.0) - 1.0) + 0.34 * (2.0 * ((f_hi_r * t + 0.79) % 1.0) - 1.0)
        saw_c = 2.0 * ((f_hz * t + 0.31) % 1.0) - 1.0

        pair_l = (0.46 * saw_l + 0.24 * saw_r + 0.30 * saw_c).astype(np.float32)
        pair_r = (0.24 * saw_l + 0.46 * saw_r + 0.30 * saw_c).astype(np.float32)
        pair_st = np.column_stack((pair_l, pair_r))

        pair_hp = highpass_filter(pair_st, cutoff_hz=120.0, order=3, sample_rate=SAMPLE_RATE)
        lfo = (0.88 + 0.12 * np.sin(2.0 * np.pi * 0.58 * t)).astype(np.float32)[:, np.newaxis]
        dirty = np.tanh(pair_hp * np.float32(4.2) * lfo + np.float32(0.16)) - np.float32(0.158)
        dirty = soft_clip(dirty, drive=1.55)
        dirty = lowpass_filter(dirty, cutoff_hz=2100.0, order=4, sample_rate=SAMPLE_RATE)
        dirty = highpass_filter(dirty, cutoff_hz=120.0, order=2, sample_rate=SAMPLE_RATE)

        saw_8b[s0:s1] += dirty * (env * np.float32(gain))[:, np.newaxis]
        gate_mask[s0:s1] = np.maximum(gate_mask[s0:s1], env)
        gain_mask[s0:s1] = np.maximum(gain_mask[s0:s1], env * np.float32(gain))

    # Layer synth_agro_reese_bass upper growl core (120–2100 Hz) masked strictly to note spans
    reese_core = synth_agro_reese_bass(
        reese_events,
        total_8b,
        drive=4.4,
        glide_ms=26.0,
        sample_rate=SAMPLE_RATE,
    )
    reese_upper = highpass_filter(reese_core, cutoff_hz=120.0, order=3, sample_rate=SAMPLE_RATE)
    reese_upper = soft_clip(reese_upper * np.float32(1.8), drive=1.5)
    reese_upper = lowpass_filter(reese_upper, cutoff_hz=2100.0, order=4, sample_rate=SAMPLE_RATE)
    reese_upper *= gain_mask[:, np.newaxis]

    mid_raw = (saw_8b * np.float32(0.80) + reese_upper * np.float32(0.36)).astype(np.float32)
    # Second-stage dirty midrange saturation (650-1950 Hz presence bite -> tanh) w/ clean 120-2150 Hz band
    mid_pres = bandpass_filter(mid_raw, low_hz=650.0, high_hz=1950.0, order=2, sample_rate=SAMPLE_RATE)
    mid_raw = np.tanh((mid_raw + mid_pres * np.float32(0.85)) * np.float32(4.2)).astype(np.float32)
    mid_raw = highpass_filter(mid_raw, cutoff_hz=120.0, order=2, sample_rate=SAMPLE_RATE)
    mid_raw = lowpass_filter(mid_raw, cutoff_hz=2150.0, order=4, sample_rate=SAMPLE_RATE)
    mid_raw *= gate_mask[:, np.newaxis]
    mid_peak = float(np.max(np.abs(mid_raw)))
    if mid_peak > 1e-6:
        mid_raw *= np.float32(1.08 / mid_peak)
    mid_8b = stereo_width_sculpt(mid_raw, sub_mono_hz=120.0, mid_width=1.08, high_width=1.16)
    # Re-apply smooth unity gate mask so filter tails never bleed into deliberate empty bass pauses
    mid_8b *= gate_mask[:, np.newaxis]

    return sub_8b.astype(np.float32), mid_8b.astype(np.float32)


def render_dminor_grungy_808_4bar(
    spb: int,
    events: tuple[tuple[int, int, str, Optional[str], float, float, float], ...],
) -> np.ndarray:
    """Render a strictly mono (pan=0.0) 4-bar sunset-style split-band 808 groove in D Minor."""
    buf = make_stereo_buffer(4 * spb)
    for bar_idx, step_16, start_note, slide_note, dur_steps, grit, gain in events:
        s0 = bar_idx * spb + (step_16 * spb) // 16
        dur_s = max(0.10, (dur_steps * spb) / (16.0 * SAMPLE_RATE))
        slide_f = freq_of(slide_note) if slide_note is not None else None
        hit = synth_grungy_808(
            freq_of(start_note),
            duration=dur_s,
            slide_to_freq=slide_f,
            grit=grit,
            sample_rate=SAMPLE_RATE,
        )
        mix_into(buf, hit, s0, gain=gain, pan=0.0)
    return buf


def _chord_freqs(voicings: tuple[tuple[str, tuple[str, ...]], ...], bar_idx: int) -> list[float]:
    """Return Hz frequency list for a 0-based bar index."""
    _, notes = voicings[bar_idx % len(voicings)]
    return [freq_of(n) for n in notes]


def _fit_buffer(buf: np.ndarray, target_len: int) -> np.ndarray:
    """Trim or zero-pad stereo buffer to exact length ``target_len``."""
    st = to_stereo(buf)
    if st.shape[0] == target_len:
        return st.astype(np.float32)
    if st.shape[0] > target_len:
        return st[:target_len].astype(np.float32)
    out = make_stereo_buffer(target_len)
    out[: st.shape[0]] = st
    return out


def _apply_fade_edges(buf: np.ndarray, fade_in_s: float = 0.015, fade_out_s: float = 0.025) -> np.ndarray:
    """Apply click-free cosine fade-in / fade-out edges."""
    out = buf.copy()
    n = out.shape[0]
    fi = min(n // 4, max(0, int(round(fade_in_s * SAMPLE_RATE))))
    fo = min(n // 4, max(0, int(round(fade_out_s * SAMPLE_RATE))))
    if fi >= 2:
        env = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, fi, dtype=np.float32)))
        out[:fi] *= env[:, np.newaxis]
    if fo >= 2:
        env = 0.5 * (1.0 + np.cos(np.linspace(0.0, np.pi, fo, dtype=np.float32)))
        out[-fo:] *= env[:, np.newaxis]
    return out


# Number of bars in the 116 BPM Act I -> Act II layered crossfade bridge (final 8 bars: Bars 25-32)
ACT1_BRIDGE_BARS: int = 8


def apply_act1_to_act2_bridge(  # pylint: disable=too-many-locals
    stems: dict[str, np.ndarray],
    spb: int,
    *,
    bpm: int = 116,
    bridge_bars: int = ACT1_BRIDGE_BARS,
) -> dict[str, np.ndarray]:
    """Staggered 8-bar (Bars 25-32) 116 BPM handoff from Act I into Act II.

    Avoids muddy simultaneous melody+drum crossfades by staggering the switch cleanly:
    - Leaves all bars prior to the final ``bridge_bars`` (Bars 1-24) 100% untouched.
    - **Bars 25-28 (Stage 1 — Melodic/Pad Clearance over Steady Beat):**
      Act I's ``drums_hybrid`` groove stays solid and full-bandwidth underneath while Act I's
      ``lead_hooks`` (OPL bell), ``choir_pads`` (supersaw stabs), and ``strings_cello`` fade and
      low-pass out smoothly into a dotted-delay / reverb tail.
    - **Bars 29-32 (Stage 2 — Act II Melodic/Bass Cues over Act I Groove + Bar 32 Pickup):**
      Act I's final Bar 29 ``D1`` Reese note decays cleanly into Act II's strictly-mono ``<120 Hz``
      ``synth_didgeridoo_drone`` and ``synth_fm_bass`` pocket, while sparse -> full
      ``synth_kalimba_tine`` / ``synth_wood_xylophone`` cues bloom on top of Act I's steady beat.
      On the final half-bar of Bar 32 (steps 8..15), a tight pickup fill cuts over cleanly into
      Act II's ``IDMPolyrhythmEngine`` percussion pocket at Bar 33 Beat 1.
    """
    total_n = stems["drums_hybrid"].shape[0]
    bridge_n = min(total_n, int(bridge_bars) * spb)
    if bridge_n <= 0 or bridge_bars < 4:
        return stems
    bridge_s0 = total_n - bridge_n
    half_bars = min(4, bridge_bars - 1)
    half_n = half_bars * spb
    late_n = bridge_n - half_n
    bar_s = spb / float(SAMPLE_RATE)

    # Target gain 0.94 on Act II previews matches Act II's ACT_ENERGY_GAIN ratio (0.86 / 0.90 = 0.956)
    act2_match_gain = 0.94

    # ------------------------------------------------------------------
    # 1) Drums: KEEP Act I's steady 116 BPM groove solid through Bar 32 beat 2
    #    (NO muddy Act II IDM crossfade), then execute a crisp half-bar pickup fill
    #    on Bar 32 steps 8..15 so Bar 33 cuts cleanly into Act II's IDM pocket.
    # ------------------------------------------------------------------
    drums_bridge = stems["drums_hybrid"][bridge_s0:total_n].copy()
    if late_n > 0:
        # Subtle breathing ease (~0.94) on Bars 29-31 so entering didgeridoo/kalimba sit clearly
        ease_env = np.linspace(1.0, 0.92, late_n, dtype=np.float32)[:, np.newaxis]
        drums_bridge[half_n:] = (drums_bridge[half_n:] * ease_env).astype(np.float32)

    # Crisp half-bar pickup fill on final bar (Bar 32, steps 8..15)
    fill_len = min(bridge_n, spb // 2)
    fill_s0 = bridge_n - fill_len
    if fill_len >= 64:
        # Clean cosine fade-out of regular Act I beat right at beat 3 of Bar 32
        cf_n = min(fill_len // 6, int(round(0.008 * SAMPLE_RATE)))
        if 2 <= cf_n <= fill_s0:
            drums_bridge[fill_s0 - cf_n : fill_s0] *= np.linspace(1.0, 0.0, cf_n, dtype=np.float32)[:, np.newaxis]
        drums_bridge[fill_s0:] = 0.0

        k_pick = synth_kick(duration=0.20, start_freq=148.0, end_freq=46.0, drive=2.0)
        sn_pick = synth_snare_rim(duration=0.17, tone_freq=212.0, rim_freq=920.0, seed=11950)
        rim_desert = synth_room_snare_rim(duration=0.18, seed=12120)
        wood_pick = synth_wood_xylophone(freq_of("D5"), duration=0.16, mallet_hardness=0.66, seed=12111)

        fill_buf = make_stereo_buffer(fill_len)
        # Tight 2-beat pickup (steps 8..15 relative to Bar 32 -> 0..7 relative to fill_s0)
        mix_into(fill_buf, k_pick, 0, gain=0.88, pan=0.0)
        mix_into(fill_buf, sn_pick, (2 * fill_len) // 8, gain=0.72, pan=-0.12)
        mix_into(fill_buf, wood_pick, (3 * fill_len) // 8, gain=0.52, pan=0.22)
        mix_into(fill_buf, sn_pick, (4 * fill_len) // 8, gain=0.82, pan=0.10)
        mix_into(fill_buf, rim_desert, (5 * fill_len) // 8, gain=0.78, pan=-0.14)
        mix_into(fill_buf, rim_desert, (6 * fill_len) // 8, gain=0.90, pan=0.08)
        mix_into(fill_buf, wood_pick, (7 * fill_len) // 8, gain=0.66, pan=-0.18)
        # Tiny 12 ms breath right before Bar 33 Beat 1 so Act II's IDM pocket hits cleanly
        breath_n = min(fill_len // 8, int(round(0.012 * SAMPLE_RATE)))
        if breath_n >= 2:
            fill_buf[-breath_n:] *= np.linspace(1.0, 0.0, breath_n, dtype=np.float32)[:, np.newaxis]
        drums_bridge[fill_s0:] = fill_buf
    stems["drums_hybrid"][bridge_s0:total_n] = drums_bridge

    # ------------------------------------------------------------------
    # 2) Stage 1 (Bars 25-28): Fade & LPF out Act I lead_hooks, choir_pads, strings_cello
    #    smoothly into a dotted-delay / reverb tail; complete silence across Bars 30-32.
    # ------------------------------------------------------------------
    lead_bridge = make_stereo_buffer(bridge_n)
    # Tapered Bars 25-27 + gentle 2-note phrase dissolve on Bar 28 Beat 1-2
    bar_vel_scales = (0.94, 0.74, 0.52, 0.34)
    for idx_h, (b_off, st, n_name, d_st, vel) in enumerate(ACT1_HOOK_4BAR):
        if b_off >= half_bars:
            continue
        if b_off == 3 and st >= 6:
            continue
        s0 = b_off * spb + (st * spb) // 16
        dur_s = max(0.24, (d_st * spb) / (16.0 * SAMPLE_RATE) * 1.15)
        b_hook = synth_opl_fm_bell(
            freq_of(n_name),
            duration=min(0.42, dur_s),
            mod_index=2.5,
            brightness_hz=9200.0 - 1500.0 * b_off,
            vibrato_depth=0.0045,
            velocity=vel * 0.88 * bar_vel_scales[b_off],
            seed=11560 + idx_h,
        )
        mix_into(lead_bridge, b_hook, s0, gain=0.66, pan=-0.12 if idx_h % 2 == 0 else 0.12)

    # Smooth dotted-delay tail + progressive LPF tuck across Bars 25-28
    lead_bridge = effect_dotted_delay(
        lead_bridge, bpm=float(bpm), mix=0.34, feedback=0.44, cutoff_hz=2600.0
    )
    lead_bridge = highpass_filter(lead_bridge, cutoff_hz=240.0, order=2)
    lead_bridge[:half_n] = lowpass_sweep(lead_bridge[:half_n], start_hz=9500.0, end_hz=880.0, order=2)
    if late_n > 0:
        lead_bridge[half_n:] = lowpass_filter(lead_bridge[half_n:], cutoff_hz=880.0, order=2)
    u_full = np.linspace(0.0, 1.0, bridge_n, dtype=np.float32)
    lead_rev_curve = (
        np.float32(0.32) * np.clip(u_full / np.float32(0.55), 0.0, 1.0)
    ).astype(np.float32)
    lead_bridge = stereo_reverb_swell(
        lead_bridge, wet_curve=lead_rev_curve, feedback=0.80, damp=0.48
    )
    # Decay delay/reverb tail smoothly over Bar 29 and zero Bars 30-32 so Act II cues breathe
    if late_n > 0:
        decay_n = min(late_n, int(round(1.25 * spb)))
        if decay_n >= 4:
            tail_env = (0.5 * (1.0 + np.cos(np.linspace(0.0, np.pi, decay_n, dtype=np.float32)))).astype(
                np.float32
            )
            lead_bridge[half_n : half_n + decay_n] *= tail_env[:, np.newaxis]
        lead_bridge[half_n + decay_n :] = 0.0
    stems["lead_hooks"][bridge_s0:total_n] = lead_bridge

    # Choir/Pads (supersaw stabs): LockState LPF + cosine tuck completing over Bars 25-28
    pad_st_a = LockState(
        name="act1_stabs_full",
        track_gains={"choir_pads": 1.0},
        lpf_hz=4200.0,
        reverb_wet=0.02,
    )
    pad_st_b = LockState(
        name="act1_stabs_tucked",
        track_gains={"choir_pads": 0.0},
        lpf_hz=420.0,
        reverb_wet=0.22,
    )
    pad_s1 = bridge_s0 + half_n
    pad_morphed = apply_state_morph(
        {"choir_pads": stems["choir_pads"]},
        pad_st_a,
        pad_st_b,
        bridge_s0,
        pad_s1,
        curve="cosine",
        bus_tracks=("choir_pads",),
        sample_rate=SAMPLE_RATE,
    )
    stems["choir_pads"][bridge_s0:pad_s1] = pad_morphed
    if late_n > 0:
        # Soft short tail bleed into early Bar 29, then dead silent through Bar 32
        stems["choir_pads"][pad_s1:total_n] = 0.0
        p_fade = min(half_n // 4, int(round(0.35 * SAMPLE_RATE)))
        if p_fade >= 4:
            p_env = (0.5 * (1.0 + np.cos(np.linspace(0.0, np.pi, p_fade, dtype=np.float32)))).astype(
                np.float32
            )
            stems["choir_pads"][pad_s1 - p_fade : pad_s1] *= p_env[:, np.newaxis]

    # Cello turnaround (Bar 28): gently warm & fade smoothly into early Bar 29
    cello_seg = stems["strings_cello"][bridge_s0:total_n]
    if float(np.max(np.abs(cello_seg))) > 1e-6:
        cello_soft = lowpass_filter(cello_seg * np.float32(0.76), cutoff_hz=2400.0, order=2)
        cello_soft = stereo_reverb_swell(cello_soft, wet_curve=0.14, feedback=0.70, damp=0.52)
        c_end = min(bridge_n, half_n + spb)
        c_fade = min(c_end, int(round(1.0 * spb)))
        if c_fade >= 4:
            c_env = (0.5 * (1.0 + np.cos(np.linspace(0.0, np.pi, c_fade, dtype=np.float32)))).astype(
                np.float32
            )
            cello_soft[c_end - c_fade : c_end] *= c_env[:, np.newaxis]
        cello_soft[c_end:] = 0.0
        stems["strings_cello"][bridge_s0:total_n] = cello_soft

    # ------------------------------------------------------------------
    # 3) Stage 2 (Bars 29-32): Fade in Act II's didgeridoo drone, FM bass & kalimba cues
    #    cleanly ON TOP of Act I's steady rhythm after Act I's melody/pads have cleared.
    # ------------------------------------------------------------------
    # 3A) Act II didgeridoo drone (strictly mono <120 Hz, rising cleanly across Bars 29-32)
    didge_4b = make_stereo_buffer(4 * spb)
    for b_i in range(4):
        root_hz = freq_of(CORE_BASS_ROOTS[b_i]) * 2.0
        if root_hz > 92.0:
            root_hz *= 0.5
        d_sig = synth_didgeridoo_drone(
            freq=root_hz,
            duration=bar_s + 0.08,
            formant_rate_hz=0.52,
            breath_rate_hz=float(bpm) / 60.0,
            breath_depth=0.32,
            bore_drive=1.65,
            sub_weight=0.62,
            seed=12200 + b_i,
        )
        mix_into(didge_4b, d_sig, b_i * spb, gain=0.84)
    didge_4b = stereo_width_sculpt(didge_4b, sub_mono_hz=120.0, mid_width=0.95, high_width=1.05)

    act2_didge_bridge = make_stereo_buffer(bridge_n)
    if late_n > 0:
        didge_late = _tile_to_length(didge_4b, late_n)
        didge_late = lowpass_sweep(didge_late, start_hz=200.0, end_hz=1650.0, order=3)
        didge_late = stereo_width_sculpt(didge_late, sub_mono_hz=120.0, mid_width=0.95, high_width=1.05)
        act2_didge_bridge[half_n:] = didge_late

    # 3B) Act II synth_fm_bass pocket (HPF >115 Hz, rising cleanly across Bars 29-32)
    act2_start_bar = ACTS[1].start_bar
    fm_4b = make_stereo_buffer(4 * spb)
    fm_steps = (0, 3, 6, 8, 11, 14)
    for b_i in range(4):
        root_midi = note_to_midi(CORE_BASS_ROOTS[b_i]) + 12
        for idx, st in enumerate(fm_steps):
            s0 = b_i * spb + (st * spb) // 16
            note_m = root_midi + (7 if idx in (2, 5) else (12 if idx == 4 else 0))
            note_m = HARMONY_TRACK.snap_to_harmony(note_m, bar=act2_start_bar + b_i)
            fm_sig = synth_fm_bass(
                midi_to_freq(note_m),
                duration=0.22,
                mod_index=2.8,
                cutoff_hz=1900.0,
                sub_mix=0.08,
                velocity=0.86 if idx in (0, 3) else 0.70,
                seed=12300 + b_i * 13 + idx,
            )
            fm_sig = highpass_filter(fm_sig, cutoff_hz=115.0, order=2)
            mix_into(fm_4b, fm_sig, s0, gain=0.64, pan=0.0)
    act2_fm_bridge = make_stereo_buffer(bridge_n)
    if late_n > 0:
        fm_late = _tile_to_length(fm_4b, late_n)
        fm_late = lowpass_sweep(fm_late, start_hz=420.0, end_hz=1900.0, order=2)
        u_l = np.linspace(0.0, 1.0, late_n, dtype=np.float32)
        fm_env = np.power(np.clip((u_l - np.float32(0.15)) / np.float32(0.85), 0.0, 1.0), 1.35).astype(
            np.float32
        )
        act2_fm_bridge[half_n:] = (fm_late * fm_env[:, np.newaxis]).astype(np.float32)

    # Act I dirty Reese stays solid in Bars 25-28, then Bar 29 D1 decays naturally into didgeridoo/FM
    act1_sub_bridge = make_stereo_buffer(bridge_n)
    act1_mid_bridge = make_stereo_buffer(bridge_n)
    act1_sub_bridge[:half_n] = stems["sub_bass"][bridge_s0 : bridge_s0 + half_n]
    act1_mid_bridge[:half_n] = stems["mid_bass"][bridge_s0 : bridge_s0 + half_n]

    if late_n > 0:
        decay_s1 = min(bridge_n, half_n + spb)
        decay_n = decay_s1 - half_n
        last_sub_8b, last_mid_8b = render_act1_dirty_reese_8bar(spb, ((0, 0, "D1", 15.5, 1.00),))
        u_dec = np.linspace(0.0, 1.0, decay_n, dtype=np.float32)
        dec_env = (
            0.5 * (1.0 + np.cos(np.pi * u_dec)) * np.exp(-np.float32(1.45) * u_dec)
        ).astype(np.float32)
        act1_sub_bridge[half_n:decay_s1] = last_sub_8b[:decay_n] * dec_env[:, np.newaxis]
        act1_mid_bridge[half_n:decay_s1] = last_mid_8b[:decay_n] * dec_env[:, np.newaxis]
        act1_mid_bridge[half_n:decay_s1] = lowpass_sweep(
            act1_mid_bridge[half_n:decay_s1], start_hz=2100.0, end_hz=180.0, order=3
        )
        act1_mid_bridge[half_n:decay_s1] = highpass_filter(
            act1_mid_bridge[half_n:decay_s1], cutoff_hz=120.0, order=2
        )

    # Crossfade sub_bass & mid_bass cleanly across Bars 29-32 (leaving Bars 25-28 Act I Reese intact)
    if late_n > 0:
        xf_sub = CrossfadeStemBus(["act1_sub"], ["act2_didge"], curve="cosine", sub_mono_hz=120.0)
        s_st_a, s_st_b = xf_sub.build_lock_states(
            "act1_reese_sub_out",
            "act2_didge_in",
            extra_gains_b={"act2_didge": act2_match_gain},
        )
        bridged_sub_late = xf_sub.crossfade_stems(
            {"act1_sub": act1_sub_bridge[half_n:], "act2_didge": act2_didge_bridge[half_n:]},
            0,
            late_n,
            state_a=s_st_a,
            state_b=s_st_b,
            enforce_mono_sub=True,
        )
        act1_sub_bridge[half_n:] = stereo_width_sculpt(
            bridged_sub_late, sub_mono_hz=120.0, mid_width=0.95, high_width=1.05
        )

        xf_mid = CrossfadeStemBus(["act1_mid"], ["act2_fm"], curve="cosine", sub_mono_hz=120.0)
        m_st_a, m_st_b = xf_mid.build_lock_states(
            "act1_reese_mid_out",
            "act2_fm_in",
            extra_gains_b={"act2_fm": act2_match_gain},
        )
        act1_mid_bridge[half_n:] = xf_mid.crossfade_stems(
            {"act1_mid": act1_mid_bridge[half_n:], "act2_fm": act2_fm_bridge[half_n:]},
            0,
            late_n,
            state_a=m_st_a,
            state_b=m_st_b,
            enforce_mono_sub=True,
        )
    stems["sub_bass"][bridge_s0:total_n] = stereo_width_sculpt(
        act1_sub_bridge, sub_mono_hz=120.0, mid_width=0.95, high_width=1.05
    )
    stems["mid_bass"][bridge_s0:total_n] = act1_mid_bridge

    # 3C) Act II sparse -> full kalimba/xylophone cues (keys_plucks):
    #     Bars 25-26 stay open while Act I melody/pads clear; sparse kalimba cues enter softly on
    #     Bars 27-28 and bloom into full Act II kalimba/xylophone motif across Bars 29-32.
    kalimba_sparse_4b = make_stereo_buffer(4 * spb)
    for idx_m, (b_off, st, n_name, d_st, vel) in enumerate(MERIDIAN_MOTIF_EVENTS):
        if b_off >= 2 and idx_m % 2 == 1:
            s0 = b_off * spb + (st * spb) // 16
            k_sig = synth_kalimba_tine(
                freq_of(n_name) * 0.5,
                duration=min(0.75, (d_st * spb) / (16.0 * SAMPLE_RATE) * 1.25),
                velocity=vel * 0.78,
                brightness=0.52,
                seed=12400 + b_off * 19 + st,
            )
            mix_into(kalimba_sparse_4b, k_sig, s0, gain=0.52, pan=-0.24 if st < 8 else 0.24)

    kalimba_full_4b = make_stereo_buffer(4 * spb)
    for b_off, st, n_name, d_st, vel in MERIDIAN_MOTIF_EVENTS:
        s0 = b_off * spb + (st * spb) // 16
        k_sig = synth_kalimba_tine(
            freq_of(n_name) * 0.5,
            duration=min(0.85, (d_st * spb) / (16.0 * SAMPLE_RATE) * 1.35),
            velocity=vel,
            brightness=0.58,
            seed=12400 + b_off * 19 + st,
        )
        mix_into(kalimba_full_4b, k_sig, s0, gain=0.72, pan=-0.24 if st < 8 else 0.24)
    for b_i in range(4):
        _, c_notes = CORE_CHORD_VOICINGS[b_i]
        for st in (2, 7, 13):
            s0 = b_i * spb + (st * spb) // 16
            x_sig = synth_wood_xylophone(
                freq_of(c_notes[(b_i + st) % len(c_notes)]) * 2.0,
                duration=0.18,
                velocity=0.64,
                seed=12460 + b_i * 7 + st,
            )
            mix_into(kalimba_full_4b, x_sig, s0, gain=0.44, pan=0.32 if st == 2 else -0.28)

    if bridge_bars >= 8:
        act2_keys_raw = np.concatenate((kalimba_sparse_4b, kalimba_full_4b), axis=0)[:bridge_n]
    else:
        act2_keys_raw = _tile_to_length(kalimba_full_4b, bridge_n)
    act2_keys_preview = effect_dotted_delay(
        act2_keys_raw, bpm=float(bpm), mix=0.26, feedback=0.38, cutoff_hz=2600.0
    )
    act2_keys_preview = lowpass_sweep(act2_keys_preview, start_hz=1500.0, end_hz=11500.0, order=2)
    keys_bloom = np.zeros(bridge_n, dtype=np.float32)
    cue_s0 = min(bridge_n, 2 * spb)
    if bridge_n > cue_s0:
        u_k = np.linspace(0.0, 1.0, bridge_n - cue_s0, dtype=np.float32)
        keys_bloom[cue_s0:] = (np.float32(0.32) + np.float32(0.68) * np.power(u_k, 0.85)) * np.float32(
            act2_match_gain
        )
    # Keep tiny residual tail from Act I keys fading cleanly over Bar 25 only
    act1_keys_tail = stems["keys_plucks"][bridge_s0:total_n].copy()
    k_fade_n = min(bridge_n, spb)
    if k_fade_n >= 4:
        act1_keys_tail[:k_fade_n] *= (
            0.5 * (1.0 + np.cos(np.linspace(0.0, np.pi, k_fade_n, dtype=np.float32))) * np.float32(0.35)
        )[:, np.newaxis]
    act1_keys_tail[k_fade_n:] = 0.0
    stems["keys_plucks"][bridge_s0:total_n] = (
        act1_keys_tail + act2_keys_preview * keys_bloom[:, np.newaxis]
    ).astype(np.float32)

    return stems


# ---------------------------------------------------------------------------
# Act I — Meridian Pulse Opening (0:00–1:06, 116 BPM, Medium-High Energy)
# ---------------------------------------------------------------------------


def render_act1_mist_piano() -> dict[str, np.ndarray]:  # pylint: disable=too-many-locals
    """Act I: 116 BPM groove, heavy sustained dirty Reese bass, OPL bell lead & phase-locked chords."""
    act = ACTS[0]
    total_n = act.end_sample - act.start_sample
    spb = samples_per_bar_for_bpm(act.bpm)
    stems = _empty_act_stems(total_n)

    # 1) Punchy 116 BPM rhythmic drum foundation carrying momentum through sustained bass & rests
    k_tight = synth_kick(duration=0.25, start_freq=156.0, end_freq=45.0, drive=2.2)
    k_body = synth_dusty_kick(duration=0.26, start_freq=124.0, end_freq=44.0)
    k_combo = (k_tight * np.float32(0.72) + k_body[: k_tight.shape[0]] * np.float32(0.36)).astype(np.float32)
    sn_crisp = synth_snare_rim(duration=0.19, tone_freq=212.0, rim_freq=910.0, seed=11101)
    hat_c_rr = VelocityRoundRobinVoice(
        synth_hihat(duration=0.052, is_open=False, velocity=0.92, seed=11102),
        layers=4,
        pitch_cents=9.0,
        seed=11102,
    )
    hat_o = synth_hihat(duration=0.18, is_open=True, velocity=0.88, seed=11103)
    shk_rr = VelocityRoundRobinVoice(
        synth_shaker(duration=0.06, velocity=0.82, seed=11104),
        layers=4,
        seed=11104,
    )

    drums_4b = make_stereo_buffer(4 * spb)
    hat_events: list[tuple[int, np.ndarray, float, float]] = []
    for b_i in range(4):
        b0 = b_i * spb
        # Syncopated 3-3-2 / tamborzao kick pocket driving forward across sustained Reese & pauses
        if b_i == 2:
            kick_steps = ((0, 1.00), (3, 0.84), (6, 0.86), (10, 0.94))
        elif b_i % 2 == 1:
            kick_steps = ((0, 1.00), (6, 0.82), (10, 0.94), (14, 0.72))
        else:
            kick_steps = ((0, 1.00), (6, 0.82), (10, 0.94))
        for st_k, g_k in kick_steps:
            mix_into(drums_4b, k_combo, b0 + (st_k * spb) // 16, gain=g_k)

        # Crisp backbeat snare on 2 & 4 + light ghost snare on 15 (bar 4 turnaround)
        mix_into(drums_4b, sn_crisp, b0 + (4 * spb) // 16, gain=0.88, pan=-0.05)
        mix_into(drums_4b, sn_crisp, b0 + (12 * spb) // 16, gain=0.94, pan=0.05)
        if b_i == 3:
            mix_into(drums_4b, sn_crisp, b0 + (15 * spb) // 16, gain=0.58, pan=0.10)

        grid = humanize_grid(list(range(16)), spb, swing=0.54, jitter_ms=1.6, seed=11110 + b_i)
        for st_idx, (off_s, vel) in enumerate(grid):
            if st_idx in (6, 14):
                hat_events.append((b0 + off_s, hat_o, vel * 0.54, 0.22))
            else:
                hat_events.append(
                    (b0 + off_s, hat_c_rr.hit(vel), vel * (0.50 if st_idx % 2 == 0 else 0.34), -0.18 if st_idx % 2 == 0 else 0.18)
                )
            if st_idx % 2 == 1:
                mix_into(drums_4b, shk_rr.hit(vel * 0.65), b0 + off_s, gain=0.26, pan=0.24 if st_idx % 4 == 1 else -0.24)

    drums_4b += render_choke_group(hat_events, 4 * spb, choke_fade_ms=4.0)
    drums_4b = transient_shaper(drums_4b, attack_boost=0.32, sustain_cut=0.20)
    drums_4b = parallel_drum_glue(drums_4b, threshold_db=-17.0, ratio=4.2, wet=0.34)
    drums_full = _tile_to_length(drums_4b, total_n)

    # Bars 1-2 brisk pickup opening cleanly into the Bar 3 heavy dirty Reese drop (Bars 1-8 kept as-is)
    bass_enter = min(total_n, 2 * spb)
    if bass_enter > 0:
        drums_full[:bass_enter] = lowpass_sweep(drums_full[:bass_enter], start_hz=1100.0, end_hz=14000.0, order=2)

    # Bars 9-24 subtle syncopated percussion ghost hits pushing energy forward after Bar 8
    b8_s = min(total_n, 8 * spb)
    b16_s = min(total_n, 16 * spb)
    b20_s = min(total_n, 20 * spb)
    b24_s = min(total_n, 24 * spb)
    wood_ghost = synth_wood_xylophone(freq_of("A5"), duration=0.14, mallet_hardness=0.62, seed=11160)
    ghost_4b = make_stereo_buffer(4 * spb)
    for b_i in range(4):
        b0 = b_i * spb
        mix_into(ghost_4b, sn_crisp, b0 + (7 * spb) // 16, gain=0.24, pan=-0.16)
        mix_into(ghost_4b, wood_ghost, b0 + (11 * spb) // 16, gain=0.26, pan=0.24)
        if b_i % 2 == 1:
            mix_into(ghost_4b, sn_crisp, b0 + (13 * spb) // 16, gain=0.22, pan=0.16)
            mix_into(ghost_4b, wood_ghost, b0 + (3 * spb) // 16, gain=0.22, pan=-0.22)
    ghost_4b = highpass_filter(ghost_4b, cutoff_hz=320.0, order=2)
    if b24_s > b8_s:
        drums_full[b8_s:b24_s] = (
            drums_full[b8_s:b24_s] + _tile_to_length(ghost_4b, b24_s - b8_s)
        ).astype(np.float32)

    # Turnaround Bars 16 & 24: crisp half-bar LPF dip & brief drum cutout w/ pickup to reset tension
    for turn_bar in (15, 23):
        t_mid = turn_bar * spb + spb // 2
        t_end = min(total_n, (turn_bar + 1) * spb)
        t_len = t_end - t_mid
        if t_len >= 64:
            dip_seg = lowpass_sweep(
                drums_full[t_mid:t_end], start_hz=12000.0, end_hz=920.0, order=2
            )
            drop_len = (5 * t_len) // 8
            fade_n = min(drop_len // 4, int(round(0.008 * SAMPLE_RATE)))
            gate = np.ones(t_len, dtype=np.float32)
            gate[:drop_len] = 0.14
            if fade_n >= 2:
                gate[:fade_n] = np.linspace(1.0, 0.14, fade_n, dtype=np.float32)
                gate[drop_len - fade_n : drop_len] = np.linspace(0.14, 1.0, fade_n, dtype=np.float32)
            drums_full[t_mid:t_end] = (dip_seg * gate[:, np.newaxis]).astype(np.float32)
            # Crisp 2-step pickup snap right before Bar 17 / Bar 25 downbeat
            mix_into(drums_full, sn_crisp, t_mid + (6 * t_len) // 8, gain=0.58, pan=-0.08)
            mix_into(drums_full, sn_crisp, t_mid + (7 * t_len) // 8, gain=0.72, pan=0.08)

    # 2) Heavy, sustained, split-band dirty Reese bass (strictly mono <120 Hz sub + 120-2200 Hz
    #    saturated detuned saw growl) with deliberate empty pauses and turnaround dropouts,
    #    phase-aligned to global bar 0 so Bar 3 enters cleanly on Fmaj9 -> Csus4 -> Dm9 -> Bbmaj7.
    sub_8b, mid_8b = render_act1_dirty_reese_8bar(spb, ACT1_DIRTY_BASS_EVENTS_8BAR)
    sub_full = _tile_aligned_from(sub_8b, total_n, bass_enter)
    mid_full = _tile_aligned_from(mid_8b, total_n, bass_enter)

    # 3) Expressive synth lead evolving in 8-bar chapters:
    #    - Bars 1-8 & 9-16: ACT1_HOOK_4BAR (Bars 1-8 kept 100% as-is)
    #    - Bars 17-20: ACT1_HOOK_B_4BAR (B-section variation inside D Natural Minor)
    #    - Bars 21-24: ACT1_HOOK_B_4BAR + 4-bar upper-octave pulse lift shimmer
    def _render_act1_lead_4b(
        hook_events: tuple[tuple[int, int, str, float, float], ...],
        *,
        seed_base: int,
        octave_lift: bool = False,
    ) -> np.ndarray:
        buf = make_stereo_buffer(4 * spb)
        for idx_h, (b_off, st, n_name, d_st, vel) in enumerate(hook_events):
            s0 = b_off * spb + (st * spb) // 16
            dur_s = max(0.24, (d_st * spb) / (16.0 * SAMPLE_RATE) * 1.15)
            f_n = freq_of(n_name)
            b_hook = synth_opl_fm_bell(
                f_n,
                duration=min(0.42, dur_s),
                mod_index=2.6,
                brightness_hz=9200.0,
                vibrato_depth=0.0045,
                velocity=vel * 0.90,
                seed=seed_base + idx_h,
            )
            mix_into(buf, b_hook, s0, gain=0.68, pan=-0.12 if idx_h % 2 == 0 else 0.12)
            if octave_lift and vel >= 0.90:
                p_oct = synth_pulse_duty_lead(
                    f_n * 2.0,
                    duration=min(0.36, dur_s * 0.90),
                    duty=0.125,
                    duty_end=0.25,
                    vibrato_depth=0.0045,
                    brightness_hz=7600.0,
                    velocity=vel * 0.68,
                    seed=seed_base + 200 + idx_h,
                )
                p_oct = highpass_filter(p_oct, cutoff_hz=720.0, order=2)
                mix_into(buf, p_oct, s0, gain=0.20, pan=0.18 if idx_h % 2 == 0 else -0.18)
        buf = effect_dotted_delay(buf, bpm=float(act.bpm), mix=0.22, feedback=0.30, cutoff_hz=3200.0)
        return highpass_filter(buf, cutoff_hz=240.0, order=2)

    bell_4b = _render_act1_lead_4b(ACT1_HOOK_4BAR, seed_base=11560, octave_lift=False)
    bell_b_4b = _render_act1_lead_4b(ACT1_HOOK_B_4BAR, seed_base=11640, octave_lift=False)
    bell_b_lift_4b = _render_act1_lead_4b(ACT1_HOOK_B_4BAR, seed_base=11640, octave_lift=True)

    lead_full = _tile_to_length(bell_4b, total_n)
    if b20_s > b16_s:
        lead_full[b16_s:b20_s] = _tile_to_length(bell_b_4b, b20_s - b16_s)
    if b24_s > b20_s:
        lead_full[b20_s:b24_s] = _tile_to_length(bell_b_lift_4b, b24_s - b20_s)
    if bass_enter > 0:
        lead_full[:bass_enter] = lowpass_sweep(lead_full[:bass_enter], start_hz=2400.0, end_hz=12500.0, order=2)

    # Sparse airy kalimba ghost shimmer (Bars 3-8) + crisp upper-octave counter-arp entering Bar 9
    pluck_4b = make_stereo_buffer(4 * spb)
    for b_i, n_name, pan_p in ((1, "A4", -0.28), (2, "G4", 0.28)):
        k_sh = synth_kalimba_tine(freq_of(n_name), duration=0.42, velocity=0.62, brightness=0.45, seed=11600 + b_i)
        mix_into(pluck_4b, k_sh, b_i * spb + (14 * spb) // 16, gain=0.26, pan=pan_p)
    pluck_4b = highpass_filter(pluck_4b, cutoff_hz=240.0, order=2)
    keys_full = _tile_aligned_from(pluck_4b, total_n, bass_enter)

    # Crisp high-octave counter-arp layered across Bars 9-24 (>520 Hz so dirty Reese stays clear)
    arp_4b = make_stereo_buffer(4 * spb)
    for idx_a, (b_off, st, n_name, d_st, vel) in enumerate(ACT1_COUNTER_ARP_4BAR):
        s0 = b_off * spb + (st * spb) // 16
        dur_s = max(0.16, (d_st * spb) / (16.0 * SAMPLE_RATE))
        a_sig = synth_opl_fm_bell(
            freq_of(n_name),
            duration=min(0.28, dur_s),
            mod_index=3.0,
            brightness_hz=10400.0,
            velocity=vel * 0.78,
            seed=11680 + idx_a,
        )
        mix_into(arp_4b, a_sig, s0, gain=0.36, pan=-0.30 if idx_a % 2 == 0 else 0.30)
    arp_4b = effect_dotted_delay(arp_4b, bpm=float(act.bpm), mix=0.24, feedback=0.32, cutoff_hz=3600.0)
    arp_4b = highpass_filter(arp_4b, cutoff_hz=520.0, order=2)
    if b24_s > b8_s:
        arp_seg = _tile_to_length(arp_4b, b24_s - b8_s)
        # Gentle 1-bar entry swell on Bar 9 so the counter-arp blooms naturally
        ent_n = min(arp_seg.shape[0], spb)
        if ent_n >= 4:
            arp_seg[:ent_n] *= np.linspace(0.35, 1.0, ent_n, dtype=np.float32)[:, np.newaxis]
        keys_full[b8_s:b24_s] = (keys_full[b8_s:b24_s] + arp_seg).astype(np.float32)

    # 4) Backing chords (choir_pads): synth_supersaw_pad stabs on steps (0, 10), softer/wider w/ HPF >200 Hz & mid-carve
    def _render_act1_stabs_4b(peak_hz: float, end_hz: float) -> np.ndarray:
        buf = make_stereo_buffer(4 * spb)
        for b_i in range(4):
            for st, d_beats, vel in ((0, 0.95, 0.80), (10, 0.70, 0.72)):
                s0 = b_i * spb + (st * spb) // 16
                dur_s = (d_beats * spb) / (4.0 * SAMPLE_RATE)
                ss = synth_supersaw_pad(
                    _chord_freqs(CORE_CHORD_VOICINGS, b_i),
                    duration=dur_s,
                    detune_cents=18.0,
                    stereo_spread=0.90,
                    start_cutoff_hz=950.0,
                    peak_cutoff_hz=peak_hz,
                    end_cutoff_hz=end_hz,
                    filter_attack_s=0.06,
                    attack_s=0.018,
                    release_s=0.12,
                    sub_mix=0.0,
                    velocity=vel,
                    seed=11400 + b_i * 7 + st,
                )
                mix_into(buf, ss, s0, gain=0.30)
        buf = highpass_filter(buf, cutoff_hz=280.0, order=2)
        mid_b = bandpass_filter(buf, low_hz=850.0, high_hz=1850.0, order=2)
        buf = (buf - mid_b * np.float32(0.32)).astype(np.float32)
        return stereo_width_sculpt(buf, sub_mono_hz=260.0, mid_width=1.32, high_width=1.45)

    stab_4b = _render_act1_stabs_4b(peak_hz=3200.0, end_hz=1200.0)
    stab_bright_4b = _render_act1_stabs_4b(peak_hz=5600.0, end_hz=2200.0)
    stabs_full = _tile_to_length(stab_4b, total_n)
    if bass_enter > 0:
        stabs_full[:bass_enter] = lowpass_sweep(stabs_full[:bass_enter], start_hz=1200.0, end_hz=4200.0, order=2)
    # Bars 9-16: filter-opening swell on supersaw stabs; Bars 17-24: open brighter stabs
    if b16_s > b8_s:
        sw_stabs = _tile_to_length(stab_bright_4b, b16_s - b8_s)
        stabs_full[b8_s:b16_s] = lowpass_sweep(sw_stabs, start_hz=2400.0, end_hz=5800.0, order=2)
    if b24_s > b16_s:
        stabs_full[b16_s:b24_s] = _tile_to_length(stab_bright_4b, b24_s - b16_s)

    # 5) De-cluttered turnaround accents strictly inside Bar 4/8/12... lead & bass dropout rests:
    #    - Cello turnarounds ONLY on Bars 4, 12, 20, 28 (carved >200 Hz, zero choir/bass overlap)
    #    - Vocal choir swells ONLY on Bars 8, 16, 24, 32 (HPF 380 Hz airy C4..D5 band, zero cello overlap)
    cello_full = make_stereo_buffer(total_n)
    for b_turn in (3, 11, 19, 27):
        if b_turn >= act.const_bars:
            continue
        b0 = b_turn * spb
        for idx_c, (st, n_name, prev_n) in enumerate(((8, "G3", None), (12, "A3", "G3"))):
            s0 = b0 + (st * spb) // 16
            c_acc = synth_cello_legato(
                freq_of(n_name),
                duration=0.46,
                bow_pressure=0.66,
                slide_from_freq=freq_of(prev_n) if prev_n else None,
                glide_ms=55.0,
                attack_s=0.07,
                release_s=0.11,
                velocity=0.82,
                seed=11700 + b_turn * 11 + idx_c,
            )
            c_acc = highpass_filter(c_acc, cutoff_hz=210.0, order=2)
            mix_into(cello_full, c_acc, s0, gain=0.52, pan=-0.16)

    for b_sw in (7, 15, 23):
        if b_sw >= act.const_bars:
            continue
        b0 = b_sw * spb + (6 * spb) // 16
        sw_dur = (10.0 * spb) / (16.0 * SAMPLE_RATE)
        sw_pad = synth_vocal_pad_choir(
            [freq_of(n) for n in ("C4", "F4", "G4", "D5")],
            duration=sw_dur,
            vowel="ah",
            end_vowel="oo",
            breathiness=0.02,
            attack_s=0.18,
            release_s=0.20,
            velocity=0.76,
            seed=11800 + b_sw,
        )
        sw_pad = highpass_filter(sw_pad, cutoff_hz=380.0, order=2)
        mix_into(stabs_full, sw_pad, b0, gain=0.44)

    stems["drums_hybrid"] = drums_full
    stems["sub_bass"] = sub_full
    stems["mid_bass"] = mid_full
    stems["keys_plucks"] = keys_full
    stems["strings_cello"] = cello_full
    stems["lead_hooks"] = lead_full
    stems["choir_pads"] = stabs_full

    # 6) Final 8-bar (Bars 25-32) layered 116 BPM CrossfadeStemBus + LockState bridge into Act II
    return apply_act1_to_act2_bridge(stems, spb, bpm=act.bpm, bridge_bars=ACT1_BRIDGE_BARS)


# ---------------------------------------------------------------------------
# Act II — Deep Desert Pulse (1:05–2:15, 116 BPM -> 128 BPM Bridge, Medium-Chill)
# ---------------------------------------------------------------------------


def render_act2_desert_pulse() -> dict[str, np.ndarray]:  # pylint: disable=too-many-locals
    """Act II: 5/8+7/8 IDM polyrhythm, didgeridoo sub, kalimba, xylophone, FM bass & crossfade."""
    act = ACTS[1]
    total_n = act.end_sample - act.start_sample
    const_n = act.ramp_start_sample - act.start_sample
    ramp_n = act.end_sample - act.ramp_start_sample
    spb = samples_per_bar_for_bpm(act.bpm)

    stems = _empty_act_stems(total_n)

    # 1) IDMPolyrhythmEngine (5/8 + 7/8 over 4/4) driving desert kick/rim + wood xylophone
    idm = IDMPolyrhythmEngine(spb, rush_ms=10.0, drag_ms=14.0, ratchet_prob=0.14, seed=12101)
    poly_events = idm.generate_interlocking_pattern(bars=4, mode="groove")
    k_desert = synth_dusty_kick(duration=0.30, start_freq=126.0, end_freq=44.0)
    sn_rim = synth_room_snare_rim(duration=0.22, seed=12120)
    wood_hi_clip = synth_wood_xylophone(freq_of("A5"), duration=0.18, mallet_hardness=0.70, seed=12110)
    wood_lo_clip = synth_wood_xylophone(freq_of("D5"), duration=0.20, mallet_hardness=0.58, seed=12111)
    poly_4b = idm.render_events(
        poly_events,
        bars=4,
        voices={
            "kick": k_desert,
            "snare": sn_rim,
            "rim": wood_lo_clip,
            "tick": wood_hi_clip,
        },
        gain=0.72,
    )

    # Grounding 116 BPM desert pulse drums (dusty kick + room snare rim + shaker)
    shk_rr = VelocityRoundRobinVoice(
        synth_shaker(duration=0.065, velocity=0.95, seed=12125),
        layers=4,
        seed=12125,
    )
    drum_events = [
        StepEvent(0, k_desert, velocity=0.96),
        StepEvent(6, k_desert, velocity=0.70, prob=0.92),
        StepEvent(10, k_desert, velocity=0.84),
        StepEvent(4, sn_rim, velocity=0.78, pan=-0.08),
        StepEvent(12, sn_rim, velocity=0.88, pan=0.08),
        StepEvent(15, sn_rim, velocity=0.44, prob=0.75, condition="2:2", pan=-0.12),
    ] + [
        StepEvent(st, shk_rr, velocity=0.45 if st % 2 == 1 else 0.62, pan=(-0.22 if st % 4 == 0 else 0.22))
        for st in range(0, 16, 2)
    ]
    drums_4b = render_step_sequence(drum_events, spb, bars=4, swing=0.55, jitter_ms=2.2, seed=12130)
    drums_4b = (drums_4b + poly_4b * np.float32(0.55)).astype(np.float32)
    drums_const = _tile_to_length(drums_4b, const_n)

    # 8-bar chapter offsets inside Act II's 30 constant bars (Bars 33-40 = 0..7 kept 100% as-is)
    b8_s = min(const_n, 8 * spb)    # Bar 41
    b16_s = min(const_n, 16 * spb)  # Bar 49
    b24_s = min(const_n, 24 * spb)  # Bar 57
    b28_s = min(const_n, 28 * spb)  # Bar 61

    # Subtle percussion interest in Bars 49-56 & build into Act III:
    # - Local bar 19 (global Bar 52): brief 1-bar filtered drum sweep (14 kHz -> 1.3 kHz -> 14 kHz)
    sw_b0 = 19 * spb
    sw_mid = sw_b0 + spb // 2
    sw_b1 = min(const_n, 20 * spb)
    if sw_b1 > sw_mid > sw_b0:
        drums_const[sw_b0:sw_mid] = lowpass_sweep(
            drums_const[sw_b0:sw_mid], start_hz=14000.0, end_hz=1300.0, order=2
        )
        drums_const[sw_mid:sw_b1] = lowpass_sweep(
            drums_const[sw_mid:sw_b1], start_hz=1300.0, end_hz=14000.0, order=2
        )

    # - Bars 61-62 (local bars 28-29): gentle rising 16th wood/shaker momentum into Act III ramp
    if const_n > b28_s:
        build_n = const_n - b28_s
        build_perc = make_stereo_buffer(build_n)
        for b_off in range(2):
            b0 = b_off * spb
            for st in range(16):
                s0 = b0 + (st * spb) // 16
                if s0 < build_n:
                    mix_into(
                        build_perc,
                        shk_rr.hit(0.65 + 0.15 * b_off),
                        s0,
                        gain=0.22 + 0.10 * b_off,
                        pan=-0.24 if st % 2 == 0 else 0.24,
                    )
                    if st in (11, 14, 15) and b_off == 1:
                        mix_into(build_perc, wood_hi_clip, s0, gain=0.34, pan=0.18 if st == 14 else -0.18)
        build_perc *= np.linspace(0.45, 1.0, build_n, dtype=np.float32)[:, np.newaxis]
        drums_const[b28_s:const_n] = (drums_const[b28_s:const_n] + build_perc).astype(np.float32)

    # 2) Didgeridoo drone strictly mono < 120 Hz sub anchor
    didge_4b = make_stereo_buffer(4 * spb)
    bar_s = spb / float(SAMPLE_RATE)
    for b_i in range(4):
        root_hz = freq_of(CORE_BASS_ROOTS[b_i]) * 2.0  # D2=73.42, Bb1=58.27, F1*2=87.31, C2=65.41
        if root_hz > 92.0:
            root_hz *= 0.5
        d_sig = synth_didgeridoo_drone(
            freq=root_hz,
            duration=bar_s + 0.08,
            formant_rate_hz=0.52,
            breath_rate_hz=116.0 / 60.0,
            breath_depth=0.32,
            bore_drive=1.65,
            sub_weight=0.62,
            seed=12200 + b_i,
        )
        mix_into(didge_4b, d_sig, b_i * spb, gain=0.84)
    # Keep < 120 Hz strictly mono
    didge_4b = stereo_width_sculpt(didge_4b, sub_mono_hz=120.0, mid_width=0.95, high_width=1.05)
    stems["sub_bass"][:const_n] = _tile_to_length(didge_4b, const_n)

    # 3) Punchy synth_fm_bass desert pocket
    fm_4b = make_stereo_buffer(4 * spb)
    fm_steps = (0, 3, 6, 8, 11, 14)
    for b_i in range(4):
        root_midi = note_to_midi(CORE_BASS_ROOTS[b_i]) + 12
        for idx, st in enumerate(fm_steps):
            s0 = b_i * spb + (st * spb) // 16
            note_m = root_midi + (7 if idx in (2, 5) else (12 if idx == 4 else 0))
            note_m = HARMONY_TRACK.snap_to_harmony(note_m, bar=act.start_bar + b_i)
            fm_sig = synth_fm_bass(
                midi_to_freq(note_m),
                duration=0.22,
                mod_index=2.8,
                cutoff_hz=1900.0,
                sub_mix=0.08,  # Let didgeridoo own < 120 Hz sub
                velocity=0.86 if idx in (0, 3) else 0.70,
                seed=12300 + b_i * 13 + idx,
            )
            fm_sig = highpass_filter(fm_sig, cutoff_hz=115.0, order=2)
            mix_into(fm_4b, fm_sig, s0, gain=0.64, pan=0.0)
    fm_const = _tile_to_length(fm_4b, const_n)

    # 2 isolated beat gates/cutouts (sparingly used) so the groove breathes & snaps back hard:
    # - Gate 1: local bar 15 (global Bar 48), final 1/2 bar (steps 8..15) before Bar 49 B-section
    # - Gate 2: local bar 23 (global Bar 56), final 1/4 bar (steps 12..15) before Bar 57 return
    gate_fade = int(round(0.005 * SAMPLE_RATE))
    for g_bar, g_start_step, add_rim_pickup in ((15, 8, True), (23, 12, False)):
        g0 = g_bar * spb + (g_start_step * spb) // 16
        g1 = min(const_n, (g_bar + 1) * spb)
        if g1 - g0 > 2 * gate_fade + 16:
            for target_buf in (drums_const, fm_const):
                if g0 >= gate_fade:
                    target_buf[g0 - gate_fade : g0] *= np.linspace(1.0, 0.0, gate_fade, dtype=np.float32)[:, np.newaxis]
                target_buf[g0:g1] = 0.0
                if g1 + gate_fade <= const_n:
                    target_buf[g1 : g1 + gate_fade] *= np.linspace(0.0, 1.0, gate_fade, dtype=np.float32)[:, np.newaxis]
            if add_rim_pickup:
                mix_into(drums_const, sn_rim, g_bar * spb + (15 * spb) // 16, gain=0.64, pan=0.08)

    stems["drums_hybrid"][:const_n] = drums_const
    stems["mid_bass"][:const_n] = fm_const

    # 4) Kalimba tine + wood xylophone weaving Meridian motif (Bars 33-40 untouched, evolving Bar 41+)
    kalimba_4b = make_stereo_buffer(4 * spb)
    for b_off, st, n_name, d_st, vel in MERIDIAN_MOTIF_EVENTS:
        s0 = b_off * spb + (st * spb) // 16
        k_sig = synth_kalimba_tine(
            freq_of(n_name) * 0.5,  # Warm D4-A4 register
            duration=min(0.85, (d_st * spb) / (16.0 * SAMPLE_RATE) * 1.35),
            velocity=vel,
            brightness=0.58,
            seed=12400 + b_off * 19 + st,
        )
        mix_into(kalimba_4b, k_sig, s0, gain=0.72, pan=-0.24 if st < 8 else 0.24)
    # Subtle xylophone sparkles answering rests
    for b_i in range(4):
        _, c_notes = CORE_CHORD_VOICINGS[b_i]
        for st in (2, 7, 13):
            s0 = b_i * spb + (st * spb) // 16
            x_sig = synth_wood_xylophone(
                freq_of(c_notes[(b_i + st) % len(c_notes)]) * 2.0,
                duration=0.18,
                velocity=0.64,
                seed=12460 + b_i * 7 + st,
            )
            mix_into(kalimba_4b, x_sig, s0, gain=0.44, pan=0.32 if st == 2 else -0.28)
    kalimba_4b = effect_dotted_delay(kalimba_4b, bpm=float(act.bpm), mix=0.26, feedback=0.38, cutoff_hz=2600.0)

    # Bars 49-56 B-section motif variation: octave-shifted kalimba + warm felt upright piano dyads
    kalimba_b_4b = make_stereo_buffer(4 * spb)
    for idx_b, (b_off, st, n_name, d_st, vel) in enumerate(ACT2_KALIMBA_B_4BAR):
        s0 = b_off * spb + (st * spb) // 16
        # Alternate bright D5-B5 call notes with warm lower-register answers
        f_k = freq_of(n_name) if (idx_b % 2 == 0) else freq_of(n_name) * 0.5
        k_sig = synth_kalimba_tine(
            f_k,
            duration=min(0.88, (d_st * spb) / (16.0 * SAMPLE_RATE) * 1.35),
            velocity=vel,
            brightness=0.64 if idx_b % 2 == 0 else 0.52,
            seed=12480 + b_off * 23 + st,
        )
        mix_into(kalimba_b_4b, k_sig, s0, gain=0.70, pan=-0.26 if st < 8 else 0.26)
    for b_i in range(4):
        _, c_notes = CORE_CHORD_VOICINGS[b_i]
        # Warm felt upright piano harmonic accents on open beats (0 and 10)
        for st, vel_p in ((0, 0.72), (10, 0.64)):
            s0 = b_i * spb + (st * spb) // 16
            for n_i, n_name in enumerate(c_notes[1:4]):
                p_sig = synth_upright_piano(
                    freq_of(n_name) * 2.0,
                    duration=0.65,
                    velocity=vel_p,
                    felt_softness=0.68,
                    warmth=0.78,
                    seed=12520 + b_i * 17 + st + n_i,
                )
                mix_into(kalimba_b_4b, p_sig, s0, gain=0.22, pan=-0.18 + 0.18 * n_i)
        for st in (2, 7, 13):
            s0 = b_i * spb + (st * spb) // 16
            x_sig = synth_wood_xylophone(
                freq_of(c_notes[(b_i + st) % len(c_notes)]) * 2.0,
                duration=0.18,
                velocity=0.66,
                seed=12460 + b_i * 7 + st,
            )
            mix_into(kalimba_b_4b, x_sig, s0, gain=0.42, pan=0.32 if st == 2 else -0.28)
    kalimba_b_4b = effect_dotted_delay(kalimba_b_4b, bpm=float(act.bpm), mix=0.28, feedback=0.40, cutoff_hz=2800.0)

    keys_const = _tile_to_length(kalimba_4b, const_n)
    if b24_s > b16_s:
        keys_const[b16_s:b24_s] = _tile_to_length(kalimba_b_4b, b24_s - b16_s)
    stems["keys_plucks"][:const_n] = keys_const

    # 4B) Bars 41-62 secondary backup layers (strictly silent during Bars 33-40):
    #     - Warm synth_cello_legato counter-melody in open rests (strings_cello)
    #     - Delicate high synth_kalimba_tine echo pattern in rests (lead_hooks)
    cello_a_4b = make_stereo_buffer(4 * spb)
    for idx_c, (b_off, st, n_name, prev_n, d_st, vel) in enumerate(ACT2_CELLO_COUNTER_4BAR):
        s0 = b_off * spb + (st * spb) // 16
        dur_s = max(0.32, (d_st * spb) / (16.0 * SAMPLE_RATE))
        c_sig = synth_cello_legato(
            freq_of(n_name),
            duration=dur_s,
            bow_pressure=0.52,
            slide_from_freq=freq_of(prev_n) if prev_n else None,
            glide_ms=70.0,
            attack_s=0.12,
            release_s=0.16,
            velocity=vel,
            seed=12540 + idx_c,
        )
        c_sig = highpass_filter(c_sig, cutoff_hz=155.0, order=2)
        mix_into(cello_a_4b, c_sig, s0, gain=0.48, pan=-0.16)

    cello_b_4b = make_stereo_buffer(4 * spb)
    for b_i, (n_a, n_b) in enumerate((("D4", "C4"), ("Bb3", "A3"), ("C4", "E4"), ("D4", "A3"))):
        c1 = synth_cello_legato(
            freq_of(n_a),
            duration=bar_s * 0.52,
            bow_pressure=0.56,
            attack_s=0.14,
            release_s=0.16,
            velocity=0.82,
            seed=12570 + b_i * 2,
        )
        c2 = synth_cello_legato(
            freq_of(n_b),
            duration=bar_s * 0.48,
            bow_pressure=0.56,
            slide_from_freq=freq_of(n_a),
            glide_ms=75.0,
            attack_s=0.10,
            release_s=0.18,
            velocity=0.80,
            seed=12571 + b_i * 2,
        )
        mix_into(cello_b_4b, highpass_filter(c1, cutoff_hz=160.0, order=2), b_i * spb + (2 * spb) // 16, gain=0.50, pan=-0.18)
        mix_into(cello_b_4b, highpass_filter(c2, cutoff_hz=160.0, order=2), b_i * spb + (10 * spb) // 16, gain=0.48, pan=-0.14)

    cello_const = make_stereo_buffer(const_n)
    if b16_s > b8_s:
        cello_const[b8_s:b16_s] = _tile_to_length(cello_a_4b, b16_s - b8_s)
    if const_n > b16_s:
        cello_const[b16_s:const_n] = _tile_to_length(cello_b_4b, const_n - b16_s)
    stems["strings_cello"][:const_n] = cello_const

    echo_4b = make_stereo_buffer(4 * spb)
    for idx_e, (b_off, st, n_name, d_st, vel) in enumerate(ACT2_KALIMBA_ECHO_4BAR):
        s0 = b_off * spb + (st * spb) // 16
        k_hi = synth_kalimba_tine(
            freq_of(n_name),
            duration=min(0.60, (d_st * spb) / (16.0 * SAMPLE_RATE) * 1.25),
            velocity=vel,
            brightness=0.66,
            seed=12590 + idx_e,
        )
        mix_into(echo_4b, k_hi, s0, gain=0.42, pan=0.30 if idx_e % 2 == 0 else -0.30)
    echo_4b = effect_dotted_delay(echo_4b, bpm=float(act.bpm), mix=0.32, feedback=0.42, cutoff_hz=3200.0)
    echo_4b = highpass_filter(echo_4b, cutoff_hz=480.0, order=2)

    lead_const = make_stereo_buffer(const_n)
    if const_n > b8_s:
        lead_const[b8_s:const_n] = _tile_to_length(echo_4b, const_n - b8_s)
        # Slightly lift shimmer momentum across Bars 57-62 leading into Act III
        if const_n > b24_s:
            lead_const[b24_s:const_n] *= np.linspace(1.0, 1.24, const_n - b24_s, dtype=np.float32)[:, np.newaxis]
    stems["lead_hooks"][:const_n] = lead_const

    # Subtle choir breath hover entering at Bar 45 (local bar 12) & swelling smoothly into Act III
    if const_n > 12 * spb:
        ch_4b = make_stereo_buffer(4 * spb)
        for b_i in range(4):
            pad = synth_vocal_pad_choir(
                _chord_freqs(CORE_CHORD_VOICINGS, b_i),
                duration=bar_s + 0.2,
                vowel="oh",
                end_vowel="ah",
                velocity=0.64,
                seed=12500 + b_i,
            )
            mix_into(ch_4b, pad, b_i * spb, gain=0.36)
        choir_seg = _tile_to_length(ch_4b, const_n - 12 * spb)
        # Gentle momentum swell across Bars 57-62 into the Act III reverse-swell bridge
        sw_start = max(0, b24_s - 12 * spb)
        if choir_seg.shape[0] > sw_start:
            choir_seg[sw_start:] *= np.linspace(1.0, 1.38, choir_seg.shape[0] - sw_start, dtype=np.float32)[
                :, np.newaxis
            ]
        stems["choir_pads"][12 * spb : const_n] = choir_seg

    # 5) 4-Bar Transition: TempoBridgeRamp 116 -> 128 + CrossfadeStemBus + LockState HPF sweep + effect_reverse_swell
    ramp = TempoBridgeRamp(act.ramp_start_bpm, act.ramp_end_bpm, act.ramp_bars, curve="cosine")
    # Palette A: desert IDM drums; Palette B: 4-on-the-floor house kick + snare lift
    desert_ramp = ramp.render_events(drum_events, steps_per_bar=16, swing=0.53, seed=12601)
    house_kick = synth_kick(duration=0.28, start_freq=156.0, end_freq=46.0, drive=2.3)
    house_clap = synth_snare_rim(duration=0.18, tone_freq=220.0, rim_freq=920.0, seed=12610)
    house_events = [
        StepEvent(0, house_kick, velocity=1.0),
        StepEvent(4, house_kick, velocity=0.96),
        StepEvent(4, house_clap, velocity=0.78),
        StepEvent(8, house_kick, velocity=0.98),
        StepEvent(12, house_kick, velocity=0.96),
        StepEvent(12, house_clap, velocity=0.84),
    ]
    house_ramp = ramp.render_events(house_events, steps_per_bar=16, seed=12620)

    xfade = CrossfadeStemBus(["desert"], ["house"], curve="cosine", sub_mono_hz=120.0)
    st_a, st_b = xfade.build_lock_states(
        "desert_out",
        "house_snap",
        state_a_kwargs={"hpf_hz": 35.0, "reverb_wet": 0.04},
        state_b_kwargs={"hpf_hz": 780.0, "reverb_wet": 0.24},
    )
    bridged_drums = xfade.crossfade_stems(
        {"desert": desert_ramp, "house": house_ramp},
        0,
        ramp.total_samples,
        state_a=st_a,
        state_b=st_b,
    )
    # Final beat crisp snap into 4-on-the-floor clarity
    snap_len = min(bridged_drums.shape[0] // 4, int(0.45 * SAMPLE_RATE))
    if snap_len > 16:
        bridged_drums[-snap_len:] = house_ramp[-snap_len:]

    # 4-bar reverse swell built from a rich chord stab
    stab_src = synth_80s_polysynth(_chord_freqs(CORE_CHORD_VOICINGS, 0), duration=0.85, velocity=0.95)
    rev_swell = effect_reverse_swell(stab_src, duration_samples=ramp_n, curve=2.4, reverb_tail=True)

    stems["drums_hybrid"][const_n:] = _fit_buffer(bridged_drums, ramp_n)
    stems["choir_pads"][const_n:] = _fit_buffer(rev_swell * np.float32(0.74), ramp_n)
    # Fade desert didgeridoo out gently over first half of bridge so HPF tension hits cleanly
    fade_sub = _tile_to_length(didge_4b, ramp_n)
    fade_sub *= np.linspace(0.85, 0.0, ramp_n, dtype=np.float32)[:, np.newaxis]
    stems["sub_bass"][const_n:] = fade_sub

    return stems


# ---------------------------------------------------------------------------
# Act III — Kinetic House / Big Beat Lift (2:15–3:20, 128 BPM, Hard)
# ---------------------------------------------------------------------------


def render_act3_kinetic_house() -> dict[str, np.ndarray]:  # pylint: disable=too-many-locals
    """Act III: supersaw pad, 80s polysynth, transient/parallel glue drums, SidechainPumpMatrix."""
    act = ACTS[2]
    total_n = act.end_sample - act.start_sample
    spb = samples_per_bar_for_bpm(act.bpm)
    bar_s = spb / float(SAMPLE_RATE)
    stems = _empty_act_stems(total_n)

    # 1) Punchy 128 BPM 4-on-the-floor + Big Beat drums w/ transient_shaper & parallel_drum_glue
    k_house = synth_kick(duration=0.28, start_freq=162.0, end_freq=45.0, drive=2.6)
    sn_house = synth_snare_rim(duration=0.20, tone_freq=215.0, rim_freq=900.0, seed=13101)
    hat_c = synth_hihat(duration=0.05, is_open=False, velocity=0.85, seed=13102)
    hat_o = synth_hihat(duration=0.20, is_open=True, velocity=0.90, seed=13103)

    kick_4b = make_stereo_buffer(4 * spb)
    snare_4b = make_stereo_buffer(4 * spb)
    hat_events: list[tuple[int, np.ndarray, float, float]] = []
    for b_i in range(4):
        b0 = b_i * spb
        for beat in range(4):
            mix_into(kick_4b, k_house, b0 + (beat * spb) // 4, gain=1.0)
        mix_into(snare_4b, sn_house, b0 + (4 * spb) // 16, gain=0.92)
        mix_into(snare_4b, sn_house, b0 + (12 * spb) // 16, gain=0.96)
        # Big-beat syncopated ghost snare & pickup kick on bars 2/4
        if b_i % 2 == 1:
            mix_into(snare_4b, sn_house, b0 + (7 * spb) // 16, gain=0.48, pan=-0.12)
            mix_into(kick_4b, k_house, b0 + (14 * spb) // 16, gain=0.72)

        grid = humanize_grid(list(range(16)), spb, swing=0.54, jitter_ms=1.8, seed=13110 + b_i)
        for st_idx, (off_s, vel) in enumerate(grid):
            is_open = st_idx in (2, 6, 10, 14)
            clip = hat_o if is_open else hat_c
            hat_events.append((b0 + off_s, clip, vel * (0.62 if is_open else 0.44), 0.16 if is_open else -0.14))

    hats_4b = render_choke_group(hat_events, 4 * spb, choke_fade_ms=4.5)
    drums_4b = (kick_4b + snare_4b + hats_4b).astype(np.float32)
    drums_4b = transient_shaper(drums_4b, attack_boost=0.38, sustain_cut=0.22)
    drums_4b = parallel_drum_glue(drums_4b, threshold_db=-16.0, ratio=4.5, wet=0.36)

    drums_full = _tile_to_length(drums_4b, total_n)
    kick_trig_full = _tile_to_length(kick_4b, total_n)
    snare_trig_full = _tile_to_length(snare_4b, total_n)

    # Brief 2-beat drum/filter pullback on turnaround Bars 16 & 24 so each 8-bar chapter resets cleanly
    for turn_bar in (15, 23):
        t_mid = turn_bar * spb + spb // 2
        t_end = min(total_n, (turn_bar + 1) * spb)
        t_len = t_end - t_mid
        if t_len >= 64:
            drums_full[t_mid:t_end] = lowpass_sweep(
                drums_full[t_mid:t_end], start_hz=14500.0, end_hz=1100.0, order=2
            )
            # Pull beat-4 kick slightly back and snap a crisp 2-step snare pickup into Bars 17 / 25
            b4_s0 = t_mid + t_len // 2
            drums_full[b4_s0:t_end] *= np.float32(0.45)
            kick_trig_full[b4_s0:t_end] *= np.float32(0.15)
            mix_into(drums_full, sn_house, t_mid + (6 * t_len) // 8, gain=0.66, pan=-0.10)
            mix_into(drums_full, sn_house, t_mid + (7 * t_len) // 8, gain=0.82, pan=0.10)

    # 2) Clean mono < 115 Hz sub_bass + punchy groovy mid_bass
    sub_4b = make_stereo_buffer(4 * spb)
    mid_4b = make_stereo_buffer(4 * spb)
    bass_pattern = ((0, 3.0), (4, 2.5), (7, 1.5), (8, 3.0), (12, 2.5), (15, 1.0))
    for b_i in range(4):
        f_sub = freq_of(CORE_BASS_ROOTS[b_i])
        for st, d_st in bass_pattern:
            s0 = b_i * spb + (st * spb) // 16
            dur_s = (d_st * spb) / (16.0 * SAMPLE_RATE)
            s_sig = synth_sub_bass(f_sub, duration=dur_s, attack_s=0.005, punch_start_hz=f_sub * 1.9, punch_ms=18.0)
            s_sig = lowpass_filter(s_sig, cutoff_hz=112.0, order=4)
            mix_into(sub_4b, s_sig, s0, gain=0.92, pan=0.0)

            f_mid = f_sub * (4.0 if st in (7, 15) else 2.0)
            m_sig = synth_groovy_mid_bass(f_mid, duration=dur_s, cutoff_hz=920.0)
            m_sig = highpass_filter(m_sig, cutoff_hz=120.0, order=2)
            mix_into(mid_4b, m_sig, s0, gain=0.70, pan=0.0)

    sub_full = _tile_to_length(sub_4b, total_n)
    mid_full = _tile_to_length(mid_4b, total_n)

    # 3) Carved, warmer 7-voice synth_supersaw_pad strictly in pure D Minor (no jazzy #11 clashes)
    pad_8b = make_stereo_buffer(8 * spb)
    for b_i in range(8):
        pad = synth_supersaw_pad(
            _chord_freqs(CORE_CHORD_VOICINGS, b_i),
            duration=bar_s + 0.14,
            detune_cents=17.0,
            start_cutoff_hz=580.0,
            peak_cutoff_hz=3100.0,
            end_cutoff_hz=1500.0,
            filter_attack_s=0.40,
            attack_s=0.14,
            release_s=0.24,
            sub_mix=0.0,
            velocity=0.82,
            seed=13300 + b_i,
        )
        mix_into(pad_8b, pad, b_i * spb, gain=0.42)
    # Gentle mid-band pocket carve (~850-2200 Hz) so the Act III lead cuts through cleanly
    mid_dip = bandpass_filter(pad_8b, 850.0, 2200.0, order=2)
    pad_8b = (pad_8b - mid_dip * np.float32(0.34)).astype(np.float32)

    # Sparser off-beat synth_80s_polysynth rhythmic backing accents strictly in D Minor
    stab_steps = ((3, 1.5, 0.78), (10, 1.5, 0.82), (14, 1.25, 0.76))
    for b_i in range(8):
        freqs = [f * 2.0 for f in _chord_freqs(CORE_CHORD_VOICINGS, b_i)[:3]]
        for st, d_st, vel in stab_steps:
            s0 = b_i * spb + (st * spb) // 16
            dur_s = (d_st * spb) / (16.0 * SAMPLE_RATE)
            stab = synth_80s_polysynth(freqs, duration=dur_s, velocity=vel * 0.78)
            stab = lowpass_filter(highpass_filter(stab, cutoff_hz=260.0, order=2), cutoff_hz=2300.0, order=2)
            mix_into(pad_8b, stab, s0, gain=0.26)
    pad_full = _tile_to_length(pad_8b, total_n)

    # 4) Expressive, Modern Diatonic Act III Lead w/ 40-50% Negative Space & 8-Bar B-Section Evolution:
    #    - Bars 1-8 & 17-24: ACT3_LEAD_MELODY_8BAR (cleaned-up diatonic A-section)
    #    - Bars 9-16: ACT3_LEAD_MELODY_B_8BAR (soaring B-section variation + harmonic response stabs)
    #    - Bars 25-32: ACT3_LEAD_MELODY_B_8BAR w/ extra upper-octave lift shimmer & response stabs
    det_up = 2.0 ** (7.0 / 1200.0)
    det_dn = 2.0 ** (-7.0 / 1200.0)

    def _render_act3_lead_and_cello_8b(  # pylint: disable=too-many-locals
        melody_events: tuple[tuple[int, int, str, float, float], ...],
        *,
        seed_base: int,
        octave_gain: float = 0.22,
    ) -> tuple[np.ndarray, np.ndarray]:
        l_buf = make_stereo_buffer(8 * spb)
        c_buf = make_stereo_buffer(8 * spb)
        prev_cello_hz: float | None = None
        for idx_l, (b_off, st, n_name, d_st, vel) in enumerate(melody_events):
            s0 = b_off * spb + (st * spb) // 16
            dur_s = max(0.18, (d_st * spb) / (16.0 * SAMPLE_RATE))
            f_lead = freq_of(n_name)

            # Dual detuned synth_80s_polysynth voices for lush modern electronic lead body
            osc_l = synth_80s_polysynth([f_lead * det_dn, f_lead * 0.5], duration=dur_s, velocity=vel * 0.94)
            osc_r = synth_80s_polysynth([f_lead * det_up, f_lead * 0.5], duration=dur_s, velocity=vel * 0.94)
            dual = make_stereo_buffer(min(osc_l.shape[0], osc_r.shape[0]))
            dual[:, 0] = osc_l[: dual.shape[0], 0] * np.float32(0.76) + osc_r[: dual.shape[0], 1] * np.float32(0.24)
            dual[:, 1] = osc_r[: dual.shape[0], 1] * np.float32(0.76) + osc_l[: dual.shape[0], 0] * np.float32(0.24)
            dual = lowpass_sweep(dual, start_hz=1500.0, end_hz=6400.0, order=2)
            dual = highpass_filter(dual, cutoff_hz=260.0, order=2)
            dual = soft_clip(dual, drive=1.42)
            mix_into(l_buf, dual, s0, gain=0.72)

            # Subtle upper-octave synth_pulse_duty_lead harmonic shimmer tucked behind body
            l_oct = synth_pulse_duty_lead(
                f_lead * 2.0,
                duration=dur_s * 0.92,
                duty=0.25,
                duty_end=0.125,
                vibrato_hz=5.4,
                vibrato_depth=0.0045,
                brightness_hz=7200.0,
                velocity=vel * 0.72,
                seed=seed_base + idx_l,
            )
            l_oct = highpass_filter(l_oct, cutoff_hz=680.0, order=2)
            mix_into(l_buf, l_oct, s0, gain=octave_gain, pan=0.14 if idx_l % 2 == 0 else -0.14)

            # Light cello support ONLY on strong beat-1 downbeat anchors so rests stay spacious
            if st == 0:
                f_cello = f_lead * 0.5
                c_sig = synth_cello_legato(
                    f_cello,
                    duration=dur_s * 1.15,
                    bow_pressure=0.58,
                    slide_from_freq=prev_cello_hz,
                    glide_ms=65.0,
                    attack_s=0.08,
                    release_s=0.16,
                    velocity=vel * 0.80,
                    seed=seed_base + 100 + idx_l,
                )
                mix_into(c_buf, c_sig, s0, gain=0.50, pan=-0.12)
                prev_cello_hz = f_cello

        l_buf = effect_dotted_delay(l_buf, bpm=float(act.bpm), mix=0.30, feedback=0.42, cutoff_hz=3100.0)
        return l_buf, c_buf

    lead_a_8b, cello_a_8b = _render_act3_lead_and_cello_8b(
        ACT3_LEAD_MELODY_8BAR, seed_base=13400, octave_gain=0.22
    )
    lead_b_8b, cello_b_8b = _render_act3_lead_and_cello_8b(
        ACT3_LEAD_MELODY_B_8BAR, seed_base=13600, octave_gain=0.24
    )
    lead_b_lift_8b, _ = _render_act3_lead_and_cello_8b(
        ACT3_LEAD_MELODY_B_8BAR, seed_base=13600, octave_gain=0.34
    )

    lead_full = _tile_to_length(lead_a_8b, total_n)
    cello_full = _tile_to_length(cello_a_8b, total_n)
    b8_s = min(total_n, 8 * spb)
    b16_s = min(total_n, 16 * spb)
    b24_s = min(total_n, 24 * spb)
    b32_s = min(total_n, 32 * spb)
    if b16_s > b8_s:
        lead_full[b8_s:b16_s] = lead_b_8b[: b16_s - b8_s]
        cello_full[b8_s:b16_s] = cello_b_8b[: b16_s - b8_s]
    if b32_s > b24_s:
        lead_full[b24_s:b32_s] = lead_b_lift_8b[: b32_s - b24_s]
        cello_full[b24_s:b32_s] = cello_b_8b[: b32_s - b24_s]

    # Subtle rhythmic kalimba/upright piano handoff across Bars 1..8 gluing Act II -> Act III
    handoff_4b = make_stereo_buffer(4 * spb)
    for b_i in range(4):
        _, c_notes = CORE_CHORD_VOICINGS[b_i]
        for st in (2, 6, 10, 14):
            s0 = b_i * spb + (st * spb) // 16
            k_sig = synth_kalimba_tine(
                freq_of(c_notes[(b_i + st) % len(c_notes)]) * 2.0,
                duration=0.32,
                velocity=0.62,
                seed=13560 + b_i * 11 + st,
            )
            mix_into(handoff_4b, k_sig, s0, gain=0.36, pan=-0.28 if st in (2, 10) else 0.28)
    handoff_n = min(total_n, 8 * spb)
    if handoff_n > 0:
        handoff_seg = _tile_to_length(handoff_4b, handoff_n)
        handoff_seg *= np.linspace(0.90, 0.0, handoff_n, dtype=np.float32)[:, np.newaxis]
        stems["keys_plucks"][:handoff_n] = handoff_seg

    # Harmonic response stabs strictly in the B-section open Beats 1-2 rests (Bars 9-16 & 25-32)
    resp_stab_8b = make_stereo_buffer(8 * spb)
    for b_off, st, n_pair in (
        (1, 2, ("D5", "F5")),
        (1, 5, ("F5", "A5")),
        (5, 2, ("F5", "A5")),
        (5, 5, ("A5", "C6")),
        (7, 2, ("C5", "G5")),
        (7, 5, ("D5", "A5")),
    ):
        s0 = b_off * spb + (st * spb) // 16
        st_sig = synth_80s_polysynth([freq_of(n) for n in n_pair], duration=0.22, velocity=0.82)
        st_sig = highpass_filter(lowpass_filter(st_sig, cutoff_hz=4200.0, order=2), cutoff_hz=380.0, order=2)
        mix_into(resp_stab_8b, st_sig, s0, gain=0.44, pan=-0.22 if st == 2 else 0.22)
    resp_stab_8b = effect_dotted_delay(resp_stab_8b, bpm=float(act.bpm), mix=0.24, feedback=0.30, cutoff_hz=3200.0)
    if b16_s > b8_s:
        stems["keys_plucks"][b8_s:b16_s] = resp_stab_8b[: b16_s - b8_s]
    if b32_s > b24_s:
        stems["keys_plucks"][b24_s:b32_s] = resp_stab_8b[: b32_s - b24_s]

    # 5) SidechainPumpMatrix pumping sub, mid_bass, carved pads & gently breathing lead/cello
    pump = SidechainPumpMatrix(
        targets=(
            PumpTarget("sub_bass", depth=0.62, release_ms=95.0, band_mode="full"),
            PumpTarget("mid_bass", depth=0.52, release_ms=95.0, band_mode="full"),
            PumpTarget("choir_pads", depth=0.60, release_ms=130.0, band_mode="mid_high", crossover_hz=120.0),
            PumpTarget("lead_hooks", depth=0.20, release_ms=85.0, band_mode="full"),
            PumpTarget("strings_cello", depth=0.24, release_ms=95.0, band_mode="full"),
        ),
        kick_weight=1.0,
        snare_weight=0.45,
    )
    pumped, _ = pump.process_stems(
        {
            "sub_bass": sub_full,
            "mid_bass": mid_full,
            "choir_pads": pad_full,
            "lead_hooks": lead_full,
            "strings_cello": cello_full,
        },
        kick_trigger=kick_trig_full,
        snare_trigger=snare_trig_full,
    )

    # 6) Transition at Act III end (Bars 33-34): bar-end effect_beat_repeat + effect_tape_stop -> silence
    stems["drums_hybrid"] = drums_full
    stems["sub_bass"] = pumped["sub_bass"]
    stems["mid_bass"] = pumped["mid_bass"]
    stems["strings_cello"] = pumped["strings_cello"]
    stems["lead_hooks"] = pumped["lead_hooks"]
    stems["choir_pads"] = pumped["choir_pads"]

    # Bar 33 (index 32): final-half beat repeat stutter on drums, lead, cello & pads
    b33_s0 = 32 * spb
    b33_mid = b33_s0 + spb // 2
    rep_len = spb // 16
    for t_name in ("drums_hybrid", "lead_hooks", "strings_cello", "choir_pads"):
        if b33_mid + rep_len * 8 <= total_n:
            stut = effect_beat_repeat(
                stems[t_name][b33_mid : b33_mid + rep_len],
                repeat_samples=rep_len,
                num_repeats=8,
                filter_rise=True,
            )
            copy_n = min(total_n - b33_mid, stut.shape[0])
            stems[t_name][b33_mid : b33_mid + copy_n] = stut[:copy_n]

    # Bar 34 (index 33): vinyl effect_tape_stop over first 2.5 beats, then clean silence into Act IV
    b34_s0 = 33 * spb
    stop_len = int(round(spb * 0.65))
    if b34_s0 + stop_len <= total_n:
        for t_name in TRACK_NAMES:
            seg = stems[t_name][b34_s0 : b34_s0 + stop_len]
            if float(np.max(np.abs(seg))) > 1e-4:
                stopped = effect_tape_stop(seg, stop_beats=2.4, bpm=float(act.bpm), curve=2.2)
                stems[t_name][b34_s0 : b34_s0 + stop_len] = stopped
            stems[t_name][b34_s0 + stop_len :] = 0.0

    return stems


# ---------------------------------------------------------------------------
# Act IV — Glass Cathedral Breakdown (3:20–4:25, 104 BPM -> 140 BPM, Very Soft)
# ---------------------------------------------------------------------------


def render_act4_glass_cathedral() -> dict[str, np.ndarray]:  # pylint: disable=too-many-locals
    """Act IV: solo nylon guitar, legato cello, choir 'ah' formant/reverb & ProbabilityFillGrid ramp."""
    act = ACTS[3]
    total_n = act.end_sample - act.start_sample
    const_n = act.ramp_start_sample - act.start_sample
    ramp_n = act.end_sample - act.ramp_start_sample
    spb = samples_per_bar_for_bpm(act.bpm)
    bar_s = spb / float(SAMPLE_RATE)
    stems = _empty_act_stems(total_n)

    # 1) Intimate solo synth_nylon_guitar fingerpicking across Dm9 -> Bbmaj7 -> Fmaj9 -> Csus4
    guitar_4b = make_stereo_buffer(4 * spb)
    arp_idx = (0, 2, 3, 4, 2, 3, 1, 2)
    for b_i in range(4):
        _, c_notes = CORE_CHORD_VOICINGS[b_i]
        for idx, t_i in enumerate(arp_idx):
            s0 = b_i * spb + (idx * spb) // 8
            g_sig = synth_nylon_guitar(
                freq_of(c_notes[t_i % len(c_notes)]),
                duration=1.15,
                velocity=0.78 if idx in (0, 4) else 0.64,
                warmth=0.76,
                body_resonance=0.52,
                seed=14100 + b_i * 19 + idx,
            )
            mix_into(guitar_4b, g_sig, s0, gain=0.76, pan=-0.18 + 0.05 * idx)
    guitar_const = _tile_to_length(guitar_4b, const_n)
    stems["keys_plucks"][:const_n] = guitar_const

    # 2) Expressive legato solo cello (entering at Bar 5 of Act IV)
    cello_4b = make_stereo_buffer(4 * spb)
    cello_phrase = (
        (0, "A3", None, 2.25),
        (1, "F3", "A3", 2.25),
        (2, "G3", "F3", 2.25),
        (3, "E3", "G3", 2.25),
    )
    for b_i, note_n, prev_n, dur_s in cello_phrase:
        c_sig = synth_cello_legato(
            freq_of(note_n),
            duration=dur_s,
            bow_pressure=0.54,
            slide_from_freq=freq_of(prev_n) if prev_n else None,
            glide_ms=90.0,
            attack_s=0.22,
            release_s=0.26,
            velocity=0.84,
            seed=14200 + b_i,
        )
        mix_into(cello_4b, c_sig, b_i * spb, gain=0.68, pan=0.14)
    if const_n > 4 * spb:
        stems["strings_cello"][4 * spb : const_n] = _tile_to_length(cello_4b, const_n - 4 * spb)

    # 3) Choir "ah" through formant_filter_morph into lush stereo_reverb_swell
    choir_4b = make_stereo_buffer(4 * spb)
    for b_i in range(4):
        pad = synth_vocal_pad_choir(
            _chord_freqs(CORE_CHORD_VOICINGS, b_i),
            duration=bar_s + 0.30,
            vowel="ah",
            end_vowel="oh",
            breathiness=0.26,
            attack_s=0.38,
            release_s=0.42,
            velocity=0.82,
            seed=14300 + b_i,
        )
        mix_into(choir_4b, pad, b_i * spb, gain=0.62)
    choir_const = _tile_to_length(choir_4b, const_n)
    choir_const = formant_filter_morph(
        choir_const, start_state="oo", end_state="ah", q_factor=4.2, mix=0.55, curve="arch"
    )
    wet_arch = (0.28 + 0.30 * np.sin(np.pi * np.linspace(0.0, 1.0, const_n, dtype=np.float32))).astype(
        np.float32
    )
    choir_const = stereo_reverb_swell(choir_const, wet_curve=wet_arch, feedback=0.84, damp=0.44)
    stems["choir_pads"][:const_n] = choir_const

    # 4) Final 8-bar Transition: ProbabilityFillGrid 1/16 -> 1/32 fill + TempoBridgeRamp 104 -> 140 BPM
    ramp = TempoBridgeRamp(act.ramp_start_bpm, act.ramp_end_bpm, act.ramp_bars, curve="cosine")
    pfg = ProbabilityFillGrid(spb, seed=14501)
    hat_voice = synth_trap_hihat(duration=0.055, seed=14510)
    snare_voice = synth_agro_snare(duration=0.18, tone_hz=230.0, drive=2.6)
    kick_voice = synth_agro_kick(duration=0.24, punch_hz=185.0, tail_hz=48.0, drive=2.8)

    # Combine conditional Euclidean groove + escalating 1/16 -> 1/32 pressure ramp on TempoBridgeRamp
    fill_events = pfg.build_bar_grid(
        hat_pulses=11,
        snare_pulses=5,
        hat_note="hat",
        snare_note="snare",
        ramp_beats=2.0,
        fill_condition="fill",
    )
    fill_events.extend(
        [
            StepEvent(0, "kick", velocity=0.88),
            StepEvent(8, "kick", velocity=0.82, condition="2:2"),
        ]
    )

    def _fill_dispatch(tag: Any, _dur: float, vel: float) -> np.ndarray:
        if tag == "kick":
            return (kick_voice * np.float32(vel)).astype(np.float32)
        if tag == "snare":
            return (snare_voice * np.float32(vel)).astype(np.float32)
        return (hat_voice * np.float32(vel)).astype(np.float32)

    ramp_drums = ramp.render_events(
        fill_events,
        steps_per_bar=16,
        voice_fn=_fill_dispatch,
        fill_bars=(4, 5, 6, 7),
        seed=14520,
    )
    # Rising velocity swell & subtle HPF build into Act V drop
    swell_env = np.linspace(0.32, 1.0, ramp_drums.shape[0], dtype=np.float32)
    ramp_drums *= swell_env[:, np.newaxis]

    # Swirling choir riser beneath the fill
    choir_ramp = _fit_buffer(_tile_to_length(choir_4b, ramp_n), ramp_n)
    choir_ramp = formant_filter_morph(choir_ramp, start_state="ah", end_state="ee", q_factor=4.4, mix=0.68)
    stems["drums_hybrid"][const_n:] = _fit_buffer(ramp_drums, ramp_n)
    stems["choir_pads"][const_n:] = choir_ramp * np.linspace(0.75, 0.25, ramp_n, dtype=np.float32)[:, np.newaxis]

    return stems


# ---------------------------------------------------------------------------
# Act V — Abyssal Bass & Phonk Surge (4:25–5:40, 140 BPM -> 172 BPM, Very Hard)
# ---------------------------------------------------------------------------


def render_act5_abyssal_phonk() -> dict[str, np.ndarray]:  # pylint: disable=too-many-locals
    """Act V: ChopBass, Reese w/ 180ms cutouts, CallResponse wobble vs vocal/cowbell & perc ramp."""
    act = ACTS[4]
    total_n = act.end_sample - act.start_sample
    const_n = act.ramp_start_sample - act.start_sample
    ramp_n = act.end_sample - act.ramp_start_sample
    spb = samples_per_bar_for_bpm(act.bpm)
    stems = _empty_act_stems(total_n)

    # 1) Aggressive 140 BPM Phonk drums
    k_agro = synth_agro_kick(duration=0.26, punch_hz=198.0, tail_hz=45.0, drive=3.6)
    sn_agro = synth_agro_snare(duration=0.20, tone_hz=225.0, drive=3.2)
    hat_rr = VelocityRoundRobinVoice(
        lambda vel: synth_trap_hihat(duration=0.052, open_hat=(vel > 0.92), seed=15101),
        layers=4,
        seed=15101,
    )
    phonk_drum_ev = [
        StepEvent(0, k_agro, velocity=1.0),
        StepEvent(3, k_agro, velocity=0.78, condition="2:2"),
        StepEvent(6, k_agro, velocity=0.86),
        StepEvent(10, k_agro, velocity=0.94),
        StepEvent(4, sn_agro, velocity=0.92),
        StepEvent(12, sn_agro, velocity=0.98),
        StepEvent(15, sn_agro, velocity=0.64, ratchet=2, condition="4:4"),
    ] + [
        StepEvent(st, hat_rr, velocity=0.95 if st in (2, 10) else 0.62, ratchet=(2 if st == 14 else 1), condition=("2:2" if st == 14 else None), pan=(-0.18 if st % 2 == 0 else 0.18))
        for st in range(16)
    ]
    drums_4b = render_step_sequence(phonk_drum_ev, spb, bars=4, swing=0.52, jitter_ms=1.2, seed=15110)
    drums_4b = transient_shaper(drums_4b, attack_boost=0.40, sustain_cut=0.26)
    drums_4b = parallel_drum_glue(drums_4b, threshold_db=-16.0, ratio=5.0, wet=0.38)
    drums_const = _tile_to_length(drums_4b, const_n)

    # Bars 9-36 (local 8..35): crisp high-passed (>5.5 kHz) double-time hi-hat & transient lift
    # layered cleanly above the sub & mid-bass (Bars 1-8 kept 100% as-is)
    a5_b8 = min(const_n, 8 * spb)
    a5_b16 = min(const_n, 16 * spb)
    a5_b24 = min(const_n, 24 * spb)
    a5_b32 = min(const_n, 32 * spb)
    hat_lift_4b = make_stereo_buffer(4 * spb)
    hat_dt = synth_trap_hihat(duration=0.038, pitch_scale=1.18, open_hat=False, seed=15155)
    hat_open_hi = synth_trap_hihat(duration=0.11, pitch_scale=1.12, open_hat=True, seed=15156)
    for b_i in range(4):
        b0 = b_i * spb
        # Double-time 32nd-note hat bursts on off-beat energy pockets (steps 6..7 & 14..15)
        for st_base in (6, 14) if b_i % 2 == 1 else (14,):
            for sub_i in range(4):
                s0 = b0 + (st_base * spb) // 16 + (sub_i * spb) // 32
                mix_into(hat_lift_4b, hat_dt, s0, gain=0.28 + 0.04 * sub_i, pan=-0.26 if sub_i % 2 == 0 else 0.26)
        # Subtle crisp open-hat shimmer accent on step 10 (beat 3-and)
        mix_into(hat_lift_4b, hat_open_hi, b0 + (10 * spb) // 16, gain=0.22, pan=0.24 if b_i % 2 == 0 else -0.24)
    hat_lift_4b = highpass_filter(hat_lift_4b, cutoff_hz=5600.0, order=2)
    if const_n > a5_b8:
        drums_const[a5_b8:const_n] = (
            drums_const[a5_b8:const_n] + _tile_to_length(hat_lift_4b, const_n - a5_b8)
        ).astype(np.float32)
    stems["drums_hybrid"][:const_n] = drums_const

    # 2) ChopBassSequencer (strict mono < 115 Hz sub + choppy mid stabs)
    chop_seq = ChopBassSequencer(spb, default_gate_gap_ms=26.0, sub_cutoff_hz=115.0, base_drive=3.0, seed=15201)
    chop_notes: list[ChopBassNote] = []
    for b_i in range(4):
        root_n = PHRYGIAN_BASS_ROOTS[b_i]
        chop_notes.extend(
            [
                ChopBassNote(b_i * 16 + 0, root_n, duration_steps=2.5, velocity=1.0),
                ChopBassNote(b_i * 16 + 6, root_n, duration_steps=2.0, velocity=0.90, drive_end=4.2),
                ChopBassNote(b_i * 16 + 10, root_n, duration_steps=2.5, velocity=0.95, pitch_snarl_st=-2.0),
                ChopBassNote(b_i * 16 + 14, root_n, duration_steps=1.5, velocity=0.84),
            ]
        )
    chop_sub_4b = chop_seq.render(chop_notes, bars=4, mode="sub")
    chop_mid_4b = chop_seq.render(chop_notes, bars=4, mode="mid")
    chop_sub_const = _tile_to_length(to_stereo(chop_sub_4b), const_n)

    # 3) Continuous synth_agro_reese_bass with razor-sharp 180 ms pre-impact cutouts
    cutout_len = int(round(0.180 * SAMPLE_RATE))  # Exact 180 ms = 7938 samples
    reese_events: list[tuple[int, int, float]] = []
    reese_cutouts: list[tuple[int, int]] = []
    for b_i in range(4):
        b0 = b_i * spb
        f_root = freq_of(PHRYGIAN_BASS_ROOTS[b_i])
        reese_events.append((b0, b0 + spb, f_root))
        # Pre-impact 180 ms cutout before bar 2 & bar 4 downbeats
        if b_i in (1, 3):
            c0 = max(0, b0 - cutout_len)
            reese_cutouts.append((c0, b0))
    reese_4b = synth_agro_reese_bass(
        reese_events, total_samples=4 * spb, cutouts_samples=reese_cutouts, drive=4.6, glide_ms=32.0
    )
    # Apply matching 180 ms cutouts to chop_sub and drums before impacts for massive impact feel
    reese_mid_4b = highpass_filter(reese_4b, cutoff_hz=118.0, order=3)

    # 4) CallResponseSequencer: sync_lfo wobble bass (Call) vs baile vocal chop + cowbell (Response)
    lfo_wobble = sync_lfo(
        4 * spb,
        spb,
        rate_schedule=((0.0, "1/8"), (1.0, "1/8T"), (2.0, "1/16"), (3.0, "1/8")),
        shape="sine",
        seed=15301,
    )
    wobble_4b = (
        reese_mid_4b * (0.28 + 0.72 * lfo_wobble)[:, np.newaxis]
        + chop_mid_4b * np.float32(0.55)
    ).astype(np.float32)

    response_4b = make_stereo_buffer(4 * spb)
    # D Phrygian cowbell + vocal chop answering hook
    cowbell_riff = (
        (0, 8, "D5", 0.94),
        (0, 10, "Eb5", 0.86),
        (0, 12, "F5", 0.92),
        (0, 14, "D5", 0.84),
        (1, 8, "Eb5", 0.92),
        (1, 11, "D5", 0.86),
        (1, 14, "A4", 0.88),
        (2, 8, "F5", 0.96),
        (2, 10, "Eb5", 0.88),
        (2, 12, "D5", 0.90),
        (3, 8, "A5", 0.96),
        (3, 11, "G5", 0.88),
        (3, 14, "F5", 0.86),
    )
    vowels = ("ah", "eh", "oh", "ee")
    for idx, (b_i, st, n_name, vel) in enumerate(cowbell_riff):
        s0 = b_i * spb + (st * spb) // 16
        cb = synth_grungy_cowbell_saw(freq_of(n_name), duration=0.22, drive=4.8)
        vc = synth_baile_vocal_chop(
            freq_of(n_name) * 0.5,
            duration=0.20,
            vowel=vowels[idx % len(vowels)],
            pitch_scoop_st=-3.0,
            drive=1.8,
            seed=15400 + idx,
        )
        mix_into(response_4b, cb, s0, gain=0.66 * vel, pan=-0.16 if idx % 2 == 0 else 0.16)
        mix_into(response_4b, vc, s0, gain=0.58 * vel, pan=0.22 if idx % 2 == 0 else -0.22)

    call_resp = CallResponseSequencer(
        spb, call_beats=2.0, rest_after_call_beats=0.0, response_beats=2.0, rest_after_response_beats=0.0
    )
    _, wobble_alt_4b, resp_alt_4b = call_resp.render_alternation(wobble_4b, response_4b, bars=4)

    # Bars 9-16 & 25-32 B-section evolution: chord-locked power-fifth/fourth Reese glides in the
    # dark bass register (D1->A1, Eb1->Bb1, Bb1->F1, A1->D2) + consonant D Phrygian cowbell/vocal
    # response (Bars 1-8 kept 100% as-is)
    reese_b_glide_targets = ("A1", "Bb1", "F1", "D2")
    reese_b_events: list[tuple[int, int, float]] = []
    for b_i in range(4):
        b0 = b_i * spb
        f_root = freq_of(PHRYGIAN_BASS_ROOTS[b_i])
        f_glide = freq_of(reese_b_glide_targets[b_i])
        # Smooth chord-tone 5th/4th growl glide on beat 2 staying solidly below competing vocal mids
        reese_b_events.append((b0, b0 + spb // 4, f_root))
        reese_b_events.append((b0 + spb // 4, b0 + spb // 2, f_glide))
        reese_b_events.append((b0 + spb // 2, b0 + spb, f_root))
    reese_b_4b = synth_agro_reese_bass(
        reese_b_events, total_samples=4 * spb, cutouts_samples=reese_cutouts, drive=4.9, glide_ms=42.0
    )
    reese_b_mid_4b = highpass_filter(reese_b_4b, cutoff_hz=120.0, order=3)
    reese_b_mid_4b = lowpass_filter(reese_b_mid_4b, cutoff_hz=1550.0, order=2)
    lfo_wobble_b = sync_lfo(
        4 * spb,
        spb,
        rate_schedule=((0.0, "1/16"), (1.0, "1/8T"), (2.0, "1/8"), (3.0, "1/16")),
        shape="sine",
        seed=15351,
    )
    wobble_b_4b = (
        reese_b_mid_4b * (0.28 + 0.72 * lfo_wobble_b)[:, np.newaxis]
        + chop_mid_4b * np.float32(0.44)
    ).astype(np.float32)

    response_b_4b = make_stereo_buffer(4 * spb)
    for idx, (b_i, st, n_name, vel) in enumerate(ACT5_COWBELL_B_4BAR):
        s0 = b_i * spb + (st * spb) // 16
        cb = synth_grungy_cowbell_saw(freq_of(n_name), duration=0.20, drive=4.6)
        vc = synth_baile_vocal_chop(
            freq_of(n_name) * 0.5,
            duration=0.19,
            vowel=vowels[(idx + 1) % len(vowels)],
            pitch_scoop_st=-2.0,
            drive=1.65,
            seed=15460 + idx,
        )
        mix_into(response_b_4b, cb, s0, gain=0.64 * vel, pan=-0.18 if idx % 2 == 0 else 0.18)
        mix_into(response_b_4b, vc, s0, gain=0.56 * vel, pan=0.22 if idx % 2 == 0 else -0.22)
    response_b_4b = lowpass_filter(response_b_4b, cutoff_hz=3600.0, order=2)

    _, wobble_b_alt_4b, resp_b_alt_4b = call_resp.render_alternation(wobble_b_4b, response_b_4b, bars=4)

    mid_const = _tile_to_length(wobble_alt_4b, const_n)
    lead_const = _tile_to_length(resp_alt_4b, const_n)
    if a5_b16 > a5_b8:
        mid_const[a5_b8:a5_b16] = _tile_to_length(wobble_b_alt_4b, a5_b16 - a5_b8)
        lead_const[a5_b8:a5_b16] = _tile_to_length(resp_b_alt_4b, a5_b16 - a5_b8)
    if a5_b32 > a5_b24:
        mid_const[a5_b24:a5_b32] = _tile_to_length(wobble_b_alt_4b, a5_b32 - a5_b24)
        lead_const[a5_b24:a5_b32] = _tile_to_length(resp_b_alt_4b, a5_b32 - a5_b24)

    # Apply AccentFlangerDriveMacro across the climactic second half (Bars 17..32 of Act V)
    macro_s0 = min(const_n, 16 * spb)
    macro_s1 = min(const_n, 32 * spb)
    if macro_s1 > macro_s0:
        flanger_macro = AccentFlangerDriveMacro(
            spb,
            rate_schedule=((0.0, "1/8"), (8.0, "1/16")),
            flanger_depth_ms=3.6,
            flanger_mix=0.40,
            drive_start=1.5,
            drive_end=3.0,
            stutter_division="1/16",
            stutter_bars=(7, 15),
            seed=15501,
        )
        lead_const[macro_s0:macro_s1] = flanger_macro.apply(lead_const[macro_s0:macro_s1], wet=0.60)

    # Enforce strict 180 ms pre-impact cutouts on sub_bass as well
    for b_i in range(4, act.const_bars, 8):
        c1 = b_i * spb
        c0 = max(0, c1 - cutout_len)
        chop_sub_const[c0:c1] = 0.0
        mid_const[c0:c1] = 0.0

    stems["sub_bass"][:const_n] = chop_sub_const
    stems["mid_bass"][:const_n] = mid_const
    stems["lead_hooks"][:const_n] = lead_const

    # Subtle dark Phrygian choir drone underneath Act V
    dark_pad = make_stereo_buffer(4 * spb)
    for b_i in range(4):
        p = synth_vocal_pad_choir(
            _chord_freqs(PHRYGIAN_CHORD_VOICINGS, b_i),
            duration=spb / float(SAMPLE_RATE) + 0.16,
            vowel="oo",
            end_vowel="uh",
            velocity=0.60,
            seed=15600 + b_i,
        )
        mix_into(dark_pad, p, b_i * spb, gain=0.34)
    stems["choir_pads"][:const_n] = _tile_to_length(dark_pad, const_n)

    # 4B) Single tight pre-peak pause (final 1/8 bar = ~214 ms of Bar 16 right before Bar 17
    #     climax downbeat) so the groove stays uninterrupted and snaps back hard into Bar 17:
    mb_fade = int(round(0.004 * SAMPLE_RATE))
    for mb_bar, _mb_step, sil_ms, _mb_style in ACT5_MICRO_BREAKDOWNS:
        mb_s1 = min(const_n, (mb_bar + 1) * spb)
        sil_n = int(round(sil_ms * 0.001 * SAMPLE_RATE))
        sil_s0 = max(mb_bar * spb, mb_s1 - sil_n)
        if mb_s1 - sil_s0 <= 2 * mb_fade:
            continue
        for t_name in ("drums_hybrid", "sub_bass", "mid_bass", "lead_hooks", "choir_pads"):
            buf = stems[t_name]
            if sil_s0 >= mb_fade:
                buf[sil_s0 - mb_fade : sil_s0] *= np.linspace(1.0, 0.0, mb_fade, dtype=np.float32)[:, np.newaxis]
            buf[sil_s0:mb_s1] = 0.0
            if mb_s1 + mb_fade <= const_n:
                buf[mb_s1 : mb_s1 + mb_fade] *= np.linspace(0.0, 1.0, mb_fade, dtype=np.float32)[:, np.newaxis]

    # 5) Final 8-bar Transition (140 -> 172 BPM): layered continuous bridge into Act VI Liquid Sky DnB
    #    Filtered Reese bass drone + atmospheric choir "oo" + CrossfadeStemBus drum morph
    #    (LP-swept Act V heavy beat -> rising DnB snare/hat roll w/ subtle tucked atabaque fills)
    #    + filtered upright piano previewing Act VI's motif + effect_reverse_swell suction.
    ramp = TempoBridgeRamp(act.ramp_start_bpm, act.ramp_end_bpm, act.ramp_bars, curve="cosine")
    bar_bounds = ramp.bar_sample_boundaries()

    # Palette A: Act V heavy phonk groove rendered on the ramp, smoothly LP-swept down
    phonk_ramp = ramp.render_events(phonk_drum_ev, steps_per_bar=16, swing=0.52, jitter_ms=1.0, seed=15705)
    phonk_ramp_lp = lowpass_sweep(phonk_ramp, start_hz=9200.0, end_hz=320.0, order=3)

    # Palette B: Tight rising DnB snare/hat roll + subtle secondary atabaque/cuica fills
    sn_dnb_rise = synth_snare_rim(duration=0.15, tone_freq=215.0, rim_freq=950.0, seed=15710)
    hat_dnb_rise = synth_phonk_hat(duration=0.045, open_hat=False, seed=15711)
    k_dnb_rise = synth_baile_kick(duration=0.20, drive=1.9, seed=15712)
    atab_lo = synth_atabaque_tom(pitch_hz=104.0, duration=0.20, drive=1.45, seed=15713)
    cuica_sub = synth_cuica_perc(pitch_hz=freq_of("D4"), duration=0.14, style="cuica_whoop", seed=15714)

    dnb_riser_events = [
        StepEvent(0, k_dnb_rise, velocity=0.92),
        StepEvent(10, k_dnb_rise, velocity=0.80),
        StepEvent(4, sn_dnb_rise, velocity=0.86),
        StepEvent(12, sn_dnb_rise, velocity=0.94),
        # Subtle secondary percussion color tucked in bars 2..5 (never bare/dry)
        StepEvent(6, atab_lo, velocity=0.42, condition="2:2", pan=-0.16),
        StepEvent(14, cuica_sub, velocity=0.30, condition="4:4", pan=0.22),
    ] + [
        StepEvent(st, hat_dnb_rise, velocity=0.66 if st % 2 == 0 else 0.46, pan=(-0.18 if st % 2 == 0 else 0.18))
        for st in range(16)
    ] + [
        # Accelerating snare tension build on final 2 fill bars (bars 6 & 7 of ramp)
        StepEvent(st, sn_dnb_rise, velocity=0.52 + 0.04 * (st - 8), ratchet=(2 if st >= 12 else 1), condition="fill")
        for st in range(8, 16)
    ]
    dnb_riser_ramp = ramp.render_events(
        dnb_riser_events, steps_per_bar=16, fill_bars=(6, 7), seed=15720
    )

    # Gradual equal-power CrossfadeStemBus (phonk_heavy -> dnb_riser) with LockState morph
    xf_bridge = CrossfadeStemBus(["phonk_heavy"], ["dnb_riser"], curve="cosine", sub_mono_hz=120.0)
    st_a5, st_b6 = xf_bridge.build_lock_states(
        "act5_phonk_out",
        "act6_dnb_in",
        state_a_kwargs={"lpf_hz": 16000.0, "reverb_wet": 0.04},
        state_b_kwargs={"lpf_hz": 17500.0, "reverb_wet": 0.14},
    )
    bridged_drums = xf_bridge.crossfade_stems(
        {"phonk_heavy": phonk_ramp_lp, "dnb_riser": dnb_riser_ramp},
        0,
        ramp.total_samples,
        state_a=st_a5,
        state_b=st_b6,
    )

    # Continuous filtered synth_agro_reese_bass drone carrying low-mid energy cleanly out of Act V
    drone_events: list[tuple[int, int, float]] = []
    for b_i in range(act.ramp_bars):
        b0 = bar_bounds[b_i]
        b1 = bar_bounds[b_i + 1]
        drone_events.append((b0, b1, freq_of(CORE_BASS_ROOTS[b_i % 4])))
    reese_bridge = synth_agro_reese_bass(
        drone_events, total_samples=ramp.total_samples, cutouts_samples=None, drive=3.2, glide_ms=55.0
    )
    reese_sub_bridge = lowpass_filter(reese_bridge, cutoff_hz=112.0, order=4)
    reese_sub_bridge = stereo_width_sculpt(reese_sub_bridge, sub_mono_hz=120.0, mid_width=0.0, high_width=0.0)
    reese_mid_bridge = highpass_filter(reese_bridge, cutoff_hz=118.0, order=3)
    reese_mid_bridge = lowpass_sweep(reese_mid_bridge, start_hz=1550.0, end_hz=280.0, order=3)
    reese_mid_bridge *= np.linspace(0.85, 0.24, ramp.total_samples, dtype=np.float32)[:, np.newaxis]

    # Atmospheric choir "oo" pad + filtered upright piano chords previewing Act VI's motif
    bridge_choir = make_stereo_buffer(ramp.total_samples)
    bridge_piano = make_stereo_buffer(ramp.total_samples)
    for b_i in range(act.ramp_bars):
        b0 = bar_bounds[b_i]
        b1 = bar_bounds[b_i + 1]
        b_dur = max(0.3, (b1 - b0) / float(SAMPLE_RATE))
        pad_b = synth_vocal_pad_choir(
            _chord_freqs(CORE_CHORD_VOICINGS, b_i),
            duration=b_dur + 0.30,
            vowel="oo",
            end_vowel="ah",
            breathiness=0.04,
            attack_s=0.22,
            release_s=0.30,
            velocity=0.78,
            seed=15740 + b_i,
        )
        mix_into(bridge_choir, pad_b, b0, gain=0.62)

        # Filtered upright piano chord hits previewing Act VI Liquid Sky motif
        _, c_notes = CORE_CHORD_VOICINGS[b_i % 4]
        for sub_beat in (0.0, 1.5):
            s_hit = ramp.sample_for_beat(float(b_i * 4) + sub_beat)
            for n_idx, n_name in enumerate(c_notes[:4]):
                p_sig = synth_upright_piano(
                    freq_of(n_name) * 2.0 if n_idx == 3 else freq_of(n_name),
                    duration=min(0.85, b_dur * 0.65),
                    velocity=0.72,
                    felt_softness=0.48,
                    seed=15760 + b_i * 19 + n_idx,
                )
                mix_into(bridge_piano, p_sig, s_hit, gain=0.36, pan=-0.22 + 0.14 * n_idx)

    bridge_piano = effect_dotted_delay(bridge_piano, bpm=156.0, mix=0.30, feedback=0.40, cutoff_hz=2800.0)
    bridge_piano = lowpass_sweep(bridge_piano, start_hz=480.0, end_hz=5400.0, order=3)
    bridge_piano *= np.linspace(0.28, 0.96, ramp.total_samples, dtype=np.float32)[:, np.newaxis]

    # Final 4-bar effect_reverse_swell pulling seamlessly into Act VI's 172 BPM DnB drop
    swell_start = bar_bounds[max(0, act.ramp_bars - 4)]
    swell_len = ramp.total_samples - swell_start
    if swell_len > 64:
        swell_src = synth_vocal_pad_choir(
            _chord_freqs(CORE_CHORD_VOICINGS, 0), duration=0.85, vowel="ah", breathiness=0.05, seed=15790
        )
        rev_sw = effect_reverse_swell(swell_src, duration_samples=swell_len, curve=2.2, reverb_tail=True)
        bridge_choir[swell_start:] += rev_sw * np.float32(0.54)

    stems["drums_hybrid"][const_n:] = _fit_buffer(bridged_drums, ramp_n)
    stems["sub_bass"][const_n:] = _fit_buffer(reese_sub_bridge * np.float32(0.86), ramp_n)
    stems["mid_bass"][const_n:] = _fit_buffer(reese_mid_bridge * np.float32(0.76), ramp_n)
    stems["keys_plucks"][const_n:] = _fit_buffer(bridge_piano, ramp_n)
    stems["choir_pads"][const_n:] = _fit_buffer(bridge_choir, ramp_n)

    return stems


# ---------------------------------------------------------------------------
# Act VI — Liquid Sky DnB (5:40–6:50, 172 BPM -> 86->112 Bridge, Fast & Smooth)
# ---------------------------------------------------------------------------


def render_act6_liquid_dnb() -> dict[str, np.ndarray]:  # pylint: disable=too-many-locals
    """Act VI: two-step DnB break, mono <110Hz sub, OPL FM bell arps, dotted upright piano & LP drop."""
    act = ACTS[5]
    total_n = act.end_sample - act.start_sample
    const_n = act.ramp_start_sample - act.start_sample
    ramp_n = act.end_sample - act.ramp_start_sample
    spb = samples_per_bar_for_bpm(act.bpm)
    bar_s = spb / float(SAMPLE_RATE)
    stems = _empty_act_stems(total_n)

    # 1) Rolling 172 BPM Two-Step DnB break (render_choke_group hats + VelocityRoundRobinVoice)
    k_dnb = synth_baile_kick(duration=0.20, drive=1.9, seed=16101)
    sn_rr = VelocityRoundRobinVoice(
        synth_snare_rim(duration=0.16, tone_freq=210.0, rim_freq=940.0, seed=16105),
        layers=4,
        pitch_cents=8.0,
        seed=16105,
    )
    hat_c_rr = VelocityRoundRobinVoice(
        synth_phonk_hat(duration=0.045, open_hat=False, seed=16110),
        layers=4,
        pitch_cents=10.0,
        seed=16110,
    )
    hat_o = synth_phonk_hat(duration=0.16, open_hat=True, seed=16115)

    dnb_4b = make_stereo_buffer(4 * spb)
    hat_choke_ev: list[tuple[int, np.ndarray, float, float]] = []
    for b_i in range(4):
        b0 = b_i * spb
        # Classic two-step: Kick on 1 (0) and 3-and (10); crisp snare on 2 (4) and 4 (12)
        mix_into(dnb_4b, k_dnb, b0, gain=0.98)
        mix_into(dnb_4b, k_dnb, b0 + (10 * spb) // 16, gain=0.90)
        if b_i == 3:
            mix_into(dnb_4b, k_dnb, b0 + (14 * spb) // 16, gain=0.72)
        mix_into(dnb_4b, sn_rr.hit(0.95), b0 + (4 * spb) // 16, gain=0.94)
        mix_into(dnb_4b, sn_rr.hit(0.98), b0 + (12 * spb) // 16, gain=0.96)
        # Liquid ghost snares on 7, 9, 15
        for g_st, g_vel in ((7, 0.42), (9, 0.36), (15, 0.46)):
            mix_into(dnb_4b, sn_rr.hit(g_vel), b0 + (g_st * spb) // 16, gain=0.45, pan=-0.10 if g_st == 7 else 0.10)
        # Shimmering 16th hats through render_choke_group
        for st in range(16):
            s0 = b0 + (st * spb) // 16
            if st in (6, 14):
                hat_choke_ev.append((s0, hat_o, 0.46, 0.20))
            else:
                hat_choke_ev.append((s0, hat_c_rr.hit(0.68 if st % 2 == 0 else 0.48), 0.42, -0.18 if st % 2 == 0 else 0.18))

    dnb_4b += render_choke_group(hat_choke_ev, 4 * spb, choke_fade_ms=3.5)
    dnb_4b = transient_shaper(dnb_4b, attack_boost=0.34, sustain_cut=0.22)
    dnb_4b = parallel_drum_glue(dnb_4b, threshold_db=-17.0, ratio=4.2, wet=0.32)

    # Half-time 86 BPM feel drum loop for final 8 constant bars (Bars 37..44 of Act VI)
    half_4b = make_stereo_buffer(4 * spb)
    for b_i in range(4):
        b0 = b_i * spb
        if b_i % 2 == 0:
            mix_into(half_4b, k_dnb, b0, gain=0.94)
        else:
            mix_into(half_4b, sn_rr.hit(0.92), b0, gain=0.86)
        for st in range(0, 16, 4):
            mix_into(half_4b, hat_c_rr.hit(0.54), b0 + (st * spb) // 16, gain=0.34, pan=0.14)

    split_s = 36 * spb
    drums_const = make_stereo_buffer(const_n)
    drums_const[:split_s] = _tile_to_length(dnb_4b, split_s)
    drums_const[split_s:] = lowpass_sweep(
        _tile_to_length(half_4b, const_n - split_s), start_hz=12500.0, end_hz=1100.0, order=3
    )
    stems["drums_hybrid"][:const_n] = drums_const

    # 2) Pure mono < 110 Hz synth_sub_bass rolling under DnB
    sub_4b = make_stereo_buffer(4 * spb)
    for b_i in range(4):
        f_cur = freq_of(CORE_BASS_ROOTS[b_i])
        f_nxt = freq_of(CORE_BASS_ROOTS[(b_i + 1) % 4])
        s_sig = synth_sub_bass(f_cur, duration=bar_s, slide_to_freq=f_nxt, attack_s=0.012)
        s_sig = lowpass_filter(s_sig, cutoff_hz=106.0, order=4)
        mix_into(sub_4b, s_sig, b_i * spb, gain=0.94, pan=0.0)
    stems["sub_bass"][:const_n] = _tile_to_length(sub_4b, const_n)

    # 3) Sparkling synth_opl_fm_bell arps + warm synth_upright_piano chords rendered DRY FIRST
    #    continuously across all 44 constant bars before applying delay/chorus once (zero FX splices):
    a6_b8 = min(split_s, 8 * spb)
    a6_b16 = min(split_s, 16 * spb)
    a6_b28 = min(split_s, 28 * spb)

    keys_base_4b = make_stereo_buffer(4 * spb)
    arp_base_4b = make_stereo_buffer(4 * spb)
    for b_i in range(4):
        _, c_notes = CORE_CHORD_VOICINGS[b_i]
        # Upright piano liquid chord hits on beats 1 and 2-and
        for st in (0, 6):
            s0 = b_i * spb + (st * spb) // 16
            for n_idx, n_name in enumerate(c_notes[:4]):
                p_sig = synth_upright_piano(
                    freq_of(n_name) * 2.0 if n_idx == 3 else freq_of(n_name),
                    duration=0.72,
                    velocity=0.74,
                    felt_softness=0.45,
                    seed=16300 + b_i * 23 + st + n_idx,
                )
                mix_into(keys_base_4b, p_sig, s0, gain=0.34, pan=-0.22 + 0.15 * n_idx)
        # OPL FM bell 8th-note liquid sky arpeggios
        for st_i in range(8):
            s0 = b_i * spb + (st_i * spb) // 8
            n_name = c_notes[(st_i + b_i) % len(c_notes)]
            b_sig = synth_opl_fm_bell(
                freq_of(n_name) * 2.0,
                duration=0.28,
                mod_index=3.4,
                velocity=0.74 if st_i % 2 == 0 else 0.56,
                seed=16400 + b_i * 19 + st_i,
            )
            mix_into(arp_base_4b, b_sig, s0, gain=0.42, pan=-0.34 + 0.09 * st_i)

    # Clean open root+5th octave piano accent on step 0 only (Bars 17-36, zero minor-2nd rubs)
    piano_oct_dyads: tuple[tuple[str, str], ...] = (
        ("D5", "A5"),   # Dm9: open 1 + 5
        ("Bb4", "F5"),  # Bbmaj7: open 1 + 5
        ("F5", "C6"),   # Fmaj9: open 1 + 5
        ("C5", "G5"),   # Csus4: open 1 + 5
    )
    piano_oct_4b = make_stereo_buffer(4 * spb)
    for b_i, dyad in enumerate(piano_oct_dyads):
        s0 = b_i * spb
        for n_idx, n_name in enumerate(dyad):
            p_hi = synth_upright_piano(
                freq_of(n_name),
                duration=0.68,
                velocity=0.72,
                felt_softness=0.44,
                seed=16480 + b_i * 19 + n_idx,
            )
            mix_into(piano_oct_4b, p_hi, s0, gain=0.30, pan=-0.24 if n_idx == 0 else 0.24)
    piano_oct_4b = highpass_filter(piano_oct_4b, cutoff_hz=420.0, order=2)

    keys_dry = _tile_to_length(keys_base_4b, const_n)
    if split_s > a6_b16:
        keys_dry[a6_b16:split_s] = (
            keys_dry[a6_b16:split_s] + _tile_to_length(piano_oct_4b, split_s - a6_b16)
        ).astype(np.float32)
    keys_const = effect_dotted_delay(keys_dry, bpm=float(act.bpm), mix=0.34, feedback=0.44, cutoff_hz=2800.0)

    # 3B) Bars 9-36 uncluttered Liquid Sky melodic layers (Bars 1-8 kept pure):
    #     - Bars 9-36: sparse 4-note high bell chimes strictly inside open beat 3-4 rests
    #     - Bars 17-36: spacious 6-note triad-locked liquid topline (base arp tucks to 0.72 so it breathes)
    #     - Bars 29-36: warm lower-octave pulse doubling underneath topline (zero shrillness/clashes)
    bell_cnt_4b = make_stereo_buffer(4 * spb)
    for idx_bc, (b_off, st, n_name, d_st, vel) in enumerate(ACT6_BELL_COUNTER_4BAR):
        s0 = b_off * spb + (st * spb) // 16
        dur_s = max(0.22, (d_st * spb) / (16.0 * SAMPLE_RATE))
        b_c = synth_opl_fm_bell(
            freq_of(n_name),
            duration=min(0.40, dur_s),
            mod_index=2.8,
            brightness_hz=9600.0,
            velocity=vel,
            seed=16460 + idx_bc,
        )
        mix_into(bell_cnt_4b, b_c, s0, gain=0.34, pan=-0.34 if idx_bc % 2 == 0 else 0.34)
    bell_cnt_4b = highpass_filter(bell_cnt_4b, cutoff_hz=580.0, order=2)

    def _render_act6_topline_dry_4b(include_warm_octave: bool) -> np.ndarray:
        buf = make_stereo_buffer(4 * spb)
        for idx_t, (b_off, st, n_name, d_st, vel) in enumerate(ACT6_LIQUID_TOPLINE_4BAR):
            s0 = b_off * spb + (st * spb) // 16
            dur_s = max(0.28, (d_st * spb) / (16.0 * SAMPLE_RATE))
            f_n = freq_of(n_name)
            l_main = synth_opl_fm_bell(
                f_n,
                duration=min(0.56, dur_s),
                mod_index=2.5,
                brightness_hz=8800.0,
                vibrato_depth=0.0045,
                velocity=vel,
                seed=16520 + idx_t,
            )
            mix_into(buf, l_main, s0, gain=0.44, pan=-0.16 if idx_t % 2 == 0 else 0.16)
            if include_warm_octave:
                # Warm lower-octave doubling (A4/F4/C5/G4) avoiding shrill octave-6/7 pulse rub
                l_lo = synth_pulse_duty_lead(
                    f_n * 0.5,
                    duration=min(0.50, dur_s * 0.94),
                    duty=0.25,
                    duty_end=0.50,
                    vibrato_depth=0.0045,
                    brightness_hz=4200.0,
                    velocity=vel * 0.78,
                    seed=16560 + idx_t,
                )
                l_lo = lowpass_filter(highpass_filter(l_lo, cutoff_hz=320.0, order=2), cutoff_hz=4200.0, order=2)
                mix_into(buf, l_lo, s0, gain=0.28, pan=0.18 if idx_t % 2 == 0 else -0.18)
        return buf

    arp_dry = _tile_to_length(arp_base_4b, const_n)
    # Gently step the 8th-note arp back when the topline enters (Bars 17-36) for wide-open clarity
    if split_s > a6_b16:
        arp_tuck = np.full(split_s - a6_b16, 0.72, dtype=np.float32)
        t_fade = min(spb, arp_tuck.shape[0] // 4)
        if t_fade >= 4:
            arp_tuck[:t_fade] = np.linspace(1.0, 0.72, t_fade, dtype=np.float32)
            arp_tuck[-t_fade:] = np.linspace(0.72, 1.0, t_fade, dtype=np.float32)
        arp_dry[a6_b16:split_s] *= arp_tuck[:, np.newaxis]
    arp_wet = effect_stereo_chorus(arp_dry, rate=0.55, depth_ms=3.2, mix=0.38)

    topline_dry = make_stereo_buffer(const_n)
    if split_s > a6_b8:
        topline_dry[a6_b8:split_s] += _tile_to_length(bell_cnt_4b, split_s - a6_b8)
    if a6_b28 > a6_b16:
        top_mid_4b = _render_act6_topline_dry_4b(include_warm_octave=False)
        topline_dry[a6_b16:a6_b28] += _tile_to_length(top_mid_4b, a6_b28 - a6_b16)
    if split_s > a6_b28:
        top_hi_4b = _render_act6_topline_dry_4b(include_warm_octave=True)
        topline_dry[a6_b28:split_s] += _tile_to_length(top_hi_4b, split_s - a6_b28)
    # Apply dotted delay ONCE across continuous 44-bar topline buffer so tails ring naturally into Bar 37
    topline_wet = effect_dotted_delay(topline_dry, bpm=float(act.bpm), mix=0.30, feedback=0.40, cutoff_hz=3400.0)
    arp_const = (arp_wet + topline_wet).astype(np.float32)

    # Apply lowpass_sweep over final 8 constant bars (half-time transition)
    keys_const[split_s:] = lowpass_sweep(keys_const[split_s:], start_hz=11500.0, end_hz=920.0, order=3)
    arp_const[split_s:] = lowpass_sweep(arp_const[split_s:], start_hz=13000.0, end_hz=1200.0, order=3)
    stems["keys_plucks"][:const_n] = keys_const
    stems["lead_hooks"][:const_n] = arp_const

    # Airy choir pad floating over Liquid Sky DnB + pure open-5th high choir swells from Bar 9 onward
    pad_4b = make_stereo_buffer(4 * spb)
    for b_i in range(4):
        p = synth_vocal_pad_choir(
            _chord_freqs(CORE_CHORD_VOICINGS, b_i),
            duration=bar_s + 0.16,
            vowel="ah",
            end_vowel="oo",
            velocity=0.70,
            seed=16500 + b_i,
        )
        mix_into(pad_4b, p, b_i * spb, gain=0.46)
    pad_const = _tile_to_length(pad_4b, const_n)

    choir_hi_4b = make_stereo_buffer(4 * spb)
    for b_i, hi_dyad in ((1, ("Bb4", "F5")), (3, ("C5", "G5"))):
        p_hi = synth_vocal_pad_choir(
            [freq_of(n) for n in hi_dyad],
            duration=bar_s + 0.14,
            vowel="ah",
            end_vowel="ee",
            breathiness=0.18,
            attack_s=0.28,
            release_s=0.30,
            velocity=0.68,
            seed=16590 + b_i,
        )
        p_hi = highpass_filter(p_hi, cutoff_hz=480.0, order=2)
        mix_into(choir_hi_4b, p_hi, b_i * spb, gain=0.36)
    if split_s > a6_b8:
        hi_seg = _tile_to_length(choir_hi_4b, split_s - a6_b8)
        hi_seg *= np.linspace(0.65, 1.15, hi_seg.shape[0], dtype=np.float32)[:, np.newaxis]
        pad_const[a6_b8:split_s] = (pad_const[a6_b8:split_s] + hi_seg).astype(np.float32)
    stems["choir_pads"][:const_n] = pad_const

    # 4) 4-Bar Bridge: TempoBridgeRamp(86 -> 112 BPM) lifting out of half-time into Act VII climax
    ramp = TempoBridgeRamp(act.ramp_start_bpm, act.ramp_end_bpm, act.ramp_bars, curve="cosine")
    sn_gated_raw = synth_gated_snare(duration=0.28, body_hz=195.0, gate_ms=175.0, seed=16601)
    # Match Act VII's smoothed resting gated snare (5-8 kHz de-harsh EQ, 4.2 kHz 3rd-order LPF, -2.0 dB trim)
    sn_gated = (
        lowpass_filter(
            smooth_act7_gated_snare_hit(sn_gated_raw, desizzle_db=-3.2),
            cutoff_hz=4200.0,
            order=3,
            sample_rate=SAMPLE_RATE,
        )
        * np.float32(10.0 ** (-2.0 / 20.0))
    ).astype(np.float32)
    bridge_ev = [
        StepEvent(0, k_dnb, velocity=0.92),
        StepEvent(8, sn_gated, velocity=0.88),
        StepEvent(12, sn_gated, velocity=0.74, condition="4:4"),
        StepEvent(14, sn_gated, velocity=0.84, ratchet=2, condition="4:4"),
    ]
    ramp_d = ramp.render_events(bridge_ev, steps_per_bar=16, seed=16610)
    ramp_pad = _fit_buffer(_tile_to_length(pad_4b, ramp_n), ramp_n)
    ramp_pad = lowpass_sweep(ramp_pad, start_hz=900.0, end_hz=8500.0, order=3)
    stems["drums_hybrid"][const_n:] = _fit_buffer(ramp_d, ramp_n)
    stems["choir_pads"][const_n:] = ramp_pad
    stems["sub_bass"][const_n:] = _fit_buffer(_tile_to_length(sub_4b, ramp_n), ramp_n)

    return stems


# ---------------------------------------------------------------------------
# Act VII — Golden-Hour Synthwave / Future Bass Climax (6:51–8:00, 112->116 BPM)
# ---------------------------------------------------------------------------


# Act VII dedicated gated-snare filter-lift windows (0-based bar_start, bar_peak, bar_end_excl, peak_hz):
# Resting LPF stays warm at 4.2 kHz (3rd order); opens briefly toward 8.2-9.2 kHz on turnarounds/climax.
ACT7_SNARE_LIFT_WINDOWS: tuple[tuple[int, int, int, float], ...] = (
    (6, 7, 8, 8200.0),    # Bars 7-8 turnaround lift
    (14, 15, 16, 8600.0),  # Bars 15-16 turnaround lift
    (20, 22, 24, 9200.0),  # Bars 21-24 climax peak build before Bar 25 twilight pull-back
)


def smooth_act7_gated_snare_hit(
    snare_sig: np.ndarray,
    *,
    desizzle_db: float = -3.2,
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    """De-harsh Act VII synth_gated_snare: gentle 5-8 kHz dip & soft >9 kHz shelf preserving punch."""
    arr = np.asarray(snare_sig, dtype=np.float32)
    n = arr.shape[0]
    if n < 8:
        return arr.copy()

    # Zero-phase spectral de-harshing: -3.2 dB dip across 5.0-8.0 kHz + soft >9.0 kHz roll-off
    freqs = np.fft.rfftfreq(n, d=1.0 / float(sample_rate))
    dip_db = float(desizzle_db) * np.exp(-0.5 * (np.log2(np.maximum(freqs, 1.0) / 6400.0) / 0.38) ** 2)
    shelf_db = -2.5 * (np.clip((freqs - 9000.0) / 4500.0, 0.0, 1.0) ** 1.5)
    eq_gain = (10.0 ** ((dip_db + shelf_db) / 20.0)).astype(np.float32)

    if arr.ndim == 2:
        return np.column_stack(
            [np.fft.irfft(np.fft.rfft(arr[:, ch]) * eq_gain, n=n) for ch in range(arr.shape[1])]
        ).astype(np.float32)
    return np.fft.irfft(np.fft.rfft(arr) * eq_gain, n=n).astype(np.float32)


def process_act7_gated_snare_bus(  # pylint: disable=too-many-locals,too-many-arguments
    snare_audio: np.ndarray,
    spb: int,
    *,
    rest_lpf_hz: float = 4200.0,
    lpf_order: int = 3,
    level_trim_db: float = -2.0,
    lift_windows: tuple[tuple[int, int, int, float], ...] = ACT7_SNARE_LIFT_WINDOWS,
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    """Apply Act VII dedicated resting LPF (4.2 kHz), brief phrase-lift sweeps & -2.0 dB trim."""
    arr = to_stereo(snare_audio).astype(np.float32)
    n = arr.shape[0]
    if n <= 0 or spb <= 0:
        return arr

    # Start with warm resting 3rd-order low-pass filter across the full gated-snare bus
    out = lowpass_filter(arr, cutoff_hz=rest_lpf_hz, order=lpf_order, sample_rate=sample_rate)

    # Open the LPF briefly on phrase turnarounds / climax build, then glide smoothly back to rest
    for b_start, b_peak, b_end, peak_hz in lift_windows:
        s_start = min(n, max(0, b_start * spb))
        s_peak = min(n, max(s_start, b_peak * spb))
        s_end = min(n, max(s_peak, b_end * spb))
        if s_peak > s_start:
            out[s_start:s_peak] = lowpass_sweep(
                arr[s_start:s_peak],
                start_hz=rest_lpf_hz,
                end_hz=peak_hz,
                order=lpf_order,
                sample_rate=sample_rate,
            )
        if s_end > s_peak:
            out[s_peak:s_end] = lowpass_sweep(
                arr[s_peak:s_end],
                start_hz=peak_hz,
                end_hz=rest_lpf_hz,
                order=lpf_order,
                sample_rate=sample_rate,
            )

    trim_lin = np.float32(10.0 ** (float(level_trim_db) / 20.0))
    return (out * trim_lin).astype(np.float32)


def render_act7_golden_climax() -> dict[str, np.ndarray]:  # pylint: disable=too-many-locals
    """Act VII: supersaw + trance gate, cello, octave pulse lead, smoothed gated snare & LockState."""
    act = ACTS[6]
    total_n = act.end_sample - act.start_sample
    const_n = act.ramp_start_sample - act.start_sample
    ramp_n = act.end_sample - act.ramp_start_sample
    spb = samples_per_bar_for_bpm(act.bpm)
    bar_s = spb / float(SAMPLE_RATE)
    stems = _empty_act_stems(total_n)

    # 1) Triumphant 112 BPM Synthwave drums: original kick/hi-hat/shaker + dedicated smoothed gated snare bus
    k_sw = synth_kick(duration=0.30, start_freq=152.0, end_freq=45.0, drive=2.4)
    sn_gated_raw = synth_gated_snare(duration=0.30, body_hz=195.0, gate_ms=190.0, seed=17101)
    sn_gated = smooth_act7_gated_snare_hit(sn_gated_raw, desizzle_db=-3.2)
    hat_c = synth_hihat(duration=0.055, is_open=False, velocity=0.78, seed=17102)
    shk = synth_shaker(duration=0.065, velocity=0.75, seed=17103)

    sw_drum_ev = [
        StepEvent(0, k_sw, velocity=1.0),
        StepEvent(7, k_sw, velocity=0.74, condition="2:2"),
        StepEvent(8, k_sw, velocity=0.96),
        StepEvent(10, k_sw, velocity=0.80),
    ] + [
        StepEvent(st, hat_c if st % 2 == 0 else shk, velocity=0.58 if st % 2 == 0 else 0.44, pan=(-0.20 if st % 2 == 0 else 0.20))
        for st in range(16)
    ]
    drums_4b = render_step_sequence(sw_drum_ev, spb, bars=4, swing=0.52, jitter_ms=1.5, seed=17110)
    drums_4b = parallel_drum_glue(drums_4b, threshold_db=-16.0, ratio=4.2, wet=0.34)
    drums_const = _tile_to_length(drums_4b, const_n)

    # Dedicated Act VII gated-snare bus: resting 4.2 kHz 3rd-order LPF + phrase-lift sweeps to 8.2-9.2 kHz + -2.0 dB trim
    sw_snare_ev = [
        StepEvent(4, sn_gated, velocity=0.96),
        StepEvent(12, sn_gated, velocity=0.98),
    ]
    snare_4b = render_step_sequence(sw_snare_ev, spb, bars=4, swing=0.52, jitter_ms=1.5, seed=17110)
    snare_const = process_act7_gated_snare_bus(
        _tile_to_length(snare_4b, const_n),
        spb,
        rest_lpf_hz=4200.0,
        lpf_order=3,
        level_trim_db=-2.0,
    )

    # Snare voice swap across Bars 9-16 (ACT7_SNARE_SWAP_BARS = (8, 16), Global Bars 231-238):
    # tighter warm dry acoustic/rim snare matched in level/LPF to the gated snare, with no
    # step-15 ghost on Bar 238 so its tail decays cleanly into Bar 239 Beat 1 before gated snare returns.
    swap_s0 = min(const_n, ACT7_SNARE_SWAP_BARS[0] * spb)
    swap_s1 = min(const_n, ACT7_SNARE_SWAP_BARS[1] * spb)
    if swap_s1 > swap_s0:
        sn_room = to_stereo(synth_room_snare_rim(duration=0.19, seed=17140))
        sn_dry_rim = to_stereo(synth_snare_rim(duration=0.16, tone_freq=224.0, rim_freq=940.0, seed=17141))
        sn_len = min(sn_room.shape[0], sn_dry_rim.shape[0])
        sn_tight = (
            sn_room[:sn_len] * np.float32(0.60) + sn_dry_rim[:sn_len] * np.float32(0.62)
        ).astype(np.float32)
        sn_tight = transient_shaper(sn_tight, attack_boost=0.30, sustain_cut=0.34)
        sn_tight = lowpass_filter(highpass_filter(sn_tight, cutoff_hz=150.0, order=2), cutoff_hz=5000.0, order=2)
        tight_sn_ev = [
            StepEvent(4, sn_tight, velocity=0.94, pan=-0.04),
            StepEvent(12, sn_tight, velocity=0.98, pan=0.04),
            # Ghost only on Bar 2 of each 4-bar cycle (Bars 232 & 236), never on boundary Bar 238
            StepEvent(15, sn_tight, velocity=0.44, condition="2:4", pan=0.10),
        ]
        tight_sn_4b = render_step_sequence(tight_sn_ev, spb, bars=4, swing=0.52, jitter_ms=1.5, seed=17142)
        tight_seg = _tile_to_length(tight_sn_4b, swap_s1 - swap_s0)
        # Cleanly clear gated snare in the swap window (Beat 1 is snare-silent so zero boundary chop)
        snare_const[swap_s0:swap_s1] = tight_seg

    drums_const = (drums_const + snare_const).astype(np.float32)

    # 2) Pure mono sub_bass + driving PWM synthwave octave mid_bass
    sub_4b = make_stereo_buffer(4 * spb)
    mid_4b = make_stereo_buffer(4 * spb)
    for b_i in range(4):
        f_sub = freq_of(CORE_BASS_ROOTS[b_i])
        s_sig = synth_sub_bass(f_sub, duration=bar_s, attack_s=0.008, punch_start_hz=f_sub * 1.8, punch_ms=20.0)
        s_sig = lowpass_filter(s_sig, cutoff_hz=112.0, order=4)
        mix_into(sub_4b, s_sig, b_i * spb, gain=0.94, pan=0.0)
        for st in range(0, 16, 2):
            s0 = b_i * spb + (st * spb) // 16
            f_m = f_sub * (4.0 if st % 4 == 2 else 2.0)
            m_sig = synth_pwm_bass(f_m, duration=0.22, cutoff_hz=1150.0, resonance=0.35)
            m_sig = highpass_filter(m_sig, cutoff_hz=120.0, order=2)
            mix_into(mid_4b, m_sig, s0, gain=0.64, pan=0.0)
    sub_const = _tile_to_length(sub_4b, const_n)
    mid_const = _tile_to_length(mid_4b, const_n)

    # 3) Huge synth_supersaw_pad + trance_gate_chopper future-bass rhythmic chop
    pad_8b = make_stereo_buffer(8 * spb)
    for b_i in range(8):
        voicings = CORE_CHORD_VOICINGS if b_i < 4 else LYDIAN_CHORD_VOICINGS
        pad = synth_supersaw_pad(
            _chord_freqs(voicings, b_i),
            duration=bar_s + 0.18,
            detune_cents=22.0,
            start_cutoff_hz=850.0,
            peak_cutoff_hz=6400.0,
            end_cutoff_hz=3200.0,
            filter_attack_s=0.36,
            attack_s=0.14,
            release_s=0.26,
            sub_mix=0.0,
            velocity=0.94,
            seed=17200 + b_i,
        )
        # Apply trance_gate_chopper on bars 4..7 for dramatic future-bass golden shimmer
        if b_i >= 4:
            gated = trance_gate_chopper(
                pad,
                spb,
                division="1/16",
                step_mask="1011011010110101",
                duty_cycle=0.62,
                pan_spread=0.36,
                depth=0.72,
            )
            pad = (pad * np.float32(0.42) + gated * np.float32(0.68)).astype(np.float32)
        mix_into(pad_8b, pad, b_i * spb, gain=0.72)
    pad_const = _tile_to_length(pad_8b, const_n)

    # 4) Soaring synth_cello_legato + octave-doubled synth_pulse_duty_lead Meridian Anthem
    #    rendered continuously across all 28 constant bars (zero hard delay or glide splices):
    #    - Bars 1-8 (local 0..7): MERIDIAN_MOTIF_EVENTS + warm D4/F4/A4/G4 cello (kept as-is)
    #    - Bars 9-16 (local 8..15): ACT7_MELODY_B_8BAR + consonant D-Minor cello counter-line
    #    - Bars 17-20 (local 16..19): MERIDIAN_MOTIF_EVENTS + D4/F4/A4/G4 cello
    #    - Bars 21-24 (local 20..23): ACT7_MELODY_B_8BAR bars 4..7 + consonant F4/D4/F4/G4 cello
    #    - Bars 25-28 (local 24..27): MERIDIAN_MOTIF_EVENTS + D4/F4/A4/G4 cello (twilight pull-back)
    cello_bar_notes: list[str] = []
    cello_a_cycle = ("D4", "F4", "A4", "G4")
    cello_b_cycle = ("F4", "G4", "A4", "C5", "F4", "D4", "F4", "G4")
    for b_loc in range(act.const_bars):
        if 8 <= b_loc < 16:
            cello_bar_notes.append(cello_b_cycle[b_loc - 8])
        elif 20 <= b_loc < 24:
            cello_bar_notes.append(cello_b_cycle[4 + (b_loc - 20)])
        else:
            cello_bar_notes.append(cello_a_cycle[b_loc % 4])

    cello_const = make_stereo_buffer(const_n)
    for b_loc, n_name in enumerate(cello_bar_notes):
        prev_n = cello_bar_notes[b_loc - 1] if b_loc > 0 else None
        is_b = (8 <= b_loc < 16) or (20 <= b_loc < 24)
        c_sig = synth_cello_legato(
            freq_of(n_name),
            duration=bar_s + 0.14,
            bow_pressure=0.70 if is_b else 0.68,
            slide_from_freq=freq_of(prev_n) if prev_n else None,
            glide_ms=80.0,
            attack_s=0.16,
            release_s=0.22,
            velocity=0.90,
            seed=(17340 + (b_loc - 8)) if 8 <= b_loc < 16 else (17344 + (b_loc - 20) if 20 <= b_loc < 24 else 17300 + (b_loc % 4)),
        )
        mix_into(cello_const, c_sig, b_loc * spb, gain=0.64, pan=-0.18)

    # Render dry lead continuously across all 28 constant bars, then apply dotted delay ONCE
    # so delay tails flow seamlessly across Bars 231, 239, 243 & 247 with zero splice discontinuities.
    lead_dry = make_stereo_buffer(const_n)
    b_second_half = tuple((b_o - 4, st, nn, d_st, v) for b_o, st, nn, d_st, v in ACT7_MELODY_B_8BAR if b_o >= 4)
    lead_sections: tuple[tuple[int, tuple[tuple[int, int, str, float, float], ...], int], ...] = (
        (0, MERIDIAN_MOTIF_EVENTS, 17400),
        (4, MERIDIAN_MOTIF_EVENTS, 17400),
        (8, ACT7_MELODY_B_8BAR, 17500),
        (16, MERIDIAN_MOTIF_EVENTS, 17400),
        (20, b_second_half, 17568),
        (24, MERIDIAN_MOTIF_EVENTS, 17400),
    )
    for start_bar_loc, ev_block, seed_base in lead_sections:
        for b_off, st, n_name, d_st, vel in ev_block:
            b_abs = start_bar_loc + b_off
            if b_abs >= act.const_bars:
                continue
            s0 = b_abs * spb + (st * spb) // 16
            dur_s = max(0.22, (d_st * spb) / (16.0 * SAMPLE_RATE))
            f_hi = freq_of(n_name)
            l_lo = synth_pulse_duty_lead(
                f_hi * 0.5,
                duration=dur_s,
                duty=0.25,
                duty_end=0.50,
                vibrato_depth=0.0055,
                brightness_hz=7200.0,
                velocity=vel * 0.88,
                seed=seed_base + b_off * 17 + st,
            )
            l_hi = synth_pulse_duty_lead(
                f_hi,
                duration=dur_s,
                duty=0.125,
                duty_end=0.25,
                vibrato_depth=0.0065,
                brightness_hz=8400.0,
                velocity=vel * 0.78,
                seed=seed_base + 60 + b_off * 17 + st,
            )
            mix_into(lead_dry, l_lo, s0, gain=0.52, pan=-0.14)
            mix_into(lead_dry, l_hi, s0, gain=0.44, pan=0.16)
    lead_const = effect_dotted_delay(lead_dry, bpm=float(act.bpm), mix=0.28, feedback=0.40, cutoff_hz=3200.0)

    # 5) Subtle LockState twilight pull-back over Bars 25..28 + TempoBridgeRamp 112->116 BPM w/ drum pickup
    stems["drums_hybrid"][:const_n] = drums_const
    stems["sub_bass"][:const_n] = sub_const
    stems["mid_bass"][:const_n] = mid_const
    stems["strings_cello"][:const_n] = cello_const
    stems["lead_hooks"][:const_n] = lead_const
    stems["choir_pads"][:const_n] = pad_const

    # Bars 25..28 (last 4 constant bars): gentle pull-back keeping drums & sub present (zero dead silence)
    mute_s0 = 24 * spb
    ls_climax = LockState(
        name="golden_climax",
        track_gains={
            "drums_hybrid": 1.0,
            "sub_bass": 1.0,
            "mid_bass": 1.0,
            "strings_cello": 1.0,
            "lead_hooks": 1.0,
            "choir_pads": 1.0,
        },
        lpf_hz=17500.0,
        reverb_wet=0.08,
    )
    ls_twilight = LockState(
        name="twilight_bridge",
        track_gains={
            "drums_hybrid": 0.45,
            "sub_bass": 0.60,
            "mid_bass": 0.28,
            "strings_cello": 0.84,
            "lead_hooks": 0.35,
            "choir_pads": 0.80,
        },
        lpf_hz=4500.0,
        reverb_wet=0.28,
    )
    mute_len = const_n - mute_s0
    if mute_len > 0:
        w = 0.5 * (1.0 - np.cos(np.pi * np.linspace(0.0, 1.0, mute_len, dtype=np.float32)))
        for t_name in ("drums_hybrid", "sub_bass", "mid_bass", "strings_cello", "lead_hooks", "choir_pads"):
            g0 = ls_climax.track_gains[t_name]
            g1 = ls_twilight.track_gains[t_name]
            stems[t_name][mute_s0:const_n] *= (g0 + (g1 - g0) * w)[:, np.newaxis]
        stems["drums_hybrid"][mute_s0:const_n] = lowpass_sweep(
            stems["drums_hybrid"][mute_s0:const_n], start_hz=17500.0, end_hz=4500.0, order=2
        )
        # Blend LockState morph bus gently into choir_pads for warm twilight handoff
        morph_bus = apply_state_morph(
            stems, ls_climax, ls_twilight, mute_s0, const_n, bus_tracks=("choir_pads", "strings_cello")
        )
        stems["choir_pads"][mute_s0:const_n] = (
            stems["choir_pads"][mute_s0:const_n] * np.float32(0.55) + morph_bus * np.float32(0.45)
        ).astype(np.float32)

    # Final 4 bars (Bars 29..32): TempoBridgeRamp(112 -> 116 BPM) handing off directly at Act VIII's tempo
    ramp = TempoBridgeRamp(act.ramp_start_bpm, act.ramp_end_bpm, act.ramp_bars, curve="cosine")
    bar_bounds = ramp.bar_sample_boundaries()
    ramp_pad = make_stereo_buffer(ramp.total_samples)
    ramp_cello = make_stereo_buffer(ramp.total_samples)
    ramp_sub = make_stereo_buffer(ramp.total_samples)
    for b_i in range(act.ramp_bars):
        b0 = bar_bounds[b_i]
        b1 = bar_bounds[b_i + 1]
        b_dur = max(0.3, (b1 - b0) / float(SAMPLE_RATE))
        p_sig = synth_supersaw_pad(
            _chord_freqs(CORE_CHORD_VOICINGS, b_i),
            duration=b_dur + 0.18,
            detune_cents=16.0,
            start_cutoff_hz=1600.0,
            peak_cutoff_hz=3200.0,
            end_cutoff_hz=1800.0,
            sub_mix=0.0,
            velocity=0.76,
            seed=17600 + b_i,
        )
        mix_into(ramp_pad, p_sig, b0, gain=0.56)
        c_sig = synth_cello_legato(
            freq_of(("D3", "F3", "A3", "G3")[b_i % 4]),
            duration=b_dur + 0.14,
            bow_pressure=0.48,
            velocity=0.76,
            seed=17650 + b_i,
        )
        mix_into(ramp_cello, c_sig, b0, gain=0.52, pan=-0.12)
        f_sub = freq_of(CORE_BASS_ROOTS[b_i % 4])
        s_sig = synth_sub_bass(f_sub, duration=b_dur, attack_s=0.008, punch_start_hz=f_sub * 1.6, punch_ms=18.0)
        s_sig = lowpass_filter(s_sig, cutoff_hz=112.0, order=4)
        mix_into(ramp_sub, s_sig, b0, gain=0.62 + 0.05 * b_i, pan=0.0)

    # Filtered drum bridge + rising drum pickup/fill across the final 2 bars straight into Act VIII Bar 1
    sn_fill = synth_snare_rim(duration=0.19, tone_freq=212.0, rim_freq=900.0, seed=17690)
    sn_gated_ramp = (
        lowpass_filter(sn_gated, cutoff_hz=4200.0, order=3, sample_rate=SAMPLE_RATE)
        * np.float32(10.0 ** (-2.0 / 20.0))
    ).astype(np.float32)
    ramp_drum_ev = [
        StepEvent(0, k_sw, velocity=0.88),
        StepEvent(4, sn_gated_ramp, velocity=0.72),
        StepEvent(6, k_sw, velocity=0.68, condition="3:4"),
        StepEvent(6, k_sw, velocity=0.76, condition="4:4"),
        StepEvent(10, k_sw, velocity=0.84),
        StepEvent(12, sn_gated_ramp, velocity=0.78),
        # Rising filtered pickup fill across the final bar (Bar 32) straight into Act VIII Bar 1
        StepEvent(8, sn_fill, velocity=0.62, condition="4:4", pan=-0.12),
        StepEvent(10, sn_fill, velocity=0.70, condition="4:4", pan=0.10),
        StepEvent(12, sn_fill, velocity=0.80, condition="4:4", pan=-0.08),
        StepEvent(13, sn_fill, velocity=0.84, condition="4:4", pan=0.08),
        StepEvent(14, sn_fill, velocity=0.90, condition="4:4", pan=-0.05),
        StepEvent(15, sn_fill, velocity=0.98, condition="4:4", pan=0.05),
    ] + [
        StepEvent(st, hat_c, velocity=0.52 if st % 2 == 0 else 0.36, pan=(-0.18 if st % 2 == 0 else 0.18))
        for st in range(0, 16, 2)
    ]
    ramp_drums = _fit_buffer(ramp.render_events(ramp_drum_ev, steps_per_bar=16, seed=17680), ramp_n)
    split_r = bar_bounds[2] if len(bar_bounds) > 2 else ramp_n // 2
    split_r = min(ramp_n, max(0, split_r))
    if split_r > 0:
        ramp_drums[:split_r] = lowpass_filter(ramp_drums[:split_r], cutoff_hz=4500.0, order=2) * np.float32(0.45)
    if ramp_n > split_r:
        tail_d = ramp_drums[split_r:]
        tail_d = lowpass_sweep(tail_d, start_hz=2600.0, end_hz=14500.0, order=2)
        gain_rise = np.linspace(0.50, 0.94, tail_d.shape[0], dtype=np.float32)[:, np.newaxis]
        ramp_drums[split_r:] = (tail_d * gain_rise).astype(np.float32)

    pad_ramp_env = np.linspace(0.78, 0.68, ramp_n, dtype=np.float32)[:, np.newaxis]
    stems["drums_hybrid"][const_n:] = ramp_drums
    stems["sub_bass"][const_n:] = _fit_buffer(ramp_sub, ramp_n)
    stems["choir_pads"][const_n:] = lowpass_sweep(_fit_buffer(ramp_pad, ramp_n), 3200.0, 5600.0, order=2) * pad_ramp_env
    stems["strings_cello"][const_n:] = _fit_buffer(ramp_cello, ramp_n) * pad_ramp_env

    return stems


# ---------------------------------------------------------------------------
# Act VIII — Earth Return Finale (8:00–9:00, 116 BPM, Groovy 808 Finale -> Clean Hit)
# ---------------------------------------------------------------------------


def render_act8_earth_return() -> dict[str, np.ndarray]:  # pylint: disable=too-many-locals
    """Act VIII: 116 BPM groovy 808 finale with clean single-voice lead handoffs -> Bar 28 hit."""
    act = ACTS[7]
    total_n = act.end_sample - act.start_sample
    spb = samples_per_bar_for_bpm(act.bpm)
    bar_s = spb / float(SAMPLE_RATE)
    stems = _empty_act_stems(total_n)

    # Active groove spans Bars 1..27; Bar 28 Beat 1 lands one decisive chord hit + ~1.5s reverb tail
    groove_bars = min(27, act.const_bars - 1)
    groove_n = min(total_n, groove_bars * spb)

    # 1) Full 116 BPM electronic beat locked 1:1 to ACT8_808_EVENTS_4BAR
    k_fin = synth_kick(duration=0.26, start_freq=154.0, end_freq=45.0, drive=2.3)
    sn_fin = synth_snare_rim(duration=0.20, tone_freq=212.0, rim_freq=900.0, seed=18101)
    hat_c_rr = VelocityRoundRobinVoice(
        synth_hihat(duration=0.052, is_open=False, velocity=0.90, seed=18102),
        layers=4,
        pitch_cents=9.0,
        seed=18102,
    )
    hat_o = synth_hihat(duration=0.18, is_open=True, velocity=0.86, seed=18103)

    drums_4b = make_stereo_buffer(4 * spb)
    hat_ev: list[tuple[int, np.ndarray, float, float]] = []
    for b_i in range(4):
        b0 = b_i * spb
        if b_i == 2:
            kick_steps = ((0, 1.00), (3, 0.84), (6, 0.84), (10, 0.94))
        elif b_i % 2 == 1:
            kick_steps = ((0, 1.00), (6, 0.80), (10, 0.94), (14, 0.72))
        else:
            kick_steps = ((0, 1.00), (6, 0.80), (10, 0.94))
        for st_k, g_k in kick_steps:
            mix_into(drums_4b, k_fin, b0 + (st_k * spb) // 16, gain=g_k)
        mix_into(drums_4b, sn_fin, b0 + (4 * spb) // 16, gain=0.88)
        mix_into(drums_4b, sn_fin, b0 + (12 * spb) // 16, gain=0.94)

        grid = humanize_grid(list(range(16)), spb, swing=0.54, jitter_ms=1.5, seed=18110 + b_i)
        for st_idx, (off_s, vel) in enumerate(grid):
            if st_idx in (6, 14):
                hat_ev.append((b0 + off_s, hat_o, vel * 0.54, 0.20))
            else:
                hat_ev.append(
                    (b0 + off_s, hat_c_rr.hit(vel), vel * (0.50 if st_idx % 2 == 0 else 0.34), -0.18 if st_idx % 2 == 0 else 0.18)
                )

    drums_4b += render_choke_group(hat_ev, 4 * spb, choke_fade_ms=4.0)
    drums_4b = transient_shaper(drums_4b, attack_boost=0.30, sustain_cut=0.18)
    drums_4b = parallel_drum_glue(drums_4b, threshold_db=-17.0, ratio=4.0, wet=0.32)
    drums_full = make_stereo_buffer(total_n)
    drums_full[:groove_n] = _tile_to_length(drums_4b, groove_n)

    # Tight 2-beat snare turnaround fill at the end of Bar 27 leading straight into Bar 28 resolution hit
    b27_fill0 = max(0, groove_n - spb // 2)
    for f_i, vel_f in enumerate((0.68, 0.78, 0.86, 0.96)):
        mix_into(drums_full, sn_fin, b27_fill0 + (f_i * spb) // 8, gain=vel_f, pan=-0.12 + 0.08 * f_i)

    # 2) Rich-grit (4.0..5.0) sunset-style D-Minor 808 driving Bars 1..27 + clean tucked mid_bass accents
    bass808_4b = render_dminor_grungy_808_4bar(spb, ACT8_808_EVENTS_4BAR)
    sub_full = make_stereo_buffer(total_n)
    sub_full[:groove_n] = _tile_to_length(bass808_4b, groove_n)

    fm_4b = make_stereo_buffer(4 * spb)
    for b_i in range(4):
        root_m = note_to_midi(CORE_BASS_ROOTS[b_i]) + 24
        for idx_f, (st, semi_off, d_st, vel) in enumerate(((4, 7, 1.2, 0.72), (12, 0, 1.2, 0.76))):
            s0 = b_i * spb + (st * spb) // 16
            dur_s = max(0.12, (d_st * spb) / (16.0 * SAMPLE_RATE))
            cand_m = root_m + semi_off
            if cand_m % 12 not in (0, 2, 4, 5, 7, 9, 10):
                cand_m -= 1
            fm_sig = synth_fm_bass(
                midi_to_freq(cand_m),
                duration=dur_s,
                mod_index=2.3,
                cutoff_hz=2000.0,
                sub_mix=0.0,
                velocity=vel,
                seed=18200 + b_i * 19 + idx_f,
            )
            fm_sig = highpass_filter(fm_sig, cutoff_hz=320.0, order=2)
            mix_into(fm_4b, fm_sig, s0, gain=0.22, pan=0.0)
    fm_full = make_stereo_buffer(total_n)
    fm_full[:groove_n] = _tile_to_length(fm_4b, groove_n)

    # 3) Clean voice separation (zero upright piano, zero triple-voice unisons):
    #    - One primary lead voice on MERIDIAN_MOTIF_EVENTS at a time:
    #        Bars 1..8:   solo synth_pulse_duty_lead
    #        Bars 9..16:  solo filtered synth_80s_polysynth lead
    #        Bars 17..27: 2-bar call-and-response handoff (pulse Bars 0-1, polysynth Bars 2-3)
    lead_pulse_4b = make_stereo_buffer(4 * spb)
    lead_poly_4b = make_stereo_buffer(4 * spb)
    lead_callresp_4b = make_stereo_buffer(4 * spb)
    for idx_m, (b_off, st, n_name, d_st, vel) in enumerate(MERIDIAN_MOTIF_EVENTS):
        s0 = b_off * spb + (st * spb) // 16
        dur_s = max(0.22, (d_st * spb) / (16.0 * SAMPLE_RATE))
        f_hi = freq_of(n_name)
        l_pulse = synth_pulse_duty_lead(
            f_hi,
            duration=dur_s,
            duty=0.25,
            duty_end=0.50,
            vibrato_depth=0.0052,
            brightness_hz=6800.0,
            velocity=vel * 0.88,
            seed=18500 + idx_m,
        )
        l_poly = synth_80s_polysynth([f_hi], duration=dur_s, velocity=vel * 0.80)
        l_poly = highpass_filter(l_poly, cutoff_hz=300.0, order=2)
        l_poly = lowpass_filter(l_poly, cutoff_hz=4200.0, order=2)
        mix_into(lead_pulse_4b, l_pulse, s0, gain=0.62, pan=0.10)
        mix_into(lead_poly_4b, l_poly, s0, gain=0.68, pan=-0.10)
        if b_off < 2:
            mix_into(lead_callresp_4b, l_pulse, s0, gain=0.62, pan=0.10)
        else:
            mix_into(lead_callresp_4b, l_poly, s0, gain=0.68, pan=-0.10)

    lead_pulse_4b = effect_dotted_delay(lead_pulse_4b, bpm=float(act.bpm), mix=0.24, feedback=0.34, cutoff_hz=3000.0)
    lead_poly_4b = effect_dotted_delay(lead_poly_4b, bpm=float(act.bpm), mix=0.24, feedback=0.34, cutoff_hz=2800.0)
    lead_callresp_4b = effect_dotted_delay(lead_callresp_4b, bpm=float(act.bpm), mix=0.24, feedback=0.34, cutoff_hz=3000.0)

    lead_full = make_stereo_buffer(total_n)
    b8_n = min(groove_n, 8 * spb)
    b16_n = min(groove_n, 16 * spb)
    if b8_n > 0:
        lead_full[:b8_n] = _tile_to_length(lead_pulse_4b, b8_n)
    if b16_n > b8_n:
        lead_full[b8_n:b16_n] = _tile_aligned_from(lead_poly_4b, b16_n, b8_n)[b8_n:b16_n]
    if groove_n > b16_n:
        lead_full[b16_n:groove_n] = _tile_aligned_from(lead_callresp_4b, groove_n, b16_n)[b16_n:groove_n]

    # Secondary bell counter-line strictly in MERIDIAN_MOTIF_EVENTS open rests, octave-separated in C4..A4
    counter_4b = make_stereo_buffer(4 * spb)
    for idx_k, (b_off, st, n_name, d_st, vel) in enumerate(ACT8_COUNTER_BELL_4BAR):
        s0 = b_off * spb + (st * spb) // 16
        dur_s = max(0.20, (d_st * spb) / (16.0 * SAMPLE_RATE))
        b_cnt = synth_opl_fm_bell(
            freq_of(n_name),
            duration=min(0.32, dur_s),
            mod_index=2.4,
            brightness_hz=7600.0,
            velocity=vel,
            seed=18450 + idx_k,
        )
        mix_into(counter_4b, b_cnt, s0, gain=0.42, pan=-0.24 if idx_k % 2 == 0 else 0.24)
    counter_4b = effect_dotted_delay(counter_4b, bpm=float(act.bpm), mix=0.18, feedback=0.26, cutoff_hz=2800.0)
    keys_full = make_stereo_buffer(total_n)
    keys_full[:groove_n] = _tile_to_length(counter_4b, groove_n)

    # 4) Warm, filtered sustained synth_supersaw_pad bed (ducked gently by kick in song.py)
    pad_4b = make_stereo_buffer(4 * spb)
    for b_i in range(4):
        ss = synth_supersaw_pad(
            _chord_freqs(CORE_CHORD_VOICINGS, b_i),
            duration=bar_s + 0.14,
            detune_cents=18.0,
            stereo_spread=0.86,
            start_cutoff_hz=680.0,
            peak_cutoff_hz=2600.0,
            end_cutoff_hz=1500.0,
            filter_attack_s=0.38,
            attack_s=0.14,
            release_s=0.22,
            sub_mix=0.0,
            velocity=0.80,
            seed=18400 + b_i,
        )
        mix_into(pad_4b, ss, b_i * spb, gain=0.40)
    pad_4b = highpass_filter(pad_4b, cutoff_hz=240.0, order=2)
    pads_full = make_stereo_buffer(total_n)
    pads_full[:groove_n] = _tile_to_length(pad_4b, groove_n)

    # 5) Cello (Bars 9..27) in clean low-mid register w/ offset step-2 entry & gentle legato motion
    cello_4b = make_stereo_buffer(4 * spb)
    cello_phrases = (
        (0, "D3", "E3"),
        (1, "Bb2", "D3"),
        (2, "C3", "F3"),
        (3, "G2", "A2"),
    )
    for b_i, n_first, n_second in cello_phrases:
        s_a = b_i * spb + (2 * spb) // 16
        s_b = b_i * spb + (10 * spb) // 16
        c_a = synth_cello_legato(
            freq_of(n_first),
            duration=(8.0 * spb) / (16.0 * SAMPLE_RATE),
            bow_pressure=0.56,
            attack_s=0.22,
            release_s=0.16,
            velocity=0.78,
            seed=18600 + b_i * 2,
        )
        c_b = synth_cello_legato(
            freq_of(n_second),
            duration=(6.0 * spb) / (16.0 * SAMPLE_RATE),
            bow_pressure=0.58,
            slide_from_freq=freq_of(n_first),
            glide_ms=70.0,
            attack_s=0.12,
            release_s=0.18,
            velocity=0.80,
            seed=18601 + b_i * 2,
        )
        mix_into(cello_4b, c_a, s_a, gain=0.48, pan=-0.16)
        mix_into(cello_4b, c_b, s_b, gain=0.46, pan=-0.16)
    cello_4b = highpass_filter(cello_4b, cutoff_hz=135.0, order=2)
    cello_4b = lowpass_filter(cello_4b, cutoff_hz=1850.0, order=2)

    cello_full = make_stereo_buffer(total_n)
    cello_enter = min(groove_n, 8 * spb)
    if groove_n > cello_enter:
        cello_full[cello_enter:groove_n] = _tile_aligned_from(cello_4b, groove_n, cello_enter)[cello_enter:groove_n]

    # 6) Decisive Bar 28 Resolution Hit: synth_supersaw_pad + cello low D + synth_grungy_808 D1
    #    with a clean short ~1.5s reverb tail landing decisively inside 9:00.0
    hit_s0 = groove_n
    rem_n = total_n - hit_s0
    if rem_n > int(0.4 * SAMPLE_RATE):
        mix_into(drums_full, k_fin, hit_s0, gain=1.05)
        mix_into(drums_full, sn_fin, hit_s0, gain=0.86)

        sub_hit = synth_grungy_808(freq_of("D1"), duration=1.55, grit=4.0, sample_rate=SAMPLE_RATE)
        mix_into(sub_full, sub_hit, hit_s0, gain=0.98, pan=0.0)

        hit_pad = synth_supersaw_pad(
            [freq_of(n) for n in ("D3", "F3", "A3", "C4", "E4")],
            duration=1.10,
            detune_cents=18.0,
            start_cutoff_hz=2600.0,
            peak_cutoff_hz=4400.0,
            end_cutoff_hz=1100.0,
            filter_attack_s=0.07,
            attack_s=0.02,
            release_s=0.50,
            sub_mix=0.0,
            velocity=0.92,
            seed=18750,
        )
        hit_pad_buf = make_stereo_buffer(rem_n)
        mix_into(hit_pad_buf, hit_pad, 0, gain=0.64)
        hit_pad_buf = stereo_reverb_swell(hit_pad_buf, wet_curve=0.38, feedback=0.72, damp=0.48)

        c_fin = synth_cello_legato(
            freq_of("D3"),
            duration=1.40,
            bow_pressure=0.64,
            attack_s=0.05,
            release_s=0.50,
            velocity=0.88,
            seed=18760,
        )
        c_fin = highpass_filter(c_fin, cutoff_hz=125.0, order=2)
        c_fin_buf = make_stereo_buffer(rem_n)
        mix_into(c_fin_buf, c_fin, 0, gain=0.62, pan=0.0)
        c_fin_buf = stereo_reverb_swell(c_fin_buf, wet_curve=0.28, feedback=0.68, damp=0.50)

        # Short ~1.5s reverb tail envelope (0.40s chord hold + 1.50s raised-cosine tail -> clean silence)
        tail_env = np.zeros(rem_n, dtype=np.float32)
        t_hold = min(rem_n, int(round(0.40 * SAMPLE_RATE)))
        t_decay = min(max(2, rem_n - t_hold), int(round(1.50 * SAMPLE_RATE)))
        tail_env[:t_hold] = 1.0
        u_d = np.linspace(0.0, 1.0, t_decay, dtype=np.float32)
        tail_env[t_hold : t_hold + t_decay] = (0.5 * (1.0 + np.cos(np.pi * u_d))) ** 1.45

        pads_full[hit_s0:] += hit_pad_buf * tail_env[:, np.newaxis]
        cello_full[hit_s0:] += c_fin_buf * tail_env[:, np.newaxis]
        sub_full[hit_s0:] *= tail_env[:, np.newaxis]
        drums_full[hit_s0:] *= tail_env[:, np.newaxis]

    # Guarantee exact digital silence over final 120 ms
    zero_tail = min(total_n, int(round(0.12 * SAMPLE_RATE)))
    for buf in (drums_full, sub_full, fm_full, keys_full, cello_full, lead_full, pads_full):
        buf[-zero_tail:] = 0.0

    stems["drums_hybrid"] = drums_full
    stems["sub_bass"] = sub_full
    stems["mid_bass"] = fm_full
    stems["keys_plucks"] = keys_full
    stems["strings_cello"] = cello_full
    stems["lead_hooks"] = lead_full
    stems["choir_pads"] = pads_full

    return stems


def combine_bass_bus(
    sub_bass: np.ndarray,
    mid_bass: np.ndarray,
    drive: float | np.ndarray = 1.42,
) -> np.ndarray:
    """Combine mono <120 Hz sub_bass and mid_bass via bus_soft_clip & stereo_width_sculpt."""
    sub_mono = stereo_width_sculpt(
        to_stereo(sub_bass), sub_mono_hz=120.0, mid_width=0.0, high_width=0.0
    )
    mid_clean = highpass_filter(to_stereo(mid_bass), cutoff_hz=118.0, order=2)
    glued = bus_soft_clip(sub_mono, mid_clean, sub_gain=1.32, mid_gain=0.62, drive=drive)
    return stereo_width_sculpt(glued, sub_mono_hz=120.0, mid_width=1.08, high_width=1.18)


def apply_master_bus(
    raw_mix: np.ndarray,
    target_dbfs: float = -1.0,
) -> tuple[np.ndarray, float]:
    """Master bus glue: strictly mono < 120 Hz, soft_clip glue, normalize to target_dbfs."""
    sculpted = stereo_width_sculpt(
        to_stereo(raw_mix), sub_mono_hz=120.0, mid_width=1.06, high_width=1.14
    )
    glued = soft_clip(sculpted, drive=1.18)
    peak = float(np.max(np.abs(glued)))
    target_lin = 10.0 ** (float(target_dbfs) / 20.0)
    scale = (target_lin / peak) if peak > 1e-6 else 1.0
    master = (glued * np.float32(scale)).astype(np.float32)
    return master, float(scale)


__all__ = [
    "ACT1_BRIDGE_BARS",
    "ACT1_COUNTER_ARP_4BAR",
    "ACT1_DIRTY_BASS_EVENTS_8BAR",
    "ACT1_HOOK_4BAR",
    "ACT1_HOOK_B_4BAR",
    "ACT2_CELLO_COUNTER_4BAR",
    "ACT2_KALIMBA_B_4BAR",
    "ACT2_KALIMBA_ECHO_4BAR",
    "ACT3_LEAD_MELODY_8BAR",
    "ACT3_LEAD_MELODY_B_8BAR",
    "ACT5_COWBELL_B_4BAR",
    "ACT5_MICRO_BREAKDOWNS",
    "ACT6_BELL_COUNTER_4BAR",
    "ACT6_LIQUID_TOPLINE_4BAR",
    "ACT7_MELODY_B_8BAR",
    "ACT7_SNARE_LIFT_WINDOWS",
    "ACT7_SNARE_SWAP_BARS",
    "ACT8_808_EVENTS_4BAR",
    "ACT8_COUNTER_BELL_4BAR",
    "MERIDIAN_MOTIF_EVENTS",
    "apply_act1_to_act2_bridge",
    "apply_master_bus",
    "combine_bass_bus",
    "process_act7_gated_snare_bus",
    "render_act1_dirty_reese_8bar",
    "render_act1_mist_piano",
    "render_act2_desert_pulse",
    "render_act3_kinetic_house",
    "render_act4_glass_cathedral",
    "render_act5_abyssal_phonk",
    "render_act6_liquid_dnb",
    "render_act7_golden_climax",
    "render_act8_earth_return",
    "render_dminor_grungy_808_4bar",
    "smooth_act7_gated_snare_hit",
]
