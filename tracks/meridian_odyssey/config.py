# SPDX-License-Identifier: CC-BY-SA-4.0
# Copyright 2026 Dustin Massop
"""Meridian Odyssey config: 9:00 (540.00s) 8-act cross-tempo timeline & D Minor/Dorian harmony."""
# pylint: disable=line-too-long,disallowed-name,too-many-locals

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from config import (
    SAMPLE_RATE,
    build_scale_table,
    format_timestamp,
    midi_to_freq,
    note_to_freq,
    note_to_midi,
    track_map_path,
    track_master_ogg,
    track_output_dir,
)
from groovebox import HarmonyTrack, TempoBridgeRamp

TRACK_ID: str = "meridian_odyssey"
TRACK_NAME: str = "meridian_odyssey"
TRACK_TITLE: str = "Meridian Odyssey (9:00 Multi-Tempo Modern-Hybrid)"

BEATS_PER_BAR: int = 4
ROOT_NOTE: str = "D"
SCALE: str = "dorian_minor"

# Reference nominal BPM (Act I & VIII anchor); actual tempo flows across 96..172 BPM
BPM: int = 116
SAMPLES_PER_BEAT: int = (SAMPLE_RATE * 60) // BPM
SAMPLES_PER_BAR: int = SAMPLES_PER_BEAT * BEATS_PER_BAR

# Exact 9:00.00 runtime (540.0000 seconds)
TOTAL_DURATION_SECONDS: float = 540.0
TOTAL_SAMPLES: int = int(round(TOTAL_DURATION_SECONDS * SAMPLE_RATE))  # 23,814,000 samples

# 7 distinct layers (+ combined stem_bass.ogg exported under --stems)
TRACK_NAMES: tuple[str, ...] = (
    "drums_hybrid",
    "sub_bass",
    "mid_bass",
    "keys_plucks",
    "strings_cello",
    "lead_hooks",
    "choir_pads",
)

OUTPUT_DIR: Path = track_output_dir(TRACK_ID)
MASTER_OGG_PATH: Path = track_master_ogg(TRACK_ID)
ARRANGEMENT_MAP_PATH: Path = track_map_path(TRACK_ID)


def samples_per_bar_for_bpm(bpm: int) -> int:
    """Return exact integer samples per 4/4 bar for an integer BPM."""
    if bpm == 96:
        return 110250  # Exact 2.5000s/bar at 44100 Hz
    return ((SAMPLE_RATE * 60) // int(bpm)) * BEATS_PER_BAR


def samples_per_beat_for_bpm(bpm: int) -> int:
    """Return exact integer samples per beat for an integer BPM."""
    return (SAMPLE_RATE * 60) // int(bpm)


@dataclass(frozen=True)
class ActSpec:  # pylint: disable=too-many-instance-attributes
    """Timing, tempo, energy & biome metadata for one act of Meridian Odyssey."""

    index: int
    name: str
    biome: str
    energy: str
    bpm: int
    const_bars: int
    ramp_bars: int
    ramp_start_bpm: int
    ramp_end_bpm: int
    start_bar: int
    end_bar: int
    start_sample: int
    ramp_start_sample: int
    end_sample: int
    transition_desc: str

    @property
    def total_bars(self) -> int:
        """Total bars in this act (constant + transition bridge)."""
        return self.const_bars + self.ramp_bars

    @property
    def start_sec(self) -> float:
        """Act start timestamp in seconds."""
        return self.start_sample / float(SAMPLE_RATE)

    @property
    def end_sec(self) -> float:
        """Act end timestamp in seconds."""
        return self.end_sample / float(SAMPLE_RATE)

    @property
    def ramp_start_sec(self) -> float:
        """Transition ramp start timestamp in seconds."""
        return self.ramp_start_sample / float(SAMPLE_RATE)


@dataclass(frozen=True)
class BarTiming:
    """Exact sample boundaries and local BPM for a single 1-based bar in the timeline."""

    bar: int
    act_index: int
    bpm: float
    is_ramp: bool
    start_sample: int
    end_sample: int

    @property
    def start_sec(self) -> float:
        """Bar start timestamp in seconds."""
        return self.start_sample / float(SAMPLE_RATE)

    @property
    def end_sec(self) -> float:
        """Bar end timestamp in seconds."""
        return self.end_sample / float(SAMPLE_RATE)


_ACT_BLUEPRINTS: tuple[tuple[str, str, str, int, int, int, int, int, str], ...] = (
    (
        "Act I: Mist & Felt Piano",
        "misty_forest",
        "Soft",
        96,
        19,
        8,
        96,
        116,
        "TempoBridgeRamp 96->116 BPM over final 8 bars w/ muffled dusty kick fade-in",
    ),
    (
        "Act II: Deep Desert Pulse",
        "red_canyon",
        "Medium-Chill",
        116,
        30,
        4,
        116,
        128,
        "4-bar effect_reverse_swell + LockState HPF sweep + CrossfadeStemBus into 4-on-the-floor",
    ),
    (
        "Act III: Kinetic House / Big Beat Lift",
        "glacial_peak",
        "Hard",
        128,
        34,
        0,
        128,
        128,
        "Bar-end effect_beat_repeat + effect_tape_stop into silence",
    ),
    (
        "Act IV: Glass Cathedral Breakdown",
        "kelp_ocean",
        "Very Soft",
        104,
        22,
        8,
        104,
        140,
        "ProbabilityFillGrid 1/16->1/32 fill + TempoBridgeRamp 104->140 BPM",
    ),
    (
        "Act V: Abyssal Bass & Phonk Surge",
        "volcanic_coast",
        "Very Hard",
        140,
        36,
        8,
        140,
        172,
        "Layered CrossfadeStemBus 140->172 BPM bridge w/ filtered Reese drone, choir, DnB riser & Act VI piano preview",
    ),
    (
        "Act VI: Liquid Sky DnB",
        "biolum_rainforest",
        "Fast & Smooth",
        172,
        44,
        4,
        86,
        112,
        "lowpass_sweep into 86 BPM half-time drop + TempoBridgeRamp 86->112 BPM",
    ),
    (
        "Act VII: Golden-Hour Synthwave / Future Bass",
        "highland_savanna",
        "Loud & Triumphant",
        112,
        28,
        4,
        112,
        96,
        "Progressive LockState mute-out over final 8 bars + TempoBridgeRamp 112->96 BPM",
    ),
    (
        "Act VIII: Earth Return Outro",
        "pacific_coast_return",
        "Very Soft",
        96,
        24,
        0,
        96,
        96,
        "Piano, nylon guitar, subtle sub/brushed pulse & warm stereo_reverb_swell pad fading to silence at 9:00.0",
    ),
)


def _build_timeline() -> tuple[tuple[ActSpec, ...], tuple[BarTiming, ...]]:
    """Construct exact sample-accurate ActSpec and BarTiming schedules totaling 540.0000s."""
    acts: list[ActSpec] = []
    bars: list[BarTiming] = []
    cur_sample = 0
    cur_bar = 1

    for idx, (
        name,
        biome,
        energy,
        bpm,
        const_bars,
        ramp_bars,
        r_start,
        r_end,
        trans_desc,
    ) in enumerate(_ACT_BLUEPRINTS):
        act_s0 = cur_sample
        act_b0 = cur_bar
        spb = samples_per_bar_for_bpm(bpm)

        for _ in range(const_bars):
            b_s0 = cur_sample
            b_s1 = min(TOTAL_SAMPLES, cur_sample + spb)
            bars.append(
                BarTiming(
                    bar=cur_bar,
                    act_index=idx,
                    bpm=float(bpm),
                    is_ramp=False,
                    start_sample=b_s0,
                    end_sample=b_s1,
                )
            )
            cur_sample = b_s1
            cur_bar += 1

        ramp_s0 = cur_sample
        if ramp_bars > 0:
            ramp = TempoBridgeRamp(r_start, r_end, ramp_bars, curve="cosine", sample_rate=SAMPLE_RATE)
            bounds = ramp.bar_sample_boundaries()
            for rb_i in range(ramp_bars):
                b_s0 = min(TOTAL_SAMPLES, ramp_s0 + bounds[rb_i])
                b_s1 = min(TOTAL_SAMPLES, ramp_s0 + bounds[rb_i + 1])
                mid_t = 0.5 * (
                    ramp.time_for_phase(float(rb_i * BEATS_PER_BAR))
                    + ramp.time_for_phase(float((rb_i + 1) * BEATS_PER_BAR))
                )
                bars.append(
                    BarTiming(
                        bar=cur_bar,
                        act_index=idx,
                        bpm=round(ramp.bpm_at(mid_t), 2),
                        is_ramp=True,
                        start_sample=b_s0,
                        end_sample=b_s1,
                    )
                )
                cur_bar += 1
            cur_sample = min(TOTAL_SAMPLES, ramp_s0 + ramp.total_samples)

        # Ensure final act ends cleanly at exact TOTAL_SAMPLES (540.0000s)
        if idx == len(_ACT_BLUEPRINTS) - 1:
            cur_sample = TOTAL_SAMPLES
            if bars:
                last = bars[-1]
                bars[-1] = BarTiming(
                    bar=last.bar,
                    act_index=last.act_index,
                    bpm=last.bpm,
                    is_ramp=last.is_ramp,
                    start_sample=last.start_sample,
                    end_sample=TOTAL_SAMPLES,
                )

        acts.append(
            ActSpec(
                index=idx,
                name=name,
                biome=biome,
                energy=energy,
                bpm=bpm,
                const_bars=const_bars,
                ramp_bars=ramp_bars,
                ramp_start_bpm=r_start,
                ramp_end_bpm=r_end,
                start_bar=act_b0,
                end_bar=cur_bar - 1,
                start_sample=act_s0,
                ramp_start_sample=ramp_s0,
                end_sample=cur_sample,
                transition_desc=trans_desc,
            )
        )

    return tuple(acts), tuple(bars)


ACTS, BAR_TIMINGS = _build_timeline()
TOTAL_BARS: int = len(BAR_TIMINGS)

# D Minor / Dorian + F Lydian / D Phrygian modal pitch table
D_MINOR_SCALE: dict[str, float] = build_scale_table(
    "D", "natural_minor", min_octave=1, max_octave=6, prefer_flats=True
)
D_DORIAN_SCALE: dict[str, float] = build_scale_table(
    "D", "dorian", min_octave=1, max_octave=6, prefer_flats=True
)
D_PHRYGIAN_SCALE: dict[str, float] = build_scale_table(
    "D", "phrygian", min_octave=1, max_octave=6, prefer_flats=True
)
COMBINED_SCALE: dict[str, float] = {**D_MINOR_SCALE, **D_DORIAN_SCALE, **D_PHRYGIAN_SCALE}

# Core progression: Dm9 -> Bbmaj7 -> Fmaj9 -> Csus4
CORE_CHORD_VOICINGS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("Dm9", ("D3", "F3", "A3", "C4", "E4")),
    ("Bbmaj7", ("Bb2", "D3", "F3", "A3", "C4")),
    ("Fmaj9", ("F2", "A2", "C3", "E3", "G3")),
    ("Csus4", ("C3", "F3", "G3", "C4", "D4")),
)

# Occasional F Lydian lift (Act III / VII golden shimmer)
LYDIAN_CHORD_VOICINGS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("Dm9", ("D3", "F3", "A3", "C4", "E4")),
    ("Bbmaj7#11", ("Bb2", "D3", "F3", "A3", "E4")),
    ("Fmaj9#11", ("F2", "A2", "C3", "E3", "B3")),
    ("Csus4", ("C3", "F3", "G3", "C4", "D4")),
)

# Occasional D Phrygian dark tension (Act V Abyssal Bass & Phonk Surge)
PHRYGIAN_CHORD_VOICINGS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("Dm(b9)", ("D3", "Eb3", "F3", "A3", "C4")),
    ("Ebmaj7", ("Eb2", "G2", "Bb2", "D3", "F3")),
    ("Bbmaj7", ("Bb2", "D3", "F3", "A3", "C4")),
    ("Asus4", ("A2", "D3", "E3", "G3", "A3")),
)

# Pure mono sub-bass roots strictly in 36-66 Hz golden club range (< 110 Hz)
CORE_BASS_ROOTS: tuple[str, ...] = ("D1", "Bb1", "F1", "C2")
PHRYGIAN_BASS_ROOTS: tuple[str, ...] = ("D1", "Eb1", "Bb1", "A1")


def build_harmony_track() -> HarmonyTrack:
    """Build the 273-bar D Minor / Dorian HarmonyTrack with F Lydian & D Phrygian lifts."""
    scale_notes = ("D", "Eb", "E", "F", "G", "A", "Bb", "B", "C")
    spans: list[tuple[int, int, str, tuple[str, ...]]] = []
    act5 = ACTS[4]
    act7 = ACTS[6]
    act3 = ACTS[2]

    for bt in BAR_TIMINGS:
        bar_num = bt.bar
        act_local = ACTS[bt.act_index]
        chord_idx = (bar_num - act_local.start_bar) % 4
        if act5.start_bar <= bar_num <= act5.end_bar:
            c_name, c_notes = PHRYGIAN_CHORD_VOICINGS[chord_idx]
        elif (act3.start_bar <= bar_num <= act3.end_bar and ((bar_num - act3.start_bar) // 4) % 2 == 1) or (
            act7.start_bar <= bar_num <= act7.end_bar and ((bar_num - act7.start_bar) // 4) % 2 == 1
        ):
            c_name, c_notes = LYDIAN_CHORD_VOICINGS[chord_idx]
        else:
            c_name, c_notes = CORE_CHORD_VOICINGS[chord_idx]
        spans.append((bar_num, bar_num, c_name, c_notes))
    return HarmonyTrack.from_progression(spans, scale_notes)


HARMONY_TRACK: HarmonyTrack = build_harmony_track()


def freq_of(note_name: str) -> float:
    """Resolve frequency in Hz for a note name."""
    if note_name in COMBINED_SCALE:
        return COMBINED_SCALE[note_name]
    return note_to_freq(note_name)


def bar_to_sample(bar_index: int) -> int:
    """Convert a 0-based bar index [0..TOTAL_BARS] to exact sample offset."""
    idx = int(bar_index)
    if idx <= 0:
        return 0
    if idx >= TOTAL_BARS:
        return TOTAL_SAMPLES
    return BAR_TIMINGS[idx].start_sample


def bar_to_seconds(bar_index: int) -> float:
    """Convert a 0-based bar index to exact timestamp in seconds."""
    return bar_to_sample(bar_index) / float(SAMPLE_RATE)


def step_to_sample(step: int, steps_per_bar: int = 16, bpm: int = BPM) -> int:
    """Convert a step index to exact integer sample offset within a bar at ``bpm``."""
    spb = samples_per_bar_for_bpm(bpm)
    return (int(step) * spb) // int(steps_per_bar)


def step_duration_s(steps: float, steps_per_bar: int = 16, bpm: int = BPM) -> float:
    """Convert a fractional step span to duration in seconds at ``bpm``."""
    spb = samples_per_bar_for_bpm(bpm)
    return (float(steps) * spb) / float(steps_per_bar * SAMPLE_RATE)


__all__ = [
    "ACTS",
    "ARRANGEMENT_MAP_PATH",
    "ActSpec",
    "BAR_TIMINGS",
    "BEATS_PER_BAR",
    "BPM",
    "BarTiming",
    "COMBINED_SCALE",
    "CORE_BASS_ROOTS",
    "CORE_CHORD_VOICINGS",
    "D_DORIAN_SCALE",
    "D_MINOR_SCALE",
    "D_PHRYGIAN_SCALE",
    "HARMONY_TRACK",
    "LYDIAN_CHORD_VOICINGS",
    "MASTER_OGG_PATH",
    "OUTPUT_DIR",
    "PHRYGIAN_BASS_ROOTS",
    "PHRYGIAN_CHORD_VOICINGS",
    "ROOT_NOTE",
    "SAMPLE_RATE",
    "SAMPLES_PER_BAR",
    "SAMPLES_PER_BEAT",
    "SCALE",
    "TOTAL_BARS",
    "TOTAL_DURATION_SECONDS",
    "TOTAL_SAMPLES",
    "TRACK_ID",
    "TRACK_NAME",
    "TRACK_NAMES",
    "TRACK_TITLE",
    "bar_to_sample",
    "bar_to_seconds",
    "build_harmony_track",
    "format_timestamp",
    "freq_of",
    "midi_to_freq",
    "note_to_freq",
    "note_to_midi",
    "samples_per_bar_for_bpm",
    "samples_per_beat_for_bpm",
    "step_duration_s",
    "step_to_sample",
]
