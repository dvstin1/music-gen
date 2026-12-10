# SPDX-License-Identifier: CC-BY-SA-4.0
# Copyright 2026 Dustin Massop
"""Thunder Surge shared configuration for Normal, Slowed & Ultra Slowed Agro Phonk variants."""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Optional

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
from groovebox import HarmonyTrack

BEATS_PER_BAR: int = 4
BASE_BPM: int = 144
BASE_TOTAL_BARS: int = 52
ROOT_NOTE: str = "D"
SCALE: str = "phrygian"

# 7 distinct Agro Phonk layers (+ combined bus_soft_clip stem_bass.ogg)
TRACK_NAMES: tuple[str, ...] = (
    "drums_agro",
    "perc_industrial",
    "sub_bass",
    "reese_mid",
    "lead_melody",
    "cowbell_lead",
    "dark_choir_synth",
)

# D Phrygian pitch table (D, Eb, F, G, A, Bb, C across octaves 1-6)
# Plus Ab (tritone) and C# (leading tone) for menacing portamento/A7sus4(b9) tensions
D_PHRYGIAN_SCALE: dict[str, float] = build_scale_table(
    "D", "phrygian", min_octave=1, max_octave=6, prefer_flats=True
)
for _oct in range(1, 7):
    D_PHRYGIAN_SCALE[f"Ab{_oct}"] = note_to_freq(f"Ab{_oct}")
    D_PHRYGIAN_SCALE[f"G#{_oct}"] = note_to_freq(f"G#{_oct}")
    D_PHRYGIAN_SCALE[f"C#{_oct}"] = note_to_freq(f"C#{_oct}")

# Exact integer timing at 144 BPM: 44100 * 60 // 144 == 18375 samples/beat, 73500 samples/bar
_SPB_144: int = (SAMPLE_RATE * 60) // BASE_BPM  # 18375
_BAR_144: int = _SPB_144 * BEATS_PER_BAR  # 73500

# Resampled +4 st chorus speed factor (2**(4/12))
CHORUS_SPEED_FACTOR: float = 2.0 ** (4.0 / 12.0)

# Menacing D Phrygian 4-bar harmonic cycle: Dm -> Ebmaj7 -> Cm7 -> A7sus4(b9)
CHORD_PROGRESSION: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("Dm", ("D3", "F3", "A3", "D4", "F4")),
    ("Ebmaj7", ("Eb3", "G3", "Bb3", "D4", "G4")),
    ("Cm7", ("C3", "Eb3", "G3", "Bb3", "D4")),
    ("A7sus4(b9)", ("A2", "D3", "E3", "G3", "Bb3")),
)

# Normalized peak ceiling (-0.7 dBFS)
MASTER_PEAK_DBFS: float = -0.7
MASTER_PEAK_LINEAR: float = round(10.0 ** (MASTER_PEAK_DBFS / 20.0), 5)  # 0.92257


def build_harmony_track(total_bars: int = BASE_TOTAL_BARS) -> HarmonyTrack:
    """Build a HarmonyTrack locking leads & choir chops to Dm->Ebmaj7->Cm7->A7sus4(b9)."""
    bar_chords: list[tuple[int, int, str, tuple[str, ...]]] = []
    for idx in range(total_bars):
        bar_num = idx + 1
        chord_name, tones = CHORD_PROGRESSION[idx % len(CHORD_PROGRESSION)]
        bar_chords.append((bar_num, bar_num, chord_name, tones))
    return HarmonyTrack.from_progression(
        bar_chords,
        scale_tones=("D", "Eb", "F", "G", "A", "Bb", "C"),
    )


@dataclass(frozen=True)
class VariantConfig:  # pylint: disable=too-many-instance-attributes
    """Exact timing, varispeed, and sonic profile for one Thunder Surge variant."""

    track_id: str
    title: str
    variant_key: str
    base_bpm: int
    total_bars: int
    base_samples_per_beat: int
    base_samples_per_bar: int
    speed_ratio: float = 1.0
    reverb_wet: float = 0.0
    reverb_feedback: float = 0.84
    reverb_damp: float = 0.42
    wobble_depth: float = 0.0
    flutter_depth: float = 0.0
    tail_seconds: float = 0.0
    varispeed_lowpass_hz: Optional[float] = None

    @property
    def effective_bpm(self) -> float:
        """Effective playback BPM after DJ varispeed scaling."""
        return round(self.base_bpm * self.speed_ratio, 2)

    @property
    def pitch_shift_semitones(self) -> float:
        """Exact linked varispeed pitch shift in semitones."""
        return round(12.0 * math.log2(self.speed_ratio), 2)

    @property
    def base_total_samples(self) -> int:
        """Exact sample count before varispeed resampling."""
        return self.base_samples_per_bar * self.total_bars

    @property
    def stretched_body_samples(self) -> int:
        """Exact sample count of the varispeed-resampled musical body."""
        if abs(self.speed_ratio - 1.0) < 1e-6:
            return self.base_total_samples
        return max(1, int(round(self.base_total_samples / float(self.speed_ratio))))

    @property
    def tail_samples(self) -> int:
        """Exact extra reverb tail sample count appended during varispeed rendering."""
        return max(0, int(round(max(0.0, float(self.tail_seconds)) * float(SAMPLE_RATE))))

    @property
    def total_samples(self) -> int:
        """Exact final rendered master sample count."""
        return self.stretched_body_samples + self.tail_samples

    @property
    def samples_per_beat(self) -> int:
        """Effective integer samples per beat in the rendered output."""
        return int(round(self.base_samples_per_beat / float(self.speed_ratio)))

    @property
    def samples_per_bar(self) -> int:
        """Effective integer samples per bar in the rendered output."""
        return int(round(self.base_samples_per_bar / float(self.speed_ratio)))

    @property
    def total_duration_seconds(self) -> float:
        """Exact rendered duration in seconds."""
        return self.total_samples / float(SAMPLE_RATE)

    @property
    def output_dir(self) -> Path:
        """Dedicated output directory under output/<track_id>/."""
        return track_output_dir(self.track_id)

    @property
    def master_ogg_path(self) -> Path:
        """Output path for master.ogg."""
        return track_master_ogg(self.track_id)

    @property
    def arrangement_map_path(self) -> Path:
        """Output path for arrangement_map.json."""
        return track_map_path(self.track_id)

    def bar_to_sample(self, bar_index: int) -> int:
        """Convert a 0-based bar index to exact sample in the final rendered output."""
        if bar_index >= self.total_bars:
            return self.total_samples
        if abs(self.speed_ratio - 1.0) < 1e-6:
            return bar_index * self.base_samples_per_bar
        return int(round((bar_index * self.base_samples_per_bar) / float(self.speed_ratio)))

    def bar_to_seconds(self, bar_index: int) -> float:
        """Convert a 0-based bar index to exact timestamp in seconds in final output."""
        return self.bar_to_sample(bar_index) / float(SAMPLE_RATE)

    def base_bar_to_sample(self, bar_index: int) -> int:
        """Convert a 0-based bar index to exact sample in the 144 BPM base grid."""
        return bar_index * self.base_samples_per_bar

    def base_step_to_sample(self, step: int, steps_per_bar: int = 16) -> int:
        """Convert a 0-based step index on the 144 BPM grid to exact integer sample."""
        return (step * self.base_samples_per_bar) // steps_per_bar


# 1) Normal: 144 BPM, 52 bars -> 86.67s (01:27)
NORMAL_CONFIG = VariantConfig(
    track_id="thunder_surge",
    title="Thunder Surge (144 BPM High-Energy Agro Phonk)",
    variant_key="normal",
    base_bpm=BASE_BPM,
    total_bars=BASE_TOTAL_BARS,
    base_samples_per_beat=_SPB_144,
    base_samples_per_bar=_BAR_144,
    speed_ratio=1.0,
)

# 2) Slowed: 0.85x DJ varispeed (-2.81 st, ~122.4 BPM) + reverb + 1.6s tail -> ~103.56s
SLOWED_CONFIG = VariantConfig(
    track_id="thunder_surge_slowed",
    title="Thunder Surge Slowed (0.85x Varispeed & Reverb)",
    variant_key="slowed",
    base_bpm=BASE_BPM,
    total_bars=BASE_TOTAL_BARS,
    base_samples_per_beat=_SPB_144,
    base_samples_per_bar=_BAR_144,
    speed_ratio=0.85,
    reverb_wet=0.24,
    reverb_feedback=0.84,
    reverb_damp=0.42,
    wobble_depth=0.0,
    flutter_depth=0.0,
    tail_seconds=1.6,
    varispeed_lowpass_hz=10400.0,
)

# 3) Ultra Slowed: 0.72x DJ varispeed (-5.69 st, ~103.7 BPM) + reverb/wobble + 3.8s tail (~124.2s)
ULTRA_SLOWED_CONFIG = VariantConfig(
    track_id="thunder_surge_ultra_slowed",
    title="Thunder Surge Ultra Slowed (0.72x Varispeed, Reverb & Wobble)",
    variant_key="ultra_slowed",
    base_bpm=BASE_BPM,
    total_bars=BASE_TOTAL_BARS,
    base_samples_per_beat=_SPB_144,
    base_samples_per_bar=_BAR_144,
    speed_ratio=0.72,
    reverb_wet=0.34,
    reverb_feedback=0.88,
    reverb_damp=0.40,
    wobble_depth=0.0016,
    flutter_depth=0.00038,
    tail_seconds=3.8,
    varispeed_lowpass_hz=7600.0,
)

VARIANTS: dict[str, VariantConfig] = {
    "thunder_surge": NORMAL_CONFIG,
    "thunder_surge_slowed": SLOWED_CONFIG,
    "thunder_surge_ultra_slowed": ULTRA_SLOWED_CONFIG,
}

# Top-level module constants mirror the primary Normal variant (`thunder_surge`)
TRACK_ID: str = NORMAL_CONFIG.track_id
TRACK_TITLE: str = NORMAL_CONFIG.title
BPM: int = NORMAL_CONFIG.base_bpm
TOTAL_BARS: int = NORMAL_CONFIG.total_bars
SAMPLES_PER_BEAT: int = NORMAL_CONFIG.samples_per_beat
SAMPLES_PER_BAR: int = NORMAL_CONFIG.samples_per_bar
TOTAL_SAMPLES: int = NORMAL_CONFIG.total_samples
TOTAL_DURATION_SECONDS: float = NORMAL_CONFIG.total_duration_seconds
OUTPUT_DIR: Path = NORMAL_CONFIG.output_dir
MASTER_OGG_PATH: Path = NORMAL_CONFIG.master_ogg_path
ARRANGEMENT_MAP_PATH: Path = NORMAL_CONFIG.arrangement_map_path


def freq_of(note_name: str) -> float:
    """Resolve frequency in Hz from the D Phrygian Thunder Surge table."""
    if note_name in D_PHRYGIAN_SCALE:
        return D_PHRYGIAN_SCALE[note_name]
    return note_to_freq(note_name)


def bar_to_sample(bar_index: int) -> int:
    """Convert 0-based bar index to exact sample for the Normal variant."""
    return NORMAL_CONFIG.bar_to_sample(bar_index)


def bar_to_seconds(bar_index: int) -> float:
    """Convert 0-based bar index to exact seconds for the Normal variant."""
    return NORMAL_CONFIG.bar_to_seconds(bar_index)


def step_to_sample(step: int, steps_per_bar: int = 16) -> int:
    """Convert 0-based step index to exact integer sample on the 144 BPM grid."""
    return NORMAL_CONFIG.base_step_to_sample(step, steps_per_bar=steps_per_bar)


__all__ = [
    "ARRANGEMENT_MAP_PATH",
    "BASE_BPM",
    "BASE_TOTAL_BARS",
    "BEATS_PER_BAR",
    "BPM",
    "CHORD_PROGRESSION",
    "CHORUS_SPEED_FACTOR",
    "D_PHRYGIAN_SCALE",
    "MASTER_OGG_PATH",
    "MASTER_PEAK_DBFS",
    "MASTER_PEAK_LINEAR",
    "NORMAL_CONFIG",
    "OUTPUT_DIR",
    "ROOT_NOTE",
    "SAMPLE_RATE",
    "SAMPLES_PER_BAR",
    "SAMPLES_PER_BEAT",
    "SCALE",
    "SLOWED_CONFIG",
    "TOTAL_BARS",
    "TOTAL_DURATION_SECONDS",
    "TOTAL_SAMPLES",
    "TRACK_ID",
    "TRACK_NAMES",
    "TRACK_TITLE",
    "ULTRA_SLOWED_CONFIG",
    "VARIANTS",
    "VariantConfig",
    "bar_to_sample",
    "bar_to_seconds",
    "build_harmony_track",
    "format_timestamp",
    "freq_of",
    "midi_to_freq",
    "note_to_freq",
    "note_to_midi",
    "step_to_sample",
]
