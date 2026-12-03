# SPDX-License-Identifier: CC-BY-SA-4.0
# Copyright 2026 Dustin Massop
"""Carioca Bounce shared configuration for Normal, Slowed, Ultra Slowed & Extended variants."""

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
BASE_BPM: int = 132
ROOT_NOTE: str = "G"
SCALE: str = "dorian"

# 6 distinct layers shared across all 4 Carioca Bounce variants (+ combined stem_bass.ogg)
TRACK_NAMES: tuple[str, ...] = (
    "drums_carioca",
    "perc_funk",
    "sub_glide",
    "mid_growl",
    "vocal_chops",
    "funk_keys",
)

# G Dorian / Minor pitch table (G, A, Bb, C, D, E/Eb, F/F# across octaves 1-6)
G_CARIOCA_SCALE: dict[str, float] = {
    **build_scale_table("G", "natural_minor", min_octave=1, max_octave=6, prefer_flats=True),
    **build_scale_table("G", "dorian", min_octave=1, max_octave=6, prefer_flats=True),
}
# Ensure F# and E are available for D7#9 dominant funk turnarounds
for _oct in range(1, 7):
    G_CARIOCA_SCALE[f"F#{_oct}"] = note_to_freq(f"F#{_oct}")
    G_CARIOCA_SCALE[f"E{_oct}"] = note_to_freq(f"E{_oct}")

# Exact integer timing at 132 BPM: 44100 * 60 // 132 == 20045 samples/beat, 80180 samples/bar
_SPB_132: int = (SAMPLE_RATE * 60) // BASE_BPM  # 20045
_BAR_132: int = _SPB_132 * BEATS_PER_BAR  # 80180

# Funky G Dorian / Minor 4-bar harmonic cycle: Gm9 -> C9 -> Ebmaj7 -> D7#9
CHORD_PROGRESSION: tuple[tuple[str, tuple[str, ...], str], ...] = (
    ("Gm9", ("G3", "Bb3", "D4", "F4", "A4"), "dorian"),
    ("C9", ("C3", "E3", "G3", "Bb3", "D4"), "dorian"),
    ("Ebmaj7", ("Eb3", "G3", "Bb3", "D4", "F4"), "natural_minor"),
    ("D7#9", ("D3", "F#3", "C4", "F4", "A4"), "natural_minor"),
)


def build_harmony_track(total_bars: int) -> HarmonyTrack:
    """Build a HarmonyTrack locking vocal chops, cuica/agogo & keys to Gm9->C9->Ebmaj7->D7#9."""
    bar_chords: list[tuple[int, int, str, tuple[str, ...]]] = []
    for idx in range(total_bars):
        bar_num = idx + 1
        chord_name, tones, _ = CHORD_PROGRESSION[idx % len(CHORD_PROGRESSION)]
        bar_chords.append((bar_num, bar_num, chord_name, tones))
    return HarmonyTrack.from_progression(
        bar_chords,
        scale_tones=("G", "A", "Bb", "C", "D", "E", "F"),
    )


@dataclass(frozen=True)
class VariantConfig:  # pylint: disable=too-many-instance-attributes
    """Exact timing, varispeed, and sonic profile for one Carioca Bounce variant."""

    track_id: str
    title: str
    variant_key: str
    base_bpm: int
    total_bars: int
    base_samples_per_beat: int
    base_samples_per_bar: int
    speed_ratio: float = 1.0
    reverb_wet: float = 0.0
    reverb_feedback: float = 0.80
    reverb_damp: float = 0.42
    wobble_depth: float = 0.0
    flutter_depth: float = 0.0
    tail_seconds: float = 0.0
    varispeed_lowpass_hz: Optional[float] = None
    sidechain_depth: float = 0.48
    sidechain_release_ms: float = 90.0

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
        """Convert a 0-based bar index to exact sample in the 132 BPM base grid."""
        return bar_index * self.base_samples_per_bar

    def base_step_duration_s(self, steps: float, steps_per_bar: int = 16) -> float:
        """Convert fractional 16th steps on the 132 BPM base grid to seconds."""
        return (steps * self.base_samples_per_bar) / float(steps_per_bar * SAMPLE_RATE)


# 1) Normal: 132 BPM, 48 bars -> 87.27s (01:27), target 80-90s
NORMAL_CONFIG = VariantConfig(
    track_id="carioca_bounce",
    title="Carioca Bounce (132 BPM Funky Brazilian Phonk)",
    variant_key="normal",
    base_bpm=BASE_BPM,
    total_bars=48,
    base_samples_per_beat=_SPB_132,
    base_samples_per_bar=_BAR_132,
    speed_ratio=1.0,
)

# 2) Slowed: 0.85x DJ varispeed (-2.81 st, ~112.2 BPM) + lush reverb -> 102.67s (01:43), target 100-120s
SLOWED_CONFIG = VariantConfig(
    track_id="carioca_bounce_slowed",
    title="Carioca Bounce Slowed (0.85x Varispeed & Reverb)",
    variant_key="slowed",
    base_bpm=BASE_BPM,
    total_bars=48,
    base_samples_per_beat=_SPB_132,
    base_samples_per_bar=_BAR_132,
    speed_ratio=0.85,
    reverb_wet=0.25,
    reverb_feedback=0.84,
    reverb_damp=0.42,
    wobble_depth=0.0006,
    flutter_depth=0.00018,
    tail_seconds=0.0,
    varispeed_lowpass_hz=9600.0,
)

# 3) Ultra Slowed: 0.72x DJ varispeed (-5.69 st, ~95.0 BPM) + cavernous reverb & tape wobble
#    + 4.8s outro reverb tail -> 126.01s (02:06), target 120-140s
ULTRA_SLOWED_CONFIG = VariantConfig(
    track_id="carioca_bounce_ultra_slowed",
    title="Carioca Bounce Ultra Slowed (0.72x Varispeed, Reverb & Wobble)",
    variant_key="ultra_slowed",
    base_bpm=BASE_BPM,
    total_bars=48,
    base_samples_per_beat=_SPB_132,
    base_samples_per_bar=_BAR_132,
    speed_ratio=0.72,
    reverb_wet=0.34,
    reverb_feedback=0.89,
    reverb_damp=0.40,
    wobble_depth=0.0018,
    flutter_depth=0.00045,
    tail_seconds=4.8,
    varispeed_lowpass_hz=7200.0,
)

# 4) Extended DJ Mix: 132 BPM, 144 bars -> 261.81s (04:22), target 240-300s
EXTENDED_CONFIG = VariantConfig(
    track_id="carioca_bounce_extended",
    title="Carioca Bounce Extended (132 BPM 7-Section DJ Mix)",
    variant_key="extended",
    base_bpm=BASE_BPM,
    total_bars=144,
    base_samples_per_beat=_SPB_132,
    base_samples_per_bar=_BAR_132,
    speed_ratio=1.0,
)

VARIANTS: dict[str, VariantConfig] = {
    "carioca_bounce": NORMAL_CONFIG,
    "carioca_bounce_slowed": SLOWED_CONFIG,
    "carioca_bounce_ultra_slowed": ULTRA_SLOWED_CONFIG,
    "carioca_bounce_extended": EXTENDED_CONFIG,
}

# Top-level module constants mirror the primary Normal variant (`carioca_bounce`)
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
    """Resolve frequency in Hz from the G Dorian / Minor Carioca Bounce table."""
    if note_name in G_CARIOCA_SCALE:
        return G_CARIOCA_SCALE[note_name]
    return note_to_freq(note_name)


def bar_to_sample(bar_index: int) -> int:
    """Convert 0-based bar index to exact sample for the Normal variant."""
    return NORMAL_CONFIG.bar_to_sample(bar_index)


def bar_to_seconds(bar_index: int) -> float:
    """Convert 0-based bar index to exact seconds for the Normal variant."""
    return NORMAL_CONFIG.bar_to_seconds(bar_index)


__all__ = [
    "ARRANGEMENT_MAP_PATH",
    "BASE_BPM",
    "BEATS_PER_BAR",
    "BPM",
    "CHORD_PROGRESSION",
    "EXTENDED_CONFIG",
    "G_CARIOCA_SCALE",
    "MASTER_OGG_PATH",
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
]
