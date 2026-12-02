# SPDX-License-Identifier: CC-BY-SA-4.0
# Copyright 2026 Dustin Massop
"""Baile Phonk shared configuration for regular (136 BPM), slow (96 BPM) & extended (136 BPM)."""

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

BEATS_PER_BAR: int = 4
ROOT_NOTE: str = "G"
SCALE: str = "g_minor_phrygian_dominant"

# 7 live-looper tracks shared across all three Baile Phonk variants
TRACK_NAMES: tuple[str, ...] = (
    "drums_baile",
    "perc_tamborzao",
    "sub_bass",
    "mid_bass",
    "main_melody",
    "octave_backup",
    "sustain_bed",
)

# G Minor / Phrygian Dominant pitch table (G, A/Ab, Bb, C, D, Eb, F across octaves 1-6)
G_BAILE_SCALE: dict[str, float] = {
    **build_scale_table("G", "natural_minor", min_octave=1, max_octave=6, prefer_flats=True),
    **build_scale_table("G", "phrygian", min_octave=1, max_octave=6, prefer_flats=True),
}


@dataclass(frozen=True)
class VariantConfig:
    """Exact sample-accurate timing and sonic profile for one Baile Phonk variant."""

    track_id: str
    title: str
    variant_key: str
    bpm: int
    total_bars: int
    samples_per_beat: int
    samples_per_bar: int
    swing_ratio: float
    melody_lp_hz: float
    mid_bass_cutoff_hz: float
    drum_lp_hz: float
    sub_weight_mult: float
    reverb_base_wet: float
    reverb_feedback: float
    reverb_damp: float
    delay_mix: float
    delay_feedback: float
    delay_cutoff_hz: float
    sidechain_depth: float
    sidechain_release_ms: float

    @property
    def total_samples(self) -> int:
        """Total exact integer sample count for the full arrangement."""
        return self.samples_per_bar * self.total_bars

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

    def step_to_sample(
        self,
        step: int,
        steps_per_bar: int = 16,
        swing: float = 0.0,
    ) -> int:
        """Convert a grid step offset to an exact integer sample offset within a bar."""
        if steps_per_bar == 16 and swing > 0.5 and (step % 2 == 1):
            pair_idx = step // 2
            return int(round((pair_idx + swing) * self.samples_per_bar / 8.0))
        return (step * self.samples_per_bar) // steps_per_bar

    def step_duration_s(self, steps: float, steps_per_bar: int = 16) -> float:
        """Convert a fractional step span into exact duration in seconds."""
        return (steps * self.samples_per_bar) / float(steps_per_bar * SAMPLE_RATE)

    def bar_to_sample(self, bar_index: int) -> int:
        """Convert a 0-based bar index to exact starting sample."""
        return bar_index * self.samples_per_bar

    def bar_to_seconds(self, bar_index: int) -> float:
        """Convert a 0-based bar index to exact timestamp in seconds."""
        return self.bar_to_sample(bar_index) / float(SAMPLE_RATE)


# 1) Regular Version: 136 BPM, 48 bars (3 x 16-bar), exact 19455 samples/beat, 77820 samples/bar
_SPB_136: int = (SAMPLE_RATE * 60) // 136  # 19455 exact integer
_BAR_136: int = _SPB_136 * BEATS_PER_BAR  # 77820 exact integer

# 2) Super Slow Version: 96 BPM, 45 bars -> 44100 * 60 * 4 / 96 == 110250 samples/bar -> 112.50s
_BAR_96: int = int(round(SAMPLE_RATE * 60.0 * BEATS_PER_BAR / 96.0))  # 110250 exact integer
_SPB_96: int = _BAR_96 // BEATS_PER_BAR  # 27562 exact integer

REGULAR_CONFIG = VariantConfig(
    track_id="baile_phonk",
    title="Baile Phonk (136 BPM Brazilian Phonk)",
    variant_key="regular",
    bpm=136,
    total_bars=48,
    samples_per_beat=_SPB_136,
    samples_per_bar=_BAR_136,
    swing_ratio=0.54,
    melody_lp_hz=4200.0,
    mid_bass_cutoff_hz=520.0,
    drum_lp_hz=14500.0,
    sub_weight_mult=1.00,
    reverb_base_wet=0.14,
    reverb_feedback=0.76,
    reverb_damp=0.40,
    delay_mix=0.22,
    delay_feedback=0.34,
    delay_cutoff_hz=2600.0,
    sidechain_depth=0.48,
    sidechain_release_ms=92.0,
)

SLOW_CONFIG = VariantConfig(
    track_id="baile_phonk_slow",
    title="Baile Phonk Slow (96 BPM Super Slowed)",
    variant_key="slow",
    bpm=96,
    total_bars=45,
    samples_per_beat=_SPB_96,
    samples_per_bar=_BAR_96,
    swing_ratio=0.56,
    melody_lp_hz=2150.0,
    mid_bass_cutoff_hz=400.0,
    drum_lp_hz=8800.0,
    sub_weight_mult=1.18,
    reverb_base_wet=0.24,
    reverb_feedback=0.84,
    reverb_damp=0.46,
    delay_mix=0.32,
    delay_feedback=0.44,
    delay_cutoff_hz=1850.0,
    sidechain_depth=0.52,
    sidechain_release_ms=135.0,
)

EXTENDED_CONFIG = VariantConfig(
    track_id="baile_phonk_extended",
    title="Baile Phonk Extended (136 BPM 8-Section Journey)",
    variant_key="extended",
    bpm=136,
    total_bars=156,
    samples_per_beat=_SPB_136,
    samples_per_bar=_BAR_136,
    swing_ratio=0.54,
    melody_lp_hz=4200.0,
    mid_bass_cutoff_hz=520.0,
    drum_lp_hz=14500.0,
    sub_weight_mult=1.00,
    reverb_base_wet=0.14,
    reverb_feedback=0.78,
    reverb_damp=0.40,
    delay_mix=0.24,
    delay_feedback=0.36,
    delay_cutoff_hz=2500.0,
    sidechain_depth=0.48,
    sidechain_release_ms=92.0,
)

VARIANTS: dict[str, VariantConfig] = {
    "baile_phonk": REGULAR_CONFIG,
    "baile_phonk_slow": SLOW_CONFIG,
    "baile_phonk_extended": EXTENDED_CONFIG,
}

# Top-level module constants mirror the primary regular variant (`baile_phonk`)
TRACK_ID: str = REGULAR_CONFIG.track_id
TRACK_TITLE: str = REGULAR_CONFIG.title
BPM: int = REGULAR_CONFIG.bpm
TOTAL_BARS: int = REGULAR_CONFIG.total_bars
SAMPLES_PER_BEAT: int = REGULAR_CONFIG.samples_per_beat
SAMPLES_PER_BAR: int = REGULAR_CONFIG.samples_per_bar
TOTAL_SAMPLES: int = REGULAR_CONFIG.total_samples
TOTAL_DURATION_SECONDS: float = REGULAR_CONFIG.total_duration_seconds
OUTPUT_DIR: Path = REGULAR_CONFIG.output_dir
MASTER_OGG_PATH: Path = REGULAR_CONFIG.master_ogg_path
ARRANGEMENT_MAP_PATH: Path = REGULAR_CONFIG.arrangement_map_path


def freq_of(note_name: str) -> float:
    """Resolve note frequency from G Minor / Phrygian Dominant table or general helper."""
    if note_name in G_BAILE_SCALE:
        return G_BAILE_SCALE[note_name]
    return note_to_freq(note_name)


def step_to_sample(step: int, steps_per_bar: int = 16, swing: float = 0.0) -> int:
    """Convert a grid step offset to an exact integer sample for the regular variant."""
    return REGULAR_CONFIG.step_to_sample(step, steps_per_bar=steps_per_bar, swing=swing)


def bar_to_sample(bar_index: int) -> int:
    """Convert a 0-based bar index to exact starting sample for the regular variant."""
    return REGULAR_CONFIG.bar_to_sample(bar_index)


def bar_to_seconds(bar_index: int) -> float:
    """Convert a 0-based bar index to exact timestamp in seconds for the regular variant."""
    return REGULAR_CONFIG.bar_to_seconds(bar_index)


__all__ = [
    "ARRANGEMENT_MAP_PATH",
    "BEATS_PER_BAR",
    "BPM",
    "EXTENDED_CONFIG",
    "G_BAILE_SCALE",
    "MASTER_OGG_PATH",
    "OUTPUT_DIR",
    "REGULAR_CONFIG",
    "ROOT_NOTE",
    "SAMPLE_RATE",
    "SAMPLES_PER_BAR",
    "SAMPLES_PER_BEAT",
    "SCALE",
    "SLOW_CONFIG",
    "TOTAL_BARS",
    "TOTAL_DURATION_SECONDS",
    "TOTAL_SAMPLES",
    "TRACK_ID",
    "TRACK_NAMES",
    "TRACK_TITLE",
    "VARIANTS",
    "VariantConfig",
    "bar_to_sample",
    "bar_to_seconds",
    "format_timestamp",
    "freq_of",
    "midi_to_freq",
    "note_to_freq",
    "note_to_midi",
    "step_to_sample",
]
