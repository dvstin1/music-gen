# SPDX-License-Identifier: CC-BY-SA-4.0
# Copyright 2026 Dustin Massop
"""Hearthvale Ashes (Act II): 38-bar (02:03) 74 BPM G Minor/Phrygian ruined village renderer."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Optional

import numpy as np

from audio_io import write_ogg
from groovebox import LockState, apply_state_morph
from synth import (
    effect_12bit_sampler,
    lowpass_filter,
    lowpass_sweep,
    make_stereo_buffer,
    soft_clip,
    stereo_width_sculpt,
)
from tracks.hearthvale_ashes.config import (
    ARRANGEMENT_MAP_PATH,
    BEATS_PER_BAR,
    BPM,
    MASTER_OGG_PATH,
    OUTPUT_DIR,
    ROOT_NOTE,
    SAMPLE_RATE,
    SAMPLES_PER_BAR,
    SAMPLES_PER_BEAT,
    SCALE,
    TOTAL_BARS,
    TOTAL_DURATION_SECONDS,
    TOTAL_SAMPLES,
    TRACK_ID,
    TRACK_NAMES,
    TRACK_TITLE,
    bar_to_sample,
    bar_to_seconds,
    format_timestamp,
)
from tracks.hearthvale_ashes.patterns import (
    ash_strings_loop,
    ember_bass_loop,
    mournful_woodwind_climax_10bars,
    music_box_lead_loop,
    render_call_response_lament,
    ruin_timpani_loop,
    wind_embers_loop,
)


@dataclass(frozen=True)
class SectionSpec:
    """Named structural section spanning 1-based inclusive bars [start_bar, end_bar]."""

    name: str
    start_bar: int
    end_bar: int
    scene_morph: str
    knob_focus: str
    drive_range: tuple[float, float]
    description: str


@dataclass(frozen=True)
class TrackBlock:
    """Declarative clip placement and gain automation over 1-based inclusive bars."""

    start_bar: int
    end_bar: int
    clip: str
    gain_start: float = 1.0
    gain_end: float = 1.0
    lp_sweep: Optional[tuple[float, float]] = None


# 38-bar (02:03 / 123.24s at 74 BPM) 5-section Act II tragic ruin arc
SECTIONS: tuple[SectionSpec, ...] = (
    SectionSpec(
        "Smoldering Gate",
        1,
        8,
        "Cold Arrival -> Solitary Box",
        "LockState LPF 3600 -> 10800 Hz + Tape-Wobble Music Box (50% Space)",
        (1.02, 1.04),
        "Solitary music box plays the G-minor/Phrygian Hearthvale theme over ash wind & low cello",
    ),
    SectionSpec(
        "Empty Foundations",
        9,
        16,
        "Call-Response Lament",
        "CallResponseSequencer Music Box <-> Reed Lament + Grieving Strings",
        (1.04, 1.06),
        "Music box and hollow solo woodwind trade grieving phrases as cold minor-9th strings enter",
    ),
    SectionSpec(
        "Memory of Harvest",
        17,
        26,
        "Emotional String Climax",
        "LockState Strings/Cello Swell + Phrygian Abmaj7 Peak & Distant Timpani",
        (1.06, 1.12),
        "Heartbreaking string & woodwind climax remembering Hearthvale before the flames",
    ),
    SectionSpec(
        "Cold Wind Over Ruined Crops",
        27,
        33,
        "Desolate Recede",
        "CallResponseSequencer Echoes + Hollow Wood-Beam Thuds & Wind",
        (1.06, 1.03),
        "Climax recedes into cold wind, ghostly harp harmonics & hollow charred-timber resonances",
    ),
    SectionSpec(
        "Fading Embers Outro",
        34,
        38,
        "Dissolve -> Silence",
        "LockState LPF 8400 -> 1400 Hz + Reverb 0.42 -> 0.62 Final Memory",
        (1.03, 1.00),
        "Broken music-box fragment dissolving into cavernous reverb, drifting ash & silent ruins",
    ),
)

# Declarative LockState snapshots shaping tragic dynamics & reverb swells
LOCK_STATES: dict[str, LockState] = {
    "gate_cold": LockState(
        name="Gate Cold",
        track_gains={
            "music_box_lead": 0.88,
            "mournful_woodwind": 0.0,
            "ash_strings": 0.0,
            "ember_bass": 0.72,
            "ruin_timpani": 0.68,
            "wind_embers": 0.96,
        },
        lpf_hz=3600.0,
        hpf_hz=28.0,
        reverb_wet=0.40,
        drive=1.01,
    ),
    "gate_reveal": LockState(
        name="Gate Reveal",
        track_gains={
            "music_box_lead": 0.98,
            "mournful_woodwind": 0.0,
            "ash_strings": 0.34,
            "ember_bass": 0.88,
            "ruin_timpani": 0.78,
            "wind_embers": 0.92,
        },
        lpf_hz=10800.0,
        hpf_hz=25.0,
        reverb_wet=0.34,
        drive=1.03,
    ),
    "harvest_rise": LockState(
        name="Harvest Rise",
        track_gains={
            "music_box_lead": 0.94,
            "mournful_woodwind": 0.96,
            "ash_strings": 0.92,
            "ember_bass": 0.98,
            "ruin_timpani": 0.88,
            "wind_embers": 0.76,
        },
        lpf_hz=10200.0,
        hpf_hz=25.0,
        reverb_wet=0.36,
        drive=1.05,
    ),
    "harvest_peak": LockState(
        name="Harvest Peak",
        track_gains={
            "music_box_lead": 0.96,
            "mournful_woodwind": 1.08,
            "ash_strings": 1.14,
            "ember_bass": 1.08,
            "ruin_timpani": 1.02,
            "wind_embers": 0.72,
        },
        lpf_hz=14600.0,
        hpf_hz=24.0,
        reverb_wet=0.48,
        drive=1.09,
    ),
    "ruined_wind": LockState(
        name="Ruined Wind",
        track_gains={
            "music_box_lead": 0.88,
            "mournful_woodwind": 0.86,
            "ash_strings": 0.62,
            "ember_bass": 0.80,
            "ruin_timpani": 0.78,
            "wind_embers": 1.04,
        },
        lpf_hz=9200.0,
        hpf_hz=28.0,
        reverb_wet=0.44,
        drive=1.02,
    ),
    "ruined_hollow": LockState(
        name="Ruined Hollow",
        track_gains={
            "music_box_lead": 0.84,
            "mournful_woodwind": 0.74,
            "ash_strings": 0.44,
            "ember_bass": 0.68,
            "ruin_timpani": 0.72,
            "wind_embers": 1.06,
        },
        lpf_hz=7200.0,
        hpf_hz=32.0,
        reverb_wet=0.48,
        drive=1.01,
    ),
    "embers_fade_start": LockState(
        name="Embers Fade Start",
        track_gains={
            "music_box_lead": 0.92,
            "mournful_woodwind": 0.0,
            "ash_strings": 0.42,
            "ember_bass": 0.64,
            "ruin_timpani": 0.50,
            "wind_embers": 0.98,
        },
        lpf_hz=8400.0,
        hpf_hz=30.0,
        reverb_wet=0.42,
        drive=1.01,
    ),
    "embers_silence": LockState(
        name="Embers Silence",
        track_gains={
            "music_box_lead": 0.62,
            "mournful_woodwind": 0.0,
            "ash_strings": 0.12,
            "ember_bass": 0.24,
            "ruin_timpani": 0.0,
            "wind_embers": 0.72,
        },
        lpf_hz=1400.0,
        hpf_hz=45.0,
        reverb_wet=0.62,
        drive=1.00,
    ),
}

# Declarative 38-bar arrangement grid across all 6 Act II layers
ARRANGEMENT_GRID: dict[str, tuple[TrackBlock, ...]] = {
    "music_box_lead": (
        # Bars 1-8: Solitary music box plays complete G-minor/Phrygian Hearthvale motif
        TrackBlock(1, 8, "box_solitary", gain_start=0.86, gain_end=0.96),
        # Bars 9-16: CallResponseSequencer Voice A trading with mournful_woodwind
        TrackBlock(9, 16, "box_call_resp", gain_start=0.92, gain_end=0.94),
        # Bars 17-26: Memory of Harvest full theme returning under soaring strings
        TrackBlock(17, 26, "box_solitary", gain_start=0.90, gain_end=0.94),
        # Bars 27-33: Cold Wind CallResponseSequencer Voice A echoes
        TrackBlock(27, 33, "box_call_resp_wind", gain_start=0.88, gain_end=0.80),
        # Bars 34-38: Fading Embers Outro broken final memory fragment
        TrackBlock(34, 38, "box_outro", gain_start=0.90, gain_end=0.58),
    ),
    "mournful_woodwind": (
        # Bars 1-8: Silent while music box establishes the lonely village memory
        # Bars 9-16: CallResponseSequencer Voice B lonely reed answers
        TrackBlock(9, 16, "wind_call_resp", gain_start=0.86, gain_end=0.96),
        # Bars 17-26: Memory of Harvest emotional climax lament
        TrackBlock(17, 26, "wind_climax_10b", gain_start=0.94, gain_end=1.06),
        # Bars 27-33: Cold Wind sparse CallResponseSequencer answers
        TrackBlock(27, 33, "wind_call_resp_wind", gain_start=0.86, gain_end=0.62),
        # Bars 34-38: Silent so music box dissolves alone into wind
    ),
    "ash_strings": (
        # Bars 5-8: Faint cold string whisper entering on Phrygian Abmaj7
        TrackBlock(5, 8, "strings_grieving", gain_start=0.22, gain_end=0.52),
        # Bars 9-16: Grieving minor-9th & Phrygian string bed
        TrackBlock(9, 16, "strings_grieving", gain_start=0.64, gain_end=0.84),
        # Bars 17-26: Emotional orchestral string climax!
        TrackBlock(17, 26, "strings_climax", gain_start=0.90, gain_end=1.12),
        # Bars 27-33: Receding cold strings
        TrackBlock(27, 33, "strings_grieving", gain_start=0.72, gain_end=0.38),
        # Bars 34-37: Thin fading string memory
        TrackBlock(34, 37, "strings_grieving", gain_start=0.36, gain_end=0.08),
    ),
    "ember_bass": (
        TrackBlock(1, 8, "bass_pedal", gain_start=0.66, gain_end=0.84),
        TrackBlock(9, 16, "bass_pedal", gain_start=0.84, gain_end=0.92),
        TrackBlock(17, 26, "bass_climax", gain_start=0.94, gain_end=1.06),
        TrackBlock(27, 33, "bass_pedal", gain_start=0.84, gain_end=0.62),
        TrackBlock(34, 37, "bass_pedal", gain_start=0.60, gain_end=0.20),
    ),
    "ruin_timpani": (
        TrackBlock(1, 8, "timpani_sparse", gain_start=0.62, gain_end=0.74),
        TrackBlock(9, 16, "timpani_sparse", gain_start=0.72, gain_end=0.78),
        TrackBlock(17, 26, "timpani_climax", gain_start=0.84, gain_end=0.98),
        TrackBlock(27, 33, "timpani_ruins", gain_start=0.78, gain_end=0.58),
        TrackBlock(34, 35, "timpani_ruins", gain_start=0.52, gain_end=0.24),
    ),
    "wind_embers": (
        TrackBlock(1, 8, "wind_bed", gain_start=0.88, gain_end=0.94),
        TrackBlock(9, 16, "wind_bed", gain_start=0.84, gain_end=0.88),
        TrackBlock(17, 26, "wind_bed", gain_start=0.74, gain_end=0.70),
        TrackBlock(27, 33, "wind_bed", gain_start=0.94, gain_end=1.02),
        TrackBlock(34, 38, "wind_bed", gain_start=0.96, gain_end=0.36),
    ),
}

TRACK_MIX_GAINS: dict[str, float] = {
    "music_box_lead": 0.96,
    "mournful_woodwind": 0.94,
    "ash_strings": 0.88,
    "ember_bass": 0.96,
    "ruin_timpani": 0.82,
    "wind_embers": 0.86,
}

KNOB_AUTOMATIONS: tuple[dict[str, object], ...] = (
    {
        "name": "Smoldering Gate Solitary Reveal",
        "effect": "apply_state_morph + effect_tape_wobble",
        "target": "music_box_lead, wind_embers, ember_bass",
        "start_bar": 1,
        "end_bar": 8,
        "range": "LPF 3600 Hz -> 10800 Hz, reverb 0.40 -> 0.34, tape wow 0.0024",
    },
    {
        "name": "Empty Foundations Call-Response Lament",
        "effect": "CallResponseSequencer + stereo_reverb_swell",
        "target": "music_box_lead, mournful_woodwind",
        "start_bar": 9,
        "end_bar": 16,
        "range": "3.5-beat call / 0.5-beat breath / 3.5-beat woodwind lament",
    },
    {
        "name": "Memory of Harvest Emotional String Climax",
        "effect": "apply_state_morph + stereo_width_sculpt",
        "target": "ash_strings, mournful_woodwind, ember_bass, ruin_timpani",
        "start_bar": 17,
        "end_bar": 26,
        "range": "LPF 10200 -> 14600 Hz, reverb 0.36 -> 0.48, Phrygian Abmaj7 swell",
    },
    {
        "name": "Cold Wind Over Ruined Crops Recede",
        "effect": "apply_state_morph + effect_speaker_flavor + transient_shaper",
        "target": "wind_embers, ruin_timpani, music_box_lead, mournful_woodwind",
        "start_bar": 27,
        "end_bar": 33,
        "range": "LPF 9200 -> 7200 Hz, cassette wind + muffled wood-beam thuds",
    },
    {
        "name": "Fading Embers Outro Dissolve",
        "effect": "apply_state_morph",
        "target": "master_bus",
        "start_bar": 34,
        "end_bar": 38,
        "range": "LPF 8400 -> 1400 Hz, reverb 0.42 -> 0.62 -> silence",
    },
)

PERFORM_FX_EVENTS: tuple[dict[str, object], ...] = (
    {
        "name": "Smoldering Gate Cold Open",
        "effect": "apply_state_morph + effect_tape_wobble",
        "start_bar": 1,
        "end_bar": 8,
        "details": "Fragile detuned music box emerging out of cold filtered wind",
    },
    {
        "name": "Empty Foundations Call-Response Alternation",
        "effect": "CallResponseSequencer + stereo_reverb_swell",
        "start_bar": 9,
        "end_bar": 16,
        "details": "Non-overlapping music-box & hollow woodwind phrases into cavernous reverb",
    },
    {
        "name": "Memory of Harvest Climax Swell",
        "effect": "apply_state_morph",
        "start_bar": 17,
        "end_bar": 26,
        "details": "Full grieving string ensemble & woodwind lament peaking over Abmaj7 -> D7sus4",
    },
    {
        "name": "Fading Embers Dissolve",
        "effect": "apply_state_morph",
        "start_bar": 34,
        "end_bar": 38,
        "details": "Final fragmented music-box memory fading into ash wind and silence",
    },
)

TURNAROUND_EVENTS: tuple[dict[str, object], ...] = (
    {"bar": 5, "kind": "Phrygian Abmaj7 heartbreak entry & faint string whisper"},
    {"bar": 8, "kind": "full bar of ash silence before Empty Foundations"},
    {"bar": 16, "kind": "woodwind cadence into Memory of Harvest string climax"},
    {"bar": 26, "kind": "climax D7sus4 -> Gm descent into Cold Wind"},
    {"bar": 33, "kind": "hollow charred wood-beam thud into Fading Embers"},
    {"bar": 38, "kind": "final solitary G4 music-box decay into silence"},
)


def _build_clip_library() -> dict[str, np.ndarray]:
    """Synthesize and cache all reusable Hearthvale Ashes clips once per render."""
    box_cr, wind_cr = render_call_response_lament(bars=8, start_bar_global=9, seed=3201)
    box_cr_w, wind_cr_w = render_call_response_lament(bars=7, start_bar_global=27, seed=3227)
    return {
        "box_solitary": music_box_lead_loop(bars=8, mode="solitary", start_bar_global=1),
        "box_call_resp": box_cr,
        "box_call_resp_wind": box_cr_w,
        "box_outro": music_box_lead_loop(bars=5, mode="outro", start_bar_global=34),
        "wind_call_resp": wind_cr,
        "wind_call_resp_wind": wind_cr_w,
        "wind_climax_10b": mournful_woodwind_climax_10bars(start_bar_global=17, seed=3301),
        "strings_grieving": ash_strings_loop(bars=8, intensity="grieving", start_bar_global=1),
        "strings_climax": ash_strings_loop(bars=10, intensity="climax", start_bar_global=17),
        "bass_pedal": ember_bass_loop(bars=8, intensity="pedal", start_bar_global=1),
        "bass_climax": ember_bass_loop(bars=10, intensity="climax", start_bar_global=17),
        "timpani_sparse": ruin_timpani_loop(bars=8, mode="sparse", start_bar_global=1, seed=3501),
        "timpani_climax": ruin_timpani_loop(bars=10, mode="climax", start_bar_global=17, seed=3517),
        "timpani_ruins": ruin_timpani_loop(bars=8, mode="ruins", start_bar_global=27, seed=3527),
        "wind_bed": wind_embers_loop(bars=8, start_bar_global=1, seed=3601),
    }


def section_for_bar(bar_number: int) -> SectionSpec:
    """Return the SectionSpec containing a 1-based bar number."""
    for sec in SECTIONS:
        if sec.start_bar <= bar_number <= sec.end_bar:
            return sec
    return SECTIONS[-1]


def _tile_clip(clip: np.ndarray, target_samples: int) -> np.ndarray:
    """Tile a loop clip to exact integer target_samples without phase drift."""
    c_len = clip.shape[0]
    if c_len <= 0 or target_samples <= 0:
        return make_stereo_buffer(target_samples)
    reps = (target_samples + c_len - 1) // c_len
    return np.tile(clip, (reps, 1))[:target_samples].astype(np.float32, copy=True)


def _render_block(block: TrackBlock, clip_lib: dict[str, np.ndarray]) -> np.ndarray:
    """Render a TrackBlock with linear gain automation & smooth click-free edge fades."""
    num_bars = block.end_bar - block.start_bar + 1
    n = num_bars * SAMPLES_PER_BAR
    seg = _tile_clip(clip_lib[block.clip], n)

    if block.lp_sweep is not None:
        seg = lowpass_sweep(seg, block.lp_sweep[0], block.lp_sweep[1], order=3)

    if abs(block.gain_start - block.gain_end) > 1e-6:
        ramp = np.linspace(block.gain_start, block.gain_end, n, dtype=np.float32)[:, np.newaxis]
        seg *= ramp
    elif abs(block.gain_start - 1.0) > 1e-6:
        seg *= np.float32(block.gain_start)

    edge = min(n // 4, int(0.018 * SAMPLE_RATE))
    if edge > 1:
        fade = np.linspace(0.0, 1.0, edge, dtype=np.float32)[:, np.newaxis]
        seg[:edge] *= fade
        seg[-edge:] *= fade[::-1]
    return seg


def _crossfade_replace(
    dest: np.ndarray,
    s0: int,
    s1: int,
    processed: np.ndarray,
    xf_ms: float = 48.0,
) -> None:
    """Replace dest[s0:s1] with processed audio using smooth cosine crossfades."""
    seg_len = s1 - s0
    if seg_len <= 0:
        return
    xf = min(seg_len // 4, max(2, int((xf_ms / 1000.0) * SAMPLE_RATE)))
    orig = dest[s0:s1].copy()
    out = processed[:seg_len].copy()
    if xf > 1:
        w = (0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, xf, dtype=np.float32))))[:, np.newaxis]
        out[:xf] = orig[:xf] * (1.0 - w) + out[:xf] * w
        out[-xf:] = out[-xf:] * (1.0 - w) + orig[-xf:] * w
    dest[s0:s1] = out


def _apply_scene_morphs(  # pylint: disable=too-many-locals
    base_mix: np.ndarray,
    scaled_stems: dict[str, np.ndarray],
) -> np.ndarray:
    """Apply smooth LockState / morph_states swells across the 5-section Act II arc."""
    out = base_mix.copy()

    # 1) Smoldering Gate (Bars 1-8): Cold arrival revealing the solitary music box
    s0, s8 = bar_to_sample(0), bar_to_sample(8)
    gate_morph = apply_state_morph(
        scaled_stems,
        LOCK_STATES["gate_cold"],
        LOCK_STATES["gate_reveal"],
        s0,
        s8,
        curve="cosine",
    )
    _crossfade_replace(out, s0, s8, gate_morph, xf_ms=52.0)

    # 2) Memory of Harvest (Bars 17-26): Emotional string & woodwind climax swell
    s17, s26 = bar_to_sample(16), bar_to_sample(26)
    harvest_morph = apply_state_morph(
        scaled_stems,
        LOCK_STATES["harvest_rise"],
        LOCK_STATES["harvest_peak"],
        s17,
        s26,
        curve="cosine",
    )
    _crossfade_replace(out, s17, s26, harvest_morph, xf_ms=64.0)

    # 3) Cold Wind Over Ruined Crops (Bars 27-33): Receding into hollow wind & beams
    s27, s33 = bar_to_sample(26), bar_to_sample(33)
    wind_morph = apply_state_morph(
        scaled_stems,
        LOCK_STATES["ruined_wind"],
        LOCK_STATES["ruined_hollow"],
        s27,
        s33,
        curve="cosine",
    )
    _crossfade_replace(out, s27, s33, wind_morph, xf_ms=64.0)

    # 4) Fading Embers Outro (Bars 34-38): Progressive dissolve into ash & silence
    s34, s38 = bar_to_sample(33), TOTAL_SAMPLES
    outro_morph = apply_state_morph(
        scaled_stems,
        LOCK_STATES["embers_fade_start"],
        LOCK_STATES["embers_silence"],
        s34,
        s38,
        curve="cosine",
    )
    tail_n = min(outro_morph.shape[0] // 2, int(3.8 * SAMPLE_RATE))
    if tail_n > 1:
        fade_out = (
            0.5 * (1.0 + np.cos(np.linspace(0.0, np.pi, tail_n, dtype=np.float32)))
        )[:, np.newaxis]
        outro_morph[-tail_n:] *= fade_out
    _crossfade_replace(out, s34, s38, outro_morph, xf_ms=60.0)

    return out


def apply_ashes_master(
    mix: np.ndarray,
    target_dbfs: float = -1.0,
) -> tuple[np.ndarray, float]:
    """Blend subtle classic console DAC warmth with cavernous modern studio depth."""
    headroom = mix * np.float32(0.58)
    dac_pre = lowpass_filter(headroom, cutoff_hz=11800.0, order=3, sample_rate=SAMPLE_RATE)
    vintage_12bit = effect_12bit_sampler(dac_pre, bits=12, downsample=2, sample_rate=SAMPLE_RATE)
    blended = (
        headroom * np.float32(0.74) + vintage_12bit * np.float32(0.26)
    ).astype(np.float32)

    wide = stereo_width_sculpt(
        blended,
        sub_mono_hz=125.0,
        mid_width=1.18,
        high_width=1.38,
        high_hz=2500.0,
        sample_rate=SAMPLE_RATE,
    )
    glued = soft_clip(wide, drive=1.10)
    target_peak = 10.0 ** (target_dbfs / 20.0)
    peak = float(np.max(np.abs(glued)))
    norm_scale = target_peak / peak if peak > 1e-9 else 1.0
    return (glued * np.float32(norm_scale)).astype(np.float32), norm_scale


def build_arrangement_map() -> dict:  # pylint: disable=too-many-locals
    """Build declarative bar-to-timestamp, telemetry & live-looper track map for player.py."""
    sections_meta = [
        {
            "name": sec.name,
            "start_bar": sec.start_bar,
            "end_bar": sec.end_bar,
            "start_sec": round(bar_to_seconds(sec.start_bar - 1), 4),
            "end_sec": round(bar_to_seconds(sec.end_bar), 4),
            "start_time": format_timestamp(round(bar_to_seconds(sec.start_bar - 1))),
            "end_time": format_timestamp(round(bar_to_seconds(sec.end_bar))),
            "scene_morph": sec.scene_morph,
            "knob_focus": sec.knob_focus,
            "drive_range": [sec.drive_range[0], sec.drive_range[1]],
            "description": sec.description,
        }
        for sec in SECTIONS
    ]

    bars_meta: list[dict] = []
    for bar_num in range(1, TOTAL_BARS + 1):
        sec = section_for_bar(bar_num)
        s0 = bar_to_sample(bar_num - 1)
        s1 = bar_to_sample(bar_num)
        t0 = s0 / float(SAMPLE_RATE)
        t1 = s1 / float(SAMPLE_RATE)

        track_states: dict[str, dict] = {}
        for t_name in TRACK_NAMES:
            blk = next(
                (c for c in ARRANGEMENT_GRID[t_name] if c.start_bar <= bar_num <= c.end_bar),
                None,
            )
            if blk is None:
                track_states[t_name] = {
                    "active": False,
                    "clip": None,
                    "gain": 0.0,
                    "gain_start": 0.0,
                    "gain_end": 0.0,
                    "lp_cutoff_hz": None,
                }
            else:
                span = max(1, blk.end_bar - blk.start_bar + 1)
                idx = bar_num - blk.start_bar
                g0 = blk.gain_start + (blk.gain_end - blk.gain_start) * (idx / float(span))
                g1 = blk.gain_start + (blk.gain_end - blk.gain_start) * ((idx + 1) / float(span))
                track_states[t_name] = {
                    "active": True,
                    "clip": blk.clip,
                    "gain": round(0.5 * (g0 + g1), 3),
                    "gain_start": round(g0, 3),
                    "gain_end": round(g1, 3),
                    "lp_cutoff_hz": None,
                }

        bars_meta.append(
            {
                "bar": bar_num,
                "section": sec.name,
                "start_sample": s0,
                "end_sample": s1,
                "start_sec": round(t0, 4),
                "end_sec": round(t1, 4),
                "start_time": format_timestamp(t0),
                "tracks": track_states,
            }
        )

    return {
        "track_name": TRACK_ID,
        "title": TRACK_TITLE,
        "audio_file": MASTER_OGG_PATH.name,
        "unit_label": "BAR",
        "bpm_display": f"{BPM} BPM",
        "sample_rate": SAMPLE_RATE,
        "bpm": BPM,
        "beats_per_bar": BEATS_PER_BAR,
        "total_bars": TOTAL_BARS,
        "samples_per_beat": SAMPLES_PER_BEAT,
        "samples_per_bar": SAMPLES_PER_BAR,
        "total_samples": TOTAL_SAMPLES,
        "duration_seconds": round(TOTAL_DURATION_SECONDS, 4),
        "duration_formatted": format_timestamp(round(TOTAL_DURATION_SECONDS)),
        "root_note": ROOT_NOTE,
        "scale": SCALE,
        "tracks": list(TRACK_NAMES),
        "lock_states": list(LOCK_STATES.keys()),
        "knob_automations": list(KNOB_AUTOMATIONS),
        "perform_fx": list(PERFORM_FX_EVENTS),
        "cutouts": [],
        "turnarounds": list(TURNAROUND_EVENTS),
        "sections": sections_meta,
        "bars": bars_meta,
    }


def print_summary_table(arrangement_map: dict) -> None:
    """Print a concise Bar-to-Timestamp summary table to stdout."""
    print()
    print("=" * 122)
    print(
        f"  HEARTHVALE ASHES (ACT II) RENDER COMPLETE  |  {BPM} BPM  |  G Minor / Phrygian  |  "
        f"{TOTAL_BARS} Bars ({arrangement_map['duration_formatted']} / "
        f"{arrangement_map['duration_seconds']:.2f}s)"
    )
    print("=" * 122)
    print(f"  {'Bars':<10} {'Time':<13} {'Section':<30} {'Scene / Dynamics':<28} {'Active Tracks'}")
    print("-" * 122)
    bars = arrangement_map["bars"]
    for sec in arrangement_map["sections"]:
        sb, eb = sec["start_bar"], sec["end_bar"]
        active = [
            t
            for t in TRACK_NAMES
            if any(bars[b - 1]["tracks"][t]["active"] for b in range(sb, eb + 1))
        ]
        print(
            f"  {sb:03d}-{eb:03d}    {sec['start_time']}-{sec['end_time']:<7} "
            f"{sec['name']:<30} {sec['scene_morph']:<28} {', '.join(active)}"
        )
    print("=" * 122)
    print()


def render_track(  # pylint: disable=too-many-locals,too-many-branches
    output_dir: Path | None = None,
    export_stems: bool = False,
    quiet: bool = False,
) -> dict:
    """Render the full 38-bar (02:03) Hearthvale Ashes Act II ruin theme + arrangement map."""
    target_dir = output_dir if output_dir is not None else OUTPUT_DIR
    target_dir.mkdir(parents=True, exist_ok=True)

    if not quiet:
        print(f"Rendering {TRACK_TITLE} ({TOTAL_BARS} bars @ {BPM} BPM, 02:03)...")
        print("  Synthesizing fragile music box, woodwind lament, grieving strings & ruin wind...")
    clip_lib = _build_clip_library()

    tracks: dict[str, np.ndarray] = {
        name: make_stereo_buffer(TOTAL_SAMPLES) for name in TRACK_NAMES
    }
    for t_name in TRACK_NAMES:
        t_buf = tracks[t_name]
        for blk in ARRANGEMENT_GRID[t_name]:
            s0 = bar_to_sample(blk.start_bar - 1)
            seg = _render_block(blk, clip_lib)
            s1 = min(TOTAL_SAMPLES, s0 + seg.shape[0])
            t_buf[s0:s1] += seg[: s1 - s0]

    if not quiet:
        print("  Applying LockState grief swells, cavernous reverb & retro-modern studio polish...")

    scaled_stems: dict[str, np.ndarray] = {
        t_name: (tracks[t_name] * np.float32(TRACK_MIX_GAINS[t_name])).astype(np.float32)
        for t_name in TRACK_NAMES
    }
    base_mix = make_stereo_buffer(TOTAL_SAMPLES)
    for stem in scaled_stems.values():
        base_mix += stem

    morphed_mix = _apply_scene_morphs(base_mix, scaled_stems)
    master_audio, norm_scale = apply_ashes_master(morphed_mix, target_dbfs=-1.0)

    master_path = target_dir / MASTER_OGG_PATH.name
    map_path = target_dir / ARRANGEMENT_MAP_PATH.name
    write_ogg(master_path, master_audio, sample_rate=SAMPLE_RATE)
    if not quiet:
        print(f"Wrote master OGG: {master_path}")

    if export_stems:
        stem_scale = np.float32(0.58 * norm_scale)
        for t_name in TRACK_NAMES:
            stem_path = target_dir / f"stem_{t_name}.ogg"
            stem_audio = scaled_stems[t_name] * stem_scale
            if float(np.max(np.abs(stem_audio))) > 0.98:
                stem_audio = soft_clip(stem_audio, drive=1.1) * np.float32(0.95)
            write_ogg(stem_path, stem_audio, sample_rate=SAMPLE_RATE)
            if not quiet:
                print(f"Wrote stem OGG:   {stem_path}")

        # Export standard stem_bass.ogg alias for visualizers and stem remixing
        bass_stem_path = target_dir / "stem_bass.ogg"
        bass_stem = scaled_stems["ember_bass"] * stem_scale
        if float(np.max(np.abs(bass_stem))) > 0.98:
            bass_stem = soft_clip(bass_stem, drive=1.1) * np.float32(0.95)
        write_ogg(bass_stem_path, bass_stem, sample_rate=SAMPLE_RATE)
        if not quiet:
            print(f"Wrote stem OGG:   {bass_stem_path}")

    arrangement_map = build_arrangement_map()
    with map_path.open("w", encoding="utf-8") as fh:
        json.dump(arrangement_map, fh, indent=2)
    if not quiet:
        print(f"Wrote timeline:   {map_path}")
        print_summary_table(arrangement_map)

    return arrangement_map


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Render the 38-bar (02:03) Hearthvale Ashes Act II 74 BPM ruined village theme."
    )
    parser.add_argument("--stems", action="store_true", help="Also export individual stem OGGs.")
    return parser.parse_args()


if __name__ == "__main__":
    cli_args = _parse_args()
    render_track(export_stems=cli_args.stems)
