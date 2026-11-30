# copyright 2026 Dustin Massop, License: GPLv2
"""Chill Groove: 96-bar (4:00) 96 BPM live-looper arrangement, bus_soft_clip & renderer."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Callable, Optional
import wave

import numpy as np

from synth import (
    bus_soft_clip,
    effect_dotted_delay,
    effect_stereo_chorus,
    effect_tape_wobble,
    lowpass_sweep,
    make_stereo_buffer,
    soft_clip,
)
from tracks.evening_bike_ride.config import (
    ARRANGEMENT_MAP_PATH,
    BEATS_PER_BAR,
    BPM,
    CHORD_STYLE,
    MASTER_WAV_PATH,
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
    VALID_CHORD_STYLES,
    bar_to_sample,
    bar_to_seconds,
    format_timestamp,
)
from tracks.evening_bike_ride.patterns import (
    bell_arp_texture,
    chords_80s_polysynth,
    chords_analog_strings,
    chords_marimba_broken,
    drums_intro_hats,
    drums_pocket_groove,
    lead_chill_main,
    mid_bass_groove,
    sub_bass_groove,
)


@dataclass(frozen=True)
class SectionSpec:
    """Named structural section spanning 1-based inclusive bars [start_bar, end_bar]."""

    name: str
    start_bar: int
    end_bar: int
    drive_range: tuple[float, float]
    description: str


@dataclass(frozen=True)
class TrackBlock:
    """Declarative clip placement & automation over 1-based inclusive bars."""

    start_bar: int
    end_bar: int
    clip: str
    gain_start: float = 1.0
    gain_end: float = 1.0
    lp_sweep: Optional[tuple[float, float]] = None


# Exact 96-bar (4:00 at 96 BPM) live-looper arrangement arc
SECTIONS: tuple[SectionSpec, ...] = (
    SectionSpec(
        "Warm Tape Intro",
        1,
        12,
        (1.2, 1.3),
        "Chorus-drenched electric piano + tape wobble + swung 12-bit hats fading in",
    ),
    SectionSpec(
        "The Pocket Lock",
        13,
        28,
        (1.4, 1.6),
        "Dusty kick, room snare & dual-band bus_soft_clip bassline lock into the pocket",
    ),
    SectionSpec(
        "Main Melodic Theme",
        29,
        48,
        (1.5, 1.9),
        "Expressive D Dorian lead + dotted-8th delay; bus_soft_clip drive rises on chorus",
    ),
    SectionSpec(
        "Lush Breakdown",
        49,
        64,
        (1.1, 1.2),
        "Kick & sub drop out; warm LP sweep on chorus/tape chords + floating bell arp",
    ),
    SectionSpec(
        "Deep Groove Climax",
        65,
        84,
        (2.0, 2.5),
        "Heavy sub + gritty mid-bass slam bus_soft_clip at high drive; layered lead & bells",
    ),
    SectionSpec(
        "Late-Night Outro",
        85,
        96,
        (1.6, 1.1),
        "Progressive mute-outs every 4 bars leaving sub pulse & tape-warbled chords to fade",
    ),
)

def _chord_blocks_for_style(style: str) -> tuple[TrackBlock, ...]:
    """Build declarative chord TrackBlocks for CHORD_STYLE ('hybrid', '80s_synth', 'strings', 'marimba')."""
    if style not in VALID_CHORD_STYLES:
        raise ValueError(f"Unknown CHORD_STYLE {style!r}; expected one of {VALID_CHORD_STYLES}")

    if style == "hybrid":
        main_clip = "chords_80s_polysynth"
        breakdown_clip = "chords_analog_strings"
        outro_clip = "chords_analog_strings"
    elif style == "80s_synth":
        main_clip = breakdown_clip = outro_clip = "chords_80s_polysynth"
    elif style == "strings":
        main_clip = breakdown_clip = outro_clip = "chords_analog_strings"
    else:  # "marimba"
        main_clip = breakdown_clip = outro_clip = "chords_marimba_full"

    return (
        # Bars 1-12: Warm Tape Intro
        TrackBlock(1, 12, main_clip, gain_start=0.55, gain_end=0.88, lp_sweep=(900.0, 2600.0)),
        # Bars 13-28: The Pocket Lock
        TrackBlock(13, 28, main_clip, gain_start=0.84, gain_end=0.90),
        # Bars 29-48: Main Melodic Theme
        TrackBlock(29, 48, main_clip, gain_start=0.86, gain_end=0.92),
        # Bars 49-64: Lush Breakdown (analog strings in hybrid mode + warm LP sweep)
        TrackBlock(49, 60, breakdown_clip, gain_start=0.96, gain_end=0.92, lp_sweep=(2400.0, 600.0)),
        TrackBlock(61, 64, breakdown_clip, gain_start=0.92, gain_end=1.00, lp_sweep=(600.0, 2400.0)),
        # Bars 65-84: Deep Groove Climax (80s polysynth + marimba accents layered separately)
        TrackBlock(65, 84, main_clip, gain_start=0.92, gain_end=0.98),
        # Bars 85-96: Late-Night Outro (analog strings in hybrid mode + tape wobble fade)
        TrackBlock(85, 92, outro_clip, gain_start=0.90, gain_end=0.82),
        TrackBlock(93, 96, outro_clip, gain_start=0.80, gain_end=0.04, lp_sweep=(1900.0, 340.0)),
    )


# Declarative 96-bar arrangement grid across all 6 tracks
ARRANGEMENT_GRID: dict[str, tuple[TrackBlock, ...]] = {
    "drums_12bit": (
        # Bars 1-12: swung 12-bit hats fading in gently
        TrackBlock(1, 12, "drums_intro_hats", gain_start=0.18, gain_end=0.80, lp_sweep=(1400.0, 11000.0)),
        # Bars 13-28: pocket lock boom-bap groove
        TrackBlock(13, 28, "drums_pocket_groove", gain_start=0.95, gain_end=1.00),
        # Bars 29-48: main melodic theme pocket
        TrackBlock(29, 48, "drums_pocket_groove", gain_start=1.00, gain_end=1.02),
        # Bars 49-64: kick drops out; soft swung hat shimmer enters gently in bars 57-64
        TrackBlock(57, 64, "drums_intro_hats", gain_start=0.22, gain_end=0.76, lp_sweep=(1100.0, 9500.0)),
        # Bars 65-84: full swung climax drums
        TrackBlock(65, 84, "drums_climax_groove", gain_start=1.04, gain_end=1.08),
        # Bars 85-88: stays in first 4 bars of outro, muted at bar 89
        TrackBlock(85, 88, "drums_pocket_groove", gain_start=0.92, gain_end=0.72),
    ),
    "sub_bass": (
        # Bars 13-28: groovy sub drops in
        TrackBlock(13, 28, "sub_bass_groove", gain_start=0.92, gain_end=1.00),
        # Bars 29-48: steady heavy sub driving bus_soft_clip
        TrackBlock(29, 48, "sub_bass_groove", gain_start=1.00, gain_end=1.04),
        # Bars 49-64: muted in breakdown
        # Bars 65-84: maximum sub weight driving climax saturation
        TrackBlock(65, 84, "sub_bass_groove", gain_start=1.06, gain_end=1.10),
        # Bars 85-96: sub pulse carries all the way to the smooth fade-out
        TrackBlock(85, 92, "sub_bass_groove", gain_start=0.95, gain_end=0.82),
        TrackBlock(93, 96, "sub_bass_groove", gain_start=0.80, gain_end=0.05),
    ),
    "mid_bass": (
        # Bars 13-28: punchy upper-register fills & octave pops
        TrackBlock(13, 28, "mid_bass_groove", gain_start=0.86, gain_end=0.98),
        # Bars 29-48: groovy mid-bass dialogue with lead
        TrackBlock(29, 48, "mid_bass_groove", gain_start=0.96, gain_end=1.02),
        # Bars 49-64: muted in breakdown
        # Bars 65-84: gritty climax mid-bass
        TrackBlock(65, 84, "mid_bass_climax", gain_start=1.04, gain_end=1.10),
        # Bars 85-88: strips out at bar 89 alongside drums
        TrackBlock(85, 88, "mid_bass_groove", gain_start=0.88, gain_end=0.58),
    ),
    "epiano_chords": _chord_blocks_for_style(CHORD_STYLE),
    "lead_synth": (
        # Bars 29-48: main D Dorian hook enters with dotted-8th delay
        TrackBlock(29, 48, "lead_chill_main", gain_start=0.90, gain_end=1.00),
        # Bars 49-64: muted during lush breakdown
        # Bars 65-84: layered climax lead
        TrackBlock(65, 84, "lead_chill_climax", gain_start=1.00, gain_end=1.06),
        # Bars 85-96: first melodic element stripped out in outro (muted from bar 85)
    ),
    "bell_arp": (
        # Bars 21-28: delicate build accents before theme
        TrackBlock(21, 28, "bell_arp_texture", gain_start=0.22, gain_end=0.58),
        # Bars 37-48: subtle shimmer in second half of main theme
        TrackBlock(37, 48, "bell_arp_texture", gain_start=0.45, gain_end=0.68),
        # Bars 49-64: floating centerpiece in breakdown
        TrackBlock(49, 64, "bell_arp_texture", gain_start=0.78, gain_end=0.95),
        # Bars 65-84: octave bell harmony during climax
        TrackBlock(65, 84, "bell_arp_octave", gain_start=0.78, gain_end=0.90),
    ),
}

# Mix balance weights tuned so richer 80s polysynth/strings bloom warmly without overpowering lead/bass
TRACK_MIX_GAINS: dict[str, float] = {
    "drums_12bit": 0.94,
    "sub_bass": 0.96,
    "mid_bass": 0.82,
    "epiano_chords": 0.92,
    "lead_synth": 0.74,
    "bell_arp": 0.46,
}


def _build_clip_library() -> dict[str, np.ndarray]:
    """Synthesize and cache all reusable 2- to 4-bar clips once per render."""
    builders: dict[str, Callable[[], np.ndarray]] = {
        "drums_intro_hats": lambda: drums_intro_hats(bars=2),
        "drums_pocket_groove": lambda: drums_pocket_groove(bars=4, climax=False),
        "drums_climax_groove": lambda: drums_pocket_groove(bars=4, climax=True),
        "sub_bass_groove": lambda: sub_bass_groove(bars=4),
        "mid_bass_groove": lambda: mid_bass_groove(bars=4, climax=False),
        "mid_bass_climax": lambda: mid_bass_groove(bars=4, climax=True),
        "chords_80s_polysynth": lambda: chords_80s_polysynth(bars=4),
        "chords_analog_strings": lambda: chords_analog_strings(bars=4),
        "chords_marimba_full": lambda: chords_marimba_broken(bars=4, accent_only=False),
        "chords_marimba_accents": lambda: chords_marimba_broken(bars=4, accent_only=True),
        "lead_chill_main": lambda: lead_chill_main(bars=4, climax=False),
        "lead_chill_climax": lambda: lead_chill_main(bars=4, climax=True),
        "bell_arp_texture": lambda: bell_arp_texture(bars=4, octave_harmony=False),
        "bell_arp_octave": lambda: bell_arp_texture(bars=4, octave_harmony=True),
    }
    return {name: fn() for name, fn in builders.items()}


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
    """Render a TrackBlock with exact linear gain automation & optional LP sweep."""
    num_bars = block.end_bar - block.start_bar + 1
    n = num_bars * SAMPLES_PER_BAR
    seg = _tile_clip(clip_lib[block.clip], n)

    if block.lp_sweep is not None:
        seg = lowpass_sweep(seg, block.lp_sweep[0], block.lp_sweep[1], order=3, sample_rate=SAMPLE_RATE)

    if abs(block.gain_start - block.gain_end) > 1e-6:
        ramp = np.linspace(block.gain_start, block.gain_end, n, dtype=np.float32)[:, np.newaxis]
        seg *= ramp
    elif abs(block.gain_start - 1.0) > 1e-6:
        seg *= np.float32(block.gain_start)

    edge = min(n // 4, int(0.005 * SAMPLE_RATE))
    if edge > 1:
        fade = np.linspace(0.0, 1.0, edge, dtype=np.float32)[:, np.newaxis]
        seg[:edge] *= fade
        seg[-edge:] *= fade[::-1]

    return seg


def _build_soft_clip_drive_curve() -> np.ndarray:
    """Build smooth per-sample bus_soft_clip drive automation across all 96 bars."""
    curve = np.full(TOTAL_SAMPLES, 1.5, dtype=np.float32)
    for sec in SECTIONS:
        s0 = bar_to_sample(sec.start_bar - 1)
        s1 = min(TOTAL_SAMPLES, bar_to_sample(sec.end_bar))
        d0, d1 = sec.drive_range
        if sec.name == "Main Melodic Theme":
            # Gently breathe drive upward across each 8-bar chorus phrase
            u = np.linspace(0.0, 1.0, s1 - s0, dtype=np.float64)
            wave_mod = 0.5 * (1.0 - np.cos(4.0 * np.pi * u))
            curve[s0:s1] = (d0 + (d1 - d0) * wave_mod).astype(np.float32)
        else:
            curve[s0:s1] = np.linspace(d0, d1, s1 - s0, dtype=np.float32)
    return curve


def apply_master_bus(
    tracks: dict[str, np.ndarray],
    drive_curve: np.ndarray,
    target_dbfs: float = -1.0,
) -> tuple[np.ndarray, float]:
    """Route sub_bass + mid_bass + tuned chord send into bus_soft_clip, then mix & normalize."""
    # Tuned sub-driven analog glue bus: richer 80s polysynth/string harmonics saturate cleanly
    # alongside mid_bass without overpowering lead_synth or the bassline
    sub_feed = tracks["sub_bass"] * np.float32(TRACK_MIX_GAINS["sub_bass"])
    mid_feed = (
        tracks["mid_bass"] * np.float32(TRACK_MIX_GAINS["mid_bass"])
        + tracks["epiano_chords"] * np.float32(TRACK_MIX_GAINS["epiano_chords"] * 0.18)
    )
    saturated_low_mid = bus_soft_clip(
        sub_feed,
        mid_feed,
        sub_gain=1.2,
        mid_gain=0.34,
        drive=drive_curve,
    )

    # Combine saturated sub/mid glue bus with 12-bit drums, stereo chords, lead & bells
    mix = (
        saturated_low_mid * np.float32(0.86)
        + tracks["drums_12bit"] * np.float32(TRACK_MIX_GAINS["drums_12bit"])
        + tracks["epiano_chords"] * np.float32(TRACK_MIX_GAINS["epiano_chords"] * 0.82)
        + tracks["lead_synth"] * np.float32(TRACK_MIX_GAINS["lead_synth"])
        + tracks["bell_arp"] * np.float32(TRACK_MIX_GAINS["bell_arp"])
    )

    headroom = mix * np.float32(0.56)

    # Gentle bus glue compression
    block = 1024
    num_blocks = max(1, headroom.shape[0] // block)
    trimmed = headroom[: num_blocks * block].reshape(num_blocks, block, 2)
    rms = np.sqrt(np.mean(trimmed * trimmed, axis=(1, 2)) + 1e-9)
    threshold = 0.27
    ratio = 2.1
    comp_gain = np.where(
        rms > threshold,
        (threshold + (rms - threshold) / ratio) / rms,
        1.0,
    ).astype(np.float32)
    gain_curve = np.repeat(comp_gain, block)
    if gain_curve.shape[0] < headroom.shape[0]:
        pad = headroom.shape[0] - gain_curve.shape[0]
        gain_curve = np.concatenate((gain_curve, np.full(pad, comp_gain[-1], dtype=np.float32)))

    glued = soft_clip(headroom * gain_curve[:, np.newaxis], drive=1.22)
    target_peak = 10.0 ** (target_dbfs / 20.0)
    peak = float(np.max(np.abs(glued)))
    norm_scale = target_peak / peak if peak > 1e-9 else 1.0
    return (glued * np.float32(norm_scale)).astype(np.float32), norm_scale


def write_wav_16bit(path: Path, audio: np.ndarray, sample_rate: int = SAMPLE_RATE) -> None:
    """Write float32 stereo/mono NumPy array in [-1, 1] to 16-bit PCM WAV."""
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.asarray(audio, dtype=np.float32)
    channels = 1 if arr.ndim == 1 else arr.shape[1]
    pcm = (np.clip(arr, -1.0, 1.0) * 32767.0).astype("<i2")
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())


def build_arrangement_map() -> dict:
    """Build bar-to-timestamp and live-looper track automation map for player.py."""
    sections_meta = [
        {
            "name": sec.name,
            "start_bar": sec.start_bar,
            "end_bar": sec.end_bar,
            "start_sec": round(bar_to_seconds(sec.start_bar - 1), 4),
            "end_sec": round(bar_to_seconds(sec.end_bar), 4),
            "start_time": format_timestamp(bar_to_seconds(sec.start_bar - 1)),
            "end_time": format_timestamp(bar_to_seconds(sec.end_bar)),
            "drive_range": list(sec.drive_range),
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
            blk: Optional[TrackBlock] = None
            for cand in ARRANGEMENT_GRID[t_name]:
                if cand.start_bar <= bar_num <= cand.end_bar:
                    blk = cand
                    break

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
                f0_frac = idx / float(span)
                f1_frac = (idx + 1) / float(span)
                g0 = blk.gain_start + (blk.gain_end - blk.gain_start) * f0_frac
                g1 = blk.gain_start + (blk.gain_end - blk.gain_start) * f1_frac
                lp_hz: Optional[float] = None
                if blk.lp_sweep is not None:
                    c0, c1 = blk.lp_sweep
                    lp_hz = round(c0 * ((c1 / c0) ** ((idx + 0.5) / float(span))), 1)
                track_states[t_name] = {
                    "active": True,
                    "clip": blk.clip,
                    "gain": round(0.5 * (g0 + g1), 3),
                    "gain_start": round(g0, 3),
                    "gain_end": round(g1, 3),
                    "lp_cutoff_hz": lp_hz,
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
        "chord_style": CHORD_STYLE,
        "unit_label": "BAR",
        "bpm_display": f"{BPM} BPM (58% Swing)",
        "sample_rate": SAMPLE_RATE,
        "bpm": BPM,
        "beats_per_bar": BEATS_PER_BAR,
        "total_bars": TOTAL_BARS,
        "samples_per_beat": SAMPLES_PER_BEAT,
        "samples_per_bar": SAMPLES_PER_BAR,
        "total_samples": TOTAL_SAMPLES,
        "duration_seconds": round(TOTAL_DURATION_SECONDS, 4),
        "duration_formatted": format_timestamp(TOTAL_DURATION_SECONDS),
        "root_note": ROOT_NOTE,
        "scale": SCALE,
        "tracks": list(TRACK_NAMES),
        "sections": sections_meta,
        "bars": bars_meta,
    }


def print_summary_table(arrangement_map: dict) -> None:
    """Print a concise Bar-to-Timestamp summary table to stdout."""
    print()
    print("=" * 102)
    print(
        f"  EVENING BIKE RIDE RENDER COMPLETE  |  "
        f"{BPM} BPM (58% Swing)  |  {ROOT_NOTE} Minor/Dorian  |  "
        f"Chords: {arrangement_map.get('chord_style', CHORD_STYLE)}  |  "
        f"{TOTAL_BARS} Bars ({arrangement_map['duration_formatted']})"
    )
    print("=" * 102)
    print(f"  {'Bars':<10} {'Time':<13} {'Section':<22} {'Drive':<11} {'Active Tracks'}")
    print("-" * 102)
    bars = arrangement_map["bars"]
    for sec in arrangement_map["sections"]:
        sb, eb = sec["start_bar"], sec["end_bar"]
        active = [
            t
            for t in TRACK_NAMES
            if any(bars[b - 1]["tracks"][t]["active"] for b in range(sb, eb + 1))
        ]
        d0, d1 = sec["drive_range"]
        drive_lbl = f"{d0:.1f}->{d1:.1f}x"
        print(
            f"  {sb:02d}-{eb:02d}      {sec['start_time']}-{sec['end_time']:<7} "
            f"{sec['name']:<22} {drive_lbl:<11} {', '.join(active)}"
        )
    print("=" * 102)
    print()


def render_track(
    output_dir: Path = OUTPUT_DIR,
    export_stems: bool = False,
    quiet: bool = False,
    chord_style: str = CHORD_STYLE,
) -> dict:
    """Render the full 96-bar (4:00) Chill Groove track + arrangement_map.json."""
    output_dir.mkdir(parents=True, exist_ok=True)
    if chord_style not in VALID_CHORD_STYLES:
        raise ValueError(f"Unknown chord_style {chord_style!r}; expected one of {VALID_CHORD_STYLES}")

    if not quiet:
        print(
            f"Rendering {TRACK_TITLE} ({TOTAL_BARS} bars @ {BPM} BPM, "
            f"58% swing, CHORD_STYLE={chord_style!r})..."
        )
        print("  Synthesizing reusable chill loops (12-bit drums, dual bass, 80s poly/strings/marimba, lead, bells)...")
    clip_lib = _build_clip_library()

    if not quiet:
        print(f"  Arranging {TOTAL_BARS} bars across {len(TRACK_NAMES)} live-looper tracks...")
    tracks: dict[str, np.ndarray] = {
        name: make_stereo_buffer(TOTAL_SAMPLES) for name in TRACK_NAMES
    }

    grid = dict(ARRANGEMENT_GRID)
    grid["epiano_chords"] = _chord_blocks_for_style(chord_style)

    for t_name in TRACK_NAMES:
        t_buf = tracks[t_name]
        for blk in grid[t_name]:
            s0 = bar_to_sample(blk.start_bar - 1)
            seg = _render_block(blk, clip_lib)
            s1 = min(TOTAL_SAMPLES, s0 + seg.shape[0])
            t_buf[s0:s1] += seg[: s1 - s0]

    # Apply signature chill-electronic FX chains across full continuous tracks
    if not quiet:
        print("  Applying tape wobble (chords), dotted-8th delay (lead/bells/marimba accents)...")
    if chord_style == "marimba":
        tracks["epiano_chords"] = effect_stereo_chorus(
            tracks["epiano_chords"], rate=0.6, depth_ms=3.0, mix=0.32, sample_rate=SAMPLE_RATE
        )
    tracks["epiano_chords"] = effect_tape_wobble(
        tracks["epiano_chords"],
        wow_rate=0.45,
        wow_depth=0.002,
        flutter_rate=5.5,
        flutter_depth=0.0006,
        sample_rate=SAMPLE_RATE,
    )

    # In hybrid mode, layer syncopated Marimba/Xylophone broken-chord accents in Climax (Bars 65-84)
    # fed into dotted-eighth delay for sparkling wooden rhythmic bounce
    if chord_style == "hybrid":
        marimba_bus = make_stereo_buffer(TOTAL_SAMPLES)
        m_blk = TrackBlock(65, 84, "chords_marimba_accents", gain_start=0.55, gain_end=0.72)
        m_s0 = bar_to_sample(m_blk.start_bar - 1)
        m_seg = _render_block(m_blk, clip_lib)
        m_s1 = min(TOTAL_SAMPLES, m_s0 + m_seg.shape[0])
        marimba_bus[m_s0:m_s1] += m_seg[: m_s1 - m_s0]
        marimba_delayed = effect_dotted_delay(
            marimba_bus, bpm=BPM, mix=0.32, feedback=0.40, cutoff_hz=2400.0, sample_rate=SAMPLE_RATE
        )
        tracks["epiano_chords"] += marimba_delayed * np.float32(0.42)

    tracks["lead_synth"] = effect_dotted_delay(
        tracks["lead_synth"], bpm=BPM, mix=0.30, feedback=0.42, cutoff_hz=2200.0, sample_rate=SAMPLE_RATE
    )
    tracks["bell_arp"] = effect_dotted_delay(
        tracks["bell_arp"], bpm=BPM, mix=0.26, feedback=0.38, cutoff_hz=2600.0, sample_rate=SAMPLE_RATE
    )

    if not quiet:
        print("  Mixing via sub-driven bus_soft_clip() + -1.0 dBFS master normalization...")
    drive_curve = _build_soft_clip_drive_curve()
    master_audio, norm_scale = apply_master_bus(tracks, drive_curve=drive_curve, target_dbfs=-1.0)

    master_path = output_dir / MASTER_WAV_PATH.name
    map_path = output_dir / ARRANGEMENT_MAP_PATH.name
    write_wav_16bit(master_path, master_audio, sample_rate=SAMPLE_RATE)
    if not quiet:
        print(f"Wrote master WAV: {master_path}")

    if export_stems:
        stem_scale = np.float32(0.56 * norm_scale)
        for t_name in TRACK_NAMES:
            stem_path = output_dir / f"stem_{t_name}.wav"
            stem_audio = tracks[t_name] * np.float32(TRACK_MIX_GAINS[t_name]) * stem_scale
            if float(np.max(np.abs(stem_audio))) > 0.98:
                stem_audio = soft_clip(stem_audio, drive=1.1) * np.float32(0.95)
            write_wav_16bit(stem_path, stem_audio, sample_rate=SAMPLE_RATE)
            if not quiet:
                print(f"Wrote stem WAV:   {stem_path}")

        # Export combined dual-band bass stem (stem_bass.wav) for bass-reactive visualizer
        bass_stem_path = output_dir / "stem_bass.wav"
        bass_combined = bus_soft_clip(
            tracks["sub_bass"] * np.float32(TRACK_MIX_GAINS["sub_bass"]),
            tracks["mid_bass"] * np.float32(TRACK_MIX_GAINS["mid_bass"]),
            sub_gain=1.2,
            mid_gain=0.34,
            drive=drive_curve,
        ) * stem_scale
        if float(np.max(np.abs(bass_combined))) > 0.98:
            bass_combined = soft_clip(bass_combined, drive=1.1) * np.float32(0.95)
        write_wav_16bit(bass_stem_path, bass_combined, sample_rate=SAMPLE_RATE)
        if not quiet:
            print(f"Wrote stem WAV:   {bass_stem_path}")

    arrangement_map = build_arrangement_map()
    with map_path.open("w", encoding="utf-8") as fh:
        json.dump(arrangement_map, fh, indent=2)
    if not quiet:
        print(f"Wrote timeline:   {map_path}")
        print_summary_table(arrangement_map)

    return arrangement_map


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Render the 96-bar (4:00) Evening Bike Ride procedural track."
    )
    parser.add_argument(
        "--stems",
        action="store_true",
        help="Also export stem WAVs including output/evening_bike_ride/stem_bass.wav.",
    )
    return parser.parse_args()


def main() -> None:
    """CLI entrypoint when running tracks/evening_bike_ride/song.py directly."""
    args = _parse_args()
    render_track(output_dir=OUTPUT_DIR, export_stems=args.stems, quiet=False)


if __name__ == "__main__":
    main()
