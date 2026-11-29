# copyright 2026 Dustin Massop, License: GPLv2
"""Declarative 160-bar live-looper arrangement, automation, sidechain ducking & renderer."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Callable, Optional
import wave

import numpy as np

from tracks.sunset.config import (
    ARRANGEMENT_MAP_PATH,
    BEATS_PER_BAR,
    BPM,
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
    bar_to_sample,
    bar_to_seconds,
    format_timestamp,
)
from tracks.sunset.patterns import (
    bass_grungy_drop,
    bass_sub_pulse,
    drums_brazilian_groove,
    drums_full_drift,
    drums_intro_sparse,
    melody_breakdown_arp,
    melody_cowbell_high,
    melody_cowbell_main,
)
from synth import (
    lowpass_filter,
    lowpass_sweep,
    make_stereo_buffer,
    ping_pong_delay,
    soft_clip,
)


@dataclass(frozen=True)
class SectionSpec:
    """Named structural section spanning 1-based inclusive bars [start_bar, end_bar]."""

    name: str
    start_bar: int
    end_bar: int
    description: str


@dataclass(frozen=True)
class TrackBlock:
    """Declarative clip placement and automation over 1-based inclusive bars."""

    start_bar: int
    end_bar: int
    clip: str
    gain_start: float = 1.0
    gain_end: float = 1.0
    lp_sweep: Optional[tuple[float, float]] = None
    delay_mix: float = 0.0


# 160-bar (~4m 55s at 130 BPM) structural arc
SECTIONS: tuple[SectionSpec, ...] = (
    SectionSpec(
        "Intro",
        1,
        16,
        "Filtered cowbell + sparse rimshots with opening low-pass sweep",
    ),
    SectionSpec(
        "Groove Lock",
        17,
        32,
        "Brazilian tamborzao percussion + clean sub pulse",
    ),
    SectionSpec(
        "Drop 1",
        33,
        64,
        "Full drift drums, grungy 808s, and main cowbell hook",
    ),
    SectionSpec(
        "Melodic Breakdown",
        65,
        80,
        "Kick/bass drop out; atmospheric arp + delayed cowbell",
    ),
    SectionSpec(
        "Brazilian Switch-Up",
        81,
        112,
        "Ramping tamborzao intensity, sliding 808s, octave cowbells",
    ),
    SectionSpec(
        "Climax",
        113,
        144,
        "All 5 tracks layered with 4-bar fills and filter sweeps",
    ),
    SectionSpec(
        "Outro",
        145,
        160,
        "Progressive live-looper mute-outs every 4 bars + closing LP sweep",
    ),
)


# Declarative 160-bar arrangement grid across the 5 named live-looper tracks
ARRANGEMENT_GRID: dict[str, tuple[TrackBlock, ...]] = {
    "kick_snare": (
        # Intro: sparse rimshots fading in smoothly
        TrackBlock(1, 16, "drums_intro_sparse_ks", gain_start=0.55, gain_end=0.90),
        # Groove Lock: Brazilian syncopated kick/rim lock
        TrackBlock(17, 32, "drums_brazilian_ks", gain_start=0.92, gain_end=1.00),
        # Drop 1: full hard-hitting drift kick/snare (4-bar phrases + fill at end)
        TrackBlock(33, 60, "drums_full_drift_ks", gain_start=1.00, gain_end=1.00),
        TrackBlock(61, 64, "drums_full_drift_fill_ks", gain_start=1.00, gain_end=1.00),
        # Melodic Breakdown (65-80): muted
        # Brazilian Switch-Up: ramping syncopated Brazilian -> full drift hybrid
        TrackBlock(81, 96, "drums_brazilian_ks", gain_start=0.95, gain_end=1.00),
        TrackBlock(97, 108, "drums_full_drift_ks", gain_start=1.00, gain_end=1.00),
        TrackBlock(109, 112, "drums_full_drift_fill_ks", gain_start=1.00, gain_end=1.00),
        # Climax: 4-bar alternating full drift & fill variations
        TrackBlock(113, 116, "drums_full_drift_fill_ks", gain_start=1.00, gain_end=1.00),
        TrackBlock(117, 120, "drums_full_drift_ks", gain_start=1.00, gain_end=1.00),
        TrackBlock(121, 124, "drums_full_drift_fill_ks", gain_start=1.00, gain_end=1.00),
        TrackBlock(125, 128, "drums_full_drift_fill_ks", gain_start=1.00, gain_end=1.00),
        TrackBlock(129, 132, "drums_full_drift_ks", gain_start=1.00, gain_end=1.00),
        TrackBlock(133, 136, "drums_full_drift_fill_ks", gain_start=1.00, gain_end=1.00),
        TrackBlock(137, 140, "drums_full_drift_ks", gain_start=1.00, gain_end=1.00),
        TrackBlock(141, 144, "drums_full_drift_fill_ks", gain_start=1.00, gain_end=1.00),
        # Outro: stays in through bar 152, muted at bar 153
        TrackBlock(145, 152, "drums_brazilian_ks", gain_start=0.95, gain_end=0.80),
    ),
    "perc_hats": (
        # Intro: soft hats & woodblocks entering bars 5-16
        TrackBlock(
            5, 16, "drums_intro_sparse_ph", gain_start=0.35, gain_end=0.85, lp_sweep=(1200.0, 12000.0)
        ),
        # Groove Lock: Afro-Brazilian tamborzao percussion bounce
        TrackBlock(17, 32, "drums_brazilian_ph", gain_start=0.88, gain_end=1.00),
        # Drop 1: 16th/32nd drift hat rolls + perc accents
        TrackBlock(33, 60, "drums_full_drift_ph", gain_start=0.96, gain_end=1.00),
        TrackBlock(61, 64, "drums_full_drift_fill_ph", gain_start=1.00, gain_end=1.05),
        # Melodic Breakdown: subtle filtered hat shimmer rising in second half
        TrackBlock(
            73, 80, "drums_intro_sparse_ph", gain_start=0.25, gain_end=0.82, lp_sweep=(900.0, 9500.0)
        ),
        # Brazilian Switch-Up: progressive percussion intensity ramp
        TrackBlock(81, 96, "drums_brazilian_ph", gain_start=0.82, gain_end=1.00),
        TrackBlock(97, 108, "drums_brazilian_hot_ph", gain_start=0.95, gain_end=1.05),
        TrackBlock(109, 112, "drums_full_drift_fill_ph", gain_start=1.00, gain_end=1.08),
        # Climax: full drift rolls + 4-bar tamborzao fills with sweep energy
        TrackBlock(113, 120, "drums_full_drift_fill_ph", gain_start=1.00, gain_end=1.00),
        TrackBlock(
            121, 128, "drums_brazilian_hot_ph", gain_start=0.96, gain_end=1.05, lp_sweep=(3500.0, 14000.0)
        ),
        TrackBlock(129, 136, "drums_full_drift_fill_ph", gain_start=1.00, gain_end=1.05),
        TrackBlock(137, 144, "drums_full_drift_fill_ph", gain_start=1.02, gain_end=1.08),
        # Outro: stays in through bar 156, closing filter sweep bars 153-156, muted at 157
        TrackBlock(145, 152, "drums_brazilian_ph", gain_start=0.92, gain_end=0.78),
        TrackBlock(
            153, 156, "drums_intro_sparse_ph", gain_start=0.72, gain_end=0.25, lp_sweep=(9000.0, 1200.0)
        ),
    ),
    "bass_808": (
        # Intro (1-16): muted
        # Groove Lock: clean pulsing F minor sub bass
        TrackBlock(17, 32, "bass_sub_pulse", gain_start=0.85, gain_end=1.00),
        # Drop 1: heavy grungy split-band 808s
        TrackBlock(33, 64, "bass_grungy_drop", gain_start=1.00, gain_end=1.00),
        # Melodic Breakdown (65-80): muted
        # Brazilian Switch-Up: sliding 808s with octave jumps
        TrackBlock(81, 112, "bass_grungy_slide", gain_start=0.95, gain_end=1.05),
        # Climax: maximum grit 808 drive
        TrackBlock(113, 144, "bass_grungy_climax", gain_start=1.02, gain_end=1.05),
        # Outro: drops out after bar 148
        TrackBlock(145, 148, "bass_grungy_drop", gain_start=0.92, gain_end=0.65),
    ),
    "cowbell_lead": (
        # Intro: filtered cowbell hook ramping cutoff wide open
        TrackBlock(
            1, 16, "melody_cowbell_main", gain_start=0.55, gain_end=0.95, lp_sweep=(420.0, 4600.0)
        ),
        # Groove Lock: subtle teased cowbell entering in bars 25-32
        TrackBlock(
            25, 32, "melody_cowbell_main", gain_start=0.30, gain_end=0.88, lp_sweep=(650.0, 4800.0)
        ),
        # Drop 1: driving main phonk cowbell hook
        TrackBlock(33, 64, "melody_cowbell_main", gain_start=1.00, gain_end=1.00),
        # Melodic Breakdown: spacious ping-pong delayed cowbell
        TrackBlock(
            65,
            80,
            "melody_cowbell_main",
            gain_start=0.72,
            gain_end=0.88,
            lp_sweep=(1100.0, 4200.0),
            delay_mix=0.42,
        ),
        # Brazilian Switch-Up: octave-up cowbell with rhythmic counter-notes
        TrackBlock(81, 112, "melody_cowbell_high", gain_start=0.94, gain_end=1.02),
        # Climax: main & high cowbell alternation with full presence
        TrackBlock(113, 128, "melody_cowbell_high", gain_start=1.00, gain_end=1.04),
        TrackBlock(129, 144, "melody_cowbell_main", gain_start=1.02, gain_end=1.00),
        # Outro: carries through to bar 160 with closing low-pass sweep & smooth fade-out
        TrackBlock(145, 152, "melody_cowbell_main", gain_start=0.92, gain_end=0.82),
        TrackBlock(
            153,
            160,
            "melody_cowbell_main",
            gain_start=0.80,
            gain_end=0.05,
            lp_sweep=(5200.0, 280.0),
            delay_mix=0.35,
        ),
    ),
    "atmosphere_arp": (
        # Subtle pre-drop atmosphere lift in second half of Drop 1
        TrackBlock(
            49, 64, "melody_breakdown_arp", gain_start=0.18, gain_end=0.52, lp_sweep=(750.0, 2400.0)
        ),
        # Melodic Breakdown: front-and-center lush atmospheric arpeggio
        TrackBlock(
            65, 80, "melody_breakdown_arp", gain_start=0.88, gain_end=1.00, lp_sweep=(900.0, 4200.0)
        ),
        # Brazilian Switch-Up: subtle shimmer returning in bars 97-112
        TrackBlock(
            97, 112, "melody_breakdown_arp", gain_start=0.28, gain_end=0.65, lp_sweep=(800.0, 3200.0)
        ),
        # Climax: full atmospheric layer sweeping dynamically across waves
        TrackBlock(
            113, 128, "melody_breakdown_arp", gain_start=0.72, gain_end=0.92, lp_sweep=(1200.0, 4800.0)
        ),
        TrackBlock(
            129, 144, "melody_breakdown_arp", gain_start=0.92, gain_end=0.78, lp_sweep=(4600.0, 1800.0)
        ),
        # Outro (145-160): first track muted in progressive live-looper outro
    ),
}

# Mix balance per track before master glue bus (preserves clean headroom)
TRACK_MIX_GAINS: dict[str, float] = {
    "kick_snare": 0.95,
    "perc_hats": 0.62,
    "bass_808": 0.88,
    "cowbell_lead": 0.72,
    "atmosphere_arp": 0.52,
}


def _build_clip_library() -> dict[str, np.ndarray]:
    """Synthesize and cache every reusable loop clip once per render."""
    clip_builders: dict[str, Callable[[], np.ndarray]] = {
        "drums_intro_sparse_ks": lambda: drums_intro_sparse(bars=2, layer="kick_snare"),
        "drums_intro_sparse_ph": lambda: drums_intro_sparse(bars=2, layer="perc_hats"),
        "drums_brazilian_ks": lambda: drums_brazilian_groove(bars=2, layer="kick_snare"),
        "drums_brazilian_ph": lambda: drums_brazilian_groove(
            bars=2, layer="perc_hats", intensity=1.0
        ),
        "drums_brazilian_hot_ph": lambda: drums_brazilian_groove(
            bars=2, layer="perc_hats", intensity=1.22
        ),
        "drums_full_drift_ks": lambda: drums_full_drift(bars=4, layer="kick_snare", fill=False),
        "drums_full_drift_ph": lambda: drums_full_drift(bars=4, layer="perc_hats", fill=False),
        "drums_full_drift_fill_ks": lambda: drums_full_drift(
            bars=4, layer="kick_snare", fill=True
        ),
        "drums_full_drift_fill_ph": lambda: drums_full_drift(
            bars=4, layer="perc_hats", fill=True
        ),
        "bass_sub_pulse": lambda: bass_sub_pulse(bars=2),
        "bass_grungy_drop": lambda: bass_grungy_drop(bars=4, variant="main"),
        "bass_grungy_slide": lambda: bass_grungy_drop(bars=4, variant="slide"),
        "bass_grungy_climax": lambda: bass_grungy_drop(bars=4, variant="climax"),
        "melody_cowbell_main": lambda: melody_cowbell_main(bars=4),
        "melody_cowbell_high": lambda: melody_cowbell_high(bars=4),
        "melody_breakdown_arp": lambda: melody_breakdown_arp(bars=4),
    }
    return {name: fn() for name, fn in clip_builders.items()}


def section_for_bar(bar_number: int) -> SectionSpec:
    """Return the SectionSpec containing a 1-based bar number."""
    for sec in SECTIONS:
        if sec.start_bar <= bar_number <= sec.end_bar:
            return sec
    return SECTIONS[-1]


def _tile_clip_to_samples(clip: np.ndarray, target_samples: int) -> np.ndarray:
    """Tile a loop clip to exact integer target_samples without phase drift."""
    clip_len = clip.shape[0]
    if clip_len <= 0 or target_samples <= 0:
        return make_stereo_buffer(target_samples)
    reps = (target_samples + clip_len - 1) // clip_len
    tiled = np.tile(clip, (reps, 1))
    return tiled[:target_samples].astype(np.float32, copy=True)


def _render_track_block(block: TrackBlock, clip_lib: dict[str, np.ndarray]) -> np.ndarray:
    """Render a single TrackBlock with sample-accurate automation & optional FX."""
    num_bars = block.end_bar - block.start_bar + 1
    num_samples = num_bars * SAMPLES_PER_BAR
    segment = _tile_clip_to_samples(clip_lib[block.clip], num_samples)

    if block.delay_mix > 0.0:
        segment = ping_pong_delay(
            segment,
            delay_samples=int(round(SAMPLES_PER_BEAT * 0.75)),
            feedback=0.45,
            mix=block.delay_mix,
            damp_hz=3000.0,
        )

    if block.lp_sweep is not None:
        segment = lowpass_sweep(
            segment,
            start_hz=block.lp_sweep[0],
            end_hz=block.lp_sweep[1],
            order=4,
            sample_rate=SAMPLE_RATE,
        )

    # Sample-accurate linear volume ramp across block
    if abs(block.gain_start - block.gain_end) > 1e-6:
        ramp = np.linspace(
            block.gain_start, block.gain_end, num_samples, dtype=np.float32
        )
        segment *= ramp[:, np.newaxis]
    elif abs(block.gain_start - 1.0) > 1e-6:
        segment *= np.float32(block.gain_start)

    # Tiny 4 ms edge fades to eliminate any click on block entry/exit
    edge = min(num_samples // 4, int(0.004 * SAMPLE_RATE))
    if edge > 1:
        fade_in = np.linspace(0.0, 1.0, edge, dtype=np.float32)[:, np.newaxis]
        fade_out = np.linspace(1.0, 0.0, edge, dtype=np.float32)[:, np.newaxis]
        segment[:edge] *= fade_in
        segment[-edge:] *= fade_out

    return segment


def compute_sidechain_envelope(
    kick_snare_track: np.ndarray,
    duck_depth: float = 0.50,
    release_ms: float = 130.0,
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    """Generate a gain envelope from kick transients on kick_snare (~50% duck over 130 ms)."""
    n = kick_snare_track.shape[0]
    if n == 0:
        return np.ones(0, dtype=np.float32)

    # Isolate sub-kick energy (< 115 Hz) so rimshots/snares do not false-trigger
    mono = 0.5 * (kick_snare_track[:, 0] + kick_snare_track[:, 1])
    sub_kick = lowpass_filter(mono, 115.0, order=4, sample_rate=sample_rate)

    block_size = max(1, int(0.002 * sample_rate))  # 2 ms detection frames
    num_blocks = n // block_size
    if num_blocks == 0:
        return np.ones(n, dtype=np.float32)

    trimmed = np.abs(sub_kick[: num_blocks * block_size]).reshape(num_blocks, block_size)
    block_peak = trimmed.max(axis=1)
    max_level = float(block_peak.max())
    if max_level < 1e-4:
        return np.ones(n, dtype=np.float32)

    threshold = max_level * 0.22
    min_gap_blocks = max(1, int(0.075 * sample_rate / block_size))
    onsets: list[int] = []
    last_block = -min_gap_blocks

    above = np.flatnonzero(block_peak >= threshold)
    for blk in above:
        blk_int = int(blk)
        if blk_int - last_block >= min_gap_blocks:
            onsets.append(blk_int * block_size)
            last_block = blk_int

    env = np.ones(n, dtype=np.float32)
    attack_len = max(1, int(0.0025 * sample_rate))
    release_len = max(1, int((release_ms / 1000.0) * sample_rate))
    depth = float(np.clip(duck_depth, 0.0, 0.95))

    attack_curve = np.linspace(1.0, 1.0 - depth, attack_len, dtype=np.float32)
    t_rel = np.linspace(0.0, 1.0, release_len, dtype=np.float32)
    # Smooth exponential-like recovery over 130 ms
    release_curve = (1.0 - depth * np.exp(-3.8 * t_rel)).astype(np.float32)
    release_curve[-1] = 1.0
    duck_shape = np.concatenate((attack_curve, release_curve))
    shape_len = duck_shape.shape[0]

    for onset in onsets:
        end = min(n, onset + shape_len)
        seg_len = end - onset
        env[onset:end] = np.minimum(env[onset:end], duck_shape[:seg_len])

    return env


def apply_master_bus(
    tracks: dict[str, np.ndarray],
    target_dbfs: float = -1.0,
) -> tuple[np.ndarray, float]:
    """Sum tracks with headroom, apply subtle glue compression/soft-clipping & normalize."""
    mix = make_stereo_buffer(TOTAL_SAMPLES)
    for name in TRACK_NAMES:
        mix += tracks[name] * np.float32(TRACK_MIX_GAINS[name])

    # Headroom scaling before bus glue
    headroom_mix = mix * np.float32(0.58)

    # Subtle RMS glue compression (gentle dynamic leveling)
    block = 1024
    num_blocks = max(1, headroom_mix.shape[0] // block)
    trimmed = headroom_mix[: num_blocks * block].reshape(num_blocks, block, 2)
    rms = np.sqrt(np.mean(trimmed * trimmed, axis=(1, 2)) + 1e-9)
    threshold = 0.28
    ratio = 2.2
    comp_gain = np.where(
        rms > threshold,
        (threshold + (rms - threshold) / ratio) / rms,
        1.0,
    ).astype(np.float32)
    gain_curve = np.repeat(comp_gain, block)
    if gain_curve.shape[0] < headroom_mix.shape[0]:
        pad_len = headroom_mix.shape[0] - gain_curve.shape[0]
        gain_curve = np.concatenate((gain_curve, np.full(pad_len, comp_gain[-1], dtype=np.float32)))

    glued = headroom_mix * gain_curve[:, np.newaxis]
    glued = soft_clip(glued, drive=1.35)

    # Peak normalize to -1.0 dBFS
    target_peak = 10.0 ** (target_dbfs / 20.0)
    peak = float(np.max(np.abs(glued)))
    norm_scale = target_peak / peak if peak > 1e-9 else 1.0
    master = (glued * np.float32(norm_scale)).astype(np.float32)
    return master, norm_scale


def write_wav_16bit(path: Path, audio: np.ndarray, sample_rate: int = SAMPLE_RATE) -> None:
    """Write a float32 stereo/mono NumPy array in [-1, 1] to a 16-bit PCM WAV file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.asarray(audio, dtype=np.float32)
    if arr.ndim == 1:
        channels = 1
    elif arr.ndim == 2 and arr.shape[1] == 2:
        channels = 2
    else:
        raise ValueError(f"Unsupported audio shape for WAV export: {arr.shape}")

    clipped = np.clip(arr, -1.0, 1.0)
    pcm = (clipped * 32767.0).astype("<i2")

    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())


def build_arrangement_map() -> dict:
    """Build declarative bar-to-timestamp and live-looper track automation map."""
    sections_meta = [
        {
            "name": sec.name,
            "start_bar": sec.start_bar,
            "end_bar": sec.end_bar,
            "start_sec": round(bar_to_seconds(sec.start_bar - 1), 4),
            "end_sec": round(bar_to_seconds(sec.end_bar), 4),
            "start_time": format_timestamp(bar_to_seconds(sec.start_bar - 1)),
            "end_time": format_timestamp(bar_to_seconds(sec.end_bar)),
            "description": sec.description,
        }
        for sec in SECTIONS
    ]

    bars_meta: list[dict] = []
    for bar_num in range(1, TOTAL_BARS + 1):
        sec = section_for_bar(bar_num)
        start_samp = bar_to_sample(bar_num - 1)
        end_samp = bar_to_sample(bar_num)
        start_sec = start_samp / float(SAMPLE_RATE)
        end_sec = end_samp / float(SAMPLE_RATE)

        track_states: dict[str, dict] = {}
        for t_name in TRACK_NAMES:
            active_block: Optional[TrackBlock] = None
            for blk in ARRANGEMENT_GRID[t_name]:
                if blk.start_bar <= bar_num <= blk.end_bar:
                    active_block = blk
                    break

            if active_block is None:
                track_states[t_name] = {
                    "active": False,
                    "clip": None,
                    "gain": 0.0,
                    "gain_start": 0.0,
                    "gain_end": 0.0,
                    "lp_cutoff_hz": None,
                }
            else:
                span = max(1, active_block.end_bar - active_block.start_bar + 1)
                idx = bar_num - active_block.start_bar
                frac0 = idx / float(span)
                frac1 = (idx + 1) / float(span)
                g0 = active_block.gain_start + (
                    active_block.gain_end - active_block.gain_start
                ) * frac0
                g1 = active_block.gain_start + (
                    active_block.gain_end - active_block.gain_start
                ) * frac1
                g_mid = 0.5 * (g0 + g1)

                lp_hz: Optional[float] = None
                if active_block.lp_sweep is not None:
                    f0, f1 = active_block.lp_sweep
                    frac_mid = (idx + 0.5) / float(span)
                    lp_hz = round(f0 * ((f1 / f0) ** frac_mid), 1)

                track_states[t_name] = {
                    "active": True,
                    "clip": active_block.clip,
                    "gain": round(g_mid, 3),
                    "gain_start": round(g0, 3),
                    "gain_end": round(g1, 3),
                    "lp_cutoff_hz": lp_hz,
                }

        bars_meta.append(
            {
                "bar": bar_num,
                "section": sec.name,
                "start_sample": start_samp,
                "end_sample": end_samp,
                "start_sec": round(start_sec, 4),
                "end_sec": round(end_sec, 4),
                "start_time": format_timestamp(start_sec),
                "tracks": track_states,
            }
        )

    return {
        "track_name": TRACK_ID,
        "title": TRACK_TITLE,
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
    print("=" * 78)
    print(
        f"  DRIFT / BRAZILIAN PHONK RENDER COMPLETE  |  "
        f"{arrangement_map['bpm']} BPM  |  {arrangement_map['root_note']} "
        f"{arrangement_map['scale'].replace('_', ' ').title()}  |  "
        f"{arrangement_map['total_bars']} Bars ({arrangement_map['duration_formatted']})"
    )
    print("=" * 78)
    print(f"  {'Bars':<11} {'Start':<8} {'End':<8} {'Section':<22} {'Active Tracks'}")
    print("-" * 78)
    bars = arrangement_map["bars"]
    for sec in arrangement_map["sections"]:
        s_bar = sec["start_bar"]
        e_bar = sec["end_bar"]
        active_set = [
            t
            for t in TRACK_NAMES
            if any(bars[b - 1]["tracks"][t]["active"] for b in range(s_bar, e_bar + 1))
        ]
        bar_span = f"{s_bar:03d}-{e_bar:03d}"
        print(
            f"  {bar_span:<11} {sec['start_time']:<8} {sec['end_time']:<8} "
            f"{sec['name']:<22} {', '.join(active_set)}"
        )
    print("=" * 78)
    print()


def render_track(
    output_dir: Path = OUTPUT_DIR,
    export_stems: bool = False,
    quiet: bool = False,
) -> dict:
    """Render the full 160-bar arrangement, export WAV(s) + arrangement_map.json."""
    output_dir.mkdir(parents=True, exist_ok=True)

    if not quiet:
        print("Synthesizing reusable loop clips...")
    clip_lib = _build_clip_library()

    if not quiet:
        print(f"Arranging {TOTAL_BARS} bars across {len(TRACK_NAMES)} tracks...")
    tracks: dict[str, np.ndarray] = {
        name: make_stereo_buffer(TOTAL_SAMPLES) for name in TRACK_NAMES
    }

    for track_name in TRACK_NAMES:
        track_buf = tracks[track_name]
        for block in ARRANGEMENT_GRID[track_name]:
            start_samp = bar_to_sample(block.start_bar - 1)
            seg = _render_track_block(block, clip_lib)
            end_samp = min(TOTAL_SAMPLES, start_samp + seg.shape[0])
            track_buf[start_samp:end_samp] += seg[: end_samp - start_samp]

    # Sidechain ducking derived from kick_snare (~50% duck over 130 ms)
    if not quiet:
        print("Applying kick-triggered sidechain ducking to bass_808 and cowbell_lead...")
    sc_env = compute_sidechain_envelope(
        tracks["kick_snare"],
        duck_depth=0.50,
        release_ms=130.0,
        sample_rate=SAMPLE_RATE,
    )
    tracks["bass_808"] *= sc_env[:, np.newaxis]
    tracks["cowbell_lead"] *= sc_env[:, np.newaxis]

    if not quiet:
        print("Mixing master bus (glue compression + -1.0 dBFS normalization)...")
    master_audio, norm_scale = apply_master_bus(tracks, target_dbfs=-1.0)

    master_path = output_dir / MASTER_WAV_PATH.name
    map_path = output_dir / ARRANGEMENT_MAP_PATH.name

    write_wav_16bit(master_path, master_audio, sample_rate=SAMPLE_RATE)
    if not quiet:
        print(f"Wrote master WAV: {master_path}")

    if export_stems:
        stem_scale = np.float32(0.58 * norm_scale)
        for track_name in TRACK_NAMES:
            stem_path = output_dir / f"stem_{track_name}.wav"
            stem_audio = (
                tracks[track_name]
                * np.float32(TRACK_MIX_GAINS[track_name])
                * stem_scale
            )
            peak = float(np.max(np.abs(stem_audio)))
            if peak > 0.98:
                stem_audio = soft_clip(stem_audio, drive=1.1) * np.float32(0.95)
            write_wav_16bit(stem_path, stem_audio, sample_rate=SAMPLE_RATE)
            if not quiet:
                print(f"Wrote stem WAV:   {stem_path}")

    arrangement_map = build_arrangement_map()
    with map_path.open("w", encoding="utf-8") as fh:
        json.dump(arrangement_map, fh, indent=2)
    if not quiet:
        print(f"Wrote timeline:   {map_path}")
        print_summary_table(arrangement_map)

    return arrangement_map


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Render the 160-bar drift / Brazilian phonk arrangement."
    )
    parser.add_argument(
        "--stems",
        action="store_true",
        help="Also export individual stem WAVs (output/stem_*.wav).",
    )
    return parser.parse_args()


def main() -> None:
    """CLI entrypoint when running arrange.py directly."""
    args = _parse_args()
    render_track(output_dir=OUTPUT_DIR, export_stems=args.stems, quiet=False)


if __name__ == "__main__":
    main()
