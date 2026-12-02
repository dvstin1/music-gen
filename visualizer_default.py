#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright 2026 Dustin Massop
"""Default audio-reactive visualizer: Harmonic Interference Orbs (2D/2.5D Pygame + NumPy).

Automatically used for any track without a dedicated custom 3D visualizer.
Supports live 960x720 @ 60 FPS preview (--visualize) and deterministic headless
1280x960 @ 30 FPS H.264/AAC MP4 export (--export-video) muxed with master.ogg.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time

import numpy as np

from audio_io import load_audio_stereo_and_mono
from config import (
    SAMPLE_RATE,
    format_timestamp,
    track_map_path,
    track_master_ogg,
    track_output_dir,
)

# Preview & export display geometry
PREVIEW_W: int = 960
PREVIEW_H: int = 720
PREVIEW_FPS: int = 60
EXPORT_W: int = 1280
EXPORT_H: int = 960
EXPORT_FPS: int = 30

# Sculpture, physics & title choreography constants
NUM_ORBS: int = 14
NUM_BOKEH: int = 18
TITLE_INTRO_SEC: float = 6.0
TITLE_OUTRO_SEC: float = 6.0
ORB_BASE_MAX_SPEED: float = 240.0
ORB_DAMPING_60FPS: float = 0.94
ORB_RESTITUTION: float = 0.78
ORB_WALL_RESTITUTION: float = 0.74

# Stem name priority hints for optional stem enrichment (graceful fallback to master.ogg)
_BASS_STEM_HINTS: tuple[str, ...] = (
    "stem_bass.ogg",
    "stem_reese_bass.ogg",
    "stem_sub_bass.ogg",
    "stem_synth_bass.ogg",
    "stem_bass_808.ogg",
)
_MELODY_STEM_HINTS: tuple[str, ...] = (
    "stem_main_melody.ogg",
    "stem_lead_melody.ogg",
    "stem_lead_brass_hook.ogg",
    "stem_lead_synth.ogg",
    "stem_cowbell_lead.ogg",
)


# ---------------------------------------------------------------------------
# Color Palettes (Track-Adaptive 4-Color Schemes + Smooth Section Shifts)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class OrbPalette:
    """Four-color visual palette: deep backdrop, primary orb, secondary orb, accent glow."""

    bg_deep: tuple[int, int, int]
    primary: tuple[int, int, int]
    secondary: tuple[int, int, int]
    accent: tuple[int, int, int]

    def as_arrays(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return palette colors as float32 RGB arrays."""
        return (
            np.array(self.bg_deep, dtype=np.float32),
            np.array(self.primary, dtype=np.float32),
            np.array(self.secondary, dtype=np.float32),
            np.array(self.accent, dtype=np.float32),
        )


def _blend_rgb(
    col_a: tuple[int, int, int],
    col_b: tuple[int, int, int],
    frac: float,
) -> tuple[int, int, int]:
    """Linearly interpolate two RGB tuples with clamped fraction in [0, 1]."""
    k = max(0.0, min(1.0, float(frac)))
    return (
        int(round(col_a[0] * (1.0 - k) + col_b[0] * k)),
        int(round(col_a[1] * (1.0 - k) + col_b[1] * k)),
        int(round(col_a[2] * (1.0 - k) + col_b[2] * k)),
    )


def _blend_palette(pal_a: OrbPalette, pal_b: OrbPalette, frac: float) -> OrbPalette:
    """Smoothly blend two OrbPalette instances."""
    return OrbPalette(
        bg_deep=_blend_rgb(pal_a.bg_deep, pal_b.bg_deep, frac),
        primary=_blend_rgb(pal_a.primary, pal_b.primary, frac),
        secondary=_blend_rgb(pal_a.secondary, pal_b.secondary, frac),
        accent=_blend_rgb(pal_a.accent, pal_b.accent, frac),
    )


def _hsv_to_rgb255(hue: float, sat: float, val: float) -> tuple[int, int, int]:
    """Convert normalized HSV in [0, 1] to an integer (R, G, B) tuple."""
    h = (hue % 1.0) * 6.0
    i = int(math.floor(h)) % 6
    f = h - math.floor(h)
    p = val * (1.0 - sat)
    q = val * (1.0 - f * sat)
    t = val * (1.0 - (1.0 - f) * sat)
    rgb_map = (
        (val, t, p),
        (q, val, p),
        (p, val, t),
        (p, q, val),
        (t, p, val),
        (val, p, q),
    )
    r, g, b = rgb_map[i]
    return (int(round(r * 255)), int(round(g * 255)), int(round(b * 255)))


# Curated multi-section 4-color themes keyed by track family
_TRACK_THEME_LIBRARY: dict[str, tuple[OrbPalette, ...]] = {
    "crimson": (
        OrbPalette((14, 8, 18), (218, 48, 72), (242, 134, 58), (255, 206, 138)),
        OrbPalette((10, 10, 24), (178, 54, 152), (240, 82, 96), (132, 214, 245)),
        OrbPalette((18, 9, 14), (244, 62, 54), (255, 168, 64), (255, 232, 174)),
        OrbPalette((10, 12, 26), (92, 118, 224), (186, 68, 138), (248, 182, 124)),
    ),
    "baile": (
        OrbPalette((12, 8, 24), (214, 56, 178), (46, 206, 214), (255, 198, 88)),
        OrbPalette((16, 8, 22), (246, 78, 124), (138, 86, 244), (92, 236, 212)),
        OrbPalette((10, 14, 26), (56, 194, 228), (232, 82, 168), (255, 214, 118)),
    ),
    "sunlit": (
        OrbPalette((12, 14, 30), (246, 118, 102), (255, 196, 108), (88, 218, 226)),
        OrbPalette((16, 12, 32), (226, 88, 156), (255, 162, 92), (126, 228, 240)),
        OrbPalette((10, 18, 32), (76, 198, 224), (248, 144, 106), (255, 226, 152)),
    ),
    "sunset": (
        OrbPalette((18, 9, 20), (236, 94, 66), (184, 62, 146), (255, 202, 104)),
        OrbPalette((14, 10, 24), (198, 66, 136), (248, 136, 72), (255, 222, 146)),
        OrbPalette((12, 12, 24), (244, 116, 58), (112, 164, 238), (255, 196, 118)),
    ),
    "skeleton": (
        OrbPalette((9, 13, 18), (64, 218, 166), (238, 118, 52), (226, 240, 248)),
        OrbPalette((14, 10, 18), (240, 96, 48), (94, 216, 232), (255, 218, 136)),
        OrbPalette((10, 14, 22), (82, 204, 244), (156, 234, 168), (255, 168, 92)),
    ),
    "calm": (
        OrbPalette((10, 16, 24), (82, 174, 216), (126, 214, 186), (236, 218, 168)),
        OrbPalette((12, 14, 26), (128, 148, 228), (92, 204, 198), (244, 198, 152)),
        OrbPalette((14, 15, 24), (104, 192, 188), (178, 154, 226), (248, 224, 178)),
    ),
}


def select_track_palettes(amap: dict) -> tuple[OrbPalette, ...]:
    """Select a rich multi-section 4-color palette sequence tailored to the track."""
    name = str(amap.get("track_name", "")).lower()
    scale = str(amap.get("scale", "")).lower()
    bpm = float(amap.get("bpm", amap.get("bpm_high", 120.0)))

    for family, pals in _TRACK_THEME_LIBRARY.items():
        if family in name:
            return pals
    if "bird" in name or "bike" in name or "bath" in name:
        return _TRACK_THEME_LIBRARY["calm"]

    # Deterministic procedural palette for any future track based on name, scale & BPM
    digest = hashlib.sha256(f"{name}:{scale}".encode("utf-8")).digest()
    base_hue = digest[0] / 255.0
    sat = 0.72 if bpm >= 120.0 else 0.56
    if "major" in scale or "dorian" in scale:
        spread = 0.14
    else:
        spread = 0.24

    palettes: list[OrbPalette] = []
    for idx in range(4):
        h0 = (base_hue + idx * 0.085) % 1.0
        bg = _hsv_to_rgb255((h0 + 0.04) % 1.0, 0.45, 0.10)
        pri = _hsv_to_rgb255(h0, sat, 0.90)
        sec = _hsv_to_rgb255((h0 + spread) % 1.0, min(0.9, sat + 0.08), 0.88)
        acc = _hsv_to_rgb255((h0 + 0.52) % 1.0, 0.55, 0.96)
        palettes.append(OrbPalette(bg, pri, sec, acc))
    return tuple(palettes)


# ---------------------------------------------------------------------------
# Multi-Band Audio, Stereo Width, Optional Stem & Transient Extraction
# ---------------------------------------------------------------------------


@dataclass
class AudioEnvelopes:
    """Precomputed per-frame multi-band audio, stereo width, onset & section state."""

    duration_sec: float
    fps: int
    total_frames: int
    bpm: float
    title_display: str
    subtitle_display: str
    sub_bass: np.ndarray        # 20-120 Hz [0..1]
    low_mid: np.ndarray         # 120-500 Hz [0..1]
    presence: np.ndarray        # 500-3500 Hz [0..1]
    air: np.ndarray             # 3500-16000 Hz [0..1]
    stereo_width: np.ndarray    # L-R width [0..1]
    onset: np.ndarray           # Broadband transient spikes [0..1]
    bass_onset: np.ndarray      # Sub/kick impact triggers [0..1]
    section_a: np.ndarray       # Primary section index per frame
    section_b: np.ndarray       # Neighbor section index for smooth boundary blend
    section_blend: np.ndarray   # Crossfade weight [0..1] toward section_b
    palettes: tuple[OrbPalette, ...]


def _smooth_envelope(arr: np.ndarray, attack: float = 0.55, release: float = 0.16) -> np.ndarray:
    """Apply fast-attack, smooth-release exponential envelope follower."""
    out = np.empty_like(arr, dtype=np.float32)
    cur = 0.0
    a_up = float(np.clip(attack, 0.05, 1.0))
    a_dn = float(np.clip(release, 0.01, 1.0))
    for idx, val in enumerate(arr):
        v = float(val)
        cur = cur + (v - cur) * (a_up if v > cur else a_dn)
        out[idx] = cur
    return out


def _norm_percentile(arr: np.ndarray, pct: float = 98.0) -> np.ndarray:
    """Normalize positive signal cleanly into [0, 1] using a robust upper percentile."""
    if arr.size == 0:
        return arr.astype(np.float32)
    ref = float(np.percentile(arr, pct))
    if ref < 1e-6:
        ref = float(np.max(arr))
    if ref < 1e-6:
        return np.zeros_like(arr, dtype=np.float32)
    return np.clip(arr / ref, 0.0, 1.0).astype(np.float32)


def format_track_title_and_subtitle(amap: dict, track_name: str) -> tuple[str, str]:
    """Format clean display title and subtle 'BPM • KEY' subtitle from arrangement_map."""
    raw_title = str(amap.get("title", "")).strip()
    if raw_title:
        # Strip trailing parenthetical metadata like "(136 BPM Brazilian Phonk)"
        cleaned = re.sub(r"\s*\([^)]*\)\s*$", "", raw_title).strip()
        title_display = cleaned if cleaned else raw_title
    else:
        title_display = track_name.replace("_", " ").title()

    bpm_raw = amap.get("bpm_display") or amap.get("bpm")
    if isinstance(bpm_raw, (int, float)):
        bpm_str = f"{int(round(float(bpm_raw)))} BPM"
    elif isinstance(bpm_raw, str) and bpm_raw.strip():
        bpm_str = re.sub(r"\s*\([^)]*\)", "", bpm_raw).strip()
    else:
        bpm_str = ""

    root = str(amap.get("root_note", "")).strip()
    scale_raw = str(amap.get("scale", "")).strip()
    key_str = ""
    if root and scale_raw:
        scale_clean = scale_raw.replace("_", " ")
        # Avoid duplicate root prefix such as "G g minor phrygian dominant"
        if scale_clean.lower().startswith(root.lower() + " "):
            key_str = scale_clean.title()
        else:
            key_str = f"{root} {scale_clean.title()}"
    elif root:
        key_str = root

    parts = [p for p in (bpm_str, key_str.upper() if key_str else "") if p]
    subtitle_display = "  •  ".join(parts)
    return title_display, subtitle_display


def _build_section_curves(
    amap: dict,
    total_frames: int,
    fps: int,
    num_palettes: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute per-frame section palette indices with 2.0s smooth boundary crossfades."""
    sections = amap.get("sections", [])
    sec_a = np.zeros(total_frames, dtype=np.int32)
    sec_b = np.zeros(total_frames, dtype=np.int32)
    blend = np.zeros(total_frames, dtype=np.float32)

    if not sections or num_palettes <= 1:
        return sec_a, sec_b, blend

    bounds: list[tuple[int, int, int]] = []
    for idx, sec in enumerate(sections):
        f0 = max(0, int(round(float(sec.get("start_sec", 0.0)) * fps)))
        end_sec_def = total_frames / float(fps)
        f1 = min(total_frames, int(round(float(sec.get("end_sec", end_sec_def)) * fps)))
        pal_i = idx % num_palettes
        sec_a[f0:f1] = pal_i
        sec_b[f0:f1] = pal_i
        bounds.append((f0, f1, pal_i))

    xfade_half = max(4, int(round(1.0 * fps)))
    for b_idx in range(1, len(bounds)):
        f_mid = bounds[b_idx][0]
        prev_pal = bounds[b_idx - 1][2]
        next_pal = bounds[b_idx][2]
        s0 = max(0, f_mid - xfade_half)
        s1 = min(total_frames, f_mid + xfade_half)
        if s1 <= s0:
            continue
        u = np.linspace(0.0, 1.0, s1 - s0, dtype=np.float32)
        smooth_u = (0.5 * (1.0 - np.cos(np.pi * u))).astype(np.float32)
        sec_a[s0:s1] = prev_pal
        sec_b[s0:s1] = next_pal
        blend[s0:s1] = smooth_u

    return sec_a, sec_b, blend


def extract_audio_envelopes(
    stereo: np.ndarray,
    mono: np.ndarray,
    sr: int,
    amap: dict,
    fps: int = PREVIEW_FPS,
    stem_monos: dict[str, np.ndarray] | None = None,
) -> AudioEnvelopes:
    """Precompute multi-band, stereo-width, onset, and section envelopes at target FPS."""
    n_samples = mono.shape[0]
    duration_sec = n_samples / float(sr)
    total_frames = max(1, int(round(duration_sec * fps)))
    hop = max(1, int(round(sr / float(fps))))
    win_n = 2048
    half_w = win_n // 2
    window = np.hanning(win_n).astype(np.float32)
    freqs = np.fft.rfftfreq(win_n, d=1.0 / float(sr))

    m_sub = (freqs >= 20.0) & (freqs < 120.0)
    m_lmid = (freqs >= 120.0) & (freqs < 500.0)
    m_pres = (freqs >= 500.0) & (freqs < 3500.0)
    m_air = (freqs >= 3500.0) & (freqs <= 16000.0)
    m_flux = (freqs >= 45.0) & (freqs <= 12000.0)
    m_bflux = (freqs >= 20.0) & (freqs < 180.0)

    raw_sub = np.zeros(total_frames, dtype=np.float32)
    raw_lmid = np.zeros(total_frames, dtype=np.float32)
    raw_pres = np.zeros(total_frames, dtype=np.float32)
    raw_air = np.zeros(total_frames, dtype=np.float32)
    raw_width = np.zeros(total_frames, dtype=np.float32)
    raw_onset = np.zeros(total_frames, dtype=np.float32)
    raw_bonset = np.zeros(total_frames, dtype=np.float32)

    stems = stem_monos or {}
    bass_stem = stems.get("bass")
    mel_stem = stems.get("melody")
    raw_bass_stem = np.zeros(total_frames, dtype=np.float32)
    raw_mel_stem = np.zeros(total_frames, dtype=np.float32)

    # Pad mono once so every frame gets an exact 2048-sample centered FFT slice
    padded_mono = np.pad(mono.astype(np.float32), (half_w, half_w))
    stereo_f = stereo.astype(np.float32) / 32768.0
    side_sig = 0.5 * (stereo_f[:, 0] - stereo_f[:, 1])
    mid_sig = 0.5 * (stereo_f[:, 0] + stereo_f[:, 1])

    prev_spec = np.zeros(freqs.shape[0], dtype=np.float32)

    for f_idx in range(total_frames):
        center = f_idx * hop
        seg = padded_mono[center : center + win_n]
        if seg.shape[0] < win_n:
            seg = np.pad(seg, (0, win_n - seg.shape[0]))
        spec = np.abs(np.fft.rfft(seg * window)).astype(np.float32)

        raw_sub[f_idx] = float(np.sqrt(np.mean(spec[m_sub] ** 2)))
        raw_lmid[f_idx] = float(np.sqrt(np.mean(spec[m_lmid] ** 2)))
        raw_pres[f_idx] = float(np.sqrt(np.mean(spec[m_pres] ** 2)))
        raw_air[f_idx] = float(np.sqrt(np.mean(spec[m_air] ** 2)))

        diff = np.maximum(0.0, spec - prev_spec * np.float32(0.84))
        raw_onset[f_idx] = float(np.mean(diff[m_flux]))
        raw_bonset[f_idx] = float(np.mean(diff[m_bflux]))
        prev_spec = spec

        s0 = min(n_samples, center)
        s1 = min(n_samples, s0 + hop)
        if s1 > s0:
            side_rms = float(np.sqrt(np.mean(side_sig[s0:s1] ** 2)))
            mid_rms = float(np.sqrt(np.mean(mid_sig[s0:s1] ** 2)))
            raw_width[f_idx] = side_rms / max(0.015, mid_rms + side_rms)

            if bass_stem is not None and s0 < bass_stem.shape[0]:
                b_seg = bass_stem[s0 : min(bass_stem.shape[0], s1)]
                if b_seg.size > 0:
                    raw_bass_stem[f_idx] = float(np.sqrt(np.mean(b_seg * b_seg)))
            if mel_stem is not None and s0 < mel_stem.shape[0]:
                m_seg = mel_stem[s0 : min(mel_stem.shape[0], s1)]
                if m_seg.size > 0:
                    raw_mel_stem[f_idx] = float(np.sqrt(np.mean(m_seg * m_seg)))

    sub_n = _norm_percentile(raw_sub, 98.0)
    if bass_stem is not None and float(np.max(raw_bass_stem)) > 1e-4:
        sub_n = np.clip(0.45 * sub_n + 0.55 * _norm_percentile(raw_bass_stem, 98.0), 0.0, 1.0)

    pres_n = _norm_percentile(raw_pres, 98.0)
    if mel_stem is not None and float(np.max(raw_mel_stem)) > 1e-4:
        pres_n = np.clip(0.65 * pres_n + 0.35 * _norm_percentile(raw_mel_stem, 98.0), 0.0, 1.0)

    fps_scale = 30.0 / float(max(15, fps))
    sub_env = _smooth_envelope(sub_n, attack=0.58, release=0.18 * fps_scale)
    lmid_env = _smooth_envelope(
        _norm_percentile(raw_lmid, 98.0), attack=0.45, release=0.16 * fps_scale
    )
    pres_env = _smooth_envelope(pres_n, attack=0.50, release=0.18 * fps_scale)
    air_env = _smooth_envelope(
        _norm_percentile(raw_air, 98.0), attack=0.52, release=0.20 * fps_scale
    )
    width_env = _smooth_envelope(
        _norm_percentile(raw_width, 96.0), attack=0.25, release=0.10 * fps_scale
    )
    onset_env = _smooth_envelope(
        _norm_percentile(raw_onset, 98.5), attack=0.85, release=0.24 * fps_scale
    )
    bonset_env = _smooth_envelope(
        _norm_percentile(raw_bonset, 98.5), attack=0.88, release=0.22 * fps_scale
    )

    palettes = select_track_palettes(amap)
    sec_a, sec_b, sec_blend = _build_section_curves(amap, total_frames, fps, len(palettes))
    title_disp, sub_disp = format_track_title_and_subtitle(
        amap, str(amap.get("track_name", "Track"))
    )

    return AudioEnvelopes(
        duration_sec=duration_sec,
        fps=fps,
        total_frames=total_frames,
        bpm=float(amap.get("bpm", amap.get("bpm_high", 120.0))),
        title_display=title_disp,
        subtitle_display=sub_disp,
        sub_bass=sub_env,
        low_mid=lmid_env,
        presence=pres_env,
        air=air_env,
        stereo_width=width_env,
        onset=onset_env,
        bass_onset=bonset_env,
        section_a=sec_a,
        section_b=sec_b,
        section_blend=sec_blend,
        palettes=palettes,
    )


def _load_optional_stems(track_name: str) -> dict[str, np.ndarray]:
    """Load optional bass/melody stems from output/<track>/ if present on disk."""
    out_dir = track_output_dir(track_name)
    stems: dict[str, np.ndarray] = {}
    if not out_dir.exists():
        return stems

    for fname in _BASS_STEM_HINTS:
        p = out_dir / fname
        if p.exists():
            try:
                _, mono, _ = load_audio_stereo_and_mono(p, sample_rate=SAMPLE_RATE)
                stems["bass"] = mono
                break
            except (OSError, RuntimeError):
                pass

    for fname in _MELODY_STEM_HINTS:
        p = out_dir / fname
        if p.exists():
            try:
                _, mono, _ = load_audio_stereo_and_mono(p, sample_rate=SAMPLE_RATE)
                stems["melody"] = mono
                break
            except (OSError, RuntimeError):
                pass

    return stems


# ---------------------------------------------------------------------------
# Pre-Simulated Deterministic Shockwave Rings & Title Choreography
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ShockwaveRing:
    """Expanding circular shockwave spawned by heavy sub/kick transients."""

    start_frame: int
    duration_frames: int
    strength: float
    color_slot: int  # 0=primary, 1=secondary, 2=accent


def simulate_shockwaves(audio: AudioEnvelopes) -> list[list[ShockwaveRing]]:
    """Deterministically precompute expanding shockwave rings per frame."""
    n_frames = audio.total_frames
    by_frame: list[list[ShockwaveRing]] = [[] for _ in range(n_frames)]
    cooldown = 0
    min_gap = max(4, int(round(0.24 * audio.fps)))
    ring_dur = max(12, int(round(1.35 * audio.fps)))
    spawn_idx = 0

    for f_idx in range(n_frames):
        if cooldown > 0:
            cooldown -= 1
            continue
        b_imp = float(audio.bass_onset[f_idx])
        sub_v = float(audio.sub_bass[f_idx])
        if b_imp > 0.44 and sub_v > 0.28:
            ring = ShockwaveRing(
                start_frame=f_idx,
                duration_frames=ring_dur,
                strength=min(1.0, 0.55 + 0.55 * b_imp),
                color_slot=spawn_idx % 3,
            )
            spawn_idx += 1
            end_f = min(n_frames, f_idx + ring_dur)
            for k in range(f_idx, end_f):
                by_frame[k].append(ring)
            cooldown = min_gap

    return by_frame


def _smoothstep(edge0: float, edge1: float, val: float) -> float:
    """Smooth cubic Hermite interpolation in [0, 1]."""
    if edge1 <= edge0:
        return 1.0 if val >= edge1 else 0.0
    t = max(0.0, min(1.0, (val - edge0) / (edge1 - edge0)))
    return t * t * (3.0 - 2.0 * t)


def compute_title_choreography(
    t_sec: float,
    duration_sec: float,
    width: int,
    height: int,
) -> tuple[float, float, float, float, float]:
    """Return (pos_x, pos_y, scale, title_alpha, subtitle_alpha) for clean title motion.

    - First ~6 seconds: large centered prominence fading in cleanly.
    - Middle of track: smoothly shrinks & glides to a subtle bottom-left corner watermark.
    - Final ~6 seconds: smoothly expands back to large centered prominence before fading out.
    """
    dur = max(1.0, float(duration_sec))
    t = max(0.0, min(dur, float(t_sec)))

    # 1.0 = large centered hero state, 0.0 = small corner watermark
    intro_hold = min(TITLE_INTRO_SEC, dur * 0.35)
    outro_start = max(intro_hold + 1.0, dur - min(TITLE_OUTRO_SEC, dur * 0.35))

    intro_shrink = _smoothstep(intro_hold - 1.2, intro_hold + 0.9, t)
    outro_expand = _smoothstep(outro_start - 0.9, outro_start + 1.2, t)
    hero = max(1.0 - intro_shrink, outro_expand)

    fade_in = _smoothstep(0.0, 1.1, t)
    fade_out = 1.0 - _smoothstep(max(0.0, dur - 1.1), dur, t)
    edge_vis = fade_in * fade_out

    scale = 0.36 + 0.64 * hero
    title_alpha = (0.38 + 0.60 * hero) * edge_vis
    subtitle_alpha = (hero ** 1.6) * 0.82 * edge_vis

    cx = width * 0.5
    cy = height * 0.50
    corner_x = width * 0.038
    corner_y = height * 0.935

    px = corner_x * (1.0 - hero) + cx * hero
    py = corner_y * (1.0 - hero) + cy * hero
    return (px, py, scale, title_alpha, subtitle_alpha)


# ---------------------------------------------------------------------------
# Cached Alpha Sprite Generators (Vectorized NumPy -> 60 FPS Performance)
# ---------------------------------------------------------------------------


def _make_radial_sprite(
    pygame_mod,
    size: int,
    rgb: tuple[int, int, int],
    alpha_field: np.ndarray,
) -> object:
    """Create a per-pixel alpha pygame.Surface from a (size, size) float alpha field."""
    surf = pygame_mod.Surface((size, size), pygame_mod.SRCALPHA)
    arr_rgb = pygame_mod.surfarray.pixels3d(surf)
    arr_a = pygame_mod.surfarray.pixels_alpha(surf)
    arr_rgb[:, :, 0] = rgb[0]
    arr_rgb[:, :, 1] = rgb[1]
    arr_rgb[:, :, 2] = rgb[2]
    arr_a[:, :] = np.clip(alpha_field * 255.0, 0.0, 255.0).astype(np.uint8)
    del arr_rgb, arr_a
    return surf


def _build_sprite_templates(pygame_mod) -> dict[str, object]:
    """Pre-render reusable white/black radial alpha templates for shadows, glass & glow."""
    size = 128
    coords = np.linspace(-1.0, 1.0, size, dtype=np.float32)
    xx, yy = np.meshgrid(coords, coords, indexing="ij")
    rr = np.sqrt(xx * xx + yy * yy)

    # 1) Soft Gaussian drop shadow
    shadow_a = np.exp(-3.4 * rr * rr) * np.clip((1.0 - rr) * 3.5, 0.0, 1.0) * 0.62
    shadow_surf = _make_radial_sprite(pygame_mod, size, (4, 6, 12), shadow_a)

    # 2) Soft radial glow halo (used with additive blending / alpha scaling)
    glow_a = np.exp(-4.2 * rr * rr) * np.clip((1.0 - rr) * 2.5, 0.0, 1.0)
    glow_surf = _make_radial_sprite(pygame_mod, size, (255, 255, 255), glow_a)

    # 3) Translucent shaded glass sphere interior (Fresnel edge + soft off-center body glow)
    inside = np.clip((0.94 - rr) * 18.0, 0.0, 1.0)
    core_dist = np.sqrt((xx + 0.24) ** 2 + (yy + 0.26) ** 2)
    body_shade = 0.28 + 0.42 * np.exp(-1.9 * core_dist * core_dist) + 0.30 * (rr ** 2.6)
    glass_a = inside * np.clip(body_shade, 0.0, 0.88) * 0.72
    glass_surf = _make_radial_sprite(pygame_mod, size, (255, 255, 255), glass_a)

    # 4) Specular rim highlight crescent (upper-left crisp gloss + subtle lower-right bounce)
    rim_band = np.exp(-((rr - 0.78) / 0.11) ** 2)
    ang = np.arctan2(yy, xx)
    upper_left = np.clip(np.cos(ang + 2.35), 0.0, 1.0) ** 3.2
    lower_right = np.clip(np.cos(ang - 0.78), 0.0, 1.0) ** 4.0 * 0.35
    spot = np.exp(-(((xx + 0.34) / 0.22) ** 2 + ((yy + 0.36) / 0.16) ** 2)) * 0.65
    spec_a = inside * np.clip(rim_band * (upper_left * 0.92 + lower_right) + spot, 0.0, 1.0)
    spec_surf = _make_radial_sprite(pygame_mod, size, (255, 255, 255), spec_a)

    return {
        "shadow": shadow_surf,
        "glow": glow_surf,
        "glass": glass_surf,
        "spec": spec_surf,
    }


def _tint_surface(pygame_mod, base_surf, rgb: tuple[int, int, int], alpha_mult: float = 1.0):
    """Return a tinted copy of a white alpha template surface."""
    tinted = base_surf.copy()
    a_val = int(max(0, min(255, round(alpha_mult * 255))))
    tinted.fill((rgb[0], rgb[1], rgb[2], a_val), special_flags=pygame_mod.BLEND_RGBA_MULT)
    return tinted


# ---------------------------------------------------------------------------
# Physics-Driven Orb Simulation (Inertia, Speed Cap, Elastic Collisions)
# ---------------------------------------------------------------------------


@dataclass
class OrbBody:
    """Physical state for one floating glass orb."""

    x: float
    y: float
    vx: float
    vy: float
    radius: float
    mass: float
    z: float = 0.55
    collision_glow: float = 0.0


@dataclass
class OrbPhysicsCache:
    """Pre-simulated deterministic physics trajectories across all frames."""

    positions: np.ndarray        # (F, N, 2) float32
    velocities: np.ndarray       # (F, N, 2) float32
    radii: np.ndarray            # (F, N) float32
    depths: np.ndarray           # (F, N) float32
    collision_glow: np.ndarray   # (F, N) float32
    max_speed: float


def clamp_orb_speed(orb: OrbBody, max_speed: float) -> None:
    """Enforce hard upper speed cap hypot(vx, vy) <= max_speed."""
    spd = math.hypot(orb.vx, orb.vy)
    if spd > max_speed and spd > 1e-9:
        sc = max_speed / spd
        orb.vx *= sc
        orb.vy *= sc


def resolve_orb_collisions(
    orbs: list[OrbBody],
    restitution: float = ORB_RESTITUTION,
    max_speed: float = ORB_BASE_MAX_SPEED,
    clearance: float = 1.5,
) -> int:
    """Resolve pairwise circle overlaps with momentum-conserving elastic bounce."""
    hits = 0
    n = len(orbs)
    for i in range(n):
        oi = orbs[i]
        inv_mi = 1.0 / max(0.1, oi.mass)
        for j in range(i + 1, n):
            oj = orbs[j]
            dx = oj.x - oi.x
            dy = oj.y - oi.y
            dist = math.hypot(dx, dy)
            min_dist = oi.radius + oj.radius + clearance
            if dist >= min_dist:
                continue

            hits += 1
            if dist > 1e-6:
                nx = dx / dist
                ny = dy / dist
            else:
                nx, ny = 1.0, 0.0

            inv_mj = 1.0 / max(0.1, oj.mass)
            inv_sum = inv_mi + inv_mj
            overlap = min_dist - dist
            oi.x -= nx * overlap * (inv_mi / inv_sum)
            oi.y -= ny * overlap * (inv_mi / inv_sum)
            oj.x += nx * overlap * (inv_mj / inv_sum)
            oj.y += ny * overlap * (inv_mj / inv_sum)

            rvx = oj.vx - oi.vx
            rvy = oj.vy - oi.vy
            vn = rvx * nx + rvy * ny
            if vn < 0.0:
                j_imp = -(1.0 + restitution) * vn / inv_sum
                oi.vx -= j_imp * inv_mi * nx
                oi.vy -= j_imp * inv_mi * ny
                oj.vx += j_imp * inv_mj * nx
                oj.vy += j_imp * inv_mj * ny

                pulse = min(1.0, 0.42 + abs(vn) / max(1.0, max_speed))
                oi.collision_glow = max(oi.collision_glow, pulse)
                oj.collision_glow = max(oj.collision_glow, pulse)
                clamp_orb_speed(oi, max_speed)
                clamp_orb_speed(oj, max_speed)
    return hits


def apply_boundary_cushion(
    orb: OrbBody,
    width: float,
    height: float,
    dt: float,
    margin: float,
    cushion: float,
    max_speed: float,
) -> None:
    """Apply soft wall cushion forces and organic elastic boundary bounce."""
    lo_x = margin + orb.radius
    hi_x = max(lo_x, width - margin - orb.radius)
    lo_y = margin + orb.radius
    hi_y = max(lo_y, height - margin - orb.radius)

    # Smooth repulsive cushion inside outer margin band
    k_wall = 9.5
    if orb.x < lo_x + cushion:
        orb.vx += (k_wall * (lo_x + cushion - orb.x) / max(0.5, orb.mass)) * dt
    elif orb.x > hi_x - cushion:
        orb.vx -= (k_wall * (orb.x - (hi_x - cushion)) / max(0.5, orb.mass)) * dt

    if orb.y < lo_y + cushion:
        orb.vy += (k_wall * (lo_y + cushion - orb.y) / max(0.5, orb.mass)) * dt
    elif orb.y > hi_y - cushion:
        orb.vy -= (k_wall * (orb.y - (hi_y - cushion)) / max(0.5, orb.mass)) * dt

    # Hard framed clamp with gentle elastic bounce so orbs never clip off-screen
    if orb.x < lo_x:
        orb.x = lo_x
        if orb.vx < 0.0:
            orb.vx = -orb.vx * ORB_WALL_RESTITUTION
    elif orb.x > hi_x:
        orb.x = hi_x
        if orb.vx > 0.0:
            orb.vx = -orb.vx * ORB_WALL_RESTITUTION

    if orb.y < lo_y:
        orb.y = lo_y
        if orb.vy < 0.0:
            orb.vy = -orb.vy * ORB_WALL_RESTITUTION
    elif orb.y > hi_y:
        orb.y = hi_y
        if orb.vy > 0.0:
            orb.vy = -orb.vy * ORB_WALL_RESTITUTION

    clamp_orb_speed(orb, max_speed)


def build_default_orb_specs() -> list[dict[str, float | int]]:
    """Build deterministic orbital parameters for the 14 orbiting glass orbs."""
    golden_angle = math.pi * (3.0 - math.sqrt(5.0))
    harmonic_ratios = (
        (1.0, 2.0),
        (2.0, 3.0),
        (3.0, 2.0),
        (3.0, 4.0),
        (2.0, 5.0),
        (4.0, 3.0),
        (5.0, 4.0),
    )
    specs: list[dict[str, float | int]] = []
    for idx in range(NUM_ORBS):
        shell = 0 if idx < 6 else 1
        fx, fy = harmonic_ratios[idx % len(harmonic_ratios)]
        base_rad = (0.22 + 0.045 * (idx % 3)) if shell == 0 else (0.34 + 0.055 * (idx % 4))
        orb_sz = (25.0 - 1.6 * (idx % 3)) if shell == 0 else (18.5 - 1.1 * (idx % 4))
        specs.append(
            {
                "idx": idx,
                "shell": shell,
                "base_angle": idx * golden_angle,
                "base_radius": base_rad,
                "orb_size": orb_sz,
                "freq_x": fx,
                "freq_y": fy,
                "phase_z": idx * 0.87,
                "band_role": idx % 3,
                "color_role": idx % 3,
            }
        )
    return specs


def simulate_orb_physics(
    audio: AudioEnvelopes,
    orb_specs: list[dict[str, float | int]],
    width: int,
    height: int,
) -> OrbPhysicsCache:
    """Deterministically integrate force, inertia, damping, speed cap & elastic collisions."""
    n_frames = audio.total_frames
    n_orbs = len(orb_specs)
    dt = 1.0 / float(max(1, audio.fps))
    scale_ref = min(width, height) / 720.0
    min_dim = float(min(width, height))
    max_speed = ORB_BASE_MAX_SPEED * scale_ref
    damp = ORB_DAMPING_60FPS ** (60.0 * dt)
    margin = 20.0 * scale_ref
    cushion = 54.0 * scale_ref
    tempo_rad = (audio.bpm / 120.0) * 0.36

    orbs: list[OrbBody] = []
    for spec in orb_specs:
        ang0 = float(spec["base_angle"])
        r_orb0 = min_dim * float(spec["base_radius"])
        r_px = float(spec["orb_size"]) * scale_ref
        mass = max(1.0, (r_px / max(1.0, 18.0 * scale_ref)) ** 2)
        orbs.append(
            OrbBody(
                x=width * 0.5 + r_orb0 * math.cos(ang0),
                y=height * 0.5 + r_orb0 * math.sin(ang0),
                vx=0.0,
                vy=0.0,
                radius=r_px,
                mass=mass,
                z=0.55,
                collision_glow=0.0,
            )
        )

    positions = np.zeros((n_frames, n_orbs, 2), dtype=np.float32)
    velocities = np.zeros((n_frames, n_orbs, 2), dtype=np.float32)
    radii = np.zeros((n_frames, n_orbs), dtype=np.float32)
    depths = np.zeros((n_frames, n_orbs), dtype=np.float32)
    glows = np.zeros((n_frames, n_orbs), dtype=np.float32)

    glow_decay = math.exp(-dt / 0.24)
    rad_lerp = 1.0 - math.exp(-dt / 0.14)

    for f_idx in range(n_frames):
        t_sec = f_idx * dt
        sub = float(audio.sub_bass[f_idx])
        lmid = float(audio.low_mid[f_idx])
        pres = float(audio.presence[f_idx])
        air = float(audio.air[f_idx])
        stereo_w = float(audio.stereo_width[f_idx])
        bonset = float(audio.bass_onset[f_idx])

        cx = width * 0.5 + math.sin(t_sec * 0.42) * 14.0 * scale_ref * (0.5 + stereo_w)
        cy = height * 0.5 + math.cos(t_sec * 0.34) * 10.0 * scale_ref
        core_r = (58.0 + 26.0 * sub + 10.0 * bonset) * scale_ref
        x_stretch = 1.05 + 0.26 * stereo_w

        for idx, (orb, spec) in enumerate(zip(orbs, orb_specs)):
            role = int(spec["band_role"])
            band_v = lmid if role == 0 else (pres if role == 1 else air)
            shell = int(spec["shell"])
            ang0 = float(spec["base_angle"])
            spin = (0.54 if shell == 0 else -0.34) * tempo_rad
            theta = ang0 + t_sec * spin

            # Smooth target orbital attractor (steering force prevents snapping)
            r_target_orb = min_dim * float(spec["base_radius"]) * (0.92 + 0.18 * lmid)
            lobe = 0.12 + 0.12 * pres
            tx = cx + (
                r_target_orb * math.cos(theta) * x_stretch
                + r_target_orb * lobe * math.sin(float(spec["freq_x"]) * theta + t_sec * 0.4)
            )
            ty = cy + (
                r_target_orb * math.sin(theta) * 0.94
                + r_target_orb * lobe * math.cos(float(spec["freq_y"]) * theta - t_sec * 0.35)
            )

            # Steering spring + Sub-Bass radial push + Presence/Air tangential swirl
            dx_c = orb.x - cx
            dy_c = orb.y - cy
            dist_c = max(12.0, math.hypot(dx_c, dy_c))
            rx, ry = dx_c / dist_c, dy_c / dist_c
            swirl_dir = 1.0 if shell == 0 else -1.0
            tx_u, ty_u = -ry * swirl_dir, rx * swirl_dir

            radial_imp = (190.0 * sub + 260.0 * bonset) * scale_ref
            swirl_imp = (165.0 * pres + 135.0 * air) * scale_ref
            fx = 3.2 * (tx - orb.x) + rx * radial_imp + tx_u * swirl_imp
            fy = 3.2 * (ty - orb.y) + ry * radial_imp + ty_u * swirl_imp

            orb.vx = (orb.vx + (fx / orb.mass) * dt) * damp
            orb.vy = (orb.vy + (fy / orb.mass) * dt) * damp
            clamp_orb_speed(orb, max_speed)
            orb.x += orb.vx * dt
            orb.y += orb.vy * dt

            # Smooth inertial depth & radius
            orb.z = 0.55 + 0.45 * math.sin(theta * 0.8 + float(spec["phase_z"]) + t_sec * 0.32)
            p_scale = 0.80 + 0.32 * orb.z
            r_goal = float(spec["orb_size"]) * scale_ref * p_scale * (0.92 + 0.26 * band_v)
            orb.radius += (r_goal - orb.radius) * rad_lerp
            orb.mass = max(1.0, (orb.radius / max(1.0, 18.0 * scale_ref)) ** 2)
            orb.collision_glow *= glow_decay

            # Elastic bounce off central sub-core so orbs orbit gracefully around it
            dx_k = orb.x - cx
            dy_k = orb.y - cy
            d_k = math.hypot(dx_k, dy_k)
            min_core = core_r + orb.radius + 6.0 * scale_ref
            if d_k < min_core:
                nx_k = dx_k / d_k if d_k > 1e-6 else math.cos(theta)
                ny_k = dy_k / d_k if d_k > 1e-6 else math.sin(theta)
                orb.x = cx + nx_k * min_core
                orb.y = cy + ny_k * min_core
                vn_k = orb.vx * nx_k + orb.vy * ny_k
                if vn_k < 0.0:
                    orb.vx -= (1.0 + ORB_RESTITUTION) * vn_k * nx_k
                    orb.vy -= (1.0 + ORB_RESTITUTION) * vn_k * ny_k
                    orb.collision_glow = max(orb.collision_glow, 0.55)
                    clamp_orb_speed(orb, max_speed)

        # Pairwise elastic circle-to-circle collisions (2 passes for crisp separation)
        clearance = 2.0 * scale_ref
        resolve_orb_collisions(orbs, ORB_RESTITUTION, max_speed, clearance=clearance)
        resolve_orb_collisions(orbs, ORB_RESTITUTION, max_speed, clearance=clearance)

        for idx, orb in enumerate(orbs):
            apply_boundary_cushion(orb, float(width), float(height), dt, margin, cushion, max_speed)
            positions[f_idx, idx, 0] = orb.x
            positions[f_idx, idx, 1] = orb.y
            velocities[f_idx, idx, 0] = orb.vx
            velocities[f_idx, idx, 1] = orb.vy
            radii[f_idx, idx] = orb.radius
            depths[f_idx, idx] = orb.z
            glows[f_idx, idx] = orb.collision_glow

    return OrbPhysicsCache(
        positions=positions,
        velocities=velocities,
        radii=radii,
        depths=depths,
        collision_glow=glows,
        max_speed=max_speed,
    )


# ---------------------------------------------------------------------------
# Harmonic Interference Orbs Renderer
# ---------------------------------------------------------------------------


class HarmonicOrbsRenderer:
    """Bespoke 2D/2.5D kinetic glass-orb sculpture renderer synced to AudioEnvelopes."""

    def __init__(
        self,
        pygame_mod,
        audio: AudioEnvelopes,
        width: int = PREVIEW_W,
        height: int = PREVIEW_H,
    ) -> None:
        self.pg = pygame_mod
        self.audio = audio
        self.width = int(width)
        self.height = int(height)
        self.scale_ref = min(self.width, self.height) / 720.0

        self.canvas = pygame_mod.Surface((self.width, self.height))
        self.fx_layer = pygame_mod.Surface((self.width, self.height), pygame_mod.SRCALPHA)
        self.sprites = _build_sprite_templates(pygame_mod)
        self.shockwaves = simulate_shockwaves(audio)

        # Quantized sprite cache to avoid redundant smoothscale allocations at 60 FPS
        self._scaled_cache: dict[tuple[str, int], object] = {}

        # Precompute normalized vertical backdrop gradient field (0 at top -> 1 at bottom)
        y_lin = np.linspace(0.0, 1.0, self.height, dtype=np.float32)
        self._bg_grad = np.broadcast_to(y_lin[:, np.newaxis], (self.height, self.width))
        self._bg_surface = pygame_mod.Surface((self.width, self.height))
        self._last_bg_key: tuple[int, int, int] | None = None

        # Deterministic parallax bokeh discs (x_norm, y_norm, depth, radius_px, vx, vy, phase)
        rng_bg = np.random.default_rng(90421)
        self.bokeh_specs: list[tuple[float, float, float, float, float, float, float]] = []
        for _ in range(NUM_BOKEH):
            depth = float(rng_bg.uniform(0.25, 0.90))
            rad = float(rng_bg.uniform(26.0, 96.0)) * depth * self.scale_ref
            self.bokeh_specs.append(
                (
                    float(rng_bg.uniform(0.0, 1.0)),
                    float(rng_bg.uniform(0.0, 1.0)),
                    depth,
                    rad,
                    float(rng_bg.uniform(-0.008, 0.008)) * depth,
                    float(rng_bg.uniform(-0.006, 0.006)) * depth,
                    float(rng_bg.uniform(0.0, 2.0 * math.pi)),
                )
            )

        # 14 Harmonic Lissajous / phyllotaxis glass orbs driven by physics simulation
        self.orb_specs = build_default_orb_specs()
        self.physics = simulate_orb_physics(audio, self.orb_specs, self.width, self.height)

        # Clean sans-serif fonts for title choreography (cached by quantized pixel size)
        self._font_cache: dict[tuple[int, bool], object] = {}

    def _get_font(self, px_size: int, bold: bool = False):
        size_q = max(11, int(round(px_size)))
        key = (size_q, bold)
        if key not in self._font_cache:
            self._font_cache[key] = self.pg.font.SysFont(
                "dejavusans,arial,helvetica", size_q, bold=bold
            )
        return self._font_cache[key]

    def _get_scaled_template(self, name: str, diameter: int):
        d_q = max(8, int(round(diameter / 2.0)) * 2)
        key = (name, d_q)
        if key not in self._scaled_cache:
            if len(self._scaled_cache) > 512:
                self._scaled_cache.clear()
            self._scaled_cache[key] = self.pg.transform.smoothscale(self.sprites[name], (d_q, d_q))
        return self._scaled_cache[key]

    def _palette_at(self, frame_idx: int) -> OrbPalette:
        pa = self.audio.palettes[int(self.audio.section_a[frame_idx])]
        pb = self.audio.palettes[int(self.audio.section_b[frame_idx])]
        bl = float(self.audio.section_blend[frame_idx])
        return pa if bl <= 1e-4 else _blend_palette(pa, pb, bl)

    def _update_backdrop(self, pal: OrbPalette) -> None:
        key = (pal.bg_deep[0] // 2, pal.bg_deep[1] // 2, pal.bg_deep[2] // 2)
        if key == self._last_bg_key:
            return
        self._last_bg_key = key

        top = np.array(pal.bg_deep, dtype=np.float32) * 0.72
        bot = np.clip(
            np.array(pal.bg_deep, dtype=np.float32) * 1.45
            + np.array(pal.primary, dtype=np.float32) * 0.08,
            0.0,
            255.0,
        )
        grad = self._bg_grad[:, :, np.newaxis]
        img = np.clip(top * (1.0 - grad) + bot * grad, 0.0, 255.0).astype(np.uint8)
        # Pygame surfarray expects (W, H, 3)
        self.pg.surfarray.blit_array(self._bg_surface, np.transpose(img, (1, 0, 2)))

    def _draw_bokeh(self, t_sec: float, pal: OrbPalette, width_v: float, lmid_v: float) -> None:
        """Render drifting parallax bokeh/shadow discs for atmospheric depth."""
        colors = (pal.primary, pal.secondary, pal.accent)
        for idx, (xn, yn, depth, rad, vx, vy, ph) in enumerate(self.bokeh_specs):
            dx = 0.018 * width_v * math.sin(t_sec * 0.4 + ph)
            dy = 0.015 * lmid_v * math.cos(t_sec * 0.35 + ph)
            px = ((xn + t_sec * vx + dx) % 1.16 - 0.08) * self.width
            py = ((yn + t_sec * vy + dy) % 1.16 - 0.08) * self.height
            diam = int(round(rad * 2.0 * (0.94 + 0.10 * math.sin(t_sec * 0.7 + ph))))
            if idx % 3 == 0:
                sh = self._get_scaled_template("shadow", diam)
                self.canvas.blit(sh, (int(px - diam * 0.5), int(py - diam * 0.5)))
            else:
                base_glow = self._get_scaled_template("glow", diam)
                col = colors[idx % 3]
                alpha = 0.07 + 0.06 * depth + 0.04 * lmid_v
                tinted = _tint_surface(self.pg, base_glow, col, alpha_mult=alpha)
                self.canvas.blit(tinted, (int(px - diam * 0.5), int(py - diam * 0.5)))

    def _draw_shockwaves(
        self,
        frame_idx: int,
        cx: float,
        cy: float,
        base_core_r: float,
        pal: OrbPalette,
    ) -> None:
        """Draw expanding fading shockwave rings spawned by heavy bass transients."""
        rings = self.shockwaves[frame_idx]
        if not rings:
            return
        pal_cols = (pal.primary, pal.secondary, pal.accent)
        max_expand = min(self.width, self.height) * 0.52

        for ring in rings:
            age = (frame_idx - ring.start_frame) / float(max(1, ring.duration_frames))
            if age < 0.0 or age >= 1.0:
                continue
            ease = 1.0 - (1.0 - age) ** 2.3
            rad = int(round(base_core_r + ease * max_expand))
            fade = ((1.0 - age) ** 1.65) * ring.strength
            col = pal_cols[ring.color_slot]
            alpha = int(max(0, min(255, round(fade * 185))))
            stroke = max(1, int(round((3.4 - 2.2 * age) * self.scale_ref)))
            if alpha > 3 and rad > 2:
                self.pg.draw.circle(
                    self.fx_layer,
                    (col[0], col[1], col[2], alpha),
                    (int(cx), int(cy)),
                    rad,
                    stroke,
                )
                inner_r = max(2, rad - int(round(8.0 * self.scale_ref)))
                self.pg.draw.circle(
                    self.fx_layer,
                    (255, 255, 255, int(alpha * 0.42)),
                    (int(cx), int(cy)),
                    inner_r,
                    1,
                )

    def _orb_states_for_frame(
        self,
        frame_idx: int,
        lmid: float,
        pres: float,
        air: float,
        pal: OrbPalette,
    ) -> list[dict[str, float | tuple[int, int, int]]]:
        """Read pre-simulated physics coordinates, radii, depth & collision glow for frame_idx."""
        pal_cols = (pal.primary, pal.secondary, pal.accent)
        orb_states: list[dict[str, float | tuple[int, int, int]]] = []
        for idx, spec in enumerate(self.orb_specs):
            role = int(spec["band_role"])
            band_v = lmid if role == 0 else (pres if role == 1 else air)
            orb_states.append(
                {
                    "x": float(self.physics.positions[frame_idx, idx, 0]),
                    "y": float(self.physics.positions[frame_idx, idx, 1]),
                    "z": float(self.physics.depths[frame_idx, idx]),
                    "r": float(self.physics.radii[frame_idx, idx]),
                    "band": band_v,
                    "coll_glow": float(self.physics.collision_glow[frame_idx, idx]),
                    "color": pal_cols[int(spec["color_role"])],
                }
            )
        return orb_states

    def _draw_filaments(
        self,
        orb_states: list[dict[str, float | tuple[int, int, int]]],
        cx: float,
        cy: float,
        pres: float,
        stereo_w: float,
        pal: OrbPalette,
    ) -> None:
        """Draw alpha-blended harmonic interference arcs between nearby orbs."""
        thresh = min(self.width, self.height) * (0.23 + 0.08 * pres + 0.05 * stereo_w)
        n = len(orb_states)
        for i in range(n):
            xi = float(orb_states[i]["x"])
            yi = float(orb_states[i]["y"])
            ci = orb_states[i]["color"]
            assert isinstance(ci, tuple)
            for j in range(i + 1, n):
                xj = float(orb_states[j]["x"])
                yj = float(orb_states[j]["y"])
                dist = math.hypot(xj - xi, yj - yi)
                if dist >= thresh or dist < 1.0:
                    continue
                prox = (1.0 - dist / thresh) ** 1.55
                alpha = int(max(0, min(220, round(prox * (55.0 + 165.0 * pres)))))
                if alpha < 8:
                    continue
                cj = orb_states[j]["color"]
                assert isinstance(cj, tuple)
                mid_col = _blend_rgb(ci, cj, 0.5)
                # Gentle curved chord bowing slightly toward the sculpture center
                mx = 0.5 * (xi + xj) * 0.88 + cx * 0.12
                my = 0.5 * (yi + yj) * 0.88 + cy * 0.12
                pts = [
                    (int(xi), int(yi)),
                    (
                        int(0.25 * xi + 0.50 * mx + 0.25 * xj),
                        int(0.25 * yi + 0.50 * my + 0.25 * yj),
                    ),
                    (int(xj), int(yj)),
                ]
                self.pg.draw.lines(
                    self.fx_layer,
                    (mid_col[0], mid_col[1], mid_col[2], alpha),
                    False,
                    pts,
                    max(1, int(round((1.0 + 1.4 * prox * pres) * self.scale_ref))),
                )

            # Subtle radial filament to central core for close inner orbs
            d_core = math.hypot(xi - cx, yi - cy)
            if d_core < thresh * 0.92:
                prox_c = (1.0 - d_core / (thresh * 0.92)) ** 1.7
                a_c = int(max(0, min(140, round(prox_c * (32.0 + 95.0 * pres)))))
                if a_c >= 8:
                    c_mix = _blend_rgb(ci, pal.accent, 0.35)
                    self.pg.draw.line(
                        self.fx_layer,
                        (c_mix[0], c_mix[1], c_mix[2], a_c),
                        (int(cx), int(cy)),
                        (int(xi), int(yi)),
                        1,
                    )

    def _draw_glass_orb(
        self,
        x: float,
        y: float,
        radius: float,
        color: tuple[int, int, int],
        glow_strength: float,
        onset: float,
        is_core: bool = False,
        collision_glow: float = 0.0,
    ) -> None:
        """Render one floating 2.5D glass orb: shadow, glow, glass body, border, specular rim."""
        r_i = max(4, int(round(radius)))
        diam = r_i * 2

        # 1) Soft offset drop shadow
        sh_diam = int(round(diam * 1.42))
        sh_off = max(2, int(round(radius * 0.22)))
        sh_surf = self._get_scaled_template("shadow", sh_diam)
        self.canvas.blit(
            sh_surf,
            (int(x - sh_diam * 0.5 + sh_off), int(y - sh_diam * 0.5 + sh_off * 1.15)),
        )

        # 2) Outer atmospheric glow halo (boosted softly on elastic collision)
        gl_diam = int(round(diam * (2.45 if is_core else 1.85)))
        gl_base = self._get_scaled_template("glow", gl_diam)
        gl_alpha = min(
            0.82,
            (0.28 if is_core else 0.18) + 0.34 * glow_strength + 0.24 * collision_glow,
        )
        gl_col = _blend_rgb(color, (255, 255, 255), 0.35 * collision_glow)
        gl_tinted = _tint_surface(self.pg, gl_base, gl_col, alpha_mult=gl_alpha)
        self.canvas.blit(gl_tinted, (int(x - gl_diam * 0.5), int(y - gl_diam * 0.5)))

        # 3) Translucent shaded glass interior
        glass_base = self._get_scaled_template("glass", diam)
        glass_tinted = _tint_surface(
            self.pg, glass_base, color, alpha_mult=0.86 if is_core else 0.78
        )
        self.canvas.blit(glass_tinted, (int(x - r_i), int(y - r_i)))

        # 4) Crisp glowing outer border (brightens & pulses on transients and collisions)
        rim_boost = min(1.0, onset + 0.75 * collision_glow)
        border_col = _blend_rgb(color, (255, 255, 255), 0.35 + 0.55 * rim_boost)
        base_stroke = 2.2 if is_core else 1.5
        stroke_w = max(
            1,
            int(round((base_stroke + 1.6 * onset + 1.4 * collision_glow) * self.scale_ref)),
        )
        self.pg.draw.circle(self.canvas, border_col, (int(x), int(y)), r_i, stroke_w)
        if is_core:
            outer_r = r_i + max(4, int(round((7.5 + 8.0 * glow_strength) * self.scale_ref)))
            outer_col = _blend_rgb(color, (255, 255, 255), 0.25 + 0.35 * onset)
            self.pg.draw.circle(
                self.fx_layer,
                (outer_col[0], outer_col[1], outer_col[2], int(110 + 115 * glow_strength)),
                (int(x), int(y)),
                outer_r,
                max(1, int(round(1.6 * self.scale_ref))),
            )
        elif collision_glow > 0.08:
            # Subtle brief outer rim-border pulse when two orbs elastically collide
            ring_r = r_i + max(2, int(round((3.0 + 5.0 * collision_glow) * self.scale_ref)))
            ring_a = int(max(0, min(220, round(collision_glow * 185))))
            self.pg.draw.circle(
                self.fx_layer,
                (border_col[0], border_col[1], border_col[2], ring_a),
                (int(x), int(y)),
                ring_r,
                max(1, int(round(1.4 * self.scale_ref))),
            )

        # 5) Subtle specular rim highlight
        spec_base = self._get_scaled_template("spec", diam)
        spec_alpha = min(0.96, 0.46 + 0.34 * onset + 0.16 * glow_strength + 0.22 * collision_glow)
        spec_tinted = _tint_surface(self.pg, spec_base, (255, 255, 255), alpha_mult=spec_alpha)
        self.canvas.blit(spec_tinted, (int(x - r_i), int(y - r_i)))

    def _draw_title(self, t_sec: float, pal: OrbPalette) -> None:
        """Render clean title choreography with zero progress bar or debug clutter."""
        px, py, scale, t_alpha, sub_alpha = compute_title_choreography(
            t_sec, self.audio.duration_sec, self.width, self.height
        )
        if t_alpha < 0.02:
            return

        hero_px = 54.0 * self.scale_ref
        font_px = max(14, int(round(hero_px * scale)))
        font_title = self._get_font(font_px, bold=True)
        title_col = _blend_rgb((244, 246, 252), pal.accent, 0.18)

        # Soft drop shadow + clean foreground title
        shadow_s = font_title.render(self.audio.title_display, True, (6, 8, 14))
        text_s = font_title.render(self.audio.title_display, True, title_col)
        shadow_s.set_alpha(int(round(t_alpha * 190)))
        text_s.set_alpha(int(round(t_alpha * 255)))

        # Center alignment when expanded; left alignment when resting in corner watermark
        center_blend = max(0.0, min(1.0, (scale - 0.36) / 0.64))
        tx = int(round(px - text_s.get_width() * 0.5 * center_blend))
        ty = int(round(py - text_s.get_height() * 0.5))

        sh_off = max(1, int(round(2.5 * scale * self.scale_ref)))
        self.canvas.blit(shadow_s, (tx + sh_off, ty + sh_off))
        self.canvas.blit(text_s, (tx, ty))

        # Subtle BPM • KEY subtitle during intro/outro hero phases only
        if sub_alpha > 0.03 and self.audio.subtitle_display:
            sub_px = max(11, int(round(17.0 * self.scale_ref * (0.72 + 0.28 * scale))))
            font_sub = self._get_font(sub_px, bold=False)
            sub_col = _blend_rgb((212, 222, 238), pal.secondary, 0.28)
            sub_sh = font_sub.render(self.audio.subtitle_display, True, (6, 8, 14))
            sub_s = font_sub.render(self.audio.subtitle_display, True, sub_col)
            sub_sh.set_alpha(int(round(sub_alpha * 175)))
            sub_s.set_alpha(int(round(sub_alpha * 255)))

            sx = int(round(px - sub_s.get_width() * 0.5 * center_blend))
            sy = ty + text_s.get_height() + int(round(10.0 * self.scale_ref * scale))
            self.canvas.blit(sub_sh, (sx + 1, sy + 1))
            self.canvas.blit(sub_s, (sx, sy))

    def render_frame(self, frame_idx: int):
        """Render frame_idx onto the Surface and return it."""
        f = max(0, min(self.audio.total_frames - 1, int(frame_idx)))
        t_sec = f / float(self.audio.fps)
        pal = self._palette_at(f)

        sub = float(self.audio.sub_bass[f])
        lmid = float(self.audio.low_mid[f])
        pres = float(self.audio.presence[f])
        air = float(self.audio.air[f])
        stereo_w = float(self.audio.stereo_width[f])
        onset = float(self.audio.onset[f])
        bonset = float(self.audio.bass_onset[f])

        # 1) Atmospheric backdrop + parallax bokeh discs
        self._update_backdrop(pal)
        self.canvas.blit(self._bg_surface, (0, 0))
        self._draw_bokeh(t_sec, pal, stereo_w, lmid)

        # Center drifts delicately so sculpture feels alive
        cx = self.width * 0.5 + math.sin(t_sec * 0.42) * 14.0 * self.scale_ref * (0.5 + stereo_w)
        cy = self.height * 0.5 + math.cos(t_sec * 0.34) * 10.0 * self.scale_ref
        core_r = (58.0 + 26.0 * sub + 10.0 * bonset) * self.scale_ref

        # 2) Alpha FX layer for shockwave rings, filaments & core double-ring
        self.fx_layer.fill((0, 0, 0, 0))
        self._draw_shockwaves(f, cx, cy, core_r, pal)

        orb_states = self._orb_states_for_frame(f, lmid, pres, air, pal)
        self._draw_filaments(orb_states, cx, cy, pres, stereo_w, pal)
        self.canvas.blit(self.fx_layer, (0, 0))

        # 3) Painter's depth-sorted orbiting glass orbs + central sub-core
        sorted_orbs = sorted(orb_states, key=lambda item: float(item["z"]))
        self.fx_layer.fill((0, 0, 0, 0))
        core_drawn = False
        for orb in sorted_orbs:
            oz = float(orb["z"])
            if not core_drawn and oz >= 0.55:
                core_col = _blend_rgb(pal.primary, pal.accent, 0.25 * bonset)
                self._draw_glass_orb(cx, cy, core_r, core_col, sub, bonset, is_core=True)
                core_drawn = True

            ocol = orb["color"]
            assert isinstance(ocol, tuple)
            self._draw_glass_orb(
                float(orb["x"]),
                float(orb["y"]),
                float(orb["r"]),
                ocol,
                float(orb["band"]),
                max(onset * 0.75, air * 0.45),
                is_core=False,
                collision_glow=float(orb["coll_glow"]),
            )

        if not core_drawn:
            core_col = _blend_rgb(pal.primary, pal.accent, 0.25 * bonset)
            self._draw_glass_orb(cx, cy, core_r, core_col, sub, bonset, is_core=True)
        self.canvas.blit(self.fx_layer, (0, 0))

        # 4) Clean title choreography (intro hero -> corner watermark -> outro hero)
        self._draw_title(t_sec, pal)
        return self.canvas


# ---------------------------------------------------------------------------
# Dual Mode Entrypoints: Live Preview (--visualize) & Offline Export (--export-video)
# ---------------------------------------------------------------------------


def _load_default_pipeline(
    pygame_mod,
    track_name: str,
    width: int = PREVIEW_W,
    height: int = PREVIEW_H,
    fps: int = PREVIEW_FPS,
) -> tuple[HarmonicOrbsRenderer, np.ndarray, int, Path]:
    """Load master.ogg, optional stems, arrangement_map.json & initialize renderer."""
    audio_path = track_master_ogg(track_name)
    map_path = track_map_path(track_name)
    if not audio_path.exists() or not map_path.exists():
        raise FileNotFoundError(
            f"Missing {audio_path} or {map_path}; render first with: "
            f"python3 main.py --track {track_name} --render"
        )
    with map_path.open(encoding="utf-8") as fh:
        amap = json.load(fh)

    stereo, mono, sr = load_audio_stereo_and_mono(audio_path, sample_rate=SAMPLE_RATE)
    stems = _load_optional_stems(track_name)
    envelopes = extract_audio_envelopes(stereo, mono, sr, amap, fps=fps, stem_monos=stems)
    renderer = HarmonicOrbsRenderer(pygame_mod, envelopes, width=width, height=height)
    return renderer, stereo, sr, audio_path


def run_visualizer(track_name: str) -> int:
    """Launch 960x720 @ 60 FPS live preview synced to output/<track>/master.ogg."""
    # pylint: disable=import-outside-toplevel,no-member
    import pygame

    from player import Deck

    try:
        pygame.mixer.pre_init(SAMPLE_RATE, -16, 2, 1024)
        pygame.init()
        renderer, stereo, sr, _ = _load_default_pipeline(
            pygame, track_name, width=PREVIEW_W, height=PREVIEW_H, fps=PREVIEW_FPS
        )
    except FileNotFoundError as exc:
        print(exc)
        return 1

    screen = pygame.display.set_mode((PREVIEW_W, PREVIEW_H))
    pygame.display.set_caption(f"{renderer.audio.title_display} — Harmonic Orbs Visualizer")
    clock = pygame.time.Clock()
    deck = Deck(pygame, stereo, sample_rate=sr)
    deck.play()

    running = True
    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key in (pygame.K_ESCAPE, pygame.K_q):
                    running = False
                elif event.key == pygame.K_SPACE:
                    deck.toggle()
                elif event.key == pygame.K_LEFT:
                    cur_s = deck.current_sample() / float(sr)
                    deck.seek_seconds(max(0.0, cur_s - 5.0))
                elif event.key == pygame.K_RIGHT:
                    cur_s = deck.current_sample() / float(sr)
                    deck.seek_seconds(min(renderer.audio.duration_sec - 0.1, cur_s + 5.0))

        cur_sample = deck.current_sample()
        if deck.playing and cur_sample >= deck.total:
            deck.pause()
            deck.pos = 0
        frame_idx = min(
            renderer.audio.total_frames - 1,
            int((cur_sample / float(sr)) * PREVIEW_FPS),
        )

        canvas = renderer.render_frame(frame_idx)
        screen.blit(canvas, (0, 0))
        pygame.display.flip()
        clock.tick(PREVIEW_FPS)

    deck.pause()
    pygame.quit()
    return 0


def export_video(
    track_name: str,
    output_path: Path | None = None,
    max_duration: float | None = None,
) -> int:
    """Deterministically render 30 FPS frames at 1280x960 and pipe into ffmpeg MP4."""
    if shutil.which("ffmpeg") is None:
        print("Error: ffmpeg is not installed or not found on PATH.")
        return 1

    if "DISPLAY" not in os.environ and "SDL_VIDEODRIVER" not in os.environ:
        os.environ["SDL_VIDEODRIVER"] = "dummy"
    os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

    # pylint: disable=import-outside-toplevel,no-member
    import pygame

    pygame.init()
    try:
        renderer, _, _, audio_path = _load_default_pipeline(
            pygame, track_name, width=EXPORT_W, height=EXPORT_H, fps=EXPORT_FPS
        )
    except FileNotFoundError as exc:
        print(exc)
        pygame.quit()
        return 1

    out_dir = track_output_dir(track_name)
    out_dir.mkdir(parents=True, exist_ok=True)
    mp4_path = output_path if output_path is not None else (out_dir / f"{track_name}.mp4")

    total_frames = renderer.audio.total_frames
    if max_duration is not None and max_duration > 0.0:
        total_frames = min(total_frames, max(1, int(round(max_duration * EXPORT_FPS))))

    cmd = [
        "ffmpeg",
        "-y",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-vcodec",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{EXPORT_W}x{EXPORT_H}",
        "-r",
        str(EXPORT_FPS),
        "-i",
        "-",
        "-i",
        str(audio_path),
        "-c:v",
        "libx264",
        "-preset",
        "medium",
        "-crf",
        "16",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-b:a",
        "320k",
        "-shortest",
        "-movflags",
        "+faststart",
        str(mp4_path),
    ]

    print(
        f"Exporting {mp4_path} ({EXPORT_W}x{EXPORT_H} @ {EXPORT_FPS} FPS, "
        f"{total_frames} frames / {format_timestamp(total_frames / float(EXPORT_FPS))})..."
    )
    t_start = time.monotonic()

    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
        assert proc.stdin is not None
        try:
            for frame_idx in range(total_frames):
                canvas = renderer.render_frame(frame_idx)
                proc.stdin.write(pygame.image.tobytes(canvas, "RGB"))

                if frame_idx % 30 == 0 or frame_idx == total_frames - 1:
                    done = frame_idx + 1
                    pct = 100.0 * done / float(total_frames)
                    elapsed = max(0.001, time.monotonic() - t_start)
                    fps_rate = done / elapsed
                    eta = (total_frames - done) / max(0.1, fps_rate)
                    bar_w = 28
                    filled = int(bar_w * done / float(total_frames))
                    prog_bar = "#" * filled + "-" * (bar_w - filled)
                    sys.stdout.write(
                        f"\r  [{prog_bar}] {pct:5.1f}%  {done:4d}/{total_frames}  "
                        f"{fps_rate:5.1f} fps  ETA {int(eta):3d}s "
                    )
                    sys.stdout.flush()
        finally:
            proc.stdin.close()
        ret = proc.wait()

    print()
    pygame.quit()
    if ret != 0:
        print(f"ffmpeg failed with exit code {ret}")
        return ret

    size_mb = mp4_path.stat().st_size / (1024.0 * 1024.0)
    elapsed_total = time.monotonic() - t_start
    print(f"Wrote video: {mp4_path} ({size_mb:.1f} MB) in {elapsed_total:.1f}s")
    return 0


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Default Harmonic Interference Orbs audio-reactive visualizer & MP4 exporter."
    )
    parser.add_argument(
        "--track",
        required=True,
        help="Track name to visualize or export from output/<track>/",
    )
    parser.add_argument(
        "--export-video",
        action="store_true",
        help="Export 1280x960 30 FPS MP4 via ffmpeg instead of live preview.",
    )
    parser.add_argument(
        "--duration",
        type=float,
        default=None,
        help="Optional duration cap in seconds for quick export tests.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint when running visualizer_default.py directly."""
    args = _parse_args(argv)
    if args.export_video:
        return export_video(track_name=args.track, max_duration=args.duration)
    return run_visualizer(track_name=args.track)


if __name__ == "__main__":
    sys.exit(main())
