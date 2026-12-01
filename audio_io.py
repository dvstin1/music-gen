# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright 2026 Dustin Massop
"""Shared Ogg Vorbis audio I/O and WAV-to-OGG migration helpers powered by ffmpeg."""

from __future__ import annotations

import json
from pathlib import Path
import shutil
import subprocess

import numpy as np

from config import OUTPUT_ROOT, SAMPLE_RATE

OGG_QUALITY: float = 6.0


def _require_ffmpeg() -> str:
    """Return the ffmpeg binary path or raise a helpful RuntimeError."""
    binary = shutil.which("ffmpeg")
    if binary is None:
        raise RuntimeError(
            "ffmpeg is required for Ogg Vorbis encoding/decoding but was not found on PATH."
        )
    return binary


def write_ogg(
    path: Path,
    audio: np.ndarray,
    sample_rate: int = SAMPLE_RATE,
    quality: float = OGG_QUALITY,
) -> Path:
    """Encode float32 stereo (or mono) PCM in [-1, 1] directly to an Ogg Vorbis file."""
    ffmpeg = _require_ffmpeg()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    arr = np.asarray(audio, dtype=np.float32)
    if arr.ndim == 1:
        arr = np.column_stack((arr, arr))
    elif arr.ndim != 2 or arr.shape[1] != 2:
        raise ValueError(f"Expected mono (N,) or stereo (N, 2) audio array, got {arr.shape}")

    clipped = np.ascontiguousarray(np.clip(arr, -1.0, 1.0), dtype="<f4")
    cmd = [
        ffmpeg,
        "-y",
        "-loglevel",
        "error",
        "-f",
        "f32le",
        "-ar",
        str(int(sample_rate)),
        "-ac",
        "2",
        "-i",
        "pipe:0",
        "-c:a",
        "libvorbis",
        "-q:a",
        f"{quality:g}",
        str(path),
    ]
    res = subprocess.run(cmd, input=clipped.tobytes(), capture_output=True, check=False)
    if res.returncode != 0:
        err = res.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"ffmpeg failed writing {path} (code {res.returncode}): {err}")
    return path


def load_audio_stereo_int16(
    path: Path,
    sample_rate: int = SAMPLE_RATE,
) -> tuple[np.ndarray, int]:
    """Decode any audio file (.ogg, .wav, etc.) to contiguous 16-bit stereo PCM at sample_rate."""
    ffmpeg = _require_ffmpeg()
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Audio file not found: {path}")

    cmd = [
        ffmpeg,
        "-loglevel",
        "error",
        "-i",
        str(path),
        "-f",
        "s16le",
        "-ar",
        str(int(sample_rate)),
        "-ac",
        "2",
        "pipe:1",
    ]
    res = subprocess.run(cmd, capture_output=True, check=False)
    if res.returncode != 0:
        err = res.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"ffmpeg failed decoding {path} (code {res.returncode}): {err}")

    raw = np.frombuffer(res.stdout, dtype="<i2")
    n_frames = raw.size // 2
    stereo = np.ascontiguousarray(raw[: n_frames * 2].reshape(n_frames, 2))
    return stereo, int(sample_rate)


def load_audio_stereo_and_mono(
    path: Path,
    sample_rate: int = SAMPLE_RATE,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Decode an audio file into (stereo_int16, mono_float32, sample_rate)."""
    stereo, sr = load_audio_stereo_int16(path, sample_rate=sample_rate)
    mono = stereo.mean(axis=1, dtype=np.float32) / 32768.0
    return stereo, mono, sr


def probe_audio_duration(path: Path) -> float:
    """Return audio stream duration in seconds using ffprobe (or decoded length fallback)."""
    ffprobe = shutil.which("ffprobe")
    if ffprobe is not None:
        cmd = [
            ffprobe,
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            str(path),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if res.returncode == 0 and res.stdout.strip():
            return float(res.stdout.strip())

    stereo, sr = load_audio_stereo_int16(path, sample_rate=SAMPLE_RATE)
    return stereo.shape[0] / float(sr)


def convert_wav_to_ogg(
    wav_path: Path,
    ogg_path: Path | None = None,
    sample_rate: int = SAMPLE_RATE,
    quality: float = OGG_QUALITY,
    remove_wav: bool = True,
) -> tuple[Path, int, int]:
    """Convert a single WAV file to 44.1 kHz stereo Ogg Vorbis, verify it, and optionally remove WAV."""
    ffmpeg = _require_ffmpeg()
    wav_path = Path(wav_path)
    target = Path(ogg_path) if ogg_path is not None else wav_path.with_suffix(".ogg")
    target.parent.mkdir(parents=True, exist_ok=True)

    wav_bytes = wav_path.stat().st_size
    wav_dur = probe_audio_duration(wav_path)

    cmd = [
        ffmpeg,
        "-y",
        "-loglevel",
        "error",
        "-i",
        str(wav_path),
        "-ar",
        str(int(sample_rate)),
        "-ac",
        "2",
        "-c:a",
        "libvorbis",
        "-q:a",
        f"{quality:g}",
        str(target),
    ]
    res = subprocess.run(cmd, capture_output=True, check=False)
    if res.returncode != 0:
        err = res.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"ffmpeg failed converting {wav_path} -> {target}: {err}")

    if not target.exists() or target.stat().st_size == 0:
        raise RuntimeError(f"Converted OGG file is missing or empty: {target}")

    ogg_dur = probe_audio_duration(target)
    if abs(ogg_dur - wav_dur) > 0.25:
        raise RuntimeError(
            f"Duration mismatch converting {wav_path} ({wav_dur:.3f}s) -> "
            f"{target} ({ogg_dur:.3f}s)"
        )

    ogg_bytes = target.stat().st_size
    if remove_wav and wav_path != target:
        wav_path.unlink()
    return target, wav_bytes, ogg_bytes


def convert_wavs_to_ogg(
    output_root: Path = OUTPUT_ROOT,
    quality: float = OGG_QUALITY,
    remove_wav: bool = True,
    verbose: bool = True,
) -> dict[str, object]:
    """Convert all .wav files under output_root/* to .ogg and update arrangement maps."""
    root = Path(output_root)
    wav_files = sorted(root.rglob("*.wav")) if root.exists() else []
    converted: list[str] = []
    total_wav_bytes = 0
    total_ogg_bytes = 0

    for wav_path in wav_files:
        ogg_path, wb, ob = convert_wav_to_ogg(
            wav_path,
            quality=quality,
            remove_wav=remove_wav,
        )
        converted.append(str(ogg_path))
        total_wav_bytes += wb
        total_ogg_bytes += ob
        if verbose:
            ratio = (1.0 - ob / max(1, wb)) * 100.0
            print(
                f"Converted {wav_path.name} -> {ogg_path.name} "
                f"({wb / 1048576.0:.1f} MB -> {ob / 1048576.0:.1f} MB, -{ratio:.1f}%)"
            )

    # Ensure existing arrangement_map.json files advertise master.ogg
    if root.exists():
        for map_path in sorted(root.rglob("arrangement_map.json")):
            try:
                with map_path.open(encoding="utf-8") as fh:
                    amap = json.load(fh)
                if amap.get("audio_file") != "master.ogg":
                    amap["audio_file"] = "master.ogg"
                    with map_path.open("w", encoding="utf-8") as fh:
                        json.dump(amap, fh, indent=2)
            except (OSError, json.JSONDecodeError):
                pass

    if verbose:
        if converted:
            saved_mb = (total_wav_bytes - total_ogg_bytes) / 1048576.0
            pct = (1.0 - total_ogg_bytes / max(1, total_wav_bytes)) * 100.0
            print(
                f"Converted {len(converted)} WAV file(s): "
                f"{total_wav_bytes / 1048576.0:.1f} MB -> {total_ogg_bytes / 1048576.0:.1f} MB "
                f"(saved {saved_mb:.1f} MB / {pct:.1f}%)"
            )
        else:
            print(f"No .wav files found under {root}.")

    return {
        "converted": converted,
        "wav_bytes": total_wav_bytes,
        "ogg_bytes": total_ogg_bytes,
    }
