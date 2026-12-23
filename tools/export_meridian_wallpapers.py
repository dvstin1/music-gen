#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright 2026 Dustin Massop
"""Headless 4K (3840x2160, 16:9) wallpaper exporter for all 8 acts of ``meridian_odyssey``.

Renders crisp native-resolution 16:9 frames directly from ``visualizer_meridian_odyssey``
(zero letterboxing, zero black bars, zero blurry upscaling) at curated hero timestamps
across all 8 nature biomes and writes them to ``output/meridian_odyssey/wallpapers/``.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import os
from pathlib import Path
import sys
import time
from typing import Sequence

import numpy as np

# Ensure repo root is importable when run as a script
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

# pylint: disable=wrong-import-position
from config import track_map_path, track_output_dir
import visualizer_meridian_odyssey as meridian_vis
# pylint: enable=wrong-import-position

DEFAULT_WIDTH: int = 3840
DEFAULT_HEIGHT: int = 2160
DEFAULT_FORMAT: str = "png"
DEFAULT_TRACK_NAME: str = meridian_vis.DEFAULT_TRACK_NAME


@dataclass(frozen=True)
class HeroShot:
    """Curated wallpaper shot specification relative to an act's section start."""

    act_num: int         # 1..8
    shot_idx: int        # 1..3
    offset_sec: float    # Offset from section.start_sec (or absolute if use_abs_time=True)
    label: str
    bass_rms: float = 0.58
    high_flux: float = 0.48
    use_abs_time: bool = False


# 3 well-composed hero angles per act (24 wallpapers total), avoiding portal wipes & fades
HERO_SHOTS: tuple[HeroShot, ...] = (
    # Act 1: Pacific Northwest Misty Forest (0.00..66.21)
    HeroShot(1, 1, 7.0, "misty_forest_shafts_left", bass_rms=0.58, high_flux=0.50),
    HeroShot(1, 2, 21.0, "misty_forest_canopy_right", bass_rms=0.60, high_flux=0.52),
    HeroShot(1, 3, 35.0, "misty_forest_hero_cedar", bass_rms=0.62, high_flux=0.55),
    # Act 2: Red Canyon Desert (66.21..136.14)
    HeroShot(2, 1, 7.0, "red_canyon_arch_left", bass_rms=0.56, high_flux=0.46),
    HeroShot(2, 2, 21.0, "red_canyon_arch_right", bass_rms=0.58, high_flux=0.48),
    HeroShot(2, 3, 35.0, "red_canyon_arch_center", bass_rms=0.60, high_flux=0.50),
    # Act 3: Alpine Glacial Peak (136.14..199.89)
    HeroShot(3, 1, 7.0, "glacial_peak_dawn_left", bass_rms=0.56, high_flux=0.48),
    HeroShot(3, 2, 21.0, "glacial_peak_dawn_right", bass_rms=0.58, high_flux=0.50),
    HeroShot(3, 3, 35.0, "glacial_peak_crevasse_center", bass_rms=0.60, high_flux=0.52),
    # Act 4: Deep Kelp Ocean (199.89..266.40; shark ramp starts ~250.66)
    HeroShot(4, 1, 7.0, "kelp_ocean_schools_left", bass_rms=0.56, high_flux=0.52),
    HeroShot(4, 2, 21.0, "kelp_ocean_reef_right", bass_rms=0.58, high_flux=0.50),
    HeroShot(
        4, 3, 256.2, "kelp_ocean_shark_glide", bass_rms=0.64, high_flux=0.56, use_abs_time=True
    ),
    # Act 5: Volcanic Basalt Coast (266.40..340.42)
    HeroShot(5, 1, 7.0, "volcanic_coast_lava_left", bass_rms=0.64, high_flux=0.58),
    HeroShot(5, 2, 21.0, "volcanic_coast_stacks_right", bass_rms=0.66, high_flux=0.60),
    HeroShot(5, 3, 35.0, "volcanic_coast_ember_center", bass_rms=0.68, high_flux=0.62),
    # Act 6: Bioluminescent Rainforest (340.42..411.51)
    HeroShot(6, 1, 7.0, "biolum_rainforest_mushrooms_left", bass_rms=0.60, high_flux=0.62),
    HeroShot(6, 2, 21.0, "biolum_rainforest_canopy_right", bass_rms=0.62, high_flux=0.64),
    HeroShot(6, 3, 35.0, "biolum_rainforest_fern_center", bass_rms=0.64, high_flux=0.66),
    # Act 7: Highland Savanna (411.51..479.93)
    HeroShot(7, 1, 7.0, "highland_savanna_sunrise_left", bass_rms=0.58, high_flux=0.50),
    HeroShot(7, 2, 21.0, "highland_savanna_acacias_right", bass_rms=0.60, high_flux=0.52),
    HeroShot(7, 3, 35.0, "highland_savanna_horizon_center", bass_rms=0.62, high_flux=0.54),
    # Act 8: Pacific Coast Return (479.93..540.00; shooting stars at 508.0..510.8 & 524.2..527.0)
    HeroShot(8, 1, 7.0, "pacific_coast_moonlit_left", bass_rms=0.54, high_flux=0.50),
    HeroShot(
        8,
        2,
        509.4,
        "pacific_coast_shooting_star_right",
        bass_rms=0.56,
        high_flux=0.56,
        use_abs_time=True,
    ),
    HeroShot(
        8,
        3,
        526.2,
        "pacific_coast_bay_center",
        bass_rms=0.54,
        high_flux=0.54,
        use_abs_time=True,
    ),
)


def parse_acts_arg(raw_acts: Sequence[str] | None) -> tuple[int, ...]:
    """Parse ``--acts`` values (comma-separated or repeated) into sorted 1..8 act IDs."""
    if not raw_acts:
        return tuple(range(1, 9))
    chosen: set[int] = set()
    for token in raw_acts:
        for part in token.split(","):
            item = part.strip()
            if not item:
                continue
            val = int(item)
            if val < 1 or val > 8:
                raise ValueError(f"Act number must be in 1..8, got {val}")
            chosen.add(val)
    if not chosen:
        return tuple(range(1, 9))
    return tuple(sorted(chosen))


def load_meridian_sections(
    track_name: str = DEFAULT_TRACK_NAME,
) -> tuple[tuple[meridian_vis.BiomeSectionSpan, ...], float]:
    """Load exact 8-act timeline and tempo bridge ramp cues from ``arrangement_map.json``."""
    map_path = track_map_path(track_name)
    if not map_path.exists():
        raise FileNotFoundError(
            f"Missing arrangement map: {map_path}. "
            f"Run: python3 main.py --track {track_name} --render"
        )
    with map_path.open("r", encoding="utf-8") as fh:
        amap = json.load(fh)
    duration_sec = float(amap.get("duration_seconds", meridian_vis.DEFAULT_DURATION_SEC))
    bridge_by_act: dict[int, float] = {
        int(tb.get("act_index", 0)) - 1: float(tb.get("start_sec", -1.0))
        for tb in amap.get("tempo_bridges", [])
    }
    raw_secs = amap.get("sections", [])
    if len(raw_secs) != 8:
        raise ValueError(f"Expected 8 sections in {map_path}, found {len(raw_secs)}")
    sections = tuple(
        meridian_vis.BiomeSectionSpan(
            index=i,
            name=str(sec.get("name", f"Act {i + 1}")),
            biome=str(sec.get("biome", meridian_vis.BIOME_NAMES[i])),
            bpm=float(sec.get("bpm", 116.0)),
            start_sec=float(sec.get("start_sec", 0.0)),
            end_sec=float(sec.get("end_sec", duration_sec)),
            ramp_start_sec=bridge_by_act.get(i, -1.0),
        )
        for i, sec in enumerate(raw_secs)
    )
    return sections, duration_sec


def _build_still_audio_data(
    sections: tuple[meridian_vis.BiomeSectionSpan, ...],
    duration_sec: float,
) -> meridian_vis.MeridianAudioData:
    """Construct lightweight metadata carrier for deterministic single-frame rendering."""
    fps = meridian_vis.EXPORT_FPS
    nf = max(1, int(round(duration_sec * fps)))
    zero_arr = np.zeros(1, dtype=np.float32)
    return meridian_vis.MeridianAudioData(
        duration_sec=duration_sec,
        total_frames=nf,
        fps=fps,
        title_display="Meridian Odyssey",
        sections=sections,
        beat_1x=zero_arr,
        beat_2x=zero_arr,
        bass_rms=zero_arr,
        drums_rms=zero_arr,
        high_flux=zero_arr,
        melody_rms=zero_arr,
        pad_rms=zero_arr,
    )


def resolve_shot_time(shot: HeroShot, sections: tuple[meridian_vis.BiomeSectionSpan, ...]) -> float:
    """Resolve a HeroShot to an exact safe timestamp inside its act (no portal wipe or fade)."""
    sec = sections[shot.act_num - 1]
    t_sec = shot.offset_sec if shot.use_abs_time else (sec.start_sec + shot.offset_sec)
    # Clamp strictly inside scenic window (clear of entry hold, portal zoom & outro fade)
    lo = sec.start_sec + (meridian_vis.PORTAL_EXIT_HOLD_SEC + 0.5 if shot.act_num > 1 else 0.5)
    hi = sec.end_sec - (5.0 if shot.act_num == 8 else meridian_vis.PORTAL_ZOOM_IN_SEC + 0.5)
    return max(lo, min(hi, t_sec))


def _render_selected_shots(  # pylint: disable=too-many-arguments,too-many-positional-arguments,too-many-locals
    pygame_mod: object,
    renderer: meridian_vis.MeridianOdysseyRenderer,
    selected: Sequence[HeroShot],
    sections: tuple[meridian_vis.BiomeSectionSpan, ...],
    target_dir: Path,
    fmt: str,
) -> list[Path]:
    """Render each curated shot to ``target_dir`` and return written file paths."""
    written: list[Path] = []
    for idx, shot in enumerate(selected, start=1):
        sec = sections[shot.act_num - 1]
        t_sec = resolve_shot_time(shot, sections)
        beat_1x = (t_sec - sec.start_sec) * (sec.bpm / 60.0)
        surf = renderer.render_at_time(
            t_sec,
            beat_1x=beat_1x,
            beat_2x=beat_1x * 2.0,
            bass_rms=shot.bass_rms,
            high_flux=shot.high_flux,
        )
        fname = f"act{shot.act_num:02d}_{sec.biome}_{shot.shot_idx:02d}.{fmt}"
        out_path = target_dir / fname
        pygame_mod.image.save(surf, str(out_path))  # type: ignore[attr-defined]
        written.append(out_path)
        size_kb = out_path.stat().st_size / 1024.0
        print(
            f"  [{idx:2d}/{len(selected):2d}] {fname:<38s} "
            f"t={t_sec:6.2f}s  tris={renderer.last_triangle_count:5d}  ({size_kb:7.1f} KB)"
        )
    return written


def export_wallpapers(  # pylint: disable=too-many-arguments,too-many-locals
    *,
    width: int = DEFAULT_WIDTH,
    height: int = DEFAULT_HEIGHT,
    img_format: str = DEFAULT_FORMAT,
    acts: Sequence[int] | None = None,
    out_dir: Path | None = None,
    track_name: str = DEFAULT_TRACK_NAME,
) -> list[Path]:
    """Render native high-res wallpapers for the selected acts and return written file paths."""
    if width < 64 or height < 64:
        raise ValueError(f"Target resolution must be >= 64x64, got {width}x{height}")
    fmt = img_format.lower().lstrip(".")
    if fmt == "jpeg":
        fmt = "jpg"
    if fmt not in ("png", "jpg"):
        raise ValueError(f"Unsupported format '{img_format}'. Expected 'png' or 'jpg'.")

    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
    import pygame  # pylint: disable=import-outside-toplevel

    sections, duration_sec = load_meridian_sections(track_name)
    act_set = set(acts) if acts is not None else set(range(1, 9))
    selected = [s for s in HERO_SHOTS if s.act_num in act_set]

    target_dir = out_dir if out_dir is not None else (track_output_dir(track_name) / "wallpapers")
    target_dir.mkdir(parents=True, exist_ok=True)

    audio_stub = _build_still_audio_data(sections, duration_sec)
    pygame.init()  # pylint: disable=no-member
    t0 = time.monotonic()
    try:
        renderer = meridian_vis.MeridianOdysseyRenderer(
            pygame,
            audio_stub,
            width=width,
            height=height,
            native_w=width,
            native_h=height,
        )
        print(
            f"Rendering {len(selected)} Meridian Odyssey wallpapers at native "
            f"{width}x{height} ({width / float(height):.3f} aspect) -> {target_dir}"
        )
        written = _render_selected_shots(pygame, renderer, selected, sections, target_dir, fmt)
    finally:
        pygame.quit()  # pylint: disable=no-member

    print(f"Finished {len(written)} wallpapers in {time.monotonic() - t0:.1f}s.")
    return written


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Render native 4K (3840x2160, 16:9) wallpapers for meridian_odyssey."
    )
    parser.add_argument(
        "--width", type=int, default=DEFAULT_WIDTH, help=f"Output width (default: {DEFAULT_WIDTH})."
    )
    parser.add_argument(
        "--height",
        type=int,
        default=DEFAULT_HEIGHT,
        help=f"Output height (default: {DEFAULT_HEIGHT}).",
    )
    parser.add_argument(
        "--format",
        dest="img_format",
        choices=("png", "jpg"),
        default=DEFAULT_FORMAT,
        help=f"Output image format (default: {DEFAULT_FORMAT}).",
    )
    parser.add_argument(
        "--acts",
        nargs="+",
        default=None,
        help="Optional act numbers 1..8 (e.g. --acts 2 3 or --acts 1,4,8).",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Output directory (default: output/meridian_odyssey/wallpapers).",
    )
    parser.add_argument(
        "--track",
        default=DEFAULT_TRACK_NAME,
        help=f"Track name (default: {DEFAULT_TRACK_NAME}).",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for exporting 4K Meridian Odyssey wallpapers."""
    args = _parse_args(argv)
    acts = parse_acts_arg(args.acts)
    export_wallpapers(
        width=args.width,
        height=args.height,
        img_format=args.img_format,
        acts=acts,
        out_dir=args.out_dir,
        track_name=args.track,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
