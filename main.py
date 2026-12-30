#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright 2026 Dustin Massop
"""CLI entrypoint: render, play deck, visualize in 3D, or export MP4 video."""

from __future__ import annotations

import argparse
import importlib
import sys

from audio_io import convert_wavs_to_ogg
from config import PROJECT_ROOT, track_map_path, track_master_ogg
from tracks import DEFAULT_TRACK, available_tracks, get_track

SHARED_SOURCES = ("config.py", "audio_io.py", "synth.py", "groovebox.py")

DEFAULT_VISUALIZER_MODULE: str = "visualizer_default"

VISUALIZER_MODULES: dict[str, str] = {
    "sunset_remastered": "visualizer_sunset_remastered",
    "bird_bath": "visualizer_bird_bath",
    "evening_bike_ride": "visualizer_evening_bike_ride",
    "skeleton": "visualizer_skeleton",
    "skeleton_extended": "visualizer_skeleton_extended",
    "when_the_ssh_drops": "visualizer_when_the_ssh_drops",
    "when_the_ssh_drops_vocal": "visualizer_when_the_ssh_drops",
    "trackside_farewell": "visualizer_trackside_farewell",
    "cold_dominion": "visualizer_cold_dominion",
    "forest_sprint": "visualizer_forest_sprint",
    "keygen_horizon": "visualizer_keygen_horizon",
    "obsidian_dune": "visualizer_obsidian_dune",
    "boreal_night_watch": "visualizer_boreal_night_watch",
    "thunder_surge": "visualizer_thunder_surge",
    "thunder_surge_slowed": "visualizer_thunder_surge",
    "thunder_surge_ultra_slowed": "visualizer_thunder_surge",
    "pacific_meadow": "visualizer_pacific_meadow",
    "canopy_glitch": "visualizer_canopy_glitch",
    "meridian_odyssey": "visualizer_meridian_odyssey",
    "voronoi_prism": "visualizer_voronoi_prism",
    "smelting_atrium": "visualizer_smelting_atrium",
    "serra_breaker": "visualizer_serra_breaker",
    "hornstrandir_drift": "visualizer_hornstrandir_drift",
}


def output_is_stale(track_name: str) -> bool:
    """True if master.ogg/map for track_name is missing or older than source modules."""
    audio_path = track_master_ogg(track_name)
    map_path = track_map_path(track_name)
    if not audio_path.exists() or not map_path.exists():
        return True
    out_time = min(audio_path.stat().st_mtime, map_path.stat().st_mtime)
    spec = get_track(track_name)
    watch_paths = [PROJECT_ROOT / f for f in SHARED_SOURCES] + list(spec.source_files)
    return any(p.exists() and p.stat().st_mtime > out_time for p in watch_paths)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments."""
    track_choices = available_tracks()
    parser = argparse.ArgumentParser(
        description="Procedural multi-track music generator, live-looper deck & 3D visualizers"
    )
    parser.add_argument(
        "--track",
        choices=track_choices,
        default=DEFAULT_TRACK,
        help=f"Track to render, play, or visualize (default: {DEFAULT_TRACK})",
    )
    parser.add_argument(
        "--render",
        action="store_true",
        help="Render output/<track>/master.ogg + arrangement_map.json",
    )
    parser.add_argument(
        "--stems",
        action="store_true",
        help="Also render output/<track>/stem_*.ogg (implies --render)",
    )
    parser.add_argument(
        "--play",
        action="store_true",
        help="Launch the Pygame live-looper deck without rendering",
    )
    parser.add_argument(
        "--visualize",
        action="store_true",
        help="Launch the track's 960x720 live visualizer (custom 3D or default Harmonic Orbs)",
    )
    parser.add_argument(
        "--export-video",
        "--render-video",
        dest="export_video",
        action="store_true",
        help="Export a 1280x960 30 FPS MP4 video via ffmpeg to output/<track>/<track>.mp4",
    )
    parser.add_argument(
        "--convert-wavs",
        action="store_true",
        help="Convert existing .wav files under output/*/ to .ogg and remove redundant .wavs",
    )
    return parser.parse_args(argv)


def resolve_visualizer_module(track_name: str) -> str:
    """Return the dedicated visualizer module for track_name or the default fallback."""
    return VISUALIZER_MODULES.get(track_name, DEFAULT_VISUALIZER_MODULE)


def _load_visualizer(track_name: str):
    """Import the dedicated or default fallback visualizer module for track_name."""
    mod_name = resolve_visualizer_module(track_name)
    return importlib.import_module(mod_name)


def main(argv: list[str] | None = None) -> int:
    """Run the CLI."""
    args = parse_args(argv)
    if args.convert_wavs:
        convert_wavs_to_ogg(remove_wav=True, verbose=True)
        if not (args.render or args.stems or args.play or args.visualize or args.export_video):
            return 0

    spec = get_track(args.track)
    do_render = args.render or args.stems
    do_visual = args.visualize or args.export_video

    if do_render:
        spec.render_track(export_stems=args.stems)
        if not (args.play or do_visual):
            return 0
    elif (not args.play or do_visual) and output_is_stale(args.track):
        spec.render_track(
            export_stems=(
                args.track
                in (
                    "sunset_remastered",
                    "evening_bike_ride",
                    "skeleton",
                    "skeleton_extended",
                    "when_the_ssh_drops",
                    "when_the_ssh_drops_vocal",
                    "trackside_farewell",
                    "cold_dominion",
                    "forest_sprint",
                    "keygen_horizon",
                    "obsidian_dune",
                    "boreal_night_watch",
                    "thunder_surge",
                    "thunder_surge_slowed",
                    "thunder_surge_ultra_slowed",
                    "pacific_meadow",
                    "canopy_glitch",
                    "meridian_odyssey",
                    "voronoi_prism",
                    "smelting_atrium",
                    "serra_breaker",
                    "hornstrandir_drift",
                )
                and do_visual
            )
        )

    if do_visual:
        try:
            vis_mod = _load_visualizer(args.track)
        except ValueError as exc:
            print(exc)
            return 1

        if args.export_video:
            ret = vis_mod.export_video(track_name=args.track)
            if ret != 0 or not (args.visualize or args.play):
                return ret

        if args.visualize:
            return vis_mod.run_visualizer(track_name=args.track)

    from player import run_player

    return run_player(track_name=args.track)


if __name__ == "__main__":
    sys.exit(main())
