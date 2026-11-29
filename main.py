#!/usr/bin/env python3
# copyright 2026 Dustin Massop, License: GPLv2
"""CLI entrypoint: render and/or launch the Pygame deck for any registered track."""

from __future__ import annotations

import argparse
import sys

from config import PROJECT_ROOT, track_map_path, track_master_wav
from tracks import DEFAULT_TRACK, available_tracks, get_track

SHARED_SOURCES = ("config.py", "synth.py")


def output_is_stale(track_name: str) -> bool:
    """True if master.wav/map for track_name is missing or older than source modules."""
    wav_path = track_master_wav(track_name)
    map_path = track_map_path(track_name)
    if not wav_path.exists() or not map_path.exists():
        return True
    out_time = min(wav_path.stat().st_mtime, map_path.stat().st_mtime)
    spec = get_track(track_name)
    watch_paths = [PROJECT_ROOT / f for f in SHARED_SOURCES] + list(spec.source_files)
    return any(p.exists() and p.stat().st_mtime > out_time for p in watch_paths)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments."""
    track_choices = available_tracks()
    parser = argparse.ArgumentParser(
        description="Procedural multi-track music generator & Pygame live-looper deck"
    )
    parser.add_argument(
        "--track",
        choices=track_choices,
        default=DEFAULT_TRACK,
        help=f"Track to render or play (default: {DEFAULT_TRACK})",
    )
    parser.add_argument(
        "--render",
        action="store_true",
        help="Render output/<track>/master.wav + arrangement_map.json",
    )
    parser.add_argument(
        "--stems",
        action="store_true",
        help="Also render output/<track>/stem_*.wav (implies --render)",
    )
    parser.add_argument(
        "--play",
        action="store_true",
        help="Launch the Pygame deck without rendering",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Run the CLI."""
    args = parse_args(argv)
    spec = get_track(args.track)
    do_render = args.render or args.stems

    if do_render:
        spec.render_track(export_stems=args.stems)
        if not args.play:
            return 0
    elif not args.play and output_is_stale(args.track):
        spec.render_track()

    from player import run_player

    return run_player(track_name=args.track)


if __name__ == "__main__":
    sys.exit(main())
