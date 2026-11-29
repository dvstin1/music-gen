#!/usr/bin/env python3
# copyright 2026 Dustin Massop, License: GPLv2
"""CLI entrypoint: render the track and/or launch the Pygame deck."""

from __future__ import annotations

import argparse
import sys

from config import ARRANGEMENT_MAP_PATH, MASTER_WAV_PATH, PROJECT_ROOT

SOURCE_FILES = ("config.py", "synth.py", "patterns.py", "arrange.py")


def output_is_stale() -> bool:
    """True if master.wav/map is missing or older than any source module."""
    if not MASTER_WAV_PATH.exists() or not ARRANGEMENT_MAP_PATH.exists():
        return True
    out_time = min(MASTER_WAV_PATH.stat().st_mtime, ARRANGEMENT_MAP_PATH.stat().st_mtime)
    return any((PROJECT_ROOT / f).stat().st_mtime > out_time for f in SOURCE_FILES)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(description="Procedural drift / Brazilian phonk generator")
    parser.add_argument("--render", action="store_true", help="render master.wav + arrangement_map.json")
    parser.add_argument("--stems", action="store_true", help="also render output/stem_*.wav (implies --render)")
    parser.add_argument("--play", action="store_true", help="launch the Pygame deck without rendering")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Run the CLI."""
    args = parse_args(argv)
    do_render = args.render or args.stems
    if do_render:
        from arrange import render_track

        render_track(export_stems=args.stems)
        if not args.play:
            return 0
    elif not args.play and output_is_stale():
        from arrange import render_track

        render_track()
    from player import run_player

    return run_player()


if __name__ == "__main__":
    sys.exit(main())
