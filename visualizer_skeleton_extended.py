#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-SA-4.0
# Copyright 2026 Dustin Massop
"""Shared-core 3-skeleton trio & dirt-mound emergence visualizer for Skeleton Extended.

Thin wrapper over ``visualizer_skeleton.py`` (zero duplicated scene/rig/render code)
that activates ``extended_mode=True``: pulled-back wider-FOV framing, non-clipping
bonfire + dual dirt mound layout, and mid-track emergence -> walk-forward -> trio dance.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

from visualizer_skeleton import (
    BonfireParticleSim,
    EXPORT_H,
    EXPORT_W,
    EXT_CAM_DIST,
    EXT_EMERGE_START_NORM,
    EXT_FIRE_POS,
    EXT_FIRE_RADIUS,
    EXT_FLANK_LEFT_POS,
    EXT_FLANK_RIGHT_POS,
    EXT_FOCAL,
    EXT_HERO_POS,
    EXT_MOUND_LEFT_POS,
    EXT_MOUND_RADIUS,
    EXT_MOUND_RIGHT_POS,
    EXT_MOUND_START_NORM,
    EXT_TRIO_START_NORM,
    EXT_WALK_START_NORM,
    ExtendedChoreographyState,
    FPS,
    NATIVE_H,
    NATIVE_W,
    PREVIEW_H,
    PREVIEW_W,
    STD_CAM_DIST,
    STD_FOCAL,
    SkeletonAudioData,
    SkeletonRenderer,
    compute_trio_pose,
    evaluate_extended_choreography,
    export_video as _base_export_video,
    extract_skeleton_audio_data,
    run_visualizer as _base_run_visualizer,
    simulate_bonfire as _base_simulate_bonfire,
)

DEFAULT_TRACK_NAME: str = "skeleton_extended"


class SkeletonExtendedRenderer(SkeletonRenderer):
    """Thin SkeletonRenderer subclass locked to extended_mode=True (3-skeleton trio)."""

    def __init__(
        self,
        pygame_mod,
        audio: SkeletonAudioData,
        fire_sim: BonfireParticleSim,
    ) -> None:
        super().__init__(pygame_mod, audio, fire_sim, extended_mode=True)


def simulate_bonfire(audio: SkeletonAudioData) -> BonfireParticleSim:
    """Simulate bonfire particles & intensity centered at EXT_FIRE_POS (0, 0, 0)."""
    return _base_simulate_bonfire(audio, extended_mode=True)


def run_visualizer(track_name: str = DEFAULT_TRACK_NAME) -> int:
    """Launch 960x720 live preview for skeleton_extended in extended trio mode."""
    return _base_run_visualizer(track_name=track_name, extended_mode=True)


def export_video(
    track_name: str = DEFAULT_TRACK_NAME,
    output_path: Path | None = None,
    max_duration: float | None = None,
) -> int:
    """Deterministically export 1280x960 @ 30 FPS MP4 for skeleton_extended."""
    return _base_export_video(
        track_name=track_name,
        output_path=output_path,
        max_duration=max_duration,
        extended_mode=True,
    )


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Retro 320x240 3D 3-skeleton trio & bonfire visualizer for Skeleton Extended."
    )
    parser.add_argument(
        "--track",
        default=DEFAULT_TRACK_NAME,
        help=f"Track name (default: {DEFAULT_TRACK_NAME})",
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
    """CLI entrypoint when running visualizer_skeleton_extended.py directly."""
    args = _parse_args(argv)
    if args.export_video:
        return export_video(track_name=args.track, max_duration=args.duration)
    return run_visualizer(track_name=args.track)


__all__ = [
    "DEFAULT_TRACK_NAME",
    "EXPORT_H",
    "EXPORT_W",
    "EXT_CAM_DIST",
    "EXT_EMERGE_START_NORM",
    "EXT_FIRE_POS",
    "EXT_FIRE_RADIUS",
    "EXT_FLANK_LEFT_POS",
    "EXT_FLANK_RIGHT_POS",
    "EXT_FOCAL",
    "EXT_HERO_POS",
    "EXT_MOUND_LEFT_POS",
    "EXT_MOUND_RADIUS",
    "EXT_MOUND_RIGHT_POS",
    "EXT_MOUND_START_NORM",
    "EXT_TRIO_START_NORM",
    "EXT_WALK_START_NORM",
    "ExtendedChoreographyState",
    "FPS",
    "NATIVE_H",
    "NATIVE_W",
    "PREVIEW_H",
    "PREVIEW_W",
    "STD_CAM_DIST",
    "STD_FOCAL",
    "SkeletonAudioData",
    "SkeletonExtendedRenderer",
    "compute_trio_pose",
    "evaluate_extended_choreography",
    "export_video",
    "extract_skeleton_audio_data",
    "main",
    "run_visualizer",
    "simulate_bonfire",
]


if __name__ == "__main__":
    sys.exit(main())
