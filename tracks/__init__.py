# copyright 2026 Dustin Massop, License: GPLv2
"""Track registry mapping track IDs to self-contained procedural compositions."""

from __future__ import annotations

from dataclasses import dataclass
import importlib
from pathlib import Path

from config import PROJECT_ROOT, track_output_dir

DEFAULT_TRACK: str = "risset_glitch"


@dataclass(frozen=True)
class TrackSpec:
    """Metadata and lazy renderer entry for a registered track."""

    name: str
    title: str
    module_path: str
    source_files: tuple[Path, ...]

    def render_track(
        self,
        output_dir: Path | None = None,
        export_stems: bool = False,
        quiet: bool = False,
    ) -> dict:
        """Import and run the track's render_track function."""
        mod = importlib.import_module(self.module_path)
        target_dir = output_dir if output_dir is not None else track_output_dir(self.name)
        return mod.render_track(
            output_dir=target_dir,
            export_stems=export_stems,
            quiet=quiet,
        )


_TRACKS_DIR = PROJECT_ROOT / "tracks"

TRACKS: dict[str, TrackSpec] = {
    "sunset": TrackSpec(
        name="sunset",
        title="Sunset (Drift / Brazilian Phonk)",
        module_path="tracks.sunset.song",
        source_files=(
            _TRACKS_DIR / "sunset" / "config.py",
            _TRACKS_DIR / "sunset" / "patterns.py",
            _TRACKS_DIR / "sunset" / "song.py",
        ),
    ),
    "risset_glitch": TrackSpec(
        name="risset_glitch",
        title="Risset Glitch (Perpetual Deceleration)",
        module_path="tracks.risset_glitch.song",
        source_files=(
            _TRACKS_DIR / "risset_glitch" / "config.py",
            _TRACKS_DIR / "risset_glitch" / "song.py",
        ),
    ),
}


def available_tracks() -> tuple[str, ...]:
    """Return sorted registered track IDs."""
    return tuple(TRACKS.keys())


def get_track(name: str) -> TrackSpec:
    """Look up a TrackSpec by name."""
    if name not in TRACKS:
        valid = ", ".join(available_tracks())
        raise KeyError(f"Unknown track {name!r}. Available tracks: {valid}")
    return TRACKS[name]
