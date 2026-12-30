# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright 2026 Dustin Massop
"""Track registry mapping track IDs to self-contained procedural compositions."""

from __future__ import annotations

from dataclasses import dataclass
import importlib
from pathlib import Path

from config import PROJECT_ROOT, track_output_dir

DEFAULT_TRACK: str = "bird_bath"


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
    "sunset_remastered": TrackSpec(
        name="sunset_remastered",
        title="Sunset Remastered (130 BPM Drift / Brazilian Phonk)",
        module_path="tracks.sunset_remastered.song",
        source_files=(
            _TRACKS_DIR / "sunset_remastered" / "config.py",
            _TRACKS_DIR / "sunset_remastered" / "patterns.py",
            _TRACKS_DIR / "sunset_remastered" / "song.py",
        ),
    ),
    "bird_bath": TrackSpec(
        name="bird_bath",
        title="Bird Bath (Decelerating Risset)",
        module_path="tracks.bird_bath.song",
        source_files=(
            _TRACKS_DIR / "bird_bath" / "config.py",
            _TRACKS_DIR / "bird_bath" / "patterns.py",
            _TRACKS_DIR / "bird_bath" / "song.py",
        ),
    ),
    "evening_bike_ride": TrackSpec(
        name="evening_bike_ride",
        title="Evening Bike Ride (96 BPM Nocturnal)",
        module_path="tracks.evening_bike_ride.song",
        source_files=(
            _TRACKS_DIR / "evening_bike_ride" / "config.py",
            _TRACKS_DIR / "evening_bike_ride" / "patterns.py",
            _TRACKS_DIR / "evening_bike_ride" / "song.py",
        ),
    ),
    "skeleton": TrackSpec(
        name="skeleton",
        title="Skeleton (140 BPM Aggressive Phonk)",
        module_path="tracks.skeleton.song",
        source_files=(
            _TRACKS_DIR / "skeleton" / "config.py",
            _TRACKS_DIR / "skeleton" / "patterns.py",
            _TRACKS_DIR / "skeleton" / "song.py",
        ),
    ),
    "skeleton_extended": TrackSpec(
        name="skeleton_extended",
        title="Skeleton Extended (140 BPM 8-Section Aggressive Phonk)",
        module_path="tracks.skeleton.song_extended",
        source_files=(
            _TRACKS_DIR / "skeleton" / "config.py",
            _TRACKS_DIR / "skeleton" / "patterns.py",
            _TRACKS_DIR / "skeleton" / "song_extended.py",
        ),
    ),
    "sunlit_cruise": TrackSpec(
        name="sunlit_cruise",
        title="Sunlit Cruise (112 BPM Synthwave)",
        module_path="tracks.sunlit_cruise.song",
        source_files=(
            _TRACKS_DIR / "sunlit_cruise" / "config.py",
            _TRACKS_DIR / "sunlit_cruise" / "patterns.py",
            _TRACKS_DIR / "sunlit_cruise" / "song.py",
        ),
    ),
    "baile_phonk": TrackSpec(
        name="baile_phonk",
        title="Baile Phonk (136 BPM Brazilian Phonk)",
        module_path="tracks.baile_phonk.song",
        source_files=(
            _TRACKS_DIR / "baile_phonk" / "config.py",
            _TRACKS_DIR / "baile_phonk" / "patterns.py",
            _TRACKS_DIR / "baile_phonk" / "song.py",
        ),
    ),
    "baile_phonk_slow": TrackSpec(
        name="baile_phonk_slow",
        title="Baile Phonk Slow (96 BPM Super Slowed)",
        module_path="tracks.baile_phonk.song_slow",
        source_files=(
            _TRACKS_DIR / "baile_phonk" / "config.py",
            _TRACKS_DIR / "baile_phonk" / "patterns.py",
            _TRACKS_DIR / "baile_phonk" / "song.py",
            _TRACKS_DIR / "baile_phonk" / "song_slow.py",
        ),
    ),
    "baile_phonk_extended": TrackSpec(
        name="baile_phonk_extended",
        title="Baile Phonk Extended (136 BPM 8-Section Journey)",
        module_path="tracks.baile_phonk.song_extended",
        source_files=(
            _TRACKS_DIR / "baile_phonk" / "config.py",
            _TRACKS_DIR / "baile_phonk" / "patterns.py",
            _TRACKS_DIR / "baile_phonk" / "song.py",
            _TRACKS_DIR / "baile_phonk" / "song_extended.py",
        ),
    ),
    "crimson_horizon": TrackSpec(
        name="crimson_horizon",
        title="Crimson Horizon (128 BPM Big Beat Electronic)",
        module_path="tracks.crimson_horizon.song",
        source_files=(
            _TRACKS_DIR / "crimson_horizon" / "config.py",
            _TRACKS_DIR / "crimson_horizon" / "patterns.py",
            _TRACKS_DIR / "crimson_horizon" / "song.py",
        ),
    ),
    "submerged_signal": TrackSpec(
        name="submerged_signal",
        title="Submerged Signal (174 BPM Liquid-Tech Drum & Bass)",
        module_path="tracks.submerged_signal.song",
        source_files=(
            _TRACKS_DIR / "submerged_signal" / "config.py",
            _TRACKS_DIR / "submerged_signal" / "patterns.py",
            _TRACKS_DIR / "submerged_signal" / "song.py",
        ),
    ),
    "abyssal_pulse": TrackSpec(
        name="abyssal_pulse",
        title="Abyssal Pulse (140 BPM Deep Dubstep)",
        module_path="tracks.abyssal_pulse.song",
        source_files=(
            _TRACKS_DIR / "abyssal_pulse" / "config.py",
            _TRACKS_DIR / "abyssal_pulse" / "patterns.py",
            _TRACKS_DIR / "abyssal_pulse" / "song.py",
        ),
    ),
    "hearthvale_village": TrackSpec(
        name="hearthvale_village",
        title="Hearthvale Village (Act I - 108 BPM RPG Town Theme)",
        module_path="tracks.hearthvale_village.song",
        source_files=(
            _TRACKS_DIR / "hearthvale_village" / "config.py",
            _TRACKS_DIR / "hearthvale_village" / "patterns.py",
            _TRACKS_DIR / "hearthvale_village" / "song.py",
        ),
    ),
    "hearthvale_ashes": TrackSpec(
        name="hearthvale_ashes",
        title="Hearthvale Ashes (Act II - 74 BPM Ruined Village Theme)",
        module_path="tracks.hearthvale_ashes.song",
        source_files=(
            _TRACKS_DIR / "hearthvale_ashes" / "config.py",
            _TRACKS_DIR / "hearthvale_ashes" / "patterns.py",
            _TRACKS_DIR / "hearthvale_ashes" / "song.py",
        ),
    ),
    "when_the_ssh_drops": TrackSpec(
        name="when_the_ssh_drops",
        title="When The SSH Drops",
        module_path="tracks.when_the_ssh_drops.song",
        source_files=(
            _TRACKS_DIR / "when_the_ssh_drops" / "config.py",
            _TRACKS_DIR / "when_the_ssh_drops" / "patterns.py",
            _TRACKS_DIR / "when_the_ssh_drops" / "song.py",
        ),
    ),
    "when_the_ssh_drops_vocal": TrackSpec(
        name="when_the_ssh_drops_vocal",
        title="When The SSH Drops (Vocal)",
        module_path="tracks.when_the_ssh_drops_vocal.song",
        source_files=(
            _TRACKS_DIR / "when_the_ssh_drops" / "config.py",
            _TRACKS_DIR / "when_the_ssh_drops" / "patterns.py",
            _TRACKS_DIR / "when_the_ssh_drops" / "song.py",
            _TRACKS_DIR / "when_the_ssh_drops_vocal" / "config.py",
            _TRACKS_DIR / "when_the_ssh_drops_vocal" / "patterns.py",
            _TRACKS_DIR / "when_the_ssh_drops_vocal" / "song.py",
        ),
    ),
    "carioca_bounce": TrackSpec(
        name="carioca_bounce",
        title="Carioca Bounce (132 BPM Funky Brazilian Phonk)",
        module_path="tracks.carioca_bounce.song",
        source_files=(
            _TRACKS_DIR / "carioca_bounce" / "config.py",
            _TRACKS_DIR / "carioca_bounce" / "patterns.py",
            _TRACKS_DIR / "carioca_bounce" / "song.py",
        ),
    ),
    "carioca_bounce_slowed": TrackSpec(
        name="carioca_bounce_slowed",
        title="Carioca Bounce Slowed (0.85x Varispeed & Reverb)",
        module_path="tracks.carioca_bounce.song_slowed",
        source_files=(
            _TRACKS_DIR / "carioca_bounce" / "config.py",
            _TRACKS_DIR / "carioca_bounce" / "patterns.py",
            _TRACKS_DIR / "carioca_bounce" / "song.py",
            _TRACKS_DIR / "carioca_bounce" / "song_slowed.py",
        ),
    ),
    "carioca_bounce_ultra_slowed": TrackSpec(
        name="carioca_bounce_ultra_slowed",
        title="Carioca Bounce Ultra Slowed (0.72x Varispeed, Reverb & Wobble)",
        module_path="tracks.carioca_bounce.song_ultra_slowed",
        source_files=(
            _TRACKS_DIR / "carioca_bounce" / "config.py",
            _TRACKS_DIR / "carioca_bounce" / "patterns.py",
            _TRACKS_DIR / "carioca_bounce" / "song.py",
            _TRACKS_DIR / "carioca_bounce" / "song_ultra_slowed.py",
        ),
    ),
    "carioca_bounce_extended": TrackSpec(
        name="carioca_bounce_extended",
        title="Carioca Bounce Extended (132 BPM 7-Section DJ Mix)",
        module_path="tracks.carioca_bounce.song_extended",
        source_files=(
            _TRACKS_DIR / "carioca_bounce" / "config.py",
            _TRACKS_DIR / "carioca_bounce" / "patterns.py",
            _TRACKS_DIR / "carioca_bounce" / "song.py",
            _TRACKS_DIR / "carioca_bounce" / "song_extended.py",
        ),
    ),
    "fractured_revelation": TrackSpec(
        name="fractured_revelation",
        title="Fractured Revelation (92 BPM Post-Twist Suspense RPG)",
        module_path="tracks.fractured_revelation.song",
        source_files=(
            _TRACKS_DIR / "fractured_revelation" / "config.py",
            _TRACKS_DIR / "fractured_revelation" / "patterns.py",
            _TRACKS_DIR / "fractured_revelation" / "song.py",
        ),
    ),
    "trackside_farewell": TrackSpec(
        name="trackside_farewell",
        title="Trackside Farewell (108 BPM Jazz-Fusion / Texas Blues Tribute)",
        module_path="tracks.trackside_farewell.song",
        source_files=(
            _TRACKS_DIR / "trackside_farewell" / "config.py",
            _TRACKS_DIR / "trackside_farewell" / "patterns.py",
            _TRACKS_DIR / "trackside_farewell" / "song.py",
        ),
    ),
    "cold_dominion": TrackSpec(
        name="cold_dominion",
        title="Cold Dominion (138 BPM Dark Phonk)",
        module_path="tracks.cold_dominion.song",
        source_files=(
            _TRACKS_DIR / "cold_dominion" / "config.py",
            _TRACKS_DIR / "cold_dominion" / "patterns.py",
            _TRACKS_DIR / "cold_dominion" / "song.py",
        ),
    ),
    "forest_sprint": TrackSpec(
        name="forest_sprint",
        title="Forest Sprint (148 BPM Upbeat Chiptune)",
        module_path="tracks.forest_sprint.song",
        source_files=(
            _TRACKS_DIR / "forest_sprint" / "config.py",
            _TRACKS_DIR / "forest_sprint" / "patterns.py",
            _TRACKS_DIR / "forest_sprint" / "song.py",
        ),
    ),
    "keygen_horizon": TrackSpec(
        name="keygen_horizon",
        title="Keygen Horizon (152 BPM Late-90s Cracktro)",
        module_path="tracks.keygen_horizon.song",
        source_files=(
            _TRACKS_DIR / "keygen_horizon" / "config.py",
            _TRACKS_DIR / "keygen_horizon" / "patterns.py",
            _TRACKS_DIR / "keygen_horizon" / "song.py",
        ),
    ),
    "obsidian_dune": TrackSpec(
        name="obsidian_dune",
        title="Obsidian Dune (116 BPM Ambient-Industrial / IDM)",
        module_path="tracks.obsidian_dune.song",
        source_files=(
            _TRACKS_DIR / "obsidian_dune" / "config.py",
            _TRACKS_DIR / "obsidian_dune" / "patterns.py",
            _TRACKS_DIR / "obsidian_dune" / "song.py",
        ),
    ),
    "boreal_night_watch": TrackSpec(
        name="boreal_night_watch",
        title="Boreal Night Watch (82 BPM Late-Night Lo-Fi)",
        module_path="tracks.boreal_night_watch.song",
        source_files=(
            _TRACKS_DIR / "boreal_night_watch" / "config.py",
            _TRACKS_DIR / "boreal_night_watch" / "patterns.py",
            _TRACKS_DIR / "boreal_night_watch" / "song.py",
        ),
    ),
    "thunder_surge": TrackSpec(
        name="thunder_surge",
        title="Thunder Surge (144 BPM High-Energy Agro Phonk)",
        module_path="tracks.thunder_surge.song",
        source_files=(
            _TRACKS_DIR / "thunder_surge" / "config.py",
            _TRACKS_DIR / "thunder_surge" / "patterns.py",
            _TRACKS_DIR / "thunder_surge" / "song.py",
        ),
    ),
    "thunder_surge_slowed": TrackSpec(
        name="thunder_surge_slowed",
        title="Thunder Surge Slowed (0.85x Varispeed & Reverb)",
        module_path="tracks.thunder_surge.song_slowed",
        source_files=(
            _TRACKS_DIR / "thunder_surge" / "config.py",
            _TRACKS_DIR / "thunder_surge" / "patterns.py",
            _TRACKS_DIR / "thunder_surge" / "song.py",
            _TRACKS_DIR / "thunder_surge" / "song_slowed.py",
        ),
    ),
    "thunder_surge_ultra_slowed": TrackSpec(
        name="thunder_surge_ultra_slowed",
        title="Thunder Surge Ultra Slowed (0.72x Varispeed, Reverb & Wobble)",
        module_path="tracks.thunder_surge.song_ultra_slowed",
        source_files=(
            _TRACKS_DIR / "thunder_surge" / "config.py",
            _TRACKS_DIR / "thunder_surge" / "patterns.py",
            _TRACKS_DIR / "thunder_surge" / "song.py",
            _TRACKS_DIR / "thunder_surge" / "song_ultra_slowed.py",
        ),
    ),
    "pacific_meadow": TrackSpec(
        name="pacific_meadow",
        title="Pacific Meadow (112 BPM Synth-Driven Electronica)",
        module_path="tracks.pacific_meadow.song",
        source_files=(
            _TRACKS_DIR / "pacific_meadow" / "config.py",
            _TRACKS_DIR / "pacific_meadow" / "patterns.py",
            _TRACKS_DIR / "pacific_meadow" / "song.py",
        ),
    ),
    "canopy_glitch": TrackSpec(
        name="canopy_glitch",
        title="Canopy Glitch (140 BPM Retro Jungle Dubstep)",
        module_path="tracks.canopy_glitch.song",
        source_files=(
            _TRACKS_DIR / "canopy_glitch" / "config.py",
            _TRACKS_DIR / "canopy_glitch" / "patterns.py",
            _TRACKS_DIR / "canopy_glitch" / "song.py",
        ),
    ),
    "meridian_odyssey": TrackSpec(
        name="meridian_odyssey",
        title="Meridian Odyssey (9:00 Multi-Tempo Modern-Hybrid)",
        module_path="tracks.meridian_odyssey.song",
        source_files=(
            _TRACKS_DIR / "meridian_odyssey" / "config.py",
            _TRACKS_DIR / "meridian_odyssey" / "patterns.py",
            _TRACKS_DIR / "meridian_odyssey" / "song.py",
        ),
    ),
    "voronoi_prism": TrackSpec(
        name="voronoi_prism",
        title="Voronoi Prism (152 BPM Hybrid IDM / Voronoi Polyrhythm)",
        module_path="tracks.voronoi_prism.song",
        source_files=(
            _TRACKS_DIR / "voronoi_prism" / "config.py",
            _TRACKS_DIR / "voronoi_prism" / "patterns.py",
            _TRACKS_DIR / "voronoi_prism" / "song.py",
        ),
    ),
    "smelting_atrium": TrackSpec(
        name="smelting_atrium",
        title="Smelting Atrium (124 BPM Pure D Phrygian Industrial)",
        module_path="tracks.smelting_atrium.song",
        source_files=(
            _TRACKS_DIR / "smelting_atrium" / "config.py",
            _TRACKS_DIR / "smelting_atrium" / "patterns.py",
            _TRACKS_DIR / "smelting_atrium" / "song.py",
        ),
    ),
    "serra_breaker": TrackSpec(
        name="serra_breaker",
        title="Serra Breaker (136 BPM Brazilian Phonk x Big-Beat)",
        module_path="tracks.serra_breaker.song",
        source_files=(
            _TRACKS_DIR / "serra_breaker" / "config.py",
            _TRACKS_DIR / "serra_breaker" / "patterns.py",
            _TRACKS_DIR / "serra_breaker" / "song.py",
        ),
    ),
    "hornstrandir_drift": TrackSpec(
        name="hornstrandir_drift",
        title="Hornstrandir Drift (140 BPM Arctic Future Bass)",
        module_path="tracks.hornstrandir_drift.song",
        source_files=(
            _TRACKS_DIR / "hornstrandir_drift" / "config.py",
            _TRACKS_DIR / "hornstrandir_drift" / "patterns.py",
            _TRACKS_DIR / "hornstrandir_drift" / "song.py",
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
