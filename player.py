# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright 2026 Dustin Massop
"""Reusable Pygame live-looper deck: playback, track matrix, meters, and timeline."""

from __future__ import annotations

from bisect import bisect_right
import json
from pathlib import Path
import sys
import time

import numpy as np

from audio_io import load_audio_stereo_int16
from config import (
    SAMPLE_RATE,
    format_timestamp,
    track_map_path,
    track_master_ogg,
)

WIDTH, HEIGHT = 1000, 500
BG = (14, 14, 20)
PANEL = (26, 26, 38)
FG = (230, 230, 240)
DIM = (115, 115, 138)
ACCENT = (255, 70, 120)
CYAN = (70, 210, 255)

TRACK_COLORS = {
    # Sunset (drift / Brazilian phonk)
    "kick_snare": (255, 90, 90),
    "perc_hats": (255, 190, 70),
    "bass_808": (120, 90, 255),
    "cowbell_lead": (80, 220, 160),
    "atmosphere_arp": (80, 170, 255),
    # Bird Bath (decelerating Risset chiptune / synth)
    "risset_drums": (255, 185, 65),
    "bass_drum": (255, 75, 95),
    "synth_bass": (155, 90, 255),
    "lead_synth": (60, 235, 175),
    "pluck_counter": (75, 195, 255),
    "harmony_pad": (255, 115, 210),
    # Chill Groove / Evening Bike Ride (96 BPM nocturnal electronic)
    "drums_12bit": (255, 170, 75),
    "sub_bass": (130, 85, 255),
    "mid_bass": (210, 110, 255),
    "epiano_chords": (95, 185, 255),
    "bell_arp": (255, 220, 110),
    # Skeleton (140 BPM aggressive phonk)
    "drums_phonk": (255, 80, 85),
    "reese_bass": (155, 70, 255),
    "grunge_cowbell": (255, 175, 65),
    "beepy_glitch": (75, 240, 220),
    "buzzy_porta": (255, 95, 195),
    "chorus_hook": (110, 235, 125),
    # Sunlit Cruise (112 BPM cheerful F Major/Lydian synthwave; shares synth_bass above)
    "drums_synthwave": (255, 110, 80),
    "poly_chords": (255, 195, 70),
    "arp_runner": (70, 225, 245),
    "lead_melody": (255, 95, 175),
    "bell_counter": (125, 240, 145),
    "string_swell": (145, 175, 255),
    # Baile Phonk family (regular, slow, extended; shares sub_bass & mid_bass above)
    "drums_baile": (255, 85, 70),
    "perc_tamborzao": (255, 195, 55),
    "main_melody": (55, 235, 165),
    "octave_backup": (75, 215, 255),
    "sustain_bed": (255, 120, 210),
    # Crimson Horizon (128 BPM Big Beat Electronic; shares sub_bass above)
    "drums_breakbeat": (255, 70, 95),
    "perc_fills": (255, 165, 60),
    "acid_reese_bass": (195, 75, 255),
    "string_anthem": (110, 185, 255),
    "lead_brass_hook": (255, 215, 75),
    "arp_pulse": (65, 235, 195),
}
FALLBACK_PALETTE = (
    (255, 90, 90),
    (255, 190, 70),
    (130, 100, 255),
    (70, 230, 165),
    (80, 185, 255),
    (255, 120, 205),
)
SECTION_SHADES = ((38, 38, 56), (29, 29, 44))


def load_audio(path: Path, sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    """Load an audio file (.ogg/.wav) as contiguous 16-bit stereo PCM (N, 2)."""
    stereo, _ = load_audio_stereo_int16(path, sample_rate=sample_rate)
    return stereo


class Deck:
    """Playback engine with sample-position tracking built on pygame.mixer.Sound."""

    def __init__(
        self,
        pygame_mod,
        audio: np.ndarray,
        sample_rate: int = SAMPLE_RATE,
        frame_starts: list[int] | None = None,
    ) -> None:
        self.pg = pygame_mod
        self.audio = audio
        self.sample_rate = sample_rate
        self.total = audio.shape[0]
        self.frame_starts = frame_starts or [0]
        self.pos = 0
        self.playing = False
        self._t0 = 0.0
        self._sound = None

    def current_sample(self) -> int:
        """Return current playback position in samples."""
        if self.playing:
            elapsed = int((time.monotonic() - self._t0) * self.sample_rate)
            return min(self.total, self.pos + elapsed)
        return self.pos

    def current_frame_index(self) -> int:
        """Return 0-based index into arrangement_map['bars'] for the current playhead."""
        idx = bisect_right(self.frame_starts, self.current_sample()) - 1
        return max(0, min(len(self.frame_starts) - 1, idx))

    def play(self) -> None:
        """Start (or resume) playback from the stored position."""
        if self.pos >= self.total:
            self.pos = 0
        chunk = np.ascontiguousarray(self.audio[self.pos :])
        self._sound = self.pg.mixer.Sound(buffer=chunk.tobytes())
        self._sound.play()
        self._t0 = time.monotonic()
        self.playing = True

    def pause(self) -> None:
        """Pause playback, remembering position."""
        self.pos = self.current_sample()
        self.playing = False
        self.pg.mixer.stop()

    def toggle(self) -> None:
        """Toggle play/pause."""
        if self.playing:
            self.pause()
        else:
            self.play()

    def seek_sample(self, sample: int) -> None:
        """Jump to an exact sample position."""
        was_playing = self.playing
        self.pg.mixer.stop()
        self.playing = False
        self.pos = int(max(0, min(max(0, self.total - 1), sample)))
        if was_playing:
            self.play()

    def seek_frame(self, frame_index: int) -> None:
        """Jump to a 0-based frame/bar entry in the loaded arrangement map."""
        clamped = max(0, min(len(self.frame_starts) - 1, frame_index))
        self.seek_sample(self.frame_starts[clamped])

    def seek_bar(self, bar_number: int) -> None:
        """Jump to a 1-based bar/frame index (backwards-compatible helper)."""
        self.seek_frame(bar_number - 1)

    def seek_seconds(self, seconds: float) -> None:
        """Jump to an arbitrary timestamp in seconds."""
        self.seek_sample(int(round(seconds * self.sample_rate)))

    def levels(self) -> tuple[float, float]:
        """Return (left, right) RMS levels (0..1) for the last ~40 ms of audio."""
        pos = self.current_sample()
        win = int(0.04 * self.sample_rate)
        seg = self.audio[max(0, pos - win) : pos].astype(np.float32) / 32768.0
        if seg.shape[0] == 0:
            return 0.0, 0.0
        rms = np.sqrt(np.mean(seg * seg, axis=0))
        return float(min(1.0, rms[0] * 2.2)), float(min(1.0, rms[1] * 2.2))


def _load_track_assets(track_name: str) -> tuple[dict, np.ndarray, list[int]]:
    """Load arrangement_map.json, master.ogg, and frame start offsets for track_name."""
    map_path = track_map_path(track_name)
    audio_path = track_master_ogg(track_name)
    with map_path.open(encoding="utf-8") as fh:
        amap = json.load(fh)
    sr = int(amap.get("sample_rate", SAMPLE_RATE))
    audio = load_audio(audio_path, sample_rate=sr)
    starts = [int(entry["start_sample"]) for entry in amap["bars"]]
    return amap, audio, starts


def run_player(track_name: str = "bird_bath") -> int:
    """Launch the Pygame deck for the specified track. Returns a process exit code."""
    import pygame  # imported lazily so rendering works without a display

    audio_path = track_master_ogg(track_name)
    map_path = track_map_path(track_name)
    if not audio_path.exists() or not map_path.exists():
        print(
            f"Missing {audio_path} or {map_path}; "
            f"run with: python3 main.py --track {track_name} --render"
        )
        return 1

    amap, audio, starts = _load_track_assets(track_name)
    sr = int(amap.get("sample_rate", SAMPLE_RATE))

    pygame.mixer.pre_init(sr, -16, 2, 1024)
    pygame.init()
    screen = pygame.display.set_mode((WIDTH, HEIGHT))
    title = amap.get("title", track_name)
    pygame.display.set_caption(f"Live-Looper Deck — {title}")
    clock = pygame.time.Clock()
    big = pygame.font.SysFont("monospace", 44, bold=True)
    mid = pygame.font.SysFont("monospace", 22, bold=True)
    small = pygame.font.SysFont("monospace", 14)

    deck = Deck(pygame, audio, sample_rate=sr, frame_starts=starts)
    status = "Press SPACE to play"
    timeline = pygame.Rect(30, 442, WIDTH - 60, 26)
    scrubbing = False

    def draw_meter(x: int, y: int, w: int, h: int, level: float) -> None:
        pygame.draw.rect(screen, PANEL, (x, y, w, h))
        fill = int(w * level)
        color = (
            (80, 220, 120)
            if level < 0.7
            else (255, 200, 60)
            if level < 0.9
            else (255, 70, 70)
        )
        pygame.draw.rect(screen, color, (x, y, fill, h))

    def scrub_to_mouse(mouse_x: int) -> None:
        frac = (mouse_x - timeline.x) / float(timeline.width)
        frac = min(max(frac, 0.0), 1.0)
        deck.seek_sample(int(frac * (deck.total - 1)))

    running = True
    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                cur_idx = deck.current_frame_index()
                step_small = 4
                step_large = 16
                if event.key in (pygame.K_ESCAPE, pygame.K_q):
                    running = False
                elif event.key == pygame.K_SPACE:
                    deck.toggle()
                    status = "Playing" if deck.playing else "Paused"
                elif event.key == pygame.K_LEFT:
                    deck.seek_frame(cur_idx - step_small)
                elif event.key == pygame.K_RIGHT:
                    deck.seek_frame(cur_idx + step_small)
                elif event.key == pygame.K_DOWN:
                    deck.seek_frame(cur_idx - step_large)
                elif event.key == pygame.K_UP:
                    deck.seek_frame(cur_idx + step_large)
                elif event.key == pygame.K_r:
                    from tracks import get_track

                    was_playing = deck.playing
                    resume_sample = deck.current_sample()
                    deck.pause()
                    status = f"Rendering {track_name}..."
                    screen.fill(BG)
                    screen.blit(mid.render(status, True, ACCENT), (30, 30))
                    pygame.display.flip()
                    get_track(track_name).render_track(quiet=True)
                    amap, audio, starts = _load_track_assets(track_name)
                    deck = Deck(pygame, audio, sample_rate=sr, frame_starts=starts)
                    deck.seek_sample(resume_sample)
                    if was_playing:
                        deck.play()
                    status = f"Reloaded {track_name}"
            elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                if timeline.inflate(0, 18).collidepoint(event.pos):
                    scrubbing = True
                    scrub_to_mouse(event.pos[0])
            elif event.type == pygame.MOUSEBUTTONUP and event.button == 1:
                scrubbing = False
            elif event.type == pygame.MOUSEMOTION and scrubbing:
                scrub_to_mouse(event.pos[0])

        sample = deck.current_sample()
        if deck.playing and sample >= deck.total:
            deck.pause()
            deck.pos = 0
            status = "Finished"

        frame_idx = deck.current_frame_index()
        frame_info = amap["bars"][frame_idx]
        secs = sample / float(sr)

        screen.fill(BG)

        # Header readout (supports BAR mode for sunset and CYCLE + live BPM for risset_glitch)
        unit_label = amap.get("unit_label", "BAR")
        if unit_label == "CYCLE":
            cur_cycle = frame_info.get("cycle", 1)
            total_cycles = amap.get("total_cycles", 1)
            headline = f"CYCLE {cur_cycle:02d} / {total_cycles:02d}"
        else:
            cur_bar = frame_info.get("bar", frame_idx + 1)
            headline = f"{unit_label} {cur_bar:03d} / {amap['total_bars']}"

        screen.blit(big.render(headline, True, FG), (30, 14))
        screen.blit(mid.render(frame_info["section"].upper(), True, ACCENT), (30, 68))

        stamp = f"{format_timestamp(secs)} / {amap['duration_formatted']}"
        screen.blit(mid.render(stamp, True, FG), (WIDTH - 30 - mid.size(stamp)[0], 18))

        live_bpm = frame_info.get("bpm")
        if live_bpm is not None:
            meta_str = f"{live_bpm:5.1f} BPM  |  {amap.get('root_note', '')} {amap.get('scale', '')}"
        else:
            meta_str = f"{amap.get('bpm_display', '')}  |  {amap.get('root_note', '')} {amap.get('scale', '')}"
        screen.blit(small.render(meta_str, True, CYAN), (WIDTH - 30 - small.size(meta_str)[0], 50))
        screen.blit(small.render(status, True, DIM), (WIDTH - 30 - small.size(status)[0], 72))

        # Dynamic live-looper track matrix (fits 5 or 6+ tracks cleanly)
        track_list: list[str] = amap["tracks"]
        top = 112
        row_step = 39 if len(track_list) <= 5 else 36
        row_h = row_step - 5

        for i, name in enumerate(track_list):
            y = top + i * row_step
            st = frame_info["tracks"][name]
            color = TRACK_COLORS.get(name, FALLBACK_PALETTE[i % len(FALLBACK_PALETTE)])
            pygame.draw.rect(screen, PANEL, (30, y, 645, row_h), border_radius=4)
            led = color if st["active"] else (50, 50, 62)
            pygame.draw.circle(screen, led, (48, y + row_h // 2), 8)
            screen.blit(
                small.render(name, True, FG if st["active"] else DIM),
                (66, y + (row_h - 15) // 2),
            )
            bx, bw = 220, 305
            bar_y = y + (row_h - 12) // 2
            pygame.draw.rect(screen, (40, 40, 56), (bx, bar_y, bw, 12))
            lvl = min(1.0, float(st["gain"]) / 1.15) if st["active"] else 0.0
            pygame.draw.rect(screen, color, (bx, bar_y, int(bw * lvl), 12))
            txt = f"{st['gain']:.2f}" if st["active"] else "MUTE"
            screen.blit(
                small.render(txt, True, FG if st["active"] else DIM),
                (538, y + (row_h - 15) // 2),
            )
            if st["active"] and st.get("lp_cutoff_hz"):
                screen.blit(
                    small.render(f"LP {int(st['lp_cutoff_hz'])}", True, DIM),
                    (592, y + (row_h - 15) // 2),
                )

        # Stereo output meters + shortcuts
        left, right = deck.levels() if deck.playing else (0.0, 0.0)
        screen.blit(small.render(f"TRACK: {track_name}", True, CYAN), (700, top))
        screen.blit(small.render("OUTPUT", True, DIM), (700, top + 24))
        screen.blit(small.render("L", True, FG), (700, top + 48))
        draw_meter(720, top + 48, 250, 16, left)
        screen.blit(small.render("R", True, FG), (700, top + 72))
        draw_meter(720, top + 72, 250, 16, right)

        help_lines = (
            "SPACE   play / pause",
            "</>     jump -/+ 4",
            "^/v     jump +/- 16",
            "click   scrub timeline",
            "R       re-render track",
            "Q / ESC quit",
        )
        for i, line in enumerate(help_lines):
            screen.blit(small.render(line, True, DIM), (700, top + 108 + i * 20))

        # Timeline with section markers (positioned accurately by duration_seconds)
        total_dur = max(0.001, float(amap["duration_seconds"]))
        for idx, sec in enumerate(amap["sections"]):
            x0 = timeline.x + int(timeline.width * (float(sec["start_sec"]) / total_dur))
            x1 = timeline.x + int(timeline.width * (float(sec["end_sec"]) / total_dur))
            pygame.draw.rect(
                screen,
                SECTION_SHADES[idx % 2],
                (x0, timeline.y, max(1, x1 - x0), timeline.height),
            )
            pygame.draw.line(screen, DIM, (x0, timeline.y - 6), (x0, timeline.bottom), 1)
            sec_w = x1 - x0
            raw_label = sec["name"]
            max_chars = max(4, (sec_w - 6) // 8)
            label = raw_label if len(raw_label) <= max_chars else raw_label[: max_chars - 1] + "."
            screen.blit(small.render(label, True, DIM), (x0 + 3, timeline.y - 22))

        px = timeline.x + int(timeline.width * min(1.0, sample / max(1, deck.total)))
        pygame.draw.rect(
            screen, ACCENT, (timeline.x, timeline.y + 20, max(0, px - timeline.x), 6)
        )
        pygame.draw.line(screen, FG, (px, timeline.y - 4), (px, timeline.bottom + 4), 2)

        pygame.display.flip()
        clock.tick(30)

    pygame.quit()
    return 0


if __name__ == "__main__":
    arg_track = sys.argv[1] if len(sys.argv) > 1 else "bird_bath"
    sys.exit(run_player(arg_track))
