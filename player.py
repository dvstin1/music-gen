# copyright 2026 Dustin Massop, License: GPLv2
"""Pygame live-looper deck: playback, track matrix, meters, and clickable timeline."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import time
import wave

import numpy as np

from config import (
    ARRANGEMENT_MAP_PATH,
    MASTER_WAV_PATH,
    SAMPLE_RATE,
    SAMPLES_PER_BAR,
    TOTAL_BARS,
    TRACK_NAMES,
    format_timestamp,
)

WIDTH, HEIGHT = 1000, 500
BG = (14, 14, 20)
PANEL = (26, 26, 38)
FG = (230, 230, 240)
DIM = (110, 110, 130)
ACCENT = (255, 70, 120)
TRACK_COLORS = {
    "kick_snare": (255, 90, 90),
    "perc_hats": (255, 190, 70),
    "bass_808": (120, 90, 255),
    "cowbell_lead": (80, 220, 160),
    "atmosphere_arp": (80, 170, 255),
}
SECTION_SHADES = ((38, 38, 56), (30, 30, 46))


def load_wav(path: Path) -> np.ndarray:
    """Load a 16-bit stereo WAV into an int16 array of shape (N, 2)."""
    with wave.open(str(path), "rb") as wf:
        if wf.getsampwidth() != 2:
            raise ValueError("Only 16-bit WAV files are supported")
        channels = wf.getnchannels()
        data = np.frombuffer(wf.readframes(wf.getnframes()), dtype="<i2")
    data = data.reshape(-1, channels)
    if channels == 1:
        data = np.repeat(data, 2, axis=1)
    return np.ascontiguousarray(data)


class Deck:
    """Playback engine with sample-position tracking built on pygame.mixer.Sound."""

    def __init__(self, pygame_mod, audio: np.ndarray) -> None:
        self.pg = pygame_mod
        self.audio = audio
        self.total = audio.shape[0]
        self.pos = 0  # sample position when paused / at last start
        self.playing = False
        self._t0 = 0.0
        self._sound = None

    def current_sample(self) -> int:
        """Return current playback position in samples."""
        if self.playing:
            elapsed = int((time.monotonic() - self._t0) * SAMPLE_RATE)
            return min(self.total, self.pos + elapsed)
        return self.pos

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
        """Jump to a sample position (bar-aligned callers pass exact multiples)."""
        was_playing = self.playing
        self.pg.mixer.stop()
        self.playing = False
        self.pos = int(max(0, min(self.total - 1, sample)))
        if was_playing:
            self.play()

    def seek_bar(self, bar_number: int) -> None:
        """Jump to the start of a 1-based bar."""
        bar = max(1, min(TOTAL_BARS, bar_number))
        self.seek_sample((bar - 1) * SAMPLES_PER_BAR)

    def levels(self) -> tuple[float, float]:
        """Return (left, right) RMS levels (0..1) for the last ~40 ms of audio."""
        pos = self.current_sample()
        win = int(0.04 * SAMPLE_RATE)
        seg = self.audio[max(0, pos - win) : pos].astype(np.float32) / 32768.0
        if seg.shape[0] == 0:
            return 0.0, 0.0
        rms = np.sqrt(np.mean(seg * seg, axis=0))
        return float(min(1.0, rms[0] * 2.2)), float(min(1.0, rms[1] * 2.2))


def _bar_at(sample: int) -> int:
    return max(1, min(TOTAL_BARS, sample // SAMPLES_PER_BAR + 1))


def run_player() -> int:
    """Launch the Pygame deck. Returns a process exit code."""
    import pygame  # imported lazily so rendering works without a display

    if not MASTER_WAV_PATH.exists() or not ARRANGEMENT_MAP_PATH.exists():
        print("Missing output/master.wav or arrangement_map.json; run with --render first.")
        return 1

    def load_all():
        with ARRANGEMENT_MAP_PATH.open(encoding="utf-8") as fh:
            amap = json.load(fh)
        return amap, load_wav(MASTER_WAV_PATH)

    amap, audio = load_all()

    pygame.mixer.pre_init(SAMPLE_RATE, -16, 2, 1024)
    pygame.init()
    screen = pygame.display.set_mode((WIDTH, HEIGHT))
    pygame.display.set_caption("Phonk Live-Looper Deck")
    clock = pygame.time.Clock()
    big = pygame.font.SysFont("monospace", 54, bold=True)
    mid = pygame.font.SysFont("monospace", 26, bold=True)
    small = pygame.font.SysFont("monospace", 15)

    deck = Deck(pygame, audio)
    status = "Press SPACE to play"
    timeline = pygame.Rect(30, 440, WIDTH - 60, 26)
    total_bars = amap["total_bars"]

    def draw_meter(x, y, w, h, level):
        pygame.draw.rect(screen, PANEL, (x, y, w, h))
        fill = int(w * level)
        color = (80, 220, 120) if level < 0.7 else (255, 200, 60) if level < 0.9 else (255, 70, 70)
        pygame.draw.rect(screen, color, (x, y, fill, h))

    running = True
    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                cur_bar = _bar_at(deck.current_sample())
                if event.key in (pygame.K_ESCAPE, pygame.K_q):
                    running = False
                elif event.key == pygame.K_SPACE:
                    deck.toggle()
                    status = "Playing" if deck.playing else "Paused"
                elif event.key == pygame.K_LEFT:
                    deck.seek_bar(cur_bar - 4)
                elif event.key == pygame.K_RIGHT:
                    deck.seek_bar(cur_bar + 4)
                elif event.key == pygame.K_DOWN:
                    deck.seek_bar(cur_bar - 16)
                elif event.key == pygame.K_UP:
                    deck.seek_bar(cur_bar + 16)
                elif event.key == pygame.K_r:
                    import arrange

                    was_playing, resume_bar = deck.playing, cur_bar
                    deck.pause()
                    status = "Rendering..."
                    screen.fill(BG)
                    screen.blit(mid.render(status, True, ACCENT), (30, 30))
                    pygame.display.flip()
                    arrange.render_track(quiet=True)
                    amap, audio = load_all()
                    deck = Deck(pygame, audio)
                    deck.seek_bar(resume_bar)
                    if was_playing:
                        deck.play()
                    status = "Reloaded audio"
            elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                if timeline.inflate(0, 16).collidepoint(event.pos):
                    frac = (event.pos[0] - timeline.x) / timeline.width
                    frac = min(max(frac, 0.0), 1.0)
                    deck.seek_bar(int(frac * total_bars) + 1)

        sample = deck.current_sample()
        if deck.playing and sample >= deck.total:
            deck.pause()
            deck.pos = 0
            status = "Finished"
        bar = _bar_at(sample)
        bar_info = amap["bars"][bar - 1]
        secs = sample / SAMPLE_RATE

        screen.fill(BG)
        screen.blit(big.render(f"BAR {bar:03d} / {total_bars}", True, FG), (30, 18))
        screen.blit(mid.render(bar_info["section"].upper(), True, ACCENT), (30, 82))
        stamp = f"{format_timestamp(secs)} / {amap['duration_formatted']}"
        screen.blit(mid.render(stamp, True, FG), (WIDTH - 30 - mid.size(stamp)[0], 30))
        screen.blit(small.render(status, True, DIM), (WIDTH - 30 - small.size(status)[0], 70))

        # Track matrix
        top = 130
        for i, name in enumerate(TRACK_NAMES):
            y = top + i * 40
            st = bar_info["tracks"][name]
            color = TRACK_COLORS.get(name, FG)
            pygame.draw.rect(screen, PANEL, (30, y, 640, 34), border_radius=4)
            led = color if st["active"] else (50, 50, 60)
            pygame.draw.circle(screen, led, (50, y + 17), 9)
            screen.blit(small.render(name, True, FG if st["active"] else DIM), (70, y + 9))
            bx, bw = 230, 300
            pygame.draw.rect(screen, (40, 40, 56), (bx, y + 11, bw, 12))
            lvl = min(1.0, st["gain"] / 1.1) if st["active"] else 0.0
            pygame.draw.rect(screen, color, (bx, y + 11, int(bw * lvl), 12))
            txt = f"{st['gain']:.2f}" if st["active"] else "MUTE"
            screen.blit(small.render(txt, True, FG if st["active"] else DIM), (545, y + 9))
            if st["active"] and st.get("lp_cutoff_hz"):
                screen.blit(small.render(f"LP {int(st['lp_cutoff_hz'])}", True, DIM), (595, y + 9))

        # Stereo output meters
        left, right = deck.levels() if deck.playing else (0.0, 0.0)
        screen.blit(small.render("OUTPUT", True, DIM), (700, top))
        screen.blit(small.render("L", True, FG), (700, top + 28))
        draw_meter(720, top + 28, 250, 18, left)
        screen.blit(small.render("R", True, FG), (700, top + 56))
        draw_meter(720, top + 56, 250, 18, right)
        help_lines = ("SPACE play/pause", "</> -/+ 4 bars", "^/v +/- 16 bars", "click timeline: seek", "R re-render  Q quit")
        for i, line in enumerate(help_lines):
            screen.blit(small.render(line, True, DIM), (700, top + 100 + i * 22))

        # Timeline with section markers
        for idx, sec in enumerate(amap["sections"]):
            x0 = timeline.x + int(timeline.width * (sec["start_bar"] - 1) / total_bars)
            x1 = timeline.x + int(timeline.width * sec["end_bar"] / total_bars)
            pygame.draw.rect(screen, SECTION_SHADES[idx % 2], (x0, timeline.y, x1 - x0, timeline.height))
            pygame.draw.line(screen, DIM, (x0, timeline.y - 6), (x0, timeline.bottom), 1)
            label = sec["name"] if x1 - x0 > 90 else sec["name"].split()[0]
            screen.blit(small.render(label, True, DIM), (x0 + 3, timeline.y - 22))
        px = timeline.x + int(timeline.width * min(1.0, sample / deck.total))
        pygame.draw.rect(screen, ACCENT, (timeline.x, timeline.y + 20, max(0, px - timeline.x), 6))
        pygame.draw.line(screen, FG, (px, timeline.y - 4), (px, timeline.bottom + 4), 2)

        pygame.display.flip()
        clock.tick(30)

    pygame.quit()
    return 0


if __name__ == "__main__":
    sys.exit(run_player())
