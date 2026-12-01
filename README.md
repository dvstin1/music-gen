# music-gen

Modular multi-track Python procedural music generator with a shared DSP synthesizer,
reusable Pygame live-looper playback deck, and retro early-2000s 3D software visualizer
with `ffmpeg` MP4 export.

## Tracks

1. **`bird_bath`** *(default, 3:30 / 210 s, F Natural Minor)* — Deep perpetual-deceleration
   **Risset rhythm** (`116 -> 58 BPM` downward exponential curve across 4 octave-spaced layers
   `0.5x`, `1x`, `2x`, `4x` with an inverted constant-energy raised-cosine spectral window),
   dry bit-crushed 8-bit drums & LFSR glitch stutters, warm `F1 -> Db1 -> Bb0 -> C1` sub bass,
   call-and-response wistful lead & muted bell secondary melody, warm `Fm7/Dbmaj7/Bbm7/Csus4` pad,
   and live-looper knob-turn automations (HPF sweep, stereo reverb swell, warm drive ramp, LPF sweeps).
2. **`evening_bike_ride`** *(4:00 / 96 bars @ 96 BPM, D Minor / Dorian)* — Laid-back nocturnal chill
   electronic groove with `58%` swung 12-bit hardware-sampler drums (`effect_12bit_sampler`),
   dual-band `sub_bass` + `mid_bass` driving `bus_soft_clip()`, swappable `CHORD_STYLE` textures
   (`"hybrid"` default: 80s Juno/Oberheim polysynth on groove, 4-voice analog strings on breakdown/outro,
   dotted-delay marimba/xylophone accents in climax; also `"80s_synth"`, `"strings"`, `"marimba"`),
   tape wobble, dotted-eighth delayed lead, floating bell arpeggio, and a custom low-poly 3D
   dusk cycling narrative visualizer (`visualizer_evening_bike_ride.py`).
3. **`sunset`** *(4:55 / 160 bars @ 130 BPM, F natural minor)* — Melodic drift /
   Brazilian phonk instrumental with tamborzão percussion, split-band grungy 808s,
   TR-808 cowbell hooks, atmospheric breakdown arp, and kick sidechain ducking.
4. **`skeleton`** *(1:22 / 48 bars @ 140 BPM, C# Phrygian)* — High-energy aggressive phonk
   in three 16-bar blocks: heavy sustained saturated 808/Reese bass with sharp `165–245 ms`
   pre-impact micro-cutouts (active Bars 1–16, complete 16-bar bass dropout Bars 17–32,
   full-power max-drive return Bars 33–48), bold syncopated C# Phrygian cowbell/saw hook,
   call-and-response high-pitch beepy lead with `+7/+12st` upward pitch-shift glitches,
   expressive octave/fifth portamento counter-melody, 16-bar repeating `+4st` / `1.26x`
   pitched-up & time-compressed chorus hook (`Bars 13–16`, `29–32`, `45–48`), rapid 16th/32nd
   trap hi-hat rolls, heavy sidechain pump, and a retro `320x240` low-poly 3D dancing skeleton
   & bonfire visualizer (`visualizer_skeleton.py`).

## Install

```bash
pip install -r requirements.txt   # numpy, scipy, pygame
```

Ogg Vorbis audio I/O (`audio_io.py`) and video export (`--export-video`) require `ffmpeg` on `PATH`.
`synth.py` uses `scipy.signal` for Butterworth/biquad filters and automatically falls
back to an exact vectorized NumPy frequency-domain implementation if SciPy is not installed.

## CLI

Outputs are routed cleanly to `output/<track_name>/` (`master.ogg`, `arrangement_map.json`,
optional `stem_*.ogg`, and `<track_name>.mp4`).

| Command | Effect |
|---|---|
| `python3 main.py` | Render `bird_bath` if missing/stale, then open the live-looper deck |
| `python3 main.py --track skeleton --render --stems` | Render `output/skeleton/master.ogg` + 6 OGG stems and print 48-bar table |
| `python3 main.py --track skeleton --visualize` | Open `960x720` retro 3D dancing Skeleton & bonfire live visualizer |
| `python3 main.py --track skeleton --export-video` | Export `1280x960` 30 FPS H.264/AAC MP4 to `output/skeleton/skeleton.mp4` |
| `python3 main.py --track skeleton --play` | Launch the Pygame live-looper deck for `skeleton` |
| `python3 main.py --track bird_bath --render` | Render `output/bird_bath/master.ogg` + map and print section & knob table |
| `python3 main.py --track bird_bath --visualize` | Open `960x720` retro 3D Bird Bath live preview synced to audio |
| `python3 main.py --track bird_bath --export-video` | Export `1280x960` 30 FPS H.264/AAC MP4 to `output/bird_bath/bird_bath.mp4` |
| `python3 main.py --track evening_bike_ride --stems` | Render master + stems (including `stem_bass.ogg`) to `output/evening_bike_ride/` |
| `python3 main.py --track evening_bike_ride --visualize` | Open `960x720` low-poly 3D Evening Bike Ride live visualizer synced to audio |
| `python3 main.py --track evening_bike_ride --export-video` | Export `1280x960` 30 FPS H.264/AAC MP4 to `output/evening_bike_ride/evening_bike_ride.mp4` |
| `python3 main.py --track evening_bike_ride --play` | Launch the Pygame live-looper deck for `evening_bike_ride` |
| `python3 main.py --track sunset --render` | Render `output/sunset/master.ogg` + map and print bar table |
| `python3 main.py --track sunset --stems` | Render master + individual `output/sunset/stem_*.ogg` files |
| `python3 main.py --convert-wavs` | Convert any legacy `.wav` files under `output/*/` to `.ogg` and remove redundant `.wav`s |

Combine flags freely (e.g., `--render --export-video` or `--render --visualize`).

## Controls

### Live-Looper Deck (`--play` / default)
| Control | Action |
|---|---|
| `Space` | Play / pause |
| `Left` / `Right` | Jump -4 / +4 timeline units |
| `Down` / `Up` | Jump -16 / +16 timeline units |
| Click / drag timeline | Scrub playback directly to any section/timestamp |
| `R` | Re-render and hot-reload the active track |
| `Esc` / `Q` | Quit |

### Retro 3D Visualizer (`--visualize`)
- Native `320x240` flat-shaded 3D software renderer (vertex snapping, directional sun, distance fog, swaying trees/grass, water ripples, 6 independent songbirds with group scatter events, 90-frame reverse-time glitch rewinds with RGB split & scanlines, and 8s `4x3` pixelation intro/outro).
- Controls: `Space` (play/pause), `Left` / `Right` (seek ±5 s), `Esc` / `Q` (quit).

## Project Layout

- `config.py` – shared sample rate (`44100`), note/scale helpers, and per-track `.ogg` output paths.
- `audio_io.py` – shared Ogg Vorbis (`-q:a 6`) encoder/decoder and `--convert-wavs` migration utility via `ffmpeg`.
- `synth.py` – shared DSP utilities (filters, sweeps, bit-crusher, ping-pong delay, chorus/phaser, Schroeder stereo reverb swell, drive ramp, sidechain envelope, pitch/time resampler) and procedural instruments.
- `player.py` – reusable `1000x500` Pygame live-looper deck loading `.ogg` audio cleanly at 44.1 kHz stereo.
- `visualizer_bird_bath.py` – early-2000s `320x240` 3D Bird Bath renderer, bird AI, live preview, and `ffmpeg` MP4 exporter.
- `visualizer_evening_bike_ride.py` – `480x360` low-poly 3D twilight cycling narrative renderer (articulated cyclist, bass-driven pedaling, T-intersection right turn, lane-changing passing car, glowing corner store water break, `ffmpeg` MP4 exporter).
- `visualizer_skeleton.py` – `320x240` retro low-poly 3D moonlit bonfire & articulated dancing skeleton visualizer (5 cycling routines, dual-rate `1x`/`2x` reactivity reading `master.ogg` + `stem_reese_bass.ogg`, flickering point-light, rising smoke/embers, `ffmpeg` MP4 exporter).
- `main.py` – multi-track CLI entrypoint (`--track`, `--render`, `--stems`, `--play`, `--visualize`, `--export-video`, `--convert-wavs`).
- `tracks/__init__.py` – track registry (`sunset`, `bird_bath`, `evening_bike_ride`, `skeleton`).
- `tracks/skeleton/` – `config.py` (140 BPM, 48 bars / ~82.3s, C# Phrygian), `patterns.py`, `song.py` (3×16-bar aggressive phonk track with sustained Reese bass micro-cutouts, 16-bar dropout, call-and-response melodies, and pitched/compressed chorus hook).
- `tracks/bird_bath/` – `config.py` (exact decelerating Risset phase calculus), `song.py` (6-section 3:30 composition).
- `tracks/evening_bike_ride/` – `config.py` (96 BPM, 58% swing, `CHORD_STYLE`), `patterns.py`, `song.py` (96-bar 4:00 track + `stem_bass.ogg`).
- `tracks/sunset/` – `config.py`, `patterns.py`, `song.py` (original 160-bar phonk track).
- `tracks/motifs/` – reusable archived motifs (`upbeat_chiptune_lead.py`, `agro_phonk_v1_melody.py`).
- `AGENTS.md` – mandatory agent guardrails and anti-drift skill synchronization rules.
- `skills/music-gen-studio/` & `skills/music-gen-studio.zip` – portable Custom Skill package (`SKILL.md` + `references/*.md`) kept permanently synchronized with `synth.py`, `main.py`, `tracks/`, and visualizers.
- `LICENSE`, `LICENSE-MUSIC.md`, `tracks/LICENSE` – split licensing (`GPL-3.0-or-later` for software & skill; `CC-BY-SA-4.0` for compositions, motifs, and rendered media).

## Agent Governance & Custom Skill

- Read [`AGENTS.md`](AGENTS.md) before making architectural changes; it enforces `.ogg` storage, integer sample alignment, multi-track isolation, split SPDX headers, and mandatory skill updates.
- [`skills/music-gen-studio/`](skills/music-gen-studio/SKILL.md) documents every live DSP voice/effect, CLI flag, track, motif, and visualizer. Upload [`skills/music-gen-studio.zip`](skills/music-gen-studio.zip) directly to Gemini Chat (`More -> Customize -> Skills`) to keep chat-side track/prompt design synchronized with the repo.

## Licensing

This repository uses **split licensing**:

| Scope | License | Details |
|---|---|---|
| **Software Engine & Skill** (`main.py`, `synth.py`, `audio_io.py`, `config.py`, `player.py`, `visualizer_*.py`, `tracks/__init__.py`, `tests/`, `skills/music-gen-studio/`) | **GPL-3.0-or-later** | See [`LICENSE`](LICENSE). Every engine `.py` file carries `# SPDX-License-Identifier: GPL-3.0-or-later`. |
| **Music, Motifs & Rendered Media** (`tracks/<track_name>/`, `tracks/motifs/`, and exported `output/*/*.ogg` & `output/*/*.mp4`) | **CC BY-SA 4.0** | See [`LICENSE-MUSIC.md`](LICENSE-MUSIC.md) and [`tracks/LICENSE`](tracks/LICENSE). Every composition/motif `.py` file carries `# SPDX-License-Identifier: CC-BY-SA-4.0`. Attribution: `Music by Dustin Massop`. |

## Tests

```bash
pytest tests
```
