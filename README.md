# music-gen

Modular multi-track Python procedural music generator with a shared DSP synthesizer
and reusable Pygame live-looper playback deck.

## Tracks

1. **`risset_glitch`** *(default, 3:30 / 210 s, F Natural Minor)* — Deep perpetual-deceleration
   **Risset rhythm** (`116 -> 58 BPM` downward exponential curve across 4 octave-spaced layers
   `0.5x`, `1x`, `2x`, `4x` with an inverted constant-energy raised-cosine spectral window),
   dry bit-crushed 8-bit drums & LFSR glitch stutters, warm `F1 -> Db1 -> Bb0 -> C1` sub bass,
   call-and-response wistful lead & muted bell secondary melody, warm `Fm7/Dbmaj7/Bbm7/Csus4` pad,
   and live-looper knob-turn automations (HPF sweep, stereo reverb swell, warm drive ramp, LPF sweeps).
2. **`sunset`** *(4:55 / 160 bars @ 130 BPM, F natural minor)* — Melodic drift /
   Brazilian phonk instrumental with tamborzão percussion, split-band grungy 808s,
   TR-808 cowbell hooks, atmospheric breakdown arp, and kick sidechain ducking.

## Install

```bash
pip install -r requirements.txt   # numpy, scipy, pygame
```

`synth.py` uses `scipy.signal` for Butterworth/biquad filters and automatically falls
back to an exact vectorized NumPy frequency-domain implementation if SciPy is not installed.

## CLI

Outputs are routed cleanly to `output/<track_name>/` (`master.wav`, `arrangement_map.json`,
and optional `stem_*.wav`).

| Command | Effect |
|---|---|
| `python3 main.py` | Render `risset_glitch` if missing/stale, then open the Pygame deck |
| `python3 main.py --track risset_glitch --render` | Render `output/risset_glitch/master.wav` + map and print section table |
| `python3 main.py --track sunset --render` | Render `output/sunset/master.wav` + map and print bar table |
| `python3 main.py --track sunset --stems` | Render master + individual `output/sunset/stem_*.wav` files |
| `python3 main.py --track risset_glitch --play` | Launch the Pygame deck directly for `risset_glitch` |

Combine `--render --play` (or `--stems --play`) to render and immediately launch the deck.

## Deck Keyboard & Mouse Controls

| Control | Action |
|---|---|
| `Space` | Play / pause |
| `Left` / `Right` | Jump -4 / +4 timeline units (bars on `sunset`, seconds on `risset_glitch`) |
| `Down` / `Up` | Jump -16 / +16 timeline units |
| Click / drag timeline | Scrub playback directly to any section/timestamp |
| `R` | Re-render and hot-reload the active track |
| `Esc` / `Q` | Quit |

## Project Layout

- `config.py` – shared sample rate (`44100`), note/scale helpers, and per-track output paths.
- `synth.py` – shared DSP utilities (buffers, ADSR, filters, sweeps, bit-crusher, stereo ping-pong delay, stereo chorus/phaser, soft-clip) and instruments for all tracks.
- `player.py` – reusable `1000x500` Pygame live-looper deck (supports 5- or 6-track matrices, live BPM/cycle/bar readouts, real-time stereo meters, and clickable timelines).
- `main.py` – multi-track CLI entrypoint (`--track`, `--render`, `--stems`, `--play`).
- `tracks/__init__.py` – track registry (`sunset`, `risset_glitch`).
- `tracks/sunset/` – `config.py`, `patterns.py`, `song.py` (original 160-bar phonk track).
- `tracks/risset_glitch/` – `config.py` (exact decelerating Risset phase calculus), `song.py` (6-section 3:30 composition).
- `tracks/motifs/` – reusable archived motifs (including `upbeat_chiptune_lead.py` from the original D Dorian chiptune melody).

## Customizing or Adding a Track

- **Edit `risset_glitch`:** tweak `SECTIONS`, `SECTION_TRACK_PLAN`, `CHORD_PROGRESSION`, or melodic phrases in `tracks/risset_glitch/song.py`, or Risset parameters (`BASE_BPM`, `CYCLE_BEATS`) in `tracks/risset_glitch/config.py`.
- **Edit `sunset`:** tweak loops in `tracks/sunset/patterns.py` or `SECTIONS`/`ARRANGEMENT_GRID` in `tracks/sunset/song.py`.
- **Add a new track:** create `tracks/<name>/song.py` exposing `render_track(output_dir, export_stems, quiet)` and register it in `tracks/__init__.py`.
- **Tests:** `pytest tests`
