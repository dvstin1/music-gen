# music-gen

Procedural 160-bar (~4:55 @ 130 BPM, F natural minor) melodic drift / Brazilian phonk generator
with a Pygame live-looper playback deck.

## Install

```bash
pip install -r requirements.txt   # numpy, scipy, pygame
```

`synth.py` uses `scipy.signal` for filters and falls back to a pure-NumPy implementation if SciPy is missing.

## CLI

| Command | Effect |
|---|---|
| `python main.py` | Render if `output/master.wav` is missing/stale, then open the deck |
| `python main.py --render` | Render `output/master.wav` + `output/arrangement_map.json`, print bar/timestamp table |
| `python main.py --stems` | Same as `--render`, plus `output/stem_<track>.wav` for each of the 5 tracks |
| `python main.py --play` | Open the deck without rendering |
| `python arrange.py [--stems]` | Render directly |

Add `--render --play` to render and then play.

## Deck keyboard / mouse

| Key | Action |
|---|---|
| `Space` | Play / pause |
| `Left` / `Right` | Jump -4 / +4 bars |
| `Down` / `Up` | Jump -16 / +16 bars |
| `R` | Re-render and reload audio |
| `Esc` / `Q` | Quit |
| Click timeline | Jump to that bar/timestamp |

## Layout

- `config.py` – constants, exact integer sample grid (`SAMPLES_PER_BEAT`, `SAMPLES_PER_BAR`), note/scale helpers.
- `synth.py` – buffers, ADSR, filters, ping-pong delay, soft clip, instruments.
- `patterns.py` – 1–4 bar stereo loop generators (exact `SAMPLES_PER_BAR * bars` length, 16th-note grid).
- `arrange.py` – `SECTIONS`, `ARRANGEMENT_GRID`, automation, sidechain, master bus, WAV/JSON export.
- `player.py` – Pygame deck. `main.py` – CLI.

## Customizing

- **Patterns:** edit the event lists in `patterns.py` (tuples of bar, 16th step, note, length, velocity). Steps use `step_to_sample`, so placement stays integer-exact.
- **Arrangement:** edit `ARRANGEMENT_GRID` in `arrange.py`. Each `TrackBlock(start_bar, end_bar, clip, gain_start, gain_end, lp_sweep, delay_mix)` uses 1-based inclusive bars; gaps are silent (muted). Register new clips in `_build_clip_library`.
- **Sections:** edit `SECTIONS` (names/bar ranges shown in the deck and map).
- **Sidechain / master:** `compute_sidechain_envelope` (50% duck, 130 ms) and `apply_master_bus` (-1 dBFS peak).
- Tests: `pytest tests`.
