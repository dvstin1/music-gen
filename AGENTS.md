# AGENTS.md — Repository Rules & Skill Governance

Mandatory operating instructions for every AI agent (`agy`, local coding agents, or subagents)
working in `~/git/music-gen`.

---

## 1. Read Before Editing

Before modifying architecture, adding DSP voices/effects, creating tracks, or changing CLI/visualizer
behavior, **always read**:
1. This file (`AGENTS.md`).
2. `skills/music-gen-studio/SKILL.md` (and relevant files in `skills/music-gen-studio/references/`).

---

## 2. Architectural Guardrails

1. **Ogg Vorbis Audio Standard (`.ogg` Only):**
   - Never add new `.wav` writers or hardcode `.wav` paths.
   - Use `audio_io.write_ogg()` (`libvorbis`, `-q:a 6`, `44100 Hz` stereo) for all masters and stems,
     and `audio_io.load_audio_stereo_int16()` / `load_audio_stereo_and_mono()` for all audio readers.
   - Always include `"audio_file": "master.ogg"` in every generated `arrangement_map.json`.
   - Use `config.track_master_ogg()`, `config.track_stem_ogg()`, and `config.track_map_path()`.
2. **Sample-Accurate Integer Timing:**
   - Keep `SAMPLE_RATE = 44100` (`config.py`).
   - Grid-based tracks must use exact integer `SAMPLES_PER_BEAT` / `SAMPLES_PER_BAR` and integer
     sample indices (`step_to_sample`, `bar_to_sample`) with zero floating-point drift.
   - Continuous tempo-curve tracks (such as Risset rhythms) must use an exact analytical phase
     integral and inverse (`phase_at` / `time_for_phase`).
3. **Stem Compatibility & Multi-Rate (`1x`/`2x`) Audio-Reactive Visualizers:**
   - Preserve any stem naming expected by visualizers (e.g., `evening_bike_ride` must continue
     exporting combined `output/evening_bike_ride/stem_bass.ogg`, and `skeleton` exports
     `output/skeleton/stem_reese_bass.ogg` under `--stems`).
   - Prefer **multi-rate (`1x`/`2x`) audio-reactive motion** in visualizers: bind heavy structural
     body motion and primary lighting/flame scale to `1x` beat phase + bass-stem RMS, and bind
     rapid secondary accents (head nods, hand snaps, inner flicker, sparks/smoke spawns) to `2x`
     double-time phase + high-band transient flux.
   - Visualizers must support headless export (`SDL_VIDEODRIVER=dummy`, `SDL_AUDIODRIVER=dummy`)
     and mux directly against `master.ogg` via `ffmpeg`.
4. **Multi-Track Isolation, Motif Preservation & Audio-Preserving Stem Edits:**
   - Never overwrite or break existing tracks (`sunset`, `bird_bath`, `evening_bike_ride`,
     `skeleton`) unless the user explicitly asks to edit that specific track.
   - Put new tracks in their own package `tracks/<new_track>/`, register them in
     `tracks/__init__.py`, and add layer colors in `player.py` (`TRACK_COLORS`).
   - **Audio-Preserving Stem Edit Rule:** When upgrading or replacing melodies/layers in an
     existing track, first archive the original patterns under `tracks/motifs/` (with
     `# SPDX-License-Identifier: CC-BY-SA-4.0`), and keep all unaffected stems (drums, bass,
     cutouts, chorus hooks, sidechain ducking, and master bus) 100% untouched.
5. **Split Licensing, SPDX Headers & Verification:**
   - This repository uses **split licensing**:
     - **Software Engine, DSP, CLI, Player, Visualizers, Tests, Track Registry & Skill**
       (`main.py`, `synth.py`, `audio_io.py`, `config.py`, `player.py`, `visualizer_*.py`,
       `tracks/__init__.py`, `tests/*.py`, `skills/music-gen-studio/`): **GPL-3.0-or-later**
       (root `LICENSE`). Every new/edited Python file in this scope must start (directly below
       any `#!/usr/bin/env python3` shebang) with:
       ```python
       # SPDX-License-Identifier: GPL-3.0-or-later
       # Copyright 2026 Dustin Massop
       ```
     - **Musical Compositions, Motifs & Rendered Audio/Video Outputs**
       (`tracks/<track_name>/*.py`, `tracks/motifs/*.py`, `output/*/*.ogg`, `output/*/*.mp4`):
       **CC-BY-SA-4.0** (`tracks/LICENSE` and `LICENSE-MUSIC.md`, attribution: `Music by Dustin Massop`).
       Every new/edited Python file in this scope must start with:
       ```python
       # SPDX-License-Identifier: CC-BY-SA-4.0
       # Copyright 2026 Dustin Massop
       ```
   - Never change the copyright year on existing files when editing them.
   - Keep `synth.py` working both with and without SciPy (preserve NumPy fallbacks).
   - Run `pytest -v tests` and `pylint` before reporting completion, and commit changes cleanly.

### Audio & Visualizer Engineering Invariants (New Work Only)

- **Never retroactively alter existing tracks** unless explicitly asked to edit that track.
- **Dry First, Effects Last (Default):** Render continuous dry buffers before applying time-based or stateful FX (`effect_dotted_delay`, `stereo_reverb_swell`, legato pitch glides). Do not slice/splice post-FX buffers mid-phrase unless a deliberate glitch/stutter/chop effect is requested.
- **Loop Phase Alignment:** When a layer enters mid-section (e.g., Bar 3), offset its loop index to stay locked to the master chord progression (`enter_sample % loop_len` or leading silence) so harmonies do not drift out of phase.
- **Visualizer Geometry:** Seat ground-anchored props slightly below terrain height (`y_ground - epsilon`), weld connected extruded segments with shared vertex rings, and offset layered planes (lava islands, water reflections) to avoid z-fighting and light leaks.

---

## 3. Mandatory Skill Sync Rule (Anti-Drift)

`skills/music-gen-studio/` and its uploadable archive `skills/music-gen-studio.zip` are the single
source of truth shared between local coding agents and Gemini Chat (`More -> Customize -> Skills`).

Whenever a task **adds, renames, or modifies** any of the following:
1. Any public function, synthesis voice, or DSP effect in `synth.py` or `audio_io.py`,
2. Any CLI flag or visualizer mapping in `main.py`,
3. Any track under `tracks/` or motif under `tracks/motifs/`, or
4. Any visualizer (`visualizer_*.py`), playback deck (`player.py`), or video export pipeline,

the agent **MUST**, as part of the **same task before reporting completion**:
1. Update `skills/music-gen-studio/SKILL.md` and/or the relevant files in
   `skills/music-gen-studio/references/` (`dsp_and_effects.md`, `tracks_cli_visualizers.md`) so
   signatures, CLI flags, track specs, and invariants match the live codebase 100%.
2. Rebuild `skills/music-gen-studio.zip` from `skills/music-gen-studio/`:
   ```bash
   python3 -c "import pathlib, zipfile; root = pathlib.Path('skills/music-gen-studio'); zf = zipfile.ZipFile('skills/music-gen-studio.zip', 'w', zipfile.ZIP_DEFLATED); [zf.write(p, p.relative_to(root.parent)) for p in sorted(root.rglob('*')) if p.is_file()]; zf.close()"
   ```
3. Verify the archive is valid and in sync before committing.
