---
name: music-gen-studio
description: >-
  Architectural playbook, DSP catalog, track registry, CLI, and visualizer reference for the
  ~/git/music-gen procedural music generator. Use this skill when designing new procedural tracks,
  writing implementation prompts for agy, adding or modifying DSP instruments and effects in
  synth.py, building or refining Pygame 3D visualizers and ffmpeg MP4 exporters, or debugging
  audio I/O, timing, and playback in ~/git/music-gen.
---

# Music-Gen Studio Skill

Procedural multi-track Python music studio (`~/git/music-gen`) built on NumPy (with optional
SciPy acceleration), Pygame, and `ffmpeg`.

## References (Progressive Disclosure)

Load these detailed references as needed before authoring code or prompts:
- [DSP Voices, Effects & Audio I/O](./references/dsp_and_effects.md) — Exact signatures and
  behavior for every public function in `synth.py`, `groovebox.py`, and `audio_io.py`.
- [Tracks, CLI, Motifs & 3D Visualizers](./references/tracks_cli_visualizers.md) — Exact CLI
  flags in `main.py`, every registered track (`sunset`, `sunset_remastered`, `bird_bath`,
  `evening_bike_ride`, `skeleton`, `skeleton_extended`, `sunlit_cruise`, `baile_phonk`,
  `baile_phonk_slow`, `baile_phonk_extended`, `crimson_horizon`, `submerged_signal`,
  `abyssal_pulse`, `hearthvale_village`, `hearthvale_ashes`, `when_the_ssh_drops`, `when_the_ssh_drops_vocal`, `carioca_bounce`,
  `carioca_bounce_slowed`, `carioca_bounce_ultra_slowed`, `carioca_bounce_extended`, `fractured_revelation`, `trackside_farewell`, `cold_dominion`, `forest_sprint`, `keygen_horizon`, `obsidian_dune`, `boreal_night_watch`, `thunder_surge`, `thunder_surge_slowed`, `thunder_surge_ultra_slowed`, `pacific_meadow`, `canopy_glitch`, `meridian_odyssey`, `voronoi_prism`, `smelting_atrium`, `serra_breaker`, `hornstrandir_drift`), archived motifs, `player.py` deck controls, and all 3D/pixel-art visualizers/MP4 exporters.

---

## Core Architecture & Invariants

### 1. Sample-Accurate Timing (`SAMPLE_RATE = 44100`)
- Global sample rate is `SAMPLE_RATE = 44100` (`config.py`).
- **Grid-based tracks** (`sunset`, `sunset_remastered`, `evening_bike_ride`, `skeleton`, `skeleton_extended`, `sunlit_cruise`, `baile_phonk`, `baile_phonk_slow`, `baile_phonk_extended`, `crimson_horizon`, `submerged_signal`, `abyssal_pulse`, `hearthvale_village`, `hearthvale_ashes`, `when_the_ssh_drops`, `when_the_ssh_drops_vocal`, `carioca_bounce`, `carioca_bounce_slowed`, `carioca_bounce_ultra_slowed`, `carioca_bounce_extended`, `fractured_revelation`, `trackside_farewell`, `cold_dominion`, `forest_sprint`, `keygen_horizon`, `obsidian_dune`, `boreal_night_watch`, `thunder_surge`, `thunder_surge_slowed`, `thunder_surge_ultra_slowed`, `pacific_meadow`, `canopy_glitch`, `voronoi_prism`, `smelting_atrium`, `serra_breaker`, `hornstrandir_drift`) compute exact integer
  `SAMPLES_PER_BEAT` and `SAMPLES_PER_BAR`, and convert step/bar offsets with integer math
  (`step_to_sample`, `bar_to_sample`) so loops never accumulate floating-point drift.
  - `sunset` / `sunset_remastered` (130 BPM): `SAMPLES_PER_BEAT = 20353`, `SAMPLES_PER_BAR = 81412`, 160 bars (`295.37s`).
  - `evening_bike_ride` (96 BPM, 58% swing): `SAMPLES_PER_BAR = 110250`, 96 bars (`240.00s`).
  - `skeleton` (140 BPM): `SAMPLES_PER_BEAT = 18900`, `SAMPLES_PER_BAR = 75600`, 48 bars (`82.29s`).
  - `skeleton_extended` (140 BPM): `SAMPLES_PER_BEAT = 18900`, `SAMPLES_PER_BAR = 75600`, 192 bars (`329.14s` / `05:29`).
  - `sunlit_cruise` (112 BPM): `SAMPLES_PER_BEAT = 23625`, `SAMPLES_PER_BAR = 94500`, 152 bars (`325.71s`).
  - `baile_phonk` (136 BPM): `SAMPLES_PER_BEAT = 19455`, `SAMPLES_PER_BAR = 77820`, 48 bars (`84.70s`).
  - `baile_phonk_slow` (96 BPM): `SAMPLES_PER_BEAT = 27562`, `SAMPLES_PER_BAR = 110250`, 45 bars (`112.50s`).
  - `baile_phonk_extended` (136 BPM): `SAMPLES_PER_BEAT = 19455`, `SAMPLES_PER_BAR = 77820`, 156 bars (`275.28s` / `04:35`).
  - `crimson_horizon` (128 BPM): `SAMPLES_PER_BEAT = 20671`, `SAMPLES_PER_BAR = 82684`, 128 bars (`239.99s` / `04:00`).
  - `submerged_signal` (174 BPM): `SAMPLES_PER_BEAT = 15206`, `SAMPLES_PER_BAR = 60824`, 174 bars (`239.99s` / `04:00`).
  - `abyssal_pulse` (140 BPM): `SAMPLES_PER_BEAT = 18900`, `SAMPLES_PER_BAR = 75600`, 128 bars (`219.43s` / `03:39`).
  - `hearthvale_village` (108 BPM): `SAMPLES_PER_BEAT = 24500`, `SAMPLES_PER_BAR = 98000`, 55 bars (`122.22s` / `02:02`).
  - `hearthvale_ashes` (74 BPM): `SAMPLES_PER_BEAT = 35756`, `SAMPLES_PER_BAR = 143024`, 38 bars (`123.24s` / `02:03`).
  - `when_the_ssh_drops` / `when_the_ssh_drops_vocal` (172 BPM): `SAMPLES_PER_BEAT = 15383`, `SAMPLES_PER_BAR = 61532`, 152 bars (`212.08s` / `03:32`).
  - `carioca_bounce` (132 BPM): `SAMPLES_PER_BEAT = 20045`, `SAMPLES_PER_BAR = 80180`, 48 bars (`87.27s` / `01:27`).
  - `carioca_bounce_slowed` (`0.85x` varispeed, `~112.2 BPM`, `-2.81 st`): 48 bars (`102.67s` / `01:43`).
  - `carioca_bounce_ultra_slowed` (`0.72x` varispeed + `4.8s` reverb tail, `~95.0 BPM`, `-5.69 st`): 48 bars (`126.01s` / `02:06`).
  - `carioca_bounce_extended` (132 BPM): `SAMPLES_PER_BEAT = 20045`, `SAMPLES_PER_BAR = 80180`, 144 bars (`261.81s` / `04:22`).
  - `fractured_revelation` (92 BPM): `SAMPLES_PER_BEAT = 28761`, `SAMPLES_PER_BAR = 115044`, 46 bars (`120.00s` / `02:00`).
  - `trackside_farewell` (108 BPM): `SAMPLES_PER_BEAT = 24500`, `SAMPLES_PER_BAR = 98000`, 81 bars (`180.00s` / `03:00` exact).
  - `cold_dominion` (138 BPM): `SAMPLES_PER_BEAT = 19173`, `SAMPLES_PER_BAR = 76692`, 156 bars (`271.29s` / `04:31`).
  - `forest_sprint` (148 BPM): `SAMPLES_PER_BEAT = 17878`, `SAMPLES_PER_BAR = 71512`, 76 bars (`123.24s` / `02:03`).
  - `keygen_horizon` (152 BPM): `SAMPLES_PER_BEAT = 17407`, `SAMPLES_PER_BAR = 69628`, 68 bars (`107.36s` / `01:47`).
  - `obsidian_dune` (116 BPM): `SAMPLES_PER_BEAT = 22810`, `SAMPLES_PER_BAR = 91240`, 112 bars (`231.72s` / `03:51`).
  - `boreal_night_watch` (82 BPM, 58% swing): `SAMPLES_PER_BEAT = 32268`, `SAMPLES_PER_BAR = 129072`, 92 bars (`269.27s` / `04:29`).
  - `thunder_surge` (144 BPM): `SAMPLES_PER_BEAT = 18375`, `SAMPLES_PER_BAR = 73500`, 52 bars (`86.67s` / `01:27`).
  - `thunder_surge_slowed` (`0.85x` varispeed + `1.6s` tail, `~122.4 BPM`, `-2.81 st`): 52 bars (`103.56s` / `01:43`).
  - `thunder_surge_ultra_slowed` (`0.72x` varispeed + `3.8s` reverb tail, `~103.7 BPM`, `-5.69 st`): 52 bars (`124.17s` / `02:04`).
  - `pacific_meadow` (112 BPM, 56% swing): `SAMPLES_PER_BEAT = 23625`, `SAMPLES_PER_BAR = 94500`, 96 bars (`205.71s` / `03:25`).
  - `canopy_glitch` (140 BPM): `SAMPLES_PER_BEAT = 18900`, `SAMPLES_PER_BAR = 75600`, 120 bars (`205.71s` / `03:26`).
  - `meridian_odyssey` (multi-tempo 8-act `116 -> 116 -> 128 -> 104 -> 140 -> 172 -> 112 -> 116 BPM` via `TempoBridgeRamp`): 282 bars (`540.00s` / `09:00` exact, `TOTAL_SAMPLES = 23,814,000`).
  - `voronoi_prism` (152 BPM): `SAMPLES_PER_BEAT = 17407`, `SAMPLES_PER_BAR = 69628`, 114 bars (`179.99s` / `03:00`).
  - `smelting_atrium` (124 BPM): `SAMPLES_PER_BEAT = 21338`, `SAMPLES_PER_BAR = 85352`, 155 bars (`299.99s` / `05:00`).
  - `serra_breaker` (136 BPM): `SAMPLES_PER_BEAT = 19455`, `SAMPLES_PER_BAR = 77820`, 78 bars (`137.64s` / `02:17`).
  - `hornstrandir_drift` (140 BPM, half-time 70 BPM): `SAMPLES_PER_BEAT = 18900`, `SAMPLES_PER_BAR = 75600`, 120 bars (`205.71s` / `03:25`).
- **Continuous tempo-curve tracks** (`bird_bath`) use an exact analytical phase integral
  $\phi(t) = \int_0^t \frac{\text{BPM}(\tau)}{60}\,d\tau$ and analytical inverse $t(\phi)$
  (`phase_at`, `time_for_phase`) so Risset octave layers (`0.5x`, `1x`, `2x`, `4x`) and melodic
  triggers stay sample-accurate across cycle wraps.
- All note/clip buffers are `np.float32`; stereo buffers have shape `(N, 2)`.

### 2. Audio Storage & Gain-Staging Standard (`.ogg` Only)
- **Format:** All rendered masters and stems are **Ogg Vorbis** (`libvorbis`, `-q:a 6`,
  `44100 Hz` stereo) written via `audio_io.write_ogg()` and decoded via
  `audio_io.load_audio_stereo_int16()` / `load_audio_stereo_and_mono()`.
- **Output layout:** Every track renders to `output/<track_name>/`:
  - `master.ogg` (`config.track_master_ogg(track_name)`)
  - `arrangement_map.json` (`config.track_map_path(track_name)`, includes `"audio_file": "master.ogg"`)
  - Optional `stem_<track_layer>.ogg` (`config.track_stem_ogg(track_name, layer)`)
  - Optional `<track_name>.mp4` (`1280x960` @ `30 FPS`, H.264 `yuv420p` + AAC `320k`)
- **Headroom & Saturation Rules:**
  - Keep sub-bass `< 120 Hz` strictly mono and clean; apply saturation/stereo width above `115–135 Hz`.
  - Normalize master mixes to `-1.0 dBFS` (or `-0.6 dBFS` for aggressive phonk) after master
    `soft_clip()` glue or sub-driven `bus_soft_clip(sub_bass, mids_and_highs, sub_gain=1.2, mid_gain=0.4, drive=...)`.
  - Prevent clipping on individual stems (`soft_clip(..., drive=1.1) * 0.95` if peak > `0.98`).
  - `synth.py` runs seamlessly with or without SciPy (falls back to vectorized NumPy FFT filters).

### 3. Multi-Track Isolation, Audio-Preserving Stem Edits & Split Licensing
- **Never overwrite or mutate existing tracks** (`sunset`, `sunset_remastered`, `bird_bath`,
  `evening_bike_ride`, `skeleton`, `skeleton_extended`, `sunlit_cruise`, `baile_phonk`,
  `baile_phonk_slow`, `baile_phonk_extended`, `crimson_horizon`, `submerged_signal`, `abyssal_pulse`,
  `hearthvale_village`, `hearthvale_ashes`, `when_the_ssh_drops`, `when_the_ssh_drops_vocal`, `carioca_bounce`, `carioca_bounce_slowed`,
  `carioca_bounce_ultra_slowed`, `carioca_bounce_extended`, `fractured_revelation`, `trackside_farewell`, `cold_dominion`, `forest_sprint`, `keygen_horizon`, `obsidian_dune`, `boreal_night_watch`, `thunder_surge`, `thunder_surge_slowed`, `thunder_surge_ultra_slowed`, `pacific_meadow`, `canopy_glitch`, `meridian_odyssey`, `voronoi_prism`, `smelting_atrium`, `serra_breaker`, `hornstrandir_drift`) unless the user explicitly names that track to edit.
- Every new track gets its own package under `tracks/<new_track>/` (`__init__.py`, `config.py`,
  `patterns.py`, `song.py`) and is registered in `tracks/__init__.py` (`TRACKS` dict).
- Add distinct track colors for the new track's layer names in `player.py` (`TRACK_COLORS`).
- **Audio-Preserving Stem Edit Rule:** Before replacing melodies/patterns in an existing track,
  archive the original patterns under `tracks/motifs/` (following `upbeat_chiptune_lead.py` and
  `agro_phonk_v1_melody.py`), and keep unaffected rhythm, bass, cutouts, chorus hooks, sidechain
  ducking, and master bus settings 100% unchanged.
- **Split Licensing & Mandatory SPDX Headers:**
  - Engine, DSP, audio I/O, CLI, player, visualizers, track registry (`tracks/__init__.py`),
    tests, and this skill are licensed under **GPL-3.0-or-later** (`LICENSE`): add
    `# SPDX-License-Identifier: GPL-3.0-or-later` and `# Copyright 2026 Dustin Massop` at the top
    of every new engine `.py` file (directly below any shebang).
  - Musical compositions (`tracks/<track_name>/*.py`), archived motifs (`tracks/motifs/*.py`),
    and rendered `.ogg`/`.mp4` media are licensed under **CC-BY-SA-4.0** (`tracks/LICENSE` /
    `LICENSE-MUSIC.md`, attribution `Music by Dustin Massop`): add
    `# SPDX-License-Identifier: CC-BY-SA-4.0` and `# Copyright 2026 Dustin Massop` at the top
    of every new track or motif `.py` file.

### Musical Craft Defaults (Override When Genre/Prompt Calls For It)

- **Scale & Tension:** For melodic electronic sections, default to keeping leads and counter-melodies inside the declared key/mode, watching for accidental minor-2nd rubs in the same register (including the lower octave of octave-doubled leads) and checking how delay/reverb tails carry into the next chord. Chromatic passing tones, modal lifts, and dissonant intervals are fine when intentional (e.g., dark phonk, metal, horror/boss cues).
- **Boundary-Safe Drum Swaps:** When swapping drum voices mid-track, generally match their tone/LPF cutoff and avoid leaving late pickup/ghost hits (e.g., step 15) exposed to boundary fades.
- **Existing Track Safety:** Do not impose diatonic or smoothing constraints onto existing tracks during unrelated edits or refactors.

---

## Workflow Protocol: Writing Prompts for `agy` & Scoping Changes

When designing a new track, DSP upgrade, or visualizer—or drafting an implementation prompt for
`agy`—explicitly scope changes across the repo's exact boundaries:

1. **DSP & Groovebox Layer (`synth.py`, `groovebox.py`):**
   - Reuse existing voices/effects from [dsp_and_effects.md](./references/dsp_and_effects.md)
     where they fit, and leverage `groovebox.py` primitives (`StepEvent`, `render_step_sequence`,
     `humanize_grid`, `render_choke_group`, `VelocityRoundRobinVoice`, `euclidean_pattern`,
     `eval_step_condition`, `PatternMutator`, `sync_lfo`, `render_note_repeat`,
     `CallResponseSequencer`, `LockState`, `morph_states`, `apply_state_morph`, `HarmonyTrack`,
     `ArticulationVoice`, `DoubleKickEngine`, `OddMeterSequencer`, `GlideBassSequencer`,
     `carioca_groove_pocket`, `chop_gate_pattern`, `PercussionBreakBuilder`, `ChopBassSequencer`,
     `EnvelopeMorphMacro`, `ChipArpSequencer`, `ChipNoteEvent`, `ChiptuneCounterpointEngine`,
     `TrackerStepEvent`, `TrackerEffectSequencer`, `KeygenBreakLoopSlicer`, `IDMPolyEvent`,
     `IDMPolyrhythmEngine`, `GranularMicroDelay`, `ChainSlot`, `PatternChainSequencer`,
     `PumpTarget`, `SidechainPumpMatrix`, `AccentFlangerDriveMacro`, `ProbabilityFillGrid`,
     `TempoBridgeRamp`, `CrossfadeStemBus`, `VoronoiStepTiming`, `voronoi_time_warp`, `VoronoiWarpSequencer`, `CloseGuitarEvent`, `CloseGuitarInterludeHelper`, `ArticulationRampStep`, `GateArticulationRampSequencer`, `FlutterWindEvent`, `ConsonantFlutterWindGenerator`)
     plus `transient_shaper`, `parallel_drum_glue`, `slice_and_reverse`, `effect_reverse_swell`,
     `multiband_split`, `stereo_width_sculpt`, `synth_metal_guitar`, `amp_cab_sim`,
     `acoustic_drum_kit_mix`, `process_metal_vocals`, `synth_baile_vocal_chop`, `dj_varispeed_render`,
     `synth_cuica_perc`, `trance_gate_chopper`, `morphing_synth_voice`, `formant_filter_morph`,
     `FormantGrainMutator`, `voice_mutation_filter`,
     `synth_pulse_duty_lead`, `synth_nes_triangle_bass`, `synth_tracker_orch_hit`,
     `synth_opl_fm_bell`, `synth_fm_bass`, `synth_didgeridoo_drone`, `synth_kalimba_tine`,
     `synth_wood_xylophone`, `synth_upright_piano`, `synth_supersaw_pad`, `synth_cello_legato`,
     `synth_vocal_pad_choir`, `synth_clarinet_chalumeau`, `synth_close_guitar_note`,
     `synth_guitar_finger_slide`, `synth_oboe`, `synth_c7_grand_piano`, and `synth_french_horn` for humanized pockets, tempo-synced wobbles, note-repeat builds,
     call-and-response alternation, multiband stereo sculpting, scene morphs, chord-locked
     harmonies, organic rock/metal guitar, amp/cab, double-kick, acoustic drum-room & odd-meter
     sequencing, and funky Carioca gliding 808s, asymmetric micro-swing, vocal-formant chops,
     cuíca/agogô percussion breaks, and linked DJ turntable varispeed.
   - Keep all DSP deterministic (explicit `np.random.default_rng(seed)` seeds) and pure NumPy
     (with SciPy optional).
2. **Track Package (`tracks/<track_name>/` + `tracks/__init__.py` + `player.py`):**
   - Define BPM, total bars/duration, key/scale, exact timing math (`config.py`), pattern
     generators (`patterns.py`), declarative arrangement grid, sidechain/bus mixing, OGG master
     + stem export, `arrangement_map.json` with `"audio_file": "master.ogg"`, and CLI summary
     table (`song.py`).
   - Register the new `TrackSpec` in `tracks/__init__.py` and add layer colors in `player.py`.
3. **Visualizer & Video Export (`visualizer_<track_name>.py` / `visualizer_default.py` + `main.py`):**
   - Wire custom track visualizers into `main.py` `VISUALIZER_MODULES` (`sunset_remastered`, `bird_bath`, `evening_bike_ride`, `skeleton`, `skeleton_extended`, `when_the_ssh_drops`, `when_the_ssh_drops_vocal`, `trackside_farewell`, `cold_dominion`, `forest_sprint`, `keygen_horizon`, `obsidian_dune`, `boreal_night_watch`, `thunder_surge`, `thunder_surge_slowed`, `thunder_surge_ultra_slowed`, `pacific_meadow`, `canopy_glitch`, `meridian_odyssey`, `voronoi_prism`, `smelting_atrium`, `serra_breaker`, `hornstrandir_drift`) so `--track <name> --visualize` and
     `--export-video` / `--render-video` use them; any track without a dedicated entry automatically falls back via
     `resolve_visualizer_module()` to `visualizer_default.py` (Harmonic Interference Orbs).
   - Read audio via `audio_io.load_audio_stereo_and_mono()` from `track_master_ogg()` and any
     required/optional stems (e.g., `track_stem_ogg(track_name, "bass")`,
     `track_stem_ogg(track_name, "reese_bass")`, or the metal stems `drums_metal`, `guitar_left`, `guitar_right`, `bass`, `lead_guitar`, `rage_ambience`, and optional `lead_vocals`).
   - **Multi-Rate (`1x`/`2x`) Visualizer Motion Pattern:** Drive heavy structural motion &
     primary lighting from `1x` beat phase + bass-stem RMS, and drive fast secondary accents
     (head nods, wrist snaps, inner flicker, particle spawn rate) from `2x` double-time phase +
     high-band transient flux.
   - Support headless export (`SDL_VIDEODRIVER=dummy`, `SDL_AUDIODRIVER=dummy`) piping `rgb24`
     frames to `ffmpeg` muxed with `master.ogg`.
4. **Tests, Linting & Skill Sync (Mandatory):**
   - Add unit tests to `tests/test_timing.py`, run `pytest -v tests` and `pylint`, and verify
     rendered `.ogg` / `.mp4` outputs with `ffprobe`.
   - Follow `AGENTS.md`: update `skills/music-gen-studio/` and rebuild
     `skills/music-gen-studio.zip` whenever `synth.py`, `main.py`, `tracks/`, `tracks/motifs/`,
     or any visualizer changes.
