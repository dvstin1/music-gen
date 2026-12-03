# Tracks, CLI, Motifs & 3D Visualizers Reference

Exact inventory of `main.py`, `tracks/`, `tracks/motifs/`, `player.py`, and the 3D visualizers.

---

## 1. CLI Flags (`main.py`)

Entrypoint: `python3 main.py [flags]`

| Flag | Values / Default | Behavior |
|---|---|---|
| `--track` | `sunset`, `sunset_remastered`, `bird_bath` *(default)*, `evening_bike_ride`, `skeleton`, `skeleton_extended`, `sunlit_cruise`, `baile_phonk`, `baile_phonk_slow`, `baile_phonk_extended`, `crimson_horizon`, `submerged_signal` | Selects the active track from `tracks/__init__.py` (`DEFAULT_TRACK = "bird_bath"`). |
| `--render` | boolean | Renders `output/<track>/master.ogg` + `arrangement_map.json` and prints the arrangement table. |
| `--stems` | boolean | Implies `--render`; also exports `output/<track>/stem_<layer>.ogg` (plus `stem_bass.ogg` for `evening_bike_ride`). |
| `--play` | boolean | Launches the resizable `1440x860` (`60 FPS`) Pygame Studio Playback Deck (`player.py`) without re-rendering. |
| `--visualize` | boolean | Launches the track's `960x720` live visualizer synced to `master.ogg` (dedicated 3D module or automatic `visualizer_default.py` fallback at `60 FPS`). |
| `--export-video` | boolean | Deterministically renders `1280x960` @ `30 FPS` H.264/AAC MP4 to `output/<track>/<track>.mp4` via `ffmpeg` (dedicated or default visualizer). |
| `--convert-wavs` | boolean | Runs `audio_io.convert_wavs_to_ogg()` to convert any legacy `.wav` files under `output/*/` to `.ogg` and remove redundant `.wav`s. |

- **Auto-render staleness check (`output_is_stale`):** Watches `config.py`, `audio_io.py`, `synth.py`, `groovebox.py`, plus the track's `source_files`; re-renders automatically when `master.ogg` or `arrangement_map.json` is missing or older than sources (unless `--play` alone is passed).
- **Registered visualizers (`VISUALIZER_MODULES` + default fallback):** `bird_bath` → `visualizer_bird_bath`, `evening_bike_ride` → `visualizer_evening_bike_ride`, `skeleton` → `visualizer_skeleton`; all other registered tracks (and any future tracks) resolve automatically via `resolve_visualizer_module()` to `visualizer_default` (`visualizer_default.py`).

---

## 2. Registered Tracks (`tracks/__init__.py`)

### `sunset` — Sunset (Drift / Brazilian Phonk)
- **Timing & Key:** `130 BPM` | `160 bars` | `295.37s` (`04:55`) | `F natural_minor`
- **Layers (5):** `kick_snare`, `perc_hats`, `bass_808`, `cowbell_lead`, `atmosphere_arp`
- **Sections (7):** Intro (1–16), Groove Lock (17–32), Drop 1 (33–64), Melodic Breakdown (65–80), Brazilian Switch-Up (81–112), Climax (113–144), Outro (145–160).
- **Signature Sound:** Split-band grungy 808s, TR-808 cowbell hooks, Afro-Brazilian tamborzão percussion switch-up, lush breakdown arp, and kick-driven sidechain ducking.
- **Visualizer:** Automatic `visualizer_default.py` (Harmonic Interference Orbs).

### `sunset_remastered` — Sunset Remastered (130 BPM Drift / Brazilian Phonk)
- **Timing & Key:** `130 BPM` (`SAMPLES_PER_BEAT = 20353`, `SAMPLES_PER_BAR = 81412`) | `160 bars` | `295.37s` (`04:55`) | `F natural_minor` (`Fm9 -> Dbmaj7 -> Bbm7 -> Eb/C` managed via `groovebox.HarmonyTrack`)
- **Layers (6 + combined `stem_bass.ogg`):** `kick_snare`, `perc_hats`, `sub_bass`, `mid_bass`, `cowbell_lead`, `counter_atmo` (plus combined `stem_bass.ogg` exported by `--stems`)
- **Sections (7):** Sunset Radio Intro (1–16), Groove Lock (17–32), Drift Drop 1 (33–64), Golden Hour Breakdown (65–80), Brazilian Switch-Up (81–112), Sunset Overdrive Climax (113–144), Afterglow Outro (145–160).
- **Signature Sound:** Full `groovebox.py` + `synth.py` remaster of `sunset` preserving exact 130 BPM / 160-bar runtime: punchy `synth_baile_kick`/`synth_pancadao_snare` switching to high-drive `synth_agro_kick`/`synth_agro_snare` in Drop 1 & Climax, `VelocityRoundRobinVoice` ghosts/hats/atabaques/cowbells, `humanize_grid` (`swing=0.54`, `±2.5 ms`), `StepEvent` ratchets & bar conditions (`"2:2"`, `"4:4"`, `"fill"`), `PatternMutator` 4th/8th-bar drum variations, `98 Hz` & `142 Hz` `synth_atabaque_tom` + Euclidean woodblocks (`E(5,16)` & `E(7,16)`) + choked `synth_phonk_hat`/`synth_trap_hihat` (`render_choke_group`) with subtle `effect_12bit_sampler` grit, `transient_shaper` + `parallel_drum_glue`, strictly mono `< 115 Hz` `sub_bass` (`4 ms` attack, `95 Hz` / `22 ms` punch) + `120–550 Hz` `synth_groovy_mid_bass` / `synth_agro_reese_bass` (with `165–240 ms` pre-impact micro-cutouts) routed through `bus_soft_clip(..., sub_gain=1.48, mid_gain=0.50, drive=1.30..1.60)` with multi-bus kick sidechain ducking and `-0.7 dBFS` normalization, exact original `sunset` 31-note (`main`) / 33-note (`high`) `cowbell_lead` melody rendered with `synth_grungy_cowbell_saw` + `+14 st` `18 ms` pitch-drop punch + `effect_stereo_chorus` + `210 Hz` HPF keeping Bars 1–7 100% faithful and applying a heavily restrained Bar-8 final-2-note `PatternMutator`/`HarmonyTrack` turnaround only in Drop/Switch-Up/Climax, `HarmonyTrack`-locked `counter_atmo` (`synth_buzzy_portamento`, `synth_beepy_glitch_lead`, `+12 st` dark formant accent stabs, `synth_warm_minor_pad` + `synth_analog_strings` + `effect_tape_wobble` `synth_pad_arp` octave-lifted in Climax), `LockState` scene morphs (`effect_speaker_flavor("radio")` intro, `stereo_reverb_swell` breakdown + Bar 80 `effect_tape_stop`, progressive dotted-delay/reverb outro), Bar 64 `effect_beat_repeat`, Bars 31–32 & 111–112 `highpass_sweep` + `0.75x -> 16th/32nd` time-stretched snare/tom fills, and full `player.py` telemetry (`knob_automations`, `turnarounds`, `cutouts`, `knob_focus`, `scene_morph`, `drive_range`).
- **Visualizer:** Automatic `visualizer_default.py` (Harmonic Interference Orbs).

### `bird_bath` *(Default)* — Bird Bath (Decelerating Risset)
- **Timing & Key:** `116 → 58 BPM` continuous exponential deceleration (`CYCLE_BEATS = 16`, `T_CYCLE ≈ 11.473s`, exact analytical `phase_at`/`time_for_phase`) | `210.0s` (`03:30`) | `G2 -> D2 -> F2 -> C2` (`Gm7 -> Dm7 -> Fmaj7 -> Cadd9`, metadata `F natural_minor`)
- **Layers (6 + `stem_bass.ogg`):** `risset_drums`, `bass_drum`, `synth_bass`, `lead_synth`, `pluck_counter`, `harmony_pad` (plus `stem_bass.ogg` exported by `--stems`)
- **Sections (6):** Awakening Pulse (`00:00–00:30`), Bass & Glitch Lock (`00:30–01:00`), Melodic Convergence - Drop 1 (`01:00–01:45`), Half-Time Glitch Breakdown (`01:45–02:15`), Climax / Wistful Overdrive (`02:15–03:05`), Deconstruction Outro (`03:05–03:30`).
- **Signature Sound:** Spacious phase-locked decelerating Risset architecture in `tracks/bird_bath/patterns.py` & `song.py` where every melodic, harmonic, and percussive layer rides directly on descending Risset phase streams via `time_for_phase(...)` (zero static linear-grid chords): sparse `0.5x` descending phase-pulsed `Gm7/Dm7/Fmaj7/Cadd9` chord swells & staggered broken-chord pulses (`synth_phase_chord_swell`, resting every 3rd bar & >60% open air per bar); `1x` phase-locked `< 240 Hz` breathing `G2 -> D2 -> F2 -> C2` bass pulses (`synth_phase_breathing_bass`); sparse 2–3 note `1x` G-minor/Dorian call lead + ultra-sparse `2x` deterministic `n % 3` / `n // 3` raindrop plucks (`78%` rest, `>= 1.5`-beat gap) through gentle `effect_dotted_delay` + stereo reverb swell; phase-thinned 4-octave Risset water droplets (`4x` faded out during faster half `u < 0.5`, `12–18 ms` attack, `< 3.2 kHz` LP); a gentle, **strictly non-overlapping 4-voice G-minor percussion palette** (zero papery/shaker scratching: `synth_soft_low_kick` `65–82 Hz`, tight `<= 140 ms` `synth_tuned_hand_tom` at `G2=98.0 Hz / D3=146.8 Hz / F3=174.6 Hz` w/ `1.45x->1.0x` `22 ms` skin drop, dry `synth_muted_rim_clave` `950–1450 Hz`, and ultra-short `35–55 ms` `synth_gentle_closed_hat` arranged in tapered 4- or 8-tick entry/exit phrases) paced across organic `14–24 s` macro waves (`MACRO_WAVES`) separated by `4–7 s` quiet recovery windows (`RECOVERY_WINDOWS`); and continuous crossfaded section automation with a seamless `4.0 s` penultimate raised-cosine fade-out + `180–192 s` `stereo_reverb_swell` outro glide.
- **Visualizer:** `visualizer_bird_bath.py`.

### `evening_bike_ride` — Evening Bike Ride (96 BPM Nocturnal)
- **Timing & Key:** `96 BPM` (`58%` 16th-note swing) | `96 bars` | `240.0s` (`04:00`) | `D minor / dorian`
- **Config Switch:** `CHORD_STYLE = "hybrid"` (swappable: `"strings"`, `"marimba"`, `"80s_synth"`, `"hybrid"`).
- **Layers (6 + combined bass stem):** `drums_12bit`, `sub_bass`, `mid_bass`, `epiano_chords`, `lead_synth`, `bell_arp` (plus combined `stem_bass.ogg` exported by `--stems` for the visualizer).
- **Sections (6):** Warm Tape Intro (1–12), The Pocket Lock (13–28), Main Melodic Theme (29–48), Lush Breakdown (49–64), Deep Groove Climax (65–84), Late-Night Outro (85–96).
- **Signature Sound:** 12-bit hardware-sampler drums, sub-driven `bus_soft_clip()` master saturation, Juno/Oberheim 80s polysynth + analog strings + dotted-delay marimba hybrid chords, tape wobble, and dotted-eighth delayed lead & bell arp.
- **Visualizer:** `visualizer_evening_bike_ride.py` (reads `master.ogg` + optional `stem_bass.ogg`).

### `skeleton` — Skeleton (140 BPM Aggressive Phonk)
- **Timing & Key:** `140 BPM` (`SAMPLES_PER_BEAT = 18900`, `SAMPLES_PER_BAR = 75600`) | `48 bars` | `82.29s` (`01:22`) | `C# phrygian`
- **Layers (6):** `drums_phonk`, `reese_bass`, `grunge_cowbell`, `beepy_glitch`, `buzzy_porta`, `chorus_hook`
- **Sections (3 × 16-bar blocks):**
  1. **Block 1: Heavy Assault** (Bars 1–16, `00:00–00:27`) — Sustained Reese bass active with 8 sharp `165–240 ms` pre-impact micro-cutouts + Chorus I (Bars 13–16).
  2. **Block 2: 16-Bar Bass Dropout** (Bars 17–32, `00:27–00:54`) — Complete 16-bar bass silence (`0.0`), 32nd trap hi-hat rolls, snare riser (Bars 31–32) + Chorus II (Bars 29–32).
  3. **Block 3: Max Drive Return** (Bars 33–48, `00:54–01:22`) — Max-drive Reese bass slams back in with 8 `175–245 ms` micro-cutouts + all 4 melodic/hook layers + Chorus III (Bars 45–48).
- **Signature Sound:** Continuous heavily saturated 808/Reese bass, bold 2-bar syncopated C# Phrygian `grunge_cowbell` hook, call-and-response `beepy_glitch` answering motifs with `+7/+12st` upward chirps, expressive octave/fifth `buzzy_porta` glides, `+4 st` / `1.260x` resampled chorus hook repeating every 16 bars, and aggressive kick/snare sidechain pumping.
- **Visualizer:** `visualizer_skeleton.py` (reads `master.ogg` + `stem_reese_bass.ogg`).

### `skeleton_extended` — Skeleton Extended (`tracks/skeleton/song_extended.py`, 140 BPM 8-Section Aggressive Phonk)
- **Timing & Key:** `140 BPM` (`SAMPLES_PER_BEAT = 18900`, `SAMPLES_PER_BAR = 75600`) | `192 bars` (`12 × 16-bar` blocks) | `329.14s` (`05:29`) | `C# phrygian`
- **Layers (6):** `drums_phonk`, `reese_bass`, `grunge_cowbell`, `beepy_glitch`, `buzzy_porta`, `chorus_hook` (shared package variant reusing `tracks/skeleton/config.py` and `patterns.py`)
- **Sections (8):**
  1. **Crypt Awakening** (Bars 1–16, `00:00–00:27`) — `effect_speaker_flavor("radio")` filtered cowbell & crisp trap hats morphing open via `LockState` into Bar 9 `reese_bass` & full kick slam + Chorus I (`Bars 13–16`).
  2. **Heavy Assault (Double Block)** (Bars 17–48, `00:27–01:22`) — Sustained `reese_bass` w/ `165–240 ms` pre-impact micro-cutouts and call-and-response across cowbell, glitch & porta + Chorus II & III.
  3. **Bass Dropout I** (Bars 49–64, `01:22–01:50`) — Complete 16-bar `0.0` bass silence, 32nd-note trap hat rolls, `buzzy_porta` glides, Chorus IV (`Bars 61–64`) & Bars 63–64 snare riser.
  4. **Overload & Beat-Repeat Drop** (Bars 65–96, `01:50–02:45`) — Max-drive `reese_bass` slam, Bar 80 `effect_beat_repeat` (`1/8`-beat stutter × 16 w/ rising filter) turnaround into Bars 81–96 + Chorus V & VI.
  5. **Half-Time Abyss & Tape-Stop Breakdown** (Bars 97–128, `02:45–03:39`) — Heavy half-time stomp & wide `stereo_reverb_swell` on `buzzy_porta`/`beepy_glitch` ending Bar 112 with `effect_tape_stop` vinyl brake, followed by a 16-bar exponential LPF build (`Bars 113–128`) + Chorus VII & VIII.
  6. **Relentless Overdrive (Peak Climax)** (Bars 129–160, `03:39–04:34`) — Maximum drive (`6.4–6.5`) and full multi-layer melodic density w/ micro-cutouts + Chorus IX & X.
  7. **Bass Dropout II** (Bars 161–176, `04:34–05:02`) — Second complete 16-bar `0.0` bass silence with stripped percussion, glitch chirp spotlight, Chorus XI (`Bars 173–176`) & snare riser.
  8. **Bone Dust Outro** (Bars 177–192, `05:02–05:29`) — Final 8-bar max-drive slam (`Bars 177–184`) -> progressive live-looper mute-out & closing LPF sweep (`14.5 kHz -> 380 Hz`) into Chorus XII (`Bars 189–192`).
- **Signature Sound:** Preserves `skeleton`'s 16-bar `+4 st` / `1.260x` `chorus_hook` cadence across all 12 blocks (`Bars 13–16` .. `189–192`), `165–240 ms` pre-impact Reese cutouts, and exact `0.0` 16-bar bass dropouts while adding `groovebox.py` `LockState` scene morphs, `effect_speaker_flavor`, `effect_beat_repeat`, and `effect_tape_stop`.
- **Visualizer:** None (use `--play` deck; `visualizer_skeleton.py` remains mapped exclusively to `skeleton`).

### `sunlit_cruise` — Sunlit Cruise (112 BPM Synthwave)
- **Timing & Key:** `112 BPM` (`SAMPLES_PER_BEAT = 23625`, `SAMPLES_PER_BAR = 94500`) | `152 bars` | `325.71s` (`05:26`) | `F major / D minor` (`Fmaj9 -> Am7 -> Dm9 -> Bbmaj7` and `Dm9 -> Bbmaj7 -> Fmaj9 -> Csus4`)
- **Layers (7):** `drums_synthwave`, `synth_bass`, `poly_chords`, `arp_runner`, `lead_melody`, `bell_counter`, `string_swell`
- **Sections (8):** Sunlit Launch (1–16), Coastal Cruise (17–36), Horizon Lift (37–56), Percussion & Arp Groove (57–76), Golden Hour Bridge (77–96), Peak Daylight Chorus (97–120), Live-Looper Relay (121–136), Breezy Outro (137–152).
- **Signature Sound:** Immediate Bar 1 upbeat synthwave launch, `synth_gated_snare()` + tight kick + driving 16th hats + syncopated shakers + melodic 80s tom fills (with alternating 8-bar micro-dropouts, 2-beat 80s tom turnarounds, and filtered noise risers, half-time beat-3 reverb snare in Bars 77–84, full beat return at Bar 89, and a clean Bar 96 descending 80s tom cascade), 3-articulation `bus_soft_clip()` octave bass (syncopated 8th pocket in verses, rolling 16ths in choruses, staccato stabs in knob-twist/relay) with kick/snare sidechain ducking, 5 unified melodic layers locked around one soulful `D4–D5` 4-bar core hook (`CORE_MOTIF_A`/`CORE_MOTIF_B` with mellow `~2.8 kHz` chorus LP ceiling, stereo brassy poly-stabs & lead tail flourishes, strictly rest-aligned 2–3 note `bell_counter` answers & predictable bridge ostinato, `root–5th–octave–3rd` chord-locked `arp_runner`, sustained `poly_chords` & warm mid-register `string_swell`), and continuous knob-twisting automations (`lowpass_sweep`, `highpass_sweep`, `stereo_reverb_swell`, `drive_ramp`, chorus shimmer).
- **Visualizer:** None (use `--play` deck).

### `baile_phonk` / `baile_phonk_slow` / `baile_phonk_extended` — Baile Phonk Family (`tracks/baile_phonk/`)
- **Shared Key & Layers (7 + combined `stem_bass.ogg`):** `G Minor / Phrygian Dominant` (`G, A/Ab, Bb, C, D, Eb, F`) | `drums_baile`, `perc_tamborzao`, `sub_bass`, `mid_bass`, `main_melody`, `octave_backup`, `sustain_bed`
- **Three Registered Variants:**
  1. **`baile_phonk` (Regular):** `136 BPM` (`SAMPLES_PER_BEAT = 19455`, `SAMPLES_PER_BAR = 77820`) | `48 bars` (`3 × 16-bar`: Baile Lock-In, Phrygian Switch & Sweep, Max Bailao Climax) | `84.70s` (`01:24`).
  2. **`baile_phonk_slow` (Super Slowed):** `96 BPM` (`SAMPLES_PER_BEAT = 27562`, `SAMPLES_PER_BAR = 110250`) | `45 bars` (Slowed Intro & Deep Lock, Hypnotic Drop & Wash, Heavy Sub Climax & Fade) | `112.50s` (`01:52`), lower resonant LP ceiling (`2150 Hz`), heavier sub weight, and lush `stereo_reverb_swell` tails.
  3. **`baile_phonk_extended` (Extended 8-Section Journey):** `136 BPM` (`SAMPLES_PER_BEAT = 19455`, `SAMPLES_PER_BAR = 77820`) | `156 bars` (Intro Sweep, Groove Lock, Main Drop, Tamborzao Perc & HPF Breakdown, Half-Time Sub Bridge, Knob-Twist Riser, Climax Drop, Progressive Mute-Out Outro) | `275.28s` (`04:35`).
- **Signature Sound:** Genre-authentic Brazilian phonk drums (`synth_baile_kick`, `synth_pancadao_snare`, `synth_phonk_hat`) + Afro-Brazilian *atabaque* toms (`synth_atabaque_tom` at `98 Hz` low & `142 Hz` mid locked to `1`, `1-and-a`, `2-and`, `3`, `4` syncopation), full-level punchy `sub_bass` (`4 ms` attack, `95 Hz -> root` `22 ms` pitch drop, `< 115 Hz` mono) + `mid_bass` (`120–550 Hz`) driving `bus_soft_clip(..., sub_gain=1.50, mid_gain=0.52, drive=1.30..1.60)` at `~1.49–1.58` pre-clip peak with kick sidechain ducking, sparse 5-note call-and-response `main_melody` (`G4, Bb4, C5, D5` + single `Eb5` on Bar 4 with full beats 3–4 rests on Bars 2 & 4, `~64%` rhythmic negative space, `+14 st` 18 ms pitch-drop cowbell + saturated tri/saw core + subtle stereo chorus & low-wet dotted delay), contrasting dark resonant formant/brass `+12 st` accent stabs (`octave_backup`, zero stutters, triggering only on the 3 strongest phrase peaks), sparse `sustain_bed` (`Gm7`, `Ebmaj7`, `Cm7`, `Dsus4`), 1-bar & 2-bar structural kick/bass cutouts with `0.75x` time-stretched *atabaque* / accelerating quarter->8th->16th->32nd *pancadão* fills, and continuous `lowpass_sweep`, `highpass_sweep`, `stereo_reverb_swell`, and `effect_dotted_delay` knob-twisting.
- **Visualizer:** None (use `--play` deck).

### `crimson_horizon` — Crimson Horizon (128 BPM Big Beat Electronic)
- **Timing & Key:** `128 BPM` (`SAMPLES_PER_BEAT = 20671`, `SAMPLES_PER_BAR = 82684`) | `128 bars` | `239.99s` (`04:00`) | `F minor / dorian` (`Fm9 -> Dbmaj7 -> Abmaj7 -> Eb6` / `Csus4` managed via `groovebox.HarmonyTrack`)
- **Layers (7 + combined `stem_bass.ogg`):** `drums_breakbeat`, `perc_fills`, `sub_bass`, `acid_reese_bass`, `string_anthem`, `lead_brass_hook`, `arp_pulse`
- **Sections (7):** Rising Horizon (1–16), Ignition (17–32), Anthem Drop 1 (33–56), Eye of the Storm (57–72), Relentless Build (73–88), Catharsis Climax (89–112), Afterglow Outro (113–128).
- **Signature Sound:** Full stress-test of `groovebox.py` — Big Beat breakbeats rendered with `humanize_grid` (`swing=0.55`, `±3.2 ms`), step-probability ghost snares & velocity-decayed ratchets (`render_step_sequence`), growling `acid_reese_bass` + mono `sub_bass` through `bus_soft_clip(..., sub_gain=1.45, mid_gain=0.50, drive=1.48..1.60)` with heavy kick sidechain ducking, sweeping `synth_analog_strings`, bold 8-bar syncopated `synth_80s_polysynth` + `synth_chill_lead` brass/saw anthem hook (5th/m3/4th leaps, Bar 7 sustained `C6` climax, octave-doubled in Climax; intimate `synth_marimba_xylophone` motif in Breakdown), `HarmonyTrack`-locked 16th `arp_pulse`, `LockState` scene morphs (`effect_speaker_flavor("radio")` -> full clarity intro, energized *Eye of the Storm* breakdown with stripped Bars 57–62, driving 16th hi-hats at Bar 63, and Bars 71–72 snare backbeat/fill into Bar 72 `effect_tape_stop`, 16-bar escalating build morph, dissolving afterglow outro), and Bar 56 & Bar 100 `effect_beat_repeat` turnarounds.
- **Visualizer:** Automatic `visualizer_default.py` (Harmonic Interference Orbs).

### `submerged_signal` — Submerged Signal (174 BPM Liquid-Tech Drum & Bass)
- **Timing & Key:** `174 BPM` (`SAMPLES_PER_BEAT = 15206`, `SAMPLES_PER_BAR = 60824`) | `174 bars` | `239.99s` (`04:00`) | `D minor / dorian` (`Dm9 -> Bbmaj7 -> Gm9 -> Am7` managed via `groovebox.HarmonyTrack`)
- **Layers (7 + combined `stem_bass.ogg`):** `drums_dnb`, `perc_breaks`, `sub_bass`, `neuro_bass`, `atmo_pads`, `dub_stabs`, `liquid_arp`
- **Sections (6):** Deep Current (Atmospheric Intro, 1–24), Tension Roll & Fakeout (25–32), Drop 1 (Two-Step Rolling Drive, 33–80), Submerged Breakdown (81–112), Drop 2 (Neuro Switchup, 113–158), Tide Out (Drum-and-Space Outro, 159–174).
- **Signature Sound:** Exercises both Batch 1 and Batch 2 `groovebox.py` + `synth.py` features — tight 174 BPM two-step breakbeat (`synth_dnb_kick` + crisp `200 Hz` `synth_dnb_snare`, `VelocityRoundRobinVoice` + `PatternMutator` 4th-bar ghost snare fills, `render_choke_group` open/closed hi-hat shuffles, `transient_shaper` + `parallel_drum_glue`), interlocking Euclidean polyrhythms (`E(5, 16)`, `E(7, 16)`, `E(3, 8)` via `euclidean_pattern` + `humanize_grid`), clean mono `< 105 Hz` `sub_bass` + moving-notch/bandpass-swept `neuro_bass` (`110–1400 Hz`, `PatternMutator` Drop 2 switchups) through `bus_soft_clip(..., sub_gain=1.42, mid_gain=0.48, drive=1.48)` with rapid kick/snare sidechain ducking, lush `synth_analog_strings` + underwater air `atmo_pads`, sparse choked `dub_stabs` through `effect_dotted_delay`, `HarmonyTrack`-locked glassy `liquid_arp`, `LockState` intro (`effect_speaker_flavor("radio")` -> open), Bars 31–32 2-bar DnB fakeout cutout, Bar 64 `effect_beat_repeat`, Bar 112 `effect_tape_stop`, and progressive drum-and-space outro.
- **Visualizer:** Automatic `visualizer_default.py` (Harmonic Interference Orbs).

---

## 3. Archived Motifs (`tracks/motifs/`)

- `tracks/motifs/upbeat_chiptune_lead.py`: D Dorian (`110–150 BPM`) 4-chord progression (`Dm9`, `G9`, `Fmaj7`, `Am9`), `LEAD_MELODY_A`, `LEAD_MELODY_B`, `LEAD_MELODY_SPARSE`, `COUNTER_PLUCK_PATTERN`, and recommended `synth_chip_lead` / `synth_pluck_counter` presets.
- `tracks/motifs/agro_phonk_v1_melody.py`: C# Phrygian (`140 BPM`) archived v1 `COWBELL_V1_A/B`, `BEEPY_GLITCH_V1_A/B`, and `BUZZY_PORTA_V1_A/B` patterns saved before the `skeleton` melody upgrade.
- `tracks/motifs/sunlit_cruise_v1_melody.py`: F Major/Lydian (`112 BPM`) archived v1 `LEAD_V1_VERSE`, `LEAD_V1_CHORUS`, and `BELL_V1_BRIDGE` patterns saved before the `sunlit_cruise` unified-motif & F Major/D Minor harmony refinement.
- `tracks/motifs/baile_phonk_v1_melody.py`: G Minor / Phrygian Dominant (`136 / 96 BPM`) archived v1 `MAIN_HOOK_V1_A` and `MAIN_HOOK_V1_B` patterns saved before the `baile_phonk` drum & bold call-and-response hook upgrade.
- `tracks/motifs/baile_phonk_v2_melody.py`: G Minor / Phrygian Dominant (`136 / 96 BPM`) archived v2 `MAIN_HOOK_V2_A` and `MAIN_HOOK_V2_B` patterns saved before the `baile_phonk` minimal 3-note staccato ostinato rework.
- `tracks/motifs/baile_phonk_v3_melody.py`: G Minor / Phrygian Dominant (`136 / 96 BPM`) archived v3 `MAIN_HOOK_V3_A` and `MAIN_HOOK_V3_B` patterns saved before the `baile_phonk` sparse 5-note hook & dark formant stab overhaul.
- `tracks/motifs/crimson_horizon_v1_hook.py`: F Minor / Dorian (`128 BPM`) archived v1 4-bar `ANTHEM_HOOK_V1` pattern saved before the `crimson_horizon` 8-bar Big Beat anthem hook & energized breakdown rework.
- `tracks/motifs/bird_bath_v1_melody.py`: F Natural Minor (`116 → 58 BPM` Risset) archived v1 `CHORD_PROGRESSION_V1`, `BASS_PROGRESSION_V1`, `LEAD_MOTIF_V1_A/B`, and `PLUCK_CALL_RESPONSE_V1` patterns saved before the calm Fold4Wrap5-inspired `bird_bath` refinement.
- `tracks/motifs/bird_bath_v2_sustained.py`: G Dorian (`G2->D2->F2->C2`, `Gm7->Dm7->Fmaj7->Cadd9`) archived v2 sustained-chord voicings, whole-note bass, and calm lead phrases saved before the full phase-locked Risset re-architecture.
- `tracks/motifs/sunset_remastered_v1_cowbell.py`: F Natural Minor (`130 BPM`) archived v1 spacious (~40.6% negative-space) `COWBELL_HOOK_V1_MAIN` and `COWBELL_HOOK_V1_HIGH` patterns saved before anchoring `sunset_remastered` `cowbell_lead` 1:1 to `sunset`'s exact cowbell melody with restrained 8th-bar turnarounds.

---

## 4. Pygame Studio Playback Deck (`player.py`)

- **Resizable 4-Band Studio Layout (`1440x860` default, clamped to desktop bounds, `1024x640` floor, `60 FPS`):** Computed via `compute_layout(width, height)` returning named `pygame.Rect` regions (`DeckLayout`) and updating live on `VIDEORESIZE`.
  1. **Header Bar:** Live `BAR XXX/YYY` (or `CYCLE XX/YY` + live decelerating BPM for `bird_bath`), 4-beat pulse LEDs + 16th-note ticker, active section title + story `description`, `"NEXT (in N bars): <Section>"` preview badge, `MM:SS / MM:SS` clock, BPM/key badge, and `PLAYING / PAUSED / LOOPING` status pill.
  2. **Middle Split — Live Layer Matrix (left ~45%) & Scrolling DAW Arrangement Roll (right ~55%):** Aligned row-for-row. Layer rows show status LED, color-coded layer name (`TRACK_COLORS`), active `clip` pill, gain ramp (`↗`/`↘`/`—`), visual LPF cutoff bar, interactive `[M]`/`[S]` stem buttons (when `stem_*.ogg` exist), and live activity meters (60 Hz precomputed stem RMS envelopes via `compute_stem_envelopes()`, falling back to scheduled bar gain). The centered `±16`-bar DAW roll renders gain-ramped clip blocks, bar gridlines, cutout/turnaround markers, and a bottom **FX / Events Strip** displaying active/upcoming `knob_automations`, `turnarounds`, `cutouts`, `knob_focus`, `scene_morph`, and `drive_range` badges with live progress bars.
  3. **Signal Analyzer & Master Meter Strip:** Pure-NumPy 48-band log-spaced FFT spectrum (`20 Hz–18 kHz`, `compute_fft_bands()`, Hann 2048, falling peak caps, `SUB <120Hz` mono guide), 25 ms rising zero-crossing oscilloscope (`compute_oscilloscope()`), rotated stereo goniometer + `-1..+1` phase correlation meter (`compute_stereo_analysis()`), and calibrated dual L/R dBFS output meters (`-48..0 dBFS`, `compute_master_dbfs()`, peak-hold ticks, clip LEDs `> -0.1 dBFS`, numeric Peak/RMS readout).
  4. **Full-Song Waveform Timeline & Compact Transport Footer:** Cached offscreen `pygame.Surface` (rebuilt only on load, resize, or `R` reload) showing clickable section pills, tinted section blocks, FX/cutout ticks, full-song stereo/mono waveform silhouette (`compute_waveform_buckets()`), section loop highlight, and playhead cursor.
- **Audio Engine (`Deck`):** Loads `master.ogg` via `audio_io.load_audio_stereo_int16()` (plus parallel per-layer `stem_<layer>.ogg` when present on disk) into `pygame.mixer.Sound` for sample-accurate scrubbing, section looping, and live stem mute/solo remixing without losing playhead position.
- **Controls:** `Space` (play/pause), `Left`/`Right` (±4 units), `Down`/`Up` (±16 units), `1–9` (jump to section), `L` (toggle section loop), `[` / `]` (switch rendered track in `output/`), clickable `[M]`/`[S]` or `Shift+1–9` / `Ctrl+1–9` (stem mute/solo), `0` (clear stem mix), click section pills or drag waveform timeline to scrub, `R` (re-render & hot-reload), `Esc`/`Q` (quit).

---

## 5. 3D Visualizers & MP4 Exporter Conventions

All visualizers use pure Pygame + NumPy flat-shaded 3D software rendering, expose `run_visualizer(track_name)` (`960x720` live preview) and `export_video(track_name, output_path=None, max_duration=None)` (`1280x960` @ `30 FPS`, `libx264 -crf 16 -pix_fmt yuv420p` + `aac 320k` muxed directly with `master.ogg`), and work headlessly via `SDL_VIDEODRIVER=dummy` / `SDL_AUDIODRIVER=dummy`.

- **`visualizer_bird_bath.py`:** Native `320x240` early-2000s retro 3D renderer (vertex snapping, distance fog, swaying trees/grass, water ripples, 6 autonomous songbirds with scatter bursts, 90-frame reverse-time glitch rewinds with RGB split & scanlines, and 8s `4x3` pixelation mosaic intro/outro). Reads `master.ogg`.
- **`visualizer_evening_bike_ride.py`:** Native `480x360` low-poly 3D dusk cycling narrative (articulated cyclist with forward crank/wheel pedaling driven by `stem_bass.ogg` RMS, smooth 90° banking right turn from park path onto an infinite perpendicular two-lane road at Bars 11–14, overtaking car executing a right → left → right lane pass with amber turn signals at Bars 24–36, glowing corner-store water break at Bars 49–64, additive light cones). Reads `master.ogg` + `stem_bass.ogg`.
- **`visualizer_skeleton.py`:** Native `320x240` retro low-poly 3D moonlit clearing with an articulated dancing skeleton (5 smoothly blended cycling routines: *Phonk Bounce & Head-Nod*, *Side-Step Arm Swing*, *Hands-Up Rave Pump*, *Double-Time Footwork Shuffle*, *Dropout Breakdown Sway*) in front of a stone-ring burning bonfire casting flickering orange point-light & rim illumination, plus rising low-poly smoke puffs and embers. Uses **dual-rate (`1x`/`2x`) audio reactivity** reading `master.ogg` + `stem_reese_bass.ogg` (`1x` beat & bass RMS drive heavy knee bounce & bonfire surge/smolder; `2x` double-time & high-transient flux drive rapid skull nods, wrist snaps, inner yellow flame flickers, and ember/smoke spawn rate).
- **`visualizer_default.py` *(Automatic Fallback)*:** Bespoke 2D/2.5D **Harmonic Interference Orbs** visualizer (`960x720` @ `60 FPS` live preview, `1280x960` @ `30 FPS` headless MP4 export) automatically used for any track without a dedicated custom visualizer (`sunset`, `sunlit_cruise`, `baile_phonk*`, `crimson_horizon`, `skeleton_extended`, and future tracks). Precomputes multi-band envelopes (**Sub-Bass `20–120 Hz`**, **Low-Mid `120–500 Hz`**, **Presence `500 Hz–3.5 kHz`**, **Air `3.5–16 kHz`**, **Stereo Width `L-R`**, and **Onset Transients**) from `master.ogg` with optional `stem_*.ogg` enrichment; renders an atmospheric depth backdrop with drifting parallax bokeh, a sub-bass-reactive central glass orb with double-ring borders and transient-spawned expanding shockwave rings, 14 physics-driven depth-sorted glass orbs (`simulate_orb_physics`: orbital steering forces + Sub-Bass radial push + Presence/Air tangential swirl, viscous damping + hard `max_speed` cap, momentum-conserving elastic circle-to-circle collisions at `restitution=0.78` with rim-border glow pulses, and cushioned viewport edge bounces; cached alpha drop shadows, translucent shaded interiors, glowing transient borders, specular rim highlights), presence-reactive harmonic interference filaments, track-adaptive 4-color palettes crossfading across sections, and clean intro/outro centered-to-corner title choreography with zero HUD clutter.
