# DSP Voices, Effects & Audio I/O Reference

Exact public signatures and behavior for `synth.py` and `audio_io.py` (`SAMPLE_RATE = 44100`).
All audio arrays use `np.float32` (`(N,)` mono or `(N, 2)` stereo).

---

## 1. Buffers, Panning & Envelopes (`synth.py`)

- `make_mono_buffer(num_samples: int) -> np.ndarray` — Zero-initialized float32 mono buffer `(N,)`.
- `make_stereo_buffer(num_samples: int) -> np.ndarray` — Zero-initialized float32 stereo buffer `(N, 2)`.
- `to_stereo(audio: np.ndarray, pan: float = 0.0) -> np.ndarray` — Convert mono/stereo to stereo with constant-power panning in `[-1, 1]`.
- `mix_into(dest: np.ndarray, src: np.ndarray, start_sample: int, gain: float = 1.0, pan: float = 0.0) -> None` — Bounds-checked additive mix at exact integer `start_sample`.
- `adsr_envelope(num_samples: int, attack_s: float = 0.005, decay_s: float = 0.08, sustain: float = 0.6, release_s: float = 0.05, sample_rate: int = 44100) -> np.ndarray` — Smooth float32 ADSR curve of exact length `num_samples`.
- `exp_decay(num_samples: int, tau_s: float, sample_rate: int = 44100) -> np.ndarray` — Exponential decay curve with time constant `tau_s`.

---

## 2. Filters, Sweeps, Saturation & Sidechain (`synth.py`)

*(All Butterworth/biquad filters use `scipy.signal` when installed and automatically fall back to exact vectorized NumPy FFT/recurrence implementations otherwise.)*

- `lowpass_filter(audio: np.ndarray, cutoff_hz: float, order: int = 4, sample_rate: int = 44100) -> np.ndarray` — Butterworth low-pass filter (mono/stereo).
- `highpass_filter(audio: np.ndarray, cutoff_hz: float, order: int = 4, sample_rate: int = 44100) -> np.ndarray` — Butterworth high-pass filter (mono/stereo).
- `bandpass_filter(audio: np.ndarray, low_hz: float, high_hz: float, order: int = 2, sample_rate: int = 44100) -> np.ndarray` — Butterworth band-pass filter.
- `biquad_bandpass(audio: np.ndarray, center_hz: float, q_factor: float = 3.5, sample_rate: int = 44100) -> np.ndarray` — Constant-0 dB-peak RBJ biquad band-pass.
- `resonant_lowpass(audio: np.ndarray, cutoff_hz: float, resonance: float = 0.4, sample_rate: int = 44100) -> np.ndarray` — RBJ biquad resonant low-pass (`resonance` in `[0, 0.92]`).
- `lowpass_sweep(audio: np.ndarray, start_hz: float, end_hz: float, order: int = 4, sample_rate: int = 44100) -> np.ndarray` — Smooth exponential LP cutoff sweep from `start_hz` to `end_hz`.
- `highpass_sweep(audio: np.ndarray, cutoff_curve: np.ndarray, order: int = 3, sample_rate: int = 44100) -> np.ndarray` — Time-varying Butterworth HPF following per-sample `cutoff_curve` (Hz).
- `soft_clip(audio: np.ndarray, drive: float = 1.5) -> np.ndarray` — Smooth `tanh` soft-clipping normalized to preserve unity small-signal gain.
- `drive_ramp(audio: np.ndarray, drive_curve: np.ndarray, sample_rate: int = 44100) -> np.ndarray` — Continuously ramps `tanh` drive with automatic RMS gain compensation.
- `bus_soft_clip(sub_bass: np.ndarray, mids_and_highs: np.ndarray, sub_gain: float = 1.2, mid_gain: float = 0.4, drive: float | np.ndarray = 1.5) -> np.ndarray` — Sums sub-bass and mid/high layers so sub peaks naturally drive mids/highs into `tanh` soft-clipping saturation.
- `compute_sidechain_envelope(trigger_track: np.ndarray, duck_depth: float = 0.55, release_ms: float = 110.0, lowpass_hz: float | None = None, sample_rate: int = 44100) -> np.ndarray` — Kick/snare-triggered smooth ducking gain envelope in `[1 - duck_depth, 1]`.
- `transient_shaper(audio: np.ndarray, attack_boost: float = 0.35, sustain_cut: float = 0.25, fast_ms: float = 3.2, slow_ms: float = 38.0, sample_rate: int = 44100) -> np.ndarray` — Dual fast/slow stereo-linked exponential envelope follower that accentuates stick/beater attack transients and tightens boxy room tails with a transparent peak ceiling guard (SciPy `lfilter` w/ vectorized NumPy FFT fallback).
- `parallel_drum_glue(audio: np.ndarray, threshold_db: float = -18.0, ratio: float = 4.5, wet: float = 0.32, attack_ms: float = 5.0, release_ms: float = 65.0, knee_db: float = 6.0, sample_rate: int = 44100) -> np.ndarray` — "New York" parallel drum bus compression blending a punchy, soft-knee compressed & lightly saturated wet bus underneath the dry kit.
- `multiband_split(audio: np.ndarray, low_hz: float = 120.0, high_hz: float = 2800.0, order: int = 3, sample_rate: int = 44100) -> tuple[np.ndarray, np.ndarray, np.ndarray]` — Phase-coherent zero-phase 3-band Linkwitz-Riley-style crossover (`low`, `mid`, `high`) summing cleanly back to `audio` (SciPy `sosfiltfilt` w/ exact zero-phase NumPy FFT fallback).
- `stereo_width_sculpt(audio: np.ndarray, sub_mono_hz: float = 120.0, mid_width: float = 1.18, high_width: float = 1.40, high_hz: float = 2800.0, sample_rate: int = 44100) -> np.ndarray` — Enforces pure mono below `sub_mono_hz` while widening mid and high stereo bands cleanly via phase-safe Mid/Side scaling (preserving the mono sum identically).
- `amp_cab_sim(audio: np.ndarray, gain: float = 6.0, *, tight_hz: float = 140.0, sag: float = 0.35, presence: float = 0.55, mid_scoop: float = 0.25, cab_hpf_hz: float = 75.0, cab_lpf_hz: float = 5800.0, output_gain: float = 0.85, sample_rate: int = 44100) -> np.ndarray` — Multi-stage asymmetric 12AX7 tube preamp with inter-stage HPF tightening, power-amp dynamic sag compression, mid-scoop / `2.4 kHz` presence tone stack, and resonant 4x12 closed-back cabinet filtering (`~75 Hz` HPF, woody `125 Hz` body, `2.4 kHz` bite, steep `5.8 kHz` cone rolloff).
- `acoustic_drum_kit_mix(kick: np.ndarray, snare: np.ndarray, toms: Optional[np.ndarray] = None, cymbals: Optional[np.ndarray] = None, *, overhead_mix: float = 0.32, room_mix: float = 0.22, snare_bleed: float = 0.14, room_size_ms: float = 18.0, seed: int = 4201, sample_rate: int = 44100) -> np.ndarray` — Blends close-mic drum stems with a phase-coherent stereo overhead pair (`~4 ms` transit delay, `220 Hz` HPF), live room early-reflection + tight Schroeder ambience bus, and sympathetic bottom snare-wire buzz triggered by heavy kick/tom low-end impacts.
- `process_metal_vocals(vocal_audio: np.ndarray, sr: int = 44100, bpm: float = 172.0, double_width_curve: Optional[np.ndarray | float] = None) -> np.ndarray` — Studio metal vocal processing chain combining a steep `95 Hz` HPF, smooth `-38 dBFS` downward noise gate (`8 ms` attack / `85 ms` release), dynamic `4.5–7.5 kHz` de-esser, aggressive `5:1` hybrid RMS/peak compression, `2.5–3.2 kHz` presence clarity boost & `280 Hz` mud trim, asymmetric 12AX7 tube grit, `double_width_curve`-modulated `±9 cents` / `14 ms` micro-pitch stereo doubling + `effect_stereo_chorus`, subtle short room ambience, and vocal-ducked tempo-synced `effect_dotted_delay` throws with transparent peak ceiling protection.

---

## 3. Time, Modulation, Lo-Fi & Resampling Effects (`synth.py`)

- `ping_pong_delay(audio: np.ndarray, delay_samples: int, feedback: float = 0.42, mix: float = 0.35, damp_hz: float = 3600.0, num_taps: int = 6, sample_rate: int = 44100) -> np.ndarray` — Sample-accurate stereo ping-pong delay with damped feedback taps.
- `effect_dotted_delay(audio: np.ndarray, bpm: float, mix: float = 0.3, feedback: float = 0.42, cutoff_hz: float = 2200.0, sample_rate: int = 44100) -> np.ndarray` — Stereo dotted-eighth (`3/16` note) echo with progressive LP-filtered feedback tails.
- `stereo_chorus_phaser(audio: np.ndarray, rate_hz: float = 0.28, depth_ms: float = 3.8, base_delay_ms: float = 8.0, mix: float = 0.45, sample_rate: int = 44100) -> np.ndarray` — Slow stereo LFO chorus + comb shimmer.
- `effect_stereo_chorus(audio: np.ndarray, rate: float = 0.6, depth_ms: float = 3.5, mix: float = 0.45, sample_rate: int = 44100) -> np.ndarray` — Modulated dual-tap stereo delay chorus for lush pads, strings, and keys.
- `effect_tape_wobble(audio: np.ndarray, wow_rate: float = 0.45, wow_depth: float = 0.002, flutter_rate: float = 5.5, flutter_depth: float = 0.0006, sample_rate: int = 44100) -> np.ndarray` — Continuous fractional-delay pitch drift simulating analog tape wow & flutter.
- `stereo_reverb_swell(audio: np.ndarray, wet_curve: np.ndarray | float = 0.25, feedback: float = 0.8, damp: float = 0.42, sample_rate: int = 44100) -> np.ndarray` — Stereo parallel-comb + allpass Schroeder reverb with continuous wet/dry knob automation.
- `bitcrush(audio: np.ndarray, bits: int = 5, decimate: int = 1) -> np.ndarray` — Bit-depth quantization and sample-rate decimation.
- `effect_12bit_sampler(audio: np.ndarray, bits: int = 12, downsample: int = 2, sample_rate: int = 44100) -> np.ndarray` — Vintage 12-bit hardware sampler warmth (anti-aliased decimation + quantization).
- `resample_pitch_time_compress(audio: np.ndarray, speed_factor: float = 1.2599210498948732, sample_rate: int = 44100) -> np.ndarray` — Anti-aliased resampler where `speed_factor = 2**(semitones/12)` simultaneously pitches higher and time-compresses (`1.2599x` = `+4 st`).
- `effect_tape_stop(audio: np.ndarray, stop_beats: float, bpm: float, curve: float = 2.2, sample_rate: int = 44100) -> np.ndarray` — Smoothly decelerates playback speed to a vinyl/tape halt over the final `stop_beats` using Catmull-Rom cubic fractional interpolation with a clean zero-speed fade.
- `effect_beat_repeat(audio: np.ndarray, repeat_samples: int, num_repeats: int = 4, filter_rise: bool = True, sample_rate: int = 44100) -> np.ndarray` — Captures a click-free `3 ms` Hann-windowed slice and repeats it `num_repeats` times with an optional rising bandpass/lowpass sweep.
- `effect_speaker_flavor(audio: np.ndarray, mode: str = 'radio', sample_rate: int = 44100) -> np.ndarray` — Vintage speaker coloration (`'radio'`, `'boombox'`, or `'cassette'`) with bandpass shaping and warm saturation for dramatic intros and breakdowns.
- `slice_and_reverse(audio: np.ndarray, slices: int = 16, reverse_indices: Optional[Sequence[int]] = None, fade_ms: float = 3.0, sample_rate: int = 44100) -> np.ndarray` — Splits mono or stereo audio into equal rhythmic slices and reverses selected slice indices (supports negative indices) with `3 ms` Hann crossfade edges for click-free glitchy turnaround fills.
- `effect_reverse_swell(source_hit: np.ndarray, duration_samples: int, curve: float = 2.4, reverb_tail: bool = True, sample_rate: int = 44100) -> np.ndarray` — Reverses a snare or chord transient (optionally stretched with a lush reverb tail) into an exponential suction swell leading right into a drop impact.
- `dj_varispeed_render(audio: np.ndarray, speed_ratio: float = 0.85, *, reverb_wet: float = 0.24, reverb_feedback: float = 0.84, reverb_damp: float = 0.44, wobble_depth: float = 0.0, wow_rate: float = 0.42, flutter_depth: float = 0.0, tail_seconds: float = 0.0, lowpass_hz: Optional[float] = None, normalize_peak: Optional[float] = None, sample_rate: int = 44100) -> np.ndarray` — Linked pitch-and-time DJ turntable varispeed resampler (Catmull-Rom cubic interpolation lowering pitch by `12 * log2(speed_ratio)` semitones and stretching duration by `1 / speed_ratio`) combined with stereo Schroeder reverb bloom, optional tape-wobble warmth, and natural outro tail decay.
- `trance_gate_chopper(audio: np.ndarray, samples_per_bar: int, *, division: str | int = '1/16', step_mask: Optional[str | Sequence[int | float]] = None, duty_cycle: float = 0.55, fade_ms: float = 2.5, pan_spread: float = 0.0, depth: float = 1.0, sample_rate: int = 44100) -> np.ndarray` — Sample-accurate, click-free (`2.5 ms` Hann crossfade edges) rapid-fire rhythmic gate chopper (`"1/16"`, `"1/32"`, `"1/16T"`, `"1/8"`, `"1/8T"`, `"1/4"`), adjustable `duty_cycle` (`0.20..0.85`), and optional alternating stereo `pan_spread` for chopping pads, chords, or bass tails into razor-sharp rhythmic bursts.
- `formant_filter_morph(audio: np.ndarray, start_state: str | Sequence[float] = 'oo', end_state: str | Sequence[float] = 'eh', *, q_factor: float = 4.6, mix: float = 0.85, curve: str = 'cosine', dry_highpass_hz: float = 120.0, sample_rate: int = 44100) -> np.ndarray` — Time-varying parallel `F1/F2/F3` resonant cavity bandpass filter sweeping smoothly from `start_state` to `end_state` (`"ah"`, `"eh"`, `"ee"`, `"oh"`, `"oo"`, `"uh"`, `"hollow"`, `"dark"`, `"metal"`, `"throat"`, `"glass"`, or explicit `(F1, F2, F3)` Hz tuples) across a note or multi-bar phrase (chunked `lfilter` w/ `zi` state or overlap-add NumPy FFT fallback).

---

## 4. Drums & Percussion Voices (`synth.py`)

### Sunset (Drift / Brazilian Phonk)
- `synth_kick(duration: float = 0.32, start_freq: float = 150.0, end_freq: float = 45.0, sweep_ms: float = 45.0, drive: float = 2.4, sample_rate: int = 44100) -> np.ndarray`
- `synth_snare_rim(duration: float = 0.19, tone_freq: float = 210.0, rim_freq: float = 880.0, seed: int = 101, sample_rate: int = 44100) -> np.ndarray`
- `synth_tamborzao_perc(pitch_hz: float = 220.0, duration: float = 0.14, style: str = 'tom', sample_rate: int = 44100) -> np.ndarray`
- `synth_hihat(duration: float = 0.055, is_open: bool = False, velocity: float = 1.0, seed: int = 202, sample_rate: int = 44100) -> np.ndarray`

### Bird Bath (8-Bit / Glitch)
- `synth_8bit_kick(duration: float = 0.27, start_freq: float = 175.0, end_freq: float = 42.0, sweep_ms: float = 42.0, bits: int = 5, decimate: int = 4, sample_rate: int = 44100) -> np.ndarray`
- `synth_glitch_snare_hat(duration: float = 0.14, style: str = 'snare', stutter_rate_hz: float = 0.0, bits: int = 5, decimate: int = 3, sweep_hz: Optional[tuple[float, float]] = None, seed: int = 20001, sample_rate: int = 44100) -> np.ndarray`
- `synth_8bit_click(pitch_hz: float = 1100.0, duration: float = 0.045, bits: int = 5, decimate: int = 3, sample_rate: int = 44100) -> np.ndarray`

### Evening Bike Ride (Downtempo / Boom-Bap)
- `synth_dusty_kick(duration: float = 0.3, start_freq: float = 122.0, end_freq: float = 44.0, sweep_ms: float = 52.0, sample_rate: int = 44100) -> np.ndarray`
- `synth_room_snare_rim(duration: float = 0.24, seed: int = 808, sample_rate: int = 44100) -> np.ndarray`
- `synth_shaker(duration: float = 0.065, velocity: float = 1.0, seed: int = 909, sample_rate: int = 44100) -> np.ndarray`

### Agro Phonk (Aggressive Trap / Phonk)
- `synth_agro_kick(duration: float = 0.28, punch_hz: float = 195.0, tail_hz: float = 46.0, drive: float = 3.8, sample_rate: int = 44100) -> np.ndarray`
- `synth_agro_snare(duration: float = 0.22, tone_hz: float = 225.0, drive: float = 3.2, sample_rate: int = 44100) -> np.ndarray`
- `synth_trap_hihat(duration: float = 0.055, pitch_scale: float = 1.0, open_hat: bool = False, seed: int = 1403, sample_rate: int = 44100) -> np.ndarray`

### Sunlit Cruise (80s Synthwave)
- `synth_gated_snare(duration: float = 0.28, body_hz: float = 195.0, gate_ms: float = 180.0, seed: int = 1984, sample_rate: int = 44100) -> np.ndarray` — Classic 80s synthwave stereo gated snare combining a punchy `195 Hz` body with a bright `180 ms` gated noise burst cut cleanly at the gate threshold and subtle `effect_12bit_sampler` sheen.

### Baile Phonk (Genre-Authentic Brazilian Phonk Drums)
- `synth_baile_kick(duration: float = 0.28, drive: float = 2.2, seed: int = 5101, sample_rate: int = 44100) -> np.ndarray` — Tight, punchy phonk kick with fast `165 Hz -> 44 Hz` exponential drop over `35 ms`, clean sub sustain, beater snap, and asymmetric `tanh` soft-clipping.
- `synth_pancadao_snare(duration: float = 0.22, drive: float = 2.0, seed: int = 5201, sample_rate: int = 44100) -> np.ndarray` — Heavy Brazilian *pancadão* snare/clap combining a `215 Hz -> 145 Hz` pitched shell body, layered multi-tap clap transients (`0 ms`, `11 ms`, `23 ms`), bandpass noise (`1.1–4.5 kHz`), and warm saturation.
- `synth_atabaque_tom(pitch_hz: float = 115.0, duration: float = 0.26, drive: float = 1.6, seed: int = 5301, sample_rate: int = 44100) -> np.ndarray` — Deep resonant Afro-Brazilian *tamborzão* / *atabaque* drum voice with `1.9x -> 1.0x` skin pitch sweep over `28 ms`, woody harmonic overtones, hand-slap transient, and warm saturation.
- `synth_phonk_hat(duration: float = 0.07, open_hat: bool = False, seed: int = 5401, sample_rate: int = 44100) -> np.ndarray` — Crisp metallic high-passed hat/shaker (`> 6.5 kHz`) with tight envelope control for clean 16th/32nd rolls and optional open-hat shimmer.
- `synth_cuica_perc(pitch_hz: float = 392.0, duration: float = 0.16, *, style: str = 'cuica_whoop', bend_semitones: float = 5.0, agogo_interval_st: float = 5.0, drive: float = 1.45, seed: int = 5601, sample_rate: int = 44100) -> np.ndarray` — Expressive Brazilian friction-drum *cuíca* (`"cuica_whoop"`, `"cuica_squeak"`) with nasal bamboo-rod pitch bends and tuned two-tone metallic *agogô* bells (`"agogo_low"`, `"agogo_high"`, `"agogo_pair"`) locked to track harmony.

---

## 5. Bass Voices (`synth.py`)

- `synth_grungy_808(freq: float, duration: float, slide_to_freq: Optional[float] = None, grit: float = 5.0, sample_rate: int = 44100) -> np.ndarray` — Split-band drift phonk 808: clean `< 100 Hz` sub + heavily saturated `> 120 Hz`.
- `synth_pwm_bass(freq: float, duration: float, cutoff_hz: float = 950.0, resonance: float = 0.42, pulse_width: float = 0.32, slide_to_freq: Optional[float] = None, sample_rate: int = 44100) -> np.ndarray` — Heavy PWM square/saw + sub through resonant LPF.
- `synth_warm_sub_bass(freq: float, duration: float, cutoff_hz: float = 480.0, slide_to_freq: Optional[float] = None, sample_rate: int = 44100) -> np.ndarray` — Clean warm minor sub/mid bass with gentle saturation.
- `synth_sub_bass(freq: float, duration: float, slide_to_freq: Optional[float] = None, attack_s: float = 0.010, punch_start_hz: Optional[float] = None, punch_ms: float = 22.0, sample_rate: int = 44100) -> np.ndarray` — Deep sine/triangle sub-bass fundamental (`D1–A1`) with smooth portamento glide and optional fast attack + initial pitch-drop punch (`punch_start_hz -> freq` over `punch_ms`).
- `synth_groovy_mid_bass(freq: float, duration: float, slide_to_freq: Optional[float] = None, cutoff_hz: float = 680.0, sample_rate: int = 44100) -> np.ndarray` — Punchy filtered saw/PWM mid-range groovy bass (`110–700 Hz`).
- `synth_agro_reese_bass(note_events: list[tuple[int, int, float]], total_samples: int, cutouts_samples: list[tuple[int, int]] | None = None, drive: float = 4.6, glide_ms: float = 28.0, sample_rate: int = 44100) -> np.ndarray` — Continuous heavily saturated stereo Reese + mono sub core with smooth note glides and razor-sharp micro-cutout silence windows.

---

## 6. Leads, Plucks, Chords & Pads (`synth.py`)

### Sunset
- `synth_cowbell(freq: float, duration: float = 0.24, drive: float = 1.8, sample_rate: int = 44100) -> np.ndarray` — Classic TR-808 `1:1.48` detuned square cowbell with `~950 Hz` bandpass.
- `synth_pad_arp(freq: float, duration: float, sample_rate: int = 44100) -> np.ndarray` — Lush stereo detuned saw/triangle pad-arp with warm LP sweep.

### Bird Bath & Archived Chiptune Voices
- `synth_chip_lead(freq: float, duration: float, slide_from_freq: Optional[float] = None, vibrato_hz: float = 5.6, vibrato_depth: float = 0.0085, sample_rate: int = 44100) -> np.ndarray` — 25% pulse + triangle sub-oscillator with vibrato & portamento.
- `synth_pluck_counter(freq: float, duration: float = 0.22, fm_ratio: float = 2.0, fm_index: float = 3.2, sample_rate: int = 44100) -> np.ndarray` — Bell-like FM + bandpass square pluck.
- `synth_harmony_pad(chord_freqs: tuple[float, ...] | list[float], duration: float, cutoff_hz: float = 1900.0, sample_rate: int = 44100) -> np.ndarray` — Warm detuned saw/PWM chord bed with stereo chorus/phaser.
- `synth_dark_warble_lead(freq: float, duration: float, bend_semitones: float = 0.0, warble_hz: float = 1.35, warble_depth: float = 0.011, cutoff_hz: float = 1650.0, sample_rate: int = 44100) -> np.ndarray` — Dark pulse/triangle lead with tape-warble LFO & downward bend.
- `synth_eerie_stab(freqs: float | tuple[float, ...] | list[float], duration: float = 0.42, fm_ratio: float = 2.73, fm_index: float = 4.2, sample_rate: int = 44100) -> np.ndarray` — Hollow metallic FM + bandpass square stab.
- `synth_dark_drone_pad(chord_freqs: tuple[float, ...] | list[float], duration: float, start_cutoff_hz: float = 360.0, end_cutoff_hz: float = 820.0, sample_rate: int = 44100) -> np.ndarray` — Brooding low-passed sub-atmospheric drone pad.
- `synth_wistful_lead(freq: float, duration: float, slide_from_freq: Optional[float] = None, vibrato_hz: float = 4.8, vibrato_depth: float = 0.0055, cutoff_hz: float = 1800.0, sample_rate: int = 44100) -> np.ndarray` — Soft triangle + filtered pulse with `40 ms` attack & subtle vibrato.
- `synth_soft_bell_pluck(freq: float, duration: float = 0.38, sample_rate: int = 44100) -> np.ndarray` — Gentle muted sine/bell answering pluck.
- `synth_warm_minor_pad(chord_freqs: tuple[float, ...] | list[float], duration: float, start_cutoff_hz: float = 550.0, end_cutoff_hz: float = 1350.0, sample_rate: int = 44100) -> np.ndarray` — Lush minor 7th / sus4 chord pad with slow LP sweep & soft chorus.

### Evening Bike Ride
- `synth_epiano_chord(chord_freqs: tuple[float, ...] | list[float], duration: float, cutoff_hz: float = 2400.0, sample_rate: int = 44100) -> np.ndarray` — Warm Rhodes-style electric piano chord.
- `synth_chill_lead(freq: float, duration: float, slide_from_freq: Optional[float] = None, vibrato_hz: float = 4.6, vibrato_depth: float = 0.005, sample_rate: int = 44100) -> np.ndarray` — Smooth sine-triangle lead with portamento & soft vibrato.
- `synth_analog_strings(freqs: tuple[float, ...] | list[float], duration: float, cutoff_hz: float = 2000.0, sample_rate: int = 44100) -> np.ndarray` — 4-voice detuned sawtooth string ensemble (`110 ms` attack, `250 ms` release) + `effect_stereo_chorus`.
- `synth_marimba_xylophone(freq: float, duration: float = 0.45, brightness: float = 0.35, sample_rate: int = 44100) -> np.ndarray` — Percussive wooden mallet pluck (4:1/3:1 overtones + `4 ms` mallet knock).
- `synth_80s_polysynth(freqs: tuple[float, ...] | list[float], duration: float, velocity: float = 0.88, sample_rate: int = 44100) -> np.ndarray` — Juno/Oberheim PWM + sub-osc polysynth with velocity LP bloom & `effect_stereo_chorus`.

### Agro Phonk
- `synth_grungy_cowbell_saw(freq: float, duration: float = 0.24, drive: float = 5.2, sample_rate: int = 44100) -> np.ndarray` — Heavily distorted bandpass-grit 808 cowbell + octave-down saw riff.
- `synth_beepy_glitch_lead(freq: float, duration: float = 0.18, glitch_semitones: float = 0.0, glitch_at: float = 0.42, sample_rate: int = 44100) -> np.ndarray` — High-octave narrow pulse/square lead with rapid mid-note upward pitch-shift glitch snaps.
- `synth_buzzy_portamento(note_events: list[tuple[int, int, float, float]], total_samples: int, glide_ms: float = 88.0, drive: float = 2.7, sample_rate: int = 44100) -> np.ndarray` — Thick unison stack (detuned saws + PWM square + sub) with smooth continuous portamento glides.
- `synth_chorus_chop_voice(freq: float, duration: float, sample_rate: int = 44100) -> np.ndarray` — Brassy formant synth-chop voice built for pitch-up / time-compressed chorus hooks.
- `synth_baile_vocal_chop(freq: float, duration: float = 0.22, vowel: str = 'ah', *, pitch_scoop_st: float = -3.0, scoop_ms: float = 28.0, vibrato_hz: float = 5.4, vibrato_depth: float = 0.004, breathiness: float = 0.14, drive: float = 1.65, seed: int = 5501, sample_rate: int = 44100) -> np.ndarray` — Parallel `F1/F2/F3` resonant vowel-formant vocal chop synthesizer (`"ah"`, `"eh"`, `"oh"`, `"ee"`) with glottal pulse excitation, aspiration noise, and smooth pitch-scoop attack for percussive Brazilian phonk hooks.
- `morphing_synth_voice(freq: float, duration: float = 0.65, *, pitch_bend_st: float = -1.5, bend_curve: float = 1.6, start_cutoff_hz: float = 3400.0, end_cutoff_hz: float = 920.0, resonance_q: float = 3.2, end_drive: float = 2.8, end_bitcrush_bits: int = 6, end_decimate: int = 3, bitcrush_mix: float = 0.42, morph_curve: float = 1.35, attack_s: float = 0.008, release_s: float = 0.065, seed: int = 6101, sample_rate: int = 44100) -> np.ndarray` — Continuously morphs timbre and pitch across each note's duration from a thin glassy sine/bell ping attack into a saturated resonant bandpass-swept saw/PWM rasp with optional downward pitch bend (`-1` to `-3 st`) and bitcrushed grit tail.

### Organic Rock / Metal & Classical Physical Guitar (`synth.py`)
- `synth_metal_guitar(freq: float, duration: float = 0.28, articulation: str = 'open', *, pick_direction: str = 'down', velocity: float = 1.0, chord_mode: str = 'power', slide_to_freq: Optional[float] = None, slide_semitones: float = -2.0, bend_semitones: float = 0.0, vibrato_hz: float = 5.8, vibrato_depth: float = 0.0, harmonic_mult: float = 3.0, seed: int = 4101, sample_rate: int = 44100) -> np.ndarray` — Keyswitch-driven period-vectorized Karplus-Strong waveguide metal guitar & power-chord voice supporting `"mute"` (tight palm-muted chug), `"open"` (ringing root+5th+octave power chord), `"accent"` (hard down-pick transient w/ pitch settle), `"pinch"` (harmonic squeal + vibrato), `"slide"` (continuous fret slide), bends, and down/up pick-direction micro-timbre variation.
- `synth_nylon_guitar(freq: float, duration: float = 1.1, *, velocity: float = 0.85, pluck_pos: float = 0.24, warmth: float = 0.72, body_resonance: float = 0.45, seed: int = 7301, sample_rate: int = 44100) -> np.ndarray` — Warm classical nylon-string guitar physical/harmonic model blending a mellow soundhole-plucked Karplus-Strong waveguide, damped nylon overtones with `+5.5 cent` finger-release pitch settle, soft fingertip flesh/nail transient, and parallel hollow cedar/spruce body cavity resonances (`112 Hz` Helmholtz air mode, `205 Hz` top-plate mode, `420 Hz` bloom).

---

## 7. Ogg Vorbis Audio I/O (`audio_io.py`)

Default quality: `OGG_QUALITY = 6.0` (`ffmpeg -c:a libvorbis -q:a 6`, `44100 Hz` stereo).

- `write_ogg(path: Path, audio: np.ndarray, sample_rate: int = 44100, quality: float = 6.0) -> Path` — Pipes float32 stereo PCM directly into `ffmpeg` `libvorbis`.
- `load_audio_stereo_int16(path: Path, sample_rate: int = 44100) -> tuple[np.ndarray, int]` — Decodes `.ogg` (or `.wav`) to contiguous `(N, 2)` `int16` stereo PCM for Pygame playback.
- `load_audio_stereo_and_mono(path: Path, sample_rate: int = 44100) -> tuple[np.ndarray, np.ndarray, int]` — Returns `(stereo_int16, mono_float32, sample_rate)` for visualizers & stem RMS readers.
- `probe_audio_duration(path: Path) -> float` — Reads duration via `ffprobe` (with decode fallback).
- `convert_wav_to_ogg(wav_path: Path, ogg_path: Path | None = None, sample_rate: int = 44100, quality: float = 6.0, remove_wav: bool = True) -> tuple[Path, int, int]` — Converts a single WAV to OGG, verifies duration, and optionally removes the WAV.
- `convert_wavs_to_ogg(output_root: Path = OUTPUT_ROOT, quality: float = 6.0, remove_wav: bool = True, verbose: bool = True) -> dict[str, object]` — Batch-converts `output/*/*.wav` to `.ogg` and updates `arrangement_map.json` `"audio_file"` to `"master.ogg"`.

---

## 8. Groovebox Engine Primitives (`groovebox.py`, GPL-3.0-or-later)

Hardware-style deterministic groovebox sequencer, scene-morphing automation, and harmony lock:

- `StepEvent(step: int, note_or_fn: Any, velocity: float = 1.0, prob: float = 1.0, ratchet: int = 1, pan: float = 0.0, duration_steps: float = 1.0, condition: Optional[str] = None)` — 16th-note step trigger with probability (`0..1`), Elektron/Maschine bar conditions (`"1:2"`, `"2:2"`, `"4:4"`, `"fill"`, `"not_fill"`), and clean velocity-decayed ratcheting (`1.0 -> 0.55` with `1.5 ms / 2.5 ms` anti-click micro-fades).
- `humanize_grid(steps, samples_per_bar, steps_per_bar=16, swing=0.54, jitter_ms=3.5, velocity_accents=None, seed=2001, sample_rate=44100) -> list[tuple[int, float]]` — Applies MPC-style swing (`0.50–0.62`), deterministic `±jitter_ms` micro-timing, and 16th-note velocity accent templates.
- `render_step_sequence(events, samples_per_bar, bars=1, steps_per_bar=16, *, swing=0.50, jitter_ms=0.0, velocity_accents=None, voice_fn=None, fill_bars=None, bar_offset=0, seed=1001, sample_rate=44100) -> np.ndarray` — Renders `StepEvent` patterns into sample-accurate stereo buffers with condition gating, probability, ratcheting, and swing.
- `render_choke_group(events, total_samples, choke_fade_ms=4.5, sample_rate=44100) -> np.ndarray` — Mutual-exclusion voice allocator for `(start_sample, audio_array, gain[, pan])` events (open/closed hats, overlapping stabs) truncating previous ringing voices with a smooth `3–6 ms` cosine anti-click crossfade.
- `VelocityRoundRobinVoice(source, *, layers=4, pitch_cents=10.0, lpf_min_hz=2400.0, lpf_max_hz=16500.0, transient_snap=0.25, scale_amplitude=False, seed=3001, sample_rate=44100)` — Deterministic sample/synth wrapper (`hit()` / `__call__()`) cycling subtle `±10 cents` pitch micro-drift, velocity-coupled LP filter brightness, and transient snap to eliminate machine-gun repeats.
- `euclidean_pattern(pulses, steps=16, rotation=0, *, note_or_fn=None, velocity=1.0, accent_first=1.0, prob=1.0, ratchet=1, pan=0.0, duration_steps=1.0, condition=None) -> list[int] | list[StepEvent]` — Bjorklund maximally-even Euclidean pulse distributor (`E(5, 16)`, `E(7, 16)`, `E(3, 8)`) returning step indices or `StepEvent` lists.
- `eval_step_condition(condition, bar_index, is_fill=False) -> bool` — Evaluates Elektron/Maschine bar conditions (`"A:B"`, `"!A:B"`, `"fill"`, `"not_fill"`, `"always"`).
- `PatternMutator(*, steps_per_bar=16, harmony=None, seed=4001)` — Motif mutation engine (`invert_tail`, `octave_scatter`, `syncopate_shift`, `evolve_pattern`) automatically evolving 1–2 bar riffs into 4th/8th-bar turnaround fills and switchups.
- `LockState(name, track_gains, lpf_hz=18000.0, hpf_hz=25.0, reverb_wet=0.0, drive=1.0, delay_wet=0.0, speaker_mode=None)` — Performance scene snapshot holding per-track gains/mutes and bus FX parameters.
- `morph_states(state_a: LockState, state_b: LockState, total_samples: int, curve: str = 'cosine') -> dict[str, Any]` — Generates exact per-sample automation curves (`track_gains`, exponential `lpf_hz`/`hpf_hz`, `reverb_wet`, `drive`, `delay_wet`, `weight`).
- `apply_state_morph(stems, state_a, state_b, start_sample, end_sample, *, curve='cosine', bus_tracks=None, sample_rate=44100) -> np.ndarray` — Applies `LockState` track gain morphs, speaker-flavor crossfade, swept LPF/HPF, drive ramp, and stereo reverb swell across a multi-track section.
- `ChordSpan` & `HarmonyTrack` (`from_progression`, `chord_at(bar)`, `snap_to_harmony(midi_note, bar, mode='chord_or_scale')`, `harmonize_interval(midi_note, bar, semitones=7)`) — Bar-indexed chord/scale lock engine preventing clashing notes across section and chord boundaries.
- `sync_lfo(total_samples, samples_per_bar, rate_schedule='1/8', *, shape='sine', bipolar=False, phase_offset=0.0, seed=5001) -> np.ndarray` — Sample-accurate, phase-continuous tempo-synced LFO modulation matrix (`[0.0, 1.0]` or `[-1.0, 1.0]`) driven by bar-scheduled musical divisions (`"1/2"`, `"1/4"`, `"1/8"`, `"1/8T"`, `"1/16"`, `"1/32"`, etc.) and shapes (`"sine"`, `"triangle"`, `"saw_down"`, `"sample_and_hold"`).
- `render_note_repeat(source, samples_per_bar, rate_stages=((4.0, '1/4'), (4.0, '1/8'), (4.0, '1/8T'), (2.0, '1/16'), (2.0, '1/32')), *, velocity_start=0.48, velocity_end=1.0, velocity_curve='exp', pan=0.0, pan_spread=0.0, fade_in_ms=1.2, fade_out_ms=2.5, voice_fn=None, sample_rate=44100) -> np.ndarray` — MPC note-repeat rate-ramp engine rendering accelerating or decelerating bursts across multi-beat spans with customizable velocity swell curves and anti-click micro-fades.
- `PhraseSlot` & `CallResponseSequencer(samples_per_bar, *, call_beats=3.5, rest_after_call_beats=0.5, response_beats=3.5, rest_after_response_beats=0.5, beats_per_bar=4, crossfade_ms=4.0, sample_rate=44100)` — Non-overlapping A/B phrase alternator (`build_schedule`, `build_masks`, `render_alternation`) scheduling `Voice A` call -> explicit rest/breath -> `Voice B` answer so heavy bass layers trade blows cleanly without clashing.
- `ArticulationVoice(voice_fn=synth_metal_guitar, *, default_articulation='open', chord_mode='power', alternate_picking=True, force_down_on_accent=True, tuning_cents=0.0, micro_detune_cents=2.0, seed=4101, sample_rate=44100)` — Keyswitch-driven guitar voice wrapper (`play`, `reset`, `__call__`) supporting per-step articulation tags (`"mute"`, `"open"`, `"accent"`, `"pinch"`, `"slide"`), alternating down/up pick tracking (forcing down-pick on accents), subtle double-track tuning offsets, and deterministic RNG seeding.
- `DoubleKickHit` & `DoubleKickEngine(kick_source, *, left_vel_ratio=0.91, left_pitch_cents=-14.0, left_lpf_hz=10800.0, rapid_threshold_ms=135.0, stamina_drift_ms=2.4, stamina_vel_drop=0.08, duck_fade_ms=7.5, duck_low_hz=160.0, seed=6101, sample_rate=44100)` — Alternating Right/Left double-bass pedal engine (`plan_hits`, `render_hits`, `render_grid`) modeling R/L beater velocity & pitch/timbre asymmetry, cumulative stamina micro-timing drift on rapid 16th/32nd runs, and `< 160 Hz` low-end tail self-ducking so fast double-kick bursts stay punchy and articulate.
- `MeterBar` & `OddMeterSequencer(samples_per_beat, meter_cycle=((4, 4), (4, 4), (4, 4), (7, 8)), *, half_time=False, sample_rate=44100)` — Mixed-meter riff sequencer (`schedule_bars`, `step_to_sample`, `step_duration_s`, `lock_kick_to_riff`, `half_time_backbeat_samples`, `render_riff`, `set_half_time`, `with_half_time`) supporting exact integer mixed-meter cycles (e.g. `3x 4/4 + 7/8`), 1:1 guitar-to-kick lock helpers, and instant half-time breakdown switching (doubling step spans and shifting snare backbeats to Beat 3).
- `CARIOCA_TIMING_OFFSETS_MS`, `CARIOCA_VELOCITY_ACCENTS`, & `carioca_groove_pocket(steps, samples_per_bar, *, steps_per_bar=16, intensity=1.0, jitter_ms=1.8, timing_offsets_ms=None, velocity_accents=None, seed=2501, sample_rate=44100) -> list[tuple[int, float]]` — Asymmetric Brazilian funk 16th-note micro-timing groove pocket pushing syncopated *tamborzão* hits (`1a`, `2&`, `3a`, `4&`) slightly early while laying back ghost bounces with authentic velocity accent curves.
- `GlideBassNote` & `GlideBassSequencer(samples_per_bar, *, steps_per_bar=16, default_glide_ms=32.0, punch_hz=92.0, punch_ms=18.0, sub_cutoff_hz=115.0, harmonics_mix=0.14, drive=1.25, sample_rate=44100)` — Continuous phase-accurate pitch-gliding 808 & funk sub-bass sequencer (`build_pitch_and_env`, `render_sub`, `render_mid_growl`, `render`) with per-step `glide_ms` portamento ramps, upward/downward octave/fifth scoop envelopes (`+12 st` / `+7 st` / `-7 st`), zero inter-note clicks, strict mono `< 115 Hz` sub, and phase-locked `120–550 Hz` saturated mid-growl.
- `chop_gate_pattern(audio_or_notes, samples_per_bar, gate_steps=(1, 0, 1, 1, ...), *, bars=1, steps_per_bar=16, duty_cycle=0.74, attack_ms=3.0, release_ms=8.0, swing_intensity=0.75, vowel_cycle=('ah', 'eh', 'oh', 'ee'), pitch_scoop_st=-3.0, drive=1.6, seed=5501, sample_rate=44100) -> np.ndarray` — Dual-mode rhythmic gate slicer & vocal-formant chop generator: slices existing audio buffers with click-free Carioca-swung gates OR synthesizes percussive `synth_baile_vocal_chop` hooks directly from note events.
- `PercussionBreakSpec` & `PercussionBreakBuilder(samples_per_bar, *, root_hz=392.0, harmony=None, fade_ms=12.0, seed=5701, sample_rate=44100)` — Automated 2-to-4 bar DJ drum-break cutout builder (`build_break_fill`, `apply_break`) stripping bass and chords smoothly down to pure *tamborzão* + *cuíca*/*agogô* + hype vocal chop fills before the drop slams back in.
- `EnvelopeMorphMacro(samples_per_bar, *, cutoff_range=(320.0, 920.0), drive_range=(1.45, 3.25), grit_range=(0.04, 0.42), width_range=(0.85, 1.42), seed=6301, sample_rate=44100)` — Synchronized multi-parameter 4-to-16 bar macro automation engine (`generate`, `apply`) producing phase-aligned `cutoff_hz`, `drive`, `bitcrush_grit`, and `stereo_width` curves (`"tension"`, `"ramp"`, `"arch"`, `"pulse"`, `"decay"`) so repeating dark patterns evolve menacingly while keeping lows mono.
- `ChopBassNote` & `ChopBassSequencer(samples_per_bar, *, steps_per_bar=16, default_gate_gap_ms=28.0, punch_hz=96.0, punch_ms=16.0, sub_cutoff_hz=115.0, mid_hp_hz=120.0, mid_lp_hz=750.0, base_drive=2.8, detune_cents=8.5, seed=6201, sample_rate=44100)` — Surgical choppy dark phonk synth bass engine (`render_sub`, `render_mid_growl`, `render`) combining strictly mono `< 115 Hz` sub punches, saturated `120–750 Hz` synth-bass stabs, explicit dead-stop inter-note silence gaps (`gate_gap_ms` `15–45 ms`), per-step end-of-note cutoff/drive/pitch-snarl morphs, and optional `EnvelopeMorphMacro` integration.
