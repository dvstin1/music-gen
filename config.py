# copyright 2026 Dustin Massop, License: GPLv2
"""Global musical constants, exact sample-grid helpers, and F minor scale tables."""

from __future__ import annotations

from pathlib import Path

# Core audio & musical parameters
SAMPLE_RATE: int = 44100
BPM: int = 130
BEATS_PER_BAR: int = 4
TOTAL_BARS: int = 160
ROOT_NOTE: str = "F"
SCALE: str = "natural_minor"

# Strict integer sample-accurate timing constants
SAMPLES_PER_BEAT: int = int(SAMPLE_RATE * 60 / BPM)
SAMPLES_PER_BAR: int = SAMPLES_PER_BEAT * BEATS_PER_BAR
TOTAL_SAMPLES: int = SAMPLES_PER_BAR * TOTAL_BARS
TOTAL_DURATION_SECONDS: float = TOTAL_SAMPLES / SAMPLE_RATE

# Named arrangement tracks (fixed display & render order)
TRACK_NAMES: tuple[str, ...] = (
    "kick_snare",
    "perc_hats",
    "bass_808",
    "cowbell_lead",
    "atmosphere_arp",
)

# Output locations
PROJECT_ROOT: Path = Path(__file__).resolve().parent
OUTPUT_DIR: Path = PROJECT_ROOT / "output"
MASTER_WAV_PATH: Path = OUTPUT_DIR / "master.wav"
ARRANGEMENT_MAP_PATH: Path = OUTPUT_DIR / "arrangement_map.json"

# Semitone mapping relative to C
_NOTE_OFFSETS: dict[str, int] = {
    "C": 0,
    "C#": 1,
    "Db": 1,
    "D": 2,
    "D#": 3,
    "Eb": 3,
    "E": 4,
    "F": 5,
    "F#": 6,
    "Gb": 6,
    "G": 7,
    "G#": 8,
    "Ab": 8,
    "A": 9,
    "A#": 10,
    "Bb": 10,
    "B": 11,
}

# F natural minor notes (F, G, Ab, Bb, C, Db, Eb)
F_MINOR_NOTES: tuple[str, ...] = ("F", "G", "Ab", "Bb", "C", "Db", "Eb")
NATURAL_MINOR_INTERVALS: tuple[int, ...] = (0, 2, 3, 5, 7, 8, 10)


def note_to_midi(note_name: str) -> int:
    """Convert a scientific pitch name (e.g. 'F1', 'Ab4', 'C#5') to MIDI note number."""
    cleaned = note_name.strip()
    if len(cleaned) < 2:
        raise ValueError(f"Invalid note name: {note_name!r}")

    if cleaned[1] in ("#", "b"):
        pitch_class = cleaned[:2]
        octave_str = cleaned[2:]
    else:
        pitch_class = cleaned[:1]
        octave_str = cleaned[1:]

    pitch_key = pitch_class[0].upper() + pitch_class[1:]
    if pitch_key not in _NOTE_OFFSETS:
        raise ValueError(f"Unknown pitch class in note: {note_name!r}")

    try:
        octave = int(octave_str)
    except ValueError as exc:
        raise ValueError(f"Invalid octave in note: {note_name!r}") from exc

    return (octave + 1) * 12 + _NOTE_OFFSETS[pitch_key]


def midi_to_freq(midi_note: float) -> float:
    """Convert a MIDI note number to frequency in Hz (A4 = 440 Hz)."""
    return float(440.0 * (2.0 ** ((midi_note - 69.0) / 12.0)))


def note_to_freq(note_name: str) -> float:
    """Convert a note name (e.g. 'F4', 'Ab2') directly to frequency in Hz."""
    return midi_to_freq(note_to_midi(note_name))


def _build_f_minor_scale_table(
    min_octave: int = 1, max_octave: int = 6
) -> dict[str, float]:
    """Build an F natural minor frequency lookup table across octaves 1-6."""
    table: dict[str, float] = {}
    for octave in range(min_octave, max_octave + 1):
        for note in F_MINOR_NOTES:
            key = f"{note}{octave}"
            table[key] = note_to_freq(key)
    return table


F_MINOR_SCALE: dict[str, float] = _build_f_minor_scale_table(1, 6)


def scale_freq(degree: int, octave: int = 4) -> float:
    """Return frequency for a 1-indexed F natural minor scale degree at the given octave."""
    zero_based = degree - 1
    octave_shift, idx = divmod(zero_based, len(F_MINOR_NOTES))
    note = F_MINOR_NOTES[idx]
    target_octave = octave + octave_shift
    key = f"{note}{target_octave}"
    if key in F_MINOR_SCALE:
        return F_MINOR_SCALE[key]
    return note_to_freq(key)


def step_to_sample(step: int, steps_per_bar: int = 16) -> int:
    """Convert a grid step offset to an exact integer sample position without drift."""
    return (step * SAMPLES_PER_BAR) // steps_per_bar


def bar_to_sample(bar_index: int) -> int:
    """Convert a 0-based bar index to its exact starting sample."""
    return bar_index * SAMPLES_PER_BAR


def bar_to_seconds(bar_index: int) -> float:
    """Convert a 0-based bar index to its exact timestamp in seconds."""
    return bar_to_sample(bar_index) / SAMPLE_RATE


def seconds_to_bar(seconds: float) -> int:
    """Convert a timestamp in seconds to a 1-based bar number clamped to [1, TOTAL_BARS]."""
    sample = int(max(0.0, seconds) * SAMPLE_RATE)
    bar_one_based = (sample // SAMPLES_PER_BAR) + 1
    return max(1, min(TOTAL_BARS, bar_one_based))


def format_timestamp(seconds: float) -> str:
    """Format seconds as MM:SS."""
    total_secs = max(0, int(seconds))
    minutes, secs = divmod(total_secs, 60)
    return f"{minutes:02d}:{secs:02d}"
