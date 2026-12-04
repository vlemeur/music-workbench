"""Ground truth for the C2 bench tasks (transcription, chords).

GT sources, per dataset (both datasets are CC BY-NC-SA: ids + hashes only are
committed, files stay under .cache/eval/):

- MAESTRO v3.0.0: the official MIDI files (maestro-v3.0.0-midi.zip, fetched per
  excerpt by scripts/download_eval_data.py --with-midi) are the transcription
  GT. MAESTRO is piano solo, so every note maps to a keyboard MT3 group. The
  excerpt window (provenance.json "start_s") is applied: GT notes are shifted
  by -start_s and clipped to [0, excerpt_seconds].
- MoisesDB v0.1: NO MIDI ground truth exists in the public v0.1 release (only
  per-stem audio + data.json). Transcription cells on MoisesDB are therefore
  N/A-GT and skipped (documented ECART in docs/bench/transcription.md), never
  scored against a fabricated reference.

Chord GT (task "chords"): neither dataset ships chord annotations. The GT is
DERIVED from the MAESTRO MIDI (see ``chords_from_midi_notes``) — a documented
ECART, not a human annotation; CSR numbers on it are relative comparisons
between backends, not absolute chord-recognition scores.

Instrument labels use the MuScriptor MT3_FULL_PLUS group names (35 groups), the
same vocabulary as transcription.STEM_TO_MT3_GROUPS, so the multi-F1 compares
like with like. GM program -> MT3 group table below is written range by range,
each justified; validated against MT3_FULL_PLUS_GROUP_NAMES by
tests/test_bench_gt.py (slow part skipped without the muscriptor extra).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from music_workbench.bench.manifest import Excerpt
from music_workbench.bench.registry import EVAL_DATA_DIR
from music_workbench.transcription.models import Note

# GM program number (0-127, as in pretty_midi's instrument.program) -> MT3 group.
# Ranges follow the GM 1.0 spec; within a range the MT3 group is identical
# because MT3's 35 groups are coarser than GM's 128 programs. MAESTRO (piano
# solo) only ever hits 0-7; the rest of the table exists so an unexpected
# program fails loudly (see gm_program_to_mt3_group) instead of mislabeling.
GM_PROGRAM_TO_MT3_GROUP: dict[int, str] = {
    # keyboards: grand/bright/honky-tonk are acoustic pianos; electric grand,
    # Rhodes and DX are electric pianos; harpsichord/celesta are pitched
    # percussion (MT3 has no harpsichord group)
    **{p: "acoustic_piano" for p in (0, 1, 3)},
    **{p: "electric_piano" for p in (2, 4, 5)},
    **{p: "chromatic_percussion" for p in (6, 7)},
    **{p: "chromatic_percussion" for p in range(8, 16)},  # glockenspiel..steel drums
    **{p: "organ" for p in range(16, 24)},  # drawbar..pipe organs
    **{p: "acoustic_guitar" for p in (24, 25)},  # nylon / steel-string
    **{p: "clean_electric_guitar" for p in (26, 27, 28)},  # jazz/clean/muted
    **{p: "distorted_electric_guitar" for p in (29, 30, 31)},  # overdriven..harmonics
    32: "acoustic_bass",
    **{p: "electric_bass" for p in range(33, 40)},  # fingered..synth bass
    40: "violin",
    41: "viola",
    42: "cello",
    43: "contrabass",
    **{p: "string_ensemble" for p in (44, 45, 48, 49, 50)},  # tremolo..ensembles
    46: "orchestral_harp",  # harp has its own MT3 group
    47: "timpani",  # timpani has its own MT3 group
    51: "synth_strings",
    **{p: "voice" for p in (52, 53, 54)},  # choir / oohs / synth voice
    55: "orchestra_hit",
    56: "trumpet",
    57: "trombone",
    58: "tuba",
    59: "brass_section",  # muted trumpet -> generic brass
    60: "french_horn",
    **{p: "brass_section" for p in (61, 62, 63)},  # brass section / synth brass
    64: "soprano_and_alto_sax",
    65: "soprano_and_alto_sax",
    66: "tenor_sax",
    67: "baritone_sax",
    68: "oboe",
    69: "english_horn",
    70: "bassoon",
    71: "clarinet",
    **{p: "flutes" for p in range(72, 80)},  # piccolo..ocarina (GM wind pipes)
    **{p: "synth_lead" for p in range(80, 88)},  # synth lead family
    **{p: "synth_pad" for p in range(88, 96)},  # synth pad family
    **{p: "synth_pad" for p in range(96, 104)},  # sustained synth FX -> closest group
    **{p: "chromatic_percussion" for p in range(112, 120)},  # tinkle bell..agogo
}


def gm_program_to_mt3_group(program: int, is_drum: bool = False) -> str:
    """MT3 group for a GM program; drums (channel 10) always map to "drums"."""
    if is_drum:
        return "drums"
    try:
        return GM_PROGRAM_TO_MT3_GROUP[program]
    except KeyError:
        raise ValueError(
            f"No MT3 group for GM program {program}; extend GM_PROGRAM_TO_MT3_GROUP "
            "(justified entry) in bench/gt.py"
        ) from None


# URMP instrument abbreviations (URMP_doc.pdf Table 2) -> MT3 group. One line
# per instrument, justified: MT3's 35 groups are the app taxonomy, so the GT
# instrument label and the conditioning groups live in the same vocabulary and
# the multi-F1 compares like with like.
URMP_INSTRUMENT_TO_MT3_GROUP: dict[str, str] = {
    "vn": "violin",  # violin has its own MT3 group
    "va": "viola",  # viola has its own MT3 group
    "vc": "cello",  # cello has its own MT3 group
    "db": "contrabass",  # double bass has its own MT3 group
    "fl": "flutes",  # flute folds into the flutes group (piccolo..ocarina)
    "ob": "oboe",  # oboe has its own group
    "cl": "clarinet",  # clarinet has its own group
    # URMP saxophones are alto saxophones; MT3 has no alto-only group, the
    # soprano_and_alto_sax bucket is the honest one
    "sax": "soprano_and_alto_sax",
    "bn": "bassoon",  # bassoon has its own group
    "tpt": "trumpet",  # trumpet has its own group
    "hn": "french_horn",  # horn has its own group
    "tbn": "trombone",  # trombone has its own group
    "tba": "tuba",  # tuba has its own group
}

# URMP instrument -> which of the 6 BS-RoFormer output stems is expected to
# carry it. The 6-stem model (vocals/drums/bass/guitar/piano/other) has no
# chamber strings/winds/brass stems: every URMP instrument honestly lands in
# the residual "other" stem (same convention as stem_mapping.py for MoisesDB
# "percussion"). Double bass goes to "other" too, NOT "bass": the model's
# "bass" stem is trained on (electric) bass guitar, folding double bass in
# would be a lazy mapping that fabricates numbers.
URMP_INSTRUMENT_TO_STEM: dict[str, str] = {instr: "other" for instr in URMP_INSTRUMENT_TO_MT3_GROUP}


def urmp_excerpt_dir(excerpt: Excerpt, eval_root: Path = EVAL_DATA_DIR) -> Path:
    return eval_root / "urmp" / excerpt.source_id


def _hz_to_midi_pitch(hz: float) -> int:
    import math

    return int(round(69.0 + 12.0 * math.log2(hz / 440.0)))


def urmp_tracks(excerpt: Excerpt, eval_root: Path = EVAL_DATA_DIR) -> list[dict[str, Any]]:
    """The URMP piece's tracks: [{n, instrument, mt3_group, stem_wav, notes_txt}].

    The oracle stem (stem_<n>_<instr>.wav) is the real isolated recording,
    cut with the same window as the mix (download script) — time-aligned by
    construction. The notes file is the full-piece GT for that track.
    """
    directory = urmp_excerpt_dir(excerpt, eval_root)
    prov = json.loads((directory / "provenance.json").read_text(encoding="utf-8"))
    tracks = []
    for t in prov.get("tracks", []):
        n, instr = int(t["n"]), str(t["instrument"])
        if instr not in URMP_INSTRUMENT_TO_MT3_GROUP:
            raise ValueError(
                f"Unknown URMP instrument {instr!r} in {excerpt.id}; extend "
                "URMP_INSTRUMENT_TO_MT3_GROUP (justified entry) in bench/gt.py"
            )
        stem = directory / f"stem_{n}_{instr}.wav"
        notes = directory / f"Notes_{n}_{instr}_{excerpt.source_id}.txt"
        tracks.append(
            {
                "n": n,
                "instrument": instr,
                "mt3_group": URMP_INSTRUMENT_TO_MT3_GROUP[instr],
                "stem_wav": stem,
                "notes_txt": notes,
                "has_stem": stem.exists(),
                "has_notes": notes.exists(),
            }
        )
    if not tracks:
        raise FileNotFoundError(
            f"No URMP tracks in provenance under {directory}. "
            "Re-run scripts/download_eval_data.py --dataset urmp (stems are extracted now)."
        )
    return tracks


def _parse_notes_file(path: Path, group: str, start_s: float, seconds: float) -> list[Note]:
    """Parse one Notes_n_instr_*.txt (onset s / pitch Hz / duration s), window-shifted."""
    notes: list[Note] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) < 3:
            continue
        onset_s, pitch_hz, duration = float(parts[0]), float(parts[1]), float(parts[2])
        if pitch_hz <= 0 or duration <= 0:
            continue  # silent frame marker / degenerate zero-duration note
        onset, offset = onset_s - start_s, onset_s + duration - start_s
        if offset <= 0.0 or onset >= seconds:
            continue
        notes.append(
            Note(
                pitch=_hz_to_midi_pitch(pitch_hz),
                onset=max(0.0, onset),
                offset=min(seconds, offset),
                instrument=group,
                velocity=None,
            )
        )
    notes.sort(key=lambda n: (n.onset, n.pitch))
    return notes


def urmp_track_notes(excerpt: Excerpt, track_n: int, eval_root: Path = EVAL_DATA_DIR) -> list[Note]:
    """GT notes of ONE URMP track (the oracle-stem cell's GT, aligned by construction)."""
    start_s, seconds = _excerpt_window(excerpt, eval_root)
    for t in urmp_tracks(excerpt, eval_root):
        if t["n"] == track_n:
            if not t["has_notes"]:
                raise FileNotFoundError(f"missing GT notes file {t['notes_txt']}")
            return _parse_notes_file(t["notes_txt"], t["mt3_group"], start_s, seconds)
    raise ValueError(f"track {track_n} not in {excerpt.id}")


def urmp_gt_notes(excerpt: Excerpt, eval_root: Path = EVAL_DATA_DIR) -> list[Note]:
    """URMP GT: all per-track note annotations merged (mix cells' GT)."""
    directory = urmp_excerpt_dir(excerpt, eval_root)
    note_files = sorted(directory.glob("Notes_*_*.txt"))
    if not note_files:
        raise FileNotFoundError(
            f"No URMP Notes_*.txt under {directory}. "
            "Run scripts/download_eval_data.py --dataset urmp first."
        )
    start_s, seconds = _excerpt_window(excerpt, eval_root)
    notes: list[Note] = []
    for path in note_files:
        # Notes_n_instr_NN_Piece.txt -> instr is the middle token
        instr = path.name.split("_")[2]
        group = URMP_INSTRUMENT_TO_MT3_GROUP.get(instr)
        if group is None:
            raise ValueError(
                f"Unknown URMP instrument {instr!r} in {path.name}; extend "
                "URMP_INSTRUMENT_TO_MT3_GROUP (justified entry) in bench/gt.py"
            )
        notes.extend(_parse_notes_file(path, group, start_s, seconds))
    notes.sort(key=lambda n: (n.onset, n.pitch))
    return notes


def maestro_midi_relpath(excerpt: Excerpt, eval_root: Path = EVAL_DATA_DIR) -> str:
    """Real path of the MAESTRO MIDI file inside the midi zip, from the official
    metadata (maestro-v3.0.0.json maps audio_filename -> midi_filename; the MIDI
    files use the .midi extension, NOT the .mid guess)."""
    meta_path = eval_root / "maestro" / "maestro-v3.0.0.json"
    if not meta_path.exists():
        raise FileNotFoundError(
            f"MAESTRO metadata missing at {meta_path} — run "
            "scripts/download_eval_data.py --dataset maestro first."
        )
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    audio = meta["audio_filename"]
    midis = meta["midi_filename"]
    hit = next((i for i, v in audio.items() if v == excerpt.source_id), None)
    if hit is None:
        raise ValueError(f"audio_filename {excerpt.source_id!r} not in MAESTRO metadata")
    return str(midis[hit])


def maestro_midi_path(excerpt: Excerpt, eval_root: Path = EVAL_DATA_DIR) -> Path:
    """Path of the official MAESTRO MIDI file for one excerpt (fetched with --with-midi).

    Same relative layout as the audio files: <eval>/maestro/midi/<year>/<name>.midi.
    """
    return eval_root / "maestro" / "midi" / maestro_midi_relpath(excerpt, eval_root)


def _excerpt_window(excerpt: Excerpt, eval_root: Path) -> tuple[float, float]:
    """(start_s, seconds) of the excerpt cut, from the excerpt's provenance.json."""
    from music_workbench.bench.separation import excerpt_dir

    prov = json.loads((excerpt_dir(excerpt, eval_root) / "provenance.json").read_text())
    return float(prov["start_s"]), float(prov["seconds"])


def transcription_gt(excerpt: Excerpt, eval_root: Path = EVAL_DATA_DIR) -> list[Note] | None:
    """GT notes for one excerpt, in the excerpt time frame (0 = excerpt start).

    Returns None when the dataset has no MIDI GT (MoisesDB v0.1): the cell is
    N/A-GT, never scored.
    """
    if excerpt.dataset == "urmp":
        return urmp_gt_notes(excerpt, eval_root)
    if excerpt.dataset != "maestro":
        return None  # MoisesDB v0.1 ships no MIDI (documented ECART)
    import pretty_midi

    midi_path = maestro_midi_path(excerpt, eval_root)
    if not midi_path.exists():
        raise FileNotFoundError(
            f"MAESTRO MIDI missing at {midi_path}. "
            "Run scripts/download_eval_data.py --dataset maestro --with-midi first."
        )
    start_s, seconds = _excerpt_window(excerpt, eval_root)
    pm = pretty_midi.PrettyMIDI(str(midi_path))
    notes: list[Note] = []
    for instrument in pm.instruments:
        group = gm_program_to_mt3_group(instrument.program, is_drum=instrument.is_drum)
        for n in instrument.notes:
            onset, offset = n.start - start_s, n.end - start_s
            if offset <= 0.0 or onset >= seconds:
                continue  # outside the excerpt window
            notes.append(
                Note(
                    pitch=int(n.pitch),
                    onset=max(0.0, onset),
                    offset=min(seconds, offset),
                    instrument=group,
                    velocity=int(n.velocity) if n.velocity is not None else None,
                )
            )
    notes.sort(key=lambda n: (n.onset, n.pitch))
    return notes


# ---------------------------------------------------------------------------
# Derived chord GT from MIDI notes (ECART: no human chord annotations in
# MAESTRO/MoisesDB). Segments break at every onset where the active pitch-class
# set changes; the label is root (lowest active note) + quality from the
# interval multiset. Used ONLY for relative backend comparison on MAESTRO.
# ---------------------------------------------------------------------------

_PITCH_CLASS_NAMES = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")


def _quality_label(intervals_from_root: frozenset[int]) -> str:
    if {4, 7} <= intervals_from_root:
        return ""  # major: bare root label, mir_eval convention
    if {3, 7} <= intervals_from_root:
        return ":min"
    if {3, 6} <= intervals_from_root:
        return ":dim"
    if {4, 8} <= intervals_from_root:
        return ":aug"
    if {5, 7} <= intervals_from_root:
        return ":sus4"
    if {2, 7} <= intervals_from_root:
        return ":sus2"
    return ":maj"  # unrecognized triad: default to major quality on the root


def chords_from_midi_notes(notes: list[Note]) -> tuple[np.ndarray, list[str]]:
    """Derive (intervals, labels) chord segments from GT notes.

    A new segment starts at each note onset that changes the sounding
    pitch-class set; empty stretches are labeled "N" (mir_eval NO_CHORD).
    """
    if not notes:
        return np.zeros((0, 2)), []
    events: list[tuple[float, int, bool]] = []  # (time, pitch, is_onset)
    for n in notes:
        events.append((n.onset, n.pitch, True))
        events.append((n.offset, n.pitch, False))
    events.sort(key=lambda e: (e[0], not e[2]))  # offsets before onsets at equal time
    active: dict[int, int] = {}  # pitch -> count
    intervals: list[list[float]] = []
    labels: list[str] = []
    seg_start = 0.0
    seg_pcs: frozenset[int] = frozenset()  # pitch classes sounding during the open segment
    seg_pitches: list[int] = []  # actual pitches sounding during the open segment
    for time, pitch, is_onset in events:
        if is_onset:
            active[pitch] = active.get(pitch, 0) + 1
        else:
            active[pitch] -= 1
            if active[pitch] <= 0:
                del active[pitch]
        new_pcs = frozenset(p % 12 for p in active)
        if new_pcs != seg_pcs:
            if time > seg_start:  # skip zero-length boundaries between same-time events
                intervals.append([seg_start, time])
                if not seg_pitches:
                    labels.append("N")
                else:
                    root_pc = min(seg_pitches) % 12
                    rel = frozenset((p % 12 - root_pc) % 12 for p in seg_pitches)
                    labels.append(_PITCH_CLASS_NAMES[root_pc] + _quality_label(rel))
            seg_start = time
            seg_pcs = new_pcs
            seg_pitches = list(active.keys())
    return np.asarray(intervals, dtype=np.float64).reshape(-1, 2), labels


def chords_gt(
    excerpt: Excerpt, eval_root: Path = EVAL_DATA_DIR
) -> tuple[np.ndarray, list[str]] | None:
    """Chord GT for one excerpt: derived from the MAESTRO MIDI (ECART, see module doc)."""
    notes = transcription_gt(excerpt, eval_root)
    if notes is None:
        return None
    return chords_from_midi_notes(notes)


def gt_summary(excerpt: Excerpt, eval_root: Path = EVAL_DATA_DIR) -> dict[str, Any]:
    """Small provenance summary stored with each C2 result cell."""
    notes = transcription_gt(excerpt, eval_root)
    if notes is None:
        return {"gt": "none (MoisesDB v0.1 has no MIDI; N/A-GT cell)"}
    chords = chords_from_midi_notes(notes)
    gt_src = "urmp_notes" if excerpt.dataset == "urmp" else "maestro_midi"
    return {
        "gt": gt_src,
        "gt_notes": len(notes),
        "gt_chord_segments": len(chords[1]),
    }
