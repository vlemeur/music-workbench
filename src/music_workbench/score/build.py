"""Build a music21 Score from a TranscriptionResult (permissive path).

One staff (Part) per instrument; "unknown" (Basic Pitch) collapses to a single
generic "Transcription" part. Optional chord grid as a lead-sheet part.
"""

from __future__ import annotations

import math
import re

from music21 import chord as m21chord
from music21 import clef as m21clef
from music21 import harmony as m21harmony
from music21 import key as m21key
from music21 import metadata as m21metadata
from music21 import meter as m21meter
from music21 import note as m21note
from music21 import stream as m21stream

from music_workbench.chords.inspection import ChordSegment
from music_workbench.score.key import spell_pitch
from music_workbench.score.model import ScoreOptions
from music_workbench.transcription.models import Note, TranscriptionResult

GENERIC_PART_NAME = "Transcription"

# MIDI pitch of middle C: parts spanning both sides are split into a treble
# (>=) and a bass (<) staff.
GRAND_STAFF_SPLIT_PITCH = 60

# Max simultaneous notes above which the engraving is flagged as dense.
DENSE_POLYPHONY_THRESHOLD = 6


def quantize_grid(tempo_bpm: float) -> float:
    """Duration of one 16th note at the given tempo (the default grid step)."""
    return 60.0 / tempo_bpm / 4.0


def notes_by_instrument(result: TranscriptionResult) -> dict[str, list[Note]]:
    """Group notes by instrument label, preserving order."""
    groups: dict[str, list[Note]] = {}
    for n in result.notes:
        groups.setdefault(n.instrument, []).append(n)
    return groups


NO_CHORD_LABELS = {"", "N", "N.C.", "NC", "X"}


def chord_figure(label: str) -> str | None:
    """Normalize a .lab chord label to a music21 ChordSymbol figure.

    ChordMini emits "root:quality[/bass]" with flats as "b" (e.g. "Bb:maj7");
    music21 expects the colon-less form with "-" for flats ("B-maj7") and
    raises ValueError otherwise. Returns None for no-chord labels ("N"),
    which are skipped silently.
    """
    normalized = label.strip()
    if normalized in NO_CHORD_LABELS:
        return None
    figure = normalized.replace(":", "")
    return re.sub(r"([A-G])b", r"\1-", figure)


def build_score(
    result: TranscriptionResult,
    chords: list[ChordSegment] | None,
    options: ScoreOptions,
    tonic_name: str,
    mode: str,
) -> tuple[m21stream.Score, list[str]]:
    """Build the music21 Score. Returns (score, warnings)."""
    warnings: list[str] = []
    beat = 60.0 / options.tempo_bpm
    step = quantize_grid(options.tempo_bpm)

    if options.quantize:
        warnings.append(
            "Default quantization (120 BPM grid, 1/16 step): "
            "the TranscriptionResult provides no beat grid."
        )
    else:
        warnings.append(
            "Unquantized note durations: raw durations from the transcription "
            "(onsets are still snapped to the 1/16 grid so the engraving stays exportable)."
        )

    score = m21stream.Score()
    md = m21metadata.Metadata(title=options.title or result.source.stem or "Transcription")
    md.composer = ""  # empty -> falsy -> no "Music21" composer credit in the PDF
    score.metadata = md
    groups = notes_by_instrument(result)
    if not groups:
        groups = {"unknown": []}

    # All parts (note staves and the chord grid) are padded to one common
    # snapped duration: parts with different measure counts export MusicXML
    # that MuseScore rejects (rc=40).
    notes_total = max((n.offset for n in result.notes), default=0.0)
    chords_total = (
        max((s.end_s for s in chords), default=0.0) if options.include_chords and chords else 0.0
    )
    raw_total = max(notes_total, chords_total)
    total_s = math.ceil(raw_total / step - 1e-9) * step if raw_total > 0 else 0.0

    # All instruments merge into ONE part, split below into a treble + bass
    # grand staff (treble on top): the final PDF is a single "piano" score,
    # never one staff per instrument.
    if len(groups) > 1:
        warnings.append(
            f"{len(groups)} instruments ({', '.join(sorted(groups))}) "
            "merged into a single piano grand staff."
        )
    part_names = [GENERIC_PART_NAME]
    grouped = {GENERIC_PART_NAME: result.notes}

    dropped = 0
    parts: list[m21stream.Part] = []
    for part_name in part_names:
        note_items = grouped[part_name]
        # Piano-style grand staff: notes >= middle C on the treble staff (top),
        # below on the bass staff. The merged part is split only when its range
        # actually crosses middle C; otherwise one tessitura-matched staff.
        pitches = [n.pitch for n in note_items]
        staves: list[tuple[list[Note], m21clef.Clef | None]]
        if (
            len(part_names) == 1
            and note_items
            and min(pitches) < GRAND_STAFF_SPLIT_PITCH <= max(pitches)
        ):
            staves = [
                (
                    [n for n in note_items if n.pitch >= GRAND_STAFF_SPLIT_PITCH],
                    m21clef.TrebleClef(),
                ),
                (
                    [n for n in note_items if n.pitch < GRAND_STAFF_SPLIT_PITCH],
                    m21clef.BassClef(),
                ),
            ]
        else:
            staves = [(note_items, None)]
        for items, fixed_clef in staves:
            part = m21stream.Part()
            # No partName: staff labels ("Transcription (Sol)"…) are noise in
            # the engraved PDF.
            part.insert(0, m21key.Key(tonic_name, mode))
            part.insert(0, m21meter.TimeSignature(options.time_signature))
            # Onsets are always snapped to the grid: arbitrary onsets would make
            # makeMeasures emit rests of unexportable duration (e.g. "2048th").
            # Notes sharing a snapped onset are grouped into one Chord: without
            # this, MusicXML exports them as sequential <note> (no <chord/>) and
            # the engraving renders chords as note-by-note.
            by_onset: dict[float, list[tuple[Note, float]]] = {}
            part_end = 0.0
            for n in items:
                onset = round(n.onset / step) * step
                offset = n.offset
                if options.quantize:
                    offset = round(offset / step) * step
                    if offset - onset < step:
                        dropped += 1
                        continue
                by_onset.setdefault(onset, []).append((n, offset))
                part_end = max(part_end, offset)
            for onset, onset_items in sorted(by_onset.items()):
                qls = [max((offset - onset) / beat, step / beat) for _n, offset in onset_items]
                if len(onset_items) == 1:
                    n, _offset = onset_items[0]
                    m21n = m21note.Note(spell_pitch(n.pitch, tonic_name, mode))
                    m21n.quarterLength = qls[0]
                    if n.velocity is not None:
                        m21n.volume.velocity = n.velocity
                    part.insert(onset / beat, m21n)
                else:
                    c = m21chord.Chord(
                        [spell_pitch(n.pitch, tonic_name, mode) for n, _ in onset_items]
                    )
                    c.quarterLength = max(qls)
                    part.insert(onset / beat, c)
            # Pad to the common duration, snapped UP to the grid: a rest at a
            # raw offset would leave an inexpressible gap rest ("Cannot convert
            # inexpressible durations to MusicXML"). part_end comes from the
            # snapped offsets actually inserted (see loop above) — a dropped
            # zero-duration note must not extend it, or the pad is skipped and
            # the measure counts desync (MuseScore rejects the XML, rc=40).
            pad_start = math.ceil(part_end / step - 1e-9) * step
            if total_s - pad_start >= step:
                pad = m21note.Rest()
                pad.quarterLength = (total_s - pad_start) / beat
                part.insert(pad_start / beat, pad)
            # Clef follows the actual tessitura unless the grand-staff split
            # already fixed it.
            if fixed_clef is not None:
                part.insert(0, fixed_clef)
            else:
                part.insert(0, m21clef.bestClef(part) if len(part.notes) else m21clef.TrebleClef())
            parts.append(part)
            score.insert(0, part)
    if dropped:
        warnings.append(f"{dropped} note(s) dropped: zero duration after quantization.")

    # Lead-sheet chord grid: symbols go on the first note staff (rendered above
    # it), not on a separate empty staff. Segment boundaries are snapped to the
    # grid, consecutive identical labels are merged, and segments colliding with
    # the previous one are dropped — stacked symbols are unreadable.
    if options.include_chords and chords and parts:
        host = parts[0]
        unknown_labels: list[str] = []
        snapped: list[tuple[float, float, str]] = []
        for seg in sorted(chords, key=lambda s: s.start_s):
            figure = chord_figure(seg.label)
            if figure is None:
                continue
            try:
                m21harmony.ChordSymbol().figure = figure
            except Exception:
                unknown_labels.append(seg.label)
                continue
            start = round(seg.start_s / step) * step
            end = max(round(seg.end_s / step) * step, start + step)
            snapped.append((start, end, figure))
        merged: list[tuple[float, float, str]] = []
        for start, end, figure in snapped:
            if merged:
                prev_start, prev_end, prev_figure = merged[-1]
                if figure == prev_figure and start <= prev_end + 1e-9:
                    merged[-1] = (prev_start, max(prev_end, end), prev_figure)
                    continue
                if start < prev_end - 1e-9:
                    continue
            merged.append((start, end, figure))
        for start, end, figure in merged:
            cs = m21harmony.ChordSymbol()
            cs.figure = figure
            cs.quarterLength = (end - start) / beat
            host.insert(start / beat, cs)
        if unknown_labels:
            warnings.append(
                f"Unrecognized chords ignored: {', '.join(sorted(set(unknown_labels)))}."
            )

    # Density warning.
    onsets = sorted(n.onset for n in result.notes)
    max_simul = 1
    for t in onsets:
        simul = sum(1 for u in onsets if t <= u < t + step)
        max_simul = max(max_simul, simul)
    if max_simul > DENSE_POLYPHONY_THRESHOLD:
        warnings.append(
            f"Dense polyphony ({max_simul} simultaneous notes): the engraving may be hard to read."
        )

    score.makeMeasures(inPlace=True)
    return score, warnings
