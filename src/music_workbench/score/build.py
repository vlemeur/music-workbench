"""Build a music21 Score from a TranscriptionResult (permissive path).

One staff (Part) per instrument; "unknown" (Basic Pitch) collapses to a single
generic "Transcription" part. Optional chord grid as a lead-sheet part.
"""

from __future__ import annotations

from music21 import harmony as m21harmony
from music21 import key as m21key
from music21 import meter as m21meter
from music21 import note as m21note
from music21 import stream as m21stream

from music_workbench.chords.inspection import ChordSegment
from music_workbench.score.key import spell_pitch
from music_workbench.score.model import ScoreOptions
from music_workbench.transcription.models import Note, TranscriptionResult

GENERIC_PART_NAME = "Transcription"
CHORDS_PART_NAME = "Chords"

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
    groups = notes_by_instrument(result)
    if not groups:
        groups = {"unknown": []}

    # One part per instrument; "unknown" -> single generic part.
    if list(groups) == ["unknown"]:
        part_names = [GENERIC_PART_NAME]
        grouped = {GENERIC_PART_NAME: result.notes}
    else:
        part_names = sorted(groups)
        grouped = groups
        if "unknown" in grouped:
            warnings.append("Instrument 'unknown' grouped into the generic staff.")

    dropped = 0
    for part_name in part_names:
        part = m21stream.Part()
        part.partName = part_name
        part.insert(0, m21key.Key(tonic_name, mode))
        part.insert(0, m21meter.TimeSignature(options.time_signature))
        for n in grouped[part_name]:
            # Onsets are always snapped to the grid: arbitrary onsets would make
            # makeMeasures emit rests of unexportable duration (e.g. "2048th").
            onset = round(n.onset / step) * step
            offset = n.offset
            if options.quantize:
                offset = round(offset / step) * step
                if offset - onset < step:
                    dropped += 1
                    continue
            ql = max((offset - onset) / beat, step / beat)
            p = spell_pitch(n.pitch, tonic_name, mode)
            m21n = m21note.Note(p)
            m21n.quarterLength = ql
            if n.velocity is not None:
                m21n.volume.velocity = n.velocity
            part.insert(onset, m21n)
        score.insert(0, part)
    if dropped:
        warnings.append(f"{dropped} note(s) dropped: zero duration after quantization.")

    # Lead-sheet chord grid above the staves. Segment boundaries are snapped to
    # the grid and made non-overlapping: raw .lab timings would leave gaps that
    # makeMeasures fills with rests too short for MusicXML export ("2048th").
    if options.include_chords and chords:
        chord_part = m21stream.Part()
        chord_part.partName = CHORDS_PART_NAME
        unknown_labels: list[str] = []
        prev_end = 0.0
        for seg in sorted(chords, key=lambda s: s.start_s):
            start = max(round(seg.start_s / step) * step, prev_end)
            end = max(round(seg.end_s / step) * step, start + step)
            try:
                cs = m21harmony.ChordSymbol()
                cs.figure = seg.label
                cs.quarterLength = (end - start) / beat
                chord_part.insert(start, cs)
            except Exception:
                unknown_labels.append(seg.label)
            else:
                prev_end = end
        if unknown_labels:
            warnings.append(
                f"Unrecognized chords ignored: {', '.join(sorted(set(unknown_labels)))}."
            )
        score.insert(0, chord_part)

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
