"""Key estimation and key-consistent pitch spelling.

Key estimation uses music21's Krumhansl-Schmuckler analysis on the transcribed
pitches (chosen over the chords module: the score module must work even when no
chord detection has run, e.g. a bare Basic Pitch transcription).

Spelling rule (SheetSage2 lesson, sept. 2026 corrective): accidentals must be
consistent with the key — no B# in C major. Diatonic pitch classes are spelled
with the key's own scale degrees; chromatic ones get sharps in sharp/neutral
keys and flats in flat keys.
"""

from __future__ import annotations

from music21 import key as m21key
from music21 import note as m21note
from music21 import pitch as m21pitch
from music21 import stream as m21stream

from music_workbench.transcription.models import Note

# Below this Krumhansl-Schmuckler correlation the key estimate is flagged ambiguous.
AMBIGUOUS_KEY_CORRELATION = 0.6


def estimate_key(notes: list[Note]) -> tuple[str, str, float]:
    """Estimate (tonic_name, mode, correlation) from note pitches via music21.

    Returns e.g. ("C", "major", 0.83). Empty input falls back to C major.
    """
    if not notes:
        return "C", "major", 0.0
    note_stream = m21stream.Stream()
    for n in notes:
        note_stream.append(m21note.Note(m21pitch.Pitch(midi=n.pitch)))
    analysis = note_stream.analyze("key")
    return analysis.tonic.name, analysis.mode, float(analysis.correlationCoefficient)


def diatonic_spellings(tonic_name: str, mode: str) -> dict[int, str]:
    """Map pitch class -> diatonic note name (no octave) for the given key."""
    k = m21key.Key(tonic_name, mode)
    return {k.pitchFromDegree(d).pitchClass: k.pitchFromDegree(d).name for d in range(1, 8)}


def spell_pitch(midi: int, tonic_name: str, mode: str) -> m21pitch.Pitch:
    """Spell a MIDI pitch consistently with the key.

    Diatonic pitch classes use the key's spelling (C major: midi 12 -> C,
    never B#; midi 11 -> B, never C-flat). Chromatic pitch classes use sharps
    unless the key signature has flats, in which case flats.
    """
    pc = midi % 12
    octave = midi // 12 - 1
    k = m21key.Key(tonic_name, mode)
    diatonic = diatonic_spellings(tonic_name, mode)
    if pc in diatonic:
        name = diatonic[pc]
    else:
        p = m21pitch.Pitch(midi=midi)
        sharps = k.sharps or 0
        if sharps < 0:
            enharmonic = p.getEnharmonic()
            name = enharmonic.name if enharmonic is not None else p.name
        else:
            name = p.name
    return m21pitch.Pitch(f"{name}{octave}")
