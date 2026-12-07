"""Data model for the score (sheet music) module."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

# Default output location for score artifacts (git-ignored workspace).
DEFAULT_SCORE_OUTPUT_DIR = Path(".workspace/outputs/score")


@dataclass(frozen=True)
class ScoreOptions:
    """Options for engraving a transcription.

    Attributes
    ----------
    key : str | None
        Key override, e.g. "C major" / "A minor". None = estimate from notes.
    time_signature : str
        Time signature, e.g. "4/4". Not detected yet: defaults to 4/4 with a
        warning (see score_from_transcription).
    include_chords : bool
        Render the chord grid (lead sheet) above the staff.
    tempo_bpm : float
        Tempo of the default quantization grid (TranscriptionResult carries no
        beat grid, so onsets are snapped to a fixed-tempo 16th grid).
    quantize : bool
        Snap onsets/durations to the 16th grid at ``tempo_bpm``. False keeps
        raw timings (with a warning).
    title : str | None
        Score title (e.g. "track - stem"). None falls back to the source file stem.
    """

    key: str | None = None
    time_signature: str = "4/4"
    include_chords: bool = False
    tempo_bpm: float = 120.0
    quantize: bool = True
    title: str | None = None


@dataclass(frozen=True)
class ScoreResult:
    """Result of an engraving run.

    ``warnings`` is a first-class output: engraving a free-form transcription
    is not editing, and the module says honestly what it could not do cleanly.
    MusicXML is always produced (it feeds MuseScore and the export); PDF is
    produced iff MuseScore 4 is available.
    """

    musicxml_path: Path
    pdf_path: Path | None = None
    warnings: list[str] = field(default_factory=list)
    key: str = ""
    time_signature: str = "4/4"
    engine: str = "music21"  # "music21" | "muscriptor"
    extra_files: list[Path] = field(default_factory=list)  # e.g. per-instrument PDFs
