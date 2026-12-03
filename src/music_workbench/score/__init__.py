"""Score module: notes -> MusicXML (always) + PDF via MuseScore 4 (only engraving engine)."""

from music_workbench.score.model import (
    DEFAULT_SCORE_OUTPUT_DIR,
    ScoreOptions,
    ScoreResult,
)
from music_workbench.score.muscript import SheetsUnavailableError, muscriptor_sheets
from music_workbench.score.musescore import find_musescore, render_pdf
from music_workbench.score.pdf_preview import render_pdf_pages
from music_workbench.score.score import MUSESCORE_MISSING_WARNING, score_from_transcription

__all__ = [
    "DEFAULT_SCORE_OUTPUT_DIR",
    "MUSESCORE_MISSING_WARNING",
    "ScoreOptions",
    "ScoreResult",
    "SheetsUnavailableError",
    "find_musescore",
    "muscriptor_sheets",
    "render_pdf",
    "render_pdf_pages",
    "score_from_transcription",
]
