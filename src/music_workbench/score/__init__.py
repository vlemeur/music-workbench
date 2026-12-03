"""Score module: notes -> score (MusicXML always, SVG via verovio, PDF if cairosvg)."""

from music_workbench.score.model import (
    DEFAULT_SCORE_OUTPUT_DIR,
    ScoreOptions,
    ScoreResult,
)
from music_workbench.score.muscript import SheetsUnavailableError, muscriptor_sheets
from music_workbench.score.musescore import find_musescore, render_pdf
from music_workbench.score.score import CAIROSVG_MISSING_WARNING, score_from_transcription
from music_workbench.score.verovio_render import cairosvg_available, render_svg, write_svg

__all__ = [
    "CAIROSVG_MISSING_WARNING",
    "DEFAULT_SCORE_OUTPUT_DIR",
    "ScoreOptions",
    "ScoreResult",
    "SheetsUnavailableError",
    "cairosvg_available",
    "find_musescore",
    "muscriptor_sheets",
    "render_pdf",
    "render_svg",
    "score_from_transcription",
    "write_svg",
]
