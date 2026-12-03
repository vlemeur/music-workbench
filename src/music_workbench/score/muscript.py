"""Gated path: native MuScriptor sheet engraving (thin adapter, no re-implementation).

Calls ``muscriptor.utils.sheets.write_sheets`` directly, which needs MuseScore 4
and writes MIDI + MusicXML + full-score PDF + per-instrument PDFs + fretted
tablature PDFs. Only usable when the transcription came from the muscriptor
backend (we reuse its MIDI bytes via ``result.midi_path``).
"""

from __future__ import annotations

import importlib
from pathlib import Path

from music_workbench.score.model import DEFAULT_SCORE_OUTPUT_DIR, ScoreResult
from music_workbench.transcription.errors import MuscriptorNotInstalledError
from music_workbench.transcription.models import TranscriptionResult


class SheetsUnavailableError(RuntimeError):
    """MuseScore missing or muscriptor extra not installed for the sheets path."""


def muscriptor_sheets(
    result: TranscriptionResult,
    output_dir: Path | None = None,
    quantized: bool = False,
) -> ScoreResult:
    """Engrave a muscriptor transcription with muscriptor's own sheets pipeline."""
    if result.backend != "muscriptor":
        raise SheetsUnavailableError(
            f"La gravure MuScriptor ne s'applique qu'aux transcriptions muscriptor "
            f"(backend actuel : {result.backend!r})."
        )
    if result.midi_path is None or not result.midi_path.exists():
        raise SheetsUnavailableError("La transcription n'a pas de fichier MIDI (midi_path).")

    try:
        sheets = importlib.import_module("muscriptor.utils.sheets")
    except ModuleNotFoundError as e:
        raise MuscriptorNotInstalledError() from e

    if not sheets.sheets_are_available():
        raise SheetsUnavailableError(
            "MuseScore 4 est requis pour la gravure MuScriptor "
            "(cherché via MUSESCORE_PATH, le PATH et /Applications)."
        )

    out_dir = output_dir or DEFAULT_SCORE_OUTPUT_DIR
    midi_bytes = result.midi_path.read_bytes()
    written = sheets.write_sheets(midi_bytes, out_dir, quantized=quantized)

    musicxml = next((p for p in written if p.suffix in {".musicxml", ".xml"}), None)
    full_pdf = next((p for p in written if p.suffix == ".pdf" and "score" in p.name.lower()), None)
    if full_pdf is None and written:
        pdfs = [p for p in written if p.suffix == ".pdf"]
        full_pdf = pdfs[0] if pdfs else None
    extra = [p for p in written if p != musicxml and p != full_pdf]
    if musicxml is None:
        raise SheetsUnavailableError(f"Aucun MusicXML produit par muscriptor: {written}")

    warnings = [
        "Gravure MuScriptor (natif) : PDF par instrument + tablatures frettées pour guitare/basse."
    ]
    if not quantized:
        warnings.append(
            "Notes non quantifiées : MuScriptor grave le jitter temporel "
            "en notes liées très courtes."
        )
    return ScoreResult(
        musicxml_path=musicxml,
        pdf_path=full_pdf,
        warnings=warnings,
        engine="muscriptor",
        extra_files=extra,
    )
