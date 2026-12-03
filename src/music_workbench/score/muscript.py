"""Gated path: native MuScriptor sheet engraving (thin adapter, no re-implementation).

Calls ``muscriptor.utils.sheets.write_sheets`` directly, which needs MuseScore 4
and writes MIDI + MusicXML + full-score PDF + per-instrument PDFs + fretted
tablature PDFs. Only usable when the transcription came from the muscriptor
backend (we reuse its MIDI bytes via ``result.midi_path``).
"""

from __future__ import annotations

import hashlib
import importlib
import json
from pathlib import Path

from music_workbench.progress import ProgressCallback, ProgressReporter
from music_workbench.score.model import DEFAULT_SCORE_OUTPUT_DIR, ScoreResult
from music_workbench.transcription.errors import MuscriptorNotInstalledError
from music_workbench.transcription.models import TranscriptionResult


class SheetsUnavailableError(RuntimeError):
    """MuseScore missing or muscriptor extra not installed for the sheets path."""


def muscriptor_sheets(
    result: TranscriptionResult,
    output_dir: Path | None = None,
    quantized: bool = False,
    *,
    progress: ProgressCallback,
) -> ScoreResult:
    """Engrave a muscriptor transcription with muscriptor's own sheets pipeline.

    `progress` is mandatory. Reuses existing sheets when the MIDI input and
    `quantized` flag are unchanged (cache sidecar in the output dir).
    """
    reporter = ProgressReporter(progress)
    if result.backend != "muscriptor":
        raise SheetsUnavailableError(
            f"La gravure MuScriptor ne s'applique qu'aux transcriptions muscriptor "
            f"(backend actuel : {result.backend!r})."
        )
    if result.midi_path is None or not result.midi_path.exists():
        raise SheetsUnavailableError("La transcription n'a pas de fichier MIDI (midi_path).")

    out_dir = output_dir or DEFAULT_SCORE_OUTPUT_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    midi = result.midi_path
    cache_id = hashlib.sha256(
        f"{midi}:{midi.stat().st_mtime_ns}:{midi.stat().st_size}:{quantized}".encode()
    ).hexdigest()
    meta_path = out_dir / f"{midi.stem}_sheets.meta.json"
    if meta_path.exists():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            meta = {}
        if meta.get("id") == cache_id and all(Path(p).exists() for p in meta.get("written", [])):
            written = [Path(p) for p in meta["written"]]
            reporter.finish("Sheets MuScriptor rechargées depuis le cache")
            return _score_result_from_written(written, quantized=quantized)

    reporter.report(0.05, "Vérification de MuseScore…")
    try:
        sheets = importlib.import_module("muscriptor.utils.sheets")
    except ModuleNotFoundError as e:
        raise MuscriptorNotInstalledError() from e

    if not sheets.sheets_are_available():
        raise SheetsUnavailableError(
            "MuseScore 4 est requis pour la gravure MuScriptor "
            "(cherché via MUSESCORE_PATH, le PATH et /Applications)."
        )

    reporter.report(0.15, "Gravure des sheets (MuseScore 4)…")
    midi_bytes = midi.read_bytes()
    written = sheets.write_sheets(midi_bytes, out_dir, quantized=quantized)
    meta_path.write_text(
        json.dumps({"id": cache_id, "written": [str(p) for p in written]}), encoding="utf-8"
    )
    reporter.finish()
    return _score_result_from_written(written, quantized=quantized)


def _score_result_from_written(written: list[Path], quantized: bool = False) -> ScoreResult:
    """Build a ScoreResult from the file list produced by write_sheets."""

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
