"""Central entry point: TranscriptionResult -> MusicXML (always) + PDF (MuseScore 4).

Single engraving chain: music21 -> MusicXML -> MuseScore 4 headless. MuseScore
is the only optional prerequisite of the score module; without it, PDF is None
plus a guided warning, and MusicXML stays the primary output.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

from music21.musicxml.m21ToXml import MusicXMLExportException

from music_workbench.chords.inspection import ChordSegment
from music_workbench.progress import ProgressCallback, ProgressReporter
from music_workbench.score.build import build_score
from music_workbench.score.key import AMBIGUOUS_KEY_CORRELATION, estimate_key
from music_workbench.score.model import DEFAULT_SCORE_OUTPUT_DIR, ScoreOptions, ScoreResult
from music_workbench.score.musescore import find_musescore, render_pdf
from music_workbench.transcription.models import TranscriptionResult

MUSESCORE_MISSING_WARNING = (
    "MuseScore 4 not found (MUSESCORE_PATH, PATH, /Applications): no PDF generated. "
    "Install it with `brew install --cask musescore` — the MusicXML remains downloadable."
)

# Bump whenever the engraving logic changes: the cache key must not survive a
# code change, or the app keeps serving a stale PDF (e.g. old clef order).
SCORE_CACHE_VERSION = "2"

CACHE_HIT_WARNING = "Existing score reloaded from cache (same inputs)."


def _cache_key(
    result: TranscriptionResult, chords: list[ChordSegment] | None, options: ScoreOptions
) -> str:
    """Hash of every input that changes the engraved output."""
    midi = result.midi_path
    midi_id = (
        f"{midi}:{midi.stat().st_mtime_ns}:{midi.stat().st_size}"
        if midi and midi.exists()
        else "nomidi"
    )
    payload = {
        "cache_version": SCORE_CACHE_VERSION,
        "midi": midi_id,
        "notes": len(result.notes),
        "key": options.key,
        "time_signature": options.time_signature,
        "include_chords": options.include_chords,
        "title": options.title,
        "chords": [[c.start_s, c.end_s, c.label] for c in chords] if chords else [],
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def _load_cached(musicxml_path: Path, cache_key: str) -> ScoreResult | None:
    meta_path = musicxml_path.with_suffix(".meta.json")
    if not (musicxml_path.exists() and meta_path.exists()):
        return None
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if meta.get("key") != cache_key:
        return None
    pdf_path = musicxml_path.with_suffix(".pdf")
    return ScoreResult(
        musicxml_path=musicxml_path,
        pdf_path=pdf_path if pdf_path.exists() else None,
        warnings=[CACHE_HIT_WARNING],
        key=str(meta.get("key_label", "")),
        time_signature=str(meta.get("time_signature", "4/4")),
        engine="music21",
    )


def score_from_transcription(
    result: TranscriptionResult,
    chords: list[ChordSegment] | None = None,
    options: ScoreOptions | None = None,
    output_dir: Path | None = None,
    *,
    progress: ProgressCallback,
) -> ScoreResult:
    """Engrave a transcription with music21 -> MusicXML -> MuseScore 4 (PDF if available).

    `progress` is mandatory. If outputs for the exact same inputs already exist
    (cache sidecar match), they are reloaded and inference is skipped.
    """
    reporter = ProgressReporter(progress)
    options = options or ScoreOptions()
    out_dir = output_dir or DEFAULT_SCORE_OUTPUT_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    stem = result.source.stem or "transcription"
    musicxml_path = out_dir / f"{stem}_score.musicxml"
    cache_key = _cache_key(result, chords, options)
    cached = _load_cached(musicxml_path, cache_key)
    if cached is not None:
        reporter.finish("Score reloaded from cache")
        return cached

    reporter.report(0.05, "Estimating key…")
    warnings: list[str] = []
    if options.key:
        tonic_name, mode = options.key.split()[0], options.key.split()[1]
    else:
        tonic_name, mode, correlation = estimate_key(result.notes)
        if correlation < AMBIGUOUS_KEY_CORRELATION:
            warnings.append(
                f"Ambiguous key (Krumhansl-Schmuckler correlation = {correlation:.2f} "
                f"< {AMBIGUOUS_KEY_CORRELATION}): kept {tonic_name} {mode}."
            )
    if options.time_signature == "4/4":
        warnings.append("Default 4/4 time signature (not detected from the transcription).")

    reporter.report(0.2, "Building the score (music21)…")
    score, build_warnings = build_score(result, chords, options, tonic_name, mode)
    warnings.extend(build_warnings)

    reporter.report(0.55, "Writing MusicXML…")
    # Atomic write (tmp + os.replace): concurrent Streamlit reruns share out_dir
    # and must never read a half-written MusicXML.
    tmp_path = musicxml_path.with_suffix(".musicxml.tmp")
    try:
        score.write("musicxml", fp=str(tmp_path))
    except MusicXMLExportException as exc:
        # e.g. a rest/note duration too short for MusicXML ("2048th") — surface a
        # clean domain error instead of a raw music21 traceback.
        raise ValueError(f"MusicXML export failed: {exc}") from exc
    os.replace(tmp_path, musicxml_path)

    # PDF via MuseScore 4 — the only engraving engine. Never blocks on absence.
    pdf_path: Path | None = None
    mscore = find_musescore()
    if mscore is None:
        warnings.append(MUSESCORE_MISSING_WARNING)
    else:
        reporter.report(0.6, "PDF engraving (MuseScore 4)…")
        try:
            pdf_path = render_pdf(musicxml_path, out_dir / f"{stem}_score.pdf", mscore)
        except RuntimeError as exc:
            warnings.append(f"MuseScore engraving failed ({exc}): no PDF generated.")
        reporter.report(0.95, "Finalizing…")

    musicxml_path.with_suffix(".meta.json").write_text(
        json.dumps(
            {
                "key": cache_key,
                "key_label": f"{tonic_name} {mode}",
                "time_signature": options.time_signature,
            }
        ),
        encoding="utf-8",
    )
    result_score = ScoreResult(
        musicxml_path=musicxml_path,
        pdf_path=pdf_path,
        warnings=warnings,
        key=f"{tonic_name} {mode}",
        time_signature=options.time_signature,
        engine="music21",
    )
    reporter.finish()
    return result_score
