"""Central entry point: TranscriptionResult -> engraved score.

MusicXML is always written; PDF only when a MuseScore 4 executable is found.
"""

from __future__ import annotations

import os
from pathlib import Path

from music_workbench.chords.inspection import ChordSegment
from music_workbench.score.build import build_score
from music_workbench.score.key import AMBIGUOUS_KEY_CORRELATION, estimate_key
from music_workbench.score.model import DEFAULT_SCORE_OUTPUT_DIR, ScoreOptions, ScoreResult
from music_workbench.score.verovio_render import cairosvg_available, svg_to_pdf, write_svg
from music_workbench.transcription.models import TranscriptionResult

CAIROSVG_MISSING_WARNING = (
    "cairosvg absent : PDF non généré depuis le SVG (installez cairo, "
    "ex. `brew install cairo` puis `uv pip install cairosvg`) — le SVG et le "
    "MusicXML restent disponibles."
)


def score_from_transcription(
    result: TranscriptionResult,
    chords: list[ChordSegment] | None = None,
    options: ScoreOptions | None = None,
    output_dir: Path | None = None,
) -> ScoreResult:
    """Engrave a transcription with music21 (permissive path, no gated deps).

    Always writes MusicXML. PDF is written iff a MuseScore 4 executable is
    found; otherwise pdf_path is None and a guided warning is emitted.
    """
    options = options or ScoreOptions()
    out_dir = output_dir or DEFAULT_SCORE_OUTPUT_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    warnings: list[str] = []
    if options.key:
        tonic_name, mode = options.key.split()[0], options.key.split()[1]
        correlation = 1.0
    else:
        tonic_name, mode, correlation = estimate_key(result.notes)
        if correlation < AMBIGUOUS_KEY_CORRELATION:
            warnings.append(
                f"Tonalité ambiguë (corrélation Krumhansl-Schmuckler = {correlation:.2f} "
                f"< {AMBIGUOUS_KEY_CORRELATION}) : {tonic_name} {mode} retenu."
            )
    if options.time_signature == "4/4":
        warnings.append(
            "Signature rythmique 4/4 par défaut (non détectée depuis la transcription)."
        )

    score, build_warnings = build_score(result, chords, options, tonic_name, mode)
    warnings.extend(build_warnings)

    stem = result.source.stem or "transcription"
    musicxml_path = out_dir / f"{stem}_score.musicxml"
    # Atomic write (tmp + os.replace): concurrent Streamlit reruns share out_dir
    # and must never read a half-written MusicXML.
    tmp_path = musicxml_path.with_suffix(".musicxml.tmp")
    score.write("musicxml", fp=str(tmp_path))
    os.replace(tmp_path, musicxml_path)

    # Primary engraving output: SVG via verovio (in-process, no binary).
    # Soft failure: a verovio load error degrades to a warning, never a crash.
    svg_path: Path | None = None
    try:
        svg_path = write_svg(musicxml_path, out_dir / f"{stem}_score.svg")
    except RuntimeError as exc:
        warnings.append(f"verovio n'a pas pu rendre le MusicXML ({exc}) : SVG non généré.")

    # Optional PDF from the SVG via cairosvg; never blocks.
    pdf_path: Path | None = None
    if svg_path is not None:
        if cairosvg_available():
            try:
                pdf_path = svg_to_pdf(svg_path, out_dir / f"{stem}_score.pdf")
            except Exception as exc:
                warnings.append(f"Conversion SVG->PDF cairosvg a échoué ({exc}) : PDF non généré.")
        else:
            warnings.append(CAIROSVG_MISSING_WARNING)

    return ScoreResult(
        musicxml_path=musicxml_path,
        svg_path=svg_path,
        pdf_path=pdf_path,
        warnings=warnings,
        key=f"{tonic_name} {mode}",
        time_signature=options.time_signature,
        engine="music21",
    )
