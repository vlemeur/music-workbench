"""Slow test: real PDF engraving with MuseScore 4. Skips cleanly when absent."""

from __future__ import annotations

from pathlib import Path

import pytest

from music_workbench.score import ScoreOptions, find_musescore, score_from_transcription
from music_workbench.transcription.models import Note, TranscriptionResult

pytestmark = pytest.mark.slow

MUSESCORE = find_musescore()


@pytest.mark.skipif(MUSESCORE is None, reason="MuseScore 4 not installed (set MUSESCORE_PATH)")
def test_pdf_rendered_when_musescore_present(tmp_path: Path) -> None:
    notes = [
        Note(pitch=p, onset=i * 0.5, offset=i * 0.5 + 0.5, instrument="unknown")
        for i, p in enumerate([60, 62, 64, 65])
    ]
    result = TranscriptionResult(
        backend="basic-pitch-onnx", source=Path("fixture.wav"), notes=notes
    )
    sr = score_from_transcription(
        result, options=ScoreOptions(key="C major"), output_dir=tmp_path, progress=lambda f, m: None
    )
    assert sr.pdf_path is not None and sr.pdf_path.exists()
    assert sr.pdf_path.read_bytes()[:5] == b"%PDF-"
