"""Fast tests for the score module. No MuseScore, no model, no extra needed."""

from __future__ import annotations

import re
from pathlib import Path

import pytest
from music21 import converter

from music_workbench.chords.inspection import ChordSegment
from music_workbench.score import ScoreOptions, find_musescore, score_from_transcription
from music_workbench.score.key import estimate_key, spell_pitch
from music_workbench.score.model import ScoreResult
from music_workbench.transcription.models import Note, TranscriptionResult


def _result(notes: list[Note], backend: str = "basic-pitch-onnx") -> TranscriptionResult:
    return TranscriptionResult(backend=backend, source=Path("/tmp/fixture.wav"), notes=notes)


def _c_major_notes() -> list[Note]:
    return [
        Note(pitch=p, onset=i * 0.5, offset=i * 0.5 + 0.5, instrument="unknown")
        for i, p in enumerate([60, 62, 64, 65])
    ]


def test_musicxml_generated_from_any_result(tmp_path: Path) -> None:
    result = _result(_c_major_notes())
    sr = score_from_transcription(result, options=ScoreOptions(key="C major"), output_dir=tmp_path)
    assert isinstance(sr, ScoreResult)
    assert sr.musicxml_path.exists() and sr.musicxml_path.read_bytes()[:5] == b"<?xml"
    parsed = converter.parse(str(sr.musicxml_path))
    assert len(list(parsed.recurse().notes)) == 4


def test_spelling_consistent_with_key_no_bsharp_in_c_major() -> None:
    # SheetSage2 corrective: in C major, midi 72 must be C, never B#.
    assert spell_pitch(72, "C", "major").name == "C"
    assert spell_pitch(71, "C", "major").name == "B"  # never C-flat
    assert spell_pitch(73, "C", "major").name == "C#"  # chromatic -> sharp in neutral key
    assert spell_pitch(73, "F", "major").name == "D-"  # flat key -> flat

    notes = [
        Note(pitch=72, onset=0.0, offset=0.5, instrument="unknown"),
        Note(pitch=71, onset=0.5, offset=1.0, instrument="unknown"),
    ]
    sr = score_from_transcription(
        _result(notes), options=ScoreOptions(key="C major"), output_dir=Path("/tmp")
    )
    parsed = converter.parse(str(sr.musicxml_path))
    names = [n.pitch.name for n in parsed.recurse().notes]
    assert names == ["C", "B"], names


def test_estimate_key_on_clear_c_major() -> None:
    tonic, mode, corr = estimate_key(_c_major_notes() + [Note(67, 2.0, 2.5, "unknown")])
    assert (tonic, mode) in {("C", "major"), ("A", "minor")}  # relative ambiguity is fine
    assert corr > 0.5


def test_chord_grid_rendered_in_musicxml(tmp_path: Path) -> None:
    chords = [ChordSegment(0.0, 1.0, "C"), ChordSegment(1.0, 2.0, "G7")]
    sr = score_from_transcription(
        _result(_c_major_notes()),
        chords=chords,
        options=ScoreOptions(key="C major", include_chords=True),
        output_dir=tmp_path,
    )
    xml = sr.musicxml_path.read_text()
    assert xml.count("<harmony") == 2


def test_grouping_by_instrument(tmp_path: Path) -> None:
    notes = [
        Note(pitch=60, onset=0.0, offset=1.0, instrument="acoustic_piano"),
        Note(pitch=36, onset=0.0, offset=1.0, instrument="drums"),
    ]
    sr = score_from_transcription(
        _result(notes), options=ScoreOptions(key="C major"), output_dir=tmp_path
    )
    xml = sr.musicxml_path.read_text()
    assert xml.count("<part ") == 2
    assert "acoustic_piano" in xml and "drums" in xml


def test_unknown_instrument_single_generic_part(tmp_path: Path) -> None:
    sr = score_from_transcription(
        _result(_c_major_notes()), options=ScoreOptions(key="C major"), output_dir=tmp_path
    )
    xml = sr.musicxml_path.read_text()
    assert xml.count("<part ") == 1
    assert "Transcription" in xml


def test_svg_is_primary_output(tmp_path: Path) -> None:
    sr = score_from_transcription(
        _result(_c_major_notes()), options=ScoreOptions(key="C major"), output_dir=tmp_path
    )
    assert sr.svg_path is not None and sr.svg_path.exists()
    svg = sr.svg_path.read_text(encoding="utf-8")
    assert "<svg" in svg
    assert svg.count('class="note"') == 4  # one rendered note per transcribed note
    # SMuFL glyph defs with real path data (fonts loaded, not a blank SVG)
    assert len(re.findall(r'<path[^>]*d="M', svg)) >= 5


def test_svg_contains_harmony_when_chords_included(tmp_path: Path) -> None:
    chords = [ChordSegment(0.0, 1.0, "C"), ChordSegment(1.0, 2.0, "G7")]
    sr = score_from_transcription(
        _result(_c_major_notes()),
        chords=chords,
        options=ScoreOptions(key="C major", include_chords=True),
        output_dir=tmp_path,
    )
    assert sr.svg_path is not None
    svg = sr.svg_path.read_text(encoding="utf-8")
    assert svg.count('class="harm"') == 2  # verovio renders <harmony> as harm elements


def test_pdf_none_with_warning_when_cairosvg_absent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("music_workbench.score.score.cairosvg_available", lambda: False)
    sr = score_from_transcription(
        _result(_c_major_notes()), options=ScoreOptions(key="C major"), output_dir=tmp_path
    )
    assert sr.pdf_path is None  # never a failure
    assert sr.musicxml_path.exists() and sr.svg_path is not None and sr.svg_path.exists()
    assert any("cairosvg" in w for w in sr.warnings)


def test_verovio_failure_degrades_to_warning_not_crash(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Regression: a verovio load failure (e.g. MusicXML read mid-write by a
    # concurrent Streamlit rerun) must not crash the tab.
    def _boom(*args, **kwargs):
        raise RuntimeError("verovio n'a pas pu charger le MusicXML")

    monkeypatch.setattr("music_workbench.score.score.write_svg", _boom)
    sr = score_from_transcription(
        _result(_c_major_notes()), options=ScoreOptions(key="C major"), output_dir=tmp_path
    )
    assert sr.svg_path is None
    assert sr.musicxml_path.exists()  # MusicXML still produced
    assert any("verovio" in w for w in sr.warnings)


def test_find_musescore_never_raises() -> None:
    # Détection douce : None ou un chemin, jamais d'exception (voie MuScriptor seule).
    assert find_musescore(env={}, which=lambda name: None, extra_candidates=()) is None


def test_quantization_warning_when_no_beat_grid(tmp_path: Path) -> None:
    sr = score_from_transcription(
        _result(_c_major_notes()), options=ScoreOptions(key="C major"), output_dir=tmp_path
    )
    assert any("Quantification" in w for w in sr.warnings)
