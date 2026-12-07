"""Fast tests for the score module. No MuseScore, no model, no extra needed."""

from __future__ import annotations

import re
from collections.abc import Callable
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


def _collecting_progress() -> tuple[list[tuple[float, str]], Callable[[float, str], None]]:
    """Return (calls, callback) collecting every (fraction, message) report."""
    calls: list[tuple[float, str]] = []

    def _cb(fraction: float, message: str) -> None:
        calls.append((fraction, message))

    return calls, _cb


def _c_major_notes() -> list[Note]:
    return [
        Note(pitch=p, onset=i * 0.5, offset=i * 0.5 + 0.5, instrument="unknown")
        for i, p in enumerate([60, 62, 64, 65])
    ]


def test_musicxml_generated_from_any_result(tmp_path: Path) -> None:
    result = _result(_c_major_notes())
    sr = score_from_transcription(
        result, options=ScoreOptions(key="C major"), output_dir=tmp_path, progress=lambda f, m: None
    )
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
        _result(notes),
        options=ScoreOptions(key="C major"),
        output_dir=Path("/tmp"),
        progress=lambda f, m: None,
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
        progress=lambda f, m: None,
    )
    xml = sr.musicxml_path.read_text()
    assert xml.count("<harmony") == 2


def test_chord_grid_with_jittery_segments_still_exports(tmp_path: Path) -> None:
    # Raw .lab timings (near-zero gaps, off-grid boundaries) must not produce
    # rests too short for MusicXML export ("2048th" crash).
    chords = [
        ChordSegment(0.0, 0.001, "C"),
        ChordSegment(0.001, 0.002, "C"),
        ChordSegment(2.97, 2.971, "G7"),
        ChordSegment(5.94, 6.5, "Am"),
        # A 2 ms gap between symbols made the old raw-boundary logic emit a
        # "2048th" rest, which MusicXML cannot export (crash in measure N).
        ChordSegment(10.0, 11.0, "C"),
        ChordSegment(11.002, 12.0, "G7"),
    ]
    sr = score_from_transcription(
        _result(_c_major_notes()),
        chords=chords,
        options=ScoreOptions(key="C major", include_chords=True),
        output_dir=tmp_path,
        progress=lambda f, m: None,
    )
    assert sr.musicxml_path.exists()
    assert "<harmony" in sr.musicxml_path.read_text()


def test_unquantized_jittery_onsets_still_export(tmp_path: Path) -> None:
    notes = [
        Note(pitch=60, onset=0.0, offset=0.05, instrument="unknown"),
        Note(pitch=62, onset=0.001, offset=0.06, instrument="unknown"),
        Note(pitch=64, onset=2.999, offset=3.4, instrument="unknown"),
    ]
    sr = score_from_transcription(
        _result(notes),
        options=ScoreOptions(key="C major", quantize=False),
        output_dir=tmp_path,
        progress=lambda f, m: None,
    )
    assert sr.musicxml_path.exists()
    parsed = converter.parse(str(sr.musicxml_path))
    # The two near-simultaneous onsets (0.0 / 0.001) snap to the same grid step
    # and become one Chord: count pitches, not note elements.
    assert sum(len(el.pitches) for el in parsed.recurse().notes) == 3


def test_instruments_merged_into_single_grand_staff(tmp_path: Path) -> None:
    """All instruments merge into one part, split into a treble + bass grand
    staff at middle C — the final PDF is a single piano score, never one staff
    per instrument."""
    notes = [
        Note(pitch=60, onset=0.0, offset=1.0, instrument="acoustic_piano"),
        Note(pitch=36, onset=0.0, offset=1.0, instrument="drums"),
        Note(pitch=72, onset=0.0, offset=1.0, instrument="organ"),
    ]
    sr = score_from_transcription(
        _result(notes),
        options=ScoreOptions(key="C major"),
        output_dir=tmp_path,
        progress=lambda f, m: None,
    )
    xml = sr.musicxml_path.read_text()
    assert xml.count("<part ") == 2  # treble + bass, not one per instrument
    # No staff labels anymore: parts are distinguished by their notes.
    assert "<part-name>" not in xml
    parsed = converter.parse(str(sr.musicxml_path))
    parts = list(parsed.recurse().getElementsByClass("Part"))
    part_pitch_sets = [{p.midi for n in part.recurse().notes for p in n.pitches} for part in parts]
    # First staff is the treble one (all >= middle C), second the bass one.
    assert min(part_pitch_sets[0]) >= 60
    assert max(part_pitch_sets[1]) < 60


def test_grand_staff_treble_clef_on_top() -> None:
    """Regression: the merged grand staff must put the treble (G) staff above
    the bass (F) staff, even when a low instrument would sort first by name."""
    from music_workbench.score.build import build_score

    notes = [
        Note(pitch=40, onset=0.0, offset=2.0, instrument="bass"),
        Note(pitch=72, onset=0.0, offset=2.0, instrument="piano"),
    ]
    score, _ = build_score(_result(notes), None, ScoreOptions(key="C major"), "C", "major")
    first_pitches = [p.recurse().notes[0].pitch.midi for p in score.parts]
    assert first_pitches == [72, 40]


def test_unknown_instrument_single_generic_part(tmp_path: Path) -> None:
    sr = score_from_transcription(
        _result(_c_major_notes()),
        options=ScoreOptions(key="C major"),
        output_dir=tmp_path,
        progress=lambda f, m: None,
    )
    xml = sr.musicxml_path.read_text()
    assert xml.count("<part ") == 1
    assert "<part-name>" not in xml  # no staff label in the engraving


def test_pdf_none_with_warning_when_musescore_absent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # MuseScore is the only PDF engine; absent -> warning, never a failure.
    monkeypatch.setattr("music_workbench.score.score.find_musescore", lambda: None)
    sr = score_from_transcription(
        _result(_c_major_notes()),
        options=ScoreOptions(key="C major"),
        output_dir=tmp_path,
        progress=lambda f, m: None,
    )
    assert sr.pdf_path is None
    assert sr.musicxml_path.exists()  # MusicXML stays the primary output
    assert any("MuseScore" in w and "brew install --cask musescore" in w for w in sr.warnings)


def test_pdf_rendered_when_musescore_present(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("music_workbench.score.score.find_musescore", lambda: "/fake/mscore")

    def _fake_render(musicxml_path: Path, pdf_path: Path, musescore: str) -> Path:
        pdf_path.write_bytes(b"%PDF-1.4 fake")
        return pdf_path

    monkeypatch.setattr("music_workbench.score.score.render_pdf", _fake_render)
    sr = score_from_transcription(
        _result(_c_major_notes()),
        options=ScoreOptions(key="C major"),
        output_dir=tmp_path,
        progress=lambda f, m: None,
    )
    assert sr.pdf_path is not None and sr.pdf_path.read_bytes()[:5] == b"%PDF-"


def test_musescore_render_failure_degrades_to_warning_not_crash(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("music_workbench.score.score.find_musescore", lambda: "/fake/mscore")

    def _boom(*args, **kwargs):
        raise RuntimeError("MuseScore a échoué (rc=1)")

    monkeypatch.setattr("music_workbench.score.score.render_pdf", _boom)
    sr = score_from_transcription(
        _result(_c_major_notes()),
        options=ScoreOptions(key="C major"),
        output_dir=tmp_path,
        progress=lambda f, m: None,
    )
    assert sr.pdf_path is None
    assert sr.musicxml_path.exists()
    assert any("MuseScore" in w for w in sr.warnings)


def test_find_musescore_never_raises() -> None:
    # Détection douce : None ou un chemin, jamais d'exception.
    assert find_musescore(env={}, which=lambda name: None, extra_candidates=()) is None


class _MscoreOk:
    returncode = 0
    stdout = ""
    stderr = ""


class _MscoreFail:
    returncode = 1
    stdout = ""
    stderr = "boom"


def test_render_pdf_never_forces_offscreen_qt_platform(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Forcing QT_QPA_PLATFORM=offscreen hard-crashes Homebrew MuseScore builds
    # on macOS (only the cocoa Qt plugin is shipped) and pops a crash dialog:
    # render_pdf must leave the Qt platform alone.
    import music_workbench.score.musescore as ms

    seen_envs: list[dict[str, str]] = []

    def _run(cmd, **kwargs):
        seen_envs.append(dict(kwargs.get("env") or {}))
        Path(cmd[cmd.index("-o") + 1]).write_bytes(b"%PDF-1.4 fake")
        return _MscoreOk()

    monkeypatch.setattr(ms.subprocess, "run", _run)
    monkeypatch.setattr(ms.os, "environ", {"SOME_VAR": "1"})

    mxl = tmp_path / "a.musicxml"
    mxl.write_text("<score/>", encoding="utf-8")
    pdf = ms.render_pdf(mxl, tmp_path / "a.pdf", "/fake/mscore")
    assert pdf.exists() and pdf.read_bytes().startswith(b"%PDF")
    assert len(seen_envs) == 1
    assert "QT_QPA_PLATFORM" not in seen_envs[0]


def test_render_pdf_raises_with_musescore_output_on_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import music_workbench.score.musescore as ms

    monkeypatch.setattr(ms.subprocess, "run", lambda cmd, **kwargs: _MscoreFail())
    mxl = tmp_path / "a.musicxml"
    mxl.write_text("<score/>", encoding="utf-8")
    with pytest.raises(RuntimeError, match="MuseScore failed.*boom"):
        ms.render_pdf(mxl, tmp_path / "a.pdf", "/fake/mscore")


def test_chord_figure_normalizes_chordmini_labels() -> None:
    from music_workbench.score.build import chord_figure

    assert chord_figure("C:maj") == "Cmaj"
    assert chord_figure("A#:7/G#") == "A#7/G#"
    assert chord_figure("E:min7") == "Emin7"
    assert chord_figure("Bb:maj7") == "B-maj7"  # music21 spells flats as "-"
    assert chord_figure("C:7/Bb") == "C7/B-"
    assert chord_figure("G7") == "G7"
    assert chord_figure("N") is None
    assert chord_figure("X") is None


def test_colon_chord_labels_recognized_on_the_note_staff() -> None:
    # Regression: ChordMini labels ("C:maj", "A#:7/G#") used to be all
    # "unrecognized"; chord symbols now live on the note staff (lead sheet),
    # not on a separate empty staff.
    from music_workbench.score.build import build_score
    from music_workbench.score.key import estimate_key

    notes = []
    for i in range(8):
        for p in [60, 64, 67, 71]:
            notes.append(Note(pitch=p, onset=i * 0.5, offset=i * 0.5 + 0.5, instrument="unknown"))
    result = _result(notes)
    chords = [
        ChordSegment(0.0, 2.0, "C:maj"),
        ChordSegment(2.0, 4.0, "A#:7/G#"),
        ChordSegment(4.0, 6.0, "N"),
    ]
    options = ScoreOptions(key="C major", include_chords=True)
    tonic, mode, _ = estimate_key(notes)
    score, warnings = build_score(result, chords, options, tonic, mode)
    assert not any("Unrecognized chords" in w for w in warnings)
    assert len(score.parts) == 1, "chord symbols must not create a separate staff"
    symbols = list(score.parts[0].recurse().getElementsByClass("ChordSymbol"))
    assert [cs.figure for cs in symbols] == ["Cmaj", "A#7/G#"]


def test_chord_grid_merges_duplicates_and_drops_collisions() -> None:
    from music_workbench.score.build import build_score

    notes = [
        Note(pitch=60, onset=i * 0.5, offset=i * 0.5 + 0.5, instrument="unknown") for i in range(8)
    ]
    chords = [
        ChordSegment(0.0, 1.0, "F:maj"),
        ChordSegment(1.0, 2.0, "F:maj"),  # consecutive duplicate -> merged
        ChordSegment(2.0, 2.5, "C:7"),
        ChordSegment(2.25, 3.0, "G:7"),  # collides with C7 -> dropped
        ChordSegment(4.0, 8.0, "F:maj"),
    ]
    score, warnings = build_score(
        _result(notes), chords, ScoreOptions(key="F major", include_chords=True), "F", "major"
    )
    assert not any("Unrecognized" in w for w in warnings)
    figures = [cs.figure for cs in score.parts[0].recurse().getElementsByClass("ChordSymbol")]
    assert figures == ["Fmaj", "C7", "Fmaj"], figures


def test_offgrid_note_offsets_do_not_break_export(tmp_path: Path) -> None:
    # Regression: the end-of-part pad rest used to be placed at the raw (off-grid)
    # note offset, leaving an inexpressible gap rest -> MusicXMLExportException.
    notes = [
        Note(pitch=60, onset=i * 0.5, offset=i * 0.5 + 0.37, instrument="unknown")
        for i in range(40)
    ]
    sr = score_from_transcription(
        _result(notes),
        options=ScoreOptions(key="C major"),
        output_dir=tmp_path,
        progress=lambda f, m: None,
    )
    assert sr.musicxml_path.exists()
    assert sr.musicxml_path.read_bytes()[:5] == b"<?xml"


def test_score_title_option_lands_in_musicxml(tmp_path: Path) -> None:
    sr = score_from_transcription(
        _result(_c_major_notes()),
        options=ScoreOptions(key="C major", title="mon_morceau - vocals"),
        output_dir=tmp_path,
        progress=lambda f, m: None,
    )
    xml = sr.musicxml_path.read_text(encoding="utf-8")
    assert "mon_morceau - vocals" in xml
    # No default "Music21" composer credit, no staff labels in the engraving.
    assert "Music21" not in xml
    assert "<part-name>" not in xml


def test_simultaneous_notes_become_real_chords(tmp_path: Path) -> None:
    # Regression: notes sharing an onset used to export as sequential <note>
    # (no <chord/>), so the PDF rendered chords note-by-note.
    notes = []
    for i, chord in enumerate([[60, 64, 67], [62, 65, 69]]):
        for p in chord:
            notes.append(Note(pitch=p, onset=i * 1.0, offset=i * 1.0 + 0.9, instrument="unknown"))
    sr = score_from_transcription(
        _result(notes),
        options=ScoreOptions(key="C major"),
        output_dir=tmp_path,
        progress=lambda f, m: None,
    )
    xml = sr.musicxml_path.read_text(encoding="utf-8")
    # Pitched <note> elements only: the end-of-part pad rest is also a <note>.
    pitched = re.findall(r"<note>(?:(?!</note>).)*<pitch>", xml, re.S)
    assert len(pitched) == 6
    assert len(re.findall(r"<chord\s*/?>", xml)) == 4  # 2 extra notes per chord


def test_wide_range_split_into_treble_and_bass_staves() -> None:
    from music21 import clef as m21clef

    from music_workbench.score.build import build_score

    notes = []
    for i, (low, high) in enumerate([([36, 43, 48], [64, 67, 72]), ([38, 45], [65, 69])]):
        for p in low + high:
            notes.append(Note(pitch=p, onset=i * 2.0, offset=i * 2.0 + 1.8, instrument="unknown"))
    score, _ = build_score(_result(notes), None, ScoreOptions(key="C major"), "C", "major")
    assert len(score.parts) == 2
    clefs = [type(p.recurse().getElementsByClass(m21clef.Clef)[0]) for p in score.parts]
    assert clefs == [m21clef.TrebleClef, m21clef.BassClef]
    # both staves span the same number of measures
    counts = {len(p.getElementsByClass("Measure")) for p in score.parts}
    assert len(counts) == 1


def test_clef_follows_tessitura() -> None:
    from music21 import clef as m21clef

    from music_workbench.score.build import build_score

    low = _result(
        [
            Note(pitch=36 + i, onset=i * 0.5, offset=i * 0.5 + 0.5, instrument="unknown")
            for i in range(8)
        ]
    )
    high = _result(
        [
            Note(pitch=84 + (i % 4), onset=i * 0.5, offset=i * 0.5 + 0.5, instrument="unknown")
            for i in range(8)
        ]
    )
    for result, expected in ((low, m21clef.BassClef), (high, m21clef.TrebleClef)):
        score, _ = build_score(result, None, ScoreOptions(key="C major"), "C", "major")
        clef = score.parts[0].recurse().getElementsByClass(m21clef.Clef)[0]
        assert isinstance(clef, expected), f"expected {expected}, got {clef}"


def test_quantization_warning_when_no_beat_grid(tmp_path: Path) -> None:
    sr = score_from_transcription(
        _result(_c_major_notes()),
        options=ScoreOptions(key="C major"),
        output_dir=tmp_path,
        progress=lambda f, m: None,
    )
    assert any("quantization" in w.lower() for w in sr.warnings)


def test_progress_is_mandatory_and_reaches_100_percent(tmp_path: Path) -> None:
    calls, cb = _collecting_progress()
    sr = score_from_transcription(
        _result(_c_major_notes()),
        options=ScoreOptions(key="C major"),
        output_dir=tmp_path,
        progress=cb,
    )
    assert sr.musicxml_path.exists()
    assert calls, "progress callback must be called"
    fractions = [f for f, _ in calls]
    assert all(0.0 <= f <= 1.0 for f in fractions)
    assert fractions == sorted(fractions), "progress must be monotonic"
    assert fractions[-1] == 1.0, "progress must end at 1.0"


def test_score_cache_hit_skips_rebuild(tmp_path: Path) -> None:
    result = _result(_c_major_notes())
    options = ScoreOptions(key="C major")
    calls, cb = _collecting_progress()
    first = score_from_transcription(result, options=options, output_dir=tmp_path, progress=cb)
    calls2, cb2 = _collecting_progress()
    second = score_from_transcription(result, options=options, output_dir=tmp_path, progress=cb2)
    assert second.musicxml_path == first.musicxml_path
    assert any("cache" in w.lower() for w in second.warnings)
    assert calls2[-1] == (1.0, "Score reloaded from cache")


def test_score_cache_miss_on_changed_options(tmp_path: Path) -> None:
    result = _result(_c_major_notes())
    score_from_transcription(
        result, options=ScoreOptions(key="C major"), output_dir=tmp_path, progress=lambda f, m: None
    )
    calls, cb = _collecting_progress()
    rebuilt = score_from_transcription(
        result, options=ScoreOptions(key="G major"), output_dir=tmp_path, progress=cb
    )
    assert not any("cache" in w.lower() for w in rebuilt.warnings)
    assert calls[-1][0] == 1.0
