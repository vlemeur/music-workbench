"""Unit tests for the pure logic of the chord-detection benchmark.

CSR, frame accuracy, label normalization (majmin / full vocabularies), lab
parsing, aggregation, table rendering, track discovery and the synthetic
fixture — no model inference involved.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import soundfile as sf

from music_workbench.chords.bench import (
    ChordMetricRecord,
    aggregate_chord_metrics,
    find_chord_tracks,
    make_synthetic_chord_track,
    render_chord_table,
)
from music_workbench.chords.metrics import (
    ChordSegment,
    chord_symbol_recall,
    evaluate_pair,
    frame_accuracy,
    normalize_label,
    parse_lab_text,
    read_lab,
)

SAMPLE_RATE = 44100


def seg(start: float, end: float, label: str) -> ChordSegment:
    return ChordSegment(start=start, end=end, label=label)


# ---------------------------------------------------------------------------
# Lab parsing
# ---------------------------------------------------------------------------


def test_parse_lab_text_sorts_and_joins_labels() -> None:
    text = "1.0\t2.0\tC:maj\n0.0\t1.0\tA:min\n\n0.5\t0.6\tC:maj 7\n"
    segments = parse_lab_text(text)
    assert [(s.start, s.end, s.label) for s in segments] == [
        (0.0, 1.0, "A:min"),
        (0.5, 0.6, "C:maj 7"),
        (1.0, 2.0, "C:maj"),
    ]


def test_parse_lab_text_rejects_bad_lines() -> None:
    with pytest.raises(ValueError, match="Invalid .lab line 1"):
        parse_lab_text("0.0 1.0\n")
    with pytest.raises(ValueError, match="end < start"):
        parse_lab_text("2.0\t1.0\tC:maj\n")


def test_read_lab_roundtrip(tmp_path: Path) -> None:
    lab = tmp_path / "song.lab"
    lab.write_text("0.0\t1.0\tC:maj\n1.0\t2.0\tG:7\n", encoding="utf-8")
    assert [s.label for s in read_lab(lab)] == ["C:maj", "G:7"]


# ---------------------------------------------------------------------------
# Label normalization
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("label", "majmin", "full"),
    [
        ("C", "C:maj", "C:maj"),
        ("C:maj", "C:maj", "C:maj"),
        ("C:maj7", "C:maj", "C:maj7"),
        ("C:7", "C:maj", "C:7"),
        ("A:m", "A:min", "A:min"),
        ("A:min7", "A:min", "A:min7"),
        ("E:dim", "E:min", "E:dim"),
        ("F#:aug", "F#:maj", "F#:aug"),
        ("G:sus4", "G:maj", "G:sus4"),
        ("N", "N", "N"),
        ("C/G", "C:maj", "C:maj"),  # slash bass stripped
        ("H:maj", "N", "N"),  # unknown root
    ],
)
def test_normalize_label(label: str, majmin: str, full: str) -> None:
    assert normalize_label(label, "majmin") == majmin
    assert normalize_label(label, "full") == full


def test_normalize_label_rejects_unknown_vocabulary() -> None:
    with pytest.raises(ValueError, match="Unknown vocabulary"):
        normalize_label("C", "mirex")


# ---------------------------------------------------------------------------
# CSR
# ---------------------------------------------------------------------------


def test_csr_perfect_match_is_one() -> None:
    ref = [seg(0.0, 1.0, "C:maj"), seg(1.0, 3.0, "A:min")]
    est = [seg(0.0, 1.0, "C:maj7"), seg(1.0, 3.0, "A:m")]  # same majmin classes
    assert chord_symbol_recall(ref, est, "majmin") == 1.0
    # In the full vocabulary C:maj7 != C:maj but A:m is aliased to A:min, so
    # only the 2 s A segment matches: CSR = 2/3.
    assert chord_symbol_recall(ref, est, "full") == pytest.approx(2.0 / 3.0)


def test_csr_duration_weighted() -> None:
    # 3 s of C (correct), 1 s of G (estimated as C): CSR = 3/4.
    ref = [seg(0.0, 3.0, "C:maj"), seg(3.0, 4.0, "G:maj")]
    est = [seg(0.0, 4.0, "C:maj")]
    assert chord_symbol_recall(ref, est, "majmin") == pytest.approx(0.75)


def test_csr_uses_max_overlap_estimate_segment() -> None:
    # The estimate splits the reference segment in two; the max-overlap half
    # decides the match.
    ref = [seg(0.0, 2.0, "C:maj")]
    est = [seg(0.0, 1.5, "C:maj"), seg(1.5, 2.0, "G:maj")]
    assert chord_symbol_recall(ref, est, "majmin") == 1.0
    est_swapped = [seg(0.0, 0.5, "C:maj"), seg(0.5, 2.0, "G:maj")]
    assert chord_symbol_recall(ref, est_swapped, "majmin") == 0.0


def test_csr_empty_inputs() -> None:
    assert chord_symbol_recall([], [], "majmin") == 0.0
    ref = [seg(0.0, 1.0, "C:maj")]
    assert chord_symbol_recall(ref, [], "majmin") == 0.0


def test_csr_no_chord_matches_no_chord() -> None:
    ref = [seg(0.0, 1.0, "N")]
    est = [seg(0.0, 1.0, "N")]
    assert chord_symbol_recall(ref, est, "majmin") == 1.0


# ---------------------------------------------------------------------------
# Frame accuracy
# ---------------------------------------------------------------------------


def test_frame_accuracy_perfect() -> None:
    ref = [seg(0.0, 1.0, "C:maj"), seg(1.0, 2.0, "G:maj")]
    est = [seg(0.0, 1.0, "C"), seg(1.0, 2.0, "G:7")]
    assert frame_accuracy(ref, est, "majmin", hop_s=0.1, duration_s=2.0) == 1.0


def test_frame_accuracy_half_wrong() -> None:
    ref = [seg(0.0, 1.0, "C:maj"), seg(1.0, 2.0, "G:maj")]
    est = [seg(0.0, 1.0, "C:maj"), seg(1.0, 2.0, "C:maj")]
    assert frame_accuracy(ref, est, "majmin", hop_s=0.1, duration_s=2.0) == pytest.approx(0.5)


def test_frame_accuracy_rejects_bad_hop() -> None:
    with pytest.raises(ValueError, match="hop_s"):
        frame_accuracy([seg(0.0, 1.0, "C")], [seg(0.0, 1.0, "C")], hop_s=0.0)


def test_evaluate_pair_reports_both_vocabularies() -> None:
    ref = [seg(0.0, 1.0, "C:maj7")]
    est = [seg(0.0, 1.0, "C:maj")]
    metrics = evaluate_pair(ref, est, duration_s=1.0, hop_s=0.1)
    assert metrics["csr_majmin"] == 1.0
    assert metrics["csr_full"] == 0.0
    assert metrics["frame_acc_majmin"] == 1.0
    assert metrics["frame_acc_full"] == 0.0


# ---------------------------------------------------------------------------
# Aggregation and table rendering
# ---------------------------------------------------------------------------


def test_aggregate_chord_metrics_rows() -> None:
    records = [
        ChordMetricRecord("madmom", "mix", "majmin", "CSR", "a", 0.8),
        ChordMetricRecord("madmom", "mix", "majmin", "CSR", "b", 0.6),
        ChordMetricRecord("madmom", "other_stem", "majmin", "CSR", "a", 0.9),
        ChordMetricRecord("chordmini_chordnet", "mix", "full", "frame accuracy", "a", 0.5),
    ]
    rows = aggregate_chord_metrics(records)
    # Conditions are rendered with their human-readable label.
    by_key = {(r["model"], r["condition"], r["vocabulary"], r["metric"]): r for r in rows}
    row = by_key[("madmom", "full mix", "majmin", "CSR")]
    assert row["mean"] == pytest.approx(0.7)
    assert row["std"] == pytest.approx(0.1414213562373095)
    assert row["n"] == 2
    assert by_key[("madmom", "other stem (htdemucs)", "majmin", "CSR")]["mean"] == 0.9
    assert len(rows) == 3


def test_render_chord_table_placeholder_and_rows() -> None:
    placeholder = render_chord_table([])
    assert "| Model | Condition | Vocabulary | Metric | Mean | Std | n tracks |" in placeholder
    assert "just bench-chords" in placeholder
    rows = aggregate_chord_metrics(
        [ChordMetricRecord("madmom", "mix", "majmin", "CSR", "a", 0.812)]
    )
    table = render_chord_table(rows)
    assert "| madmom | full mix | majmin | CSR | 0.812 | 0.000 | 1 |" in table


# ---------------------------------------------------------------------------
# Track discovery and synthetic fixture
# ---------------------------------------------------------------------------


def test_find_chord_tracks_pairs_lab_and_audio(tmp_path: Path) -> None:
    corpus = tmp_path / "corpus"
    (corpus / "annotations").mkdir(parents=True)
    (corpus / "annotations" / "song1.lab").write_text("0.0\t1.0\tC:maj\n", encoding="utf-8")
    (corpus / "annotations" / "song2.lab").write_text("0.0\t1.0\tG:maj\n", encoding="utf-8")
    audio_dir = tmp_path / "audio"
    audio_dir.mkdir()
    sf.write(str(audio_dir / "song1.wav"), [0.0] * SAMPLE_RATE, SAMPLE_RATE)
    # song2 has no audio anywhere -> skipped with a warning.
    tracks = find_chord_tracks(corpus, audio_dir=audio_dir)
    assert [t.track_id for t in tracks] == ["song1"]
    assert tracks[0].audio.name == "song1.wav"


def test_find_chord_tracks_missing_corpus(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="download_chords"):
        find_chord_tracks(tmp_path / "nope")


def test_make_synthetic_chord_track(tmp_path: Path) -> None:
    track = make_synthetic_chord_track(tmp_path, sample_rate=SAMPLE_RATE)
    assert track.audio.exists() and track.lab.exists()
    segments = read_lab(track.lab)
    assert [s.label for s in segments] == ["C:maj", "G:maj", "A:min", "F:maj"]
    assert segments[-1].end == pytest.approx(6.0)
    data, sr = sf.read(str(track.audio), always_2d=True)
    assert sr == SAMPLE_RATE
    assert data.shape[0] == 6 * SAMPLE_RATE
