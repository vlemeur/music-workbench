"""Unit tests for the bench tasks (transcription + chords): metrics, GT, cache.

All synthetic — no dataset, no checkpoint, no network. The mir_eval-backed
metric functions are exercised against the real mir_eval (locked dep).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from music_workbench.bench import gt, metrics
from music_workbench.bench.cache import BenchCache
from music_workbench.bench.manifest import Excerpt
from music_workbench.transcription.models import Note


def _note(
    pitch: int, onset: float, offset: float, instrument: str | None = "acoustic_piano"
) -> Note:
    return Note(pitch=pitch, onset=onset, offset=offset, instrument=instrument or "unknown")


# --- transcription_f1 (mir_eval.transcription, MuScriptor protocol) ---------


def test_transcription_f1_identical_notes() -> None:
    ref = [_note(60, 0.0, 1.0), _note(64, 1.0, 2.0)]
    out = metrics.transcription_f1(ref, list(ref))
    assert out["onset_f1"] == pytest.approx(1.0)
    assert out["offset_f1"] == pytest.approx(1.0)
    assert out["frame_f1"] == pytest.approx(1.0)
    assert out["multi_f1"] == pytest.approx(1.0)


def test_transcription_f1_half_matched() -> None:
    ref = [_note(60, 0.0, 1.0), _note(64, 1.0, 2.0)]
    est = [_note(60, 0.0, 1.0)]
    out = metrics.transcription_f1(ref, est)
    assert out["onset_f1"] == pytest.approx(2 / 3)
    assert out["frame_f1"] == pytest.approx(2 / 3)


def test_transcription_f1_onset_window_50ms() -> None:
    # 40 ms late: inside the ±50 ms onset window -> onset F1 stays 1.0
    ref = [_note(60, 0.0, 1.0)]
    est = [_note(60, 0.04, 1.0)]
    assert metrics.transcription_f1(ref, est)["onset_f1"] == pytest.approx(1.0)
    # 60 ms late: outside -> onset F1 drops to 0
    est = [_note(60, 0.06, 1.0)]
    assert metrics.transcription_f1(ref, est)["onset_f1"] == pytest.approx(0.0)


def test_transcription_f1_multi_requires_instrument() -> None:
    ref = [_note(60, 0.0, 1.0, "acoustic_piano")]
    est_no_inst = [_note(60, 0.0, 1.0, None)]  # "unknown" -> no instrument identity
    out = metrics.transcription_f1(ref, est_no_inst)
    assert np.isnan(out["multi_f1"])
    assert out["onset_f1"] == pytest.approx(1.0)  # pitch metrics unaffected
    est_wrong_inst = [_note(60, 0.0, 1.0, "violin")]
    assert metrics.transcription_f1(ref, est_wrong_inst)["multi_f1"] == pytest.approx(0.0)


def test_transcription_f1_empty_side() -> None:
    out = metrics.transcription_f1([], [_note(60, 0.0, 1.0)])
    assert out["onset_f1"] == 0.0 and np.isnan(out["multi_f1"])


def test_transcription_f1_drops_zero_duration_notes() -> None:
    """mir_eval requires strictly positive durations: degenerate notes
    (offset == onset, emitted by some backends) are dropped on BOTH sides."""
    ref = [_note(60, 0.0, 1.0), _note(64, 1.0, 1.0)]  # second is zero-duration
    est = [_note(60, 0.0, 1.0), _note(67, 2.0, 2.0)]  # second is zero-duration
    out = metrics.transcription_f1(ref, est)
    assert out["onset_f1"] == pytest.approx(1.0)  # only the real notes count
    assert out["multi_f1"] == pytest.approx(1.0)


# --- chord_csr (mir_eval.chord, segment-majority sampling) -------------------


def test_chord_csr_identical() -> None:
    iv = np.array([[0.0, 2.0], [2.0, 4.0]])
    out = metrics.chord_csr(iv, ["C", "G:min"], iv, ["C", "G:min"])
    assert out["csr_exact"] == pytest.approx(1.0)
    assert out["csr_majmin"] == pytest.approx(1.0)
    assert out["csr_mirex"] == pytest.approx(1.0)


def test_chord_csr_exact_vs_majmin_differ() -> None:
    # ref C:7 vs est C — same majmin class, different exact label
    iv = np.array([[0.0, 2.0]])
    out = metrics.chord_csr(iv, ["C:7"], iv, ["C"])
    assert out["csr_exact"] == pytest.approx(0.0)
    assert out["csr_majmin"] == pytest.approx(1.0)


def test_chord_csr_sanitizes_slash_chords() -> None:
    """Backends emit slash chords (G:maj/B) that mir_eval 0.8 rejects: the bass
    is dropped and scoring proceeds (documented: Exact compares root+quality)."""
    iv = np.array([[0.0, 2.0]])
    out = metrics.chord_csr(iv, ["G"], iv, ["G:maj/B"])
    # bass dropped, but Exact keeps the full label: "G" != "G:maj"; MajMin agrees
    assert out["csr_exact"] == pytest.approx(0.0)
    assert out["csr_majmin"] == pytest.approx(1.0)
    out_same = metrics.chord_csr(iv, ["G:maj"], iv, ["G:maj/B"])
    assert out_same["csr_exact"] == pytest.approx(1.0)
    out2 = metrics.chord_csr(iv, ["G"], iv, ["G:min/B"])
    assert out2["csr_exact"] == pytest.approx(0.0)
    # fully invalid label falls back to N (no chord)
    out3 = metrics.chord_csr(iv, ["N"], iv, ["???"])
    assert out3["csr_exact"] == pytest.approx(1.0)


def test_chord_csr_segment_majority_sampling() -> None:
    # ref segment [0,4] C; est splits it 50/50 C / G -> majority is a tie, mir_eval
    # picks one deterministically; either way the weighted score is 0.5.
    ref = np.array([[0.0, 4.0]])
    est = np.array([[0.0, 2.0], [2.0, 4.0]])
    out = metrics.chord_csr(ref, ["C"], est, ["C", "G"])
    assert out["csr_exact"] == pytest.approx(0.5)


# --- GT: GM mapping + derived chord GT ---------------------------------------


def test_gm_program_to_mt3_group() -> None:
    assert gt.gm_program_to_mt3_group(0) == "acoustic_piano"
    assert gt.gm_program_to_mt3_group(4) == "electric_piano"
    assert gt.gm_program_to_mt3_group(0, is_drum=True) == "drums"
    assert gt.gm_program_to_mt3_group(46) == "orchestral_harp"
    with pytest.raises(ValueError, match="No MT3 group"):
        gt.gm_program_to_mt3_group(200)


def test_transcription_gt_maestro_window(tmp_path: Path) -> None:
    """Synthetic MAESTRO excerpt: GT notes shifted by start_s and clipped."""
    import pretty_midi

    excerpt = Excerpt(id="maestro/2008/piece.wav", dataset="maestro", source_id="2008/piece.wav")
    ex_dir = tmp_path / "maestro" / "excerpts" / "2008/piece.wav"
    ex_dir.mkdir(parents=True)
    (ex_dir / "mixture.wav").write_bytes(b"")  # only provenance is read
    (ex_dir / "provenance.json").write_text(
        json.dumps({"start_s": 10.0, "seconds": 60.0}), encoding="utf-8"
    )
    midi_dir = tmp_path / "maestro" / "midi" / "2008"
    midi_dir.mkdir(parents=True)
    # official metadata maps audio_filename -> midi_filename (.midi extension)
    (tmp_path / "maestro" / "maestro-v3.0.0.json").write_text(
        json.dumps(
            {
                "audio_filename": {"0": "2008/piece.wav"},
                "midi_filename": {"0": "2008/piece.midi"},
            }
        ),
        encoding="utf-8",
    )
    pm = pretty_midi.PrettyMIDI()
    inst = pretty_midi.Instrument(program=0)
    inst.notes.append(pretty_midi.Note(velocity=80, pitch=60, start=10.5, end=11.0))  # in window
    inst.notes.append(pretty_midi.Note(velocity=80, pitch=62, start=5.0, end=6.0))  # before window
    # after the window: excluded
    inst.notes.append(pretty_midi.Note(velocity=80, pitch=64, start=200.0, end=201.0))
    pm.instruments.append(inst)
    pm.write(str(midi_dir / "piece.midi"))

    notes = gt.transcription_gt(excerpt, eval_root=tmp_path)
    assert notes is not None
    assert len(notes) == 1
    assert notes[0].pitch == 60
    assert notes[0].onset == pytest.approx(0.5)
    assert notes[0].instrument == "acoustic_piano"


def test_transcription_gt_moisesdb_is_none(tmp_path: Path) -> None:
    excerpt = Excerpt(id="moisesdb/abc", dataset="moisesdb", source_id="abc")
    assert gt.transcription_gt(excerpt, eval_root=tmp_path) is None


# --- URMP ---------------------------------------------------------------------


def test_urmp_instrument_to_mt3_group_justified_table() -> None:
    # URMP_doc.pdf Table 2 abbreviations, one justified entry each
    assert gt.URMP_INSTRUMENT_TO_MT3_GROUP["vn"] == "violin"
    assert gt.URMP_INSTRUMENT_TO_MT3_GROUP["db"] == "contrabass"
    assert gt.URMP_INSTRUMENT_TO_MT3_GROUP["sax"] == "soprano_and_alto_sax"
    assert gt.URMP_INSTRUMENT_TO_MT3_GROUP["tba"] == "tuba"
    # every URMP instrument honestly lands in the residual "other" stem
    assert set(gt.URMP_INSTRUMENT_TO_STEM.values()) == {"other"}
    assert set(gt.URMP_INSTRUMENT_TO_STEM) == set(gt.URMP_INSTRUMENT_TO_MT3_GROUP)


def test_hz_to_midi_pitch() -> None:
    assert gt._hz_to_midi_pitch(440.0) == 69
    assert gt._hz_to_midi_pitch(261.626) == 60


def test_urmp_gt_notes_window_and_instruments(tmp_path: Path) -> None:
    """Synthetic URMP excerpt: Notes_*.txt (onset / Hz / dur), window-shifted."""
    piece = "01_Jupiter_vn_vc"
    excerpt = Excerpt(id=f"urmp/{piece}", dataset="urmp", source_id=piece)
    ex_dir = tmp_path / "urmp" / piece
    ex_dir.mkdir(parents=True)
    (ex_dir / "mixture.wav").write_bytes(b"")
    (ex_dir / "provenance.json").write_text(
        json.dumps({"start_s": 5.0, "seconds": 60.0}), encoding="utf-8"
    )
    # A4 = 440 Hz at t=5.5 (in window -> onset 0.5), 1 s; C4 at t=1 (before window)
    (ex_dir / f"Notes_1_vn_{piece}.txt").write_text("5.5\t440.0\t1.0\n1.0\t261.626\t0.5\n")
    (ex_dir / f"Notes_2_vc_{piece}.txt").write_text("5.5\t130.813\t2.0\n")  # C3
    notes = gt.urmp_gt_notes(excerpt, eval_root=tmp_path)
    assert len(notes) == 2  # the pre-window note is dropped
    by_pitch = {n.pitch: n for n in notes}
    assert by_pitch[69].onset == pytest.approx(0.5) and by_pitch[69].instrument == "violin"
    assert by_pitch[48].instrument == "cello" and by_pitch[48].offset == pytest.approx(2.5)


# --- Chord probe (IDMT-SMT-CHORDS, rich GT) -----------------------------------


def test_quality_of_rich_labels() -> None:
    from music_workbench.bench.chord_probe import _quality_of

    assert _quality_of("C:maj") == "maj" or _quality_of("C") == "maj"
    assert _quality_of("C") == "maj"
    assert _quality_of("A:min") == "min"
    assert _quality_of("G:7") == "7"
    assert _quality_of("Bb:maj7") == "maj7"
    assert _quality_of("D:min7") == "min7"
    assert _quality_of("F#:min7b5") == "min7b5"
    assert _quality_of("C:5") == "power"
    assert _quality_of("N") == "N"
    assert _quality_of("C/E") == "maj"  # slash dropped by sanitize first


def test_idmt_gt_lab_per_category(tmp_path: Path) -> None:
    from music_workbench.bench.chord_probe import idmt_gt, idmt_wavs

    # IDMT layout: one annotation .lab per category dir, shared by that
    # category's wavs (same progression rendered with different samplers).
    root = tmp_path / "idmt_chords"
    ng = root / "non_guitar"
    ng.mkdir(parents=True)
    (ng / "piano_a.wav").write_bytes(b"")
    (ng / "piano_b.wav").write_bytes(b"")
    (ng / "non_guitar_annotation.lab").write_text(
        "0.0\t2.0\tC:maj\n2.0\t4.0\tA:min7\n", encoding="utf-8"
    )
    gt = idmt_gt(root)
    assert sorted(gt) == ["piano_a.wav", "piano_b.wav"]
    iv, labels = gt["piano_a.wav"]
    assert iv.tolist() == [[0.0, 2.0], [2.0, 4.0]]
    assert labels == ["C:maj", "A:min7"]
    assert gt["piano_b.wav"][1] == labels  # same category lab
    assert sorted(w.name for w in idmt_wavs(root)) == ["piano_a.wav", "piano_b.wav"]


def test_render_probe_markdown() -> None:
    from music_workbench.bench.report import render_probe_markdown

    agg = {
        "madmom": {
            "csr_mean": {"csr_exact": 0.5, "csr_majmin": 0.8, "csr_mirex": 0.7},
            "per_quality_exact": {"maj": 0.9, "min7": 0.3},
            "unique_labels_est": 65,
            "n_wavs": 4,
        }
    }
    md = render_probe_markdown(agg)
    assert "| backend |" in md and "madmom" in md and "0.50" in md


@pytest.mark.slow
def test_urmp_groups_are_valid_mt3_group_names() -> None:
    import importlib

    pytest.importorskip("muscriptor")
    mt3 = importlib.import_module("muscriptor.tokenizer.mt3")  # importlib: CI ty is extra-free
    invalid = set(gt.URMP_INSTRUMENT_TO_MT3_GROUP.values()) - set(mt3.MT3_FULL_PLUS_GROUP_NAMES)
    assert not invalid


def _make_urmp_excerpt(tmp_path: Path, piece: str = "01_Jupiter_vn_vc") -> tuple[Excerpt, Path]:
    """Synthetic URMP excerpt dir: provenance (tracks) + oracle stems + notes."""
    import soundfile as sf

    excerpt = Excerpt(id=f"urmp/{piece}", dataset="urmp", source_id=piece)
    ex_dir = tmp_path / "urmp" / piece
    ex_dir.mkdir(parents=True)
    sr = 16000
    t = np.arange(sr * 2) / sr
    for n, instr, freq in ((1, "vn", 440.0), (2, "vc", 220.0)):
        sf.write(str(ex_dir / f"stem_{n}_{instr}.wav"), 0.1 * np.sin(2 * np.pi * freq * t), sr)
        (ex_dir / f"Notes_{n}_{instr}_{piece}.txt").write_text(
            "0.5\t440.0\t1.0\n1.5\t220.0\t0.5\n", encoding="utf-8"
        )
    sf.write(str(ex_dir / "mixture.wav"), 0.1 * np.sin(2 * np.pi * 440 * t), sr)
    (ex_dir / "provenance.json").write_text(
        json.dumps(
            {
                "start_s": 0.0,
                "seconds": 2.0,
                "tracks": [{"n": 1, "instrument": "vn"}, {"n": 2, "instrument": "vc"}],
            }
        ),
        encoding="utf-8",
    )
    return excerpt, ex_dir


def test_urmp_tracks_and_track_notes(tmp_path: Path) -> None:
    excerpt, _ = _make_urmp_excerpt(tmp_path)
    tracks = gt.urmp_tracks(excerpt, eval_root=tmp_path)
    assert [t["n"] for t in tracks] == [1, 2]
    assert tracks[0]["mt3_group"] == "violin" and tracks[0]["has_stem"]
    notes = gt.urmp_track_notes(excerpt, 2, eval_root=tmp_path)
    assert len(notes) == 2 and all(n.instrument == "cello" for n in notes)
    assert notes[0].pitch == 69 and notes[1].pitch == 57  # 440 Hz, 220 Hz
    with pytest.raises(ValueError, match="track 9"):
        gt.urmp_track_notes(excerpt, 9, eval_root=tmp_path)


def test_app_separator_check_synthetic(tmp_path: Path) -> None:
    """Mini-check: 6-stem 'other' stem vs oracle stems, SDR per instrument."""
    import soundfile as sf

    from music_workbench.bench.cache import BenchCache
    from music_workbench.bench.registry import get_model
    from music_workbench.bench.transcription import STEM_MODEL_ID, app_separator_check

    excerpt, ex_dir = _make_urmp_excerpt(tmp_path)
    cache = BenchCache(root=tmp_path / "bench")
    # fake the cached separator output: other stem = the violin oracle stem
    model = get_model(STEM_MODEL_ID)
    other_dir = (
        cache.stems_dir("separation", STEM_MODEL_ID, excerpt.id) / model.model_name / "mixture"
    )
    other_dir.mkdir(parents=True)
    audio, sr = sf.read(str(ex_dir / "stem_1_vn.wav"))
    sf.write(str(other_dir / "other.wav"), audio, sr)
    check = app_separator_check([excerpt], cache, eval_root=tmp_path)
    rows = check["per_excerpt"][excerpt.id]
    assert len(rows) == 2
    # track 1 (vn): other == oracle -> high SDR; track 2 (vc): mismatch -> low SDR
    assert rows[0]["instrument"] == "vn" and rows[0]["sdr_db"] > 10
    assert rows[1]["instrument"] == "vc" and rows[1]["sdr_db"] < rows[0]["sdr_db"]


# --- cache variants ------------------------------------------------------------


def test_cache_variant_roundtrip(tmp_path: Path) -> None:
    cache = BenchCache(root=tmp_path)
    cache.store("transcription", "m", "moisesdb/x", {"f1": {}}, "mix-off")
    cache.store("transcription", "m", "moisesdb/x", {"f1": {}}, "stem-on")
    cache.store("transcription", "m", "moisesdb/x", {"f1": {}})  # plain
    assert cache.has("transcription", "m", "moisesdb/x", "mix-off")
    assert not cache.has("transcription", "m", "moisesdb/x", "mix-on")
    assert len(cache.iter_results("transcription", "m", "mix-off")) == 1
    assert len(cache.iter_results("transcription", "m")) == 1  # plain only, no "--" files
    assert len(cache.iter_results("transcription", "m", "stem-on")) == 1
    # variant=None reads ALL files, variants included (cross-variant aggregation)
    assert len(cache.iter_results("transcription", "m", variant=None)) == 3


# --- aggregation ---------------------------------------------------------------


def test_aggregate_counts_finite_only() -> None:
    agg = metrics.aggregate([1.0, float("nan"), 3.0])
    assert agg["n"] == 2 and agg["n_total"] == 3
    assert agg["mean"] == pytest.approx(2.0)


@pytest.mark.slow
def test_gm_groups_are_valid_mt3_group_names() -> None:
    """Every mapped group must exist in muscriptor's MT3_FULL_PLUS taxonomy."""
    import importlib

    pytest.importorskip("muscriptor")
    mt3 = importlib.import_module("muscriptor.tokenizer.mt3")  # importlib: CI ty is extra-free
    invalid = set(gt.GM_PROGRAM_TO_MT3_GROUP.values()) - set(mt3.MT3_FULL_PLUS_GROUP_NAMES)
    assert not invalid
