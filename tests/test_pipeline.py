"""Tests for scripts/pipeline.py orchestration and caching (backends faked)."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import soundfile as sf

PIPELINE_PATH = Path(__file__).parent.parent / "scripts" / "pipeline.py"


def _load_pipeline() -> Any:
    spec = importlib.util.spec_from_file_location("pipeline", PIPELINE_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _write_wav(path: Path) -> None:
    sr = 22050
    t = np.linspace(0, 0.2, int(sr * 0.2), endpoint=False)
    sf.write(str(path), (0.1 * np.sin(2 * np.pi * 440 * t)).astype("float32"), sr)


@pytest.fixture()
def pipeline(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    """Pipeline module with uploads/outputs redirected to tmp and backends faked."""
    module = _load_pipeline()
    uploads = tmp_path / "uploads"
    outputs = tmp_path / "outputs"
    uploads.mkdir()
    monkeypatch.setattr(module, "UPLOAD_DIR", uploads)
    monkeypatch.setattr(module, "OUTPUT_DIR", outputs)
    _write_wav(uploads / "song.wav")

    import music_workbench.chords.inspection as inspection
    import music_workbench.score as score_pkg
    import music_workbench.separation.workspace as workspace
    from music_workbench.transcription.basic_pitch_onnx.backend import BasicPitchOnnxBackend
    from music_workbench.transcription.models import Note, TranscriptionResult

    def fake_run_split(audio_path: Path, output_dir: Path, model: str, **kw: Any) -> Path:
        stems_dir = output_dir / audio_path.stem / f"stems_{model}"
        stems_dir.mkdir(parents=True, exist_ok=True)
        for stem in module._expected_stems(model, kw.get("backend", "bs-roformer")):
            _write_wav(stems_dir / f"{stem}.wav")
        return stems_dir

    def fake_predict_chords(input_wav: Path, output_lab: Path, **kw: Any) -> Path:
        output_lab.parent.mkdir(parents=True, exist_ok=True)
        output_lab.write_text("0.000\t1.000\tC:maj\n", encoding="utf-8")
        return output_lab

    def fake_transcribe(self: Any, path: Path, **kw: Any) -> TranscriptionResult:
        out_dir = Path(kw.get("output_dir") or ".")
        out = out_dir / f"{path.stem}_basic_pitch_onnx.mid"
        progress = kw["progress"]
        if out.exists():
            progress(1.0, "Existing result reloaded (cache)")
        else:
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(b"MThd fake")
            progress(1.0, "done")
        return TranscriptionResult(
            backend="basic-pitch-onnx",
            source=path,
            notes=[Note(pitch=60, onset=0.0, offset=0.5, instrument="unknown")],
            midi_path=out,
        )

    def fake_score(result: Any, **kw: Any) -> Path:
        out_dir = Path(kw.get("output_dir") or ".")
        out = out_dir / f"{result.source.stem}_score.musicxml"
        progress = kw["progress"]
        if out.exists():
            progress(1.0, "Score reloaded from cache")
        else:
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text("<score/>", encoding="utf-8")
            progress(1.0, "done")
        return out

    monkeypatch.setattr(workspace, "run_split", fake_run_split)
    monkeypatch.setattr(inspection, "predict_chords_for_stem", fake_predict_chords)
    monkeypatch.setattr(BasicPitchOnnxBackend, "transcribe", fake_transcribe)
    monkeypatch.setattr(score_pkg, "score_from_transcription", fake_score)
    return module, outputs


def _args(module: Any, *extra: str) -> Any:
    return module.build_parser().parse_args(list(extra))


def test_pipeline_full_run_then_all_cached(pipeline: Any) -> None:
    module, outputs = pipeline
    rows = module.run_pipeline(_args(module))
    assert {r["status"] for r in rows} == {"ran"}
    track_dir = outputs / "song"
    stems_dir = next(track_dir.glob("stems_*"))
    assert (stems_dir / "vocals.wav").exists()
    assert (stems_dir / "chords_vocals_chordmini_chordnet.lab").exists()
    assert (track_dir / "transcription" / "vocals_basic_pitch_onnx.mid").exists()
    assert (track_dir / "score" / "vocals_score.musicxml").exists()
    # every stem got every stage
    args = _args(module)
    n_stems = len(module._expected_stems(args.model, args.backend))
    assert len([r for r in rows if r["stage"].startswith("score:")]) == n_stems

    rows2 = module.run_pipeline(_args(module))
    assert {r["status"] for r in rows2} == {"cached"}


def test_pipeline_stems_only(pipeline: Any) -> None:
    module, outputs = pipeline
    rows = module.run_pipeline(_args(module, "--stems-only"))
    assert [r["stage"] for r in rows] == ["stems"]
    assert next((outputs / "song").glob("stems_*")).exists()
    assert not (outputs / "song" / "transcription").exists()


def test_pipeline_stem_filter_and_stages(pipeline: Any) -> None:
    module, outputs = pipeline
    module.run_pipeline(_args(module, "--stems-only"))  # stems first
    rows = module.run_pipeline(_args(module, "--stages", "transcribe,score", "--stem", "vocals"))
    stages = {r["stage"] for r in rows}
    assert stages == {"stems", "transcribe:vocals", "score:vocals"}
    assert (outputs / "song" / "transcription" / "vocals_basic_pitch_onnx.mid").exists()
    assert not (outputs / "song" / "transcription" / "drums_basic_pitch_onnx.mid").exists()


def test_pipeline_track_selection(pipeline: Any) -> None:
    module, _ = pipeline
    _write_wav(module.UPLOAD_DIR / "other.wav")
    rows = module.run_pipeline(_args(module, "--track", "other", "--stems-only"))
    assert [r["track"] for r in rows] == ["other"]
