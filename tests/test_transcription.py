"""Fast tests for the transcription common interface, registry, mapping, errors.

No model inference and no muscriptor import here: these must pass in CI
without the muscriptor extra (`just check`).
"""

from __future__ import annotations

from pathlib import Path

import pytest

from music_workbench.transcription import (
    DEFAULT_TRANSCRIPTION_BACKEND,
    STEM_TO_MT3_GROUPS,
    BackendUnavailableError,
    GatedModelError,
    MuscriptorGatedError,
    MuscriptorNotInstalledError,
    MuscriptorTokenMissingError,
    Note,
    TranscriptionError,
    TranscriptionResult,
    get_backend,
    list_backends,
    mt3_groups_for_stem,
)
from music_workbench.transcription.muscriptor_backend import MUSCRIPTOR_MODELS, MuScriptorBackend


def test_note_and_result_dataclasses() -> None:
    note = Note(pitch=60, onset=0.5, offset=1.0, instrument="acoustic_piano", velocity=90)
    assert note.pitch == 60 and note.velocity == 90
    result = TranscriptionResult(backend="x", source=Path("a.wav"), notes=[note])
    assert result.midi_path is None and result.model == ""


def test_registry_lists_backends_with_muscriptor_first() -> None:
    backends = list_backends()
    assert backends == ["muscriptor", "basic-pitch-onnx"]
    assert DEFAULT_TRANSCRIPTION_BACKEND == "basic-pitch-onnx"


def test_get_backend_instantiates_without_heavy_imports() -> None:
    bp = get_backend("basic-pitch-onnx")
    assert bp.name == "basic-pitch-onnx" and bp.requires_token is False
    mu = get_backend("muscriptor")
    assert mu.name == "muscriptor" and mu.requires_token is True
    assert isinstance(mu, MuScriptorBackend) and mu.model == "medium"


def test_get_backend_unknown_raises_with_available_list() -> None:
    with pytest.raises(ValueError, match="basic-pitch-onnx"):
        get_backend("nope")


def test_muscriptor_backend_rejects_unknown_model() -> None:
    with pytest.raises(ValueError, match="small"):
        MuScriptorBackend(model="huge")
    assert MUSCRIPTOR_MODELS == ("small", "medium", "large")


def test_mapping_structure_is_sane() -> None:
    assert set(STEM_TO_MT3_GROUPS) == {"piano", "guitar", "bass", "drums", "vocals", "other"}
    all_groups: list[str] = []
    for stem, groups in STEM_TO_MT3_GROUPS.items():
        assert groups, f"stem {stem} has no groups"
        all_groups.extend(groups)
    # no group assigned to two stems
    assert len(all_groups) == len(set(all_groups))
    # voice is owned by vocals, not by the residual "other"
    assert "voice" not in STEM_TO_MT3_GROUPS["other"]
    assert "voice" in STEM_TO_MT3_GROUPS["vocals"]


def test_mt3_groups_for_stem() -> None:
    assert mt3_groups_for_stem("piano") == ["acoustic_piano", "electric_piano", "organ"]
    assert mt3_groups_for_stem("drums") == ["drums"]
    with pytest.raises(ValueError, match="vocals"):
        mt3_groups_for_stem("kazoo")


def test_vendored_onnx_pipeline_without_checkpoint(synthetic_wav: Path) -> None:
    """Windowing/unwrap/note-creation run on 3.14 with NO model download."""
    import numpy as np

    from music_workbench.transcription.basic_pitch_onnx.constants import AUDIO_N_SAMPLES, FFT_HOP
    from music_workbench.transcription.basic_pitch_onnx.inference import (
        DEFAULT_OVERLAPPING_FRAMES,
        get_audio_input,
        unwrap_output,
    )
    from music_workbench.transcription.basic_pitch_onnx.note_creation import model_output_to_notes

    n_olap = DEFAULT_OVERLAPPING_FRAMES
    hop = AUDIO_N_SAMPLES - n_olap * FFT_HOP
    windows = list(get_audio_input(synthetic_wav, n_olap * FFT_HOP, hop))
    assert windows and windows[0][0].shape == (1, AUDIO_N_SAMPLES, 1)

    rng = np.random.default_rng(0)
    fake_batched = rng.random((len(windows), 172, 88)).astype("float32")
    unwrapped = unwrap_output(fake_batched, windows[0][2], n_olap, hop)
    assert unwrapped is not None and unwrapped.shape[1] == 88

    # synthetic model output with one note at MIDI pitch 60, frames 10..40
    frames = rng.random((100, 88)).astype("float32") * 0.1
    onsets = np.zeros((100, 88), dtype="float32")
    onsets[10, 60 - 21] = 0.9
    frames[10:40, 60 - 21] = 0.8
    contours = rng.random((100, 264)).astype("float32") * 0.1
    midi, events = model_output_to_notes(
        {"note": frames, "onset": onsets, "contour": contours},
        onset_thresh=0.5,
        frame_thresh=0.3,
        min_note_len=5,
    )
    assert any(e[2] == 60 for e in events)
    assert sum(len(i.notes) for i in midi.instruments) == len(events)


def test_basic_pitch_forwards_thresholds_to_predict_and_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, synthetic_wav: Path
) -> None:
    """frame/onset thresholds reach predict() and the cache sidecar key."""
    import music_workbench.transcription.basic_pitch_onnx.backend as bp

    seen: dict[str, float] = {}

    class _FakeMidi:
        def write(self, _path: str) -> None:
            Path(_path).write_bytes(b"MThd fake")

    def _fake_predict(path, model, **kwargs):
        seen.update(kwargs)
        return {}, _FakeMidi(), [(0.0, 0.5, 60, 0.9, None)]

    monkeypatch.setattr(
        bp.BasicPitchOnnxBackend, "_ensure_checkpoint", lambda self: tmp_path / "m.onnx"
    )
    import music_workbench.transcription.basic_pitch_onnx.inference as inf

    # backend.py imports OnnxModel/predict lazily from the inference module,
    # so patching the inference module attributes is enough.
    monkeypatch.setattr(inf, "OnnxModel", lambda p: object())
    monkeypatch.setattr(inf, "predict", _fake_predict)

    backend = bp.BasicPitchOnnxBackend()
    result = backend.transcribe(
        synthetic_wav,
        output_dir=tmp_path,
        progress=lambda f, m: None,
        frame_threshold=0.15,
        onset_threshold=0.4,
    )
    assert seen["frame_threshold"] == 0.15 and seen["onset_threshold"] == 0.4
    assert result.notes and result.notes[0].pitch == 60

    # Same thresholds -> cache hit, no second inference.
    seen.clear()
    again = backend.transcribe(
        synthetic_wav,
        output_dir=tmp_path,
        progress=lambda f, m: None,
        frame_threshold=0.15,
        onset_threshold=0.4,
    )
    assert not seen and again.notes == result.notes

    # Different threshold -> cache miss, inference re-runs.
    backend.transcribe(
        synthetic_wav,
        output_dir=tmp_path,
        progress=lambda f, m: None,
        frame_threshold=0.3,
        onset_threshold=0.4,
    )
    assert seen["frame_threshold"] == 0.3


def _cand(frame: float, onset: float, n_notes: float, n_onsets: float, max_simul: float) -> dict:
    return {
        "frame_threshold": frame,
        "onset_threshold": onset,
        "n_notes": n_notes,
        "n_onsets": n_onsets,
        "max_simul": max_simul,
        "chord_ratio": 0.5 if max_simul > 1 else 0.0,
    }


def test_choose_thresholds_prefers_highest_stable_frame() -> None:
    from music_workbench.transcription.basic_pitch_onnx.inference import choose_thresholds

    table = [
        _cand(0.10, 0.5, 100, 40, 4),
        _cand(0.15, 0.5, 99, 40, 4),
        _cand(0.20, 0.5, 96, 40, 4),  # >= 95% of 100 -> eligible
        _cand(0.25, 0.5, 80, 38, 3),  # < 95% -> not eligible
        _cand(0.30, 0.5, 60, 35, 2),
    ]
    frame, onset, reason = choose_thresholds(table, onset_reference=40)
    assert (frame, onset) == (0.20, 0.5)
    assert "auto" in reason


def test_choose_thresholds_monophonic_source_keeps_defaults() -> None:
    from music_workbench.transcription.basic_pitch_onnx.inference import choose_thresholds

    table = [_cand(0.10, 0.5, 50, 50, 1), _cand(0.30, 0.5, 30, 30, 1)]
    frame, onset, reason = choose_thresholds(table)
    assert (frame, onset) == (0.3, 0.5)
    assert "monophonic" in reason


def test_choose_thresholds_respects_max_simul_cap() -> None:
    from music_workbench.transcription.basic_pitch_onnx.inference import choose_thresholds

    table = [
        _cand(0.10, 0.5, 100, 40, 20),  # noisy: over the cap
        _cand(0.20, 0.5, 98, 40, 6),  # stable and under the cap
        _cand(0.30, 0.5, 97, 40, 5),
    ]
    frame, onset, _ = choose_thresholds(table)
    assert frame == 0.30  # 0.10 excluded by the cap, 0.30 is highest stable


def test_sweep_thresholds_runs_full_grid() -> None:
    import numpy as np

    from music_workbench.transcription.basic_pitch_onnx.inference import (
        FRAME_THRESHOLD_GRID,
        ONSET_THRESHOLD_GRID,
        sweep_thresholds,
    )

    rng = np.random.default_rng(0)
    frames = rng.random((100, 88)).astype("float32") * 0.1
    onsets = np.zeros((100, 88), dtype="float32")
    onsets[10, 60 - 21] = 0.9
    frames[10:40, 60 - 21] = 0.8
    contours = rng.random((100, 264)).astype("float32") * 0.1
    model_output = {"note": frames, "onset": onsets, "contour": contours}
    table = sweep_thresholds(model_output)
    assert len(table) == len(FRAME_THRESHOLD_GRID) * len(ONSET_THRESHOLD_GRID)
    assert all("max_simul" in c and "n_notes" in c for c in table)


def test_basic_pitch_auto_mode_attaches_sweep_and_caches(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, synthetic_wav: Path
) -> None:
    import music_workbench.transcription.basic_pitch_onnx.backend as bp
    import music_workbench.transcription.basic_pitch_onnx.inference as inf

    class _FakeMidi:
        def write(self, _path: str) -> None:
            Path(_path).write_bytes(b"MThd fake")

    table = [_cand(0.10, 0.5, 10, 5, 3), _cand(0.20, 0.5, 10, 5, 3)]

    def _fake_predict_auto(path, model, **kwargs):
        return (
            {},
            _FakeMidi(),
            [(0.0, 0.5, 60, 0.9, None)],
            {
                "frame_threshold": 0.2,
                "onset_threshold": 0.5,
                "reason": "auto: frame=0.2",
                "table": table,
            },
        )

    monkeypatch.setattr(
        bp.BasicPitchOnnxBackend, "_ensure_checkpoint", lambda self: tmp_path / "m.onnx"
    )
    monkeypatch.setattr(inf, "OnnxModel", lambda p: object())
    monkeypatch.setattr(inf, "predict_auto", _fake_predict_auto)

    backend = bp.BasicPitchOnnxBackend()
    result = backend.transcribe(
        synthetic_wav, output_dir=tmp_path, progress=lambda f, m: None, auto_thresholds=True
    )
    assert result.sweep == table
    assert result.notes[0].pitch == 60

    # Second auto run hits the cache (keyed on the auto flag), no re-inference.
    called = []

    def _counting(*a, **k):
        called.append(1)
        return _fake_predict_auto(*a, **k)

    monkeypatch.setattr(inf, "predict_auto", _counting)
    again = backend.transcribe(
        synthetic_wav, output_dir=tmp_path, progress=lambda f, m: None, auto_thresholds=True
    )
    assert not called and again.notes == result.notes


def test_default_backend_prefers_muscriptor_only_when_ready(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import importlib.util

    from music_workbench.transcription import registry
    from music_workbench.transcription.muscriptor_backend import MuScriptorBackend

    # Extra not installed -> basic-pitch.
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: None)
    assert registry.muscriptor_available() is False
    assert registry.default_backend_id() == "basic-pitch-onnx"

    # Extra installed but no token -> basic-pitch.
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: object())
    monkeypatch.setattr(MuScriptorBackend, "_hf_token", staticmethod(lambda: None))
    monkeypatch.delenv("HF_TOKEN", raising=False)
    assert registry.muscriptor_available() is False
    assert registry.default_backend_id() == "basic-pitch-onnx"

    # Extra installed + token -> muscriptor.
    monkeypatch.setenv("HF_TOKEN", "hf_test")
    assert registry.muscriptor_available() is True
    assert registry.default_backend_id() == "muscriptor"


def test_error_hierarchy_and_guided_messages() -> None:
    assert issubclass(MuscriptorNotInstalledError, BackendUnavailableError)
    assert issubclass(MuscriptorTokenMissingError, GatedModelError)
    assert issubclass(MuscriptorGatedError, TranscriptionError)
    msg = str(MuscriptorTokenMissingError("small"))
    assert "HF_TOKEN" in msg
    assert "huggingface.co/MuScriptor/muscriptor-small" in msg
    assert "uv sync" in str(MuscriptorNotInstalledError())
