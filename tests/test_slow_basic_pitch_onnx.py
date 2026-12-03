"""Slow test: full Basic Pitch ONNX transcription on a synthetic fixture.

Downloads the checkpoint (hf://daserge/basic-pitch-onnx, ~90 MB) into
.cache/basic-pitch-onnx on first run and runs real ONNX inference, so it is
marked slow and excluded from CI (`pytest -m "not slow"`).
"""

from __future__ import annotations

from pathlib import Path

import pytest

from music_workbench.transcription import get_backend

pytestmark = pytest.mark.slow


def test_basic_pitch_onnx_transcribes_synthetic_wav(synthetic_wav: Path, tmp_path: Path) -> None:
    backend = get_backend("basic-pitch-onnx")
    result = backend.transcribe(synthetic_wav, output_dir=tmp_path, progress=lambda f, m: None)
    assert result.backend == "basic-pitch-onnx"
    assert result.midi_path is not None and result.midi_path.exists()
    assert result.midi_path.read_bytes()[:4] == b"MThd"
    # a pure sine may yield zero notes; the contract is the note list + MIDI file
    assert isinstance(result.notes, list)
