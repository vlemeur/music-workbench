"""Vendored, ONNX-only inference for Spotify's Basic Pitch (Apache-2.0).

See backend.py for the checkpoint provenance (official ICASP-2022 weights from
hf://daserge/basic-pitch-onnx). The upstream package itself cannot be locked
on Python 3.14 (tensorflow<2.15.1 has no cp314 wheels).
"""

from music_workbench.transcription.basic_pitch_onnx.backend import (
    DEFAULT_CACHE_DIR,
    DEFAULT_MODEL_FILENAME,
    DEFAULT_MODEL_REPO_ID,
    BasicPitchOnnxBackend,
)

__all__ = [
    "BasicPitchOnnxBackend",
    "DEFAULT_CACHE_DIR",
    "DEFAULT_MODEL_FILENAME",
    "DEFAULT_MODEL_REPO_ID",
]
