"""Registry of transcription backends (same pattern as separation.workspace)."""

from __future__ import annotations

from collections.abc import Callable

from music_workbench.transcription.base import TranscriptionBackend

# Factories are lazy: importing this module must not import onnxruntime or
# muscriptor, so the app and `just check` work without the extra installed.


def _make_basic_pitch_onnx() -> TranscriptionBackend:
    from music_workbench.transcription.basic_pitch_onnx.backend import BasicPitchOnnxBackend

    return BasicPitchOnnxBackend()


def _make_muscriptor() -> TranscriptionBackend:
    from music_workbench.transcription.muscriptor_backend import MuScriptorBackend

    return MuScriptorBackend()


# MuScriptor first (quality path showcased in the UI); the programmatic default
# stays the no-prerequisite backend.
TRANSCRIPTION_BACKENDS: dict[str, Callable[[], TranscriptionBackend]] = {
    "muscriptor": _make_muscriptor,
    "basic-pitch-onnx": _make_basic_pitch_onnx,
}

DEFAULT_TRANSCRIPTION_BACKEND: str = "basic-pitch-onnx"


def list_backends() -> list[str]:
    """Return the registered backend names, in display order."""
    return list(TRANSCRIPTION_BACKENDS.keys())


def get_backend(name: str) -> TranscriptionBackend:
    """Instantiate a backend by name."""
    try:
        factory = TRANSCRIPTION_BACKENDS[name]
    except KeyError:
        raise ValueError(
            f"Unknown transcription backend {name!r}; available: {', '.join(list_backends())}"
        ) from None
    return factory()
