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


def muscriptor_available() -> bool:
    """True when the quality backend can actually run: extra installed + HF token.

    The gated checkpoint itself is downloaded on first use (user-run heavy
    download), so presence of the extra and a token is the readiness signal.
    """
    import importlib.util
    import os

    if importlib.util.find_spec("muscriptor") is None:
        return False
    from music_workbench.transcription.muscriptor_backend import MuScriptorBackend

    return MuScriptorBackend._hf_token() is not None or bool(os.environ.get("HF_TOKEN"))


def default_backend_id() -> str:
    """Best backend usable in this environment: muscriptor if ready, else Basic Pitch."""
    return "muscriptor" if muscriptor_available() else DEFAULT_TRANSCRIPTION_BACKEND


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
