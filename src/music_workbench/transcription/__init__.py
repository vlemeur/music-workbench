"""Audio-to-MIDI transcription: common interface + backends (Basic Pitch ONNX, MuScriptor)."""

from music_workbench.transcription.base import TranscriptionBackend
from music_workbench.transcription.errors import (
    BackendUnavailableError,
    GatedModelError,
    MuscriptorGatedError,
    MuscriptorNotInstalledError,
    MuscriptorTokenMissingError,
    TranscriptionError,
)
from music_workbench.transcription.mapping import STEM_TO_MT3_GROUPS, STEMS, mt3_groups_for_stem
from music_workbench.transcription.models import (
    DEFAULT_TRANSCRIPTION_OUTPUT_DIR,
    Note,
    TranscriptionResult,
)
from music_workbench.transcription.registry import (
    DEFAULT_TRANSCRIPTION_BACKEND,
    TRANSCRIPTION_BACKENDS,
    get_backend,
    list_backends,
)

__all__ = [
    "BackendUnavailableError",
    "DEFAULT_TRANSCRIPTION_BACKEND",
    "DEFAULT_TRANSCRIPTION_OUTPUT_DIR",
    "GatedModelError",
    "MuscriptorGatedError",
    "MuscriptorNotInstalledError",
    "MuscriptorTokenMissingError",
    "Note",
    "STEM_TO_MT3_GROUPS",
    "STEMS",
    "TRANSCRIPTION_BACKENDS",
    "TranscriptionBackend",
    "TranscriptionError",
    "TranscriptionResult",
    "get_backend",
    "list_backends",
    "mt3_groups_for_stem",
]
