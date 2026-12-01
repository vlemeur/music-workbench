"""Stem separation: Demucs inference, WAV conversion guard, stem workspace helpers."""

from music_workbench.separation.demucs import (
    CONVERSION_BLOCKSIZE,
    CONVERTED_DIR_NAME,
    DEFAULT_MODEL,
    DEFAULT_SEGMENT,
    DEMUCS_MODELS,
    MAX_SEGMENT_HYBRID_TRANSFORMER,
    ensure_wav,
    find_audio_files,
    run_demucs,
)
from music_workbench.separation.filters import apply_simple_filters
from music_workbench.separation.workspace import list_stems_wav, read_stems, run_split, zip_stems

__all__ = [
    "CONVERTED_DIR_NAME",
    "CONVERSION_BLOCKSIZE",
    "DEFAULT_MODEL",
    "DEFAULT_SEGMENT",
    "DEMUCS_MODELS",
    "MAX_SEGMENT_HYBRID_TRANSFORMER",
    "apply_simple_filters",
    "ensure_wav",
    "find_audio_files",
    "list_stems_wav",
    "read_stems",
    "run_demucs",
    "run_split",
    "zip_stems",
]

# The benchmark submodule is imported lazily (it pulls heavy engines only at
# call time), so it is not re-exported here to keep `import music_workbench` light.
