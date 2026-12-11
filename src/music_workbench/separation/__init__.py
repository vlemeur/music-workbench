"""Stem separation: Demucs + vendored BS-RoFormer inference, and workspace helpers."""

from music_workbench.separation.bs_roformer_backend import (
    BS_ROFORMER_MODELS,
    BS_ROFORMER_STEMS,
    DEFAULT_BS_ROFORMER_MODEL,
    run_bs_roformer,
)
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
from music_workbench.separation.workspace import (
    SEPARATION_BACKENDS,
    list_stems_wav,
    mix_all_except,
    read_stems,
    run_split,
    zip_stems,
)

__all__ = [
    "BS_ROFORMER_MODELS",
    "BS_ROFORMER_STEMS",
    "CONVERTED_DIR_NAME",
    "CONVERSION_BLOCKSIZE",
    "DEFAULT_BS_ROFORMER_MODEL",
    "DEFAULT_MODEL",
    "DEFAULT_SEGMENT",
    "DEMUCS_MODELS",
    "MAX_SEGMENT_HYBRID_TRANSFORMER",
    "SEPARATION_BACKENDS",
    "apply_simple_filters",
    "ensure_wav",
    "find_audio_files",
    "list_stems_wav",
    "mix_all_except",
    "read_stems",
    "run_bs_roformer",
    "run_demucs",
    "run_split",
    "zip_stems",
]
