"""Vendored MSST (ZFTurbo/Music-Source-Separation-Training, MIT) inference forward.

Bounded port of the BS-RoFormer / Mel-Band RoFormer forward plus the chunked
overlap-add inference loop, so public 4-stem and 6-stem MSST checkpoints run
in-process on Python 3.14 without the upstream training framework.

Allowed dependencies for this module: torch, torchaudio, einops, pyyaml, numpy.
"""

from music_workbench.separation.msst_forward.bs_roformer import DEFAULT_FREQS_PER_BANDS, BSRoformer
from music_workbench.separation.msst_forward.checkpoints import (
    CHECKPOINTS,
    MODEL_CACHE_DIR,
    CheckpointSpec,
    get_spec,
)
from music_workbench.separation.msst_forward.inference import (
    build_model,
    demix,
    denormalize_audio,
    instruments_from_config,
    load_checkpoint,
    load_config,
    load_model_from_files,
    model_type_from_config,
    normalize_audio,
    resolve_device,
    sample_rate_from_config,
    separate,
)
from music_workbench.separation.msst_forward.mel_band_roformer import MelBandRoformer

__all__ = [
    "BSRoformer",
    "CHECKPOINTS",
    "CheckpointSpec",
    "DEFAULT_FREQS_PER_BANDS",
    "MODEL_CACHE_DIR",
    "MelBandRoformer",
    "build_model",
    "demix",
    "denormalize_audio",
    "get_spec",
    "instruments_from_config",
    "load_checkpoint",
    "load_config",
    "load_model_from_files",
    "model_type_from_config",
    "normalize_audio",
    "resolve_device",
    "sample_rate_from_config",
    "separate",
]
