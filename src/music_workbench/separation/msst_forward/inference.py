"""Inference logic vendored from MSST (utils/model_utils.py demix + inference.py), MIT.

Bounded to what stem separation needs: yaml config loading, model/checkpoint
loading, input normalization, chunked overlap-add inference with the upstream
windowing (fade_size = chunk_size // 10, reflect border padding), and output
denormalization. No training framework, no TTA, no multi-GPU.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from torch import nn

from music_workbench.separation.msst_forward.bs_roformer import BSRoformer
from music_workbench.separation.msst_forward.mel_band_roformer import MelBandRoformer

MODEL_CLASSES: dict[str, type[nn.Module]] = {
    "bs_roformer": BSRoformer,
    "mel_band_roformer": MelBandRoformer,
}

DEFAULT_SAMPLE_RATE: int = 44100


# ---------------------------------------------------------------------------
# config
# ---------------------------------------------------------------------------


def load_config(config_path: Path) -> dict[str, Any]:
    """Load an MSST training/inference yaml into a plain dict."""
    with config_path.open("r", encoding="utf-8") as handle:
        config = yaml.load(handle, Loader=yaml.FullLoader)
    if not isinstance(config, dict):
        raise ValueError(f"Config {config_path} did not parse to a mapping")
    # yaml loads python/tuple tags as lists; the models want tuples
    model_section = config.get("model", {})
    for key in ("freqs_per_bands", "multi_stft_resolutions_window_sizes"):
        if key in model_section and isinstance(model_section[key], list):
            model_section[key] = tuple(model_section[key])
    return config


def model_type_from_config(config: dict[str, Any], default: str = "bs_roformer") -> str:
    training = config.get("training", {})
    model_type = training.get("model_type", default) if isinstance(training, dict) else default
    return str(model_type)


def instruments_from_config(config: dict[str, Any]) -> list[str]:
    training = config.get("training", {})
    instruments = training.get("instruments") if isinstance(training, dict) else None
    if not instruments:
        raise ValueError("Config has no training.instruments; cannot name the output stems")
    return [str(i) for i in instruments]


def sample_rate_from_config(config: dict[str, Any]) -> int:
    audio = config.get("audio", {})
    if isinstance(audio, dict) and "sample_rate" in audio:
        return int(audio["sample_rate"])
    return DEFAULT_SAMPLE_RATE


# ---------------------------------------------------------------------------
# model + checkpoint loading
# ---------------------------------------------------------------------------


def build_model(model_type: str, config: dict[str, Any]) -> nn.Module:
    """Instantiate the vendored model from the yaml ``model`` section.

    Training-only keys present in MSST yamls (multi-stft loss weights,
    ``use_torch_checkpoint``, ...) are dropped — only constructor parameters
    are passed; weight compatibility stays strict via ``load_state_dict``.
    """
    if model_type not in MODEL_CLASSES:
        raise ValueError(
            f"Unsupported model_type {model_type!r}; available: {sorted(MODEL_CLASSES)}"
        )
    model_kwargs = dict(config.get("model", {}))
    if not model_kwargs:
        raise ValueError("Config has no 'model' section")
    import inspect

    accepted = set(inspect.signature(MODEL_CLASSES[model_type].__init__).parameters)
    model_kwargs = {k: v for k, v in model_kwargs.items() if k in accepted}
    model = MODEL_CLASSES[model_type](**model_kwargs)
    model.eval()
    return model


def load_checkpoint(model: nn.Module, ckpt_path: Path) -> None:
    """Load a strict state dict from an MSST checkpoint (bare or wrapped)."""
    state = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    if isinstance(state, dict):
        for key in ("model_state_dict", "state_dict"):
            if key in state and isinstance(state[key], dict):
                state = state[key]
                break
    model.load_state_dict(state, strict=True)


def load_model_from_files(
    model_type: str,
    config_path: Path,
    ckpt_path: Path,
    device: str | torch.device = "cpu",
) -> tuple[nn.Module, dict[str, Any]]:
    """Build the model from a yaml config and load the checkpoint onto ``device``."""
    config = load_config(config_path)
    model = build_model(model_type, config)
    load_checkpoint(model, ckpt_path)
    model.to(torch.device(device))
    model.eval()
    return model, config


# ---------------------------------------------------------------------------
# normalization (utils/audio_utils.py normalize_audio / denormalize_audio)
# ---------------------------------------------------------------------------


def normalize_audio(audio: np.ndarray) -> tuple[np.ndarray, dict[str, float]]:
    """Normalize with the mean/std of the mono mix (upstream behavior)."""
    mono = audio.mean(0)
    mean, std = float(mono.mean()), float(mono.std())
    if std <= 0.0:
        std = 1.0
    return (audio - mean) / std, {"mean": mean, "std": std}


def denormalize_audio(audio: np.ndarray, norm_params: dict[str, float]) -> np.ndarray:
    return audio * norm_params["std"] + norm_params["mean"]


# ---------------------------------------------------------------------------
# chunked overlap-add inference (utils/model_utils.py demix, generic mode)
# ---------------------------------------------------------------------------


def _get_windowing_array(window_size: int, fade_size: int) -> torch.Tensor:
    """Linear fade-in / fade-out window of length ``window_size`` (upstream)."""
    fadein = torch.linspace(0, 1, fade_size)
    fadeout = torch.linspace(1, 0, fade_size)

    window = torch.ones(window_size)
    window[-fade_size:] = fadeout
    window[:fade_size] = fadein
    return window


def demix(
    config: dict[str, Any],
    model: nn.Module,
    mix: np.ndarray,
    device: torch.device,
    instruments: list[str],
    progress_callback: Callable[[float], None] | None = None,
) -> dict[str, np.ndarray]:
    """Chunked overlap-add separation of a (channels, time) float32 mix.

    Faithful port of MSST ``demix`` in "generic" mode: chunk_size from
    ``inference.chunk_size`` (fallback ``audio.chunk_size``), ``num_overlap``
    from ``inference.num_overlap``, reflect border padding, linear-fade
    windowing with first/last chunk overrides, and a normalized accumulation
    counter. ``progress_callback`` (optional) is called after each processed
    batch with the fraction of the mix covered so far, in [0, 1].
    """
    mix_t = torch.tensor(np.asarray(mix), dtype=torch.float32)

    inference = config.get("inference", {})
    audio_cfg = config.get("audio", {})
    if "chunk_size" in inference:
        chunk_size = int(inference["chunk_size"])
    else:
        chunk_size = int(audio_cfg["chunk_size"])
    num_overlap = int(inference.get("num_overlap", 4))
    batch_size = int(inference.get("batch_size", 1))

    fade_size = chunk_size // 10
    step = chunk_size // num_overlap
    border = chunk_size - step
    length_init = mix_t.shape[-1]
    windowing_array = _get_windowing_array(chunk_size, fade_size)
    # Add padding for generic mode to handle edge artifacts
    if length_init > 2 * border and border > 0:
        mix_t = F.pad(mix_t, (border, border), mode="reflect")

    num_instruments = len(instruments)

    with torch.no_grad():
        result = torch.zeros((num_instruments,) + mix_t.shape, dtype=torch.float32)
        counter = torch.zeros(mix_t.shape[-1], dtype=torch.float32)

        i = 0
        batch_data: list[torch.Tensor] = []
        batch_locations: list[tuple[int, int]] = []

        while i < mix_t.shape[1]:
            # Extract chunk and apply padding if necessary
            part = mix_t[:, i : i + chunk_size].to(device)
            chunk_len = part.shape[-1]
            if chunk_len > chunk_size // 2:
                pad_mode = "reflect"
            else:
                pad_mode = "constant"
            part = F.pad(part, (0, chunk_size - chunk_len), mode=pad_mode, value=0)

            batch_data.append(part)
            batch_locations.append((i, chunk_len))
            i += step

            # Process batch if it's full or the end is reached
            if len(batch_data) >= batch_size or i >= mix_t.shape[1]:
                arr = torch.stack(batch_data, dim=0)
                x = model(arr).to(torch.float32).cpu()

                for j, (start, seg_len) in enumerate(batch_locations):
                    first = start == 0
                    last = start + step >= mix_t.shape[1]
                    window = (
                        windowing_array.clone()
                        if fade_size and (first or last)
                        else windowing_array
                    )
                    if fade_size and first:
                        window[:fade_size] = 1
                    if fade_size and last:
                        window[-fade_size:] = 1
                    result[..., start : start + seg_len] += (
                        x[j, ..., :seg_len] * window[..., :seg_len]
                    )
                    counter[start : start + seg_len] += window[..., :seg_len]

                batch_data.clear()
                batch_locations.clear()

                if progress_callback is not None:
                    progress_callback(min(i, mix_t.shape[1]) / mix_t.shape[1])

        # Compute final estimated sources
        estimated_sources = result.div_(counter)

        # Remove padding for generic mode
        if length_init > 2 * border and border > 0:
            estimated_sources = estimated_sources[..., border:-border]

        estimated_sources = estimated_sources.nan_to_num_(nan=0.0).numpy()

    return {name: estimated_sources[k] for k, name in enumerate(instruments)}


def separate(
    model: nn.Module,
    config: dict[str, Any],
    mix: np.ndarray,
    device: str | torch.device = "cpu",
    bigshifts: int = 1,
    progress_callback: Callable[[float], None] | None = None,
) -> dict[str, np.ndarray]:
    """Full upstream pipeline: optional normalization, (bigshifts) demix, denorm.

    ``mix`` is a float32 array of shape (channels, time). Returns a dict
    {instrument: (channels, time) float32}. ``progress_callback`` (optional)
    receives the overall fraction completed in [0, 1], across all shifts.
    """
    torch_device = torch.device(device)
    instruments = instruments_from_config(config)

    mix = np.asarray(mix, dtype=np.float32)
    if mix.ndim == 1:
        mix = mix[None, :]

    inference = config.get("inference", {})
    normalize = bool(inference.get("normalize", False)) if isinstance(inference, dict) else False

    if bigshifts <= 0:
        bigshifts = 1

    shift_in_samples = mix.shape[1] // bigshifts
    results: list[dict[str, np.ndarray]] = []
    for shift_index in range(bigshifts):
        shift = shift_index * shift_in_samples
        if shift:
            shifted_mix = np.concatenate((mix[:, -shift:], mix[:, :-shift]), axis=-1)
        else:
            shifted_mix = mix

        normed, norm_params = normalize_audio(shifted_mix) if normalize else (shifted_mix, None)
        if progress_callback is None:
            shift_callback = None
        else:

            def shift_callback(f: float, shift_index: int = shift_index) -> None:
                progress_callback((shift_index + f) / bigshifts)

        sources = demix(config, model, normed, torch_device, instruments, shift_callback)
        if normalize and norm_params is not None:
            sources = {k: denormalize_audio(v, norm_params) for k, v in sources.items()}

        if shift:
            sources = {
                k: np.concatenate((v[..., shift:], v[..., :shift]), axis=-1)
                for k, v in sources.items()
            }
        results.append(sources)

    if progress_callback is not None:
        progress_callback(1.0)
    if bigshifts == 1:
        return results[0]
    return {k: np.mean([r[k] for r in results], axis=0) for k in results[0]}


def resolve_device(requested: str = "auto") -> torch.device:
    """Resolve 'auto' to cuda > mps > cpu (same policy as the demucs backend)."""
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")
