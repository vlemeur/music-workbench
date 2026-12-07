"""BS-RoFormer backend: run the vendored MSST forward on one audio file.

Mirrors the ``run_demucs`` interface so the UI/CLI can switch backends behind
the same contract: returns the stem directory or None on failure. Checkpoints
live in the git-ignored ``.cache/msst/models/`` and are fetched by
``scripts/download_msst_checkpoints.py`` (never at import time).
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from music_workbench import logger
from music_workbench.separation.msst_forward import (
    MODEL_CACHE_DIR,
    CheckpointSpec,
    get_spec,
    load_config,
    load_model_from_files,
    model_type_from_config,
    resolve_device,
    sample_rate_from_config,
    separate,
)

# Selectable BS-RoFormer checkpoints (see msst_forward.checkpoints for provenance).
BS_ROFORMER_MODELS: tuple[str, ...] = (
    "bs_roformer_4stem_musdb18",  # 4 stems: bass, drums, other, vocals (MIT, MSST release v1.0.12)
    "mvsep_bs_roformer_6stem",  # 6 stems: vocals, bass, drums, guitar, piano, other (MVSep)
    "mvsep_mega_53stem",  # 53 stems incl. "keys" (MIT, MSST release v1.0.21, ~1.3 GB)
    "mel_band_roformer_4stem_musdb",  # 4 stems: bass, drums, other, vocals (MIT, MSST v1.0.11)
)

# Best model on the MoisesDB 60 s bench (see README): highest vocals SDR and by
# far the best piano SDR (14.4 dB vs 4.5 dB for htdemucs_6s).
DEFAULT_BS_ROFORMER_MODEL: str = "mvsep_bs_roformer_6stem"

# Stem names per checkpoint, used by the UI before any file exists.
# mvsep_mega_53stem: training.instruments of mvsep_mega_model_bs_roformer_53_stems.yaml
# (MSST release v1.0.21), order kept.
BS_ROFORMER_STEMS: dict[str, list[str]] = {
    "bs_roformer_4stem_musdb18": ["bass", "drums", "other", "vocals"],
    "mvsep_bs_roformer_6stem": ["vocals", "bass", "drums", "guitar", "piano", "other"],
    "mvsep_mega_53stem": [
        "accordion",
        "acoustic-guitar",
        "back-vocal",
        "banjo",
        "bass",
        "bassoon",
        "bells",
        "bowed_strings",
        "brass",
        "cello",
        "clarinet",
        "congas",
        "digital-piano",
        "dobro",
        "double-bass",
        "drums",
        "electric-guitar",
        "flute",
        "french-horn",
        "glockenspiel",
        "guitar",
        "harmonica",
        "harp",
        "harpsichord",
        "hh",
        "keys",
        "kick",
        "lead-vocal",
        "mandolin",
        "marimba",
        "oboe",
        "organ",
        "percussion",
        "piano",
        "saxophone",
        "sitar",
        "snare",
        "strings",
        "synth",
        "tambourine",
        "timpani",
        "toms",
        "triangle",
        "trombone",
        "trumpet",
        "tuba",
        "ukulele",
        "viola",
        "violin",
        "vocal",
        "wind",
        "wind-chimes",
        "woodwind",
    ],
    "mel_band_roformer_4stem_musdb": ["bass", "drums", "other", "vocals"],
}


def checkpoint_paths(spec: CheckpointSpec) -> tuple[Path, Path]:
    """Local cache paths for the checkpoint and config of a spec."""
    return MODEL_CACHE_DIR / spec.ckpt_filename, MODEL_CACHE_DIR / spec.config_filename


def missing_prerequisites(spec_id: str) -> list[str]:
    """Human-readable list of what is missing for a spec (for UI/tests/runbook)."""
    spec = get_spec(spec_id)
    ckpt_path, config_path = checkpoint_paths(spec)
    missing: list[str] = []
    if not ckpt_path.exists():
        missing.append(f"checkpoint {ckpt_path}")
    if not config_path.exists():
        missing.append(f"config {config_path}")
    return missing


def run_bs_roformer(
    file_path: Path,
    output_dir: Path,
    model_id: str = DEFAULT_BS_ROFORMER_MODEL,
    device: str = "auto",
    bigshifts: int = 1,
    progress_callback: Callable[[float], None] | None = None,
    batch_size: int | None = None,
) -> Path | None:
    """Separate one audio file with a vendored MSST BS-RoFormer checkpoint.

    Returns the directory containing the stem WAVs, or None on failure (check
    the logs; a missing checkpoint is reported with the download command).
    ``progress_callback`` receives the fraction completed in [0, 1].
    ``batch_size`` optionally overrides ``inference.batch_size`` from the yaml
    config (upstream ships 1; values 2-4 batch chunk forwards and speed up
    GPU/MPS inference without changing the math in eval mode).
    """
    if model_id not in BS_ROFORMER_MODELS:
        raise ValueError(
            f"Unsupported BS-RoFormer model: {model_id}. Available: {', '.join(BS_ROFORMER_MODELS)}"
        )
    spec = get_spec(model_id)
    ckpt_path, config_path = checkpoint_paths(spec)
    missing = missing_prerequisites(model_id)
    if missing:
        logger.error(
            "❌ Missing prerequisites for %s: %s. Run: uv run scripts/download_msst_checkpoints.py",
            model_id,
            "; ".join(missing),
        )
        return None

    config = load_config(config_path)
    if batch_size is not None and batch_size > 0:
        inference_cfg = dict(config.get("inference", {}))
        inference_cfg["batch_size"] = int(batch_size)
        config = {**config, "inference": inference_cfg}
    model_type = model_type_from_config(config, default=spec.arch)
    sample_rate = sample_rate_from_config(config)

    # Layout: outputs/<track>/stems_<model>/
    stem_dir = output_dir / file_path.stem / f"stems_{model_id}"
    instruments = BS_ROFORMER_STEMS[model_id]
    existing = [stem_dir / f"{stem}.wav" for stem in instruments]
    if all(path.exists() for path in existing):
        logger.info("⏭️  Skipping '%s': stems already exist for %s.", file_path.name, model_id)
        return stem_dir

    try:
        waveform, file_sr = sf.read(str(file_path), dtype="float32", always_2d=True)
    except (OSError, ValueError, RuntimeError) as exc:
        logger.error("❌ Cannot read '%s': %s", file_path.name, exc)
        return None

    # MSST RoFormer checkpoints are stereo; duplicate mono input.
    if waveform.shape[1] == 1:
        waveform = np.repeat(waveform, 2, axis=1)
    if file_sr != sample_rate:
        import torchaudio

        tensor = torch.from_numpy(waveform.T).unsqueeze(0)
        tensor = torchaudio.transforms.Resample(file_sr, sample_rate)(tensor)
        waveform = tensor.squeeze(0).numpy().T

    mix = np.ascontiguousarray(waveform.T)  # (channels, time)

    resolved_device = resolve_device(device)
    logger.info(
        "🔍 Separating '%s' with %s (%s) on %s",
        file_path.name,
        model_id,
        model_type,
        resolved_device,
    )
    try:
        model, _ = load_model_from_files(model_type, config_path, ckpt_path, resolved_device)
        stems = separate(
            model,
            config,
            mix,
            device=resolved_device,
            bigshifts=bigshifts,
            progress_callback=progress_callback,
        )
    except Exception as exc:
        logger.exception("❌ BS-RoFormer inference failed for %s: %s", file_path.name, exc)
        return None

    stem_dir.mkdir(parents=True, exist_ok=True)
    for stem_name, stem_audio in stems.items():
        sf.write(stem_dir / f"{stem_name}.wav", np.asarray(stem_audio).T, sample_rate)

    if not all(path.exists() for path in existing):
        logger.error("❌ BS-RoFormer completed but expected stems not found in %s", stem_dir)
        return None

    logger.info("✅ Successfully separated '%s' with %s", file_path.name, model_id)
    return stem_dir
