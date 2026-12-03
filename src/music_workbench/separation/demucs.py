from pathlib import Path

import soundfile as sf

from music_workbench import logger
from music_workbench.progress import ProgressCallback, ProgressReporter
from music_workbench.separation.filters import apply_simple_filters

# Available Demucs v4 models (Hybrid Transformer)
# These are the state-of-the-art models with the best quality
DEMUCS_MODELS: tuple[str, ...] = (
    "htdemucs",  # Default: Hybrid Transformer, 9.0 dB SDR
    "htdemucs_ft",  # Fine-tuned: best quality, 9.2 dB SDR (4x slower)
    "htdemucs_6s",  # 6 sources: adds guitar and piano stems
)

# Default model
DEFAULT_MODEL: str = "htdemucs_ft"

# Maximum segment length for Hybrid Transformer models (in seconds)
# These models cannot handle segments longer than 7.8 seconds
MAX_SEGMENT_HYBRID_TRANSFORMER: float = 7.8

# Default segment for Hybrid Transformer models
DEFAULT_SEGMENT: int = 7

# Directory (inside output_dir) where non-WAV sources are converted before separation
CONVERTED_DIR_NAME: str = "converted"

# Block size (in frames) used when converting non-WAV sources to WAV
CONVERSION_BLOCKSIZE: int = 1 << 18


def find_audio_files(directory: Path, extensions: list[str]) -> list[Path]:
    """
    Find all audio files in a given directory with specified extensions.

    Parameters
    ----------
    directory : Path
        The directory to search in.
    extensions : List[str]
        A list of file extensions to include.

    Returns
    -------
    List[Path]
        A list of matching audio file paths.
    """
    return [f for f in directory.iterdir() if f.is_file() and f.suffix.lower() in extensions]


def _get_expected_stems(model: str) -> list[str]:
    """
    Get the expected stem files for a given Demucs model.

    Parameters
    ----------
    model : str
        Demucs model name.

    Returns
    -------
    list[str]
        List of expected stem file names (without .wav extension).
    """
    if model in ("htdemucs_6s",):
        return ["vocals", "drums", "bass", "other", "guitar", "piano"]
    return ["vocals", "drums", "bass", "other"]


def _get_model_dir(model: str) -> str:
    """
    Get the output directory name for a given Demucs model.

    Parameters
    ----------
    model : str
        Demucs model name.

    Returns
    -------
    str
        Directory name where stems will be saved.
    """
    # Demucs uses the model name as the directory
    return model


def _resolve_inference_device(requested_device: str) -> str:
    """Resolve the runtime device string for demucs-infer."""
    if requested_device != "auto":
        return requested_device

    import torch

    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _save_stem_waveform(stem_path: Path, waveform, sample_rate: int) -> None:
    """Save a separated stem with soundfile to avoid torchcodec save issues."""
    audio = waveform.detach().cpu().numpy().T
    stem_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(stem_path, audio, sample_rate)


def ensure_wav(file_path: Path, output_dir: Path) -> Path:
    """
    Return a WAV path for the given audio file, converting it if needed.

    WAV files are returned unchanged. Any other format (e.g. .mp3) is decoded
    with soundfile and written as float32 WAV into `output_dir/converted/`.
    An existing conversion for the same stem is reused instead of re-encoded.

    Parameters
    ----------
    file_path : Path
        The input audio file path.
    output_dir : Path
        The separation output directory; converted files land in a
        `converted` subdirectory to keep source folders untouched.

    Returns
    -------
    Path
        Path to a WAV file, ready for demucs-infer.

    Raises
    ------
    OSError, ValueError, RuntimeError
        If the file cannot be read, decoded, or written (soundfile raises
        LibsndfileError, a RuntimeError subclass, on decode failures).
    """
    if file_path.suffix.lower() == ".wav":
        return file_path

    converted_dir = output_dir / CONVERTED_DIR_NAME
    converted_dir.mkdir(parents=True, exist_ok=True)
    wav_path = converted_dir / f"{file_path.stem}.wav"

    if wav_path.exists():
        logger.info("🔁 Reusing existing WAV conversion: %s", wav_path)
        return wav_path

    logger.info("🔄 Converting '%s' to WAV…", file_path.name)
    with (
        sf.SoundFile(file_path) as source,
        sf.SoundFile(
            wav_path,
            "w",
            samplerate=source.samplerate,
            channels=max(1, source.channels),
        ) as target,
    ):
        for block in source.blocks(blocksize=CONVERSION_BLOCKSIZE, dtype="float32", always_2d=True):
            target.write(block)

    logger.info("✅ Converted '%s' → %s", file_path.name, wav_path)
    return wav_path


def run_demucs(
    file_path: Path,
    output_dir: Path,
    try_filter_others: bool = False,
    model: str = DEFAULT_MODEL,
    segment: int = DEFAULT_SEGMENT,
    device: str = "auto",
    two_stems: str | None = None,
    overlap: float = 0.25,
    shifts: int = 1,
    mp3: bool = False,
    mp3_bitrate: int = 320,
    *,
    progress: ProgressCallback,
) -> Path | None:
    """
    Run Demucs separation on a single audio file.

    `progress` is mandatory: reports (fraction, message) and must reach 1.0.
    demucs-infer runs as one call per file, so the separation phase itself is
    reported coarsely (start/end) — the percentage still advances and completes.

    Parameters
    ----------
    file_path : Path
        The path to the input audio file.
    output_dir : Path
        The directory where the separated stems will be saved.
    try_filter_others : bool, optional
        If True, try to apply extra filters on the 'other.wav' stem. Default is False.
    model : str, optional
        Demucs model to use. Options: "htdemucs", "htdemucs_ft", "htdemucs_6s".
        Default is "htdemucs".
    segment : int, optional
        Segment length in seconds for GPU processing. Default is 7.
        **Note**: Hybrid Transformer models support max 7.8 seconds.
        Smaller values use less memory but may reduce quality.
    device : str, optional
        Device to use: "cpu", "cuda", or "auto". Default is "auto".
    two_stems : str or None, optional
        If provided, only separate this source from the rest (karaoke mode).
        Must be one of the expected stems for the model.
    overlap : float, optional
        Overlap between segments (0.0 to 1.0). Default is 0.25.
    shifts : int, optional
        Number of random shifts for prediction averaging. Default is 1.
        Higher values improve quality but increase processing time.
    mp3 : bool, optional
        If True, save output as MP3 instead of WAV. Default is False.
    mp3_bitrate : int, optional
        MP3 bitrate in kbps. Default is 320.

    Returns
    -------
    Path or None
        Path to the directory containing the separated stems, or None if failed.

    Raises
    ------
    ValueError
        If model is not supported or parameters are invalid.

    Notes
    -----
    Non-WAV inputs (e.g. .mp3) are automatically converted to float32 WAV in
    `output_dir/converted/` before separation; existing conversions are reused.

    The `htdemucs_ft` model is fine-tuned and produces better quality but takes
    4x longer to process. The `htdemucs_6s` model separates into 6 stems instead
    of 4, adding guitar and piano tracks.

    **Hybrid Transformer models cannot use segments longer than 7.8 seconds.**

    For GPU processing, ensure you have enough memory. Use smaller `segment`
    values if you encounter out-of-memory errors.
    """
    if model not in DEMUCS_MODELS:
        raise ValueError(
            f"Unsupported Demucs model: {model}. Available models: {', '.join(DEMUCS_MODELS)}"
        )

    # Validate segment length for Hybrid Transformer models
    if segment > MAX_SEGMENT_HYBRID_TRANSFORMER:
        raise ValueError(
            f"Segment length {segment}s is too long for Hybrid Transformer models. "
            f"Maximum supported is {MAX_SEGMENT_HYBRID_TRANSFORMER}s. "
            f"Please use --segment {int(MAX_SEGMENT_HYBRID_TRANSFORMER)} or lower."
        )

    expected_stems = _get_expected_stems(model)
    model_dir = _get_model_dir(model)
    stem_dir = output_dir / model_dir / file_path.stem

    existing = [stem_dir / f"{stem}.wav" for stem in expected_stems]
    reporter = ProgressReporter(progress)

    if all(path.exists() for path in existing):
        logger.info("⏭️  Skipping '%s': stems already exist for model %s.", file_path.name, model)
        reporter.finish("Stems existants rechargés (cache)")
        return stem_dir

    # Guard: demucs-infer stability requires a decodable WAV input; non-WAV
    # sources (e.g. .mp3) are converted once into output_dir/converted/.
    reporter.report(0.02, "Conversion WAV…")
    try:
        wav_path = ensure_wav(file_path, output_dir)
    except (OSError, ValueError, RuntimeError) as exc:
        logger.error("❌ Failed to convert '%s' to WAV: %s", file_path.name, exc)
        return None

    logger.info("🔍 Separating '%s' with model %s", file_path.name, model)
    reporter.report(0.05, f"Chargement du modèle {model}…")

    if two_stems:
        logger.warning(
            "two_stems=%s was requested, but the in-process demucs-infer path currently writes "
            "full stem sets only. Continuing with the full model output.",
            two_stems,
        )
    if mp3:
        logger.warning(
            "mp3 output was requested, but the in-process demucs-infer path currently writes WAV "
            "stems only. Continuing with WAV output."
        )

    try:
        from demucs_infer.api import Separator
    except ModuleNotFoundError:
        logger.error("❌ demucs-infer is not installed in the current Python environment.")
        return None

    resolved_device = _resolve_inference_device(device)

    try:
        separator = Separator(
            model=model,
            device=resolved_device,
            shifts=shifts,
            overlap=overlap,
            split=True,
            segment=segment,
            jobs=0,
            progress=False,
        )
        reporter.report(0.1, "Séparation Demucs en cours…")
        _, separated = separator.separate_audio_file(wav_path)
        sample_rate = int(separator.samplerate)

        reporter.report(0.9, "Écriture des stems…")
        stem_dir.mkdir(parents=True, exist_ok=True)
        for stem_name, waveform in separated.items():
            _save_stem_waveform(stem_dir / f"{stem_name}.wav", waveform, sample_rate)
        reporter.report(0.97, "Finalisation…")
    except Exception as exc:
        logger.exception(
            "❌ Failed to process %s with model %s via demucs-infer Python API: %s",
            file_path.name,
            model,
            exc,
        )
        return None

    # Verify stems were created
    if not all(path.exists() for path in existing):
        logger.error(
            "❌ demucs-infer completed but expected stems not found for model %s in %s",
            model,
            stem_dir,
        )
        return None

    logger.info("✅ Successfully separated '%s' with model %s", file_path.name, model)

    if not try_filter_others:
        return stem_dir

    # Apply extra filters to 'other' stem
    extra_stems = ["other_lowband.wav", "other_highband.wav"]
    extra_existing = [stem_dir / stem for stem in extra_stems]

    if all(path.exists() for path in extra_existing):
        logger.info(
            "✅ Extra filters already produced low/high band stems for '%s'.", file_path.name
        )
        return stem_dir

    other_path = stem_dir / "other.wav"
    try:
        apply_simple_filters(other_path)
        logger.info("✅ Applied extra filters to 'other' stem for '%s'", file_path.name)
    except (OSError, ValueError, RuntimeError) as exc:
        logger.error("❌ Extra extraction failed for %s: %s", other_path.name, exc)

    return stem_dir
