from __future__ import annotations

import zipfile
from pathlib import Path

import numpy as np
import soundfile as sf

from music_workbench import logger
from music_workbench.progress import ProgressCallback, ProgressReporter
from music_workbench.separation.bs_roformer_backend import (
    run_bs_roformer,
)
from music_workbench.separation.demucs import run_demucs

SEPARATION_BACKENDS: tuple[str, ...] = ("demucs", "bs-roformer")


def run_split(
    audio_path: Path,
    output_dir: Path,
    model: str = "htdemucs",
    backend: str = "demucs",
    segment: int = 7,
    device: str = "auto",
    two_stems: str | None = None,
    overlap: float = 0.25,
    shifts: int = 1,
    mp3: bool = False,
    mp3_bitrate: int = 320,
    *,
    progress: ProgressCallback,
) -> Path | None:
    """Run stem separation on one file with the selected backend.

    `progress` is mandatory: reports (fraction, message) and must reach 1.0.
    """
    reporter = ProgressReporter(progress)
    output_dir.mkdir(parents=True, exist_ok=True)
    reporter.report(0.0, "Preparing separation…")
    if backend == "bs-roformer":
        result = run_bs_roformer(
            file_path=audio_path,
            output_dir=output_dir,
            model_id=model,
            device=device,
            # bs-roformer reports per-chunk fractions; adapt to (fraction, message).
            progress_callback=lambda f: reporter.report(
                0.02 + 0.96 * f, f"BS-RoFormer separation ({f:.0%})"
            ),
        )
    elif backend == "demucs":
        result = run_demucs(
            file_path=audio_path,
            output_dir=output_dir,
            model=model,
            segment=segment,
            device=device,
            two_stems=two_stems,
            overlap=overlap,
            shifts=shifts,
            mp3=mp3,
            mp3_bitrate=mp3_bitrate,
            progress=progress,
        )
    else:
        raise ValueError(f"Unsupported separation backend: {backend!r}")
    if result is not None:
        reporter.finish()
    return result


def read_stems(stems_dir: Path, stems: list[str]) -> dict[str, bytes]:
    """Read stem wav files into memory."""
    return {stem: (stems_dir / f"{stem}.wav").read_bytes() for stem in stems}


def zip_stems(stems_dir: Path, stems: list[str]) -> bytes:
    """Build an in-memory zip archive for the selected stems."""
    import io

    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as zip_file:
        for stem in stems:
            fp = stems_dir / f"{stem}.wav"
            zip_file.write(fp, arcname=fp.name)
    return buffer.getvalue()


def list_stems_wav(stems_dir: Path, stems: list[str]) -> dict[str, Path]:
    """Return only stem wav files that exist on disk."""
    existing: dict[str, Path] = {}
    for stem in stems:
        wav_path = stems_dir / f"{stem}.wav"
        if wav_path.exists():
            existing[stem] = wav_path
    return existing


def mix_all_except(
    stems_dir: Path,
    stems: list[str],
    excluded: str,
    out_name: str | None = None,
) -> Path | None:
    """Write one WAV mixing every stem except `excluded` (e.g. instrumental without vocals).

    The mix is the plain sum of the remaining stems, clipped to [-1, 1], written
    next to the stems as ``all_except_<excluded>.wav``. An existing mix is reused
    as-is (idempotent across UI reruns).

    Returns the mix path, or None if `excluded` is not one of `stems` or no other
    stem file exists on disk.
    """
    if excluded not in stems:
        return None
    keep = [s for s in stems if s != excluded and (stems_dir / f"{s}.wav").exists()]
    if not keep:
        return None

    out_path = stems_dir / f"{out_name or f'all_except_{excluded}'}.wav"
    if out_path.exists():
        return out_path

    mix: np.ndarray | None = None
    sample_rate: int | None = None
    for stem in keep:
        data, sr = sf.read(str(stems_dir / f"{stem}.wav"), dtype="float32", always_2d=True)
        if sample_rate is None:
            sample_rate = sr
        elif sr != sample_rate:
            logger.warning("Skipping %s: sample rate %s != %s", stem, sr, sample_rate)
            continue
        mix = data if mix is None else mix + data
    if mix is None or sample_rate is None:
        return None

    np.clip(mix, -1.0, 1.0, out=mix)
    sf.write(out_path, mix, sample_rate, subtype="FLOAT")
    logger.info("🎚️ Wrote mix of all stems except '%s': %s", excluded, out_path.name)
    return out_path
