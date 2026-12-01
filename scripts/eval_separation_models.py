"""Self-contained reproducible evaluation: SDR of separation models on MUSDB18 7s.

Run everything with the single just recipe (the script downloads the dataset
and the model weights itself when missing — heavy downloads are the user's
job per AGENTS.md, and this recipe is meant to be launched by the user):

    just eval-sep                          # 10 test excerpts, default models, MPS/auto
    just eval-sep --n-tracks 50            # full 50-track test split

Equivalent direct call (progress is unbuffered thanks to `python -u`):

    uv run --with museval python -u scripts/eval_separation_models.py

Layout (everything local lives under the git-ignored .cache/eval/):
    .cache/eval/musdb18-7s.zip + .cache/eval/musdb18-7s/   dataset (md5-verified)
    .cache/eval/models/                                    model weights (first run)
    .cache/eval/stems/                                     separated stems cache
    docs/eval/separation_musdb7s.json                      report (committed)

Models: Demucs (htdemucs, htdemucs_ft) via demucs-infer (repo engine).
EXPERIMENTAL: REMOTE_ROFORMER also registers 4-stem RoFormer checkpoints to
run via the `bs-roformer` pip package (`--with bs-roformer==0.3.10`), but the
publicly available 4-stem checkpoints (MSST/Aname-Tommy) do not reproduce
their published SDR with the pip package's inference (verified on MUSDB18-7s
test excerpt 1: negative SDR per stem though the 4 stems sum to the mixture)
— their band packing/filterbank does not match the lucidrains code path.
The RoFormer numbers quoted in the README therefore come from the papers,
not from this script.

Writes a JSON report (protocol + per-track records + aggregated mean/std SDR
per model x stem) and prints the markdown table at the end.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
import subprocess
import sys
import time
import urllib.request
import zipfile
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import NotRequired, TypedDict, cast

import numpy as np
import soundfile as sf
import torch

from music_workbench import logger
from music_workbench.separation.demucs import run_demucs

STEMS: tuple[str, ...] = ("vocals", "drums", "bass", "other")

# Demucs models go through the repo's own engine (demucs-infer).
DEMUCS_MODELS: tuple[str, ...] = ("htdemucs", "htdemucs_ft")

# MUSDB18 7s WAV sample (Zenodo record 3270814) — auto-downloaded if missing.
DATASET_ZIP_URL = "https://zenodo.org/api/records/3270814/files/MUSDB18-7-WAV.zip/content"
DATASET_ZIP_MD5 = "567eb10cdc21942bae7623b591b89283"
DATASET_ZIP_SIZE = 932_814_752
EVAL_CACHE_DIR = Path(".cache") / "eval"
DEFAULT_DATA_DIR = EVAL_CACHE_DIR / "musdb18-7s"
DEFAULT_MODEL_DIR = EVAL_CACHE_DIR / "models"
DEFAULT_WORK_DIR = EVAL_CACHE_DIR / "stems"

# RoFormer 4-stem checkpoints, run directly with the `bs-roformer` package.
# ckpt/config URLs are the public sources; the BS-RoFormer config mirrors the
# training yaml, with freqs_per_bands derived from the checkpoint state dict
# (see _freqs_per_bands_from_state_dict) so it always matches the weights.


class RoformerSpec(TypedDict):
    """One 4-stem RoFormer checkpoint: architecture + weight/config sources."""

    arch: str
    ckpt_url: str
    instruments: list[str]
    config: NotRequired[dict[str, object]]
    config_url: NotRequired[str]


REMOTE_ROFORMER: dict[str, RoformerSpec] = {
    # EXPERIMENTAL: this MSST checkpoint's band packing is incompatible with
    # the lucidrains `bs_roformer` package as-is (mask_estimator dims differ by
    # 2x) — kept in the registry for future wiring, excluded from the defaults.
    "bs_roformer_4stems": {
        "arch": "bs_roformer.BSRoformer",
        "ckpt_url": (
            "https://huggingface.co/Sucial/MSST-WebUI/resolve/main/"
            "All_Models/multi_stem_models/bs_roformer_4stems_ft.ckpt"
        ),
        "config": {
            "dim": 384,
            "depth": 8,
            "stereo": True,
            "num_stems": 4,
            "time_transformer_depth": 1,
            "freq_transformer_depth": 1,
            "dim_head": 64,
            "heads": 8,
            "attn_dropout": 0.1,
            "ff_dropout": 0.1,
            "flash_attn": True,
            "dim_freqs_in": 1025,
            "stft_n_fft": 2048,
            "stft_hop_length": 441,
            "stft_win_length": 2048,
            "stft_normalized": False,
            "mask_estimator_depth": 2,
        },
        # Order of the mask estimators == training instruments order.
        "instruments": ["drums", "bass", "other", "vocals"],
    },
    # EXPERIMENTAL: loads and runs with bs-roformer==0.3.10, but SDR is far
    # below the published numbers (checkpoint/inference mismatch, see
    # docstring) — excluded from the defaults.
    "mel_band_roformer_4stems": {
        "arch": "mel_band_roformer.MelBandRoformer",
        "ckpt_url": (
            "https://huggingface.co/Aname-Tommy/melbandroformer4stems/resolve/main/"
            "mel_band_roformer_4stems_large_ver1.ckpt"
        ),
        "config_url": (
            "https://huggingface.co/Aname-Tommy/melbandroformer4stems/resolve/main/config_large.yaml"
        ),
        "instruments": ["drums", "bass", "other", "vocals"],
    },
}

ALL_MODELS: tuple[str, ...] = DEMUCS_MODELS + tuple(REMOTE_ROFORMER)
# Default eval set: the repo's own Demucs models only. The RoFormer entries in
# REMOTE_ROFORMER are experimental (see module docstring) and excluded.
DEFAULT_MODELS: tuple[str, ...] = DEMUCS_MODELS


@dataclass(frozen=True)
class Track:
    name: str
    mixture: Path
    references: dict[str, Path]


def _md5_of_file(path: Path) -> str:
    digest = hashlib.md5()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 22), b""):
            digest.update(chunk)
    return digest.hexdigest()


def ensure_dataset(data_dir: Path) -> Path:
    """Return a data dir containing MUSDB tracks, downloading the 7s sample if missing.

    The zip is md5-verified (Zenodo checksum) before extraction; a mismatch
    aborts instead of using a broken archive.
    """
    if any(data_dir.rglob("mixture.wav")):
        return data_dir
    data_dir.mkdir(parents=True, exist_ok=True)
    zip_path = EVAL_CACHE_DIR / "musdb18-7s.zip"
    logger.info("Downloading MUSDB18 7s sample (932 MB) -> %s", zip_path)
    _download(DATASET_ZIP_URL, zip_path)  # skips/resumes automatically
    if zip_path.stat().st_size != DATASET_ZIP_SIZE:
        raise RuntimeError(f"{zip_path} has unexpected size {zip_path.stat().st_size}")
    actual_md5 = _md5_of_file(zip_path)
    if actual_md5 != DATASET_ZIP_MD5:
        raise RuntimeError(f"md5 mismatch for {zip_path}: {actual_md5} != {DATASET_ZIP_MD5}")
    logger.info("md5 OK, extracting -> %s", data_dir)
    with zipfile.ZipFile(zip_path) as archive:
        archive.extractall(data_dir)  # zip contains test/ and train/ at top level
    if any(data_dir.rglob("mixture.wav")):
        return data_dir
    raise RuntimeError(f"No MUSDB tracks found under {data_dir} after extraction")


def _resolve_torch_device(device: str) -> torch.device:
    if device != "auto":
        return torch.device(device)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def find_tracks(root: Path, subset: str, n_tracks: int) -> list[Track]:
    search = root / subset if (root / subset).is_dir() else root
    tracks: list[Track] = []
    for mixture in sorted(search.rglob("mixture.wav")):
        refs = {
            stem: mixture.parent / f"{stem}.wav"
            for stem in STEMS
            if (mixture.parent / f"{stem}.wav").exists()
        }
        if refs:
            tracks.append(Track(name=mixture.parent.name, mixture=mixture, references=refs))
        if len(tracks) >= n_tracks:
            break
    if not tracks:
        raise FileNotFoundError(f"No MUSDB tracks (mixture.wav + stems) under {search}")
    return tracks


def separate_demucs(model_name: str, mixture: Path, work_dir: Path, device: str) -> dict[str, Path]:
    stem_dir = run_demucs(mixture, work_dir, model=model_name, device=device)
    if stem_dir is None:
        raise RuntimeError(f"demucs failed for {mixture.name} ({model_name})")
    return {stem: stem_dir / f"{stem}.wav" for stem in STEMS}


def _download(url: str, dest: Path) -> Path:
    """Download ``url`` to ``dest`` with resume + a progress line every 100 MB.

    An existing file is kept only if its size matches Content-Length;
    otherwise the download resumes with a Range request (falls back to a
    full restart if the server ignores Range).
    """
    with urllib.request.urlopen(urllib.request.Request(url, method="HEAD"), timeout=60) as head:
        total = int(head.headers.get("Content-Length") or 0)
    if dest.exists() and (not total or dest.stat().st_size == total):
        logger.info("Already complete: %s", dest)
        return dest

    dest.parent.mkdir(parents=True, exist_ok=True)
    start = dest.stat().st_size if dest.exists() else 0
    if start and total and start >= total:
        dest.unlink()
        start = 0
    headers = {"Range": f"bytes={start}-"} if start else {}
    resume_note = f" (resume at {start / 1e6:.0f} MB)" if start else ""
    logger.info("Downloading %s -> %s%s", url, dest, resume_note)
    request = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(request, timeout=300) as response:
        if start and response.status != 206:  # server ignored Range: restart clean
            start = 0
        mode = "ab" if start else "wb"
        downloaded = start
        next_mark = ((start // (100 * (1 << 20))) + 1) * 100 * (1 << 20)
        with dest.open(mode) as out:
            while chunk := response.read(1 << 22):
                out.write(chunk)
                downloaded += len(chunk)
                if total and downloaded >= next_mark:
                    print(
                        f"\r  {downloaded / 1e6:.0f} / {total / 1e6:.0f} MB "
                        f"({downloaded * 100 // total}%)",
                        end="",
                        flush=True,
                    )
                    next_mark += 100 * (1 << 20)
        if total and downloaded >= total:
            print(f"\r  {downloaded / 1e6:.0f} / {total / 1e6:.0f} MB (100%)", flush=True)
    return dest


def _import_bs_roformer():
    """Import bs_roformer with a py3.14 workaround.

    bs-roformer pins beartype, whose @beartype rejects hints like
    `Callable | None` on Python 3.14. Neutralizing the decorator before import
    only disables runtime type checks (verified on cp314 + MPS).
    """
    import beartype  # ty: ignore[unresolved-import]

    beartype.beartype = lambda func: func
    import bs_roformer  # ty: ignore[unresolved-import]

    return bs_roformer


def _load_roformer_config(spec: RoformerSpec, model_dir: Path) -> dict[str, object]:
    config_url = spec.get("config_url")
    if config_url:
        import yaml

        config_path = _download(config_url, model_dir / "config_large.yaml")
        full = yaml.load(config_path.read_text(encoding="utf-8"), Loader=yaml.FullLoader)
        model_config = dict(full["model"])
        # python/tuple tags load as lists; the model wants tuples. Mel-Band
        # configs have no freqs_per_bands (mel bands are computed, not listed).
        for key in ("freqs_per_bands", "multi_stft_resolutions_window_sizes"):
            if key in model_config:
                model_config[key] = tuple(cast("list[int]", model_config[key]))
        return model_config
    return dict(spec["config"])


def _freqs_per_bands_from_state_dict(state_dict: dict[str, torch.Tensor]) -> tuple[int, ...]:
    """Derive the band split from the checkpoint weights (stereo: 2 * f * 2)."""
    import re

    bands: dict[int, int] = {}
    for key, tensor in state_dict.items():
        match = re.match(r"band_split\.to_features\.(\d+)\.1\.weight", key)
        if match:
            bands[int(match.group(1))] = int(tensor.shape[1])
    if not bands:
        raise RuntimeError("No band_split weights found in checkpoint — wrong architecture?")
    return tuple(bands[i] // 4 for i in sorted(bands))


def separate_roformer(
    model_id: str, mixture: Path, work_dir: Path, model_dir: Path, device: str
) -> dict[str, Path]:
    """Run a 4-stem RoFormer checkpoint directly with the bs-roformer package."""
    bs_roformer = _import_bs_roformer()
    spec = REMOTE_ROFORMER[model_id]
    ckpt_path = _download(spec["ckpt_url"], model_dir / f"{model_id}.ckpt")
    model_config = _load_roformer_config(spec, model_dir)
    instruments = [i.lower() for i in spec["instruments"]]

    module_name, class_name = spec["arch"].split(".")
    model_class = getattr(getattr(bs_roformer, module_name), class_name)
    logger.info("%s: loading checkpoint %s", model_id, ckpt_path.name)
    state = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    if "freqs_per_bands" in model_config:
        model_config["freqs_per_bands"] = _freqs_per_bands_from_state_dict(state)
    # Training yamls (MSST) may carry keys unknown to the pip package's class;
    # keep only what the constructor accepts (load_state_dict stays strict).
    import inspect

    accepted = set(inspect.signature(model_class.__init__).parameters)
    model_config = {k: v for k, v in model_config.items() if k in accepted}
    model = model_class(**model_config)
    model.load_state_dict(state)
    model.eval()

    torch_device = _resolve_torch_device(device)
    logger.info("%s: moving model to %s", model_id, torch_device)
    model.to(torch_device)

    waveform, sample_rate = sf.read(str(mixture), dtype="float32", always_2d=True)
    if waveform.shape[1] == 1:
        waveform = np.repeat(waveform, 2, axis=1)
    audio = torch.from_numpy(waveform.T[None, ...])  # (1, channels, time)
    logger.info("%s: running inference on %s", model_id, mixture.name)
    with torch.no_grad():
        stems_audio = model(audio.to(torch_device))  # (1, num_stems, channels, time)
    stems_audio = stems_audio[0].cpu().numpy()  # (num_stems, channels, time)

    if len(instruments) != stems_audio.shape[0]:
        raise RuntimeError(
            f"{model_id}: config instruments {instruments} != model outputs {stems_audio.shape[0]}"
        )
    stems: dict[str, Path] = {}
    for stem, stem_audio in zip(instruments, stems_audio, strict=True):
        if stem not in STEMS:
            continue
        target = work_dir / f"{stem}.wav"
        sf.write(str(target), stem_audio.T, sample_rate)
        stems[stem] = target
    missing = [s for s in STEMS if s not in stems]
    if missing:
        raise RuntimeError(f"{model_id} missed stems {missing} for {mixture.name}")
    return stems


def sdr_db(reference_path: Path, estimate_path: Path) -> float | None:
    import museval  # ty: ignore[unresolved-import]

    ref, ref_sr = sf.read(str(reference_path), dtype="float32", always_2d=True)
    est, est_sr = sf.read(str(estimate_path), dtype="float32", always_2d=True)
    if ref_sr != est_sr:
        raise ValueError(f"sample-rate mismatch {ref_sr} vs {est_sr}")
    n = min(ref.shape[0], est.shape[0])
    ch = min(ref.shape[1], est.shape[1])
    ref = ref[:n, :ch][None, ...]
    est = est[:n, :ch][None, ...]
    sdr, _sir, _sar, _perm = museval.metrics.bss_eval_sources(ref, est)
    values = np.asarray(sdr, dtype=np.float64).ravel()
    values = values[np.isfinite(values)]
    return float(np.mean(values)) if values.size else None


def git_revision() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True, timeout=10
        )
        return out.stdout.strip()
    except Exception:
        return "unknown"


def package_versions() -> dict[str, str]:
    from importlib.metadata import PackageNotFoundError, version

    versions: dict[str, str] = {}
    for package in ("demucs-infer", "bs-roformer", "museval", "torch", "numpy"):
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            versions[package] = "not-installed"
    return versions


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=DEFAULT_DATA_DIR,
        help=f"MUSDB sample root (default: {DEFAULT_DATA_DIR}, auto-downloaded if missing).",
    )
    parser.add_argument("--subset", default="test", help="MUSDB subset (default: test).")
    parser.add_argument("--n-tracks", type=int, default=10, help="Number of tracks (default: 10).")
    parser.add_argument(
        "--models", default=",".join(DEFAULT_MODELS), help="Comma-separated model ids."
    )
    parser.add_argument("--device", default="auto", help="Inference device (default: auto).")
    parser.add_argument("--work-dir", type=Path, default=DEFAULT_WORK_DIR)
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=DEFAULT_MODEL_DIR,
        help=f"Local model cache (git-ignored). Default: {DEFAULT_MODEL_DIR}",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("docs/eval/separation_musdb7s.json"),
        help="JSON report path.",
    )
    args = parser.parse_args()

    model_ids = args.models.split(",")
    unknown = [m for m in model_ids if m not in ALL_MODELS]
    if unknown:
        raise SystemExit(f"Unknown models {unknown}; available: {list(ALL_MODELS)}")

    data_root = ensure_dataset(args.data_dir)
    tracks = find_tracks(data_root, args.subset, args.n_tracks)
    logger.info(
        "Evaluating %d models on %d tracks (subset=%s, device=%s)",
        len(model_ids),
        len(tracks),
        args.subset,
        args.device,
    )

    records: list[dict[str, object]] = []
    for track_index, track in enumerate(tracks, start=1):
        for model_id in model_ids:
            print(f"[{track_index}/{len(tracks)}] {track.name} | {model_id}", flush=True)
            work_dir = args.work_dir / model_id / track.name
            work_dir.mkdir(parents=True, exist_ok=True)
            runtime_s = 0.0
            if all((work_dir / f"{s}.wav").exists() for s in STEMS):
                stems = {s: work_dir / f"{s}.wav" for s in STEMS}
            else:
                start = time.perf_counter()
                if model_id in DEMUCS_MODELS:
                    stems = separate_demucs(model_id, track.mixture, work_dir, args.device)
                else:
                    stems = separate_roformer(
                        model_id, track.mixture, work_dir, args.model_dir, args.device
                    )
                runtime_s = time.perf_counter() - start
            for stem in STEMS:
                value = sdr_db(track.references[stem], stems[stem])
                records.append(
                    {
                        "model": model_id,
                        "stem": stem,
                        "track": track.name,
                        "sdr_db": value,
                        "runtime_s": round(runtime_s, 1) if stem == STEMS[0] else None,
                    }
                )
                logger.info(
                    "  %s | %s | %s: SDR=%s",
                    model_id,
                    track.name,
                    stem,
                    "n/a" if value is None else f"{value:.2f}",
                )

    groups: dict[tuple[str, str], list[float]] = {}
    runtimes: dict[str, list[float]] = {}
    for rec in records:
        value = rec["sdr_db"]
        if isinstance(value, float) and math.isfinite(value):
            groups.setdefault((str(rec["model"]), str(rec["stem"])), []).append(value)
        rt = rec.get("runtime_s")
        if isinstance(rt, (int, float)) and rt:
            runtimes.setdefault(str(rec["model"]), []).append(float(rt))
    aggregated = [
        {
            "model": model,
            "stem": stem,
            "metric": "SDR (dB)",
            "mean": statistics.fmean(values),
            "std": statistics.stdev(values) if len(values) > 1 else 0.0,
            "n": len(values),
            "runtime_s_mean": statistics.fmean(runtimes[model]) if model in runtimes else None,
        }
        for (model, stem), values in sorted(groups.items())
    ]

    report = {
        "protocol": {
            "dataset": (
                "MUSDB18 7s WAV sample (Zenodo record 3270814, MUSDB18-7-WAV.zip, "
                "md5 567eb10cdc21942bae7623b591b89283)"
            ),
            "subset": args.subset,
            "n_tracks": len(tracks),
            "metric": "SDR (dB) per stem via museval (BSS Eval v4), mean over frames",
            "device": args.device,
            "models": [
                {
                    "model_id": m,
                    "engine": "demucs-infer" if m in DEMUCS_MODELS else "bs-roformer (direct)",
                    "checkpoint": m if m in DEMUCS_MODELS else str(REMOTE_ROFORMER[m]["ckpt_url"]),
                }
                for m in model_ids
            ],
            "git_revision": git_revision(),
            "package_versions": package_versions(),
            "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        },
        "records": records,
        "aggregated": aggregated,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    logger.info("Report written to %s", args.output)

    print("\n| Model | Stem | SDR mean (dB) | std | n | runtime s/track |")
    print("|---|---|---|---|---|---|")
    for row in aggregated:
        rt = row["runtime_s_mean"]
        rt_str = f"{rt:.1f}" if rt else "-"
        print(
            f"| {row['model']} | {row['stem']} | {row['mean']:.2f} "
            f"| {row['std']:.2f} | {row['n']} | {rt_str} |"
        )


if __name__ == "__main__":
    try:
        main()
    except (FileNotFoundError, RuntimeError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(1)
