"""Benchmark harness for stem separation.

Compares several separation models on MUSDB18(-HQ) tracks and reports SDR per
stem against the reference sources. Pure, unit-testable logic (SDR, aggregation,
markdown rendering, synthetic fixtures) lives here; heavy engines (demucs-infer,
audio-separator) are imported lazily inside the runner functions so that the
fast test suite never touches them.

SDR definition: the BSS Eval v4 projection SDR used by ``museval`` —
``s_target = (<ref, est> / ||ref||^2) * ref`` and
``SDR = 10 * log10(||s_target||^2 / ||est - s_target||^2)``, computed over all
channels and samples. When the ``bench`` dependency group is installed, the
reference implementation ``museval.metrics.bss_eval_sources`` is used; the
internal :func:`compute_sdr_db` is a numerically equivalent fallback (and the
one covered by unit tests).
"""

from __future__ import annotations

import json
import math
import statistics
import subprocess
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import TypedDict

import numpy as np
import soundfile as sf

from music_workbench import logger
from music_workbench.separation.demucs import run_demucs

# Canonical MUSDB 4-stem vocabulary.
STEMS: tuple[str, ...] = ("vocals", "drums", "bass", "other")

# Where audio-separator downloads RoFormer checkpoints on first use (git-ignored).
AUDIO_SEPARATOR_MODEL_DIR = Path("data") / "models" / "audio-separator"

RESULTS_DIR = Path("results") / "separation"
WORK_DIR_NAME = ".work"


@dataclass(frozen=True)
class BenchModel:
    """One separation model in the benchmark registry."""

    model_id: str
    label: str
    engine: str  # "demucs" (demucs-infer) or "audio_separator" (RoFormer checkpoints)
    model_name: str  # demucs model name or audio-separator checkpoint filename
    description: str


BENCH_MODELS: dict[str, BenchModel] = {
    "htdemucs": BenchModel(
        model_id="htdemucs",
        label="Demucs htdemucs",
        engine="demucs",
        model_name="htdemucs",
        description="Hybrid Transformer Demucs v4, pretrained (SiSEC 2018 baseline).",
    ),
    "htdemucs_ft": BenchModel(
        model_id="htdemucs_ft",
        label="Demucs htdemucs_ft",
        engine="demucs",
        model_name="htdemucs_ft",
        description="Hybrid Transformer Demucs v4, fine-tuned (4 models averaged).",
    ),
    "bs_roformer": BenchModel(
        model_id="bs_roformer",
        label="BS-RoFormer",
        engine="audio_separator",
        model_name="model_bs_roformer_ep_317_sdr_12.9755.ckpt",
        description="Band-Split RoFormer, checkpoint ep_317_sdr_12.9755 (downloads on first run).",
    ),
    "mel_band_roformer": BenchModel(
        model_id="mel_band_roformer",
        label="Mel-Band RoFormer",
        engine="audio_separator",
        model_name="model_mel_band_roformer_ep_3005_sdr_11.4360.ckpt",
        description="Mel-Band RoFormer, checkpoint ep_3005_sdr_11.4360 (downloads on first run).",
    ),
}

# Models used by `just bench-sep --smoke`: only the lightest, already a main dependency.
SMOKE_MODEL_IDS: tuple[str, ...] = ("htdemucs",)

DEFAULT_MODEL_IDS: tuple[str, ...] = tuple(BENCH_MODELS)


@dataclass(frozen=True)
class MusdbTrack:
    """One MUSDB track: a mixture plus the four reference stems."""

    name: str
    mixture: Path
    references: dict[str, Path] = field(default_factory=dict)


@dataclass(frozen=True)
class SdrRecord:
    """SDR of one stem of one track for one model (None when undefined)."""

    model: str
    stem: str
    track: str
    sdr_db: float | None

    def as_dict(self) -> dict[str, object]:
        return {
            "model": self.model,
            "stem": self.stem,
            "track": self.track,
            "sdr_db": self.sdr_db,
        }


# ---------------------------------------------------------------------------
# Dataset discovery
# ---------------------------------------------------------------------------


def find_musdb_tracks(root: Path, subset: str | None = "test") -> list[MusdbTrack]:
    """Find MUSDB tracks under ``root`` (any layout: ``root/test/<track>/mixture.wav``).

    A track is any directory containing ``mixture.wav`` plus at least one stem
    WAV. ``subset`` restricts to a child directory named e.g. ``test``/``train``
    when present.
    """
    if not root.exists():
        raise FileNotFoundError(
            f"MUSDB directory not found: {root}. Run `scripts/download_musdb.py` first "
            "(or use --smoke to synthesize fixtures)."
        )
    search_root = root / subset if subset and (root / subset).is_dir() else root
    tracks: list[MusdbTrack] = []
    for mixture in sorted(search_root.rglob("mixture.wav")):
        track_dir = mixture.parent
        references = {
            stem: track_dir / f"{stem}.wav"
            for stem in STEMS
            if (track_dir / f"{stem}.wav").exists()
        }
        if not references:
            continue
        tracks.append(MusdbTrack(name=track_dir.name, mixture=mixture, references=references))
    return tracks


# ---------------------------------------------------------------------------
# SDR
# ---------------------------------------------------------------------------


def compute_sdr_db(reference: np.ndarray, estimate: np.ndarray) -> float | None:
    """Projection SDR (BSS Eval v4 / museval definition), in dB.

    ``reference`` and ``estimate`` are (samples, channels) arrays; the estimate
    is truncated/padded to the reference length. Returns None when the SDR is
    undefined (silent reference or silent estimate), so callers can skip the
    record instead of polluting the mean with -inf.
    """
    ref = np.asarray(reference, dtype=np.float64)
    est = np.asarray(estimate, dtype=np.float64)
    if ref.shape != est.shape:
        n = min(ref.shape[0], est.shape[0])
        if n == 0:
            return None
        ref, est = ref[:n], est[:n]
    ref_energy = float(np.sum(ref * ref))
    if ref_energy <= 0.0:
        return None
    projection = (float(np.sum(ref * est)) / ref_energy) * ref
    noise = est - projection
    noise_energy = float(np.sum(noise * noise))
    if noise_energy <= 0.0:
        return math.inf
    target_energy = float(np.sum(projection * projection))
    if target_energy <= 0.0:
        return None
    return 10.0 * math.log10(target_energy / noise_energy)


def sdr_db(reference: np.ndarray, estimate: np.ndarray) -> float | None:
    """SDR via museval when the bench group is installed, else the internal fallback."""
    try:
        import museval  # ty: ignore[unresolved-import]
    except ModuleNotFoundError:
        return compute_sdr_db(reference, estimate)
    ref = np.asarray(reference, dtype=np.float64)
    est = np.asarray(estimate, dtype=np.float64)
    n = min(ref.shape[0], est.shape[0])
    if n == 0:
        return None
    ref, est = ref[:n][None, ...], est[:n][None, ...]
    sdr, _sir, _sar, _perm = museval.metrics.bss_eval_sources(ref, est)
    values = np.asarray(sdr, dtype=np.float64).ravel()
    values = values[np.isfinite(values)]
    if values.size == 0:
        return None
    return float(np.mean(values))


def _load_wav_pair(reference_path: Path, estimate_path: Path) -> tuple[np.ndarray, np.ndarray]:
    ref, ref_sr = sf.read(str(reference_path), dtype="float32", always_2d=True)
    est, est_sr = sf.read(str(estimate_path), dtype="float32", always_2d=True)
    if ref_sr != est_sr:
        raise ValueError(
            f"Sample-rate mismatch: {reference_path} ({ref_sr}) vs {estimate_path} ({est_sr})"
        )
    n = min(ref.shape[0], est.shape[0])
    ref, est = ref[:n], est[:n]
    if ref.shape[1] != est.shape[1]:
        channels = min(ref.shape[1], est.shape[1])
        ref, est = ref[:, :channels], est[:, :channels]
    return ref, est


# ---------------------------------------------------------------------------
# Separation engines
# ---------------------------------------------------------------------------


def map_output_to_stem(filename: str, stems: tuple[str, ...] = STEMS) -> str | None:
    """Map an audio-separator output filename to a canonical stem.

    audio-separator writes ``{base}_({stem})_{model}.wav``; some models emit
    ``instrumental`` instead of ``other``.
    """
    lowered = Path(filename).name.lower()
    for stem in stems:
        if f"({stem})" in lowered or lowered.startswith(f"{stem}_") or f"_{stem}_" in lowered:
            return stem
    if "(instrumental)" in lowered:
        return "other"
    return None


def separate_with_model(
    model: BenchModel,
    mixture: Path,
    work_dir: Path,
    device: str = "auto",
) -> dict[str, Path]:
    """Separate one track with one benchmark model; returns {stem: wav path}.

    Results are cached under ``work_dir``: an existing complete stem set is
    reused, so re-running a benchmark only pays for missing (model × track).
    """
    stem_dir = work_dir / model.model_id / mixture.stem
    expected = {stem: stem_dir / f"{stem}.wav" for stem in STEMS}
    if all(path.exists() for path in expected.values()):
        logger.info("Reusing cached stems for %s / %s", model.model_id, mixture.name)
        return expected

    if model.engine == "demucs":
        result_dir = run_demucs(mixture, work_dir, model=model.model_name, device=device)
        if result_dir is None:
            raise RuntimeError(f"demucs separation failed for {mixture.name} ({model.model_id})")
        stems = {stem: result_dir / f"{stem}.wav" for stem in STEMS}
        missing = [stem for stem, path in stems.items() if not path.exists()]
        if missing:
            raise RuntimeError(
                f"demucs output missing stems {missing} for {mixture.name} ({model.model_id})"
            )
        stem_dir.mkdir(parents=True, exist_ok=True)
        for stem, path in stems.items():
            target = expected[stem]
            if not target.exists():
                target.write_bytes(path.read_bytes())
        return expected

    if model.engine == "audio_separator":
        return _separate_with_audio_separator(model, mixture, stem_dir)

    raise ValueError(f"Unknown engine {model.engine!r} for model {model.model_id}")


def _separate_with_audio_separator(
    model: BenchModel, mixture: Path, stem_dir: Path
) -> dict[str, Path]:
    """Run a RoFormer checkpoint through audio-separator (bench dependency group)."""
    try:
        from audio_separator.separator import (  # ty: ignore[unresolved-import]
            Separator,
        )
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            f"Model {model.model_id} needs the 'bench' dependency group: "
            "run `uv sync --locked --group bench` first."
        ) from exc

    AUDIO_SEPARATOR_MODEL_DIR.mkdir(parents=True, exist_ok=True)
    out_dir = stem_dir / "raw"
    out_dir.mkdir(parents=True, exist_ok=True)
    separator = Separator(
        log_level=30,  # WARNING: keep benchmark logs readable
        model_file_dir=str(AUDIO_SEPARATOR_MODEL_DIR),
        output_dir=str(out_dir),
        output_format="WAV",
    )
    separator.load_model(model.model_name)  # downloads the checkpoint on first run
    output_files = separator.separate(str(mixture))

    stems: dict[str, Path] = {}
    for output in output_files:
        stem = map_output_to_stem(str(output))
        if stem is None:
            continue
        target = stem_dir / f"{stem}.wav"
        if not target.exists():
            target.write_bytes(Path(output).read_bytes())
        stems[stem] = target
    missing = [stem for stem in STEMS if stem not in stems]
    if missing:
        raise RuntimeError(
            f"audio-separator output for {mixture.name} ({model.model_id}) did not cover "
            f"stems {missing}; got files: {[Path(o).name for o in output_files]}"
        )
    return {stem: stems[stem] for stem in STEMS}


# ---------------------------------------------------------------------------
# Aggregation and rendering (pure)
# ---------------------------------------------------------------------------


class SdrRow(TypedDict):
    """One aggregated benchmark row (model × stem)."""

    model: str
    stem: str
    metric: str
    mean: float
    std: float
    n: int


def aggregate_sdr(records: list[SdrRecord]) -> list[SdrRow]:
    """Aggregate SDR records into one row per (model, stem).

    Rows carry metric="SDR (dB)". Records with sdr_db=None are skipped; std is
    the sample standard deviation (0.0 when n == 1).
    """
    groups: dict[tuple[str, str], list[float]] = {}
    for record in records:
        if record.sdr_db is None or not math.isfinite(record.sdr_db):
            continue
        groups.setdefault((record.model, record.stem), []).append(record.sdr_db)

    rows: list[SdrRow] = []
    for (model, stem), values in sorted(groups.items()):
        rows.append(
            {
                "model": model,
                "stem": stem,
                "metric": "SDR (dB)",
                "mean": statistics.fmean(values),
                "std": statistics.stdev(values) if len(values) > 1 else 0.0,
                "n": len(values),
            }
        )
    return rows


SEPARATION_TABLE_HEADERS = ("Model", "Stem", "Metric", "Mean (dB)", "Std (dB)", "n tracks")


def render_separation_table(rows: list[SdrRow]) -> str:
    """Render aggregated rows as a publishable markdown table.

    With no rows, a placeholder row is emitted so the file structure is stable
    before the first benchmark run.
    """
    lines = [
        "| " + " | ".join(SEPARATION_TABLE_HEADERS) + " |",
        "|" + "|".join(["---"] * len(SEPARATION_TABLE_HEADERS)) + "|",
    ]
    if not rows:
        lines.append("| _run `just bench-sep` to fill this table_ | | | | | |")
        return "\n".join(lines) + "\n"
    for row in rows:
        mean = float(row["mean"])
        std = float(row["std"])
        lines.append(
            f"| {row['model']} | {row['stem']} | {row['metric']} "
            f"| {mean:.2f} | {std:.2f} | {row['n']} |"
        )
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# JSON persistence
# ---------------------------------------------------------------------------


def _sanitize_json(value: object) -> object:
    """Recursively replace non-finite floats (inf/nan) by None for strict JSON."""
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {key: _sanitize_json(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_sanitize_json(item) for item in value]
    return value


def save_results_json(path: Path, payload: Mapping[str, object]) -> Path:
    """Write benchmark results as strict JSON (no NaN/Infinity tokens)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(_sanitize_json(payload), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return path


def load_results_json(path: Path) -> dict[str, object]:
    """Load a results JSON file produced by :func:`save_results_json`."""
    loaded: dict[str, object] = json.loads(path.read_text(encoding="utf-8"))
    return loaded


def git_revision() -> str:
    """Best-effort current git SHA, for protocol reproducibility."""
    try:
        completed = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True, timeout=10
        )
        return completed.stdout.strip()
    except Exception:
        return "unknown"


def package_versions() -> dict[str, str]:
    """Installed versions of the benchmark-relevant packages (when present)."""
    from importlib.metadata import PackageNotFoundError, version

    versions: dict[str, str] = {}
    for package in ("demucs-infer", "audio-separator", "museval", "mir_eval", "madmom", "numpy"):
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            versions[package] = "not-installed"
    return versions


# ---------------------------------------------------------------------------
# Synthetic smoke fixtures (pure numpy, no binary assets)
# ---------------------------------------------------------------------------


def make_synthetic_musdb_track(
    dest_dir: Path,
    name: str = "synthetic",
    duration_s: float = 6.0,
    sample_rate: int = 44100,
) -> MusdbTrack:
    """Create a tiny MUSDB-layout track (mixture + 4 stems) from pure numpy.

    Each stem is a distinct synthetic signal so that SDR is meaningful:
    vocals = 440 Hz sine, bass = 110 Hz sine, drums = 2 Hz-gated noise,
    other = C-major chord sines. Stereo, matching MUSDB18-HQ (44.1 kHz).
    """
    n = int(duration_s * sample_rate)
    t = np.arange(n, dtype=np.float64) / sample_rate
    rng = np.random.default_rng(seed=42)

    vocals = 0.3 * np.sin(2 * np.pi * 440.0 * t)
    bass = 0.4 * np.sin(2 * np.pi * 110.0 * t)
    gate = ((t * 2.0) % 1.0 < 0.25).astype(np.float64)
    drums = 0.5 * rng.standard_normal(n) * gate
    other = 0.2 * (
        np.sin(2 * np.pi * 261.63 * t)
        + np.sin(2 * np.pi * 329.63 * t)
        + np.sin(2 * np.pi * 392.00 * t)
    )
    mixture = vocals + bass + drums + other

    track_dir = dest_dir / name
    track_dir.mkdir(parents=True, exist_ok=True)
    stems = {"vocals": vocals, "bass": bass, "drums": drums, "other": other}
    references: dict[str, Path] = {}
    for stem, signal in stems.items():
        stereo = np.stack([signal, signal], axis=1).astype(np.float32)
        path = track_dir / f"{stem}.wav"
        sf.write(str(path), stereo, sample_rate)
        references[stem] = path
    stereo_mix = np.stack([mixture, mixture], axis=1).astype(np.float32)
    mixture_path = track_dir / "mixture.wav"
    sf.write(str(mixture_path), stereo_mix, sample_rate)
    return MusdbTrack(name=name, mixture=mixture_path, references=references)


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------


def run_separation_benchmark(
    tracks: list[MusdbTrack],
    model_ids: list[str],
    work_root: Path,
    device: str = "auto",
    max_tracks: int | None = None,
) -> list[SdrRecord]:
    """Run every (track × model) separation and compute SDR per stem."""
    records: list[SdrRecord] = []
    selected = tracks if max_tracks is None else tracks[:max_tracks]
    for track in selected:
        for model_id in model_ids:
            model = BENCH_MODELS[model_id]
            logger.info("Benchmark: %s on %s", model.label, track.name)
            stems = separate_with_model(model, track.mixture, work_root, device=device)
            for stem in STEMS:
                reference_path = track.references.get(stem)
                if reference_path is None:
                    continue
                ref, est = _load_wav_pair(reference_path, stems[stem])
                value = sdr_db(ref, est)
                records.append(SdrRecord(model=model_id, stem=stem, track=track.name, sdr_db=value))
                logger.info(
                    "  %s / %s: SDR=%s dB",
                    model_id,
                    stem,
                    "n/a" if value is None else f"{value:.2f}",
                )
    return records


def build_protocol(
    dataset_root: Path,
    subset: str | None,
    model_ids: list[str],
    device: str,
    smoke: bool,
    n_tracks: int,
) -> dict[str, object]:
    """Protocol metadata persisted next to the results for reproducibility."""
    return {
        "dataset": "MUSDB18" + ("-HQ" if "hq" in dataset_root.name else " (7s WAV excerpts)"),
        "dataset_root": str(dataset_root),
        "subset": subset or "all",
        "metric": "SDR (dB), BSS Eval v4 projection SDR (museval-compatible)",
        "stems": list(STEMS),
        "models": [
            {
                "model_id": model_id,
                "label": BENCH_MODELS[model_id].label,
                "engine": BENCH_MODELS[model_id].engine,
                "checkpoint": BENCH_MODELS[model_id].model_name,
            }
            for model_id in model_ids
        ],
        "device": device,
        "smoke": smoke,
        "n_tracks": n_tracks,
        "git_revision": git_revision(),
        "package_versions": package_versions(),
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
    }
