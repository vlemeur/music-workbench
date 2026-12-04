"""Separation bench task: run the model matrix over the manifest, score, cache.

Heavy by design (model inference) — always launched by the user via
``just bench-separation``, never from an agent session (AGENTS.md). Every cell
(task, model, excerpt) is cached under .workspace/bench, so a rerun resumes.

Scoring: for each MoisesDB reference stem, the estimate is the sum of the
model stems named by stem_mapping.py; SDR via museval (metrics.py). MAESTRO
excerpts (piano solo control) are scored on the piano stem only, reference =
the mixture itself.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

from music_workbench.bench.cache import BenchCache
from music_workbench.bench.manifest import Excerpt, Manifest
from music_workbench.bench.metrics import aggregate, sdr_museval_db
from music_workbench.bench.registry import EVAL_DATA_DIR, ModelSpec, get_model
from music_workbench.bench.stem_mapping import (
    KEYS_BONUS,
    MOISESDB_REF_STEMS,
    comparable_ref_stems,
    model_estimate_stems,
)
from music_workbench.progress import print_progress
from music_workbench.separation import run_split

NAMED_MOISESDB_STEMS = tuple(s for s in MOISESDB_REF_STEMS if s != "other")


def excerpt_dir(excerpt: Excerpt, eval_root: Path = EVAL_DATA_DIR) -> Path:
    # urmp excerpts live directly under .cache/eval/urmp/<piece>/ (download
    # script layout); maestro keeps its excerpts/ subfolder.
    sub = "excerpts" if excerpt.dataset == "maestro" else ""
    return eval_root / excerpt.dataset / sub / excerpt.source_id


def load_excerpt_audio(
    excerpt: Excerpt, eval_root: Path = EVAL_DATA_DIR
) -> tuple[np.ndarray, int, dict[str, np.ndarray]]:
    """Return (mixture, sample_rate, reference stems) for one excerpt.

    MoisesDB: mixture.wav + one wav per named stem in the excerpt dir; "other"
    is the residual mix minus the named stems. MAESTRO: piano solo, so the
    mixture itself is the piano reference.
    """
    directory = excerpt_dir(excerpt, eval_root)
    mixture_path = directory / "mixture.wav"
    if not mixture_path.exists():
        raise FileNotFoundError(
            f"Excerpt audio missing at {mixture_path}. Run scripts/download_eval_data.py first."
        )
    mixture, sr = sf.read(str(mixture_path), dtype="float32", always_2d=True)
    refs: dict[str, np.ndarray] = {}
    if excerpt.dataset == "maestro":
        refs["piano"] = mixture
    else:
        for stem in NAMED_MOISESDB_STEMS:
            stem_path = directory / f"{stem}.wav"
            if stem_path.exists():
                refs[stem] = sf.read(str(stem_path), dtype="float32", always_2d=True)[0]
        named = [refs[s] for s in NAMED_MOISESDB_STEMS if s in refs]
        if named:
            # stems may differ in length from the mixture: align on the shortest
            n = min(mixture.shape[0], *(a.shape[0] for a in named))
            residual = mixture[:n] - sum(a[:n] for a in named)
            refs["other"] = residual
    return mixture, sr, refs


def _read_model_stem(stem_dir: Path, stem: str) -> np.ndarray:
    est, _ = sf.read(str(stem_dir / f"{stem}.wav"), dtype="float32", always_2d=True)
    return est


def score_excerpt(
    model: ModelSpec,
    excerpt: Excerpt,
    mixture: np.ndarray,
    refs: dict[str, np.ndarray],
    eval_root: Path = EVAL_DATA_DIR,
) -> dict[str, Any]:
    """Separate one excerpt with one model and score it. Returns the result payload."""
    cache = BenchCache()
    stem_dir = cache.stems_dir("separation", model.model_id, excerpt.id)
    start = time.perf_counter()
    result_dir = run_split(
        audio_path=excerpt_dir(excerpt, eval_root) / "mixture.wav",
        output_dir=stem_dir,
        model=model.model_name,
        backend=model.backend,
        device="auto",
        progress=print_progress,
    )
    wall_s = time.perf_counter() - start
    if result_dir is None:
        raise RuntimeError(f"{model.model_id}: separation failed on {excerpt.id}")

    sdr: dict[str, float] = {}
    ref_stems = tuple(refs) if excerpt.dataset == "maestro" else MOISESDB_REF_STEMS
    for ref_stem in ref_stems:
        if ref_stem not in refs:
            continue
        stems = model_estimate_stems(model.model_id, ref_stem)
        if stems is None:
            continue  # N/A cell, not scored
        parts = [_read_model_stem(result_dir, s) for s in stems]
        # model stems can differ from the reference by a few samples: align
        n = min(refs[ref_stem].shape[0], *(p.shape[0] for p in parts))
        zeros = np.zeros((n, refs[ref_stem].shape[1]), dtype=np.float32)
        est = sum((p[:n] for p in parts), start=zeros)
        sdr[ref_stem] = sdr_museval_db(refs[ref_stem][:n], est)

    payload: dict[str, Any] = {
        "dataset": excerpt.dataset,
        "sdr": sdr,
        "comparable_stems": list(comparable_ref_stems(model.model_id)),
        "wall_s": round(wall_s, 1),
        "rtf": round(wall_s / max(1e-9, mixture.shape[0] / 44100), 3),
    }
    # Bonus (keyboard use case): mega "keys" vs the MoisesDB piano reference.
    if model.model_id == KEYS_BONUS["model_id"] and "piano" in refs:
        est = _read_model_stem(result_dir, KEYS_BONUS["model_stem"])
        payload["keys_bonus_sdr_vs_piano"] = sdr_museval_db(refs["piano"], est)
    return payload


def aggregate_model(model: ModelSpec, manifest: Manifest, cache: BenchCache) -> dict[str, Any]:
    """Aggregate cached per-excerpt results for one model: per-stem mean/median/N
    plus the macro mean over comparable stems only."""
    results = cache.iter_results("separation", model.model_id)
    per_stem: dict[str, dict[str, Any]] = {}
    ref_stems = MOISESDB_REF_STEMS
    for stem in ref_stems:
        values = [
            r["sdr"][stem]
            for r in results
            if r.get("dataset") == "moisesdb" and stem in r.get("sdr", {})
        ]
        per_stem[stem] = aggregate(values)
    comparable = comparable_ref_stems(model.model_id)
    # Macro mean: per excerpt, the mean over that excerpt's comparable stems
    # (cells a model cannot produce are excluded, never imputed), then
    # aggregated over excerpts. MAESTRO excerpts only carry the piano stem and
    # are a control, so they stay out of the MoisesDB macro mean.
    # Macro mean over the CACHED moisesdb results (not the manifest of the
    # current run: a partial rerun must not erase the full-manifest aggregate).
    per_excerpt_macro = [
        float(np.nanmean([r["sdr"][s] for s in comparable if s in r.get("sdr", {})]))
        for r in results
        if r.get("dataset") == "moisesdb"
    ]
    macro = aggregate(per_excerpt_macro)
    keys = [r["keys_bonus_sdr_vs_piano"] for r in results if "keys_bonus_sdr_vs_piano" in r]
    rtfs = [r["rtf"] for r in results]
    return {
        "model_id": model.model_id,
        "n_excerpts": len(results),
        "per_stem": per_stem,
        "macro_mean_comparable_stems": macro,
        "comparable_stems": list(comparable),
        "keys_bonus_vs_piano": aggregate(keys),
        "rtf": aggregate(rtfs),
    }


def run_separation_bench(
    manifest: Manifest,
    model_ids: list[str],
    cache: BenchCache | None = None,
    eval_root: Path = EVAL_DATA_DIR,
    skip_missing_data: bool = True,
) -> dict[str, Any]:
    """Run the full (model x excerpt) matrix with resume; returns aggregates."""
    cache = cache or BenchCache()
    aggregates: dict[str, Any] = {}
    # Excerpt-outer, model-inner: the first excerpt runs through every model,
    # so a broken model shows up immediately instead of after a full pass.
    for excerpt in manifest.excerpts:
        try:
            mixture, _sr, refs = load_excerpt_audio(excerpt, eval_root)
        except FileNotFoundError as exc:
            if skip_missing_data:
                print(f"[skip] {excerpt.id}: {exc}")
                continue
            raise
        for model_id in model_ids:
            model = get_model(model_id)
            if cache.has("separation", model.model_id, excerpt.id):
                continue
            print(f"[run] {model.model_id} x {excerpt.id}")
            payload = score_excerpt(model, excerpt, mixture, refs, eval_root)
            cache.store("separation", model.model_id, excerpt.id, payload)
    for model_id in model_ids:
        aggregates[model_id] = aggregate_model(get_model(model_id), manifest, cache)
        cache.store_aggregate("separation", model_id, aggregates[model_id])
    return aggregates
