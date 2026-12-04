"""Chords bench task (mission C2): backend x input matrix with mir_eval CSR.

Matrix over the SAME manifest as C1:

    input   = mix | other   ("other" = the BS-RoFormer 6-stem "other" output,
                            reused from the C1 cache — never re-separated)
    backend = chordmini_btc | madmom

Scoring: CSR Exact + MajMin (+ Mirex) via mir_eval.chord with standard
segment-majority sampling (metrics.chord_csr) — NOT the home-made exact-label
metric of the old bench-chords, which stays confined to the runtime/stats tool
(scripts/bench_chords.py).

GT: derived from the MAESTRO MIDI (bench/gt.py chords_from_midi_notes) —
neither MoisesDB nor MAESTRO ships chord annotations, so this is a documented
ECART: CSR numbers are relative backend comparisons, not absolute scores.
MoisesDB cells are N/A-GT and skipped.

Each (backend, input, excerpt) cell is cached with variant "<input>".
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np

from music_workbench.bench.cache import BenchCache
from music_workbench.bench.gt import chords_gt, gt_summary
from music_workbench.bench.manifest import Excerpt, Manifest
from music_workbench.bench.metrics import aggregate, chord_csr
from music_workbench.bench.registry import EVAL_DATA_DIR, ModelSpec, get_model
from music_workbench.bench.separation import excerpt_dir
from music_workbench.bench.transcription import cached_stem_wav, ensure_stems
from music_workbench.chords.detection import predict_chords_from_wave
from music_workbench.progress import print_progress

INPUTS: tuple[str, ...] = ("mix", "other")
CSR_KEYS: tuple[str, ...] = ("csr_exact", "csr_majmin", "csr_mirex")


def cell_audio(excerpt: Excerpt, input_kind: str, cache: BenchCache, eval_root: Path) -> Path:
    if input_kind == "mix":
        return excerpt_dir(excerpt, eval_root) / "mixture.wav"
    ensure_stems(excerpt, cache, eval_root)  # cached; separates once on URMP if missing
    return cached_stem_wav(excerpt, "other", cache, eval_root=eval_root)


def parse_lab(lab_path: Path) -> tuple[np.ndarray, list[str]]:
    """Parse a .lab file into (intervals, labels) via mir_eval's own loader."""
    import mir_eval.io

    intervals, labels = mir_eval.io.load_labeled_intervals(str(lab_path))
    return np.asarray(intervals, dtype=np.float64), [str(lab) for lab in labels]


def score_cell(
    model: ModelSpec,
    excerpt: Excerpt,
    input_kind: str,
    cache: BenchCache,
    eval_root: Path = EVAL_DATA_DIR,
) -> dict[str, Any]:
    """Run one (backend, input, excerpt) cell and score it with mir_eval CSR."""
    gt = chords_gt(excerpt, eval_root)
    if gt is None:
        raise ValueError(f"No chord GT for {excerpt.id} (MoisesDB has no MIDI)")
    gt_intervals, gt_labels = gt
    audio = cell_audio(excerpt, input_kind, cache, eval_root)
    lab_path = cache.stems_dir("chords", model.model_id, excerpt.id) / f"chords_{input_kind}.lab"
    start = time.perf_counter()
    predict_chords_from_wave(
        input_wav=audio, output_lab=lab_path, method=model.model_name, progress=print_progress
    )
    wall_s = time.perf_counter() - start
    est_intervals, est_labels = parse_lab(lab_path)
    scores = chord_csr(gt_intervals, gt_labels, est_intervals, est_labels)
    return {
        "dataset": excerpt.dataset,
        "input": input_kind,
        "csr": scores,
        "n_gt_segments": len(gt_labels),
        "n_est_segments": len(est_labels),
        "wall_s": round(wall_s, 1),
        **gt_summary(excerpt, eval_root),
    }


def aggregate_cells(cache: BenchCache, model_id: str, variant: str) -> dict[str, Any]:
    """mean/median/N of each CSR over the cached cells of one (backend, input),
    broken down per dataset (URMP = body, MAESTRO = control; N is explicit)."""
    results = cache.iter_results("chords", model_id, variant)
    per_dataset: dict[str, Any] = {}
    for dataset in ("urmp", "maestro"):
        sub = [r for r in results if r.get("dataset") == dataset]
        per_dataset[dataset] = {
            key: aggregate([r["csr"][key] for r in sub if key in r.get("csr", {})])
            for key in CSR_KEYS
        }
        per_dataset[dataset]["n_excerpts"] = len(sub)
    per_metric = {
        key: aggregate([r["csr"][key] for r in results if key in r.get("csr", {})])
        for key in CSR_KEYS
    }
    return {
        "model_id": model_id,
        "variant": variant,
        "n_excerpts": len(results),
        "metrics": per_metric,
        "per_dataset": per_dataset,
    }


def run_chords_bench(
    manifest: Manifest,
    model_ids: list[str],
    cache: BenchCache | None = None,
    eval_root: Path = EVAL_DATA_DIR,
    skip_missing_gt: bool = True,
) -> dict[str, dict[str, Any]]:
    """Run the full matrix with resume; returns {(backend, input): aggregate}."""
    cache = cache or BenchCache()
    aggregates: dict[str, dict[str, Any]] = {}
    for excerpt in manifest.excerpts:
        if skip_missing_gt and chords_gt(excerpt, eval_root) is None:
            print(f"[skip] {excerpt.id}: no chord GT (MoisesDB has no MIDI) -> N/A-GT")
            continue
        for model_id in model_ids:
            model = get_model(model_id)
            for input_kind in INPUTS:
                if cache.has("chords", model.model_id, excerpt.id, input_kind):
                    continue
                print(f"[run] {model.model_id} x {excerpt.id} x {input_kind}")
                payload = score_cell(model, excerpt, input_kind, cache, eval_root)
                cache.store("chords", model.model_id, excerpt.id, payload, input_kind)
    for model_id in model_ids:
        for input_kind in INPUTS:
            agg = aggregate_cells(cache, model_id, input_kind)
            cache.store_aggregate("chords", f"{model_id}--{input_kind}", agg)
            aggregates[f"{model_id}--{input_kind}"] = agg
    return aggregates
