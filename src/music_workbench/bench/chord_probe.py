"""Chord-vocabulary probe on IDMT-SMT-CHORDS.

The song-level bench (URMP/MAESTRO) uses a MIDI-DERIVED chord GT with a coarse
vocabulary, so it cannot see rich labels (7ths, inversions). This probe uses
IDMT-SMT-CHORDS (Fraunhofer, Zenodo 7544213, CC BY-NC-ND 4.0 — local eval only,
audio never committed): 16 MIDI-synthesized WAVs, 7398 2-second chord segments,
576 non-guitar classes (maj/min/maj7/min7/7/min7b5/power x 12 roots x
inversions) + 273 guitar classes. CAVEAT: the audio is synthesized from MIDI
(documented, like the Slakh2100 fallback), but the GT labels are the reference
classes — this probe measures RICH-VOCABULARY label accuracy, which the
derived GT cannot.

Metrics per (backend, wav): CSR Exact on full rich labels (sanitized),
CSR MajMin, per-quality-class accuracy (maj/min/7/maj7/min7/min7b5/power),
and emitted-label richness (unique labels). Cached per cell; rerun resumes.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np

from music_workbench.bench.cache import BenchCache
from music_workbench.bench.metrics import _sanitize_chord_label, chord_csr
from music_workbench.bench.registry import EVAL_DATA_DIR, get_model
from music_workbench.chords.detection import predict_chords_from_wave
from music_workbench.progress import print_progress

IDMT_EVAL_DIR = EVAL_DATA_DIR / "idmt_chords"


def parse_lab(lab_path: Path) -> tuple[np.ndarray, list[str]]:
    """Parse a .lab file into (intervals, labels) via mir_eval's own loader."""
    import mir_eval.io

    intervals, labels = mir_eval.io.load_labeled_intervals(str(lab_path))
    return np.asarray(intervals, dtype=np.float64), [str(lab) for lab in labels]


# Quality classes of the non-guitar IDMT classes (order kept for the breakdown).
QUALITY_CLASSES: tuple[str, ...] = ("maj", "min", "7", "maj7", "min7", "min7b5", "power")


def _quality_of(label: str) -> str:
    """Quality bucket of a Harte-ish label (root:qual[/bass]) for the breakdown.

    Parses the RAW label (no sanitize: mir_eval rejects some rich qualities
    like min7b5, which are exactly what this probe measures).
    """
    lab = str(label).strip()
    if "/" in lab:
        lab = lab.split("/", 1)[0]  # drop inversion bass for the quality bucket
    if lab in ("N", ""):
        return "N"
    qual = lab.split(":", 1)[1] if ":" in lab else "maj"
    if qual in ("", "maj"):
        return "maj"
    if qual == "min":
        return "min"
    if qual in ("7",):
        return "7"
    if qual in ("maj7",):
        return "maj7"
    if qual in ("min7",):
        return "min7"
    if qual in ("min7b5", "hdim7", "dim7"):
        return "min7b5"
    if qual in ("5",):
        return "power"
    return "other"


def idmt_gt(root: Path = IDMT_EVAL_DIR) -> dict[str, tuple[np.ndarray, list[str]]]:
    """GT per wav name: {wav_name: (intervals (n,2), labels)}.

    IDMT-SMT-CHORDS ships one annotation ``.lab`` per category
    (``non_guitar/non_guitar_annotation.lab``, ``guitar/guitar_annotation.lab``;
    tab-separated ``start\\tend\\tlabel``). Every wav of a category is the same
    chord progression rendered with a different sampler, so the category lab is
    the GT of each wav in that category directory.
    """
    labs = sorted(root.rglob("*.lab"))
    if not labs:
        raise FileNotFoundError(
            f"No annotation .lab under {root}. Run "
            "scripts/download_eval_data.py --dataset idmt-chords first."
        )
    gt: dict[str, tuple[np.ndarray, list[str]]] = {}
    for lab_path in labs:
        iv, labels = parse_lab(lab_path)
        for wav in sorted(lab_path.parent.glob("*.wav")):
            gt[wav.name] = (iv, labels)
    if not gt:
        raise ValueError(f"No wav matched to an annotation lab under {root}")
    return gt


def idmt_wavs(root: Path = IDMT_EVAL_DIR) -> list[Path]:
    return sorted(root.rglob("*.wav"))


def score_probe_cell(
    model_id: str,
    wav: Path,
    gt_intervals: np.ndarray,
    gt_labels: list[str],
    cache: BenchCache,
) -> dict[str, Any]:
    """Run one backend on one IDMT wav; score rich-label CSR + breakdown."""
    model = get_model(model_id)
    lab_path = cache.stems_dir("chord_probe", model_id, wav.stem) / "probe.lab"
    start = time.perf_counter()
    predict_chords_from_wave(
        input_wav=wav, output_lab=lab_path, method=model.model_name, progress=print_progress
    )
    wall_s = time.perf_counter() - start
    est_iv, est_lab = parse_lab(lab_path)
    csr = chord_csr(gt_intervals, gt_labels, est_iv, est_lab)
    # per-quality breakdown on the reference segments (segment-majority est label)
    import mir_eval.chord as mc
    from mir_eval import util as m_util

    est_iv_adj, est_lab_adj = m_util.adjust_intervals(
        est_iv, est_lab, gt_intervals.min(), gt_intervals.max(), mc.NO_CHORD, mc.NO_CHORD
    )
    merged_iv, merged_ref, merged_est = m_util.merge_labeled_intervals(
        gt_intervals,
        [_sanitize_chord_label(lab) for lab in gt_labels],
        est_iv_adj,
        est_lab_adj,
    )
    per_quality: dict[str, dict[str, float]] = {}
    for q in (*QUALITY_CLASSES, "other", "N"):
        idx = [i for i, lab in enumerate(merged_ref) if _quality_of(lab) == q]
        if not idx:
            continue
        dur = m_util.intervals_to_durations(merged_iv)
        hits = sum(dur[i] for i in idx if merged_ref[i] == merged_est[i])
        total = sum(dur[i] for i in idx)
        per_quality[q] = {"exact": hits / total if total else 0.0, "n_segments": len(idx)}
    return {
        "backend": model_id,
        "wav": wav.name,
        "csr": csr,
        "per_quality": per_quality,
        "n_est_segments": len(est_lab),
        "n_unique_labels_est": len(set(est_lab)),
        "n_gt_segments": len(gt_labels),
        "wall_s": round(wall_s, 1),
    }


def run_chord_probe(
    model_ids: list[str],
    n_wavs: int = 4,
    seed: int = 20260204,
    cache: BenchCache | None = None,
    root: Path = IDMT_EVAL_DIR,
) -> dict[str, Any]:
    """Run the probe on a seeded subset of the IDMT wavs; returns aggregates."""
    import random

    cache = cache or BenchCache()
    gt = idmt_gt(root)
    wavs = idmt_wavs(root)
    wavs = [w for w in wavs if w.name in gt]
    if not wavs:
        raise RuntimeError("no wav with GT found; check the extraction")
    rng = random.Random(seed)
    chosen = sorted(rng.sample(wavs, min(n_wavs, len(wavs))))
    print(f"[probe] {len(chosen)}/{len(wavs)} wavs (seed {seed}): {[w.name for w in chosen]}")
    for wav in chosen:
        for model_id in model_ids:
            if cache.has("chord_probe", model_id, wav.stem):
                continue
            print(f"[run] probe {model_id} x {wav.name}")
            payload = score_probe_cell(model_id, wav, *gt[wav.name], cache)
            cache.store("chord_probe", model_id, wav.stem, payload)
    aggregates: dict[str, Any] = {}
    for model_id in model_ids:
        results = cache.iter_results("chord_probe", model_id, variant=None)
        csr_keys = ("csr_exact", "csr_majmin", "csr_mirex")
        csr_mean = {k: float(np.nanmean([r["csr"][k] for r in results])) for k in csr_keys}
        qualities: dict[str, float] = {}
        for q in (*QUALITY_CLASSES, "other", "N"):
            vals = [r["per_quality"][q]["exact"] for r in results if q in r.get("per_quality", {})]
            if vals:
                qualities[q] = float(np.mean(vals))
        aggregates[model_id] = {
            "model_id": model_id,
            "n_wavs": len(results),
            "csr_mean": csr_mean,
            "per_quality_exact": qualities,
            "unique_labels_est": int(np.mean([r["n_unique_labels_est"] for r in results])),
            "n_gt_segments": int(np.mean([r["n_gt_segments"] for r in results])),
        }
        cache.store_aggregate("chord_probe", model_id, aggregates[model_id])
    return aggregates
