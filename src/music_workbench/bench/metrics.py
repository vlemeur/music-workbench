"""Benchmark metrics — only established libraries, no home-made numbers.

- ``sdr_museval_db``: BSS Eval v4 via museval (the reference implementation used
  by the existing docs/bench/benchmarks.md numbers). museval is not a locked
  dependency: it is provided at run time via ``uv run --with museval`` (as the
  ``just bench-separation`` recipe does), hence the lazy import.
- ``sdr_mireval_db``: same SDR definition via mir_eval (locked dependency),
  used as a cross-check and for tasks where museval is not wanted.

Both take (n_samples, n_channels) float arrays and return the per-stem mean
SDR in dB over analysis frames (finite values only).

``aggregate`` computes mean / median / N over a list of per-excerpt values.
"""

from __future__ import annotations

import math
import statistics
from typing import Any

import numpy as np


def _aligned_pair(ref: np.ndarray, est: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    n = min(ref.shape[0], est.shape[0])
    ch = min(ref.shape[1], est.shape[1]) if ref.ndim > 1 and est.ndim > 1 else 1
    return ref[:n, :ch], est[:n, :ch]


def _mean_finite(values: np.ndarray) -> float:
    flat = np.asarray(values, dtype=np.float64).ravel()
    flat = flat[np.isfinite(flat)]
    return float(np.mean(flat)) if flat.size else float("nan")


def sdr_museval_db(ref: np.ndarray, est: np.ndarray) -> float:
    """Mean SDR in dB via museval (BSS Eval v4). Import is lazy: museval comes
    from ``uv run --with museval`` at bench time, not from the locked env."""
    import museval  # ty: ignore[unresolved-import]

    ref, est = _aligned_pair(ref, est)
    sdr, _sir, _sar, _perm = museval.metrics.bss_eval_sources(ref[None, ...], est[None, ...])
    return _mean_finite(sdr)


def sdr_mireval_db(ref: np.ndarray, est: np.ndarray) -> float:
    """Mean SDR in dB via mir_eval (locked dependency); cross-check of museval.

    mir_eval's bss_eval_sources is mono ((n_src, n_samples)), so stereo is
    scored per channel and the per-channel means are averaged.
    """
    import warnings

    import mir_eval

    ref, est = _aligned_pair(ref, est)
    channel_sdrs: list[np.ndarray] = []
    for ch in range(ref.shape[1]):
        with warnings.catch_warnings():
            # bss_eval_sources is deprecated in mir_eval 0.8 but still the
            # canonical entry point; the museval path remains the primary one.
            warnings.simplefilter("ignore", FutureWarning)
            sdr, _sir, _sar, _perm = mir_eval.separation.bss_eval_sources(
                ref[:, ch][None, :], est[:, ch][None, :]
            )
        channel_sdrs.append(np.asarray(sdr, dtype=np.float64))
    return _mean_finite(np.concatenate(channel_sdrs))


def aggregate(values: list[float]) -> dict[str, Any]:
    """mean / median / N over per-excerpt values; NaNs are excluded and counted."""
    finite = [v for v in values if math.isfinite(v)]
    return {
        "mean": float(statistics.fmean(finite)) if finite else float("nan"),
        "median": float(statistics.median(finite)) if finite else float("nan"),
        "n": len(finite),
        "n_total": len(values),
    }


# ---------------------------------------------------------------------------
# Transcription metrics — mir_eval.transcription, MuScriptor protocol
# (arXiv:2607.08168). mir_eval's defaults already implement the protocol:
# onset tolerance +/-50 ms; offset tolerance max(50 ms, 0.2 x ref duration).
# Notes are (n, 2) [onset, offset] intervals + (n,) pitches + optional
# (n,) instruments (used only for the multi-F1).
# ---------------------------------------------------------------------------

ONSET_TOLERANCE_S = 0.050
OFFSET_RATIO = 0.2
OFFSET_MIN_TOLERANCE_S = 0.050
FRAME_DT_S = 0.0625  # 62.5 ms frames (MuScriptor frame-wise evaluation)


def _note_columns(
    notes: list[Any],
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Split note objects into (intervals (n,2), pitches (n,), instruments or None).

    Zero/negative-duration notes are dropped: mir_eval requires strictly
    positive durations and backends can emit degenerate (offset == onset)
    notes; dropping them on BOTH sides is the standard, symmetric handling.
    """
    kept = [n for n in notes if n.offset > n.onset]
    intervals = np.array([[n.onset, n.offset] for n in kept], dtype=np.float64).reshape(-1, 2)
    pitches = np.array([n.pitch for n in kept], dtype=np.int64)
    instruments = None
    first_inst = getattr(kept[0], "instrument", None) if kept else None
    # "unknown" (Basic Pitch has no instrument identity) counts as no label
    if first_inst is not None and first_inst != "unknown":
        instruments = np.array([n.instrument for n in kept], dtype=object)
    return intervals, pitches, instruments


def transcription_f1(ref_notes: list[Any], est_notes: list[Any]) -> dict[str, float]:
    """Onset / offset / frame / multi F1 via mir_eval.transcription.

    multi-F1 additionally requires the instrument label to match; it is NaN
    when either side carries no instrument labels (Basic Pitch case,
    documented in docs/bench/transcription.md).
    """
    import mir_eval.transcription as mt

    ref_iv, ref_pitch, ref_inst = _note_columns(ref_notes)
    est_iv, est_pitch, est_inst = _note_columns(est_notes)
    if len(ref_iv) == 0 or len(est_iv) == 0:
        return {"onset_f1": 0.0, "offset_f1": 0.0, "frame_f1": 0.0, "multi_f1": float("nan")}

    onset_p, onset_r, _ = mt.onset_precision_recall_f1(
        ref_iv, est_iv, onset_tolerance=ONSET_TOLERANCE_S
    )
    offset_p, offset_r, _ = mt.offset_precision_recall_f1(
        ref_iv,
        est_iv,
        offset_ratio=OFFSET_RATIO,
        offset_min_tolerance=OFFSET_MIN_TOLERANCE_S,
    )
    matches = mt.match_notes(
        ref_iv,
        ref_pitch,
        est_iv,
        est_pitch,
        onset_tolerance=ONSET_TOLERANCE_S,
        offset_ratio=OFFSET_RATIO,
        offset_min_tolerance=OFFSET_MIN_TOLERANCE_S,
    )
    multi_f1 = float("nan")
    if ref_inst is not None and est_inst is not None:
        multi_matches = sum(1 for i, j in matches if ref_inst[i] == est_inst[j])
        multi_p = multi_matches / len(est_iv)
        multi_r = multi_matches / len(ref_iv)
        multi_f1 = 2 * multi_p * multi_r / (multi_p + multi_r) if (multi_p + multi_r) else 0.0
    return {
        "onset_f1": _f1(onset_p, onset_r),
        "offset_f1": _f1(offset_p, offset_r),
        "frame_f1": _frame_f1(ref_iv, ref_pitch, est_iv, est_pitch),
        "multi_f1": float(multi_f1),
    }


def _f1(precision: float, recall: float) -> float:
    return float(2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0


def _frame_f1(
    ref_iv: np.ndarray, ref_pitch: np.ndarray, est_iv: np.ndarray, est_pitch: np.ndarray
) -> float:
    """Frame-wise pitch F1 at 62.5 ms resolution (MuScriptor protocol)."""
    duration = float(max(ref_iv.max(initial=0.0), est_iv.max(initial=0.0)))
    n_frames = max(1, int(np.ceil(duration / FRAME_DT_S)))
    ref_mat = np.zeros((n_frames, 128), dtype=bool)
    est_mat = np.zeros((n_frames, 128), dtype=bool)
    for mat, iv, pitch in ((ref_mat, ref_iv, ref_pitch), (est_mat, est_iv, est_pitch)):
        for (onset, offset), p in zip(iv, pitch, strict=True):
            i0 = int(onset / FRAME_DT_S)
            i1 = max(i0 + 1, int(np.ceil(offset / FRAME_DT_S)))
            mat[i0 : min(i1, n_frames), int(p)] = True
    inter = int(np.logical_and(ref_mat, est_mat).sum())
    if inter == 0:
        return 0.0
    p = inter / max(int(est_mat.sum()), 1)
    r = inter / max(int(ref_mat.sum()), 1)
    return float(2 * p * r / (p + r))


# ---------------------------------------------------------------------------
# Chord symbol recall — mir_eval.chord, standard segment-majority sampling
# (util.merge_labeled_intervals + duration weighting, as in mir_eval.chord).
# CSR Exact = full-label equality; MajMin / Mirex come from mc.evaluate.
# ---------------------------------------------------------------------------


def _sanitize_chord_label(label: str) -> str:
    """Make a chord label acceptable to mir_eval.chord (0.8 rejects slash chords
    entirely): drop the ``/bass`` part, then fall back to ``N`` (no chord) if
    the remainder is still invalid. CSR MajMin/Mirex ignore the bass anyway;
    for CSR Exact the comparison is therefore root+quality only (documented).
    """
    import mir_eval.chord as mc

    lab = str(label).strip()
    if "/" in lab:
        lab = lab.split("/", 1)[0]
    try:
        mc.validate_chord_label(lab)
        return lab
    except mc.InvalidChordException:
        return mc.NO_CHORD


def chord_csr(
    ref_intervals: np.ndarray,
    ref_labels: list[str],
    est_intervals: np.ndarray,
    est_labels: list[str],
) -> dict[str, float]:
    """CSR Exact / MajMin / Mirex, all sampled identically by mir_eval.

    Labels are sanitized first (slash basses dropped, invalid -> N) because
    backends emit slash chords (e.g. madmom's bass post-processing) that
    mir_eval 0.8 rejects outright.
    """
    import mir_eval.chord as mc
    from mir_eval import util as m_util

    ref_intervals = np.asarray(ref_intervals, dtype=np.float64).reshape(-1, 2)
    est_intervals = np.asarray(est_intervals, dtype=np.float64).reshape(-1, 2)
    ref_labels = [_sanitize_chord_label(lab) for lab in ref_labels]
    est_labels = [_sanitize_chord_label(lab) for lab in est_labels]
    out = mc.evaluate(ref_intervals, ref_labels, est_intervals, est_labels)
    # Exact CSR reuses mir_eval's own sampling: adjust est to the ref span,
    # merge labeled intervals (segment-majority), weight by duration.
    est_iv, est_lab = m_util.adjust_intervals(
        est_intervals,
        list(est_labels),
        ref_intervals.min(),
        ref_intervals.max(),
        mc.NO_CHORD,
        mc.NO_CHORD,
    )
    intervals, merged_ref, merged_est = m_util.merge_labeled_intervals(
        ref_intervals, list(ref_labels), est_iv, est_lab
    )
    durations = m_util.intervals_to_durations(intervals)
    exact = mc.weighted_accuracy(
        np.array([r == e for r, e in zip(merged_ref, merged_est, strict=True)]), durations
    )
    return {
        "csr_exact": float(exact),
        "csr_majmin": float(out["majmin"]),
        "csr_mirex": float(out["mirex"]),
    }
