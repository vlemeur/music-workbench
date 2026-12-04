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
