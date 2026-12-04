"""Unit tests for bench metrics + aggregation (synthetic signals, no models)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from music_workbench.bench.metrics import aggregate, sdr_mireval_db


def test_aggregate_mean_median_n() -> None:
    agg = aggregate([1.0, 2.0, 3.0, 4.0])
    assert agg["mean"] == 2.5
    assert agg["median"] == 2.5
    assert agg["n"] == 4
    assert agg["n_total"] == 4


def test_aggregate_drops_nan_but_counts_total() -> None:
    agg = aggregate([1.0, float("nan"), 3.0])
    assert agg["n"] == 2
    assert agg["n_total"] == 3
    assert agg["mean"] == 2.0


def test_aggregate_empty_is_nan() -> None:
    agg = aggregate([])
    assert agg["n"] == 0
    assert math.isnan(agg["mean"])


def test_sdr_mireval_identical_signal_is_high() -> None:
    rng = np.random.default_rng(0)
    ref = rng.standard_normal((44100, 2)).astype(np.float32) * 0.1
    assert sdr_mireval_db(ref, ref.copy()) > 30.0


def test_sdr_mireval_independent_noise_is_low() -> None:
    rng = np.random.default_rng(1)
    ref = rng.standard_normal((44100, 2)).astype(np.float32)
    est = rng.standard_normal((44100, 2)).astype(np.float32)
    assert sdr_mireval_db(ref, est) < 0.0


@pytest.mark.slow
def test_sdr_museval_matches_mireval_on_synthetic() -> None:
    """museval comes from `uv run --with museval`, absent in CI -> slow marker."""
    museval = pytest.importorskip("museval")
    from music_workbench.bench.metrics import sdr_museval_db

    rng = np.random.default_rng(2)
    ref = rng.standard_normal((44100, 2)).astype(np.float32) * 0.1
    est = ref + rng.standard_normal(ref.shape).astype(np.float32) * 0.01
    a, b = sdr_museval_db(ref, est), sdr_mireval_db(ref, est)
    assert abs(a - b) < 1.0  # same BSS definition, different frame handling
    assert museval is not None
