"""Unit tests for the per-(task, model, excerpt) result cache (tmp dirs)."""

from __future__ import annotations

import json

from music_workbench.bench.cache import BenchCache


def test_store_then_has_and_load(tmp_path) -> None:
    cache = BenchCache(tmp_path)
    assert not cache.has("separation", "m1", "moisesdb/x")
    path = cache.store("separation", "m1", "moisesdb/x", {"sdr": {"vocals": 10.0}})
    assert path.exists()
    assert cache.has("separation", "m1", "moisesdb/x")
    payload = cache.load("separation", "m1", "moisesdb/x")
    assert payload is not None
    assert payload["sdr"]["vocals"] == 10.0
    assert payload["schema"] == 1
    assert payload["task"] == "separation"


def test_store_is_noop_when_present_resume(tmp_path) -> None:
    cache = BenchCache(tmp_path)
    cache.store("separation", "m1", "e1", {"v": 1})
    cache.store("separation", "m1", "e1", {"v": 2})  # must not overwrite
    loaded = cache.load("separation", "m1", "e1")
    assert loaded is not None and loaded["v"] == 1


def test_store_is_atomic_no_tmp_left(tmp_path) -> None:
    cache = BenchCache(tmp_path)
    cache.store("separation", "m1", "e1", {"v": 1})
    leftovers = list((tmp_path / "results").rglob("*.tmp"))
    assert leftovers == []


def test_iter_results_sorted_and_filtered(tmp_path) -> None:
    cache = BenchCache(tmp_path)
    for excerpt in ("b", "a", "c"):
        cache.store("separation", "m1", f"moisesdb/{excerpt}", {"v": 1})
    cache.store("separation", "m2", "moisesdb/a", {"v": 9})
    results = cache.iter_results("separation", "m1")
    assert [r["excerpt_id"] for r in results] == ["moisesdb/a", "moisesdb/b", "moisesdb/c"]
    assert cache.iter_results("separation", "m3") == []


def test_aggregate_roundtrip(tmp_path) -> None:
    cache = BenchCache(tmp_path)
    cache.store_aggregate("separation", "m1", {"macro": 1.5})
    agg = cache.load_aggregate("separation", "m1")
    assert agg is not None and agg["macro"] == 1.5
    assert cache.load_aggregate("separation", "m2") is None
    # aggregates are valid JSON for the prek check-json hook
    json.loads(cache.aggregate_path("separation", "m1").read_text(encoding="utf-8"))
