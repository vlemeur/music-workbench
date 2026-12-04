"""Unit tests for the versioned bench manifest (synthetic data + the committed one)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from music_workbench.bench.manifest import DEFAULT_MANIFEST, Excerpt, Manifest, load_manifest


def test_committed_manifest_loads_and_is_consistent() -> None:
    manifest = load_manifest(DEFAULT_MANIFEST)
    assert manifest.task == "separation"
    assert manifest.excerpt_seconds == 60
    assert manifest.seed == 20240517
    assert len(manifest.by_dataset("moisesdb")) == 12
    assert len(manifest.by_dataset("maestro")) == 10
    ids = [e.id for e in manifest.excerpts]
    assert len(set(ids)) == len(ids) == 22


def _write(tmp_path: Path, payload: dict) -> Path:
    path = tmp_path / "m.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def _payload(excerpts: list[dict]) -> dict:
    return {
        "manifest_version": 1,
        "task": "separation",
        "excerpt_seconds": 60,
        "selection": {"seed": 1},
        "excerpts": excerpts,
    }


def test_manifest_rejects_duplicate_ids(tmp_path) -> None:
    excerpt = {"id": "moisesdb/abc", "dataset": "moisesdb", "source_id": "abc"}
    with pytest.raises(ValueError, match="Duplicate"):
        load_manifest(_write(tmp_path, _payload([excerpt, excerpt])))


def test_manifest_rejects_bad_id_format(tmp_path) -> None:
    bad = {"id": "wrong", "dataset": "moisesdb", "source_id": "abc"}
    with pytest.raises(ValueError, match="must be"):
        load_manifest(_write(tmp_path, _payload([bad])))


def test_manifest_rejects_unknown_dataset(tmp_path) -> None:
    bad = {"id": "x/abc", "dataset": "gtzan", "source_id": "abc"}
    with pytest.raises(ValueError, match="Unknown dataset"):
        load_manifest(_write(tmp_path, _payload([bad])))


def test_manifest_keeps_meta() -> None:
    manifest = load_manifest(DEFAULT_MANIFEST)
    maestro = manifest.by_dataset("maestro")
    assert all("composer" in e.meta for e in maestro)
    assert all(isinstance(e, Excerpt) for e in manifest.excerpts)
    assert isinstance(manifest, Manifest)
