"""Versioned benchmark manifests: which excerpts, selected how, with which seed.

A manifest is a committed JSON file under ``manifests/`` (see
``manifests/separation_v1.json``). It records the selection *spec* (dataset,
pool, seed, density criterion, excerpt length) AND the resolved excerpt list,
so a run is fully reproducible: same manifest -> same excerpts. Datasets are
never committed (NC licenses); only ids, durations and sha256 provenance are.

Adding a task = adding a new manifest file + one entry in the registry
(``registry.py``); the loader is task-agnostic.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

MANIFESTS_DIR = Path(__file__).resolve().parent / "manifests"
DEFAULT_MANIFEST = MANIFESTS_DIR / "separation_v1.json"
# Transcription bench runs on URMP (body, MIDI GT per instrument) + MAESTRO
# (control); separation keeps its own manifest.
TRANSCRIPTION_MANIFEST = MANIFESTS_DIR / "transcription_v1.json"

DATASETS = ("moisesdb", "maestro", "urmp")


@dataclass(frozen=True)
class Excerpt:
    """One benchmark excerpt: a 60 s cut of one source track."""

    id: str  # "<dataset>/<source_id>"
    dataset: str  # "moisesdb" | "maestro"
    source_id: str  # MoisesDB track uuid | MAESTRO audio filename
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Manifest:
    """A versioned manifest: selection spec + resolved excerpts."""

    version: int
    task: str
    excerpt_seconds: float
    seed: int
    selection: dict[str, Any]
    excerpts: tuple[Excerpt, ...]

    def by_dataset(self, dataset: str) -> tuple[Excerpt, ...]:
        return tuple(e for e in self.excerpts if e.dataset == dataset)


def _parse_excerpt(raw: dict[str, Any]) -> Excerpt:
    if "id" not in raw or "dataset" not in raw or "source_id" not in raw:
        raise ValueError(f"Excerpt entry needs id/dataset/source_id, got keys {sorted(raw)}")
    if raw["dataset"] not in DATASETS:
        raise ValueError(f"Unknown dataset {raw['dataset']!r}; expected one of {DATASETS}")
    meta = {k: v for k, v in raw.items() if k not in ("id", "dataset", "source_id")}
    return Excerpt(
        id=str(raw["id"]), dataset=str(raw["dataset"]), source_id=str(raw["source_id"]), meta=meta
    )


def load_manifest(path: Path = DEFAULT_MANIFEST) -> Manifest:
    """Load and validate a manifest JSON. Raises ValueError on any inconsistency."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    version = int(raw["manifest_version"])
    task = str(raw["task"])
    excerpt_seconds = float(raw["excerpt_seconds"])
    seed = int(raw["selection"]["seed"])
    excerpts = tuple(_parse_excerpt(e) for e in raw["excerpts"])

    ids = [e.id for e in excerpts]
    if len(set(ids)) != len(ids):
        raise ValueError(f"Duplicate excerpt ids in {path}")
    for e in excerpts:
        expected = f"{e.dataset}/{e.source_id}"
        if e.id != expected:
            raise ValueError(f"Excerpt id {e.id!r} must be {expected!r}")
    if excerpt_seconds <= 0:
        raise ValueError("excerpt_seconds must be positive")
    return Manifest(
        version=version,
        task=task,
        excerpt_seconds=excerpt_seconds,
        seed=seed,
        selection=dict(raw["selection"]),
        excerpts=excerpts,
    )
