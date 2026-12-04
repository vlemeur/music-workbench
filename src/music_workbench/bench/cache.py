"""Per-(task, model, excerpt) result cache with resume, under .workspace/bench.

Layout (git-ignored via .workspace/*):

    .workspace/bench/results/<task>/<model_id>/<excerpt_id>.json   # one run
    .workspace/bench/aggregates/<task>/<model_id>.json              # mean/median/N
    .workspace/bench/stems/<task>/<model_id>/<excerpt_id>/          # separated wavs

``store`` is atomic (tmp file + rename) and a no-op when the result already
exists, so rerunning the bench resumes without redoing finished cells.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from music_workbench.bench.registry import BENCH_WORKSPACE

SCHEMA = 1


class BenchCache:
    """JSON result cache keyed by (task, model_id, excerpt_id)."""

    def __init__(self, root: Path = BENCH_WORKSPACE) -> None:
        self.root = Path(root)

    def result_path(self, task: str, model_id: str, excerpt_id: str, variant: str = "") -> Path:
        name = f"{excerpt_id}--{variant}.json" if variant else f"{excerpt_id}.json"
        return self.root / "results" / task / model_id / name

    def aggregate_path(self, task: str, model_id: str) -> Path:
        return self.root / "aggregates" / task / f"{model_id}.json"

    def stems_dir(self, task: str, model_id: str, excerpt_id: str) -> Path:
        return self.root / "stems" / task / model_id / excerpt_id

    def has(self, task: str, model_id: str, excerpt_id: str, variant: str = "") -> bool:
        return self.result_path(task, model_id, excerpt_id, variant).exists()

    def load(
        self, task: str, model_id: str, excerpt_id: str, variant: str = ""
    ) -> dict[str, Any] | None:
        path = self.result_path(task, model_id, excerpt_id, variant)
        if not path.exists():
            return None
        return json.loads(path.read_text(encoding="utf-8"))

    def store(
        self,
        task: str,
        model_id: str,
        excerpt_id: str,
        payload: dict[str, Any],
        variant: str = "",
    ) -> Path:
        """Atomically write one result; no-op if already present (resume)."""
        path = self.result_path(task, model_id, excerpt_id, variant)
        if path.exists():
            return path
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema": SCHEMA,
            "task": task,
            "model_id": model_id,
            "excerpt_id": excerpt_id,
            **payload,
        }
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        tmp.replace(path)
        return path

    def store_aggregate(self, task: str, model_id: str, payload: dict[str, Any]) -> Path:
        path = self.aggregate_path(task, model_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        tmp.replace(path)
        return path

    def load_aggregate(self, task: str, model_id: str) -> dict[str, Any] | None:
        path = self.aggregate_path(task, model_id)
        if not path.exists():
            return None
        return json.loads(path.read_text(encoding="utf-8"))

    def iter_results(
        self, task: str, model_id: str, variant: str | None = ""
    ) -> list[dict[str, Any]]:
        """Stored per-excerpt results for one (task, model[, variant]).

        ``variant=""`` reads only plain ``<excerpt_id>.json`` files (variant
        files carry a ``--`` in their name and are excluded); a specific
        ``variant`` reads only ``<excerpt_id>--<variant>.json``; ``None`` reads
        ALL result files of the model (used when aggregating across variants,
        e.g. per-track stem cells).
        """
        folder = self.root / "results" / task / model_id
        if not folder.exists():
            return []
        results = []
        for path in sorted(folder.rglob("*.json")):
            if variant is None:
                pass  # all files, variants included
            elif variant:
                if not path.name.endswith(f"--{variant}.json"):
                    continue
            elif "--" in path.stem:
                continue
            results.append(json.loads(path.read_text(encoding="utf-8")))
        return results
