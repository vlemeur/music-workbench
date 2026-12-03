"""Benchmark infrastructure: versioned manifests, resumable result cache,
library metrics (museval / mir_eval), stem mapping and task runners.

Heavy runs are launched by the user (``just bench-separation``), never from an
agent session. Adding a model or a task = one registry entry (registry.py) +
one manifest file, not an architecture change.
"""

from music_workbench.bench.cache import BenchCache
from music_workbench.bench.manifest import DEFAULT_MANIFEST, Excerpt, Manifest, load_manifest
from music_workbench.bench.metrics import aggregate, sdr_mireval_db, sdr_museval_db
from music_workbench.bench.registry import (
    BENCH_WORKSPACE,
    EVAL_DATA_DIR,
    MODELS,
    TASKS,
    ModelSpec,
    TaskSpec,
    get_model,
    get_task,
)
from music_workbench.bench.stem_mapping import (
    MOISESDB_REF_STEMS,
    STEM_MAPPING,
    comparable_ref_stems,
    model_estimate_stems,
)

__all__ = [
    "BENCH_WORKSPACE",
    "DEFAULT_MANIFEST",
    "EVAL_DATA_DIR",
    "MOISESDB_REF_STEMS",
    "MODELS",
    "STEM_MAPPING",
    "TASKS",
    "BenchCache",
    "Excerpt",
    "Manifest",
    "ModelSpec",
    "TaskSpec",
    "aggregate",
    "comparable_ref_stems",
    "get_model",
    "get_task",
    "load_manifest",
    "model_estimate_stems",
    "sdr_mireval_db",
    "sdr_museval_db",
]
