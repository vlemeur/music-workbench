"""Run the separation bench matrix over the versioned manifest (mission C1).

Run it yourself (heavy compute + model weights, never from an agent session):

    just bench-separation                          # all 3 models, full manifest
    just bench-separation -- --models demucs_v4,bs_roformer_6stem
    just bench-separation -- --excerpts moisesdb   # one dataset

Prerequisites checked up front (clean skips, no partial matrix):
- eval excerpts present under .cache/eval/ (scripts/download_eval_data.py);
- checkpoints present for the bs-roformer models (scripts/download_msst_checkpoints.py
  --accept-unknown-license; the mega 53 spec is MIT, no flag needed for it but
  the 6-stem still is);
- museval importable (the just recipe adds it via `uv run --with museval`).

Each (model, excerpt) cell is cached under .workspace/bench/results/, so a
rerun resumes. Aggregates (mean/median/N per stem + macro mean over comparable
stems) land in .workspace/bench/aggregates/ and the results table of
docs/bench/separation.md is refreshed between its BENCH-RESULTS markers.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from music_workbench.bench.cache import BenchCache  # noqa: E402
from music_workbench.bench.manifest import load_manifest  # noqa: E402
from music_workbench.bench.registry import MODELS, TASKS, get_model  # noqa: E402
from music_workbench.bench.separation import run_separation_bench  # noqa: E402
from music_workbench.bench.stem_mapping import comparable_ref_stems  # noqa: E402
from music_workbench.separation.bs_roformer_backend import missing_prerequisites  # noqa: E402


def check_prerequisites(model_ids: list[str]) -> list[str]:
    """Return the list of blocking problems (empty = ready to run)."""
    problems: list[str] = []
    try:
        import museval  # noqa: F401  # ty: ignore[unresolved-import]
    except ImportError:
        problems.append(
            "museval is not importable — use `just bench-separation` (adds `uv run --with museval`)"
        )
    for model_id in model_ids:
        spec = get_model(model_id)
        if spec.checkpoint_spec_id is not None:
            missing = missing_prerequisites(spec.checkpoint_spec_id)
            if missing:
                problems.append(
                    f"{model_id}: missing {missing} — run scripts/download_msst_checkpoints.py"
                )
    return problems


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--models", default=",".join(MODELS), help="comma-separated model ids")
    parser.add_argument(
        "--excerpts",
        default="all",
        help="comma-separated dataset filters (moisesdb,maestro) or 'all'",
    )
    args = parser.parse_args()

    model_ids = [m.strip() for m in args.models.split(",") if m.strip()]
    unknown = [m for m in model_ids if m not in MODELS]
    if unknown:
        raise SystemExit(f"Unknown models {unknown}; available: {list(MODELS)}")

    problems = check_prerequisites(model_ids)
    if problems:
        for p in problems:
            print(f"PREREQUISITE MISSING: {p}", file=sys.stderr)
        raise SystemExit(1)

    task = TASKS["separation"]
    manifest = load_manifest(task.manifest_path)
    if args.excerpts != "all":
        wanted = set(args.excerpts.split(","))
        from music_workbench.bench.manifest import Manifest

        manifest = Manifest(
            version=manifest.version,
            task=manifest.task,
            excerpt_seconds=manifest.excerpt_seconds,
            seed=manifest.seed,
            selection=manifest.selection,
            excerpts=tuple(e for e in manifest.excerpts if e.dataset in wanted),
        )
    print(f"Manifest v{manifest.version}: {len(manifest.excerpts)} excerpts, models: {model_ids}")
    for model_id in model_ids:
        print(f"  {model_id}: comparable stems {list(comparable_ref_stems(model_id))}")

    aggregates = run_separation_bench(manifest, model_ids, BenchCache())

    from music_workbench.bench.report import update_doc

    task.doc_path.parent.mkdir(parents=True, exist_ok=True)
    if task.doc_path.exists():
        update_doc(task.doc_path, aggregates)
        print(f"Updated results table in {task.doc_path}")
    else:
        print(f"Doc {task.doc_path} not found; aggregates only in .workspace/bench/aggregates/")

    for model_id, agg in aggregates.items():
        macro = agg["macro_mean_comparable_stems"]
        print(
            f"[{model_id}] N={agg['n_excerpts']} macro mean {macro['mean']:.2f} dB "
            f"(median {macro['median']:.2f}), mean RTF {agg['rtf']['mean']:.3f}"
        )


if __name__ == "__main__":
    main()
