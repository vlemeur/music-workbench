"""Run the transcription bench matrix over the versioned manifest (mission C2).

Run it yourself (heavy compute + model weights, never from an agent session):

    just bench-transcription                                  # full matrix (MAESTRO cells)
    just bench-transcription -- --models muscriptor-medium    # one model

Matrix: {mix, stem} x {conditioning off, on} x {basic-pitch-onnx,
muscriptor-medium} over the manifest excerpts that have a MIDI GT (MAESTRO;
MoisesDB v0.1 has none -> N/A-GT, skipped). The "stem" input reuses the C1
BS-RoFormer 6-stem cache, never re-separates.

Prerequisites checked up front:
- eval excerpts + MAESTRO MIDI under .cache/eval/ (scripts/download_eval_data.py
  --dataset maestro --with-midi);
- C1 stems under .workspace/bench/stems/separation/bs_roformer_6stem/
  (`just bench-separation --models bs_roformer_6stem`);
- HF_TOKEN for muscriptor (gated HF repo), from the environment OR the
  git-ignored repo .env (exported env wins; see .env.example) — Basic Pitch
  (ONNX) needs no token.

Each (model, input, conditioning, excerpt) cell is cached under
.workspace/bench/results/transcription/ (variant key "<input>-<cond>"), so a
rerun resumes. Aggregates land in .workspace/bench/aggregates/transcription/
and the results table of docs/bench/transcription.md is refreshed between its
BENCH-RESULTS markers.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from music_workbench.bench.cache import BenchCache  # noqa: E402
from music_workbench.bench.manifest import Manifest, load_manifest  # noqa: E402
from music_workbench.bench.registry import TASKS, get_model  # noqa: E402
from music_workbench.bench.transcription import (  # noqa: E402
    CONDITIONS,
    INPUTS,
    STEM_MODEL_ID,
    run_transcription_bench,
)

TRANSCRIPTION_MODELS = ("basic-pitch-onnx", "muscriptor-medium")


def check_prerequisites(model_ids: list[str]) -> list[str]:
    """Return the list of blocking problems (empty = ready to run).

    HF_TOKEN comes from the environment OR the git-ignored repo .env (an
    exported variable wins) — same convention as scripts/muscriptor_smoke.py.
    """
    from music_workbench.env import load_repo_dotenv

    load_repo_dotenv()
    problems: list[str] = []
    if any(m.startswith("muscriptor") for m in model_ids) and not os.environ.get("HF_TOKEN"):
        problems.append(
            "HF_TOKEN is not set (neither exported nor in the repo .env — see "
            ".env.example) — required by the gated MuScriptor HF repos "
            "(basic-pitch-onnx alone does not need it)"
        )
    for model_id in (STEM_MODEL_ID,):
        from music_workbench.separation.bs_roformer_backend import missing_prerequisites

        missing = missing_prerequisites(get_model(model_id).checkpoint_spec_id or "")
        if missing:
            problems.append(
                f"C1 stem cache needs checkpoint {model_id}: missing {missing} — run "
                "scripts/download_msst_checkpoints.py --accept-unknown-license, then "
                f"`just bench-separation --models {model_id}`"
            )
    return problems


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--models", default=",".join(TRANSCRIPTION_MODELS))
    parser.add_argument(
        "--excerpts",
        default="all",
        help="comma-separated dataset filters (urmp,maestro) or 'all'",
    )
    parser.add_argument(
        "--app-separator-excerpts",
        type=int,
        default=3,
        help="number of URMP excerpts for the app-separator mini-check "
        "(6-stem 'other' stem vs oracle stem, SDR) — quantified limitation, "
        "not a matrix column (mission C2c)",
    )
    args = parser.parse_args()

    model_ids = [m.strip() for m in args.models.split(",") if m.strip()]
    unknown = [m for m in model_ids if m not in TRANSCRIPTION_MODELS]
    if unknown:
        raise SystemExit(f"Unknown models {unknown}; available: {list(TRANSCRIPTION_MODELS)}")

    problems = check_prerequisites(model_ids)
    if problems:
        for p in problems:
            print(f"PREREQUISITE MISSING: {p}", file=sys.stderr)
        raise SystemExit(1)

    task = TASKS["transcription"]
    manifest = load_manifest(task.manifest_path)
    if args.excerpts != "all":
        wanted = set(args.excerpts.split(","))
        manifest = Manifest(
            version=manifest.version,
            task=manifest.task,
            excerpt_seconds=manifest.excerpt_seconds,
            seed=manifest.seed,
            selection=manifest.selection,
            excerpts=tuple(e for e in manifest.excerpts if e.dataset in wanted),
        )
    print(
        f"Manifest v{manifest.version}: {len(manifest.excerpts)} excerpts, "
        f"models: {model_ids}, inputs: {list(INPUTS)}, conditioning: {list(CONDITIONS)}"
    )

    cache = BenchCache()
    aggregates = run_transcription_bench(manifest, model_ids, cache)

    # C2c: quantified limitation — app separator's "other" stem vs URMP oracle
    # stems on the first N URMP excerpts (mini-check, not a matrix column).
    from music_workbench.bench.report import (
        render_app_separator_markdown,
        render_transcription_markdown,
        update_doc_block,
    )
    from music_workbench.bench.transcription import app_separator_check

    urmp_excerpts = [e for e in manifest.by_dataset("urmp")][: args.app_separator_excerpts]
    app_check = app_separator_check(urmp_excerpts, cache) if urmp_excerpts else None
    if app_check is not None:
        cache.store_aggregate("transcription", "app_separator_check", app_check)

    task.doc_path.parent.mkdir(parents=True, exist_ok=True)
    if task.doc_path.exists():
        block = render_transcription_markdown(aggregates)
        if app_check is not None:
            block += render_app_separator_markdown(app_check)
        update_doc_block(task.doc_path, block)
        print(f"Updated results table in {task.doc_path}")
    else:
        print(f"Doc {task.doc_path} not found; aggregates only in .workspace/bench/aggregates/")

    for key, agg in aggregates.items():
        m = agg["metrics"]
        print(
            f"[{key}] N={agg['n_excerpts']} onset {m['onset_f1']['mean']:.3f} "
            f"offset {m['offset_f1']['mean']:.3f} frame {m['frame_f1']['mean']:.3f} "
            f"multi {m['multi_f1']['mean']:.3f}"
        )


if __name__ == "__main__":
    main()
