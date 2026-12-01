"""Run the stem-separation benchmark and persist results to results/separation/.

Writes ``results/separation/results.json`` (protocol + per-track records +
aggregated rows). The publishable markdown table is rendered separately by
``scripts/render_bench_tables.py`` (also chained by ``just bench-sep``).

Usage:
    uv run python scripts/bench_separation.py                 # MUSDB 7s sample, all models
    uv run python scripts/bench_separation.py --smoke         # 1 synthetic track, htdemucs only
    uv run python scripts/bench_separation.py --full          # MUSDB18-HQ test set
    uv run python scripts/bench_separation.py --models htdemucs,htdemucs_ft --max-tracks 5

Full runs take hours and download RoFormer checkpoints on first use — they are
meant to be launched by the user, not in CI. ``--smoke`` is the CI path.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from music_workbench import logger
from music_workbench.separation.bench import (
    BENCH_MODELS,
    DEFAULT_MODEL_IDS,
    RESULTS_DIR,
    SMOKE_MODEL_IDS,
    WORK_DIR_NAME,
    aggregate_sdr,
    build_protocol,
    find_musdb_tracks,
    make_synthetic_musdb_track,
    run_separation_benchmark,
    save_results_json,
)

DATA_EXTERNAL = Path("data") / "external"
SAMPLE_DIR = DATA_EXTERNAL / "musdb18-7s"
FULL_DIR = DATA_EXTERNAL / "musdb18hq"
SMOKE_DIR = DATA_EXTERNAL / "smoke"


def _resolve_dataset(args: argparse.Namespace) -> tuple[Path, str | None, bool]:
    """Return (dataset_root, subset, is_smoke)."""
    if args.smoke:
        return SMOKE_DIR, None, True
    if args.dataset_dir is not None:
        return args.dataset_dir, args.subset, False
    if args.full:
        return FULL_DIR, args.subset, False
    for candidate in (SAMPLE_DIR, FULL_DIR):
        if candidate.exists():
            return candidate, args.subset, False
    raise FileNotFoundError(
        f"No MUSDB dataset under {DATA_EXTERNAL}. Run `uv run python scripts/download_musdb.py` "
        "first, or use --smoke for a synthetic end-to-end check."
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=None,
        help="MUSDB root (default: auto-detect data/external/musdb18-7s then musdb18hq).",
    )
    parser.add_argument(
        "--full",
        action="store_true",
        help="Use the full MUSDB18-HQ directory (data/external/musdb18hq).",
    )
    parser.add_argument(
        "--subset",
        default="test",
        choices=["test", "train", "all"],
        help="MUSDB subset to evaluate (default: test; 'all' disables the filter).",
    )
    parser.add_argument(
        "--models",
        default=None,
        help="Comma-separated model ids (default: all; --smoke forces htdemucs). "
        f"Available: {', '.join(BENCH_MODELS)}.",
    )
    parser.add_argument(
        "--device",
        default="auto",
        choices=["auto", "cpu", "cuda", "mps"],
        help="Inference device (default: auto).",
    )
    parser.add_argument(
        "--max-tracks",
        type=int,
        default=None,
        help="Cap the number of tracks (default: all; --smoke uses 1).",
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=RESULTS_DIR,
        help=f"Where results.json is written (default: {RESULTS_DIR}).",
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="End-to-end smoke run: 1 synthetic 6 s track, htdemucs only, no dataset.",
    )
    args = parser.parse_args()

    dataset_root, subset, is_smoke = _resolve_dataset(args)
    subset = None if args.subset == "all" else args.subset

    if is_smoke:
        logger.info("Smoke mode: synthesizing a 6 s MUSDB-like fixture under %s", SMOKE_DIR)
        tracks = [make_synthetic_musdb_track(SMOKE_DIR)]
        model_ids = list(SMOKE_MODEL_IDS)
        max_tracks = 1
    else:
        tracks = find_musdb_tracks(dataset_root, subset=subset)
        if not tracks:
            raise FileNotFoundError(
                f"No MUSDB tracks (mixture.wav + stems) found under {dataset_root}"
                + (f"/{subset}" if subset else "")
                + ". Run scripts/download_musdb.py first."
            )
        model_ids = args.models.split(",") if args.models else list(DEFAULT_MODEL_IDS)
        unknown = [m for m in model_ids if m not in BENCH_MODELS]
        if unknown:
            raise ValueError(f"Unknown models {unknown}; available: {list(BENCH_MODELS)}")
        max_tracks = args.max_tracks

    logger.info(
        "Separation benchmark: %d track(s), models=%s, device=%s%s",
        len(tracks) if max_tracks is None else min(len(tracks), max_tracks),
        model_ids,
        args.device,
        " (smoke)" if is_smoke else "",
    )

    work_root = args.results_dir / WORK_DIR_NAME
    records = run_separation_benchmark(
        tracks=tracks,
        model_ids=model_ids,
        work_root=work_root,
        device=args.device,
        max_tracks=max_tracks,
    )
    rows = aggregate_sdr(records)

    payload: dict[str, object] = {
        "protocol": build_protocol(
            dataset_root=dataset_root,
            subset=subset,
            model_ids=model_ids,
            device=args.device,
            smoke=is_smoke,
            n_tracks=len({r.track for r in records}),
        ),
        "records": [record.as_dict() for record in records],
        "aggregated": rows,
    }
    out_path = save_results_json(args.results_dir / "results.json", payload)
    logger.info(
        "Results written to %s (%d records, %d aggregated rows)", out_path, len(records), len(rows)
    )
    for row in rows:
        logger.info(
            "  %s | %s | mean=%.2f dB | std=%.2f | n=%s",
            row["model"],
            row["stem"],
            row["mean"],
            row["std"],
            row["n"],
        )
    print("Table rendering: uv run python scripts/render_bench_tables.py separation")


if __name__ == "__main__":
    try:
        main()
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(1)
