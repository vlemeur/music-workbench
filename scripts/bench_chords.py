"""Run the chord-detection benchmark and persist results to results/chords/.

For every (track × input condition × backend) it computes Chord Symbol Recall
and frame accuracy against the reference .lab, in both the majmin and the full
(grand) vocabulary. Conditions: the full mix, and the "other" stem separated by
htdemucs. Writes ``results/chords/results.json``; the markdown table is
rendered by ``scripts/render_bench_tables.py`` (chained by ``just bench-chords``).

Usage:
    uv run python scripts/bench_chords.py                     # corpus + all backends
    uv run python scripts/bench_chords.py --smoke             # 1 synthetic track, madmom only
    uv run python scripts/bench_chords.py --corpus data/external/chords --audio-dir /path/to/audio
    uv run python scripts/bench_chords.py --models madmom --conditions mix

Full runs download model weights on first use and take a long time — launch
them yourself, not in CI. ``--smoke`` is the CI path.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from music_workbench import logger
from music_workbench.chords.bench import (
    BENCH_CHORD_MODELS,
    CONDITIONS,
    DEFAULT_MODEL_IDS,
    RESULTS_DIR,
    SMOKE_MODEL_IDS,
    WORK_DIR_NAME,
    aggregate_chord_metrics,
    build_chord_protocol,
    find_chord_tracks,
    make_synthetic_chord_track,
    run_chord_benchmark,
    save_results_json,
)

DATA_EXTERNAL = Path("data") / "external"
CHORDS_DIR = DATA_EXTERNAL / "chords"
SMOKE_DIR = DATA_EXTERNAL / "smoke-chords"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--corpus",
        type=Path,
        default=CHORDS_DIR,
        help=f"Chord corpus root with .lab annotations (default: {CHORDS_DIR}).",
    )
    parser.add_argument(
        "--audio-dir",
        type=Path,
        default=None,
        help="Extra directory to look up audio files by track id (e.g. Billboard audio).",
    )
    parser.add_argument(
        "--models",
        default=None,
        help="Comma-separated backend ids (default: all; --smoke forces madmom). "
        f"Available: {', '.join(BENCH_CHORD_MODELS)}.",
    )
    parser.add_argument(
        "--conditions",
        default=None,
        help="Comma-separated input conditions (default: mix,other_stem). "
        f"Available: {', '.join(CONDITIONS)}.",
    )
    parser.add_argument(
        "--device",
        default="auto",
        choices=["auto", "cpu", "cuda", "mps"],
        help="Inference device for the htdemucs 'other' stem condition (default: auto).",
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
        help=(
            "End-to-end smoke run: 1 synthetic 6 s track with known chords, madmom only, mix only."
        ),
    )
    args = parser.parse_args()

    if args.smoke:
        logger.info("Smoke mode: synthesizing a 6 s chord fixture under %s", SMOKE_DIR)
        tracks = [make_synthetic_chord_track(SMOKE_DIR)]
        model_ids = list(SMOKE_MODEL_IDS)
        conditions = ("mix",)
        max_tracks = 1
    else:
        tracks = find_chord_tracks(args.corpus, audio_dir=args.audio_dir)
        if not tracks:
            raise FileNotFoundError(
                f"No (audio, .lab) pairs found under {args.corpus}. "
                "Run scripts/download_chords.py first, or use --smoke."
            )
        model_ids = args.models.split(",") if args.models else list(DEFAULT_MODEL_IDS)
        unknown = [m for m in model_ids if m not in BENCH_CHORD_MODELS]
        if unknown:
            raise ValueError(f"Unknown backends {unknown}; available: {list(BENCH_CHORD_MODELS)}")
        conditions = tuple(args.conditions.split(",")) if args.conditions else CONDITIONS
        unknown_conditions = [c for c in conditions if c not in CONDITIONS]
        if unknown_conditions:
            raise ValueError(
                f"Unknown conditions {unknown_conditions}; available: {list(CONDITIONS)}"
            )
        max_tracks = args.max_tracks

    logger.info(
        "Chord benchmark: %d track(s), models=%s, conditions=%s%s",
        len(tracks) if max_tracks is None else min(len(tracks), max_tracks),
        model_ids,
        conditions,
        " (smoke)" if args.smoke else "",
    )

    work_root = args.results_dir / WORK_DIR_NAME
    records = run_chord_benchmark(
        tracks=tracks,
        model_ids=model_ids,
        work_root=work_root,
        conditions=conditions,
        device=args.device,
        max_tracks=max_tracks,
    )
    rows = aggregate_chord_metrics(records)

    payload: dict[str, object] = {
        "protocol": build_chord_protocol(
            corpus_dir=args.corpus if not args.smoke else SMOKE_DIR,
            model_ids=model_ids,
            conditions=conditions,
            device=args.device,
            smoke=args.smoke,
            n_tracks=len({r.track for r in records}),
        ),
        "records": [record.as_dict() for record in records],
        "aggregated": rows,
    }
    out_path = save_results_json(args.results_dir / "results.json", payload)
    logger.info(
        "Results written to %s (%d records, %d aggregated rows)",
        out_path,
        len(records),
        len(rows),
    )
    for row in rows:
        logger.info(
            "  %s | %s | %s | %s | mean=%.3f | std=%.3f | n=%s",
            row["model"],
            row["condition"],
            row["vocabulary"],
            row["metric"],
            row["mean"],
            row["std"],
            row["n"],
        )
    print("Table rendering: uv run python scripts/render_bench_tables.py chords")


if __name__ == "__main__":
    try:
        main()
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(1)
