"""Chord-detection bench entry point, two modes.

1. Single-file runtime/stats (original `just bench-chords` behavior):

       just bench-chords song.wav                          # all backends
       just bench-chords song.wav --backend madmom

   Runtime + segment stats per backend on one user file. No GT, no CSR —
   this is the smoke/runtime tool, not the decision bench.

2. Decision matrix over the versioned manifest (mission C2):

       just bench-chords --manifest                        # all backends
       just bench-chords --manifest --models madmom,chordmini_btc

   {mix, other-stem} x {chordmini_btc, madmom} on the manifest excerpts with a
   chord GT (MAESTRO; the "other" stem is reused from the C1 cache). Scored
   with CSR Exact/MajMin/Mirex via mir_eval.chord (standard segment-majority
   sampling). Cells are cached under .workspace/bench (rerun resumes) and the
   results table of docs/bench/chords.md is refreshed.

Heavy — run it yourself, never from an agent session.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from music_workbench.chords.benchmark import benchmark_chord_detection
from music_workbench.chords.detection import list_chord_detection_backends
from music_workbench.progress import print_progress

CHORD_MODELS = ("madmom", "chordmini_btc")


def _build_parser() -> argparse.ArgumentParser:
    backend_ids = [backend.backend_id for backend in list_chord_detection_backends()]
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "input_wav",
        type=Path,
        nargs="?",
        help="Input WAV file to analyze (single-file mode; omit with --manifest)",
    )
    parser.add_argument(
        "--backend",
        action="append",
        dest="backends",
        choices=backend_ids,
        help="Backend to run. Repeat the option to benchmark several backends.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(".workspace") / "outputs" / "chord_benchmark",
        help="Directory where backend .lab files will be written (single-file mode)",
    )
    parser.add_argument(
        "--manifest",
        action="store_true",
        help="run the C2 decision matrix over the versioned manifest instead of one file",
    )
    parser.add_argument(
        "--models",
        default=",".join(CHORD_MODELS),
        help="comma-separated bench model ids for --manifest mode",
    )
    return parser


def _run_manifest_mode(model_ids: list[str]) -> None:
    from music_workbench.bench.cache import BenchCache
    from music_workbench.bench.chords import run_chords_bench
    from music_workbench.bench.manifest import load_manifest
    from music_workbench.bench.registry import TASKS
    from music_workbench.bench.report import render_chords_markdown, update_doc_block

    task = TASKS["chords"]
    manifest = load_manifest(task.manifest_path)
    print(f"Manifest v{manifest.version}: {len(manifest.excerpts)} excerpts, models: {model_ids}")
    aggregates = run_chords_bench(manifest, model_ids, BenchCache())
    task.doc_path.parent.mkdir(parents=True, exist_ok=True)
    if task.doc_path.exists():
        update_doc_block(task.doc_path, render_chords_markdown(aggregates))
        print(f"Updated results table in {task.doc_path}")
    for key, agg in aggregates.items():
        m = agg["metrics"]
        print(
            f"[{key}] N={agg['n_excerpts']} CSR exact {m['csr_exact']['mean']:.3f} "
            f"majmin {m['csr_majmin']['mean']:.3f} mirex {m['csr_mirex']['mean']:.3f}"
        )


def main() -> None:
    parser = _build_parser()
    args = parser.parse_args()

    if args.manifest:
        model_ids = [m.strip() for m in args.models.split(",") if m.strip()]
        unknown = [m for m in model_ids if m not in CHORD_MODELS]
        if unknown:
            raise SystemExit(f"Unknown models {unknown}; available: {list(CHORD_MODELS)}")
        _run_manifest_mode(model_ids)
        return

    if args.input_wav is None:
        parser.error("input_wav is required unless --manifest is given")

    backend_ids = args.backends or [
        backend.backend_id for backend in list_chord_detection_backends()
    ]
    results = benchmark_chord_detection(
        input_wav=args.input_wav,
        output_dir=args.output_dir,
        backend_ids=backend_ids,
        progress=print_progress,
    )

    for result in results:
        status = "ok" if result.success else "failed"
        output_lab = str(result.output_lab) if result.output_lab else "-"
        print(
            f"{result.label}: {status} | runtime={result.runtime_s:.2f}s | "
            f"segments={result.segment_count} | unique_labels={result.unique_label_count} | "
            f"output={output_lab}"
        )
        if result.error:
            print(f"  error: {result.error}")


if __name__ == "__main__":
    main()
