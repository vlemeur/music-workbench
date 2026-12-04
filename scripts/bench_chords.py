"""Chord-detection tools, two modes.

1. Single-file runtime/stats (smoke tool on one user file — no GT, no CSR):

       just bench-chords song.wav                          # all backends
       just bench-chords song.wav --backend madmom

2. Decision probe over IDMT-SMT-CHORDS (rich human-reference GT):

       just bench-chords --probe 4
       just bench-chords --probe 4 --models madmom,chordmini_btc,chordmini_chordnet

   CSR Exact on full rich labels + per-quality breakdown + emitted richness,
   on a seeded subset of N wavs. Cells cached under .workspace/bench (rerun
   resumes); the probe table of docs/bench/chords.md is refreshed between its
   PROBE-RESULTS markers.

Heavy — run it yourself, never from an agent session.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from music_workbench.chords.benchmark import benchmark_chord_detection
from music_workbench.chords.detection import list_chord_detection_backends
from music_workbench.progress import print_progress

CHORD_MODELS = ("madmom", "chordmini_btc", "chordmini_chordnet")


def _build_parser() -> argparse.ArgumentParser:
    backend_ids = [backend.backend_id for backend in list_chord_detection_backends()]
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "input_wav",
        type=Path,
        nargs="?",
        help="Input WAV file to analyze (single-file mode; omit with --probe)",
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
        "--probe",
        type=int,
        default=0,
        metavar="N_WAVS",
        help="run the rich-GT probe on N seeded IDMT-SMT-CHORDS wavs "
        "(needs scripts/download_eval_data.py --dataset idmt-chords)",
    )
    parser.add_argument(
        "--models",
        default=",".join(CHORD_MODELS),
        help="comma-separated bench model ids for --probe mode",
    )
    return parser


def _run_probe(model_ids: list[str], n_wavs: int) -> None:
    from music_workbench.bench.cache import BenchCache
    from music_workbench.bench.chord_probe import run_chord_probe
    from music_workbench.bench.registry import TASKS
    from music_workbench.bench.report import render_probe_markdown

    probe_agg = run_chord_probe(model_ids, n_wavs=n_wavs, cache=BenchCache())
    for model_id, agg in probe_agg.items():
        c = agg["csr_mean"]
        pq = {k: round(v, 3) for k, v in agg["per_quality_exact"].items()}
        print(
            f"[probe {model_id}] N={agg['n_wavs']} wavs CSR exact {c['csr_exact']:.3f} "
            f"majmin {c['csr_majmin']:.3f} | unique labels est {agg['unique_labels_est']} "
            f"| per-quality {pq}"
        )
    task = TASKS["chords"]
    doc = task.doc_path
    doc.parent.mkdir(parents=True, exist_ok=True)
    if doc.exists():
        text = doc.read_text(encoding="utf-8")
        block = render_probe_markdown(probe_agg)
        m_start, m_end = "<!-- PROBE-RESULTS:START -->", "<!-- PROBE-RESULTS:END -->"
        lead = "Auto-generated from the IDMT probe cache — do not edit by hand."
        new = f"{m_start}\n\n{lead}\n\n{block}\n\n{m_end}"
        if m_start in text and m_end in text:
            before, rest = text.split(m_start, 1)
            _old, after = rest.split(m_end, 1)
            doc.write_text(before + new + after, encoding="utf-8")
        else:
            doc.write_text(text.rstrip("\n") + "\n\n" + new + "\n", encoding="utf-8")
        print(f"Updated probe table in {doc}")


def main() -> None:
    parser = _build_parser()
    args = parser.parse_args()

    if args.probe > 0:
        model_ids = [m.strip() for m in args.models.split(",") if m.strip()]
        unknown = [m for m in model_ids if m not in CHORD_MODELS]
        if unknown:
            raise SystemExit(f"Unknown models {unknown}; available: {list(CHORD_MODELS)}")
        _run_probe(model_ids, args.probe)
        return

    if args.input_wav is None:
        parser.error("input_wav is required unless --probe is given")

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
