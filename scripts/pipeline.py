"""Unified batch pipeline: uploads -> stems -> chords -> transcription -> score/PDF.

Default (no arguments): every audio file in .workspace/uploads, all stages, all
stems, transcription in auto-threshold mode, one score + PDF per stem.

Output layout (per track):
    .workspace/outputs/<track>/stems_<model>/   separation stems (+ chords .lab)
    .workspace/outputs/<track>/transcription/    MIDI + cache sidecar, per stem
    .workspace/outputs/<track>/score/           MusicXML + PDF + cache, per stem

Cache: every stage skips when its output already exists, so rerunning the
pipeline only computes what is missing (--no-cache forces re-execution). The
cache files are the same as the UI's, so CLI and app never duplicate work.

Examples:
    uv run python -u scripts/pipeline.py
    uv run python -u scripts/pipeline.py --track "Foret 2 - Mic"
    uv run python -u scripts/pipeline.py --stages stems
    uv run python -u scripts/pipeline.py --stages transcribe,score --stem piano
    uv run python -u scripts/pipeline.py --input path/to/file.wav --stages stems,score
"""

from __future__ import annotations

import argparse
from collections.abc import Callable
from pathlib import Path

from music_workbench import logger
from music_workbench.progress import print_progress

UPLOAD_DIR = Path(".workspace") / "uploads"
OUTPUT_DIR = Path(".workspace") / "outputs"
AUDIO_EXTS = [".wav", ".mp3"]
ALL_STAGES = ("stems", "chords", "transcribe", "score")


def _expected_stems(model: str, backend: str) -> list[str]:
    """Stem names produced by the selected separation model/backend."""
    if backend == "bs-roformer":
        from music_workbench.separation.bs_roformer_backend import BS_ROFORMER_STEMS

        return BS_ROFORMER_STEMS[model]
    from music_workbench.separation.demucs import _get_expected_stems

    return _get_expected_stems(model)


def _collect_messages() -> tuple[list[str], Callable[[float, str], None]]:
    """Progress callback that records messages (to detect cache hits)."""
    messages: list[str] = []

    def _cb(fraction: float, message: str = "") -> None:
        messages.append(message)
        print_progress(fraction, message)

    return messages, _cb


def _stage_stems(audio_path: Path, track: str, args: argparse.Namespace) -> tuple[Path | None, str]:
    from music_workbench.separation.workspace import run_split

    stems_dir = OUTPUT_DIR / track / f"stems_{args.model}"
    expected = _expected_stems(args.model, args.backend)
    if not args.no_cache and all((stems_dir / f"{s}.wav").exists() for s in expected):
        return stems_dir, "cached"
    result = run_split(
        audio_path=audio_path,
        output_dir=OUTPUT_DIR,
        model=args.model,
        backend=args.backend,
        device=args.device,
        progress=print_progress,
    )
    if result is None:
        return None, "failed"
    return result, "ran"


def _stage_chords(stems_dir: Path, stem: str, args: argparse.Namespace) -> str:
    from music_workbench.chords.inspection import predict_chords_for_stem

    lab = stems_dir / f"chords_{stem}_{args.chord_backend}.lab"
    if not args.no_cache and lab.exists():
        return "cached"
    predict_chords_for_stem(
        stems_dir / f"{stem}.wav", lab, backend_id=args.chord_backend, progress=print_progress
    )
    return "ran"


def _stage_transcribe(
    stems_dir: Path, stem: str, track: str, args: argparse.Namespace
) -> tuple[object | None, str]:
    from music_workbench.transcription.basic_pitch_onnx.backend import BasicPitchOnnxBackend

    backend = BasicPitchOnnxBackend()
    messages, cb = _collect_messages()
    result = backend.transcribe(
        stems_dir / f"{stem}.wav",
        output_dir=OUTPUT_DIR / track / "transcription",
        progress=cb,
        auto_thresholds=(args.transcription_mode == "auto"),
        frame_threshold=args.frame_threshold,
        onset_threshold=args.onset_threshold,
    )
    status = "cached" if any("cache" in m.lower() for m in messages) else "ran"
    return result, status


def _stage_score(track: str, stem: str, transcription, args: argparse.Namespace) -> str:
    from music_workbench.chords.inspection import read_chords_lab
    from music_workbench.score import ScoreOptions, score_from_transcription

    stems_dir = OUTPUT_DIR / track / f"stems_{args.model}"
    lab = stems_dir / f"chords_{stem}_{args.chord_backend}.lab"
    chords = read_chords_lab(lab) if (not args.no_cache and lab.exists()) else None
    messages, cb = _collect_messages()
    score_from_transcription(
        transcription,
        chords=chords,
        options=ScoreOptions(
            title=f"{track} - {stem}",
            include_chords=chords is not None,
        ),
        output_dir=OUTPUT_DIR / track / "score",
        progress=cb,
    )
    return "cached" if any("cache" in m.lower() for m in messages) else "ran"


def _resolve_inputs(args: argparse.Namespace) -> list[Path]:
    """Resolve --input/--track into a list of audio files."""
    from music_workbench.separation.demucs import find_audio_files

    if args.track:
        for ext in AUDIO_EXTS:
            candidate = UPLOAD_DIR / f"{args.track}{ext}"
            if candidate.exists():
                return [candidate]
        raise FileNotFoundError(f"No upload named {args.track!r} in {UPLOAD_DIR}")
    input_path = Path(args.input) if args.input else UPLOAD_DIR
    if input_path.is_file():
        return [input_path]
    if not input_path.is_dir():
        raise FileNotFoundError(f"Input not found: {input_path}")
    return sorted(find_audio_files(input_path, AUDIO_EXTS))


def run_pipeline(args: argparse.Namespace) -> list[dict[str, str]]:
    """Run the selected stages over the resolved inputs. Returns a summary rows."""
    rows: list[dict[str, str]] = []
    files = _resolve_inputs(args)
    if not files:
        logger.warning("No audio files found in %s", args.input or UPLOAD_DIR)
        return rows
    stages = {"stems"} if args.stems_only else set(args.stages.split(","))
    for audio_path in files:
        track = audio_path.stem
        logger.info("🎼 Track: %s", track)
        stems_dir: Path | None = None
        if "stems" in stages:
            stems_dir, status = _stage_stems(audio_path, track, args)
            rows.append({"track": track, "stage": "stems", "status": status})
        else:
            candidate = OUTPUT_DIR / track / f"stems_{args.model}"
            stems_dir = candidate if candidate.exists() else None
            rows.append(
                {"track": track, "stage": "stems", "status": "cached" if stems_dir else "missing"}
            )
        if stems_dir is None:
            logger.error("No stems for %s — skipping remaining stages.", track)
            continue
        expected = _expected_stems(args.model, args.backend)
        stems = args.stem or expected
        stems = [s for s in stems if (stems_dir / f"{s}.wav").exists()]
        if not stems:
            logger.warning("No matching stems %s in %s", args.stem or expected, stems_dir)
            continue
        for stem in stems:
            if "chords" in stages:
                try:
                    status = _stage_chords(stems_dir, stem, args)
                except Exception as exc:  # one stem must not kill the whole run
                    logger.error("chords failed for %s/%s: %s", track, stem, exc)
                    status = "failed"
                rows.append({"track": track, "stage": f"chords:{stem}", "status": status})
            transcription = None
            if "transcribe" in stages or "score" in stages:
                try:
                    transcription, status = _stage_transcribe(stems_dir, stem, track, args)
                except Exception as exc:
                    logger.error("transcribe failed for %s/%s: %s", track, stem, exc)
                    status = "failed"
                if "transcribe" in stages:
                    rows.append({"track": track, "stage": f"transcribe:{stem}", "status": status})
            if "score" in stages and transcription is not None:
                try:
                    status = _stage_score(track, stem, transcription, args)
                except Exception as exc:
                    logger.error("score failed for %s/%s: %s", track, stem, exc)
                    status = "failed"
                rows.append({"track": track, "stage": f"score:{stem}", "status": status})
    return rows


def _print_summary(rows: list[dict[str, str]]) -> None:
    if not rows:
        return
    logger.info("📋 Pipeline summary:")
    for row in rows:
        logger.info("  %-40s %-18s %s", row["track"], row["stage"], row["status"])


def build_parser() -> argparse.ArgumentParser:
    from music_workbench.chords.detection import (
        DEFAULT_CHORD_BACKEND,
        list_chord_detection_backends,
    )
    from music_workbench.separation.bs_roformer_backend import (
        BS_ROFORMER_MODELS,
        DEFAULT_BS_ROFORMER_MODEL,
    )
    from music_workbench.separation.demucs import DEMUCS_MODELS

    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--input",
        type=str,
        default=None,
        help="Audio file or directory to process (default: .workspace/uploads).",
    )
    parser.add_argument(
        "--track",
        type=str,
        default=None,
        help="Process a single upload by track name (without extension).",
    )
    parser.add_argument(
        "--stages",
        type=str,
        default=",".join(ALL_STAGES),
        help=f"Comma-separated stages among {ALL_STAGES} (default: all).",
    )
    parser.add_argument(
        "--stems-only",
        action="store_true",
        help="Shorthand for --stages stems (separation only).",
    )
    parser.add_argument(
        "--stem",
        action="append",
        default=None,
        help="Restrict chords/transcribe/score to this stem (repeatable; default: all stems).",
    )
    parser.add_argument(
        "--transcription-mode",
        choices=["auto", "manual"],
        default="auto",
        help="Auto: thresholds chosen by sweep. Manual: use the sliders' values below.",
    )
    parser.add_argument("--frame-threshold", type=float, default=0.3)
    parser.add_argument("--onset-threshold", type=float, default=0.5)
    parser.add_argument(
        "--chord-backend",
        choices=[b.backend_id for b in list_chord_detection_backends()],
        default=DEFAULT_CHORD_BACKEND,
    )
    # Defaults match the Streamlit UI: BS-RoFormer 6-stem, not Demucs.
    parser.add_argument(
        "--model",
        "-n",
        default=DEFAULT_BS_ROFORMER_MODEL,
        choices=[*DEMUCS_MODELS, *BS_ROFORMER_MODELS],
    )
    parser.add_argument("--backend", default="bs-roformer", choices=["demucs", "bs-roformer"])
    parser.add_argument("--device", default="auto", help="cpu, cuda, mps or auto.")
    parser.add_argument(
        "--no-cache", action="store_true", help="Force re-execution even if outputs exist."
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    unknown = ({"stems"} if args.stems_only else set(args.stages.split(","))) - set(ALL_STAGES)
    if unknown:
        raise SystemExit(f"Unknown stages: {sorted(unknown)} (choose among {ALL_STAGES})")
    rows = run_pipeline(args)
    _print_summary(rows)


if __name__ == "__main__":
    main()
