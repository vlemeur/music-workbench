"""Benchmark helpers for chord-detection backends."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

from music_workbench.chords.detection import (
    get_chord_detection_backend,
    predict_chords_from_wave,
)
from music_workbench.chords.inspection import ChordSegment
from music_workbench.progress import ProgressCallback


@dataclass(frozen=True)
class ChordBenchmarkResult:
    """Summary of one backend run during a benchmark."""

    backend_id: str
    label: str
    output_lab: Path | None
    runtime_s: float
    segment_count: int
    unique_label_count: int
    success: bool
    error: str | None = None


def run_chord_benchmark(
    input_wav: Path,
    output_dir: Path,
    backend_ids: list[str],
    *,
    progress: ProgressCallback,
) -> list[ChordBenchmarkResult]:
    """Run several backends on the same file and return lightweight benchmark summaries."""

    results: list[ChordBenchmarkResult] = []
    output_dir.mkdir(parents=True, exist_ok=True)

    for i, backend_id in enumerate(backend_ids):
        backend = get_chord_detection_backend(backend_id)
        output_lab = output_dir / f"chords_{backend_id}.lab"
        start = time.perf_counter()
        base = i / len(backend_ids)
        span = 1.0 / len(backend_ids)

        def _backend_cb(
            f: float, m: str, base: float = base, span: float = span, bid: str = backend_id
        ) -> None:
            progress(base + span * f, f"[{bid}] {m}")

        try:
            predict_chords_from_wave(
                input_wav=input_wav,
                output_lab=output_lab,
                method=backend_id,
                progress=_backend_cb,
            )
            runtime_s = time.perf_counter() - start
            labels = set()
            segment_count = 0
            for raw_line in output_lab.read_text(encoding="utf-8").splitlines():
                line = raw_line.strip()
                if not line:
                    continue
                parts = line.split()
                if len(parts) < 3:
                    continue
                segment_count += 1
                labels.add(parts[2])
            results.append(
                ChordBenchmarkResult(
                    backend_id=backend_id,
                    label=backend.label,
                    output_lab=output_lab,
                    runtime_s=runtime_s,
                    segment_count=segment_count,
                    unique_label_count=len(labels),
                    success=True,
                )
            )
        except Exception as exc:
            runtime_s = time.perf_counter() - start
            results.append(
                ChordBenchmarkResult(
                    backend_id=backend_id,
                    label=backend.label,
                    output_lab=output_lab if output_lab.exists() else None,
                    runtime_s=runtime_s,
                    segment_count=0,
                    unique_label_count=0,
                    success=False,
                    error=str(exc),
                )
            )

    return results


def benchmark_chord_detection(
    input_wav: Path,
    output_dir: Path,
    backend_ids: list[str],
    *,
    progress: ProgressCallback,
) -> list[ChordBenchmarkResult]:
    """Benchmark several chord backends on one input file."""
    if not input_wav.exists():
        raise FileNotFoundError(f"Stem wav not found: {input_wav}")
    return run_chord_benchmark(
        input_wav=input_wav,
        output_dir=output_dir,
        backend_ids=backend_ids,
        progress=progress,
    )


def compute_chord_label_agreement(
    first_segments: list[ChordSegment],
    second_segments: list[ChordSegment],
    *,
    step_s: float = 0.1,
) -> float | None:
    """Compute a simple exact-label agreement over time."""
    if not first_segments or not second_segments:
        return None
    if step_s <= 0:
        raise ValueError("step_s must be > 0")

    max_time = min(first_segments[-1].end_s, second_segments[-1].end_s)
    if max_time <= 0:
        return None

    matches = 0
    total = 0
    time_s = 0.0
    first_index = 0
    second_index = 0

    while time_s < max_time:
        while first_index + 1 < len(first_segments) and first_segments[first_index].end_s <= time_s:
            first_index += 1
        while (
            second_index + 1 < len(second_segments)
            and second_segments[second_index].end_s <= time_s
        ):
            second_index += 1

        if first_segments[first_index].label == second_segments[second_index].label:
            matches += 1
        total += 1
        time_s += step_s

    if total == 0:
        return None
    return matches / total
