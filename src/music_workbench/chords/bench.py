"""Benchmark harness for chord detection.

Evaluates chord-recognition backends on a corpus of (audio, .lab annotation)
pairs under two input conditions — the full mix and the ``other`` stem
separated by htdemucs — and reports Chord Symbol Recall (CSR) plus frame
accuracy, separately for the maj/min and grand (full) vocabularies. Pure
logic (track discovery, aggregation, rendering, synthetic fixtures) is here;
the heavy backends are invoked through :func:`predict_chords_from_wave`.

ChordFormer is intentionally absent from :data:`BENCH_CHORD_MODELS`: no public
weights were found at implementation time; see the README benchmark section.
"""

from __future__ import annotations

import math
import statistics
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import TypedDict

import numpy as np
import soundfile as sf

from music_workbench import logger
from music_workbench.chords.detection import predict_chords_from_wave
from music_workbench.chords.metrics import (
    VOCABULARIES,
    ChordSegment,
    evaluate_pair,
    parse_lab_text,
    read_lab,
)
from music_workbench.separation.bench import (
    BENCH_MODELS,
    save_results_json,
    separate_with_model,
)
from music_workbench.separation.bench import (
    build_protocol as _separation_protocol,
)

# The "other_stem" condition is separated with the base htdemucs model.
OTHER_STEM_SEPARATOR = "htdemucs"

RESULTS_DIR = Path("results") / "chords"
WORK_DIR_NAME = ".work"

# Conditions d'entrée: mix complet vs stem "other" séparé par htdemucs.
CONDITIONS: tuple[str, ...] = ("mix", "other_stem")
CONDITION_LABELS: dict[str, str] = {
    "mix": "full mix",
    "other_stem": "other stem (htdemucs)",
}

AUDIO_EXTENSIONS = (".wav", ".mp3", ".flac")


@dataclass(frozen=True)
class ChordBenchModel:
    """One chord-recognition backend in the benchmark registry."""

    backend_id: str
    label: str
    description: str


BENCH_CHORD_MODELS: dict[str, ChordBenchModel] = {
    "madmom": ChordBenchModel(
        backend_id="madmom",
        label="Madmom DeepChroma",
        description=(
            "Deep-chroma + CRF baseline (bundled madmom weights), maj/min-leaning vocabulary."
        ),
    ),
    "chordmini_chordnet": ChordBenchModel(
        backend_id="chordmini_chordnet",
        label="ChordMini ChordNet (2E1D)",
        description=(
            "ChordMini grand-vocabulary backend (2E1D checkpoint), auto-downloaded on first run."
        ),
    ),
}

SMOKE_MODEL_IDS: tuple[str, ...] = ("madmom",)
DEFAULT_MODEL_IDS: tuple[str, ...] = tuple(BENCH_CHORD_MODELS)


@dataclass(frozen=True)
class ChordTrack:
    """One benchmark track: an audio file paired with its .lab annotation."""

    track_id: str
    audio: Path
    lab: Path


@dataclass(frozen=True)
class ChordMetricRecord:
    """One metric value for (model × condition × vocabulary × metric × track)."""

    model: str
    condition: str
    vocabulary: str
    metric: str
    track: str
    value: float

    def as_dict(self) -> dict[str, object]:
        return {
            "model": self.model,
            "condition": self.condition,
            "vocabulary": self.vocabulary,
            "metric": self.metric,
            "track": self.track,
            "value": self.value,
        }


# ---------------------------------------------------------------------------
# Dataset discovery
# ---------------------------------------------------------------------------


def find_chord_tracks(
    corpus_dir: Path,
    audio_dir: Path | None = None,
    max_tracks: int | None = None,
) -> list[ChordTrack]:
    """Pair each ``.lab`` annotation under ``corpus_dir`` with an audio file.

    Audio is looked up by stem name first under ``corpus_dir``, then under
    ``audio_dir`` (useful for Billboard, whose audio is not redistributed).
    Tracks without audio are skipped with a warning.
    """
    if not corpus_dir.exists():
        raise FileNotFoundError(
            f"Chord corpus not found: {corpus_dir}. Run `scripts/download_chords.py` first "
            "(or use --smoke to synthesize fixtures)."
        )
    tracks: list[ChordTrack] = []
    for lab_path in sorted(corpus_dir.rglob("*.lab")):
        track_id = lab_path.stem
        audio = _find_audio(track_id, lab_path.parent, corpus_dir, audio_dir)
        if audio is None:
            logger.warning("No audio for %s (lab: %s) — skipped.", track_id, lab_path)
            continue
        tracks.append(ChordTrack(track_id=track_id, audio=audio, lab=lab_path))
        if max_tracks is not None and len(tracks) >= max_tracks:
            break
    return tracks


def _find_audio(
    track_id: str,
    lab_dir: Path,
    corpus_dir: Path,
    audio_dir: Path | None,
) -> Path | None:
    search_dirs = [lab_dir, corpus_dir] + ([audio_dir] if audio_dir is not None else [])
    for directory in search_dirs:
        if directory is None or not directory.exists():
            continue
        for candidate in sorted(directory.rglob(f"{track_id}.*")):
            if candidate.suffix.lower() in AUDIO_EXTENSIONS:
                return candidate
    return None


# ---------------------------------------------------------------------------
# Synthetic smoke fixture
# ---------------------------------------------------------------------------

# C - G - Am - F, 1.5 s each: classic progression with a minor chord.
SMOKE_PROGRESSION: tuple[tuple[float, str], ...] = (
    (0.0, "C:maj"),
    (1.5, "G:maj"),
    (3.0, "A:min"),
    (4.5, "F:maj"),
)

_CHORD_TONES_HZ: dict[str, tuple[float, ...]] = {
    "C": (261.63, 329.63, 392.00),
    "G": (196.00, 246.94, 392.00),
    "A": (220.00, 261.63, 329.63),  # A minor
    "F": (174.61, 220.00, 261.63),
}


def make_synthetic_chord_track(
    dest_dir: Path,
    name: str = "synthetic",
    sample_rate: int = 44100,
    segment_s: float = 1.5,
) -> ChordTrack:
    """Synthesize a short audio track with a known chord progression + its .lab.

    Pure numpy: each chord segment is a sum of its chord-tone sines plus a soft
    noise floor, so the reference annotation is exact by construction.
    """
    segments: list[ChordSegment] = []
    pieces: list[np.ndarray] = []
    for idx, (offset, label) in enumerate(SMOKE_PROGRESSION):
        root = label.split(":")[0]
        tones = _CHORD_TONES_HZ[root]
        n = int(segment_s * sample_rate)
        t = np.arange(n, dtype=np.float64) / sample_rate
        rng = np.random.default_rng(seed=idx)
        signal = 0.25 * sum(np.sin(2 * np.pi * freq * t) for freq in tones)
        signal += 0.02 * rng.standard_normal(n)
        pieces.append(signal)
        segments.append(ChordSegment(start=offset, end=offset + segment_s, label=label))
    audio = np.concatenate(pieces).astype(np.float32)
    stereo = np.stack([audio, audio], axis=1)

    track_dir = dest_dir / name
    track_dir.mkdir(parents=True, exist_ok=True)
    audio_path = track_dir / f"{name}.wav"
    sf.write(str(audio_path), stereo, sample_rate)
    lab_path = track_dir / f"{name}.lab"
    lab_path.write_text(
        "".join(f"{seg.start:.3f}\t{seg.end:.3f}\t{seg.label}\n" for seg in segments),
        encoding="utf-8",
    )
    return ChordTrack(track_id=name, audio=audio_path, lab=lab_path)


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------


def _input_wav_for_condition(
    track: ChordTrack,
    condition: str,
    work_root: Path,
    device: str,
) -> Path:
    """Audio fed to the chord detector for one condition (cached per track)."""
    if condition == "mix":
        return track.audio
    if condition == "other_stem":
        model = BENCH_MODELS["htdemucs"]
        stems = separate_with_model(model, track.audio, work_root, device=device)
        return stems["other"]
    raise ValueError(f"Unknown condition {condition!r}; expected one of {CONDITIONS}")


def run_chord_benchmark(
    tracks: list[ChordTrack],
    model_ids: list[str],
    work_root: Path,
    conditions: tuple[str, ...] = CONDITIONS,
    device: str = "auto",
    max_tracks: int | None = None,
) -> list[ChordMetricRecord]:
    """Run every (track × condition × model) and compute CSR + frame accuracy."""
    records: list[ChordMetricRecord] = []
    selected = tracks if max_tracks is None else tracks[:max_tracks]
    for track in selected:
        reference = read_lab(track.lab)
        duration_s = max((seg.end for seg in reference), default=0.0)
        for condition in conditions:
            input_wav = _input_wav_for_condition(track, condition, work_root, device)
            for model_id in model_ids:
                model = BENCH_CHORD_MODELS[model_id]
                logger.info("Chord bench: %s on %s (%s)", model.label, track.track_id, condition)
                output_lab = work_root / "labs" / model_id / condition / f"{track.track_id}.lab"
                output_lab.parent.mkdir(parents=True, exist_ok=True)
                if not output_lab.exists():
                    predict_chords_from_wave(
                        input_wav=input_wav, output_lab=output_lab, method=model.backend_id
                    )
                estimate = parse_lab_text(output_lab.read_text(encoding="utf-8"))
                metrics = evaluate_pair(reference, estimate, duration_s=duration_s)
                for vocabulary in VOCABULARIES:
                    for metric_key, value in metrics.items():
                        if not metric_key.endswith(vocabulary):
                            continue
                        metric_name = "CSR" if metric_key.startswith("csr") else "frame accuracy"
                        records.append(
                            ChordMetricRecord(
                                model=model_id,
                                condition=condition,
                                vocabulary=vocabulary,
                                metric=metric_name,
                                track=track.track_id,
                                value=value,
                            )
                        )
    return records


# ---------------------------------------------------------------------------
# Aggregation and rendering (pure)
# ---------------------------------------------------------------------------


class ChordRow(TypedDict):
    """One aggregated benchmark row (model × condition × vocabulary × metric)."""

    model: str
    condition: str
    vocabulary: str
    metric: str
    mean: float
    std: float
    n: int


def aggregate_chord_metrics(records: list[ChordMetricRecord]) -> list[ChordRow]:
    """One row per (model × condition × vocabulary × metric)."""
    groups: dict[tuple[str, str, str, str], list[float]] = {}
    for record in records:
        if not math.isfinite(record.value):
            continue
        key = (record.model, record.condition, record.vocabulary, record.metric)
        groups.setdefault(key, []).append(record.value)

    rows: list[ChordRow] = []
    for (model, condition, vocabulary, metric), values in sorted(groups.items()):
        rows.append(
            {
                "model": model,
                "condition": CONDITION_LABELS.get(condition, condition),
                "vocabulary": vocabulary,
                "metric": metric,
                "mean": statistics.fmean(values),
                "std": statistics.stdev(values) if len(values) > 1 else 0.0,
                "n": len(values),
            }
        )
    return rows


CHORD_TABLE_HEADERS = ("Model", "Condition", "Vocabulary", "Metric", "Mean", "Std", "n tracks")


def render_chord_table(rows: list[ChordRow]) -> str:
    """Render aggregated rows as a publishable markdown table (placeholder if empty)."""
    lines = [
        "| " + " | ".join(CHORD_TABLE_HEADERS) + " |",
        "|" + "|".join(["---"] * len(CHORD_TABLE_HEADERS)) + "|",
    ]
    if not rows:
        lines.append("| _run `just bench-chords` to fill this table_ | | | | | | |")
        return "\n".join(lines) + "\n"
    for row in rows:
        mean = float(row["mean"])
        std = float(row["std"])
        lines.append(
            f"| {row['model']} | {row['condition']} | {row['vocabulary']} "
            f"| {row['metric']} | {mean:.3f} | {std:.3f} | {row['n']} |"
        )
    return "\n".join(lines) + "\n"


def build_chord_protocol(
    corpus_dir: Path,
    model_ids: list[str],
    conditions: tuple[str, ...],
    device: str,
    smoke: bool,
    n_tracks: int,
    separator_model: str = OTHER_STEM_SEPARATOR,
) -> dict[str, object]:
    """Protocol metadata persisted next to the results for reproducibility."""
    protocol = _separation_protocol(
        dataset_root=corpus_dir,
        subset=None,
        model_ids=[separator_model] if "other_stem" in conditions else [],
        device=device,
        smoke=smoke,
        n_tracks=n_tracks,
    )
    protocol["dataset"] = f"chord corpus at {corpus_dir}"
    protocol["metric"] = "CSR and frame accuracy (10 ms hop), majmin and full vocabularies"
    protocol["chord_models"] = [
        {
            "model_id": model_id,
            "label": BENCH_CHORD_MODELS[model_id].label,
        }
        for model_id in model_ids
    ]
    protocol["conditions"] = list(conditions)
    protocol["vocabularies"] = list(VOCABULARIES)
    protocol["other_stem_separator"] = separator_model if "other_stem" in conditions else None
    protocol["generated_at"] = datetime.now(UTC).isoformat(timespec="seconds")
    return protocol


__all__ = [
    "AUDIO_EXTENSIONS",
    "BENCH_CHORD_MODELS",
    "CHORD_TABLE_HEADERS",
    "CONDITIONS",
    "ChordBenchModel",
    "ChordMetricRecord",
    "ChordTrack",
    "DEFAULT_MODEL_IDS",
    "RESULTS_DIR",
    "SMOKE_MODEL_IDS",
    "SMOKE_PROGRESSION",
    "WORK_DIR_NAME",
    "aggregate_chord_metrics",
    "build_chord_protocol",
    "find_chord_tracks",
    "make_synthetic_chord_track",
    "render_chord_table",
    "run_chord_benchmark",
    "save_results_json",
]
