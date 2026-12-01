"""Pure chord-evaluation metrics: Chord Symbol Recall (CSR) and frame accuracy.

Both metrics are computed on timed chord annotations (``.lab`` segments:
``start end label``) in two vocabularies, reported separately:

- ``majmin``: every chord is mapped to ``<root>:maj`` / ``<root>:min`` based on
  its third (major third -> maj, minor third -> min), ``N`` stays ``N``.
  Slash basses are stripped. This matches the MIREX maj/min comparison used by
  ``mir_eval.chord``.
- ``full``: the grand vocabulary — the normalized ``<root>:<quality>`` label
  is kept as-is (e.g. ``C:maj7``), slash basses stripped, ``N`` stays ``N``.

Definitions (documented in the README so they can be critiqued):

- CSR (Chord Symbol Recall): for each reference segment, take the estimated
  segment with maximal temporal overlap; the segment counts as correct if the
  vocabulary-mapped labels are equal. CSR is the duration-weighted fraction of
  correct reference segments over the total reference duration.
- Frame accuracy: both annotations are sampled on a uniform frame grid
  (default hop 10 ms) over [0, duration]; a frame is correct when the mapped
  labels coincide. Accuracy is the fraction of correct frames.

Everything here is pure Python + numpy-free list logic, so it is unit-testable
without mir_eval; :func:`mir_eval_cross_check` optionally compares against
``mir_eval.chord`` when the bench dependency group is installed.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from music_workbench.chords.detection import NOTE_NAME_TO_PITCH_CLASS

VOCABULARIES: tuple[str, ...] = ("majmin", "full")
NO_CHORD = "N"

# Qualities whose third is minor (mir_eval-style majmin mapping by third).
_MINOR_THIRD_QUALITIES = frozenset(
    {
        "min",
        "m",
        "min6",
        "m6",
        "min7",
        "m7",
        "min9",
        "m9",
        "min11",
        "m11",
        "min13",
        "m13",
        "dim",
        "o",
        "dim7",
        "o7",
        "hdim7",
        "m7b5",
        "minmaj7",
        "mmaj7",
    }
)

# Canonical spelling for the grand vocabulary: map common aliases to one form.
_QUALITY_ALIASES: dict[str, str] = {
    "": "maj",
    "maj": "maj",
    "major": "maj",
    "m": "min",
    "min": "min",
    "minor": "min",
    "maj7": "maj7",
    "ma7": "maj7",
    "m7": "min7",
    "min7": "min7",
    "7": "7",
    "dom7": "7",
    "dim": "dim",
    "o": "dim",
    "dim7": "dim7",
    "o7": "dim7",
    "hdim7": "hdim7",
    "m7b5": "hdim7",
    "aug": "aug",
    "+": "aug",
    "sus": "sus4",
    "sus4": "sus4",
    "sus2": "sus2",
    "6": "6",
    "maj6": "6",
    "m6": "min6",
    "min6": "min6",
    "9": "9",
    "maj9": "maj9",
    "m9": "min9",
    "min9": "min9",
}


@dataclass(frozen=True)
class ChordSegment:
    """One timed chord annotation: [start, end) in seconds with a label."""

    start: float
    end: float
    label: str


def parse_lab_text(text: str) -> list[ChordSegment]:
    """Parse ``.lab`` content (``start<TAB>end<TAB>label`` per line)."""
    segments: list[ChordSegment] = []
    for lineno, raw_line in enumerate(text.splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) < 3:
            raise ValueError(f"Invalid .lab line {lineno}: {raw_line!r} (expected 3 columns)")
        start, end = float(parts[0]), float(parts[1])
        if end < start:
            raise ValueError(f"Invalid .lab line {lineno}: end < start ({raw_line!r})")
        segments.append(ChordSegment(start=start, end=end, label=" ".join(parts[2:])))
    segments.sort(key=lambda seg: seg.start)
    return segments


def read_lab(path: Path) -> list[ChordSegment]:
    """Read a ``.lab`` file from disk."""
    return parse_lab_text(path.read_text(encoding="utf-8"))


def parse_chord_label(label: str) -> tuple[int | None, str]:
    """Parse a Harte-style label into (root pitch class, normalized quality).

    Slash basses are stripped. ``N``/empty labels return ``(None, "")``.
    Returns ``(None, "")`` for unparseable roots as well.
    """
    normalized = label.strip()
    if normalized.upper() in {"N", "NC", "N.C.", "X"}:
        return None, ""
    if "/" in normalized:
        normalized = normalized.split("/", 1)[0]
    if ":" in normalized:
        root, quality = normalized.split(":", 1)
    else:
        root, quality = normalized, ""
    root = root.strip()
    if root not in NOTE_NAME_TO_PITCH_CLASS:
        return None, ""
    quality = quality.strip().lower()
    return NOTE_NAME_TO_PITCH_CLASS[root], _QUALITY_ALIASES.get(quality, quality or "maj")


_PITCH_CLASS_NAMES = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")


def normalize_label(label: str, vocabulary: str) -> str:
    """Map a raw label to its canonical form in ``vocabulary`` (majmin | full)."""
    if vocabulary not in VOCABULARIES:
        raise ValueError(f"Unknown vocabulary {vocabulary!r}; expected one of {VOCABULARIES}")
    root_pc, quality = parse_chord_label(label)
    if root_pc is None:
        return NO_CHORD
    root = _PITCH_CLASS_NAMES[root_pc]
    if vocabulary == "majmin":
        return f"{root}:min" if quality in _MINOR_THIRD_QUALITIES else f"{root}:maj"
    return f"{root}:{quality}"


def _mapped(segments: list[ChordSegment], vocabulary: str) -> list[tuple[float, float, str]]:
    return [(seg.start, seg.end, normalize_label(seg.label, vocabulary)) for seg in segments]


def _label_at(segments: list[tuple[float, float, str]], time_s: float) -> str:
    """Label of the segment covering ``time_s`` (last matching wins on overlap)."""
    current = NO_CHORD
    for start, end, label in segments:
        if start <= time_s < end:
            current = label
    return current


def chord_symbol_recall(
    reference: list[ChordSegment],
    estimate: list[ChordSegment],
    vocabulary: str = "majmin",
) -> float:
    """Duration-weighted Chord Symbol Recall (see module docstring for the definition).

    Returns 0.0 when the reference has zero total duration.
    """
    ref = _mapped(reference, vocabulary)
    est = _mapped(estimate, vocabulary)
    total = 0.0
    correct = 0.0
    for start, end, ref_label in ref:
        duration = end - start
        if duration <= 0.0:
            continue
        total += duration
        # Estimated segment with maximal overlap with the reference segment.
        best_overlap = 0.0
        best_label = NO_CHORD
        for est_start, est_end, est_label in est:
            overlap = min(end, est_end) - max(start, est_start)
            if overlap > best_overlap:
                best_overlap = overlap
                best_label = est_label
        if best_label == ref_label:
            correct += duration
    if total <= 0.0:
        return 0.0
    return correct / total


def frame_accuracy(
    reference: list[ChordSegment],
    estimate: list[ChordSegment],
    vocabulary: str = "majmin",
    hop_s: float = 0.01,
    duration_s: float | None = None,
) -> float:
    """Frame-wise label accuracy on a uniform grid (see module docstring).

    The grid spans [0, duration_s]; when ``duration_s`` is None it is the max
    segment end of both annotations. Returns 0.0 when the grid is empty.
    """
    if hop_s <= 0.0:
        raise ValueError("hop_s must be > 0")
    ref = _mapped(reference, vocabulary)
    est = _mapped(estimate, vocabulary)
    if duration_s is None:
        ends = [seg.end for seg in reference] + [seg.end for seg in estimate]
        duration_s = max(ends) if ends else 0.0
    n_frames = int(duration_s / hop_s)
    if n_frames <= 0:
        return 0.0
    correct = 0
    for frame_idx in range(n_frames):
        time_s = frame_idx * hop_s
        if _label_at(ref, time_s) == _label_at(est, time_s):
            correct += 1
    return correct / n_frames


def evaluate_pair(
    reference: list[ChordSegment],
    estimate: list[ChordSegment],
    duration_s: float | None = None,
    hop_s: float = 0.01,
) -> dict[str, float]:
    """All reported metrics for one (reference, estimate) pair, both vocabularies."""
    metrics: dict[str, float] = {}
    for vocabulary in VOCABULARIES:
        metrics[f"csr_{vocabulary}"] = chord_symbol_recall(reference, estimate, vocabulary)
        metrics[f"frame_acc_{vocabulary}"] = frame_accuracy(
            reference, estimate, vocabulary, hop_s=hop_s, duration_s=duration_s
        )
    return metrics


def mir_eval_cross_check(
    reference: list[ChordSegment],
    estimate: list[ChordSegment],
) -> dict[str, float]:
    """majmin metrics from ``mir_eval.chord`` (requires the bench dependency group).

    Used to validate the internal implementation; raises RuntimeError with a
    clear message when mir_eval is not installed.
    """
    try:
        import mir_eval  # ty: ignore[unresolved-import]
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "mir_eval is not installed; cross-check needs `uv sync --locked --group bench`."
        ) from exc

    ref_intervals = np.asarray([[seg.start, seg.end] for seg in reference], dtype=np.float64)
    est_intervals = np.asarray([[seg.start, seg.end] for seg in estimate], dtype=np.float64)
    ref_labels = [seg.label for seg in reference]
    est_labels = [seg.label for seg in estimate]
    scores = mir_eval.chord.evaluate(ref_intervals, ref_labels, est_intervals, est_labels)
    return {key: float(scores[key]) for key in ("majmin", "root", "mirex")}
