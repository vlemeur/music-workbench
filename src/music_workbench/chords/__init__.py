"""Chord detection backends, audio inspection helpers and benchmarks."""

from music_workbench.chords.benchmark import (
    ChordBenchmarkResult,
    benchmark_chord_detection,
    compute_chord_label_agreement,
    run_chord_benchmark,
)
from music_workbench.chords.detection import (
    BACKENDS,
    DEFAULT_CHORD_BACKEND,
    ChordDetectionBackend,
    get_chord_detection_backend,
    list_chord_detection_backends,
    list_ui_chord_detection_backends,
    predict_chords_from_wave,
)
from music_workbench.chords.inspection import (
    ChordSegment,
    extract_wav_clip_bytes,
    load_waveform_for_plot,
    predict_chords_for_stem,
    read_chords_lab,
)

__all__ = [
    "BACKENDS",
    "DEFAULT_CHORD_BACKEND",
    "ChordBenchmarkResult",
    "ChordDetectionBackend",
    "ChordSegment",
    "benchmark_chord_detection",
    "compute_chord_label_agreement",
    "extract_wav_clip_bytes",
    "get_chord_detection_backend",
    "list_chord_detection_backends",
    "list_ui_chord_detection_backends",
    "load_waveform_for_plot",
    "predict_chords_for_stem",
    "predict_chords_from_wave",
    "read_chords_lab",
    "run_chord_benchmark",
]
