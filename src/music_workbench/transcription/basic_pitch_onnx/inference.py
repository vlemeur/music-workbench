# Vendored from spotify/basic-pitch (Apache-2.0), file basic_pitch/inference.py,
# reduced to the ONNX Runtime path only (no TensorFlow/CoreML/TFLite branches,
# no CLI save helpers). Input/output tensor names are the upstream ones from the
# official ICASP-2022 nmp.onnx export, with a positional fallback.
# Copyright 2022 Spotify AB — licensed under the Apache License, Version 2.0.

from __future__ import annotations

import pathlib
from collections.abc import Iterable
from typing import cast

import librosa
import numpy as np
import numpy.typing as npt
import onnxruntime as ort
import pretty_midi

from music_workbench.transcription.basic_pitch_onnx.constants import (
    ANNOTATIONS_FPS,
    AUDIO_N_SAMPLES,
    AUDIO_SAMPLE_RATE,
    AUDIO_WINDOW_LENGTH,
    FFT_HOP,
)
from music_workbench.transcription.basic_pitch_onnx.note_creation import model_output_to_notes

# Upstream ONNX export tensor names (official nmp.onnx from spotify/basic-pitch).
_ONNX_INPUT_NAME = "serving_default_input_2:0"
_ONNX_OUTPUT_NAMES = [
    "StatefulPartitionedCall:1",  # note
    "StatefulPartitionedCall:2",  # onset
    "StatefulPartitionedCall:0",  # contour
]
_OUTPUT_KEYS = ["note", "onset", "contour"]


class OnnxModel:
    """ONNX Runtime session wrapper for the Basic Pitch ICASP-2022 model."""

    def __init__(self, model_path: str | pathlib.Path):
        providers = ["CPUExecutionProvider"]
        if "CUDAExecutionProvider" in ort.get_available_providers():
            providers.insert(0, "CUDAExecutionProvider")
        self.session = ort.InferenceSession(str(model_path), providers=providers)
        input_name = self.session.get_inputs()[0].name
        self._input_name = input_name if input_name else _ONNX_INPUT_NAME
        output_names = [o.name for o in self.session.get_outputs()]
        if all(name in output_names for name in _ONNX_OUTPUT_NAMES):
            self._output_names = _ONNX_OUTPUT_NAMES
        else:
            # positional fallback: upstream order is note, onset, contour
            self._output_names = output_names

    def predict(self, x: npt.NDArray[np.float32]) -> dict[str, npt.NDArray[np.float32]]:
        outputs = cast(
            "list[npt.NDArray[np.float32]]",
            self.session.run(self._output_names, {self._input_name: x}),
        )
        return {key: value for key, value in zip(_OUTPUT_KEYS, outputs, strict=True)}


DEFAULT_ONSET_THRESHOLD = 0.5
DEFAULT_FRAME_THRESHOLD = 0.3
DEFAULT_MINIMUM_NOTE_LENGTH_MS = 127.7
DEFAULT_MINIMUM_MIDI_TEMPO = 120
DEFAULT_OVERLAPPING_FRAMES = 30


def window_audio_file(
    audio_original: npt.NDArray[np.float32], hop_size: int
) -> Iterable[tuple[npt.NDArray[np.float32], dict[str, float]]]:
    """Pad and window the signal into AUDIO_N_SAMPLES chunks."""
    for i in range(0, audio_original.shape[0], hop_size):
        window = audio_original[i : i + AUDIO_N_SAMPLES]
        if len(window) < AUDIO_N_SAMPLES:
            window = np.pad(window, pad_width=[[0, AUDIO_N_SAMPLES - len(window)]])
        t_start = float(i) / AUDIO_SAMPLE_RATE
        window_time = {"start": t_start, "end": t_start + (AUDIO_N_SAMPLES / AUDIO_SAMPLE_RATE)}
        yield np.expand_dims(window, axis=-1), window_time


def get_audio_input(
    audio_path: str | pathlib.Path, overlap_len: int, hop_size: int
) -> Iterable[tuple[npt.NDArray[np.float32], dict[str, float], int]]:
    """Read audio as mono 22.05 kHz, pad, and yield windowed chunks."""
    assert overlap_len % 2 == 0, f"overlap_length must be even, got {overlap_len}"

    audio_original, _ = librosa.load(str(audio_path), sr=AUDIO_SAMPLE_RATE, mono=True)

    original_length = audio_original.shape[0]
    audio_original = np.concatenate(
        [np.zeros((int(overlap_len / 2),), dtype=np.float32), audio_original]
    )
    for window, window_time in window_audio_file(audio_original, hop_size):
        yield np.expand_dims(window, axis=0), window_time, original_length


def unwrap_output(
    output: npt.NDArray[np.float32],
    audio_original_length: int,
    n_overlapping_frames: int,
    hop_size: int,
) -> np.ndarray | None:
    """Unwrap batched model predictions to a single (n_times, n_freqs) matrix."""
    if len(output.shape) != 3:
        return None

    n_olap = int(0.5 * n_overlapping_frames)
    if n_olap > 0:
        # remove half of the overlapping frames from beginning and end
        output = output[:, n_olap:-n_olap, :]

    output_shape = output.shape
    unwrapped_output = output.reshape(output_shape[0] * output_shape[1], output_shape[2])

    n_expected_windows = audio_original_length / hop_size
    n_frames_per_window = (AUDIO_WINDOW_LENGTH * ANNOTATIONS_FPS) - n_overlapping_frames
    return unwrapped_output[: int(n_expected_windows * n_frames_per_window), :]


def run_inference(
    audio_path: str | pathlib.Path,
    model: OnnxModel,
) -> dict[str, np.ndarray]:
    """Run the model over the whole audio file, window by window."""
    n_overlapping_frames = DEFAULT_OVERLAPPING_FRAMES
    overlap_len = n_overlapping_frames * FFT_HOP
    hop_size = AUDIO_N_SAMPLES - overlap_len

    output: dict[str, list[np.ndarray]] = {"note": [], "onset": [], "contour": []}
    audio_original_length = 0
    for audio_windowed, _, audio_original_length in get_audio_input(  # noqa: B007
        audio_path, overlap_len, hop_size
    ):
        for k, v in model.predict(audio_windowed).items():
            output[k].append(v)

    unwrapped: dict[str, np.ndarray] = {}
    for k in output:
        value = unwrap_output(
            np.concatenate(output[k]), audio_original_length, n_overlapping_frames, hop_size
        )
        assert value is not None
        unwrapped[k] = value
    return unwrapped


def predict(
    audio_path: str | pathlib.Path,
    model: OnnxModel,
    onset_threshold: float = DEFAULT_ONSET_THRESHOLD,
    frame_threshold: float = DEFAULT_FRAME_THRESHOLD,
    minimum_note_length: float = DEFAULT_MINIMUM_NOTE_LENGTH_MS,
    minimum_frequency: float | None = None,
    maximum_frequency: float | None = None,
    multiple_pitch_bends: bool = False,
    melodia_trick: bool = True,
    midi_tempo: float = DEFAULT_MINIMUM_MIDI_TEMPO,
) -> tuple[
    dict[str, np.ndarray],
    pretty_midi.PrettyMIDI,
    list[tuple[float, float, int, float, list[int] | None]],
]:
    """Run a single prediction.

    Returns:
        The model output, midi data and note events.
    """
    model_output = run_inference(audio_path, model)
    min_note_len = int(np.round(minimum_note_length / 1000 * (AUDIO_SAMPLE_RATE / FFT_HOP)))
    midi_data, note_events = model_output_to_notes(
        model_output,
        onset_thresh=onset_threshold,
        frame_thresh=frame_threshold,
        min_note_len=min_note_len,  # convert to frames
        min_freq=minimum_frequency,
        max_freq=maximum_frequency,
        multiple_pitch_bends=multiple_pitch_bends,
        melodia_trick=melodia_trick,
        midi_tempo=midi_tempo,
    )
    return model_output, midi_data, note_events


# --- Automatic threshold selection -----------------------------------------
#
# The ONNX inference is the expensive part; the note post-processing is nearly
# free. So "auto" runs the model once, sweeps (frame, onset) thresholds through
# the cheap post-processing, and picks a pair by heuristic (no ground truth).

FRAME_THRESHOLD_GRID: tuple[float, ...] = (0.10, 0.15, 0.20, 0.25, 0.30)
ONSET_THRESHOLD_GRID: tuple[float, ...] = (0.3, 0.5)
# Above this many simultaneous notes, detection is noise rather than music.
MAX_SIMUL_CAP = 12
# A candidate must keep at least this fraction of the most sensitive recall.
RECALL_TARGET = 0.95

NoteEvents = list[tuple[float, float, int, float, list[int] | None]]


def candidate_metrics(note_events: NoteEvents) -> dict[str, float]:
    """Polyphony/recall metrics for one threshold candidate."""
    onsets: dict[float, int] = {}
    for start, _end, _pitch, _amp, _bends in note_events:
        onsets[round(start, 3)] = onsets.get(round(start, 3), 0) + 1
    n_onsets = len(onsets)
    return {
        "n_notes": float(len(note_events)),
        "n_onsets": float(n_onsets),
        "max_simul": float(max(onsets.values(), default=0)),
        "chord_ratio": (sum(1 for c in onsets.values() if c > 1) / n_onsets if n_onsets else 0.0),
    }


def sweep_thresholds(
    model_output: dict[str, np.ndarray],
    *,
    frame_grid: tuple[float, ...] = FRAME_THRESHOLD_GRID,
    onset_grid: tuple[float, ...] = ONSET_THRESHOLD_GRID,
    minimum_note_length: float = DEFAULT_MINIMUM_NOTE_LENGTH_MS,
) -> list[dict[str, float]]:
    """Run the cheap note post-processing over a threshold grid.

    Returns one metrics dict per (frame, onset) pair, with the thresholds in it.
    """
    min_note_len = int(np.round(minimum_note_length / 1000 * (AUDIO_SAMPLE_RATE / FFT_HOP)))
    candidates: list[dict[str, float]] = []
    for frame_threshold in frame_grid:
        for onset_threshold in onset_grid:
            _midi, events = model_output_to_notes(
                model_output,
                onset_thresh=onset_threshold,
                frame_thresh=frame_threshold,
                min_note_len=min_note_len,
            )
            candidates.append(
                {
                    "frame_threshold": frame_threshold,
                    "onset_threshold": onset_threshold,
                    **candidate_metrics(events),
                }
            )
    return candidates


def choose_thresholds(
    candidates: list[dict[str, float]],
    onset_reference: float | None = None,
) -> tuple[float, float, str]:
    """Pick the "cleanest" threshold pair from a sweep (highest stable frame).

    Rule: if even the most sensitive candidate is monophonic, the source is
    probably monophonic -> keep defaults. Otherwise pick the highest
    frame_threshold keeping >= RECALL_TARGET of the best recall with
    max_simul <= MAX_SIMUL_CAP; onset_threshold is the one whose onset count
    is closest to `onset_reference` (prefer the 0.5 default on ties).
    """
    if not candidates:
        return DEFAULT_FRAME_THRESHOLD, DEFAULT_ONSET_THRESHOLD, "empty sweep"
    max_notes = max(c["n_notes"] for c in candidates)
    best_simul = max(c["max_simul"] for c in candidates)
    if best_simul <= 1:
        return (
            DEFAULT_FRAME_THRESHOLD,
            DEFAULT_ONSET_THRESHOLD,
            "monophonic source: defaults kept",
        )
    eligible = [
        c
        for c in candidates
        if c["n_notes"] >= RECALL_TARGET * max_notes and c["max_simul"] <= MAX_SIMUL_CAP
    ]
    if not eligible:
        return (
            DEFAULT_FRAME_THRESHOLD,
            DEFAULT_ONSET_THRESHOLD,
            "no stable candidate: defaults kept",
        )
    best_frame = max(c["frame_threshold"] for c in eligible)
    same_frame = [c for c in eligible if c["frame_threshold"] == best_frame]
    if onset_reference is not None:
        chosen = min(
            same_frame,
            key=lambda c: (abs(c["n_onsets"] - onset_reference), c["onset_threshold"] != 0.5),
        )
    else:
        chosen = max(same_frame, key=lambda c: c["onset_threshold"])
    return (
        chosen["frame_threshold"],
        chosen["onset_threshold"],
        f"auto: frame={chosen['frame_threshold']}, onset={chosen['onset_threshold']}",
    )


def predict_auto(
    audio_path: str | pathlib.Path,
    model: OnnxModel,
    *,
    minimum_note_length: float = DEFAULT_MINIMUM_NOTE_LENGTH_MS,
) -> tuple[
    dict[str, np.ndarray],
    pretty_midi.PrettyMIDI,
    NoteEvents,
    dict[str, object],
]:
    """Predict with automatically chosen (frame, onset) thresholds.

    Runs the ONNX model once, sweeps thresholds through the cheap
    post-processing, picks a pair with `choose_thresholds`, and decodes with it.
    Returns the model output, midi data, note events, and an info dict with the
    resolved thresholds, the decision reason, and the sweep table.
    """
    model_output = run_inference(audio_path, model)
    y, sr = librosa.load(str(audio_path), sr=AUDIO_SAMPLE_RATE, mono=True)
    onset_reference = float(len(librosa.onset.onset_detect(y=y, sr=sr)))
    table = sweep_thresholds(model_output, minimum_note_length=minimum_note_length)
    frame_threshold, onset_threshold, reason = choose_thresholds(
        table, onset_reference=onset_reference
    )
    min_note_len = int(np.round(minimum_note_length / 1000 * (AUDIO_SAMPLE_RATE / FFT_HOP)))
    midi_data, note_events = model_output_to_notes(
        model_output,
        onset_thresh=onset_threshold,
        frame_thresh=frame_threshold,
        min_note_len=min_note_len,
    )
    info: dict[str, object] = {
        "frame_threshold": frame_threshold,
        "onset_threshold": onset_threshold,
        "reason": reason,
        "onset_reference": onset_reference,
        "table": table,
    }
    return model_output, midi_data, note_events, info
