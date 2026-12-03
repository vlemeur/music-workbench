"""Basic Pitch (ONNX) transcription backend — the default, no-prerequisite one.

The upstream ``basic-pitch`` package cannot be locked on Python 3.14 (its
``tensorflow<2.15.1`` pin has no cp314 wheels), so the inference is vendored
(ONNX-only) in this subpackage and the checkpoint is the official Spotify
ICASP-2022 model re-hosted unchanged at hf://daserge/basic-pitch-onnx
(Apache-2.0, sha256 2c3c1d14... in that repo's README).
"""

from __future__ import annotations

from pathlib import Path

from music_workbench.progress import ProgressCallback
from music_workbench.transcription.base import TranscriptionBackend
from music_workbench.transcription.models import (
    DEFAULT_TRANSCRIPTION_OUTPUT_DIR,
    Note,
    TranscriptionResult,
)

# Official Basic Pitch ICASP-2022 ONNX weights, re-hosted unchanged (Apache-2.0).
DEFAULT_MODEL_REPO_ID = "daserge/basic-pitch-onnx"
DEFAULT_MODEL_FILENAME = "nmp.onnx"
DEFAULT_CACHE_DIR = Path(".cache/basic-pitch-onnx")

MIDI_VELOCITY_SCALE = 127


class BasicPitchOnnxBackend:
    """Transcription via the vendored Basic Pitch ONNX model.

    Basic Pitch has no instrument conditioning: the ``conditioning`` argument
    of the common interface is accepted and ignored (documented here on
    purpose). Notes get ``instrument="unknown"`` — a cheap documented
    heuristic would be "piano" (the model's training domain), but "unknown" is
    more honest for polyphonic mixtures.
    """

    name = "basic-pitch-onnx"
    label = "Rapide (Basic Pitch ONNX) — sans prérequis"
    requires_token = False

    def __init__(
        self,
        model_repo_id: str = DEFAULT_MODEL_REPO_ID,
        model_filename: str = DEFAULT_MODEL_FILENAME,
        cache_dir: Path | None = None,
    ) -> None:
        self.model_repo_id = model_repo_id
        self.model_filename = model_filename
        self.cache_dir = cache_dir or DEFAULT_CACHE_DIR

    def _ensure_checkpoint(self) -> Path:
        """Download the ONNX checkpoint into .cache/ on first use (not gated)."""
        from huggingface_hub import hf_hub_download

        return Path(
            hf_hub_download(
                repo_id=self.model_repo_id,
                filename=self.model_filename,
                cache_dir=str(self.cache_dir),
            )
        )

    def transcribe(
        self,
        path: Path,
        conditioning: list[str] | None = None,
        output_dir: Path | None = None,
        *,
        progress: ProgressCallback,
    ) -> TranscriptionResult:
        # conditioning is accepted and ignored for inference: Basic Pitch has no
        # instrument vocabulary to constrain decoding with (see class docstring).
        # It is still recorded in the cache sidecar so a later muscriptor run on
        # the same file is never confused with this one.

        from music_workbench.progress import ProgressReporter
        from music_workbench.transcription.basic_pitch_onnx.inference import OnnxModel, predict
        from music_workbench.transcription.cache import load_cached, save_cache

        reporter = ProgressReporter(progress)
        out_dir = output_dir or DEFAULT_TRANSCRIPTION_OUTPUT_DIR
        out_dir.mkdir(parents=True, exist_ok=True)
        midi_path = out_dir / f"{path.stem}_basic_pitch_onnx.mid"

        cached = load_cached(midi_path, path, self.name, self.model_repo_id, conditioning)
        if cached is not None:
            reporter.finish("Résultat existant rechargé (cache)")
            return cached

        reporter.report(0.0, "Vérification du checkpoint ONNX…")
        model_path = self._ensure_checkpoint()
        reporter.report(0.05, "Chargement du modèle…")
        model = OnnxModel(model_path)
        reporter.report(0.1, "Inférence Basic Pitch…")
        _model_output, midi_data, note_events = predict(path, model)

        notes = [
            Note(
                pitch=int(pitch),
                onset=float(start),
                offset=float(end),
                instrument="unknown",
                velocity=int(round(MIDI_VELOCITY_SCALE * amplitude)),
            )
            for start, end, pitch, amplitude, _pitch_bend in note_events
        ]

        reporter.report(0.9, "Écriture du MIDI…")
        midi_data.write(str(midi_path))

        result = TranscriptionResult(
            backend=self.name,
            source=path,
            notes=notes,
            midi_path=midi_path,
            model=self.model_repo_id,
        )
        save_cache(result, conditioning)
        reporter.finish()
        return result


# Protocol conformance (structural typing; declared for ty/mypy-style checkers).
_: type[TranscriptionBackend] = BasicPitchOnnxBackend
