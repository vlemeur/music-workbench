"""MuScriptor (Kyutai/Mirelo, MIT) transcription backend — thin adapter.

No fork, no vendoring: this wraps ``muscriptor==0.4.0`` (optional extra)
behind the common interface. The package is imported lazily so this module
(and the whole app) works without the extra installed.
"""

from __future__ import annotations

import os
from pathlib import Path

from music_workbench.progress import ProgressCallback
from music_workbench.transcription.base import TranscriptionBackend
from music_workbench.transcription.errors import (
    MuscriptorGatedError,
    MuscriptorNotInstalledError,
    MuscriptorTokenMissingError,
)
from music_workbench.transcription.models import (
    DEFAULT_TRANSCRIPTION_OUTPUT_DIR,
    Note,
    TranscriptionResult,
)

MUSCRIPTOR_MODELS: tuple[str, ...] = ("small", "medium", "large")
DEFAULT_MUSCRIPTOR_MODEL = "medium"


class MuScriptorBackend:
    """Transcription via MuScriptor MT3 models (gated HuggingFace repos).

    ``conditioning`` accepts MT3_FULL_PLUS group names (see
    ``mapping.STEM_TO_MT3_GROUPS``); unknown names raise a ValueError listing
    all 35 valid groups. Gating is handled with distinct typed errors and NO
    download is attempted when HF_TOKEN is absent.
    """

    name = "muscriptor"
    label = "Quality (MuScriptor) — medium model by default"
    requires_token = True

    def __init__(self, model: str = DEFAULT_MUSCRIPTOR_MODEL) -> None:
        if model not in MUSCRIPTOR_MODELS:
            raise ValueError(
                f"Unknown MuScriptor model {model!r}; valid: {', '.join(MUSCRIPTOR_MODELS)}"
            )
        self.model = model

    @staticmethod
    def _hf_token() -> str | None:
        # .env in the current working directory (repo root when the app runs)
        # is loaded when python-dotenv is available (part of the muscriptor
        # extra); an exported HF_TOKEN always wins (override=False).
        # importlib keeps the import optional: no static dependency on the extra.
        try:
            import importlib

            load_dotenv = importlib.import_module("dotenv").load_dotenv
            load_dotenv(dotenv_path=Path.cwd() / ".env")
        except ModuleNotFoundError:
            pass
        token = os.environ.get("HF_TOKEN")
        return token or None  # empty string counts as unset

    def transcribe(
        self,
        path: Path,
        conditioning: list[str] | None = None,
        output_dir: Path | None = None,
        *,
        progress: ProgressCallback,
        frame_threshold: float = 0.3,
        onset_threshold: float = 0.5,
        auto_thresholds: bool = False,
    ) -> TranscriptionResult:
        # frame_threshold/onset_threshold/auto_thresholds are accepted and
        # ignored: MuScriptor has no equivalent decoding knobs (Protocol).
        # importlib: the extra is optional, so no static import of muscriptor
        # (keeps `ty check` green without the extra installed).
        import importlib

        from music_workbench.progress import ProgressReporter
        from music_workbench.transcription.cache import load_cached, save_cache

        reporter = ProgressReporter(progress)
        out_dir = output_dir or DEFAULT_TRANSCRIPTION_OUTPUT_DIR
        out_dir.mkdir(parents=True, exist_ok=True)
        midi_path = out_dir / f"{path.stem}_muscriptor_{self.model}.mid"
        model_id = f"MuScriptor/muscriptor-{self.model}"

        cached = load_cached(midi_path, path, self.name, model_id, conditioning)
        if cached is not None:
            reporter.finish("Existing result reloaded (cache)")
            return cached

        try:
            events_mod = importlib.import_module("muscriptor.events")
            mt3_mod = importlib.import_module("muscriptor.tokenizer.mt3")
            tm_mod = importlib.import_module("muscriptor.transcription_model")
            dl_mod = importlib.import_module("muscriptor.utils.download")
        except ModuleNotFoundError as e:
            raise MuscriptorNotInstalledError(self.model) from e
        NoteEndEvent = events_mod.NoteEndEvent
        ProgressEvent = events_mod.ProgressEvent
        MT3_FULL_PLUS_GROUP_NAMES = mt3_mod.MT3_FULL_PLUS_GROUP_NAMES
        TranscriptionModel = tm_mod.TranscriptionModel
        ModelDownloadError = dl_mod.ModelDownloadError

        if conditioning:
            invalid = [g for g in conditioning if g not in MT3_FULL_PLUS_GROUP_NAMES]
            if invalid:
                raise ValueError(
                    f"Unknown MT3_FULL_PLUS group(s): {', '.join(invalid)}. "
                    f"Valid groups ({len(MT3_FULL_PLUS_GROUP_NAMES)}): "
                    + ", ".join(MT3_FULL_PLUS_GROUP_NAMES)
                )

        if not self._hf_token():
            # No token: fail BEFORE any download attempt.
            raise MuscriptorTokenMissingError(self.model)

        reporter.report(0.0, f"Loading model {self.model}…")
        try:
            model = TranscriptionModel.load_model(self.model)
        except ModelDownloadError as e:
            raise MuscriptorGatedError(self.model, cause=str(e)) from e
        reporter.report(0.02, "Model loaded — transcribing…")

        # Consume the event stream once: ProgressEvent drives the mandatory
        # progress reporting (completed/total chunks), note events are collected.
        events: list = []
        notes: list[Note] = []
        for event in model.transcribe(str(path), instruments=conditioning or None):
            events.append(event)
            if isinstance(event, ProgressEvent) and event.total:
                reporter.report(
                    0.02 + 0.96 * (event.completed / event.total),
                    f"Chunk {event.completed}/{event.total}",
                )
            elif isinstance(event, NoteEndEvent):
                start = event.start_event
                notes.append(
                    Note(
                        pitch=start.pitch,
                        onset=start.start_time,
                        offset=event.end_time,
                        instrument=start.instrument,
                        velocity=None,
                    )
                )
        notes.sort(key=lambda n: (n.onset, n.pitch))

        reporter.report(0.98, "Writing MIDI…")
        midi_path.write_bytes(model.events_to_midi_bytes(iter(events)))

        result = TranscriptionResult(
            backend=self.name,
            source=path,
            notes=notes,
            midi_path=midi_path,
            model=model_id,
        )
        save_cache(result, conditioning)
        reporter.finish()
        return result


# Protocol conformance (structural typing; declared for type checkers).
_: type[TranscriptionBackend] = MuScriptorBackend
