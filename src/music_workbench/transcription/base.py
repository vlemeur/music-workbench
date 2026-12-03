"""Common backend interface for audio-to-MIDI transcription."""

from __future__ import annotations

from pathlib import Path
from typing import Protocol

from music_workbench.transcription.models import TranscriptionResult


class TranscriptionBackend(Protocol):
    """Common interface implemented by every transcription backend.

    `conditioning` is a list of instrument-group names (MuScriptor MT3 groups)
    used to constrain decoding. Backends without instrument conditioning
    accept the argument and ignore it (documented per backend).
    """

    name: str
    label: str
    requires_token: bool

    def transcribe(
        self,
        path: Path,
        conditioning: list[str] | None = None,
        output_dir: Path | None = None,
    ) -> TranscriptionResult: ...
