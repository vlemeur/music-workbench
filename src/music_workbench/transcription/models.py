"""Shared data model for transcription backends."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

# Default output location for transcription artifacts (git-ignored workspace).
DEFAULT_TRANSCRIPTION_OUTPUT_DIR = Path(".workspace/outputs/transcription")


@dataclass(frozen=True)
class Note:
    """One transcribed note.

    Attributes
    ----------
    pitch : int
        MIDI note number (0-127).
    onset : float
        Start time in seconds.
    offset : float
        End time in seconds.
    instrument : str
        Instrument label. Backends without instrument detection use "unknown".
    velocity : int | None
        MIDI velocity (0-127) when the backend provides one, else None.
    """

    pitch: int
    onset: float
    offset: float
    instrument: str
    velocity: int | None = None


@dataclass(frozen=True)
class TranscriptionResult:
    """Result of a transcription run: notes + a written MIDI file."""

    backend: str
    source: Path
    notes: list[Note] = field(default_factory=list)
    midi_path: Path | None = None
    model: str = ""
    # Auto-threshold sweep table (Basic Pitch "auto" mode), for UI display only.
    sweep: list[dict[str, float]] | None = None
