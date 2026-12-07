"""On-disk cache for transcription results (same "outputs exist -> skip" behavior
as stem separation): a MIDI file plus a JSON sidecar with the note list.

The sidecar records the conditioning groups used, so re-running with a different
conditioning never silently reuses the previous result.
"""

from __future__ import annotations

import json
from pathlib import Path

from music_workbench.transcription.models import Note, TranscriptionResult


def sidecar_path(midi_path: Path) -> Path:
    """JSON sidecar path next to a transcription MIDI file."""
    return midi_path.with_suffix(".notes.json")


def load_cached(
    midi_path: Path,
    source: Path,
    backend_name: str,
    model: str,
    conditioning: list[str] | None,
    params: dict[str, float] | None = None,
) -> TranscriptionResult | None:
    """Return the cached TranscriptionResult if MIDI + sidecar exist and match."""
    meta_path = sidecar_path(midi_path)
    if not (midi_path.exists() and meta_path.exists()):
        return None
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if meta.get("conditioning") != (conditioning or []):
        return None
    if meta.get("params", {}) != (params or {}):
        return None
    notes = [Note(**n) for n in meta.get("notes", [])]
    return TranscriptionResult(
        backend=backend_name,
        source=source,
        notes=notes,
        midi_path=midi_path,
        model=model,
    )


def load_cached_any_params(
    midi_path: Path,
    source: Path,
    backend_name: str,
    model: str,
    conditioning: list[str] | None,
) -> TranscriptionResult | None:
    """Like load_cached, but ignores the params key.

    Used by the UI to pick up transcriptions produced outside the session
    (e.g. by scripts/pipeline.py), where the exact thresholds used are unknown.
    """
    meta_path = sidecar_path(midi_path)
    if not (midi_path.exists() and meta_path.exists()):
        return None
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if meta.get("conditioning") != (conditioning or []):
        return None
    notes = [Note(**n) for n in meta.get("notes", [])]
    return TranscriptionResult(
        backend=backend_name,
        source=source,
        notes=notes,
        midi_path=midi_path,
        model=model,
    )


def save_cache(
    result: TranscriptionResult,
    conditioning: list[str] | None,
    params: dict[str, float] | None = None,
) -> None:
    """Write the JSON sidecar next to the result's MIDI file."""
    if result.midi_path is None:
        return
    payload = {
        "conditioning": conditioning or [],
        "params": params or {},
        "notes": [
            {
                "pitch": n.pitch,
                "onset": n.onset,
                "offset": n.offset,
                "instrument": n.instrument,
                "velocity": n.velocity,
            }
            for n in result.notes
        ],
    }
    sidecar_path(result.midi_path).write_text(json.dumps(payload), encoding="utf-8")
