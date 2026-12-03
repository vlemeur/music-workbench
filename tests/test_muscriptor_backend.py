"""Slow tests for the MuScriptor backend's strict validation and gating errors.

These import the muscriptor package (slow marker) and skip cleanly without the
extra. They never download weights: the token-missing path must fail BEFORE any
network access.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from music_workbench.transcription import MuscriptorTokenMissingError, get_backend
from music_workbench.transcription.muscriptor_backend import MuScriptorBackend

pytestmark = pytest.mark.slow

pytest.importorskip("muscriptor", reason="muscriptor extra not installed")


def test_unknown_conditioning_group_lists_valid_names(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)  # no .env here
    monkeypatch.delenv("HF_TOKEN", raising=False)
    backend = MuScriptorBackend(model="small")
    with pytest.raises(ValueError, match="acoustic_piano"):
        backend.transcribe(tmp_path / "x.wav", conditioning=["kazoo"], progress=lambda f, m: None)


def test_missing_token_raises_before_any_download(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)  # ensure no .env is picked up
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.delenv("HUGGING_FACE_HUB_TOKEN", raising=False)
    backend = get_backend("muscriptor")
    with pytest.raises(MuscriptorTokenMissingError, match="HF_TOKEN"):
        backend.transcribe(tmp_path / "x.wav", progress=lambda f, m: None)
