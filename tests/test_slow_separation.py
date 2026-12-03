"""Slow tests: real Demucs inference on a synthetic fixture.

These download model weights and run full stem separation, so they are marked
`slow` and excluded from CI (`pytest -m "not slow"`). Run them locally with
`just test-all`.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from music_workbench.separation.demucs import run_demucs

pytestmark = pytest.mark.slow


def test_run_demucs_on_synthetic_wav(synthetic_wav: Path, tmp_path: Path) -> None:
    """Full Demucs inference on a tiny synthetic WAV must produce all stems."""
    stems_dir = run_demucs(
        file_path=synthetic_wav,
        output_dir=tmp_path / "outputs",
        model="htdemucs",
        segment=7,
        progress=lambda f, m: None,
    )

    assert stems_dir is not None
    for stem in ("vocals", "drums", "bass", "other"):
        assert (stems_dir / f"{stem}.wav").exists()
