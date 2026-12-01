"""Slow smoke tests for the benchmark pipelines.

These download model weights (demucs htdemucs, madmom) and run real inference
on short synthetic fixtures — excluded from `just test` / CI fast suite via
the `slow` marker, included in `just test-all`. The CI `bench-smoke` job runs
the equivalent `just bench-sep --smoke` / `just bench-chords --smoke`.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent

pytestmark = pytest.mark.slow


def _run_script(script: str, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, f"scripts/{script}", *args],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=1800,
    )


def test_bench_separation_smoke_end_to_end(tmp_path: Path) -> None:
    results_dir = tmp_path / "results-sep"
    completed = _run_script("bench_separation.py", "--smoke", "--results-dir", str(results_dir))
    assert completed.returncode == 0, completed.stderr
    payload = (results_dir / "results.json").read_text(encoding="utf-8")
    assert '"smoke": true' in payload
    assert '"sdr_db"' in payload


def test_bench_chords_smoke_end_to_end(tmp_path: Path) -> None:
    results_dir = tmp_path / "results-chords"
    completed = _run_script("bench_chords.py", "--smoke", "--results-dir", str(results_dir))
    assert completed.returncode == 0, completed.stderr
    payload = (results_dir / "results.json").read_text(encoding="utf-8")
    assert '"smoke": true' in payload
    assert '"csr_majmin"' not in payload  # records store metric rows, not raw keys
    assert '"CSR"' in payload


def test_download_musdb_resolves_zenodo_file() -> None:
    """The pinned Zenodo record must still expose the 7s sample file (network)."""
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "download_musdb", REPO_ROOT / "scripts" / "download_musdb.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    zenodo_file = module.fetch_zenodo_file(module.ZENODO_SAMPLE_RECORD, module.ZENODO_SAMPLE_FILE)
    assert zenodo_file.filename == "MUSDB18-7-WAV.zip"
    assert len(zenodo_file.md5) == 32
    assert zenodo_file.size_bytes > 1e8
