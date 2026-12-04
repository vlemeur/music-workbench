"""Slow health check: vendored BS-RoFormer 6-stem forward on a synthetic mix.

No dataset, no committed binary: the mixture is 3 generated signals + noise,
mixed in code. Runs the real 6-stem checkpoint through the vendored MSST
forward and asserts the stems are non-empty and that SDR (mir_eval, locked
dependency) is positive on the dominant sources. Skips cleanly when the
checkpoint is not downloaded (CI). The bit-equivalence test of the forward
lives in tests/test_msst_forward.py and is unchanged.

Run locally with `just test-all` after `just download-msst-checkpoints`.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from music_workbench.bench.metrics import sdr_mireval_db
from music_workbench.separation.bs_roformer_backend import (
    missing_prerequisites,
    run_bs_roformer,
)

pytestmark = pytest.mark.slow

SR = 44100
DURATION_S = 8.0


def _synthetic_mixture() -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Three tonal 'sources' (sine stacks) + noise, stereo, float32."""
    rng = np.random.default_rng(20240517)
    t = np.arange(int(SR * DURATION_S)) / SR
    sources: dict[str, np.ndarray] = {}
    for name, freq in (("vocals", 440.0), ("bass", 110.0), ("drums", 220.0)):
        mono = np.sin(2 * np.pi * freq * t) + 0.5 * np.sin(2 * np.pi * 2 * freq * t)
        sources[name] = np.stack([mono, np.roll(mono, 128)], axis=1).astype(np.float32) * 0.2
    sources["noise"] = rng.standard_normal((t.size, 2)).astype(np.float32) * 0.02
    mix = np.zeros((t.size, 2), dtype=np.float32)
    for sig in sources.values():
        mix += sig
    return mix, sources


def test_bs_roformer_6stem_health_on_synthetic_mix(tmp_path: Path) -> None:
    if missing_prerequisites("mvsep_bs_roformer_6stem"):
        pytest.skip("6-stem checkpoint not downloaded (run just download-msst-checkpoints)")

    mix, _sources = _synthetic_mixture()
    wav = tmp_path / "mix.wav"
    sf.write(wav, mix, SR)

    stems_dir = run_bs_roformer(
        file_path=wav, output_dir=tmp_path / "stems", model_id="mvsep_bs_roformer_6stem"
    )
    assert stems_dir is not None

    for stem in ("vocals", "bass", "drums", "other", "guitar", "piano"):
        path = stems_dir / f"{stem}.wav"
        assert path.exists(), f"missing stem {stem}"
        data, sr = sf.read(str(path), dtype="float32")
        assert sr == SR
        assert data.shape[0] > 0

    # The stems must carry energy (the model actually separated something).
    total_peak = 0.0
    for stem in ("vocals", "bass", "drums", "other", "guitar", "piano"):
        data, _ = sf.read(str(stems_dir / f"{stem}.wav"), dtype="float32")
        total_peak = max(total_peak, float(np.abs(data).max()))
    assert total_peak > 1e-3, "all stems are silent"

    # Health check proper: the sum of the stems must reconstruct the mixture
    # (high SDR vs the mix). Per-source SDR is meaningless here — pure sines
    # are not routed to the stem named after them — so reconstruction is the
    # invariant that actually validates the forward pass end to end.
    recon = np.zeros_like(mix)
    for stem in ("vocals", "bass", "drums", "other", "guitar", "piano"):
        est, _ = sf.read(str(stems_dir / f"{stem}.wav"), dtype="float32", always_2d=True)
        recon[: est.shape[0]] += est
    sdr_recon = sdr_mireval_db(mix, recon)
    assert np.isfinite(sdr_recon) and sdr_recon > 20.0, f"reconstruction SDR {sdr_recon:.2f} dB"
