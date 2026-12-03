"""Fast tests for the vendored MSST forward (no downloads, synthetic only).

Everything here runs in `just test` (no `slow` marker): tiny random models,
numpy-only fixtures, and the checkpoint registry. The equivalence/SDR/smoke
tests that need real checkpoints live in tests/test_slow_msst.py.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest
import torch
import yaml

from music_workbench.separation import run_split
from music_workbench.separation.bs_roformer_backend import (
    BS_ROFORMER_MODELS,
    missing_prerequisites,
    run_bs_roformer,
)
from music_workbench.separation.msst_forward import (
    CHECKPOINTS,
    MODEL_CACHE_DIR,
    BSRoformer,
    MelBandRoformer,
    build_model,
    denormalize_audio,
    get_spec,
    instruments_from_config,
    load_config,
    normalize_audio,
    resolve_device,
    sample_rate_from_config,
    separate,
)
from music_workbench.separation.msst_forward.inference import _get_windowing_array
from music_workbench.separation.msst_forward.mel import mel_filterbank

# Tiny STFT settings: n_fft=64 -> 33 freq bins.
TINY_FREQS_PER_BANDS: tuple[int, ...] = (3,) * 11  # sums to 33
TINY_STFT: dict[str, Any] = dict(
    stft_n_fft=64, stft_hop_length=16, stft_win_length=64, flash_attn=False
)


def _tiny_bs_roformer(num_stems: int = 4) -> BSRoformer:
    torch.manual_seed(0)
    return BSRoformer(
        dim=32,
        depth=1,
        stereo=True,
        num_stems=num_stems,
        time_transformer_depth=1,
        freq_transformer_depth=1,
        dim_head=8,
        heads=4,
        freqs_per_bands=TINY_FREQS_PER_BANDS,
        **TINY_STFT,
    )


def _tiny_mel_band_roformer(num_stems: int = 6) -> MelBandRoformer:
    torch.manual_seed(0)
    return MelBandRoformer(
        dim=32,
        depth=1,
        stereo=True,
        num_stems=num_stems,
        time_transformer_depth=1,
        freq_transformer_depth=1,
        dim_head=8,
        heads=4,
        num_bands=8,
        mask_estimator_depth=1,
        sample_rate=44100,
        **TINY_STFT,
    )


def _tiny_config(instruments: list[str]) -> dict:
    return {
        "audio": {"chunk_size": 2048, "sample_rate": 44100},
        "inference": {"chunk_size": 2048, "num_overlap": 2, "batch_size": 2, "normalize": True},
        "training": {"instruments": instruments, "model_type": "bs_roformer"},
        "model": {},
    }


# ---------------------------------------------------------------------------
# mel filterbank
# ---------------------------------------------------------------------------


def test_mel_filterbank_matches_librosa_defaults() -> None:
    """The numpy mel filterbank must equal librosa.filters.mel(sr, n_fft, n_mels)."""
    librosa = pytest.importorskip("librosa")
    for n_fft, n_mels in ((2048, 60), (512, 24)):
        reference = librosa.filters.mel(sr=44100, n_fft=n_fft, n_mels=n_mels)
        mine = mel_filterbank(sample_rate=44100, n_fft=n_fft, n_mels=n_mels)
        assert mine.shape == (n_mels, 1 + n_fft // 2)
        assert np.abs(reference - mine).max() < 1e-8


def test_mel_filterbank_covers_all_freqs_after_corner_fix() -> None:
    """Upstream forces mel[0][0]=1 and mel[-1,-1]=1 (some envs give 0.0 there)."""
    bank = mel_filterbank(sample_rate=44100, n_fft=2048, n_mels=60)
    bank[0][0] = 1.0
    bank[-1, -1] = 1.0
    assert (bank > 0).any(axis=0).all()


# ---------------------------------------------------------------------------
# inference helpers
# ---------------------------------------------------------------------------


def test_windowing_array_fades() -> None:
    window = _get_windowing_array(10, 3)
    assert window.shape == (10,)
    assert window[0].item() == 0.0 and window[-1].item() == 0.0
    assert window[3:7].eq(1.0).all()


def test_normalize_denormalize_roundtrip() -> None:
    rng = np.random.default_rng(0)
    audio = rng.standard_normal((2, 44100)).astype("float32")
    normed, params = normalize_audio(audio)
    assert np.allclose(denormalize_audio(normed, params), audio, atol=1e-5)


def test_normalize_silent_audio_is_safe() -> None:
    audio = np.zeros((2, 1000), dtype="float32")
    normed, params = normalize_audio(audio)
    assert np.isfinite(normed).all()
    assert params["std"] > 0.0


# ---------------------------------------------------------------------------
# models (tiny, random weights)
# ---------------------------------------------------------------------------


def test_bs_roformer_forward_shapes_and_finiteness() -> None:
    model = _tiny_bs_roformer(num_stems=4).eval()
    x = torch.randn(2, 2, 4096)
    with torch.no_grad():
        y = model(x)
    assert y.shape == (2, 4, 2, 4096)
    assert torch.isfinite(y).all()


def test_mel_band_roformer_forward_shapes_and_finiteness() -> None:
    model = _tiny_mel_band_roformer(num_stems=6).eval()
    x = torch.randn(2, 2, 4096)
    with torch.no_grad():
        y = model(x)
    assert y.shape == (2, 6, 2, 4096)
    assert torch.isfinite(y).all()


def test_rotary_embedding_interleaved_convention() -> None:
    """Regression: MSST checkpoints use rotary_embedding_torch's interleaved layout.

    angles are repeated pairwise ([f0, f0, f1, f1, ...]) and rotate_half works
    on (d r) pairs — NOT the cat((f, f)) half-split convention.
    """
    from music_workbench.separation.msst_forward.rotary import RotaryEmbedding, rotate_half

    rot = RotaryEmbedding(dim=4, base=10000)
    # freqs for dim=4: [1, 10000^(-2/4)] = [1, 0.01]
    freqs = cast("torch.Tensor", rot.freqs)
    assert torch.allclose(freqs, torch.tensor([1.0, 0.01]))
    x = torch.tensor([[[[1.0, 2.0, 3.0, 4.0]]]])  # (1, 1, 1, 4)
    out = rot.rotate_queries_or_keys(x)
    # position 0 -> angle 0 -> identity
    assert torch.allclose(out, x, atol=1e-6)
    # position 1 -> interleaved angles [1, 1, 0.01, 0.01]
    x2 = torch.tensor([[[[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0]]]])  # (1,1,2,4)
    out2 = rot.rotate_queries_or_keys(x2)
    import math

    cos = [math.cos(1.0), math.cos(1.0), math.cos(0.01), math.cos(0.01)]
    sin = [math.sin(1.0), math.sin(1.0), math.sin(0.01), math.sin(0.01)]
    expected_last = [
        5.0 * cos[0] - 6.0 * sin[0],
        6.0 * cos[1] + 5.0 * sin[1],
        7.0 * cos[2] - 8.0 * sin[2],
        8.0 * cos[3] + 7.0 * sin[3],
    ]
    assert torch.allclose(out2[0, 0, 1], torch.tensor(expected_last), atol=1e-6)
    # rotate_half on pairs: (a, b) -> (-b, a)
    assert torch.allclose(
        rotate_half(torch.tensor([1.0, 2.0, 3.0, 4.0])), torch.tensor([-2.0, 1.0, -4.0, 3.0])
    )


def test_bs_roformer_strict_state_dict_roundtrip() -> None:
    """Public MSST checkpoints load strict: a saved state dict must reload as-is."""
    model = _tiny_bs_roformer()
    clone = _tiny_bs_roformer()
    clone.load_state_dict(model.state_dict(), strict=True)
    # MSST checkpoints persist rotary_embed.freqs — the vendored module must too.
    assert any(key.endswith("rotary_embed.freqs") for key in model.state_dict())


def test_bs_roformer_rejects_bad_freqs_per_bands() -> None:
    with pytest.raises(AssertionError):
        BSRoformer(
            dim=32,
            depth=1,
            stereo=True,
            num_stems=1,
            time_transformer_depth=1,
            freq_transformer_depth=1,
            dim_head=8,
            heads=4,
            freqs_per_bands=(2, 2),  # sums to 4 != 33
            **TINY_STFT,
        )


# ---------------------------------------------------------------------------
# end-to-end separate() on a synthetic mix (tiny model, CPU)
# ---------------------------------------------------------------------------


def test_separate_end_to_end_tiny_model() -> None:
    model = _tiny_bs_roformer(num_stems=4).eval()
    config = _tiny_config(["bass", "drums", "other", "vocals"])
    rng = np.random.default_rng(1)
    mix = (0.1 * rng.standard_normal((2, 5000))).astype("float32")
    stems = separate(model, config, mix, device="cpu")
    assert list(stems.keys()) == ["bass", "drums", "other", "vocals"]
    for stem in stems.values():
        assert stem.shape == (2, 5000)
        assert np.isfinite(stem).all()


def test_separate_reports_monotonic_progress_ending_at_one() -> None:
    model = _tiny_bs_roformer(num_stems=4).eval()
    config = _tiny_config(["bass", "drums", "other", "vocals"])
    rng = np.random.default_rng(2)
    mix = (0.1 * rng.standard_normal((2, 5000))).astype("float32")
    fractions: list[float] = []
    separate(model, config, mix, device="cpu", progress_callback=fractions.append)
    assert len(fractions) > 1
    assert fractions[-1] == 1.0
    assert all(0.0 <= f <= 1.0 for f in fractions)
    assert fractions == sorted(fractions)


# ---------------------------------------------------------------------------
# config loading
# ---------------------------------------------------------------------------


def test_load_config_yaml_tuple_conversion(tmp_path: Path) -> None:
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        yaml.safe_dump(
            {
                "audio": {"chunk_size": 485100, "sample_rate": 44100},
                "inference": {"batch_size": 1, "num_overlap": 4, "normalize": True},
                "model": {"dim": 384, "depth": 8, "freqs_per_bands": [2, 2, 2]},
                "training": {"instruments": ["bass", "drums", "other", "vocals"]},
            }
        ),
        encoding="utf-8",
    )
    config = load_config(config_path)
    assert config["model"]["freqs_per_bands"] == (2, 2, 2)
    assert instruments_from_config(config) == ["bass", "drums", "other", "vocals"]
    assert sample_rate_from_config(config) == 44100


def test_build_model_rejects_unknown_type() -> None:
    with pytest.raises(ValueError, match="Unsupported model_type"):
        build_model("not_a_model", {"model": {"dim": 32, "depth": 1}})


# ---------------------------------------------------------------------------
# checkpoint registry + backend guards (no downloads)
# ---------------------------------------------------------------------------


def test_checkpoint_registry_is_documented() -> None:
    spec4 = get_spec("bs_roformer_4stem_musdb18")
    assert spec4.arch == "bs_roformer" and spec4.num_stems == 4
    assert spec4.license == "MIT"
    assert spec4.ckpt_url and spec4.ckpt_url.startswith("https://")
    assert spec4.config_url and spec4.config_url.startswith("https://")
    assert "pretrained_models.md" in spec4.provenance

    spec6 = get_spec("mvsep_bs_roformer_6stem")
    assert spec6.num_stems == 6
    assert spec6.requires_license_acceptance
    assert "mvsep.com/algorithms/77" in spec6.provenance

    with pytest.raises(ValueError, match="Unknown checkpoint spec"):
        get_spec("nope")


def test_missing_prerequisites_lists_cache_files() -> None:
    """The reported missing list must exactly match the files absent on disk."""
    for model_id in BS_ROFORMER_MODELS:
        spec = CHECKPOINTS[model_id]
        on_disk = {
            MODEL_CACHE_DIR / spec.ckpt_filename,
            MODEL_CACHE_DIR / spec.config_filename,
        }
        expected_missing = {p for p in on_disk if not p.exists()}
        reported = {Path(m.split(" ", 1)[1]) for m in missing_prerequisites(model_id)}
        assert reported == expected_missing


def test_run_bs_roformer_without_checkpoint_returns_none(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """No checkpoint present -> clean None + log message, never a download."""
    import soundfile as sf

    import music_workbench.separation.bs_roformer_backend as backend

    monkeypatch.setattr(backend, "MODEL_CACHE_DIR", tmp_path / "empty_cache")
    wav = tmp_path / "t.wav"
    sf.write(wav, np.zeros((4410, 2), dtype="float32"), 44100)
    assert run_bs_roformer(wav, tmp_path / "out", model_id=BS_ROFORMER_MODELS[0]) is None


def test_run_bs_roformer_rejects_unknown_model(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="Unsupported BS-RoFormer model"):
        run_bs_roformer(tmp_path / "t.wav", tmp_path / "out", model_id="nope")


def test_run_split_rejects_unknown_backend(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="Unsupported separation backend"):
        run_split(tmp_path / "t.wav", tmp_path / "out", backend="nope", progress=lambda f, m: None)


def test_resolve_device_returns_torch_device() -> None:
    assert resolve_device("cpu").type == "cpu"
    assert resolve_device("auto").type in ("cpu", "mps", "cuda")
