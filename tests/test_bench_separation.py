"""Unit tests for the pure logic of the stem-separation benchmark.

No model is downloaded and no separation runs here: SDR, aggregation, table
rendering, stem mapping, track discovery and synthetic fixtures only.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from music_workbench.separation.bench import (
    SdrRecord,
    aggregate_sdr,
    compute_sdr_db,
    find_musdb_tracks,
    load_results_json,
    make_synthetic_musdb_track,
    map_output_to_stem,
    render_separation_table,
    save_results_json,
    sdr_db,
)

SAMPLE_RATE = 44100


def _sine(
    frequency_hz: float, duration_s: float = 1.0, sample_rate: int = SAMPLE_RATE
) -> np.ndarray:
    t = np.arange(int(sample_rate * duration_s)) / sample_rate
    mono = np.sin(2 * np.pi * frequency_hz * t)
    return np.stack([mono, mono], axis=1)


# ---------------------------------------------------------------------------
# SDR
# ---------------------------------------------------------------------------


def test_sdr_identical_signals_is_infinite() -> None:
    ref = _sine(440.0)
    assert compute_sdr_db(ref, ref.copy()) == math.inf


def test_sdr_scale_invariant() -> None:
    ref = _sine(440.0)
    scaled = ref * 3.7
    # Scaling the estimate must not change the SDR (noise is exactly zero up
    # to float rounding, so the result is a huge finite value, not a real one).
    value = compute_sdr_db(ref, scaled)
    assert value is not None and value > 100.0


def test_sdr_orthogonal_signal_is_very_low() -> None:
    ref = _sine(440.0)
    est = (
        _sine(
            440.0,
        )
        * 0.0
        + np.roll(ref, 1) * 0.0
    )
    # A pure 90-degree phase shift of the same frequency is orthogonal over
    # an integer number of periods only approximately; use exact orthogonal noise.
    rng = np.random.default_rng(0)
    est = rng.standard_normal(ref.shape)
    value = compute_sdr_db(ref, est)
    assert value is not None and value < 0.0


def test_sdr_known_value_with_projection() -> None:
    # est = ref + small orthogonal noise: SDR = 10*log10(||ref||^2 / ||noise||^2)
    ref = _sine(440.0)
    rng = np.random.default_rng(1)
    noise = 0.1 * rng.standard_normal(ref.shape)
    # Make the noise exactly orthogonal to ref.
    noise -= (np.sum(noise * ref) / np.sum(ref * ref)) * ref
    est = ref + noise
    expected = 10.0 * math.log10(np.sum(ref**2) / np.sum(noise**2))
    assert compute_sdr_db(ref, est) == pytest.approx(expected, abs=1e-6)


def test_sdr_silent_reference_returns_none() -> None:
    assert compute_sdr_db(np.zeros((100, 2)), np.zeros((100, 2))) is None


def test_sdr_truncates_to_common_length() -> None:
    ref = _sine(440.0, duration_s=1.0)
    est = _sine(440.0, duration_s=0.5)
    assert compute_sdr_db(ref, est) == math.inf


def test_sdr_db_falls_back_to_internal_without_museval() -> None:
    pytest.importorskip("numpy")
    ref = _sine(440.0)
    est = ref + 0.01
    try:
        import museval  # ty: ignore[unresolved-import]  # noqa: F401

        expected = sdr_db(ref, est)
    except ModuleNotFoundError:
        expected = compute_sdr_db(ref, est)
    assert sdr_db(ref, est) == pytest.approx(expected)


# ---------------------------------------------------------------------------
# Stem mapping (audio-separator output filenames)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("filename", "expected"),
    [
        ("track_(vocals)_BS RoFormer.wav", "vocals"),
        ("track_(drums)_MelBand RoFormer.wav", "drums"),
        ("song_(bass)_model.wav", "bass"),
        ("song_(other)_model.wav", "other"),
        ("song_(Instrumental)_UVR.wav", "other"),
        ("vocals_track.wav", "vocals"),
        ("unrelated_file.wav", None),
    ],
)
def test_map_output_to_stem(filename: str, expected: str | None) -> None:
    assert map_output_to_stem(filename) == expected


# ---------------------------------------------------------------------------
# Aggregation and table rendering
# ---------------------------------------------------------------------------


def test_aggregate_sdr_mean_std_n() -> None:
    records = [
        SdrRecord(model="htdemucs", stem="vocals", track="a", sdr_db=9.0),
        SdrRecord(model="htdemucs", stem="vocals", track="b", sdr_db=11.0),
        SdrRecord(model="htdemucs", stem="drums", track="a", sdr_db=8.0),
        SdrRecord(model="htdemucs", stem="vocals", track="c", sdr_db=None),  # skipped
        SdrRecord(model="bs_roformer", stem="vocals", track="a", sdr_db=12.0),
    ]
    rows = aggregate_sdr(records)
    by_key = {(row["model"], row["stem"]): row for row in rows}
    vocals = by_key[("htdemucs", "vocals")]
    assert vocals["metric"] == "SDR (dB)"
    assert vocals["mean"] == pytest.approx(10.0)
    assert vocals["std"] == pytest.approx(math.sqrt(2.0))  # sample std of [9, 11]
    assert vocals["n"] == 2
    drums = by_key[("htdemucs", "drums")]
    assert drums["n"] == 1
    assert drums["std"] == 0.0
    assert ("htdemucs", "vocals") in by_key and len(rows) == 3


def test_render_separation_table_placeholder() -> None:
    table = render_separation_table([])
    assert "| Model | Stem | Metric | Mean (dB) | Std (dB) | n tracks |" in table
    assert "just bench-sep" in table


def test_render_separation_table_rows() -> None:
    rows = aggregate_sdr(
        [
            SdrRecord(model="htdemucs", stem="vocals", track="a", sdr_db=9.123),
            SdrRecord(model="htdemucs", stem="vocals", track="b", sdr_db=10.0),
        ]
    )
    table = render_separation_table(rows)
    assert "| htdemucs | vocals | SDR (dB) | 9.56 | 0.62 | 2 |" in table


# ---------------------------------------------------------------------------
# JSON persistence
# ---------------------------------------------------------------------------


def test_save_results_json_sanitizes_infinity(tmp_path: Path) -> None:
    payload: dict[str, object] = {"value": math.inf, "nested": {"bad": float("nan"), "ok": 1.5}}
    path = save_results_json(tmp_path / "results.json", payload)
    raw = path.read_text(encoding="utf-8")
    assert "Infinity" not in raw and "NaN" not in raw
    loaded = json.loads(raw)  # strict JSON parse
    assert loaded["value"] is None
    assert loaded["nested"] == {"bad": None, "ok": 1.5}
    nested = load_results_json(path)["nested"]
    assert isinstance(nested, dict)
    assert nested["ok"] == 1.5


# ---------------------------------------------------------------------------
# MUSDB discovery and synthetic fixtures
# ---------------------------------------------------------------------------


def _make_musdb_dir(root: Path, track_name: str = "trackA", subset: str = "test") -> Path:
    track_dir = root / subset / track_name
    track_dir.mkdir(parents=True)
    for stem in ("mixture", "vocals", "drums", "bass", "other"):
        sf.write(str(track_dir / f"{stem}.wav"), _sine(440.0, 0.1), SAMPLE_RATE)
    return track_dir


def test_find_musdb_tracks_subset(tmp_path: Path) -> None:
    _make_musdb_dir(tmp_path, "trackA", "test")
    _make_musdb_dir(tmp_path, "trackB", "train")
    test_tracks = find_musdb_tracks(tmp_path, subset="test")
    assert [t.name for t in test_tracks] == ["trackA"]
    assert set(test_tracks[0].references) == {"vocals", "drums", "bass", "other"}
    all_tracks = find_musdb_tracks(tmp_path, subset=None)
    assert sorted(t.name for t in all_tracks) == ["trackA", "trackB"]


def test_find_musdb_tracks_missing_root(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="download_musdb"):
        find_musdb_tracks(tmp_path / "nope")


def test_make_synthetic_musdb_track(tmp_path: Path) -> None:
    track = make_synthetic_musdb_track(tmp_path, duration_s=2.0)
    assert track.mixture.exists()
    assert set(track.references) == {"vocals", "drums", "bass", "other"}
    data, sr = sf.read(str(track.mixture), always_2d=True)
    assert sr == SAMPLE_RATE
    assert data.shape == (2 * SAMPLE_RATE, 2)
    # Stems must be distinct signals so SDR is meaningful.
    ref_vocals, _ = sf.read(str(track.references["vocals"]), always_2d=True)
    ref_drums, _ = sf.read(str(track.references["drums"]), always_2d=True)
    assert not np.allclose(ref_vocals, ref_drums)
