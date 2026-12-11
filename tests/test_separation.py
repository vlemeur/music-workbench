"""Tests for the automatic non-WAV to WAV conversion guard."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from music_workbench.separation.demucs import CONVERTED_DIR_NAME, ensure_wav
from music_workbench.separation.workspace import mix_all_except

SAMPLE_RATE = 44100


def _write_sine(path: Path, frequency_hz: float = 440.0, duration_s: float = 1.0) -> None:
    """Write a mono sine wave; the format is inferred from the extension."""
    samples = np.sin(
        2 * np.pi * frequency_hz * np.arange(int(SAMPLE_RATE * duration_s)) / SAMPLE_RATE
    ).astype("float32")
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(path, samples, SAMPLE_RATE)


def _write_constant(path: Path, value: float, n: int = 64) -> None:
    """Write a constant-valued float32 WAV (FLOAT subtype: no PCM16 quantization)."""
    sf.write(path, np.full(n, value, dtype="float32"), SAMPLE_RATE, subtype="FLOAT")


def test_ensure_wav_leaves_wav_untouched(tmp_path: Path) -> None:
    """A .wav input must be returned as-is, without any conversion."""
    wav_path = tmp_path / "track.wav"
    _write_sine(wav_path)

    result = ensure_wav(wav_path, output_dir=tmp_path / "outputs")

    assert result == wav_path
    assert not (tmp_path / "outputs" / CONVERTED_DIR_NAME).exists()


def test_ensure_wav_converts_mp3_to_wav(tmp_path: Path) -> None:
    """An .mp3 input must be decoded to a valid WAV inside output_dir/converted/."""
    mp3_path = tmp_path / "track.mp3"
    _write_sine(mp3_path)

    result = ensure_wav(mp3_path, output_dir=tmp_path / "outputs")

    assert result.suffix == ".wav"
    assert result == tmp_path / "outputs" / CONVERTED_DIR_NAME / "track.wav"
    assert result.exists()

    data, sample_rate = sf.read(result, dtype="float32")
    assert sample_rate == SAMPLE_RATE
    assert len(data) > 0
    # The converted clip must keep roughly the same duration (mp3 is lossy).
    assert len(data) == pytest.approx(SAMPLE_RATE, abs=SAMPLE_RATE // 10)


def test_ensure_wav_reuses_existing_conversion(tmp_path: Path) -> None:
    """An already-converted file must be reused, never re-encoded."""
    output_dir = tmp_path / "outputs"
    mp3_path = tmp_path / "track.mp3"
    _write_sine(mp3_path, duration_s=0.5)

    result = ensure_wav(mp3_path, output_dir=output_dir)
    # Tamper with the conversion: a re-encode would restore ~0.5 s of audio.
    result.unlink()
    sf.write(result, np.zeros(128, dtype="float32"), SAMPLE_RATE)

    reused = ensure_wav(mp3_path, output_dir=output_dir)

    assert reused == result
    data, _ = sf.read(reused, dtype="float32")
    assert len(data) == 128


def test_ensure_wav_rejects_undecodable_file(tmp_path: Path) -> None:
    """A file with a supported container but garbage content must raise."""
    bad_path = tmp_path / "broken.mp3"
    bad_path.write_bytes(b"this is not audio data")

    with pytest.raises((OSError, ValueError, RuntimeError)):
        ensure_wav(bad_path, output_dir=tmp_path / "outputs")


def test_mix_all_except_sums_remaining_stems(tmp_path: Path) -> None:
    """all_except_<stem>.wav must equal the sum of the other stems."""
    stems_dir = tmp_path / "stems"
    stems_dir.mkdir()
    _write_constant(stems_dir / "vocals.wav", 0.25)
    _write_constant(stems_dir / "drums.wav", -0.5)
    _write_constant(stems_dir / "bass.wav", 0.1)

    out = mix_all_except(stems_dir, ["vocals", "drums", "bass"], excluded="vocals")

    assert out == stems_dir / "all_except_vocals.wav"
    data, sample_rate = sf.read(out, dtype="float32")
    assert sample_rate == SAMPLE_RATE
    np.testing.assert_allclose(data, -0.4, atol=1e-6)


def test_mix_all_except_clips_and_is_idempotent(tmp_path: Path) -> None:
    """The sum is clipped to [-1, 1] and an existing mix is reused, not rewritten."""
    stems_dir = tmp_path / "stems"
    stems_dir.mkdir()
    _write_constant(stems_dir / "vocals.wav", 0.9, n=32)
    _write_constant(stems_dir / "other.wav", 0.9, n=32)

    out = mix_all_except(stems_dir, ["vocals", "other", "bass"], excluded="bass")
    assert out is not None
    data, _ = sf.read(out, dtype="float32")
    assert data.max() == pytest.approx(1.0)  # 0.9 + 0.9 = 1.8 clipped

    sf.write(out, np.zeros(8, dtype="float32"), SAMPLE_RATE)  # tamper
    again = mix_all_except(stems_dir, ["vocals", "other", "bass"], excluded="bass")
    assert again == out
    data2, _ = sf.read(again, dtype="float32")
    assert len(data2) == 8  # untouched: the existing file was reused


def test_mix_all_except_rejects_unknown_or_missing_stem(tmp_path: Path) -> None:
    """Unknown excluded stem, or no remaining stem on disk, returns None."""
    stems_dir = tmp_path / "stems"
    stems_dir.mkdir()
    _write_constant(stems_dir / "vocals.wav", 0.0, n=16)

    assert mix_all_except(stems_dir, ["vocals"], excluded="guitar") is None
    # Only the excluded stem exists on disk: nothing left to mix.
    assert mix_all_except(stems_dir, ["vocals"], excluded="vocals") is None
