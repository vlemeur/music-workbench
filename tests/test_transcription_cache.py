"""Tests for the transcription on-disk cache (outputs exist -> skip, like separation)."""

from __future__ import annotations

from pathlib import Path

from music_workbench.transcription.cache import load_cached, load_cached_any_params, save_cache
from music_workbench.transcription.models import Note, TranscriptionResult


def _result(midi_path: Path) -> TranscriptionResult:
    return TranscriptionResult(
        backend="muscriptor",
        source=Path("/tmp/song.wav"),
        notes=[Note(pitch=60, onset=0.0, offset=0.5, instrument="acoustic_piano")],
        midi_path=midi_path,
        model="MuScriptor/muscriptor-medium",
    )


def test_cache_roundtrip_and_conditioning_match(tmp_path: Path) -> None:
    midi = tmp_path / "song_muscriptor_medium.mid"
    midi.write_bytes(b"MThd fake")
    result = _result(midi)
    save_cache(result, ["acoustic_piano"])

    hit = load_cached(midi, result.source, "muscriptor", result.model, ["acoustic_piano"])
    assert hit is not None
    assert hit.notes == result.notes and hit.midi_path == midi

    # Different conditioning must NOT reuse the cache.
    miss = load_cached(midi, result.source, "muscriptor", result.model, ["drums"])
    assert miss is None

    # Missing sidecar must NOT reuse the cache.
    midi2 = tmp_path / "other_muscriptor_medium.mid"
    midi2.write_bytes(b"MThd fake")
    assert load_cached(midi2, result.source, "muscriptor", result.model, None) is None


def test_cache_miss_without_midi(tmp_path: Path) -> None:
    midi = tmp_path / "absent_muscriptor_small.mid"
    assert (
        load_cached(midi, Path("/tmp/x.wav"), "muscriptor", "MuScriptor/muscriptor-small", None)
        is None
    )


def test_cache_params_must_match(tmp_path: Path) -> None:
    # Detection thresholds (frame/onset) are part of the cache key: changing
    # them must re-run the transcription instead of reusing the old notes.
    midi = tmp_path / "song_basic_pitch_onnx.mid"
    midi.write_bytes(b"MThd fake")
    result = _result(midi)
    save_cache(result, None, {"frame_threshold": 0.2, "onset_threshold": 0.5})

    hit = load_cached(
        midi,
        result.source,
        "basic-pitch-onnx",
        result.model,
        None,
        {"frame_threshold": 0.2, "onset_threshold": 0.5},
    )
    assert hit is not None

    miss = load_cached(
        midi,
        result.source,
        "basic-pitch-onnx",
        result.model,
        None,
        {"frame_threshold": 0.3, "onset_threshold": 0.5},
    )
    assert miss is None

    # ...but the relaxed variant (UI picking up CLI/pipeline output) ignores params.
    relaxed = load_cached_any_params(midi, result.source, "basic-pitch-onnx", result.model, None)
    assert relaxed is not None and relaxed.notes == result.notes
