"""Download the benchmark eval data (manifest excerpts) into .cache/eval/.

HEAVY DOWNLOAD — run it yourself (never from an agent session, see AGENTS.md):

    # MoisesDB: either the tracks are already extracted (MOISESDB_PATH or
    # .cache/moisesdb, via scripts/fetch_moisesdb.py), or pass the signed link:
    uv run python scripts/download_eval_data.py --dataset moisesdb
    uv run python scripts/download_eval_data.py --dataset moisesdb --url "$MOISESDB_URL"

    # MAESTRO v3.0.0: only the ~10 manifest audio files are fetched from the
    # public 108 GB zip via HTTP range requests (zipwire), never the full zip.
    # Add --with-midi to also fetch the ~10 manifest MIDI files (C2 GT) from
    # maestro-v3.0.0-midi.zip (~58 MB, range requests):
    uv run python scripts/download_eval_data.py --dataset maestro --with-midi

    # URMP (transcription GT): full download of the
    # YourMT3-prepared 16 kHz release (Zenodo record 10009959, CC BY 4.0,
    # md5-pinned) into .cache/urmp/, then extraction of the transcription manifest
    # pieces only:
    uv run python scripts/download_eval_data.py --dataset urmp

    uv run python scripts/download_eval_data.py            # all datasets

Excerpts (60 s, cut from the middle) land under .cache/eval/<dataset>/...,
git-ignored, each with a provenance.json (source id, sha256 of the source
audio, active-stem verification for MoisesDB) and a .sha256 sidecar.
Idempotent: an excerpt whose provenance matches is skipped, so rerunning
resumes instead of redownloading.

Licenses (both datasets are non-commercial; audio is NEVER committed — only
ids and hashes live in the versioned manifest):

- MoisesDB v0.1 (https://music.ai/research/): CC BY-NC-SA 4.0 — local
  evaluation use only. HF mirror: wearemusicai/moisesdb.
- MAESTRO v3.0.0 (https://magenta.tensorflow.org/datasets/maestro): CC BY-NC-SA
  4.0 — local evaluation use only. Audio zip on Google Cloud Storage.
- URMP (Li et al. 2018, https://labsites.rochester.edu/air/projects/URMP.html):
  the original page states no license; we use the YourMT3-prepared 16 kHz
  re-release on Zenodo (record 10.5281/zenodo.10009959, CC BY 4.0, md5-pinned)
  — local evaluation use only, audio never committed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import tarfile
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from music_workbench import logger  # noqa: E402
from music_workbench.bench.manifest import (  # noqa: E402
    TRANSCRIPTION_MANIFEST,
    Excerpt,
    load_manifest,
)
from music_workbench.bench.registry import EVAL_DATA_DIR  # noqa: E402

MOISESDB_DEFAULT_ROOT = Path(".cache") / "moisesdb"

# URMP (Li et al. 2018, IEEE TMM): the original page
# (https://labsites.rochester.edu/air/projects/URMP.html, 12.5 GB package)
# states NO license. We therefore use the YourMT3-prepared 16 kHz re-release
# on Zenodo — record 10.5281/zenodo.10009959, whose record license is CC BY 4.0
# (documented in the YourMT3/jit-mpe THIRD_PARTY.md files) — file
# urmp_yourmt3_16k.tar.gz, MD5 published by the YourMT3 authors.
# tar.gz is not range-readable, so this is a full (user-run) download into
# .cache/urmp/ with MD5 verification; only the manifest pieces are extracted.
URMP_ZENODO_URL = "https://zenodo.org/record/8021437/files/urmp_yourmt3_16k.tar.gz?download=1"
URMP_ZENODO_RECORD = "https://zenodo.org/records/10009959"
URMP_TAR_MD5 = "4f539c71678a77ba34f6dfca41072102"
URMP_LICENSE = (
    "CC BY 4.0 (Zenodo record 10.5281/zenodo.10009959, YourMT3-prepared 16 kHz "
    "re-release of URMP; the original URMP page states no license). Local eval "
    "use only; audio never committed."
)
URMP_DEFAULT_ROOT = Path(".cache") / "urmp"

# IDMT-SMT-CHORDS (Fraunhofer, Zenodo 7544213): 16 MIDI-synthesized WAVs,
# 7398 2-s chord segments, 576 non-guitar classes (maj/min/maj7/min7/7/min7b5/
# power x 12 roots x inversions) — RICH human-reference GT for the chord
# probe. License: CC BY-NC-ND 4.0 (evaluation purpose; local eval only, audio
# never committed). Caveat: audio is synthesized from MIDI (documented).
IDMT_CHORDS_ZENODO_URL = "https://zenodo.org/records/7544213/files/IDMT-SMT-CHORDS.zip?download=1"
IDMT_CHORDS_RECORD = "https://zenodo.org/records/7544213"
IDMT_CHORDS_LICENSE = (
    "CC BY-NC-ND 4.0 (Fraunhofer IDMT, evaluation purpose; local eval only, "
    "audio never committed). Audio is MIDI-synthesized — documented caveat."
)
IDMT_DEFAULT_ROOT = Path(".cache") / "idmt"
MAESTRO_ZIP_URL = (
    "https://storage.googleapis.com/magentadata/datasets/maestro/v3.0.0/maestro-v3.0.0.zip"
)
MAESTRO_MIDI_ZIP_URL = (
    "https://storage.googleapis.com/magentadata/datasets/maestro/v3.0.0/maestro-v3.0.0-midi.zip"
)
MAESTRO_META_URL = (
    "https://storage.googleapis.com/magentadata/datasets/maestro/v3.0.0/maestro-v3.0.0.json"
)
# sha256 of maestro-v3.0.0.json as served on 2026-12-03 (369237 bytes).
MAESTRO_META_SHA256 = "f587488423d7c0abd0858ac6f1a2a0ea0482e85519eee774a90eb3feb6bd1e04"

# MoisesDB density criterion (mirrors manifests/separation_v1.json):
# a stem is active on the excerpt window if its RMS >= -60 dBFS.
ACTIVE_STEM_RMS_DBFS = -60.0
MIN_ACTIVE_STEMS = 5
MOISESDB_NAMED_STEMS = ("vocals", "drums", "bass", "guitar", "piano", "percussion")


def sha256_of_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(
            lambda: handle.read(1 << 22),
            b"",
        ):
            digest.update(chunk)
    return digest.hexdigest()


def _download(url: str, dest: Path, expected_sha256: str | None = None) -> Path:
    """Idempotent download with sha256 verification + sidecar."""
    import urllib.request

    if dest.exists() and (expected_sha256 is None or sha256_of_file(dest) == expected_sha256):
        logger.info("already present (sha256 ok): %s", dest)
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    logger.info("downloading %s -> %s", url, dest)
    urllib.request.urlretrieve(url, dest)  # noqa: S310 — fixed public URLs only
    actual = sha256_of_file(dest)
    if expected_sha256 is not None and actual != expected_sha256:
        dest.unlink()
        raise RuntimeError(f"sha256 mismatch for {dest.name}: {actual} != {expected_sha256}")
    sidecar = dest.with_suffix(dest.suffix + ".sha256")
    sidecar.write_text(f"{actual}  {dest.name}\n", encoding="utf-8")
    return dest


def _cut_window(data: np.ndarray, sr: int, seconds: float) -> tuple[np.ndarray, float]:
    duration = data.shape[0] / sr
    start = max(0.0, (duration - seconds) / 2.0)
    i0, i1 = int(start * sr), int((start + seconds) * sr)
    return data[i0:i1], start


def _rms_dbfs(data: np.ndarray) -> float:
    rms = float(np.sqrt(np.mean(np.square(data, dtype=np.float64)))) if data.size else 0.0
    return 20.0 * math.log10(rms) if rms > 0 else -math.inf


def _write_provenance(directory: Path, meta: dict[str, object]) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    meta = {**meta, "generated_at": datetime.now(UTC).isoformat(timespec="seconds")}
    (directory / "provenance.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")


def _excerpt_done(directory: Path) -> bool:
    prov = directory / "provenance.json"
    return prov.exists() and (directory / "mixture.wav").exists()


# ---------------------------------------------------------------------------
# MoisesDB
# ---------------------------------------------------------------------------


def _moisesdb_track_dir(moisesdb_root: Path, track_id: str) -> Path:
    return moisesdb_root / "moisesdb_v0.1" / track_id


def _ensure_moisesdb_track_remote(url: str, track_id: str, dest: Path) -> None:
    """Extract one track from the signed remote zip via HTTP range requests."""
    from zipwire import SyncRemoteZip

    from fetch_moisesdb import (  # noqa: PLC0415 — scripts/ is not a package
        GetOnlyHeadReader,
        extract_track,
        group_tracks,
        write_mixture,
        zip_root_prefix,
    )

    with SyncRemoteZip(GetOnlyHeadReader(url)) as rz:
        tracks = group_tracks(rz)
        if track_id not in tracks:
            raise RuntimeError(
                f"track {track_id} not in the archive (see --list in fetch_moisesdb.py)"
            )
        extract_track(rz, track_id, tracks[track_id], dest, mix=False, prefix=zip_root_prefix(rz))
    track_dir = _moisesdb_track_dir(dest, track_id)
    if not (track_dir / "mixture.wav").exists():
        write_mixture(track_dir)


def ensure_moisesdb_excerpt(
    excerpt: Excerpt, moisesdb_root: Path, eval_dir: Path, seconds: float
) -> Path:
    """Cut one 60 s MoisesDB excerpt (mixture + named stems) into eval_dir."""
    out_dir = eval_dir / "moisesdb" / excerpt.source_id
    if _excerpt_done(out_dir):
        logger.info("excerpt already present: %s", out_dir)
        return out_dir
    track_dir = _moisesdb_track_dir(moisesdb_root, excerpt.source_id)
    if not (track_dir / "mixture.wav").exists():
        raise FileNotFoundError(
            f"MoisesDB track {excerpt.source_id} not extracted under {moisesdb_root}. "
            "Run scripts/fetch_moisesdb.py --track <uuid> --mix, or pass --url to this script."
        )
    mixture, sr = sf.read(str(track_dir / "mixture.wav"), dtype="float32", always_2d=True)
    win, start_s = _cut_window(mixture, sr, seconds)
    # All stems MUST be cut with the SAME window as the mixture: stem files
    # can differ in length from the mix, and a per-stem center would misalign
    # the references by ~0.1 s and collapse the SDR.
    i0, i1 = int(start_s * sr), int((start_s + seconds) * sr)
    out_dir.mkdir(parents=True, exist_ok=True)
    sf.write(str(out_dir / "mixture.wav"), win, sr)
    active: list[str] = []
    for stem in MOISESDB_NAMED_STEMS:
        stem_dir = track_dir / stem
        if not stem_dir.exists():
            continue
        total: np.ndarray | None = None
        for wav in sorted(stem_dir.glob("*.wav")):
            data, _ = sf.read(str(wav), dtype="float32", always_2d=True)
            if total is None:
                total = data
            else:
                # stem subfiles can differ in length: align on the shortest
                n = min(total.shape[0], data.shape[0])
                total = total[:n] + data[:n]
        if total is None:
            continue
        seg = total[i0 : min(i1, total.shape[0])]
        sf.write(str(out_dir / f"{stem}.wav"), seg, sr)
        if _rms_dbfs(seg) >= ACTIVE_STEM_RMS_DBFS:
            active.append(stem)
    _write_provenance(
        out_dir,
        {
            "dataset": "moisesdb",
            "license": "CC BY-NC-SA 4.0 (local eval only, audio never committed)",
            "source_id": excerpt.source_id,
            "source_mixture_sha256": sha256_of_file(track_dir / "mixture.wav"),
            "sample_rate": sr,
            "start_s": start_s,
            "seconds": seconds,
            "active_stems": active,
            "active_stems_ok": len(active) >= MIN_ACTIVE_STEMS,
        },
    )
    if len(active) < MIN_ACTIVE_STEMS:
        logger.warning(
            "track %s has only %d active stems (< %d): %s",
            excerpt.source_id,
            len(active),
            MIN_ACTIVE_STEMS,
            active,
        )
    logger.info("excerpt written: %s (%d active stems)", out_dir, len(active))
    return out_dir


# ---------------------------------------------------------------------------
# MAESTRO
# ---------------------------------------------------------------------------


def ensure_maestro_excerpt(excerpt: Excerpt, eval_dir: Path, zip_url: str, seconds: float) -> Path:
    """Fetch one MAESTRO audio file (range read from the public zip) + cut the excerpt."""
    audio_rel = excerpt.source_id
    audio_path = eval_dir / "maestro" / "audio" / audio_rel
    out_dir = eval_dir / "maestro" / "excerpts" / audio_rel
    if _excerpt_done(out_dir):
        logger.info("excerpt already present: %s", out_dir)
        return out_dir
    if not audio_path.exists():
        from zipwire import SyncRemoteZip
        from zipwire.backends import Urllib3Reader

        with SyncRemoteZip(Urllib3Reader(zip_url)) as rz:
            names = {i.filename: i for i in rz.infolist() if not i.is_dir()}
            match = next((n for n in names if n.endswith(audio_rel)), None)
            if match is None:
                raise RuntimeError(f"{audio_rel} not found in {zip_url}")
            audio_path.parent.mkdir(parents=True, exist_ok=True)
            size_mb = names[match].file_size / 1e6
            logger.info("extracting %s (%.1f MB) from remote zip", match, size_mb)
            with audio_path.open("wb") as handle:
                rz.read_into(match, handle)
        audio_path.with_suffix(".wav.sha256").write_text(
            f"{sha256_of_file(audio_path)}  {audio_path.name}\n", encoding="utf-8"
        )
    data, sr = sf.read(str(audio_path), dtype="float32", always_2d=True)
    win, start_s = _cut_window(data, sr, seconds)
    out_dir.mkdir(parents=True, exist_ok=True)
    sf.write(str(out_dir / "mixture.wav"), win, sr)
    _write_provenance(
        out_dir,
        {
            "dataset": "maestro",
            "license": "CC BY-NC-SA 4.0 (local eval only, audio never committed)",
            "source_id": audio_rel,
            "source_audio_sha256": sha256_of_file(audio_path),
            "sample_rate": sr,
            "start_s": start_s,
            "seconds": seconds,
            **excerpt.meta,
        },
    )
    logger.info("excerpt written: %s", out_dir)
    return out_dir


def ensure_maestro_midi(excerpt: Excerpt, eval_dir: Path, midi_zip_url: str) -> Path:
    """Fetch one MAESTRO MIDI file (range read from the public midi zip) into
    .cache/eval/maestro/midi/<year>/<name>.midi. Idempotent (sha256 sidecar).

    The real name inside the zip comes from the official metadata
    (audio_filename -> midi_filename); MIDI files use .midi, not .mid.
    """
    from music_workbench.bench.gt import maestro_midi_relpath

    midi_rel = maestro_midi_relpath(excerpt, eval_dir)
    midi_path = eval_dir / "maestro" / "midi" / midi_rel
    if midi_path.exists():
        logger.info("midi already present: %s", midi_path)
        return midi_path
    from zipwire import SyncRemoteZip
    from zipwire.backends import Urllib3Reader

    with SyncRemoteZip(Urllib3Reader(midi_zip_url)) as rz:
        names = {i.filename: i for i in rz.infolist() if not i.is_dir()}
        match = next((n for n in names if n.endswith(midi_rel)), None)
        if match is None:
            raise RuntimeError(f"{midi_rel} not found in {midi_zip_url}")
        midi_path.parent.mkdir(parents=True, exist_ok=True)
        size_mb = names[match].file_size / 1e6
        logger.info("extracting %s (%.2f MB) from remote midi zip", match, size_mb)
        with midi_path.open("wb") as handle:
            rz.read_into(match, handle)
    (midi_path.parent / (midi_path.name + ".sha256")).write_text(
        f"{sha256_of_file(midi_path)}  {midi_path.name}\n", encoding="utf-8"
    )
    logger.info("midi written: %s", midi_path)
    return midi_path


# ---------------------------------------------------------------------------
# URMP
# ---------------------------------------------------------------------------


def _md5_of_file(path: Path) -> str:
    digest = hashlib.md5()  # noqa: S324 — the published checksum is an MD5
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 22), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _ensure_urmp_archive(urmp_root: Path, url: str) -> Path:
    """Full download of the URMP tar.gz with MD5 verification (idempotent)."""
    import urllib.request

    dest = urmp_root / "urmp_yourmt3_16k.tar.gz"
    if dest.exists() and _md5_of_file(dest) == URMP_TAR_MD5:
        logger.info("URMP archive already present (md5 ok): %s", dest)
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    logger.info("downloading URMP 16 kHz release (CC BY 4.0 record) -> %s", dest)
    logger.info("source: %s (record %s)", url, URMP_ZENODO_RECORD)
    urllib.request.urlretrieve(url, dest)  # noqa: S310 — fixed public URL only
    actual = _md5_of_file(dest)
    if actual != URMP_TAR_MD5:
        dest.unlink()
        raise RuntimeError(f"md5 mismatch for {dest.name}: {actual} != {URMP_TAR_MD5}")
    dest.with_suffix(".tar.gz.md5").write_text(f"{actual}  {dest.name}\n", encoding="utf-8")
    return dest


def _hz_from_midi_pitch(pitch: int) -> float:
    return 440.0 * 2.0 ** ((pitch - 69) / 12.0)


def _tar_read(tar: tarfile.TarFile, member: tarfile.TarInfo) -> bytes:
    """extractfile() returns Optional[IO]; fail loudly on a corrupt member."""
    handle = tar.extractfile(member)
    if handle is None:
        raise RuntimeError(f"cannot read tar member {member.name}")
    return handle.read()


def _urmp_notes_txt_from_midi(midi_path: Path, track: int, instr: str, piece: str) -> str:
    """Synthesize a Notes_n_instr_piece.txt (onset s / pitch Hz / duration s)
    from a per-track MIDI file (YourMT3 prepared layout has no .txt notes)."""
    import pretty_midi

    pm = pretty_midi.PrettyMIDI(str(midi_path))
    lines = []
    for instrument in pm.instruments:
        for n in instrument.notes:
            hz = _hz_from_midi_pitch(int(n.pitch))
            lines.append(f"{n.start:.6f}\t{hz:.6f}\t{n.end - n.start:.6f}")
    return "\n".join(lines) + "\n"


def ensure_urmp_excerpt(excerpt: Excerpt, archive: Path, eval_dir: Path, seconds: float) -> Path:
    """Extract one URMP piece (mix + oracle stems + per-track note GT) into
    .cache/eval/urmp/<piece>/.

    Handles both layouts: the original URMP package (AuMix_*.wav / AuSep_*.wav /
    Notes_*.txt inside the NN_Piece_instrs folder) and the YourMT3 prepared
    16 kHz release (per-piece folder with wav + mid). Canonical output:
    mixture.wav + stem_<n>_<instr>.wav (both cut with the SAME window, so the
    oracle stem is time-aligned with the mix by construction) +
    Notes_<n>_<instr>_<piece>.txt (full piece; the window shift is applied at
    GT load time from provenance.json) + provenance.json.
    """
    import io
    import re

    piece = excerpt.source_id
    out_dir = eval_dir / "urmp" / piece
    if _excerpt_done(out_dir) and list(out_dir.glob("stem_*.wav")):
        logger.info("urmp excerpt already present: %s", out_dir)
        return out_dir
    with tarfile.open(archive, "r:gz") as tar:
        members = {m.name: m for m in tar.getmembers() if m.isfile()}
        piece_members = {
            n: m for n, m in members.items() if f"/{piece}/" in f"/{n}" or n.startswith(piece)
        }
        if not piece_members:
            raise RuntimeError(f"piece {piece} not found in {archive.name}")
        names = list(piece_members)
        # mixture: original AuMix_*.wav, else a *mix*.wav, else the longest wav
        mix_name = next((n for n in names if "AuMix_" in n and n.endswith(".wav")), None)
        if mix_name is None:
            mix_name = next((n for n in names if "mix" in n.lower() and n.endswith(".wav")), None)
        if mix_name is None:
            wavs = [n for n in names if n.endswith(".wav")]
            mix_name = max(wavs, key=lambda n: piece_members[n].size) if wavs else None
        if mix_name is None:
            raise RuntimeError(f"no mixture wav found for {piece}")
        mix_bytes = _tar_read(tar, piece_members[mix_name])
        mix, sr = sf.read(io.BytesIO(mix_bytes), dtype="float32", always_2d=True)
        win, start_s = _cut_window(mix, sr, seconds)
        actual_seconds = win.shape[0] / sr
        # SAME sample window for every oracle stem: stems can differ in length
        # from the mix, so a per-stem center cut would misalign them.
        i0, i1 = int(start_s * sr), int((start_s + seconds) * sr)
        out_dir.mkdir(parents=True, exist_ok=True)
        sf.write(str(out_dir / "mixture.wav"), win, sr)

        # oracle stems: original AuSep_n_instr_*.wav; else per-track wavs
        # (excluding the mix) paired by order with the note/midi tracks.
        ausep = sorted(n for n in names if "AuSep_" in n and n.endswith(".wav"))
        tracks: list[tuple[int, str]] = []  # (track n, instrument abbrev)
        if ausep:
            for n in ausep:
                m = re.search(r"AuSep_(\d+)_([a-z]+)_", n)
                if not m:
                    raise RuntimeError(f"cannot parse track/instrument from {n}")
                tracks.append((int(m.group(1)), m.group(2)))
        else:
            track_wavs = sorted(n for n in names if n.endswith(".wav") and n != mix_name)
            for idx, _n in enumerate(track_wavs, start=1):
                tracks.append((idx, "unk"))
        for n_track, instr in tracks:
            if ausep:
                stem_name = next(n for n in ausep if f"AuSep_{n_track}_" in n)
            else:
                track_wavs = sorted(n for n in names if n.endswith(".wav") and n != mix_name)
                stem_name = track_wavs[n_track - 1]
            stem_bytes = _tar_read(tar, piece_members[stem_name])
            stem, stem_sr = sf.read(io.BytesIO(stem_bytes), dtype="float32", always_2d=True)
            if stem_sr != sr:
                raise RuntimeError(f"{piece}: stem sr {stem_sr} != mix sr {sr}; resample first")
            seg = stem[i0 : min(i1, stem.shape[0])]
            sf.write(str(out_dir / f"stem_{n_track}_{instr}.wav"), seg, sr)

        # note GT: original Notes_*.txt copied, else per-track .mid -> Notes txt
        notes_members = sorted(n for n in names if n.endswith(".txt") and "Notes_" in n)
        for idx, n in enumerate(notes_members, start=1):
            m = re.search(r"Notes_(\d+)_([a-z]+)_", n)
            instr = m.group(2) if m else "unk"
            (out_dir / f"Notes_{idx}_{instr}_{piece}.txt").write_bytes(
                _tar_read(tar, piece_members[n])
            )
        if not notes_members:
            for idx, n in enumerate(sorted(n for n in names if n.endswith(".mid")), start=1):
                instr = n.split("_")[-1].split(".")[0]
                midi_bytes = _tar_read(tar, piece_members[n])
                tmp_mid = out_dir / f"_tmp_{idx}.mid"
                tmp_mid.write_bytes(midi_bytes)
                (out_dir / f"Notes_{idx}_{instr}_{piece}.txt").write_text(
                    _urmp_notes_txt_from_midi(tmp_mid, idx, instr, piece), encoding="utf-8"
                )
                tmp_mid.unlink()
        if not list(out_dir.glob("Notes_*.txt")):
            raise RuntimeError(f"no note GT (Notes txt or mid) found for {piece}")
        _write_provenance(
            out_dir,
            {
                "dataset": "urmp",
                "license": URMP_LICENSE,
                "source_id": piece,
                "source_archive": archive.name,
                "source_archive_md5": URMP_TAR_MD5,
                "source_record": URMP_ZENODO_RECORD,
                "sample_rate": sr,
                "start_s": start_s,
                "seconds": actual_seconds,
                "tracks": [{"n": n, "instrument": i} for n, i in tracks],
                **excerpt.meta,
            },
        )
    logger.info("urmp excerpt written: %s (%d oracle stems)", out_dir, len(tracks))
    return out_dir


def _ensure_idmt_chords(root: Path, url: str) -> Path:
    """Full download of the IDMT-SMT-CHORDS zip (idempotent)."""
    import urllib.request

    dest = root / "IDMT-SMT-CHORDS.zip"
    if dest.exists():
        logger.info("IDMT archive already present: %s", dest)
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    logger.info("downloading IDMT-SMT-CHORDS (CC BY-NC-ND 4.0, %s) -> %s", url, dest)
    urllib.request.urlretrieve(url, dest)  # noqa: S310 — fixed public URL only
    return dest


def ensure_idmt_chords(archive: Path, eval_dir: Path) -> Path:
    """Extract the IDMT wavs + annotation .lab files into .cache/eval/idmt_chords/.

    Layout of the official zip: ``IDMT-SMT-CHORDS/{guitar,non_guitar}/*.wav``
    plus one annotation lab per category (``*_annotation.lab``, tab-separated
    ``start\\tend\\tlabel``). The category subdirectory is preserved: every wav
    of a category shares that category's lab (each non_guitar wav is 1152 s =
    the 576 x 2 s segments of ``non_guitar_annotation.lab``).
    """
    import shutil
    import zipfile

    out_dir = eval_dir / "idmt_chords"
    if out_dir.exists():
        # legacy flat layout (CSV-era extractor) -> start over with the structure
        if list(out_dir.glob("*.wav")) and not any(p.is_dir() for p in out_dir.iterdir()):
            shutil.rmtree(out_dir)
        elif list(out_dir.rglob("*.wav")) and list(out_dir.rglob("*.lab")):
            logger.info("idmt chords already present: %s", out_dir)
            return out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as zf:
        for member in zf.namelist():
            if member.endswith("/"):
                continue
            rel = Path(member)
            if rel.parts and rel.parts[0] == "IDMT-SMT-CHORDS":
                rel = Path(*rel.parts[1:])
            if rel.suffix.lower() not in (".wav", ".lab"):
                continue
            dest = out_dir / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(zf.read(member))
    n_wav, n_lab = len(list(out_dir.rglob("*.wav"))), len(list(out_dir.rglob("*.lab")))
    if not n_wav or not n_lab:
        raise RuntimeError(
            f"extraction incomplete under {out_dir}: {n_wav} wav, {n_lab} lab "
            f"— inspect {archive.name} layout"
        )
    logger.info("idmt chords extracted: %d wav, %d lab -> %s", n_wav, n_lab, out_dir)
    return out_dir


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--dataset",
        choices=("moisesdb", "maestro", "urmp", "idmt-chords", "all"),
        default="all",
    )
    parser.add_argument(
        "--with-midi",
        action="store_true",
        help="also fetch the MAESTRO MIDI files of the manifest excerpts "
        "(needed by the C2 transcription/chords GT; from maestro-v3.0.0-midi.zip)",
    )
    parser.add_argument(
        "--url",
        default=os.environ.get("MOISESDB_URL"),
        help="signed MoisesDB archive link (or MOISESDB_URL); only needed if tracks "
        "are not already extracted under --moisesdb-path",
    )
    parser.add_argument(
        "--moisesdb-path",
        type=Path,
        default=Path(os.environ.get("MOISESDB_PATH", str(MOISESDB_DEFAULT_ROOT))),
        help="root of the extracted MoisesDB (default: MOISESDB_PATH or .cache/moisesdb)",
    )
    parser.add_argument("--maestro-zip-url", default=MAESTRO_ZIP_URL)
    parser.add_argument("--maestro-midi-zip-url", default=MAESTRO_MIDI_ZIP_URL)
    parser.add_argument("--urmp-url", default=URMP_ZENODO_URL)
    parser.add_argument("--urmp-root", type=Path, default=URMP_DEFAULT_ROOT)
    parser.add_argument("--idmt-url", default=IDMT_CHORDS_ZENODO_URL)
    parser.add_argument("--idmt-root", type=Path, default=IDMT_DEFAULT_ROOT)
    parser.add_argument("--eval-dir", type=Path, default=EVAL_DATA_DIR)
    parser.add_argument("--seconds", type=float, default=60.0, help="excerpt length (default 60 s)")
    args = parser.parse_args()

    manifest = load_manifest()
    if args.dataset in ("moisesdb", "all"):
        wanted = manifest.by_dataset("moisesdb")
        missing = [
            e.source_id
            for e in wanted
            if not _moisesdb_track_dir(args.moisesdb_path, e.source_id).exists()
        ]
        if missing and not args.url:
            track_list = " ".join(missing)
            raise SystemExit(
                f"{len(missing)}/{len(wanted)} MoisesDB tracks missing under {args.moisesdb_path} "
                "and no --url/MOISESDB_URL given. Either extract them first (one per line):\n"
                f"  for t in {track_list}; do uv run python scripts/fetch_moisesdb.py "
                "--track $t --mix; done\n"
                "or let this script fetch them from the signed archive itself:\n"
                '  uv run python scripts/download_eval_data.py --url "$MOISESDB_URL"\n'
                f"missing ids: {track_list}"
            )
        for excerpt in wanted:
            track_dir = _moisesdb_track_dir(args.moisesdb_path, excerpt.source_id)
            if not track_dir.exists():
                _ensure_moisesdb_track_remote(args.url, excerpt.source_id, args.moisesdb_path)
            elif not (track_dir / "mixture.wav").exists():
                # Track extracted without --mix: sum its sources into mixture.wav.
                from fetch_moisesdb import write_mixture  # noqa: PLC0415

                if write_mixture(track_dir) is None:
                    raise SystemExit(f"No audio files under {track_dir}; re-extract with --mix")
            ensure_moisesdb_excerpt(excerpt, args.moisesdb_path, args.eval_dir, args.seconds)

    if args.dataset in ("maestro", "all"):
        meta_dir = args.eval_dir / "maestro"
        meta_path = _download(
            MAESTRO_META_URL, meta_dir / "maestro-v3.0.0.json", MAESTRO_META_SHA256
        )
        logger.info("MAESTRO metadata: %s", meta_path)
        for excerpt in manifest.by_dataset("maestro"):
            ensure_maestro_excerpt(excerpt, args.eval_dir, args.maestro_zip_url, args.seconds)
        if args.with_midi:
            for excerpt in manifest.by_dataset("maestro"):
                ensure_maestro_midi(excerpt, args.eval_dir, args.maestro_midi_zip_url)

    if args.dataset in ("idmt-chords", "all"):
        archive = _ensure_idmt_chords(args.idmt_root, args.idmt_url)
        ensure_idmt_chords(archive, args.eval_dir)

    if args.dataset in ("urmp", "all"):
        manifest = load_manifest(TRANSCRIPTION_MANIFEST)
        archive = _ensure_urmp_archive(args.urmp_root, args.urmp_url)
        for excerpt in manifest.by_dataset("urmp"):
            ensure_urmp_excerpt(excerpt, archive, args.eval_dir, args.seconds)

    logger.info("Done. Eval data under %s", args.eval_dir.resolve())


if __name__ == "__main__":
    main()
