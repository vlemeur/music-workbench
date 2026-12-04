"""Download the benchmark eval data (manifest excerpts) into .cache/eval/.

HEAVY DOWNLOAD — run it yourself (never from an agent session, see AGENTS.md):

    # MoisesDB: either the tracks are already extracted (MOISESDB_PATH or
    # .cache/moisesdb, via scripts/fetch_moisesdb.py), or pass the signed link:
    uv run python scripts/download_eval_data.py --dataset moisesdb
    uv run python scripts/download_eval_data.py --dataset moisesdb --url "$MOISESDB_URL"

    # MAESTRO v3.0.0: only the ~10 manifest audio files are fetched from the
    # public 108 GB zip via HTTP range requests (zipwire), never the full zip:
    uv run python scripts/download_eval_data.py --dataset maestro

    uv run python scripts/download_eval_data.py            # both datasets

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
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from music_workbench import logger  # noqa: E402
from music_workbench.bench.manifest import Excerpt, load_manifest  # noqa: E402
from music_workbench.bench.registry import EVAL_DATA_DIR  # noqa: E402

MOISESDB_DEFAULT_ROOT = Path(".cache") / "moisesdb"
MAESTRO_ZIP_URL = (
    "https://storage.googleapis.com/magentadata/datasets/maestro/v3.0.0/maestro-v3.0.0.zip"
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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dataset", choices=("moisesdb", "maestro", "all"), default="all")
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

    logger.info("Done. Eval data under %s", args.eval_dir.resolve())


if __name__ == "__main__":
    main()
