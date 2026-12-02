"""Fetch tracks from the MoisesDB archive without downloading the whole zip.

The HuggingFace repo wearemusicai/moisesdb ships only the loader code; the audio
archive (moisesdb.zip, ~82 GiB) is delivered by email after requesting access at
https://music.ai/research/. The signed Cloudflare R2 link is GET-only and expires
after 7 days: pass it via --url or the MOISESDB_URL env var, and never commit it.

The archive is read remotely with HTTP range requests (zipwire, ZIP64-safe), so
only the requested tracks' bytes are transferred (~0.6 GiB per track on average)
instead of the full 82 GiB.

Usage:

    uv run python scripts/fetch_moisesdb.py --list 10
    uv run python scripts/fetch_moisesdb.py --track <uuid> --mix
    uv run python scripts/fetch_moisesdb.py --genre rock --count 10 --mix
    uv run python scripts/fetch_moisesdb.py --per-genre 10 --mix
    uv run python scripts/fetch_moisesdb.py     # extracts the first track

--per-genre 10 over ~12 genres means ~120 tracks (~75 GiB uncompressed): the
script logs the pre-flight total, check free disk space first.

Batch extraction with --skip/--limit (e.g. to keep local disk usage low while
uploading to cloud storage between batches):

    uv run python scripts/fetch_moisesdb.py --per-genre 240 \
        --skip 0 --limit 10 --mix --dest /tmp/moisesdb-staging

Resumable cloud upload with --sync (batches of --batch-size tracks extracted to
a staging dir, uploaded with rclone, then deleted; one marker file per batch in
--state-dir, so rerunning the same command after an interruption resumes where
it stopped — rclone --size-only skips files already uploaded):

    uv run python scripts/fetch_moisesdb.py --per-genre 240 --mix \
        --batch-size 10 --sync protondrive:moisesdb

Extracted layout (git-ignored, zip root folder stripped):
    .cache/moisesdb/moisesdb_v0.1/<uuid>/...
Then, for the moisesdb loader: export MOISESDB_PATH="$PWD/.cache/moisesdb"

--mix additionally sums the track's source files into <track dir>/mixture.wav
(the archive ships no ready-made mixture; the moisesdb loader mixes on the fly),
ready to be fed to scripts/split_track.py.

Heavy-download policy (AGENTS.md): this script is meant to be launched by the
user with their own signed link, not by an agent.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import cast

import numpy as np
import soundfile as sf
from zipwire import Headers, RemoteZipInfo, SyncRemoteZip
from zipwire.backends import Urllib3Reader

from music_workbench import logger

DEFAULT_DEST = Path(".cache") / "moisesdb"
UUID_RE = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}")
AUDIO_EXTS = {".wav", ".flac", ".mp3", ".ogg"}


class GetOnlyHeadReader(Urllib3Reader):
    """Reader whose head() uses ``GET Range: bytes=0-0``.

    Presigned R2/S3 URLs are signed for GET only, so a HEAD request gets a 403.
    The total archive size is read from the ``Content-Range`` response header
    (``bytes 0-0/<total>``). All other zipwire requests are already GETs with a
    Range header, which the signed URL allows.
    """

    def head(self) -> Headers:
        resp = self._pool.request(
            "GET", self._url, headers={"Range": "bytes=0-0"}, redirect=self._allow_redirects
        )
        if resp.status >= 400:
            raise OSError(f"GET bytes=0-0 failed with status {resp.status}")
        total = int(resp.headers["content-range"].rsplit("/", 1)[1])
        return {"content-length": str(total), "accept-ranges": "bytes"}


def group_tracks(rz: SyncRemoteZip) -> dict[str, list[RemoteZipInfo]]:
    """Group archive file entries by track UUID (first UUID path component).

    Directory entries (the real archive stores them explicitly) are skipped:
    extracting them as files would clash with the track directory on disk.
    """
    tracks: dict[str, list[RemoteZipInfo]] = {}
    for info in rz.infolist():
        if info.is_dir():
            continue
        for part in info.filename.split("/"):
            if UUID_RE.fullmatch(part):
                tracks.setdefault(part, []).append(info)
                break
    return tracks


def zip_root_prefix(rz: SyncRemoteZip) -> str:
    """Common leading folder of all entries (e.g. 'moisesdb/'), or '' if none."""
    firsts = {i.filename.split("/")[0] for i in rz.infolist() if "/" in i.filename}
    return firsts.pop() + "/" if len(firsts) == 1 else ""


def read_meta(rz: SyncRemoteZip, files: list[RemoteZipInfo]) -> dict[str, object]:
    """Parse the track's data.json remotely (empty dict if absent)."""
    meta = next((i for i in files if i.filename.endswith("data.json")), None)
    if meta is None:
        return {}
    return cast("dict[str, object]", json.loads(rz.read(meta.filename)))


def track_label(rz: SyncRemoteZip, files: list[RemoteZipInfo]) -> str:
    """Artist - song [genre] read from the track's data.json, or empty string."""
    data = read_meta(rz, files)
    return f"{data.get('artist', '?')} - {data.get('song', '?')} [{data.get('genre', '?')}]"


def group_by_genre(
    rz: SyncRemoteZip, tracks: dict[str, list[RemoteZipInfo]]
) -> dict[str, list[str]]:
    """Map genre -> sorted track UUIDs, reading each track's data.json remotely."""
    by_genre: dict[str, list[str]] = {}
    for uuid, files in tracks.items():
        genre = str(read_meta(rz, files).get("genre", "undefined"))
        by_genre.setdefault(genre, []).append(uuid)
    return {g: sorted(u) for g, u in by_genre.items()}


def write_mixture(track_dir: Path) -> Path | None:
    """Sum all source audio files of an extracted track into ``mixture.wav``.

    MoisesDB ships individual sources only (no pre-mixed file); the official
    loader mixes them on the fly. Returns the mixture path, or None if the
    track dir holds no audio.
    """
    files = sorted(p for p in track_dir.rglob("*") if p.suffix.lower() in AUDIO_EXTS)
    mix: np.ndarray | None = None
    sr: int | None = None
    for p in files:
        data, file_sr = sf.read(p, always_2d=True, dtype="float32")
        if sr is None:
            sr = file_sr
        elif file_sr != sr:
            logger.warning("Skipping %s: sample rate %d != %d", p.name, file_sr, sr)
            continue
        if mix is None:
            mix = data
        else:
            if data.shape[0] > mix.shape[0]:
                mix = np.pad(mix, ((0, data.shape[0] - mix.shape[0]), (0, 0)))
            elif data.shape[0] < mix.shape[0]:
                data = np.pad(data, ((0, mix.shape[0] - data.shape[0]), (0, 0)))
            mix = mix + data
    if mix is None or sr is None:
        return None
    out = track_dir / "mixture.wav"
    sf.write(out, mix, sr)
    return out


def extract_track(
    rz: SyncRemoteZip,
    track: str,
    files: list[RemoteZipInfo],
    dest: Path,
    mix: bool,
    prefix: str = "",
) -> None:
    """Extract one track's entries under dest, optionally writing its mixture.wav.

    ``prefix`` is the zip root folder (see zip_root_prefix), stripped from the
    extracted paths. Logs progress every 10% of the track's compressed size.
    """
    total = sum(i.file_size for i in files)
    comp_total = max(sum(i.compress_size for i in files), 1)
    logger.info("Extracting %s: %d files, %.2f GiB uncompressed", track, len(files), total / 1e9)
    dest.mkdir(parents=True, exist_ok=True)
    done = 0
    next_mark = 10
    rel_first: str | None = None
    for n, info in enumerate(files, 1):
        if info.is_dir():
            continue
        rel = info.filename[len(prefix) :] if prefix else info.filename
        if rel_first is None:
            rel_first = rel
        out = dest / rel
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(out, "wb") as f:
            rz.read_into(info.filename, f)
        done += info.compress_size
        pct = 100 * done / comp_total
        if pct >= next_mark:
            logger.info("    [%3d%%] %d/%d files", int(pct), n, len(files))
            next_mark = (int(pct) // 10 + 1) * 10
    if mix and rel_first is not None:
        parts = Path(rel_first).parts
        track_dir = dest.joinpath(*parts[: parts.index(track) + 1])
        mixture = write_mixture(track_dir)
        if mixture is not None:
            logger.info("Mixture written -> %s", mixture.resolve())
        else:
            logger.warning("No audio files found under %s", track_dir)


def upload_batch(staging: Path, remote: str) -> bool:
    """Upload the staging dir to remote with rclone; True on success.

    --protondrive-replace-existing-draft clears drafts left by interrupted
    uploads; --size-only skips files already present remotely (resume).
    """
    cmd = [
        "rclone",
        "copy",
        str(staging),
        remote,
        "--protondrive-replace-existing-draft=true",
        "--retries",
        "10",
        "--low-level-retries",
        "20",
        "--size-only",
        "--stats-one-line",
    ]
    logger.info("Uploading %s -> %s", staging, remote)
    return subprocess.run(cmd, check=False).returncode == 0


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Extract track(s) from the remote MoisesDB zip via HTTP range requests",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--url",
        type=str,
        default=os.environ.get("MOISESDB_URL"),
        help="signed MoisesDB link (or MOISESDB_URL env var); GET-only, expires after 7 days",
    )
    parser.add_argument(
        "--dest",
        type=Path,
        default=DEFAULT_DEST,
        help=f"extraction directory (default: {DEFAULT_DEST})",
    )
    parser.add_argument(
        "--list",
        type=int,
        default=0,
        metavar="N",
        help="list the first N tracks with artist/song/genre, then exit",
    )
    parser.add_argument(
        "--track",
        type=str,
        default=None,
        metavar="UUID",
        help="track UUID to extract (default: the first track of the archive)",
    )
    parser.add_argument(
        "--genre",
        type=str,
        default=None,
        help="extract --count tracks of this genre (see --list for genres)",
    )
    parser.add_argument(
        "--count",
        type=int,
        default=10,
        metavar="N",
        help="number of tracks to extract with --genre (default: 10)",
    )
    parser.add_argument(
        "--per-genre",
        type=int,
        default=0,
        metavar="N",
        help="extract N tracks of every genre (overrides --genre/--track)",
    )
    parser.add_argument(
        "--skip",
        type=int,
        default=0,
        metavar="N",
        help="skip the first N tracks of the selection (for batched extraction)",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        metavar="N",
        help="extract at most N tracks of the selection, 0 = no limit (default: 0)",
    )
    parser.add_argument(
        "--mix",
        action="store_true",
        help="also write <track dir>/mixture.wav by summing the track's source files",
    )
    parser.add_argument(
        "--sync",
        type=str,
        default=None,
        metavar="REMOTE",
        help="upload each batch to this rclone remote (e.g. protondrive:moisesdb), resumable",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=10,
        metavar="N",
        help="tracks per batch in --sync mode (default: 10, ~6 GiB staging)",
    )
    parser.add_argument(
        "--state-dir",
        type=Path,
        default=Path(".cache") / "moisesdb-upload",
        help="upload state dir: staging + one marker file per uploaded batch (git-ignored)",
    )
    args = parser.parse_args()

    if not args.url:
        parser.error(
            "--url or MOISESDB_URL is required (request a link at https://music.ai/research/)"
        )
    if "\\" in args.url:
        # Inside single quotes a backslash is literal: the URL was escaped for
        # an unquoted context and its signature no longer matches (HTTP 400).
        parser.error("URL contains a literal backslash — re-export it without escaping ? and &")

    with SyncRemoteZip(GetOnlyHeadReader(args.url)) as rz:
        tracks = group_tracks(rz)
        prefix = zip_root_prefix(rz)
        logger.info("%d tracks in the archive", len(tracks))

        if args.list:
            for uuid in sorted(tracks)[: args.list]:
                logger.info("  %s  %s", uuid, track_label(rz, tracks[uuid]))
            return

        if args.per_genre:
            by_genre = group_by_genre(rz, tracks)
            selected = [u for g in sorted(by_genre) for u in by_genre[g][: args.per_genre]]
        elif args.genre:
            by_genre = group_by_genre(rz, tracks)
            if args.genre not in by_genre:
                parser.error(f"unknown genre {args.genre!r}; known: {', '.join(sorted(by_genre))}")
            selected = by_genre[args.genre][: args.count]
        elif args.track:
            if args.track not in tracks:
                parser.error(f"unknown track UUID {args.track!r} (see --list)")
            selected = [args.track]
        else:
            selected = [sorted(tracks)[0]]

        if args.skip:
            selected = selected[args.skip :]
        if args.limit:
            selected = selected[: args.limit]

        total_gib = sum(sum(i.file_size for i in tracks[u]) for u in selected) / 1e9
        logger.info(
            "Selected %d track(s) (skip=%d, limit=%d), ~%.2f GiB uncompressed total",
            len(selected),
            args.skip,
            args.limit,
            total_gib,
        )

        if args.sync:
            state_dir = args.state_dir
            staging = state_dir / "staging"
            state_dir.mkdir(parents=True, exist_ok=True)
            for start in range(0, len(selected), args.batch_size):
                batch = selected[start : start + args.batch_size]
                marker = state_dir / f"batch-{start:04d}.ok"
                if marker.exists():
                    logger.info(
                        "Batch %d already uploaded, skipping (%d tracks)", start, len(batch)
                    )
                    continue
                for uuid in batch:
                    extract_track(rz, uuid, tracks[uuid], staging, args.mix, prefix)
                if upload_batch(staging, args.sync):
                    marker.write_text("\n".join(batch) + "\n")
                    shutil.rmtree(staging, ignore_errors=True)
                    logger.info(
                        "Batch %d uploaded (%d/%d tracks done), marker %s",
                        start,
                        min(start + len(batch), len(selected)),
                        len(selected),
                        marker.name,
                    )
                else:
                    logger.error(
                        "Batch %d upload failed, staging kept at %s — rerun to resume",
                        start,
                        staging,
                    )
                    sys.exit(1)
            logger.info("All batches uploaded -> %s (state: %s)", args.sync, state_dir.resolve())
            return

        for uuid in selected:
            extract_track(rz, uuid, tracks[uuid], args.dest, args.mix, prefix)

    dest = args.dest.resolve()
    logger.info("Done -> %s (then: export MOISESDB_PATH=%s)", dest, dest)


if __name__ == "__main__":
    main()
