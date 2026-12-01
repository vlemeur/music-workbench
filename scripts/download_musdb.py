"""Download the MUSDB18 dataset used by the stem-separation benchmark.

Two sources are supported (both on Zenodo, open access):

- default ("sample"): MUSDB18-7-WAV — 7-second WAV excerpts of all 150 MUSDB18
  tracks (932 MB, Zenodo record 3270814). Enough for a first benchmark pass.
- ``--full``: MUSDB18-HQ — the full uncompressed 44.1 kHz dataset
  (22.7 GB, Zenodo record 3338373) with ``train/`` (100 tracks) and
  ``test/`` (50 tracks).

Everything lands under ``data/external/`` which is git-ignored (only the
``.gitkeep`` is tracked). Checksums (md5) are read live from the Zenodo API
and verified after download; a mismatch or an HTTP error raises a clear
message instead of silently using a broken archive.

Usage:
    uv run python scripts/download_musdb.py                 # 7s sample
    uv run python scripts/download_musdb.py --full          # full HQ album
    uv run python scripts/download_musdb.py --smoke         # no-op (synthetic fixtures)
    uv run python scripts/download_musdb.py --from-local musdb18hq.zip
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from urllib.request import urlopen

from music_workbench.core import (
    DatasetDownloadError,
    download_file,
    extract_zip,
)

DATA_EXTERNAL = Path("data") / "external"

SAMPLE_DIR = DATA_EXTERNAL / "musdb18-7s"
FULL_DIR = DATA_EXTERNAL / "musdb18hq"

# Zenodo records hosting the dataset (verified 2026-12 against the Zenodo API).
ZENODO_SAMPLE_RECORD = 3270814  # "SiSEC18-MUS 7s Excerpts"
ZENODO_SAMPLE_FILE = "MUSDB18-7-WAV.zip"
ZENODO_FULL_RECORD = 3338373  # "MUSDB18-HQ - an uncompressed version of MUSDB18"
ZENODO_FULL_FILE = "musdb18hq.zip"


@dataclass(frozen=True)
class ZenodoFile:
    """One downloadable file of a Zenodo record."""

    record_id: int
    filename: str
    url: str
    size_bytes: int
    md5: str


def fetch_zenodo_file(record_id: int, filename: str, timeout_s: int = 60) -> ZenodoFile:
    """Resolve the download URL, size and md5 checksum of one Zenodo record file.

    Raises DatasetDownloadError with a clear message if the record or the file
    cannot be found (the source has moved).
    """
    api_url = f"https://zenodo.org/api/records/{record_id}"
    try:
        with urlopen(api_url, timeout=timeout_s) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except Exception as exc:
        raise DatasetDownloadError(
            f"Could not query the Zenodo API for record {record_id} ({api_url}): {exc}. "
            "If Zenodo restructured its API, pass the archive URL and md5 manually "
            "(--url / --expected-md5) or a local copy (--from-local)."
        ) from exc
    for entry in payload.get("files", []):
        if entry.get("key") == filename:
            checksum = str(entry.get("checksum", ""))
            md5 = checksum.removeprefix("md5:")
            if not md5:
                raise DatasetDownloadError(
                    f"Zenodo record {record_id} file {filename} has no md5 checksum; "
                    "refusing to download unverified. Pass --expected-md5 manually."
                )
            return ZenodoFile(
                record_id=record_id,
                filename=filename,
                url=entry["links"]["self"],
                size_bytes=int(entry.get("size", 0)),
                md5=md5,
            )
    available = [entry.get("key") for entry in payload.get("files", [])]
    raise DatasetDownloadError(
        f"File {filename!r} not found in Zenodo record {record_id}. Available files: "
        f"{available}. The source has probably moved — pass --from-local with a local copy."
    )


def _require_track_layout(root: Path) -> Path:
    """Locate the directory that holds the MUSDB subsets (train/ or test/ or track dirs)."""
    if (root / "mixture.wav").exists():
        return root
    for candidate in sorted(root.rglob("mixture.wav")):
        return candidate.parent.parent
    raise DatasetDownloadError(
        f"No MUSDB track (directory containing mixture.wav) found under {root}. "
        "The archive layout is unexpected — check the source or use --from-local."
    )


def _install_from_local(source: Path, dest_dir: Path) -> Path:
    """Validate and install a user-provided zip or already-extracted directory."""
    if source.is_dir():
        root = _require_track_layout(source)
        print(f"Using local MUSDB directory: {root}")
        return root
    if source.is_file() and source.suffix == ".zip":
        extract_zip(source, dest_dir)
        return _require_track_layout(dest_dir)
    raise DatasetDownloadError(
        f"--from-local expects a .zip archive or an extracted MUSDB directory, got: {source}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--full",
        action="store_true",
        help="Download the full MUSDB18-HQ album (22.7 GB) instead of the 7s sample (932 MB).",
    )
    parser.add_argument(
        "--dest",
        type=Path,
        default=None,
        help="Extraction directory (default: data/external/musdb18-7s or data/external/musdb18hq).",
    )
    parser.add_argument(
        "--from-local",
        type=Path,
        default=None,
        metavar="PATH",
        help="Skip the download: use a local .zip archive or an extracted MUSDB directory.",
    )
    parser.add_argument(
        "--url",
        default=None,
        help="Override the download URL (e.g. a mirror of the Zenodo file).",
    )
    parser.add_argument(
        "--expected-md5",
        default=None,
        help="Override the expected md5 checksum (default: read live from the Zenodo API).",
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="No-op: smoke benchmarks generate synthetic fixtures, no dataset needed.",
    )
    args = parser.parse_args()

    if args.smoke:
        print("Smoke mode: no dataset download. The benchmark will synthesize fixtures.")
        return

    dest_dir = args.dest or (FULL_DIR if args.full else SAMPLE_DIR)
    if args.from_local is not None:
        root = _install_from_local(args.from_local, dest_dir)
        print(f"MUSDB ready at {root}")
        return

    if args.full:
        record_id, filename = ZENODO_FULL_RECORD, ZENODO_FULL_FILE
    else:
        record_id, filename = ZENODO_SAMPLE_RECORD, ZENODO_SAMPLE_FILE

    zenodo_file = fetch_zenodo_file(record_id, filename)
    url = args.url or zenodo_file.url
    md5 = args.expected_md5 or zenodo_file.md5
    archive_path = dest_dir / filename

    if _looks_like_musdb(dest_dir):
        print(f"MUSDB already present under {dest_dir}, skipping download.")
        return

    print(f"Downloading {filename} ({zenodo_file.size_bytes / 1e6:.0f} MB) from {url}")
    print(f"  -> {archive_path} (md5 {md5})")
    download_file(url, archive_path, expected_md5=md5, timeout_s=300)
    extract_zip(archive_path, dest_dir)
    archive_path.unlink(missing_ok=True)

    root = _require_track_layout(dest_dir)
    n_tracks = sum(1 for _ in root.rglob("mixture.wav"))
    print(f"MUSDB ready at {root} ({n_tracks} tracks with mixture.wav).")
    print("Next step: uv run python scripts/bench_separation.py")


def _looks_like_musdb(dest_dir: Path) -> bool:
    try:
        _require_track_layout(dest_dir)
    except DatasetDownloadError:
        return False
    return True


if __name__ == "__main__":
    try:
        main()
    except DatasetDownloadError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(1)
