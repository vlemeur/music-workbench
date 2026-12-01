"""Download a chord-annotation corpus for the chord-detection benchmark.

Sources are declared in the ``SOURCES`` registry below. Two are supported:

- ``chordeta`` (default, preferred): the ChordETA corpus. Its distribution URL
  is NOT openly mirrored — pass it explicitly with ``--url`` (or a local copy
  with ``--from-local``). If the URL is stale/unreachable the script fails
  with a clear message instead of silently using something else.
- ``billboard`` (fallback): McGill Billboard chord annotations (the
  ``billboard-2.0.1-lab`` archive, URL as pinned by mirdata 1.0.0). Annotations
  only — the Billboard audio is copyrighted and NOT distributed; point
  ``--audio-dir`` at your own copy of the audio, matched by track id.

Everything lands under ``data/external/chords/`` (git-ignored). The benchmark
pairs each ``.lab`` annotation with an audio file of the same stem.

Usage:
    uv run python scripts/download_chords.py                          # chordeta (needs --url)
    uv run python scripts/download_chords.py --source billboard       # annotations only
    uv run python scripts/download_chords.py --source billboard --audio-dir /path/to/audio
    uv run python scripts/download_chords.py --source chordeta --url https://.../chordeta.zip
    uv run python scripts/download_chords.py --from-local /path/to/extracted_corpus
    uv run python scripts/download_chords.py --smoke                  # no-op (synthetic fixtures)
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass, field
from pathlib import Path

from music_workbench.core import (
    DatasetDownloadError,
    download_file,
    extract_tar,
    extract_zip,
)

DATA_EXTERNAL = Path("data") / "external"
CHORDS_DIR = DATA_EXTERNAL / "chords"


@dataclass(frozen=True)
class RemoteFile:
    """One downloadable archive of a chord corpus."""

    url: str
    kind: str  # "zip" | "tar.gz"
    md5: str | None = None
    note: str = ""


@dataclass(frozen=True)
class ChordSource:
    """A named chord-annotation corpus."""

    source_id: str
    description: str
    files: tuple[RemoteFile, ...] = field(default_factory=tuple)
    annotations_dir_name: str = "annotations"
    audio_dir_name: str = "audio"
    audio_hint: str = ""


# Verified 2026-12 against mirdata 1.0.0 (mirdata/datasets/billboard.py REMOTES).
BILLBOARD_LAB_URL = "https://www.dropbox.com/s/t390alzrkx0c9yt/billboard-2.0.1-lab.tar.gz?dl=1"

SOURCES: dict[str, ChordSource] = {
    # ChordETA: pass the distribution URL explicitly (--url) or a local copy
    # (--from-local). No URL is hard-coded because the corpus is not openly
    # mirrored; an unreachable URL fails with a clear message (see below).
    "chordeta": ChordSource(
        source_id="chordeta",
        description=(
            "ChordETA chord-annotation corpus (preferred). Not openly mirrored: "
            "provide the distribution URL with --url or a local copy with --from-local."
        ),
        audio_hint="ChordETA ships audio + annotations; both must be present under the corpus dir.",
    ),
    "billboard": ChordSource(
        source_id="billboard",
        description=(
            "McGill Billboard chord annotations (billboard-2.0.1-lab, 1000 songs, "
            "Harte-style .lab files). Annotations only: audio is copyrighted and must "
            "be supplied separately with --audio-dir (track ids must match the .lab names)."
        ),
        files=(
            RemoteFile(
                url=BILLBOARD_LAB_URL,
                kind="tar.gz",
                note="billboard-2.0.1-lab.tar.gz as pinned by mirdata 1.0.0",
            ),
        ),
        audio_hint=(
            "Billboard audio is not redistributed; pass --audio-dir with matching track ids."
        ),
    ),
}


def resolve_source(source_id: str, url_override: str | None) -> ChordSource:
    """Look up a source by id; chordeta requires an explicit URL override."""
    if source_id not in SOURCES:
        available = ", ".join(sorted(SOURCES))
        raise DatasetDownloadError(
            f"Unknown chord source {source_id!r}. Available sources: {available}."
        )
    source = SOURCES[source_id]
    if source_id == "chordeta" and url_override is None and not source.files:
        raise DatasetDownloadError(
            "ChordETA is not openly mirrored, so no URL is hard-coded. Pass the distribution "
            "URL with --url https://... , or a local extracted copy with --from-local PATH. "
            "Alternatively use the fallback: --source billboard."
        )
    if url_override is not None:
        kind = "tar.gz" if url_override.endswith((".tar.gz", ".tgz")) else "zip"
        source = ChordSource(
            source_id=source_id,
            description=source.description,
            files=(RemoteFile(url=url_override, kind=kind),),
            annotations_dir_name=source.annotations_dir_name,
            audio_dir_name=source.audio_dir_name,
            audio_hint=source.audio_hint,
        )
    return source


def _install_from_local(source: Path, dest_dir: Path) -> Path:
    """Install a user-provided archive or extracted corpus directory."""
    if source.is_dir():
        if not any(source.rglob("*.lab")):
            raise DatasetDownloadError(
                f"No .lab annotation found under {source}. Expected a chord corpus directory "
                "(annotations + audio)."
            )
        print(f"Using local chord corpus: {source}")
        return source
    if source.is_file() and source.suffix == ".zip":
        extract_zip(source, dest_dir)
    elif source.is_file() and source.name.endswith((".tar.gz", ".tgz")):
        extract_tar(source, dest_dir)
    else:
        raise DatasetDownloadError(
            f"--from-local expects a .zip / .tar.gz archive or an extracted corpus directory, "
            f"got: {source}"
        )
    if not any(dest_dir.rglob("*.lab")):
        raise DatasetDownloadError(
            f"No .lab annotation found under {dest_dir} after extracting {source}. "
            "The archive layout is unexpected — the source may have moved."
        )
    return dest_dir


def _count_labs(root: Path) -> int:
    return sum(1 for _ in root.rglob("*.lab"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--source",
        default="chordeta",
        choices=sorted(SOURCES),
        help="Chord corpus to download (default: chordeta, needs --url or --from-local).",
    )
    parser.add_argument(
        "--url",
        default=None,
        help="Explicit distribution URL for the corpus (required for chordeta).",
    )
    parser.add_argument(
        "--from-local",
        type=Path,
        default=None,
        metavar="PATH",
        help="Skip the download: local archive (.zip/.tar.gz) or extracted corpus directory.",
    )
    parser.add_argument(
        "--audio-dir",
        type=Path,
        default=None,
        help="Directory with the corpus audio files (required for billboard; matched by track id).",
    )
    parser.add_argument(
        "--dest",
        type=Path,
        default=CHORDS_DIR,
        help=f"Extraction directory (default: {CHORDS_DIR}).",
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

    source = resolve_source(args.source, args.url)
    print(f"Source: {source.description}")

    if args.from_local is not None:
        root = _install_from_local(args.from_local, args.dest)
    else:
        if not source.files:
            raise DatasetDownloadError(
                f"Source {args.source!r} declares no downloadable file. Pass --url or --from-local."
            )
        args.dest.mkdir(parents=True, exist_ok=True)
        root = args.dest
        for remote in source.files:
            archive_path = args.dest / remote.url.rsplit("/", 1)[-1].split("?")[0]
            print(f"Downloading {remote.note or remote.url} -> {archive_path}")
            download_file(remote.url, archive_path, expected_md5=remote.md5, timeout_s=300)
            if remote.kind == "zip":
                extract_zip(archive_path, args.dest)
            else:
                extract_tar(archive_path, args.dest)
            archive_path.unlink(missing_ok=True)

    n_labs = _count_labs(root)
    if n_labs == 0:
        raise DatasetDownloadError(
            f"No .lab annotation found under {root}. The source layout is unexpected or the "
            "source has moved — use --from-local with a verified copy."
        )
    print(f"Chord corpus ready at {root} ({n_labs} .lab files).")
    if source.audio_hint:
        print(f"Audio: {source.audio_hint}")
    if args.audio_dir is not None:
        audio_root = args.audio_dir
        n_audio = sum(
            1 for p in audio_root.rglob("*") if p.suffix.lower() in {".wav", ".mp3", ".flac"}
        )
        print(f"Audio dir: {audio_root} ({n_audio} audio files).")
    print("Next step: uv run python scripts/bench_chords.py")


if __name__ == "__main__":
    try:
        main()
    except DatasetDownloadError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(1)
