"""Download the public MSST BS-RoFormer checkpoints into the local cache.

HEAVY DOWNLOAD — run it yourself (never from an agent session, see AGENTS.md):

    # One command downloads every supported checkpoint (4-stem MIT + 6-stem
    # MVSep, the latter content-pinned by sha256 but license-unknown, hence
    # the explicit acceptance flag):
    uv run scripts/download_msst_checkpoints.py --accept-unknown-license

    uv run scripts/download_msst_checkpoints.py --only 4stem    # just the 4-stem (MIT)
    # override the 6-stem mirror if needed:
    uv run scripts/download_msst_checkpoints.py --only 6stem --accept-unknown-license \
        --six-stem-url <URL-to-BS-Rofo-SW-Fixed.ckpt> \
        --six-stem-config-url <URL-to-BS-Rofo-SW-Fixed.yaml>

Destination (git-ignored): .cache/msst/models/

Checkpoints and provenance (see src/music_workbench/separation/msst_forward/checkpoints.py):

* bs_roformer_4stem_musdb18 — model_bs_roformer_ep_17_sdr_9.6568.ckpt +
  config_bs_roformer_384_8_2_485100.yaml from the official MSST
  docs/pretrained_models.md table, served as GitHub release v1.0.12 assets of
  ZFTurbo/Music-Source-Separation-Training. License: MIT (c) ZFTurbo.
  ~250 MB.

* mvsep_bs_roformer_6stem — "BS Roformer Multi" 6-stem model from the official
  MVSep page https://mvsep.com/algorithms/77. MVSep does not distribute the
  weight file with a stated license (upstream discussion: MSST issue #248), so
  this entry is refused unless you pass --accept-unknown-license. It defaults
  to a content-pinned mirror (sha256-verified, see checkpoints.py); override
  with --six-stem-url / --six-stem-config-url if you prefer another source.
  ~700 MB.

The script is idempotent (existing files with a matching size are kept),
resumes interrupted downloads, verifies Content-Length, and writes a
<file>.sha256 sidecar after each completed download. A dead URL or a missing
license acceptance aborts with a clear error and a non-zero exit code.
"""

from __future__ import annotations

import argparse
import hashlib
import sys
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from music_workbench.separation.msst_forward.checkpoints import (  # noqa: E402
    CHECKPOINTS,
    MODEL_CACHE_DIR,
    CheckpointSpec,
)


def _sha256_of_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 22), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download(url: str, dest: Path) -> Path:
    """Download ``url`` to ``dest`` with resume; verify size; write sha256 sidecar.

    Raises RuntimeError with a clear message on a dead URL or size mismatch.
    """
    try:
        with urllib.request.urlopen(urllib.request.Request(url, method="HEAD"), timeout=60) as head:
            total = int(head.headers.get("Content-Length") or 0)
    except (urllib.error.URLError, OSError) as exc:
        raise RuntimeError(
            f"Cannot reach {url} (dead URL or network error: {exc}). "
            "Check the URL or pass --six-stem-url with a working link."
        ) from exc

    if dest.exists() and (not total or dest.stat().st_size == total):
        print(f"  already complete: {dest}")
    else:
        dest.parent.mkdir(parents=True, exist_ok=True)
        start = dest.stat().st_size if dest.exists() else 0
        if start and total and start >= total:
            dest.unlink()
            start = 0
        headers = {"Range": f"bytes={start}-"} if start else {}
        note = f" (resume at {start / 1e6:.0f} MB)" if start else ""
        print(f"  downloading {url} -> {dest}{note}")
        request = urllib.request.Request(url, headers=headers)
        try:
            with urllib.request.urlopen(request, timeout=300) as response:
                if start and response.status != 206:
                    start = 0
                mode = "ab" if start else "wb"
                downloaded = start
                with dest.open(mode) as out:
                    while chunk := response.read(1 << 22):
                        out.write(chunk)
                        downloaded += len(chunk)
        except (urllib.error.URLError, OSError) as exc:
            raise RuntimeError(f"Download failed for {url}: {exc}") from exc
        if total and downloaded < total:
            raise RuntimeError(
                f"Incomplete download for {url}: got {downloaded} of {total} bytes "
                f"(partial file kept at {dest} for resume; relaunch the script)."
            )

    sidecar = dest.with_suffix(dest.suffix + ".sha256")
    sidecar.write_text(f"{_sha256_of_file(dest)}  {dest.name}\n", encoding="utf-8")
    return dest


def verify_file(
    path: Path, expected_sha256: str | None, expected_size: int | None, label: str
) -> None:
    """Verify size + sha256 against the pinned values; delete and fail on mismatch."""
    size = path.stat().st_size
    if expected_size is not None and size != expected_size:
        path.unlink(missing_ok=True)
        raise RuntimeError(
            f"{label}: size mismatch for {path.name}: got {size}, expected {expected_size}. "
            "File deleted; fix the URL and relaunch."
        )
    if expected_sha256 is not None:
        actual = _sha256_of_file(path)
        if actual != expected_sha256:
            path.unlink(missing_ok=True)
            raise RuntimeError(
                f"{label}: sha256 mismatch for {path.name}: got {actual}, "
                f"expected {expected_sha256}. File deleted; the URL does not serve "
                "the pinned checkpoint — use another mirror."
            )
        print(f"  sha256 OK: {path.name}")


def fetch_spec(
    spec: CheckpointSpec,
    dest_dir: Path,
    six_stem_url: str | None,
    six_stem_config_url: str | None,
    accept_unknown_license: bool,
) -> list[Path]:
    """Download one checkpoint + config, enforcing the license policy."""
    if spec.requires_license_acceptance:
        if spec.license == "unknown" and not accept_unknown_license:
            raise RuntimeError(
                f"Refusing to download {spec.spec_id}: license is 'unknown' "
                f"({spec.provenance}). Re-run with --accept-unknown-license if you accept that."
            )
        if spec.ckpt_url is None and six_stem_url is None:
            raise RuntimeError(
                f"No download URL for {spec.spec_id}. Get the weight file from the "
                "official MVSep page (https://mvsep.com/algorithms/77) or a source you trust, "
                "then pass --six-stem-url <ckpt-url> --six-stem-config-url <yaml-url> "
                "--accept-unknown-license."
            )

    ckpt_url = six_stem_url or spec.ckpt_url
    config_url = six_stem_config_url or spec.config_url
    if ckpt_url is None and spec.ckpt_url_parts is None:
        raise RuntimeError(
            f"Both a checkpoint URL and a config URL are required for {spec.spec_id}."
        )
    if config_url is None:
        raise RuntimeError(f"A config URL is required for {spec.spec_id}.")

    print(f"[{spec.spec_id}] license: {spec.license} ({spec.license_url or 'no license URL'})")
    print(f"[{spec.spec_id}] provenance: {spec.provenance}")
    if spec.ckpt_url_parts is not None:
        import zipfile

        ckpt_path = dest_dir / spec.ckpt_filename
        # A previously mis-joined split zip has the right size but a PK
        # signature: reuse it directly as the joined archive (no re-download).
        joined = dest_dir / (spec.ckpt_filename + ".zip")
        archive_size = spec.ckpt_archive_size or spec.ckpt_size
        reusable_zip = False
        if ckpt_path.exists() and archive_size == ckpt_path.stat().st_size:
            with ckpt_path.open("rb") as handle:
                reusable_zip = handle.read(4) == b"PK\x03\x04"
        complete = (
            ckpt_path.exists() and spec.ckpt_size == ckpt_path.stat().st_size and not reusable_zip
        )
        if not complete:
            # The parts are a split zip archive CONTAINING the .ckpt: join the
            # parts (or reuse an already-joined zip), then extract the inner
            # checkpoint file.
            if reusable_zip:
                print(f"  reusing already-joined archive {ckpt_path.name} (no re-download)")
                joined = ckpt_path
            else:
                parts = [
                    download(part_url, dest_dir / part_url.rsplit("/", 1)[1])
                    for part_url in spec.ckpt_url_parts
                ]
                print(f"  joining {len(parts)} split-zip parts -> {joined.name}")
                with joined.open("wb") as out:
                    for part in parts:
                        with part.open("rb") as handle:
                            while chunk := handle.read(1 << 22):
                                out.write(chunk)
                for part in parts:
                    part.unlink()
            with zipfile.ZipFile(joined) as archive:
                member = next(n for n in archive.namelist() if n.endswith(".ckpt"))
                print(f"  extracting {member} -> {ckpt_path.name}")
                tmp = ckpt_path.with_suffix(".ckpt.tmp")
                with archive.open(member) as src, tmp.open("wb") as dst:
                    while chunk := src.read(1 << 22):
                        dst.write(chunk)
                tmp.replace(ckpt_path)
            if joined != ckpt_path:
                joined.unlink()
    else:
        assert ckpt_url is not None
        ckpt_path = download(ckpt_url, dest_dir / spec.ckpt_filename)
    config_path = download(config_url, dest_dir / spec.config_filename)
    verify_file(ckpt_path, spec.ckpt_sha256, spec.ckpt_size, f"[{spec.spec_id}] checkpoint")
    verify_file(config_path, spec.config_sha256, spec.config_size, f"[{spec.spec_id}] config")
    return [ckpt_path, config_path]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--only",
        choices=("4stem", "6stem", "mega53", "melband", "all"),
        default="all",
        help="Which checkpoint to fetch (default: all).",
    )
    parser.add_argument(
        "--dest",
        type=Path,
        default=MODEL_CACHE_DIR,
        help=f"Destination directory (default: {MODEL_CACHE_DIR}, git-ignored).",
    )
    parser.add_argument(
        "--six-stem-url",
        default=None,
        help="Override URL for the 6-stem BS-Rofo-SW-Fixed.ckpt (default: pinned mirror).",
    )
    parser.add_argument(
        "--six-stem-config-url",
        default=None,
        help="Override URL for the 6-stem BS-Rofo-SW-Fixed.yaml (default: pinned mirror).",
    )
    parser.add_argument(
        "--accept-unknown-license",
        action="store_true",
        help="Accept that the 6-stem MVSep checkpoint has no stated license (MSST issue #248).",
    )
    args = parser.parse_args()

    wanted = list(CHECKPOINTS.values())
    if args.only == "4stem":
        wanted = [CHECKPOINTS["bs_roformer_4stem_musdb18"]]
    elif args.only == "6stem":
        wanted = [CHECKPOINTS["mvsep_bs_roformer_6stem"]]
    elif args.only == "mega53":
        wanted = [CHECKPOINTS["mvsep_mega_53stem"]]
    elif args.only == "melband":
        wanted = [CHECKPOINTS["mel_band_roformer_4stem_musdb"]]

    args.dest.mkdir(parents=True, exist_ok=True)
    (args.dest / ".gitkeep").touch(exist_ok=True)

    failures: list[str] = []
    for spec in wanted:
        try:
            paths = fetch_spec(
                spec,
                args.dest,
                args.six_stem_url,
                args.six_stem_config_url,
                args.accept_unknown_license,
            )
        except RuntimeError as exc:
            print(f"ERROR [{spec.spec_id}]: {exc}", file=sys.stderr)
            failures.append(spec.spec_id)
            continue
        for path in paths:
            print(f"  ok: {path} ({path.stat().st_size / 1e6:.1f} MB)")

    if failures:
        raise SystemExit(f"Failed: {', '.join(failures)} (see errors above)")
    print(f"Done. Checkpoints in {args.dest}")


if __name__ == "__main__":
    main()
