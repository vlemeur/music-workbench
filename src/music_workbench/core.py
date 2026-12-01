from __future__ import annotations

import hashlib
import shutil
import zipfile
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


def safe_filename(name: str) -> str:
    """Sanitize a filename to reduce filesystem issues."""
    return "".join(c for c in name if c.isalnum() or c in ("-", "_", ".", " ")).strip()


def save_bytes_to_file(data: bytes | memoryview, dest_path: Path) -> Path:
    """Save uploaded bytes to disk."""
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(data, memoryview):
        data = data.tobytes()
    dest_path.write_bytes(data)
    return dest_path


def validate_extension(file_path: Path, supported_ext: set[str]) -> bool:
    """Check whether a file extension is supported."""
    return file_path.suffix.lower() in supported_ext


def clear_workspace(work_dir: Path) -> None:
    """Best-effort cleanup of the app workspace."""
    if not work_dir.exists():
        return

    for path in sorted(work_dir.rglob("*"), reverse=True):
        try:
            if path.is_file():
                path.unlink()
            else:
                path.rmdir()
        except OSError:
            pass


def read_text_file(path: Path) -> str:
    """Read a UTF-8 text file from disk."""
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")
    return path.read_text(encoding="utf-8")


class DatasetDownloadError(RuntimeError):
    """Raised when a benchmark dataset source is unreachable or has moved."""


def _md5_of_file(path: Path, chunk_size: int = 1 << 22) -> str:
    digest = hashlib.md5()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download_file(
    url: str,
    dest_path: Path,
    expected_md5: str | None = None,
    timeout_s: int = 120,
    chunk_size: int = 1 << 20,
) -> Path:
    """
    Download ``url`` to ``dest_path`` with a clear error if the source moved.

    The download is streamed to a temporary file and moved into place only
    once complete, so an interrupted run never leaves a truncated archive.
    When ``expected_md5`` is given, the archive checksum is verified and a
    mismatch raises :class:`DatasetDownloadError`.
    """
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest_path.with_name(dest_path.name + ".part")
    request = Request(url, headers={"User-Agent": "music-workbench-bench"})
    try:
        with urlopen(request, timeout=timeout_s) as response, tmp_path.open("wb") as out:
            shutil.copyfileobj(response, out, chunk_size)
    except HTTPError as exc:
        tmp_path.unlink(missing_ok=True)
        raise DatasetDownloadError(
            f"Dataset source returned HTTP {exc.code} for {url}. The source has probably moved "
            f"or now requires authentication — check the URL in the download script and pass a "
            f"local copy instead (see the script's --from-local option)."
        ) from exc
    except (URLError, OSError) as exc:
        tmp_path.unlink(missing_ok=True)
        raise DatasetDownloadError(
            f"Could not download {url}: {exc}. Check your network connection; if the dataset "
            "host is down, pass a local copy instead (see the script's --from-local option)."
        ) from exc

    if expected_md5 is not None:
        actual_md5 = _md5_of_file(tmp_path)
        if actual_md5.lower() != expected_md5.lower():
            tmp_path.unlink(missing_ok=True)
            raise DatasetDownloadError(
                f"Checksum mismatch for {url}: expected md5={expected_md5}, got {actual_md5}. "
                "The archive is corrupted or the source content changed — do not use it."
            )
    shutil.move(str(tmp_path), dest_path)
    return dest_path


def extract_zip(archive_path: Path, dest_dir: Path) -> Path:
    """Extract a zip archive into ``dest_dir`` (created if needed)."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive_path) as archive:
        archive.extractall(dest_dir)
    return dest_dir


def extract_tar(archive_path: Path, dest_dir: Path) -> Path:
    """Extract a (possibly gzipped) tar archive into ``dest_dir``."""
    import tarfile

    dest_dir.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive_path) as archive:
        archive.extractall(dest_dir, filter="data")
    return dest_dir
