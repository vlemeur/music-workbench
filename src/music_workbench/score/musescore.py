"""MuseScore 4 detection and headless PDF rendering.

Detection order: MUSESCORE_PATH env var (overridable), PATH (mscore4 / mscore /
musescore), then standard macOS app locations. Absence is NOT an error: the
caller gets None and must emit a guided warning (MusicXML stays the primary
output).
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

MACOS_CANDIDATES: tuple[Path, ...] = (
    Path("/Applications/MuseScore 4.app/Contents/MacOS/mscore"),
    Path("/Applications/MuseScore 4.app/Contents/MacOS/MuseScore"),
    Path("/Applications/MuseScore 3.app/Contents/MacOS/mscore"),
)
PATH_NAMES: tuple[str, ...] = ("mscore4", "mscore", "musescore")


def find_musescore(
    env: Mapping[str, str] | None = None,
    which: Callable[[str], str | None] = shutil.which,
    extra_candidates: Sequence[Path] = MACOS_CANDIDATES,
) -> str | None:
    """Return the MuseScore executable path, or None if not found."""
    env = os.environ if env is None else env
    override = env.get("MUSESCORE_PATH")
    if override:
        return override if Path(override).exists() else None
    for name in PATH_NAMES:
        found = which(name)
        if found:
            return found
    for candidate in extra_candidates:
        if candidate.exists():
            return str(candidate)
    return None


def render_pdf(musicxml_path: Path, pdf_path: Path, musescore: str) -> Path:
    """Render a MusicXML file to PDF with MuseScore 4 headless.

    Raises RuntimeError with the MuseScore output on failure.
    """
    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    if sys.platform == "darwin":
        # Keep MuseScore out of the Dock: the offscreen Qt platform runs the
        # -o converter without registering a foreground macOS app.
        env.setdefault("QT_QPA_PLATFORM", "offscreen")
    proc = subprocess.run(
        [musescore, "-o", str(pdf_path), str(musicxml_path)],
        capture_output=True,
        text=True,
        timeout=300,
        env=env,
    )
    if proc.returncode != 0 or not pdf_path.exists():
        detail = (proc.stderr or proc.stdout).strip()[:500]
        raise RuntimeError(f"MuseScore failed (rc={proc.returncode}): {detail}")
    return pdf_path
