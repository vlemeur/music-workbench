"""In-process SVG engraving via verovio (no external binary).

verovio (core dep, abi3 wheels) loads the MusicXML we already produce and
renders SVG. PDF is derived from the SVG via cairosvg when available
(detected softly with importlib) — never a hard requirement.
"""

from __future__ import annotations

import importlib
import re
from pathlib import Path

# verovio layout options: wide page + auto line breaks keep the score readable.
VEROVIO_OPTIONS: dict[str, object] = {
    "pageWidth": 2100,
    "pageHeight": 29700,
    "scale": 40,
    "breaks": "auto",
    "adjustPageHeight": True,
    "font": "Leipzig",
}


def _verovio_resource_path() -> str:
    """Path to verovio's bundled font data, computed at call time."""
    from importlib.resources import files

    return str(files("verovio") / "data")


def render_svg(musicxml_path: Path) -> str:
    """Render a MusicXML file to an SVG string with verovio."""
    import verovio

    tk = verovio.toolkit()
    # Set the resource path explicitly on every toolkit, BEFORE options: the
    # import-time setDefaultResourcePath does not stick when verovio is
    # imported lazily inside a Streamlit script run (fonts then fail to load).
    tk.setResourcePath(_verovio_resource_path())
    tk.setOptions(VEROVIO_OPTIONS)
    if not tk.loadData(musicxml_path.read_text(encoding="utf-8")):
        raise RuntimeError(f"verovio n'a pas pu charger {musicxml_path}")
    svg = tk.renderToSVG()
    # Glyph sanity check: if the SMuFL fonts failed to load, the SVG is valid
    # XML but renders BLANK (glyph defs with empty path data). Detect it instead
    # of shipping a white page.
    if len(re.findall(r'<path[^>]*d="M', svg)) < 5:
        raise RuntimeError(
            "verovio a rendu un SVG sans glyphes (polices Bravura/Leipzig non chargées "
            f"depuis {_verovio_resource_path()})"
        )
    return svg


def write_svg(musicxml_path: Path, svg_path: Path) -> Path:
    """Render MusicXML -> SVG file on disk."""
    svg_path.parent.mkdir(parents=True, exist_ok=True)
    svg_path.write_text(render_svg(musicxml_path), encoding="utf-8")
    return svg_path


def cairosvg_available() -> bool:
    """True when cairosvg can be imported (soft detection)."""
    try:
        importlib.import_module("cairosvg")
    except ModuleNotFoundError:
        return False
    return True


def svg_to_pdf(svg_path: Path, pdf_path: Path) -> Path:
    """Convert an SVG file to PDF with cairosvg. Raises if cairosvg is absent."""
    cairosvg = importlib.import_module("cairosvg")
    cairosvg.svg2pdf(url=str(svg_path), write_to=str(pdf_path))
    return pdf_path
