"""In-process SVG engraving via verovio (no external binary).

verovio (core dep, abi3 wheels) loads the MusicXML we already produce and
renders SVG. PDF is derived from the SVG via cairosvg when available
(detected softly with importlib) — never a hard requirement.
"""

from __future__ import annotations

import importlib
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


def render_svg(musicxml_path: Path) -> str:
    """Render a MusicXML file to an SVG string with verovio."""
    import verovio

    tk = verovio.toolkit()
    tk.setOptions(VEROVIO_OPTIONS)
    if not tk.loadData(musicxml_path.read_text(encoding="utf-8")):
        raise RuntimeError(f"verovio n'a pas pu charger {musicxml_path}")
    return tk.renderToSVG()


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
