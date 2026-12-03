"""Fast test: the in-app PDF preview renders a fixture PDF to PNG pages.

Builds a minimal valid single-page PDF programmatically (no binary committed)
and renders it through score.pdf_preview.render_pdf_pages — no MuseScore needed.
"""

from __future__ import annotations

from pathlib import Path

from music_workbench.score.pdf_preview import render_pdf_pages


def _minimal_pdf() -> bytes:
    """Assemble a minimal valid one-page PDF with a correct xref table."""
    objects = [
        b"<</Type/Catalog/Pages 2 0 R>>",
        b"<</Type/Pages/Kids[3 0 R]/Count 1>>",
        b"<</Type/Page/Parent 2 0 R/MediaBox[0 0 200 100]/Contents 4 0 R>>",
        b"<</Length 44>>\nstream\nBT /F1 12 Tf 10 50 Td (Hello PDF) Tj ET\nendstream",
    ]
    out = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for i, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out += f"{i} 0 obj\n{body.decode('latin-1')}\nendobj\n".encode("latin-1")
    xref_pos = len(out)
    out += f"xref\n0 {len(objects) + 1}\n".encode()
    out += b"0000000000 65535 f \n"
    for off in offsets[1:]:
        out += f"{off:010d} 00000 n \n".encode()
    out += (
        f"trailer\n<</Size {len(objects) + 1}/Root 1 0 R>>\nstartxref\n{xref_pos}\n%%EOF\n".encode()
    )
    return bytes(out)


def test_render_pdf_pages_returns_png(tmp_path: Path) -> None:
    pdf_path = tmp_path / "fixture.pdf"
    pdf_path.write_bytes(_minimal_pdf())
    pages = render_pdf_pages(pdf_path)
    assert len(pages) == 1
    assert pages[0][:8] == b"\x89PNG\r\n\x1a\n"  # PNG magic
    assert len(pages[0]) > 500  # non-trivial raster, not a blank stub
