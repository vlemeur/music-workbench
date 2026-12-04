"""In-app PDF preview: render pages to PNG in-process with pypdfium2.

The Partition tab displays the engraved PDF as images (st.image) instead of a
PDF iframe component — reliable on every Streamlit version and theme.
"""

from __future__ import annotations

from io import BytesIO
from pathlib import Path

import pypdfium2 as pdfium


def render_pdf_pages(pdf_path: Path, scale: float = 2.0) -> list[bytes]:
    """Render every page of ``pdf_path`` to PNG bytes.

    Raises whatever pypdfium2 raises on a corrupt PDF; the caller decides how
    to surface it (the UI degrades to a warning, downloads stay available).
    """
    pdf = pdfium.PdfDocument(str(pdf_path))
    pages: list[bytes] = []
    for page in pdf:
        bitmap = page.render(scale=scale)
        buf = BytesIO()
        bitmap.to_pil().save(buf, format="PNG")
        pages.append(buf.getvalue())
    return pages


def count_pdf_pages(pdf_path: Path) -> int:
    """Return the number of pages of ``pdf_path``."""
    pdf = pdfium.PdfDocument(str(pdf_path))
    return len(pdf)


def render_pdf_page(pdf_path: Path, page_index: int, scale: float = 2.0) -> bytes:
    """Render a single zero-based ``page_index`` of ``pdf_path`` to PNG bytes."""
    pdf = pdfium.PdfDocument(str(pdf_path))
    bitmap = pdf[page_index].render(scale=scale)
    buf = BytesIO()
    bitmap.to_pil().save(buf, format="PNG")
    return buf.getvalue()
