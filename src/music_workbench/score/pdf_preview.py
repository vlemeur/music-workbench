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
