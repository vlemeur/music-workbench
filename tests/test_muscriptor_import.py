"""Slow smoke test: the optional ``muscriptor`` extra imports on Python 3.14.

muscriptor 0.4.0 declares ``requires-python >=3.10`` but its classifiers stop
at 3.13, so the 3.14 import is only validated here. Requires
``uv sync --extra muscriptor``; excluded from the fast suite
(``pytest -m "not slow"``).
"""

from __future__ import annotations

import pytest

pytestmark = pytest.mark.slow


def test_muscriptor_imports_on_python_314() -> None:
    """muscriptor, TranscriptionModel and the MT3 tokenizer import cleanly."""
    import muscriptor
    from muscriptor.tokenizer.mt3 import MT3_FULL_PLUS_GROUP_NAMES
    from muscriptor.transcription_model import TranscriptionModel

    assert muscriptor is not None
    assert TranscriptionModel is not None
    # Exact count for the pinned muscriptor==0.4.0 (35 instrument groups).
    assert len(MT3_FULL_PLUS_GROUP_NAMES) == 35
