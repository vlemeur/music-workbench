"""Fast UI smoke test: the Streamlit app renders headless without exceptions.

Uses streamlit's AppTest runner (no server). Catches duplicate-element-ID and
render-time errors in the tabs, including the Transcription tab.
"""

from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest

APP_PATH = Path(__file__).parent.parent / "src" / "music_workbench" / "ui" / "app.py"


def test_app_renders_without_exception() -> None:
    at = AppTest.from_file(str(APP_PATH), default_timeout=120)
    at.run()
    assert not at.exception
    tab_labels = [tab.label for tab in at.tabs]
    assert "Stem separation" in tab_labels
    assert "Analysis" in tab_labels
