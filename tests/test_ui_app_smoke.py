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


def test_normalize_score_key_treats_detected_key_as_auto() -> None:
    # The Key selectbox is pre-filled with the last detected key; that value
    # must normalize to None so a rerun hits the score cache.
    from music_workbench.ui.app import _normalize_score_key

    assert _normalize_score_key("Auto-detect", "C major") is None
    assert _normalize_score_key("C major", "C major") is None
    assert _normalize_score_key("G major", "C major") == "G major"
    assert _normalize_score_key("C major", "") == "C major"


def test_format_timestamp() -> None:
    from music_workbench.ui.app import _format_timestamp

    assert _format_timestamp(0.0) == "0:00"
    assert _format_timestamp(20.4) == "0:20"
    assert _format_timestamp(75.0) == "1:15"
    assert _format_timestamp(600.0) == "10:00"


def test_synced_player_html_targets_stem_audios_only() -> None:
    from music_workbench.ui.app import _synced_player_html

    html = _synced_player_html(["piano", "bass"])
    assert '"piano"' in html and '"bass"' in html
    # drives the page's st.audio elements, ignores custom blob players
    assert 'querySelectorAll("audio")' in html
    assert "/media/" in html
    assert ".currentTime" in html and ".muted" in html
    assert "prefers-color-scheme: dark" in html  # dark-mode readable
    assert "&#9654;" in html  # play glyph
