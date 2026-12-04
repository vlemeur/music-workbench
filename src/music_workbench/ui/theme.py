"""UI chrome tweaks for the Music Workbench Streamlit app.

The cyberpunk theme itself is declared in .streamlit/config.toml ([theme] plus
the [theme.light] / [theme.dark] variants). Streamlit persists the active
appearance client-side in localStorage, so the in-app toggle below writes the
same key the native app menu (⋮ → Settings → Appearance) uses.
"""

from __future__ import annotations

import json
from typing import Final

import streamlit as st
import streamlit.components.v1 as components

SESSION_KEY_THEME_MODE: Final = "theme_mode"
QUERY_PARAM_THEME: Final = "theme"

THEME_MODES: Final = ("System", "Light", "Dark")

# Streamlit >= 1.46 stores the active theme in localStorage under
# LocalStore.ACTIVE_THEME = f"stActiveTheme-{window.location.pathname}-v1",
# with a JSON payload like {"name": "Dark"} for the built-in Light/Dark themes.
_THEME_STORAGE_KEY_TEMPLATE: Final = "stActiveTheme-{pathname}-v1"

# The "Deploy" button only shows in local development. Streamlit 1.52 marks it
# with the class/testid stAppDeployButton (older releases used stDeployButton).
_DEPLOY_BUTTON_HIDE_CSS: Final = """
<style>
.stAppDeployButton, .stDeployButton { display: none !important; }
</style>
"""

# Injected next to the appearance control. A one-shot `theme` query param
# carries the user's choice to the client, which applies it to localStorage and
# reloads once; afterwards the param is dropped so the native menu stays in
# sync. Also installs the "t" keyboard shortcut to toggle Light/Dark.
_THEME_TOGGLE_JS_TEMPLATE: Final = """
<script>
(function () {
  var topWin = window.top || window;
  var key = "stActiveTheme-{pathname}-v1".replace("{pathname}", topWin.location.pathname);
  var markerKey = "mwThemeApplied";
  var desiredParam = __DESIRED_PARAM__;
  var desiredStr = null;
  if (desiredParam === "light") { desiredStr = JSON.stringify({ name: "Light" }); }
  else if (desiredParam === "dark") { desiredStr = JSON.stringify({ name: "Dark" }); }
  var want = desiredStr === null ? "system" : desiredStr;

  function dropParam() {
    try {
      var url = new URL(topWin.location.href);
      url.searchParams.delete("__QUERY_PARAM__");
      topWin.history.replaceState(null, "", url.toString());
    } catch (e) {}
  }

  if (desiredParam) {
    var current = null;
    var applied = null;
    try { current = topWin.localStorage.getItem(key); } catch (e) {}
    try { applied = topWin.localStorage.getItem(markerKey); } catch (e) {}
    if (current !== desiredStr || applied !== want) {
      // Apply once: write the theme key + the applied marker, clean the one-shot
      // query param BEFORE reloading (so the reloaded page has a clean URL),
      // then reload a single time. The marker prevents any reload loop.
      try {
        if (desiredStr === null) { topWin.localStorage.removeItem(key); }
        else { topWin.localStorage.setItem(key, desiredStr); }
        topWin.localStorage.setItem(markerKey, want);
        dropParam();
        topWin.location.reload();
      } catch (e) {}
      return;
    }
    dropParam();
  }

  try {
    if (!topWin.__musicWorkbenchThemeShortcut) {
      topWin.__musicWorkbenchThemeShortcut = true;
      topWin.document.addEventListener("keydown", function (e) {
        if (e.key.toLowerCase() !== "t" || e.ctrlKey || e.metaKey || e.altKey) { return; }
        var target = e.target;
        if (target && (target.tagName === "INPUT" || target.tagName === "TEXTAREA" ||
            target.isContentEditable)) { return; }
        var cur = null;
        try { cur = topWin.localStorage.getItem(key); } catch (err) {}
        var name = null;
        try { name = cur ? JSON.parse(cur).name : null; } catch (err) {}
        var next;
        if (name === "Dark") { next = "Light"; }
        else if (name === "Light") { next = "Dark"; }
        else if (topWin.matchMedia &&
            topWin.matchMedia("(prefers-color-scheme: dark)").matches) { next = "Light"; }
        else { next = "Dark"; }
        try {
          var str = JSON.stringify({ name: next });
          topWin.localStorage.setItem(key, str);
          topWin.localStorage.setItem(markerKey, str);
          topWin.location.reload();
        } catch (err) {}
      });
    }
  } catch (e) {}
})();
</script>
"""


def inject_ui_tweaks() -> None:
    """
    Hide the local-dev "Deploy" button from the top-right toolbar.

    Returns
    -------
    None
    """
    st.markdown(_DEPLOY_BUTTON_HIDE_CSS, unsafe_allow_html=True)


def _on_theme_mode_change() -> None:
    """Forward the appearance choice to the one-shot `theme` query param."""
    mode = st.session_state.get(SESSION_KEY_THEME_MODE, "System")
    st.query_params[QUERY_PARAM_THEME] = str(mode).lower()


def _theme_toggle_script() -> str:
    """
    Build the JS injected next to the appearance control.

    Returns
    -------
    str
        HTML/JS payload for streamlit.components.v1.html.
    """
    desired_param = st.query_params.get(QUERY_PARAM_THEME)
    script = _THEME_TOGGLE_JS_TEMPLATE.replace("__DESIRED_PARAM__", json.dumps(desired_param))
    return script.replace("__QUERY_PARAM__", QUERY_PARAM_THEME)


def render_theme_toggle() -> None:
    """
    Render the appearance control (System / Light / Dark) and its sync script.

    Must be called inside the sidebar. The choice is applied through the
    `theme` query param so it is pushed to localStorage only once.

    Returns
    -------
    None
    """
    st.caption("Appearance")
    st.segmented_control(
        "Theme",
        options=list(THEME_MODES),
        default="System",
        key=SESSION_KEY_THEME_MODE,
        on_change=_on_theme_mode_change,
        label_visibility="collapsed",
        help="Switch between the cyberpunk light and dark themes. Keyboard shortcut: T.",
    )
    components.html(_theme_toggle_script(), height=0)
