"""Load the git-ignored repo ``.env`` (dotenv), used for secrets like HF_TOKEN.

An exported environment variable always wins over the file (``override=False``);
an empty value in the file counts as unset. dotenv is an optional extra, so the
import is lazy: without it, ``load_repo_dotenv`` is a no-op and only the real
environment is used.
"""

from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent


def load_repo_dotenv() -> bool:
    """Load ``<repo>/.env`` if present; return True when a value was loaded.

    An already-exported variable takes precedence (override=False); an empty
    file value is dropped so it counts as unset.
    """
    try:
        import importlib

        dotenv_mod = importlib.import_module("dotenv")
    except ModuleNotFoundError:
        return False
    loaded = dotenv_mod.load_dotenv(dotenv_path=REPO_ROOT / ".env", override=False)
    if "HF_TOKEN" in os.environ and not os.environ["HF_TOKEN"]:
        os.environ.pop("HF_TOKEN")  # an empty .env value counts as unset
    return bool(loaded)
