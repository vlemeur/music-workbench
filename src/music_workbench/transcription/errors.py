"""Typed errors for transcription backends, with guided UX messages."""

from __future__ import annotations


class TranscriptionError(Exception):
    """Base class for all transcription backend errors."""


class BackendUnavailableError(TranscriptionError):
    """The backend's optional dependency is not installed."""


class GatedModelError(TranscriptionError):
    """The model is gated and cannot be downloaded (missing/invalid token)."""


# --- MuScriptor-specific, distinct so the UI can tailor the guidance ---

MUSCRIPTOR_SETUP_STEPS = (
    "1. Accept the license at https://huggingface.co/MuScriptor/muscriptor-{model} "
    "(access is granted automatically).\n"
    "2. Put HF_TOKEN in .env (copy .env.example) or export it — read token from "
    "https://huggingface.co/settings/tokens\n"
    "3. Relaunch: uv run python scripts/muscriptor_smoke.py"
)


class MuscriptorNotInstalledError(BackendUnavailableError):
    """The muscriptor extra is not installed."""

    def __init__(self, model: str = "medium") -> None:
        super().__init__(
            "The 'muscriptor' extra is not installed.\n"
            "Install it with: uv sync --locked --extra muscriptor\n"
            "(or run `just setup`, which installs the extra by default)."
        )
        self.model = model


class MuscriptorTokenMissingError(GatedModelError):
    """No HF_TOKEN available — raised BEFORE any download attempt."""

    def __init__(self, model: str = "medium") -> None:
        super().__init__(
            f"HF_TOKEN is not set: cannot download the gated model "
            f"MuScriptor/muscriptor-{model}, and no download was attempted.\n"
            + MUSCRIPTOR_SETUP_STEPS.format(model=model)
        )
        self.model = model


class MuscriptorGatedError(GatedModelError):
    """The hub rejected the download (401/403 / gated repo)."""

    def __init__(self, model: str = "medium", cause: str = "") -> None:
        super().__init__(
            f"HuggingFace refused the download of MuScriptor/muscriptor-{model} "
            f"(gated repo, token missing or not approved).\n"
            + MUSCRIPTOR_SETUP_STEPS.format(model=model)
            + (f"\nUnderlying error: {cause}" if cause else "")
        )
        self.model = model
