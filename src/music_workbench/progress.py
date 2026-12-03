"""Common progress-reporting protocol — mandatory for every long-running operation.

All pipeline entry points (separation, chords, transcription, score) take a
required ``progress: ProgressCallback`` keyword. A callback receives
``(fraction, message)`` where ``fraction`` is in [0, 1] (0 = started,
1 = finished) and ``message`` is a short human-readable status. Callers in the
UI map it to ``st.progress``; scripts can use :func:`print_progress`.
"""

from __future__ import annotations

import math
from collections.abc import Callable

# (fraction in [0, 1], status message)
ProgressCallback = Callable[[float, str], None]


def clamp_fraction(fraction: float) -> float:
    """Clamp to [0, 1]; NaN counts as 0, infinities as their bound."""
    if math.isnan(fraction):
        return 0.0
    return min(max(fraction, 0.0), 1.0)


class ProgressReporter:
    """Thin wrapper around a ProgressCallback: clamps fractions, tracks the last value.

    ``finish()`` guarantees a terminal 1.0 report even if the operation never
    reached it explicitly (the UI bar must always complete).
    """

    def __init__(self, callback: ProgressCallback) -> None:
        self._callback = callback
        self.last_fraction = 0.0

    def report(self, fraction: float, message: str = "") -> None:
        self.last_fraction = clamp_fraction(fraction)
        self._callback(self.last_fraction, message)

    def finish(self, message: str = "Terminé") -> None:
        self.last_fraction = 1.0
        self._callback(1.0, message)


def print_progress(fraction: float, message: str = "") -> None:
    """Ready-made ProgressCallback for CLI scripts (single updating line)."""
    label = f" {message}" if message else ""
    print(f"\r{clamp_fraction(fraction):6.1%}{label}", end="", flush=True)
    if fraction >= 1.0:
        print()
