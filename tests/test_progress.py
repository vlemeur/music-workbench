"""Unit tests for the mandatory progress protocol (music_workbench.progress)."""

from __future__ import annotations

from music_workbench.progress import ProgressReporter, clamp_fraction, print_progress


def test_clamp_fraction_bounds() -> None:
    assert clamp_fraction(-0.5) == 0.0
    assert clamp_fraction(1.5) == 1.0
    assert clamp_fraction(0.42) == 0.42
    assert clamp_fraction(float("nan")) == 0.0
    assert clamp_fraction(float("inf")) == 1.0


def test_reporter_clamps_and_finishes_at_1() -> None:
    calls: list[tuple[float, str]] = []
    reporter = ProgressReporter(lambda f, m: calls.append((f, m)))
    reporter.report(2.0, "over")
    reporter.report(0.5, "half")
    reporter.finish("done")
    assert [f for f, _ in calls] == [1.0, 0.5, 1.0]
    assert calls[-1] == (1.0, "done")


def test_print_progress_handles_terminal(capsys) -> None:
    print_progress(1.0, "fin")
    out = capsys.readouterr().out
    assert "100.0%" in out and out.endswith("\n")
