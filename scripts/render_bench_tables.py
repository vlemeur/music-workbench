"""Render the publishable markdown tables from benchmark results JSON.

Reads ``results/<kind>/results.json`` and writes ``results/<kind>/table.md``.
With no results yet (or ``--placeholder``), the table file keeps a placeholder
row so the README structure is stable before the first real run.

Usage:
    uv run python scripts/render_bench_tables.py            # both tables
    uv run python scripts/render_bench_tables.py separation
    uv run python scripts/render_bench_tables.py chords
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import cast

from music_workbench.chords.bench import RESULTS_DIR as CHORDS_RESULTS_DIR
from music_workbench.chords.bench import ChordRow, render_chord_table
from music_workbench.separation.bench import RESULTS_DIR as SEPARATION_RESULTS_DIR
from music_workbench.separation.bench import (
    SdrRow,
    load_results_json,
    render_separation_table,
)

KINDS = ("separation", "chords")


def _render_one(kind: str, results_dir: Path, force_placeholder: bool = False) -> Path:
    results_path = results_dir / "results.json"
    table_path = results_dir / "table.md"
    separation_rows: list[SdrRow] = []
    chord_rows: list[ChordRow] = []
    protocol_note = ""
    if results_path.exists() and not force_placeholder:
        payload = load_results_json(results_path)
        aggregated = payload.get("aggregated", [])
        if kind == "separation":
            separation_rows = cast("list[SdrRow]", aggregated)
        else:
            chord_rows = cast("list[ChordRow]", aggregated)
        protocol = payload.get("protocol", {})
        if isinstance(protocol, dict) and protocol.get("generated_at"):
            revision = str(protocol.get("git_revision", "?"))[:8]
            smoke = protocol.get("smoke")
            smoke_tag = " — SMOKE RUN (synthetic fixture, not publishable)" if smoke else ""
            protocol_note = f"Generated {protocol['generated_at']} (git {revision}){smoke_tag}."
    if kind == "separation":
        table = render_separation_table(separation_rows)
        header = "# Stem separation benchmark — SDR (dB) per model and stem\n\n"
    else:
        table = render_chord_table(chord_rows)
        header = "# Chord detection benchmark — CSR and frame accuracy\n\n"
    note = protocol_note or "Placeholder — run the benchmark to fill this table."
    table_path.parent.mkdir(parents=True, exist_ok=True)
    table_path.write_text(
        f'{header}> {note} Protocol: see the README "Benchmark" section.\n\n{table}',
        encoding="utf-8",
    )
    return table_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "kind",
        nargs="?",
        default="all",
        choices=[*KINDS, "all"],
        help="Which table to render (default: all).",
    )
    parser.add_argument(
        "--placeholder",
        action="store_true",
        help="Force placeholder tables even if results.json exists.",
    )
    args = parser.parse_args()

    kinds = KINDS if args.kind == "all" else (args.kind,)
    for kind in kinds:
        results_dir = SEPARATION_RESULTS_DIR if kind == "separation" else CHORDS_RESULTS_DIR
        table_path = _render_one(kind, results_dir, force_placeholder=args.placeholder)
        print(f"Wrote {table_path}")


if __name__ == "__main__":
    try:
        main()
    except (FileNotFoundError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(1)
