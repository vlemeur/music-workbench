"""Render aggregate results into the markdown bench doc (between markers).

The doc (docs/bench/separation.md) keeps its methodology prose; only the
fenced region between ``BENCH-RESULTS:START`` / ``BENCH-RESULTS:END`` is
rewritten from the cached aggregates, so reruns update the table in place.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from music_workbench.bench.stem_mapping import KEYS_BONUS, MOISESDB_REF_STEMS

RESULTS_START = "<!-- BENCH-RESULTS:START -->"
RESULTS_END = "<!-- BENCH-RESULTS:END -->"


def _fmt(value: float | None) -> str:
    if value is None or not math.isfinite(value):
        return "N/A"
    return f"{value:.2f}"


def render_results_markdown(aggregates: dict[str, dict[str, Any]]) -> str:
    """Markdown tables for the aggregate dict produced by separation.aggregate_model."""
    lines = [
        "| model | "
        + " | ".join(MOISESDB_REF_STEMS)
        + " | macro mean | N (macro, MoisesDB) | N cells | mean RTF |",
        # columns: model + stems + macro + N macro + N cells + RTF
        "|" + "---|" * (1 + len(MOISESDB_REF_STEMS) + 4),
    ]
    for model_id, agg in aggregates.items():
        cells = [model_id]
        for stem in MOISESDB_REF_STEMS:
            stem_agg = agg.get("per_stem", {}).get(stem, {})
            cells.append(_fmt(stem_agg.get("mean")))
        macro = agg.get("macro_mean_comparable_stems", {})
        cells.append(_fmt(macro.get("mean")))
        # A model run only on MAESTRO has no MoisesDB stems: say it in the row.
        if macro.get("n") == 0:
            cells.append("N/A (MAESTRO only)")
        else:
            cells.append(str(macro.get("n", 0)))
        cells.append(str(agg.get("n_excerpts", 0)))
        cells.append(_fmt(agg.get("rtf", {}).get("mean")))
        lines.append("| " + " | ".join(cells) + " |")
    lines += [
        "",
        "N/A = the model has no honest counterpart for that reference stem "
        "(see the mapping table in this doc); the macro mean is computed over "
        "comparable stems only, per excerpt then over excerpts.",
    ]
    keys = [
        agg.get("keys_bonus_vs_piano", {})
        for model_id, agg in aggregates.items()
        if model_id == KEYS_BONUS["model_id"]
    ]
    if keys and keys[0].get("n"):
        lines += [
            "",
            f"Bonus — `{KEYS_BONUS['model_stem']}` stem of {KEYS_BONUS['model_id']} vs the "
            f"`{KEYS_BONUS['reference_stem']}` reference on MAESTRO piano-solo excerpts "
            f"(reference = the mixture itself): mean {_fmt(keys[0]['mean'])} dB, "
            f"median {_fmt(keys[0]['median'])} dB, N={keys[0]['n']}.",
        ]
    return "\n".join(lines)


def update_doc(doc_path: Path, aggregates: dict[str, dict[str, Any]]) -> None:
    """Replace the marked results region of ``doc_path`` with fresh tables."""
    text = doc_path.read_text(encoding="utf-8")
    # Blank lines around the table are required: directly after an HTML
    # comment, CommonMark does not parse the pipes as a table.
    # A lead-in sentence between the marker and the table: some renderers
    # glue an HTML comment to the following block and fail to parse the table.
    block = (
        f"{RESULTS_START}\n\n"
        "Auto-generated from `.workspace/bench/aggregates/` — do not edit by hand.\n\n"
        f"{render_results_markdown(aggregates)}\n\n{RESULTS_END}"
    )
    if RESULTS_START in text and RESULTS_END in text:
        before, rest = text.split(RESULTS_START, 1)
        _old, after = rest.split(RESULTS_END, 1)
        doc_path.write_text(before + block + after, encoding="utf-8")
    else:
        doc_path.write_text(text.rstrip("\n") + "\n\n" + block + "\n", encoding="utf-8")
