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


def _per_dataset_variant_lines(
    aggregates: dict[str, dict[str, Any]],
    metric_keys: tuple[str, ...],
    variant_fields: int,
) -> list[str]:
    """Per-dataset breakdown, one line per dataset x variant (model/input/...).

    The variant is part of the row, never aggregated silently: a per-dataset
    number without its model/input columns would contradict the main table.
    """
    variant_labels = ["model", "input", "conditioning"][:variant_fields]
    header = (
        "| dataset | " + " | ".join(variant_labels) + " | " + " | ".join(metric_keys) + " | N |"
    )
    lines = [
        "",
        "Per dataset, one line per dataset x variant (URMP = body, MAESTRO = control; N explicit):",
        "",
        header,
        "|" + "---|" * (len(variant_labels) + len(metric_keys) + 2),
    ]
    for key, agg in aggregates.items():
        parts = key.rsplit("--", 1)
        model_id = parts[0]
        variant = parts[1] if len(parts) == 2 else ""
        vparts = variant.split("-", 1)
        vcells = [model_id] if variant_fields >= 1 else []
        if variant_fields >= 2:
            vcells.append(vparts[0])
        if variant_fields >= 3 and len(vparts) == 2:
            vcells.append(vparts[1])
        for dataset, dm in agg.get("per_dataset", {}).items():
            cells = [dataset] + vcells
            cells += [_fmt(dm.get(k, {}).get("mean")) for k in metric_keys]
            cells.append(str(dm.get("n_excerpts", 0)))
            lines.append("| " + " | ".join(cells) + " |")
    return lines


def render_transcription_markdown(aggregates: dict[str, dict[str, Any]]) -> str:
    """Table for transcription aggregates keyed ``"<model>--<input>-<cond>"``."""
    f1_keys = ("onset_f1", "offset_f1", "frame_f1", "multi_f1")
    lines = [
        "| model | input | conditioning | onset F1 | offset F1 | frame F1 | multi F1 | N |",
        "|" + "---|" * 8,
    ]
    for key, agg in aggregates.items():
        model_id, variant = key.rsplit("--", 1)
        input_kind, conditioning = variant.split("-", 1)
        m = agg.get("metrics", {})
        cells = [model_id, input_kind, conditioning]
        cells += [_fmt(m.get(k, {}).get("mean")) for k in f1_keys]
        cells.append(str(agg.get("n_excerpts", 0)))
        lines.append("| " + " | ".join(cells) + " |")
    lines += [
        "",
        "N = total excerpts scored (URMP body + MAESTRO control; MoisesDB is "
        "N/A-GT). multi F1 is N/A for backends without instrument identity "
        "(Basic Pitch).",
    ]
    lines += _per_dataset_variant_lines(aggregates, f1_keys, variant_fields=3)
    return "\n".join(lines)


def render_chords_markdown(aggregates: dict[str, dict[str, Any]]) -> str:
    """Table for chord aggregates keyed ``"<backend>--<input>"``."""
    csr_keys = ("csr_exact", "csr_majmin", "csr_mirex")
    lines = [
        "| backend | input | CSR Exact | CSR MajMin | CSR Mirex | N |",
        "|" + "---|" * 6,
    ]
    for key, agg in aggregates.items():
        model_id, variant = key.rsplit("--", 1)
        m = agg.get("metrics", {})
        cells = [model_id, variant]
        cells += [_fmt(m.get(k, {}).get("mean")) for k in csr_keys]
        cells.append(str(agg.get("n_excerpts", 0)))
        lines.append("| " + " | ".join(cells) + " |")
    lines += [
        "",
        "N = total excerpts scored. CSR is mir_eval.chord with standard segment-majority sampling.",
    ]
    lines += _per_dataset_variant_lines(aggregates, csr_keys, variant_fields=2)
    return "\n".join(lines)


def render_app_separator_markdown(check: dict[str, Any]) -> str:
    """Mini-table for the app-separator check (SDR of the 6-stem 'other'
    stem vs each URMP oracle stem, on a few excerpts only — a quantified
    limitation, not a matrix column)."""
    lines = [
        "",
        "App-separator check (quantified limitation, NOT a matrix column): SDR in dB "
        f"of the `{check.get('model_id', 'bs_roformer_6stem')}` `other` stem vs each "
        "URMP oracle stem (the real isolated recording). Low/negative SDR = the "
        "current pipeline does not isolate chamber instruments (they land in the "
        "residual `other`); the oracle-stem matrix rows above are the ceiling.",
        "",
        "| excerpt | track | instrument | SDR other-vs-oracle (dB) |",
        "|---|---|---|---|",
    ]
    for excerpt_id, rows in check.get("per_excerpt", {}).items():
        for r in rows:
            lines.append(
                f"| {excerpt_id} | {r['track_n']} | {r['instrument']} | {r['sdr_db']:.2f} |"
            )
    return "\n".join(lines)


def render_probe_markdown(aggregates: dict[str, dict[str, Any]]) -> str:
    """IDMT rich-GT probe table: CSR on full rich labels + per-quality
    breakdown + emitted-label richness, per backend."""
    qualities = ("maj", "min", "7", "maj7", "min7", "min7b5", "power", "other", "N")
    lines = [
        "| backend | CSR Exact (rich) | CSR MajMin | CSR Mirex | "
        + " | ".join(qualities)
        + " | unique labels est | N wavs |",
        "|" + "---|" * (4 + len(qualities) + 2),
    ]
    for model_id, agg in aggregates.items():
        c = agg.get("csr_mean", {})
        pq = agg.get("per_quality_exact", {})
        cells = [
            model_id,
            _fmt(c.get("csr_exact")),
            _fmt(c.get("csr_majmin")),
            _fmt(c.get("csr_mirex")),
        ]
        cells += [_fmt(pq.get(q)) for q in qualities]
        cells += [str(agg.get("unique_labels_est", 0)), str(agg.get("n_wavs", 0))]
        lines.append("| " + " | ".join(cells) + " |")
    lines += [
        "",
        "IDMT-SMT-CHORDS (Zenodo 7544213, CC BY-NC-ND 4.0, MIDI-synthesized audio — "
        "documented caveat): rich human-reference GT (maj/min/maj7/min7/7/min7b5/"
        "power + inversions). CSR Exact here is on FULL rich labels (sanitized). "
        "The per-quality columns are Exact accuracy within each quality class; "
        '"unique labels est" is the emitted-vocabulary richness.',
    ]
    return "\n".join(lines)


def update_doc_block(doc_path: Path, markdown: str) -> None:
    """Replace the marked results region of ``doc_path`` with ``markdown``."""
    text = doc_path.read_text(encoding="utf-8")
    # Blank lines around the table are required: directly after an HTML
    # comment, CommonMark does not parse the pipes as a table.
    # A lead-in sentence between the marker and the table: some renderers
    # glue an HTML comment to the following block and fail to parse the table.
    block = (
        f"{RESULTS_START}\n\n"
        "Auto-generated from `.workspace/bench/aggregates/` — do not edit by hand.\n\n"
        f"{markdown}\n\n{RESULTS_END}"
    )
    if RESULTS_START in text and RESULTS_END in text:
        before, rest = text.split(RESULTS_START, 1)
        _old, after = rest.split(RESULTS_END, 1)
        doc_path.write_text(before + block + after, encoding="utf-8")
    else:
        doc_path.write_text(text.rstrip("\n") + "\n\n" + block + "\n", encoding="utf-8")


def update_doc(doc_path: Path, aggregates: dict[str, dict[str, Any]]) -> None:
    """Replace the marked results region of ``doc_path`` with fresh tables."""
    update_doc_block(doc_path, render_results_markdown(aggregates))
