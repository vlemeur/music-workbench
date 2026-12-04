"""Regenerate the bench figures (docs/bench/img/*.png) from the cached results.

Light, local-only: reads `.workspace/bench/results/separation/` (JSON cells
written by `just bench-separation`) and draws a boxplot of per-excerpt SDR by
stem for the app-candidate models. No dataset, no model, no network.

    uv run python scripts/bench_plot.py            # all figures
    just bench-plots
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

RESULTS_DIR = Path(".workspace/bench/results/separation")
IMG_DIR = Path("docs/bench/img")

# App-candidate separation models drawn on the SDR figure (others stay in the
# markdown tables only).
PLOT_MODELS: tuple[str, ...] = ("bs_roformer_6stem", "demucs_v4", "demucs_v4_6s")
STEM_ORDER: tuple[str, ...] = ("vocals", "drums", "bass", "guitar", "piano", "other")


def load_sdr_cells(model_id: str) -> dict[str, list[float]]:
    """{stem: [SDR per excerpt]} from one model's cached result cells."""
    by_stem: dict[str, list[float]] = {}
    for cell in sorted(RESULTS_DIR.glob(f"{model_id}/**/*.json")):
        payload = json.loads(cell.read_text(encoding="utf-8"))
        for stem, sdr in payload.get("sdr", {}).items():
            if isinstance(sdr, (int, float)):
                by_stem.setdefault(stem, []).append(float(sdr))
    return by_stem


def plot_sdr_by_stem(out_path: Path, models: tuple[str, ...]) -> None:
    stems = [s for s in STEM_ORDER if any(s in load_sdr_cells(m) for m in models)]
    data: dict[str, dict[str, list[float]]] = {m: load_sdr_cells(m) for m in models}
    n_models = len(models)
    cmap = plt.get_cmap("tab10")
    fig, ax = plt.subplots(figsize=(11, 5.5))
    width = 0.8 / max(n_models, 1)
    for i, stem in enumerate(stems):
        for j, model in enumerate(models):
            values = data[model].get(stem, [])
            if not values:
                continue
            box = ax.boxplot(
                [values],
                positions=[i + (j - (n_models - 1) / 2) * width],
                widths=width * 0.9,
                showfliers=True,
                patch_artist=True,
            )
            for patch in box["boxes"]:
                patch.set_facecolor(cmap(j))
                patch.set_alpha(0.7)
    ax.set_xticks(range(len(stems)))
    ax.set_xticklabels(stems)
    ax.set_ylabel("SDR (dB) per excerpt")
    ax.set_title("Separation decision bench — SDR by stem (N=22: 12 MoisesDB + 10 MAESTRO)")
    handles = [plt.Line2D([0], [0], color=cmap(j), label=m) for j, m in enumerate(models)]
    ax.legend(handles=handles, title="model", loc="lower left")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"wrote {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--models", default=",".join(PLOT_MODELS))
    parser.add_argument("--out", type=Path, default=IMG_DIR / "sdr_by_stem.png")
    args = parser.parse_args()
    models = tuple(m for m in args.models.split(",") if m)
    if not RESULTS_DIR.exists():
        raise SystemExit(
            f"no cached separation results under {RESULTS_DIR} — run `just bench-separation` first"
        )
    plot_sdr_by_stem(args.out, models)


if __name__ == "__main__":
    main()
