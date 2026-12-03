"""Benchmark all separation models on a persisted MoisesDB excerpt.

Run it yourself (heavy compute, never from an agent session):

    just bench-stems                # 60 s excerpt, all models, device auto (MPS on macOS)
    just bench-stems --seconds 30
    just bench-stems --models htdemucs_6s,mvsep_bs_roformer_6stem
    just bench-stems --write-excerpt   # (re)generate the persisted excerpt files

Excerpt: bench/moisesdb_excerpt/*.flac + provenance.json (persisted, lossless;
WAV is git-ignored repo-wide, FLAC is not). If the excerpt is missing, it is
cut on the fly from .cache/moisesdb/moisesdb_v0.1/<TRACK_ID> into .cache/bench/
(git-ignored) — use --write-excerpt to persist it into bench/.

For each model (Demucs htdemucs / htdemucs_ft / htdemucs_6s, vendored
BS-RoFormer 4-stem and 6-stem MVSep) the script separates the excerpt, then
reports SDR per stem vs the MoisesDB ground truth (museval, BSS Eval v4) plus
wall time and real-time factor. "other" reference is the residual of the mix
minus the named stems. The piano SDR is highlighted (it matters most here).

Output: a markdown table on stdout + docs/bench/bench_stems_moisesdb.json.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from music_workbench.progress import print_progress  # noqa: E402
from music_workbench.separation import run_split  # noqa: E402

# MoisesDB v0.1 track used for the bench: "The Best In Me" (Firefly, bossa nova),
# 233 s stereo 44.1 kHz, stems bass/drums/guitar/percussion/piano/vocals.
TRACK_ID = "0e0d57cd-8662-4091-86d4-ed3e35d04ef6"
MOISESDB_ROOT = Path(".cache") / "moisesdb" / "moisesdb_v0.1"
EXCERPT_DIR = Path("bench") / "moisesdb_excerpt"  # persisted (FLAC)
CACHE_EXCERPT_DIR = Path(".cache") / "bench" / "moisesdb_excerpt"  # git-ignored fallback
REPORT_PATH = Path("docs") / "bench" / "bench_stems_moisesdb.json"

NAMED_STEMS: tuple[str, ...] = ("vocals", "drums", "bass", "guitar", "piano")

# model id -> (backend, model name for run_split, stems produced)
MODELS: dict[str, tuple[str, str, tuple[str, ...]]] = {
    "htdemucs": ("demucs", "htdemucs", ("vocals", "drums", "bass", "other")),
    "htdemucs_ft": ("demucs", "htdemucs_ft", ("vocals", "drums", "bass", "other")),
    "htdemucs_6s": (
        "demucs",
        "htdemucs_6s",
        ("vocals", "drums", "bass", "other", "guitar", "piano"),
    ),
    "bs_roformer_4stem": (
        "bs-roformer",
        "bs_roformer_4stem_musdb18",
        ("vocals", "drums", "bass", "other"),
    ),
    "bs_roformer_6stem": (
        "bs-roformer",
        "mvsep_bs_roformer_6stem",
        ("vocals", "drums", "bass", "other", "guitar", "piano"),
    ),
}
DEFAULT_MODELS: tuple[str, ...] = tuple(MODELS)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 22), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_stem(track_dir: Path, stem: str) -> tuple[np.ndarray, int]:
    """Sum all track files of a MoisesDB stem dir -> (samples, sample_rate)."""
    stem_dir = track_dir / stem
    total: np.ndarray | None = None
    sample_rate = 0
    for wav in sorted(stem_dir.glob("*.wav")):
        data, sr = sf.read(str(wav), dtype="float32", always_2d=True)
        sample_rate = sr
        total = data if total is None else total + data
    if total is None:
        raise FileNotFoundError(f"No wav files in {stem_dir}")
    return total, sample_rate


def ensure_excerpt(
    seconds: float,
    start_s: float | None = None,
    write_persisted: bool = False,
) -> tuple[Path, dict[str, Any]]:
    """Return the excerpt dir (persisted bench/ if present, else .cache/bench/).

    The excerpt is cut from the middle of the track by default. With
    ``write_persisted``, (re)generate the FLAC files under bench/moisesdb_excerpt/.
    """
    persisted = EXCERPT_DIR / "provenance.json"
    if persisted.exists() and not write_persisted:
        meta = json.loads(persisted.read_text(encoding="utf-8"))
        if meta["seconds"] == seconds:
            return EXCERPT_DIR, meta

    track_dir = MOISESDB_ROOT / TRACK_ID
    mixture_path = track_dir / "mixture.wav"
    if not mixture_path.exists():
        raise SystemExit(
            f"MoisesDB track not found at {mixture_path}. Download it first "
            "(scripts/fetch_moisesdb.py), or place the excerpt under "
            f"{EXCERPT_DIR}/ with a provenance.json."
        )

    mixture, sr = sf.read(str(mixture_path), dtype="float32", always_2d=True)
    duration_s = mixture.shape[0] / sr
    seconds = min(seconds, duration_s)
    if start_s is None:
        start_s = max(0.0, (duration_s - seconds) / 2)
    i0, i1 = int(start_s * sr), int((start_s + seconds) * sr)

    data_json = json.loads((track_dir / "data.json").read_text(encoding="utf-8"))
    meta = {
        "track_id": TRACK_ID,
        "song": data_json.get("song"),
        "artist": data_json.get("artist"),
        "genre": data_json.get("genre"),
        "source": str(mixture_path),
        "source_sha256": _sha256(mixture_path),
        "sample_rate": sr,
        "start_s": start_s,
        "seconds": seconds,
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
    }

    target = EXCERPT_DIR if write_persisted else CACHE_EXCERPT_DIR
    target.mkdir(parents=True, exist_ok=True)
    sf.write(str(target / "mixture.flac"), mixture[i0:i1], sr, format="FLAC")
    refs: dict[str, np.ndarray] = {}
    for stem in NAMED_STEMS:
        ref, _ = _read_stem(track_dir, stem)
        refs[stem] = ref[i0:i1]
        sf.write(str(target / f"{stem}.flac"), ref[i0:i1], sr, format="FLAC")
    (target / "provenance.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return target, meta


def _sdr_db(ref: np.ndarray, est: np.ndarray) -> float:
    import museval  # ty: ignore[unresolved-import]  # provided via `uv run --with museval`

    n = min(ref.shape[0], est.shape[0])
    ch = min(ref.shape[1], est.shape[1])
    sdr, _sir, _sar, _perm = museval.metrics.bss_eval_sources(
        ref[:n, :ch][None, ...], est[:n, :ch][None, ...]
    )
    values = np.asarray(sdr, dtype=np.float64).ravel()
    values = values[np.isfinite(values)]
    return float(np.mean(values)) if values.size else float("nan")


def run_model(model_id: str, wav_path: Path, out_root: Path, device: str) -> tuple[Path, float]:
    backend, model_name, _stems = MODELS[model_id]
    start = time.perf_counter()
    stem_dir = run_split(
        audio_path=wav_path,
        output_dir=out_root / model_id,
        model=model_name,
        backend=backend,
        device=device,
        progress=print_progress,
    )
    elapsed = time.perf_counter() - start
    if stem_dir is None:
        raise RuntimeError(
            f"{model_id}: separation failed (missing checkpoint? run "
            "uv run scripts/download_msst_checkpoints.py --accept-unknown-license)"
        )
    return stem_dir, elapsed


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--seconds", type=float, default=60.0, help="Excerpt length (default 60 s)."
    )
    parser.add_argument(
        "--start", type=float, default=None, help="Excerpt start (default: middle)."
    )
    parser.add_argument(
        "--models", default=",".join(DEFAULT_MODELS), help="Comma-separated model ids."
    )
    parser.add_argument("--device", default="auto", help="auto | cpu | mps | cuda (default auto).")
    parser.add_argument(
        "--write-excerpt",
        action="store_true",
        help="(Re)generate the persisted excerpt under bench/moisesdb_excerpt/.",
    )
    args = parser.parse_args()

    unknown = [m for m in args.models.split(",") if m not in MODELS]
    if unknown:
        raise SystemExit(f"Unknown models {unknown}; available: {list(MODELS)}")

    excerpt_dir, meta = ensure_excerpt(
        args.seconds, start_s=args.start, write_persisted=args.write_excerpt
    )
    print(
        f"Excerpt: {excerpt_dir} ({meta['seconds']:.0f} s @ {meta['start_s']:.1f} s of "
        f"'{meta['song']}' by {meta['artist']}, track {meta['track_id']})"
    )

    mix, sr = sf.read(str(excerpt_dir / "mixture.flac"), dtype="float32", always_2d=True)
    refs = {
        stem: sf.read(str(excerpt_dir / f"{stem}.flac"), dtype="float32", always_2d=True)[0]
        for stem in NAMED_STEMS
    }

    rows: list[dict[str, Any]] = []
    for model_id in args.models.split(","):
        _backend, _name, stems = MODELS[model_id]
        stem_dir, elapsed = run_model(
            model_id, excerpt_dir / "mixture.flac", Path(".cache/bench/stems"), args.device
        )
        sdr: dict[str, float] = {}
        for stem in stems:
            est, _ = sf.read(str(stem_dir / f"{stem}.wav"), dtype="float32", always_2d=True)
            if stem == "other":
                named = [s for s in stems if s != "other"]
                ref = mix - sum(refs[s] for s in named if s in refs)
            else:
                ref = refs[stem]
            sdr[stem] = _sdr_db(ref, est)
        mean_sdr = float(np.mean([v for v in sdr.values() if np.isfinite(v)]))
        rtf = elapsed / meta["seconds"]
        rows.append(
            {
                "model": model_id,
                "sdr": sdr,
                "mean_sdr": mean_sdr,
                "wall_s": round(elapsed, 1),
                "rtf": round(rtf, 3),
            }
        )
        print(f"[{model_id}] wall {elapsed:.1f} s, RTF {rtf:.3f}x, mean SDR {mean_sdr:.2f} dB")

    # Markdown table — piano SDR highlighted (it is the stem that matters most here).
    cols = ["model", "vocals", "drums", "bass", "guitar", "**piano**", "other", "mean", "RTF"]
    print("\n| " + " | ".join(cols) + " |")
    print("|" + "---|" * len(cols))
    for row in rows:
        cells = [row["model"]]
        for stem in ("vocals", "drums", "bass", "guitar", "piano", "other"):
            v = row["sdr"].get(stem)
            cells.append("-" if v is None else f"{v:.2f}")
        cells.append(f"{row['mean_sdr']:.2f}")
        cells.append(f"{row['rtf']:.3f}")
        print("| " + " | ".join(cells) + " |")
    print(
        "\nPiano SDR per model: "
        + ", ".join(
            f"{row['model']}={row['sdr'].get('piano', float('nan')):.2f} dB" for row in rows
        )
    )

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(
        json.dumps({"excerpt": meta, "device": args.device, "results": rows}, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"\nReport written to {REPORT_PATH}")


if __name__ == "__main__":
    main()
