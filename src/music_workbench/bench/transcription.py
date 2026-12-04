"""Transcription bench task (mission C2): model x input x conditioning matrix.

Matrix over the SAME manifest as C1 (12 MoisesDB + 10 MAESTRO, 60 s excerpts):

    input        = mix | stem   (stem = the BS-RoFormer 6-stem output of the
                                excerpt's reference instrument, read from the
                                C1 cache — never re-separated here)
    conditioning = off | on     (on = STEM_TO_MT3_GROUPS for a stem input;
                                on MAESTRO mix, on = the GT keyboard groups)
    model        = basic-pitch-onnx | muscriptor-medium

Each (model, input, conditioning, excerpt) cell is cached under
.workspace/bench/results/transcription/ with the variant key
"<input>-<conditioning>" (cache.py), so a rerun resumes.

GT: MAESTRO MIDI only (bench/gt.py). MoisesDB v0.1 ships no MIDI, so MoisesDB
cells are N/A-GT and skipped (documented ECART in docs/bench/transcription.md).
Scoring: mir_eval.transcription, MuScriptor protocol (metrics.transcription_f1);
Basic Pitch has no instrument identity -> multi-F1 is N/A for it.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

from music_workbench.bench.cache import BenchCache
from music_workbench.bench.gt import (
    gt_summary,
    transcription_gt,
    urmp_track_notes,
    urmp_tracks,
)
from music_workbench.bench.manifest import Excerpt, Manifest
from music_workbench.bench.metrics import aggregate, transcription_f1
from music_workbench.bench.registry import EVAL_DATA_DIR, ModelSpec, get_model
from music_workbench.bench.separation import excerpt_dir
from music_workbench.progress import print_progress
from music_workbench.transcription.mapping import STEM_TO_MT3_GROUPS

# The 6-stem BS-RoFormer is the C1 winner and the app default: its stems are
# the "stem" input of this matrix. On the C1 manifest they are reused from the
# C1 cache; on URMP they are produced ONCE per excerpt (cached) — never
# re-separated per cell.
STEM_MODEL_ID = "bs_roformer_6stem"

INPUTS: tuple[str, ...] = ("mix", "stem")
CONDITIONS: tuple[str, ...] = ("off", "on")

# Reference stem per dataset: MAESTRO is piano solo -> "piano"; every URMP
# chamber instrument honestly lands in the residual "other" stem (see
# gt.URMP_INSTRUMENT_TO_STEM). MoisesDB has no MIDI GT -> N/A-GT, never scored.
REFERENCE_STEM_BY_DATASET: dict[str, str] = {
    "maestro": "piano",
    "urmp": "other",
    "moisesdb": "piano",
}

# On MAESTRO mix, conditioning "on" uses the GT keyboard groups (piano solo).
MAESTRO_MIX_CONDITIONING_GROUPS: tuple[str, ...] = STEM_TO_MT3_GROUPS["piano"]

F1_KEYS: tuple[str, ...] = ("onset_f1", "offset_f1", "frame_f1", "multi_f1")


def cached_stem_wav(
    excerpt: Excerpt,
    stem: str,
    cache: BenchCache,
    model_id: str = STEM_MODEL_ID,
    eval_root: Path = EVAL_DATA_DIR,
) -> Path:
    """Path of one C1-cached stem wav for this excerpt (never re-separates)."""
    model = get_model(model_id)
    path = (
        cache.stems_dir("separation", model_id, excerpt.id)
        / model.model_name
        / "mixture"
        / f"{stem}.wav"
    )
    if not path.exists():
        raise FileNotFoundError(
            f"Cached stem missing at {path}. Run `just bench-separation --models {model_id}` first."
        )
    return path


def ensure_stems(excerpt: Excerpt, cache: BenchCache, eval_root: Path = EVAL_DATA_DIR) -> None:
    """Produce the C1-model stems for one excerpt if not already cached.

    On the C1 manifest excerpts the stems come from the C1 cache (nothing to
    do); on URMP excerpts they are separated ONCE here and cached, so the
    {mix, stem} cells never re-separate.
    """
    stem = REFERENCE_STEM_BY_DATASET[excerpt.dataset]
    try:
        cached_stem_wav(excerpt, stem, cache, eval_root=eval_root)
        return
    except FileNotFoundError:
        pass
    from music_workbench.separation import run_split

    model = get_model(STEM_MODEL_ID)
    stem_dir = cache.stems_dir("separation", STEM_MODEL_ID, excerpt.id)
    print(f"[sep-once] {STEM_MODEL_ID} x {excerpt.id} (cached stem missing)")
    run_split(
        audio_path=excerpt_dir(excerpt, eval_root) / "mixture.wav",
        output_dir=stem_dir,
        model=model.model_name,
        backend=model.backend,
        device="auto",
        progress=print_progress,
    )


def gt_for_input(excerpt: Excerpt, input_kind: str, gt: list, track_n: int | None = None) -> list:
    """GT notes for one cell. mix = full GT; URMP oracle stem = the GT of that
    track only (aligned by construction); MAESTRO piano stem = keyboard groups."""
    if input_kind == "mix":
        return gt
    if excerpt.dataset == "urmp" and track_n is not None:
        return urmp_track_notes(excerpt, track_n, eval_root=EVAL_DATA_DIR)
    stem = REFERENCE_STEM_BY_DATASET[excerpt.dataset]
    return [n for n in gt if n.instrument in STEM_TO_MT3_GROUPS.get(stem, ())]


def cell_audio_and_conditioning(
    excerpt: Excerpt,
    input_kind: str,
    conditioning: str,
    cache: BenchCache,
    eval_root: Path = EVAL_DATA_DIR,
    track_n: int | None = None,
) -> tuple[Path, list[str] | None]:
    """(audio path, conditioning groups or None) for one cell.

    URMP stem input = the ORACLE stem of track ``track_n`` (the real isolated
    recording, windowed like the mix — mission C2c), not a separator output.
    Conditioning on = the MT3 group of that instrument (the inferred mapping).
    """
    if input_kind == "mix":
        audio = excerpt_dir(excerpt, eval_root) / "mixture.wav"
        if conditioning != "on":
            return audio, None
        if excerpt.dataset == "maestro":
            return audio, list(MAESTRO_MIX_CONDITIONING_GROUPS)
        if excerpt.dataset == "urmp":
            groups = sorted({t["mt3_group"] for t in urmp_tracks(excerpt, eval_root)})
            return audio, groups
        return audio, None
    if excerpt.dataset == "urmp":
        assert track_n is not None
        track = next(t for t in urmp_tracks(excerpt, eval_root) if t["n"] == track_n)
        if not track["has_stem"]:
            raise FileNotFoundError(
                f"oracle stem missing: {track['stem_wav']} — re-run "
                "scripts/download_eval_data.py --dataset urmp"
            )
        groups = [track["mt3_group"]] if conditioning == "on" else None
        return track["stem_wav"], groups
    stem = REFERENCE_STEM_BY_DATASET[excerpt.dataset]
    ensure_stems(excerpt, cache, eval_root)
    audio = cached_stem_wav(excerpt, stem, cache, eval_root=eval_root)
    groups = list(STEM_TO_MT3_GROUPS[stem]) if conditioning == "on" else None
    return audio, groups


def backend_for_model(model: ModelSpec):
    """Instantiate the app transcription backend named by the model entry."""
    if model.model_name.startswith("muscriptor:"):
        from music_workbench.transcription.muscriptor_backend import MuScriptorBackend

        return MuScriptorBackend(model.model_name.split(":", 1)[1])
    from music_workbench.transcription.registry import get_backend

    return get_backend(model.model_name)


def score_cell(
    model: ModelSpec,
    excerpt: Excerpt,
    input_kind: str,
    conditioning: str,
    cache: BenchCache,
    eval_root: Path = EVAL_DATA_DIR,
    track_n: int | None = None,
) -> dict[str, Any]:
    """Run one (model, input, conditioning, excerpt[, track]) cell and score it."""
    audio, groups = cell_audio_and_conditioning(
        excerpt, input_kind, conditioning, cache, eval_root, track_n
    )
    full_gt = transcription_gt(excerpt, eval_root)
    if full_gt is None:
        raise ValueError(f"No transcription GT for {excerpt.id} (MoisesDB has no MIDI)")
    gt = gt_for_input(excerpt, input_kind, full_gt, track_n)
    backend = backend_for_model(model)
    out_dir = cache.stems_dir("transcription", model.model_id, excerpt.id)
    start = time.perf_counter()
    result = backend.transcribe(
        audio, conditioning=groups, output_dir=out_dir, progress=print_progress
    )
    wall_s = time.perf_counter() - start
    scores = transcription_f1(gt, result.notes)
    payload: dict[str, Any] = {
        "dataset": excerpt.dataset,
        "input": input_kind,
        "conditioning": conditioning,
        "f1": scores,
        "n_ref_notes": len(gt),
        "n_est_notes": len(result.notes),
        "wall_s": round(wall_s, 1),
        **gt_summary(excerpt, eval_root),
    }
    if excerpt.dataset == "urmp" and track_n is not None:
        track = next(t for t in urmp_tracks(excerpt, eval_root) if t["n"] == track_n)
        payload["track_n"] = track_n
        payload["instrument"] = track["instrument"]
        payload["oracle_stem"] = True
    return payload


def app_separator_check(
    excerpts: list[Excerpt],
    cache: BenchCache,
    eval_root: Path = EVAL_DATA_DIR,
    model_id: str = STEM_MODEL_ID,
) -> dict[str, Any]:
    """Quantified limitation (mission C2c, mini-check on a few URMP excerpts):
    SDR of the app separator's "other" stem vs each URMP oracle stem.

    This is NOT a matrix column: it measures how far the current 6-stem
    pipeline is from isolating chamber instruments ("other" is the residual
    that absorbs them — see gt.URMP_INSTRUMENT_TO_STEM).
    """
    import soundfile as sf

    from music_workbench.bench.metrics import sdr_mireval_db

    out: dict[str, Any] = {"model_id": model_id, "per_excerpt": {}}
    for excerpt in excerpts:
        ensure_stems(excerpt, cache, eval_root)
        other = cached_stem_wav(excerpt, "other", cache, eval_root=eval_root)
        other_audio, _ = sf.read(str(other), dtype="float32", always_2d=True)
        rows = []
        for t in urmp_tracks(excerpt, eval_root):
            ref, _ = sf.read(str(t["stem_wav"]), dtype="float32", always_2d=True)
            n = min(ref.shape[0], other_audio.shape[0])
            ch = min(ref.shape[1], other_audio.shape[1])
            sdr = sdr_mireval_db(ref[:n, :ch], other_audio[:n, :ch])
            rows.append({"track_n": t["n"], "instrument": t["instrument"], "sdr_db": round(sdr, 2)})
        out["per_excerpt"][excerpt.id] = rows
    return out


def run_transcription_bench(
    manifest: Manifest,
    model_ids: list[str],
    cache: BenchCache | None = None,
    eval_root: Path = EVAL_DATA_DIR,
    skip_missing_gt: bool = True,
) -> dict[str, dict[str, Any]]:
    """Run the full matrix with resume; returns {(model, variant): aggregate}.

    URMP stem cells are per (excerpt, track): variant "stem-<n>-<cond>" carries
    the oracle stem of track n. MAESTRO stem cells use the C1-cached piano stem
    (variant "stem-<cond>").
    """
    cache = cache or BenchCache()
    aggregates: dict[str, dict[str, Any]] = {}
    for excerpt in manifest.excerpts:
        if skip_missing_gt and transcription_gt(excerpt, eval_root) is None:
            print(f"[skip] {excerpt.id}: no GT (MoisesDB v0.1 has none) -> N/A-GT")
            continue
        stem_tracks: list[int | None] = [None]
        if excerpt.dataset == "urmp":
            stem_tracks = [t["n"] for t in urmp_tracks(excerpt, eval_root)]
        for model_id in model_ids:
            model = get_model(model_id)
            for input_kind in INPUTS:
                for conditioning in CONDITIONS:
                    tracks = stem_tracks if input_kind == "stem" else [None]
                    for track_n in tracks:
                        variant = variant_name(input_kind, conditioning, track_n)
                        if cache.has("transcription", model.model_id, excerpt.id, variant):
                            continue
                        print(f"[run] {model.model_id} x {excerpt.id} x {variant}")
                        payload = score_cell(
                            model, excerpt, input_kind, conditioning, cache, eval_root, track_n
                        )
                        cache.store("transcription", model.model_id, excerpt.id, payload, variant)
    for model_id in model_ids:
        # aggregate per (model, input-cond) over ALL cached variants of that shape
        for input_kind in INPUTS:
            for conditioning in CONDITIONS:
                base = variant_name(input_kind, conditioning)
                results = [
                    r
                    for r in cache.iter_results("transcription", model_id, variant=None)
                    if r.get("input") == input_kind and r.get("conditioning") == conditioning
                ]
                agg = aggregate_results(results, model_id, base)
                cache.store_aggregate("transcription", f"{model_id}--{base}", agg)
                aggregates[f"{model_id}--{base}"] = agg
    return aggregates


def variant_name(input_kind: str, conditioning: str, track_n: int | None = None) -> str:
    base = f"{input_kind}-{conditioning}"
    return f"{base}-{track_n}" if (input_kind == "stem" and track_n is not None) else base


def aggregate_results(results: list[dict[str, Any]], model_id: str, variant: str) -> dict[str, Any]:
    """mean/median/N per metric, overall and per dataset (N explicit)."""
    per_dataset: dict[str, Any] = {}
    for dataset in ("urmp", "maestro"):
        sub = [r for r in results if r.get("dataset") == dataset]
        per_dataset[dataset] = {
            key: aggregate([r["f1"][key] for r in sub if key in r.get("f1", {})]) for key in F1_KEYS
        }
        per_dataset[dataset]["n_excerpts"] = len(sub)
    per_metric = {
        key: aggregate([r["f1"][key] for r in results if key in r.get("f1", {})]) for key in F1_KEYS
    }
    return {
        "model_id": model_id,
        "variant": variant,
        "n_excerpts": len(results),
        "metrics": per_metric,
        "per_dataset": per_dataset,
    }
