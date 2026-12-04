"""Benchmark registry: tasks and models as data, so adding one is one entry.

C2 (transcription, chords) adds its own task manifest + ``TaskSpec`` here and
its model entries to ``MODELS``; the runner, cache and report code do not
change. A model entry only describes *how to run* the model through the
existing app backends (``separation.run_split``) and which stems it emits —
all heavy lifting stays in the app packages.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from music_workbench.bench.manifest import DEFAULT_MANIFEST, TRANSCRIPTION_MANIFEST, Manifest
from music_workbench.bench.stem_mapping import MEGA53_STEMS

# Run results + separated stems live in the git-ignored local workspace
# (AGENTS.md); the heavy datasets themselves stay under .cache/eval/.
BENCH_WORKSPACE = Path(".workspace") / "bench"
# Eval excerpts (audio, git-ignored) produced by scripts/download_eval_data.py.
EVAL_DATA_DIR = Path(".cache") / "eval"


@dataclass(frozen=True)
class ModelSpec:
    """One benchmarked model: how to run it and which stems it produces."""

    model_id: str
    task: str
    backend: str  # passed to separation.run_split ("demucs" | "bs-roformer")
    model_name: str  # passed to separation.run_split
    stems: tuple[str, ...]  # output stem names, in the model's own taxonomy
    checkpoint_spec_id: str | None = None  # key in msst_forward.checkpoints.CHECKPOINTS
    notes: str = ""


@dataclass(frozen=True)
class TaskSpec:
    """One benchmark task: which manifest, which metric family, which doc."""

    task_id: str
    manifest_path: Path
    doc_path: Path  # markdown report updated by the runner
    metric: str  # "sdr_museval" (cross-checked with mir_eval, see metrics.py)


# --- Separation models (app candidates) ----------------------------------------
# Stems are the model's own output names; the mapping to the MoisesDB
# reference taxonomy lives in stem_mapping.py (that is where wrong numbers
# would hide — keep it explicit and justified there, not here).
MODELS: dict[str, ModelSpec] = {
    "bs_roformer_6stem": ModelSpec(
        model_id="bs_roformer_6stem",
        task="separation",
        backend="bs-roformer",
        model_name="mvsep_bs_roformer_6stem",
        stems=("vocals", "bass", "drums", "guitar", "piano", "other"),
        checkpoint_spec_id="mvsep_bs_roformer_6stem",
        notes="Current app default (MVSep 'BS Roformer Multi', 6 stems).",
    ),
    "demucs_v4": ModelSpec(
        model_id="demucs_v4",
        task="separation",
        backend="demucs",
        model_name="htdemucs",
        stems=("vocals", "drums", "bass", "other"),
        checkpoint_spec_id=None,  # demucs-infer manages its own weights
        notes="Demucs v4 htdemucs (permissive fast path); scored on its 4 stems only.",
    ),
    "demucs_v4_6s": ModelSpec(
        model_id="demucs_v4_6s",
        task="separation",
        backend="demucs",
        model_name="htdemucs_6s",
        stems=("vocals", "drums", "bass", "other", "guitar", "piano"),
        checkpoint_spec_id=None,
        notes="Demucs v4 htdemucs_6s; adds guitar and piano stems.",
    ),
    "bs_roformer_4stem_musdb": ModelSpec(
        model_id="bs_roformer_4stem_musdb",
        task="separation",
        backend="bs-roformer",
        model_name="bs_roformer_4stem_musdb18",
        stems=("bass", "drums", "other", "vocals"),
        checkpoint_spec_id="bs_roformer_4stem_musdb18",
        notes="BS-RoFormer 4-stem MUSDB18-HQ (MSST release v1.0.12, MIT). Substitutes "
        "TB-RoFormer: the vendored forward only implements bs_roformer / "
        "mel_band_roformer, so TB-RoFormer is not runnable here (documented swap).",
    ),
    "mel_band_roformer_4stem_musdb": ModelSpec(
        model_id="mel_band_roformer_4stem_musdb",
        task="separation",
        backend="bs-roformer",
        model_name="mel_band_roformer_4stem_musdb",
        stems=("bass", "drums", "other", "vocals"),
        checkpoint_spec_id="mel_band_roformer_4stem_musdb",
        notes="Mel-Band RoFormer 4-stem MUSDB (arch mel_band_roformer, vendored forward).",
    ),
    "mvsep_mega_53": ModelSpec(
        model_id="mvsep_mega_53",
        task="separation",
        backend="bs-roformer",
        model_name="mvsep_mega_53stem",
        stems=MEGA53_STEMS,
        checkpoint_spec_id="mvsep_mega_53stem",
        notes=(
            "MVSep Mega 53 (MSST release v1.0.21, ~1.3 GB, one pass, 53 stems); "
            "upgrade candidate — carries a dedicated 'keys' stem."
        ),
    ),
}

# --- Transcription models: the two app backends -------------------------------
# "conditions" (mix/stem x conditioning off/on) are cell variants, not models.
MODELS.update(
    {
        "basic-pitch-onnx": ModelSpec(
            model_id="basic-pitch-onnx",
            task="transcription",
            backend="transcription",
            model_name="basic-pitch-onnx",
            stems=(),
            notes="No instrument identity: onset/offset/frame F1 only, multi-F1 N/A (doc).",
        ),
        "muscriptor-medium": ModelSpec(
            model_id="muscriptor-medium",
            task="transcription",
            backend="transcription",
            model_name="muscriptor:medium",
            stems=(),
            notes="MuScriptor medium (gated HF repo, needs HF_TOKEN); supports MT3 conditioning.",
        ),
    }
)

# --- Chord models ------------------------------------------------------------
MODELS.update(
    {
        "chordmini_btc": ModelSpec(
            model_id="chordmini_btc",
            task="chords",
            backend="chords",
            model_name="chordmini_btc",
            stems=(),
            notes="ChordMini BTC backend (checkout in .cache/chordmini).",
        ),
        "madmom": ModelSpec(
            model_id="madmom",
            task="chords",
            backend="chords",
            model_name="madmom",
            stems=(),
            notes="Madmom DeepChroma baseline.",
        ),
        # ChordNet variant: the richest-output model, kept alongside BTC.
        # ChordMini ChordNet backend, to compare against BTC on the rich-GT probe.
        "chordmini_chordnet": ModelSpec(
            model_id="chordmini_chordnet",
            task="chords",
            backend="chords",
            model_name="chordmini_chordnet",
            stems=(),
            notes="ChordMini ChordNet backend (same checkout in .cache/chordmini).",
        ),
    }
)

TASKS: dict[str, TaskSpec] = {
    "separation": TaskSpec(
        task_id="separation",
        manifest_path=DEFAULT_MANIFEST,
        doc_path=Path("docs") / "bench" / "separation.md",
        metric="sdr_museval",
    ),
    "transcription": TaskSpec(
        task_id="transcription",
        manifest_path=TRANSCRIPTION_MANIFEST,  # URMP body + MAESTRO control
        doc_path=Path("docs") / "bench" / "transcription.md",
        metric="mir_eval.transcription (MuScriptor protocol)",
    ),
    "chords": TaskSpec(
        task_id="chords",
        manifest_path=TRANSCRIPTION_MANIFEST,
        doc_path=Path("docs") / "bench" / "chords.md",
        metric="CSR via mir_eval.chord (Exact/MajMin/Mirex)",
    ),
}


def get_model(model_id: str) -> ModelSpec:
    try:
        return MODELS[model_id]
    except KeyError:
        raise ValueError(
            f"Unknown model {model_id!r}. Available: {', '.join(sorted(MODELS))}"
        ) from None


def get_task(task_id: str, manifest: Manifest | None = None) -> tuple[TaskSpec, Manifest]:
    from music_workbench.bench.manifest import load_manifest

    try:
        spec = TASKS[task_id]
    except KeyError:
        raise ValueError(
            f"Unknown task {task_id!r}. Available: {', '.join(sorted(TASKS))}"
        ) from None
    return spec, manifest if manifest is not None else load_manifest(spec.manifest_path)
