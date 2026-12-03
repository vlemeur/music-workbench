"""Smoke test for the optional ``muscriptor`` extra (Kyutai/Mirelo, MIT).

Loads a gated muscriptor model from HuggingFace (``--model small`` by default;
``medium``/``large`` for better quality at higher download/inference cost) and
transcribes a synthetic 10 s fixture (chord pad + ascending scale, generated
here — no audio file is downloaded). Prints model-load time, inference time
and the number of notes detected.

Runbook:
    1. Accept the license at https://huggingface.co/MuScriptor/muscriptor-small
       (access is granted automatically).
    2. cp .env.example .env and fill HF_TOKEN (read token:
       https://huggingface.co/settings/tokens). This script loads .env itself;
       an HF_TOKEN already exported in the environment takes precedence.
    3. uv sync --extra muscriptor
    4. uv run python scripts/muscriptor_smoke.py [--model small|medium|large]

Without HF_TOKEN (and no cached ``hf auth login`` token) the model load fails
fast with a guided ``ModelDownloadError`` — no weights are downloaded.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

SAMPLE_RATE = 44_100
DURATION_S = 10.0
REPO_ROOT = Path(__file__).resolve().parent.parent


def make_fixture() -> tuple[torch.Tensor, int]:
    """10 s mono fixture: C-major pad (0-5 s), then an ascending C-major scale."""
    sr = SAMPLE_RATE
    n = int(DURATION_S * sr)
    t = np.arange(n) / sr
    pad_freqs = [130.81, 164.81, 196.00]  # C3, E3, G3
    pad = sum(np.sin(2 * np.pi * f * t) for f in pad_freqs) / len(pad_freqs)
    scale_freqs = [261.63, 293.66, 329.63, 349.23, 392.00, 440.00, 493.88, 523.25]  # C4..C5
    scale = np.zeros(n)
    for i, f in enumerate(scale_freqs):
        start = int((5.0 + i * 0.625) * sr)
        end = min(int((5.0 + (i + 1) * 0.625) * sr), n)
        scale[start:end] = np.sin(2 * np.pi * f * t[start:end])
    mix = (np.where(t < 5.0, pad, scale) * 0.5).astype(np.float32)
    return torch.from_numpy(mix), sr


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--model",
        choices=("small", "medium", "large"),
        default="small",
        help="HF model size keyword (default: small).",
    )
    args = parser.parse_args()

    # importlib: the extra is optional, no static import (ty stays green without it).
    import importlib

    try:
        dotenv_mod = importlib.import_module("dotenv")
        events_mod = importlib.import_module("muscriptor.events")
        tm_mod = importlib.import_module("muscriptor.transcription_model")
        dl_mod = importlib.import_module("muscriptor.utils.download")
    except ModuleNotFoundError:
        print("muscriptor is not installed: run `uv sync --extra muscriptor`.", file=sys.stderr)
        return 2
    load_dotenv = dotenv_mod.load_dotenv
    NoteStartEvent = events_mod.NoteStartEvent
    TranscriptionModel = tm_mod.TranscriptionModel
    ModelDownloadError = dl_mod.ModelDownloadError

    # Load the git-ignored .env if present; an exported HF_TOKEN wins (override=False).
    load_dotenv(dotenv_path=REPO_ROOT / ".env")
    if not os.environ.get("HF_TOKEN"):
        os.environ.pop("HF_TOKEN", None)  # an empty .env value counts as unset
    print(f"HF_TOKEN: {'set' if os.environ.get('HF_TOKEN') else 'not set'} (env or .env)")

    audio, sr = make_fixture()
    print(f"fixture: {DURATION_S:.0f} s @ {sr} Hz, synthetic (nothing downloaded)")

    t0 = time.perf_counter()
    try:
        model = TranscriptionModel.load_model(args.model)
    except ModelDownloadError as e:
        # Expected without HF_TOKEN: gated repo, clean guided message, no download.
        print(f"\nmodel load failed (expected without HF_TOKEN):\n{e}", file=sys.stderr)
        return 2
    load_s = time.perf_counter() - t0
    print(f"model load ({args.model}): {load_s:.1f} s")

    t0 = time.perf_counter()
    notes = 0
    for event in model.transcribe((audio, sr)):
        if isinstance(event, NoteStartEvent):
            notes += 1
    infer_s = time.perf_counter() - t0
    print(f"inference: {infer_s:.1f} s for {DURATION_S:.0f} s of audio")
    print(f"notes detected: {notes}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
