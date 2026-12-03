# justfile — Music Workbench
# Modern alternative to Makefile. Run `just` to list all recipes.

set default-list := true

# Variables for venv and tools
PYTHON := ".venv/bin/python"
PREK := ".venv/bin/prek"
TY := ".venv/bin/ty"
STREAMLIT_APP := "src/music_workbench/ui/app.py"

# Install locked dependencies (incl. the muscriptor extra) and git hooks
setup:
    uv sync --locked --extra muscriptor
    {{PREK}} install

# Synchronize runtime and development dependencies from the lockfile
# (the muscriptor extra is part of the default install; CI stays extra-free)
sync:
    uv sync --locked --extra muscriptor

# Run the Streamlit application locally
run:
    uv run --locked --extra muscriptor python -m streamlit run {{STREAMLIT_APP}}

# Download the BS-RoFormer checkpoints into .cache/msst/models/ (~1.2 GB,
# sha256-verified, resumable). Heavy download — meant to be launched by the
# user, never by the agent (see AGENTS.md "Réseau et téléchargements lourds").
# The --accept-unknown-license flag is baked in: it acknowledges that the
# 6-stem MVSep checkpoint has no stated license. Extra args are forwarded:
#   just download-msst-checkpoints -- --only 4stem
download-msst-checkpoints *ARGS="":
    uv run python -u scripts/download_msst_checkpoints.py --accept-unknown-license {{ARGS}}

# Quick MIDI input debugging outside the UI (first input port by default)
midi-monitor *ARGS="":
    uv run python -u scripts/midi_monitor.py {{ARGS}}

# Benchmark all separation models (Demucs htdemucs/htdemucs_ft/htdemucs_6s +
# vendored BS-RoFormer 4-stem and 6-stem MVSep) on a persisted 60 s MoisesDB
# excerpt (bench/moisesdb_excerpt/, FLAC). Reports SDR per stem vs the MoisesDB
# ground truth (museval, piano SDR highlighted) + wall time / real-time factor.
# Prints a markdown table and writes docs/bench/bench_stems_moisesdb.json.
# Needs the BS-RoFormer checkpoints: uv run scripts/download_msst_checkpoints.py
# --accept-unknown-license
#   just bench-stems                  # 60 s excerpt, all models, auto device (MPS on macOS)
#   just bench-stems --seconds 30     # shorter excerpt
bench-stems *ARGS="":
    uv run --with museval python -u scripts/bench_stems.py {{ARGS}}

# Separation bench matrix (mission C1): 6 models (bs_roformer_6stem, demucs_v4, demucs_v4_6s,
# bs_roformer_4stem_musdb, mel_band_roformer_4stem_musdb, mvsep_mega_53) x the
# versioned manifest (12 MoisesDB + 10 MAESTRO 60 s
# excerpts). Prerequisites checked in the script; per-cell results cached under
# .workspace/bench (rerun resumes); refreshes the results table of
# docs/bench/separation.md. Heavy — user-run only. Needs:
#   uv run python scripts/download_eval_data.py     # eval excerpts
#   just download-msst-checkpoints                  # incl. Mega 53 (v1.0.21)
#   just bench-separation                           # full matrix
#   just bench-separation -- --models demucs_v4     # subset
bench-separation *ARGS="":
    uv run --with museval python -u scripts/bench_separation.py {{ARGS}}

# Benchmark chord-detection backends (Madmom, ChordMini, ...) on one audio file.
#   just bench-chords song.wav                          # all backends
#   just bench-chords song.wav --backend madmom --backend chordmini
bench-chords *ARGS="":
    uv run python -u scripts/bench_chords.py {{ARGS}}

# Check code style and formatting (without applying fixes)
lint:
    {{PYTHON}} -m ruff check .
    {{PYTHON}} -m ruff format --check .

# Apply code style and formatting fixes
format:
    {{PYTHON}} -m ruff check . --fix
    {{PYTHON}} -m ruff format .

# Run type checking with ty
type-check:
    VIRTUAL_ENV="$PWD/.venv" {{TY}} check .

# Run the fast test suite (slow tests excluded: -m "not slow")
test:
    {{PYTHON}} -m pytest tests/ -v -m "not slow"

# Run the full test suite, including slow tests (Demucs inference, model downloads)
test-all:
    {{PYTHON}} -m pytest tests/ -v

# Run prek hooks on all files
prek:
    {{PREK}} run --all-files

# Quality gate: format check + lint + type-check + fast tests
check: lint type-check test

# Everything: quality gate + prek hooks
all: check prek
