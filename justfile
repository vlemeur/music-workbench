# justfile — Music Workbench
# Modern alternative to Makefile. Run `just` to list all recipes.

set default-list := true

# Variables for venv and tools
PYTHON := ".venv/bin/python"
PREK := ".venv/bin/prek"
TY := ".venv/bin/ty"
STREAMLIT_APP := "src/music_workbench/ui/app.py"

# Install locked dependencies and git hooks
setup:
    uv sync --locked
    {{PREK}} install

# Synchronize runtime and development dependencies from the lockfile
sync:
    uv sync --locked

# Run the Streamlit application locally
run:
    {{PYTHON}} -m streamlit run {{STREAMLIT_APP}}

# Self-contained reproducible separation eval (MUSDB18 7s sample, SDR per
# model x stem). Downloads the dataset and model weights into .cache/eval/ if
# missing — heavy network + compute, meant to be launched by the user, never
# by the agent (see AGENTS.md "Réseau et téléchargements lourds").
#   just eval-sep                    # 10 test excerpts, default models
#   just eval-sep --n-tracks 50      # full 50-track test split
eval-sep *ARGS="":
    uv run --with museval python -u scripts/eval_separation_models.py {{ARGS}}

# Benchmark all separation models (Demucs htdemucs/htdemucs_ft/htdemucs_6s +
# vendored BS-RoFormer 4-stem and 6-stem MVSep) on a persisted 60 s MoisesDB
# excerpt (bench/moisesdb_excerpt/, FLAC). Reports SDR per stem vs the MoisesDB
# ground truth (museval, piano SDR highlighted) + wall time / real-time factor.
# Prints a markdown table and writes docs/eval/bench_stems_moisesdb.json.
# Needs the BS-RoFormer checkpoints: uv run scripts/download_msst_checkpoints.py
# --accept-unknown-license
#   just bench-stems                  # 60 s excerpt, all models, auto device (MPS on macOS)
#   just bench-stems --seconds 30     # shorter excerpt
bench-stems *ARGS="":
    uv run --with museval python -u scripts/bench_stems.py {{ARGS}}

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
