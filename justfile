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
