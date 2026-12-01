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

# ---------------------------------------------------------------------------
# Benchmarks (datasets and model weights are downloaded on first run, outside
# git; only results/<kind>/table.md is tracked). Full runs take hours — launch
# them yourself. `--smoke` runs a short end-to-end check (1 synthetic track,
# lightest model) and is what CI executes.
# ---------------------------------------------------------------------------

# Stem-separation benchmark: download MUSDB + run + render results/separation/table.md
bench-sep *ARGS="":
    {{PYTHON}} scripts/download_musdb.py {{ARGS}}
    {{PYTHON}} scripts/bench_separation.py {{ARGS}}
    {{PYTHON}} scripts/render_bench_tables.py separation

# Chord-detection benchmark: download corpus + run + render results/chords/table.md
bench-chords *ARGS="":
    {{PYTHON}} scripts/download_chords.py {{ARGS}}
    {{PYTHON}} scripts/bench_chords.py {{ARGS}}
    {{PYTHON}} scripts/render_bench_tables.py chords

# Re-render the publishable markdown tables from existing results JSON
bench-tables:
    {{PYTHON}} scripts/render_bench_tables.py

# Quality gate: format check + lint + type-check + fast tests
check: lint type-check test

# Everything: quality gate + prek hooks
all: check prek
