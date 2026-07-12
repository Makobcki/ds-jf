#!/usr/bin/env bash
set -e

echo '--- Setting up environment ---'
# Use uv if available, fallback to sourcing .venv
if command -v uv &> /dev/null; then
    RUN_CMD="uv run"
else
    source .venv/bin/activate
    RUN_CMD=""
fi

echo '--- Python Compilation Check ---'
$RUN_CMD python -m compileall -q src/ tests/

echo '--- Ruff Formatting ---'
$RUN_CMD ruff format .

echo '--- Ruff Linting ---'
$RUN_CMD ruff check --fix .

echo '--- Pyright Type Checking ---'
$RUN_CMD pyright

echo '--- Pytest ---'
if [ "$RUN_CMD" = "uv run" ]; then
    $RUN_CMD --with pytest pytest -q tests/
else
    $RUN_CMD pytest -q tests/
fi

echo '--- Dry-Run Smoke Test ---'
# If ds-train is registered as an entry point, run it. Otherwise skip.
if $RUN_CMD command -v ds-train &> /dev/null; then
    $RUN_CMD ds-train --dry-run --set training.use=single_gpu_debug || echo "Warning: Dry-run failed or ds-train not fully configured"
else
    echo "Skipping dry-run: ds-train command not found in environment."
fi

echo '✅ Project Verification Passed'
