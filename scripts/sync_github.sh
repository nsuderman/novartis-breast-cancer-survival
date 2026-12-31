#!/usr/bin/env bash
# Clean one-command GitHub sync helper:
#   1. Runs automated security & IP/secret scanner (`scripts/secret_scan.py`)
#   2. Runs unit & isolation test suite (`pytest`)
#   3. Stages, commits (if changes exist), and pushes cleanly to `origin/main`
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

MSG="${1:-chore: sync Novartis PFS survival codebase}"

echo "==> [1/4] Running automated secret & IP address scan..."
python3 scripts/secret_scan.py

echo "==> [2/4] Running test suite..."
PYTHONPATH=src uv run --with pytest --with numpy --with pandas --with scipy --with scikit-learn --with xgboost --with catboost --with lightgbm --with torch pytest

echo "==> [3/4] Checking git status..."
git status --short

if [[ -n "$(git status --porcelain)" ]]; then
    git add -A
    # Re-run secret scan on exact staged/tracked set before committing!
    python3 scripts/secret_scan.py
    git commit -m "$MSG"
else
    echo "No local changes to commit."
fi

echo "==> [4/4] Pushing to origin/main..."
git push -u origin main
echo "Sync complete!"
