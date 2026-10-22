#!/usr/bin/env bash
# Create the private GitHub repo and push the project.
#
# Usage:
#   ./scripts/push_to_github.sh <github-username>
#
# Two paths:
#   1. If `gh` (GitHub CLI) is installed and authenticated -> creates the repo
#      automatically and pushes.
#   2. Otherwise -> prints the exact commands to run after you create the
#      repo manually at https://github.com/new
set -euo pipefail

USERNAME="${1:-}"
REPO_NAME="document-classification-project"
PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
GIT_BIN="git"

# macOS ships a git shim that needs Xcode Command Line Tools.
# The conda env has a real git; prefer it when present.
if [[ -x "/Users/parthkumar/miniconda3/envs/docclass/bin/git" ]]; then
  GIT_BIN="/Users/parthkumar/miniconda3/envs/docclass/bin/git"
fi

cd "$PROJECT_DIR"

echo "==> Project: $PROJECT_DIR"
echo "==> Git:     $($GIT_BIN --version)"
echo

# ---------------------------------------------------------------- path 1: gh
if command -v gh >/dev/null 2>&1; then
  echo "==> GitHub CLI found. Creating private repo..."
  $GIT_BIN remote remove origin 2>/dev/null || true
  gh repo create "${USERNAME:+$USERNAME/}$REPO_NAME" \
    --private \
    --source=. \
    --remote=origin \
    --push
  echo
  echo "==> Done. Repo: https://github.com/${USERNAME:+$USERNAME/}$REPO_NAME"
  exit 0
fi

# ---------------------------------------------------------------- path 2: manual
echo "==> GitHub CLI not installed. Create the repo manually, then run:"
echo
if [[ -n "$USERNAME" ]]; then
  REMOTE="https://github.com/${USERNAME}/${REPO_NAME}.git"
else
  REMOTE="https://github.com/YOUR_USERNAME/${REPO_NAME}.git"
fi

cat <<EOF
    1. Open  https://github.com/new
    2. Name:  ${REPO_NAME}
    3. Visibility: Private
    4. Do NOT tick "Add a README" (this repo already has one)
    5. Click "Create repository"

    6. Then run:

    cd "${PROJECT_DIR}"
    ${GIT_BIN} remote add origin ${REMOTE}
    ${GIT_BIN} push -u origin main
EOF
echo
echo "==> Current branch and commits:"
$GIT_BIN log --oneline
