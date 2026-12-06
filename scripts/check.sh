#!/usr/bin/env bash
# Every check a commit must pass. Run by .githooks/pre-commit and by CI (.github/workflows/ci.yml).
#   scripts/check.sh --staged        before a commit
#   scripts/check.sh --base <ref>    a branch or pull request since <ref>
set -euo pipefail

cd "$(git rev-parse --show-toplevel)"
if [ "$#" -eq 0 ]; then
  echo "usage: scripts/check.sh --staged | --base <ref>" >&2
  exit 2
fi

if [ "$1" = "--staged" ]; then
  changed=$(git diff --cached --name-only)
else
  changed=$(git diff --name-only "${2:?usage: scripts/check.sh --base <ref>}...HEAD")
fi

PY="${PYTHON:-.venv/bin/python}"
[ -x "$PY" ] || PY=python3

if command -v uvx >/dev/null 2>&1; then RUFF=(uvx ruff); else RUFF=(ruff); fi

echo "== diff: slop, debug leftovers, suppressions, secrets"
"$PY" scripts/check_diff.py "$@"

# ruff, pytest and the web build read the working tree; CI re-runs them on the committed tree.
if grep -qE '\.py$|^ruff\.toml$' <<<"$changed"; then
  echo "== ruff (ruff.toml: unused code, bug patterns, security)"
  "${RUFF[@]}" check .
  echo "== pytest"
  "$PY" -m pytest tests -q
fi

if grep -qE '^web/' <<<"$changed"; then
  echo "== web: tsc, eslint, build"
  if [ ! -d web/node_modules ]; then
    echo "web/node_modules is missing: run 'cd web && npm ci' first" >&2
    exit 1
  fi
  (cd web && npx tsc -b && npx eslint . && npx vite build --logLevel warn)
fi

if grep -qE '^(css|js)/|^dashboard\.html$|^web/src/palette\.css$' <<<"$changed" && ! grep -qE '\.py$' <<<"$changed"; then
  echo "== palette copies match"
  "$PY" -m pytest tests/test_palette.py -q
fi

echo "All checks passed."
