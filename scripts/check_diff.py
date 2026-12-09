"""
Checks the lines a change adds for slop and risky content that linters do not catch.

    python scripts/check_diff.py --staged        # what `git commit` is about to record
    python scripts/check_diff.py --base <ref>    # everything since <ref> (CI)

Exits 1 and lists each finding as file:line. Only added lines are checked, so existing code
does not block a commit; it is cleaned up when it is next touched.
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Tuple

CODE_EXT = {".py", ".ts", ".tsx", ".js", ".sh"}
SCAN_EXT = CODE_EXT | {".css", ".html", ".yml", ".yaml", ".toml", ".json", ".md", ".txt", ".cfg"}

FORBIDDEN_FILE = re.compile(r"(^|/)\.env(\.|$)|\.(pem|key|p12|pfx)$|(^|/)id_(rsa|ed25519)|\.(pkl|pt|onnx|joblib|ckpt)$")
# The served K-line model is the one artifact kept in git: Render builds the API from the repository.
# ONNX is a graph that onnxruntime reads as data; pickled formats (.pt, .pkl) can run code when loaded.
SERVED_MODEL = "saved_models/kline/model.onnx"
SECRET = re.compile(
    r"-----BEGIN [A-Z ]*PRIVATE KEY-----"
    r"|\b(AKIA|ASIA)[0-9A-Z]{16}\b"
    r"|\bgh[pousr]_[A-Za-z0-9]{30,}\b"
    r"|\bsk-[A-Za-z0-9_-]{20,}\b"
    r"|(api[_-]?key|secret|token|password)\w*\s*[:=]\s*['\"][A-Za-z0-9_\-/+]{16,}['\"]",
    re.IGNORECASE,
)
SUPPRESSION = re.compile(r"(#\s*noqa\b|#\s*type:\s*ignore|@ts-ignore|@ts-expect-error|eslint-disable)(.*)$")
DEBUG = re.compile(r"\bconsole\.(log|debug)\(|^\s*debugger;|\bbreakpoint\(\)|\bimport pdb\b|\bpdb\.set_trace\(")
MARKER = re.compile(r"\b(TODO|FIXME|XXX|HACK)\b")
PY_COMMENT = re.compile(r"(^|\s)#\s?(.*)$")
TS_COMMENT = re.compile(r"(^|\s)//\s?(.*)$")
NARRATION = re.compile(r"(?i:\b(now|fixed|updated|previously|no longer|added for|changed to|as requested)\b|\bnew\b)(?! [A-Z][a-z]*\()|\bStep \d")
COMMENTED_CODE_PY = re.compile(r"^(import \w|from \S+ import|def \w+\(|class \w+[:(]|return\b|print\(|(if|for|while) .*:\s*$|\w+(\.\w+)*\(.*\)\s*$)")
COMMENTED_CODE_TS = re.compile(r"^(import |export |const |let |var |return\b|if \(|\w+(\.\w+)*\(.*\);?\s*$)")
# The checker and its tests quote the patterns they look for.
SELF = {"scripts/check_diff.py", "tests/test_check_diff.py"}
# A same-line reason: some words after the rule codes, e.g. `# noqa: F401  (import order: ...)` or `-- reason`.
REASON = re.compile(r"[A-Za-z]{3,}\W+[A-Za-z]{3,}\W+[A-Za-z]{3,}")


def git(*args: str) -> str:
    return subprocess.run(["git", *args], check=True, capture_output=True, text=True).stdout  # noqa: S603, S607 (fixed git subcommands and refs from our own CLI, never user data)


def added_lines(diff_args: List[str]) -> Tuple[Dict[str, List[Tuple[int, str]]], List[str]]:
    """Map each changed file to its added (line number, text) pairs; also return the paths that were
    added, copied, renamed or modified, so a pickle renamed or edited into place is caught too."""
    new_files = [p for p in git("diff", "--name-only", "--diff-filter=ACMR", *diff_args).splitlines() if p]
    out: Dict[str, List[Tuple[int, str]]] = {}
    path, lineno, pending = None, 0, 0
    for raw in git("diff", "-U0", "--no-color", "--no-ext-diff", *diff_args).splitlines():
        if pending == 0 and raw.startswith("+++ "):
            path = raw[6:] if raw.startswith("+++ b/") else None
        elif pending == 0 and raw.startswith("@@"):
            m = re.search(r"\+(\d+)(?:,(\d+))?", raw)
            lineno = int(m.group(1)) if m else 0
            pending = int(m.group(2)) if m and m.group(2) is not None else 1
        elif raw.startswith("+") and path is not None and pending > 0:
            out.setdefault(path, []).append((lineno, raw[1:]))
            lineno += 1
            pending -= 1
    return out, new_files


def comment_text(path: str, line: str) -> str | None:
    ext = Path(path).suffix
    if ext in {".py", ".sh", ".yml", ".yaml", ".toml"}:
        m = PY_COMMENT.search(line)
    elif ext in {".ts", ".tsx", ".js"}:
        m = TS_COMMENT.search(line)
    else:
        return None
    return m.group(2) if m else None


def check(changes: Dict[str, List[Tuple[int, str]]], new_files: List[str]) -> List[str]:
    found: List[str] = []
    for path in new_files:
        if FORBIDDEN_FILE.search(path) and path != SERVED_MODEL:
            found.append(f"{path}: secret or model artifact file; keep it out of git")
    for path, lines in changes.items():
        ext = Path(path).suffix
        if ext not in SCAN_EXT or path in SELF:
            continue
        prev = ""
        for n, line in lines:
            where = f"{path}:{n}"
            if SECRET.search(line):
                found.append(f"{where}: looks like a secret; use an environment variable")
            if ext in CODE_EXT:
                s = SUPPRESSION.search(line)
                if s and not REASON.search(re.sub(r"[A-Z]+\d+|[\w-]+/[\w-]+", "", s.group(2))):
                    found.append(f"{where}: lint/type suppression without a same-line reason")
                if DEBUG.search(line):
                    found.append(f"{where}: debug statement")
                if MARKER.search(line):
                    found.append(f"{where}: TODO/FIXME marker; do the work or record it in docs/decisions.md known gaps")
                if ext == ".py" and re.match(r"\s*(pass|continue)\s*$", line) and re.match(r"\s*except\b.*:\s*$", prev):
                    found.append(f"{where}: silent except; log, warn or record what failed")
                text = comment_text(path, line)
                if text is not None and not line.lstrip().startswith("#!"):
                    if NARRATION.search(text):
                        found.append(f"{where}: comment narrates history ({text.strip()[:60]}); put that in the commit message")
                    code_re = COMMENTED_CODE_PY if ext in {".py", ".sh"} else COMMENTED_CODE_TS
                    if code_re.match(text.strip()):
                        found.append(f"{where}: commented-out code; delete it")
            prev = line
    return found


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--staged", action="store_true", help="check the staged change")
    g.add_argument("--base", help="check all changes since this git ref")
    args = ap.parse_args()
    diff_args = ["--cached"] if args.staged else [f"{args.base}...HEAD"]
    found = check(*added_lines(diff_args))
    for f in found:
        print(f)
    if found:
        print(f"\n{len(found)} finding(s). Fix them; do not bypass the check.", file=sys.stderr)
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main())
