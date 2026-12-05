"""
Compare sweep runs (scripts/sbatch_kline_sweep.sh) by their validation log loss.

    python -m kline_model.sweep results/kline_sweep
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def table(root: Path) -> str:
    runs = []
    for f in sorted(root.glob("*/validation.json")):
        v = json.loads(f.read_text())
        runs.append((v["best_val_log_loss"], f.parent.name, v))
    if not runs:
        raise SystemExit(f"no */validation.json under {root}")
    tickers = {tuple(v["tickers"]) for _, _, v in runs}
    lines = ["| run | best epoch | val log loss | normal odds | gain | seconds/epoch |", "|---|---:|---:|---:|---:|---:|"]
    for loss, name, v in sorted(runs, key=lambda r: r[0]):
        trained = v["epochs"][1:]
        secs = sum(e["seconds"] for e in trained) / len(trained) if trained else float("nan")
        normal = v["normal_odds_val_log_loss"]
        lines.append(f"| {name} | {v['best_epoch']} | {loss:.5f} | {normal:.5f} | {normal - loss:+.5f} | {secs:.0f} |")
    if len(tickers) > 1:
        lines.append("\nWarning: these runs used different tickers, so their losses are not comparable.")
    return "\n".join(lines)


def main(argv: list | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("root", type=Path)
    print(table(ap.parse_args(argv).root))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
