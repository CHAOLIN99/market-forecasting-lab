"""
Screen candidate inputs before any network is trained (docs/kline_data_plan.md section 5, filter 3).

For each candidate input x (kline_model.features.CANDIDATES), outcome (up, beats SPY) and horizon:

    fit    logit(p) = logit(normal odds) + w * x      on served training rows (normal odds = fixed offset)
    score  validation log loss vs the normal odds alone, on served validation rows
    keep   if the log loss improves and the month-block bootstrap win share is >= KEEP_WIN_SHARE
           (blocks of 3 / 6 months for 1m / 3m, as in the honesty gate), and the input's placebo
           fails the same test

Every candidate also runs as a placebo: the same input shifted 5 years back within its own ticker,
which keeps its shape but loses its timing (and, being older, can't overlap any outcome window). A
placebo that passes shows the win came from something other than the input's timing, such as a
persistent trait of the stock or a slow market-wide drift, so that test can't count. The inputs kept for an outcome are then fitted
together, and each is dropped again if leaving it out does not raise the joint validation log loss.
The test period (after VAL_END) is never read.

    python -m kline_model.screen --out results/kline_screen        # needs the data/universe cache
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from kline_model import bootstrap as B
from kline_model import dataset as D
from kline_model import evaluate as E
from kline_model import features as F
from kline_model.data import MARKET, load_context, load_prices, read_no_beat, read_served, read_universe

KEEP_WIN_SHARE = 0.975         # decision 7
PLACEBO_SHIFT = 5 * F.YEAR     # rows; 5 years back within the same ticker
SMALL_CAPS = "IWM"
CLIP_Z = 5.0


def fit_offset_logistic(X: np.ndarray, offset: np.ndarray, y: np.ndarray, iters: int = 25) -> np.ndarray:
    """Weights w of logit(p) = offset + X @ w (no intercept), by Newton's method."""
    w = np.zeros(X.shape[1])
    for _ in range(iters):
        p = E.sigmoid(offset + X @ w)
        grad = X.T @ (y - p)
        hess = (X * (p * (1 - p))[:, None]).T @ X + 1e-6 * np.eye(X.shape[1])
        step = np.linalg.solve(hess, grad)
        w += step
        if np.max(np.abs(step)) < 1e-8:
            break
    return w


def row_log_loss(p: np.ndarray, y: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def candidate_matrix(frames: Dict[str, pd.DataFrame], pool: D.Pool, market: pd.DataFrame,
                     small_caps: Optional[pd.DataFrame], context: Dict[str, pd.Series]) -> pd.DataFrame:
    """Candidate inputs for every pool row, in pool order (pool rows are each kept ticker's days, in order)."""
    parts = [F.candidate_inputs(frames[t], market, small_caps, context) for t in pool.tickers]
    out = pd.concat(parts, ignore_index=True)
    if len(out) != len(pool.dates):
        raise ValueError("candidate rows do not line up with the pool")
    return out


def placebo(x: np.ndarray, ticker_id: np.ndarray) -> np.ndarray:
    """x shifted PLACEBO_SHIFT rows back within each ticker; NaN where the ticker has no row that old."""
    out = np.full_like(x, np.nan)
    src = np.arange(len(x)) - PLACEBO_SHIFT
    ok = src >= 0
    ok[ok] = ticker_id[src[ok]] == ticker_id[ok]
    out[ok] = x[src[ok]]
    return out


def screen_one(x: np.ndarray, pool: D.Pool, labels: np.ndarray, col: int, tr: np.ndarray, va: np.ndarray,
               block_months: int, seed: int) -> Dict:
    """Fit on tr, score on va, for one input column x (raw values) and one outcome/horizon."""
    rows = {"train": tr[np.isfinite(x[tr]) & np.isfinite(labels[tr])],
            "val": va[np.isfinite(x[va]) & np.isfinite(labels[va])]}
    if min(len(rows["train"]), len(rows["val"])) < 1000:
        return {"available": False, "reason": "too few rows with this input", "n_val": int(len(rows["val"]))}
    mu, sd = float(np.mean(x[rows["train"]])), float(np.std(x[rows["train"]]))
    if not sd > 0:
        return {"available": False, "reason": "input is constant on training rows", "n_val": int(len(rows["val"]))}

    def z(r: np.ndarray) -> np.ndarray:
        return np.clip((x[r] - mu) / sd, -CLIP_Z, CLIP_Z)[:, None]

    def offset(r: np.ndarray) -> np.ndarray:
        return E.logit(np.clip(pool.scalars[r, col] + 0.5, B.NORMAL_CLIP, 1 - B.NORMAL_CLIP))

    w = fit_offset_logistic(z(rows["train"]), offset(rows["train"]), labels[rows["train"]])
    v = rows["val"]
    y = labels[v]
    ll_normal = row_log_loss(E.sigmoid(offset(v)), y)
    ll_input = row_log_loss(E.sigmoid(offset(v) + z(v) @ w), y)
    boot = B.block_bootstrap(ll_normal - ll_input, pool.dates[v], block_months=block_months, seed=seed)
    improvement = float(np.mean(ll_normal - ll_input))
    return {
        "available": True,
        "weight": float(w[0]),
        "n_train": int(len(rows["train"])),
        "n_val": int(len(v)),
        "val_log_loss_normal": float(ll_normal.mean()),
        "val_log_loss_input": float(ll_input.mean()),
        "improvement": improvement,
        "win_share": boot["win_share"],
        "passed": bool(improvement > 0 and boot["win_share"] >= KEEP_WIN_SHARE),
    }


def joint_check(names: List[str], X: pd.DataFrame, pool: D.Pool, labels: np.ndarray, col: int,
                tr: np.ndarray, va: np.ndarray) -> Dict[str, float]:
    """
    Backward elimination on validation log loss: fit the kept inputs together, drop the one whose
    removal costs least if removing it costs nothing, and repeat. Returns each input's leave-one-out
    loss increase at the step it was dropped, or in the final set (> 0 means it stays). Dropping one
    at a time keeps one of two inputs that repeat each other instead of dropping both.
    """
    cols = X[names].to_numpy(float)
    ok_tr = tr[np.isfinite(cols[tr]).all(1) & np.isfinite(labels[tr])]
    ok_va = va[np.isfinite(cols[va]).all(1) & np.isfinite(labels[va])]
    mu, sd = cols[ok_tr].mean(0), cols[ok_tr].std(0)
    Z = np.clip((cols - mu) / sd, -CLIP_Z, CLIP_Z)
    off = E.logit(np.clip(pool.scalars[:, col] + 0.5, B.NORMAL_CLIP, 1 - B.NORMAL_CLIP))

    def val_loss(keep: List[int]) -> float:
        if not keep:  # no inputs left: the normal odds alone
            return float(row_log_loss(E.sigmoid(off[ok_va]), labels[ok_va]).mean())
        w = fit_offset_logistic(Z[ok_tr][:, keep], off[ok_tr], labels[ok_tr])
        return float(row_log_loss(E.sigmoid(off[ok_va] + Z[ok_va][:, keep] @ w), labels[ok_va]).mean())

    out: Dict[str, float] = {}
    active = list(range(len(names)))
    while active:
        full = val_loss(active)
        cost = {i: val_loss([j for j in active if j != i]) - full for i in active}
        worst = min(cost, key=lambda i: cost[i])
        if cost[worst] > 0:
            out.update({names[i]: cost[i] for i in active})
            break
        out[names[worst]] = cost[worst]
        active.remove(worst)
    return out


def counts(real: Dict, fake: Dict) -> bool:
    """A test counts for an input only if the input passes and its placebo does not."""
    return bool(real.get("passed")) and not fake.get("passed")


def run(frames: Dict[str, pd.DataFrame], market: pd.DataFrame, small_caps: Optional[pd.DataFrame],
        context: Dict[str, pd.Series], served: set, no_beat: set, train_samples: int, seed: int,
        train_end: str = D.TRAIN_END, val_end: str = D.VAL_END) -> Dict:
    pool = D.build_pool(frames, market, context, train_end, val_end, no_beat, served)
    va = D.served_rows(pool, pool.splits["val"], served)
    weights = D.fit_shrink_weights(pool, va)
    D.apply_shrink(pool, weights)
    tr_all = D.served_rows(pool, pool.splits["train"], served)
    rng = np.random.default_rng(seed)
    # 0 = every served training row. A subsample makes borderline passes depend on which rows were drawn.
    tr = tr_all if not train_samples else np.sort(rng.choice(tr_all, size=min(len(tr_all), train_samples), replace=False))
    X = candidate_matrix(frames, pool, market, small_caps, context)
    all_labels = D.labels_for_rates(pool)
    results: Dict[str, Dict] = {}
    kept: Dict[str, List[str]] = {"up": [], "beat": []}
    n_tests = 0
    for name in F.CANDIDATES:
        x = X[name].to_numpy(float)
        xp = placebo(x, pool.ticker_id)
        results[name] = {}
        for k, rate_name in enumerate(F.RATES):
            outcome = "beat" if rate_name.startswith("beat_") else "up"
            key = rate_name.rsplit("_", 1)[-1]
            col = 1 + k
            real = screen_one(x, pool, all_labels[:, k], col, tr, va, B.BLOCK_MONTHS[key], seed)
            fake = screen_one(xp, pool, all_labels[:, k], col, tr, va, B.BLOCK_MONTHS[key], seed)
            n_tests += 1
            results[name][f"{outcome}_{key}"] = {"input": real, "placebo": fake}
            if counts(real, fake) and name not in kept[outcome]:
                kept[outcome].append(name)
    joint: Dict[str, Dict[str, Dict[str, float]]] = {}
    final: Dict[str, List[str]] = {}
    for outcome, names in kept.items():
        joint[outcome] = {}
        survivors = set()
        for k, rate_name in enumerate(F.RATES):
            if rate_name.startswith("beat_") != (outcome == "beat") or not names:
                continue
            key = rate_name.rsplit("_", 1)[-1]
            loo = joint_check(names, X, pool, all_labels[:, k], 1 + k, tr, va)
            joint[outcome][key] = loo
            survivors |= {n for n, d in loo.items() if d > 0}
        final[outcome] = [n for n in names if n in survivors]
    placebo_passes = sorted(f"{n}/{t}" for n, by in results.items() for t, r in by.items() if r["placebo"].get("passed"))
    return {
        "candidates": list(F.CANDIDATES),
        "keep_win_share": KEEP_WIN_SHARE,
        "tests": n_tests,
        "expected_false_passes_if_no_signal": round(n_tests * (1 - KEEP_WIN_SHARE), 2),
        "normal_odds_weights": {k: float(w) for k, w in zip(F.RATES, weights)},
        "train_rows": int(len(tr)), "val_rows": int(len(va)),
        "tickers": len(pool.tickers), "served_tickers": int(len(served & set(pool.tickers))),
        "results": results,
        "passed_alone": kept,
        "joint_leave_one_out": joint,
        "kept": final,
        "placebo_passes": placebo_passes,
    }


def markdown(res: Dict) -> str:
    lines = [f"Screened {len(res['candidates'])} inputs x {res['tests'] // len(res['candidates'])} outcome/horizon "
             f"pairs = {res['tests']} tests on {res['served_tickers']} served tickers "
             f"({res['train_rows']:,} training rows, {res['val_rows']:,} validation rows). Keep rule: validation "
             f"log loss improves, block-bootstrap win share >= {res['keep_win_share']}, and the placebo does not "
             f"also pass. With no real signal about "
             f"{res['expected_false_passes_if_no_signal']} tests would pass by luck.", "",
             "| Input | Test | Weight | Log-loss gain (x1e4) | Win share | Pass | Placebo gain (x1e4) | Placebo win | Placebo pass |",
             "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for name, by in res["results"].items():
        for test, r in by.items():
            a, p = r["input"], r["placebo"]
            if not a.get("available"):
                lines.append(f"| {name} | {test} | | | | {a['reason']} | | | |")
                continue
            pp = (f"{p['improvement'] * 1e4:.2f} | {p['win_share']:.3f} | {'yes' if p['passed'] else 'no'}"
                  if p.get("available") else f"{p.get('reason', '')} | | ")
            lines.append(f"| {name} | {test} | {a['weight']:+.3f} | {a['improvement'] * 1e4:.2f} | {a['win_share']:.3f} | "
                         f"{'**yes**' if a['passed'] else 'no'} | {pp} |")
    lines += ["", f"Passed alone (placebo failed): up {res['passed_alone']['up'] or 'none'}; beat {res['passed_alone']['beat'] or 'none'}.",
              f"Kept after the joint leave-one-out check: up {res['kept']['up'] or 'none'}; beat {res['kept']['beat'] or 'none'}.",
              f"Placebos that passed: {res['placebo_passes'] or 'none'}.", ""]
    return "\n".join(lines)


def load_inputs(universe: Path, limit: int):
    tickers = read_universe(universe)
    if limit:
        tickers = tickers[:limit]
    frames = {t: df for t in tickers if (df := load_prices(t)) is not None}
    missing = sorted(set(tickers) - set(frames))
    if missing:
        print(f"[screen] no cached prices for {len(missing)} tickers: {', '.join(missing[:10])}")
    market = load_prices(MARKET)
    context = {k: s for k in F.CONTEXT_SERIES if (s := load_context(k)) is not None}
    absent = [k for k in F.CONTEXT_SERIES if k not in context]
    needed = [k for k in F.MODEL_CONTEXT if k not in context]
    if market is None or needed:
        raise FileNotFoundError(f"cache missing for {', '.join(needed or [MARKET])}: run python -m kline_model.data")
    if absent:
        print(f"[screen] context series not cached (their inputs will show as unavailable): {', '.join(absent)}")
    return frames, market, context, load_prices(SMALL_CAPS)


def main(argv: Optional[list] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--universe", type=Path, default=Path(__file__).resolve().parent / "universe.txt")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--train-samples", type=int, default=0, help="0 (default) fits on every served training row")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    frames, market, context, small_caps = load_inputs(args.universe, args.limit)
    res = run(frames, market, small_caps, context, set(read_served(args.universe)),
              set(read_no_beat(args.universe)), args.train_samples, args.seed)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "screening.json").write_text(json.dumps(res, indent=1))
    md = markdown(res)
    (args.out / "screening.md").write_text(md)
    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
