"""
Train, calibrate, evaluate and export the K-line up/down model.

    python -m kline_model.train                          # full run (cluster)
    python -m kline_model.train --limit 40 --epochs 3 --out /tmp/kline_smoke   # quick check (--out required)

Outputs (saved_models/kline/):
    model.onnx     the network, for CPU inference in the API (onnxruntime, no torch needed)
    model.pt       PyTorch weights
    meta.json      feature spec, calibration, test metrics, reliability bins, honesty-gate results
    report.md      the same results, readable
"""

from __future__ import annotations

import argparse
import json
import math
import random
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression

from kline_model import dataset as D
from kline_model import bootstrap as B
from kline_model import evaluate as E
from kline_model import features as F
from kline_model.data import read_universe
from kline_model.model import QUANTILES, KLineNet, pinball

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "saved_models" / "kline"


def device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def batch(pool: D.Pool, rows: np.ndarray, dev: torch.device):
    x = torch.from_numpy(pool.windows(rows)).to(dev)
    s = torch.from_numpy(pool.scalars[rows]).to(dev)
    up = torch.from_numpy(pool.up[rows]).to(dev)
    rz = torch.from_numpy(pool.ret_z[rows]).to(dev)
    lv = torch.from_numpy(pool.logvol[rows]).to(dev)
    return x, s, up, rz, lv


def loss_fn(out, up, rz, lv, w_q: float, w_v: float):
    up_logit, quant, logvol, _ = out
    m_up = ~torch.isnan(up)
    bce = torch.nn.functional.binary_cross_entropy_with_logits(
        up_logit[m_up], up[m_up]
    ) if m_up.any() else up_logit.sum() * 0
    m_rz = ~torch.isnan(rz)
    q = pinball(quant, torch.nan_to_num(rz), m_rz.float())
    m_lv = ~torch.isnan(lv)
    v = torch.nn.functional.smooth_l1_loss(logvol[m_lv], lv[m_lv]) if m_lv.any() else logvol.sum() * 0
    return bce + w_q * q + w_v * v, bce


@torch.no_grad()
def predict(model: KLineNet, pool: D.Pool, rows: np.ndarray, dev: torch.device, bs: int = 4096) -> Dict[str, np.ndarray]:
    model.eval()
    outs = {"logit": [], "quant": [], "logvol": []}
    for i in range(0, len(rows), bs):
        r = rows[i: i + bs]
        x = torch.from_numpy(pool.windows(r)).to(dev)
        s = torch.from_numpy(pool.scalars[r]).to(dev)
        lg, q, lv, _ = model(x, s)
        outs["logit"].append(lg.float().cpu().numpy())
        outs["quant"].append(q.float().cpu().numpy())
        outs["logvol"].append(lv.float().cpu().numpy())
    return {k: np.concatenate(v) if v else np.zeros((0,)) for k, v in outs.items()}


def train(args: argparse.Namespace, pool: D.Pool, dev: torch.device) -> KLineNet:
    model = KLineNet(d_model=args.d_model, layers=args.layers, heads=args.heads, dropout=args.dropout).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    rng = np.random.default_rng(args.seed)
    tr = pool.splits["train"]
    va = pool.splits["val"]
    va_fixed = rng.choice(va, size=min(len(va), args.val_samples), replace=False)

    def validate() -> tuple[float, float]:
        """(log loss of the up/down head, loss of the range + volatility heads) on validation."""
        pred = predict(model, pool, va_fixed, dev)
        y = pool.up[va_fixed]
        p = E.sigmoid(pred["logit"])
        m = ~np.isnan(y)
        ll = float(np.mean([E.log_loss(p[m[:, j], j], y[m[:, j], j]) for j in range(y.shape[1])]))
        rz = torch.from_numpy(pool.ret_z[va_fixed])
        q = pinball(torch.from_numpy(pred["quant"]), torch.nan_to_num(rz), (~torch.isnan(rz)).float()).item()
        lv = pool.logvol[va_fixed]
        mv = ~np.isnan(lv)
        v = float(np.mean(np.abs(pred["logvol"][mv] - lv[mv])))
        return ll, args.w_quantile * q + args.w_vol * v

    def snap() -> Dict[str, torch.Tensor]:
        return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    # Epoch 0: the untrained up/down head predicts exactly the normal odds. Training must beat this.
    best, _ = validate()
    best_state, best_epoch = snap(), 0
    best_aux, best_aux_state = math.inf, None
    bad = 0
    print(f"[train] {len(tr):,} train / {len(va):,} val / {len(pool.splits['test']):,} test windows, "
          f"{len(pool.tickers)} tickers, device {dev}")
    print(f"[train] epoch 0 (normal odds): val log loss {best:.5f}")

    for epoch in range(1, args.epochs + 1):
        model.train()
        t0 = time.time()
        rows = rng.choice(tr, size=min(len(tr), args.epoch_samples), replace=False)
        total = 0.0
        for i in range(0, len(rows), args.batch_size):
            x, s, up, rz, lv = batch(pool, rows[i: i + args.batch_size], dev)
            loss, _ = loss_fn(model(x, s), up, rz, lv, args.w_quantile, args.w_vol)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total += loss.item() * len(x)
        val_ll, val_aux = validate()
        print(f"[train] epoch {epoch}: train loss {total / len(rows):.4f}, val log loss {val_ll:.5f}, "
              f"val range/vol loss {val_aux:.5f} ({time.time() - t0:.0f}s)")
        if val_aux < best_aux:
            best_aux, best_aux_state = val_aux, snap()
        if val_ll < best - 1e-5:
            best, bad, best_state, best_epoch = val_ll, 0, snap(), epoch
        else:
            bad += 1
            if bad >= args.patience:
                print("[train] early stop")
                break
    if best_epoch == 0 and best_aux_state is not None:
        # No epoch beat the normal odds. Keep the trained range/volatility heads, and switch the
        # up/down adjustment off so that head outputs exactly the normal odds.
        print("[train] up/down head never beat the normal odds on validation; using normal odds")
        model.load_state_dict(best_aux_state)
        with torch.no_grad():
            model.adjust.weight.zero_()
            model.adjust.bias.zero_()
    else:
        print(f"[train] using epoch {best_epoch}")
        model.load_state_dict(best_state)
    return model


def summary_matrix(pool: D.Pool, rows: np.ndarray, chunk: int = 20000) -> np.ndarray:
    """Logistic-baseline features, built in chunks so the full windows never sit in memory at once."""
    parts = [E.summary_features(pool.windows(rows[i:i + chunk]), pool.scalars[rows[i:i + chunk]])
             for i in range(0, len(rows), chunk)]
    return np.concatenate(parts) if parts else np.zeros((0, 0))


def logistic_baseline(X: np.ndarray, y: np.ndarray) -> LogisticRegression:
    m = ~np.isnan(y)
    return LogisticRegression(max_iter=2000, C=1.0).fit(X[m], y[m].astype(int))


def evaluate_all(model: KLineNet, pool: D.Pool, dev: torch.device, args: argparse.Namespace) -> Dict:
    va, te = pool.splits["val"], pool.splits["test"]
    pv = predict(model, pool, va, dev)
    pt = predict(model, pool, te, dev)
    results: Dict[str, Dict] = {}
    calibration: Dict[str, Dict[str, float]] = {}
    rng = np.random.default_rng(args.seed)
    tr = pool.splits["train"]
    tr_rows = rng.choice(tr, size=min(len(tr), args.baseline_samples), replace=False)
    X_tr, X_va, X_te = summary_matrix(pool, tr_rows), summary_matrix(pool, va), summary_matrix(pool, te)
    for j, (key, h) in enumerate(F.HORIZONS.items()):
        yv, yt = pool.up[va, j], pool.up[te, j]
        mv, mt = ~np.isnan(yv), ~np.isnan(yt)
        prior_v = E.logit(np.clip(pool.scalars[va][mv, 1 + j] + 0.5, 0.02, 0.98))
        cal = E.AdjustmentScale().fit(pv["logit"][mv, j], prior_v, yv[mv])
        qv = pv["quant"][mv, j]
        k = E.fit_range_scale(qv[:, 0], qv[:, 1], qv[:, 2], pool.ret_z[va][mv, j])
        calibration[key] = {"adjustment_scale": cal.a, "range_scale": k}
        if mt.sum() < 100:
            results[key] = {"available": False, "reason": "too few test outcomes", "n": int(mt.sum())}
            continue
        y = yt[mt]
        prior_t = E.logit(np.clip(pool.scalars[te][mt, 1 + j] + 0.5, 0.02, 0.98))
        p_model = cal(pt["logit"][mt, j], prior_t)
        p_raw = E.sigmoid(pt["logit"][mt, j])
        p_normal = np.clip(pool.scalars[te][mt, 1 + j] + 0.5, 0.01, 0.99)

        lr = logistic_baseline(X_tr, pool.up[tr_rows, j])
        lr_cal = E.Platt().fit(E.logit(lr.predict_proba(X_va[mv])[:, 1]), yv[mv])
        p_lr = lr_cal(E.logit(lr.predict_proba(X_te[mt])[:, 1]))

        m_sum = E.summarize(p_model, y)
        n_sum = E.summarize(p_normal, y)
        boot = B.month_block_bootstrap(p_model, p_normal, y, pool.dates[te][mt],
                                       block_months=B.BLOCK_MONTHS[key], seed=args.seed)
        q = pt["quant"][mt, j]
        rz = pool.ret_z[te][mt, j]
        lo = q[:, 1] - k * (q[:, 1] - q[:, 0])
        hi = q[:, 1] + k * (q[:, 2] - q[:, 1])
        coverage = float(np.mean((rz >= lo) & (rz <= hi)))
        results[key] = {
            "available": True,
            "horizon_days": h,
            "model": m_sum,
            "model_uncalibrated": E.summarize(p_raw, y),
            "normal_odds": n_sum,
            "logistic_baseline": E.summarize(p_lr, y),
            "bootstrap_vs_normal": boot,
            "gate": E.gate(m_sum, n_sum, boot),
            "reliability": E.reliability(p_model, y),
            "range_coverage_p10_p90": coverage,
            "range_gate_passed": bool(E.RANGE_COVERAGE[0] <= coverage <= E.RANGE_COVERAGE[1]),
            "prob_spread": {"p05": float(np.quantile(p_model, 0.05)), "p95": float(np.quantile(p_model, 0.95))},
        }
    # Volatility: realized 21-day swings are on average below the past year's, so "no change" is a
    # weak baseline. The model must also beat a constant (the training-period median ratio), by a
    # margin, consistently across 1-month blocks.
    lv = pool.logvol[te]
    mlv = ~np.isnan(lv)
    lv_tr = pool.logvol[pool.splits["train"]]
    typical = float(np.nanmedian(lv_tr))
    err_model = np.abs(pt["logvol"][mlv] - lv[mlv])
    err_none = np.abs(lv[mlv])
    err_typ = np.abs(typical - lv[mlv])
    best_base = err_typ if err_typ.mean() <= err_none.mean() else err_none
    vboot = B.block_bootstrap(best_base - err_model, pool.dates[te][mlv], block_months=1, seed=args.seed)
    mae_model = float(err_model.mean())
    vol = {
        "mae_model": mae_model,
        "mae_no_change": float(err_none.mean()),
        "mae_typical": float(err_typ.mean()),
        "typical_log_ratio": typical,
        "corr": float(np.corrcoef(pt["logvol"][mlv], lv[mlv])[0, 1]) if mlv.sum() > 2 else float("nan"),
        "bootstrap": vboot,
        "passed": bool(mae_model < 0.95 * float(best_base.mean()) and vboot["win_share"] >= B.MIN_BOOT_WIN),
    }
    return {"horizons": results, "calibration": calibration, "volatility": vol}


class _Export(torch.nn.Module):
    def __init__(self, m: KLineNet) -> None:
        super().__init__()
        self.m = m

    def forward(self, x, s):
        up_logit, quant, logvol, _ = self.m(x, s)
        return up_logit, quant, logvol


def export_onnx(model: KLineNet, path: Path) -> None:
    model = model.to("cpu").eval()
    # The wrapper must be in eval mode too: the exporter restores the wrapper's mode afterwards,
    # which would otherwise switch the whole model back to training (dropout on).
    wrapper = _Export(model).eval()
    x = torch.zeros(2, F.LOOKBACK, len(F.CHANNELS))
    s = torch.zeros(2, len(F.SCALARS))
    torch.onnx.export(
        wrapper, (x, s), str(path), input_names=["x", "s"],
        output_names=["up_logit", "quantiles", "logvol"],
        dynamic_axes={"x": {0: "batch"}, "s": {0: "batch"}, "up_logit": {0: "batch"},
                      "quantiles": {0: "batch"}, "logvol": {0: "batch"}},
        opset_version=17, dynamo=False,
    )
    import onnxruntime as ort

    rng = np.random.default_rng(0)
    xt = rng.normal(size=(4, F.LOOKBACK, len(F.CHANNELS))).astype(np.float32)
    st = (rng.normal(size=(4, len(F.SCALARS))) * 0.05).astype(np.float32)
    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    got = sess.run(None, {"x": xt, "s": st})
    model.eval()
    with torch.no_grad():
        want = [w.numpy() for w in model(torch.from_numpy(xt), torch.from_numpy(st))[:3]]
    for name, g, w in zip(("up_logit", "quantiles", "logvol"), got, want):
        if g.shape != w.shape or not np.allclose(g, w, atol=1e-4):
            raise RuntimeError(f"ONNX export does not match the PyTorch model ({name})")


def write_report(meta: Dict, path: Path) -> None:
    lines = [
        "# K-line up/down model: test report", "",
        f"Created {meta['created']}. {meta['data']['n_tickers']} tickers. "
        f"Train through {meta['data']['train_end']}, validation through {meta['data']['val_end']}, "
        f"test from then to {meta['data']['test_last_date']}.", "",
        "| Horizon | Test windows | Brier model | Brier normal odds | Brier logistic | Log loss model | Log loss normal | ECE | AUC | Win share (months) | Gate |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for key, r in meta["evaluation"]["horizons"].items():
        if not r.get("available"):
            lines.append(f"| {key} | {r.get('n', 0)} | n/a | | | | | | | | not enough data |")
            continue
        m, n, lg, b = r["model"], r["normal_odds"], r["logistic_baseline"], r["bootstrap_vs_normal"]
        lines.append(
            f"| {key} | {m['n']:,} | {m['brier']:.5f} | {n['brier']:.5f} | {lg['brier']:.5f} | {m['log_loss']:.5f} | "
            f"{n['log_loss']:.5f} | {m['ece']:.4f} | {m['auc']:.3f} | {b['win_share']:.2f} | "
            f"{'PASS' if r['gate']['passed'] else 'fail'} |"
        )
    lines += ["", "Gate: lower Brier and log loss than the normal odds, ECE <= "
              f"{E.MAX_ECE}, and better in >= {B.MIN_BOOT_WIN:.1%} of block-bootstrap resamples (blocks of "
              f"{B.BLOCK_MONTHS} months per horizon).", ""]
    for key, r in meta["evaluation"]["horizons"].items():
        if not r.get("available"):
            continue
        lines += [f"## {key}: when the model said X%, how often was the stock up?", "",
                  "| Predicted | Cases | Avg predicted | Actually up |", "| --- | --- | --- | --- |"]
        for b in r["reliability"]:
            lines.append(f"| {b['from']:.0%}-{b['to']:.0%} | {b['count']:,} | {b['avg_pred']:.1%} | {b['actual_up']:.1%} |")
        lines += ["", f"Likely-range (10th-90th percentile) coverage on test: {r['range_coverage_p10_p90']:.1%} (target 80%).", ""]
    v = meta["evaluation"]["volatility"]
    lines += [f"Volatility forecast: MAE {v['mae_model']:.3f} vs {v['mae_no_change']:.3f} for 'same as past year' and "
              f"{v['mae_typical']:.3f} for the typical ratio (corr {v['corr']:.2f}, win share "
              f"{v['bootstrap']['win_share']:.2f}): {'PASS' if v['passed'] else 'fail'}.", ""]
    path.write_text("\n".join(lines))


def main(argv: Optional[list] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--universe", type=Path, default=Path(__file__).resolve().parent / "universe.txt")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--train-end", default=D.TRAIN_END)
    ap.add_argument("--val-end", default=D.VAL_END)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--patience", type=int, default=4)
    ap.add_argument("--epoch-samples", type=int, default=400_000)
    ap.add_argument("--val-samples", type=int, default=200_000)
    ap.add_argument("--baseline-samples", type=int, default=300_000)
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-2)
    ap.add_argument("--d-model", type=int, default=64)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--dropout", type=float, default=0.2)
    ap.add_argument("--w-quantile", type=float, default=0.5)
    ap.add_argument("--w-vol", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args(argv)
    if args.limit and args.out.resolve() == OUT.resolve():
        ap.error("--limit is a smoke run: pass --out so the deployed model in saved_models/kline is not overwritten")

    seed_all(args.seed)
    tickers = read_universe(args.universe)
    if args.limit:
        tickers = tickers[: args.limit]
    pool = D.load_cached_pool(tickers, args.train_end, args.val_end)
    dev = device()
    model = train(args, pool, dev)
    ev = evaluate_all(model, pool, dev, args)

    # Build every artifact in a staging folder and check it before replacing the served model, so a
    # failed export can never leave a new model.onnx next to the previous model's meta.json.
    stage = args.out.with_name(args.out.name + ".staging")
    if stage.exists():
        shutil.rmtree(stage)
    stage.mkdir(parents=True)
    torch.save(model.state_dict(), stage / "model.pt")
    export_onnx(model, stage / "model.onnx")
    te = pool.splits["test"]
    meta = {
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "feature_version": F.FEATURE_VERSION,
        "channels": F.CHANNELS,
        "scalars": F.SCALARS,
        "lookback": F.LOOKBACK,
        "horizons": F.HORIZONS,
        "quantiles": list(QUANTILES),
        "architecture": {"d_model": args.d_model, "layers": args.layers, "heads": args.heads},
        "data": {
            "n_tickers": len(pool.tickers), "tickers": pool.tickers,
            "train_end": args.train_end, "val_end": args.val_end,
            "test_last_date": str(pool.dates[te].max()) if len(te) else None,
            "windows": {k: int(len(v)) for k, v in pool.splits.items()},
        },
        "evaluation": ev,
        "config": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
    }
    (stage / "meta.json").write_text(json.dumps(meta, indent=1))
    write_report(meta, stage / "report.md")
    _replace_dir(stage, args.out)
    print((args.out / "report.md").read_text())
    return 0


def _replace_dir(stage: Path, out: Path) -> None:
    """Swap the checked staging folder into place; the previous model is kept until the swap succeeds."""
    old = out.with_name(out.name + ".previous")
    if old.exists():
        shutil.rmtree(old)
    if out.exists():
        out.rename(old)
    stage.rename(out)
    if old.exists():
        shutil.rmtree(old)


if __name__ == "__main__":
    raise SystemExit(main())
