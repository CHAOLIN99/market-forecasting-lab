"""
Train, calibrate, evaluate and export the K-line model: up/down and "beats the S&P 500" odds for
1 month and 3 months, each gated separately on the served tickers' test period.

    python -m kline_model.train                          # full run (cluster)
    python -m kline_model.train --limit 40 --epochs 3 --out /tmp/kline_smoke   # quick check (--out required)
    python -m kline_model.train --sample 40 --validate-only --out results/kline_sweep/base  # sweep run

--validate-only stops after training and writes validation.json (validation scores per epoch); it
never computes a test-period number, so sweep settings are chosen on validation only.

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
from kline_model.data import read_no_beat, read_served, read_universe
from kline_model.model import QUANTILES, KLineNet, pinball

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "saved_models" / "kline"
SAMPLE_SEED = 0  # --sample draws the same tickers whatever --seed is, so sweep runs compare like with like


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


def inputs(pool: D.Pool, rows: np.ndarray, dev: torch.device):
    x = torch.from_numpy(pool.windows(rows)).to(dev)
    m = torch.from_numpy(pool.month_windows(rows)).to(dev)
    s = torch.from_numpy(pool.scalars[rows]).to(dev)
    return x, m, s


LABELS = ("up", "beat", "ret_z", "logvol")


class Feeder:
    """Training batches. With on_device the pool arrays are copied to the device once and gathered
    there, which removes the per-batch host-to-device copy (the windows overlap heavily)."""

    def __init__(self, pool: D.Pool, dev: torch.device, on_device: bool) -> None:
        self.pool, self.dev, self.on_device = pool, dev, on_device
        if on_device:
            names = ("channels", "months", "scalars", *LABELS)
            self.arr = {k: torch.from_numpy(getattr(pool, k)).to(dev) for k in names}
            self.day_offs = torch.arange(-F.LOOKBACK + 1, 1, device=dev)
            self.month_offs = torch.from_numpy(F.month_rows(0)).to(dev)

    def __call__(self, rows: np.ndarray):
        if not self.on_device:
            labels = (torch.from_numpy(getattr(self.pool, k)[rows]).to(self.dev) for k in LABELS)
            return (inputs(self.pool, rows, self.dev), *labels)
        r = torch.from_numpy(rows).to(self.dev)
        a = self.arr
        xin = (a["channels"][r[:, None] + self.day_offs], a["months"][r[:, None] + self.month_offs], a["scalars"][r])
        return (xin, *(a[k][r] for k in LABELS))


MUON_MODULES = ("encoder.", "month_encoder.", "trunk.")


def optimizers(model: KLineNet, args: argparse.Namespace) -> list:
    """AdamW for everything, or Muon for the hidden 2D weight matrices and AdamW for the rest."""
    if args.optimizer == "adamw":
        return [torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)]
    if not hasattr(torch.optim, "Muon"):
        raise SystemExit(f"--optimizer muon needs torch.optim.Muon (torch >= 2.9); this is torch {torch.__version__}")
    # Muon is meant for hidden layers only: the input stems, positions, norms, biases and output
    # heads stay on AdamW.
    hidden, rest = [], []
    for name, p in model.named_parameters():
        (hidden if p.ndim == 2 and name.startswith(MUON_MODULES) else rest).append(p)
    return [
        torch.optim.Muon(hidden, lr=args.lr, weight_decay=args.weight_decay, adjust_lr_fn="match_rms_adamw"),
        torch.optim.AdamW(rest, lr=args.lr, weight_decay=args.weight_decay),
    ]


def _bce(logit: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    m = ~torch.isnan(y)
    return torch.nn.functional.binary_cross_entropy_with_logits(logit[m], y[m]) if m.any() else logit.sum() * 0


def loss_fn(out, up, bt, rz, lv, w_q: float, w_v: float):
    up_logit, beat_logit, quant, logvol, _ = out
    m_rz = ~torch.isnan(rz)
    q = pinball(quant, torch.nan_to_num(rz), m_rz.float())
    m_lv = ~torch.isnan(lv)
    v = torch.nn.functional.smooth_l1_loss(logvol[m_lv], lv[m_lv]) if m_lv.any() else logvol.sum() * 0
    return _bce(up_logit, up) + _bce(beat_logit, bt) + w_q * q + w_v * v


@torch.no_grad()
def predict(model: KLineNet, pool: D.Pool, rows: np.ndarray, dev: torch.device, bs: int = 4096) -> Dict[str, np.ndarray]:
    model.eval()
    outs = {"up": [], "beat": [], "quant": [], "logvol": []}
    for i in range(0, len(rows), bs):
        up, bt, q, lv, _ = model(*inputs(pool, rows[i: i + bs], dev))
        outs["up"].append(up.float().cpu().numpy())
        outs["beat"].append(bt.float().cpu().numpy())
        outs["quant"].append(q.float().cpu().numpy())
        outs["logvol"].append(lv.float().cpu().numpy())
    return {k: np.concatenate(v) if v else np.zeros((0,)) for k, v in outs.items()}


def mean_log_loss(pred: Dict[str, np.ndarray], pool: D.Pool, rows: np.ndarray) -> float:
    """Mean validation log loss of up/down over every horizon with known labels. Only up/down picks
    the epoch: "beats the S&P 500" is not served (docs/kline_data_plan.md, decision 9)."""
    y = pool.up[rows]
    p = E.sigmoid(pred["up"])
    losses = []
    for j in range(y.shape[1]):
        m = ~np.isnan(y[:, j])
        if m.any():
            losses.append(E.log_loss(p[m, j], y[m, j]))
    return float(np.mean(losses))


def train(args: argparse.Namespace, pool: D.Pool, dev: torch.device) -> tuple[KLineNet, Dict]:
    """The model at the epoch validation picked, and {"best_epoch", "epochs": one record per epoch (0 = the normal odds)}."""
    model = KLineNet(d_model=args.d_model, layers=args.layers, heads=args.heads, dropout=args.dropout).to(dev)
    opts = optimizers(model, args)
    feed = Feeder(pool, dev, args.gpu_data)
    # BF16 only speeds up training steps. Validation and evaluation run in float32, the precision
    # of the exported ONNX model, so the epoch choice and the gate score the model the site would run.
    amp = torch.autocast(dev.type, dtype=torch.bfloat16, enabled=args.bf16)
    rng = np.random.default_rng(args.seed)
    tr = pool.splits["train"]
    va = pool.splits["val"]
    va_fixed = rng.choice(va, size=min(len(va), args.val_samples), replace=False)

    def validate() -> tuple[float, float]:
        """(log loss of the two probability heads, loss of the range + volatility heads) on validation."""
        pred = predict(model, pool, va_fixed, dev)
        ll = mean_log_loss(pred, pool, va_fixed)
        rz = torch.from_numpy(pool.ret_z[va_fixed])
        q = pinball(torch.from_numpy(pred["quant"]), torch.nan_to_num(rz), (~torch.isnan(rz)).float()).item()
        lv = pool.logvol[va_fixed]
        mv = ~np.isnan(lv)
        v = float(np.mean(np.abs(pred["logvol"][mv] - lv[mv])))
        return ll, args.w_quantile * q + args.w_vol * v

    def snap() -> Dict[str, torch.Tensor]:
        return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    # Epoch 0: the untrained probability heads predict exactly the normal odds. Training must beat this.
    best, aux0 = validate()
    history = [{"epoch": 0, "val_log_loss": best, "val_range_vol_loss": aux0}]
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
            xin, up, bt, rz, lv = feed(rows[i: i + args.batch_size])
            with amp:
                out = model(*xin)
            loss = loss_fn([o.float() for o in out], up, bt, rz, lv, args.w_quantile, args.w_vol)
            for opt in opts:
                opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            for opt in opts:
                opt.step()
            total += loss.item() * len(up)
        val_ll, val_aux = validate()
        history.append({"epoch": epoch, "train_loss": total / len(rows), "val_log_loss": val_ll,
                        "val_range_vol_loss": val_aux, "seconds": round(time.time() - t0, 1)})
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
        # No epoch beat the normal odds. Keep the trained range/volatility heads, and switch both
        # probability adjustments off so those heads output exactly the normal odds.
        print("[train] probability heads never beat the normal odds on validation; using normal odds")
        model.load_state_dict(best_aux_state)
        with torch.no_grad():
            for layer in (model.adjust, model.beat_adjust):
                layer.weight.zero_()
                layer.bias.zero_()
    else:
        print(f"[train] using epoch {best_epoch}")
        model.load_state_dict(best_state)
    return model, {"best_epoch": best_epoch, "epochs": history}


def summary_matrix(pool: D.Pool, rows: np.ndarray, chunk: int = 20000) -> np.ndarray:
    """Logistic-baseline features, built in chunks so the full windows never sit in memory at once."""
    parts = [E.summary_features(pool.windows(rows[i:i + chunk]), pool.scalars[rows[i:i + chunk]])
             for i in range(0, len(rows), chunk)]
    return np.concatenate(parts) if parts else np.zeros((0, 0))


def logistic_baseline(X: np.ndarray, y: np.ndarray) -> LogisticRegression:
    m = ~np.isnan(y)
    return LogisticRegression(max_iter=2000, C=1.0).fit(X[m], y[m].astype(int))


def _gate_outcome(name: str, j: int, key: str, pv: Dict, pt: Dict, pool: D.Pool, va: np.ndarray,
                  te: np.ndarray, X: Dict[str, np.ndarray], tr_rows: np.ndarray, seed: int) -> tuple[float, Dict]:
    """Calibrate one outcome/horizon on validation and run the honesty gate on test."""
    labels = getattr(pool, name)
    col = 1 + j if name == "up" else 1 + len(F.HORIZONS) + j  # this outcome's normal odds in SCALARS
    yv, yt = labels[va, j], labels[te, j]
    mv, mt = ~np.isnan(yv), ~np.isnan(yt)
    if mv.sum() < 100:
        # a = 0 is the normal odds: without validation evidence the model's adjustment is not used
        return 0.0, {"available": False, "reason": "too few validation outcomes", "n": int(mt.sum())}
    prior_v = E.logit(np.clip(pool.scalars[va][mv, col] + 0.5, B.NORMAL_CLIP, 1 - B.NORMAL_CLIP))
    cal = E.AdjustmentScale().fit(pv[name][mv, j], prior_v, yv[mv])
    if mt.sum() < 100:
        return cal.a, {"available": False, "reason": "too few test outcomes", "n": int(mt.sum())}
    y = yt[mt]
    prior_t = E.logit(np.clip(pool.scalars[te][mt, col] + 0.5, B.NORMAL_CLIP, 1 - B.NORMAL_CLIP))
    p_model = cal(pt[name][mt, j], prior_t)
    p_normal = np.clip(pool.scalars[te][mt, col] + 0.5, B.NORMAL_CLIP, 1 - B.NORMAL_CLIP)
    lr = logistic_baseline(X["train"], labels[tr_rows, j])
    lr_cal = E.Platt().fit(E.logit(lr.predict_proba(X["val"][mv])[:, 1]), yv[mv])
    p_lr = lr_cal(E.logit(lr.predict_proba(X["test"][mt])[:, 1]))
    m_sum, n_sum = E.summarize(p_model, y), E.summarize(p_normal, y)
    boot = B.month_block_bootstrap(p_model, p_normal, y, pool.dates[te][mt],
                                   block_months=B.BLOCK_MONTHS[key], seed=seed)
    return cal.a, {
        "available": True,
        "horizon_days": F.HORIZONS[key],
        "model": m_sum,
        "model_uncalibrated": E.summarize(E.sigmoid(pt[name][mt, j]), y),
        "normal_odds": n_sum,
        "logistic_baseline": E.summarize(p_lr, y),
        "bootstrap_vs_normal": boot,
        "gate": E.gate(m_sum, n_sum, boot),
        "reliability": E.reliability(p_model, y),
        "normal_reliability": E.reliability(p_normal, y),
        "prob_spread": {"p05": float(np.quantile(p_model, 0.05)), "p95": float(np.quantile(p_model, 0.95))},
    }


def evaluate_all(model: KLineNet, pool: D.Pool, dev: torch.device, args: argparse.Namespace, served: set) -> Dict:
    """Calibration and gates use served tickers only, so the verdict matches what the site can show."""
    va = D.served_rows(pool, pool.splits["val"], served)
    te = D.served_rows(pool, pool.splits["test"], served)
    # Fit rows start the day after train end (same cut as validation: dates > train_end). Training-period
    # quantiles are too narrow because the network fit them in-sample. Score years start after val end.
    train_end = np.datetime64(args.train_end, "D")
    fit_from = train_end + np.timedelta64(1, "D")
    val_end = datetime.strptime(args.val_end, "%Y-%m-%d").date()
    if (val_end.month, val_end.day) != (12, 31):
        raise ValueError(
            f"walk-forward range scores whole calendar years; --val-end must be 31 December, got {args.val_end}"
        )
    first_year = val_end.year + 1
    rows = np.concatenate([va, te])
    pred = predict(model, pool, rows, dev)
    n_va = len(va)
    pv = {k: v[:n_va] for k, v in pred.items()}
    pt = {k: v[n_va:] for k, v in pred.items()}
    results: Dict[str, Dict] = {"up": {}, "beat": {}}
    calibration: Dict[str, Dict] = {}
    rng = np.random.default_rng(args.seed)
    tr = pool.splits["train"]
    tr_rows = rng.choice(tr, size=min(len(tr), args.baseline_samples), replace=False)
    X = {"train": summary_matrix(pool, tr_rows), "val": summary_matrix(pool, va), "test": summary_matrix(pool, te)}
    use = pool.dates[rows] >= fit_from
    idx = rows[use]
    quant = pred["quant"][use]
    sig = pool.scalars[idx, 0]
    for j, key in enumerate(F.HORIZONS):
        a_up, results["up"][key] = _gate_outcome("up", j, key, pv, pt, pool, va, te, X, tr_rows, args.seed)
        a_beat, results["beat"][key] = _gate_outcome("beat", j, key, pv, pt, pool, va, te, X, tr_rows, args.seed)
        y = pool.ret_z[idx, j].astype(np.float64)
        y[np.isnan(pool.up[idx, j])] = np.nan  # same rows the up/down gate treats as known
        wf = E.walk_forward_range(
            quant[:, j, 0], quant[:, j, 1], quant[:, j, 2], y, sig,
            pool.dates[idx], pool.end_known[idx], fit_from=fit_from, first_year=first_year,
        )
        calibration[key] = {
            "adjustment_scale": a_up, "beat_adjustment_scale": a_beat,
            "range": wf["bands"],
            "range_fit": {"from": str(fit_from), "outcomes_known_by": wf["outcomes_known_by"]},
        }
        res = results["up"][key]
        if wf["years"]:
            coverage = float(wf["coverage"])
            res["range_coverage_p10_p90"] = coverage
            res["range_gate_passed"] = bool(E.RANGE_COVERAGE[0] <= coverage <= E.RANGE_COVERAGE[1])
            res["range_walk_forward"] = {
                str(year): {"coverage": info["coverage"], "groups": info["groups"]}
                for year, info in wf["years"].items()
            }
    # Volatility: realized 21-day swings are on average below the past year's, so "no change" is a
    # weak baseline. The model must beat both it and a constant (the served tickers' training-period
    # median ratio) by 5%, and win against each in MIN_BOOT_WIN of block resamples. The 21-day
    # outcomes overlap like the 1-month up/down outcome, so the blocks are the same length.
    lv = pool.logvol[te]
    mlv = ~np.isnan(lv)
    typical = float(np.nanmedian(pool.logvol[D.served_rows(pool, pool.splits["train"], served)]))
    err_model = np.abs(pt["logvol"][mlv] - lv[mlv])
    err_none = np.abs(lv[mlv])
    err_typ = np.abs(typical - lv[mlv])
    dates = pool.dates[te][mlv]
    blocks = B.BLOCK_MONTHS["1m"]
    boot_none = B.block_bootstrap(err_none - err_model, dates, block_months=blocks, seed=args.seed)
    boot_typ = B.block_bootstrap(err_typ - err_model, dates, block_months=blocks, seed=args.seed)
    mae_model = float(err_model.mean())
    margin_ok = all(mae_model < 0.95 * float(e.mean()) for e in (err_none, err_typ))
    vol = {
        "mae_model": mae_model,
        "mae_no_change": float(err_none.mean()),
        "mae_typical": float(err_typ.mean()),
        "typical_log_ratio": typical,
        "corr": float(np.corrcoef(pt["logvol"][mlv], lv[mlv])[0, 1]) if mlv.sum() > 2 else float("nan"),
        "bootstrap_vs_no_change": boot_none,
        "bootstrap_vs_typical": boot_typ,
        "passed": bool(margin_ok and min(boot_none["win_share"], boot_typ["win_share"]) >= B.MIN_BOOT_WIN),
    }
    return {"horizons": results["up"], "beat": results["beat"], "calibration": calibration, "volatility": vol}


ONNX_OUTPUTS = ("up_logit", "beat_logit", "quantiles", "logvol")


class _Export(torch.nn.Module):
    def __init__(self, m: KLineNet) -> None:
        super().__init__()
        self.m = m

    def forward(self, x, m, s):
        up_logit, beat_logit, quant, logvol, _ = self.m(x, m, s)
        return up_logit, beat_logit, quant, logvol


def export_onnx(model: KLineNet, path: Path) -> None:
    model = model.to("cpu").eval()
    # The wrapper must be in eval mode too: the exporter restores the wrapper's mode afterwards,
    # which would otherwise switch the whole model back to training (dropout on).
    wrapper = _Export(model).eval()
    x = torch.zeros(2, F.LOOKBACK, len(F.CHANNELS))
    m = torch.zeros(2, F.MONTH_LOOKBACK, len(F.MONTH_CHANNELS))
    s = torch.zeros(2, len(F.SCALARS))
    torch.onnx.export(
        wrapper, (x, m, s), str(path), input_names=["x", "m", "s"],
        output_names=list(ONNX_OUTPUTS),
        dynamic_axes={name: {0: "batch"} for name in ("x", "m", "s", *ONNX_OUTPUTS)},
        opset_version=17, dynamo=False,
    )
    import onnxruntime as ort

    rng = np.random.default_rng(0)
    xt = rng.normal(size=(4, F.LOOKBACK, len(F.CHANNELS))).astype(np.float32)
    mt = rng.normal(size=(4, F.MONTH_LOOKBACK, len(F.MONTH_CHANNELS))).astype(np.float32)
    st = (rng.normal(size=(4, len(F.SCALARS))) * 0.05).astype(np.float32)
    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    got = sess.run(None, {"x": xt, "m": mt, "s": st})
    model.eval()
    with torch.no_grad():
        want = [w.numpy() for w in model(*(torch.from_numpy(a) for a in (xt, mt, st)))[:4]]
    for name, g, w in zip(ONNX_OUTPUTS, got, want):
        if g.shape != w.shape or not np.allclose(g, w, atol=1e-4):
            raise RuntimeError(f"ONNX export does not match the PyTorch model ({name})")


def _gate_table(title: str, results: Dict[str, Dict]) -> list:
    lines = [f"## {title}", "",
             "| Horizon | Test windows | Brier model | Brier normal odds | Brier logistic | Log loss model | Log loss normal | ECE | ECE normal | AUC | Win share (months) | Gate |",
             "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for key, r in results.items():
        if not r.get("available"):
            lines.append(f"| {key} | {r.get('n', 0)} | n/a | | | | | | | | | {r.get('reason', 'not enough data')} |")
            continue
        m, n, lg, b = r["model"], r["normal_odds"], r["logistic_baseline"], r["bootstrap_vs_normal"]
        lines.append(
            f"| {key} | {m['n']:,} | {m['brier']:.5f} | {n['brier']:.5f} | {lg['brier']:.5f} | {m['log_loss']:.5f} | "
            f"{n['log_loss']:.5f} | {m['ece']:.4f} | {n['ece']:.4f} | {m['auc']:.3f} | {b['win_share']:.2f} | "
            f"{'PASS' if r['gate']['passed'] else 'fail'} |"
        )
    return lines + [""]


def _reliability(title: str, what: str, results: Dict[str, Dict]) -> list:
    lines = []
    for key, r in results.items():
        if not r.get("available"):
            continue
        for who, field in (("the model", "reliability"), ("the normal odds", "normal_reliability")):
            lines += [f"### {key} {title}: when {who} said X%, how often did the stock {what}?", "",
                      "| Predicted | Cases | Avg predicted | Actual |", "| --- | --- | --- | --- |"]
            for b in r[field]:
                lines.append(f"| {b['from']:.0%}-{b['to']:.0%} | {b['count']:,} | {b['avg_pred']:.1%} | {b['actual_up']:.1%} |")
            lines.append("")
        if "range_coverage_p10_p90" in r:
            lines += ["",
                      f"Likely-range (10th-90th percentile) walk-forward coverage on 2022+: {r['range_coverage_p10_p90']:.1%} (target 80%).",
                      "Widths are refit each January on outcomes already known (served rows from 2018-01-01 on, never the training period) and scored on that year."]
            wf = r.get("range_walk_forward") or {}
            if wf:
                bits = [f"{year} {info['coverage']:.1%}" for year, info in wf.items()]
                lines.append("Coverage by year: " + ", ".join(bits) + ".")
                for year, info in wf.items():
                    groups = info.get("groups") or []
                    if groups:
                        shown = " / ".join("n/a" if v is None else f"{v:.1%}" for v in groups)
                        lines.append(f"{year} by volatility group (lowest to highest): {shown}.")
        lines.append("")
    return lines


def write_report(meta: Dict, path: Path) -> None:
    ev = meta["evaluation"]
    lines = [
        "# K-line model: test report", "",
        f"Created {meta['created']}. Trained on {meta['data']['n_tickers']} tickers; tested on the "
        f"{len(meta['data']['served'])} served ones. "
        f"Train through {meta['data']['train_end']}, validation through {meta['data']['val_end']}, "
        f"test from then to {meta['data']['test_last_date']}.", "",
    ]
    lines += _gate_table("Up vs down", ev["horizons"])
    lines += _gate_table("Beats the S&P 500 (not shown on the site, plan decision 9)", ev["beat"])
    no = meta["normal_odds"]
    weights = ", ".join(f"{k} {v:.2f}" for k, v in no["weights"].items())
    latest = ", ".join(f"{k} {v:.1%}" for k, v in no["latest"].items())
    lines += ["Normal odds = w x the stock's own 10-year rate + (1 - w) x the pooled rate of the served "
              f"tickers, w fitted on validation: {weights}. Pooled rates as of {no['as_of']}: {latest}.",
              "The decision to blend was made after seeing the v2 test period (2022+), so for the normal odds that "
              "period is not completely untouched (docs/kline_data_plan.md section 13).", ""]
    lines += ["Gate: lower Brier and log loss than the normal odds, ECE <= "
              f"{E.MAX_ECE}, and better in >= {B.MIN_BOOT_WIN:.1%} of block-bootstrap resamples (blocks of "
              f"{B.BLOCK_MONTHS} months per horizon).", ""]
    lines += _reliability("up vs down", "end higher", ev["horizons"])
    lines += _reliability("beats the S&P 500", "beat the S&P 500", ev["beat"])
    v = meta["evaluation"]["volatility"]
    lines += [f"Volatility forecast: MAE {v['mae_model']:.3f} vs {v['mae_no_change']:.3f} for 'same as past year' and "
              f"{v['mae_typical']:.3f} for the typical ratio (corr {v['corr']:.2f}, block win share "
              f"{v['bootstrap_vs_no_change']['win_share']:.2f} / {v['bootstrap_vs_typical']['win_share']:.2f}): "
              f"{'PASS' if v['passed'] else 'fail'}.", ""]
    path.write_text("\n".join(lines))


def main(argv: Optional[list] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--universe", type=Path, default=Path(__file__).resolve().parent / "universe.txt")
    ap.add_argument("--limit", type=int, default=0, help="first N universe tickers (smoke run)")
    ap.add_argument("--sample", type=int, default=0,
                    help="N universe tickers drawn at random with a fixed seed (sweep run)")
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
    ap.add_argument("--optimizer", choices=("adamw", "muon"), default="adamw")
    ap.add_argument("--gpu-data", action="store_true", help="keep the pool arrays on the training device")
    ap.add_argument("--bf16", action="store_true", help="BF16 autocast for training steps (CUDA only)")
    ap.add_argument("--validate-only", action="store_true",
                    help="stop after training and write validation.json; computes no test-period number")
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args(argv)
    if args.limit and args.sample:
        ap.error("pass --limit or --sample, not both")
    partial = args.limit or args.sample or args.validate_only
    if partial and args.out.resolve() == OUT.resolve():
        ap.error("--limit, --sample and --validate-only are trial runs: pass --out so saved_models/kline is not overwritten")

    seed_all(args.seed)
    tickers = read_universe(args.universe)
    if args.limit:
        tickers = tickers[: args.limit]
    if args.sample:
        if args.sample > len(tickers):
            ap.error(f"--sample {args.sample} is more than the {len(tickers)} universe tickers")
        pick = np.random.default_rng(SAMPLE_SEED).choice(len(tickers), size=args.sample, replace=False)
        tickers = [tickers[i] for i in sorted(pick)]
    served = set(read_served(args.universe))
    pool = D.load_cached_pool(tickers, args.train_end, args.val_end, set(read_no_beat(args.universe)), served)
    weights = D.fit_shrink_weights(pool, D.served_rows(pool, pool.splits["val"], served))
    D.apply_shrink(pool, weights)
    print(f"[train] normal-odds weights (1 = own rate only): {dict(zip(F.RATES, weights.round(2)))}")
    dev = device()
    if args.bf16 and dev.type != "cuda":
        ap.error(f"--bf16 needs a CUDA GPU; this run would use {dev.type}")
    model, history = train(args, pool, dev)
    if args.validate_only:
        write_validation(args, pool, weights, history)
        return 0
    ev = evaluate_all(model, pool, dev, args, served)

    # Build every artifact in a staging folder and check it before replacing the served model, so a
    # failed export can never leave a new model.onnx next to the previous model's meta.json.
    stage = args.out.with_name(args.out.name + ".staging")
    if stage.exists():
        shutil.rmtree(stage)
    stage.mkdir(parents=True)
    torch.save(model.state_dict(), stage / "model.pt")
    export_onnx(model, stage / "model.onnx")
    te = D.served_rows(pool, pool.splits["test"], served)
    meta = {
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "feature_version": F.FEATURE_VERSION,
        "channels": F.CHANNELS,
        "scalars": F.SCALARS,
        "lookback": F.LOOKBACK,
        "month_channels": F.MONTH_CHANNELS,
        "month_lookback": F.MONTH_LOOKBACK,
        "month_days": F.MONTH_DAYS,
        "horizons": F.HORIZONS,
        "quantiles": list(QUANTILES),
        "architecture": {"d_model": args.d_model, "layers": args.layers, "heads": args.heads},
        "data": {
            "n_tickers": len(pool.tickers), "tickers": pool.tickers,
            "served": [t for t in pool.tickers if t in served],
            "train_end": args.train_end, "val_end": args.val_end,
            "test_last_date": str(pool.dates[te].max()) if len(te) else None,
            "windows": {k: int(len(v)) for k, v in pool.splits.items()},
        },
        "normal_odds": normal_odds_meta(pool, weights),
        "evaluation": ev,
        "training": {**history, "torch": torch.__version__},
        "config": run_config(args),
    }
    (stage / "meta.json").write_text(json.dumps(meta, indent=1))
    write_report(meta, stage / "report.md")
    _replace_dir(stage, args.out)
    print((args.out / "report.md").read_text())
    return 0


def run_config(args: argparse.Namespace) -> Dict:
    """The run's arguments, with paths inside the repository written relative to it: the files are
    committed and served, so they must not carry a machine's home directory."""
    def show(v):
        if not isinstance(v, Path):
            return v
        r = v.resolve()
        return str(r.relative_to(ROOT)) if r.is_relative_to(ROOT) else str(v)
    return {k: show(v) for k, v in vars(args).items()}


def write_validation(args: argparse.Namespace, pool: D.Pool, weights: np.ndarray, history: Dict) -> None:
    """validation.json for a sweep run: settings, tickers and the per-epoch validation scores."""
    epochs = history["epochs"]
    best = epochs[history["best_epoch"]]
    out = {
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "feature_version": F.FEATURE_VERSION,
        "tickers": pool.tickers,
        "windows": {k: int(len(v)) for k, v in pool.splits.items() if k != "test"},
        "normal_odds_weights": {k: float(w) for k, w in zip(F.RATES, weights)},
        "best_epoch": best["epoch"],
        "best_val_log_loss": best["val_log_loss"],
        "normal_odds_val_log_loss": epochs[0]["val_log_loss"],
        "epochs": epochs,
        "config": run_config(args),
    }
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "validation.json").write_text(json.dumps(out, indent=1))
    print(f"[train] validation only: best epoch {best['epoch']}, val log loss {best['val_log_loss']:.5f} "
          f"(normal odds {epochs[0]['val_log_loss']:.5f}); wrote {args.out / 'validation.json'}")


def normal_odds_meta(pool: D.Pool, weights: np.ndarray) -> Dict:
    """Blend weights and the pooled rates serving needs (plan decision 10): the latest values and a monthly history."""
    series = pool.pooled_series.dropna()
    if series.empty:
        raise ValueError("no date has a pooled rate for every normal-odds column")
    monthly = series.groupby(series.index.to_period("M")).tail(1)
    return {
        "weights": {k: float(w) for k, w in zip(F.RATES, weights)},
        "as_of": str(series.index[-1].date()),
        "latest": {k: float(v) for k, v in series.iloc[-1].items()},
        "monthly": {"dates": [str(d.date()) for d in monthly.index],
                    **{k: [round(float(v), 5) for v in monthly[k]] for k in F.RATES}},
    }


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
