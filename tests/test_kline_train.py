"""Training options: data on the device, the Muon parameter split, and sweep runs that never touch test data."""

from __future__ import annotations

import argparse
import json
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from kline_model import dataset as D
from kline_model import evaluate as E
from kline_model import train as T
from kline_model.model import KLineNet
from tests.test_kline import market_and_context, synthetic

CPU = torch.device("cpu")


def small_pool() -> D.Pool:
    n = 4500
    frames = {"AAA": synthetic(n, 1), "BBB": synthetic(n, 2)}
    m, ctx = market_and_context(n)
    return D.build_pool(frames, m, ctx, str(m.index[2500].date()), str(m.index[3500].date()))


def args(**kw) -> argparse.Namespace:
    base = dict(d_model=16, layers=1, heads=2, dropout=0.0, lr=1e-3, weight_decay=0.01, seed=0, val_samples=500,
                epochs=1, patience=1, epoch_samples=512, batch_size=128, w_quantile=0.5, w_vol=0.2,
                optimizer="adamw", gpu_data=False, bf16=False)
    base.update(kw)
    return argparse.Namespace(**base)


def test_device_feeder_gathers_the_same_batch_as_numpy():
    pool = small_pool()
    rows = pool.splits["train"][[0, 7, 300, -1]]
    host, dev = T.Feeder(pool, CPU, on_device=False)(rows), T.Feeder(pool, CPU, on_device=True)(rows)
    for a, b in zip([*host[0], *host[1:]], [*dev[0], *dev[1:]]):
        np.testing.assert_array_equal(a.numpy(), b.numpy())  # NaN labels compare equal here
    np.testing.assert_array_equal(dev[0][0].numpy(), pool.windows(rows))
    np.testing.assert_array_equal(dev[0][1].numpy(), pool.month_windows(rows))


def test_muon_takes_only_hidden_matrices():
    model = KLineNet(d_model=16, layers=1, heads=2)
    muon, adamw = T.optimizers(model, args(optimizer="muon"))
    names = {id(p): n for n, p in model.named_parameters()}
    on_muon = {names[id(p)] for g in muon.param_groups for p in g["params"]}
    on_adamw = {names[id(p)] for g in adamw.param_groups for p in g["params"]}
    assert on_muon | on_adamw == set(names.values()) and not on_muon & on_adamw
    assert "encoder.0.qkv.weight" in on_muon and "trunk.1.weight" in on_muon
    # output heads, input projections, positions and biases stay on AdamW
    for n in ("adjust.weight", "beat_adjust.weight", "scalar_proj.weight", "month_stem.0.weight", "pos",
              "encoder.0.qkv.bias"):
        assert n in on_adamw


@pytest.mark.parametrize("flags", [["--validate-only"], ["--sample", "5"], ["--limit", "5"]])
def test_trial_runs_refuse_to_overwrite_the_saved_model(flags):
    with pytest.raises(SystemExit) as e:
        T.main(flags)
    assert e.value.code == 2


def test_validate_only_writes_validation_scores_without_test_metrics(tmp_path):
    pool = small_pool()
    a = args(gpu_data=True, optimizer="muon", out=tmp_path)
    model, history = T.train(a, pool, CPU)
    T.write_validation(a, pool, np.full(4, 0.5), history)
    got = json.loads((tmp_path / "validation.json").read_text())
    assert [h["epoch"] for h in got["epochs"]] == [0, 1]
    assert got["best_epoch"] == history["best_epoch"]
    assert got["best_val_log_loss"] == got["epochs"][got["best_epoch"]]["val_log_loss"]
    assert "test" not in got["windows"] and "evaluation" not in got


def test_run_config_writes_repo_paths_relative(tmp_path):
    # meta.json is committed and public, so it must not record the training machine's home directory.
    args = argparse.Namespace(universe=T.ROOT / "kline_model" / "universe.txt", out=tmp_path / "run", lr=3e-4)
    cfg = T.run_config(args)
    assert cfg["universe"] == "kline_model/universe.txt"
    assert cfg["out"] == str(tmp_path / "run")
    assert cfg["lr"] == 3e-4
    json.dumps(cfg)


def test_epoch_choice_scores_up_down_only():
    pool = SimpleNamespace(up=np.array([[1.0, 0.0], [0.0, np.nan]]), beat=np.array([[1.0, 1.0], [1.0, 1.0]]))
    logits = np.array([[0.4, -0.2], [-0.1, 0.3]])
    rows = np.array([0, 1])
    got = T.mean_log_loss({"up": logits, "beat": np.full((2, 2), -9.0)}, pool, rows)
    p = E.sigmoid(logits)
    expected = (E.log_loss(p[:, 0], np.array([1.0, 0.0])) + E.log_loss(p[:1, 1], np.array([0.0]))) / 2
    assert got == pytest.approx(expected)
    assert got == T.mean_log_loss({"up": logits, "beat": np.full((2, 2), 9.0)}, pool, rows)
