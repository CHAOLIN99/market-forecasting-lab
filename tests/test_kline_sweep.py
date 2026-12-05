"""The sweep table ranks runs by validation log loss and warns when runs used different tickers."""

from __future__ import annotations

import json

from kline_model import sweep


def run(root, name, loss, tickers=("AAA", "BBB")):
    d = root / name
    d.mkdir()
    epochs = [{"epoch": 0, "val_log_loss": 0.70}, {"epoch": 1, "val_log_loss": loss, "seconds": 30.0}]
    (d / "validation.json").write_text(json.dumps({
        "best_val_log_loss": loss, "best_epoch": 1, "normal_odds_val_log_loss": 0.70,
        "epochs": epochs, "tickers": list(tickers)}))


def test_table_ranks_by_validation_loss(tmp_path):
    run(tmp_path, "worse", 0.69)
    run(tmp_path, "better", 0.68)
    rows = sweep.table(tmp_path).splitlines()[2:]
    assert rows[0].startswith("| better | 1 | 0.68000 | 0.70000 | +0.02000 | 30 |")
    assert rows[1].startswith("| worse |")
    assert "Warning" not in sweep.table(tmp_path)


def test_table_warns_when_tickers_differ(tmp_path):
    run(tmp_path, "a", 0.69)
    run(tmp_path, "b", 0.68, tickers=("CCC",))
    assert "not comparable" in sweep.table(tmp_path)
