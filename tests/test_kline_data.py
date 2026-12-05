"""Universe parsing and FRED parsing for kline_model.data (offline)."""

from __future__ import annotations

import pandas as pd
import pytest

from kline_model import data as KD


def test_universe_marks_train_only(tmp_path):
    p = tmp_path / "u.txt"
    p.write_text("# comment\nspy\nTLT train-only  # bonds\n\nAAPL\nSPY\n")
    assert KD.read_universe(p) == ["SPY", "TLT", "AAPL"]
    assert KD.read_served(p) == ["SPY", "AAPL"]


@pytest.mark.parametrize("line", ["TLT training", "TLT train-only extra"])
def test_universe_rejects_unknown_marks(tmp_path, line):
    p = tmp_path / "u.txt"
    p.write_text(f"SPY\n{line}\n")
    with pytest.raises(ValueError, match="line 2"):
        KD.read_universe(p)


def test_universe_marks_can_combine(tmp_path):
    p = tmp_path / "u.txt"
    p.write_text("SPY no-beat\nTLT train-only\nXYZ no-beat train-only\nAAPL\n")
    assert KD.read_served(p) == ["SPY", "AAPL"]
    assert KD.read_no_beat(p) == ["SPY", "XYZ"]


def test_shipped_universe_serves_no_bond_or_commodity_etf():
    served = set(KD.read_served())
    assert not served & {"TLT", "IEF", "HYG", "LQD", "GLD", "SLV"}
    assert {"SPY", "AAPL"} <= served
    assert {"SPY", "VTI"} <= set(KD.read_no_beat())


def test_fred_missing_days_are_dropped_not_filled():
    text = "observation_date,DGS10\n2020-01-02,1.88\n2020-01-03,.\n2020-01-06,1.81\n"
    s = KD.parse_fred_csv(text, "DGS10")
    assert list(s.index) == [pd.Timestamp("2020-01-02"), pd.Timestamp("2020-01-06")]
    assert s.tolist() == [1.88, 1.81]
    assert s.name == "DGS10"


def test_fred_rejects_duplicate_dates():
    text = "observation_date,X\n2020-01-02,1\n2020-01-02,2\n"
    with pytest.raises(ValueError, match="duplicated"):
        KD.parse_fred_csv(text, "X")
