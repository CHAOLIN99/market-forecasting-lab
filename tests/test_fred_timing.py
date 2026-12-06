"""Research-pipeline macro timing: a FRED value is used only from the day it was published."""

from __future__ import annotations

import pandas as pd
import pytest

import data_pipeline as D
from config import FRED_SERIES


def test_daily_fred_series_wait_a_business_day_and_monthly_ones_45_days(tmp_path, monkeypatch):
    daily_dates = pd.to_datetime(["2024-01-04", "2024-01-05", "2024-01-08"])  # Thu, Fri, Mon
    month_dates = pd.date_range("2022-12-01", periods=14, freq="MS")
    raw = pd.DataFrame(index=daily_dates.union(month_dates), columns=FRED_SERIES, dtype=float)
    raw.loc[daily_dates, "VIXCLS"] = [10.0, 11.0, 12.0]
    raw.loc[month_dates, "UNRATE"] = range(14)
    raw.loc[month_dates, "CPIAUCSL"] = 100.0
    cache = tmp_path / "fred_raw.parquet"
    raw.to_parquet(cache)
    monkeypatch.setattr(D, "FRED_CACHE", cache)

    out = D.load_fred_features("2023-12-01", "2024-01-10")
    vix = out["VIXCLS"]
    # Thursday's 10 is published Friday; Friday's 11 on Monday; Monday's 12 on Tuesday.
    assert pd.isna(vix["2024-01-04"])
    assert vix["2024-01-05"] == 10.0 and vix["2024-01-07"] == 10.0
    assert vix["2024-01-08"] == 11.0
    assert vix["2024-01-09"] == 12.0 and vix["2024-01-10"] == 12.0
    # December 2023 (value 12) is published 45 days after 2023-12-01, i.e. 2024-01-15:
    # on 2024-01-10 the latest public figure is November's (11, public since 2023-12-16).
    assert out.loc["2024-01-10", "UNRATE"] == pytest.approx(11.0)
