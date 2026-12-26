"""Tests for evaluate.py: metrics by hand, fair scoring, no leakage in walk-forward."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from solarcast import evaluate as ev
from solarcast import storage
from solarcast.config import load_settings
from solarcast.ingest import energy_charts as ec

FIXTURES_DIR = Path(__file__).parent / "fixtures"


def _hours(start: str, end: str) -> pd.DatetimeIndex:
    return pd.date_range(start, end, freq="1h", tz="UTC", inclusive="left")


# --- metrics (worked out by hand) --------------------------------------------


def test_metrics_match_hand_calculation():
    actual = pd.Series([100.0, 200.0])
    forecast = pd.Series([110.0, 180.0])
    capacity = pd.Series([1000.0, 500.0])

    assert ev.mae(actual, forecast) == pytest.approx(15)
    assert ev.rmse(actual, forecast) == pytest.approx(np.sqrt(250))
    assert ev.nmae(actual, forecast, capacity) == pytest.approx((0.01 + 0.04) / 2)
    assert ev.skill(15, 30) == pytest.approx(0.5)
    assert ev.skill(60, 30) == pytest.approx(-1)


# --- which hours count -------------------------------------------------------


def test_daylight_mask_matches_a_real_day():
    # Real generation for the Berlin day 2024-06-01: every hour with
    # meaningful output is daylight, and what's left out is negligible.
    payload = json.loads((FIXTURES_DIR / "energy_charts_public_power.json").read_text())
    raw = ec.parse_production_series(payload)
    actual = storage._resample_hourly_mean(raw, "timestamp_utc", "value_mw")
    actual = actual.set_index("hour_utc")["value_mw"]

    daylight = ev.daylight_mask(actual.index, load_settings().locations)

    assert (actual[daylight] > 0).all()
    assert actual[~daylight].max() < 10  # MW, against a 22,500 MW peak


def test_winter_has_fewer_daylight_hours_than_summer():
    locations = load_settings().locations
    winter = ev.daylight_mask(_hours("2024-12-21", "2024-12-22"), locations).sum()
    summer = ev.daylight_mask(_hours("2024-06-21", "2024-06-22"), locations).sum()
    assert winter < 10 < 16 < summer


def test_capacity_uses_latest_month_already_started():
    capacity = pd.DataFrame(
        {
            "month": pd.to_datetime(["2024-01-01", "2024-02-01"], utc=True),
            "installed_mw": [80.0, 90.0],
        }
    )
    hours = pd.DatetimeIndex(["2024-01-31T23:00Z", "2024-02-01T00:00Z", "2024-04-10T00:00Z"])
    assert ev.capacity_for_hours(capacity, hours).tolist() == [80.0, 90.0, 90.0]


# --- scoring -----------------------------------------------------------------


def _baseline_frame(hours: pd.DatetimeIndex) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "actual_mw": 100.0,
            "persistence_mw": 120.0,
            "seasonal_naive_mw": 130.0,
            "official_mw": 110.0,
        },
        index=hours,
    )


def test_all_forecasts_are_scored_on_the_same_hours():
    hours = _hours("2024-06-01", "2024-06-02")
    frame = _baseline_frame(hours)
    # The official forecast has one terrible hour that persistence doesn't
    # cover. It must count for neither.
    frame.iloc[0, frame.columns.get_loc("persistence_mw")] = np.nan
    frame.iloc[0, frame.columns.get_loc("official_mw")] = 9999.0

    scores = ev.score_forecasts(frame, pd.Series(1000.0, index=hours), ev.BASELINES)

    assert (scores["hours"] == 23).all()
    assert scores.loc["official", "mae_mw"] == pytest.approx(10)
    assert scores.loc["official", "skill_vs_persistence"] == pytest.approx(0.5)
    assert scores.loc["persistence", "skill_vs_official"] == pytest.approx(-1)
    assert scores.loc["seasonal_naive", "nmae"] == pytest.approx(0.03)


def test_score_by_month_separates_months():
    hours = _hours("2024-06-30", "2024-07-02")
    frame = _baseline_frame(hours)
    frame.loc["2024-07-01":, "official_mw"] = 105.0

    scores = ev.score_by_month(frame, pd.Series(1000.0, index=hours), ["official_mw"])

    assert scores.loc[("2024-06", "official"), "mae_mw"] == pytest.approx(10)
    assert scores.loc[("2024-07", "official"), "mae_mw"] == pytest.approx(5)


# --- walk-forward ------------------------------------------------------------


def test_walk_forward_trains_only_on_what_was_known():
    hours = _hours("2024-01-01", "2024-05-01")
    data = pd.DataFrame({"x": range(len(hours)), "y": 1.0}, index=hours)
    seen = []

    def fit_predict(train, test):
        seen.append((train.index.max(), test.index.min(), test.index.max()))
        assert "y" not in test.columns  # the answers are hidden
        return test["x"]

    prediction = ev.walk_forward(data, "y", fit_predict, ev.last_months(hours, 2))

    # The forecast for 1 March is made at 08:00 UTC on 29 February, so
    # training may go up to the end of 28 February and no further.
    ts = pd.Timestamp
    assert seen == [
        (ts("2024-02-28T23:00Z"), ts("2024-03-01T00:00Z"), ts("2024-03-31T23:00Z")),
        (ts("2024-03-30T23:00Z"), ts("2024-04-01T00:00Z"), ts("2024-04-30T23:00Z")),
    ]
    # Every test hour predicted exactly once, in order.
    assert prediction.index.equals(_hours("2024-03-01", "2024-05-01"))
    assert (prediction == data["x"].loc[prediction.index]).all()


def test_walk_forward_without_training_data_fails_clearly():
    hours = _hours("2024-01-01", "2024-03-01")
    data = pd.DataFrame({"y": 1.0}, index=hours)
    with pytest.raises(ValueError, match="no training data"):
        ev.walk_forward(data, "y", lambda train, test: test, ev.last_months(hours, 2))


def test_last_months_skips_a_month_in_progress():
    months = ev.last_months(_hours("2024-01-01", "2024-04-15"), n_months=2)
    assert [str(month) for month in months] == ["2024-02", "2024-03"]
    # SMARD's month ends at midnight in Germany: 22:00 UTC is complete.
    almost = _hours("2024-01-01", "2024-04-01")[:-1]
    assert str(ev.last_months(almost)[-1]) == "2024-03"


# --- results table -----------------------------------------------------------


def test_main_prints_baseline_table(tmp_path, monkeypatch, capsys):
    hours = _hours("2024-06-01", "2024-07-10")
    mw = pd.Series(np.where(hours.hour < 12, 100.0, 200.0) + hours.day_of_year)
    db_path = tmp_path / "test.duckdb"
    con = storage.connect(db_path)
    storage._write_table(con, "actuals", pd.DataFrame({"hour_utc": hours, "solar_mw": mw}))
    storage._write_table(
        con, "official_forecast", pd.DataFrame({"hour_utc": hours, "solar_mw": mw + 1})
    )
    month = pd.to_datetime(["2024-06-01"], utc=True)
    storage._write_table(con, "capacity", pd.DataFrame({"month": month, "installed_mw": [1000.0]}))
    con.close()

    # connect()'s default path is fixed at import time, so patch both.
    real_connect = storage.connect
    monkeypatch.setattr(storage, "DB_PATH", db_path)
    monkeypatch.setattr(storage, "connect", lambda read_only: real_connect(db_path, read_only))
    ev.main()

    out = capsys.readouterr().out
    official = next(line.split() for line in out.splitlines() if line.startswith("official"))
    assert float(official[2]) == pytest.approx(1.0)  # MAE
    assert float(official[4]) == pytest.approx(0.001)  # nMAE = 1 MW / 1000 MW
    persistence = next(line.split() for line in out.splitlines() if line.startswith("persist"))
    assert float(persistence[2]) == pytest.approx(2.0)  # rises 1 MW/day, looks back 2 days
    assert "2024-06" in out and "2024-07" not in out  # July isn't over yet
