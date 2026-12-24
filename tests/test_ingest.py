"""Tests for the parsing logic in ingest/ and the cleaning logic in storage.py.

No live API calls here (project rule: "tests/ ... no live API calls; use saved
sample responses"). Fixtures under tests/fixtures/ are real responses
captured once while building these modules, not synthetic data.
"""

from __future__ import annotations

import dataclasses
import datetime as dt
import json
from pathlib import Path

import pandas as pd
import pytest

from solarcast import storage
from solarcast.config import Location, load_settings
from solarcast.ingest import energy_charts as ec
from solarcast.ingest import open_meteo as om
from solarcast.storage import (
    _clip_negative,
    _count_missing_hours,
    _count_null_hours,
    _dedupe,
    _dst_spot_check,
    _dst_transition_dates,
    _incomplete_days,
    _resample_hourly_mean,
)

FIXTURES_DIR = Path(__file__).parent / "fixtures"


def _load_fixture(name: str) -> dict:
    return json.loads((FIXTURES_DIR / name).read_text(encoding="utf-8"))


# --- energy_charts.py -------------------------------------------------------


def test_parse_production_series_returns_solar_column():
    payload = _load_fixture("energy_charts_public_power.json")
    df = ec.parse_production_series(payload, "Solar")

    assert list(df.columns) == ["timestamp_utc", "value_mw"]
    assert len(df) == 96  # one day at 15-minute resolution
    assert df["timestamp_utc"].dt.tz is not None  # must be tz-aware (UTC)
    assert (df["value_mw"] >= 0).all()


def test_parse_production_series_missing_type_returns_empty():
    df = ec.parse_production_series({"unix_seconds": [], "production_types": []}, "Solar")
    assert df.empty
    assert list(df.columns) == ["timestamp_utc", "value_mw"]


def test_parse_forecast_series_all_null_is_float_nan():
    # A chunk where the API has no values yet must still resample cleanly.
    payload = {"unix_seconds": [1717192800, 1717193700], "forecast_values": [None, None]}
    df = ec.parse_forecast_series(payload)
    assert df["value_mw"].dtype == "float64"
    assert df["value_mw"].isna().all()


def test_parse_forecast_series_uses_flat_forecast_values():
    payload = _load_fixture("energy_charts_public_power_forecast.json")
    df = ec.parse_forecast_series(payload)

    assert list(df.columns) == ["timestamp_utc", "value_mw"]
    assert len(df) == len(payload["unix_seconds"])


def test_parse_installed_capacity_converts_gw_to_mw():
    payload = _load_fixture("energy_charts_installed_power.json")
    df = ec.parse_installed_capacity(payload, production_type="Solar DC")

    solar_dc_index = next(
        i for i, p in enumerate(payload["production_types"]) if p["name"] == "Solar DC"
    )
    raw_gw = payload["production_types"][solar_dc_index]["data"][-1]

    assert df["installed_mw"].iloc[-1] == pytest.approx(raw_gw * 1000)
    # capacity has been growing -- last month should be >= first in this window
    assert df["installed_mw"].iloc[-1] >= df["installed_mw"].iloc[0]


# --- open_meteo.py -----------------------------------------------------------


def test_parse_previous_runs_returns_one_row_per_location_per_hour(monkeypatch):
    monkeypatch.setattr(om, "LEAD_DAYS", 1)  # the saved real sample has 24-hour forecasts
    payload = _load_fixture("open_meteo_previous_runs.json")
    locations = (
        Location(name="munich", lat=48.1374, lon=11.5755),
        Location(name="nuremberg", lat=49.4521, lon=11.0767),
    )
    df = om.parse_previous_runs(payload, locations)

    assert set(df["location"].unique()) == {"munich", "nuremberg"}
    assert len(df) == 24 * 2  # one day, two locations
    for var in om.HOURLY_VARIABLES:
        assert var in df.columns


def test_newest_weather_value_is_older_than_the_forecast_cutoff():
    # We forecast 2 June at 08:00 UTC on 1 June. The newest value needed is
    # stamped 00:00 on 3 June (radiation of the last hour of 2 June). Leave
    # 6 hours for the weather service to publish its forecast.
    cutoff = pd.Timestamp("2024-06-01T08:00Z")
    newest_stamp = pd.Timestamp("2024-06-03T00:00Z")
    predicted_at = newest_stamp - pd.Timedelta(days=om.LEAD_DAYS)
    assert predicted_at + pd.Timedelta(hours=6) <= cutoff


def test_weather_request_asks_for_the_right_forecast_age(monkeypatch):
    sent = {}
    monkeypatch.setattr(om, "get_with_retry", lambda url, params: sent.update(params) or [])
    om.fetch_previous_runs((), dt.date(2024, 6, 1), dt.date(2024, 6, 1))
    assert sent["hourly"].split(",") == [f"{var}_previous_day2" for var in om.HOURLY_VARIABLES]


def test_parse_previous_runs_rejects_forecasts_of_another_age():
    payload = [{"hourly": {"time": ["2024-06-01T00:00"], "shortwave_radiation_previous_day1": [0]}}]
    with pytest.raises(KeyError):
        om.parse_previous_runs(payload, (Location(name="munich", lat=48.1, lon=11.6),))


def test_parse_previous_runs_empty_payload():
    df = om.parse_previous_runs([], ())
    assert df.empty
    assert "location" in df.columns


# --- storage.py cleaning helpers ---------------------------------------------


def test_resample_hourly_mean_averages_subhourly_rows():
    df = pd.DataFrame(
        {
            "timestamp_utc": pd.to_datetime(
                ["2024-01-01T00:00Z", "2024-01-01T00:15Z", "2024-01-01T00:30Z", "2024-01-01T00:45Z"]
            ),
            "value_mw": [0.0, 10.0, 20.0, 10.0],
        }
    )
    hourly = _resample_hourly_mean(df, "timestamp_utc", "value_mw")
    assert len(hourly) == 1
    assert hourly["value_mw"].iloc[0] == pytest.approx(10.0)


def test_clip_negative_zeroes_out_and_counts():
    df = pd.DataFrame({"solar_mw": [-5.0, 0.0, 3.0]})
    cleaned, n_negative = _clip_negative(df, "solar_mw")
    assert n_negative == 1
    assert (cleaned["solar_mw"] >= 0).all()


def test_dedupe_keeps_first_and_counts_drops():
    df = pd.DataFrame({"key": [1, 1, 2], "value_mw": [10.0, 99.0, 20.0]})
    deduped, n_dropped = _dedupe(df, ["key"])
    assert n_dropped == 1
    assert deduped["value_mw"].tolist() == [10.0, 20.0]


def test_count_missing_hours_detects_a_gap():
    df = pd.DataFrame(
        {
            "hour_utc": pd.to_datetime(
                ["2024-01-01T00:00Z", "2024-01-01T01:00Z", "2024-01-01T03:00Z"]
            )
        }
    )
    assert _count_missing_hours(df, "hour_utc") == 1  # 02:00 is missing


def test_count_missing_hours_no_gap_is_zero():
    df = pd.DataFrame({"hour_utc": pd.date_range("2024-01-01", periods=5, freq="1h", tz="UTC")})
    assert _count_missing_hours(df, "hour_utc") == 0


def _hourly_frame(start: str, periods: int) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "hour_utc": pd.date_range(start, periods=periods, freq="1h", tz="UTC"),
            "solar_mw": 1.0,
        }
    )


def test_resample_gap_is_caught_as_null_hours():
    # Regression: resampling fills a gap with NaN rows, so the grid check
    # alone reports 0 missing -- the null check must catch it instead.
    df = pd.DataFrame(
        {
            "timestamp_utc": pd.to_datetime(["2024-01-01T00:00Z", "2024-01-01T03:00Z"]),
            "value_mw": [1.0, 2.0],
        }
    )
    hourly = _resample_hourly_mean(df, "timestamp_utc", "value_mw")
    assert _count_missing_hours(hourly, "hour_utc") == 0
    assert _count_null_hours(hourly, ["value_mw"]) == 2


def test_incomplete_days_flags_interior_day_but_not_edges():
    # Partial first day (starts 23:00) and partial last day are expected.
    df = _hourly_frame("2024-01-01T23:00", 1 + 24 * 3 + 5)
    assert _incomplete_days(df, "hour_utc") == []

    # Drop one hour from an interior day -> that day is flagged.
    df = df[df["hour_utc"] != pd.Timestamp("2024-01-03T12:00", tz="UTC")]
    assert _incomplete_days(df, "hour_utc") == ["2024-01-03"]


def test_incomplete_days_per_location():
    a = _hourly_frame("2024-01-01", 24 * 3).assign(location="a")
    b = _hourly_frame("2024-01-01", 24 * 3).assign(location="b")
    b = b.drop(index=30)  # an hour on 2024-01-02
    df = pd.concat([a, b], ignore_index=True)
    assert _incomplete_days(df, "hour_utc", group_cols=["location"]) == ["b:2024-01-02"]


def test_dst_transition_dates_2024():
    dates = _dst_transition_dates(
        pd.Timestamp("2024-01-01", tz="UTC"), pd.Timestamp("2024-12-31", tz="UTC")
    )
    assert dates == [dt.date(2024, 3, 31), dt.date(2024, 10, 27)]


def test_dst_spot_check_ok_on_full_utc_grid():
    df = _hourly_frame("2024-03-30", 24 * 3)
    notes = _dst_spot_check(df, "hour_utc", ["solar_mw"])
    assert notes == ["DST day 2024-03-31: 24 rows, 0 null -> ok"]


def test_load_actuals_end_to_end_from_cached_fixture(tmp_path, monkeypatch):
    # Real one-day /public_power response (Berlin day 2024-06-01 =
    # 2024-05-31 22:00Z .. 2024-06-01 21:45Z) placed in a fake raw cache.
    cache_dir = tmp_path / "actuals"
    cache_dir.mkdir()
    (cache_dir / "2024-06.json").write_text(
        (FIXTURES_DIR / "energy_charts_public_power.json").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    monkeypatch.setattr(ec, "RAW_DIR", tmp_path)

    settings = dataclasses.replace(load_settings(), power_source="energy_charts")
    hourly, report = storage.load_actuals(settings)

    assert len(hourly) == 24  # 96 quarter-hours -> 24 hourly means
    assert hourly["hour_utc"].iloc[0] == pd.Timestamp("2024-05-31T22:00", tz="UTC")
    assert report.null_hours == 0
    assert report.missing_hours == 0
    assert report.duplicate_timestamps == 0
