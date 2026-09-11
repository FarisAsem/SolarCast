"""Tests for the parsing logic in ingest/ and the cleaning logic in storage.py.

No live API calls here (project rule: "tests/ ... no live API calls; use saved
sample responses"). Fixtures under tests/fixtures/ are real responses
captured once while building these modules, not synthetic data.
"""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

import pandas as pd
import pytest

from solarcast.config import Location
from solarcast.ingest import energy_charts as ec
from solarcast.ingest import open_meteo as om
from solarcast.storage import _clip_negative, _count_missing_hours, _dedupe, _resample_hourly_mean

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


def test_month_starts_spans_partial_months():
    months = ec._month_starts(dt.date(2024, 1, 15), dt.date(2024, 3, 3))
    assert months == [dt.date(2024, 1, 1), dt.date(2024, 2, 1), dt.date(2024, 3, 1)]


# --- open_meteo.py -----------------------------------------------------------


def test_parse_previous_runs_returns_one_row_per_location_per_hour():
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
