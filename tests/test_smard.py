"""Tests for the SMARD client. Fixtures are real files saved on 2026-12-24; no live calls."""

from __future__ import annotations

import dataclasses
import datetime as dt
import json
from pathlib import Path

import pandas as pd
import pytest

from solarcast import storage
from solarcast.config import load_settings
from solarcast.ingest import energy_charts as ec
from solarcast.ingest import smard
from solarcast.ingest._http import NotFoundError

FIXTURES_DIR = Path(__file__).parent / "fixtures"
WEEK_FILE = "smard_actuals_week_2024-03-25.json"  # Mon 25 - Sun 31 Mar 2024, DST switch on Sunday


def _load(name: str) -> dict:
    return json.loads((FIXTURES_DIR / name).read_text(encoding="utf-8"))


@pytest.fixture
def requested(monkeypatch) -> list[str]:
    """Replace the network with the saved week (other weeks are empty).

    Returns the list of requested URLs.
    """
    urls = []

    def fake_get(url, params):
        urls.append(url)
        is_saved_week = url.endswith("_1711321200000.json")
        return _load(WEEK_FILE) if is_saved_week else {"series": []}

    monkeypatch.setattr(smard, "get_with_retry", fake_get)
    monkeypatch.setattr(smard, "SLEEP_BETWEEN_CALLS_SECONDS", 0)
    return urls


def test_fetch_uses_the_week_file_that_contains_the_day(requested):
    smard.fetch_actuals(dt.date(2024, 3, 27), dt.date(2024, 3, 27))
    # Monday 2024-03-25 00:00 Berlin = 2024-03-24 23:00 UTC
    assert requested == [
        "https://www.smard.de/app/chart_data/4068/DE/4068_DE_hour_1711321200000.json"
    ]


def test_fetch_downloads_every_overlapping_week(requested):
    smard.fetch_official_forecast(dt.date(2024, 3, 1), dt.date(2024, 3, 31))
    assert len(requested) == 5  # weeks starting 26 Feb, 4, 11, 18 and 25 March
    assert all("/125/DE/125_DE_hour_" in url for url in requested)


def test_fetch_keeps_only_the_requested_german_days(requested):
    payload = smard.fetch_actuals(dt.date(2024, 3, 30), dt.date(2024, 3, 31))
    df = smard.parse_production_series(payload)

    # Sunday has only 23 hours in Germany, but in UTC there is no gap.
    assert len(df) == 24 + 23
    assert df["timestamp_utc"].iloc[0] == pd.Timestamp("2024-03-29T23:00Z")
    assert df["timestamp_utc"].iloc[-1] == pd.Timestamp("2024-03-31T21:00Z")
    assert df["timestamp_utc"].diff().dropna().eq(pd.Timedelta(hours=1)).all()


@pytest.mark.parametrize("month, hours", [((2024, 3), 743), ((2024, 10), 745), ((2024, 2), 696)])
def test_month_is_complete_only_if_every_hour_has_a_value(month, hours):
    first = dt.date(*month, 1)  # March and October: the clocks change in Germany
    rows = [[i, 1.0] for i in range(hours)]
    assert smard._month_is_complete({"series": rows}, first)
    assert not smard._month_is_complete({"series": rows[:-1]}, first)
    assert not smard._month_is_complete({"series": rows[:-1] + [[0, None]]}, first)


def test_parse_series_turns_null_into_nan():
    df = smard.parse_production_series({"series": [[1711321200000, None]]})
    assert df["value_mw"].dtype == "float64"
    assert df["value_mw"].isna().all()


def test_parse_capacity_reads_months_in_german_time():
    df = smard.parse_installed_capacity(_load("smard_capacity_2024.json"))
    assert df["month"].tolist() == list(
        pd.date_range("2024-01-01", periods=12, freq="MS", tz="UTC")
    )
    assert (df["installed_mw"] == 76601.0).all()


def test_load_actuals_from_smard_cache(tmp_path, monkeypatch, requested):
    monkeypatch.setattr(smard, "RAW_DIR", tmp_path)
    smard.fetch_range_chunked(
        smard.fetch_actuals, "actuals", dt.date(2024, 3, 25), dt.date(2024, 3, 31)
    )
    settings = dataclasses.replace(load_settings(), power_source="smard")
    hourly, report = storage.load_actuals(settings)

    assert hourly["solar_mw"].max() > 10_000  # a real spring week, in MW
    assert report.null_hours == report.missing_hours == report.duplicate_timestamps == 0


def test_power_source_selects_the_module():
    settings = load_settings()
    assert storage.power_source(dataclasses.replace(settings, power_source="smard")) is smard
    assert storage.power_source(dataclasses.replace(settings, power_source="energy_charts")) is ec
    with pytest.raises(ValueError, match="power_source"):
        storage.power_source(dataclasses.replace(settings, power_source="smrad"))


@pytest.mark.parametrize(
    "name",
    [
        "RAW_DIR",
        "fetch_actuals",
        "fetch_official_forecast",
        "fetch_and_cache_capacity",
        "fetch_range_chunked",
        "parse_production_series",
        "parse_forecast_series",
        "parse_installed_capacity",
    ],
)
def test_both_sources_offer_the_same_functions(name):
    assert hasattr(smard, name) and hasattr(ec, name)


# --- files that don't exist yet ----------------------------------------------


def _not_found(url, params):
    raise NotFoundError(url)


def test_a_recent_week_may_be_missing_but_an_old_one_must_exist(monkeypatch):
    monkeypatch.setattr(smard, "get_with_retry", _not_found)
    today = dt.datetime.now(dt.UTC).date()
    assert smard.fetch_actuals(today, today) == {"series": []}
    last_week = today - dt.timedelta(days=7)  # SMARD can be more than a week late
    assert smard.fetch_actuals(last_week, today) == {"series": []}
    with pytest.raises(NotFoundError):
        smard.fetch_actuals(dt.date(2024, 3, 27), dt.date(2024, 3, 27))


def test_capacity_refresh_keeps_last_year_until_the_new_figure_is_out(tmp_path, monkeypatch):
    this_year = dt.datetime.now(dt.UTC).year
    new_year_ms = smard._berlin_midnight_ms(dt.date(this_year, 1, 1))

    def fake_get(url, params):
        if url.endswith(f"_{new_year_ms}.json"):
            raise NotFoundError(url)
        return {"series": [[int(url.split("_")[-1].removesuffix(".json")), 100.0]]}

    monkeypatch.setattr(smard, "RAW_DIR", tmp_path)
    monkeypatch.setattr(smard, "get_with_retry", fake_get)
    monkeypatch.setattr(smard, "SLEEP_BETWEEN_CALLS_SECONDS", 0)
    (tmp_path / "capacity").mkdir()
    cache = tmp_path / "capacity" / "all.json"
    cache.write_text('{"series": []}', encoding="utf-8")

    smard.fetch_and_cache_capacity()  # no refresh: the cached file is kept
    assert json.loads(cache.read_text()) == {"series": []}

    smard.fetch_and_cache_capacity(refresh=True)
    months = smard.parse_installed_capacity(json.loads(cache.read_text()))["month"]
    assert months.max().year == this_year - 1
