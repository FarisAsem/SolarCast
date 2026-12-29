"""Tests for ingest/morning_run.py on made-up answers. No downloads."""

from __future__ import annotations

import datetime as dt

import pandas as pd
import pytest

from solarcast.config import load_settings
from solarcast.ingest import _http
from solarcast.ingest import morning_run as mr
from solarcast.ingest.open_meteo import HOURLY_VARIABLES

SETTINGS = load_settings()
DAY = dt.date(2024, 6, 21)


def _answer(day: dt.date, value: float = 0.0) -> list[dict]:
    """A run started the day before `day`: every value is its own hour number plus `value`."""
    times = pd.date_range(day - dt.timedelta(days=1), periods=72, freq="h")
    hourly = {name: [value + i for i in range(72)] for name in HOURLY_VARIABLES}
    hourly["time"] = [f"{time:%Y-%m-%dT%H:%M}" for time in times]
    return [{"hourly": hourly} for _ in SETTINGS.locations]


@pytest.fixture(autouse=True)
def folders(tmp_path, monkeypatch):
    """Empty download folder, and a history that ends with 19 June."""
    monkeypatch.setattr(mr, "RAW_DIR", tmp_path / "raw")
    monkeypatch.setattr(mr, "HISTORY_PATH", tmp_path / "history.parquet")
    day = dt.date(2024, 6, 19)
    mr.parse_day(_answer(day), day, SETTINGS.locations).to_parquet(mr.HISTORY_PATH)


def test_the_run_of_the_day_before_at_midnight_is_requested(monkeypatch):
    asked = {}
    monkeypatch.setattr(
        mr, "get_with_retry", lambda url, params, timeout: asked.update(params) or _answer(DAY)
    )
    path = mr.fetch_day(DAY, SETTINGS)
    assert asked["run"] == "2024-06-20T00:00"  # 8 hours before the cutoff
    assert asked["models"] == "ecmwf_ifs"

    monkeypatch.setattr(mr, "get_with_retry", lambda *a: pytest.fail("downloaded twice"))
    assert mr.fetch_day(DAY, SETTINGS) == path


def test_only_the_24_hours_of_the_day_are_used():
    munich = mr.parse_day(_answer(DAY), DAY, SETTINGS.locations).query("location == 'munich'")
    radiation = munich.set_index("hour_utc")["shortwave_radiation"].dropna()
    temperature = munich.set_index("hour_utc")["temperature_2m"].dropna()
    # Radiation covers the hour before its stamp, temperature is measured at the stamp.
    assert radiation.index[[0, -1]].strftime("%d %H").tolist() == ["21 01", "22 00"]
    assert temperature.index[[0, -1]].strftime("%d %H").tolist() == ["21 00", "21 23"]
    assert radiation.tolist() == list(range(25, 49))
    assert temperature.tolist() == list(range(24, 48))


def test_an_incomplete_run_is_not_saved(monkeypatch):
    answer = _answer(DAY)
    answer[3]["hourly"]["snowfall"][40] = None
    monkeypatch.setattr(mr, "get_with_retry", lambda *a: answer)
    with pytest.raises(mr.IncompleteRunError):
        mr.fetch_day(DAY, SETTINGS)
    assert mr.missing_days(DAY) == [DAY, dt.date(2024, 6, 20)]


def test_history_and_downloads_join_without_a_gap_at_midnight(monkeypatch):
    for day, value in [(dt.date(2024, 6, 20), 100.0), (DAY, 200.0)]:
        monkeypatch.setattr(mr, "get_with_retry", lambda *a, d=day, v=value: _answer(d, v))
        mr.fetch_day(day, SETTINGS)
    assert mr.missing_days(DAY) == []

    table = mr.load_all(SETTINGS)
    munich = table[table["location"] == "munich"].set_index("hour_utc")
    assert len(munich) == 3 * 24 + 1
    assert munich.iloc[1:-1].notna().all(axis=None)
    # Midnight: radiation still belongs to 20 June, temperature already to 21 June.
    midnight = munich.loc["2024-06-21T00:00Z"]
    assert (midnight["shortwave_radiation"], midnight["temperature_2m"]) == (148, 224)


def test_a_new_history_file_must_not_have_gaps(monkeypatch):
    monkeypatch.setattr(mr, "get_with_retry", lambda *a: _answer(DAY))
    mr.fetch_day(DAY, SETTINGS)
    with pytest.raises(SystemExit, match="2024-06-20"):
        mr.main()
    monkeypatch.setattr(mr, "get_with_retry", lambda *a: _answer(dt.date(2024, 6, 20)))
    mr.fetch_day(dt.date(2024, 6, 20), SETTINGS)
    mr.main()
    assert mr.missing_days(dt.date(2024, 6, 22)) == [dt.date(2024, 6, 22)]


def test_a_run_that_is_not_there_yet_is_reported_without_retrying(monkeypatch):
    calls = []

    class Response:
        status_code, url, text = 400, "https://example.org", "run is not available"

    monkeypatch.setattr(_http.requests, "get", lambda *a, **k: calls.append(1) or Response())
    with pytest.raises(_http.BadRequestError, match="not available"):
        mr.fetch_day(DAY, SETTINGS)
    assert len(calls) == 1


def test_the_real_history_is_complete():
    path = mr.REPO_ROOT / "history" / "weather_morning.parquet"
    table = pd.read_parquet(path)
    counts = table.groupby("location").size()
    hours = pd.date_range(table["hour_utc"].min(), table["hour_utc"].max(), freq="h")
    assert set(counts.index) == {location.name for location in SETTINGS.locations}
    assert (counts == len(hours)).all()
    inside = table["hour_utc"].between(hours[1], hours[-2])
    assert table[inside].notna().all(axis=None)
