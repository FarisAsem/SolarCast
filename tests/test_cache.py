"""Tests for the monthly raw cache (ingest/_cache.py). No network: the fetch is a stub."""

from __future__ import annotations

import datetime as dt
import json

import pytest

from solarcast import storage
from solarcast.ingest import energy_charts as ec
from solarcast.ingest import open_meteo as om
from solarcast.ingest._cache import fetch_months, month_starts


class FakeApi:
    """Records each requested (first, last) range and echoes it as the payload."""

    def __init__(self):
        self.calls = []

    def __call__(self, first, last):
        self.calls.append((first, last))
        return {"last": last.isoformat()}


def _run(api, cache_dir, end, today, start=dt.date(2026, 11, 1)):
    return fetch_months(api, cache_dir, start, end, sleep_seconds=0, today=today)


def _files(cache_dir):
    return sorted(p.name for p in cache_dir.iterdir())


def test_month_starts_spans_partial_months_and_year_end():
    months = month_starts(dt.date(2025, 11, 15), dt.date(2026, 1, 3))
    assert months == [dt.date(2025, 11, 1), dt.date(2025, 12, 1), dt.date(2026, 1, 1)]


def test_running_month_is_refreshed_not_frozen(tmp_path):
    # Regression: the first fetch used to be cached as final, so the month
    # stayed cut off at Nov 10 forever.
    api = FakeApi()
    _run(api, tmp_path, end=dt.date(2026, 11, 10), today=dt.date(2026, 11, 11))
    _run(api, tmp_path, end=dt.date(2026, 11, 20), today=dt.date(2026, 11, 21))

    assert len(api.calls) == 2
    assert _files(tmp_path) == ["2026-11.partial.json"]
    assert json.loads((tmp_path / "2026-11.partial.json").read_text())["last"] == "2026-11-20"


def test_an_old_month_with_gaps_is_downloaded_again(tmp_path):
    # SMARD was still missing the end of December in January.
    api, answers = FakeApi(), [False, True]
    for day in (10, 11, 12):
        fetch_months(
            api,
            tmp_path,
            dt.date(2026, 12, 1),
            dt.date(2026, 12, 31),
            sleep_seconds=0,
            today=dt.date(2027, 1, day),
            is_complete=lambda payload, month: answers.pop(0),
        )
    assert len(api.calls) == 2  # kept once it is complete
    assert _files(tmp_path) == ["2026-12.json"]


def test_partial_is_replaced_by_final_which_is_never_refetched(tmp_path):
    api = FakeApi()
    _run(api, tmp_path, end=dt.date(2026, 11, 20), today=dt.date(2026, 11, 21))
    paths = _run(api, tmp_path, end=dt.date(2026, 11, 30), today=dt.date(2026, 12, 10))
    assert _files(tmp_path) == ["2026-11.json"]
    assert paths == [tmp_path / "2026-11.json"]

    _run(api, tmp_path, end=dt.date(2026, 11, 30), today=dt.date(2026, 12, 11))
    assert len(api.calls) == 2  # the third run made no call


@pytest.mark.parametrize(
    ("today", "expected"),
    [
        (dt.date(2026, 12, 3), "2026-11.partial.json"),  # late hours may be missing
        (dt.date(2026, 12, 4), "2026-11.json"),
    ],
)
def test_month_becomes_final_only_after_settling(tmp_path, today, expected):
    _run(FakeApi(), tmp_path, end=dt.date(2026, 11, 30), today=today)
    assert _files(tmp_path) == [expected]


def test_past_month_requested_only_in_part_is_not_final(tmp_path):
    _run(FakeApi(), tmp_path, end=dt.date(2026, 11, 15), today=dt.date(2027, 3, 1))
    assert _files(tmp_path) == ["2026-11.partial.json"]


def test_failed_refresh_keeps_previous_partial(tmp_path):
    _run(FakeApi(), tmp_path, end=dt.date(2026, 11, 10), today=dt.date(2026, 11, 11))

    def broken(first, last):
        raise RuntimeError("API down")

    with pytest.raises(RuntimeError):
        _run(broken, tmp_path, end=dt.date(2026, 11, 20), today=dt.date(2026, 11, 21))
    assert json.loads((tmp_path / "2026-11.partial.json").read_text())["last"] == "2026-11-10"


def test_both_ingest_modules_use_the_shared_cache(tmp_path, monkeypatch):
    # Ending mid-month must give a partial file from either module.
    start, end = dt.date(2024, 6, 1), dt.date(2024, 6, 15)
    for module in (ec, om):
        monkeypatch.setattr(module, "RAW_DIR", tmp_path)
        monkeypatch.setattr(module, "SLEEP_BETWEEN_CALLS_SECONDS", 0)
    monkeypatch.setattr(om, "fetch_previous_runs", lambda locations, first, last, settings: [])

    ec_paths = ec.fetch_range_chunked(lambda first, last, settings: {}, "actuals", start, end)
    om_paths = om.fetch_range_chunked((), start, end)

    assert ec_paths == [tmp_path / "actuals" / "2024-06.partial.json"]
    assert om_paths == [tmp_path / om.CACHE_FOLDER / "2024-06.partial.json"]


def test_storage_reads_partial_months(tmp_path):
    (tmp_path / "2026-10.json").write_text('{"m": 10}')
    (tmp_path / "2026-11.partial.json").write_text('{"m": 11}')
    (tmp_path / "2026-12.partial.tmp").write_text("{broken")  # interrupted write
    assert storage._iter_cached_json(tmp_path) == [{"m": 10}, {"m": 11}]
