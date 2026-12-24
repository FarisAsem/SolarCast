"""Tests for the pure helpers in backfill.py (no network, no real cache)."""

from __future__ import annotations

import datetime as dt

import pytest

from solarcast.backfill import is_month_end, last_complete_month_end, run_backfill, uncached_months


def test_last_complete_month_end_mid_month():
    assert last_complete_month_end(dt.date(2026, 11, 6)) == dt.date(2026, 10, 31)


def test_last_complete_month_end_across_year_and_leap_february():
    assert last_complete_month_end(dt.date(2025, 1, 1)) == dt.date(2024, 12, 31)
    assert last_complete_month_end(dt.date(2024, 3, 15)) == dt.date(2024, 2, 29)


def test_is_month_end():
    assert is_month_end(dt.date(2024, 2, 29))
    assert not is_month_end(dt.date(2024, 2, 28))
    assert is_month_end(dt.date(2025, 12, 31))


def test_uncached_months_skips_existing_files(tmp_path):
    (tmp_path / "2024-02.json").write_text("{}", encoding="utf-8")
    months = uncached_months(tmp_path, dt.date(2024, 1, 20), dt.date(2024, 3, 31))
    assert months == [dt.date(2024, 1, 1), dt.date(2024, 3, 1)]


def test_run_backfill_rejects_mid_month_end():
    # Raises before any fetch, so no network is touched.
    with pytest.raises(ValueError, match="last day of a month"):
        run_backfill(dt.date(2025, 6, 15))
