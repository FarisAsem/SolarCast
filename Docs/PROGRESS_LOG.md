# SolarCast DE – Progress Log

_Last updated: 24 December 2026 (EDA notebook and features.py written; weather switched to 48-hour forecasts)_

## Current status
- **Phase:** 2 – EDA + baselines
- **Overall:** Phase 1 is complete: all data is loaded on the development PC and the quality checks are clean. Phase 2 has its baseline results; the EDA notebook is written and needs one run on the full weather data.

## Environment
- OS: Windows 11 Pro
- Python version: 3.12.10 (installed via winget; 3.10.1 was already present and is left alone)
- Env manager: venv + pip (`.venv/`, `pip install -e ".[dev]"`) — not `uv`, to avoid adding a new tool this session
- GitHub repo: https://github.com/FarisAsem/solarcast
- Dashboard: _(link once deployed)_

## Completed
- [x] Project plan written (`PROJECT_PLAN.md`)
- [x] Python 3.12 installed; `.venv` created; core + dev deps installed via `pyproject.toml`
- [x] Repo folder structure created (`config/`, `data/{raw,processed}/`, `published/`, `notebooks/`, `src/solarcast/{ingest,models}/`, `app/`, `tests/`, `scripts/`, `.github/workflows/`)
- [x] `pyproject.toml`, `.gitignore`, minimal `README.md`
- [x] Smoke test: `scripts/smoke_test_energy_charts.py` — `/public_power?country=de` for one day returns 96 rows (15-min resolution, confirms PROJECT_PLAN.md §3 note) with a `Solar` series
- [x] Smoke test: `scripts/smoke_test_open_meteo.py` — Open-Meteo Forecast API for Munich returns hourly `shortwave_radiation`/`cloud_cover`/`temperature_2m`
- [x] `ruff check .` and `ruff format --check .` pass clean
- [x] GitHub repo created and pushed: https://github.com/FarisAsem/solarcast
- [x] `config/settings.yaml` + `config.py`: 10 locations, start date, API bases, typed loader
- [x] `ingest/energy_charts.py`: actuals, official day-ahead forecast, installed capacity — monthly chunked caching to `data/raw/`, retry/backoff, tidy parsers
- [x] `ingest/open_meteo.py`: day-ahead (`_previous_day1`) weather for all 10 locations batched into one call per month, plus a live-forecast fetch for the future daily pipeline
- [x] `storage.py`: raw cache → clean, UTC-hourly DuckDB tables (`actuals`, `official_forecast`, `capacity`, `weather_da`) with a `QualityReport` per table (duplicates, missing hours, negative values clipped) and a `connect()` helper that forces the DuckDB session to UTC
- [x] `tests/test_ingest.py`: 12 tests against real (captured, not synthetic) fixtures — all passing, no live calls in the tests themselves
- [x] `storage.py` quality checks completed per the Phase 1 plan: null hours, interior UTC days ≠ 24 rows, and a DST-day spot check (one report line per Europe/Berlin DST-switch day). Fixed a bug where resampling hid gaps (see decisions). 19 tests passing
- [x] Parsers in `energy_charts.py`/`open_meteo.py` now always return float64 values (an all-null chunk used to come back as object dtype)
- [x] `python -m solarcast.backfill`: one command that fetches every source for complete months (start_date → end of last month) and builds DuckDB, printing the quality reports. Safe to stop and re-run (5 tests)
- [x] Phase 2: `baselines.py`: persistence, seasonal naive, official forecast loader, and `build_baseline_frame()` (one row per hour: actual + 3 baselines, the input for `evaluate.py`). 9 tests, including a leakage test. 33 tests passing in total
- [x] Fixed the month-caching bug: `ingest/_cache.py` is now the one month-by-month cache for both ingest modules (it replaces two copies of the same loop). 41 tests passing in total
- [x] Day-ahead weather loaded locally: all 35 months (Jan 2024 – Nov 2026) cached on the development PC
- [x] Phase 2: `evaluate.py`: MAE/RMSE/nMAE/skill, daylight filter, scoring on common hours, `walk_forward()`, and `python -m solarcast.evaluate` for the baseline results table. 50 tests passing in total
- [x] `ingest/smard.py`: generation, official forecast and installed capacity from SMARD, the source used from now on. `power_source` in `config/settings.yaml` switches back to Energy-Charts. A full load from SMARD takes about 6 minutes; every quality check was clean, including all 6 clock-change days. 65 tests passing in total
- [x] **Phase 1 complete:** full data load on the development PC (Jan 2024 – Nov 2026). Generation, forecast and capacity are clean. Weather has 4,440 null hours, all before the archive starts on 19 January 2024, 12:00 UTC
- [x] `notebooks/01_eda.ipynb`: profile by season, weather/generation alignment, generation vs radiation, capacity and capacity factor, correlation by location. Tested on all generation data but only Jan–Sep 2024 weather
- [x] `features.py`: weather moved by one hour, pvlib sun position and clear-sky radiation, calendar, generation up to D-2. `load_model_data()` returns features plus target. `tests/test_features.py` has 10 tests, including two for leakage

## Decisions log
| Date | Decision | Reason |
|---|---|---|
| 10 Sep 2026 | V1 target = hourly German public solar generation, day-ahead | Clear signal, strong weather dependence, good first scope |
| 10 Sep 2026 | Model capacity factor, not raw MW | Installed PV grows fast; keeps model valid over time |
| 10 Sep 2026 | Weather inputs from Open-Meteo Previous Runs API (day-1 lead), Jan 2024 → now | Leakage-free, true day-ahead forecasts |
| 10 Sep 2026 | Benchmarks: persistence, seasonal naive, Energy-Charts official day-ahead forecast | Honest comparison, industry-relevant |
| 11 Sep 2026 | Use pip + venv, not `uv`, for Phase 0 | `uv` wasn't installed; pip/venv works immediately with no new tool to add. Can revisit later. |
| 11 Sep 2026 | Smoke-test scripts live in top-level `scripts/`, not `tests/` or `src/solarcast/ingest/` | They're one-off manual checks proving API params work, not the real (cached, retried) ingest code from Phase 1, and not a pytest suite |
| 11 Sep 2026 | `start_date` moved from 2024-01-01 to 2024-01-20 | Live-verified: Open-Meteo's Previous Runs API is a rolling window, not a full archive — `_previous_day1` data is null before ~2024-01-20 |
| 11 Sep 2026 | Installed capacity uses `/installed_power`'s "Solar DC" series, converted GW→MW | Live-verified: no plain "Solar" series exists (split DC/AC); DC (nameplate/module) is the usual meaning of "installed PV capacity"; values come back in GW, everything else in the DB is MW |
| 11 Sep 2026 | Dropped `cloud_cover_low/mid/high` and `snow_depth` from the weather feature list | Live-verified: always null at the `_previous_day1` lead on this API — not part of the archived model output for that lead time, so they'd just be dead columns |
| 11 Sep 2026 | DuckDB connections in `storage.py` explicitly `SET TimeZone='UTC'` | DuckDB otherwise defaults a session's display timezone to the OS setting — values were still stored correctly, but would *display* shifted, undermining hard rule 1 for anyone querying the DB directly |
| 6 Nov 2026 | Added `null_hours` to `QualityReport`, separate from `missing_hours` | Bug: `_resample_hourly_mean` fills gaps in the 15-min series with NaN rows, so the grid-based missing-hours check always reported 0. Gaps now show up as null hours (regression test added) |
| 6 Nov 2026 | Per-day check ignores the first and last day of each series | Energy-Charts reads `start`/`end` as inclusive **Europe/Berlin** days (fixture `start=end=2024-06-01` spans 2024-05-31 22:00Z → 2024-06-01 21:45Z), so a backfill's first UTC day starts at 22:00/23:00Z, and "today" is in progress. Interior UTC days must have exactly 24 rows (UTC has no DST) |
| 6 Nov 2026 | DST-switch days found from the Berlin UTC offset, not hardcoded | Simpler to explain and can't be wrong about "last Sunday of March/October" edge cases |
| 6 Nov 2026 | Backfill fetches complete months only; `--end` must be a month's last day | `fetch_range_chunked` caches one file per month and never refetches it, so a month cached while still running would stay cut off forever |
| 6 Nov 2026 | Naive baselines look back from **D-2**, not D-1: persistence = D-2, seasonal naive = mean of D-8…D-2 | Forecast is made at ~08:00 UTC on D-1 (hard rule 3), when the last *complete* day is D-2. Using D-1 would give the baselines data our model can't have. A test checks that changing D-1/D actuals doesn't change the forecast for D |
| 6 Nov 2026 | Baselines match hours in UTC and work in MW | The sun follows UTC, not the Berlin wall clock (which jumps at DST); capacity growth over a 2–8-day lookback is negligible |
| 24 Dec 2026 | An incomplete month is cached as `<YYYY-MM>.partial.json` and refetched on every run; only a complete month becomes `<YYYY-MM>.json` | The current month used to be cached as final and stayed cut off. This is the one exception to "never refetch cached data" (hard rule 7), and it costs one call per source per run |
| 24 Dec 2026 | A month becomes final 3 days after it ends (`SETTLE_DAYS`) | Hours published late would otherwise be frozen as nulls. 3 days is a cautious guess, not an API guarantee |
| 24 Dec 2026 | Daylight = sun above the horizon at the middle of the hour at any of the 10 locations | Based on sun position, not `actual > 0`, so the values being scored don't decide which hours count. On the real 1 June 2024 sample it matches the hours with generation (5 MW left out, against a 22,500 MW peak) |
| 24 Dec 2026 | Every forecast is scored on the same hours; an hour missing from any of them is dropped for all | pandas skips NaN when averaging, so forecasts could otherwise be scored on different hours without anyone noticing |
| 24 Dec 2026 | Walk-forward training stops one full day before the test month | The forecast for the 1st is made at ~08:00 UTC on the day before, when that day's generation isn't known yet (hard rule 3) |
| 24 Dec 2026 | Generation, official forecast and installed capacity come from **SMARD** instead of Energy-Charts | Energy-Charts' whole API was down (503). SMARD has every hour from Jan 2024 to Nov 2026, and its official forecast is identical (within 0.5 MW on 1 June 2024). All three come from one source because SMARD's generation is 6.7% higher than Energy-Charts' on that day, by the same factor in every hour. The reason is unknown |
| 24 Dec 2026 | Accept yearly capacity steps instead of interpolating | SMARD updates solar capacity once a year. Interpolating towards next January's value would use a number not known at forecast time |
| 24 Dec 2026 | Training weather = forecasts made **48 hours** before (`_previous_day2`), replacing `_previous_day1` | Open-Meteo defines `_previous_day1` as predicted 24 hours before the valid time, so the values for D after 08:00 UTC are newer than our cutoff on D-1 (leakage). 48 hours is always old enough. The cost: results look slightly worse than with the forecast we would really have |
| 24 Dec 2026 | Radiation and snowfall must be moved **one hour earlier** before joining with generation; cloud cover and temperature stay | Open-Meteo's docs give radiation as the mean, and snowfall as the sum, of the *preceding* hour, while SMARD labels the start of the hour. On 3,581 daylight hours (Jan–Sep 2024) the correlation with generation rises from 0.904 to 0.981 |
| 11 Sep 2026 | `.github/workflows/` left empty for now (no `.gitkeep`) | The GitHub CLI token only has `repo` scope, not `workflow` — pushing any file under that path (even a placeholder) is rejected. Revisit when Phase 5 actually adds workflow YAML (`gh auth refresh -s workflow`) |

## Results so far
_SMARD data, 4,632 daylight hours, December 2025 – November 2026. Per-month values: `python -m solarcast.evaluate`._

| Model | Daylight MAE (MW) | nMAE | Skill vs persistence | Skill vs official |
|---|---|---|---|---|
| Persistence | 4,746 | 4.6% | 0 | −2.80 |
| Seasonal naive | 4,504 | 4.4% | 0.05 | −2.60 |
| Official forecast | 1,250 | 1.2% | 0.74 | 0 |
| LightGBM | – | – | – | – |
| LSTM / CNN-LSTM | – | – | – | – |

## Open issues / questions
- TensorFlow is kept as an optional `pip install -e ".[dl]"` extra, not installed by default — it's only needed from Phase 4 (LSTM/CNN-LSTM) and has Windows-specific install quirks (no native GPU support since 2.10). Revisit then.
- `.github/workflows/` needs the GitHub token's `workflow` scope added before Phase 5 (`gh auth refresh -h github.com -s workflow`).

- The quality report flags issues but `build_database()` still writes the tables. Decide after the first full backfill whether any flag (e.g. null hours in the middle of a series) should stop the daily pipeline (Phase 5).

- **Capacity is never refreshed:** `fetch_and_cache_capacity()` keeps its first download until the file is deleted by hand. Fine for the backfill, but the daily pipeline (Phase 5) needs a refresh rule.
- **Official forecast has a head start (say so in the README):** according to SMARD, the grid operators publish it by 18:00 the day before, about 10 hours after our 08:00 UTC cutoff, so it can use newer weather forecasts than our model.
- **Yearly capacity makes the capacity factor drift:** it rises slowly during each year as panels are added, then drops every January. Look at this in the EDA. Energy-Charts has monthly capacity, but its numbers are on a different scale (123 GW DC in April 2026 against SMARD's 103 GW), so don't mix them.
- **SMARD's data addresses aren't officially documented** and could change without notice. If the load fails with 404 errors, check the addresses its website uses.
- **48-hour weather not loaded yet:** Open-Meteo's daily limit blocked every test from the test machine, so it is unconfirmed that all six variables have `_previous_day2` data and when it starts. Check the `weather_da` report after the reload. The correlations in this log (0.904 -> 0.981) come from the old 24-hour forecasts.
- **Training weather is older than live weather:** in Phase 5 the live forecast at 08:00 UTC will be fresher than the 48-hour forecasts used in training. Decide then which one the daily pipeline uses, and compare.
- **Live forecast needs one extra day:** the radiation for 23:00 is stamped 00:00 the next day, so the daily pipeline (Phase 5) must also request the day after the target day.

## Next 3 tasks
1. Run `python -m solarcast.backfill` to load the 48-hour weather
2. Run `notebooks/01_eda.ipynb` on it and commit the notebook with its plots
3. Phase 3: `models/lgbm.py`, tested with `evaluate.walk_forward()` against the baselines
