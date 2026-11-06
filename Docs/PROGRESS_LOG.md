# SolarCast DE – Progress Log

_Last updated: 6 November 2026 (Phase 1 data-quality checks completed)_

## Current status
- **Phase:** 1 – Data pipeline (14–20 Sep), started early
- **Overall:** Phase 0 complete and pushed. Phase 1 ingest + storage modules built, verified against live API calls, and unit-tested. Full Jan-2024(ish)→today historical backfill not yet run — needs a go-ahead since it's long and hits Energy-Charts' rate-limited API many times.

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
| 11 Sep 2026 | `.github/workflows/` left empty for now (no `.gitkeep`) | The GitHub CLI token only has `repo` scope, not `workflow` — pushing any file under that path (even a placeholder) is rejected. Revisit when Phase 5 actually adds workflow YAML (`gh auth refresh -s workflow`) |

## Results so far
| Model | Daylight MAE (MW) | nMAE | Skill vs persistence | Skill vs official |
|---|---|---|---|---|
| Persistence | – | – | – | – |
| Seasonal naive | – | – | – | – |
| Official forecast | – | – | – | – |
| LightGBM | – | – | – | – |
| LSTM / CNN-LSTM | – | – | – | – |

## Open issues / questions
- TensorFlow is kept as an optional `pip install -e ".[dl]"` extra, not installed by default — it's only needed from Phase 4 (LSTM/CNN-LSTM) and has Windows-specific install quirks (no native GPU support since 2.10). Revisit then.
- `.github/workflows/` needs the GitHub token's `workflow` scope added before Phase 5 (`gh auth refresh -h github.com -s workflow`).
- Full historical backfill (2024-01-20 → today) not yet run — waiting on go-ahead since it makes many real, rate-limited calls to Energy-Charts and will take a while. `data/raw/` currently only has small test-sized caches (a couple of months) from building/verifying the ingest modules.

- DST behaviour of the raw Energy-Charts data not yet checked against a real DST day: the test machine's network blocks `api.energy-charts.info`. The `DST day …` lines in the `actuals`/`official_forecast` quality reports will answer this once the backfill runs locally.
- The quality report flags issues but `build_database()` still writes the tables. Decide after the first full backfill whether any flag (e.g. null hours in the middle of a series) should stop the daily pipeline (Phase 5).

## Next 3 tasks
1. Run the full historical backfill locally once approved: `fetch_range_chunked` for actuals, official forecast, and Open-Meteo previous runs from `settings.start_date` to today, plus `fetch_and_cache_capacity()`, then `storage.build_database()`. Read every `QualityReport` and note anything flagged here
2. Phase 2: EDA notebook (`notebooks/01_eda.ipynb`) — daily profile by season, generation vs irradiance, capacity growth/capacity factor over time
3. Phase 2: `evaluate.py` + `baselines.py` (persistence, seasonal naive)
