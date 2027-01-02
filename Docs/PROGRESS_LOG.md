# SolarCast DE – Progress Log

_Last updated: 2 January 2027 (late SMARD data handled)_

## Current status
- **Phase:** 6 – polish. Phases 1 to 5 are done
- **Overall:** SolarCast (LightGBM and an LSTM averaged, then level-corrected) has a 67% lower error than persistence (nMAE 1.5% against 4.6%). The official forecast is at 1.2%.

## Environment
- OS: Windows 11 Pro
- Python version: 3.12.10 (installed via winget; 3.10.1 was already present and is left alone)
- Env manager: venv + pip (`.venv/`, `pip install -e ".[dev]"`) — not `uv`, to avoid adding a new tool this session
- GitHub repo: https://github.com/FarisAsem/solarcast
- Dashboard: https://solarcast-wwgk3h5ifcyqubjzilwdwm.streamlit.app/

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
- [x] **48-hour weather loaded** (on two machines, same result): 4,680 null hours, all before the archive starts on 20 January 2024, 12:00 UTC. No gaps after that
- [x] **EDA done on all data**, notebook saved with plots. Moving radiation one hour earlier raises the correlation with generation from 0.899 to 0.973 (13,463 daylight hours)
- [x] `models/lgbm.py`: train, predict, and `python -m solarcast.models.lgbm` for the results table. Save/load comes with the daily pipeline (Phase 5)
- [x] **First LightGBM result** (untuned, walk-forward, 4,632 daylight hours, Dec 2025 - Nov 2026):
- [x] Dashboard redesigned: the next forecast in one dark panel with one big number and its curve, average errors as bars, sections side by side on a computer and below each other on a phone. Colors checked for color blindness. The look that Streamlit's settings can't do is in app/style.css
- [x] Dashboard rebuilt with four pages: Forecast (with a likely range, a weather map and the two models), Accuracy (all measures, error by month and hour, a check of the range, every live forecast), History (any day, week or month) and Method. CSV downloads on every data page
- [x] Likely range: the errors of the 300 past forecasts that were about as high, without the 10% at each end. Checked month by month with the errors of the other months only: 78% of the hours were inside (goal 80%), but far fewer in January
- [x] The daily job also saves the weather at the 10 places for the map (`published/weather.csv`)

| Forecast | MAE (MW) | RMSE (MW) | nMAE | Skill vs persistence |
|---|---|---|---|---|
| Persistence | 4,746 | 7,201 | 4.6% | 0.00 |
| Seasonal naive | 4,504 | 6,644 | 4.4% | 0.05 |
| **LightGBM** | **2,342** | **3,462** | **2.3%** | **0.51** |
| Official | 1,250 | 1,813 | 1.2% | 0.74 |
- [x] **LightGBM improved.** New features: snowfall of the last 3 and 7 days, and recent yield (generation per unit of forecast radiation over the last 7 and 30 full days, up to D-2). New settings: absolute-error objective, simpler trees. 17 variants were compared on Dec 2024 - Nov 2025 only; the chosen one was then run on the test year once:

| LightGBM | Validation nMAE (Dec 2024 - Nov 2025) | Test nMAE (Dec 2025 - Nov 2026) | Test MAE (MW) | Test RMSE (MW) | Skill vs persistence |
|---|---|---|---|---|---|
| First version | 2.14% | 2.28% | 2,342 | 3,462 | 0.51 |
| **Improved** | **2.06%** | **1.9%** | **1,940** | **2,896** | **0.59** |
- [x] **README v1:** results, method, leakage design, limitations, how to run, credits. `scripts/readme_chart.py` draws its chart (the week with the median error)
- [x] **Daily job** (`pipeline.py`): loads new data, trains on everything up to D-2, forecasts tomorrow and scores past days. Writes `published/forecasts.csv` (rows are only added), `results.csv` and `metrics.csv`. Replayed on 10 past days: MAE 2,215 MW against 2,246 MW in the backtest for the same hours
- [x] **GitHub Actions:** tests on every push, and the daily forecast. The first automatic run worked on 25 December 2026 (forecast for 26 December, marked as late). It confirmed that Open-Meteo returns `_previous_day2` for tomorrow
- [x] **Dashboard** (`app/streamlit_app.py`): next forecast, last 30 days against actuals and the official forecast, and the backtest by month. Online since 26 December 2026
- [x] **LSTM** (`models/lstm.py`) and **combined forecast** (`models/blend.py`). 9 network settings were compared, most of them with several random starts (23 runs), on Dec 2024 - Nov 2025 only. The chosen one was then run on the test year once:

| Model | Validation nMAE (Dec 2024 - Nov 2025) | Test MAE (MW) | Test RMSE (MW) | Skill vs persistence |
|---|---|---|---|---|
| LightGBM | 2.06% | 1,940 | 2,896 | 0.59 |
| LSTM (average of 3 networks) | 1.97% | 1,835 | 2,747 | 0.61 |
| **SolarCast (average of both)** | **1.93%** | **1,814** | **2,715** | **0.62** |
- [x] **Daily job and dashboard use the combined forecast.** Replayed on 6 past days: MAE over all 24 hours 845 MW, against 896 MW in the backtest for the same hours. The first live forecast (for 26 December) was LightGBM alone
- [x] **Error analysis** (`notebooks/02_error_analysis.ipynb`): 84% of the error is a whole day too high or too low, the official forecast was much closer on all five worst days, and the forecast is more than 1 GW too high around noon
- [x] **Noon error** (more than 1 GW too high in the test year) found and more than halved, from 1,004 to 408 MW. Everything below was chosen on Dec 2024 - Nov 2025 and then run on the test year once:

| Step | Validation nMAE | Test MAE (MW) | Test RMSE (MW) | Test noon bias (MW) |
|---|---|---|---|---|
| Before | 1.93% | 1,814 | 2,715 | 1,004 |
| Past generation divided by the capacity of the target day | 1.92% | 1,802 | 2,685 | 1,026 |
| **Level correction added** | **1.85%** | **1,750** | **2,596** | **408** |

  - **Causes:** the level drifts (yearly capacity figure, more panels all the time), and generation is lower than expected when prices are zero or negative. At positive prices the noon bias is now 102 MW, at zero or negative prices 1,533 MW (official forecast: 1,060 MW)
  - **Is the gain real?** On the validation year, resampling whole weeks gives a 95% range of 0.03 to 0.16 points for the level correction (average 0.09)
  - **Cost:** April 2026 got worse (1.8% to 2.1%), because March had been far too high
  - The daily job uses the same code as the backtest (`blend.forecast_months`). Replayed for 15 July and 1 November 2026: at most 61 MW apart in any hour
- [x] **Dashboard rebuilt:** the main result at the top, a day picker for the whole test year (typical day, biggest miss, most and least solar power, all chosen by a rule), a comparison with the same time last year, and a short explanation. The backtest now also writes `published/backtest_hourly.csv` (daylight hours, 210 KB) for it
- [x] **Docker image** for the dashboard and the daily job. GitHub builds and starts it on every push
- [x] **Newer weather built in** (28 December): `ingest/morning_run.py`, table `weather_morning`, `_48h` columns in `features.py`, waiting and fallback in `pipeline.py`, tests, notebook and README updated

## Decisions log
| Date | Decision | Reason |
|---|---|---|
| 29 Dec 2026 | Every package has a fixed version in `constraints.txt` (made with `uv pip compile`, the command is at the top of the file) | NumPy 2.6.0 came out on 28 December at 19:11 UTC. Two hours later the daily job failed, because it always installed the newest versions and TensorFlow couldn't load with that one. Now versions only change on purpose, after the tests. The dashboard on Streamlit Cloud has its own short list, without fixed versions |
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
| 2 Jan 2027 | If SMARD is late, all features from past generation look back from the newest full day instead of D-2 | SMARD stopped on 27 December and was still stuck on 2 January. With gaps, the error on 8 validation months rose from 1,579 MW to 1,949 (5 days late) and 2,233 (10 days late). Now it is 1,566 and 1,556 (all before the level correction). With data on time nothing changes, so the backtest stays valid |
| 2 Jan 2027 | A SMARD month is kept as final only if every hour has a value, and a missing week is an error only after 60 days | Otherwise December would have been frozen with its gaps, and the job would have failed on 4 January |
| 2 Jan 2027 | No separate LightGBM models for the four grid areas | Validation year: 1,435 to 1,407 MW. Test year, run once: 1,572 to 1,568 MW (95% range of the difference -19 to +12). Not worth four more models and downloads |
| 28 Dec 2026 | Two weather forecasts as input: ECMWF's 00 UTC run of the same morning, and the 48-hour one | Validation year: 1.88% to 1.66%, better in 11 of 12 months. Test year, run once: 1.72% to 1.53% (95% range of the gain 0.11 to 0.27 points). The new run alone brought no clear gain (LightGBM with correction 1.96% to 1.93%): the two make partly different mistakes |
| 28 Dec 2026 | Training starts on 15 March 2024 instead of 20 January | Open-Meteo's archive of single runs starts there. With the old weather, the shorter history changed the test year only from 1.71% to 1.72% |
| 28 Dec 2026 | Past morning runs are kept in the repo as one 1.5 MB file | Every day needs its own slow request, so all of them take hours. The daily job must be able to start from an empty cache |
| 28 Dec 2026 | The job waits for the newest weather until 07:15 UTC, then uses the 48-hour weather | A forecast before 08:00 UTC matters more than the best input. Early starts can wait, so late starts by GitHub do less harm |
| 26 Dec 2026 | Level correction with 21 days, plus 10 days counted as "no error" | Windows of 14 to 30 days gave almost the same result on the validation year (1.84% to 1.87%). The 10 neutral days keep a few unusual days from changing the forecast much |
| 26 Dec 2026 | Past generation is divided by the capacity of the target day | Divided by its own day's capacity, generation seemed to jump on 1 January, when SMARD's figure rose from 86 to 103 GW |
| 26 Dec 2026 | No prices or holidays as model inputs | Tested on the validation year with LightGBM (3 random starts): 2.02% to 2.03% against 2.02% without. Even tomorrow's real price, which isn't known at 08:00 UTC, only gives 1.99% |
| 26 Dec 2026 | Forecast = plain 50/50 average of LightGBM and the LSTM | Every network tried gave a better result together with LightGBM than LightGBM alone. A fixed average has nothing to tune, so nothing can be fitted to the validation year |
| 26 Dec 2026 | Average 3 networks with different random starts | The random start alone moves the validation nMAE by 0.1 to 0.2 points, more than most design changes. A single lucky run would have led to the wrong choice |
| 26 Dec 2026 | 20 fixed training rounds instead of early stopping | Early stopping has to hold back the newest 45 days. With a fixed number the network learns from them too, and the result was better on the validation year |
| 26 Dec 2026 | TensorFlow is a normal dependency now | The daily job needs it. The dashboard has its own short list in `app/requirements.txt` |
| 25 Dec 2026 | The daily job retrains on every run instead of saving a model | Training takes about a minute, so there is no model file that could be outdated or missing |
| 25 Dec 2026 | A SMARD file that doesn't exist yet (404) is not an error for the current week and year | Checked live: the files for the next week and for 2027 return 404. Without this the job would fail on Mondays and on 1 January |
| 25 Dec 2026 | The backtest uses complete months only | Otherwise its period would change with every daily run |
| 25 Dec 2026 | Recent yield as a feature instead of correcting SMARD's capacity by hand | It measures what the panels really delivered, so it can pick up outdated capacity figures, snow cover and switched-off plants without knowing the cause. Differences between variants on the validation months were small (2.05% - 2.14%); repeating one variant with another column order moved it by 0.01 points |
| 24 Dec 2026 | Training weather = forecasts made **48 hours** before (`_previous_day2`), replacing `_previous_day1` | Open-Meteo defines `_previous_day1` as predicted 24 hours before the valid time, so the values for D after 08:00 UTC are newer than our cutoff on D-1 (leakage). 48 hours is always old enough. The cost: results look slightly worse than with the forecast we would really have |
| 24 Dec 2026 | Radiation and snowfall must be moved **one hour earlier** before joining with generation; cloud cover and temperature stay | Open-Meteo's docs give radiation as the mean, and snowfall as the sum, of the *preceding* hour, while SMARD labels the start of the hour. On 3,581 daylight hours (Jan–Sep 2024) the correlation with generation rises from 0.904 to 0.981 |
| 11 Sep 2026 | `.github/workflows/` left empty for now (no `.gitkeep`) | The GitHub CLI token only has `repo` scope, not `workflow` — pushing any file under that path (even a placeholder) is rejected. Revisit when Phase 5 actually adds workflow YAML (`gh auth refresh -s workflow`) |

## Results so far
_SMARD data, 4,632 daylight hours, December 2025 – November 2026. Per-month values: `python -m solarcast.models.blend`._

| Model | Daylight MAE (MW) | nMAE | Skill vs persistence | Skill vs official |
|---|---|---|---|---|
| Persistence | 4,746 | 4.6% | 0 | −2.80 |
| Seasonal naive | 4,504 | 4.4% | 0.05 | −2.60 |
| Official forecast | 1,250 | 1.2% | 0.74 | 0 |
| LightGBM | 1,832 | 1.8% | 0.61 | −0.47 |
| LSTM | 1,692 | 1.7% | 0.64 | −0.35 |
| Average of both | 1,664 | 1.6% | 0.65 | −0.33 |
| **SolarCast (with level correction)** | **1,572** | **1.5%** | **0.67** | **−0.26** |
| _SolarCast before the newer weather_ | _1,750_ | _1.7%_ | _0.63_ | _−0.40_ |

## Open issues / questions
- The quality report flags issues, but the daily job continues anyway. It stops only if tomorrow's weather is incomplete.
- **Official forecast has a head start (say so in the README):** according to SMARD, the grid operators publish it by 18:00 the day before, about 10 hours after our 08:00 UTC cutoff, so it can use newer weather forecasts than our model.
- **Yearly capacity makes the capacity factor drift:** it rises slowly during each year as panels are added, then drops every January. Look at this in the EDA. Energy-Charts has monthly capacity, but its numbers are on a different scale (123 GW DC in April 2026 against SMARD's 103 GW), so don't mix them.
- **SMARD's data addresses aren't officially documented** and could change without notice. If the load fails with 404 errors, check the addresses its website uses.
- **Zero or negative prices:** the noon forecast is still about 1.5 GW too high in these hours (21% of noon hours). Plants being switched off is the likely reason, not a proven one. Wind forecasts could hint at such hours; not tested, because Open-Meteo answered too slowly. Little to gain: even the real price helps by only 0.03 points.
- **Tried and left out:** giving recent data more weight in LightGBM (half-life of 90, 180 or 365 days). The combined forecast went from 1.93% to 1.91% on the validation year, too little for the extra setting.
- **The level correction can overshoot** after a month that was far too high, as in April 2026.
- **April 2026 is now the weakest month** (nMAE 2.1%, official 1.5%), followed by March (2.0%, official 1.1%).
- **The test year is not completely untouched:** the ideas for snow, recent yield and the level correction came from looking at earlier errors in it. The choice between variants used earlier months only. Say this openly. The daily pipeline (Phase 5) will give a truly fresh test.
- **When did SMARD publish each year's capacity?** The backtest uses the 2026 figure from 1 January 2026. If it came out later, the live forecast would have had to use the old one.
- **Another idea for the weather input:** more locations. V2.
- **SMARD is often late:** a day late on 26, 27 and 28 December, then stuck at 27 December because TenneT's data was missing. The forecast handles this since 2 January 2027. Past forecasts can only be scored once SMARD has the real values. Keep an eye on `actuals_until` in `published/forecasts.csv`.
- **Forecasts for 30 December 2026 to 3 January 2027 were made with gaps in the past generation,** before this was fixed.
- **NumPy is limited to versions below 2.6,** because TensorFlow 2.22 crashes with 2.6 when loading. Remove the limit in `pyproject.toml` once a newer TensorFlow works with it.
- **GitHub starts the planned runs very late or not at all:** the only ones so far began on 26 December at 16:50 and on 27 December at 17:21 UTC, although there were several each morning. On 28 December none of the hourly starts from 01:37 to 05:37 had begun by 05:58, so that forecast (the first one on time) was started by hand. A more reliable start is needed.
- **Newer weather in the daily job:** on 28 December the 00 UTC run could be downloaded between 05:47 and 05:57 UTC. Watch for a few weeks how often it is too late and the job falls back to the 48-hour weather ("WARNING: the newest weather is missing" in the run's log).
- **Forecasts for 26 to 29 December were made with the 48-hour weather only,** before the newer weather was added. Keep that in mind when judging the live results.
- **`history/weather_morning.parquet` ends on a fixed day** (now 29 December 2026). The daily job downloads later days and keeps them in GitHub's cache. Once in a while, download the missing days and run `python -m solarcast.ingest.morning_run`, so that a lost cache doesn't mean hours of downloading.

## Next 3 tasks
1. Check that the daily job works with the late data, and that past days get scored once SMARD has them
2. Decide on a second forecast in the afternoon (depends on whether its data arrives in time)
3. Explain the whole project in interview style, module by module
