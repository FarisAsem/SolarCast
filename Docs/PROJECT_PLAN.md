# SolarCast DE: Day-Ahead Solar Power Forecasting for Germany

**Owner:** Faris Bani Hani
**Start date:** 10 September 2026
**Target:** Publicly usable MVP by 4 October 2026, full V1 by 25 October 2026
**Purpose:** Portfolio project

> This is the original plan from September 2026, with finished tasks ticked off. Some details turned out differently, for example the data source and the way the model is retrained. The reasons are in the decisions log in [PROGRESS_LOG.md](PROGRESS_LOG.md), and the current state is in the [README](../README.md).

---

## 1. What the project is

SolarCast DE predicts **how much solar power Germany will feed into the public grid tomorrow, hour by hour**, using day-ahead weather forecasts. It runs automatically every morning, publishes its forecast to a live dashboard, and tracks its own accuracy against what actually happened and against the official forecast published by the grid side.

### Why this problem matters
- Germany's renewable share of net public electricity generation was 61.8% in H1 2026, and solar hit a record 43.2 TWh in that half year (Fraunhofer ISE / Energy-Charts).
- Grid operators, traders, and battery operators all depend on accurate solar forecasts: solar output drives prices, balancing needs, and when batteries should charge.
- Since 1 October 2025 the European day-ahead auction runs in 15-minute intervals (96 per day instead of 24), which makes renewable forecasting even more important.

---

## 2. Scope

### V1 (in scope)
- Target: German public net **solar** generation, **hourly**, for the next day (24 values).
- Inputs: day-ahead weather forecasts for ~10 locations across Germany, solar geometry, calendar, installed PV capacity.
- Baselines: persistence, seasonal naive, and the official day-ahead solar forecast (from Energy-Charts).
- Models: LightGBM (main), LSTM or CNN-LSTM (comparison).
- Rigorous, leakage-free evaluation with walk-forward validation.
- Daily automated pipeline (GitHub Actions) + live Streamlit dashboard.
- Clean repo: README, tests, Dockerfile, architecture diagram.

### Out of scope for V1 (possible V2)
- 15-minute resolution
- Wind forecasting
- Day-ahead **price** forecasting + battery arbitrage simulation
- Probabilistic forecasts (P10 / P50 / P90)
- Regional (per-TSO) forecasts

---

## 3. Data sources (all free)

| Source | What we use | Access | License |
|---|---|---|---|
| **Energy-Charts API** (Fraunhofer ISE) — `https://api.energy-charts.info` | Actual solar generation (`/public_power`), official solar forecast (`/public_power_forecast`, `production_type=solar`, `forecast_type=day-ahead`), installed capacity (`/installed_power`, `time_step=monthly`), later: day-ahead prices (`/price?bzn=DE-LU`) | No key. Stricter rate limits since v1.5 (Oct 2025) — **cache everything locally, fetch in monthly chunks, pause between calls** | CC BY 4.0, attribution to Energy-Charts.info required. DE-LU prices: CC BY 4.0 from Bundesnetzagentur / SMARD.de |
| **Open-Meteo Previous Runs API** | **True weather forecasts** (fixed lead time; we use 2 days, because 1 day is partly newer than our 08:00 UTC cutoff), available from **January 2024**. This is the leakage-free training input. | No key. Free for non-commercial use (up to 10,000 calls/day) | CC BY 4.0 |
| **Open-Meteo Forecast API** | Tomorrow's weather forecast for the live daily pipeline | No key | CC BY 4.0 |
| **Open-Meteo Historical Forecast API** (optional) | Longer history (~2022+), but it stitches the *first hours* of each run, so it is closer to "nowcast" than a true day-ahead forecast. Only use for pre-training / experiments, and document it. | No key | CC BY 4.0 |
| **SMARD** (Bundesnetzagentur) (optional) | Cross-check of generation data | Download / unofficial API | CC BY 4.0 |

> Always verify exact parameter names in the live docs (api.energy-charts.info, open-meteo.com/en/docs/previous-runs-api) before coding. APIs change.

### Data understanding notes (important, put in README)
- `/public_power` = **public net** generation (what's fed into the public grid). Rooftop self-consumption is not included. Our target is therefore "public solar feed-in", which is also what matters for grid and market.
- Installed PV capacity grows fast, so raw generation drifts upward over time. Model the **capacity factor** (generation ÷ installed capacity), then multiply back.
- Energy-Charts German generation data may come at 15-minute resolution; we aggregate to hourly for V1.

### Training window
- **Jan 2024 → today** (~2.7 years) using Previous Runs API (48-hour lead). That's enough to cover multiple full seasonal cycles.

### Locations
- ~10 points spread over Germany, weighted toward the south and east where PV is concentrated: e.g. Munich, Nuremberg, Augsburg/Regensburg (Bavaria), Stuttgart, Freiburg (Baden-Württemberg), Leipzig (Saxony), Cottbus/Berlin area (Brandenburg), Hanover (Lower Saxony), Cologne/Münster (NRW), Kiel/Hamburg (north).
- Open-Meteo accepts multiple coordinates in one request, which saves calls.
- Optional improvement: weight locations by installed capacity per state (Marktstammdatenregister data).

---

## 4. Architecture

```
                ┌──────────────────────────────────────────────┐
                │           GitHub Actions (daily 08:00 UTC)   │
                │  (before the 12:00 CET day-ahead auction)    │
                └──────────────────────┬───────────────────────┘
                                       │
   ┌────────────────┐    ┌─────────────▼─────────────┐    ┌─────────────────┐
   │ Energy-Charts  │───▶│  1. INGEST                │◀───│   Open-Meteo    │
   │ actuals,       │    │  fetch + cache raw JSON   │    │  day-ahead      │
   │ official fcst, │    └─────────────┬─────────────┘    │  weather        │
   │ capacity       │                  │                  └─────────────────┘
   └────────────────┘    ┌─────────────▼─────────────┐
                         │  2. STORE (DuckDB/Parquet)│
                         │  clean, UTC, hourly       │
                         └─────────────┬─────────────┘
                         ┌─────────────▼─────────────┐
                         │  3. FEATURES              │
                         │  weather, sun position,   │
                         │  clear-sky, calendar, cap │
                         └─────────────┬─────────────┘
                         ┌─────────────▼─────────────┐
                         │  4. PREDICT tomorrow      │
                         │  (LightGBM; weekly retrain│
                         └─────────────┬─────────────┘
                         ┌─────────────▼─────────────┐
                         │  5. EVALUATE yesterday    │
                         │  vs actual + official     │
                         └─────────────┬─────────────┘
                         ┌─────────────▼─────────────┐
                         │  6. PUBLISH               │
                         │  commit forecasts.csv &   │
                         │  metrics.csv to repo      │
                         └─────────────┬─────────────┘
                                       │
                         ┌─────────────▼─────────────┐
                         │  Streamlit dashboard      │
                         │  (Streamlit Community     │
                         │   Cloud, reads repo files)│
                         └───────────────────────────┘
```

**Why this design:** zero cost, no server to maintain, everything reproducible and visible in the repo history. The daily commit history itself becomes proof that the system runs in production.

---

## 5. Tech stack

| Layer | Tool | Why |
|---|---|---|
| Language | Python 3.12 | Standard for DS/ML |
| Env / deps | `uv` (or `venv` + `pip`) with `pyproject.toml` | Modern, reproducible |
| HTTP | `requests` (+ simple retry/backoff) | APIs + rate limits |
| Data | `pandas`, `pyarrow` | Core wrangling |
| Storage | `DuckDB` + Parquet | Fast local analytics DB, single file, plain SQL |
| Solar physics | `pvlib` | Sun position, clear-sky irradiance |
| ML | `LightGBM`, `scikit-learn` | Industry standard for tabular forecasting |
| Deep learning | `TensorFlow / Keras` | Widely used for sequence models |
| Viz | `plotly`, `matplotlib` | EDA + dashboard |
| Dashboard | `Streamlit` (Community Cloud) | Free hosting, fast to build |
| Automation | GitHub Actions (cron + CI) | Free, visible, production-like |
| Quality | `pytest`, `ruff` | Tests + linting |
| Packaging | `Docker` | Reproducibility |
| Config | YAML (`config/settings.yaml`) | Locations, dates, paths |

No GPU needed. A normal laptop is fine.

---

## 6. Repository structure

```
solarcast-de/
├── README.md
├── pyproject.toml
├── .gitignore                  # data/, .venv/, __pycache__/, *.duckdb (except published/)
├── config/
│   └── settings.yaml           # locations, date ranges, API base URLs
├── data/                       # gitignored
│   ├── raw/                    # cached API responses (JSON/Parquet)
│   └── processed/              # clean hourly tables, solarcast.duckdb
├── published/                  # COMMITTED: small outputs the dashboard reads
│   ├── forecasts.csv
│   └── metrics.csv
├── notebooks/
│   ├── 01_eda.ipynb
│   ├── 02_baselines.ipynb
│   └── 03_models.ipynb
├── src/solarcast/
│   ├── __init__.py
│   ├── config.py
│   ├── ingest/
│   │   ├── energy_charts.py
│   │   └── open_meteo.py
│   ├── storage.py
│   ├── features.py
│   ├── baselines.py
│   ├── models/
│   │   ├── lgbm.py
│   │   └── lstm.py
│   ├── evaluate.py
│   └── pipeline.py             # the daily job: ingest → predict → evaluate → publish
├── app/
│   └── streamlit_app.py
├── tests/
│   ├── test_ingest.py
│   ├── test_features.py
│   └── test_evaluate.py
├── .github/workflows/
│   ├── ci.yml                  # ruff + pytest on every push
│   └── daily_forecast.yml      # cron 08:00 UTC
├── Dockerfile
└── docs/
    ├── architecture.png
    └── results.md
```

---

## 7. Modelling approach

### Target
`capacity_factor[h] = solar_generation_MW[h] / installed_pv_MW[month]` for each hour of tomorrow (UTC). Final forecast = predicted capacity factor × installed capacity.

### Features (only things known at forecast time, ~08:00 UTC the day before)
- **Day-ahead weather** per location: global horizontal irradiance (`shortwave_radiation`), direct and diffuse radiation, cloud cover (total / low / mid / high), temperature (panel efficiency drops when hot), snowfall / snow depth (snow-covered panels in winter).
- **Solar geometry** (pvlib): solar elevation, azimuth, clear-sky irradiance, and the **clear-sky index** (forecast irradiance ÷ clear-sky irradiance).
- **Calendar:** hour of day, day of year as sin/cos, weekend flag (minor).
- **Capacity:** installed PV (monthly, interpolated).
- **Recent actuals:** only those actually available at 08:00 UTC (e.g., yesterday's full-day generation). Never same-day values that would not exist yet.

### Baselines (must beat these)
1. **Persistence:** tomorrow = today (use last full day available).
2. **Seasonal naive / climatology:** average of the same hour over the last 7 days.
3. **Official day-ahead forecast** from Energy-Charts `/public_power_forecast`. Beating persistence is expected; getting close to (or beating) the official forecast is a strong result.

### Models
1. **LightGBM** (main model): one model predicting capacity factor for any hour, using the hour as a feature. Tune with a small, time-aware search.
2. **LSTM or 1D-CNN-LSTM**: input = sequence of 24 hourly weather feature vectors for tomorrow, output = 24 capacity factors. Direct comparison to LightGBM. (Honest expectation: LightGBM usually wins on this kind of tabular problem. Documenting *why* is itself a good result.)

### Validation: walk-forward, never random splits
- For each month in the last 12 months: train on all data **before** that month, predict that month, record errors. This covers all seasons and mimics real deployment.
- Final "production" model: trained on everything, retrained weekly in the pipeline.

### Metrics
- **MAE** and **RMSE** in MW.
- **nMAE** = MAE ÷ installed capacity (makes months and years comparable).
- **Skill score** = 1 − MAE_model ÷ MAE_baseline (vs persistence and vs official forecast).
- Report on **daylight hours only** (night is trivially zero and inflates results), and show it explicitly.

### Error analysis
- Error by month, by hour, by weather situation (clear / cloudy / fog / snow).
- Worst 5 days: plot forecast vs actual, explain why (fog, snow on panels, convective clouds, curtailment during negative prices).
- Feature importance (LightGBM gain + SHAP if time allows).

---

## 8. Critical pitfalls (read before coding)

1. **Data leakage (the big one).** Training inputs must be weather *forecasts* issued the day before, not observed weather. Using observed weather makes results look far better than reality. That's why we use the Open-Meteo **Previous Runs API** (48-hour lead). If any part uses stitched / near-analysis data, say so clearly in the README.
2. **Time zones and DST.** Store everything in **UTC**. Convert only for display (Europe/Berlin). DST days have 23 or 25 local hours; UTC avoids that mess.
3. **Resolution mismatch.** Generation may be 15-minute, weather hourly. Aggregate generation to hourly means (MW) consistently, and document the choice.
4. **Capacity growth.** Without normalizing by capacity, the model underestimates the future. Use capacity factor.
5. **Night hours.** Exclude from metrics (or report separately).
6. **Rate limits.** Cache raw responses to `data/raw/`, never refetch what you have, fetch month by month, add retries with backoff and short sleeps.
7. **Missing / revised data.** Actuals can arrive late or be revised. The daily pipeline should evaluate "yesterday" but allow re-evaluation later.
8. **Attribution.** README must credit Energy-Charts.info (Fraunhofer ISE), SMARD/Bundesnetzagentur (if used), and Open-Meteo (CC BY 4.0).
9. **Scope creep.** Ship the MVP first. V2 ideas go into a list, not into the code, until V1 is done.

---

## 9. Timeline (part-time)

| Phase | Dates | Goal | Done when |
|---|---|---|---|
| **0. Setup** | Thu 10 – Sun 13 Sep | Environment + repo | Repo on GitHub, env installs, first API call returns data |
| **1. Data pipeline** | 14 – 20 Sep | Reliable, cached data | DuckDB has clean hourly table (Jan 2024 → now): actual solar, official forecast, capacity, day-ahead weather for all locations. Ingest tests pass. |
| **2. EDA + baselines** | 21 – 27 Sep | Understand data, set the bar | EDA notebook with key plots; persistence, seasonal naive, and official forecast evaluated with walk-forward metrics |
| **3. LightGBM + MVP publish** | 28 Sep – 4 Oct | First real model, public repo | LightGBM beats persistence clearly; README v1 with results table; **repo public** |
| **4. Deep model + error analysis** | 5 – 11 Oct | Comparison + insight | LSTM/CNN-LSTM trained and compared; error analysis section with worst-day plots and feature importance |
| **5. Automation + dashboard** | 12 – 18 Oct | Production | Daily GitHub Action runs green for 3+ days; Streamlit dashboard live with tomorrow's forecast and accuracy history |
| **6. Polish + launch** | 19 – 25 Oct | Finished V1 | Dockerfile, CI, architecture diagram, final README |
| **V2 (optional)** | 26 Oct – mid Nov | Price forecasting + battery simulation | See section 11 |

---

## 10. Detailed task checklist

### Phase 0: Setup
- [x] Install Python 3.12, Git, VS Code (+ Python & Jupyter extensions)
- [x] Virtual environment with `python -m venv .venv`
- [x] Create GitHub repo `solarcast-de` (start private, go public at Phase 3)
- [x] Clone locally, create the folder structure from section 6
- [x] `pyproject.toml` with core deps: pandas, pyarrow, requests, duckdb, pvlib, lightgbm, scikit-learn, plotly, matplotlib, streamlit, pyyaml, pytest, ruff, jupyter
- [x] `.gitignore` (data/, .venv/, __pycache__/, .ipynb_checkpoints/)
- [x] First smoke test: fetch one day of `/public_power` for `country=de` and print the solar series
- [x] First smoke test: fetch one day from Open-Meteo for Munich
- [x] First commit + push

### Phase 1: Data pipeline
- [x] `config/settings.yaml`: locations (name, lat, lon), start date `2024-01-20`, API base URLs
- [x] `ingest/smard.py` and `ingest/energy_charts.py`: functions for actuals, official day-ahead solar forecast, monthly installed capacity; monthly chunking, caching to `data/raw/`, retry with backoff
- [x] `ingest/open_meteo.py`: Previous Runs API (48-hour lead) for all locations
- [x] `storage.py`: load raw → clean → UTC hourly → write DuckDB tables (`actuals`, `official_forecast`, `capacity`, `weather_da`)
- [x] Data quality checks: missing hours, duplicates, negative values, DST days, row counts per day (should be 24)
- [x] `tests/test_ingest.py` (parsing logic with saved sample responses, no live calls in tests)

### Phase 2: EDA + baselines
- [x] Plots: daily profile by season, generation vs irradiance scatter, capacity growth, capacity factor over time
- [x] Correlation of each location's irradiance with national generation
- [x] `evaluate.py`: metrics (MAE, RMSE, nMAE, skill), daylight mask, walk-forward loop
- [x] `baselines.py`: persistence, seasonal naive; load official forecast
- [x] Baseline results table (per month + overall)

### Phase 3: LightGBM + MVP
- [x] `features.py`: pvlib solar position + clear-sky, clear-sky index, calendar, snow, recent yield
- [x] `tests/test_features.py` (e.g., solar elevation at night < 0, no future leakage)
- [x] `models/lgbm.py`: train / predict
- [x] Walk-forward evaluation vs all baselines
- [x] README v1: problem, data, method, results table, limitations, attribution
- [ ] Make repo public

### Phase 4: Deep model + error analysis
- [x] `models/lstm.py`: sequence dataset (24 × features → 24 outputs), fixed number of training rounds
- [x] Same walk-forward evaluation, comparison table
- [x] Error analysis: by month, hour, weather type; worst-5-days plots; importance of the inputs
- [x] Results: README and `notebooks/02_error_analysis.ipynb` (instead of `docs/results.md`)

### Phase 5: Automation + dashboard
- [x] `pipeline.py`: ingest latest → predict tomorrow → evaluate yesterday → write `published/forecasts.csv` and `published/metrics.csv`
- [x] Retraining: on every daily run (instead of weekly)
- [x] `.github/workflows/daily_forecast.yml`: every morning before 08:00 UTC, run pipeline, commit `published/` changes
- [x] `.github/workflows/tests.yml`: ruff + pytest on push
- [x] `app/streamlit_app.py`: tomorrow's forecast chart (vs official), last 30 days forecast vs actual, rolling nMAE, data attribution footer
- [ ] Deploy on Streamlit Community Cloud; add link to README

### Phase 6: Polish + launch
- [x] Dockerfile (runs pipeline or dashboard)
- [x] Architecture diagram (in the README)
- [x] Final README (see section 12)

---

## 11. V2 ideas (only after V1 is done)

1. **Day-ahead price forecasting (DE-LU, 15-minute).** Features: solar + wind + load forecasts (Energy-Charts `/public_power_forecast`), calendar, holidays, recent prices. Interesting analysis: negative prices on sunny weekends, the "duck curve".
2. **Battery arbitrage simulation.** Use the price forecast to schedule a simulated battery (e.g., 1 MW / 2 MWh): charge at cheapest quarter-hours, discharge at the most expensive. Report profit with forecast vs perfect foresight. This translates ML into €.
3. **Probabilistic forecasts:** LightGBM quantile regression for P10/P50/P90 bands on the dashboard.
4. **Wind forecasting** with the same pipeline (onshore + offshore).
5. **15-minute resolution** for solar.

---

## 12. Final README outline

1. Title + one-line description + dashboard link + badges (CI, daily run)
2. Why it matters (2–3 sentences, the Germany solar context)
3. Results table (model vs persistence vs official forecast: nMAE, skill score)
4. Dashboard screenshot
5. Architecture diagram
6. Data sources + attribution + licenses
7. Method: target, features, leakage-free design, walk-forward validation
8. Error analysis highlights (2–3 plots with explanations)
9. Limitations (honest)
10. How to run (uv / Docker)
11. Roadmap (V2)
12. About me (1–2 lines + LinkedIn)

---

## 13. Risks and mitigations

| Risk | Mitigation |
|---|---|
| API rate limits / downtime | Local cache, chunked fetching, retries; pipeline fails gracefully and retries next day |
| Previous Runs API history too short for some variables | Fall back to Historical Forecast API for pre-2024 experiments, clearly documented |
| Official forecast hard to beat | That's fine. Report the gap honestly; beating persistence strongly + good error analysis is already a strong result |
| Limited time | Phase 3 MVP is the priority; everything after is a bonus |
| GitHub Actions cron delays | Schedule at 08:00 UTC, well before the 12:00 CET auction |

---

## 14. Hard rules

1. Store all timestamps in **UTC**. Convert to Europe/Berlin only for display.
2. Train on weather **forecasts** (Open-Meteo Previous Runs API, 48-hour lead), never on observed weather.
3. Features may only use data available at ~08:00 UTC the day before the target day.
4. Target = capacity factor (generation ÷ installed capacity). Multiply back for MW.
5. Validation = walk-forward by month. Never random splits.
6. Score daylight hours only, and always compare with persistence, seasonal naive and the official day-ahead forecast.
7. Cache raw API responses in `data/raw/` and never refetch complete months. Fetch by month, with retries and backoff.
8. Don't guess API parameters. Check the docs or make a small test call first.
9. Never commit `data/`, secrets or large files.
10. Credit SMARD, Open-Meteo and Energy-Charts (CC BY 4.0).
