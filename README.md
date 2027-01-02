# SolarCast DE

[![Tests](https://github.com/FarisAsem/SolarCast/actions/workflows/tests.yml/badge.svg)](https://github.com/FarisAsem/SolarCast/actions/workflows/tests.yml)
[![Daily forecast](https://github.com/FarisAsem/SolarCast/actions/workflows/daily_forecast.yml/badge.svg)](https://github.com/FarisAsem/SolarCast/actions/workflows/daily_forecast.yml)

Forecasts how much solar power Germany will generate tomorrow, hour by hour, from weather forecasts. A new forecast is made and scored automatically every morning.

**[Open the live dashboard](https://solarcast-wwgk3h5ifcyqubjzilwdwm.streamlit.app/)**

**Result:** over a 12-month backtest, the average error is **67% lower than persistence** (repeating the last full day). It does not beat the official forecast, which is published about 10 hours later.

![Actual solar generation, this project's forecast and the official forecast in a typical week](Docs/images/typical_week.png)

_The week is chosen by a rule, not by eye: it is the one with the median error of all full weeks in the test year. In this week both forecasts are almost equally close; over the whole year the official one is clearly better._

## Why it matters

Solar output changes with every cloud, and the grid must stay in balance at all times. Grid operators, power traders and battery operators therefore need to know today how much solar power arrives tomorrow. The task keeps growing: according to SMARD, Germany's installed solar capacity rose from 77 GW in 2024 to 103 GW in 2026.

## Results

Walk-forward backtest, December 2025 to November 2026, 4,632 daylight hours:

| Forecast | MAE (MW) | RMSE (MW) | nMAE | Improvement over persistence (MAE) |
|---|---:|---:|---:|---:|
| Persistence (last full day) | 4,746 | 7,201 | 4.6% | – |
| Seasonal naive (mean of the last 7 full days) | 4,504 | 6,644 | 4.4% | 5% |
| LightGBM | 1,832 | 2,679 | 1.8% | 61% |
| LSTM (neural network) | 1,692 | 2,426 | 1.7% | 64% |
| Average of both | 1,664 | 2,424 | 1.6% | 65% |
| **SolarCast: average with level correction** | **1,572** | **2,302** | **1.5%** | **67%** |
| Official day-ahead forecast | 1,250 | 1,813 | 1.2% | 74% |

- **MAE** is the average miss and **RMSE** gives large misses more weight. **nMAE** is the average miss as a share of installed capacity.
- SolarCast beats both simple baselines in each of the 12 months.
- Both steps after LightGBM were chosen on the 12 months before the test year. There, averaging lowered the error from 1.96% to 1.82%, and the level correction lowered it to 1.66%.
- The newest improvement is a second, newer weather forecast. It lowered the error from 1,750 to 1,572 MW. With the same training period for both versions, it helped in 11 of 12 months, in the validation year as well as in the test year.
- The official forecast is published by 18:00 on the day before. This project's cutoff is 08:00 UTC, so the official forecast can use newer weather data.

### Where the error comes from

The [error analysis](notebooks/02_error_analysis.ipynb) looks behind the average:

- **83% of the error is a whole day forecast too high or too low.** The shape of the day is mostly right. The amount of sunshine is what goes wrong.
- **The official forecast missed the five worst days in the same direction, but by less.** It comes out about 10 hours later and can use newer weather.
- **Without the level correction, the forecast is 0.9 GW too high around noon.** With it, 0.3 GW are left. Most of the rest comes from hours with power prices of zero or below, when plants are probably switched off. Tomorrow's prices are not known yet when the forecast is made.

## How it works

```mermaid
flowchart LR
    A[SMARD<br>generation, capacity,<br>official forecast] --> C[(Raw files<br>one per month)]
    B[Open-Meteo<br>two weather forecasts,<br>one new, one older] --> C
    C --> D[Cleaning and<br>quality checks]
    D --> E[(DuckDB<br>hourly, UTC)]
    E --> F[Features]
    F --> G[LightGBM]
    F --> H[LSTM]
    G --> I[Average]
    H --> I
    I --> M[Level<br>correction]
    M --> J[Walk-forward<br>backtest]
    M --> K[Daily forecast<br>GitHub Actions]
    K --> L[Dashboard<br>Streamlit]
```

**Target.** The model predicts the *capacity factor*: generation divided by installed capacity. It stays comparable while Germany keeps adding panels. Multiplying by capacity gives MW.

**Features**, for 10 locations across Germany:

- Weather: radiation, cloud cover, temperature, and snowfall of the hour and the last 3 and 7 days, from the newest forecast. Radiation and cloud cover also from an older one, because the two make partly different mistakes
- Sun: its height, the radiation a cloudless sky would give, and the ratio of forecast to cloudless radiation
- Calendar: hour, day of the year, weekend
- Past generation: the last full day and the average of the last 7
- Recent yield: generation per unit of forecast radiation over the last 7 and 30 full days. It can show snow on the panels or an outdated capacity figure without knowing the cause

**Models.** Both learn from the same features:

- **LightGBM** builds many small decision trees and predicts each hour on its own.
- **The LSTM** is a small neural network that reads the 24 hours of a day as one sequence, forwards and backwards. Its result depends on random starting values: in one test, the same design scored between 1.98% and 2.07%. So three networks are trained and averaged.

**Level correction.** If the forecasts of the last 21 days were too high compared with what was generated, the next one is lowered, and the other way round. The level drifts because the capacity figure changes only once a year, while panels are added all the time. The correction is deliberately cautious: it adds 10 days without error, so a few unusual days change little.

**Testing.** Each test month is predicted by a model trained only on earlier data. Model settings and features were chosen on the 12 months *before* the test year.

### Only data that existed at forecast time

A backtest is worthless if the model sees information from the future. The forecast for day D counts as made at 08:00 UTC on the day before (D-1), so:

- **Weather** inputs are archived *forecasts*, never observations. There are two:
  - The newest one before the cutoff: the run that the European weather centre ECMWF starts at 00:00 UTC on D-1. On the first morning checked, it could be downloaded at about 05:50 UTC.
  - One made 48 hours ahead. The archive's 24-hour forecasts look like the natural choice, but for an afternoon hour they were made in the afternoon of D-1, after the cutoff.
- **Past generation** ends at D-2, the last complete day. This also applies to the baselines.
- **Automated tests** change all generation from D-1 onwards and check that the features stay the same.

### A hidden one-hour shift

SMARD labels an hour by its start, while Open-Meteo reports radiation as the average of the *preceding* hour. Joining both on the timestamp pairs each hour with the wrong sunshine. Moving radiation one hour earlier raises its correlation with generation from 0.90 to 0.97. The [exploration notebook](notebooks/01_eda.ipynb) shows this and other findings.

## The daily job

Every morning GitHub Actions loads the new data, trains both models again, forecasts the next day and scores the past forecasts. GitHub often starts planned runs late, so there are many planned starts each morning, and the first one makes the forecast.

- **It waits for the newest weather.** If that hasn't arrived by 07:15 UTC, the forecast is made with the 48-hour weather alone.
- **Forecasts are never changed afterwards.** New rows are added to [`published/forecasts.csv`](published/forecasts.csv) with the time they were made. A forecast made after 08:00 UTC is marked as late, and a missed day stays missing.
- **[The dashboard](https://solarcast-wwgk3h5ifcyqubjzilwdwm.streamlit.app/)** shows the newest forecast with its likely range and the weather behind it, how good the forecasts are, and any day, week or month of the backtest next to what really happened. Live forecasts are added once their real values are published.

<img src="Docs/images/dashboard.png" alt="Dashboard with the solar power forecast for the next day and the weather behind it" width="720">

## Limitations

- **Snow:** after more than 1 cm of snow, the forecast is still about 6% too high on average. The test year has only 37 such days, so the snow features are hard to judge.
- **The newest weather may come late:** the backtest assumes that it is always there in time. When it isn't, that day's forecast is as good as the older version of this project (average error 1,750 MW).
- **Free data limits:** the weather archive answers slowly and has a daily limit. Loading all past runs takes hours, so they are kept in this repo.
- **The test year is not perfectly untouched:** the ideas for the snow and recent-yield features, the level correction and the newer weather came from earlier errors in it. The choice between variants used earlier months only. The daily forecasts are the truly fresh test.
- **SMARD can be days late:** the backtest assumes that the generation of the last full day is always known. In the last week of 2026, SMARD stopped on 27 December and had nothing newer for days. The job then looks back from the newest full day it has. In a test on 8 earlier months, this kept the error almost the same with data 1, 5 or 10 days late (about 1,560 to 1,590 MW, against 1,580 MW on time, before the level correction).
- **Yearly capacity:** SMARD updates installed capacity once a year, and the backtest assumes each figure was known on 1 January.
- **Undocumented source:** SMARD's download addresses are the ones its website uses. They could change without notice.

## Run it yourself

You need Python 3.12 or newer. No API keys are required.

```bash
git clone https://github.com/FarisAsem/solarcast.git
cd solarcast
python -m venv .venv
```

Activate the environment with `source .venv/bin/activate` (macOS, Linux) or `.venv\Scripts\Activate.ps1` (Windows PowerShell). Then:

```bash
pip install -c constraints.txt -e ".[dev]"
python -m solarcast.backfill      # download the data (several minutes the first time)
python -m solarcast.models.blend  # run the backtest (about 10 minutes)
python -m solarcast.pipeline      # load new data and forecast tomorrow
streamlit run app/streamlit_app.py  # open the dashboard
pytest -q                         # run the tests (no internet needed)
```

The backfill loads all complete months up to today, so your numbers will cover a later period than the table above. To get the same period, use `python -m solarcast.backfill --end 2026-11-30` on a fresh copy. The newer weather forecasts up to the last update of `history/` come with the repo. Later days are downloaded one by one, up to half a minute each.

Or open the dashboard with Docker:

```bash
docker build -t solarcast .
docker run -p 8501:8501 solarcast     # then open http://localhost:8501
```

| Path | Content |
|---|---|
| `src/solarcast/ingest/` | Downloads from SMARD, Open-Meteo and Energy-Charts |
| `src/solarcast/storage.py` | Cleaning, quality checks, DuckDB tables |
| `src/solarcast/features.py` | Model inputs |
| `src/solarcast/baselines.py`, `evaluate.py` | Baselines, metrics, walk-forward test |
| `src/solarcast/models/` | LightGBM, LSTM, the combined forecast and the backtest |
| `src/solarcast/pipeline.py` | Daily job: new data, forecast, scores |
| `app/` | Dashboard, reads only `published/`. `views/` holds the pages, `tables.py` the numbers, `ui.py` the charts |
| `.github/workflows/` | Daily forecast, and tests on every push |
| `constraints.txt` | The tested version of every package. The daily job, the tests and Docker install these, so a new release can't break the job overnight |
| `history/` | Past runs of the newer weather forecast |
| `notebooks/` | Data exploration and error analysis |
| `Docs/PROGRESS_LOG.md` | Decisions, results and open issues |

## What's next

- A likely range that gets wider on days with uncertain weather. Today it only depends on how high the forecast is

## Data sources

- Solar generation, official day-ahead forecast and installed capacity: Bundesnetzagentur | [SMARD.de](https://www.smard.de), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
- Weather forecasts: [Open-Meteo.com](https://open-meteo.com), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The newer one is the IFS model of [ECMWF](https://www.ecmwf.int), also CC BY 4.0. `history/` holds a part of this data: 10 places, 6 values, only the day after each run
- Day-ahead power prices, for the error analysis only: Bundesnetzagentur | [SMARD.de](https://www.smard.de), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
- Alternative generation source: [Energy-Charts.info](https://energy-charts.info) (Fraunhofer ISE), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

The data was converted to hourly UTC values and combined.

## License

The code is available under the [MIT License](LICENSE). The data keeps the licenses of its sources listed above.

## Author

Faris Bani Hani · [GitHub](https://github.com/FarisAsem)
