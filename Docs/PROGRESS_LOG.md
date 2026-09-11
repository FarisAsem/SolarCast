# SolarCast DE – Progress Log

_Last updated: 11 September 2026_

## Current status
- **Phase:** 0 – Setup (10–13 Sep)
- **Overall:** Environment, repo skeleton, and both smoke tests done. Not yet pushed to GitHub.

## Environment
- OS: Windows 11 Pro
- Python version: 3.12.10 (installed via winget; 3.10.1 was already present and is left alone)
- Env manager: venv + pip (`.venv/`, `pip install -e ".[dev]"`) — not `uv`, to avoid adding a new tool this session
- GitHub repo: _(link once created)_
- Dashboard: _(link once deployed)_

## Completed
- [x] Project plan written (`PROJECT_PLAN.md`)
- [x] Python 3.12 installed; `.venv` created; core + dev deps installed via `pyproject.toml`
- [x] Repo folder structure created (`config/`, `data/{raw,processed}/`, `published/`, `notebooks/`, `src/solarcast/{ingest,models}/`, `app/`, `tests/`, `scripts/`, `.github/workflows/`)
- [x] `pyproject.toml`, `.gitignore`, minimal `README.md`
- [x] Smoke test: `scripts/smoke_test_energy_charts.py` — `/public_power?country=de` for one day returns 96 rows (15-min resolution, confirms PROJECT_PLAN.md §3 note) with a `Solar` series
- [x] Smoke test: `scripts/smoke_test_open_meteo.py` — Open-Meteo Forecast API for Munich returns hourly `shortwave_radiation`/`cloud_cover`/`temperature_2m`
- [x] `ruff check .` and `ruff format --check .` pass clean

## Decisions log
| Date | Decision | Reason |
|---|---|---|
| 10 Sep 2026 | V1 target = hourly German public solar generation, day-ahead | Clear signal, strong weather dependence, good first scope |
| 10 Sep 2026 | Model capacity factor, not raw MW | Installed PV grows fast; keeps model valid over time |
| 10 Sep 2026 | Weather inputs from Open-Meteo Previous Runs API (day-1 lead), Jan 2024 → now | Leakage-free, true day-ahead forecasts |
| 10 Sep 2026 | Benchmarks: persistence, seasonal naive, Energy-Charts official day-ahead forecast | Honest comparison, industry-relevant |
| 11 Sep 2026 | Use pip + venv, not `uv`, for Phase 0 | `uv` wasn't installed; pip/venv works immediately with no new tool to add. Can revisit later. |
| 11 Sep 2026 | Smoke-test scripts live in top-level `scripts/`, not `tests/` or `src/solarcast/ingest/` | They're one-off manual checks proving API params work, not the real (cached, retried) ingest code from Phase 1, and not a pytest suite |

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
- Local folder is not yet a git repository; no GitHub repo created yet.

## Next 3 tasks
1. Create GitHub repo `solarcast-de` (private) and push this initial commit
2. Phase 1: `config/settings.yaml` (locations, start date `2024-01-01`, API base URLs)
3. Phase 1: `src/solarcast/ingest/energy_charts.py` — actuals, official forecast, capacity, with monthly chunking + caching to `data/raw/` + retry/backoff
