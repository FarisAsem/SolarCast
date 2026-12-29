"""Load config/settings.yaml into typed, easy-to-use objects.

Centralizing this means locations, the start date, and API base URLs live
in exactly one place (config/settings.yaml) instead of being hardcoded
across ingest modules, notebooks, and the pipeline.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass
from pathlib import Path

import yaml

# repo_root/src/solarcast/config.py -> repo_root
REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SETTINGS_PATH = REPO_ROOT / "config" / "settings.yaml"


@dataclass(frozen=True)
class Location:
    """One weather sample point (a city used as a proxy for its region)."""

    name: str
    lat: float
    lon: float


@dataclass(frozen=True)
class ApiConfig:
    energy_charts_base: str
    smard_base: str
    open_meteo_previous_runs_base: str
    open_meteo_single_runs_base: str


@dataclass(frozen=True)
class Settings:
    country: str
    start_date: dt.date
    locations: tuple[Location, ...]
    power_source: str  # "smard" or "energy_charts"
    api: ApiConfig


def load_settings(path: Path | str = DEFAULT_SETTINGS_PATH) -> Settings:
    """Read and validate config/settings.yaml."""
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))

    locations = tuple(
        Location(name=loc["name"], lat=float(loc["lat"]), lon=float(loc["lon"]))
        for loc in raw["locations"]
    )
    api = ApiConfig(**raw["api"])

    return Settings(
        country=raw["country"],
        start_date=dt.date.fromisoformat(raw["start_date"]),
        locations=locations,
        power_source=raw["power_source"],
        api=api,
    )
