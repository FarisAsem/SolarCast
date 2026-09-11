"""Phase 0 smoke test: confirm the Open-Meteo Forecast API is reachable.

Fetches tomorrow-ish hourly weather for Munich and prints a few rows.
No caching, no Previous Runs (day-ahead) API here on purpose -- that's
Phase 1's src/solarcast/ingest/open_meteo.py. This script only proves the
request shape works, using parameters verified against the live docs at
https://open-meteo.com/en/docs (not guessed -- see hard rule 8).
"""

from __future__ import annotations

import requests

BASE_URL = "https://api.open-meteo.com/v1/forecast"

# Munich, one of the ~10 locations in PROJECT_PLAN.md section 3.
MUNICH_LAT = 48.1374
MUNICH_LON = 11.5755


def fetch_munich_weather() -> dict:
    """Fetch hourly shortwave radiation, cloud cover, and temperature for Munich."""
    params = {
        "latitude": MUNICH_LAT,
        "longitude": MUNICH_LON,
        "hourly": "shortwave_radiation,cloud_cover,temperature_2m",
        "timezone": "UTC",
    }
    response = requests.get(BASE_URL, params=params, timeout=30)
    response.raise_for_status()
    return response.json()


def main() -> None:
    print(f"Fetching hourly forecast for Munich ({MUNICH_LAT}, {MUNICH_LON}) ...")

    payload = fetch_munich_weather()
    hourly = payload.get("hourly", {})
    times = hourly.get("time", [])
    radiation = hourly.get("shortwave_radiation", [])
    clouds = hourly.get("cloud_cover", [])
    temps = hourly.get("temperature_2m", [])

    print(f"Rows returned: {len(times)}")
    print("First 5 hours (time, shortwave_radiation, cloud_cover, temperature_2m):")
    for row in list(zip(times, radiation, clouds, temps))[:5]:
        print(f"  {row}")


if __name__ == "__main__":
    main()
