"""Phase 0 smoke test: confirm the Energy-Charts /public_power endpoint is reachable.

Fetches one day of German public net generation and prints the solar series.
No caching or retry logic here on purpose -- that belongs in
src/solarcast/ingest/energy_charts.py (Phase 1). This script only proves the
request shape works, using parameters verified against the live API schema
at https://api.energy-charts.info/openapi.json (not guessed -- see
hard rule 8).
"""

from __future__ import annotations

import datetime as dt

import requests

BASE_URL = "https://api.energy-charts.info/public_power"


def fetch_one_day(day: dt.date) -> dict:
    """Fetch public power generation for Germany for a single day (UTC)."""
    params = {
        "country": "de",
        "start": day.isoformat(),
        "end": day.isoformat(),
    }
    response = requests.get(BASE_URL, params=params, timeout=30)
    response.raise_for_status()
    return response.json()


def main() -> None:
    # Yesterday: today's data may still be incomplete/provisional.
    day = dt.datetime.now(dt.UTC).date() - dt.timedelta(days=1)
    print(f"Fetching /public_power for country=de, {day} ...")

    payload = fetch_one_day(day)

    timestamps = payload.get("unix_seconds", [])
    production_types = payload.get("production_types", [])
    solar = next((p for p in production_types if p.get("name") == "Solar"), None)

    print(f"Rows returned: {len(timestamps)}")
    print(f"Production types present: {[p.get('name') for p in production_types]}")

    if solar is None:
        print("No 'Solar' production type found in response.")
        return

    values = solar["data"]
    print(f"Solar series length: {len(values)}")
    print("First 5 (unix_seconds, solar_MW):")
    for ts, val in list(zip(timestamps, values))[:5]:
        readable = dt.datetime.fromtimestamp(ts, tz=dt.UTC).isoformat()
        print(f"  {readable}  {val}")


if __name__ == "__main__":
    main()
