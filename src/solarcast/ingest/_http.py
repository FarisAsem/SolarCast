"""Shared HTTP-with-retry helper for ingest modules.

Both Energy-Charts and Open-Meteo clients need the same "retry with backoff
on transient failure" behavior; kept in one place instead of duplicated.
"""

from __future__ import annotations

import time
from typing import Any

import requests

MAX_RETRIES = 5
BACKOFF_BASE_SECONDS = 2.0


class NotFoundError(RuntimeError):
    """The server answered 404: this file doesn't exist (yet)."""


def get_with_retry(url: str, params: dict[str, Any]) -> Any:
    """GET with exponential backoff on failure. Raises after MAX_RETRIES.

    A 404 raises NotFoundError at once: asking again wouldn't help.
    """
    last_error: Exception | None = None
    for attempt in range(MAX_RETRIES):
        try:
            response = requests.get(url, params=params, timeout=30)
            if response.status_code == 404:
                raise NotFoundError(f"Not found: {response.url}")
            if response.status_code == 429 or response.status_code >= 500:
                raise requests.HTTPError(
                    f"Retryable status {response.status_code} for {response.url}"
                )
            response.raise_for_status()
            return response.json()
        except (requests.RequestException, ValueError) as exc:
            last_error = exc
            time.sleep(BACKOFF_BASE_SECONDS * (2**attempt))
    raise RuntimeError(f"Failed to GET {url} after {MAX_RETRIES} attempts") from last_error
