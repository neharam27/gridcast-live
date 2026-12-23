"""HTTP client with bounded retries for the public data APIs."""

import time

import httpx

RETRY_STATUS = {429, 500, 502, 503, 504}


def make_client(**kwargs) -> httpx.Client:
    return httpx.Client(
        timeout=httpx.Timeout(60, connect=15),
        headers={"User-Agent": "gridcast-live/0.1", "Accept": "application/json"},
        **kwargs,
    )


def get_json(client: httpx.Client, url: str, params=None, attempts: int = 4, sleep=time.sleep):
    """GET JSON, retrying transient failures with exponential backoff."""
    for attempt in range(attempts):
        last = attempt == attempts - 1
        wait = 2.0**attempt
        try:
            response = client.get(url, params=params)
        except httpx.TransportError:
            if last:
                raise
        else:
            if response.status_code not in RETRY_STATUS or last:
                response.raise_for_status()
                return response.json()
            header = response.headers.get("Retry-After", "")
            if header.isdigit():
                wait = min(float(header), 60.0)
        sleep(wait)
    raise ValueError("attempts must be at least 1")
