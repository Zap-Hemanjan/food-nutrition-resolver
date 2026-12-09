from __future__ import annotations

from datetime import UTC, datetime
from typing import Protocol

import httpx

from ..models import Candidate


class ProviderError(RuntimeError):
    """A provider failed (network, auth, quota). The resolver logs it and moves to the next tier."""


class ChainProvider(Protocol):
    name: str

    def lookup(self, query: str, restaurant: str | None) -> Candidate | None: ...


def now_iso() -> str:
    return datetime.now(UTC).replace(microsecond=0).isoformat()


def to_float(value) -> float | None:
    if value is None or value == "":
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def request_json(client: httpx.Client, method: str, url: str, provider: str, **kwargs) -> dict:
    return request_json_with_headers(client, method, url, provider, **kwargs)[0]


def request_json_with_headers(
    client: httpx.Client, method: str, url: str, provider: str, **kwargs
) -> tuple[dict, httpx.Headers]:
    try:
        resp = client.request(method, url, **kwargs)
    except httpx.HTTPError as exc:
        # Never include the request URL or headers: they may carry an API key.
        raise ProviderError(f"{provider}: network error: {type(exc).__name__}") from exc
    if resp.status_code == 401 or resp.status_code == 403:
        raise ProviderError(f"{provider}: auth refused (HTTP {resp.status_code})")
    if resp.status_code == 402 or resp.status_code == 429:
        raise ProviderError(f"{provider}: quota or rate limit hit (HTTP {resp.status_code})")
    if resp.status_code >= 400:
        raise ProviderError(f"{provider}: HTTP {resp.status_code}: {resp.text[:200]}")
    try:
        return resp.json(), resp.headers
    except ValueError as exc:
        raise ProviderError(f"{provider}: response was not JSON") from exc
