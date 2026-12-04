"""HTTP helper: retries, user-agent, SSL verification always enabled."""

from __future__ import annotations

import logging
import time

import requests

from src.config import HTTP_RETRIES, HTTP_TIMEOUT, USER_AGENT

log = logging.getLogger(__name__)


def http_get(url: str, timeout: int | None = None, **kwargs) -> requests.Response:
    headers = dict(kwargs.pop("headers", {}) or {})
    headers.setdefault("User-Agent", USER_AGENT)
    headers.setdefault("Accept", "*/*")
    timeout = timeout or HTTP_TIMEOUT
    # Never allow callers to disable TLS verification.
    kwargs.pop("verify", None)
    last_exc: Exception | None = None
    for attempt in range(1, HTTP_RETRIES + 1):
        try:
            resp = requests.get(url, headers=headers, timeout=timeout, verify=True, **kwargs)
            resp.raise_for_status()
            return resp
        except Exception as exc:  # noqa: BLE001 — surface last error after retries
            last_exc = exc
            log.warning("GET %s failed (attempt %s/%s): %s", url, attempt, HTTP_RETRIES, exc)
            if attempt < HTTP_RETRIES:
                time.sleep(min(2 ** attempt, 8))
    raise RuntimeError(f"Failed to fetch {url}: {last_exc}") from last_exc
