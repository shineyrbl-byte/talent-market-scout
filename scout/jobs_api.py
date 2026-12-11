"""A small Adzuna client with retries, backoff and response normalisation.

API reference: https://developer.adzuna.com/docs/search
GET https://api.adzuna.com/v1/api/jobs/{country}/search/{page}

Failure handling:
* 429 and 5xx responses, timeouts and connection errors are retried with
  exponential backoff (honouring Retry-After when present).
* 401/403 are not retried: they mean the keys are wrong, so we raise a
  *fatal* error and the graph stops broadening.
* Anything still failing after retries raises AdzunaError, which the tool turns
  into an error message for the model instead of crashing the run.
"""

from __future__ import annotations

import logging
import random
import time
from typing import Any, Callable

import requests

from .config import get_settings

log = logging.getLogger(__name__)
BASE_URL = "https://api.adzuna.com/v1/api/jobs/{country}/search/{page}"
RESULTS_PER_PAGE = 50  # Adzuna's maximum


class AdzunaError(Exception):
    def __init__(self, message: str, fatal: bool = False):
        super().__init__(message)
        self.fatal = fatal


def _sleep(seconds: float) -> None:  # separate so tests can patch it out
    time.sleep(seconds)


def _get_with_retries(url: str, params: dict[str, Any], http_get: Callable[..., Any]) -> dict:
    s = get_settings()
    last_err = "unknown error"
    for attempt in range(s.http_retries + 1):
        try:
            resp = http_get(url, params=params, timeout=s.http_timeout)
        except (requests.Timeout, requests.ConnectionError) as e:
            last_err = f"{type(e).__name__}: {e}"
        else:
            if resp.status_code == 200:
                try:
                    return resp.json()
                except ValueError:
                    last_err = "invalid JSON from Adzuna"
            elif resp.status_code in (401, 403):
                raise AdzunaError(
                    f"Adzuna rejected the credentials (HTTP {resp.status_code}). "
                    "Check ADZUNA_APP_ID / ADZUNA_APP_KEY.", fatal=True)
            elif resp.status_code == 429 or resp.status_code >= 500:
                last_err = f"HTTP {resp.status_code}"
                retry_after = resp.headers.get("Retry-After") if hasattr(resp, "headers") else None
                if retry_after and str(retry_after).isdigit() and attempt < s.http_retries:
                    _sleep(min(float(retry_after), 30))
                    continue
            else:
                # 400 etc.: retrying the same request will not help
                raise AdzunaError(f"Adzuna returned HTTP {resp.status_code}: {resp.text[:200]}")
        if attempt < s.http_retries:
            backoff = min(2 ** attempt, 16) + random.uniform(0, 0.5)
            log.warning("Adzuna request failed (%s); retrying in %.1fs", last_err, backoff)
            _sleep(backoff)
    raise AdzunaError(f"Adzuna request failed after {s.http_retries + 1} tries: {last_err}")


def _to_float(v: Any) -> float | None:
    try:
        f = float(v)
        return f if f > 0 else None
    except (TypeError, ValueError):
        return None


def normalise(raw: dict, query: str) -> dict:
    """Map one Adzuna result onto our Posting shape, tolerating missing fields."""
    return {
        "id": str(raw.get("id") or raw.get("redirect_url") or ""),
        "title": (raw.get("title") or "").strip(),
        "company": ((raw.get("company") or {}).get("display_name") or "Unknown").strip(),
        "location": ((raw.get("location") or {}).get("display_name") or "").strip(),
        "created": raw.get("created") or "",
        "description": (raw.get("description") or "").strip(),
        "url": raw.get("redirect_url") or "",
        "salary_min": _to_float(raw.get("salary_min")),
        "salary_max": _to_float(raw.get("salary_max")),
        "salary_is_predicted": str(raw.get("salary_is_predicted", "0")) == "1",
        "contract_time": raw.get("contract_time"),
        "category": (raw.get("category") or {}).get("label"),
        "query": query,
    }


def search(
    what: str,
    country: str,
    where: str = "",
    pages: int = 1,
    max_days_old: int = 30,
    title_only: bool = True,
    http_get: Callable[..., Any] | None = None,
) -> list[dict]:
    """Fetch up to `pages` pages of postings. Stops early when a page comes back short."""
    s = get_settings()
    if not (s.adzuna_app_id and s.adzuna_app_key):
        raise AdzunaError("ADZUNA_APP_ID / ADZUNA_APP_KEY are not set.", fatal=True)
    http_get = http_get or requests.get
    out: list[dict] = []
    for page in range(1, max(1, pages) + 1):
        params: dict[str, Any] = {
            "app_id": s.adzuna_app_id,
            "app_key": s.adzuna_app_key,
            "results_per_page": RESULTS_PER_PAGE,
            "max_days_old": max_days_old,
            "sort_by": "date",
            "content-type": "application/json",
        }
        if title_only:
            params["title_only"] = what
        else:
            params["what"] = what
        if where:
            params["where"] = where
        data = _get_with_retries(BASE_URL.format(country=country, page=page), params, http_get)
        results = data.get("results") or []
        out.extend(normalise(r, what) for r in results if isinstance(r, dict))
        if len(results) < RESULTS_PER_PAGE:
            break
    return out
