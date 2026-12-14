"""Runtime settings, read from environment variables (.env is loaded by the entry points).

Settings are read through get_settings() at call time rather than at import time,
so tests and the web UI can change them without reloading modules.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

# Adzuna serves one site per country. Each site reports pay in its local currency.
ADZUNA_COUNTRIES: dict[str, str] = {
    "gb": "GBP", "us": "USD", "at": "EUR", "au": "AUD", "be": "EUR", "br": "BRL",
    "ca": "CAD", "ch": "CHF", "de": "EUR", "es": "EUR", "fr": "EUR", "in": "INR",
    "it": "EUR", "mx": "MXN", "nl": "EUR", "nz": "NZD", "pl": "PLN", "sg": "SGD",
    "za": "ZAR",
}


def _int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, default))
    except ValueError:
        return default


@dataclass(frozen=True)
class Settings:
    adzuna_app_id: str
    adzuna_app_key: str
    llm_model: str
    fallback_model: str | None
    min_postings: int          # below this we broaden the search
    max_broaden: int           # spec: at most 2 retries
    batch_size: int            # postings per LLM skill-extraction batch
    max_clarify_rounds: int    # stop asking after this many rounds and assume instead
    max_tool_rounds: int       # tool-calling turns per fetch attempt (protects API quota)
    max_pages_per_call: int    # Adzuna pages (50 results each) one tool call may request
    http_timeout: float
    http_retries: int
    llm_timeout: float         # seconds per LLM call


def get_settings() -> Settings:
    return Settings(
        adzuna_app_id=os.getenv("ADZUNA_APP_ID", ""),
        adzuna_app_key=os.getenv("ADZUNA_APP_KEY", ""),
        llm_model=os.getenv("LLM_MODEL", "google_genai:gemini-3.5-flash"),
        fallback_model=os.getenv("FALLBACK_MODEL") or None,
        min_postings=_int("MIN_POSTINGS", 30),
        max_broaden=_int("MAX_BROADEN", 2),
        batch_size=_int("BATCH_SIZE", 50),
        max_clarify_rounds=_int("MAX_CLARIFY_ROUNDS", 2),
        max_tool_rounds=_int("MAX_TOOL_ROUNDS", 3),
        max_pages_per_call=_int("MAX_PAGES_PER_CALL", 4),
        http_timeout=float(os.getenv("HTTP_TIMEOUT", "15")),
        http_retries=_int("HTTP_RETRIES", 4),
        llm_timeout=float(os.getenv("LLM_TIMEOUT", "60")),
    )

# Used only when the LLM is unavailable, so intake can still map common locations.
_COUNTRY_WORDS: dict[str, str] = {
    "india": "in", "united states": "us", "usa": "us", "us": "us", "united kingdom": "gb", "uk": "gb",
    "england": "gb", "germany": "de", "france": "fr", "canada": "ca", "australia": "au",
    "singapore": "sg", "netherlands": "nl", "spain": "es", "italy": "it", "brazil": "br",
    "mexico": "mx", "poland": "pl", "new zealand": "nz", "south africa": "za", "austria": "at",
    "belgium": "be", "switzerland": "ch",
    "bangalore": "in", "bengaluru": "in", "mumbai": "in", "delhi": "in", "new delhi": "in",
    "hyderabad": "in", "pune": "in", "chennai": "in", "gurgaon": "in", "gurugram": "in", "noida": "in",
    "kolkata": "in", "goa": "in", "ahmedabad": "in",
    "new york": "us", "san francisco": "us", "seattle": "us", "austin": "us", "texas": "us",
    "california": "us", "chicago": "us", "boston": "us", "houston": "us", "dallas": "us",
    "london": "gb", "manchester": "gb", "edinburgh": "gb", "berlin": "de", "munich": "de",
    "paris": "fr", "toronto": "ca", "sydney": "au", "melbourne": "au", "amsterdam": "nl",
}


def guess_country(location: str) -> str | None:
    import re
    text = (location or "").lower()
    for word, code in sorted(_COUNTRY_WORDS.items(), key=lambda kv: -len(kv[0])):
        if re.search(rf"\b{re.escape(word)}\b", text):
            return code
    return None
