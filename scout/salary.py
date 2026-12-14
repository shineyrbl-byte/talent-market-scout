"""Salary normalisation: put every disclosed salary into one currency and one period.

Adzuna gives salary_min / salary_max in the country's currency and usually as an
annual figure, but employers sometimes post hourly or monthly rates, and Adzuna also
fills in *predicted* salaries for ads that do not state one. Rules:

1. Predicted salaries are excluded: they are Adzuna's model, not market evidence.
2. Point value = midpoint of min and max (or whichever one exists).
3. Period is detected from wording in the snippet first ("per hour", "/month",
   "LPA"...), then from magnitude using per-currency thresholds.
4. Everything is converted to annual (hourly x 2080, daily x 260, monthly x 12),
   implausible values are dropped, and the result can be shown in any period.
"""

from __future__ import annotations

import re
import statistics
from typing import Iterable

HOURS_PER_YEAR = 2080
DAYS_PER_YEAR = 260

# Below `hourly` -> treated as hourly, below `daily` -> daily, below `monthly` -> monthly.
# Plausible annual range (lo, hi) drops typos such as "1" or "999999999".
THRESHOLDS: dict[str, dict[str, float]] = {
    "USD": {"hourly": 200, "daily": 1500, "monthly": 15000, "lo": 15000, "hi": 1_000_000},
    "GBP": {"hourly": 150, "daily": 1200, "monthly": 12000, "lo": 10000, "hi": 800_000},
    "EUR": {"hourly": 150, "daily": 1200, "monthly": 12000, "lo": 10000, "hi": 800_000},
    "CAD": {"hourly": 200, "daily": 1500, "monthly": 15000, "lo": 15000, "hi": 1_000_000},
    "AUD": {"hourly": 200, "daily": 1500, "monthly": 15000, "lo": 20000, "hi": 1_000_000},
    "NZD": {"hourly": 200, "daily": 1500, "monthly": 15000, "lo": 20000, "hi": 1_000_000},
    "SGD": {"hourly": 200, "daily": 1500, "monthly": 20000, "lo": 15000, "hi": 1_000_000},
    "CHF": {"hourly": 200, "daily": 1500, "monthly": 20000, "lo": 30000, "hi": 1_000_000},
    "INR": {"hourly": 2000, "daily": 0, "monthly": 100000, "lo": 100000, "hi": 20_000_000},
    "ZAR": {"hourly": 1000, "daily": 0, "monthly": 100000, "lo": 50000, "hi": 10_000_000},
    "PLN": {"hourly": 300, "daily": 0, "monthly": 40000, "lo": 20000, "hi": 2_000_000},
    "BRL": {"hourly": 300, "daily": 0, "monthly": 40000, "lo": 15000, "hi": 3_000_000},
    "MXN": {"hourly": 1000, "daily": 0, "monthly": 150000, "lo": 50000, "hi": 10_000_000},
}

_TEXT_CUES = [
    ("hourly", re.compile(r"(per|an|/)\s?(hour|hr)\b|hourly", re.I)),
    ("daily", re.compile(r"(per|a|/)\s?day\b|daily rate", re.I)),
    # Note: no bare "p.m." / "p.a." cues: they collide with times ("5 p.m."), "PM" and "PA" job titles.
    ("monthly", re.compile(r"(per|a|/)\s?(month|mo)\b|monthly", re.I)),
    ("annual", re.compile(r"(per|a|/)\s?(year|annum|yr)\b|annual|\bLPA\b|\bCTC\b", re.I)),
]
_TO_ANNUAL = {"hourly": HOURS_PER_YEAR, "daily": DAYS_PER_YEAR, "monthly": 12, "annual": 1}


def _plausible(annual: float, currency: str) -> bool:
    t = THRESHOLDS.get(currency)
    return not t or t["lo"] <= annual <= t["hi"]


def detect_period(value: float, currency: str, text: str = "") -> str:
    """Wording in the ad wins, unless it would give an implausible annual figure
    (the snippet may mention "monthly" about something other than pay)."""
    t = THRESHOLDS.get(currency)
    for period, rx in _TEXT_CUES:
        if rx.search(text or ""):
            # a "per month" figure far above any monthly salary is really annual
            too_big = t and period != "annual" and value >= 3 * t["monthly"]
            if _plausible(value * _TO_ANNUAL[period], currency) and not too_big:
                return period
            break
    return _period_by_magnitude(value, currency)


def _period_by_magnitude(value: float, currency: str) -> str:
    t = THRESHOLDS.get(currency)
    if not t:
        return "annual"
    if value < t["hourly"]:
        return "hourly"
    if t["daily"] and value < t["daily"]:
        return "daily"
    if value < t["monthly"]:
        return "monthly"
    return "annual"


def annualise(posting: dict, currency: str) -> tuple[float | None, str | None, str]:
    """Return (annual value or None, detected period, reason)."""
    if posting.get("salary_is_predicted"):
        return None, None, "predicted"
    lo, hi = posting.get("salary_min"), posting.get("salary_max")
    if not lo and not hi:
        return None, None, "missing"
    point = (lo + hi) / 2 if lo and hi else (lo or hi)
    period = detect_period(point, currency, posting.get("description", ""))
    annual = point * _TO_ANNUAL[period]
    if not _plausible(annual, currency):
        return None, period, "implausible"
    return annual, period, "ok"


def from_annual(value: float, period: str) -> float:
    return value / _TO_ANNUAL.get(period, 1)


def percentile(sorted_vals: list[float], q: float) -> float:
    """Linear-interpolated percentile on pre-sorted data (q in 0..1)."""
    if not sorted_vals:
        raise ValueError("empty")
    k = (len(sorted_vals) - 1) * q
    f = int(k)
    c = min(f + 1, len(sorted_vals) - 1)
    return sorted_vals[f] + (sorted_vals[c] - sorted_vals[f]) * (k - f)


def summarise(postings: Iterable[dict], currency: str, period: str = "annual") -> dict:
    postings = list(postings)
    reasons: dict[str, int] = {"ok": 0, "missing": 0, "predicted": 0, "implausible": 0}
    periods: dict[str, int] = {}
    values: list[float] = []
    disclosed_ids: list[str] = []
    for p in postings:
        annual, detected, why = annualise(p, currency)
        reasons[why] += 1
        if detected and why == "ok":
            periods[detected] = periods.get(detected, 0) + 1
        if annual is not None:
            values.append(annual)
            disclosed_ids.append(p.get("id", ""))
    values.sort()
    n = len(postings)
    out = {
        "currency": currency,
        "period": period,
        "postings_total": n,
        "postings_with_pay": len(values),
        "disclosure_share": round(len(values) / n, 3) if n else 0.0,
        "excluded": {k: v for k, v in reasons.items() if k != "ok"},
        "detected_periods": periods,
        "median": None, "p25": None, "p75": None, "min": None, "max": None,
        "spread_ratio": None,
        "posting_ids": disclosed_ids,
    }
    if values:
        conv = [from_annual(v, period) for v in values]
        out.update(
            median=round(statistics.median(conv), 2),
            p25=round(percentile(conv, 0.25), 2),
            p75=round(percentile(conv, 0.75), 2),
            min=round(conv[0], 2),
            max=round(conv[-1], 2),
        )
        if out["p25"]:
            out["spread_ratio"] = round(out["p75"] / out["p25"], 2)
    return out


def fmt_money(value: float | None, currency: str) -> str:
    """Human formatting; Indian lakh/crore notation for INR."""
    if value is None:
        return "n/a"
    if currency == "INR":
        if value >= 1e7:
            return f"₹{value / 1e7:.2f} Cr"
        if value >= 1e5:
            return f"₹{value / 1e5:.1f} L"
        return f"₹{value:,.0f}"
    symbol = {"USD": "$", "GBP": "£", "EUR": "€", "AUD": "A$", "CAD": "C$", "SGD": "S$",
              "NZD": "NZ$"}.get(currency, "")
    if symbol:
        return f"{symbol}{value:,.0f}"
    return f"{value:,.0f} {currency}"
