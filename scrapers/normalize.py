"""Data cleaning, Indian unit normalization, sector taxonomy, quarter parsing & URL safety."""

from __future__ import annotations

import calendar
import math
import re
from datetime import date
from typing import Any
from urllib.parse import urlparse

from config import (
    ASSET_LIGHT_KEYWORDS,
    CAPITAL_INTENSIVE_KEYWORDS,
    CYCLICAL_KEYWORDS,
    FEE_BASED_FIN_KEYWORDS,
    LENDER_BFSI_KEYWORDS,
)

_MISSING_TOKENS = {"", "-", "--", "—", "–", "n/a", "na", "nan", "none", "null", "inf", "-inf"}

_MONTH_MAP = {
    "jan": 1, "feb": 2, "mar": 3, "apr": 4, "may": 5, "jun": 6,
    "jul": 7, "aug": 8, "sep": 9, "sept": 9, "oct": 10, "nov": 11, "dec": 12,
}

_POSITIVE_LEXICON: tuple[str, ...] = (
    "order win", "wins order", "bagged order", "contract win", "record profit",
    "profit rises", "profit jumps", "profit surges", "beats estimate", "strong growth",
    "margin expansion", "dividend", "buyback", "bonus issue", "expansion", "commission",
    "upgrade", "outperform", "approval", "usfda approval", "partnership", "acquisition",
    "capacity addition", "debt reduction", "all-time high", "robust demand",
)

_NEGATIVE_LEXICON: tuple[str, ...] = (
    "penalty", "fine imposed", "sebi notice", "tax demand", "gst demand",
    "profit falls", "profit drops", "profit plunges", "net loss", "misses estimate",
    "downgrade", "underperform", "resignation", "auditor exits", "pledge", "default",
    "warning letter", "form 483", "recall", "plant shutdown", "fire incident",
    "litigation", "fraud", "probe", "raid", "margin pressure", "slowdown", "cut guidance",
)


def is_valid_number(value: Any) -> bool:
    if isinstance(value, bool) or value is None:
        return False
    try:
        num = float(value)
    except (TypeError, ValueError):
        return False
    return math.isfinite(num)


def coalesce_float(value: float | int | None, default: float) -> float:
    """Return float(value) when finite (PRESERVING 0.0!), else default."""
    return float(value) if is_valid_number(value) else default


def clean_float(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        f = float(value)
        return f if math.isfinite(f) else None

    text = str(value).strip()
    if not text or text.lower() in _MISSING_TOKENS:
        return None

    negative = False
    if text.startswith("(") and text.endswith(")"):
        negative = True
        text = text[1:-1].strip()

    text = text.replace("\u2212", "-").replace("\u2013", "-").replace("−", "-")
    text = re.sub(r"[₹$,%\s]", "", text)
    text = re.sub(r"(?i)^(rs\.?|inr)", "", text)
    text = re.sub(r"(?i)(cr\.?|crores?|x)$", "", text)

    if not text or text.lower() in _MISSING_TOKENS:
        return None

    match = re.search(r"-?\d+(?:\.\d+)?", text)
    if not match:
        return None
    try:
        result = float(match.group(0))
    except ValueError:
        return None
    if not math.isfinite(result):
        return None
    return -abs(result) if negative else result


def clean_percent(value: Any) -> float | None:
    return clean_float(value)


def clean_crores(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        f = float(value)
        return f if math.isfinite(f) else None

    raw = str(value).strip()
    if not raw or raw.lower() in _MISSING_TOKENS:
        return None

    lower = raw.lower()
    num = clean_float(raw)
    if num is None:
        return None

    if "lakh cr" in lower:
        return num * 100_000.0
    if "lakh" in lower or "lac" in lower:
        return num / 100.0
    if "thousand" in lower:
        return num / 10_000.0
    if re.search(r"\b(bn|billion)\b", lower):
        return num * 100.0
    if re.search(r"\b(mn|million)\b", lower):
        return num * 0.1
    return num


def rupees_to_crores(rupees: float | None) -> float | None:
    if not is_valid_number(rupees):
        return None
    return float(rupees) / 1e7


def safe_div(numerator: float | None, denominator: float | None) -> float | None:
    if not is_valid_number(numerator) or not is_valid_number(denominator):
        return None
    denom = float(denominator)
    if abs(denom) < 1e-12:
        return None
    val = float(numerator) / denom
    return val if math.isfinite(val) else None


def compute_cagr(start_val: float | None, end_val: float | None, years: int) -> float | None:
    if years <= 0 or not is_valid_number(start_val) or not is_valid_number(end_val):
        return None
    s_val, e_val = float(start_val), float(end_val)
    if s_val <= 0 or e_val <= 0:
        return None
    return ((e_val / s_val) ** (1.0 / years) - 1.0) * 100.0


def normalize_ticker(symbol: str) -> str:
    s = str(symbol).strip().upper()
    for suffix in (".NS", ".BO", ".BSE", ".NSE"):
        if s.endswith(suffix):
            s = s[: -len(suffix)]
    return s


def parse_quarter_label_to_date(label: str | None) -> str | None:
    """Convert quarter column headers like 'Sep 2026' or 'Mar-2026' to quarter-end ISO date."""
    if not label:
        return None
    m = re.search(r"(jan|feb|mar|apr|may|jun|jul|aug|sept?|oct|nov|dec)[a-z]*[\s\-']+(\d{2,4})", str(label), re.I)
    if not m:
        return None
    mon = _MONTH_MAP.get(m.group(1).lower()[:4], _MONTH_MAP.get(m.group(1).lower()[:3]))
    yr = int(m.group(2))
    if yr < 100:
        yr += 2000
    if not mon or not (2000 <= yr <= 2100):
        return None
    last_day = calendar.monthrange(yr, mon)[1]
    return date(yr, mon, last_day).isoformat()


def _has_keyword_boundary(blob: str, keywords: tuple[str, ...]) -> bool:
    """Match whole word/phrase keywords using word boundaries (prevents 'rta' in 'entertainment')."""
    if not blob:
        return False
    for kw in keywords:
        pat = rf"(?<![a-z0-9]){re.escape(kw.lower())}(?![a-z0-9])"
        if re.search(pat, blob):
            return True
    return False


def classify_financial_type(
    sector: str | None,
    industry: str | None,
    name: str | None = None,
) -> str:
    """Distinguish leveraged lenders from fee-based financials (exchanges/AMCs/brokers).

    Uses word-boundary matching so substrings like 'rta' in 'entertainment' never misclassify.
    Returns: 'LENDER_BFSI' | 'FEE_BASED_FIN' | 'NON_FIN'.
    """
    blob = " ".join(part.lower() for part in (sector, industry, name) if part)
    if _has_keyword_boundary(blob, FEE_BASED_FIN_KEYWORDS):
        return "FEE_BASED_FIN"
    if _has_keyword_boundary(blob, LENDER_BFSI_KEYWORDS):
        return "LENDER_BFSI"
    return "NON_FIN"


def is_capital_intensive_sector(sector: str | None, industry: str | None) -> bool:
    blob = " ".join(part.lower() for part in (sector, industry) if part)
    return _has_keyword_boundary(blob, CAPITAL_INTENSIVE_KEYWORDS)


def is_asset_light_sector(sector: str | None, industry: str | None) -> bool:
    blob = " ".join(part.lower() for part in (sector, industry) if part)
    return _has_keyword_boundary(blob, ASSET_LIGHT_KEYWORDS)


def is_cyclical_sector(sector: str | None, industry: str | None) -> bool:
    blob = " ".join(part.lower() for part in (sector, industry) if part)
    return _has_keyword_boundary(blob, CYCLICAL_KEYWORDS)


def classify_market_cap(
    market_cap_cr: float | None,
    amfi_rank: int | None = None,
    large_min_cr: float = 50_000.0,
    mid_min_cr: float = 15_000.0,
) -> str:
    if amfi_rank is not None and amfi_rank > 0:
        if amfi_rank <= 100:
            return "Large Cap"
        if amfi_rank <= 250:
            return "Mid Cap"
        return "Small Cap"
    if not is_valid_number(market_cap_cr):
        return "Unclassified"
    mcap = float(market_cap_cr)
    if mcap >= large_min_cr:
        return "Large Cap"
    if mcap >= mid_min_cr:
        return "Mid Cap"
    return "Small Cap"


def sanitize_http_url(url: str | None) -> str:
    """Allow only safe http/https URLs in HTML links (blocks `javascript:` / `data:` XSS)."""
    if not url:
        return ""
    raw = str(url).strip()
    parsed = urlparse(raw)
    if parsed.scheme.lower() in ("http", "https") and parsed.netloc:
        return raw
    return ""


def vendor_family(source: str | None) -> str:
    """Normalize a source label into its underlying vendor family to detect circular checks."""
    s = (source or "").strip().lower()
    if "yfinance" in s or "yahoo" in s:
        return "yahoo"
    if "screener" in s:
        return "screener"
    if "nse" in s or "bhavcopy" in s:
        return "nse"
    if "bse" in s:
        return "bse"
    if "tradingview" in s:
        return "tradingview"
    if "tickertape" in s:
        return "tickertape"
    if "demo_synthetic_backup" in s:
        return "demo_backup"
    if "demo" in s:
        return "demo_primary"
    return s or "unknown"


def tag_sentiment(headline: str) -> tuple[str, float]:
    text = (headline or "").lower()
    pos_hits = sum(1 for phrase in _POSITIVE_LEXICON if phrase in text)
    neg_hits = sum(1 for phrase in _NEGATIVE_LEXICON if phrase in text)
    raw = pos_hits - neg_hits
    if raw > 0:
        return "Positive", min(1.0, round(0.35 + 0.2 * pos_hits, 2))
    if raw < 0:
        return "Negative", max(-1.0, round(-0.35 - 0.2 * neg_hits, 2))
    return "Neutral", 0.0
