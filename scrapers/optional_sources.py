"""Opt-in enrichment adapters for Tickertape, Trendlyne, Moneycontrol, TradingView, Chartink, Investing.com.

These adapters are isolated from the core pipeline because their upstream platforms
use dynamic JS rendering, CSRF tokens, symbol-ID mappings, or strict Cloudflare WAFs.
Every adapter fails gracefully to `{}` / `[]` so one blocked platform never halts ETL.
"""

from __future__ import annotations

import json
import logging
import re
from typing import Any

from bs4 import BeautifulSoup

from .http_client import PoliteHttpClient
from .normalize import clean_float, sanitize_http_url, tag_sentiment

logger = logging.getLogger(__name__)


class TickertapeAdapter:
    """Fetches Tickertape valuation scorecard JSON and `__NEXT_DATA__` SSR payload."""

    SCORECARD_URL = "https://analyze.api.tickertape.in/stocks/scorecard/{tt_code}"
    STOCK_URL = "https://www.tickertape.in/stocks/{slug}"

    def __init__(self, http: PoliteHttpClient) -> None:
        self.http = http

    def fetch_scorecard(self, tt_code: str) -> dict[str, Any]:
        """Pull Tickertape's free scorecard tags (Valuation, Profitability, Entry Point, Red Flags)."""
        if not tt_code:
            return {}
        data = self.http.get_json(
            self.SCORECARD_URL.format(tt_code=tt_code.strip().upper()),
            headers={"Accept": "application/json", "Origin": "https://www.tickertape.in"},
            delay_range=self.http.cfg.optional_adapter_delay,
            ttl_hours=12.0,
        )
        if not isinstance(data, dict) or not data.get("data"):
            return {}
        summary: dict[str, Any] = {}
        for item in data["data"]:
            name = str(item.get("name", "")).strip().lower()
            if name:
                summary[name] = {
                    "tag": item.get("tag"),
                    "description": item.get("description"),
                }
        return summary

    def fetch_next_data(self, slug: str) -> dict[str, Any]:
        """Parse Next.js `<script id='__NEXT_DATA__'>` from a Tickertape stock page."""
        if not slug:
            return {}
        html = self.http.get_text(
            self.STOCK_URL.format(slug=slug.strip("/")),
            delay_range=self.http.cfg.optional_adapter_delay,
            ttl_hours=24.0,
        )
        if not html:
            return {}
        soup = BeautifulSoup(html, "lxml")
        script = soup.find("script", id="__NEXT_DATA__")
        if not script or not script.string:
            return {}
        try:
            return json.loads(script.string)
        except json.JSONDecodeError:
            return {}


class TrendlyneAdapter:
    """Fetches Trendlyne promoter pledging & DVM scores while honouring robots.txt rules.

    Note: Per Trendlyne robots.txt, `/equity/technical-analysis-*` routes are never called.
    """

    EQUITY_URL = "https://trendlyne.com/equity/{tl_id}/{symbol}/"

    def __init__(self, http: PoliteHttpClient) -> None:
        self.http = http

    def fetch_governance_snapshot(self, symbol: str, tl_id: str | None) -> dict[str, float | None]:
        """Extract promoter pledge % and DVM (Durability/Valuation/Momentum) scores if ID known."""
        if not tl_id:
            return {}
        url = self.EQUITY_URL.format(tl_id=str(tl_id).strip(), symbol=symbol.upper())
        html = self.http.get_text(
            url,
            delay_range=self.http.cfg.optional_adapter_delay,
            ttl_hours=24.0,
        )
        if not html:
            return {}
        soup = BeautifulSoup(html, "lxml")
        text = soup.get_text(" ", strip=True)
        out: dict[str, float | None] = {}
        pledge_m = re.search(r"Promoter\s+Pledge[^\d]{0,20}(\d+(?:\.\d+)?)\s*%", text, re.I)
        if pledge_m:
            out["promoter_pledge_pct"] = clean_float(pledge_m.group(1))
        for key in ("Durability", "Valuation", "Momentum"):
            m = re.search(rf"{key}\s+Score[^\d]{{0,15}}(\d+(?:\.\d+)?)", text, re.I)
            if m:
                out[f"trendlyne_{key.lower()}"] = clean_float(m.group(1))
        return out


class MoneycontrolAdapter:
    """Lightweight news headline extractor for Moneycontrol with optional Playwright hook."""

    SEARCH_URL = "https://www.moneycontrol.com/stocks/cptmarket/compsearchnew.php"

    def __init__(self, http: PoliteHttpClient) -> None:
        self.http = http

    def fetch_news_headlines(self, symbol: str, limit: int = 4) -> list[dict[str, Any]]:
        """Attempt to fetch recent headlines for a symbol; degrades cleanly if layout shifts."""
        html = self.http.get_text(
            self.SEARCH_URL,
            params={"search_str": symbol.upper(), "topsearch_type": 1},
            delay_range=self.http.cfg.optional_adapter_delay,
            ttl_hours=6.0,
        )
        if not html:
            return []
        soup = BeautifulSoup(html, "lxml")
        items: list[dict[str, Any]] = []
        seen: set[str] = set()
        for a in soup.select("a[href*='/news/business/']"):
            title = a.get_text(" ", strip=True)
            if len(title) < 20 or title in seen:
                continue
            seen.add(title)
            label, score = tag_sentiment(title)
            items.append(
                {
                    "headline": title[:240],
                    "url": sanitize_http_url(str(a.get("href") or "")),
                    "source": "moneycontrol.com",
                    "sentiment_tag": label,
                    "sentiment_score": score,
                }
            )
            if len(items) >= limit:
                break
        return items


class TradingViewAdapter:
    """Single-request batch scanner client (`scanner.tradingview.com/india/scan`).

    Used strictly as an optional indicator cross-check benchmark — raw OHLCV and primary
    indicators are always calculated locally in `analyzer.py`.
    """

    SCAN_URL = "https://scanner.tradingview.com/india/scan"

    def __init__(self, http: PoliteHttpClient) -> None:
        self.http = http

    def fetch_benchmark_ratings(self, symbols: list[str]) -> dict[str, dict[str, float | None]]:
        """Fetch TradingView Recommend.All, RSI, and MACD in one batch POST call."""
        if not symbols:
            return {}
        payload = {
            "symbols": {"tickers": [f"NSE:{s.upper()}" for s in symbols], "query": {"types": []}},
            "columns": ["close", "RSI", "MACD.macd", "MACD.signal", "Recommend.All"],
        }
        try:
            resp = self.http.session.post(
                self.SCAN_URL,
                json=payload,
                headers={"Content-Type": "application/json", "Origin": "https://www.tradingview.com"},
                timeout=self.http.cfg.timeout_seconds,
            )
            if resp.status_code != 200:
                logger.warning("TradingView scanner returned HTTP %s", resp.status_code)
                return {}
            data = resp.json().get("data", [])
            out: dict[str, dict[str, float | None]] = {}
            for row in data:
                sym = str(row.get("s", "")).replace("NSE:", "")
                vals = row.get("d", [])
                if sym and len(vals) >= 5:
                    out[sym] = {
                        "tv_close": clean_float(vals[0]),
                        "tv_rsi": clean_float(vals[1]),
                        "tv_macd": clean_float(vals[2]),
                        "tv_macd_signal": clean_float(vals[3]),
                        "tv_recommend_all": clean_float(vals[4]),
                    }
            return out
        except Exception as exc:
            logger.warning("TradingView batch benchmark skipped: %s", exc)
            return {}


class ChartinkAdapter:
    """CSRF-authenticated AJAX POST client for public Chartink screener clauses."""

    HOME_URL = "https://chartink.com/screener"
    PROCESS_URL = "https://chartink.com/screener/process"

    DEFAULT_BREAKOUT_CLAUSE = (
        "( {cash} ( latest close > latest sma( close, 50 ) and "
        "latest volume > latest sma( volume, 20 ) * 1.5 and latest rsi( 14 ) > 55 ) )"
    )

    def __init__(self, http: PoliteHttpClient) -> None:
        self.http = http

    def run_scan(self, scan_clause: str | None = None) -> list[str]:
        """Return list of NSE tickers matching a Chartink scan clause."""
        html = self.http.get_text(
            self.HOME_URL,
            delay_range=self.http.cfg.optional_adapter_delay,
            use_cache=False,
        )
        if not html:
            return []
        soup = BeautifulSoup(html, "lxml")
        meta = soup.select_one("meta[name='csrf-token']")
        if not meta or not meta.get("content"):
            logger.warning("Chartink CSRF token not found; skipping live scan.")
            return []

        headers = {
            "x-csrf-token": str(meta["content"]),
            "x-requested-with": "XMLHttpRequest",
            "Referer": self.HOME_URL,
            "Content-Type": "application/x-www-form-urlencoded; charset=UTF-8",
        }
        try:
            resp = self.http.session.post(
                self.PROCESS_URL,
                headers=headers,
                data={"scan_clause": scan_clause or self.DEFAULT_BREAKOUT_CLAUSE},
                timeout=self.http.cfg.timeout_seconds,
            )
            if resp.status_code != 200:
                logger.warning("Chartink scan returned HTTP %s", resp.status_code)
                return []
            rows = resp.json().get("data", [])
            return [str(r.get("nsecode", "")).strip().upper() for r in rows if r.get("nsecode")]
        except Exception as exc:
            logger.warning("Chartink scan skipped: %s", exc)
            return []


class InvestingComAdapter:
    """Optional Playwright hook for Investing.com macro pages (Cloudflare-protected).

    By default, the pipeline pulls Nifty 50 (`^NSEI`) and India VIX (`^INDIAVIX`) from
    Yahoo Finance and official NSE archives to avoid Investing.com's strict Cloudflare blocks.
    """

    def fetch_with_playwright(self, url: str) -> str | None:
        """Render a JS/Cloudflare page only when Playwright is explicitly installed & invoked."""
        try:
            from playwright.sync_api import sync_playwright  # type: ignore
        except ImportError:
            logger.info(
                "Playwright not installed; skipping Investing.com render (using yfinance fallback)."
            )
            return None

        try:
            with sync_playwright() as p:
                browser = p.chromium.launch(headless=True)
                page = browser.new_page()
                page.goto(url, wait_until="domcontentloaded", timeout=30_000)
                content = page.content()
                browser.close()
                return content
        except Exception as exc:
            logger.warning("Playwright Investing.com fetch skipped: %s", exc)
            return None
