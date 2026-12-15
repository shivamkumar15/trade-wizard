"""Yahoo Finance (`yfinance`) client for split/dividend-adjusted OHLCV, intraday bars & benchmarks."""

from __future__ import annotations

import logging
import random
import time
from typing import Any

import pandas as pd

from config import ScrapingConfig
from .normalize import clean_float, rupees_to_crores, sanitize_http_url

logger = logging.getLogger(__name__)

try:
    import yfinance as yf  # type: ignore

    HAS_YFINANCE = True
except ImportError:
    yf = None
    HAS_YFINANCE = False


class YFinanceClient:
    """Batch-downloads adjusted `.NS`/`.BO` daily OHLCV, intraday candles, and secondary ratios."""

    def __init__(self, cfg: ScrapingConfig) -> None:
        self.cfg = cfg

    @property
    def available(self) -> bool:
        return HAS_YFINANCE

    def fetch_daily_ohlcv_batch(
        self,
        tickers: list[str],
        period: str | None = None,
        start_date: str | None = None,
    ) -> dict[str, pd.DataFrame]:
        """Fetch adjusted daily OHLCV for NSE tickers (`.NS`, fallback `.BO`)."""
        if not HAS_YFINANCE:
            logger.warning("yfinance is not installed; skipping Yahoo Finance daily fetch.")
            return {}

        hist_period = period or self.cfg.ohlcv_history_period
        results: dict[str, pd.DataFrame] = {}
        chunk_size = self.cfg.yfinance_chunk_size

        for start in range(0, len(tickers), chunk_size):
            chunk = tickers[start : start + chunk_size]
            yf_symbols = [f"{t}.NS" for t in chunk]
            try:
                dl_kwargs = {"start": start_date} if start_date else {"period": hist_period}
                raw = yf.download(
                    tickers=yf_symbols,
                    interval="1d",
                    **dl_kwargs,
                    auto_adjust=True,
                    progress=False,
                    group_by="ticker",
                    threads=False,
                )
            except Exception as exc:
                logger.warning("yfinance batch download failed for chunk %s: %s", chunk[:3], exc)
                raw = pd.DataFrame()

            for ticker in chunk:
                sym = f"{ticker}.NS"
                sub = self._extract_symbol_frame(raw, sym, len(chunk) == 1)
                if sub is None or sub.empty:
                    sub = self._fetch_single_fallback(ticker, hist_period)
                if sub is not None and not sub.empty:
                    results[ticker] = sub

            if start + chunk_size < len(tickers):
                time.sleep(random.uniform(*self.cfg.yfinance_chunk_delay))

        return results

    def fetch_index_daily(self, index_ticker: str = "^NSEI", period: str = "18mo") -> pd.DataFrame:
        """Fetch benchmark index (e.g., Nifty 50 `^NSEI` or India VIX `^INDIAVIX`)."""
        if not HAS_YFINANCE:
            return pd.DataFrame()
        try:
            df = yf.download(
                tickers=index_ticker,
                period=period,
                interval="1d",
                auto_adjust=True,
                progress=False,
            )
            return self._normalize_ohlcv_df(df)
        except Exception as exc:
            logger.warning("Failed fetching benchmark %s: %s", index_ticker, exc)
            return pd.DataFrame()

    def fetch_intraday_candles(
        self,
        ticker: str,
        interval: str = "15m",
        period: str = "5d",
    ) -> pd.DataFrame:
        """Fetch intraday candles (`15m`, `1h`) for Phase 3.5 live multi-timeframe chart review."""
        if not HAS_YFINANCE:
            return pd.DataFrame()
        for suffix in (".NS", ".BO"):
            try:
                df = yf.download(
                    tickers=f"{ticker}{suffix}",
                    period=period,
                    interval=interval,
                    auto_adjust=True,
                    progress=False,
                )
                norm = self._normalize_ohlcv_df(df, keep_timestamp=True)
                if not norm.empty:
                    return norm
            except Exception as exc:
                logger.debug("Intraday %s fetch failed for %s%s: %s", interval, ticker, suffix, exc)
        return pd.DataFrame()

    def fetch_secondary_snapshot(self, ticker: str) -> dict[str, Any]:
        """Fetch lightweight secondary metrics from `yf.Ticker.info` for Gate A verification."""
        if not HAS_YFINANCE:
            return {}
        try:
            t_obj = yf.Ticker(f"{ticker}.NS")
            info = t_obj.info or {}
            currency = str(info.get("currency") or "INR").upper()
            cmp_val = clean_float(info.get("currentPrice") or info.get("regularMarketPrice")) if currency == "INR" else None
            # Guard against dual-listed ADR feeds (e.g., INFY, HDFCBANK, ICICIBANK) returning USD marketCap
            fin_curr = str(info.get("financialCurrency") or currency).upper()
            raw_mcap = clean_float(info.get("marketCap"))
            mcap_cr = rupees_to_crores(raw_mcap) if (currency == "INR" and fin_curr == "INR") else None
            pe_val = clean_float(info.get("trailingPE"))
            roe_raw = clean_float(info.get("returnOnEquity"))
            roe_pct = roe_raw * 100.0 if (roe_raw is not None and abs(roe_raw) < 3.0) else roe_raw
            de_raw = clean_float(info.get("debtToEquity"))
            # yfinance reports debtToEquity as percentage (e.g., 45.0 for 0.45x)
            de_ratio = de_raw / 100.0 if (de_raw is not None and de_raw > 5.0) else de_raw

            news_items: list[dict[str, str]] = []
            for n in (getattr(t_obj, "news", None) or [])[:4]:
                content = n.get("content", n) if isinstance(n, dict) else {}
                title = content.get("title") or ""
                if title:
                    news_items.append(
                        {
                            "headline": str(title)[:240],
                            "url": sanitize_http_url(str(content.get("canonicalUrl", {}).get("url", "") or n.get("link", ""))),
                            "source": "yfinance",
                        }
                    )

            return {
                "secondary_cmp": cmp_val,
                "secondary_mcap_cr": round(mcap_cr, 2) if mcap_cr is not None else None,
                "secondary_pe": pe_val,
                "secondary_roe": round(roe_pct, 2) if roe_pct is not None else None,
                "secondary_debt_to_equity": round(de_ratio, 2) if de_ratio is not None else None,
                "secondary_source": "yfinance",
                "sector_fallback": info.get("sector"),
                "industry_fallback": info.get("industry"),
                "news": news_items,
            }
        except Exception as exc:
            logger.debug("Secondary yfinance snapshot failed for %s: %s", ticker, exc)
            return {}

    def _fetch_single_fallback(self, ticker: str, period: str) -> pd.DataFrame | None:
        for suffix in (".NS", ".BO"):
            try:
                df = yf.download(
                    tickers=f"{ticker}{suffix}",
                    period=period,
                    interval="1d",
                    auto_adjust=True,
                    progress=False,
                )
                norm = self._normalize_ohlcv_df(df)
                if not norm.empty:
                    return norm
            except Exception:
                continue
        return None

    def _extract_symbol_frame(
        self,
        raw: pd.DataFrame,
        sym: str,
        is_single: bool,
    ) -> pd.DataFrame | None:
        if raw is None or raw.empty:
            return None
        try:
            if isinstance(raw.columns, pd.MultiIndex):
                if sym in raw.columns.get_level_values(0):
                    sub = raw[sym].copy()
                elif sym in raw.columns.get_level_values(1):
                    sub = raw.xs(sym, axis=1, level=1).copy()
                elif is_single:
                    sub = raw.droplevel(0, axis=1).copy()
                else:
                    return None
            else:
                sub = raw.copy()
            return self._normalize_ohlcv_df(sub)
        except Exception:
            return None

    @staticmethod
    def _normalize_ohlcv_df(df: pd.DataFrame, keep_timestamp: bool = False) -> pd.DataFrame:
        if df is None or df.empty:
            return pd.DataFrame()
        work = df.copy()
        if isinstance(work.columns, pd.MultiIndex):
            work.columns = work.columns.get_level_values(0)
        work.columns = [str(c).strip().lower() for c in work.columns]
        req = ["open", "high", "low", "close", "volume"]
        if not all(c in work.columns for c in req):
            return pd.DataFrame()
        work = work.dropna(subset=["open", "high", "low", "close"]).copy()
        if work.empty:
            return pd.DataFrame()
        idx = pd.to_datetime(work.index)
        if keep_timestamp:
            work["timestamp"] = idx
        else:
            work["date"] = idx.strftime("%Y-%m-%d")
        cols = (["timestamp"] if keep_timestamp else ["date"]) + req
        work = work[cols].reset_index(drop=True)
        for col in req:
            work[col] = pd.to_numeric(work[col], errors="coerce")
        work["volume"] = work["volume"].fillna(0.0)
        return work.dropna(subset=["open", "high", "low", "close"])
