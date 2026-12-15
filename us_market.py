"""US Equities Quantitative Engine & India-Time (IST) Trading Timeline (Marc 5 — v3.1).

Enables Indian investors trading US equities (via LRS / international brokers) to analyze
liquid NYSE/NASDAQ leaders on the same platform with:
    * DST-aware US Market Timeline converted accurately into IST (India Standard Time)
    * Live `yfinance` OHLCV + key fundamentals (or offline deterministic fixtures in `--demo`)
    * Full Marc 5 v3.0 institutional scoring: Barra/Aladdin Z-scores, Grinold-Kahn alpha,
      Yang-Zhang volatility, Corwin-Schultz spread, Amihud illiquidity, OU half-life,
      and Pro-Desk Intraday indicators (ADX, Supertrend, CPR/Camarilla, TTM Squeeze, VWAP Z).
"""

from __future__ import annotations

import logging
import math
from datetime import datetime, timedelta
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from analyzer import (
    classify_valuation_status,
    compute_atr,
    compute_bollinger,
    compute_macd,
    compute_rsi,
    linear_scale,
    score_technicals_absolute,
)
from intraday_pro import compute_pro_intraday_suite
from quant_models import (
    amihud_illiquidity,
    corwin_schultz_spread,
    grinold_kahn_expected_alpha,
    order_flow_imbalance_proxy,
    ornstein_uhlenbeck_stats,
    sector_neutral_zscore,
    yang_zhang_volatility,
    zscore_to_cdf_score,
)
from scrapers.normalize import is_valid_number

logger = logging.getLogger(__name__)

NY_TZ = ZoneInfo("America/New_York")
IST_TZ = ZoneInfo("Asia/Kolkata")

DEFAULT_US_TICKERS: tuple[str, ...] = (
    "AAPL", "MSFT", "NVDA", "AMZN", "GOOGL",
    "META", "TSLA", "AVGO", "BRK-B", "JPM",
    "LLY", "V", "UNH", "NFLX", "AMD",
    "CRM", "COST", "XOM", "JNJ", "PLTR",
)


def get_us_trading_timeline_ist(now_utc_or_ist: datetime | None = None) -> dict[str, Any]:
    """Return DST-aware US market session status & exact IST trading schedule for Indian traders."""
    now_ist = (now_utc_or_ist.astimezone(IST_TZ) if now_utc_or_ist else datetime.now(IST_TZ))
    now_ny = now_ist.astimezone(NY_TZ)
    dst_active = bool(now_ny.dst() and now_ny.dst() != timedelta(0))
    tz_abbr = "EDT (US Daylight Saving)" if dst_active else "EST (US Standard Time)"

    # Build exact IST equivalents for today's NY trading windows
    base_ny = now_ny.replace(hour=0, minute=0, second=0, microsecond=0)

    def _fmt_ist(h: int, m: int) -> str:
        dt = base_ny.replace(hour=h, minute=m).astimezone(IST_TZ)
        next_day = " (+1d)" if dt.date() > now_ny.date() else ""
        return dt.strftime("%I:%M %p IST").lstrip("0") + next_day

    is_weekend = now_ny.weekday() >= 5
    ny_mins = now_ny.hour * 60 + now_ny.minute
    if is_weekend:
        status = "CLOSED_WEEKEND"
        status_label = "US Market Closed (Weekend)"
    elif 4 * 60 <= ny_mins < 9 * 60 + 30:
        status = "PRE_MARKET"
        status_label = "US Pre-Market Active"
    elif 9 * 60 + 30 <= ny_mins < 16 * 60:
        status = "REGULAR_OPEN"
        status_label = "US Regular Market LIVE"
    elif 16 * 60 <= ny_mins < 20 * 60:
        status = "AFTER_HOURS"
        status_label = "US After-Hours Active"
    else:
        status = "CLOSED"
        status_label = "US Market Closed (Overnight)"

    schedule = [
        {
            "session": "US Pre-Market",
            "ny_time": "4:00 AM – 9:30 AM",
            "ist_time": f"{_fmt_ist(4, 0)} – {_fmt_ist(9, 30)}",
            "note": "Lower liquidity; limit orders only. Overlaps with NSE final 1–2 hours.",
        },
        {
            "session": "US Regular Market (NYSE / NASDAQ)",
            "ny_time": "9:30 AM – 4:00 PM",
            "ist_time": f"{_fmt_ist(9, 30)} – {_fmt_ist(16, 0)}",
            "note": "Peak liquidity, tightest spreads, full intraday & swing execution window.",
        },
        {
            "session": "US After-Hours",
            "ny_time": "4:00 PM – 8:00 PM",
            "ist_time": f"{_fmt_ist(16, 0)} – {_fmt_ist(20, 0)}",
            "note": "Earnings reactions; wide spreads — avoid market orders.",
        },
    ]

    return {
        "now_ist": now_ist.strftime("%Y-%m-%d %I:%M %p IST"),
        "now_ny": now_ny.strftime("%Y-%m-%d %I:%M %p %Z"),
        "tz_regime": tz_abbr,
        "status": status,
        "status_label": status_label,
        "schedule": schedule,
        "india_investor_notes": [
            "LRS Limit: Resident Indians can remit up to USD 250,000/financial year under RBI LRS.",
            "Fractional Shares: Most US brokers allow fractional investing in high-priced leaders (e.g., NVDA, COST, LLY).",
            "Currency & Tax: Returns are exposed to USD/INR exchange-rate moves; zero Indian STT, but US dividends incur 25% withholding tax (DTAA).",
        ],
    }


def _build_demo_us_dataset() -> tuple[list[dict[str, Any]], float]:
    """Deterministic offline US fixtures (SAMPLE_US_*) for --demo verification."""
    rng = np.random.default_rng(2026)
    specs = [
        ("SAMPLE_US_NVDA", "Sample US Semi Leader", "Technology", 138.5, 42.0, 28.0, 68.0, 48.0, 0.4, 0.0014),
        ("SAMPLE_US_MSFT", "Sample US Cloud Corp", "Technology", 432.0, 34.0, 12.5, 36.0, 16.0, 0.3, 0.0009),
        ("SAMPLE_US_JPM", "Sample US Money-Center Bank", "Financial Services", 242.0, 13.5, 2.1, 17.5, 11.0, 1.2, 0.0008),
        ("SAMPLE_US_LLY", "Sample US BioPharma", "Healthcare", 815.0, 56.0, 38.0, 44.0, 32.0, 1.6, 0.0011),
        ("SAMPLE_US_XOM", "Sample US Energy Major", "Energy", 114.0, 14.2, 1.9, 15.2, 4.0, 0.2, 0.0002),
        ("SAMPLE_US_TSLA", "Sample US EV Robotics", "Consumer Cyclical", 310.0, 78.0, 13.0, 14.0, 8.0, 0.2, -0.0008),
    ]
    rows: list[dict[str, Any]] = []
    dates = pd.bdate_range(end="2026-12-15", periods=260)
    for sym, name, sec, px0, pe, pb, roe, rev_g, de, drift in specs:
        rets = rng.normal(drift, 0.016, size=len(dates))
        close = px0 * np.exp(np.cumsum(rets) - np.sum(rets))
        open_s = close * (1.0 + rng.normal(0.0, 0.004, size=len(dates)))
        high = np.maximum(open_s, close) * (1.0 + np.abs(rng.normal(0.008, 0.004, size=len(dates))))
        low = np.minimum(open_s, close) * (1.0 - np.abs(rng.normal(0.008, 0.004, size=len(dates))))
        vol = rng.integers(8_000_000, 45_000_000, size=len(dates)).astype(float)
        df = pd.DataFrame({"date": dates.strftime("%Y-%m-%d"), "open": open_s, "high": high, "low": low, "close": close, "volume": vol})
        rows.append(
            {
                "ticker": sym,
                "company_name": name,
                "sector": sec,
                "pe": pe,
                "pb": pb,
                "roe": roe,
                "rev_growth_pct": rev_g,
                "profit_margin_pct": 24.0,
                "debt_to_equity": de,
                "ohlcv": df,
            }
        )
    return rows, 84.50


class USMarketAnalyzer:
    """Runs Marc 5 v3.1 institutional scoring & pro-desk intraday analytics on US stocks."""

    def __init__(self, tickers: list[str] | None = None) -> None:
        self.tickers = [t.strip().upper() for t in (tickers or list(DEFAULT_US_TICKERS)) if t.strip()]

    def run(self, *, demo: bool = False) -> dict[str, Any]:
        timeline = get_us_trading_timeline_ist()
        if demo:
            raw_items, usdinr = _build_demo_us_dataset()
            spy_close = pd.Series(dtype=float)
            source_note = "OFFLINE DEMO FIXTURES (SAMPLE_US_*)"
        else:
            raw_items, usdinr, spy_close = self._fetch_live_us_data()
            source_note = "Live Yahoo Finance (NYSE / NASDAQ)"

        if not raw_items:
            return {
                "enabled": True,
                "source_note": source_note,
                "usdinr": usdinr,
                "timeline": timeline,
                "stocks": [],
                "intraday_picks": [],
                "swing_picks": [],
                "long_term_picks": [],
            }

        analyzed: list[dict[str, Any]] = []
        for item in raw_items:
            df = item["ohlcv"]
            if df is None or len(df) < 30:
                continue
            close = df["close"].astype(float)
            open_s = df["open"].astype(float)
            high = df["high"].astype(float)
            low = df["low"].astype(float)
            vol = df["volume"].astype(float)

            cmp_usd = round(float(close.iloc[-1]), 2)
            ema20 = close.ewm(span=20, adjust=False, min_periods=20).mean().iloc[-1]
            sma50 = close.rolling(50, min_periods=50).mean().iloc[-1] if len(close) >= 50 else np.nan
            sma200 = close.rolling(200, min_periods=200).mean().iloc[-1] if len(close) >= 200 else np.nan
            rsi = compute_rsi(close, 14).iloc[-1]
            ml, ms, mh = compute_macd(close)
            atr = compute_atr(high, low, close, 14).iloc[-1]
            atr_v = float(atr) if pd.notna(atr) else cmp_usd * 0.02
            atr_pct = round(atr_v / cmp_usd * 100.0, 2) if cmp_usd > 0 else 2.0
            bb_u, bb_m, bb_l = compute_bollinger(close, 20, 2.0)

            bb_status = "Inside Bands"
            if pd.notna(bb_u.iloc[-1]) and cmp_usd >= float(bb_u.iloc[-1]):
                bb_status = "Upper Breakout"
            elif pd.notna(bb_l.iloc[-1]) and cmp_usd <= float(bb_l.iloc[-1]):
                bb_status = "Lower Breakdown"

            avg_vol = float(vol.rolling(20, min_periods=20).mean().iloc[-1])
            vr = round(float(vol.iloc[-1]) / avg_vol, 2) if avg_vol > 0 else 1.0

            # Relative strength vs S&P 500 (SPY)
            rs_spy = None
            if not spy_close.empty and len(df) > 25:
                s_idx = df.set_index("date")["close"]
                joined = pd.concat([s_idx.rename("s"), spy_close.rename("b")], axis=1).dropna()
                if len(joined) > 20:
                    k = min(63, len(joined) - 1)
                    rs_spy = round(float((joined["s"].iloc[-1] / joined["s"].iloc[-1 - k]) / (joined["b"].iloc[-1] / joined["b"].iloc[-1 - k])), 3)

            yz_vol = yang_zhang_volatility(open_s, high, low, close, window=20)
            cs_bps = corwin_schultz_spread(high, low, window=20)
            amihud = amihud_illiquidity(close, vol, window=20)
            ofi = order_flow_imbalance_proxy(high, low, close, vol, window=10)
            ou = ornstein_uhlenbeck_stats(close, window=60)
            pro = compute_pro_intraday_suite(df)

            tech_dict = {
                "cmp": cmp_usd,
                "ema_20": float(ema20) if pd.notna(ema20) else None,
                "sma_50": float(sma50) if pd.notna(sma50) else None,
                "sma_200": float(sma200) if pd.notna(sma200) else None,
                "rsi_14": round(float(rsi), 1) if pd.notna(rsi) else None,
                "macd": float(ml.iloc[-1]) if pd.notna(ml.iloc[-1]) else None,
                "macd_signal": float(ms.iloc[-1]) if pd.notna(ms.iloc[-1]) else None,
                "macd_hist": float(mh.iloc[-1]) if pd.notna(mh.iloc[-1]) else None,
                "volume_ratio": vr,
                "delivery_pct": None,
                "relative_strength_vs_nifty": rs_spy,
                "bb_status": bb_status,
                "atr_pct": atr_pct,
                "yang_zhang_vol_pct": yz_vol,
                "corwin_schultz_bps": cs_bps,
                "amihud_illiq": amihud,
                "ofi_proxy": ofi,
            }
            t_abs = score_technicals_absolute(tech_dict)

            # Fundamental & Valuation scoring (US standards: ROE, Rev Growth, Margin, D/E, P/E, P/B)
            f_parts = [
                (linear_scale(item.get("roe"), 8.0, 38.0), 0.35),
                (linear_scale(item.get("rev_growth_pct"), 0.0, 28.0), 0.30),
                (linear_scale(item.get("profit_margin_pct"), 5.0, 35.0), 0.20),
                (linear_scale(item.get("debt_to_equity"), 0.0, 2.5, invert=True), 0.15),
            ]
            f_num = sum(v * w for v, w in f_parts if v is not None)
            f_den = sum(w for v, w in f_parts if v is not None)
            f_abs = round(f_num / f_den, 2) if f_den > 0 else 50.0

            v_parts = [
                (linear_scale(item.get("pe"), 12.0, 55.0, invert=True), 0.55),
                (linear_scale(item.get("pb"), 1.5, 18.0, invert=True), 0.45),
            ]
            v_num = sum(v * w for v, w in v_parts if v is not None)
            v_den = sum(w for v, w in v_parts if v is not None)
            v_abs = round(v_num / v_den, 2) if v_den > 0 else 50.0

            # Pro intraday score incorporating ADX, Supertrend, VWAP Z, OFI, TTM Squeeze
            st_pts = 75.0 if pro["supertrend_dir"] == "BULLISH" else 28.0
            adx_v = pro["adx_14"] or 20.0
            adx_pts = 72.0 if (adx_v >= 25.0 and (pro["plus_di_14"] or 0) > (pro["minus_di_14"] or 0)) else (
                30.0 if (adx_v >= 25.0 and (pro["minus_di_14"] or 0) > (pro["plus_di_14"] or 0)) else 50.0
            )
            vwap_pts = linear_scale(pro["vwap_zscore"], -2.0, 2.0) or 50.0
            intra_score = round(0.45 * t_abs + 0.20 * st_pts + 0.20 * adx_pts + 0.15 * vwap_pts, 2)

            analyzed.append(
                {
                    "ticker": item["ticker"],
                    "company_name": item["company_name"],
                    "sector": item["sector"],
                    "cmp_usd": cmp_usd,
                    "cmp_inr": round(cmp_usd * usdinr, 0) if usdinr else None,
                    "pe": item.get("pe"),
                    "roe": item.get("roe"),
                    "rev_growth_pct": item.get("rev_growth_pct"),
                    "f_abs": f_abs,
                    "v_abs": v_abs,
                    "t_abs": t_abs,
                    "intraday_score": intra_score,
                    "rsi_14": tech_dict["rsi_14"],
                    "atr_14": round(atr_v, 2),
                    "yang_zhang_vol_pct": yz_vol,
                    "corwin_schultz_bps": cs_bps,
                    "ou_half_life_days": ou["ou_half_life_days"],
                    "ou_zscore": ou["ou_zscore"],
                    "adx_14": pro["adx_14"],
                    "supertrend_dir": pro["supertrend_dir"],
                    "supertrend_level": pro["supertrend_level"],
                    "ttm_squeeze_status": pro["ttm_squeeze_status"],
                    "vwap_20": pro["vwap_20"],
                    "vwap_zscore": pro["vwap_zscore"],
                    "cam_r3": pro.get("cam_r3"),
                    "cam_s3": pro.get("cam_s3"),
                    "is_narrow_cpr": pro.get("is_narrow_cpr", False),
                }
            )

        # Barra/Aladdin cross-sectional winsorized Z-scores & Grinold-Kahn Expected Alpha
        if len(analyzed) >= 3:
            udf = pd.DataFrame(analyzed)
            fz = sector_neutral_zscore(udf["f_abs"], udf["sector"], min_group=3).fillna(0.0)
            vz = sector_neutral_zscore(udf["v_abs"], udf["sector"], min_group=3).fillna(0.0)
            tz = sector_neutral_zscore(udf["t_abs"], udf["sector"], min_group=3).fillna(0.0)
            comp_z = (0.45 * fz + 0.20 * vz + 0.35 * tz).clip(-3.0, 3.0)
            for idx, row in enumerate(analyzed):
                f_score = round(0.45 * row["f_abs"] + 0.55 * zscore_to_cdf_score(float(fz.iloc[idx])), 2)
                t_score = round(0.45 * row["t_abs"] + 0.55 * zscore_to_cdf_score(float(tz.iloc[idx])), 2)
                v_score = row["v_abs"]
                comp = round(0.45 * f_score + 0.20 * v_score + 0.35 * t_score, 2)
                z_val = round(float(comp_z.iloc[idx]), 2)
                ann_v = row["yang_zhang_vol_pct"] or 25.0
                row["fundamental_score"] = f_score
                row["valuation_score"] = v_score
                row["technical_score"] = t_score
                row["composite_score"] = comp
                row["factor_zscore"] = z_val
                row["expected_alpha_pct"] = grinold_kahn_expected_alpha(z_val, float(ann_v), ic=0.05)
                row["valuation_status"] = classify_valuation_status(v_score)
                row["swing_score"] = round(0.20 * f_score + 0.15 * v_score + 0.65 * t_score, 2)
                row["lt_score"] = round(0.55 * f_score + 0.30 * v_score + 0.15 * t_score, 2)

                # Horizon trade bias & ATR levels (in USD)
                if comp >= 62.0 and t_score >= 54.0:
                    row["bias"] = "BUY"
                    row["stop_usd"] = round(max(0.5, row["cmp_usd"] - 1.5 * row["atr_14"]), 2)
                    row["target_usd"] = round(row["cmp_usd"] + 2.8 * row["atr_14"], 2)
                elif comp <= 42.0 and t_score <= 45.0:
                    row["bias"] = "AVOID"
                    row["stop_usd"] = None
                    row["target_usd"] = None
                else:
                    row["bias"] = "HOLD"
                    row["stop_usd"] = None
                    row["target_usd"] = None

        analyzed.sort(key=lambda r: (-r.get("composite_score", 0.0), r["ticker"]))
        for i, r in enumerate(analyzed, start=1):
            r["rank"] = i

        intraday_picks = sorted(analyzed, key=lambda r: -r["intraday_score"])[:5]
        swing_picks = sorted(analyzed, key=lambda r: -r.get("swing_score", 0.0))[:5]
        lt_picks = [r for r in sorted(analyzed, key=lambda r: -r.get("lt_score", 0.0)) if r.get("lt_score", 0.0) >= 58.0][:6]

        return {
            "enabled": True,
            "source_note": source_note,
            "usdinr": round(usdinr, 2) if usdinr else None,
            "timeline": timeline,
            "stocks": analyzed,
            "intraday_picks": intraday_picks,
            "swing_picks": swing_picks,
            "long_term_picks": lt_picks,
        }

    def _fetch_live_us_data(self) -> tuple[list[dict[str, Any]], float | None, pd.Series]:
        try:
            import yfinance as yf  # type: ignore
        except ImportError:
            logger.warning("yfinance not installed; skipping live US market analysis.")
            return [], None, pd.Series(dtype=float)

        usdinr: float | None = None
        spy_close = pd.Series(dtype=float)
        try:
            fx = yf.download("INR=X", period="5d", interval="1d", progress=False, auto_adjust=True)
            if not fx.empty:
                c_col = fx["Close"].iloc[:, 0] if isinstance(fx["Close"], pd.DataFrame) else fx["Close"]
                usdinr = float(c_col.dropna().iloc[-1])
        except Exception:
            usdinr = 84.5

        try:
            spy = yf.download("SPY", period="6mo", interval="1d", progress=False, auto_adjust=True)
            if not spy.empty:
                c_col = spy["Close"].iloc[:, 0] if isinstance(spy["Close"], pd.DataFrame) else spy["Close"]
                spy_close = c_col.dropna()
                spy_close.index = pd.to_datetime(spy_close.index).strftime("%Y-%m-%d")
        except Exception:
            pass

        items: list[dict[str, Any]] = []
        try:
            raw = yf.download(
                self.tickers,
                period="1y",
                interval="1d",
                auto_adjust=True,
                progress=False,
                group_by="ticker",
                threads=False,
            )
        except Exception as exc:
            logger.warning("US batch yfinance download failed: %s", exc)
            return [], usdinr, spy_close

        for sym in self.tickers:
            try:
                sub = raw[sym] if (isinstance(raw.columns, pd.MultiIndex) and sym in raw.columns.get_level_values(0)) else raw
                sub = sub.dropna(how="all").reset_index()
                if sub.empty or len(sub) < 30:
                    continue
                d_col = "Date" if "Date" in sub.columns else sub.columns[0]
                df = pd.DataFrame(
                    {
                        "date": pd.to_datetime(sub[d_col]).dt.strftime("%Y-%m-%d"),
                        "open": pd.to_numeric(sub["Open"], errors="coerce"),
                        "high": pd.to_numeric(sub["High"], errors="coerce"),
                        "low": pd.to_numeric(sub["Low"], errors="coerce"),
                        "close": pd.to_numeric(sub["Close"], errors="coerce"),
                        "volume": pd.to_numeric(sub["Volume"], errors="coerce").fillna(0.0),
                    }
                ).dropna(subset=["open", "high", "low", "close"])

                info: dict[str, Any] = {}
                try:
                    info = yf.Ticker(sym).info or {}
                except Exception:
                    info = {}

                roe = info.get("returnOnEquity")
                rev_g = info.get("revenueGrowth")
                pm = info.get("profitMargins")
                de = info.get("debtToEquity")
                items.append(
                    {
                        "ticker": sym,
                        "company_name": str(info.get("shortName") or sym),
                        "sector": str(info.get("sector") or "US Equity"),
                        "pe": round(float(info["trailingPE"]), 1) if is_valid_number(info.get("trailingPE")) else None,
                        "pb": round(float(info["priceToBook"]), 2) if is_valid_number(info.get("priceToBook")) else None,
                        "roe": round(float(roe) * 100.0, 1) if is_valid_number(roe) else None,
                        "rev_growth_pct": round(float(rev_g) * 100.0, 1) if is_valid_number(rev_g) else None,
                        "profit_margin_pct": round(float(pm) * 100.0, 1) if is_valid_number(pm) else None,
                        "debt_to_equity": round(float(de) / 100.0, 2) if is_valid_number(de) else None,
                        "ohlcv": df,
                    }
                )
            except Exception as exc:
                logger.debug("US ticker %s parse skipped: %s", sym, exc)
                continue

        return items, usdinr, spy_close
