"""Phase 3.5: Multi-Timeframe Chart Analysis Gate (v2.0).

Fixes implemented in v2.0:
    * Security: sends Gemini API key via `x-goog-api-key` HTTP header (NEVER URL query string!)
      and scrubs exception text before logging.
    * Uniformity: defaults to `chart_score_mode="advisory"` (inspects preliminary Top 5 visually
      with ZERO asymmetric ±3 distortion against rank #6+); `--chart-all` switches to `"uniform"`
      mode analyzing ALL eligible stocks so adjustments apply fairly across Intraday (1.0x),
      Swing (0.5x), and Master (0.5x).
    * Honest daily fallback disclosure: if 15m data is unavailable and daily bars are used,
      explicitly titles the chart `1D Daily [FALLBACK]`, swaps VWAP for `20D Typical MA`,
      sets `orb_status = "N/A (Daily Fallback)"`, and records `is_intraday_fallback = True`.
    * Live candle lag measurement during NSE trading hours (flags if > 30 min old).
"""

from __future__ import annotations

import base64
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd
import requests

from analyzer import compute_rsi
from config import AnalysisConfig, ScoringConfig
from db import DatabaseManager
from demo_data import generate_demo_intraday
from nse_calendar import IST, now_ist, resolve_market_session
from scrapers.normalize import is_valid_number
from scrapers.yfinance_client import YFinanceClient

logger = logging.getLogger(__name__)


def _scrub_secret(msg: str, secret: str) -> str:
    return msg.replace(secret, "***REDACTED***") if secret else msg


def detect_candle_pattern(df: pd.DataFrame) -> str:
    if len(df) < 2:
        return "Insufficient Bars"
    prev, curr = df.iloc[-2], df.iloc[-1]
    o, h, l, c = float(curr["open"]), float(curr["high"]), float(curr["low"]), float(curr["close"])
    po, pc = float(prev["open"]), float(prev["close"])
    rng = max(h - l, 1e-6)
    body = abs(c - o)
    upper_wick = h - max(o, c)
    lower_wick = min(o, c) - l

    if body / rng >= 0.72:
        return "Bullish Marubozu" if c > o else "Bearish Marubozu"
    if po > pc and c > o and c >= po and o <= pc:
        return "Bullish Engulfing"
    if po < pc and c < o and o >= pc and c <= po:
        return "Bearish Engulfing"
    if lower_wick >= 2.0 * max(body, rng * 0.1) and upper_wick <= rng * 0.25:
        return "Hammer / Demand Rejection"
    if upper_wick >= 2.0 * max(body, rng * 0.1) and lower_wick <= rng * 0.25:
        return "Shooting Star / Supply Rejection"
    if body / rng <= 0.18:
        return "Doji / Tight Consolidation"
    return "Bullish Continuation Bar" if c >= o else "Mild Pullback Bar"


def compute_session_vwap(df: pd.DataFrame) -> pd.Series:
    tp = (df["high"] + df["low"] + df["close"]) / 3.0
    vol = df["volume"].replace(0.0, np.nan).fillna(1.0)
    dates = pd.to_datetime(df["timestamp"]).dt.date
    return (tp * vol).groupby(dates).cumsum() / vol.groupby(dates).cumsum()


def render_candlestick_png(
    *,
    ticker: str,
    company_name: str,
    bars_df: pd.DataFrame,
    is_intraday_fallback: bool,
    support: float | None,
    resistance: float | None,
    verdict: str,
    session_label: str,
    is_demo: bool,
    out_path: Path,
) -> Path:
    full_df = bars_df.reset_index(drop=True).copy()
    full_close = full_df["close"].astype(float)
    full_ema20 = full_close.ewm(span=20, adjust=False).mean()
    full_ema50 = full_close.ewm(span=50, adjust=False).mean()
    if is_intraday_fallback:
        tp = (full_df["high"] + full_df["low"] + full_df["close"]) / 3.0
        full_ref = tp.rolling(20, min_periods=5).mean()
        ref_label = "20D Typical MA"
    else:
        full_ref = compute_session_vwap(full_df)
        ref_label = "VWAP"
    full_rsi = compute_rsi(full_close, 14)

    view_n = min(50, len(full_df))
    df = full_df.tail(view_n).reset_index(drop=True)
    x = np.arange(len(df))
    close = full_close.tail(view_n).reset_index(drop=True)
    ema20 = full_ema20.tail(view_n).reset_index(drop=True)
    ema50 = full_ema50.tail(view_n).reset_index(drop=True)
    ref_line = full_ref.tail(view_n).reset_index(drop=True)
    rsi = full_rsi.tail(view_n).reset_index(drop=True)

    fig, (ax_p, ax_v, ax_r) = plt.subplots(
        3,
        1,
        figsize=(9.2, 5.4),
        sharex=True,
        gridspec_kw={"height_ratios": [3.2, 1.0, 1.15], "hspace": 0.08},
        facecolor="#FFFFFF",
    )

    up_c, dn_c = "#059669", "#DC2626"
    ax_p.set_facecolor("#F8FAFC")
    width = 0.62
    for i, row in df.iterrows():
        o, h, l, c = float(row["open"]), float(row["high"]), float(row["low"]), float(row["close"])
        col = up_c if c >= o else dn_c
        ax_p.plot([i, i], [l, h], color=col, linewidth=1.0, zorder=2)
        ax_p.add_patch(
            Rectangle((i - width / 2, min(o, c)), width, max(abs(c - o), (h - l) * 0.06, 0.01), facecolor=col, edgecolor=col, linewidth=0.5, zorder=3)
        )

    ax_p.plot(x, ema20, color="#2563EB", linewidth=1.35, label="EMA 20", zorder=4)
    ax_p.plot(x, ema50, color="#7C3AED", linewidth=1.15, linestyle="--", label="EMA 50", zorder=4)
    ax_p.plot(x, ref_line, color="#D97706", linewidth=1.3, linestyle="-.", label=ref_label, zorder=4)

    p_min, p_max = float(df["low"].min()), float(df["high"].max())
    pad = max((p_max - p_min) * 0.14, p_max * 0.005)
    if is_valid_number(support) and (p_min - pad * 1.5) <= float(support) <= (p_max + pad):
        ax_p.axhline(float(support), color="#0D9488", linestyle=":", linewidth=1.1, label=f"S1 ₹{float(support):,.1f}")
    if is_valid_number(resistance) and (p_min - pad) <= float(resistance) <= (p_max + pad * 1.5):
        ax_p.axhline(float(resistance), color="#E11D48", linestyle=":", linewidth=1.1, label=f"R1 ₹{float(resistance):,.1f}")

    ax_p.set_ylim(p_min - pad, p_max + pad)
    ax_p.set_ylabel("Price (₹)", fontsize=8.5, color="#334155", fontweight="bold")
    ax_p.grid(True, linestyle="--", linewidth=0.45, color="#CBD5E1", alpha=0.8)
    ax_p.legend(loc="upper left", fontsize=7.2, frameon=True, facecolor="#FFFFFF", framealpha=0.88, ncol=5)

    badge_colors = {
        "CONFIRMED_BULLISH": ("#065F46", "#D1FAE5"),
        "WAIT_PULLBACK": ("#92400E", "#FEF3C7"),
        "CAUTION_OVEREXTENDED": ("#9A3412", "#FFEDD5"),
        "BEARISH_WARNING": ("#991B1B", "#FEE2E2"),
    }
    fg, bg = badge_colors.get(verdict, ("#1E293B", "#E2E8F0"))
    tf_tag = "1D Daily [FALLBACK — No 15m]" if is_intraday_fallback else "15m Chart"
    demo_tag = " [DEMO]" if is_demo else ""
    short_name = company_name if len(company_name) <= 24 else company_name[:23].rstrip() + "…"
    ax_p.set_title(
        f"{ticker} — {short_name}  |  {tf_tag}{demo_tag}",
        loc="left",
        fontsize=9.5,
        fontweight="bold",
        color="#0F172A",
        pad=13,
    )
    ax_p.text(
        1.0,
        1.035,
        f" {verdict.replace('_', ' ')} ",
        transform=ax_p.transAxes,
        ha="right",
        va="bottom",
        fontsize=7.5,
        fontweight="bold",
        color=fg,
        bbox={"boxstyle": "round,pad=0.25", "facecolor": bg, "edgecolor": fg, "linewidth": 0.8},
    )

    ax_v.set_facecolor("#F8FAFC")
    bar_cols = [up_c if float(df["close"].iloc[i]) >= float(df["open"].iloc[i]) else dn_c for i in range(len(df))]
    ax_v.bar(x, df["volume"].values / 1e3, color=bar_cols, alpha=0.72, width=0.68)
    ax_v.set_ylabel("Vol (K)", fontsize=8, color="#334155", fontweight="bold")
    ax_v.grid(True, linestyle="--", linewidth=0.4, color="#CBD5E1", alpha=0.75)

    ax_r.set_facecolor("#F8FAFC")
    ax_r.plot(x, rsi, color="#0F172A", linewidth=1.25)
    ax_r.axhline(70, color="#DC2626", linestyle="--", linewidth=0.7, alpha=0.7)
    ax_r.axhline(30, color="#059669", linestyle="--", linewidth=0.7, alpha=0.7)
    ax_r.fill_between(x, 30, 70, color="#E2E8F0", alpha=0.35)
    ax_r.set_ylim(10, 92)
    ax_r.set_ylabel("RSI (14)", fontsize=8, color="#334155", fontweight="bold")
    ax_r.grid(True, linestyle="--", linewidth=0.4, color="#CBD5E1", alpha=0.75)

    step = max(1, len(df) // 7)
    t_idx = list(range(0, len(df), step))
    fmt = "%d %b" if is_intraday_fallback else "%d %b\n%H:%M"
    ax_r.set_xticks(t_idx)
    ax_r.set_xticklabels([pd.to_datetime(df["timestamp"].iloc[i]).strftime(fmt) for i in t_idx], fontsize=7.2, color="#475569")

    for ax in (ax_p, ax_v, ax_r):
        ax.tick_params(axis="y", labelsize=7.5, colors="#475569")
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        for sp in ("left", "bottom"):
            ax.spines[sp].set_color("#CBD5E1")

    fig.text(0.012, 0.008, f"Session: {session_label}  |  Last: ₹{float(close.iloc[-1]):,.2f}", fontsize=7.0, color="#64748B")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=145, bbox_inches="tight", facecolor="#FFFFFF")
    plt.close(fig)
    return out_path


class LiveChartAnalyst:
    """Executes Phase 3.5 multi-timeframe chart review (advisory or uniform mode)."""

    def __init__(
        self,
        analysis_cfg: AnalysisConfig,
        scoring_cfg: ScoringConfig,
        db: DatabaseManager,
        yf_client: YFinanceClient,
        chart_dir: Path,
        *,
        max_intraday_lag_minutes: int = 30,
    ) -> None:
        self.cfg = analysis_cfg
        self.scoring_cfg = scoring_cfg
        self.db = db
        self.yf = yf_client
        self.chart_dir = chart_dir
        self.max_intraday_lag_minutes = max_intraday_lag_minutes

    def run(
        self,
        *,
        run_date: str,
        analytics: dict[str, dict[str, Any]],
        demo: bool = False,
        latest_session_date: str | None = None,
        is_historical_replay: bool = False,
        as_of_cutoff: str | None = None,
    ) -> list[dict[str, Any]]:
        if not analytics:
            return []

        s_info = resolve_market_session(as_of_date=run_date)
        is_live = s_info.is_live and not demo and not is_historical_replay
        session_label = (
            f"Offline Demo — Anchored to Last Live Session ({latest_session_date or run_date})"
            if demo
            else s_info.session_label
        )
        ts_ist = s_info.timestamp_ist

        eligible: list[tuple[str, dict[str, Any]]] = []
        for ticker, item in analytics.items():
            f, t = item["fundamentals"], item["technicals"]
            pledge = f.get("promoter_pledge_pct")
            if is_valid_number(pledge) and float(pledge) > self.scoring_cfg.max_promoter_pledge_pct:
                continue
            avg_v = t.get("avg_volume_20d")
            if is_valid_number(avg_v) and float(avg_v) < self.scoring_cfg.min_avg_volume_20d:
                continue
            eligible.append((ticker, item))

        eligible.sort(key=lambda kv: (-kv[1]["prelim_score"], kv[0]))
        uniform_mode = self.cfg.chart_score_mode == "uniform"
        apply_score = uniform_mode and bool(self.cfg.experimental_chart_score)
        if apply_score:
            logger.warning(
                "EXPERIMENTAL: Applying unvalidated Phase 3.5 chart score adjustments (--experimental-chart-score)."
            )
        targets = eligible if uniform_mode else eligible[: self.cfg.prelim_chart_top_n]

        rows: list[dict[str, Any]] = []
        for rank_i, (ticker, item) in enumerate(targets, start=1):
            tech = item["technicals"]
            last_close = float(tech.get("cmp") or item["fundamentals"].get("cmp") or 100.0)
            is_fallback = False

            if demo:
                bias = 0.00028 if item["technical_score"] >= 58 else -0.00022
                bars_df = generate_demo_intraday(
                    ticker=ticker,
                    last_close=last_close,
                    bias=bias,
                    bars=72,
                    session_date=latest_session_date or run_date,
                )
            elif is_historical_replay:
                daily = self.db.fetch_ohlcv(ticker, as_of_date=as_of_cutoff).tail(75).copy()
                daily["timestamp"] = pd.to_datetime(daily["date"])
                bars_df = daily[["timestamp", "open", "high", "low", "close", "volume"]]
                is_fallback = True
            else:
                bars_df = self.yf.fetch_intraday_candles(ticker, interval="15m", period="5d")
                if bars_df.empty:
                    daily = self.db.fetch_ohlcv(ticker, as_of_date=as_of_cutoff).tail(75).copy()
                    daily["timestamp"] = pd.to_datetime(daily["date"])
                    bars_df = daily[["timestamp", "open", "high", "low", "close", "volume"]]
                    is_fallback = True

            # Only render PNGs for top N visually in report (even in uniform mode) to save time
            should_render = rank_i <= self.cfg.prelim_chart_top_n
            rows.append(
                self._evaluate_chart(
                    rank_i=rank_i,
                    ticker=ticker,
                    item=item,
                    bars_df=bars_df,
                    is_fallback=is_fallback,
                    applied_to_score=apply_score,
                    should_render=should_render,
                    run_date=run_date,
                    is_live=is_live,
                    session_label=session_label,
                    ts_ist=ts_ist,
                    is_demo=demo,
                )
            )

        if rows:
            self.db.upsert_many("chart_analyses", rows)
        logger.info(
            "Phase 3.5 complete (%s mode): analyzed %d stock(s), rendered %d PNG(s).",
            self.cfg.chart_score_mode,
            len(rows),
            sum(1 for r in rows if r["chart_image_path"]),
        )
        return rows

    def _evaluate_chart(
        self,
        *,
        rank_i: int,
        ticker: str,
        item: dict[str, Any],
        bars_df: pd.DataFrame,
        is_fallback: bool,
        applied_to_score: bool,
        should_render: bool,
        run_date: str,
        is_live: bool,
        session_label: str,
        ts_ist: str,
        is_demo: bool,
    ) -> dict[str, Any]:
        close = bars_df["close"].astype(float)
        ema20 = close.ewm(span=20, adjust=False).mean()
        ema50 = close.ewm(span=50, adjust=False).mean()
        rsi_s = compute_rsi(close, 14)

        last_c = float(close.iloc[-1])
        last_e20 = float(ema20.iloc[-1])
        last_e50 = float(ema50.iloc[-1])
        last_rsi = float(rsi_s.iloc[-1]) if pd.notna(rsi_s.iloc[-1]) else 50.0

        # Live candle age check (only meaningful during live NSE hours on real 15m candles)
        candle_lag_min: float | None = None
        if is_live and not is_fallback:
            try:
                last_ts = pd.to_datetime(bars_df["timestamp"].iloc[-1])
                if last_ts.tzinfo is None:
                    last_ts = last_ts.tz_localize(IST)
                else:
                    last_ts = last_ts.tz_convert(IST)
                candle_lag_min = round(max(0.0, (now_ist() - last_ts.to_pydatetime()).total_seconds() / 60.0), 1)
            except Exception:
                candle_lag_min = None

        bull_1d = item["technicals"].get("trend_signal") in ("Strong Uptrend", "Uptrend")

        if is_fallback:
            bar_interval = "1D (Fallback)"
            vwap_label = "20D Typical MA"
            tp = (bars_df["high"] + bars_df["low"] + bars_df["close"]) / 3.0
            ref_val = float(tp.rolling(20, min_periods=5).mean().iloc[-1])
            ref_diff = (last_c - ref_val) / max(ref_val, 1e-6) * 100.0
            vwap_pos = f"{'Above' if ref_diff >= 0 else 'Below'} 20D Typical MA ({ref_diff:+.2f}%)"
            orb_status = "N/A (Daily Fallback — No Intraday ORB)"
            tf_label = "Daily Only [FALLBACK — 15m unavailable]"
            aligned_count = 2 if (bull_1d and last_c >= last_e20) else (1 if bull_1d else 0)
        else:
            bar_interval = "15m"
            vwap_label = "VWAP"
            vwap = compute_session_vwap(bars_df)
            last_vwap = float(vwap.iloc[-1])
            ref_diff = (last_c - last_vwap) / max(last_vwap, 1e-6) * 100.0
            vwap_pos = f"{'Above' if ref_diff >= 0 else 'Below'} VWAP ({ref_diff:+.2f}%)"

            intra_1h = bars_df.set_index(pd.to_datetime(bars_df["timestamp"]))["close"].resample("1h").last().dropna()
            bull_1h = bool(len(intra_1h) >= 4 and intra_1h.iloc[-1] >= intra_1h.tail(4).mean())
            bull_15m = bool(last_c >= last_e20 >= last_e50 * 0.998)
            aligned_count = sum((bull_15m, bull_1h, bull_1d))
            tf_label = (
                "Aligned Bullish (15m + 1H + 1D)" if aligned_count == 3
                else ("Mostly Bullish (2/3 TFs)" if aligned_count == 2
                      else ("Mixed (1/3 TFs)" if aligned_count == 1 else "Bearish Across TFs"))
            )
            dates = pd.to_datetime(bars_df["timestamp"]).dt.date
            latest_day = bars_df[dates == dates.iloc[-1]]
            if len(latest_day) >= 3:
                or_h, or_l = float(latest_day["high"].iloc[:2].max()), float(latest_day["low"].iloc[:2].min())
                orb_status = (
                    f"Above 30m ORB High (₹{or_h:,.1f})" if last_c > or_h
                    else (f"Below 30m ORB Low (₹{or_l:,.1f})" if last_c < or_l else "Inside Opening Range")
                )
            else:
                orb_status = "Opening Range Forming"

        pattern = detect_candle_pattern(bars_df)
        avg_v = float(bars_df["volume"].tail(20).mean())
        curr_v = float(bars_df["volume"].iloc[-1])
        vr = curr_v / max(avg_v, 1.0)
        vol_conf = (
            f"Strong ({vr:.2f}x avg)" if vr >= 1.35
            else (f"Healthy ({vr:.2f}x avg)" if vr >= 0.9 else f"Light ({vr:.2f}x avg)")
        )

        if aligned_count >= 2 and ref_diff >= 0 and 48.0 <= last_rsi <= 74.0:
            verdict = "CONFIRMED_BULLISH"
            adj = 3.0 if (aligned_count == 3 and vr >= 1.2) else 1.8
        elif aligned_count >= 2 and last_rsi > 74.0:
            verdict = "CAUTION_OVEREXTENDED"
            adj = -0.8
        elif aligned_count == 0 or (ref_diff < -0.8 and last_rsi < 40.0):
            verdict = "BEARISH_WARNING"
            adj = -3.0
        else:
            verdict = "WAIT_PULLBACK"
            adj = 0.0

        lag_note = ""
        if candle_lag_min is not None and candle_lag_min > self.max_intraday_lag_minutes:
            lag_note = f" [LAG WARN: latest 15m candle is {candle_lag_min:.0f}m old]"
        mode_note = f"applied {adj:+.1f} pts uniformly" if applied_to_score else "advisory overlay only (0 pt rank distortion)"
        summary = (
            f"{ticker} [{bar_interval}]: {vwap_pos}, {tf_label.lower()}, {orb_status.lower()}, "
            f"RSI {last_rsi:.1f}, vol {vol_conf.lower()}, bar: {pattern.lower()} — "
            f"{verdict.replace('_', ' ')} ({mode_note}).{lag_note}"
        )

        chart_path_str: str | None = None
        if should_render:
            chart_file = self.chart_dir / f"{ticker}_{run_date}_chart.png"
            render_candlestick_png(
                ticker=ticker,
                company_name=str(item["company_name"]),
                bars_df=bars_df,
                is_intraday_fallback=is_fallback,
                support=item["technicals"].get("support_level"),
                resistance=item["technicals"].get("resistance_level"),
                verdict=verdict,
                session_label=session_label,
                is_demo=is_demo,
                out_path=chart_file,
            )
            chart_path_str = str(chart_file.resolve())

        llm_note: str | None = None
        if self.cfg.use_gemini_vision and self.cfg.gemini_api_key and not is_demo and chart_path_str:
            llm_note = self._optional_gemini_vision_review(ticker, Path(chart_path_str), summary)

        return {
            "run_date": run_date,
            "ticker": ticker,
            "prelim_rank": rank_i,
            "bar_interval": bar_interval,
            "is_intraday_fallback": is_fallback,
            "candle_lag_minutes": candle_lag_min,
            "market_is_live": is_live,
            "session_label": session_label,
            "timestamp_ist": ts_ist,
            "timeframe_alignment": tf_label,
            "vwap_label": vwap_label,
            "vwap_position": vwap_pos,
            "orb_status": orb_status,
            "candle_pattern": pattern,
            "rsi_intraday": round(last_rsi, 2),
            "volume_confirmation": vol_conf,
            "verdict": verdict,
            "confidence_adj": round(adj, 2),
            "applied_to_score": applied_to_score,
            "summary_text": summary,
            "llm_commentary": llm_note,
            "chart_image_path": chart_path_str,
        }

    def _optional_gemini_vision_review(self, ticker: str, chart_path: Path, rule_summary: str) -> str | None:
        """Secure Gemini Vision call passing API key in `x-goog-api-key` header (NOT URL!)."""
        api_key = self.cfg.gemini_api_key
        try:
            img_b64 = base64.b64encode(chart_path.read_bytes()).decode("ascii")
            url = (
                f"https://generativelanguage.googleapis.com/v1beta/models/"
                f"{self.cfg.gemini_model}:generateContent"
            )
            headers = {
                "Content-Type": "application/json",
                "x-goog-api-key": api_key,
            }
            payload = {
                "contents": [
                    {
                        "parts": [
                            {
                                "text": (
                                    f"Review this NSE candlestick chart for {ticker}. Rule summary: {rule_summary}. "
                                    "Write a concise 2-sentence price-action commentary on trend structure and S/R. "
                                    "Educational analysis only; no financial advice."
                                )
                            },
                            {"inline_data": {"mime_type": "image/png", "data": img_b64}},
                        ]
                    }
                ]
            }
            resp = requests.post(url, json=payload, headers=headers, timeout=25)
            if resp.status_code != 200:
                logger.warning("Gemini Vision returned HTTP %s for %s", resp.status_code, ticker)
                return None
            cands = resp.json().get("candidates", [])
            if cands:
                parts = cands[0].get("content", {}).get("parts", [])
                if parts:
                    return str(parts[0].get("text", "")).strip()[:500]
        except Exception as exc:
            logger.warning("Gemini Vision skipped for %s: %s", ticker, _scrub_secret(str(exc), api_key))
        return None
