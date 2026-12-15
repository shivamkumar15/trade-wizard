"""Forward-Return Outcome Tracker & Signal Validation Module (v2.2).

Key integrity fixes in v2.2:
    * **Split / bonus / dividend normalization**: Compares `signal.entry_ref` against the
      signal's anchor-bar adjusted close (`date <= signal_date` post-close, `< signal_date`
      pre-market). If an upstream corporate action adjusted the stored OHLCV history
      (`|anchor_close / entry_ref - 1| > 0.25%`), automatically rescales `entry`, `stop_loss`,
      and `target` onto the current adjusted basis and logs `split_adj_factor`!
    * **Realistic next-bar OPEN entry (`entry_mode='next_open'`, default)**: Traders cannot
      buy yesterday's close after seeing an EOD/pre-market report. Enters at the first
      tradable bar's `open`. If Bar 0 already opens past `stop_loss` or `target`, records
      `SKIPPED_GAP_OPEN` (`realized_r_mult = None`) instead of phantom PnL.
    * **Day 2+ overnight gap-through stop fills**: While holding overnight (`bar >= 1`), if a
      bar opens past the stop-loss, fills at the worse `open` price (`realized_r < -1.0R`).
    * **1-bar intraday expiry**: `INTRADAY` MIS signals evaluate strictly on 1 trading session.
    * **Pre-market off-by-one fix**: `session_timing='PRE_MARKET'` starts at `date >= signal_date`.
    * **Net of round-trip costs** (`0.10%` intraday, `0.30%` swing) + equal-weight baseline
      + `sample_size_warning` when `closed < 30`.
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd

from db import DatabaseManager
from scrapers.normalize import is_valid_number

logger = logging.getLogger(__name__)


class SignalOutcomeTracker:
    """Split-proof, next-open, net-of-cost forward signal outcome evaluator."""

    def __init__(
        self,
        db: DatabaseManager,
        *,
        cost_intraday_pct: float = 0.10,
        cost_swing_pct: float = 0.30,
        min_sample_size: int = 30,
        entry_mode: str = "next_open",  # "next_open" (realistic default) | "signal_close"
        split_tolerance_pct: float = 0.25,
    ) -> None:
        self.db = db
        self.cost_intraday_pct = cost_intraday_pct
        self.cost_swing_pct = cost_swing_pct
        self.min_sample_size = min_sample_size
        self.entry_mode = entry_mode
        self.split_tolerance_pct = split_tolerance_pct

    def evaluate_all(
        self,
        *,
        as_of_date: str,
        benchmark_df: pd.DataFrame | None = None,
        max_hold_bars_swing: int = 20,
    ) -> dict[str, Any]:
        """Evaluate all eligible `TOP_BUY` / `TOP_SELL` horizon signals up to `as_of_date`."""
        past_df = self.db.query_df(
            """
            SELECT run_date, horizon, ticker, signal, session_timing,
                   entry_ref, stop_loss_ref, target_ref, est_cost_pct
            FROM horizon_rankings
            WHERE list_bucket IN ('TOP_BUY', 'TOP_SELL')
              AND entry_ref IS NOT NULL
              AND (
                    run_date < :as_of_date
                    OR (run_date = :as_of_date AND session_timing = 'PRE_MARKET')
                  )
            ORDER BY run_date ASC, horizon ASC, ticker ASC
            """,
            {"as_of_date": as_of_date},
        )
        if past_df.empty:
            return {"evaluated": 0, "summary": self.summarize_outcomes(), "rows": []}

        bench_series = pd.Series(dtype=float)
        if benchmark_df is not None and not benchmark_df.empty:
            bdf = benchmark_df[benchmark_df["date"] <= as_of_date].sort_values("date")
            bench_series = bdf.set_index("date")["close"].astype(float)

        all_ohlcv = self.db.query_df(
            "SELECT ticker, date, close FROM ohlcv_daily WHERE date <= :as_of_date ORDER BY date ASC",
            {"as_of_date": as_of_date},
        )
        close_piv = (
            all_ohlcv.pivot_table(index="date", columns="ticker", values="close", aggfunc="last").sort_index()
            if not all_ohlcv.empty
            else pd.DataFrame()
        )

        outcome_rows: list[dict[str, Any]] = []
        ohlcv_cache: dict[str, pd.DataFrame] = {}

        for sig in past_df.to_dict(orient="records"):
            tkr = str(sig["ticker"])
            sig_dt = str(sig["run_date"])
            horizon = str(sig["horizon"]).upper()
            timing = str(sig.get("session_timing") or "POST_CLOSE").upper()
            direction = 1.0 if sig["signal"] == "BUY_BIAS" else -1.0
            raw_entry = float(sig["entry_ref"])
            raw_sl = float(sig["stop_loss_ref"]) if is_valid_number(sig.get("stop_loss_ref")) else None
            raw_tgt = float(sig["target_ref"]) if is_valid_number(sig.get("target_ref")) else None
            default_cost = self.cost_intraday_pct if horizon == "INTRADAY" else self.cost_swing_pct
            cost_pct = float(sig["est_cost_pct"]) if is_valid_number(sig.get("est_cost_pct")) else default_cost

            if tkr not in ohlcv_cache:
                ohlcv_cache[tkr] = self.db.fetch_ohlcv(tkr, as_of_date=as_of_date)
            df = ohlcv_cache[tkr]
            if df.empty or raw_entry <= 0:
                continue

            if timing == "PRE_MARKET":
                anchor_bars = df[df["date"] < sig_dt]
                fwd = df[df["date"] >= sig_dt].reset_index(drop=True)
            else:
                anchor_bars = df[df["date"] <= sig_dt]
                fwd = df[df["date"] > sig_dt].reset_index(drop=True)
            if fwd.empty:
                continue

            # Split / bonus / dividend normalization onto current adjusted OHLCV basis!
            adj_factor = 1.0
            if not anchor_bars.empty:
                anchor_close = float(anchor_bars["close"].iloc[-1])
                if anchor_close > 0:
                    ratio = anchor_close / raw_entry
                    if abs(ratio - 1.0) * 100.0 > self.split_tolerance_pct:
                        adj_factor = ratio
                        logger.info(
                            "Split/adj normalization for %s (%s): anchor=%.4f vs stored=%.4f -> factor=%.6f",
                            tkr,
                            sig_dt,
                            anchor_close,
                            raw_entry,
                            adj_factor,
                        )

            ref_entry = raw_entry * adj_factor
            sl = (raw_sl * adj_factor) if raw_sl is not None else None
            tgt = (raw_tgt * adj_factor) if raw_tgt is not None else None

            # Determine realistic fill entry price (next bar OPEN vs prior close)
            first_open = float(fwd["open"].iloc[0])
            entry = first_open if (self.entry_mode == "next_open" and first_open > 0) else ref_entry
            cost_inr = entry * (cost_pct / 100.0)
            hold_bars = 1 if horizon == "INTRADAY" else max_hold_bars_swing

            # Check if Day-0 open ALREADY invalidated SL or Target before the trader could enter!
            gap_invalid = False
            gap_note: str | None = None
            if self.entry_mode == "next_open":
                if direction > 0:
                    if sl is not None and first_open <= sl:
                        gap_invalid = True
                        gap_note = f"Skipped: entry-day open ₹{first_open:,.2f} already below SL ₹{sl:,.2f}"
                    elif tgt is not None and first_open >= tgt:
                        gap_invalid = True
                        gap_note = f"Skipped: entry-day open ₹{first_open:,.2f} already above Target ₹{tgt:,.2f}"
                else:
                    if sl is not None and first_open >= sl:
                        gap_invalid = True
                        gap_note = f"Skipped: entry-day open ₹{first_open:,.2f} already above SL ₹{sl:,.2f}"
                    elif tgt is not None and first_open <= tgt:
                        gap_invalid = True
                        gap_note = f"Skipped: entry-day open ₹{first_open:,.2f} already below Target ₹{tgt:,.2f}"

            def _net_dir_ret(bar_idx: int) -> float | None:
                if gap_invalid or len(fwd) <= bar_idx or entry <= 0:
                    return None
                raw_pct = ((float(fwd["close"].iloc[bar_idx]) - entry) / entry * 100.0) * direction
                return round(raw_pct - cost_pct, 2)

            r1 = _net_dir_ret(0)
            r5 = None if horizon == "INTRADAY" else _net_dir_ret(4)
            r20 = None if horizon == "INTRADAY" else _net_dir_ret(19)

            # Benchmark (NIFTY 50) & Equal-Weight Universe forward returns (for Swing)
            n5 = n20 = a5 = a20 = eqw_20 = None
            if horizon != "INTRADAY" and not gap_invalid and not bench_series.empty:
                b_prior = bench_series[bench_series.index < sig_dt] if timing == "PRE_MARKET" else bench_series[bench_series.index <= sig_dt]
                if not b_prior.empty:
                    b0 = float(b_prior.iloc[-1])
                    if len(fwd) > 4:
                        d5 = str(fwd["date"].iloc[4])
                        if d5 in bench_series.index and b0 > 0:
                            n5 = round((float(bench_series.loc[d5]) - b0) / b0 * 100.0, 2)
                            if r5 is not None:
                                a5 = round(r5 - n5 * direction, 2)
                    if len(fwd) > 19:
                        d20 = str(fwd["date"].iloc[19])
                        if d20 in bench_series.index and b0 > 0:
                            n20 = round((float(bench_series.loc[d20]) - b0) / b0 * 100.0, 2)
                            if r20 is not None:
                                a20 = round(r20 - n20 * direction, 2)

            if horizon != "INTRADAY" and not close_piv.empty and len(fwd) > 19:
                p_prior = close_piv[close_piv.index < sig_dt] if timing == "PRE_MARKET" else close_piv[close_piv.index <= sig_dt]
                d20 = str(fwd["date"].iloc[19])
                if not p_prior.empty and d20 in close_piv.index:
                    c0 = p_prior.iloc[-1]
                    c20 = close_piv.loc[d20]
                    rets = ((c20 - c0) / c0.replace(0.0, np.nan) * 100.0).dropna()
                    if not rets.empty:
                        eqw_20 = round(float(rets.mean()), 2)

            # Barrier simulation: Day 0 entered at open; Day 1+ includes overnight gap fills!
            barrier = "SKIPPED_GAP_OPEN" if gap_invalid else "OPEN"
            days_to_out: int | None = 0 if gap_invalid else None
            realized_r: float | None = None
            planned_risk = (abs(entry - sl) + cost_inr) if (sl is not None and abs(entry - sl) > 1e-6) else None

            if not gap_invalid:
                win = fwd.head(hold_bars)
                for i, bar in win.iterrows():
                    bar_i = int(i)
                    op, hi, lo = float(bar["open"]), float(bar["high"]), float(bar["low"])
                    check_overnight_gap = (bar_i >= 1) or (self.entry_mode == "signal_close")
                    if direction > 0:
                        gap_stop = check_overnight_gap and sl is not None and op <= sl
                        gap_tgt = check_overnight_gap and tgt is not None and op >= tgt
                        hit_sl = sl is not None and lo <= sl
                        hit_tgt = tgt is not None and hi >= tgt
                    else:
                        gap_stop = check_overnight_gap and sl is not None and op >= sl
                        gap_tgt = check_overnight_gap and tgt is not None and op <= tgt
                        hit_sl = sl is not None and hi >= sl
                        hit_tgt = tgt is not None and lo <= tgt

                    if gap_stop and sl is not None:
                        pnl = (op - entry) * direction - cost_inr
                        barrier = "STOP_HIT"
                        days_to_out = bar_i + 1
                        realized_r = round(pnl / planned_risk, 2) if planned_risk else -1.0
                        gap_note = f"Overnight gap-through stop filled at open ₹{op:,.2f} (SL ₹{sl:,.2f})"
                        break
                    if hit_sl and sl is not None:
                        pnl = (sl - entry) * direction - cost_inr
                        barrier = "STOP_HIT"
                        days_to_out = bar_i + 1
                        realized_r = round(pnl / planned_risk, 2) if planned_risk else -1.0
                        break
                    if gap_tgt and tgt is not None:
                        pnl = (op - entry) * direction - cost_inr
                        barrier = "TARGET_HIT"
                        days_to_out = bar_i + 1
                        realized_r = round(pnl / planned_risk, 2) if planned_risk else 1.5
                        gap_note = f"Overnight gap-through target filled at open ₹{op:,.2f}"
                        break
                    if hit_tgt and tgt is not None:
                        pnl = (tgt - entry) * direction - cost_inr
                        barrier = "TARGET_HIT"
                        days_to_out = bar_i + 1
                        realized_r = round(pnl / planned_risk, 2) if planned_risk else 1.5
                        break

                if barrier == "OPEN" and len(fwd) >= hold_bars:
                    exit_c = float(win["close"].iloc[-1])
                    net_pnl = (exit_c - entry) * direction - cost_inr
                    barrier = "EXPIRED_PROFIT" if net_pnl > 0 else "EXPIRED_LOSS"
                    days_to_out = hold_bars
                    realized_r = round(net_pnl / planned_risk, 2) if planned_risk else None

            outcome_rows.append(
                {
                    "signal_date": sig_dt,
                    "horizon": horizon,
                    "ticker": tkr,
                    "signal": str(sig["signal"]),
                    "entry_price": round(ref_entry, 2),
                    "actual_entry_price": round(entry, 2),
                    "stop_loss_ref": round(sl, 2) if sl is not None else None,
                    "target_ref": round(tgt, 2) if tgt is not None else None,
                    "split_adj_factor": round(adj_factor, 6),
                    "est_cost_pct": round(cost_pct, 2),
                    "ret_1d_pct": r1,
                    "ret_5d_pct": r5,
                    "ret_20d_pct": r20,
                    "nifty_ret_5d_pct": n5,
                    "nifty_ret_20d_pct": n20,
                    "alpha_5d_pct": a5,
                    "alpha_20d_pct": a20,
                    "universe_eqw_ret_20d_pct": eqw_20,
                    "barrier_outcome": barrier,
                    "days_to_outcome": days_to_out,
                    "gap_fill_note": gap_note,
                    "realized_r_mult": realized_r,
                    "evaluated_as_of": as_of_date,
                }
            )

        if outcome_rows:
            self.db.upsert_many("signal_outcomes", outcome_rows)

        summary = self.summarize_outcomes()
        logger.info(
            "Forward-outcome tracker evaluated %d signal(s) (mode=%s, split-adjusted=%d, skipped-gap=%d).",
            len(outcome_rows),
            self.entry_mode,
            sum(1 for r in outcome_rows if abs(float(r["split_adj_factor"]) - 1.0) > 1e-4),
            sum(1 for r in outcome_rows if r["barrier_outcome"] == "SKIPPED_GAP_OPEN"),
        )
        return {"evaluated": len(outcome_rows), "summary": summary, "rows": outcome_rows}

    def summarize_outcomes(self) -> dict[str, Any]:
        """Aggregate net-of-cost hit rate, alpha, profit factor & sample-size warning."""
        df = self.db.fetch_table("signal_outcomes")
        if df.empty:
            return {"total": 0, "closed": 0, "skipped_gap": 0, "sample_size_warning": None}
        skipped = df[df["barrier_outcome"] == "SKIPPED_GAP_OPEN"]
        closed = df[~df["barrier_outcome"].isin(["OPEN", "SKIPPED_GAP_OPEN"])]
        wins = closed[closed["barrier_outcome"].isin(["TARGET_HIT", "EXPIRED_PROFIT"])]
        r_vals = closed["realized_r_mult"].dropna().astype(float)
        gross_win = float(r_vals[r_vals > 0].sum()) if not r_vals.empty else 0.0
        gross_loss = float(abs(r_vals[r_vals < 0].sum())) if not r_vals.empty else 0.0
        pf = round(gross_win / gross_loss, 2) if gross_loss > 0 else (99.0 if gross_win > 0 else None)

        def _mean_col(col: str) -> float | None:
            if col not in df.columns:
                return None
            s = df[col].dropna().astype(float)
            return round(float(s.mean()), 2) if not s.empty else None

        closed_n = len(closed)
        ss_warn = (
            f"Small sample (n={closed_n} closed < {self.min_sample_size} minimum): "
            "statistically insufficient — do NOT treat as proof of trading edge."
            if closed_n < self.min_sample_size
            else None
        )
        return {
            "total": len(df),
            "closed": closed_n,
            "open": int((df["barrier_outcome"] == "OPEN").sum()),
            "skipped_gap": len(skipped),
            "target_hits": int((df["barrier_outcome"] == "TARGET_HIT").sum()),
            "stop_hits": int((df["barrier_outcome"] == "STOP_HIT").sum()),
            "gap_stop_fills": int(df["gap_fill_note"].dropna().str.contains("Overnight gap-through stop", case=False).sum()) if "gap_fill_note" in df.columns else 0,
            "split_normalized": int((df["split_adj_factor"].dropna().astype(float) - 1.0).abs().gt(1e-4).sum()) if "split_adj_factor" in df.columns else 0,
            "hit_rate_pct": round(len(wins) / closed_n * 100.0, 1) if closed_n > 0 else None,
            "avg_ret_1d_pct": _mean_col("ret_1d_pct"),
            "avg_ret_5d_pct": _mean_col("ret_5d_pct"),
            "avg_ret_20d_pct": _mean_col("ret_20d_pct"),
            "avg_alpha_5d_pct": _mean_col("alpha_5d_pct"),
            "avg_alpha_20d_pct": _mean_col("alpha_20d_pct"),
            "avg_eqw_ret_20d_pct": _mean_col("universe_eqw_ret_20d_pct"),
            "avg_r_mult": round(float(r_vals.mean()), 2) if not r_vals.empty else None,
            "profit_factor": pf,
            "sample_size_warning": ss_warn,
        }
