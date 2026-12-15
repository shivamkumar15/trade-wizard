"""Gate A: Two-Step Data Verification Engine (v2.0).

Fixes implemented in v2.0:
    * Strictly scoped to `tickers` from the current run (never leaks old DB rows).
    * Respects `as_of_date` cutoff on OHLCV & fundamentals for point-in-time replay.
    * Checks **fundamental filing freshness** via `latest_quarter_date` (>135d / >240d).
    * Enforces **non-circular cross-source price verification** using `vendor_family()` —
      flags if primary & secondary CMP come from the same vendor (e.g., yfinance vs yfinance).
    * Explicit `pledge_status` (`VERIFIED_LOW` / `VERIFIED_HIGH` / `UNKNOWN`) — never silent!
    * Strict cross-source price tolerance (`1%` warn / `3%` quarantine EOD; `2%` / `5%` intraday).
"""

from __future__ import annotations

import json
import logging
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from config import NSE_HOLIDAYS_JSON, ValidationConfig
from db import DatabaseManager
from nse_calendar import count_trading_sessions_between
from scrapers.normalize import is_valid_number, vendor_family

logger = logging.getLogger(__name__)

_CORE_FUNDAMENTAL_FIELDS: tuple[str, ...] = (
    "cmp",
    "pe_ratio",
    "pb_ratio",
    "roe",
    "roce",
    "debt_to_equity",
    "revenue_cagr_3y",
    "profit_cagr_3y",
    "opm_pct",
    "operating_cash_flow",
    "promoter_holding_pct",
)


def _pct_diff(a: float | None, b: float | None) -> float | None:
    if not is_valid_number(a) or not is_valid_number(b):
        return None
    fa, fb = float(a), float(b)
    denom = max(abs(fa), abs(fb))
    if denom < 1e-9:
        return 0.0
    return abs(fa - fb) / denom * 100.0


class DataVerificationGate:
    """Executes Gate A Two-Step Data Verification strictly scoped to this run's tickers."""

    def __init__(
        self,
        cfg: ValidationConfig,
        db: DatabaseManager,
        *,
        holidays_file: Path = NSE_HOLIDAYS_JSON,
        max_pledge_pct: float = 20.0,
    ) -> None:
        self.cfg = cfg
        self.db = db
        self.holidays_file = holidays_file
        self.max_pledge_pct = max_pledge_pct

    def run(
        self,
        run_date: str,
        expected_session_date: str,
        *,
        tickers: list[str] | None = None,
        expected_bhavcopy_date: str | None = None,
        market_is_live: bool = False,
        as_of_cutoff: str | None = None,
        fund_as_of_date: str | None = None,
    ) -> pd.DataFrame:
        fund_df = self.db.fetch_latest_fundamentals(tickers=tickers, as_of_date=fund_as_of_date or run_date)
        if fund_df.empty:
            logger.warning("Gate A found 0 fundamental records for current universe.")
            return pd.DataFrame()

        bhav_anchor = expected_bhavcopy_date or expected_session_date
        audit_rows: list[dict[str, Any]] = []
        for row in fund_df.to_dict(orient="records"):
            ticker = str(row["ticker"])
            ohlcv_df = self.db.fetch_ohlcv(ticker, as_of_date=as_of_cutoff)
            audit_rows.append(
                self._verify_ticker(
                    ticker=ticker,
                    fund=row,
                    ohlcv=ohlcv_df,
                    run_date=run_date,
                    expected_session_date=expected_session_date,
                    expected_bhavcopy_date=bhav_anchor,
                    market_is_live=market_is_live,
                )
            )

        self.db.upsert_many("data_quality_audit", audit_rows)
        out = pd.DataFrame(audit_rows)
        logger.info(
            "Gate A complete (n=%d, anchor=%s): status=%s | freshness=%s | pledge=%s",
            len(out),
            expected_session_date,
            out["overall_status"].value_counts().to_dict(),
            out["freshness_status"].value_counts().to_dict(),
            out["pledge_status"].value_counts().to_dict(),
        )
        return out

    def _verify_ticker(
        self,
        *,
        ticker: str,
        fund: dict[str, Any],
        ohlcv: pd.DataFrame,
        run_date: str,
        expected_session_date: str,
        expected_bhavcopy_date: str,
        market_is_live: bool,
    ) -> dict[str, Any]:
        critical_issues: list[str] = []
        warnings: list[str] = []
        confidence = 100.0

        # ------------------------------------------------------------------
        # STEP 1: Single-source schema, trading-session & fundamental freshness
        # ------------------------------------------------------------------
        latest_price_date: str | None = None
        sessions_behind: int | None = None
        freshness_status = "MISSING_FEED"

        if ohlcv.empty:
            critical_issues.append("Step 1: Missing daily OHLCV history.")
            confidence -= 50.0
        else:
            latest_price_date = str(ohlcv["date"].iloc[-1])
            try:
                latest_dt = date.fromisoformat(latest_price_date[:10])
                expected_dt = date.fromisoformat(expected_session_date[:10])
                if latest_dt > expected_dt:
                    freshness_status = "FUTURE_DATE_ERROR"
                    sessions_behind = -1
                    critical_issues.append(
                        f"Step 1: Future/un-traded bar ({latest_price_date}) exceeds expected NSE session ({expected_session_date})."
                    )
                    confidence -= 40.0
                else:
                    sessions_behind = count_trading_sessions_between(
                        latest_dt, expected_dt, self.holidays_file
                    )
                    if sessions_behind >= self.cfg.stale_sessions_quarantine:
                        freshness_status = "STALE_BLOCKED"
                        critical_issues.append(
                            f"Step 1: Stale OHLCV — latest {latest_price_date} lags expected NSE session "
                            f"{expected_session_date} by {sessions_behind} trading session(s)."
                        )
                        confidence -= 45.0
                    elif sessions_behind >= self.cfg.stale_sessions_warn:
                        freshness_status = f"LAGGING_{sessions_behind}_SESSION"
                        warnings.append(
                            f"Step 1: OHLCV lags expected NSE session {expected_session_date} by "
                            f"{sessions_behind} trading session (latest: {latest_price_date})."
                        )
                        confidence -= 15.0
                    else:
                        freshness_status = "FRESH"
            except ValueError:
                freshness_status = "INVALID_DATE"
                critical_issues.append(f"Step 1: Unparseable latest OHLCV date '{latest_price_date}'.")
                confidence -= 40.0

            if len(ohlcv) < self.cfg.min_ohlcv_bars:
                warnings.append(
                    f"Step 1: Short OHLCV history ({len(ohlcv)} bars; recommended >= {self.cfg.min_ohlcv_bars})."
                )
                confidence -= 10.0

            if ohlcv["date"].duplicated().any():
                critical_issues.append("Step 1: Duplicate trading dates in OHLCV.")
                confidence -= 20.0

            bad_ohlc = (
                (ohlcv["low"] > ohlcv["high"])
                | (ohlcv["open"] > ohlcv["high"] * 1.0001)
                | (ohlcv["close"] > ohlcv["high"] * 1.0001)
                | (ohlcv["open"] < ohlcv["low"] * 0.9999)
                | (ohlcv["close"] < ohlcv["low"] * 0.9999)
                | (ohlcv["close"] <= 0)
            )
            bad_n = int(bad_ohlc.sum())
            if bad_n > 0:
                critical_issues.append(f"Step 1: Invalid OHLC bounds on {bad_n} bar(s).")
                confidence -= 40.0

            if (ohlcv["volume"] < 0).any():
                critical_issues.append("Step 1: Negative trading volume detected.")
                confidence -= 25.0

            deliv = ohlcv["delivery_pct"].dropna()
            if not deliv.empty and ((deliv < 0) | (deliv > 100)).any():
                warnings.append("Step 1: Out-of-range delivery % (<0 or >100).")
                confidence -= 8.0

            pct_chg = ohlcv["close"].pct_change().abs() * 100.0
            big_jumps = int((pct_chg > self.cfg.max_single_day_jump_pct).sum())
            if big_jumps > 0:
                warnings.append(
                    f"Step 1: {big_jumps} day(s) > {self.cfg.max_single_day_jump_pct:.0f}% 1-day move (verify corporate-action adjustment)."
                )
                confidence -= 6.0

        # Fundamental filing freshness (quarter-end date vs run_date)
        fund_age_days: int | None = None
        qtr_iso = fund.get("latest_quarter_date")
        if qtr_iso:
            try:
                fund_age_days = (date.fromisoformat(run_date[:10]) - date.fromisoformat(str(qtr_iso)[:10])).days
                if fund_age_days > self.cfg.max_fundamental_age_days_heavy:
                    warnings.append(
                        f"Step 1: Stale financial statements (latest quarter {fund.get('latest_quarter_label') or qtr_iso}, {fund_age_days}d old)."
                    )
                    confidence -= 12.0
                elif fund_age_days > self.cfg.max_fundamental_age_days_warn:
                    warnings.append(
                        f"Step 1: Financial quarter slightly aged ({fund.get('latest_quarter_label') or qtr_iso}, {fund_age_days}d old)."
                    )
                    confidence -= 5.0
            except ValueError:
                pass
        else:
            warnings.append("Step 1: Latest reported quarter date missing (cannot verify filing freshness).")
            confidence -= 4.0

        # Explicit promoter pledge status (no silent fail-open!)
        pledge_val = fund.get("promoter_pledge_pct")
        if not is_valid_number(pledge_val):
            pledge_status = "UNKNOWN"
            warnings.append("Step 1: Promoter pledging % unavailable (marked UNKNOWN — conservative governance penalty applied).")
            confidence -= 6.0
        elif float(pledge_val) > self.max_pledge_pct:
            pledge_status = "VERIFIED_HIGH"
        else:
            pledge_status = "VERIFIED_LOW"

        # Completeness & basic accounting checks
        populated = sum(1 for col in _CORE_FUNDAMENTAL_FIELDS if is_valid_number(fund.get(col)))
        completeness_pct = round((populated / len(_CORE_FUNDAMENTAL_FIELDS)) * 100.0, 1)
        if completeness_pct < self.cfg.min_fundamental_completeness_pct:
            critical_issues.append(
                f"Step 1: Core fundamental completeness too low ({completeness_pct:.1f}% < {self.cfg.min_fundamental_completeness_pct:.0f}%)."
            )
            confidence -= 35.0
        elif completeness_pct < 80.0:
            warnings.append(f"Step 1: Partial fundamental coverage ({completeness_pct:.1f}%).")
            confidence -= 8.0

        cmp_val = fund.get("cmp")
        mcap_val = fund.get("market_cap_cr")
        if not is_valid_number(cmp_val) or float(cmp_val) <= 0:
            critical_issues.append("Step 1: Missing or non-positive CMP.")
            confidence -= 30.0
        if not is_valid_number(mcap_val) or float(mcap_val) <= 0:
            warnings.append("Step 1: Missing or non-positive Market Cap.")
            confidence -= 10.0

        pe_val = fund.get("pe_ratio")
        if is_valid_number(pe_val) and float(pe_val) > self.cfg.extreme_pe_upper:
            warnings.append(f"Step 1: Extreme P/E outlier ({float(pe_val):.1f}x).")
            confidence -= 5.0
        roe_val = fund.get("roe")
        if is_valid_number(roe_val) and float(roe_val) > self.cfg.extreme_roe_upper:
            warnings.append(f"Step 1: Extreme ROE outlier ({float(roe_val):.1f}%).")
            confidence -= 4.0

        sh_parts = [
            fund.get("promoter_holding_pct"),
            fund.get("fii_dii_holding_pct"),
            fund.get("public_holding_pct"),
        ]
        if all(is_valid_number(x) for x in sh_parts):
            sh_sum = sum(float(x) for x in sh_parts)
            if abs(sh_sum - 100.0) > self.cfg.shareholding_sum_tolerance_pct:
                warnings.append(f"Step 1: Shareholding sums to {sh_sum:.1f}% (expected ~100%).")
                confidence -= 4.0

        step1_status = "FAIL" if critical_issues else ("WARN" if warnings else "PASS")

        # ------------------------------------------------------------------
        # STEP 2: NON-CIRCULAR Cross-Source Price & Ratio Triangulation
        # ------------------------------------------------------------------
        step2_critical: list[str] = []
        step2_warnings: list[str] = []
        price_drifts: list[float] = []
        volume_drift_pct: float | None = None
        has_independent_price_check = False

        warn_tol = self.cfg.price_drift_intraday_warn_pct if market_is_live else self.cfg.price_drift_eod_warn_pct
        quar_tol = self.cfg.price_drift_intraday_quarantine_pct if market_is_live else self.cfg.price_drift_eod_quarantine_pct

        prim_fam = vendor_family(fund.get("primary_price_source") or fund.get("source"))
        sec_fam = vendor_family(fund.get("secondary_source"))
        sec_cmp = fund.get("secondary_cmp")

        if is_valid_number(sec_cmp):
            if prim_fam == sec_fam and prim_fam != "unknown":
                step2_warnings.append(
                    f"Step 2: Secondary CMP shares primary vendor family ('{prim_fam}') — circular check ignored."
                )
                confidence -= 6.0
            else:
                has_independent_price_check = True
                d_sec = _pct_diff(cmp_val, sec_cmp)
                if d_sec is not None:
                    price_drifts.append(d_sec)
                    if d_sec > quar_tol:
                        step2_critical.append(
                            f"Step 2: Severe independent CMP mismatch vs {fund.get('secondary_source')} ({d_sec:.2f}% > {quar_tol:.1f}%)."
                        )
                        confidence -= 35.0
                    elif d_sec > warn_tol:
                        step2_warnings.append(
                            f"Step 2: Independent CMP drift vs {fund.get('secondary_source')} ({d_sec:.2f}% > {warn_tol:.1f}%)."
                        )
                        confidence -= 8.0

        # NSE Bhavcopy EOD cross-check (always independent of Yahoo Finance!)
        if not ohlcv.empty:
            nse_valid = ohlcv.dropna(subset=["nse_close"])
            if not nse_valid.empty:
                last_nse = nse_valid.iloc[-1]
                has_independent_price_check = True
                bhav_lag = count_trading_sessions_between(
                    str(last_nse["date"]), expected_bhavcopy_date, self.holidays_file
                )
                if bhav_lag >= 2:
                    step2_warnings.append(
                        f"Step 2: NSE Bhavcopy ({last_nse['date']}) lags expected EOD {expected_bhavcopy_date} by {bhav_lag} sessions."
                    )
                    confidence -= 5.0
                d_nse = _pct_diff(last_nse["close"], last_nse["nse_close"])
                if d_nse is not None:
                    price_drifts.append(d_nse)
                    if d_nse > quar_tol:
                        step2_critical.append(
                            f"Step 2: OHLCV close differs {d_nse:.2f}% from official NSE Bhavcopy (limit {quar_tol:.1f}%)."
                        )
                        confidence -= 30.0
                    elif d_nse > warn_tol:
                        step2_warnings.append(
                            f"Step 2: OHLCV close differs {d_nse:.2f}% from NSE Bhavcopy."
                        )
                        confidence -= 6.0
                if is_valid_number(last_nse.get("nse_volume")) and float(last_nse["nse_volume"]) > 0:
                    v_diff = _pct_diff(last_nse["volume"], last_nse["nse_volume"])
                    if v_diff is not None:
                        volume_drift_pct = round(v_diff, 2)
                        if v_diff > self.cfg.volume_drift_warn_pct:
                            step2_warnings.append(f"Step 2: Volume differs {v_diff:.1f}% vs NSE Bhavcopy.")
                            confidence -= 4.0

        if not has_independent_price_check:
            step2_warnings.append("Step 2: No independent secondary price feed available to triangulate CMP.")
            confidence -= 10.0

        for label, col_a, col_b in (
            ("Market Cap", "market_cap_cr", "secondary_mcap_cr"),
            ("P/E", "pe_ratio", "secondary_pe"),
            ("ROE", "roe", "secondary_roe"),
        ):
            diff = _pct_diff(fund.get(col_a), fund.get(col_b))
            if diff is not None and diff > self.cfg.ratio_drift_warn_pct:
                step2_warnings.append(f"Step 2: {label} differs {diff:.1f}% across sources.")
                confidence -= 4.0

        all_issues = critical_issues + step2_critical
        all_warnings = warnings + step2_warnings
        step2_status = "FAIL" if step2_critical else ("WARN" if step2_warnings else "PASS")
        overall = "QUARANTINED" if all_issues else ("WARN" if all_warnings else "VERIFIED")

        return {
            "run_date": run_date,
            "ticker": ticker,
            "step1_status": step1_status,
            "step2_status": step2_status,
            "overall_status": overall,
            "confidence_score": round(float(np.clip(confidence, 0.0, 100.0)), 1),
            "field_completeness_pct": completeness_pct,
            "expected_session_date": expected_session_date,
            "latest_price_date": latest_price_date,
            "sessions_behind": sessions_behind,
            "freshness_status": freshness_status,
            "fundamental_age_days": fund_age_days,
            "pledge_status": pledge_status,
            "independent_price_check": has_independent_price_check,
            "price_drift_pct": round(max(price_drifts), 2) if price_drifts else None,
            "volume_drift_pct": volume_drift_pct,
            "issues_json": json.dumps(all_issues),
            "warnings_json": json.dumps(all_warnings),
        }
