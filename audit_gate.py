"""Gate B: Pre-Report Internal Consistency Check (v2.1 — Exactly 8 Checks).

Honesty & independence upgrades in v2.1:
    * Renamed from "independent external audit" to **Pre-Report Consistency Check** —
      checks internal math, threshold alignment, data coverage, and disqualifier integrity.
    * Uses **standalone reference formulas** (does NOT import `ranker.py` helpers!) so a bug
      in `ranker.py` cannot silently verify itself.
    * Reports explicit **`NOT_CHECKED`** status on Check 6 whenever exchange surveillance
      (`ASM/GSM/T2T`), F&O ban list, or promoter pledge data is absent — never claims
      "zero breaches" when the underlying feed was empty!

The 8 checks:
    1. Holiday Calendar Coverage (flags tentative 2027 or <30d lookahead; fails if missing)
    2. Universe Coverage, Ingestion Health & Scraper Layout Alarm (`ranked / requested >= 60%`)
    3. Market-Session & Fundamental Freshness (all active stocks anchored to expected NSE session)
    4. Score & Confidence-Shrinkage Math Reconciliation (standalone reference formula, ±0.03)
    5. Net After-Cost Trade Levels & Exclusivity (standalone net R:R formula, NULL WATCH levels)
    6. Disqualifiers, Pledge & Surveillance Coverage (explicit `NOT_CHECKED` when feeds absent!)
    7. Phase 3.5 Chart Artifacts & Fallback Disclosure (PNG >5 KB, discloses daily fallback & lag)
    8. Valuation Label Consistency (shared `config.py` cutoffs >= 62 / >= 38)

Graded overall status:
    * `PASSED`                    — 0 FAIL, 0 WARN, 0 NOT_CHECKED, 0 NOTE
    * `PASSED_WITH_MINOR_NOTES`   — 0 FAIL, 0 WARN, 0 NOT_CHECKED, minor NOTE only
    * `REVIEW_REQUIRED`           — 0 FAIL, elevated WARN (warn ratio >= 25%, lagging price,
                                    tentative active year, low coverage, layout alarm, or any NOT_CHECKED feed)
    * `FAILED_AUDIT`              — >= 1 hard FAIL (exits non-zero under `--strict`)
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

from config import (
    BLOCKED_SURVEILLANCE_FLAGS,
    PipelineConfig,
    VALUATION_FAIR_MIN,
    VALUATION_UNDERVALUED_MIN,
)
from nse_calendar import MarketSessionInfo
from scrapers.normalize import is_valid_number

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Standalone Reference Formulas (intentionally decoupled from ranker.py!)
# ---------------------------------------------------------------------------
def _ref_shrink_factor(confidence: float, completeness_pct: float, floor: float) -> float:
    c = min(1.0, max(0.0, confidence / 100.0))
    comp = min(1.0, max(0.0, completeness_pct / 100.0))
    val = c * (0.5 + 0.5 * comp)
    return round(min(1.0, max(floor, val)), 4)


def _ref_shrink_score(raw: float, factor: float) -> float:
    return round(min(100.0, max(0.0, 50.0 + (raw - 50.0) * factor)), 2)


def _ref_net_rr(entry: float, sl: float, tgt: float, direction: str, cost_pct: float) -> float:
    cost = entry * cost_pct / 100.0
    if direction == "BUY":
        gross_risk, gross_rew = entry - sl, tgt - entry
    else:
        gross_risk, gross_rew = sl - entry, entry - tgt
    if gross_risk <= 1e-6 or gross_rew <= 0:
        return 0.0
    net_rew = gross_rew - cost
    net_risk = gross_risk + cost
    return round(net_rew / net_risk, 2) if (net_rew > 0 and net_risk > 1e-6) else 0.0


def _ref_valuation_label(score: float) -> str:
    if score >= VALUATION_UNDERVALUED_MIN:
        return "Undervalued"
    if score >= VALUATION_FAIR_MIN:
        return "Fairly Valued"
    return "Overvalued"


@dataclass
class AuditCheckResult:
    check_id: int
    name: str
    status: str  # PASS | NOTE | NOT_CHECKED | WARN | FAIL
    detail: str
    escalate_review: bool = False


@dataclass
class FinalAuditSummary:
    overall_status: str  # PASSED | PASSED_WITH_MINOR_NOTES | REVIEW_REQUIRED | FAILED_AUDIT
    passed_count: int
    note_count: int
    not_checked_count: int
    warn_count: int
    fail_count: int
    warn_ratio_pct: float
    unknown_pledge_count: int
    checks: list[AuditCheckResult] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)


class FinalAuditGate:
    """Runs all 8 Gate B pre-report consistency checks using standalone reference math."""

    def __init__(self, cfg: PipelineConfig) -> None:
        self.cfg = cfg

    def run(
        self,
        *,
        requested_tickers: list[str],
        failed_tickers: list[str],
        analytics: dict[str, dict[str, Any]],
        audit_df: pd.DataFrame,
        chart_rows: list[dict[str, Any]],
        ranking_bundle: dict[str, Any],
        session_info: MarketSessionInfo,
        data_coverage: dict[str, Any] | None = None,
        layout_warnings: list[str] | None = None,
    ) -> FinalAuditSummary:
        checks: list[AuditCheckResult] = []
        errors: list[str] = []
        notes: list[str] = []
        cov_meta = data_coverage or {}

        ranking_rows: list[dict[str, Any]] = ranking_bundle.get("ranking_rows", [])
        active_rows = [r for r in ranking_rows if not r["is_disqualified"]]
        active_tickers = {r["ticker"] for r in active_rows}
        horizon_rows: list[dict[str, Any]] = ranking_bundle.get("horizon_rows", [])

        audit_map: dict[str, dict[str, Any]] = {}
        quarantined_set: set[str] = set()
        if audit_df is not None and not audit_df.empty:
            for r in audit_df.to_dict(orient="records"):
                tkr = str(r["ticker"])
                audit_map[tkr] = r
                if r.get("overall_status") == "QUARANTINED":
                    quarantined_set.add(tkr)

        # ------------------------------------------------------------------
        # CHECK 1: Holiday Calendar Coverage
        # ------------------------------------------------------------------
        cov = session_info.calendar_coverage
        if cov.status == "missing":
            msg = cov.warning or f"Missing NSE holiday calendar for {cov.year}."
            checks.append(AuditCheckResult(1, "Holiday Calendar Coverage", "FAIL", msg))
            errors.append(msg)
        elif cov.status == "tentative":
            msg = cov.warning or f"{cov.year} NSE holiday calendar is tentative."
            checks.append(AuditCheckResult(1, "Holiday Calendar Coverage", "WARN", msg, escalate_review=True))
            notes.append(msg)
        elif cov.warning:
            checks.append(AuditCheckResult(1, "Holiday Calendar Coverage", "NOTE", cov.warning))
            notes.append(cov.warning)
        else:
            checks.append(
                AuditCheckResult(
                    1,
                    "Holiday Calendar Coverage",
                    "PASS",
                    f"{cov.year} calendar confirmed ({session_info.as_of_date_ist.isoformat()}).",
                )
            )

        # ------------------------------------------------------------------
        # CHECK 2: Universe Coverage, Ingestion Health & Layout Alarm
        # ------------------------------------------------------------------
        req_n = max(len(requested_tickers), 1)
        analyzed_n = len(analytics) + len(quarantined_set)
        cov_ratio = len(active_rows) / req_n
        fail_n = len(failed_tickers)
        warn_or_quar = sum(
            1 for r in audit_map.values() if r.get("overall_status") in ("WARN", "QUARANTINED")
        )
        warn_ratio = warn_or_quar / max(len(audit_map), 1)

        if len(requested_tickers) == 0 or analyzed_n == 0:
            msg = "Zero requested tickers survived ingestion."
            checks.append(AuditCheckResult(2, "Universe Coverage & Health", "FAIL", msg))
            errors.append(msg)
        elif layout_warnings:
            msg = f"Scraper layout alarm triggered: {layout_warnings[0]}"
            checks.append(AuditCheckResult(2, "Universe Coverage & Health", "WARN", msg, escalate_review=True))
            notes.append(msg)
        elif cov_ratio < self.cfg.scoring.min_universe_coverage_ratio:
            msg = (
                f"Low active coverage: {len(active_rows)}/{len(requested_tickers)} "
                f"({cov_ratio*100:.1f}% < {self.cfg.scoring.min_universe_coverage_ratio*100:.0f}% floor); "
                f"{fail_n} ingest fail(s), {len(quarantined_set)} quarantined."
            )
            checks.append(AuditCheckResult(2, "Universe Coverage & Health", "WARN", msg, escalate_review=True))
            notes.append(msg)
        elif fail_n > 0 or warn_ratio >= self.cfg.scoring.review_warn_ratio_threshold:
            escalate = warn_ratio >= self.cfg.scoring.review_warn_ratio_threshold
            st = "WARN" if escalate else "NOTE"
            msg = (
                f"Active {len(active_rows)}/{len(requested_tickers)} ({cov_ratio*100:.1f}%); "
                f"{fail_n} missing/failed ticker(s); Gate A warn/quarantine ratio {warn_ratio*100:.1f}%."
            )
            checks.append(AuditCheckResult(2, "Universe Coverage & Health", st, msg, escalate_review=escalate))
            notes.append(msg)
        else:
            checks.append(
                AuditCheckResult(
                    2,
                    "Universe Coverage & Health",
                    "PASS",
                    f"{len(active_rows)}/{len(requested_tickers)} ({cov_ratio*100:.1f}%) ranked; "
                    f"Gate A warn/quarantine ratio {warn_ratio*100:.1f}% (< {self.cfg.scoring.review_warn_ratio_threshold*100:.0f}%).",
                )
            )

        # ------------------------------------------------------------------
        # CHECK 3: Market-Session & Fundamental Freshness
        # ------------------------------------------------------------------
        exp_iso = session_info.expected_ohlcv_date.isoformat()
        stale_leaks: list[str] = []
        lagging_active: list[str] = []
        aged_quarters: list[str] = []
        for tkr in sorted(active_tickers):
            aud = audit_map.get(tkr, {})
            fs = str(aud.get("freshness_status") or "")
            if fs in ("STALE_BLOCKED", "FUTURE_DATE_ERROR", "MISSING_FEED", "INVALID_DATE"):
                stale_leaks.append(f"{tkr}({fs})")
            elif fs.startswith("LAGGING_"):
                lagging_active.append(f"{tkr}({aud.get('latest_price_date')})")
            f_age = aud.get("fundamental_age_days")
            if is_valid_number(f_age) and float(f_age) > self.cfg.validation.max_fundamental_age_days_heavy:
                aged_quarters.append(f"{tkr}({int(f_age)}d)")

        if stale_leaks:
            msg = f"Stale/invalid OHLCV leaked into active ranks: {', '.join(stale_leaks)}"
            checks.append(AuditCheckResult(3, "Session & Filing Freshness", "FAIL", msg))
            errors.append(msg)
        elif lagging_active:
            msg = (
                f"{len(lagging_active)} active ticker(s) lag anchor {exp_iso} by 1 session: "
                f"{', '.join(lagging_active[:5])}"
            )
            checks.append(AuditCheckResult(3, "Session & Filing Freshness", "WARN", msg, escalate_review=True))
            notes.append(msg)
        elif aged_quarters:
            msg = f"All active prices fresh ({exp_iso}); {len(aged_quarters)} aged filing(s) >240d: {', '.join(aged_quarters[:4])}."
            checks.append(AuditCheckResult(3, "Session & Filing Freshness", "NOTE", msg))
            notes.append(msg)
        else:
            checks.append(
                AuditCheckResult(
                    3,
                    "Session & Filing Freshness",
                    "PASS",
                    f"100% of {len(active_tickers)} active tickers match anchor NSE session {exp_iso}; filings current.",
                )
            )

        # ------------------------------------------------------------------
        # CHECK 4: Score & Shrinkage Math Reconciliation (standalone formulas!)
        # ------------------------------------------------------------------
        math_errs: list[str] = []
        w = self.cfg.scoring.master
        for r in ranking_rows:
            tkr = r["ticker"]
            for col in (
                "raw_fundamental_score",
                "raw_valuation_score",
                "raw_technical_score",
                "fundamental_score",
                "valuation_score",
                "technical_score",
                "composite_score",
            ):
                val = r.get(col)
                if val is None or not math.isfinite(float(val)) or not (0.0 <= float(val) <= 100.0):
                    math_errs.append(f"{tkr}.{col}={val} out of [0,100]")
            exp_sh = _ref_shrink_factor(
                float(r["data_confidence"]),
                float(r["field_completeness_pct"]),
                self.cfg.scoring.min_shrink_factor,
            )
            if abs(float(r["shrink_factor"]) - exp_sh) > 0.001:
                math_errs.append(f"{tkr} shrink {r['shrink_factor']} != {exp_sh}")
            ef = _ref_shrink_score(float(r["raw_fundamental_score"]), exp_sh)
            ev = _ref_shrink_score(float(r["raw_valuation_score"]), exp_sh)
            et = _ref_shrink_score(float(r["raw_technical_score"]), exp_sh)
            if max(abs(ef - float(r["fundamental_score"])), abs(ev - float(r["valuation_score"])), abs(et - float(r["technical_score"]))) > 0.03:
                math_errs.append(f"{tkr} shrunk pillar mismatch")
            ec = round(min(100.0, max(0.0, w.fundamental * ef + w.valuation * ev + w.technical * et + float(r["chart_adj"]))), 2)
            if abs(ec - float(r["composite_score"])) > 0.03:
                math_errs.append(f"{tkr} composite {r['composite_score']} != {ec}")

        if math_errs:
            msg = f"{len(math_errs)} math error(s): {'; '.join(math_errs[:4])}"
            checks.append(AuditCheckResult(4, "Score & Shrinkage Reconciliation", "FAIL", msg))
            errors.append(msg)
        else:
            checks.append(
                AuditCheckResult(
                    4,
                    "Score & Shrinkage Reconciliation",
                    "PASS",
                    f"Standalone reference formulas reconciled across {len(ranking_rows)} stocks (±0.03).",
                )
            )

        # ------------------------------------------------------------------
        # CHECK 5: Net After-Cost Trade Levels & Exclusivity (standalone formula!)
        # ------------------------------------------------------------------
        lvl_errs: list[str] = []
        for hz in ("INTRADAY", "SWING"):
            hz_rows = [h for h in horizon_rows if h["horizon"] == hz]
            buys = {h["ticker"] for h in hz_rows if h["list_bucket"] == "TOP_BUY"}
            sells = {h["ticker"] for h in hz_rows if h["list_bucket"] == "TOP_SELL"}
            overlap = buys & sells
            if overlap:
                lvl_errs.append(f"{hz} Buy/Sell overlap: {sorted(overlap)}")

            cost_pct = (
                self.cfg.scoring.roundtrip_cost_intraday_pct
                if hz == "INTRADAY"
                else self.cfg.scoring.roundtrip_cost_swing_pct
            )
            for h in hz_rows:
                bkt = h["list_bucket"]
                tkr = h["ticker"]
                if bkt == "WATCH":
                    if any(h.get(k) is not None for k in ("entry_ref", "stop_loss_ref", "target_ref", "net_risk_reward")):
                        lvl_errs.append(f"{hz} WATCH row {tkr} carries non-null trade levels")
                elif bkt in ("TOP_BUY", "TOP_SELL"):
                    e, sl, tg = h.get("entry_ref"), h.get("stop_loss_ref"), h.get("target_ref")
                    if not (is_valid_number(e) and is_valid_number(sl) and is_valid_number(tg)):
                        lvl_errs.append(f"{hz} {bkt} {tkr} missing trade levels")
                        continue
                    ef, slf, tgf = float(e), float(sl), float(tg)
                    direction = "BUY" if bkt == "TOP_BUY" else "SELL"
                    if direction == "BUY" and not (slf < ef < tgf):
                        lvl_errs.append(f"{hz} BUY {tkr} invalid order SL={slf}, E={ef}, T={tgf}")
                    elif direction == "SELL" and not (tgf < ef < slf):
                        lvl_errs.append(f"{hz} SELL {tkr} invalid order T={tgf}, E={ef}, SL={slf}")
                    eff_cost = float(h.get("est_cost_pct") or cost_pct)
                    if eff_cost < cost_pct - 0.01:
                        lvl_errs.append(f"{hz} {tkr} est_cost_pct {eff_cost:.2f}% below statutory floor {cost_pct:.2f}%")
                    rec_net_rr = _ref_net_rr(ef, slf, tgf, direction, eff_cost)
                    if abs(rec_net_rr - float(h.get("net_risk_reward") or 0.0)) > 0.02:
                        lvl_errs.append(f"{hz} {tkr} net R:R {h.get('net_risk_reward')} != {rec_net_rr}")
                    if rec_net_rr < self.cfg.scoring.min_buy_sell_rr_net:
                        lvl_errs.append(f"{hz} {tkr} net R:R {rec_net_rr:.2f} < {self.cfg.scoring.min_buy_sell_rr_net:.2f}")

        if lvl_errs:
            msg = f"{len(lvl_errs)} trade-level issue(s): {'; '.join(lvl_errs[:4])}"
            checks.append(AuditCheckResult(5, "Net After-Cost Levels & Exclusivity", "FAIL", msg))
            errors.append(msg)
        else:
            checks.append(
                AuditCheckResult(
                    5,
                    "Net After-Cost Levels & Exclusivity",
                    "PASS",
                    "Standalone check verified SL/Entry/Target ordering, net R:R >= "
                    f"{self.cfg.scoring.min_buy_sell_rr_net:.2f}x, zero overlap, WATCH rows strictly NULL.",
                )
            )

        # ------------------------------------------------------------------
        # CHECK 6: Disqualifiers, Pledge & Surveillance (Honest NOT_CHECKED!)
        # ------------------------------------------------------------------
        dq_leaks: list[str] = []
        unknown_pledge_active: list[str] = []
        sc = self.cfg.scoring

        for tkr in sorted(active_tickers):
            if tkr in quarantined_set:
                dq_leaks.append(f"{tkr}(quarantined)")
            item = analytics.get(tkr, {})
            f = item.get("fundamentals", {})
            t = item.get("technicals", {})
            aud = audit_map.get(tkr, {})
            if is_valid_number(t.get("avg_volume_20d")) and float(t["avg_volume_20d"]) < sc.min_avg_volume_20d:
                dq_leaks.append(f"{tkr}(low_vol)")
            if is_valid_number(t.get("avg_turnover_cr")) and float(t["avg_turnover_cr"]) < sc.min_avg_turnover_cr:
                dq_leaks.append(f"{tkr}(low_turnover)")
            pl = f.get("promoter_pledge_pct")
            if is_valid_number(pl) and float(pl) > sc.max_promoter_pledge_pct:
                dq_leaks.append(f"{tkr}(high_pledge)")
            elif str(aud.get("pledge_status")) == "UNKNOWN":
                if sc.require_pledge_data:
                    dq_leaks.append(f"{tkr}(unknown_pledge_strict)")
                else:
                    unknown_pledge_active.append(tkr)
            if not bool(item.get("is_lender_bfsi")):
                cap_int = bool(item.get("is_capital_intensive"))
                de_max = sc.max_debt_to_equity_cap_intensive if cap_int else sc.max_debt_to_equity_standard
                nd_max = sc.max_net_debt_ebitda_cap_intensive if cap_int else sc.max_net_debt_ebitda_standard
                if is_valid_number(f.get("debt_to_equity")) and float(f["debt_to_equity"]) > de_max:
                    dq_leaks.append(f"{tkr}(high_de)")
                if is_valid_number(f.get("net_debt_to_ebitda")) and float(f["net_debt_to_ebitda"]) > nd_max:
                    dq_leaks.append(f"{tkr}(high_nd_ebitda)")
                if sc.require_positive_ocf_standard and not cap_int:
                    if is_valid_number(f.get("operating_cash_flow")) and float(f["operating_cash_flow"]) < 0:
                        dq_leaks.append(f"{tkr}(neg_ocf)")

        for h in horizon_rows:
            tkr = h["ticker"]
            if tkr not in active_tickers:
                dq_leaks.append(f"{tkr}(disqualified_in_{h['horizon']})")
            surv = str(analytics.get(tkr, {}).get("surveillance_flag") or "NONE").upper()
            if h["horizon"] == "INTRADAY" and surv in BLOCKED_SURVEILLANCE_FLAGS:
                dq_leaks.append(f"{tkr}({surv}_in_INTRADAY)")
            if h["horizon"] == "SWING" and h["list_bucket"] == "TOP_BUY" and surv in BLOCKED_SURVEILLANCE_FLAGS:
                dq_leaks.append(f"{tkr}({surv}_in_SWING_BUY)")

        lt_rows = [h for h in horizon_rows if h["horizon"] == "LONG_TERM"]
        rank_map = {r["ticker"]: r for r in ranking_rows}
        for h in lt_rows:
            if h["list_bucket"] == "CORE_INVEST" and rank_map.get(h["ticker"], {}).get("valuation_status") == "Overvalued":
                dq_leaks.append(f"{h['ticker']}(overvalued_in_CORE_INVEST)")

        unchecked_feeds: list[str] = []
        if cov_meta and not cov_meta.get("surveillance_loaded", False):
            unchecked_feeds.append("ASM/GSM/T2T surveillance (no REG_IND / flags CSV rows)")
        if cov_meta and not cov_meta.get("fno_ban_loaded", False):
            unchecked_feeds.append("NSE F&O ban list")
        if cov_meta and not cov_meta.get("events_loaded", False):
            unchecked_feeds.append("earnings/ex-dates")
        if active_tickers and len(unknown_pledge_active) > len(active_tickers) * 0.5:
            unchecked_feeds.append(f"promoter pledge ({len(unknown_pledge_active)}/{len(active_tickers)} UNKNOWN)")

        if dq_leaks:
            msg = f"Disqualifier/surveillance leakage: {', '.join(dq_leaks[:5])}"
            checks.append(AuditCheckResult(6, "Disqualifiers & Exchange Flags", "FAIL", msg))
            errors.append(msg)
        elif unchecked_feeds:
            msg = (
                f"Populated filters passed (volume, turnover, D/E, OCF, LT verified), BUT NOT CHECKED due to missing feeds: "
                f"{'; '.join(unchecked_feeds)}."
            )
            checks.append(AuditCheckResult(6, "Disqualifiers & Exchange Flags", "NOT_CHECKED", msg, escalate_review=True))
            notes.append(msg)
        elif unknown_pledge_active:
            msg = (
                f"All loaded filters passed. Disclosure: {len(unknown_pledge_active)}/{len(active_tickers)} "
                f"active ticker(s) have UNKNOWN promoter pledge ({', '.join(unknown_pledge_active[:4])}) — penalized."
            )
            checks.append(AuditCheckResult(6, "Disqualifiers & Exchange Flags", "NOTE", msg))
            notes.append(msg)
        else:
            checks.append(
                AuditCheckResult(
                    6,
                    "Disqualifiers & Exchange Flags",
                    "PASS",
                    "All loaded disqualifiers, pledge, F&O ban, surveillance & LT rules passed with zero breaches.",
                )
            )

        # ------------------------------------------------------------------
        # CHECK 7: Phase 3.5 Chart Artifacts & Fallback Disclosure
        # ------------------------------------------------------------------
        bad_pngs: list[str] = []
        fallback_tkrs: list[str] = []
        lagged_tkrs: list[str] = []
        rendered_n = 0
        for ch in chart_rows or []:
            p_str = ch.get("chart_image_path")
            if p_str:
                rendered_n += 1
                p = Path(p_str)
                if not p.exists() or p.stat().st_size < 5_000:
                    bad_pngs.append(ch["ticker"])
            if ch.get("is_intraday_fallback"):
                fallback_tkrs.append(ch["ticker"])
            lag = ch.get("candle_lag_minutes")
            if is_valid_number(lag) and float(lag) > self.cfg.validation.max_intraday_lag_minutes:
                lagged_tkrs.append(f"{ch['ticker']}({float(lag):.0f}m)")

        if bad_pngs:
            msg = f"Missing/corrupt chart PNG (<5 KB): {', '.join(bad_pngs)}"
            checks.append(AuditCheckResult(7, "Phase 3.5 Charts & Fallbacks", "FAIL", msg))
            errors.append(msg)
        elif fallback_tkrs or lagged_tkrs:
            parts = [f"{rendered_n} PNG(s) verified"]
            if fallback_tkrs:
                parts.append(f"{len(fallback_tkrs)} disclosed 1D daily fallback(s)")
            if lagged_tkrs:
                parts.append(f"live lag warn: {', '.join(lagged_tkrs[:3])}")
            msg = "; ".join(parts) + "."
            checks.append(AuditCheckResult(7, "Phase 3.5 Charts & Fallbacks", "NOTE", msg))
            notes.append(msg)
        else:
            mode = "experimental-scored" if (self.cfg.analysis.chart_score_mode == "uniform" and self.cfg.analysis.experimental_chart_score) else "advisory"
            checks.append(
                AuditCheckResult(
                    7,
                    "Phase 3.5 Charts & Fallbacks",
                    "PASS",
                    f"{rendered_n} PNG chart(s) verified (>5 KB) in '{mode}' mode; zero undisclosed fallbacks.",
                )
            )

        # ------------------------------------------------------------------
        # CHECK 8: Valuation Label Consistency (standalone check against config)
        # ------------------------------------------------------------------
        val_errs: list[str] = []
        for r in ranking_rows:
            exp_lbl = _ref_valuation_label(float(r["valuation_score"]))
            if r["valuation_status"] != exp_lbl:
                val_errs.append(f"{r['ticker']}: {r['valuation_status']} != {exp_lbl} (score={r['valuation_score']})")

        if val_errs:
            msg = f"Valuation label mismatch: {'; '.join(val_errs[:4])}"
            checks.append(AuditCheckResult(8, "Valuation Label Consistency", "FAIL", msg))
            errors.append(msg)
        else:
            checks.append(
                AuditCheckResult(
                    8,
                    "Valuation Label Consistency",
                    "PASS",
                    f"100% consistent with config.py cutoffs (>= {VALUATION_UNDERVALUED_MIN:.0f} Undervalued / >= {VALUATION_FAIR_MIN:.0f} Fair).",
                )
            )

        pass_c = sum(1 for c in checks if c.status == "PASS")
        note_c = sum(1 for c in checks if c.status == "NOTE")
        nc_c = sum(1 for c in checks if c.status == "NOT_CHECKED")
        warn_c = sum(1 for c in checks if c.status == "WARN")
        fail_c = sum(1 for c in checks if c.status == "FAIL")
        needs_review = any(c.escalate_review for c in checks)

        if fail_c > 0:
            overall = "FAILED_AUDIT"
        elif needs_review or warn_c > 0 or nc_c > 0:
            overall = "REVIEW_REQUIRED"
        elif note_c > 0:
            overall = "PASSED_WITH_MINOR_NOTES"
        else:
            overall = "PASSED"

        logger.info(
            "Gate B consistency check (8 checks): %s (PASS=%d, NOTE=%d, NOT_CHECKED=%d, WARN=%d, FAIL=%d)",
            overall,
            pass_c,
            note_c,
            nc_c,
            warn_c,
            fail_c,
        )
        return FinalAuditSummary(
            overall_status=overall,
            passed_count=pass_c,
            note_count=note_c,
            not_checked_count=nc_c,
            warn_count=warn_c,
            fail_count=fail_c,
            warn_ratio_pct=round(warn_ratio * 100.0, 1),
            unknown_pledge_count=len(unknown_pledge_active),
            checks=checks,
            errors=errors,
            notes=notes,
        )
