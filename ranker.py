"""Phase 4: Confidence-Shrunk Composite Scoring, Sector Caps & Horizon Ranking (v2.0).

Key fixes & upgrades in v2.0:
    * Strictly scoped to current run's `analytics` and `audit_df` (no stale DB bleed).
    * Confidence shrinkage toward 50.0 neutral so partial/low-confidence stocks cannot top ranks.
    * Sector-aware hard disqualifiers:
        - `LENDER_BFSI` exempt from industrial D/E; `FEE_BASED_FIN` (AMCs/exchanges/brokers) NOT exempt!
        - `CAPITAL_INTENSIVE` sectors get higher D/E (`3.5x`) and Net Debt/EBITDA (`5.5x`) ceilings.
        - Liquidity checked on BOTH `avg_volume_20d` AND `avg_turnover_cr`.
        - Operating cash flow check for standard non-lenders.
        - Missing promoter pledge fails closed when `--require-pledge-data` is set; otherwise flagged `UNKNOWN`.
        - `ASM_1`/`ASM_2`/`GSM`/`T2T` surveillance stocks are hard-blocked from Intraday MIS trades.
    * Uniform vs. Advisory Phase 3.5 `chart_adj`: applied ONLY when `applied_to_score=True`
      (`--chart-all` uniform mode: Intraday 1.0x, Swing 0.5x, Master 0.5x); zero asymmetric rank bias!
    * Dedicated Intraday technical score (PDH/PDL breakout, opening gap %, 14D range %, volume, EMA20/RSI).
    * S/R-aware, NET after-cost trade levels (deducts Indian round-trip STT/brokerage/slippage);
      rejects trades whose `net_risk_reward < min_buy_sell_rr_net` (non-vacuous!).
    * `WATCH` / `HOLD` rows receive `NULL` (`None`) trade levels — never fake BUY stops/targets.
    * ZERO forced Sell quota backfill: emits 0 sells (`NO TRADE TODAY`) when no stock is genuinely bearish.
    * Anti-oversold guard (`sell_rsi_min <= RSI <= sell_rsi_max`) and explicit F&O shortability badges.
    * Market-regime conviction shift (`buy_score_adj`) and risk-budget `size_multiplier` applied to `qty_per_1l`.
    * Sector concentration cap (`max_per_sector_top_n = 3`) in diversified Master Top N.
"""

from __future__ import annotations

import logging
import math
from datetime import date
from typing import Any

import numpy as np
import pandas as pd

from analyzer import MarketRegime, classify_valuation_status, linear_scale
from config import BLOCKED_SURVEILLANCE_FLAGS, ScoringConfig
from costs import compute_almgren_chriss_cost
from db import DatabaseManager
from scrapers.normalize import is_valid_number

logger = logging.getLogger(__name__)


def compute_shrink_factor(
    confidence: float,
    completeness_pct: float,
    min_shrink: float = 0.35,
) -> float:
    """Compute [min_shrink, 1.0] shrinkage multiplier toward neutral 50.0."""
    c_ratio = float(np.clip(confidence / 100.0, 0.0, 1.0))
    comp_ratio = float(np.clip(completeness_pct / 100.0, 0.0, 1.0))
    raw = c_ratio * (0.5 + 0.5 * comp_ratio)
    return round(float(np.clip(raw, min_shrink, 1.0)), 4)


def shrink_to_neutral(raw_score: float, shrink_factor: float) -> float:
    """Pull a 0–100 score toward 50.0 proportional to data confidence & completeness."""
    return round(float(np.clip(50.0 + (raw_score - 50.0) * shrink_factor, 0.0, 100.0)), 2)


def _calibrate_scores(values: list[float]) -> list[float]:
    """Stretch a cross-section onto 0–100 (best=100, weakest=0), preserving order & relative gaps.

    Monotonic, so ranks/predictions are unchanged — it only removes the
    compression that capped every score near ~60. Returns the input unchanged
    when there are <3 values or <5 pts of spread (no discrimination to claim).
    """
    if len(values) < 3:
        return list(values)
    lo, hi = float(min(values)), float(max(values))
    if hi - lo < 5.0:
        return list(values)
    return [round(float(np.clip((v - lo) / (hi - lo) * 100.0, 0.0, 100.0)), 2) for v in values]


def compute_event_risk_flag(
    item: dict[str, Any],
    run_date: str,
    window_days: int = 5,
) -> str | None:
    """Flag upcoming earnings or ex-corporate-action dates within `window_days` calendar days."""
    try:
        ref = date.fromisoformat(run_date[:10])
    except ValueError:
        return None
    flags: list[str] = []
    for key, label in (("next_earnings_date", "Earnings"), ("ex_corp_action_date", "Ex-Date")):
        raw = item.get(key)
        if not raw:
            continue
        try:
            ev_dt = date.fromisoformat(str(raw)[:10])
            delta = (ev_dt - ref).days
            if 0 <= delta <= window_days:
                note = f" ({item.get('corp_action_note')})" if (key == "ex_corp_action_date" and item.get("corp_action_note")) else ""
                flags.append(f"{label} in {delta}d ({ev_dt.isoformat()}){note}")
        except ValueError:
            continue
    return " | ".join(flags) if flags else None


def compute_net_risk_reward(
    *,
    entry: float,
    stop_loss: float,
    target: float,
    direction: str,
    cost_pct: float,
) -> tuple[float, float, float]:
    """Return `(gross_rr, net_rr, net_risk_inr)` accounting for round-trip trading costs.

    Conservative convention: round-trip cost `entry * cost_pct / 100` reduces profit on
    a target hit AND increases loss on a stop-loss hit.
    """
    cost_inr = entry * (cost_pct / 100.0)
    if direction == "BUY":
        gross_risk = entry - stop_loss
        gross_reward = target - entry
    else:
        gross_risk = stop_loss - entry
        gross_reward = entry - target

    if gross_risk <= 1e-6 or gross_reward <= 0:
        return 0.0, 0.0, max(gross_risk + cost_inr, 0.01)

    gross_rr = round(gross_reward / gross_risk, 2)
    net_reward = gross_reward - cost_inr
    net_risk = gross_risk + cost_inr
    if net_reward <= 0 or net_risk <= 1e-6:
        return gross_rr, 0.0, max(net_risk, 0.01)
    return gross_rr, round(net_reward / net_risk, 2), net_risk


def _build_trade_levels(
    *,
    cmp_val: float,
    atr: float,
    support: float | None,
    resistance: float | None,
    direction: str,
    stop_mult: float,
    target_mult: float,
    cost_pct: float,
    ref_capital_inr: float,
    risk_per_trade_pct: float,
    size_multiplier: float,
) -> dict[str, Any]:
    """Build S/R-aware, net-of-cost trade levels WITHOUT artificially inflating targets!"""
    entry = round(float(cmp_val), 2)
    atr_safe = max(float(atr), entry * 0.004)
    raw_stop_dist = atr_safe * stop_mult
    raw_tgt_dist = atr_safe * target_mult

    if direction == "BUY":
        sl_atr = entry - raw_stop_dist
        sl = sl_atr
        if is_valid_number(support):
            sup_dist = entry - float(support)
            if 0.65 * raw_stop_dist <= sup_dist <= 1.25 * raw_stop_dist:
                sl = float(support) - 0.05 * atr_safe
        sl = round(max(0.05, min(sl, entry - max(0.05, entry * 0.002))), 2)

        tgt_atr = entry + raw_tgt_dist
        tgt = tgt_atr
        # Respect genuine overhead resistance when it sits meaningfully above CMP but inside ATR reach
        if is_valid_number(resistance):
            res_f = float(resistance)
            if entry * 1.015 < res_f < tgt_atr and (res_f - entry) >= 0.65 * raw_tgt_dist:
                tgt = res_f
        tgt = round(max(tgt, entry + max(0.05, entry * 0.002)), 2)
    else:
        sl_atr = entry + raw_stop_dist
        sl = sl_atr
        if is_valid_number(resistance):
            res_dist = float(resistance) - entry
            if 0.65 * raw_stop_dist <= res_dist <= 1.25 * raw_stop_dist:
                sl = float(resistance) + 0.05 * atr_safe
        sl = round(max(sl, entry + max(0.05, entry * 0.002)), 2)

        tgt_atr = max(0.05, entry - raw_tgt_dist)
        tgt = tgt_atr
        if is_valid_number(support):
            sup_f = float(support)
            if tgt_atr < sup_f < entry * 0.985 and (entry - sup_f) >= 0.65 * raw_tgt_dist:
                tgt = sup_f
        tgt = round(max(0.05, min(tgt, entry - max(0.05, entry * 0.002))), 2)

    gross_rr, net_rr, net_risk = compute_net_risk_reward(
        entry=entry,
        stop_loss=sl,
        target=tgt,
        direction=direction,
        cost_pct=cost_pct,
    )
    risk_budget = ref_capital_inr * (risk_per_trade_pct / 100.0) * size_multiplier
    max_shares_cap = math.floor(ref_capital_inr / max(entry, 0.01))
    qty = int(max(0, min(math.floor(risk_budget / max(net_risk, 0.01)), max_shares_cap)))

    return {
        "entry_ref": entry,
        "stop_loss_ref": sl,
        "target_ref": tgt,
        "gross_risk_reward": gross_rr,
        "est_cost_pct": round(cost_pct, 2),
        "net_risk_reward": net_rr,
        "qty_per_1l": qty,
    }


def _dynamic_roundtrip_cost_pct(
    segment: str,
    tech: dict[str, Any],
    order_value_inr: float,
    fallback_pct: float,
) -> float:
    """Per-stock Almgren-Chriss + Corwin-Schultz + Indian statutory round-trip cost (%)."""
    cb = compute_almgren_chriss_cost(
        segment=segment,
        order_value_inr=order_value_inr,
        avg_daily_turnover_cr=tech.get("avg_turnover_cr"),
        annual_vol_pct=tech.get("yang_zhang_vol_pct"),
        corwin_schultz_bps=tech.get("corwin_schultz_bps"),
    )
    return round(max(fallback_pct, cb.total_roundtrip_pct), 2)


def _null_trade_levels() -> dict[str, Any]:
    return {
        "entry_ref": None,
        "stop_loss_ref": None,
        "target_ref": None,
        "gross_risk_reward": None,
        "est_cost_pct": None,
        "net_risk_reward": None,
        "qty_per_1l": None,
    }


def _score_intraday_technical(tech: dict[str, Any]) -> float:
    """Dedicated intraday setup score (PDH/PDL position, opening gap %, 14D range %, volume, EMA20/RSI)."""
    cmp_v = tech.get("cmp")
    pdh = tech.get("prev_day_high")
    pdl = tech.get("prev_day_low")
    ema20 = tech.get("ema_20")
    rsi = tech.get("rsi_14")
    macd_h = tech.get("macd_hist")
    gap_pct = tech.get("gap_pct")
    rng_14 = tech.get("intraday_range_14d_pct")
    vr = tech.get("volume_ratio")

    # 1. PDH/PDL range placement — full 0-100 range (breakout above PDH = 100)
    pos_score = 50.0
    if is_valid_number(cmp_v) and is_valid_number(pdh) and is_valid_number(pdl):
        c, h, l = float(cmp_v), float(pdh), float(pdl)
        if c > h:
            pos_score = 100.0
        elif c < l:
            pos_score = 5.0
        elif h > l:
            pos_score = float(np.clip(15.0 + ((c - l) / (h - l)) * 85.0, 15.0, 100.0))

    # 2. Short-term directional impulse: EMA20 distance + RSI14 + MACD hist (30%)
    # Missing indicator (short history) scores neutral 50 — never penalized as bearish.
    e20_s = 50.0
    if is_valid_number(cmp_v) and is_valid_number(ema20) and float(ema20) > 0:
        scaled = linear_scale((float(cmp_v) - float(ema20)) / float(ema20) * 100.0, -2.0, 2.0)
        e20_s = scaled if scaled is not None else 50.0
    rsi_v = 50.0
    if is_valid_number(rsi):
        # Peak at RSI 62 (strong but not exhausted); fades symmetrically, extra fade >80
        rsi_v = float(np.clip(100.0 - abs(float(rsi) - 62.0) * 2.4, 0.0, 100.0))
        if float(rsi) > 80.0:
            rsi_v *= 0.7
    mh_s = 50.0
    if is_valid_number(macd_h) and is_valid_number(cmp_v) and float(cmp_v) > 0:
        scaled = linear_scale(float(macd_h) / float(cmp_v) * 100.0, -0.4, 0.4)
        mh_s = scaled if scaled is not None else 50.0
    impulse = 0.40 * e20_s + 0.35 * rsi_v + 0.25 * mh_s

    # 3. Relative volume aligned with directional bias (20%) — explicit `is not None`!
    vol_s = 50.0
    if is_valid_number(vr):
        sc = linear_scale(float(vr), 0.7, 2.2, invert=(impulse < 50.0))
        vol_s = sc if sc is not None else 50.0

    # 4. Controlled opening gap (10%)
    gap_s = 50.0
    if is_valid_number(gap_pct):
        g = float(gap_pct)
        if 0.15 <= g <= 1.6:
            gap_s = 100.0
        elif -1.6 <= g <= -0.15:
            gap_s = 25.0
        elif g > 2.8:
            gap_s = 40.0  # Gap-up exhaustion risk
        elif g < -2.8:
            gap_s = 35.0  # Gap-down capitulation risk

    # 5. Tradable daily range & Microstructure alpha (OFI + Corwin-Schultz spread + OU reversion)
    rng_sc = linear_scale(rng_14, 0.9, 3.6)
    rng_s = rng_sc if rng_sc is not None else 50.0
    if is_valid_number(rng_14) and float(rng_14) > 5.0:
        rng_s = 55.0  # Excessively wild whipsaw

    ofi_s = linear_scale(tech.get("ofi_proxy"), -0.55, 0.55)
    cs_s = linear_scale(tech.get("corwin_schultz_bps"), 8.0, 120.0, invert=True)
    ou_hl = tech.get("ou_half_life_days")
    ou_z = tech.get("ou_zscore")
    ou_s = 50.0
    if is_valid_number(ou_hl) and is_valid_number(ou_z) and 2.0 <= float(ou_hl) <= 25.0:
        # Mean-reverting regime: negative OU z-score -> oversold bounce (+), positive -> stretch (-)
        ou_scaled = linear_scale(-float(ou_z), -2.0, 2.0)
        ou_s = ou_scaled if ou_scaled is not None else 50.0
    micro_parts = [(ofi_s, 0.45), (cs_s, 0.30), (ou_s, 0.25)]
    m_num = sum(v * w for v, w in micro_parts if v is not None)
    m_den = sum(w for v, w in micro_parts if v is not None)
    micro_s = (m_num / m_den) if m_den > 0 else 50.0

    # 6. Pro-Desk Intraday Suite (ADX/+DI/-DI, Supertrend, VWAP Z-Score, TTM Squeeze / Narrow CPR)
    st_dir = tech.get("supertrend_dir")
    st_s = 100.0 if st_dir == "BULLISH" else (0.0 if st_dir == "BEARISH" else None)
    adx_v = tech.get("adx_14")
    pdi = tech.get("plus_di_14")
    mdi = tech.get("minus_di_14")
    adx_s = None
    if is_valid_number(adx_v) and is_valid_number(pdi) and is_valid_number(mdi):
        if float(adx_v) >= 25.0:
            adx_s = 100.0 if float(pdi) > float(mdi) else 0.0
        else:
            adx_s = 50.0
    vwap_s = linear_scale(tech.get("vwap_zscore"), -2.0, 2.0)
    sq_bonus = 4.0 if (tech.get("ttm_squeeze_status") == "SQUEEZE_FIRED" or tech.get("is_narrow_cpr")) else 0.0
    pro_parts = [(st_s, 0.40), (adx_s, 0.35), (vwap_s, 0.25)]
    p_num = sum(v * w for v, w in pro_parts if v is not None)
    p_den = sum(w for v, w in pro_parts if v is not None)
    pro_s = float(np.clip((p_num / p_den) + (sq_bonus if impulse >= 50.0 else -sq_bonus), 0.0, 100.0)) if p_den > 0 else 50.0

    raw = 0.22 * pos_score + 0.22 * impulse + 0.16 * vol_s + 0.07 * gap_s + 0.07 * rng_s + 0.12 * micro_s + 0.14 * pro_s
    return round(float(np.clip(raw, 0.0, 100.0)), 2)


def _check_disqualifiers(
    item: dict[str, Any],
    pledge_status: str,
    cfg: ScoringConfig,
) -> list[str]:
    """Evaluate all hard disqualifiers with sector-aware debt ceilings & non-exempt fee financials."""
    reasons: list[str] = []
    f = item["fundamentals"]
    t = item["technicals"]
    is_lender = bool(item.get("is_lender_bfsi"))
    is_cap_int = bool(item.get("is_capital_intensive"))

    avg_vol = t.get("avg_volume_20d")
    if is_valid_number(avg_vol) and float(avg_vol) < cfg.min_avg_volume_20d:
        reasons.append(f"Low volume ({float(avg_vol):,.0f} < {cfg.min_avg_volume_20d:,.0f})")

    avg_to = t.get("avg_turnover_cr")
    if is_valid_number(avg_to) and float(avg_to) < cfg.min_avg_turnover_cr:
        reasons.append(f"Low turnover (₹{float(avg_to):.2f} Cr < ₹{cfg.min_avg_turnover_cr:.1f} Cr)")

    pledge = f.get("promoter_pledge_pct")
    if is_valid_number(pledge) and float(pledge) > cfg.max_promoter_pledge_pct:
        reasons.append(f"High promoter pledge ({float(pledge):.1f}% > {cfg.max_promoter_pledge_pct:.0f}%)")
    elif pledge_status == "UNKNOWN" and cfg.require_pledge_data:
        reasons.append("Missing promoter pledge (--require-pledge-data fail-closed)")

    # Leverage disqualifiers: ONLY LENDER_BFSI exempted — FEE_BASED_FIN (AMCs/brokers/exchanges) NOT exempted!
    if not is_lender:
        de_max = cfg.max_debt_to_equity_cap_intensive if is_cap_int else cfg.max_debt_to_equity_standard
        nd_max = cfg.max_net_debt_ebitda_cap_intensive if is_cap_int else cfg.max_net_debt_ebitda_standard
        de = f.get("debt_to_equity")
        if is_valid_number(de) and float(de) > de_max:
            tag = "cap-intensive" if is_cap_int else ("fee-based fin" if item.get("fin_type") == "FEE_BASED_FIN" else "standard")
            reasons.append(f"High D/E ({float(de):.2f}x > {de_max:.1f}x {tag})")
        nd = f.get("net_debt_to_ebitda")
        if is_valid_number(nd) and float(nd) > nd_max:
            reasons.append(f"High Net Debt/EBITDA ({float(nd):.2f}x > {nd_max:.1f}x)")
        ic = f.get("interest_coverage")
        if is_valid_number(ic) and float(ic) < cfg.min_interest_coverage_non_bfsi:
            reasons.append(f"Weak interest coverage ({float(ic):.2f}x < {cfg.min_interest_coverage_non_bfsi:.1f}x)")

        if cfg.require_positive_ocf_standard and not is_cap_int:
            ocf = f.get("operating_cash_flow")
            if is_valid_number(ocf) and float(ocf) < 0:
                reasons.append(f"Negative operating cash flow (₹{float(ocf):,.0f} Cr)")

    return reasons


def _fno_sell_badge(
    item: dict[str, Any],
    *,
    lot_size: int | None = None,
    entry_price: float = 0.0,
    margin_pct: float = 22.0,
) -> tuple[str, str, bool]:
    """Return `(fno_note, short_note, can_short_overnight)` for Swing SELL candidates."""
    is_fno = item.get("is_fno_eligible")
    in_ban = bool(item.get("in_fno_ban"))
    if in_ban:
        return (
            "F&O BAN — Exit Long Only",
            "NSE F&O ban active — no fresh short positions allowed; exit/avoid if held.",
            False,
        )
    if is_fno is True:
        if lot_size and lot_size > 0 and entry_price > 0:
            notional_l = (entry_price * lot_size) / 100_000.0
            margin_l = notional_l * (margin_pct / 100.0)
            return (
                f"F&O Short (Lot {lot_size:,} · ~₹{margin_l:.1f}L margin)",
                (
                    f"NSE overnight short requires F&O lot ({lot_size:,} shares, notional ₹{notional_l:.2f}L, "
                    f"est. {margin_pct:.0f}% SPAN+exposure margin ~₹{margin_l:.2f}L); cash CNC cannot carry overnight shorts."
                ),
                True,
            )
        return (
            "F&O Eligible (Verify Lot)",
            "Eligible for multi-day short via NSE F&O futures/options; cash segment cannot carry short overnight.",
            True,
        )
    if is_fno is False:
        return (
            "Cash Only — Exit Long Only",
            "Not F&O eligible — cannot short overnight on NSE; treat strictly as Exit/Avoid if held.",
            False,
        )
    return (
        "F&O Unverified — Exit Long Only",
        "Verify NSE F&O eligibility & lot size before initiating multi-day short; otherwise Exit/Avoid.",
        False,
    )


class RankingEngine:
    """Phase 4 scorer producing Master, Intraday, Swing, and Long-Term rankings."""

    def __init__(self, cfg: ScoringConfig, db: DatabaseManager) -> None:
        self.cfg = cfg
        self.db = db

    def _fetch_active_open_swings(self, run_date: str) -> dict[str, dict[str, Any]]:
        """Query currently OPEN Swing trades from `signal_outcomes` for deduplication & position caps."""
        try:
            df = self.db.query_df(
                """
                SELECT signal_date, ticker, signal, actual_entry_price, stop_loss_ref, target_ref
                FROM signal_outcomes
                WHERE horizon = 'SWING'
                  AND barrier_outcome = 'OPEN'
                  AND signal_date < :run_date
                ORDER BY signal_date DESC
                """,
                {"run_date": run_date},
            )
        except Exception:
            return {}
        if df.empty:
            return {}
        out: dict[str, dict[str, Any]] = {}
        for r in df.to_dict(orient="records"):
            tkr = str(r["ticker"])
            if tkr not in out:
                out[tkr] = r
        return out

    def run(
        self,
        *,
        run_date: str,
        analytics: dict[str, dict[str, Any]],
        audit_df: pd.DataFrame,
        chart_rows: list[dict[str, Any]],
        regime: MarketRegime,
        session_timing: str = "POST_CLOSE",
        fno_lot_sizes: dict[str, int] | None = None,
        event_calendar: dict[str, Any] | None = None,
        active_open_signals: dict[str, dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        audit_map: dict[str, dict[str, Any]] = {}
        if audit_df is not None and not audit_df.empty:
            for r in audit_df.to_dict(orient="records"):
                audit_map[str(r["ticker"])] = r

        chart_map: dict[str, dict[str, Any]] = {str(r["ticker"]): r for r in (chart_rows or [])}

        ranking_rows: list[dict[str, Any]] = []
        eligible_meta: dict[str, dict[str, Any]] = {}

        for ticker, item in sorted(analytics.items()):
            aud = audit_map.get(ticker, {})
            conf = float(aud.get("confidence_score", 70.0))
            comp_pct = float(aud.get("field_completeness_pct", 70.0))
            pledge_status = str(aud.get("pledge_status") or "UNKNOWN")

            shrink = compute_shrink_factor(conf, comp_pct, self.cfg.min_shrink_factor)
            raw_f = round(float(item["fundamental_score"]), 2)
            raw_v = round(float(item["valuation"]["valuation_score"]), 2)
            raw_t = round(float(item["technical_score"]), 2)

            f_s = shrink_to_neutral(raw_f, shrink)
            v_s = shrink_to_neutral(raw_v, shrink)
            t_s = shrink_to_neutral(raw_t, shrink)

            ch = chart_map.get(ticker)
            applied = bool(ch and ch.get("applied_to_score"))
            raw_ch_adj = float(ch["confidence_adj"]) if applied else 0.0
            master_ch_adj = round(raw_ch_adj * 0.5, 2) if applied else 0.0

            w = self.cfg.master
            comp_score = round(
                float(np.clip(w.fundamental * f_s + w.valuation * v_s + w.technical * t_s + master_ch_adj, 0.0, 100.0)),
                2,
            )
            val_status = classify_valuation_status(v_s)
            event_flag = compute_event_risk_flag(item, run_date, self.cfg.event_risk_window_days)
            cal_events = (event_calendar or {}).get("ticker_events", {}).get(ticker, [])
            if cal_events:
                cal_str = " | ".join(cal_events)
                event_flag = f"{event_flag} | {cal_str}" if event_flag else cal_str
            dq_reasons = _check_disqualifiers(item, pledge_status, self.cfg)
            is_dq = len(dq_reasons) > 0

            tech = item["technicals"]
            cmp_val = float(tech.get("cmp") or item["fundamentals"].get("cmp") or 0.0)
            atr_val = float(tech.get("atr_14") or (cmp_val * 0.018))

            trade_bias = "HOLD"
            sl_ref = tgt_ref = net_rr = None
            if not is_dq and cmp_val > 0:
                data_ok_for_buy = (conf >= 70.0 and comp_pct >= 70.0)
                if data_ok_for_buy and comp_score >= 65.0 + regime.buy_score_adj * 0.4 and t_s >= 54.0:
                    lv = _build_trade_levels(
                        cmp_val=cmp_val,
                        atr=atr_val,
                        support=tech.get("support_level"),
                        resistance=tech.get("resistance_level"),
                        direction="BUY",
                        stop_mult=self.cfg.atr_stop_mult_master,
                        target_mult=self.cfg.atr_target_mult_master,
                        cost_pct=_dynamic_roundtrip_cost_pct("SWING", tech, self.cfg.ref_capital_inr, self.cfg.roundtrip_cost_swing_pct),
                        ref_capital_inr=self.cfg.ref_capital_inr,
                        risk_per_trade_pct=self.cfg.risk_per_trade_pct,
                        size_multiplier=regime.size_multiplier,
                    )
                    if lv["net_risk_reward"] >= self.cfg.min_buy_sell_rr_net:
                        trade_bias = "BUY"
                        sl_ref, tgt_ref, net_rr = lv["stop_loss_ref"], lv["target_ref"], lv["net_risk_reward"]
                elif comp_score <= 42.0 and t_s <= 45.0:
                    trade_bias = "AVOID"

            row = {
                "run_date": run_date,
                "ticker": ticker,
                "is_disqualified": is_dq,
                "disqualify_reason": "; ".join(dq_reasons) if dq_reasons else None,
                "event_risk_flag": event_flag,
                "pledge_status": pledge_status,
                "data_confidence": round(conf, 1),
                "field_completeness_pct": round(comp_pct, 1),
                "shrink_factor": shrink,
                "raw_fundamental_score": raw_f,
                "raw_valuation_score": raw_v,
                "raw_technical_score": raw_t,
                "fundamental_score": f_s,
                "valuation_score": v_s,
                "technical_score": t_s,
                "chart_adj": master_ch_adj,
                "composite_score": comp_score,
                "factor_zscore": item.get("factor_zscore"),
                "expected_alpha_pct": item.get("expected_alpha_pct"),
                "valuation_status": val_status,
                "valuation_justification": item["valuation"]["valuation_justification"],
                "earnings_yield_pct": item["valuation"]["earnings_yield_pct"],
                "graham_number": item["valuation"]["graham_number"],
                "sector_capped": False,
                "final_rank": None,
                "diversified_rank": None,
                "sector_rank": None,
                "sector_peer_count": None,
                "trade_bias": "DISQUALIFIED" if is_dq else trade_bias,
                "stop_loss_ref": sl_ref,
                "target_ref": tgt_ref,
                "net_risk_reward": net_rr,
            }
            ranking_rows.append(row)
            if not is_dq:
                eligible_meta[ticker] = {
                    "item": item,
                    "row": row,
                    "raw_ch_adj": raw_ch_adj,
                    "applied_chart": applied,
                    "chart_verdict": str(ch.get("verdict") or "") if ch else "",
                    "audit": aud,
                }

        # Assign raw `final_rank` and sector-capped `diversified_rank`
        elig_rows = [r for r in ranking_rows if not r["is_disqualified"]]
        elig_rows.sort(key=lambda r: (-r["composite_score"], -r["data_confidence"], r["ticker"]))
        for i, r in enumerate(elig_rows, start=1):
            r["final_rank"] = i

        sec_counts: dict[str, int] = {}
        div_primary: list[dict[str, Any]] = []
        div_overflow: list[dict[str, Any]] = []
        for r in elig_rows:
            sec = str(analytics[r["ticker"]].get("sector") or "Other")
            if len(div_primary) < self.cfg.top_n_master and sec_counts.get(sec, 0) >= self.cfg.max_per_sector_top_n:
                r["sector_capped"] = True
                div_overflow.append(r)
            else:
                sec_counts[sec] = sec_counts.get(sec, 0) + 1
                div_primary.append(r)
        for i, r in enumerate(div_primary + div_overflow, start=1):
            r["diversified_rank"] = i

        # Assign within-sector ranks (Phase 2 #8)
        by_sector: dict[str, list[dict[str, Any]]] = {}
        for r in elig_rows:
            s_key = str(analytics[r["ticker"]].get("sector") or "Other")
            by_sector.setdefault(s_key, []).append(r)
        for s_rows in by_sector.values():
            s_rows.sort(key=lambda r: (-r["composite_score"], -r["data_confidence"], r["ticker"]))
            n_peers = len(s_rows)
            for s_i, r in enumerate(s_rows, start=1):
                r["sector_rank"] = s_i
                r["sector_peer_count"] = n_peers

        open_swings = (
            active_open_signals
            if active_open_signals is not None
            else self._fetch_active_open_swings(run_date)
        )
        # Build horizon lists (Streamlined v4.0: Swing + Long-Term primary; Intraday kept for backward compatibility)
        intra_rows = self._build_intraday_list(run_date, eligible_meta, regime, session_timing=session_timing)
        swing_rows = self._build_swing_list(
            run_date,
            eligible_meta,
            regime,
            session_timing=session_timing,
            fno_lot_sizes=fno_lot_sizes or {},
            active_open_signals=open_swings,
        )
        lt_rows = self._build_long_term_list(run_date, eligible_meta, session_timing=session_timing)
        all_horizon_rows = intra_rows + swing_rows + lt_rows

        if ranking_rows:
            self.db.upsert_many("analysis_rankings", ranking_rows)
        if all_horizon_rows:
            self.db.upsert_many("horizon_rankings", all_horizon_rows)

        top_master = sorted(
            elig_rows,
            key=lambda r: (r["diversified_rank"] if r["diversified_rank"] is not None else 9999),
        )[: self.cfg.top_n_master]

        disqualified = [r for r in ranking_rows if r["is_disqualified"]]
        logger.info(
            "Phase 4 complete: %d ranked, %d disqualified | Intraday B/S=%d/%d | Swing B/S=%d/%d | LT=%d",
            len(elig_rows),
            len(disqualified),
            sum(1 for r in intra_rows if r["list_bucket"] == "TOP_BUY"),
            sum(1 for r in intra_rows if r["list_bucket"] == "TOP_SELL"),
            sum(1 for r in swing_rows if r["list_bucket"] == "TOP_BUY"),
            sum(1 for r in swing_rows if r["list_bucket"] == "TOP_SELL"),
            len(lt_rows),
        )
        return {
            "ranking_rows": ranking_rows,
            "top_master": top_master,
            "disqualified": disqualified,
            "intraday": intra_rows,
            "swing": swing_rows,
            "long_term": lt_rows,
            "intraday_buy": [r for r in intra_rows if r["list_bucket"] == "TOP_BUY"],
            "intraday_sell": [r for r in intra_rows if r["list_bucket"] == "TOP_SELL"],
            "swing_buy": [r for r in swing_rows if r["list_bucket"] == "TOP_BUY"],
            "swing_sell": [r for r in swing_rows if r["list_bucket"] == "TOP_SELL"],
            "horizon_rows": all_horizon_rows,
        }

    def _build_intraday_list(
        self,
        run_date: str,
        eligible_meta: dict[str, dict[str, Any]],
        regime: MarketRegime,
        *,
        session_timing: str = "POST_CLOSE",
    ) -> list[dict[str, Any]]:
        w = self.cfg.intraday
        rows: list[dict[str, Any]] = []
        buy_bar = 60.0 + regime.buy_score_adj

        candidates: list[dict[str, Any]] = []
        for ticker, bundle in eligible_meta.items():
            item = bundle["item"]
            r = bundle["row"]
            surv = str(item.get("surveillance_flag") or "NONE").upper()
            # SEBI/NSE blocks MIS intraday margin trading on ASM/GSM/T2T surveillance stocks!
            if surv in BLOCKED_SURVEILLANCE_FLAGS:
                continue

            tech = item["technicals"]
            # Raw intraday technical used directly: F/V components are already
            # confidence-shrunk in `row`, shrinking this too compressed the ceiling to ~72.
            it_score = _score_intraday_technical(tech)
            ch_adj = round(bundle["raw_ch_adj"] * 1.0, 2) if bundle["applied_chart"] else 0.0
            score = round(
                float(np.clip(w.fundamental * r["fundamental_score"] + w.valuation * r["valuation_score"] + w.technical * it_score + ch_adj, 0.0, 100.0)),
                2,
            )
            candidates.append({"ticker": ticker, "score": score, "raw_score": score, "it_score": it_score, "item": item, "row": r, "tech": tech})

        # Calibrate onto 0-100 across the universe (best = 100); keep raw score as the absolute floor.
        for c, cal in zip(candidates, _calibrate_scores([c["score"] for c in candidates])):
            c["score"] = cal

        candidates.sort(key=lambda c: (-c["score"], -c["row"]["data_confidence"], c["ticker"]))
        buy_count = 0
        sell_candidates: list[dict[str, Any]] = []
        assigned: dict[str, dict[str, Any]] = {}
        rr_fail: set[str] = set()

        for rank_i, c in enumerate(candidates, start=1):
            tkr = c["ticker"]
            tech = c["tech"]
            item = c["item"]
            r = c["row"]
            cmp_v = float(tech.get("cmp") or 0.0)
            atr_v = float(tech.get("atr_14") or (cmp_v * 0.015))
            rsi = tech.get("rsi_14")
            mh = tech.get("macd_hist")
            ema20 = tech.get("ema_20")
            vr = tech.get("volume_ratio")

            rsi_ok_buy = is_valid_number(rsi) and (self.cfg.buy_rsi_min <= float(rsi) <= self.cfg.buy_rsi_max)
            # Confluence, not all-or-nothing: >=2 of 6 bullish evidences (only those available
            # count — EMA/MACD/RSI may be missing on short history; PDH/gap are always computable).
            pdh = tech.get("prev_day_high")
            gap = tech.get("gap_pct")
            confirmations = sum([
                is_valid_number(ema20) and cmp_v > float(ema20),
                is_valid_number(mh) and float(mh) > 0,
                rsi_ok_buy,
                is_valid_number(pdh) and cmp_v >= float(pdh) * 0.99,
                is_valid_number(gap) and 0.15 <= float(gap) <= 2.8,
                is_valid_number(vr) and float(vr) >= 1.05,
            ])
            bear_veto = (
                is_valid_number(ema20) and cmp_v < float(ema20)
                and is_valid_number(mh) and float(mh) < 0
            )
            momentum_ok = confirmations >= 2 and not bear_veto

            data_ok_buy = (r["data_confidence"] >= 70.0 and r["field_completeness_pct"] >= 70.0)
            if data_ok_buy and buy_count < self.cfg.top_n_buy_sell and c["score"] >= buy_bar and c["raw_score"] >= 52.0 and momentum_ok and cmp_v > 0:
                lv = _build_trade_levels(
                    cmp_val=cmp_v,
                    atr=atr_v,
                    support=tech.get("support_level"),
                    resistance=tech.get("resistance_level"),
                    direction="BUY",
                    stop_mult=self.cfg.atr_stop_mult_intraday,
                    target_mult=self.cfg.atr_target_mult_intraday,
                    cost_pct=_dynamic_roundtrip_cost_pct("INTRADAY", tech, self.cfg.ref_capital_inr, self.cfg.roundtrip_cost_intraday_pct),
                    ref_capital_inr=self.cfg.ref_capital_inr,
                    risk_per_trade_pct=self.cfg.risk_per_trade_pct,
                    size_multiplier=regime.size_multiplier,
                )
                if lv["net_risk_reward"] >= self.cfg.min_buy_sell_rr_net:
                    buy_count += 1
                    assigned[tkr] = {
                        "run_date": run_date,
                        "horizon": "INTRADAY",
                        "ticker": tkr,
                        "score": c["score"],
                        "rank": rank_i,
                        "signal": "BUY_BIAS",
                        "list_bucket": "TOP_BUY",
                        "session_timing": session_timing,
                        "fno_note": "MIS Intraday Cash/F&O",
                        "event_risk_flag": r["event_risk_flag"],
                        **lv,
                        "short_note": None,
                        "rationale": (
                            f"Intraday score {c['score']:.1f} (raw {c['raw_score']:.1f}); {confirmations}/6 bullish confirmations"
                            + (f", RSI {float(rsi):.1f}" if is_valid_number(rsi) else ", RSI n/a (short history)")
                            + f", vol {float(vr or 0):.2f}x, prior-session gap {float(tech.get('gap_pct') or 0):+.2f}%, "
                            f"net R:R {lv['net_risk_reward']:.2f}x after {lv['est_cost_pct']:.2f}% Almgren-Chriss cost."
                        ),
                    }
                    continue
                rr_fail.add(tkr)

            # Genuine bearish check with anti-oversold guard (NO quota backfill!)
            rsi_ok_sell = is_valid_number(rsi) and (self.cfg.sell_rsi_min <= float(rsi) <= self.cfg.sell_rsi_max)
            bear_bar = is_valid_number(ema20) and cmp_v < float(ema20) and (is_valid_number(mh) and float(mh) < 0)
            if c["score"] <= 44.0 and rsi_ok_sell and bear_bar and cmp_v > 0:
                sell_candidates.append(c)

        # Rank genuine bearish candidates lowest score first (max top_n_buy_sell, 0 allowed!)
        sell_candidates.sort(key=lambda c: (c["score"], -c["row"]["data_confidence"], c["ticker"]))
        sell_count = 0
        for c in sell_candidates:
            if sell_count >= self.cfg.top_n_buy_sell:
                break
            tkr = c["ticker"]
            tech = c["tech"]
            r = c["row"]
            cmp_v = float(tech.get("cmp") or 0.0)
            atr_v = float(tech.get("atr_14") or (cmp_v * 0.015))
            lv = _build_trade_levels(
                cmp_val=cmp_v,
                atr=atr_v,
                support=tech.get("support_level"),
                resistance=tech.get("resistance_level"),
                direction="SELL",
                stop_mult=self.cfg.atr_stop_mult_intraday,
                target_mult=self.cfg.atr_target_mult_intraday,
                cost_pct=_dynamic_roundtrip_cost_pct("INTRADAY", tech, self.cfg.ref_capital_inr, self.cfg.roundtrip_cost_intraday_pct),
                ref_capital_inr=self.cfg.ref_capital_inr,
                risk_per_trade_pct=self.cfg.risk_per_trade_pct,
                size_multiplier=regime.size_multiplier,
            )
            if lv["net_risk_reward"] >= self.cfg.min_buy_sell_rr_net:
                sell_count += 1
                assigned[tkr] = {
                    "run_date": run_date,
                    "horizon": "INTRADAY",
                    "ticker": tkr,
                    "score": c["score"],
                    "rank": 0,
                    "signal": "SELL_BIAS",
                    "list_bucket": "TOP_SELL",
                    "session_timing": session_timing,
                    "fno_note": "MIS Same-Day Square-Off",
                    "event_risk_flag": r["event_risk_flag"],
                    **lv,
                    "short_note": "Intraday MIS short must be squared off before 15:15 IST broker cutoff.",
                    "rationale": (
                        f"Intraday weakness {c['score']:.1f}; below EMA20, MACD hist < 0, "
                        f"RSI {float(tech.get('rsi_14') or 0):.1f} (above oversold floor {self.cfg.sell_rsi_min:.0f}), "
                        f"net R:R {lv['net_risk_reward']:.2f}x."
                    ),
                }

        for rank_i, c in enumerate(candidates, start=1):
            tkr = c["ticker"]
            if tkr in assigned:
                row = assigned[tkr]
                row["rank"] = rank_i
                rows.append(row)
            else:
                r = c["row"]
                tech = c["tech"]
                cmp_w = float(tech.get("cmp") or 0.0)
                rsi_w = tech.get("rsi_14")
                fails: list[str] = []
                if c["score"] < buy_bar:
                    fails.append(f"score {c['score']:.1f} < bar {buy_bar:.1f}")
                if c["raw_score"] < 52.0:
                    fails.append(f"raw score {c['raw_score']:.1f} < 52")
                if not (r["data_confidence"] >= 70.0 and r["field_completeness_pct"] >= 70.0):
                    fails.append("data confidence/completeness < 70")
                pdh_w = tech.get("prev_day_high")
                gap_w = tech.get("gap_pct")
                conf_w = sum([
                    is_valid_number(tech.get("ema_20")) and cmp_w > float(tech["ema_20"]),
                    is_valid_number(tech.get("macd_hist")) and float(tech["macd_hist"]) > 0,
                    is_valid_number(rsi_w) and (self.cfg.buy_rsi_min <= float(rsi_w) <= self.cfg.buy_rsi_max),
                    is_valid_number(pdh_w) and cmp_w >= float(pdh_w) * 0.99,
                    is_valid_number(gap_w) and 0.15 <= float(gap_w) <= 2.8,
                    is_valid_number(tech.get("volume_ratio")) and float(tech["volume_ratio"]) >= 1.05,
                ])
                if conf_w < 2:
                    fails.append(f"only {conf_w}/6 bullish confirmations")
                if tkr in rr_fail:
                    fails.append(f"net R:R < {self.cfg.min_buy_sell_rr_net:.2f}x after costs")
                rows.append(
                    {
                        "run_date": run_date,
                        "horizon": "INTRADAY",
                        "ticker": tkr,
                        "score": c["score"],
                        "rank": rank_i,
                        "signal": "WATCH",
                        "list_bucket": "WATCH",
                        "session_timing": session_timing,
                        "fno_note": None,
                        "event_risk_flag": r["event_risk_flag"],
                        **_null_trade_levels(),
                        "short_note": None,
                        "rationale": "WATCH: " + ("; ".join(fails) if fails else "passed filters but Buy quota (top 5) filled") + ".",
                    }
                )
        return rows

    def _build_swing_list(
        self,
        run_date: str,
        eligible_meta: dict[str, dict[str, Any]],
        regime: MarketRegime,
        *,
        session_timing: str = "POST_CLOSE",
        fno_lot_sizes: dict[str, int] | None = None,
        active_open_signals: dict[str, dict[str, Any]] | None = None,
    ) -> list[dict[str, Any]]:
        w = self.cfg.swing
        buy_bar = 60.0 + regime.buy_score_adj * 0.8
        lot_map = fno_lot_sizes or {}
        open_map = active_open_signals or {}
        avail_buy_slots = min(
            self.cfg.top_n_buy_sell,
            max(0, self.cfg.max_open_swing_positions - len(open_map)),
        )
        candidates: list[dict[str, Any]] = []

        for ticker, bundle in eligible_meta.items():
            item = bundle["item"]
            r = bundle["row"]
            ch_adj = round(bundle["raw_ch_adj"] * 0.5, 2) if bundle["applied_chart"] else 0.0
            swing_tech = 0.65 * _score_intraday_technical(item["technicals"]) + 0.35 * r["technical_score"]
            score = round(
                float(np.clip(w.fundamental * r["fundamental_score"] + w.valuation * r["valuation_score"] + w.technical * swing_tech + ch_adj, 0.0, 100.0)),
                2,
            )
            candidates.append(
                {
                    "ticker": ticker,
                    "score": score,
                    "raw_score": score,
                    "item": item,
                    "row": r,
                    "tech": item["technicals"],
                    "chart_verdict": bundle.get("chart_verdict", ""),
                }
            )

        for c, cal in zip(candidates, _calibrate_scores([c["score"] for c in candidates])):
            c["score"] = cal

        candidates.sort(key=lambda c: (-c["score"], -c["row"]["data_confidence"], c["ticker"]))
        assigned: dict[str, dict[str, Any]] = {}
        block_reasons: dict[str, list[str]] = {}
        buy_count = 0
        sell_candidates: list[dict[str, Any]] = []

        for rank_i, c in enumerate(candidates, start=1):
            tkr = c["ticker"]
            item = c["item"]
            r = c["row"]
            tech = c["tech"]
            cmp_v = float(tech.get("cmp") or 0.0)
            prev_c = tech.get("prev_day_close")
            ret_1d_pct = ((cmp_v - float(prev_c)) / float(prev_c) * 100.0) if (is_valid_number(prev_c) and float(prev_c) > 0 and cmp_v > 0) else None
            atr_v = float(tech.get("atr_14") or (cmp_v * 0.018))
            rsi = tech.get("rsi_14")
            mh = tech.get("macd_hist")
            ema20 = tech.get("ema_20")
            adx_v = tech.get("adx_14")
            pdi = tech.get("plus_di_14")
            mdi = tech.get("minus_di_14")
            st_dir = str(tech.get("supertrend_dir") or "").upper()
            vwap_z = tech.get("vwap_zscore")
            trend = str(tech.get("trend_signal") or "")
            surv = str(item.get("surveillance_flag") or "NONE").upper()
            reasons_tkr: list[str] = []

            # Hard Gate 1: Active Open Signal Deduplication (prevents repeating identical signals daily)
            if tkr in open_map:
                op = open_map[tkr]
                reasons_tkr.append(
                    f"Active open Swing {op.get('signal')} from {op.get('signal_date')} "
                    f"@ ₹{float(op.get('actual_entry_price') or 0):,.2f} — deduplicated"
                )
                block_reasons[tkr] = reasons_tkr
                continue

            # Hard Gate 2: Event-Risk & Index Rebalancing Blocker
            if r.get("event_risk_flag"):
                reasons_tkr.append(f"Event/rebalancing guard active ({r['event_risk_flag']})")
                block_reasons[tkr] = reasons_tkr
                continue

            # Hard Gate 3: Overextension / News-Spike Chase Blocker (Fixes BSE +9.2% RSI 81 chase)
            overextended = False
            if c.get("chart_verdict") == "CAUTION_OVEREXTENDED":
                overextended = True
                reasons_tkr.append("15m chart CAUTION_OVEREXTENDED — wait for pullback near VWAP")
            if ret_1d_pct is not None and ret_1d_pct > self.cfg.max_swing_1d_jump_pct:
                overextended = True
                reasons_tkr.append(f"1D spike +{ret_1d_pct:.1f}% > {self.cfg.max_swing_1d_jump_pct:.1f}% chase cap")
            if is_valid_number(vwap_z) and float(vwap_z) > self.cfg.max_swing_vwap_z:
                overextended = True
                reasons_tkr.append(f"VWAP Z-score {float(vwap_z):.2f} > {self.cfg.max_swing_vwap_z:.1f} stretch cap")

            # Hard Gate 4: Directional Indicator Alignment (Fixes BAJFINANCE -DI > +DI conflict)
            dir_conflict_buy = False
            if is_valid_number(adx_v) and is_valid_number(pdi) and is_valid_number(mdi):
                if float(adx_v) >= 20.0 and float(mdi) > float(pdi):
                    dir_conflict_buy = True
                    reasons_tkr.append(f"Bearish DI spread (-DI {float(mdi):.1f} > +DI {float(pdi):.1f})")
            if st_dir == "BEARISH":
                dir_conflict_buy = True
                reasons_tkr.append("Supertrend BEARISH")
            if is_valid_number(mh) and float(mh) < 0:
                dir_conflict_buy = True
                reasons_tkr.append("MACD histogram negative")
            if is_valid_number(ema20) and cmp_v < float(ema20):
                dir_conflict_buy = True
                reasons_tkr.append("Price below EMA20")

            rsi_ok_buy = is_valid_number(rsi) and (self.cfg.buy_rsi_min <= float(rsi) <= self.cfg.buy_rsi_max)
            if (
                buy_count < avail_buy_slots
                and c["score"] >= buy_bar
                and r["technical_score"] >= 56.0
                and trend in ("Strong Uptrend", "Uptrend")
                and rsi_ok_buy
                and not overextended
                and not dir_conflict_buy
                and r["data_confidence"] >= 70.0
                and r["field_completeness_pct"] >= 70.0
                and surv not in BLOCKED_SURVEILLANCE_FLAGS
                and cmp_v > 0
            ):
                lv = _build_trade_levels(
                    cmp_val=cmp_v,
                    atr=atr_v,
                    support=tech.get("support_level"),
                    resistance=tech.get("resistance_level"),
                    direction="BUY",
                    stop_mult=self.cfg.atr_stop_mult_swing,
                    target_mult=self.cfg.atr_target_mult_swing,
                    cost_pct=_dynamic_roundtrip_cost_pct("SWING", tech, self.cfg.ref_capital_inr, self.cfg.roundtrip_cost_swing_pct),
                    ref_capital_inr=self.cfg.ref_capital_inr,
                    risk_per_trade_pct=self.cfg.risk_per_trade_pct,
                    size_multiplier=regime.size_multiplier,
                )
                if lv["net_risk_reward"] >= self.cfg.min_buy_sell_rr_net:
                    buy_count += 1
                    entry_p, sl_p, tgt_p = lv["entry_ref"], lv["stop_loss_ref"], lv["target_ref"]
                    max_gap_p = round(
                        min(
                            entry_p * (1.0 + self.cfg.max_entry_gap_pct / 100.0),
                            entry_p + self.cfg.max_target_gap_consumed * (tgt_p - entry_p),
                        ),
                        2,
                    )
                    be_trigger = round(entry_p + (entry_p - sl_p), 2)
                    assigned[tkr] = {
                        "run_date": run_date,
                        "horizon": "SWING",
                        "ticker": tkr,
                        "score": c["score"],
                        "rank": rank_i,
                        "signal": "BUY_BIAS",
                        "list_bucket": "TOP_BUY",
                        "session_timing": session_timing,
                        "fno_note": "Delivery CNC / F&O" if item.get("is_fno_eligible") else "Delivery CNC",
                        "event_risk_flag": r["event_risk_flag"],
                        **lv,
                        "short_note": None,
                        "rationale": (
                            f"Swing {c['score']:.1f}; {trend}, RSI {float(rsi):.1f}, "
                            f"RS vs Nifty {tech.get('relative_strength_vs_nifty') or 'N/A'}, "
                            f"net R:R {lv['net_risk_reward']:.2f}x (cost {lv['est_cost_pct']:.2f}%). "
                            f"Exec: cancel if open > ₹{max_gap_p:,.2f}; trail SL to cost at ₹{be_trigger:,.2f} (+1R); {self.cfg.max_swing_hold_days}d time-stop."
                        ),
                    }
                    continue
                else:
                    reasons_tkr.append(f"Net R:R {lv['net_risk_reward']:.2f}x < {self.cfg.min_buy_sell_rr_net:.2f}x")

            if reasons_tkr:
                block_reasons[tkr] = reasons_tkr

            # Genuine bearish swing setup (STRICT Downtrend + DI/Supertrend alignment; NO quota backfill!)
            rsi_ok_sell = is_valid_number(rsi) and (self.cfg.sell_rsi_min <= float(rsi) <= self.cfg.sell_rsi_max)
            bear_trend = trend == "Downtrend"
            dir_conflict_sell = (
                st_dir == "BULLISH"
                or (is_valid_number(adx_v) and is_valid_number(pdi) and is_valid_number(mdi) and float(adx_v) >= 20.0 and float(pdi) > float(mdi))
            )
            if (
                r["technical_score"] <= 46.0
                and bear_trend
                and not dir_conflict_sell
                and rsi_ok_sell
                and is_valid_number(mh)
                and float(mh) < 0
                and cmp_v > 0
            ):
                sell_candidates.append(c)

        sell_candidates.sort(key=lambda c: (c["row"]["technical_score"], c["score"], c["ticker"]))
        sell_count = 0
        for c in sell_candidates:
            if sell_count >= self.cfg.top_n_buy_sell:
                break
            tkr = c["ticker"]
            item = c["item"]
            r = c["row"]
            tech = c["tech"]
            cmp_v = float(tech.get("cmp") or 0.0)
            atr_v = float(tech.get("atr_14") or (cmp_v * 0.018))
            lv = _build_trade_levels(
                cmp_val=cmp_v,
                atr=atr_v,
                support=tech.get("support_level"),
                resistance=tech.get("resistance_level"),
                direction="SELL",
                stop_mult=self.cfg.atr_stop_mult_swing,
                target_mult=self.cfg.atr_target_mult_swing,
                cost_pct=_dynamic_roundtrip_cost_pct("SWING", tech, self.cfg.ref_capital_inr, self.cfg.roundtrip_cost_swing_pct),
                ref_capital_inr=self.cfg.ref_capital_inr,
                risk_per_trade_pct=self.cfg.risk_per_trade_pct,
                size_multiplier=regime.size_multiplier,
            )
            if lv["net_risk_reward"] >= self.cfg.min_buy_sell_rr_net:
                sell_count += 1
                lot_sz = lot_map.get(tkr)
                fno_badge, short_note, can_short = _fno_sell_badge(
                    item,
                    lot_size=lot_sz,
                    entry_price=lv["entry_ref"],
                    margin_pct=self.cfg.fno_margin_pct,
                )
                # Never display fake overnight cash-short share quantities for non-F&O/banned stocks
                if not can_short:
                    lv["qty_per_1l"] = 0
                elif lot_sz and lot_sz > 0:
                    lv["qty_per_1l"] = int(lot_sz)
                entry_p, sl_p, tgt_p = lv["entry_ref"], lv["stop_loss_ref"], lv["target_ref"]
                min_gap_p = round(
                    max(
                        entry_p * (1.0 - self.cfg.max_entry_gap_pct / 100.0),
                        entry_p - self.cfg.max_target_gap_consumed * (entry_p - tgt_p),
                    ),
                    2,
                )
                be_trigger = round(entry_p - (sl_p - entry_p), 2)
                assigned[tkr] = {
                    "run_date": run_date,
                    "horizon": "SWING",
                    "ticker": tkr,
                    "score": c["score"],
                    "rank": 0,
                    "signal": "SELL_BIAS",
                    "list_bucket": "TOP_SELL",
                    "session_timing": session_timing,
                    "fno_note": fno_badge,
                    "event_risk_flag": r["event_risk_flag"],
                    **lv,
                    "short_note": short_note,
                    "rationale": (
                        f"Tech {r['technical_score']:.1f}; {tech.get('trend_signal')}, "
                        f"MACD < 0, RSI {float(tech.get('rsi_14') or 0):.1f}, net R:R {lv['net_risk_reward']:.2f}x. "
                        f"Exec: cancel if open < ₹{min_gap_p:,.2f}; trail SL to cost at ₹{be_trigger:,.2f} (+1R); {self.cfg.max_swing_hold_days}d time-stop."
                    ),
                }

        rows: list[dict[str, Any]] = []
        for rank_i, c in enumerate(candidates, start=1):
            tkr = c["ticker"]
            if tkr in assigned:
                row = assigned[tkr]
                row["rank"] = rank_i
                rows.append(row)
            else:
                item = c["item"]
                r = c["row"]
                surv = str(item.get("surveillance_flag") or "NONE").upper()
                surv_msg = f" Surveillance {surv} flagged." if surv in BLOCKED_SURVEILLANCE_FLAGS else ""
                custom_why = "; ".join(block_reasons.get(tkr, []))
                rationale = (
                    f"BLOCKED/WAIT: {custom_why}.{surv_msg}"
                    if custom_why
                    else f"Awaiting cleaner trend/RSI alignment or net after-cost R:R >= {self.cfg.min_buy_sell_rr_net:.2f}x.{surv_msg}"
                )
                rows.append(
                    {
                        "run_date": run_date,
                        "horizon": "SWING",
                        "ticker": tkr,
                        "score": c["score"],
                        "rank": rank_i,
                        "signal": "WATCH",
                        "list_bucket": "WATCH",
                        "session_timing": session_timing,
                        "fno_note": f"SURV: {surv}" if surv in BLOCKED_SURVEILLANCE_FLAGS else None,
                        "event_risk_flag": r["event_risk_flag"],
                        **_null_trade_levels(),
                        "short_note": None,
                        "rationale": rationale,
                    }
                )
        return rows

    def _build_long_term_list(
        self,
        run_date: str,
        eligible_meta: dict[str, dict[str, Any]],
        *,
        session_timing: str = "POST_CLOSE",
    ) -> list[dict[str, Any]]:
        w = self.cfg.long_term
        candidates: list[dict[str, Any]] = []
        for ticker, bundle in eligible_meta.items():
            item = bundle["item"]
            r = bundle["row"]
            score = round(
                float(np.clip(w.fundamental * r["fundamental_score"] + w.valuation * r["valuation_score"] + w.technical * r["technical_score"], 0.0, 100.0)),
                2,
            )
            candidates.append({"ticker": ticker, "score": score, "item": item, "row": r})

        candidates.sort(key=lambda c: (-c["score"], -c["row"]["data_confidence"], c["ticker"]))
        rows: list[dict[str, Any]] = []
        for rank_i, c in enumerate(candidates, start=1):
            tkr = c["ticker"]
            r = c["row"]
            item = c["item"]
            f = item["fundamentals"]
            cmp_v = float(item["technicals"].get("cmp") or f.get("cmp") or 0.0)

            if c["score"] >= 63.0 and r["fundamental_score"] >= 58.0 and r["valuation_status"] in ("Undervalued", "Fairly Valued"):
                signal = "ACCUMULATE"
                bucket = "CORE_INVEST"
                entry_ref = round(cmp_v, 2) if cmp_v > 0 else None
            elif c["score"] >= 52.0:
                signal = "HOLD"
                bucket = "WATCH"
                entry_ref = None
            else:
                signal = "AVOID"
                bucket = "AVOID"
                entry_ref = None

            surv = str(item.get("surveillance_flag") or "NONE").upper()
            rows.append(
                {
                    "run_date": run_date,
                    "horizon": "LONG_TERM",
                    "ticker": tkr,
                    "score": c["score"],
                    "rank": rank_i,
                    "signal": signal,
                    "list_bucket": bucket,
                    "session_timing": session_timing,
                    "fno_note": f"SURV: {surv}" if surv in BLOCKED_SURVEILLANCE_FLAGS else item.get("fin_type"),
                    "event_risk_flag": r["event_risk_flag"],
                    "entry_ref": entry_ref,
                    "stop_loss_ref": None,
                    "target_ref": None,
                    "gross_risk_reward": None,
                    "est_cost_pct": None,
                    "net_risk_reward": None,
                    "qty_per_1l": None,
                    "short_note": None,
                    "rationale": (
                        f"LT score {c['score']:.1f} (F {r['fundamental_score']:.1f} / V {r['valuation_score']:.1f} "
                        f"[{r['valuation_status']}] / shrink {r['shrink_factor']:.2f}x)."
                    ),
                }
            )
        return rows
