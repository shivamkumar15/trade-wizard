"""Phase 3: Orthogonalized Factor, Valuation, Technical & Market-Regime Engine (v2.0).

Key fixes & methodology upgrades in v2.0:
    * Eliminates all `or 50.0` / `or 1.0` falsy-zero bugs via explicit `is not None` checks!
    * Orthogonalized 4-pillar Fundamental scoring & 4-pillar Technical scoring (no double-counting
      momentum 5x or profitability 4x!).
    * Sector-relative cross-sectional percentile blend (within-sector when n >= 3 peers,
      otherwise universe percentile, blended with absolute anchors).
    * Textbook Gordon-Growth justified P/B = `(ROE - g) / (CoE - g)` (removes arbitrary 1.8x/1.5x).
    * Exempts asset-light compounders from Graham Number distortion; flags cyclicals on low P/E.
    * Real Lender-BFSI asset-quality scoring (GNPA, NNPA, NIM, CASA, CAR) & separates fee-based
      financials (exchanges, AMCs, brokers).
    * Missing promoter pledging receives conservative `40.0` (NOT `75.0`!).
    * Single source of truth valuation thresholds imported from `config.py`.
    * True intraday setup variables (prev-day high/low, gap %, 14D intraday range %).
    * Active Market-Regime Classifier combining NIFTY 50 trend and India VIX.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from config import AnalysisConfig, VALUATION_FAIR_MIN, VALUATION_UNDERVALUED_MIN
from db import DatabaseManager
from intraday_pro import compute_pro_intraday_suite
from quant_models import (
    amihud_illiquidity,
    corwin_schultz_spread,
    grinold_kahn_expected_alpha,
    kyles_lambda_proxy,
    order_flow_imbalance_proxy,
    ornstein_uhlenbeck_stats,
    sector_neutral_zscore,
    yang_zhang_volatility,
    zscore_to_cdf_score,
)
from scrapers.normalize import coalesce_float, is_valid_number, safe_div

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Pure Vectorized Indicators (Wilder's RMA)
# ---------------------------------------------------------------------------
def wilder_rma(series: pd.Series, period: int) -> pd.Series:
    return series.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()


def compute_rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = wilder_rma(gain, period)
    avg_loss = wilder_rma(loss, period)
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    return rsi.where(avg_loss > 0, 100.0).where(~(avg_gain.isna() & avg_loss.isna()))


def compute_atr(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.Series:
    prev_close = close.shift(1)
    tr = pd.concat([(high - low), (high - prev_close).abs(), (low - prev_close).abs()], axis=1).max(axis=1)
    return wilder_rma(tr, period)


def compute_macd(
    close: pd.Series,
    fast: int = 12,
    slow: int = 26,
    signal: int = 9,
) -> tuple[pd.Series, pd.Series, pd.Series]:
    ef = close.ewm(span=fast, adjust=False, min_periods=fast).mean()
    es = close.ewm(span=slow, adjust=False, min_periods=slow).mean()
    ml = ef - es
    sl = ml.ewm(span=signal, adjust=False, min_periods=signal).mean()
    return ml, sl, ml - sl


def compute_bollinger(
    close: pd.Series,
    period: int = 20,
    std_mult: float = 2.0,
) -> tuple[pd.Series, pd.Series, pd.Series]:
    mid = close.rolling(window=period, min_periods=period).mean()
    std = close.rolling(window=period, min_periods=period).std(ddof=0)
    return mid + std_mult * std, mid, mid - std_mult * std


def linear_scale(value: float | None, low: float, high: float, invert: bool = False) -> float | None:
    """Map `value` linearly from [low, high] into [0, 100], preserving exact 0.0 outputs!"""
    if not is_valid_number(value):
        return None
    v = float(value)
    if abs(high - low) < 1e-9:
        return 50.0
    ratio = (v - low) / (high - low)
    if invert:
        ratio = 1.0 - ratio
    return float(np.clip(ratio * 100.0, 0.0, 100.0))


def _weighted_mean(pairs: list[tuple[float | None, float]], default: float = 50.0) -> float:
    num, den = 0.0, 0.0
    for val, weight in pairs:
        if val is not None and math.isfinite(val):
            num += val * weight
            den += weight
    return round(num / den, 2) if den > 0 else default


def classify_valuation_status(val_score: float) -> str:
    """Single source of truth mapping a 0–100 valuation score to its status label."""
    if val_score >= VALUATION_UNDERVALUED_MIN:
        return "Undervalued"
    if val_score >= VALUATION_FAIR_MIN:
        return "Fairly Valued"
    return "Overvalued"


# ---------------------------------------------------------------------------
# Market-Regime Filter (NIFTY 50 Trend + India VIX)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class MarketRegime:
    label: str  # RISK_ON_BULL | NEUTRAL_CHOP | ELEVATED_VOL | RISK_OFF_BEAR
    nifty_close: float | None
    nifty_sma50: float | None
    nifty_sma200: float | None
    vix: float | None
    buy_score_adj: float       # Added to min buy-conviction bar (higher = stricter)
    size_multiplier: float     # Position-size multiplier (e.g., 1.0 normal, 0.5 high stress)
    note: str


def detect_market_regime(benchmark_df: pd.DataFrame | None, vix: float | None) -> MarketRegime:
    """Classify broader Indian equity regime from NIFTY 50 trend and India VIX."""
    n_close = n_s50 = n_s200 = None
    if benchmark_df is not None and not benchmark_df.empty:
        c = benchmark_df.sort_values("date")["close"].astype(float)
        n_close = round(float(c.iloc[-1]), 2)
        if len(c) >= 50:
            n_s50 = round(float(c.rolling(50).mean().iloc[-1]), 2)
        if len(c) >= 200:
            n_s200 = round(float(c.rolling(200).mean().iloc[-1]), 2)

    vix_f = float(vix) if is_valid_number(vix) else None
    high_vix = vix_f is not None and vix_f > 22.0
    extreme_vix = vix_f is not None and vix_f > 26.0

    bull_trend = n_close is not None and n_s50 is not None and n_close > n_s50 and (n_s200 is None or n_close > n_s200)
    bear_trend = n_close is not None and n_s50 is not None and n_close < n_s50 and (n_s200 is None or n_close < n_s200)

    if extreme_vix or (bear_trend and high_vix):
        return MarketRegime(
            label="RISK_OFF_BEAR",
            nifty_close=n_close,
            nifty_sma50=n_s50,
            nifty_sma200=n_s200,
            vix=vix_f,
            buy_score_adj=8.0,
            size_multiplier=0.50,
            note="Defensive regime (Nifty weak and/or VIX > 26): raised Buy conviction bar +8 pts; halve position size.",
        )
    if high_vix:
        return MarketRegime(
            label="ELEVATED_VOL",
            nifty_close=n_close,
            nifty_sma50=n_s50,
            nifty_sma200=n_s200,
            vix=vix_f,
            buy_score_adj=4.0,
            size_multiplier=0.75,
            note="Elevated volatility (VIX 22–26): slightly stricter entry filter (+4 pts); 0.75x position size.",
        )
    if bull_trend:
        return MarketRegime(
            label="RISK_ON_BULL",
            nifty_close=n_close,
            nifty_sma50=n_s50,
            nifty_sma200=n_s200,
            vix=vix_f,
            buy_score_adj=0.0,
            size_multiplier=1.0,
            note="Constructive trend (Nifty above 50/200 SMA, calm VIX): standard sizing & thresholds active.",
        )
    if bear_trend:
        return MarketRegime(
            label="RISK_OFF_BEAR",
            nifty_close=n_close,
            nifty_sma50=n_s50,
            nifty_sma200=n_s200,
            vix=vix_f,
            buy_score_adj=6.0,
            size_multiplier=0.65,
            note="Index below 50 & 200 SMA: tighter Buy bar (+6 pts); favor selective setups at 0.65x size.",
        )
    return MarketRegime(
        label="NEUTRAL_CHOP",
        nifty_close=n_close,
        nifty_sma50=n_s50,
        nifty_sma200=n_s200,
        vix=vix_f,
        buy_score_adj=2.0,
        size_multiplier=0.85,
        note="Transition / sideways index regime: modest filter boost (+2 pts); 0.85x position size.",
    )


# ---------------------------------------------------------------------------
# Valuation Classifier (Textbook Gordon Growth Justified P/B)
# ---------------------------------------------------------------------------
def gordon_justified_pb(roe_pct: float, coe_pct: float, max_g_pct: float = 6.0) -> tuple[float, float]:
    """Compute textbook Gordon-Growth justified P/B = (ROE - g) / (CoE - g).

    Returns `(justified_pb, assumed_g_pct)`. Caps terminal growth `g` conservatively at
    `min(roe * 0.35, max_g_pct, coe - 2.0)` to avoid unstable denominators.
    """
    g = max(0.0, min(roe_pct * 0.35, max_g_pct, coe_pct - 2.0))
    denom = max(coe_pct - g, 2.0)
    just_pb = max(0.4, (roe_pct - g) / denom)
    return round(just_pb, 2), round(g, 1)


def residual_income_justified_pb(
    roe_pct: float,
    coe_pct: float,
    *,
    near_term_g_pct: float | None = None,
    long_term_g_pct: float = 6.0,
    stage1_years: int = 5,
    fade_share: float = 0.50,
    max_near_term_g_pct: float = 16.0,
) -> tuple[float, float, float]:
    """Textbook two-stage Residual Income (Edwards-Bell-Ohlson) justified P/B.

    Economic invariants guaranteed mathematically:
        * When ROE == CoE  ->  justified P/B == 1.00 EXACTLY (for ANY growth rate g!).
        * When ROE <  CoE  ->  justified P/B <  1.00 (faster growth destroys value further!).
        * When ROE >  CoE  ->  excess spread (ROE - CoE) fades linearly over `stage1_years`
                               toward `CoE + fade_share * (ROE - CoE)`.

    Returns `(justified_pb, g_stage1_pct, g_terminal_pct)`.
    """
    r = coe_pct / 100.0
    roe0 = roe_pct / 100.0
    g_l = max(0.0, min(long_term_g_pct / 100.0, r - 0.03))
    if near_term_g_pct is not None and near_term_g_pct > 0:
        g1 = min(near_term_g_pct / 100.0, max_near_term_g_pct / 100.0)
    else:
        g1 = min(max(0.0, roe0 * 0.50), 0.14) if roe0 > r else 0.04

    roe_end = r + fade_share * (roe0 - r)
    bv = 1.0
    pv_ri = 0.0
    for t in range(1, stage1_years + 1):
        w = (t - 1) / max(stage1_years - 1, 1)
        roe_t = roe0 * (1.0 - w) + roe_end * w
        pv_ri += ((roe_t - r) * bv) / ((1.0 + r) ** t)
        bv *= (1.0 + g1)

    tv_ri = ((roe_end - r) * bv) / max(r - g_l, 0.03)
    pv_tv = tv_ri / ((1.0 + r) ** stage1_years)
    pb_val = max(0.25, 1.0 + pv_ri + pv_tv)
    return round(pb_val, 2), round(g1 * 100.0, 1), round(g_l * 100.0, 1)


# Backwards-compatible alias
h_model_justified_pb = residual_income_justified_pb


def reverse_dcf_implied_growth(pb: float, roe_pct: float, coe_pct: float) -> float | None:
    """Solve single-stage P/B = (ROE - g) / (CoE - g) for market-implied perpetual growth `g` (%)."""
    if pb <= 0 or abs(pb - 1.0) < 0.05:
        return None
    g = (pb * coe_pct - roe_pct) / (pb - 1.0)
    if -15.0 <= g <= 25.0:
        return round(g, 1)
    return None


def evaluate_valuation(
    fund: dict[str, Any],
    *,
    is_lender_bfsi: bool,
    is_asset_light: bool = False,
    is_cyclical: bool = False,
    risk_free_rate_pct: float = 6.8,
    cost_of_equity_pct: float = 12.0,
    max_terminal_growth_pct: float = 6.0,
) -> dict[str, Any]:
    """Rule-based valuation model with transparent Gordon-Growth math."""
    cmp_val = fund.get("cmp")
    pe = fund.get("pe_ratio")
    ind_pe = fund.get("industry_pe")
    pb = fund.get("pb_ratio")
    roe = fund.get("roe")
    peg = fund.get("peg_ratio")
    eps = fund.get("eps")
    bvps = fund.get("book_value")
    div_yield = fund.get("dividend_yield")

    parts: list[tuple[float | None, float]] = []
    reasons: list[str] = []

    # 1. P/E vs. Industry P/E
    if is_valid_number(pe) and float(pe) > 0 and is_valid_number(ind_pe) and float(ind_pe) > 0:
        rel_pe = float(pe) / float(ind_pe)
        parts.append((linear_scale(rel_pe, 0.55, 1.55, invert=True), 0.30 if not is_lender_bfsi else 0.25))
        pct_vs = (rel_pe - 1.0) * 100.0
        reasons.append(f"P/E {float(pe):.1f}x vs Ind {float(ind_pe):.1f}x ({abs(pct_vs):.0f}% {'disc' if pct_vs < 0 else 'prem'})")
    elif is_valid_number(pe) and float(pe) > 0:
        parts.append((linear_scale(float(pe), 10.0, 55.0, invert=True), 0.25))
        reasons.append(f"P/E {float(pe):.1f}x (no peer median)")

    # 2. PEG Ratio
    if is_valid_number(peg) and float(peg) > 0:
        peg_f = float(peg)
        parts.append((linear_scale(peg_f, 0.5, 3.0, invert=True), 0.25 if not is_lender_bfsi else 0.18))
        tag = "attractive" if peg_f < 1.0 else ("fair" if peg_f <= 2.0 else "rich")
        reasons.append(f"PEG {peg_f:.2f} ({tag})")

    # 1b. Own 5-Year Historical Median P/E (mitigates cross-sector valuation tilt when populated)
    med_pe = fund.get("median_pe_5y")
    if is_valid_number(pe) and float(pe) > 0 and is_valid_number(med_pe) and float(med_pe) > 0:
        hist_rel = float(pe) / float(med_pe)
        parts.append((linear_scale(hist_rel, 0.65, 1.45, invert=True), 0.16))
        reasons.append(f"P/E vs own 5Y med {float(med_pe):.1f}x ({(hist_rel - 1)*100:+.0f}%)")

    # 3. Two-Stage H-Model Justified P/B (mitigates flat 6% growth cap against high-ROE compounders)
    if is_valid_number(pb) and float(pb) > 0 and is_valid_number(roe) and float(roe) > 0:
        prof_g = float(fund["profit_cagr_3y"]) if is_valid_number(fund.get("profit_cagr_3y")) else None
        just_pb, gs_used, gl_used = h_model_justified_pb(
            float(roe),
            cost_of_equity_pct,
            near_term_g_pct=prof_g,
            long_term_g_pct=max_terminal_growth_pct,
        )
        pb_vs_fair = float(pb) / just_pb
        pb_wt = 0.37 if is_lender_bfsi else (0.12 if is_asset_light else 0.22)
        parts.append((linear_scale(pb_vs_fair, 0.50, 2.20, invert=True), pb_wt))
        imp_g = reverse_dcf_implied_growth(float(pb), float(roe), cost_of_equity_pct)
        imp_txt = f", impl g={imp_g:.1f}%" if imp_g is not None else ""
        reasons.append(f"P/B {float(pb):.2f}x vs 2-stage RI fair {just_pb:.2f}x (g={gs_used:.1f}%->{gl_used:.1f}%{imp_txt})")

    # 4. Earnings Yield vs. Risk-Free Rate (10Y G-Sec)
    earnings_yield_pct: float | None = None
    if is_valid_number(pe) and float(pe) > 0:
        earnings_yield_pct = round(100.0 / float(pe), 2)
        ey_spread = earnings_yield_pct - risk_free_rate_pct
        parts.append((linear_scale(ey_spread, -4.8, 3.5), 0.18 if is_asset_light else 0.13))
        reasons.append(f"EY {earnings_yield_pct:.1f}% vs {risk_free_rate_pct:.1f}% G-Sec")

    # 5. Graham Number (skipped in weight for asset-light compounders so high-ROE firms aren't distorted!)
    graham_number: float | None = None
    if is_valid_number(eps) and is_valid_number(bvps) and float(eps) > 0 and float(bvps) > 0:
        graham_number = round(math.sqrt(22.5 * float(eps) * float(bvps)), 2)
        if not is_asset_light and is_valid_number(cmp_val) and float(cmp_val) > 0:
            gn_ratio = float(cmp_val) / graham_number
            parts.append((linear_scale(gn_ratio, 0.65, 2.40, invert=True), 0.10 if not is_lender_bfsi else 0.07))
            reasons.append(f"Graham ₹{graham_number:,.0f}")
        elif is_asset_light:
            reasons.append("Asset-light (Graham omitted)")

    if is_valid_number(div_yield) and float(div_yield) >= 2.5:
        parts.append((linear_scale(float(div_yield), 0.5, 5.5), 0.06))

    val_score = round(float(np.clip(_weighted_mean(parts, default=50.0), 0.0, 100.0)), 2)

    # Cyclical peak-earnings caution (prevents value-trap low P/E over-confidence)
    if is_cyclical and is_valid_number(pe) and float(pe) < 10.0:
        reasons.append("Cyclical low-P/E caution (verify mid-cycle margins)")

    return {
        "valuation_score": val_score,
        "valuation_status": classify_valuation_status(val_score),
        "valuation_justification": "; ".join(reasons) if reasons else "Insufficient valuation multiples.",
        "earnings_yield_pct": earnings_yield_pct,
        "graham_number": graham_number,
    }


# ---------------------------------------------------------------------------
# Orthogonalized 4-Pillar Scoring (No Factor Double-Counting!)
# ---------------------------------------------------------------------------
def score_fundamentals_absolute(fund: dict[str, Any], *, is_lender_bfsi: bool, is_cap_intensive: bool) -> float:
    """4 distinct, non-overlapping fundamental pillars (0–100):
        1. Profitability / Returns on Capital (30%)
        2. Earnings & Sales Growth (30%)
        3. Balance-Sheet / Asset Quality (25%)
        4. Governance & Ownership (15%)  — missing pledge = conservative 40.0 (NOT 75!)
    """
    # Pillar 4: Governance (shared)
    pledge = fund.get("promoter_pledge_pct")
    pledge_s = linear_scale(pledge, 0.0, 20.0, invert=True) if is_valid_number(pledge) else 40.0
    inst_s = linear_scale(fund.get("fii_dii_holding_pct"), 5.0, 65.0)
    gov_pillar = _weighted_mean([(pledge_s, 0.65), (inst_s, 0.35)], default=45.0)

    # Pillar 2: Growth (single blended pillar instead of counting growth 4 times)
    rev3 = linear_scale(fund.get("revenue_cagr_3y"), 0.0, 22.0)
    prof3 = linear_scale(fund.get("profit_cagr_3y"), -5.0, 28.0)
    q_prof = linear_scale(fund.get("qtr_profit_yoy_pct"), -20.0, 28.0)
    growth_pillar = _weighted_mean([(rev3, 0.35), (prof3, 0.40), (q_prof, 0.25)], default=50.0)

    if is_lender_bfsi:
        # Real banking metrics: ROE + NIM (profitability); GNPA, NNPA, CASA, CAR (asset quality)
        roe_s = linear_scale(fund.get("roe"), 6.0, 20.0)
        nim_s = linear_scale(fund.get("nim_pct"), 2.2, 4.8)
        prof_pillar = _weighted_mean([(roe_s, 0.65), (nim_s, 0.35)], default=50.0)

        gnpa_s = linear_scale(fund.get("gnpa_pct"), 0.8, 5.5, invert=True)
        nnpa_s = linear_scale(fund.get("nnpa_pct"), 0.2, 2.0, invert=True)
        casa_s = linear_scale(fund.get("casa_pct"), 25.0, 50.0)
        car_s = linear_scale(fund.get("car_pct"), 11.5, 19.0)
        # Screener free pages auto-populate GNPA/NNPA only; NIM/CASA/CAR default None unless provided!
        health_pillar = _weighted_mean(
            [(gnpa_s, 0.35), (nnpa_s, 0.30), (casa_s, 0.15), (car_s, 0.20)],
            default=48.0,
        )
    else:
        # Single profitability pillar using ROCE (capital efficiency) & ROE (equity return) — not 4 copies!
        roce_s = linear_scale(fund.get("roce"), 6.0, 36.0)
        roe_s = linear_scale(fund.get("roe"), 6.0, 32.0)
        prof_pillar = _weighted_mean([(roce_s, 0.55), (roe_s, 0.45)], default=50.0)

        de_hi = 3.5 if is_cap_intensive else 2.0
        nd_hi = 5.5 if is_cap_intensive else 3.5
        de_s = linear_scale(fund.get("debt_to_equity"), 0.0, de_hi, invert=True)
        nd_s = linear_scale(fund.get("net_debt_to_ebitda"), -0.5, nd_hi, invert=True)
        ic_s = linear_scale(fund.get("interest_coverage"), 1.5, 20.0)
        fcf = fund.get("free_cash_flow")
        ocf = fund.get("operating_cash_flow")
        cf_s = 85.0 if (is_valid_number(fcf) and float(fcf) > 0) else (
            60.0 if (is_valid_number(ocf) and float(ocf) > 0) else 20.0
        )
        health_pillar = _weighted_mean(
            [(nd_s, 0.35), (de_s, 0.20), (ic_s, 0.20), (cf_s, 0.25)],
            default=48.0,
        )

    total = 0.30 * prof_pillar + 0.30 * growth_pillar + 0.25 * health_pillar + 0.15 * gov_pillar
    return round(float(np.clip(total, 0.0, 100.0)), 2)




def compute_quality_and_horizon_fit(
    fund: dict[str, Any],
    *,
    is_lender_bfsi: bool,
    f_score: float,
    v_score: float,
    t_score: float,
) -> dict[str, Any]:
    """Compute Piotroski-style 9-point Fundamental Quality Grade and Long-Term vs Short-Term Horizon Fit."""
    pts = 0
    checks = 0
    def _chk(cond: bool | None) -> None:
        nonlocal pts, checks
        if cond is None:
            return
        checks += 1
        if cond:
            pts += 1

    roe = fund.get("roe")
    roce = fund.get("roce")
    rev_g = fund.get("revenue_cagr_3y")
    prof_g = fund.get("profit_cagr_3y")
    q_prof = fund.get("qtr_profit_yoy_pct")
    pledge = fund.get("promoter_pledge_pct")
    de = fund.get("debt_to_equity")
    ocf = fund.get("operating_cash_flow")
    fcf = fund.get("free_cash_flow")
    ic = fund.get("interest_coverage")

    _chk(float(roe) >= 15.0 if is_valid_number(roe) else None)
    _chk(float(rev_g) >= 10.0 if is_valid_number(rev_g) else None)
    _chk(float(prof_g) >= 12.0 if is_valid_number(prof_g) else None)
    _chk(float(q_prof) > 0.0 if is_valid_number(q_prof) else None)
    _chk(float(pledge) <= 5.0 if is_valid_number(pledge) else None)

    if is_lender_bfsi:
        gnpa = fund.get("gnpa_pct")
        nnpa = fund.get("nnpa_pct")
        _chk(float(gnpa) <= 3.0 if is_valid_number(gnpa) else None)
        _chk(float(nnpa) <= 1.0 if is_valid_number(nnpa) else None)
    else:
        _chk(float(roce) >= 15.0 if is_valid_number(roce) else None)
        _chk(float(de) <= 0.8 if is_valid_number(de) else None)
        _chk(float(ocf) > 0.0 if is_valid_number(ocf) else None)
        _chk((float(fcf) > 0.0) if is_valid_number(fcf) else (float(ic) >= 4.0 if is_valid_number(ic) else None))

    ratio = (pts / checks) if checks > 0 else 0.5
    score_9 = int(round(ratio * 9))
    if score_9 >= 8:
        grade = "A+"
    elif score_9 >= 7:
        grade = "A"
    elif score_9 >= 5:
        grade = "B"
    elif score_9 >= 3:
        grade = "C"
    else:
        grade = "D"

    lt_ok = f_score >= 62.0 and v_score >= 48.0 and score_9 >= 6
    st_ok = t_score >= 60.0
    if lt_ok and st_ok:
        fit = "Dual Horizon (Long-Term Core + Short-Term Swing)"
    elif lt_ok:
        fit = "Long-Term Core Investment"
    elif st_ok:
        fit = "Short-Term Swing / Intraday Tactical"
    else:
        fit = "Watchlist / Defensive"

    return {"quality_score_9": score_9, "quality_grade": grade, "horizon_fit": fit}


def score_technicals_absolute(tech: dict[str, Any]) -> float:
    """4 orthogonalized technical pillars (fixes `or 50.0` falsy-zero bug & double-counting):
        1. Trend & Momentum composite (40%) — single combined factor
        2. Volume & Institutional Delivery (25%)
        3. Relative Strength vs. NIFTY 50 (20%)
        4. Volatility & Structure / Band Position (15%)
    """
    cmp_v = tech.get("cmp")
    ema20 = tech.get("ema_20")
    sma50 = tech.get("sma_50")
    sma200 = tech.get("sma_200")
    rsi = tech.get("rsi_14")
    macd = tech.get("macd")
    macd_sig = tech.get("macd_signal")
    macd_hist = tech.get("macd_hist")
    vr = tech.get("volume_ratio")
    deliv = tech.get("delivery_pct")
    rs_nifty = tech.get("relative_strength_vs_nifty")
    bb_status = str(tech.get("bb_status") or "")
    atr_pct = tech.get("atr_pct")

    # Pillar 1: Trend + Momentum (counted ONCE as 40%)
    t_pts, t_max = 0.0, 0.0
    if is_valid_number(cmp_v):
        c = float(cmp_v)
        for ma, wt in ((ema20, 25.0), (sma50, 35.0), (sma200, 40.0)):
            if is_valid_number(ma):
                t_max += wt
                if c > float(ma):
                    t_pts += wt
    ma_score = (t_pts / t_max * 100.0) if t_max > 0 else 50.0

    rsi_score: float | None = None
    if is_valid_number(rsi):
        r = float(rsi)
        if 52.0 <= r <= 68.0:
            rsi_score = 86.0 - abs(r - 60.0) * 1.2
        elif 68.0 < r <= 75.0:
            rsi_score = 72.0 - (r - 68.0) * 2.5
        elif r > 75.0:
            rsi_score = max(35.0, 54.0 - (r - 75.0) * 2.0)
        elif 42.0 <= r < 52.0:
            rsi_score = 48.0 + (r - 42.0) * 2.5
        elif 28.0 <= r < 42.0:
            rsi_score = 20.0 + (r - 28.0) * 2.0
        else:
            rsi_score = 16.0

    macd_score: float | None = None
    if is_valid_number(macd) and is_valid_number(macd_sig):
        m, ms = float(macd), float(macd_sig)
        h = float(macd_hist) if is_valid_number(macd_hist) else (m - ms)
        if m > ms and h > 0:
            macd_score = 84.0 if m > 0 else 70.0
        elif m < ms and h < 0:
            macd_score = 16.0 if m < 0 else 30.0
        else:
            macd_score = 50.0

    trend_mom_pillar = _weighted_mean([(ma_score, 0.50), (rsi_score, 0.25), (macd_score, 0.25)], default=50.0)

    # Pillar 2: Volume, Institutional Delivery & Daily Order-Flow Imbalance (CLV-OFI proxy)
    vol_score: float | None = None
    if is_valid_number(vr):
        scaled = linear_scale(float(vr), 0.7, 2.2, invert=(ma_score < 50.0))
        vol_score = scaled if scaled is not None else 50.0
    deliv_score = linear_scale(deliv, 25.0, 68.0)
    ofi_s = linear_scale(tech.get("ofi_proxy"), -0.55, 0.55)
    volume_pillar = _weighted_mean([(vol_score, 0.40), (deliv_score, 0.30), (ofi_s, 0.30)], default=50.0)

    # Pillar 3: Relative Strength vs. NIFTY 50 (distinct market-neutral factor)
    rs_scaled = linear_scale(rs_nifty, 0.85, 1.18)
    rs_pillar = rs_scaled if rs_scaled is not None else 50.0

    # Pillar 4: Yang-Zhang Volatility, Band Structure & Microstructure Liquidity (Corwin-Schultz / Amihud)
    yz_vol = tech.get("yang_zhang_vol_pct")
    vol_eff_s = linear_scale(yz_vol, 14.0, 58.0, invert=True) if is_valid_number(yz_vol) else linear_scale(atr_pct, 1.0, 4.5, invert=True)
    band_s = (
        75.0 if bb_status == "Upper Breakout"
        else (65.0 if bb_status == "Tight Squeeze"
              else (25.0 if bb_status == "Lower Breakdown" else 52.0))
    )
    cs_s = linear_scale(tech.get("corwin_schultz_bps"), 10.0, 140.0, invert=True)
    amihud_s = linear_scale(tech.get("amihud_illiq"), 0.05, 8.0, invert=True)
    micro_s = _weighted_mean([(cs_s, 0.55), (amihud_s, 0.45)], default=50.0) if (cs_s is not None or amihud_s is not None) else None
    vol_struct_pillar = _weighted_mean([(vol_eff_s, 0.40), (band_s, 0.35), (micro_s, 0.25)], default=50.0)

    total = 0.40 * trend_mom_pillar + 0.25 * volume_pillar + 0.20 * rs_pillar + 0.15 * vol_struct_pillar
    return round(float(np.clip(total, 0.0, 100.0)), 2)


def _apply_sector_percentile_blend(
    bundle: dict[str, dict[str, Any]],
    *,
    min_group: int,
    blend_weight: float,
    ic: float = 0.05,
) -> None:
    """Barra/Aladdin cross-sectional winsorized Z-score standardization & Grinold-Kahn alpha.

    1. Standardizes Fundamental, Valuation, and Technical pillars cross-sectionally using
       MAD-robust, sector-neutralized winsorized Z-scores (clipped at +/- 3 sigma).
    2. Maps Fundamental and Technical Z-scores via exact Normal CDF Phi(z)*100 and blends
       with absolute quality anchors (Valuation stays absolute so status cutoffs remain exact).
    3. Computes composite `factor_zscore` and Grinold-Kahn annualized expected alpha:
           E[alpha_i] = IC * sigma_YZ,i * z_composite,i
    """
    if not bundle:
        return
    if len(bundle) < 3 or blend_weight <= 0:
        for t, item in bundle.items():
            item["factor_zscore"] = 0.0
            item["expected_alpha_pct"] = 0.0
        return

    df = pd.DataFrame(
        [
            {
                "ticker": t,
                "sector": item["sector"],
                "f_abs": item["fundamental_score"],
                "v_abs": item["valuation"]["valuation_score"],
                "t_abs": item["technical_score"],
            }
            for t, item in bundle.items()
        ]
    )

    f_z = sector_neutral_zscore(df["f_abs"], df["sector"], min_group=min_group)
    v_z = sector_neutral_zscore(df["v_abs"], df["sector"], min_group=min_group)
    t_z = sector_neutral_zscore(df["t_abs"], df["sector"], min_group=min_group)

    df["f_z"] = f_z.fillna(0.0)
    df["v_z"] = v_z.fillna(0.0)
    df["t_z"] = t_z.fillna(0.0)
    df["factor_zscore"] = (0.45 * df["f_z"] + 0.20 * df["v_z"] + 0.35 * df["t_z"]).clip(-3.0, 3.0)

    for col_abs, col_z, key_out in (
        ("f_abs", "f_z", "fundamental_score"),
        ("t_abs", "t_z", "technical_score"),
    ):
        blended = []
        for _, row in df.iterrows():
            z_cdf = zscore_to_cdf_score(float(row[col_z]))
            val = (1.0 - blend_weight) * float(row[col_abs]) + blend_weight * z_cdf
            blended.append(round(float(np.clip(val, 0.0, 100.0)), 2))
        df[key_out] = blended

    for row in df.to_dict(orient="records"):
        t = str(row["ticker"])
        bundle[t]["fundamental_score"] = float(row["fundamental_score"])
        bundle[t]["technical_score"] = float(row["technical_score"])
        fz = round(float(row["factor_zscore"]), 3)
        bundle[t]["factor_zscore"] = fz
        tech = bundle[t].get("technicals", {})
        ann_vol = tech.get("yang_zhang_vol_pct")
        if not is_valid_number(ann_vol) and is_valid_number(tech.get("atr_pct")):
            ann_vol = float(tech["atr_pct"]) * math.sqrt(252.0)
        bundle[t]["expected_alpha_pct"] = grinold_kahn_expected_alpha(fz, float(ann_vol) if is_valid_number(ann_vol) else 25.0, ic=ic)
        bundle[t]["prelim_score"] = round(
            0.45 * bundle[t]["fundamental_score"]
            + 0.20 * bundle[t]["valuation"]["valuation_score"]
            + 0.35 * bundle[t]["technical_score"],
            2,
        )


class EquityAnalysisEngine:
    """Phase 3 orchestrator strictly scoped to current-run verified tickers & as-of date."""

    def __init__(self, cfg: AnalysisConfig, db: DatabaseManager) -> None:
        self.cfg = cfg
        self.db = db

    def run(
        self,
        *,
        run_date: str,
        tickers: list[str] | None,
        benchmark_df: pd.DataFrame,
        audit_df: pd.DataFrame,
        as_of_cutoff: str | None = None,
        fund_as_of_date: str | None = None,
    ) -> dict[str, dict[str, Any]]:
        fund_df = self.db.fetch_latest_fundamentals(tickers=tickers, as_of_date=fund_as_of_date or run_date)
        if fund_df.empty:
            return {}

        quarantined = set()
        if not audit_df.empty:
            quarantined = set(audit_df.loc[audit_df["overall_status"] == "QUARANTINED", "ticker"].tolist())

        bench_close = pd.Series(dtype=float)
        if benchmark_df is not None and not benchmark_df.empty:
            bdf = benchmark_df.copy()
            if as_of_cutoff:
                bdf = bdf[bdf["date"] <= as_of_cutoff]
            if not bdf.empty:
                bench_close = bdf.set_index("date")["close"].sort_index()

        tech_rows: list[dict[str, Any]] = []
        bundle: dict[str, dict[str, Any]] = {}

        for fund in fund_df.to_dict(orient="records"):
            ticker = str(fund["ticker"])
            if ticker in quarantined:
                logger.info("Skipping Phase 3 for quarantined ticker %s", ticker)
                continue

            ohlcv = self.db.fetch_ohlcv(ticker, as_of_date=as_of_cutoff)
            if ohlcv.empty:
                continue

            tech = self._compute_ticker_technicals(ticker, run_date, ohlcv, bench_close)
            tech_rows.append(tech)

            fund_enriched = dict(fund)
            if not is_valid_number(fund_enriched.get("cmp")) and is_valid_number(tech.get("cmp")):
                fund_enriched["cmp"] = tech["cmp"]

            is_lender = bool(fund.get("is_lender_bfsi"))
            is_cap_int = bool(fund.get("is_capital_intensive"))
            is_asset_lt = bool(fund.get("is_asset_light"))
            is_cyc = bool(fund.get("is_cyclical"))

            val_info = evaluate_valuation(
                fund_enriched,
                is_lender_bfsi=is_lender,
                is_asset_light=is_asset_lt,
                is_cyclical=is_cyc,
                risk_free_rate_pct=self.cfg.risk_free_rate_pct,
                cost_of_equity_pct=self.cfg.cost_of_equity_pct,
                max_terminal_growth_pct=self.cfg.max_terminal_growth_pct,
            )
            f_abs = score_fundamentals_absolute(
                fund_enriched,
                is_lender_bfsi=is_lender,
                is_cap_intensive=is_cap_int,
            )
            t_abs = score_technicals_absolute(tech)

            bundle[ticker] = {
                "company_name": fund.get("company_name") or ticker,
                "sector": fund.get("sector") or "Other",
                "industry": fund.get("industry") or "Other",
                "fin_type": fund.get("fin_type") or "NON_FIN",
                "is_lender_bfsi": is_lender,
                "is_capital_intensive": is_cap_int,
                "is_asset_light": is_asset_lt,
                "is_cyclical": is_cyc,
                "is_fno_eligible": None if pd.isna(fund.get("is_fno_eligible")) else bool(fund.get("is_fno_eligible")),
                "in_fno_ban": bool(fund.get("in_fno_ban")),
                "surveillance_flag": str(fund.get("surveillance_flag") or "NONE").upper(),
                "price_band_pct": fund.get("price_band_pct"),
                "next_earnings_date": fund.get("next_earnings_date"),
                "ex_corp_action_date": fund.get("ex_corp_action_date"),
                "corp_action_note": fund.get("corp_action_note"),
                "market_cap_cr": fund.get("market_cap_cr"),
                "market_cap_category": fund.get("market_cap_category") or "Unclassified",
                "fundamentals": fund_enriched,
                "technicals": tech,
                "fundamental_score": f_abs,
                "valuation": val_info,
                "technical_score": t_abs,
                "prelim_score": round(0.45 * f_abs + 0.20 * val_info["valuation_score"] + 0.35 * t_abs, 2),
            }

        # Apply sector-relative cross-sectional percentile blend (keeps Valuation absolute so labels match!)
        _apply_sector_percentile_blend(
            bundle,
            min_group=self.cfg.sector_percentile_min_group,
            blend_weight=self.cfg.cross_sectional_blend,
        )

        if tech_rows:
            self.db.upsert_many("technical_indicators", tech_rows)
        logger.info("Phase 3 analyzed %d verified tickers (sector-relative blend=%.0f%%).", len(bundle), self.cfg.cross_sectional_blend * 100)
        return bundle

    def _compute_ticker_technicals(
        self,
        ticker: str,
        calc_date: str,
        ohlcv: pd.DataFrame,
        bench_close: pd.Series,
    ) -> dict[str, Any]:
        df = ohlcv.sort_values("date").reset_index(drop=True)
        open_s = df["open"].astype(float)
        close = df["close"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        vol = df["volume"].astype(float)

        sma20 = close.rolling(20, min_periods=20).mean()
        sma50 = close.rolling(50, min_periods=50).mean()
        sma200 = close.rolling(200, min_periods=200).mean()
        ema20 = close.ewm(span=20, adjust=False, min_periods=20).mean()
        ema50 = close.ewm(span=50, adjust=False, min_periods=50).mean()

        if self.cfg.ta_backend == "pandas-ta":
            try:
                import pandas_ta as ta  # type: ignore

                rsi_s = ta.rsi(close, length=14)
                atr_s = ta.atr(high, low, close, length=14)
            except Exception:
                rsi_s = compute_rsi(close, 14)
                atr_s = compute_atr(high, low, close, 14)
        else:
            rsi_s = compute_rsi(close, 14)
            atr_s = compute_atr(high, low, close, 14)

        macd_l, macd_sig, macd_hist = compute_macd(close)
        bb_up, bb_mid, bb_lo = compute_bollinger(close, 20, 2.0)

        avg_vol_20 = vol.rolling(20, min_periods=20).mean()
        last_open = float(open_s.iloc[-1])
        last_close = float(close.iloc[-1])
        last_high = float(high.iloc[-1])
        last_low = float(low.iloc[-1])
        last_vol = float(vol.iloc[-1])
        last_avg_vol = float(avg_vol_20.iloc[-1]) if pd.notna(avg_vol_20.iloc[-1]) else last_vol

        # EXPLICIT `is not None` — preserves exact 0.0 volume ratio!
        vr_raw = safe_div(last_vol, last_avg_vol)
        vol_ratio = vr_raw if vr_raw is not None else 0.0
        avg_turnover_cr = (last_close * last_avg_vol) / 1e7

        # Intraday-specific structure metrics (PDH, PDL, opening gap %, 14D range %)
        prev_high = float(high.iloc[-2]) if len(df) >= 2 else last_high
        prev_low = float(low.iloc[-2]) if len(df) >= 2 else last_low
        prev_close = float(close.iloc[-2]) if len(df) >= 2 else last_close
        gap_pct = ((last_open - prev_close) / prev_close * 100.0) if prev_close > 0 else 0.0
        intra_rng_14 = ((high - low) / close.replace(0.0, np.nan) * 100.0).rolling(14, min_periods=14).mean().iloc[-1]

        deliv_valid = df["delivery_pct"].dropna()
        last_deliv = float(deliv_valid.iloc[-1]) if not deliv_valid.empty else None

        bb_u_v = float(bb_up.iloc[-1]) if pd.notna(bb_up.iloc[-1]) else None
        bb_m_v = float(bb_mid.iloc[-1]) if pd.notna(bb_mid.iloc[-1]) else None
        bb_l_v = float(bb_lo.iloc[-1]) if pd.notna(bb_lo.iloc[-1]) else None
        bb_width = (
            ((bb_u_v - bb_l_v) / bb_m_v) * 100.0
            if (bb_u_v is not None and bb_l_v is not None and bb_m_v is not None and bb_m_v > 0)
            else None
        )
        bb_status = "Inside Bands"
        if bb_u_v is not None and last_close >= bb_u_v:
            bb_status = "Upper Breakout"
        elif bb_l_v is not None and last_close <= bb_l_v:
            bb_status = "Lower Breakdown"
        elif bb_width is not None and bb_width < 6.5:
            bb_status = "Tight Squeeze"

        win_52w = df.tail(min(252, len(df)))
        high_52w = float(win_52w["high"].max())
        low_52w = float(win_52w["low"].min())
        pct_from_52w = ((last_close - high_52w) / high_52w * 100.0) if high_52w > 0 else 0.0

        pivot = (last_high + last_low + last_close) / 3.0
        swing_20_low = float(df["low"].tail(20).min())
        swing_20_high = float(df["high"].tail(20).max())
        s1 = 2 * pivot - last_high
        r1 = 2 * pivot - last_low
        # Genuine structural S/R from pivot + 20D swing range
        support = round(max(0.05, min(s1, last_close * 0.992) if s1 >= swing_20_low else swing_20_low), 2)
        resistance = round(max(r1, last_close * 1.008) if r1 <= swing_20_high else swing_20_high, 2)

        s50_v = float(sma50.iloc[-1]) if pd.notna(sma50.iloc[-1]) else None
        s200_v = float(sma200.iloc[-1]) if pd.notna(sma200.iloc[-1]) else None
        e20_v = float(ema20.iloc[-1]) if pd.notna(ema20.iloc[-1]) else None

        if e20_v is not None and s50_v is not None and s200_v is not None:
            if last_close > e20_v and last_close > s50_v and last_close > s200_v:
                trend_signal = "Strong Uptrend"
            elif last_close > s50_v and last_close > s200_v:
                trend_signal = "Uptrend"
            elif last_close < e20_v and last_close < s50_v and last_close < s200_v:
                trend_signal = "Downtrend"
            else:
                trend_signal = "Sideways / Transition"
        else:
            trend_signal = "Insufficient History"

        cross_status = "Neutral"
        if len(df) >= 10 and s50_v is not None and s200_v is not None and pd.notna(sma50.iloc[-10]) and pd.notna(sma200.iloc[-10]):
            prev_diff = float(sma50.iloc[-10] - sma200.iloc[-10])
            curr_diff = s50_v - s200_v
            if prev_diff <= 0 < curr_diff:
                cross_status = "Recent Golden Cross"
            elif prev_diff >= 0 > curr_diff:
                cross_status = "Recent Death Cross"
            elif curr_diff > 0:
                cross_status = "Bullish Stack (50 > 200)"
            else:
                cross_status = "Bearish Stack (50 < 200)"

        rs_nifty: float | None = None
        if not bench_close.empty and len(df) > 20:
            stk_idx = df.set_index("date")["close"]
            joined = pd.concat([stk_idx.rename("stk"), bench_close.rename("idx")], axis=1).dropna()
            if len(joined) > 15:
                k = min(self.cfg.rs_lookback_days, len(joined) - 1)
                stk_r = joined["stk"].iloc[-1] / joined["stk"].iloc[-1 - k]
                idx_r = joined["idx"].iloc[-1] / joined["idx"].iloc[-1 - k]
                if idx_r > 0:
                    rs_nifty = round(float(stk_r / idx_r), 3)

        atr_v = float(atr_s.iloc[-1]) if pd.notna(atr_s.iloc[-1]) else round(last_close * 0.018, 2)
        atr_pct = (atr_v / last_close * 100.0) if last_close > 0 else None

        # Daily HFT / Stat-Arb Microstructure Proxies (Marc 5 v3.0)
        yz_vol = yang_zhang_volatility(open_s, high, low, close, window=20, annualize=True)
        cs_bps = corwin_schultz_spread(high, low, window=20)
        amihud = amihud_illiquidity(close, vol, window=20)
        kyle_lam = kyles_lambda_proxy(open_s, close, vol, window=20)
        ofi = order_flow_imbalance_proxy(high, low, close, vol, window=10)
        ou = ornstein_uhlenbeck_stats(close, window=60)
        pro_intra = compute_pro_intraday_suite(df)

        def _r(val: Any, nd: int = 2) -> float | None:
            return round(float(val), nd) if (val is not None and pd.notna(val) and math.isfinite(float(val))) else None

        return {
            "ticker": ticker,
            "calc_date": calc_date,
            "cmp": _r(last_close),
            "prev_day_high": _r(prev_high),
            "prev_day_low": _r(prev_low),
            "prev_day_close": _r(prev_close),
            "gap_pct": _r(gap_pct),
            "intraday_range_14d_pct": _r(intra_rng_14),
            "sma_20": _r(sma20.iloc[-1]),
            "sma_50": _r(s50_v),
            "sma_200": _r(s200_v),
            "ema_20": _r(e20_v),
            "ema_50": _r(ema50.iloc[-1]),
            "rsi_14": _r(rsi_s.iloc[-1]),
            "macd": _r(macd_l.iloc[-1], 3),
            "macd_signal": _r(macd_sig.iloc[-1], 3),
            "macd_hist": _r(macd_hist.iloc[-1], 3),
            "bb_upper": _r(bb_u_v),
            "bb_middle": _r(bb_m_v),
            "bb_lower": _r(bb_l_v),
            "bb_width_pct": _r(bb_width),
            "atr_14": _r(atr_v),
            "atr_pct": _r(atr_pct),
            "avg_volume_20d": _r(last_avg_vol, 0),
            "avg_turnover_cr": _r(avg_turnover_cr, 2),
            "current_volume": _r(last_vol, 0),
            "volume_ratio": _r(vol_ratio, 2),
            "delivery_pct": _r(last_deliv, 2),
            "relative_strength_vs_nifty": rs_nifty,
            "high_52w": _r(high_52w),
            "low_52w": _r(low_52w),
            "pct_from_52w_high": _r(pct_from_52w, 2),
            "support_level": support,
            "resistance_level": resistance,
            "pivot_point": _r(pivot),
            "trend_signal": trend_signal,
            "golden_death_cross": cross_status,
            "bb_status": bb_status,
            "yang_zhang_vol_pct": yz_vol,
            "corwin_schultz_bps": cs_bps,
            "amihud_illiq": amihud,
            "kyles_lambda": kyle_lam,
            "ofi_proxy": ofi,
            "ou_half_life_days": ou["ou_half_life_days"],
            "ou_zscore": ou["ou_zscore"],
            **pro_intra,
        }
