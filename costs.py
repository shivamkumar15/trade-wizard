"""Indian Equity Statutory Transaction-Cost & Almgren-Chriss Market Impact Model (Marc 5 — v3.0).

Itemizes realistic NSE equity segment round-trip charges (buy + sell) as a percentage
of notional entry value:
    * Brokerage (discount broker cap approximation or flat %)
    * Securities Transaction Tax (STT) — 0.025% sell-side intraday; 0.10% both sides delivery
    * NSE exchange transaction charge (~0.00297% each side)
    * SEBI turnover charge (0.0001% each side, ₹10 / crore)
    * Stamp duty (buy-side only: 0.003% intraday; 0.015% delivery)
    * GST (18% applied to brokerage + exchange charge + SEBI fee)
    * Execution slippage:
        - Statutory baseline (`compute_indian_roundtrip_cost`), OR
        - Dynamic Almgren-Chriss + Corwin-Schultz spread model (`compute_almgren_chriss_cost`):
              Impact_rt(%) = CorwinSchultz_Spread(%) + 2 * Y * sigma_daily(%) * sqrt(Order / ADV)

Note: Statutory rates in India are periodically revised in the Union Budget / NSE circulars.
Always verify current schedule against your broker contract note.
"""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class IndianCostBreakdown:
    segment: str  # "INTRADAY" | "SWING" (delivery CNC)
    brokerage_pct: float
    stt_pct: float
    exchange_tx_pct: float
    sebi_fee_pct: float
    stamp_duty_pct: float
    gst_pct: float
    slippage_pct: float
    total_roundtrip_pct: float
    spread_component_pct: float = 0.0
    impact_component_pct: float = 0.0


def compute_indian_roundtrip_cost(
    segment: str = "SWING",
    *,
    brokerage_per_side_pct: float | None = None,
    slippage_roundtrip_pct: float | None = None,
) -> IndianCostBreakdown:
    """Return itemized NSE round-trip transaction cost (%) for INTRADAY or SWING (delivery)."""
    seg = segment.strip().upper()
    if seg == "INTRADAY":
        brok_side = 0.015 if brokerage_per_side_pct is None else brokerage_per_side_pct
        brok = 2.0 * brok_side
        stt = 0.025          # Sell side only for equity intraday
        exch = 2.0 * 0.00297
        sebi = 2.0 * 0.0001
        stamp = 0.003        # Buy side only
        slip = 0.035 if slippage_roundtrip_pct is None else slippage_roundtrip_pct
    else:
        seg = "SWING"
        brok_side = 0.0 if brokerage_per_side_pct is None else brokerage_per_side_pct
        brok = 2.0 * brok_side
        stt = 2.0 * 0.10     # Both buy & sell side for equity delivery (CNC)
        exch = 2.0 * 0.00297
        sebi = 2.0 * 0.0001
        stamp = 0.015        # Buy side only
        slip = 0.075 if slippage_roundtrip_pct is None else slippage_roundtrip_pct

    gst = 0.18 * (brok + exch + sebi)
    total = brok + stt + exch + sebi + stamp + gst + slip
    return IndianCostBreakdown(
        segment=seg,
        brokerage_pct=round(brok, 4),
        stt_pct=round(stt, 4),
        exchange_tx_pct=round(exch, 5),
        sebi_fee_pct=round(sebi, 5),
        stamp_duty_pct=round(stamp, 4),
        gst_pct=round(gst, 4),
        slippage_pct=round(slip, 4),
        total_roundtrip_pct=round(total, 4),
    )


def compute_almgren_chriss_cost(
    segment: str = "SWING",
    *,
    order_value_inr: float = 100_000.0,
    avg_daily_turnover_cr: float | None = None,
    annual_vol_pct: float | None = None,
    corwin_schultz_bps: float | None = None,
    impact_coeff: float = 0.50,
    max_slippage_pct: float = 1.50,
) -> IndianCostBreakdown:
    """Almgren-Chriss square-root market impact + Corwin-Schultz spread + Indian statutory fees.

    Dynamic execution slippage (round-trip %):
        spread_rt = max(base_spread, corwin_schultz_bps / 100.0)
        impact_rt = 2 * Y * sigma_daily_pct * sqrt(order_inr / adv_inr)
        slippage  = clip(spread_rt + impact_rt, base_slippage, max_slippage_pct)
    """
    base = compute_indian_roundtrip_cost(segment=segment)
    seg = base.segment

    # 1. Effective bid-ask spread component (Corwin-Schultz bps -> %, floored at realistic NSE tick)
    min_spread = 0.02 if seg == "INTRADAY" else 0.04
    if corwin_schultz_bps is not None and math.isfinite(corwin_schultz_bps) and corwin_schultz_bps > 0:
        # Half-spread per side * 2 legs = full effective spread (conservative cap at 0.80%)
        spread_rt = min(0.80, max(min_spread, corwin_schultz_bps / 100.0))
    else:
        spread_rt = base.slippage_pct * 0.65

    # 2. Almgren-Chriss square-root temporary/permanent market impact
    sigma_daily_pct = (
        (annual_vol_pct / math.sqrt(252.0))
        if (annual_vol_pct is not None and math.isfinite(annual_vol_pct) and annual_vol_pct > 0)
        else 1.8
    )
    adv_inr = (
        float(avg_daily_turnover_cr) * 1e7
        if (avg_daily_turnover_cr is not None and math.isfinite(avg_daily_turnover_cr) and avg_daily_turnover_cr > 0)
        else 50.0 * 1e7
    )
    participation = max(0.0, float(order_value_inr) / max(adv_inr, 1.0))
    impact_rt = 2.0 * impact_coeff * sigma_daily_pct * math.sqrt(participation)

    dynamic_slip = float(min(max_slippage_pct, max(base.slippage_pct, spread_rt + impact_rt)))
    statutory = base.brokerage_pct + base.stt_pct + base.exchange_tx_pct + base.sebi_fee_pct + base.stamp_duty_pct + base.gst_pct
    total = statutory + dynamic_slip

    return IndianCostBreakdown(
        segment=seg,
        brokerage_pct=base.brokerage_pct,
        stt_pct=base.stt_pct,
        exchange_tx_pct=base.exchange_tx_pct,
        sebi_fee_pct=base.sebi_fee_pct,
        stamp_duty_pct=base.stamp_duty_pct,
        gst_pct=base.gst_pct,
        slippage_pct=round(dynamic_slip, 4),
        total_roundtrip_pct=round(total, 4),
        spread_component_pct=round(spread_rt, 4),
        impact_component_pct=round(impact_rt, 4),
    )
