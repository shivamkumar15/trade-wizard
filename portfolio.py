"""Portfolio Construction & Risk Management Engine (Marc 5 — v2.3, Phase 3 #9 & #10).

Capabilities:
    * Risk-based **inverse-volatility position sizing** with iterative enforcement of:
        - Maximum single-stock exposure cap (default `15%`)
        - Maximum single-sector exposure cap (default `30%`)
    * **Pairwise return correlation matrix** + automatic flagging of high-correlation pairs (`|r| > 0.75`)
    * **Annualized portfolio volatility** via full covariance matrix `sqrt(w' * Sigma * w * 252)`
    * **Portfolio-level risk metrics**:
        - Historical Maximum Drawdown (MDD %)
        - 1-day & 10-day Historical **VaR** (95% and 99%)
        - 1-day Historical **CVaR / Expected Shortfall** (95%)
        - ATR Chandelier **trailing stop-loss** reference (`highest_high_22d - 3.0 * ATR_14`)
    * **Stress testing**: Estimated beta-scaled impact under `-5%`, `-10%`, and `-20%` market shocks,
      plus worst realized historical 5-day and 20-day portfolio drawdowns
    * **Rebalancing plan**: Optional target vs. current weight & ₹ Buy/Trim deltas from CSV
"""

from __future__ import annotations

import logging
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from db import DatabaseManager
from quant_models import ledoit_wolf_covariance, portfolio_risk_decomposition
from scrapers.normalize import is_valid_number, normalize_ticker

logger = logging.getLogger(__name__)


def _apply_stock_and_sector_caps(
    raw_weights: dict[str, float],
    sectors: dict[str, str],
    *,
    max_stock_wt: float = 0.15,
    max_sector_wt: float = 0.30,
    max_iters: int = 40,
) -> dict[str, float]:
    """Iteratively project non-negative weights onto stock & sector caps while preserving <= 1.0."""
    if not raw_weights:
        return {}
    w = {k: max(0.0, float(v)) for k, v in raw_weights.items()}
    total = sum(w.values())
    if total <= 0:
        n = len(w)
        w = {k: 1.0 / n for k in w}
    else:
        w = {k: v / total for k, v in w.items()}

    # If caps themselves prevent investing 100%, leftover stays in CASH safely!
    for _ in range(max_iters):
        changed = False
        # 1. Stock cap
        excess = 0.0
        for k in list(w.keys()):
            if w[k] > max_stock_wt + 1e-9:
                excess += w[k] - max_stock_wt
                w[k] = max_stock_wt
                changed = True

        # 2. Sector cap
        sec_sum: dict[str, float] = {}
        for k, v in w.items():
            s = sectors.get(k, "Other")
            sec_sum[s] = sec_sum.get(s, 0.0) + v
        for s, stot in sec_sum.items():
            if stot > max_sector_wt + 1e-9:
                scale = max_sector_wt / stot
                for k in list(w.keys()):
                    if sectors.get(k, "Other") == s:
                        new_v = w[k] * scale
                        excess += w[k] - new_v
                        w[k] = new_v
                changed = True

        # 3. Redistribute excess ONLY to uncapped stocks inside uncapped sectors
        if excess > 1e-7:
            sec_sum = {}
            for k, v in w.items():
                s = sectors.get(k, "Other")
                sec_sum[s] = sec_sum.get(s, 0.0) + v
            room = {}
            for k, v in w.items():
                s = sectors.get(k, "Other")
                s_room = max(0.0, max_sector_wt - sec_sum.get(s, 0.0))
                k_room = max(0.0, max_stock_wt - v)
                r = min(k_room, s_room)
                if r > 1e-7:
                    room[k] = r
            room_tot = sum(room.values())
            if room_tot > 1e-7:
                alloc = min(excess, room_tot)
                for k, r_val in room.items():
                    w[k] += alloc * (r_val / room_tot)
                changed = True
        if not changed:
            break

    # Final hard clamp against floating rounding
    for k in list(w.keys()):
        w[k] = min(w[k], max_stock_wt)
    return {k: round(v, 4) for k, v in w.items()}


def load_current_holdings_csv(path: Path | None) -> dict[str, float]:
    """Load optional current holdings CSV (`symbol`, `market_value_inr` or `weight_pct`)."""
    if path is None or not path.exists():
        return {}
    try:
        df = pd.read_csv(path, comment="#")
        cols = {str(c).strip().lower(): c for c in df.columns}
        sym_c = next((v for k, v in cols.items() if k in ("symbol", "ticker")), None)
        val_c = next((v for k, v in cols.items() if "value" in k or "amount" in k), None)
        wt_c = next((v for k, v in cols.items() if "weight" in k), None)
        if not sym_c or (not val_c and not wt_c):
            return {}
        out: dict[str, float] = {}
        if val_c:
            vals = pd.to_numeric(df[val_c], errors="coerce").fillna(0.0)
            tot = float(vals.sum())
            if tot > 0:
                for sym, v in zip(df[sym_c], vals):
                    out[normalize_ticker(str(sym))] = float(v) / tot
        elif wt_c:
            wts = pd.to_numeric(df[wt_c], errors="coerce").fillna(0.0)
            for sym, v in zip(df[sym_c], wts):
                out[normalize_ticker(str(sym))] = float(v) / (100.0 if float(wts.sum()) > 1.5 else 1.0)
        return out
    except Exception as exc:
        logger.warning("Could not load current holdings CSV %s: %s", path, exc)
        return {}


class PortfolioRiskEngine:
    """Constructs capped inverse-volatility portfolios & computes VaR/CVaR/stress tests."""

    def __init__(
        self,
        db: DatabaseManager,
        *,
        capital_inr: float = 1_000_000.0,
        max_stock_weight: float = 0.15,
        max_sector_weight: float = 0.30,
        high_corr_threshold: float = 0.75,
        trailing_atr_mult: float = 3.0,
        lookback_bars: int = 252,
    ) -> None:
        self.db = db
        self.capital_inr = capital_inr
        self.max_stock_weight = max_stock_weight
        self.max_sector_weight = max_sector_weight
        self.high_corr_threshold = high_corr_threshold
        self.trailing_atr_mult = trailing_atr_mult
        self.lookback_bars = lookback_bars

    def build_portfolio(
        self,
        *,
        top_master: list[dict[str, Any]],
        analytics: dict[str, dict[str, Any]],
        benchmark_df: pd.DataFrame | None = None,
        as_of_cutoff: str | None = None,
        current_holdings: dict[str, float] | None = None,
    ) -> dict[str, Any]:
        """Construct capped risk-weighted allocation & portfolio risk diagnostics."""
        selected = [r for r in top_master if not r.get("is_disqualified") and r["ticker"] in analytics]
        if not selected:
            return {"positions": [], "cash_weight_pct": 100.0, "risk": {}, "high_corr_pairs": [], "rebalance": []}

        closes: dict[str, pd.Series] = {}
        highs_22: dict[str, float] = {}
        sectors: dict[str, str] = {}
        inv_vol_raw: dict[str, float] = {}

        for r in selected:
            tkr = r["ticker"]
            it = analytics[tkr]
            sectors[tkr] = str(it.get("sector") or "Other")
            df = self.db.fetch_ohlcv(tkr, as_of_date=as_of_cutoff).tail(self.lookback_bars)
            if len(df) >= 25:
                s = df.set_index("date")["close"].astype(float)
                closes[tkr] = s
                highs_22[tkr] = float(df["high"].astype(float).tail(22).max())
                vol = float(s.pct_change().dropna().std(ddof=1))
                inv_vol_raw[tkr] = 1.0 / max(vol, 0.004)
            else:
                atr_pct = float(it["technicals"].get("atr_pct") or 2.0) / 100.0
                inv_vol_raw[tkr] = 1.0 / max(atr_pct, 0.008)

        weights = _apply_stock_and_sector_caps(
            inv_vol_raw,
            sectors,
            max_stock_wt=self.max_stock_weight,
            max_sector_wt=self.max_sector_weight,
        )
        invested_wt = round(sum(weights.values()), 4)
        cash_wt = round(max(0.0, 1.0 - invested_wt), 4)

        positions: list[dict[str, Any]] = []
        sector_alloc: dict[str, float] = {}
        for r in selected:
            tkr = r["ticker"]
            it = analytics[tkr]
            tech = it["technicals"]
            cmp_v = float(tech.get("cmp") or it["fundamentals"].get("cmp") or 0.0)
            atr_v = float(tech.get("atr_14") or cmp_v * 0.018)
            wt = weights.get(tkr, 0.0)
            alloc_inr = round(self.capital_inr * wt, 2)
            shares = int(math.floor(alloc_inr / cmp_v)) if cmp_v > 0 else 0
            hh22 = highs_22.get(tkr, cmp_v)
            trail_sl = round(max(0.05, hh22 - self.trailing_atr_mult * atr_v), 2) if cmp_v > 0 else None
            sec = sectors[tkr]
            sector_alloc[sec] = round(sector_alloc.get(sec, 0.0) + wt * 100.0, 2)
            ann_vol_pct = (
                round(float(closes[tkr].pct_change().dropna().std(ddof=1)) * math.sqrt(252) * 100.0, 1)
                if tkr in closes
                else None
            )
            positions.append(
                {
                    "ticker": tkr,
                    "sector": sec,
                    "cmp": round(cmp_v, 2),
                    "weight_pct": round(wt * 100.0, 2),
                    "alloc_inr": alloc_inr,
                    "shares": shares,
                    "ann_vol_pct": ann_vol_pct,
                    "trailing_stop_chandelier": trail_sl,
                }
            )

        # Portfolio return series, covariance volatility, correlation, VaR/CVaR, MDD & stress tests
        risk: dict[str, Any] = {}
        high_corr_pairs: list[dict[str, Any]] = []
        hhi = round(sum((v / 100.0) ** 2 for v in sector_alloc.values()), 4)

        if len(closes) >= 2:
            ret_df = pd.DataFrame(closes).sort_index().pct_change().dropna(how="all").fillna(0.0)
            common_cols = [c for c in ret_df.columns if weights.get(c, 0.0) > 0]
            if len(ret_df) >= 20 and common_cols:
                w_vec = np.array([weights[c] for c in common_cols], dtype=float)
                sub_r = ret_df[common_cols]
                cov, lw_delta = ledoit_wolf_covariance(sub_r.values)
                port_var_daily = float(w_vec @ cov @ w_vec)
                port_vol_ann, mctr_vec, pcr_vec = portfolio_risk_decomposition(w_vec, cov * 252.0)
                ann_vol = port_vol_ann * 100.0
                param_var_95_1d = 1.6449 * math.sqrt(max(0.0, port_var_daily)) * 100.0
                param_var_99_1d = 2.3263 * math.sqrt(max(0.0, port_var_daily)) * 100.0
                mctr_map = {col: round(float(mctr_vec[idx]) * 100.0, 2) for idx, col in enumerate(common_cols)}
                pcr_map = {col: round(float(pcr_vec[idx]), 2) for idx, col in enumerate(common_cols)}
                for pos in positions:
                    pos["mctr_pct"] = mctr_map.get(pos["ticker"])
                    pos["risk_contrib_pct"] = pcr_map.get(pos["ticker"])

                port_rets = pd.Series(sub_r.values @ w_vec, index=sub_r.index)
                eq_curve = (1.0 + port_rets).cumprod()
                dd = (eq_curve / eq_curve.cummax() - 1.0) * 100.0
                max_dd = float(dd.min())

                var_95_1d = float(-np.percentile(port_rets, 5.0) * 100.0)
                var_99_1d = float(-np.percentile(port_rets, 1.0) * 100.0)
                tail_95 = port_rets[port_rets <= np.percentile(port_rets, 5.0)]
                cvar_95_1d = float(-tail_95.mean() * 100.0) if not tail_95.empty else var_95_1d
                var_95_10d = var_95_1d * math.sqrt(10.0)

                worst_5d = float(((1.0 + port_rets).rolling(5).apply(np.prod, raw=True) - 1.0).min() * 100.0) if len(port_rets) >= 5 else None
                worst_20d = float(((1.0 + port_rets).rolling(20).apply(np.prod, raw=True) - 1.0).min() * 100.0) if len(port_rets) >= 20 else None

                # Estimate beta & active tracking error vs benchmark for stress tests
                beta = invested_wt
                tracking_error_pct: float | None = None
                if benchmark_df is not None and not benchmark_df.empty:
                    bs = benchmark_df.set_index("date")["close"].astype(float).sort_index().pct_change().dropna()
                    joined = pd.concat([port_rets.rename("p"), bs.rename("b")], axis=1).dropna()
                    if len(joined) >= 20 and float(joined["b"].var(ddof=1)) > 1e-10:
                        beta = float(joined["p"].cov(joined["b"]) / joined["b"].var(ddof=1))
                        active_r = joined["p"] - joined["b"]
                        tracking_error_pct = round(float(active_r.std(ddof=1)) * math.sqrt(252.0) * 100.0, 2)

                corr_m = sub_r.corr()
                for i in range(len(common_cols)):
                    for j in range(i + 1, len(common_cols)):
                        cv = float(corr_m.iloc[i, j])
                        if math.isfinite(cv) and abs(cv) >= self.high_corr_threshold:
                            high_corr_pairs.append(
                                {"ticker_a": common_cols[i], "ticker_b": common_cols[j], "corr": round(cv, 3)}
                            )
                high_corr_pairs.sort(key=lambda x: -abs(x["corr"]))

                risk = {
                    "ann_volatility_pct": round(ann_vol, 2),
                    "lw_shrinkage_intensity": lw_delta,
                    "tracking_error_pct": tracking_error_pct,
                    "historical_mdd_pct": round(max_dd, 2),
                    "var_95_1d_pct": round(var_95_1d, 2),
                    "var_99_1d_pct": round(var_99_1d, 2),
                    "parametric_var_95_1d_pct": round(param_var_95_1d, 2),
                    "parametric_var_99_1d_pct": round(param_var_99_1d, 2),
                    "cvar_95_1d_pct": round(cvar_95_1d, 2),
                    "var_95_10d_pct": round(var_95_10d, 2),
                    "var_95_1d_inr": round(self.capital_inr * var_95_1d / 100.0, 0),
                    "beta_vs_benchmark": round(beta, 2),
                    "sector_hhi": hhi,
                    "stress_nifty_m5_pct": round(-5.0 * beta, 2),
                    "stress_nifty_m10_pct": round(-10.0 * beta, 2),
                    "stress_nifty_m20_pct": round(-20.0 * beta, 2),
                    "worst_realized_5d_pct": round(worst_5d, 2) if worst_5d is not None else None,
                    "worst_realized_20d_pct": round(worst_20d, 2) if worst_20d is not None else None,
                }

        rebalance: list[dict[str, Any]] = []
        if current_holdings is not None:
            all_syms = sorted(set(weights.keys()) | set(current_holdings.keys()))
            for sym in all_syms:
                cur_w = float(current_holdings.get(sym, 0.0))
                tgt_w = float(weights.get(sym, 0.0))
                diff_w = tgt_w - cur_w
                if abs(diff_w) < 0.005:
                    action = "HOLD"
                elif tgt_w == 0 and cur_w > 0:
                    action = "EXIT"
                elif diff_w > 0:
                    action = "BUY"
                else:
                    action = "TRIM"
                rebalance.append(
                    {
                        "ticker": sym,
                        "current_wt_pct": round(cur_w * 100.0, 2),
                        "target_wt_pct": round(tgt_w * 100.0, 2),
                        "delta_wt_pct": round(diff_w * 100.0, 2),
                        "delta_inr": round(diff_w * self.capital_inr, 0),
                        "action": action,
                    }
                )

        return {
            "capital_inr": self.capital_inr,
            "invested_weight_pct": round(invested_wt * 100.0, 2),
            "cash_weight_pct": round(cash_wt * 100.0, 2),
            "max_stock_cap_pct": round(self.max_stock_weight * 100.0, 1),
            "max_sector_cap_pct": round(self.max_sector_weight * 100.0, 1),
            "sector_allocation_pct": dict(sorted(sector_alloc.items(), key=lambda kv: -kv[1])),
            "positions": positions,
            "risk": risk,
            "high_corr_pairs": high_corr_pairs,
            "rebalance": rebalance,
        }
