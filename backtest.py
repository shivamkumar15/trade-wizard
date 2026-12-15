"""Walk-Forward Rule, Benchmark & Strategy Validation Engine (Marc 5 — v2.3).

Addresses Checklist Items #1, #2, #4, #5, and #11:
    * **Strict indicator windows (P0)**: `sma200` uses `min_periods=200` (requires >= 200 valid
      historical trading observations — never applies premature SMA 200 filter!); `sma50=50`,
      `sma20=20`, `ema20=20`, `avg_vol_20=20`, `rsi=14`, `atr=14`. Strictly causal (`date <= sig_dt`).
    * **Point-in-time constituents (P0)**: Accepts optional `--constituents-csv`
      (`symbol,effective_date,end_date`) so removed/delisted index members are represented accurately.
      When omitted, prints an explicit SURVIVORSHIP BIAS warning.
    * **Itemized Indian statutory transaction costs (P0)**: Uses `costs.compute_indian_roundtrip_cost()`
      (brokerage, STT, NSE tx fee, SEBI fee, stamp duty, GST, slippage).
    * **Advanced backtest metrics (P1 #5)**: CAGR, Maximum Drawdown (MDD), annualized Sharpe Ratio
      (vs risk-free rate), Sortino Ratio, Win/Loss ratio, Avg Win %, Avg Loss %, Avg Holding Period,
      Exposure-Adjusted Return, benchmark comparison (NIFTY 50 / optional NIFTY 500 + equal-weight
      universe), Tracking Error & Information Ratio.
    * **Scoring validation (P0 #4)**: Quintile/tertile monotonicity table & Spearman rank correlation
      (IC) testing whether higher-scoring stocks actually outperform lower-scoring stocks.
    * **Regime-split performance (P1 #8)**: Separates returns across `BULL`, `BEAR`, and `SIDEWAYS`.
    * **Rolling Train/Test Walk-Forward (P2 #11)**: Optimizes entry threshold on training folds ONLY
      and evaluates on unseen out-of-sample test folds (no full-dataset overfitting!).
    * **Conservative stop-first assumption documented**: On daily OHLC bars where both Stop-Loss
      and Target lie inside `[low, high]`, STOP HIT wins the tie (same-bar intraday sequence unknown).
"""

from __future__ import annotations

import logging
import math
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from analyzer import compute_atr, compute_bollinger, compute_macd, compute_rsi, score_technicals_absolute
from config import ScoringConfig
from costs import compute_indian_roundtrip_cost
from db import DatabaseManager
from scrapers.normalize import normalize_ticker

logger = logging.getLogger(__name__)


def load_pit_constituents_csv(path: Path | None) -> list[tuple[str, str, str]]:
    """Load point-in-time constituent membership `(symbol, effective_date, end_date)`."""
    if path is None or not path.exists():
        return []
    try:
        df = pd.read_csv(path, comment="#")
        cols = {str(c).strip().lower(): c for c in df.columns}
        sym_c = next((v for k, v in cols.items() if k in ("symbol", "ticker")), None)
        st_c = next((v for k, v in cols.items() if k in ("effective_date", "start_date", "from_date", "date")), None)
        en_c = next((v for k, v in cols.items() if k in ("end_date", "to_date", "removed_date")), None)
        if not sym_c or not st_c:
            return []
        rows: list[tuple[str, str, str]] = []
        for r in df.to_dict(orient="records"):
            sym = normalize_ticker(str(r.get(sym_c) or ""))
            s_dt = str(r.get(st_c) or "")[:10]
            e_raw = r.get(en_c) if en_c else None
            e_dt = str(e_raw)[:10] if (e_raw is not None and pd.notna(e_raw) and str(e_raw).strip()) else "9999-12-31"
            if sym and len(s_dt) == 10:
                rows.append((sym, s_dt, e_dt))
        return rows
    except Exception as exc:
        logger.warning("Could not parse point-in-time constituents CSV %s: %s", path, exc)
        return []


def _eligible_pit_symbols(pit_rows: list[tuple[str, str, str]], as_of: str) -> set[str]:
    return {sym for sym, start_d, end_d in pit_rows if start_d <= as_of <= end_d}


def _snapshot_metrics(df: pd.DataFrame) -> dict[str, Any] | None:
    """Strictly causal technical snapshot requiring >= 200 valid observations for SMA 200."""
    if len(df) < 200:
        return None
    c = df["close"].astype(float)
    h = df["high"].astype(float)
    l = df["low"].astype(float)
    v = df["volume"].astype(float)
    if c.tail(200).isna().any():
        return None
    last_c = float(c.iloc[-1])
    if last_c <= 0:
        return None

    sma20_v = c.rolling(20, min_periods=20).mean().iloc[-1]
    sma50_v = c.rolling(50, min_periods=50).mean().iloc[-1]
    sma200_v = c.rolling(200, min_periods=200).mean().iloc[-1]
    ema20_v = c.ewm(span=20, adjust=False, min_periods=20).mean().iloc[-1]
    if pd.isna(sma20_v) or pd.isna(sma50_v) or pd.isna(sma200_v) or pd.isna(ema20_v):
        return None

    rsi_s = compute_rsi(c, 14)
    if pd.isna(rsi_s.iloc[-1]):
        return None
    rsi = float(rsi_s.iloc[-1])
    ml, ms, mh = compute_macd(c)
    bu, _, bl = compute_bollinger(c, 20, 2.0)
    atr_s = compute_atr(h, l, c, 14)
    if pd.isna(atr_s.iloc[-1]):
        return None
    atr_v = float(atr_s.iloc[-1])
    avg_v_raw = v.rolling(20, min_periods=20).mean().iloc[-1]
    avg_v = float(avg_v_raw) if pd.notna(avg_v_raw) else 0.0
    vr = float(v.iloc[-1]) / avg_v if avg_v > 0 else 0.0

    bb_st = "Inside Bands"
    if pd.notna(bu.iloc[-1]) and last_c >= float(bu.iloc[-1]):
        bb_st = "Upper Breakout"
    elif pd.notna(bl.iloc[-1]) and last_c <= float(bl.iloc[-1]):
        bb_st = "Lower Breakdown"

    score = score_technicals_absolute(
        {
            "cmp": last_c,
            "ema_20": float(ema20_v),
            "sma_50": float(sma50_v),
            "sma_200": float(sma200_v),
            "rsi_14": rsi,
            "macd": float(ml.iloc[-1]) if pd.notna(ml.iloc[-1]) else None,
            "macd_signal": float(ms.iloc[-1]) if pd.notna(ms.iloc[-1]) else None,
            "macd_hist": float(mh.iloc[-1]) if pd.notna(mh.iloc[-1]) else None,
            "volume_ratio": vr,
            "delivery_pct": float(df["delivery_pct"].iloc[-1]) if pd.notna(df["delivery_pct"].iloc[-1]) else None,
            "relative_strength_vs_nifty": None,
            "bb_status": bb_st,
            "atr_pct": atr_v / last_c * 100.0,
        }
    )
    return {
        "score": score,
        "close": last_c,
        "sma200": float(sma200_v),
        "rsi": rsi,
        "atr": atr_v,
        "uptrend": bool(last_c > float(sma50_v) and last_c > float(sma200_v)),
        "macd_hist": float(mh.iloc[-1]) if pd.notna(mh.iloc[-1]) else 0.0,
    }


def _simulate_swing_buy_trade(
    fwd: pd.DataFrame,
    *,
    ref_close: float,
    atr: float,
    stop_mult: float,
    target_mult: float,
    cost_pct: float,
) -> dict[str, Any]:
    """Simulate a Swing BUY entered at Bar-0 OPEN with conservative STOP-FIRST tie breaking."""
    sl = ref_close - atr * stop_mult
    tgt = ref_close + atr * target_mult
    entry = float(fwd["open"].iloc[0])
    if entry <= 0 or entry <= sl or entry >= tgt:
        return {"outcome": "SKIPPED_GAP_OPEN", "net_ret_pct": None, "r_mult": None, "hold_days": 0, "collision": False}

    cost_inr = entry * (cost_pct / 100.0)
    planned_risk = (entry - sl) + cost_inr

    for i, bar in fwd.iterrows():
        bi = int(i)
        op, hi, lo = float(bar["open"]), float(bar["high"]), float(bar["low"])
        both_touched = (lo <= sl) and (hi >= tgt)
        if bi >= 1 and op <= sl:
            pnl = (op - entry) - cost_inr
            return {"outcome": "STOP_HIT", "net_ret_pct": pnl / entry * 100.0, "r_mult": pnl / planned_risk, "hold_days": bi + 1, "collision": both_touched}
        if lo <= sl:
            pnl = (sl - entry) - cost_inr
            return {"outcome": "STOP_HIT", "net_ret_pct": pnl / entry * 100.0, "r_mult": pnl / planned_risk, "hold_days": bi + 1, "collision": both_touched}
        if bi >= 1 and op >= tgt:
            pnl = (op - entry) - cost_inr
            return {"outcome": "TARGET_HIT", "net_ret_pct": pnl / entry * 100.0, "r_mult": pnl / planned_risk, "hold_days": bi + 1, "collision": False}
        if hi >= tgt:
            pnl = (tgt - entry) - cost_inr
            return {"outcome": "TARGET_HIT", "net_ret_pct": pnl / entry * 100.0, "r_mult": pnl / planned_risk, "hold_days": bi + 1, "collision": False}

    exit_c = float(fwd["close"].iloc[-1])
    pnl = (exit_c - entry) - cost_inr
    return {
        "outcome": "EXPIRED_PROFIT" if pnl > 0 else "EXPIRED_LOSS",
        "net_ret_pct": pnl / entry * 100.0,
        "r_mult": pnl / planned_risk,
        "hold_days": len(fwd),
        "collision": False,
    }


def compute_portfolio_metrics(
    period_returns_pct: np.ndarray,
    *,
    periods_per_year: float,
    risk_free_rate_pct: float = 6.8,
    benchmark_returns_pct: np.ndarray | None = None,
    avg_exposure_ratio: float = 1.0,
) -> dict[str, float | None]:
    """Compute CAGR, MDD, Sharpe, Sortino, tracking error, information ratio & exposure-adj return."""
    n = len(period_returns_pct)
    if n == 0:
        return {}
    r = period_returns_pct / 100.0
    eq = np.cumprod(1.0 + r)
    total_ret = float(eq[-1] - 1.0)
    years = max(n / periods_per_year, 1e-6)
    cagr = ((eq[-1] ** (1.0 / years)) - 1.0) * 100.0 if eq[-1] > 0 else -100.0

    peaks = np.maximum.accumulate(np.insert(eq, 0, 1.0))[1:]
    dd = (eq / peaks - 1.0) * 100.0
    mdd = float(dd.min())

    rf_per = (1.0 + risk_free_rate_pct / 100.0) ** (1.0 / periods_per_year) - 1.0
    ex_rf = r - rf_per
    std_p = float(np.std(r, ddof=1)) if n > 1 else 0.0
    sharpe = (float(np.mean(ex_rf)) / std_p * math.sqrt(periods_per_year)) if std_p > 1e-9 else None

    downside = np.minimum(0.0, ex_rf)
    down_dev = float(math.sqrt(np.mean(downside ** 2)))
    sortino = (float(np.mean(ex_rf)) / down_dev * math.sqrt(periods_per_year)) if down_dev > 1e-9 else None

    exp_adj_cagr = (cagr / avg_exposure_ratio) if avg_exposure_ratio > 0.05 else None

    tracking_err = info_ratio = bench_cagr = bench_mdd = None
    if benchmark_returns_pct is not None and len(benchmark_returns_pct) == n:
        b = benchmark_returns_pct / 100.0
        beq = np.cumprod(1.0 + b)
        bench_cagr = round((((beq[-1] ** (1.0 / years)) - 1.0) * 100.0) if beq[-1] > 0 else -100.0, 2)
        bpeaks = np.maximum.accumulate(np.insert(beq, 0, 1.0))[1:]
        bench_mdd = round(float(((beq / bpeaks - 1.0) * 100.0).min()), 2)
        diff = r - b
        te_p = float(np.std(diff, ddof=1)) if n > 1 else 0.0
        if te_p > 1e-9:
            tracking_err = round(te_p * math.sqrt(periods_per_year) * 100.0, 2)
            info_ratio = round(float(np.mean(diff)) / te_p * math.sqrt(periods_per_year), 2)

    return {
        "cum_return_pct": round(total_ret * 100.0, 2),
        "cagr_pct": round(cagr, 2),
        "max_drawdown_pct": round(mdd, 2),
        "ann_volatility_pct": round(std_p * math.sqrt(periods_per_year) * 100.0, 2),
        "sharpe_ratio": round(sharpe, 2) if sharpe is not None else None,
        "sortino_ratio": round(sortino, 2) if sortino is not None else None,
        "exposure_adjusted_cagr_pct": round(exp_adj_cagr, 2) if exp_adj_cagr is not None else None,
        "benchmark_cagr_pct": bench_cagr,
        "benchmark_mdd_pct": bench_mdd,
        "tracking_error_pct": tracking_err,
        "information_ratio": info_ratio,
    }


def _spearman_rank_ic(scores: list[float], returns: list[float]) -> float | None:
    if len(scores) < 5:
        return None
    s_rank = pd.Series(scores).rank(method="average")
    r_rank = pd.Series(returns).rank(method="average")
    corr = float(s_rank.corr(r_rank))
    return round(corr, 3) if math.isfinite(corr) else None


def _compute_score_buckets(obs: list[tuple[float, float]], n_buckets: int = 4) -> list[dict[str, Any]]:
    if len(obs) < n_buckets * 2:
        return []
    df = pd.DataFrame(obs, columns=["score", "ret"])
    try:
        df["bucket"] = pd.qcut(df["score"].rank(method="first"), q=n_buckets, labels=[f"Q{i+1}" for i in range(n_buckets)])
    except ValueError:
        return []
    out = []
    for lbl, g in df.groupby("bucket", observed=False):
        out.append(
            {
                "bucket": str(lbl),
                "count": int(len(g)),
                "avg_score": round(float(g["score"].mean()), 1),
                "avg_fwd_ret_pct": round(float(g["ret"].mean()), 2),
            }
        )
    return out


def run_walk_forward_baseline(
    db: DatabaseManager,
    *,
    top_k: int = 5,
    hold_bars: int = 20,
    step_bars: int = 20,
    roundtrip_cost_pct: float | None = None,
    warmup_bars: int = 200,
    risk_free_rate_pct: float = 6.8,
    scoring_cfg: ScoringConfig | None = None,
    constituents_csv: Path | None = None,
    benchmark_df: pd.DataFrame | None = None,
    nifty500_df: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Run strict SMA-200 (`min_periods=200`) next-open walk-forward & strategy validation."""
    sc = scoring_cfg or ScoringConfig()
    cost_model = compute_indian_roundtrip_cost("SWING")
    eff_cost_pct = cost_model.total_roundtrip_pct if roundtrip_cost_pct is None else float(roundtrip_cost_pct)
    eff_warmup = max(200, int(warmup_bars))  # Enforce >= 200 observations for SMA 200!

    pit_rows = load_pit_constituents_csv(constituents_csv)
    using_pit = len(pit_rows) > 0

    raw = db.query_df(
        "SELECT ticker, date, open, high, low, close, volume, delivery_pct FROM ohlcv_daily ORDER BY date ASC"
    )
    if raw.empty:
        return {"periods": 0, "note": "No OHLCV history stored in database."}

    all_dates = sorted(raw["date"].unique().tolist())
    if len(all_dates) < eff_warmup + hold_bars + 2:
        return {
            "periods": 0,
            "note": f"Need >= {eff_warmup + hold_bars + 2} trading bars (strict 200-bar SMA warmup); found {len(all_dates)}.",
        }

    def _bench_map(bdf: pd.DataFrame | None) -> dict[str, tuple[float, float]]:
        if bdf is None or bdf.empty:
            return {}
        return {
            str(r["date"]): (float(r["open"]), float(r["close"]))
            for r in bdf.sort_values("date").to_dict(orient="records")
        }

    n50_map = _bench_map(benchmark_df)
    n500_map = _bench_map(nifty500_df)

    by_tkr = {t: g.sort_values("date").reset_index(drop=True) for t, g in raw.groupby("ticker")}
    periods: list[dict[str, Any]] = []
    rule_trades: list[dict[str, Any]] = []
    all_score_ret_obs: list[tuple[float, float]] = []
    skipped_gap_trades = 0
    same_bar_collisions = 0
    exposures: list[float] = []
    regime_buckets: dict[str, list[tuple[float, float]]] = {"BULL": [], "BEAR": [], "SIDEWAYS": []}
    n50_rets: list[float] = []
    n500_rets: list[float] = []

    for idx in range(eff_warmup, len(all_dates) - hold_bars - 1, max(1, step_bars)):
        sig_dt = all_dates[idx]
        entry_dt = all_dates[idx + 1]
        exit_dt = all_dates[idx + hold_bars]
        allowed_syms = _eligible_pit_symbols(pit_rows, sig_dt) if using_pit else None

        scored: list[tuple[str, dict[str, Any], float, pd.DataFrame]] = []
        all_open_to_close_rets: list[float] = []

        for tkr, g in by_tkr.items():
            if allowed_syms is not None and tkr not in allowed_syms:
                continue
            hist = g[g["date"] <= sig_dt]
            if len(hist) < 200 or str(hist["date"].iloc[-1]) != sig_dt:
                continue
            fwd = g[(g["date"] >= entry_dt) & (g["date"] <= exit_dt)].reset_index(drop=True)
            if len(fwd) < 2 or str(fwd["date"].iloc[0]) != entry_dt:
                continue
            entry_o = float(fwd["open"].iloc[0])
            exit_c = float(fwd["close"].iloc[-1])
            if entry_o <= 0:
                continue
            gross_ret = (exit_c - entry_o) / entry_o * 100.0
            all_open_to_close_rets.append(gross_ret)
            snap = _snapshot_metrics(hist)
            if snap is not None:
                scored.append((tkr, snap, gross_ret, fwd))
                all_score_ret_obs.append((snap["score"], gross_ret - eff_cost_pct))

        if len(scored) < max(2, top_k):
            continue
        scored.sort(key=lambda x: (-x[1]["score"], x[0]))
        picks = scored[:top_k]
        strat_net = float(np.mean([p[2] - eff_cost_pct for p in picks]))
        eqw_net = float(np.mean(all_open_to_close_rets)) - eff_cost_pct

        # Regime classification from equal-weight universe forward backdrop or prior trend
        if eqw_net > 2.0:
            reg_lbl = "BULL"
        elif eqw_net < -2.0:
            reg_lbl = "BEAR"
        else:
            reg_lbl = "SIDEWAYS"
        regime_buckets[reg_lbl].append((strat_net, eqw_net))

        if entry_dt in n50_map and exit_dt in n50_map and n50_map[entry_dt][0] > 0:
            n50_rets.append((n50_map[exit_dt][1] - n50_map[entry_dt][0]) / n50_map[entry_dt][0] * 100.0)
        if entry_dt in n500_map and exit_dt in n500_map and n500_map[entry_dt][0] > 0:
            n500_rets.append((n500_map[exit_dt][1] - n500_map[entry_dt][0]) / n500_map[entry_dt][0] * 100.0)

        # Actual Swing BUY rule simulation
        qual = [
            p for p in scored
            if p[1]["score"] >= 56.0
            and p[1]["uptrend"]
            and (sc.buy_rsi_min <= p[1]["rsi"] <= sc.buy_rsi_max)
        ][:top_k]
        exposures.append(len(qual) / max(top_k, 1))
        for tkr, snap, _, fwd in qual:
            tr = _simulate_swing_buy_trade(
                fwd,
                ref_close=snap["close"],
                atr=snap["atr"],
                stop_mult=sc.atr_stop_mult_swing,
                target_mult=sc.atr_target_mult_swing,
                cost_pct=eff_cost_pct,
            )
            if tr["collision"]:
                same_bar_collisions += 1
            if tr["outcome"] == "SKIPPED_GAP_OPEN":
                skipped_gap_trades += 1
            else:
                rule_trades.append({"rebalance_date": sig_dt, "ticker": tkr, "regime": reg_lbl, **tr})

        periods.append(
            {
                "signal_date": sig_dt,
                "entry_date": entry_dt,
                "exit_date": exit_dt,
                "regime": reg_lbl,
                "picks": [p[0] for p in picks],
                "strategy_net_ret_pct": round(strat_net, 2),
                "eqw_baseline_net_ret_pct": round(eqw_net, 2),
                "excess_ret_pct": round(strat_net - eqw_net, 2),
                "scored_obs": [(p[1]["score"], p[2] - eff_cost_pct) for p in scored],
            }
        )

    if not periods:
        return {"periods": 0, "note": "Insufficient overlapping ticker history after 200-bar SMA warmup."}

    s_rets = np.array([p["strategy_net_ret_pct"] for p in periods], dtype=float)
    b_rets = np.array([p["eqw_baseline_net_ret_pct"] for p in periods], dtype=float)
    ex_rets = s_rets - b_rets
    periods_per_yr = 252.0 / max(step_bars, 1)
    avg_exp = float(np.mean(exposures)) if exposures else 1.0

    adv_metrics = compute_portfolio_metrics(
        s_rets,
        periods_per_year=periods_per_yr,
        risk_free_rate_pct=risk_free_rate_pct,
        benchmark_returns_pct=b_rets,
        avg_exposure_ratio=1.0,
    )

    extra_bench: dict[str, Any] = {}
    if len(n50_rets) == len(periods):
        extra_bench["nifty50"] = compute_portfolio_metrics(
            s_rets,
            periods_per_year=periods_per_yr,
            risk_free_rate_pct=risk_free_rate_pct,
            benchmark_returns_pct=np.array(n50_rets, dtype=float),
        )
    if len(n500_rets) == len(periods):
        extra_bench["nifty500"] = compute_portfolio_metrics(
            s_rets,
            periods_per_year=periods_per_yr,
            risk_free_rate_pct=risk_free_rate_pct,
            benchmark_returns_pct=np.array(n500_rets, dtype=float),
        )

    rule_summary: dict[str, Any] = {
        "trades": len(rule_trades),
        "skipped_gap_open": skipped_gap_trades,
        "same_bar_stop_target_collisions": same_bar_collisions,
        "collision_rule": "Conservative stop-first (STOP_HIT wins tie on daily OHLC bars).",
        "avg_capital_exposure_pct": round(avg_exp * 100.0, 1),
    }
    if rule_trades:
        rt_arr = np.array([t["net_ret_pct"] for t in rule_trades], dtype=float)
        r_arr = np.array([t["r_mult"] for t in rule_trades], dtype=float)
        h_arr = np.array([t["hold_days"] for t in rule_trades], dtype=float)
        win_rets = rt_arr[rt_arr > 0]
        loss_rets = rt_arr[rt_arr <= 0]
        avg_win = round(float(win_rets.mean()), 2) if len(win_rets) else None
        avg_loss = round(float(loss_rets.mean()), 2) if len(loss_rets) else None
        wl_ratio = round(avg_win / abs(avg_loss), 2) if (avg_win is not None and avg_loss is not None and avg_loss < 0) else None
        gw = float(r_arr[r_arr > 0].sum())
        gl = float(abs(r_arr[r_arr < 0].sum()))
        rule_summary.update(
            {
                "hit_rate_pct": round(len(win_rets) / len(rule_trades) * 100.0, 1),
                "target_hits": sum(1 for t in rule_trades if t["outcome"] == "TARGET_HIT"),
                "stop_hits": sum(1 for t in rule_trades if t["outcome"] == "STOP_HIT"),
                "avg_win_pct": avg_win,
                "avg_loss_pct": avg_loss,
                "win_loss_ratio": wl_ratio,
                "avg_hold_days": round(float(h_arr.mean()), 1),
                "avg_trade_net_ret_pct": round(float(rt_arr.mean()), 2),
                "exposure_adjusted_trade_ret_pct": round(float(rt_arr.mean()) / max(avg_exp, 0.1), 2),
                "avg_r_mult": round(float(r_arr.mean()), 2),
                "profit_factor": round(gw / gl, 2) if gl > 0 else (99.0 if gw > 0 else None),
            }
        )

    # Regime breakdown
    regime_summary = {}
    for reg_k, vals in regime_buckets.items():
        if vals:
            sr = [v[0] for v in vals]
            br = [v[1] for v in vals]
            regime_summary[reg_k] = {
                "periods": len(vals),
                "avg_strategy_net_pct": round(float(np.mean(sr)), 2),
                "avg_baseline_net_pct": round(float(np.mean(br)), 2),
                "avg_excess_pct": round(float(np.mean(np.array(sr) - np.array(br))), 2),
            }

    # Score monotonicity & rank IC (Phase 1 #4)
    rank_ic = _spearman_rank_ic([x[0] for x in all_score_ret_obs], [x[1] for x in all_score_ret_obs])
    buckets = _compute_score_buckets(all_score_ret_obs, n_buckets=4)
    q_spread = round(buckets[-1]["avg_fwd_ret_pct"] - buckets[0]["avg_fwd_ret_pct"], 2) if len(buckets) >= 2 else None

    # Rolling Train/Test Walk-Forward Validation (Phase 3 #11)
    wf_oos = _run_rolling_threshold_walk_forward(periods, candidate_thresholds=(50.0, 56.0, 62.0, 68.0))

    # Strip heavy raw obs from returned period list
    clean_periods = [{k: v for k, v in p.items() if k != "scored_obs"} for p in periods]

    caveats = []
    if not using_pit:
        caveats.append("SURVIVORSHIP BIAS: uses current stored universe membership (pass --constituents-csv for point-in-time index constituents).")
    else:
        caveats.append(f"POINT-IN-TIME CONSTITUENTS LOADED ({len(pit_rows)} membership record(s)).")
    caveats.append("TECHNICAL-ONLY: no historical point-in-time fundamentals used (zero fundamental look-ahead).")
    caveats.append("ENTRY BASIS: next-bar OPEN entry, strict 200-bar SMA warmup, stop-first collision rule, itemized NSE statutory costs.")
    if len(periods) < 24:
        caveats.append(f"SMALL PERIOD COUNT: n={len(periods)} < 24 minimum — fetch 5y history before tuning weights.")

    return {
        "periods": len(clean_periods),
        "sma200_min_periods": 200,
        "using_pit_constituents": using_pit,
        "entry_basis": "next_bar_open",
        "top_k": top_k,
        "hold_bars": hold_bars,
        "roundtrip_cost_pct": round(eff_cost_pct, 4),
        "cost_breakdown": asdict(cost_model),
        "avg_strategy_net_ret_pct": round(float(s_rets.mean()), 2),
        "avg_baseline_net_ret_pct": round(float(b_rets.mean()), 2),
        "avg_excess_ret_pct": round(float(ex_rets.mean()), 2),
        "cum_strategy_net_ret_pct": adv_metrics.get("cum_return_pct"),
        "cum_baseline_net_ret_pct": round((float(np.prod(1.0 + b_rets / 100.0)) - 1.0) * 100.0, 2),
        "beat_baseline_pct": round(float(np.mean(ex_rets > 0) * 100.0), 1),
        "advanced_metrics": adv_metrics,
        "extra_benchmarks": extra_bench,
        "score_validation": {
            "total_observations": len(all_score_ret_obs),
            "spearman_rank_ic": rank_ic,
            "q4_minus_q1_spread_pct": q_spread,
            "quartiles": buckets,
        },
        "regime_performance": regime_summary,
        "swing_buy_rule_sim": rule_summary,
        "walk_forward_oos": wf_oos,
        "warning": " ".join(caveats),
        "rows": clean_periods,
    }


def _run_rolling_threshold_walk_forward(
    periods: list[dict[str, Any]],
    *,
    candidate_thresholds: tuple[float, ...],
    min_train_periods: int = 3,
) -> dict[str, Any]:
    """Select best score threshold on expanding training window ONLY; test on next unseen period."""
    if len(periods) <= min_train_periods:
        return {"oos_periods": 0, "note": f"Need > {min_train_periods} periods for train/test walk-forward."}
    oos_rets: list[float] = []
    chosen_thresholds: list[float] = []
    for t in range(min_train_periods, len(periods)):
        train_slice = periods[:t]
        best_th = candidate_thresholds[0]
        best_avg = -1e9
        for th in candidate_thresholds:
            vals = [ret for p in train_slice for sc, ret in p["scored_obs"] if sc >= th]
            if len(vals) >= 3:
                avg = float(np.mean(vals))
                if avg > best_avg:
                    best_avg = avg
                    best_th = th
        chosen_thresholds.append(best_th)
        test_vals = [ret for sc, ret in periods[t]["scored_obs"] if sc >= best_th]
        oos_rets.append(float(np.mean(test_vals)) if test_vals else 0.0)
    return {
        "oos_periods": len(oos_rets),
        "avg_oos_net_ret_pct": round(float(np.mean(oos_rets)), 2),
        "cum_oos_net_ret_pct": round((float(np.prod(1.0 + np.array(oos_rets) / 100.0)) - 1.0) * 100.0, 2),
        "selected_thresholds": chosen_thresholds,
    }
