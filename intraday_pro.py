"""Pro-Desk Intraday Technical Indicators Suite (Marc 5 — v3.1).

Implements institutional and proprietary trading-desk intraday indicators:
    * ADX (14) + +DI / -DI (Wilder's directional movement trend-strength filter)
    * Supertrend (10, 3.0) direction & dynamic trailing stop level
    * Central Pivot Range (CPR: Pivot, BC, TC, width %, Narrow CPR breakout flag)
    * Camarilla Pivots (R3/R4 breakout & S3/S4 breakdown levels)
    * Keltner Channels (20, 1.5x ATR) + TTM Squeeze (Bollinger inside Keltner)
    * Rolling 20-bar VWAP + VWAP Z-Score (standard-deviation distance from VWAP)
    * Stochastic RSI (14) for short-horizon overbought/oversold timing
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd


def _wilder_rma(series: pd.Series, period: int) -> pd.Series:
    return series.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()


def compute_adx_di(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    period: int = 14,
) -> tuple[float | None, float | None, float | None]:
    """Compute Wilder's ADX(14), +DI(14), and -DI(14)."""
    if len(close) < period * 2:
        return None, None, None
    up_move = high.diff()
    down_move = -low.diff()
    plus_dm = pd.Series(np.where((up_move > down_move) & (up_move > 0), up_move, 0.0), index=close.index)
    minus_dm = pd.Series(np.where((down_move > up_move) & (down_move > 0), down_move, 0.0), index=close.index)

    prev_close = close.shift(1)
    tr = pd.concat([(high - low), (high - prev_close).abs(), (low - prev_close).abs()], axis=1).max(axis=1)
    atr = _wilder_rma(tr, period)
    plus_di = 100.0 * (_wilder_rma(plus_dm, period) / atr.replace(0.0, np.nan))
    minus_di = 100.0 * (_wilder_rma(minus_dm, period) / atr.replace(0.0, np.nan))
    dx = 100.0 * ((plus_di - minus_di).abs() / (plus_di + minus_di).replace(0.0, np.nan))
    adx = _wilder_rma(dx, period)

    def _ok(s: pd.Series) -> float | None:
        v = s.iloc[-1]
        return round(float(v), 2) if (pd.notna(v) and math.isfinite(float(v))) else None

    return _ok(adx), _ok(plus_di), _ok(minus_di)


def compute_supertrend(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    period: int = 10,
    multiplier: float = 3.0,
) -> tuple[str, float | None]:
    """Compute Supertrend(10, 3.0) signal ('BULLISH' | 'BEARISH') and active stop level."""
    if len(close) < period + 5:
        return "NEUTRAL", None
    prev_close = close.shift(1)
    tr = pd.concat([(high - low), (high - prev_close).abs(), (low - prev_close).abs()], axis=1).max(axis=1)
    atr = _wilder_rma(tr, period).values
    hl2 = ((high + low) / 2.0).values
    c = close.values

    n = len(c)
    upper = hl2 + multiplier * atr
    lower = hl2 - multiplier * atr
    final_upper = upper.copy()
    final_lower = lower.copy()
    direction = np.ones(n, dtype=int)  # 1 = bullish, -1 = bearish

    for i in range(1, n):
        if not (math.isfinite(final_upper[i]) and math.isfinite(final_lower[i])):
            continue
        if math.isfinite(final_upper[i - 1]):
            if not (upper[i] < final_upper[i - 1] or c[i - 1] > final_upper[i - 1]):
                final_upper[i] = final_upper[i - 1]
        if math.isfinite(final_lower[i - 1]):
            if not (lower[i] > final_lower[i - 1] or c[i - 1] < final_lower[i - 1]):
                final_lower[i] = final_lower[i - 1]

        if direction[i - 1] == -1 and c[i] > final_upper[i]:
            direction[i] = 1
        elif direction[i - 1] == 1 and c[i] < final_lower[i]:
            direction[i] = -1
        else:
            direction[i] = direction[i - 1]

    sig = "BULLISH" if direction[-1] == 1 else "BEARISH"
    lvl = final_lower[-1] if direction[-1] == 1 else final_upper[-1]
    lvl_r = round(float(lvl), 2) if (lvl is not None and math.isfinite(float(lvl))) else None
    return sig, lvl_r


def compute_cpr_and_camarilla(prev_high: float, prev_low: float, prev_close: float) -> dict[str, Any]:
    """Compute Central Pivot Range (CPR) and Camarilla R3/R4/S3/S4 intraday levels."""
    if not (prev_high > 0 and prev_low > 0 and prev_close > 0):
        return {}
    pivot = (prev_high + prev_low + prev_close) / 3.0
    bc = (prev_high + prev_low) / 2.0
    tc = (pivot - bc) + pivot
    cpr_low, cpr_high = min(bc, tc), max(bc, tc)
    cpr_width_pct = ((cpr_high - cpr_low) / pivot * 100.0) if pivot > 0 else 0.0
    rng = max(0.0, prev_high - prev_low)

    return {
        "cpr_pivot": round(pivot, 2),
        "cpr_bc": round(cpr_low, 2),
        "cpr_tc": round(cpr_high, 2),
        "cpr_width_pct": round(cpr_width_pct, 2),
        "is_narrow_cpr": cpr_width_pct <= 0.35,  # Narrow CPR signals high-probability trending breakout day
        "cam_r3": round(prev_close + rng * 1.1 / 4.0, 2),
        "cam_r4": round(prev_close + rng * 1.1 / 2.0, 2),
        "cam_s3": round(prev_close - rng * 1.1 / 4.0, 2),
        "cam_s4": round(prev_close - rng * 1.1 / 2.0, 2),
    }


def compute_ttm_squeeze(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    period: int = 20,
) -> tuple[bool, str]:
    """Detect TTM Squeeze (Bollinger Bands 20,2.0 strictly inside Keltner Channels 20,1.5)."""
    if len(close) < period + 2:
        return False, "NO_SQUEEZE"
    sma = close.rolling(period, min_periods=period).mean()
    std = close.rolling(period, min_periods=period).std(ddof=0)
    bb_u = sma + 2.0 * std
    bb_l = sma - 2.0 * std

    prev_close = close.shift(1)
    tr = pd.concat([(high - low), (high - prev_close).abs(), (low - prev_close).abs()], axis=1).max(axis=1)
    atr = _wilder_rma(tr, period)
    ema = close.ewm(span=period, adjust=False, min_periods=period).mean()
    kc_u = ema + 1.5 * atr
    kc_l = ema - 1.5 * atr

    now_sq = bool(pd.notna(bb_u.iloc[-1]) and pd.notna(kc_u.iloc[-1]) and bb_u.iloc[-1] < kc_u.iloc[-1] and bb_l.iloc[-1] > kc_l.iloc[-1])
    prev_sq = bool(pd.notna(bb_u.iloc[-2]) and pd.notna(kc_u.iloc[-2]) and bb_u.iloc[-2] < kc_u.iloc[-2] and bb_l.iloc[-2] > kc_l.iloc[-2])
    if now_sq:
        return True, "SQUEEZE_ON"
    if prev_sq and not now_sq:
        return False, "SQUEEZE_FIRED"
    return False, "NO_SQUEEZE"


def compute_vwap_zscore(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    volume: pd.Series,
    window: int = 20,
) -> tuple[float | None, float | None]:
    """Compute rolling 20-bar volume-weighted average price (VWAP) and distance Z-score."""
    if len(close) < window:
        return None, None
    tp = (high.tail(window) + low.tail(window) + close.tail(window)) / 3.0
    v = volume.tail(window).clip(lower=0.0)
    tot_v = float(v.sum())
    if tot_v <= 0:
        return None, None
    vwap = float((tp * v).sum() / tot_v)
    var = float(((tp - vwap) ** 2 * v).sum() / tot_v)
    std = math.sqrt(max(var, 0.0))
    z = float((float(close.iloc[-1]) - vwap) / std) if std > 1e-9 else 0.0
    return round(vwap, 2), round(float(np.clip(z, -4.0, 4.0)), 2)


def compute_stoch_rsi(close: pd.Series, period: int = 14) -> float | None:
    """Compute Stochastic RSI(14) in [0, 100]."""
    if len(close) < period * 2:
        return None
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_g = _wilder_rma(gain, period)
    avg_l = _wilder_rma(loss, period)
    rs = avg_g / avg_l.replace(0.0, np.nan)
    rsi = (100.0 - (100.0 / (1.0 + rs))).where(avg_l > 0, 100.0).where(~(avg_g.isna() & avg_l.isna()))
    r_min = rsi.rolling(period, min_periods=period).min()
    r_max = rsi.rolling(period, min_periods=period).max()
    denom = r_max - r_min
    last_rsi = rsi.iloc[-1]
    last_den = denom.iloc[-1]
    if pd.isna(last_rsi) or pd.isna(last_den):
        return None
    if float(last_den) <= 1e-9:
        return 100.0 if float(last_rsi) >= 50.0 else 0.0
    v = ((float(last_rsi) - float(r_min.iloc[-1])) / float(last_den)) * 100.0
    return round(float(np.clip(v, 0.0, 100.0)), 1) if math.isfinite(v) else None


def compute_pro_intraday_suite(ohlcv: pd.DataFrame) -> dict[str, Any]:
    """Compute all pro-desk intraday indicators from an OHLCV DataFrame."""
    df = ohlcv.sort_values("date").reset_index(drop=True)
    high = df["high"].astype(float)
    low = df["low"].astype(float)
    close = df["close"].astype(float)
    vol = df["volume"].astype(float)

    adx, plus_di, minus_di = compute_adx_di(high, low, close, period=14)
    st_dir, st_lvl = compute_supertrend(high, low, close, period=10, multiplier=3.0)
    sq_on, sq_status = compute_ttm_squeeze(high, low, close, period=20)
    vwap_20, vwap_z = compute_vwap_zscore(high, low, close, vol, window=20)
    srsi = compute_stoch_rsi(close, period=14)

    prev_h = float(high.iloc[-2]) if len(df) >= 2 else float(high.iloc[-1])
    prev_l = float(low.iloc[-2]) if len(df) >= 2 else float(low.iloc[-1])
    prev_c = float(close.iloc[-2]) if len(df) >= 2 else float(close.iloc[-1])
    pivots = compute_cpr_and_camarilla(prev_h, prev_l, prev_c)

    return {
        "adx_14": adx,
        "plus_di_14": plus_di,
        "minus_di_14": minus_di,
        "supertrend_dir": st_dir,
        "supertrend_level": st_lvl,
        "ttm_squeeze_on": sq_on,
        "ttm_squeeze_status": sq_status,
        "vwap_20": vwap_20,
        "vwap_zscore": vwap_z,
        "stoch_rsi_14": srsi,
        **pivots,
    }
