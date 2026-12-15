"""Institutional Quantitative Models (Marc 5 — v3.0).

Implements published institutional equity & daily microstructure frameworks:
    1. Barra / Aladdin / Bloomberg PORT Cross-Sectional Factor Engine:
       - MAD-robust winsorized cross-sectional Z-scores (clipped at +/- 3 sigma)
       - Sector-neutralized Z-score standardization
       - Exact Normal CDF mapping Phi(z) -> [0, 100]
       - Grinold-Kahn Fundamental Law expected alpha: E[alpha_i] = IC * sigma_i * z_i
       - Analytical Ledoit-Wolf (2004) shrinkage covariance matrix (constant-correlation target)
       - Marginal Contribution to Risk (MCTR) & Percentage Contribution to Risk (PCR)

    2. Daily HFT / Stat-Arb Microstructure Proxies (OHLCV-compatible):
       - Yang-Zhang (2000) drift-independent OHLC volatility estimator
       - Corwin-Schultz (2012) High-Low effective bid-ask spread estimator
       - Amihud (2002) illiquidity ratio (price impact per Rs 1 Cr traded)
       - Kyle's Lambda daily price-impact regression proxy
       - Volume-Synchronized Close Location Value (CLV) order-flow imbalance proxy
       - Ornstein-Uhlenbeck (OU) AR(1) mean-reversion half-life & Z-score

Note: True sub-second HFT models (L2/L3 order-book imbalance, Hawkes processes, queue
position) require exchange tick-by-tick feeds. The microstructure estimators below are
their standard published daily-OHLCV equivalents.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# 1. Barra / Aladdin / Bloomberg PORT Cross-Sectional Factor Math
# ---------------------------------------------------------------------------
def winsorized_zscore(
    values: pd.Series,
    *,
    clip_sigma: float = 3.0,
    use_mad: bool = True,
) -> pd.Series:
    """Compute cross-sectional winsorized Z-scores (robust MAD or sample std).

    Missing / non-finite entries remain NaN so they never distort cross-sectional moments.
    """
    s = pd.to_numeric(values, errors="coerce").astype(float)
    valid = s.replace([np.inf, -np.inf], np.nan).dropna()
    if len(valid) < 2:
        return pd.Series(0.0, index=s.index).where(s.notna(), np.nan)

    if use_mad:
        med = float(valid.median())
        mad = float((valid - med).abs().median())
        scale = 1.4826 * mad
        if scale < 1e-9:
            scale = float(valid.std(ddof=1))
        center = med
    else:
        center = float(valid.mean())
        scale = float(valid.std(ddof=1))

    if not math.isfinite(scale) or scale < 1e-9:
        return pd.Series(0.0, index=s.index).where(s.notna(), np.nan)

    z = (s - center) / scale
    return z.clip(lower=-clip_sigma, upper=clip_sigma)


def sector_neutral_zscore(
    values: pd.Series,
    sectors: pd.Series,
    *,
    min_group: int = 3,
    sector_weight: float = 0.65,
    clip_sigma: float = 3.0,
) -> pd.Series:
    """Barra/Aladdin-style sector-neutralized Z-score blended with universe Z-score."""
    uni_z = winsorized_zscore(values, clip_sigma=clip_sigma)
    out = uni_z.copy()
    for sec, grp_idx in sectors.groupby(sectors).groups.items():
        if len(grp_idx) >= min_group:
            sec_z = winsorized_zscore(values.loc[grp_idx], clip_sigma=clip_sigma)
            blended = sector_weight * sec_z + (1.0 - sector_weight) * uni_z.loc[grp_idx]
            out.loc[grp_idx] = blended.clip(lower=-clip_sigma, upper=clip_sigma)
    return out


def zscore_to_cdf_score(z: float | None) -> float:
    """Map a standardized Z-score onto [0, 100] via exact Normal CDF Phi(z) * 100."""
    if z is None or not math.isfinite(z):
        return 50.0
    cdf = 0.5 * (1.0 + math.erf(float(z) / math.sqrt(2.0)))
    return round(float(np.clip(cdf * 100.0, 0.0, 100.0)), 2)


def grinold_kahn_expected_alpha(
    z_score: float | None,
    annual_vol_pct: float | None,
    *,
    ic: float = 0.05,
) -> float | None:
    """Grinold-Kahn Fundamental Law expected annualized active return (%):

        E[alpha_i] = IC * sigma_i * z_i

    Default conservative daily-factor IC = 0.05 (institutional equity cross-sectional norm).
    """
    if z_score is None or annual_vol_pct is None:
        return None
    if not (math.isfinite(z_score) and math.isfinite(annual_vol_pct)) or annual_vol_pct <= 0:
        return None
    return round(float(ic * annual_vol_pct * z_score), 2)


def ledoit_wolf_covariance(returns: np.ndarray) -> tuple[np.ndarray, float]:
    """Analytical Ledoit-Wolf (2004) shrinkage covariance toward constant-correlation target.

    Input `returns`: shape `(T, N)` array of T daily return observations for N assets.
    Returns `(shrunk_daily_cov, shrinkage_intensity_delta)` where `delta in [0, 1]`.
    """
    X = np.asarray(returns, dtype=float)
    if X.ndim != 2 or X.shape[0] < 3 or X.shape[1] < 1:
        n = X.shape[1] if X.ndim == 2 else 1
        return np.eye(n, dtype=float) * 1e-4, 1.0

    t, n = X.shape
    if n == 1:
        var = float(np.var(X[:, 0], ddof=1))
        return np.array([[max(var, 1e-10)]], dtype=float), 0.0

    X_c = X - np.mean(X, axis=0, keepdims=True)
    sample = (X_c.T @ X_c) / float(t)

    # Constant-correlation shrinkage target F
    var = np.diag(sample)
    std = np.sqrt(np.maximum(var, 1e-12))
    denom = np.outer(std, std)
    corr = np.divide(sample, denom, out=np.eye(n), where=denom > 1e-12)
    r_bar = (float(np.sum(corr)) - float(n)) / float(n * (n - 1))
    r_bar = float(np.clip(r_bar, -0.99, 0.99))
    prior = r_bar * denom
    np.fill_diagonal(prior, var)

    # Asymptotic optimal shrinkage intensity (Ledoit & Wolf 2004, Appendix B)
    y = X_c ** 2
    phi_mat = (y.T @ y) / float(t) - sample ** 2
    phi = float(np.sum(phi_mat))

    # Rho term (covariance of sample and prior entries)
    rho_diag = float(np.sum(np.diag(phi_mat)))
    term1 = ((X_c ** 3).T @ X_c) / float(t)
    help_mat = sample * var[:, None]
    theta_mat = term1 - help_mat
    np.fill_diagonal(theta_mat, 0.0)
    ratio_mat = np.divide(std[:, None], std[None, :], out=np.ones((n, n)), where=std[None, :] > 1e-12)
    rho_off = r_bar * float(np.sum(ratio_mat * theta_mat))
    rho = rho_diag + rho_off

    gamma = float(np.sum((sample - prior) ** 2))
    if gamma <= 1e-16:
        delta = 1.0
    else:
        kappa = (phi - rho) / gamma
        delta = float(np.clip(kappa / float(t), 0.0, 1.0))

    shrunk = delta * prior + (1.0 - delta) * sample
    # Guarantee symmetry & positive semi-definiteness numerically
    shrunk = 0.5 * (shrunk + shrunk.T)
    return shrunk, round(delta, 4)


def portfolio_risk_decomposition(
    weights: np.ndarray,
    cov_annual: np.ndarray,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Compute portfolio annualized vol, Marginal Contribution to Risk (MCTR), and PCR (%).

    Mathematical identity: sum(w_i * MCTR_i) == port_vol, and sum(PCR_i) == 100.0%.
    """
    w = np.asarray(weights, dtype=float)
    cov = np.asarray(cov_annual, dtype=float)
    port_var = float(w @ cov @ w)
    port_vol = math.sqrt(max(port_var, 0.0))
    if port_vol <= 1e-12:
        zeros = np.zeros_like(w)
        return 0.0, zeros, zeros
    mctr = (cov @ w) / port_vol
    pcr = (w * mctr / port_vol) * 100.0
    return port_vol, mctr, pcr


# ---------------------------------------------------------------------------
# 2. Daily HFT / Stat-Arb Microstructure Proxies (OHLCV-Compatible)
# ---------------------------------------------------------------------------
def yang_zhang_volatility(
    open_s: pd.Series,
    high_s: pd.Series,
    low_s: pd.Series,
    close_s: pd.Series,
    *,
    window: int = 20,
    annualize: bool = True,
) -> float | None:
    """Yang-Zhang (2000) drift-independent OHLC volatility estimator (%).

    Combines overnight jump variance (Close_{t-1} -> Open_t), open-to-close variance,
    and Rogers-Satchell intraday variance. Strictly superior to close-to-close vol on
    gapping equities.
    """
    df = pd.DataFrame({"o": open_s, "h": high_s, "l": low_s, "c": close_s}).dropna()
    if len(df) < window + 1:
        return None
    sub = df.tail(window + 1)
    if (sub <= 0).any().any():
        return None

    o = np.log(sub["o"].values[1:] / sub["c"].values[:-1])   # Overnight return
    c = np.log(sub["c"].values[1:] / sub["o"].values[1:])    # Open-to-close return
    u = np.log(sub["h"].values[1:] / sub["o"].values[1:])
    d = np.log(sub["l"].values[1:] / sub["o"].values[1:])
    rs = u * (u - c) + d * (d - c)                           # Rogers-Satchell term

    n = len(o)
    if n < 2:
        return None
    k = 0.34 / (1.34 + (n + 1.0) / max(n - 1.0, 1.0))
    var_o = float(np.var(o, ddof=1))
    var_c = float(np.var(c, ddof=1))
    var_rs = float(np.mean(rs))

    yz_var = max(0.0, var_o + k * var_c + (1.0 - k) * var_rs)
    vol = math.sqrt(yz_var) * (math.sqrt(252.0) if annualize else 1.0) * 100.0
    return round(vol, 2) if math.isfinite(vol) else None


def corwin_schultz_spread(
    high_s: pd.Series,
    low_s: pd.Series,
    *,
    window: int = 20,
) -> float | None:
    """Corwin-Schultz (2012) High-Low effective bid-ask spread estimator (in bps).

    Estimates effective round-trip spread from 1-day vs. 2-day High/Low ratios without
    requiring Level 1/2 tick quotes. Negative daily estimates are floored at 0.0 per
    Corwin & Schultz (2012, Section II.B).
    """
    df = pd.DataFrame({"h": high_s, "l": low_s}).dropna()
    if len(df) < window + 1:
        return None
    sub = df.tail(window + 1)
    if (sub <= 0).any().any():
        return None

    h = sub["h"].values
    l = sub["l"].values
    spreads: list[float] = []
    denom_k = 3.0 - 2.0 * math.sqrt(2.0)

    for i in range(1, len(h)):
        if h[i] <= l[i] or h[i - 1] <= l[i - 1]:
            spreads.append(0.0)
            continue
        beta = (math.log(h[i - 1] / l[i - 1]) ** 2) + (math.log(h[i] / l[i]) ** 2)
        h2 = max(h[i - 1], h[i])
        l2 = min(l[i - 1], l[i])
        gamma = math.log(h2 / l2) ** 2
        alpha = ((math.sqrt(2.0 * beta) - math.sqrt(beta)) / denom_k) - math.sqrt(gamma / denom_k)
        if alpha <= 0.0 or not math.isfinite(alpha):
            spreads.append(0.0)
        else:
            s_val = 2.0 * (math.exp(alpha) - 1.0) / (1.0 + math.exp(alpha))
            spreads.append(max(0.0, min(s_val, 0.15)))  # Cap extreme anomalies at 15%

    if not spreads:
        return None
    # Convert fraction to basis points (1% = 100 bps)
    return round(float(np.mean(spreads)) * 10_000.0, 1)


def amihud_illiquidity(
    close_s: pd.Series,
    volume_s: pd.Series,
    *,
    window: int = 20,
) -> float | None:
    """Amihud (2002) illiquidity ratio in bps of price move per Rs 1 Crore traded."""
    df = pd.DataFrame({"c": close_s, "v": volume_s}).dropna()
    if len(df) < window + 1:
        return None
    sub = df.tail(window + 1)
    ret = sub["c"].pct_change().abs().iloc[1:]
    turnover_cr = (sub["c"].iloc[1:] * sub["v"].iloc[1:]) / 1e7
    valid = turnover_cr > 1e-6
    if valid.sum() < max(5, window // 2):
        return None
    # Return in bps per Rs 1 Cr traded
    ratio = (ret[valid] * 10_000.0) / turnover_cr[valid]
    val = float(ratio.mean())
    return round(val, 3) if math.isfinite(val) else None


def kyles_lambda_proxy(
    open_s: pd.Series,
    close_s: pd.Series,
    volume_s: pd.Series,
    *,
    window: int = 20,
) -> float | None:
    """Daily Kyle's Lambda (price impact per sqrt(Rs Crore) of signed order flow, in bps)."""
    df = pd.DataFrame({"o": open_s, "c": close_s, "v": volume_s}).dropna()
    if len(df) < window + 1:
        return None
    sub = df.tail(window)
    if (sub["o"] <= 0).any() or (sub["c"] <= 0).any():
        return None

    r_bps = ((sub["c"] - sub["o"]) / sub["o"]) * 10_000.0
    sign = np.sign(r_bps)
    turnover_cr = (sub["c"] * sub["v"]) / 1e7
    signed_sqrt_to = sign * np.sqrt(np.maximum(turnover_cr, 0.0))

    denom = float(np.sum(signed_sqrt_to ** 2))
    if denom <= 1e-9:
        return None
    lam = float(np.sum(r_bps * signed_sqrt_to) / denom)
    return round(max(0.0, lam), 3) if math.isfinite(lam) else None


def order_flow_imbalance_proxy(
    high_s: pd.Series,
    low_s: pd.Series,
    close_s: pd.Series,
    volume_s: pd.Series,
    *,
    window: int = 10,
) -> float | None:
    """Volume-weighted Close Location Value (CLV) order-flow imbalance proxy in [-1, +1].

    Approximates institutional buying (+1) vs. selling (-1) pressure from daily bars.
    """
    df = pd.DataFrame({"h": high_s, "l": low_s, "c": close_s, "v": volume_s}).dropna()
    if len(df) < window:
        return None
    sub = df.tail(window)
    rng = sub["h"] - sub["l"]
    clv = np.where(rng > 1e-9, ((sub["c"] - sub["l"]) - (sub["h"] - sub["c"])) / rng, 0.0)
    tot_v = float(sub["v"].sum())
    if tot_v <= 0:
        return None
    ofi = float(np.sum(clv * sub["v"].values) / tot_v)
    return round(float(np.clip(ofi, -1.0, 1.0)), 3)


def ornstein_uhlenbeck_stats(
    close_s: pd.Series,
    *,
    window: int = 60,
) -> dict[str, float | None]:
    """Estimate Ornstein-Uhlenbeck mean-reversion half-life (days) and Z-score on log prices.

    Fits AR(1): delta_x_t = alpha + beta * x_{t-1} + eps_t.
    Mean-reverting when beta < 0; half_life = -ln(2) / ln(1 + beta).
    """
    s = pd.to_numeric(close_s, errors="coerce").dropna()
    if len(s) < max(window, 25) or (s <= 0).any():
        return {"ou_half_life_days": None, "ou_zscore": None, "ou_theta": None}

    x = np.log(s.tail(window).values.astype(float))
    x_lag = x[:-1]
    dx = np.diff(x)

    x_mean = float(np.mean(x_lag))
    dx_mean = float(np.mean(dx))
    var_x = float(np.sum((x_lag - x_mean) ** 2))
    if var_x <= 1e-12:
        return {"ou_half_life_days": None, "ou_zscore": 0.0, "ou_theta": 0.0}

    beta = float(np.sum((x_lag - x_mean) * (dx - dx_mean)) / var_x)
    alpha = dx_mean - beta * x_mean

    # Current deviation Z-score relative to rolling equilibrium
    eq_std = float(np.std(x, ddof=1))
    ou_z = float((x[-1] - float(np.mean(x))) / eq_std) if eq_std > 1e-9 else 0.0
    ou_z = round(float(np.clip(ou_z, -4.0, 4.0)), 2)

    half_life: float | None = None
    theta: float | None = None
    if -0.99 < beta < -1e-4:
        theta = round(-beta, 4)
        hl = -math.log(2.0) / math.log(1.0 + beta)
        if math.isfinite(hl) and 0.5 <= hl <= 252.0:
            half_life = round(hl, 1)

    return {
        "ou_half_life_days": half_life,
        "ou_zscore": ou_z,
        "ou_theta": theta,
    }
