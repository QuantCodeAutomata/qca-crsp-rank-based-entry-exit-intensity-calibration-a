"""
portfolio_growth.py
-------------------
Diversity-weighted portfolio growth formulas following the Stochastic
Portfolio Theory framework (Fernholz 2002).

For a diversity-weighted portfolio with parameter p ∈ (0,1), the
portfolio measure Π^p assigns weight proportional to cap^p.  The
portfolio growth rate G^p decomposes into drift, excess-growth, turnover,
and exit-drag terms.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from scipy.integrate import trapezoid

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def compute_diversity_measure(
    xi_s: np.ndarray,
    s_grid: np.ndarray,
    p: float,
) -> dict:
    """Compute the diversity-weighted portfolio measure Π^p.

    Parameters
    ----------
    xi_s : np.ndarray
        Log-cap quantile function ξ(s) evaluated on *s_grid*.
    s_grid : np.ndarray
        Quantile levels s ∈ [0, 1], shape (M,).
    p : float
        Diversity parameter ∈ (0, 1).

    Returns
    -------
    dict
        Keys:
        - ``Z_bar`` : float — normalising constant ∫₀¹ exp(p·ξ(s)) ds.
        - ``pi_weights`` : np.ndarray — unnormalised density exp(p·ξ(s)) / Z_bar
          on *s_grid* (integrates to 1 over s_grid).
    """
    exp_p_xi = np.exp(p * xi_s)
    Z_bar = float(trapezoid(exp_p_xi, s_grid))
    if Z_bar <= 0:
        logger.warning("Z_bar ≤ 0 for p=%.3f; using uniform measure.", p)
        Z_bar = 1.0
        pi_weights = np.ones_like(s_grid) / (s_grid[-1] - s_grid[0])
    else:
        pi_weights = exp_p_xi / Z_bar

    return {
        "Z_bar": Z_bar,
        "pi_weights": pi_weights,
    }


def compute_portfolio_growth(
    s_grid: np.ndarray,
    xi_s: np.ndarray,
    lambda_b: np.ndarray,
    lambda_d: np.ndarray,
    tilde_f: np.ndarray,
    g_s: np.ndarray,
    sigma2_s: np.ndarray,
    b_s: np.ndarray,
    c: float,
    p: float,
) -> dict:
    """Compute the diversity-weighted portfolio growth rate G^p.

    Full formula:
        G^p = ⟨b, Π^p⟩ − ⟨λ_d, Π^p⟩

    Reduction formula:
        G^p = c + (1−p)·G*_p + ⟨f̃/g, Π^p⟩ − ⟨λ_d, Π^p⟩

    where G*_p = ½ ⟨σ², Π^p⟩ is the excess growth rate.

    Parameters
    ----------
    s_grid : np.ndarray
        Quantile levels s ∈ [0, 1], shape (M,).
    xi_s : np.ndarray
        Log-cap quantile function ξ(s) on *s_grid*.
    lambda_b : np.ndarray
        Birth intensity on *s_grid*.
    lambda_d : np.ndarray
        Death intensity on *s_grid*.
    tilde_f : np.ndarray
        Tilted reaction term f̃(s) on *s_grid*.
    g_s : np.ndarray
        Quantile density g(s) on *s_grid* (must be > 0).
    sigma2_s : np.ndarray
        σ²(s) — variance of rank-s firms (monthly, annualise ×12 externally).
    b_s : np.ndarray
        Drift rate b(s) of rank-s firms.
    c : float
        Wave speed (translation rate) per unit time.
    p : float
        Diversity parameter ∈ (0, 1).

    Returns
    -------
    dict
        Keys: G_p, G_p_minus_c, G_star_p, excess_growth_term,
        turnover_term, exit_drag.
    """
    diversity = compute_diversity_measure(xi_s, s_grid, p)
    pi = diversity["pi_weights"]
    ds = s_grid[1] - s_grid[0]   # assumes uniform grid

    def _inner(f: np.ndarray) -> float:
        return float(trapezoid(f * pi, s_grid))

    # Full formula
    G_p = _inner(b_s) - _inner(lambda_d)

    # Reduction formula components
    G_star_p = 0.5 * _inner(sigma2_s)                  # excess growth rate

    # f̃/g: turnover-induced term
    g_safe = np.maximum(g_s, 1e-12)
    tf_over_g = tilde_f / g_safe
    turnover_term = _inner(tf_over_g)

    exit_drag = _inner(lambda_d)

    G_p_reduction = c + (1.0 - p) * G_star_p + turnover_term - exit_drag

    return {
        "G_p": G_p,
        "G_p_minus_c": G_p - c,
        "G_star_p": G_star_p,
        "excess_growth_term": (1.0 - p) * G_star_p,
        "turnover_term": turnover_term,
        "exit_drag": exit_drag,
        "G_p_reduction": G_p_reduction,
    }


def compute_persistence_halflife(
    quantile_series: pd.Series,
    max_lag: int = 120,
) -> dict:
    """Estimate rank-persistence half-life from an autocorrelation function.

    Fits an exponential decay ACF(τ) = exp(−κ·τ) to the sample ACF over
    the positive-ACF region, and reports the implied half-life κ⁻¹ ln 2.

    Parameters
    ----------
    quantile_series : pd.Series
        Monthly time series of a single firm's rank quantile (or any
        stationary rank-like process).
    max_lag : int
        Maximum lag (in months) to compute the ACF.

    Returns
    -------
    dict
        Keys: kappa, halflife_months, halflife_years, acf_values,
        fitted_acf.
    """
    y = quantile_series.dropna().values.astype(float)
    n = len(y)
    if n < max_lag + 1:
        max_lag = n - 1

    y_centered = y - y.mean()
    var = np.var(y_centered, ddof=0)
    if var < 1e-14:
        return {
            "kappa": np.nan,
            "halflife_months": np.nan,
            "halflife_years": np.nan,
            "acf_values": np.zeros(max_lag + 1),
            "fitted_acf": np.zeros(max_lag + 1),
        }

    lags = np.arange(0, max_lag + 1)
    acf_values = np.array([
        np.sum(y_centered[:n - lag] * y_centered[lag:]) / (n * var)
        for lag in lags
    ])

    # Find first lag where ACF becomes non-positive
    positive_mask = acf_values > 0
    cutoff = int(np.argmin(positive_mask)) if not positive_mask.all() else max_lag + 1

    if cutoff < 2:
        kappa = np.nan
    else:
        # Fit log-linear: log ACF(τ) = -κτ
        fit_lags = lags[1:cutoff].astype(float)
        log_acf  = np.log(np.maximum(acf_values[1:cutoff], 1e-12))
        if len(fit_lags) < 2:
            kappa = np.nan
        else:
            kappa = float(-np.polyfit(fit_lags, log_acf, 1)[0])

    if np.isfinite(kappa) and kappa > 0:
        halflife_months = float(np.log(2.0) / kappa)
    else:
        halflife_months = np.nan

    fitted_acf = np.exp(-kappa * lags) if np.isfinite(kappa) else np.full_like(lags, np.nan, dtype=float)

    return {
        "kappa": kappa,
        "halflife_months": halflife_months,
        "halflife_years": float(halflife_months / 12.0) if np.isfinite(halflife_months) else np.nan,
        "acf_values": acf_values,
        "fitted_acf": fitted_acf,
    }
