"""
volatility.py
-------------
Estimate rank-dependent (cross-sectional) volatility σ(q) from a
monthly equity panel.  Returns a smooth annualised volatility function
over the rank quantile grid.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from scipy.interpolate import CubicSpline

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def estimate_rank_volatility(
    panel: pd.DataFrame,
    n_bins: int = 50,
) -> dict:
    """Estimate rank-dependent annualised return volatility σ(q).

    Each firm-month observation is assigned to a rank bin based on
    ``rank_q``.  Within each bin the cross-sectional standard deviation
    of monthly log returns is computed, then smoothed with a cubic spline
    and annualised by √12.

    Parameters
    ----------
    panel : pd.DataFrame
        Must contain columns: ``rank_q`` (rank quantile ∈ (0,1]) and
        ``ret`` (monthly log return).
    n_bins : int
        Number of rank bins.

    Returns
    -------
    dict
        Keys:
        - ``q_grid`` : np.ndarray, shape (n_bins,) — bin midpoints.
        - ``sigma_monthly`` : np.ndarray — within-bin std of monthly returns.
        - ``sigma_annual`` : np.ndarray — annualised (×√12) volatility.
        - ``sigma_smooth_func`` : callable — smooth cubic-spline interpolator
          (extrapolates flat beyond the outermost knots).
    """
    data = panel[["rank_q", "ret"]].dropna()
    if len(data) == 0:
        raise ValueError("Panel contains no rows with valid rank_q and ret.")

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    midpoints = 0.5 * (edges[:-1] + edges[1:])

    sigma_monthly = np.full(n_bins, np.nan)
    for i in range(n_bins):
        mask = (data["rank_q"] > edges[i]) & (data["rank_q"] <= edges[i + 1])
        subset = data.loc[mask, "ret"]
        if len(subset) >= 2:
            sigma_monthly[i] = float(subset.std(ddof=1))

    # Fill any empty bins by linear interpolation between neighbours
    sigma_monthly = _fill_nans(sigma_monthly)
    sigma_annual = sigma_monthly * np.sqrt(12.0)

    # Smooth with cubic spline
    cs = CubicSpline(midpoints, sigma_annual, bc_type="not-a-knot", extrapolate=False)

    def sigma_smooth_func(q: np.ndarray) -> np.ndarray:
        """Evaluate smoothed annualised σ(q); flat extrapolation outside knots."""
        q = np.asarray(q)
        result = cs(q)
        result = np.where(q < midpoints[0], sigma_annual[0], result)
        result = np.where(q > midpoints[-1], sigma_annual[-1], result)
        return result

    return {
        "q_grid": midpoints,
        "sigma_monthly": sigma_monthly,
        "sigma_annual": sigma_annual,
        "sigma_smooth_func": sigma_smooth_func,
    }


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------


def _fill_nans(arr: np.ndarray) -> np.ndarray:
    """Fill NaN values by linear interpolation between valid neighbours."""
    arr = arr.copy()
    valid = np.isfinite(arr)
    if valid.all():
        return arr
    if not valid.any():
        arr[:] = 0.0
        return arr
    idx = np.arange(len(arr))
    arr[~valid] = np.interp(idx[~valid], idx[valid], arr[valid])
    return arr
