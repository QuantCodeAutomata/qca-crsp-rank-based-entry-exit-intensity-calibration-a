"""
quantile_density.py
-------------------
Estimate the cross-sectional quantile density g(s) of the log market
capitalisation distribution by pooling centered monthly cross-sections
and fitting a Gaussian kernel density estimator.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde
from scipy.interpolate import interp1d

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def estimate_quantile_density(
    panel: pd.DataFrame,
    last_n_months: int = 24,
) -> dict:
    """Estimate the cross-sectional quantile density g(s).

    Uses the most recent *last_n_months* monthly cross-sections.  Within
    each month, log market caps are centered by subtracting the month's
    cross-sectional median.  The pooled centered observations are fitted
    with a Gaussian KDE.  The quantile density g(s) is evaluated as the
    KDE density at the empirical quantile Q̂(s).

    Parameters
    ----------
    panel : pd.DataFrame
        Must contain columns: ``date``, ``permco``, ``log_mktcap``.
    last_n_months : int
        Number of most-recent monthly cross-sections to pool.

    Returns
    -------
    dict
        Keys:
        - ``s_grid`` : np.ndarray, shape (1000,) — quantile levels in [0.01, 0.99].
        - ``g`` : np.ndarray — quantile density g(s) > 0 everywhere on s_grid.
        - ``kde`` : scipy ``gaussian_kde`` object fitted to centered log-caps.
        - ``quantile_func`` : callable — Q̂(s) maps quantile level to centered log-cap.
    """
    # Select last last_n_months distinct months
    all_months = sorted(panel["date"].unique())
    selected_months = all_months[-last_n_months:]

    sub = panel[panel["date"].isin(selected_months)].copy()
    if len(sub) == 0:
        raise ValueError("No observations in the selected months.")

    # Center by subtracting monthly median log_mktcap
    median_by_month = sub.groupby("date")["log_mktcap"].transform("median")
    sub["centered_log_cap"] = sub["log_mktcap"] - median_by_month

    centered = sub["centered_log_cap"].dropna().values

    if len(centered) < 10:
        raise ValueError("Insufficient observations to estimate quantile density.")

    # Gaussian KDE with Silverman bandwidth
    kde = gaussian_kde(centered, bw_method="silverman")

    # Empirical quantile function via sorted data
    centered_sorted = np.sort(centered)
    n = len(centered_sorted)
    empirical_probs = (np.arange(1, n + 1) - 0.5) / n   # Hazen plotting positions
    quantile_func = interp1d(
        empirical_probs,
        centered_sorted,
        kind="linear",
        bounds_error=False,
        fill_value=(centered_sorted[0], centered_sorted[-1]),
    )

    # Evaluate g(s) = KDE density at Q̂(s)
    s_grid = np.linspace(0.01, 0.99, 1000)
    q_at_s = quantile_func(s_grid)
    g = kde.evaluate(q_at_s)

    # Enforce strict positivity (KDE can give near-zero tails)
    g = np.maximum(g, 1e-12)

    return {
        "s_grid": s_grid,
        "g": g,
        "kde": kde,
        "quantile_func": quantile_func,
    }
