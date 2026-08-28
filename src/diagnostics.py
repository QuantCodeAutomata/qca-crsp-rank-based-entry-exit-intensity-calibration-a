"""
diagnostics.py
--------------
Goodness-of-fit diagnostics for the Poisson spline intensity estimates.
"""

from __future__ import annotations

import logging
import warnings

import numpy as np
import pandas as pd
from scipy.integrate import cumulative_trapezoid, trapezoid
import statsmodels.api as sm

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def compute_event_rank_cdf_discrepancy(
    events: pd.DataFrame,
    lambda_e: np.ndarray,
    q_grid: np.ndarray,
) -> float:
    """Max absolute discrepancy between empirical and model event-rank CDFs.

    The empirical CDF is computed from the event rank quantiles.  The
    model CDF is the normalised cumulative integral of *lambda_e*.

    Parameters
    ----------
    events : pd.DataFrame
        Event DataFrame with column ``rank_q``.
    lambda_e : np.ndarray
        Fitted intensity on *q_grid*, shape (N,).
    q_grid : np.ndarray
        Rank quantiles, shape (N,).

    Returns
    -------
    float
        Maximum absolute discrepancy (Kolmogorov–Smirnov-like statistic).
    """
    ranks = events["rank_q"].dropna().sort_values().values
    n = len(ranks)
    if n == 0:
        return np.nan

    # Empirical CDF at q_grid points
    ecdf = np.searchsorted(ranks, q_grid, side="right") / n

    # Model CDF: normalised cumulative integral of lambda_e
    cumulative = cumulative_trapezoid(lambda_e, q_grid, initial=0.0)
    total = cumulative[-1]
    if total <= 0:
        logger.warning("lambda_e integrates to ≤ 0; CDF discrepancy undefined.")
        return np.nan
    model_cdf = cumulative / total

    return float(np.max(np.abs(ecdf - model_cdf)))


def fit_negative_binomial(
    binned_counts: pd.DataFrame,
    fitted_means: np.ndarray,
) -> dict | None:
    """Fit a Negative Binomial model to binned counts as an overdispersion check.

    Parameters
    ----------
    binned_counts : pd.DataFrame
        Output of :func:`~src.intensity_estimation.bin_events_by_rank`.
    fitted_means : np.ndarray
        Poisson fitted means from the GLM, shape (n_bins,).

    Returns
    -------
    dict or None
        Keys: dispersion (α in NB parameterisation), pearson_chisq_per_df,
        aic.  Returns None (with a warning) if fitting fails.
    """
    y = binned_counts["count"].values.astype(float)

    # Use fitted Poisson means as offset (log scale) — we fit NB with a
    # constant mean offset to estimate the dispersion parameter only.
    log_mu = np.log(np.maximum(fitted_means, 1e-10))

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            exog = np.ones((len(y), 1))
            nb_model = sm.NegativeBinomial(y, exog, offset=log_mu)
            nb_result = nb_model.fit(disp=0, method="nm")

        alpha = float(nb_result.params[-1]) if len(nb_result.params) > 1 else float(nb_result.params[0])

        # Pearson chi-squared statistic
        pearson_resid = (y - fitted_means) / np.sqrt(
            fitted_means + alpha * fitted_means**2
        )
        pearson_chisq_per_df = float(
            np.sum(pearson_resid**2) / max(len(y) - 2, 1)
        )

        return {
            "dispersion": alpha,
            "pearson_chisq_per_df": pearson_chisq_per_df,
            "aic": float(nb_result.aic),
        }

    except Exception as exc:
        logger.warning("Negative Binomial fit failed: %s", exc)
        return None
