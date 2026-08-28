"""
bootstrap.py
------------
Parametric Poisson bootstrap for uncertainty quantification of the
rank-dependent intensity estimates, reaction term, and derived quantities.
"""

from __future__ import annotations

import logging
import warnings

import numpy as np
import pandas as pd
import statsmodels.api as sm

from src.intensity_estimation import scale_intensity_to_rate
from src.reaction_term import (
    compute_f,
    compute_tilde_f,
    compute_endpoint_slopes,
    find_interior_zeros,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def poisson_bootstrap_intensity(
    birth_binned: pd.DataFrame,
    death_binned: pd.DataFrame,
    birth_model: object,
    death_model: object,
    birth_basis: np.ndarray,
    death_basis: np.ndarray,
    q_grid: np.ndarray,
    r_b: float,
    r_d: float,
    n_replicates: int = 1000,
    seed: int = 42,
    birth_x_train: np.ndarray | None = None,
    death_x_train: np.ndarray | None = None,
) -> dict:
    """Run parametric Poisson bootstrap over intensity estimates.

    For each replicate:
    1. Resample bin counts from Poisson(fitted_mean) for births and deaths.
    2. Refit GLM using the fixed spline bases.
    3. Reconstruct λ_b, λ_d on q_grid, scale to aggregate rates.
    4. Compute f, f̃, q*, endpoint slopes, half-lives.

    Parameters
    ----------
    birth_binned : pd.DataFrame
        Output of :func:`~src.intensity_estimation.bin_events_by_rank`
        for entrances.
    death_binned : pd.DataFrame
        Output of :func:`~src.intensity_estimation.bin_events_by_rank`
        for exits.
    birth_model : fitted statsmodels GLM result
        From ``birth_fit['model']``.
    death_model : fitted statsmodels GLM result
        From ``death_fit['model']``.
    birth_basis : np.ndarray
        Design matrix used for birth GLM (from ``birth_fit['spline_basis']``).
    death_basis : np.ndarray
        Design matrix used for death GLM (from ``death_fit['spline_basis']``).
    q_grid : np.ndarray
        Fine grid on (0,1] for intensity evaluation.
    r_b : float
        Aggregate birth rate (events per firm-month).
    r_d : float
        Aggregate death rate (events per firm-month).
    n_replicates : int
        Number of bootstrap replicates.
    seed : int
        Master random seed.
    birth_x_train : np.ndarray, optional
        Bin midpoints used to fit birth model (from ``birth_fit['x_train']``).
    death_x_train : np.ndarray, optional
        Bin midpoints used to fit death model (from ``death_fit['x_train']``).

    Returns
    -------
    dict
        Arrays of shape (n_replicates,) for: q_star, slope_bottom,
        slope_top, halflife_bottom_months, halflife_top_years.
    """
    rng = np.random.default_rng(seed)

    birth_fitted = birth_model.fittedvalues
    death_fitted = death_model.fittedvalues

    # Derive x_train from binned DataFrames if not supplied
    if birth_x_train is None:
        birth_x_train = birth_binned["bin_midpoint"].values
    if death_x_train is None:
        death_x_train = death_binned["bin_midpoint"].values

    q_stars = np.full(n_replicates, np.nan)
    slope_bottoms = np.full(n_replicates, np.nan)
    slope_tops = np.full(n_replicates, np.nan)
    halflife_bottom_months = np.full(n_replicates, np.nan)
    halflife_top_years = np.full(n_replicates, np.nan)

    for rep in range(n_replicates):
        try:
            # ---------- resample counts ----------
            birth_counts_rep = rng.poisson(birth_fitted).astype(float)
            death_counts_rep = rng.poisson(death_fitted).astype(float)

            # ---------- refit GLMs ----------
            birth_shape_rep = _refit_and_evaluate(
                birth_counts_rep, birth_basis, birth_model, q_grid, birth_x_train
            )
            death_shape_rep = _refit_and_evaluate(
                death_counts_rep, death_basis, death_model, q_grid, death_x_train
            )

            # ---------- scale ----------
            lb = scale_intensity_to_rate(birth_shape_rep, q_grid, r_b)
            ld = scale_intensity_to_rate(death_shape_rep, q_grid, r_d)

            # ---------- reaction term ----------
            f = compute_f(q_grid, lb, ld)
            tf = compute_tilde_f(q_grid, f)

            zeros = find_interior_zeros(q_grid, tf)
            if zeros:
                q_stars[rep] = zeros[0]
            else:
                q_stars[rep] = np.nan

            slopes = compute_endpoint_slopes(q_grid, tf)
            slope_bottoms[rep] = slopes["slope_bottom"]
            slope_tops[rep] = slopes["slope_top"]
            halflife_bottom_months[rep] = slopes["halflife_bottom_months"]
            halflife_top_years[rep] = slopes["halflife_top_years"]

        except Exception as exc:
            logger.debug("Bootstrap replicate %d failed: %s", rep, exc)
            continue

    return {
        "q_star": q_stars,
        "slope_bottom": slope_bottoms,
        "slope_top": slope_tops,
        "halflife_bottom_months": halflife_bottom_months,
        "halflife_top_years": halflife_top_years,
    }


def compute_bootstrap_intervals(
    bootstrap_results: dict,
    alpha: float = 0.10,
) -> dict:
    """Compute (1 − α) percentile confidence intervals from bootstrap arrays.

    Parameters
    ----------
    bootstrap_results : dict
        Output of :func:`poisson_bootstrap_intensity`.
    alpha : float
        Total tail probability; e.g. 0.10 gives a 90% interval.

    Returns
    -------
    dict
        For each key *k* in *bootstrap_results*, provides ``k_lo`` and
        ``k_hi`` (lower and upper percentile bounds).
    """
    lo_pct = 100.0 * (alpha / 2.0)
    hi_pct = 100.0 * (1.0 - alpha / 2.0)

    intervals: dict[str, float] = {}
    for key, arr in bootstrap_results.items():
        valid = arr[~np.isnan(arr)]
        if len(valid) == 0:
            intervals[f"{key}_lo"] = np.nan
            intervals[f"{key}_hi"] = np.nan
        else:
            intervals[f"{key}_lo"] = float(np.percentile(valid, lo_pct))
            intervals[f"{key}_hi"] = float(np.percentile(valid, hi_pct))

    return intervals


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------


def _refit_and_evaluate(
    counts_rep: np.ndarray,
    basis_train: np.ndarray,
    original_model,
    q_grid: np.ndarray,
    x_train: np.ndarray,
) -> np.ndarray:
    """Refit a Poisson GLM with resampled counts and evaluate on q_grid.

    The spline basis is held fixed (same columns as the original fit).
    Column-wise interpolation maps the training basis to the evaluation grid.

    Parameters
    ----------
    counts_rep : np.ndarray
        Resampled bin counts, shape (n_bins,).
    basis_train : np.ndarray
        Fixed design matrix used in the original fit, shape (n_bins, p).
    original_model :
        Original fitted GLM result (provides offset).
    q_grid : np.ndarray
        Evaluation grid.
    x_train : np.ndarray
        Bin midpoints used to fit the original model, shape (n_bins,).

    Returns
    -------
    np.ndarray
        Fitted intensity values on q_grid, shape (len(q_grid),).
    """
    offset = original_model.model.offset

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        glm = sm.GLM(
            counts_rep,
            basis_train,
            family=sm.families.Poisson(),
            offset=offset,
        )
        result = glm.fit(start_params=original_model.params, disp=0)

    # Interpolate each basis column from training grid to q_grid
    n_cols = basis_train.shape[1]
    basis_on_grid = np.column_stack(
        [np.interp(q_grid, x_train, basis_train[:, c]) for c in range(n_cols)]
    )
    linear_pred = basis_on_grid @ result.params
    return np.exp(linear_pred)
