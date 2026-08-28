"""
intensity_estimation.py
-----------------------
Estimate rank-dependent entry and exit intensities using Poisson generalised
linear models with natural cubic spline bases.  AIC is used to select the
degrees of freedom.
"""

from __future__ import annotations

import logging
import warnings

import numpy as np
import pandas as pd
from scipy.integrate import trapezoid
import patsy
import statsmodels.api as sm

logger = logging.getLogger(__name__)

_DEFAULT_Q_GRID = np.linspace(0.005, 0.995, 1000)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def bin_events_by_rank(
    events: pd.DataFrame,
    n_bins: int = 100,
) -> pd.DataFrame:
    """Partition (0,1] into equal bins and count events per bin.

    Parameters
    ----------
    events : pd.DataFrame
        Must contain column ``rank_q``.
    n_bins : int
        Number of equal-width bins covering (0, 1].

    Returns
    -------
    pd.DataFrame
        Columns: bin_id, bin_lower, bin_upper, bin_midpoint, count.
    """
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bin_lower = edges[:-1]
    bin_upper = edges[1:]
    bin_midpoint = 0.5 * (bin_lower + bin_upper)

    ranks = events["rank_q"].dropna().values
    counts, _ = np.histogram(ranks, bins=edges)

    return pd.DataFrame(
        {
            "bin_id": np.arange(n_bins),
            "bin_lower": bin_lower,
            "bin_upper": bin_upper,
            "bin_midpoint": bin_midpoint,
            "count": counts.astype(np.int64),
        }
    )


def fit_poisson_spline(
    binned_counts: pd.DataFrame,
    aggregate_rate: float,
    n_firms_months: int,
    df_range: range = range(4, 9),
    event_ranks: pd.Series | None = None,
) -> dict:
    """Fit a Poisson GLM with natural cubic spline to binned event counts.

    AIC is used to select the best degrees of freedom from *df_range*.

    Parameters
    ----------
    binned_counts : pd.DataFrame
        Output of :func:`bin_events_by_rank`.
    aggregate_rate : float
        r_b or r_d — overall events per firm-month.
    n_firms_months : int
        Total firm-month exposure.
    df_range : range
        Degrees of freedom to search over (inclusive).
    event_ranks : pd.Series, optional
        Raw event rank values; when provided, knots are placed at their
        quantiles.  Otherwise uniform knot placement is used.

    Returns
    -------
    dict
        Keys: selected_df, aic_scores, fitted_counts, spline_basis,
        coefficients, model, x_train, design_info.
    """
    x = binned_counts["bin_midpoint"].values
    y = binned_counts["count"].values.astype(float)

    total_events = aggregate_rate * n_firms_months
    n_bins = len(x)
    bin_exposure = np.full(n_bins, total_events / n_bins)
    log_offset = np.log(np.maximum(bin_exposure, 1e-10))

    best_aic = np.inf
    best_df = None
    best_model = None
    best_basis = None
    best_design_info = None
    aic_scores: dict[int, float] = {}

    for df in df_range:
        try:
            if event_ranks is not None and len(event_ranks) >= df:
                knot_quantiles = np.linspace(0, 100, df - 1)[1:-1]
                knots = np.percentile(event_ranks.dropna(), knot_quantiles)
            else:
                knots = None

            basis, design_info = _build_cr_basis(x, df=df, knots=knots)
            exog = sm.add_constant(basis, has_constant="add")
            glm = sm.GLM(
                y,
                exog,
                family=sm.families.Poisson(),
                offset=log_offset,
            )
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                result = glm.fit(disp=0)

            aic = result.aic
            aic_scores[df] = aic

            if aic < best_aic:
                best_aic = aic
                best_df = df
                best_model = result
                best_basis = exog
                best_design_info = design_info

        except Exception as exc:
            logger.debug("Poisson spline df=%d failed: %s", df, exc)
            aic_scores[df] = np.inf

    if best_model is None:
        raise RuntimeError("All degrees-of-freedom candidates failed to converge.")

    fitted_counts = best_model.fittedvalues

    return {
        "selected_df": best_df,
        "aic_scores": aic_scores,
        "fitted_counts": fitted_counts,
        "spline_basis": best_basis,
        "coefficients": best_model.params,
        "model": best_model,
        "x_train": x,
        "design_info": best_design_info,
    }


def scale_intensity_to_rate(
    fitted_shape: np.ndarray,
    q_grid: np.ndarray,
    target_rate: float,
) -> np.ndarray:
    """Scale a fitted intensity shape to integrate to *target_rate* over [0,1].

    Parameters
    ----------
    fitted_shape : np.ndarray
        Non-negative shape function h(q) on *q_grid*.
    q_grid : np.ndarray
        Evaluation points in (0, 1].
    target_rate : float
        Desired integral ∫₀¹ λ(q) dq = target_rate.

    Returns
    -------
    np.ndarray
        Scaled intensity λ(q) = target_rate * h(q) / ∫ h(q) dq.
    """
    shape = np.maximum(fitted_shape, 0.0)
    integral = trapezoid(shape, q_grid)
    if integral <= 0:
        logger.warning("Fitted shape integrates to ≤ 0; returning flat intensity.")
        return np.full_like(q_grid, target_rate)
    return target_rate * shape / integral


def estimate_intensities(
    entrances: pd.DataFrame,
    exits: pd.DataFrame,
    panel: pd.DataFrame,
    n_bins: int = 100,
    df_range: range = range(4, 9),
) -> dict:
    """Full pipeline: estimate λ_b(q) and λ_d(q) from event data.

    Parameters
    ----------
    entrances : pd.DataFrame
        Output of :func:`~src.event_extraction.extract_entrances`.
    exits : pd.DataFrame
        Output of :func:`~src.event_extraction.extract_exits`.
    panel : pd.DataFrame
        Full permco-month panel for exposure computation.
    n_bins : int
        Rank bins for event counting.
    df_range : range
        Spline degrees-of-freedom search range.

    Returns
    -------
    dict
        Keys: q_grid, lambda_b, lambda_d, r_b, r_d,
        birth_model, death_model.
    """
    from src.event_extraction import compute_event_rates

    rates = compute_event_rates(entrances, exits, panel)
    r_b = rates["r_b"]
    r_d = rates["r_d"]
    n_firms_months = rates["total_firm_months"]

    birth_bins = bin_events_by_rank(entrances, n_bins=n_bins)
    death_bins = bin_events_by_rank(exits, n_bins=n_bins)

    birth_fit = fit_poisson_spline(
        birth_bins,
        aggregate_rate=r_b,
        n_firms_months=n_firms_months,
        df_range=df_range,
        event_ranks=entrances["rank_q"],
    )
    death_fit = fit_poisson_spline(
        death_bins,
        aggregate_rate=r_d,
        n_firms_months=n_firms_months,
        df_range=df_range,
        event_ranks=exits["rank_q"],
    )

    q_grid = _DEFAULT_Q_GRID

    # Evaluate fitted shape on fine grid
    birth_shape = _evaluate_on_grid(birth_fit, q_grid)
    death_shape = _evaluate_on_grid(death_fit, q_grid)

    lambda_b = scale_intensity_to_rate(birth_shape, q_grid, r_b)
    lambda_d = scale_intensity_to_rate(death_shape, q_grid, r_d)

    return {
        "q_grid": q_grid,
        "lambda_b": lambda_b,
        "lambda_d": lambda_d,
        "r_b": r_b,
        "r_d": r_d,
        "birth_model": birth_fit,
        "death_model": death_fit,
    }


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------


def _build_cr_basis(
    x: np.ndarray,
    df: int,
    knots: np.ndarray | None,
) -> tuple[np.ndarray, object]:
    """Build a natural cubic spline (cr) design matrix using patsy.

    Returns
    -------
    tuple
        (design_matrix : np.ndarray, design_info : patsy.DesignInfo)
    """
    if knots is not None and len(knots) > 0:
        knot_list = ",".join([str(k) for k in knots])
        formula = f"cr(x, knots=[{knot_list}])"
    else:
        formula = f"cr(x, df={df})"

    data = {"x": x}
    design = patsy.dmatrix(formula, data, return_type="matrix")
    return np.asarray(design), design.design_info


def _evaluate_on_grid(fit_result: dict, q_grid: np.ndarray) -> np.ndarray:
    """Evaluate a fitted Poisson spline model on a new grid of q values.

    Uses the stored patsy DesignInfo for proper out-of-sample prediction,
    ensuring knot positions and basis functions are identical to training.
    """
    coeffs = fit_result["coefficients"]
    design_info = fit_result.get("design_info")

    if design_info is not None:
        try:
            # Apply the exact same transformation used at training time
            new_data = {"x": q_grid}
            basis_new = patsy.build_design_matrices(
                [design_info], new_data, return_type="matrix"
            )[0]
            basis_arr = np.asarray(basis_new)
            exog_new = sm.add_constant(basis_arr, has_constant="add")
            if exog_new.shape[1] == len(coeffs):
                return np.exp(exog_new @ coeffs)
        except Exception as exc:
            logger.debug("patsy build_design_matrices failed: %s; falling back.", exc)

    # Fallback: column-wise interpolation from training x values
    x_train = fit_result.get("x_train")
    basis_train = fit_result.get("spline_basis")
    if x_train is not None and basis_train is not None:
        n_cols = basis_train.shape[1]
        basis_on_grid = np.column_stack(
            [np.interp(q_grid, x_train, basis_train[:, c]) for c in range(n_cols)]
        )
        return np.exp(basis_on_grid @ coeffs)

    # Last resort: constant equal to mean fitted value
    mean_fit = np.mean(fit_result["fitted_counts"])
    return np.full(len(q_grid), max(mean_fit, 1e-10))
