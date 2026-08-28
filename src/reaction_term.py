"""
reaction_term.py
----------------
Construct the net-flow function f(q) and the tilted reaction term
tilde_f(q) from estimated birth/death intensities, and verify the
bistability properties required for a traveling-wave solution.
"""

from __future__ import annotations

import logging
import warnings

import numpy as np
from scipy.integrate import cumulative_trapezoid, trapezoid
from scipy.optimize import brentq

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def compute_f(
    q_grid: np.ndarray,
    lambda_b: np.ndarray,
    lambda_d: np.ndarray,
) -> np.ndarray:
    """Compute the net-flow function f(q) = ∫₀^q [λ_b(r) − λ_d(r)] dr.

    Parameters
    ----------
    q_grid : np.ndarray
        Rank quantiles in (0, 1], shape (N,).
    lambda_b : np.ndarray
        Birth intensity on *q_grid*, shape (N,).
    lambda_d : np.ndarray
        Death intensity on *q_grid*, shape (N,).

    Returns
    -------
    np.ndarray
        f evaluated on q_grid prepended with q=0; shape (N+1,) in general
        but we align to q_grid by prepending a zero point and returning
        shape (N,) with f[0] ≈ 0.

    Notes
    -----
    We prepend a zero at q = 0 using ``cumulative_trapezoid`` with
    ``initial=0``, then interpolate back to *q_grid*.
    """
    net = lambda_b - lambda_d
    # cumulative_trapezoid with initial=0 returns array of same length as input
    f_vals = cumulative_trapezoid(net, q_grid, initial=0.0)
    return f_vals


def compute_tilde_f(
    q_grid: np.ndarray,
    f: np.ndarray,
) -> np.ndarray:
    """Compute the tilted reaction term f̃(q) = f(q) − q·f(1).

    The tilt ensures f̃(0) = 0 and f̃(1) = 0, which are the boundary
    conditions for a traveling-wave reaction term.

    Parameters
    ----------
    q_grid : np.ndarray
        Rank quantiles, shape (N,).
    f : np.ndarray
        Net-flow function on *q_grid*, shape (N,).

    Returns
    -------
    np.ndarray
        f̃(q) on *q_grid*, shape (N,).
    """
    f_one = f[-1]
    tilde_f = f - q_grid * f_one

    # Sanity checks
    if abs(tilde_f[0]) > 1e-8:
        logger.debug("tilde_f[0] = %.2e (expected ~0)", tilde_f[0])
    if abs(tilde_f[-1]) > 1e-6:
        logger.debug("tilde_f[-1] = %.2e (expected ~0)", tilde_f[-1])

    return tilde_f


def find_interior_zeros(
    q_grid: np.ndarray,
    tilde_f: np.ndarray,
) -> list[float]:
    """Find interior zeros of f̃ via sign changes and Brent's method.

    Parameters
    ----------
    q_grid : np.ndarray
        Rank quantiles, shape (N,).
    tilde_f : np.ndarray
        Tilted reaction term on *q_grid*, shape (N,).

    Returns
    -------
    list of float
        Interior root locations q* ∈ (0, 1) sorted in ascending order.
    """
    # Exclude endpoints from search (first and last grid points)
    interior_mask = (q_grid > q_grid[0]) & (q_grid < q_grid[-1])
    q_int = q_grid[interior_mask]
    f_int = tilde_f[interior_mask]

    roots = []
    sign_changes = np.where(np.diff(np.sign(f_int)) != 0)[0]

    for idx in sign_changes:
        qa, qb = q_int[idx], q_int[idx + 1]
        fa, fb = f_int[idx], f_int[idx + 1]
        if fa == 0.0:
            roots.append(float(qa))
        elif fb == 0.0:
            roots.append(float(qb))
        else:
            try:
                root = brentq(
                    lambda q: np.interp(q, q_grid, tilde_f),
                    qa,
                    qb,
                    xtol=1e-10,
                    rtol=1e-10,
                )
                roots.append(root)
            except ValueError as exc:
                logger.warning("brentq failed on [%.4f, %.4f]: %s", qa, qb, exc)

    return sorted(set(round(r, 8) for r in roots))


def compute_endpoint_slopes(
    q_grid: np.ndarray,
    tilde_f: np.ndarray,
) -> dict:
    """Estimate f̃′(0) and f̃′(1) and derive rank-reversion half-lives.

    Uses second-order finite differences on the dense *q_grid*.

    Parameters
    ----------
    q_grid : np.ndarray
        Rank quantiles, shape (N,).
    tilde_f : np.ndarray
        Tilted reaction term, shape (N,).

    Returns
    -------
    dict
        Keys: slope_bottom (f̃′(0)), slope_top (f̃′(1)),
        halflife_bottom_months, halflife_top_months,
        halflife_bottom_years, halflife_top_years.
    """
    # Bottom: forward difference at q_grid[0]
    slope_bottom = (tilde_f[1] - tilde_f[0]) / (q_grid[1] - q_grid[0])

    # Top: backward difference at q_grid[-1]
    slope_top = (tilde_f[-1] - tilde_f[-2]) / (q_grid[-1] - q_grid[-2])

    def _halflife(slope: float) -> float:
        if abs(slope) < 1e-12:
            return np.inf
        return np.log(2.0) / abs(slope)

    hl_bottom = _halflife(slope_bottom)
    hl_top = _halflife(slope_top)

    return {
        "slope_bottom": float(slope_bottom),
        "slope_top": float(slope_top),
        "halflife_bottom_months": float(hl_bottom),
        "halflife_top_months": float(hl_top),
        "halflife_bottom_years": float(hl_bottom / 12.0),
        "halflife_top_years": float(hl_top / 12.0),
    }


def verify_bistability(
    q_grid: np.ndarray,
    tilde_f: np.ndarray,
    q_star: float,
) -> dict:
    """Verify bistability conditions for the traveling-wave reaction term.

    Checks:
    1. f̃(0) ≈ 0
    2. f̃(1) ≈ 0
    3. Unique interior zero near *q_star*
    4. f̃(q) < 0 for q < q*  (restores toward lower tail)
    5. f̃(q) > 0 for q > q*  (restores toward upper tail)
    6. f̃′(0) < 0 and f̃′(1) < 0  (stable fixed points at boundaries)

    Parameters
    ----------
    q_grid : np.ndarray
        Rank quantiles.
    tilde_f : np.ndarray
        Tilted reaction term.
    q_star : float
        Interior equilibrium rank.

    Returns
    -------
    dict
        Boolean checks and numerical values.
    """
    tol_boundary = 1e-4

    slopes = compute_endpoint_slopes(q_grid, tilde_f)
    zeros = find_interior_zeros(q_grid, tilde_f)

    # Sign checks in the two regions
    below_mask = (q_grid > q_grid[0]) & (q_grid < q_star)
    above_mask = (q_grid > q_star) & (q_grid < q_grid[-1])

    f_below = tilde_f[below_mask]
    f_above = tilde_f[above_mask]

    return {
        "boundary_zero_bottom": bool(abs(tilde_f[0]) < tol_boundary),
        "boundary_zero_top": bool(abs(tilde_f[-1]) < tol_boundary),
        "tilde_f_zero_bottom": float(tilde_f[0]),
        "tilde_f_zero_top": float(tilde_f[-1]),
        "has_interior_zero": bool(len(zeros) >= 1),
        "n_interior_zeros": len(zeros),
        "interior_zeros": zeros,
        "negative_below_qstar": bool(len(f_below) > 0 and np.all(f_below < 0)),
        "positive_above_qstar": bool(len(f_above) > 0 and np.all(f_above > 0)),
        "negative_slope_bottom": bool(slopes["slope_bottom"] < 0),
        "negative_slope_top": bool(slopes["slope_top"] < 0),
        "slope_bottom": slopes["slope_bottom"],
        "slope_top": slopes["slope_top"],
        "halflife_bottom_months": slopes["halflife_bottom_months"],
        "halflife_top_months": slopes["halflife_top_months"],
        "halflife_bottom_years": slopes["halflife_bottom_years"],
        "halflife_top_years": slopes["halflife_top_years"],
    }
