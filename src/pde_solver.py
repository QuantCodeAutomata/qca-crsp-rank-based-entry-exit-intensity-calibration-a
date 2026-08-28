"""
pde_solver.py
-------------
Traveling-wave PDE solver using implicit Euler finite differences.

Solves:
    ∂w/∂t = (σ²/2) ∂²w/∂y² − μ̃ ∂w/∂y + f̃(w)

where w(y,t) is the CDF of log market capitalisation, σ is the diffusion
coefficient, μ̃ is the wave speed, and f̃(w) is the tilted reaction term
(a bistable nonlinearity satisfying f̃(0)=f̃(1)=0).
"""

from __future__ import annotations

import logging
from typing import Callable

import numpy as np
from scipy.linalg import solve_banded
from scipy.integrate import cumulative_trapezoid
from scipy.interpolate import interp1d

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def build_pde_domain(
    y_init_support: tuple[float, float],
    n_months: int,
    sigma: float,
    mu_tilde: float,
    n_margin_sigmas: float = 6.0,
) -> tuple[float, float, int]:
    """Build a spatial domain wide enough to avoid boundary contamination.

    Parameters
    ----------
    y_init_support : tuple of float
        (y_min_init, y_max_init) — initial support of the CDF profile.
    n_months : int
        Number of time steps (months) to simulate.
    sigma : float
        Diffusion coefficient (annualised std / √12).
    mu_tilde : float
        Wave speed (drift per month).
    n_margin_sigmas : float
        Number of standard deviations of margin to add.

    Returns
    -------
    tuple
        (y_min, y_max, n_points=2000)
    """
    T = n_months
    diffusion_margin = n_margin_sigmas * sigma * np.sqrt(T)
    advection_margin = abs(mu_tilde) * T

    total_margin = diffusion_margin + advection_margin

    y_min = y_init_support[0] - total_margin
    y_max = y_init_support[1] + total_margin

    return y_min, y_max, 2000


def solve_pde_constant_coeff(
    initial_cdf: np.ndarray,
    y_init: np.ndarray,
    sigma: float,
    mu_tilde: float,
    tilde_f_func: Callable[[np.ndarray], np.ndarray],
    n_months: int = 1200,
    dt: float = 0.1,
    n_points: int = 2000,
    snapshot_months: list[int] | None = None,
) -> dict:
    """Solve the traveling-wave PDE with constant diffusion/advection.

    Uses implicit Euler for the linear (diffusion + advection) operator
    and explicit (lagged) evaluation of the nonlinear reaction f̃(w).

    Boundary conditions: w = 0 at left, w = 1 at right.

    Parameters
    ----------
    initial_cdf : np.ndarray
        Initial CDF profile on *y_init*.
    y_init : np.ndarray
        Spatial grid for the initial condition.
    sigma : float
        Volatility per sqrt(month).
    mu_tilde : float
        Wave speed per month (signed drift).
    tilde_f_func : callable
        f̃(w) — reaction term as a function of w ∈ [0,1].
    n_months : int
        Number of months to simulate.
    dt : float
        Time step in months.
    n_points : int
        Number of spatial grid points.
    snapshot_months : list of int, optional
        Months at which to save a copy of w.  When provided, each
        requested month is stored in the returned ``w_snapshots`` dict.

    Returns
    -------
    dict
        Keys: y_grid, w_900, w_1200, population_history, w_snapshots.
    """
    y_min = float(y_init.min()) - 6.0 * sigma * np.sqrt(n_months)
    y_max = float(y_init.max()) + 6.0 * sigma * np.sqrt(n_months)
    y_grid = np.linspace(y_min, y_max, n_points)
    dy = y_grid[1] - y_grid[0]

    # Interpolate initial condition onto computational grid
    w = np.interp(y_grid, y_init, initial_cdf)
    w = np.clip(w, 0.0, 1.0)
    w[0] = 0.0
    w[-1] = 1.0

    # Precompute tridiagonal coefficients
    D = sigma**2 / 2.0
    A_coeff = D / dy**2
    B_coeff = mu_tilde / (2.0 * dy)    # centred advection

    # Banded matrix storage for scipy.linalg.solve_banded (3-band)
    # ab[0, :] = upper diagonal
    # ab[1, :] = main diagonal
    # ab[2, :] = lower diagonal
    n = n_points
    n_steps = int(round(n_months / dt))

    population_history = []

    # Pre-compute snapshot steps
    snapshot_steps = {}
    if snapshot_months is not None:
        for sm in snapshot_months:
            snapshot_steps[int(round(sm / dt))] = sm
    w_snapshots: dict[int, np.ndarray] = {}

    for step in range(n_steps):
        # Explicit reaction term at current w
        reaction = tilde_f_func(w) * dt

        # Build tridiagonal system (interior points only)
        # (I - dt * L) w^{n+1} = w^n + dt * f̃(w^n)
        rhs = w.copy()
        rhs[1:-1] += reaction[1:-1]

        # Interior rows only: indices 1 .. n-2
        ni = n - 2  # number of interior points
        upper = np.full(ni, -(A_coeff - B_coeff) * dt)
        main  = np.full(ni,  1.0 + 2.0 * A_coeff * dt)
        lower = np.full(ni, -(A_coeff + B_coeff) * dt)

        # Apply boundary contributions to rhs
        rhs_int = rhs[1:-1].copy()
        rhs_int[0]  -= lower[0]  * w[0]     # left boundary = 0
        rhs_int[-1] -= upper[-1] * w[-1]    # right boundary = 1

        ab = np.zeros((3, ni))
        ab[0, 1:]  = upper[1:]   # upper diagonal (shifted)
        ab[1, :]   = main
        ab[2, :-1] = lower[:-1]  # lower diagonal (shifted)

        w_int = solve_banded((1, 1), ab, rhs_int)
        w[1:-1] = np.clip(w_int, 0.0, 1.0)
        w[0] = 0.0
        w[-1] = 1.0

        t_now = (step + 1) * dt
        population_history.append(float(t_now))

        if step + 1 in snapshot_steps:
            req_month = snapshot_steps[step + 1]
            w_snapshots[req_month] = w.copy()

    w_final = w.copy()
    w_900 = w_snapshots.get(900, w_final)
    w_1200 = w_snapshots.get(1200, w_final)

    return {
        "y_grid": y_grid,
        "w_900": w_900,
        "w_1200": w_1200,
        "population_history": np.array(population_history),
        "w_snapshots": w_snapshots,
    }


def solve_pde_rank_dependent(
    initial_cdf: np.ndarray,
    y_init: np.ndarray,
    sigma_func: Callable[[np.ndarray], np.ndarray],
    mu_tilde_func: Callable[[np.ndarray], np.ndarray],
    tilde_f_func: Callable[[np.ndarray], np.ndarray],
    n_months: int = 1200,
    dt: float = 0.1,
    n_points: int = 2000,
    snapshot_months: list[int] | None = None,
) -> dict:
    """Solve the traveling-wave PDE with rank-dependent coefficients.

    Uses conservative flux form for diffusion:
        ∂w/∂t = ∂/∂y[A′(w) ∂w/∂y] − μ̃(w) ∂w/∂y + f̃(w)

    where A(q) = ∫₀^q σ²(r)/2 dr.

    Parameters
    ----------
    initial_cdf : np.ndarray
        Initial CDF on *y_init*.
    y_init : np.ndarray
        Spatial grid for initial condition.
    sigma_func : callable
        σ(q) — diffusion coefficient as function of rank q ∈ [0,1].
    mu_tilde_func : callable
        μ̃(q) — wave speed as function of rank q.
    tilde_f_func : callable
        f̃(w) — reaction term.
    n_months : int
        Simulation horizon in months.
    dt : float
        Time step in months.
    n_points : int
        Spatial grid points.
    snapshot_months : list of int, optional
        Months at which to save a copy of w.  When provided, each
        requested month is stored in the returned ``w_snapshots`` dict.

    Returns
    -------
    dict
        Keys: y_grid, w_900, w_1200, population_history, w_snapshots.
    """
    # Use a representative constant sigma for domain sizing
    q_repr = np.linspace(0.01, 0.99, 200)
    sigma_mean = float(np.mean(sigma_func(q_repr)))

    y_min = float(y_init.min()) - 6.0 * sigma_mean * np.sqrt(n_months)
    y_max = float(y_init.max()) + 6.0 * sigma_mean * np.sqrt(n_months)
    y_grid = np.linspace(y_min, y_max, n_points)
    dy = y_grid[1] - y_grid[0]

    w = np.interp(y_grid, y_init, initial_cdf)
    w = np.clip(w, 0.0, 1.0)
    w[0] = 0.0
    w[-1] = 1.0

    n = n_points
    n_steps = int(round(n_months / dt))

    population_history = []

    # Pre-compute snapshot steps
    snapshot_steps = {}
    if snapshot_months is not None:
        for sm in snapshot_months:
            snapshot_steps[int(round(sm / dt))] = sm
    w_snapshots: dict[int, np.ndarray] = {}

    for step in range(n_steps):
        w_clipped = np.clip(w, 0.0, 1.0)

        # Evaluate coefficients at current w (= rank percentile)
        sig2_half = 0.5 * sigma_func(w_clipped) ** 2   # A′(w)
        mu_w = mu_tilde_func(w_clipped)
        reaction = tilde_f_func(w_clipped) * dt

        # Conservative diffusion flux: D_{i+1/2} = (A′(w_i)+A′(w_{i+1}))/2
        # D_right[j] = face diffusivity between node j and j+1, shape (n-1,)
        D_right = 0.5 * (sig2_half[:-1] + sig2_half[1:])

        # Interior nodes i = 1 .. n-2: left face = D_right[i-1], right face = D_right[i]
        a_lower = D_right[:-1] / dy**2   # shape (n-2,)
        a_upper = D_right[1:]  / dy**2   # shape (n-2,)
        a_main  = a_lower + a_upper

        # Centred advection
        mu_int = mu_w[1:-1]
        adv_lower = mu_int / (2.0 * dy)
        adv_upper = -mu_int / (2.0 * dy)

        ni = n - 2
        upper = -(a_upper + adv_upper) * dt
        main  =  1.0 + a_main * dt
        lower = -(a_lower + adv_lower) * dt

        rhs_int = w[1:-1] + reaction[1:-1]
        rhs_int[0]  -= lower[0]  * w[0]
        rhs_int[-1] -= upper[-1] * w[-1]

        ab = np.zeros((3, ni))
        ab[0, 1:]  = upper[1:]
        ab[1, :]   = main
        ab[2, :-1] = lower[:-1]

        w_int = solve_banded((1, 1), ab, rhs_int)
        w[1:-1] = np.clip(w_int, 0.0, 1.0)
        w[0] = 0.0
        w[-1] = 1.0

        t_now = (step + 1) * dt
        population_history.append(float(t_now))

        if step + 1 in snapshot_steps:
            req_month = snapshot_steps[step + 1]
            w_snapshots[req_month] = w.copy()

    w_final = w.copy()
    w_900 = w_snapshots.get(900, w_final)
    w_1200 = w_snapshots.get(1200, w_final)

    return {
        "y_grid": y_grid,
        "w_900": w_900,
        "w_1200": w_1200,
        "population_history": np.array(population_history),
        "w_snapshots": w_snapshots,
    }


def compute_profile_drift(
    w_900: np.ndarray,
    w_1200: np.ndarray,
    y_grid: np.ndarray,
) -> float:
    """Measure traveling-wave profile convergence via recentered sup-norm.

    Both profiles are recentered at their medians before computing the
    sup-norm difference.  A small value indicates the wave has converged
    to a traveling profile.  The two inputs can be profiles at any two
    different times, not only t=900 and t=1200.

    Parameters
    ----------
    w_900 : np.ndarray
        CDF profile at the earlier time (e.g. t = 900 months).
    w_1200 : np.ndarray
        CDF profile at the later time (e.g. t = 1200 months).
    y_grid : np.ndarray
        Shared spatial grid.

    Returns
    -------
    float
        Sup-norm ‖w_900(·+shift) − w_1200(·)‖_∞ after recentering.
    """
    med_900  = _profile_median(w_900, y_grid)
    med_1200 = _profile_median(w_1200, y_grid)

    w_900_centered  = np.interp(y_grid, y_grid + (med_900  - med_1200), w_900,
                                left=0.0, right=1.0)

    return float(np.max(np.abs(w_900_centered - w_1200)))


def wave_to_capital_distribution(
    w_final: np.ndarray,
    y_grid: np.ndarray,
    n_firms: int,
) -> dict:
    """Convert the wave CDF profile to a synthetic capital distribution.

    Extracts quantiles at k/n_firms for k = 1, …, n_firms from the
    recentered wave profile, exponentiates to obtain market caps, and
    computes market weights.

    Parameters
    ----------
    w_final : np.ndarray
        Final CDF profile on *y_grid*.
    y_grid : np.ndarray
        Spatial (log-cap) grid.
    n_firms : int
        Number of firms to synthesise.

    Returns
    -------
    dict
        Keys: ranks (descending), log_caps, market_weights.
    """
    quantile_levels = np.arange(1, n_firms + 1) / n_firms

    # Inverse CDF: for each q ∈ [0,1], find y such that w_final(y) = q
    inv_cdf = interp1d(
        np.clip(w_final, 0.0, 1.0),
        y_grid,
        kind="linear",
        bounds_error=False,
        fill_value=(y_grid[0], y_grid[-1]),
    )
    log_caps = inv_cdf(quantile_levels)

    # Recenter at median
    log_caps -= np.median(log_caps)

    caps = np.exp(log_caps)
    market_weights = caps / caps.sum()

    # Rank 1 = smallest (ascending), so flip for descending display
    ranks_descending = n_firms - np.arange(n_firms)

    return {
        "ranks": ranks_descending,
        "log_caps": log_caps[::-1],
        "market_weights": market_weights[::-1],
    }


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------


def _profile_median(w: np.ndarray, y_grid: np.ndarray) -> float:
    """Return y value where CDF profile w first exceeds 0.5."""
    idx = np.searchsorted(w, 0.5)
    idx = np.clip(idx, 0, len(y_grid) - 1)
    return float(y_grid[idx])
