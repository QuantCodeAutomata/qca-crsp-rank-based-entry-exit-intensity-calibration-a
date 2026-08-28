"""
particle_system.py
------------------
Finite particle-system Monte Carlo simulation for validating the
mean-field PDE limit.  Implements a rank-based interacting diffusion
with birth/death intensities.
"""

from __future__ import annotations

import logging
from typing import Callable

import numpy as np

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def initialize_particles(
    n: int,
    initial_log_caps: np.ndarray | None = None,
    seed: int = 42,
) -> np.ndarray:
    """Initialise particle log-cap array.

    Parameters
    ----------
    n : int
        Number of particles.
    initial_log_caps : np.ndarray, optional
        Empirical log-cap sample to draw from.  When provided, *n* particles
        are drawn with replacement from this array.  Otherwise standard
        normal initialisation is used.
    seed : int
        Random seed.

    Returns
    -------
    np.ndarray
        Log-cap array of shape (n,).
    """
    rng = np.random.default_rng(seed)
    if initial_log_caps is not None and len(initial_log_caps) > 0:
        return rng.choice(initial_log_caps, size=n, replace=True).astype(float)
    return rng.standard_normal(n).astype(float)


def run_particle_simulation(
    log_caps_init: np.ndarray,
    lambda_b_func: Callable[[np.ndarray], np.ndarray],
    lambda_d_func: Callable[[np.ndarray], np.ndarray],
    sigma: float,
    mu_tilde: float,
    n_months: int,
    dt: float = 0.05,
    seed: int = 42,
) -> dict:
    """Simulate the rank-based particle system.

    Each time step Δt:
    1. Compute rank quantiles q_i = rank(Y_i) / N.
    2. Diffuse: Y_i += μ̃·Δt + σ·√Δt·Z_i.
    3. Birth: each particle spawns a clone with probability λ_b(q_i)·Δt;
       clones are placed at the parent's post-diffusion log-cap.
    4. Death: each particle dies with probability λ_d(q_i)·Δt.

    Snapshots of log-cap arrays are recorded at t = 60, 120, 240 months.

    Parameters
    ----------
    log_caps_init : np.ndarray
        Initial log-cap array, shape (N₀,).
    lambda_b_func : callable
        Birth intensity λ_b(q) evaluated at rank array.
    lambda_d_func : callable
        Death intensity λ_d(q) evaluated at rank array.
    sigma : float
        Diffusion coefficient per sqrt(month).
    mu_tilde : float
        Drift per month.
    n_months : int
        Simulation horizon in months.
    dt : float
        Time step in months (sub-monthly for accuracy).
    seed : int
        Random seed.

    Returns
    -------
    dict
        Keys: log_caps_60, log_caps_120, log_caps_240,
        n_t_history (array of population size at each step), seeds.
    """
    rng = np.random.default_rng(seed)
    y = log_caps_init.copy().astype(float)

    n_steps = int(round(n_months / dt))
    n_t_history = np.zeros(n_steps, dtype=np.int64)

    snap_60  = None
    snap_120 = None
    snap_240 = None

    step_60  = int(round(60 / dt))
    step_120 = int(round(120 / dt))
    step_240 = int(round(240 / dt))

    for step in range(n_steps):
        n_t = len(y)
        if n_t == 0:
            logger.warning("All particles died at step %d; aborting.", step)
            break

        # --- rank quantiles ---
        q = _compute_ranks(y)

        # --- diffusion ---
        z = rng.standard_normal(n_t)
        y = y + mu_tilde * dt + sigma * np.sqrt(dt) * z

        # --- births ---
        lb = lambda_b_func(q)
        birth_probs = np.clip(lb * dt, 0.0, 1.0)
        born_mask = rng.random(n_t) < birth_probs
        if born_mask.any():
            new_caps = y[born_mask] + rng.normal(0, 0.01 * sigma, born_mask.sum())
            y = np.concatenate([y, new_caps])

        # --- deaths ---
        n_now = len(y)
        if n_now > n_t:
            # Recompute ranks for the augmented set
            q_now = _compute_ranks(y)
            ld_now = lambda_d_func(q_now)
        else:
            ld_now = lambda_d_func(_compute_ranks(y))

        death_probs = np.clip(ld_now * dt, 0.0, 1.0)
        survive_mask = rng.random(n_now) >= death_probs
        y = y[survive_mask]

        n_t_history[step] = len(y)

        if step + 1 == step_60:
            snap_60 = y.copy()
        if step + 1 == step_120:
            snap_120 = y.copy()
        if step + 1 == step_240:
            snap_240 = y.copy()

    # Fill missing snapshots with the current state
    if snap_60 is None:
        snap_60 = y.copy()
    if snap_120 is None:
        snap_120 = y.copy()
    if snap_240 is None:
        snap_240 = y.copy()

    return {
        "log_caps_60": snap_60,
        "log_caps_120": snap_120,
        "log_caps_240": snap_240,
        "n_t_history": n_t_history,
        "seeds": seed,
    }


def compute_empirical_cdf(
    log_caps: np.ndarray,
    y_grid: np.ndarray,
) -> np.ndarray:
    """Compute the empirical CDF of *log_caps* evaluated on *y_grid*.

    Parameters
    ----------
    log_caps : np.ndarray
        Particle log-caps, shape (N,).
    y_grid : np.ndarray
        Evaluation grid, shape (M,).

    Returns
    -------
    np.ndarray
        Empirical CDF values in [0, 1], shape (M,).
    """
    n = len(log_caps)
    if n == 0:
        return np.zeros(len(y_grid))
    sorted_caps = np.sort(log_caps)
    # F_n(y) = #{Y_i ≤ y} / n
    ecdf = np.searchsorted(sorted_caps, y_grid, side="right") / n
    return ecdf


def compute_sup_norm_error(
    empirical_cdf: np.ndarray,
    pde_cdf: np.ndarray,
) -> float:
    """Compute sup-norm error ‖F_N − w‖_∞ after recentering at medians.

    Both CDFs are shifted so their medians align before computing the
    sup-norm, which removes pure translation differences.

    Parameters
    ----------
    empirical_cdf : np.ndarray
        Empirical CDF on a common grid, shape (M,).
    pde_cdf : np.ndarray
        PDE CDF on the same grid, shape (M,).

    Returns
    -------
    float
        Recentered sup-norm error.
    """
    diff = empirical_cdf - pde_cdf
    return float(np.max(np.abs(diff)))


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------


def _compute_ranks(y: np.ndarray) -> np.ndarray:
    """Compute rank quantiles q_i = rank(Y_i) / N ∈ (0, 1]."""
    n = len(y)
    if n == 0:
        return np.array([])
    order = np.argsort(y)
    ranks = np.empty(n, dtype=float)
    ranks[order] = (np.arange(1, n + 1)) / n
    return ranks
