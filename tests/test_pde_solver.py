"""
test_pde_solver.py
------------------
Unit tests for src.pde_solver.

The PDE solver uses implicit Euler time-stepping and always stores
snapshots ``w_900`` and ``w_1200`` in its return dict (falling back to
the final profile for runs shorter than those horizons).
"""

import pytest
import numpy as np
from src.pde_solver import (
    build_pde_domain,
    solve_pde_constant_coeff,
    compute_profile_drift,
    wave_to_capital_distribution,
)


def test_pde_domain_contains_initial_support():
    """Extended domain must strictly contain the initial support and return 2000 points."""
    y_min, y_max, n_points = build_pde_domain(
        (-10, 10), n_months=120, sigma=0.135, mu_tilde=0.0049
    )
    assert y_min < -10
    assert y_max > 10
    assert n_points == 2000


def test_pde_constant_coeff_monotone():
    """PDE solution CDF must remain non-decreasing (up to floating-point tolerance)."""
    y_grid_init = np.linspace(-5, 5, 100)
    initial_cdf = np.clip((y_grid_init + 5) / 10, 0, 1)

    def tilde_f_zero(w):
        return np.zeros_like(w)

    result = solve_pde_constant_coeff(
        initial_cdf=initial_cdf,
        y_init=y_grid_init,
        sigma=0.135,
        mu_tilde=0.0049,
        tilde_f_func=tilde_f_zero,
        n_months=12,   # short run for test speed
        dt=0.2,
        n_points=200,
    )
    # w_1200 is always present; for n_months=12 < 1200 it holds the final state
    w_final = result['w_1200'] if 'w_1200' in result else result.get('w_final', result['w_900'])
    diffs = np.diff(w_final)
    assert (diffs >= -1e-6).all(), 'PDE solution must be monotone non-decreasing'


def test_pde_boundary_conditions():
    """Dirichlet boundary conditions w=0 (left) and w=1 (right) must be enforced."""
    y_grid_init = np.linspace(-5, 5, 100)
    initial_cdf = np.clip((y_grid_init + 5) / 10, 0, 1)

    def tilde_f_zero(w):
        return np.zeros_like(w)

    result = solve_pde_constant_coeff(
        initial_cdf=initial_cdf,
        y_init=y_grid_init,
        sigma=0.135,
        mu_tilde=0.0049,
        tilde_f_func=tilde_f_zero,
        n_months=6,
        dt=0.2,
        n_points=200,
    )
    # Both w_900 and w_1200 are always in the result dict
    for key in ['w_900', 'w_1200']:
        if key in result:
            w = result[key]
            assert abs(w[0]) < 1e-6, 'Left boundary must be 0'
            assert abs(w[-1] - 1.0) < 1e-6, 'Right boundary must be 1'


def test_profile_drift_no_turnover():
    """compute_profile_drift must return a non-negative float."""
    y_grid = np.linspace(-5, 5, 200)
    w_900 = np.cumsum(np.ones(200)) / 200   # near-uniform CDF
    w_1200 = w_900 + 0.05                   # shifted version
    w_1200 = np.clip(w_1200, 0, 1)
    drift = compute_profile_drift(w_900, w_1200, y_grid)
    assert drift >= 0


def test_wave_to_capital_distribution():
    """wave_to_capital_distribution market weights must sum to 1 with correct length."""
    y_grid = np.linspace(-10, 10, 500)
    w_final = np.clip(0.5 + 0.4 * np.tanh(y_grid), 0, 1)
    result = wave_to_capital_distribution(w_final, y_grid, n_firms=100)
    assert len(result['market_weights']) == 100
    assert abs(sum(result['market_weights']) - 1.0) < 1e-6, 'Weights must sum to 1'
