"""
test_particle_system.py
-----------------------
Unit tests for src.particle_system.
"""

import pytest
import numpy as np
from src.particle_system import (
    initialize_particles,
    run_particle_simulation,
    compute_empirical_cdf,
    compute_sup_norm_error,
)


def constant_lambda(rate):
    """Helper: return a constant intensity function at the given rate."""
    return lambda q: np.ones_like(q) * rate


def test_initialize_particles_shape():
    """initialize_particles must return an array of exactly n values."""
    log_caps = initialize_particles(100, seed=42)
    assert len(log_caps) == 100


def test_empirical_cdf_monotone():
    """Empirical CDF must be non-decreasing everywhere."""
    log_caps = np.random.default_rng(42).standard_normal(200)
    y_grid = np.linspace(-4, 4, 100)
    cdf = compute_empirical_cdf(log_caps, y_grid)
    assert (np.diff(cdf) >= 0).all(), 'Empirical CDF must be non-decreasing'


def test_empirical_cdf_bounds():
    """Empirical CDF must lie in [0, 1] everywhere."""
    log_caps = np.random.default_rng(42).standard_normal(200)
    y_grid = np.linspace(-4, 4, 100)
    cdf = compute_empirical_cdf(log_caps, y_grid)
    assert (cdf >= 0).all()
    assert (cdf <= 1).all()


def test_particle_simulation_runs():
    """run_particle_simulation must complete and return n_t_history."""
    log_caps_init = initialize_particles(50, seed=42)
    lambda_b = lambda q: np.ones_like(q) * 0.003
    lambda_d = lambda q: np.ones_like(q) * 0.003
    result = run_particle_simulation(
        log_caps_init=log_caps_init,
        lambda_b_func=lambda_b,
        lambda_d_func=lambda_d,
        sigma=0.135,
        mu_tilde=0.0049,
        n_months=12,  # short run for test speed
        dt=0.1,
        seed=42,
    )
    assert 'n_t_history' in result
    assert len(result['n_t_history']) > 0


def test_sup_norm_error_identical():
    """Sup-norm error between a CDF and itself must be zero."""
    y_grid = np.linspace(-5, 5, 100)
    cdf = np.linspace(0, 1, 100)
    error = compute_sup_norm_error(cdf, cdf)
    assert error < 1e-10, 'Identical CDFs should have zero error'


def test_sup_norm_error_positive():
    """Sup-norm error between distinct CDFs must be strictly positive."""
    y_grid = np.linspace(-5, 5, 100)
    cdf1 = np.linspace(0, 1, 100)
    cdf2 = np.linspace(0, 1, 100) + 0.05
    cdf2 = np.clip(cdf2, 0, 1)
    error = compute_sup_norm_error(cdf1, cdf2)
    assert error > 0
