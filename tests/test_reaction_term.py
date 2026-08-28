"""
test_reaction_term.py
---------------------
Unit tests for src.reaction_term.

Note on endpoint tolerances: q_grid spans [0.005, 0.995], not [0, 1].
The exact mathematical boundary conditions f̃(0) = f̃(1) = 0 are only
approached asymptotically; we use a tolerance of 1e-4 accordingly.

Note on bistable sign convention: A > 0 is required so that
tilde_f'(0) = A * (-q*) < 0 and tilde_f'(1) = A * (-(1-q*)) < 0,
satisfying the stability conditions at both fixed points.
"""

import pytest
import numpy as np
from src.reaction_term import (
    compute_f,
    compute_tilde_f,
    find_interior_zeros,
    compute_endpoint_slopes,
    verify_bistability,
)


@pytest.fixture
def synthetic_bistable_intensities():
    """Intensity functions that produce a non-trivial reaction term."""
    q = np.linspace(0.005, 0.995, 1000)
    # lambda_b peaks in lower-middle ranks, lambda_d concentrated at bottom
    lambda_b = 0.008 * np.exp(-((q - 0.35)**2) / (2 * 0.15**2))
    lambda_d = 0.010 * np.exp(-((q - 0.05)**2) / (2 * 0.08**2))
    return q, lambda_b, lambda_d


def test_f_starts_at_zero(synthetic_bistable_intensities):
    """f(q_grid[0]) must be identically 0 by cumulative-integral initialisation."""
    q, lambda_b, lambda_d = synthetic_bistable_intensities
    f = compute_f(q, lambda_b, lambda_d)
    assert abs(f[0]) < 1e-10, 'f(0) must be 0'


def test_tilde_f_endpoints_zero(synthetic_bistable_intensities):
    """tilde_f at the grid endpoints must be close to 0.

    The exact boundary conditions tilde_f(0) = tilde_f(1) = 0 hold at
    q = 0 and q = 1; on the discrete grid ending at 0.005 and 0.995 a
    residual of order f[-1] * 0.005 ≈ 1e-5 is expected.
    """
    q, lambda_b, lambda_d = synthetic_bistable_intensities
    f = compute_f(q, lambda_b, lambda_d)
    tilde_f = compute_tilde_f(q, f)
    assert abs(tilde_f[0]) < 1e-4, 'tilde_f(0) must be approximately 0'
    assert abs(tilde_f[-1]) < 1e-4, 'tilde_f(1) must be approximately 0'


def test_endpoint_slopes_negative_for_bistable():
    """Both endpoint slopes must be negative for a properly bistable tilde_f.

    With tilde_f = A * q * (1-q) * (q - q*) and A > 0:
      tilde_f'(0) = A * (-q*) < 0  and  tilde_f'(1) = A * (-(1-q*)) < 0.
    """
    q = np.linspace(0.005, 0.995, 1000)
    q_star = 0.63
    A = 0.01    # must be positive for bistable (negative slopes at endpoints)
    tilde_f = A * q * (1 - q) * (q - q_star)
    slopes = compute_endpoint_slopes(q, tilde_f)
    assert slopes['slope_bottom'] < 0, 'Bottom slope must be negative for bistable system'
    assert slopes['slope_top'] < 0, 'Top slope must be negative for bistable system'


def test_halflife_positive():
    """Half-lives derived from negative endpoint slopes must be positive."""
    q = np.linspace(0.005, 0.995, 1000)
    q_star = 0.63
    A = 0.01    # positive A for bistable (see test_endpoint_slopes_negative_for_bistable)
    tilde_f = A * q * (1 - q) * (q - q_star)
    slopes = compute_endpoint_slopes(q, tilde_f)
    assert slopes['halflife_bottom_months'] > 0
    assert slopes['halflife_top_months'] > 0


def test_find_interior_zeros():
    """find_interior_zeros must return a list (possibly empty)."""
    q = np.linspace(0.005, 0.995, 1000)
    # sin(pi*q) is strictly positive for q in (0,1), so no interior zeros
    tilde_f = np.sin(np.pi * q)
    zeros = find_interior_zeros(q, tilde_f)
    # Should find no interior zeros for this case (it's all positive)
    # But test that function returns a list
    assert isinstance(zeros, list)


def test_verify_bistability_known_bistable():
    """verify_bistability must detect all bistability conditions for a canonical example."""
    q = np.linspace(0.005, 0.995, 1000)
    q_star = 0.63
    A = 0.01    # positive A: tilde_f < 0 below q_star, > 0 above
    tilde_f = A * q * (1 - q) * (q - q_star)
    checks = verify_bistability(q, tilde_f, q_star)
    assert checks['boundary_zero_bottom'], 'tilde_f(0) should be ~0'
    assert checks['boundary_zero_top'], 'tilde_f(1) should be ~0'
    assert checks['has_interior_zero'], 'Should have an interior zero'
    assert checks['negative_slope_bottom'], 'Bottom slope should be negative'
    assert checks['negative_slope_top'], 'Top slope should be negative'
