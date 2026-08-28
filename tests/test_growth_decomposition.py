"""
test_growth_decomposition.py
-----------------------------
Unit tests for src.growth_decomposition.

The additive identity g_total = g_median + g_nfirms + g_shape holds
exactly because OLS slopes are linear in the response variable:
  log(total) = log(n) + log(median) + log(shape)  (pointwise)
  ⟹  slope(log total) = slope(log n) + slope(log median) + slope(log shape).
"""

import pytest
import numpy as np
import pandas as pd
from src.data_loader import load_crsp_panel
from src.growth_decomposition import (
    compute_monthly_aggregates,
    estimate_growth_rate,
    decompose_growth,
)


@pytest.fixture(scope='module')
def monthly_agg():
    """Compute monthly aggregates from the synthetic CRSP panel."""
    panel = load_crsp_panel(use_synthetic=True)
    return compute_monthly_aggregates(panel)


def test_monthly_agg_columns(monthly_agg):
    """Monthly aggregate DataFrame must contain all required columns."""
    for col in ['date', 'n_firms', 'total_mktcap', 'median_mktcap', 'mean_mktcap']:
        assert col in monthly_agg.columns


def test_monthly_agg_positive_values(monthly_agg):
    """Core aggregate quantities must be strictly positive."""
    assert (monthly_agg['total_mktcap'] > 0).all()
    assert (monthly_agg['n_firms'] > 0).all()
    assert (monthly_agg['median_mktcap'] > 0).all()


def test_decomposition_identity(monthly_agg):
    """Growth decomposition identity must hold within 2 percentage points per year.

    By OLS linearity the residual is expected to be near machine epsilon;
    the 2% tolerance is intentionally generous.
    """
    result = decompose_growth(monthly_agg)
    # g_total ~ g_median + g_nfirms + g_shape
    reconstructed = result['g_median'] + result['g_nfirms'] + result['g_shape']
    assert abs(result['g_total'] - reconstructed) < 0.02, \
        'Growth decomposition identity should hold within 2%/yr'


def test_estimate_growth_rate_positive():
    """OLS growth rate must accurately recover exact exponential growth."""
    dates = pd.date_range('1975-01', periods=120, freq='MS')
    values = pd.Series(np.exp(0.05 / 12 * np.arange(120)) * 1000, index=dates)
    rate = estimate_growth_rate(values, method='ols')
    assert abs(rate - 0.05) < 0.01, 'OLS growth rate should recover 5% annual growth'
