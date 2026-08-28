"""
test_intensity_estimation.py
-----------------------------
Unit tests for src.intensity_estimation.
"""

import pytest
import numpy as np
import pandas as pd
from src.data_loader import load_crsp_panel, compute_monthly_ranks
from src.event_extraction import extract_entrances, extract_exits, compute_event_rates
from src.intensity_estimation import (
    bin_events_by_rank,
    fit_poisson_spline,
    scale_intensity_to_rate,
    estimate_intensities,
)


@pytest.fixture(scope='module')
def calibration_data():
    """Load panel and extract events for intensity calibration tests."""
    panel = load_crsp_panel(use_synthetic=True)
    panel = compute_monthly_ranks(panel)
    entrances = extract_entrances(panel)
    exits = extract_exits(panel)
    return panel, entrances, exits


def test_bin_events_correct_count(calibration_data):
    """bin_events_by_rank must return exactly n_bins rows summing to event count."""
    _, entrances, _ = calibration_data
    binned = bin_events_by_rank(entrances, n_bins=100)
    assert len(binned) == 100
    assert binned['count'].sum() == len(entrances)


def test_bin_midpoints_in_range(calibration_data):
    """Bin midpoints must lie in (0, 1]."""
    _, entrances, _ = calibration_data
    binned = bin_events_by_rank(entrances, n_bins=100)
    assert (binned['bin_midpoint'] > 0).all()
    assert (binned['bin_midpoint'] <= 1.0).all()


def test_intensity_integrates_to_rate(calibration_data):
    """Integral of lambda_b over q_grid must equal r_b within 5%."""
    panel, entrances, exits = calibration_data
    result = estimate_intensities(entrances, exits, panel, n_bins=50)
    # Check that integral of lambda_b over [0,1] ~ r_b
    q_grid = result['q_grid']
    lambda_b = result['lambda_b']
    integral_b = np.trapz(lambda_b, q_grid)
    assert abs(integral_b - result['r_b']) / result['r_b'] < 0.05, \
        'Integral of lambda_b must equal r_b'


def test_intensities_nonnegative(calibration_data):
    """Estimated intensities must be non-negative everywhere."""
    panel, entrances, exits = calibration_data
    result = estimate_intensities(entrances, exits, panel, n_bins=50)
    assert (result['lambda_b'] >= 0).all()
    assert (result['lambda_d'] >= 0).all()


def test_scale_intensity_to_rate():
    """scale_intensity_to_rate must produce an intensity integrating to target_rate."""
    q_grid = np.linspace(0.005, 0.995, 100)
    shape = np.ones(100)  # constant shape
    target_rate = 0.005
    lambda_e = scale_intensity_to_rate(shape, q_grid, target_rate)
    integral = np.trapz(lambda_e, q_grid)
    assert abs(integral - target_rate) < 1e-6
