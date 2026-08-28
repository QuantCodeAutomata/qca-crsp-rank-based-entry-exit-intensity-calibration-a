"""
test_event_extraction.py
------------------------
Unit tests for src.event_extraction.
"""

import pytest
import numpy as np
import pandas as pd
from src.data_loader import load_crsp_panel, compute_monthly_ranks
from src.event_extraction import extract_entrances, extract_exits, compute_event_rates


@pytest.fixture
def panel_with_ranks():
    """Load the synthetic panel and attach rank quantiles."""
    panel = load_crsp_panel(use_synthetic=True)
    return compute_monthly_ranks(panel)


def test_entrances_have_valid_ranks(panel_with_ranks):
    """Entrance rank quantiles must lie in (0, 1]."""
    entrances = extract_entrances(panel_with_ranks)
    assert 'rank_q' in entrances.columns
    assert (entrances['rank_q'] > 0).all()
    assert (entrances['rank_q'] <= 1.0).all()


def test_exits_have_valid_ranks(panel_with_ranks):
    """Exit rank quantiles must lie in (0, 1]."""
    exits = extract_exits(panel_with_ranks)
    assert 'rank_q' in exits.columns
    assert (exits['rank_q'] > 0).all()
    assert (exits['rank_q'] <= 1.0).all()


def test_event_rates_positive(panel_with_ranks):
    """Both birth and death rates must be strictly positive."""
    entrances = extract_entrances(panel_with_ranks)
    exits = extract_exits(panel_with_ranks)
    rates = compute_event_rates(entrances, exits, panel_with_ranks)
    assert rates['r_b'] > 0
    assert rates['r_d'] > 0


def test_event_rates_reasonable(panel_with_ranks):
    """Monthly birth and death rates must be in the range [0.1%, 5%]."""
    entrances = extract_entrances(panel_with_ranks)
    exits = extract_exits(panel_with_ranks)
    rates = compute_event_rates(entrances, exits, panel_with_ranks)
    # Rates should be in reasonable range (0.1% to 5% per month)
    assert 0.001 <= rates['r_b'] <= 0.05
    assert 0.001 <= rates['r_d'] <= 0.05


def test_no_duplicate_entrances(panel_with_ranks):
    """Each permco should appear at most once as an entrant."""
    entrances = extract_entrances(panel_with_ranks)
    assert not entrances['permco'].duplicated().any(), \
        'Each permco should have only one entrance'
