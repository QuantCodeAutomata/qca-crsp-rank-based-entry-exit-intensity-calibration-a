"""
test_data_loader.py
-------------------
Unit tests for src.data_loader and src.synthetic_data.
"""

import pytest
import numpy as np
import pandas as pd
from src.data_loader import load_crsp_panel, compute_monthly_ranks, get_universe_stats
from src.synthetic_data import generate_synthetic_crsp_panel


def test_synthetic_panel_columns():
    """Loaded synthetic panel must have all required columns."""
    panel = load_crsp_panel(use_synthetic=True)
    required_cols = ['permco', 'date', 'mktcap', 'log_mktcap']
    for col in required_cols:
        assert col in panel.columns, f'Missing column: {col}'


def test_synthetic_panel_positive_mktcap():
    """All market cap values must be strictly positive."""
    panel = load_crsp_panel(use_synthetic=True)
    assert (panel['mktcap'] > 0).all(), 'All mktcap must be positive'


def test_monthly_ranks_range():
    """Rank quantiles must lie in (0, 1]."""
    panel = load_crsp_panel(use_synthetic=True)
    panel = compute_monthly_ranks(panel)
    assert 'rank_q' in panel.columns
    assert (panel['rank_q'] > 0).all()
    assert (panel['rank_q'] <= 1.0).all()


def test_monthly_ranks_max_is_one():
    """The largest firm each month must have rank_q exactly 1.0."""
    panel = load_crsp_panel(use_synthetic=True)
    panel = compute_monthly_ranks(panel)
    max_rank_per_month = panel.groupby('date')['rank_q'].max()
    assert (max_rank_per_month == 1.0).all(), 'Max rank per month must be 1.0'


def test_universe_stats_columns():
    """get_universe_stats must return a DataFrame with required columns."""
    panel = load_crsp_panel(use_synthetic=True)
    stats = get_universe_stats(panel)
    for col in ['date', 'n_firms', 'total_mktcap', 'median_mktcap', 'mean_mktcap']:
        assert col in stats.columns


def test_generate_synthetic_panel_shape():
    """Synthetic panel generator must return a non-empty DataFrame with correct columns."""
    panel = generate_synthetic_crsp_panel(n_firms=100, n_months=24, seed=0)
    assert len(panel) > 0
    assert 'permco' in panel.columns
    assert 'mktcap' in panel.columns
