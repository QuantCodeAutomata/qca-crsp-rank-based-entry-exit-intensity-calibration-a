"""
data_loader.py
--------------
Load CRSP monthly equity panel data, applying standard filters and
computing derived fields.  Falls back to synthetic data when WRDS is
unavailable.
"""

from __future__ import annotations

import logging
import os

import numpy as np
import pandas as pd

from src.synthetic_data import generate_synthetic_crsp_panel

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def load_crsp_panel(
    use_synthetic: bool = True,
    data_path: str | None = None,
    start_date: str = "1975-01",
    end_date: str = "2024-12",
) -> pd.DataFrame:
    """Load a CRSP-like monthly equity panel.

    Parameters
    ----------
    use_synthetic : bool
        When True (or when *data_path* is not found), generate a synthetic
        panel via :func:`~src.synthetic_data.generate_synthetic_crsp_panel`.
    data_path : str or None
        Path to a parquet / CSV file with the raw CRSP monthly stock file
        panel.  Ignored when *use_synthetic* is True.
    start_date : str
        First month to include, e.g. ``'1975-01'``.
    end_date : str
        Last month to include, e.g. ``'2024-12'``.

    Returns
    -------
    pd.DataFrame
        Columns: permco (int), date (datetime64[ns]), mktcap (float > 0),
        log_mktcap (float), shrcd (int), exchcd (int).
        Filtered to shrcd ∈ {10, 11} and exchcd ∈ {1, 2, 3}.
        Aggregated to permco-month by summing mktcap across share classes.
    """
    if use_synthetic or data_path is None or not os.path.exists(data_path):
        if not use_synthetic:
            logger.warning(
                "data_path %r not found — falling back to synthetic panel.", data_path
            )
        panel = _build_from_synthetic(start_date, end_date)
    else:
        panel = _build_from_file(data_path, start_date, end_date)

    panel = panel.sort_values(["date", "permco"]).reset_index(drop=True)
    return panel


def compute_monthly_ranks(panel: pd.DataFrame) -> pd.DataFrame:
    """Add a ``rank_q`` column (rank quantile in (0, 1]) to *panel*.

    For each month, rank_q = #{firms with mktcap ≤ own mktcap} / n_t,
    so the largest firm has rank_q = 1.0 and the smallest has
    rank_q ≈ 1/n_t.

    Parameters
    ----------
    panel : pd.DataFrame
        Panel with columns ``permco``, ``date``, ``mktcap``.

    Returns
    -------
    pd.DataFrame
        Original panel with a new ``rank_q`` column.
    """
    panel = panel.copy()

    def _rank_group(grp: pd.DataFrame) -> pd.Series:
        n = len(grp)
        return grp["mktcap"].rank(method="max", ascending=True) / n

    panel["rank_q"] = panel.groupby("date", group_keys=False).apply(_rank_group)
    return panel


def get_universe_stats(panel: pd.DataFrame) -> pd.DataFrame:
    """Compute per-month summary statistics for the equity universe.

    Parameters
    ----------
    panel : pd.DataFrame
        Panel with columns ``date``, ``mktcap``, ``log_mktcap``.

    Returns
    -------
    pd.DataFrame
        One row per month with columns: date, n_firms, total_mktcap,
        median_mktcap, mean_mktcap, std_log_mktcap.
    """
    stats = (
        panel.groupby("date")
        .agg(
            n_firms=("mktcap", "count"),
            total_mktcap=("mktcap", "sum"),
            median_mktcap=("mktcap", "median"),
            mean_mktcap=("mktcap", "mean"),
            std_log_mktcap=("log_mktcap", "std"),
        )
        .reset_index()
    )
    return stats


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------


def _apply_filters(panel: pd.DataFrame) -> pd.DataFrame:
    """Apply standard CRSP filters: ordinary shares on major exchanges."""
    panel = panel[panel["shrcd"].isin([10, 11])].copy()
    panel = panel[panel["exchcd"].isin([1, 2, 3])].copy()
    return panel


def _aggregate_to_permco(panel: pd.DataFrame) -> pd.DataFrame:
    """Sum mktcap across share classes (permno) within permco-month.

    Preserves ``ret`` (value-weighted across share classes) when present.
    """
    agg_spec = {
        "mktcap": ("mktcap", "sum"),
        "shrcd": ("shrcd", "first"),
        "exchcd": ("exchcd", "first"),
    }
    if "ret" in panel.columns:
        agg_spec["ret"] = ("ret", "last")   # last permno's return as proxy

    agg = panel.groupby(["permco", "date"], as_index=False).agg(**agg_spec)
    agg = agg[agg["mktcap"] > 0].copy()
    agg["log_mktcap"] = np.log(agg["mktcap"])
    return agg


def _date_filter(panel: pd.DataFrame, start_date: str, end_date: str) -> pd.DataFrame:
    """Restrict panel to the requested date range."""
    t_start = pd.to_datetime(start_date)
    t_end = pd.to_datetime(end_date) + pd.offsets.MonthEnd(0)
    mask = (panel["date"] >= t_start) & (panel["date"] <= t_end)
    return panel.loc[mask].copy()


def _build_from_synthetic(start_date: str, end_date: str) -> pd.DataFrame:
    """Build panel from the synthetic data generator."""
    logger.info("Generating synthetic CRSP panel.")
    raw = generate_synthetic_crsp_panel(n_firms=500, n_months=600, seed=42)
    raw["date"] = pd.to_datetime(raw["date"])
    raw = _apply_filters(raw)
    raw = _aggregate_to_permco(raw)
    return _date_filter(raw, start_date, end_date)


def _build_from_file(data_path: str, start_date: str, end_date: str) -> pd.DataFrame:
    """Build panel from a saved parquet or CSV file."""
    logger.info("Loading CRSP panel from %s.", data_path)
    if data_path.endswith(".parquet"):
        raw = pd.read_parquet(data_path)
    else:
        raw = pd.read_csv(data_path, parse_dates=["date"])

    raw["date"] = pd.to_datetime(raw["date"])

    # Compute mktcap if not present (raw MSF format)
    if "mktcap" not in raw.columns:
        if "prc" in raw.columns and "shrout" in raw.columns:
            raw["mktcap"] = raw["prc"].abs() * raw["shrout"]
        else:
            raise ValueError(
                "File must contain either 'mktcap' or both 'prc' and 'shrout'."
            )

    raw = _apply_filters(raw)
    raw = _aggregate_to_permco(raw)
    return _date_filter(raw, start_date, end_date)
