"""
growth_decomposition.py
-----------------------
Decompose total market capitalisation growth into structural components:
translation (median firm growth), firm-count growth, and shape deformation.

Identity (log scale):
    log M(t) = log ñ(t) + log X̃(t) + log S(t)

where:
    M(t)  = total market cap
    ñ(t)  = number of listed firms
    X̃(t)  = median firm market cap (translation)
    S(t)  = shape ratio = mean / median (shape deformation)
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def compute_monthly_aggregates(panel: pd.DataFrame) -> pd.DataFrame:
    """Compute per-month aggregate statistics of the equity universe.

    Parameters
    ----------
    panel : pd.DataFrame
        Must contain columns: date, permco, mktcap, log_mktcap.

    Returns
    -------
    pd.DataFrame
        One row per month with columns: date, n_firms, total_mktcap,
        median_mktcap, mean_mktcap, log_total_mktcap, log_median_mktcap,
        log_n_firms, log_shape_ratio.
    """
    agg = (
        panel.groupby("date")
        .agg(
            n_firms=("permco", "count"),
            total_mktcap=("mktcap", "sum"),
            median_mktcap=("mktcap", "median"),
            mean_mktcap=("mktcap", "mean"),
        )
        .reset_index()
    )

    agg["log_total_mktcap"]  = np.log(agg["total_mktcap"])
    agg["log_median_mktcap"] = np.log(agg["median_mktcap"])
    agg["log_n_firms"]        = np.log(agg["n_firms"])
    agg["shape_ratio"]        = agg["mean_mktcap"] / agg["median_mktcap"]
    agg["log_shape_ratio"]    = np.log(agg["shape_ratio"])

    return agg.sort_values("date").reset_index(drop=True)


def estimate_growth_rate(
    series: pd.Series,
    method: str = "ols",
) -> float:
    """Estimate the annualised growth rate of a monthly time series.

    Fits a linear trend to log(series) vs. time index and multiplies
    the slope by 12 to annualise.

    Parameters
    ----------
    series : pd.Series
        Monthly values (positive); index is ignored.
    method : str
        Only ``'ols'`` is currently supported.

    Returns
    -------
    float
        Annualised growth rate (e.g. 0.07 = 7% per year).
    """
    if method != "ols":
        raise ValueError(f"Unsupported method: {method!r}. Use 'ols'.")

    y = np.log(series.values.astype(float))
    x = np.arange(len(y), dtype=float)

    valid = np.isfinite(y)
    if valid.sum() < 2:
        return np.nan

    x_v, y_v = x[valid], y[valid]
    x_mean, y_mean = x_v.mean(), y_v.mean()
    slope = np.sum((x_v - x_mean) * (y_v - y_mean)) / np.sum((x_v - x_mean) ** 2)

    return float(slope * 12.0)   # monthly slope → annualised


def decompose_growth(
    monthly_agg: pd.DataFrame,
    start_date: str = "1925-12",
    end_date: str = "2024-12",
) -> dict:
    """Decompose total market cap growth into additive components.

    Components (annualised log-change rates):
    - g_total   : growth of total market capitalisation
    - g_median  : growth of median firm cap (translation / wave speed)
    - g_nfirms  : growth of the number of listed firms
    - g_shape   : growth of the mean/median ratio (shape deformation)

    Identity: g_total ≈ g_median + g_nfirms + g_shape

    Parameters
    ----------
    monthly_agg : pd.DataFrame
        Output of :func:`compute_monthly_aggregates`.
    start_date : str
        Start of estimation window (inclusive).
    end_date : str
        End of estimation window (inclusive).

    Returns
    -------
    dict
        Keys: g_total, g_median, g_nfirms, g_shape, residual.
    """
    t0 = pd.to_datetime(start_date)
    t1 = pd.to_datetime(end_date) + pd.offsets.MonthEnd(0)
    sub = monthly_agg[
        (monthly_agg["date"] >= t0) & (monthly_agg["date"] <= t1)
    ].copy()

    if len(sub) < 2:
        logger.warning("Fewer than 2 months in window [%s, %s].", start_date, end_date)
        return {k: np.nan for k in ["g_total", "g_median", "g_nfirms", "g_shape", "residual"]}

    g_total  = estimate_growth_rate(sub["total_mktcap"])
    g_median = estimate_growth_rate(sub["median_mktcap"])
    g_nfirms = estimate_growth_rate(sub["n_firms"].astype(float))
    g_shape  = estimate_growth_rate(sub["shape_ratio"])

    residual = g_total - (g_median + g_nfirms + g_shape)

    return {
        "g_total":  g_total,
        "g_median": g_median,
        "g_nfirms": g_nfirms,
        "g_shape":  g_shape,
        "residual": residual,
    }


def decade_decomposition(monthly_agg: pd.DataFrame) -> pd.DataFrame:
    """Run growth decomposition for each decade.

    Decades covered: 1930s through 2020s (2020–2024).

    Parameters
    ----------
    monthly_agg : pd.DataFrame
        Output of :func:`compute_monthly_aggregates`.

    Returns
    -------
    pd.DataFrame
        One row per decade with columns: decade, g_total, g_median,
        g_nfirms, g_shape, residual.
    """
    decades = [
        ("1930s", "1930-01", "1939-12"),
        ("1940s", "1940-01", "1949-12"),
        ("1950s", "1950-01", "1959-12"),
        ("1960s", "1960-01", "1969-12"),
        ("1970s", "1970-01", "1979-12"),
        ("1980s", "1980-01", "1989-12"),
        ("1990s", "1990-01", "1999-12"),
        ("2000s", "2000-01", "2009-12"),
        ("2010s", "2010-01", "2019-12"),
        ("2020s", "2020-01", "2024-12"),
    ]

    rows = []
    for label, start, end in decades:
        result = decompose_growth(monthly_agg, start_date=start, end_date=end)
        row = {"decade": label}
        row.update(result)
        rows.append(row)

    return pd.DataFrame(rows)
