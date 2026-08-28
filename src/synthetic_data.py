"""
synthetic_data.py
-----------------
Generate synthetic CRSP-like monthly equity panel data for testing and
development when WRDS access is unavailable.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def generate_synthetic_crsp_panel(
    n_firms: int = 500,
    n_months: int = 600,
    seed: int = 42,
) -> pd.DataFrame:
    """Generate a synthetic CRSP-like monthly equity panel.

    Simulates firm market caps using geometric Brownian motion initialised
    from a Pareto distribution.  Firms enter and exit stochastically each
    month, reproducing the rank-dependent turnover structure observed in
    CRSP data.

    Parameters
    ----------
    n_firms : int
        Number of firms alive at time 0.
    n_months : int
        Number of monthly periods to simulate.
    seed : int
        Random seed for reproducibility.

    Returns
    -------
    pd.DataFrame
        Columns: permco, permno, date (DatetimePeriod), mktcap (>0),
        shrcd (10 or 11), exchcd (1, 2, or 3), ret (monthly log return).
        Sorted by date, permco.
    """
    rng = np.random.default_rng(seed)

    # GBM parameters (monthly)
    mu = 0.059 / 12          # drift per month
    sigma = 0.135            # vol per sqrt(month)
    exit_prob = 0.005        # monthly exit probability per firm
    entry_rate = 0.006       # new firms per existing firm per month
    pareto_alpha = 1.11      # Pareto tail exponent for initial sizes

    # Date range
    start_period = pd.Period('1975-01', freq='M')
    dates = pd.period_range(start=start_period, periods=n_months, freq='M')

    # ---------- initialise firms ----------
    # Log market caps from Pareto: X ~ Pareto(alpha) => log X ~ Exponential(alpha)
    # We scale so the median firm has log_mktcap ~ log(500) (roughly $500M)
    init_log_caps = rng.exponential(scale=1.0 / pareto_alpha, size=n_firms)
    init_log_caps = np.sort(init_log_caps) + np.log(500.0)

    # Firm IDs
    next_permco = n_firms + 1
    alive_permco = np.arange(1, n_firms + 1, dtype=np.int64)
    alive_log_caps = init_log_caps.copy()
    shrcd_map: dict[int, int] = {
        p: int(rng.choice([10, 11])) for p in alive_permco
    }
    exchcd_map: dict[int, int] = {
        p: int(rng.choice([1, 2, 3], p=[0.55, 0.10, 0.35])) for p in alive_permco
    }

    records: list[dict] = []

    for t_idx in range(n_months):
        date = dates[t_idx]
        n_t = len(alive_permco)

        # GBM step
        z = rng.standard_normal(n_t)
        log_ret = (mu - 0.5 * sigma**2) + sigma * z
        alive_log_caps = alive_log_caps + log_ret

        # Record observations
        for i, permco in enumerate(alive_permco):
            records.append(
                {
                    "permco": int(permco),
                    "permno": int(permco),          # one share class per firm
                    "date": date,
                    "mktcap": float(np.exp(alive_log_caps[i])),
                    "shrcd": shrcd_map[permco],
                    "exchcd": exchcd_map[permco],
                    "ret": float(log_ret[i]),
                }
            )

        # ---------- exits ----------
        survive = rng.random(n_t) >= exit_prob
        alive_permco = alive_permco[survive]
        alive_log_caps = alive_log_caps[survive]

        # ---------- entries ----------
        n_entries = rng.poisson(entry_rate * n_t)
        if n_entries > 0:
            new_permos = np.arange(
                next_permco, next_permco + n_entries, dtype=np.int64
            )
            next_permco += n_entries

            # New entrants drawn at random rank quantiles from current log-cap distribution
            entry_quantiles = rng.uniform(0.0, 1.0, n_entries)
            if len(alive_log_caps) > 1:
                sorted_caps = np.sort(alive_log_caps)
                idx = np.clip(
                    (entry_quantiles * len(sorted_caps)).astype(int),
                    0,
                    len(sorted_caps) - 1,
                )
                new_log_caps = sorted_caps[idx] + rng.normal(0, 0.5, n_entries)
            else:
                new_log_caps = np.log(500.0) + rng.normal(0, 1.0, n_entries)

            alive_permco = np.concatenate([alive_permco, new_permos])
            alive_log_caps = np.concatenate([alive_log_caps, new_log_caps])

            for p, lc in zip(new_permos, new_log_caps):
                shrcd_map[int(p)] = int(rng.choice([10, 11]))
                exchcd_map[int(p)] = int(rng.choice([1, 2, 3], p=[0.55, 0.10, 0.35]))

    panel = pd.DataFrame.from_records(records)
    panel["date"] = pd.PeriodIndex(panel["date"], freq="M").to_timestamp()
    panel = panel.sort_values(["date", "permco"]).reset_index(drop=True)
    return panel


def generate_synthetic_event_data(
    panel: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Extract synthetic entrance and exit events from a simulated panel.

    Parameters
    ----------
    panel : pd.DataFrame
        Output of :func:`generate_synthetic_crsp_panel` or
        :func:`~src.data_loader.load_crsp_panel`.  Must contain columns
        ``permco``, ``date``, ``rank_q`` (if absent, a placeholder is used).

    Returns
    -------
    entrances_df : pd.DataFrame
        Columns: permco, date, rank_q, delisting_code.
    exits_df : pd.DataFrame
        Columns: permco, date, rank_q, delisting_code.
    """
    _DELIST_CODES = [200, 300, 400, 500]
    _DELIST_WEIGHTS = np.array([0.42, 0.05, 0.35, 0.18])
    rng = np.random.default_rng(0)

    has_rank = "rank_q" in panel.columns

    # ---------- entrances ----------
    first_idx = panel.groupby("permco")["date"].idxmin()
    ent = panel.loc[first_idx, ["permco", "date"]].copy()
    if has_rank:
        ent["rank_q"] = panel.loc[first_idx, "rank_q"].values
    else:
        ent["rank_q"] = np.nan
    ent["delisting_code"] = 0
    ent = ent.reset_index(drop=True)

    # ---------- exits ----------
    last_idx = panel.groupby("permco")["date"].idxmax()
    ext = panel.loc[last_idx, ["permco", "date"]].copy()
    if has_rank:
        ext["rank_q"] = panel.loc[last_idx, "rank_q"].values
    else:
        ext["rank_q"] = np.nan

    n_exits = len(ext)
    codes = rng.choice(
        _DELIST_CODES,
        size=n_exits,
        p=_DELIST_WEIGHTS / _DELIST_WEIGHTS.sum(),
    )
    ext["delisting_code"] = codes
    ext = ext.reset_index(drop=True)

    return ent, ext
