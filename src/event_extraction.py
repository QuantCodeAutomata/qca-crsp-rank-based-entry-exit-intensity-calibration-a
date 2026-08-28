"""
event_extraction.py
-------------------
Identify firm entrance and exit events from a CRSP-like monthly panel,
compute aggregate event rates, and classify exit types from CRSP delisting
codes.
"""

from __future__ import annotations

import logging
from typing import Optional

import pandas as pd

logger = logging.getLogger(__name__)

# CRSP delisting code ranges
_MERGER_LO, _MERGER_HI = 200, 299
_REORG_LO, _REORG_HI = 300, 399          # excluded
_LIQUIDATION_LO, _LIQUIDATION_HI = 400, 499
_DROPPED_LO, _DROPPED_HI = 500, 599


def _exit_type_from_code(code: int) -> Optional[str]:
    """Map a CRSP delisting code to an exit type string, or None to exclude."""
    if _MERGER_LO <= code <= _MERGER_HI:
        return "merger"
    if _REORG_LO <= code <= _REORG_HI:
        return None          # reorganizations excluded
    if _LIQUIDATION_LO <= code <= _LIQUIDATION_HI:
        return "liquidation"
    if _DROPPED_LO <= code <= _DROPPED_HI:
        return "dropped"
    return None


def extract_entrances(
    panel: pd.DataFrame,
    exclude_months: list[str] | None = None,
) -> pd.DataFrame:
    """Identify firm entrance events (first appearance in the panel).

    Parameters
    ----------
    panel : pd.DataFrame
        Must contain columns: permco, date, rank_q.
    exclude_months : list of str, optional
        Month strings such as ``['1962-07', '1972-12']`` to exclude (e.g.
        exchange listing changes).  The first and last sample months are
        always excluded to avoid left/right censoring artifacts.

    Returns
    -------
    pd.DataFrame
        Columns: permco, date, rank_q, is_spinoff (bool, always False —
        set externally if spinoff information is available).
    """
    exclude_set = _build_exclude_set(panel, exclude_months)

    first_idx = panel.groupby("permco")["date"].idxmin()
    ent = panel.loc[first_idx, ["permco", "date", "rank_q"]].copy()
    ent["is_spinoff"] = False
    ent = ent[~ent["date"].isin(exclude_set)].reset_index(drop=True)
    return ent


def extract_exits(
    panel: pd.DataFrame,
    delist_df: pd.DataFrame | None = None,
    exclude_months: list[str] | None = None,
) -> pd.DataFrame:
    """Identify firm exit events.

    When *delist_df* is provided, exit types are assigned from CRSP
    delisting codes (300-399 reorganizations are excluded).  Otherwise the
    function uses the last observed month of each permco together with any
    ``delisting_code`` column present in *panel*.

    Parameters
    ----------
    panel : pd.DataFrame
        Must contain columns: permco, date, rank_q.
    delist_df : pd.DataFrame or None
        CRSP delisting file with columns: permco (or permno), date (or
        dlstdt), dlstcd.  When None, falls back to last-appearance heuristic.
    exclude_months : list of str, optional
        Months to exclude (first and last sample months always excluded).

    Returns
    -------
    pd.DataFrame
        Columns: permco, date, rank_q, exit_type (str: 'merger',
        'liquidation', 'dropped').
    """
    exclude_set = _build_exclude_set(panel, exclude_months)

    if delist_df is not None:
        exits = _extract_exits_from_delist(panel, delist_df)
    else:
        exits = _extract_exits_synthetic(panel)

    exits = exits[~exits["date"].isin(exclude_set)].reset_index(drop=True)
    return exits


def compute_event_rates(
    entrances: pd.DataFrame,
    exits: pd.DataFrame,
    panel: pd.DataFrame,
) -> dict:
    """Compute aggregate birth and death rates.

    Rates are expressed as events per firm-month exposure.

    Parameters
    ----------
    entrances : pd.DataFrame
        Output of :func:`extract_entrances`.
    exits : pd.DataFrame
        Output of :func:`extract_exits`.
    panel : pd.DataFrame
        Full permco-month panel (used to compute total exposure).

    Returns
    -------
    dict
        Keys: r_b, r_d, total_entrances, total_exits,
        total_firm_months, r_b_annual, r_d_annual.
    """
    total_firm_months = len(panel)
    total_entrances = len(entrances)
    total_exits = len(exits)

    r_b = total_entrances / total_firm_months if total_firm_months > 0 else 0.0
    r_d = total_exits / total_firm_months if total_firm_months > 0 else 0.0

    return {
        "r_b": r_b,
        "r_d": r_d,
        "total_entrances": total_entrances,
        "total_exits": total_exits,
        "total_firm_months": total_firm_months,
        "r_b_annual": r_b * 12.0,
        "r_d_annual": r_d * 12.0,
    }


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------


def _build_exclude_set(
    panel: pd.DataFrame,
    exclude_months: list[str] | None,
) -> set:
    """Build a set of datetime values to exclude."""
    dates = panel["date"].sort_values().unique()
    excluded = {dates[0], dates[-1]}

    if exclude_months:
        for m in exclude_months:
            excluded.add(pd.to_datetime(m))

    return excluded


def _extract_exits_synthetic(panel: pd.DataFrame) -> pd.DataFrame:
    """Fall-back: use last appearance of each permco as exit event."""
    last_idx = panel.groupby("permco")["date"].idxmax()
    ext = panel.loc[last_idx, ["permco", "date", "rank_q"]].copy()

    if "delisting_code" in panel.columns:
        codes = panel.loc[last_idx, "delisting_code"].values
        exit_types = []
        for c in codes:
            et = _exit_type_from_code(int(c)) if not pd.isna(c) else "dropped"
            exit_types.append(et if et is not None else "dropped")
        ext["exit_type"] = exit_types
    else:
        ext["exit_type"] = "dropped"

    ext = ext[ext["exit_type"].notna()].copy()
    return ext.reset_index(drop=True)


def _extract_exits_from_delist(
    panel: pd.DataFrame,
    delist_df: pd.DataFrame,
) -> pd.DataFrame:
    """Extract exits using the CRSP delisting file."""
    delist = delist_df.copy()

    # Normalise column names
    if "dlstdt" in delist.columns and "date" not in delist.columns:
        delist = delist.rename(columns={"dlstdt": "date"})
    if "dlstcd" in delist.columns and "delisting_code" not in delist.columns:
        delist = delist.rename(columns={"dlstcd": "delisting_code"})

    delist["date"] = pd.to_datetime(delist["date"])
    delist["exit_type"] = delist["delisting_code"].apply(
        lambda c: _exit_type_from_code(int(c)) if pd.notna(c) else None
    )
    delist = delist[delist["exit_type"].notna()].copy()

    # Identify the permco if delist has permno
    if "permno" in delist.columns and "permco" not in delist.columns:
        permno_to_permco = (
            panel[["permco", "permno"]].drop_duplicates("permno")
            if "permno" in panel.columns
            else None
        )
        if permno_to_permco is not None:
            delist = delist.merge(permno_to_permco, on="permno", how="left")

    # Get rank_q at the exit month from the panel
    panel_date_permco = panel.set_index(["permco", "date"])
    records = []
    for _, row in delist.iterrows():
        permco = row.get("permco")
        date = row["date"]
        if pd.isna(permco):
            continue
        permco = int(permco)
        # align date to month-end
        date_ts = pd.Timestamp(date) + pd.offsets.MonthEnd(0)
        try:
            rank_q = panel_date_permco.loc[(permco, date_ts), "rank_q"]
        except KeyError:
            # Try without MonthEnd offset
            try:
                rank_q = panel_date_permco.loc[(permco, date), "rank_q"]
            except KeyError:
                rank_q = float("nan")
        records.append(
            {
                "permco": permco,
                "date": date,
                "rank_q": rank_q,
                "exit_type": row["exit_type"],
            }
        )

    if not records:
        return pd.DataFrame(columns=["permco", "date", "rank_q", "exit_type"])

    return pd.DataFrame.from_records(records).reset_index(drop=True)
