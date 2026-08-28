"""
exp_3_growth_decomposition.py
------------------------------
Experiment 3: Market growth decomposition and portfolio growth.

Decomposes total market cap growth into translation, firm-count, and
shape components.  Computes diversity-weighted portfolio growth G^p
and open-market boundary diagnostics.
"""

from __future__ import annotations

import os
import warnings

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.integrate import trapezoid

from src import data_loader, event_extraction, intensity_estimation
from src import reaction_term, volatility, quantile_density
from src import growth_decomposition, portfolio_growth


def run_exp3(
    use_synthetic: bool = True,
    results_dir: str = 'results/',
) -> dict:
    """Run full growth decomposition and portfolio growth experiment.

    Parameters
    ----------
    use_synthetic : bool
        Use synthetic CRSP panel when True.
    results_dir : str
        Directory to write output files.

    Returns
    -------
    dict
        Collected metrics.
    """
    os.makedirs(results_dir, exist_ok=True)
    metrics: dict = {}

    # ------------------------------------------------------------------
    # Step 1: Full panel
    # ------------------------------------------------------------------
    print("\n=== Step 1: Load full-century panel ===")
    panel = data_loader.load_crsp_panel(use_synthetic=use_synthetic)
    panel = data_loader.compute_monthly_ranks(panel)
    monthly_agg = growth_decomposition.compute_monthly_aggregates(panel)
    print(f"  Months: {len(monthly_agg)}")
    print(f"  Date range: {monthly_agg['date'].min().date()} – "
          f"{monthly_agg['date'].max().date()}")
    metrics['n_months'] = len(monthly_agg)

    # ------------------------------------------------------------------
    # Step 2: Full-century growth decomposition
    # ------------------------------------------------------------------
    print("\n=== Step 2: Full-century decomposition ===")
    start_yr = monthly_agg['date'].min().strftime('%Y-%m')
    end_yr   = monthly_agg['date'].max().strftime('%Y-%m')
    decomp_full = growth_decomposition.decompose_growth(
        monthly_agg, start_yr, end_yr
    )
    print(f"  g_total   = {decomp_full['g_total']:.4f} /yr")
    print(f"  g_median  = {decomp_full['g_median']:.4f} /yr  (translation)")
    print(f"  g_nfirms  = {decomp_full['g_nfirms']:.4f} /yr  (firm count)")
    print(f"  g_shape   = {decomp_full['g_shape']:.4f} /yr  (shape deformation)")
    metrics.update({f'full_{k}': v for k, v in decomp_full.items()})

    # ------------------------------------------------------------------
    # Step 3: Decade decomposition
    # ------------------------------------------------------------------
    print("\n=== Step 3: Decade decomposition ===")
    decade_df = growth_decomposition.decade_decomposition(monthly_agg)
    print(f"  {'Decade':<8} | g_total | g_median | g_nfirms | g_shape")
    for _, row in decade_df.iterrows():
        print(
            f"  {row['decade']:<8} | "
            f"{row.get('g_total', float('nan')):7.4f} | "
            f"{row.get('g_median', float('nan')):8.4f} | "
            f"{row.get('g_nfirms', float('nan')):8.4f} | "
            f"{row.get('g_shape', float('nan')):7.4f}"
        )
    metrics['decade_table'] = decade_df.to_dict('records')

    # ------------------------------------------------------------------
    # Step 4: Turnover and wave objects for 1975-2024
    # ------------------------------------------------------------------
    print("\n=== Step 4: Turnover calibration (1975-2024) ===")
    t_lo = pd.to_datetime('1975-01')
    t_hi = pd.to_datetime('2024-12') + pd.offsets.MonthEnd(0)
    panel_1975 = panel[
        (panel['date'] >= t_lo) & (panel['date'] <= t_hi)
    ].copy()

    # Add log returns for volatility
    panel_1975 = panel_1975.sort_values(['permco', 'date']).copy()
    panel_1975['ret'] = panel_1975.groupby('permco')['log_mktcap'].diff()
    panel_1975 = panel_1975.dropna(subset=['ret']).copy()

    exclude_months = ['1962-07', '1972-12']
    entrances = event_extraction.extract_entrances(panel_1975, exclude_months)
    exits = event_extraction.extract_exits(panel_1975, exclude_months=exclude_months)

    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        intens = intensity_estimation.estimate_intensities(
            entrances, exits, panel_1975, n_bins=100
        )

    q_grid = intens['q_grid']
    lambda_b = intens['lambda_b']
    lambda_d = intens['lambda_d']
    f_vals = reaction_term.compute_f(q_grid, lambda_b, lambda_d)
    tilde_f_vals = reaction_term.compute_tilde_f(q_grid, f_vals)

    vol_result = volatility.estimate_rank_volatility(panel_1975, n_bins=50)
    sigma_func = vol_result['sigma_smooth_func']

    qd_result = quantile_density.estimate_quantile_density(panel_1975, last_n_months=24)
    s_grid = qd_result['s_grid']
    g_s = qd_result['g']
    xi_s = qd_result['quantile_func'](s_grid)   # centered log-cap quantile Q̂(s)

    # Interpolate intensities and reaction term to s_grid
    lambda_b_s = np.interp(s_grid, q_grid, lambda_b)
    lambda_d_s = np.interp(s_grid, q_grid, lambda_d)
    tilde_f_s  = np.interp(s_grid, q_grid, tilde_f_vals)

    sigma_ann_s = sigma_func(s_grid)
    sigma2_s_monthly = (sigma_ann_s / np.sqrt(12.0))**2

    # Wave speed c ≈ rate of change of the median log-cap
    c_monthly = growth_decomposition.estimate_growth_rate(
        monthly_agg[
            (monthly_agg['date'] >= t_lo) & (monthly_agg['date'] <= t_hi)
        ]['median_mktcap']
    ) / 12.0

    # Naive drift: b(s) ≈ mu_tilde (constant for simplicity)
    b_s_naive = np.full_like(s_grid, c_monthly)

    # ------------------------------------------------------------------
    # Step 5: Tail exponent and admissible p range
    # ------------------------------------------------------------------
    print("\n=== Step 5: Tail exponent ===")
    dec_latest = panel_1975[
        panel_1975['date'] == panel_1975['date'].max()
    ]['mktcap'].sort_values(ascending=False).values

    if len(dec_latest) >= 100:
        n_fit = min(len(dec_latest), 500)
        ranks_fit = np.arange(3, min(100, n_fit) + 1)
        caps_sorted = dec_latest[:len(ranks_fit)]
        cum_weights = np.cumsum(caps_sorted) / caps_sorted.sum()
        valid = cum_weights > 0
        if valid.sum() > 5:
            slope_alpha = np.polyfit(
                np.log(caps_sorted[valid]), np.log(ranks_fit[valid]), 1
            )[0]
            alpha_tail = float(-slope_alpha)
        else:
            alpha_tail = float('nan')
    else:
        alpha_tail = float('nan')

    print(f"  Tail exponent α ≈ {alpha_tail:.3f}")
    print(f"  α > 1 (required): {alpha_tail > 1 if np.isfinite(alpha_tail) else 'N/A'}")
    metrics['tail_alpha'] = alpha_tail

    # 2010-2024 recent period
    t0_rec = pd.to_datetime('2010-01')
    p_rec = panel_1975[panel_1975['date'] >= t0_rec].copy()
    p_rec['ret'] = p_rec.groupby('permco')['log_mktcap'].diff()
    p_rec = p_rec.dropna(subset=['ret'])

    e_rec = entrances[entrances['date'] >= t0_rec]
    x_rec = exits[exits['date'] >= t0_rec]
    if len(e_rec) >= 20 and len(x_rec) >= 20:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            it_rec = intensity_estimation.estimate_intensities(
                e_rec, x_rec, p_rec, n_bins=50
            )
        f_rec = reaction_term.compute_f(
            it_rec['q_grid'], it_rec['lambda_b'], it_rec['lambda_d']
        )
        tf_rec = reaction_term.compute_tilde_f(it_rec['q_grid'], f_rec)
        sl_rec = reaction_term.compute_endpoint_slopes(it_rec['q_grid'], tf_rec)
        print(f"  2010-2024 f̃'(1) = {sl_rec['slope_top']:.5f}  "
              f"top HL = {sl_rec['halflife_top_years']:.1f} yr")
        metrics['slope_top_recent'] = sl_rec['slope_top']
        metrics['halflife_top_recent_years'] = sl_rec['halflife_top_years']

    # ------------------------------------------------------------------
    # Step 6: Portfolio growth G^p
    # ------------------------------------------------------------------
    print("\n=== Step 6: Portfolio growth G^p ===")
    p_values = np.linspace(0.0, 1.0, 21)
    G_p_values = []
    G_p_minus_c_values = []

    for p in p_values:
        p_eff = float(np.clip(p, 0.001, 0.999))
        try:
            pg = portfolio_growth.compute_portfolio_growth(
                s_grid=s_grid,
                xi_s=xi_s,
                lambda_b=lambda_b_s,
                lambda_d=lambda_d_s,
                tilde_f=tilde_f_s,
                g_s=g_s,
                sigma2_s=sigma2_s_monthly,
                b_s=b_s_naive,
                c=c_monthly,
                p=p_eff,
            )
            G_p_values.append(pg['G_p'])
            G_p_minus_c_values.append(pg['G_p_minus_c'])
        except Exception:
            G_p_values.append(float('nan'))
            G_p_minus_c_values.append(float('nan'))

    G_p_arr = np.array(G_p_values)
    G_p_minus_c_arr = np.array(G_p_minus_c_values)

    # Equal-weight (p→0) and market-weight (p→1)
    idx_0 = np.argmin(np.abs(p_values))
    idx_1 = np.argmin(np.abs(p_values - 1.0))
    print(f"  G^p-c at p=0 (equal-weight)  : {G_p_minus_c_arr[idx_0]:.5f}/month")
    print(f"  G^p-c at p=1 (market-weight) : {G_p_minus_c_arr[idx_1]:.5f}/month")
    metrics['G_p_minus_c_equal_weight'] = float(G_p_minus_c_arr[idx_0])
    metrics['G_p_minus_c_market_weight'] = float(G_p_minus_c_arr[idx_1])

    # Excess growth decomposition for p=0 and p=1
    for p_label, p_val in [('equal_weight', 0.001), ('market_weight', 0.999)]:
        try:
            pg = portfolio_growth.compute_portfolio_growth(
                s_grid=s_grid, xi_s=xi_s,
                lambda_b=lambda_b_s, lambda_d=lambda_d_s,
                tilde_f=tilde_f_s, g_s=g_s,
                sigma2_s=sigma2_s_monthly, b_s=b_s_naive,
                c=c_monthly, p=p_val
            )
            print(f"  {p_label}: G*_p={pg['G_star_p']:.5f}  "
                  f"turnover={pg['turnover_term']:.5f}  "
                  f"exit_drag={pg['exit_drag']:.5f}")
        except Exception:
            pass

    # ------------------------------------------------------------------
    # Step 7: Open-market boundary rules
    # ------------------------------------------------------------------
    print("\n=== Step 7: Open-market boundary ===")

    # 85% coverage rule: find s* such that ∫_{s*}^1 exp(xi(s)) ds / Z_bar = 0.85
    Z_total = float(trapezoid(np.exp(xi_s), s_grid))
    target_coverage = 0.85 * Z_total
    cum_from_right = np.array([
        trapezoid(np.exp(xi_s[i:]), s_grid[i:])
        for i in range(len(s_grid))
    ])
    # Find s* where cumulative from right first exceeds target
    valid_idx = np.where(cum_from_right >= target_coverage)[0]
    s_cutoff = float(s_grid[valid_idx[0]]) if len(valid_idx) > 0 else float(s_grid[0])
    print(f"  85%-coverage rank cutoff s* ≈ {s_cutoff:.4f}")
    metrics['open_market_s_cutoff_85pct'] = s_cutoff

    # ------------------------------------------------------------------
    # Step 8: Persistence half-lives
    # ------------------------------------------------------------------
    print("\n=== Step 8: Persistence half-lives ===")

    for rank_label, target_q in [('bottom (s=0.05)', 0.05), ('top (s=0.99)', 0.99)]:
        # Extract a time series of ranks near target_q for a long-lived firm
        # Build rank series: fraction of months each firm stays near target_q
        firms_ranked = (
            panel_1975.groupby('permco')
            .filter(lambda g: len(g) >= 60)
            ['permco'].unique()
        )
        if len(firms_ranked) > 0:
            # Pick the firm whose median rank is closest to target_q
            medians = panel_1975[panel_1975['permco'].isin(firms_ranked)].groupby(
                'permco'
            )['rank_q'].median()
            best_firm = medians.index[np.argmin(np.abs(medians.values - target_q))]
            rank_series = panel_1975[
                panel_1975['permco'] == best_firm
            ].sort_values('date')['rank_q']
            hl = portfolio_growth.compute_persistence_halflife(
                rank_series, max_lag=60
            )
            print(f"  {rank_label}: half-life = "
                  f"{hl['halflife_months']:.1f} months  "
                  f"({hl['halflife_years']:.2f} yr)")
            metrics[f'halflife_{rank_label.replace(" ", "_").replace("(", "").replace(")", "")}'] = hl['halflife_months']

    # ------------------------------------------------------------------
    # Step 9: Recent diversity-boundary diagnostics (2010-2024)
    # ------------------------------------------------------------------
    print("\n=== Step 9: Recent diversity-boundary diagnostics ===")
    # (Already computed in step 5)

    # ------------------------------------------------------------------
    # Step 10: Save plots
    # ------------------------------------------------------------------
    print("\n=== Step 10: Saving plots ===")

    # Decade decomposition bar chart
    fig, ax = plt.subplots(figsize=(10, 5))
    valid_decades = decade_df.dropna(subset=['g_total'])
    x = np.arange(len(valid_decades))
    width = 0.2
    for i, (comp, lbl) in enumerate(
        [('g_median', 'Translation'), ('g_nfirms', 'Firm count'),
         ('g_shape', 'Shape'), ('g_total', 'Total')]
    ):
        ax.bar(x + i * width, valid_decades[comp].fillna(0), width, label=lbl)
    ax.set_xticks(x + 1.5 * width)
    ax.set_xticklabels(valid_decades['decade'], rotation=45)
    ax.set_ylabel('Annual growth rate')
    ax.set_title('Decade growth decomposition')
    ax.axhline(0, color='k', lw=0.5)
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(results_dir, 'exp3_decade_decomposition.png'), dpi=120)
    plt.close(fig)

    # G^p - c curve
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(p_values, G_p_minus_c_arr * 12, lw=2)   # annualise
    ax.axhline(0, color='k', lw=0.5)
    ax.set_xlabel('Diversity parameter $p$')
    ax.set_ylabel('$G^p - c$ (annualised)')
    ax.set_title('Portfolio growth relative to wave speed')
    fig.tight_layout()
    fig.savefig(os.path.join(results_dir, 'exp3_portfolio_growth.png'), dpi=120)
    plt.close(fig)

    print(f"  Plots saved to {results_dir}")
    metrics['results_dir'] = results_dir
    return metrics


if __name__ == '__main__':
    run_exp3()
