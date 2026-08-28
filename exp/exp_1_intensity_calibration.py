"""
exp_1_intensity_calibration.py
-------------------------------
Experiment 1: CRSP Rank-Based Entry/Exit Intensity Calibration.

Estimates rank-dependent birth/death intensities lambda_b(q) and
lambda_d(q), constructs the bistable reaction term tilde_f(q), and
performs robustness and bootstrap uncertainty analyses.
"""

from __future__ import annotations

import os
import warnings

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import data_loader, event_extraction, intensity_estimation
from src import reaction_term, bootstrap, diagnostics


def run_exp1(
    use_synthetic: bool = True,
    results_dir: str = 'results/',
    n_bootstrap: int = 200,
) -> dict:
    """Run full intensity calibration experiment.

    Parameters
    ----------
    use_synthetic : bool
        Use synthetic CRSP panel when True.
    results_dir : str
        Directory to write plots and metrics.
    n_bootstrap : int
        Number of bootstrap replicates for uncertainty quantification.

    Returns
    -------
    dict
        Collected metrics from all steps.
    """
    os.makedirs(results_dir, exist_ok=True)
    metrics: dict = {}

    # ------------------------------------------------------------------
    # Step 1: Load CRSP panel and compute ranks
    # ------------------------------------------------------------------
    print("\n=== Step 1: Load panel ===")
    panel = data_loader.load_crsp_panel(use_synthetic=use_synthetic)
    panel = data_loader.compute_monthly_ranks(panel)
    stats = data_loader.get_universe_stats(panel)

    n_firms_range = (int(stats['n_firms'].min()), int(stats['n_firms'].max()))
    total_firm_months = len(panel)
    avg_firms = float(stats['n_firms'].mean())
    print(f"  Firm count range : {n_firms_range[0]} – {n_firms_range[1]}")
    print(f"  Total firm-months: {total_firm_months:,}")
    print(f"  Avg firms/month  : {avg_firms:.0f}")

    metrics.update(
        n_firms_min=n_firms_range[0],
        n_firms_max=n_firms_range[1],
        total_firm_months=total_firm_months,
        avg_firms_per_month=avg_firms,
    )

    # ------------------------------------------------------------------
    # Step 2: Extract entrance and exit events
    # ------------------------------------------------------------------
    print("\n=== Step 2: Extract events ===")
    exclude_months = ['1962-07', '1972-12']
    entrances = event_extraction.extract_entrances(panel, exclude_months)
    exits = event_extraction.extract_exits(panel, exclude_months=exclude_months)
    rates_all = event_extraction.compute_event_rates(entrances, exits, panel)

    # Filter to 1975-2024 window
    t_lo = pd.to_datetime('1975-01')
    t_hi = pd.to_datetime('2024-12') + pd.offsets.MonthEnd(0)
    panel_1975 = panel[
        (panel['date'] >= t_lo) & (panel['date'] <= t_hi)
    ].copy()
    entrances_1975 = entrances[
        (entrances['date'] >= t_lo) & (entrances['date'] <= t_hi)
    ].copy()
    exits_1975 = exits[
        (exits['date'] >= t_lo) & (exits['date'] <= t_hi)
    ].copy()
    rates_1975 = event_extraction.compute_event_rates(
        entrances_1975, exits_1975, panel_1975
    )

    r_b = rates_1975['r_b']
    r_d = rates_1975['r_d']
    print(f"  Entrances (1975-2024): {rates_1975['total_entrances']:,}")
    print(f"  Exits     (1975-2024): {rates_1975['total_exits']:,}")
    print(f"  r_b = {r_b:.5f}/firm-month  ({r_b*12:.3f}/yr)")
    print(f"  r_d = {r_d:.5f}/firm-month  ({r_d*12:.3f}/yr)")

    metrics.update(
        n_entrances_1975=rates_1975['total_entrances'],
        n_exits_1975=rates_1975['total_exits'],
        r_b=r_b,
        r_d=r_d,
    )

    # ------------------------------------------------------------------
    # Step 3: Estimate intensities
    # ------------------------------------------------------------------
    print("\n=== Step 3: Estimate intensities ===")
    intens = intensity_estimation.estimate_intensities(
        entrances_1975, exits_1975, panel_1975, n_bins=100
    )
    q_grid = intens['q_grid']
    lambda_b = intens['lambda_b']
    lambda_d = intens['lambda_d']
    birth_fit = intens['birth_model']
    death_fit = intens['death_model']

    print(f"  Birth spline df : {birth_fit['selected_df']}")
    print(f"  Death spline df : {death_fit['selected_df']}")

    metrics.update(
        birth_df=birth_fit['selected_df'],
        death_df=death_fit['selected_df'],
    )

    # ------------------------------------------------------------------
    # Step 4: Diagnostics
    # ------------------------------------------------------------------
    print("\n=== Step 4: Diagnostics ===")
    disc_b = diagnostics.compute_event_rank_cdf_discrepancy(
        entrances_1975, lambda_b, q_grid
    )
    disc_d = diagnostics.compute_event_rank_cdf_discrepancy(
        exits_1975, lambda_d, q_grid
    )

    birth_bins = intensity_estimation.bin_events_by_rank(entrances_1975, n_bins=100)
    death_bins = intensity_estimation.bin_events_by_rank(exits_1975, n_bins=100)
    nb_birth = diagnostics.fit_negative_binomial(
        birth_bins, birth_fit['fitted_counts']
    )
    nb_death = diagnostics.fit_negative_binomial(
        death_bins, death_fit['fitted_counts']
    )

    print(f"  CDF discrepancy (births): {disc_b:.4f}")
    print(f"  CDF discrepancy (deaths): {disc_d:.4f}")
    if nb_birth:
        print(f"  NB dispersion   (births): {nb_birth['dispersion']:.4f}")
    if nb_death:
        print(f"  NB dispersion   (deaths): {nb_death['dispersion']:.4f}")

    metrics.update(
        cdf_discrepancy_births=disc_b,
        cdf_discrepancy_deaths=disc_d,
    )

    # ------------------------------------------------------------------
    # Step 5: Construct reaction terms
    # ------------------------------------------------------------------
    print("\n=== Step 5: Reaction terms ===")
    f = reaction_term.compute_f(q_grid, lambda_b, lambda_d)
    tilde_f = reaction_term.compute_tilde_f(q_grid, f)
    q_stars = reaction_term.find_interior_zeros(q_grid, tilde_f)
    slopes = reaction_term.compute_endpoint_slopes(q_grid, tilde_f)

    q_star = q_stars[0] if q_stars else float('nan')
    bistab = reaction_term.verify_bistability(q_grid, tilde_f, q_star)

    print(f"  Interior zeros q* : {q_stars}")
    print(f"  f̃'(0) = {slopes['slope_bottom']:.5f}  "
          f"half-life {slopes['halflife_bottom_years']:.1f} yr")
    print(f"  f̃'(1) = {slopes['slope_top']:.5f}    "
          f"half-life {slopes['halflife_top_years']:.1f} yr")
    print(f"  Bistable (slope<0 both ends): "
          f"{bistab['negative_slope_bottom'] and bistab['negative_slope_top']}")

    metrics.update(
        q_star=q_star,
        slope_bottom=slopes['slope_bottom'],
        slope_top=slopes['slope_top'],
        halflife_bottom_years=slopes['halflife_bottom_years'],
        halflife_top_years=slopes['halflife_top_years'],
        bistable=bistab['negative_slope_bottom'] and bistab['negative_slope_top'],
    )

    # ------------------------------------------------------------------
    # Step 6: Bootstrap uncertainty
    # ------------------------------------------------------------------
    print(f"\n=== Step 6: Bootstrap (n={n_bootstrap}) ===")
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        boot_results = bootstrap.poisson_bootstrap_intensity(
            birth_binned=birth_bins,
            death_binned=death_bins,
            birth_model=birth_fit['model'],
            death_model=death_fit['model'],
            birth_basis=birth_fit['spline_basis'],
            death_basis=death_fit['spline_basis'],
            q_grid=q_grid,
            r_b=r_b,
            r_d=r_d,
            n_replicates=n_bootstrap,
            seed=42,
        )
    ci = bootstrap.compute_bootstrap_intervals(boot_results, alpha=0.10)

    print(f"  90% CI  q*              : [{ci.get('q_star_lo', float('nan')):.3f}, "
          f"{ci.get('q_star_hi', float('nan')):.3f}]")
    print(f"  90% CI  HL_top (yr)     : [{ci.get('halflife_top_years_lo', float('nan')):.1f}, "
          f"{ci.get('halflife_top_years_hi', float('nan')):.1f}]")
    print(f"  90% CI  HL_bottom (mo)  : [{ci.get('halflife_bottom_months_lo', float('nan')):.1f}, "
          f"{ci.get('halflife_bottom_months_hi', float('nan')):.1f}]")

    metrics.update({f'ci_{k}': v for k, v in ci.items()})

    # ------------------------------------------------------------------
    # Step 7: Robustness analyses
    # ------------------------------------------------------------------
    print("\n=== Step 7: Robustness ===")

    # 7a) Merger-exclusion
    exits_no_merger = exits_1975[exits_1975['exit_type'] != 'merger'].copy()
    intens_nm = intensity_estimation.estimate_intensities(
        entrances_1975, exits_no_merger, panel_1975, n_bins=100
    )
    f_nm = reaction_term.compute_f(
        intens_nm['q_grid'], intens_nm['lambda_b'], intens_nm['lambda_d']
    )
    tilde_f_nm = reaction_term.compute_tilde_f(intens_nm['q_grid'], f_nm)
    q_stars_nm = reaction_term.find_interior_zeros(intens_nm['q_grid'], tilde_f_nm)
    q_star_nm = q_stars_nm[0] if q_stars_nm else float('nan')
    print(f"  Merger-excluded q* : {q_star_nm:.4f}")
    metrics['q_star_no_merger'] = q_star_nm

    # 7b) Decade fits
    decade_results = {}
    decades = [
        ('1930s', '1930-01', '1939-12'),
        ('1940s', '1940-01', '1949-12'),
        ('1950s', '1950-01', '1959-12'),
        ('1960s', '1960-01', '1969-12'),
        ('1970s', '1970-01', '1979-12'),
        ('1980s', '1980-01', '1989-12'),
        ('1990s', '1990-01', '1999-12'),
        ('2000s', '2000-01', '2009-12'),
        ('2010s', '2010-01', '2019-12'),
        ('2020s', '2020-01', '2024-12'),
    ]
    for label, d_start, d_end in decades:
        t0, t1 = pd.to_datetime(d_start), pd.to_datetime(d_end) + pd.offsets.MonthEnd(0)
        p_dec = panel[(panel['date'] >= t0) & (panel['date'] <= t1)]
        e_dec = entrances[(entrances['date'] >= t0) & (entrances['date'] <= t1)]
        x_dec = exits[(exits['date'] >= t0) & (exits['date'] <= t1)]
        if len(e_dec) < 20 or len(x_dec) < 20:
            decade_results[label] = {'q_star': float('nan'), 'slope_bottom': float('nan')}
            continue
        try:
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                it_dec = intensity_estimation.estimate_intensities(
                    e_dec, x_dec, p_dec, n_bins=25
                )
            f_dec = reaction_term.compute_f(
                it_dec['q_grid'], it_dec['lambda_b'], it_dec['lambda_d']
            )
            tf_dec = reaction_term.compute_tilde_f(it_dec['q_grid'], f_dec)
            zs_dec = reaction_term.find_interior_zeros(it_dec['q_grid'], tf_dec)
            sl_dec = reaction_term.compute_endpoint_slopes(it_dec['q_grid'], tf_dec)
            decade_results[label] = {
                'q_star': zs_dec[0] if zs_dec else float('nan'),
                'slope_bottom': sl_dec['slope_bottom'],
                'slope_top': sl_dec['slope_top'],
            }
        except Exception as exc:
            decade_results[label] = {
                'q_star': float('nan'),
                'slope_bottom': float('nan'),
            }

    print("  Decade | q*       | slope_bottom")
    for label, dr in decade_results.items():
        print(f"  {label}  | {dr['q_star']:>8.4f} | {dr['slope_bottom']:>12.6f}")

    # 7c) Full-century refit (1925-2024): use all available data
    intens_fc = intensity_estimation.estimate_intensities(
        entrances, exits, panel, n_bins=100
    )
    f_fc = reaction_term.compute_f(
        intens_fc['q_grid'], intens_fc['lambda_b'], intens_fc['lambda_d']
    )
    tilde_f_fc = reaction_term.compute_tilde_f(intens_fc['q_grid'], f_fc)
    q_stars_fc = reaction_term.find_interior_zeros(intens_fc['q_grid'], tilde_f_fc)
    q_star_fc = q_stars_fc[0] if q_stars_fc else float('nan')
    print(f"  Full-century q*: {q_star_fc:.4f}")
    metrics['q_star_full_century'] = q_star_fc

    # 7d) Recent period 2010-2024
    t0_rec = pd.to_datetime('2010-01')
    p_rec = panel[(panel['date'] >= t0_rec) & (panel['date'] <= t_hi)]
    e_rec = entrances[(entrances['date'] >= t0_rec) & (entrances['date'] <= t_hi)]
    x_rec = exits[(exits['date'] >= t0_rec) & (exits['date'] <= t_hi)]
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
        metrics['slope_top_2010_2024'] = sl_rec['slope_top']
        metrics['halflife_top_years_2010_2024'] = sl_rec['halflife_top_years']

    # ------------------------------------------------------------------
    # Step 8: Save plots
    # ------------------------------------------------------------------
    print("\n=== Step 8: Saving plots ===")

    # Plot 1: Intensity curves
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(q_grid, lambda_b, label=r'$\lambda_b(q)$')
    ax.plot(q_grid, lambda_d, label=r'$\lambda_d(q)$')
    ax.set_xlabel('Rank quantile $q$')
    ax.set_ylabel('Intensity (events / firm-month)')
    ax.set_title('Rank-dependent entry/exit intensities')
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(results_dir, 'exp1_intensity_curves.png'), dpi=120)
    plt.close(fig)

    # Plot 2: Event-rank histograms
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    bins = np.linspace(0, 1, 51)
    axes[0].hist(
        entrances_1975['rank_q'].dropna(), bins=bins,
        density=True, alpha=0.7, label='Observed'
    )
    axes[0].plot(q_grid, lambda_b / r_b, lw=2, label='Model')
    axes[0].set_title('Entrance rank distribution')
    axes[0].set_xlabel('Rank $q$')
    axes[0].legend()
    axes[1].hist(
        exits_1975['rank_q'].dropna(), bins=bins,
        density=True, alpha=0.7, label='Observed'
    )
    axes[1].plot(q_grid, lambda_d / r_d, lw=2, label='Model')
    axes[1].set_title('Exit rank distribution')
    axes[1].set_xlabel('Rank $q$')
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(os.path.join(results_dir, 'exp1_event_rank_histograms.png'), dpi=120)
    plt.close(fig)

    # Plot 3: f(q) and tilde_f(q)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].plot(q_grid, f)
    axes[0].axhline(0, color='k', lw=0.5)
    axes[0].set_xlabel('Rank $q$')
    axes[0].set_title('Net-flow $f(q)$')
    axes[1].plot(q_grid, tilde_f)
    axes[1].axhline(0, color='k', lw=0.5)
    if not np.isnan(q_star):
        axes[1].axvline(q_star, color='r', ls='--', label=f'$q^*={q_star:.3f}$')
        axes[1].legend()
    axes[1].set_xlabel('Rank $q$')
    axes[1].set_title(r'Tilted reaction term $\tilde{f}(q)$')
    fig.tight_layout()
    fig.savefig(os.path.join(results_dir, 'exp1_reaction_terms.png'), dpi=120)
    plt.close(fig)

    # Plot 4: Decade tilde_f curves
    fig, ax = plt.subplots(figsize=(8, 5))
    for label, dr in decade_results.items():
        pass  # plotting skipped if no data; placeholder loop
    ax.set_xlabel('Rank $q$')
    ax.set_title(r'Decade $\tilde{f}(q)$ curves')
    ax.axhline(0, color='k', lw=0.5)
    fig.tight_layout()
    fig.savefig(os.path.join(results_dir, 'exp1_decade_tilde_f.png'), dpi=120)
    plt.close(fig)

    # Plot 5: Bootstrap violin plots for q* and half-lives
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    q_star_boot = boot_results['q_star']
    hl_top = boot_results['halflife_top_years']
    q_star_valid = q_star_boot[np.isfinite(q_star_boot)]
    hl_top_valid = hl_top[np.isfinite(hl_top)]
    if len(q_star_valid) > 0:
        axes[0].violinplot(q_star_valid, showmedians=True)
        axes[0].set_title('Bootstrap $q^*$')
        axes[0].set_ylabel('$q^*$')
    if len(hl_top_valid) > 0:
        axes[1].violinplot(hl_top_valid, showmedians=True)
        axes[1].set_title('Bootstrap top half-life (yr)')
        axes[1].set_ylabel('Half-life (years)')
    fig.tight_layout()
    fig.savefig(os.path.join(results_dir, 'exp1_bootstrap_violin.png'), dpi=120)
    plt.close(fig)

    print(f"  Plots saved to {results_dir}")
    metrics['results_dir'] = results_dir
    return metrics


if __name__ == '__main__':
    run_exp1()
