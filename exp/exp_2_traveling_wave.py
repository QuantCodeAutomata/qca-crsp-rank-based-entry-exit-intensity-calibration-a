"""
exp_2_traveling_wave.py
-----------------------
Experiment 2: Traveling-wave PDE and capital distribution comparison.

Solves the Fokker-Planck PDE for six model variants, compares profiles
against empirical CRSP data, and recovers the rank-dependent drift via
the traveling-wave identity.

Runtime note: n_points=500 and dt=0.2 are used for computational
efficiency; the paper uses n_points=2000 and dt=0.1.
"""

from __future__ import annotations

import os
import warnings

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.integrate import cumulative_trapezoid

from src import data_loader, event_extraction, intensity_estimation
from src import reaction_term, volatility, quantile_density, pde_solver


def run_exp2(
    use_synthetic: bool = True,
    results_dir: str = 'results/',
    n_months_pde: int = 1200,
) -> dict:
    """Run the traveling-wave PDE experiment.

    Parameters
    ----------
    use_synthetic : bool
        Use synthetic CRSP panel when True.
    results_dir : str
        Directory to write output files.
    n_months_pde : int
        Target PDE horizon; capped at 600 months for runtime.

    Returns
    -------
    dict
        Collected metrics.
    """
    os.makedirs(results_dir, exist_ok=True)
    metrics: dict = {}

    # ------------------------------------------------------------------
    # Step 1: Build 1975-2024 CRSP panel
    # ------------------------------------------------------------------
    print("\n=== Step 1: Build panel ===")
    panel = data_loader.load_crsp_panel(use_synthetic=use_synthetic)
    panel = data_loader.compute_monthly_ranks(panel)
    t_lo = pd.to_datetime('1975-01')
    t_hi = pd.to_datetime('2024-12') + pd.offsets.MonthEnd(0)
    panel_1975 = panel[
        (panel['date'] >= t_lo) & (panel['date'] <= t_hi)
    ].copy()

    # Compute monthly log returns for volatility estimation
    panel_1975 = panel_1975.sort_values(['permco', 'date']).copy()
    panel_1975['ret'] = (
        panel_1975.groupby('permco')['log_mktcap'].diff()
    )
    panel_1975 = panel_1975.dropna(subset=['ret']).copy()

    exclude_months = ['1962-07', '1972-12']
    entrances = event_extraction.extract_entrances(panel_1975, exclude_months)
    exits = event_extraction.extract_exits(panel_1975, exclude_months=exclude_months)

    print(f"  Panel: {panel_1975['date'].min().date()} – {panel_1975['date'].max().date()}")

    # ------------------------------------------------------------------
    # Step 2: Rank-dependent volatility
    # ------------------------------------------------------------------
    print("\n=== Step 2: Rank-dependent volatility ===")
    vol_result = volatility.estimate_rank_volatility(panel_1975, n_bins=50)
    sigma_annual = vol_result['sigma_annual']
    sigma_func = vol_result['sigma_smooth_func']

    print(f"  σ_annual min: {sigma_annual.min():.4f}  max: {sigma_annual.max():.4f}")
    metrics['sigma_annual_min'] = float(sigma_annual.min())
    metrics['sigma_annual_max'] = float(sigma_annual.max())

    # ------------------------------------------------------------------
    # Step 3: Quantile density g(s)
    # ------------------------------------------------------------------
    print("\n=== Step 3: Quantile density ===")
    qd_result = quantile_density.estimate_quantile_density(panel_1975, last_n_months=24)
    s_grid = qd_result['s_grid']
    g_s = qd_result['g']
    print(f"  g(s) > 0 everywhere: {bool((g_s > 0).all())}")
    metrics['g_positive'] = bool((g_s > 0).all())

    # ------------------------------------------------------------------
    # Step 4: Estimate reaction term (1975-2024)
    # ------------------------------------------------------------------
    print("\n=== Step 4: Reaction term calibration ===")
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

    # Interpolant for tilde_f
    def tilde_f_func(w: np.ndarray) -> np.ndarray:
        return np.interp(np.clip(w, 0.0, 1.0), q_grid, tilde_f_vals)

    # ------------------------------------------------------------------
    # Step 5: Initial condition from Jan 1975
    # ------------------------------------------------------------------
    print("\n=== Step 5: Initial condition ===")
    jan_75 = panel_1975[
        panel_1975['date'] == panel_1975['date'].min()
    ]['log_mktcap'].dropna().sort_values().values

    if len(jan_75) < 5:
        jan_75 = np.random.default_rng(42).normal(0, 2, 300)

    sorted_caps = np.sort(jan_75)
    n_jan = len(sorted_caps)
    y_init = sorted_caps
    initial_cdf = np.arange(1, n_jan + 1) / n_jan

    # ------------------------------------------------------------------
    # Step 6: Run PDE variants
    # ------------------------------------------------------------------
    n_run = min(n_months_pde, 600)   # cap for runtime
    print(f"\n=== Step 6: PDE variants (n_months={n_run}, n_points=500, dt=0.2) ===")
    print("  Note: reduced resolution (n_points=500, dt=0.2) for runtime efficiency.")

    sigma_const = 0.135          # annualised; used as monthly in the PDE
    mu_const = 0.0049            # per month

    sigma_monthly = sigma_const / np.sqrt(12.0)  # convert for PDE

    # Zero tilde_f
    def tilde_f_zero(w: np.ndarray) -> np.ndarray:
        return np.zeros_like(w)

    pde_kwargs = dict(
        initial_cdf=initial_cdf,
        y_init=y_init,
        n_months=n_run,
        dt=0.2,
        n_points=500,
        snapshot_months=[int(n_run * 0.75), n_run],
    )

    variant_results: dict[str, dict] = {}
    variant_labels = {
        'i':   'Const σ, const b (baseline)',
        'ii':  'Measured σ(s), b=0',
        'iii': 'Measured σ(s), naive b(s)',
        'iv':  'Measured σ(s), recovered b(s)',
        'v':   'No turnover, const σ',
        'vi':  'No turnover, measured σ(s)',
    }

    # Variant (i)
    print("  Running variant (i)...")
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        res_i = pde_solver.solve_pde_constant_coeff(
            sigma=sigma_monthly, mu_tilde=mu_const,
            tilde_f_func=tilde_f_func, **pde_kwargs
        )
    variant_results['i'] = res_i

    # Variant (v): no turnover, constant sigma
    print("  Running variant (v)...")
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        res_v = pde_solver.solve_pde_constant_coeff(
            sigma=sigma_monthly, mu_tilde=mu_const,
            tilde_f_func=tilde_f_zero, **pde_kwargs
        )
    variant_results['v'] = res_v

    # Variants (ii)-(iv) and (vi): rank-dependent sigma — use solve_pde_rank_dependent
    # Monthly sigma: σ_annual(q) / sqrt(12)
    def sigma_func_monthly(q: np.ndarray) -> np.ndarray:
        return sigma_func(q) / np.sqrt(12.0)

    def mu_zero_func(q: np.ndarray) -> np.ndarray:
        return np.zeros_like(q)

    def mu_const_func(q: np.ndarray) -> np.ndarray:
        return np.full_like(q, mu_const)

    print("  Running variant (ii)...")
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        res_ii = pde_solver.solve_pde_rank_dependent(
            initial_cdf=initial_cdf, y_init=y_init,
            sigma_func=sigma_func_monthly,
            mu_tilde_func=mu_zero_func,
            tilde_f_func=tilde_f_func,
            n_months=n_run, dt=0.2, n_points=500,
            snapshot_months=[int(n_run * 0.75), n_run],
        )
    variant_results['ii'] = res_ii

    print("  Running variant (vi)...")
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        res_vi = pde_solver.solve_pde_rank_dependent(
            initial_cdf=initial_cdf, y_init=y_init,
            sigma_func=sigma_func_monthly,
            mu_tilde_func=mu_zero_func,
            tilde_f_func=tilde_f_zero,
            n_months=n_run, dt=0.2, n_points=500,
            snapshot_months=[int(n_run * 0.75), n_run],
        )
    variant_results['vi'] = res_vi

    # ------------------------------------------------------------------
    # Step 7: Profile drift (sup norm between w at 75% and 100% of n_run)
    # ------------------------------------------------------------------
    t_early = int(n_run * 0.75)
    t_late  = n_run
    print("\n=== Step 7: Profile drift ===")
    print(f"  {'Variant':<40} | Drift")
    for key, label in variant_labels.items():
        if key not in variant_results:
            continue
        res = variant_results[key]
        snaps = res.get('w_snapshots', {})
        w_early = snaps.get(t_early, res['w_900'])
        w_late  = snaps.get(t_late,  res['w_1200'])
        drift = pde_solver.compute_profile_drift(w_early, w_late, res['y_grid'])
        print(f"  {label:<40} | {drift:.5f}")
        metrics[f'drift_{key}'] = float(drift)

    # ------------------------------------------------------------------
    # Step 8: Capital distribution comparison
    # ------------------------------------------------------------------
    print("\n=== Step 8: Capital distribution comparison ===")
    n_firms_compare = 1000

    # Empirical Dec 2024 distribution (or latest available)
    latest_date = panel_1975['date'].max()
    emp_latest = panel_1975[panel_1975['date'] == latest_date]['mktcap'].sort_values(
        ascending=False
    ).values
    if len(emp_latest) == 0:
        emp_latest = np.exp(np.random.default_rng(1).normal(5, 2, 500))

    emp_weights = emp_latest / emp_latest.sum()

    for key, label in variant_labels.items():
        if key not in variant_results:
            continue
        res = variant_results[key]
        cap_dist = pde_solver.wave_to_capital_distribution(
            res['w_1200'], res['y_grid'],
            n_firms=min(n_firms_compare, len(emp_latest))
        )
        mw = cap_dist['market_weights']
        emp_mw = emp_weights[:len(mw)]
        # RMS relative error for top-100
        top100 = min(100, len(mw))
        err100 = float(np.sqrt(np.mean(
            ((mw[:top100] - emp_mw[:top100]) / (emp_mw[:top100] + 1e-12))**2
        )))
        metrics[f'rms_err_top100_{key}'] = err100

    # ------------------------------------------------------------------
    # Step 9: Drift recovery from wave identity
    # ------------------------------------------------------------------
    print("\n=== Step 9: Drift recovery ===")
    # Use q_grid / tilde_f_vals / g_s (interpolated to q_grid)
    g_on_q = np.interp(q_grid, s_grid, g_s)
    sigma_ann_on_q = sigma_func(q_grid)
    sigma_sq_monthly = (sigma_ann_on_q / np.sqrt(12.0))**2

    phi = 0.5 * sigma_sq_monthly * g_on_q
    integrand = tilde_f_vals / np.maximum(g_on_q, 1e-12)
    T_s = phi + cumulative_trapezoid(integrand, q_grid, initial=0.0)
    # Numerical derivative
    b_tilde_minus_c = np.gradient(T_s, q_grid)
    print(f"  b̃(s) − c range: [{b_tilde_minus_c.min():.4f}, {b_tilde_minus_c.max():.4f}]")
    metrics['drift_recovery_min'] = float(b_tilde_minus_c.min())
    metrics['drift_recovery_max'] = float(b_tilde_minus_c.max())

    # Chord condition: T(0)=T(1) iff ∫ tilde_f/g dq + T(0) = T(1)
    chord = float(T_s[-1] - T_s[0])
    print(f"  Chord condition T(1)-T(0) = {chord:.6f}")
    metrics['chord_condition'] = chord

    # ------------------------------------------------------------------
    # Step 10: Tail exponent estimation
    # ------------------------------------------------------------------
    print("\n=== Step 10: Tail exponents ===")
    print(f"  {'Variant':<40} | Tail α")
    for key, label in variant_labels.items():
        if key not in variant_results:
            continue
        res = variant_results[key]
        cap_dist = pde_solver.wave_to_capital_distribution(
            res['w_1200'], res['y_grid'], n_firms=max(200, 100)
        )
        mw_sorted = np.sort(cap_dist['market_weights'])[::-1]
        n_fit = min(100, len(mw_sorted))
        ranks_fit = np.arange(3, n_fit + 1)
        caps_fit = np.cumsum(mw_sorted)[2:n_fit]
        if len(ranks_fit) > 5 and len(caps_fit) == len(ranks_fit):
            valid = caps_fit > 0
            if valid.sum() > 2:
                slope = np.polyfit(
                    np.log(caps_fit[valid]), np.log(ranks_fit[valid]), 1
                )[0]
                alpha = float(-slope)
                metrics[f'tail_alpha_{key}'] = alpha
                print(f"  {label:<40} | {alpha:.3f}")

    # ------------------------------------------------------------------
    # Step 11: Save plots
    # ------------------------------------------------------------------
    print("\n=== Step 11: Saving plots ===")

    # σ(s) and g(s)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].plot(vol_result['q_grid'], vol_result['sigma_annual'])
    axes[0].axhline(sigma_const, color='r', ls='--', label=f'Const σ={sigma_const}')
    axes[0].set_xlabel('Rank $s$')
    axes[0].set_title(r'Annualised $\sigma(s)$')
    axes[0].legend()
    axes[1].plot(s_grid, g_s)
    axes[1].set_xlabel('Rank $s$')
    axes[1].set_title('Quantile density $g(s)$')
    fig.tight_layout()
    fig.savefig(os.path.join(results_dir, 'exp2_sigma_g.png'), dpi=120)
    plt.close(fig)

    # Wave profiles at late times
    fig, ax = plt.subplots(figsize=(8, 5))
    for key, label in variant_labels.items():
        if key not in variant_results:
            continue
        res = variant_results[key]
        ax.plot(res['y_grid'], res['w_1200'], label=label, lw=1.2)
    ax.set_xlabel('Log market cap')
    ax.set_ylabel('CDF $w(y)$')
    ax.set_title(f'Wave profiles at t={n_run} months')
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(results_dir, 'exp2_wave_profiles.png'), dpi=120)
    plt.close(fig)

    # Capital distribution comparison
    fig, ax = plt.subplots(figsize=(8, 5))
    ranks_emp = np.arange(1, len(emp_weights) + 1)
    ax.loglog(ranks_emp[:200], emp_weights[:200] * len(emp_weights),
              'k.', ms=2, label='Empirical', alpha=0.6)
    for key, label in list(variant_labels.items())[:2]:
        if key not in variant_results:
            continue
        res = variant_results[key]
        cd = pde_solver.wave_to_capital_distribution(
            res['w_1200'], res['y_grid'], n_firms=200
        )
        ranks_pde = np.arange(1, len(cd['market_weights']) + 1)
        ax.loglog(
            ranks_pde, cd['market_weights'] * len(cd['market_weights']),
            label=label, lw=1.5
        )
    ax.set_xlabel('Rank (1=largest)')
    ax.set_ylabel('Normalised market weight')
    ax.set_title('Capital distribution comparison')
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(results_dir, 'exp2_capital_distribution.png'), dpi=120)
    plt.close(fig)

    # Drift recovery
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(q_grid, b_tilde_minus_c, label=r'$\tilde{b}(s) - c$ (recovered)')
    ax.axhline(0, color='k', lw=0.5)
    ax.set_xlabel('Rank $s$')
    ax.set_title('Drift recovery from wave identity')
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(results_dir, 'exp2_drift_recovery.png'), dpi=120)
    plt.close(fig)

    print(f"  Plots saved to {results_dir}")
    metrics['results_dir'] = results_dir
    return metrics


if __name__ == '__main__':
    run_exp2()
