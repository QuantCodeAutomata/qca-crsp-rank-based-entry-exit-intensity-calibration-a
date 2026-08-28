"""
exp_4_particle_system.py
------------------------
Experiment 4: Finite particle-system validation against the mean-field PDE.

Simulates the interacting particle system and compares empirical CDFs to
the PDE traveling-wave solution at multiple time horizons.

Runtime note: n_particles=1000 (not 10000) and n_replications=5 (not 10)
are used for computational efficiency.  The paper uses n_particles=10000
and n_replications=10.  n_points=500 and dt=0.2 for the PDE solver.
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
from src import reaction_term, pde_solver, particle_system


def run_exp4(
    use_synthetic: bool = True,
    results_dir: str = 'results/',
    n_particles: int = 1000,
    n_replications: int = 5,
) -> dict:
    """Run the particle system vs PDE validation experiment.

    Parameters
    ----------
    use_synthetic : bool
        Use synthetic CRSP panel when True.
    results_dir : str
        Directory to write output files.
    n_particles : int
        Number of particles (default 1000 for runtime; paper uses 10000).
    n_replications : int
        Replication count for scaling sweep (default 5; paper uses 10).

    Returns
    -------
    dict
        Collected metrics.
    """
    os.makedirs(results_dir, exist_ok=True)
    metrics: dict = {}

    # ------------------------------------------------------------------
    # Step 1: Calibrate reaction term from 1975-2024
    # ------------------------------------------------------------------
    print("\n=== Step 1: Calibrate reaction term ===")
    panel = data_loader.load_crsp_panel(use_synthetic=use_synthetic)
    panel = data_loader.compute_monthly_ranks(panel)
    t_lo = pd.to_datetime('1975-01')
    t_hi = pd.to_datetime('2024-12') + pd.offsets.MonthEnd(0)
    panel_1975 = panel[
        (panel['date'] >= t_lo) & (panel['date'] <= t_hi)
    ].copy()

    exclude_months = ['1962-07', '1972-12']
    entrances = event_extraction.extract_entrances(panel_1975, exclude_months)
    exits = event_extraction.extract_exits(panel_1975, exclude_months=exclude_months)

    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        intens = intensity_estimation.estimate_intensities(
            entrances, exits, panel_1975, n_bins=100
        )

    q_grid = intens['q_grid']
    lambda_b_arr = intens['lambda_b']
    lambda_d_arr = intens['lambda_d']
    f_vals = reaction_term.compute_f(q_grid, lambda_b_arr, lambda_d_arr)
    tilde_f_vals = reaction_term.compute_tilde_f(q_grid, f_vals)

    print(f"  q_grid: [{q_grid[0]:.3f}, {q_grid[-1]:.3f}], n={len(q_grid)}")

    # Callable versions for particle simulation
    def lambda_b_func(q: np.ndarray) -> np.ndarray:
        return np.interp(np.clip(q, 0.0, 1.0), q_grid, lambda_b_arr)

    def lambda_d_func(q: np.ndarray) -> np.ndarray:
        return np.interp(np.clip(q, 0.0, 1.0), q_grid, lambda_d_arr)

    def tilde_f_func(w: np.ndarray) -> np.ndarray:
        return np.interp(np.clip(w, 0.0, 1.0), q_grid, tilde_f_vals)

    # ------------------------------------------------------------------
    # Step 2: Baseline coefficients
    # ------------------------------------------------------------------
    sigma = 0.135           # annualised; used as monthly in PDE/particles
    mu_tilde = 0.0049       # per month
    sigma_monthly = sigma / np.sqrt(12.0)

    print(f"\n=== Step 2: Baseline σ={sigma}, μ̃={mu_tilde} ===")
    metrics.update(sigma=sigma, mu_tilde=mu_tilde)

    # ------------------------------------------------------------------
    # Step 3: Initial condition
    # ------------------------------------------------------------------
    print("\n=== Step 3: Initial condition ===")
    jan_panel = panel_1975[panel_1975['date'] == panel_1975['date'].min()]
    log_caps_emp = jan_panel['log_mktcap'].dropna().values

    log_caps_init = particle_system.initialize_particles(
        n_particles, initial_log_caps=log_caps_emp, seed=42
    )  # always bootstrap from empirical data

    sorted_init = np.sort(log_caps_init)
    initial_cdf = np.arange(1, n_particles + 1) / n_particles
    print(f"  Initial particles: {n_particles}")
    print(f"  Log-cap range: [{sorted_init.min():.2f}, {sorted_init.max():.2f}]")

    # ------------------------------------------------------------------
    # Step 4: Solve PDE
    # ------------------------------------------------------------------
    print("\n=== Step 4: Solve PDE (240 months, n_points=500, dt=0.2) ===")
    print("  Note: n_points=500, dt=0.2 for runtime efficiency.")
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        pde_result = pde_solver.solve_pde_constant_coeff(
            initial_cdf=initial_cdf,
            y_init=sorted_init,
            sigma=sigma_monthly,
            mu_tilde=mu_tilde,
            tilde_f_func=tilde_f_func,
            n_months=240,
            dt=0.2,
            n_points=500,
            snapshot_months=[60, 120, 240],
        )

    y_grid_pde = pde_result['y_grid']
    snaps = pde_result['w_snapshots']
    w_60  = snaps[60]
    w_120 = snaps[120]
    w_240 = snaps[240]

    print(f"  PDE y_grid: [{y_grid_pde.min():.2f}, {y_grid_pde.max():.2f}]")

    # ------------------------------------------------------------------
    # Step 5: Run particle simulation
    # ------------------------------------------------------------------
    print(f"\n=== Step 5: Particle simulation (N={n_particles}, 240 months) ===")
    print("  dt=0.05 months (sub-monthly for accuracy)")
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        sim_result = particle_system.run_particle_simulation(
            log_caps_init=log_caps_init,
            lambda_b_func=lambda_b_func,
            lambda_d_func=lambda_d_func,
            sigma=sigma_monthly,
            mu_tilde=mu_tilde,
            n_months=240,
            dt=0.05,
            seed=42,
        )

    n_t_hist = sim_result['n_t_history']
    print(f"  Final particle count: {n_t_hist[-1]}")

    # ------------------------------------------------------------------
    # Step 6: Sup-norm errors at each horizon
    # ------------------------------------------------------------------
    print("\n=== Step 6: Sup-norm errors ===")
    snap_map = {
        60:  (sim_result['log_caps_60'],  w_60,  y_grid_pde),
        120: (sim_result['log_caps_120'], w_120, y_grid_pde),
        240: (sim_result['log_caps_240'], w_240, y_grid_pde),
    }
    print(f"  {'Horizon':>8} | Sup-norm error")
    for t_snap, (lc_snap, w_pde, yg) in snap_map.items():
        if len(lc_snap) == 0:
            continue
        cdf_particle = particle_system.compute_empirical_cdf(lc_snap, yg)
        err = particle_system.compute_sup_norm_error(cdf_particle, w_pde)
        print(f"  t={t_snap:>5} mo | {err:.5f}")
        metrics[f'supnorm_err_t{t_snap}'] = float(err)

    # ------------------------------------------------------------------
    # Step 7: Population size scaling sweep
    # ------------------------------------------------------------------
    print(f"\n=== Step 7: Scaling sweep (replications={n_replications}) ===")
    sizes = [100, 200, 500, 1000]
    scaling_errors = {}

    for n_sz in sizes:
        errors_rep = []
        for rep in range(n_replications):
            lc_sz = particle_system.initialize_particles(
                n_sz, initial_log_caps=log_caps_emp, seed=rep * 100 + 1
            )  # always bootstrap from data

            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                sim_sz = particle_system.run_particle_simulation(
                    log_caps_init=lc_sz,
                    lambda_b_func=lambda_b_func,
                    lambda_d_func=lambda_d_func,
                    sigma=sigma_monthly,
                    mu_tilde=mu_tilde,
                    n_months=120,
                    dt=0.1,
                    seed=rep * 17 + 3,
                )
            lc_120 = sim_sz['log_caps_120']
            if len(lc_120) == 0:
                continue
            cdf_p = particle_system.compute_empirical_cdf(lc_120, y_grid_pde)
            err_r = particle_system.compute_sup_norm_error(cdf_p, w_120)
            errors_rep.append(err_r)

        mean_err = float(np.mean(errors_rep)) if errors_rep else float('nan')
        scaling_errors[n_sz] = mean_err
        print(f"  N={n_sz:5d}: mean 120-mo sup-norm = {mean_err:.5f}")

    metrics['scaling_errors'] = scaling_errors

    # ------------------------------------------------------------------
    # Step 8: Population growth comparison
    # ------------------------------------------------------------------
    print("\n=== Step 8: Population growth ===")
    n_steps_hist = len(n_t_hist)
    t_array = np.arange(1, n_steps_hist + 1) * 0.05   # dt=0.05

    f_one = float(f_vals[-1])   # f(1) = ∫₀¹ (λ_b - λ_d) dq
    n_det = n_particles * np.exp(f_one * t_array)

    print(f"  f(1) = {f_one:.5f}")
    print(f"  N_t/N_0 at t=240: simulated={n_t_hist[-1]/n_particles:.3f}  "
          f"deterministic={float(np.exp(f_one * 240)):.3f}")
    metrics['f_one'] = float(f_one)
    metrics['n_t_final_sim'] = int(n_t_hist[-1])
    metrics['n_t_final_det'] = float(np.exp(f_one * 240) * n_particles)

    # ------------------------------------------------------------------
    # Step 9: Save plots
    # ------------------------------------------------------------------
    print("\n=== Step 9: Saving plots ===")

    # CDF comparison at each horizon
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for ax, (t_snap, (lc_snap, w_pde, yg)) in zip(axes, snap_map.items()):
        if len(lc_snap) == 0:
            continue
        cdf_p = particle_system.compute_empirical_cdf(lc_snap, yg)
        ax.plot(yg, w_pde, label='PDE', lw=2)
        ax.plot(yg, cdf_p, label=f'Particles (N≈{len(lc_snap)})', lw=1.2, ls='--')
        ax.set_title(f't = {t_snap} months')
        ax.set_xlabel('Log market cap')
        ax.set_ylabel('CDF')
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(results_dir, 'exp4_cdf_comparison.png'), dpi=120)
    plt.close(fig)

    # Size vs error plot
    fig, ax = plt.subplots(figsize=(7, 4))
    sz_keys = sorted(scaling_errors.keys())
    errs_plot = [scaling_errors[k] for k in sz_keys]
    ax.loglog(sz_keys, errs_plot, 'o-')
    # Reference N^{-1/2} line
    ref = errs_plot[0] * (sz_keys[0] / np.array(sz_keys))**0.5
    ax.loglog(sz_keys, ref, 'k--', label=r'$N^{-1/2}$')
    ax.set_xlabel('Number of particles $N$')
    ax.set_ylabel('Mean 120-month sup-norm error')
    ax.set_title('Particle-system convergence')
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(results_dir, 'exp4_size_vs_error.png'), dpi=120)
    plt.close(fig)

    # Population growth comparison
    t_plot = t_array[::20][:200]  # subsample for clarity
    nt_plot = n_t_hist[::20][:200]
    nd_plot = n_det[::20][:200]
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(t_plot, nt_plot / n_particles, label='Simulated $N_t/N_0$', lw=1.5)
    ax.plot(t_plot, nd_plot / n_particles, 'r--',
            label=r'Deterministic $e^{f(1)t}$', lw=1.5)
    ax.set_xlabel('Time (months)')
    ax.set_ylabel('$N_t / N_0$')
    ax.set_title('Simulated vs deterministic population growth')
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(results_dir, 'exp4_population_growth.png'), dpi=120)
    plt.close(fig)

    print(f"  Plots saved to {results_dir}")
    metrics['results_dir'] = results_dir
    return metrics


if __name__ == '__main__':
    run_exp4()
