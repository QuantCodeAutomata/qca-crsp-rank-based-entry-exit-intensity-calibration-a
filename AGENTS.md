# AGENTS.md — Repository Knowledge

## Project
**qca-crsp-rank-based-entry-exit-intensity-calibration-a**

Quantitative calibration of rank-based entry/exit intensities from CRSP data,
traveling-wave PDE analysis, market growth decomposition, and particle-system validation.

---

## Module Map

| File | Purpose |
|------|---------|
| `src/synthetic_data.py` | Generate synthetic CRSP-like GBM panel; Pareto initial sizes |
| `src/data_loader.py` | Load/filter CRSP panel; compute rank quantiles and universe stats |
| `src/event_extraction.py` | Identify entrance/exit events; compute aggregate r_b, r_d |
| `src/intensity_estimation.py` | Poisson GLM + natural cubic splines (patsy cr()); AIC selection |
| `src/reaction_term.py` | f(q), f̃(q), interior zeros (Brent), endpoint slopes/half-lives |
| `src/bootstrap.py` | Parametric Poisson bootstrap; 90% percentile CIs |
| `src/diagnostics.py` | KS-like CDF discrepancy; Negative Binomial overdispersion check |
| `src/volatility.py` | Rank-binned return std; CubicSpline smooth; annualise ×√12 |
| `src/quantile_density.py` | KDE on pooled centered log-caps; quantile density g(s) |
| `src/pde_solver.py` | Implicit Euler FD solver for traveling-wave PDE; profile drift |
| `src/particle_system.py` | Rank-based interacting GBM with Bernoulli birth/death |
| `src/growth_decomposition.py` | OLS log-trend growth rates; additive decomposition identity |
| `src/portfolio_growth.py` | Diversity measure Π^p; G^p formula; ACF persistence half-life |

---

## Key Design Decisions

### patsy spline prediction (intensity_estimation.py)
`_build_cr_basis` returns `(np.ndarray, patsy.DesignInfo)`.
`_evaluate_on_grid` uses `patsy.build_design_matrices([design_info], new_data)` for
correct out-of-sample prediction (knot positions preserved).
Fallback: column-wise linear interpolation using stored `x_train` bin midpoints.
The fit result dict always includes `x_train` and `design_info` keys.

### data_loader ret column
`_aggregate_to_permco` preserves `ret` (last permno's return) when present in the
raw panel.  Required by `src/volatility.py`.

### bootstrap x_train
`poisson_bootstrap_intensity` accepts optional `birth_x_train` / `death_x_train`
(bin midpoint arrays) for the column-wise interpolation fallback in `_refit_and_evaluate`.
If not supplied, they are extracted from the binned DataFrames automatically.

### PDE solver
- Uses scipy.linalg.solve_banded (3-band) for the implicit Euler tridiagonal solve.
- Boundary conditions: w=0 at left, w=1 at right (hard-enforced each step).
- Both `w_900` and `w_1200` snapshots fall back to final state if the simulation
  horizon is shorter than 900/1200 months.

### Particle system
- Births: clone parent's post-diffusion log-cap + N(0, 0.01σ) jitter.
- Deaths: remove particles (mask with survive_mask).
- Snapshots at step_60, step_120, step_240; fall back to final state if horizon < target.

### Growth decomposition identity
  log M(t) = log ñ(t) + log X̃(t) + log S(t)
  g_total = g_nfirms + g_median + g_shape (residual ≈ 0 numerically exact via OLS slopes)

---

## Running Smoke Tests
```bash
cd /workspace/project
python -c "
import sys; sys.path.insert(0, '.')
from src.data_loader import load_crsp_panel, compute_monthly_ranks
panel = load_crsp_panel(use_synthetic=True)
panel = compute_monthly_ranks(panel)
print('Panel OK:', panel.shape)
"
```

## Dependencies
numpy, pandas, scipy, statsmodels, patsy
All available in the default environment.
