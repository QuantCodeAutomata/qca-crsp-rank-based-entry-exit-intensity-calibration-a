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

---

## Experiment Scripts (`exp/`)

| Script | Description |
|--------|-------------|
| `exp_1_intensity_calibration.py` | CRSP rank-based entry/exit intensity calibration, bistability, bootstrap |
| `exp_2_traveling_wave.py` | 6-variant PDE wave solutions, capital distribution, drift recovery |
| `exp_3_growth_decomposition.py` | Full-century growth decomposition, portfolio growth, diversity boundary |
| `exp_4_particle_system.py` | N-particle system vs PDE sup-norm errors, scaling sweep |

All scripts accept `use_synthetic=True` for fully self-contained runs without CRSP data.
Runtime-critical defaults: `n_bootstrap=200`, `n_months_pde=1200`, `n_particles=1000`.
Reduce those for quick smoke tests.

### Calling convention
```bash
cd /workspace/project
python -c "from exp.exp_1_intensity_calibration import run_exp1; run_exp1(use_synthetic=True, n_bootstrap=5)"
```

---

## Test Suite (`tests/`)

37 unit tests across 7 modules, all green (`pytest tests/ -v`).

| File | Covers |
|------|--------|
| `test_data_loader.py` | Column presence, positivity, rank ranges |
| `test_event_extraction.py` | Event rank validity, rate reasonableness, no-duplicate entrances |
| `test_intensity_estimation.py` | Bin counts/midpoints, integral-to-rate identity, non-negativity |
| `test_reaction_term.py` | f(0)=0, endpoint near-zero, bistable slopes/halflives, verify_bistability |
| `test_pde_solver.py` | Domain extension, monotonicity, boundary conditions, drift, capital weights |
| `test_particle_system.py` | Particle count, CDF monotonicity/bounds, sim runs, sup-norm |
| `test_growth_decomposition.py` | Aggregate columns, positivity, decomposition identity, OLS rate recovery |

### reaction_term test notes
- `verify_bistability` keys are `boundary_zero_bottom` / `boundary_zero_top` (not `tilde_f_zero_at_0/1`).
- Endpoint tolerances use 1e-4 (not 1e-10) because q_grid spans [0.005, 0.995] not [0,1].
- Bistable test uses `A = 0.01 > 0` (positive A gives negative endpoint slopes).

---

## Bug Fixed

### `src/pde_solver.py` — `solve_pde_rank_dependent` (line ~267)
**Original bug**: diffusivity arrays `a_lower` and `a_upper` had shape mismatch `(n-3,)` vs `(n-2,)`.
The intermediate `D_left = concat([[D_right[0]], D_right[:-1]])` produced shape `(n-1,)` not `(n,)`,
so `D_left[1:-1]` had `n-3` elements instead of `n-2`.

**Fix**: replaced the two-vector construction with the direct slice idiom:
```python
D_right = 0.5 * (sig2_half[:-1] + sig2_half[1:])   # shape (n-1,)
a_lower = D_right[:-1] / dy**2                       # left-face  (n-2,) ✓
a_upper = D_right[1:]  / dy**2                       # right-face (n-2,) ✓
```

---

## Dependencies
numpy, pandas, scipy, statsmodels, patsy, matplotlib
All available in the default environment.
