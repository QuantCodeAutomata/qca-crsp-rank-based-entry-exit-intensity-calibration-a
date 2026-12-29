# qca-crsp-rank-based-entry-exit-intensity-calibration-a

Quantitative calibration of rank-based firm entry and exit intensities from CRSP monthly data,
traveling-wave PDE analysis of the capital distribution, market growth decomposition, and
finite particle-system validation.

---

## Overview

This project implements a complete pipeline for studying the long-run equilibrium of the
US equity market through the lens of rank-based interacting particle systems.  Firms are
modeled as particles whose log market capitalisation follows a stochastic differential
equation; their rank in the cross-sectional distribution determines birth (entry) and death
(exit) intensities.  Under mild regularity conditions the empirical CDF converges to a
traveling-wave solution of a nonlinear Fokker–Planck PDE, whose wave speed and profile are
entirely determined by the estimated intensities.

---

## Experiments

### Experiment 1 — CRSP Rank-Based Entry/Exit Intensity Calibration

**Directory:** `exp/exp1_intensity_calibration/`

Calibrate the rank-dependent entry intensity λ_b(q) and exit intensity λ_d(q) from
CRSP monthly data (1975–2024).

**Steps:**
1. Load CRSP monthly panel; filter to ordinary common shares (shrcd ∈ {10,11}) on major
   exchanges (exchcd ∈ {1,2,3}); aggregate to permco-month by summing market caps across
   share classes.
2. Assign each firm-month a rank quantile q ∈ (0,1] where q=1 is the largest firm.
3. Extract entrance events (first appearance of each permco) and exit events (using CRSP
   delisting codes: 200–299 mergers, 400–499 liquidations, 500–599 dropped; 300–399
   excluded as reorganizations).
4. Bin events by rank quantile into 100 equal-width bins.
5. Fit Poisson GLM with natural cubic spline basis (AIC-selected degrees of freedom from
   4–8) separately for births and deaths.
6. Scale fitted shape to match aggregate rates r_b, r_d (total events / total firm-months).
7. Quantify uncertainty via parametric Poisson bootstrap (1 000 replicates).

**Key outputs:** `results/lambda_b.npy`, `results/lambda_d.npy`, `results/bootstrap_ci.pkl`

---

### Experiment 2 — Traveling-Wave PDE Analysis

**Directory:** `exp/exp2_traveling_wave/`

Characterise the long-run equilibrium of the rank distribution as a traveling wave.

**Steps:**
1. Construct the net-flow function f(q) = ∫₀^q [λ_b(r) − λ_d(r)] dr.
2. Compute the tilted reaction term f̃(q) = f(q) − q·f(1), which satisfies f̃(0)=f̃(1)=0.
3. Locate the interior zero q* of f̃ (the equilibrium rank) and verify bistability:
   f̃ < 0 below q*, f̃ > 0 above q*.
4. Estimate endpoint slopes f̃′(0) and f̃′(1); compute rank-reversion half-lives.
5. Solve the traveling-wave PDE:
      ∂w/∂t = (σ²/2) ∂²w/∂y² − μ̃ ∂w/∂y + f̃(w)
   using implicit Euler finite differences on a domain wide enough to avoid boundary
   contamination (6σ√T beyond initial support).
6. Verify convergence of the profile: compute sup-norm difference between snapshots at
   t = 900 months and t = 1200 months.
7. Extract synthetic capital distribution from the final wave profile.

**Key outputs:** `results/wave_profile.npy`, `results/q_star.txt`

---

### Experiment 3 — Market Growth Decomposition

**Directory:** `exp/exp3_growth_decomposition/`

Decompose total market capitalisation growth into structural components.

The identity:

    log M(t) = log ñ(t) + log X̃(t) + log S(t)

decomposes log total market cap into:
- **Translation** (`g_median`): growth of the median firm log-cap, i.e. the wave speed.
- **Firm-count** (`g_nfirms`): growth in the number of listed firms.
- **Shape** (`g_shape`): deformation of the cross-sectional distribution (mean/median ratio).

**Steps:**
1. Compute monthly aggregates: n_firms, total_mktcap, median_mktcap, mean_mktcap.
2. Estimate annualised growth rates by OLS trend on log series.
3. Verify the additive decomposition identity (residual < 0.1 pp/yr).
4. Compute decade-by-decade decomposition from the 1930s through the 2020s.

**Key outputs:** `results/growth_decomposition.csv`, `results/decade_decomposition.csv`

---

### Experiment 4 — Particle System Validation

**Directory:** `exp/exp4_particle_validation/`

Validate the mean-field PDE limit against finite-N Monte Carlo particle simulations.

**Steps:**
1. Initialize N ∈ {200, 500, 2000} particles from the empirical 1975 log-cap distribution.
2. Run particle system for 1 200 months (100 years):
   - Each step Δt = 0.05 month:
     - Compute rank percentiles q_i.
     - Diffuse: Y_i += μ̃·Δt + σ·√Δt·Z_i.
     - Birth: clone particle i with probability λ_b(q_i)·Δt.
     - Death: remove particle i with probability λ_d(q_i)·Δt.
3. Compute empirical CDF at snapshots (t = 60, 120, 240 months).
4. Compare against PDE solution via sup-norm: ‖F_N − w‖_∞.
5. Verify O(1/√N) convergence rate across particle counts.

**Key outputs:** `results/particle_sup_norms.csv`, `results/cdf_comparison.png`

---

## Repository Structure

```
qca-crsp-rank-based-entry-exit-intensity-calibration-a/
├── data/
│   └── README.md            # CRSP data acquisition instructions
├── src/
│   ├── __init__.py
│   ├── synthetic_data.py    # Synthetic CRSP-like panel generator
│   ├── data_loader.py       # CRSP loading + rank computation
│   ├── event_extraction.py  # Entry/exit event identification
│   ├── intensity_estimation.py  # Poisson spline GLM
│   ├── reaction_term.py     # f(q) and f̃(q) construction
│   ├── bootstrap.py         # Parametric Poisson bootstrap
│   ├── diagnostics.py       # Goodness-of-fit diagnostics
│   ├── volatility.py        # Rank-dependent σ(q) estimation
│   ├── quantile_density.py  # Cross-sectional quantile density g(s)
│   ├── pde_solver.py        # Implicit Euler traveling-wave PDE
│   ├── particle_system.py   # Finite-N Monte Carlo simulation
│   ├── growth_decomposition.py  # Market growth decomposition
│   └── portfolio_growth.py  # Diversity-weighted portfolio formulas
├── exp/
│   ├── exp1_intensity_calibration/
│   ├── exp2_traveling_wave/
│   ├── exp3_growth_decomposition/
│   └── exp4_particle_validation/
├── tests/
├── results/
├── .gitignore
└── README.md
```

---

## Dependencies

```
numpy >= 1.24
pandas >= 2.0
scipy >= 1.11
statsmodels >= 0.14
patsy >= 0.5
matplotlib >= 3.7
seaborn >= 0.12
```

Install with:
```bash
pip install numpy pandas scipy statsmodels patsy matplotlib seaborn
```

Optional (WRDS access):
```bash
pip install wrds
```

---

## Quick Start (Synthetic Data)

```python
from src.data_loader import load_crsp_panel, compute_monthly_ranks
from src.event_extraction import extract_entrances, extract_exits, compute_event_rates
from src.intensity_estimation import estimate_intensities
from src.reaction_term import compute_f, compute_tilde_f, find_interior_zeros

panel = load_crsp_panel(use_synthetic=True)
panel = compute_monthly_ranks(panel)

entrances = extract_entrances(panel)
exits      = extract_exits(panel)
rates      = compute_event_rates(entrances, exits, panel)

result     = estimate_intensities(entrances, exits, panel)
f          = compute_f(result['q_grid'], result['lambda_b'], result['lambda_d'])
tilde_f    = compute_tilde_f(result['q_grid'], f)
zeros      = find_interior_zeros(result['q_grid'], tilde_f)
print(f"Equilibrium rank q* = {zeros}")
```

---

## References

- Fernholz, E. R. (2002). *Stochastic Portfolio Theory*. Springer.
- Bass, R. F., & Perkins, E. (2002). Degenerate stochastic differential equations with Hölder
  continuous coefficients and super-Markov chains. *Trans. Amer. Math. Soc.*
- Shkolnikov, M. (2012). Large systems of diffusions interacting through their ranks.
  *Stochastic Processes and their Applications*.
- Jourdain, B., & Reygner, J. (2013). Propagation of chaos for rank-based interacting diffusions.
  *ALEA — Lat. Am. J. Probab. Math. Stat.*

---

<!-- qca-links:start -->
**Verdict:** partially reproduced ([full report](https://qca.limex.pro/file/01a046f5-121f-7f01-95ca-a8893efdef41--traveling-waves-in-equity-markets-with-rank-based-entry-and-exit)) · **Paper:** [arXiv:2608.27156](https://arxiv.org/abs/2608.27156v1) · **More:** [Quant Finance Papers with Code](https://github.com/QuantCodeAutomata/quant-finance-papers-with-code)
<!-- qca-links:end -->

Generated by [QuantCode Automata](https://qca.limex.pro).
