# IJCAI-26 Final Experiment Infrastructure

> **Stochastic Constraint Sampling (SCS)** test harness for reproducing paper results.

This package provides a complete, self-contained infrastructure for running the experiments in our IJCAI-26 paper on Stochastic Constraint Sampling. SCS reduces the computational cost of Gibbs sampling for combinatorial optimization by adaptively sampling constraints instead of evaluating all of them at each step.

## Table of Contents

- [Quick Start](#quick-start)
- [Package Structure](#package-structure)
- [Core Concepts](#core-concepts)
- [Running Experiments](#running-experiments)
  - [Annealing Comparison](#annealing-comparison-exact-vs-scs)
  - [ε_loc Validation](#epsilon-local-ε_loc-validation)
  - [Subset-Marginal Fidelity](#subset-marginal-fidelity)
  - [Ablation Studies](#ablation-studies)
  - [Programmatic Usage](#programmatic-usage)
- [Configuration Reference](#configuration-reference)
- [Output Formats](#output-formats)
- [Diagnostics](#diagnostics)
- [Testing](#testing)
- [Reproducibility](#reproducibility)

---

## Quick Start

### Prerequisites

```bash
# Core dependencies
pip install torch numpy scipy

# For running tests
pip install pytest
```

### Verify Installation

Run the smoke test to ensure everything is set up correctly:

```bash
cd /path/to/ijcai-26
PYTHONPATH=. python -m final.test_harness
```

Expected output:
```
Running smoke test...
Computed tau for N-Queens n=8: 0.XXXX
Violations: X.XX, Checks: XXXXX, Time: X.XXs, Constraint Time: X.XXs
Smoke test passed!
```

### Run Your First Experiment

Preview the experiment configuration without executing:

```bash
PYTHONPATH=. python -m final.evaluation.run_annealing --dry-run
```

Run a quick annealing comparison:

```bash
PYTHONPATH=. python -m final.evaluation.run_annealing \
  --instances nq-50 \
  --beta-max 2 5 \
  --seeds 3
```

---

## Package Structure

```
final/
├── __init__.py              # Public API - all exports for external use
├── constants.py             # Bang-bang schedule parameters (SOURCE OF TRUTH)
├── schedule.py              # Adaptive k(t) bang-bang schedule
├── domains.py               # Model creation + tau computation
├── test_harness.py          # Core Gibbs sampling execution engine
├── diagnostics.py           # Structural metrics (α_bar, overlap matrix)
│
├── evaluation/              # Experiment runners
│   ├── __init__.py          # Evaluation module exports
│   ├── run_annealing.py     # CLI entry point (all modes)
│   ├── annealing_config.py  # Annealing data structures + instance registry
│   ├── annealing_runner.py  # Annealing execution logic
│   ├── eps_loc_config.py    # ε_loc data structures + instance registry
│   ├── eps_loc_runner.py    # ε_loc execution logic
│   ├── subset_marginal_config.py  # Subset-marginal dataclasses + subset generators
│   ├── subset_marginal_runner.py  # Subset-marginal Gibbs chains + TV distance
│   └── run_ablations.py     # Standalone ablation studies script
│
└── tests/                   # Comprehensive test suite (~400 tests)
    ├── conftest.py          # Shared fixtures
    ├── test_constants.py    # Parameter validation
    ├── test_schedule.py     # Schedule logic tests
    ├── test_domains.py      # Domain + tau computation tests
    ├── test_test_harness.py # Core execution tests
    ├── test_diagnostics.py  # Structural metric tests
    ├── test_annealing.py    # Annealing experiment tests
    ├── test_eps_loc.py      # ε_loc experiment tests (incl. ablation modes)
    └── test_subset_marginal.py  # Subset-marginal fidelity tests
```

### Public API Summary

```python
from final import (
    # Schedule
    create_schedule_fn, get_schedule_info, ScheduleParams,

    # Domains
    create_model_and_state, get_tau, compute_tau, clear_tau_cache, TauResult,

    # Test Harness
    run_single_test, run_test_matrix, compute_exact_baselines,
    print_results_table, save_results, load_results,
    TestResult, ConfigResult,

    # Diagnostics
    compute_diagnostics, compute_alpha_bar, compute_alpha_bar_curve,
    format_diagnostics, format_diagnostics_csv, InstanceDiagnostics,

    # Constants (Schedule Parameters)
    C, E, B, CAP_MIN, FLOOR, BETA_CLIP_FACTOR,

    # Constants (Annealing Parameters)
    BETA_START, N_SWEEPS, N_PARTICLES, TEST_DOMAINS,
    BETA_MAX_PRIMARY, BETA_MAX_EXTENDED, N_SEEDS,

    # Constants (Instance & Performance)
    INSTANCE_SEED, USE_TORCH_COMPILE, PENALTY_STRENGTH,
)
```

---

## Core Concepts

### Signal Density Proxy (τ)

The signal density proxy τ characterizes how "dense" the constraint information is for a given problem:

$$\tau = \frac{s}{\Delta_{\max}}$$

Where:
- **s** = maximum constraint violations a single variable can cause (worst-case)
- **Δ_max** = maximum variable degree (constraints incident to any variable)

Higher τ indicates more constraint overlap → requires more exact evaluation.

### Dobrushin Contraction Proxy (ᾱ)

From the paper (Equation 4), the Dobrushin proxy measures worst-case coupling influence:

$$\bar{\alpha}(\beta) = \max_{i} \sum_{j \neq i} \tanh(\beta \cdot B_{i,j})$$

Where **B_ij** counts how many constraints involve both variables i and j.

- **ᾱ < 1**: Contractive regime (Gibbs sampling mixes well)
- **ᾱ ≥ 1**: Non-contractive regime (may have slow mixing)

### Local Certificate Ingredients (V(S,λ), ‖M‖_w)

For local targets (marginals on a subset **S**), the paper’s local bound uses:

- **Correlation volume**: $$V(S,\lambda)=\sum_{v}\lambda^{\mathrm{dist}_G(v,S)}$$ where **G** is the interaction graph induced by **B**.
- **Weighted Dobrushin norm**: $$\|M\|_{w}=\max_i\sum_{j\neq i} c_{ij}\frac{w_j}{w_i}$$ with $$w_v=\lambda^{\mathrm{dist}_G(v,S)}$$ and the computable upper bound $$c_{ij}\le \tanh(\beta B_{ij}).$$

In `subset_marginal` runs, we compute these ingredients once per `(instance, beta, subset)` (not per seed/k) and store them in the output JSONL (see `lambda_value`, `correlation_volume`, `weighted_dobrushin_norm`, `local_bound_prefactor`).

### Adaptive Schedule k(t)

SCS uses a bang-bang schedule that switches from exploration (k=1) to refinement (k=Δ):

$$k(t) = \begin{cases}
1 & \text{if } t < t_{\text{switch}} \\
\Delta_i & \text{if } t \geq t_{\text{switch}}
\end{cases}$$

The switch point is computed as:

$$t_{\text{switch}} = 1 - \text{exact\_frac}$$

Where:

$$\text{exact\_frac} = \max\left(\text{FLOOR},\ \min\left(\text{cap},\ B \cdot \left(\frac{\beta_{\max}}{C \cdot \tau}\right)^E\right)\right)$$

$$\text{cap} = \text{CAP\_MIN} + (1 - \text{CAP\_MIN}) \cdot (1 - \tau)$$

### Quality and Cost Metrics

- **Quality Parity (Variance-Based)**: Pass if |V_SCS - V_exact| ≤ 2σ_exact
  - Uses per-particle variance from exact Gibbs sampling to determine acceptable noise band
  - SCS is considered "at parity" if its mean violations fall within 2 standard deviations of exact
  - This is more statistically principled than a fixed ratio threshold, as it accounts for inherent MCMC sampling variance

- **Quality Margin** = V_SCS - V_exact (absolute difference in mean violations)
  - Positive: SCS has more violations than exact
  - Negative: SCS has fewer violations than exact
  - Zero: Perfect parity

- **Cost Ratio** = constraint_checks_SCS / constraint_checks_exact
  - Target: < 1.0 (computational savings)

---

## Running Experiments

### Annealing Comparison (Exact vs SCS)

Compare exact Gibbs sampling against SCS on large instances.

#### Basic Usage

```bash
# Run all instances with defaults (4 instances × 4 betas × 20 seeds × 2 schedules = 640 runs)
PYTHONPATH=. python -m final.evaluation.run_annealing

# Specific instances
PYTHONPATH=. python -m final.evaluation.run_annealing \
  --instances gc-100 nq-50 sat-100

# Custom beta values and seeds
PYTHONPATH=. python -m final.evaluation.run_annealing \
  --instances gc-100 nq-50 \
  --beta-max 2 5 10 20 \
  --seeds 10

# Use GPU acceleration
PYTHONPATH=. python -m final.evaluation.run_annealing --device cuda

# Skip JIT warmup (faster start, slower first runs)
PYTHONPATH=. python -m final.evaluation.run_annealing --no-warmup
```

#### Available Instances (Annealing)

| Key | Domain | Size | Parameters | Description |
|-----|--------|------|------------|-------------|
| `gc-100` | Graph Coloring | n=100 | q=3, p=0.15 | 100-node Erdős-Rényi graph, 3 colors |
| `sat-100` | 3-SAT | n=100 | α=3.0 | 100 variables, ~300 clauses |
| `sudoku-9` | Sudoku | n=3 | - | 9×9 Sudoku grid |
| `nq-50` | N-Queens | n=50 | - | 50×50 board |

#### Summarize Existing Results

```bash
PYTHONPATH=. python -m final.evaluation.run_annealing \
  --summarize-only results/final_annealing/anneal_raw.jsonl
```

---

### Epsilon-Local (ε_loc) Validation

Validate H1 (contraction) and H2 (redundancy) hypotheses on smaller instances.

#### Basic Usage

```bash
# Run H1/H2 validation with defaults
PYTHONPATH=. python -m final.evaluation.run_annealing --mode eps_loc

# Custom instances and parameters
PYTHONPATH=. python -m final.evaluation.run_annealing --mode eps_loc \
  --instances gc-50 sat-40 nq-20 \
  --betas 2 5 10 \
  --k-fractions 0.1 0.2 0.5 1.0

# More Monte Carlo samples for tighter estimates
PYTHONPATH=. python -m final.evaluation.run_annealing --mode eps_loc \
  --n-minibatches 200 \
  --n-contexts 100
```

#### Available Instances (ε_loc)

| Key | Domain | Size | Parameters | Description |
|-----|--------|------|------------|-------------|
| `gc-50` | Graph Coloring | n=50 | q=3, p=0.15 | 50-node graph, 3 colors |
| `sat-40` | 3-SAT | n=40 | α=3.0 | 40 variables |
| `nq-20` | N-Queens | n=20 | - | 20×20 board |
| `sudoku-4` | Sudoku | n=2 | - | 4×4 grid |
| `sudoku-9` | Sudoku | n=3 | - | 9×9 grid |

#### CLI Parameters (ε_loc mode)

| Parameter | Default | Description |
|-----------|---------|-------------|
| `--betas` | 1.0 2.0 5.0 10.0 | Inverse temperatures (H1: 1,2,10 + H2: 5) |
| `--k-fractions` | 0.01...1.0 (20 values) | k/Δ ratios (see `eps_loc_config.K_FRACTIONS`) |
| `--n-minibatches` | 100 | MC samples for integrated conditional |
| `--n-contexts` | 50 | Reference states from Gibbs chain |
| `--n-vars-per-context` | 10 | Variables sampled per context |
| `--seed` | 42 | Random seed |

---

### Subset-Marginal Fidelity

Measure multi-sweep marginal fidelity on canonical subsets S by comparing empirical marginals from exact Gibbs chains vs SCS chains.

#### Basic Usage

```bash
# Run subset-marginal experiments
PYTHONPATH=. python -m final.evaluation.run_annealing --mode subset_marginal

# Custom instances and parameters
PYTHONPATH=. python -m final.evaluation.run_annealing --mode subset_marginal \
  --instances sudoku-9 gc-50 sat-40 \
  --betas 2.0 5.0 \
  --k-fractions 0.1 0.3 0.5

# More sweeps for better marginal estimates
PYTHONPATH=. python -m final.evaluation.run_annealing --mode subset_marginal \
  --sm-n-sweeps 1000 \
  --sm-n-burnin 200 \
  --sm-n-samples 400
```

#### Regime I (Contractive) Mode

To validate theory in the contractive regime (ᾱ < 1), use `--regime-i` to compute per-instance betas:

```bash
# Run with contractive regime betas (linear_alpha spacing)
PYTHONPATH=. python -m final.evaluation.run_annealing --mode subset_marginal --regime-i

# Different spacing schemes
PYTHONPATH=. python -m final.evaluation.run_annealing --mode subset_marginal \
  --regime-i --regime-i-spacing geometric_beta

PYTHONPATH=. python -m final.evaluation.run_annealing --mode subset_marginal \
  --regime-i --regime-i-spacing dense_critical

# Dry run to preview computed betas
PYTHONPATH=. python -m final.evaluation.run_annealing --mode subset_marginal --regime-i --dry-run
```

| Spacing Scheme | Description |
|----------------|-------------|
| `linear_alpha` | Uniform ᾱ coverage [0.1, ..., 0.95] (default) |
| `geometric_beta` | Geometric in β (more low-β samples) |
| `dense_critical` | Dense near ᾱ=1 [0.5, ..., 0.99] |
| `all` | Combine all schemes (~26 unique betas) |

#### Canonical Subsets by Domain

| Domain | Subset Type | Size | Description |
|--------|-------------|------|-------------|
| Sudoku (n=3) | row, column, box | 9 cells each | 27 total subsets |
| Graph Coloring | neighborhood | variable | Node + neighbors (top 10 by degree) |
| 3-SAT | clause_block | 3+ vars | Variables in same clause (top 10) |
| N-Queens | row_band | 10×n cells | Consecutive row bands |

#### CLI Parameters (subset_marginal mode)

| Parameter | Default | Description |
|-----------|---------|-------------|
| `--sm-n-sweeps` | 500 | Total Gibbs sweeps per chain |
| `--sm-n-burnin` | 100 | Burn-in sweeps before collecting |
| `--sm-n-samples` | 200 | Post-burn-in samples to collect |
| `--sm-sample-spacing` | 2 | Sweeps between samples |
| `--sm-seeds` | 5 | Random seeds per configuration |
| `--sm-max-subsets` | 10 | Max subsets per instance |

#### Output

Results are saved to `subset_marginal_raw.jsonl` with fields including:
- `tv_distance`: ||π_S(exact) - π̃_S(scs)||_TV
- `n_unique_configs_exact`, `n_unique_configs_scs`: Unique configurations seen
- `overlap_fraction`: Fraction of configs in both chains
- `subset_type`, `subset_id`, `subset_indices`: Subset identification
- `lambda_value`, `correlation_volume`, `weighted_dobrushin_norm`: local-bound ingredients (paper’s local certificate)
- `local_bound_prefactor`: $$\frac{2V(S,\lambda)}{1-\|M\|_w}$$ when `weighted_dobrushin_norm < 1` (else null)

---

### Ablation Studies

Evaluate the impact of sampling strategies: with/without replacement and shared/per-candidate minibatching.

#### Basic Usage

```bash
# Run ablation experiments (standalone script)
PYTHONPATH=. python -m final.evaluation.run_ablations

# Custom configuration
PYTHONPATH=. python -m final.evaluation.run_ablations \
  --instances gc-50 sat-40 \
  --betas 2.0 5.0 \
  --k-fractions 0.1 0.3 0.5 1.0 \
  --modes wor_shared wr_shared wor_per_candidate \
  --seeds 25

# Use GPU
PYTHONPATH=. python -m final.evaluation.run_ablations --device cuda
```

#### Ablation Modes

| Mode | with_replacement | minibatch_sharing | Description |
|------|------------------|-------------------|-------------|
| `wor_shared` | False | shared | Current default (baseline) |
| `wr_shared` | True | shared | Matches theory assumption |
| `wor_per_candidate` | False | per_candidate | Higher compute, lower variance |
| `wr_per_candidate` | True | per_candidate | Full factorial comparison |

#### CLI Parameters (run_ablations.py)

| Parameter | Default | Description |
|-----------|---------|-------------|
| `--instances` | gc-50 sat-40 | Instance keys to evaluate |
| `--betas` | 2.0 5.0 | Inverse temperatures |
| `--k-fractions` | 0.1 0.3 0.5 1.0 | k/Δ ratios to test |
| `--modes` | wor_shared wr_shared wor_per_candidate | Ablation modes |
| `--seeds` | 25 | Random seeds per config |
| `--n-minibatches` | 100 | MC samples for ε_loc |
| `--n-contexts` | 50 | Reference states |
| `--device` | cpu | PyTorch device |

#### Output

Results extend the standard ε_loc format with additional fields:
- `replacement_mode`: "wr" or "wor"
- `minibatch_mode`: "shared" or "per_candidate"

---

### Programmatic Usage

For custom experiments or integration into larger pipelines:

```python
from final import (
    create_schedule_fn, run_single_test, get_tau,
    compute_exact_baselines, run_test_matrix, print_results_table,
    get_schedule_info,
)

# ============================================================
# Example 1: Single Test Run
# ============================================================

# 1. Compute tau for the domain
tau = get_tau("nqueens", n=15)
print(f"τ = {tau:.4f}")

# 2. Create adaptive schedule
schedule_fn = create_schedule_fn(tau=tau, beta_max=10.0)

# 3. Inspect schedule parameters
info = get_schedule_info(tau=tau, beta_max=10.0)
print(f"t_switch = {info['t_switch']:.3f}")
print(f"Expected savings: {info['expected_savings']:.1f}%")

# 4. Run single test
violations, checks, time_sec, time_constraint_sec = run_single_test(
    domain="nqueens",
    n=15,
    tau=tau,
    beta_max=10.0,
    schedule_fn=schedule_fn,
    n_sweeps=300,      # Gibbs sweeps
    n_particles=32,    # Parallel chains
    device="cpu",
    seed=0,
)

print(f"Violations: {violations:.2f}")
print(f"Constraint checks: {checks}")
print(f"Time: {time_sec:.2f}s")

# ============================================================
# Example 2: Full Test Matrix with Baselines
# ============================================================

# Compute exact baselines first
beta_values = [2, 5, 10]
baselines = compute_exact_baselines(beta_max_values=beta_values, n_seeds=5)

# Run SCS schedule against baselines
tau = get_tau("nqueens", 15)
schedule_fn = create_schedule_fn(tau=tau, beta_max=10.0)

results = run_test_matrix(
    schedule_fn=schedule_fn,
    beta_max_values=beta_values,
    n_seeds=5,
    exact_baselines=baselines,
)

# Display results
print_results_table(results, title="SCS vs Exact")

# ============================================================
# Example 3: Custom Schedule Function
# ============================================================

# Always-exact schedule (baseline)
def exact_schedule(t: float, delta: int) -> int:
    return delta  # Always use all constraints

# Always-stochastic schedule (k=1 always)
def minimal_schedule(t: float, delta: int) -> int:
    return 1  # Always sample just 1 constraint

# Hybrid: exact for high-degree variables only
def hybrid_schedule(t: float, delta: int) -> int:
    if delta > 10:
        return delta  # Exact for complex variables
    return max(1, delta // 2)  # Stochastic otherwise
```

---

## Configuration Reference

### Schedule Parameters

These are the validated bang-bang schedule constants from `constants.py`:

| Parameter | Value | Formula Role | Description |
|-----------|-------|--------------|-------------|
| `C` | 5.0 | β_safe = C × τ | Safe beta threshold coefficient |
| `E` | 2 | Exponent in exact_frac | Controls schedule aggressiveness |
| `B` | 0.045 | Base coefficient | Multiplier for exact_frac |
| `CAP_MIN` | 0.28 | Minimum cap value | Prevents excessive exact phase for high-τ |
| `FLOOR` | 0.20 | Minimum exact_frac | Ensures minimum exact phase |
| `BETA_CLIP_FACTOR` | 0.8 | β_clip = factor × C × τ | Clips beta during stochastic phase |

### Annealing Parameters

| Parameter | Value | Description |
|-----------|-------|-------------|
| `BETA_START` | 0.1 | Initial inverse temperature |
| `N_SWEEPS` | 300 | Gibbs sampling sweeps per run |
| `N_PARTICLES` | 32 | Parallel Markov chains (batch size) |
| `INSTANCE_SEED` | 42 | Fixed seed for instance generation |
| `SIGMA_MULTIPLIER` | 2.0 | Pass if \|margin\| ≤ σ × this |

### Test Domain Defaults

| Domain | Size (n) | Parameters | τ (typical) |
|--------|----------|------------|-------------|
| N-Queens | 15 | - | ~0.56 |
| 3-SAT | 30 | α=3.0 | ~0.30 |
| Graph Coloring | 30 | q=3, p=0.15 | ~0.26-0.33 |
| Sudoku | 3 (9×9) | - | ~0.66 |

---

## Output Formats

### Annealing Results (JSONL)

Each line in the output file is a JSON object:

```json
{
  "instance_label": "GC-100",
  "domain": "gc",
  "n": 100,
  "beta_max": 5.0,
  "seed": 0,
  "schedule_type": "scs",
  "final_violations": 2.5,
  "total_constraint_checks": 45000,
  "time_sec": 12.34,
  "time_constraint_checks_sec": 0.000274,
  "tau": 0.26,
  "t_switch": 0.72,
  "timestamp": "2025-12-31T11:30:00"
}
```

| Field | Type | Description |
|-------|------|-------------|
| `schedule_type` | "exact" \| "scs" | Which schedule was used |
| `final_violations` | float | Constraint violations at end |
| `total_constraint_checks` | int | Work performed |
| `tau` | float | Signal density proxy |
| `t_switch` | float \| null | SCS switch point (null for exact) |

### ε_loc Results (JSONL)

```json
{
  "instance_label": "GC-50",
  "domain": "gc",
  "n": 50,
  "beta": 5.0,
  "k_fraction": 0.1,
  "eps_loc_mean": 0.0234,
  "eps_loc_std": 0.0145,
  "eps_loc_p95": 0.0562,
  "eps_loc_max": 0.0891,
  "sigma_i2_mean": 0.0412,
  "sigma_i2_max": 0.128,
  "delta_max": 8,
  "alpha_bar": 0.85,
  "tau": 0.26,
  "replica_multiplier": 10.0,
  "constraint_savings_ratio": 0.9,
  "throughput_gain_percent": 900.0,
  "n_contexts": 50,
  "n_variables_per_context": 10,
  "n_minibatches": 100,
  "timestamp": "2025-12-31T11:30:00"
}
```

| Field | Type | Description |
|-------|------|-------------|
| `eps_loc_*` | float | TV distance statistics (mean, std, p95, max) |
| `sigma_i2_*` | float | Redundancy proxy statistics |
| `alpha_bar` | float | Dobrushin proxy at this beta |
| `replica_multiplier` | float | Theoretical speedup factor |
| `constraint_savings_ratio` | float | Fraction of checks saved |

### Subset-Marginal Results (JSONL)

```json
{
  "instance_label": "SDK-9x9",
  "domain": "sudoku",
  "n": 3,
  "beta": 5.0,
  "k_fraction": 0.2,
  "seed": 0,
  "subset_type": "row",
  "subset_id": 0,
  "subset_size": 9,
  "subset_indices": [0, 1, 2, 3, 4, 5, 6, 7, 8],
  "tv_distance": 0.0312,
  "n_unique_configs_exact": 47,
  "n_unique_configs_scs": 52,
  "overlap_fraction": 0.85,
  "n_sweeps": 500,
  "n_burnin": 100,
  "n_samples": 200,
  "sample_spacing": 2,
  "delta_max": 180,
  "alpha_bar": 2.1,
  "lambda_value": 0.7,
  "correlation_volume": 17.3,
  "weighted_dobrushin_norm": 0.92,
  "local_bound_prefactor": 432.5,
  "timestamp": "2025-12-31T11:30:00"
}
```

| Field | Type | Description |
|-------|------|-------------|
| `tv_distance` | float | TV distance between exact and SCS marginals |
| `subset_type` | str | Category: "row", "column", "box", "neighborhood", etc. |
| `subset_id` | int \| str | Identifier within category |
| `subset_indices` | list[int] | Variable indices in subset S |
| `n_unique_configs_*` | int | Unique configurations seen in samples |
| `overlap_fraction` | float | Fraction of configs in both chains |
| `lambda_value` | float \| null | Selected λ ∈ (0,1) used to compute local certificate ingredients |
| `correlation_volume` | float \| null | Correlation volume V(S,λ) from the interaction graph |
| `weighted_dobrushin_norm` | float \| null | Upper bound on ‖M‖_w via tanh(β·B_ij) |
| `local_bound_prefactor` | float \| null | 2V(S,λ)/(1-‖M‖_w) if `weighted_dobrushin_norm < 1`, else null |

---

## Diagnostics

Compute structural metrics for understanding problem difficulty:

```python
from final import (
    compute_diagnostics, compute_alpha_bar, compute_alpha_bar_curve,
    format_diagnostics, format_diagnostics_csv
)

# Full diagnostics for an instance
diag = compute_diagnostics("nqueens", n=15)
print(format_diagnostics(diag))

# Output:
# ============================================================
# Instance Diagnostics: nqueens n=15
# ============================================================
# Dimensions: 225 Gibbs vars, 225 Potts vars, 570 constraints
# Variable Degrees: max=38, min=22, mean=25.33
# Overlap Matrix: B_max=4, B_mean=0.45, B_nnz=1230
# Dobrushin Proxy:
#   ᾱ(1.0) = 0.82  ᾱ(2.0) = 1.45  ᾱ(5.0) = 2.89  ᾱ(10.0) = 3.12
# Critical Beta: β* = 1.23
# Signal Density: τ = 0.5556
# ============================================================

# Quick α_bar check at specific beta
alpha_bar = compute_alpha_bar("nqueens", beta=5.0, n=15)
regime = "contractive" if alpha_bar < 1.0 else "non-contractive"
print(f"ᾱ(5.0) = {alpha_bar:.4f} → {regime}")

# Compute α_bar curve efficiently (single B matrix computation)
betas = [0.5, 1.0, 2.0, 5.0, 10.0]
curve = compute_alpha_bar_curve("nqueens", betas, n=15)
for beta, alpha in curve.items():
    print(f"ᾱ({beta}) = {alpha:.4f}")

# CSV output for batch analysis
csv_line = format_diagnostics_csv(diag)
```

---

## Testing

### Run All Tests

```bash
PYTHONPATH=. python -m pytest final/tests/ -v
```

### Run Specific Test Modules

```bash
# Schedule logic
PYTHONPATH=. python -m pytest final/tests/test_schedule.py -v

# Domain and tau computation
PYTHONPATH=. python -m pytest final/tests/test_domains.py -v

# Core test harness
PYTHONPATH=. python -m pytest final/tests/test_test_harness.py -v

# Diagnostics
PYTHONPATH=. python -m pytest final/tests/test_diagnostics.py -v

# Annealing experiments
PYTHONPATH=. python -m pytest final/tests/test_annealing.py -v

# ε_loc experiments (includes ablation mode tests)
PYTHONPATH=. python -m pytest final/tests/test_eps_loc.py -v

# Subset-marginal fidelity
PYTHONPATH=. python -m pytest final/tests/test_subset_marginal.py -v
```

### Test Coverage by Module

| Module | Test File | Coverage Focus |
|--------|-----------|----------------|
| `constants.py` | `test_constants.py` | Parameter bounds, consistency |
| `schedule.py` | `test_schedule.py` | Schedule creation, t_switch, edge cases |
| `domains.py` | `test_domains.py` | Tau computation, model creation |
| `test_harness.py` | `test_test_harness.py` | Single test, matrix, baselines |
| `diagnostics.py` | `test_diagnostics.py` | α_bar, overlap matrix, formatting |
| `evaluation/annealing_*` | `test_annealing.py` | Annealing runners, configs, I/O |
| `evaluation/eps_loc_*` | `test_eps_loc.py` | ε_loc runners, ablation modes |
| `evaluation/subset_marginal_*` | `test_subset_marginal.py` | Gibbs chains, marginals, TV distance |

---

## Reproducibility

### Deterministic Instance Generation

All random instances use `INSTANCE_SEED = 42` for deterministic generation:

```python
from final.constants import INSTANCE_SEED

# Same seed used for:
# - 3-SAT clause generation
# - Erdős-Rényi graph generation
# - Sudoku puzzle generation
```

### Tau Caching

Tau values are cached after first computation:

```python
from final import get_tau, clear_tau_cache

# First call computes and caches
tau1 = get_tau("nqueens", 15)

# Second call returns cached value (no recomputation)
tau2 = get_tau("nqueens", 15)
assert tau1 == tau2

# Clear cache if needed (e.g., for testing)
clear_tau_cache()
```

### Experiment Reproducibility Checklist

1. **Same Python environment**: torch, numpy, scipy versions
2. **Same device**: CPU vs CUDA may have numerical differences
3. **Same seed**: Pass `seed` parameter to experiment runners
4. **Same constants**: All parameters from `constants.py`
5. **Same PYTHONPATH**: Run from repository root

### CUDA Determinism (Optional)

By default, CUDA is configured for **performance mode** which uses non-deterministic algorithms (cuDNN autotuning). Results are *statistically reproducible* (same distribution) but not *bitwise reproducible* (exact same values).

For **full bitwise reproducibility** on CUDA (at ~10-15% performance cost):

#### 1. Set Environment Variables

```bash
# Required for CUBLAS determinism
export CUBLAS_WORKSPACE_CONFIG=:16:8

# Optional: Control Python hash randomization
export PYTHONHASHSEED=42
```

#### 2. Enable Deterministic Mode in Code

```python
from shared.device_manager import configure_cuda_optimizations

# Call ONCE at program startup, AFTER device selection
configure_cuda_optimizations(enable_deterministic=True)
```

Or directly:

```python
import torch
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
torch.use_deterministic_algorithms(True)
```

#### 3. Full Example Script

```bash
#!/bin/bash
export CUBLAS_WORKSPACE_CONFIG=:16:8
export PYTHONHASHSEED=42

PYTHONPATH=. python -c "
from shared.device_manager import get_default_device, configure_cuda_optimizations
device = get_default_device()
configure_cuda_optimizations(enable_deterministic=True, force=True)
print('Deterministic CUDA configured')
"
```

#### When to Use Deterministic Mode

| Use Case | Recommended Mode |
|----------|------------------|
| Production experiments | Performance (default) |
| Debugging non-reproducible results | Deterministic |
| Exact replication of published results | Deterministic |
| CI/CD test suites | Either (document choice) |
| Hyperparameter search | Performance |

#### Determinism by Device Type

| Device | Determinism Status |
|--------|-------------------|
| CPU | ✓ Always deterministic with proper seeding |
| MPS (Apple Silicon) | ✓ Generally deterministic (some ops may vary) |
| CUDA (default) | ⚠️ Non-deterministic (performance mode) |
| CUDA (with `enable_deterministic=True`) | ✓ Deterministic (requires env var) |

### Resuming Interrupted Experiments

Both annealing and ε_loc runners support resumability:

```bash
# If interrupted, re-running with same output file skips completed runs
PYTHONPATH=. python -m final.evaluation.run_annealing \
  --output-file results/final_annealing/anneal_raw.jsonl
# Only incomplete (instance, beta, seed, schedule_type) tuples are executed
```

### Bang-Bang Schedule Validation

All constants in this package were validated through grid search optimization:

- **Process**: Grid search over schedule parameters (B, C, E, CAP_MIN, FLOOR)
- **Validation criteria**: Variance-based quality parity (|margin| ≤ 2σ) across all domains and betas
- **Result**: Constants in `constants.py` represent the validated bang-bang schedule configuration

---

## License

See the main repository LICENSE file.

## Citation

If you use this code, please cite our IJCAI-26 paper:

```bibtex
@inproceedings{scs2026,
  title={Stochastic Constraint Sampling for Combinatorial Optimization},
  author={...},
  booktitle={Proceedings of IJCAI-26},
  year={2026}
}
```
