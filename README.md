# Stochastic Constraint Sampling (SCS)

> Experiment infrastructure for reproducing the results of the manuscript
> **"Stochastic Constraint Sampling for Energy-Based Constraint Satisfaction Problems: A Two-Stage Analysis"**.

**Authors:** Nicolas Schuler, Vincenzo Scotti, Raffaela Mirandola — Karlsruhe Institute of Technology (KIT)

**Preprint:** submitted to arXiv; the link will be added here once it is released.

This repository provides a complete, self-contained infrastructure for running the experiments in our manuscript on Stochastic Constraint Sampling. SCS reduces the computational cost of Gibbs sampling for combinatorial optimization by adaptively sampling constraints instead of evaluating all of them at each step.

## Table of Contents

- [Reproducing Paper Results](#reproducing-paper-results)
- [Quick Start](#quick-start)
- [Package Structure](#package-structure)
- [Core Concepts](#core-concepts)
- [Running Experiments](#running-experiments)
  - [Annealing Comparison](#annealing-comparison-exact-vs-scs)
  - [ε_loc Validation](#epsilon-local-ε_loc-validation)
  - [Subset-Marginal Fidelity](#subset-marginal-fidelity)
  - [Ablation Studies](#ablation-studies)
  - [Baseline Schedule Comparison](#baseline-schedule-comparison)
  - [Sensitivity Analysis](#sensitivity-analysis)
  - [MC Sensitivity Analysis](#mc-sensitivity-analysis)
  - [Programmatic Usage](#programmatic-usage)
- [Configuration Reference](#configuration-reference)
- [Output Formats](#output-formats)
- [Diagnostics](#diagnostics)
- [Testing](#testing)
- [Reproducibility](#reproducibility)
- [License](#license)
- [Citation](#citation)

---

## Reproducing Paper Results

The `run.sh` script runs the complete experiment suite to reproduce all paper results:

```bash
# Full reproduction (uses 10 workers by default)
./run.sh

# Custom parallelization
WORKERS=20 ./run.sh

# Or with explicit venv activation
source .venv/bin/activate
WORKERS=10 ./run.sh
```

### Experiment Suite Overview

| Experiment | Command | Output File | Description |
|------------|---------|-------------|-------------|
| Main Annealing | `run_annealing --seeds 50` | `anneal_raw.jsonl` | Core Exact vs SCS comparison |
| High-Beta Annealing | `run_annealing --high-beta` | `anneal_high_beta_raw.jsonl` | Extended β range |
| ε_loc Validation | `run_annealing --mode eps_loc` | `eps_loc_raw.jsonl` | H1/H2 hypothesis tests |
| High-Beta ε_loc | `run_annealing --mode eps_loc --high-beta` | `eps_loc_high_beta_raw.jsonl` | Extended β ε_loc |
| Regime I ε_loc | `run_annealing --mode eps_loc --regime-i` | `eps_loc_raw.jsonl` | Contractive regime |
| Subset-Marginal | `run_annealing --mode subset_marginal` | `subset_marginal_raw.jsonl` | Marginal fidelity |
| Regime I Subset | `run_annealing --mode subset_marginal --regime-i` | `subset_marginal_raw.jsonl` | Contractive marginals |
| Ablations | `run_ablations` | `ablations_raw.jsonl` | Sampling strategy comparison |
| MC Sensitivity | `run_annealing --mode mc_sensitivity` | (default) | R-value impact |
| Param Sensitivity | `run_sensitivity` | `sensitivity_raw.jsonl` | B/f_min robustness |
| Baselines | `run_baselines` | `baselines_raw.jsonl` | 8 schedule comparisons |
| Post-Pilot Suite | `run_post_pilot_experiments.sh` | `post_pilot_*.jsonl` | E1-E5 experiments |

### Output Location

All results are saved to `results/final_annealing/` as JSONL files.

### Running Individual Experiments

For custom experiments or debugging, you can run individual scripts:

```bash
# Using PYTHONPATH (as run.sh does)
PYTHONPATH=. python -m final.evaluation.run_annealing --seeds 10 --instances gc-100

# Using uv (recommended for development)
uv run python -m final.evaluation.run_annealing --seeds 10 --instances gc-100
```

Both approaches are equivalent. The `run.sh` script uses `PYTHONPATH=.` for compatibility with virtual environments activated manually.

---

## Quick Start

### Prerequisites

Requires **Python 3.13** or later.

```bash
# Install uv if you don't have it
curl -LsSf https://astral.sh/uv/install.sh | sh

# Create virtual environment and install dependencies
uv sync
```

### Verify Installation

Run the smoke test to ensure everything is set up correctly:

```bash
uv run python -m final.test_harness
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
uv run python -m final.evaluation.run_annealing --dry-run
```

Run a quick annealing comparison:

```bash
uv run python -m final.evaluation.run_annealing \
  --instances nq-50 \
  --beta-max 2 5 \
  --seeds 3
```

---

## Package Structure

```
final/
├── __init__.py              # Public API - all exports for external use
├── constants.py             # Phase 2L validated parameters (SOURCE OF TRUTH)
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
│   ├── mc_sensitivity_config.py   # MC sensitivity instance configs
│   ├── mc_sensitivity_runner.py   # MC R-value sensitivity experiments
│   ├── run_ablations.py     # Standalone ablation studies script
│   ├── run_baselines.py     # Baseline schedule comparison experiments
│   └── run_sensitivity.py   # Schedule parameter sensitivity analysis
│
└── tests/                   # Comprehensive test suite (823 tests)
    ├── conftest.py          # Shared fixtures
    ├── test_constants.py    # Parameter validation
    ├── test_schedule.py     # Schedule logic tests
    ├── test_domains.py      # Domain + tau computation tests
    ├── test_test_harness.py # Core execution tests
    ├── test_diagnostics.py  # Structural metric tests
    ├── test_annealing.py    # Annealing experiment tests
    ├── test_eps_loc.py      # ε_loc experiment tests (incl. ablation modes)
    ├── test_subset_marginal.py    # Subset-marginal fidelity tests
    ├── test_baseline_runners.py   # Baseline and sensitivity tests
    └── test_mc_sensitivity.py     # MC R-value sensitivity tests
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

Where $B_{ij}$ counts how many constraints involve both variables $i$ and $j$.

- **ᾱ < 1**: Contractive regime (Gibbs sampling mixes well)
- **ᾱ ≥ 1**: Non-contractive regime (may have slow mixing)

### Local Certificate Ingredients (V(S,λ), weighted ‖M‖)

For local targets (marginals on a subset **S**), the paper's local bound uses:

- **Correlation volume**: $V(S,\lambda)=\sum_{v}\lambda^{\mathrm{dist}_G(v,S)}$ where **G** is the interaction graph induced by **B**.
- **Weighted Dobrushin norm**: $\lVert M \rVert_{w}=\max_i\sum_{j\neq i} c_{ij}\frac{w_j}{w_i}$ with $w_v=\lambda^{\mathrm{dist}_G(v,S)}$ and the computable upper bound $c_{ij}\le \tanh(\beta B_{ij})$.

In `subset_marginal` runs, we compute these ingredients once per `(instance, beta, subset)` (not per seed/k) and store them in the output JSONL (see `lambda_value`, `correlation_volume`, `weighted_dobrushin_norm`, `local_bound_prefactor`).

### Adaptive Schedule k(t)

SCS uses a bang-bang schedule that switches from exploration (k=1) to refinement (k=Δ):

$$k(t) = \begin{cases}
1 & \text{if } t < t_{\mathrm{switch}} \\
\Delta_i & \text{if } t \geq t_{\mathrm{switch}}
\end{cases}$$

The switch point is computed as:

$$t_{\mathrm{switch}} = 1 - \mathrm{exact\_frac}$$

Where:

$$\mathrm{exact\_frac} = \max\left(\mathrm{FLOOR},\ \min\left(\mathrm{cap},\ B \cdot \left(\frac{\beta_{\max}}{C \cdot \tau}\right)^E\right)\right)$$

$$\mathrm{cap} = \mathrm{CAP\_MIN} + (1 - \mathrm{CAP\_MIN}) \cdot (1 - \tau)$$

### Quality and Cost Metrics

- **Quality Ratio** (`quality_ratio`) = (SCS violations) / (exact violations)
  - Target: ≤ 1.05 (at most 5% degradation)

- **Cost Ratio** (`cost_ratio`) = (SCS constraint checks) / (exact constraint checks)
  - Target: < 1.0 (computational savings)

---

## Running Experiments

### Annealing Comparison (Exact vs SCS)

Compare exact Gibbs sampling against SCS on large instances.

#### Basic Usage

```bash
# Run all instances with defaults (4 instances × 4 betas × 20 seeds × 2 schedules = 640 runs)
uv run python -m final.evaluation.run_annealing

# Specific instances
uv run python -m final.evaluation.run_annealing \
  --instances gc-100 nq-50 sat-100

# Custom beta values and seeds
uv run python -m final.evaluation.run_annealing \
  --instances gc-100 nq-50 \
  --beta-max 2 5 10 20 \
  --seeds 10

# Use GPU acceleration
uv run python -m final.evaluation.run_annealing --device cuda

# Skip JIT warmup (faster start, slower first runs)
uv run python -m final.evaluation.run_annealing --no-warmup
```

#### Available Instances (Annealing)

| Key | Domain | Size | Parameters | Description |
|-----|--------|------|------------|-------------|
| `gc-100` | Graph Coloring | n=100 | q=3, p=0.15 | 100-node Erdős-Rényi graph, 3 colors |
| `sat-100` | 3-SAT | n=100 | α=3.0 | 100 variables, ~300 clauses |
| `sudoku-9` | Sudoku | n=3 | - | 9×9 Sudoku grid |
| `nq-50` | N-Queens | n=50 | - | 50×50 board |

#### Summarize Existing Results

After running experiments, you can summarize the generated results:

```bash
uv run python -m final.evaluation.run_annealing \
  --summarize-only results/final_annealing/anneal_raw.jsonl
```

---

### Epsilon-Local (ε_loc) Validation

Validate H1 (contraction) and H2 (redundancy) hypotheses on smaller instances.

#### Basic Usage

```bash
# Run H1/H2 validation with defaults
uv run python -m final.evaluation.run_annealing --mode eps_loc

# Custom instances and parameters
uv run python -m final.evaluation.run_annealing --mode eps_loc \
  --instances gc-50 sat-40 nq-20 \
  --betas 2 5 10 \
  --k-fractions 0.1 0.2 0.5 1.0

# More Monte Carlo samples for tighter estimates
uv run python -m final.evaluation.run_annealing --mode eps_loc \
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
| `--k-fractions` | 0.01...1.0 (25 values) | k/Δ ratios (see `eps_loc_config.K_FRACTIONS`) |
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
uv run python -m final.evaluation.run_annealing --mode subset_marginal

# Custom instances and parameters
uv run python -m final.evaluation.run_annealing --mode subset_marginal \
  --instances sudoku-9 gc-50 sat-40 \
  --betas 2.0 5.0 \
  --k-fractions 0.1 0.3 0.5

# More sweeps for better marginal estimates
uv run python -m final.evaluation.run_annealing --mode subset_marginal \
  --sm-n-sweeps 1000 \
  --sm-n-burnin 200 \
  --sm-n-samples 400
```

#### Regime I (Contractive) Mode

To validate theory in the contractive regime (ᾱ < 1), use `--regime-i` to compute per-instance betas:

```bash
# Run with contractive regime betas (linear_alpha spacing)
uv run python -m final.evaluation.run_annealing --mode subset_marginal --regime-i

# Different spacing schemes
uv run python -m final.evaluation.run_annealing --mode subset_marginal \
  --regime-i --regime-i-spacing geometric_beta

uv run python -m final.evaluation.run_annealing --mode subset_marginal \
  --regime-i --regime-i-spacing dense_critical

# Dry run to preview computed betas
uv run python -m final.evaluation.run_annealing --mode subset_marginal --regime-i --dry-run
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
- `tv_distance`: $\lVert \pi_S(\mathrm{exact}) - \tilde{\pi}_S(\mathrm{scs}) \rVert_{\mathrm{TV}}$
- `n_unique_configs_exact`, `n_unique_configs_scs`: Unique configurations seen
- `overlap_fraction`: Fraction of configs in both chains
- `subset_type`, `subset_id`, `subset_indices`: Subset identification
- `lambda_value`, `correlation_volume`, `weighted_dobrushin_norm`: local-bound ingredients (paper's local certificate)
- `local_bound_prefactor`: $\frac{2V(S,\lambda)}{1-\lVert M \rVert_{w}}$ when `weighted_dobrushin_norm < 1` (else null)

---

### Ablation Studies

Evaluate the impact of sampling strategies: with/without replacement and shared/per-candidate minibatching.

#### Basic Usage

```bash
# Run ablation experiments (standalone script)
uv run python -m final.evaluation.run_ablations

# Custom configuration
uv run python -m final.evaluation.run_ablations \
  --instances gc-50 sat-40 \
  --betas 2.0 5.0 \
  --k-fractions 0.1 0.3 0.5 1.0 \
  --modes wor_shared wr_shared wor_per_candidate \
  --n-seeds 5

# Use GPU
uv run python -m final.evaluation.run_ablations --device cuda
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
| `--n-seeds` | 5 | Random seeds per config |
| `--n-minibatches` | 50 | MC samples for ε_loc |
| `--n-contexts` | 20 | Reference states |
| `--n-vars-per-context` | 5 | Variables per context |
| `--n-burnin-sweeps` | 100 | Burn-in sweeps for Gibbs chain |
| `--n-spacing-sweeps` | 10 | Spacing between context samples |
| `--device` | cpu | PyTorch device |
| `--dry-run` | - | Print config without running |
| `--no-skip-completed` | - | Re-run completed configurations |
| `--output-dir` | results/final_annealing | Output directory |
| `--output-file` | ablations_raw.jsonl | Output filename |

#### Output

Results extend the standard ε_loc format with additional fields:
- `replacement_mode`: "wr" or "wor"
- `minibatch_mode`: "shared" or "per_candidate"

---

### Baseline Schedule Comparison

Compare SCS against alternative schedule designs to validate the bang-bang approach.

#### Basic Usage

```bash
# Run all baseline schedules (8 schedules × 4 instances × 4 betas × 20 seeds)
uv run python -m final.evaluation.run_baselines

# Specific schedules only
uv run python -m final.evaluation.run_baselines \
  --schedules exact scs always-k1 const-10%

# Specific instances and beta values
uv run python -m final.evaluation.run_baselines \
  --instances gc-100 sat-100 \
  --beta-max 2 5 10 \
  --seeds 10

# Dry run to preview configuration
uv run python -m final.evaluation.run_baselines --dry-run

# Summarize existing results
uv run python -m final.evaluation.run_baselines --summarize-only
```

#### Available Schedule Types

| Schedule | Description | k(t) formula |
|----------|-------------|--------------|
| `exact` | Always exact (baseline) | k = Δ |
| `scs` | Bang-bang adaptive (paper's method) | k = 1 if t < t_switch else Δ |
| `scs-front` | Front-loaded exact phase | k = Δ if t < exact_frac else 1 |
| `const-avgk` | Cost-matched constant | k = avg(SCS) for all t |
| `always-k1` | Always stochastic | k = 1 |
| `const-5%` | Constant 5% sampling | k = 0.05 × Δ |
| `const-10%` | Constant 10% sampling | k = 0.10 × Δ |
| `beta-squared` | Smooth β² ramp | k = ceil(Δ × (β_t / β_max)²) |

#### CLI Parameters (run_baselines.py)

| Parameter | Default | Description |
|-----------|---------|-------------|
| `--instances` | all | Instance keys to evaluate |
| `--schedules` | all 8 | Schedule types to compare |
| `--beta-max` | 1.0 2.0 5.0 10.0 | Beta_max values |
| `--seeds` | 20 | Random seeds per configuration |
| `--n-sweeps` | 300 | Gibbs sweeps per run |
| `--n-particles` | 32 | Parallel chains |
| `--n-workers` | 1 | Parallel worker processes |
| `--device` | cpu | PyTorch device |
| `--no-warmup` | - | Skip JIT warmup |
| `--dry-run` | - | Print config without running |
| `--summarize-only` | - | Summarize existing results only |
| `--output-dir` | results/final_annealing | Output directory |
| `--output-file` | baselines_raw.jsonl | Output filename |

#### Output

Results use the same JSONL format as annealing experiments with `schedule_type` indicating which baseline was used.

---

### Sensitivity Analysis

Evaluate schedule robustness by varying key parameters (B and f_min) to show compute-quality tradeoff stability.

#### Basic Usage

```bash
# Run sensitivity analysis for both B and f_min parameters
uv run python -m final.evaluation.run_sensitivity

# Vary only B parameter
uv run python -m final.evaluation.run_sensitivity --param B

# Vary only f_min (FLOOR) parameter
uv run python -m final.evaluation.run_sensitivity --param f_min

# Custom parameter values
uv run python -m final.evaluation.run_sensitivity \
  --param B \
  --values 0.03 0.045 0.06 0.075

# Specific instances
uv run python -m final.evaluation.run_sensitivity \
  --instances gc-100 sat-100 \
  --beta-max 5 10

# Dry run to preview configuration
uv run python -m final.evaluation.run_sensitivity --dry-run
```

#### Parameters Varied

| Parameter | Default | Values Tested | Effect |
|-----------|---------|---------------|--------|
| `B` | 0.045 | 0.030, 0.045, 0.060 | Controls exact_frac growth rate |
| `f_min` (FLOOR) | 0.20 | 0.15, 0.20, 0.25 | Minimum exact phase allocation |

#### CLI Parameters (run_sensitivity.py)

| Parameter | Default | Description |
|-----------|---------|-------------|
| `--param` | both | Parameter to vary: "B", "f_min", or "both" |
| `--values` | see above | Custom values (only with single param) |
| `--instances` | all | Instance keys to evaluate |
| `--beta-max` | 1.0 2.0 5.0 10.0 | Beta_max values |
| `--seeds` | 20 | Random seeds per configuration |
| `--n-sweeps` | 300 | Gibbs sweeps per run |
| `--n-particles` | 32 | Parallel chains |
| `--n-workers` | 1 | Parallel worker processes |
| `--device` | cpu | PyTorch device |
| `--no-warmup` | - | Skip JIT warmup |
| `--dry-run` | - | Print config without running |
| `--summarize-only` | - | Summarize existing results only |
| `--output-dir` | results/final_annealing | Output directory |
| `--output-file` | sensitivity_raw.jsonl | Output filename |

#### Output

Results are saved as JSONL with additional fields:
- `param_name`: Which parameter was varied ("B" or "f_min")
- `param_value`: The value used for this run
- `t_switch`: Resulting switch point from varied parameters

---

### MC Sensitivity Analysis

Evaluate how sensitive ε_loc is to the Monte Carlo sample size R (n_minibatches). This addresses the question: "Is R=100 enough? How large is the MC error in P̃_i?"

#### Basic Usage

```bash
# Run MC sensitivity analysis (varies R values)
uv run python -m final.evaluation.run_annealing --mode mc_sensitivity

# Custom R values and instances
uv run python -m final.evaluation.run_annealing --mode mc_sensitivity \
  --instances gc-50 sat-40 \
  --r-values 25 50 100 200

# Preview configuration
uv run python -m final.evaluation.run_annealing --mode mc_sensitivity --dry-run
```

#### Available Instances (mc_sensitivity)

| Key | Domain | Size | Beta | Description |
|-----|--------|------|------|-------------|
| `gc-50` | Graph Coloring | n=50 | 5.0 | 50-node graph, 3 colors |
| `sat-40` | 3-SAT | n=40 | 2.0 | 40 variables |
| `nq-20` | N-Queens | n=20 | 2.0 | 20×20 board |
| `sudoku-4` | Sudoku | n=2 | 5.0 | 4×4 grid |

#### CLI Parameters (mc_sensitivity mode)

| Parameter | Default | Description |
|-----------|---------|-------------|
| `--r-values` | 25 50 100 200 | R (n_minibatches) values to test |
| `--k-fractions` | 0.02 0.05 0.1 0.2 | k/Δ fractions |
| `--mc-sens-contexts` | 20 | Cached contexts per (instance, beta) |
| `--mc-sens-vars-per-context` | 5 | Variables per context |
| `--mc-sens-seeds` | 3 | Seeds for variable selection |

#### Output

Results are saved with additional fields:
- `r_value`: The R (n_minibatches) value tested
- `context_cache_hash`: Hash identifying the cached contexts used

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

These are Phase 2L validated constants from `final/constants.py`:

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
| `weighted_dobrushin_norm` | float \| null | Upper bound on $\lVert M \rVert_{w}$ via $\tanh(\beta\,B_{ij})$ |
| `local_bound_prefactor` | float \| null | $\frac{2V(S,\lambda)}{1-\lVert M \rVert_{w}}$ if `weighted_dobrushin_norm < 1`, else null |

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
uv run python -m pytest final/tests/ -v
```

### Run Specific Test Modules

```bash
# Schedule logic
uv run python -m pytest final/tests/test_schedule.py -v

# Domain and tau computation
uv run python -m pytest final/tests/test_domains.py -v

# Core test harness
uv run python -m pytest final/tests/test_test_harness.py -v

# Diagnostics
uv run python -m pytest final/tests/test_diagnostics.py -v

# Annealing experiments
uv run python -m pytest final/tests/test_annealing.py -v

# ε_loc experiments (includes ablation mode tests)
uv run python -m pytest final/tests/test_eps_loc.py -v

# Subset-marginal fidelity
uv run python -m pytest final/tests/test_subset_marginal.py -v

# Baseline schedules and sensitivity analysis
uv run python -m pytest final/tests/test_baseline_runners.py -v

# MC sensitivity (R-value experiments)
uv run python -m pytest final/tests/test_mc_sensitivity.py -v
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
| `evaluation/run_baselines.py`, `run_sensitivity.py` | `test_baseline_runners.py` | Baseline schedules, sensitivity params |
| `evaluation/mc_sensitivity_*` | `test_mc_sensitivity.py` | MC R-value sensitivity, context caching |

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
4. **Same constants**: All parameters from `final/constants.py`
5. **Same working directory**: Run from repository root with `uv run`

### Resuming Interrupted Experiments

Both annealing and ε_loc runners support resumability:

```bash
# If interrupted, re-running with same output file skips completed runs
uv run python -m final.evaluation.run_annealing \
  --output-file results/final_annealing/anneal_raw.jsonl
# Only incomplete (instance, beta, seed, schedule_type) tuples are executed
```

---

## License

See the main repository LICENSE file.

## Citation

If you use this code, please cite our manuscript:

> Nicolas Schuler, Vincenzo Scotti, and Raffaela Mirandola.
> *Stochastic Constraint Sampling for Energy-Based Constraint Satisfaction Problems: A Two-Stage Analysis.*
> Karlsruhe Institute of Technology (KIT), 2026. Preprint, submitted to arXiv.

```bibtex
@misc{schuler2026scs,
  title  = {Stochastic Constraint Sampling for Energy-Based Constraint Satisfaction Problems: A Two-Stage Analysis},
  author = {Schuler, Nicolas and Scotti, Vincenzo and Mirandola, Raffaela},
  year   = {2026},
  note   = {Preprint, submitted to arXiv}
}
```

The arXiv identifier and DOI will be added here once the preprint is released. Citation metadata is also available in [`CITATION.cff`](CITATION.cff).
