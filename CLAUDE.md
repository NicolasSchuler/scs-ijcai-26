# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

This is the experiment infrastructure for an IJCAI-26 paper on **Stochastic Constraint Sampling (SCS)** for combinatorial optimization. SCS reduces computational cost of Gibbs sampling by adaptively sampling constraints instead of evaluating all of them at each step.

## Commands

### Running Tests
```bash
# All tests
uv run python -m pytest final/tests/ -v

# Specific module
uv run python -m pytest final/tests/test_schedule.py -v

# Single test
uv run python -m pytest final/tests/test_schedule.py::TestScheduleParamsComputation::test_beta_safe_formula -v
```

### Running Experiments
```bash
# Smoke test
uv run python -m final.test_harness

# Annealing comparison (exact vs SCS)
uv run python -m final.evaluation.run_annealing --instances gc-100 nq-50 --beta-max 2 5 --seeds 3

# Epsilon-local validation
uv run python -m final.evaluation.run_annealing --mode eps_loc

# Subset-marginal fidelity
uv run python -m final.evaluation.run_annealing --mode subset_marginal

# Ablation studies
uv run python -m final.evaluation.run_ablations

# Baseline schedule comparison (8 schedule types)
uv run python -m final.evaluation.run_baselines --instances gc-100 sat-100 --schedules exact scs always-k1

# Sensitivity analysis (B and f_min parameters)
uv run python -m final.evaluation.run_sensitivity --param B --values 0.03 0.045 0.06

# MC sensitivity (R-value impact on eps_loc)
uv run python -m final.evaluation.run_annealing --mode mc_sensitivity

# Dry run (preview without execution)
uv run python -m final.evaluation.run_annealing --dry-run
```

### Linting
```bash
ruff check .
ruff format .
```

## Architecture

### Directory Structure

- **`final/`** - Main experiment infrastructure (use this for experiments)
  - `constants.py` - Source of truth for Phase 2L validated parameters
  - `schedule.py` - Adaptive k(t) bang-bang schedule
  - `domains.py` - Model creation and tau computation
  - `test_harness.py` - Core Gibbs sampling execution engine
  - `diagnostics.py` - Structural metrics (alpha_bar, overlap matrix)
  - `evaluation/` - Experiment runners (annealing, eps_loc, subset_marginal, ablations, baselines, sensitivity, mc_sensitivity)
  - `tests/` - Comprehensive test suite

- **`shared/`** - Shared utilities across domains
  - `base_constraint_model.py` - Base class for constraint models with stochastic sampling
  - `samplers.py` - Gibbs sampling implementations
  - `theory_metrics.py` - Theoretical metric computations

- **Domain packages** (`graph_coloring/`, `nqueens/`, `sat3/`, `sudoku/`) - Problem-specific implementations
  - Each has `constraint_model.py` extending `BaseConstraintModel`
  - `instance_generator.py` for creating problem instances

### Key Abstractions

1. **BaseConstraintModel** (`shared/base_constraint_model.py`): All constraint models inherit from this. Provides `resample_instances(k)` for stochastic sampling and `free_energy(v)` computation.

2. **Schedule functions** (`final/schedule.py`): Functions `(t, delta) -> k` that determine how many constraints to sample. The SCS schedule uses a bang-bang approach switching from exploration (k=1) to refinement (k=delta).

3. **Tau (signal density proxy)**: `tau = s / delta_max` where s is max violations a variable can cause. Computed via `get_tau(domain, n, **params)`.

4. **Alpha_bar (Dobrushin proxy)**: Measures coupling influence, computed from overlap matrix B. `alpha_bar < 1` indicates contractive regime.

### Constants (from `final/constants.py`)

Schedule formula: `exact_frac = max(FLOOR, min(cap, B * (beta_max / (C * tau))^E))`

- `C = 5.0`, `E = 2`, `B = 0.045`, `CAP_MIN = 0.28`, `FLOOR = 0.20`
- `N_SWEEPS = 300`, `N_PARTICLES = 32`, `INSTANCE_SEED = 42`

## Experiment Output

Results are saved as JSONL files with one JSON object per run. Metrics vary by experiment mode:

- **Annealing mode**: `final_violations`, `total_constraint_checks`, `tau`, `t_switch`, `schedule_type`
- **Epsilon-local mode**: `eps_loc_mean`, `eps_loc_std`, `sigma_i2_mean`, `alpha_bar`, `tau`
- **Subset-marginal mode**: `tv_distance`, `alpha_bar`, `subset_type`, `n_unique_configs_exact`
- **Baseline mode**: Same as annealing, with `schedule_type` identifying the baseline (e.g., `exact`, `scs`, `always-k1`, `const-10%`)
- **Sensitivity mode**: Annealing fields plus `param_name`, `param_value` for the varied parameter
- **MC sensitivity mode**: `eps_loc_*` fields plus `r_value` (n_minibatches tested), `context_cache_hash`
