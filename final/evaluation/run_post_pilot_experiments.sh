#!/usr/bin/env bash
#
# Post-Pilot Experiment Suite for IJCAI-26 SCS Paper
#
# This script runs all experiments from the post-pilot experiment plan:
#   E1 - Main Head-to-Head (Exact vs SCS at fixed sweeps)
#   E2 - Compute-Matched Reinvestment (SCS with extra sweeps to match Exact's compute)
#   E3 - Baseline Schedule Ablations
#   E4 - Schedule-Parameter Sensitivity
#   E5 - Multi-Instance Robustness (multiple instance seeds)
#
# Usage:
#   ./final/evaluation/run_post_pilot_experiments.sh [OPTIONS]
#
# Options:
#   --e1-only       Run only E1 experiments
#   --e2-only       Run only E2 experiments
#   --e3-only       Run only E3 experiments
#   --e4-only       Run only E4 experiments
#   --e5-only       Run only E5 experiments
#   --dry-run       Print commands without executing
#   --device DEV    PyTorch device (cpu, cuda, mps). Default: cpu
#   --workers N     Number of parallel workers. Default: 1
#   --output-dir D  Output directory for JSONL results. Default: results/final_annealing
#   --python PY     Python executable to use. Default: python (or $PYTHON)
#   --seeds N       Override default seed count (default: 50)
#   --quick         Run quick version with fewer seeds (10 for E1/E2, 5 for E3/E4/E5)
#
# Output files are saved to results/final_annealing/post_pilot_*.jsonl
#
# See: final/docs/post-pilot-experiment-implementation-plan.md

set -euo pipefail

# Ensure we run from repo root (so `python -m final...` works no matter where invoked)
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${REPO_ROOT}"

# =============================================================================
# CONFIGURATION
# =============================================================================

# Default parameters from pilot studies
PYTHON="${PYTHON:-python}"
DEVICE="${DEVICE:-cpu}"
WORKERS="${WORKERS:-1}"
OUTPUT_DIR="${OUTPUT_DIR:-results/final_annealing}"

# Experiment-specific defaults
E1_SEEDS=50
E2_SEEDS=50
E3_SEEDS=50
E4_SEEDS=50
E5_SEEDS=50
E5_N_INSTANCES=5  # Number of different instance seeds to test

# Parse arguments
RUN_E1=true
RUN_E2=true
RUN_E3=true
RUN_E4=true
RUN_E5=true
DRY_RUN=false
QUICK_MODE=false
SEED_OVERRIDE=""

while [[ $# -gt 0 ]]; do
    case $1 in
        --e1-only)
            RUN_E1=true; RUN_E2=false; RUN_E3=false; RUN_E4=false; RUN_E5=false
            shift
            ;;
        --e2-only)
            RUN_E1=false; RUN_E2=true; RUN_E3=false; RUN_E4=false; RUN_E5=false
            shift
            ;;
        --e3-only)
            RUN_E1=false; RUN_E2=false; RUN_E3=true; RUN_E4=false; RUN_E5=false
            shift
            ;;
        --e4-only)
            RUN_E1=false; RUN_E2=false; RUN_E3=false; RUN_E4=true; RUN_E5=false
            shift
            ;;
        --e5-only)
            RUN_E1=false; RUN_E2=false; RUN_E3=false; RUN_E4=false; RUN_E5=true
            shift
            ;;
        --dry-run)
            DRY_RUN=true
            shift
            ;;
        --device)
            DEVICE="$2"
            shift 2
            ;;
        --workers)
            WORKERS="$2"
            shift 2
            ;;
        --output-dir)
            OUTPUT_DIR="$2"
            shift 2
            ;;
        --python)
            PYTHON="$2"
            shift 2
            ;;
        --seeds)
            SEED_OVERRIDE="$2"
            shift 2
            ;;
        --quick)
            QUICK_MODE=true
            shift
            ;;
        -h|--help)
            head -40 "$0" | tail -n +2
            exit 0
            ;;
        *)
            echo "Unknown option: $1"
            exit 1
            ;;
    esac
done

# Apply quick mode overrides
if [[ "$QUICK_MODE" == "true" ]]; then
    E1_SEEDS=10
    E2_SEEDS=10
    E3_SEEDS=5
    E4_SEEDS=5
    E5_SEEDS=5
    E5_N_INSTANCES=3
fi

# Apply manual seed override if provided
if [[ -n "$SEED_OVERRIDE" ]]; then
    E1_SEEDS="$SEED_OVERRIDE"
    E2_SEEDS="$SEED_OVERRIDE"
    E3_SEEDS="$SEED_OVERRIDE"
    E4_SEEDS="$SEED_OVERRIDE"
    E5_SEEDS="$SEED_OVERRIDE"
fi

# =============================================================================
# HELPER FUNCTIONS
# =============================================================================

run_cmd() {
    if [[ "$DRY_RUN" == "true" ]]; then
        echo "[DRY RUN] $*"
    else
        echo ">>> $*"
        "$@"
    fi
}

print_section() {
    echo ""
    echo "=============================================================================="
    echo "$1"
    echo "=============================================================================="
    echo ""
}

# =============================================================================
# E1 - MAIN HEAD-TO-HEAD (Exact vs SCS at fixed sweeps)
# =============================================================================
# Purpose: Core "compute-quality tradeoff" evidence on calibrated instances

run_e1() {
    print_section "E1 - MAIN HEAD-TO-HEAD (Exact vs SCS)"

    # SAT-150-α4.26: pilot-calibrated sweet spot
    run_cmd "$PYTHON" -m final.evaluation.run_annealing \
        --instances sat-150-hard-4.26 \
        --n-sweeps 1000 \
        --n-particles 32 \
        --seeds "$E1_SEEDS" \
        --checkpoint-interval 50 \
        --device "$DEVICE" \
        --n-workers "$WORKERS" \
        --output-dir "$OUTPUT_DIR" \
        --output-file post_pilot_e1_sat.jsonl

    # GC-planted-500: planted 3-colorable graph
    run_cmd "$PYTHON" -m final.evaluation.run_annealing \
        --instances gc-planted-500 \
        --n-sweeps 200 \
        --n-particles 32 \
        --seeds "$E1_SEEDS" \
        --checkpoint-interval 10 \
        --device "$DEVICE" \
        --n-workers "$WORKERS" \
        --output-dir "$OUTPUT_DIR" \
        --output-file post_pilot_e1_gc.jsonl

    # Sudoku-9x9 with 20% givens
    run_cmd "$PYTHON" -m final.evaluation.run_annealing \
        --instances sudoku-9-g0.20 \
        --n-sweeps 50 \
        --n-particles 32 \
        --seeds "$E1_SEEDS" \
        --checkpoint-interval 2 \
        --device "$DEVICE" \
        --n-workers "$WORKERS" \
        --output-dir "$OUTPUT_DIR" \
        --output-file post_pilot_e1_sudoku.jsonl
}

# =============================================================================
# E2 - COMPUTE-MATCHED REINVESTMENT
# =============================================================================
# Purpose: SCS uses saved compute for more sweeps (equal compute comparison)
# SCS sweeps = ceil(Exact sweeps / check_ratio) from pilot studies

run_e2() {
    print_section "E2 - COMPUTE-MATCHED REINVESTMENT (SCS with extra sweeps)"

    # NOTE: This runs ONLY the SCS schedule at the compute-matched sweep budget.
    # Compare against E1's Exact baseline for the equal-compute analysis.

    # SAT: pilot check ratio ~0.81 → 1000/0.81 ≈ 1250 sweeps
    run_cmd "$PYTHON" -m final.evaluation.run_annealing \
        --instances sat-150-hard-4.26 \
        --schedules scs \
        --n-sweeps 1250 \
        --n-particles 32 \
        --seeds "$E2_SEEDS" \
        --checkpoint-interval 62 \
        --device "$DEVICE" \
        --n-workers "$WORKERS" \
        --output-dir "$OUTPUT_DIR" \
        --output-file post_pilot_e2_sat.jsonl

    # GC: pilot check ratio ~0.48 → 200/0.48 ≈ 420 sweeps (use 400)
    run_cmd "$PYTHON" -m final.evaluation.run_annealing \
        --instances gc-planted-500 \
        --schedules scs \
        --n-sweeps 400 \
        --n-particles 32 \
        --seeds "$E2_SEEDS" \
        --checkpoint-interval 20 \
        --device "$DEVICE" \
        --n-workers "$WORKERS" \
        --output-dir "$OUTPUT_DIR" \
        --output-file post_pilot_e2_gc.jsonl

    # Sudoku: pilot check ratio ~0.93 → 50/0.93 ≈ 55 sweeps
    run_cmd "$PYTHON" -m final.evaluation.run_annealing \
        --instances sudoku-9-g0.20 \
        --schedules scs \
        --n-sweeps 55 \
        --n-particles 32 \
        --seeds "$E2_SEEDS" \
        --checkpoint-interval 2 \
        --device "$DEVICE" \
        --n-workers "$WORKERS" \
        --output-dir "$OUTPUT_DIR" \
        --output-file post_pilot_e2_sudoku.jsonl
}

# =============================================================================
# E3 - BASELINE SCHEDULE ABLATIONS
# =============================================================================
# Purpose: Justify that bang-bang schedule is not arbitrary
# Compares: exact, scs, scs-front, const-avgk, always-k1, beta-squared, etc.

run_e3() {
    print_section "E3 - BASELINE SCHEDULE ABLATIONS"

    # SAT at pilot-calibrated beta_max
    run_cmd "$PYTHON" -m final.evaluation.run_baselines \
        --instances sat-150-hard-4.26 \
        --n-sweeps 1000 \
        --n-particles 32 \
        --seeds "$E3_SEEDS" \
        --device "$DEVICE" \
        --n-workers "$WORKERS" \
        --output-dir "$OUTPUT_DIR" \
        --output-file post_pilot_e3_sat.jsonl

    # GC at pilot-calibrated beta_max
    run_cmd "$PYTHON" -m final.evaluation.run_baselines \
        --instances gc-planted-500 \
        --n-sweeps 200 \
        --n-particles 32 \
        --seeds "$E3_SEEDS" \
        --device "$DEVICE" \
        --n-workers "$WORKERS" \
        --output-dir "$OUTPUT_DIR" \
        --output-file post_pilot_e3_gc.jsonl

    # Sudoku at pilot-calibrated beta_max
    run_cmd "$PYTHON" -m final.evaluation.run_baselines \
        --instances sudoku-9-g0.20 \
        --n-sweeps 50 \
        --n-particles 32 \
        --seeds "$E3_SEEDS" \
        --device "$DEVICE" \
        --n-workers "$WORKERS" \
        --output-dir "$OUTPUT_DIR" \
        --output-file post_pilot_e3_sudoku.jsonl

    run_cmd "$PYTHON" -m final.evaluation.run_baselines \
        --instances nq-50 \
        --n-sweeps 50 \
        --n-particles 32 \
        --seeds "$E3_SEEDS" \
        --device "$DEVICE" \
        --n-workers "$WORKERS" \
        --output-dir "$OUTPUT_DIR" \
        --output-file post_pilot_e3_nq.jsonl
}

# =============================================================================
# E4 - SCHEDULE-PARAMETER SENSITIVITY
# =============================================================================
# Purpose: Show robustness to schedule hyperparameters (B, FLOOR)

run_e4() {
    print_section "E4 - SCHEDULE-PARAMETER SENSITIVITY"

    # SAT sensitivity
    run_cmd "$PYTHON" -m final.evaluation.run_sensitivity \
        --instances sat-150-hard-4.26 \
        --n-sweeps 1000 \
        --n-particles 32 \
        --seeds "$E4_SEEDS" \
        --device "$DEVICE" \
        --n-workers "$WORKERS" \
        --output-dir "$OUTPUT_DIR" \
        --output-file post_pilot_e4_sat.jsonl

    # GC sensitivity
    run_cmd "$PYTHON" -m final.evaluation.run_sensitivity \
        --instances gc-planted-500 \
        --n-sweeps 200 \
        --n-particles 32 \
        --seeds "$E4_SEEDS" \
        --device "$DEVICE" \
        --n-workers "$WORKERS" \
        --output-dir "$OUTPUT_DIR" \
        --output-file post_pilot_e4_gc.jsonl

    # Sudoku sensitivity
    run_cmd "$PYTHON" -m final.evaluation.run_sensitivity \
        --instances sudoku-9-g0.20 \
        --n-sweeps 50 \
        --n-particles 32 \
        --seeds "$E4_SEEDS" \
        --device "$DEVICE" \
        --n-workers "$WORKERS" \
        --output-dir "$OUTPUT_DIR" \
        --output-file post_pilot_e4_sudoku.jsonl
}

# =============================================================================
# E5 - MULTI-INSTANCE ROBUSTNESS
# =============================================================================
# Purpose: Reduce single-instance selection bias by testing multiple instances
# Uses Python script since CLI doesn't expose --instance-seed

run_e5() {
    print_section "E5 - MULTI-INSTANCE ROBUSTNESS"

    # Run E5 via dedicated Python script (avoids multiprocessing spawn issues with heredoc)
    run_cmd "$PYTHON" -m final.evaluation.run_e5_multi_instance \
        --n-instances "$E5_N_INSTANCES" \
        --n-seeds "$E5_SEEDS" \
        --device "$DEVICE" \
        --n-workers "$WORKERS" \
        --output-dir "$OUTPUT_DIR"
}

# =============================================================================
# MAIN
# =============================================================================

main() {
    print_section "POST-PILOT EXPERIMENT SUITE"
    echo "Repo root: $REPO_ROOT"
    echo "Device: $DEVICE"
    echo "Workers: $WORKERS"
    echo "Output directory: $OUTPUT_DIR"
    echo "Quick mode: $QUICK_MODE"
    echo "Dry run: $DRY_RUN"
    echo ""
    echo "Experiments to run:"
    echo "  E1 (Head-to-Head):     $RUN_E1 (seeds=$E1_SEEDS)"
    echo "  E2 (Compute-Matched):  $RUN_E2 (seeds=$E2_SEEDS)"
    echo "  E3 (Baselines):        $RUN_E3 (seeds=$E3_SEEDS)"
    echo "  E4 (Sensitivity):      $RUN_E4 (seeds=$E4_SEEDS)"
    echo "  E5 (Multi-Instance):   $RUN_E5 (seeds=$E5_SEEDS, instances=$E5_N_INSTANCES)"

    if [[ "$RUN_E2" == "true" && "$RUN_E1" != "true" ]]; then
        echo ""
        echo "NOTE: E2 runs only SCS at the compute-matched sweep budget."
        echo "      For equal-compute analysis, compare against E1's Exact results."
    fi

    # Create output directory
    mkdir -p "$OUTPUT_DIR"

    # Run selected experiments
    [[ "$RUN_E1" == "true" ]] && run_e1
    [[ "$RUN_E2" == "true" ]] && run_e2
    [[ "$RUN_E3" == "true" ]] && run_e3
    [[ "$RUN_E4" == "true" ]] && run_e4
    [[ "$RUN_E5" == "true" ]] && run_e5

    print_section "EXPERIMENT SUITE COMPLETE"
    echo "Results saved to: $OUTPUT_DIR/post_pilot_*.jsonl"
    echo ""
    echo "To summarize individual result files, use runner-specific summarize modes, e.g.:"
    echo "  $PYTHON -m final.evaluation.run_annealing --summarize-only $OUTPUT_DIR/post_pilot_e1_sat.jsonl"
    echo "  $PYTHON -m final.evaluation.run_baselines --output-dir $OUTPUT_DIR --output-file post_pilot_e3_sat.jsonl --summarize-only"
}

main
