#!/bin/bash
# =============================================================================
# Size Scaling Experiments for IJCAI-26
# =============================================================================
# Runs annealing experiments across different problem sizes per domain
# to analyze how SCS performance scales with instance size.
#
# Usage:
#   ./final/scripts/run_size_scaling.sh [--dry-run] [--seeds N] [--device DEVICE]
#
# Examples:
#   ./final/scripts/run_size_scaling.sh --dry-run          # Preview configuration
#   ./final/scripts/run_size_scaling.sh --seeds 5          # Quick run with 5 seeds
#   ./final/scripts/run_size_scaling.sh --device cuda      # Use GPU
#   ./final/scripts/run_size_scaling.sh                    # Full run (20 seeds)
# =============================================================================

set -e  # Exit on error

# Default parameters
SEEDS=20
DEVICE="cpu"
DRY_RUN=""
BETA_MAX="2 5 10"
OUTPUT_DIR="results/size_scaling"

# Parse arguments
while [[ $# -gt 0 ]]; do
    case $1 in
        --dry-run)
            DRY_RUN="--dry-run"
            shift
            ;;
        --seeds)
            SEEDS="$2"
            shift 2
            ;;
        --device)
            DEVICE="$2"
            shift 2
            ;;
        --output-dir)
            OUTPUT_DIR="$2"
            shift 2
            ;;
        --beta-max)
            BETA_MAX="$2"
            shift 2
            ;;
        *)
            echo "Unknown option: $1"
            echo "Usage: $0 [--dry-run] [--seeds N] [--device DEVICE] [--output-dir DIR]"
            exit 1
            ;;
    esac
done

# Ensure we're in the project root
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
cd "$PROJECT_ROOT"

echo "============================================================"
echo "SIZE SCALING EXPERIMENTS"
echo "============================================================"
echo "Seeds per config: $SEEDS"
echo "Device: $DEVICE"
echo "Beta_max: $BETA_MAX"
echo "Output directory: $OUTPUT_DIR"
echo "============================================================"

# -----------------------------------------------------------------------------
# N-Queens: Scales well, test increasing board sizes
# -----------------------------------------------------------------------------
echo ""
echo "[1/4] N-Queens Size Scaling"
echo "------------------------------------------------------------"

PYTHONPATH=. python -m final.evaluation.run_annealing \
    --custom-instance nqueens 25 \
    --custom-instance nqueens 50 \
    --custom-instance nqueens 75 \
    --custom-instance nqueens 100 \
    --custom-instance nqueens 150 \
    --custom-instance nqueens 200 \
    --custom-instance nqueens 250 \
    --beta-max $BETA_MAX \
    --seeds $SEEDS \
    --device $DEVICE \
    --output-dir "$OUTPUT_DIR" \
    --output-file nqueens_scaling.jsonl \
    $DRY_RUN

# -----------------------------------------------------------------------------
# Graph Coloring: Erdos-Renyi graphs with fixed q=3, p=0.15
# -----------------------------------------------------------------------------
echo ""
echo "[2/4] Graph Coloring Size Scaling"
echo "------------------------------------------------------------"

PYTHONPATH=. python -m final.evaluation.run_annealing \
    --custom-instance gc 50 q=3 p=0.15 \
    --custom-instance gc 100 q=3 p=0.15 \
    --custom-instance gc 150 q=3 p=0.15 \
    --custom-instance gc 200 q=3 p=0.15 \
    --custom-instance gc 300 q=3 p=0.15 \
    --custom-instance gc 400 q=3 p=0.15 \
    --custom-instance gc 500 q=3 p=0.15 \
    --beta-max $BETA_MAX \
    --seeds $SEEDS \
    --device $DEVICE \
    --output-dir "$OUTPUT_DIR" \
    --output-file gc_scaling.jsonl \
    $DRY_RUN

# -----------------------------------------------------------------------------
# 3-SAT: Random instances with clause-to-variable ratio alpha=3.0
# -----------------------------------------------------------------------------
echo ""
echo "[3/4] 3-SAT Size Scaling"
echo "------------------------------------------------------------"

PYTHONPATH=. python -m final.evaluation.run_annealing \
    --custom-instance sat 50 alpha=3.0 \
    --custom-instance sat 100 alpha=3.0 \
    --custom-instance sat 150 alpha=3.0 \
    --custom-instance sat 200 alpha=3.0 \
    --custom-instance sat 300 alpha=3.0 \
    --custom-instance sat 400 alpha=3.0 \
    --custom-instance sat 500 alpha=3.0 \
    --beta-max $BETA_MAX \
    --seeds $SEEDS \
    --device $DEVICE \
    --output-dir "$OUTPUT_DIR" \
    --output-file sat_scaling.jsonl \
    $DRY_RUN

# -----------------------------------------------------------------------------
# Sudoku: Grid sizes (n=2->4x4, n=3->9x9, n=4->16x16)
# Note: n=4 (16x16) is computationally expensive
# -----------------------------------------------------------------------------
echo ""
echo "[4/4] Sudoku Size Scaling"
echo "------------------------------------------------------------"

PYTHONPATH=. python -m final.evaluation.run_annealing \
    --custom-instance sudoku 2 \
    --custom-instance sudoku 3 \
    --custom-instance sudoku 4 \
    --beta-max $BETA_MAX \
    --seeds $SEEDS \
    --device $DEVICE \
    --output-dir "$OUTPUT_DIR" \
    --output-file sudoku_scaling.jsonl \
    $DRY_RUN

echo ""
echo "============================================================"
echo "SIZE SCALING EXPERIMENTS COMPLETE"
echo "============================================================"
echo "Results saved to: $OUTPUT_DIR/"
echo ""
echo "To summarize results:"
echo "  PYTHONPATH=. python -m final.evaluation.run_annealing \\"
echo "    --summarize-only $OUTPUT_DIR/nqueens_scaling.jsonl"
echo "============================================================"
