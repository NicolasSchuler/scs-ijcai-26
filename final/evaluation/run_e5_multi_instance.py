#!/usr/bin/env python
"""E5 - Multi-Instance Robustness Experiments.

Tests SCS vs Exact across multiple independently generated instances
to reduce single-instance selection bias.

Usage:
    python -m final.evaluation.run_e5_multi_instance [OPTIONS]

Options:
    --n-instances N     Number of instance seeds per benchmark (default: 5)
    --n-seeds N         Number of sampler seeds per instance (default: 50)
    --device DEV        PyTorch device (default: cpu)
    --n-workers N       Number of parallel workers (default: 1)
    --output-dir DIR    Output directory (default: results/final_annealing)
"""

import argparse
import sys
from pathlib import Path

# Ensure repo root is in path when run as script
if __name__ == "__main__":
    repo_root = Path(__file__).resolve().parent.parent.parent
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))

from final.evaluation.annealing_config import InstanceConfig
from final.evaluation.annealing_runner import run_annealing_with_configs


def run_e5_sat(
    n_instance_seeds: int,
    n_sampler_seeds: int,
    device: str,
    n_workers: int,
    output_dir: Path,
) -> None:
    """E5a: SAT-150-α4.26 multi-instance experiments."""
    print("\n=== E5a: SAT Multi-Instance ===")
    sat_configs = [
        InstanceConfig(
            domain="sat",
            n=150,
            label=f"SAT-150-α4.26-inst{i}",
            params={"alpha": 4.26},
            instance_seed=1000 + i,
        )
        for i in range(n_instance_seeds)
    ]
    run_annealing_with_configs(
        configs=sat_configs,
        beta_max_values=[20.0],
        n_seeds=n_sampler_seeds,
        device=device,
        output_path=output_dir / "post_pilot_e5_sat.jsonl",
        n_sweeps=1000,
        n_particles=32,
        n_workers=n_workers,
        checkpoint_interval_sweeps=50,
    )


def run_e5_gc(
    n_instance_seeds: int,
    n_sampler_seeds: int,
    device: str,
    n_workers: int,
    output_dir: Path,
) -> None:
    """E5b: GC-planted-500 multi-instance experiments."""
    print("\n=== E5b: GC Multi-Instance ===")
    gc_configs = [
        InstanceConfig(
            domain="gc",
            n=500,
            label=f"GC-planted-500-inst{i}",
            params={"q": 3, "planted": True, "edge_density": 0.01},
            instance_seed=2000 + i,
        )
        for i in range(n_instance_seeds)
    ]
    run_annealing_with_configs(
        configs=gc_configs,
        beta_max_values=[5.0],
        n_seeds=n_sampler_seeds,
        device=device,
        output_path=output_dir / "post_pilot_e5_gc.jsonl",
        n_sweeps=200,
        n_particles=32,
        n_workers=n_workers,
        checkpoint_interval_sweeps=10,
    )


def run_e5_sudoku(
    n_instance_seeds: int,
    n_sampler_seeds: int,
    device: str,
    n_workers: int,
    output_dir: Path,
) -> None:
    """E5c: Sudoku-9x9-g0.20 multi-instance experiments."""
    print("\n=== E5c: Sudoku Multi-Instance ===")
    sudoku_configs = [
        InstanceConfig(
            domain="sudoku",
            n=3,
            label=f"Sudoku-9x9-g0.20-inst{i}",
            params={"givens_ratio": 0.20},
            instance_seed=3000 + i,
        )
        for i in range(n_instance_seeds)
    ]
    run_annealing_with_configs(
        configs=sudoku_configs,
        beta_max_values=[4.0],
        n_seeds=n_sampler_seeds,
        device=device,
        output_path=output_dir / "post_pilot_e5_sudoku.jsonl",
        n_sweeps=50,
        n_particles=32,
        n_workers=n_workers,
        checkpoint_interval_sweeps=2,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="E5 - Multi-Instance Robustness Experiments"
    )
    parser.add_argument(
        "--n-instances",
        type=int,
        default=5,
        help="Number of instance seeds per benchmark (default: 5)",
    )
    parser.add_argument(
        "--n-seeds",
        type=int,
        default=50,
        help="Number of sampler seeds per instance (default: 50)",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cpu",
        help="PyTorch device (default: cpu)",
    )
    parser.add_argument(
        "--n-workers",
        type=int,
        default=1,
        help="Number of parallel workers (default: 1)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results/final_annealing"),
        help="Output directory (default: results/final_annealing)",
    )

    args = parser.parse_args()

    print(f"E5 Multi-Instance Robustness Experiments")
    print(f"  Instance seeds per benchmark: {args.n_instances}")
    print(f"  Sampler seeds per instance: {args.n_seeds}")
    print(f"  Device: {args.device}")
    print(f"  Workers: {args.n_workers}")
    print(f"  Output directory: {args.output_dir}")

    # Ensure output directory exists
    args.output_dir.mkdir(parents=True, exist_ok=True)

    # Run all E5 sub-experiments
    run_e5_sat(
        args.n_instances,
        args.n_seeds,
        args.device,
        args.n_workers,
        args.output_dir,
    )
    run_e5_gc(
        args.n_instances,
        args.n_seeds,
        args.device,
        args.n_workers,
        args.output_dir,
    )
    run_e5_sudoku(
        args.n_instances,
        args.n_seeds,
        args.device,
        args.n_workers,
        args.output_dir,
    )

    print("\nE5 experiments complete!")


if __name__ == "__main__":
    main()
