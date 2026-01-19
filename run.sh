!/usr/bin/env bash
set -e

# Activate venv if not already in one (Docker sets VIRTUAL_ENV)
if [ -z "$VIRTUAL_ENV" ]; then
    source .venv/bin/activate
fi

WORKERS=${WORKERS:-10}


# Commands to run:
PYTHONPATH=. python -m final.evaluation.run_annealing --device cpu --n-workers $WORKERS --seeds 50
PYTHONPATH=. python -m final.evaluation.run_annealing --device cpu --n-workers $WORKERS --seeds 50 --high-beta --output-file anneal_high_beta_raw.jsonl
PYTHONPATH=. python -m final.evaluation.run_annealing --device cpu --n-workers $WORKERS --seeds 50 --mode eps_loc
PYTHONPATH=. python -m final.evaluation.run_annealing --device cpu --n-workers $WORKERS --seeds 50 --mode eps_loc --high-beta --output-file eps_loc_high_beta_raw.jsonl
PYTHONPATH=. python -m final.evaluation.run_annealing --device cpu --n-workers $WORKERS --seeds 50 --mode eps_loc --regime-i --regime-i-spacing all
PYTHONPATH=. python -m final.evaluation.run_annealing --device cpu --n-workers $WORKERS --seeds 50 --mode subset_marginal
PYTHONPATH=. python -m final.evaluation.run_annealing --device cpu --n-workers $WORKERS --seeds 50 --mode subset_marginal --regime-i --regime-i-spacing all
PYTHONPATH=. python -m final.evaluation.run_ablations --device cpu --n-workers $WORKERS --seeds 50
PYTHONPATH=. python -m final.evaluation.run_annealing --device cpu --n-workers $WORKERS --seeds 50 --mode mc_sensitivity
PYTHONPATH=. python -m final.evaluation.run_annealing --device cpu --n-workers $WORKERS --seeds 50 --mode mc_sensitivity
PYTHONPATH=. python -m final.evaluation.run_sensitivity --device cpu --n-workers $WORKERS --seeds 50
PYTHONPATH=. python -m final.evaluation.run_baselines --device cpu --n-workers $WORKERS --seeds 50
./final/evaluation/run_post_pilot_experiments.sh --device cpu --workers $WORKERS