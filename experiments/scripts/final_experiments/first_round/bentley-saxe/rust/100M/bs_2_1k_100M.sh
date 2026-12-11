#!/bin/bash

#PBS -q elixircz@pbs-m1.metacentrum.cz
#PBS -l select=1:ncpus=32:mem=1000gb:cluster=elwe;scratch_local=10gb
#PBS -l walltime=168:00:00
#PBS -o /storage/brno2/home/plhis/DynamicLearnedIndex/experiments/metacentrum-logs
#PBS -e /storage/brno2/home/plhis/DynamicLearnedIndex/experiments/metacentrum-logs


set -e

cd /storage/brno2/home/plhis/DynamicLearnedIndex || exit 4
sh setup_experiment.sh
sh install_rust_dli.sh

export OMP_NUM_THREADS=$PBS_NUM_PPN
    
curl -LsSf https://astral.sh/uv/install.sh | sh
source "${HOME}/.local/bin/env"

cd '/storage/brno2/home/plhis/DynamicLearnedIndex' || exit 4
uv run python experiments/insert_delete_experiment.py \
    --index_config_name='bs_2_1k' \
    --scenario_config_name='exp1-insert-only' \
    --env_config_name='metacentrum-100M-sisap2024' \
    --index_type='rust' \
    --dtype='f16' \
    --experiment_dir='/storage/brno2/home/plhis/DynamicLearnedIndex/experiments/results/final_experiments/first_round/bentley-saxe/rust/bs_2_1k_100M' \
    &>"/storage/brno2/home/plhis/DynamicLearnedIndex/experiments/metacentrum-logs/${PBS_JOBID}.LOG"
exit $?