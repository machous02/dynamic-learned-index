#!/bin/bash

#PBS -q elixircz@pbs-m1.metacentrum.cz
#PBS -l select=1:ncpus=32:mem=1500gb:cluster=elwe
#PBS -l walltime=300:00:00
#PBS -o /storage/brno12-cerit/home/emma/dli/experiments/metacentrum-logs
#PBS -e /storage/brno12-cerit/home/emma/dli/experiments/metacentrum-logs

export OMP_NUM_THREADS=$PBS_NUM_PPN

curl -LsSf https://astral.sh/uv/install.sh | sh
source "${HOME}/.local/bin/env"

cd '/storage/brno12-cerit/home/emma/dli/DynamicLearnedIndex' || exit 4
uv run python experiments/insert_delete_experiment.py \
    --index_config_name='bs_10_10k_greedy_rebuild' \
    --scenario_config_name='exp2_constant_insert_random_delete' \
    --env_config_name='metacentrum-100M' \
    &>"/storage/brno12-cerit/home/emma/dli/experiments/metacentrum-logs/${PBS_JOBID}.LOG"
exit $?