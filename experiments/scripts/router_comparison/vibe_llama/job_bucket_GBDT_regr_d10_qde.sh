#!/bin/bash

#PBS -l select=1:ncpus=8:mem=32gb:cluster=tyra
#PBS -l walltime=24:00:00
#PBS -o /storage/brno2/home/xmach3/DynamicLearnedIndex/experiments/metacentrum-logs
#PBS -e /storage/brno2/home/xmach3/DynamicLearnedIndex/experiments/metacentrum-logs
#PBS -N job_bucket_GBDT_regr_d10_qde

export OMP_NUM_THREADS=$PBS_NUM_PPN

curl -LsSf https://astral.sh/uv/install.sh | sh
source "${HOME}/.local/bin/env"

cd '/storage/brno2/home/xmach3/DynamicLearnedIndex' || exit 4
uv run python experiments/insert_delete_experiment.py \
    --index_config_name='metacentrum_3_1k_bucket_GBDT_regr' \
    --scenario_config_name='insert-only-vibe_llama' \
    --env_config_name='xmach3-metacentrum-vibe_llama-clustered-d10-qde' \
    &>"/storage/brno2/home/xmach3/DynamicLearnedIndex/experiments/metacentrum-logs/${PBS_JOBID}.LOG"
exit $?
