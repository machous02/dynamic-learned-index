#!/bin/bash

#PBS -l select=1:ncpus=8:mem=300gb:cluster=zenon
#PBS -l walltime=24:00:00
#PBS -o /storage/brno2/home/plhis/DynamicLearnedIndex/experiments/metacentrum-logs
#PBS -e /storage/brno2/home/plhis/DynamicLearnedIndex/experiments/metacentrum-logs

export OMP_NUM_THREADS=$PBS_NUM_PPN

curl -LsSf https://astral.sh/uv/install.sh | sh
source "${HOME}/.local/bin/env"

cd '/storage/brno2/home/plhis/DynamicLearnedIndex' || exit 4

uv sync --extra dev
uv pip install -e .
uv pip install rust-build/py_dynamic_learned_index-0.1.0-cp312-cp312-manylinux_2_17_x86_64.manylinux2014_x86_64.whl

uv run python experiments/insert_delete_experiment.py \
    --index_config_name='bs_2_1k' \
    --scenario_config_name='exp1-insert-only' \
    --env_config_name='metacentrum-10M-sisap2024' \
    --index_type='rust' \
    &>"/storage/brno2/home/plhis/DynamicLearnedIndex/experiments/metacentrum-logs/${PBS_JOBID}.LOG"
exit $?
