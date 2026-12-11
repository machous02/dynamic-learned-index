#!/bin/bash

#PBS -l select=1:ncpus=32:mem=1200gb
#PBS -l walltime=96:00:00
#PBS -o /storage/brno2/home/plhis/dli/DynamicLearnedIndex_python/experiments/metacentrum-logs
#PBS -e /storage/brno2/home/plhis/dli/DynamicLearnedIndex_python/experiments/metacentrum-logs
#PBS -m ae

export OMP_NUM_THREADS=$PBS_NUM_PPN

# install uv
echo "instaling uv"
echo "$TMPDIR, $HOME, $CACHE_DIR"
curl -LsSf https://astral.sh/uv/install.sh | sh
source "${HOME}/.local/bin/env"


cd "/storage/brno2/home/plhis/dli/DynamicLearnedIndex_python" || exit 4

# install dependencies
export TMPDIR=/storage/brno2/home/plhis/dli/DynamicLearnedIndex_python/tmp
export CACHE_DIR=/storage/brno2/home/plhis/dli/DynamicLearnedIndex_python/cache
mkdir -p $TMPDIR $CACHE_DIR
export UV_CACHE_DIR="$CACHE_DIR"  # for uv
export MPLCONFIGDIR="$CACHE_DIR"  # for matplotlib
uv sync --extra dev
uv pip install -e .
uv pip install rust-build/py_dynamic_learned_index-0.1.0-cp312-cp312-manylinux_2_17_x86_64.manylinux2014_x86_64.whl

uv run python experiments/insert_delete_experiment.py \
    --index_config_name='metacentrum_bs_basic' \
    --scenario_config_name='insert-only-300k' \
    --env_config_name='metacentrum-100M-sisap2024' \
    --index_type='rust' \
    &>"/storage/brno2/home/plhis/dli/DynamicLearnedIndex_python/experiments/metacentrum-logs/${PBS_JOBID}.LOG"
exit $?