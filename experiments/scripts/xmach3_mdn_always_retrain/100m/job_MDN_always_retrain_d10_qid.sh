#!/bin/bash

#PBS -q elixircz@pbs-m1.metacentrum.cz
#PBS -l select=1:ncpus=8:mem=1500gb:cluster=elwe:scratch_local=10gb
#PBS -l walltime=168:00:00
#PBS -o /storage/brno2/home/xmach3/DynamicLearnedIndex/experiments/metacentrum-logs
#PBS -e /storage/brno2/home/xmach3/DynamicLearnedIndex/experiments/metacentrum-logs
#PBS -N job_100m_MDN_always_retrain_d10_qid

export OMP_NUM_THREADS=$PBS_NUM_PPN

export UV_INSTALL_DIR="$SCRATCHDIR/bin"
export UV_CACHE_DIR="$SCRATCHDIR/uv-cache"
export PATH="$UV_INSTALL_DIR:$PATH"

curl -LsSf https://astral.sh/uv/install.sh | sh

cd '/storage/brno2/home/xmach3/DynamicLearnedIndex' || exit 4
uv run python experiments/insert_delete_experiment.py \
    --index_config_name='metacentrum_10_10k_768_MDN_always_retrain' \
    --scenario_config_name='insert-only-100m' \
    --env_config_name='xmach3-metacentrum-100m-clustered-d10-qid' \
    &>"/storage/brno2/home/xmach3/DynamicLearnedIndex/experiments/metacentrum-logs/${PBS_JOBID}.LOG"
exit $?
