#!/bin/bash

#PBS -q default@pbs-m1.metacentrum.cz
#PBS -l select=1:ncpus=8:mem=192gb:cluster=zenon:scratch_local=10gb
#PBS -l walltime=48:00:00
#PBS -o /storage/brno2/home/xmach3/DynamicLearnedIndex/experiments/metacentrum-logs
#PBS -e /storage/brno2/home/xmach3/DynamicLearnedIndex/experiments/metacentrum-logs
#PBS -N job_10m_bucket_GBDT_regr_d10_qid_recall_09

export OMP_NUM_THREADS=$PBS_NUM_PPN

export UV_INSTALL_DIR="$SCRATCHDIR/bin"
export UV_CACHE_DIR="$SCRATCHDIR/uv-cache"
export PATH="$UV_INSTALL_DIR:$PATH"

curl -LsSf https://astral.sh/uv/install.sh | sh

cd '/storage/brno2/home/xmach3/DynamicLearnedIndex' || exit 4
uv run python experiments/insert_delete_experiment.py \
    --index_config_name='metacentrum_10_5k_768_bucket_GBDT_regr' \
    --scenario_config_name='insert-only-10m-recall-09' \
    --env_config_name='xmach3-metacentrum-10m-clustered-d10-qid' \
    &>"/storage/brno2/home/xmach3/DynamicLearnedIndex/experiments/metacentrum-logs/${PBS_JOBID}.LOG"
exit $?
