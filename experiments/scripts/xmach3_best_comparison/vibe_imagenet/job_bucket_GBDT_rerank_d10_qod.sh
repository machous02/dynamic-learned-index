#!/bin/bash

#PBS -q default@pbs-m1.metacentrum.cz
#PBS -l select=1:ncpus=8:mem=32gb:cluster=zenon:scratch_local=10gb
#PBS -l walltime=24:00:00
#PBS -o /storage/brno2/home/xmach3/DynamicLearnedIndex/experiments/metacentrum-logs
#PBS -e /storage/brno2/home/xmach3/DynamicLearnedIndex/experiments/metacentrum-logs
#PBS -N job_vibe_imagenet_bucket_GBDT_rerank_d10_qod

export OMP_NUM_THREADS=$PBS_NUM_PPN

export UV_INSTALL_DIR="$SCRATCHDIR/bin"
export UV_CACHE_DIR="$SCRATCHDIR/uv-cache"
export PATH="$UV_INSTALL_DIR:$PATH"

curl -LsSf https://astral.sh/uv/install.sh | sh

cd '/storage/brno2/home/xmach3/DynamicLearnedIndex' || exit 4
uv run python experiments/insert_delete_experiment.py \
    --index_config_name='metacentrum_2_1k_640_bucket_GBDT_rerank' \
    --scenario_config_name='insert-only-vibe_imagenet' \
    --env_config_name='xmach3-metacentrum-vibe_imagenet-clustered-d10-qod' \
    &>"/storage/brno2/home/xmach3/DynamicLearnedIndex/experiments/metacentrum-logs/${PBS_JOBID}.LOG"
exit $?
