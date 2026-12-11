#!/bin/bash

#PBS -l select=1:ncpus=8:mem=300gb:cluster=zenon:scratch_local=10gb
#PBS -l walltime=72:00:00
#PBS -o /storage/brno12-cerit/home/emma/dli/experiments/metacentrum-logs
#PBS -e /storage/brno12-cerit/home/emma/dli/experiments/metacentrum-logs

export OMP_NUM_THREADS=$PBS_NUM_PPN

curl -LsSf https://astral.sh/uv/install.sh | sh
source "${HOME}/.local/bin/env"

trap 'rm -rf $SCRATCHDIR/*' EXIT
export TMPDIR=$SCRATCHDIR
export UV_CACHE_DIR=$SCRATCHDIR/uv-cache

cd '/storage/brno12-cerit/home/emma/dli/DynamicLearnedIndex' || exit 4
uv run python experiments/lmi_dynamic_experiment.py \
    --index_config_name='lmi_baseline' \
    --scenario_config_name='exp2_constant_insert_random_delete' \
    --env_config_name='metacentrum-10M' \
    &>"/storage/brno12-cerit/home/emma/dli/experiments/metacentrum-logs/${PBS_JOBID}.LOG"
exit $?