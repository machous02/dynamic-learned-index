#!/bin/bash

#PBS -q elixircz@pbs-m1.metacentrum.cz
#PBS -l select=1:ncpus=8:mem=150gb:cluster=elwe:scratch_local=10gb
#PBS -l walltime=4:00:00
#PBS -o /storage/brno2/home/plhis/DynamicLearnedIndex/experiments/metacentrum-logs
#PBS -e /storage/brno2/home/plhis/DynamicLearnedIndex/experiments/metacentrum-logs

set -e

cd /storage/brno2/home/plhis/DynamicLearnedIndex || exit 4
sh setup_experiment.sh
sh install_rust_dli.sh
COMMAND="final-pareto-frontier"
IMPL="rust-bulk"
ARITY=10
BUCKET_SIZE=10000
DATASET="VIBE_LLAMA"


uv run python experiments/python2rust_experiments.py $COMMAND $IMPL $ARITY $BUCKET_SIZE $DATASET &>"/storage/brno2/home/plhis/DynamicLearnedIndex/experiments/metacentrum-logs/${COMMAND}_${IMPL}_${ARITY}_${BUCKET_SIZE}_${DATASET}.LOG"
exit $?