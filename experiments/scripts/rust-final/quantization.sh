#!/bin/bash

#PBS -q elixircz@pbs-m1.metacentrum.cz
#PBS -l select=1:ncpus=4:mem=150gb:cluster=elwe:scratch_local=10gb
#PBS -l walltime=12:00:00
#PBS -o /storage/brno2/home/plhis/DynamicLearnedIndex/experiments/metacentrum-logs
#PBS -e /storage/brno2/home/plhis/DynamicLearnedIndex/experiments/metacentrum-logs

set -e

cd /storage/brno2/home/plhis/DynamicLearnedIndex || exit 4
sh setup_experiment.sh
sh install_rust_dli.sh
COMMAND="final-quantization"

SEED=1 uv run python experiments/python2rust_experiments.py $COMMAND &>"/storage/brno2/home/plhis/DynamicLearnedIndex/experiments/metacentrum-logs/${COMMAND}.LOG"
SEED=2 uv run python experiments/python2rust_experiments.py $COMMAND &>"/storage/brno2/home/plhis/DynamicLearnedIndex/experiments/metacentrum-logs/${COMMAND}.LOG"
SEED=3 uv run python experiments/python2rust_experiments.py $COMMAND &>"/storage/brno2/home/plhis/DynamicLearnedIndex/experiments/metacentrum-logs/${COMMAND}.LOG"
SEED=4 uv run python experiments/python2rust_experiments.py $COMMAND &>"/storage/brno2/home/plhis/DynamicLearnedIndex/experiments/metacentrum-logs/${COMMAND}.LOG"
SEED=5 uv run python experiments/python2rust_experiments.py $COMMAND &>"/storage/brno2/home/plhis/DynamicLearnedIndex/experiments/metacentrum-logs/${COMMAND}.LOG"
SEED=6 uv run python experiments/python2rust_experiments.py $COMMAND &>"/storage/brno2/home/plhis/DynamicLearnedIndex/experiments/metacentrum-logs/${COMMAND}.LOG"
SEED=7 uv run python experiments/python2rust_experiments.py $COMMAND &>"/storage/brno2/home/plhis/DynamicLearnedIndex/experiments/metacentrum-logs/${COMMAND}.LOG"
SEED=8 uv run python experiments/python2rust_experiments.py $COMMAND &>"/storage/brno2/home/plhis/DynamicLearnedIndex/experiments/metacentrum-logs/${COMMAND}.LOG"
SEED=9 uv run python experiments/python2rust_experiments.py $COMMAND &>"/storage/brno2/home/plhis/DynamicLearnedIndex/experiments/metacentrum-logs/${COMMAND}.LOG"
SEED=10 uv run python experiments/python2rust_experiments.py $COMMAND &>"/storage/brno2/home/plhis/DynamicLearnedIndex/experiments/metacentrum-logs/${COMMAND}.LOG"
exit $?