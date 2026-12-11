#!/bin/bash

#PBS -l select=1:ncpus=8:mem=150gb:scratch_local=10gb
#PBS -l walltime=4:00:00
#PBS -o /storage/brno2/home/plhis/DynamicLearnedIndex/experiments/metacentrum-logs
#PBS -e /storage/brno2/home/plhis/DynamicLearnedIndex/experiments/metacentrum-logs

set -e

cd /storage/brno2/home/plhis/DynamicLearnedIndex || exit 4
sh setup_experiment.sh
sh install_rust_dli.sh
COMMAND="final-recall-variance"

uv run python experiments/python2rust_experiments.py $COMMAND &>"/storage/brno2/home/plhis/DynamicLearnedIndex/experiments/metacentrum-logs/${COMMAND}.LOG"
exit $?