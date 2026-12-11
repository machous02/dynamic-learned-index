#!/bin/bash

#PBS -q elixircz@pbs-m1.metacentrum.cz
#PBS -l select=1:ncpus=1:mem=200gb:cluster=elwe:scratch_local=50gb
#PBS -l walltime=12:00:00
#PBS -o /storage/brno2/home/plhis/DynamicLearnedIndex/experiments/metacentrum-logs
#PBS -e /storage/brno2/home/plhis/DynamicLearnedIndex/experiments/metacentrum-logs

set -e

cd /storage/brno2/home/plhis/DynamicLearnedIndex || exit 4
sh setup_experiment.sh
sh install_rust_dli_cold_storage.sh

COMMAND="final-cold-storage"

uv run python experiments/python2rust_experiments.py $COMMAND &>"/storage/brno2/home/plhis/DynamicLearnedIndex/experiments/metacentrum-logs/cold-storage.log"

exit $?