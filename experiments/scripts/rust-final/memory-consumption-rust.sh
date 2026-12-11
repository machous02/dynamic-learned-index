#!/bin/bash

#PBS -q elixircz@pbs-m1.metacentrum.cz
#PBS -l select=1:mem=200gb:cluster=elwe:scratch_local=10gb
#PBS -l walltime=4:00:00
#PBS -o /storage/brno2/home/plhis/DynamicLearnedIndex/experiments/metacentrum-logs
#PBS -e /storage/brno2/home/plhis/DynamicLearnedIndex/experiments/metacentrum-logs

set -e

cd /storage/brno2/home/plhis/DynamicLearnedIndex || exit 4
sh setup_experiment.sh
sh install_rust_dli.sh

COMMAND="final-memory-consumption"
IMPL="rust"


source .venv/bin/activate

python experiments/python2rust_experiments.py $COMMAND $IMPL > "script_output.log" 2>&1 &
MAIN_PID=$!
pidstat -r 1 -p $MAIN_PID > "/storage/brno2/home/plhis/DynamicLearnedIndex/experiments/metacentrum-logs/${COMMAND}_${IMPL}_MEM.log" &
wait $MAIN_PID

exit $?