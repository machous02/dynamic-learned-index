#!/bin/bash

#PBS -q elixircz@pbs-m1.metacentrum.cz
#PBS -l select=1:ncpus=4:mem=20gb:cluster=elwe:scratch_local=10gb
#PBS -l walltime=4:00:00
#PBS -o /storage/brno2/home/plhis/DynamicLearnedIndex/experiments/metacentrum-logs
#PBS -e /storage/brno2/home/plhis/DynamicLearnedIndex/experiments/metacentrum-logs

set -e

cd /storage/brno2/home/plhis/DynamicLearnedIndex || exit 4
sh setup_experiment.sh
sh install_rust_dli.sh

cd '/storage/brno2/home/plhis/DynamicLearnedIndex' || exit 4
uv run python experiments/insert_delete_experiment.py \
    --index_config_name='bs_10_10k' \
    --scenario_config_name='exp1-insert-only' \
    --env_config_name='vibe_imagenet' \
    --index_type='rust' \
    --dtype='f16' \
    --experiment_dir="/storage/brno2/home/plhis/DynamicLearnedIndex/experiments/results/final_experiments/first_round/bentley-saxe/rust/bs_10_10k_imagenet" \
    &>"/storage/brno2/home/plhis/DynamicLearnedIndex/experiments/metacentrum-logs/${PBS_JOBID}.LOG"
exit $?