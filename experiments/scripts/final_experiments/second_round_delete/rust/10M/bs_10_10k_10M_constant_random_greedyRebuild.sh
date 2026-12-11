#!/bin/bash

#PBS -q elixircz@pbs-m1.metacentrum.cz
#PBS -l select=1:ncpus=4:mem=170gb:cluster=elwe:scratch_local=10gb
#PBS -l walltime=72:00:00
#PBS -o /storage/brno2/home/plhis/DynamicLearnedIndex/experiments/metacentrum-logs
#PBS -e /storage/brno2/home/plhis/DynamicLearnedIndex/experiments/metacentrum-logs

set -e
cd /storage/brno2/home/plhis/DynamicLearnedIndex || exit 4
sh setup_experiment.sh
sh install_rust_dli.sh

cd '/storage/brno2/home/plhis/DynamicLearnedIndex' || exit 4
uv run python experiments/insert_delete_experiment.py \
    --index_config_name='bs_10_10k_greedy_rebuild' \
    --scenario_config_name='exp2_constant_insert_random_delete' \
    --env_config_name='metacentrum-10M-sisap2024' \
    --index_type='rust' \
    --dtype='f16' \
    --experiment_dir='/storage/brno2/home/plhis/DynamicLearnedIndex/experiments/final_experiments/second_round_delete/rust/10M/bs_10_10k_10M_constant_random_greedyRebuild' \
    &>"/storage/brno2/home/plhis/DynamicLearnedIndex/experiments/metacentrum-logs/${PBS_JOBID}.LOG"
exit $?