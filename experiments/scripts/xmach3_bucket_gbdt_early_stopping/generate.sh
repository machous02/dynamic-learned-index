#!/bin/bash

DATASET="10m"
SHAPE="10_5k_768"
QUEUE="default"
CPUS="8"
MEM="192gb"
CLUSTER="zenon"
HOURS="48"


# Define your controlling variables as arrays
INDICES=("bucket_GBDT_regr")
DATASETS=("d00" "d05" "d10")
QUERIES=("qde" "qid" "qod")
RECALLS=("08" "09")

# Directory where generated job scripts will be saved
SCRIPT_DIR="/home/jan/MUNI/diplomka/DynamicLearnedIndex/experiments/scripts/xmach3_bucket_gbdt_early_stopping/$DATASET/"
mkdir -p "$SCRIPT_DIR"

# Loop through all combinations of index, data, and queries
for index in "${INDICES[@]}"; do
    for data in "${DATASETS[@]}"; do
        for query in "${QUERIES[@]}"; do
            for recall in "${RECALLS[@]}"; do
                # Generate the job script name based on the current combination
                script_name="$SCRIPT_DIR/job_${index}_${data}_${query}_recall_${recall}.sh"
                
                # Generate the job script using a heredoc
                cat << EOF > "$script_name"
#!/bin/bash

#PBS -q ${QUEUE}@pbs-m1.metacentrum.cz
#PBS -l select=1:ncpus=${CPUS}:mem=${MEM}:cluster=${CLUSTER}:scratch_local=10gb
#PBS -l walltime=${HOURS}:00:00
#PBS -o /storage/brno2/home/xmach3/DynamicLearnedIndex/experiments/metacentrum-logs
#PBS -e /storage/brno2/home/xmach3/DynamicLearnedIndex/experiments/metacentrum-logs
#PBS -N job_${DATASET}_${index}_${data}_${query}_recall_${recall}

export OMP_NUM_THREADS=\$PBS_NUM_PPN

export UV_INSTALL_DIR="\$SCRATCHDIR/bin"
export UV_CACHE_DIR="\$SCRATCHDIR/uv-cache"
export PATH="\$UV_INSTALL_DIR:\$PATH"

curl -LsSf https://astral.sh/uv/install.sh | sh

cd '/storage/brno2/home/xmach3/DynamicLearnedIndex' || exit 4
uv run python experiments/insert_delete_experiment.py \\
    --index_config_name='metacentrum_${SHAPE}_${index}' \\
    --scenario_config_name='insert-only-${DATASET}-recall-${recall}' \\
    --env_config_name='xmach3-metacentrum-${DATASET}-clustered-${data}-${query}' \\
    &>"/storage/brno2/home/xmach3/DynamicLearnedIndex/experiments/metacentrum-logs/\${PBS_JOBID}.LOG"
exit \$?
EOF

                echo "Generated: $script_name"
            done
        done
    done
done
