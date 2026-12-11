#!/bin/bash

# DATASET="100m"
# SHAPE="10_10k_768"
# QUEUE="elixircz"
# MEM="1500gb"
# CPUS="8"
# CLUSTER="elwe"
# HOURS="168"

# DATASET="deep1b"
# SHAPE="10_1k_96"
# QUEUE="default"
# MEM="32gb"
# CPUS="8"
# CLUSTER="zenon"
# HOURS="48"

# DATASET="vibe_llama"
# SHAPE="3_1k_128"
# QUEUE="default"
# MEM="32gb"
# CPUS="8"
# CLUSTER="zenon"
# HOURS="24"

# DATASET="10m"
# SHAPE="10_5k_768"
# QUEUE="default"
# MEM="192gb"
# CPUS="8"
# CLUSTER="zenon"
# HOURS="48"

DATASET="vibe_imagenet"
SHAPE="2_1k_640"
QUEUE="default"
MEM="32gb"
CPUS="8"
CLUSTER="zenon"
HOURS="24"

# Define your controlling variables as arrays
INDICES=("level_GBDT_regr" "bucket_GBDT_regr" "bucket_GBDT_rerank")
DATASETS=("d00" "d10")
QUERIES=("qid" "qod")

# Directory where generated job scripts will be saved
SCRIPT_DIR="/home/jan/MUNI/diplomka/DynamicLearnedIndex/experiments/scripts/xmach3_best_comparison/$DATASET/"
mkdir -p "$SCRIPT_DIR"

# Loop through all combinations of index, data, and queries
for index in "${INDICES[@]}"; do
    for data in "${DATASETS[@]}"; do
        for query in "${QUERIES[@]}"; do
            
            script_name="$SCRIPT_DIR/job_${index}_${data}_${query}.sh"
            
            # Generate the job script using a heredoc
            cat << EOF > "$script_name"
#!/bin/bash

#PBS -q ${QUEUE}@pbs-m1.metacentrum.cz
#PBS -l select=1:ncpus=${CPUS}:mem=${MEM}:cluster=${CLUSTER}:scratch_local=10gb
#PBS -l walltime=${HOURS}:00:00
#PBS -o /storage/brno2/home/xmach3/DynamicLearnedIndex/experiments/metacentrum-logs
#PBS -e /storage/brno2/home/xmach3/DynamicLearnedIndex/experiments/metacentrum-logs
#PBS -N job_${DATASET}_${index}_${data}_${query}

export OMP_NUM_THREADS=\$PBS_NUM_PPN

export UV_INSTALL_DIR="\$SCRATCHDIR/bin"
export UV_CACHE_DIR="\$SCRATCHDIR/uv-cache"
export PATH="\$UV_INSTALL_DIR:\$PATH"

curl -LsSf https://astral.sh/uv/install.sh | sh

cd '/storage/brno2/home/xmach3/DynamicLearnedIndex' || exit 4
uv run python experiments/insert_delete_experiment.py \\
    --index_config_name='metacentrum_${SHAPE}_${index}' \\
    --scenario_config_name='insert-only-${DATASET}' \\
    --env_config_name='xmach3-metacentrum-${DATASET}-clustered-${data}-${query}' \\
    &>"/storage/brno2/home/xmach3/DynamicLearnedIndex/experiments/metacentrum-logs/\${PBS_JOBID}.LOG"
exit \$?
EOF

            echo "Generated: $script_name"
        done
    done
done

INDICES=("MSD")
DATASETS=("d00")
QUERIES=("qid" "qod")
ALPHAS=("0" "01" "001" "03")

# Loop through all combinations of index, data, and queries
for index in "${INDICES[@]}"; do
    for data in "${DATASETS[@]}"; do
        for query in "${QUERIES[@]}"; do
            for alpha in "${ALPHAS[@]}"; do
                
                script_name="$SCRIPT_DIR/job_${index}_${data}_${query}_${alpha}.sh"
                
                # Generate the job script using a heredoc
                cat << EOF > "$script_name"
#!/bin/bash

#PBS -q ${QUEUE}@pbs-m1.metacentrum.cz
#PBS -l select=1:ncpus=${CPUS}:mem=${MEM}:cluster=${CLUSTER}:scratch_local=10gb
#PBS -l walltime=${HOURS}:00:00
#PBS -o /storage/brno2/home/xmach3/DynamicLearnedIndex/experiments/metacentrum-logs
#PBS -e /storage/brno2/home/xmach3/DynamicLearnedIndex/experiments/metacentrum-logs
#PBS -N job_${DATASET}_${index}_${data}_${query}_${alpha}

export OMP_NUM_THREADS=\$PBS_NUM_PPN

export UV_INSTALL_DIR="\$SCRATCHDIR/bin"
export UV_CACHE_DIR="\$SCRATCHDIR/uv-cache"
export PATH="\$UV_INSTALL_DIR:\$PATH"

curl -LsSf https://astral.sh/uv/install.sh | sh

cd '/storage/brno2/home/xmach3/DynamicLearnedIndex' || exit 4
uv run python experiments/insert_delete_experiment.py \\
    --index_config_name='metacentrum_${SHAPE}_${index}' \\
    --scenario_config_name='insert-only-${DATASET}-alpha-${alpha}' \\
    --env_config_name='xmach3-metacentrum-${DATASET}-clustered-${data}-${query}' \\
    &>"/storage/brno2/home/xmach3/DynamicLearnedIndex/experiments/metacentrum-logs/\${PBS_JOBID}.LOG"
exit \$?
EOF

                echo "Generated: $script_name"
            done
        done
    done
done
