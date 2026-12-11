#!/bin/bash

DATASET="10m"
SHAPE="10_5k_768"
QUEUE="default"
CPUS="8"
MEM="192gb"
CLUSTER="zenon"
HOURS="24"

# Directory where generated job scripts will be saved
SCRIPT_DIR="/home/jan/MUNI/diplomka/DynamicLearnedIndex/experiments/scripts/xmach3_msd_comparison/$DATASET/"
mkdir -p "$SCRIPT_DIR"

# Define your controlling variables as arrays
INDICES=("alpha_oracle" "alpha_GBDT_regr")
DATASETS=("d00" "d05" "d10")
QUERIES=("qde" "qid" "qod")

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

# Define your controlling variables as arrays
INDICES=("MSD")
DATASETS=("d00" "d05" "d10")
QUERIES=("qde" "qid" "qod")
ALPHAS=("0" "0001" "001" "01" "03" "05" "07")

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
