#!/bin/bash

DATASET="300k"
SHAPE="10_500"

# Define your controlling variables as arrays
INDICES=("bucket_GBDT_rank" "bucket_GBDT_regr" "bucket_MLP_MR" "bucket_linear_MR" "bucket_oracle" "MDN")
DATASETS=("d00" "d05" "d10")
QUERIES=("qde" "qid" "qod")

# Directory where generated job scripts will be saved
SCRIPT_DIR="/home/jan/MUNI/diplomka/DynamicLearnedIndex/experiments/scripts/router_comparison/$DATASET/"
mkdir -p "$SCRIPT_DIR"

# Loop through all combinations of index, data, and queries
for index in "${INDICES[@]}"; do
    for data in "${DATASETS[@]}"; do
        for query in "${QUERIES[@]}"; do
            
            script_name="$SCRIPT_DIR/job_${index}_${data}_${query}.sh"
            
            # Generate the job script using a heredoc
            cat << EOF > "$script_name"
#!/bin/bash

#PBS -l select=1:ncpus=8:mem=32gb:cluster=tyra
#PBS -l walltime=24:00:00
#PBS -o /storage/brno2/home/xmach3/DynamicLearnedIndex/experiments/metacentrum-logs
#PBS -e /storage/brno2/home/xmach3/DynamicLearnedIndex/experiments/metacentrum-logs
#PBS -N job_${index}_${data}_${query}

export OMP_NUM_THREADS=\$PBS_NUM_PPN

curl -LsSf https://astral.sh/uv/install.sh | sh
source "\${HOME}/.local/bin/env"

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
ALPHAS=("0" "001" "01" "03")

# Loop through all combinations of index, data, and queries
for index in "${INDICES[@]}"; do
    for data in "${DATASETS[@]}"; do
        for query in "${QUERIES[@]}"; do
            for alpha in "${ALPHAS[@]}"; do
                script_name="$SCRIPT_DIR/job_${index}_${data}_${query}_alpha${alpha}.sh"
                
                # Generate the job script using a heredoc
                cat << EOF > "$script_name"
#!/bin/bash

#PBS -l select=1:ncpus=8:mem=32gb:cluster=tyra
#PBS -l walltime=24:00:00
#PBS -o /storage/brno2/home/xmach3/DynamicLearnedIndex/experiments/metacentrum-logs
#PBS -e /storage/brno2/home/xmach3/DynamicLearnedIndex/experiments/metacentrum-logs
#PBS -N job_${index}_${data}_${query}_alpha${alpha}

export OMP_NUM_THREADS=\$PBS_NUM_PPN

curl -LsSf https://astral.sh/uv/install.sh | sh
source "\${HOME}/.local/bin/env"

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

echo "All scripts have been successfully generated in $SCRIPT_DIR"
