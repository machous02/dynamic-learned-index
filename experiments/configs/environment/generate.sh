#!/bin/bash

# Base configuration constants
DATASET_PATH_PREFIX="/storage/brno2/home/xmach3/datasets/vibe_imagenet"
N_QUERIES=1000
N_CLUSTERS=10
DATA_DISTRIBUTION="distribution_shift"

# Define arrays for the parameters you want to iterate over
DATASETS=("VIBE_IMAGENET" )
QUERIES_TYPES=("out-of-distribution" "in-distribution" "default")
CLUSTER_SHUFFLE_RATIOS=("0.0" "0.5" "1.0")

# Create output directory for generated YAML files
OUTPUT_DIR="/home/jan/MUNI/diplomka/DynamicLearnedIndex/experiments/configs/environment"
mkdir -p "$OUTPUT_DIR"

# Iterate over the combinations and write the YAML files
for dataset in "${DATASETS[@]}"; do
    for queries in "${QUERIES_TYPES[@]}"; do
        for ratio in "${CLUSTER_SHUFFLE_RATIOS[@]}"; do
            
            # Map queries to short tag
            if [ "$queries" == "out-of-distribution" ]; then
                q_tag="qod"
            elif [ "$queries" == "in-distribution" ]; then
                q_tag="qid"
            elif [ "$queries" == "default" ]; then
                q_tag="qde"
            fi
            
            # Format ratio into dXX format (multiply by 10 and strip decimals for printf)
            ratio_scaled=$(echo "$ratio * 10" | bc | cut -d'.' -f1)
            d_tag=$(printf "d%02.0f" "$ratio_scaled")
            
            # Lowercase dataset name for the filename
            ds_lower=$(echo "$dataset" | tr '[:upper:]' '[:lower:]')
            
            # Construct filename following the requested format
            FILENAME="${OUTPUT_DIR}/xmach3-metacentrum-${ds_lower}-clustered-${d_tag}-${q_tag}.yml"
            
            # Generate the YAML file using a heredoc
            cat << EOF > "$FILENAME"
dataset_path_prefix: "$DATASET_PATH_PREFIX"
dataset_config: "$dataset"
n_queries: $N_QUERIES
n_clusters: $N_CLUSTERS
data_distribution: "$DATA_DISTRIBUTION"
queries: "$queries"
cluster_shuffle_ratio: $ratio
EOF

            echo "Generated: $FILENAME"
        done
    done
done

echo "All configuration files successfully generated in '$OUTPUT_DIR/'."