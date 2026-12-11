# Experiment Scripts

Main entry points for running DLI experiments and baselines. All scripts share the same three CLI arguments and use the same config system — see [`configs/README.md`](configs/README.md) for the full config reference.

## Scripts

| Script | What it runs |
|---|---|
| `insert_delete_experiment.py` | DLI (Dynamic Learned Index) |
| `lmi_dynamic_experiment.py` | LMI baseline |
| `hnsw_dynamic_experiment.py` | HNSW baseline (via FAISS) |
| `ivfFlat_dynamic_experiment.py` | IVFFlat baseline (via FAISS) |
| `precompute_ground_truth.py` | Precompute and cache per-batch ground truth |

## Usage

```shell
uv run python experiments/<script>.py \
  --index_config_name <index> \
  --scenario_config_name <scenario> \
  --env_config_name <environment>
```

Results are saved to `experiments/results/<experiment-id>/`.

## Running locally

```shell
# DLI
uv run python experiments/insert_delete_experiment.py \
  --index_config_name local \
  --scenario_config_name single-insert-300k \
  --env_config_name local

# LMI baseline
uv run python experiments/lmi_dynamic_experiment.py \
  --index_config_name lmi_baseline \
  --scenario_config_name single-insert-300k \
  --env_config_name local

# HNSW baseline
uv run python experiments/hnsw_dynamic_experiment.py \
  --index_config_name hnws \
  --scenario_config_name single-insert-300k \
  --env_config_name local

# IVFFlat baseline
uv run python experiments/ivfFlat_dynamic_experiment.py \
  --index_config_name ivffflat \
  --scenario_config_name single-insert-300k \
  --env_config_name local
```

Available local environment configs: `local`, `local-deep1b`, `local-vibe-imagenet`, `local-vibe-llama`.
After creating a distribution shift dataset, you can also adjust the configs to used different data
and query distributions.

## Running on Metacentrum

First, set up the environment (only needed once):

```shell
cd DynamicLearnedIndex

export TMPDIR=/storage/brno12-cerit/home/<user>/DynamicLearnedIndex/tmp
export CACHE_DIR=/storage/brno12-cerit/home/<user>/DynamicLearnedIndex/cache
mkdir -p $TMPDIR $CACHE_DIR

curl -LsSf https://astral.sh/uv/install.sh | sh
source $HOME/.local/bin/env

uv sync --cache-dir $CACHE_DIR
uv pip install -e .
```

Then update the metacentrum environment configs in `configs/environment/` to point to your dataset paths (the existing configs point to the original author's storage paths). Run experiments the same way as locally, replacing the env config:

```shell
uv run python experiments/insert_delete_experiment.py \
  --index_config_name bs_10_5k \
  --scenario_config_name insert-only-10M \
  --env_config_name metacentrum-10M
```

Available metacentrum environment configs: `metacentrum-300k`, `metacentrum-10M`, `metacentrum-100M`, `metacentrum-10M-clustered`, `deep1b-10M`, `vibe_imagenet`, `vibe_llama`, and the `10M_clustered_*` / `10M_shift_*` distribution shift variants.

> **Note:** The metacentrum configs contain absolute paths to shared datasets.

## Precomputing ground truth

For large datasets, precomputing ground truth once avoids recomputing it on every run:

```shell
uv run python experiments/precompute_ground_truth.py \
  --scenario_config_name insert-only-10M \
  --env_config_name metacentrum-10M
```

Precomputed batches are stored in `PRECOMPUTED_DATA_ROOT_DIR` (set in `datasets.py`) and loaded automatically on subsequent runs of the same scenario/environment combination. For using it, change hardcoded path.

## Adding a new baseline

1. Create a class implementing `AbstractDynamicIndex` (`src/dli/abstract_index.py`)
2. Add a placeholder config file under `configs/external-index/`, or configure a config schema in config_utils.py and implement mapping.
3. Add a builder function with the signature `Callable[[CLIArguments], tuple[AbstractDynamicIndex, DynamicIndexConfig]]`
4. Call `experiment_utils.batch_search(__file__, your_builder)` as the entry point
