# Dynamic Learned Index

[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)
[![pre-commit](https://img.shields.io/badge/pre--commit-enabled-brightgreen?logo=pre-commit)](https://github.com/pre-commit/pre-commit)
[![CI](https://github.com/Coda-Research-Group/DynamicLearnedIndex/actions/workflows/ci.yml/badge.svg)](https://github.com/Coda-Research-Group/DynamicLearnedIndex/actions/workflows/ci.yml)

An index for similarity search in high dimensional vectors, supporting incremental insert and delete operations.

## Overview

The Dynamic Learned Index (DLI) manages a set of static learned indexes (levels). A learned model (trained with PyTorch) is used on each level to organize vectors into buckets and route queries.
Search inside buckets is implemented via Faiss.
As new vectors are inserted, the index merges and retrains incrementally using various compaction strategie.

This repository contains the original DLI implementation (authored by Emma Sommerová), extended for the needs of the Cross-Level Search thesis (by Jan Mach, code writing assisted by Google Gemini). The extensions are listed in the **Cross-Level search extensions** section. The extensions can be used with the same experimental framework as the original implementation.

## Installation

This project requires **Python 3.12** and uses [uv](https://docs.astral.sh/uv/) to manage the environment.

```shell
# Install uv
curl -LsSf https://astral.sh/uv/install.sh | sh
# On Windows:
# powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"

# Install dependencies and create the virtual environment
uv sync

# Install the package
uv pip install -e .
```

For development:

```shell
uv sync --extra dev
uv run pre-commit install
```

## Datasets

Datasets are stored under `data/` and prepared using helper scripts in `experiments/dataset_helpers/`. 

### LAION 300K (768d, inner product)

Download only base vectors, queries are attached in the repository. If queries are not available, you
can run in-distribution query experiments (see experiment configs)

```shell
uv run python experiments/dataset_helpers/laion_300k.py
```

To create distribution shift version of the LAION dataset

``` shell
uv run python ./data/create_distribution_shift_dataset.py ./data/laion2B-en-clip768v2-n=300K.h5 10
```

### DEEP1B 10M (96d, L2)

```shell
uv run python experiments/dataset_helpers/deep1b.py
```

### VIBE ImageNet (640d, inner product)

```shell
uv run python experiments/dataset_helpers/vibe_imagenet.py
```

### VIBE LLaMA (128d, inner product)

```shell
uv run python experiments/dataset_helpers/vibe_llama.py
```

All download scripts support **resuming interrupted downloads** automatically.

## Running Experiments

Experiments are driven by three configuration files:

| Config type | Location | Controls |
|---|---|---|
| Index | `experiments/configs/index/` | DLI architecture, compaction strategy, training |
| Scenario | `experiments/configs/experiment-scenario/` | Number of batches, insert/delete ratios |
| Environment | `experiments/configs/environment/` | Dataset path and which dataset to use |

For more details see the config files in `experiments/configs/`.

### Basic usage

```shell
uv run python experiments/insert_delete_experiment.py \
  --index_config_name <index> \
  --scenario_config_name <scenario> \
  --env_config_name <environment>
```

### Local example (LAION 300K)

```shell
uv run python experiments/insert_delete_experiment.py \
  --index_config_name local \
  --scenario_config_name single-insert-300k \
  --env_config_name local
```

Available local environment configs: `local`, `local-deep1b`, `local-vibe-imagenet`, `local-vibe-llama`.

All the other configs are environment independent (the `local` index config indicates a smaller
architecture, more suitable for small datasets.)

### Local example - MSD strategy

```shell
uv run python experiments/insert_delete_experiment.py \
  --index_config_name local_msd \
  --scenario_config_name insert-only-300k \
  --env_config_name local
```

## Configuration Reference

For the definition of allowed config structure and values, see `experiments\configs\README.md`.
To see configurations used for running experiments described in the thesis, see `experiments\scripts`

## Results

Experiment results are saved to `experiments/results/<experiment-id>/` and include logs, per-batch recall and throughput. And a summary interactive .html file.

For comparing multiple experiment, the summary file can be generated as decribed in `experiments/experiment_evaluation`

## Repository Structure

The repository has three main folders: `data/`, `experiments/`, and `src/`.

### `data/`

Stores datasets. Each dataset lives in its own subdirectory (`deep1b/`, `vibe_imagenet/`, `vibe_llama/`, `laion_300k/`). The folder is populated by the helper scripts in `experiments/dataset_helpers/` and is otherwise empty in the repository.

### `experiments/`

Main entry points for experiments

| File / folder | Purpose |
|---|---|
| `insert_delete_experiment.py` | Main entry point for DLI experiments |
| `hnsw_dynamic_experiment.py` | HNSW baseline (FAISS implementation) |
| `hnswlib_dynamic_experiment.py` | HNSW baseline (hnswlib implementation) |
| `ivfFlat_dynamic_experiment.py` | IVFFlat baseline (FAISS implementation) |
| `lmi_dynamic_experiment.py` | LMI baseline |


Subfolders
| `configs/` | YAML config files (index, scenario, environment) |
| `dataset_helpers/` | Download and conversion scripts for each dataset |
| `experiment_evaluation/` | Result loading, cross-experiment comparison plots |
| `lmi_evaluation/` | LMI-specific recall degradation analysis |
| `scripts` | Scripts used for experiments on Metacentrum, as described in the thesis text. |

Other notable components

 `experiment_utils.py` - Core experiment loop (`batch_search`) .
 `config.py` / `config_utils.py` / `cli.py`  - define the allowed config sturcture and values, experiment parameters etc.

### `src/dli/`

The core index functionality, and helper classes.

`dynamic_learned_index.py`  - contains the core `DynamicLearnedIndex` functionality.

`learned_index/learned_metric_index` - contains extended LMI implementation. 

`abstract_index.py` - defines interface for index to be used in the dynamic experiments.

## Cross-Level search extensions

For the needs of the Cross-Level thesis, the original implementation has been extended by:

- The Learned Scorer Framework, where:
  - The scorer itself is implemented via `router` and `regressor` classes, where `router` determines the approach (bucket-based BLS, level-based LLS), and `regressor` determines model and paradigm used (e.g. direct regresion with GBDT).
  - The reservoir is implemented in `query_reservoir`.
  - Neighbor caching is implemented via `neighbor cache`.

- The individual bucket selection strategies (BLS, LLS, MSD), in `dynamic_learned_index`.
- Statistics maintaining for both learned and non-learned strategies (`dynamic_learned_index`, `bentley_saxe`, `object_container`).
- Code used for visualization of the evaluated approaches, in `experiment_evaluation/xmach3'

All of the original code is authored by Emma Sommerová, and the additions by Jan Mach, with the assistance of Google Gemini.
