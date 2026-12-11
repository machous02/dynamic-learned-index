# Experiment Configs

Configuration files are split into three categories, each passed as a named argument to the experiment scripts.

## Index configs (`index/`)

Define the DLI architecture and training. The file name encodes the key parameters:

- `bs_<arity>_<bucket_size>` — Bentley-Saxe compaction strategy
- `level_<arity>_<bucket_size>` — Leveling compaction strategy
- `local` — small architecture for local testing on 300K dataset

Suffix variants:
- `_search` — includes all search strategies
- `_basic_rebuild` / `_greedy_rebuild` / `_no_rebuild` — rebuild strategy after deletion
- `_earlyStop_scratchRetrain` / `_earlyStop_fullRetrain` — early stopping + retrain strategy
- `_balanceTrain` — enables class balancing during training

**Parameters:**

| Parameter | Description |
|---|---|
| `arity` | Growth factor of DLI |
| `bucket_shape` | `[buffer_size, dimensionality]` | # as described in the thesis, bucket size is dynamic not enforces
| `distance_function` | `"inner-product"` or `"L2"` |
| `sample_threshold` | Minimum objects used for training |
| `compaction_strategy` | `"bentley-saxe"` or `"leveling"` |
| `rebuild_strategy` | `"no_rebuild"`, `"basic_rebuild"`, or `"greedy_rebuild"` |
| `train_config.epochs` | Training epochs per compaction |
| `train_config.lr` | Learning rate |
| `train_config.retrain_strategy` | `"scratch"` as defualt, otherwise see `SUPPORTED_RETRAIN_STRATEGIES` |
| `train_config.balance_classes` | Whether to balance bucket sizes during training |
| `train_config.early_stopping.patience` | Stop training after how many non-improving iterations? |
| `train_config.early_stopping.validation_split_ratio` | How much of the training data to use for early stopping validation. |
| `router_type` | What router to use for the LSF ("level-router", "bucket-router", and oracle variants), see `router` |
| `router_config.distance_function` | What distance function the scorer should use. |
| `router_config.regressor_type` | What model and paradigm should the scorer be (e.g. GBDT), see `regressor` |
| `router_config.regressor_config.used_features` | A list of features used for scoring. See `regressor_features.py` for supported features. |
| `router_config.regressor_config.scale` | "none", "both", "features", "labels" - what to standardize |
| `router_config.regressor_config.hidden_layers` | A list of hidden layer sizes for MLP |
| `router_config.regressor_config.train_config` | Same optiones as the index train_config |
| `router_config.regressor_config.loss_fn` | What loss function should be used for the scorer. (e.g. MSE) For GBDT-based approaches, this is reflected in the objective where applicable. |
| `router_config.regressor_config.loss_fn_params` | Keyword arguments for the loss function, if applicable. |
| `router_config.query_reservoir_config` | `capacity`, `dim` and `init` settings. See `query_reservoir.py` |
| `router_config.n_candidates` | Candidate budget for ground-truth computation. |
| `always_search_buffer` | Boolean indicating whether buffer is prepended (true), or treated as any other bucket. |
| `maintain_statistics` | Whether statistics are maintained for learned scoring. Can slow down insertion throughput of non-learned approaches. |
| `recalculate_centroid`` | If statistics are not recalculated, whether centroid is. Used with MSD. |
| `cache_k` | k used for the training query cache |
| `num_threads` | Number of threads used while training the index |

## Scenario configs (`experiment-scenario/`)

Define the workload — how many batches, insert/delete ratio, and search parameters

**Naming conventions:**

| Prefix | Meaning |
|---|---|
| `single-insert` | One batch, no deletes |
| `insert-only` | Multiple batches, no deletes |
| `constant-size` | Insert + delete to maintain constant index size |
| `heavy-insert` / `medium-insert` | High/medium insert volume with deletes |
| `exp1-*` | Experiment 1 scenarios (insert-only) |
| `exp2-*` | Experiment 2 scenarios (insert + delete combinations) |

**Parameters:**

| Parameter | Description |
|---|---|
| `batches` | Number of insert batches |
| `initial_batch_ratio` | Fraction of dataset pre-loaded before experiment starts (`0` = none) |
| `delete_ratio` | Fraction of each batch to delete after inserting (`0` = no deletes, `1` = delete all inserted) |
| `delete_from` | `"oldest"`, `"newest"`, or `"random"` |
| `search.k` | Number of nearest neighbours to retrieve |
| `search.n_candidates` | Candidate pool size passed to FAISS |
| `search.faiss_max_threads` | FAISS thread count |
| `search.python_max_workers` | Python thread pool size for search |
| `search.alpha` | Alpha for MSD search |

## Environment configs (`environment/`)

Define which dataset to use and where it lives.

**Local configs** (point to `./data/`):

| File | Dataset |
|---|---|
| `local.yml` | LAION 300K |
| `local-deep1b.yml` | DEEP1B 10M |
| `local-vibe-imagenet.yml` | VIBE ImageNet |
| `local-vibe-llama.yml` | VIBE LLaMA |
| `local-clustered-id.yml` / `local-clustered-ood.yml` | LAION 300K, clustered distribution |
| `local-shift-id.yml` / `local-shift-ood.yml` | LAION 300K, distribution shift |

**Metacentrum configs** point to absolute paths on the cluster and are not usable locally.

**Parameters:**

| Parameter | Description |
|---|---|
| `dataset_path_prefix` | Path to the folder containing dataset files |
| `dataset_config` | Dataset key — one of `300K`, `10M`, `100M`, `DEEP1B_10M`, `VIBE_IMAGENET`, `VIBE_LLAMA` |
| `n_queries` | Max queries per batch (optional, defaults to all available) |
| `queries` | `"default"` (load from file) or `"in-distribution"`, `out-of-distribution`|
| `data_distribution` | `"uniform"`, `"clustered"`, or `"distribution_shift"` (optional) |
| `n_clusters` | Number of clusters, required when `data_distribution` is `"clustered"` |
| `cluster_shuffle_ratio` | An optional fraction specifying how much of the inserted data should follow the specified distribution, and how much should be sampled uniformly at random. |

Distributions other than `default` queries and `uniform` data are supoorted only for the LAION datasets for which `data\create_distribution_shift.py` has been run.

## External index configs (`external-index/`)

Minimal placeholder files for `hnws.yml`, `ivffflat.yml`, and `lmi_baseline.yml`. The actual index parameters for these baselines are hardcoded in their respective experiment scripts, except for LMI which can use the same config structure as DLI and ignores not applicable parameters.
