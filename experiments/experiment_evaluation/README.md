# Experiment Evaluation

Tools for loading and visualizing results produced by the experiment scripts. Results are read from the `experiments/results/` directory by default

## Entry point: `individual_evaluation.py`

Generates per-experiment and combined HTML plots from one or more experiment result directories. The input root-path should be a folder
containing experiment folders.

```shell
uv run python experiments/experiment_evaluation/individual_evaluation.py \
  --root-path experiments/results/<experiment-id> \ # defaults to \experiments\results
  [--out-dir path/to/output] # defaults to root path if not provided
```

**Outputs:**
- `<out-dir>/plots/individual_results_<version_id>.html` — one interactive plot per experiment version
- `<out-dir>/plots/master_results.html` — all experiments combined in a single view

Each plot shows per-batch recall, build time, insert throughput, and index level statistics.
Optional flags `--no-master` and `--no-individual` to only generate  one type of files.



## `evaluation.py`
Plots recall diagnostics including partitioning and routing quality for a given set of experiments. 

. Configure by editing the `ROOT_PATH` and `INCLUDE_SEARCH_STRATEGIES` constants at the top of the file, then run directly:

```shell
uv run python experiments/experiment_evaluation/evaluation.py
```

The `ROOT_PATH` should contain folders with experiment results, including the `per_query*` statistics.
Note: If the experiments did not reach recall 100% at the end of search, the routing and partitioning quality
diagnostics will not be perfectly accurate.


## `experiment_loader.py`

Shared data-loading utilities, imported by both `individual_evaluation.py` and `evaluation.py`.

Key function:
```python
from experiment_loader import load_experiments

data = load_experiments(ROOT_PATH)
search_df    = data['search']
insert_df    = data['insert']
delete_df    = data['delete']
levels_df    = data['levels']
per_query_df = data['per_query']
```

Also exposes ordered categorical constants (`ARITY_ORDER`, `BUCKET_ORDER`, `COMPACTION_ORDER`, etc.) used to ensure consistent plot axis ordering.

## Cross-level search evaluation

The subdirectory `xmach3` contains code used for the DLI Cross-Level search thesis, authored by Jan Mach with Google Gemini assistence.
