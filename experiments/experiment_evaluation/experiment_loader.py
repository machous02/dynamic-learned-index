"""Shared data-loading and metadata-parsing utilities for experiment evaluation notebooks.

Usage in a notebook
-------------------
    from experiment_loader import load_experiments, SCENARIO_MAPPING

    ROOT_PATH = Path('...')
    OUT_DIR   = ROOT_PATH / 'plots'   # override as needed

    data = load_experiments(ROOT_PATH)
    search_df  = data['search']
    insert_df  = data['insert']
    delete_df  = data['delete']
    levels_df  = data['levels']
    per_query_df = data['per_query']  # empty DataFrame if no per-query stats exist
"""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

# ─────────────────────────── ordered categories ──────────────────────────────
# Used when creating pd.Categorical columns so that plots sort meaningfully.

ARITY_ORDER = [2, 3, 10]
BUCKET_ORDER = ['1k', '5k', '10k']
COMPACTION_ORDER = ['Bentley-Saxe', 'Leveling']
REBUILD_ORDER = ['No Rebuild', 'Basic Rebuild', 'Greedy Rebuild']
WORKLOAD_ORDER = ['OI', 'HI', 'MI', 'CI']
DELETE_ORDER = ['oldest', 'random', 'newest']
RETRAIN_ORDER = ['Default', 'FromScratch', 'FullRetrain']

# Dataset display names in preferred plot order.
DATASET_ORDER = [
    'LAION2B-300K',
    'LAION2B-10M',
    'LAION2B-100M',
    'deep10M',
    'imagenet',
    'llama',
]

# ─────────── user-fillable: scenario / query-distribution mapping ─────────────
# Keys: (data_distribution, query_distribution, workload) exactly as parsed from the config.
# Fill in 'scenario_id' and 'label' to match your thesis chapter structure.
# data_distribution values: 'UD' | 'clustered' | 'SD' (shifted)
# query_distribution values: 'ID' | 'IDS' | 'OOD' | 'Mixed'
# workload values: 'OI' | 'HI' | 'MI' | 'CI'
# The scenario_id is a short string used to identify the scenario in filenames and code.

SCENARIO_MAPPING: dict[tuple[str, str, str], dict[str, str]] = {
    ('UD', 'ID', 'OI'): {'scenario_id': 'UI', 'label': 'Uniform Insert'},
    ('UD', 'ID', 'HI'): {'scenario_id': 'HI', 'label': 'Heavy Insert'},
    ('UD', 'ID', 'MI'): {'scenario_id': 'MI', 'label': 'Medium Insert'},
    ('UD', 'ID', 'CI'): {'scenario_id': 'CI', 'label': 'Constant Insert'},
    ('SD', 'IDS', 'OI'): {'scenario_id': 'S-ID', 'label': 'Shift with IDQ'},
    ('SD', 'OOD', 'OI'): {'scenario_id': 'S-OOD', 'label': 'Shift with ODQ'},
    ('SD', 'Mixed', 'OI'): {'scenario_id': 'S-Mix', 'label': 'Shift with Mixed Q'},
}

# ─────────────────────────── internal mappings ───────────────────────────────

_BUCKET_LABELS: dict[int, str] = {
    1000: '1k',
    5000: '5k',
    10000: '10k',
}

# delete_batch_ratio → workload label.  Closest key wins.
_WORKLOAD_LABELS: dict[float, str] = {
    0.0: 'OI',
    0.1: 'HI',
    0.5: 'MI',
    1.0: 'CI',
}

# String values from the RebuildStrategy enum ('no_rebuild', ...)
_REBUILD_MAP: dict[str, str] = {
    'no_rebuild': 'No Rebuild',
    'basic_rebuild': 'Basic Rebuild',
    'greedy_rebuild': 'Greedy Rebuild',
}

# Lowercase class-name fragment → display name for compaction strategy
_COMPACTION_MAP: dict[str, str] = {
    'bentley_saxe': 'Bentley-Saxe',
    'bentleysaxe': 'Bentley-Saxe',
    'leveling': 'Leveling',
}

SEC_TO_MSEC = 1_000
MSEC_TO_SEC = 1 / SEC_TO_MSEC

# ─────────────────────────── private helpers ─────────────────────────────────


def _bucket_to_label(size: int) -> str:
    return _BUCKET_LABELS.get(size, str(size))


def _map_workload(ratio: float) -> str:
    """Map a delete_batch_ratio float to the nearest workload label."""
    closest = min(_WORKLOAD_LABELS, key=lambda k: abs(k - ratio))
    return _WORKLOAD_LABELS[closest]


def _map_dataset_identifier(identifier: str) -> str:
    """Prepend 'LAION2B-' when the identifier is a plain size like '10M' or '300K'."""
    if re.fullmatch(r'[0-9]+[KkMmBb]?', identifier):
        return f'LAION2B-{identifier.upper()}'
    return identifier


def _map_data_distribution(raw_value: str) -> str:
    """Normalise the DataDistribution enum *value* string.

    'distribution_shift' → 'shifted'; everything else is returned as-is (lowercase).
    """
    v = raw_value.lower()
    if v == 'distribution_shift':
        return 'SD'
    if v == 'uniform':
        return 'UD'
    if v == 'clustered':
        return 'CD'
    return v


def _map_query_distribution(raw_value: str, data_distribution: str) -> str:
    """Normalise the QueryDistribution enum *value* string.

    'default' → 'in-distribution' for uniform and 'out-of-distribution' for shifted/clustered.
    Everything else is returned as-is (lowercase).
    """
    v = raw_value.lower()
    if v == 'default':
        if data_distribution in ('UD', 'uniform'):
            return 'ID'
        return 'Mixed'
    if v == 'in-distribution':
        if data_distribution in ('UD', 'uniform'):
            return 'ID'
        return 'IDS'
    if v == 'out-of-distribution':
        return 'OOD'
    return v


def _clean_retrain_strategy_name(full_class_name: str) -> str:
    """Strip common suffixes from a retrain strategy class name.

    Examples
    --------
    'FromScratchRetrainStrategy' → 'FromScratch'
    'DefaultRetrainStrategy'     → 'Default'
    'FullRetrainStrategy'        → 'FullRetrain'

    """
    for suffix in ('RetrainStrategy', 'Strategy'):
        if full_class_name.endswith(suffix):
            return full_class_name[: -len(suffix)]
    return full_class_name


# ─────────────────────────── config parser ───────────────────────────────────


def parse_experiment_config(exp_dir: Path) -> dict:  # noqa: PLR0912 C901
    """Parse ``experiment_config.txt`` and return a flat metadata dict.

    All fields are extracted with regex from the pprint representation of
    ``ExperimentConfig``.  Missing fields are simply omitted from the result.

    Args:
        exp_dir: Path to a single experiment result directory.

    Returns:
        Dict of metadata columns ready to be stamped onto DataFrames.

    """
    config_path = exp_dir / 'experiment_config.txt'
    if not config_path.exists():
        return {}

    text = config_path.read_text(encoding='utf-8', errors='replace')
    meta: dict = {}

    # ── arity ─────────────────────────────────────────────────────────────────
    if m := re.search(r'\barity=(\d+)', text):
        meta['arity'] = int(m.group(1))

    # ── bucket_size (first dim of bucket_shape) ───────────────────────────────
    if m := re.search(r'bucket_shape=\((\d+),', text):
        meta['bucket_size'] = _bucket_to_label(int(m.group(1)))

    # ── compaction strategy ───────────────────────────────────────────────────
    if m := re.search(r"compaction_strategy=<class '.*?\.([\w]+)'", text):
        raw = m.group(1).lower()
        meta['compaction'] = _COMPACTION_MAP.get(raw, m.group(1))

    # ── rebuild strategy (use enum string value directly) ─────────────────────
    if m := re.search(r"rebuild_strategy=<RebuildStrategy\.\w+:\s*'([^']+)'", text):
        meta['rebuild_strategy'] = _REBUILD_MAP.get(m.group(1), m.group(1))

    # ── dataset identifier ────────────────────────────────────────────────────
    if m := re.search(r"identifier='([^']+)'", text):
        meta['dataset'] = _map_dataset_identifier(m.group(1))

    # ── delete direction (use enum string value) ───────────────────────────────
    if m := re.search(r"delete_from=<DeleteFrom\.\w+:\s*'([^']+)'", text):
        meta['delete_from'] = m.group(1)  # 'random' | 'oldest' | 'newest'

    # ── workload label (derived from delete_batch_ratio) ─────────────────────
    if m := re.search(r'delete_batch_ratio=([\d.]+)', text):
        meta['workload'] = _map_workload(float(m.group(1)))

    # ── retrain strategy (object repr — must use class name) ──────────────────
    if m := re.search(r'retrain_strategy=<dli\.config\.train_config\.([\w]+)', text):
        meta['retrain_strategy'] = _clean_retrain_strategy_name(m.group(1))

    # ── data distribution (use enum string value) ─────────────────────────────
    if m := re.search(r"data_distribution=<DataDistribution\.\w+:\s*'([^']+)'", text):
        meta['data_distribution'] = _map_data_distribution(m.group(1))
    else:
        print(f'Warning [{exp_dir.name}]: data_distribution not found in config, defaulting to "UD".')
        meta['data_distribution'] = 'UD'
    dd = meta['data_distribution']

    # ── query distribution (use enum string value) ────────────────────────────
    if m := re.search(r"queries=<QueryDistribution\.\w+:\s*'([^']+)'", text):
        meta['query_distribution'] = _map_query_distribution(m.group(1), dd)
    else:
        print(f'Warning [{exp_dir.name}]: query_distribution not found in config, defaulting to "ID".')
        meta['query_distribution'] = 'ID'

    # ── scenario_id / label from SCENARIO_MAPPING ─────────────────────────────
    if 'data_distribution' in meta and 'query_distribution' in meta:
        key = (meta['data_distribution'], meta['query_distribution'], meta.get('workload', ''))
        if key not in SCENARIO_MAPPING:
            print(f'Warning: scenario key {key} not found in SCENARIO_MAPPING. Using unmapped default.')
            scenario = {'scenario_id': f'{key}', 'label': f'{key} - UNMAPPED'}
        else:
            scenario = SCENARIO_MAPPING[key]
        meta['scenario_id'] = scenario.get('scenario_id', '')
        meta['label'] = scenario.get('label', '')

    # ── training hyperparameters ───────────────────────────────────────────────
    if m := re.search(r'\bepochs=(\d+)', text):
        meta['epochs'] = int(m.group(1))

    if m := re.search(r'\blr=([\d.eE+\-]+)', text):
        meta['lr'] = float(m.group(1))

    if m := re.search(r'\bbalance=(True|False)', text):
        meta['balance'] = m.group(1) == 'True'

    if m := re.search(r'\bearly_stopping=(True|False)', text):
        meta['early_stopping'] = m.group(1) == 'True'

    return meta


# ─────────────────────────── directory loader ────────────────────────────────


def load_experiment_dir(dir_path: Path) -> dict[str, pd.DataFrame] | None:  # noqa: C901
    """Load all result CSVs from one experiment directory.

    Requires ``experiment.log`` to be present (proof the experiment completed).
    Per-query statistics from the highest available batch are loaded when found;
    if absent the 'per_query' entry is an empty DataFrame.

    Args:
        dir_path: Path to a single experiment result directory.

    Returns:
        Dict with keys 'search', 'insert', 'delete', 'levels', 'per_query',
        or ``None`` if the directory is not a valid experiment.

    """
    if not (dir_path / 'experiment.log').exists():
        return None

    meta = {'version_id': dir_path.name, **parse_experiment_config(dir_path)}

    # For each key try candidate filenames in order; use the first that exists.
    _FILE_CANDIDATES: dict[str, list[str]] = {
        'search': ['search_df.csv'],
        'insert': ['build_insert_df.csv', 'build_df.csv'],
        'delete': ['build_delete_df.csv'],
        'levels': ['levels.csv'],
    }
    frames: dict[str, pd.DataFrame] = {}
    for key, candidates in _FILE_CANDIDATES.items():
        loaded = False
        for filename in candidates:
            path = dir_path / filename
            if path.exists():
                df = pd.read_csv(path)
                for col, val in meta.items():
                    df[col] = val
                # ── derived columns ───────────────────────────────────────────
                if key == 'insert' and 'n_object_operations' in df.columns and 'total_time' in df.columns:
                    df['IPS'] = df['n_object_operations'] / df['total_time'].replace(0, float('nan'))
                if key == 'delete' and 'n_object_operations' in df.columns and 'total_time' in df.columns:
                    df['DPS'] = df['n_object_operations'] / df['total_time'].replace(0, float('nan'))
                if key == 'search' and 'queries_per_second' in df.columns:
                    df = df.rename(columns={'queries_per_second': 'QPS'})
                frames[key] = df
                loaded = True
                break
        if not loaded:
            frames[key] = pd.DataFrame()

    # Per-query statistics: load from ALL batch folders and concatenate.
    batches = sorted(
        int(p.name.split('_')[1]) for p in dir_path.iterdir() if p.is_dir() and p.name.startswith('batch_')
    )
    per_query_parts = []
    for b in batches:
        path = dir_path / f'batch_{b}' / 'per_query_statistics.csv'
        if path.exists():
            pq = pd.read_csv(path)
            for col, val in meta.items():
                pq[col] = val
            per_query_parts.append(pq)
    per_query = pd.concat(per_query_parts, ignore_index=True) if per_query_parts else pd.DataFrame()

    frames['per_query'] = per_query
    return frames


# ─────────────────────────── root loader ─────────────────────────────────────


def load_experiments(root_path: Path, *, load_per_query: bool = True) -> dict[str, pd.DataFrame]:  # noqa: C901
    """Load and concatenate all experiment directories under ``root_path``.

    Non-experiment subdirectories (no ``experiment.log``) are skipped with a
    warning.  Missing CSV files within a valid experiment are silently ignored
    (the corresponding DataFrame will be empty).

    Args:
        root_path: Root directory containing individual experiment subdirectories.
        load_per_query: If False, skip loading per-query batch CSVs and return
            an empty DataFrame for the 'per_query' key.  Speeds up loading when
            per-query statistics are not needed.

    Returns:
        Dict with keys 'search', 'insert', 'delete', 'levels', 'per_query'.
        Each value is a DataFrame concatenated across all loaded experiments,
        with categorical columns applied for ordered plotting.

    """
    buckets: dict[str, list[pd.DataFrame]] = {k: [] for k in ('search', 'insert', 'delete', 'levels', 'per_query')}
    version_order: list[str] = []

    for dir_path in sorted(root_path.iterdir()):
        if not dir_path.is_dir():
            continue
        result = load_experiment_dir(dir_path)
        if result is None:
            print(f'Skipping {dir_path.name}: no experiment.log found.')
            continue
        version_order.append(dir_path.name)
        for key, df in result.items():
            if key == 'per_query' and not load_per_query:
                continue
            if not df.empty:
                buckets[key].append(df)

    def _concat(lst: list[pd.DataFrame]) -> pd.DataFrame:
        return pd.concat(lst, ignore_index=True) if lst else pd.DataFrame()

    all_dfs = {k: _concat(v) for k, v in buckets.items()}

    # Apply categorical ordering
    cat_cols: dict[str, list] = {
        'arity': ARITY_ORDER,
        'bucket_size': BUCKET_ORDER,
        'dataset': DATASET_ORDER,
        'compaction': COMPACTION_ORDER,
        'rebuild_strategy': REBUILD_ORDER,
        'workload': WORKLOAD_ORDER,
        'delete_from': DELETE_ORDER,
        'retrain_strategy': RETRAIN_ORDER,
        'version_id': version_order,
    }
    for df in all_dfs.values():
        if df.empty:
            continue
        for col, cats in cat_cols.items():
            if col in df.columns:
                df[col] = pd.Categorical(df[col], categories=cats, ordered=True)

    return all_dfs


if __name__ == '__main__':
    ROOT_PATH = Path('C:\\Users\\emmas\\OneDrive\\coda\\final_experiments\\dli')
    data = load_experiments(ROOT_PATH)
    search_df = data['search']
    insert_df = data['insert']
    delete_df = data['delete']
    levels_df = data['levels']
    per_query_df = data['per_query']

    print(f'Loaded {len(search_df)} search rows across {search_df["version_id"].nunique()} experiments.')
    print(f'Per-query data available: {not per_query_df.empty}')
    if not search_df.empty:
        print(
            search_df[
                [
                    'version_id',
                    'workload',
                    'data_distribution',
                    'query_distribution',
                    'scenario_id',
                    'arity',
                    'bucket_size',
                    'compaction',
                    'delete_from',
                    'rebuild_strategy',
                    'retrain_strategy',
                    'search_strategy',
                ]
            ]
            .drop_duplicates()
            .to_string(index=False)
        )
