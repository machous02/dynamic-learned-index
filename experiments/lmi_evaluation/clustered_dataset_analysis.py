import argparse
import datetime
import random
import sys
from pathlib import Path

from dli.config.index import IndexConfig
from dli.result import DliBuildResult
from dli.statistic import FrameworkCompactionStatistics
from dli.storage.bucket import Bucket
from experiments.experiment_evaluation.evaluation import plot_recall_diagnostics

sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import plotly.graph_objects as go
import torch
from cli import DeleteFrom
from config import ExperimentConfig, ScenarioConfig
from datasets import (
    SUPPORTED_DATASETS,
    Batch,
    ClusteredDataset,
    DataDistribution,
    Dataset,
    DynamicDatasetConfig,
    QueryDistribution,
)
from loguru import logger
from sklearn.decomposition import PCA
from torch import Tensor

from dli.compaction_strategy import SUPPORTED_COMPACTION_STRATEGIES
from dli.compaction_strategy.compaction_strategy import RebuildStrategy
from dli.config import train_config
from dli.config.dli import DLIConfig
from dli.config.search import SearchConfig
from dli.dynamic_learned_index import DynamicLearnedIndex
from dli.faiss_facade import SUPPORTED_DISTANCE_FUNCTIONS
from dli.learned_index.learned_metric_index import LearnedMetricIndex
from dli.search_strategy import ModelDrivenNormalizedSearchStrategy
from experiments.environment_utils import log_build_stats, log_experiment_info
from experiments.experiment_utils import compute_ground_truth, run_single_search

""" Experiment for analysis of LMI degradation under different
    insert patterns, compared to a custom-built DLI with a fixed index structure.

    The current settings define running the experiment locally,
    with the 300K LAION2B dataset downloaded in the ./data directory.
    Results are saved in timestamped subdirectories of ./experiments/lmi_evaluation/experiment_results.
"""


########### CONFIGURABLE PARAMETERS ###########
## SEARCH
Q_SIZE = 1000
K = 30

## INDEX
ARITY = 3
SAMPLE_SIZE = 0
BATCHES = [191100, 72900, 24300, 8100, 2700, 900]

# Data distributions
UNIFORM_INSERT_RATIO = 0.1
SLIGHT_SHIFT_INITIAL_CLUSTERS = [2, 3, 4]
EXTREME_SHIFT_INITIAL_CLUSTERS = [0]

################################################

########### EXPERIMENT SETUP ###########
# change at your own risk

SEED = 42
OUT_DIR = Path(
    f'./experiments/lmi_evaluation/experiment_results/{datetime.datetime.now(tz=datetime.UTC).strftime("%Y%m%d_%H%M%S")}'
)
PLOT_MAX = 100

## Dataset
N_CLUSTERS = 10
DATASET_CONFIG = DynamicDatasetConfig(
    dataset_config=SUPPORTED_DATASETS['300K'],
    queries=QueryDistribution.DEFAULT,
    data_distribution=DataDistribution.CLUSTERED,
)
PATH_PREFIX = './data'
SCENARIO = {'filename': 'empty', 'initial_batch_ratio': 0}
UNIFORM_SCENARIO = {'filename': 'empty', 'initial_batch_ratio': 0, 'batches': 1}
ENV = {'filename': 'empty'}

logger.remove()
logger.add(sys.stderr, level='INFO')


def set_seed(seed: int) -> None:
    """Set random seeds for Python, NumPy, and PyTorch for reproducibility.

    Args:
        seed: Integer seed value.

    """
    random.seed(seed)
    np.random.seed(seed)  # noqa: NPY002
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def plot_batches(
    batches: list,  # list of tensors/arrays, one per batch
    labels: list | None = None,  # optional batch names
) -> None:
    """Project multiple batches of vectors to 2D with PCA and save an interactive HTML plot.

    Args:
        batches: Vectors to plot, one array or Tensor per batch, each shape ``(N_i, D)``.
        labels: Optional display names for each batch; defaults to ``Cluster i``.

    """
    # Convert tensors to numpy if needed
    arrays = []
    for b in batches:
        if hasattr(b, 'detach'):  # torch.Tensor
            b = b.detach().cpu().numpy()  # noqa: PLW2901
        arrays.append(np.array(b))

    sizes = [a.shape[0] for a in arrays]
    all_vecs = np.concatenate(arrays, axis=0)  # (total_N, D)

    # --- Projection ---

    reducer = PCA(n_components=2)
    projected = reducer.fit_transform(all_vecs)
    axis_label = ('PC1', 'PC2')

    # --- Plot ---
    fig = go.Figure()

    start = 0
    for i, size in enumerate(sizes):
        pts = projected[start : start + size]
        name = labels[i] if labels else f'Cluster {i}'
        fig.add_trace(
            go.Scatter(
                x=pts[:, 0],
                y=pts[:, 1],
                mode='markers',
                name=name,
                marker={'size': 10, 'opacity': 0.9},
                legendgroup=name,
            )
        )
        start += size

    fig.update_layout(
        title='Cluster distribution projected to 2D with PCA',
        xaxis_title=axis_label[0],
        yaxis_title=axis_label[1],
        legend={'itemclick': 'toggle', 'itemdoubleclick': 'toggleothers'},
    )
    fig.write_html(OUT_DIR / 'clusters.html')


def plot_clusters(dataset: ClusteredDataset) -> None:
    """Plot up to 100 vectors from each cluster of a clustered dataset.

    Args:
        dataset: Loaded ``ClusteredDataset`` whose batches represent individual clusters.

    """
    clusters = [b.X[:PLOT_MAX] for b in dataset.batches]
    labels = [f'Cluster {i}' for i in range(len(clusters))]
    plot_batches(clusters, labels=labels)


def get_index_config(arity: int = ARITY) -> DLIConfig:
    """Build a ``DLIConfig`` using the module-level constants.

    Args:
        arity: DLI arity

    Returns:
        DLI configuration with Bentley-Saxe compaction and no rebuild.

    """
    return DLIConfig(
        index_class=LearnedMetricIndex,
        arity=arity,
        bucket_shape=(1, 768),
        buffer_size=1,
        distance_function=SUPPORTED_DISTANCE_FUNCTIONS['inner-product'],
        sample_threshold=SAMPLE_SIZE,
        compaction_strategy=SUPPORTED_COMPACTION_STRATEGIES['bentley-saxe'],
        deletion_method='oid_to_bucket',  # type: ignore
        search_strategies=['MDN_SS'],
        rebuild_strategy=RebuildStrategy('no_rebuild'),
        train_config=train_config.DEFAULT_TRAIN_CONFIG,
    )


def get_experiment_config(initial_batches: list[int], n_candidates: int, arity: int) -> ExperimentConfig:
    """Build an ``ExperimentConfig`` for a single-strategy search evaluation.

    Args:
        initial_batches: List of batch sizes used to populate the scenario config.
        n_candidates: Number of candidates to visit during search.
        arity: Index arity, forwarded to ``get_index_config``.

    Returns:
        Fully populated experiment configuration.

    """
    return ExperimentConfig(
        dataset_path_prefix=Path(PATH_PREFIX),
        dataset_config=DATASET_CONFIG,
        dli_config=get_index_config(arity),
        scenario_config=ScenarioConfig(
            initial_batch=0,
            delete_batch_ratio=0.0,
            n_candidates=n_candidates,
            delete_from=DeleteFrom.OLDEST,  # type: ignore
            search_configs=[SearchConfig(ModelDrivenNormalizedSearchStrategy, K, n_candidates, 8, 4, True, K + 1)],
            batch_sizes=initial_batches,
        ),
        commit_hash='abc123',
        dirty_state=False,
        save_per_operation_data=True,
    )


def lmi_simulation_experiment(
    initial_batches: list[Batch],
    inserted_batches: list[Batch],
    initial_batches_ids: list[int],
    total_size: int,
    Q: Tensor,
    identifier: str,
    arity: int = ARITY,
) -> None:
    """Run an LMI simulation: insert initial batches, search, then insert remaining batches and search again.

    Builds a single-level LMI, inserts ``initial_batches`` first and evaluates recall,
    then inserts ``inserted_batches`` and evaluates again.

    Args:
        initial_batches: Batches inserted before the first search evaluation.
        inserted_batches: Batches inserted before the second search evaluation.
        initial_batches_ids: Batch size list passed to the experiment config.
        total_size: Total number of objects, used to set the level capacity.
        Q: Query vectors, shape ``(n_queries, d)``.
        identifier: Name for the output directory and experiment ID.
        arity: Number of buckets in the single level (``arity ** 1``).

    """
    _, exp_dir, exp_id = init_experiment_environment(identifier)

    experiment_config = get_experiment_config(initial_batches_ids, total_size, arity)
    log_experiment_info(exp_id, exp_dir, experiment_config)
    index = DynamicLearnedIndex(experiment_config.dli_config)

    new_level = index.config.index_class(
        IndexConfig(
            index=1,
            n_buckets=pow(arity, 1),
            distance_function=index.config.distance_function,
            bucket_shape=(total_size, index.config.bucket_shape[1]),
            sample_threshold=index.config.sample_threshold,
            n_training_samples=None,
            train_config=index.config.train_config,
            deletion_method=index.config.deletion_method,
        ),
    )
    index.levels.append(new_level)
    inserted_X, inserted_I = None, None
    for i, batches in enumerate([initial_batches, inserted_batches]):
        level = index.levels[0]
        inserted_X, inserted_I = insert_batches_to_level(
            index,
            batches,
            level,
            inserted_X,
            inserted_I,
            exp_dir,
        )

        index.db_size = len(inserted_I)
        k = experiment_config.scenario_config.search_configs[0].k

        if i == 1:
            _, GT_I = compute_ground_truth(inserted_X, inserted_I, Q, index.get_distance_function(), k)
            run_single_search(index, experiment_config, Q, i, exp_dir, GT_I)


def init_experiment_environment(
    identifier: str,
) -> tuple[torch.Generator, Path, str]:
    """Set up the output directory, seed all RNGs, and generate an experiment ID.

    Args:
        identifier: Short name for the experiment, used as the subdirectory name.

    Returns:
        ``(generator, exp_dir, exp_id)`` — seeded PyTorch generator, output path,
        and timestamped experiment ID string.

    """
    set_seed(SEED)
    g = torch.Generator()
    g.manual_seed(SEED)

    exp_dir = OUT_DIR / identifier
    exp_dir.mkdir(parents=True, exist_ok=True)
    exp_id = OUT_DIR.name
    return g, exp_dir, exp_id


def custom_index_structure_experiment(
    batches: list[Batch],
    Q: Tensor,
    identifier: str,
    arity: int,
    batch_sizes: list[int],
    total_size: int,
) -> None:
    """Run an experiment with a pre-decided multi-level index structure.

    Allocates one level per batch (lowest first), inserts each batch into its
    designated level, and evaluates recall after the final batch is inserted.

    Args:
        batches: Data batches to insert, one per level.
        Q: Query vectors, shape ``(n_queries, d)``.
        identifier: Name for the output directory and experiment ID.
        arity: Controls the number of buckets at each level (``arity ** (i+1)``).
        batch_sizes: Size of each batch, forwarded to the experiment config.
        total_size: Total number of objects, used to set per-level capacity.

    """
    _, exp_dir, exp_id = init_experiment_environment(identifier)

    experiment_config = get_experiment_config(batch_sizes, total_size, arity)
    log_experiment_info(exp_id, exp_dir, experiment_config)
    index = DynamicLearnedIndex(experiment_config.dli_config)

    for i, b in enumerate(batches):
        new_level = index.config.index_class(
            IndexConfig(
                index=i,
                n_buckets=pow(arity, i + 1),
                distance_function=index.config.distance_function,
                bucket_shape=(total_size, index.config.bucket_shape[1]),
                sample_threshold=index.config.sample_threshold,
                # sum of all objects in the upper levels
                n_training_samples=len(b.X),
                train_config=index.config.train_config,
                deletion_method=index.config.deletion_method,
            ),
        )
        index.levels.append(new_level)

    inserted_X, inserted_I = None, None
    for i, b in enumerate(batches):
        level = index.levels[-i - 1]

        inserted_X, inserted_I = insert_batches_to_level(
            index,
            [b],
            level,
            inserted_X,
            inserted_I,
            exp_dir,
        )

        index.db_size += len(b.X)
        k = experiment_config.scenario_config.search_configs[0].k

        if i == len(batches) - 1:
            _, GT_I = compute_ground_truth(inserted_X, inserted_I, Q, index.get_distance_function(), k)
            run_single_search(index, experiment_config, Q, b.index, exp_dir, GT_I)


def insert_batches_to_level(
    index: DynamicLearnedIndex,
    batches: list[Batch],
    level: LearnedMetricIndex,
    current_X: Tensor | None,
    current_I: Tensor | None,
    exp_dir: Path,
) -> tuple[Tensor, Tensor, int]:
    """Insert one or more batches into a specific level and accumulate the running set of inserted objects.

    Args:
        index: Index whose stats are collected and saved after insertion.
        batches: Batches to insert into ``level``.
        level: Target level to insert into.
        current_X: Accumulated vectors from prior insertions, or ``None`` for the first call.
        current_I: Accumulated IDs from prior insertions, or ``None`` for the first call.
        exp_dir: Directory where build statistics are saved.

    Returns:
        ``(all_X, all_I)`` — the full accumulated set after this insertion.

    """
    n_operations = 0
    to_be_inserted = []
    for batch in batches:
        n_X, n_I = batch.X, batch.I
        data = Bucket(
            bucket_shape=level.config.bucket_shape,
            deletion_method=level.config.deletion_method,
            level_index=level.index,
            idx=0,  # bucket index within the level, can be 0 since we insert all at once
        )
        data.insert(n_X, n_I)
        to_be_inserted.append(data)
        n_operations += len(n_X)
        if current_I is None:
            current_I = n_I
            current_X = n_X
        else:
            current_I = torch.cat((current_I, n_I), dim=0)
            current_X = torch.cat((current_X, n_X), dim=0)

    _, train_stats = level.insert(to_be_inserted)

    compact_stats = FrameworkCompactionStatistics(
        total_model_training_time=train_stats.training_statistics.total_time,
        total_compaction_time=0,
        allocated_new_level=True,
        new_level_alloction_time=0,
        n_retrained_indexes=0,
        insertion_statistics=[train_stats],
        total_time=train_stats.total_time,
    )

    build_result = DliBuildResult(train_stats.total_time, index.collect_stats(), 'insert', [compact_stats])
    build_result.batch = -1
    build_result.n_operations = n_operations
    log_build_stats(build_result, n_operations)
    build_result.save_data(exp_dir)

    return current_X, current_I


def lmi_degradation_experiment(arity: int, batch_sizes: list[int]) -> None:
    """Run the full suite of LMI degradation experiments.

    Loads clustered and uniform datasets, then runs:
    - ``dli_snapshot``: custom multi-level DLI with pre-defined batches
    - ``uniform_insert``: LMI baseline trained on all uniform data
    - ``uniform_insert``: LMI with with initial UNIFORM_INSERT_RATIO batch of data then remaining uniform data inserted
    - ``slight_shift``: LMI with SLIGHT_SHIFT_INITIAL_CLUSTERS initial clusters then remaining clusters inserted
    - ``extreme_shift``: LMI with EXTREME_SHIFT_INITIAL_CLUSTERS initial cluster then remaining clusters inserted

    Args:
        arity: Index tree arity used for all experiments.
        batch_sizes: Per-level batch sizes for the DLI snapshot experiment.

    """
    global SAMPLE_SIZE  # noqa: PLW0603
    total_buckets = sum(pow(arity, i) for i in range(1, len(batch_sizes) + 1))

    # prepare datasets
    clustered = ClusteredDataset(DATASET_CONFIG, PATH_PREFIX, N_CLUSTERS)
    clustered.initialize(SCENARIO, ENV, True)
    queries = clustered.Q[:Q_SIZE]
    clusters = clustered.batches
    plot_clusters(clustered)

    uniform_dataset = Dataset(DATASET_CONFIG, PATH_PREFIX)
    uniform_dataset.initialize(UNIFORM_SCENARIO, ENV, True)
    uniform_batches = uniform_dataset.batches

    full_size = len(clustered.X)
    SAMPLE_SIZE = full_size

    # DLI Experiment with custom index structure
    batches = _get_custom_batches(clustered, batch_sizes)
    custom_index_structure_experiment(batches, queries, 'dli_snapshot', arity, batch_sizes, full_size)

    # LMI Experiments
    ## Baseline with all data, also trains on all data
    lmi_simulation_experiment(
        [uniform_batches[0]],
        [],
        [len(uniform_batches[0].X)],
        full_size,
        queries,
        'static_baseline',
        total_buckets,
    )

    SAMPLE_SIZE = 0  # The following simulations fall back to default sample size

    ## Inserts with uniform distribution
    b1_size, b2_size = (
        int(len(uniform_dataset.X) * UNIFORM_INSERT_RATIO),
        int(len(uniform_dataset.X) * (1 - UNIFORM_INSERT_RATIO)),
    )
    batches = _get_custom_batches(uniform_dataset, [b1_size, b2_size])
    lmi_simulation_experiment(
        [batches[0]], [batches[1]], [b1_size, b2_size], full_size, queries, 'uniform_insert', total_buckets
    )

    ## Distribution shift inserts
    ### Slight shift
    b1 = [clusters[i] for i in SLIGHT_SHIFT_INITIAL_CLUSTERS]
    b2 = [clusters[i] for i in range(len(clusters)) if i not in SLIGHT_SHIFT_INITIAL_CLUSTERS]
    lmi_simulation_experiment(b1, b2, SLIGHT_SHIFT_INITIAL_CLUSTERS, full_size, queries, 'slight_shift', total_buckets)

    ### Extreme shift
    b1 = [clusters[i] for i in EXTREME_SHIFT_INITIAL_CLUSTERS]
    b2 = [clusters[i] for i in range(len(clusters)) if i not in EXTREME_SHIFT_INITIAL_CLUSTERS]
    lmi_simulation_experiment(
        b1, b2, EXTREME_SHIFT_INITIAL_CLUSTERS, full_size, queries, 'extreme_shift', total_buckets
    )


def _get_custom_batches(dataset: Dataset, batch_sizes: list[int]) -> list[Batch]:
    """Slice a dataset's vectors into contiguous batches of specified sizes.

    Args:
        dataset: Source dataset whose ``X`` and ``I`` tensors are sliced.
        batch_sizes: Size of each batch in order.

    Returns:
        List of ``Batch`` objects covering the first ``sum(batch_sizes)`` objects.

    """
    batches = []
    start_idx = 0
    for i, size in enumerate(batch_sizes):
        end_idx = start_idx + size
        batches.append(
            Batch(
                X=dataset.X[start_idx:end_idx],
                I=dataset.I[start_idx:end_idx],
                delete_I=None,
                Q=None,
                GT=None,
                index=i,
            )
        )
        start_idx = end_idx
    return batches


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--arity', type=int, default=ARITY)
    parser.add_argument('--batch-sizes', type=int, nargs='+', default=BATCHES)
    args = parser.parse_args()
    OUT_DIR.mkdir(exist_ok=True)
    lmi_degradation_experiment(args.arity, args.batch_sizes)
    print(f'Experiment results saved to {OUT_DIR}')
    plot_recall_diagnostics(OUT_DIR)
    print(f'Plots saved to {OUT_DIR}')
