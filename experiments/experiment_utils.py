from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
from cli import CLIArguments, DeleteFrom, map_index_type_to_class, parse_arguments
from config import ExperimentConfig, ScenarioConfig
from config_utils import (
    _ENVIRONMENT_CONFIG,
    _EXPERIMENT_CONFIG,
    _INDEX_CONFIG,
    load_and_validate_config_data,
)
from environment_utils import (
    init_environment,
    load_dataset,
    log_build_stats,
    log_experiment_info,
    log_search_stats,
)
from loguru import logger
from torch import Tensor

from dli.compaction_strategy import SUPPORTED_COMPACTION_STRATEGIES
from dli.compaction_strategy.compaction_strategy import RebuildStrategy
from dli.config import (
    DLIConfig,
    QueryReservoirConfig,
    RegressorConfig,
    RouterConfig,
    SearchConfig,
)
from dli.config.dli import SUPPORTED_DELETION_METHODS, DynamicIndexConfig
from dli.config.train_config import (
    DEFAULT_TRAIN_CONFIG,
    SUPPORTED_RETRAIN_STRATEGIES,
    EarlyStoppingConfig,
    TrainConfig,
)
from dli.faiss_facade import SUPPORTED_DISTANCE_FUNCTIONS, DistanceFunction, knn
from dli.learned_index import LearnedMetricIndex
from dli.loss_functions import SUPPORTED_LOSS_FUNCTIONS
from dli.regressor import SUPPORTED_REGRESSORS
from dli.router import SUPPORTED_ROUTERS
from dli.search_strategy import SUPPORTED_SEARCH_STRATEGIES
from dli.utils import measure_memory_usage
from dli.visualization.plots import (
    plot_experiment_results,
)
from experiments.experiment_evaluation.individual_evaluation import generate_individual

if TYPE_CHECKING:
    from collections.abc import Callable

    from datasets import Batch, Dataset, DatasetConfig

    from dli.abstract_index import AbstractDynamicIndex
    from dli.dynamic_learned_index import DynamicLearnedIndex
    from dli.result import BuildResult, ExperimentSearchResult

"""Utility functions for setting up and running dynamic experiments.
Contains the main batch experiment loop - batch_search function.
"""


def build_dli_from_yml(args: CLIArguments, dataset_config: DatasetConfig) -> tuple[DynamicLearnedIndex, DLIConfig]:
    """Build a DynamicLearnedIndex and its configuration from YAML files.

    Args:
        args: CLI arguments containing the index config file name and dtype.
        dataset_config: Dataset configuration used to set the distance function and dimensionality.

    Returns:
        ``(index, dli_config)`` — the constructed index and its configuration.

    """
    index_yml = load_and_validate_config_data(_INDEX_CONFIG, args.index_config_name)

    dli_yml = index_yml['dli']

    train_config_yml = dli_yml.get('train_config', None)

    if train_config_yml is not None:
        retrain_strategy = train_config_yml['retrain_strategy']
        early_stopping_config_yml = train_config_yml.get('early_stopping', None)
        early_stopping_config = None
        if early_stopping_config_yml is not None:
            early_stopping_config = EarlyStoppingConfig(
                patience=int(early_stopping_config_yml['patience']),
                validation_split_ratio=float(early_stopping_config_yml['validation_split_ratio']),
            )
        train_config = TrainConfig(
            retrain_strategy=SUPPORTED_RETRAIN_STRATEGIES[retrain_strategy](),
            epochs=int(train_config_yml['epochs']),
            lr=float(train_config_yml['lr']),
            balance=bool(train_config_yml['balance_classes']),
            early_stopping=early_stopping_config,
        )
    else:
        train_config = DEFAULT_TRAIN_CONFIG

    bucket_shape = tuple(dli_yml['bucket_shape'])
    if dataset_config.dimensionality is not None:
        bucket_shape = (bucket_shape[0], dataset_config.dimensionality)
    dist_function = (
        dataset_config.distance_function
        if dataset_config.distance_function is not None
        else dli_yml['distance_function']
    )

    router_config_yml = dli_yml.get('router_config', None)
    if router_config_yml is not None:
        regressor_config_yml = router_config_yml['regressor_config']
        regressor_train_config_yml = regressor_config_yml['train_config']
        early_stopping_config_yml = regressor_train_config_yml.get('early_stopping', None)
        early_stopping_config = None
        if early_stopping_config_yml is not None:
            early_stopping_config = EarlyStoppingConfig(
                patience=int(early_stopping_config_yml['patience']),
                validation_split_ratio=float(early_stopping_config_yml['validation_split_ratio']),
            )
        regressor_train_config = TrainConfig(
            retrain_strategy=SUPPORTED_RETRAIN_STRATEGIES[regressor_train_config_yml['retrain_strategy']](),
            epochs=int(regressor_train_config_yml['epochs']),
            lr=float(regressor_train_config_yml['lr']),
            balance=bool(regressor_train_config_yml['balance_classes']),
            early_stopping=early_stopping_config,
        )
        regressor_config = RegressorConfig(
            arity=int(regressor_config_yml['arity']),
            used_features=regressor_config_yml['used_features'],
            hidden_layers=regressor_config_yml['hidden_layers'],
            scale=regressor_config_yml['scale'],
            train_config=regressor_train_config,
            loss_fn=SUPPORTED_LOSS_FUNCTIONS[regressor_config_yml['loss_fn']],
            loss_fn_params=regressor_config_yml.get('loss_fn_params', {}),
            frozen=regressor_config_yml.get('frozen', 'none'),
        )
        query_reservoir_config_yml = router_config_yml['query_reservoir_config']
        query_reservoir_config = QueryReservoirConfig(
            capacity=int(query_reservoir_config_yml['capacity']),
            dim=int(query_reservoir_config_yml['dim']),
            init=query_reservoir_config_yml['init'],
        )
        router_dist_function = (
            dataset_config.distance_function
            if dataset_config.distance_function is not None
            else router_config_yml['distance_function']
        )
        router_config = RouterConfig(
            k=int(router_config_yml['k']),
            distance_function=SUPPORTED_DISTANCE_FUNCTIONS[router_dist_function],
            regressor_type=SUPPORTED_REGRESSORS[router_config_yml['regressor_type']],
            regressor_config=regressor_config,
            query_reservoir_config=query_reservoir_config,
            n_candidates=int(router_config_yml.get('n_candidates', None))
            if router_config_yml.get('n_candidates', None) is not None
            else None,
            scratch_percentage_cutoff=float(router_config_yml.get('scratch_percentage_cutoff', 0.3)),
            minimum_training_percentage=float(router_config_yml.get('minimum_training_percentage', 0.1)),
            inserts_to_retrain=int(router_config_yml.get('inserts_to_retrain', 1)),
            deletes_to_retrain=int(router_config_yml.get('deletes_to_retrain', 1)),
            synchronous_training=bool(router_config_yml.get('synchronous_training', True)),
        )
    else:
        router_config = None

    dli_config = DLIConfig(
        index_class=LearnedMetricIndex,
        arity=int(dli_yml['arity']),
        bucket_shape=bucket_shape,
        buffer_size=dli_yml.get('buffer_size', None),
        distance_function=SUPPORTED_DISTANCE_FUNCTIONS[dist_function],
        sample_threshold=int(dli_yml['sample_threshold']),
        compaction_strategy=SUPPORTED_COMPACTION_STRATEGIES[dli_yml['compaction_strategy']],
        deletion_method=SUPPORTED_DELETION_METHODS[dli_yml['deletion_method']],  # type: ignore
        search_strategies=dli_yml['strategies'],
        rebuild_strategy=RebuildStrategy(dli_yml['rebuild_strategy']),
        train_config=train_config,
        num_threads=int(dli_yml.get('num_threads', 1)),
        router_type=(SUPPORTED_ROUTERS[dli_yml['router_type']] if 'router_type' in dli_yml else None),
        router_config=router_config,
        maintain_statistics=bool(dli_yml.get('maintain_statistics', False)),
        always_search_buffer=bool(dli_yml.get('always_search_buffer', False)),
        recalculate_centroid=bool(dli_yml.get('recalculate_centroid', False)),
        cache_k=int(dli_yml.get('cache_k', 0)),
        retrain_after_every_insert=bool(dli_yml.get('retrain_after_every_insert', False)),
    )
    index_type = map_index_type_to_class(args.index_type)
    return index_type(dli_config), dli_config


def build_experiment_config(
    dataset: Dataset,
    env_yml: dict[str, Any],
    scenario_yml: dict[str, Any],
    index_config: DynamicIndexConfig,
    commit_hash: str,
    dirty_state: bool,  # noqa: FBT001
) -> ExperimentConfig:
    """Build the full experiment configuration from YAML configs and dataset state.

    Args:
        dataset: Initialised dataset.
        env_yml: Environment configuration.
        scenario_yml: Scenario configuration.
        index_config: Configuration of the index being evaluated.
        commit_hash: Git commit hash recorded for reproducibility.
        dirty_state: True if the repository had uncommitted changes at experiment start.

    Returns:
        Fully populated experiment configuration.

    """
    initial_batch_size = dataset.initial_batch.X.size(0) if dataset.initial_batch is not None else 0
    batch_sizes = [batch.X.size(0) for batch in dataset.batches]

    search_yml = scenario_yml['search']
    n_candidates = search_yml['n_candidates']
    if isinstance(n_candidates, int):
        n_candidates = [n_candidates]
    search_strategies = index_config.search_strategies
    search_configs = [
        SearchConfig(
            k=search_yml['k'],
            search_strategy=SUPPORTED_SEARCH_STRATEGIES[strategy],
            n_candidates=n_candidate,
            faiss_max_threads=search_yml['faiss_max_threads'],
            python_max_workers=search_yml['python_max_workers'],
            verbose=search_yml['verbose'],
            ef_search=search_yml.get('ef_search', None),
            alpha=search_yml.get('alpha', None),
            precompute_query_features=bool(search_yml.get('precompute_query_features', False)),
            recall_target=search_yml.get('recall_target', None),
        )
        for strategy in search_strategies
        for n_candidate in n_candidates
    ]
    return ExperimentConfig(
        dataset_path_prefix=Path(dataset.path_prefix),
        dataset_config=dataset.config,
        dli_config=index_config,
        scenario_config=ScenarioConfig(
            n_candidates=search_yml['n_candidates'],
            delete_from=DeleteFrom(scenario_yml['delete_from']),
            initial_batch=initial_batch_size,
            delete_batch_ratio=float(scenario_yml['delete_ratio']),
            batch_sizes=batch_sizes,
            search_configs=search_configs,
        ),
        commit_hash=commit_hash,
        dirty_state=dirty_state,
        save_per_operation_data=bool(env_yml.get('save_per_operation_data', True)),
    )


@measure_memory_usage
def compute_ground_truth(
    X: Tensor,
    I: Tensor,
    Q: Tensor,
    distance_function: DistanceFunction,
    k: int,
) -> tuple[Tensor, Tensor]:
    """Compute k nearest neighbours for each query against the current database state.

    Args:
        X: Inserted vectors to search against, shape ``(n, d)``.
        I: Global IDs of the inserted vectors, shape ``(n,)``.
        Q: Query vectors, shape ``(n_queries, d)``.
        distance_function: Distance metric to use.
        k: Number of nearest neighbours to find.

    Returns:
        ``(distances, indices)`` of the k nearest neighbours for each query.

    """
    logger.info(f'Computing ground truth for {len(Q)} queries against {len(X)} objects with k={k}.')

    D_new, I_new = knn(Q.to(torch.float32), X.to(torch.float32), min(k, len(X)), distance_function)
    return D_new, I[I_new]


def run_single_search(
    index: AbstractDynamicIndex,
    experiment_config: ExperimentConfig,
    Q: Tensor,
    batches: int,
    experiment_dir: Path,
    GT_I: Tensor,
) -> list[ExperimentSearchResult]:
    """Run all configured search strategies against the index and save results.

    Args:
        index: Index to search against.
        experiment_config: Experiment configuration containing the search configs.
        Q: Query vectors, shape ``(n_queries, d)``.
        batches: Current batch index, used to name the output directory.
        experiment_dir: Root directory for experiment outputs.
        GT_I: Ground truth neighbour indices, shape ``(n_queries, k)``.

    Returns:
        Search results for each search configuration.

    """
    if len(experiment_config.scenario_config.search_configs) == 0:
        return []

    batch_dir = experiment_dir / f'batch_{batches}'
    batch_dir.mkdir(exist_ok=True, parents=True)
    search_results = []
    for config in experiment_config.scenario_config.search_configs:
        logger.info(config)
        result = index.search(config, Q, GT_I + 1)
        result.batch = batches
        search_results.append(result)
        result.save_data(experiment_dir)
        if experiment_config.save_per_operation_data:
            result.save_per_query_data(batch_dir)
    log_search_stats(search_results, len(Q))
    return search_results


def batch_search(
    file: str,
    index_builder: Callable[[CLIArguments, DatasetConfig], tuple[AbstractDynamicIndex, DynamicIndexConfig]],
) -> None:
    """Run the full dynamic experiment and generate result plots.

    Args:
        file: Path of the calling script.
        index_builder: Callable that constructs the index from CLI args and dataset config.

    """
    dataset, experiment_config, dli, experiment_dir = init_experiment(file, index_builder)

    run_dynamic_experiment(experiment_config, dli, dataset, experiment_dir)
    plot_experiment_results(experiment_dir)
    generate_individual(experiment_dir)


def init_experiment(
    file: str,
    index_builder: Callable[[CLIArguments, DatasetConfig], tuple[AbstractDynamicIndex, DynamicIndexConfig]],
) -> tuple[Dataset, ExperimentConfig, AbstractDynamicIndex, Path]:
    """Initialise the experiment: parse args, load dataset, build index, and set up output directory.

    Args:
        file: Path of the calling script.
        index_builder: Callable that constructs the index from CLI args and dataset config.

    Returns:
        ``(dataset, experiment_config, index, experiment_dir)``.

    """
    args = parse_arguments()
    assert args.index_config_name is not None or index_builder is not None, (
        'Either index_config_name or index_builder must be provided'
    )

    commit_hash, dirty_state, experiment_id, experiment_dir = init_environment(file, args.experiment_dir)

    env_yml = load_and_validate_config_data(_ENVIRONMENT_CONFIG, args.env_config_name)

    scenario_yml = load_and_validate_config_data(_EXPERIMENT_CONFIG, args.scenario_config_name)
    dataset = load_dataset(env_yml, scenario_yml, dtype=args.dtype)

    index, index_config = index_builder(args, dataset.config.dataset_config)

    experiment_config = build_experiment_config(
        dataset=dataset,
        env_yml=env_yml,
        scenario_yml=scenario_yml,
        index_config=index_config,
        commit_hash=commit_hash,
        dirty_state=dirty_state,
    )

    log_experiment_info(experiment_id, experiment_dir, experiment_config)
    return dataset, experiment_config, index, experiment_dir


def run_dynamic_experiment(  # noqa: PLR0915
    experiment_config: ExperimentConfig,
    index: AbstractDynamicIndex,
    dataset: Dataset,
    experiment_dir: Path,
) -> None:
    """Run the full insert, delete, search loop over all batches in the dataset.

    Args:
        experiment_config: Experiment configuration (scenario, search configs, save flags).
        index: Empty index to run the experiment on.
        dataset: Dataset containing the initial batch and all subsequent batches.
        experiment_dir: Directory where all results are written.

    """
    last_inserted = 0
    inserted_I: Tensor | None = None
    inserted_X: Tensor | None = None

    # Initial batch without delete
    if dataset.initial_batch is not None:
        batch = dataset.initial_batch

        # insert
        inserted_X, inserted_I, insert_result, last_inserted = insert_batch(
            batch,
            index,
            last_inserted,
            inserted_X,
            inserted_I,
        )

        # get ground truth
        Q = batch.Q
        k = experiment_config.scenario_config.search_configs[0].k
        if batch.GT is not None:
            logger.info(f'Using precomputed ground truth for batch {batch.index}.')
            GT_I = batch.GT[:, :k]
        else:
            logger.info(f'Computing ground truth for batch {batch.index}.')
            _, GT_I = compute_ground_truth(inserted_X, inserted_I, Q, index.get_distance_function(), k)

        # search
        run_single_search(index, experiment_config, Q, batch.index, experiment_dir, GT_I)
        insert_result.save_data(experiment_dir)
        if experiment_config.save_per_operation_data:
            insert_result.save_per_operation_data(experiment_dir)

    for batch in dataset.batches:
        # insert
        inserted_X, inserted_I, insert_result, last_inserted = insert_batch(
            batch,
            index,
            last_inserted,
            inserted_X,
            inserted_I,
        )

        # delete
        inserted_X, inserted_I, delete_result, _, _ = delete_batch(
            index,
            inserted_X,
            inserted_I,
            experiment_config.scenario_config,
            len(batch.X),
            batch.index,
        )

        # get ground truth
        Q = batch.Q
        k = experiment_config.scenario_config.search_configs[0].k
        if batch.GT is not None:
            logger.info(f'Using precomputed ground truth for batch {batch.index}.')
            GT_I = batch.GT[:, :k]
        else:
            logger.info(f'Computing ground truth for batch {batch.index}.')
            _, GT_I = compute_ground_truth(inserted_X, inserted_I, Q, index.get_distance_function(), k)

        # save ground truth locations
        GT_shape = GT_I.shape
        levels, buckets, bucket_sizes = index.find_position(GT_I.flatten())
        save_ground_truth_locations(
            GT_I,
            levels.reshape(GT_shape) + 1,  # Reported statistics are 1-based
            buckets.reshape(GT_shape) + 1,
            bucket_sizes.reshape(GT_shape),
            experiment_dir / f'batch_{batch.index}',
        )

        # search
        run_single_search(index, experiment_config, Q, batch.index, experiment_dir, GT_I)

        if insert_result.regressor_analysis is not None:
            rts_future = insert_result.per_object_operation_statistics[-1].router_training_statistics
            if rts_future is not None:
                assert rts_future.done(), 'Router training statistics should be done after search.'
                rts = rts_future.result()

                feature_creation_time = rts.feature_creation_time
                score_creation_time = rts.score_creation_time
                score_feature_creation_time = rts.score_feature_creation_time
                score_model_eval_time = rts.score_model_eval_time
                score_bucket_ordering_time = rts.score_bucket_ordering_time
                score_bucket_selection_time = rts.score_bucket_selection_time
                score_bucket_search_time = rts.score_bucket_search_time
                score_bucket_merge_time = rts.score_bucket_merge_time
                score_label_generation_time = rts.score_label_generation_time
                training_time = rts.regressor_stats.training_time

                insert_result.regressor_analysis['feature_creation_time'] = feature_creation_time
                insert_result.regressor_analysis['score_creation_time'] = score_creation_time
                insert_result.regressor_analysis['score_feature_creation_time'] = score_feature_creation_time
                insert_result.regressor_analysis['score_model_eval_time'] = score_model_eval_time
                insert_result.regressor_analysis['score_bucket_ordering_time'] = score_bucket_ordering_time
                insert_result.regressor_analysis['score_bucket_selection_time'] = score_bucket_selection_time
                insert_result.regressor_analysis['score_bucket_search_time'] = score_bucket_search_time
                insert_result.regressor_analysis['score_bucket_merge_time'] = score_bucket_merge_time
                insert_result.regressor_analysis['score_label_generation_time'] = score_label_generation_time
                insert_result.regressor_analysis['training_time'] = training_time

        insert_result.save_data(experiment_dir)
        if experiment_config.save_per_operation_data:
            insert_result.save_per_operation_data(experiment_dir)

        delete_result.save_data(experiment_dir)
        if experiment_config.save_per_operation_data:
            delete_result.save_per_operation_data(experiment_dir)

    return []


def delete_batch(
    index: AbstractDynamicIndex,
    X: Tensor,
    I: Tensor,
    scenario: ScenarioConfig,
    batch_size: int,
    batch: int = -1,
) -> tuple[Tensor, Tensor, BuildResult, Tensor, Tensor]:
    """Delete a fraction of inserted objects from the index according to the scenario config.

    Args:
        index: Index to delete from.
        X: All currently inserted vectors, shape ``(n, d)``.
        I: Global IDs of all currently inserted vectors, shape ``(n,)``.
        scenario: Scenario configuration specifying the delete ratio and strategy.
        batch_size: Size of the last inserted batch, used to compute the number of objects to delete.
        batch: Current batch index, used for logging.

    Returns:
        ``(updated_X, updated_I, delete_result, deleted_X, deleted_I)`` after removing the selected objects.

    """
    delete_size = int(scenario.delete_batch_ratio * batch_size)
    assert len(X) >= delete_size, f'Cannot delete {delete_size} objects from {len(X)} available objects.'
    assert len(X) == len(I), 'X and I must have the same length.'

    logger.info(f'Deleting {delete_size} objects. Delete method: {scenario.delete_from.value}')

    # Determine which objects to delete based on the specified strategy
    to_be_deleted: Tensor | list[int] | None = None
    if scenario.delete_from == DeleteFrom.NEWEST:
        to_be_deleted = torch.arange(X.size(0) - delete_size, X.size(0))
    elif scenario.delete_from == DeleteFrom.OLDEST:
        to_be_deleted = torch.arange(delete_size)
    elif scenario.delete_from == DeleteFrom.RANDOM:
        to_be_deleted = torch.randperm(X.size(0))[:delete_size]

    # Create a mask to keep only the elements not in random_indices
    mask = torch.ones(X.size(0), dtype=torch.bool)
    mask[to_be_deleted] = False

    # Get the vectors which are to be deleted
    I_to_delete = I[~mask]
    X_to_delete = X[~mask]

    # Update the vector which will be still present after deletion
    X = X[mask]
    I = I[mask]

    # Execute delete
    OIDs = [int(i.item()) for i in I_to_delete]
    delete_result = index.delete_objects_sequentially(OIDs)
    delete_result.batch = batch
    return X, I, delete_result, X_to_delete, I_to_delete


def insert_batch(
    batch: Batch,
    index: AbstractDynamicIndex,
    last_inserted: int,
    current_X: Tensor | None,
    current_I: Tensor | None,
) -> tuple[Tensor, Tensor, BuildResult, int]:
    """Insert a batch into the index and accumulate it with the running set of inserted objects.

    Args:
        batch: Batch to insert.
        index: Index to insert into.
        last_inserted: Count of objects inserted so far, used for range logging.
        current_X: Previously inserted vectors to concatenate with, or ``None`` for the first batch.
        current_I: IDs of previously inserted vectors, or ``None`` for the first batch.

    Returns:
        ``(all_X, all_I, build_result, updated_last_inserted)`` where ``all_X`` and ``all_I``
        are the full accumulated set after this batch.

    """
    new_batch_X, new_batch_I = batch.X, batch.I
    assert len(new_batch_X) == len(new_batch_I), 'X and I must have the same length.'

    logger.info(f'Starting batch {batch.index}.')

    logger.info(f'Inserting {len(new_batch_X)} objects in range: {last_inserted} - {last_inserted + len(new_batch_X)}')
    build_result = index.insert_objects_sequentially(new_batch_X, new_batch_I)
    build_result.batch = batch.index
    log_build_stats(build_result, len(new_batch_X))

    if current_X is not None and current_I is not None:
        new_batch_X = torch.cat((current_X, new_batch_X), dim=0)
        new_batch_I = torch.cat((current_I, new_batch_I), dim=0)

    return new_batch_X, new_batch_I, build_result, last_inserted + len(new_batch_X)


def save_ground_truth_locations(
    oids: Tensor,
    levels: Tensor,
    buckets: Tensor,
    bucket_sizes: Tensor,
    output_dir: Path,
) -> None:
    """Save the ground truth locations of objects in the index to a NPZ file.

    Args:
        oids: Object IDs, shape ``(n_queries, k)``.
        levels: Levels of the index where each object is located, shape ``(n_queries, k)``.
        buckets: Bucket indices where each object is located, shape ``(n_queries, k)``.
        bucket_sizes: Number of objects in the bucket for each object, shape ``(n_queries, k)``.
        output_dir: Directory to save the NPZ file.

    """
    output_dir.mkdir(parents=True, exist_ok=True)
    output_file = output_dir / 'ground_truth_locations.npz'
    np.savez(
        output_file,
        oids=oids.cpu().numpy(),
        levels=levels.cpu().numpy(),
        buckets=buckets.cpu().numpy(),
        bucket_sizes=bucket_sizes.cpu().numpy(),
    )
