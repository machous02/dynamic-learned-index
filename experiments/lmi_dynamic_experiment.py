from __future__ import annotations

import time
from typing import TYPE_CHECKING, Any, override

from experiment_utils import batch_search
from loguru import logger
from torch import empty, float32, int32
from tqdm import tqdm

from dli import faiss_facade
from dli.abstract_index import AbstractDynamicIndex
from dli.config.dli import DynamicIndexConfig
from dli.config.index import IndexConfig
from dli.config.train_config import DEFAULT_TRAIN_CONFIG, SUPPORTED_RETRAIN_STRATEGIES, EarlyStoppingConfig, TrainConfig
from dli.faiss_facade import SUPPORTED_DISTANCE_FUNCTIONS, DistanceFunction
from dli.learned_index.learned_metric_index import LearnedMetricIndex
from dli.result import SEC_TO_MSEC, DeleteStatistics, ExperimentSearchResult, ExternalIndexBuildResult
from dli.statistic import FrameworkSearchStatistics, PerBucketSearchStatistics
from dli.storage.object_container import ObjectContainer
from dli.utils import measure_memory_usage, measure_runtime, time_fmt
from experiments.config_utils import _LMI_CONFIG, load_and_validate_config_data

if TYPE_CHECKING:
    from torch import Tensor

    from dli.config.search import SearchConfig
    from experiments.cli import CLIArguments
    from experiments.datasets import DatasetConfig

_N_NEURONS = 512

_REBUILD_PERIOD = 4


class TensorBucket(ObjectContainer):
    """Wrapper for tensors.

    Used to so we dont have to copy data into a real Bucket before
    inserting into LearnedMetricIndex, imitating the buffer functionality in DLI.
    Mutation operations (``insert``, ``delete``) are not supported.
    """

    def __init__(self, X: Tensor, I: Tensor) -> None:
        """Wrap existing tensors as an ``ObjectContainer``.

        Args:
            X: Vectors of shape ``(n, d)``.
            I: Corresponding global object IDs of shape ``(n,)``.

        """
        super().__init__((len(X), X.shape[1]))
        self.data = X
        self.ids = I

    @override
    def _allocate_memory(self) -> None:
        """Memory is owned by the tensors passed to ``__init__``."""

    @override
    def insert(self, X: Tensor, I: int | Tensor) -> None:
        raise NotImplementedError

    @override
    def delete(self, oid: int) -> tuple[float, float, bool]:
        raise NotImplementedError

    @override
    def empty(self) -> None:
        """Clear the bucket by replacing the tensors with empty ones."""
        self.data = empty((0, self.dimensionality), dtype=float32)
        self.ids = empty(0, dtype=int32)


class LmiDynamicIndexWrapper(AbstractDynamicIndex):
    """Static LMI wrapped to conform to the ``AbstractDynamicIndex`` experiment interface.

    Every ``_REBUILD_PERIOD`` inserted batch the model is retrained from scratch on all
    currently indexed vectors (minus the new batch).
    """

    def __init__(self, lmi_config: IndexConfig, dli_config: DynamicIndexConfig) -> None:
        """Initialise the wrapper around a single ``LearnedMetricIndex``.

        Args:
            lmi_config: Configuration for the underlying ``LearnedMetricIndex``.
            dli_config: Experiment-level index configuration (distance function, etc.).

        """
        self.lmi_config = lmi_config
        self.config = dli_config
        self.index = LearnedMetricIndex(lmi_config, _N_NEURONS)
        self.insert_counter = 0

    @override
    @measure_runtime
    @measure_memory_usage
    def insert_objects_sequentially(self, X: Tensor, I: Tensor) -> ExternalIndexBuildResult:
        s = time.time()
        self.insert_counter += 1
        bucket = TensorBucket(X, I)

        # Rebuild the index only on the existing data not the new batch to simulate
        # not-optimal rebuild period
        if self.index.get_n_objects() != 0 and self.insert_counter % _REBUILD_PERIOD == 0:
            # Collect views of existing bucket data — no copy.
            existing_buckets = [
                TensorBucket(b.get_data(), b.get_ids()) for b in self.index.buckets.values() if not b.is_empty()
            ]
            for b in self.index.buckets.values():
                b.empty()
            self.index.oid_to_bucket.clear()
            self.index.init_model()
            logger.info('Inserting existing objects back into the index after emptying it.')
            logger.info(f'Model is initialized: {self.index.initialized}')
            _, _ = self.index.insert(existing_buckets)
            del existing_buckets  # free views before inserting new batch

        logger.info(f'Inserting {len(X)} new objects into the index.')
        logger.info(f'Model is initialized: {self.index.initialized}')
        _, _ = self.index.insert([bucket])

        build_time = time.time() - s
        return ExternalIndexBuildResult(
            time=build_time,
            stats=self.collect_stats(),
            operation='insert',
            per_object_operation_statistics=[],
            n_operations=len(X),
        )

    @override
    @measure_runtime
    def delete_objects_sequentially(self, OIDs: list[int]) -> ExternalIndexBuildResult:
        s = time.time()
        delete_stats = []
        for oid in OIDs:
            delete_result = self.delete_single(oid)
            assert delete_result is not None, f'Object with OID {oid} not found in the index'
            delete_stats.append(delete_result)

        end_time = time.time() - s
        logger.info(f'Deleted {len(OIDs)} objects in {time_fmt(end_time)}')
        return ExternalIndexBuildResult(
            time=end_time,
            stats=self.collect_stats(),
            operation='delete',
            per_object_operation_statistics=delete_stats,
            n_operations=len(OIDs),
        )

    def delete_single(self, oid: int) -> DeleteStatistics | None:
        """Delete a single object by OID from the underlying index.

        Args:
            oid: Global object ID to delete.

        Returns:
            Delete statistics, or ``None`` if the object was not found.

        """
        s = time.time()

        search_time, delete_time, deleted = self.index.delete(oid)

        if not deleted:
            logger.warning(f'Object with OID {oid} not found in the index for deletion.')
            return None

        return DeleteStatistics(
            delete_level=1,
            search_time=search_time,
            delete_time=delete_time,
            total_time=time.time() - s,
            rebuild_time=0.0,
            rebuild_statistics=None,
            affected_levels=[],
        )

    @override
    @measure_runtime
    @measure_memory_usage
    def search(self, config: SearchConfig, Q: Tensor, GT: Tensor) -> ExperimentSearchResult:
        n_queries = len(Q)

        # Per-query outputs
        n_candidates_per_query = empty(n_queries, dtype=float32)
        per_query_statistics: list[FrameworkSearchStatistics] = [None] * n_queries  # type: ignore

        I = empty((n_queries, config.k), dtype=int32)
        recalls = empty(n_queries, dtype=float32)

        faiss_facade.set_num_threads(config.faiss_max_threads)
        total_time = 0.0

        iterator = tqdm(range(n_queries), total=n_queries) if config.verbose else range(n_queries)
        for i in iterator:
            start = time.time()

            _, I_query, actual_n_candidates = self.index.search(Q[i : i + 1], config.k, config.n_candidates)

            I[i, :] = I_query

            # Compute recall
            recalls[i] = (
                len(set((I[i, :] + 1).tolist()).intersection(set(GT[i, : config.k].tolist()))) / config.k  # type: ignore
            )

            q_time = time.time() - start
            total_time += q_time

            n_candidates_per_query[i] = actual_n_candidates
            per_query_statistics[i] = FrameworkSearchStatistics(
                total_n_candidates=actual_n_candidates,
                preparation_time_in_ms=0.0,
                search_time_in_ms=0.0,
                merge_time_in_ms=0.0,
                total_search_time_in_ms=q_time * SEC_TO_MSEC,
                total_visited_buckets=0,
                per_bucket_stats=[
                    PerBucketSearchStatistics(
                        n_candidates=actual_n_candidates,
                        search_time_in_ms=q_time * SEC_TO_MSEC,
                        rank=1,
                        recall=recalls[i],
                    )
                ],
            )

        return ExperimentSearchResult(
            config,
            self.get_n_objects(),
            n_queries,
            recalls.sum().item(),
            n_candidates_per_query,
            per_query_statistics,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            total_time,
            total_time,
        )

    @override
    def get_n_objects(self) -> int:
        """Return the number of objects in the underlying LMI."""
        return self.index.get_n_objects()

    @override
    def get_n_buckets(self) -> int:
        """Return the number of buckets in the underlying LMI."""
        return self.index.get_n_buckets()

    @override
    def get_n_levels(self) -> int:
        """Return 1 — the LMI wrapper always has a single level."""
        return 1

    @override
    def print_stats(self) -> None:
        logger.info('Index stats:')
        logger.info(f' Total: {self.get_n_objects()} objects')

    @override
    def collect_stats(self) -> dict[str, Any]:
        return {
            'summary': {
                'n_objects': self.get_n_objects(),
                'n_levels': 1,
                'n_buckets': self.get_n_buckets(),
                'n_empty_buckets': self.index.get_n_empty_buckets(),
                'total_allocated_memory_in_mb': int(self.measure_total_allocated_memory() / 1024**2),
                'total_allocated_memory_for_models_in_mb': int(self.index.measure_allocated_model_memory() / 1024**2),
                'total_allocated_memory_for_buckets_in_mb': int(self.index.measure_allocated_bucket_memory() / 1024**2),
            },
        }

    @override
    def measure_total_allocated_memory(self) -> int:
        """Return total allocated memory of the underlying LMI in bytes."""
        return self.index.measure_total_allocated_memory()

    @override
    def get_distance_function(self) -> DistanceFunction:
        """Return the distance function configured for this index."""
        return self.config.distance_function


def build_lmi_from_args(
    args: CLIArguments,
    dataset_config: DatasetConfig,
) -> tuple[AbstractDynamicIndex, DynamicIndexConfig]:
    """Build an LMI wrapper and its config from CLI arguments and dataset configuration.

    Args:
        args: CLI arguments containing the index config file name.
        dataset_config: Dataset configuration supplying dimensionality and distance function.

    Returns:
        ``(index, config)`` ready for use in the experiment framework.

    """
    index_yml = load_and_validate_config_data(_LMI_CONFIG, args.index_config_name)

    dli_yml = index_yml['dli']

    train_config_yml = dli_yml.get('train_config', None)

    if train_config_yml is not None:
        early_stopping_config_yml = train_config_yml.get('early_stopping', None)
        early_stopping_config = None
        if early_stopping_config_yml is not None:
            early_stopping_config = EarlyStoppingConfig(
                patience=int(early_stopping_config_yml['patience']),
                validation_split_ratio=float(early_stopping_config_yml['validation_split_ratio']),
            )
        train_config = TrainConfig(
            retrain_strategy=SUPPORTED_RETRAIN_STRATEGIES['default'](),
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

    lmi_config = IndexConfig(
        index=1,
        n_buckets=dli_yml['arity'],
        distance_function=SUPPORTED_DISTANCE_FUNCTIONS[dist_function],
        bucket_shape=bucket_shape,
        sample_threshold=int(dli_yml['sample_threshold']),
        n_training_samples=0.0,
        train_config=train_config,
        deletion_method='oid_to_bucket',
    )
    config = DynamicIndexConfig(
        distance_function=SUPPORTED_DISTANCE_FUNCTIONS[dataset_config.distance_function],
        bucket_shape=bucket_shape,
        search_strategies=['default'],
    )

    return LmiDynamicIndexWrapper(lmi_config, config), config


if __name__ == '__main__':
    batch_search(__file__, build_lmi_from_args)
