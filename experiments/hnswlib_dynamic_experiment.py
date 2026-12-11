from __future__ import annotations

import time
from typing import TYPE_CHECKING, Any, override

import hnswlib
import numpy as np
from experiment_utils import batch_search
from loguru import logger
from torch import empty, float32

from dli.abstract_index import AbstractDynamicIndex
from dli.config.dli import DynamicIndexConfig
from dli.faiss_facade import SUPPORTED_DISTANCE_FUNCTIONS, DistanceFunction
from dli.result import ExperimentSearchResult, ExternalIndexBuildResult
from dli.statistic import FrameworkSearchStatistics, PerBucketSearchStatistics
from dli.utils import measure_memory_usage, measure_runtime

if TYPE_CHECKING:
    from torch import Tensor

    from dli.config.search import SearchConfig
    from experiments.cli import CLIArguments
    from experiments.datasets import DatasetConfig

_M = 16
_EF_CONSTRUCTION = 100
_EF_SEARCH = 100
# hnswlib requires ``max_elements`` up front, but the dynamic experiment inserts in
# batches of unknown total size. Start small and grow the index geometrically.
_INITIAL_CAPACITY = 1024
_GROWTH_FACTOR = 2


class HnswlibDynamicIndexWrapped(AbstractDynamicIndex):
    """HNSW index (``hnswlib`` implementation) for the ``AbstractDynamicIndex`` interface.

    * Deletion uses hnswlib's native ``mark_deleted``: marked labels are excluded
      from query results automatically, so no query-time selector is needed.
    * hnswlib fixes ``max_elements`` at initialisation, so the index is resized
      geometrically as objects are inserted.
    """

    def __init__(self, config: DynamicIndexConfig) -> None:
        """Initialise the hnswlib index with the given configuration.

        Args:
            config: Index configuration supplying dimensionality and distance function.

        """
        self.config = config
        self.dim = config.bucket_shape[1]
        match config.distance_function:
            case DistanceFunction.INNER_PRODUCT:
                space = 'ip'
            case DistanceFunction.L2:
                space = 'l2'
            case _:
                raise ValueError(f'Unsupported distance function: {config.distance_function}')

        self._space = space
        self._capacity = _INITIAL_CAPACITY
        self._index = hnswlib.Index(space=space, dim=self.dim)
        self._index.init_index(max_elements=self._capacity, ef_construction=_EF_CONSTRUCTION, M=_M)
        self._index.set_ef(_EF_SEARCH)
        self.deleted_ids: set[int] = set()

    def _ensure_capacity(self, additional: int) -> None:
        """Grow the underlying index so it can hold ``additional`` more elements."""
        required = self._index.get_current_count() + additional
        if required <= self._capacity:
            return
        new_capacity = self._capacity
        while new_capacity < required:
            new_capacity *= _GROWTH_FACTOR
        self._index.resize_index(new_capacity)
        self._capacity = new_capacity
        logger.info(f'Resized hnswlib index capacity to {new_capacity}')

    @override
    @measure_runtime
    @measure_memory_usage
    def insert_objects_sequentially(self, X: Tensor, I: Tensor) -> ExternalIndexBuildResult:
        s = time.time()

        self._ensure_capacity(len(X))
        for i in range(len(X)):
            ext_oid = int(I[i].item())
            self._index.add_items(X[i].numpy().reshape(1, -1), np.array([ext_oid], dtype=np.int64))
            # A previously deleted id that is re-inserted becomes live again.
            self.deleted_ids.discard(ext_oid)
            if (i + 1) % max(1, len(X) // 10) == 0:
                logger.info(f'Inserted {((i + 1) / len(X) * 100):.0f}% ({i + 1}) objects')

        build_time = time.time() - s
        logger.info(f'Inserted {len(X)} objects in {build_time:.2f}s')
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

        # Native soft delete: mark labels as deleted so they are skipped at query time.
        for oid in OIDs:
            if oid in self.deleted_ids:
                continue
            self._index.mark_deleted(oid)
            self.deleted_ids.add(oid)

        build_time = time.time() - s
        logger.info(
            f'Marked {len(OIDs)} objects as deleted in {build_time:.2f}s (total deleted: {len(self.deleted_ids)})'
        )

        return ExternalIndexBuildResult(
            time=build_time,
            stats=self.collect_stats(),
            operation='delete',
            per_object_operation_statistics=[],
            n_operations=len(OIDs),
        )

    @override
    @measure_runtime
    @measure_memory_usage
    def search(self, config: SearchConfig, Q: Tensor, GT: Tensor) -> ExperimentSearchResult:
        ef = config.ef_search if config.ef_search is not None else _EF_SEARCH
        self._index.set_ef(ef)

        n_queries = len(Q)
        recalls = empty(n_queries, dtype=float32)
        n_candidates_per_query = empty(n_queries, dtype=float32)
        per_query_statistics: list[FrameworkSearchStatistics] = []

        live = self.get_n_objects()
        # hnswlib cannot return more neighbours than live elements.
        k_query = min(config.k, live)

        total_start = time.time()
        search_time_total = 0.0

        for i in range(n_queries):
            q_start = time.time()
            if k_query > 0:
                labels, _ = self._index.knn_query(Q[i].numpy().reshape(1, -1), k=k_query)
                result_ids = set(labels[0].tolist())
            else:
                result_ids = set()
            q_time_ms = (time.time() - q_start) * 1000
            search_time_total += q_time_ms / 1000

            gt_ids = set((GT[i, : config.k] - 1).tolist())
            n_gt = len(result_ids.intersection(gt_ids))
            recall = n_gt / config.k if config.k > 0 else 0.0
            recalls[i] = recall
            n_candidates_per_query[i] = ef

            per_query_statistics.append(
                FrameworkSearchStatistics(
                    total_n_candidates=ef,
                    preparation_time_in_ms=0.0,
                    search_time_in_ms=q_time_ms,
                    merge_time_in_ms=0.0,
                    total_search_time_in_ms=q_time_ms,
                    total_visited_buckets=1,
                    per_bucket_stats=[
                        PerBucketSearchStatistics(
                            n_candidates=ef,
                            recall=recall,
                            search_time_in_ms=q_time_ms,
                            rank=0,
                            level_idx=0,
                            bucket_idx=0,
                            n_gt_neighbors=n_gt,
                        ),
                    ],
                )
            )

        total_time = time.time() - total_start
        logger.info(f'DB size: {self.get_n_objects()} (deleted: {len(self.deleted_ids)})')

        return ExperimentSearchResult(
            config=config,
            database_size=self.get_n_objects(),
            n_queries=n_queries,
            sum_of_recalls=float(recalls.sum()),
            n_candidates_per_query=n_candidates_per_query,
            per_query_statistics=per_query_statistics,
            model_evaluation_time=0.0,
            bucket_selection_time=0.0,
            linear_search_time=search_time_total,
            merge_time=0.0,
            search_time=search_time_total,
            total_search_time=total_time,
            total_time_in_parallel=total_time,
        )

    @override
    def get_n_objects(self) -> int:
        """Return the count of live (non-deleted) objects."""
        return self._index.get_current_count() - len(self.deleted_ids)

    @override
    def get_n_buckets(self) -> int:
        """Return 1 — HNSW has no bucket structure."""
        return 1

    @override
    def get_n_levels(self) -> int:
        """Return 1 — hnswlib does not expose the graph's maximum level."""
        return 1

    @override
    def print_stats(self) -> None:
        logger.info(
            f'HnswlibIndex stats: n_objects={self.get_n_objects()}, deleted={len(self.deleted_ids)}, '
            f'M={_M}, ef_construction={_EF_CONSTRUCTION}, capacity={self._capacity}'
        )

    @override
    def collect_stats(self) -> dict[str, Any]:
        return {
            'summary': {
                'n_objects': self.get_n_objects(),
                'n_deleted': len(self.deleted_ids),
                'n_total_in_index': self._index.get_current_count(),
                'n_levels': self.get_n_levels(),
                'n_buckets': self.get_n_buckets(),
                'total_allocated_memory_in_mb': int(self.measure_total_allocated_memory() / 1024**2),
            },
        }

    @override
    def measure_total_allocated_memory(self) -> int:
        """Estimate total memory used by vectors, HNSW graph links, and the deleted-ID set in bytes."""
        n_total = self._index.get_current_count()
        if n_total == 0:
            return 0

        # Vectors stored as float32.
        vector_memory = n_total * self.dim * 4
        # Graph links: layer 0 stores up to 2*M neighbours per node, upper layers up to M;
        # each link is a 4-byte id. Approximate with the layer-0 bound.
        graph_memory = n_total * 2 * _M * 4
        # Internal id/label bookkeeping (roughly one int64 per element).
        id_memory = n_total * 8
        deleted_set_memory = len(self.deleted_ids) * 8
        return vector_memory + graph_memory + id_memory + deleted_set_memory

    @override
    def get_distance_function(self) -> DistanceFunction:
        """Return the distance function configured for this index."""
        return self.config.distance_function


def build_hnswlib_from_args(
    args: CLIArguments,  # noqa: ARG001
    dataset_config: DatasetConfig,
) -> tuple[AbstractDynamicIndex, DynamicIndexConfig]:
    """Build an hnswlib HNSW index and its config from the dataset configuration.

    Args:
        args: CLI arguments (unused, present for interface compatibility).
        dataset_config: Dataset configuration supplying dimensionality and distance function.

    Returns:
        ``(index, config)`` ready for use in the experiment framework.

    """
    bucket_shape = (0, dataset_config.dimensionality)
    config = DynamicIndexConfig(
        distance_function=SUPPORTED_DISTANCE_FUNCTIONS[dataset_config.distance_function],
        bucket_shape=bucket_shape,
        search_strategies=['default'],
    )

    return HnswlibDynamicIndexWrapped(config), config


if __name__ == '__main__':
    batch_search(__file__, build_hnswlib_from_args)
