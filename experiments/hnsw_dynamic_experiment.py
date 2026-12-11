from __future__ import annotations

import time
from typing import TYPE_CHECKING, Any, override

import faiss
import numpy as np
from experiment_utils import batch_search
from faiss import METRIC_INNER_PRODUCT, METRIC_L2, IndexHNSWFlat, IndexIDMap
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


class HnswDynamicIndexWrapped(AbstractDynamicIndex):
    """HNSW index wrapped to conform to the ``AbstractDynamicIndex`` experiment interface.

    Deletion is implemented as a soft delete strategy: deleted IDs are tracked
    in a set and excluded at query time via a Faiss ``IDSelectorNot``.
    """

    def __init__(self, config: DynamicIndexConfig) -> None:
        """Initialise the HNSW index with the given configuration.

        Args:
            config: Index configuration supplying dimensionality and distance function.

        """
        self.config = config
        dim = config.bucket_shape[1]
        match config.distance_function:
            case DistanceFunction.INNER_PRODUCT:
                metric = METRIC_INNER_PRODUCT
            case DistanceFunction.L2:
                metric = METRIC_L2
            case _:
                raise ValueError(f'Unsupported distance function: {config.distance_function}')
        base_index = IndexHNSWFlat(dim, _M, metric)
        base_index.hnsw.efConstruction = _EF_CONSTRUCTION
        self._index = IndexIDMap(base_index)
        self._base_index = base_index
        self.deleted_ids: set[int] = set()

    @override
    @measure_runtime
    @measure_memory_usage
    def insert_objects_sequentially(self, X: Tensor, I: Tensor) -> ExternalIndexBuildResult:
        s = time.time()

        for i in range(len(X)):
            ext_oid = int(I[i].item())
            self._index.add_with_ids(X[i].numpy().reshape(1, -1), np.array([ext_oid], dtype=np.int64))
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

        # Mark-and-filter: add to deleted set instead of actually removing
        self.deleted_ids.update(OIDs)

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
        self._base_index.hnsw.efSearch = ef

        n_queries = len(Q)
        recalls = empty(n_queries, dtype=float32)
        n_candidates_per_query = empty(n_queries, dtype=float32)
        per_query_statistics: list[FrameworkSearchStatistics] = []

        total_start = time.time()
        search_time_total = 0.0

        if self.deleted_ids:
            id_map = faiss.vector_to_array(self._index.id_map)
            deleted_internal = np.where(np.isin(id_map, list(self.deleted_ids)))[0].astype(np.int64)
            sel = faiss.IDSelectorNot(faiss.IDSelectorBatch(deleted_internal))
            params = faiss.SearchParametersHNSW()
            params.efSearch = ef
            params.sel = sel
        else:
            params = None

        for i in range(n_queries):
            q_start = time.time()
            _, labels = self._index.search_numpy(Q[i].numpy().reshape(1, -1), config.k, params=params)
            filtered_labels = labels[0].tolist()
            q_time_ms = (time.time() - q_start) * 1000
            search_time_total += q_time_ms / 1000

            result_ids = set(filtered_labels)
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
        return self._index.ntotal - len(self.deleted_ids)

    @override
    def get_n_buckets(self) -> int:
        """Return 1 — HNSW has no bucket structure."""
        return 1

    @override
    def get_n_levels(self) -> int:
        """Return the maximum level in the HNSW graph."""
        return self._base_index.hnsw.max_level

    @override
    def print_stats(self) -> None:
        logger.info(
            f'HnswIndex stats: n_objects={self.get_n_objects()}, deleted={len(self.deleted_ids)}, '
            f'M={_M}, ef_construction={_EF_CONSTRUCTION}'
        )

    @override
    def collect_stats(self) -> dict[str, Any]:
        return {
            'summary': {
                'n_objects': self.get_n_objects(),
                'n_deleted': len(self.deleted_ids),
                'n_total_in_index': self._index.ntotal,
                'n_levels': self.get_n_levels(),
                'n_buckets': self.get_n_buckets(),
                'total_allocated_memory_in_mb': int(self.measure_total_allocated_memory() / 1024**2),
            },
        }

    @override
    def measure_total_allocated_memory(self) -> int:
        """Estimate total memory used by vectors, HNSW graph, and the deleted-ID set in bytes."""
        if self._index.ntotal == 0:
            return 0

        hnsw = self._base_index.hnsw
        D = self.config.bucket_shape[1]
        vector_memory = self._index.ntotal * D * 4
        graph_memory = hnsw.neighbors.size() * 4
        offset_memory = hnsw.offsets.size() * 8
        deleted_set_memory = len(self.deleted_ids) * 8  # Approximate memory for set of ints
        return vector_memory + graph_memory + offset_memory + deleted_set_memory

    @override
    def get_distance_function(self) -> DistanceFunction:
        """Return the distance function configured for this index."""
        return self.config.distance_function


def build_hnsw_from_args(
    args: CLIArguments,  # noqa: ARG001
    dataset_config: DatasetConfig,
) -> tuple[AbstractDynamicIndex, DynamicIndexConfig]:
    """Build an HNSW index and its config from the dataset configuration.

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

    return HnswDynamicIndexWrapped(config), config


if __name__ == '__main__':
    batch_search(__file__, build_hnsw_from_args)
