from __future__ import annotations

import time
from typing import TYPE_CHECKING, Any, override

import faiss
import numpy as np
import torch
from experiment_utils import batch_search
from loguru import logger
from numpy import empty, float32, sqrt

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


def _faiss_metric(distance_function: DistanceFunction) -> int:
    """Map a ``DistanceFunction`` enum value to the corresponding Faiss metric constant.

    Args:
        distance_function: Distance function to convert.

    Returns:
        Faiss metric integer constant.

    Raises:
        NotImplementedError: If the distance function is not supported.

    """
    match distance_function:
        case DistanceFunction.L2:
            return faiss.METRIC_L2
        case DistanceFunction.INNER_PRODUCT:
            return faiss.METRIC_INNER_PRODUCT
        case _:
            raise NotImplementedError(f'Unsupported distance function: {distance_function}')


class IvfFlatDynamicIndexWrapped(AbstractDynamicIndex):
    """IVF-Flat Faiss index wrapped to conform to the ``AbstractDynamicIndex`` experiment interface.

    The number of inverted lists is chosen as ``sqrt(n)`` at first insert time.
    Deletion physically removes vectors from the index via ``remove_ids``.
    """

    def __init__(self, config: DynamicIndexConfig) -> None:
        """Initialise the IVF-Flat index container without training it.

        The index is trained and created on the first call to
        ``insert_objects_sequentially``.

        Args:
            config: Index configuration supplying dimensionality and distance function.

        """
        self.config = config
        self.metric = _faiss_metric(config.distance_function)
        self.dim = config.bucket_shape[1]
        self.quantizer = faiss.IndexFlat(self.dim, self.metric)
        self._index = None  # faiss.IndexIVFFlat(quantizer, self.dim, _N_LISTS, self.metric)
        self._n_objects = 0
        self._trained = False
        self.n_lists = None

    @override
    @measure_runtime
    @measure_memory_usage
    def insert_objects_sequentially(self, X: Tensor, I: Tensor) -> ExternalIndexBuildResult:
        s = time.time()

        if self._index is None:
            n_lists = int(1 * sqrt(len(X)))
            # faiss https://github.com/facebookresearch/faiss/wiki/Faiss-indexes#:~:text=Typically%2C%20one%20would,C%20*%20sqrt%20(n)
            # the sqrt should be multiplied by a constant factor to get good performance, but for small datasets 1 is ok
            print(
                f'Initializing ivf flat with parameters: n_lists={n_lists}, \
                    metric={self.metric}, dim={self.dim}, quantizer={self.quantizer}'
            )
            self._index = faiss.IndexIVFFlat(self.quantizer, self.dim, n_lists, self.metric)
            self._index.train(X.numpy())
            self.n_lists = n_lists

        for i in range(len(X)):
            self._index.add_with_ids(
                X[i].numpy().reshape(1, -1),
                np.array([int(I[i].item())], dtype='int64'),
            )
            self._n_objects += 1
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

        for oid in OIDs:
            sel = faiss.IDSelectorBatch(np.array([oid], dtype='int64'))
            self._index.remove_ids(sel)
            self._n_objects -= 1

        build_time = time.time() - s
        logger.info(f'Deleted {len(OIDs)} objects in {build_time:.2f}s')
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
        avg_vectors_per_list = self._n_objects // self.n_lists
        n_probe = min(self.n_lists, max(1, int(config.n_candidates / avg_vectors_per_list)))

        self._index.nprobe = n_probe
        n_candidates = avg_vectors_per_list * n_probe

        n_queries = len(Q)
        recalls = empty(n_queries, dtype=float32)
        n_candidates_per_query = empty(n_queries, dtype=float32)
        per_query_statistics: list[FrameworkSearchStatistics] = []

        total_start = time.time()
        search_time_total = 0.0

        for i in range(n_queries):
            q_start = time.time()
            _, labels = self._index.search(Q[i].numpy().reshape(1, -1), config.k)
            q_time_ms = (time.time() - q_start) * 1000
            search_time_total += q_time_ms / 1000

            result_ids = labels[0].tolist()
            gt_ids = GT[i, : config.k].tolist()
            n_gt = len({r + 1 for r in result_ids if r != -1}.intersection(set(gt_ids)))
            recall = n_gt / config.k
            recalls[i] = recall
            n_candidates_per_query[i] = n_candidates

            per_query_statistics.append(
                FrameworkSearchStatistics(
                    total_n_candidates=n_candidates,
                    preparation_time_in_ms=0.0,
                    search_time_in_ms=q_time_ms,
                    merge_time_in_ms=0.0,
                    total_search_time_in_ms=q_time_ms,
                    total_visited_buckets=n_probe,
                    per_bucket_stats=[
                        PerBucketSearchStatistics(
                            n_candidates=avg_vectors_per_list,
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
        logger.info(f'DB size: {self.get_n_objects()}')

        return ExperimentSearchResult(
            config=config,
            database_size=self.get_n_objects(),
            n_queries=n_queries,
            sum_of_recalls=float(recalls.sum()),
            n_candidates_per_query=torch.from_numpy(n_candidates_per_query),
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
        """Return the number of objects in the index."""
        return self._n_objects

    @override
    def get_n_buckets(self) -> int:
        """Return the number of inverted lists, or 0 before the index is trained."""
        return self.n_lists if self.n_lists is not None else 0

    @override
    def get_n_levels(self) -> int:
        """Return 0 — IVF-Flat has no hierarchical level structure."""
        return 0

    @override
    def print_stats(self) -> None:
        logger.info(
            f'IvfFlatIndex stats: n_objects={self.get_n_objects()}, \
                n_lists={self.get_n_buckets()}, nprobe={self._index.nprobe}'
        )

    @override
    def collect_stats(self) -> dict[str, Any]:
        return {
            'summary': {
                'n_objects': self.get_n_objects(),
                'n_levels': self.get_n_levels(),
                'n_buckets': self.get_n_buckets(),
                'total_allocated_memory_in_mb': int(self.measure_total_allocated_memory() / 1024**2),
            },
        }

    @override
    def measure_total_allocated_memory(self) -> int:
        """Estimate memory used by centroids, vectors, and IDs in bytes."""
        if self._index is None or self._n_objects == 0:
            return 0

        N = self._n_objects
        D = self.dim
        n_lists = self.n_lists

        # Centroid storage (quantizer)
        centroid_memory = n_lists * D * 4

        # Vector storage
        vector_memory = N * D * 4

        # ID storage (int64)
        id_memory = N * 8

        return int(centroid_memory + vector_memory + id_memory)

    @override
    def get_distance_function(self) -> DistanceFunction:
        """Return the distance function configured for this index."""
        return self.config.distance_function


def build_ivfflat_from_args(
    args: CLIArguments,  # noqa: ARG001
    dataset_config: DatasetConfig,
) -> tuple[AbstractDynamicIndex, DynamicIndexConfig]:
    """Build an IVF-Flat index and its config from the dataset configuration.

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

    return IvfFlatDynamicIndexWrapped(config), config


if __name__ == '__main__':
    batch_search(__file__, build_ivfflat_from_args)
