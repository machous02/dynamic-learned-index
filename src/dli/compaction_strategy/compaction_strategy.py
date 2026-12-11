import time
from abc import ABC, abstractmethod
from concurrent.futures import Future
from enum import Enum

from loguru import logger
from torch import Tensor

from dli.config.dli import DLIConfig
from dli.config.train_config import FromScratchRetrainStrategy
from dli.dynamic_learned_index import DynamicLearnedIndex
from dli.result import DeleteStatistics, RebuildStatistics, get_empty_rebuild_stats
from dli.statistic import (
    FrameworkCompactionStatistics,
    RouterTrainingStatistics,
)


class RebuildStrategy(Enum):
    """Strategy used to rebuild underutilised index levels during compaction."""

    NO_REBUILD = 'no_rebuild'
    BASIC_REBUILD = 'basic_rebuild'
    GREEDY_REBUILD = 'greedy_rebuild'


class CompactionStrategy(ABC):
    """Abstract base class for compaction strategies.

    A compaction strategy decides how level are merged as new
    vectors are inserted into the DLI.  Concrete subclasses implement
    ``insert_compact`` and the two rebuild variants.
    """

    def __init__(self, config: DLIConfig, dli: DynamicLearnedIndex) -> None:
        """Initialise the compaction strategy.

        Args:
            config: DLI configuration, including the desired rebuild strategy.
            dli: The dynamic learned index this strategy operates on.

        """
        self.dli = dli
        self.config = config
        self.rebuild_strategy = config.rebuild_strategy
        # self.inserts_since_retrain: dict[tuple[int, int], int] = {}
        # self.deletes_since_retrain: dict[tuple[int, int], int] = {}

    @abstractmethod
    def insert_compact(self, X: Tensor, I: int) -> FrameworkCompactionStatistics:
        """Insert a single vector into the buffer and run compaction if necessary.

        Args:
            X: Tensor of vectors to insert, shape ``(d)``.
            I: Vector OID.

        Returns:
            Statistics collected during this compaction step.

        """
        raise NotImplementedError

    def delete(self, oid: int) -> DeleteStatistics | None:
        """Delete the object with the given OID from the index.

        Searches the buffer first, then levels from deepest to shallowest.
        Triggers a rebuild if the affected level becomes under-utilised.

        Args:
            oid: Global object ID to delete.

        Returns:
            Delete statistics, or ``None`` if the object was not found.

        """
        s = time.time()
        # 1. Try delete from buffer
        search_time, delete_time, deleted = self.dli.buffer.delete(oid)
        if deleted:
            end_time = time.time() - s

            # self.deletes_since_retrain[(0, 0)] = self.deletes_since_retrain.get((0, 0), 0) + 1

            router_training_time = 0.0
            stats = None
            if self.dli.router is not None:
                start = time.time()
                self._retrain_router()
                router_training_time = time.time() - start

            return DeleteStatistics(
                delete_level=0,
                search_time=search_time,
                delete_time=delete_time,
                total_time=end_time,
                rebuild_time=0.0,
                rebuild_statistics=None,
                affected_levels=[],
                router_training_statistics=stats,
                router_training_time=router_training_time,
            )

        # 2. Try delete from levels, starting from the lowest (largest) one
        deleted_level = -1
        bucket_id = None
        for i in range(len(self.dli.levels) - 1, -1, -1):
            level = self.dli.levels[i]
            search_time = time.time() - s
            level_search_time, level_delete_time, bucket_id = level.delete(oid)
            if bucket_id is not None:
                deleted_level = i
                search_time += level_search_time
                break
        else:
            return None  # Object not found in any level

        # self.modified_buckets.add((deleted_level + 1, bucket_id))  # +1 because level 0 is the buffer
        # self.deletes_since_retrain[(deleted_level + 1, bucket_id)] = (
        #     self.deletes_since_retrain.get((deleted_level + 1, bucket_id), 0) + 1
        # )

        # 3. Rebuild the level if it is under-utilized
        rebuild_start = time.time()
        if self.dli.is_under_utilized(deleted_level):
            rebuild_result = self.rebuild(self.dli, deleted_level)
        else:
            rebuild_result = get_empty_rebuild_stats()
        rebuild_time = time.time() - rebuild_start

        router_training_time = 0.0
        stats = None
        if self.dli.router is not None:
            start = time.time()
            self._retrain_router()
            router_training_time = time.time() - start

        return DeleteStatistics(
            delete_level=deleted_level + 1,
            search_time=search_time,
            delete_time=level_delete_time,
            total_time=time.time() - s,
            rebuild_time=rebuild_time,
            rebuild_statistics=rebuild_result,
            affected_levels=[
                *rebuild_result.source_levels,
                rebuild_result.target_level_idx,
            ],
            router_training_statistics=stats,
            router_training_time=router_training_time,
        )

    def rebuild(self, dli: DynamicLearnedIndex, level_idx: int) -> RebuildStatistics:
        """Rebuild the index around an underutilised level.

        Triggers the appropriate rebuild strategy. If strategy is``NO_REBUILD` empty statistics are returned.

        Args:
            dli: The dynamic learned index to rebuild.
            level_idx: Index of the underutilised level that triggered the rebuild.

        Returns:
            Statistics describing the rebuild operation.

        Raises:
            ValueError: If defined rebuild strategy is not valid.

        """
        if self.rebuild_strategy != RebuildStrategy.NO_REBUILD:
            logger.info(f'Rebuilding level {level_idx} with strategy {self.rebuild_strategy}')
        if self.rebuild_strategy == RebuildStrategy.NO_REBUILD:
            return get_empty_rebuild_stats(level_idx + 1)
        if self.rebuild_strategy == RebuildStrategy.BASIC_REBUILD:
            return self._basic_rebuild(dli, level_idx)
        if self.rebuild_strategy == RebuildStrategy.GREEDY_REBUILD:
            return self._greedy_rebuild(dli, level_idx)
        raise ValueError(f'Unknown rebuild strategy: {self.rebuild_strategy}')

    @abstractmethod
    def _basic_rebuild(self, dli: DynamicLearnedIndex, level_idx: int) -> RebuildStatistics:
        """Rebuild by merging two levels.

        Args:
            dli: The dynamic learned index to rebuild.
            level_idx: Index of the underutilised level.

        Returns:
            Statistics describing the rebuild operation.

        """
        raise NotImplementedError

    @abstractmethod
    def _greedy_rebuild(self, dli: DynamicLearnedIndex, level_idx: int) -> RebuildStatistics:
        """Rebuild by merging as many consecutive levels as possible.

        Args:
            dli: The dynamic learned index to rebuild.
            level_idx: Index of the underutilised level.

        Returns:
            Statistics describing the rebuild operation.

        """
        raise NotImplementedError

    def _add_router_queries(self, queries: Tensor) -> None:
        """Add queries into the router's reservoir.

        Args:
            queries: A tensor of queries to add.

        """
        if self.dli.router is not None:
            self.dli.router.reservoir.add(queries)
            self.dli.router.set_train_queries(
                self.dli.router.reservoir.get_all(), self.dli.router.reservoir.get_all_ids()
            )

    def _retrain_router(self) -> Future[RouterTrainingStatistics]:
        """Retrain the router."""
        assert self.dli.router is not None, 'Router is not set.'

        assert self.config.router_config is not None, 'Router config is not set.'

        # scratch_percentage_cutoff = self.config.router_config.scratch_percentage_cutoff
        # minimum_training_percentage = self.config.router_config.minimum_training_percentage
        # inserts_to_retrain = self.config.router_config.inserts_to_retrain
        # deletes_to_retrain = self.config.router_config.deletes_to_retrain
        retraining_strategy = self.dli.router.config.regressor_config.train_config.retrain_strategy.__class__

        assert retraining_strategy == FromScratchRetrainStrategy, (
            'Only FromScratchRetrainStrategy is currently supported.'
        )
        return self.dli.router.train()

        # qualifying_by_inserts = {x for x, n in self.inserts_since_retrain.items() if n >= inserts_to_retrain}
        # qualifying_by_deletes = {x for x, n in self.deletes_since_retrain.items() if n >= deletes_to_retrain}

        # modified_buckets = qualifying_by_inserts | qualifying_by_deletes

        # total_items = self.dli.get_n_buckets() + 1
        # changed_percentage = len(modified_buckets) / total_items

        # is_training = self.dli.router.is_training()
        # trained = self.dli.router.regressor.trained

        # requires_from_scratch_retrain = (
        #     changed_percentage > scratch_percentage_cutoff
        #     or retraining_strategy == FromScratchRetrainStrategy
        #     or (not is_training and not trained)
        # )

        # if not modified_buckets and not requires_from_scratch_retrain:
        #     logger.debug('No qualifying buckets since last router training. Skipping retraining.')
        #     fut = Future()
        #     fut.set_result(get_empty_router_training_stats())
        #     return fut

        # # for b in modified_buckets:
        # #     self.inserts_since_retrain.pop(b, None)
        # #     self.deletes_since_retrain.pop(b, None)

        # if requires_from_scratch_retrain:
        #     logger.debug('Retraining router from scratch due to significant changes in the index.')
        #     # self.inserts_since_retrain.clear()
        #     # self.deletes_since_retrain.clear()
        #     return self.dli.router.train()

        # all_buckets = {
        #     (level + 1, bucket)  # +1 because level 0 is the buffer
        #     for level in range(self.dli.get_n_levels())
        #     for bucket in range(self.dli.levels[level].get_n_buckets())
        # } | {(0, 0)}  # Include the buffer as a bucket

        # if retraining_strategy == FullRetrainStrategy:
        #     # self.inserts_since_retrain.clear()
        #     # self.deletes_since_retrain.clear()
        #     modified_buckets = all_buckets

        # elif retraining_strategy == MiniRetrainStrategy:
        #     n_to_add = int(total_items * minimum_training_percentage) - len(modified_buckets)
        #     if n_to_add > 0:
        #         logger.debug(f'Adding {n_to_add} random items for {minimum_training_percentage:.0%} coverage.')

        #         unmodified_buckets = list(all_buckets - modified_buckets)
        #         random_indices = torch.randperm(len(unmodified_buckets))[:n_to_add]
        #         for idx in random_indices:
        #             bucket = unmodified_buckets[idx]
        #             # modified_buckets.add(bucket)
        #             # self.inserts_since_retrain.pop(bucket, None)
        #             # self.deletes_since_retrain.pop(bucket, None)

        #     logger.debug(f'Partial retraining router due to changes in {len(modified_buckets)} items.')

        # else:
        #     raise ValueError(
        #         f'Unknown retrain strategy: '
        #         f'{self.dli.router.regressor.config.train_config.retrain_strategy.__class__.__name__}'
        #     )

        # return self.dli.router.partial_retrain(changed_items=modified_buckets)
