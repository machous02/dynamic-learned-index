from __future__ import annotations

import time
from typing import TYPE_CHECKING, override

from loguru import logger

from dli.compaction_strategy.compaction_strategy import CompactionStrategy
from dli.config import IndexConfig
from dli.statistic import (
    FrameworkCompactionStatistics,
    LevelInsertionStatistics,
)

if TYPE_CHECKING:
    from torch import Tensor

    from dli.dynamic_learned_index import DynamicLearnedIndex
    from dli.storage.object_container import ObjectContainer

INSERTION_FAILED_MSG = 'Leveling: Insertion failed'


class Leveling(CompactionStrategy):
    """Compaction strategy where all existing levels contain data.

    When the buffer is full, data cascades downward until a level with enough free
    space is found.
    Rebuild is not supported by this strategy.
    """

    @override
    def insert_compact(self, X: Tensor, I: int) -> FrameworkCompactionStatistics:
        s = time.time()

        # Insert into buffer
        self.dli.buffer.insert(X, I)

        if not self.dli.buffer.is_full():
            return FrameworkCompactionStatistics(
                total_model_training_time=0.0,
                total_compaction_time=time.time() - s,
                allocated_new_level=False,
                new_level_alloction_time=0.0,
                n_retrained_indexes=0,
                insertion_statistics=[],
                total_time=time.time() - s,
            )

        return self.compact(s)

    def compact(self, start_time: float) -> FrameworkCompactionStatistics:
        """Cascade data through the level hierarchy.

        Each level's data is pushed into the next level that has free space.
        A new level is created when all existing ones are full.

        Args:
            start_time: Timestamp from when compaction started.

        Returns:
            Compaction statistics for the full cascade.

        """
        ## Option 1: No level exists
        if len(self.dli.levels) == 0:
            allocation_time, insert_stats = self._create_first_level()
            return FrameworkCompactionStatistics(
                total_model_training_time=insert_stats.training_statistics.total_time,
                total_compaction_time=time.time() - start_time,
                allocated_new_level=True,
                new_level_alloction_time=allocation_time,
                n_retrained_indexes=0,
                insertion_statistics=[insert_stats],
                total_time=time.time() - start_time,
            )

        ## Option 2: Find first level with space
        max_level_index = self._find_available_level()

        total_model_training_time = 0.0
        n_retrained_indexes = 0
        allocated_new_level = False
        all_insertion_stats = []
        new_level_alloction_time = 0.0
        for i in range(max_level_index, 0, -1):
            upper_level = self.dli.levels[i - 1]

            if i == len(self.dli.levels):  # We need to allocate a new level
                logger.info(f'Allocating new level {i}')
                allocation_time, insert_stats = self._create_new_level(upper_level.get_buckets())
                total_model_training_time += insert_stats.training_statistics.total_time
                allocated_new_level = True
                new_level_alloction_time += allocation_time
                all_insertion_stats.append(insert_stats)

            else:  # Insert into existing level
                inserted, insert_stats = self.dli.levels[i].insert(upper_level.get_buckets())
                if not inserted:
                    raise ValueError(INSERTION_FAILED_MSG)

                total_model_training_time += insert_stats.training_statistics.total_time
                n_retrained_indexes += int(insert_stats.training_statistics.is_retraining)
                all_insertion_stats.append(insert_stats)

            upper_level.empty()

        # Flush buffer data into the 0th level
        inserted, insert_stats = self.dli.levels[0].insert([self.dli.buffer])
        if not inserted:
            raise ValueError(INSERTION_FAILED_MSG)

        total_model_training_time += insert_stats.training_statistics.total_time
        n_retrained_indexes += int(insert_stats.training_statistics.is_retraining)
        all_insertion_stats.append(insert_stats)

        # Empty the buffer
        self.dli.buffer.empty()

        return FrameworkCompactionStatistics(
            total_model_training_time=total_model_training_time,
            total_compaction_time=time.time() - start_time,
            allocated_new_level=allocated_new_level,
            new_level_alloction_time=new_level_alloction_time,
            n_retrained_indexes=n_retrained_indexes,
            insertion_statistics=all_insertion_stats,
            total_time=time.time() - start_time,
        )

    def _create_new_level(self, data: list[ObjectContainer]) -> tuple[float, LevelInsertionStatistics]:
        """Allocate a new level, insert ``data`` into it, and return ``(allocation_time, insert_stats)``."""
        level_index = len(self.dli.levels) + 1

        allocation_start = time.time()
        index = self.dli.config.index_class(
            IndexConfig(
                index=level_index,
                n_buckets=pow(self.dli.config.arity, level_index),
                distance_function=self.dli.config.distance_function,
                bucket_shape=self.dli.config.bucket_shape,
                sample_threshold=self.dli.config.sample_threshold,
                n_training_samples=self.dli.buffer.get_n_objects(),
                train_config=self.dli.config.train_config,
                deletion_method=self.dli.config.deletion_method,
            ),
        )
        allocation_time = time.time() - allocation_start

        _, insert_stats = index.insert(data)
        self.dli.levels.append(index)
        return allocation_time, insert_stats

    def _create_first_level(self) -> tuple[float, LevelInsertionStatistics]:
        """Create the first level from the buffer contents and clear the buffer."""
        allocation_time, insert_stats = self._create_new_level([self.dli.buffer])
        self.dli.buffer.empty()

        return allocation_time, insert_stats

    def _find_available_level(self) -> int:
        """Return the index of the first level that can fit data from the level above it.

        If no such level exists, returns ``len(dli.levels)``, signalling that a
        new level must be allocated.
        """
        max_level_index = len(self.dli.levels)
        for i in range(1, len(self.dli.levels)):
            if self.dli.levels[i].get_free_space() >= self.dli.levels[i - 1].get_n_objects():
                max_level_index = i  # Found a level with enough space
                break
        return max_level_index

    ## Rebuild functionality is not implemented for leveling strategy

    def _basic_rebuild(self, dli: DynamicLearnedIndex, level_idx: int) -> None:
        raise NotImplementedError

    def _greedy_rebuild(self, dli: DynamicLearnedIndex, level_idx: int) -> None:
        raise NotImplementedError
