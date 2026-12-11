from __future__ import annotations

import time
from typing import TYPE_CHECKING, override

from loguru import logger

from dli.compaction_strategy.compaction_strategy import CompactionStrategy
from dli.config import IndexConfig
from dli.result import RebuildStatistics
from dli.statistic import (
    FrameworkCompactionStatistics,
    LevelInsertionStatistics,
    get_empty_insertion_stats,
)
from dli.storage import ObjectContainer

if TYPE_CHECKING:
    from torch import Tensor

    from dli.dynamic_learned_index import DynamicLearnedIndex


class BentleySaxe(CompactionStrategy):
    """Compaction strategy based on the Bentley-Saxe  decomposition."""

    @override
    def insert_compact(self, X: Tensor, I: int) -> FrameworkCompactionStatistics:
        s = time.time()

        buffer_statistics_recalculation_time, _ = self.dli.buffer.insert(X, I)
        # self.inserts_since_retrain[(0, 0)] = self.inserts_since_retrain.get((0, 0), 0) + 1

        if not self.dli.buffer.is_full():
            cache_refresh_time = 0.0
            if (
                self.dli.config.maintain_statistics or self.dli.config.recalculate_centroid
            ) and not self.dli.config.always_search_buffer:
                start = time.time()
                self.dli.refresh_centroid_cache()
                cache_refresh_time = time.time() - start

            return FrameworkCompactionStatistics(
                total_model_training_time=0,
                total_compaction_time=time.time() - s,
                router_training_time=0.0,
                allocated_new_level=False,
                new_level_alloction_time=0.0,
                n_retrained_indexes=0,
                insertion_statistics=[],
                router_training_statistics=None,
                total_time=time.time() - s,
                total_statistics_recalculation_time=buffer_statistics_recalculation_time + cache_refresh_time,
            )

        if self.dli.router is not None:
            self._add_router_queries(X.unsqueeze(0))

        stats = self.compact_recursive(
            current_level=1, start_time=s, buffer_statistics_recalculation_time=buffer_statistics_recalculation_time
        )

        if self.dli.config.maintain_statistics or self.dli.config.recalculate_centroid:
            start = time.time()
            self.dli.refresh_centroid_cache()
            cache_refresh_time = time.time() - start
            stats.total_statistics_recalculation_time += cache_refresh_time
            stats.total_time += cache_refresh_time
            stats.total_compaction_time += cache_refresh_time

        return stats

    def _empty_upper_levels(self, current_level: int) -> None:
        """Empty the buffer and all levels above ``current_level``.

        Should be called after data has been flushed into ``current_level``.

        Args:
            current_level: 1-based index of the level that just received the data.

        """
        self.dli.buffer.empty()
        # self.inserts_since_retrain.pop((0, 0), None)
        # self.deletes_since_retrain.pop((0, 0), None)
        for i in range(current_level - 1):
            # for j in range(pow(self.dli.config.arity, i)):
            # self.inserts_since_retrain.pop((i + 1, j), None)
            # self.deletes_since_retrain.pop((i + 1, j), None)
            self.dli.levels[i].empty()

    def _allocate_new_level(
        self, start_time: float, buffer_statistics_recalculation_time: float
    ) -> FrameworkCompactionStatistics:
        """Append a new level and flush all upper-level data into it.

        The new level's capacity is ``arity ** new_level_index``.  After the
        flush, the buffer and all previously existing levels are emptied.

        Args:
            start_time: Timestamp from start of the compaction.
            buffer_statistics_recalculation_time: Time spent recalculating statistics for the buffer before compaction.

        Returns:
            Compaction statistics for this step, with ``allocated_new_level=True``.

        """
        s = time.time()
        new_level = len(self.dli.levels) + 1
        index = self.dli.config.index_class(
            IndexConfig(
                index=new_level,
                n_buckets=pow(self.dli.config.arity, new_level),
                distance_function=self.dli.config.distance_function,
                bucket_shape=self.dli.config.bucket_shape,
                sample_threshold=self.dli.config.sample_threshold,
                # sum of all objects in the upper levels
                n_training_samples=sum(map(ObjectContainer.get_n_objects, self.dli.get_buckets(new_level - 1))),
                train_config=self.dli.config.train_config,
                deletion_method=self.dli.config.deletion_method,
                maintain_statistics=self.dli.config.maintain_statistics,
                recalculate_centroid=self.dli.config.recalculate_centroid,
                cache_k=self.dli.config.cache_k,
                retrain_after_every_insert=self.dli.config.retrain_after_every_insert,
            ),
        )
        allocation_time = time.time() - s

        self.dli.levels.append(index)
        train_stats = self._flush_to_lower_level(new_level)

        router_training_time = 0.0
        router_stats = None
        if self.dli.router is not None:
            start = time.time()
            router_stats = self._retrain_router()
            router_training_time = time.time() - start

        return FrameworkCompactionStatistics(
            total_model_training_time=train_stats.training_statistics.total_time,
            total_compaction_time=time.time() - start_time,
            allocated_new_level=True,
            new_level_alloction_time=allocation_time,
            n_retrained_indexes=0,
            insertion_statistics=[train_stats],
            router_training_statistics=router_stats,
            router_training_time=router_training_time,
            total_time=time.time() - start_time,
            total_statistics_recalculation_time=buffer_statistics_recalculation_time
            + train_stats.statistics_recalculation_time,
        )

    def _flush_to_lower_level(self, current_level: int) -> LevelInsertionStatistics:
        """Collect all data above ``current_level`` and insert it there.

        Gathers buckets from the buffer and every level upper than
        ``current_level``, inserts them into the target level then empties the source levels.

        Args:
            current_level: 1-based index of the destination level.

        Returns:
            Insertion statistics from the target level's ``insert`` call.

        """
        index = self.dli.levels[current_level - 1]
        data = self.dli.get_buckets(current_level - 1)

        _, training_stats = index.insert(data)

        # self.inserts_since_retrain.update(
        #     {
        #         (current_level, i): self.inserts_since_retrain.get((current_level, i), 0) + n
        #         for i, n in training_stats.updated_buckets.items()
        #     }
        # )

        self._empty_upper_levels(current_level)

        return training_stats

    def compact_recursive(
        self, current_level: int, start_time: float, buffer_statistics_recalculation_time: float
    ) -> FrameworkCompactionStatistics:
        """Recursively cascade buffered data down through the level hierarchy.

        At each level either flushes data there (if space allows) or recurses
        one level deeper.  If all existing levels are full a new level is
        allocated.  The buffer is always emptied by the time the call returns.

        Args:
            current_level: 1-based index of the level being considered in this
                recursion step.
            start_time: Timestamp from when the top-level call started.
            buffer_statistics_recalculation_time: Time spent recalculating statistics for the buffer before compaction.

        Returns:
            Compaction statistics for the entire cascade.

        """
        # Option 1 -- We have descended beyond the existing levels,
        # there is no index, we must create one and flush data there
        if current_level > len(self.dli.levels):
            return self._allocate_new_level(start_time, buffer_statistics_recalculation_time)

        # Option 2 - the current level exists
        current_index = self.dli.levels[current_level - 1]

        can_be_inserted = current_index.get_free_space() >= sum(
            map(ObjectContainer.get_n_objects, self.dli.get_buckets(current_level - 1)),
        )

        ### Option 2.1 - current level can accomodate data, flush here
        if can_be_inserted:
            train_stats = self._flush_to_lower_level(current_level)
            router_stats = None
            router_training_time = 0.0
            if self.dli.router is not None:
                start = time.time()
                router_stats = self._retrain_router()
                router_training_time = time.time() - start

            return FrameworkCompactionStatistics(
                total_model_training_time=train_stats.training_statistics.total_time,
                total_compaction_time=time.time() - start_time,
                allocated_new_level=False,
                new_level_alloction_time=0.0,
                n_retrained_indexes=1 if train_stats.training_statistics.is_retraining else 0,
                insertion_statistics=[train_stats],
                router_training_statistics=router_stats,
                router_training_time=router_training_time,
                total_time=time.time() - start_time,
                total_statistics_recalculation_time=buffer_statistics_recalculation_time
                + train_stats.statistics_recalculation_time,
            )

        ### Option 2.2 - current level cannot accomodate data, we need to go lower
        return self.compact_recursive(current_level + 1, start_time, buffer_statistics_recalculation_time)

    def _flush_buffer(self, dli: DynamicLearnedIndex) -> LevelInsertionStatistics:
        """Insert all objects in the buffer into level 0 and clear the buffer.

        Args:
            dli: The dynamic learned index whose buffer should be flushed.

        Returns:
            Insertion statistics from level 0's ``insert`` call, or empty
            statistics if the buffer was already empty.

        """
        if dli.buffer.get_n_objects() == 0:
            logger.info('Buffer empty, nothing to flush')
            return get_empty_insertion_stats(1)

        logger.info('Flushing buffer to level 0')
        _, stats = dli.levels[0].insert([dli.buffer])
        dli.buffer.empty()

        # self.inserts_since_retrain.pop((0, 0), None)
        # self.deletes_since_retrain.pop((0, 0), None)

        # self.inserts_since_retrain.update(
        #     {(1, i): self.inserts_since_retrain.get((1, i), 0) + n for i, n in stats.updated_buckets.items()}
        # )

        return stats

    def move_data(
        self, dli: DynamicLearnedIndex, from_level_idxs: list[int], to_level_idx: int
    ) -> LevelInsertionStatistics:
        """Move data from one or more source levels into a single target level.

        All buckets from ``from_level_idxs`` are inserted into ``to_level_idx``
        and the source levels are emptied afterwards.

        Args:
            dli: The dynamic learned index to operate on.
            from_level_idxs: 0-based indices of the levels whose data will be moved.
            to_level_idx: 0-based index of the destination level.

        Returns:
            Insertion statistics from the target level's ``insert`` call.

        """
        logger.info(f'Moving data from level {from_level_idxs} to level {to_level_idx}')
        assert 0 <= to_level_idx < len(dli.levels), 'to_level out of range'
        assert (
            sum(dli.levels[i].get_n_objects() for i in from_level_idxs) <= dli.levels[to_level_idx].get_free_space()
        ), 'Target level does not have enough space'

        to_level = dli.levels[to_level_idx]
        success, insert_stats = to_level.insert(
            [bucket for i in from_level_idxs for bucket in dli.levels[i].get_buckets()]
        )

        # self.inserts_since_retrain.update(
        #     {
        #         (to_level_idx + 1, bucket_id): self.inserts_since_retrain.get((to_level_idx + 1, bucket_id), 0) + n
        #         for bucket_id, n in insert_stats.updated_buckets.items()
        #     }
        # )

        # for i in from_level_idxs:
        #     dli.levels[i].empty()
        #     for bucket_id in range(dli.levels[i].get_n_buckets()):
        #         self.inserts_since_retrain.pop((i + 1, bucket_id), None)
        #         self.deletes_since_retrain.pop((i + 1, bucket_id), None)

        assert success, 'Move data failed, target level cannot accommodate the data'
        return insert_stats

    ## REBUILD STRATEGIES

    @override
    def _greedy_rebuild(self, dli: DynamicLearnedIndex, level_idx: int) -> RebuildStatistics:
        assert 0 <= level_idx < len(dli.levels), 'level_idx out of range'
        logger.info(f'Greedy rebuild starting from level {level_idx}')

        s = time.time()
        target, source = self._select_target_and_source_levels(dli, level_idx)

        # Flush buffer to first level
        if source == -1:
            insert_stats = self._flush_buffer(dli)
            return RebuildStatistics(
                degenerated_level_idx=level_idx + 1,
                target_level_idx=1,
                source_levels=[0],
                total_time=time.time() - s,
                insertion_statistics=insert_stats,
            )

        # Moving up, only the one level will fit
        if source > target:
            insert_stats = self.move_data(dli, [source], target)
            return RebuildStatistics(
                degenerated_level_idx=level_idx + 1,
                target_level_idx=target + 1,
                source_levels=[source + 1],
                total_time=time.time() - s,
                insertion_statistics=insert_stats,
            )

        # Moving down, greedily take as many levels as possible
        available_space = dli.levels[target].get_free_space()
        source_levels = []
        for idx in range(source, -1, -1):
            level = dli.levels[idx]
            if level.get_n_objects() == 0:
                continue
            if level.get_n_objects() > available_space:
                break
            available_space -= level.get_n_objects()
            source_levels.append(idx)

        insert_stats = self.move_data(dli, source_levels, target)
        return RebuildStatistics(
            degenerated_level_idx=level_idx + 1,
            target_level_idx=target + 1,
            source_levels=[idx + 1 for idx in source_levels],
            total_time=time.time() - s,
            insertion_statistics=insert_stats,
        )

    @override
    def _basic_rebuild(self, dli: DynamicLearnedIndex, level_idx: int) -> RebuildStatistics:
        logger.info(f'Basic rebuild at level {level_idx}')
        assert 0 <= level_idx < len(dli.levels), 'level_idx out of range'

        s = time.time()
        target, source = self._select_target_and_source_levels(dli, level_idx)

        # Flush buffer to first level
        if source == -1:
            insert_stats = self._flush_buffer(dli)
            return RebuildStatistics(
                degenerated_level_idx=level_idx + 1,
                target_level_idx=1,
                source_levels=[0],
                total_time=time.time() - s,
                insertion_statistics=insert_stats,
            )

        # Move data from source to target level
        insert_stats = self.move_data(dli, [source], target)
        return RebuildStatistics(
            degenerated_level_idx=level_idx + 1,
            target_level_idx=target + 1,
            source_levels=[source + 1],
            total_time=time.time() - s,
            insertion_statistics=insert_stats,
        )

    def _find_lower_level(self, dli: DynamicLearnedIndex, level_idx: int) -> int | None:
        """Return the index of the first deeper level that can fit all data from ``level_idx``.

        Scans levels below ``level_idx`` in order and returns the first one
        whose free space is sufficient.  Returns ``None`` if no such level exists
        or if the first non-empty deeper level does not have enough space.

        Args:
            dli: The dynamic learned index to inspect.
            level_idx: 0-based index of the source level.

        Returns:
            0-based index of the target level, or ``None`` if no suitable level
            was found.

        """
        required_space = dli.levels[level_idx].get_n_objects()
        for idx in range(level_idx + 1, len(dli.levels)):
            level = dli.levels[idx]
            if level.get_n_objects() == 0:
                continue
            if level.get_free_space() >= required_space:
                return idx
            break
        return None

    def find_upper_level(self, dli: DynamicLearnedIndex, level_idx: int) -> int | None:
        """Return the index of the first shallower level that can fit into ``level_idx``.

        Scans levels above ``level_idx`` in reverse order and returns the first
        non-empty one whose object count fits within the free space of
        ``level_idx``.  Returns ``None`` if no such level exists.

        Args:
            dli: The dynamic learned index to inspect.
            level_idx: 0-based index of the destination level.

        Returns:
            0-based index of the source level, or ``None`` if no suitable level
            was found.

        """
        assert 0 <= level_idx < len(dli.levels), 'level_idx out of range'

        capacity = dli.levels[level_idx].get_free_space()
        for idx in range(level_idx - 1, -1, -1):
            level = dli.levels[idx]
            if level.get_n_objects() == 0:
                continue
            # should be false only if index arrives in undefined state
            if level.get_n_objects() <= capacity:
                return idx
            break
        return None

    def _select_target_and_source_levels(self, dli: DynamicLearnedIndex, level_idx: int) -> tuple[int, int]:
        """Choose the target and source level pair for a rebuild step.

        Preference order:
        1. Push data *down* to a deeper level with enough free space.
        2. Pull data *up* from a shallower level that fits into ``level_idx``.
        3. If ``level_idx`` is 0, signal that the buffer must be flushed
           (source returned as ``-1``).
        4. Fall back to moving data one level up (level above is known to be empty).

        Args:
            dli: The dynamic learned index to inspect.
            level_idx: 0-based index of the underutilised level that triggered
                the rebuild.

        Returns:
            A ``(target, source)`` tuple of 0-based level indices.  A source
            value of ``-1`` indicates the buffer should be flushed into the
            first level instead.

        """
        assert 0 <= level_idx < len(dli.levels), 'level_idx out of range'

        lower_level = self._find_lower_level(dli, level_idx)
        if lower_level is not None:
            return lower_level, level_idx

        upper_level = self.find_upper_level(dli, level_idx)
        if upper_level is not None:
            return level_idx, upper_level

        if level_idx == 0:
            return level_idx, -1  # Have to flush the buffer

        return level_idx - 1, level_idx  # Move to the upper level, we know it is empty
