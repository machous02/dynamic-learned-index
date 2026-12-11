from __future__ import annotations

import time
from abc import ABC, abstractmethod
from collections import defaultdict
from concurrent.futures import Future
from dataclasses import dataclass
from threading import Event, Lock, Thread
from typing import TYPE_CHECKING, Any

import torch
from loguru import logger

from dli.router.query_reservoir import QueryReservoir
from dli.router.training_canceled import TrainingCanceledError
from dli.statistic import RouterTrainingStatistics, get_empty_router_training_stats
from dli.storage.bucket import Bucket
from dli.storage.object_container import ObjectContainer

if TYPE_CHECKING:
    from torch import Tensor

    from dli.config import RouterConfig
    from dli.dynamic_learned_index import DynamicLearnedIndex


@dataclass
class _TrainingJob:
    is_from_scratch: bool
    pending_changed_items: set[tuple[int, int]]
    pending_futures: list[Future[RouterTrainingStatistics]]

    @property
    def training_required(self) -> bool:
        return self.is_from_scratch or bool(self.pending_changed_items)


class Router(ABC):
    """Interface for a router used in the DLI."""

    def __init__(
        self,
        index: DynamicLearnedIndex,
        config: RouterConfig,
    ) -> None:
        """Initialise the router and its regressor.

        Args:
            index: The dynamic learned index this router is associated with.
            config: Index configuration.

        """
        self.index = index
        self.config = config

        self.regressor = config.regressor_type(config.regressor_config, self)

        self.train_queries: Tensor | None = None

        self._training_job: _TrainingJob = _TrainingJob(
            is_from_scratch=True,
            pending_changed_items=set(),
            pending_futures=[],
        )
        self._active_futures: list[Future[RouterTrainingStatistics]] = []
        self._lock = Lock()
        self._stop_event = Event()

        self._latest_future_run: list[Future[RouterTrainingStatistics]] = []

        if not self.config.synchronous_training:
            logger.debug('Starting router worker thread for asynchronous training.')
            self._work_event = Event()
            self._worker_thread = Thread(target=self._worker, daemon=True)
            self._worker_thread.start()

        self.reservoir = QueryReservoir(
            capacity=self.config.query_reservoir_config.capacity,
            dim=self.config.query_reservoir_config.dim,
            init=self.config.query_reservoir_config.init,
        )
        self.set_train_queries(self.reservoir.get_all(), self.reservoir.get_all_ids())

    @abstractmethod
    def _create_modified_items_mask(self, modified_buckets: set[tuple[int, int]]) -> Tensor:
        """Create a mask of the modified items.

        Args:
            modified_buckets: A set of tuples where each tuple contains (level_index, bucket_index) of modified buckets.

        Returns:
            A boolean tensor where each element corresponds to an item in the DLI.
            True indicates that the item has been modified during compaction, while
            False indicates that it has not been modified.

        """
        raise NotImplementedError

    def _execute_training_job(self, job: _TrainingJob) -> None:
        # faiss_facade.set_num_threads(self.config.num_train_threads)
        # torch.set_num_threads(
        #     1
        # )  # Make torch single-threaded to avoid oversubscription of CPU cores during parallel search

        s = time.time()

        (
            X,
            feature_creation_time,
            y,
            score_feature_creation_time,
            score_model_eval_time,
            score_bucket_ordering_time,
            score_bucket_selection_time,
            score_bucket_search_time,
            score_bucket_merge_time,
            score_label_generation_time,
            score_creation_time,
        ) = self.create_train_data()

        # torch.set_num_threads(self.config.num_train_threads)  # Reset to the configured number of threads for training

        if not job.is_from_scratch and y.numel() > 0:
            item_mask = self._create_modified_items_mask(job.pending_changed_items)

            X = {k: v[:, item_mask] for k, v in X.items()}
            y = y[:, item_mask]
        else:
            self._latest_future_run.clear()

        logger.debug(
            f'{"Training from scratch" if job.is_from_scratch else "Partial retraining"} '
            f'with {len(job.pending_futures)} pending futures.'
        )
        stats = self._run_training(X=X, y=y, from_scratch=job.is_from_scratch)

        stats.feature_creation_time = feature_creation_time
        stats.score_feature_creation_time = score_feature_creation_time
        stats.score_model_eval_time = score_model_eval_time
        stats.score_bucket_ordering_time = score_bucket_ordering_time
        stats.score_bucket_selection_time = score_bucket_selection_time
        stats.score_bucket_search_time = score_bucket_search_time
        stats.score_bucket_merge_time = score_bucket_merge_time
        stats.score_label_generation_time = score_label_generation_time
        stats.score_creation_time = score_creation_time
        stats.total_time = time.time() - s

        stats_failed_copy = RouterTrainingStatistics(
            success=False,
            feature_creation_time=stats.feature_creation_time,
            score_creation_time=stats.score_creation_time,
            score_feature_creation_time=stats.score_feature_creation_time,
            score_model_eval_time=stats.score_model_eval_time,
            score_bucket_ordering_time=stats.score_bucket_ordering_time,
            score_bucket_selection_time=stats.score_bucket_selection_time,
            score_bucket_search_time=stats.score_bucket_search_time,
            score_bucket_merge_time=stats.score_bucket_merge_time,
            score_label_generation_time=stats.score_label_generation_time,
            total_time=stats.total_time,
            regressor_stats=stats.regressor_stats,
        )

        with self._lock:
            for fut in job.pending_futures[:-1]:
                if not fut.done():
                    fut.set_result(stats_failed_copy)
                    if not job.is_from_scratch:
                        self._latest_future_run.append(fut)

            job.pending_futures[-1].set_result(stats)
            self._latest_future_run.append(job.pending_futures[-1])

    def _worker(self) -> None:
        while True:
            self._work_event.wait()
            self._work_event.clear()

            logger.debug('Worker thread woke up to process training jobs.')

            job = None
            try:
                with self.index.lock:
                    logger.debug('Acquired index lock for training job processing.')
                    with self._lock:
                        if self.training_stop_requested():
                            logger.debug(
                                'Training stop requested by previous run. Resetting stop event for the new job.'
                            )
                            self.reset_stop_event()

                        job = self._training_job
                        self._training_job = _TrainingJob(
                            is_from_scratch=False,
                            pending_changed_items=set(),
                            pending_futures=[],
                        )
                        self._active_futures = job.pending_futures

                        if not job.training_required:
                            self._active_futures = []
                            logger.debug('No training required. Worker thread is going back to sleep.')
                            continue

                    self._execute_training_job(job)

            except Exception as e:  # noqa: BLE001
                logger.exception(f'An error occurred in the router worker thread: {e}')
                # If an unexpected exception happens, ensure pending futures don't hang forever
                if job and job.pending_futures:
                    fail_stats = get_empty_router_training_stats()
                    for fut in job.pending_futures:
                        if not fut.done():
                            fut.set_result(fail_stats)
            finally:
                with self._lock:
                    self._active_futures = []

    def set_train_queries(self, queries: Tensor, query_ids: Tensor) -> None:
        self.train_queries = queries
        self.query_ids = query_ids

    def clear_train_data(self) -> None:
        self.train_queries = None

    def stop_training(self) -> None:
        """Request the training of the router to stop."""
        self._stop_event.set()

    def reset_stop_event(self) -> None:
        """Reset the stop event for the router."""
        self._stop_event.clear()

    def training_stop_requested(self) -> bool:
        """Check if a request has been made to stop the router training."""
        return self._stop_event.is_set()

    def wait_for_training(self) -> None:
        """Wait for all current and currently queued training jobs to finish."""
        with self._lock:
            futures_to_wait = list(self._active_futures) + list(self._training_job.pending_futures)

        if not futures_to_wait:
            return

        for fut in futures_to_wait:
            fut.result()

        self.reset_stop_event()

    def get_training_run(self) -> list[Future[RouterTrainingStatistics]]:
        """Get the run of training jobs that have been queued.

        Returns:
            A list of Future objects representing the training runs.

        """
        with self._lock:
            futures = list(self._latest_future_run)

            if self._active_futures:
                futures.extend(self._active_futures)

            if self._training_job.pending_futures:
                futures.extend(self._training_job.pending_futures)

            return futures

    def wait_and_get_training_stats(self) -> list[RouterTrainingStatistics]:
        """Wait for all current and queued training jobs to finish and return their statistics.

        Returns:
            A list of RouterTrainingStatistics objects representing the training runs.

        """
        return [fut.result() for fut in self.get_training_run()]

    def _search_ordered_buckets(
        self,
        queries: Tensor,
        buckets: list[ObjectContainer],
        query_ids: Tensor | None,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        """Search the given ordered buckets for the top-k nearest neighbors of multiple queries.

        Args:
            queries: Tensor of shape ``(n_queries, dim)``.
            buckets: List of ObjectContainer instances representing the ordered buckets to search.
            query_ids: Tensor of shape ``(n_queries,)`` containing the IDs of the queries.
                If specified, the search will use caching.

        Returns:
            A tuple containing:
            - ``distances``: Distances to the nearest neighbors of shape ``(n_queries, n_buckets, k)``.
            - ``global_ids``: Global IDs of the nearest neighbors of shape ``(n_queries, n_buckets, k)``.
            - ``level_indices``: Level indices of the nearest neighbors of shape ``(n_buckets,)``.
            - ``bucket_indices``: Bucket indices of the nearest neighbors of shape ``(n_buckets,)``.
            - ``bucket_sizes``: Bucket sizes of the nearest neighbors of shape ``(n_buckets,)``.

        """
        k = self.config.k
        distance_function = self.config.distance_function

        if query_ids is not None:

            def search_fun(b: ObjectContainer) -> tuple[Tensor, Tensor, int]:
                return ObjectContainer.search_with_cache(
                    b, queries, query_ids, k=k, distance_function=distance_function
                )

        else:

            def search_fun(b: ObjectContainer) -> tuple[Tensor, Tensor, int]:
                return ObjectContainer.search(b, queries, k=k, distance_function=distance_function)

        Ds: list[Tensor] = []
        Is: list[Tensor] = []
        level_indices: list[int] = []
        bucket_indices: list[int] = []
        bucket_sizes: list[int] = []

        for bucket in buckets:
            D_bucket, I_bucket, n_candidates = search_fun(bucket)

            Ds.append(D_bucket)
            Is.append(I_bucket)
            level_indices.append(bucket.level - 1 if isinstance(bucket, Bucket) else -1)
            bucket_indices.append(bucket.idx if isinstance(bucket, Bucket) else 0)
            bucket_sizes.append(n_candidates)

        D_all = torch.stack(Ds, dim=1)
        I_all = torch.stack(Is, dim=1)

        return (
            D_all,
            I_all,
            torch.tensor(level_indices, dtype=torch.int32),
            torch.tensor(bucket_indices, dtype=torch.int32),
            torch.tensor(bucket_sizes, dtype=torch.int32),
        )

    def _search_whole_index(
        self,
        queries: Tensor,
        query_ids: Tensor | None,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        """Search the whole index for the top-k nearest neighbors of multiple queries.

        Args:
            queries: Tensor of shape ``(n_queries, dim)``.
            query_ids: Tensor of shape ``(n_queries,)`` containing the IDs of the queries.
                If specified, the search will use caching.

        Returns:
            A tuple containing:
            - ``distances``: Distances to the nearest neighbors of shape ``(n_queries, n_buckets_total, k)``.
            - ``global_ids``: Global IDs of the nearest neighbors of shape ``(n_queries, n_buckets_total, k)``.
            - ``level_indices``: Level indices of the nearest neighbors of shape ``(n_queries, n_buckets_total,)``.
            - ``bucket_indices``: Bucket indices of the nearest neighbors of shape ``(n_queries, n_buckets_total,)``.
            - ``bucket_sizes``: Bucket sizes of the nearest neighbors of shape ``(n_queries, n_buckets_total,)``.

        """
        buckets: list[ObjectContainer] = []

        if not self.index.config.always_search_buffer:
            buckets.append(self.index.buffer)

        nonempty_level_idx = 0
        for level in self.index.levels:
            if level.is_empty():
                continue

            buckets.extend(level.buckets.values())
            nonempty_level_idx += 1

        D_all, I_all, level_indices, bucket_indices, bucket_sizes = self._search_ordered_buckets(
            queries, buckets, query_ids
        )

        return (
            D_all,
            I_all,
            level_indices.unsqueeze(0).expand(queries.shape[0], -1),
            bucket_indices.unsqueeze(0).expand(queries.shape[0], -1),
            bucket_sizes.unsqueeze(0).expand(queries.shape[0], -1),
        )

    def search_index(
        self,
        queries: Tensor,
        query_ids: Tensor | None = None,
        buckets: list[list[ObjectContainer]] | None = None,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        if buckets is None:
            return self._search_whole_index(queries, query_ids)

        n_queries = queries.shape[0]
        k = self.config.k
        distance_function = self.config.distance_function
        device = queries.device

        # Edge case: empty query batch or no buckets assigned to any query
        max_buckets = max((len(b_list) for b_list in buckets), default=0)
        pad_d_val = float('-inf') if distance_function.keep_max_values else float('inf')

        D_all = torch.full((n_queries, max_buckets, k), pad_d_val, dtype=queries.dtype, device=device)
        I_all = torch.full((n_queries, max_buckets, k), -1, dtype=torch.int32, device=device)
        level_indices = torch.full((n_queries, max_buckets), -1, dtype=torch.int32, device=device)
        bucket_indices = torch.full((n_queries, max_buckets), -1, dtype=torch.int32, device=device)
        bucket_sizes = torch.zeros((n_queries, max_buckets), dtype=torch.int32, device=device)

        if max_buckets == 0:
            return D_all, I_all, level_indices, bucket_indices, bucket_sizes

        # 1. Group (query_idx, slot_idx) by unique ObjectContainer instance
        # Note: Using object identity (or __hash__/__eq__ if implemented on ObjectContainer)
        bucket_to_targets: dict[ObjectContainer, list[tuple[int, int]]] = defaultdict(list)
        for q_idx, q_buckets in enumerate(buckets):
            for slot_idx, bucket in enumerate(q_buckets):
                bucket_to_targets[bucket].append((q_idx, slot_idx))

        # 2. Search each unique bucket once with all queries that need it
        for bucket, targets in bucket_to_targets.items():
            q_indices = torch.tensor([t[0] for t in targets], dtype=torch.long, device=device)
            slot_indices = torch.tensor([t[1] for t in targets], dtype=torch.long, device=device)

            sub_queries = queries[q_indices]
            if query_ids is not None:
                sub_query_ids = query_ids[q_indices]
                D_bucket, I_bucket, n_candidates = ObjectContainer.search_with_cache(
                    bucket, sub_queries, sub_query_ids, k=k, distance_function=distance_function
                )
            else:
                D_bucket, I_bucket, n_candidates = ObjectContainer.search(
                    bucket, sub_queries, k=k, distance_function=distance_function
                )

            # 3. Scatter results back into the (n_queries, max_buckets, ...) output tensors
            D_all[q_indices, slot_indices] = D_bucket
            I_all[q_indices, slot_indices] = I_bucket
            level_indices[q_indices, slot_indices] = bucket.level - 1 if isinstance(bucket, Bucket) else -1
            bucket_indices[q_indices, slot_indices] = bucket.idx if isinstance(bucket, Bucket) else 0
            bucket_sizes[q_indices, slot_indices] = n_candidates

        return D_all, I_all, level_indices, bucket_indices, bucket_sizes

    # def search_index(
    #     self,
    #     queries: Tensor,
    #     query_ids: Tensor | None = None,
    #     buckets: list[list[ObjectContainer]] | None = None,
    # ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    #     """Search the index for the top-k nearest neighbors of multiple queries.

    #     Args:
    #         queries: Tensor of shape ``(n_queries, dim)``.
    #         query_ids: Tensor of shape ``(n_queries,)`` containing the IDs of the queries.
    #             If specified, the search will use caching.
    #         buckets: Optional list of lists of ObjectContainer instances representing the buckets to search.

    #     Returns:
    #         A tuple containing:
    #         - ``distances``: Distances to the nearest neighbors of shape ``(n_queries, n_buckets, k)``.
    #         - ``global_ids``: Global IDs of the nearest neighbors of shape ``(n_queries, n_buckets, k)``.
    #         - ``level_indices``: Level indices of the nearest neighbors of shape ``(n_queries, n_buckets,)``.
    #         - ``bucket_indices``: Bucket indices of the nearest neighbors of shape ``(n_queries, n_buckets,)``.
    #         - ``bucket_sizes``: Bucket sizes of the nearest neighbors of shape ``(n_queries, n_buckets,)``.

    #     """
    #     if buckets is None:
    #         return self._search_whole_index(queries, query_ids)

    #     Ds = []
    #     Is = []
    #     level_indices = []
    #     bucket_indices = []
    #     bucket_sizes = []

    #     for i in range(queries.shape[0]):
    #         D_all, I_all, level_idx, bucket_idx, bucket_size = self._search_ordered_buckets(
    #             queries[i : i + 1],
    #             buckets[i],
    #             query_ids[i : i + 1] if query_ids is not None else None,
    #         )
    #         Ds.append(D_all.squeeze(0))  # Shape: (n_buckets_total, k)
    #         Is.append(I_all.squeeze(0))  # Shape: (n_buckets_total, k)
    #         level_indices.append(level_idx)
    #         bucket_indices.append(bucket_idx)
    #         bucket_sizes.append(bucket_size)

    #     max_buckets = max(d.shape[0] for d in Ds)
    #     k = Ds[0].shape[1]

    #     pad_d_val = float('-inf') if self.config.distance_function.keep_max_values else float('inf')

    #     # Pad each tensor along the bucket dimension (dim 0)
    #     padded_Ds, padded_Is, padded_levels, padded_buckets, padded_sizes = [], [], [], [], []
    #     for d, i_idx, l_idx, b_idx, b_size in zip(Ds, Is, level_indices, bucket_indices, bucket_sizes, strict=True):
    #         pad_len = max_buckets - d.shape[0]
    #         if pad_len == 0:
    #             padded_Ds.append(d)
    #             padded_Is.append(i_idx)
    #             padded_levels.append(l_idx)
    #             padded_buckets.append(b_idx)
    #             padded_sizes.append(b_size)
    #             continue

    #         padded_d = torch.cat([d, torch.full((pad_len, k), pad_d_val, dtype=d.dtype, device=d.device)], dim=0)
    #         padded_i_idx = torch.cat(
    #             [i_idx, torch.full((pad_len, k), -1, dtype=i_idx.dtype, device=i_idx.device)], dim=0
    #         )
    #         padded_l_idx = torch.cat([l_idx, torch.full((pad_len,),-1,dtype=l_idx.dtype, device=l_idx.device)], dim=0)
    #         padded_b_idx = torch.cat([b_idx, torch.full((pad_len,),-1,dtype=b_idx.dtype, device=b_idx.device)], dim=0)
    #         padded_b_size = torch.cat(
    #             [b_size, torch.full((pad_len,), 0, dtype=b_size.dtype, device=b_size.device)], dim=0
    #         )
    #         padded_Ds.append(padded_d)
    #         padded_Is.append(padded_i_idx)
    #         padded_levels.append(padded_l_idx)
    #         padded_buckets.append(padded_b_idx)
    #         padded_sizes.append(padded_b_size)

    #     # Shape: (n_queries, max_buckets, k)
    #     D_all = torch.stack(padded_Ds, dim=0)
    #     I_all = torch.stack(padded_Is, dim=0)

    #     # Shape: (n_queries, max_buckets,)
    #     level_indices = torch.stack(padded_levels, dim=0)
    #     bucket_indices = torch.stack(padded_buckets, dim=0)
    #     bucket_sizes = torch.stack(padded_sizes, dim=0)

    #     return D_all, I_all, level_indices, bucket_indices, bucket_sizes

    # def search_index_old(
    #     self, queries: Tensor, query_ids: Tensor | None = None
    # ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    #     k = self.config.k
    #     distance_function = self.config.distance_function

    #     if query_ids is not None:

    #         def search_fun(b: ObjectContainer) -> tuple[Tensor, Tensor, int]:
    #             return ObjectContainer.search_with_cache(
    #                 b, queries, query_ids, k=k, distance_function=distance_function
    #             )

    #     else:

    #         def search_fun(b: ObjectContainer) -> tuple[Tensor, Tensor, int]:
    #             return ObjectContainer.search(b, queries, k=k, distance_function=distance_function)

    #     Ds: list[Tensor] = []
    #     Is: list[Tensor] = []
    #     level_indices: list[int] = []
    #     bucket_sizes: list[int] = []

    #     # 1. Search the index buffer (level index -1) for all queries
    #     D_buffer, I_buffer, n_candidates = search_fun(self.index.buffer)
    #     Ds.append(D_buffer)  # Shape: (n_queries, k)
    #     Is.append(I_buffer)  # Shape: (n_queries, k)
    #     level_indices.append(-1)
    #     bucket_sizes.append(self.index.buffer.get_n_objects())

    #     nonempty_level_idx = 0
    #     # 2. Search each bucket across non-empty levels for all queries
    #     for level in self.index.levels:
    #         if self.training_stop_requested():
    #             raise TrainingCanceledError

    #         if level.is_empty():
    #             continue

    #         for bucket in level.buckets.values():
    #             D_bucket, I_bucket, n_candidates = search_fun(bucket)

    #             Ds.append(D_bucket)
    #             Is.append(I_bucket)

    #             level_indices.append(nonempty_level_idx)
    #             bucket_sizes.append(n_candidates)

    #         nonempty_level_idx += 1

    #     # 3. Stack the results from all buckets into tensors of shape (n_buckets_total, n_queries, k)
    #     D_all = torch.stack(Ds, dim=0)
    #     I_all = torch.stack(Is, dim=0)

    #     return (
    #         D_all,
    #         I_all,
    #         torch.tensor(level_indices, dtype=torch.int32),
    #         torch.tensor(bucket_sizes, dtype=torch.int32),
    #     )

    def create_train_data(
        self,
    ) -> tuple[dict[str, Tensor], float, Tensor, float, float, float, float, float, float, float, float]:
        """Create training data for the router based on the current state of the index.

        Returns:
            ``(features, feature_creation_time, scores, score_feature_creation_time, score_model_eval_time,
                score_bucket_ordering_time, score_bucket_search_time, score_bucket_merge_time,
                score_label_generation_time, score_creation_time)`` where
                - ``features`` is a dictionary of feature tensors of shape ``(n_queries, n_items)``.
                - ``feature_creation_time`` is the time taken to create the features.
                - ``scores`` is a tensor of shape ``(n_queries, n_items)`` suitable for the model.
                - ``score_feature_creation_time`` is the time taken to create the features for scoring.
                - ``score_model_eval_time`` is the time taken to evaluate the model for scoring.
                - ``score_bucket_ordering_time`` is the time taken to order the buckets for scoring.
                - ``score_bucket_selection_time`` is the time taken to select the buckets for scoring.
                - ``score_bucket_search_time`` is the time taken to search the buckets for scoring.
                - ``score_bucket_merge_time`` is the time taken to merge the search results for scoring.
                - ``score_label_generation_time`` is the time taken to generate the labels for scoring.
                - ``score_creation_time`` is the time taken to create the scores.

        """
        if self.train_queries is None:
            message = 'Training queries have not been set.'
            raise RuntimeError(message)

        queries = self.train_queries
        query_ids = self.query_ids

        s = time.time()
        X = self.create_features(queries)
        X_used = {k: v for k, v in X.items() if k not in self.not_used_features}
        feature_creation_time = time.time() - s

        # kwargs = {}
        # if 'bucket_probabilities' in X and 'bucket_centroid_similarities' in X:
        #     kwargs['bucket_probabilities'] = X['bucket_probabilities']
        #     kwargs['bucket_centroid_similarities'] = X['bucket_centroid_similarities']

        (
            score_feature_creation_time,
            score_model_eval_time,
            score_bucket_ordering_time,
            score_bucket_selection_time,
            score_bucket_search_time,
            score_bucket_merge_time,
            score_label_generation_time,
            y,
        ) = self.create_scores(queries, query_ids, train_features=X)
        score_creation_time = time.time() - s - feature_creation_time

        assert next(iter(X.values())).shape[0] == y.shape[0], (
            'Mismatch in number of queries between features and scores.'
        )

        return (
            X_used,
            feature_creation_time,
            y,
            score_feature_creation_time,
            score_model_eval_time,
            score_bucket_ordering_time,
            score_bucket_selection_time,
            score_bucket_search_time,
            score_bucket_merge_time,
            score_label_generation_time,
            score_creation_time,
        )

    @abstractmethod
    def create_features(self, queries: Tensor) -> dict[str, Tensor]:
        """Create features for multiple queries.

        Args:
            queries: Tensor of shape ``(n_queries, dim)``.

        Returns:
            Dictionary containing tensors of shape ``(n_queries, n_items)``.

        """
        raise NotImplementedError

    @abstractmethod
    def create_scores(
        self,
        queries: Tensor,
        query_ids: Tensor | None,
        *,
        train_features: dict[str, Tensor] | None = None,
    ) -> tuple[float, float, float, float, float, float, float, Tensor]:
        """Create scores for multiple queries.

        Args:
            queries: Tensor of shape ``(n_queries, dim)``.
            query_ids: Tensor of shape ``(n_queries,)`` containing the IDs of the queries.
                If specified, the scores creation will use caching.
            train_features: Optional dictionary of feature tensors of shape ``(n_queries, n_items)``.
                Used by some routers which would otherwise have to recompute features for scoring.
                If not provided, the router will compute the features on the fly.

        Returns:
            A tuple containing:
            - ``feature_creation_time``
            - ``model_eval_time``
            - ``bucket_ordering_time``
            - ``bucket_selection_time``
            - ``bucket_search_time``
            - ``bucket_merge_time``
            - ``label_generation_time``
            - A tensor of shape ``(n_queries, n_items)`` containing the scores for each query and item.

        """
        raise NotImplementedError

    def _run_training(self, *, X: dict[str, Tensor], y: Tensor, from_scratch: bool = False) -> RouterTrainingStatistics:
        """Run the training procedure for the router.

        This method creates training data and fits the regressor model to it.
        It also handles stopping the training if the stop event is set.

        Args:
            X: A dictionary of feature tensors of shape (n_queries, n_items).
            y: Target values of shape (n_queries, n_items).
            from_scratch: Whether to start training from scratch.

        Returns:
            Router training statistics.

        """
        try:
            if self.training_stop_requested():
                logger.debug('Training stop requested before starting training. Exiting training early.')
                return get_empty_router_training_stats()

            stats = self.regressor.fit(X, y) if from_scratch else self.regressor.partial_fit(X, y)

            return RouterTrainingStatistics(
                success=stats.success,
                feature_creation_time=0.0,  # This will be set in the calling function
                score_creation_time=0.0,  # This will be set in the calling function
                score_feature_creation_time=0.0,  # This will be set in the calling function
                score_model_eval_time=0.0,  # This will be set in the calling
                score_bucket_ordering_time=0.0,  # This will be set in the calling function
                score_bucket_selection_time=0.0,  # This will be set in the calling function
                score_bucket_search_time=0.0,  # This will be set in the calling
                score_bucket_merge_time=0.0,  # This will be set in the calling
                score_label_generation_time=0.0,  # This will be set in the calling
                total_time=0.0,  # This will be set in the calling function
                regressor_stats=stats,
            )
        except TrainingCanceledError:
            logger.debug('Training was canceled during execution. Exiting training early.')
            return get_empty_router_training_stats()

    def train(self) -> Future[RouterTrainingStatistics]:
        """Train the router asynchronously in a separate thread.

        Returns:
            A Future object that will hold the RouterTrainingStatistics once training is complete.

        """
        fut = Future()

        training_job = _TrainingJob(
            is_from_scratch=True,
            pending_changed_items=set(),
            pending_futures=[fut],
        )

        if self.config.synchronous_training:
            self._execute_training_job(training_job)
            return fut

        with self._lock:
            self.stop_training()
            old_futures = self._training_job.pending_futures
            self._training_job = training_job
            self._work_event.set()

        for old_fut in old_futures:
            if not old_fut.done():
                old_fut.set_result(get_empty_router_training_stats())

        logger.debug(
            f'Added from scratch training job to queue. Current queue size: {len(self._training_job.pending_futures)}'
        )

        return fut

    def partial_retrain(
        self,
        changed_items: set,
    ) -> Future[RouterTrainingStatistics]:
        """Retrain (partially) the router asynchronously in a separate thread.

        Args:
            changed_items: A set of indices of items that have changed and should be included in the training data.

        Returns:
            A Future object that will hold the RouterTrainingStatistics once training is complete.

        """
        # Do not cancel ongoing training; we want to queue this partial retraining after any ongoing training.

        fut = Future()

        if self.config.synchronous_training:
            training_job = _TrainingJob(
                is_from_scratch=False,
                pending_changed_items=changed_items,
                pending_futures=[fut],
            )
            self._execute_training_job(training_job)
            return fut

        with self._lock:
            self._training_job.pending_changed_items.update(changed_items)
            self._training_job.pending_futures.append(fut)
            self._work_event.set()

        logger.debug(
            f'Added partial retraining job to queue with {len(changed_items)} changed items.'
            f'Current queue size: {len(self._training_job.pending_futures)}'
        )

        return fut

    def score(
        self,
        queries: Tensor,  # noqa: ARG002
        features: dict[str, Tensor],
    ) -> Tensor:
        """Score the items for the given queries using the trained model.

        Args:
            queries: A tensor of queries of shape ``(n_queries, dim)``.
            features: A dictionary of feature tensors of shape (n_queries, n_items).

        Returns:
            ``scores`` of shape ``(n_queries, n_items)`` suitable for the model.

        """
        self.wait_for_training()

        return self.regressor.predict_per_query(features)

    def get_regressor_analysis(self) -> dict[str, Any]:
        """Return a dictionary containing analysis of the regressor, e.g. permutation importance of features, etc.

        Returns:
            A dictionary containing analysis of the regressor.

        """
        self.wait_for_training()

        # faiss_facade.set_num_threads(self.config.num_train_threads)
        # torch.set_num_threads(1)

        X, _, y, _, _, _, _, _, _, _, _ = self.create_train_data()

        # Limit the number of samples to the reservoir capacity for analysis
        subset_size = self.reservoir.capacity
        if X[next(iter(X))].shape[0] > subset_size:
            indices = torch.randperm(X[next(iter(X))].shape[0])[:subset_size]
            X = {k: v[indices] for k, v in X.items()}
            y = y[indices]

        return self.regressor.get_model_analysis(X, y)

    @property
    @abstractmethod
    def not_used_features(self) -> list[str]:
        """Return a list of feature names that are not used by the router."""
        raise NotImplementedError

    def is_training(self) -> bool:
        """Check if the router is currently training.

        Returns:
            True if the router is currently training, False otherwise.

        """
        with self._lock:
            return bool(self._active_futures or self._training_job.pending_futures)

    def get_allocated_regressor_memory(self) -> int:
        """Return the total memory allocated for the regressor in bytes."""
        return self.regressor.get_allocated_memory()

    def get_allocated_reservoir_memory(self) -> int:
        """Return the total memory allocated for the reservoir in bytes."""
        return self.reservoir.get_allocated_memory()

    def get_allocated_memory(self) -> int:
        """Return the total memory allocated."""
        return self.get_allocated_regressor_memory() + self.get_allocated_reservoir_memory()
