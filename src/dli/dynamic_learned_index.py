from __future__ import annotations

import math
import time
from concurrent.futures import ThreadPoolExecutor
from itertools import chain
from statistics import mean, median
from threading import Lock
from typing import TYPE_CHECKING, Any, override

import torch
from loguru import logger
from torch import arange, empty, float32, int32, take_along_dim
from tqdm import tqdm

from dli import faiss_facade
from dli.abstract_index import AbstractDynamicIndex
from dli.config.index import IndexConfig
from dli.faiss_facade import DistanceFunction, merge_knn_results
from dli.result import (
    BuildResult,
    DeleteStatistics,
    DliBuildResult,
    ExperimentSearchResult,
)
from dli.search_strategy import (
    AutoModelSimilarityDrivenSearchStrategy,
    BucketRouterDrivenSearchStrategy,
    KNNSearchStrategy,
    LevelRouterDrivenSearchStrategy,
    ModelDrivenNormalizedSearchStrategy,
    ModelDrivenSearchStrategy,
    ModelSimilarityDrivenSearchStrategy,
)
from dli.statistic import (
    FrameworkCompactionStatistics,
    FrameworkSearchStatistics,
    PerBucketSearchStatistics,
)
from dli.storage import Buffer
from dli.utils import measure_memory_usage, measure_runtime, time_fmt

if TYPE_CHECKING:
    from torch import Tensor

    from dli.compaction_strategy.compaction_strategy import (
        CompactionStrategy,
        RebuildStrategy,
    )
    from dli.config import DLIConfig, SearchConfig
    from dli.learned_index import LearnedIndex
    from dli.storage import ObjectContainer

SEC_TO_MSEC = 1_000
MSEC_TO_SEC = 1 / SEC_TO_MSEC

PARALLEL_SEARCH = False


class DynamicLearnedIndex(AbstractDynamicIndex):
    def __init__(self, config: DLIConfig) -> None:
        """Initialise the index, buffer, levels, and compaction strategy.

        Args:
            config: Full DLI configuration.

        """
        self.config = config

        faiss_facade.set_num_threads(config.num_threads)
        torch.set_num_threads(config.num_threads)

        # Structural properties
        self.buffer = Buffer(
            config.bucket_shape if config.buffer_size is None else [config.buffer_size, config.bucket_shape[1]],
            cache_k=config.cache_k,
            maintain_statistics=config.maintain_statistics,
            is_always_searched=config.always_search_buffer,
            distance_function=config.distance_function,
            recalculate_centroid=config.recalculate_centroid,
        )
        logger.info(f'Initialized buffer with size {self.buffer.bucket_size}')
        self.levels: list[LearnedIndex] = []
        self.compaction_strategy: CompactionStrategy = config.compaction_strategy(config, self)
        self.rebuild_strategy: RebuildStrategy = config.rebuild_strategy

        # Data properties
        self.dimensionality: int = config.bucket_shape[1]

        # State properties
        self.db_size = 0  # counter for sanity checks and statistics, not essential

        if self.config.router_type is not None:
            assert self.config.router_config is not None, 'Router config must be provided if router is specified'
            self.router = self.config.router_type(self, self.config.router_config)

        else:
            self.router = None

        self.centroid_cache = None
        self.centroid_cache_mask = None

        self.lock = Lock()

    @override
    @measure_runtime
    @measure_memory_usage
    def insert_objects_sequentially(self, X: Tensor, I: Tensor) -> DliBuildResult:
        """Insert vectors one at a time and collect compaction statistics.

        Args:
            X: Vectors to insert, shape ``(n, d)``.
            I: Global object IDs, shape ``(n,)``.

        Returns:
            Build statistics for the insert batch.

        """
        # torch.set_num_threads(1)

        s = time.time()
        per_objects_insertion_statistics: list[FrameworkCompactionStatistics] = []
        for i in range(len(X)):
            index = int(I[i].item())
            statistics = self.insert(X[i], index)
            per_objects_insertion_statistics.append(statistics)

            if (i + 1) % (len(X) // 10) == 0:
                logger.info(f'Inserted {((i + 1) / len(X) * 100):.0f}% ({i + 1}) objects')
                logger.info(f'Allocated memory: {self.measure_total_allocated_memory() / 1024**2:.0f} MB')

        build_time = time.time() - s
        logger.info(f'Inserted {len(X)} objects')
        self.db_size += len(X)

        analysis = None
        if self.router is not None and self.router.regressor is not None:
            analysis = self.router.get_regressor_analysis()

        return DliBuildResult(
            build_time,
            self.collect_stats(),
            'insert',
            per_objects_insertion_statistics,
            n_operations=len(X),
            batch=0,
            regressor_analysis=analysis,
        )

    @measure_runtime
    def bulk_insert(
        self,
        X: Tensor,
        I: Tensor,
    ) -> DliBuildResult:
        """Insert all vectors at once, allocating levels as needed.

        Args:
            X: Vectors to insert, shape ``(n, d)``.
            I: Global object IDs, shape ``(n,)``.

        Returns:
            Build statistics for the bulk insert.

        """
        timer = time.time()
        to_be_inserted = len(X)
        capacity = self.config.bucket_shape[1]
        bucket_size = capacity
        max_level = (
            math.ceil(math.log(max(to_be_inserted, 1) / bucket_size) / math.log(self.config.arity))
            if to_be_inserted > bucket_size
            else 1
        )
        for i in range(max_level):
            new_level_config = IndexConfig(
                index=i + 1,
                n_buckets=pow(self.config.arity, i + 1),
                distance_function=self.config.distance_function,
                bucket_shape=self.config.bucket_shape,
                sample_threshold=self.config.sample_threshold,
                n_training_samples=capacity,
                train_config=self.config.train_config,
                deletion_method=self.config.deletion_method,
                maintain_statistics=self.config.maintain_statistics,
                recalculate_centroid=self.config.recalculate_centroid,
                cache_k=self.config.cache_k,
                retrain_after_every_insert=self.config.retrain_after_every_insert,
            )
            capacity += bucket_size * pow(self.config.arity, i + 1)
            new_level = self.config.index_class(new_level_config)
            self.levels.append(new_level)
            if new_level.get_free_space() >= to_be_inserted:
                new_level.insert(X, I)
                break
        insert_time = time.time() - timer
        return DliBuildResult(
            time=insert_time,
            stats=self.collect_stats(),
            operation='bulk_insert',
            per_object_operation_statistics=[],
            n_operations=1,
            batch=0,
        )

    @override
    @measure_runtime
    def delete_objects_sequentially(self, OIDs: list[int]) -> BuildResult:
        """Delete objects one by one from the index.

        Args:
            OIDs: List of global object IDs to delete.

        Returns:
            Build statistics for the delete batch.

        """
        s = time.time()
        delete_stats = []
        for oid in OIDs:
            delete_result = self.delete(oid)
            assert delete_result is not None, f'Object with OID {oid} not found in the index'
            delete_stats.append(delete_result)
        end_time = time.time() - s
        logger.info(f'Deleted {len(OIDs)} objects in {time_fmt(end_time)}')
        self.db_size -= len(OIDs)
        return DliBuildResult(end_time, self.collect_stats(), 'delete', delete_stats)

    @override
    @measure_runtime
    def search(
        self,
        config: SearchConfig,
        Q: Tensor,
        GT: Tensor,
    ) -> ExperimentSearchResult:
        """Route the search to the sequential or parallel implementation.

        Args:
            config: Search configuration.
            Q: Query vectors of shape ``(n_queries, d)``.
            GT: Ground truth indices of shape ``(n_queries, k)``.

        Returns:
            Aggregated search statistics for all queries.

        """
        if PARALLEL_SEARCH:
            return self.search_parallel(config, Q, GT)

        return self.search_sequential(config, Q, GT)

    @measure_runtime
    def search_sequential(
        self,
        config: SearchConfig,
        Q: Tensor,
        GT: Tensor,
    ) -> ExperimentSearchResult:
        """Search queries one by one and accumulate statistics.

        Args:
            config: Search configuration.
            Q: Query vectors of shape ``(n_queries, d)``.
            GT: Ground truth indices of shape ``(n_queries, k)``.

        Returns:
            Aggregated search statistics for all queries.

        """
        # prepare variables
        logger.info(f'DB size: {self.db_size}')
        n_queries = len(Q)
        n_candidates_per_query = empty(n_queries, dtype=float32)
        per_query_statistics: list[FrameworkSearchStatistics] = [None] * n_queries  # type: ignore
        I = empty((n_queries, config.k), dtype=int32)
        found = torch.zeros((n_queries, config.k), dtype=torch.bool)
        recalls = empty(n_queries, dtype=float32)

        # Time accumulators (seconds unless stated otherwise)
        feature_creation_time_total = 0.0
        model_eval_time_total = 0.0
        bucket_ordering_time_total = 0.0
        bucket_selection_time_total = 0.0

        linear_search_time_ms_total = 0.0
        merge_time_ms_total = 0.0
        search_time_ms_total = 0.0

        # Set the number of threads for Faiss (will be used in the bucket search)
        # faiss_facade.set_num_threads(config.faiss_max_threads)
        # Make torch single-threaded to avoid oversubscription of CPU cores during parallel search
        # torch.set_num_threads(1)
        # if config.faiss_max_threads is not None:
        #     torch.set_num_threads(config.faiss_max_threads)

        s = time.time()

        if config.precompute_query_features:
            query_features = self._precompute_query_features(Q, config)
            query_feature_precomputation_time = time.time() - s
        else:
            query_features = None
            query_feature_precomputation_time = 0.0

        if config.neighbor_count_target is not None:
            logger.info(f'Using neighbor count target of {config.neighbor_count_target:.2f}.')

        # Search for queries one by one
        iterator = tqdm(range(n_queries), total=n_queries) if config.verbose else range(n_queries)
        for i in iterator:
            # Eval model and order buckets
            (
                feature_creation_time,
                model_eval_time,
                bucket_ordering_time,
                router_scores,
                bucket_selection_time,
                bucket_scores,
                buckets_to_visit,
            ) = self.select_buckets(
                Q[i : i + 1],
                config,
                {name: f[i : i + 1] for name, f in query_features.items()} if query_features is not None else None,
            )
            feature_creation_time_total += feature_creation_time
            model_eval_time_total += model_eval_time
            bucket_ordering_time_total += bucket_ordering_time
            bucket_selection_time_total += bucket_selection_time
            buckets_for_query = buckets_to_visit[0]
            scores_for_query = bucket_scores[0]
            router_scores_for_query = router_scores[0] if router_scores is not None else None

            # Search in buckets
            _, I_query, statistics = self.search_single_query(
                Q[i : i + 1],
                buckets_for_query,
                scores_for_query,
                router_scores_for_query,
                config,
                GT[i, : config.k],
            )

            I[i, :] = I_query
            n_candidates_per_query[i] = statistics.total_n_candidates
            per_query_statistics[i] = statistics

            linear_search_time_ms_total += statistics.search_time_in_ms
            merge_time_ms_total += statistics.merge_time_in_ms
            search_time_ms_total += (
                statistics.search_time_in_ms + statistics.merge_time_in_ms + statistics.preparation_time_in_ms
            )

            # Compute recall
            recalls[i] = (
                len(set((I[i, :] + 1).tolist()).intersection(set(GT[i, : config.k].tolist()))) / config.k  # type: ignore
            )

            found[i, :] = torch.isin(GT[i, :], I_query + 1)

        linear_search_time = linear_search_time_ms_total * MSEC_TO_SEC
        merge_time = merge_time_ms_total * MSEC_TO_SEC
        search_time = search_time_ms_total * MSEC_TO_SEC

        return ExperimentSearchResult(
            config=config,
            database_size=self.db_size,
            n_queries=n_queries,
            sum_of_recalls=recalls.sum().item(),
            n_candidates_per_query=n_candidates_per_query,
            per_query_statistics=per_query_statistics,
            model_evaluation_time=model_eval_time_total,
            bucket_ordering_time=bucket_ordering_time_total,
            bucket_selection_time=bucket_selection_time_total,
            linear_search_time=linear_search_time,
            merge_time=merge_time,
            search_time=search_time,
            total_search_time=feature_creation_time_total
            + model_eval_time_total
            + bucket_ordering_time_total
            + bucket_selection_time_total
            + search_time,
            total_time_in_parallel=time.time() - s - query_feature_precomputation_time,
            query_feature_precomputation_time=query_feature_precomputation_time,
            query_feature_creation_time=feature_creation_time_total,
            found=found,
        )

    @measure_runtime
    def search_parallel(
        self,
        config: SearchConfig,
        Q: Tensor,
        GT: Tensor,
    ) -> ExperimentSearchResult:
        """Search queries in parallel using a thread pool and accumulate statistics.

        Args:
            config: Search configuration.
            Q: Query vectors of shape ``(n_queries, d)``.
            GT: Ground truth indices of shape ``(n_queries, k)``.

        Returns:
            Aggregated search statistics for all queries.

        """
        # prepare variables
        s = time.time()
        logger.info(f'DB size: {self.db_size}')
        n_candidates_per_query = empty(len(Q), dtype=float32)
        per_query_statistics: list[FrameworkSearchStatistics] = [None] * len(Q)  # type: ignore
        I = empty((len(Q), config.k), dtype=int32)
        recalls = empty(len(Q), dtype=float32)

        if config.precompute_query_features:
            query_features = self._precompute_query_features(Q, config)
            query_feature_precomputation_time = time.time() - s
        else:
            query_features = None
            query_feature_precomputation_time = 0.0

        # Bucket preparation step - for all queries together
        (
            feature_creation_time,
            model_eval_time,
            bucket_ordering_time,
            router_scores,
            bucket_selection_time,
            bucket_scores,
            buckets_to_visit,
        ) = self.select_buckets(Q, config, query_features)

        # Search step for each query in parallel
        linear_search_time = 0.0
        merge_time = 0.0
        search_time = 0.0

        # faiss_facade.set_num_threads(config.faiss_max_threads)
        # Make torch single-threaded to avoid oversubscription of CPU cores during parallel search
        # torch.set_num_threads(1)
        # if config.faiss_max_threads is not None:
        #     torch.set_num_threads(config.faiss_max_threads)

        with ThreadPoolExecutor(max_workers=config.python_max_workers) as executor:
            results = executor.map(
                lambda i: (
                    i,
                    self.search_single_query(
                        Q[i : i + 1],
                        buckets_to_visit[i],
                        bucket_scores[i],
                        router_scores[i] if router_scores is not None else None,
                        config,
                        GT[i, : config.k],
                    ),
                ),
                range(len(Q)),
            )

            iterator = tqdm(results, total=len(Q)) if config.verbose else results  # type: ignore
            for i, (_, I_query, statistics) in iterator:  # type: ignore
                I[i, :] = I_query
                n_candidates_per_query[i] = statistics.total_n_candidates
                per_query_statistics[i] = statistics
                linear_search_time += statistics.search_time_in_ms
                merge_time += statistics.merge_time_in_ms
                search_time += (
                    statistics.search_time_in_ms + statistics.merge_time_in_ms + statistics.preparation_time_in_ms
                )

        # Compute recall
        for i in range(len(Q)):
            recalls[i] = len(set((I[i, :] + 1).tolist()).intersection(set(GT[i, : config.k].tolist()))) / config.k  # type: ignore

        linear_search_time, merge_time, search_time = (
            linear_search_time * MSEC_TO_SEC,
            merge_time * MSEC_TO_SEC,
            search_time * MSEC_TO_SEC,
        )
        return ExperimentSearchResult(
            config=config,
            database_size=self.db_size,
            n_queries=len(Q),
            sum_of_recalls=recalls.sum().item(),
            n_candidates_per_query=n_candidates_per_query,
            per_query_statistics=per_query_statistics,
            model_evaluation_time=model_eval_time,
            bucket_selection_time=bucket_selection_time,
            bucket_ordering_time=bucket_ordering_time,
            linear_search_time=linear_search_time,
            merge_time=merge_time,
            search_time=search_time,
            total_search_time=model_eval_time + bucket_ordering_time + search_time,
            query_feature_precomputation_time=query_feature_precomputation_time,
            query_feature_creation_time=feature_creation_time,
            total_time_in_parallel=time.time() - s - query_feature_precomputation_time,
        )

    def _precompute_query_features(self, Q: Tensor, config: SearchConfig) -> dict[str, Tensor]:
        """Precompute features used when searching based on the queries.

        Args:
            Q: Query vectors of shape ``(n_queries, d)``.
            config: Search configuration.

        Returns:
            A dictionary containing the precomputed features.

        """
        if config.search_strategy == ModelSimilarityDrivenSearchStrategy:
            return {'bucket_centroid_similarities': self._compute_bucket_centroid_similarities(Q)}
        if config.search_strategy in (BucketRouterDrivenSearchStrategy, LevelRouterDrivenSearchStrategy):
            assert self.router is not None, 'Router must be initialized to precompute features for router-driven search'
            return self.router.create_features(Q)
        return {}

    def get_nonempty_bucket_coordinates(self) -> list[tuple[int, int]]:
        """Get the coordinates of all buckets on nonempty levels.

        Returns:
            A list of tuples ``(level_index, bucket_index)``.

        """
        nonempty_buckets = [(-1, 0)]
        for level_idx, level in enumerate(self.levels):
            if level.is_empty():
                continue
            for bucket_idx, bucket in level.buckets.items():
                if bucket.is_empty():
                    continue
                nonempty_buckets.append((level_idx, bucket_idx))
        return nonempty_buckets

    def get_nonempty_level_coordinates(self) -> list[tuple[int,]]:
        nonempty_levels = []
        for level_idx, level in enumerate(self.levels):
            if level.is_empty():
                continue
            nonempty_levels.append((level_idx,))

        return nonempty_levels

    def select_buckets(  # noqa: PLR0911
        self,
        Q: Tensor,
        config: SearchConfig,
        query_features: dict[str, Tensor] | None = None,
    ) -> tuple[
        float,
        float,
        float,
        list[dict[tuple[int, ...], float]] | None,
        float,
        list[list[float]],
        list[list[ObjectContainer]],
    ]:
        """Compute the ordered buckets to search for each query.

        Args:
            Q: Query vectors of shape ``(n_queries, d)``.
            config: Search configuration.
            query_features: Precomputed features for the queries, used in some search strategies.

        Returns:
            ``(feature_creation_time, model_eval_time, bucket_ordering_time, router_scores_per_query,
                bucket_selection_time, bucket_scores_per_query, buckets_per_query)`` where
            - ``scores_per_query`` contains the scores for each bucket and query, and
            - ``buckets_per_query`` contains the ordered buckets to visit for each query.

        Raises:
            AssertionError: If the search strategy is unknown.

        """
        if config.search_strategy == ModelDrivenSearchStrategy:
            return (0.0, *self.select_buckets_model_driven(Q, False, config.n_candidates))
        if config.search_strategy == ModelDrivenNormalizedSearchStrategy:
            return (0.0, *self.select_buckets_model_driven(Q, True, config.n_candidates))
        if config.search_strategy == KNNSearchStrategy:
            return (0.0, *self.select_buckets_knn(Q, config))
        if config.search_strategy == BucketRouterDrivenSearchStrategy:
            return self.select_buckets_bucket_router_driven(
                Q, config.n_candidates, config.k, query_features, config.neighbor_count_target
            )
        if config.search_strategy == LevelRouterDrivenSearchStrategy:
            return self.select_buckets_level_router_driven(Q, config.n_candidates, query_features)
        if config.search_strategy == ModelSimilarityDrivenSearchStrategy:
            assert config.alpha is not None, (
                'Alpha parameter must be provided for model-similarity-driven bucket selection'
            )
            return self.select_buckets_model_similarity_driven(
                Q,
                config.n_candidates,
                config.alpha,
                query_features['bucket_centroid_similarities'] if query_features is not None else None,
            )
        if config.search_strategy == AutoModelSimilarityDrivenSearchStrategy:
            return self.select_buckets_auto_model_similarity_driven(
                Q,
                config.n_candidates,
                query_features,
            )
        raise AssertionError(f'Unknown search strategy: {config.search_strategy}')

    def select_buckets_knn(
        self, Q: Tensor, config: SearchConfig
    ) -> tuple[float, float, None, float, list[list[float]], list[list[ObjectContainer]]]:
        """Select buckets for each query using a DFS based traversal strategy.

        Args:
            Q: Query vectors of shape ``(n_queries, d)``.
            config: Search configuration.

        Returns:
            ``(model_eval_time, bucket_ordering_time, None,
            bucket_selection_time, scores_per_query, buckets_per_query)``.

        """
        s = time.time()
        # initialize search strategy with the arity and depth information, to enable
        # DFS - based labeling of the buckets
        search_strategy = config.search_strategy(self.config.arity, len(self.levels))

        total_model_eval_time = 0.0
        per_level_bucket_ids: list[Tensor] = []
        per_level_bucket_probs: list[Tensor] = []

        # get buckets on each level, ordered by the model predictions
        for level in self.levels:
            model_eval_start = time.time()
            bucket_probs, bucket_ids = level.predict_top_k_bucket_probabilities(Q, level.get_n_buckets())
            total_model_eval_time += time.time() - model_eval_start
            per_level_bucket_ids.append(bucket_ids)
            per_level_bucket_probs.append(bucket_probs)

        # get buckets order for each query
        buckets_per_query: list[list[ObjectContainer]] = []
        probs_per_query: list[list[float]] = []
        for i in range(len(Q)):
            # Start with the buffer
            buckets_per_query.append([self.buffer])
            probs_per_query.append([1.0])  # Buffer bucket has a probability of 1.0
            # Go through the level and bucket indices pairs (generated by the strategy)
            for level_idx, bucket_order in search_strategy.get_bucket_indices():
                # get as they are on the level (not ordered)
                buckets = self.levels[level_idx].buckets
                # get the index of the bucket based on the order given by the strategy
                bucket_index = per_level_bucket_ids[level_idx][i, bucket_order]  # type: ignore
                bucket_prob = per_level_bucket_probs[level_idx][i, bucket_order]  # type: ignore

                # save the bucket
                buckets_per_query[i].append(
                    buckets[bucket_index.item()],  # type: ignore
                )
                probs_per_query[i].append(bucket_prob.item())  # type: ignore

        total_bucket_ordering_time = time.time() - s - total_model_eval_time
        return (
            total_model_eval_time,
            total_bucket_ordering_time,
            None,  # No router scores for KNN search
            *self._get_buckets_for_ncandidates(probs_per_query, buckets_per_query, config.n_candidates),
        )

    def select_buckets_bucket_router_driven(
        self,
        Q: Tensor,
        n_candidates: int,
        k: int,
        features: dict[str, Tensor] | None = None,
        neighbor_count_target: float | None = None,
    ) -> tuple[
        float, float, float, list[dict[tuple[int, ...], float]], float, list[list[float]], list[list[ObjectContainer]]
    ]:
        """Select buckets for each query by scoring all buckets with the router.

        @author: Jan Mach; Google Gemini assistant

        Args:
            Q: Query vectors of shape ``(n_queries, d)``.
            n_candidates: Minimum number of candidate objects to include per query.
            k: The number of nearest neighbors we are searching for.
            features: Precomputed features for the queries, used in some search strategies.
            neighbor_count_target: Optional target for the number of neighbors to include.
                When specified, the router will select buckets until it decides that the neighbor count target is met.
                This can only be used with a router whose scores have a cardinal interpretation (MSE regression).

        Returns:
            ``(feature_creation_time, model_evaluation_time, bucket_ordering_time,
                router_scores_per_query, bucket_selection_time, scores_per_query, buckets_per_query)``.

        """
        assert self.router is not None, 'Router must be initialized to use router-driven bucket selection'

        if neighbor_count_target is not None:
            assert self.router.regressor.loss_is_pointwise, (
                'Router regressor must have cardinal scores to use recall target'
            )

        s = time.time()

        # Create all router features in one place.
        if features is None:
            features = self.router.create_features(Q)

        level_index = features['level_index'].clone().to(int32) - 1  # Make buffer level -1
        bucket_index = features['bucket_index'].clone().to(int32)

        feature_creation_time = time.time() - s

        scores = self.router.score(Q, features)

        bucket_keys = [
            (int(lvl), int(bkt))
            for lvl, bkt in zip(
                level_index[0].cpu().tolist(),
                bucket_index[0].cpu().tolist(),
                strict=True,
            )
        ]
        scores_list = scores.cpu().tolist()
        output_scores = [dict(zip(bucket_keys, scr_row, strict=True)) for scr_row in scores_list]

        model_evaluation_time = time.time() - s - feature_creation_time

        # Determine the order of buckets according to router scores.
        sorted_idxs = scores.argsort(dim=1, descending=True)

        level_ids = take_along_dim(
            level_index,
            sorted_idxs,
            dim=1,
        )
        bucket_ids = take_along_dim(
            bucket_index,
            sorted_idxs,
            dim=1,
        )

        all_scores = [scores[i, sorted_idxs[i, :]].tolist() for i in range(len(Q))]

        all_buckets = [self._get_buckets_to_visit(i, level_ids, bucket_ids) for i in range(len(Q))]

        buffer_included: bool = not self.config.always_search_buffer

        if not buffer_included:
            # Add the buffer
            for i in range(len(all_buckets)):
                all_buckets[i].insert(0, self.buffer)
                all_scores[i].insert(0, float('inf'))  # Buffer bucket has a maximum score

        bucket_ordering_time = time.time() - s - feature_creation_time - model_evaluation_time

        return (
            feature_creation_time,
            model_evaluation_time,
            bucket_ordering_time,
            output_scores,
            *self._get_buckets_for_ncandidates(
                all_scores,
                all_buckets,
                n_candidates,
                neighbor_count_target=neighbor_count_target,
                k=k,
            ),
        )

    def select_buckets_level_router_driven(
        self,
        Q: Tensor,
        n_candidates: int,
        features: dict[str, Tensor] | None = None,
    ) -> tuple[
        float, float, float, list[dict[tuple[int, ...], float]], float, list[list[float]], list[list[ObjectContainer]]
    ]:
        """Select buckets for each query by scoring levels and selecting buckets based on their probabilities.

        @author: Jan Mach; Google Gemini assistant

        Args:
            Q: Query vectors of shape ``(n_queries, d)``.
            n_candidates: Minimum number of candidate objects to include per query.
            features: Precomputed features for the queries, used in some search strategies.

        Returns:
            ``(feature_creation_time, model_evaluation_time, bucket_ordering_time,
                router_scores, bucket_selection_time, scores_per_query, buckets_per_query)``.

        """
        assert self.router is not None, 'Level router must be initialized to use level router-driven bucket selection'
        s = time.time()

        # Create all non-empty level router features in one place.
        if features is None:
            features = self.router.create_features(Q)

        bucket_probabilities = features.pop('bucket_probabilities')
        bucket_level_index = features.pop('bucket_level_index') - 1  # Make buffer level -1
        bucket_index = features.pop('bucket_index')

        nonempty_level_ids = sorted(bucket_level_index.unique().tolist())

        for level_id in nonempty_level_ids:
            if level_id == -1:
                continue

            level_mask = bucket_level_index[0] == level_id
            bucket_probabilities[:, level_mask] = self._normalize_probabilities(
                bucket_probabilities[:, level_mask],
                level_id,
            )

        feature_creation_time = time.time() - s

        # Predict scores for non-empty levels
        scores = self.router.score(Q, features).clamp(min=0.0)

        scores_list = scores.cpu().tolist()
        output_scores = [
            {(level_id,): score for level_id, score in zip(nonempty_level_ids, scr_row, strict=True)}
            for scr_row in scores_list
        ]

        num_levels = scores.shape[1]
        row_sums = scores.sum(dim=1, keepdim=True)

        EPSILON = 1e-8

        # Fallback to uniform probabilities when all predicted scores for a query are 0 (e.g., dead ReLU)
        normalized_scores = torch.where(
            row_sums > EPSILON,
            scores / row_sums.clamp(min=EPSILON),
            torch.full_like(scores, 1.0 / num_levels),
        )

        raw_budgets = normalized_scores * n_candidates
        level_budgets = torch.floor(raw_budgets).long()
        remaining_budget = (n_candidates - level_budgets.sum(dim=1)).clamp(min=0)  # (n_queries,)

        # Distribute remaining fractional candidate allocations (guaranteed < num_levels per query)
        fractional_parts = raw_budgets - level_budgets.float()
        _, top_indices = torch.topk(fractional_parts, k=num_levels, dim=1)
        rank_mask = torch.arange(num_levels, device=Q.device).unsqueeze(0) < remaining_budget.unsqueeze(1)
        level_budgets.scatter_add_(1, top_indices, rank_mask.long())

        model_evaluation_time = time.time() - s - feature_creation_time

        sorted_idxs = bucket_probabilities.argsort(dim=1, descending=True)
        level_ids = take_along_dim(bucket_level_index, sorted_idxs, dim=1)
        bucket_ids = take_along_dim(bucket_index, sorted_idxs, dim=1)
        all_buckets = [self._get_buckets_to_visit(i, level_ids, bucket_ids) for i in range(len(Q))]
        all_probs = [bucket_probabilities[i, sorted_idxs[i, :]].tolist() for i in range(len(Q))]
        level_budgets_list = [
            {idx: int(budget.item()) for idx, budget in zip(nonempty_level_ids, level_budgets[i, :], strict=True)}
            for i in range(len(Q))
        ]

        buffer_included: bool = not self.config.always_search_buffer

        if not buffer_included:
            buffer_budget = max(self.buffer.get_n_objects(), 1)
            for i in range(len(all_buckets)):
                all_buckets[i].insert(0, self.buffer)
                all_probs[i].insert(0, float('inf'))  # Buffer bucket has a maximum score
                level_budgets = level_budgets_list[i]
                steal = buffer_budget / len(level_budgets)
                level_budgets_list[i] = {l: int(b - steal) for l, b in level_budgets.items()} | {-1: buffer_budget}

        bucket_ordering_time = time.time() - s - feature_creation_time - model_evaluation_time

        features['bucket_probabilities'] = bucket_probabilities
        features['bucket_level_index'] = bucket_level_index + 1  # Make buffer level 0
        features['bucket_index'] = bucket_index

        return (
            feature_creation_time,
            model_evaluation_time,
            bucket_ordering_time,
            output_scores,
            *self._get_buckets_for_ncandidates(all_probs, all_buckets, n_candidates, level_budgets_list),
        )

    def _get_buckets_to_visit(self, i: int, level_ids: Tensor, bucket_ids: Tensor) -> list[ObjectContainer]:
        """Transform level and bucket ID tensors into a list of buckets to visit for query ``i``.

        Args:
            i: Index of the query, used to slice the correct row from the ID tensors.
            level_ids: Level indices for each bucket slot, shape ``(n_queries, n_buckets)``.
            bucket_ids: Bucket indices within each level, shape ``(n_queries, n_buckets)``.

        Returns:
            Ordered list of buckets to visit for query ``i``, starting with the buffer.

        """
        return [
            self.levels[level_idx].buckets[bucket_idx] if level_idx >= 0 else self.buffer  # type: ignore
            for level_idx, bucket_idx in zip(level_ids[i, :].tolist(), bucket_ids[i, :].tolist(), strict=True)  # type: ignore
        ]

    def select_buckets_model_driven(
        self,
        Q: Tensor,
        normalize: bool,  # noqa: FBT001
        n_candidates: int,
    ) -> tuple[float, float, None, float, list[list[float]], list[list[ObjectContainer]]]:
        """Select buckets for each query by scoring all buckets with the model.

        Args:
            Q: Query vectors of shape ``(n_queries, d)``.
            normalize: If True, normalise probabilities across levels before ranking.
            n_candidates: Minimum number of candidate objects to include per query.

        Returns:
            ``(model_eval_time, bucket_ordering_time, router_scores,
            bucket_selection_time, buckets_per_query)``.

        """
        s = time.time()

        # Collect bucket probabilities from each level
        n_buckets = self._get_n_buckets_from_valid_levels() + 1  # +1 for the buffer bucket

        bucket_probabilities = empty((len(Q), n_buckets), dtype=float32)
        level_index = empty((len(Q), n_buckets), dtype=int32)
        bucket_index = empty((len(Q), n_buckets), dtype=int32)
        offset = 1
        bucket_probabilities[:, 0] = 1.0  # Buffer bucket has a probability of 1.0
        level_index[:, 0] = -1  # Buffer bucket has no level
        bucket_index[:, 0] = -1  # Buffer bucket has no index

        total_model_evaluation = 0.0
        for level_idx, level in enumerate(self.levels):
            if level.is_empty():
                continue

            model_eval_start = time.time()
            prediction = level.predict_bucket_probabilities(Q)
            total_model_evaluation += time.time() - model_eval_start

            if normalize:
                prediction = self._normalize_probabilities(prediction, level_idx)

            bucket_probabilities[:, offset : offset + prediction.shape[1]] = prediction
            level_index[:, offset : offset + prediction.shape[1]] = level_idx
            bucket_index[:, offset : offset + prediction.shape[1]] = arange(prediction.shape[1])
            offset += prediction.shape[1]

        # Determine the order of buckets
        sorted_idxs = bucket_probabilities.argsort(dim=1, descending=True)
        level_ids = take_along_dim(level_index, sorted_idxs, dim=1)
        bucket_ids = take_along_dim(bucket_index, sorted_idxs, dim=1)
        all_buckets = [self._get_buckets_to_visit(i, level_ids, bucket_ids) for i in range(len(Q))]
        all_probs = [bucket_probabilities[i, sorted_idxs[i, :]].tolist() for i in range(len(Q))]

        bucket_ordering_time = time.time() - s - total_model_evaluation
        return (
            total_model_evaluation,
            bucket_ordering_time,
            None,  # No router scores for model-driven search
            *self._get_buckets_for_ncandidates(all_probs, all_buckets, n_candidates),
        )

    def _compute_centroid_similarities(self, queries: Tensor, centroids: Tensor) -> Tensor:
        """Compute the similarity between queries and centroids based on the configured distance function.

        Args:
            queries: Query vectors of shape ``(n_queries, dim)``.
            centroids: Centroid vectors of shape ``(n_centroids, dim)``.

        Returns:
            Similarity scores of shape ``(n_queries, n_centroids)``.

        """
        match self.config.distance_function:
            case DistanceFunction.L2:
                # Convert distances to similarities by multiplying by -1.0, so that higher indicates closer.
                return -torch.cdist(queries, centroids, p=2.0)
            case DistanceFunction.INNER_PRODUCT:
                return torch.mm(queries, centroids.T)
            case _:
                raise ValueError(f'Unsupported distance function: {self.config.distance_function}')

    def _compute_bucket_centroid_similarities(self, queries: Tensor, default_value: float = float('-inf')) -> Tensor:
        """Compute the similarity between queries and all bucket centroids.

        Args:
            queries: Query vectors of shape ``(n_queries, dim)``.
            default_value: Value to assign for empty buckets.

        Returns:
            Similarity scores of shape ``(n_queries, n_buckets_on_nonempty_levels)``.

        """
        assert self.centroid_cache is not None, (
            'Centroid cache must be initialized to compute bucket centroid similarities'
        )
        assert self.centroid_cache_mask is not None, (
            'Centroids must be computed and cached to compute bucket centroid similarities'
        )

        bucket_centroid_similarities = torch.full(
            (len(queries), self.centroid_cache.shape[0]),
            default_value,
            dtype=queries.dtype,
            device=queries.device,
        )

        bucket_centroid_similarities[:, self.centroid_cache_mask] = self._compute_centroid_similarities(
            queries, self.centroid_cache[self.centroid_cache_mask]
        )

        return bucket_centroid_similarities

    def _select_buckets_model_similarity_driven_helper(  # noqa: PLR0913
        self,
        n_candidates: int,
        bucket_probabilities: Tensor,
        bucket_centroid_similarities: Tensor,
        level_index: Tensor,
        bucket_index: Tensor,
        alphas: Tensor,
        s: float,
        *,
        predicted: bool = False,
    ) -> tuple[float, list[dict[tuple[int, ...], float]] | None, list[list[float]], list[list[ObjectContainer]]]:
        eps = 1e-12

        bucket_similarity_log_softmax = torch.log_softmax(bucket_centroid_similarities, dim=1)

        bucket_scores = (
            alphas * torch.log(bucket_probabilities.clamp_min(eps)) + (1 - alphas) * bucket_similarity_log_softmax
        )

        # Determine the order of buckets
        sorted_idxs = bucket_scores.argsort(dim=1, descending=True)
        level_ids = take_along_dim(level_index, sorted_idxs, dim=1)
        bucket_ids = take_along_dim(bucket_index, sorted_idxs, dim=1)
        all_buckets = [self._get_buckets_to_visit(i, level_ids, bucket_ids) for i in range(len(bucket_probabilities))]
        all_scores = [bucket_scores[i, sorted_idxs[i, :]].tolist() for i in range(len(bucket_probabilities))]

        buffer_included: bool = not self.config.always_search_buffer

        if not buffer_included:
            for i in range(len(all_buckets)):
                all_buckets[i].insert(0, self.buffer)
                all_scores[i].insert(0, float('inf'))  # Buffer bucket has a maximum score

        bucket_ordering_time = time.time() - s

        output_scores = None
        if predicted:
            output_scores = []
            for query_idx in range(len(alphas)):
                output_scores.append({(): alphas[query_idx].item()})

        return (
            bucket_ordering_time,
            output_scores,
            *self._get_buckets_for_ncandidates(all_scores, all_buckets, n_candidates),
        )

    def select_buckets_auto_model_similarity_driven(
        self,
        Q: Tensor,
        n_candidates: int,
        features: dict[str, Tensor] | None,
    ) -> tuple[
        float, float, float, list[dict[tuple[int, ...], float]], float, list[list[float]], list[list[ObjectContainer]]
    ]:
        """Select buckets for each query by scoring all buckets with the model.

        @author: Jan Mach; Google Gemini assistant

        Args:
            Q: Query vectors of shape ``(n_queries, d)``.
            n_candidates: Minimum number of candidate objects to include per query.
            alpha: Weighting factor for combining model probabilities and distance-based scores.
            features: Dictionary of features for each query.

        Returns:
            ``(feature_creation_time, model_eval_time, bucket_ordering_time, router_scores,
            bucket_selection_time, bucket_scores, buckets_per_query)``.

        """
        assert self.router is not None, 'Alpha parameter can only be automatically determined if a router is present'
        s = time.time()

        if features is None:
            features = self.router.create_features(Q)

        feature_creation_time = time.time() - s

        bucket_probabilities = features.pop('bucket_probabilities')
        bucket_centroid_similarities = features.pop('bucket_centroid_similarities')
        level_index = features.pop('level_index') - 1  # Make buffer level -1
        bucket_index = features.pop('bucket_index')

        alphas = self.router.score(Q, features)

        model_evaluation_time = time.time() - s - feature_creation_time

        features['bucket_probabilities'] = bucket_probabilities
        features['bucket_centroid_similarities'] = bucket_centroid_similarities
        features['level_index'] = level_index + 1  # Make buffer level 0
        features['bucket_index'] = bucket_index

        return (
            feature_creation_time,
            model_evaluation_time,
            *self._select_buckets_model_similarity_driven_helper(
                n_candidates,
                bucket_probabilities,
                bucket_centroid_similarities,
                level_index,
                bucket_index,
                alphas,
                s + feature_creation_time + model_evaluation_time,
                predicted=True,
            ),
        )

    def select_buckets_model_similarity_driven(
        self,
        Q: Tensor,
        n_candidates: int,
        alpha: float,
        bucket_centroid_similarities: Tensor | None,
    ) -> tuple[float, float, float, None, float, list[list[float]], list[list[ObjectContainer]]]:
        """Select buckets for each query by scoring all buckets with the model.

        @author: Jan Mach; Google Gemini assistant

        Args:
            Q: Query vectors of shape ``(n_queries, d)``.
            n_candidates: Minimum number of candidate objects to include per query.
            alpha: Weighting factor for combining model probabilities and distance-based scores.
            bucket_centroid_similarities: Tensor of shape ``(n_queries, n_buckets)``
                containing the similarity scores between queries and bucket centroids.

        Returns:
            ``(feature_creation_time, model_eval_time, bucket_ordering_time, None,
            bucket_selection_time, bucket_scores, buckets_per_query)``.

        """
        s = time.time()

        if bucket_centroid_similarities is None:
            bucket_centroid_similarities = self._compute_bucket_centroid_similarities(Q)

        feature_creation_time = time.time() - s

        include_buffer: bool = not self.config.always_search_buffer

        # Collect bucket probabilities from each level
        n_buckets = self._get_n_buckets_from_valid_levels() + include_buffer  # +1 for the buffer bucket

        bucket_probabilities = empty((len(Q), n_buckets), dtype=float32)
        level_index = empty((len(Q), n_buckets), dtype=int32)
        bucket_index = empty((len(Q), n_buckets), dtype=int32)

        offset = 0
        if include_buffer:
            bucket_probabilities[:, 0] = 1.0  # Buffer bucket has a probability of 1.0
            level_index[:, 0] = -1  # Buffer bucket has no level
            bucket_index[:, 0] = 0
            offset = 1

        for level_idx, level in enumerate(self.levels):
            if level.is_empty():
                continue

            prediction = level.predict_bucket_probabilities(Q)

            bucket_probabilities[:, offset : offset + prediction.shape[1]] = prediction
            level_index[:, offset : offset + prediction.shape[1]] = level_idx
            bucket_index[:, offset : offset + prediction.shape[1]] = arange(prediction.shape[1])

            offset += prediction.shape[1]

        model_evaluation_time = time.time() - s - feature_creation_time

        return (
            feature_creation_time,
            model_evaluation_time,
            *self._select_buckets_model_similarity_driven_helper(
                n_candidates,
                bucket_probabilities,
                bucket_centroid_similarities,
                level_index,
                bucket_index,
                torch.full((len(Q),), alpha, dtype=torch.float32),
                s + feature_creation_time + model_evaluation_time,
                predicted=False,
            ),
        )

    def _get_buckets_for_ncandidates(  # noqa: C901
        self,
        sorted_scores: list[list[float]],
        sorted_buckets: list[list[ObjectContainer]],
        n_candidates: int,
        # level_ids: list[list[int]] | None = None,
        level_budgets: list[dict[int, int]] | None = None,
        neighbor_count_target: float | None = None,
        k: int | None = None,
    ) -> tuple[float, list[list[float]], list[list[ObjectContainer]]]:
        """Return the first buckets and their scores for each query that cover at least ``n_candidates`` objects.

        Args:
            sorted_scores: Scores for each query, ordered by priority.
            sorted_buckets: Buckets for each query, ordered by priority.
            n_candidates: Minimum number of candidate objects to include per query.
            level_ids: Optional tensor of shape ``(n_queries, n_buckets)`` containing the level indices for each bucket.
            level_budgets: Optional tensor of shape ``(n_queries, n_levels)`` containing the budget for each level.
            neighbor_count_target: Optional target for the number of neighbors to include.
                When specified, the router will select buckets until it decides that the neighbor count target is met.
                This can only be used with a router whose scores have a cardinal interpretation (MSE regression).
            k: The number of nearest neighbors we are searching for.

        Returns:
            A tuple containing bucket selection time, a list of lists of scores and a list of lists of buckets.
            Trimmed list of buckets per query, each covering at least ``n_candidates`` objects.

        """
        # using_budget = level_ids is not None and level_budgets is not None
        # assert (level_ids is None and level_budgets is None) or using_budget, (
        #     'Both level_ids and level_budgets must be provided together, or neither.'
        # )
        s = time.time()
        using_budget = level_budgets is not None

        buckets_to_visit = []
        scores_to_visit = []

        # Zip query inputs alongside their level_ids and level_budgets if using budgets
        query_iter = zip(
            sorted_scores,
            sorted_buckets,
            # level_ids if using_budget else [None] * len(sorted_scores),
            level_budgets if using_budget else [None] * len(sorted_scores),
            strict=True,
        )

        # For each query
        for (
            all_query_scores,
            all_query_buckets,
            # q_level_ids,
            q_level_budgets,
        ) in query_iter:
            query_buckets = []
            query_scores = []
            total_objects = 0
            expected_neighbors = 0.0

            if neighbor_count_target is not None and k is not None:
                skip = 0
                if self.config.always_search_buffer:
                    skip = 1

                query_normalized_scores = [
                    max(0.0, score) * n_objs
                    for score, n_objs in zip(
                        all_query_scores[skip:],
                        [bucket.get_n_objects() for bucket in all_query_buckets][skip:],
                        strict=True,
                    )
                ]
                query_normalized_scores_sum = sum(query_normalized_scores)

                # if query_normalized_scores_sum <= k:
                #     # If the sum of normalized scores is less than or equal to k, we can include all buckets
                #     scaling_factor = 1.0
                # else:
                #     # If the sum of normalized scores is greater than k, we need to scale the scores
                #     scaling_factor = k / query_normalized_scores_sum if query_normalized_scores_sum > 0 else 0.0

                # Always scale the scores to ensure that the total expected number of neighbors is k
                scaling_factor = k / query_normalized_scores_sum if query_normalized_scores_sum > 0 else 0.0
                all_query_scores_normalized_scaled = [
                    normalized_score * scaling_factor for normalized_score in query_normalized_scores
                ]
                if self.config.always_search_buffer:
                    all_query_scores_normalized_scaled.insert(0, 0.0)  # Buffer bucket has no expected neighbors
            else:
                all_query_scores_normalized_scaled = all_query_scores
                if self.config.always_search_buffer:
                    all_query_scores_normalized_scaled[0] = 0.0  # Buffer bucket has no expected neighbors

            # Track current object count allocated per level for this query
            level_counts: dict[int, int] = {}

            bucket_iter = zip(
                all_query_scores,
                all_query_scores_normalized_scaled,
                all_query_buckets,
                # q_level_ids if using_budget else [None] * len(all_query_scores),
                strict=True,
            )

            # For each bucket
            for score, score_normalized_scaled, bucket in bucket_iter:
                if total_objects >= n_candidates:
                    break

                if neighbor_count_target is not None and expected_neighbors >= neighbor_count_target:
                    break

                n_objs = bucket.get_n_objects()

                if using_budget:
                    lvl_id = bucket.level - 1
                    current_lvl_count = level_counts.get(lvl_id, 0)
                    lvl_budget = q_level_budgets[lvl_id]

                    # Skip bucket if the level budget has already been reached or exceeded
                    if current_lvl_count >= lvl_budget:
                        continue

                    level_counts[lvl_id] = current_lvl_count + n_objs

                query_buckets.append(bucket)
                query_scores.append(score)
                total_objects += n_objs
                expected_neighbors += max(0.0, score_normalized_scaled)

            buckets_to_visit.append(query_buckets)
            scores_to_visit.append(query_scores)

        return time.time() - s, scores_to_visit, buckets_to_visit

    def _normalize_probabilities(self, bucket_probabilities: Tensor, level_idx: int) -> Tensor:
        """Scale bucket probabilities by ``arity ** level_idx``.

        Args:
            bucket_probabilities: Probabilities of shape ``(n_queries, n_buckets)``.
            level_idx: 0-based index of the level these probabilities belong to.

        Returns:
            Scaled tensor of shape ``(n_queries, n_buckets)``.

        """
        normalization_factor = self.config.arity**level_idx
        return bucket_probabilities * normalization_factor

    def insert(self, X: Tensor, I: int) -> FrameworkCompactionStatistics:
        """Insert a single vector into the index.

        Args:
            X: Vector of shape ``(d,)``.
            I: Global object ID.

        Returns:
            Compaction statistics for this insertion step.

        """
        assert X.shape == (self.dimensionality,)
        return self.compact(X, I)

    def delete(self, oid: int) -> DeleteStatistics | None:
        """Delete the object with the given OID from the index.

        Searches the buffer first, then levels from deepest to shallowest.
        Triggers a rebuild if the affected level becomes under-utilised.

        Args:
            oid: Global object ID to delete.

        Returns:
            Delete statistics, or ``None`` if the object was not found.

        """
        return self.compaction_strategy.delete(oid)

    @override
    def find_position(self, oids: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """Find the locations for the given OIDs.

        Args:
            oids: Global object IDs to find, shape ``(n,)``.

        Returns:
            A tuple containing:
            - Levels of shape ``(n,)`` indicating the level each vector was found in.
            - Bucket indices of shape ``(n,)`` indicating the bucket each vector was found in.
            - Number of objects in the bucket of shape ``(n,)``.

        """
        levels = empty(len(oids), dtype=int32)
        bucket_indices = empty(len(oids), dtype=int32)
        bucket_sizes = empty(len(oids), dtype=int32)
        found = torch.zeros(len(oids), dtype=torch.bool)

        buffer_mask = torch.isin(oids, self.buffer.ids)
        levels[buffer_mask] = -1
        bucket_indices[buffer_mask] = -1
        bucket_sizes[buffer_mask] = self.buffer.get_n_objects()
        found[buffer_mask] = True

        for level_idx, level in enumerate(self.levels):
            for bucket_idx, bucket in level.buckets.items():
                bucket_mask = torch.isin(oids, bucket.ids)
                levels[bucket_mask] = level_idx
                bucket_indices[bucket_mask] = bucket_idx
                bucket_sizes[bucket_mask] = bucket.get_n_objects()
                found[bucket_mask] = True

        if not found.all():
            missing_oids = oids[~found].tolist()
            raise ValueError(f'Some OIDs were not found in the index: {missing_oids}')

        return levels, bucket_indices, bucket_sizes

    def is_under_utilized(self, level_idx: int) -> bool:
        """Return True if a level contains fewer objects than its minimum capacity.

        Minimum capacity is defined as the maximum capacity of the level above.

        Args:
            level_idx: 0-based index of the level to check.

        Returns:
            True if the level is under-utilised, False otherwise.

        """
        assert level_idx >= 0
        assert level_idx < len(self.levels)
        level = self.levels[level_idx]
        min_capacity = self.config.bucket_shape[0] * (self.config.arity**level_idx)
        return level.get_n_objects() < min_capacity

    def refresh_centroid_cache(self) -> None:
        include_buffer = not self.config.always_search_buffer

        centroids_and_nones = []

        if include_buffer:
            if not self.buffer.is_empty():
                centroids_and_nones.append(self.buffer.container_statistics['centroid'])
            else:
                centroids_and_nones.append(None)

        for level in self.levels:
            if level.is_empty():
                continue

            centroids_and_nones.extend(level.get_bucket_centroids())

        centroids = [c for c in centroids_and_nones if c is not None]
        centroid_indices = [i for i, c in enumerate(centroids_and_nones) if c is not None]
        total_buckets = len(centroids_and_nones)

        self.centroid_cache = torch.full((total_buckets, self.dimensionality), float('nan'), dtype=torch.float32)
        if centroids:
            centroids_tensor = torch.stack(centroids)
            self.centroid_cache[centroid_indices, :] = centroids_tensor
            self.centroid_cache_mask = torch.zeros(total_buckets, dtype=torch.bool)
            self.centroid_cache_mask[centroid_indices] = True

    def compact(self, X: Tensor, I: int) -> FrameworkCompactionStatistics:
        """Insert a vector and trigger compaction via the configured strategy.

        Args:
            X: Vector of shape ``(d,)``.
            I: Global object ID.

        Returns:
            Compaction statistics for this step.

        """
        with self.lock:
            return self.compaction_strategy.insert_compact(X, I)

    def search_single_query(
        self,
        query: Tensor,
        buckets_to_visit: list[ObjectContainer],
        bucket_scores: list[float] | None,
        router_scores: dict[tuple[int, ...], float] | None,
        config: SearchConfig,
        GT: Tensor,
    ) -> tuple[Tensor, Tensor, FrameworkSearchStatistics]:
        """Search a set of buckets for the k nearest neighbours of a single query.

        Args:
            query: Query vector of shape ``(1, d)``.
            buckets_to_visit: Ordered list of buckets to search.
            bucket_scores: Optional scores for the buckets, used with the router approach.
            router_scores: Scores assigned by the router.
            config: Search configuration.
            GT: Ground truth indices for this query, shape ``(k,)``.

        Returns:
            ``(distances, indices, statistics)`` — the top-k results and per-bucket search statistics.

        """
        start = time.time()

        # Prepare helper variables
        n_partial_results = len(buckets_to_visit)
        D_all, I_all = (
            empty((n_partial_results, 1, config.k), dtype=float32),
            empty((n_partial_results, 1, config.k), dtype=int32),
        )
        n_candidates = 0
        preparation_time_in_ms = (time.time() - start) * SEC_TO_MSEC

        # Exhaustive search of the buckets
        bucket_stats: list[PerBucketSearchStatistics] = []
        all_buckets_search_time = 0
        stepwise_bucket_search_time = preparation_time_in_ms
        acc_gt_candidates = 0

        for bucket_idx, bucket in enumerate(buckets_to_visit):
            s = time.time()
            # get knn results for single bucket
            D_all[bucket_idx, :, :], I_all[bucket_idx, :, :], n_bucket_candidates = bucket.search(
                query,
                config.k,
                self.config.distance_function,
            )
            n_candidates += n_bucket_candidates
            all_buckets_search_time += (time.time() - s) * SEC_TO_MSEC
            I_partial = I_all[bucket_idx, :, :]

            # artificial step to get time and recall for smaller candidate budgets;
            # we record the search time before this merge to exclude the
            # artificial overhead from performance evaluation
            merge_knn_results(
                D_all[: bucket_idx + 1, :, :],
                I_all[: bucket_idx + 1, :, :],
                keep_max=self.config.distance_function.keep_max_values,
            )
            stepwise_bucket_search_time += (time.time() - s) * SEC_TO_MSEC
            n_gt_neighbors = len(set((I_partial[0, :] + 1).tolist()).intersection(set(GT.tolist())))
            acc_gt_candidates += n_gt_neighbors
            bucket_recall = n_gt_neighbors / config.k if config.k > 0 else 0.0
            bucket_stats.append(
                PerBucketSearchStatistics(
                    n_candidates=n_bucket_candidates,
                    recall=bucket_recall,
                    search_time_in_ms=stepwise_bucket_search_time,
                    rank=bucket_idx + 1,
                    level_idx=bucket.level if hasattr(bucket, 'level') else -1,  # type: ignore
                    bucket_idx=bucket.idx if hasattr(bucket, 'idx') else -1,  # type: ignore
                    n_gt_neighbors=n_gt_neighbors,
                    bucket_score=(bucket_scores[bucket_idx] if bucket_scores is not None else None),
                ),
            )

        visited_buckets = len(bucket_stats)
        # Merge results from the visited buckets
        s = time.time()
        D, I = merge_knn_results(
            D_all[:visited_buckets, :, :],
            I_all[:visited_buckets, :, :],
            keep_max=self.config.distance_function.keep_max_values,
        )
        merge_time_in_ms = (time.time() - s) * SEC_TO_MSEC

        statistics = FrameworkSearchStatistics(
            total_n_candidates=n_candidates,
            preparation_time_in_ms=preparation_time_in_ms,
            search_time_in_ms=all_buckets_search_time,  # exhaustive search of buckets, NOT total search time
            merge_time_in_ms=merge_time_in_ms,
            # total time includes all artificial overhead and should not be used for performance evaluation
            total_search_time_in_ms=(time.time() - start) * SEC_TO_MSEC,
            total_visited_buckets=visited_buckets,
            per_bucket_stats=bucket_stats,
            router_scores=router_scores,
        )

        return D, I, statistics

    @override
    def get_n_objects(self) -> int:
        """Return the total number of objects in the index."""
        return self.buffer.get_n_objects() + sum(map(self.config.index_class.get_n_objects, self.levels))

    def get_buckets(self, till_layer: int) -> list[ObjectContainer]:
        """Return all buckets from the buffer through the first ``till_layer`` levels.

        Args:
            till_layer: Number of levels to include (exclusive upper bound).

        Returns:
            List of all buckets across the buffer and the included levels.

        """
        return [
            self.buffer,
            *list(chain.from_iterable(map(self.config.index_class.get_buckets, self.levels[:till_layer]))),
        ]

    @override
    def get_n_buckets(self) -> int:
        """Return the total number of buckets in the index without the buffer."""
        return sum(map(self.config.index_class.get_n_buckets, self.levels))

    @override
    def get_n_levels(self) -> int:
        """Return the total number of levels in the index."""
        return len(self.levels)

    @override
    def print_stats(self) -> None:
        bucket_size = self.config.bucket_shape[0]

        logger.info('Index stats:')
        logger.info(f' Buffer: {self.buffer.get_n_objects()} | {self.buffer.bucket_size}')

        for i, level in enumerate(self.levels):
            hard_capacity_limit = bucket_size * (self.config.arity ** (i + 1))
            status = 'OK' if not self.is_under_utilized(i) else 'UNDER-UTILIZED'

            logger.info(
                f' Level {i} ({status}): {level.get_n_objects()} | {hard_capacity_limit}',
            )

            for j, bucket in enumerate(level.get_buckets()):
                logger.info(f'  Bucket {j}: {bucket.get_n_objects()}')

        logger.info(f' Total: {self.get_n_objects()} objects')

    @override
    def collect_stats(self) -> dict[str, Any]:
        return {
            'summary': {
                'n_objects': self.get_n_objects(),
                'n_levels': len(self.levels),
                'n_buckets': self.get_n_buckets(),
                'n_empty_buckets': self._get_n_empty_buckets(),
                'total_allocated_memory_in_mb': int(self.measure_total_allocated_memory() / 1024**2),
                'total_allocated_memory_for_models_in_mb': int(self.measure_allocated_model_memory() / 1024**2),
                'total_allocated_memory_for_buckets_in_mb': int(self.measure_allocated_bucket_memory() / 1024**2),
                'total_allocated_memory_for_bucket_data_in_mb': int(
                    self.measure_allocated_bucket_data_memory() / 1024**2
                ),
                'total_allocated_memory_for_bucket_cache_in_mb': int(
                    self.measure_allocated_bucket_cache_memory() / 1024**2
                ),
                'total_allocated_memory_for_router_in_mb': int(self.measure_allocated_router_memory() / 1024**2),
                'total_allocated_memory_for_router_regressor_in_mb': int(
                    self.measure_allocated_router_regressor_memory() / 1024**2
                ),
                'total_allocated_memory_for_router_reservoir_in_mb': int(
                    self.measure_allocated_router_reservoir_memory() / 1024**2
                ),
            },
            'buffer': {
                'n_objects': self.buffer.get_n_objects(),
                'min_centroid_similarity': self.buffer.container_statistics.get('min_centroid_similarity', None),
                'max_centroid_similarity': self.buffer.container_statistics.get('max_centroid_similarity', None),
                'mean_centroid_similarity': self.buffer.container_statistics.get('mean_centroid_similarity', None),
                'min_pairwise_similarity': self.buffer.container_statistics.get('min_pairwise_similarity', None),
                'max_pairwise_similarity': self.buffer.container_statistics.get('max_pairwise_similarity', None),
                'mean_pairwise_similarity': self.buffer.container_statistics.get('mean_pairwise_similarity', None),
            },
            'levels': [
                {
                    'n_objects': level.get_n_objects(),
                    'n_buckets': len(level.get_buckets()),
                    'total_capacity': level.get_total_capacity(),
                    'is_degenerated': self.is_under_utilized(i),
                    'n_empty_buckets': level.get_n_empty_buckets(),
                    'percentage_of_empty_buckets': level.get_percentage_of_empty_buckets(),
                    'min_occupation': min(b.get_n_objects() for b in level.get_buckets()),
                    'avg_occupation': mean(b.get_n_objects() for b in level.get_buckets()),
                    'median_occupation': median(b.get_n_objects() for b in level.get_buckets()),
                    'max_occupation': max(b.get_n_objects() for b in level.get_buckets()),
                    'bucket_space_utilization': level.calculate_bucket_space_utilization(),
                    'min_centroid_similarity': level.statistics.get('min_centroid_similarity', None),
                    'max_centroid_similarity': level.statistics.get('max_centroid_similarity', None),
                    'mean_centroid_similarity': level.statistics.get('mean_centroid_similarity', None),
                    'min_pairwise_similarity': level.statistics.get('min_pairwise_similarity', None),
                    'max_pairwise_similarity': level.statistics.get('max_pairwise_similarity', None),
                    'mean_pairwise_similarity': level.statistics.get('mean_pairwise_similarity', None),
                }
                for i, level in enumerate(self.levels)
            ],
        }

    @override
    def measure_total_allocated_memory(self) -> int:
        """Return the total allocated memory of models and buckets in bytes."""
        return (
            self.measure_allocated_model_memory()
            + self.measure_allocated_bucket_memory()
            + self.measure_allocated_router_memory()
        )

    def measure_allocated_model_memory(self) -> int:
        """Return the total allocated memory of models in bytes."""
        return sum([index.measure_allocated_model_memory() for index in self.levels])

    def measure_allocated_bucket_memory(self) -> int:
        """Return the total allocated memory of the buckets in bytes."""
        return self.buffer.get_allocated_memory() + sum(
            [index.measure_allocated_bucket_memory() for index in self.levels],
        )

    def measure_allocated_bucket_data_memory(self) -> int:
        """Return the total allocated memory of the bucket data in bytes."""
        return sum([index.measure_allocated_bucket_data_memory() for index in self.levels])

    def measure_allocated_bucket_cache_memory(self) -> int:
        """Return the total allocated memory of the bucket caches in bytes."""
        return sum([index.measure_allocated_bucket_cache_memory() for index in self.levels])

    def measure_allocated_router_memory(self) -> int:
        """Return the total allocated memory of the router in bytes."""
        return self.router.get_allocated_memory() if self.router is not None else 0

    def measure_allocated_router_regressor_memory(self) -> int:
        """Return the total allocated memory of the router regressor in bytes."""
        return self.router.get_allocated_regressor_memory() if self.router is not None else 0

    def measure_allocated_router_reservoir_memory(self) -> int:
        """Return the total allocated memory of the router reservoir in bytes."""
        return self.router.get_allocated_reservoir_memory() if self.router is not None else 0

    def _get_n_buckets_from_valid_levels(self) -> int:
        """Return the total number of buckets on the levels that are not empty."""
        return sum(level.get_n_buckets() if not level.is_empty() else 0 for level in self.levels)

    def _get_n_empty_buckets(self) -> int:
        """Return the total number of empty buckets in the index without the buffer."""
        return sum(map(self.config.index_class.get_n_empty_buckets, self.levels))

    @override
    def get_distance_function(self) -> DistanceFunction:
        """Return the distance function configured for this index."""
        return self.config.distance_function
