import time
from typing import override

import torch
from loguru import logger
from torch import Tensor

from dli.faiss_facade import DistanceFunction, merge_knn_results
from dli.router.router import Router
from dli.router.training_canceled import TrainingCanceledError


class BucketRouter(Router):
    """A router that is trained to predict a score for each bucket individually."""

    @override
    def create_features(self, queries: Tensor) -> dict[str, Tensor]:  # noqa: C901, PLR0915
        """Create features for multiple queries.

        Args:
            queries: Tensor of shape ``(n_queries, dim)``.

        Returns:
            Dictionary containing tensors of shape ``(n_queries, n_buckets)``.
            All indexing is 0-based, buffer level is 0.

        """
        include_buffer: bool = not self.index.config.always_search_buffer

        n_queries = queries.shape[0]
        device = queries.device
        n_buckets = (
            sum(level.get_n_buckets() if not level.is_empty() else 0 for level in self.index.levels) + include_buffer
        )

        match self.config.distance_function:
            case DistanceFunction.L2:
                # Distance to empty buckets set to a finite large value
                fill_value = 1e4
                # Convert distances to similarities by multiplying by -1.0, so that higher indicates closer.
                logit_scaling = -1.0
            case DistanceFunction.INNER_PRODUCT:
                # Inner product to empty buckets set to a finite small (negative) value
                fill_value = -1e4
                logit_scaling = 1.0
            case _:
                raise ValueError(f'Unsupported distance function: {self.config.distance_function}')

        # Query-dependent features.
        probability = torch.empty(
            (n_queries, n_buckets),
            dtype=torch.float32,
            device=device,
        )
        level_entropy = torch.empty(
            (n_queries, n_buckets),
            dtype=torch.float32,
            device=device,
        )
        normalized_level_entropy = torch.empty(
            (n_queries, n_buckets),
            dtype=torch.float32,
            device=device,
        )
        level_gini_impurity = torch.empty(
            (n_queries, n_buckets),
            dtype=torch.float32,
            device=device,
        )
        normalized_level_gini_impurity = torch.empty(
            (n_queries, n_buckets),
            dtype=torch.float32,
            device=device,
        )
        level_min_probability = torch.empty(
            (n_queries, n_buckets),
            dtype=torch.float32,
            device=device,
        )
        level_max_probability = torch.empty(
            (n_queries, n_buckets),
            dtype=torch.float32,
            device=device,
        )
        bucket_centroid_distance = torch.full(
            (n_queries, n_buckets),
            fill_value,
            dtype=torch.float32,
            device=device,
        )

        # Query-independent features.
        level_index = torch.empty(
            n_buckets,
            dtype=torch.float32,
            device=device,
        )
        level_size = torch.empty(
            n_buckets,
            dtype=torch.float32,
            device=device,
        )
        level_occupancy = torch.empty(
            n_buckets,
            dtype=torch.float32,
            device=device,
        )
        bucket_index = torch.empty(
            n_buckets,
            dtype=torch.float32,
            device=device,
        )
        bucket_occupancy = torch.empty(
            n_buckets,
            dtype=torch.float32,
            device=device,
        )
        bucket_min_item_centroid_similarity = torch.empty(
            n_buckets,
            dtype=torch.float32,
            device=device,
        )
        bucket_max_item_centroid_similarity = torch.empty(
            n_buckets,
            dtype=torch.float32,
            device=device,
        )
        bucket_mean_item_centroid_similarity = torch.empty(
            n_buckets,
            dtype=torch.float32,
            device=device,
        )
        # bucket_min_pairwise_similarity = torch.empty(
        #     n_buckets,
        #     dtype=torch.float32,
        #     device=device,
        # )
        # bucket_max_pairwise_similarity = torch.empty(
        #     n_buckets,
        #     dtype=torch.float32,
        #     device=device,
        # )
        # bucket_mean_pairwise_similarity = torch.empty(
        #     n_buckets,
        #     dtype=torch.float32,
        #     device=device,
        # )

        def compute_centroid_distance(queries: Tensor, centroid: Tensor) -> Tensor:
            match self.config.distance_function:
                case DistanceFunction.L2:
                    return torch.cdist(queries, centroid, p=2.0)
                case DistanceFunction.INNER_PRODUCT:
                    return torch.mm(queries, centroid.T)
                case _:
                    raise ValueError(f'Unsupported distance function: {self.config.distance_function}')

        offset = 0

        if include_buffer:
            # Buffer bucket.
            probability[:, 0] = 1.0
            level_entropy[:, 0] = 0.0
            normalized_level_entropy[:, 0] = 0.0
            level_gini_impurity[:, 0] = 0.0
            normalized_level_gini_impurity[:, 0] = 0.0
            level_min_probability[:, 0] = 1.0
            level_max_probability[:, 0] = 1.0
            level_index[0] = -1.0
            level_size[0] = 1
            level_occupancy[0] = self.index.buffer.get_n_objects()
            bucket_index[0] = 0
            bucket_occupancy[0] = self.index.buffer.get_n_objects()
            bucket_min_item_centroid_similarity[0] = self.index.buffer.container_statistics.get(
                'min_centroid_similarity', 0.0
            )
            bucket_max_item_centroid_similarity[0] = self.index.buffer.container_statistics.get(
                'max_centroid_similarity', 0.0
            )
            bucket_mean_item_centroid_similarity[0] = self.index.buffer.container_statistics.get(
                'mean_centroid_similarity', 0.0
            )
            # bucket_min_pairwise_similarity[0] = \
            # self.index.buffer.container_statistics.get('min_pairwise_similarity', 0.0)
            # bucket_max_pairwise_similarity[0] = \
            # self.index.buffer.container_statistics.get('max_pairwise_similarity', 0.0)
            # bucket_mean_pairwise_similarity[0] = \
            # self.index.buffer.container_statistics.get('mean_pairwise_similarity', 0)

            if not self.index.buffer.is_empty():
                buffer_centroid = self.index.buffer.container_statistics['centroid'].unsqueeze(0)
                bucket_centroid_distance[:, 0] = compute_centroid_distance(queries, buffer_centroid).squeeze(1)

            offset = 1

        for level_idx, level in enumerate(self.index.levels):
            if self.training_stop_requested():
                raise TrainingCanceledError

            if level.is_empty():
                continue

            level_probs = level.predict_bucket_probabilities(queries)
            n_level_buckets = level_probs.shape[1]
            end = offset + n_level_buckets

            buckets = level.get_buckets()

            non_empty_indices = [i for i, bucket in enumerate(buckets) if not bucket.is_empty()]

            if non_empty_indices:
                bucket_centroids = torch.stack(
                    [buckets[i].container_statistics['centroid'] for i in non_empty_indices],
                    dim=0,
                )

                distances = compute_centroid_distance(queries, bucket_centroids)

                bucket_centroid_distance[:, offset:end][:, non_empty_indices] = distances

            # Probability.
            probability[:, offset:end] = level_probs

            # Shannon entropy for this level, one value per query.
            level_entropy_value = -(level_probs * level_probs.clamp_min(1e-12).log()).sum(dim=1)
            normalized_level_entropy_value = level_entropy_value / torch.log(
                torch.tensor(n_level_buckets, dtype=torch.float32, device=device)
            )

            level_gini_impurity_value = 1.0 - (level_probs**2).sum(dim=1)
            normalized_level_gini_impurity_value = level_gini_impurity_value / (1.0 - 1.0 / n_level_buckets)

            # Broadcast the level entropy across all buckets in this level.
            level_entropy[:, offset:end] = level_entropy_value.unsqueeze(1)
            normalized_level_entropy[:, offset:end] = normalized_level_entropy_value.unsqueeze(1)

            level_gini_impurity[:, offset:end] = level_gini_impurity_value.unsqueeze(1)
            normalized_level_gini_impurity[:, offset:end] = normalized_level_gini_impurity_value.unsqueeze(1)

            level_min_probability[:, offset:end] = level_probs.min(dim=1).values.unsqueeze(1)
            level_max_probability[:, offset:end] = level_probs.max(dim=1).values.unsqueeze(1)

            # Query-independent metadata.
            level_index[offset:end] = level_idx
            level_size[offset:end] = n_level_buckets
            level_occupancy[offset:end] = level.get_n_objects()
            bucket_index[offset:end] = torch.arange(
                n_level_buckets,
                dtype=torch.float32,
                device=device,
            )
            bucket_occupancy[offset:end] = torch.as_tensor(
                [bucket.get_n_objects() for bucket in level.get_buckets()],
                dtype=torch.float32,
                device=device,
            )
            bucket_min_item_centroid_similarity[offset:end] = torch.as_tensor(
                [bucket.container_statistics.get('min_centroid_similarity', 0.0) for bucket in level.get_buckets()],
                dtype=torch.float32,
                device=device,
            )
            bucket_max_item_centroid_similarity[offset:end] = torch.as_tensor(
                [bucket.container_statistics.get('max_centroid_similarity', 0.0) for bucket in level.get_buckets()],
                dtype=torch.float32,
                device=device,
            )
            bucket_mean_item_centroid_similarity[offset:end] = torch.as_tensor(
                [bucket.container_statistics.get('mean_centroid_similarity', 0.0) for bucket in level.get_buckets()],
                dtype=torch.float32,
                device=device,
            )
            # bucket_min_pairwise_similarity[offset:end] = torch.as_tensor(
            #     [bucket.container_statistics.get('min_pairwise_similarity', 0.0) for bucket in level.get_buckets()],
            #     dtype=torch.float32,
            #     device=device,
            # )
            # bucket_max_pairwise_similarity[offset:end] = torch.as_tensor(
            #     [bucket.container_statistics.get('max_pairwise_similarity', 0.0) for bucket in level.get_buckets()],
            #     dtype=torch.float32,
            #     device=device,
            # )
            # bucket_mean_pairwise_similarity[offset:end] = torch.as_tensor(
            #     [bucket.container_statistics.get('mean_pairwise_similarity', 0.0) for bucket in level.get_buckets()],
            #     dtype=torch.float32,
            #     device=device,
            # )

            offset = end

        centroid_similarity = logit_scaling * bucket_centroid_distance
        softmax_bucket_centroid_similarity = torch.softmax(centroid_similarity, dim=1)
        log_softmax_bucket_centroid_similarity = torch.log_softmax(centroid_similarity, dim=1).clamp_min(-10)

        softmax_bucket_min_item_centroid_similarity = torch.softmax(bucket_min_item_centroid_similarity, dim=0)
        softmax_bucket_max_item_centroid_similarity = torch.softmax(bucket_max_item_centroid_similarity, dim=0)
        softmax_bucket_mean_item_centroid_similarity = torch.softmax(bucket_mean_item_centroid_similarity, dim=0)
        # softmax_bucket_min_pairwise_similarity = torch.softmax(bucket_min_pairwise_similarity, dim=0)
        # softmax_bucket_max_pairwise_similarity = torch.softmax(bucket_max_pairwise_similarity, dim=0)
        # softmax_bucket_mean_pairwise_similarity = torch.softmax(bucket_mean_pairwise_similarity, dim=0)

        return {
            'probability': probability,
            'log_probability': torch.log(probability.clamp(min=1e-12)),
            'level_index': level_index.unsqueeze(0).expand(n_queries, -1) + 1,  # Offset by 1 so buffer is index 0
            'level_size': level_size.unsqueeze(0).expand(n_queries, -1),
            'level_occupancy': level_occupancy.unsqueeze(0).expand(n_queries, -1),
            'bucket_index': bucket_index.unsqueeze(0).expand(n_queries, -1),
            'level_entropy': level_entropy,
            'normalized_level_entropy': normalized_level_entropy,
            'level_gini_impurity': level_gini_impurity,
            'normalized_level_gini_impurity': normalized_level_gini_impurity,
            'level_min_probability': level_min_probability,
            'level_max_probability': level_max_probability,
            'bucket_occupancy': bucket_occupancy.unsqueeze(0).expand(n_queries, -1),
            'bucket_centroid_similarity': centroid_similarity,
            'softmax_bucket_centroid_similarity': softmax_bucket_centroid_similarity,
            'log_softmax_bucket_centroid_similarity': log_softmax_bucket_centroid_similarity,
            'bucket_min_item_centroid_similarity': bucket_min_item_centroid_similarity.unsqueeze(0).expand(
                n_queries, -1
            ),
            'bucket_max_item_centroid_similarity': bucket_max_item_centroid_similarity.unsqueeze(0).expand(
                n_queries, -1
            ),
            'bucket_mean_item_centroid_similarity': bucket_mean_item_centroid_similarity.unsqueeze(0).expand(
                n_queries, -1
            ),
            'softmax_bucket_min_item_centroid_similarity': softmax_bucket_min_item_centroid_similarity.unsqueeze(
                0
            ).expand(n_queries, -1),
            'softmax_bucket_max_item_centroid_similarity': softmax_bucket_max_item_centroid_similarity.unsqueeze(
                0
            ).expand(n_queries, -1),
            'softmax_bucket_mean_item_centroid_similarity': softmax_bucket_mean_item_centroid_similarity.unsqueeze(
                0
            ).expand(n_queries, -1),
            # 'bucket_min_pairwise_similarity': bucket_min_pairwise_similarity.unsqueeze(0).expand(n_queries, -1),
            # 'bucket_max_pairwise_similarity': bucket_max_pairwise_similarity.unsqueeze(0).expand(n_queries, -1),
            # 'bucket_mean_pairwise_similarity': bucket_mean_pairwise_similarity.unsqueeze(0).expand(n_queries, -1),
            # 'softmax_bucket_min_pairwise_similarity': softmax_bucket_min_pairwise_similarity.unsqueeze(0).expand(
            #     n_queries, -1
            # ),
            # 'softmax_bucket_max_pairwise_similarity': softmax_bucket_max_pairwise_similarity.unsqueeze(0).expand(
            #     n_queries, -1
            # ),
            # 'softmax_bucket_mean_pairwise_similarity': softmax_bucket_mean_pairwise_similarity.unsqueeze(0).expand(
            #     n_queries, -1
            # ),
        }

    @override
    def create_scores(  # noqa: PLR0915
        self,
        queries: Tensor,
        query_ids: Tensor | None = None,
        *,
        train_features: dict[str, Tensor] | None = None,
    ) -> tuple[float, float, float, float, float, float, float, Tensor]:
        """Create target scores for each bucket for multiple queries based on the current state of the index.

        Args:
            queries: Tensor of shape ``(n_queries, dim)``.
            query_ids: Tensor of shape ``(n_queries,)`` containing the IDs of the queries.
                If specified, the scores creation will use caching.
            train_features: When provided, features won't have to be recalculated.

        Returns:
            A tuple containing:
            - ``feature_creation_time``
            - ``model_eval_time``
            - ``bucket_ordering_time``
            - ``bucket_selection_time``
            - ``bucket_search_time``
            - ``bucket_merge_time``
            - ``label_generation_time``
            - A tensor of shape ``(n_queries, n_buckets)`` suitable for the model.


        """
        include_buffer: bool = not self.index.config.always_search_buffer

        n_queries = queries.shape[0]
        distance_function = self.config.distance_function
        n_candidates = self.config.n_candidates

        if self.regressor.trained and n_candidates is not None:
            logger.debug(
                f'Selecting top buckets with {n_candidates} candidates'
                f'for {n_queries} queries using the trained regressor.'
            )
            (
                feature_creation_time,
                model_eval_time,
                bucket_ordering_time,
                _,
                bucket_selection_time,
                _,
                per_query_buckets,
            ) = self.index.select_buckets_bucket_router_driven(
                queries,
                n_candidates=n_candidates,
                k=self.config.k,
                features=train_features,
            )
            if not include_buffer:
                per_query_buckets = [buckets[1:] for buckets in per_query_buckets]  # Exclude buffer bucket
        else:
            logger.debug(f'Selecting all buckets for {n_queries} queries.')
            per_query_buckets = None
            feature_creation_time, model_eval_time, bucket_ordering_time, bucket_selection_time = 0.0, 0.0, 0.0, 0.0

        s = time.time()

        D_all, I_all, level_indices, bucket_indices, _ = self.search_index(
            queries,
            query_ids=query_ids,
            buckets=per_query_buckets,
        )

        bucket_search_time = time.time() - s

        _, neighbor_indices = merge_knn_results(
            D_all.permute(1, 0, 2),
            I_all.permute(1, 0, 2),
            keep_max=distance_function.keep_max_values,
        )

        bucket_merge_time = time.time() - s - bucket_search_time

        nonempty_buckets = []
        level_offsets = []
        bucket_sizes = []
        i = 0

        if include_buffer:
            nonempty_buckets.append(True)  # Buffer bucket is always non-empty
            level_offsets.append(0)  # Buffer bucket is at index 0
            bucket_sizes.append(self.index.buffer.get_n_objects())
            i = 1

        for level in self.index.levels:
            if level.is_empty():
                nonempty_buckets.extend([False] * level.get_n_buckets())
                level_offsets.append(i)
                bucket_sizes.extend([0] * level.get_n_buckets())
                i += level.get_n_buckets()
            else:
                nonempty_buckets.extend([True] * level.get_n_buckets())
                level_offsets.append(i)
                for bucket in level.get_buckets():
                    bucket_sizes.append(bucket.get_n_objects())
                    i += 1

        n_buckets = i

        nonempty_bucket_mask = torch.tensor(
            nonempty_buckets,
            dtype=torch.bool,
            device=queries.device,
        )

        level_offsets = torch.tensor(
            level_offsets,
            dtype=torch.int64,
            device=queries.device,
        )

        bucket_sizes = torch.tensor(
            bucket_sizes,
            dtype=torch.float32,
            device=queries.device,
        )

        scores = torch.zeros(
            (n_queries, n_buckets),
            dtype=torch.float32,
            device=queries.device,
        )

        # Compute global 1D bucket index for every (query, searched_bucket) pair
        # Note: if padding buckets exist in level_indices/bucket_indices with negative values,
        # clamp them to 0 and zero out their counts below.
        valid_entry_mask = (level_indices >= 0) & (bucket_indices >= 0)
        safe_level_indices = level_indices.clamp_min(0)
        safe_bucket_indices = bucket_indices.clamp_min(0)

        offset_idx = safe_level_indices + int(include_buffer)
        global_bucket_idx = level_offsets[offset_idx] + safe_bucket_indices  # (n_queries, n_searched_buckets)

        # Process queries in chunks to avoid OOM from the (chunk, n_buckets, k, k) broadcast tensor
        chunk_size = 512
        for start in range(0, n_queries, chunk_size):
            end = min(start + chunk_size, n_queries)

            q_neighbors = neighbor_indices[start:end]  # (C, k_top)
            b_neighbors = I_all[start:end]  # (C, n_searched_buckets, k_bucket)

            # Mask out invalid/padding IDs (-1)
            valid_q_mask = q_neighbors >= 0  # (C, k_top)
            valid_b_mask = b_neighbors >= 0  # (C, n_searched_buckets, k_bucket)

            # Broadcast comparison: (C, n_searched_buckets, k_bucket, 1) == (C, 1, 1, k_top)
            matches = (
                (b_neighbors.unsqueeze(-1) == q_neighbors.unsqueeze(1).unsqueeze(1))
                & valid_b_mask.unsqueeze(-1)
                & valid_q_mask.unsqueeze(1).unsqueeze(1)
            )

            # Count how many top-k neighbors were found in each bucket
            # Uses .any(dim=-2) along k_bucket to match torch.isin(valid_neighbors, valid_bucket_neighbors).sum()
            hit_counts = matches.any(dim=-2).sum(dim=-1).to(torch.float32)  # (C, n_searched_buckets)
            hit_counts = hit_counts * valid_entry_mask[start:end]

            # Accumulate counts into the 2D scores tensor
            # Note: If the same bucket can appear twice in a row of global_bucket_idx,
            # use index_put_ with accumulate=True or scatter_add_ (depending on desired overwrite vs sum behavior)
            scores[start:end].scatter_add_(
                dim=1,
                index=global_bucket_idx[start:end],
                src=hit_counts,
            )

        # if self.regressor.loss_is_pointwise:
        #     labels = scores[:, nonempty_bucket_mask]
        # else:
        #     labels = (scores / bucket_sizes.clamp_min(1.0))[:, nonempty_bucket_mask]

        labels = (scores / bucket_sizes.clamp_min(1.0))[:, nonempty_bucket_mask]

        label_generation_time = time.time() - s - bucket_search_time - bucket_merge_time

        return (
            feature_creation_time,
            model_eval_time,
            bucket_ordering_time,
            bucket_selection_time,
            bucket_search_time,
            bucket_merge_time,
            label_generation_time,
            labels,
        )

    @override
    def _create_modified_items_mask(self, modified_buckets: set[tuple[int, int]]) -> Tensor:
        """Create a mask of the modified buckets.

        Args:
            modified_buckets: A set of tuples where each tuple contains (level_index, bucket_index) of modified buckets.

        Returns:
            A boolean tensor of shape (n_buckets_on_non_empty_levels,).
            True indicates that the bucket has been modified during compaction, while
            False indicates that it has not been modified.

        """
        max_level = len(self.index.levels)

        mask = [[False] * pow(self.index.config.arity, level + 1) for level in range(max_level)]

        for level, bucket in modified_buckets:
            if 0 <= level - 1 < max_level and 0 <= bucket < pow(self.index.config.arity, level):
                mask[level - 1][bucket] = True

        # Filter out levels that are empty
        filtered_masks = [
            level_mask
            for level_obj, level_mask in zip(self.index.levels, mask, strict=True)
            if level_obj.get_n_objects() > 0
        ]
        filtered_masks = [[True], *filtered_masks]  # Add a True mask for the buffer level

        return torch.tensor([bucket for level in filtered_masks for bucket in level], dtype=torch.bool)

    @property
    @override
    def not_used_features(self) -> list[str]:
        """Return a list of feature names that are not used by the router."""
        return []

    @override
    def score(
        self,
        queries: Tensor,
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

        prediction = self.regressor.predict_per_query(features)
        nonempty_bucket_mask = features['bucket_occupancy'] > 0

        fill_value = 0.0 if self.regressor.loss_is_pointwise else float('-inf')

        return torch.where(nonempty_bucket_mask, prediction, fill_value)

        # if not self.regressor.loss_is_pointwise:
        #     # If the loss is pairwise or listwise, we learn to predict the ordering.
        #     return prediction

        # # If the loss is pointwise, we learn to predict the number of NNs.
        # bucket_occupancy = features['bucket_occupancy']
        # non_empty_mask = (bucket_occupancy > 0).to(prediction.dtype)

        # # Make sure to not over-estimate the NNs in a bucket by capping the prediction to the bucket occupancy
        # capped_prediction = torch.minimum(prediction, bucket_occupancy).clamp_max(self.config.k)

        # # Calculate the score as the capped prediction divided by the bucket occupancy, handling empty buckets.
        # # The non_empty_mask ensures that empty buckets receive a score of 0.
        # # The +1.0 in the denominator prevents division by zero for empty buckets,
        # # and also smooths the score for buckets with very low occupancy.
        # return (capped_prediction / (bucket_occupancy + 1.0)) * non_empty_mask
        # # return (prediction / bucket_occupancy.clamp_min(1.0))
        # # return (prediction * self.config.k) / bucket_occupancy.clamp_min(1.0)
