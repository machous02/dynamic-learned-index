import time
from typing import override

import torch
from torch import Tensor

from dli.faiss_facade import DistanceFunction, merge_knn_results
from dli.router.router import Router
from dli.router.training_canceled import TrainingCanceledError


class LevelRouter(Router):
    """A router that is trained to predict a score for each level."""

    @override
    def create_features(self, queries: Tensor) -> dict[str, Tensor]:  # noqa: C901, PLR0915
        """Create features for multiple queries.

        Args:
            queries: Tensor of shape ``(n_queries, dim)``.

        Returns:
            Dictionary containing tensors of shape ``(n_queries, n_levels)``.
            (Note: except for bucket features, which are of shape ``(n_queries, n_buckets)``.)
            All indexing is 0-based, buffer level is 0.

        """
        include_buffer: bool = not self.index.config.always_search_buffer

        n_queries = queries.shape[0]
        device = queries.device
        n_levels = sum(1 for level in self.index.levels if not level.is_empty()) + include_buffer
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

        # Used for scoring the buckets, not used for training.
        bucket_probabilities = torch.empty(
            (n_queries, n_buckets),
            dtype=torch.float32,
            device=device,
        )
        bucket_level_index = torch.empty(
            (n_queries, n_buckets),
            dtype=torch.int32,
            device=device,
        )
        bucket_index = torch.empty(
            (n_queries, n_buckets),
            dtype=torch.int32,
            device=device,
        )

        # Query-dependent features.
        level_entropy = torch.empty(
            (n_queries, n_levels),
            dtype=torch.float32,
            device=device,
        )
        normalized_level_entropy = torch.empty(
            (n_queries, n_levels),
            dtype=torch.float32,
            device=device,
        )
        level_gini_impurity = torch.empty(
            (n_queries, n_levels),
            dtype=torch.float32,
            device=device,
        )
        normalized_level_gini_impurity = torch.empty(
            (n_queries, n_levels),
            dtype=torch.float32,
            device=device,
        )
        level_min_probability = torch.empty(
            (n_queries, n_levels),
            dtype=torch.float32,
            device=device,
        )
        level_max_probability = torch.empty(
            (n_queries, n_levels),
            dtype=torch.float32,
            device=device,
        )
        level_centroid_distance = torch.full(
            (n_queries, n_levels),
            fill_value,
            dtype=torch.float32,
            device=device,
        )
        level_min_centroid_distance = torch.full(
            (n_queries, n_levels),
            fill_value,
            dtype=torch.float32,
            device=device,
        )
        level_max_centroid_distance = torch.full(
            (n_queries, n_levels),
            fill_value,
            dtype=torch.float32,
            device=device,
        )

        # Query-independent features.
        level_index = torch.empty(
            n_levels,
            dtype=torch.float32,
            device=device,
        )
        level_size = torch.empty(
            n_levels,
            dtype=torch.float32,
            device=device,
        )
        level_occupancy = torch.empty(
            n_levels,
            dtype=torch.float32,
            device=device,
        )
        level_min_item_centroid_similarity = torch.empty(
            n_levels,
            dtype=torch.float32,
            device=device,
        )
        level_max_item_centroid_similarity = torch.empty(
            n_levels,
            dtype=torch.float32,
            device=device,
        )
        level_mean_item_centroid_similarity = torch.empty(
            n_levels,
            dtype=torch.float32,
            device=device,
        )
        # level_min_pairwise_similarity = torch.empty(
        #     n_levels,
        #     dtype=torch.float32,
        #     device=device,
        # )
        # level_max_pairwise_similarity = torch.empty(
        #     n_levels,
        #     dtype=torch.float32,
        #     device=device,
        # )
        # level_mean_pairwise_similarity = torch.empty(
        #     n_levels,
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
        bucket_offset = 0

        if include_buffer:
            # Buffer bucket.
            bucket_probabilities[:, 0] = 1.0
            bucket_level_index[:, 0] = -1
            bucket_index[:, 0] = -1
            level_entropy[:, 0] = 0.0
            normalized_level_entropy[:, 0] = 0.0
            level_gini_impurity[:, 0] = 0.0
            normalized_level_gini_impurity[:, 0] = 0.0
            level_min_probability[:, 0] = 1.0
            level_max_probability[:, 0] = 1.0
            level_index[0] = -1
            level_size[0] = 1
            level_occupancy[0] = self.index.buffer.get_n_objects()
            level_min_item_centroid_similarity[0] = self.index.buffer.container_statistics.get(
                'min_centroid_similarity', 0.0
            )
            level_max_item_centroid_similarity[0] = self.index.buffer.container_statistics.get(
                'max_centroid_similarity', 0.0
            )
            level_mean_item_centroid_similarity[0] = self.index.buffer.container_statistics.get(
                'mean_centroid_similarity', 0.0
            )
            # level_min_pairwise_similarity[0] = \
            # self.index.buffer.container_statistics.get('min_pairwise_similarity', 0.0)
            # level_max_pairwise_similarity[0] = \
            # self.index.buffer.container_statistics.get('max_pairwise_similarity', 0.0)
            # level_mean_pairwise_similarity[0] = \
            # self.index.buffer.container_statistics.get('mean_pairwise_similarity', 0.)

            if not self.index.buffer.is_empty():
                buffer_centroid = self.index.buffer.container_statistics['centroid'].unsqueeze(0)
                distance = compute_centroid_distance(queries, buffer_centroid).squeeze(1)
                level_centroid_distance[:, 0] = distance
                level_min_centroid_distance[:, 0] = distance
                level_max_centroid_distance[:, 0] = distance

            offset = 1
            bucket_offset = 1

        for level_idx, level in enumerate(self.index.levels):
            if self.training_stop_requested():
                raise TrainingCanceledError

            if level.is_empty():
                continue

            level_probs = level.predict_bucket_probabilities(queries)
            n_level_buckets = level_probs.shape[1]
            bucket_end = bucket_offset + level_probs.shape[1]

            bucket_probabilities[:, bucket_offset:bucket_end] = level_probs
            bucket_level_index[:, bucket_offset:bucket_end] = level_idx
            bucket_index[:, bucket_offset:bucket_end] = (
                torch.arange(
                    level_probs.shape[1],
                    dtype=torch.float32,
                    device=device,
                )
                .unsqueeze(0)
                .expand(n_queries, -1)
            )
            bucket_offset = bucket_end

            buckets = level.get_buckets()
            level_min_centroid_distance[:, bucket_offset:bucket_end] = 0.0
            level_max_centroid_distance[:, bucket_offset:bucket_end] = 0.0
            non_empty_indices = [i for i, bucket in enumerate(buckets) if not bucket.is_empty()]

            if non_empty_indices:
                bucket_centroids = torch.stack(
                    [buckets[i].container_statistics['centroid'] for i in non_empty_indices],
                    dim=0,
                )

                bucket_centroid_distances = compute_centroid_distance(queries, bucket_centroids)

                level_min_centroid_distance[:, offset] = bucket_centroid_distances.min(dim=1).values
                level_max_centroid_distance[:, offset] = bucket_centroid_distances.max(dim=1).values

                level_centroid = level.statistics['centroid']

                level_centroid_distances = compute_centroid_distance(queries, level_centroid.unsqueeze(0)).squeeze(1)
                level_centroid_distance[:, offset] = level_centroid_distances

            # Shannon entropy for this level, one value per query.
            level_entropy_value = -(level_probs * level_probs.clamp_min(1e-12).log()).sum(dim=1)
            normalized_level_entropy_value = level_entropy_value / torch.log(
                torch.tensor(n_level_buckets, dtype=torch.float32, device=device)
            )

            level_gini_impurity_value = 1.0 - (level_probs**2).sum(dim=1)
            normalized_level_gini_impurity_value = level_gini_impurity_value / (1.0 - 1.0 / n_level_buckets)

            level_entropy[:, offset] = level_entropy_value
            normalized_level_entropy[:, offset] = normalized_level_entropy_value

            level_gini_impurity[:, offset] = level_gini_impurity_value
            normalized_level_gini_impurity[:, offset] = normalized_level_gini_impurity_value

            level_min_probability[:, offset] = level_probs.min(dim=1).values
            level_max_probability[:, offset] = level_probs.max(dim=1).values

            # Query-independent metadata.
            level_index[offset] = level_idx
            level_size[offset] = level.get_n_buckets()
            level_occupancy[offset] = level.get_n_objects()
            level_min_item_centroid_similarity[offset] = level.statistics.get('min_centroid_similarity', 0.0)
            level_max_item_centroid_similarity[offset] = level.statistics.get('max_centroid_similarity', 0.0)
            level_mean_item_centroid_similarity[offset] = level.statistics.get('mean_centroid_similarity', 0.0)
            # level_min_pairwise_similarity[offset] = level.statistics.get('min_pairwise_similarity', 0.0)
            # level_max_pairwise_similarity[offset] = level.statistics.get('max_pairwise_similarity', 0.0)
            # level_mean_pairwise_similarity[offset] = level.statistics.get('mean_pairwise_similarity', 0.0)

            offset += 1

        if logit_scaling > 0:
            level_min_centroid_similarity = logit_scaling * level_min_centroid_distance
            level_max_centroid_similarity = logit_scaling * level_max_centroid_distance
        else:
            level_min_centroid_similarity = logit_scaling * level_max_centroid_distance
            level_max_centroid_similarity = logit_scaling * level_min_centroid_distance

        level_centroid_similarity = logit_scaling * level_centroid_distance

        softmax_level_max_centroid_similarity = torch.softmax(level_max_centroid_similarity, dim=1)
        softmax_level_min_centroid_similarity = torch.softmax(level_min_centroid_similarity, dim=1)
        softmax_level_centroid_similarity = torch.softmax(level_centroid_similarity, dim=1)

        softmax_level_min_item_centroid_similarity = torch.softmax(level_min_item_centroid_similarity, dim=0)
        softmax_level_max_item_centroid_similarity = torch.softmax(level_max_item_centroid_similarity, dim=0)
        softmax_level_mean_item_centroid_similarity = torch.softmax(level_mean_item_centroid_similarity, dim=0)
        # softmax_level_min_pairwise_similarity = torch.softmax(level_min_pairwise_similarity, dim=0)
        # softmax_level_max_pairwise_similarity = torch.softmax(level_max_pairwise_similarity, dim=0)
        # softmax_level_mean_pairwise_similarity = torch.softmax(level_mean_pairwise_similarity, dim=0)

        return {
            'bucket_probabilities': bucket_probabilities,
            'bucket_level_index': bucket_level_index + 1,  # Offset by 1 so buffer is index 0
            'bucket_index': bucket_index,
            'level_index': level_index.unsqueeze(0).expand(n_queries, -1) + 1,  # Offset by 1 so buffer is index 0
            'level_size': level_size.unsqueeze(0).expand(n_queries, -1),
            'level_occupancy': level_occupancy.unsqueeze(0).expand(n_queries, -1),
            'level_entropy': level_entropy,
            'normalized_level_entropy': normalized_level_entropy,
            'level_gini_impurity': level_gini_impurity,
            'normalized_level_gini_impurity': normalized_level_gini_impurity,
            'level_min_probability': level_min_probability,
            'level_max_probability': level_max_probability,
            'level_centroid_similarity': level_centroid_similarity,
            'level_min_centroid_similarity': level_min_centroid_similarity,
            'level_max_centroid_similarity': level_max_centroid_similarity,
            'softmax_level_centroid_similarity': softmax_level_centroid_similarity,
            'softmax_level_min_centroid_similarity': softmax_level_min_centroid_similarity,
            'softmax_level_max_centroid_similarity': softmax_level_max_centroid_similarity,
            'level_min_item_centroid_similarity': level_min_item_centroid_similarity.unsqueeze(0).expand(n_queries, -1),
            'level_max_item_centroid_similarity': level_max_item_centroid_similarity.unsqueeze(0).expand(n_queries, -1),
            'level_mean_item_centroid_similarity': level_mean_item_centroid_similarity.unsqueeze(0).expand(
                n_queries, -1
            ),
            # 'level_min_pairwise_similarity': level_min_pairwise_similarity.unsqueeze(0).expand(n_queries, -1),
            # 'level_max_pairwise_similarity': level_max_pairwise_similarity.unsqueeze(0).expand(n_queries, -1),
            # 'level_mean_pairwise_similarity': level_mean_pairwise_similarity.unsqueeze(0).expand(n_queries, -1),
            'softmax_level_min_item_centroid_similarity': softmax_level_min_item_centroid_similarity.unsqueeze(
                0
            ).expand(n_queries, -1),
            'softmax_level_max_item_centroid_similarity': softmax_level_max_item_centroid_similarity.unsqueeze(
                0
            ).expand(n_queries, -1),
            'softmax_level_mean_item_centroid_similarity': softmax_level_mean_item_centroid_similarity.unsqueeze(
                0
            ).expand(n_queries, -1),
            # 'softmax_level_min_pairwise_similarity': softmax_level_min_pairwise_similarity.unsqueeze(0).expand(
            #     n_queries, -1
            # ),
            # 'softmax_level_max_pairwise_similarity': softmax_level_max_pairwise_similarity.unsqueeze(0).expand(
            #     n_queries, -1
            # ),
            # 'softmax_level_mean_pairwise_similarity': softmax_level_mean_pairwise_similarity.unsqueeze(0).expand(
            #     n_queries, -1
            # ),
        }

    @override
    def create_scores(
        self,
        queries: Tensor,
        query_ids: Tensor | None = None,
        *,
        train_features: dict[str, Tensor] | None = None,
    ) -> tuple[float, float, float, float, float, float, float, Tensor]:
        """Create target scores for each level for multiple queries based on the current state of the index.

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
            - A tensor of shape ``(n_queries, n_levels)`` suitable for the model.

        """
        include_buffer: bool = not self.index.config.always_search_buffer

        n_queries = queries.shape[0]
        distance_function = self.config.distance_function
        n_candidates = self.config.n_candidates

        if self.regressor.trained and n_candidates is not None:
            (
                feature_creation_time,
                model_eval_time,
                bucket_ordering_time,
                _,
                bucket_selection_time,
                _,
                per_query_buckets,
            ) = self.index.select_buckets_level_router_driven(
                queries,
                n_candidates=n_candidates,
                features=train_features,
            )
            if not include_buffer:
                per_query_buckets = [buckets[1:] for buckets in per_query_buckets]  # Exclude buffer bucket
        else:
            per_query_buckets = None
            feature_creation_time, model_eval_time, bucket_ordering_time, bucket_selection_time = 0.0, 0.0, 0.0, 0.0

        s = time.time()

        D_all, I_all, level_indices, _, bucket_sizes = self.search_index(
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

        nonempty_levels = []
        i = 0

        if include_buffer:
            nonempty_levels.append(True)
            i = 1

        for level in self.index.levels:
            if not level.is_empty():
                nonempty_levels.append(True)
            else:
                nonempty_levels.append(False)
            i += 1

        n_levels = i
        nonempty_level_mask = torch.tensor(
            nonempty_levels,
            dtype=torch.bool,
            device=queries.device,
        )

        candidate_counts = torch.zeros(
            (n_queries, n_levels),
            dtype=bucket_sizes.dtype,
            device=queries.device,
        )

        # Mask out any padding entries in level_indices (if level_indices can contain -1)
        valid_entry_mask = level_indices >= 0
        offset_idx = (
            (level_indices + int(include_buffer)).clamp_min(0).to(torch.int64)
        )  # (n_queries, n_searched_buckets)

        # Process in chunks along n_queries to keep peak memory tiny
        chunk_size = 512
        for start in range(0, n_queries, chunk_size):
            end = min(start + chunk_size, n_queries)

            q_neighbors = neighbor_indices[start:end]  # (C, k_top)
            b_neighbors = I_all[start:end]  # (C, n_searched_buckets, k_bucket)

            valid_q_mask = q_neighbors >= 0  # (C, k_top)
            valid_b_mask = b_neighbors >= 0  # (C, n_searched_buckets, k_bucket)

            # Check for any match between bucket neighbors and global query neighbors
            # Shape: (C, n_searched_buckets, k_bucket, k_top)
            matches = (
                (b_neighbors.unsqueeze(-1) == q_neighbors.unsqueeze(1).unsqueeze(1))
                & valid_b_mask.unsqueeze(-1)
                & valid_q_mask.unsqueeze(1).unsqueeze(1)
            )

            # True if the bucket contains at least one valid global neighbor
            # Shape: (C, n_searched_buckets)
            has_any_match = matches.flatten(start_dim=2).any(dim=-1) & valid_entry_mask[start:end]

            # Zero out bucket_sizes where there is no match, then accumulate by level
            weighted_sizes = torch.where(
                has_any_match,
                bucket_sizes[start:end],
                0,
            )

            candidate_counts[start:end].scatter_add_(
                dim=1,
                index=offset_idx[start:end],
                src=weighted_sizes,
            )

        labels = candidate_counts[:, nonempty_level_mask].to(torch.float32)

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
            A boolean tensor of shape (n_non_empty_levels,).
            True indicates that the level has been modified during compaction, while
            False indicates that it has not been modified.

        """
        max_level = len(self.index.levels)

        mask = [False] * (max_level)

        for level, _ in modified_buckets:
            if 0 <= level - 1 < max_level:  # -1 because level 0 is the buffer
                mask[level - 1] = True

        # Filter out levels that are empty
        filtered_masks = [
            level_mask
            for level_obj, level_mask in zip(self.index.levels, mask, strict=True)
            if level_obj.get_n_objects() > 0
        ]
        filtered_masks = [True, *filtered_masks]  # Add a True mask for the buffer level

        return torch.tensor(filtered_masks, dtype=torch.bool)

    @property
    @override
    def not_used_features(self) -> list[str]:
        """Return a list of feature names that are not used by the router."""
        return [
            'bucket_probabilities',
            'bucket_level_index',
            'bucket_index',
        ]
