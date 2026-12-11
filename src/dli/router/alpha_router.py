import time
from typing import override

import torch
from torch import Tensor

from dli.faiss_facade import DistanceFunction, merge_knn_results
from dli.router.router import Router
from dli.router.training_canceled import TrainingCanceledError


class AlphaRouter(Router):
    """A router that is trained to predict alpha values for each query."""

    @override
    def create_features(self, queries: Tensor) -> dict[str, Tensor]:  # noqa: C901, PLR0915
        """Create query-level features aggregated from bucket statistics.

        Args:
            queries: Tensor of shape ``(n_queries, dim)``.

        Returns:
            Dictionary containing tensors of shape ``(n_queries, 1)``.
                Except for 'probability' and 'centroid_similarity', which are of shape ``(n_queries, n_buckets)``.

        """
        include_buffer: bool = not self.index.config.always_search_buffer

        n_queries = queries.shape[0]
        device = queries.device
        n_buckets = (
            sum(level.get_n_buckets() if not level.is_empty() else 0 for level in self.index.levels) + include_buffer
        )

        match self.config.distance_function:
            case DistanceFunction.L2:
                fill_value = 1e4
                logit_scaling = -1.0
            case DistanceFunction.INNER_PRODUCT:
                fill_value = -1e4
                logit_scaling = 1.0
            case _:
                raise ValueError(f'Unsupported distance function: {self.config.distance_function}')

        # Temporary bucket-level matrices
        probability = torch.empty((n_queries, n_buckets), dtype=torch.float32, device=device)
        bucket_centroid_distance = torch.full((n_queries, n_buckets), fill_value, dtype=torch.float32, device=device)
        level_index = torch.full((n_queries, n_buckets), -1, dtype=torch.int32, device=device)
        bucket_index = torch.full((n_queries, n_buckets), -1, dtype=torch.int32, device=device)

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
            # Buffer bucket initialization
            probability[:, 0] = 1.0
            level_index[:, 0] = 0
            bucket_index[:, 0] = 0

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

            probability[:, offset:end] = level_probs
            level_index[:, offset:end] = level_idx + 1
            bucket_index[:, offset:end] = (
                torch.arange(n_level_buckets, device=device).unsqueeze(0).expand(n_queries, -1)
            )
            offset = end

        centroid_similarity = logit_scaling * bucket_centroid_distance

        # Compute query-level entropy from probabilities
        entropy_val = -(probability * probability.clamp_min(1e-12).log()).sum(dim=1, keepdim=True)
        max_prob_val = probability.max(dim=1, keepdim=True).values
        mean_prob_val = probability.mean(dim=1, keepdim=True)
        std_prob_val = probability.std(dim=1, keepdim=True)

        max_sim_val = centroid_similarity.max(dim=1, keepdim=True).values
        mean_sim_val = centroid_similarity.mean(dim=1, keepdim=True)
        std_sim_val = centroid_similarity.std(dim=1, keepdim=True)

        return {
            'bucket_probabilities': probability,
            'bucket_centroid_similarities': centroid_similarity,
            'level_index': level_index,
            'bucket_index': bucket_index,
            'entropy': entropy_val,
            'max_probability': max_prob_val,
            'mean_probability': mean_prob_val,
            'std_probability': std_prob_val,
            'max_centroid_similarity': max_sim_val,
            'mean_centroid_similarity': mean_sim_val,
            'std_centroid_similarity': std_sim_val,
        }

    @override
    def create_scores(  # noqa: C901, PLR0912, PLR0915
        self,
        queries: Tensor,
        query_ids: Tensor | None = None,
        *,
        train_features: dict[str, Tensor] | None = None,
    ) -> tuple[float, float, float, float, float, float, Tensor]:
        """Create target alpha scores for each query by finding the optimal scalar alpha.

        Args:
            queries: Tensor of shape ``(n_queries, dim)``.
            query_ids: Tensor of shape ``(n_queries,)`` containing the IDs of the queries.
            train_features: Optional dictionary of feature tensors of shape ``(n_queries, n_items)``.
                Used by some routers which would otherwise have to recompute features for scoring.
                If not provided, the router will compute the features on the fly.

        Returns:
            A tuple containing:
            - ``feature_creation_time``
            - ``model_eval_time``
            - ``bucket_ordering_time``
            - ``bucket_search_time``
            - ``bucket_merge_time``
            - ``label_generation_time``
            - A tensor of shape ``(n_queries, 1)`` suitable for the model.

        """
        include_buffer: bool = not self.index.config.always_search_buffer

        n_queries = queries.shape[0]
        device = queries.device
        distance_function = self.config.distance_function
        n_candidates = self.config.n_candidates

        if train_features is None:
            train_features = self.create_features(queries)

        probabilities = train_features['bucket_probabilities']
        centroid_similarities = train_features['bucket_centroid_similarities']

        if self.regressor.trained and n_candidates is not None:
            feature_creation_time, model_eval_time, bucket_ordering_time, _, _, per_query_buckets = (
                self.index.select_buckets_auto_model_similarity_driven(
                    queries,
                    n_candidates=n_candidates,
                    features=train_features,
                )
            )
            if not include_buffer:
                per_query_buckets = [buckets[1:] for buckets in per_query_buckets]  # Exclude buffer bucket
        else:
            per_query_buckets = None
            feature_creation_time, model_eval_time, bucket_ordering_time = 0.0, 0.0, 0.0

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

        bucket_neighbor_counts = torch.zeros(
            (n_queries, n_buckets),
            dtype=torch.float32,
            device=device,
        )

        for q in range(n_queries):
            query_neighbors = neighbor_indices[q]
            valid_neighbors = query_neighbors[query_neighbors >= 0]
            if valid_neighbors.numel() == 0:
                continue

            for bucket_idx in range(I_all.shape[1]):
                bucket_neighbors = I_all[q, bucket_idx]
                valid_bucket_neighbors = bucket_neighbors[bucket_neighbors >= 0]

                if valid_bucket_neighbors.numel() == 0:
                    continue

                lvl = level_indices[q, bucket_idx] + 1
                b_idx = bucket_indices[q, bucket_idx]
                global_bucket_idx_1d = level_offsets[lvl] + b_idx

                bucket_neighbor_counts[q, global_bucket_idx_1d] = torch.isin(
                    valid_neighbors,
                    valid_bucket_neighbors,
                ).sum()

        bucket_neighbor_density = (bucket_neighbor_counts / bucket_sizes.clamp_min(1.0))[:, nonempty_bucket_mask]
        filtered_bucket_sizes = bucket_sizes[nonempty_bucket_mask]

        # # 2. Extract bucket-level probabilities and centroid similarities for combination testing
        # if bucket_probabilities is not None and bucket_centroid_similarities is not None:
        #     probabilities = bucket_probabilities
        #     centroid_similarities = bucket_centroid_similarities
        # else:
        #     probabilities, centroid_similarities = self._get_bucket_probs_and_distances(queries)
        #     probabilities = probabilities[:, nonempty_bucket_mask]
        #     centroid_similarities = centroid_similarities[:, nonempty_bucket_mask]

        probability_log = torch.log(probabilities)
        centroid_similarity_log_softmax = torch.log_softmax(centroid_similarities, dim=1)

        # 3. Find optimal alpha per query via grid search (alpha in [0.0, 1.0])
        # alpha_grid = torch.cat(
        #     [
        #         torch.tensor([0.0], device=device),
        #         torch.logspace(-3.0, -0.3, steps=8, device=device),
        #         torch.tensor([1.0], device=device),
        #     ]
        # )
        alpha_grid = torch.tensor([0.0, 0.0001, 0.001, 0.01, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9, 1.0], device=device)
        # if 'classifier' in self.regressor.__class__.__name__.lower():
        #     alpha_grid = torch.tensor([0.0, 1.0], device=device)
        optimal_alphas = torch.zeros((n_queries, 1), dtype=torch.float32, device=device)

        def wasted_effort(pred_scores: Tensor, gt: Tensor, sizes: Tensor, at_recall: float = 0.80) -> Tensor:
            total_gt = (sizes * gt).sum()
            if total_gt <= 0:
                return torch.tensor(0.0, device=gt.device)

            target = at_recall * total_gt

            def compute_interpolated_effort(ordering: Tensor) -> float:
                cum_gt = torch.cumsum(gt[ordering] * sizes[ordering], dim=0)
                cum_candidates = torch.cumsum(sizes[ordering], dim=0)

                reaches = torch.where(cum_gt >= target)[0]
                if reaches.numel() == 0:
                    return float('inf')

                idx = reaches[0].item()

                if idx == 0:
                    g0 = cum_gt[0].item()
                    if g0 <= 0:
                        return float('inf')
                    # Linear scale from 0 to first bucket
                    fraction = target / g0
                    return float(fraction * cum_candidates[0].item())

                g_prev = cum_gt[idx - 1].item()
                g_curr = cum_gt[idx].item()
                c_prev = cum_candidates[idx - 1].item()
                c_curr = cum_candidates[idx].item()

                if g_curr == g_prev:
                    return c_curr

                # Linear interpolation between the previous step and current bucket step
                fraction = (target - g_prev) / (g_curr - g_prev)
                return float(c_prev + fraction * (c_curr - c_prev))

            eval_ordering = torch.argsort(pred_scores, descending=True)
            eval_effort = compute_interpolated_effort(eval_ordering)

            ideal_ordering = torch.argsort(gt, descending=True)
            ideal_effort = compute_interpolated_effort(ideal_ordering)

            if eval_effort == float('inf') or ideal_effort <= 0:
                return torch.tensor(float('inf'), device=gt.device)

            return torch.tensor((eval_effort / ideal_effort) - 1.0, device=gt.device)

        for q in range(n_queries):
            best_alpha = alpha_grid.median().item()  # Start with the median alpha value
            best_loss = float('inf')

            gt = bucket_neighbor_density[q]
            if gt.sum() == 0:
                optimal_alphas[q, 0] = best_alpha
                continue

            log_prob = probability_log[q]
            log_soft_sim = centroid_similarity_log_softmax[q]

            for alpha in alpha_grid:
                pred_scores = alpha * log_prob + (1.0 - alpha) * log_soft_sim

                loss = wasted_effort(pred_scores, gt, filtered_bucket_sizes)

                if loss < best_loss:
                    best_loss = loss
                    best_alpha = alpha

            optimal_alphas[q, 0] = best_alpha

        label_generation_time = time.time() - s - bucket_search_time - bucket_merge_time

        return (
            feature_creation_time,
            model_eval_time,
            bucket_ordering_time,
            bucket_search_time,
            bucket_merge_time,
            label_generation_time,
            optimal_alphas,
        )

    # @override
    # def create_scores(
    #     self,
    #     queries: Tensor,
    #     query_ids: Tensor | None = None,
    #     *,
    #     bucket_probabilities: Tensor | None = None,
    #     bucket_centroid_similarities: Tensor | None = None,
    #     **kwargs,
    # ) -> Tensor:
    #     """Create target alpha scores for each query by finding the optimal scalar alpha.

    #     Args:
    #         queries: Tensor of shape ``(n_queries, dim)``.
    #         query_ids: Tensor of shape ``(n_queries,)`` containing the IDs of the queries.
    #         bucket_probabilities: Optional tensor of shape ``(n_queries, n_buckets)``
    #             containing the predicted probabilities for each bucket.
    #         bucket_centroid_similarities: Optional tensor of shape ``(n_queries, n_buckets)``
    #             containing the centroid similarities for each bucket.

    #     Returns:
    #         Tensor of shape ``(n_queries, 1)`` containing the optimal scalar alpha for each query.

    #     """
    #     n_queries = queries.shape[0]
    #     device = queries.device
    #     distance_function = self.config.distance_function

    #     D_all, I_all, _, _, bucket_sizes = self.search_index(queries, query_ids=query_ids)
    #     n_buckets = D_all.shape[0]

    #     _, indices = merge_knn_results(
    #         D_all,
    #         I_all,
    #         keep_max=distance_function.keep_max_values,
    #     )
    #     neighbors = indices
    #     I_q_b = I_all.permute(1, 0, 2)

    #     bucket_neighbor_counts = torch.zeros(
    #         (n_queries, n_buckets),
    #         dtype=torch.float32,
    #         device=device,
    #     )

    #     for q in range(n_queries):
    #         valid_neighbors = neighbors[q][neighbors[q] >= 0]
    #         if valid_neighbors.numel() == 0:
    #             continue

    #         for bucket_idx in range(n_buckets):
    #             bucket_ids = I_q_b[q, bucket_idx]
    #             valid_bucket_ids = bucket_ids[bucket_ids >= 0]

    #             if valid_bucket_ids.numel() == 0:
    #                 continue

    #             bucket_neighbor_counts[q, bucket_idx] = torch.isin(
    #                 valid_neighbors,
    #                 valid_bucket_ids,
    #             ).sum()

    #     bucket_neighbor_density = bucket_neighbor_counts / bucket_sizes.clamp_min(1.0)

    #     # 2. Extract bucket-level probabilities and centroid similarities for combination testing
    #     if bucket_probabilities is not None and bucket_centroid_similarities is not None:
    #         probabilities = bucket_probabilities
    #         centroid_similarities = bucket_centroid_similarities
    #     else:
    #         probabilities, centroid_similarities = self._get_bucket_probs_and_distances(queries)

    #     centroid_similarity_log_softmax = torch.log_softmax(centroid_similarities, dim=1)

    #     # 3. Find optimal alpha per query via grid search (alpha in [0.0, 1.0])
    #     alpha_grid = torch.cat(
    #         [
    #             torch.tensor([0.0], device=device),
    #             torch.logspace(-3.0, -0.3, steps=8, device=device),
    #             torch.tensor([1.0], device=device),
    #         ]
    #     )
    #     optimal_alphas = torch.zeros((n_queries, 1), dtype=torch.float32, device=device)

    #     def wasted_effort(pred_scores: Tensor, gt: Tensor, bucket_sizes: Tensor, at_recall: float = 0.80) -> Tensor:
    #         total_gt = (bucket_sizes * gt).sum()
    #         if total_gt <= 0:
    #             return torch.tensor(0.0, device=gt.device)

    #         target = at_recall * total_gt

    #         def compute_interpolated_effort(ordering: Tensor) -> float:
    #             cum_gt = torch.cumsum(gt[ordering] * bucket_sizes[ordering], dim=0)
    #             cum_candidates = torch.cumsum(bucket_sizes[ordering], dim=0)

    #             reaches = torch.where(cum_gt >= target)[0]
    #             if reaches.numel() == 0:
    #                 return float('inf')

    #             idx = reaches[0].item()

    #             if idx == 0:
    #                 g0 = cum_gt[0].item()
    #                 if g0 <= 0:
    #                     return float('inf')
    #                 # Linear scale from 0 to first bucket
    #                 fraction = target / g0
    #                 return float(fraction * cum_candidates[0].item())

    #             g_prev = cum_gt[idx - 1].item()
    #             g_curr = cum_gt[idx].item()
    #             c_prev = cum_candidates[idx - 1].item()
    #             c_curr = cum_candidates[idx].item()

    #             if g_curr == g_prev:
    #                 return c_curr

    #             # Linear interpolation between the previous step and current bucket step
    #             fraction = (target - g_prev) / (g_curr - g_prev)
    #             return float(c_prev + fraction * (c_curr - c_prev))

    #         eval_ordering = torch.argsort(pred_scores, descending=True)
    #         eval_effort = compute_interpolated_effort(eval_ordering)

    #         ideal_ordering = torch.argsort(gt, descending=True)
    #         ideal_effort = compute_interpolated_effort(ideal_ordering)

    #         if eval_effort == float('inf') or ideal_effort <= 0:
    #             return torch.tensor(float('inf'), device=gt.device)

    #         return torch.tensor((eval_effort / ideal_effort) - 1.0, device=gt.device)

    #     for q in range(n_queries):
    #         best_alpha = 0.5
    #         best_loss = float('inf')

    #         gt = bucket_neighbor_density[q]
    #         if gt.sum() == 0:
    #             optimal_alphas[q, 0] = 0.5
    #             continue

    #         prob = probabilities[q]
    #         sim = centroid_similarity_log_softmax[q]

    #         for alpha in alpha_grid:
    #             pred_scores = alpha * prob + (1.0 - alpha) * sim

    #             loss = wasted_effort(pred_scores, gt, bucket_sizes)

    #             if loss < best_loss:
    #                 best_loss = loss
    #                 best_alpha = alpha

    #         optimal_alphas[q, 0] = best_alpha

    #     return optimal_alphas

    def _get_bucket_probs_and_distances(self, queries: Tensor) -> tuple[Tensor, Tensor]:
        """Extract raw bucket probabilities and centroid distances."""
        n_queries = queries.shape[0]
        device = queries.device
        n_buckets = sum(level.get_n_buckets() for level in self.index.levels) + 1

        match self.config.distance_function:
            case DistanceFunction.L2:
                fill_value = 1e4
            case DistanceFunction.INNER_PRODUCT:
                fill_value = -1e4
            case _:
                raise ValueError(f'Unsupported distance function: {self.config.distance_function}')

        probability = torch.zeros((n_queries, n_buckets), dtype=torch.float32, device=device)
        probability[:, 0] = 1.0

        bucket_centroid_distance = torch.full((n_queries, n_buckets), fill_value, dtype=torch.float32, device=device)

        def compute_centroid_distance(queries: Tensor, centroid: Tensor) -> Tensor:
            match self.config.distance_function:
                case DistanceFunction.L2:
                    return torch.cdist(queries, centroid, p=2.0)
                case DistanceFunction.INNER_PRODUCT:
                    return torch.mm(queries, centroid.T)
                case _:
                    raise ValueError(f'Unsupported distance function: {self.config.distance_function}')

        if not self.index.buffer.is_empty():
            buffer_centroid = self.index.buffer.container_statistics['centroid'].unsqueeze(0)
            bucket_centroid_distance[:, 0] = compute_centroid_distance(queries, buffer_centroid).squeeze(1)

        offset = 1
        for level in self.index.levels:
            if level.is_empty():
                offset += level.get_n_buckets()
                continue
            level_probs = level.predict_bucket_probabilities(queries)
            n_level_buckets = level_probs.shape[1]
            end = offset + n_level_buckets

            probability[:, offset:end] = level_probs

            buckets = level.get_buckets()
            non_empty_indices = [i for i, b in enumerate(buckets) if not b.is_empty()]
            if non_empty_indices:
                bucket_centroids = torch.stack(
                    [buckets[i].container_statistics['centroid'] for i in non_empty_indices], dim=0
                )
                distances = compute_centroid_distance(queries, bucket_centroids)
                bucket_centroid_distance[:, offset:end][:, non_empty_indices] = distances

            offset = end

        return probability, bucket_centroid_distance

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
        return ['bucket_probabilities', 'bucket_centroid_similarities', 'level_index', 'bucket_index']
