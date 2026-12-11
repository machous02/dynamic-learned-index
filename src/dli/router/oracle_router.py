from __future__ import annotations

from concurrent.futures import Future
from typing import TYPE_CHECKING, Any, override

import torch

from dli.router.router import Router
from dli.statistic import RouterTrainingStatistics, get_empty_router_training_stats

if TYPE_CHECKING:
    from torch import Tensor

    from dli.config import RouterConfig
    from dli.dynamic_learned_index import DynamicLearnedIndex


class OracleRouter(Router):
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
        super().__init__(index, config)

    @override
    def create_train_data(
        self,
    ) -> tuple[dict[str, Tensor], float, Tensor, float, float, float, float, float, float, float]:
        """Create training data for the router based on the current state of the index.

        Returns:
            ``(features, feature_creation_time, scores, score_creation_time)`` where
                - ``features`` is a dictionary of feature tensors of shape ``(n_queries, n_items)``.
                - ``feature_creation_time`` is the time taken to create the features.
                - ``scores`` is a tensor of shape ``(n_queries, n_items)`` suitable for the model.
                - ``score_creation_time`` is the time taken to create the scores.
                - ``score_model_eval_time`` is the time taken to evaluate the model.
                - ``score_bucket_ordering_time`` is the time taken to order the buckets.
                - ``score_bucket_search_time`` is the time taken to search the buckets.
                - ``score_bucket_merge_time`` is the time taken to merge the buckets.
                - ``score_label_generation_time`` is the time taken to generate the labels.

        """
        return {}, 0.0, torch.empty(0, dtype=torch.float32), 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0

    @override
    def train(self) -> Future[RouterTrainingStatistics]:
        """Train the router asynchronously in a separate thread.

        Returns:
            A Future object that will hold the RouterTrainingStatistics once training is complete.

        """
        return self.partial_retrain(set())

    @override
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
        fut = Future()

        stats = get_empty_router_training_stats()
        stats.success = True

        fut.set_result(stats)

        return fut

    @override
    def _run_training(self, *, X: dict[str, Tensor], y: Tensor, from_scratch: bool = False) -> RouterTrainingStatistics:
        """Run the training procedure for the router.

        This method creates training data and fits the regressor model to it.
        It also handles stopping the training if the stop event is set.

        Args:
            X: The input features for the training data.
            y: The target values for the training data.
            from_scratch: A flag indicating whether to train from scratch.

        Returns:
            Router training statistics.

        """
        stats = get_empty_router_training_stats()
        stats.success = True
        return stats

    @override
    def score(self, queries: Tensor, features: dict[str, Tensor]) -> Tensor:
        """Score the items for the given queries using the trained model.

        Args:
            queries: A tensor of queries of shape ``(n_queries, dim)``.
            features: A dictionary of feature tensors of shape (n_queries, n_items).

        Returns:
            ``scores`` of shape ``(n_queries, n_items)`` suitable for the model.

        """
        return self.create_scores(queries, None)[-1]

    @override
    def get_regressor_analysis(self) -> dict[str, Any]:
        """Return a dictionary containing analysis of the regressor, e.g. permutation importance of features, etc.

        Returns:
            A dictionary containing analysis of the regressor.

        """
        return {}
