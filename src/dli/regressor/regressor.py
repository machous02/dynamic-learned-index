from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any

import torch
from torch.nn import Module

if TYPE_CHECKING:
    from torch import Tensor

    from dli.config import RegressorConfig
    from dli.router import Router
    from dli.statistic import RegressorTrainingStatistics


class Regressor(ABC, Module):
    """Interface for the regressor used in the router."""

    def __init__(self, config: RegressorConfig, router: Router) -> None:
        super().__init__()

        assert config.train_config.epochs > 0 or config.frozen == 'all', (
            'Epochs must be positive or the model must be frozen.'
        )

        self.config = config

        self.router = router

        # Model's hyperparameters
        self.epochs = config.train_config.epochs
        self.lr = config.train_config.lr
        self.early_stopping = config.train_config.early_stopping

        self.frozen = config.frozen
        self.arity = config.arity

        self.trained: bool = False

    @property
    def loss_is_pointwise(self) -> bool:
        """Return True if the loss function is pointwise, False if it is pairwise."""
        if self.config.loss_fn.__name__ == 'MSELoss':
            return True

        if self.config.loss_fn.__name__ in ['NeuralNDCGLoss', 'MarginRankingLoss', 'ListNetLoss', 'LambdaLoss']:
            return False

        raise ValueError(f'Unknown loss function: {self.config.loss_fn.__name__}')

    @abstractmethod
    def forward(self, features: dict[str, Tensor]) -> Tensor:
        """Perform a forward pass of the model and return the predicted scores."""
        raise NotImplementedError

    @abstractmethod
    def fit(self, features: dict[str, Tensor], labels: Tensor) -> RegressorTrainingStatistics:
        """Reset state and fit the model to the given data.

        Args:
            features: A dictionary of feature tensors of shape (n_queries, n_items).
            labels: Target values of shape (n_queries, n_items).

        """
        raise NotImplementedError

    @abstractmethod
    def partial_fit(self, features: dict[str, Tensor], labels: Tensor) -> RegressorTrainingStatistics:
        """Incrementally fit the model to the given data.

        Args:
            features: A dictionary of feature tensors of shape (n_queries, n_items).
            labels: Target values of shape (n_queries, n_items).

        """
        raise NotImplementedError

    @abstractmethod
    def predict(self, features: dict[str, Tensor]) -> Tensor:
        """Run the model and return the predicted scores.

        Args:
            features: A dictionary of feature tensors of shape (batch_size,).

        Returns:
            ``scores`` of shape ``(batch_size,)``

        """
        raise NotImplementedError

    @staticmethod
    def _flatten_features(features: dict[str, Tensor]) -> dict[str, Tensor]:
        """Flatten the feature tensors for batch processing.

        Args:
            features: A dictionary of feature tensors of shape (n_queries, n_buckets).

        Returns:
            A dictionary of flattened feature tensors of shape (n_queries * n_buckets,).

        """
        return {name: tensor.reshape(-1) for name, tensor in features.items()}

    def _split_train_val(
        self, features: dict[str, Tensor], labels: Tensor, *, maintain_nonzero_ratio: bool = True
    ) -> tuple[dict[str, Tensor], Tensor, dict[str, Tensor], Tensor]:
        """Split the features and labels into training and validation sets."""
        assert self.early_stopping is not None, (
            'Early stopping configuration is required for splitting train and validation sets.'
        )

        n = labels.shape[0]
        val_size = int(n * self.early_stopping.validation_split_ratio)

        if maintain_nonzero_ratio and labels.ndim == 1:
            nonzero_mask = labels != 0
            nonzero_idx = torch.nonzero(nonzero_mask, as_tuple=True)[0]
            zero_idx = torch.nonzero(~nonzero_mask, as_tuple=True)[0]

            # Shuffle both index pools independently
            nonzero_perm = nonzero_idx[torch.randperm(nonzero_idx.shape[0], device=labels.device)]
            zero_perm = zero_idx[torch.randperm(zero_idx.shape[0], device=labels.device)]

            # Calculate proportion of non-zero items needed in validation
            val_nonzero_size = int(nonzero_idx.shape[0] * self.early_stopping.validation_split_ratio)
            val_zero_size = min(zero_idx.shape[0], val_size - val_nonzero_size)

            # Slice train and val indices for both groups
            val_idx = torch.cat([nonzero_perm[:val_nonzero_size], zero_perm[:val_zero_size]])
            train_idx = torch.cat([nonzero_perm[val_nonzero_size:], zero_perm[val_zero_size:]])

            # Shuffle the combined indices so splits aren't grouped by class
            val_idx = val_idx[torch.randperm(val_idx.shape[0], device=labels.device)]
            train_idx = train_idx[torch.randperm(train_idx.shape[0], device=labels.device)]
        else:
            perm = torch.randperm(n, device=labels.device)
            train_idx, val_idx = perm[val_size:], perm[:val_size]

        train_features = {k: v[train_idx] for k, v in features.items()}
        train_labels = labels[train_idx]

        val_features = {k: v[val_idx] for k, v in features.items()}
        val_labels = labels[val_idx]

        return train_features, train_labels, val_features, val_labels

    def _make_pairs(self, labels: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Generate all upper-triangular pairs for each query vectorially without a for-loop."""
        n_queries, n_items = labels.shape
        device = labels.device

        # Get upper triangular indices for a single query of size n_items
        i, j = torch.triu_indices(n_items, n_items, offset=1, device=device)
        num_pairs = i.numel()

        # Handle edge case where n_items < 2
        if num_pairs == 0:
            empty_long = torch.empty(0, dtype=torch.long, device=device)
            empty_targets = torch.empty(0, dtype=labels.dtype, device=device)
            return empty_long, empty_long, empty_long, empty_targets

        # Broadcast indices across all queries
        q_indices = torch.arange(n_queries, device=device).repeat_interleave(num_pairs)
        i = i.repeat(n_queries)
        j = j.repeat(n_queries)

        # Compute targets vectorially using advanced indexing
        targets = torch.sign(labels[q_indices, i] - labels[q_indices, j])
        valid = targets != 0

        return q_indices[valid], i[valid], j[valid], targets[valid]

    def fit_per_query(self, features: dict[str, Tensor], labels: Tensor) -> RegressorTrainingStatistics:
        """Fit the model to the given data for each query.

        Args:
            features: A dictionary of feature tensors of shape (n_queries, n_buckets).
            labels: Target values of shape (n_queries, n_buckets).

        """
        return self.fit(features, labels)
        # X_flat = self._flatten_features(features)
        # y_flat = labels.reshape(-1)

        # return self.fit(X_flat, y_flat)

    def predict_per_query(self, features: dict[str, Tensor]) -> Tensor:
        """Run the model and return the predicted scores for each query.

        Args:
            features: A dictionary of feature tensors of shape (n_queries, n_buckets).

        Returns:
            ``scores`` of shape ``(n_queries, n_buckets)``

        """
        return self.predict(features)
        # original_shape = next(iter(features.values())).shape

        # X_flat = self._flatten_features(features)

        # scores_flat = self.predict(X_flat)

        # return scores_flat.reshape(original_shape)

    @abstractmethod
    def get_model_analysis(self, features: dict[str, Tensor], labels: Tensor) -> dict[str, Any]:
        """Return a dictionary containing analysis of the model, e.g. permutation importance of features, etc.

        Args:
            features: A dictionary of feature tensors of shape (n_queries, n_buckets).
            labels: Target values of shape (n_queries, n_buckets).

        Returns:
            A dictionary containing analysis of the model.

        """
        raise NotImplementedError

    @abstractmethod
    def get_allocated_memory(self) -> int:
        """Return the total memory allocated."""
        raise NotImplementedError
