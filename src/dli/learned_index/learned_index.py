from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

from dli.storage import ObjectContainer

if TYPE_CHECKING:
    from torch import Tensor
    from torch.optim.adam import Adam

    from dli.config import IndexConfig
    from dli.statistic import LevelInsertionStatistics
    from dli.storage import Bucket


class LearnedIndex(ABC):
    """Interface for a static learned index used as a level in the DLI."""

    def __init__(self, config: IndexConfig) -> None:
        self.config = config

        self.buckets: dict[int, Bucket]
        self.oid_to_bucket: dict[int, int]  # object_id -> bucket_id

        # Model parameters
        self.epochs = config.train_config.epochs

        # current state
        self.inserted_data = False
        self.initialized = False

        self.statistics: dict[str, float | Tensor] = {}

    @abstractmethod
    def train(self, buckets: list[ObjectContainer], optimizer: Adam, epochs: int) -> float:
        """Train the index on objects from the given buckets.

        Args:
            buckets: Source buckets containing training data.
            optimizer: Adam optimizer to use during training.
            epochs: Number of training epochs.

        Returns:
            Training time in seconds.

        """
        raise NotImplementedError

    @abstractmethod
    def insert(self, buckets: list[ObjectContainer]) -> tuple[bool, LevelInsertionStatistics]:
        """Insert objects from the given buckets into the index.

        Args:
            buckets: Buckets whose objects should be inserted.

        Returns:
            ``(success, stats)`` where ``success`` is False if the level has no space.

        """
        raise NotImplementedError

    @abstractmethod
    def delete(self, oid: int) -> tuple[float, float, float, float, int | None]:
        """Delete the object with the given ID from the index.

        Args:
            oid: Object ID to delete.

        Returns:
            ``(search_time, delete_time, statistics_recalculation_time, total_time, bucket_id)`` where ``bucket_id``
                is the ID of the bucket from which the object was deleted,
                or ``None`` if the object was not in the index.

        """
        raise NotImplementedError

    @abstractmethod
    def search(self, query: Tensor, k: int, n_candidates: int) -> tuple[Tensor, Tensor, int]:
        """Search for the k nearest neighbours of a query vector.

        Args:
            query: Query vector of shape ``(1, d)``.
            k: Number of nearest neighbours to return.
            n_candidates: Number of candidate buckets to visit.

        Returns:
            ``(distances, indices, candidate_set_size)``.

        """
        raise NotImplementedError

    @abstractmethod
    def predict_bucket_probabilities(self, Q: Tensor) -> Tensor:
        """Return per-bucket probabilities for each query.

        Args:
            Q: Query vectors of shape ``(n_queries, d)``.

        Returns:
            Tensor of shape ``(n_queries, n_buckets)``.

        """
        raise NotImplementedError

    @abstractmethod
    def predict_top_k_bucket_probabilities(self, Q: Tensor, k: int) -> tuple[Tensor, Tensor]:
        """Return the top-k bucket probabilities for each query.

        Args:
            Q: Query vectors of shape ``(n_queries, d)``.
            k: Number of top buckets to return.

        Returns:
            A tuple containing a Tensor of shape ``(n_queries, k)`` with the top-k probabilities
            and a Tensor of shape ``(n_queries, k)`` with the corresponding bucket indices.

        """
        raise NotImplementedError

    @abstractmethod
    def measure_total_allocated_memory(self) -> int:
        """Return total allocated memory (buckets + model) in bytes."""
        raise NotImplementedError

    @abstractmethod
    def measure_allocated_model_memory(self) -> int:
        """Return memory allocated for the model in bytes."""
        raise NotImplementedError

    @abstractmethod
    def measure_allocated_bucket_memory(self) -> int:
        """Return memory allocated for the buckets in bytes."""
        raise NotImplementedError

    @abstractmethod
    def measure_allocated_bucket_data_memory(self) -> int:
        """Return memory allocated for the bucket data in bytes."""
        raise NotImplementedError

    @abstractmethod
    def measure_allocated_bucket_cache_memory(self) -> int:
        """Return memory allocated for the bucket caches in bytes."""
        raise NotImplementedError

    def empty(self) -> None:
        """Clear all buckets and reset the OID mapping."""
        for bucket in self.buckets.values():
            bucket.empty()

        if self.config.deletion_method == 'oid_to_bucket':
            self.oid_to_bucket.clear()
        else:
            raise ValueError(f'Invalid deletion method: {self.config.deletion_method}')

    def is_empty(self) -> bool:
        """Return True if all buckets are empty."""
        return all(map(ObjectContainer.is_empty, self.buckets.values()))

    def get_n_objects(self) -> int:
        """Return the total number of objects across all buckets."""
        return sum(map(ObjectContainer.get_n_objects, self.buckets.values()))

    def get_total_capacity(self) -> int:
        """Return the nominal total capacity, excluding any bucket enlargements."""
        return self.config.n_buckets * self.config.bucket_shape[0]

    def get_free_space(self) -> int:
        """Return the number of additional objects that can be inserted."""
        return self.get_total_capacity() - self.get_n_objects()

    def get_buckets(self) -> list[ObjectContainer]:
        """Return all buckets as a list."""
        return list(self.buckets.values())

    def get_n_buckets(self) -> int:
        """Return the number of buckets."""
        return len(self.buckets)

    def get_n_empty_buckets(self) -> int:
        """Return the number of empty buckets."""
        return sum(map(ObjectContainer.is_empty, self.buckets.values()))

    def get_percentage_of_empty_buckets(self) -> float:
        """Return the fraction of buckets that are empty."""
        return self.get_n_empty_buckets() / self.get_n_buckets()

    def calculate_bucket_space_utilization(self) -> float:
        """Return the fraction of total capacity currently occupied."""
        return self.get_n_objects() / self.get_total_capacity()

    def get_bucket_centroids(self) -> list[Tensor | None]:
        """Return the centroids of all buckets, or None for empty buckets."""
        return [
            bucket.container_statistics['centroid'] if not bucket.is_empty() else None
            for bucket in self.buckets.values()
        ]
