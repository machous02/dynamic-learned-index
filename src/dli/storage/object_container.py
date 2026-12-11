from __future__ import annotations

from abc import ABC, abstractmethod

import torch
from torch import Tensor, float32, full, inf, int32

from dli.faiss_facade import DistanceFunction, knn
from dli.storage.neighbor_cache import NeighborCache


class ObjectContainer(ABC):
    """Abstract base class for vector storage units."""

    def __init__(
        self,
        bucket_shape: tuple[int, int],
        *,
        cache_k: int = 30,
        maintain_statistics: bool = True,
        recalculate_centroid: bool = True,
        distance_function: DistanceFunction = DistanceFunction.INNER_PRODUCT,
    ) -> None:
        """Allocate storage tensors for vectors and their global IDs.

        Args:
            bucket_shape: ``(capacity, dimensionality)`` of the container.
            maintain_statistics: Whether to maintain statistics about the container's contents.
            maintain_cache: Whether to maintain a cache of nearest neighbor queries.
            recalculate_centroid: Whether to recalculate the centroid when statistics are not maintained.
            cache_k: Number of nearest neighbors to store in the cache.
            distance_function: Distance function used for maintaining statistics.

        """
        self.default_bucket_size = bucket_shape[0]
        self.bucket_size, self.dimensionality = bucket_shape

        self.data: Tensor
        self.ids: Tensor

        self._allocate_memory()

        self.level = 0
        self.idx = 0

        self.maintain_statistics = maintain_statistics
        self.container_statistics: dict[str, float | Tensor] = {}
        self.recalculate_centroid = recalculate_centroid
        self.distance_function = distance_function

        self.cache = NeighborCache(cache_k) if cache_k > 0 else None

    @abstractmethod
    def insert(self, X: Tensor, I: int | Tensor) -> tuple[float, float]:
        """Insert vectors ``X`` with IDs ``I`` into the container.

        Args:
            X: Vectors to insert.
            I: Corresponding global object IDs (scalar or tensor).

        Returns:
            ``(statistics_recalculation_time, total_insert_time)``

        """
        raise NotImplementedError

    @abstractmethod
    def delete(self, oid: int) -> tuple[float, float, float, float, bool]:
        """Delete the object with the given global ID.

        Args:
            oid: Global ID of the object to delete.

        Returns:
            ``(search_time, delete_time, statistics_recalculation_time, total_delete_time, found)``
                where ``found`` is False if the object was not present.

        """
        raise NotImplementedError

    def delete_via_position(self, position: int) -> None:
        """Delete the object at ``position`` using a swap-with-last strategy.

        Args:
            position: 0-based index of the object to remove.

        """
        assert position >= 0, 'Position must be non-negative'
        assert position < self.get_n_objects(), 'Position must be less than the number of objects'

        object_id = self.ids[position]

        last_idx = self.get_n_objects() - 1
        self.data[position] = self.data[last_idx]
        self.ids[position] = self.ids[last_idx]
        self.data[last_idx] = torch.empty(self.data[last_idx].shape)
        self.ids[last_idx] = torch.empty(self.ids[last_idx].shape)

        self.invalidate_cache(deleted_ids=object_id.unsqueeze(0))

    def invalidate_cache(self, *, deleted_ids: Tensor | None = None) -> None:
        """Invalidate the cache.

        Args:
            deleted_ids: Optional tensor of deleted global IDs.

        """
        if self.cache is None:
            return

        if deleted_ids is not None:
            mask = self.cache.is_someones_neighbor_mask(deleted_ids)
            if not mask.any():
                return

        self.cache.empty_cache()

    @abstractmethod
    def empty(self) -> None:
        """Remove all objects from the container."""
        raise NotImplementedError

    @abstractmethod
    def _allocate_memory(self) -> None:
        """Allocate the underlying ``data`` and ``ids`` tensors."""
        raise NotImplementedError

    def search(self, query: Tensor, k: int, distance_function: DistanceFunction) -> tuple[Tensor, Tensor, int]:
        """Find the k nearest neighbours of multiple query vectors within this container.

        Args:
            query: Query vectors of shape ``(N, d)``.
            k: Number of nearest neighbours to return per query.
            distance_function: Distance metric to use.

        Returns:
            ``(distances, global_ids, n_candidates)`` where ``distances`` and
            ``global_ids`` have shape ``(N, k)``.

        """
        assert query.ndim == 2  # noqa: PLR2004
        assert query.shape[1] == self.dimensionality
        batch_size = query.shape[0]

        if self.get_n_objects() == 0:
            default_value = -inf if distance_function.keep_max_values else inf
            return (
                full((batch_size, k), fill_value=default_value, dtype=float32),
                full((batch_size, k), fill_value=-1, dtype=int32),
                0,
            )

        D, I = knn(query, self.data[: self.get_n_objects()], k, distance_function=distance_function)
        n_candidates = self.get_n_objects()

        valid_mask = I >= 0
        return D, torch.where(valid_mask, self.ids[I], -1), n_candidates

    def search_with_cache(
        self, query: Tensor, query_ids: Tensor, k: int, distance_function: DistanceFunction
    ) -> tuple[Tensor, Tensor, int]:
        """Find the k nearest neighbours of multiple query vectors within this container.

        Using the cache if available.

        Args:
            query: Query vectors of shape ``(N, d)``.
            query_ids: IDs of the queries of shape ``(N,)``.
            k: Number of nearest neighbours to return per query.
            distance_function: Distance metric to use.

        Returns:
            ``(distances, global_ids, n_candidates)`` where ``distances`` and
            ``global_ids`` have shape ``(N, k)``.

        """
        if self.cache is None:
            message = 'Cache is not enabled for this container'
            raise ValueError(message)

        if self.cache.k != k:
            message = f'Cache is configured for k={self.cache.k}, but k={k} was requested'
            raise ValueError(message)

        has_mask = self.cache.has_mask(query_ids)

        cached_distances, cached_global_ids = None, None
        if has_mask.any():
            cached_distances, cached_global_ids = self.cache.get_cache(query_ids[has_mask], top_k=k)

            if has_mask.all():
                return cached_distances, cached_global_ids, self.get_n_objects()

        found_distances, found_global_ids, n_candidates = self.search(query[~has_mask], k, distance_function)

        combined_distances = torch.empty((query.shape[0], k), dtype=float32)
        combined_global_ids = torch.empty((query.shape[0], k), dtype=int32)

        if cached_distances is not None and cached_global_ids is not None:
            combined_distances[has_mask] = cached_distances
            combined_global_ids[has_mask] = cached_global_ids

        combined_distances[~has_mask] = found_distances
        combined_global_ids[~has_mask] = found_global_ids

        # Replace the entire cache with the new results
        self.cache.set_cache(query_ids, combined_distances, combined_global_ids)

        return combined_distances, combined_global_ids, n_candidates

    def is_empty(self) -> bool:
        """Return True if the container holds no objects."""
        return self.get_n_objects() == 0

    def get_n_objects(self) -> int:
        """Return the number of objects currently stored."""
        if hasattr(self, 'n_objects'):
            return self.n_objects  # type: ignore
        return len(self.data)

    def get_data(self) -> Tensor:
        """Return the stored vectors as a tensor, excluding unoccupied slots."""
        return self.data[: self.get_n_objects()]

    def get_ids(self) -> Tensor:
        """Return the global IDs of stored objects, excluding unoccupied slots."""
        return self.ids[: self.get_n_objects()]

    def get_allocated_data_memory(self) -> int:
        """Return the total memory allocated for data tensor in bytes."""
        data_memory = self.data.element_size() * self.data.nelement()
        ids_memory = self.ids.nbytes
        return data_memory + ids_memory

    def get_allocated_cache_memory(self) -> int:
        """Return the total memory allocated for cache in bytes."""
        return self.cache.get_allocated_memory() if self.cache is not None else 0

    def get_allocated_memory(self) -> int:
        """Return the total memory allocated for data and ID tensors and cache in bytes."""
        return self.get_allocated_data_memory() + self.get_allocated_cache_memory()

    def _recalculate_statistics(self) -> None:
        """Recalculate statistics about the container's contents."""
        centroid = self._calculate_centroid()

        data = self.get_data()

        centroid_similarities = self._calculate_similarity(data, centroid.unsqueeze(0))
        # pairwise_similarities = self._calculate_similarity(data, data)

        # n = data.shape[0]
        # if n > 1:
        #     # Exclude diagonal elements (self-similarity) from pairwise similarities
        #     mask = ~torch.eye(n, dtype=torch.bool)
        #     pairwise_similarities = pairwise_similarities[mask]

        stats = {
            'centroid': centroid,
            'min_centroid_similarity': centroid_similarities.min().item(),
            'max_centroid_similarity': centroid_similarities.max().item(),
            'mean_centroid_similarity': centroid_similarities.mean().item(),
            # 'min_pairwise_similarity': pairwise_similarities.min().item(),
            # 'max_pairwise_similarity': pairwise_similarities.max().item(),
            # 'mean_pairwise_similarity': pairwise_similarities.mean().item(),
        }

        self.container_statistics = stats

    def _calculate_centroid(self) -> Tensor:
        """Calculate the centroid of the stored vectors."""
        if self.get_n_objects() > 0:
            centroid = self.data[: self.get_n_objects()].mean(dim=0)
        else:
            centroid = torch.empty((self.dimensionality,), dtype=float32)

        return centroid

    def _calculate_similarity(self, v1: Tensor, v2: Tensor) -> Tensor:
        """Calculate the similarity of two vectors."""
        match self.distance_function:
            case DistanceFunction.L2:
                return torch.cdist(v1, v2, p=2.0)
            case DistanceFunction.INNER_PRODUCT:
                return torch.mm(v1, v2.T)
            case _:
                raise ValueError(f'Unknown distance function: {self.distance_function}')
