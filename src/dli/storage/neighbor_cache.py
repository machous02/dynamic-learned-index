from __future__ import annotations

import torch
from torch import Tensor

"""Cache for storing the results of nearest neighbor queries.
   @author: Jan Mach; Google Gemini assistant
"""


class NeighborCache:
    """Cache for storing the results of nearest neighbor queries."""

    def __init__(self, k: int) -> None:
        """Initialize the cache.

        Args:
            k: Number of nearest neighbors to store.

        """
        self.k = k

        self.Q_ids: Tensor = torch.empty((0,), dtype=torch.int32)

        self.D: Tensor = torch.empty((0, k), dtype=torch.float32)
        self.I: Tensor = torch.empty((0, k), dtype=torch.int32)

    def empty_cache(self) -> None:
        """Empty the cache."""
        self.Q_ids = torch.empty((0,), dtype=torch.int32)
        self.D = torch.empty((0, self.k), dtype=torch.float32)
        self.I = torch.empty((0, self.k), dtype=torch.int32)

    def set_cache(self, query_ids: Tensor, distances: Tensor, global_ids: Tensor) -> None:
        """Set the cache with the results of a nearest neighbor query.

        Args:
            query_ids: IDs of the queries of shape ``(N,)``.
            distances: Distances to the nearest neighbors of shape ``(N, k)``.
            global_ids: Global IDs of the nearest neighbors of shape ``(N, k)``.

        """
        self.Q_ids = query_ids
        self.D = distances
        self.I = global_ids

    def is_someones_neighbor_mask(self, global_ids: Tensor) -> Tensor:
        """Return a boolean mask indicating which global IDs are present in the cache.

        Args:
            global_ids: Global IDs of the objects of shape ``(N,)``.

        Returns:
            A boolean mask of shape ``(N,)`` where each element is True if the corresponding
            global ID is present in the cache, and False otherwise.

        """
        return torch.isin(global_ids, self.I.flatten())

    def has_mask(self, query_ids: Tensor) -> Tensor:
        """Return a boolean mask indicating which query IDs are present in the cache.

        Args:
            query_ids: IDs of the queries of shape ``(N,)``.

        Returns:
            A boolean mask of shape ``(N,)`` where each element is True if the corresponding
            query ID is present in the cache, and False otherwise.

        """
        return torch.isin(query_ids, self.Q_ids)

    def get_cache(self, query_ids: Tensor, *, top_k: int | None = None) -> tuple[Tensor, Tensor]:
        """Get the cached results for the given query IDs.

        Args:
            query_ids: IDs of the queries of shape ``(N,)``.
            top_k: If provided, return only the top k nearest neighbors.

        Returns:
            A tuple containing:
            - ``distances``: Distances to the nearest neighbors of shape ``(N, k)``.
            - ``global_ids``: Global IDs of the nearest neighbors of shape ``(N, k)``.

        """
        mask = torch.isin(query_ids, self.Q_ids)
        if not mask.all():
            message = 'Some query IDs are not in the cache.'
            raise ValueError(message)

        if top_k is None:
            top_k = self.k

        matches = query_ids.unsqueeze(1) == self.Q_ids.unsqueeze(0)
        indices = matches.nonzero(as_tuple=True)[1]
        return self.D[indices, :top_k], self.I[indices, :top_k]

    def get_allocated_memory(self) -> int:
        """Return the total memory allocated for data, data ID and query ID tensors in bytes."""
        data_memory = self.D.element_size() * self.D.nelement()
        data_ids_memory = self.I.element_size() * self.I.nelement()
        query_ids_memory = self.Q_ids.element_size() * self.Q_ids.nelement()

        return data_memory + data_ids_memory + query_ids_memory
