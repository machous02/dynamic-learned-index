import random
from typing import Literal

import torch
from torch import Tensor


class QueryReservoir:
    def __init__(self, capacity: int, dim: int, *, init: Tensor | Literal['random'] | None = None) -> None:
        if capacity <= 0:
            message = 'capacity must be positive'
            raise ValueError(message)

        self.capacity = capacity
        self.dim = dim
        if init is None:
            self._queries = torch.empty((capacity, dim), dtype=torch.float32)
            self._size = 0
            self._ids = torch.empty(capacity, dtype=torch.int32)
            self._new = torch.empty(capacity, dtype=torch.bool)
        elif init == 'random':
            self._queries = torch.rand((capacity, dim), dtype=torch.float32)
            self._queries -= 1 / 2  # Center the queries around zero
            self._size = capacity
            self._ids = torch.arange(capacity, dtype=torch.int32)
            self._new = torch.ones(capacity, dtype=torch.bool)
        else:
            self._queries = init.detach().to(dtype=torch.float32, device='cpu')[:capacity]
            self._size = self._queries.shape[0]
            self._ids = torch.arange(self._size, dtype=torch.int32)
            self._new = torch.ones(self._size, dtype=torch.bool)

        self._n_seen = 0

    def add(self, queries: Tensor) -> None:
        """Add multiple queries to the reservoir.

        Args:
            queries: Tensor of shape ``(n_queries, dim)``.

        The queries are treated as if they arrived sequentially, so
        standard reservoir sampling guarantees are preserved.

        """
        NDIM = 2
        if queries.ndim != NDIM:
            raise ValueError(f'Expected queries with shape (n_queries, {self.dim}), got {tuple(queries.shape)}')

        if queries.shape[1] != self.dim:
            raise ValueError(f'Expected query dimension {self.dim}, got {queries.shape[1]}')

        if queries.shape[0] == 0:
            return

        queries = queries.detach().to(
            dtype=torch.float32,
            device='cpu',
        )

        n_queries = queries.shape[0]

        max_id = self._ids.max().item() if self._size > 0 else -1

        # First fill the reservoir.
        n_to_fill = min(
            self.capacity - self._size,
            n_queries,
        )

        if n_to_fill > 0:
            self._queries[self._size : self._size + n_to_fill] = queries[:n_to_fill]
            self._ids[self._size : self._size + n_to_fill] = torch.arange(
                max_id + 1, max_id + 1 + n_to_fill, dtype=torch.int32
            )
            self._new[self._size : self._size + n_to_fill] = True

            self._size += n_to_fill
            self._n_seen += n_to_fill

            queries = queries[n_to_fill:]
            max_id += n_to_fill

        if queries.shape[0] == 0:
            return

        # The remaining queries are processed as if they arrived
        # one at a time.
        for query in queries:
            self._n_seen += 1

            # Choose a random position among all queries seen so far.
            idx = random.randrange(self._n_seen)  # noqa: S311

            if idx < self.capacity:
                self._queries[idx] = query
                self._ids[idx] = max_id + 1
                max_id += 1
                self._new[idx] = True

    def get_all(self) -> Tensor:
        return self._queries[: self._size].clone()

    def get_all_ids(self) -> Tensor:
        return self._ids[: self._size].clone()

    def get_new(self) -> Tensor:
        return self._queries[self._new[: self._size]].clone()

    def get_new_mask(self) -> Tensor:
        return self._new[: self._size].clone()

    def reset_new(self) -> None:
        self._new[: self._size] = False

    def __len__(self) -> int:
        return self._size

    def get_allocated_memory(self) -> int:
        """Return the total memory allocated."""
        queries_memory = self._queries.element_size() * self._queries.nelement()
        ids_memory = self._ids.element_size() * self._ids.nelement()
        new_memory = self._new.element_size() * self._new.nelement()

        return queries_memory + ids_memory + new_memory
