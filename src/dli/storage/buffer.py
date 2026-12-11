from __future__ import annotations

import time
from typing import TYPE_CHECKING, final, override

from torch import empty, float32, int32, where

from dli.faiss_facade import DistanceFunction
from dli.storage.object_container import ObjectContainer

if TYPE_CHECKING:
    from torch import Tensor


@final
class Buffer(ObjectContainer):
    """Fixed-capacity buffer that accumulates vectors before compaction.

    Accepts one vector at a time and triggers compaction when full.
    """

    def __init__(
        self,
        bucket_shape: tuple[int, int],
        *,
        cache_k: int = 30,
        maintain_statistics: bool = True,
        recalculate_centroid: bool = True,
        is_always_searched: bool = False,
        distance_function: DistanceFunction = DistanceFunction.INNER_PRODUCT,
    ) -> None:
        """Initialise the buffer with the given capacity and dimensionality.

        Args:
            bucket_shape: ``(capacity, dimensionality)`` of the buffer.
            cache_k: Number of nearest neighbors to store in the cache.
            maintain_statistics: Whether to maintain statistics about the buffer's contents.
            recalculate_centroid: Whether to recalculate the centroid when statistics are not maintained.
            is_always_searched: Whether the buffer is always searched,
                meaning that statistics and centroid are not needed for pruning.
            distance_function: Distance function used for maintaining statistics.

        """
        super().__init__(
            bucket_shape,
            cache_k=cache_k,
            maintain_statistics=maintain_statistics,
            recalculate_centroid=recalculate_centroid,
            distance_function=distance_function,
        )

        self.n_objects: int = 0
        self.is_always_searched: bool = is_always_searched

    @override
    def insert(self, X: Tensor, I: int | Tensor) -> tuple[float, float]:
        ## Buffer only accepts one vector at a time, so we enforce that here.
        assert type(I) is int, 'I must be an integer'
        assert X.shape == (self.dimensionality,), 'X must be a 1D tensor'
        assert self.n_objects + 1 <= self.bucket_size, 'Bucket will overflow'

        s = time.time()

        self.data[self.n_objects] = X
        self.ids[self.n_objects] = I
        self.n_objects += 1

        statistics_recalculation_start = time.time()
        if not self.is_always_searched:
            if self.maintain_statistics:
                self._recalculate_statistics()
            elif self.recalculate_centroid:
                centroid = self._calculate_centroid()
                self.container_statistics['centroid'] = centroid
        statistics_recalculation_time = time.time() - statistics_recalculation_start

        self.invalidate_cache()

        return statistics_recalculation_time, time.time() - s

    @override
    def delete(self, oid: int) -> tuple[float, float, float, float, bool]:
        s = time.time()

        # Locating object
        if self.n_objects == 0:
            return 0.0, 0.0, 0.0, 0.0, False

        found_items = where(self.ids[: self.n_objects] == oid)[0]
        if len(found_items) == 0:
            return 0.0, 0.0, 0.0, 0.0, False

        assert len(found_items) == 1, 'Found multiple items with the same ID, this should not happen'

        position = int(found_items[0])
        search_time = time.time() - s

        # Deleting object
        self.delete_via_position(position)
        self.n_objects -= 1
        delete_time = time.time() - s - search_time

        statistics_recalculation_time = 0.0
        if not self.is_always_searched and self.n_objects > 0:
            if self.maintain_statistics:
                self._recalculate_statistics()
            elif self.recalculate_centroid:
                centroid = self._calculate_centroid()
                self.container_statistics['centroid'] = centroid
        statistics_recalculation_time = time.time() - s - search_time - delete_time

        return search_time, delete_time, statistics_recalculation_time, time.time() - s, True

    @override
    def empty(self) -> None:
        self.n_objects = 0
        self.invalidate_cache()

    @override
    def _allocate_memory(self) -> None:
        self.data = empty((self.default_bucket_size, self.dimensionality), dtype=float32)
        self.ids = empty(self.default_bucket_size, dtype=int32)

    def is_full(self) -> bool:
        """Return True if the buffer has reached its capacity."""
        return self.default_bucket_size == self.n_objects

    def get_n_objects(self) -> int:
        """Return the number of objects currently in the buffer."""
        return self.n_objects
