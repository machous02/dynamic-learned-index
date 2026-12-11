from __future__ import annotations

import time
from typing import Literal, final, override

from torch import Tensor, cat, empty, float32, int32, where

from dli.faiss_facade import DistanceFunction
from dli.storage.object_container import ObjectContainer


@final
class Bucket(ObjectContainer):
    """A bucket that dynamically expands its capacity."""

    def __init__(  # noqa: PLR0913
        self,
        bucket_shape: tuple[int, int],
        deletion_method: Literal['oid_to_bucket'],
        level_index: int,
        idx: int,
        *,
        cache_k: int = 30,
        maintain_statistics: bool = True,
        recalculate_centroid: bool = True,
        distance_function: DistanceFunction = DistanceFunction.INNER_PRODUCT,
    ) -> None:
        """Initialise an empty bucket.

        Args:
            bucket_shape: ``(capacity, dimensionality)`` - capacity is not enforced.
            deletion_method: Strategy used to locate objects for deletion.
            level_index: 0-based index of the level this bucket belongs to.
            idx: Position of this bucket within its level.
            cache_k: Number of nearest neighbors to store in the cache.
            maintain_statistics: Whether to maintain statistics about the bucket's contents.
            recalculate_centroid: Whether to recalculate the centroid when statistics are not maintained.
            distance_function: Distance function used for maintaining statistics.

        """
        super().__init__(
            bucket_shape,
            cache_k=cache_k,
            maintain_statistics=maintain_statistics,
            recalculate_centroid=recalculate_centroid,
            distance_function=distance_function,
        )
        self.deletion_method = deletion_method
        self.level = level_index
        self.idx = idx

    @override
    def insert(self, X: Tensor, I: int | Tensor, *, skip_statistics: bool = False) -> tuple[float, float]:
        if len(X) == 0:
            return 0.0, 0.0

        assert type(I) is Tensor, 'I must be a Tensor'
        assert len(X) == len(I), 'X and I must have the same length'

        s = time.time()

        start, stop = self.get_n_objects(), self.get_n_objects() + len(X)

        self._resize(len(X))

        self.data[start:stop] = X
        self.ids[start:stop] = I

        statistics_recalculation_start = time.time()
        if not skip_statistics:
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

        # Locating the object
        if self.get_n_objects() == 0:  # Empty bucket
            return time.time() - s, 0.0, 0.0, 0.0, False

        found_items = where(self.ids == oid)[0]
        if len(found_items) == 0:
            return 0.0, 0.0, 0.0, 0.0, False

        assert len(found_items) == 1, 'Found multiple items with the same ID, this should not happen'

        position = int(found_items[0])
        search_time = time.time() - s

        # Deleting the object
        self.delete_via_position(position)
        self.data = self.data[:-1]
        self.ids = self.ids[:-1]
        delete_time = time.time() - s - search_time

        if self.maintain_statistics and self.get_n_objects() > 0:
            self._recalculate_statistics()
        elif self.recalculate_centroid and self.get_n_objects() > 0:
            centroid = self._calculate_centroid()
            self.container_statistics['centroid'] = centroid
        statistics_recalculation_time = time.time() - s - search_time - delete_time

        return search_time, delete_time, statistics_recalculation_time, time.time() - s, True

    @override
    def empty(self) -> None:
        del self.data, self.ids
        self.data = empty((0, self.dimensionality), dtype=float32)
        self.ids = empty(0, dtype=int32)
        self.invalidate_cache()

    @override
    def _allocate_memory(self) -> None:
        self.data = empty((0, self.dimensionality), dtype=float32)
        self.ids = empty(0, dtype=int32)

    def _resize(self, n_objects: int) -> None:
        """Extend the bucket's storage by ``n_objects`` additional slots.

        Args:
            n_objects: Number of new slots to append.

        """
        self.data = cat(
            (
                self.data,
                empty((n_objects, self.dimensionality), dtype=float32),
            ),
        )
        self.ids = cat(
            (
                self.ids,
                empty(n_objects, dtype=int32),
            ),
        )

    def get_n_objects(self) -> int:
        """Return the number of objects stored in the bucket."""
        return len(self.data)
