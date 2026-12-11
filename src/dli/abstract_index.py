from abc import ABC, abstractmethod
from typing import Any

from torch import Tensor

from dli.config.search import SearchConfig
from dli.faiss_facade import DistanceFunction
from dli.result import BuildResult, ExperimentSearchResult
from dli.utils import measure_memory_usage, measure_runtime

"""
    Wrapper class for dynamic indexes. Used for functionality needed by
    the experiment framework.
"""


class AbstractDynamicIndex(ABC):
    @abstractmethod
    @measure_runtime
    @measure_memory_usage
    def insert_objects_sequentially(self, X: Tensor, I: Tensor) -> BuildResult:
        """Insert objects one by one into the index.

        Args:
            X (Tensor): objects to be inserted, shape (n_objects, dim)
            I (Tensor): indices of the objects to be inserted, shape (n_objects,)

        Returns:
            BuildResult: statistics of the build process

        """
        raise NotImplementedError

    @abstractmethod
    @measure_runtime
    def delete_objects_sequentially(self, OIDs: list[int]) -> BuildResult:
        """Delete objects one by one from the index.

        Args:
            OIDs (list[int]): list of global object IDs to be deleted

        """
        raise NotImplementedError

    @abstractmethod
    @measure_runtime
    def search(
        self,
        config: SearchConfig,
        Q: Tensor,
        GT: Tensor,
    ) -> ExperimentSearchResult:
        """Perform ANN search on the index.

        The Ground Truth (GT) is only used for calculating recall in experiments,
        it is not used by the index itself. Setting it to empty tensor for each
        query will result in recall 0 in all statistics, but will not affect the
        search process otherwise.

        Args:
            config (SearchConfig): configuration for the search - only valid for Dynamic Learned Index
            Q (Tensor): queries, shape (n_queries, dim)
            GT (Tensor): ground truth indices, shape (n_queries, k) - used for recall calculation in experiments

        Returns:
            ExperimentSearchResult: statistics of the search process

        """
        raise NotImplementedError

    @abstractmethod
    def find_position(self, oids: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """Find the locations for the given OIDs.

        Args:
            oids: Global object IDs to find, shape ``(n,)``.

        Returns:
            A tuple containing:
            - Levels of shape ``(n,)`` indicating the level each vector was found in.
            - Bucket indices of shape ``(n,)`` indicating the bucket each vector was found in.
            - Number of objects in the bucket of shape ``(n,)``.

        """
        raise NotImplementedError

    @abstractmethod
    def get_n_objects(self) -> int:
        """Return the total number of objects in the index."""
        raise NotImplementedError

    @abstractmethod
    def get_n_buckets(self) -> int:
        """Return the total number of buckets in the index."""
        raise NotImplementedError

    @abstractmethod
    def get_n_levels(self) -> int:
        """Return the total number of levels in the index."""
        raise NotImplementedError

    @abstractmethod
    def print_stats(self) -> None:
        """Print statistics of the index."""
        raise NotImplementedError

    @abstractmethod
    def collect_stats(self) -> dict[str, Any]:
        """Collect statistics of the index."""
        raise NotImplementedError

    @abstractmethod
    def measure_total_allocated_memory(self) -> int:
        """Return the total allocated memory of models and buckets in bytes."""
        raise NotImplementedError

    @abstractmethod
    def get_distance_function(self) -> DistanceFunction:
        """Return the distance function used by the index."""
        raise NotImplementedError
