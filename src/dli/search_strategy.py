from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass


def dfs_recursive(
    level: int,
    n_levels: int,
    arity: int,
    labels: list[list[int]],
    bucket_indices: list[tuple[int, int]],
    counter: int,
    *,
    bottom_up: bool,
) -> int:
    if level == n_levels - 1:
        counter += 1
        bucket_indices.append((level, len(labels[level])))
        labels[level].append(counter)
        return counter

    if not bottom_up:
        counter += 1
        bucket_indices.append((level, len(labels[level])))
        labels[level].append(counter)

    for i in range(arity):
        counter = dfs_recursive(
            level + 1,
            n_levels,
            arity,
            labels,
            bucket_indices,
            counter,
            bottom_up=bottom_up,
        )
        if bottom_up and i == 0:
            counter += 1
            bucket_indices.append((level, len(labels[level])))
            labels[level].append(counter)
    return counter


def label_via_dfs(
    n_levels: int,
    arity: int,
    bottom_up: bool,  # noqa: FBT001
) -> list[tuple[int, int]]:
    """Create labels based on DFS traversal.

    If the bottom_up flag is true, the labels are created in post-order, otherwise they are pre-order.
    """
    labels: list[list[int]] = [[] for _ in range(n_levels)]
    bucket_indices: list[tuple[int, int]] = []
    counter = 0
    dfs_recursive(0, n_levels, arity, labels, bucket_indices, counter, bottom_up=bottom_up)

    return bucket_indices


@dataclass
class SearchStrategy(ABC):
    arity: int
    n_levels: int

    @abstractmethod
    def get_bucket_indices(self) -> list[tuple[int, int]]:
        raise NotImplementedError


@dataclass
class KNNSearchStrategy(SearchStrategy):
    def __post_init__(self):
        # Bucket order of traversal in format (level_index, bucket_index)
        self.bucket_indices: list[tuple[int, int]] = label_via_dfs(self.n_levels, self.arity, False)

    def get_bucket_indices(self) -> list[tuple[int, int]]:
        return self.bucket_indices


KNNSearchStrategy.__name__ = 'KNN_SS'


@dataclass
class ModelDrivenSearchStrategy(SearchStrategy):
    def determine_level_nprobe(self, level: int, overall_nprobe: int) -> int:
        # ! Implemented in the search_model_driven method of the DynamicLearnedIndex class.
        raise NotImplementedError


ModelDrivenSearchStrategy.__name__ = 'MD_SS'


@dataclass
class ModelDrivenNormalizedSearchStrategy(SearchStrategy):
    def determine_level_nprobe(self, level: int, overall_nprobe: int) -> int:
        # ! Implemented in the search_model_driven_normalized method of the DynamicLearnedIndex class.
        raise NotImplementedError


ModelDrivenNormalizedSearchStrategy.__name__ = 'MDN_SS'


@dataclass
class BucketRouterDrivenSearchStrategy(SearchStrategy):
    def determine_level_nprobe(self, level: int, overall_nprobe: int) -> int:
        # ! Implemented in the search_router_driven method of the DynamicLearnedIndex class.
        raise NotImplementedError


BucketRouterDrivenSearchStrategy.__name__ = 'BRD_SS'


@dataclass
class LevelRouterDrivenSearchStrategy(SearchStrategy):
    def determine_level_nprobe(self, level: int, overall_nprobe: int) -> int:
        # ! Implemented in the search_router_driven method of the DynamicLearnedIndex class.
        raise NotImplementedError


LevelRouterDrivenSearchStrategy.__name__ = 'LRD_SS'


@dataclass
class ModelSimilarityDrivenSearchStrategy(SearchStrategy):
    def determine_level_nprobe(self, level: int, overall_nprobe: int) -> int:
        # ! Implemented in the search_model_distance_driven method of the DynamicLearnedIndex class.
        raise NotImplementedError


ModelSimilarityDrivenSearchStrategy.__name__ = 'MSD_SS'


@dataclass
class AutoModelSimilarityDrivenSearchStrategy(SearchStrategy):
    def determine_level_nprobe(self, level: int, overall_nprobe: int) -> int:
        # ! Implemented in the search_model_distance_driven method of the DynamicLearnedIndex class.
        raise NotImplementedError


AutoModelSimilarityDrivenSearchStrategy.__name__ = 'AMSD_SS'


""" Dummy class for external indexes to be compatible with the experiment framework."""


@dataclass
class DefaultSearchStrategy(SearchStrategy):
    def __init__(self) -> None:
        super().__init__(arity=0, n_levels=0)

    def get_bucket_indices(self) -> list[tuple[int, int]]:
        return []


SUPPORTED_SEARCH_STRATEGIES = {
    'knn': KNNSearchStrategy,
    'model-driven': ModelDrivenSearchStrategy,
    'model-driven-normalized': ModelDrivenNormalizedSearchStrategy,
    'bucket-router-driven': BucketRouterDrivenSearchStrategy,
    'level-router-driven': LevelRouterDrivenSearchStrategy,
    'model-similarity-driven': ModelSimilarityDrivenSearchStrategy,
    'auto-model-similarity-driven': AutoModelSimilarityDrivenSearchStrategy,
    'default': DefaultSearchStrategy,
}

if __name__ == '__main__':
    arity = 3
    n_levels = 3
    nprobe = 5

    print(label_via_dfs(n_levels, arity, False))

    print(f'{nprobe=}')
    for level in range(n_levels):
        print(f'{KNNSearchStrategy(arity, n_levels).determine_level_nprobe(level, nprobe)=}')
