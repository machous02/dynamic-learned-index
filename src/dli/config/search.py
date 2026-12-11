from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from dli.search_strategy import SearchStrategy


@dataclass
class SearchConfig:
    """Configuration with parameters for the index search operation."""

    search_strategy: type[SearchStrategy]
    k: int
    n_candidates: int
    python_max_workers: int | None
    faiss_max_threads: int | None
    verbose: bool
    ef_search: int | None
    alpha: float | None
    precompute_query_features: bool
    recall_target: float | None

    @property
    def neighbor_count_target(self) -> float | None:
        if self.recall_target is not None:
            return self.recall_target * self.k
        return None

    def __post_init__(self) -> None:
        assert self.k > 0
        assert self.n_candidates > 0

        if self.ef_search is not None:
            assert self.ef_search > self.k, 'ef_search must be greater than k'

    def __str__(self) -> str:
        return f'SearchConfig(strategy={self.search_strategy.__name__}, k={self.k}, n_candidates={self.n_candidates})'
