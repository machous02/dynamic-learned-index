from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    from dli.config.router import RouterConfig
    from dli.config.train_config import TrainConfig

if TYPE_CHECKING:
    from dli.compaction_strategy.compaction_strategy import CompactionStrategy, RebuildStrategy
    from dli.config.bucket_shape import BucketShape
    from dli.faiss_facade import DistanceFunction
    from dli.learned_index import LearnedIndex
    from dli.router import Router

SUPPORTED_DELETION_METHODS = {
    'oid_to_bucket': 'oid_to_bucket',
}


@dataclass
class DynamicIndexConfig:
    """Base configuration for indexes to work with the experiment framework."""

    distance_function: DistanceFunction
    search_strategies: list[str]
    bucket_shape: BucketShape  # for non DLI index, only vector dimensionality is used


@dataclass
class DLIConfig(DynamicIndexConfig):
    """Configuration for Dynamic Learned Index."""

    index_class: type[LearnedIndex]
    arity: int
    sample_threshold: int
    compaction_strategy: CompactionStrategy
    deletion_method: Literal['oid_to_bucket']
    rebuild_strategy: RebuildStrategy
    train_config: TrainConfig
    num_threads: int
    buffer_size: int | None = None
    router_type: type[Router] | None = None
    router_config: RouterConfig | None = None
    maintain_statistics: bool = True
    always_search_buffer: bool = False
    recalculate_centroid: bool = True
    cache_k: int = 30
    retrain_after_every_insert: bool = False
