from dataclasses import dataclass
from typing import Literal

from dli.config.bucket_shape import BucketShape
from dli.config.train_config import TrainConfig
from dli.faiss_facade import DistanceFunction


@dataclass
class IndexConfig:
    """Configuration for static indexes used as levels in the DLI."""

    index: int
    n_buckets: int
    bucket_shape: BucketShape
    distance_function: DistanceFunction
    sample_threshold: int
    # Required to automatically determine the number of hidden neurons
    n_training_samples: int
    deletion_method: Literal['oid_to_bucket']
    train_config: TrainConfig
    maintain_statistics: bool = True
    recalculate_centroid: bool = True
    retrain_after_every_insert: bool = False
    # The number of nearest neighbors to store in the cache for each query.
    cache_k: int = 30
