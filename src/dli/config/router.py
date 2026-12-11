from dataclasses import dataclass
from typing import Literal

# from typing import Literal
from dli.config.regressor import RegressorConfig
from dli.faiss_facade import DistanceFunction
from dli.regressor import Regressor


@dataclass
class QueryReservoirConfig:
    """Configuration for query reservoir used in the router."""

    capacity: int
    dim: int
    init: Literal['random']


@dataclass
class RouterConfig:
    """Configuration for router used as a learned router in the DLI."""

    k: int
    distance_function: DistanceFunction
    regressor_type: type[Regressor]
    regressor_config: RegressorConfig
    query_reservoir_config: QueryReservoirConfig
    n_candidates: int | None = None
    scratch_percentage_cutoff: float = 0.3
    minimum_training_percentage: float = 0.1
    inserts_to_retrain: int = 1
    deletes_to_retrain: int = 1
    synchronous_training: bool = True
