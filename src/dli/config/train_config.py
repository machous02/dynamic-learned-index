from __future__ import annotations

import time
from dataclasses import dataclass
from enum import Enum
from typing import TYPE_CHECKING

from torch.optim import Optimizer
from torch.optim.adam import Adam

from dli.learned_index.learned_metric_index import LearnedMetricIndex

if TYPE_CHECKING:
    from torch.optim import Optimizer

    from dli.learned_index.learned_metric_index import LearnedMetricIndex
    from dli.statistic import LevelTrainingStatistics
    from dli.storage.object_container import ObjectContainer


class RetrainStrategy(Enum):
    NO_RETRAIN = 'no_retrain'
    FULL = 'full'
    PARTIAL = 'partial'


EPOCH_RATIO = 0.2


class DefaultRetrainStrategy:
    """Default retrain strategy sets epochs for retraining to 0 which means the old model is reused."""

    def __init__(self) -> None:
        pass

    def get_train_parameters(self, index: LearnedMetricIndex) -> tuple[int, Optimizer]:
        return 0, index.optimizer

    def retrain(self, index: LearnedMetricIndex, buckets: list[ObjectContainer]) -> LevelTrainingStatistics:
        s = time.time()
        epochs, optimizer = self.get_train_parameters(index)
        index.optimizer = optimizer
        prep_time = time.time() - s
        train_stats = index.train(buckets, optimizer, epochs)
        train_stats.model_preparation_time = prep_time
        train_stats.is_retraining = True
        train_stats.total_time = time.time() - s
        return train_stats


class FullRetrainStrategy(DefaultRetrainStrategy):
    """Full retrain strategy keeps the original epochs and reset optimizer."""

    def __init__(self) -> None:
        pass

    def get_train_parameters(self, index: LearnedMetricIndex) -> tuple[int, Optimizer]:
        return index.config.train_config.epochs, Adam(params=index.model.parameters(), lr=index.lr)


class MiniRetrainStrategy(DefaultRetrainStrategy):
    """Mini retrain strategy uses a fraction of the original epochs and original optimizer."""

    def __init__(self) -> None:
        pass

    def get_train_parameters(self, index: LearnedMetricIndex) -> tuple[int, Optimizer]:
        return int(index.config.train_config.epochs * EPOCH_RATIO), index.optimizer


class FullEpochOldOptimizerRetrainStrategy(DefaultRetrainStrategy):
    """Full epoch old optimizer retrain strategy keeps the original epochs and original optimizer."""

    def __init__(self) -> None:
        pass

    def get_train_parameters(self, index: LearnedMetricIndex) -> tuple[int, Optimizer]:
        return index.config.train_config.epochs, index.optimizer


class LessEpochNewOptimizerRetrainStrategy(DefaultRetrainStrategy):
    """Less epoch new optimizer retrain strategy uses a fraction of the original epochs and a new optimizer."""

    def __init__(self) -> None:
        pass

    def get_train_parameters(self, index: LearnedMetricIndex) -> tuple[int, Optimizer]:
        return int(index.config.train_config.epochs * EPOCH_RATIO), Adam(params=index.model.parameters(), lr=index.lr)


class FromScratchRetrainStrategy(DefaultRetrainStrategy):
    """From scratch retrain strategy resets the model and trains with the original epochs and a new optimizer."""

    def __init__(self) -> None:
        pass

    def retrain(self, index: LearnedMetricIndex, buckets: list[ObjectContainer]) -> float:
        s = time.time()
        index.init_model()
        model_prep_time = time.time() - s
        train_stats = index.train(buckets, index.optimizer, index.epochs)
        train_stats.model_preparation_time = model_prep_time
        train_stats.is_retraining = True
        train_stats.total_time = time.time() - s
        return train_stats


SUPPORTED_RETRAIN_STRATEGIES = {
    'full': FullRetrainStrategy,
    'mini': MiniRetrainStrategy,
    'full-epoch-old-optimizer': FullEpochOldOptimizerRetrainStrategy,
    'less-epoch-new-optimizer': LessEpochNewOptimizerRetrainStrategy,
    'default': DefaultRetrainStrategy,
    'scratch': FromScratchRetrainStrategy,
}


@dataclass
class EarlyStoppingConfig:
    patience: int
    validation_split_ratio: float


@dataclass
class TrainConfig:
    retrain_strategy: DefaultRetrainStrategy
    epochs: int
    lr: float
    balance: bool
    early_stopping: EarlyStoppingConfig | None


DEFAULT_TRAIN_CONFIG = TrainConfig(
    retrain_strategy=DefaultRetrainStrategy(),
    epochs=10,
    lr=0.001,
    balance=False,
    early_stopping=None,
)
