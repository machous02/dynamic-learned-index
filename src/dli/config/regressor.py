from dataclasses import dataclass
from typing import Literal

from torch.nn.modules.loss import _Loss

from dli.config.train_config import TrainConfig


@dataclass
class RegressorConfig:
    """Configuration for a regressor used in a router."""

    arity: int
    used_features: list[str]
    hidden_layers: list[int]
    train_config: TrainConfig
    loss_fn: type[_Loss]
    loss_fn_params: dict[str, int | float | bool | str]
    scale: Literal['features', 'labels', 'both', 'none'] = 'features'
    frozen: Literal['none', 'linear', 'mlp', 'all'] = 'none'
