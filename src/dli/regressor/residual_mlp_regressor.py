from typing import override

import numpy as np
import torch
from torch import Tensor
from torch.nn import Parameter

from dli.config import RegressorConfig
from dli.regressor.mlp_regressor import MLPRegressor
from dli.router import Router


class ResidualMLPRegressor(MLPRegressor):
    """A multi-layer perceptron regressor initialized to mimic the Model Driven Normalized search strategy."""

    def __init__(self, config: RegressorConfig, router: Router) -> None:
        super().__init__(config, router)

        self._init_model()

    # ==================================================================
    # ============================== INIT ==============================
    # ==================================================================

    def _init_linear(self) -> None:
        """Initialize the linear model parameters and optimizer."""
        require_grad = self.frozen not in ['all', 'linear']
        # The Log-Linear Path (MDN_SS)
        # log(Score_MDN) = 1.0 * log(P) + log(arity) * level
        self.w_prob = Parameter(torch.tensor(1.0), requires_grad=require_grad)
        self.w_level = Parameter(torch.tensor(np.log(self.arity)), requires_grad=require_grad)
        self.bias = Parameter(torch.tensor(0.0), requires_grad=require_grad)

    def _init_model(self) -> None:
        """Initialize the model parameters and optimizer."""
        self._init_linear()
        super()._init_model()  # Initialize MLP and optimizer

    # ==================================================================
    # ============================ SHARED ==============================
    # ==================================================================

    @override
    def forward(self, features: dict[str, Tensor]) -> Tensor:
        """Perform a forward pass of the model and return the predicted scores.

        Args:
            features: A dictionary of feature tensors of shape (batch_size,).

        Returns:
            The predicted scores for each bucket. Shape (batch_size,).

        """
        return self._forward_linear(features) + super().forward(features)  # Combine linear and MLP predictions

    def _forward_linear(self, features: dict[str, Tensor]) -> Tensor:
        """Perform a forward pass through the linear path.

        Args:
            features: A dictionary of feature tensors of shape (batch_size,).

        Returns:
            The predicted scores from the linear path. Shape (batch_size,).

        """
        log_probs = features['log_probability']
        level_indices = features['level_index']
        return self.w_prob * log_probs + self.w_level * level_indices + self.bias
