"""Contains implementations of loss functions that can be used in the regressor.

@author: Jan Mach; Google Gemini assistant
"""

from torch.nn import MarginRankingLoss, MSELoss

from dli.loss_functions.lambda_loss import LambdaLoss
from dli.loss_functions.list_net import ListNetLoss
from dli.loss_functions.neural_ndcg_loss import NeuralNDCGLoss

SUPPORTED_LOSS_FUNCTIONS = {
    'MSE': MSELoss,
    'MarginRanking': MarginRankingLoss,
    'NeuralNDCG': NeuralNDCGLoss,
    'ListNet': ListNetLoss,
    'LambdaLoss': LambdaLoss,
}

__all__ = [
    'SUPPORTED_LOSS_FUNCTIONS',
    'LambdaLoss',
    'ListNetLoss',
    'MSELoss',
    'MarginRankingLoss',
    'NeuralNDCGLoss',
]
