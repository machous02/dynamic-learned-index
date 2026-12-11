"""Contains implementations of regressors that can be used with routers.

@author: Jan Mach; Google Gemini assistant
"""

from dli.regressor.gbdt_hurdle_regressor import GBDTHurdleRegressor
from dli.regressor.gbdt_nonzero_reranker import GBDTNonZeroReranker
from dli.regressor.gbdt_regressor import GBDTRegressor
from dli.regressor.mlp_regressor import MLPRegressor
from dli.regressor.regressor import Regressor
from dli.regressor.residual_mlp_regressor import ResidualMLPRegressor

SUPPORTED_REGRESSORS = {
    'MLP': MLPRegressor,
    'Residual-MLP': ResidualMLPRegressor,
    'GBDT': GBDTRegressor,
    'GBDT-Hurdle': GBDTHurdleRegressor,
    'GBDT-NonZero-Reranker': GBDTNonZeroReranker,
}

__all__ = [
    'SUPPORTED_REGRESSORS',
    'GBDTHurdleRegressor',
    'GBDTNonZeroReranker',
    'GBDTRegressor',
    'MLPRegressor',
    'Regressor',
    'ResidualMLPRegressor',
]
