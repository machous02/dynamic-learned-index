"""Contains implementations of routers that can be used within the Dynamic Learned Index.

@author: Jan Mach; Google Gemini assistant
"""

from dli.router.alpha_oracle_router import AlphaOracleRouter
from dli.router.alpha_router import AlphaRouter
from dli.router.bucket_oracle_router import BucketOracleRouter
from dli.router.bucket_router import BucketRouter
from dli.router.level_oracle_router import LevelOracleRouter
from dli.router.level_router import LevelRouter
from dli.router.oracle_router import OracleRouter
from dli.router.query_reservoir import QueryReservoir
from dli.router.router import Router
from dli.router.training_canceled import TrainingCanceledError

SUPPORTED_ROUTERS = {
    'bucket-router': BucketRouter,
    'level-router': LevelRouter,
    'level-oracle-router': LevelOracleRouter,
    'bucket-oracle-router': BucketOracleRouter,
    'alpha-router': AlphaRouter,
    'alpha-oracle-router': AlphaOracleRouter,
}

__all__ = [
    'SUPPORTED_ROUTERS',
    'AlphaOracleRouter',
    'AlphaRouter',
    'BucketOracleRouter',
    'BucketRouter',
    'LevelRouter',
    'OracleRouter',
    'QueryReservoir',
    'Router',
    'TrainingCanceledError',
]
