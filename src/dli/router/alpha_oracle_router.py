from dli.router.alpha_router import AlphaRouter
from dli.router.oracle_router import OracleRouter


class AlphaOracleRouter(OracleRouter, AlphaRouter):
    """A router that is not trained and always calculates the optimal alpha for each query."""
