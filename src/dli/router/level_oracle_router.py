from dli.router.level_router import LevelRouter
from dli.router.oracle_router import OracleRouter


class LevelOracleRouter(OracleRouter, LevelRouter):
    """A router that is trained to predict a score for each level."""
