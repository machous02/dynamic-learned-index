from dli.router.bucket_router import BucketRouter
from dli.router.oracle_router import OracleRouter


class BucketOracleRouter(OracleRouter, BucketRouter):
    """A router that is not trained and always returns the same score for each bucket."""
