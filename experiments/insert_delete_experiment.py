from __future__ import annotations

from experiment_utils import (
    batch_search,
    build_dli_from_yml,
)

""" Main entry point for the dynamic experiments using Dynamic Learned Index"""

if __name__ == '__main__':
    batch_search(__file__, build_dli_from_yml)
