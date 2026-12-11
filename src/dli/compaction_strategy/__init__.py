"""Compaction strategies."""

from dli.compaction_strategy.bentley_saxe import BentleySaxe
from dli.compaction_strategy.leveling import Leveling

SUPPORTED_COMPACTION_STRATEGIES = {
    'bentley-saxe': BentleySaxe,
    'leveling': Leveling,
}
