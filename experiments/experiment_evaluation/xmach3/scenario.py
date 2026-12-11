from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import TYPE_CHECKING

from experiments.experiment_evaluation.xmach3.experiment import Experiment

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

DATASET_DISTRIBUTION_ORDER = {
    'uniform': 0,
    'partial_shift': 1,
    'total_shift': 2,
}


class DatasetDistribution(Enum):
    UNIFORM = ('uniform', 'Uniform Distribution', Experiment.is_uniform_distribution)
    PARTIAL_SHIFT = ('partial_shift', 'Partial Distribution Shift', Experiment.is_partial_distribution_shift)
    TOTAL_SHIFT = ('total_shift', 'Distribution Shift', Experiment.is_total_distribution_shift)

    def __init__(self, identifier: str, label: str, selector: Callable[[Experiment], bool]) -> None:
        self.identifier = identifier
        self.label = label
        self.selector = selector


QUERY_DISTRIBUTION_ORDER = {
    'in_distribution': 0,
    'out_of_distribution': 1,
    'default': 2,
}


class QueryDistribution(Enum):
    IN_DISTRIBUTION = ('in_distribution', 'In-Distribution Queries', Experiment.is_in_distribution_queries)
    OUT_OF_DISTRIBUTION = (
        'out_of_distribution',
        'Out-of-Distribution Queries',
        Experiment.is_out_of_distribution_queries,
    )
    DEFAULT = ('default', 'Default Queries', Experiment.is_default_distribution_queries)

    def __init__(self, identifier: str, label: str, selector: Callable[[Experiment], bool]) -> None:
        self.identifier = identifier
        self.label = label
        self.selector = selector


@dataclass(frozen=True)
class Scenario:
    dataset_distribution: DatasetDistribution
    query_distribution: QueryDistribution

    def matches(self, experiment: Experiment) -> bool:
        return self.dataset_distribution.selector(experiment) and self.query_distribution.selector(experiment)

    @property
    def label(self) -> str:
        return f'{self.dataset_distribution.label} — {self.query_distribution.label}'

    @property
    def identifier(self) -> str:
        return f'{self.dataset_distribution.identifier}_{self.query_distribution.identifier}'

    @staticmethod
    def from_string(scenario_str: str) -> Scenario:
        dataset_distribution_id, query_distribution_id = scenario_str.split('_')
        dataset_distribution = DatasetDistribution[dataset_distribution_id.upper()]
        query_distribution = QueryDistribution[query_distribution_id.upper()]
        return Scenario(dataset_distribution, query_distribution)

    def to_txt(self, path: Path) -> None:
        with path.open('w') as f:
            f.write(self.dataset_distribution.identifier + '\n')
            f.write(self.query_distribution.identifier + '\n')

    @staticmethod
    def from_txt(path: Path) -> Scenario:
        with path.open('r') as f:
            dataset_distribution_id = f.readline().strip()
            query_distribution_id = f.readline().strip()

        dataset_distribution = DatasetDistribution[dataset_distribution_id.upper()]
        query_distribution = QueryDistribution[query_distribution_id.upper()]

        return Scenario(dataset_distribution, query_distribution)

    def __lt__(self, other: object) -> bool:
        if not isinstance(other, Scenario):
            return NotImplemented
        return (
            DATASET_DISTRIBUTION_ORDER[self.dataset_distribution.identifier],
            QUERY_DISTRIBUTION_ORDER[self.query_distribution.identifier],
        ) < (
            DATASET_DISTRIBUTION_ORDER[other.dataset_distribution.identifier],
            QUERY_DISTRIBUTION_ORDER[other.query_distribution.identifier],
        )
