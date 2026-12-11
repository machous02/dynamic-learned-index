from dataclasses import dataclass
from pathlib import Path

from cli import DeleteFrom
from datasets import DatasetConfig

from dli.config.dli import DynamicIndexConfig
from dli.config.search import SearchConfig


@dataclass
class ScenarioConfig:
    """Configuration for the batch search experiment."""

    initial_batch: int
    """First batch size for the insertion."""
    delete_batch_ratio: float
    """Batch size for the deletion."""
    n_candidates: int
    """Maximum ncandidates for the search."""
    delete_from: DeleteFrom
    """Method used for deletion"""
    search_configs: list[SearchConfig]
    """List of specific batchs sizes"""
    batch_sizes: list[int]


@dataclass
class ExperimentConfig:
    """Master configuration for the batch search experiment."""

    dataset_path_prefix: Path
    """Path prefix for the dataset on the given execution environment."""
    dataset_config: DatasetConfig
    """Configuration of the dataset."""
    dli_config: DynamicIndexConfig
    """Configuration of the dynamic index."""
    scenario_config: ScenarioConfig

    # Reproducibility
    commit_hash: str
    """Hash of the current commit."""
    dirty_state: bool
    """Whether the repository was in a dirty state."""

    save_per_operation_data: bool = True
    """Whether to save per operation data for the search results."""
