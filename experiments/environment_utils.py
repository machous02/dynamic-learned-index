from __future__ import annotations

import pprint
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from config import ExperimentConfig
from datasets import (
    SUPPORTED_DATASETS,
    ClusteredDataset,
    DataDistribution,
    Dataset,
    DynamicDatasetConfig,
    QueryDistribution,
)
from loguru import logger
from torch import manual_seed

from dli.seed import SEED
from dli.utils import obtain_commit_hash, obtain_dirty_state, obtain_metacentrum_experiment_id, time_fmt

if TYPE_CHECKING:
    from config import ExperimentConfig

    from dli.result import BuildResult, ExperimentSearchResult


def log_build_stats(build_result: BuildResult, inserted_objects: int) -> None:
    """Log build time and insert throughput for the current batch.

    Args:
        build_result: Build statistics returned by the index.
        inserted_objects: Number of objects inserted in this batch.

    """
    logger.info(f'Build time: {time_fmt(build_result.time)}')
    logger.info(
        f'Insert throughput: \
            {inserted_objects if build_result.time == 0 else int(inserted_objects / build_result.time)} IPS'
    )
    logger.info(pprint.pformat(build_result.stats))


def log_search_stats(
    search_results: list[ExperimentSearchResult],
    n_queries: int,
) -> None:
    """Log recall, time and throughput for each search configuration.

    Args:
        search_results: Search results for each search strategy in the current batch.
        n_queries: Number of queries, used to compute QPS.

    """
    for search_result in search_results:
        logger.info(search_result.get_stats())
        logger.info(f'Search throughput: {int(n_queries / search_result.total_search_time)} QPS')


def init_environment(file: str, experiment_dir: Path | None = None) -> tuple[str, bool, str, Path]:
    """Set the random seed, configure logging, and create the experiment output directory.

    Args:
        file: Path of the calling script, used for debug logging.
        experiment_dir: Optional override for the output directory. When ``None``,
            the directory defaults to ``experiments/results/<experiment_id>``.

    Returns:
        ``(commit_hash, dirty_state, experiment_id, experiment_dir)``.

    """
    print('DEBUG: arg helper in', file)

    manual_seed(SEED)

    EXPERIMENTAL_RESULTS_DIR = Path('experiments/results')

    commit_hash, dirty_state = obtain_commit_hash(), obtain_dirty_state()
    experiment_id = (
        f'{obtain_metacentrum_experiment_id()}-{time.strftime("%Y%m%d-%H%M%S")}'
        f'-{commit_hash}{"-dirty" if dirty_state else ""}'
    )
    experiment_dir = experiment_dir or (EXPERIMENTAL_RESULTS_DIR / experiment_id)

    logger.add(experiment_dir / 'experiment.log', backtrace=True, diagnose=True)
    logger.add(
        experiment_dir / 'serialized.log',
        backtrace=True,
        diagnose=True,
        serialize=True,
    )

    return commit_hash, dirty_state, experiment_id, experiment_dir


def log_experiment_info(experiment_id: str, experiment_dir: Path, experiment_config: ExperimentConfig) -> None:
    """Log the experiment ID and config, and save them to log file.

    Args:
        experiment_id: Unique identifier for this experiment run.
        experiment_dir: Experiment directory where results are stored.
        experiment_config: Full experiment configuration.

    """
    logger.info(f'Experiment ID: {experiment_id}')
    logger.info(experiment_config)
    experiment_dir.mkdir(exist_ok=True, parents=True)
    (experiment_dir / 'experiment_id.txt').open('w').writelines([experiment_id])
    (experiment_dir / 'experiment_config.txt').open('w').writelines([pprint.pformat(experiment_config)])


def load_dataset(
    env_yml: dict[str, Any],
    scenario_yml: dict[str, Any],
    ignore_precomputed: bool = False,  # noqa: FBT001 FBT002
    dtype: Literal['f16', 'f32'] = 'f32',
) -> Dataset:
    """Construct and initialise the dataset from environment and scenario configs.

    Args:
        env_yml: Environment configuration (dataset name, path prefix, distribution, etc.).
        scenario_yml: Scenario configuration (batch sizes, ratios, filenames, etc.).
        ignore_precomputed: If True, reload from raw files even when precomputed batches exist.
        dtype: Tensor precision for ``X`` and ``Q``.

    Returns:
        Fully initialised dataset with batches ready for the experiment.

    """
    dataset_path_prefix = Path(env_yml['dataset_path_prefix'])
    dataset_config = SUPPORTED_DATASETS[env_yml['dataset_config']]

    dataset_config = DynamicDatasetConfig(
        dataset_config=dataset_config,
        data_distribution=DataDistribution(env_yml.get('data_distribution', DataDistribution.UNIFORM.value)),
        queries=QueryDistribution(env_yml.get('queries', QueryDistribution.DEFAULT.value)),
        cluster_shuffle_ratio=env_yml.get('cluster_shuffle_ratio', 0.0),
    )

    if env_yml.get('n_clusters') is not None:
        n_clusters = env_yml['n_clusters']
        logger.info(f'Loading clustered dataset with {n_clusters} clusters.')
        dataset = ClusteredDataset(dataset_config, dataset_path_prefix, n_clusters)
    else:
        logger.info('Loading standard dataset.')
        dataset = Dataset(dataset_config, dataset_path_prefix, dtype=dtype)
    dataset.initialize(scenario_yml, env_yml, ignore_precomputed=ignore_precomputed)
    return dataset
