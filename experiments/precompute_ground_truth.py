from __future__ import annotations

from argparse import ArgumentParser
from pathlib import Path

import torch
from cli import DeleteFrom
from config import ScenarioConfig
from config_utils import _ENVIRONMENT_CONFIG, _EXPERIMENT_CONFIG, load_and_validate_config_data
from datasets import PRECOMPUTED_DATA_ROOT_DIR, Batch, Dataset, write_h5_tensor
from environment_utils import load_dataset
from experiment_utils import compute_ground_truth
from loguru import logger
from torch import Tensor

from dli.faiss_facade import DistanceFunction

""" Helper script for precomputing batches for a given scenario.
    Arguments specify the scenario and environment (dataset) to use.

    Script then uses the same code as the experiment framework to
    go through the specified number of batches, storing the indices of
    vectors to be inserted, deleted and ground truth for queries.

    The data is stored in the PRECOMPUTED_DATA_ROOT_DIR directory,
    in a subdirectory identified by the scenario and environment configs.
    The actual experiment framework the searches for the subdirectory
    corresponding to the current scenario and environment, and using the
    stored indices if they exist. Otherwise it falls back to computing
    everything from scratch."""

# Number of nearest neighbors to compute for ground truth.
# Should be >= the largest k used in experiments, to ensure recall is calculated correctly.
K_PARAM = 100


def init_dataset_and_scenario(scenario_config_path: str, env_config_path: str) -> tuple[Dataset, ScenarioConfig]:
    env_yml = load_and_validate_config_data(_ENVIRONMENT_CONFIG, env_config_path)

    scenario_yml = load_and_validate_config_data(_EXPERIMENT_CONFIG, scenario_config_path)
    dataset = load_dataset(env_yml, scenario_yml, ignore_precomputed=True)

    initial_batch_size = dataset.initial_batch.X.size(0) if dataset.initial_batch is not None else 0
    batch_sizes = [batch.X.size(0) for batch in dataset.batches]
    scenario_config = ScenarioConfig(
        n_candidates=0,
        delete_from=DeleteFrom(scenario_yml['delete_from']),
        initial_batch=initial_batch_size,
        delete_batch_ratio=float(scenario_yml['delete_ratio']),
        batch_sizes=batch_sizes,
        search_configs=[],
    )

    return dataset, scenario_config


def add_new_data(
    batch: Batch,
    current_X: Tensor | None,
    current_I: Tensor | None,
    target_root_dir: Path,
) -> tuple[Tensor, Tensor]:
    new_batch_X, new_batch_I = batch.X, batch.I

    batch_dir = target_root_dir / f'batch_{batch.index}'
    write_h5_tensor(batch_dir / 'insert_X.h5', 'emb', new_batch_X)
    write_h5_tensor(batch_dir / 'insert_I.h5', 'idx', new_batch_I)

    if current_X is not None and current_I is not None:
        new_batch_X = torch.cat((current_X, new_batch_X), dim=0)
        new_batch_I = torch.cat((current_I, new_batch_I), dim=0)

    logger.info(f'Added new batch {batch.index} with {len(batch.X)} objects. Total objects so far: {len(new_batch_X)}.')
    logger.info(f'Wrote new batch data into {batch_dir / "insert_X.h5"} and {batch_dir / "insert_I.h5"}.')
    return new_batch_X, new_batch_I


def delete_data(
    X: Tensor, I: Tensor, scenario: ScenarioConfig, batch: Batch, target_root_dir: Path
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    delete_size = int(scenario.delete_batch_ratio * batch.X.size(0))
    assert len(X) >= delete_size, f'Cannot delete {delete_size} objects from {len(X)} available objects.'
    assert len(X) == len(I), 'X and I must have the same length.'

    to_be_deleted: Tensor | list[int] | None = None
    if scenario.delete_from == DeleteFrom.NEWEST:
        to_be_deleted = torch.arange(X.size(0) - delete_size, X.size(0))
    elif scenario.delete_from == DeleteFrom.OLDEST:
        to_be_deleted = torch.arange(delete_size)
    elif scenario.delete_from == DeleteFrom.RANDOM:
        to_be_deleted = torch.randperm(X.size(0))[:delete_size]

    # Create a mask to keep only the elements not in random_indices
    mask = torch.ones(X.size(0), dtype=torch.bool)
    mask[to_be_deleted] = False
    # Apply the mask to both tensors
    I_to_delete = I[~mask]
    X_to_delete = X[~mask]

    X = X[mask]
    I = I[mask]

    batch_dir = target_root_dir / f'batch_{batch.index}'
    write_h5_tensor(batch_dir / 'delete_I.h5', 'idx', I_to_delete)
    logger.info(
        f'Deleted {len(I_to_delete)} objects from batch {batch.index}. \
            Wrote deleted indices into {batch_dir / "delete_I.h5"}. Total objects remaining: {len(X)}.'
    )
    return X, I, X_to_delete, I_to_delete


def precompute_ground_truth(scenario_config_path: str, env_config_path: str) -> None:
    dataset, scenario_config = init_dataset_and_scenario(scenario_config_path, env_config_path)
    target_root_dir = Path(PRECOMPUTED_DATA_ROOT_DIR) / scenario_config_path / env_config_path
    target_root_dir.mkdir(parents=True, exist_ok=True)

    logger.add(target_root_dir / 'computation.log', backtrace=True, diagnose=True)
    logger.add(
        target_root_dir / 'serialized.log',
        backtrace=True,
        diagnose=True,
        serialize=True,
    )
    logger.info(
        f'Initialized dataset and scenario with config {scenario_config_path} \
            and {env_config_path}. Starting precomputation of ground truth.'
    )

    inserted_I: Tensor | None = None
    inserted_X: Tensor | None = None

    if dataset.initial_batch is not None:
        batch = dataset.initial_batch
        inserted_X, inserted_I = add_new_data(
            batch,
            inserted_X,
            inserted_I,
            target_root_dir,
        )
        empty_tensor = torch.empty()
        write_h5_tensor(target_root_dir / f'batch_{batch.index}' / 'delete_I.h5', 'idx', empty_tensor)

        Q = batch.Q
        write_h5_tensor(target_root_dir / f'batch_{batch.index}' / 'Q.h5', 'emb', Q)
        logger.info(f'Wrote queries for batch {batch.index} into {target_root_dir / f"batch_{batch.index} / Q.h5"}')
        logger.info(
            f'Computing ground truth for initial batch {batch.index} \
                with {len(inserted_X)} objects and {len(Q)} queries.'
        )
        _, GT_I = compute_ground_truth(inserted_X, inserted_I, Q, DistanceFunction.INNER_PRODUCT, K_PARAM)
        write_h5_tensor(target_root_dir / f'batch_{batch.index}' / 'GT_I.h5', 'knn', GT_I)

        logger.info(
            f'Finished computing ground truth for initial batch {batch.index}, \
                wrote into {target_root_dir / f"batch_{batch.index}" / "GT_I.h5"}.'
        )

    for batch in dataset.batches:
        inserted_X, inserted_I = add_new_data(
            batch,
            inserted_X,
            inserted_I,
            target_root_dir,
        )
        (
            inserted_X,
            inserted_I,
            _,
            _,
        ) = delete_data(inserted_X, inserted_I, scenario_config, batch, target_root_dir)

        Q = batch.Q
        write_h5_tensor(target_root_dir / f'batch_{batch.index}' / 'Q.h5', 'emb', Q)
        logger.info(f'Wrote queries for batch {batch.index} into {target_root_dir / f"batch_{batch.index} / Q.h5"}')
        logger.info(
            f'Computing ground truth for batch {batch.index} with {len(inserted_X)} objects and {len(Q)} queries.'
        )
        _, GT_I = compute_ground_truth(inserted_X, inserted_I, Q, DistanceFunction.INNER_PRODUCT, K_PARAM)
        logger.info(
            f'Finished computing ground truth for batch {batch.index}, \
            writing into {target_root_dir / f"batch_{batch.index}" / "GT_I.h5"}.'
        )
        write_h5_tensor(target_root_dir / f'batch_{batch.index}' / 'GT_I.h5', 'knn', GT_I)


if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument(
        '--scenario_config_name',
        type=str,
        required=True,
        help=(
            'Name of the scenario configuration file, see experiments/configs/experiment-scenario. '
            'Do not include the .yml extension.'
        ),
    )
    parser.add_argument(
        '--env_config_name',
        type=str,
        required=True,
        help=(
            'Name of the environment configuration file, see experiments/configs/environment. '
            'Do not include the .yml extension.'
        ),
        default='metacentrum',
    )
    args = parser.parse_args()
    precompute_ground_truth(args.scenario_config_name, args.env_config_name)
