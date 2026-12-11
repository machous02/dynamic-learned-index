from __future__ import annotations

import functools
import math
import re
import time
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, ParamSpec, TypeVar

import h5py  # type: ignore
import torch
from loguru import logger
from torch import Tensor, float16, float32, from_numpy, int32

if TYPE_CHECKING:
    from collections.abc import Callable

"""Module for loading and managing datasets with different distributions
and configurations for dynamic learned index experiments."""


Param = ParamSpec('Param')
ReturnType = TypeVar('ReturnType')

MIN_QUERY_SIZE = 1000
DEFAULT_QUERY_SIZE = 10_000
MAX_QUERY_SIZE = 10_000

PRECOMPUTED_DATA_ROOT_DIR = 'data/precomputed_batches'  # Path to precomputed batches, set to empty string to disable


def measure_runtime[**Param, ReturnType](
    func: Callable[Param, ReturnType],
) -> Callable[Param, ReturnType]:
    """Measure and log the runtime of a function.

    Args:
        func: Function to measure

    Returns:
        Wrapped function that logs runtime

    """

    @functools.wraps(func)
    def wrapper_measure_runtime(*args: Param.args, **kwargs: Param.kwargs) -> ReturnType:
        start = time.perf_counter()  # More precise than time.time()
        result = func(*args, **kwargs)
        duration = time.perf_counter() - start

        logger.debug(f'Execution of {func.__name__} took {duration:.5f}s.')

        return result

    return wrapper_measure_runtime


SUPPORTED_CLUSTERING = [10, 100]


class DataDistribution(Enum):
    """How vectors are distributed across insert batches."""

    UNIFORM = 'uniform'
    """Vectors have uniform distribution across batches."""
    CLUSTERED = 'clustered'
    """Each batch is a distinct cluster."""
    DISTRIBUTION_SHIFT = 'distribution_shift'
    """Data is cluster-ordered but batches have equal sizes."""


class QueryDistribution(Enum):
    """Source of query vectors used during search evaluation."""

    IN_D = 'in-distribution'
    """Queries are sampled from the dataset and excluded from insert batches."""
    OOD = 'out-of-distribution'
    """A cluster is withheld from the dataset and used as queries."""
    DEFAULT = 'default'
    """Queries are loaded from the stored query file."""


DISTRIBUTION_SHIFT_FOLDER = Path('distribution_shift')


@dataclass
class DatasetConfig:
    identifier: str
    """Identifier of the dataset."""
    size: int
    """Number of objects in the dataset."""
    X: Path
    """Path to the dataset."""
    Q: Path
    """Path to the queries."""
    GT: Path
    """Path to the ground truth."""
    dimensionality: int
    """Dimensionality of the dataset."""
    distance_function: str
    """Type of loaded dataset"""
    dtype: Literal['f16', 'f32'] = 'f32'


SUPPORTED_DATASETS = {
    '100K': DatasetConfig(
        '100K',
        100_000,
        Path('laion2B-en-clip768v2-n=100K.h5'),
        Path('public-queries-10k-clip768v2.h5'),
        Path('laion2B-en-public-gold-standard-v2-100K.h5'),
        768,
        'inner-product',
    ),
    '300K': DatasetConfig(
        '300K',
        300_000,
        Path('laion2B-en-clip768v2-n=300K.h5'),
        Path('public-queries-2024-laion2B-en-clip768v2-n=10k.h5'),
        Path('gold-standard-dbsize=300K--public-queries-2024-laion2B-en-clip768v2-n=10k.h5'),
        768,
        'inner-product',
    ),
    '10M': DatasetConfig(
        '10M',
        10_000_000,
        Path('laion2B-en-clip768v2-n=10M.h5'),
        Path('public-queries-2024-laion2B-en-clip768v2-n=10k.h5'),
        Path('gold-standard-dbsize=10M--public-queries-2024-laion2B-en-clip768v2-n=10k.h5'),
        768,
        'inner-product',
    ),
    '100M': DatasetConfig(
        '100M',
        100_000_000,
        Path('laion2B-en-clip768v2-n=100M.h5'),
        Path('public-queries-2024-laion2B-en-clip768v2-n=10k.h5'),
        Path('gold-standard-dbsize=100M--public-queries-2024-laion2B-en-clip768v2-n=10k.h5'),
        768,
        'inner-product',
    ),
    'DEEP1B_10M': DatasetConfig(
        'DEEP1B_10M',
        10_000_000,
        Path('deep10M_base.h5'),
        Path('deep10M_queries.h5'),
        Path('deep10M_gt.h5'),
        96,
        'L2',
    ),
    'VIBE_LLAMA': DatasetConfig(
        'VIBE_LLAMA',
        250_000,
        Path('llama_base.h5'),
        Path('llama_queries.h5'),
        Path('llama_gt.h5'),
        128,
        'inner-product',
    ),
    'VIBE_IMAGENET': DatasetConfig(
        'VIBE_IMAGENET',
        1_200_000,
        Path('imagenet_base.h5'),
        Path('imagenet_queries.h5'),
        Path('imagenet_gt.h5'),
        640,
        'inner-product',
    ),
}


@dataclass
class DynamicDatasetConfig:
    """Combined configuration for a dynamic dataset experiment."""

    dataset_config: DatasetConfig
    data_distribution: DataDistribution
    queries: QueryDistribution
    cluster_shuffle_ratio: float


@dataclass
class Batch:
    """A single insert/search batch within a dynamic experiment."""

    X: Tensor
    """Insert vectors."""
    I: Tensor
    """Global object IDs for the insert vectors."""
    delete_I: Tensor | None  # noqa: N815
    """IDs of objects to delete in this batch,
    if None, they are computed ad-hoc."""
    Q: Tensor
    """Query vectors for search evaluation."""
    GT: Tensor | None
    """Ground truth neighbour indices for the queries,
    if None and Q is not None, they are computed ad-hoc."""
    index: int
    """Number of the batch in the experiment sequence."""


class Dataset:
    """Dataset wrapper that loads, batches, and provides access to experiment data."""

    def __init__(
        self,
        config: DynamicDatasetConfig,
        path_prefix: Path,
        dtype: Literal['f16', 'f32'] = 'f32',
    ):
        """Initialise the dataset container without loading data from disk.

        Args:
            config: Dataset and distribution configuration.
            path_prefix: Root directory where the dataset files are stored.
            dtype: Tensor precision for ``X`` and ``Q``.

        """
        self.config = config
        self.config.dataset_config.dtype = dtype
        self.path_prefix = path_prefix
        self.X_path = config.dataset_config.X
        self.Q_path = config.dataset_config.Q
        self.GT_path = config.dataset_config.GT
        self.X: Tensor
        self.Q: Tensor
        self.GT: Tensor
        self.I: Tensor
        self.initial_batch: Batch | None
        self.batches: list[Batch] = []
        self.q_distribution = config.queries
        self.data_distribution = config.data_distribution
        self.n_queries = None
        self.dtype = dtype

    def initialize(
        self,
        scenario_yml: dict[str, Any],
        env_yml: dict[str, Any],
        ignore_precomputed: bool = False,  # noqa: FBT001 FBT002
    ) -> None:
        """Load data and partition it into batches according to the scenario config.

        Uses precomputed batches from disk when available, unless ``ignore_precomputed`` is set.

        Args:
            scenario_yml: Scenario configuration
            env_yml: Environment configuration.
            ignore_precomputed: If True, always reload from raw files even if precomputed batches exist.

        """
        modified_env_yml_filename = re.sub(r'-alpha-\d+', '', env_yml['filename'])
        modified_scenario_yml_filename = re.sub(r'-alpha-\d+', '', scenario_yml['filename'])
        precomputed_dir = Path(PRECOMPUTED_DATA_ROOT_DIR) / modified_scenario_yml_filename / modified_env_yml_filename

        logger.info(f'Checking for precomputed batches in {precomputed_dir}')
        logger.info(f'Ignore precomputed batches: {ignore_precomputed}')

        if Path.exists(precomputed_dir) and not ignore_precomputed:
            return self._initialize_from_precomputed(precomputed_dir)

        self._load_dataset()

        available_q = len(self.Q)
        custom_q = env_yml.get('n_queries', 0)
        custom_q = min(available_q, custom_q) if custom_q > 0 else available_q
        self.n_queries = min(custom_q, MAX_QUERY_SIZE)

        logger.info(f'Using {self.n_queries} queries out of {available_q} available queries.')
        self.Q = self.Q[: self.n_queries]

        self._initialize_batches(scenario_yml)
        return None

    def _initialize_from_precomputed(self, precomputed_dir: Path) -> None:
        """Load batches from precomputed HDF5 files in ``precomputed_dir``.

        Args:
            precomputed_dir: Directory containing numbered ``batch_N`` subdirectories.

        """
        logger.info(f'Loading precomputed batches from {precomputed_dir}')

        self.batches = []
        self.initial_batch = None

        batch_dirs = [
            batch_dir
            for batch_dir in precomputed_dir.iterdir()
            if batch_dir.is_dir() and batch_dir.name.startswith('batch_') and batch_dir.name[6:].isdigit()
        ]
        for batch_dir in sorted(batch_dirs, key=lambda path: int(path.name[6:])):
            batch_idx = int(batch_dir.name[6:])
            logger.info(f'Loading batch {batch_idx}')

            new_X = load_h5_tensor(batch_dir / 'insert_X.h5', 'emb')
            new_I = load_h5_tensor(batch_dir / 'insert_I.h5', 'idx')
            delete_I = load_h5_tensor(batch_dir / 'delete_I.h5', 'idx')
            gt = load_h5_tensor(batch_dir / 'GT_I.h5', 'knn')
            q = load_h5_tensor(batch_dir / 'Q.h5', 'emb')

            new_batch = Batch(X=new_X, I=new_I, Q=q, delete_I=delete_I, GT=gt, index=batch_idx)

            if batch_idx == 0:
                self.initial_batch = new_batch
            else:
                self.batches.append(new_batch)

    @measure_runtime
    def _load_dataset(self) -> None:
        """Load ``X``, ``Q``, ``GT``, and ``I`` from disk and cast to the configured dtype."""
        self.X = self.load_x_data()
        self.Q = load_h5_tensor(self.path_prefix / self.Q_path, 'emb')
        gt_path = self.path_prefix / self.GT_path
        self.GT = load_h5_tensor(gt_path, 'knns') if gt_path.exists() else None

        if self.config.dataset_config.dtype == 'f16':
            self.Q = self.Q.to(float16)
        else:
            self.Q = self.Q.to(float32)
        self.I = torch.arange(0, len(self.X), dtype=torch.int64)

        expected_q_dtype = float16 if self.config.dataset_config.dtype == 'f16' else float32
        assert self.X.dtype == expected_q_dtype, f'Expected X dtype {expected_q_dtype}, got {self.X.dtype}'
        assert self.Q.dtype == expected_q_dtype, f'Expected Q dtype {expected_q_dtype}, got {self.Q.dtype}'
        logger.info(
            f'Loaded dataset of {len(self.X)} objects of size \
            {(self.X.element_size() * self.X.nelement()) / 1024**2:.0f} MB'
        )

    def load_x_data(self) -> Tensor:
        """Load the base vectors from disk and cast to the configured dtype.

        Returns:
            Base vectors of shape ``(n, d)`` in the configured precision.

        """
        data = load_h5_tensor(self.path_prefix / self.X_path, 'emb', self.config.dataset_config.size)
        if self.config.dataset_config.dtype == 'f16':
            return data.to(float16)
        return data.to(float32)

    def get_batches(self) -> list[Batch]:
        """Return the list of batches (excluding the initial batch)."""
        return self.batches

    def get_initial_batch(self) -> Batch | None:
        """Return the initial batch, or ``None`` if no initial batch was configured."""
        return self.initial_batch

    def compute_batch_sizes(self, scenario_yml: dict[str, Any]) -> tuple[int, list[int]]:
        """Compute the initial batch size and per-batch insert sizes from the scenario config.

        Args:
            scenario_yml: Scenario configuration containing batch count, ratios, or explicit sizes.

        Returns:
            ``(initial_batch_size, batch_sizes)`` where ``initial_batch_size`` is 0 if no initial batch.

        """
        full_size = len(self.X)
        n_batches = scenario_yml['batches']
        exact_batch_sizes = scenario_yml.get('batch_sizes')

        if exact_batch_sizes is not None:
            if sum(exact_batch_sizes) != full_size:
                raise ValueError(
                    f'Specified batch sizes {exact_batch_sizes} do not sum up to the expected size {full_size}.'
                )
            if scenario_yml['initial_batch_ratio'] > 0:
                return scenario_yml['batch_sizes'][0], scenario_yml['batch_sizes'][1:]
            return 0, scenario_yml['batch_sizes']

        initial_batch_size = int(scenario_yml['initial_batch_ratio'] * full_size)
        to_be_processed = full_size - initial_batch_size

        batch_size = int(to_be_processed / n_batches)
        insert_size = int(batch_size)
        batch_sizes = [insert_size for _ in range(n_batches)]
        return initial_batch_size, batch_sizes

    def split_batch(
        self, batch_X: Tensor, batch_I: Tensor, put_aside_ratio: float
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Split a batch into insert data and a query pool.

        Args:
            batch_X: Vectors in the batch.
            batch_I: Corresponding object IDs.
            put_aside_ratio: Fraction of vectors to set aside as queries.

        Returns:
            ``(insert_X, insert_I, query_X, query_I)``.

        """
        batch_size = len(batch_X)
        n_put_aside = math.floor(batch_size * put_aside_ratio)
        put_aside_i = torch.randperm(batch_size)[:n_put_aside]

        mask = torch.ones(len(batch_X), dtype=torch.bool)
        mask[put_aside_i] = False

        new_batch_X = batch_X[mask]
        new_batch_I = batch_I[mask]

        new_queries = batch_X[~mask]
        new_query_I = batch_I[~mask]

        return new_batch_X, new_batch_I, new_queries, new_query_I

    def _initialize_batches(self, scenario_yml: dict[str, Any]) -> tuple[int, list[int]]:
        """Partition the dataset into an initial batch and sequential insert batches.

        The basic Datase class supports only Default and IN_D query distributions

        Args:
            scenario_yml: Scenario configuration dictionary.

        Returns:
            ``(initial_batch_size, batch_sizes)``.

        """
        self.batches = []
        base_initial_batch_size, base_batch_sizes = self.compute_batch_sizes(scenario_yml)

        # for Default queries, used the existing query set
        if self.q_distribution != QueryDistribution.IN_D:
            counter = 0
            if base_initial_batch_size > 0:
                b_x = self.X[:base_initial_batch_size]
                b_i = self.I[:base_initial_batch_size]
                initial_batch = Batch(X=b_x, I=b_i, delete_I=None, Q=self.Q, GT=None, index=0)
                self.initial_batch = initial_batch
                counter += base_initial_batch_size
            else:
                self.initial_batch = None

            for batch_size in base_batch_sizes:
                batch_x = self.X[counter : counter + batch_size]
                batch_i = self.I[counter : counter + batch_size]
                new_batch = Batch(
                    X=batch_x,
                    I=batch_i,
                    delete_I=None,
                    Q=self.Q,
                    GT=None,
                    index=len(self.batches) + 1,
                )
                self.batches.append(new_batch)
                counter += batch_size
            return base_initial_batch_size, base_batch_sizes

        # For IN_D queries, we have to set aside the same portion of each batch
        # which we compute based on the size of the first batch
        initial_X_size = 0

        first_batch_size = base_initial_batch_size if base_initial_batch_size > 0 else base_batch_sizes[0]
        n_queries = (int(first_batch_size * 0.1) // 1000) * 1000
        n_queries = min(n_queries, self.n_queries)
        if n_queries < MIN_QUERY_SIZE:
            raise ValueError(f'Not enough data for query split: {first_batch_size}')
        n_queries = min(n_queries, DEFAULT_QUERY_SIZE)

        put_aside_ratio = n_queries / first_batch_size
        query_pool: Tensor | None = None

        counter = 0
        if base_initial_batch_size > 0:
            b_x, b_i, q_x, _ = self.split_batch(
                self.X[:base_initial_batch_size],
                self.I[:base_initial_batch_size],
                put_aside_ratio,
            )
            initial_batch = Batch(X=b_x, I=b_i, delete_I=None, Q=q_x, GT=None, index=0)
            self.initial_batch = initial_batch
            counter += base_initial_batch_size
            query_pool = q_x
            initial_X_size = len(initial_batch.X)
        else:
            self.initial_batch = None

        batch_X_sizes = []
        for i, batch_size in enumerate(base_batch_sizes):
            b_x, b_i, q_x, _ = self.split_batch(
                self.X[counter : counter + batch_size],
                self.I[counter : counter + batch_size],
                put_aside_ratio,
            )
            query_pool = q_x if query_pool is None else torch.cat((query_pool, q_x))

            query_i = torch.randperm(len(query_pool))[:n_queries]
            query_mask = torch.zeros(len(query_pool), dtype=torch.bool)
            query_mask[query_i] = True
            batch_Q = query_pool[query_mask]

            new_batch = Batch(X=b_x, I=b_i, delete_I=None, Q=batch_Q, GT=None, index=i + 1)

            self.batches.append(new_batch)
            counter += batch_size
            batch_X_sizes.append(len(new_batch.X))

        return initial_X_size, batch_X_sizes


class ClusteredDataset(Dataset):
    """Dataset variant that loads vectors cluster by cluster for distribution-shift experiments."""

    def __init__(
        self,
        config: DynamicDatasetConfig,
        path_prefix: Path,
        n_clusters: int,
    ):
        """Initialise the clustered dataset.

        Args:
            config: Dataset and distribution configuration.
            path_prefix: Root directory where dataset files are stored.
            n_clusters: Number of clusters the dataset is split into.

        """
        super().__init__(config, path_prefix)
        self.num_clusters = n_clusters
        self.clustered_data = []

        self.cluster_path_prefix = DISTRIBUTION_SHIFT_FOLDER / config.dataset_config.X.stem / f'k={n_clusters}'

        if not 0 <= config.cluster_shuffle_ratio <= 1:
            raise ValueError(f'cluster_shuffle_ratio must be between 0 and 1, got {config.cluster_shuffle_ratio}')

        self.cluster_shuffle_ratio = config.cluster_shuffle_ratio

    def get_cluster_paths(self) -> list[Path]:
        """Return cluster file paths sorted by their numeric index.

        Returns:
            Sorted list of resolved paths to cluster HDF5 files.

        """
        files = [file.resolve() for file in (self.path_prefix / self.cluster_path_prefix).iterdir() if file.is_file()]
        return sorted(files, key=lambda p: int(re.search(r'\d+', p.stem).group()))

    def load_x_data(self) -> Tensor:
        """Load all cluster files, cast to the configured dtype, and concatenate them.

        Returns:
            Concatenated base vectors of shape ``(n, d)``.

        """
        for i, cluster_path in enumerate(self.get_cluster_paths()):
            cluster_X = load_h5_tensor(cluster_path, 'emb')
            logger.info(f'Loaded cluster {i} with {len(cluster_X)} objects from {cluster_path}')
            if self.config.dataset_config.dtype == 'f16':
                self.clustered_data.append(cluster_X.to(float16))
            else:
                self.clustered_data.append(cluster_X.to(float32))

        if self.cluster_shuffle_ratio > 0 and len(self.clustered_data) > 1:
            self._mix_cluster_data()

        return torch.cat(self.clustered_data, dim=0)

    def _mix_cluster_data(self) -> None:
        """Mix a fraction of each cluster with samples from the rest of the dataset."""
        keep_ratio = 1.0 - self.cluster_shuffle_ratio
        kept_chunks: list[Tensor] = []
        foreign_chunks: list[Tensor] = []

        for cluster in self.clustered_data:
            n = len(cluster)
            perm = torch.randperm(n)
            keep_count = max(0, min(n, round(n * keep_ratio)))

            kept_chunks.append(cluster[perm[:keep_count]])
            foreign_chunks.append(cluster[perm[keep_count:]])

        foreign_pool = torch.cat(foreign_chunks, dim=0)
        foreign_pool = foreign_pool[torch.randperm(len(foreign_pool))]

        mixed_clusters: list[Tensor] = []
        offset = 0
        for cluster, kept in zip(self.clustered_data, kept_chunks, strict=True):
            foreign_needed = len(cluster) - len(kept)
            foreign_part = foreign_pool[offset : offset + foreign_needed]
            offset += foreign_needed

            mixed = torch.cat((kept, foreign_part), dim=0)
            mixed_clusters.append(mixed[torch.randperm(len(mixed))])

        self.clustered_data = mixed_clusters

    @measure_runtime
    def _load_dataset(self) -> None:
        """Load clustered ``X``, ``Q``, and ``GT``.

        For OOD queries, exclude the last cluster from ``X`` and use it as ``Q``.
        For IN_D and Default queries, use the full ``X`` and load ``Q`` from disk.
        """
        self.X = self.load_x_data()
        self.Q = load_h5_tensor(self.path_prefix / self.Q_path, 'emb')
        gt_path = self.path_prefix / self.GT_path
        self.GT = load_h5_tensor(gt_path, 'knns') if gt_path.exists() else None

        last_batch_size = len(self.clustered_data[-1])

        if self.config.queries == QueryDistribution.OOD:
            self.Q = self.clustered_data[-1]
            self.X = self.X[:-last_batch_size]

        if self.config.dataset_config.dtype == 'f16':
            self.Q = self.Q.to(float16)
        else:
            self.Q = self.Q.to(float32)
        self.I = torch.arange(0, len(self.X), dtype=torch.int64)

        expected_q_dtype = float16 if self.config.dataset_config.dtype == 'f16' else float32
        assert self.X.dtype == expected_q_dtype, f'Expected X dtype {expected_q_dtype}, got {self.X.dtype}'
        assert self.Q.dtype == expected_q_dtype, f'Expected Q dtype {expected_q_dtype}, got {self.Q.dtype}'
        logger.info(
            f'Loaded dataset of {len(self.X)} objects of size \
            {(self.X.element_size() * self.X.nelement()) / 1024**2:.0f} MB'
        )

    def compute_batch_sizes(self, scenario_yml: dict[str, Any]) -> tuple[int, list[int]]:
        """Compute batch sizes using cluster boundaries when distribution is ``CLUSTERED``.

        Otherwise, fall back on uniform sized batches. Because the underlaying ``X`` data
        is loaded cluster by cluster, the distribution shift is present.

        Args:
            scenario_yml: Scenario configuration dictionary.

        Returns:
            ``(initial_batch_size, batch_sizes)`` derived from cluster sizes or the base logic.

        """
        if self.data_distribution == DataDistribution.CLUSTERED:
            cluster_sizes = [len(cluster) for cluster in self.clustered_data]
            initial_batch_size = cluster_sizes[0] if scenario_yml['initial_batch_ratio'] > 0 else 0
            batch_sizes = cluster_sizes[1:] if scenario_yml['initial_batch_ratio'] > 0 else cluster_sizes
            return initial_batch_size, batch_sizes
        return super().compute_batch_sizes(scenario_yml)


def load_h5_tensor(path: Path, dataset: str, size: int | None = None) -> Tensor:
    """Load a tensor from an HDF5 file.

    Args:
        path: Path to the HDF5 file.
        dataset: Name of the dataset key inside the file.
        size: If given, load only the first ``size`` rows.

    Returns:
        Tensor loaded from the file.

    """
    with h5py.File(path, 'r') as f:
        data = f[dataset][:size] if size else f[dataset][:]  # type: ignore
        return from_numpy(data)


def write_h5_tensor(path: Path, dataset: str, tensor: Tensor) -> None:
    """Write a tensor to an HDF5 file so it can be read by load_h5_tensor."""
    path.parent.mkdir(parents=True, exist_ok=True)
    data = tensor.detach().cpu().numpy()
    with h5py.File(path, 'w') as f:
        f.create_dataset(dataset, data=data)


@measure_runtime
def load_data(config: DatasetConfig, path_prefix: Path) -> tuple[Tensor, Tensor, Tensor]:
    """Load dataset tensors from HDF5 files.

    Args:
        config: Dataset configuration containing file paths
        path_prefix: Path prefix for the dataset on the given execution environment
    Returns:
        Tuple of (X, Q, GT) tensors

    """
    X = load_h5_tensor(path_prefix / config.X, 'emb', config.size)
    Q = load_h5_tensor(path_prefix / config.Q, 'emb')
    GT = load_h5_tensor(path_prefix / config.GT, 'knns')

    assert X.dtype == float16, f'Expected X dtype float16, got {X.dtype}'
    assert Q.dtype == float32, f'Expected Q dtype float32, got {Q.dtype}'
    assert GT.dtype == int32, f'Expected GT dtype int32, got {GT.dtype}'

    return X, Q, GT
