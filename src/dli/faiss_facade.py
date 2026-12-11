from __future__ import annotations

import os
from dataclasses import dataclass
from enum import Enum

import faiss.contrib.torch_utils  # type: ignore # Wrapper allowing PyTorch tensors to be used with faiss

os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'
os.environ['OMP_NUM_THREADS'] = '1'
import numpy as np
from faiss import Kmeans  # type: ignore
from torch import Tensor, from_numpy, int64

SEED = 42


@dataclass
class DistanceFunctionConfigMixin:
    """Mixin holding distance-function settings."""

    distance_function: int
    """Faiss metric constant."""
    keep_max_values: bool
    """True if higher scores are better (e.g. inner product); False for L2."""
    normalize_centroids: bool
    """Whether to L2-normalise centroids after each k-means iteration."""


def get_num_threads() -> int:
    """Return the current maximum number of OpenMP threads used by Faiss."""
    return faiss.omp_get_max_threads()  # type: ignore


def set_num_threads(num_threads: int | None) -> None:
    """Set the number of OpenMP threads used by Faiss.

    Args:
        num_threads: Thread count to set.

    """
    if num_threads is not None:
        faiss.omp_set_num_threads(num_threads)  # type: ignore


class DistanceFunction(DistanceFunctionConfigMixin, Enum):
    """Supported distance functions, with their Faiss metric and k-means settings."""

    INNER_PRODUCT = faiss.METRIC_INNER_PRODUCT, True, True  # type: ignore
    L2 = faiss.METRIC_L2, False, False  # type: ignore


SUPPORTED_DISTANCE_FUNCTIONS = {
    'inner-product': DistanceFunction.INNER_PRODUCT,
    'L2': DistanceFunction.L2,
}


def knn(query: Tensor, data: Tensor, k: int, distance_function: DistanceFunction) -> tuple[Tensor, Tensor]:
    """Run exact k-NN search using Faiss, on the provided data and query.

    Args:
        query: Query vectors of shape ``(n_queries, d)``.
        data: Database vectors of shape ``(n, d)``.
        k: Number of nearest neighbours to retrieve.
        distance_function: Metric to use for the search.

    Returns:
        ``(distances, indices)`` — both of shape ``(n_queries, k)``.

    """
    return faiss.knn(query, data, k, distance_function.distance_function)  # type: ignore


def merge_knn_results(D_all: Tensor, I_all: Tensor, keep_max: bool) -> tuple[Tensor, Tensor]:  # noqa: FBT001
    """Merge per-bucket k-NN results into a single ranked list.

    Args:
        D_all: Distance tensors of shape ``(n_buckets, n_queries, k)``.
        I_all: Index tensors of shape ``(n_buckets, n_queries, k)``.
        keep_max: If True, higher distances are better.

    Returns:
        ``(distances, indices)`` — both of shape ``(n_queries, k)``, merged and re-ranked across all buckets.

    """
    I_all = I_all.to(int64)
    D_input = np.ascontiguousarray(D_all.numpy().astype('float32'))
    I_input = np.ascontiguousarray(I_all.numpy().astype('int64'))
    D, I = faiss.merge_knn_results(D_input, I_input, keep_max)  # type: ignore
    return from_numpy(D), from_numpy(I)


def train_kmeans(data: Tensor, k: int, spherical: bool) -> Kmeans:  # noqa: FBT001
    """Train a Faiss k-means model on the given data.

    Args:
        data: Training vectors of shape ``(n, d)``.
        k: Number of clusters.
        spherical: If True, L2-normalise centroids.

    Returns:
        Trained ``Kmeans`` object with a populated index.

    """
    kmeans = faiss.Kmeans(
        d=data.shape[1],
        k=k,
        verbose=False,
        seed=SEED,
        spherical=spherical,
    )
    kmeans.train(data)  # type: ignore
    return kmeans


def obtain_labels_via_kmeans(data: Tensor, k: int, normalize_centroids: bool) -> tuple[Tensor, Tensor]:  # noqa: FBT001
    """Assign each vector in ``data`` to its nearest k-means centroid.

    Args:
        data: Vectors of shape ``(n, d)``.
        k: Number of clusters.
        normalize_centroids: Passed to ``train_kmeans`` as the spherical flag.

    Returns:
        Integer cluster labels of shape ``(n,)`` and the centroids of shape ``(k, d)``.

    """
    kmeans = train_kmeans(data, k, normalize_centroids)
    centroids = from_numpy(kmeans.centroids)
    return kmeans.index.search(data, 1)[1].T[0], centroids  # type: ignore
