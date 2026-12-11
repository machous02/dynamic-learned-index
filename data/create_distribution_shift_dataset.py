"""Script to cluster HDF5 dataset using FAISS k-means and save each cluster to a separate file."""

import argparse
from pathlib import Path

import h5py
import numpy as np
from faiss import Kmeans

SEED = 42


def load_hdf5_dataset(file_path: Path, dataset_key: str = 'emb') -> np.ndarray:
    """Load embeddings from an HDF5 file.

    Args:
        file_path: Path to the HDF5 file
        dataset_key: Key of the dataset in the HDF5 file (default: 'emb')

    Returns:
        np.ndarray containing the embeddings

    """
    with h5py.File(file_path, 'r') as f:
        data = f[dataset_key][:]  # type: ignore[attr-defined]
        assert isinstance(data, np.ndarray), f'Expected numpy array, got {type(data)}'
        assert data.dtype == np.float16, f'Expected float16, got {data.dtype}'
        return data


def run_kmeans(data: np.ndarray, k: int, *, spherical: bool = True, verbose: bool = True) -> tuple[Kmeans, np.ndarray]:
    """Run FAISS k-means clustering on the data.

    Args:
        data: Input data tensor
        k: Number of clusters
        spherical: Whether to use spherical k-means (L2 normalize centroids)
        verbose: Whether to print progress

    Returns:
        Tuple of (trained kmeans object, cluster labels for each point)

    """
    kmeans = Kmeans(
        d=data.shape[1],
        k=k,
        verbose=verbose,
        seed=SEED,
        spherical=spherical,
    )
    kmeans.train(data)  # type: ignore

    # Assign each point to its nearest cluster
    # _, labels = kmeans.index.search(data, 1)  # type: ignore
    # labels = labels.flatten()
    labels = kmeans.index.search(data, 1)[1].T[0]  # type: ignore

    return kmeans, labels


def compute_centroid_order(centroids: np.ndarray) -> list[int]:
    """Compute the order of clusters based on centroid proximity.

    The first cluster is selected as the one with the largest sum of distances
    (smallest sum of inner products) to all other centroids. Each subsequent cluster
    is the one with the centroid closest to the previously selected cluster's centroid.
    Proximity is measured using inner product (higher values mean closer).

    Args:
        centroids: Array of shape (k, d) containing cluster centroids

    Returns:
        List of cluster IDs in the order they should be saved

    """
    k = len(centroids)

    # Select the first cluster as the one with the largest sum of distances
    # (smallest sum of inner products) to all other centroids
    min_sum_similarity = float('inf')
    first_cluster = None

    for cluster_id in range(k):
        centroid = centroids[cluster_id]
        # Compute sum of inner products to all other centroids
        sum_similarity = 0.0
        for other_id in range(k):
            if other_id != cluster_id:
                sum_similarity += np.dot(centroid, centroids[other_id])

        # The cluster with the smallest sum of similarities is farthest from all others
        if sum_similarity < min_sum_similarity:
            min_sum_similarity = sum_similarity
            first_cluster = cluster_id

    assert first_cluster is not None
    selected = [first_cluster]
    remaining = set(range(k)) - {first_cluster}

    # Iteratively select the closest remaining cluster using inner product
    while remaining:
        last_centroid = centroids[selected[-1]]
        max_similarity = float('-inf')
        closest_cluster = None

        for cluster_id in remaining:
            # Use inner product as similarity measure (higher = closer)
            similarity = np.dot(centroids[cluster_id], last_centroid)
            if similarity > max_similarity:
                max_similarity = similarity
                closest_cluster = cluster_id

        assert closest_cluster is not None
        selected.append(closest_cluster)
        remaining.remove(closest_cluster)

    return selected


def save_clusters_to_files(
    data: np.ndarray,
    labels: np.ndarray,
    centroids: np.ndarray,
    output_dir: Path,
    dataset_key: str = 'emb',
) -> None:
    """Save each cluster to a separate HDF5 file.

    Clusters are saved in an order determined by centroid proximity: the first
    cluster is selected as the one with the largest sum of distances to all other
    centroids, and each subsequent cluster is the one closest to the previously
    selected cluster.

    Args:
        data: Input data array
        labels: Cluster labels for each point
        centroids: Array of shape (k, d) containing cluster centroids
        output_dir: Directory to save cluster files
        dataset_key: Key to use for the dataset in output HDF5 files

    """
    output_dir.mkdir(parents=True, exist_ok=True)

    # Compute the order of clusters based on centroid proximity
    cluster_order = compute_centroid_order(centroids)
    print(f'Cluster order (by centroid proximity): {cluster_order}')

    # Save each cluster in the computed order
    for new_id, original_cluster_id in enumerate(cluster_order):
        cluster_mask = labels == original_cluster_id
        cluster_data = data[cluster_mask]

        assert len(cluster_data) != 0, f'Cluster {original_cluster_id} is empty'

        output_file = output_dir / f'{new_id}.h5'
        with h5py.File(output_file, 'w') as f:
            f.create_dataset(dataset_key, data=cluster_data)

        print(f'Saved cluster {original_cluster_id} (as {new_id}.h5) with {len(cluster_data)} points to {output_file}')


def main() -> None:
    """Run the clustering and save clusters."""
    parser = argparse.ArgumentParser(
        description='Cluster HDF5 dataset using FAISS k-means and save each cluster to a separate file'
    )
    parser.add_argument('input_file', type=Path, help='Path to input HDF5 file')
    parser.add_argument('k', type=int, help='Number of clusters')
    parser.add_argument(
        '--output-dir',
        type=Path,
        default=Path('data/distribution_shift'),
        help='Output directory (default: data/distribution_shift)',
    )
    parser.add_argument(
        '--dataset-key',
        type=str,
        default='emb',
        help='Key of the dataset in the HDF5 file (default: emb)',
    )
    parser.add_argument(
        '--spherical',
        action='store_true',
        default=True,
        help='Use spherical k-means (L2 normalize centroids) (default: True)',
    )
    parser.add_argument(
        '--no-spherical',
        dest='spherical',
        action='store_false',
        help='Disable spherical k-means',
    )
    parser.add_argument(
        '--verbose',
        action='store_true',
        default=True,
        help='Print k-means progress (default: True)',
    )
    parser.add_argument(
        '--quiet',
        dest='verbose',
        action='store_false',
        help='Suppress k-means progress output',
    )

    args = parser.parse_args()

    # Validate input file
    if not args.input_file.exists():
        raise FileNotFoundError(f'Input file not found: {args.input_file}')

    args.output_dir = args.output_dir / args.input_file.stem / f'k={args.k}'
    args.output_dir.mkdir(parents=True, exist_ok=True)

    print(f'Loading dataset from {args.input_file}...')
    data = load_hdf5_dataset(args.input_file, args.dataset_key)
    print(f'Loaded {len(data)} points with dimensionality {data.shape[1]}')

    print(f'Running k-means with k={args.k}...')
    kmeans, labels = run_kmeans(data, args.k, spherical=args.spherical, verbose=args.verbose)

    # Get centroids from the kmeans object and convert to numpy array
    centroids_raw = kmeans.centroids
    # Convert to numpy array if needed (FAISS may return different formats)
    centroids = np.array(centroids_raw) if not isinstance(centroids_raw, np.ndarray) else centroids_raw
    print(f'Retrieved {len(centroids)} centroids with shape {centroids.shape}')

    print(f'Saving clusters to {args.output_dir}...')
    save_clusters_to_files(data, labels, centroids, args.output_dir, args.dataset_key)

    print('Done!')


if __name__ == '__main__':
    main()
