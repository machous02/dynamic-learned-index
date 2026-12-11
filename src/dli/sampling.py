from __future__ import annotations

from typing import TYPE_CHECKING

from torch import Generator, Tensor, empty, float32, randperm

if TYPE_CHECKING:
    from dli.storage import ObjectContainer

SEED = 42

# Set seeds for reproducibility
torch_rng = Generator().manual_seed(SEED)


def take_sample(
    buckets: list[ObjectContainer],
    sample_threshold: int,
    dimensionality: int,
    k: int,
    oversample_factor: int = 1,
) -> tuple[Tensor, Tensor]:
    """Draw a random sample without replacement of vectors from a list of buckets.

    Sample size is capped at the total number of available objects.

    Args:
        buckets: Source buckets to sample from.
        sample_threshold: Upper bound on sample size (before oversampling).
        dimensionality: Vector dimensionality.
        k: Number of k-means clusters the sample will be used for.
        oversample_factor: Multiplier for validation splits.

    Returns:
        ``(sample, sample_indexes)`` where ``sample`` has shape
        ``(sample_size, d)`` and ``sample_indexes`` are the global flat indices
        of the selected objects across all buckets.

    """
    total_n_objects = sum(b.get_n_objects() for b in buckets)
    sample_size = int(select_sample_size(k, total_n_objects, sample_threshold, oversample_factor))

    sample_indexes = randperm(total_n_objects, generator=torch_rng)[:sample_size]

    start, stop, result_offset = 0, 0, 0
    result = empty((sample_size, dimensionality), dtype=float32)

    for bucket in buckets:
        stop += bucket.get_n_objects()

        bucket_sample_indexes = sample_indexes[(start <= sample_indexes) & (sample_indexes < stop)] - start

        result[result_offset : result_offset + len(bucket_sample_indexes)] = bucket.get_data()[bucket_sample_indexes]

        result_offset += len(bucket_sample_indexes)
        start += bucket.get_n_objects()

    return result, sample_indexes


def select_sample_size(k: int, total_objects: int, sample_threshold: int, oversample_factor: int = 1) -> int:
    """Return the number of training points to sample for k-means.

    Follows the Faiss recommendation of minimum ``k * 40`` points (see
    https://github.com/facebookresearch/faiss/wiki/FAQ#how-many-training-points-do-i-need-for-k-means).
    The result is always capped at ``total_objects``.

    Args:
        k: Number of clusters.
        total_objects: Total number of available objects.
        sample_threshold: Preferred upper bound on sample size.
        oversample_factor: Multiplier applied to both the recommended minimum
            and ``sample_threshold``.

    Returns:
        Number of objects to sample.

    """
    base_size = k * 40 * oversample_factor
    sample_threshold = sample_threshold * oversample_factor
    if base_size < sample_threshold:
        return min(total_objects, sample_threshold)
    return min(total_objects, base_size)
