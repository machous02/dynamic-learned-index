from __future__ import annotations

import time
from typing import TYPE_CHECKING, override

import numpy as np
import torch
from loguru import logger
from sklearn.utils.class_weight import compute_class_weight  # type: ignore
from torch import Tensor, empty, float32, int32, no_grad
from torch.nn import CrossEntropyLoss, Linear, ReLU, Sequential
from torch.nn.functional import softmax
from torch.optim.adam import Adam
from torch.utils.data import DataLoader, WeightedRandomSampler

from dli.faiss_facade import merge_knn_results, obtain_labels_via_kmeans
from dli.labeled_dataset import LabeledDataset
from dli.learned_index.learned_index import LearnedIndex
from dli.sampling import take_sample
from dli.statistic import LevelInsertionStatistics, LevelTrainingStatistics, get_empty_train_stats
from dli.storage import Bucket
from dli.utils import get_model_size

if TYPE_CHECKING:
    from dli.config import IndexConfig
    from dli.storage import ObjectContainer

N_NEURONS = 128


class LearnedMetricIndex(LearnedIndex):
    """Implementation with dynamic buckets and naive insert and delete operations."""

    def __init__(self, config: IndexConfig, n_neurons: int = N_NEURONS) -> None:
        """Initialise the index, create buckets, and build the neural network model.

        Args:
            config: Index configuration.
            n_neurons: Number of hidden neurons in the model - optional.

        """
        super().__init__(config)

        # Index structural parameters
        self.index = config.index
        self.n_neurons = n_neurons

        self.init_buckets()

        # Model's hyperparameters
        self.epochs = self.config.train_config.epochs
        self.lr = self.config.train_config.lr
        self.model: Sequential
        self.loss_fn: CrossEntropyLoss
        self.optimizer: Adam
        self.initialized = False

        # Create a model
        self.init_model()

    def init_buckets(self) -> None:
        """Reinitialize the buckets, clearing their contents."""
        self.buckets = {
            i: Bucket(
                self.config.bucket_shape,
                self.config.deletion_method,
                self.config.index,
                i,
                cache_k=self.config.cache_k,
                maintain_statistics=self.config.maintain_statistics,
                distance_function=self.config.distance_function,
                recalculate_centroid=self.config.recalculate_centroid,
            )
            for i in range(self.config.n_buckets)
        }
        if self.config.deletion_method == 'oid_to_bucket':
            self.oid_to_bucket = {}
        else:
            raise ValueError(f'Invalid deletion method: {self.config.deletion_method}')

    def init_model(self) -> None:
        """Reset the model, loss function, and optimizer to their initial state."""
        self.initialized = False

        # Determine the number of neurons in all layers
        n_input_neurons = self.config.bucket_shape[1]
        n_output_neurons = self.config.n_buckets
        n_hidden_neurons = self.n_neurons

        # Create a model
        self.model = Sequential(
            Linear(n_input_neurons, n_hidden_neurons),
            ReLU(),
            Linear(n_hidden_neurons, n_output_neurons),
        )

        self.loss_fn = CrossEntropyLoss()
        self.optimizer = Adam(params=self.model.parameters(), lr=self.lr)

    @override
    def train(self, buckets: list[ObjectContainer], optimizer: Adam, epochs: int) -> LevelTrainingStatistics:
        s = time.time()
        if epochs == 0:
            return get_empty_train_stats(self.index)

        early_stopping = self.config.train_config.early_stopping

        # 1) SAMPLING
        sampling_start = time.time()
        oversample_factor = 1 + early_stopping.validation_split_ratio if early_stopping is not None else 1
        X_sample, _ = take_sample(
            buckets,
            self.config.sample_threshold,
            self.config.bucket_shape[1],
            self.config.n_buckets,
            oversample_factor,
        )
        sampling_time = time.time() - sampling_start

        # 2) OBTAIN LABELS VIA KMEANS
        y, centroids = obtain_labels_via_kmeans(
            X_sample,
            self.config.n_buckets,
            self.config.distance_function.normalize_centroids,
        )

        for i, bucket in self.buckets.items():
            bucket.container_statistics['centroid'] = centroids[i]

        bucket_sizes = torch.bincount(y, minlength=self.config.n_buckets).to(dtype=float32)
        self.statistics['centroid'] = self._weighted_mean(centroids, bucket_sizes.unsqueeze(1), dim=0)

        # 3) TRAINING
        training_prep_time = time.time() - s - sampling_time
        self.model.train()
        stopped_epoch = -1

        # 3.1 TRAIN with early stopping
        if early_stopping is not None:
            n = len(X_sample)
            val_size = int(n * early_stopping.validation_split_ratio)
            perm = torch.randperm(n)
            train_idx, val_idx = perm[val_size:], perm[:val_size]

            train_loader = self.create_data_loader(y[train_idx], X_sample[train_idx])
            X_val, y_val = X_sample[val_idx], y[val_idx]

            best_val_loss = float('inf')
            patience, patience_counter = early_stopping.patience, 0

            for e in range(epochs):
                self.model.train()
                self._train_batch(optimizer, train_loader)

                self.model.eval()
                with no_grad():
                    val_loss = self.loss_fn(self.model(X_val), y_val).item()

                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    patience_counter = 0
                else:
                    patience_counter += 1
                    if patience_counter >= patience:
                        logger.info(f'Early stopping at epoch {e} with validation loss {val_loss}')
                        stopped_epoch = e
                        break
        # 3.2 TRAIN for fixed epochs
        else:
            train_loader = self.create_data_loader(y, X_sample)
            for _ in range(epochs):
                self._train_batch(optimizer, train_loader)

        self.initialized = True

        # Collect statistics
        training_time = time.time() - s - sampling_time - training_prep_time
        return LevelTrainingStatistics(
            level_idx=self.index,
            is_retraining=False,
            model_preparation_time=0.0,
            sampling_time=sampling_time,
            training_prep_time=training_prep_time,
            training_time=training_time,
            total_time=time.time() - s,
            stopped_epoch=stopped_epoch,
        )

    def _train_batch(self, optimizer: torch.optim.Optimizer, train_loader: DataLoader) -> None:
        """Train for all batches in the epoch, updating model weights.

        Args:
            optimizer: Optimizer used for gradient updates.
            train_loader: DataLoader yielding ``(X_batch, y_batch)`` pairs.

        """
        for X_batch, y_batch in train_loader:
            loss = self.loss_fn(self.model(X_batch), y_batch)
            loss.backward()
            optimizer.step()  # type: ignore
            optimizer.zero_grad()

    def create_data_loader(self, y: Tensor, X_sample: Tensor) -> DataLoader[tuple[Tensor, Tensor]]:
        """Build a DataLoader for training, optionally with class balancing.

        Args:
            y: Integer class labels of shape ``(n,)``.
            X_sample: Feature vectors of shape ``(n, d)``.

        Returns:
            DataLoader with batch size 256, shuffled or weighted-sampled.

        """
        # OPTION 1: Create dataloader as is
        if not self.config.train_config.balance:
            return DataLoader(dataset=LabeledDataset(X_sample, y), batch_size=256, shuffle=True)

        # Option 2: Oversample to balance the classes
        y_np = y.cpu().numpy()  # type: ignore
        classes = np.unique(y_np)  # type: ignore
        class_weights_np = compute_class_weight(class_weight='balanced', classes=classes, y=y_np)  # type: ignore

        label_to_weight = dict(zip(classes, class_weights_np, strict=False))  # type: ignore
        sample_weights = torch.tensor([label_to_weight[int(label)] for label in y], dtype=torch.float32)

        # Step 5: Build sampler
        sampler = WeightedRandomSampler(
            weights=sample_weights.tolist(),  # type: ignore
            num_samples=len(sample_weights),
            replacement=True,
        )

        # Prepare the data loader for training
        return DataLoader(dataset=LabeledDataset(X_sample, y), batch_size=256, sampler=sampler)

    @override
    def search(self, query: Tensor, k: int, n_candidates: int) -> tuple[Tensor, Tensor, int]:
        all_bucket_ids = [int(bucket_id.item()) for bucket_id in self._predict(query, self.get_n_buckets())[1][0]]
        total_objects = 0
        buckets_to_search: list[Bucket] = []

        for bucket_id in all_bucket_ids:
            if total_objects < n_candidates:
                bucket = self.buckets[bucket_id]
                total_objects += bucket.get_n_objects()
                buckets_to_search.append(bucket)
            else:
                break

        D_all, I_all = (
            empty((len(buckets_to_search), 1, k), dtype=float32),
            empty((len(buckets_to_search), 1, k), dtype=int32),
        )

        total_n_level_candidates = 0
        for i, bucket in enumerate(buckets_to_search):
            D_all[i, :, :], I_all[i, :, :], _n_level_candidates = bucket.search(query, k, self.config.distance_function)
            total_n_level_candidates += _n_level_candidates

        return *merge_knn_results(
            D_all, I_all, keep_max=self.config.distance_function.keep_max_values
        ), total_n_level_candidates

    @override
    def insert(self, buckets: list[ObjectContainer]) -> tuple[bool, LevelInsertionStatistics]:  # noqa: C901
        s = time.time()
        self.inserted_data = True

        # train if necessary
        train_stats, buckets = self._train_procedure(buckets)

        updated_buckets: dict[int, int] = {}

        insert_start = time.time()
        total_model_eval_time = 0.0
        total_updated_buckets_time = 0.0

        for bucket in buckets:
            X, I = bucket.get_data(), bucket.get_ids()

            # get bucket assignments
            model_eval_start = time.time()
            bucket_ids = self._predict(X, 1)[1].reshape(-1)
            total_model_eval_time += time.time() - model_eval_start

            # Redistribute the objects into self.buckets
            for bid, child_bucket in self.buckets.items():
                data, ids = X[bucket_ids == bid], I[bucket_ids == bid]

                if data.numel() == 0:
                    continue

                updated_buckets_time_start = time.time()
                updated_buckets[bid] = updated_buckets.get(bid, 0) + data.size(0)
                total_updated_buckets_time += time.time() - updated_buckets_time_start

                child_bucket.insert(data, ids, skip_statistics=True)

                if self.config.deletion_method == 'oid_to_bucket':
                    # Update the oid_to_bucket mapping
                    for oid in ids.tolist():  # type: ignore
                        self.oid_to_bucket[oid] = bid
                else:
                    raise ValueError(f'Invalid deletion method: {self.config.deletion_method}')

        insert_time = time.time() - insert_start - total_model_eval_time - total_updated_buckets_time
        statistics_recalculation_time = 0.0
        stat_start = time.time()
        if self.config.maintain_statistics:
            for bucket in self.buckets.values():
                if bucket.get_n_objects() > 0:
                    bucket._recalculate_statistics()  # noqa: SLF001
            self._recalculate_statistics()
            statistics_recalculation_time = time.time() - stat_start
        elif self.config.recalculate_centroid:
            for bucket in self.buckets.values():
                if bucket.get_n_objects() > 0:
                    centroid = bucket._calculate_centroid()  # noqa: SLF001
                    bucket.container_statistics['centroid'] = centroid
            statistics_recalculation_time = time.time() - stat_start

        stats = LevelInsertionStatistics(
            level_idx=self.index,
            n_inserted=sum(bucket.get_n_objects() for bucket in buckets),
            training_statistics=train_stats,
            model_evaluation_time=total_model_eval_time,
            insert_into_level_time=insert_time,
            total_time=time.time() - s,
            updated_buckets=updated_buckets,
            statistics_recalculation_time=statistics_recalculation_time,
        )

        return True, stats

    @override
    def delete(self, oid: int) -> tuple[float, float, float, float, int | None]:
        s = time.time()

        if self.config.deletion_method == 'oid_to_bucket':
            bucket_id = self.oid_to_bucket.get(oid, None)
            if bucket_id is None:
                return 0.0, 0.0, 0.0, 0.0, None

            search_time = time.time() - s
            bucket_search_time, bucket_delete_time, bucket_statistics_recalculation_time, _, deleted = self.buckets[
                bucket_id
            ].delete(oid)

            level_delete_start = time.time()
            if deleted:
                self.oid_to_bucket.pop(oid)
                level_delete_time = time.time() - level_delete_start

                statistics_recalculation_start = time.time()
                statistics_recalculation_time = 0.0
                if self.config.maintain_statistics:
                    self._recalculate_statistics()
                    statistics_recalculation_time = time.time() - statistics_recalculation_start

                return (
                    search_time + bucket_search_time,
                    bucket_delete_time + level_delete_time,
                    statistics_recalculation_time + bucket_statistics_recalculation_time,
                    time.time() - s,
                    bucket_id,
                )
        else:
            raise ValueError(f'Invalid deletion method: {self.config.deletion_method}')

        return 0.0, 0.0, 0.0, 0.0, None

    def _train_procedure(self, buckets: list[ObjectContainer]) -> tuple[LevelTrainingStatistics, list[ObjectContainer]]:
        """Decide whether to train, skip, or retrain, and execute accordingly.

        - First insertion: performs full training.
        - Subsequent insertions into a non-empty level: skips training.
        - Insertions into an empty level: delegates to the configured retrain strategy.

        Args:
            buckets: Incoming data to train on.

        Returns:
            Tuple of training statistics and the buckets used for training.

        """
        if not self.initialized:
            return self.train(buckets, self.optimizer, self.epochs), buckets

        if not self.is_empty() and not self.config.retrain_after_every_insert:
            return get_empty_train_stats(self.index), buckets

        if self.config.retrain_after_every_insert:
            buckets = buckets + self.get_buckets()
            self.init_buckets()  # Clear the buckets before retraining

        return self.config.train_config.retrain_strategy.retrain(self, buckets), buckets

    def _determine_n_hidden_neurons(self, n_input_neurons: int, n_output_neurons: int) -> int:
        """Estimate the number of hidden neurons based on the training set size.

        Uses the heuristic from https://stats.stackexchange.com/a/136542.
        Falls back to the average of input and output sizes if the result is too small.

        Args:
            n_input_neurons: Dimensionality of the input layer.
            n_output_neurons: Number of output classes (buckets).

        Returns:
            Recommended number of hidden neurons.

        """
        # Inspired by https://stats.stackexchange.com/a/136542
        alpha = 2
        n_hidden_neurons = int(self.config.n_training_samples / (alpha * (n_input_neurons + n_output_neurons)))

        if n_hidden_neurons < min(n_input_neurons, n_output_neurons):
            return int((n_input_neurons + n_output_neurons) / 2)

        return n_hidden_neurons

    @override
    def predict_bucket_probabilities(self, Q: Tensor) -> Tensor:
        assert self.model is not None, 'Model is not trained yet.'

        # Evaluate the model
        self.model.eval()

        with no_grad():
            logits = self.model(Q)
            # Compute probabilities from logits
            return softmax(logits, dim=1)

    @override
    def predict_top_k_bucket_probabilities(self, Q: Tensor, k: int) -> tuple[Tensor, Tensor]:
        return self._predict(Q, k)

    @override
    def measure_total_allocated_memory(self) -> int:
        return self.measure_allocated_model_memory() + self.measure_allocated_bucket_memory()

    @override
    def measure_allocated_model_memory(self) -> int:
        return get_model_size(self.model)

    @override
    def measure_allocated_bucket_memory(self) -> int:
        return sum([bucket.get_allocated_memory() for bucket in self.buckets.values()])

    @override
    def measure_allocated_bucket_data_memory(self) -> int:
        """Return memory allocated for the bucket data in bytes."""
        return sum([bucket.get_allocated_data_memory() for bucket in self.buckets.values()])

    @override
    def measure_allocated_bucket_cache_memory(self) -> int:
        """Return memory allocated for the bucket caches in bytes."""
        return sum([bucket.get_allocated_cache_memory() for bucket in self.buckets.values()])

    @override
    def get_n_objects(self) -> int:
        return len(self.oid_to_bucket) if self.config.deletion_method == 'oid_to_bucket' else super().get_n_objects()

    def _predict(self, X: Tensor, top_k: int) -> tuple[Tensor, Tensor]:
        """Run the model and return the top-k bucket probabilities and indices.

        Args:
            X: Input vectors of shape ``(n, d)``.
            top_k: Number of top buckets to return per input.

        Returns:
            ``(values, indices)`` — both of shape ``(n, top_k)``, sorted by
            descending probability.

        """
        assert self.model is not None, 'Model is not trained yet.'

        # Evaluate the model
        self.model.eval()

        with no_grad():
            logits = self.model(X)
            # Compute probabilities from logits
            probs = softmax(logits, dim=1)
            # Select the top k most probable classes and their probabilities
            return probs.topk(top_k)

    @staticmethod
    def _weighted_mean(values: Tensor, weights: Tensor, *, dim: int | tuple[int, ...] | None = None) -> Tensor:
        """Compute the weighted mean of a set of values.

        Args:
            values: Tensor of values.
            weights: Tensor of weights corresponding to each value.
            dim: Dimension along which to compute the mean. If None, computes over all elements.

        Returns:
            Tensor of the weighted mean.

        """
        return (values * weights).sum(dim=dim) / weights.sum()

    def _recalculate_statistics(self) -> None:
        """Recalculate statistics about the level's contents.

        Bucket statistics are expected to be recalculated prior to this call.

        """
        all_bucket_stats = [
            bucket.container_statistics for bucket in self.buckets.values() if bucket.get_n_objects() > 0
        ]
        assert len(all_bucket_stats) > 0, 'No bucket statistics available to calculate level statistics.'

        stacked_bucket_stats = {
            key: torch.stack([torch.as_tensor(stats[key]) for stats in all_bucket_stats]) for key in all_bucket_stats[0]
        }
        bucket_sizes = torch.tensor(
            [bucket.get_n_objects() for bucket in self.buckets.values() if bucket.get_n_objects() > 0], dtype=float32
        )
        # bucket_pairs = torch.tensor([size * (size - 1) // 2 for size in bucket_sizes], dtype=float32)
        # total_pairs = bucket_pairs.sum()

        centroid = self._weighted_mean(stacked_bucket_stats['centroid'], bucket_sizes.unsqueeze(1), dim=0)

        min_centroid_similarity = stacked_bucket_stats['min_centroid_similarity'].min().item()
        max_centroid_similarity = stacked_bucket_stats['max_centroid_similarity'].max().item()
        mean_centroid_similarity = self._weighted_mean(
            stacked_bucket_stats['mean_centroid_similarity'], bucket_sizes.unsqueeze(1)
        ).item()
        # min_pairwise_similarity = stacked_bucket_stats['min_pairwise_similarity'].min().item()
        # max_pairwise_similarity = stacked_bucket_stats['max_pairwise_similarity'].max().item()

        # if total_pairs == 0:
        #     mean_pairwise_similarity = 0.0
        # else:
        #     mean_pairwise_similarity = self._weighted_mean(
        #         stacked_bucket_stats['mean_pairwise_similarity'], bucket_pairs.unsqueeze(1)
        #     ).item()

        stats = {
            'centroid': centroid,
            'min_centroid_similarity': min_centroid_similarity,
            'max_centroid_similarity': max_centroid_similarity,
            'mean_centroid_similarity': mean_centroid_similarity,
            # 'min_pairwise_similarity': min_pairwise_similarity,
            # 'max_pairwise_similarity': max_pairwise_similarity,
            # 'mean_pairwise_similarity': mean_pairwise_similarity,
        }

        self.container_statistics = stats
