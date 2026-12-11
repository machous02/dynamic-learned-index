import time
from typing import Any, override

import lightgbm as lgb
import numpy as np
import torch
from loguru import logger
from torch import Tensor

from dli.config import RegressorConfig
from dli.regressor.regressor import Regressor
from dli.router import Router
from dli.statistic import (
    RegressorTrainingStatistics,
    get_empty_regressor_training_stats,
)

SEED = 42


class GBDTRegressor(Regressor):
    """A Gradient Boosted Decision Tree regressor (using LightGBM) for bucket density prediction."""

    def __init__(self, config: RegressorConfig, router: Router) -> None:
        super().__init__(config, router)
        if getattr(self.config, 'scale', 'none') in ['features', 'labels', 'both']:
            message = (
                'Scale should not be used with GBDTRegressor. '
                'Tree-based models are scale-invariant and do not support MLP-style scaling.'
            )
            raise ValueError(message)

        self.n_bins = 10

        self._init_model()

    def _init_model(self) -> None:
        """Initialize LightGBM parameters from config."""
        if self.loss_is_pointwise:
            self.is_ranker = False
            self.objective = 'regression'  # Maps pointwise objectives to LightGBM objectives
        else:
            self.is_ranker = True
            self.objective = 'lambdarank'  # Maps pairwise/listwise objectives to LightGBM lambdarank

        common_params = {
            'learning_rate': self.config.train_config.lr,
            'n_estimators': self.config.train_config.epochs,
            'min_child_samples': 5,
            'num_leaves': 15,
            'reg_alpha': 0.1,
            'reg_lambda': 0.1,
            'verbose': -1,
            'random_state': SEED,
            'n_jobs': self.router.index.config.num_threads,
        }

        if self.is_ranker:
            self.model = lgb.LGBMRanker(objective=self.objective, **common_params)
        else:
            self.model = lgb.LGBMRegressor(objective=self.objective, **common_params)

        self.trained = False

    def _prepare_data(  # noqa: C901, PLR0915
        self, features: dict[str, Tensor], labels: Tensor, *, edges: np.ndarray | None = None
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None, np.ndarray | None, np.ndarray | None]:
        """Convert feature dict and labels tensors to 2D NumPy arrays for LightGBM.

        Args:
            features: A dictionary of feature tensors of shape (n_samples,).
            labels: Target values of shape (n_samples,).
            edges: Optional array of edges for discretization (used for ranking objectives).

        Returns:
            A tuple containing:
            - X: A 2D NumPy array of shape (n_samples, n_features) containing the feature values.
            - y: A 1D NumPy array of shape (n_samples,) containing the target values.
            - w: A 1D NumPy array of shape (n_samples,) containing the sample weights, or None if not applicable.
            - group: A 1D NumPy array of shape (n_queries,) containing the number of items per query,
                                or None if pointwise loss is used.
            - edges: The edges used for discretization, or None if not applicable.
            - bin_means: A 1D NumPy array of shape (n_bins,) containing the mean density value for each bin,
                    or None if not applicable. Normalized to [0.0, 1.0] range for ranking objectives.

        """
        if self.loss_is_pointwise:
            # Flatten features and labels for pointwise loss
            X = np.stack([features[name].detach().cpu().numpy() for name in self.config.used_features], axis=1)
            y = labels.detach().cpu().numpy().reshape(-1)
            bucket_occupancy = features.get('bucket_occupancy')
            w = (
                features['bucket_occupancy'].detach().cpu().numpy().reshape(-1)
                if bucket_occupancy is not None
                else None
            )
            return X, y, w, None, None, None

        # n_queries, n_items, n_features
        X_3d = np.stack([features[name].detach().cpu().numpy() for name in self.config.used_features], axis=2)
        # n_queries, n_items
        y_2d = labels.detach().cpu().numpy()

        n_queries, _, _ = X_3d.shape

        n_bins = self.n_bins

        if edges is None:
            y_nonzero = y_2d[y_2d > 0]
            effective_bins = max(1, n_bins - 1)
            quantiles = np.linspace(0, 100, effective_bins + 1)
            edges = np.percentile(y_nonzero, quantiles)
            edges = np.unique(edges)

        MAX_ZEROS_ALLOWED = 3000

        new_X_list = []
        new_y_list = []
        new_groups = []

        generator = np.random.default_rng(seed=SEED)

        # Track true density target values per bin to compute empirical mean gains
        bin_accumulators = {i: [] for i in range(n_bins)}
        bin_accumulators[0].append(0.0)

        for i in range(n_queries):
            q_X = X_3d[i]
            q_y = y_2d[i]

            nonzero_indices = np.where(q_y > 0)[0]
            zero_indices = np.where(q_y == 0)[0]

            if len(zero_indices) > MAX_ZEROS_ALLOWED:
                sampled_zeros = generator.choice(zero_indices, size=MAX_ZEROS_ALLOWED, replace=False)
                keep_indices = np.sort(np.concatenate([nonzero_indices, sampled_zeros]))
                q_X = q_X[keep_indices]
                q_y = q_y[keep_indices]
                nonzero_indices = np.where(q_y > 0)[0]

            q_y_disc = np.zeros_like(q_y, dtype=int)

            if len(nonzero_indices) > 0:
                q_y_nonzeros = q_y[nonzero_indices]

                if len(edges) > 1:
                    edges[0] -= 1e-8
                    edges[-1] += 1e-8
                    disc_nonzeros = np.digitize(q_y_nonzeros, edges)
                    disc_nonzeros = np.clip(disc_nonzeros, 1, n_bins - 1).astype(int)
                    q_y_disc[nonzero_indices] = disc_nonzeros
                else:
                    q_y_disc[nonzero_indices] = 1

            # Accumulate true density values per bin
            for val, disc_val in zip(q_y, q_y_disc, strict=False):
                bin_accumulators[int(disc_val)].append(float(val))

            new_X_list.append(q_X)
            new_y_list.append(q_y_disc)
            new_groups.append(len(q_y_disc))

        X_final = np.concatenate(new_X_list, axis=0)
        y_final = np.concatenate(new_y_list, axis=0)
        group_final = np.array(new_groups)

        # Compute empirical mean density for each bin (bounded safely within [0.0, 1.0])
        bin_means = np.zeros(n_bins)
        for b_idx in range(n_bins):
            vals = bin_accumulators[b_idx]
            if len(vals) > 0:
                bin_means[b_idx] = float(np.mean(vals))
            else:
                bin_means[b_idx] = float(b_idx) / (n_bins - 1)  # Fallback monotonic spacing

        # Ensure gains are strictly sorted/monotonic
        bin_means = np.sort(bin_means)

        max_val = bin_means[-1]
        if max_val > 0:
            # Scale them so the highest bin equals 1.0
            bin_means = bin_means / max_val

        return X_final, y_final, None, group_final, edges, bin_means

    @override
    def fit(self, features: dict[str, Tensor], labels: Tensor) -> RegressorTrainingStatistics:
        """Fit the GBDT model to the given data."""
        self._init_model()  # Reinitialize model parameters

        stats = self.partial_fit(features, labels)
        stats.is_retraining = False

        self.trained = stats.success

        return stats

    @override
    def partial_fit(self, features: dict[str, Tensor], labels: Tensor) -> RegressorTrainingStatistics:
        """Fit or retraining the GBDT model, supporting query groups for ranking objectives."""
        if self.frozen in ['all', 'mlp', 'gbdt']:
            return get_empty_regressor_training_stats()

        if self.loss_is_pointwise:
            features = self._flatten_features(features)
            labels = labels.reshape(-1)

        val_features, val_labels = None, None
        X_val, y_val, _, val_group = None, None, None, None
        patience = 0

        if self.early_stopping is not None:
            features, labels, val_features, val_labels = self._split_train_val(features, labels)
            patience = self.early_stopping.patience

        X, y, _, group, edges, bin_means = self._prepare_data(features, labels)

        if self.early_stopping is not None:
            X_val, y_val, _, val_group, _, _ = self._prepare_data(val_features, val_labels, edges=edges)

        callbacks = []
        if self.early_stopping is not None:
            callbacks.append(lgb.early_stopping(patience, first_metric_only=False, verbose=False))

        if self.is_ranker and bin_means is not None:
            self.model.set_params(
                label_gain=bin_means.tolist(),
            )

        s = time.time()

        kwargs = {
            'eval_X': (X_val, X) if X_val is not None else X,
            'eval_y': (y_val, y) if y_val is not None else y,
            'eval_names': ['validation', 'training'] if X_val is not None else ['training'],
            'callbacks': callbacks,
            'init_model': self.model if self.trained else None,
        }

        if self.is_ranker:
            kwargs['group'] = group
            kwargs['eval_group'] = [val_group, group] if val_group is not None else None
            kwargs['eval_at'] = [5, 15, 25]
        # else:
        #     kwargs['sample_weight'] = w
        #     kwargs['eval_sample_weight'] = [w_val, w] if w_val is not None else [w]

        self.model.fit(
            X,
            y,
            **kwargs,
        )

        training_time = time.time() - s
        self.trained = True

        logger.debug('Finished training the GBDTRegressor.')

        train_losses = []
        val_losses = []

        if hasattr(self.model, 'evals_result_') and self.model.evals_result_:
            evals_res = self.model.evals_result_

            if self.early_stopping is not None:
                metric_name = next(iter(evals_res['validation'].keys()))
                val_losses = [float(x) for x in evals_res['validation'][metric_name]]

            metric_name = next(iter(evals_res['training'].keys()))
            train_losses = [float(x) for x in evals_res['training'][metric_name]]

        return RegressorTrainingStatistics(
            success=True,
            is_retraining=True,
            training_time=training_time,
            stopped_epoch=self.model.best_iteration_
            if self.model.best_iteration_ is not None
            else self.config.train_config.epochs,
            train_losses=train_losses,
            val_losses=val_losses,
        )

    @override
    def predict(self, features: dict[str, Tensor]) -> Tensor:
        """Run the GBDT model and return predicted scores as a PyTorch Tensor."""
        self.router.wait_for_training()
        first_tensor = next(iter(features.values()))
        original_shape = first_tensor.shape

        if not self.trained:
            return torch.zeros(original_shape, dtype=torch.float32, device=first_tensor.device)

        flat_features = self._flatten_features(features)
        X = np.stack([flat_features[name].detach().cpu().numpy() for name in self.config.used_features], axis=1)

        preds = self.model.predict(X)
        return torch.tensor(preds, dtype=torch.float32, device=first_tensor.device).reshape(original_shape)

    @override
    def forward(self, features: dict[str, Tensor]) -> Tensor:
        return self.predict(features)

    @override
    def get_model_analysis(self, features: dict[str, Tensor], labels: Tensor) -> dict[str, Any]:
        """Return a dictionary containing analysis of the model, e.g. permutation importance of features, etc.

        Args:
            features: A dictionary of feature tensors of shape (n_samples,).
            labels: Target values of shape (n_samples,).

        Returns:
            A dictionary containing analysis of the model.

        """
        analysis = self._get_model_analysis_shared(features, labels)
        analysis.update(self._get_model_analysis_gbdt())
        return analysis

    def _get_model_analysis_shared(self, features: dict[str, Tensor], labels: Tensor) -> dict[str, Any]:
        """Return a dictionary containing analysis of the model, e.g. permutation importance of features, etc.

        Args:
            features: A dictionary of feature tensors of shape (n_samples,).
            labels: Target values of shape (n_samples,).

        Returns:
            A dictionary containing analysis of the model.

        """
        if self.loss_is_pointwise:
            features = self._flatten_features(features)
            labels = labels.reshape(-1)
        return {
            # 'permutation_importance': self._permutation_importance(
            #     features=features,
            #     labels=labels,
            # ),
        }

    def _get_model_analysis_gbdt(self) -> dict[str, Any]:
        """Return a dictionary containing analysis of the GBDT model, e.g. feature importances, etc.

        Args:
            features: A dictionary of feature tensors of shape (n_samples,).
            labels: Target values of shape (n_samples,).

        Returns:
            A dictionary containing analysis of the GBDT model.

        """
        importance = dict(
            zip(
                self.config.used_features,
                zip(
                    self.model.booster_.feature_importance(importance_type='split'),
                    self.model.booster_.feature_importance(importance_type='gain'),
                    strict=True,
                ),
                strict=True,
            )
        )
        return {
            'gbdt': {
                **importance,
            },
        }

    def _permutation_importance(
        self,
        features: dict[str, Tensor],
        labels: Tensor,
        n_repeats: int = 10,
    ) -> dict[str, tuple[float, float]]:
        logger.debug('Computing permutation importance...')
        loss_fn_kwargs = self.config.loss_fn_params
        loss_fn = self.config.loss_fn(**loss_fn_kwargs)

        def step(features: dict[str, Tensor], labels: Tensor) -> float:
            predictions = self.predict(features)
            if self.config.loss_fn.__name__ == 'MarginRankingLoss':
                q_indices, i, j, targets = self._make_pairs(labels)
                return loss_fn(
                    predictions[q_indices, i],
                    predictions[q_indices, j],
                    targets,
                )
            return loss_fn(predictions, labels).item()

        with torch.no_grad():
            baseline = step(features, labels)

        results = {}

        for feature_name in self.config.used_features:
            losses = []

            for _ in range(n_repeats):
                permuted = {k: v.clone() for k, v in features.items()}

                perm = torch.randperm(
                    len(labels),
                    device=labels.device,
                )

                permuted[feature_name] = permuted[feature_name][perm]

                with torch.no_grad():
                    loss = step(permuted, labels)

                losses.append(loss)

            results[feature_name] = (
                float(np.mean(losses) - baseline),
                float(np.std(losses)),
            )

        return results

    @override
    def get_allocated_memory(self) -> int:
        """Return the total memory allocated. This tries to approximate it by using size of the serialized string."""
        return len(self.model.booster_.model_to_string().encode('utf-8')) if self.trained else 0
