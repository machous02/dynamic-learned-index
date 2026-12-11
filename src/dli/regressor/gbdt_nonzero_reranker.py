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


class GBDTNonZeroReranker(Regressor):
    """A Gradient Boosted Decision Tree regressor (using LightGBM) for bucket density prediction."""

    @property
    @override
    def loss_is_pointwise(self) -> bool:
        return False

    def __init__(self, config: RegressorConfig, router: Router) -> None:
        super().__init__(config, router)
        if getattr(self.config, 'scale', 'none') in ['features', 'labels', 'both']:
            message = (
                'Scale should not be used with GBDTRegressor. '
                'Tree-based models are scale-invariant and do not support MLP-style scaling.'
            )
            raise ValueError(message)

        self.n_bins = 5

        self._init_model()

    def _init_model(self) -> None:
        """Initialize LightGBM parameters from config."""
        common_params = {
            # 'learning_rate': self.config.train_config.lr,
            # 'n_estimators': self.config.train_config.epochs,
            'min_child_samples': 5,
            'num_leaves': 15,
            'reg_alpha': 0.1,
            'reg_lambda': 0.1,
            'verbose': -1,
            'random_state': SEED,
            'n_jobs': self.router.index.config.num_threads,
        }

        self.classification_model = lgb.LGBMClassifier(
            objective='binary',
            metric='average_precision',
            is_unbalance=False,
            learning_rate=0.2,
            n_estimators=30,
            **common_params,
        )
        self.ranking_model = lgb.LGBMRanker(
            objective='lambdarank', learning_rate=0.01, n_estimators=10, **common_params
        )

        self.pos_weight: float = 1.0
        self.target_true_prob: float = 0.3  # True posterior P(y > 0 | x) cutoff to separate non-zeros from zeros

        self.trained = False

    def _prepare_data(  # noqa: C901, PLR0912, PLR0915
        self,
        features: dict[str, Tensor],
        labels: Tensor,
        *,
        edges: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Convert feature dict and labels tensors to 2D NumPy arrays for two-stage LightGBM.

        Args:
            features: A dictionary of feature tensors of shape (n_queries, n_items).
            labels: Target values of shape (n_queries, n_items).
            edges: Optional array of edges for discretization of non-zero targets.

        Returns:
            A tuple containing:
            - X_classification: 2D array of shape (n_samples, n_features) for all items.
            - y_classification: 1D binary array of shape (n_samples,) (1 if label > 0, else 0).
            - X_ranking: 2D array of shape (n_nonzero, n_features) for non-zero items only.
            - y_ranking: 1D integer array of shape (n_nonzero,) with 0-indexed relevance bins [0, n_bins - 1].
            - group_ranking: 1D array of shape (n_valid_queries,) with non-zero item counts per query.
            - edges_ranking: The edges used for discretization.
            - bin_means_ranking: 1D array of shape (n_bins,) containing normalized mean target per bin in (0.0, 1.0].

        """
        level_ids = features['level_index'].detach().cpu().numpy().reshape(-1)

        # Shape: (n_queries, n_items, n_features)
        X_3d = np.stack([features[name].detach().cpu().numpy() for name in self.config.used_features], axis=2)
        # Shape: (n_queries, n_items)
        y_2d = labels.detach().cpu().numpy()

        n_queries, n_items, n_features = X_3d.shape

        # 1. Prepare full dataset for binary classification (zeros + non-zeros)
        X_flat = X_3d.reshape(n_queries * n_items, n_features)
        y_flat = (y_2d.reshape(-1) > 0).astype(int)

        pos_idx = np.where(y_flat == 1)[0]
        neg_mask = y_flat == 0

        if neg_mask.sum() == 0:
            X_classification = X_flat
            y_classification = y_flat

        else:
            keep_indices = [pos_idx]
            keep_weights = [np.ones(len(pos_idx), dtype=np.float32)]

            unique_levels = np.unique(level_ids[neg_mask])
            level_neg_groups = [np.where(neg_mask & (level_ids == lvl))[0] for lvl in unique_levels]
            level_neg_groups.sort(key=len)

            remaining_budget = int(n_queries * max(unique_levels) * 30)
            rng = np.random.default_rng(SEED)

            for i, lvl_neg in enumerate(level_neg_groups):
                n_neg_lvl = len(lvl_neg)
                if n_neg_lvl == 0:
                    continue

                remaining_levels = len(level_neg_groups) - i
                quota = remaining_budget // remaining_levels

                if n_neg_lvl > quota:
                    sampled = rng.choice(lvl_neg, size=quota, replace=False)
                    weight = np.float32(n_neg_lvl / quota)
                else:
                    sampled = lvl_neg
                    weight = np.float32(1.0)

                keep_indices.append(sampled)
                keep_weights.append(np.full(len(sampled), weight, dtype=np.float32))
                remaining_budget -= len(sampled)

            all_keep = np.concatenate(keep_indices)
            X_classification = X_flat[all_keep]
            y_classification = y_flat[all_keep]
            w_classification = np.concatenate(keep_weights)

            # Normalize weights to mean=1.0 to prevent Hessian spikes when deep levels have high weights
            w_classification /= w_classification.mean()

        if edges is None:
            n_pos = int(np.sum(y_classification == 1))
            n_neg = int(np.sum(y_classification == 0))
            if n_pos > 0:
                self.pos_weight = n_neg / n_pos

        # 2. Prepare non-zero dataset for LambdaRank (0-indexed relevance bins: 0 .. n_bins - 1)
        n_bins = self.n_bins

        if edges is None:
            y_nonzero_all = y_2d[y_2d > 0]
            if len(y_nonzero_all) > 0:
                # n_bins + 1 quantile edges define n_bins non-zero intervals
                quantiles = np.linspace(0, 100, n_bins + 1)
                edges = np.unique(np.percentile(y_nonzero_all, quantiles))
            else:
                edges = np.array([0.0, 1.0])

        # Pad boundary edges once outside the loop so np.digitize includes endpoints cleanly
        padded_edges = edges.copy()
        if len(padded_edges) > 1:
            padded_edges[0] -= 1e-8
            padded_edges[-1] += 1e-8

        ranking_X_list: list[np.ndarray] = []
        ranking_y_list: list[np.ndarray] = []
        ranking_groups: list[int] = []

        # Track true target values per non-zero bin to compute empirical mean gains
        bin_accumulators: dict[int, list[float]] = {b: [] for b in range(n_bins)}

        for i in range(n_queries):
            q_X = X_3d[i]
            q_y = y_2d[i]

            nonzero_indices = np.where(q_y > 0)[0]
            if len(nonzero_indices) == 0:
                continue

            q_X_nz = q_X[nonzero_indices]
            q_y_nz = q_y[nonzero_indices]

            if len(padded_edges) > 1:
                # np.digitize returns 1 .. len(padded_edges)-1; subtract 1 for 0-indexed bins [0, n_bins - 1]
                disc_nonzeros = np.clip(np.digitize(q_y_nz, padded_edges) - 1, 0, n_bins - 1).astype(int)
            else:
                disc_nonzeros = np.zeros_like(q_y_nz, dtype=int)

            for val, disc_val in zip(q_y_nz, disc_nonzeros, strict=False):
                bin_accumulators[int(disc_val)].append(float(val))

            ranking_X_list.append(q_X_nz)
            ranking_y_list.append(disc_nonzeros)
            ranking_groups.append(len(disc_nonzeros))

        if ranking_X_list:
            X_ranking = np.concatenate(ranking_X_list, axis=0)
            y_ranking = np.concatenate(ranking_y_list, axis=0)
            group_ranking = np.array(ranking_groups, dtype=int)
        else:
            X_ranking = np.empty((0, n_features), dtype=X_3d.dtype)
            y_ranking = np.empty((0,), dtype=int)
            group_ranking = np.empty((0,), dtype=int)

        # Compute empirical mean target for each non-zero bin (normalized so highest bin = 1.0)
        bin_means = np.zeros(n_bins)
        for b_idx in range(n_bins):
            vals = bin_accumulators[b_idx]
            if len(vals) > 0:
                bin_means[b_idx] = float(np.mean(vals))
            else:
                bin_means[b_idx] = float(b_idx + 1) / n_bins

        bin_means = np.sort(bin_means)
        max_val = bin_means[-1]
        if max_val > 0:
            bin_means = bin_means / max_val

        return (
            X_classification,
            y_classification,
            X_ranking,
            y_ranking,
            group_ranking,
            edges,
            bin_means,
        )

    @override
    def fit(self, features: dict[str, Tensor], labels: Tensor) -> RegressorTrainingStatistics:
        """Fit the GBDT model to the given data."""
        self._init_model()  # Reinitialize model parameters

        stats = self.partial_fit(features, labels)
        stats.is_retraining = False

        self.trained = stats.success

        return stats

    @override
    def partial_fit(self, features: dict[str, Tensor], labels: Tensor) -> RegressorTrainingStatistics:  # noqa: C901, PLR0915
        """Fit or retraining the GBDT model, supporting query groups for ranking objectives."""
        if self.frozen in ['all', 'mlp', 'gbdt']:
            return get_empty_regressor_training_stats()

        # features = self._flatten_features(features)
        # labels = labels.reshape(-1)

        val_features, val_labels = None, None
        X_val_class, y_val_class, X_val_rank, y_val_rank, val_group_rank = None, None, None, None, None
        patience = 0

        if self.early_stopping is not None:
            features, labels, val_features, val_labels = self._split_train_val(
                features,
                labels,
            )
            patience = self.early_stopping.patience

        X_class, y_class, X_rank, y_rank, group_rank, edges, bin_means = self._prepare_data(features, labels)

        if len(y_rank) == 0:
            logger.warning('No non-zero targets present in batch for Ranker training.')
            return get_empty_regressor_training_stats()

        if self.early_stopping is not None:
            X_val_class, y_val_class, X_val_rank, y_val_rank, val_group_rank, _, _ = self._prepare_data(
                val_features, val_labels, edges=edges
            )

        self.ranking_model.set_params(
            label_gain=bin_means.tolist(),
        )

        s = time.time()

        kwargs = {
            # 'eval_X': (X_val, X) if X_val is not None else X,
            # 'eval_y': (y_val, y) if y_val is not None else y,
            'eval_names': ['validation', 'training'] if X_val_class is not None else ['training'],
            # 'callbacks': callbacks,
            # 'init_model': self.model if self.trained else None,
        }

        classification_kwargs = kwargs.copy()
        classification_kwargs['eval_X'] = (X_val_class, X_class) if X_val_class is not None else X_class
        classification_kwargs['eval_y'] = (y_val_class, y_class) if X_val_class is not None else y_class
        classification_kwargs['init_model'] = self.classification_model if self.trained else None

        if self.early_stopping is not None:
            classification_kwargs['callbacks'] = [lgb.early_stopping(patience, first_metric_only=True, verbose=False)]

        self.classification_model.fit(
            X_class,
            y_class,
            **classification_kwargs,
        )

        classification_training_time = time.time() - s

        ranking_kwargs = kwargs.copy()
        ranking_kwargs['eval_X'] = (X_val_rank, X_rank) if X_val_rank is not None else X_rank
        ranking_kwargs['eval_y'] = (y_val_rank, y_rank) if X_val_rank is not None else y_rank
        ranking_kwargs['init_model'] = self.ranking_model if self.trained else None
        ranking_kwargs['group'] = group_rank
        ranking_kwargs['eval_group'] = [val_group_rank, group_rank] if val_group_rank is not None else None
        # kwargs['eval_at'] = [5, 15, 25]

        if self.early_stopping is not None:
            ranking_kwargs['callbacks'] = [lgb.early_stopping(patience, first_metric_only=False, verbose=False)]

        self.ranking_model.fit(
            X_rank,
            y_rank,
            **ranking_kwargs,
        )

        ranking_training_time = time.time() - s - classification_training_time

        training_time = time.time() - s
        self.trained = True

        logger.debug('Finished training the GBDTRegressor.')

        classification_train_losses = []
        ranking_train_losses = []
        classification_val_losses = []
        ranking_val_losses = []

        if hasattr(self.classification_model, 'evals_result_') and self.classification_model.evals_result_:
            evals_res = self.classification_model.evals_result_

            if self.early_stopping is not None:
                metric_name = next(iter(evals_res['validation'].keys()))
                classification_val_losses = [float(x) for x in evals_res['validation'][metric_name]]

            metric_name = next(iter(evals_res['training'].keys()))
            classification_train_losses = [float(x) for x in evals_res['training'][metric_name]]

        if hasattr(self.ranking_model, 'evals_result_') and self.ranking_model.evals_result_:
            evals_res = self.ranking_model.evals_result_

            if self.early_stopping is not None:
                metric_name = next(iter(evals_res['validation'].keys()))
                ranking_val_losses.extend([float(x) for x in evals_res['validation'][metric_name]])

            metric_name = next(iter(evals_res['training'].keys()))
            ranking_train_losses.extend([float(x) for x in evals_res['training'][metric_name]])

        return RegressorTrainingStatistics(
            success=True,
            is_retraining=True,
            training_time=training_time,
            stopped_epoch=self.classification_model.best_iteration_ * 1_000 + self.ranking_model.best_iteration_
            if self.ranking_model.best_iteration_ is not None
            else self.config.train_config.epochs,
            train_losses=classification_train_losses + ranking_train_losses,
            val_losses=classification_val_losses + ranking_val_losses,
            per_model_statistics={
                'classification': RegressorTrainingStatistics(
                    success=True,
                    is_retraining=True,
                    training_time=classification_training_time,
                    stopped_epoch=self.classification_model.best_iteration_
                    if self.classification_model.best_iteration_ is not None
                    else self.config.train_config.epochs,
                    train_losses=classification_train_losses,
                    val_losses=classification_val_losses,
                ),
                'ranking': RegressorTrainingStatistics(
                    success=True,
                    is_retraining=True,
                    training_time=ranking_training_time,
                    stopped_epoch=self.ranking_model.best_iteration_
                    if self.ranking_model.best_iteration_ is not None
                    else self.config.train_config.epochs,
                    train_losses=ranking_train_losses,
                    val_losses=ranking_val_losses,
                ),
            },
        )

    @override
    def predict(self, features: dict[str, Tensor]) -> Tensor:
        """Run the GBDT Hurdle-Ranker model and return predicted scores as a PyTorch Tensor."""
        self.router.wait_for_training()
        first_tensor = next(iter(features.values()))
        original_shape = first_tensor.shape

        if not self.trained:
            return torch.zeros(original_shape, dtype=torch.float32, device=first_tensor.device)

        flat_features = self._flatten_features(features)
        X = np.stack([flat_features[name].detach().cpu().numpy() for name in self.config.used_features], axis=1)

        # Stage 1: P(y > 0 | x) in [0, 1] (scaled by is_unbalance=True)
        class_probs = self.classification_model.predict_proba(X)[:, 1].astype(np.float32)

        # print(class_probs.min(), class_probs.max(), class_probs.mean(), "classification probabilities min/max/mean")

        # Map target true probability cutoff to the equivalent threshold on unbalanced probabilities
        p_t = self.target_true_prob
        threshold = p_t
        # threshold = float(
        #     np.clip(
        #         (self.pos_weight * p_t) / (self.pos_weight * p_t + (1.0 - p_t)),
        #         0.05,
        #         0.95,
        #     )
        # )
        nonzero_mask = class_probs > threshold

        # print(nonzero_mask.sum(), "non-zero predictions out of", len(nonzero_mask), "total predictions.")

        # Initialize scores with Stage 1 probabilities so predicted zeros are ordered by P(y > 0 | x)
        scores = class_probs.copy()

        if np.any(nonzero_mask):
            # Stage 2: LambdaRank scores (arbitrary real numbers)
            preds = self.ranking_model.predict(X[nonzero_mask, :]).astype(np.float32)

            # Shift ranker scores strictly above threshold, preserving exact LambdaRank ordering
            # while guaranteeing every predicted non-zero ranks higher than every predicted zero.
            shifted_preds = preds - np.min(preds) + (threshold + 1.0)
            scores[nonzero_mask] = shifted_preds

        return torch.tensor(scores.reshape(original_shape), dtype=torch.float32, device=first_tensor.device)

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
        ranking_model_importance = dict(
            zip(
                [f'ranking_{name}' for name in self.config.used_features],
                zip(
                    self.ranking_model.booster_.feature_importance(importance_type='split'),
                    self.ranking_model.booster_.feature_importance(importance_type='gain'),
                    strict=True,
                ),
                strict=True,
            )
        )
        classification_model_importance = dict(
            zip(
                [f'classification_{name}' for name in self.config.used_features],
                zip(
                    self.classification_model.booster_.feature_importance(importance_type='split'),
                    self.classification_model.booster_.feature_importance(importance_type='gain'),
                    strict=True,
                ),
                strict=True,
            )
        )
        return {
            'gbdt': {
                **ranking_model_importance,
                **classification_model_importance,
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
        return (
            len(self.ranking_model.booster_.model_to_string().encode('utf-8'))
            + len(self.classification_model.booster_.model_to_string().encode('utf-8'))
            if self.trained
            else 0
        )
