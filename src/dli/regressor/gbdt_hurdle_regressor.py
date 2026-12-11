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


class GBDTHurdleRegressor(Regressor):
    """A Gradient Boosted Decision Tree regressor (using LightGBM) for bucket density prediction."""

    @property
    @override
    def loss_is_pointwise(self) -> bool:
        return True

    def __init__(self, config: RegressorConfig, router: Router) -> None:
        super().__init__(config, router)
        if getattr(self.config, 'scale', 'none') in ['features', 'labels', 'both']:
            message = (
                'Scale should not be used with GBDTRegressor. '
                'Tree-based models are scale-invariant and do not support MLP-style scaling.'
            )
            raise ValueError(message)

        assert self.loss_is_pointwise, 'GBDTHurdleRegressor only supports pointwise loss functions (e.g., MSE). '

        self._init_model()

    def _init_model(self) -> None:
        """Initialize LightGBM parameters from config."""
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

        self.classification_model = lgb.LGBMClassifier(objective='binary', **common_params)
        self.regression_model = lgb.LGBMRegressor(objective='xentropy', **common_params)

        self.trained = False

    def _prepare_data(
        self,
        features: dict[str, Tensor],
        labels: Tensor,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Convert feature dict and labels tensors to 2D NumPy arrays for LightGBM.

        Args:
            features: A dictionary of feature tensors of shape (n_samples,).
            labels: Target values of shape (n_samples,).

        Returns:
            A tuple containing:
            - X_classification: A 2D NumPy array of shape (n_samples, n_features) containing the feature values.
            - y_classification: A 1D NumPy array of shape (n_samples,)
                containing the binary classification target values (1 if label > 0, else 0).
            - X_regression: A 2D NumPy array of shape (n_nonzero, n_features) containing the feature values.
            - y_regression: A 1D NumPy array of shape (n_nonzero,) containing the regression target values.
            - w_regression: A 1D NumPy array of shape (n_nonzero,) containing the weights for regression samples.

        """
        bucket_occupancy = features['bucket_occupancy'].detach().cpu().numpy()

        X_classification = np.stack(
            [features[name].detach().cpu().numpy() for name in self.config.used_features],
            axis=1,
        )
        y = labels.detach().cpu().numpy().reshape(-1)
        nonzero_mask = y > 0
        y_classification = nonzero_mask.astype(int)  # Binary classification target: 1 if label > 0, else 0

        X_regression = X_classification[nonzero_mask, :]
        y_regression = y[nonzero_mask]
        w_regression = bucket_occupancy[nonzero_mask]

        return X_classification, y_classification, X_regression, y_regression, w_regression

    @override
    def fit(self, features: dict[str, Tensor], labels: Tensor) -> RegressorTrainingStatistics:
        """Fit the GBDT model to the given data."""
        self._init_model()  # Reinitialize model parameters

        stats = self.partial_fit(features, labels)
        stats.is_retraining = False

        self.trained = stats.success

        return stats

    @override
    def partial_fit(self, features: dict[str, Tensor], labels: Tensor) -> RegressorTrainingStatistics:  # noqa: PLR0915
        """Fit or retraining the GBDT model, supporting query groups for ranking objectives."""
        if self.frozen in ['all', 'mlp', 'gbdt']:
            return get_empty_regressor_training_stats()

        features = self._flatten_features(features)
        labels = labels.reshape(-1)

        val_features, val_labels = None, None
        X_val_class, y_val_class, X_val_regr, y_val_regr, w_val_regr = None, None, None, None, None
        patience = 0

        if self.early_stopping is not None:
            features, labels, val_features, val_labels = self._split_train_val(
                features, labels, maintain_nonzero_ratio=True
            )
            patience = self.early_stopping.patience

        X_class, y_class, X_regr, y_regr, w_regr = self._prepare_data(features, labels)

        if len(y_regr) == 0:
            logger.warning('No non-zero targets present in batch for Hurdle Regressor training.')
            return get_empty_regressor_training_stats()

        if self.early_stopping is not None:
            X_val_class, y_val_class, X_val_regr, y_val_regr, w_val_regr = self._prepare_data(val_features, val_labels)

        callbacks = []
        if self.early_stopping is not None:
            callbacks.append(lgb.early_stopping(patience, first_metric_only=False, verbose=False))

        s = time.time()

        kwargs = {
            # 'eval_X': (X_val, X) if X_val is not None else X,
            # 'eval_y': (y_val, y) if y_val is not None else y,
            'eval_names': (['validation', 'training'] if X_val_class is not None else ['training']),
            'callbacks': callbacks,
            # 'init_model': self.model if self.trained else None,
        }

        classification_kwargs = kwargs.copy()
        classification_kwargs['eval_X'] = (X_val_class, X_class) if X_val_class is not None else X_class
        classification_kwargs['eval_y'] = (y_val_class, y_class) if X_val_class is not None else y_class
        classification_kwargs['init_model'] = self.classification_model if self.trained else None

        self.classification_model.fit(
            X_class,
            y_class,
            **classification_kwargs,
        )

        classification_training_time = time.time() - s

        regression_kwargs = kwargs.copy()
        regression_kwargs['eval_X'] = (X_val_regr, X_regr) if X_val_regr is not None else X_regr
        regression_kwargs['eval_y'] = (y_val_regr, y_regr) if X_val_regr is not None else y_regr
        regression_kwargs['eval_sample_weight'] = [w_val_regr, w_regr] if X_val_regr is not None else [w_regr]
        regression_kwargs['init_model'] = self.regression_model if self.trained else None

        self.regression_model.fit(
            X_regr,
            y_regr,
            sample_weight=w_regr,
            **regression_kwargs,
        )

        regression_training_time = time.time() - s - classification_training_time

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

        if hasattr(self.regression_model, 'evals_result_') and self.regression_model.evals_result_:
            evals_res = self.regression_model.evals_result_

            if self.early_stopping is not None:
                metric_name = next(iter(evals_res['validation'].keys()))
                ranking_val_losses.extend([float(x) for x in evals_res['validation'][metric_name]])

            metric_name = next(iter(evals_res['training'].keys()))
            ranking_train_losses.extend([float(x) for x in evals_res['training'][metric_name]])

        return RegressorTrainingStatistics(
            success=True,
            is_retraining=True,
            training_time=training_time,
            stopped_epoch=(
                self.classification_model.best_iteration_ * 1_000 + self.regression_model.best_iteration_
                if self.regression_model.best_iteration_ is not None
                else self.config.train_config.epochs
            ),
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
                    val_losses=classification_val_losses or None,
                ),
                'regression': RegressorTrainingStatistics(
                    success=True,
                    is_retraining=True,
                    training_time=regression_training_time,
                    stopped_epoch=self.regression_model.best_iteration_
                    if self.regression_model.best_iteration_ is not None
                    else self.config.train_config.epochs,
                    train_losses=ranking_train_losses,
                    val_losses=ranking_val_losses or None,
                ),
            },
        )

    @override
    def predict(self, features: dict[str, Tensor]) -> Tensor:
        """Run the GBDT Hurdle model and return predicted scores as a PyTorch Tensor."""
        self.router.wait_for_training()
        first_tensor = next(iter(features.values()))
        original_shape = first_tensor.shape

        if not self.trained:
            return torch.zeros(original_shape, dtype=torch.float32, device=first_tensor.device)

        flat_features = self._flatten_features(features)
        X = np.stack(
            [flat_features[name].detach().cpu().numpy() for name in self.config.used_features],
            axis=1,
        )

        # bucket_occupancy = flat_features['bucket_occupancy'].numpy()

        # Stage 1: P(y > 0 | x)
        class_probs = self.classification_model.predict_proba(X)[:, 1]

        # Stage 2: E[y | y > 0, x] (Ensure non-negativity and clip to bucket occupancy)
        preds = self.regression_model.predict(X)

        # Hurdle Model output: P(y > 0) * E[y | y > 0]
        scores = class_probs * preds

        return torch.tensor(scores, dtype=torch.float32, device=first_tensor.device).reshape(original_shape)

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
        regression_model_importance = dict(
            zip(
                [f'regression_{name}' for name in self.config.used_features],
                zip(
                    self.regression_model.booster_.feature_importance(importance_type='split'),
                    self.regression_model.booster_.feature_importance(importance_type='gain'),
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
                **regression_model_importance,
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
            len(self.regression_model.booster_.model_to_string().encode('utf-8'))
            + len(self.classification_model.booster_.model_to_string().encode('utf-8'))
            if self.trained
            else 0
        )
