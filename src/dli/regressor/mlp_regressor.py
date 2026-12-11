import time
from typing import Any, override

import numpy as np
import torch
from captum.attr import IntegratedGradients
from loguru import logger
from sklearn.preprocessing import StandardScaler
from torch import Tensor
from torch.nn import Linear, ReLU, Sequential
from torch.optim import Adam
from torch.utils.data import DataLoader, WeightedRandomSampler

from dli.config import RegressorConfig
from dli.feature_labeled_dataset import FeatureLabeledDataset
from dli.regressor.regressor import Regressor
from dli.router import Router
from dli.router.training_canceled import TrainingCanceledError
from dli.statistic import (
    RegressorTrainingStatistics,
    get_empty_regressor_training_stats,
)
from dli.utils import get_model_size


class MLPRegressor(Regressor):
    """A multi-layer perceptron regressor initialized to mimic the Model Driven Normalized search strategy."""

    def __init__(self, config: RegressorConfig, router: Router) -> None:
        super().__init__(config, router)

        self._init_model()

    # ==================================================================
    # ============================== INIT ==============================
    # ==================================================================

    def _init_model(self) -> None:
        """Initialize the model parameters and optimizer."""
        self._init_scaler()
        self._init_mlp()
        self._init_optimizer()
        self._init_loss()
        self.trained = False

    def _init_mlp(self) -> None:
        """Initialize the mlp model."""
        # The MLP path
        n_input_neurons = len(self.config.used_features)
        n_output_neurons = 1
        hidden_layers = self.config.hidden_layers

        # Build the MLP architecture
        previous_output = n_input_neurons
        layers = []
        for n_hidden_neurons in hidden_layers:
            layers.append(Linear(previous_output, n_hidden_neurons))
            previous_output = n_hidden_neurons
            layers.append(ReLU())

        layers.append(Linear(previous_output, n_output_neurons))

        self.mlp = Sequential(*layers)

        if self.frozen in ['all', 'mlp']:
            for param in self.mlp.parameters():
                param.requires_grad = False

    def _init_optimizer(self) -> None:
        """Initialize the optimizer."""
        self.optimizer = Adam(params=list(self.parameters()), lr=self.lr)

    def _init_loss(self) -> None:
        """Initialize the loss function."""
        loss_fn_kwargs = self.config.loss_fn_params
        self.loss_fn = self.config.loss_fn(**loss_fn_kwargs)

    def _init_scaler(self) -> None:
        """Initialize the StandardScaler for features and labels."""
        self.feature_scaler = StandardScaler()
        self.label_scaler = StandardScaler()

        self.feature_scaler_mean: Tensor | None = None
        self.feature_scaler_scale: Tensor | None = None
        self.label_scaler_mean: Tensor | None = None
        self.label_scaler_scale: Tensor | None = None

    # ==================================================================
    # ============================== FIT ===============================
    # ==================================================================

    @override
    def fit(self, features: dict[str, Tensor], labels: Tensor) -> RegressorTrainingStatistics:
        """Fit the model to the given data.

        Args:
            features: A dictionary of feature tensors of shape (n_queries, n_items).
            labels: Target values of shape (n_queries, n_items).

        Returns:
            The training statistics.

        """
        self._init_model()  # Reinitialize model parameters

        stats = self.partial_fit(features, labels)
        stats.is_retraining = False

        self.trained = stats.success

        return stats

    @override
    def partial_fit(self, features: dict[str, Tensor], labels: Tensor) -> RegressorTrainingStatistics:  # noqa: C901, PLR0915
        """Fit the model to the given data.

        Args:
            features: A dictionary of feature tensors of shape (n_queries, n_items).
            labels: Target values of shape (n_queries, n_items).

        Returns:
            The training statistics.

        """
        # torch.set_num_threads(self.router.config.num_train_threads)
        if self.loss_is_pointwise:
            features = self._flatten_features(features)
            labels = labels.reshape(-1)

        assert next(iter(features.values())).shape[0] == labels.shape[0], (
            'Mismatch in number of samples between features and labels.'
            f' Got {next(iter(features.values())).shape[0]} features and {labels.shape[0]} labels.'
        )

        val_features = {}
        val_labels = torch.tensor([])
        best_val_loss = float('inf')
        patience = 0
        patience_counter = 0
        best_model_state = None

        if self.early_stopping is not None:
            features, labels, val_features, val_labels = self._split_train_val(features, labels)
            patience = self.early_stopping.patience

        if self.frozen in ['all', 'mlp']:
            return get_empty_regressor_training_stats()  # Skip training if the model is frozen

        if self.config.scale in ['features', 'labels', 'both']:
            scaler_features = features if self.loss_is_pointwise else self._flatten_features(features)
            scaler_labels = labels if self.loss_is_pointwise else labels.reshape(-1)
            self._partial_fit_scaler(scaler_features, scaler_labels)

        train_loader = self._get_data_loader(features, labels)

        train_losses = []
        val_losses = []
        _epoch = -1

        # If early stopping is enabled, evaluate the initial validation loss before training
        if self.early_stopping is not None:
            self.eval()
            with torch.no_grad():
                val_loss = self._step(val_features, val_labels).item()
            val_losses.append(val_loss)

            best_val_loss = val_loss
            best_model_state = {k: v.cpu().clone() for k, v in self.state_dict().items()}

        s = time.time()
        for _epoch in range(self.epochs):
            if self.router.training_stop_requested():
                raise TrainingCanceledError

            epoch_train_loss = self._fit_single_epoch(train_loader)
            train_losses.append(epoch_train_loss)

            if self.early_stopping is not None:
                self.eval()
                with torch.no_grad():
                    val_loss = self._step(val_features, val_labels).item()
                val_losses.append(val_loss)

                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    patience_counter = 0
                    best_model_state = {k: v.cpu().clone() for k, v in self.state_dict().items()}
                else:
                    patience_counter += 1
                    if patience_counter >= patience:
                        break

        if best_model_state is not None:
            self.load_state_dict(best_model_state)
            logger.debug(
                f'Loaded best model from epoch {_epoch - patience_counter} with validation loss {best_val_loss:.6f}.'
            )

        logger.debug('Finished training the MLPRegressor.')
        regressor_training_time = time.time() - s

        return RegressorTrainingStatistics(
            success=True,
            is_retraining=True,
            training_time=regressor_training_time,
            stopped_epoch=_epoch,
            train_losses=train_losses,
            val_losses=val_losses,
        )

    def _partial_fit_scaler(self, features: dict[str, Tensor], labels: Tensor) -> None:
        """Incrementally fit StandardScaler on the features used by the MLP."""
        mlp_input = torch.stack([features[name] for name in self.config.used_features], dim=1)

        assert self.feature_scaler is not None, 'MLP feature scaler has not been initialized. Call _fit_scaler first.'
        assert self.label_scaler is not None, 'Label scaler has not been initialized. Call _fit_scaler first.'

        if self.config.scale in ['features', 'both']:
            self.feature_scaler.partial_fit(mlp_input.detach().cpu().numpy())

            self.feature_scaler_mean = torch.tensor(
                self.feature_scaler.mean_,
                dtype=mlp_input.dtype,
                device=mlp_input.device,
            )

            self.feature_scaler_scale = torch.tensor(
                self.feature_scaler.scale_,
                dtype=mlp_input.dtype,
                device=mlp_input.device,
            )

        if self.config.scale in ['labels', 'both']:
            self.label_scaler.partial_fit(labels.detach().cpu().numpy().reshape(-1, 1))

            self.label_scaler_mean = torch.tensor(
                self.label_scaler.mean_,
                dtype=labels.dtype,
                device=labels.device,
            )

            self.label_scaler_scale = torch.tensor(
                self.label_scaler.scale_,
                dtype=labels.dtype,
                device=labels.device,
            )

    def _get_data_loader(self, features: dict[str, Tensor], labels: Tensor) -> DataLoader:
        """Create a DataLoader for the given features and labels.

        Args:
            features: A dictionary of feature tensors of shape (n_samples,).
            labels: Target values of shape (n_samples,).

        Returns:
            A DataLoader for the given features and labels.

        """
        if self.config.train_config.balance:
            if not self.loss_is_pointwise:
                message = 'Balancing is only supported for pointwise loss functions.'
                raise ValueError(message)

            nonzero_mask = labels > 0
            nonzero_no = nonzero_mask.sum().item()
            zero_no = (~nonzero_mask).sum().item()
            weights = torch.zeros_like(labels, dtype=torch.float32)
            if nonzero_no > 0:
                weights[nonzero_mask] = 1.0 / nonzero_no
            if zero_no > 0:
                weights[~nonzero_mask] = 1.0 / zero_no

            sampler = WeightedRandomSampler(weights=weights.tolist(), num_samples=len(weights), replacement=True)

            return DataLoader(
                FeatureLabeledDataset(features, labels),
                batch_size=16,
                sampler=sampler,
            )

        return DataLoader(
            FeatureLabeledDataset(features, labels),
            batch_size=16,
            shuffle=True,
        )

    def _fit_single_epoch(
        self,
        train_loader: DataLoader,
    ) -> float:
        """Perform a single epoch of training on the given DataLoader.

        Args:
            train_loader: DataLoader providing batches of features and labels.

        Returns:
            The average training loss for the epoch.

        """
        self.train()
        epoch_train_loss = 0.0
        num_batches = 0

        for batch_features, batch_labels in train_loader:
            loss = self._fit_single_batch(batch_features, batch_labels)
            epoch_train_loss += loss.item()
            num_batches += 1

        return epoch_train_loss / max(num_batches, 1)

    def _fit_single_batch(self, batch_features: dict[str, Tensor], batch_labels: Tensor) -> Tensor:
        """Perform a single training step on the given batch of features and labels.

        Args:
            batch_features: A dictionary of feature tensors of shape (batch_size,) or (batch_size, n_items).
            batch_labels: True labels of shape (batch_size,) or (batch_size, n_items).

        Returns:
            The loss value for the batch.

        """
        self.optimizer.zero_grad()
        loss = self._step(batch_features, batch_labels)
        loss.backward()
        self.optimizer.step()
        return loss

    # ==================================================================
    # ============================ PREDICT =============================
    # ==================================================================

    @override
    def predict(self, features: dict[str, Tensor]) -> Tensor:
        """Run the model and return the predicted scores.

        Args:
            features: A dictionary of feature tensors of shape (n_queries, n_items).

        Returns:
            ``scores`` of shape ``(n_queries, n_items)``

        """
        self.router.wait_for_training()  # Ensure training is complete before making predictions

        if torch.get_num_threads() > 1:
            logger.warning(
                f'Predicting with {torch.get_num_threads()} threads. '
                'Consider setting the environment variable OMP_NUM_THREADS=1 for better performance.'
            )

        original_shape = next(iter(features.values())).shape

        self.eval()
        with torch.no_grad():
            flat_predictions = self.forward(self._flatten_features(features))

        if self.config.scale in ['labels', 'both']:
            flat_predictions = self._inverse_scale_labels(flat_predictions)

        return flat_predictions.reshape(original_shape)

    # ==================================================================
    # ============================ SHARED ==============================
    # ==================================================================

    @override
    def forward(self, features: dict[str, Tensor]) -> Tensor:
        """Perform a forward pass of the model and return the predicted scores.

        Args:
            features: A dictionary of feature tensors of shape (batch_size,).

        Returns:
            The predicted scores for each bucket. Shape (batch_size,).

        """
        return self._forward_mlp(features)

    def _forward_mlp(self, features: dict[str, Tensor]) -> Tensor:
        """Perform a forward pass through the MLP path.

        Args:
            features: A dictionary of feature tensors of shape (batch_size,).

        Returns:
            The predicted scores from the MLP path. Shape (batch_size,).

        """
        mlp_input = torch.stack([features[name] for name in self.config.used_features], dim=1)
        if self.config.scale in ['features', 'both']:
            mlp_input = self._scale_mlp_input(mlp_input)

        output = self.mlp(mlp_input).squeeze(-1)
        if output.isnan().any():
            message = 'Predictions contain NaN values. Check the model and input features.'
            raise ValueError(message)

        return output

    def _scale_mlp_input(self, mlp_input: Tensor) -> Tensor:
        if self.feature_scaler_mean is None or self.feature_scaler_scale is None:
            message = 'MLP scaler has not been fitted.'
            raise RuntimeError(message)

        return (mlp_input - self.feature_scaler_mean) / (self.feature_scaler_scale + 1e-8)

    def _scale_labels(self, labels: Tensor) -> Tensor:
        if self.label_scaler_mean is None or self.label_scaler_scale is None:
            message = 'Label scaler has not been fitted.'
            raise RuntimeError(message)

        return (labels - self.label_scaler_mean) / (self.label_scaler_scale + 1e-8)

    def _inverse_scale_labels(self, scaled_labels: Tensor) -> Tensor:
        if self.label_scaler_mean is None or self.label_scaler_scale is None:
            message = 'Label scaler has not been fitted.'
            raise RuntimeError(message)

        return scaled_labels * (self.label_scaler_scale + 1e-8) + self.label_scaler_mean

    def _step(self, features: dict[str, Tensor], labels: Tensor) -> Tensor:
        """Perform a forward pass and compute the loss for the given features and labels."""
        if self.loss_is_pointwise:
            assert self.config.loss_fn.__name__ == 'MSELoss', (
                f'Unsupported pointwise loss: {self.config.loss_fn.__name__}'
            )
            predictions = self.forward(features)

            if self.config.scale in ['labels', 'both']:
                labels = self._scale_labels(labels)

            return self.loss_fn(predictions, labels)

        flat_predictions = self.forward(self._flatten_features(features))

        if self.config.scale in ['labels', 'both']:
            flat_predictions = self._inverse_scale_labels(flat_predictions)

        predictions = flat_predictions.reshape(labels.shape)

        if self.config.loss_fn.__name__ == 'MarginRankingLoss':
            q_indices, i, j, targets = self._make_pairs(labels)
            return self.loss_fn(
                predictions[q_indices, i],
                predictions[q_indices, j],
                targets,
            )

        if self.config.loss_fn.__name__ in ['ListNetLoss', 'NeuralNDCGLoss', 'LambdaLoss']:
            return self.loss_fn(predictions, labels)

        raise ValueError(f'Unsupported loss function: {self.config.loss_fn.__name__}')

    # ==================================================================
    # ============================ ANALYSIS ============================
    # ==================================================================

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
        analysis.update(self._get_model_analysis_mlp(features, labels))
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
            'permutation_importance': self._permutation_importance(
                features=features,
                labels=labels,
            ),
        }

    def _get_model_analysis_mlp(self, features: dict[str, Tensor], labels: Tensor) -> dict[str, Any]:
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
            'mlp': {
                'weights': self._get_mlp_weights(),
                'features': self.config.used_features,
            },
            'scaler': {
                'feature_mean': self.feature_scaler_mean.cpu().numpy()
                if self.feature_scaler_mean is not None
                else None,
                'feature_scale': self.feature_scaler_scale.cpu().numpy()
                if self.feature_scaler_scale is not None
                else None,
                'label_mean': self.label_scaler_mean.cpu().numpy() if self.label_scaler_mean is not None else None,
                'label_scale': self.label_scaler_scale.cpu().numpy() if self.label_scaler_scale is not None else None,
                'features': self.config.used_features,
            },
            'integrated_gradients': self._captum_feature_importance(features),
        }

    def _get_mlp_weights(self) -> list[np.ndarray]:
        """Extract MLP layer weight matrices as NumPy arrays.

        Returns:
            A list containing weight matrices for each Linear layer,
            transposed to (in_features, out_features).

        """
        logger.debug('Extracting MLP weights...')
        weights = []
        for module in self.mlp:
            if isinstance(module, Linear):
                # PyTorch stores weights as (out_features, in_features)
                # We transpose (.T) so inputs are rows and outputs are columns
                w = module.weight.detach().cpu().numpy().T
                weights.append(w)
        return weights

    def _permutation_importance(
        self,
        features: dict[str, Tensor],
        labels: Tensor,
        n_repeats: int = 10,
    ) -> dict[str, tuple[float, float]]:
        logger.debug('Computing permutation importance...')
        self.eval()
        with torch.no_grad():
            baseline = self._step(features, labels).item()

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
                    loss = self._step(permuted, labels).item()

                losses.append(loss)

            results[feature_name] = (
                float(np.mean(losses) - baseline),
                float(np.std(losses)),
            )

        return results

    def _captum_feature_importance(self, features: dict[str, Tensor]) -> dict[str, float]:
        logger.debug('Computing feature importance using Captum Integrated Gradients...')
        self.eval()

        # 1. Stack features into a single batch tensor: (N, num_features)
        flat_features = self._flatten_features(features)
        inputs = torch.stack([flat_features[name] for name in self.config.used_features], dim=1)

        # 2. Define a wrapper function for Captum that forwards through the MLP
        def forward_func(x: Tensor) -> Tensor:
            # Unstack inputs back into feature dictionary expected by _scale_mlp_input/mlp
            if self.config.scale in ['features', 'both']:
                x = self._scale_mlp_input(x)
            return self.mlp(x).squeeze(-1)

        # 3. Compute Integrated Gradients relative to a zero baseline
        ig = IntegratedGradients(forward_func)
        baseline = torch.zeros_like(inputs)
        attributions, _ = ig.attribute(inputs, baseline, return_convergence_delta=True)

        # 4. Aggregate importance (e.g., mean absolute attribution across the batch)
        mean_attributions = attributions.abs().mean(dim=0).cpu().numpy()

        return dict(zip(self.config.used_features, mean_attributions, strict=True))

    @override
    def get_allocated_memory(self) -> int:
        """Return the total memory allocated."""
        return get_model_size(self.mlp)
