from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import numpy.typing as npt
import pandas as pd
from loguru import logger


@dataclass
class FoundNeighborsMask:
    """Found neighbors for a single search strategy.

    Attributes:
        strategy: Name of the search strategy.
        found_neighbors: Boolean mask of shape (n_queries, k) indicating which
            ground truth neighbors were found by the search strategy.

    """

    strategy: str
    found_neighbors: npt.NDArray[np.bool]  # shape (n_queries, k)

    @staticmethod
    def from_npz(npz_path: Path) -> list[FoundNeighborsMask]:
        """Load found neighbors masks from a .npz file.

        Args:
            npz_path: Path to the .npz file containing found neighbors masks.

        Returns:
            List of FoundNeighborsMask instances, one for each search strategy.

        """
        with np.load(npz_path) as data:
            return [
                FoundNeighborsMask(strategy=strategy, found_neighbors=found_neighbors)
                for strategy, found_neighbors in data.items()
            ]

    def to_dataframe(self) -> pd.DataFrame:
        """Convert the found neighbors mask to a pandas DataFrame.

        Returns:
            DataFrame with columns 'query_id', 'neighbor_id', and 'found'.

        """
        n_queries, k = self.found_neighbors.shape
        return pd.DataFrame(
            {
                'query_id': np.arange(n_queries).repeat(k),
                'neighbor_id': np.tile(np.arange(k), n_queries),
                'found': self.found_neighbors.flatten(),
                'strategy': self.strategy,
            }
        )


@dataclass
class GroundTruthLocations:
    object_ids: npt.NDArray[np.int64]  # shape (n_queries, k)
    level_ids: npt.NDArray[np.int32]  # shape (n_queries, k)
    bucket_ids: npt.NDArray[np.int32]  # shape (n_queries, k)
    bucket_sizes: npt.NDArray[np.int32]  # shape (n_queries, k)

    @staticmethod
    def from_npz(npz_path: Path) -> GroundTruthLocations:
        """Load ground truth locations from a .npz file.

        Args:
            npz_path: Path to the .npz file containing ground truth locations.

        Returns:
            GroundTruthLocations instance.

        """
        with np.load(npz_path) as data:
            return GroundTruthLocations(
                object_ids=data['oids'],
                level_ids=data['levels'],
                bucket_ids=data['buckets'],
                bucket_sizes=data['bucket_sizes'],
            )

    def to_dataframe(self) -> pd.DataFrame:
        """Convert the ground truth locations to a pandas DataFrame.

        Returns:
            DataFrame with columns 'object_id', 'level_id', 'bucket_id', and 'bucket_size'.

        """
        return pd.DataFrame(
            {
                'query_id': np.arange(self.object_ids.shape[0]).repeat(self.object_ids.shape[1]),
                'object_id': self.object_ids.flatten(),
                'level_id': self.level_ids.flatten(),
                'bucket_id': self.bucket_ids.flatten(),
                'bucket_size': self.bucket_sizes.flatten(),
            }
        )


class IntegratedGradients(dict):
    @staticmethod
    def from_npz(npz_path: Path) -> IntegratedGradients:
        """Load integrated gradients from a .npz file.

        Args:
            npz_path: Path to the .npz file containing integrated gradients.

        """
        with np.load(npz_path) as data:
            return IntegratedGradients(**{f: data[f].item() for f in data.files})


@dataclass
class MLPWeights:
    weights: list[npt.NDArray[np.float32]]  # list of arrays of shape (n_inputs, n_outputs)
    feature_names: list[str]  # list of feature names of shape (n_inputs,)

    @staticmethod
    def from_npz(npz_path: Path) -> MLPWeights:
        """Load MLP weights from a .npz file.

        Args:
            npz_path: Path to the .npz file containing MLP weights.

        """
        with np.load(npz_path) as data:
            feature_names = data['feature_names'].tolist()
            weights = [data[f'layer_{i}'] for i in range(len(data.files) - 1)]  # Exclude 'feature_names'
            return MLPWeights(weights=weights, feature_names=feature_names)


@dataclass
class PermutationImportance:
    means: dict[str, float]  # feature name to mean importance
    stds: dict[str, float]  # feature name to std of importance

    @staticmethod
    def from_npz(npz_path: Path) -> PermutationImportance:
        """Load permutation importance from a .npz file.

        Args:
            npz_path: Path to the .npz file containing permutation importance.

        """
        with np.load(npz_path) as data:
            return PermutationImportance(
                means={f: float(data[f][0]) for f in data.files}, stds={f: float(data[f][1]) for f in data.files}
            )

    def to_dataframe(self) -> pd.DataFrame:
        """Convert the permutation importance to a pandas DataFrame.

        Returns:
            DataFrame with columns 'feature', 'mean', and 'std'.

        """
        return pd.DataFrame(
            {
                'feature': list(self.means.keys()),
                'mean': list(self.means.values()),
                'std': list(self.stds.values()),
            }
        )


@dataclass
class GBDTImportance:
    split: dict[str, float]  # feature name to split importance
    gain: dict[str, float]  # feature name to gain importance

    @staticmethod
    def from_npz(npz_path: Path) -> GBDTImportance:
        """Load GBDT importance from a .npz file.

        Args:
            npz_path: Path to the .npz file containing GBDT importance.

        """
        with np.load(npz_path) as data:
            return GBDTImportance(
                split={f: float(data[f][0]) for f in data.files}, gain={f: float(data[f][1]) for f in data.files}
            )

    def to_dataframe(self) -> pd.DataFrame:
        """Convert the GBDT importance to a pandas DataFrame.

        Returns:
            DataFrame with columns 'feature', 'split', and 'gain'.

        """
        return pd.DataFrame(
            {
                'feature': list(self.split.keys()),
                'split': list(self.split.values()),
                'gain': list(self.gain.values()),
            }
        )


@dataclass
class Scaler:
    feature_means: dict[str, float] | None  # feature name to mean of scaler
    feature_stds: dict[str, float] | None  # feature name to std of scaler
    label_mean: float | None
    label_std: float | None

    @staticmethod
    def from_npz(npz_path: Path) -> Scaler:
        """Load scaler from a .npz file.

        Args:
            npz_path: Path to the .npz file containing scaler.

        """
        with np.load(npz_path) as data:
            features = data['features'].tolist()
            if 'feature_mean' in data and data['feature_mean'].size > 0:
                feature_means, feature_stds = {}, {}
                for i, f in enumerate(features):
                    feature_means[f] = float(data['feature_mean'][i])
                    feature_stds[f] = float(data['feature_scale'][i])
            else:
                feature_means = None
                feature_stds = None

            if 'label_mean' in data and data['label_mean'].size > 0:
                label_mean = float(data['label_mean'].item())
                label_std = float(data['label_scale'].item())
            else:
                label_mean = None
                label_std = None

            return Scaler(
                feature_means=feature_means, feature_stds=feature_stds, label_mean=label_mean, label_std=label_std
            )


@dataclass
class ExperimentBatch:
    experiment: Experiment
    id: int
    found_neighbors: list[FoundNeighborsMask]
    ground_truth_locations: GroundTruthLocations
    compaction_statistics: pd.DataFrame
    per_query_statistics: pd.DataFrame

    wasted_effort: pd.DataFrame | None = None
    router_training_statistics: pd.DataFrame | None = None
    integrated_gradients: IntegratedGradients | None = None
    mlp_weights: MLPWeights | None = None
    permutation_importance: PermutationImportance | None = None
    gbdt_importance: GBDTImportance | None = None
    scaler: Scaler | None = None

    @staticmethod
    def from_dir(batch_dir: Path, experiment: Experiment) -> ExperimentBatch:
        """Load an experiment batch from a directory.

        Args:
            batch_dir: Path to the directory containing the batch data.
            experiment: The parent Experiment instance.

        Returns:
            ExperimentBatch instance.

        """
        batch_id = int(batch_dir.name.split('_')[-1])
        found_neighbors_path = batch_dir / 'found_neighbors.npz'
        ground_truth_path = batch_dir / 'ground_truth_locations.npz'
        compaction_statistics_path = batch_dir / 'compaction_statistics.csv'
        per_query_statistics_path = batch_dir / 'per_query_statistics.csv'

        required_files = [
            found_neighbors_path,
            ground_truth_path,
            compaction_statistics_path,
            per_query_statistics_path,
        ]
        exists_mask = [p.exists() for p in required_files]
        if not all(exists_mask):
            missing_files = [str(p.name) for p, exists in zip(required_files, exists_mask, strict=True) if not exists]
            raise FileNotFoundError(f'Missing {", ".join(missing_files)} in {batch_dir}')

        found_neighbors = FoundNeighborsMask.from_npz(found_neighbors_path)
        ground_truth_locations = GroundTruthLocations.from_npz(ground_truth_path)
        compaction_statistics = pd.read_csv(compaction_statistics_path)
        per_query_statistics = pd.read_csv(per_query_statistics_path)

        wasted_effort_path = batch_dir / 'wasted_effort.csv'
        router_training_statistics_path = batch_dir / 'router_training_statistics.csv'
        integrated_gradients_path = batch_dir / 'integrated_gradients.npz'
        mlp_weights_path = batch_dir / 'mlp_weights.npz'
        permutation_importance_path = batch_dir / 'permutation_importance.npz'
        gbdt_importance_path = batch_dir / 'gbdt_importance.npz'
        scaler_path = batch_dir / 'scaler.npz'

        wasted_effort = None
        router_training_statistics = None
        integrated_gradients = None
        mlp_weights = None
        permutation_importance = None
        gbdt_importance = None
        scaler = None

        if wasted_effort_path.exists():
            wasted_effort = pd.read_csv(wasted_effort_path)
        if router_training_statistics_path.exists():
            router_training_statistics = pd.read_csv(router_training_statistics_path)
        if integrated_gradients_path.exists():
            integrated_gradients = IntegratedGradients.from_npz(integrated_gradients_path)
        if mlp_weights_path.exists():
            mlp_weights = MLPWeights.from_npz(mlp_weights_path)
        if permutation_importance_path.exists():
            permutation_importance = PermutationImportance.from_npz(permutation_importance_path)
        if gbdt_importance_path.exists():
            gbdt_importance = GBDTImportance.from_npz(gbdt_importance_path)
        if scaler_path.exists():
            scaler = Scaler.from_npz(scaler_path)

        return ExperimentBatch(
            experiment=experiment,
            id=batch_id,
            found_neighbors=found_neighbors,
            ground_truth_locations=ground_truth_locations,
            compaction_statistics=compaction_statistics,
            per_query_statistics=per_query_statistics,
            router_training_statistics=router_training_statistics,
            wasted_effort=wasted_effort,
            integrated_gradients=integrated_gradients,
            mlp_weights=mlp_weights,
            permutation_importance=permutation_importance,
            gbdt_importance=gbdt_importance,
            scaler=scaler,
        )


@dataclass
class Experiment:
    id: str
    path: Path
    config: dict
    search: pd.DataFrame
    insert: pd.DataFrame
    batches: dict[int, ExperimentBatch | None]  # batch_id to ExperimentBatch or None if not loaded

    @staticmethod
    def parse_experiment_config(exp_dir: Path) -> dict:  # noqa: C901, PLR0912
        """Parse ``experiment_config.txt`` and return a flat metadata dict.

        All fields are extracted with regex from the pprint representation of
        ``ExperimentConfig``.  Missing fields are simply omitted from the result.

        Args:
            exp_dir: Path to a single experiment result directory.

        Returns:
            Dict of metadata columns ready to be stamped onto DataFrames.

        """
        config_path = exp_dir / 'experiment_config.txt'
        if not config_path.exists():
            return {}

        text = config_path.read_text(encoding='utf-8', errors='replace')
        meta: dict = {}

        # ── arity ─────────────────────────────────────────────────────────────────
        if m := re.search(r'\barity=(\d+)', text):
            meta['arity'] = int(m.group(1))

        # ── bucket_size (first dim of bucket_shape) ───────────────────────────────
        if m := re.search(r'bucket_shape=\((\d+),', text):
            meta['bucket_size'] = int(m.group(1))

        # ── dataset identifier ────────────────────────────────────────────────────
        if m := re.search(r"identifier='([^']+)'", text):
            meta['dataset'] = m.group(1)

        # ── data distribution (use enum string value) ─────────────────────────────
        if m := re.search(r"data_distribution=<DataDistribution\.\w+:\s*'([^']+)'", text):
            meta['data_distribution'] = m.group(1).lower()

        # ── query distribution (use enum string value) ────────────────────────────
        if m := re.search(r"queries=<QueryDistribution\.\w+:\s*'([^']+)'", text):
            meta['query_distribution'] = m.group(1).lower()

        # ── loss function ─────────────────────────────────────────────────────────
        if m := re.search(r"loss_fn=<class '[^']+\.([^']+)Loss'", text):
            meta['loss_function'] = m.group(1)

        # search strategy
        if m := re.findall(r"search_strategy=<class '[^']+\.([^']+)SearchStrategy'", text):
            meta['search_strategies'] = m

        # router type
        if m := re.search(r"router_type=<class '[^']+\.([^']+)Router'", text):
            meta['router_type'] = m.group(1).lower()

        # regressor type
        if m := re.search(r"regressor_type=<class '[^']+\.([^']+)'", text):
            cls = m.group(1).lower()
            cls = cls.removesuffix('regressor')  # remove 'Regressor' suffix if present

            if cls.endswith('nonzeroreranker'):
                cls = 'gbdt_reranker'

            if cls.endswith('hurdle'):
                cls = 'gbdt_hurdle'

            meta['regressor_type'] = cls

        # hidden layers
        if m := re.search(r'hidden_layers=\[([^\]]+)\]', text):
            meta['hidden_layers'] = [int(x) for x in m.group(1).split(',')]

        # alpha
        if m := re.search(r'alpha=([0-9.]+)', text):
            meta['alpha'] = float(m.group(1))

        # scale_features
        if m := re.search(r'scale_features=([A-Za-z]+)', text):
            meta['scale_features'] = m.group(1).lower() == 'true'

        # is_residual
        if m := re.search(r"regressor_type=<class '[^']+\.([^']+)Regressor'", text):
            meta['is_residual'] = m.group(1).lower().startswith('residual')

        # n_candidates
        if m := re.search(r'n_candidates=(\d+)', text):
            meta['n_candidates'] = int(m.group(1))

        # cluster_shuffle_ratio
        if m := re.search(r'cluster_shuffle_ratio=([0-9.]+)', text):
            meta['cluster_shuffle_ratio'] = float(m.group(1))

        # retrain_after_every_insert
        if m := re.search(r'retrain_after_every_insert=([A-Za-z]+)', text):
            meta['retrain_after_every_insert'] = m.group(1).lower() == 'true'

        # recall_target
        if m := re.search(r'recall_target=([0-9.]+)', text):
            meta['recall_target'] = float(m.group(1))

        return meta

    def load_batches(self) -> None:
        """Load all experiment batches from the experiment directory."""
        for batch_dir in self.path.glob('batch_*'):
            batch_id = int(batch_dir.name.split('_')[-1])
            self.batches[batch_id] = ExperimentBatch.from_dir(batch_dir, experiment=self)

    def unload_batches(self) -> None:
        """Unload all experiment batches from memory."""
        for batch_id in self.batches:
            self.batches[batch_id] = None

    def load_batch(self, batch_id: int) -> None:
        """Load a single experiment batch from the experiment directory.

        Args:
            batch_id: ID of the batch to load.

        """
        batch_dir = self.path / f'batch_{batch_id}'
        if not batch_dir.exists():
            raise FileNotFoundError(f'Batch directory {batch_dir} does not exist.')
        self.batches[batch_id] = ExperimentBatch.from_dir(batch_dir, experiment=self)

    def unload_batch(self, batch_id: int) -> None:
        """Unload a single experiment batch from memory.

        Args:
            batch_id: ID of the batch to unload.

        """
        if batch_id not in self.batches:
            raise KeyError(f'Batch {batch_id} not found. Loaded batches: {list(self.batches.keys())}')
        self.batches[batch_id] = None

    def get_batch(self, batch_id: int) -> ExperimentBatch:
        if batch_id not in self.batches:
            raise KeyError(f'Batch {batch_id} not found. Loaded batches: {list(self.batches.keys())}')
        if self.batches[batch_id] is None:
            self.load_batch(batch_id)
        batch = self.batches[batch_id]
        assert batch is not None, f'Batch {batch_id} should have been loaded but is None.'
        return batch

    @classmethod
    def from_dir(cls, experiment_dir: Path, load_batches: bool = False) -> Experiment:  # noqa: FBT001, FBT002
        id_path = experiment_dir / 'experiment_id.txt'
        config_path = experiment_dir / 'experiment_config.txt'
        search_path = experiment_dir / 'search_df.csv'
        insert_path = experiment_dir / 'build_insert_df.csv'

        required_files = [id_path, config_path, search_path, insert_path]
        exists_mask = [p.exists() for p in required_files]
        if not all(exists_mask):
            missing_files = [str(p.name) for p, exists in zip(required_files, exists_mask, strict=True) if not exists]
            raise FileNotFoundError(f'Missing {", ".join(missing_files)} in {experiment_dir}')

        experiment_id = id_path.read_text(encoding='utf-8').strip()
        config = cls.parse_experiment_config(experiment_dir)
        search_df = pd.read_csv(search_path)
        insert_df = pd.read_csv(insert_path)

        batches: dict[int, ExperimentBatch | None] = {
            int(batch_dir.name.split('_')[-1]): None for batch_dir in experiment_dir.glob('batch_*')
        }

        experiment = cls(
            id=experiment_id,
            path=experiment_dir,
            config=config,
            search=search_df,
            insert=insert_df,
            batches=batches,
        )

        if load_batches:
            experiment.load_batches()

        return experiment

    @classmethod
    def many_from_dir(cls, parent_dir: Path, *, load_batches: bool = False) -> list[Experiment]:
        """Load all experiments from a parent directory.

        Args:
            parent_dir: Path to the parent directory containing experiment subdirectories.
            load_batches: Whether to load all batches for each experiment.

        Returns:
            A list of Experiment objects.

        """
        experiments: list[Experiment] = []
        for experiment_path in parent_dir.iterdir():
            if experiment_path.is_dir():
                try:
                    experiment = cls.from_dir(experiment_path, load_batches=load_batches)
                except FileNotFoundError:
                    logger.warning(f'Experiment {experiment_path} is missing a required file. Skipping.')
                    continue
                experiments.append(experiment)
        return sorted(experiments, key=lambda x: x.id)

    @property
    def string_identifier(self) -> str:  # noqa: C901, PLR0912
        s = ''

        if self.is_mdn():
            s += 'mdn'
            if self.is_always_retrained():
                s += '-retrained'
            return s

        if self.is_msd():
            return f'msd (alpha={self.config["alpha"]})'

        if self.is_bucket():
            s += 'bucket-'
        elif self.is_level():
            s += 'level-'
        elif self.is_alpha():
            s += 'alpha-'

        if self.is_oracle():
            s += 'oracle'
        elif self.is_mlp_regressor():
            s += 'mlp-regressor'
        elif self.is_linear_regressor():
            s += 'linear-regressor'
        elif self.is_gbdt_regressor():
            s += 'gbdt-regressor'
        elif self.is_gbdt_hurdle():
            s += 'gbdt-hurdle'
        elif self.is_gbdt_ranker():
            s += 'gbdt-ranker'
        elif self.is_gbdt_reranker():
            s += 'gbdt-reranker'

        if self.is_early_stopping_enabled():
            s += f' (recall_target={self.config["recall_target"]})'

        if not s:
            raise ValueError(f'Experiment {self.id}, config: {self.config} does not match any experiment type.')

        return s

    def __repr__(self) -> str:
        return (
            f'Experiment(id={self.id}, path={self.path}, config={self.config}, '
            f'search_shape={self.search.shape}, insert_shape={self.insert.shape}, '
            f'num_batches={len(self.batches)})'
        )

    # Approach type checks

    def is_oracle(self) -> bool:
        return 'oracle' in self.config.get('router_type', '') or 'oracle' in self.config.get('search_strategies', [])

    def is_bucket(self) -> bool:
        return 'bucket' in self.config.get('router_type', '') or 'bucket' in self.config.get('search_strategies', [])

    def is_level(self) -> bool:
        return 'level' in self.config.get('router_type', '') or 'level' in self.config.get('search_strategies', [])

    def is_alpha(self) -> bool:
        return 'alpha' in self.config.get('router_type', '')

    def is_mdn(self) -> bool:
        return 'ModelDrivenNormalized' in self.config.get('search_strategies', [])

    def is_msd(self) -> bool:
        return 'ModelSimilarityDriven' in self.config.get('search_strategies', [])

    # Model type checks

    def is_mlp_regressor(self) -> bool:
        return 'mlp' in self.config.get('regressor_type', '') and len(self.config.get('hidden_layers', [])) > 0

    def is_linear_regressor(self) -> bool:
        return 'mlp' in self.config.get('regressor_type', '') and len(self.config.get('hidden_layers', [])) == 0

    def is_gbdt_regressor(self) -> bool:
        return self.config.get('regressor_type', '') == 'gbdt' and self.config.get('loss_function', '') == 'MSE'

    def is_gbdt_hurdle(self) -> bool:
        return self.config.get('regressor_type', '') == 'gbdt_hurdle'

    def is_gbdt_ranker(self) -> bool:
        return (
            self.config.get('regressor_type', '') == 'gbdt' and self.config.get('loss_function', '') == 'MarginRanking'
        )

    def is_gbdt_reranker(self) -> bool:
        return self.config.get('regressor_type', '') == 'gbdt_reranker'

    # Dataset distribution checks

    def is_total_distribution_shift(self) -> bool:
        return self.config.get('cluster_shuffle_ratio', -1.0) == 0.0

    def is_partial_distribution_shift(self) -> bool:
        return 0.0 < self.config.get('cluster_shuffle_ratio', -1.0) < 1.0

    def is_uniform_distribution(self) -> bool:
        return (
            self.config.get('data_distribution', '') == 'uniform'
            or self.config.get('cluster_shuffle_ratio', -1.0) == 1.0
        )

    # Query distribution checks

    def is_in_distribution_queries(self) -> bool:
        return self.config.get('query_distribution', '') == 'in-distribution'

    def is_out_of_distribution_queries(self) -> bool:
        return self.config.get('query_distribution', '') == 'out-of-distribution'

    def is_default_distribution_queries(self) -> bool:
        return self.config.get('query_distribution', '') == 'default'

    # Parameter setting checks

    def has_alpha(self, set_to: float) -> bool:
        return self.config.get('alpha', None) == set_to

    def is_early_stopping_enabled(self) -> bool:
        return 'recall_target' in self.config and self.config['recall_target'] is not None

    def has_recall_target(self, set_to: float) -> bool:
        return self.config.get('recall_target', None) == set_to

    def is_always_retrained(self) -> bool:
        return self.config.get('retrain_after_every_insert')


class BatchLoaderContextManager:
    """Context manager for loading and unloading experiment batches."""

    def __init__(self, experiments: list[Experiment], batch_ids: list[int]):
        self.experiments = experiments
        self.batch_ids = batch_ids

    def __enter__(self):
        for batch_id in self.batch_ids:
            for experiment in self.experiments:
                experiment.load_batch(batch_id)
        return self.experiments

    def __exit__(self, exc_type, exc_value, traceback):  # noqa: ANN001
        for batch_id in self.batch_ids:
            for experiment in self.experiments:
                experiment.unload_batch(batch_id)


if __name__ == '__main__':
    # Example usage
    experiment_dir = Path(
        '/home/jan/MUNI/diplomka/DynamicLearnedIndex/experiments/results/unknown-20261001-183653-870ee37-dirty'
    )
    experiment = Experiment.from_dir(experiment_dir)
    print(experiment)
